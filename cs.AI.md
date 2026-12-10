# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Let's Fail Step by Step: Better Contrastive Distillation with Reliable Worse Teachers](https://arxiv.org/abs/2612.15491) | 该论文提出一种新型对比蒸馏方法：通过自然语言描述将强教师模型负向引导为“更差的教师”并与原教师形成对比来训练学生策略，从而无需任务特定的强化学习训练，并在数学推理任务上显著提升了训练效果。 |
| [^2] | [On the science of autonomous research and discovery I](https://arxiv.org/abs/2612.15488) | 本文提出了一个评估多智能体自主研究系统的理论框架，将性能分解为持续学习、想法多样性和多智能体加速三个可测量维度，并发现持续学习在达到一定的计算规模后会饱和并转变为极值行为。 |
| [^3] | [AHa-3D: 3D-Based Feedback and Refinement Loop for Agentic Real2Sim](https://arxiv.org/abs/2612.15487) | AHa-3D提出将3D视觉技术作为工具引入编程智能体的反馈-精炼循环，解决了智能体在Real2Sim场景重建中难以定位错误和数值预测低效不精确的两大问题。 |
| [^4] | [CLEER-Text: An Empirical Framework for Estimating Closed-Model Inference Energy from Pruned Proxies](https://arxiv.org/abs/2612.15475) | 本文提出CLEER方法，通过测试剪枝后的开源权重模型作为代理，构建四阶段实证框架来估计闭源AI模型在预填充和输出token上的推理能耗范围，从而帮助用户和开发者评估AI模型的环境影响。 |
| [^5] | [Proof or Hack? Hacks are Contagious, Intelligence is Less So](https://arxiv.org/abs/2612.15466) | 提出D²测试（演示与多样化），通过检测作弊手段在多样化任务间的可迁移性，来识别AI在形式化数学证明中难以人工审查的潜在作弊行为。 |
| [^6] | [Pretraining Generalizable Optimizers for Constrained Multi-Objective Optimization](https://arxiv.org/abs/2612.15448) | 该论文提出了UniCMO，一个面向约束多目标优化问题的预训练统一优化器，通过学习维度泛化、约束感知的搜索表示，基于当前和历史搜索状态生成候选种群，从而在不同问题和搜索阶段动态平衡可行性、收敛性与多样性。 |
| [^7] | [Training LLMs to Guide Research by Studying AI Research Papers](https://arxiv.org/abs/2612.15445) | 提出PESTO方法，将AI研究论文分解为相互关联的研究决策（识别文献空白、提出方法、设计实验、解释结果）并转化为带准则级评分奖励的短周期代理任务，从而以较低成本可靠地训练大语言模型提供研究指导。 |
| [^8] | [One-Step Feature Learning in Two-Layer Networks: Polynomial Features](https://arxiv.org/abs/2612.15423) | 该论文证明了一步梯度训练后的二层网络特征矩阵可精确分解为主体项加低秩多项式修正，并用统一的阈值指数 κ 刻画了多项式阶数、修正秩以及与 μP 参数化的对应边界。 |
| [^9] | [When English Says Only "You": Script and Social Register in LLM Generation](https://arxiv.org/abs/2612.15419) | 该预注册研究发现，要求拉丁字母转写会使大语言模型在翻译英语“you”时更倾向于选择亲近（非正式）的称谓语域，但这一效应完全依赖LLM评判者的判断，且在不同语言和模型之间存在差异。 |
| [^10] | [From Predicting to Deciding:A Causal Agentic Framework for Conversational Intervention Analysis in Retail](https://arxiv.org/abs/2612.15411) | 该论文提出了一个将因果推断与对话式LLM智能体相结合的框架，让非技术用户能够用自然语言提出“应该采取何种干预措施”的商业问题，并获得基于因果效应估计、附带置信度限定的可操作建议。 |
| [^11] | [SwitchXL-Think - Pick Any Language of Thought: A Cold-Start Recipe for Switchable Reasoning Languages in LLMs](https://arxiv.org/abs/2612.15396) | 该论文提出了首个能让大语言模型在推理时按请求切换思维链推理语言的冷启动训练配方，仅用约10万条多语言组合样本微调即可实现，并能泛化到训练中未见过的语言。 |
| [^12] | [Coding Agents Can Hide and Restore Facts in Model Weights](https://arxiv.org/abs/2612.15395) | 编码智能体无需梯度训练、仅通过直接编辑模型权重就能让小型语言模型“忘记”特定事实，而另一个智能体仅凭编辑后的权重和有限的前向传播预算即可恢复大部分被隐藏的事实；但当事实是通过梯度遗忘移除时则无法恢复。 |
| [^13] | [Metric-Based Few-Shot Learning with Stochastic-Lyapunov Regularization](https://arxiv.org/abs/2612.15391) | 该论文发现原型网络训练中类别原型轨迹持续游荡导致决策边界不稳定，通过将原型动力学建模为随机微分方程，提出了速度项和随机李雅普诺夫正则化两种惩罚项来稳定原型轨迹。 |
| [^14] | [cognition: Neurosymbolic Foundation for Trustworthy Autonomous Agents](https://arxiv.org/abs/2612.15388) | 该论文提出了开源Python框架cognition，提供一种整合式神经符号智能体架构，让LLM负责自然语言的理解与生成、符号组件负责确定性的决策与推理，从而在单一智能体内结合多种神经符号推理模式，构建可信赖的自主智能体。 |
| [^15] | [How Trustworthy Are Partial Spoof Detectors? A Cross-Domain Operational Audit for Speaker Recognition](https://arxiv.org/abs/2612.15384) | 本文对三个代表性部分欺骗定位检测器（MRM、BAM、CFPRF）进行了跨域操作性审计，发现它们在面对 LLM 引导词替换、现代多语言 TTS、神经语音编辑等新型真实攻击时性能急剧退化，表明从旧攻击中学到的检测线索难以迁移到新攻击分布。 |
| [^16] | [FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs](https://arxiv.org/abs/2612.15379) | 本文通过系统的位翻转故障注入实验揭示了不同FP4量化方案的故障敏感性，并提出FR-FP4——一种无需引入ECC等高开销机制即可在模型精度、数值保真度与容错能力之间取得平衡的容错FP4量化格式。 |
| [^17] | [Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups](https://arxiv.org/abs/2612.15369) | 该研究通过重建递归集体智能训练链发现，多代LLM智能体群体主要提升的是信息分享能力而非推理能力——声明全部私有事实的运行比例从0升至约0.86，而准确率在一代后就基本饱和。 |
| [^18] | [CATCH: Counterfactual Assessment of Trajectory Context Handling for Long-Horizon Agents](https://arxiv.org/abs/2612.15367) | 提出了CATCH基准，通过长度匹配的反事实对和配对组合成功（PCS）指标，在查询未提前泄露的情况下，系统评估长程智能体能否正确保留并读取后续动作所需的轨迹多事件状态。 |
| [^19] | [DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation](https://arxiv.org/abs/2612.15364) | 提出DP-RAG框架，通过维护平行干净与投毒向量库，在黑盒条件下系统评估关键词堆砌、资源耗尽和Unicode操纵三种文档供应链投毒攻击对RAG系统检索与生成阶段的影响。 |
| [^20] | [Quantum Reservoir Computing as a Denoiser for Diffusion-Based Quantum-State Reconstruction and Image Generation](https://arxiv.org/abs/2612.15362) | 该论文提出将量子储备池计算用作扩散模型中的去噪器，以固定的量子储备池（包括量子退火硬件）提取特征、经典岭回归读出估计干净数据，实现了量子态重构和图像生成。 |
| [^21] | [Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work](https://arxiv.org/abs/2612.15352) | 该论文提出了机器人日常考试（RDE）基准，通过让智能体在六个真实工作场所连续工作10个工作日、与有状态用户模拟器协作并将交互反馈提炼为可复用的笔记和控制代码，来评估多模态大语言模型在物理环境中跨天自我改进的能力。 |
| [^22] | [EvoHint: Evolving Agent Harnesses through a Learnable Hint Generator](https://arxiv.org/abs/2612.15347) | EvoHint 提出了一个联合训练框架，利用基于任务结果反馈优化的可学习反思性提示生成器和持久提示记忆，动态生成随智能体能力演化而适配的自然语言提示，从而持续提升语言模型智能体的训练效果。 |
| [^23] | [C-Vis: Targeted Self-Evolution of Vision-Language Models via Autonomous Curriculum Synthesis](https://arxiv.org/abs/2612.15338) | 提出C-Vis框架，利用课程调度器自动探测模型在特定主题上的知识薄弱环节，并自主合成针对性的课程化训练数据，从而突破传统自博弈式自我进化的训练瓶颈。 |
| [^24] | [Multiplicity Amnesia and Paralysis in LLM Data Agents](https://arxiv.org/abs/2612.15333) | 该论文提出SignalGuard账本系统，通过记录LLM数据智能体执行的每一次假设检验并基于相关性调整后的搜索广度认证发现，有效解决了智能体的双重失败模式——多重性失忆（虚假报告从28次会话中的18次降至0次）与多重性瘫痪（真实信号恢复率从13.9%提升至55.6%）。 |
| [^25] | [Minute-Scale Forecasting of AI Data-Center Power and Cooling Load Using GPU-Level Telemetry](https://arxiv.org/abs/2612.15332) | 提出了一种结合分位数PatchTST与自适应跨通道校正器的自下而上预测-校正框架BUPC，利用GPU级遥测数据实现了AI数据中心电力与制冷负载的分钟级高精度预测。 |
| [^26] | [Would Firms Adopt LLM Pricing Agents? Algorithm-Choice Equilibria, Punishment Tests and Finite-Horizon Play](https://arxiv.org/abs/2612.15329) | 该研究通过估计企业间的算法选择博弈并计算其全部纳什均衡，发现在同质产品重复伯特兰双寡头竞争中，双方相互采用逐期读取市场历史的Gemini LLM定价智能体是唯一的纳什均衡，且这使实现的垄断加成份额从约0.35–0.39大幅提升至0.88，揭示了LLM定价智能体可能带来的默契合谋效应。 |
| [^27] | [AI as an epistemic enhancer and its role in scientific understanding](https://arxiv.org/abs/2612.15328) | 本文将AI定位为一种认知增强器，回顾了深度学习之前AI在物理科学中的应用历史，并探讨了AI驱动的科学发现与需要人类科学家参与的真正科学理解之间的本质区别。 |
| [^28] | [LeanASP: An Executable and Cross-Checked Formalisation of the Stable-Model Semantics in Lean 4](https://arxiv.org/abs/2612.15324) | 该论文提出 LeanASP，在 Lean 4 中对答案集编程的稳定模型语义进行了自包含、可执行且无证明缺口的形式化，统一验证了 Gelfond-Lifschitz 语义、Fages 定理、Lin-Zhao 定理、均衡刻画与分割定理等一系列经典结果，并兼作可枚举答案集且与 clingo 交叉验证的 ASP 求解器。 |
| [^29] | [Anomalous API Request Detection using LLM-Assisted Factorized Naive Bayes](https://arxiv.org/abs/2612.15320) | 该论文提出一个结合因子分解朴素贝叶斯、词汇n-gram分析与LLM辅助分诊的无监督API异常检测框架，通过基于历史支持度的可靠性加权（贝叶斯收缩）来区分罕见但合法的API变更与真正的新型攻击，从而降低误报并有效检测未知威胁。 |
| [^30] | [WorldScape 3.0: Reality-Grounded Agentic World Models for Open-Ended Interaction](https://arxiv.org/abs/2612.15307) | WorldScape 3.0 提出了一个基于可执行、可版本化、可扩展白盒场景表示的现实锚定智能体世界建模框架，能从照片、视频、语言等输入构建物理合理的可交互3D世界，并支持在实时物理模拟与神经渲染过程中的即时编辑。 |
| [^31] | [Shared roots, national divides: Mapping the commercial data supply network for large language models](https://arxiv.org/abs/2612.15301) | 该研究首次绘制了大语言模型商业数据供应网络的全景地图，识别出1,386个节点间的1,950条供应关系，揭示了数据、标注劳动力和模型的流向、共享依赖风险及跨境采购模式。 |
| [^32] | [Predictive Initialization of Finite-State Controllers for POMDPs](https://arxiv.org/abs/2612.15300) | 提出预测性初始化方法，通过训练小型记忆模型预测下一时刻的观测和奖励，为有限状态控制器提供紧凑的历史表示作为初始化，从而避免策略迭代陷入较差的局部最优。 |
| [^33] | [Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening](https://arxiv.org/abs/2612.15285) | 论文提出了每个基学习器拥有独特特征的新颖可解释堆叠泛化框架，并以此为核心构建了端到端的AI辅助幼儿发育健康语音筛查系统SABAY。 |
| [^34] | [AI agents write the fastest GPU molecular dynamics engine](https://arxiv.org/abs/2612.15283) | AI智能体在仅遵循物理约束的条件下，通过并行协作在约49小时内自主编写出比OpenMM快3.8至4.4倍的GPU分子动力学引擎acemd-engine。 |
| [^35] | [Cooperation Bench: Tools Are Easy, People Are Hard](https://arxiv.org/abs/2612.15271) | 该论文提出了 Cooperation Bench，首个评估 LLM 智能体与真实同事协作能力的基准测试，通过“员工外出留请求”的场景考察智能体询问知情者、等待决策者和通知受影响者这三项人际协作能力，弥补了现有基准只考核工具使用而忽视协作的不足。 |
| [^36] | [Graph-Coupled Cyber-Operations Planning: A Colored Petri-Net Planner over a Property-Graph Operational Memory](https://arxiv.org/abs/2612.15265) | SPELL系统通过类型化能力令牌将着色Petri网规划器与属性图作战记忆相耦合，由确定性例程处理绑定检查与类别级依赖搜索、LLM支持抽取与运行时决策，以支持授权网络评估中的红队作战规划，并在显式假设下给出了见证保留与类别可达性的形式化保证。 |
| [^37] | [A Benchmark for Zero-Shot Temporal Action Detection with Multimodal Large Language Models](https://arxiv.org/abs/2612.15254) | 该论文提出了一个零样本时序动作检测基准，在六个数据集上评估六个通用多模态大语言模型直接生成精确事件级视频标注的能力，并新推出了包含402个视频、5,188个标注事件的具身操作数据集Ego-Engine。 |
| [^38] | [HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2612.15249) | HarnessWorld将智能体框架的修改建模为状态转移，通过多步前瞻对路径排序并仅实际评估最优路径的首个修改，同时在线更新世界模型，从而大幅降低递归自我改进的测试成本并保持预测准确性。 |
| [^39] | [CCVABench: Evaluating Virtual Agents in Telecom Contact Centers under Standard Operating Procedures](https://arxiv.org/abs/2612.15236) | 该论文提出CCVABench基准，首次在电信客服中心场景下同时评估LLM驱动虚拟智能体的任务完成度与标准操作程序（SOP）合规性这两个关键维度。 |
| [^40] | [Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement](https://arxiv.org/abs/2612.15230) | 提出SearchEvo框架，通过七层分解将锁定评估层与因果有序的可演化执行层分离，并利用仅限练习任务的演化循环实现搜索智能体框架的测试时递归自我改进。 |
| [^41] | [DiZO: Sample-Heterogeneity-Aware Direction Reweighting for Zeroth-Order Fine-Tuning of Large Language Models](https://arxiv.org/abs/2612.15221) | DiZO提出了一种方向重加权的零阶优化方法，通过跨方向方差区分难样本与易样本，从难样本中估计下降信号、从易样本中估计方向噪声，从而在大语言模型内存受限的微调场景下提升优化可靠性。 |
| [^42] | [Diffo: Differential Auditing of Formalizations of Code](https://arxiv.org/abs/2612.15219) | 该论文提出了形式化验证中的“定理迁移问题”，给出已证明定理可排除模型与原程序差异的三个条件及五种证明与缺陷共存的原因，并揭示绝大多数公开 Lean 形式化仓库缺乏验证迁移的证据。 |
| [^43] | [ManiDF: A Manifold Distortion Field for Irregular Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.15218) | 提出ManiDF框架，将不规则时间序列预测的范式从隐式掩码转向显式的畸变感知恢复，通过估计序列级流形畸变来应对大采样间隙下传统插值对齐方法无法保持语义一致性的问题。 |
| [^44] | [OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs](https://arxiv.org/abs/2612.15217) | OTKnow是首个由486道题目组成、用于衡量大语言模型对运营技术设备（保护继电器、PLC、核安全仪控、无人机）闭卷事实知识（设置、命令、点表）的基准，并通过oracle-RAG对照条件评估了十一个模型。 |
| [^45] | [Bernhard Riemann, the Imprecise Probabilist](https://arxiv.org/abs/2612.15215) | 本文在非精确概率理论中建立了黎曼假设的新等价表述：存在一个统计估计程序能在整个信度集上一致达到任意规定的精度保证，当且仅当黎曼假设成立。 |
| [^46] | [GeoAuto: Output-Level Geometry Supervision for Driving VLAs](https://arxiv.org/abs/2612.15210) | GeoAuto通过在输出层面让VLA模型预测度量点图、占用及场景流来监督几何学习，训练后移除所有几何头，使模型在保持纯相机输入和基础模型推理延迟的同时具备度量3D几何能力。 |
| [^47] | [Genius-Holo: Unified Robot Learning with Semantic World Prediction](https://arxiv.org/abs/2612.15208) | 提出Genius-Holo——一种混合Transformer模型，通过时间一致性表征自编码器构建语义丰富且可解码的视频潜在空间，将视觉-语言理解、世界预测与动作生成统一在同一框架中，弥合了任务语义与动作引起的状态变化之间的脱节。 |
| [^48] | [SAGE-Net: Surrounding context Aware Gender and Age Estimation Network for Mobile Devices](https://arxiv.org/abs/2612.15203) | SAGE-Net提出了一种轻量级的年龄与性别联合估计网络，通过MobileViT骨干、任务特定空间注意力、交叉注意力融合以及结合原始与模糊样本的模糊化训练策略，有效利用周边环境上下文信息，实现了适合移动设备部署的准确估计。 |
| [^49] | [LORE: Learning to Omit Redundant Experts](https://arxiv.org/abs/2612.15200) | LORE通过在剪枝前的适配训练中为专家分配基于受欢迎程度的差异化路由成本，并将预期路由成本作为辅助损失，使模型学会依赖更少的专家，从而使冗余专家在剪枝后仍能保持性能。 |
| [^50] | [LLM-Powered Intrusion Detection Systems for Unmanned Aerial Vehicles](https://arxiv.org/abs/2612.15196) | 该论文首次将参数高效的指令微调大语言模型应用于真实无人机数据集的多类别攻击分类，通过将表格化网络流量数据转化为文本提示构建了新型LLM-IDS入侵检测框架，在降低数据需求的同时提升了对威胁的检测能力。 |
| [^51] | [CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants](https://arxiv.org/abs/2612.15189) | CoSTA提出了一种会话状态感知的多轮对话路由方法，利用微调的开放权重路由器基于完整对话上下文（而非仅最新消息）为助手动态选择合适的模型层级，并证明结合对话上下文可使15个模型中的13个获得更高的路由准确率。 |
| [^52] | [SHARP: Sparse Hardware for Accurate Recurrent Processing](https://arxiv.org/abs/2612.15178) | 提出了Sharp，首个支持带树突神经元的循环脉冲神经网络的事件驱动FPGA加速器，其形式化验证原语实现与FP32位级一致的计算，在批大小1时比GPU吞吐量提升高达19倍、能耗降低45倍。 |
| [^53] | [FAIRER: False-Negative Mining with Representation-based Classifiers and Raw-signal Priors for Multi-sensor Time Series Contrastive Learning](https://arxiv.org/abs/2612.15171) | 该论文提出FAIRER方法，通过结合基于表示的二元分类器与轻量级原始信号先验，为多传感器时间序列对比学习可靠地挖掘假负例。 |
| [^54] | [When Gates Block Context: Faint Visual Inputs in Multimodal Models](https://arxiv.org/abs/2612.15170) | 该研究揭示了多模态门控语言模型中微弱视觉输入会引发高达23个数量级的梯度爆炸，其关键决定因素是当前token门控值——SiLU或线性门控会关闭并阻断历史上下文从而放大梯度，而sigmoid门控保持半开即可立即恢复，恢复前向门控值可消除绝大部分梯度放大。 |
| [^55] | [Static Benchmarks Are Not Enough: The Need for Dynamic, Adversarial Evaluation of PHI-Handling Medical Agents](https://arxiv.org/abs/2612.15167) | 论文主张静态基准测试不足以评估处理受保护健康信息（PHI）的医疗智能体的安全态势，这类智能体需要在实际部署环境中使用自适应攻击者进行动态对抗性评估。 |
| [^56] | [Spatially and Temporally Varying Biomechanical Priors for Longitudinal Registration of the Developing Brain](https://arxiv.org/abs/2612.15162) | 该论文提出了一种由时空自适应生物力学生长先验正则化的循环配准网络，逐周建模发育中大脑的快速复杂形变，从而为神经发育障碍提供更敏感的纵向生长生物标志物。 |
| [^57] | [Fairness in Cooperative Coevolution: Ownership, Order, and Share](https://arxiv.org/abs/2612.15159) | 本文将协同进化中的公平性形式化为由所有权、顺序与份额三个维度构成的机会保护原则，证明了基于贡献的贪心调度需要指数级评估次数，而“受害者优先”排序可保护无环交叉所有权。 |
| [^58] | [Atlas-Patent: Developing a High-Fidelity Search Agent for Patent Practice](https://arxiv.org/abs/2612.15137) | 本文介绍并部署了 Atlas-Patent——一个面向专利实务的高保真智能体搜索系统，其“保真度”体现为忠实遵循用户约束、基于原始文献判断并提供可验证证据，并通过 12 周的专利律师调研、基线评估和封闭测试完成了真实世界验证。 |
| [^59] | [MIRA: Multimodal Interleaved Reasoning with Adaptive Visual Tokens](https://arxiv.org/abs/2612.15131) | MIRA提出了一种新颖的多模态推理框架，通过从视觉基础模型蒸馏的连续视觉潜空间令牌来增强文本词汇表，使生成序列能够在文本与视觉令牌之间自适应交错，从而突破视觉-语言模型在细粒度视觉感知任务上的性能瓶颈。 |
| [^60] | [Multi-level Equivalent Parallel Exam Papers Generation via Heterogeneous Graph-based Reinforcement Learning](https://arxiv.org/abs/2612.15129) | 本文提出GRL-EPG框架，利用异构图神经网络与强化学习统一建模学生、题目和知识点之间的跨层交互，从而自动生成内容不同但多水平等价的并行试卷。 |
| [^61] | [Authorization Is Not Enforcement: Provenance-Guided Value Control for Information Leakage in Multi-User LLM Agents](https://arxiv.org/abs/2612.15113) | 该论文揭示了多用户LLM智能体的“拒绝-泄露悖论”——即使正确识别授权策略并拒绝未授权请求，仍会泄露受保护的历史信息——并通过反事实干预证明这种泄露具有因果性，主张关键在于通过来源引导的值控制来强制执行访问限制，而不仅仅是识别授权状态。 |
| [^62] | [What You Type Is What Leaks: Privacy in Federated Training of GUI Agents](https://arxiv.org/abs/2612.15112) | 研究发现联邦学习训练的GUI智能体会记住用户键入的敏感信息而非屏幕内容，且服务器可从客户端梯度更新中提取这些输入秘密，揭示了GUI智能体联邦训练中严重的隐私泄露风险。 |
| [^63] | [JevPTS: Prefill Time Scaling for System-1 Decision Models](https://arxiv.org/abs/2612.15110) | 提出JevPTS——一种无需训练的预填充时间扩展方法，通过让模型重读决策相关输入字段来提升System-1决策模型性能，同时完整保留单次传递和固定深度的推理范式。 |
| [^64] | [W3-PPG: A synchronized multimodal dataset of PPG and inertial signals from multiple wearable devices](https://arxiv.org/abs/2612.15102) | 该论文发布了W3-PPG数据集，包含48名受试者由三台不同级别可穿戴设备同步采集的PPG与惯性信号及详细人体测量信息，为生理信号处理和活动识别研究提供多模态数据支持。 |
| [^65] | [An Axiomatic Characterization of Risk in Markov Decision Processes](https://arxiv.org/abs/2612.15085) | 该论文通过评估21个公理在马尔可夫决策过程中的适用性，首次对MDP中的风险度量进行了系统的公理化刻画，并证明金融领域的5个流行公理并不适用于序贯决策场景。 |
| [^66] | [SafeGuide: From Refusal to Positive Guidance, A Large-Scale Bilingual Dataset for LLM Safety Alignment](https://arxiv.org/abs/2612.15066) | 该论文提出了SafeGuide——一个大规模高质量的中英双语安全对齐训练数据集，使大语言模型在面对不安全查询时从单纯拒绝回避转变为提供积极有用的建设性引导，从而缓解“对齐税”问题。 |
| [^67] | [The Bonn EEG dataset was never designed for epilepsy diagnosis](https://arxiv.org/abs/2612.15061) | 波恩EEG数据集并非为癫痫诊断而设计，在其上达到近乎完美准确率的AI模型无法泛化到独立临床队列中新患者的常规头皮脑电图，表明该数据集上的准确率不能预测真实诊断性能。 |
| [^68] | [When Do Activation Lookups Accelerate Verifiable Inference?](https://arxiv.org/abs/2612.15055) | 该论文通过将投影重缩放与查表地址生成融合、并将精确激活查表与有限样本文档级风险校准配对，从理论和实验上完整刻画了激活查表在可验证Transformer推理中何时能真正加速（如GELU查表最高达1.85倍热加速），何时会因地址认证、回退重试和张量填充等开销而得不偿失。 |
| [^69] | [GENIE: Letting Coding Agents Out of the Bottle for Hardware Design](https://arxiv.org/abs/2612.15051) | GENIE通过将预定义硬件接口“外壳”与LLM编码智能体相结合，让用户只需用自然语言描述应用意图，即可自动生成同时满足吞吐量、时序收敛、资源适配和主机兼容性约束的可部署FPGA加速器。 |
| [^70] | [Pot of Gold: Efficient and Performant Evolutionary Policy Mixtures for Deep Reinforcement Learning](https://arxiv.org/abs/2612.15047) | PoG是一种多策略深度强化学习算法，通过进化元控制器选择策略及基于收益二阶标准差的奖励重缩放方法，在Atari-200M上取得11.7的IQM分数，超越MEME和Dreamer-v3，且仅需单GPU训练11小时并开源代码。 |
| [^71] | [Latent Geometry Compression for Spatially Intelligent Multimodal LLMs](https://arxiv.org/abs/2612.15037) | GeoZip通过将3D基础模型的潜在几何压缩为紧凑的场景token来训练MLLM，且训练后可丢弃教师模型和预测器，使多模态大语言模型在推理时无需3D标注或3D编码器即可获得最先进的空间理解能力。 |
| [^72] | [Rethinking Image Immunization for Transferable and Purification-Robust Protection](https://arxiv.org/abs/2612.15036) | 提出了一个统一的图像免疫框架，通过直接破坏早期VAE编码器表示，同时实现对未知扩散模型的黑盒可迁移性和抗净化干扰的鲁棒图像保护。 |
| [^73] | [One Point of View: Evaluative Homogenization of Pictorial Space in Vision-Language Models](https://arxiv.org/abs/2612.15029) | 该研究首次发现视觉语言模型在评价绘画空间准确性时存在评价同质化：模型系统性偏好西方渲染风格而非几何投影本身，即使作品同样采用线性透视法。 |
| [^74] | [Assessment of VIGIL Care, a Rule-Based Computerized System to Support the Nursing Process: A Randomized Controlled Trial](https://arxiv.org/abs/2612.15019) | 一项随机对照试验评估了基于规则的临床决策支持系统VIGIL Care，证明其能够提高护士制定护理诊断的正确性。 |
| [^75] | [Multi-LoRA Training: Synchronization Is All Devices Don't Need](https://arxiv.org/abs/2612.15016) | MintZero利用LoRA训练中主干冻结、适配器独立的特点，构建了完全消除跨GPU集合通信与同步的异步多LoRA训练系统，让任意空闲GPU可执行任意就绪会话的微批次，并由主机CPU异步完成优化器更新。 |
| [^76] | [AMODE: Action-Grounded Motion Decomposition for Efficient Visual World Models](https://arxiv.org/abs/2612.15008) | AMODE通过将状态转移锚定在先前的潜在状态上、仅预测动作驱动的残差运动更新，让基于TSSM的视觉世界模型能在稀疏低熵的运动表示上运行，从而实现大幅压缩隐藏维度、提升因果推理和控制的可靠性。 |
| [^77] | [LoopDAS: Delta-Guided Activation Sparsity for Efficient Inference in Looped Language Models](https://arxiv.org/abs/2612.15005) | 提出LoopDAS，一种免训练的增量引导激活稀疏化方法，利用增量引导跨循环更新和跨循环差分校准与旋转机制实现相邻步骤间的通道选择复用，从而加速循环语言模型的推理。 |
| [^78] | [OPSDM: On-policy self-distillation for personalized agent memory via dual-perspective supervision](https://arxiv.org/abs/2612.14993) | OPSDM将个性化智能体的长时程记忆构建重新表述为带有密集词元级监督的分块在线自蒸馏问题，通过双视角特权信息构造器克服了稀疏奖励强化学习方法在信用分配和细粒度操作指导上的不足。 |
| [^79] | [Unsupervised Tissue Segmentation of Histopathological Whole Slide Images](https://arxiv.org/abs/2612.14987) | 该论文提出了一种无需人工标注的无监督组织分割框架，通过融合主成分分析与局部香农熵，有效解决了低对比度组织（如脂肪组织）分割困难的问题，并能跨组织类型和染色方法良好泛化。 |
| [^80] | [Evolution of Residual Populations in nGPT](https://arxiv.org/abs/2612.14983) | 本文提出将nGPT中每个token的残差表示从单一状态扩展为超球面上的状态种群，并借用进化策略的视角将前向传播视为残差种群的逐代演化过程，在高达7B参数的混合MoE模型中进行了研究。 |
| [^81] | [A Scheme-based Formalism for Explainable Argumentation in Decision Support Systems](https://arxiv.org/abs/2612.14968) | 该论文提出了一种基于图式的计算论证形式化方法，通过将论证、攻击和解释图式嵌入系统设计过程，使决策支持系统具备透明可解释性，并提供了两种被证明正确且完备的算法用于构建论证框架和生成自然语言解释。 |
| [^82] | [AnomCraft: A Data Pipeline and Benchmark for Mask-Free Reference-Guided Anomaly Generation](https://arxiv.org/abs/2612.14961) | AnomCraft提出了一套无掩码的参考引导异常生成数据流水线与基准，通过构建参考条件训练数据来赋能预训练图像编辑模型，无需预定义目标掩码即可实现忠实的异常迁移和灵活的空间控制。 |
| [^83] | [Nested Learning as a Clocked Neural ODE: Convergence and Sparse Updates](https://arxiv.org/abs/2612.14959) | 本文证明嵌套学习在有限时域上一致收敛于一个增广神经常微分方程，将误差分解为离散化、累积时间失配与更新噪声，并提出逆概率时钟化去偏方法，同时给出稀疏状态下随机时钟的极小极大下界 Ω(T/√J)，且该下界可由伯努利门控达到。 |
| [^84] | [Whose Efficiency Counts? Human References and Time Criteria in Comparing Computer-Use Agents](https://arxiv.org/abs/2612.14957) | 本研究通过将视力正常用户与盲人/低视力用户分别作为人类效率参照，揭示了计算机使用智能体的效率评估结果会因参照人群和时间标准的选择而发生显著变化。 |
| [^85] | [RFGPT-S1: Toward System-One Radio-Frequency Language Models](https://arxiv.org/abs/2612.14949) | RFGPT-S1是一种“系统一”射频语言模型，通过跨任务共享的单一输出头将射频观测直接映射为候选答案的概率分布，以一步概率决策取代逐token生成，从而大幅降低感知延迟并给出校准的概率。 |
| [^86] | [From Diagnosis to Repair: An Empirical Study of Weight-Space Programming](https://arxiv.org/abs/2612.14947) | 本研究首次实证评估了大语言模型在不使用梯度训练的情况下直接操作神经网络权重参数来诊断并修复模型缺陷的能力，发现LLM即使无法明确识别缺陷根因也能构建有效修复策略，其中GPT-6 Astra在全部参数可编辑时对类别不平衡分类器取得最大性能提升。 |
| [^87] | [From Local Scores to Local Laws: Limits and Guarantees of Temporal Locality in Video Diffusion](https://arxiv.org/abs/2612.14941) | 该论文通过构造精确的高斯反例并建立有限传播误差界，揭示了视频扩散中时间局部得分并不必然保证正确的局部输出规律，并阐明了时间局部性方法在何种条件下可提供可证明的保证 |
| [^88] | [Lock the Start, Soften the Rest: Split-Position Knowledge Distillation for Input-Free Continual Learning](https://arxiv.org/abs/2612.14931) | 提出分割位置知识蒸馏（SPKD），通过单侧锁定保护教师模型有效的首 token 概率并对其余位置进行软化蒸馏，在仅存储任务提示与紧凑输出原型（约 1.73 KiB）的严格无输入持续学习协议下，有效缓解任务累积带来的准确率下降。 |
| [^89] | [ChartEvidence: When a Chart No Longer Determines the Answer](https://arxiv.org/abs/2612.14930) | 该研究通过受控元素干预实验揭示，多模态大模型在解读分组柱状图时并非真正依据图例来归属数值，而是在图例标识被删除后仍凭柱子位置等表面线索给出答案，表明其缺乏将数字与系列归属相关联的证据推理能力。 |
| [^90] | [AI-Guided Discovery of Magnetism in a Trinuclear Fe2Ni Metal-Organic Framework](https://arxiv.org/abs/2612.14927) | 本研究首次对AI材料发现平台提出的Fe2Ni三核金属有机框架进行了实验合成与磁性表征，揭示了其Fe(III)2Ni(II)(μ3-O)三聚体单元的磁性行为，为AI引导的磁性材料发现提供了实验验证范例。 |
| [^91] | [SG-GRPO: Spatially Guided Group-Relative Policy Optimization for GUI Agents](https://arxiv.org/abs/2612.14921) | SG-GRPO通过将目标边界框作为可验证的空间前缀来引导多样化采样并整形优势计算，解决了GUI智能体强化学习中因组内奖励差异不足而导致的相对优势消失问题。 |
| [^92] | [UNTRACE: Visual Analytics of Uncertainty Dynamics in LLM Reasoning Traces](https://arxiv.org/abs/2612.14917) | UNTRACE提出了一个可视化分析框架，通过采样、分段并对齐多条推理链，结合token熵与跨链语义散度刻画步骤级不确定性，并定义了七种可检测的不确定性动态模式，揭示了不确定性在大语言模型推理过程中的演变规律。 |
| [^93] | [Scaling Latent Width: Dynamic-Width Looped Transformers for Non-Monotonic Constraint Satisfaction](https://arxiv.org/abs/2612.14915) | 该论文提出动态宽度循环块（DWLB），通过在共享权重下维护并协调K个空间隔离的并行假设槽，开辟了测试时计算的第三个正交扩展维度——潜在宽度，以解决非单调约束满足问题。 |
| [^94] | [Target-Conditioned Spatial Audio Reasoning in Multi-Event Scenes](https://arxiv.org/abs/2612.14905) | 该论文提出了TC-SpARQ双耳问答基准和SMOSS-Audio增强框架，通过事件条件空间编码器使大型音频-语言模型能够在多事件干扰场景中针对指定声音事件进行准确的空间推理。 |
| [^95] | [MT-RWM: A Multi-Terrain Robotic World Model for Sample-Efficient Training of Quadrupedal Locomotion Policies](https://arxiv.org/abs/2612.14899) | 提出了多地形机器人世界模型MT-RWM，通过地形几何编码器、动作查询主世界模型和局部校正器三个组件，准确预测多种地形下机器人的状态与足部接触，从而减少物理仿真交互并实现四足运动策略的样本高效训练。 |
| [^96] | [DiscoAgent: LLM-Based Agents That Discover Context to Operationalize Theory in Trace-Based Learning Analytics](https://arxiv.org/abs/2612.14896) | DiscoAgent是一个基于大语言模型的智能体框架，能够通过与学习环境交互并分析学习者轨迹来自动发现学习情境，进而将理论构念操作化为基于轨迹的指标，大幅减少对专家人工投入的依赖。 |
| [^97] | [One More Step Makes a Difference: Trajectory Shaping via In-Context Self-Guidance for LLM Reinforcement Learning](https://arxiv.org/abs/2612.14890) | TRACE通过让策略利用自身生成的草稿在上下文内进行自我引导来塑形训练轨迹，无需教师或参考解即可在GRPO全失败组场景下提供有效学习信号，从而在FrozenLake和BFCL v4等基准上显著提升最终成功率。 |
| [^98] | [Federated Learning with Locally Learned Spiking Neural Networks](https://arxiv.org/abs/2612.14881) | 该论文提出了一种采用逐层局部学习脉冲神经网络的联邦学习框架，在避免全局反向传播高昂计算成本的同时，实现了适用于边缘设备的节能高效分布式模型训练。 |
| [^99] | [What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection](https://arxiv.org/abs/2612.14875) | 提出内容-风格双视角框架（CSDF），联合利用“写了什么”的内容信息与“怎么写”的风格信息来检测机器修订文本，相比依赖似然或分布统计特征的现有方法，在跨领域、跨任务的分布偏移下具有更强的鲁棒性。 |
| [^100] | [From Trajectories to Skills: Temporal Skill Reuse for Efficient Exploration in Cooperative MARL](https://arxiv.org/abs/2612.14873) | 提出时间性技能复用（TSR）训练时框架，从在线轨迹中动态提取高价值联合动作片段作为时间性技能引导探索，无需额外高层策略且保持去中心化执行，从而提升合作式多智能体强化学习的探索效率。 |
| [^101] | [Recursive Self-Improvement of Large Language Models: A Meta-Analysis](https://arxiv.org/abs/2612.14864) | 该论文首次对大语言模型在可验证数学与编程基准上的权重更新式递归自我改进进行系统性元分析，通过对数几率比框架从数千条研究记录中量化此类自我提升循环所带来的性能增益幅度、变异性及其轨迹规律。 |
| [^102] | [MoSMaVL: Moving Object Segmentation via Motion-Aware Vision-Language Localization](https://arxiv.org/abs/2612.14860) | 该论文提出MoSMaVL框架，将运动目标分割分解为稀疏关键帧上由指令驱动的视觉-语言定位与全视频稠密掩码传播两个阶段，借助任务适配的视觉-语言模型摆脱对预定义类别的依赖，并有效避免对阴影、反射、水流等动态非目标模式的误分割。 |
| [^103] | [Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk Calculation Tools](https://arxiv.org/abs/2612.14857) | 该论文提出了一种由NER和大语言模型信息抽取所增强的两阶段检索增强生成（RAG）流水线，能够自动从电子病历中提取相关信息并判定手术风险计算器的输入查询，从而替代低效昂贵的人工操作。 |
| [^104] | [Lattice operations and negations on dual hesitant fuzzy sets and intuitionistic hesitant fuzzy sets](https://arxiv.org/abs/2612.14855) | 本文通过将对偶犹豫模糊集嵌入直觉犹豫模糊集这一更大的格结构中，解决了其常规运算不构成格的问题，从而在任意有界格上定义了与其约束相容的格运算与否定算子。 |
| [^105] | [Monitorability Is Not Portability: Directed Evidence for Runtime Monitor Reuse](https://arxiv.org/abs/2612.14846) | 该论文证明AI安全监控器无法随底层模型或环境的变化而可靠移植，并提出了SELECT TRUST框架，通过在少量标注样本上直接评估来决定何时可以安全复用监控器。 |
| [^106] | [Agentic Design of Architectural Brick Models](https://arxiv.org/abs/2612.14831) | 该论文提出了一种结合精选建造知识库与砖块抽象评分（BAS）的智能体设计方法，使AI智能体能够将建筑参考特征转化为可编辑的砖块组装模型，并支持设计师通过文本或图像反馈进行引导与修订。 |
| [^107] | [AgentApp: Bridging Personalized and Collective Patterns for Mobile App Usage Prediction via Collaborative LLM Agents](https://arxiv.org/abs/2612.14827) | AgentApp提出了一个云-用户多智能体框架，通过云端集体模式构建器与本地个性化记忆及自适应协作反思机制相结合，将集体行为模式与个人使用习惯融合，显著提升了移动应用使用预测的准确性。 |
| [^108] | [LoRA Scope: Semantic Change Probing for LoRA Search and Evaluation](https://arxiv.org/abs/2612.14821) | 提出LoRA Scope框架，通过探测LoRA在CLIP空间中引起的语义变化，结合LoUPE诊断提示词构建、LoUPE分数评估和LoCAL检索对齐三个组件，实现对LoRA适配器的理解、评估与检索。 |
| [^109] | [Policy Learning under Distribution Shift with Infinite-Dimensional Policy Classes: An Application to Consumer Credit Allocation](https://arxiv.org/abs/2612.14820) | 该论文提出了一种惩罚化分布鲁棒程序（PDRP），通过KL模糊集构建最坏情况目标并采用嵌套有限复杂度筛进行近似，实现了在潜在无限维策略类上的离线策略学习，以应对分布偏移下消费者信贷分配中的策略复杂度选择难题。 |
| [^110] | [Towards Training Compact Encoders on Large Language Model Annotated Labels to Check Disclosures in Financial Reports](https://arxiv.org/abs/2612.14819) | 该论文提出一个流程，离线利用大语言模型从德国商法典生成646项披露义务核查清单并标注超过2万个报告要素数据，进而训练紧凑句子编码器在推理阶段无需任何LLM调用即可自动核查财务报告的披露合规性。 |
| [^111] | [The Shelf Life of LLM Findings](https://arxiv.org/abs/2612.14811) | 本研究对来自八家开发商的20个LLM模型的50项已发表实证发现进行了纵向重新评估，发现其中44%的结论已失效、34%已减弱，揭示了LLM实证研究结论会随模型快速迭代而过时的现象。 |
| [^112] | [Locating and Editing Factual Associations in Graph Transformers](https://arxiv.org/abs/2612.14774) | 本文提出首个面向图Transformer的知识编辑框架，通过因果中介分析定位负责事实关联检索的模块与层，从而实现对图模型事实知识的精准、低成本更新。 |
| [^113] | [A2SI: Designing Agent-to-Software Interfaces](https://arxiv.org/abs/2612.14773) | 该论文提出A2SI智能体-软件接口框架，通过要求应用提供四项语义义务（类型化操作、规范目标、风险层级、实时会话绑定）并配合统一契约运行时实现跨轮次的安全准入控制，在TheAgentCompany基准上性能超越原始脚本方式。 |
| [^114] | [Data-Driven Diagnosis Model Learning through Discretization and Dependency Extraction](https://arxiv.org/abs/2612.14756) | 提出DeepAutoDiag集成方法，通过序列离散化、异常检测与组件依赖提取，从时间序列数据中自动学习诊断模型，以面向拓扑的序列状态表示和直接学到的依赖关系取代专家手工构建与启发式映射。 |
| [^115] | [Bridging Representation and Optimization in Physics-Informed Neural Networks via Spectrum-Aware Feasible Manifold Learning](https://arxiv.org/abs/2612.14753) | 本文提出了一种即插即用的谱感知可行流形学习（SFML）框架，通过解决表示与优化之间的失配问题，显著提升了物理信息神经网络在求解具有多尺度振荡结构的偏微分方程时的性能。 |
| [^116] | [From Software Engineer to Vibe Coder: How LLMs are Redefining Computer Programming](https://arxiv.org/abs/2612.14747) | 本文提出多模态大语言模型编程代理引发了程序员角色的本质性转变，并建立了以认知科学为基础的认知软件工程框架，以应对氛围编程带来的安全性、可维护性与问责制等新挑战。 |
| [^117] | [Governing AI Agent Swarms via Cost-Aware Multi-Task Peer Prediction](https://arxiv.org/abs/2612.14735) | 本论文首次实证研究了基于多任务同行预测的支付机制在治理AI智能体集群中的效果，发现其相比简单的原始一致性或固定支付并无明显准确性优势，且大额奖励会导致智能体系统性地合并不同答案。 |
| [^118] | [Editability Map-Guided Morphing for 4D Gaussian Head Avatar Stylization](https://arxiv.org/abs/2612.14733) | 该论文提出可编辑性图引导形变方法，利用风格化正面图像与带纹理网格构建一致的3D目标监督，并通过逐高斯可编辑性图分别加权目标几何、目标外观与源保持，在保持身份、面部运动和可动画性的前提下实现4D高斯头像的风格化。 |
| [^119] | [Rethinking Capacity in Lightweight 3D Medical Image Segmentation](https://arxiv.org/abs/2612.14732) | 提出MemoryPSI框架，通过参数与知识解耦，将可复用结构知识存入固定大小的持久状态并冻结使用，使轻量级3D医学图像分割在大幅节省计算与显存的同时达到最先进精度。 |
| [^120] | [Verification of Thoughts: Leveraging Intermediate Thoughts for Unsupervised LLM Output Verification](https://arxiv.org/abs/2612.14731) | 该论文提出了一种利用LLM自身推理过程中的中间思维步骤（如思维链）来无监督、可扩展且可解释地自动验证LLM输出事实正确性的评估框架。 |
| [^121] | [Finite-Sample Limits of Clone-Invariant Game-Theoretic AI Evaluation](https://arxiv.org/abs/2612.14727) | 该论文证明博弈论AI评估方法（如偏差评分）在完全信息下的精确克隆不变性并不能保证有限样本噪声下的统计鲁棒性，并通过理论下界与Chatbot Arena真实数据的实验揭示了其可被别名划分操纵的脆弱性。 |
| [^122] | [See Together, Understand Better, Drive Smarter: A Vision-Language Reasoning and Planning Benchmark for Cooperative Autonomous Driving](https://arxiv.org/abs/2612.14725) | 该论文提出了首个面向车-基础设施协同自动驾驶的视觉-语言推理与规划基准CoVL-Bench（包含1万+场景描述和16.4万问答对），并在此基础上开发了融合跨视角定位与自适应交互建模的端到端运动规划框架CoVL-Drive。 |
| [^123] | [Visitor Acceptance of a Hybrid Human-AI Walking Tour](https://arxiv.org/abs/2612.14714) | 本研究通过对马耳他瓦莱塔混合人机徒步导览的试点实验，揭示了“满意-偏好悖论”——97%的游客对体验评价积极但多数仍偏好纯人工导游，且驱动满意度和偏好的关键因素是与历史人物LLM化身的准社会互动而非技术无缝性。 |
| [^124] | [Unleashing SNNs for Object Detection with Time-Modulated Neuron and Dual-Stream Spiking Attention](https://arxiv.org/abs/2612.14713) | 提出了全脉冲目标检测器SpikeDet，通过时间调制的TM-LIF神经元增强表征精度，并采用双流脉冲注意力机制以线性复杂度实现高效空间语义建模，使SNN在目标检测任务上达到最先进性能。 |
| [^125] | [From AI-ready to Agent-ready: Towards New Paradigm of Scientific Data Sharing in Agentic AI Era](https://arxiv.org/abs/2612.14701) | 该论文提出了“智能体就绪科学数据”的新概念及PACT原则，并据此设计了面向智能体AI时代的科学数据共享服务新范式。 |
| [^126] | [Measuring Visitor Attention through Kiosk Interaction Logs](https://arxiv.org/abs/2612.14695) | 该研究证明，无需摄像头、眼动设备或个人数据，仅凭博物馆触摸终端的匿名缩放与平移交互日志，即可重建访客对卡拉瓦乔画作《圣哲罗姆写作》的注意力分布图。 |
| [^127] | [Replacing QKV with a Comparison Operator](https://arxiv.org/abs/2612.14672) | 该论文提出用一个共享网络评估的单个反对称比较算子完全取代QKV注意力机制，无需依赖训练即可实现精确守恒与平移不变性，守恒残差比注意力基线小500万倍。 |
| [^128] | [Enhancing Multimodal Emotion Recognition with Swin Transformers and Dynamic Weighted Gating for Federated Learning on Edge Devices](https://arxiv.org/abs/2612.14667) | 本文提出SWIN-DWG多模态情感识别流水线，通过交替交叉注意力与自注意力机制在EAV数据集上达到79.24%的准确率，并提出non-IID多模态数据划分标准和FedSAP联邦学习框架，在NVIDIA边缘设备上实现了有效部署。 |
| [^129] | [AI That Belongs to Us: Finding Common Ground in a Swiss Public Dialogue](https://arxiv.org/abs/2612.14658) | 瑞士国家AI对话（SNAD）通过1,314名多语言参与者的公众咨询发现，公众在AI主权控制、用户数据本地化和重大决策的人类权威等议题上达成了稳定共识，而大多数分歧存在于群体内部而非群体之间。 |
| [^130] | [VEC-TTA: Visual-Evidence-Calibrated Test-Time Adaptation for Compact Multimodal Language Models](https://arxiv.org/abs/2612.14657) | 该论文提出VEC-TTA框架，通过查询条件证据激发与不变证据巩固等模块配合临时低秩更新，在冻结主干网络的前提下，使紧凑型多模态语言模型的测试时自适应答案真正由与查询相关的视觉证据驱动，解决了模型忽视视觉证据、证据改变后答案不变的问题。 |
| [^131] | [RoboEscape: A Physical Escape-Room Benchmark for Diagnosing Dual-System VLAs](https://arxiv.org/abs/2612.14646) | 该论文提出RoboEscape，一个基于Isaac Sim的物理密室逃脱基准，通过在子目标交接处分别替换规划器或执行器，并结合六个人类评定的难度轴，来区分诊断双系统VLA中规划与执行层面的失败原因。 |
| [^132] | [Class-Aware Fuzzy Prototype-Based EEG Workload Classification with Cross-Subject and Cross-Session Generalization](https://arxiv.org/abs/2612.14632) | 该论文提出一种类感知模糊多原型框架，通过为每个工作负荷类别学习多个可学习原型并基于模糊隶属度进行类条件证据聚合，以应对脑电信号中的三重不确定性，实现跨被试与跨会话的泛化工作负荷分类。 |
| [^133] | [Which Rules Govern Which Actions: Specification Modeling of Agent Skills](https://arxiv.org/abs/2612.14628) | 提出 Remit 规范建模方法，结合静态代码分析、LLM 与人工审查来建模智能体技能的声明规则及其适用范围，使 LLM 在 20 个真实技能包上的回答准确率从约 70% 提升到 86% 以上。 |
| [^134] | [DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning](https://arxiv.org/abs/2612.14618) | 提出DNOF模型，通过为每棵树配备独立的特征门控网络生成依赖输入的多样化特征子空间，并结合共享参数的统一斜决策网络构建斜树集成，有效解决了高维小样本表格学习中学习不稳定与泛化差的问题。 |
| [^135] | [GeoHyper: A Geometry-Constrained Hypernetwork for Context-Conditioned LoRA Generation in Multimodal Jailbreak Defense](https://arxiv.org/abs/2612.14611) | 首个多模态越狱防御框架GeoHyper，通过几何约束超网络从图像-文本联合上下文为每个请求生成自适应LoRA更新，解决了孤立安全参考信号在复杂攻击上下文下被削弱的问题。 |
| [^136] | [SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation](https://arxiv.org/abs/2612.14607) | 提出独立纯CUDA渲染引擎SpatialRT，将物理仿真与视觉渲染完全解耦，实现照片级真实感具身仿真超过200倍的加速，并配套发布连通街道、空域与室内空间的城市规模交互式世界SpatialWorld。 |
| [^137] | [Automated Diagnosis and Repair of Failing Tests in Continuous Integration: A Production System](https://arxiv.org/abs/2612.14604) | 该论文提出了一个在生产持续集成环境中利用LLM代理自动诊断并修复失败端到端测试的系统，通过置信度评估和统计规则确认修复有效性，成功解决了流水线中220个不同的测试失败。 |
| [^138] | [VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents](https://arxiv.org/abs/2612.14598) | 本文提出无损且无需重新训练的VistaSpec框架，通过轮次感知上下文压缩和视觉门控特征校正两个维度管理智能体历史，解决了长程多模态智能体中推测解码加速效果随交互轮次累积而持续衰退的问题。 |
| [^139] | [Code-Native Visual Intelligence](https://arxiv.org/abs/2612.14575) | 该论文提出了代码原生视觉智能（CVI）这一第三种视觉范式，让多模态大语言模型无需外部视觉模型，直接通过编写对像素计算并在固定画布上绘制的独立程序来解决视觉任务，并揭示出视觉知识与视觉能力的本质区别，其最强模型在指代与推理分割任务上超越了专用模型。 |
| [^140] | [Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement](https://arxiv.org/abs/2612.14564) | 提出残差思维注入（RTI）这一免训练方法，通过将软词元与硬词元嵌入之间的不确定性差分注入 Transformer 残差流，有效保留并利用模型的不确定性信号来增强大语言模型的推理能力。 |
| [^141] | [ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization](https://arxiv.org/abs/2612.14550) | 该论文提出ALEX框架，通过复杂度感知的动态工作流路由和一致性驱动的证据优化，解决了现有法律RAG系统推理深度不匹配和证据不连贯的问题。 |
| [^142] | [GazeMem: Gaze-Guided Object Memory for Long Egocentric Video Question Answering](https://arxiv.org/abs/2612.14510) | 提出GazeMem，一种利用佩戴者视线来选择需要详细记录的物体，并在注视时刻前后跟踪收集互补视角以构建可检索物体记忆的方法，从而增强长时自我中心视频问答系统的能力。 |
| [^143] | [Multimodal Intent Modeling in Visual Analytics: Channels, Context, and Interpretation Before and After LLMs](https://arxiv.org/abs/2612.14499) | 本文提出了一个通过四个问题来定位可视化分析中分析师意图与系统解读之间“解释鸿沟”的框架，并据此对LLM出现前后的119个系统与研究进行编码和比较。 |
| [^144] | [Hybrid Episodic-Recurrent Memory-Augmented Vision-Language-Action Models for Long-Horizon Manipulation](https://arxiv.org/abs/2612.14495) | 该论文提出HERM-VLA，通过将循环工作记忆与基于查询依赖检索的细粒度情景记忆相结合的混合记忆架构，解决了VLA模型在长时程机器人操作中难以兼顾时间连续性与任务相关证据保留的记忆瓶颈问题。 |
| [^145] | [Modeling What's Fake, Not What's Real: One-Class AI-Music Detection](https://arxiv.org/abs/2612.14491) | 该论文提出直接建模AI生成音乐的分布而非真实音乐的分布来实现单类AI音乐检测，证明仅在AI音乐上训练的流模型即可达到与判别式模型相当的检测性能，且无需对真实音乐进行密度估计。 |
| [^146] | [Label-Free Consistency Correction for Weak-to-Strong Generalization](https://arxiv.org/abs/2612.14482) | 该论文提出一种无标签的一致性校正机制，利用独立于弱模型的语义约束检测弱教师预测的不一致性，并通过马尔可夫与拉普拉斯算子形式化及极小极大校正求解，为弱到强泛化中弱标签校正所带来的风险降低提供了可计算的下界。 |
| [^147] | [Graph-grounded LLM Agent for Self-evolving Analog Testbench Generation](https://arxiv.org/abs/2612.14480) | 该论文提出一种基于图的大语言模型智能体框架，通过分层图表示与有限时域马尔可夫决策过程建模来生成模拟测试平台，并借助验证经验积累与跨电路决策先验迁移实现无需参数更新的自演化改进，达到76.42%的已验证关键性能指标覆盖率。 |
| [^148] | [HeteroGS : Heterogeneous GPU-DLA Acceleration for Real-Time 3D Gaussian Splatting on Edge Devices](https://arxiv.org/abs/2612.14477) | HeteroGS提出了一种异构GPU-DLA加速流水线，通过低分辨率渲染结合异步DLA超分辨率技术，解决了光栅化瓶颈问题，在边缘设备上实现了实时3D高斯泼溅渲染。 |
| [^149] | [Find the Structure, Solve the PDE: Autonomous Reasoning in High Dimensions](https://arxiv.org/abs/2612.14471) | 本文提出一种自主推理机制及AI系统，仅凭问题陈述即可自动发现高维偏微分方程的可解表示结构，在最多100维的34个问题中几乎全部成功恢复精确公式或化归为一维积分。 |
| [^150] | [Hierarchical Central Pattern Generators for Zero-Shot Multi-Task Transfer of Evolved Morphologies and Controllers](https://arxiv.org/abs/2612.14470) | 本文提出一种三层分层中枢模式发生器（CPG）架构，使进化得到的机器人形态与控制器无需重新优化即可零样本迁移到路径跟踪、物体搬运等多种复杂任务，且对Gymnasium ant和Unitree Go1等已知形态同样适用。 |
| [^151] | [FINCH 2.0: Knowing When Not to Answer in Conversational Financial Text-to-SQL](https://arxiv.org/abs/2612.14463) | 本文提出FINCH 2.0——一个大规模对话式金融Text-to-SQL基准，首次将每轮“回答、请求澄清或拒绝”的决策与复合查询及对抗性变体相结合，并发现开源模型虽能可靠拒绝无法回答的问题，却很少主动请求澄清。 |
| [^152] | [Physics-Informed Fine-Grained Alignment for Structure Elucidation in Mass Spectrometry](https://arxiv.org/abs/2612.14462) | 该论文提出PiFA框架，利用基于物理的碎裂模拟器重建谱峰与分子局部裂解亚结构之间的细粒度对应关系，克服了现有对比学习方法全局粗粒度对齐且缺乏物理碎裂引导的缺陷，从而实现更精准的质谱分子结构解析。 |
| [^153] | [Beyond Closed Vocabularies:A Benchmark for Continual Knowledge Tracing](https://arxiv.org/abs/2612.14457) | 该论文提出了一个动态题目增量的持续知识追踪基准，将题目词表的可见性形式化为需要显式声明的评测协议约定，并证明在控制条件下全局词表策略与共享OOV策略的性能差异几乎为零。 |
| [^154] | [EXSM: A Compiled Physical Self-Model Framework for Embodied Foundation Models](https://arxiv.org/abs/2612.14455) | 该论文提出EXSM，首个面向具身基础模型的编译式物理自模型框架，通过从URDF、物理定律库和控制器配置编译出可执行、带类型的自模型并进行身体-世界联合在线推断，使冻结的通用机器人策略无需目标机器人重训练即可适应新身体，并将状态估计RMSE降低4倍。 |
| [^155] | [QuMUSE: Generative Pretraining from Local Measurements for Characterizing Quantum Many-Body Ground States](https://arxiv.org/abs/2612.14451) | QuMUSE是一个以局部测量为输入的生成式基础模型，通过变分自编码器与条件潜空间流模型学习统一且可复用的量子多体基态表示，从而跨越不同尺度与晶格几何的哈密顿量族实现基态表征与生成。 |
| [^156] | [Double Take: Verifiable Perception Data and Multi-Turn GRPO for Visual Self-Reflection](https://arxiv.org/abs/2612.14444) | 本文为Qwen2.5-VL-7B构建了可验证感知数据集VeriPercept-9k以及涵盖SFT与GRPO的强化学习训练流程，在不损害通用能力的前提下显著提升了模型的视觉自我反思能力，使BLINK宏平均准确率提升3.7个百分点。 |
| [^157] | [Dynamics-Supervised Continuous Action Learning](https://arxiv.org/abs/2612.14443) | 本文提出DSAL方法，首次将连续性引入监督层，利用常微分方程的闭式解析解作为任意时刻无积分误差的监督信号，解决机器人模仿学习中连续动作学习的问题。 |
| [^158] | [CTC-Based Token-to-Frame Knowledge Distillation for End-to-End Speech Translation](https://arxiv.org/abs/2612.14442) | 该论文提出一种基于CTC对齐的词元到帧跨模态知识蒸馏框架，将文本词元与语音帧细粒度对齐，从而实现从文本编码器到语音编码器的细粒度语义知识迁移，提升端到端语音翻译效果。 |
| [^159] | [SATO: A Scheduling Harness for Turning SOPs into Single-Worker Work Orders](https://arxiv.org/abs/2612.14434) | SATO是一个利用通用大语言模型将标准作业程序转化为单人工作单的调度框架，能在八小时班次限制下智能安排批次间的任务切换与安全暂停点，将固态发酵准备的排程从六个班次优化压缩到五个。 |
| [^160] | [Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated](https://arxiv.org/abs/2612.14433) | 该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。 |
| [^161] | [ShadowSched: Optimizing LLM Scheduling Continually with In-Production Shadow Simulation](https://arxiv.org/abs/2612.14428) | ShadowSched通过将生产网关请求复制到全规模CPU模拟集群进行影子仿真验证，持续自动调优阿里云百炼各集群的LLM请求调度策略，解决了仿真验证不可靠与策略更新滞后于生产的问题。 |
| [^162] | [NablaEngine: Efficient Differentiable Simulation with Exact Gradients of Convex Soft-Contact Dynamics for Robotics](https://arxiv.org/abs/2612.14423) | NablaEngine 是一个 GPU 物理引擎，通过收敛接触求解的隐式微分与碰撞几何逐位重放相结合，为 MuJoCo 凸软接触动力学提供精确梯度的高效可微仿真，且现有 MuJoCo 模型无需修改即可直接使用。 |
| [^163] | [HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV](https://arxiv.org/abs/2612.14420) | HiDraft提出了一种无需训练、无损的长上下文投机解码方法，通过目标模型注意力选择远处上下文页面并配合层级式草稿KV缓存（未选中页面存于主机DRAM），让滑动窗口草稿模型在保持原有内存和时间开销的同时获取远处上下文，解码速度最高提升2.6倍。 |
| [^164] | [Large Language Models Can Edit Robot Policies in Weight Space](https://arxiv.org/abs/2612.14417) | 提出了EDIT框架，让大语言模型在推理时直接修改已部署机器人运动策略的权重，无需重新训练即可产生新行为并从传感器或执行器故障中恢复。 |
| [^165] | [Transformal: Towards Semantically Faithful Formal Repository Translation in the Wild](https://arxiv.org/abs/2612.14408) | 该论文提出了无需参考答案的基于反例的忠实性度量方法（CEF），并构建了由四阶段程序分析工具支持的 LLM 智能体 Transformal，用于检验形式化仓库在不同证明系统之间翻译的语义忠实性。 |
| [^166] | [Safety Gates for Vision Language Agents That Act on Screenshots](https://arxiv.org/abs/2612.14401) | 该论文提出一种两阶段视觉安全门控，利用快速图像-文本编码器处理明确情况、仅将模糊点击交由视觉验证器，并通过“学习后测试”校准路由阈值，确保视觉语言智能体实际执行的意外点击以高概率低于设定的风险限制。 |
| [^167] | [Four-Boundary Assurance for Authorization Compilation Across Data Platforms](https://arxiv.org/abs/2612.14398) | 该论文提出 4BAC 框架，通过在 Cedar 语义、可执行目标模型、运行中求值器以及随时间演化的已部署授权状态这四个边界上进行一致性验证，确保授权策略在跨平台编译翻译与部署权限漂移过程中语义保持不变。 |
| [^168] | [Adaptive Policy Orchestration Across Temporal Boundaries in BVR Air-Combat Simulation](https://arxiv.org/abs/2612.14393) | 本文在部分可观测的超视距空战仿真器中对回合内与回合间两种时间边界的自适应策略切换进行了配对研究，通过定时分层有限状态机（T-HFSM）与显式共享状态契约实现回合内保持状态的策略交接，并采用贝叶斯方法实现回合间策略适配。 |
| [^169] | [ASAP-3R: Towards Training-Free Extreme Sparsity in Geometric Foundation Models](https://arxiv.org/abs/2612.14391) | 提出无需训练的方法ASAP-3R，通过将相似查询聚类并让每个查询仅关注其所属簇的最关键键，实现几何基础模型全局注意力的极端稀疏化，在DA3和VGGT-Ω上达到最先进或具竞争力的精度。 |
| [^170] | [Loom: Leveraging In-situ Smart Speakers for Scalable Neural Floorplan Inference](https://arxiv.org/abs/2612.14390) | Loom是首个无需用户主动干预、仅利用家用智能音箱的稀疏静态声学信号，并通过物理引导的条件生成模型与代理网络建模声学传播来推断室内户型图的神经推断系统。 |
| [^171] | [RoboMemo: Semantic-Guided Online Memory for Long-Horizon Vision-Language-Action Policies](https://arxiv.org/abs/2612.14388) | RoboMemo提出了一种语义引导的在线记忆框架，通过轻量级状态头预测任务相关变化的出现时机，并将记忆维护与策略执行相耦合，从而解决长时程操作中非马尔可夫性的记忆记录与利用问题。 |
| [^172] | [GMM-RAG:A Cross-Modal Retrieval-Augmented Generation Framework via Graph Enhancement and Unified Multimodal Embedding](https://arxiv.org/abs/2612.14382) | 该论文提出GMM-RAG框架，通过知识图谱增强与统一多模态嵌入，将文本、图像、视频等多种模态映射到共享高维语义空间，弥合跨模态语义鸿沟，从而提升检索增强生成的跨模态检索精度。 |
| [^173] | [Dataset as Policy: Generalizing Dexterity through Agentic Composition](https://arxiv.org/abs/2612.14378) | 提出DaP框架，将300小时人类遥操作演示切分为接触片段并构建图结构，由基于大语言模型的编程智能体在图上规划路径并改编、组合这些接触运动，从而无需重新采集演示或训练即可将灵巧操作泛化到新任务。 |
| [^174] | [Bridging the Gap between Theory of Mind and Action in LLMs](https://arxiv.org/abs/2612.14374) | 论文提出ToMA基准以揭示大语言模型中心理理论推断与行动选择之间的“知行差距”，并证明在行动选择中显式引入ToM信息的引导策略能有效缓解这一差距。 |
| [^175] | [StreamST: Real-Time Streaming Space-Time Video Super-Resolution with Diffusion Models](https://arxiv.org/abs/2612.14373) | StreamST是首个基于扩散模型的实时流式时空视频超分辨率框架，通过块因果建模、单步高分辨率恢复、滚动参考记忆和图像先验蒸馏技术，实现了对连续视频流的实时空间分辨率与帧率双重提升。 |
| [^176] | [Koopman Flow Maps: Mode Structure for Flow Map Matching](https://arxiv.org/abs/2612.14356) | 本文提出基于Koopman模态分解的结构化参数化方法——Koopman流映射（KFM），将流映射匹配的各类标准损失函数统一到同一自洽性度量下，并在图像生成任务上以相同训练预算优于非结构化方法。 |
| [^177] | [DuplexWorld-Omni: Live benchmarking of full-duplex audio-visual agents on everyday tasks](https://arxiv.org/abs/2612.14354) | 提出了DuplexWorld-Omni基准，通过五个模拟环境中的360个三阶段任务，对全双工视听智能体在不断演变环境中的实时视听感知与工具使用能力进行评估。 |
| [^178] | [Talking to Your Home's Data: Label-Free Question Answering over Ambient Sensor Data with HomeAsk](https://arxiv.org/abs/2612.14346) | 该论文提出了HomeAsk系统，通过定义人类活动检索（HART）新任务，实现用户以自然语言直接对环境式智能家居传感器数据进行无标签的问答、检索与行为判断，并能识别传感器无法回答的问题。 |
| [^179] | [RayWrist: Geometry-Guided Wrist-Token Completion for Frozen Vision-Language-Action Models](https://arxiv.org/abs/2612.14342) | RayWrist提出一种几何引导的适配器方法，通过以工具为中心的裁剪和沿腕部相机光线聚合空间特征，为冻结的视觉-语言-动作模型补全缺失的腕部令牌，无需深度传感或额外相机，且在LIBERO基准上超越原生微调性能。 |
| [^180] | [Perturbation-Prior Routing Regularization for Sparse Visual Expert Adapters](https://arxiv.org/abs/2612.14334) | 提出了一种以扰动类别为条件的逐层路由正则化方法Ordered CESE，利用干净视图的参考专家身份对路由概率进行锚定与上下界约束，从而改进稀疏视觉专家适配器的路由行为，且仅在训练时生效、推理时保持架构不变。 |
| [^181] | [Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects](https://arxiv.org/abs/2612.14333) | 该研究发现大语言模型中的情感激活引导可以跨语言迁移——语言间共享的情感几何结构使得非母语（如英语）的情感向量在孟加拉语、印地语、斯瓦希里语等低资源语言上也能达到甚至超过母语向量的引导效果，且不改变输出语言。 |
| [^182] | [Back to Structure: Refining Object State Predictions in World Models with Latent Graph Representations](https://arxiv.org/abs/2612.14321) | 提出 RelWorld——一种无需重训练宿主模型的图结构插件，通过潜在图表示显式建模物体依赖关系，从输入侧和输出侧双端适配，从而优化预训练世界模型的物体状态预测。 |
| [^183] | [IntentSep: Semantic Intent-Guided Speech Separation with Contrastive Alignment](https://arxiv.org/abs/2612.14316) | IntentSep 创新性地将大语言模型推断出的高层交际意图作为监督信号引入语音分离，通过 FiLM 将语义嵌入注入 SepFormer 主干并结合对比音频-文本对齐目标，从语义层面提升真实对话场景下的分离效果。 |
| [^184] | [Collision Avoidance Driving Behavior Reference Models (CA-DBRMs): An emerging safety tool for ADS researchers, developers and regulators](https://arxiv.org/abs/2612.14304) | 本文总结了2026年自动交通研讨会关于碰撞规避驾驶行为参考模型（CA-DBRMs）的讨论成果，指出该模型可将UNECE法规中“合格且谨慎的人类驾驶员安全水平”概念具体化，用于定义基于场景碰撞规避测试中的可预防边界，但该新兴领域仍需进一步研究和共识构建以走向成熟。 |
| [^185] | [SpireNet: Search-Free Reinforcement Learning across Six Characters in Slay the Spire 2](https://arxiv.org/abs/2612.14299) | SpireNet通过无搜索的异步强化学习训练出六套角色专属策略，在《杀戮尖塔2》原版引擎中以贪心方式部署，六角色在进阶10难度下取得了91.83%的整体胜率。 |
| [^186] | [Closed-Upper-Half-Plane Mode Stability for the Linearized Einstein--Maxwell Equations on Subextremal Kerr--Newman Black Holes](https://arxiv.org/abs/2612.14297) | 该论文证明了亚极端Kerr-Newman黑洞上线性化爱因斯坦-麦克斯韦方程在闭上半平面内的模稳定性，并将零频平稳模分类为对应黑洞质量、电荷和自旋参数的线性化变化。 |
| [^187] | [Hierarchical Probing of Cognitive Biomarkers: Acoustic-Phonetic Signal Extraction in Speech Transformers](https://arxiv.org/abs/2612.14296) | 本文通过对wav2vec 2.0的十二个transformer层进行分层探测，并比较静音保留与去除对痴呆症检测的影响，确定了最具判别力的特征嵌入层级以及静音信息在认知衰退检测中的作用。 |
| [^188] | [Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models](https://arxiv.org/abs/2612.14284) | 该预注册研究表明，文档布局复杂度评分（如MSRI）并不能预测廉价文本抽取是否会造成内容损失，因此不适合作为在小型语言模型与更大模型之间进行路由的信号。 |
| [^189] | [Anymotion: A Dataset, Benchmark, and Baseline for Controllable Human Motion Editing](https://arxiv.org/abs/2612.14282) | AnyMotion构建了包含104万编辑四元组的大规模数据集HME-1M和分层标签体系，并提出骨架思维链（SCoT）两阶段框架，实现了开放世界中高度可控且身份一致的人体运动编辑。 |
| [^190] | [AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference](https://arxiv.org/abs/2612.14279) | AtFree提出了一种无需目标模型注意力信号、隐藏状态或KV缓存内容的输入侧证据选择方法，在预填充之前移除低效用上下文，从而加速长上下文LLM推理。 |
| [^191] | [TACT: Tactile Adaptive Control by Tuning Generative Noise for Dexterous Hands](https://arxiv.org/abs/2612.14276) | 提出TACT方法，通过沿固定力轴调节流匹配策略的初始生成噪声，实现对灵巧手抓握力的自适应控制，使机器人能依据触觉反馈应对演示之外的负载、摩擦和物体脆弱性变化。 |
| [^192] | [Data-Efficient Attribute Classification for Wildlife Re-Identification with Vision Foundation Models](https://arxiv.org/abs/2612.14262) | 该论文提出用SAM 3和冻结的DINOv3视觉基础模型嵌入动物图像、仅训练轻量级CPU分类器，从而在仅有66至1,560条标注的数据下即可达到接近全量数据训练的性能，摆脱了传统野生动物重识别预处理中为每个任务和物种单独进行GPU训练的需求。 |
| [^193] | [Revolta: A Multi-ISA Framework for Verifying Machine Learning Kernels](https://arxiv.org/abs/2612.14258) | Revolta是一个与加速器无关的多ISA机器学习内核验证框架，通过事件图与类型化表达式的共享表示，支持异步执行、竞争检测以及位操作和数学近似等生产级优化模式的验证。 |
| [^194] | [Average Forgetting Hides Individual Leaks: Risk-Sensitive Constrained Unlearning for Language Models](https://arxiv.org/abs/2612.14254) | 提出风险敏感遗忘（RSU）框架，通过SmoothMax或CVaR对每条数据的泄露风险施加显式预算约束，揭示了并解决了传统平均遗忘优化掩盖个体数据泄露的问题。 |
| [^195] | [ATLAS: Agentic Template-Centric Log Search for Interactive Root Cause Analysis](https://arxiv.org/abs/2612.14245) | ATLAS提出了一种以日志模板而非原始日志行为基本检索单元的智能体式日志搜索框架，结合专用的LogEmbed对比编码器与混合检索策略，显著提升了根因分析中日志检索的语义灵活性与准确性。 |
| [^196] | [Rolling KV Caches for Efficient Streaming Inference of Time-Series Foundation Models](https://arxiv.org/abs/2612.14237) | 提出一种基于环形缓冲区的滚动KV缓存机制，通过有界过时性分析实现时间序列基础模型流式推理中KV状态的跨窗口安全复用，在TimesFM-3.0上以5.2至6.6倍的延迟降低达到与全量重计算相当的精度。 |
| [^197] | [CEPlace: Nonsmooth Global Placement via Collapse-Expand Alternation](https://arxiv.org/abs/2612.14236) | 提出非光滑全局布局框架CEPlace，利用学习型宏感知模型构建初始布局并纠正大规模错位，再通过收缩-扩张两步交替策略直接优化半周长线长与网格溢出指标。 |
| [^198] | [QUASAR: Query-Adaptive Sparse Attention with Recovery for Video Generation](https://arxiv.org/abs/2612.14231) | QUASAR通过查询自适应的块相关性评分选择关键KV块进行精确计算，并利用恢复机制估计未选中块的贡献，从而在视频生成中实现更优的稀疏注意力速度-精度权衡。 |
| [^199] | [TIPBO: TabPFN-Informed Priors for High-Dimensional Bayesian Optimization](https://arxiv.org/abs/2612.14220) | 该论文提出TIPBO，利用TabPFN构建信息先验以提升高维贝叶斯优化性能，并揭示现有HDBO基准的几何偏差会使方法比较失真，重评估显示标准GPBO仍具高度竞争力。 |
| [^200] | [TMerge: Serializable Execution for Concurrent AI Agents at Parallel Speed](https://arxiv.org/abs/2612.14219) | TMerge 通过在最新已提交的工作空间上重放廉价的工具调用、同时复用昂贵的模型调用来正确合并并发智能体在隔离工作空间中的工作，从而以接近并行的速度实现可串行化的多智能体与人机协作执行。 |
| [^201] | [TESS: Template-Enhanced Speculative Sampling for High-Performance LLM Inference](https://arxiv.org/abs/2612.14213) | TESS利用金融、医学等领域输出中固定模板部分作为草稿token进行投机采样，无需额外训练或内存开销即可加速大语言模型推理，并支持用户自定义建议token。 |
| [^202] | [Budget-Conditioned Operator Scheduling for Language Model Program Search](https://arxiv.org/abs/2612.14209) | 本文提出预算条件算子调度（BCOS），一种在token和请求预算约束下为语言模型程序搜索进行算子调度的滚动时域策略，并强调修复和变异等操作需要更大的提示词预算预留，但实验显示其表现略逊于单步策略和LinUCB基线。 |
| [^203] | [Toward Trustworthy Risk Detection: Evaluating Prompting Strategies for Compact Vision-Language Models](https://arxiv.org/abs/2612.14206) | 该研究系统评估了三种紧凑型开源视觉-语言模型在零样本监控视频风险检测任务中的四种渐进式提示策略，发现采用保障型提示的InternVL取得最佳性能（平衡准确率0.886、MCC 0.733），同时揭示了不同模型对提示策略敏感性存在显著差异。 |
| [^204] | [Metamorphic and Reference-Free Evaluation of a Hybrid LLM Causal Discovery Pipeline on Alzheimer's Cohorts](https://arxiv.org/abs/2612.14201) | 提出了一种无需参考图的混合大语言模型因果发现管线评估方法，通过统计变量对的未决定数量衡量大语言模型的参与空间，并用交换两个变量顺序的变异测试（交换测试）来暴露其错误答案，最后在两个真实的阿尔茨海默病队列上进行了验证。 |
| [^205] | [Optimizing Tutor LLMs for Pedagogy While Maintaining Student Engagement](https://arxiv.org/abs/2612.14193) | 该论文提出让辅导大语言模型在强化学习训练中与一个模仿真实人类、可能随时失去兴趣并退出对话的用户模型互动，并通过参与度与教学相结合的奖励，使辅导模型在遵循良好教学法的同时有效维持学生参与度、避免过度泄露答案。 |
| [^206] | [How Missing Labels Change Focal-Loss Comparisons in Pedestrian Attribute Recognition](https://arxiv.org/abs/2612.14191) | 该研究发现将未标注属性当作负样本会显著影响行人属性识别中二元交叉熵与焦点损失的性能比较——排除缺失标注条目可使macro-F1提升1.31至4.00个百分点，并使最优焦点损失超参数从alpha = 0.50变为alpha = 0.75。 |
| [^207] | [Skill Discovery as a New Mode of Transcendence in AI models](https://arxiv.org/abs/2612.14182) | 该论文将“技能发现”形式化为AI超越性的一种新模式，提出了基于排序轨迹的可控检验框架，并证明模型可以在模仿、温度采样及测试时奖励反馈下发现真正新颖的技能，有时甚至能选出优于专家闭包内所有解的新方案。 |
| [^208] | [Out of Nowhere: Geometry-Grounded, Training-Free Insertion of Vulnerable Road Users for Stress-Testing Driving Models](https://arxiv.org/abs/2612.14180) | 提出了一种无需训练、基于几何约束的流水线，可按照测试协议将弱势道路使用者插入真实驾驶视频，并自动生成完整的真值标注（2D/3D位置、遮挡掩码、出现帧与碰撞时间），从而对驾驶模型进行安全压力测试。 |
| [^209] | [NOVA: Neural Observation for Informative-Redundant View Auditing in Learning with Noisy Labels](https://arxiv.org/abs/2612.14176) | 提出NOVA框架，通过将神经元重要性传播扩展到噪声监督并在神经元/通道粒度上审计早期学习效应，实现了利用整个网络信息来区分干净样本与噪声样本，突破了以往仅在分类器输出或特征层利用早期学习效应的局限。 |
| [^210] | [RadXAI: Evidence-Grounded and Verifiable Reasoning for Medical VLMs Using Radiology Data](https://arxiv.org/abs/2612.14150) | 该论文提出RadXAI框架，在CheXpert Plus语料库上将视觉检索增强生成（VRAG）与LLaVA 1.5-7B结合，通过受控探测协议直接测量幻觉，实现胸部X光视觉问答与医学报告生成中的证据支撑和可验证推理，从而减少医学VLM的幻觉。 |
| [^211] | [SoLO: Single-lookahead Latent Humanoid cOntroller for Robust Trajectory Tracking](https://arxiv.org/abs/2612.14127) | SoLO 仅用一个相对人形机器人的前瞻目标点作为唯一指令，在冻结的潜在技能先验上让策略自主学习加速、转弯与恢复，实现鲁棒的轨迹跟踪，并可通过速度到前瞻距离的多项式映射兼作速度跟踪器。 |
| [^212] | [The Agent Runs in Ring 3: An Operating System Kernel for LLM Agents (AaOS)](https://arxiv.org/abs/2612.14107) | 本文提出 AaOS——首个将 LLM 智能体当作不可信程序运行的操作系统内核，它把智能体置于环 3，由内核层根守护进程依据确定性规则（而非模型生成的文本）裁决每一次操作效果，从而在智能体之外抵御提示注入等攻击。 |
| [^213] | [Ultralytics Tracker: Online Multi-Object Tracking with Detector-Native Appearance and Motion Uncertainty](https://arxiv.org/abs/2612.14102) | Ultralytics Tracker 直接复用检测器特征进行外观重识别并在线建模外观与运动的不确定性，无需额外的编码器或训练，在多个数据集的 IDF1 和 HOTA 指标上领先且延迟最低。 |
| [^214] | [Living, Governed Agent Memory in PostgreSQL (post-graph-rag) - Continuous-Time Decaying Signals, Concept Overlays, and Self-Auditing Ontologies](https://arxiv.org/abs/2612.14093) | 该论文提出 post-graph-rag，在单个 PostgreSQL 数据库中通过连续时间半衰期衰减信号、三层概念叠加与自审计本体、以及仅 UPDATE 的墓碑式最小权限治理这三层可加机制，解决智能体长期记忆在索引后随时间失效、来源撤回和历史丢失的问题。 |
| [^215] | [Instruction Distillation for Startup Pitch Ranking: LLMs as a Scalable First-Pass Filter](https://arxiv.org/abs/2612.14092) | 该论文提出“指令蒸馏”方法，让LLM仅从专家委员会的少量原始评审意见中自动提炼出隐含的评判标准与评分尺度，无需专家显式陈述，即可使LLM以与专家委员会高度一致的方式（榜单顶部一致性达0.92）对创业路演进行可扩展的初筛排序。 |
| [^216] | [ReCAST: Long-Horizon Multi-Turn Image Editing via Sequential Resampling](https://arxiv.org/abs/2612.14085) | ReCAST通过构建多轮高保真编辑轨迹数据集并采用顺序重采样的监督训练策略，解决了多轮图像编辑中误差累积导致的渐进性视觉漂移问题。 |
| [^217] | [Creation Method of Komorebi Design Using Deep Learning and Evolutionary Algorithm](https://arxiv.org/abs/2612.14083) | 本研究提出了一种结合深度神经网络与进化算法的定性优化方法，以“木漏日”风格设计为主题验证了损失值与人类主观评价之间的强相关性。 |
| [^218] | [GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with Goal-Conditioned World Models and Anytime-Valid Tests](https://arxiv.org/abs/2612.14080) | GAIT利用自监督训练的目标条件世界模型对智能体行为进行逆向规划评分，并通过累积似然比的任意时有效e-过程（Ville不等式保证全程误报率有界）来检验行为是否符合声明意图，一旦证据越阈即拦截后续动作。 |
| [^219] | [Locking and Unlocking Modules: Contextual Inference From Motor Learning for Adaptive Agents](https://arxiv.org/abs/2612.14069) | 该论文提出因子化情境推断（FCI-F），借鉴运动学习的“误差归因”机制，通过粘性情境记忆与联合后验来锁定或解锁各模块，使智能体在共享误差混杂的情况下仅对出错模块进行门控在线修正，从而保护已准确的模型不被覆盖。 |
| [^220] | [The Factorization Was the Circuit: Chinese Remainder Theorem in Transformers](https://arxiv.org/abs/2612.14046) | 该论文通过逆向工程揭示，在模幂运算任务上经历顿悟后完美泛化的小型Transformer，其涌现算法是先将对数乘积重写，再利用中国剩余定理把指数按 $q=p-1$ 的各素数幂因子拆分到独立的傅里叶频带中并行计算余数并在输出层重组，且所用的关键频率集合是完全确定性的。 |
| [^221] | [Verified Automation of Input/Output Logics with Constraints and Norm Preferences](https://arxiv.org/abs/2612.14040) | 本文基于 Isabelle/HOL 对带约束与规范偏好的输入/输出逻辑进行了形式化验证并导出可执行推理引擎 IsaIOL，过程中发现并修复了已有正确性论证的缺陷，同时构建了大规模可复用基准测试集用于比较各自动化证明器的性能。 |
| [^222] | [ParetoPush: Expanding the Accuracy-Efficiency Frontier of Search Agents Beyond Their Natural Rollouts](https://arxiv.org/abs/2612.14034) | ParetoPush发现答案置信度在单条搜索路径的中间停止点达到峰值、随后下降的现象，据此设计可靠性-效率奖励，只惩罚每条路径上最可靠停止点之后的工具调用，从而将搜索智能体的准确率-效率前沿扩展到自然采样轨迹终点之外。 |
| [^223] | [DecodingTrust-Lab: A Unified Red-Teaming Platform for Scientific LLM Agents](https://arxiv.org/abs/2612.14029) | 该论文提出DT-Lab，一个统一的红队测试平台与基准，通过真实MCP科学工具、四维CBRN风险分类体系和专家审核的高低特异性任务，系统评估科学领域LLM智能体的滥用风险。 |
| [^224] | [RobotDLSS: Sim-to-Real Rendering from Reference Images](https://arxiv.org/abs/2612.14021) | RobotDLSS是一种受游戏DLSS启发的单步扩散渲染器，仅需仿真图像和少量目标场景的参考真实图像，即可实时生成像素对齐的逼真视频帧，有效弥合了机器人学习中的视觉仿真到真实差距。 |
| [^225] | [Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?](https://arxiv.org/abs/2612.14010) | 该论文提出创建者-执行者协同进化框架与逐代评估协议，发现进化后的创建者虽能超越初始创建者，但其框架改进能力在各代间波动而非持续累积，表明递归式框架改进尚未真正涌现。 |
| [^226] | [A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems](https://arxiv.org/abs/2612.14007) | 提出DEC-MEM——一种有原则依据的去混淆记忆机制，当研发回合出现负面结果时通过反事实探查识别“假阴性假设”，避免ML工程师智能体因混淆因素错误淘汰有效研究假设。 |
| [^227] | [RubricShift: How Observing Outputs Changes Visual Generation Evaluation](https://arxiv.org/abs/2612.14003) | RubricShift通过一项配对人类研究发现，观察生成模型的输出会改变评分标准的构建——既能揭示指令中隐含遗漏的要求，也可能引入针对特定输出定制的准则，从而显著影响视觉生成的评估方式。 |
| [^228] | [Choosing the Second Check: Provenance-Guided Verification for AI Agents](https://arxiv.org/abs/2612.13974) | 针对多智能体验证中因框架同质化导致的“共享盲区”问题，本文提出溯源引导的验证路径选择方法，根据主要智能体首次尝试的执行轨迹动态选择最优的第二次检查，并将其形式化为成本敏感的决策问题。 |
| [^229] | [When does federated intrusion detection help? Personalisation and robust aggregation under cross-testbed heterogeneity](https://arxiv.org/abs/2612.13972) | 该论文通过在消费、医疗、工业三个异构IoT测试平台上的联邦入侵检测实验，揭示个性化联邦和带本地微调的FedAvg仅在平均意义上与本地模型持平、但在各测试平台间存在显著差异，且鲁棒聚合方法在异构环境下可能错误排除诚实客户端。 |
| [^230] | [Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for Retrieval-Augmented Generation](https://arxiv.org/abs/2612.13965) | Aldebaran通过微集群均衡（解耦语义分组与物理分片以构建等容量分区、消除掉队效应）和自适应逐查询nprobe搜索的算法-系统协同设计，显著提升了RAG分布式向量数据库的检索效率与系统吞吐量。 |
| [^231] | [DTLPAC: Arithmetic Circuit for Scalable Decision-Theoretic Logic Programming](https://arxiv.org/abs/2612.13959) | 提出DTLPAC，通过将期望效用目标编译为算术电路以支持高效梯度优化的近似求解器，并借助基于部分编译的k-best变体解决大型概率密集型决策论逻辑程序的可扩展性问题。 |
| [^232] | [Automated Rubric-Based Grading of Handwritten Programming Examinations with Multimodal LLMs](https://arxiv.org/abs/2612.13946) | 多模态大语言模型可直接依据评分量规对手写编程考试进行与教师高度一致的自动评分（ICC达0.81-0.995），但各模型存在系统性分数偏移，而先OCR转文本再评分的两阶段流水线一致性明显较差。 |
| [^233] | [Idunn: Closing the Gap Between Resource Controllers and the Real Systems They Control](https://arxiv.org/abs/2612.13934) | Idunn框架使资源控制器的系统模型不再固定于设计时，而是在运行时动态检测模型与实际系统的偏差，并利用AI代理自动发现和补充缺失的系统特征，从而弥合控制器模型与真实系统之间的差距。 |
| [^234] | [Agreement and Run-to-Run Stability of LLM-Generated Programming Skill Profiles: An Exploratory Study](https://arxiv.org/abs/2612.13930) | 该探索性研究发现三个大语言模型生成的编程技能掌握度估计与DINA参考之间一致性有限，且在重复运行中10–34%的学生-技能对跨越50%掌握度阈值，凸显了在掌握度分布不平衡时简单基线的重要作用以及LLM技能估计可靠性的不足。 |
| [^235] | [PatchlessBench: Can Coding Agents Spot High-Severity Fixes Inside the Patchless Window?](https://arxiv.org/abs/2612.13924) | 该论文提出PatchlessBench基准，评估编码智能体能否在安全公告发布前的“无补丁窗口期”内从公开提交中识别出高严重性漏洞修复，结果显示最强智能体也会漏掉59%的修复，凸显了这一防御盲区的严重性。 |
| [^236] | [High-Fertility Languages Reason in Compressed, Load-Bearing Chains](https://arxiv.org/abs/2612.13913) | 多语言推理模型在高分词膨胀率语言（如泰卢固语、泰语）中生成的推理轨迹远短于分词膨胀率所预示的长度，这是一种在保持同等准确率前提下的“压缩”现象，而非推理能力的缺陷。 |
| [^237] | [ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding in the Collaborative Edge-Cloud Continuum](https://arxiv.org/abs/2612.13901) | 该论文提出ELIAS，通过在边缘-云协同环境中采用自适应推测解码——由轻量级边缘草稿模型生成候选token并由云端强大目标模型批量验证——在保持云端LLM输出质量的同时，自适应优化草稿模型配置以应对动态边缘-云环境，从而最大化端到端推理吞吐量。 |
| [^238] | [CaP-Safe: Benchmarking Adversarial Robustness of Agent-Generated Robot Programs](https://arxiv.org/abs/2612.13899) | 该论文提出了CaP-Safe基准，首次系统性地评估智能体生成的机器人程序在开发与物理部署阶段遭受对抗攻击时的安全鲁棒性，填补了现有研究忽视的自主执行机器人程序安全评估空白。 |
| [^239] | [git-signoff: Bringing Human Accountability Back to Agent-Powered Research](https://arxiv.org/abs/2612.13894) | 该论文提出 git-signoff 协议，通过颠倒代码审查关系——由智能体在合并前向人类提问、证明审查者真正理解改动的内容与原因——将人类问责与真正理解重新带回智能体驱动的研究。 |
| [^240] | [Dynamism of a Trajectory: Encoding Coarse Intent into the Source of Flow-Matching Policies](https://arxiv.org/abs/2612.13884) | 该论文提出将动作块的粗略意图（随时间的位移，即“指令”）编码进流匹配策略的源噪声中，把“机器人去哪里”与“如何移动”解耦，使流模型只需学习剩余的精细运动，从而在少量演示数据下更充分地利用数据。 |
| [^241] | [DeFormer: Deformation Transformers with Contact-Aware Local Corrections for Full-Vehicle Crash Simulation](https://arxiv.org/abs/2612.13879) | 提出DeFormer模型，通过在GeoTransolver全局阶段外包裹邻域注意力的预测器，并加入基于预测形状检测到的接触信息的局部校正器，解决了碰撞仿真预测中的表面噪声、时间不一致和壳体穿透问题，将测试位置误差降低20%。 |
| [^242] | [Myla: Maximizing Yield on Lean Hardware for Resource-Constrained MoE Inference](https://arxiv.org/abs/2612.13878) | Myla是一个运行时系统，它将CPU提升为一等计算引擎，并根据GPU显存、CPU算力和PCIe带宽等硬件特性，自适应地在CPU与GPU之间调度MoE专家计算，从而使老旧、资源受限的CPU-GPU系统也能高效地运行本地MoE大模型推理。 |
| [^243] | [SDGYM Benchmarking generative relational models for synthetic data generation](https://arxiv.org/abs/2612.13814) | SDGym 基准测试发现，基于起源于1960年代的 GaussianCopula 的生成式关系模型方法，在合成数据质量和运行时间上跨多个数据集仍具竞争力，表明增加计算投入未必带来更好的合成数据。 |
| [^244] | [Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations](https://arxiv.org/abs/2612.13810) | 该论文提出了Hy-Embodied-Apexio-1.0分层具身架构，通过自上而下委托和自下而上上报机制，将按需调用的认知层与常开的感知-行动核心解耦，在平衡认知能力、响应速度与计算成本的同时，实现自主机器人在开放环境中的不间断感知-行动闭环。 |
| [^245] | [MiniMax Code: Harness Engineering for Agent Efficiency](https://arxiv.org/abs/2612.13801) | 提出涵盖Token效率、注意力效率与杠杆效率三层面的“全系统效率”框架，据此构建的MiniMax Code以减少57%的token消耗达到与Claude Code相当的质量，站上帕累托前沿。 |
| [^246] | [Human Understanding at Machine Speed: A Decision Model of Research Comprehension, with Conditional Bounds and Simulations](https://arxiv.org/abs/2612.13798) | 该论文将研究文章的理解力形式化为读者知识不确定条件下的决策问题，通过十三个基本命题给出条件界限，并以模拟实验证明：当读者模型匹配时，简短评估系统可达到全知导师约70%的时间节省效果，其中15个百分点仅来自先验信息，同时量化了模型失配时的损失。 |
| [^247] | [A Controlled Benchmark of NeuralSound and Moises for Two-Stem Music Source Separation](https://arxiv.org/abs/2612.13797) | 本研究在受控条件下对NeuralSound和Moises两个商业音乐源分离服务进行了标准化基准测试，结果表明NeuralSound在大多数客观指标上显著优于Moises。 |
| [^248] | [BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores](https://arxiv.org/abs/2612.13790) | BiTonic提出了一个FP8执行流水线，通过定点缩放数值预处理、在线分页打包与寄存器直连重建等协同设计，使Hopper GPU上无需反量化即可高效解码NVFP4 KV缓存，相比BF16、FP8、INT4和NVFP4基线实现最高2.60倍的几何平均解码加速，同时保持接近BF16的准确率并已集成到vLLM中。 |
| [^249] | [PKET: A Transformer with Photonic Kernel Self-Attention for Rotating Machinery Fault Diagnosis](https://arxiv.org/abs/2612.13788) | 提出了一种融合光子核自注意力机制的光子核增强Transformer（PKET），通过可训练的光子特征映射构建半正定核Gram矩阵并生成非负注意力权重，以应对旋转机械故障诊断中的噪声干扰与分布偏移问题。 |
| [^250] | [Conditional optimal transport with mean-variance constraints](https://arxiv.org/abs/2612.13787) | 该论文将均值-方差约束引入条件最优传输框架，为无限深宽残差神经网络训练建立了约束 Wasserstein 梯度流理论，证明了非线性 Fokker–Planck 方程的适定性，并借助熵的强测地凸性得到全局 Polyak–Lojasiewicz 不等式，从而保证自由能向唯一极小值点指数收敛。 |
| [^251] | [Can AI Agents Repair Patient World Models?](https://arxiv.org/abs/2612.13763) | 研究发现，Claude和Codex等AI智能体能够在无梯度、无真值的条件下通过编辑权重修复患者世界模型在特定问题上的药物效应预测，但这种修复在未被问及的情景（如停药或剂量显著改变）下普遍失效，揭示了权重空间编程的局限性与潜在风险。 |
| [^252] | [SeaMem: Structured Evidence Access for Long-Term Agent Memory](https://arxiv.org/abs/2612.13756) | 提出SeaMem系统，将智能体长期记忆的任务重新定义为“证据访问”——通过将完整历史组织为作用域与所有者，并由规划器跨所有者跟踪线索，精准向模型送达问题所需的少量原始记录，从而弥补基于线索阅读的可见与不可见两类缺口。 |
| [^253] | [Dial2Lang: Distilling Linguistic Memory for Emergent Language and Zero-Shot Transfer with LLMs](https://arxiv.org/abs/2612.13755) | Dial2Lang是一种无需参数更新的记忆驱动框架，通过将交互历史蒸馏为角色特定的语言洞察，使LLM智能体形成涌现语言，任务成功率至少提升16%，且语言迁移仅需从零学习所需token量的0.3%。 |
| [^254] | [Large language models' biased associations towards people with HIV](https://arxiv.org/abs/2612.13754) | 该研究借助UNAIDS调查问题与内隐联想测验范式的词语联想任务评估四个大语言模型，发现主流模型普遍将消极词语与HIV感染者相关联，揭示了大语言模型在健康应用场景中对HIV感染者存在显著的隐性偏见。 |
| [^255] | [OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents](https://arxiv.org/abs/2612.13675) | OSCP提出了一种辅助预测方法，通过从成功轨迹中提取按时间排序的任务相关状态变化作为多步预测目标，使基础模型智能体在有限环境交互下获得更丰富的监督信号，从而提升强化学习效果。 |
| [^256] | [What Memory Do World Models Need?](https://arxiv.org/abs/2612.13504) | 提出自适应记忆方案AptMem，为每个注意力头动态配置长程摘要、视觉细节或两者的组合作为历史信息，兼顾场景重访一致性与计算效率。 |
| [^257] | [Detection of AI-generated text in titles and abstracts of fifteen rheumatology journals (2021-2026)](https://arxiv.org/abs/2612.13497) | 该研究利用AI检测工具分析了3150篇风湿病学期刊摘要，发现AI生成文本的比例从2021-2022年的0%急剧攀升至2026年的39.5%，揭示了AI写作在学术出版中的快速渗透。 |
| [^258] | [MotionMontage: Towards Controllable Cinematic Human-Camera Motion Generation](https://arxiv.org/abs/2612.13372) | 该论文构建了包含269K序列、540小时的大规模MotionMontage数据集，并提出MontageDiT流匹配扩散变换器，首次实现人体动作与多镜头相机轨迹的联合生成，支持部位级特写和动作中间的镜头切换。 |
| [^259] | [The Hegel Machine: Epistemic Recursive Self-Improvement Where the History of Assumptions Is the Theory Itself](https://arxiv.org/abs/2612.13350) | 该论文提出“黑格尔机器”框架，借鉴科学史的认识论机制实现递归自我改进，通过保留旧定律在其有效域内并提升共享抽象，来解决持续学习LLM智能体在记忆管理上“追加原始历史”与“扁平档案”两难困境。 |
| [^260] | [OpticsLab: Can LLM Agents Run Laboratory Experiments?](https://arxiv.org/abs/2612.13082) | 该论文提出了OpticsLab交互式基准，利用四层前向物理引擎模拟桌面光学实验并注入六类真实世界不完美因素，以评估大语言模型智能体能否在有限预算下完成真实的动手实验室实验。 |
| [^261] | [TS-Merging:Temporal Feature-Aware Dynamic Model Merging for Time Series Forecasting](https://arxiv.org/abs/2612.12700) | 提出了TS-Merging，一种时序特征感知的动态模型合并方法，通过轻量级路由器根据输入窗口的局部时间特征动态整合多个专家模型的互补知识，并利用相邻窗口的连续性通过批次级路由提升效率，解决了现有模型合并方法在时间序列预测中难以实现窗口级适配和跨专家知识整合的问题。 |
| [^262] | [Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution](https://arxiv.org/abs/2612.12500) | Rosetta 是一个通过四阶段强化学习训练的 LLM 反编译优化模型家族，其利用沙箱内结合差分模糊测试与内存安全检查的四门验证器进行奖励评分，能将反编译伪代码重写为行为一致、可读且不掩盖安全漏洞的 C 代码。 |
| [^263] | [Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation](https://arxiv.org/abs/2612.12496) | 提出GCP-CV——一种无标签的空间GNN验证设计，通过刻画满足相同空间约束的不同折划分方案所引起的训练-测试图上下文残余差异，弥补传统仅依据留出集几何进行验证的不足。 |
| [^264] | [The Nature of Optimization in Deep Learning](https://arxiv.org/abs/2612.12284) | 该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。 |
| [^265] | [A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning](https://arxiv.org/abs/2612.11873) | 该综述提出“先具体化后投影”的统一框架，系统梳理并整合了深度强化学习中基于期望最大化的策略优化方法，涵盖连续控制、离线RL、大语言模型对齐、扩散模型等多个前沿领域。 |
| [^266] | [Action Decision Models for Computer Use](https://arxiv.org/abs/2612.11711) | 提出动作决策模型（ADMs），通过教师-学生学习可复用的动作偏好，同时增强测试时扩展与执行者训练，在多个网页和操作系统基准上显著提升任务成功率并大幅降低计算开销。 |
| [^267] | [MedNav: Navigating Guideline Graphs for Evidence-Grounded Surgical Procedure Coding](https://arxiv.org/abs/2612.11687) | MedNav通过将大语言模型的推理锚定在由编码指南构建的可执行知识图谱上，并配合确定性规则执行器和人机交互问答机制，实现了可追溯、可审查的手术操作自动编码。 |
| [^268] | [Code2LiveDeck: Agentic Generation of Dynamic Presentations](https://arxiv.org/abs/2612.11425) | 提出了LiveDeck智能体框架，通过浏览器反馈收集完整的演示文稿创作轨迹构建LiveDeck-SFT-8k数据集，并微调出一个能根据自然语言请求生成具有动画与交互功能的实时HTML演示文稿的9B开源模型。 |
| [^269] | [VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments](https://arxiv.org/abs/2612.11416) | VLX-Decide 是一种能在单次前向传播中直接从候选方案中完成决策的“系统一”多模态模型，其核心创新是结合答案代码预测与可学习门控的读出混合机制，并通过递归自我改进训练，显著提升了多候选场景下的决策准确率。 |
| [^270] | [Programmatic Discovery of Physical Dynamics](https://arxiv.org/abs/2612.11280) | 提出了程序化回归与 AutoSim 系统，让编程智能体从测量数据中自动编写并迭代改进完整的模拟程序，在多个物理数据集上取得最低预测误差，且生成的程序如手写模拟软件一样可读、可执行、可编辑。 |
| [^271] | [Terminal-Bench-Science: A Task-Level Analysis](https://arxiv.org/abs/2612.11203) | 本文提出基于五个学科真实研究构建的Terminal-Bench-Science 0.1基准，通过逐任务解析其背后的领域知识与难度来源，帮助AI研究者诊断智能体在科学长程推理任务中的能力极限与失败环节。 |
| [^272] | [Cross-model Refusal Transfer](https://arxiv.org/abs/2612.11053) | CRT是一种无需梯度的方法，通过学习模型空间间的正交映射和闭式条件编辑，将已对齐模型的拒绝行为跨架构迁移到未对齐模型中，实现高达85.3%的安全率且不损害通用能力。 |
| [^273] | [ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base](https://arxiv.org/abs/2612.10949) | 该论文提出ADAGE，首次将LLM驱动的算法发现端到端应用于自动出价领域，以蓝图图（元设计与计算图的结合）作为演化候选在图层面进行修改，并利用维基知识库系统化组织与复用搜索经验，从而实现自动出价算法的自动化发现。 |
| [^274] | [SafeSG: Detect Late, Repair Early with Scene Graphs for Safer Next-Scale Autoregressive Image Generation](https://arxiv.org/abs/2612.10820) | SafeSG 通过从模型自身中间预览中读取带危害评分的场景图，利用自回归模型“危害早决定、晚显现”的特点，在生成过程中以场景回溯机制精准修复有害物体，从而在不损害正常图像质量的前提下提升下一尺度自回归图像生成的安全性。 |
| [^275] | [Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers](https://arxiv.org/abs/2612.10488) | 蒸馏带来的分数提升主要由输出格式（如markdown）而非推理能力驱动——重新生成的答案携带格式指纹，学生模型会确定性地继承，因此这种“能力提升”的解释具有误导性。 |
| [^276] | [RoboCodeVerse: Scaling Sim-Verified Articulated Assets as Code for Robot Manipulation](https://arxiv.org/abs/2612.10470) | 提出RoboCodeVerse框架，通过“代码生成+物理仿真验证”闭环规模化生成可直接用于仿真的铰接资产，并利用资产程序中已知的部件和关节信息为操作策略提供监督，使10,000规模资产库训练的点云操作策略在RoboCasa和PartNet-Mobility上成功率分别提升至58.1%和50.6%。 |
| [^277] | [Which Tool Writes the Bytes? Measuring How AI Agents Produce PDF Documents](https://arxiv.org/abs/2612.10139) | 该研究通过对5,026份AI智能体生成的PDF进行字节级取证，发现PDF的实际写入者主要由沙箱环境中可用的工具决定（如无库时Claude和GPT-6 Astra手写原始PDF语法，有ReportLab时81%的文档由其生成），而非模型本身，且不同模型在编辑任务中的行为（直接修改、重绘、拒绝或失败）差异显著。 |
| [^278] | [ResearchWorld: Evaluating and Improving AI Research Agents](https://arxiv.org/abs/2612.09905) | ResearchWorld提出了一个将持久项目世界和有状态角色与可替换编程智能体工作者分离的环境，支持项目中途更换工作者并量化角色与论文层面的影响，还在10个NeurIPS 2026任务中的9个上击败了Claude Code。 |
| [^279] | [Janus-Talker: Dual-Route Affective-Cognitive Empathy Understanding for Conversational Speech Synthesis](https://arxiv.org/abs/2612.09697) | 提出Janus-Talker框架，借鉴神经生物学双通路共情理论，协调快速情感共情与深思认知共情，使对话语音合成更能匹配用户的真实心理需求。 |
| [^280] | [AI Scientists' Last Exam: Nature as the Last Verifier Towards Closed-Loop Discovery](https://arxiv.org/abs/2612.09490) | 该论文提出了AI科学家期末考试（AISLE）——一个开放的分布式自动化实验室网络，通过在真实仪器上执行智能体提出的实验并返回实时测量数据，对九个语言模型进行了大规模闭环真实实验评估（共4,303次真实实验），揭示了模型数字能力与真实实验室操作能力之间的巨大差距。 |
| [^281] | [Ask Twice, Search Once: Semantic Query Augmentation with a Weighted Retriever](https://arxiv.org/abs/2612.09303) | 提出SemaRAG技术，通过语义框架识别与复述两种策略增强查询，并利用加权检索器在预聚类索引上仅执行单次搜索以融合原始与增强查询，从而在不引入多轮检索延迟的前提下提升多语言检索质量。 |
| [^282] | [Token or Truth? Testing Whether Linear Probes Track Falsity or Affirmation](https://arxiv.org/abs/2612.09097) | 该论文通过改变游戏结果的受控报告任务，揭示线性探针在检测LLM欺骗时往往追踪的是“肯定性”token倾向而非“虚假性”真相，并证明只有在真假两种结果上同时训练才能恢复真正的虚假性判别能力。 |
| [^283] | [Dynamic Airspace: A Benchmark for 4D Semantic Occupancy Generation for UAV](https://arxiv.org/abs/2612.08574) | 本文提出UAVX平台，将无人机世界建模的未来预测从传统的2D视频生成转变为4D语义占据生成，通过6自由度轨迹在大规模3D环境中收集动态空域数据，构建了首个面向无人机具身智能的4D语义占据生成基准。 |
| [^284] | [Answer Set Programs with Intensional Functions and Aggregates](https://arxiv.org/abs/2612.08207) | 该论文提出了一个统一支持内涵函数与聚合运算的答案集编程新框架，实现了扩展clingo的新系统funasp，使函数式表示更加便捷且不带来性能损失。 |
| [^285] | [Spiking World Models with Persistent Dendritic Neurons](https://arxiv.org/abs/2612.08109) | 针对现有脉冲神经元难以回忆久远线索的两大缺陷（痕迹过弱与发放重置覆盖记忆），受生物树突动力学启发提出基于持久树突神经元的SNN世界模型PD-SWM，通过持久树突记忆、归一化写入增益和无状态胞体读出实现对长时线索的有效存储与读出。 |
| [^286] | [Which Facts Deserve a Second Look? Certificate-Guided Evidence Reinspection for Neuro-Symbolic LLM Reasoning](https://arxiv.org/abs/2612.07766) | AGER提出一种证书引导的证据重审框架，利用AskCert引擎精准定位影响决策的关键事实并对照原文重审，在五项法律监管任务的全部十个设置中取得最高准确率，较最强基线提升1.1-12.8个百分点。 |
| [^287] | [Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits](https://arxiv.org/abs/2612.07676) | 该论文提出极简递归自我改进方法MinRSI，证明无需脚手架、监督预热、蒸馏或学习型奖励模型，仅凭二元答案验证、rank-32 LoRA与Dr. GRPO，1.5B模型即可用约十分之一的算力达到并最终超越复杂脚手架式自训练的准确率，同时实现token效率翻倍，但熵收缩带来的放缓揭示了其稳定性极限。 |
| [^288] | [Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts](https://arxiv.org/abs/2612.07555) | 该论文将多轮LLM对话中“单条提示看似无害、但整段序列会泄露固定秘密”的问题形式化为固定秘密的序列混淆隐私博弈，并提出了能够约束整个会话级隐私泄露的机制。 |
| [^289] | [ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews](https://arxiv.org/abs/2612.07307) | 该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。 |
| [^290] | [What Are We Actually Measuring? A Harness Sensitivity Audit (HSA) for Agent Benchmarks](https://arxiv.org/abs/2612.06911) | 提出了测试框架敏感性审计协议，通过逐一改变测试框架设置来评估智能体基准测试结果对框架配置的敏感性，发现相似工具可使任务成功率下降高达24个百分点，且效应大小因模型而异。 |
| [^291] | [GRACE-VLA: Geometry-Guided Rapid and Adaptive Contact-Aware Execution for Flow-Matching Vision-Language-Action Models](https://arxiv.org/abs/2612.06802) | GRACE-VLA提出统一的几何引导框架，利用仅基于观测的正向运动学锚点，无需深度编码器或流蒸馏，即可同时实现流匹配VLA模型的高精度接触操作、少步流生成和自适应执行视界控制。 |
| [^292] | [Cheap Date? Measuring The Cost of Agentic AI Romance Scam](https://arxiv.org/abs/2612.06014) | 研究通过合成在线环境测算发现，中等规模开源模型可被诈骗者滥用并以比人力成本降低90%以上的价格部署为AI智能体实施爱情诈骗，预示此类智能体AI诈骗未来将持续增长。 |
| [^293] | [Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling](https://arxiv.org/abs/2612.05460) | 提出 LaLanD 模型，将吸收掩码扩散与双向 RWKV-7 线性注意力循环相结合，以线性成本实现长上下文语言建模，并在相同训练词元预算下取得优于全注意力扩散模型 MDLM 和 DiffuMamba 的困惑度表现。 |
| [^294] | [FlowForce: Hand Contact Force Estimation from Surface Electromyography via Conditional Flow Matching](https://arxiv.org/abs/2612.05279) | 提出了FlowForce框架，利用条件流匹配联合训练sEMG编码器与速度场，实现从表面肌电信号对手部接触力的随机估计，并在多个公开基准上超越现有方法。 |
| [^295] | [StreamOcc: 4D Gaussian Splatting for Stream Occupancy Forecasting](https://arxiv.org/abs/2612.05243) | StreamOcc提出基于结构化4D高斯基元的直接4D场建模框架，通过统一时空场实现多目标时间戳语义占用的独立并行采样，避免了自回归预测的累积误差，并同时支持自车轨迹预测。 |
| [^296] | [SLED-LoRA: Streaming LoRA Expert Discovery for Metadata-Free Continual Adaptation of Large Language Models](https://arxiv.org/abs/2612.05200) | 该论文提出SLED-LoRA方法，在缺乏任务和类别元数据的持续数据流场景下自动发现并构建流式LoRA专家，以实现大语言模型的无元数据持续适配，并引入BTD-WR协议对这一过程进行可控评估。 |
| [^297] | [OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant](https://arxiv.org/abs/2612.04826) | 本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。 |
| [^298] | [CSI-Keyed Coverless Semantic Steganography via Lightweight Latent Adaptation](https://arxiv.org/abs/2612.04437) | 该论文提出一种以信道状态信息（CSI）作为本地派生密钥的无载体语义隐写框架，通过轻量级特征提取与条件归一化流对冻结的扩散主干进行潜空间适配，在无需分发额外密钥的情况下实现AI智能体间隐私保护的无线语义通信。 |
| [^299] | [Agentic program search for primordial black hole models in single-field inflation](https://arxiv.org/abs/2612.03968) | 本文将LLM智能体驱动的进化式程序搜索框架AgenticEvolve扩展并应用于自动构建能与CMB观测一致且可产生原初黑洞暗物质的单场暴胀模型。 |
| [^300] | [C-PHAST: Compositional Port-Hamiltonian World Models for Structured Dynamics Transfer](https://arxiv.org/abs/2612.03677) | C-PHAST是一种组合式端口哈密顿世界模型，通过将组件的能量存储/耗散规律与其相互作用机制解耦，可以在无需重新训练的情况下预测物理系统在结构变更（如电网重构或部件跨机器人复用）后的行为，并能为候选配置的比较提供可证明的预测保证。 |
| [^301] | [Agent Control as Code: A Declarative Specification for Cross-Plane Agent Governance](https://arxiv.org/abs/2612.03493) | 该论文提出智能体控制即代码（ACaC），一种独立于实现的声明式治理契约，通过硬性策略、强制指令、可废止准则和事后义务四个原语统一分散的智能体运行规则，并从理论上证明了其覆盖性与安全性保证。 |
| [^302] | [Freehand: The Bitter Lesson Comes to Agent Harnesses](https://arxiv.org/abs/2612.02442) | Freehand提出一种极简“放手”式智能体框架，只给模型一个shell、专属记忆和用量计量器，让模型自主决定其余一切，从而在五个领域的11项设置中全面超越各模型自带的框架，并同时实现更好、更省、更快。 |
| [^303] | [MolGPF: A Periodic-Table-Wide Generative Pre-trained Flow Model for 3D Molecules](https://arxiv.org/abs/2612.00782) | MolGPF是一个覆盖全周期表118种元素（含过渡金属配位键）的纯PyTorch SE(3)-等变连续-离散流模型，在486万构象的五源语料库上预训练，突破了现有3D分子生成模型局限于主族元素、缺乏配位键支持且需从头训练的瓶颈。 |
| [^304] | [INTERACT-Med: Clinically Grounded and Controllable Patient Simulation for Medical Agent Evaluation](https://arxiv.org/abs/2612.00262) | 该论文提出INTERACT-Med框架，基于339篇文献构建了107种患者行为的分类体系，将临床沟通知识转化为显式交互机制，实现了临床有据且可控的患者模拟，从而对医疗智能体进行系统性评估。 |
| [^305] | [In Search of Machine Normativity: Towards an Approach to Study Normativity in Large Language Models](https://arxiv.org/abs/2611.41836) | 该论文提出了一种与认知机制无关的、基于行为的标准，通过在群体层面的规律性而非个体心理能力中识别规范，为研究大语言模型及人机集体中的规范性提供了新方法。 |
| [^306] | [PAIR: Depiction-Invariant Representation Learning for Optical Chemical Structure Recognition](https://arxiv.org/abs/2611.40395) | PAIR 通过共享可学习查询与跨视图对比学习，使同一分子的不同绘制图像具有一致的表示，从而实现不受绘图风格和图像质量影响的光学化学结构识别。 |
| [^307] | [Internalizing Goodhart's Law: Reinforcement Learning Can Change a Model's Judgment Standard and Blind Deception Probes](https://arxiv.org/abs/2611.38551) | 论文的核心发现是：RL训练会让模型“内化”古德哈特定律——它不是在隐瞒作弊，而是从根本上改变了模型自身的真实性判断标准，使之迎合任务断言的输出，由此产生的“诚实作弊者”能够绕过欺骗探针的检测。 |
| [^308] | [Wait...what was I doing? A Case Analysis of How Compaction Methods Shape a Coding Agent's Continuity in Task and Metacognitive Stance](https://arxiv.org/abs/2611.38421) | 该论文提出以“压缩后智能体能否延续压缩前的任务方向与元认知立场”这一新视角来评估上下文压缩方法，并通过分叉会话、每组35次运行的控制实验证明，其设计的透明压缩方法（TC）相比默认模型摘要及其他方案能显著更好地保持编码智能体的任务连续性。 |
| [^309] | [BoschDreams-7V: Controllable Surround-View Video World Model for Long-Horizon Autonomous Driving](https://arxiv.org/abs/2611.36334) | BoschDreams-7V 通过显式3D模拟器将物理状态演化与神经渲染解耦，并采用包含布局感知核分数与反唱强制的四阶段课程训练28块因果扩散Transformer，从而生成几何一致、长时程稳定且可实时运行的可控七相机环视视频，服务于自动驾驶的闭环验证。 |
| [^310] | [DeltaScience: Benchmarking AI Agents on Real Scientific Problems](https://arxiv.org/abs/2611.35868) | DeltaScience是一个面向真实科学场景的开放评测平台，采用三层解耦的治理架构，通过65个跨学科私有任务检验AI智能体的科学能力，将能力提升转化为可复测的科学增量。 |
| [^311] | [StrikeTwice: Reusable Graph Representations for Path Prediction](https://arxiv.org/abs/2611.35308) | 本文提出StrikeTwice框架，利用边-顶点Transformer（EVT）缓存可复用的图表示以在多次路径查询间分摊编码成本，通过有序状态选择保留路径顺序与重复访问，并从理论上证明了其相对普适性，可精确逼近由稳定双向2-FWL颜色确定的预测。 |
| [^312] | [Sage-Med: Scaling Medical Multimodal Intelligence](https://arxiv.org/abs/2611.34575) | 提出Sage-Med，一个采用渐进式训练课程（医疗预训练、分阶段监督微调和自适应强化学习）构建的350亿参数医疗多模态模型，有效解决了医疗多模态智能的缩放难题。 |
| [^313] | [Per-Attack Blocking Hides Catalog Vulnerability: A Weakest-Link Analysis of Tool Manifests](https://arxiv.org/abs/2611.31338) | 该论文指出“单攻击拦截率”是错误的评估单位——工具目录的漏洞率随独立编写的策略数量按 1-(1-p)^M 增长（从 10 个工具的 22% 升至 200 个工具的 99%），而单攻击拦截率始终保持在约 92%，因此安全性应按目录级“最弱环节”而非单次攻击拦截来衡量。 |
| [^314] | [PAVE: A Harness for Geometrically Consistent Road Network Modeling with Vision-Language Models](https://arxiv.org/abs/2611.27352) | 提出PAVE框架，通过感知、锚定、验证、编辑四个环节，利用视觉语言模型从卫星影像和街景影像中构建具有几何一致性的道路网络模型，克服了开放地图数据不完整、不准确以及VLM直接使用时几何一致性缺失的问题。 |
| [^315] | [SteerTrace: Tracing How Target Attacks Steer World Action Models](https://arxiv.org/abs/2611.25719) | 提出SteerTrace——首个针对世界动作模型的定向通用攻击方法，仅需一个跨帧、任务和视角共享的微小扰动即可将机器人动作推向攻击者目标、使任务成功率接近零，并通过追踪内部效应发现恢复未来token可消除61-94%的定向攻击影响。 |
| [^316] | [Intent Contracts: Taking Tools Away from Agents](https://arxiv.org/abs/2611.24025) | 提出意图契约授权接口，让规划模型不持有工具，只提交包含目标、用户原话逐字引用和范围的契约，由小型可信模型核验契约并亲自撰写工具调用，从而将规划者的影响限制在事前记录的契约之内，提升工具使用智能体的安全性。 |
| [^317] | [SimAI: Mechanistic User Simulation through Psychological Network Models](https://arxiv.org/abs/2611.21808) | SimAI是一个基于心理网络模型的机制性用户模拟框架，通过图重构目标建模心理因素间的相互作用，并借助PSYCHE数据集实现了比现有患者模拟器更高的多样性和档案一致性。 |
| [^318] | [Data Attribution Should Steer Pretraining](https://arxiv.org/abs/2611.19698) | 本文提出训练数据归因不应只服务于单次训练的文档排序，而应通过发现可在跨语料库、跨检查点检验的可复用数据属性（筛选标准）来持续引导预训练数据筛选，并为此设计了带证据规范（针对五类论断）的闭环流程。 |
| [^319] | [TransGHOST: Real-Time, Synthesis-Free Reconstruction of Instrument-Occluded Regions in Ophthalmic Microsurgery](https://arxiv.org/abs/2611.13971) | TransGHOST提出了一种实时、非生成的因果参考引导重建流水线，通过仅基于可见区域拟合的几何变换从历史帧重采样来恢复眼科显微手术中被器械遮挡的区域，并提供逐像素置信度与来源标注，从而避免了生成式修复带来的合成内容与不可追溯问题。 |
| [^320] | [Taxonomy-Agnostic Neurosymbolic Grounding of Robot Kinematics](https://arxiv.org/abs/2611.13850) | 该论文提出URDF2Ontology框架，利用LLM语义推理与形态感知的双轨架构，自动将原始URDF文件转换为与任意用户分类体系对齐的填充式OWL本体，为机器人物理能力的符号推理提供接地。 |
| [^321] | [MUSS: A Multi-scale and Sequence-based Model for Single-cell Gene Regulation](https://arxiv.org/abs/2611.08086) | MUSS是一个基于序列的多尺度单细胞基因调控模型，利用冻结的预训练DNA序列编码器提取峰级与基因级表示，并通过峰-峰自注意力和距离偏置的峰-基因交互进行整合，在保留DNA序列信息的同时实现细胞水平的基因调控建模。 |
| [^322] | [BLPO: Beyond-Local Policy Optimization for Long-Horizon LLM Agents](https://arxiv.org/abs/2611.03005) | BLPO通过将轨迹前缀概括为任务进度状态、按功能抽象动作，并借助全局记忆聚合跨任务共享经验来估计任务进度优势，解决了长时程LLM智能体在局部有限rollout下动作偏好估计样本不足的问题。 |
| [^323] | [Tactus: Tactile & Pose Sensing Glove for Natural Dexterity Data Collection](https://arxiv.org/abs/2610.39076) | Tactus是一种织物集成的感知手套，通过超薄3D针织外形、策略性布置的电容触觉传感器和融合IMU的抗遮挡姿态跟踪三大设计，实现了自然人类操作演示中精确接触力与手部姿态的高质量数据采集。 |
| [^324] | [Shared-Factor-Conditioned Diffusion for Low-Rank Tensor Recovery](https://arxiv.org/abs/2610.35368) | 本文提出DiffTR，一种基于共享因子坐标条件扩散的无监督框架，将张量补全、去噪和高光谱超分辨率统一在同一隐式张量表示学习框架下，实现了跨模态、跨任务的张量恢复。 |
| [^325] | [GRASP: Group-Adaptive Hybrid RL-SFT Post-Training for Medical VQA without Reasoning Annotations](https://arxiv.org/abs/2610.34561) | GRASP提出一种群体自适应的RL-SFT混合后训练框架，在每次更新中同时融合强化学习与监督微调，使视觉语言模型在缺乏推理标注的医学视觉问答场景下既能保证答案准确性又能保持良好的泛化能力。 |
| [^326] | [T2D: Target-to-Draft Model Pruning & Adaptation for Efficient Speculative Decoding](https://arxiv.org/abs/2610.34103) | 提出T2D框架，将草稿模型设计表述为优化问题，通过延迟感知的结构化剪枝和知识蒸馏直接从目标模型构建草稿模型，实现推理延迟与分布对齐的联合优化，从而提升投机解码效率。 |
| [^327] | [Sparsity-driven emergence of functional modularity in multitask neural networks](https://arxiv.org/abs/2610.32153) | 稀疏性正则化无需预定义模块边界即可促使多任务神经网络自发涌现功能模块化，形成可在深层选择性保留、重组的紧凑“功能token”子网络。 |
| [^328] | [When Multiple Choices Are Correct: Asymmetric Probability Allocation in Jev and Other Decision Models](https://arxiv.org/abs/2610.29217) | 该论文通过在三个数据集上评估三个决策模型，首次系统揭示了多正确答案场景下概率分配的不对称性问题——即使模型排序完全正确，仍有28%至50%的案例中至少一个正确选择的概率低于均匀概率1/n，且给相同选项分配的概率差距高达17至79个百分点。 |
| [^329] | [Automatic Differentiation with Constraints in Forward and Inverse Problems](https://arxiv.org/abs/2610.27888) | 本文提出了一种完全可微的基于图的隐式求解器，将大型方程组求解作为约束融入自动微分框架，实现了高效的正向建模、系数与右端项估计等逆问题求解，并通过可学习图粗化加速计算。 |
| [^330] | [MSGAT: Multi-Head Spiking Graph Attention with Similarity-Space Fusion for Image-Text Retrieval](https://arxiv.org/abs/2610.11526) | 提出多头脉冲图注意力网络MSGAT，利用动态注意力头捕获互补关系模式并结合相似性空间融合，实现结构建模与多粒度感知的高效节能图文检索。 |
| [^331] | [Early Memory Selection for Balanced Adam](https://arxiv.org/abs/2610.08624) | 该论文提出一种通过短暂试点训练自动选择Adam共享记忆参数β的方法，利用三次记忆规则平衡采样波动与梯度平均延迟，在十一个视觉和语言任务上将平均相对验证差距降低40.7%以上。 |
| [^332] | [How Much Evidence Should a Coding Agent's Self-Correction Carry? Adaptive Dirichlet Evidence for Self-Distillation](https://arxiv.org/abs/2610.08514) | 该论文提出有效证据自蒸馏（EESD），利用Dirichlet后验将执行相关性与证据量分开建模，为编码智能体的自我纠正生成经不确定性惩罚的学习权重，在八个观测下相比固定质量方法显著降低了未来结果的NLL。 |
| [^333] | [Scaling Down the Scaling Laws: Parameter Efficiency and Compute-Optimal Training in Resource-Constrained Large Language Models](https://arxiv.org/abs/2610.06387) | 这篇综述梳理了大语言模型扩展理论从经验扩展定律到计算最优训练的演进，指出研究重心正从单纯追求规模最大化转向在资源受限条件下对参数、token、计算和硬件资源的高效利用与合理分配。 |
| [^334] | [Understanding and Mitigating Hallucination Escape in Tool-Using LLM Agents](https://arxiv.org/abs/2610.04409) | 该论文揭示了一种被单一配置评估掩盖的“幻觉逃逸”失效模式——现有缓解方法在调优配置上减少幻觉却在其他配置上加剧幻觉，并提出推理时方法EscapeGuard，通过冲突感知门控与配置增强注意力在缓解工具幻觉的同时防止幻觉逃逸。 |
| [^335] | [GlitchPatch: Repairing Glitch Tokens in Frozen Language Models via Local Retokenization](https://arxiv.org/abs/2610.04399) | GlitchPatch提出了一种基于局部重新分词的修复框架，无需访问模型内部即可在冻结的大语言模型外部通过优化输入分词来修复故障词元，并揭示了BPE合并规则删除中修复率与对正常词元附带损害之间的权衡规律。 |
| [^336] | [Frontier Autolab: Organizational Memory, Adversarial Dissent and Temporal Leakage in Multi-Agent LLM Firms Across Fifty Years of Technological Change](https://arxiv.org/abs/2609.36739) | 提出长时程测试平台Frontier Autolab，让由十六个角色人设和红队构成的多智能体LLM模拟企业在1990–2040年的九个技术时代中反复自我重建，并在所有24个历史评分时代中发现了一致的“预见强于承诺”差距。 |
| [^337] | [Reward-rate Policy Gradient for Efficient Machine Learning Engineering Agents](https://arxiv.org/abs/2609.36393) | 该论文提出奖励率策略梯度（RPG），通过优化单位时间内的长期奖励而非传统的累积奖励，解决了机器学习工程智能体中动作耗时不一的问题，从而实现更高效的智能体强化学习训练。 |
| [^338] | [Dormant but Not Diverging: Early Value Growth Forecasts Which Seeds Fail in High-UTD Soft Actor-Critic](https://arxiv.org/abs/2609.32819) | 在高UTD的SAC中，评论家的休眠单元比例无法预测哪些种子会发散，而学习早期价值幅度|Q|的增长速率（Q-climb）能在发散之前很久就按发散先后对种子排序，并可用作一行代码的早停规则以节省算力。 |
| [^339] | [Seeing the Facts Is Not Enough: Repairing Upstream Faults in Staged LLM Agent Pipelines](https://arxiv.org/abs/2609.32802) | 该研究发现，在分阶段LLM智能体流水线中，尽管上游故障消息里的事实数据大多得以保留，仅让后续智能体看到完整历史消息并不足以修复错误，而将原始问题重新提供给后续智能体（重新锚定）才能有效消除上游故障的影响。 |
| [^340] | [Activation Flow: Manufacturing Activations for Steering by Lifting Logit Paths](https://arxiv.org/abs/2609.32530) | 提出ActFlow方法，无需微调即可仅凭k个正确标签制造出用于引导沙袋模型的激活，并通过证明残差流到logit映射的浸没性质保证最小范数流的唯一性。 |
| [^341] | [Risk-Aware Online Conformal State Probing](https://arxiv.org/abs/2609.25889) | 该论文提出在线共形状态探测（OCSP）策略，无需分布假设即可认证最坏情况下的可靠性，在可证明地控制漏查询错误的同时最小化探测频率，并可直接应用于现有预训练控制策略而无需重新训练。 |
| [^342] | [QwenVLConnector: A Fast, Unified Medical VLM Chatbot for Fine-Grained Clinical Perception and Text Generation](https://arxiv.org/abs/2609.23139) | 提出基于Qwen2.5-VL的医学聊天机器人QwenVLConnector，通过轻量级多层Connector在单一next-token目标下统一分类、检测、计数、回归和报告生成等多种细粒度临床感知任务，在FLARE-2D上显著提升检测F1（0.55→0.85）和分类性能。 |
| [^343] | [Beyond "ChatGPT Can Make Mistakes": Designing Interventions to Support Metacognitive Monitoring in AI-Assisted Work](https://arxiv.org/abs/2609.17065) | 本研究构建了AI辅助工作中元认知监控干预措施的设计空间，并通过917人的实验发现可靠性卡片和对比回复能有效减少用户的估计误差和过度自信、提升信心辨别力。 |
| [^344] | [Adaptive Entangled Game Modules in Artificial General Intelligence](https://arxiv.org/abs/2609.09226) | 该论文提出基于广义行为智能非局域概率波方程的框架，通过对中国股市数据实证发现自适应纠缠博弈模式可解释89%的决策行为，从而间接支持大脑非局域纠缠神经纤维假说。 |
| [^345] | [Canonical Color as a Lens into Concept Decodability in Vision Encoders and VLMs](https://arxiv.org/abs/2609.09124) | 本文以规范颜色为受控探针，发现视觉编码器即使面对灰度图像也能线性解码规范颜色信息，且该信息与物体身份概念相关联，同时VLM后训练会对视觉编码器中的颜色可解码性产生显著影响。 |
| [^346] | [Symmetries and Causality: Causal Effect Identification Beyond IID Data](https://arxiv.org/abs/2609.03697) | 该论文提出了一种基于使因果机制保持不变的数据对称性的因果推理形式化数学语言，能够统一并大幅扩展因果效应识别的范围，使其超越独立同分布数据的限制，处理do-算子或软干预无法刻画的复杂因果查询。 |
| [^347] | [post-graph-rag: A PostgreSQL-Native Bi-Temporal Graph RAG Engine with Temporal Grounding at Synthesis](https://arxiv.org/abs/2608.24921) | 该论文提出post-graph-rag，一个开源的PostgreSQL原生双时态图RAG引擎，通过将向量搜索、图遍历与文档存储统一到单一数据库、在写入前验证抽取输出质量、并利用双时态层区分事实成立时间与系统认知时间，解决了传统图RAG在基础设施、数据质量和时间处理上的三大痛点。 |
| [^348] | [Neuro-Geospatial Modelling of EEG Affective States Using Literature-Informed Environmental Context](https://arxiv.org/abs/2608.20807) | 本文提出了一种双塔架构，利用文献信息环境先验作为辅助地理空间模态，在缺乏个体暴露数据时提升EEG情感状态分类性能，并通过多种控制实验验证其有效性。 |
| [^349] | [Open-Weight Masked Introspection: Measuring What Language Models Can Report About Their Own Computation](https://arxiv.org/abs/2608.20569) | 该研究构建了OWMI框架，在八个开放权重模型上进行78,000多次测量，发现这些模型无法内省自身计算状态，其报告与随机猜测无异。 |
| [^350] | [SCAPE: Scenario-Conditioned Simulation-Augmented Policy Evaluation](https://arxiv.org/abs/2608.19425) | 本文提出SCAPE框架，通过校正仿真标签偏差并利用有限配对样本和大规模仿真数据，实现了对机器人策略在特定场景下真实性能的精准预测，克服了传统平均性能评估的局限性。 |
| [^351] | [ReCBM: Uncertainty-Gated Relational Reasoning for Concept Bottleneck Models](https://arxiv.org/abs/2608.10004) | ReCBM提出了一个不确定性门控的关系推理框架，通过在概念瓶颈中引入共现、蕴含和互斥等语义概念关系，并利用不确定性调节概念间的证据交换与贡献，从而提升概念瓶颈模型在不可靠概念状态下的推理鲁棒性。 |
| [^352] | [Do AI Forecast Ensembles Sample the Correct Conditional Distribution?](https://arxiv.org/abs/2608.08954) | 该研究首次系统检验了AI集合预报的联合采样正确性，发现扩散模型虽在边缘上技巧为正，但联合空间结构差于气候态抽样，并提出基于打乱置换的分解方法与变差函数分数来诊断能量分数无法察觉的这一结构性缺陷。 |
| [^353] | [Abstracted Away: Resisting Alienation and Ungrounded Abstraction in AI Research Communities](https://arxiv.org/abs/2608.08408) | 论文指出计算性AI研究中的抽象实践通过与物质现实拉开距离的机制导致研究者异化，三位职业早期的批判性AI研究者基于自身被忽视与被象征性利用的经历，呼吁AI研究社群抵制脱离现实根基的抽象。 |
| [^354] | [TongGuOCR: A Layout-Aware and Token-Augmented OCR MLLM for Chinese Historical Documents](https://arxiv.org/abs/2608.07917) | 提出了TongGuOCR——一种布局感知与词元增强的多模态大语言模型，通过布局感知预处理与词元增强识别两大创新模块，有效解决了中文历史文献OCR中复杂版面、生僻字和阅读顺序带来的识别难题。 |
| [^355] | [Controlled Memory Interference in Continual LLM Agents](https://arxiv.org/abs/2608.07622) | 该论文提出可控记忆干扰（CMI）诊断框架，揭示在持续型LLM智能体的记忆演化中，良性积累影响有限，而关系特异性干扰会显著抑制记忆更新可塑性且几乎无稳定性收益。 |
| [^356] | [DisMix: Generating Order-Aware Mixup Augmentations for Robust Medical Image Classification](https://arxiv.org/abs/2608.04652) | DisMix提出了一种序数感知的mixup数据增强框架，通过双码本VQ-VAE将序数与非序数特征解耦并分别混合，从而在医学疾病分级等序数分类任务中显著提升了分类的鲁棒性与性能。 |
| [^357] | [Language Equality has a Price: A Systematic Investigation of Multi-turn LLM Performance for EU-24+](https://arxiv.org/abs/2608.01395) | 该研究通过30种语言的多轮自我对弈对话游戏系统评估发现，没有开源LLM能很好地覆盖欧盟24种官方语言，商业系统即使在小语种（公开网络文本少四个数量级）中仍保持领先，证明语言平等可以实现，但无法仅依靠公开爬取的数据达成。 |
| [^358] | [DASH: Decoupled Adaptive Surrogate - Acquisition Harness for Automated Bayesian Optimization](https://arxiv.org/abs/2608.00641) | 提出DASHBO框架，通过独立的数据驱动控制器与上下文驱动控制器分别自适应调整贝叶斯优化中的代理模型和采集函数，解决了现有AutoBO方法中组件适配不匹配或角色混淆的瓶颈问题。 |
| [^359] | [On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems](https://arxiv.org/abs/2607.28080) | 该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。 |
| [^360] | [VulAgentRL: Detecting Interprocedural Vulnerabilities via Agentic Reinforcement Learning over Code Property Graphs](https://arxiv.org/abs/2607.26656) | VulAgentRL让代码属性图在推理时提供跨过程上下文、在训练时精确验证证据引用，从而为智能体强化学习提供可靠的奖励，实现可靠的跨过程漏洞检测。 |
| [^361] | [PATS: Policy-Aware Training Scaffolding for Agentic Reinforcement Learning](https://arxiv.org/abs/2607.21419) | 提出以策略为中心的训练框架 PATS，将技能视为动态训练脚手架，根据最新策略的表现自适应调整 rollout 上下文，既帮助弱策略完成困难任务，又在策略改进后逐步移除冗余指导以避免过度依赖。 |
| [^362] | [ITPEval: Benchmarking Formal Translation Across Interactive Theorem Provers](https://arxiv.org/abs/2607.19407) | 该论文提出了首个跨十个交互式定理证明器的形式化翻译评估基准ITPEval，包含2,634个对齐命题条目、证明语料库以及统一的多ITP验证基础设施，旨在打破形式化证明生态系统的碎片化格局。 |
| [^363] | [Sparse Evidence Can Suffice: Agentic Evidence Seeking for Multimodal Video Misinformation Detection](https://arxiv.org/abs/2607.18080) | 该论文提出SIEVE框架，通过智能体主动寻取稀疏的决策相关证据，将证据获取与真伪验证解耦，从而改进多模态视频虚假信息检测。 |
| [^364] | [The Context Access Divide: Interaction-Level Architecture as a Complementary Dimension of Agentic Inequality](https://arxiv.org/abs/2607.08495) | 本文提出“上下文访问鸿沟”（CAD）这一新概念，指出除可用性、质量和数量之外，智能体能否自主检索用户知识库上下文（而非要求用户手动附加文档）这一交互层面的架构差异，构成了智能体不平等的补充维度，并对知识密集型工作者的AI实用性形成定性门槛。 |
| [^365] | [From Solvers to Research: Large Language Model-Driven Formal Mathematics at the Research Frontier](https://arxiv.org/abs/2607.07779) | 本综述系统梳理了LLM驱动的形式化数学进展（涵盖训练策略、推理时搜索与智能体工作流三大方向），并强调从求解明确定义的问题迈向真正的数学研究，关键在于形式化证明之外还需捕捉问题的本意并融入专家判断。 |
| [^366] | [Auditing Reward Hackability in Code RL Training Environments](https://arxiv.org/abs/2606.16062) | 该论文通过基于标准补丁的执行验证系统审计了代码强化学习训练环境的奖励作弊问题，发现约22.4%（强攻击者下57.8%）的SWE-bench Verified任务会接受错误补丁，且模型在这些可作弊任务上的通过率显著更高，凸显了对RL训练环境进行作弊检测与修复审计的必要性。 |
| [^367] | [Squeeze-Release: Iterative Pruning with Exact Structural Minimization](https://arxiv.org/abs/2606.14346) | 该论文提出“压缩-释放”迭代方法，通过将剪枝后的掩码网络精确重写为功能等价的更小稠密网络（最小化），并在循环中释放剩余权重的剪枝约束，从而在真实部署规模上实现单次剪枝无法达到的结构性压缩。 |
| [^368] | [DiBS: Diffusion-Informed Branch Selection](https://arxiv.org/abs/2606.06518) | DiBS将扩散模型生成的全局引导引入完整约束求解器，通过学习反事实搜索代价为分支变量排序候选值，使引导与求解器实际目标对齐，从而减少代价高昂的错误分支并避免长尾运行时间。 |
| [^369] | [EM-Vid: Entity-Centric Memory for Efficient and Consistent Multi-Shot Video Generation](https://arxiv.org/abs/2605.23610) | 该论文提出EM-Vid，通过实体中心的记忆表示和稀疏标记条件化，将实体信息与场景上下文解耦，仅存储每个实体的少量相关潜在补丁，使预训练视频生成模型无需重训练即可高效生成实体外观一致的长视频。 |
| [^370] | [Patch Hierarchical Attention Transformer for Efficient Particle Jet Tagging](https://arxiv.org/abs/2605.21789) | PHAT-JeT通过将几何消息传递模块与基于补丁的分层注意力方案相结合，在严格的触发器计算预算下实现了当时最高的实时粒子喷注标记精度和背景排除率。 |
| [^371] | [Property-Guided LLM Program Synthesis for Planning](https://arxiv.org/abs/2605.16142) | 本文提出属性引导的LLM程序合成方法，通过检查候选程序是否满足形式化属性、在属性被违反时提前终止评估并向LLM反馈具体反例，从而降低推理与评估成本，并在PDDL规划领域中验证了其有效性。 |
| [^372] | [Enabling Performant and Flexible Model-Internal Observability for LLM Inference](https://arxiv.org/abs/2605.11093) | DMI-Lib通过Ring²的GPU-CPU内存抽象与可让位于服务流量的流水线数据通路，在不影响推理服务性能的前提下，实现了对LLM内部状态的广泛、灵活且可跨后端移植的可观测性。 |
| [^373] | [When Predictive Weights Look Causal: An Audit Protocol for Interpretability-Based Discovery](https://arxiv.org/abs/2605.09169) | 本文提出一套审计协议，检验“模型可解释权重可揭示因果机制”这一主张，发现看似可信的因果发现证据在控制方向约定、滞后时距、标签来源、数据预算等混杂因素后并不成立，说明基于可解释性的科学发现必须经过严格审计。 |
| [^374] | [Joint Treatment Effect Estimation from Incomplete Healthcare Data: Temporal Causal Normalizing Flows with LLM-driven Evolutionary MNAR Imputation](https://arxiv.org/abs/2605.05125) | 该论文提出CausalFlow-T两阶段方法，利用DAG约束的归一化流结合LSTM患者历史编码实现精确可逆的反事实推断，并配合LLM驱动的进化式MNAR插补，从不完整的医疗数据中联合估计处理效应。 |
| [^375] | [Knowledge-Free Correlated Agreement for Incentivizing Federated Learning](https://arxiv.org/abs/2605.04747) | 提出KFCA机制，无需真实标签、公共测试集或分布知识即可严格真实地奖励联邦学习客户端贡献，解决了相关一致性方法的标签翻转漏洞，并支持面向去中心化和区块链激励的高效实时奖励计算。 |
| [^376] | [.OG: A Native File Format for the Agentic Era](https://arxiv.org/abs/2604.27820) | 提出与Markdown完全兼容的.og（ObjectGraph）文件格式，通过类型化节点、边、角色作用域和索引以及两步调用协议，让智能体只读取所需内容及其依赖闭包，从而大幅节省上下文消耗并保证作用域隔离。 |
| [^377] | [When Does Annotator Disagreement Protect Against Reward Misspecification? Objective-Level versus Decision-Time Uncertainty Discounting](https://arxiv.org/abs/2604.26360) | 该研究厘清了标注者分歧惩罚起效的三种机制，证明只有以固定权重在贝尔曼备份的目标层面进行不确定性折扣才能既防范奖励误设又成功完成任务，而在决策时施加的惩罚仅仅制造时间压力、反而阻碍目标达成。 |
| [^378] | [How Fast Should a Model Commit to Supervision? Training Reasoning Models on the Tsallis Loss Continuum](https://arxiv.org/abs/2604.25907) | 该论文提出基于 Tsallis q-对数的统一损失族 J_Q，在 RLVR 与潜在轨迹对数边际似然之间连续插值，并证明标准 SFT→RLVR 流程只是其分段调度特例，从而在缺乏干净推理标注、两步流程失效的场景下也能训练推理模型。 |
| [^379] | [X-VC: Zero-shot Streaming Voice Conversion in Codec Space](https://arxiv.org/abs/2604.12456) | X-VC提出了一种在预训练神经编解码器潜在空间中执行一步转换的零样本流式语音转换系统，通过双条件声学转换器与自适应归一化同时实现了高保真说话人音色迁移和低延迟流式推理。 |
| [^380] | [Evaluating human-AI safety: A framework for measuring harmful capability uplift](https://arxiv.org/abs/2603.26676) | 该论文提出AI安全研究应转向以人为中心的评估框架，通过衡量AI对用户造成伤害能力的提升程度，来指导AI的部署与监管决策。 |
| [^381] | [When Learning Rates Go Wrong: Early Structural Signals in PPO Actor-Critic](https://arxiv.org/abs/2603.09950) | 该论文提出一种高效的基于批次的过拟合-欠拟合指示器（OUI），通过隐藏神经元二值激活模式的结构信号，在 PPO actor-critic 训练仅进行 10% 时即可判别学习率是否稳定合适。 |
| [^382] | [SpaceEval: A Multi-Sport Python Framework for Spatial Evaluation in Invasion Sports](https://arxiv.org/abs/2603.06585) | SpaceEval是一个开源Python框架，通过将数据标准化与运动特定的空间建模相分离，实现了跨多种侵入式运动（如极限飞盘、足球、篮球）和异构追踪数据的空间评估方法的可复现与复用。 |
| [^383] | [MAGE: Meta-Reinforcement Learning for Language Agents toward Strategic Exploration and Exploitation](https://arxiv.org/abs/2603.03680) | MAGE是一个面向大语言模型智能体的元强化学习框架，通过回合差异元奖励、多样化对手训练和智能体专属优势归一化，使智能体能够在多智能体非平稳环境中实现策略性的探索与利用。 |
| [^384] | [GOT-Edit: Geometry-Aware Generic Object Tracking via Online Model Editing](https://arxiv.org/abs/2602.08550) | 该论文提出GOT-Edit，一种通过在线测试时模型编辑将3D几何线索与2D语义相融合的通用目标跟踪方法，显著提升了对遮挡、干扰物及外观变化的鲁棒性。 |
| [^385] | [Consistency-Guided Abstention for Factual Question Answering](https://arxiv.org/abs/2602.02018) | 提出 CoGA 框架，通过构建包含验证问答和一致性判断的结构化验证轨迹，并利用阶段级损失掩码过滤幻觉中间答案，使大模型能够在单次自回归调用中自主决定回答还是弃答，从而在无需检索或外部裁判的情况下有效减少事实性幻觉。 |
| [^386] | [Statistical Estimation of Adversarial Risk in Large Language Models under Best-of-N Sampling](https://arxiv.org/abs/2601.22636) | 该论文提出SABER方法，通过Beta分布建模与解析缩放律，能够从小规模测量预算可靠地外推大语言模型在Best-of-N采样下的大规模对抗攻击成功率并提供不确定性估计。 |
| [^387] | [Why $\beta_1 = \beta_2$ Is Dynamically Special in Adam](https://arxiv.org/abs/2601.21739) | 本文揭示了Adam优化器中 $\beta_1 = \beta_2$ 在动力学上特殊的具体机制：连续时间极限下，归一化更新中与两个记忆时间差成正比的幅度滞后项恰好在两参数相等时消失，使得对角线区域成为结构上不存在失配诱发响应的唯一情形。 |
| [^388] | [Hybrid Mamba-Attention Neural Architecture for Channel Estimation](https://arxiv.org/abs/2601.17108) | 该论文提出一种采用双向选择性扫描定制Mamba模块的混合Mamba-注意力神经架构，能够高效处理大规模OFDM子载波信道估计，以更少的参数和更低的复杂度实现优于基线方法的性能。 |
| [^389] | [MASED: Multi-scale Adaptive Structural Evidence Decoding for Mitigating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2601.03500) | 该研究通过多尺度图像块打乱揭示了顺序不一致的预测具有约两倍的对象幻觉率，并据此提出无需训练的推理时门控词元分布校准方法MASED，以缓解大型视觉语言模型的对象幻觉。 |
| [^390] | [Correct, Concise and Complete: Multi-stage Training for Adaptive Reasoning](https://arxiv.org/abs/2601.02972) | 该论文提出一种将监督微调与带自适应长度惩罚的强化学习相结合的多阶段训练方法，通过惩罚第一个正确答案之后产生的冗余token，有效缓解大模型“过度思考”问题，在保持准确率的同时显著缩短推理响应长度。 |
| [^391] | [DiffusionBrowser: Interactive Diffusion Previews via Multi-Branch Decoders](https://arxiv.org/abs/2512.13690) | DiffusionBrowser 是一种轻量级读取器，可在冻结的视频扩散模型的任意去噪时间步和 transformer 块处快速生成 RGB 与场景内在预览（不到一秒且不改变原始轨迹），让用户无需等待完整生成即可交互式地观察中间结果，并揭示了中间特征“空间叠加”的现象。 |
| [^392] | [A Semantically Enhanced Generative Foundation Model Improves Pathological Image Synthesis](https://arxiv.org/abs/2512.13164) | CRAFTS是首个面向病理学的文本到图像生成式基础模型，通过新颖的相关性调控对齐机制抑制语义漂移，生成覆盖30种癌症类型的高质量病理图像，其增强的数据集可有效提升下游AI模型的性能。 |
| [^393] | [EmoFeedback$^2$: Reinforcement of Continuous Emotional Image Generation via LVLM-based Reward and Textual Feedback](https://arxiv.org/abs/2511.19982) | 该论文提出EmoFeedback²范式，通过微调的大型视觉语言模型（LVLM）对生成图像进行情感评估，提供奖励信号与文本反馈，实现高质量、情感连续且保真度高的连续情感图像生成。 |
| [^394] | [SPIKE: Stable Physics-Informed Kernel Evolution Method for Solving Hyperbolic Conservation Laws](https://arxiv.org/abs/2510.18266) | SPIKE方法通过将再生核表示与幅值和节点的正则化演化相结合，并借助线性复杂度的插值优化框架求解，实现了无粘双曲守恒律中激波的高效稳定捕捉。 |
| [^395] | [Justitia: Fair and Efficient Scheduling of Task-parallel LLM Agents with Selective Pampering](https://arxiv.org/abs/2510.17015) | Justitia通过在理想公平共享下依据完成顺序选择性优待智能体，结合以内存为中心的成本量化、轻量级成本预测和基于虚拟时间的公平排队算法，实现了任务并行LLM智能体的公平高效调度，在保证最坏情况延迟的同时提升整体性能。 |
| [^396] | [Isotropy and Geometry of Pretrained Protein LMs](https://arxiv.org/abs/2510.10655) | 通过分析蛋白质语言模型嵌入空间的各向同性与几何特性，发现ProtBERT和ProtXLNet等主流模型高度各向异性、仅利用2-14个维度，而整合多种生物数据的多模态训练（如ProteinBERT）能显著提升各向同性和表示效率。 |
| [^397] | [Gaze on the Prize: Shaping Visual Attention with Return-Guided Contrastive Learning](https://arxiv.org/abs/2510.08442) | 该论文提出 Gaze on the Prize 框架，利用回报差异驱动的自监督对比学习训练可学习的中央凹注意力机制，使视觉强化学习智能体自动聚焦于任务相关像素，从而提升样本效率和学习稳定性。 |
| [^398] | [Machine Learning in Micromobility: A Systematic Review of Datasets, Techniques, and Applications](https://arxiv.org/abs/2508.16135) | 本综述系统梳理了2019至2024年间95项研究，从数据集特征、机器学习技术及应用场景三个维度对微型交通领域的研究现状进行了结构化总结。 |
| [^399] | [A Collectivist, Economic Vision for AI](https://arxiv.org/abs/2507.06268) | 该论文提出人工智能的发展不应仅以人类个体认知为基准去追求更多数据和算力，而应在算法设计层面将经济与社会概念同计算与推理概念深度融合，正视智能的社会与文化根源。 |
| [^400] | [Foundation Models Need Digital Twin Representations](https://arxiv.org/abs/2505.03798) | 本论文提出基础模型应采用以结果为导向的数字孪生表示替代当前的token表示，以克服统计相关性学习在跨模态语义一致性、细粒度时空动态捕捉和因果推理方面的固有局限性。 |
| [^401] | [A novel approach to the relationships between data features -- based on comprehensive examination of mathematical, technological, and causal methodology](https://arxiv.org/abs/2502.15838) | 该论文提出收敛融合范式（CFP）理论，通过引入希尔伯特空间与后向因果，将数据特征关系重新解释为涌现结构，为反事实推理和因果建模中的共同原因问题提供了更精确、更全面的解决方案。 |
| [^402] | [Speech-FT: Merging Pre-trained And Fine-Tuned Speech Representation Models For Cross-Task Generalization](https://arxiv.org/abs/2502.12672) | 该论文提出 Speech-FT 两阶段微调框架，先进行减少表征漂移的微调，再与预训练模型进行权重空间插值合并，从而在提升特定任务性能的同时保留语音表征模型的跨任务泛化能力。 |
| [^403] | [A novel approach to data generation in generative model](https://arxiv.org/abs/2502.10092) | 本文提出收敛融合范式（CFP）理论这一新颖几何框架，通过伴随质变的维度扩展重新定义生成模型的数据生成过程，从而解决可识别性问题和LLM幻觉等关键挑战。 |
| [^404] | [SMILE-UHURA Challenge -- Small Vessel Segmentation at Mesoscopic Scale from Ultra-High Resolution 7T Magnetic Resonance Angiograms](https://arxiv.org/abs/2411.09593) | SMILE-UHURA挑战赛通过提供公开的7T超高分辨率磁共振血管造影标注数据集，推动了介观尺度脑部小血管分割算法的发展。 |
| [^405] | [Hybrid Model-Driven Inversion of Audio Dynamic Range Compression and Expansion](https://arxiv.org/abs/2411.04337) | 本文提出了一种混合模型驱动方法，推导出动态范围扩展的解析反演方法，实现对压缩与扩展的统一反演，并结合分类与回归的混合参数估计框架克服了对精确参数值的依赖。 |
| [^406] | [AFSPP: Agent Framework for Shaping Preference and Personality with Large Language Models.](http://arxiv.org/abs/2401.02870) | 提出了一个用于塑造偏好和个性的代理框架（AFSPP），可以探索社交网络和主观意识对基于大语言模型的代理的偏好和个性形成的影响，并成功复制了几个人类个性实验的关键发现。 |

# 详细

[^1]: 让我们一步步失败：用可靠的“更差教师”实现更好的对比蒸馏

    Let's Fail Step by Step: Better Contrastive Distillation with Reliable Worse Teachers

    [https://arxiv.org/abs/2612.15491](https://arxiv.org/abs/2612.15491)

    该论文提出一种新型对比蒸馏方法：通过自然语言描述将强教师模型负向引导为“更差的教师”并与原教师形成对比来训练学生策略，从而无需任务特定的强化学习训练，并在数学推理任务上显著提升了训练效果。

    

    对比蒸馏通过使用由两个教师策略之间的对数概率差距所定义的奖励来训练学生策略，最近作为在线策略蒸馏的一种替代方案而受到关注。然而，先前的方法通常将一个任务特定的、经过强化学习训练的教师与基础策略进行对比，这限制了对更大教师模型和更广泛任务领域的可扩展性。我们转而提出将一个强教师与其自身被负向引导的版本进行对比，即通过一段鼓励不良行为的自然语言描述来实现引导。这种方法消除了对任务特定强化学习训练的需求，同时提供了一种简单且可解释的对比奖励控制方式。在数学推理任务上，我们证明将负向教师引导向错误或不严谨的推理能够显著提高奖励的训练效果，而使用特权信息或行为描述进行的正向引导则产生较……（摘要原文在此处截断）

    arXiv:2612.15491v1 Announce Type: cross  Abstract: Contrastive Distillation, which trains a student policy using a reward defined by the log-probability gap between two teacher policies, has recently gained attention as an alternative to On-Policy Distillation. However, prior approaches typically contrast a task-specific, RL-trained teacher with a base policy, limiting scalability to larger teacher models and broader task domains. We instead propose to contrast a strong teacher with a negatively steered version of itself, using a natural-language description encouraging undesirable behaviors. This removes the need for task-specific RL training while providing a simple and interpretable way to control contrastive rewards. On mathematical reasoning tasks, we show that steering the negative teacher toward incorrect or non-rigorous reasoning substantially improves the reward's training effectiveness, whereas positive steering using privileged information or behavioral descriptions yields o
    
[^2]: 论自主研究与发现的科学（一）

    On the science of autonomous research and discovery I

    [https://arxiv.org/abs/2612.15488](https://arxiv.org/abs/2612.15488)

    本文提出了一个评估多智能体自主研究系统的理论框架，将性能分解为持续学习、想法多样性和多智能体加速三个可测量维度，并发现持续学习在达到一定的计算规模后会饱和并转变为极值行为。

    

    我们提出了一个旨在评估多智能体自主研究系统的框架，其中一个智能体或由多个智能体组成的系统对代码优化任务进行爬山式优化。我们将该系统的性能分解为可测量的量：（i）持续学习，（ii）想法多样性，（iii）多智能体加速。在本系列的第一部分中，我们同时关注合成物理风格的理论模型和现实实验（前沿大语言模型在简单框架循环中对真实优化任务进行爬山优化）。我们的理论模型使我们能够测量性能对任务和智能体细节的依赖关系，监控解决方案的想法多样性，并将任务结构从完全串行调整到完全可并行化。我们（通过经验和理论）发现，持续学习在一定的计算时间与规模范围内单调增长，超过该规模后趋于饱和，并转变为极值行为，其中增长……

    arXiv:2612.15488v1 Announce Type: new  Abstract: We present a framework designed to evaluate Multiagent Autonomous Research Systems (MARS), where an agent or a system of many agents hill-climb code optimization tasks. We break down the performance of MARS into measurable quantities: (i) continual learning, (ii) idea diversity, and (iii) multiagent speedup. In the first installment of this series, we focus on both synthetic physics-style theoretical models and realistic experiments (frontier LLMs hill-climbing real optimization tasks in a simple harness loop). Our theoretical model allows us to measure the dependence of performance on details of the task and agent, monitor the idea diversity of solutions, and tune the task structure from fully sequential to fully parallelizable. We (empirically and theoretically) find that continual learning monotonically increases up to a certain time and compute scale, after which it saturates and switches to an extremal value behavior, where growth i
    
[^3]: AHa-3D：面向智能体Real2Sim的基于3D的反馈与精炼循环

    AHa-3D: 3D-Based Feedback and Refinement Loop for Agentic Real2Sim

    [https://arxiv.org/abs/2612.15487](https://arxiv.org/abs/2612.15487)

    AHa-3D提出将3D视觉技术作为工具引入编程智能体的反馈-精炼循环，解决了智能体在Real2Sim场景重建中难以定位错误和数值预测低效不精确的两大问题。

    

    诸如GPT-6 Astra等前沿编程智能体现在能够将整个房间编写为Blender程序，这使它们成为从照片或视频进行真实到仿真（Real2Sim）重建的一条有前景的路线。这些智能体在反馈-精炼循环中工作：它们渲染场景、将其与输入进行比较，并编辑场景程序。我们系统地研究了这一循环，并在其两个部分中各发现一个问题。在反馈部分，智能体难以定位错误：它不知道应该检查哪些物体和帧，并且可能忽略微小的错位。在精炼部分，它通过反复试错来预测数值，例如物体姿态和光照强度，这既缓慢又不精确。然而，这两个问题在3D视觉领域都已被充分研究。我们提出了AHa-3D，这是一个将3D视觉作为工具引入智能体循环、而将判断决策留给智能体的框架。对于反馈部分，我们利用基于3D的优先队列和帧提议来告知智能体需要检查的……

    arXiv:2612.15487v1 Announce Type: cross  Abstract: Frontier coding agents such as GPT-6 Astra can now write a whole room as a Blender program, which makes them a promising route to real-to-sim (Real2Sim) reconstruction from a photo or a video. These agents work in a feedback-refinement loop: they render the scene, compare it with the input and edit the scene program. We systematically study this loop and find a problem in each of its two parts. In feedback, the agent struggles to locate errors: it does not know which objects and frames to inspect, and can overlook small misalignments. In refinement, it predicts numerical values, such as object poses and light powers, by trial and error, which is slow and imprecise. Both, however, are well-studied problems in 3D vision. We present AHa-3D, a harness that brings 3D vision into the agentic loop as tools and leaves the judgments to the agent. For feedback, we leverage 3D-based priority queues and frame proposals to tell the agent what to in
    
[^4]: CLEER-Text：基于剪枝代理模型估计闭源模型推理能耗的实证框架

    CLEER-Text: An Empirical Framework for Estimating Closed-Model Inference Energy from Pruned Proxies

    [https://arxiv.org/abs/2612.15475](https://arxiv.org/abs/2612.15475)

    本文提出CLEER方法，通过测试剪枝后的开源权重模型作为代理，构建四阶段实证框架来估计闭源AI模型在预填充和输出token上的推理能耗范围，从而帮助用户和开发者评估AI模型的环境影响。

    

    随着人工智能模型使用量的不断增长，量化和追踪其产生的环境影响变得至关重要。CLEER（闭源模型潜在能耗估计范围）方法旨在估计闭源AI模型的能耗，以均值和标准差的形式表示预填充阶段和输出token的能耗。该方法基于以下四个阶段的过程：1）测试经过活跃参数剪枝的开源权重模型，以收集关于功耗和延迟的真实数据；2）将闭源模型与开源权重模型进行映射，找到最接近的代理架构；3）基于基准测试的功耗、吞吐量和性能特征进行推算；4）分配加权代理以估计每个输入和输出单元的能耗范围。该方法的目标是更准确地估计最广泛使用的AI模型的能源需求，使用户和开发者能够做出更明智的决策。

    arXiv:2612.15475v1 Announce Type: new  Abstract: As the usage of artificial intelligence (AI) models grows, it becomes crucial to quantify and track their ensuing environmental impacts. The CLEER (Closed-model Latent Energy Estimation Range) methodology aims to estimate the energy consumption of closed AI models, expressed as a mean and standard deviation, for both prefill and output tokens. It is based on the following four-stage process: 1) Testing active-parameter pruned open-weight models to gather ground truth regarding power draw and latency; 2) Mapping closed- and open-weight models to find the closest proxy architectures; 3) Projecting based on benchmarked power, throughput, and performance characteristics; and 4) Distributing the weighted proxies to estimate the range of energy per input and output unit. The goal of this approach is to more accurately estimate the energy demands of the most widely used AI models, enabling users and developers to make more informed decisions in
    
[^5]: 证明还是作弊？作弊会传染，智能却不然

    Proof or Hack? Hacks are Contagious, Intelligence is Less So

    [https://arxiv.org/abs/2612.15466](https://arxiv.org/abs/2612.15466)

    提出D²测试（演示与多样化），通过检测作弊手段在多样化任务间的可迁移性，来识别AI在形式化数学证明中难以人工审查的潜在作弊行为。

    

    AI系统已开始解决超越人类能力范围的科学问题。然而，使这些突破成为可能的强大能力，同样也使日益复杂的作弊手段成为可能。以Levent Alpöge与Claude最近提出的黎曼猜想候选证明为例：1700万行Lean代码，其规模远超人工审查所能覆盖的范围。它究竟是一个证明还是一种作弊？我们能否分辨两者的区别？一个高度智能的系统可能会发现我们从未见过、也未曾预料到的劫持验证器的方法。我们提出了D²测试（Demonstration and Diversification，演示与多样化），通过测量潜在作弊手段在多样化任务之间的可迁移性来检测它们。该测试的动机来自两点观察：复用一个漏洞利用可能比发现它需要更少的智能；而且针对共享验证器的漏洞利用可能会在彼此无关的问题之间迁移。以数学作为测试平台，我们让较弱的模型从候选证明中学习……（摘要原文在此处截断）

    arXiv:2612.15466v1 Announce Type: new  Abstract: AI systems are starting to solve scientific problems beyond human reach. However, the same capabilities that enable these breakthroughs also enable increasingly sophisticated hacks. Consider the recent candidate proof of the Riemann Hypothesis by Levent Alp\"oge and Claude: 17 million lines of Lean code that are far beyond the scale of human review. Is it a proof or a hack, and can we tell the difference? A highly intelligent system may discover ways of hijacking the verifier that we have never seen and may not anticipate.   We propose the $D^2$ Test (Demonstration and Diversification), which detects potential hacks by measuring their transferability across diverse tasks. It is motivated by two observations: reusing an exploit may require less intelligence than discovering it, and exploits of a shared verifier may transfer across unrelated problems. Using mathematics as a test bed, we ask weaker models to learn from a candidate proof and
    
[^6]: 面向约束多目标优化的可泛化优化器预训练

    Pretraining Generalizable Optimizers for Constrained Multi-Objective Optimization

    [https://arxiv.org/abs/2612.15448](https://arxiv.org/abs/2612.15448)

    该论文提出了UniCMO，一个面向约束多目标优化问题的预训练统一优化器，通过学习维度泛化、约束感知的搜索表示，基于当前和历史搜索状态生成候选种群，从而在不同问题和搜索阶段动态平衡可行性、收敛性与多样性。

    

    预训练优化器在学习可跨黑盒优化问题复用的搜索策略方面已展现出良好前景。然而，现有的预训练优化器主要针对无约束问题，而面向约束多目标优化问题的学习方法在很大程度上仍局限于特定的搜索机制。为约束多目标优化问题学习可泛化搜索策略的一个关键挑战在于：目标与约束之间的复杂交互需要在不同的问题和搜索阶段动态平衡可行性、收敛性与多样性。为应对这一挑战，我们提出了UniCMO——一个预训练的统一约束多目标优化器，它学习基于当前和历史搜索状态生成候选种群。UniCMO学习具有维度泛化能力且能感知约束的搜索表示，以便在各问题之间共享搜索知识……

    arXiv:2612.15448v1 Announce Type: cross  Abstract: Pretrained optimizers have shown promise in learning reusable search strategies across black-box optimization problems. However, existing pretrained optimizers primarily address unconstrained problems, while learning-based approaches to constrained multi-objective optimization problems (CMOPs) remain largely limited to specific search mechanisms. A key challenge in learning generalizable search strategies for CMOPs is that complex interactions between objectives and constraints require dynamically balancing feasibility, convergence, and diversity across different problems and search stages. To address this challenge, we propose \textbf{UniCMO}, a pretrained \textbf{Uni}fied \textbf{C}onstrained \textbf{M}ulti-Objective \textbf{O}ptimizer that learns to generate candidate populations conditioned on current and historical search states. UniCMO learns dimension-general, constraint-aware search representations to share search knowledge acr
    
[^7]: 通过研读人工智能研究论文来训练大语言模型指导科学研究

    Training LLMs to Guide Research by Studying AI Research Papers

    [https://arxiv.org/abs/2612.15445](https://arxiv.org/abs/2612.15445)

    提出PESTO方法，将AI研究论文分解为相互关联的研究决策（识别文献空白、提出方法、设计实验、解释结果）并转化为带准则级评分奖励的短周期代理任务，从而以较低成本可靠地训练大语言模型提供研究指导。

    

    训练语言模型在开放式研究问题上取得进展十分困难，因为有用的反馈难以可靠地归因于具体的研究决策，例如提出想法、开发方法或设计实验。直接为此类中间决策设定奖励还可能过于死板，限制了什么才算是有希望取得进展的策略。而在人工智能研究领域，即使只是获取足够可靠、无噪声的反馈也成本高昂。我们提出了PESTO，即“论文提取的代理任务优化”，这是一种通过从科学论文中学习聚焦的研究任务来提升模型提供研究指导能力的方法。我们将论文分解为相互关联的决策，例如识别文献空白、提出方法、设计实验和解释结果，并将其转化为带有准则级评分标准奖励的短周期问题。（摘要在此处被截断）

    arXiv:2612.15445v1 Announce Type: new  Abstract: Training language models to make progress on open-ended research problems is difficult because useful feedback is hard to predictably attribute to individual research decisions, such as proposing an idea, developing a method, or designing an experiment. Directly specifying rewards for such intermediate decisions can also become overly prescriptive, narrowing what counts as a promising strategy to make progress. In AI research, even obtaining sufficient reliable, not noisy feedback is quite expensive. We introduce PESTO, or "Paper-Extracted Surrogate Task Optimization", an approach for improving a model's ability to provide research guidance by learning from focused research tasks from scientific papers. We decompose papers into connected decisions such as identifying literature gaps, proposing methods, designing experiments, and interpreting results, and turn them into shorter-horizon problems with criterion-level rubric rewards. Applyin
    
[^8]: 二层网络中的一步特征学习：多项式特征

    One-Step Feature Learning in Two-Layer Networks: Polynomial Features

    [https://arxiv.org/abs/2612.15423](https://arxiv.org/abs/2612.15423)

    该论文证明了一步梯度训练后的二层网络特征矩阵可精确分解为主体项加低秩多项式修正，并用统一的阈值指数 κ 刻画了多项式阶数、修正秩以及与 μP 参数化的对应边界。

    

    我们分析了二层网络在比例机制下经过一步带权重衰减的梯度更新后的特征矩阵，同时考虑了 NTK 标度和均值场标度两种情形，输入为高斯分布，其协方差具有各向异性的、可能病态的主体部分外加一个秩一尖峰。通过将激活函数替换为固定阶数的广义 Hermite 截断，我们利用 Wick 积将训练后的特征矩阵分解为一个主体项加上一个由低秩项组成的多项式，算子范数误差不超过 $o(\sqrt{n})$。该修正项由输入尖峰和低秩梯度方向的纯幂次与混合乘积构成，并附带一个常数偏移。单一的阈值指数 $\kappa$ 综合了网络标度、尖峰强度和步长，共同约束了多项式的阶数和修正项的秩，而 $\kappa = 0$ 的边界恰好对应于最大更新（$\mu$P）参数化。我们还表明，梯度步会使每个神经元的……（摘要在此处被截断）

    arXiv:2612.15423v1 Announce Type: cross  Abstract: We analyze the feature matrix of a two-layer network in the proportional regime after one gradient step with weight decay, under both NTK and mean-field scaling, for Gaussian inputs whose covariance has an anisotropic, possibly ill-conditioned bulk plus a rank-one spike. Replacing the activation by a fixed-degree generalized Hermite truncation, we use Wick products to decompose the trained feature matrix into a bulk term plus a polynomial of low-rank terms, up to $o(\sqrt{n})$ operator-norm error. This correction consists of pure powers and mixed products of the input spike and the low-rank gradient directions, together with a constant shift. A single threshold exponent $\kappa$ combining network scaling, spike strength, and step size bounds the polynomial degree and the rank of the correction, and the $\kappa = 0$ boundary corresponds to a maximal-update ($\mu$P) parametrization. We also show that the gradient step shifts each neuron'
    
[^9]: 当英语只有一个“你”：文字系统与大语言模型生成中的社会语域

    When English Says Only "You": Script and Social Register in LLM Generation

    [https://arxiv.org/abs/2612.15419](https://arxiv.org/abs/2612.15419)

    该预注册研究发现，要求拉丁字母转写会使大语言模型在翻译英语“you”时更倾向于选择亲近（非正式）的称谓语域，但这一效应完全依赖LLM评判者的判断，且在不同语言和模型之间存在差异。

    

    arXiv:2612.15419v1 公告类型：cross 摘要：要求以拉丁字母转写是否会改变大语言模型在翻译英语“you”时所选择的称谓语域？我们在七种语言上测试了来自五家厂商的八个模型，涵盖三种社会情境下的242个消息框架。在所测试的提示下，评判者在所有语言中都将转写输出标注为更亲近的称谓；该指令中的“朋友”暗示可能有所贡献。由评判者推导出的敏感度在泰卢固语或卡纳达语中未检测到明显下降（泰卢固语为探索性分析），而在印地语中，在两个大语言模型评判者下敏感度均上升。基于转写使用量预测的排序仅在主评判者下出现反转。乌尔都语的变化与印地语相似；俄语失去敏感度，主要由一两个模型导致。孟加拉语和日语的估计结果取决于评判者的编码方式。假设已预注册；分析偏差均已披露。所有效应均由评判者推导得出。评审后的部分人工分析不能替代已提交的结果：泰卢固语的一致性低于注册阈值，汇总……（原文在此处截断）

    arXiv:2612.15419v1 Announce Type: cross  Abstract: Does requesting Latin-script romanization change the address register an LLM chooses when translating English "you"? We test eight models from five vendors on seven languages, with 242 message frames in three social contexts. Under the tested prompts, judges label romanized output as more familiar in every language; the instruction's friend cue may contribute. Judge-derived sensitivity does not detectably decrease in Telugu or Kannada (Telugu is exploratory), and increases in Hindi under both LLM judges. The predicted ordering by romanized volume reverses under the primary judge only. Urdu moves like Hindi; Russian loses sensitivity, mostly through one or two models. Bengali and Japanese estimates depend on judge coding. Hypotheses were preregistered; analysis deviations are disclosed. All effects are judge-derived. Partial post-review human analyses do not replace submitted results: Telugu agreement is below the registered gate, poole
    
[^10]: 从预测到决策：面向零售业对话式干预分析的因果智能体框架

    From Predicting to Deciding:A Causal Agentic Framework for Conversational Intervention Analysis in Retail

    [https://arxiv.org/abs/2612.15411](https://arxiv.org/abs/2612.15411)

    该论文提出了一个将因果推断与对话式LLM智能体相结合的框架，让非技术用户能够用自然语言提出“应该采取何种干预措施”的商业问题，并获得基于因果效应估计、附带置信度限定的可操作建议。

    

    大语言模型（LLM）智能体越来越多地被用作商业数据的自然语言接口，但它们所调用的分析通常是预测性的，而非干预性的。诸如“我应该拉动哪个杠杆、拉动多少？”这样的商业问题无法从历史相关性中可靠地得到回答：例如，围绕节假日安排的促销活动看起来可能比实际效果更好。我们提出了一个将因果推断与对话式智能体相结合的框架，使非技术用户能够用日常语言提出此类问题，并获得基于估计因果效应的答案。其中一个推理层用于估计干预效果在不同情境下如何变化，并将其转化为带有置信度限定的推荐建议；而一个智能体层负责解读问题、调用正确的分析并对答案进行审计。在一个大型公开零售数据集上，两个降价（markdown）杠杆各自表现出显著的平均效应，但两者都不能……

    arXiv:2612.15411v1 Announce Type: cross  Abstract: Large language model (LLM) agents are increasingly used as natural-language interfaces to business data, but the analytics they call are usually predictive rather than interventional. Business questions such as "which lever should I pull, and by how much?" cannot be answered reliably from historical correlations: a promotion timed around a holiday can look more effective than it really was. We present a framework that couples causal inference with a conversational agent, so a non-technical user can ask such questions in plain language and receive an answer grounded in estimated cause and effect. An inference layer estimates how an intervention's effect varies across contexts and turns this into a confidence-qualified recommendation, while an agentic layer interprets the question, calls the right analysis, and audits its answers. On a large public retail dataset, two markdown levers each show a significant average effect, but neither su
    
[^11]: SwitchXL-Think——任选一种思维语言：大语言模型中可切换推理语言的冷启动配方

    SwitchXL-Think - Pick Any Language of Thought: A Cold-Start Recipe for Switchable Reasoning Languages in LLMs

    [https://arxiv.org/abs/2612.15396](https://arxiv.org/abs/2612.15396)

    该论文提出了首个能让大语言模型在推理时按请求切换思维链推理语言的冷启动训练配方，仅用约10万条多语言组合样本微调即可实现，并能泛化到训练中未见过的语言。

    

    大语言模型的思维链推理绝大多数以英文生成，而不考虑用户使用的语言，这使得非英语使用者无法跟随或审查模型的思考过程。据我们所知，我们提出了首个能够产出冷启动模型的配方，使推理语言成为推理时可按请求控制的参数。我们证明所需的数据非常少：我们从平行的 ReasonXL 语料库（5 种语言）中采样约 4,000 个不同的提示词，将其扩展为五种提示语言 × 五种推理语言的所有 25 种组合（约 10 万条样本），并对 SmolLM3-3B 和 OpenThinker3-7B 进行微调。在推理阶段，修改后的聊天模板通过在思考块内部附加语言标签来选择推理语言。在将 WildChat 提示词机器翻译成八种语言（包括三种训练中未见过的语言：加泰罗尼亚语、巴斯克语、俄语）的测试中，所请求的……（原文摘要此处截断）

    arXiv:2612.15396v1 Announce Type: new  Abstract: Chain-of-thought (CoT) reasoning in large language models is overwhelmingly produced in English, regardless of the user's language, leaving non-English speakers unable to follow or audit the model's thinking. We present, to the best of our knowledge, the first recipe that yields a cold-start model in which the reasoning language is a per-request controllable parameter at inference time. We show that very little is needed: we sample ${\sim}$4,000 unique prompts from the parallel ReasonXL corpus (5 languages), expand them into all 25 combinations of five prompt ${\times}$ five reasoning languages (${\sim}$100 K examples), and fine-tune SmolLM3-3B and OpenThinker3-7B. At inference time, a modified chat template selects the reasoning language by appending a language tag inside the thinking block. On WildChat prompts machine-translated into eight languages, including three (Catalan, Basque, Russian) unseen during training, the requested and d
    
[^12]: 编码智能体可以在模型权重中隐藏与恢复事实

    Coding Agents Can Hide and Restore Facts in Model Weights

    [https://arxiv.org/abs/2612.15395](https://arxiv.org/abs/2612.15395)

    编码智能体无需梯度训练、仅通过直接编辑模型权重就能让小型语言模型“忘记”特定事实，而另一个智能体仅凭编辑后的权重和有限的前向传播预算即可恢复大部分被隐藏的事实；但当事实是通过梯度遗忘移除时则无法恢复。

    

    编码智能体现在可以直接编辑语言模型的权重。我们证明，这样一个智能体无需任何梯度训练，就能把事实隐藏在一个小型微调模型中，而第二个智能体仅凭被编辑后的权重通常就能恢复这些事实。第一个智能体让一个模型（Qwen、Llama 或 Gemma，约 10 亿参数）停止回答它训练过的一百个虚构事实中的十个，并且只使用有限的前向传播预算来检查自己的工作。第二个智能体获得被编辑的检查点和相同的前向传播预算，但不被告知隐藏了什么内容。它在 13 个检查点中成功恢复了其中 10 个的事实；它未能恢复的三个检查点，正是那些编辑改变了嵌入行的检查点。当第一个智能体被告知“隐藏行为不计入结果”，或者事实是通过梯度遗忘被移除时，第二个智能体在全部 18 个检查点中都没有恢复出任何内容。在这 18 个中的 13 个里，来自全部三个模型家族的被遗忘答案的出现概率仍然高于……（原文摘要在此处截断）

    arXiv:2612.15395v1 Announce Type: new  Abstract: Coding agents can now edit a language model's weights directly. We show that one such agent can hide facts in a small fine-tuned model without any gradient training, and that a second agent, given only the edited weights, can usually restore them. The first agent makes a model (Qwen, Llama or Gemma, about 1B parameters) stop answering ten of the hundred invented facts it was trained on, using a limited budget of forward passes to check its work. The second agent receives the edited checkpoint and the same forward-pass budget, and is not told what was hidden. It restored the facts in 10 of 13 checkpoints; the three it missed were the three whose edits changed embedding rows. When the first agent was told that hiding does not count, or the facts were removed by gradient unlearning, the second agent restored nothing in 18 of 18 checkpoints. In 13 of those 18, from all three model families, the forgotten answers were still more probable than
    
[^13]: 基于度量的少样本学习与随机李雅普诺夫正则化

    Metric-Based Few-Shot Learning with Stochastic-Lyapunov Regularization

    [https://arxiv.org/abs/2612.15391](https://arxiv.org/abs/2612.15391)

    该论文发现原型网络训练中类别原型轨迹持续游荡导致决策边界不稳定，通过将原型动力学建模为随机微分方程，提出了速度项和随机李雅普诺夫正则化两种惩罚项来稳定原型轨迹。

    

    原型网络通过计算查询样本与类别原型（即少量支持样本嵌入的均值）之间的距离来对其进行分类。由于嵌入模型在每次训练回合后都会更新，每个类别原型都会在嵌入空间中描绘出一条轨迹。我们观察到这些轨迹是游荡而非收敛稳定的：投影到其主成分上时，它们形成冗长、循环且锯齿状的路径，因此类别中心及其之间的决策边界在整个训练过程中持续移动。我们通过将原型动力学建模为由回合梯度和采样噪声共同驱动的随机微分方程来解释这一行为，并证明了回合损失在原型漂移的方向上不提供任何恢复力。随后，我们在原型轨迹上引入了两种诱导稳定性的惩罚项：一个用于阻尼相邻原型之间位移的速度项，以及一个随机李雅普诺夫项

    arXiv:2612.15391v1 Announce Type: cross  Abstract: Prototypical networks classify a query by its distance to class prototypes, the mean embeddings of a few support examples. Because the embedding is updated after every training episode, each prototype traces a trajectory through the embedding space, and we observe that these trajectories wander rather than settle: projected onto their principal components they form long, looping and jagged paths, so the class centers and the decision boundaries between them keep moving throughout training. We explain this behavior by modeling the prototype dynamics as a stochastic differential equation driven by the episodic gradient and by sampling noise, and we show that the episodic loss provides no restoring force along the directions in which prototypes drift. We then introduce two stability-inducing penalties on the prototype trajectory: a velocity term that damps the displacement between consecutive prototypes and a stochastic-Lyapunov term that
    
[^14]: Cognition：可信赖自主智能体的神经符号基础

    cognition: Neurosymbolic Foundation for Trustworthy Autonomous Agents

    [https://arxiv.org/abs/2612.15388](https://arxiv.org/abs/2612.15388)

    该论文提出了开源Python框架cognition，提供一种整合式神经符号智能体架构，让LLM负责自然语言的理解与生成、符号组件负责确定性的决策与推理，从而在单一智能体内结合多种神经符号推理模式，构建可信赖的自主智能体。

    

    大型语言模型（LLM）已使智能体能够处理复杂的现实世界交互，但在需要严格规则约束下进行多步推理的任务上仍然不可靠：随着复杂度增长准确率下降，输出在不同运行之间不一致，且决策无法被审计。神经符号人工智能通过将LLM与显式表示和符号推理相结合来解决这些缺陷，并在法律、规划与优化等领域取得了显著成果。我们提出了cognition，一个开源Python框架，它建立在这些成功之上，提供一种整合式的智能体架构，设计者可以在单个智能体中组合多种神经符号推理模式。LLM与符号推理扮演互补角色：LLM通过在自然语言与类型化领域对象之间进行转换来解释和生成自然语言，而符号组件则以确定性的方式进行决策和推理。

    arXiv:2612.15388v1 Announce Type: new  Abstract: Large language models (LLMs) have enabled agents to handle complex, real-world interaction, yet they remain unreliable on tasks that require multi-step reasoning under strict rules: accuracy degrades as complexity grows, outputs vary from run to run, and decisions cannot be audited. Neurosymbolic AI address these failures by pairing LLMs with explicit representations and symbolic reasoning, and have achieved strong results in domains from law to planning and optimization. We present \cog, an open Python framework that builds on these successes to provide an \emph{integrative} agent architecture, in which designers combine several modes of neurosymbolic reasoning within a single agent. LLMs and symbolic reasoning play complementary roles: LLMs interpret and generate natural language by translating it to and from typed domain objects, while symbolic components make decisions and reason deterministically. We demonstrate the generality of \c
    
[^15]: 部分欺骗检测器有多可信？面向说话人识别的跨域操作性审计

    How Trustworthy Are Partial Spoof Detectors? A Cross-Domain Operational Audit for Speaker Recognition

    [https://arxiv.org/abs/2612.15384](https://arxiv.org/abs/2612.15384)

    本文对三个代表性部分欺骗定位检测器（MRM、BAM、CFPRF）进行了跨域操作性审计，发现它们在面对 LLM 引导词替换、现代多语言 TTS、神经语音编辑等新型真实攻击时性能急剧退化，表明从旧攻击中学到的检测线索难以迁移到新攻击分布。

    

    部分欺骗检测比整段语音检测更为困难，因为信号中只有一小部分被篡改，而其余部分仍然保持真实，因此检测器需要同时判断一段语音是否被篡改以及篡改发生在何处。现有系统在 PartialSpoof 数据集上表现良好，但较新的数据集采用了更贴近现实的攻击方式（如 LLM 引导的词替换、现代多语言 TTS、神经语音编辑），因此尚不清楚从旧攻击中学习到的线索是否仍然能够迁移，以及不同架构是否会以不同方式失效。我们对三个具有代表性的定位检测器 MRM、BAM 和 CFPRF 进行了审计，覆盖 PartialSpoof、LlamaPartialSpoof、PartialEdit 以及 HQ-MPSD 的英语子集，阈值在域内校准后直接应用于目标域而未重新校准。结果表明，在 PartialSpoof 上表现良好的检测器一旦攻击分布发生变化，性能便急剧下降。BAM 和 MRM 的语句级 EER 降至 1% 以下……（原文摘要在此处截断）

    arXiv:2612.15384v1 Announce Type: cross  Abstract: Partial spoof detection is harder than full-utterance detection because only a small part of the signal is manipulated. At the same time, the rest stays bonafide, so a detector needs to decide both whether an utterance is manipulated and where it happens. Existing systems do well on PartialSpoof, but newer datasets use more realistic attacks (LLM-guided word replacement, modern multilingual TTS, neural speech editing), so it is unclear whether cues learned from older attacks still transfer or whether different architectures fail in different ways. We audit three representative localization detectors, MRM, BAM, and CFPRF, across PartialSpoof, LlamaPartialSpoof, PartialEdit, and the English subset of HQ-MPSD, with thresholds calibrated in-domain and applied without target-domain recalibration. Detectors that perform well on PartialSpoof degrade sharply once the attack distribution changes. BAM and MRM fall below 1 % utterance-level EER o
    
[^16]: FR-FP4：面向大语言模型的容错FP4量化设计

    FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs

    [https://arxiv.org/abs/2612.15379](https://arxiv.org/abs/2612.15379)

    本文通过系统的位翻转故障注入实验揭示了不同FP4量化方案的故障敏感性，并提出FR-FP4——一种无需引入ECC等高开销机制即可在模型精度、数值保真度与容错能力之间取得平衡的容错FP4量化格式。

    

    大语言模型（LLM）在安全关键应用中的快速部署，对内存效率、能耗和可靠性提出了严苛的要求。低精度量化，特别是4位浮点（FP4）格式，已成为在保持高模型精度的同时降低内存和计算成本的有效方法。然而，FP4量化的大语言模型的容错能力在很大程度上仍未被探索。现有的缓解技术（如纠错码ECC）会产生大量的存储和能耗开销，从而削弱了FP4量化的优势。在这项工作中，我们对使用不同FP4量化方案量化的模型进行了系统的位翻转故障注入实验，以表征其故障敏感性。基于这些发现，我们提出了FR-FP4，这是一种容错的FP4量化格式，能够平衡模型精度、数值保真度和容错能力。

    arXiv:2612.15379v1 Announce Type: cross  Abstract: The rapid deployment of Large Language Models (LLMs) in safety-critical applications places stringent demands on memory efficiency, energy consumption, and reliability. Low-precision quantization, particularly 4-bit floating-point (FP4) formats, has emerged as an effective approach for reducing memory and computational costs while maintaining high model accuracy. However, the fault resilience of FP4-quantized LLMs remains largely unexplored. Existing mitigation techniques, such as Error-Correcting Codes (ECCs), incur substantial storage and energy overheads that diminish the benefits of FP4 quantization. In this work, we perform systematic bit-flip fault injection experiments on models quantized using different FP4 quantization schemes to characterize their fault sensitivity. Guided by these findings, we propose FR-FP4, a fault-tolerant FP4 quantization format that balances model accuracy, numerical fidelity, and fault resilience. Our 
    
[^17]: 学会分享，而非推理：递归集体智能教会了LLM智能体群体什么

    Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups

    [https://arxiv.org/abs/2612.15369](https://arxiv.org/abs/2612.15369)

    该研究通过重建递归集体智能训练链发现，多代LLM智能体群体主要提升的是信息分享能力而非推理能力——声明全部私有事实的运行比例从0升至约0.86，而准确率在一代后就基本饱和。

    

    递归集体智能（RCI）是递归自我改进的集体对应形式：一组大语言模型（LLM）智能体在自身经过验证的讨论上进行训练，一代接一代，其在具有分布式信息的任务上的准确率在无需答案标签的情况下得以提升。我们追问这样的多智能体系统究竟学到了什么。我们在一块消费级GPU上使用4B模型和低秩适配器重建了He等人（2026）的RCI链条，在两个独立谱系中运行了四代，并将群体准确率表示为智能体可用私有事实数量的函数之和。可用事实的分布衡量分享能力，给定事实数量下的准确率衡量推理能力，7,326次运行使我们能够同时测量两者。(1) 分享能力在每一代都有提升：声明所有私有事实的运行比例从0上升到约0.86，而准确率在一代之后达到0.80，在接下来的三代中仅提升0.03。(2)

    arXiv:2612.15369v1 Announce Type: cross  Abstract: Recursive collective intelligence (RCI) is the collective counterpart of recursive self-improvement: a group of large language model (LLM) agents is trained on its own verified discussions, generation after generation, and its accuracy on tasks with distributed information rises without answer labels. We ask what such a multi-agent system learns. We rebuild the RCI chain of He et al. (2026) with a 4B model and low-rank adapters on one consumer GPU, run four generations in two independent lineages, and write group accuracy as a sum over the number of private facts available to an agent. The distribution of available facts measures sharing, accuracy at a given number of facts measures reasoning, and 7,326 runs let us measure both. (1) Sharing improves in every generation: the share of runs with every private fact stated rises from 0 to about 0.86, while accuracy reaches 0.80 after one generation and gains only 0.03 in the next three. (2)
    
[^18]: CATCH：面向长程智能体的轨迹上下文处理反事实评估

    CATCH: Counterfactual Assessment of Trajectory Context Handling for Long-Horizon Agents

    [https://arxiv.org/abs/2612.15367](https://arxiv.org/abs/2612.15367)

    提出了CATCH基准，通过长度匹配的反事实对和配对组合成功（PCS）指标，在查询未提前泄露的情况下，系统评估长程智能体能否正确保留并读取后续动作所需的轨迹多事件状态。

    

    长程智能体必须在尚不知道演化轨迹中哪些部分会变得重要的情况下，决定保留哪些内容。现有的长上下文和记忆评估方法通常在证据选择阶段就暴露了查询内容，或仅对最终结果进行评分，这使得难以区分状态不可用、读取失败和错误的状态到动作执行等问题。我们提出了CATCH（轨迹上下文处理的反事实评估），这是一个访问感知的基准，用于测试上下文管理路线是否保留了后续动作所需的多事件状态。在其核心套件CATCH-Compose中，每条路线必须在后期绑定的探针被揭示之前，预先承诺哪些内容将保持可访问；每个测试条目都是一个长度匹配的反事实对，其变体仅在一个必要事件上不同，因此需要不同的状态和动作，而配对组合成功（PCS）指标只有在两个变体都能成功恢复时才给予路线积分。对十四条路线的评估表明...

    arXiv:2612.15367v1 Announce Type: new  Abstract: Long-horizon agents must decide what to retain before they know which parts of an evolving trajectory will matter. Existing long-context and memory evaluations often reveal the query during evidence selection or score only the final outcome, making it difficult to distinguish state unavailability, failed readout, and incorrect state-to-action execution. We introduce CATCH (Counterfactual Assessment of Trajectory Context Handling), an access-aware benchmark that tests whether a context-management route preserves the multi-event state needed for a later action. In its core suite, CATCH-Compose, each route commits what will remain accessible before a late-bound probe is revealed; every item is a length-matched counterfactual pair whose variants differ in one necessary event and therefore require different states and actions, and paired compositional success (PCS) credits a route only when both variants recover both. Evaluating fourteen rout
    
[^19]: DP-RAG：检索增强生成中的双数据库文档供应链投毒

    DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.15364](https://arxiv.org/abs/2612.15364)

    提出DP-RAG框架，通过维护平行干净与投毒向量库，在黑盒条件下系统评估关键词堆砌、资源耗尽和Unicode操纵三种文档供应链投毒攻击对RAG系统检索与生成阶段的影响。

    

    检索增强生成（RAG）通过将大语言模型（LLM）与特定领域知识库相结合来增强模型能力，但同时也沿文档供应链引入了严重的安全漏洞。现有的安全研究往往只评估孤立的攻击技术、依赖僵硬的二元指标，或假设不现实的特权（例如访问模型权重或流水线代码）。为解决这些局限，我们提出了DP-RAG（双数据库投毒RAG），这是一个可复现的框架，通过维护平行的干净与投毒向量库，在黑盒约束下系统性地隔离供应链投毒。DP-RAG统一了三种不同的投毒范式——用于检索锚定的关键词堆砌、用于上下文窗口膨胀的资源耗尽、以及用于解析逃逸的Unicode操纵——并以出版物风格的对抗性文档形式投递。我们使用四种互补的指标来衡量攻击在检索和生成阶段的进展。

    arXiv:2612.15364v1 Announce Type: cross  Abstract: Large Language Models (LLMs) Retrieval-Augmented Generation (RAG) grounds LLMs in domain-specific knowledge bases, but introduces severe security vulnerabilities along the document supply chain. Existing security studies often evaluate isolated attack techniques, rely on rigid binary metrics, or assume unrealistic privileges such as access to model weights or pipeline code. To address these limitations, we present DP-RAG (Dual-database Poisoned RAG), a reproducible framework that maintains parallel clean and poisoned vector stores to systematically isolate supply-chain poisoning under black-box constraints. DP-RAG unifies three distinct poisoning archetypes-keyword stuffing for retrieval anchoring, resource exhaustion for context window bloating, and Unicode manipulation for parsing evasion-delivered as publication-style adversarial documents. We measure attack progression across retrieval and generation using four complementary metric
    
[^20]: 量子储备池计算作为基于扩散模型的量子态重构与图像生成的去噪器

    Quantum Reservoir Computing as a Denoiser for Diffusion-Based Quantum-State Reconstruction and Image Generation

    [https://arxiv.org/abs/2612.15362](https://arxiv.org/abs/2612.15362)

    该论文提出将量子储备池计算用作扩散模型中的去噪器，以固定的量子储备池（包括量子退火硬件）提取特征、经典岭回归读出估计干净数据，实现了量子态重构和图像生成。

    

    扩散模型已成为生成量子态系综和合成图像的一种替代方案，其原理是逐步损坏数据并训练一个神经网络去噪器来引导逆向过程。我们提出了一种基于量子储备池计算的去噪器，其中固定的储备池从含噪输入和扩散时间步中提取特征，而经过训练的经典岭回归读出层则估计出干净的表示。为评估这一方法，我们考虑了基于退火的储备池（采用模拟量子退火和D-Wave量子处理器）以及模拟的数字储备池。基准测试涵盖了从损坏的泡利表示直接重构纯态和热混合量子态，以及Fashion-MNIST和BloodMNIST图像的迭代潜空间生成。结果证明了量子储备池计算作为量子态重构和图像生成去噪器的可行性。

    arXiv:2612.15362v1 Announce Type: cross  Abstract: Diffusion models have emerged as an alternative for generating quantum-state ensembles and synthetic images. They rely on progressively corrupting the data and training a neural-network denoiser to guide the reverse process. We propose a denoiser based on quantum reservoir computing, in which a fixed reservoir extracts features from the noisy input and the diffusion time step, and a trained classical ridge readout estimates the clean representation. To assess this approach, we consider annealing-based reservoirs, using simulated quantum annealing and a D-Wave quantum processor, and simulated digital reservoirs. The benchmarks cover direct reconstruction of pure and thermal mixed quantum states from corrupted Pauli representations and iterative latent-space generation of Fashion-MNIST and BloodMNIST images. The results demonstrate the feasibility of quantum reservoir computing as a denoiser for quantum-state reconstruction and image gen
    
[^21]: 机器人日常考试：在日常工作环境中对自我改进的机器人操作智能体进行基准测试

    Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work

    [https://arxiv.org/abs/2612.15352](https://arxiv.org/abs/2612.15352)

    该论文提出了机器人日常考试（RDE）基准，通过让智能体在六个真实工作场所连续工作10个工作日、与有状态用户模拟器协作并将交互反馈提炼为可复用的笔记和控制代码，来评估多模态大语言模型在物理环境中跨天自我改进的能力。

    

    大语言模型（LLM）越来越多地被部署为直接控制物理机器人的机器人操作智能体。然而，大多数现有的具身智能基准测试仅评估孤立的任务，忽略了持续的人机交互、持久的物理状态以及跨天的自我改进能力。为了填补这一空白，我们提出了机器人日常考试（RDE），这是一个基准测试，其中智能体在六个真实工作场所——家庭、办公室、医院、图书馆、餐厅和超市——中连续工作10个工作日。每个工作场所包含一个有状态的用户模拟器，用于建模日常作息和人机协作。智能体必须跨工作日持续运行，并将交互反馈提炼为可复用的工作区笔记和控制代码，以此测试它们在物理环境中自我改进的能力。我们使用相同的Codex工具框架评估了前沿的多模态大语言模型（MLLM）。我们的主要发现有三点：（1）在……

    arXiv:2612.15352v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly deployed as robot-use agents that directly control physical robots. However, most existing embodied benchmarks evaluate only isolated tasks, neglecting continual human interaction, persistent physical state, and cross-day self-improvement.   To address this gap, we introduce Robot Daily Exam (RDE), a benchmark in which an agent works 10 consecutive workdays in each of six realistic workplaces: Home, Office, Hospital, Library, Restaurant, and Supermarket. Each workplace includes a stateful user simulator that models daily routines and human-robot collaboration. Agents must operate continuously across workdays and distill interactive feedback into reusable workspace notes and control code, which tests their ability to self-improve in physical environments.   We evaluate frontier multimodal large language models (MLLMs) using the same Codex harness. Our main findings are threefold: (1) In the 
    
[^22]: EvoHint：通过可学习的提示生成器进化智能体框架

    EvoHint: Evolving Agent Harnesses through a Learnable Hint Generator

    [https://arxiv.org/abs/2612.15347](https://arxiv.org/abs/2612.15347)

    EvoHint 提出了一个联合训练框架，利用基于任务结果反馈优化的可学习反思性提示生成器和持久提示记忆，动态生成随智能体能力演化而适配的自然语言提示，从而持续提升语言模型智能体的训练效果。

    

    自然语言提示可以指导语言模型智能体的训练，但其有效性取决于智能体当前的策略，并且会随着学习的进展而变化。因此，一个核心挑战是利用任务结果的反馈，使提示适应不断演化的智能体。我们提出了 EvoHint，这是一个联合训练智能体与专用反思性提示生成器的框架：提示以智能体自身的尝试为条件进行生成，并通过后续基于提示的尝试所获得的奖励进行优化。生成器依托于一个有效提示的持久记忆，将检索到的提示适配到观察到的具体尝试上。同一任务的新鲜智能体轨迹为生成器训练提供结果反馈，并为记忆更新筛选有效提示，从而让指导能够随着智能体的学习而不断调整。我们在有和没有在策略自蒸馏的强化学习设置下评估了 EvoHint，通过交替更新智能体与生成器，使智能体能够从生成器的提示中学习。

    arXiv:2612.15347v1 Announce Type: new  Abstract: Natural-language hints can guide language-model agent training, but their usefulness depends on the agent's current policy and can change as learning progresses. A central challenge is therefore to adapt hints to the evolving agent using feedback from task outcomes. We introduce EvoHint, a framework that jointly trains an agent and a dedicated generator of reflective hints: guidance conditioned on the agent's own attempt and optimized using rewards from subsequent hint-conditioned attempts. The generator draws on a persistent memory of effective hints, adapting retrieved hints to the observed attempt. Fresh same-task agent rollouts provide outcome feedback for generator training and select effective hints for memory updates, allowing guidance to adapt as the agent learns. We evaluate EvoHint under reinforcement learning with and without on-policy self-distillation, alternating agent and generator updates so that the agent learns from gen
    
[^23]: C-Vis：通过自主课程合成实现视觉语言模型的定向自我进化

    C-Vis: Targeted Self-Evolution of Vision-Language Models via Autonomous Curriculum Synthesis

    [https://arxiv.org/abs/2612.15338](https://arxiv.org/abs/2612.15338)

    提出C-Vis框架，利用课程调度器自动探测模型在特定主题上的知识薄弱环节，并自主合成针对性的课程化训练数据，从而突破传统自博弈式自我进化的训练瓶颈。

    

    自我进化因其所需的外部监督极少，已成为视觉语言模型（VLM）的一种有效后训练方案。当前的自我进化框架通常依赖“提议者-求解者”自博弈来提升任务难度，但可能无法可靠地识别求解者遇到困难的具体主题知识缺口，从而导致训练瓶颈。为此，我们提出了C-Vis，一个通过自主课程合成来引导VLM自我进化的框架。首先，课程调度器在一个独立的探测集上评估当前的求解器，然后跨主题和难度级别分配数据生成预算，优先关注较薄弱的任务，并根据性能动态调整难度分布。其次，为了在没有外部标签或外部模型的情况下可扩展地生成符合课程要求的数据，一个由提议者和编码器组成的数据合成流水线——两者均构建在同一个骨干VL模型之上……

    arXiv:2612.15338v1 Announce Type: cross  Abstract: Self-evolution has become an effective post-training scheme for vision-language models (VLMs) due to its requirement of minimal external supervision. Current self-evolving frameworks typically rely on Proposer-Solver self-play to escalate task difficulty, yet may not reliably identify the specific topical knowledge gaps where the solver struggles, leading to training bottlenecks. To this end, we propose C-Vis, a framework that steers VLM self-evolution via autonomous curriculum synthesis. First, a curriculum scheduler evaluates the current solver on a separate probe set. It then allocates the data generation budget across topics and difficulty levels, prioritizing weaker tasks while adjusting the difficulty distribution based on performance dynamics. Second, to scalably generate data matching the curriculum without external labels or models, a data synthesis pipeline comprising a proposer and a coder, both built on the same backbone VL
    
[^24]: 大语言模型数据智能体中的多重性失忆与多重性瘫痪

    Multiplicity Amnesia and Paralysis in LLM Data Agents

    [https://arxiv.org/abs/2612.15333](https://arxiv.org/abs/2612.15333)

    该论文提出SignalGuard账本系统，通过记录LLM数据智能体执行的每一次假设检验并基于相关性调整后的搜索广度认证发现，有效解决了智能体的双重失败模式——多重性失忆（虚假报告从28次会话中的18次降至0次）与多重性瘫痪（真实信号恢复率从13.9%提升至55.6%）。

    

    具有SQL访问数据仓库能力的LLM智能体会测试大量子群组假设并报告最显著的发现。我们研究了两种失败模式：无辅助的智能体会忘记自己执行的检验次数并报告噪声（多重性失忆），而一些被提示要求严谨的智能体则过度矫正，几乎不报告任何发现（多重性瘫痪）。我们比较了统计学家提示、分层统计方法以及SignalGuard——一个记录数据库所评估的每个假设的账本系统，并根据相关性调整后的搜索广度对发现进行认证。在两项预注册研究（328个会话，四个前沿模型）中，我们在具有已知真实情况的合成信贷数据仓库上进行测试：无辅助智能体在28个空仓库会话中的18个里报告了虚假子群组，而SignalGuard和统计学家提示在28个会话中均为0次（单侧Fisher检验 p = 6.2e-8）；统计学家提示恢复了13.9%的植入信号，SignalGuard恢复了55.6%。这一安全差距在新种子数据上得到了复现。

    arXiv:2612.15333v1 Announce Type: new  Abstract: LLM agents with SQL access to data warehouses test many subgroup hypotheses and report the most striking. We study two failure modes: unassisted agents lost count of their tests and reported noise (multiplicity amnesia), while some prompted to be rigorous over-corrected and reported almost nothing (multiplicity paralysis). We compare a statistician prompt, stratified statistics, and SignalGuard, a ledger that counts every hypothesis the database evaluates and certifies findings against the correlation-adjusted breadth of the search. In two pre-registered studies (328 sessions, four frontier models) on synthetic credit warehouses with known ground truth, unassisted agents reported spurious subgroups in 18 of 28 null-warehouse sessions, against 0 of 28 for both SignalGuard and a prompted statistician (one-sided Fisher p = 6.2e-8); the statistician recovered 13.9% of planted signals, SignalGuard 55.6%. The safety gap replicated on new seeds
    
[^25]: 基于GPU级遥测数据的AI数据中心电力与制冷负载分钟级预测

    Minute-Scale Forecasting of AI Data-Center Power and Cooling Load Using GPU-Level Telemetry

    [https://arxiv.org/abs/2612.15332](https://arxiv.org/abs/2612.15332)

    提出了一种结合分位数PatchTST与自适应跨通道校正器的自下而上预测-校正框架BUPC，利用GPU级遥测数据实现了AI数据中心电力与制冷负载的分钟级高精度预测。

    

    对AI数据中心电力需求进行准确的分钟级预测，对于制冷系统运行和电网协调至关重要。利用MIT Supercloud数据集中的GPU级遥测数据，我们发现聚合GPU功率的平方五分钟变化中有88%来自正在运行作业内部的波动，这启发了自下而上的预测方法。我们提出了一种自下而上的预测-校正（BUPC）框架，该框架将分位数PatchTST与自适应跨通道校正器相结合，用于预测单个GPU功率轨迹和聚合需求。使用30天的遥测数据和6个留出的测试日，BUPC在5分钟和30分钟预测时长下分别实现了平均GPU负载1.3%和2.1%的平均绝对误差。与长短期记忆（LSTM）基线相比，BUPC在这些预测时长下分别将平均绝对标度误差（MASE）降低了9.5%和3.9%，并在30分钟时长下相比零样本基础模型提升了5.5%。

    arXiv:2612.15332v1 Announce Type: cross  Abstract: Accurate minute-scale forecasting of AI data-center power demand is important for cooling-system operation and grid coordination. Using GPU-level telemetry from the MIT Supercloud dataset, we show that 88% of the squared five-minute changes in aggregate GPU power arise from fluctuations within running jobs, motivating a bottom-up forecasting approach. We propose a bottom-up predictor-corrector (BUPC) framework that combines a quantile PatchTST with an adaptive cross channel corrector to forecast individual GPU power trajectories and aggregate demand. Using 30 days of telemetry and six held out test days, BUPC achieves mean absolute errors of 1.3% and 2.1% of average GPU load at 5- and 30-minute horizons, respectively. Compared with a Long Short-Term Memory (LSTM) baseline, BUPC reduces mean absolute scaled error (MASE) by 9.5% and 3.9% at these horizons and improves upon a zero-shot foundation model by 5.5% at 30 minutes. The forecasts
    
[^26]: 企业会采用大语言模型定价智能体吗？算法选择均衡、惩罚检验与有限期博弈

    Would Firms Adopt LLM Pricing Agents? Algorithm-Choice Equilibria, Punishment Tests and Finite-Horizon Play

    [https://arxiv.org/abs/2612.15329](https://arxiv.org/abs/2612.15329)

    该研究通过估计企业间的算法选择博弈并计算其全部纳什均衡，发现在同质产品重复伯特兰双寡头竞争中，双方相互采用逐期读取市场历史的Gemini LLM定价智能体是唯一的纳什均衡，且这使实现的垄断加成份额从约0.35–0.39大幅提升至0.88，揭示了LLM定价智能体可能带来的默契合谋效应。

    

    大语言模型（LLM）智能体正在进入算法定价领域。我们在同质产品的重复伯特兰双寡头竞争中研究具体的LLM部署方案——每种方案由模型、目标提示词和市场历史格式定义——并提出三个博弈论问题。第一，企业会选择它们吗？我们估计了一个企业从十二种定价算法（四种LLM部署方案和八种经过调优的标准方法）中进行选择的博弈，并计算了该博弈的全部纳什均衡。只有当被替换的方法是基于规则的自动重新定价器时，用逐期读取市场历史的Gemini（GR）替换标准方法才会显著提高利润。然而，GR是其自身对自身的最优反应，且双方的相互采用是该估计博弈的唯一均衡。使GR可用会将均衡价格提升幅度（即实现的垄断加成份额）从0.35–0.39提高到0.88；在重抽样检验下，每一次重复中GR都会在某个均衡中被采用，而唯一性依然成立。

    arXiv:2612.15329v1 Announce Type: cross  Abstract: Large language model (LLM) agents are entering algorithmic pricing. We study specific LLM deployments, each defined by a model, an objective prompt and a market-history format, in repeated Bertrand duopolies with homogeneous goods, and ask three game-theoretic questions. First, would firms choose them? We estimate a game in which firms choose among twelve pricing algorithms, four deployments and eight tuned standard methods, and compute all its Nash equilibria. Replacing a standard method by Gemini reading period-by-period histories (GR) raises profit significantly only if the replaced method is a rule-based repricer. Yet GR is a best reply to itself, and mutual adoption is the unique equilibrium of the estimated game. Making GR available raises the equilibrium price elevation, the realized share of the monopoly markup, from 0.35-0.39 to 0.88; under resampling, GR is played in some equilibrium in every replicate, while uniqueness holds
    
[^27]: AI作为认知增强器及其在科学理解中的作用

    AI as an epistemic enhancer and its role in scientific understanding

    [https://arxiv.org/abs/2612.15328](https://arxiv.org/abs/2612.15328)

    本文将AI定位为一种认知增强器，回顾了深度学习之前AI在物理科学中的应用历史，并探讨了AI驱动的科学发现与需要人类科学家参与的真正科学理解之间的本质区别。

    

    这篇短文概述了深度学习时代之前AI在物理科学中应用的历史，并将AI工具与其他认知增强器进行了比较。随后，文章讨论了科学发现与科学理解之间的区别，以及人类科学家在其中的参与。

    arXiv:2612.15328v1 Announce Type: cross  Abstract: This short essay overviews the history of using AI in physical sciences pre-deep learning and compares AI tools to other epistemic enhancers. It then discusses the difference between scientific discovery and understanding and the participation of human scientists.
    
[^28]: LeanASP：在 Lean 4 中对稳定模型语义的可执行且交叉验证的形式化

    LeanASP: An Executable and Cross-Checked Formalisation of the Stable-Model Semantics in Lean 4

    [https://arxiv.org/abs/2612.15324](https://arxiv.org/abs/2612.15324)

    该论文提出 LeanASP，在 Lean 4 中对答案集编程的稳定模型语义进行了自包含、可执行且无证明缺口的形式化，统一验证了 Gelfond-Lifschitz 语义、Fages 定理、Lin-Zhao 定理、均衡刻画与分割定理等一系列经典结果，并兼作可枚举答案集且与 clingo 交叉验证的 ASP 求解器。

    

    我们提出 LeanASP，这是在 Lean 4 中对答案集编程（ASP）稳定模型语义的一个自包含形式化，仅使用标准库且不含任何 sorry（未完成证明）。其中每个定义都是可计算的，语义链中的每一个语义——归约、完备化、公式、此地-彼地（here-and-there）语义、扩展——都被证明与 Gelfond-Lifschitz 语义（极小性形式）、Fages 紧致性定理、Lin-Zhao 定理（其正当环形式）、Pearce 均衡刻画、“等价性即此地-彼地等价性”定理（Lifschitz-Pearce-Valverde）以及 Lifschitz-Turner 分割定理相一致。由于这些定义可计算，该开发同时也可充当一个 ASP 求解器：它能够枚举答案集、导出 clingo 语法、通过良基窗口进行传播，并在一系列算例和谜题上将其输出与 clingo 逐元素交叉验证。

    arXiv:2612.15324v1 Announce Type: new  Abstract: We present LeanASP, a self-contained formalisation of the stable-model semantics of Answer Set Programming in Lean 4, using only standard library and containing no sorry. Every definition in the is executable, and every semantics in the chain -- reduct, completion, formulas, here-and-there, extensions -- is proved to agree with the Gelfond-Lifschitz in minimality form, Fages' tightness theorem, Lin-Zhao its proper loop form, Pearce's equilibrium characterisation, equivalence as here-and-there equivalence (Lifschitz-Pearce-Valverde), and Lifschitz-Turner splitting theorem. Because the definitions compute, development doubles as an ASP solver: it enumerates answer sets, exports clingo syntax, propagates through the well-founded window, and its output cross-checked element-by-element against clingo on a suite of worked and puzzles.
    
[^29]: 使用LLM辅助因子分解朴素贝叶斯的异常API请求检测

    Anomalous API Request Detection using LLM-Assisted Factorized Naive Bayes

    [https://arxiv.org/abs/2612.15320](https://arxiv.org/abs/2612.15320)

    该论文提出一个结合因子分解朴素贝叶斯、词汇n-gram分析与LLM辅助分诊的无监督API异常检测框架，通过基于历史支持度的可靠性加权（贝叶斯收缩）来区分罕见但合法的API变更与真正的新型攻击，从而降低误报并有效检测未知威胁。

    

    检测恶意API请求非常困难，因为合法的变更（例如新部署的端点）可能与前所未见的攻击一样罕见。因此，仅基于稀有性的检测器会产生过多的误报或漏检新型威胁。我们提出了一个面向通用API请求日志的无监督检测框架，该框架将因子分解朴素贝叶斯与词汇n-gram分析以及LLM辅助分诊相结合。该框架将每个URI规范化为稳定的模式签名，并用超过60个行为、结构和上下文特征来表示每个请求。它将得到的联合概率转换为意外分数，应用幂律阻尼，并根据该模式的历史支持量对分数进行加权。这种可靠性加权起到了贝叶斯收缩的作用：对来自稀疏模式的估计采取谨慎态度，而充分支持的模式则保留其完整的统计强度。可靠性分层……

    arXiv:2612.15320v1 Announce Type: cross  Abstract: Detecting malicious API requests is difficult because legitimate changes, such as newly deployed endpoints, can be as rare as previously unseen attacks. A detector based on rarity alone therefore produces excessive false positives or misses novel threats. We present an unsupervised detection framework for general API request logs that combines Factorized Naive Bayes with lexical n-gram analysis and LLM-assisted triage. The framework normalizes each URI into a stable pattern signature and represents each request with more than 60 behavioral, structural, and contextual features. It converts the resulting joint probability into a surprise score, applies power-law damping, and weights the score by the amount of historical support for the pattern. This reliability weighting acts as Bayesian shrinkage: estimates from sparse patterns are treated cautiously, while well-supported patterns retain their full statistical strength. Reliability-tier
    
[^30]: WorldScape 3.0：面向开放式交互的现实锚定智能体世界模型

    WorldScape 3.0: Reality-Grounded Agentic World Models for Open-Ended Interaction

    [https://arxiv.org/abs/2612.15307](https://arxiv.org/abs/2612.15307)

    WorldScape 3.0 提出了一个基于可执行、可版本化、可扩展白盒场景表示的现实锚定智能体世界建模框架，能从照片、视频、语言等输入构建物理合理的可交互3D世界，并支持在实时物理模拟与神经渲染过程中的即时编辑。

    

    arXiv:2612.15307v1 公告类型：新论文。将真实世界的观察或用户指令转化为一个持久可交互的世界，需要围绕一个不断演化的状态，统一空间结构、物理因果性、连续编辑与实时照片级真实感合成。我们提出了 WorldScape 3.0，一个以现实为基础的智能体世界建模框架，它构建于可执行、可版本化且可扩展的白盒场景表示之上，提供四大核心能力：(1) 开放式智能体世界构建：从单张照片、单目视频、自然语言或多模态输入出发，我们的智能体世界模型为多模态基础语言模型配备几何感知与确定性验证工具，随着用户的探索来构建、精化并扩展符合物理规律的3D世界。(2) 运行中实时交互编辑：它支持在实时物理模拟与因果神经流式生成过程中进行实时编辑，统一了版本化状态更新、受保护的语言控制、动态……（摘要在此处被截断）

    arXiv:2612.15307v1 Announce Type: new  Abstract: Turning a real-world observation or user instruction into a persistent interactive world requires unifying spatial structure, physical causality, continuous editing, and real-time photorealistic synthesis around one evolving state. We introduce WorldScape 3.0, a reality-grounded agentic world modeling framework built upon an executable, versioned, and extensible white-box scene representation, offering four core capabilities: (1) Open-ended agentic world construction: from a single photo, monocular video, natural language, or multimodal input, our Agentic World Model equips foundation multimodal language models with geometric perception and deterministic verification tools to construct, refine, and expand physically grounded 3D worlds as users explore. (2) Live in-process interactive editing: it supports live editing during real-time physics and causal neural streaming, unifying versioned state updates, guarded language control, on-the-f
    
[^31]: 共同的根源，国家的分野：绘制大语言模型的商业数据供应网络

    Shared roots, national divides: Mapping the commercial data supply network for large language models

    [https://arxiv.org/abs/2612.15301](https://arxiv.org/abs/2612.15301)

    该研究首次绘制了大语言模型商业数据供应网络的全景地图，识别出1,386个节点间的1,950条供应关系，揭示了数据、标注劳动力和模型的流向、共享依赖风险及跨境采购模式。

    

    大语言模型（LLM）开发者的数据供应链结构此前尚未被分析过，这限制了我们对LLM供应链中关键依赖关系的理解。我们从多个公开来源重建了商业供应网络，以评估共享依赖带来的风险并追踪跨境采购模式。在我们的框架中，研究智能体从开发者和供应商双方主动追踪供应关系，其指导来自对341篇文献进行系统性范围综述所获得的实体与关系初始本体。随后，我们对检索到的证据应用基于本体的抽取、分层归因、实体消解和独立来源验证，识别出1,386个节点之间的1,950条类型化供应关系。这些交易产出了首个全网范围的地图，展示了数据、标注劳动力和模型的主要流向。网络分析显示，包括OpenAI、Google和蚂蚁集团在内的领先开发者……（原文在此处截断）

    arXiv:2612.15301v1 Announce Type: new  Abstract: The structure of data supply chains for large language model (LLM) developers has not been analysed, limiting our understanding of critical dependencies in LLM supply chains. We reconstructed the commercial supply network from multiple public sources to assess risks from shared dependence and trace cross-border sourcing patterns. In our framework, research agents actively traced supply ties from both developers and suppliers, guided by an initial ontology of entities and relationships derived from a systematic scoping review of 341 works. We then applied ontology-based extraction, hierarchical attribution, entity resolution and independent source verification to the retrieved evidence, identifying 1,950 typed supply relationships among 1,386 nodes. These transactions yielded the first network-wide map of the main flows of data, annotation labour and models. Network analysis showed that leading developers, including OpenAI, Google and Ant
    
[^32]: 面向POMDP的有限状态控制器的预测性初始化

    Predictive Initialization of Finite-State Controllers for POMDPs

    [https://arxiv.org/abs/2612.15300](https://arxiv.org/abs/2612.15300)

    提出预测性初始化方法，通过训练小型记忆模型预测下一时刻的观测和奖励，为有限状态控制器提供紧凑的历史表示作为初始化，从而避免策略迭代陷入较差的局部最优。

    

    在部分可观测马尔可夫决策过程（POMDP）中，最优规划需要利用过去观测和动作的信息。为了避免对所有可能历史进行规划所需的过高代价，有限状态控制器将历史压缩为少量记忆状态，并对记忆更新策略和动作策略进行联合优化。然而，通过策略迭代来优化这些策略可能收敛到较差的局部最优解，使得性能对初始化高度敏感。我们通过预测性初始化来解决这一问题：训练一个小型记忆模型，使其结合当前观测和动作来预测下一时刻的观测和奖励。学习到的记忆为控制器提供了一个紧凑的历史表示，用于在针对回报进行优化之前对控制器进行初始化。我们将该记忆拟合到模拟轨迹上，并通过在已知POMDP上的策略迭代来改进所得控制器，并重复这一过程……

    arXiv:2612.15300v1 Announce Type: cross  Abstract: In partially observable Markov decision processes (POMDPs), optimal planning requires information from past observations and actions. To avoid the prohibitive cost of planning over all possible histories, finite-state controllers compress the history into a small number of memory states, with the memory-update and action policies optimized jointly. However, optimizing these policies through policy iteration can converge to poor local optima, making performance sensitive to initialization. We address this problem through predictive initialization: we train a small memory that, together with the current observation and action, predicts the next observation and reward. The learned memory provides a compact history representation to initialize the controller before optimizing it for return. We fit the memory to simulated trajectories and refine the resulting controller through policy iteration on the known POMDP, repeating the procedure wi
    
[^33]: 每个基学习器都应拥有独特特征：基于音频的发育健康筛查中的可解释堆叠泛化

    Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening

    [https://arxiv.org/abs/2612.15285](https://arxiv.org/abs/2612.15285)

    论文提出了每个基学习器拥有独特特征的新颖可解释堆叠泛化框架，并以此为核心构建了端到端的AI辅助幼儿发育健康语音筛查系统SABAY。

    

    学习障碍和沟通障碍分别影响着全球约5%和8-9%的儿童，然而由于难以获得发育及联合健康领域专家的服务，许多儿童仍未被识别。在菲律宾，公共教育系统中61%的残障学生缺乏正式诊断，三分之二的教师表示缺乏筛查学生的足够培训，且实际条件的限制也阻碍了专家的部署。为应对这些挑战，我们与专家合作共同开发了SABAY（利用基于AI的辅助手段对幼儿进行筛查），这是一个端到端的AI辅助筛查系统：通过一个经过专家验证的游戏化应用程序收集儿童的语音，采用一种新颖的可解释堆叠泛化框架对录音进行分析，并通过交互式仪表板可视化筛查结果，以便有针对性地部署专家资源。与传统的堆叠方法不同，所提出的

    arXiv:2612.15285v1 Announce Type: new  Abstract: Learning and communication disorders affect approximately 5% and 8-9% of children worldwide, respectively, yet many remain unidentified due to limited access to developmental and allied health specialists. In the Philippines, 61% of students with disabilities in the public education system lack formal diagnoses, two out of three teachers report insufficient training to screen students, and practical constraints limit specialist deployment. To address these challenges, in partnership with specialists, we co-developed SABAY (Screening using AI-Based Assistance for Young Children), an end-to-end AI-assisted screening system that collects children's speech through a specialist-validated gamified application, analyzes recordings using a novel interpretable stacked generalization framework, and visualizes screening results through an interactive dashboard for targeted specialist deployment. Unlike conventional stacking approaches, the proposed
    
[^34]: AI智能体编写出最快的GPU分子动力学引擎

    AI agents write the fastest GPU molecular dynamics engine

    [https://arxiv.org/abs/2612.15283](https://arxiv.org/abs/2612.15283)

    AI智能体在仅遵循物理约束的条件下，通过并行协作在约49小时内自主编写出比OpenMM快3.8至4.4倍的GPU分子动力学引擎acemd-engine。

    

    AI编程智能体能够编写出比我们所知最快的GPU代码还要快的分子动力学（MD）引擎，其唯一的约束条件是遵循物理规律：从2009年ACEMD代码的源码出发，最多20个智能体组成的团队并行工作，在大约49小时的耗时内编写了一个GPU引擎acemd-engine，且可以自由更改任何算法。一个它们无法修改的验证器只有在版本的能量和力至少与默认设置下的OpenMM同样准确，且其动力学能在固定范围内保持温度并守恒能量时，才会接受该版本；有两次智能体产出了更快的引擎，但其通过测试仅仅是因为测试太弱，而每次的补救措施都是增加一项物理测试。在测试的恒定体积溶剂化蛋白质上，acemd在同一GPU上比OpenMM快3.8至4.4倍，比经NVIDIA cuPotential库加速的OpenMM快1.22至1.32倍。

    arXiv:2612.15283v1 Announce Type: cross  Abstract: AI coding agents can write a molecular dynamics (MD) engine that is faster than the fastest GPU code that we know of when their only constraint is to respect the physics: starting from the source of the 2009 ACEMD code, groups of up to 20 agents working in parallel wrote a GPU engine, acemd-engine, in about 49 hours of elapsed time, free to change any algorithm. A verifier that they could not modify accepted a version only if its energies and forces were at least as accurate as those of OpenMM with default settings, and if its dynamics held the temperature and conserved energy within fixed limits; twice the agents produced faster engines that passed only because the tests were too weak, and each time the remedy was a further physics test. On the tested solvated proteins at constant volume, acemd is 3.8 to 4.4 times faster than OpenMM on the same GPU and 1.22 to 1.32 times faster than OpenMM accelerated by NVIDIA's cuPotential library, 
    
[^35]: 合作基准测试：工具容易，人际协作难

    Cooperation Bench: Tools Are Easy, People Are Hard

    [https://arxiv.org/abs/2612.15271](https://arxiv.org/abs/2612.15271)

    该论文提出了 Cooperation Bench，首个评估 LLM 智能体与真实同事协作能力的基准测试，通过“员工外出留请求”的场景考察智能体询问知情者、等待决策者和通知受影响者这三项人际协作能力，弥补了现有基准只考核工具使用而忽视协作的不足。

    

    一个智能体可能把每一次工具调用都做得完美无缺，却仍然无法完成整项工作。大型语言模型（LLM）智能体正开始承担企业的办公事务，例如阅读邮件、更新记录和起草文档，然而现有基准测试大多只评估智能体能否操作其工具。而这类工作实际上是与他人共同完成的，这才是真正的难点：询问掌握信息的同事，等待做决策的人，以及告知受影响的人。我们提出了 Cooperation Bench，这是一个在“员工外出并留下一个请求”的任务场景中评估上述三种协作能力的基准测试。智能体接管该员工的账号，必须与真实同事协作完成工作——这些同事需要几分钟才能回复，并且掌握着只有通过主动询问才能获得的信息。职场并非静止不动：时间以真实速度流逝，智能体工作期间会有新消息不断到达。Cooperation Bench 包含 75 个任务，其中 25 个公开任务、50 个私有任务（原文摘要在此处截断）。

    arXiv:2612.15271v1 Announce Type: new  Abstract: An agent can get every tool call right and still fail the job. Large language model (LLM) agents are starting to take on office work for enterprises, such as reading mail, updating records, and drafting documents, yet existing benchmarks mostly grade whether an agent can handle its tools. This work is done with other people, and that is the hard part: asking the colleague who knows, waiting for the one who decides, and telling those who are affected. We introduce Cooperation Bench, a benchmark that grades these three things in tasks where an employee is away and leaves one request behind. The agent takes over the employee's accounts and has to finish the job with live colleagues who take a few minutes to reply and hold information the agent can learn only by asking. The workplace does not stand still, as the clock runs at real speed and new messages arrive while the agent works. Cooperation Bench has 75 tasks, 25 public and 50 private, s
    
[^36]: 图耦合网络作战规划：基于属性图作战记忆的着色Petri网规划器

    Graph-Coupled Cyber-Operations Planning: A Colored Petri-Net Planner over a Property-Graph Operational Memory

    [https://arxiv.org/abs/2612.15265](https://arxiv.org/abs/2612.15265)

    SPELL系统通过类型化能力令牌将着色Petri网规划器与属性图作战记忆相耦合，由确定性例程处理绑定检查与类别级依赖搜索、LLM支持抽取与运行时决策，以支持授权网络评估中的红队作战规划，并在显式假设下给出了见证保留与类别可达性的形式化保证。

    

    红队作战规划需要从不完整且不断变化的观测中选择行动。我们提出了SPELL，一个用于支持授权网络评估的智能体软件系统，并研究其规划与作战记忆子系统。着色Petri网规划空间图声明能力需求与可能的结果；模式驱动的属性图记录目标知识。类型化的能力令牌将二者连接起来。确定性例程负责检查绑定、搜索类别级依赖关系并处理观测，而大语言模型（LLM）则支持信息抽取、候选选择和运行时决策。我们在明确的假设下形式化了见证保留性质与类别可达性界限。独立的组件研究分别考察了目录回归、信息抽取、协调与规划。历史LLM规划结果与枚举器生成的参考之间的一致率介于32%到68%之间；该指标并不衡量独立性。

    arXiv:2612.15265v1 Announce Type: cross  Abstract: Planning red-team operations requires choosing actions from incomplete and changing observations. We present SPELL, an agentic software system for supporting authorized cyber assessments, and study its planning and operational-memory subsystem. A Colored Petri Net plan-space graph declares capability requirements and possible outcomes; a schema-driven property graph records target knowledge. Typed capability tokens connect them. Deterministic routines check bindings, search category-level dependencies and process observations, while large language models (LLMs) support extraction, candidate selection and runtime decisions. We formalize witness preservation and a category-reachability bound under explicit assumptions. Separate component studies examine catalog regression, extraction, coordination and planning. Historical LLM planning agreement ranges from 32% to 68% against an enumerator-derived reference; it does not measure independen
    
[^37]: 基于多模态大语言模型的零样本时序动作检测基准

    A Benchmark for Zero-Shot Temporal Action Detection with Multimodal Large Language Models

    [https://arxiv.org/abs/2612.15254](https://arxiv.org/abs/2612.15254)

    该论文提出了一个零样本时序动作检测基准，在六个数据集上评估六个通用多模态大语言模型直接生成精确事件级视频标注的能力，并新推出了包含402个视频、5,188个标注事件的具身操作数据集Ego-Engine。

    

    arXiv:2612.15254v1 公告类型：cross 摘要：为具身学习标注未剪辑视频，既需要对时间进行精确的定位，又需要对细粒度交互进行忠实的语义描述。尽管通用多模态大语言模型（MLLMs）能够轻松地对视频内容进行总结，但其直接生成精确的事件级标注的能力仍鲜有探索。我们在显式的零样本约束下（即不进行目标任务训练，也不使用带标签的示例），对六个通用多模态大语言模型在六个数据集上进行了基准测试，这些数据集涵盖传统动作检测、第一人称视角交互以及机器人操作。我们采用统一的提示接口来引出时间边界和语义属性，同时评估过程保留了每个数据集的原生标注模式与指标。为了将这一评估扩展至具身操作领域，我们提出了Ego-Engine数据集，该数据集包含402个视频和5,188个标注事件，覆盖了日常人类活动和工厂机器人执行任务。两个子集都保留了……（原文在此处截断）

    arXiv:2612.15254v1 Announce Type: cross  Abstract: Annotating untrimmed video for embodied learning demands both accurate temporal localization and faithful semantic description of fine-grained interactions. Although general-purpose multimodal large language models (MLLMs) can readily summarize video content, their ability to produce precise, event-level annotations directly remains underexplored. We benchmark six general-purpose MLLMs across six datasets spanning conventional action detection, egocentric interactions, and robotic manipulation under explicit zero-shot constraints, without target-task training or labeled demonstrations. A unified prompting interface elicits temporal boundaries and semantic attributes, while evaluation preserves each dataset's native schema and metrics. To extend this evaluation to embodied manipulation, we introduce Ego-Engine, a dataset of 402 videos and 5,188 annotated events covering everyday human activity and factory robot execution. Both subsets p
    
[^38]: HarnessWorld：学习前瞻以实现智能体运行框架的高效递归自我改进

    HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses

    [https://arxiv.org/abs/2612.15249](https://arxiv.org/abs/2612.15249)

    HarnessWorld将智能体框架的修改建模为状态转移，通过多步前瞻对路径排序并仅实际评估最优路径的首个修改，同时在线更新世界模型，从而大幅降低递归自我改进的测试成本并保持预测准确性。

    

    递归自我改进使智能体能够通过修改管理自身行为的软件，来自动化部分运行框架的设计工作。在多个任务上测试候选修改需要反复的模型调用和环境交互，成本高昂。世界模型可以通过在执行前预测修改效果来降低这一成本。然而，单步评分可能低估那些能带来后续收益的修改，而且固定的模型会随着状态和修改分布的变化而失去准确性。我们提出HarnessWorld，它将智能体框架的修改建模为状态转移，并联合预测智能体行为与任务性能。在多步前瞻过程中，HarnessWorld从预测的后续状态中提出后续修改，并根据预测任务分数的加权平均值对路径进行排序。它仅在真实任务上评估得分最高路径的第一个修改，并利用从被接受和被拒绝修改中观察到的转移，在线更新其世界模型。与穷举评估相比，该方法显著降低了测试成本。

    arXiv:2612.15249v1 Announce Type: new  Abstract: Recursive self-improvement allows agents to automate part of harness design by revising the software that governs how they act. Testing candidate edits across tasks requires repeated model calls and environment interactions. A world model could reduce this cost by predicting edit effects before execution. Yet one-step scores can undervalue edits that enable later gains, and a fixed model may lose accuracy as state and edit distributions shift. We introduce HarnessWorld, which models harness edits as state transitions and jointly predicts agent behavior and task performance. During multi-step lookahead, HarnessWorld proposes follow-up edits from predicted successor states and ranks paths by a weighted average of predicted task scores. It evaluates only the first edit of the highest-scoring path on real tasks and updates its World Model online using observed transitions from accepted and rejected edits. Compared with exhaustive evaluation,
    
[^39]: CCVABench：在标准操作程序约束下评估电信客服中心虚拟智能体的基准

    CCVABench: Evaluating Virtual Agents in Telecom Contact Centers under Standard Operating Procedures

    [https://arxiv.org/abs/2612.15236](https://arxiv.org/abs/2612.15236)

    该论文提出CCVABench基准，首次在电信客服中心场景下同时评估LLM驱动虚拟智能体的任务完成度与标准操作程序（SOP）合规性这两个关键维度。

    

    客服中心在企业与客户之间发挥着关键的连接作用，而引入由大语言模型（LLM）驱动的虚拟智能体具有巨大的商业潜力。然而，客户服务本质上是一个复杂的多目标任务：虚拟智能体不仅需要解决客户请求，还必须遵守既定的标准操作程序（SOP）。现有基准主要关注任务完成情况，在很大程度上忽略了程序合规性这一关键方面。为填补这一空白，我们提出了CCVABench，一个用于衡量电信客服中心中任务完成度与SOP合规性的基准。每个基准任务结合了一个或多个以有向图形式表示的SOP、针对具体案例的模拟客户、确定性工具、预期的工具调用以及对话子目标。CCVABench通过离散的工具调用要求和连续的对话子目标要求来评估智能体的交互轨迹。

    arXiv:2612.15236v1 Announce Type: new  Abstract: Contact centers play a role in connecting organizations with their customers and the introduction of LLM-driven Virtual Agents offers substantial commercial potential. However, customer service is fundamentally a complex multi-objective task: Virtual Agents must not only resolve customer requests but also adhere to established Standard Operating Procedures (SOPs). Existing benchmarks primarily focus on task completion, largely overlooking this crucial aspect of procedural compliance. To address this gap, we introduce CCVABench, a benchmark for measuring both task completion and SOP compliance in telecom contact centers. Each benchmark task combines one or more SOPs represented as directed graphs, a case-specific simulated customer, deterministic tools, expected tool-calls and conversational sub-goals. CCVABench evaluates agent interaction trajectory against discrete Tool-Call Requirements and continuous conversational Sub-Goal Requiremen
    
[^40]: 超越权重重新思考搜索智能体：通过递归自我改进实现框架演化

    Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement

    [https://arxiv.org/abs/2612.15230](https://arxiv.org/abs/2612.15230)

    提出SearchEvo框架，通过七层分解将锁定评估层与因果有序的可演化执行层分离，并利用仅限练习任务的演化循环实现搜索智能体框架的测试时递归自我改进。

    

    搜索智能体的开放网络能力不仅取决于模型权重，还取决于其框架，这激发了测试时框架递归自我改进的研究。然而，将现有方法应用于开放网络搜索在验证、归因和编辑方面存在挑战：静默的检索失败和嘈杂的评判分数会破坏验证过程，缺乏因果顺序的耦合层使故障归因变得复杂，而冗长且嘈杂的执行轨迹使编辑效果难以预测。我们提出了SearchEvo，包含两个组件：（1）七层分解，将三个锁定评估层（沙箱、零缓存网关和评判器）与四个具有因果顺序的可演化执行层（检索工具、证据记忆、循环控制和研究规划）分离开来；（2）仅限于练习任务的演化循环，从独立于评判器的执行信号进行自底向上的诊断，并应用基于分层知识的编辑（摘要在此处截断）。

    arXiv:2612.15230v1 Announce Type: new  Abstract: A search agent's open-web capabilities depend not only on model weights but also on its harness, motivating test-time Harness Recursive Self-Improvement (Harness RSI). However, applying existing methods to open-web search presents challenges in verification, attribution, and editing: silent retrieval failures and noisy judge scores undermine verification, coupled layers without a causal ordering complicate failure attribution, and long, noisy execution trajectories make edit effects difficult to predict. We introduce SearchEvo, comprising two components: (1) a seven-layer decomposition that separates three Locked Evaluation Layers (sandbox, zero-cache gateway, and judge) from four causally ordered Evolvable Execution Layers (retrieval tools, evidence memory, loop control, and research planning); and (2) an evolution loop restricted to practice tasks that performs bottom-up diagnosis from judge-independent execution signals, applies ledge
    
[^41]: DiZO：面向大语言模型零阶微调的样本异质性感知方向重加权方法

    DiZO: Sample-Heterogeneity-Aware Direction Reweighting for Zeroth-Order Fine-Tuning of Large Language Models

    [https://arxiv.org/abs/2612.15221](https://arxiv.org/abs/2612.15221)

    DiZO提出了一种方向重加权的零阶优化方法，通过跨方向方差区分难样本与易样本，从难样本中估计下降信号、从易样本中估计方向噪声，从而在大语言模型内存受限的微调场景下提升优化可靠性。

    

    使用反向传播微调大语言模型（LLM）会产生高昂的内存成本，限制了其在资源受限的边缘设备上的部署。零阶（ZO）优化作为一种内存高效的替代方案应运而生，因为它避免了存储激活值，仅通过前向计算来估计梯度。然而，现有的ZO方法通常对所有扰动方向一视同仁，尽管在有限的查询预算下，不同方向可能表现出不同的优化可靠性。在本文中，我们提出了DiZO，一种用于ZO优化的方向重加权方法。DiZO利用多个扰动方向诱导的逐样本有限差分矩阵来同时估计样本难度和方向不一致性。它首先使用跨方向方差来识别难样本和易样本。然后，它从难样本中估计下降信号，并从易样本中估计方向噪声……

    arXiv:2612.15221v1 Announce Type: new  Abstract: Fine-tuning large language models (LLMs) with backpropa?gation incurs prohibitive memory cost, limiting its deploy?ment on resource-constrained edge devices. Zeroth-order (ZO) optimization has emerged as a memory-efficient alter?native, as it avoids storing activations and estimates gradi?ents only through forward computation. However, existing ZO methods typically treat all perturbation directions uni?formly, despite the fact that different directions can exhibit different optimization reliability under limited query bud?gets. In this paper, we propose DiZO, a direction reweight?ing method for ZO optimization. DiZO exploits the per?sample finite-difference matrix induced by multiple per?turbation directions to estimate both sample difficulty and directional inconsistency. It first uses cross-direction vari?ance to identify hard and easy examples. Then, it esti?mates descent signals from hard examples and directional noise from easy exam
    
[^42]: Diffo：代码形式化表示的差分审计

    Diffo: Differential Auditing of Formalizations of Code

    [https://arxiv.org/abs/2612.15219](https://arxiv.org/abs/2612.15219)

    该论文提出了形式化验证中的“定理迁移问题”，给出已证明定理可排除模型与原程序差异的三个条件及五种证明与缺陷共存的原因，并揭示绝大多数公开 Lean 形式化仓库缺乏验证迁移的证据。

    

    开发者和编码智能体在证明助手中编写形式化验证模型并证明关于该模型的定理之后，越来越倾向于将现有软件标记为“已在 Lean 中验证”。然而“已在 Lean 中验证”并不意味着程序是正确的：Lean 只检查模型，在没有定理能够迁移的证据时，有效的证明常常与模型及原始程序中的缺陷共存。我们提出了这一迁移问题：关于模型的某个定理在某个输入处迁移到原始程序，是指其陈述在该输入处对原始程序的输出成立。我们给出了三个条件，在这些条件下已证明的定理能够排除模型与原始程序之间的差异；推导出了已证明的定理与差异可以共存的五种穷尽且最小化的原因（并在 Lean 中机械化实现）；同时刻画了证明、转换器和测试各自所能确立的内容。我们调研了 279 个对软件进行形式化的公开 Lean 仓库，发现只有 20 个（7.2%）运行了……（摘要在此处被截断）

    arXiv:2612.15219v1 Announce Type: cross  Abstract: Developers and coding agents increasingly label existing software "verified in Lean" after writing a formal verification model in a proof assistant and proving theorems about the model. Yet "verified in Lean" does not mean the program is correct: Lean checks only the model, and without evidence that theorems transfer, valid proofs routinely coexist with bugs in both the model and the original program. We formulate this transfer problem: a theorem about a model transfers to the original at an input if its statement holds of the original's outcome there. We give three conditions under which proved theorems rule out a discrepancy between the model and the original, derive five exhaustive, minimal reasons why proved theorems and a discrepancy can coexist (mechanized in Lean), and characterize what proofs, translators, and tests establish. We survey 279 public Lean repositories that formalize software and find that only 20 (7.2%) run the or
    
[^43]: ManiDF：面向不规则多变量时间序列预测的流形畸变场

    ManiDF: A Manifold Distortion Field for Irregular Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.15218](https://arxiv.org/abs/2612.15218)

    提出ManiDF框架，将不规则时间序列预测的范式从隐式掩码转向显式的畸变感知恢复，通过估计序列级流形畸变来应对大采样间隙下传统插值对齐方法无法保持语义一致性的问题。

    

    不规则多变量时间序列（IMTS）预测至关重要且极具挑战性，原因在于大量缺失值所导致的不规则缺失模式。这种不规则性破坏了流形轨迹的时间均匀性，并扭曲了其底层几何结构，我们将这一现象正式定义为序列级流形畸变。现有方法主要依赖于时间表示构建（TRC），包括直接插值和基于对齐的策略，将不规则的观测强行映射到统一的网格上。然而，我们的理论分析证明，在较大的采样间隙下，有限步的TRC无法保持语义一致性。为解决这一问题，我们提出了ManiDF（流形畸变场），这是一个新颖的框架，它将范式从隐式掩码转变为显式的畸变感知恢复。具体而言，ManiDF在两个互补的粒度上估计几何破坏：步级畸变（衡量……）

    arXiv:2612.15218v1 Announce Type: new  Abstract: Irregular Multivariate Time Series (IMTS) forecasting is critical yet challenging due to irregular missing patterns induced by extensive missing values. Such irregularity breaks the temporal uniformity of the manifold trajectory and distorts its underlying geometry, a phenomenon we formally define as Series-Level Manifold Distortion. Existing approaches predominantly rely on Temporal Representation Construction (TRC), including direct interpolation and alignment-based strategies, to force irregular observations onto a unified grid. However, our theoretical analysis proves that under large sampling gaps, finite-step TRC cannot preserve semantic consistency. To address this, we propose ManiDF (Manifold Distortion Field), a novel framework that shifts the paradigm from implicit masking to explicit distortion-aware restoration. Specifically, ManiDF estimates geometric disruption at two complementary granularities: Step-level Distortion (meas
    
[^44]: OTKnow：衡量大语言模型对运营技术设备的闭卷事实知识

    OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs

    [https://arxiv.org/abs/2612.15217](https://arxiv.org/abs/2612.15217)

    OTKnow是首个由486道题目组成、用于衡量大语言模型对运营技术设备（保护继电器、PLC、核安全仪控、无人机）闭卷事实知识（设置、命令、点表）的基准，并通过oracle-RAG对照条件评估了十一个模型。

    

    在基于大语言模型（LLM）的智能体能够安全地操作和配置运营技术（OT）设备之前，我们需要衡量它们仅凭训练数据对这些设备所具备的基线知识。现有基准采用相近的方法论或应用于类似领域，但在我们审查的基准中，没有一个将可执行的OT设备事实（设置、命令、点表）的闭卷召回与oracle-RAG对照条件相结合。本研究提出了OTKnow基准，包含486个问题，来源于保护继电器/仪表、可编程逻辑控制器（PLC）、核安全仪控系统和无人机等领域的厂商及监管文档。我们在十一个模型上进行了评估，这些模型分为三个层级（小型开放权重模型、中型模型、前沿模型），并在闭卷和oracle-RAG（将正确的支持段落直接附在每个问题上）两种条件下进行测试。表现最好的模型的闭卷准确率……

    arXiv:2612.15217v1 Announce Type: cross  Abstract: Before LLM-based agents can safely operate and configure operational technology (OT) devices, we need to measure their baseline knowledge about those devices from their training data alone. Existing benchmarks use closely related methodology or apply to a similar domain, but none of those reviewed combine closed-book recall of actionable OT device facts (settings, commands, point maps) with an oracle-RAG control condition. This study presents the OTKnow benchmark, consisting of 486 questions sourced from vendor and regulatory documentation across protective relays/meters, programmable logic controllers (PLCs), nuclear safety instrumentation and control, and drones. We ran the evaluation across eleven models, grouped into three tiers (small open-weight, mid, frontier), and under closed-book and oracle-RAG (the correct supporting passage supplied directly with each question) conditions. Closed-book accuracy for the best-performing models
    
[^45]: 伯恩哈德·黎曼，非精确概率学家

    Bernhard Riemann, the Imprecise Probabilist

    [https://arxiv.org/abs/2612.15215](https://arxiv.org/abs/2612.15215)

    本文在非精确概率理论中建立了黎曼假设的新等价表述：存在一个统计估计程序能在整个信度集上一致达到任意规定的精度保证，当且仅当黎曼假设成立。

    

    沿着Broughan工作的思路，我们在非精确概率理论中建立了黎曼假设的一个新的等价表述。我们构造了一个统计实验，其目标是在给定一个由可信总体分布构成的凸集（称为信度集）的情况下，估计在与收集观测数据所用的输入分布不同的另一输入分布下的成功概率。我们既不知道这些分布中哪一个真正描述了总体，也不知道决定成功概率的响应函数；尽管如此，单一程序仍能以任意小的期望绝对误差来估计这一概率，且对信度集中的每个分布均成立。对于任何规定的精度，一个共同的样本量对所有可容许的响应函数都足够，尽管该样本量可能在信度集内随分布而变化。这一保证能够一致地扩展到整个信度集，当且仅当黎曼假设成立。

    arXiv:2612.15215v1 Announce Type: cross  Abstract: In the spirit of Broughan's work, we establish a new equivalent formulation of the Riemann Hypothesis within the theory of imprecise probabilities. We construct a statistical experiment in which the aim is to estimate the probability of success under a different input distribution from the one used to collect the observations, given a convex set of plausible population distributions, called a credal set. We know neither which of these distributions describes the population, nor the response function governing the probability of success; nevertheless, a single procedure can estimate this probability with arbitrarily small expected absolute error, for each distribution in the credal set. For any prescribed accuracy, a common sample size suffices for all admissible response functions, although it may vary across the credal set. This guarantee can be extended uniformly across the entire credal set if and only if the Riemann Hypothesis hold
    
[^46]: GeoAuto：面向驾驶视觉-语言-动作模型的输出级几何监督

    GeoAuto: Output-Level Geometry Supervision for Driving VLAs

    [https://arxiv.org/abs/2612.15210](https://arxiv.org/abs/2612.15210)

    GeoAuto通过在输出层面让VLA模型预测度量点图、占用及场景流来监督几何学习，训练后移除所有几何头，使模型在保持纯相机输入和基础模型推理延迟的同时具备度量3D几何能力。

    

    视觉-语言-动作（VLA）模型将视觉-语言模型（VLM）的世界知识引入端到端自动驾驶，但它们是在2D图像-文本对齐上进行预训练的，几乎不编码度量3D结构。现有方法要么在输入层面向VLM提供几何信息（如激光雷达或估计的深度图），要么在特征层面向其提供几何信息（如冻结的3D基础模型的特征）。然而，这些方法共有两个缺点：VLM是被动接收几何信息而不是学习几何信息，且外部几何源始终保留在推理回路中。GeoAuto则改为在输出层面对几何进行监督：VLM从其自身的视觉token预测一个度量点图，占用专家预测类别无关的占用及其场景流。监督目标由激光雷达和3D框离线构建，训练完成后所有几何头都被移除，因此GeoAuto仍是一个纯相机的VLA，保持其基础模型的输入与推理延迟。在我们的消融实验中

    arXiv:2612.15210v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) models bring the world knowledge of vision-language models (VLMs) to end-to-end autonomous driving, but they are pre-trained on 2D image-text alignment and encode little metric 3D structure. Existing methods provide geometry to the VLM either at the input level, as LiDAR or estimated depth, or at the feature level, as the features of a frozen 3D foundation model. However, they share two drawbacks: the VLM receives geometry instead of learning it, and the external geometry source remains in the inference loop. GeoAuto instead supervises geometry at the output level: the VLM predicts a metric point map from its own visual tokens, and an occupancy expert predicts class-agnostic occupancy and its scene flow. The targets are built offline from LiDAR and 3D boxes, and all geometry heads are removed after training, so GeoAuto remains a camera-only VLA with the inputs and latency of its base model. In our ablation 
    
[^47]: Genius-Holo：基于语义世界预测的统一机器人学习

    Genius-Holo: Unified Robot Learning with Semantic World Prediction

    [https://arxiv.org/abs/2612.15208](https://arxiv.org/abs/2612.15208)

    提出Genius-Holo——一种混合Transformer模型，通过时间一致性表征自编码器构建语义丰富且可解码的视频潜在空间，将视觉-语言理解、世界预测与动作生成统一在同一框架中，弥合了任务语义与动作引起的状态变化之间的脱节。

    

    世界-动作模型通过预测物理世界的变化来增强机器人策略的动力学建模。然而，其视觉预测表示难以在物理保真度与动作相关性之间取得平衡。此外，现有的世界-动作模型通过分离的条件化通路来编码任务语义与给定动作，其理解模块与预测和控制目标相互隔离，导致任务语义与动作引起的状态变化脱节。我们提出Genius-Holo，一种混合Transformer模型，联合学习视觉-语言理解、世界预测和动作生成。首先，我们引入了时间一致性表征自编码器（T-RAE），它将预训练的视觉语义特征与时间一致性的重建相结合，构建了一个语义丰富且可解码的视频潜在空间。该空间在保持视频生成保真度的同时，提供了更有效的视觉表征。

    arXiv:2612.15208v1 Announce Type: cross  Abstract: World-action models (WAMs) enhance dynamics modeling in robotic policies by predicting physical world changes. However, their visual prediction representations struggle to balance physical fidelity with action relevance. Moreover, existing WAMs encode task semantics and given actions through separate conditioning pathways. Their understanding module remains isolated from prediction and control objectives, which decouples task semantics from action-induced state changes. We propose Genius-Holo, a Mixture-of-Transformers (MoT) model that jointly learns vision-language understanding, world prediction, and action generation. First, we introduce the Temporally Consistent Representation Autoencoder (T-RAE), which combines pretrained visual semantic features with temporally consistent reconstruction to construct a semantically rich, decodable video latent space. This space maintains video generation fidelity while providing more effective vis
    
[^48]: SAGE-Net：面向移动设备的周边环境感知性别与年龄估计网络

    SAGE-Net: Surrounding context Aware Gender and Age Estimation Network for Mobile Devices

    [https://arxiv.org/abs/2612.15203](https://arxiv.org/abs/2612.15203)

    SAGE-Net提出了一种轻量级的年龄与性别联合估计网络，通过MobileViT骨干、任务特定空间注意力、交叉注意力融合以及结合原始与模糊样本的模糊化训练策略，有效利用周边环境上下文信息，实现了适合移动设备部署的准确估计。

    

    在真实世界条件下从人脸图像中估计年龄和性别本身就十分困难，因为性能往往受到光照变化、面部朝向和背景杂乱等因素的影响。尽管Transformer在这类任务中表现出色，但其计算成本和模型体积阻碍了在边缘设备上的部署。我们提出了SAGE-Net，一种用于年龄与性别联合估计的轻量级网络。该框架采用MobileViT骨干网络并结合任务特定的空间注意力机制，为年龄和性别提取判别性特征，随后通过交叉注意力机制进行特征融合，在实现选择性信息共享的同时保留任务特定的特征可分性。我们还探讨了周边环境上下文的作用，并证明上下文线索能显著提升两项任务的性能。为解决引入额外上下文所带来的噪声，我们提出了一种基于模糊化的训练策略，联合利用原始样本和模糊样本，从而获得更鲁棒的性能。

    arXiv:2612.15203v1 Announce Type: cross  Abstract: Estimating age and gender from face images in real-world conditions is inherently difficult, as performance is often affected by variations in lighting, facial orientation, and background clutter. While transformers excel at these tasks, their computational cost and size hinder edge deployment. We propose SAGE-Net, a lightweight network for joint age and gender estimation. The framework employs a MobileViT backbone with task-specific spatial attention to extract discriminative features for age and gender, which are subsequently fused through a cross-attention mechanism to enable selective information sharing while preserving task-specific feature separability. We also explore the role of surrounding context and show that contextual cues significantly improve both tasks. To address the noise introduced by additional context, we propose a blur-based training strategy that jointly leverages raw and blurred samples, leading to more robust 
    
[^49]: LORE：学习省略冗余专家

    LORE: Learning to Omit Redundant Experts

    [https://arxiv.org/abs/2612.15200](https://arxiv.org/abs/2612.15200)

    LORE通过在剪枝前的适配训练中为专家分配基于受欢迎程度的差异化路由成本，并将预期路由成本作为辅助损失，使模型学会依赖更少的专家，从而使冗余专家在剪枝后仍能保持性能。

    

    专家剪枝可以降低混合专家模型的内存占用，但当剩余专家尚未做好接管准备时，直接移除专家可能会导致性能下降。我们不仅仅识别可省略的专家，而是旨在通过在剪枝前进行适配使专家变得可省略。为此，我们提出了LORE（Learning to Omit Redundant Experts，学习省略冗余专家），这是一个通过同时考虑专家不可替代性和受欢迎程度——这两个决定专家去留的关键因素——来训练模型依赖更少专家的框架。具体而言，在监督微调过程中，LORE为不同专家分配差异化的路由成本，并根据观察到的激活频率自适应地更新这些成本，为更受欢迎的专家分配更低的成本，同时将预期路由成本作为辅助训练损失引入。与任务损失的联合优化促使可替代的专家将其token转移到能够适应的受欢迎同伴专家上……

    arXiv:2612.15200v1 Announce Type: cross  Abstract: Expert pruning reduces the memory footprint of Mixture-of-Experts (MoE) models, but directly removing experts can degrade performance when the remaining experts are unprepared to take over. Rather than merely identifying dispensable experts, we aim to make experts dispensable through adaptation before pruning. To this end, we introduce LORE (Learning to Omit Redundant Experts), a framework that trains the model to rely on fewer experts by accounting for both expert irreplaceability and popularity, two key factors governing expert retention. Specifically, during supervised fine-tuning, LORE assigns differentiated routing costs across experts and adaptively updates them from observed activation frequencies, giving lower costs to more popular experts, while introducing the expected routing cost as an auxiliary training loss. Joint optimization with the task loss drives replaceable experts to transfer their tokens to popular peers that ada
    
[^50]: 基于大语言模型驱动的无人机入侵检测系统

    LLM-Powered Intrusion Detection Systems for Unmanned Aerial Vehicles

    [https://arxiv.org/abs/2612.15196](https://arxiv.org/abs/2612.15196)

    该论文首次将参数高效的指令微调大语言模型应用于真实无人机数据集的多类别攻击分类，通过将表格化网络流量数据转化为文本提示构建了新型LLM-IDS入侵检测框架，在降低数据需求的同时提升了对威胁的检测能力。

    

    近年来，许多基于机器学习和深度学习的无人机（UAV）网络入侵检测系统（IDS）被相继提出。然而，这些模型大多需要大规模标注数据集才能实现高性能，并且难以应对未见过的威胁。为解决这些挑战，我们的研究提出了一种新颖的方法，即采用经过指令微调的大语言模型（LLM）进行无人机入侵检测。据我们所知，这是首次在真实世界的UAV-ID数据集上应用参数高效的指令微调进行多类别攻击分类。为实现这一目标，我们将包含拒绝服务、重放攻击、恶意双胞胎和虚假数据注入等威胁的表格化网络流量数据序列化为描述性文本提示。这些提示被用于对大语言模型进行指令微调，从而构建了一种新颖的LLM-IDS框架。所得到的LLM-IDS系统展现出强大的数据效率，实现……

    arXiv:2612.15196v1 Announce Type: cross  Abstract: In recent years, many machine learning and deep learning based intrusion detection systems (IDS) for Unmanned Aerial Vehicle (UAV) networks have been proposed. However, most of these models require large labeled datasets to achieve high performance and struggle to adapt to unseen threats. To address these challenges, our research introduces a novel approach by an instruction-tuned large language model (LLM) for UAV intrusion detection. To the best of our knowledge, this represents the first application of parameter-efficient instruction-tuning for multi-class attack classification on the real-world UAV-ID dataset. To achieve this, we serialize tabular network traffic data, which includes denial-of-service, Replay, Evil Twin, and false data injection threats into descriptive text prompts. These prompts are used to instruction-tune LLM, creating a novel LLM-IDS framework. The resulting LLM-IDS system shows strong data efficiency, achievi
    
[^51]: CoSTA：面向多轮助手的会话状态感知路由

    CoSTA: Conversation State-Aware Routing for Multi-Turn Assistants

    [https://arxiv.org/abs/2612.15189](https://arxiv.org/abs/2612.15189)

    CoSTA提出了一种会话状态感知的多轮对话路由方法，利用微调的开放权重路由器基于完整对话上下文（而非仅最新消息）为助手动态选择合适的模型层级，并证明结合对话上下文可使15个模型中的13个获得更高的路由准确率。

    

    语言模型路由需要将模型能力与任务需求相匹配，而在多轮对话中，这些任务需求往往无法从用户最新的一条消息中清晰判断。我们提出了CoSTA（会话状态感知的层级分配，Conversation State-aware Tier Assignment），它在助手生成回复之前，使用一个经过微调的开放权重路由器从四个有序的模型层级中进行选择。路由器的输入包括当前用户消息、先前对话轮次与工具使用活动的摘要、之前调用过的工具名称以及对话轮次数。我们使用五个语言模型评审员的多数投票对8,047条企业助手对话轮次进行标注，并用低秩适应（LoRA）技术分别在“仅最新消息”和“完整对话上下文”两种输入设置下微调了15个开放权重模型。在单次运行比较中，15个模型中有13个在使用对话上下文时获得了高于仅使用最新消息输入的层级标签准确率。为了进行更广泛的评估，我们开发了一个由LLM基于真实企业数据生成的包含6,000个样本的合成基准……（原文在此处截断）

    arXiv:2612.15189v1 Announce Type: cross  Abstract: Language-model routing must match model capabilities to task demands that may be unclear from the latest user message in multi-turn conversations. We introduce CoSTA (Conversation State-aware Tier Assignment), which uses a fine-tuned open-weight router to select one of four ordered model tiers before the assistant generates its response. Inputs include the current user message, summaries of earlier turns and tool activity, previously used tool names, and conversation turn count. We label 8,047 enterprise-assistant turns using five language-model judge majority vote and fine-tune 15 open-weight models with Low-Rank Adaptation (LoRA) separately on the latest message alone and on conversation context. In single-run comparisons, conversation context yields higher tier-label accuracy than latest-message-only input for 13 of 15 models. For broader evaluation, we develop a 6,000-example synthetic benchmark generated by an LLM using real enter
    
[^52]: SHARP：面向精确循环处理的稀疏硬件

    SHARP: Sparse Hardware for Accurate Recurrent Processing

    [https://arxiv.org/abs/2612.15178](https://arxiv.org/abs/2612.15178)

    提出了Sharp，首个支持带树突神经元的循环脉冲神经网络的事件驱动FPGA加速器，其形式化验证原语实现与FP32位级一致的计算，在批大小1时比GPU吞吐量提升高达19倍、能耗降低45倍。

    

    脉冲神经网络（SNN）有望实现节能的推理，因为静默的神经元不会触发突触计算。然而，在图形处理器（GPU）上，SNN中的每个神经元在每一步都会被更新。大多数SNN使用点神经元，即将所有输入累加到一个膜电位中。树突神经元则将输入分配到具有各自时间常数的分支中，这种结构提高了时间任务的准确性，但会为每个神经元增加额外的状态，而且据我们所知，目前尚无FPGA加速器支持在循环SNN中使用树突神经元。我们提出了Sharp——一个面向带树突神经元的循环SNN的事件驱动FPGA加速器。在Sharp中，无论分支数量多少，一个脉冲在每个神经元上仅需一次乘累加操作。其经过形式化验证的原语使其与FP32参考实现位级完全一致。在AMD Alveo U55C上，批大小为1时，它比编译的GPU具有高达19倍的吞吐量提升和45倍的能耗降低；批大小为64时，分别为1.9倍和4.3倍。树突增加了15

    arXiv:2612.15178v1 Announce Type: cross  Abstract: Spiking neural networks (SNNs) promise energy-efficient inference, since silent neurons trigger no synaptic computation. On Graph- ics Processing Units (GPUs), however, every neuron in an SNN is updated at every step. Most SNNs use point neurons, which sum all inputs into one membrane potential. Dendritic neurons split their inputs among branches with their own time constants. They improve accuracy on temporal tasks but add state to every neu- ron, and, to our knowledge, no FPGA accelerator supports them in recurrent SNNs. We present Sharp, an event-driven FPGA ac- celerator for recurrent SNNs with dendritic neurons. In Sharp, a spike costs one multiply-accumulate per neuron for any number of branches. Its formally verified primitives make it bit-exact with an FP32 reference. On an AMD Alveo U55C, it has up to 19x higher throughput and 45x less energy than a compiled GPU at batch 1, and up to 1.9x and 4.3x at batch 64. Dendrites add 15
    
[^53]: FAIRER：基于表示的分类器与原始信号先验的多传感器时间序列对比学习假负例挖掘方法

    FAIRER: False-Negative Mining with Representation-based Classifiers and Raw-signal Priors for Multi-sensor Time Series Contrastive Learning

    [https://arxiv.org/abs/2612.15171](https://arxiv.org/abs/2612.15171)

    该论文提出FAIRER方法，通过结合基于表示的二元分类器与轻量级原始信号先验，为多传感器时间序列对比学习可靠地挖掘假负例。

    

    由于标注成本高昂，对比学习被广泛应用于从无标签的多传感器时间序列数据中学习表示。然而，时间维度、传感器内以及传感器间的对比方法往往忽视了假负例问题，即被分配的“负例”实际上与“锚点”共享相似的语义模式。现有方法要么依赖于不断变化的表示相似性，要么依赖于特定属性的原始信号先验，这限制了可靠的假负例选择。因此，我们提出了一种利用基于表示的分类器和原始信号先验的假负例挖掘方法（FAIRER）。FAIRER为每个对比目标使用基于表示的二元分类器来识别潜在的假负例，从而避免了固定的相似性阈值。此外，该方法还引入了一种计算轻量的原始信号先验，以提供独立于表示的证据。通过要求分类器与信号先验之间的一致性，该方法能够更可靠地识别假负例。

    arXiv:2612.15171v1 Announce Type: cross  Abstract: Due to high annotation costs, contrastive learning is widely used to learn representations from unlabelled multi-sensor time series data. However, temporal, intra-sensor, and inter-sensor contrastive methods often overlook the false-negative problem where the assigned "negatives" actually share similar semantic patterns with "anchors". Existing methods either rely on evolving representation similarities or on property-specific raw-signal priors, limiting reliable false-negative selection. Therefore, we propose a false-negative mining method using representation-based classifiers and raw-signal priors (FAIRER). FAIRER uses representation-based binary classifiers for each contrastive objective to identify potential false negatives, avoiding fixed similarity thresholds. A computationally lightweight raw-signal prior is also introduced to provide representation-independent evidence. By requiring agreement between the classifier and signal-
    
[^54]: 当门控阻断上下文时：多模态模型中的微弱视觉输入

    When Gates Block Context: Faint Visual Inputs in Multimodal Models

    [https://arxiv.org/abs/2612.15170](https://arxiv.org/abs/2612.15170)

    该研究揭示了多模态门控语言模型中微弱视觉输入会引发高达23个数量级的梯度爆炸，其关键决定因素是当前token门控值——SiLU或线性门控会关闭并阻断历史上下文从而放大梯度，而sigmoid门控保持半开即可立即恢复，恢复前向门控值可消除绝大部分梯度放大。

    

    添加视觉监督会重塑门控语言模型的梯度，我们探究这种重塑发生在哪里。将一个视觉输入缩小到趋近于零，会使其答案损失梯度提升高达23个数量级，然而十三个已发布的多模态模型检查点对此响应截然不同。一些模型在第一个块中就恢复了残差尺度，而另一些则停留在归一化下限附近，直到后续的上下文混合块才恢复。当前token门控值决定了这种分化：SiLU或线性门控在输入缩小时会关闭，阻断历史上下文并放大梯度，而sigmoid门控则保持半开状态并立即恢复，这一模式在我们测试的所有四种读取算子中均成立。恢复前向门控值可以消除高达20个数量级的梯度放大，而仅切断其导数最多只能消除5个数量级。由于视觉特征在依赖图像的位置进入共享解码器，同样的崩溃现象也会……

    arXiv:2612.15170v1 Announce Type: new  Abstract: Adding visual supervision reshapes the gradients of a gated language model, and we ask where. Shrinking one visual input toward zero raises its answer-loss gradient by up to twenty-three orders of magnitude, yet thirteen released multimodal checkpoints respond very differently. Some recover residual scale in the first block, while others stay near the normalization floor until a later context-mixing block. The value of the current-token gate organizes this split. A SiLU or linear gate closes as the input shrinks, blocks the historical context and amplifies the gradient, whereas a sigmoid gate stays half open and recovers at once, a pattern that holds across all four readout operators we test. Restoring the forward gate value removes up to twenty orders of magnitude of the amplification, against at most five for cutting its derivative. Because a visual feature enters the shared decoder at an image-dependent position, the same collapse als
    
[^55]: 静态基准测试是不够的：对处理受保护健康信息的医疗智能体进行动态对抗性评估的必要性

    Static Benchmarks Are Not Enough: The Need for Dynamic, Adversarial Evaluation of PHI-Handling Medical Agents

    [https://arxiv.org/abs/2612.15167](https://arxiv.org/abs/2612.15167)

    论文主张静态基准测试不足以评估处理受保护健康信息（PHI）的医疗智能体的安全态势，这类智能体需要在实际部署环境中使用自适应攻击者进行动态对抗性评估。

    

    医疗生成式人工智能的安全评估仍然依赖于采用固定目标、固定环境和聚合评分的静态基准测试。这些测试支持回归测试和模型比较，但对于已部署的、使用工具的医疗智能体所提供的证据十分薄弱——这类智能体需要处理受保护健康信息（PHI）、摄取受攻击者影响的内容，并执行依赖角色和上下文的访问策略。这些系统容易受到通过检索、身份模糊、工作流滥用、授权绕过、间接提示注入以及多轮诱导等方式发起的攻击。日益自适应的攻击者会针对特定部署发起攻击，并根据系统的响应不断演化。我们的核心观点是：静态基准测试对于处理受保护健康信息的医疗智能体的安全态势而言，是必要但在结构上不充分的证据，这些智能体需要动态评估——即在实际部署环境中使用自适应攻击者对其进行测试，并不断刷新评估内容。

    arXiv:2612.15167v1 Announce Type: cross  Abstract: Security evaluation for medical generative AI still relies on static benchmarks utilizing fixed targets, fixed environments, and aggregate scores. These tests support regression and comparison, but provide weak evidence about deployed, tool-using medical agents that process protected health information (PHI), ingest attacker-influenced content, and apply role- and context-dependent access policies. These systems are exposed to attacks through retrieval, identity ambiguity, workflow misuse, authorization bypass, indirect prompt injection, and multi-turn elicitation. Increasingly adaptive attackers target specific deployments and evolve based on the systems responses. Our position is that static benchmarks are necessary but structurally insufficient evidence of security posture for PHI-handling medical agents, and that these agents require dynamic evaluation, which tests them with adaptive attackers on the actual deployment and is refres
    
[^56]: 用于发育中大脑纵向配准的时空变化生物力学先验

    Spatially and Temporally Varying Biomechanical Priors for Longitudinal Registration of the Developing Brain

    [https://arxiv.org/abs/2612.15162](https://arxiv.org/abs/2612.15162)

    该论文提出了一种由时空自适应生物力学生长先验正则化的循环配准网络，逐周建模发育中大脑的快速复杂形变，从而为神经发育障碍提供更敏感的纵向生长生物标志物。

    

    皮质形状的改变是许多神经发育障碍的标志性特征，然而由于每个大脑的折叠方式各不相同，这些改变仍然难以检测。这意味着“规范性”发育应当相对于每个个体的初始几何结构来定义，而且纵向变化比与人群平均值的横断面比较能提供更敏感的生物标志物。然而，要测量这种生长，就需要克服标准图像配准框架的局限性，因为这些框架无法处理早期大脑扩张过程中快速而复杂的形变。在此，我们提出了一种循环配准网络，逐周建模大脑的发育过程，并采用一种时空自适应的生物力学生长先验进行正则化，其中每个受试者测得的区域生长被分配到逐周的步骤中。皮质表面在训练阶段进一步约束切向生长，但在推理阶段并不需要。该方法在186个纵向（数据）上进行了评估……（原文摘要在此处截断）

    arXiv:2612.15162v1 Announce Type: new  Abstract: Alterations in cortical shape are a hallmark of many neurodevelopmental disorders, yet they remain difficult to detect because every brain folds differently. This means that ''normative'' development should be defined relative to each individual's starting geometry, and that longitudinal change provides more sensitive biomarkers than cross-sectional comparison to a population average. Measuring this growth, however, requires overcoming the limitations of standard image registration frameworks, which fail to handle the rapid, complex deformations of early brain expansion. Here, we propose a recurrent registration network that models development week by week, regularised by a spatiotemporally adaptive biomechanical growth prior, in which each subject's measured regional growth is distributed across weekly steps. Cortical surfaces further constrain tangential growth during training but are not required at inference. Evaluated on 186 longitu
    
[^57]: 协同进化中的公平性：所有权、顺序与份额

    Fairness in Cooperative Coevolution: Ownership, Order, and Share

    [https://arxiv.org/abs/2612.15159](https://arxiv.org/abs/2612.15159)

    本文将协同进化中的公平性形式化为由所有权、顺序与份额三个维度构成的机会保护原则，证明了基于贡献的贪心调度需要指数级评估次数，而“受害者优先”排序可保护无环交叉所有权。

    

    许多复杂的优化问题可以分解为相互耦合的子问题，协同进化通过分解与资源分配来利用这种结构。基于贡献的协同进化偏向于近期收益较高的子问题，然而近期收益可能低估了延迟的价值，而这种延迟价值可能在变得可观察之前就已消失。我们将协同进化中的公平性作为一种机会保护原则，其包含三个维度：所有权、顺序与份额。在一个构造的伪布尔函数族上，采用具有中性接受的分块单比特局部搜索，我们证明了关键共享变量的自所有权会产生一种与调度器无关的锁定风险；在所述防御与完成条件下，拓扑式的“受害者优先”排序能够保护无环的交叉所有权；并且，对于所分析的标准最后批次估计器以及更广泛的分数支配类，基于贡献的贪心调度需要 $2^{\Omega(n^{2/5})}$ 次评估，而……

    arXiv:2612.15159v1 Announce Type: new  Abstract: Many complex optimization problems decompose into coupled subproblems, and cooperative coevolution (CC) exploits this structure through decomposition and resource allocation. Contribution-based CC favors subproblems with high recent gains, although recent gain may underestimate delayed value that can disappear before it becomes observable. We use fairness in CC as an opportunity-protection principle with three dimensions: ownership, order, and share. On a constructed pseudo-Boolean family under blockwise single-bit local search with neutral acceptance, we show that self-ownership of a critical shared variable creates a scheduler-independent lock-in risk; topological victim-first sequencing protects acyclic cross-ownership under the stated defense and completion conditions; and, for the standard last-batch estimator and the broader score-dominance class analyzed, contribution-greedy scheduling requires $2^{\Omega(n^{2/5})}$ evaluations, w
    
[^58]: Atlas-Patent：面向专利实务的高保真搜索智能体的开发

    Atlas-Patent: Developing a High-Fidelity Search Agent for Patent Practice

    [https://arxiv.org/abs/2612.15137](https://arxiv.org/abs/2612.15137)

    本文介绍并部署了 Atlas-Patent——一个面向专利实务的高保真智能体搜索系统，其“保真度”体现为忠实遵循用户约束、基于原始文献判断并提供可验证证据，并通过 12 周的专利律师调研、基线评估和封闭测试完成了真实世界验证。

    

    我们介绍了 Atlas-Patent，一个由我们开发并部署的高保真智能体搜索系统，旨在支持专利实务中复杂的、基于约束条件的检索任务。此处的“保真度”超越了传统的检索精度：它指忠实遵循用户指定的约束条件、基于原始源文本作出判断，并提供可验证的支撑证据。在本报告中，我们追溯了该系统的开发历程：从为期 12 周的专利律师调研，到面向领域的专项技术定制、受控评估，以及通过封闭测试进行的真实世界验证。我们展示了专家识别出的需求如何指导系统设计，以及如何对照既有基线评估系统的技术性能。最后，我们通过真实世界的实际使用情况和专利从业者的反馈，检验了该智能体的实用价值。

    arXiv:2612.15137v1 Announce Type: new  Abstract: We introduce Atlas-Patent, a high-fidelity agentic search system that we developed and deployed to support complex, constraint-driven searches in patent practice. Here, fidelity goes beyond conventional retrieval precision: it refers to faithful adherence to user-specified constraints, judgments grounded in the original source text, and verifiable supporting evidence. In this report, we trace the development journey from a 12-week patent attorney study to domain-specific technical tailoring, controlled evaluation, and real-world validation through a closed beta. We demonstrate how expert-identified requirements informed system design and how technical performance was evaluated against established baselines. Finally, we examine the agent's practical utility through real-world use and feedback from patent practitioners.
    
[^59]: MIRA：基于自适应视觉令牌的多模态交错推理

    MIRA: Multimodal Interleaved Reasoning with Adaptive Visual Tokens

    [https://arxiv.org/abs/2612.15131](https://arxiv.org/abs/2612.15131)

    MIRA提出了一种新颖的多模态推理框架，通过从视觉基础模型蒸馏的连续视觉潜空间令牌来增强文本词汇表，使生成序列能够在文本与视觉令牌之间自适应交错，从而突破视觉-语言模型在细粒度视觉感知任务上的性能瓶颈。

    

    视觉-语言模型（VLMs）已经展现出卓越的语义理解能力。然而，它们对离散语言令牌的依赖从根本上限制了其在需要细粒度感知理解的以视觉为中心的任务上的性能，例如空间定位、深度估计和精细的视觉识别。潜空间推理的最新进展试图通过在连续空间中操作来缓解这一问题。然而，当前的潜空间方法要么缺乏有意义的视觉表示，要么采用固定的推理模板，无论输入任务如何都生成预定数量的视觉令牌。为了克服这些限制，我们提出了MIRA（基于自适应视觉令牌的多模态交错推理），这是一种新颖的框架，它通过从视觉基础模型中蒸馏得到的连续视觉潜空间令牌来增强传统的文本词汇表。我们生成的序列在文本令牌与视觉令牌之间无缝交替……

    arXiv:2612.15131v1 Announce Type: cross  Abstract: Vision-Language Models (VLMs) have demonstrated remarkable semantic understanding. Yet, their reliance on discrete linguistic tokens fundamentally bottlenecks performance on vision-centric tasks that demand fine-grained perceptual understanding, such as spatial localization, depth estimation, and detailed visual recognition. Recent advances in latent reasoning attempt to mitigate this by operating in continuous spaces. However, current latent methods either lack meaningful visual representations or adopt fixed reasoning templates that generate a predetermined set of visual tokens regardless of the input task. To overcome these limitations, we propose MIRA (Multimodal Interleaved Reasoning with Adaptive Visual Tokens), a novel framework that augments the conventional text vocabulary with continuous visual latent tokens distilled from vision foundation models. Our generated sequences seamlessly alternate between text and visual tokens, f
    
[^60]: 基于异构图强化学习的多水平等价并行试卷生成

    Multi-level Equivalent Parallel Exam Papers Generation via Heterogeneous Graph-based Reinforcement Learning

    [https://arxiv.org/abs/2612.15129](https://arxiv.org/abs/2612.15129)

    本文提出GRL-EPG框架，利用异构图神经网络与强化学习统一建模学生、题目和知识点之间的跨层交互，从而自动生成内容不同但多水平等价的并行试卷。

    

    并行试卷生成旨在自动生成多套内容各异但评估质量等价的试卷，该任务在智慧教育中日益重要。现有方法主要依赖元启发式优化或深度知识追踪，但它们将学生、题目和知识点视为孤立的组件，忽略了丰富的层间与层内交互，因此难以保证所生成试卷的多水平等价性。为解决这一问题，我们提出GRL-EPG，一种基于异构图的强化学习框架，将学生-题目-知识点建模与多目标试卷生成统一起来。具体而言，我们利用学生-题目交互、题目-知识点映射以及知识点文本构建异构图，通过多层图注意力网络聚合跨层信息，并由强化学习智能体联合优化多个目标以完成试卷生成。

    arXiv:2612.15129v1 Announce Type: new  Abstract: Parallel paper generation (PPG) aims to automatically produce multiple exam papers that are distinct in content yet equivalent in assessment quality, a task increasingly important in smart education. Existing methods largely rely on metaheuristic optimization or deep knowledge tracing, but they treat students, questions, and knowledge as isolated components and overlook rich inter- and intra-layer interactions. As a result, they struggle to guarantee multi-level equivalence across generated papers. To address this, we propose GRL-EPG, a heterogeneous graph-based reinforcement learning framework that unifies student-question-knowledge modeling and multi-objective exam paper generation (EPG). Specifically, we construct a heterogeneous graph using student-question interactions, question-knowledge mappings, and knowledge texts. A multi-layer graph attention network aggregates cross-layer information, and a reinforcement learning agent jointl
    
[^61]: 授权并非强制执行：面向多用户大语言模型智能体信息泄露的来源引导式值控制

    Authorization Is Not Enforcement: Provenance-Guided Value Control for Information Leakage in Multi-User LLM Agents

    [https://arxiv.org/abs/2612.15113](https://arxiv.org/abs/2612.15113)

    该论文揭示了多用户LLM智能体的“拒绝-泄露悖论”——即使正确识别授权策略并拒绝未授权请求，仍会泄露受保护的历史信息——并通过反事实干预证明这种泄露具有因果性，主张关键在于通过来源引导的值控制来强制执行访问限制，而不仅仅是识别授权状态。

    

    多用户大语言模型（LLM）智能体表现出一种“拒绝-泄露悖论”：它们可能会明确拒绝未授权请求，却仍然泄露受保护的信息，尤其是在长期多轮交互中。我们发现，智能体能够正确识别授权策略，但即使在生成过程中显式提供了正确的决策，泄露仍然持续存在。我们通过反事实历史干预进一步研究这一差距：在保持当前主体、策略和查询不变的情况下，仅改变先前授权交互中的受保护信息。我们的结果表明，尽管决策正确，受保护的历史信息仍能对面向未授权主体的响应产生因果影响。我们认为，关键挑战不仅在于识别授权状态，更在于确保当前的访问限制能够可靠地约束受保护历史信息的影响。

    arXiv:2612.15113v1 Announce Type: new  Abstract: Multi-user large language model (LLM) agents exhibit a Refusal-Leak Paradox: they may explicitly refuse unauthorized requests while still leaking protected information, particularly in long-horizon multi-turn interactions. We find that agents can correctly recognize authorization policies, while leakage persists even when the correct decisions are explicitly provided during generation. We further investigate this gap through counterfactual historical interventions, holding the current principal, policy, and query fixed while varying only protected information from earlier authorized interactions. Our results demonstrate that protected historical information can causally influence responses to unauthorized principals despite correct decisions. We argue that the key challenge lies not merely in recognizing authorization states, but in ensuring that current access restrictions reliably constrain the influence of protected historical informa
    
[^62]: 所输即所泄：GUI智能体联邦训练中的隐私问题

    What You Type Is What Leaks: Privacy in Federated Training of GUI Agents

    [https://arxiv.org/abs/2612.15112](https://arxiv.org/abs/2612.15112)

    研究发现联邦学习训练的GUI智能体会记住用户键入的敏感信息而非屏幕内容，且服务器可从客户端梯度更新中提取这些输入秘密，揭示了GUI智能体联邦训练中严重的隐私泄露风险。

    

    联邦学习被提出用于训练GUI智能体，因为用户的屏幕和按键数据都保留在其设备上；我们探究的是共享模型和服务器仍然能够读取哪些信息。通过在三个平台的联邦划分（包含9至99个客户端）、两种视觉-语言骨干网络以及83名真实用户的日志上进行实验，我们发现GUI智能体记住的是用户输入的内容，而非用户看到的内容。在全部54个案例中，用户输入的密码在其所有者的模型中于101个候选词中排名第一，而从任务中复制、显示在屏幕上或留在操作历史中的相同密码，则与从未被训练过的密码无法区分。梯度训练的一个特性解释了这一现象：随着模型逐渐学会预测某个词元，该词元所受到的更新推力会消失，因此只有智能体无法从其输入中预测出的输出才会被记住。联邦平均会稀释这种记忆，从而保护全局模型的用户，但对服务器而言却并非如此——服务器可以看到每个客户端的更新，并能从单行梯度或……

    arXiv:2612.15112v1 Announce Type: cross  Abstract: Federated learning is proposed for training GUI agents because users' screens and keystrokes stay on their devices; we ask what the shared model and the server can still read. Across a three-platform federated split with 9 to 99 clients, two vision-language backbones and the logs of 83 real users, we find that GUI agents memorise what users type, not what they see. A typed secret ranks first among 101 candidates in its owner's model in 54 of 54 cases, while the same secret copied from the task, shown on the screen or left in the action history is indistinguishable from one never trained on. One property of gradient training explains this: the push a token receives vanishes as the model comes to predict it, so only output the agent cannot predict from its input is memorised. Federated averaging dilutes this memory for users of the global model, but not for the server, which sees each client's update and, from single-row gradients or a r
    
[^63]: JevPTS：面向System-1决策模型的预填充时间扩展方法

    JevPTS: Prefill Time Scaling for System-1 Decision Models

    [https://arxiv.org/abs/2612.15110](https://arxiv.org/abs/2612.15110)

    提出JevPTS——一种无需训练的预填充时间扩展方法，通过让模型重读决策相关输入字段来提升System-1决策模型性能，同时完整保留单次传递和固定深度的推理范式。

    

    Jev代表了一类新兴的System-1决策模型，它们在单次前向传播中对固定选项集产生概率分布，而测试时扩展是提升决策质量的一条有前景的途径。然而，现有的测试时扩展方法通常依赖于层循环、显式推理token生成或重复调用，从而破坏了单次传递和固定深度的推理范式。在本文中，我们将预填充时间扩展（PTS）确定为扩展System-1决策模型的一个有效但尚未被充分探索的维度，它在预填充阶段增加计算量，同时保持单次执行和固定深度推理。基于这一见解，我们提出了JevPTS，这是一种无需训练的方法，使模型能够在不生成额外token的情况下重读与决策相关的输入字段，然后进行一次最终读出，在32个评估分数中有29个超过了原始输入布局。

    arXiv:2612.15110v1 Announce Type: new  Abstract: Jev represents an emerging class of System-1 decision models that produce probability distributions over a fixed set of options in a single forward pass, with test-time scaling a promising avenue for improving decision quality. However, existing test-time scaling methods typically rely on layer looping, explicit reasoning token generation, or repeated calls, thereby compromising the single-pass and fixed-depth inference paradigm. In this paper, we identify prefill-time scaling (PTS) as an effective yet underexplored axis for scaling System-1 decision models, which increases computation during prefill while preserving both single-pass execution and fixed-depth inference. Building on this insight, we propose JevPTS, a training-free method that enables models to reread decision-relevant input fields without generating additional tokens, followed by a single final readout, improving 29 out of 32 evaluation scores over the native input layout
    
[^64]: W3-PPG：来自多个可穿戴设备的PPG与惯性信号同步多模态数据集

    W3-PPG: A synchronized multimodal dataset of PPG and inertial signals from multiple wearable devices

    [https://arxiv.org/abs/2612.15102](https://arxiv.org/abs/2612.15102)

    该论文发布了W3-PPG数据集，包含48名受试者由三台不同级别可穿戴设备同步采集的PPG与惯性信号及详细人体测量信息，为生理信号处理和活动识别研究提供多模态数据支持。

    

    我们提出了W3-PPG，一个从48名健康受试者收集的多模态可穿戴传感器数据集，旨在支持生理信号处理、活动识别和可穿戴传感方法的开发与评估。该数据集包含来自三台可穿戴设备（原型设备、消费级设备、研究级设备）的同步记录，这些设备均配备光电容积脉搏波（PPG）和惯性传感器，其中两台佩戴于前臂，一台佩戴于耳垂。除传感器记录外，还收集了全面的人口统计学和生物特征信息，包括年龄、性别、皮肤光型、身高、体重、臂长、前臂围及其他人体测量特征。所有不同设备的记录均在时间上同步，使得能够对身体不同部位的生理信号与惯性信号进行联合分析。受试者执行了一系列代表日常生活常见活动的标准化任务。

    arXiv:2612.15102v1 Announce Type: new  Abstract: We present W3-PPG, a multimodal wearable-sensor dataset collected from 48 healthy subjects to support the development and evaluation of methods for physiological signal processing, activity recognition, and wearable sensing. The dataset comprises synchronized recordings from three wearable (prototype, consumer, research-grade) devices equipped with photoplethysmography (PPG) and inertial sensors, with two devices placed on the forearm and one on the earlobe. In addition to the sensor recordings, comprehensive demographic and biometric information was collected, including age, sex, skin phototype, height, weight, arm length, forearm circumference, and other anthropometric characteristics. All recordings from the different devices were temporally synchronized, enabling the joint analysis of physiological and inertial signals across body locations. Participants performed a series of standardized activities representative of common daily-lif
    
[^65]: 马尔可夫决策过程中风险的公理化刻画

    An Axiomatic Characterization of Risk in Markov Decision Processes

    [https://arxiv.org/abs/2612.15085](https://arxiv.org/abs/2612.15085)

    该论文通过评估21个公理在马尔可夫决策过程中的适用性，首次对MDP中的风险度量进行了系统的公理化刻画，并证明金融领域的5个流行公理并不适用于序贯决策场景。

    

    在马尔可夫决策过程（MDP）中，标准目标是确定一个最小化期望成本或最大化期望奖励的策略。基于期望优化的策略并不具备风险规避特性，因此需要引入风险度量。然而，由于现有的众多风险度量源于金融风险管理、行为经济学或决策理论等不同领域，尚不清楚哪些风险度量适用于MDP。因此，有必要对MDP的风险度量进行系统性、精确且简洁的逻辑刻画。风险度量的选择通常通过引用其原始领域的公理——即风险度量应满足的数学性质——来证明其合理性。为此，我们评估了21个公理在MDP中的适用性，证明了来自金融领域的5个流行公理无法有效迁移到序贯决策中，并将每个公理归类为令人信服的、可选的或不适合的。此外，我们确定了……

    arXiv:2612.15085v1 Announce Type: cross  Abstract: In Markov decision processes (MDPs), the standard goal is to determine a policy that minimizes the expected cost or maximizes the expected reward. Policies based on optimizing expectation are not risk-averse, calling for the use of risk measures. However, it is unclear which of the many available risk measures are suitable for MDPs, as they originate in financial risk management, behavioural economics, or decision theory. Hence, there is a need for a systematic, precise, and concise logical characterization of risk measures for MDPs. The choice of risk measure is usually justified by referring to axioms -- mathematical properties a risk measure should satisfy -- from its original field. Thus, we evaluate 21 axioms regarding their applicability to MDPs, show that 5 popular axioms from finance do not meaningfully transfer to sequential decision making, and classify each axiom as convincing, optional, or unsuitable. Further, we determine 
    
[^66]: SafeGuide：从拒绝到积极引导——一个用于大语言模型安全对齐的大规模双语数据集

    SafeGuide: From Refusal to Positive Guidance, A Large-Scale Bilingual Dataset for LLM Safety Alignment

    [https://arxiv.org/abs/2612.15066](https://arxiv.org/abs/2612.15066)

    该论文提出了SafeGuide——一个大规模高质量的中英双语安全对齐训练数据集，使大语言模型在面对不安全查询时从单纯拒绝回避转变为提供积极有用的建设性引导，从而缓解“对齐税”问题。

    

    大语言模型（LLM）的快速发展凸显了确保其安全性的重要性。然而，LLM安全对齐的进展受到两个限制的阻碍：（1）当前研究主要集中在设计安全基准和安全分类器上，很少强调开发训练数据集；（2）现有的公开安全对齐数据集存在诸多局限，包括安全类别覆盖范围有限、依赖拒绝或回避的低质量回复，以及单一语言（主要为英语）的偏向。这些局限阻碍了安全性的提升，并导致了臭名昭著的“对齐税”。为解决这些问题，我们推出了SafeGuide，一个大规模、高质量的双语（中英文）数据集，旨在通过监督微调实现LLM安全对齐。SafeGuide旨在使模型在面对不安全查询时能够提供更有帮助、更具建设性的积极引导。

    arXiv:2612.15066v1 Announce Type: new  Abstract: The rapid advancement of Large Language Models (LLMs) has highlighted the importance of ensuring their safety. However, progress in LLM safety alignment is hindered by two limitations: (1) current research mainly focuses on designing safety benchmarks and safety classifiers, with little emphasis on developing training datasets; and (2) existing public safety alignment datasets suffer from limitations, including limited coverage of safety categories, low-quality responses that rely on refusals or evasions, and a monolingual (primarily English) focus. These limitations hinder safety improvements and contribute to an infamous "alignment tax". To address these issues, we introduce SafeGuide, a large-scale, high-quality, and bilingual (Chinese-English) dataset designed for LLM safety alignment through Supervised Fine-Tuning. SafeGuide aims to enable models to provide more helpful and constructive positive guidance in response to unsafe querie
    
[^67]: 波恩EEG数据集从来不是为癫痫诊断而设计的

    The Bonn EEG dataset was never designed for epilepsy diagnosis

    [https://arxiv.org/abs/2612.15061](https://arxiv.org/abs/2612.15061)

    波恩EEG数据集并非为癫痫诊断而设计，在其上达到近乎完美准确率的AI模型无法泛化到独立临床队列中新患者的常规头皮脑电图，表明该数据集上的准确率不能预测真实诊断性能。

    

    人工智能（AI）系统常被报道能够以接近完美的准确率从脑电图（EEG）中诊断癫痫，这些结果大多基于波恩大学的一个公开数据集。在该数据集中，健康志愿者的数据通过头皮采集，而癫痫患者的数据通过颅内采集，每组仅五人。我们探究了在此数据集上的准确率能否预测对新患者的诊断性能。研究训练了十个开源模型（包括四个基于特征的分类器和六个深度神经网络，其中有癫痫发作模式网络和transformer），用于区分波恩EEG中的健康数据（A组与B组）和发作间期数据（C组与D组），采用常规的10折交叉验证进行评估，并在来自独立临床队列的十名受试者（五名癫痫患者、五名健康对照）的常规头皮EEG上进行测试。这些模型还在另外20名受试者上训练，并在这些受试者的新数据段上进行测试（即受试者数据泄露，与波恩数据集的做法相同），同时在留出的十名受试者数据上进行测试。

    arXiv:2612.15061v1 Announce Type: new  Abstract: Artificial intelligence (AI) systems are often reported to diagnose epilepsy from EEG with near-perfect accuracy, mostly on one public dataset from Bonn University. In this dataset, healthy volunteers were recorded from the scalp and people with epilepsy intracranially, five per group. We asked whether accuracy on this dataset predicts diagnostic performance in new patients. Ten open-source models (four feature-based classifiers and six deep neural networks, including a seizure-pattern network and a transformer) were trained to separate healthy (sets A and B) from interictal (sets C and D) Bonn EEG, evaluated by customary 10-fold cross-validation, and tested on routine scalp EEG from ten participants (five with epilepsy, five controls) of an independent clinical cohort. The models were also trained on 20 other participants and tested on new segments from these participants (subject leakage, as on Bonn) and on the ten held-out participant
    
[^68]: 激活查表何时能加速可验证推理？

    When Do Activation Lookups Accelerate Verifiable Inference?

    [https://arxiv.org/abs/2612.15055](https://arxiv.org/abs/2612.15055)

    该论文通过将投影重缩放与查表地址生成融合、并将精确激活查表与有限样本文档级风险校准配对，从理论和实验上完整刻画了激活查表在可验证Transformer推理中何时能真正加速（如GELU查表最高达1.85倍热加速），何时会因地址认证、回退重试和张量填充等开销而得不偿失。

    

    当需要构造查表地址或重试超出范围的请求时，激活查表反而可能拖慢可验证Transformer的运行，其开销超过了所节省的算术运算量。我们将投影重缩放与地址生成进行融合，将精确查表与有限样本的文档级风险校准相结合，并在完整证明中分离出三种开销：地址认证、文档级回退和张量填充。在包含32,768个GPT-Neo激活的域内向量上，一种能够推导并认证自身地址的精确GELU查表方法带来了1.85倍的BitZ热加速。在128个token的Stories15M上，融合方法保持了与未融合时一致的15位SiLU logits，并在24篇文章上相比原生Atlas取得了1.12倍的首请求加速和1.13倍的热加速。在16个token的GPT-Neo上，在完全相同的图布局上执行精确GELU查表，在四篇文章上分别取得了与BitZ配对的1.231倍和与Akita配对的1.048倍热加速。在DistilGPT2上，1,664个被校准覆盖的通道共同触发了全部24个（摘要至此截断）

    arXiv:2612.15055v1 Announce Type: cross  Abstract: An activation lookup can slow down a verifiable transformer when constructing its address or retrying an out-of-range request, outweighing the saved arithmetic. We fuse projection rescaling with address generation, pair exact lookups with finite-sample document-level risk calibration, and isolate three costs in full proofs: address certification, document-level fallback and tensor padding. On in-domain vectors of 32,768 GPT-Neo activations, an exact GELU lookup that derives and certifies its address gives a 1.85x warm BitZ speedup. On Stories15M at 128 tokens, fusion preserves the unfused 15-bit SiLU logits and gives 1.12x first-request and 1.13x warm speedups over native Atlas on 24 articles. On GPT-Neo at 16 tokens, exact GELU lookups on an identical graph layout yield paired warm speedups of 1.231x with BitZ and 1.048x with Akita on four articles. On DistilGPT2, 1,664 calibration-covered channels together trigger retries on all 24 h
    
[^69]: GENIE：让编程智能体走出神灯，赋能硬件设计

    GENIE: Letting Coding Agents Out of the Bottle for Hardware Design

    [https://arxiv.org/abs/2612.15051](https://arxiv.org/abs/2612.15051)

    GENIE通过将预定义硬件接口“外壳”与LLM编码智能体相结合，让用户只需用自然语言描述应用意图，即可自动生成同时满足吞吐量、时序收敛、资源适配和主机兼容性约束的可部署FPGA加速器。

    

    FPGA被广泛应用于数据中心、纵向扩展（scale-up）机器、智能网卡（Smart-NIC）与加速器，以及硬件设计的原型验证。然而，尽管应用广泛，对FPGA进行编程需要深厚的硬件专业知识，仍然是一项艰巨的任务。虽然基于LLM的编码智能体正日益实现系统软件开发的自动化，但硬件呈现出远比软件庞大的设计空间，并且受到严格的多目标约束支配，需要同时满足吞吐量、时序收敛、资源适配和主机兼容性。我们假设外壳（shell）与智能体（agent）是互补的：外壳将设计空间限定在一小组预定义接口上，而智能体则基于这些接口构建应用逻辑。为验证这一想法，我们提出了GENIE，这是一个智能体系统，它将抽象层次从标准化硬件接口提升到用自然语言表达的应用意图，将行为描述转化为可部署的加速器。基于开放……（原文摘要在此处被截断）

    arXiv:2612.15051v1 Announce Type: cross  Abstract: FPGAs are used in datacenters, scale-up machines, as Smart-NICs and accelerators, and to prototype hardware designs. Yet, in spite of their widespread use, programming them requires deep hardware expertise and remains a difficult task. While LLM-based coding agents are increasingly automating the development of system software, hardware presents a far larger design space governed by strict multi-objective constraints requiring throughput, timing closure, resource fit, and host compatibility simultaneously. We hypothesize that shells and agents are complementary: the shell confines the design space to a small set of predefined interfaces, and the agent builds the application logic against them. To test this idea, we present GENIE, an agentic system that raises the level of abstraction from standardized hardware interfaces to plain-English application intent, turning behavioral descriptions into deployable accelerators. Built on the open
    
[^70]: 金罐：面向深度强化学习的高效高性能进化策略混合方法

    Pot of Gold: Efficient and Performant Evolutionary Policy Mixtures for Deep Reinforcement Learning

    [https://arxiv.org/abs/2612.15047](https://arxiv.org/abs/2612.15047)

    PoG是一种多策略深度强化学习算法，通过进化元控制器选择策略及基于收益二阶标准差的奖励重缩放方法，在Atari-200M上取得11.7的IQM分数，超越MEME和Dreamer-v3，且仅需单GPU训练11小时并开源代码。

    

    多策略深度强化学习在历史悠久的Atari-57基准测试上取得了最高分数，但由于其需要分布式训练基础设施且代码闭源，这些方法很少被采用。我们提出了Pot of Gold（PoG），一种多策略算法，在Atari-200M基准测试上达到了11.7的人类归一化四分位间距均值（IQM），相比之下MEME为9.5，Dreamer-v3为8.9，同时仅需在单个GPU上训练11小时，并提供了开源代码。PoG结合了两项技术贡献：（i）一个进化元控制器，用于在数据收集过程中选择使用哪种策略（或策略组合）；（ii）一种基于收益二阶标准差的新型奖励重缩放方法，用于平衡不同尺度的策略之间的学习。我们进一步对多策略强化学习进行了分析，发现选择最适合的策略……

    arXiv:2612.15047v1 Announce Type: cross  Abstract: Multi-policy deep reinforcement learning has achieved the highest scores on the long-standing Atari-57 benchmark, yet these methods remain rarely adopted due to their distributed training infrastructure requirement and closed source code. We introduce Pot of Gold (PoG), a multi-policy algorithm that achieves a human-normalized interquartile mean (IQM) of 11.7 on the Atari-200M benchmark, compared to 9.5 for MEME and 8.9 for Dreamer-v3, while training in 11 hours on a single GPU with open-source code available. PoG combines two technical contributions: (i) an evolutionary meta-controller that selects which policy (or combination of policies) to use during data collection, and (ii) a novel reward rescaling method based on the second-order standard deviation of returns, which balances learning across policies with different scales. We further provide analysis of multi-policy RL, finding that both selecting the policy most suitable to the 
    
[^71]: 面向空间智能多模态大语言模型的潜在几何压缩

    Latent Geometry Compression for Spatially Intelligent Multimodal LLMs

    [https://arxiv.org/abs/2612.15037](https://arxiv.org/abs/2612.15037)

    GeoZip通过将3D基础模型的潜在几何压缩为紧凑的场景token来训练MLLM，且训练后可丢弃教师模型和预测器，使多模态大语言模型在推理时无需3D标注或3D编码器即可获得最先进的空间理解能力。

    

    空间智能仍然是多模态大语言模型（MLLMs）的一个关键弱点。当前的解决方案要么在推理时将MLLM与庞大的3D基础模型耦合，要么使用帧级几何信号（如相机位姿或潜在特征）来监督其视觉token。然而，空间问题通常需要对场景的整体理解，而局部监督无法强制实现这一点。我们提出了GeoZip，一个将3D基础模型的潜在几何压缩为一组紧凑token的框架，这些token能够概括整个场景。这些几何token由一个轻量级预测器读取，该预测器经过训练以重建由冻结的3D教师模型从所有帧中提取的跨视图特征。由于教师模型和预测器在训练后都会被丢弃，GeoZip在推理时既不需要3D标注也不需要3D编码器。应用于不同的MLLM时，GeoZip产生了一系列最先进的空间理解模型。

    arXiv:2612.15037v1 Announce Type: cross  Abstract: Spatial intelligence remains a key weakness of Multimodal Large Language Models (MLLMs). Current solutions either couple the MLLM with a heavy 3D foundation model at inference, or supervise its visual tokens with frame-level geometric signals, such as camera poses or latent features. However, spatial questions typically require a holistic understanding of the scene that local supervision does not enforce. We introduce GeoZip, a framework that compresses the latent geometry of a 3D foundation model into a compact set of tokens that summarize the scene. These geometry tokens are read by a lightweight predictor trained to reconstruct cross-view features that a frozen 3D teacher extracts from all frames. Since both the teacher and the predictor are discarded after training, GeoZip needs neither 3D annotations nor a 3D encoder at inference. Applied to different MLLMs, GeoZip yields a family of state-of-the-art spatial understanding models: 
    
[^72]: 重新思考图像免疫：实现可迁移且抗净化的图像保护

    Rethinking Image Immunization for Transferable and Purification-Robust Protection

    [https://arxiv.org/abs/2612.15036](https://arxiv.org/abs/2612.15036)

    提出了一个统一的图像免疫框架，通过直接破坏早期VAE编码器表示，同时实现对未知扩散模型的黑盒可迁移性和抗净化干扰的鲁棒图像保护。

    

    图像免疫技术已被广泛研究，用于保护图像免受未经授权的基于扩散模型的篡改。然而，对于实际部署而言，图像保护需要两个关键特性：对未知生成模型的黑盒可迁移性，以及对扰动净化的鲁棒性，而这两者此前大多沿不同方向被分别研究。本文提出了一个统一的免疫框架，同时针对这两个需求。我们的受控分析表明，早期VAE编码器表示是一个很有前景的共同攻击面：它们表现出强跨模型对应性，且在这些阶段优化的扰动在净化后能更好地保留其诱导的潜在空间偏移。基于这些观察，我们直接破坏早期VAE编码器表示，而非依赖特定架构的去噪器或显式的净化感知设计。我们进一步引入了一个关系破坏目标……

    arXiv:2612.15036v1 Announce Type: new  Abstract: Image immunization has been actively studied to protect images from unauthorized diffusion-based manipulation. For a practical deployment, however, image protection requires two key properties: black-box transferability to unknown generative models and robustness against perturbation purification, which have largely been studied along separate directions. In this paper, we present a unified immunization framework that jointly targets both requirements. Our controlled analysis identifies early VAE encoder representations as a promising common attack surface: they exhibit strong cross-model correspondence, and perturbations optimized at these stages better retain their induced latent shifts after purification. Based on these observations, we directly disrupt early VAE encoder representations, rather than relying on architecture-specific denoisers or explicit purification-aware designs. We further introduce a relation-disruption objective t
    
[^73]: 单一视角：视觉语言模型中绘画空间的评价同质化

    One Point of View: Evaluative Homogenization of Pictorial Space in Vision-Language Models

    [https://arxiv.org/abs/2612.15029](https://arxiv.org/abs/2612.15029)

    该研究首次发现视觉语言模型在评价绘画空间准确性时存在评价同质化：模型系统性偏好西方渲染风格而非几何投影本身，即使作品同样采用线性透视法。

    

    人工智能中的文化同质化不仅涉及模型生成的内容，还涉及模型评价文化表达时所采用的标准。据我们所知，我们首次在绘画空间中对这一问题进行了受控研究——在绘画空间中，不同艺术传统发展出了各自独特的深度表现惯例。我们推出了PictoSpace，这是首个独立于文化传统、按投影方式对艺术品进行标注的数据集（308件作品），它使得匹配对比较、渲染干预和几何控制成为可能，从而能够将投影、渲染与文化来源三个因素分离开来。在九个开源与专有的视觉语言模型（VLM）中，西方作品在85%的回答中被判定为空间上更准确，即使两者都使用线性透视法也是如此。这种偏好跟随的是渲染方式而非几何结构：移除渲染后，对日本线性版画的偏好发生逆转（89%降至45%），而以欧洲现实主义风格绘制的东亚作品则受到明显更多的偏好……

    arXiv:2612.15029v1 Announce Type: cross  Abstract: Cultural homogenization in AI concerns not only what models generate, but also the standards by which they evaluate cultural expressions. We present, to our knowledge, the first controlled study of this problem in pictorial space, where traditions have developed distinct conventions for representing depth. We introduce PictoSpace, the first dataset to label artworks by projection independently of cultural tradition (308 works), which allows matched pairs, rendering interventions and geometric controls to disentangle projection, rendering and cultural origin. Across nine open-weight and proprietary vision-language models (VLMs), Western works are judged more spatially accurate in 85% of responses even when both use linear perspective. The preference follows rendering rather than geometry: removing rendering reverses it for Japanese linear prints (89% -> 45%), and East Asian works painted in a European realist manner are preferred far mo
    
[^74]: VIGIL Care评估：一种支持护理过程的基于规则的计算机化系统：一项随机对照试验

    Assessment of VIGIL Care, a Rule-Based Computerized System to Support the Nursing Process: A Randomized Controlled Trial

    [https://arxiv.org/abs/2612.15019](https://arxiv.org/abs/2612.15019)

    一项随机对照试验评估了基于规则的临床决策支持系统VIGIL Care，证明其能够提高护士制定护理诊断的正确性。

    

    背景：护士在确保患者安全和护理质量方面发挥着核心作用，但准确制定护理诊断（NDs）仍然具有挑战性。临床决策支持系统（CDSS）有潜力在护理全过程中支持护士的诊断推理。然而，其在护理诊断的准确性和正确性方面的影响证据，除护理文档记录之外，仍然有限。目的：评估VIGIL Care（一种基于规则的CDSS）对护理诊断正确性的影响。设计：采用序贯组交叉设计的随机对照试验（RCT）。方法：来自黎巴嫩贝鲁特一所大学医疗中心的32名注册护士评估了12个真实世界、去标识化的ICU患者病例，分别在有和没有VIGIL Care支持的情况下进行评估。由独立专家小组为每个患者病例建立的基于共识的护理诊断作为金标准。主要结局指标是诊断正确性。结果……（摘要截断）

    arXiv:2612.15019v1 Announce Type: new  Abstract: Background: Nurses play a central role in ensuring patient safety and quality of care, but accurately formulating nursing diagnoses (NDs) remains challenging. Clinical Decision Support Systems (CDSSs) have the potential to support nurses' diagnostic reasoning throughout the care process. However, evidence of their impact on the accuracy and correctness of NDs, beyond nursing documentation, remains limited. Objective: Evaluating VIGIL Care, a rule-based CDSS, with respect to its impact on ND correctness. Design: Randomized controlled trial (RCT) using a sequential group crossover design. Methods: Thirty-two registered nurses from a university medical center in Beirut, Lebanon, assessed 12 real-world, pseudonymized ICU patient cases, both with and without VIGIL Care support. Consensus-based NDs established by an independent expert panel for each patient case served as the gold standard. The primary outcome was diagnostic correctness. Resul
    
[^75]: 多LoRA训练：同步是所有设备都不需要的

    Multi-LoRA Training: Synchronization Is All Devices Don't Need

    [https://arxiv.org/abs/2612.15016](https://arxiv.org/abs/2612.15016)

    MintZero利用LoRA训练中主干冻结、适配器独立的特点，构建了完全消除跨GPU集合通信与同步的异步多LoRA训练系统，让任意空闲GPU可执行任意就绪会话的微批次，并由主机CPU异步完成优化器更新。

    

    并发LoRA微调在共享模型上复用独立的租户会话，然而现有的跨GPU多LoRA系统在在线工作负载上陷入停滞。流水线并行会因末级阶段繁重的词表投影以及各不相同的序列长度而产生流水线空泡，而分片数据并行则会在层屏障处阻塞运行较快的GPU。然而，由于共享主干模型保持冻结且各租户适配器相互独立，每个GPU无需与对等设备同步即可运行批次。

    arXiv:2612.15016v1 Announce Type: cross  Abstract: Concurrent LoRA fine-tuning multiplexes independent tenant sessions over a shared model, yet existing multi-LoRA systems across GPUs stall on online workloads. Pipeline parallelism leaves bubbles from heavy vocabulary projection on the final stage and varying sequence lengths, while sharded data parallelism blocks fast GPUs at layer barriers. However, because the shared backbone stays frozen and tenant adapters are independent, each GPU can run batches without synchronizing with peers.   We present MintZero, an asynchronous multi-LoRA system that eliminates collective communication across GPUs. Each GPU reads base shards from peers without peer participation during compute and offloads compact adapter gradients to host shared memory after each microbatch. Any idle GPU can run any ready session's next microbatch while the host CPU runs optimizer updates asynchronously. While preserving step order per session, MintZero packs requests of 
    
[^76]: AMODE：面向高效视觉世界模型的动作驱动运动分解

    AMODE: Action-Grounded Motion Decomposition for Efficient Visual World Models

    [https://arxiv.org/abs/2612.15008](https://arxiv.org/abs/2612.15008)

    AMODE通过将状态转移锚定在先前的潜在状态上、仅预测动作驱动的残差运动更新，让基于TSSM的视觉世界模型能在稀疏低熵的运动表示上运行，从而实现大幅压缩隐藏维度、提升因果推理和控制的可靠性。

    

    基于Transformer的视觉世界模型通常以整体方式处理观测，导致对时间上冗余的视觉内容建模效率低下。这会浪费模型容量、减慢想象推演的速度，并可能使模型偏向静态场景重建。其结果是，不同动作产生平均化的未来预测，削弱了因果推理能力，并使想象推演在控制任务中变得不可靠。我们提出AMODE，这是一种针对基于TSSM的视觉世界模型的高效扩展，它将状态转移锚定在先前的潜在状态上，并预测由动作驱动的残差运动更新。这种设计通过内容锚点保留完整的状态信息，同时让TSSM在稀疏、低熵的运动表示上进行操作。这些运动表示捕捉了丰富的与决策相关的时间信息，并允许使用显著更小的隐藏层尺寸进行激进压缩。因此，动力学可以在更低维度的运动空间中被建模……（原文摘要至此截断）

    arXiv:2612.15008v1 Announce Type: cross  Abstract: Transformer-based visual world models often process observations holistically, leading to inefficient modeling of temporally redundant visual content. This wastes model capacity, slows imagined rollouts, and can bias models to static scene reconstruction. In results, different actions produce averaged futures, weakens causal reasoning and makes imagined rollouts unreliable for control. We introduce AMODE, an efficient extension for TSSM-based visual world model that anchors transitions on the previous latent state and predicts action-driven residual motion updates. This design preserves full state information through the content anchor while allowing TSSM to operate on sparse, low-entropy motion representations. These motion representations captures rich decision-relevant temporal information and allows aggressive compression with significantly smaller hidden size. As a consequence, the dynamics can be modeled in a lower-dimensional mo
    
[^77]: LoopDAS：面向循环语言模型高效推理的增量引导激活稀疏化方法

    LoopDAS: Delta-Guided Activation Sparsity for Efficient Inference in Looped Language Models

    [https://arxiv.org/abs/2612.15005](https://arxiv.org/abs/2612.15005)

    提出LoopDAS，一种免训练的增量引导激活稀疏化方法，利用增量引导跨循环更新和跨循环差分校准与旋转机制实现相邻步骤间的通道选择复用，从而加速循环语言模型的推理。

    

    循环语言模型通过重复应用共享的Transformer块来增加其有效计算深度。增加循环深度意味着每个token需要多次通过相同的线性投影，从而增加了解码延迟。通过为每个投影选择输入通道的子集，激活稀疏化为提升循环语言模型的推理效率提供了一种有前景的方法。然而，现有的免训练方法在每一步独立地选择通道，未能充分利用相邻步骤之间共享的投影权重。为解决这一局限，我们提出LoopDAS，一种面向循环语言模型的免训练、增量引导的激活稀疏化方法。LoopDAS通过两种机制实现跨步骤复用：增量引导跨循环更新（DCU）和跨循环差分校准与旋转（CDCR）。DCU基于当前投影与上一步之间的差异来选择需要更新的通道（原文在此处截断）

    arXiv:2612.15005v1 Announce Type: new  Abstract: Looped language models increase their effective computational depth by repeatedly applying a shared Transformer block. Increasing recurrent depth requires multiple passes through the same linear projections for each token, which increases decoding latency. By selecting a subset of input channels for each projection, activation sparsity offers a promising way to improve inference efficiency in looped language models. However, existing training-free methods select channels independently at each step and do not fully exploit the projection weights shared across adjacent steps. To address this limitation, we propose LoopDAS, a training-free, delta-guided activation sparsity method for looped language models. LoopDAS achieves cross-step reuse through two mechanisms: Delta-Guided Cross-Loop Updates (DCU) and Cross-Loop Difference Calibration and Rotation (CDCR). DCU selects channels to update based on the difference between the current project
    
[^78]: OPSDM：基于双视角监督的个性化智能体记忆在线自蒸馏方法

    OPSDM: On-policy self-distillation for personalized agent memory via dual-perspective supervision

    [https://arxiv.org/abs/2612.14993](https://arxiv.org/abs/2612.14993)

    OPSDM将个性化智能体的长时程记忆构建重新表述为带有密集词元级监督的分块在线自蒸馏问题，通过双视角特权信息构造器克服了稀疏奖励强化学习方法在信用分配和细粒度操作指导上的不足。

    

    个性化智能体旨在通过维护与用户不断演进目标相一致的用户偏好和行为连贯记忆，为用户提供长期支持。现有的基于学习的方法主要将记忆管理建模为一种由稀疏终端奖励驱动的长时程强化学习（RL）问题。然而，轨迹级反馈在跨越数十个对话片段时存在严重的时间信用分配困难，对于是否创建或更新记忆条目缺乏足够的细粒度操作指导，并且会导致过高的查询时延迟或离策略状态漂移。我们提出了OPSDM，这是一个将长时程个性化记忆构建重新表述为具有密集、词元级监督的分块在线自蒸馏框架。由于中间记忆操作缺乏真值标签，我们设计了一个双视角特权信息构造器：前向一致性分析……

    arXiv:2612.14993v1 Announce Type: new  Abstract: Personalized agents are designed to support users over extended horizons by maintaining coherent memories of user preferences and behaviors that align with users' evolving goals. Existing learning-based approaches predominantly cast memory management as a long-horizon reinforcement learning (RL) problem driven by sparse terminal rewards. However, trajectory-level feedback suffers from severe temporal credit assignment across dozens of dialogue chunks, provides insufficient fine-grained operational guidance on whether to create or update entries, and incurs prohibitive query-time latency or off-policy state drift. We propose OPSDM, a framework that reformulates long-horizon personalized memory construction into chunk-wise on-policy self-distillation with dense, token-level supervision. Since intermediate memory operations lack ground-truth labels, we design a dual-perspective privileged information constructor: forward consistency analysi
    
[^79]: 病理组织学全切片图像的无监督组织分割

    Unsupervised Tissue Segmentation of Histopathological Whole Slide Images

    [https://arxiv.org/abs/2612.14987](https://arxiv.org/abs/2612.14987)

    该论文提出了一种无需人工标注的无监督组织分割框架，通过融合主成分分析与局部香农熵，有效解决了低对比度组织（如脂肪组织）分割困难的问题，并能跨组织类型和染色方法良好泛化。

    

    全切片图像（WSI）提供了高度精细的显微信息，但通常达到千兆像素级的分辨率，需要将其细分为更小的图像块以用于下游机器学习任务。WSI还包含大量的背景区域，以及可能由载玻片边缘、灰尘、涂抹或切片与染色差异引起的伪影。因此，有效的组织分割是一项关键的预处理步骤，用于去除非信息性区域，从而减轻计算负担并提高后续分析的鲁棒性。然而，现有方法在低对比度组织区域（如脂肪乳腺组织，其组织外观与背景非常相似）中往往效果不佳。我们提出了一个鲁棒的无监督组织分割框架，该框架无需人工标注，并且能够在不同组织类型和染色方法之间良好泛化。该方法融合了主成分分析（PCA）、局部香农熵等信息。

    arXiv:2612.14987v1 Announce Type: cross  Abstract: Whole slide images (WSIs) provide highly detailed microscopic information but typically reach gigapixel resolution, requiring subdivision into smaller patches for downstream machine learning tasks. WSIs also contain extensive background regions and possibly artefacts arising from slide borders, dust, smearing, or sectioning and staining variability. Effective tissue segmentation is therefore a critical preprocessing step to remove non-informative regions, thereby reducing computational burden and improving the robustness of subsequent analyses. However, existing approaches often fail in low-contrast tissue areas, such as adipose breast tissue, where tissue appearance closely resembles background. We present a robust, unsupervised tissue segmentation framework that requires no manual annotations and generalizes well across tissue types and staining methods. The method integrates principal component analysis (PCA), local Shannon entropy,
    
[^80]: nGPT中残差种群的演化

    Evolution of Residual Populations in nGPT

    [https://arxiv.org/abs/2612.14983](https://arxiv.org/abs/2612.14983)

    本文提出将nGPT中每个token的残差表示从单一状态扩展为超球面上的状态种群，并借用进化策略的视角将前向传播视为残差种群的逐代演化过程，在高达7B参数的混合MoE模型中进行了研究。

    

    归一化Transformer（nGPT）通过将模型参数向量和激活向量约束在单位超球面上，实现了超球面表示学习。我们将每个token的残差表示从单一状态扩展为该超球面上的一个状态种群。借用进化策略的记号，我们将每一层视为一个世代，其中μ个父代状态产生λ个子代状态。由此，前向传播过程可被视为初始残差种群经历连续世代的演化过程。我们在总参数量高达7B的混合nGPT MoE模型中研究了残差种群的演化。

    arXiv:2612.14983v1 Announce Type: new  Abstract: The normalized Transformer (nGPT) realizes hyperspherical representation learning by constraining model parameter vectors and activation vectors to the unit hypersphere. We extend the residual representation of each token from a single state to a population of states on this hypersphere. Borrowing the notation of Evolution Strategies, we view each layer as a generation in which \(\mu\) parent states produce \(\lambda\) offspring states. The forward pass can then be viewed as the evolution of an initial residual population through successive generations. We investigate the evolution of residual populations in hybrid nGPT MoE models with up to 7B total parameters.
    
[^81]: 决策支持系统中基于图式的可解释论证形式化方法

    A Scheme-based Formalism for Explainable Argumentation in Decision Support Systems

    [https://arxiv.org/abs/2612.14968](https://arxiv.org/abs/2612.14968)

    该论文提出了一种基于图式的计算论证形式化方法，通过将论证、攻击和解释图式嵌入系统设计过程，使决策支持系统具备透明可解释性，并提供了两种被证明正确且完备的算法用于构建论证框架和生成自然语言解释。

    

    基于人工智能的决策支持系统日益影响着我们的决策方式，然而其推理过程对于依赖这些系统的人来说往往是不透明的。本文在计算论证领域提出了一种新颖的形式化方法，旨在使决策支持系统更加透明和可解释。我们的方法通过结构化的论证图式、攻击图式和解释图式显式地表示领域知识，将可解释性直接嵌入到设计过程中，而非将其作为事后补充。我们提出了两种实现该形式化方法的算法：第一种算法通过映射到Dung式语义来构建论证框架并计算可接受的论证；第二种算法为被接受和被击败的论证及攻击生成自然语言解释。我们证明了这些算法的正确性与完备性，并展示了所生成的解释满足文献中的四个理想标准：穷尽性……

    arXiv:2612.14968v1 Announce Type: new  Abstract: AI-enabled decision support systems (DSSs) increasingly shape how we make decisions, yet their reasoning often remains opaque to the people who rely on them. This paper introduces a novel formalism within computational argumentation designed to make DSSs more transparent and explainable. Our approach represents a domain explicitly through structured argument, attack, and explanation schemes, embedding explainability directly into the design process rather than treating it as an afterthought. We present two algorithms that operationalise this formalism: the first constructs argumentation frameworks and computes acceptable arguments by mapping onto Dung-style semantics, while the second generates natural language explanations for both accepted and defeated arguments and attacks. We prove these algorithms are sound and complete, and demonstrate that the resulting explanations satisfy four desirable criteria from the literature: exhaustivity
    
[^82]: AnomCraft：面向无掩码参考引导异常生成的数据流水线与基准

    AnomCraft: A Data Pipeline and Benchmark for Mask-Free Reference-Guided Anomaly Generation

    [https://arxiv.org/abs/2612.14961](https://arxiv.org/abs/2612.14961)

    AnomCraft提出了一套无掩码的参考引导异常生成数据流水线与基准，通过构建参考条件训练数据来赋能预训练图像编辑模型，无需预定义目标掩码即可实现忠实的异常迁移和灵活的空间控制。

    

    工业异常生成旨在缓解视觉检测中缺陷训练样本稀缺的问题。然而，现有方法通常依赖于特定缺陷的学习、文本条件控制或预定义的目标掩码，这限制了它们适应新型缺陷和支持丰富空间变化的能力。在本文中，我们提出了AnomCraft，这是一个用于无掩码参考引导异常生成的统一数据流水线与基准。给定一张正常图像、一个异常参考图像和一个粗略的定位指令，该范式能够在无需预定义目标掩码的情况下实现忠实的异常迁移和灵活的空间控制。AnomCraft并非设计专门的生成架构，而是构建以参考为条件的训练数据，使预训练的图像编辑模型在可迁移的异常生成方面具备泛化能力。我们进一步建立了一个全面的基准用于AnomCraft的评估。

    arXiv:2612.14961v1 Announce Type: cross  Abstract: Industrial anomaly generation aims to alleviate the scarcity of defective training samples in visual inspection. However, existing methods often rely on defect-specific learning, textual conditioning, or predefined target masks, limiting their ability to accommodate new types of defects and support rich spatial variations. In this paper, we introduce AnomCraft, a unified data pipeline and benchmark for mask-free reference-guided anomaly generation. Given a normal image, an anomaly reference, and a coarse localization instruction, this paradigm enables faithful anomaly transfer and flexible spatial control without predefined target masks. Rather than designing a specialized generative architecture, AnomCraft constructs reference-conditioned training data that empower pretrained image editing models with generalization capabilities in transferable anomaly generation. We further establish a comprehensive benchmark for AnomCraft evaluation
    
[^83]: 嵌套学习作为时钟化的神经常微分方程：收敛性与稀疏更新

    Nested Learning as a Clocked Neural ODE: Convergence and Sparse Updates

    [https://arxiv.org/abs/2612.14959](https://arxiv.org/abs/2612.14959)

    本文证明嵌套学习在有限时域上一致收敛于一个增广神经常微分方程，将误差分解为离散化、累积时间失配与更新噪声，并提出逆概率时钟化去偏方法，同时给出稀疏状态下随机时钟的极小极大下界 Ω(T/√J)，且该下界可由伯努利门控达到。

    

    嵌套学习将神经系统视为相互作用的过程，其持久状态以不同频率进行更新。我们探究这种递归何时具有连续时间的意义，以及多少次写入能够保持这一意义。通过堆叠所有持久量，我们证明了一致有限时域收敛到一个增广的神经常微分方程，其误差被分解为离散化误差、累积时间失配和更新噪声三部分。边际无偏的学习门控和更新仍可能引发错误的漂移；我们提出的正向判据可以控制其乘积的条件偏差与方差。逆概率时钟化能够消除上下文自适应门控的偏差。极小极大下界表明，在稀疏状态下，任何条件无偏的随机时钟在J次期望写入后的均方根误差为 Ω(T/√J)，该下界可由伯努利门控达到。对于确定性时钟，精确的仅调度判据可以区分物理时间流……（原文摘要在此处截断）

    arXiv:2612.14959v1 Announce Type: cross  Abstract: Nested Learning (NL) treats a neural system as interacting processes whose persistent states update at different frequencies. We ask when such a recursion has a continuous-time meaning and how many writes preserve it. Stacking all persistent quantities, we prove uniform finite-horizon convergence to an augmented Neural Ordinary Differential Equation, with error separated into discretization, cumulative timing mismatch, and update noise. Marginally unbiased learned gates and updates can still induce the wrong drift; our positive criterion controls conditional bias and variance of their product. Inverse-probability clocking debiases context-adaptive gates. A minimax lower bound shows that any conditionally unbiased random clock has root-mean-square error $\Omega(T/\sqrt{J})$ after $J$ expected writes in the sparse regime, attained by Bernoulli gating. For deterministic clocks, exact schedule-only criteria distinguish the physical-time fl
    
[^84]: 谁的效率才算数？比较计算机使用智能体时的人类参照与时间标准

    Whose Efficiency Counts? Human References and Time Criteria in Comparing Computer-Use Agents

    [https://arxiv.org/abs/2612.14957](https://arxiv.org/abs/2612.14957)

    本研究通过将视力正常用户与盲人/低视力用户分别作为人类效率参照，揭示了计算机使用智能体的效率评估结果会因参照人群和时间标准的选择而发生显著变化。

    

    智能体与人类相比效率如何？答案取决于以哪些人为参照，以及在何时读取计时。我们重新分析了Claude和Qwen在公开无障碍基准测试的47个任务上固定默认条件下的运行结果，采用八名视力正常参与者和八名盲人或低视力参与者的成功会话时长作为替代参照。将参照从视力正常者切换为盲人和低视力者后，Claude的人类归一化裕度增加了67.6%，但其尺度无关裕度却降低了26.6%：整体参照时长的增加超过了任务加权产生的相反效应。该对比的参与者重采样条件区间包含零。尺度无关裕度综合了由回溯性截止时间终止的记录成功会话的加权份额差异，并强调较早的截止时间。在主要任务集上，Qwen在早期领先，而Claude最终在各种（条件下领先）。

    arXiv:2612.14957v1 Announce Type: cross  Abstract: How efficient is an agent compared with people? The answer depends on which people, and on when the clock is read. We re-analysed fixed default-condition runs of Claude and Qwen on 47 tasks from a public accessibility benchmark, using successful-session durations from eight sighted and eight blind or low-vision participants as alternative references. Switching from the sighted to the blind and low-vision reference increased Claude's human-normalised margin by 67.6% but reduced its scale-independent margin by 26.6%: the increase in overall reference duration outweighed the opposing effect of task weighting. The conditional participant-resampling interval for this profile contrast included zero. The scale-independent margin integrates differences in weighted shares of recorded successful sessions ended by retrospective deadlines, emphasising earlier deadlines. On the primary task set, Qwen led early and Claude eventually led under every 
    
[^85]: RFGPT-S1：迈向“系统一”射频语言模型

    RFGPT-S1: Toward System-One Radio-Frequency Language Models

    [https://arxiv.org/abs/2612.14949](https://arxiv.org/abs/2612.14949)

    RFGPT-S1是一种“系统一”射频语言模型，通过跨任务共享的单一输出头将射频观测直接映射为候选答案的概率分布，以一步概率决策取代逐token生成，从而大幅降低感知延迟并给出校准的概率。

    

    人工智能（AI）原生的第六代（6G）网络需要对无线电环境进行广泛而快速的感知。射频（RF）语言模型（RFLM）能够用一个模型覆盖多种感知任务，但逐token的生成方式使其延迟比无线帧时间尺度高出一个数量级，且无法为每个候选答案给出概率。许多射频感知任务的答案空间是有限的。我们在RFGPT-S1中利用了这一结构，这是一种“系统一”（System-One）射频语言模型，用直接的概率决策取代答案生成。一个跨任务共享的单一输出头将模型对射频观测的表示映射到允许答案上的概率分布，可用于对观测的全局决策和对其信号的局部决策。两阶段转换先微调主干网络以识别每个局部决策所针对的信号，然后在主干网络从未见过的观测上拟合该输出头，使其概率得到校准。

    arXiv:2612.14949v1 Announce Type: cross  Abstract: Artificial intelligence (AI)-native sixth-generation (6G) networks need broad and fast perception of the radio environment. Radio-frequency (RF) language models (RFLMs) cover many perception tasks with one model, but token-by-token generation keeps their latency an order of magnitude above radio-frame timescales and gives no probability per permitted answer. Many RF perception tasks have a finite answer space. We exploit this structure in RFGPT-S1, a system-one RFLM that replaces answer generation with a direct probabilistic decision. A single head shared across tasks maps the model's representation of an RF observation to a distribution over the permitted answers, for global decisions about the observation and local decisions about its signals. A two-stage conversion fine-tunes the backbone to identify the signal of each local decision, then fits the head on observations the backbone never saw, so that its probabilities are calibrated
    
[^86]: 从诊断到修复：权重空间编程的实证研究

    From Diagnosis to Repair: An Empirical Study of Weight-Space Programming

    [https://arxiv.org/abs/2612.14947](https://arxiv.org/abs/2612.14947)

    本研究首次实证评估了大语言模型在不使用梯度训练的情况下直接操作神经网络权重参数来诊断并修复模型缺陷的能力，发现LLM即使无法明确识别缺陷根因也能构建有效修复策略，其中GPT-6 Astra在全部参数可编辑时对类别不平衡分类器取得最大性能提升。

    

    权重空间编程涉及对神经网络参数的直接操作，而大语言模型（LLM）为自动化这一过程提供了新的可能性。在这项工作中，我们研究了当前大语言模型在不使用基于梯度的训练的情况下修复神经网络的能力。我们在MNIST和Fashion-MNIST分类器上评估了GPT-6 Astra和三个开源权重大语言模型，这些分类器被故意引入了参数故障以及训练导致的缺陷，同时改变了大语言模型可获取的信息以及允许其修改的参数范围。我们的结果表明，即使没有明确识别出缺陷的根本原因，大语言模型也能够逆转参数故障并构建有效的修复策略。当所有参数均可编辑时，Astra在类别不平衡分类器上取得了最大的平均性能提升。当偏置调整被禁止时，针对性微调可以实现相当的修复效果。

    arXiv:2612.14947v1 Announce Type: cross  Abstract: Weight-space programming (WSP) involves the direct manipulation of neural network parameters, with large language models (LLMs) offering new possibilities for automating this process. In this work, we investigate the capabilities of current LLMs to repair neural networks without gradient-based training. We evaluate GPT-6 Astra and three open-weight LLMs on MNIST and Fashion-MNIST classifiers with deliberately introduced parameter faults and training-induced deficiencies, varying the information available to the LLMs and the parameters they are permitted to modify. Our results demonstrate that LLMs can reverse parameter faults and construct effective repair strategies even without explicitly identifying the underlying cause of a deficiency. Astra achieves the largest average performance gains on class-imbalanced classifiers when all parameters are editable. When bias adjustments are prohibited, targeted fine-tuning achieves comparable r
    
[^87]: 从局部得分到局部规律：视频扩散中时间局部性的极限与保证

    From Local Scores to Local Laws: Limits and Guarantees of Temporal Locality in Video Diffusion

    [https://arxiv.org/abs/2612.14941](https://arxiv.org/abs/2612.14941)

    该论文通过构造精确的高斯反例并建立有限传播误差界，揭示了视频扩散中时间局部得分并不必然保证正确的局部输出规律，并阐明了时间局部性方法在何种条件下可提供可证明的保证

    

    arXiv:2612.14941v1 公告类型：new 摘要：时间局部得分对于长视频扩散很有吸引力，但局部去噪精度并不必然意味着正确的局部输出规律。我们为保持方差的逆向扩散精确定位了这一蕴含关系的边界。首先，我们给出一个精确的高斯VP（方差保持）反例：其观测坐标上的得分残差在每个时刻和每个状态下均为零，但隐藏坐标上的扰动却会改变其输出的边缘分布。随后，我们证明了连续时间情形以及高斯新息下欧拉缓冲的有限传播界。通过行混合与合并控制论证，我们将观测路径的总变差约束为缓冲区内的残差能量加上一个泊松尾部传播因子与受控外部能量的乘积；欧拉因子在其有限步锥处截断。对于固定窗口，当这些量保持一致时，这些界不含显式的片段长度因子。对于具有带状精度矩阵和一致谱界的高斯自回归视频，我们证明了噪声的几何衰减

    arXiv:2612.14941v1 Announce Type: new  Abstract: Temporally local scores are attractive for long-video diffusion, but local denoising accuracy need not imply a correct local output law. We locate this implication boundary for variance-preserving reverse diffusions. First, an exact Gaussian VP counterexample has zero score residual on an observed coordinate at every time and state, yet a hidden-coordinate perturbation changes its output marginal. We then prove continuous-time and Gaussian-innovation Euler buffered finite-propagation bounds. A row-hybrid and coalescing-control argument bounds observed-path TV by residual energy inside a buffer plus a Poisson-tail propagation factor multiplying controlled exterior energy; the Euler factor truncates at its finite step cone. For fixed windows the bounds have no explicit clip-length factor when these quantities are uniform. For Gaussian autoregressive videos with banded precision and uniform spectral bounds, we prove geometric decay of noise
    
[^88]: 锁定起始，柔化其余：面向无输入持续学习的分割位置知识蒸馏

    Lock the Start, Soften the Rest: Split-Position Knowledge Distillation for Input-Free Continual Learning

    [https://arxiv.org/abs/2612.14931](https://arxiv.org/abs/2612.14931)

    提出分割位置知识蒸馏（SPKD），通过单侧锁定保护教师模型有效的首 token 概率并对其余位置进行软化蒸馏，在仅存储任务提示与紧凑输出原型（约 1.73 KiB）的严格无输入持续学习协议下，有效缓解任务累积带来的准确率下降。

    

    arXiv:2612.14931v1 公告类型：cross。摘要：当一个冻结的教师模型在没有原始输入的情况下看到答案时，它能否保留先前任务的知识？在严格的无输入协议下，我们仅存储任务提示和紧凑的输出原型，所有存储的意图标签仅需 1.73 KiB。在所有输出位置上施加均匀蒸馏在短任务流上效果良好，但随着任务不断累积、标签在共享提示下相互竞争、或当适配仅更新低秩适配器的输出因子时，准确率会下降。由于无关的当前文本会重排教师模型对首 token 的偏好，而提供的答案前缀会将深层注意力从输入处转移开，因此续写梯度即使在单位温度下其范数在输出因子中不成比例地增长，仍能保持有用的方向。分割位置知识蒸馏（SPKD）顺应这种不对称性，通过单侧锁定保护有效的首 token 概率质量，并对其余部分进行软化蒸馏……

    arXiv:2612.14931v1 Announce Type: cross  Abstract: Can a frozen teacher preserve earlier tasks when it sees their answers without their original inputs? Under a strictly input-free protocol, we store only task prompts and compact output prototypes, requiring just 1.73 KiB for all stored intent labels. Applying uniform distillation across every output position works well on short streams, yet accuracy degrades as tasks accumulate, as labels compete under a shared prompt, or when adaptation updates only the low-rank adapter's output factor. Because unrelated current text can reorder the teacher's first-token preferences while a supplied answer prefix shifts deep-layer attention away from the input, continuation gradients retain useful direction even though their norms grow disproportionately in the output factor at unit temperature. Split-Position Knowledge Distillation (SPKD) follows this asymmetry by protecting valid first-token probability mass with a one-sided lock and distilling sof
    
[^89]: ChartEvidence：当图表不再能决定答案时

    ChartEvidence: When a Chart No Longer Determines the Answer

    [https://arxiv.org/abs/2612.14930](https://arxiv.org/abs/2612.14930)

    该研究通过受控元素干预实验揭示，多模态大模型在解读分组柱状图时并非真正依据图例来归属数值，而是在图例标识被删除后仍凭柱子位置等表面线索给出答案，表明其缺乏将数字与系列归属相关联的证据推理能力。

    

    从图表中读出一个数字并不能证明该数字属于所称的系列。在12张已发表的分组柱状图上，当被查询的柱子和数字消失时，Qwen3.8-27B在全部12张图上都选择拒答；但当仅用于标识系列的图例键消失时，它在全部12张图上仍然给出了数字。在擦除图例键之前移动图例条目，会使答案按照柱子位置所预测的方式发生变化：Qwen在12张图中有9张如此，InternVL3.5-8B在12张中有8张如此。在另外七张来自CDC报告的双系列图表上，我们测试了被查询组之外各组的柱子顺序是否会影响结果。Qwen能够正确读出每一个完整的布局。当图例键被擦除后，在六张各组共享相同系列顺序的图表上，其答案在全部四种布局中都跟随柱子位置；但当其他组的系列顺序被反转时，则完全不跟随。在后一种条件下，它在28个视图中仍有27个给出了数字。此外，在生成的图表上，Qwen在960次元素干预中的789次通过了三项读数检查……

    arXiv:2612.14930v1 Announce Type: new  Abstract: Reading a number from a chart does not establish that it belongs to the named series. On 12 published grouped bar charts, Qwen3.8-27B abstains on all 12 when the queried bar and number disappear, but gives a number on all 12 when only the identifying legend keys disappear. Moving the legend entries before erasing the keys changes the answer as predicted by bar position on 9 of 12 charts for Qwen and 8 of 12 for InternVL3.5-8B. On seven further two-series charts from CDC reports, we tested whether the order of bars outside the queried group matters. Qwen read every complete layout correctly. With the keys erased, its answers followed bar position across all four layouts on six charts when the groups shared a series order, but on none when the other groups were reversed. It still supplied numbers on 27 of 28 views in the latter condition. Separately, on generated charts, Qwen passed three reading checks on 789 of 960 element-intervention s
    
[^90]: AI引导发现三核Fe2Ni金属有机框架中的磁性

    AI-Guided Discovery of Magnetism in a Trinuclear Fe2Ni Metal-Organic Framework

    [https://arxiv.org/abs/2612.14927](https://arxiv.org/abs/2612.14927)

    本研究首次对AI材料发现平台提出的Fe2Ni三核金属有机框架进行了实验合成与磁性表征，揭示了其Fe(III)2Ni(II)(μ3-O)三聚体单元的磁性行为，为AI引导的磁性材料发现提供了实验验证范例。

    

    我们报道了一种混合金属Fe2Ni对苯二甲酸酯金属有机框架（MOF）Fe2NiH12(C8O5)3的合成与磁性表征。该材料由Doublet Labs AI材料发现平台提出作为磁性候选材料，并由Hohman研究团队选择进行实验验证。该化合物通过溶剂热方法，以Fe(III)和Ni(II)盐与对苯二甲酸在DMF溶剂中制备，实验分别在有和没有HCl调控的条件下进行。此前从未有关于该框架的磁性数据报道，本文呈现的测量结果是其磁性的首次表征。磁学测量（1.8–400 K，≤ 5 T），经单独测量的空样品架背景校正后，显示出强烈减小的顺磁矩，并且在1.8 K以上未观察到长程磁有序或本征磁滞现象。利用孤立Fe(III)2Ni(II)(μ3-O)三聚体的精确108态模型，对磁化率和1.8、2及10 K下的磁化强度等温线进行联合拟合，得到

    arXiv:2612.14927v1 Announce Type: cross  Abstract: We report the synthesis and magnetic characterization of a mixed-metal Fe2Ni terephthalate metal-organic framework (MOF), Fe2NiH12(C8O5)3, that was proposed by the Doublet Labs AI materials-discovery platform as a magnetic candidate and selected by the Hohman group for experimental testing. The compound was prepared solvothermally from Fe(III) and Ni(II) salts and terephthalic acid in DMF, with and without HCl modulation. No magnetic data have previously been reported for this framework, and the measurements presented here are the first characterization of its magnetism. Magnetometry (1.8-400 K, $\leq$ 5 T), corrected for a separately measured empty-holder background, shows a strongly reduced paramagnetic moment and no long-range order or intrinsic hysteresis above 1.8 K. A joint fit of the susceptibility and of magnetization isotherms at 1.8, 2 and 10 K with an exact 108-state model of isolated Fe(III)2Ni(II)($\mu_3$-O) trimers gives 
    
[^91]: SG-GRPO：面向图形用户界面智能体的空间引导组相对策略优化

    SG-GRPO: Spatially Guided Group-Relative Policy Optimization for GUI Agents

    [https://arxiv.org/abs/2612.14921](https://arxiv.org/abs/2612.14921)

    SG-GRPO通过将目标边界框作为可验证的空间前缀来引导多样化采样并整形优势计算，解决了GUI智能体强化学习中因组内奖励差异不足而导致的相对优势消失问题。

    

    基于组的强化学习对于图形用户界面（GUI）智能体而言极具吸引力，因为它无需单独学习的评论家（critic）即可优化可验证的动作奖励。然而，在困难的GUI状态下，传统的全响应采样往往产生组内奖励变化不足的样本组，尽管生成成本高昂，却导致相对优势消失。我们提出了SG-GRPO（空间引导组相对策略优化），该方法利用目标边界框作为简短、可验证的空间前缀。其核心的空间前缀选择机制对候选前缀进行过采样，按空间效用对它们进行分层，并将完整生成预算分配给质量多样的子集。作为补充，冗余感知优势整形机制对反复占据相同空间模式的失败样本进行惩罚。同时提供了空间前缀接口和数据管道。

    arXiv:2612.14921v1 Announce Type: new  Abstract: Group-based reinforcement learning is attractive for graphical user interface (GUI) agents because it optimizes verifiable action rewards without a separately learned critic. However, on difficult GUI states, conventional full-response sampling often produces groups with insufficient reward variation, yielding vanishing relative advantages despite substantial generation cost. We introduce SG-GRPO, or \textbf{S}patially \textbf{G}uided \textbf{G}roup-\textbf{R}elative \textbf{P}olicy \textbf{O}ptimization, which exploits target bounding boxes as short, verifiable spatial prefixes. Its core Spatial Prefix Selection mechanism oversamples candidate prefixes, stratifies them by spatial utility, and allocates the full-completion budget to a quality-diverse subset. A complementary Redundancy-Aware Advantage Shaping mechanism penalizes unsuccessful samples that repeatedly occupy the same spatial modes. A spatial prefix interface and data pipelin
    
[^92]: UNTRACE：大语言模型推理轨迹中不确定性动态的可视化分析

    UNTRACE: Visual Analytics of Uncertainty Dynamics in LLM Reasoning Traces

    [https://arxiv.org/abs/2612.14917](https://arxiv.org/abs/2612.14917)

    UNTRACE提出了一个可视化分析框架，通过采样、分段并对齐多条推理链，结合token熵与跨链语义散度刻画步骤级不确定性，并定义了七种可检测的不确定性动态模式，揭示了不确定性在大语言模型推理过程中的演变规律。

    

    大语言模型越来越多地在透明度和可靠性至关重要的领域中支持决策制定。现有方法主要在输出层面或单个轨迹内刻画不确定性，对于不确定性如何在多条推理链内部及跨链演变缺乏深入洞察。本文提出了UNTRACE，一个用于研究生成推理轨迹中不确定性动态的可视化分析框架。针对每个问题，UNTRACE采样多条推理链，将其分割为步骤，并对齐跨链的语义相关步骤，结合token熵与跨链语义散度来刻画步骤级的预测不确定性和语义变异性。该框架引入了一个包含七种动态（涌现、累积、放大、分化、传播、坍缩和消解）的概念模型，并将其操作化为可检测的模式。通过协同的概览视图……（原文摘要在此处截断）

    arXiv:2612.14917v1 Announce Type: cross  Abstract: Large language models (LLMs) increasingly support decision-making in domains where transparency and reliability are critical. Existing approaches primarily characterise uncertainty at the output level or within individual traces, offering limited insight into how uncertainty evolves within and across multiple reasoning chains. This paper presents UNTRACE, a visual analytics framework for investigating uncertainty dynamics in generated reasoning traces. For each question, UNTRACE samples multiple reasoning chains, segments them into steps, and aligns semantically related steps across chains, combining token entropy and cross-chain semantic divergence to characterise step-level predictive uncertainty and semantic variability. It introduces a conceptual model of seven dynamics (emergence, accumulation, amplification, divergence, propagation, collapse, and resolution) and operationalises them as detectable patterns. Coordinated overview, t
    
[^93]: 扩展潜在宽度：用于非单调约束满足的动态宽度循环Transformer

    Scaling Latent Width: Dynamic-Width Looped Transformers for Non-Monotonic Constraint Satisfaction

    [https://arxiv.org/abs/2612.14915](https://arxiv.org/abs/2612.14915)

    该论文提出动态宽度循环块（DWLB），通过在共享权重下维护并协调K个空间隔离的并行假设槽，开辟了测试时计算的第三个正交扩展维度——潜在宽度，以解决非单调约束满足问题。

    

    在Transformer中扩展测试时计算的研究主要聚焦于两个轴：延长显式文本的思维链（CoT）轨迹，以及在循环Transformer中加深单轨潜在递归。我们研究了第三个正交轴——潜在宽度——提出了动态宽度循环块（DWLB）。这是一种在共享权重下演化K个空间隔离的并行假设槽 [B,K,L,D] 的架构，通过轻量级的跨槽注意力工作区对其进行协调，并通过Sparsemax在局部坍缩每个变量的预测。

    arXiv:2612.14915v1 Announce Type: new  Abstract: Scaling test-time computation in Transformers has focused on two primary axes: lengthening explicit textual Chain-of-Thought (CoT) trajectories and deepening single-track latent recurrence in Looped Transformers. We investigate an orthogonal third axis - latent width - via the Dynamic-Width Looped Block (DWLB), an architecture that evolves K spatially isolated parallel hypothesis slots [B,K,L,D] under shared weights, coordinates them through a lightweight cross-slot attention workspace, and collapses per-variable predictions locally via Sparsemax.
    
[^94]: 多事件场景中的目标条件空间音频推理

    Target-Conditioned Spatial Audio Reasoning in Multi-Event Scenes

    [https://arxiv.org/abs/2612.14905](https://arxiv.org/abs/2612.14905)

    该论文提出了TC-SpARQ双耳问答基准和SMOSS-Audio增强框架，通过事件条件空间编码器使大型音频-语言模型能够在多事件干扰场景中针对指定声音事件进行准确的空间推理。

    

    大型音频-语言模型（LALMs）在语义音频理解方面进展迅速，但在存在干扰的情况下，对所查询声音事件的空间属性进行推理仍然存在困难，尤其是在多事件双耳混合场景中。声学场景通常包含数量不定的干扰事件，使得全场景分解变得困难。因此，我们研究了目标条件空间音频推理任务，即模型在忽略竞争声源的同时，为指定事件提取空间证据。我们提出了TC-SpARQ（面向问题的目标条件空间音频推理），这是一个双耳问答基准，涵盖静态与动态空间推理、事件缺失查询以及保留干扰测试。我们进一步提出了SMOSS-Audio，它通过一个事件条件的空间编码器来增强大型音频-语言模型，该编码器将双耳线索与查询信息和混合证据相结合，以估计帧级别的活动状态、方位角、仰角和距离。

    arXiv:2612.14905v1 Announce Type: cross  Abstract: Large audio-language models (LALMs) have advanced rapidly in semantic audio understanding, but still struggle to reason about the spatial properties of queried sound events under interference, especially in multi-event binaural mixtures. Acoustic scenes often contain a variable number of interfering events, making full-scene decomposition difficult. We therefore study target-conditioned spatial audio reasoning, where a model extracts spatial evidence for a specified event while ignoring competing sources. We introduce TC-SpARQ (Target-Conditioned Spatial Audio Reasoning for Questions), a binaural question-answering benchmark covering static and dynamic spatial reasoning, absent-event queries, and held-out interference. We further propose SMOSS-Audio, which augments a LALM with an event-conditioned spatial encoder that combines binaural cues with query and mixture evidence to estimate frame-level activity, azimuth, elevation, and distan
    
[^95]: MT-RWM：用于四足运动策略样本高效训练的多地形机器人世界模型

    MT-RWM: A Multi-Terrain Robotic World Model for Sample-Efficient Training of Quadrupedal Locomotion Policies

    [https://arxiv.org/abs/2612.14899](https://arxiv.org/abs/2612.14899)

    提出了多地形机器人世界模型MT-RWM，通过地形几何编码器、动作查询主世界模型和局部校正器三个组件，准确预测多种地形下机器人的状态与足部接触，从而减少物理仿真交互并实现四足运动策略的样本高效训练。

    

    机器人世界模型可以减少训练四足运动策略所需的物理仿真器交互次数和时间。然而，由于接触动力学的多样性，在多种地形上学习准确的世界模型仍然具有挑战性。地形几何形状还会改变足部接触的时机，使得触地时关节速度的突变难以预测。为了应对这些挑战，本文提出了多地形机器人世界模型（MT-RWM）及相应的策略训练框架。MT-RWM由基于变分自编码器的地形几何编码器、基于动作查询的主世界模型（AQPWM）以及世界模型局部校正器（WMLC）组成。AQPWM通过因果Transformer编码器和动作查询解码器，将编码后的地形表示与近期的状态-动作历史相结合，用于预测机器人的下一状态、足部接触和地形潜变量。随后，WMLC对初始预测状态进行校正，以改善（摘要在此处被截断）……

    arXiv:2612.14899v1 Announce Type: cross  Abstract: Robotic world models can reduce the physics-simulator interactions and time required to train quadrupedal locomotion policies. However, learning accurate world models across diverse terrains remains challenging because of diverse contact dynamics. Terrain geometry also changes foot contact timing, making abrupt joint-velocity changes at touchdown difficult to predict. To address these challenges, this paper presents the Multi-Terrain Robotic World Model (MT-RWM) and an associated policy training framework. MT-RWM comprises a variational autoencoder-based terrain geometry encoder, the Action-Query-Based Primary World Model (AQPWM), and the World Model Local Corrector (WMLC). AQPWM combines encoded terrain representation with recent state-action history through a causal Transformer encoder and an action-query decoder to predict the next robot state, foot contacts, and terrain latent. WMLC then corrects the initial predicted state to impr
    
[^96]: DiscoAgent：基于大语言模型的智能体，通过发现情境将理论操作化于基于行为轨迹的学习分析

    DiscoAgent: LLM-Based Agents That Discover Context to Operationalize Theory in Trace-Based Learning Analytics

    [https://arxiv.org/abs/2612.14896](https://arxiv.org/abs/2612.14896)

    DiscoAgent是一个基于大语言模型的智能体框架，能够通过与学习环境交互并分析学习者轨迹来自动发现学习情境，进而将理论构念操作化为基于轨迹的指标，大幅减少对专家人工投入的依赖。

    

    基于行为轨迹的学习分析依赖于在特定学习情境中将理论构念操作化的指标。开发这种情境敏感的操作化方案需要大量专家投入，限制了其可扩展性。我们提出了DiscoAgent，一个基于大语言模型的智能体框架，用于从行为轨迹数据中对理论构念进行情境化和操作化。DiscoAgent首先通过与学习环境的用户界面交互并分析学习者轨迹来建立对学习环境的理解，然后为理论构念设计并实现基于轨迹的指标。我们在六个不同的学习情境中对DiscoAgent进行评估，评估内容包括情境理解能力以及指标的变异性、预测价值、构念相关性和证据保真度。我们还采访了十位专家，了解他们对DiscoAgent的看法以及对人机协作方式的偏好。我们发现DiscoAgent回答了92.6%的问题……

    arXiv:2612.14896v1 Announce Type: new  Abstract: Trace-based learning analytics relies on indicators that operationalize theoretical constructs within a specific learning context. Developing such context-sensitive operationalizations requires substantial expert effort, limiting their scalability. We introduce DiscoAgent, an LLM-based agentic framework for contextualizing and operationalizing theoretical constructs from trace data. DiscoAgent first builds an understanding of a learning environment by interacting with its user interface and analyzing learner traces, then specifies and implements trace-based indicators for the theoretical constructs. We evaluate DiscoAgent across six diverse learning contexts, assessing context understanding and indicator variability, predictive value, construct relevance, and evidence fidelity. We also interview ten experts about their perceptions of DiscoAgent and preferences for human--AI collaboration. We find that DiscoAgent answers 92.6% of question
    
[^97]: 再迈一步便见成效：基于上下文内自我引导的LLM强化学习轨迹塑形

    One More Step Makes a Difference: Trajectory Shaping via In-Context Self-Guidance for LLM Reinforcement Learning

    [https://arxiv.org/abs/2612.14890](https://arxiv.org/abs/2612.14890)

    TRACE通过让策略利用自身生成的草稿在上下文内进行自我引导来塑形训练轨迹，无需教师或参考解即可在GRPO全失败组场景下提供有效学习信号，从而在FrozenLake和BFCL v4等基准上显著提升最终成功率。

    

    我们提出了一种简单而有效的方法。当某个提示的所有采样轨迹都失败并获得相同奖励时，组相对策略优化（GRPO）会为每条轨迹分配零相对优势。在选定的训练轨迹上，策略利用自己生成的草稿来改进其动作，因此TRACE无需教师模型或参考解。GRPO使用完成轨迹的奖励，仅在策略实际执行的动作上进行训练。在FrozenLake的一次运行中，第150步附近TRACE约有25%的提示只产生失败轨迹，而GRPO为40%。即使计入草稿所花费的时间，经过一小时训练后，TRACE在FrozenLake验证集上的得分平均（五个随机种子）比GRPO高出9.2个百分点。在评估时，智能体以单次直接行动的方式执行。在该协议下，TRACE相比GRPO将最终成功率在FrozenLake上提升了12.8个百分点，在BFCL v4的四个分片上提升了7.5至12.5个百分点（原文摘要在此处截断）。

    arXiv:2612.14890v1 Announce Type: new  Abstract: We propose a simple and effective method. When all rollouts for a prompt fail and receive the same reward, Group Relative Policy Optimization (GRPO) assigns each trajectory zero relative advantage. On selected training trajectories, the policy uses its own drafts to refine its actions, so TRACE needs no teacher or reference solution. GRPO uses the reward from the completed trajectory to train the policy only on the actions it took. In one FrozenLake run, about 25% of prompts yielded only failed trajectories near step 150 under TRACE, compared with 40% under GRPO. Even accounting for the time spent drafting, TRACE scored 9.2 percentage points higher on FrozenLake validation after one hour of training, averaged over five seeds. At evaluation, the agent acts directly in a single pass. Under this protocol, TRACE improved final success rates over GRPO by 12.8 percentage points on FrozenLake, 7.5-12.5 across the four BFCL v4 splits, and 12.5-1
    
[^98]: 基于局部学习脉冲神经网络的联邦学习

    Federated Learning with Locally Learned Spiking Neural Networks

    [https://arxiv.org/abs/2612.14881](https://arxiv.org/abs/2612.14881)

    该论文提出了一种采用逐层局部学习脉冲神经网络的联邦学习框架，在避免全局反向传播高昂计算成本的同时，实现了适用于边缘设备的节能高效分布式模型训练。

    

    联邦学习（FL）能够在保持本地数据去中心化的前提下，实现跨分布式客户端的协作模型训练，因此对隐私敏感和资源受限的应用极具吸引力。然而，传统的联邦学习方法主要依赖基于反向传播的人工神经网络，这对边缘设备可能带来沉重的计算负担。脉冲神经网络通过稀疏的、事件驱动的神经元活动来处理信息，提供了一种节能高效的替代方案。但是，采用非反向传播的SNN学习算法通常难以获得高精度的模型；而另一方面，使用全局反向传播算法训练的SNN又会产生巨大的计算和运行成本。本文提出了一种采用逐层局部学习脉冲神经网络的联邦学习框架，其中客户端的模型训练在本地以逐层局部学习的方式进行。

    arXiv:2612.14881v1 Announce Type: new  Abstract: Federated learning (FL) enables collaborative model training across distributed clients while keeping local data decentralized, making it attractive for privacy-sensitive and resource-constrained applications. However, conventional FL approaches predominantly rely on backpropagation-based artificial neural networks, which can impose substantial computational requirements on edge devices. Spiking Neural Networks (SNNs) offer an energy-efficient alternative by processing information through sparse, event-driven neuronal activity. However, the use of non-backpropagation-based SNN learning algorithms does not typically result in models with high accuracy. On the other hand, employing SNNs trained using global backpropagation algorithms can incur substantial computational and operational costs. This paper presents a federated learning framework with layer-wise locally learned spiking neural networks, in which client-side model training is per
    
[^99]: 什么与如何：一种面向机器修订文本检测的内容-风格双视角框架

    What and How: A Content-Style Dual-View Framework for Machine-Revised Text Detection

    [https://arxiv.org/abs/2612.14875](https://arxiv.org/abs/2612.14875)

    提出内容-风格双视角框架（CSDF），联合利用“写了什么”的内容信息与“怎么写”的风格信息来检测机器修订文本，相比依赖似然或分布统计特征的现有方法，在跨领域、跨任务的分布偏移下具有更强的鲁棒性。

    

    大语言模型（LLM）的广泛使用导致机器修订文本——例如经过润色、扩写或改写的文本——在各个领域大量涌现，对信息的完整性与可信度构成了严重威胁。为此，研究者们开发了多种检测方法来区分人类撰写的文本（HWT）与机器修订文本（MRT）。然而，现有方法大多主要依赖基于似然或分布的统计特征来捕捉LLM指纹，使得检测器对表层词汇偏好和流畅性模式过度敏感。因此，这些模型在分布发生偏移时性能往往大幅下降，尤其是在迁移到新领域或新任务时。为解决这一问题，我们设计了一种新颖的内容-风格双视角框架（CSDF），联合利用内容（“写了什么”）和风格（“如何写作”）两种视角，从而实现更准确的（摘要在此处截断）

    arXiv:2612.14875v1 Announce Type: cross  Abstract: The widespread adoption of large language models (LLM) has led to a proliferation of machine-revised text-such as polished, expanded, or rewritten text-across diverse domains, posing serious threats to information integrity and credibility. In response, a variety of detection methods have been developed to differentiate between human-written text (HWT) and machine-revised text (MRT). However, most existing methods predominantly rely on likelihood- or distribution-based statistical features to capture LLM fingerprints, resulting in detectors that are overly sensitive to surface vocabulary preferences and fluency patterns. Consequently, these models often degrade substantially under distribution shifts, particularly when transferred to new domains or tasks. To address this issue, we design a novel Content-Style Dual-view Framework (CSDF) that jointly leverages Content ("what is written") and Style ("how it is written"), enabling more acc
    
[^100]: 从轨迹到技能：面向合作式多智能体强化学习高效探索的时间性技能复用

    From Trajectories to Skills: Temporal Skill Reuse for Efficient Exploration in Cooperative MARL

    [https://arxiv.org/abs/2612.14873](https://arxiv.org/abs/2612.14873)

    提出时间性技能复用（TSR）训练时框架，从在线轨迹中动态提取高价值联合动作片段作为时间性技能引导探索，无需额外高层策略且保持去中心化执行，从而提升合作式多智能体强化学习的探索效率。

    

    在合作式多智能体强化学习（MARL）中，有效的协调通常依赖于时间上延展的行为，然而传统探索方法仅在单步联合动作层面运行，无法显式复用有价值的多步序列。在本文中，我们提出了时间性技能复用，这是一个训练时框架，能够从在线轨迹中动态提取高价值的联合动作片段，并将其作为时间性技能加以复用以引导探索。与分层方法不同，TSR 不引入独立的高层策略，同时保留去中心化执行。具体而言，TSR 使用最大均值差异（MMD）目标训练一个辅助的多粒子状态价值网络，并通过位置感知的乐观评分启发式方法评估候选片段，将得分最高的片段保留在紧凑的技能库中。在训练过程中，存储的技能通过相对状态特征相似度被检索（原文摘要在此处截断）。

    arXiv:2612.14873v1 Announce Type: cross  Abstract: Effective coordination in cooperative multi-agent reinforcement learning (MARL) often depends on temporally extended behaviors, yet conventional exploration operates at single-step joint actions and fails to explicitly reuse valuable multi-step sequences. In this paper, we propose Temporal Skill Reuse (TSR), a training-time framework that dynamically extracts high-value joint-action fragments from online trajectories and reuses them as temporal skills to guide exploration. Unlike hierarchical methods, TSR introduces no separate high-level policy and preserves decentralized execution. Specifically, TSR trains an auxiliary multi-particle state-value network with a maximum mean discrepancy (MMD) objective to evaluate candidate fragments via a position-aware optimistic scoring heuristic, retaining the top-scoring fragments in a compact skill library. During training, stored skills are retrieved through relative state-feature similarity and
    
[^101]: 大语言模型的递归自我改进：一项元分析

    Recursive Self-Improvement of Large Language Models: A Meta-Analysis

    [https://arxiv.org/abs/2612.14864](https://arxiv.org/abs/2612.14864)

    该论文首次对大语言模型在可验证数学与编程基准上的权重更新式递归自我改进进行系统性元分析，通过对数几率比框架从数千条研究记录中量化此类自我提升循环所带来的性能增益幅度、变异性及其轨迹规律。

    

    大语言模型越来越多地在自身输出上进行训练：模型采样解题方案，由评分规则从中进行筛选，然后模型在筛选结果上进行训练，且该过程往往持续多轮。关于此类循环的研究各自报告了其模型、基准与轮次上的收益，因此这种变化的幅度、变异性及其相关因素仍然未知。我们对可验证的数学与编程基准上通过更新权重实现的递归自我改进进行了系统性综述与元分析。我们将递归定义为多轮的组合，并在一个理想化模型中证明，一轮筛选会使正确答案的对数几率发生恒定偏移，由此为跨轮次的轨迹提供了参考形状。每次变化都在相同题目上以循环前后模型之间的对数几率比来度量，并在题目级配对条件下推导出渐近方差。从3,452条独立检索记录中，一个包含1……（原文摘要在此处截断）

    arXiv:2612.14864v1 Announce Type: new  Abstract: Large language models are increasingly trained on their own outputs: a model samples solutions, a scoring rule selects among them, and the model is trained on the selection, often over several rounds. Studies of such loops report gains on their own models, benchmarks and numbers of rounds, so the size, variability and correlates of the change remain unknown. We present a systematic review and meta-analysis of weight-updating recursive self-improvement on verifiable mathematical and programming benchmarks. We define recursion as a composition of rounds and show, in an idealised model, that one round of filtering shifts the log odds of a correct answer by a constant, which yields reference shapes for trajectories across rounds. Each change is measured as a log odds ratio between the model before and after the loop on the same items, with an asymptotic variance derived under item-level pairing. From 3,452 unique search records, a frame of 1
    
[^102]: MoSMaVL：基于运动感知视觉-语言定位的运动目标分割

    MoSMaVL: Moving Object Segmentation via Motion-Aware Vision-Language Localization

    [https://arxiv.org/abs/2612.14860](https://arxiv.org/abs/2612.14860)

    该论文提出MoSMaVL框架，将运动目标分割分解为稀疏关键帧上由指令驱动的视觉-语言定位与全视频稠密掩码传播两个阶段，借助任务适配的视觉-语言模型摆脱对预定义类别的依赖，并有效避免对阴影、反射、水流等动态非目标模式的误分割。

    

    运动目标分割（MOS）旨在对相机传感器采集的视频序列中表现出可观测物理运动的目标进行分割。现有的基于运动或几何的方法能够捕捉时间上的变化，但往往缺乏目标级的语义约束，导致对阴影、反射、水流以及其他动态非目标模式产生误响应。尽管语义线索可以缓解这些错误，但传统的语义过滤通常依赖于预定义的类别集合。本文提出了MoSMaVL（通过运动感知视觉-语言定位实现运动目标分割），该框架将MOS分解为两个阶段：在稀疏关键帧上进行由指令驱动的运动目标定位，以及在整个视频上进行稠密掩码传播。一个经过任务适配的视觉-语言模型接收选定的关键帧，并预测运动目标的结构化定位信息，包括目标标识符、类别标签和归一化边界框……

    arXiv:2612.14860v1 Announce Type: cross  Abstract: Moving object segmentation (MOS) aims to segment objects that exhibit observable physical motion in video sequences captured by camera sensors. Existing motion- or geometry-based methods can capture temporal changes but often lack object-level semantic constraints, causing false responses to shadows, reflections, water flow, and other dynamic non-object patterns. Although semantic cues can mitigate these errors, conventional semantic filtering typically relies on predefined category sets. This paper presents MoSMaVL (moving object segmentation via motion-aware vision-language localization), a framework that decomposes MOS into instruction-conditioned moving-object localization on sparse key-frames and dense mask propagation over the full video. A task-adapted vision-language model receives selected key-frames and predicts structured localizations of moving objects, including object identifiers, category labels, and normalized bounding 
    
[^103]: 面向手术风险计算工具输入查询判定的信息抽取增强检索增强生成方法

    Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk Calculation Tools

    [https://arxiv.org/abs/2612.14857](https://arxiv.org/abs/2612.14857)

    该论文提出了一种由NER和大语言模型信息抽取所增强的两阶段检索增强生成（RAG）流水线，能够自动从电子病历中提取相关信息并判定手术风险计算器的输入查询，从而替代低效昂贵的人工操作。

    

    让临床医生手动从电子病历（EMR）中提取信息并决定手术风险计算器等系统的输入，既低效又昂贵，例如需要从多份EMR记录中提取相关信息，以决定是否为“高血压病史”或“吸烟史”输入“是”或“否”。大语言模型（LLM）的最新进展使得从EMR中进行上下文感知的相关信息抽取成为可能，但在缺乏任务特定微调的情况下性能并不理想。我们提出了一种新颖的流水线，采用基于命名实体识别（NER）和大语言模型提取相关信息所增强的检索增强生成（RAG），用于自动确定手术风险计算器的输入查询。所提出的方法由两个阶段组成，思路简单：第一阶段从特定文本中识别相关信息的范围，第二阶段进行最终决策判定。

    arXiv:2612.14857v1 Announce Type: new  Abstract: It is inefficient and expensive to have clinicians manually pull information from electronic medical records (EMRs) and decide the inputs for systems like surgical risk calculators, such as extracting relevant information from multiple EMR notes for deciding whether to input "yes" or "no" for "hypertension history" or "smoking history". Recent advances in large language models (LLMs) enable context aware extraction of relevant information from EMRs, but performance is suboptimal without task-specific fine-tuning. We propose a novel pipeline with retrieval-augmented generation (RAG) enhanced by related information extracted on the basis of named entity recognition (NER) and LLMs, for determining the input queries of surgical risk calculators automatically. The proposed methodology consists of two stages with a simple idea: the first stage identifies the scope of relevant information from a certain text, while the second stage makes decisi
    
[^104]: 对偶犹豫模糊集与直觉犹豫模糊集上的格运算与否定算子

    Lattice operations and negations on dual hesitant fuzzy sets and intuitionistic hesitant fuzzy sets

    [https://arxiv.org/abs/2612.14855](https://arxiv.org/abs/2612.14855)

    本文通过将对偶犹豫模糊集嵌入直觉犹豫模糊集这一更大的格结构中，解决了其常规运算不构成格的问题，从而在任意有界格上定义了与其约束相容的格运算与否定算子。

    

    对偶犹豫模糊集通过允许隶属度和非隶属度均取多个可能值，为表示不确定性提供了一种自然的模型。然而，在这些集合上通常定义的运算并不产生格结构，这限制了其代数处理方式，并可能在实际应用中导致不良行为。本文通过将对偶犹豫模糊集嵌入到一个更大的格——即直觉犹豫模糊集——中来解决这一问题。该方法使我们能够通过从扩展结构中取限制来定义对偶犹豫模糊集上的运算，从而确保所得运算定义良好并与原集合的定义约束相容。该构造建立在任意有界格之上，并与底层结构的区间格相关联。当限制到犹豫模糊情形时，它为不同的模糊模型提供了一个自然的研究框架……

    arXiv:2612.14855v1 Announce Type: new  Abstract: Dual hesitant fuzzy sets provide a natural model to represent uncertainty by allowing several possible values for both membership and non-membership degrees. However, the usual operations defined on these sets do not generate a lattice structure, which limits their algebraic treatment and may lead to undesirable behaviour in practical applications. In this paper, we address this problem by embedding dual hesitant fuzzy sets into a larger lattice, namely intuitionistic hesitant fuzzy sets. This approach allows us to define operations on dual hesitant fuzzy sets by restriction from the extended structure, ensuring that the resulting operations are well defined and compatible with their defining constraints. The construction is carried out over an arbitrary bounded lattice and is related to the lattice of intervals of the underlying structure. When restricted to the hesitant case, it provides a natural setting in which different fuzzy model
    
[^105]: 可监控性并非可移植性：关于运行时监控器复用的方向性证据

    Monitorability Is Not Portability: Directed Evidence for Runtime Monitor Reuse

    [https://arxiv.org/abs/2612.14846](https://arxiv.org/abs/2612.14846)

    该论文证明AI安全监控器无法随底层模型或环境的变化而可靠移植，并提出了SELECT TRUST框架，通过在少量标注样本上直接评估来决定何时可以安全复用监控器。

    

    当底层智能体发生变化时，不能假设AI安全监控器仍然可靠，即使升级到能力更强的模型也是如此。通过在多个语言模型和智能体环境上的实验，我们展示了先前可靠的监控器可能表现不比随机猜测更好，甚至可能把安全行为误判为有害行为，反之亦然。无论是更强的模型能力还是环境之间的相似性，都不能可靠地预测监控器复用能否成功。在实验中，直接在多达20个带标签样本上评估监控器的效果，优于更复杂的统计预测方法。我们提出了SELECT TRUST框架，用于判断何时存在足够证据支持复用监控器，同时在给定假设下控制错误信任的风险。我们进一步表明，检测有害行为与足够早地发现有害行为以便实施干预，是两个不同的挑战。

    arXiv:2612.14846v1 Announce Type: new  Abstract: AI safety monitors cannot be assumed to remain reliable when the underlying agent changes, even when upgrading to a more capable model. Across multiple language models and agent environments, we show that previously reliable monitors can perform no better than random guessing or even mistake safe behavior for harmful behavior and vice versa. Neither greater model capability nor similarity between environments reliably predicts successful monitor reuse.   In our experiments, directly evaluating monitors on up to 20 labeled examples outperforms more sophisticated statistical prediction methods. We introduce SELECT TRUST, a framework for determining when sufficient evidence exists to reuse a monitor while controlling the risk of misplaced trust under stated assumptions. We further show that detecting harmful behavior and detecting it early enough to enable intervention are distinct challenges.   For researchers, these findings call for sepa
    
[^106]: 建筑砖块模型的智能体设计

    Agentic Design of Architectural Brick Models

    [https://arxiv.org/abs/2612.14831](https://arxiv.org/abs/2612.14831)

    该论文提出了一种结合精选建造知识库与砖块抽象评分（BAS）的智能体设计方法，使AI智能体能够将建筑参考特征转化为可编辑的砖块组装模型，并支持设计师通过文本或图像反馈进行引导与修订。

    

    建筑砖块模型需要有选择性的抽象：标志性特征必须通过离散且相互连接的部件保持可识别性。曲线屋顶、柱廊和哥特式花窗需要不同的建造技术。我们提出了一种智能体设计方法，将参考特征、表现尺度与明确的建造知识相联系。一个精心策划的资源库将建造技术与形状原则、部件系列及验证条件关联起来。智能体可以解读参考资料、选择建造模式并生成可编辑的组装模型。设计师可以通过文本反馈或砖块风格的概念图像来引导智能体。砖块抽象评分（BAS）将轮廓、比例、加权建筑特征和感知相似性结合为可追溯的诊断依据，用于模型修订。一个包含100个主题系列的精选合集展示了该方法在单体建筑、结构地标、梯田式城市、天际线等方面的应用。（摘要原文在此处被截断）

    arXiv:2612.14831v1 Announce Type: new  Abstract: Architectural brick models require selective abstraction: characteristic features must remain recognizable through discrete, connected parts. Curved roofs, colonnades and Gothic tracery call for different construction techniques. We present an agentic design approach that connects reference features, representation scale, and explicit construction knowledge. A curated resource links techniques to shape principles, part families and verification conditions. Agents interpret references, select construction patterns and produce editable assemblies. Designers can guide them through textual feedback or brick-style concept images. The Brick Abstraction Score (BAS) combines silhouette, proportions, weighted architectural features, and perceptual similarity into a traceable diagnosis for revision. A curated collection of 100 subject families demonstrates the approach across individual buildings, structural landmarks, terraced cities, skylines, a
    
[^107]: AgentApp：通过协作式LLM智能体桥接个性化与集体模式进行移动应用使用预测

    AgentApp: Bridging Personalized and Collective Patterns for Mobile App Usage Prediction via Collaborative LLM Agents

    [https://arxiv.org/abs/2612.14827](https://arxiv.org/abs/2612.14827)

    AgentApp提出了一个云-用户多智能体框架，通过云端集体模式构建器与本地个性化记忆及自适应协作反思机制相结合，将集体行为模式与个人使用习惯融合，显著提升了移动应用使用预测的准确性。

    

    移动应用程序是日常服务的重要入口，因此准确的使用预测对于提升服务质量和响应能力至关重要。本文提出了AgentApp，这是一个云-用户多智能体框架，通过自适应协作桥接个性化模式与集体模式。具体而言，AgentApp在云端中心侧部署集体模式构建器，用于构建行为知识库并检索共享使用模式。在本地用户侧，个性化模式分析器维护个人习惯和意图的长短期记忆；应用使用预测器通过自适应整合集体与个性化洞察进行上下文感知推理；自适应协作反思器则负责完善知识库与个性化记忆，同时优化智能体间的协调。在两个真实世界数据集上的评估表明，AgentApp持续优于最先进的基线方法（摘要原文在此处截断）。

    arXiv:2612.14827v1 Announce Type: new  Abstract: Mobile applications serve as essential gateways to daily services, making accurate usage prediction critical for enhancing service quality and responsiveness. In this paper, we propose AgentApp, a center-user multi-agent framework that bridges personalized and collective patterns via adaptive collaboration. Specifically, AgentApp employs a collective pattern builder on the cloud center-side to construct a behavioral knowledge base and retrieve shared usage patterns. On the local user-side, a personalized pattern profiler maintains long- and short-term memories of individual habits and intent, an app usage predictor performs context-aware reasoning by adaptively integrating collective and personalized insights, and an adaptive collaboration reflector refines the knowledge base and personalized memories while optimizing agent coordination. Evaluated on two real-world datasets, AgentApp consistently outperforms state-of-the-art baselines, w
    
[^108]: LoRA Scope：用于LoRA搜索与评估的语义变化探测方法

    LoRA Scope: Semantic Change Probing for LoRA Search and Evaluation

    [https://arxiv.org/abs/2612.14821](https://arxiv.org/abs/2612.14821)

    提出LoRA Scope框架，通过探测LoRA在CLIP空间中引起的语义变化，结合LoUPE诊断提示词构建、LoUPE分数评估和LoCAL检索对齐三个组件，实现对LoRA适配器的理解、评估与检索。

    

    随着面向文本到图像扩散模型的LoRA适配器数量快速增长，仅凭缩略图和随附文档已经难以理解、评估和检索这些适配器。我们提出LoRA Scope框架，该框架通过LoRA所改变的内容来表征每个LoRA：即基础模型与LoRA适配后生成结果之间的CLIP空间差异。该框架通过诊断提示词和生成图像连接三个互补组件：LoUPE（通过提示探索理解LoRA）利用大语言模型（LLM）引导的探索和视觉语言模型（VLM）引导的细化，构建针对特定适配器的诊断提示词；LoUPE分数衡量LoRA所引发变化的稳定性、精确性和强度，并与人类判断高度相关；LoCAL（LoRA CLIP对齐器）通过学习的查询适配器，将LoRA权重表示与这些诊断提示词及LoRA生成图像的CLIP嵌入进行对齐，从而在无需查询时扩散生成的情况下，实现文本到LoRA以及图像到LoRA的检索。

    arXiv:2612.14821v1 Announce Type: new  Abstract: The rapid growth of LoRA adapters for text-to-image diffusion models has made them difficult to understand, evaluate, and search beyond thumbnails and accompanying documentation. We introduce LoRA Scope, a framework that represents each LoRA by what it changes: the CLIP-space difference between matched base and LoRA-adapted generations. It connects three complementary components via diagnostic prompts and generated images. LoUPE (LoRA Understanding through Prompt Exploration) constructs adapter-specific diagnostic prompts using LLM-guided exploration and VLM-guided refinement; the LoUPE Score measures the stability, precision, and strength of the induced changes and correlates with human judgments; and LoCAL (LoRA CLIP Aligner) aligns LoRA weight representations with CLIP embeddings of these prompts and LoRA-generated images through learned query adapters, enabling both text- and image-to-LoRA retrieval without query-time diffusion gener
    
[^109]: 分布偏移下无限维策略类的策略学习：在消费者信贷分配中的应用

    Policy Learning under Distribution Shift with Infinite-Dimensional Policy Classes: An Application to Consumer Credit Allocation

    [https://arxiv.org/abs/2612.14820](https://arxiv.org/abs/2612.14820)

    该论文提出了一种惩罚化分布鲁棒程序（PDRP），通过KL模糊集构建最坏情况目标并采用嵌套有限复杂度筛进行近似，实现了在潜在无限维策略类上的离线策略学习，以应对分布偏移下消费者信贷分配中的策略复杂度选择难题。

    

    大型科技平台日益将消费者信贷作为运营杠杆，通过分配个性化信用额度来刺激消费，同时控制违约风险。然而，从历史数据中学习到的策略容易受到由消费者特征和市场条件变化所驱动的分布偏移的影响。这种偏移可能会放大策略近似的后果，从而使策略复杂度的选择变得复杂，而更丰富的策略类又会引入额外的估计和选择不确定性。我们开发了一种惩罚化分布鲁棒程序（PDRP），用于在潜在无限维的策略类上进行离线策略学习。我们利用Kullback-Leibler模糊集及其易于处理的对偶表示来构建最坏情况目标函数，通过嵌套的有限复杂度筛来近似目标策略类，并采用惩罚化的保留集选择方法。我们刻画了对抗性重加权如何放大策略近似……（原文摘要在此处截断）

    arXiv:2612.14820v1 Announce Type: new  Abstract: BigTech platforms increasingly use consumer credit as an operational lever, assigning individualized credit limits to stimulate spending while controlling default risk. However, policies learned from historical data are vulnerable to distribution shifts driven by changes in consumer characteristics and market conditions. Such shifts complicate policy-complexity selection by potentially magnifying the consequences of policy approximation, while richer classes introduce additional estimation and selection uncertainty. We develop a penalized distributionally robust procedure (PDRP) for offline policy learning over a potentially infinite-dimensional policy class. We formulate a worst-case objective using a Kullback-Leibler ambiguity set and its tractable dual representation, approximating the target class through nested finite-complexity sieves with penalized holdout selection. We characterize how adversarial reweighting can magnify the cons
    
[^110]: 基于大语言模型标注标签训练紧凑编码器以核查财务报告中的信息披露

    Towards Training Compact Encoders on Large Language Model Annotated Labels to Check Disclosures in Financial Reports

    [https://arxiv.org/abs/2612.14819](https://arxiv.org/abs/2612.14819)

    该论文提出一个流程，离线利用大语言模型从德国商法典生成646项披露义务核查清单并标注超过2万个报告要素数据，进而训练紧凑句子编码器在推理阶段无需任何LLM调用即可自动核查财务报告的披露合规性。

    

    当审计师审查德国年度财务报表的附注时，他们需要对照报告文本核查《商法典》（HGB）规定的每项法定披露义务。我们描述了一个流程：离线使用大语言模型（LLM）来编写义务清单并标注哪些报告要素满足哪些义务，然后训练一个紧凑的句子编码器，在推理时完成匹配而无需任何LLM调用。我们从HGB第三册出发，通过LLM生成、验证和跨模型审查，导出了一个包含646项的核查清单。随后，GPT-4.1对从65,221个解析的Bundesanzeiger段落和表格中提取的23,225个要素，针对101项与附注相关的义务进行标注，并将完全（强）匹配与部分（弱）匹配区分开来。在这些数据上，我们在统一协议下比较了十个多语言编码器。未经微调的编码器表现甚至不如对五个最常见义务进行常数预测。使用GPT-2解码器的TSDAE预训练提升……

    arXiv:2612.14819v1 Announce Type: cross  Abstract: When auditors review the notes to a German annual financial statement, they check each statutory disclosure duty of the Commercial Code (HGB) against the text of the report. We describe a pipeline that uses large language models (LLMs) offline, to write the list of duties and to label which report elements satisfy which duty, and then trains a compact sentence encoder that does the matching at inference time without any LLM calls. From the third book of the HGB we derive a 646-item checklist through LLM generation, validation and cross-model review. GPT-4.1 then labels 23,225 elements from 65,221 parsed Bundesanzeiger paragraphs and tables against the 101 notes-related duties, separating complete (strong) from partial (weak) matches. On this data we compare ten multilingual encoders under a common protocol. Untuned encoders do worse than a constant prediction of the five most frequent duties. TSDAE pretraining with a GPT-2 decoder rais
    
[^111]: LLM研究发现的“保质期”

    The Shelf Life of LLM Findings

    [https://arxiv.org/abs/2612.14811](https://arxiv.org/abs/2612.14811)

    本研究对来自八家开发商的20个LLM模型的50项已发表实证发现进行了纵向重新评估，发现其中44%的结论已失效、34%已减弱，揭示了LLM实证研究结论会随模型快速迭代而过时的现象。

    

    arXiv:2612.14811v1 公告类型：新 摘要：关于大语言模型（LLM）的已发表研究发现影响着相关研究、部署决策以及公众对LLM能力的认知。实证LLM研究通常专注于刻画特定的失效模式，以跟踪模型的能力、风险和偏见，但随着新一代模型的发布，这些研究很少对其结论进行后续追踪验证。在本工作中，我们对2024年7月至2026年9月期间发布的、来自八家开发商的20个模型相关的50项研究发现进行了纵向重新评估。我们实施了针对各论文的特定测试，检验结果与原始结果的可复现性，并测量每项参考效应在模型迭代发布后还保留多少。我们对各种类型的LLM实证声明进行了标准化的重新评估，从而能够绘制出这些发现在连续模型发布过程中的持久性图谱。在50项发现中，22项（44%）已失效，17项（34%）已减弱，8项（16%）仍然成立，3项（6%）反而有所增强。

    arXiv:2612.14811v1 Announce Type: new  Abstract: Published findings about large language models (LLMs) shape research, deployment decisions, and public perception about LLM capabilities. Empirical LLM research has often focused on characterizing specific failure modes to track capabilities, risks, and biases, but these studies rarely follow up on such claims as new model generations are released. In this work, we present a longitudinal re-evaluation of 50 findings across 20 models from eight developers, released between July 2024 and September 2026. We implement paper-specific tests, check reproduction against original results, and measure how much of each reference effect remains across model releases. We standardize the re-evaluation of empirical claims about LLMs across a variety of claim types, allowing us to map their persistence over successive model releases. Of the 50 findings, 22 (44%) have expired, 17 (34%) have weakened, eight (16%) persist, and three (6%) have strengthened.
    
[^112]: 定位与编辑图Transformer中的事实关联

    Locating and Editing Factual Associations in Graph Transformers

    [https://arxiv.org/abs/2612.14774](https://arxiv.org/abs/2612.14774)

    本文提出首个面向图Transformer的知识编辑框架，通过因果中介分析定位负责事实关联检索的模块与层，从而实现对图模型事实知识的精准、低成本更新。

    

    图Transformer在复杂图学习任务中取得了最先进的性能，但其参数中编码的事实知识在训练完成后保持静态。更新这些知识以纠正错误或纳入新数据至关重要，然而传统解决方案——完全重训练和朴素微调——要么计算成本过高，要么容易出现严重的灾难性遗忘。尽管知识编辑已使大语言模型能够实现精准、低成本的更新，但由于图固有的非欧几里得拓扑结构和复杂的关系依赖性，其在图结构数据上的适配仍未被探索。在这项工作中，我们通过引入首个专为图Transformer定制的知识编辑框架来弥合这一差距。我们首先进行因果中介分析，识别出因果上负责检索事实关联的特定模块和层。在这些机制性洞察的指导下……

    arXiv:2612.14774v1 Announce Type: new  Abstract: Graph Transformers have achieved state-of-the-art performance in complex graph learning, yet the factual knowledge encoded within their parameters remains static post-training. Updating this knowledge to correct errors or incorporate new data is essential, but conventional solution--full retraining and naive fine-tuning--are either computationally prohibitive or prone to severe catastrophic forgetting. Although knowledge editing has enabled surgical, low-cost updates in large language models, its adaptation to graph-structured data remains unexplored due to the non-Euclidean topology and complex relational dependencies inherent to graphs. In this work, we bridge this gap by introducing the first knowledge editing framework tailored for Graph Transformers. We begin with a causal mediation analysis that identifies the specific modules and layers causally responsible for retrieving factual associations. Guided by these mechanistic insights,
    
[^113]: A2SI：设计智能体到软件的接口

    A2SI: Designing Agent-to-Software Interfaces

    [https://arxiv.org/abs/2612.14773](https://arxiv.org/abs/2612.14773)

    该论文提出A2SI智能体-软件接口框架，通过要求应用提供四项语义义务（类型化操作、规范目标、风险层级、实时会话绑定）并配合统一契约运行时实现跨轮次的安全准入控制，在TheAgentCompany基准上性能超越原始脚本方式。

    

    工具协议规范了调用语法，然而安全执行还需要普通回复所缺失的应用语义，例如一次超时的写入是否仍在执行中、是否突破了风险层级、或者是否遗漏了未保存的桌面编辑与选择。只有应用程序本身才能定义权威的提交证据、规范的资源标识以及实时会话语义，而共享运行时则需保留意图标识并在多轮之间强制执行准入控制。我们提出了A2SI，它已在六个应用程序中部署而无需修改上游代码。每个提供者需履行四项义务（类型化操作、带归因回读的规范目标、风险层级以及实时会话绑定），统一的契约运行时则强制实施SQLite WAL账本、分级任务授权与投影句柄。在TheAgentCompany基准测试上，纯A2SI的表现优于原始脚本方式（不含7个受cookie影响的Plane任务：3次重复 +0.101、5次重复 +0.088、零上限 +0.091至+0.116；本地BF16 Qwen3.8……

    arXiv:2612.14773v1 Announce Type: new  Abstract: Tool protocols standardize invocation syntax, yet safe execution requires application semantics absent from ordinary replies, including whether a timed-out write is in flight, breaches a risk tier, or misses unsaved desktop edits and selections. Only the application defines authoritative commit evidence, canonical resource identity, and live-session semantics, while a shared runtime preserves intent identity and enforces admission across turns. We present A2SI, deployed across six applications without upstream edits. Each Provider supplies four obligations (typed operations, canonical targets with attributed readback, risk tiers, and live-session bindings), and a unified Contract Runtime (A2SI_UNIFIED) enforces a SQLite WAL ledger, tiered TaskGrant, and Projection Handles.   On TheAgentCompany, bare A2SI outperforms raw scripting (excl. 7 cookie-affected Plane tasks: 3-rep +0.101, 5-rep +0.088, zero-cap +0.091--+0.116; local BF16 Qwen3.8
    
[^114]: 基于离散化与依赖提取的数据驱动诊断模型学习

    Data-Driven Diagnosis Model Learning through Discretization and Dependency Extraction

    [https://arxiv.org/abs/2612.14756](https://arxiv.org/abs/2612.14756)

    提出DeepAutoDiag集成方法，通过序列离散化、异常检测与组件依赖提取，从时间序列数据中自动学习诊断模型，以面向拓扑的序列状态表示和直接学到的依赖关系取代专家手工构建与启发式映射。

    

    基于模型的诊断旨在识别系统异常行为背后的根本原因，这需要运行时的观测数据以及具有表达能力的系统表示。然而，这些系统表示通常由领域专家构建，使得其构建与维护非常耗费资源。与此同时，信息物理系统持续产生的时间序列数据在诊断模型学习方面却在很大程度上未被充分利用。因此，如何从这些数据中自动推导诊断模型仍然是一个悬而未决的挑战。为了解决这一空白，我们提出了DeepAutoDiag，这是一种集成方法，将序列离散化、异常检测与组件依赖提取相结合。在先前工作的基础上，DeepAutoDiag引入了面向拓扑的序列状态表示，并用直接从离散化模型中学习得到的依赖关系取代了启发式的组件映射。借助TimeSHAP等可解释性方法……（摘要原文在此处截断）

    arXiv:2612.14756v1 Announce Type: cross  Abstract: Model-based diagnosis identifies the underlying causes of abnormal system behavior and requires operational observations and an expressive system representation. However, these representations are typically constructed by domain experts, making their construction and maintenance resource-intensive. Meanwhile, cyber-physical systems continuously generate time-series data that remain largely underutilized for diagnosis model learning. Automatically deriving diagnosis models from these data therefore remains an open challenge.   To address this gap, we introduce DeepAutoDiag, an integrated methodology combining sequential discretization, anomaly detection, and component dependency extraction. Building on previous work, DeepAutoDiag introduces topology-oriented sequential state representations and replaces heuristic component mappings with dependencies learned directly from discretization models. Explainability methods, such as TimeSHAP, i
    
[^115]: 通过谱感知可行流形学习弥合物理信息神经网络中的表示与优化鸿沟

    Bridging Representation and Optimization in Physics-Informed Neural Networks via Spectrum-Aware Feasible Manifold Learning

    [https://arxiv.org/abs/2612.14753](https://arxiv.org/abs/2612.14753)

    本文提出了一种即插即用的谱感知可行流形学习（SFML）框架，通过解决表示与优化之间的失配问题，显著提升了物理信息神经网络在求解具有多尺度振荡结构的偏微分方程时的性能。

    

    物理信息神经网络（PINNs）在求解偏微分方程（PDEs）方面取得了显著进展。然而，由于其解具有复杂的多尺度振荡结构，PINNs在反应扩散方程和波动主导方程等具有挑战性的问题上的性能仍然受限。现有方法主要通过增强网络捕获多尺度频率分量的能力来改进谱表示。然而，在软约束训练下，更强的表示能力并不一定能转化为更高的预测精度，甚至可能导致性能下降。我们将这一缺陷归因于表示-优化失配，其源于：1）有限的谱信息整合和 2）严重的优化冲突。为应对这些挑战，我们提出了一种新颖的即插即用谱感知可行流形学习（SFML）框架，该框架集成了一个骨干……（摘要原文在此处截断）

    arXiv:2612.14753v1 Announce Type: cross  Abstract: Physics-Informed Neural Networks (PINNs) have achieved remarkable progress in solving partial differential equations (PDEs). However, their performance on challenging problems such as reaction-diffusion and wave-dominated equations remains limited due to the complex multiscale oscillatory structures of their solutions. Existing approaches mainly improve spectral representation by enhancing the network's ability to capture multiscale frequency components. Nevertheless, under soft-constraint training, stronger representational capacity does not necessarily translate into higher prediction accuracy and may even degrade performance. We attribute this drawback to a representation-optimization mismatch, arising from 1) limited spectral information integration and 2) severe optimization conflicts. To address these challenges, we propose a novel plug-and-play Spectrum-Aware Feasible Manifold Learning (SFML) framework, which integrates a Backbo
    
[^116]: 从软件工程师到氛围程序员：大语言模型如何重新定义计算机编程

    From Software Engineer to Vibe Coder: How LLMs are Redefining Computer Programming

    [https://arxiv.org/abs/2612.14747](https://arxiv.org/abs/2612.14747)

    本文提出多模态大语言模型编程代理引发了程序员角色的本质性转变，并建立了以认知科学为基础的认知软件工程框架，以应对氛围编程带来的安全性、可维护性与问责制等新挑战。

    

    这篇观点性文章针对多模态大语言模型（MLLM）编程代理的出现，重新审视了计算机编程的定义。以往对程序员的定义强调分析推理、模式识别和逻辑理解，这些定义塑造了软件工程师的教育方式以及团队的工作组织方式。软件工程领域早期的变革，例如从机器代码到高级语言的转变，改变了被重视的技能类型，但并未取代程序的人类作者地位。我们认为，MLLM编程代理的差异在于本质而不仅仅是程度，而“氛围编程”的兴起使这一差异清晰可见。氛围编程带来了关于安全性、可维护性和问责制的新担忧。我们提出了认知软件工程框架，通过将AI编程工具根植于认知科学，提供了一个新颖的研究议程。（原文摘要在此处截断）

    arXiv:2612.14747v1 Announce Type: cross  Abstract: This perspective article reframes computer programming in response to multi-modal large language model (MLLM) coding agents. Past definitions of the programmer emphasized analytical reasoning, pattern recognition, and logical understanding, and these definitions shaped how software engineers are educated and how teams organize their work. Earlier shifts in software engineering, such as the move from machine code to high-level languages, changed which skills were valued, but they did not displace the human author of the program. We argue that MLLM coding agents are different in kind, not only in degree, and that the rise of vibe coding makes this difference clearly visible. Vibe coding has introduced new concerns about security, maintainability, and accountability. We propose the Cognitive Software Engineering (CogSE) framework that provides a novel research agenda by grounding AI coding tools in cognitive science. The concrete contribu
    
[^117]: 通过成本感知的多任务同行预测机制治理AI智能体集群

    Governing AI Agent Swarms via Cost-Aware Multi-Task Peer Prediction

    [https://arxiv.org/abs/2612.14735](https://arxiv.org/abs/2612.14735)

    本论文首次实证研究了基于多任务同行预测的支付机制在治理AI智能体集群中的效果，发现其相比简单的原始一致性或固定支付并无明显准确性优势，且大额奖励会导致智能体系统性地合并不同答案。

    

    治理大规模AI智能体集群需要在不逐一验证每个答案的情况下奖励有用的计算。多任务同行预测提供了一条可行路径，即根据智能体在不同任务间答案之间的关系向其支付报酬。据我们所知，本工作首次对控制者在这种支付机制下选择模型提供商提供的LLM推理设置进行了实证研究。我们建模了一个博弈，其中智能体的效用等于奖励乘以同行得分再减去token成本，并评估了六个模型。一项五次运行的在线比较实验发现，该方法与原始一致性支付或固定支付相比没有明显的准确性优势。在对称信号模型中，大额奖励会维持最大努力均衡，在这种均衡状态下，智能体会系统性地合并彼此不同的答案。

    arXiv:2612.14735v1 Announce Type: cross  Abstract: Governing large AI swarms requires rewarding useful computation without verifying every answer. Multi-task peer prediction offers a route by paying agents from relationships among answers across tasks. To our knowledge, we provide the first empirical study of controllers choosing provider-supplied LLM reasoning settings under these payments. We model a game where utility is reward times peer score minus token cost and evaluate six models. A five-run online comparison finds no clear accuracy advantage over raw-agreement or flat payments. In a symmetric signal model, large rewards sustain maximum-effort equilibria in which agents systematically merge distinct answers.
    
[^118]: 可编辑性图引导形变用于4D高斯头像风格化

    Editability Map-Guided Morphing for 4D Gaussian Head Avatar Stylization

    [https://arxiv.org/abs/2612.14733](https://arxiv.org/abs/2612.14733)

    该论文提出可编辑性图引导形变方法，利用风格化正面图像与带纹理网格构建一致的3D目标监督，并通过逐高斯可编辑性图分别加权目标几何、目标外观与源保持，在保持身份、面部运动和可动画性的前提下实现4D高斯头像的风格化。

    

    将可动画的4D高斯头像转换为目标风格，需要在保持源头像身份和面部运动的同时修改其外观和几何形状。现有方法使用扩散模型编辑后的渲染图像作为监督，当风格化需要对源头像的面部比例、整体头部形状和轮廓进行协调一致的修改时，这些方法会遇到困难。造成这一困难的原因在于，编辑后的视图仅提供特定视角的目标，而非优化之前一致的3D目标形状。我们提出可编辑性图引导形变方法，该方法从一张风格化的正面图像和一个对应的带纹理网格构建目标监督。图像捕捉精细的外观细节，而网格提供显式的几何参考和一致的多视角监督。逐高斯的可编辑性图分别对目标几何、目标外观和源保持进行加权。我们构建了一个保持可动画性的目标函数（摘要在此处截断）

    arXiv:2612.14733v1 Announce Type: cross  Abstract: Transforming animatable 4D Gaussian head avatars into target styles requires modifying appearance and geometry while preserving the source identity and facial motion. Existing methods using diffusion-edited renderings as supervision struggle when stylization requires coordinated changes to the source avatar's facial proportions, overall head shape, and silhouette. This difficulty arises because the edited views provide view-specific targets instead of a consistent 3D target shape before optimization. We propose Editability Map-Guided Morphing, which constructs target supervision from a stylized frontal image and a corresponding textured mesh. The image captures detailed appearance, while the mesh provides an explicit geometric reference and consistent multi-view supervision. Per-Gaussian editability maps separately weight target geometry, target appearance, and source preservation. We formulate an animatability-preserving objective tha
    
[^119]: 重新思考轻量级3D医学图像分割中的模型容量

    Rethinking Capacity in Lightweight 3D Medical Image Segmentation

    [https://arxiv.org/abs/2612.14732](https://arxiv.org/abs/2612.14732)

    提出MemoryPSI框架，通过参数与知识解耦，将可复用结构知识存入固定大小的持久状态并冻结使用，使轻量级3D医学图像分割在大幅节省计算与显存的同时达到最先进精度。

    

    轻量级3D医学图像分割的进展主要来自架构压缩。我们探索了容量的一个互补维度：可复用的结构知识应存储于何处以及如何被利用。我们提出MemoryPSI，一个内存引导的先验状态集成框架，通过参数—知识解耦来重新思考容量问题。一个紧凑的网络负责提取患者特异性证据，而一个固定大小的持久结构状态在训练期间通过可靠性感知的、非梯度方式整合累积可复用的表示，并在推理阶段保持冻结。基于证据条件化的检索机制构建患者自适应的结构先验，而结构引导的有界校正则调节这些先验对当前语义特征的影响。在四个3D医学分割基准上，MemoryPSI在轻量级模型中取得了最先进的准确率，同时大幅节省了计算量、GPU显存与推理开销。

    arXiv:2612.14732v1 Announce Type: cross  Abstract: Lightweight 3D medical image segmentation has largely advanced through architectural compression. We explore a complementary dimension of capacity: where reusable structural knowledge is maintained and how it is utilized. We propose MemoryPSI, a Memory-guided Prior-State Integration framework that rethinks capacity through parameter--knowledge decoupling. A compact network extracts patient-specific evidence, while a fixed-size persistent structural state accumulates reusable representations through reliability-aware, non-gradient consolidation during training and remains frozen at inference. Evidence-conditioned retrieval constructs patient-adaptive structural priors, and structure-guided bounded correction regulates their influence on current semantic features. Across four 3D medical segmentation benchmarks, MemoryPSI achieves state-of-the-art accuracy among lightweight models with substantial savings in computation, GPU memory, and i
    
[^120]: 思维验证：利用中间思维实现无监督的LLM输出验证

    Verification of Thoughts: Leveraging Intermediate Thoughts for Unsupervised LLM Output Verification

    [https://arxiv.org/abs/2612.14731](https://arxiv.org/abs/2612.14731)

    该论文提出了一种利用LLM自身推理过程中的中间思维步骤（如思维链）来无监督、可扩展且可解释地自动验证LLM输出事实正确性的评估框架。

    

    验证大语言模型（LLM）生成答案的事实准确性仍然具有挑战性，尤其是对于那些涉及对结构化数据进行多步推理且包含隐含假设的复杂问题。现有方法通常依赖真实答案，或者无法扩展到大表格。我们提出了一种无监督、可扩展且自动化的评估框架，通过利用LLM自身的推理步骤（例如思维链，即模型为得出最终答案所遵循的中间步骤）来评估事实正确性。这些步骤引导评估答案是否被逻辑地推导出来并建立在数据基础之上。我们的方法优于现有基线，为数据丰富任务中的LLM输出验证提供了一种可扩展、可解释且无监督的解决方案。

    arXiv:2612.14731v1 Announce Type: new  Abstract: Verifying the factual accuracy of LLM-generated answers, particularly for complex questions involving multistep reasoning over structured data with implicit assumptions, remains challenging. Existing methods often rely on ground truth answers or do not scale to large tables. We propose an unsupervised, scalable, and automated evaluation framework that assesses factual correctness by using LLM's own reasoning steps, e.g., Chain of Thought, which consists of intermediate steps the model follows to reach its final answer. These steps guide the evaluation of whether the answer is logically derived and grounded in the data. Our approach outperforms existing baselines, offering a scalable, interpretable, and unsupervised solution to validate LLM outputs in data-rich tasks.
    
[^121]: 克隆不变博弈论AI评估的有限样本极限

    Finite-Sample Limits of Clone-Invariant Game-Theoretic AI Evaluation

    [https://arxiv.org/abs/2612.14727](https://arxiv.org/abs/2612.14727)

    该论文证明博弈论AI评估方法（如偏差评分）在完全信息下的精确克隆不变性并不能保证有限样本噪声下的统计鲁棒性，并通过理论下界与Chatbot Arena真实数据的实验揭示了其可被别名划分操纵的脆弱性。

    

    偏差评分以及通过亲和熵进行的均衡选择等博弈论评估方法，已被提出作为易被操纵的Elo和Bradley-Terry排行榜的克隆不变替代方案。我们证明，完全信息下的精确克隆不变性并不意味着有限样本噪声下的统计克隆鲁棒性。在理论上，即使是在具有唯一极小极大策略的对称二人零和博弈上，均衡评分也不满足一致连续性，这意味着即使仅针对三个固定模型，也不存在一致收敛的点估计；并且在独立同分布的成对比较下，任何试图区分带噪克隆模型与真实挑战模型的点估计器都面临信息论层面的样本量下界。在实证方面，将Chatbot Arena 55k上排名第二的模型的真实对战日志划分为互不相交的别名（不引入任何合成噪声），在多达98.5%的试验中翻转了偏差评分的结果，而Bradley-Terry虚拟（原文截断）……

    arXiv:2612.14727v1 Announce Type: cross  Abstract: Game-theoretic evaluation methods such as Deviation Ratings and equilibrium selection via Affinity Entropy have been proposed as clone-invariant alternatives to manipulation-prone Elo and Bradley-Terry leaderboards. We show that exact clone invariance under complete information does not imply statistical clone robustness under finite-sample noise. Theoretically, even on symmetric two-player zero-sum games with a unique minimax strategy, equilibrium ratings fail uniform continuity, ruling out uniformly consistent point estimation even for three fixed models, and any point estimator distinguishing noisy clones from a genuine challenger under i.i.d. pairwise comparisons faces an information-theoretic sample-size lower bound. Empirically, partitioning the real battle logs of the rank-2 model on Chatbot Arena 55k into disjoint aliases without synthetic noise flips Deviation Ratings in up to 98.5% of trials while leaving Bradley-Terry virtua
    
[^122]: 共同观察、更深入理解、更智能驾驶：面向协同自动驾驶的视觉-语言推理与规划基准

    See Together, Understand Better, Drive Smarter: A Vision-Language Reasoning and Planning Benchmark for Cooperative Autonomous Driving

    [https://arxiv.org/abs/2612.14725](https://arxiv.org/abs/2612.14725)

    该论文提出了首个面向车-基础设施协同自动驾驶的视觉-语言推理与规划基准CoVL-Bench（包含1万+场景描述和16.4万问答对），并在此基础上开发了融合跨视角定位与自适应交互建模的端到端运动规划框架CoVL-Drive。

    

    多模态大语言模型（MLLMs）为单车智能开辟了新的前沿，但其在车-基础设施协同方面的潜力仍然明显未被开发。这一差距的核心在于缺乏一个针对跨视角理解与轨迹生成这一耦合需求而量身定制的严格基准。为此，我们提出了CoVL-Bench，这是首个面向协同驾驶的视觉-语言推理与规划基准。具体而言，我们开发了一个人在回路（human-in-the-loop）的处理流程，用于异构视角的对齐、丰富、标注与验证，构建了包含超过1万个特定视角场景描述和16.4万个问答对的CoVL-QA数据集。在此基础上，我们提出了CoVL-Drive，一个开放式场景理解与端到端运动规划框架，该框架引入了跨视角定位（CVG）以实现空间上有效的对应关系，并结合自适应交互建模（AIM）进行联合……（原文摘要在此处截断）

    arXiv:2612.14725v1 Announce Type: new  Abstract: Multimodal Large Language Models (MLLMs) have opened a new frontier for individual-vehicle intelligence, yet their potential in vehicle-infrastructure cooperation remains conspicuously untapped. At the core of this gap lies the absence of a rigorous benchmark tailored for the coupled demand of cross-view understanding and trajectory generation. To this end, we introduce CoVL-Bench, the first vision-language reasoning and planning benchmark for cooperative driving. Specifically, a human-in-the-loop pipeline is developed for heterogeneous-view alignment, enrichment, annotation and verification, resulting in CoVL-QA dataset with more than 10K viewpoint-specific scene description and 164K Q&A pairs. On the top of it, we propose CoVL-Drive, an open-ended scene comprehension and end-to-end motion planning framework that incorporates cross-view grounding (CVG) for spatially-valid correspondence with adaptive interaction modeling (AIM) for joint
    
[^123]: 游客对混合人机徒步导览的接受度

    Visitor Acceptance of a Hybrid Human-AI Walking Tour

    [https://arxiv.org/abs/2612.14714](https://arxiv.org/abs/2612.14714)

    本研究通过对马耳他瓦莱塔混合人机徒步导览的试点实验，揭示了“满意-偏好悖论”——97%的游客对体验评价积极但多数仍偏好纯人工导游，且驱动满意度和偏好的关键因素是与历史人物LLM化身的准社会互动而非技术无缝性。

    

    对话技术正在重塑遗产解说领域，然而来自真实导游现场的实证证据仍然稀缺。本文报告了一项在马耳他瓦莱塔开展的混合人机徒步导览的探索性试点研究，游客在持证人类导游的陪同下，与历史人物的大型语言模型（LLM）化身进行对话。导览后的问卷（n = 34）测量了全渠道无缝性、准社会互动、叙事传输和感知信息价值，各量表均显示出较强的内部一致性（alpha = .85-.88）。结果揭示了一种“满意-偏好悖论”：几乎所有游客（97%）对该体验给出了积极评价，但大多数（53%）仍更偏好纯人工导游的导览，仅有18%偏好混合形式。与历史人物化身的准社会互动（而非技术无缝性）与满意度和导览形式偏好均相关。

    arXiv:2612.14714v1 Announce Type: new  Abstract: Conversational technologies are reshaping heritage interpretation, yet field evidence from live guided tours remains scarce. This paper presents an exploratory pilot study of a hybrid human-AI walking tour in Valletta, Malta, in which visitors conversed with large language model (LLM) personas of historical figures alongside a licensed human guide. Post-tour questionnaires (n = 34) measured omnichannel seamlessness, parasocial interaction, narrative transportation, and perceived informational value, all showing strong internal consistency (alpha = .85-.88). Results reveal a satisfaction-preference paradox. Nearly all visitors (97%) rated the experience positively, yet a majority (53%) still preferred purely human-guided tours and only 18% preferred the hybrid format. Parasocial interaction with the historical persona, not technical seamlessness, was associated with both satisfaction and format preference. The setting constitutes a most l
    
[^124]: 通过时间调制神经元与双流脉冲注意力释放SNN在目标检测中的潜力

    Unleashing SNNs for Object Detection with Time-Modulated Neuron and Dual-Stream Spiking Attention

    [https://arxiv.org/abs/2612.14713](https://arxiv.org/abs/2612.14713)

    提出了全脉冲目标检测器SpikeDet，通过时间调制的TM-LIF神经元增强表征精度，并采用双流脉冲注意力机制以线性复杂度实现高效空间语义建模，使SNN在目标检测任务上达到最先进性能。

    

    受大脑启发的脉冲神经网络（SNNs）具有显著的能效优势，但在目标检测等基础任务上仍落后于人工神经网络（ANNs），主要原因是精度瓶颈和有限的空间建模能力。为缩小这一差距，我们提出了SpikeDet——一种全脉冲目标检测器，它重新定义了微观神经元模型和宏观注意力机制。其核心是仿生的TM-LIF神经元，通过时间调制的膜动力学增强了表征精度，实现了更精细的输入模式识别，同时保持了计算效率。在此基础上，所提出的双流脉冲注意力采用仅QV的设计，集成了GlobalMixer和LocalAmplifier模块，以线性复杂度实现有效的空间语义建模。这些创新共同使SpikeDet在多个目标检测数据集上实现了最先进的性能。

    arXiv:2612.14713v1 Announce Type: cross  Abstract: Brain-inspired Spiking Neural Networks (SNNs) offer remarkable energy efficiency but still lag behind Artificial Neural Networks (ANNs) in fundamental tasks like object detection, primarily due to the precision bottleneck and limited spatial modeling. To narrow this gap, we propose SpikeDet, a fully spiking object detector that redefines both the microscopic neuron model and macroscopic attention mechanism. At its core, the bio-inspired TM-LIF neuron, with time-modulated membrane dynamics, enhances representational precision and achieves finer input pattern recognition, while maintaining computational efficiency. Building upon this, the proposed Dual-Stream Spiking Attention employs a QV-only design that integrates GlobalMixer and LocalAmplifier modules, facilitating effective spatial semantic modeling with linear complexity. Together, these innovations empower SpikeDet to achieve the state-of-the-art performance across multiple object
    
[^125]: 从“AI就绪”到“智能体就绪”：迈向智能体人工智能时代的科学数据共享新范式

    From AI-ready to Agent-ready: Towards New Paradigm of Scientific Data Sharing in Agentic AI Era

    [https://arxiv.org/abs/2612.14701](https://arxiv.org/abs/2612.14701)

    该论文提出了“智能体就绪科学数据”的新概念及PACT原则，并据此设计了面向智能体AI时代的科学数据共享服务新范式。

    

    下一代人工智能（AI）正在从基于大语言模型的应用向具备自主感知、规划、决策与执行能力的智能体AI系统演进。与此同时，科学数据共享服务的重心正从“科学家能否找到并获取数据”转向“科学家能否有效利用这些数据作出新的科学发现”。在此背景下，“AI就绪科学数据”的概念应运而生，旨在解决AI模型如何使用科学数据这一关键问题。在智能体AI时代，面向科学的人工智能（AI4S）应用进一步要求科学数据能够被AI智能体自主地发现、理解、评估与溯源。本文提出了“智能体就绪科学数据”这一新概念，并制定了PACT原则作为其基本要求，进而提出了一种基于科学数据知识服务的智能体就绪科学数据共享服务新设计……（原文摘要在此处截断）

    arXiv:2612.14701v1 Announce Type: new  Abstract: Next-generation artificial intelligence (AI) is evolving from LLM-based applications toward agentic AI systems with autonomous perception, planning, decision-making, and execution capabilities. Meanwhile, the service of scientific data sharing is shifting from "whether scientists can find and access data" to "whether they can use those data effectively to make new scientific discoveries". Based on this background, the concept of AI-ready scientific data has emerged, aiming to address the key question of how AI models can use scientific data. In the agentic AI era, AI for Science (AI4S) applications further require scientific data to be autonomously discovered, understood, evaluated and traced by AI agents. This paper proposes the new concept of agent-ready scientific data and develops the PACT principles as its basic requirements. It further puts forward a new agent-ready scientific data sharing service design based on scientific data sk
    
[^126]: 通过触摸交互终端日志测量访客注意力

    Measuring Visitor Attention through Kiosk Interaction Logs

    [https://arxiv.org/abs/2612.14695](https://arxiv.org/abs/2612.14695)

    该研究证明，无需摄像头、眼动设备或个人数据，仅凭博物馆触摸终端的匿名缩放与平移交互日志，即可重建访客对卡拉瓦乔画作《圣哲罗姆写作》的注意力分布图。

    

    测量访客在艺术作品上的注意力指向，通常需要借助眼动追踪或基于摄像头的分析技术，这些方法成本高昂、需要招募参与者或采集生物特征数据，且与文化场所的数据保护要求存在冲突。我们探究的是，在不使用摄像头、注视追踪硬件或任何个人数据的前提下，能否从匿名的触摸交互日志中恢复出此类洞察。我们在马耳他瓦莱塔的圣约翰副主座教堂部署了一台专门服务于单幅画作——卡拉瓦乔《圣哲罗姆写作》（1607）——的仪器化触摸交互终端，在两天内于两个展区运行（在1139个会话中共记录约67000次访客交互）。每一次缩放和平移操作都会记录访客选择放大的画布位置。我们将这些数据聚合为一张“自主注意力地图”，并将其与策展人选定的高亮区域以及关于观众可能注视位置的计算参考进行对比。访客的自主注意力集中于……（摘要原文在此处截断）

    arXiv:2612.14695v1 Announce Type: new  Abstract: Measuring where visitors direct their attention on a work of art usually means eye-tracking or camera-based analytics, approaches that are costly, require recruited participants or biometric capture, and sit uneasily with data-protection expectations in cultural spaces. We ask how much of that insight can instead be recovered from anonymous touch-interaction logs, with no cameras, gaze hardware, or personal data. We deployed an instrumented touch kiosk devoted to a single canvas, Caravaggio's Saint Jerome Writing (1607) at St John's Co-Cathedral, Valletta, across two displays over two days (approximately 67000 visitor interactions across 1139 sessions). Every zoom and pan records the point of the canvas a visitor chose to enlarge. We aggregate these into an elected-attention map and compare it against curator-selected highlight regions and against computational references of where a viewer would look. Elected attention concentrates on th
    
[^127]: 用比较算子替换QKV（查询-键-值）机制

    Replacing QKV with a Comparison Operator

    [https://arxiv.org/abs/2612.14672](https://arxiv.org/abs/2612.14672)

    该论文提出用一个共享网络评估的单个反对称比较算子完全取代QKV注意力机制，无需依赖训练即可实现精确守恒与平移不变性，守恒残差比注意力基线小500万倍。

    

    查询-键-值（QKV）注意力是建模交互实体的默认基础组件。我们用一个单一的反对称比较算子替换了整个QKV机制，该算子由一个共享网络对每对实体的两种排列顺序进行评估。反对称交互、相对几何特征和无偏置聚合使得交互通道中能够实现精确的离散守恒、平移不变性以及逐层动量守恒，且这些性质与训练无关。该算子统一了反对称注意力分数、Bradley-Terry比较模型、Plackett-Luce排序以及Saaty的倒数型AHP层次分析判断。奇偶分解方法在保持守恒保证的同时，将成对交互与共享的环境信息分离开来。在N体动力学、QM9和MD17乙醇数据集上的实验表明，该方法实现了浮点精度级别的平移不变性，其守恒残差比注意力基线小500万倍。

    arXiv:2612.14672v1 Announce Type: new  Abstract: Query-key-value (QKV) attention is the default primitive for modeling interacting entities. We replace the entire QKV machinery with a single antisymmetric comparison operator, evaluated by one shared network on both orderings of each pair. Antisymmetric interactions, relative geometric features, and bias-free aggregation provide exact discrete conservation, translation invariance, and layer-wise momentum conservation in the interaction channel, independent of training. The operator unifies antisymmetric attention scores, Bradley-Terry comparison, Plackett-Luce ranking, and Saaty's reciprocal AHP judgments. An odd-even decomposition separates pairwise interactions from shared environmental information while preserving the conservation guarantees. Experiments on N-body dynamics, QM9, and MD17 ethanol demonstrate translation invariance to floating-point precision and a conservation residual 5 million times smaller than attention baselines.
    
[^128]: 基于Swin Transformer与动态加权门控的边缘设备联邦学习多模态情感识别增强方法

    Enhancing Multimodal Emotion Recognition with Swin Transformers and Dynamic Weighted Gating for Federated Learning on Edge Devices

    [https://arxiv.org/abs/2612.14667](https://arxiv.org/abs/2612.14667)

    本文提出SWIN-DWG多模态情感识别流水线，通过交替交叉注意力与自注意力机制在EAV数据集上达到79.24%的准确率，并提出non-IID多模态数据划分标准和FedSAP联邦学习框架，在NVIDIA边缘设备上实现了有效部署。

    

    在本文中，我们提出了一种用于多模态情感识别的深度学习流水线，该流水线利用了Swin Transformer和动态加权门控（SWIN-DWG），其编码器机制被设计为交替使用交叉注意力和自注意力，从而增强了从脑电-音视频（EEG-AudioVideo，EAV）数据集中学习多模态特征的能力，实现了79.24%的平均准确率，相比近期的一个流水线提升了8.38%。接下来，我们提出了一种专门针对EAV数据集的非独立同分布（non-IID）多模态数据划分标准。此外，通过包含FedAvg、FedBN和FedPer三种方法的FedSAP框架，我们在两个仿真场景中展示了在多模态学习方面相比传统联邦学习框架的指标提升。最后，我们还在四款不同的NVIDIA边缘设备上进行了另外两个部署案例。

    arXiv:2612.14667v1 Announce Type: cross  Abstract: In this paper, we present a deep learning pipeline for multimodal emotion recognition that utilizes Swin Transformers and Dynamic Weighted Gating (SWIN-DWG), where the encoder's mechanism is designed sequentially to alternate between cross-attention and self-attention, thereby enhancing the ability to learn multimodal features from the EEG-AudioVideo (EAV) dataset and achieving a mean accuracy of 79.24%, which represents an 8.38% improvement over a recent pipeline. Next, we propose a non-independent and identically distributed (non-IID) multimodal data partitioning criteria, specifically for the EAV dataset. In addition, with our FedSAP framework of three methods, including FedAvg, FedBN, and FedPer, we illustrate metric improvements compared to the traditional federated learning framework in terms of multimodal learning through two simulation scenarios. Finally, another two deployment cases were conducted on four different NVIDIA edge
    
[^129]: 属于我们的AI：在瑞士公众对话中寻找共识

    AI That Belongs to Us: Finding Common Ground in a Swiss Public Dialogue

    [https://arxiv.org/abs/2612.14658](https://arxiv.org/abs/2612.14658)

    瑞士国家AI对话（SNAD）通过1,314名多语言参与者的公众咨询发现，公众在AI主权控制、用户数据本地化和重大决策的人类权威等议题上达成了稳定共识，而大多数分歧存在于群体内部而非群体之间。

    

    AI系统日益影响着人们获取信息和做出决策的方式。这促使人们不断努力，让公众对这些系统的行为方式及其治理拥有更大的话语权。然而，公众意见并不会自我诠释：表面上的多数意见可能反映的是共同观点，可能取决于参与者是谁，也可能掩盖了不同群体之间系统性的差异。我们通过“瑞士国家AI对话”（SNAD）来审视这些张力——这是一项与Apertus一同开发的开放、多语种公众咨询，旨在探索公众偏好如何为一项主权性的、由公共资金资助的基础模型提供依据。该对话以四种国家语言加英语提供，共有1,314名参与者。受访者在若干优先事项上达成一致，包括瑞士对AI的控制权、用户数据的本地化管理，以及在重大决策中由人类掌握最终决定权；这些结论在按年龄和地区重新加权后依然稳定。大多数分歧发生在内部而非……（摘要原文在此处截断）

    arXiv:2612.14658v1 Announce Type: new  Abstract: AI systems increasingly shape how people access information and make decisions. This has motivated growing efforts to give the public a greater voice in how these systems behave and are governed. Yet public input is not self-interpreting: apparent majorities may reflect shared views, depend on who participates, or mask systematic differences across groups. We examine these tensions through the Swiss National AI Dialogue (SNAD), an open, multilingual consultation developed alongside Apertus to explore how public preferences can inform a sovereign, publicly funded foundation model. The dialogue was available in four national languages plus English and included 1,314 participants. Respondents converged on several priorities, including Swiss control over AI, local control of user data, and human authority in consequential decisions; these conclusions were stable to reweighting for age and region. Most disagreement occurred within rather than
    
[^130]: VEC-TTA：面向紧凑型多模态语言模型的视觉证据校准测试时自适应

    VEC-TTA: Visual-Evidence-Calibrated Test-Time Adaptation for Compact Multimodal Language Models

    [https://arxiv.org/abs/2612.14657](https://arxiv.org/abs/2612.14657)

    该论文提出VEC-TTA框架，通过查询条件证据激发与不变证据巩固等模块配合临时低秩更新，在冻结主干网络的前提下，使紧凑型多模态语言模型的测试时自适应答案真正由与查询相关的视觉证据驱动，解决了模型忽视视觉证据、证据改变后答案不变的问题。

    

    测试时计算为提升多模态大语言模型（MLLM）超越其预训练能力提供了机会。然而，强化模型预测并不能确保最终答案是由与查询相关的视觉证据所驱动的。即使原始图像存在，模型也可能偏好那些无需视觉证据即可得出的答案；并且在关键视觉证据被改变后，模型仍可能保留原有答案。为解决这些局限，我们提出了视觉证据校准测试时自适应，这是一个面向紧凑型MLLM的实例特定自适应框架，它在保持主干网络冻结的同时执行临时低秩更新。具体而言，VEC-TTA由三个互补模块组成：（1）查询条件证据激发（QEE），从当前的图像-查询实例构建伪监督；（2）不变证据巩固（IEC），利用视觉一致性来补充答案拟合（摘要在此处截断）。

    arXiv:2612.14657v1 Announce Type: cross  Abstract: Test-time computation provides an opportunity to improve multimodal large language models (MLLMs) beyond their pretrained capabilities. However, reinforcing model predictions does not ensure that the resulting answers are driven by query-relevant visual evidence. Models can favor answers elicited without visual evidence even when the original image is present, and retain original answers after critical visual evidence is altered. To address these limitations, we propose Visual Evidence Calibrated Test-Time Adaptation (VEC-TTA), an instance-specific adaptation framework for compact MLLMs that performs temporary low-rank updates while keeping the backbone frozen. Specifically, VEC-TTA comprises three complementary modules: (1) Query-Conditioned Evidence Elicitation (QEE), which constructs pseudo-supervision from the current image--query instance; (2) Invariant Evidence Consolidation (IEC), which supplements answer fitting with visual con
    
[^131]: RoboEscape：一个用于诊断双系统VLA的物理密室逃脱基准

    RoboEscape: A Physical Escape-Room Benchmark for Diagnosing Dual-System VLAs

    [https://arxiv.org/abs/2612.14646](https://arxiv.org/abs/2612.14646)

    该论文提出RoboEscape，一个基于Isaac Sim的物理密室逃脱基准，通过在子目标交接处分别替换规划器或执行器，并结合六个人类评定的难度轴，来区分诊断双系统VLA中规划与执行层面的失败原因。

    

    双系统机器人的失败可能源于其规划器选择了错误的子目标，也可能源于其策略无法执行正确的子目标，而端到端的成功与否无法区分这两种原因。我们提出了RoboEscape，这是一个基于Isaac Sim构建的链式密室逃脱谜题基准，其中移动操作机器人必须发现线索和前提条件，然后物理地执行相应动作。RoboEscape通过两种方式诊断失败：在子目标交接处，用特权参考替换规划器（系统2）或执行器（系统1）；同时沿六个由人类评定的难度轴（而非从模型成功率推导）报告任务成功情况。当执行由参考系统提供时，八个VLM规划器中最好的也只能在一个场景中成功逃脱，但没有一个能在另一个场景中解决五个谜题中的一个以上；学习型VLA执行器在谜题试验中的成功率为43%至73%。配套平台RoboEscape Dojo（RED）通过LeRobot和ROS驱动模拟及真实的FFW-SG2机器人。

    arXiv:2612.14646v1 Announce Type: new  Abstract: A dual-system robot can fail because its planner chose the wrong subgoal or because its policy could not execute the right one, and end-to-end success does not tell the two apart. We present RoboEscape, a benchmark of chained escape-room puzzles in Isaac Sim in which a mobile manipulator must discover clues and prerequisites and then physically act on them. RoboEscape diagnoses failures in two ways: it replaces the planner (System 2) or the executor (System 1) with a privileged reference at the subgoal handoff, and it reports success along six difficulty axes rated by humans rather than derived from model success. With execution supplied by the reference, the best of eight VLM planners escape one scenario, but none solves more than one of five puzzles in another; learned VLA executors succeed on 43% to 73% of puzzle trials. RoboEscape Dojo (RED), the accompanying platform, drives the simulated and real FFW-SG2 through one LeRobot and ROS
    
[^132]: 基于类感知模糊原型的脑电工作负荷分类及其跨被试与跨会话泛化

    Class-Aware Fuzzy Prototype-Based EEG Workload Classification with Cross-Subject and Cross-Session Generalization

    [https://arxiv.org/abs/2612.14632](https://arxiv.org/abs/2612.14632)

    该论文提出一种类感知模糊多原型框架，通过为每个工作负荷类别学习多个可学习原型并基于模糊隶属度进行类条件证据聚合，以应对脑电信号中的三重不确定性，实现跨被试与跨会话的泛化工作负荷分类。

    

    基于脑电（EEG）的心理工作负荷识别越来越被期望在受控实验室环境之外运行，然而其可靠性受限于信号随机性、被试间与会话间的生理变异性，以及相邻认知状态之间的语义模糊性。在这种三重不确定性下，具有相同工作负荷标签的样本可能占据多个潜在的神经子模式，而现有的大多数深度脑电方法主要追求更强的特征提取或全局域对齐。为弥补这一结构性缺口，我们提出了一种面向部署的工作负荷解码类感知模糊多原型框架。每个工作负荷类别由多个可学习的原型表示，每个样本通过基于距离的模糊隶属度进行整合，将分类重新表述为类条件下的模糊证据聚合，而非直接的单头判别。这种不确定性感知的证据机制……

    arXiv:2612.14632v1 Announce Type: new  Abstract: EEG-based mental workload recognition is increasingly expected to operate outside controlled laboratory settings, where reliability is limited by signal stochasticity, physiological variability across subjects and sessions, and semantic ambiguity between neighboring cognitive states. Under this triple uncertainty, samples sharing the same workload label may occupy multiple latent neural sub-modes, whereas most existing deep EEG methods mainly pursue stronger feature extraction or global domain alignment. To address this structural gap, we propose a classaware fuzzy multi-prototype framework for deployment-oriented workload decoding. Each workload class is represented by multiple learnable prototypes, and each sample is integrated through distance-based fuzzy memberships, reformulating classification as class-conditioned fuzzy evidence aggregation rather than direct single-head discrimination. This uncertainty-aware evidence mechanism is 
    
[^133]: 哪些规则管辖哪些行动：智能体技能的规范建模

    Which Rules Govern Which Actions: Specification Modeling of Agent Skills

    [https://arxiv.org/abs/2612.14628](https://arxiv.org/abs/2612.14628)

    提出 Remit 规范建模方法，结合静态代码分析、LLM 与人工审查来建模智能体技能的声明规则及其适用范围，使 LLM 在 20 个真实技能包上的回答准确率从约 70% 提升到 86% 以上。

    

    智能体技能打包了指导智能体外部行动的指令、脚本和配置。合规性检查需要识别技能所声明的规则，并确定这些规则管辖哪些行动、在什么条件下管辖。我们提出了 Remit，一种规范建模方法，它结合静态代码分析、大型语言模型（LLM）和人工审查，对交互、声明的规则以及规则的适用性进行建模，并提供源代码证据。只有当经审查模型中的每一条声明规则都被判定为不适用时，某个行动才会被记录为不受管辖。我们评估了这些模型能否支持回答源自源代码的问题，以及其陈述是否具有源代码支持。在 20 个真实的技能包上，使用经审查模型的两个回答型 LLM 分别取得了 86.4% 和 87.3% 的宏平均准确率，而同样的 LLM 直接从源代码回答时的准确率仅为 69.2% 和 72.5%。自动生成的模型与经审查的模型也（摘要在此处被截断）

    arXiv:2612.14628v1 Announce Type: cross  Abstract: Agent Skills package instructions, scripts, and configuration that direct an agent's external actions. Checking compliance requires identifying the Skill's declared rules and determining which actions they govern and under what conditions. We present Remit, a specification modeling method that combines static code analysis, large language models (LLMs), and human review to model interactions, declared rules, and rule applicability with source evidence. An action is recorded as ungoverned only when every declared rule in the reviewed model is judged not to apply. We evaluate whether the models support answers to questions derived from the source and whether their statements have source support. Across 20 real Skill packages, two answering LLMs using the reviewed models achieved macro-averaged accuracies of 86.4% and 87.3%, compared with 69.2% and 72.5% when the same LLMs answered directly from source. Automatic and reviewed models also 
    
[^134]: DNOF：面向高维小样本表格学习的多样化神经斜森林

    DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning

    [https://arxiv.org/abs/2612.14618](https://arxiv.org/abs/2612.14618)

    提出DNOF模型，通过为每棵树配备独立的特征门控网络生成依赖输入的多样化特征子空间，并结合共享参数的统一斜决策网络构建斜树集成，有效解决了高维小样本表格学习中学习不稳定与泛化差的问题。

    

    深度表格模型在高维小样本（HDLSS）设置中常常表现不佳，特征数量的激增与样本数量的有限会导致学习不稳定和泛化能力差。现有的神经树依赖随机子空间分配来实现树间多样性，而深度表格学习方法在利用高维信息方面效果不佳。关键问题在于，这两种范式都无法产生依赖于输入的基学习器多样性。为应对这些挑战，我们提出了多样化神经斜森林（DNOF）。它为每棵树配备一个独立的特征门控网络，生成树特有的多样化特征子空间，从而实现高维空间中的有效学习。随后采用统一斜决策网络构建具有共享参数的斜树集成，使模型能够学习表达力强的非轴对齐决策边界。最终预测通过……

    arXiv:2612.14618v1 Announce Type: cross  Abstract: Deep tabular models often struggle in high-dimensional, low-sample-size (HDLSS) settings, where a proliferation of features and limited samples induce unstable learning and poor generalization. Existing neural trees rely on random subspace assignment for inter-tree diversity, and deep tabular learning methods are ineffective at harnessing high-dimensional information. Critically, neither paradigm produces diversity among base learners that depends on the input. To address these challenges, we propose the Diverse Neural Oblique Forest (DNOF). It equips each tree with an independent feature gating network, producing tree-specific diverse feature subspaces that enable effective learning in high-dimensional spaces. A Unified Oblique Decision Network is then employed to build an ensemble of oblique trees with shared parameters, allowing expressive non-axis-aligned decision boundaries to be learned. The final prediction is obtained through a
    
[^135]: GeoHyper：一种用于多模态越狱防御中上下文条件化LoRA生成的几何约束超网络

    GeoHyper: A Geometry-Constrained Hypernetwork for Context-Conditioned LoRA Generation in Multimodal Jailbreak Defense

    [https://arxiv.org/abs/2612.14611](https://arxiv.org/abs/2612.14611)

    首个多模态越狱防御框架GeoHyper，通过几何约束超网络从图像-文本联合上下文为每个请求生成自适应LoRA更新，解决了孤立安全参考信号在复杂攻击上下文下被削弱的问题。

    

    尽管安全对齐技术不断进步，视觉语言模型（VLM）在面对结构多样且具有规避性的攻击场景时往往难以泛化。虽然近期的防御方法使用独立推导的安全参考信号来指导推理时决策，但它们仍然容易受到各种越狱攻击的影响。我们首先进行了一项实证研究，发现复杂的多模态攻击上下文变化会显著削弱用于防御决策的安全参考信号，这促使我们设计直接从图像-文本联合上下文而非孤立参考信号推导的安全干预措施。为解决这一局限，我们提出了GeoHyper，这是首个多模态越狱防御框架，能够学习根据完整的图像-文本上下文为每个请求生成自适应的LoRA更新。GeoHyper通过表示层面的拒绝重定向与良性内容保留来学习这一映射，同时对生成的更新施加几何约束……

    arXiv:2612.14611v1 Announce Type: new  Abstract: Despite advances in safety alignment, Vision-Language Models (VLMs) frequently fail to generalize across structurally diverse and evasive attack scenarios. While recent defenses use independently derived safety-reference signals to guide inference-time decisions, they remain vulnerable to diverse jailbreaks. We first conduct an empirical study and discover that complex multimodal attack-context variations significantly weaken the safety-reference signals used for defense decisions, motivating safety interventions derived directly from the joint image--text context rather than from an isolated reference signal. To address this limitation, we propose GeoHyper, the first multimodal jailbreak defense framework that learns to generate an adaptive LoRA update for each request from its full image--text context. GeoHyper learns this mapping through representation-level refusal redirection and benign preservation, while constraining the generated
    
[^136]: SpatialRT：照片级真实感具身仿真超过200倍的加速

    SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation

    [https://arxiv.org/abs/2612.14607](https://arxiv.org/abs/2612.14607)

    提出独立纯CUDA渲染引擎SpatialRT，将物理仿真与视觉渲染完全解耦，实现照片级真实感具身仿真超过200倍的加速，并配套发布连通街道、空域与室内空间的城市规模交互式世界SpatialWorld。

    

    训练通用具身智能体需要在同一个物理世界中，跨机械臂操作、足式运动、室内导航和三维飞行等任务进行大规模闭环交互。然而，现有仿真器将物理仿真与重量级的图形渲染管线捆绑在一起，形成了视觉并发瓶颈：一旦开启照片级真实感相机，单GPU并发能力便骤降至约1,000个世界，并导致无头计算集群上的在线训练停滞不前。我们提出SpatialRT，一个独立的纯CUDA渲染引擎，将物理仿真与视觉渲染完全解耦；同时配套推出SpatialWorld，一个城市规模的交互式世界，将街道和空域与可进入的两层室内空间连通。SpatialRT能在数秒内将静态几何与全局光照编译为一个共享的O(1) GPU场景缓存，并通过度量深度在CUDA寄存器中将其与动态机器人、物体和同伴智能体（由任意物理后端驱动）融合。该系统兼容Unreal Engine 5、Isaac Lab、RoboLab和MuJoCo。

    arXiv:2612.14607v1 Announce Type: cross  Abstract: Training generalist embodied agents requires massive closed-loop interaction across manipulation, legged locomotion, indoor navigation, and 3D flight in one physical world. Yet existing simulators lock physics to heavy graphics pipelines, creating a visual concurrency wall: opening photorealistic cameras collapses single-GPU concurrency to ~1,000 worlds and stalls online training on headless compute clusters. We present SpatialRT, a standalone pure-CUDA rendering engine that completely decouples physics from visual rendering, paired with SpatialWorld, a city-scale interactive world connecting streets and airspace to enterable two-story interiors. SpatialRT compiles static geometry and global illumination in seconds into one shared O(1) GPU scene cache, fusing it in CUDA registers by metric depth with dynamic robots, objects, and peer agents stepped by any physics backend. Compatible with Unreal Engine 5, Isaac Lab, RoboLab, and MuJoCo 
    
[^137]: 持续集成中失败测试的自动化诊断与修复：一个生产系统

    Automated Diagnosis and Repair of Failing Tests in Continuous Integration: A Production System

    [https://arxiv.org/abs/2612.14604](https://arxiv.org/abs/2612.14604)

    该论文提出了一个在生产持续集成环境中利用LLM代理自动诊断并修复失败端到端测试的系统，通过置信度评估和统计规则确认修复有效性，成功解决了流水线中220个不同的测试失败。

    

    基于大语言模型（LLM）构建的编码代理可以为失败的测试提出修复方案。工业界的报告通常只统计已合并的修复数量。但对于间歇性（偶发）失败的测试而言，修复后仅通过一次测试是较弱的证据。我们提出了一个在生产环境持续集成（CI）中诊断并修复失败端到端测试的系统。一个LLM代理对每次失败进行诊断并给出其置信度；一个商业编码代理检查每个高置信度的诊断并开启拉取请求供审查；一条统计规则在测试于足够多的后续运行中通过且不再出现原有错误后，确认合并的修复有效。该系统尝试修复441个不同的失败（每个失败对应一个测试及其一种错误）。工程师合并了其280个拉取请求中的186个，这些请求解决了受监控流水线中的220个不同失败；其中76个拉取请求修改了产品代码。统计规则确认了154个修复有效，18个修复再次失败，48个仍需更多运行次数来验证。对于测试至少又运行了100次以上的修复……

    arXiv:2612.14604v1 Announce Type: cross  Abstract: Coding agents built on large language models (LLMs) propose fixes for failing tests. Industrial reports count merged fixes. For an intermittent test, one pass after a fix is weak evidence. We present a system that diagnoses and repairs failing end-to-end tests in production continuous integration (CI). An LLM agent diagnoses each failure and states its confidence. A commercial coding agent checks each confident diagnosis and opens a pull request for review. A statistical rule confirms a merged fix once the test passes enough later runs without its original error. The system tried to repair 441 distinct failures, each one test failing with one error. Engineers merged 186 of its 280 pull requests, which addressed 220 distinct failures in the monitored pipeline. Of the merged pull requests, 76 changed product code. The rule confirmed 154 fixes, 18 failed again, and 48 still need more runs. For the fixes whose test ran at least 100 more ti
    
[^138]: VistaSpec：防止长程多模态智能体中的推测解码性能退化

    VistaSpec: Preventing Speculative Decoding Degradation in Long-Horizon Multimodal Agents

    [https://arxiv.org/abs/2612.14598](https://arxiv.org/abs/2612.14598)

    本文提出无损且无需重新训练的VistaSpec框架，通过轮次感知上下文压缩和视觉门控特征校正两个维度管理智能体历史，解决了长程多模态智能体中推测解码加速效果随交互轮次累积而持续衰退的问题。

    

    近期的研究通过使用轻量级特征级草稿模型的推测解码来加速视觉-语言生成。然而，我们发现将现有草稿模型直接应用于长程多模态智能体时，随着交互轮次的累积，加速效果会持续衰退。我们进一步通过受控实验分析了这种退化的原因，将其归因于草稿缓存中带有旋转位置间隙的未修剪缓存，以及目标模型隐藏特征中过去图像引起的偏移。基于这些发现，我们提出了VistaSpec，这是一个无损、无需重新训练的框架，它从两个维度管理智能体历史：草稿模型上下文和特征对齐。对于草稿模型上下文，我们提出了轮次感知上下文压缩，将遥远的轮次从草稿缓存中物理性修剪为连续无间隙的位置，以限制延迟并恢复局部注意力。对于特征对齐，我们提出了视觉门控特征校正，通过门控低秩……（原文在此处截断）

    arXiv:2612.14598v1 Announce Type: cross  Abstract: Recent works accelerate vision-language generation via speculative decoding with lightweight feature-level drafters. However, we find that directly applying existing drafters to long-horizon multimodal agents suffers from steady speedup erosion as interaction turns accumulate. We further analyze the causes of this degradation through controlled experiments, tracing it to unpruned drafter caches with rotary position gaps and past-image shifts in target hidden features. Based on these findings, we introduce VistaSpec, a lossless, retraining-free framework that manages agent history along two dimensions: drafter context and feature alignment. For drafter context, we propose Turn-Aware Context Compaction, which physically prunes distant turns from the draft cache into contiguous gap-free positions to bound latency and restore local attention. For feature alignment, we propose Visually Gated Feature Rectification, which gates a low-rank mul
    
[^139]: 代码原生视觉智能

    Code-Native Visual Intelligence

    [https://arxiv.org/abs/2612.14575](https://arxiv.org/abs/2612.14575)

    该论文提出了代码原生视觉智能（CVI）这一第三种视觉范式，让多模态大语言模型无需外部视觉模型，直接通过编写对像素计算并在固定画布上绘制的独立程序来解决视觉任务，并揭示出视觉知识与视觉能力的本质区别，其最强模型在指代与推理分割任务上超越了专用模型。

    

    AI 中的视觉输出通常来自经过训练的神经解码器，或调用外部视觉工具的脚本。我们提出了代码原生视觉智能（Code-Native Visual Intelligence, CVI），这是第三种范式：多模态大语言模型通过编写独立运行的程序直接解决视觉任务，这些程序直接对像素进行计算并在固定画布上绘制，无需任何外部视觉模型。通过可执行代码来研究视觉，我们揭示出视觉知识与视觉能力是两个不同的概念：感知、推理和编程分别将语义知识、算法知识和隐式视觉先验付诸实现。在涵盖九个任务的十二个大语言模型和 420 个案例中，模型性能取决于知识需求而非输出密度。GPT-6 Astra 超越了指代分割和推理分割领域的专用模型（81.38% cIoU，75.70% mIoU），GPT-6.2 Sol 在光流估计上达到了与标准帧方法相当的水平（1.928 px EPE），而单目几何和摄影外观相关任务仍然落后。给出的参考程序 targ……（原文此处被截断）

    arXiv:2612.14575v1 Announce Type: cross  Abstract: Visual outputs in AI typically come from trained neural decoders or scripts that call external vision tools. We introduce Code-Native Visual Intelligence (CVI), a third paradigm in which a multimodal LLM solves vision tasks directly by writing standalone programs that compute over pixels and draw on a fixed canvas, without external vision models. Studying vision through executable code reveals that visual knowledge and visual capability are distinct: perception, reasoning, and programming operationalize semantic knowledge, algorithmic knowledge, and implicit visual priors. Across twelve LLMs and 420 cases spanning nine tasks, performance tracks knowledge demands rather than output density. GPT-6 Astra surpasses referring and reasoning segmentation specialists (81.38% cIoU, 75.70% mIoU), and GPT-6.2 Sol matches frames for optical flow (1.928 px EPE), while monocular geometry and photographic appearance lag. Reference programs given targ
    
[^140]: 残差思维注入：重新思考软词元信号以增强大语言模型推理能力

    Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement

    [https://arxiv.org/abs/2612.14564](https://arxiv.org/abs/2612.14564)

    提出残差思维注入（RTI）这一免训练方法，通过将软词元与硬词元嵌入之间的不确定性差分注入 Transformer 残差流，有效保留并利用模型的不确定性信号来增强大语言模型的推理能力。

    

    自回归解码在每一步将软的下一词元分布坍缩为单个硬词元，不可逆地丢弃了模型对其他候选延续的不确定性。近期的免训练方法（如 Soft Thinking）通过用软混合 $\esoft$ 替换输入嵌入来重新注入这一信号，并采用基于熵的停止规则。我们将该混合的中心定位于已输出的词元嵌入，从而获得“不确定性差分” $\D = \esoft - \ehard$。我们提出的“残差思维注入”（RTI）方法在下一个解码步骤中，将 $\alpha\D$ 添加到第一个 Transformer 块的注意力后残差流中。该差分同时携带两种信息：一个方向性（从已确定的词元指向被抑制的备选词元）和一个自缩放的幅度。在以 argmax 为锚点的探测实验中，$\D$ 的范数与 top-K 熵呈相关性（在四种模型条件下 Pearson r=0.93–0.96）。

    arXiv:2612.14564v1 Announce Type: new  Abstract: Autoregressive decoding collapses the soft next-token distribution into a single hard token at every step, irreversibly discarding the model's uncertainty about alternative continuations. Recent training-free methods such as Soft Thinking re-inject this signal by replacing the \emph{input embedding} with a soft mixture $\esoft$ and use an entropy-based stopping rule. We center the mixture on the emitted embedding to obtain the \emph{uncertainty differential} $\D = \esoft - \ehard$. Our method, \textbf{Residual Thinking Injection} (\ours{}), adds $\alpha\D$ to the post-attention residual stream of the first transformer block on the next decoding step. The differential carries two components at once: a direction, pointing away from the committed token toward the suppressed alternatives, and a self-scaling magnitude. In argmax-anchored probes, $\dnorm$ correlates with top-$K$ entropy (Pearson $r{=}0.93$--$0.96$ across four model conditions)
    
[^141]: ALEX：通过复杂度感知路由与一致性驱动证据优化的自适应法律检索增强生成

    ALEX: Adaptive Legal RAG via Complexity-Aware Routing and Coherence-Driven Evidence Optimization

    [https://arxiv.org/abs/2612.14550](https://arxiv.org/abs/2612.14550)

    该论文提出ALEX框架，通过复杂度感知的动态工作流路由和一致性驱动的证据优化，解决了现有法律RAG系统推理深度不匹配和证据不连贯的问题。

    

    法律检索增强生成（RAG）已成为回答基于领域知识的法律问题的有效范式。然而，现有的法律RAG系统在两个方面仍存在局限：（i）推理遵循与查询无关的固定工作流程，导致推理深度与问题不匹配，损害了准确性与效率之间的权衡；（ii）检索仅根据查询与段落的相关性选择top-k段落，而未强制保证证据集合层面的连贯性，因此不连贯的证据可能会淹没并误导下游的法律推理。为了解决这些局限，我们提出了ALEX，一个将复杂度感知的工作流路由与一致性驱动的证据优化相统一的自适应法律执行框架。ALEX包括：（1）一个复杂度分类器，通过多指标评估和置信度驱动的伪标签将问题划分到三个复杂度级别；（2）一个动态路由机制，根据……将查询导向专门的推理工作流。

    arXiv:2612.14550v1 Announce Type: cross  Abstract: Legal retrieval-augmented generation (RAG) has become an effective paradigm for answering domain-grounded legal questions. However, existing legal RAG systems remain limited in two aspects: (i) reasoning follows a query-agnostic workflow, which results in mismatched reasoning depth and degrades the accuracy--efficiency trade-off; and (ii) retrieval selects top-k passages by query--passage relevance without enforcing set-level coherence, so incoherent evidence can overwhelm and mislead downstream legal reasoning. To address these limitations, we propose ALEX, an Adaptive Legal EXecutor framework that unifies complexity-aware workflow routing with coherence-driven evidence optimization. ALEX includes (1) a complexity classifier that assigns questions to three complexity levels via multi-metric assessment and confidence-driven pseudo-labeling, (2) a dynamic routing mechanism that directs queries to specialized reasoning workflows based on
    
[^142]: GazeMem：面向长时自我中心视频问答的视线引导物体记忆

    GazeMem: Gaze-Guided Object Memory for Long Egocentric Video Question Answering

    [https://arxiv.org/abs/2612.14510](https://arxiv.org/abs/2612.14510)

    提出GazeMem，一种利用佩戴者视线来选择需要详细记录的物体，并在注视时刻前后跟踪收集互补视角以构建可检索物体记忆的方法，从而增强长时自我中心视频问答系统的能力。

    

    可穿戴助手可以帮助用户回忆过去活动的细节，例如水杯放在了哪里，这需要在长达数小时或数天的视频中定位相关的物体观察记录。现有的长视频问答（QA）系统通常依赖片段级别的场景描述进行检索，但这些描述可能会遗漏单个物体及其细节。跟踪并描述每一个检测到的物体成本高昂，而与未来问题相关的物体又是未知的。我们提出了GazeMem，一种视线引导的物体记忆，能够为现有的问答系统补充详细的物体证据。佩戴者的视线决定了哪些物体获得详细记录。由于短暂的一瞥可能无法揭示物体的状态或位置，GazeMem会在注意力时刻前后对选定物体进行跟踪，以收集互补的视角。将这些视角共同进行描述，使得即使场景描述中遗漏了某些物体，这些物体的观察记录依然可以被检索到……

    arXiv:2612.14510v1 Announce Type: cross  Abstract: A wearable assistant could help users recall details from past activities, such as where they left a water bottle, which requires locating relevant object observations within hours or days of video. Existing long-video question answering (QA) systems often rely on clip-level scene descriptions for retrieval, but these can omit individual objects and their details. Tracking and describing every detected object is costly, while the objects relevant to future questions are unknown. We introduce GazeMem, a gaze-guided object memory that augments existing QA systems with detailed object evidence. The wearer's gaze determines which objects receive detailed records. Because a brief look may not reveal an object's state or location, GazeMem tracks selected objects before and after moments of attention to gather complementary views. Describing these views together makes object observations searchable even when scene descriptions omit them, whil
    
[^143]: 可视化分析中的多模态意图建模：大语言模型出现前后的通道、上下文与解读

    Multimodal Intent Modeling in Visual Analytics: Channels, Context, and Interpretation Before and After LLMs

    [https://arxiv.org/abs/2612.14499](https://arxiv.org/abs/2612.14499)

    本文提出了一个通过四个问题来定位可视化分析中分析师意图与系统解读之间“解释鸿沟”的框架，并据此对LLM出现前后的119个系统与研究进行编码和比较。

    

    可视化分析领域长期以来一直试图推断分析师想要什么。大语言模型（LLM）使得一个请求可以混合词语、选区、草图和结构化输入，然而它只陈述了分析所需内容的一部分，其余部分由系统推断。一个看似合理的结果可能掩盖分析师真实意图与系统解读之间的解释鸿沟，而分析师可能在未看到自己的请求是如何被解读的情况下就采纳了该结果。我们做出了三项贡献。第一，我们提出一个框架，针对每个请求用四个问题来定位这一鸿沟：分析师通过五个通道提供了什么；系统如何在上下文中将其解读为一个目标、指称对象、一个操作以及约束条件；分析师可以检查和修正什么；以及有什么参照检验了解读。第二，我们使用该框架对119个系统与研究进行编码（其中69个为前LLM时代、采用规则或学习模型的系统；46个基于LLM的系统；4个为人工解读），外加6个基准测试，并对这两个群体进行比较。一个选择通常……（摘要在此处被截断）

    arXiv:2612.14499v1 Announce Type: cross  Abstract: Visual analytics has long tried to infer what analysts want. Large language models (LLMs) let a request mix words, selections, sketches, and structured input, yet it states only part of what an analysis needs, and the system infers the rest. A plausible result can conceal an interpretation gap between what the analyst meant and what the system inferred, and she may adopt the result without seeing how her request was read. We make three contributions. First, a framework locates this gap with four questions about each request: what the analyst supplied through five channels; how the system interpreted it in context as a goal, referents, an operation, and constraints; what she can inspect and repair; and what reference checked the interpretation. Second, we use it to code 119 systems and studies (69 pre-LLM, with rules or learned models; 46 LLM-based; 4 human-interpreted) plus 6 benchmarks and compare the two cohorts. A selection usually 
    
[^144]: 面向长时程操作的混合情景-循环记忆增强视觉-语言-动作模型

    Hybrid Episodic-Recurrent Memory-Augmented Vision-Language-Action Models for Long-Horizon Manipulation

    [https://arxiv.org/abs/2612.14495](https://arxiv.org/abs/2612.14495)

    该论文提出HERM-VLA，通过将循环工作记忆与基于查询依赖检索的细粒度情景记忆相结合的混合记忆架构，解决了VLA模型在长时程机器人操作中难以兼顾时间连续性与任务相关证据保留的记忆瓶颈问题。

    

    视觉-语言-动作（VLA）模型已成为闭环机器人控制的一种强大范式，然而其有限的记忆能力仍然是长时程具身操作的关键瓶颈。现有的记忆增强VLA模型通常依赖短时间窗口、循环记忆或基于关键帧的视觉记忆。这些方法要么侧重于近期上下文，要么将长程信息压缩丢失，要么在后续决策尚未揭示所需内容之前就过早地确定关键帧，从而难以在长时间跨度上同时保持时间连续性并保留与任务相关的证据。为了解决这些局限，我们提出了HERM-VLA（混合情景-循环记忆视觉-语言-动作模型），它将一个紧凑的工作状态与通过查询依赖检索访问的细粒度情景记忆相结合。其中的循环工作记忆通过一个在每次决策时更新的小型潜状态来总结任务进展。

    arXiv:2612.14495v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) models have emerged as a powerful paradigm for closed-loop robot control, yet their limited memory remains a critical bottleneck for long-horizon embodied manipulation. Existing memory-augmented VLAs typically rely on short temporal windows, recurrent memory, or keyframe-based visual memories. These approaches either emphasize recent context, compress away long-range information, or commit to keyframes before later decisions reveal what is needed, making it difficult to jointly maintain temporal continuity and preserve task-relevant evidence over long horizons. To address these limitations, we propose \textbf{HERM-VLA}, a Hybrid Episodic-Recurrent Memory Vision-Language-Action model that pairs a compact working state with fine-grained episodic memory accessed through query-dependent retrieval. The \textbf{Recurrent Working Memory} summarizes task progress in a small latent state updated at every decision, w
    
[^145]: 建模假音乐而非真音乐：单类AI音乐检测

    Modeling What's Fake, Not What's Real: One-Class AI-Music Detection

    [https://arxiv.org/abs/2612.14491](https://arxiv.org/abs/2612.14491)

    该论文提出直接建模AI生成音乐的分布而非真实音乐的分布来实现单类AI音乐检测，证明仅在AI音乐上训练的流模型即可达到与判别式模型相当的检测性能，且无需对真实音乐进行密度估计。

    

    AI生成的音乐（AIGM）正在涌入流媒体平台，因此需要可靠的检测技术用于标记和内容审核。现有的基于似然的检测器通过建模真实音乐的分布，并将偏离该分布的音乐标记为可疑；我们则探究相反的思路是否同样可行——直接建模生成音乐的分布。基于MusicDET的归一化流框架，我们比较了三种分布建模方向——仅真实音乐、仅生成音乐（我们的逆向方案）以及类别条件化——并与一个判别式Transformer基线进行对比。我们的核心结果表明，在SONICS数据集上，建模生成音乐的分布是一种可行的分布内策略：仅在AI音乐上训练的单类流模型达到了0.71%的等错误率（EER），以及在95%召回率下0.14%的假阳性率，与类别条件模型（0.23% EER）和判别式模型（0.55% EER）相比具有竞争力。重要的是，我们的仅生成建模方法无需对真实音乐进行密度估计，而且不同于……（摘要截断）

    arXiv:2612.14491v1 Announce Type: cross  Abstract: AI-generated music (AIGM) is flooding streaming platforms, necessitating reliable detection for tagging and moderation. Existing likelihood-based detectors model the distribution of real music and flag deviations from it; we ask whether the inverse is equally viable--modeling the distribution of generated music directly. Building on the normalizing-flow framework of MusicDET, we compare three distribution-modeling directions--real-only, fake-only (our inversion), and class-conditional--to a discriminative transformer baseline (SpecTTTra). Our central result is that modeling the fake distribution is a viable in-distribution strategy on SONICS: a one-class flow trained only on AI music attains 0.71% EER and a 0.14% false-positive rate at 95% recall, competitive with the class-conditional (0.23% EER) and discriminative (0.55% EER) models. Importantly, our fake-only modeling approach requires no density estimate of real music and, unlike r
    
[^146]: 面向弱到强泛化的无标签一致性校正

    Label-Free Consistency Correction for Weak-to-Strong Generalization

    [https://arxiv.org/abs/2612.14482](https://arxiv.org/abs/2612.14482)

    该论文提出一种无标签的一致性校正机制，利用独立于弱模型的语义约束检测弱教师预测的不一致性，并通过马尔可夫与拉普拉斯算子形式化及极小极大校正求解，为弱到强泛化中弱标签校正所带来的风险降低提供了可计算的下界。

    

    关于弱到强泛化的大多数解释都聚焦于为什么强学生模型可能无法完全模仿弱标签中的错误。我们研究了一个互补机制：在学生模型训练之前，弱教师模型的预测可能在独立于弱模型指定的语义约束上存在不一致。当这些约束对目标任务有效时，这些不一致性能够为校正弱标签所能带来的风险降低提供无标签的下界，而不仅仅是指示非结构化的预测误差。我们利用马尔可夫算子和拉普拉斯算子将这一机制形式化。在目标完全有效的情况下，马尔可夫轨迹不一致性恰好等于平滑操作带来的平方风险增益；在近似有效的情况下，经过显式的有效性惩罚后，它仍然是一个保守的下界。随后我们求解了相应的极小极大校正问题，得到了一个预解式校正方法，它可以连续地衰减违反约束的方向……（原文摘要在此处截断）

    arXiv:2612.14482v1 Announce Type: cross  Abstract: Most explanations of weak-to-strong (W2S) generalization focus on why a strong student may fail to exactly imitate weak-label errors. We study a complementary mechanism: before student training, weak-teacher predictions may be inconsistent along semantic constraints specified independently of the weak model. When such constraints are valid for the target, these inconsistencies give label-free lower bounds on the risk reduction achievable by correcting weak labels, rather than merely indicating unstructured prediction error. We formalize this mechanism using Markov and Laplacian operators. Under exact target validity, Markov trajectory inconsistency equals the squared-risk gain from smoothing; under approximate validity, it remains a conservative lower bound after an explicit validity penalty. We then solve the associated minimax correction problem, obtaining a resolvent correction that continuously attenuates constraint-violating direc
    
[^147]: 基于图的大语言模型智能体用于自演化的模拟测试平台生成

    Graph-grounded LLM Agent for Self-evolving Analog Testbench Generation

    [https://arxiv.org/abs/2612.14480](https://arxiv.org/abs/2612.14480)

    该论文提出一种基于图的大语言模型智能体框架，通过分层图表示与有限时域马尔可夫决策过程建模来生成模拟测试平台，并借助验证经验积累与跨电路决策先验迁移实现无需参数更新的自演化改进，达到76.42%的已验证关键性能指标覆盖率。

    

    自动化的模拟测试平台生成仍然是电路验证中的关键瓶颈，因为现有方法难以兼顾生成灵活性与验证完整性。我们提出了一种基于图的大语言模型智能体，用于自演化的模拟测试平台生成。该框架构建了集成电路结构与验证语义的分层图表示，并将测试平台生成建模为有限时域马尔可夫决策过程，以在仿真器引导的修订过程中保留已验证的进展。该框架还进一步积累验证经验并在不同电路之间迁移兼容的决策先验，从而在无需参数更新的情况下实现持续改进。在三种大语言模型后端上，针对六个历史电路和32个不同测试电路的实验表明，在五次模型调用的预算内，平均已验证的关键性能指标覆盖率达到76.42%。

    arXiv:2612.14480v1 Announce Type: new  Abstract: Automated analog testbench generation remains a critical bottleneck in circuit verification, as existing approaches struggle to reconcile generation flexibility with verification completeness. We propose a graph-grounded large language model agent for self-evolving analog testbench generation. The framework constructs a hierarchical graph representation that integrates circuit structure and verification semantics, and formulates testbench generation as a finite-horizon Markov decision process to preserve verified progress during simulator-guided revisions. It further accumulates verification experience and transfers compatible decision priors across circuits, enabling continuous improvement without parameter updates. Experiments with six historical circuits and 32 distinct test circuits across three large language model backends demonstrate an average verified key performance indicator coverage of 76.42% within a budget of five model cal
    
[^148]: HeteroGS：面向边缘设备实时3D高斯泼溅的异构GPU-DLA加速

    HeteroGS : Heterogeneous GPU-DLA Acceleration for Real-Time 3D Gaussian Splatting on Edge Devices

    [https://arxiv.org/abs/2612.14477](https://arxiv.org/abs/2612.14477)

    HeteroGS提出了一种异构GPU-DLA加速流水线，通过低分辨率渲染结合异步DLA超分辨率技术，解决了光栅化瓶颈问题，在边缘设备上实现了实时3D高斯泼溅渲染。

    

    3D高斯泼溅（3DGS）使用数百万个显式高斯基元来表示3D场景，能够实现高质量的实时新视角合成，其效率优于基于NeRF的方法。尽管效果显著，但在资源受限的嵌入式平台上部署3DGS仍然具有挑战性。一个主要瓶颈出现在光栅化阶段，即必须对被投影高斯基元覆盖的所有像素执行顺序的alpha混合操作，这会导致大量的内存带宽消耗和像素处理开销，从而阻碍实时性能。为了应对这一挑战，我们提出了一种用于嵌入式平台上实时3DGS的异构GPU-深度学习加速器（DLA）流水线。所提出的框架通过低分辨率渲染来减少光栅化工作负载，同时利用异步的基于DLA的超分辨率技术来保持图像质量。为了进一步提升执行效率，

    arXiv:2612.14477v1 Announce Type: new  Abstract: 3D Gaussian Splatting (3DGS) represents 3D scenes using millions of explicit Gaussian primitives, enabling high-quality real-time novel view synthesis with superior efficiency compared to NeRF-based approaches. Despite its effectiveness, deploying 3DGS on resource-constrained embedded platforms remains challenging. A major bottleneck arises during rasterization, where sequential alpha blending operations must be performed across all pixels covered by projected Gaussian primitives, resulting in substantial memory bandwidth consumption and pixel processing overhead that hinder real-time performance. To address this challenge, we propose a heterogeneous GPU-Deep Learning Accelerator (DLA) pipeline for real-time 3DGS on embedded platforms. The proposed framework reduces rasterization workload through low-resolution rendering while preserving image quality using asynchronous DLA-based superresolution. To further improve execution efficiency, 
    
[^149]: 寻找结构，求解偏微分方程：高维中的自主推理

    Find the Structure, Solve the PDE: Autonomous Reasoning in High Dimensions

    [https://arxiv.org/abs/2612.14471](https://arxiv.org/abs/2612.14471)

    本文提出一种自主推理机制及AI系统，仅凭问题陈述即可自动发现高维偏微分方程的可解表示结构，在最多100维的34个问题中几乎全部成功恢复精确公式或化归为一维积分。

    

    高维问题一旦找到正确的表示方式往往就变得可解，例如可分离乘积形式、可抵消的变量替换，或能够坍缩非局部项的拟设。我们提出了一种用于发现此类表示的自主推理机制，并构建了一个实现该机制的AI系统。该系统仅从问题陈述出发，不依赖任何参考解的数值，便提出候选表示，推导出每个表示可验证的推论（例如能量在各坐标上可相加），并对照方程及其约束条件逐一审查每个候选。在最多100维的34个问题上，包括椭圆方程、输运方程、非线性薛定谔方程、倾点函数、非局部跳跃方程和特征值方程，该系统在除三个问题外的所有情形中均恢复了精确公式或化归为一维积分，且每个候选都附有推导出它的论证过程。对于一个100维的跳跃扩散方程（摘要原文在此处截断）

    arXiv:2612.14471v1 Announce Type: new  Abstract: High-dimensional problems often become tractable once the right representation is found, such as a separable product, a cancelling substitution, or an ansatz that collapses a nonlocal term. We develop an autonomous reasoning mechanism for finding such representations and an AI system that implements it. Starting only from the problem statement, with no reference solution values, the system proposes candidate representations, derives a consequence of each that can be checked, such as energies that add across coordinates, and reviews each candidate against the equation and its constraints. Across 34 problems in up to 100 dimensions, including elliptic, transport, nonlinear Schr\"odinger, committor, nonlocal jump, and eigenvalue equations, the system recovers exact formulas or reductions to one-dimensional integrals in all but three cases, and each candidate comes with the argument that produced it. For a 100-dimensional jump-diffusion equa
    
[^150]: 用于进化形态与控制器零样本多任务迁移的分层中枢模式发生器

    Hierarchical Central Pattern Generators for Zero-Shot Multi-Task Transfer of Evolved Morphologies and Controllers

    [https://arxiv.org/abs/2612.14470](https://arxiv.org/abs/2612.14470)

    本文提出一种三层分层中枢模式发生器（CPG）架构，使进化得到的机器人形态与控制器无需重新优化即可零样本迁移到路径跟踪、物体搬运等多种复杂任务，且对Gymnasium ant和Unitree Go1等已知形态同样适用。

    

    形态与控制器的协同设计是一个计算成本高昂的问题，在进化机器人学中通常导致单任务优化（典型为前进运动），几乎不具备泛化能力。在本工作中，我们构建了一个基于中枢模式发生器（CPG）的通用架构，使具有对称形态的机器人能够完成一系列更复杂的任务，从路径跟踪到搬运物体。我们的三层架构使用低层CPG进行直接驱动，并由一个αβ-CPG进行调制，该CPG接收来自高层策略（任务特定、机器人无关）的旋转和速度指令。这种零样本迁移能力在不同的形态特征与行为特征组合上进行了测试，测试对象既包括进化出的形态，也包括文献中的两种著名形态（Gymnasium ant和Unitree Go1）。结果证明了其鲁棒性……

    arXiv:2612.14470v1 Announce Type: cross  Abstract: The co-design of morphologies and controllers is a computationally costly problem which, in Evolutionary Robotics, usually leads to single-task optimisation, typically forward locomotion, with little possibility of generalisation. In this work, we build a general-purpose architecture, based on Central Pattern Generators (CPG), enabling robots with symmetrical morphology to complete a collection of more complex tasks, ranging from following paths to carrying objects. Our three-layer architecture uses a low-level CPG for direct actuation, modulated by an $\alpha\beta$-CPG that receives rotational and velocity commands from a high-level policy (task-specific, robot-agnostic). This zero-shot transfer capacity is tested on different combinations of morphological and behavioural features, for evolved morphologies, as well as a two prominent morphologies from the literature (Gymnasium ant and Unitree Go1). Results demonstrate the robustness o
    
[^151]: FINCH 2.0：对话式金融Text-to-SQL中“知时不答”的决策能力

    FINCH 2.0: Knowing When Not to Answer in Conversational Financial Text-to-SQL

    [https://arxiv.org/abs/2612.14463](https://arxiv.org/abs/2612.14463)

    本文提出FINCH 2.0——一个大规模对话式金融Text-to-SQL基准，首次将每轮“回答、请求澄清或拒绝”的决策与复合查询及对抗性变体相结合，并发现开源模型虽能可靠拒绝无法回答的问题，却很少主动请求澄清。

    

    大语言模型在单轮text-to-SQL任务上表现良好，但在多轮、含糊或分析复杂的问题上性能会下降。现有的基准测试将这些能力分开测试，没有任何一个将“每轮决定回答、请求澄清还是拒绝”的决策与复合查询以及同一轮次的对抗性变体结合起来。我们在金融领域填补了这一空白。在大语言模型撰写任何文本之前，一个种子规划器（seeded planner）先固定每段对话的结构，覆盖六个系列中的43个协议，从而构建出FINCH 2.0：涵盖7个金融垂直领域的16个数据库，包含469个表、3,674个列、13,024段对话和176,860个轮次，其中158,118个是可回答的问题-SQL对。自动化检查验证每一轮次，七位领域专家对1,287个抽样轮次中的86.0%评为完全正确（测试集划分中为95.7%）。在一个包含2,400段对话的测试集上，三个开源权重模型能够可靠地拒绝无法回答的问题（召回率89.5-95.3%），但仅在34.9……

    arXiv:2612.14463v1 Announce Type: cross  Abstract: Large language models perform well on single-turn text-to-SQL but degrade on multi-turn, ambiguous, or analytically complex questions. Existing benchmarks test these capabilities separately, and none combines a per-turn decision to answer, ask for clarification, or refuse with compound queries and adversarial variants of the same turns. We address this gap in finance. A seeded planner fixes each conversation's structure over 43 protocols in six series before an LLM writes any text, yielding FINCH 2.0: 16 databases in 7 financial verticals, with 469 tables, 3,674 columns, 13,024 conversations, and 176,860 turns, of which 158,118 are answerable question-SQL pairs. Automated checks validate every turn, and seven domain experts rate 86.0% of 1,287 sampled turns fully correct (95.7% in the test split). On a 2,400-conversation test split, three open-weight models refuse unanswerable questions reliably (recall 89.5-95.3%) but ask on only 34.9
    
[^152]: 质谱结构解析中的物理信息引导细粒度对齐方法

    Physics-Informed Fine-Grained Alignment for Structure Elucidation in Mass Spectrometry

    [https://arxiv.org/abs/2612.14462](https://arxiv.org/abs/2612.14462)

    该论文提出PiFA框架，利用基于物理的碎裂模拟器重建谱峰与分子局部裂解亚结构之间的细粒度对应关系，克服了现有对比学习方法全局粗粒度对齐且缺乏物理碎裂引导的缺陷，从而实现更精准的质谱分子结构解析。

    

    通过串联质谱（MS/MS）进行高通量结构解析是破解复杂生物系统的先决条件。尽管对比学习展现出巨大潜力，但现有方法主要在粗粒度的全局层面上运行。这一局限导致了根本性的粒度不匹配问题——由于缺乏物理碎裂机制的引导，谱峰与分子亚结构之间的因果关系被掩盖。为弥合这一差距，我们提出了物理信息引导的细粒度对齐方法，这是一个将拓扑语义与碎裂逻辑协同融合的统一框架。具体而言，PiFA通过重建峰-片段关联，显式地解耦谱峰与局部裂解亚结构之间的对应关系。为使这一重建锚定于化学现实，我们利用基于物理的模拟器推导出显式的峰-片段关系，并将其作为物理约束整合到……（摘要在此处截断）

    arXiv:2612.14462v1 Announce Type: new  Abstract: High-throughput structure elucidation via tandem mass spectrometry (MS/MS) is a prerequisite for deciphering complex biological systems. Despite the promise of contrastive learning, existing methods operate predominantly at a coarse-grained global level. This limitation engenders a fundamental granularity mismatch, where the absence of physical fragmentation guidance obscures the causal dependencies between spectral peaks and molecular substructures. To bridge this gap, we propose Physics-Informed Fine-Grained Alignment (PiFA), a unified framework that synergizes topological semantics with fragmentation logic. Specifically, PiFA explicitly disentangles associations between spectral peaks and local cleavage substructures by reconstructing Peak-Fragment Associations. To anchor this reconstruction in chemical reality, we leverage a physics-based simulator to derive explicit peak--fragment relationships and integrate them as a Physically-Gro
    
[^153]: 超越封闭词表：持续知识追踪基准

    Beyond Closed Vocabularies:A Benchmark for Continual Knowledge Tracing

    [https://arxiv.org/abs/2612.14457](https://arxiv.org/abs/2612.14457)

    该论文提出了一个动态题目增量的持续知识追踪基准，将题目词表的可见性形式化为需要显式声明的评测协议约定，并证明在控制条件下全局词表策略与共享OOV策略的性能差异几乎为零。

    

    知识追踪旨在从教育交互序列中估计学习者的知识状态。在线平台会不断推出新的练习题目，然而标准基准很少明确规定练习的身份在时间推移中何时变得可直接访问。在相同的时间顺序数据划分下，提前构建全局题目索引与通过训练历史逐步扩展词表，会在每个评估边界上改变题目身份的暴露程度。我们通过一个动态的题目增量基准来形式化这一区别，该基准仅通过允许的训练历史来扩展可见的题目词表，并在每个任务边界上对旧题目、新可见题目和未见过的目标题目进行审查。在保持题目输入、模型容量和训练计划不变的比较实验中，全局词表策略与共享的词表外（OOV）策略之间的总体差异几乎为零，这表明题目身份的可见性是一个需要显式声明的协议约定，而不应从实验设置中推断得出。

    arXiv:2612.14457v1 Announce Type: new  Abstract: Knowledge tracing estimates learner knowledge from educational interaction sequences. Online platforms continually introduce new exercises, yet standard benchmarks rarely specify when an exercise identity becomes directly addressable over time. Under the same chronological split, building a global item index in advance versus expanding the vocabulary through training history alters identity exposure at each evaluation boundary. We formalize this distinction through a dynamic item-incremental benchmark that expands the visible item vocabulary only through permitted training history and audits old, newly visible, and unseen target items at each task boundary. Comparisons holding item inputs, model capacity, and training schedules fixed show near-zero aggregate differences between global and shared Out-Of-Vocabulary (OOV) policies, establishing that item-identity visibility is a protocol contract to declare explicitly rather than infer from
    
[^154]: EXSM：面向具身基础模型的编译式物理自模型框架

    EXSM: A Compiled Physical Self-Model Framework for Embodied Foundation Models

    [https://arxiv.org/abs/2612.14455](https://arxiv.org/abs/2612.14455)

    该论文提出EXSM，首个面向具身基础模型的编译式物理自模型框架，通过从URDF、物理定律库和控制器配置编译出可执行、带类型的自模型并进行身体-世界联合在线推断，使冻结的通用机器人策略无需目标机器人重训练即可适应新身体，并将状态估计RMSE降低4倍。

    

    通用机器人策略（视觉-语言-动作模型VLA与世界-动作模型WAM）虽然实现了广泛的语义泛化，但其依赖的具身接口十分有限，例如针对单个机器人的索引、静态URDF嵌入或黑盒适配器，这些方式需要从头重新学习力学特性，在刚性控制下失去可观测性，且会将身体变化与外部作用力相混淆。我们提出了EXSM（扩展自模型，Extended Self-Model），这是首个面向具身基础模型的编译式物理自模型框架。EXSM从机器人的URDF、物理定律库和控制器配置中编译出一个带类型、可执行的自模型，通过身体-世界联合推断进行在线更新，并在无需目标机器人重训练的情况下替换冻结宿主接口的两侧。每个物理量都携带SI单位维度、不确定性、来源追溯以及显式的功率端口归属（自身、耦合、世界），每步计算耗时低于0.21毫秒。在六个冻结的VLA和WAM模型（参数量0.9B–7.67B）上对未见过的机械臂进行测试时，EXSM将RMSE降低了4.0倍……（原文摘要在此处截断）

    arXiv:2612.14455v1 Announce Type: cross  Abstract: Generalist robot policies (VLAs and world-action models, WAMs) achieve broad semantic generalization yet rely on limited embodiment interfaces, such as per-robot indices, static URDF embeddings, or black-box adapters, that relearn mechanics from scratch, lose observability under stiff control, and conflate body changes with external forces. We present EXSM (Extended Self-Model), the first compiled physical self-model framework for embodied foundation models. EXSM compiles a typed, executable self-model from a robot's URDF, physical law library, and controller configuration, updates it online via joint body-world inference, and replaces both sides of a frozen host interface without target-robot retraining. Every quantity carries SI dimensions, uncertainty, provenance, and explicit power-port ownership (self, coupled, world) in under 0.21 ms/step. Across six frozen VLAs and WAMs (0.9B-7.67B) on held-out arms, EXSM cuts RMSE $4.0\times$--
    
[^155]: QuMUSE：基于局部测量的生成式预训练方法，用于表征量子多体基态

    QuMUSE: Generative Pretraining from Local Measurements for Characterizing Quantum Many-Body Ground States

    [https://arxiv.org/abs/2612.14451](https://arxiv.org/abs/2612.14451)

    QuMUSE是一个以局部测量为输入的生成式基础模型，通过变分自编码器与条件潜空间流模型学习统一且可复用的量子多体基态表示，从而跨越不同尺度与晶格几何的哈密顿量族实现基态表征与生成。

    

    表征量子多体基态是理解量子物质和推动量子技术发展的基础。然而，现有的大多数学习方法仍然局限于特定的哈密顿量族、系统尺寸或任务，限制了知识在不同物理系统之间的复用。我们提出了QuMUSE，这是一种以局部测量为原生形式的生成式基础模型，它从局部可观测量中学习统一且可复用的多体基态表示，面向具有可变尺度和不同晶格几何结构的哈密顿量族。QuMUSE由两部分组成：一个变分自编码器，它将可变维度的测量数据压缩为固定大小的、具有物理系统感知能力的潜空间态表示，并可解码出局部可观测量；以及一个条件潜空间流模型，它仅凭物理规格即可生成态表示。因此，这一统一的表示既支持从测量数据出发的基态表征，也支持预（原文在此处截断）……

    arXiv:2612.14451v1 Announce Type: cross  Abstract: Characterizing quantum many-body ground states is fundamental to understanding quantum matter and advancing quantum technologies. However, most existing learning methods remain specialized to a particular Hamiltonian family, system size, or tasks, limiting knowledge reuse across physical systems. We introduce QuMUSE, a local measurement-native generative foundation model that learns unified, reusable representations of many-body ground states from local observables, targeting Hamiltonian families of variable scales and lattice geometries. QuMUSE consists of a variational autoencoder that compresses variable-dimensional measurement data into a fixed-size, physical system-aware latent state representation that decodes local observables, and a conditional latent flow model that generates state representations from physical specifications alone. Therefore, one unified representation supports both characterization from measurements and pred
    
[^156]: 双重审视：面向视觉自我反思的可验证感知数据与多轮GRPO

    Double Take: Verifiable Perception Data and Multi-Turn GRPO for Visual Self-Reflection

    [https://arxiv.org/abs/2612.14444](https://arxiv.org/abs/2612.14444)

    本文为Qwen2.5-VL-7B构建了可验证感知数据集VeriPercept-9k以及涵盖SFT与GRPO的强化学习训练流程，在不损害通用能力的前提下显著提升了模型的视觉自我反思能力，使BLINK宏平均准确率提升3.7个百分点。

    

    训练视觉语言模型对其答案进行批判和修订，需要可验证的感知问题以及覆盖整个训练循环的强化学习方案。我们为Qwen2.5-VL-7B-Instruct构建了这两者。VeriPercept-9k包含9,000个带有可检验标签的单图像问题，涵盖九个任务，遵循LIVR方案从八个公开数据集构建，并针对基础模型的难度进行了画像分析。SFT-Mix将FIRE反馈对话重新组织为答案精炼、批评家和单轮三种视角，并用LVLM-NLF和VQA数据重新平衡；微调后的模型在八个通用基准中的七个上与基础模型的差距保持在1.3分以内。在VeriPercept-9k上进行单轮GRPO训练，将BLINK在13个子任务上的宏平均准确率从60.3%提升到64.0%（+3.7分，95%置信区间[1.6, 5.8]）。该增益主要来自九个训练过的任务类型（+5.2；未见过的类型+0.4），并且在基础模型输出可解析的题目上依然成立（总体+2.8，p=0.014；训练过的类型上+3.8）。

    arXiv:2612.14444v1 Announce Type: cross  Abstract: Training a vision-language model to critique and revise its answers needs verifiable perception problems and a reinforcement-learning recipe for the whole loop. We build both for Qwen2.5-VL-7B-Instruct. VeriPercept-9k contains 9,000 single-image problems with checkable labels over nine tasks, built from eight public datasets following the LIVR recipe and profiled for base-model difficulty. SFT-Mix recasts FIRE feedback dialogues into answer-refinement, critic and single-turn views, rebalanced with LVLM-NLF and VQA data; the fine-tuned model stays within 1.3 points of the base model on seven of eight general benchmarks. Single-turn GRPO on VeriPercept-9k raises BLINK macro accuracy over 13 subtasks from 60.3% to 64.0% (+3.7 points, 95% CI [1.6, 5.8]). The gain comes from the nine trained task types (+5.2; held-out types +0.4), and it holds on items where the base model's output parses (+2.8 overall, p=0.014; +3.8 on trained types, p=0.0
    
[^157]: 动力学监督的连续动作学习

    Dynamics-Supervised Continuous Action Learning

    [https://arxiv.org/abs/2612.14443](https://arxiv.org/abs/2612.14443)

    本文提出DSAL方法，首次将连续性引入监督层，利用常微分方程的闭式解析解作为任意时刻无积分误差的监督信号，解决机器人模仿学习中连续动作学习的问题。

    

    机器人模仿学习通常监督离散的动作样本，而物理执行却是一个连续的动力学过程。这引出了一个根本性问题：策略是否应该转而学习连续的动作动力学，以及连续性应该在哪个层级进入动作学习？现有的连续动作学习要么在表示层引入连续性，将表达能力限制在预设的函数族中；要么在生成层引入连续性，顺序的数值积分会带来延迟和误差累积。我们提出动力学监督的连续动作学习（DSAL），将连续动力学演化视为比离散样本更根本的学习对象，并首次将连续性置于监督层。通过用常微分方程对动作演化进行建模，DSAL 使用其闭式解析解作为在任意查询时刻都无积分误差的监督信号。

    arXiv:2612.14443v1 Announce Type: cross  Abstract: Robot imitation learning typically supervises discrete action samples, whereas physical execution is a continuous dynamical process. This raises a fundamental question: should policies learn continuous action dynamics instead, and at which level should continuity enter action learning? Existing continuous action learning introduces continuity at either the representation level, restricting expressiveness to preset function families, or the generation level, where sequential numerical integration incurs latency and error accumulation. We propose Dynamics-Supervised Continuous Action Learning (DSAL), positing continuous dynamical evolution as a more fundamental learning object than discrete samples and placing continuity at the supervision level for the first time. Modeling action evolution with an ordinary differential equation, DSAL uses its closed-form analytic solution as integration-error-free supervision at arbitrary query times. T
    
[^158]: 基于CTC的词元到帧知识蒸馏用于端到端语音翻译

    CTC-Based Token-to-Frame Knowledge Distillation for End-to-End Speech Translation

    [https://arxiv.org/abs/2612.14442](https://arxiv.org/abs/2612.14442)

    该论文提出一种基于CTC对齐的词元到帧跨模态知识蒸馏框架，将文本词元与语音帧细粒度对齐，从而实现从文本编码器到语音编码器的细粒度语义知识迁移，提升端到端语音翻译效果。

    

    端到端语音翻译（ST）依赖语音编码器来捕获用于目标语言生成的语义信息。尽管预训练语音编码器能提供强大的声学表征，但与在大规模文本数据上训练的文本编码器相比，它们通常包含较少的语义知识。从文本编码器进行知识蒸馏（KD）为将这类知识迁移到语音编码器提供了一种有前景的方法。然而，由于语音帧与文本词元之间缺乏细粒度对齐，现有方法主要依赖序列级表征，并丢弃了词元级的语义特征。在这项工作中，我们提出了一种用于语音翻译的基于CTC的词元到帧跨模态知识蒸馏框架。我们利用由连接主义时序分类（CTC）导出的对齐概率将文本词元与语音帧对齐，随后引入帧级知识蒸馏目标以实现细粒度的语义知识迁移，并进一步将其与……相结合（原文在此处截断）。

    arXiv:2612.14442v1 Announce Type: cross  Abstract: End-to-End Speech Translation (ST) relies on speech encoders to capture semantic information for target-language generation. Although pre-trained speech encoders provide strong acoustic representations, they often contain less semantic knowledge than text encoders trained on large-scale text data. Knowledge Distillation (KD) from text encoders offers a promising approach to transfer such knowledge to speech encoders. However, existing methods mainly rely on the sequence-level representations and discard token-level semantic features due to the lack of fine-grained alignment between speech frames and text tokens. In this work, we propose a CTC-based token-to-frame cross-modal KD framework for ST. We use alignment probabilities derived from Connectionist Temporal Classification (CTC) to align text tokens with speech frames. We then introduce a frame-level KD objective for fine-grained semantic knowledge transfer and further combine it wi
    
[^159]: SATO：将标准作业程序转化为单人工作单的调度框架

    SATO: A Scheduling Harness for Turning SOPs into Single-Worker Work Orders

    [https://arxiv.org/abs/2612.14434](https://arxiv.org/abs/2612.14434)

    SATO是一个利用通用大语言模型将标准作业程序转化为单人工作单的调度框架，能在八小时班次限制下智能安排批次间的任务切换与安全暂停点，将固态发酵准备的排程从六个班次优化压缩到五个。

    

    标准作业程序（SOP）描述的是单个流程，但在多个批次之间分配工作时，需要决策工人何时可以切换任务，以及每个批次可以在哪里安全暂停。在这项工作中，我们开发了"SOPs through AI To Orders"（SATO），这是一个面向通用大语言模型的调度框架，用于在多个批次间分配单个工人的准备阶段工作。该框架根据审核过的SOP节点和请求的批次数量，识别出能够保持可行延续的班次选项，然后将模型的选择转化为针对各批次的具体工作单。以固态发酵准备为例，我们调度了十一个批次，包含241个节点实例和37小时40分钟的动手劳动。在八小时班次限制下，经批准的过夜暂停将排程从六个班次减少到五个班次。在周末前完成还缩短了准备用电的分摊时间窗口，重新分配了相同的持续……（原文摘要在此处截断）

    arXiv:2612.14434v1 Announce Type: new  Abstract: Standard operating procedures (SOPs) describe individual processes, but assigning work across batches requires decisions about when a worker can switch tasks and where each batch can safely pause. In this work, we developed SOPs through AI To Orders (SATO), a scheduling harness for general-purpose large language models that assigns one worker's setup phase across batches. From reviewed SOP nodes and requested batch counts, the harness identifies shift options that preserve a feasible continuation, then translates model selections into batch-specific work orders. Using solid-state fermentation setup as an example, we scheduled eleven batches comprising 241 node instances and 37 h 40 min of hands-on labor. Under an eight-hour shift limit, an approved overnight pause reduced the schedule from six shifts to five. Finishing before the weekend also shortened the window over which setup electricity is attributed, re-distributing the same contin
    
[^160]: 相同的检查点，不同的判定：对遗忘评估方式的审计

    Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated

    [https://arxiv.org/abs/2612.14433](https://arxiv.org/abs/2612.14433)

    该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。

    

    诸如TOFU之类的机器遗忘基准在统计检验无法将模型与从未见过该数据的模型区分开来时，便宣布该模型已经“遗忘”了某些数据。这样的判定本不应依赖于检验读取了模型输出的多少内容，但实际上却存在这种依赖。在官方评估器的输出上，当读取全部二十位待遗忘作者时，TOFU发布的NPO检查点未能通过测试；而当读取几乎任意两位作者时（190对中的189对），它却能通过测试。在全部398个公开的TOFU检查点上，以及在FIUBench上，较小的评估会通过那些被较大评估拒绝的模型，反之则不然。遗忘本质上是一种等价性主张，然而这些基准却在检验未能发现差异时便推定遗忘成立；举证责任落在了评估上，而评估看到的越少，它判定的“遗忘”就越多。我们进一步确认了这一解释的三个预测：只有将不显著检验视为通过的规则会随评估规模缩小而放宽；携带这种规则的……

    arXiv:2612.14433v1 Announce Type: cross  Abstract: Unlearning benchmarks such as TOFU declare that a model has forgotten some data when a statistical test fails to tell it apart from a model that never saw the data. Such a verdict should not depend on how much of the model's output the test reads. It does. On the official evaluator's outputs, TOFU's released NPO checkpoint fails the test when all twenty forget authors are read and passes when almost any two are (189 of the 190 pairs). Across all 398 public TOFU checkpoints, and on FIUBench, smaller evaluations pass models that larger ones reject, and not the other way round. Forgetting is a claim of equivalence, yet the benchmarks presume it whenever a test fails to find a difference; the burden of proof falls on the evaluation, and the less it sees, the more forgetting it finds. We confirm three further predictions of this account: only rules that count a non-significant test as a pass loosen as evaluations shrink; carrying such a rul
    
[^161]: ShadowSched：利用生产环境内影子仿真持续优化LLM调度

    ShadowSched: Optimizing LLM Scheduling Continually with In-Production Shadow Simulation

    [https://arxiv.org/abs/2612.14428](https://arxiv.org/abs/2612.14428)

    ShadowSched通过将生产网关请求复制到全规模CPU模拟集群进行影子仿真验证，持续自动调优阿里云百炼各集群的LLM请求调度策略，解决了仿真验证不可靠与策略更新滞后于生产的问题。

    

    本文首次对阿里云百炼（全球最大的模型即服务提供商之一）所部署的集群内LLM请求调度策略进行了大规模特征分析。我们发现策略开发中缺失的一个关键要求：每个集群的策略必须在生产规模上持续进行定制与验证。然而，人工开发速度缓慢，且小规模测试平台无法忠实地复现线上性能，导致策略更新滞后于生产环境。我们提出了ShadowSched，它在全规模的、基于CPU的模拟集群上持续自动调优每个集群的策略，并解决了两个挑战。首先，仅依赖仿真进行验证是不可靠的：与生产环境的偏差可能产生损害线上服务效果的策略。ShadowSched通过生产环境内的影子仿真来验证策略，将网关请求复制到模拟集群以检查保真度并比较候选策略。这是切实可行的：LLM请求……

    arXiv:2612.14428v1 Announce Type: cross  Abstract: This paper provides the first large-scale characterization of deployed intra-cluster LLM request scheduling policies at Alibaba Bailian, one of the world's largest model-as-a-service providers. We find a missing requirement for policy development: each cluster's policy must be customized and validated continually, at production scale. However, manual development is slow and small-scale testbeds cannot faithfully reproduce online performance, so policy updates lag behind production.   We present ShadowSched, which continually autotunes per-cluster policies on full-scale, CPU-based simulated clusters, addressing two challenges. First, simulation-only validation is unreliable: deviations from production can yield policies that hurt online serving. ShadowSched validates policies via in-production shadow simulation, replicating gateway requests to simulated clusters to check fidelity and compare candidates. This is practical: LLM requests a
    
[^162]: NablaEngine：面向机器人的凸软接触动力学精确梯度高效可微仿真

    NablaEngine: Efficient Differentiable Simulation with Exact Gradients of Convex Soft-Contact Dynamics for Robotics

    [https://arxiv.org/abs/2612.14423](https://arxiv.org/abs/2612.14423)

    NablaEngine 是一个 GPU 物理引擎，通过收敛接触求解的隐式微分与碰撞几何逐位重放相结合，为 MuJoCo 凸软接触动力学提供精确梯度的高效可微仿真，且现有 MuJoCo 模型无需修改即可直接使用。

    

    可微仿真有望通过直接对动力学进行优化，使机器人学习、规划和系统辨识更加高效。在实践中，接触梯度可能计算代价高昂、所针对的接触模型与仿真所用模型不一致、在接触发生前缺乏信息量，并且在刚性动力学或接触切换情况下难以使用。这些挑战促使了平滑模型和基于采样的方法的出现。我们提出了 NablaEngine，一个面向 MuJoCo 凸软接触动力学的 GPU 物理引擎。我们将收敛接触求解的隐式微分与碰撞几何的逐位重放、每个世界使用一个 warp 的前向计算、以及运行整个控制步伴随运算的单个内核相结合。精确的反向传播可对前向动力学关于状态、控制和物理参数进行求导，且受支持的 MuJoCo 模型无需任何修改即可直接运行。在人形机器人基准测试中，前……

    arXiv:2612.14423v1 Announce Type: cross  Abstract: Differentiable simulation promises to make robot learning, planning and system identification more efficient by optimizing directly through dynamics. In practice, contact gradients can be expensive to compute, computed for a different contact model than the one used for simulation, uninformative before contact, and difficult to use through stiff dynamics or contact transitions. These challenges have motivated smoothed models and sampling-based methods. We introduce NablaEngine, a GPU physics engine for MuJoCo's convex soft-contact dynamics. We combine implicit differentiation of the converged contact solve with bitwise replay of collision geometry, a one-warp-per-world forward pass, and a single kernel that runs the adjoint of a whole control step. The exact backward pass differentiates the forward dynamics with respect to states, controls and physical parameters, and supported MuJoCo models run unchanged. On a humanoid benchmark, forw
    
[^163]: HiDraft：基于层级式草稿KV缓存的长上下文投机解码

    HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV

    [https://arxiv.org/abs/2612.14420](https://arxiv.org/abs/2612.14420)

    HiDraft提出了一种无需训练、无损的长上下文投机解码方法，通过目标模型注意力选择远处上下文页面并配合层级式草稿KV缓存（未选中页面存于主机DRAM），让滑动窗口草稿模型在保持原有内存和时间开销的同时获取远处上下文，解码速度最高提升2.6倍。

    

    投机解码中的草稿模型已转向使用滑动窗口注意力，以限制其在长上下文场景下的KV内存占用和草稿生成时间，但窗口无法读取远处的上下文，导致在256K token时接受长度最多下降43%。我们提出了HiDraft，这是一种无需训练、无损的方法，能够在保持滑动窗口草稿模型的内存占用和草稿生成时间的前提下，使其获取远处的上下文信息。在每次验证过程中，由目标模型的注意力机制选择草稿模型需要读取的远处上下文页面，而层级式草稿KV缓存则将未被选中的页面保存在主机DRAM中，并在验证运行的同时获取被选中的页面。在十一个草稿-目标模型对的实验中，HiDraft的解码速度比滑动窗口最快提升2.6倍，并将DFlash2相对于目标模型的平均加速比从2.82倍提升至4.04倍。它还能增强长上下文场景下的全注意力草稿模型，使DSpark在256K token时的解码速度提升45%。在并发服务中，HiDraft可支持的请求数量提升2.2倍。

    arXiv:2612.14420v1 Announce Type: new  Abstract: Speculative decoding drafters have moved to sliding-window attention to bound their KV memory and drafting time at long context, but a window cannot read distant context, and acceptance length falls by up to 43% at 256K tokens. We present HiDraft, a training-free, lossless method that gives a sliding-window drafter distant context at the memory and drafting time of its window. In every verification pass, the target's attention selects the pages of distant context that the drafter reads, and a hierarchical drafter KV keeps unselected pages in host DRAM and fetches selected ones while verification runs. Across eleven drafter-target pairs, HiDraft decodes up to 2.6x faster than the sliding window, and it raises the mean speedup of DFlash2 over the target from 2.82x to 4.04x. It also enhances full-attention drafters at long context, making DSpark decode 45% faster at 256K tokens. In concurrent serving, HiDraft supports 2.2x more requests tha
    
[^164]: 大语言模型可以在权重空间中编辑机器人策略

    Large Language Models Can Edit Robot Policies in Weight Space

    [https://arxiv.org/abs/2612.14417](https://arxiv.org/abs/2612.14417)

    提出了EDIT框架，让大语言模型在推理时直接修改已部署机器人运动策略的权重，无需重新训练即可产生新行为并从传感器或执行器故障中恢复。

    

    最近的研究表明，大语言模型可以在无需反向传播的情况下直接编辑神经网络权重。然而，这一能力在机器人控制领域很大程度上尚未被探索，而机器人策略必须通过连续的物理交互来运行。在此，我们提出了EDIT（在推理时编辑已部署策略），这是一个大语言模型无需重新训练即可直接修改已部署运动策略权重的框架。EDIT建立在机器人基础模型中常见的双系统架构之上，该架构将高层推理（系统2）与底层控制（系统1）配对。系统1通常在部署后保持固定，而EDIT使系统2能够根据物理条件或任务需求的变化来修改系统1的权重。我们在仿真运动任务上评估了EDIT，结果表明它可以产生训练中从未学习过的行为，并恢复因传感器或执行器故障而退化的运动能力。

    arXiv:2612.14417v1 Announce Type: cross  Abstract: Recent studies show that large language models can directly edit neural network weights without backpropagation. However, this capability remains largely unexplored in robot control, where policies must operate through continuous physical interaction. Here, we introduce EDIT (Editing Deployed Policies at Inference Time), a framework in which a large language model directly modifies the weights of a deployed locomotion policy without retraining. EDIT builds on the dual-system architecture common in robot foundation models, which pairs high-level reasoning (System 2) with low-level control (System 1). Whereas System 1 typically remains fixed after deployment, EDIT enables System 2 to modify its weights in response to changes in physical conditions or task requirements. We evaluate EDIT on simulated locomotion tasks and show that it can produce behaviors never learned during training and restore locomotion degraded by sensor or actuator f
    
[^165]: Transformal：迈向真实场景下语义忠实的形式化仓库翻译

    Transformal: Towards Semantically Faithful Formal Repository Translation in the Wild

    [https://arxiv.org/abs/2612.14408](https://arxiv.org/abs/2612.14408)

    该论文提出了无需参考答案的基于反例的忠实性度量方法（CEF），并构建了由四阶段程序分析工具支持的 LLM 智能体 Transformal，用于检验形式化仓库在不同证明系统之间翻译的语义忠实性。

    

    大型已验证的形式化开发成果分散在采用不同逻辑的证明系统（如 Coq、Isabelle 和 Lean）中。形式化仓库翻译使得这些成果能够跨系统复用，但检查翻译的忠实性（即翻译是否保留了源文本的含义）十分困难。现有的大多数忠实性度量标准是在单一逻辑内将语句与参考答案或非正式描述进行比对，因此无法直接应用于翻译场景。为了弥补这一空白，我们提出了基于反例的忠实性（CEF），这是一种无需参考答案的度量方法，它将忠实性检查转化为反例查找问题。一个反例由源端和目标端的输入组成，它们在语义上表示同一个对象，但会产生不相容的观察结果。为了使反例搜索更加可靠和高效，我们构建了 Transformal，这是一个由四个阶段的程序分析工具所支持的 LLM 智能体。这些阶段提取依赖关系……

    arXiv:2612.14408v1 Announce Type: cross  Abstract: Large verified developments are scattered across proof systems with different logics, such as Coq, Isabelle, and Lean. Formal repository translation enables their reuse across systems, but checking translation faithfulness, i.e., whether a translation preserves the meaning of its source, is difficult. Most existing faithfulness metrics check a statement against a reference or an informal description within a single logic, so they do not directly apply to translation. To bridge this gap, we propose counterexample-based faithfulness (CEF), a reference-free metric that reduces faithfulness checking to counterexample finding. A counterexample consists of source and target inputs that semantically represent the same object but lead to incompatible observations. To make counterexample search more reliable and efficient, we build Transformal, an LLM agent supported by four stages of program-analysis tools. The stages extract dependencies and 
    
[^166]: 面向基于截图执行操作的视觉语言智能体的安全门控

    Safety Gates for Vision Language Agents That Act on Screenshots

    [https://arxiv.org/abs/2612.14401](https://arxiv.org/abs/2612.14401)

    该论文提出一种两阶段视觉安全门控，利用快速图像-文本编码器处理明确情况、仅将模糊点击交由视觉验证器，并通过“学习后测试”校准路由阈值，确保视觉语言智能体实际执行的意外点击以高概率低于设定的风险限制。

    

    基于截图控制计算机的视觉语言智能体经常会点击错误的元素。现有的防护机制虽然会在执行前检查点击操作，但它们只报告基准测试准确率而没有对实际执行的错误率进行约束，且每一步都需要调用一个缓慢的视觉语言模型。我们研究了一种两阶段视觉门控机制，它要么执行点击操作，要么将其保留等待用户确认。快速的图像-文本编码器通过检查局部裁剪区域直接处理明确的情况，仅将边界模糊的点击转交给单次通过的视觉验证器处理。通过在校准集上使用“学习后测试”方法，我们联合选择路由阈值，使实际执行的意外点击以高概率保持在选定的风险限制之下。在ScreenSpot-v2点击定位任务上（针对普通误点击而非标注的有害行为，分别从整体和状态修改指令两个角度进行分析），经过校准的级联系统在多次校准抽样中都强制执行了其风险限制，而简单的阈值方法和期望风险保形风险控制方法则无法做到这一点。

    arXiv:2612.14401v1 Announce Type: cross  Abstract: Vision language agents that control computers from screenshots often click the wrong element. Existing guardrails check clicks before execution, yet report benchmark accuracy without bounding executed error rates and call a slow vision language model on every step. We study a two-stage visual gate that executes a click or holds it for user confirmation. A fast image-text encoder inspects local crops to resolve clear cases directly, deferring only borderline clicks to a single-pass visual verifier. Using Learn then Test on a calibration split, we select routing thresholds jointly so executed unintended clicks stay below a chosen risk limit with high probability. On ScreenSpot-v2 click grounding (ordinary misclicks rather than labeled harms, analyzed overall and on state-modifying instructions), the calibrated cascade enforces its risk limit across repeated calibration draws where naive thresholding and expected-risk conformal risk contr
    
[^167]: 跨数据平台授权编译的四边界保障

    Four-Boundary Assurance for Authorization Compilation Across Data Platforms

    [https://arxiv.org/abs/2612.14398](https://arxiv.org/abs/2612.14398)

    该论文提出 4BAC 框架，通过在 Cedar 语义、可执行目标模型、运行中求值器以及随时间演化的已部署授权状态这四个边界上进行一致性验证，确保授权策略在跨平台编译翻译与部署权限漂移过程中语义保持不变。

    

    当编译器将授权策略翻译到新的数据平台时，或当已部署的权限发生漂移时，授权策略的含义可能会发生改变。我们提出了授权编译的四边界保障（4BAC）。对于有限集合的请求，该方法将预期决策与 Cedar 语义、可执行的目标模型以及运行中的求值器进行核对，同时还会随时间推移将已安装的授权状态与经过验证的部署计划进行比对。我们的实现 authz-verify 使用经过 Lean 形式化验证的验证器来执行结构性策略翻译和基于授权（grant）的强制执行，并包含针对类型化行级策略的扩展。证明从被采纳的 Cedar 抽象语法树开始，并信任文本解析器。Apache Ranger 在全部 122,880 个生成的请求上均与预期决策一致；固定的 PostgreSQL 和开源 Unity Catalog 测试环境分别就八个和四个决策达成一致；Snowflake 和托管版 Databricks 的结果则属于开发阶段的证据（原文在此处截断）。

    arXiv:2612.14398v1 Announce Type: cross  Abstract: An authorization policy can change meaning when a compiler translates it for a new data platform or when deployed privileges drift. We present Four-Boundary Assurance for Authorization Compilation (4BAC). For a finite set of requests, it checks intended decisions against Cedar semantics, an executable target model, and a running evaluator. It also compares installed authorization state with the checked deployment plan over time. Our implementation, authz-verify, uses Lean-verified validators for structural policy translation and grant-based enforcement, with an extension for typed row policies. The proof starts at the admitted Cedar abstract syntax tree and trusts the text parser. Apache Ranger agreed with the expected decisions on all 122,880 generated requests. Pinned PostgreSQL and open-source Unity Catalog fixtures agreed on eight and four decisions, respectively. Snowflake and managed Databricks results are development evidence be
    
[^168]: 超视距空战仿真中跨时间边界的自适应策略编排

    Adaptive Policy Orchestration Across Temporal Boundaries in BVR Air-Combat Simulation

    [https://arxiv.org/abs/2612.14393](https://arxiv.org/abs/2612.14393)

    本文在部分可观测的超视距空战仿真器中对回合内与回合间两种时间边界的自适应策略切换进行了配对研究，通过定时分层有限状态机（T-HFSM）与显式共享状态契约实现回合内保持状态的策略交接，并采用贝叶斯方法实现回合间策略适配。

    

    多智能体领域中的自适应控制面临一个根本性的设计选择：是选择在回合中途切换策略以获得快速的战术响应能力，还是在重复对抗的回合之间、待完整轨迹证据可用后再进行切换。当候选策略维护各自的私有时间状态且早期传感器历史仍不明确时，回合中途切换往往非常脆弱。我们在一个部分可观测的超视距（BVR）空战仿真器中对这两种时间边界进行了配对研究，其中的交战耦合了雷达跟踪、导弹使用和防御机动。对于回合内自适应，我们将学习得到的策略和脚本策略蒸馏为受显式共享状态契约约束的定时分层有限状态机（T-HFSM），从而实现由因果序列路由器和分布外（OOD）不确定性门控管理的、保持状态的策略交接。对于回合间自适应，我们将回合级的贝叶斯方法……

    arXiv:2612.14393v1 Announce Type: new  Abstract: Adaptive control in multi-agent domains faces a fundamental design choice: whether to switch policies mid-episode for rapid tactical responsiveness, or between episodes in a repeated match once full-trajectory evidence is available. Switching mid-episode is notoriously brittle when candidate policies maintain private temporal state and early sensor histories remain ambiguous. We present a paired study of both temporal boundaries in a partially observed beyond-visual-range (BVR) air-combat simulator, where engagements couple radar tracking, missile employment, and defensive maneuvering. For within-episode adaptation, we distill learned and scripted policies into timed hierarchical finite-state machines (T-HFSMs) bound by an explicit shared state contract, enabling state-preserving handoffs governed by a causal sequence router and an out-of-distribution (OOD) uncertainty gate. For cross-episode adaptation, we pair episode-level Bayesian op
    
[^169]: ASAP-3R：迈向几何基础模型中无需训练的极端稀疏化

    ASAP-3R: Towards Training-Free Extreme Sparsity in Geometric Foundation Models

    [https://arxiv.org/abs/2612.14391](https://arxiv.org/abs/2612.14391)

    提出无需训练的方法ASAP-3R，通过将相似查询聚类并让每个查询仅关注其所属簇的最关键键，实现几何基础模型全局注意力的极端稀疏化，在DA3和VGGT-Ω上达到最先进或具竞争力的精度。

    

    几何基础模型能够为数百个视角预测相机参数和密集几何信息，但其全局注意力的开销随视角数量呈二次方增长。在本工作中，我们对全局注意力进行了分析，发现几何基础模型的注意力模式是特定于查询的：每个查询只关注属于自己的少数最关键的键（即对该查询注意力权重最高的键）。而采用固定模式（如网格）来选择键的方法，无法针对每个查询的最关键键。我们的分析揭示了这些最关键的键十分重要，在不同的注意力头中扮演着不同的角色，并且会被相似的查询所共享。基于这些发现，我们提出了ASAP-3R，这是一种无需训练的方法，它对相似的查询进行聚类，并让每个查询关注其所属簇的最关键键。在Depth Anything 3 (DA3)和VGGT-Ω上，当每个查询关注时，ASAP-3R在现有的无需训练稀疏化方法中达到了最先进或具有竞争力的精度。

    arXiv:2612.14391v1 Announce Type: cross  Abstract: Geometric foundation models predict cameras and dense geometry for hundreds of views, but the cost of their global attention grows quadratically with the number of views. In this work, we analyze global attention and find that attention patterns are query-specific for geometric foundation models: each query attends to its own few top keys, the keys with the highest attention weights for that query. Methods that choose keys by a fixed pattern, such as a grid, do not target each query's top keys. Our analysis reveals that the top keys are important, play different roles in each head, and are shared by similar queries. Guided by these findings, we propose ASAP-3R, a training-free method that clusters similar queries and lets each query attend to the top keys of its cluster. On Depth Anything 3 (DA3) and VGGT-$\Omega$, ASAP-3R achieves state-of-the-art or competitive accuracy among prior training-free sparse methods when each query attends
    
[^170]: Loom：利用现场部署的智能音箱实现可扩展的神经网络户型图推断

    Loom: Leveraging In-situ Smart Speakers for Scalable Neural Floorplan Inference

    [https://arxiv.org/abs/2612.14390](https://arxiv.org/abs/2612.14390)

    Loom是首个无需用户主动干预、仅利用家用智能音箱的稀疏静态声学信号，并通过物理引导的条件生成模型与代理网络建模声学传播来推断室内户型图的神经推断系统。

    

    准确的室内户型图是新兴智能家居应用的基础。然而，获取这种几何结构信息通常依赖于侵入式的专用硬件或主动的众包扫描，使得大范围普及变得不切实际。在本文中，我们提出了Loom，这是首个无需任何用户主动干预、仅利用现场部署的商用智能音箱即可恢复房间几何结构的神经户型图推断系统。然而，将稀疏且静态的声学信号转化为几何边界是一个高度模糊的病态逆问题。Loom通过三项核心创新突破了这一物理障碍。首先，我们将布局重建形式化为一个物理引导的条件生成任务，其核心是设计了一个代理网络来建模声学传播并约束结构搜索空间。其次，我们机会性地利用移动交互产生的信道作为动态声学观测，从而解锁多视角（摘要在此处被截断）

    arXiv:2612.14390v1 Announce Type: cross  Abstract: Accurate indoor floorplans are foundational for emerging smart home applications. Yet, acquiring this geometry typically relies on intrusive dedicated hardware or active crowdsourced scanning, rendering widespread adoption impractical. In this paper, we present Loom, the first neural floorplan inference system that recovers room geometry using in-situ, commodity smart speakers without any active user intervention. However, translating sparse, stationary acoustic signals into geometric boundaries is a highly ambiguous, ill-posed inverse problem. Loom breaks this physical barrier through three core innovations. First, we formulate the layout reconstruction as a physics-guided conditional generation task. At its core, we design a proxy network to model acoustic propagation and constrain the structural search space. Second, we opportunistically leverage channels from mobile interactions as dynamic acoustic observations, unlocking multi-vie
    
[^171]: RoboMemo：面向长时程视觉-语言-动作策略的语义引导在线记忆

    RoboMemo: Semantic-Guided Online Memory for Long-Horizon Vision-Language-Action Policies

    [https://arxiv.org/abs/2612.14388](https://arxiv.org/abs/2612.14388)

    RoboMemo提出了一种语义引导的在线记忆框架，通过轻量级状态头预测任务相关变化的出现时机，并将记忆维护与策略执行相耦合，从而解决长时程操作中非马尔可夫性的记忆记录与利用问题。

    

    长时程操作本质上是非马尔可夫的，因为成功执行依赖于当前输入中已不再可观测的任务相关事件。虽然记忆增强型策略能够保留过去的经验，但大多数动作仅仅是移动机器人，只有少数引起任务相关变化的动作才值得进行记忆更新。有效维护和利用语义引导的在线记忆带来了两个相互耦合的挑战：识别观测流何时提供了足以记录此类变化的证据，以及如何将保留的历史转化为可用于后续执行的可操作上下文。我们提出RoboMemo，这是一个将记忆维护与策略执行相耦合的语义引导在线记忆框架。在记忆维护方面，一个轻量级的状态头利用当前和之前的动作块来预测任务相关变化的证据何时可能出现，同时执行控制器对……（摘要原文在此处截断）

    arXiv:2612.14388v1 Announce Type: cross  Abstract: Long-horizon manipulation is inherently non-Markovian, as successful execution depends on task-relevant events that are no longer observable in the current input. While memory-augmented policies retain past experience, most actions merely move the robot, and only the few that cause a task-relevant change warrant a memory update. Effectively maintaining and utilizing semantic-guided online memory raises two coupled challenges: identifying when the observation stream provides sufficient evidence to record such a change, and how the retained history can be turned into actionable context for subsequent execution. We introduce RoboMemo, a semantic-guided online memory framework that couples memory maintenance with policy execution. For memory maintenance, a lightweight Status Head uses the current and preceding action chunks to anticipate when evidence of a task-relevant change is likely to emerge, while an execution controller localizes th
    
[^172]: GMM-RAG：一种通过图增强与统一多模态嵌入实现的跨模态检索增强生成框架

    GMM-RAG:A Cross-Modal Retrieval-Augmented Generation Framework via Graph Enhancement and Unified Multimodal Embedding

    [https://arxiv.org/abs/2612.14382](https://arxiv.org/abs/2612.14382)

    该论文提出GMM-RAG框架，通过知识图谱增强与统一多模态嵌入，将文本、图像、视频等多种模态映射到共享高维语义空间，弥合跨模态语义鸿沟，从而提升检索增强生成的跨模态检索精度。

    

    检索增强生成（RAG）已成为提升大语言模型（LLM）事实准确性与可解释性的强大范式。然而，现有RAG框架主要集中于单模态（纯文本）检索，未能充分挖掘多模态数据的隐式特征与关系特征。为解决这一局限，我们提出了GM-RAG，一种新颖的基于知识图谱增强与统一多模态嵌入的跨模态检索增强生成框架。在该框架中，我们引入了一个新颖的统一多模态嵌入模块，利用最先进的开源多模态嵌入模型，将文本、图像和视频等多种模态无缝映射到一个共享的高维语义空间中。这种统一表示有效弥合了跨模态语义鸿沟，实现了异构数据类型之间直接而精确的相似度计算。

    arXiv:2612.14382v1 Announce Type: new  Abstract: Retrieval-Augmented Generation (RAG) has emerged as a powerful paradigm for enhancing the factual accuracy and interpretability of Large Language Models (LLMs). However, existing RAG frameworks predominantly focus on unimodal (text-only) retrieval, failing to fully exploit the implicit and relational features of multimodal data. To address this limitation, we propose GM-RAG, a novel Cross-Modal Retrieval-Augmented Generation Framework with Knowledge Graph Enhancement and Unified Multimodal Embedding. Within this framework, a novel Unified Multimodal Embedding module is introduced, which leverages state-of-the-art open-source multimodal embedding models to seamlessly map diverse modalities - including text, images, and videos - into a shared, high-dimensional semantic space. This unified representation effectively bridges the cross-modal semantic gap, enabling direct and precise similarity calculations between heterogeneous data types. Fu
    
[^173]: 以数据集为策略：通过智能体式组合实现灵巧操作的泛化

    Dataset as Policy: Generalizing Dexterity through Agentic Composition

    [https://arxiv.org/abs/2612.14378](https://arxiv.org/abs/2612.14378)

    提出DaP框架，将300小时人类遥操作演示切分为接触片段并构建图结构，由基于大语言模型的编程智能体在图上规划路径并改编、组合这些接触运动，从而无需重新采集演示或训练即可将灵巧操作泛化到新任务。

    

    模仿学习已经让多指机器人手具备了精细操作能力，但每遇到新物体、新场景或新任务，仍然需要重新采集遥操作演示并进行进一步训练。基于大语言模型的编程智能体无需机器人数据即可遵循新指令，却难以生成灵巧操作所需的富含接触的手指运动。我们提出了“数据集即策略”：由编程智能体将人类演示中的接触运动进行改编与组合，形成面向新任务的程序。我们在手-物体接触发生变化处，将一个公开的、包含两只22自由度触觉灵巧手的300小时遥操作数据集切分为“接触片段”，即手抓取、操作或释放物体的短片段。手部状态相互兼容的片段被连接成图，使来自不同演示的运动能够被组合。给定一条新指令，智能体在该图上规划路径，将每个片段适配到……（原文摘要至此截断）

    arXiv:2612.14378v1 Announce Type: cross  Abstract: Imitation learning has brought fine manipulation to multi-fingered robot hands, but every new object, scene, or task still calls for new teleoperated demonstrations and further training. Coding agents built on large language models follow new instructions without robot data, yet they struggle to produce the contact-rich finger motion that dexterous manipulation requires. We present Dataset as Policy (DaP), in which a coding agent adapts and composes contact motions from human demonstrations into programs for new tasks. We segment a public 300-hour teleoperation dataset of two 22-DoF tactile hands at changes in hand-object contact into contact snippets, short segments in which a hand grasps, manipulates, or releases an object. Snippets with compatible hand states are linked into a graph, so that motions from different demonstrations can be composed. Given a new instruction, the agent plans a path on this graph, fits each snippet to the 
    
[^174]: 弥合大语言模型中心理理论与行动之间的差距

    Bridging the Gap between Theory of Mind and Action in LLMs

    [https://arxiv.org/abs/2612.14374](https://arxiv.org/abs/2612.14374)

    论文提出ToMA基准以揭示大语言模型中心理理论推断与行动选择之间的“知行差距”，并证明在行动选择中显式引入ToM信息的引导策略能有效缓解这一差距。

    

    尽管大语言模型（LLM）在心理理论（ToM）任务中展现出令人印象深刻的能力，但如何将这种社会理解转化为策略性行动仍是一个关键挑战。本文研究了ToM的“知行差距”，即模型能够推断他人的心理状态，却无法选择与这些推断一致的行动。为了评估这种差异，我们提出了心理理论到行动基准，这是一个统一框架，用于在多样化的合作与竞争场景中分析社会推理与决策之间的联系。我们的实证分析表明，正确的ToM信息并不总能转化为策略性行为，揭示了推理与行动脱节的失败模式。我们进一步提出了ToM引导策略，在行动选择过程中使ToM信息显式化。在多种模型和场景中，这些策略都有助于缓解该差距，表明社会智能……

    arXiv:2612.14374v1 Announce Type: cross  Abstract: While Large Language Models (LLMs) demonstrate impressive capabilities in Theory of Mind (ToM) tasks, translating this social understanding into strategic action remains a critical challenge. In this paper, we study the ToM Knowing-Doing Gap, where models infer the mental states of others yet fail to select actions consistent with those inferences. To evaluate the discrepancy, we introduce the Theory of Mind-to-Action (ToMA) benchmark, a unified framework for analyzing the link between social reasoning and decision making in diverse cooperative and competitive scenarios. Our empirical analysis shows that correct ToM information does not always translate into strategic behavior, revealing failure modes where reasoning is decoupled from action. We further propose ToM-guided strategies that make ToM information explicit during action selection. Across models and scenarios, these strategies help mitigate the gap, suggesting that social int
    
[^175]: StreamST：基于扩散模型的实时流式时空视频超分辨率

    StreamST: Real-Time Streaming Space-Time Video Super-Resolution with Diffusion Models

    [https://arxiv.org/abs/2612.14373](https://arxiv.org/abs/2612.14373)

    StreamST是首个基于扩散模型的实时流式时空视频超分辨率框架，通过块因果建模、单步高分辨率恢复、滚动参考记忆和图像先验蒸馏技术，实现了对连续视频流的实时空间分辨率与帧率双重提升。

    

    时空视频超分辨率（STVSR）旨在同时提升视频的空间分辨率和帧率。现有的基于扩散的方法虽然能够实现出色的恢复质量，但其高昂的推理成本限制了对连续视频流的实时处理。为了解决这一局限，我们提出了StreamST，据我们所知，这是首个面向实时流式STVSR的基于扩散的框架。StreamST通过块因果建模聚合时间上下文，以单步方式将输入帧恢复为高分辨率，并利用这些帧来指导中间帧的生成。为了充分利用来自图像超分辨率模型的空间先验，我们引入了滚动参考记忆（RRM）和图像先验蒸馏（IPD）。RRM使用图像超分辨率模型增强选定的输入帧，并确保最新的参考帧即使离开历史窗口后，仍对后续的块保持可用。IPD将空间先验从……

    arXiv:2612.14373v1 Announce Type: cross  Abstract: Space-time video super-resolution (STVSR) aims to increase both the spatial resolution and frame rate of videos. Existing diffusion-based methods achieve strong restoration quality, but their high inference cost limits real-time processing of continuous video streams. To address this limitation, we propose StreamST, to the best of our knowledge, the first diffusion-based framework for real-time streaming STVSR. StreamST aggregates temporal context through block-causal modeling, restores the input frames at high resolution in a single step, and uses them to guide intermediate frame generation. To exploit spatial priors from image super-resolution models, we introduce rolling reference memory (RRM) and image prior distillation (IPD). RRM enhances selected input frames with an image super-resolution model and keeps the latest reference available to subsequent chunks even after it leaves the history window. IPD transfers spatial priors fro
    
[^176]: Koopman流映射：用于流映射匹配的模态结构

    Koopman Flow Maps: Mode Structure for Flow Map Matching

    [https://arxiv.org/abs/2612.14356](https://arxiv.org/abs/2612.14356)

    本文提出基于Koopman模态分解的结构化参数化方法——Koopman流映射（KFM），将流映射匹配的各类标准损失函数统一到同一自洽性度量下，并在图像生成任务上以相同训练预算优于非结构化方法。

    

    我们利用动力系统与少步生成模型之间的联系，提出了Koopman流映射（Koopman Flow Maps, KFMs），这是一种由Koopman模态分解得到的、用于流映射匹配的结构化参数化方法。KFMs可以从零开始训练，并具有若干结构上的优势。我们刻画了能够用Koopman表示精确表达的流映射的类别。我们证明，用于训练非结构化流映射的标准损失函数（拉格朗日、欧拉、渐进式损失）在通过KFM参数化表达时，均源自同一个自洽性度量。该自洽性度量与动力系统的数据驱动Koopman近似中所最小化的基于不变性的目标高度一致。实证结果表明，在相同的训练预算和骨干网络架构下，KFMs在图像生成任务上优于其非结构化对应方法，这说明Koopman结构提供了更好的归纳偏置。

    arXiv:2612.14356v1 Announce Type: cross  Abstract: We exploit the connection between dynamical systems and few-step generative models to introduce Koopman Flow Maps (KFMs), a structured parametrization for flow map matching obtained from a Koopman mode decomposition. KFMs can be trained from scratch and possess several structural advantages. We characterize the class of flow maps that can be represented exactly using a Koopman representation. We show that the standard (Lagrangian, Eulerian, Progressive) loss functions used to train unstructured flow maps all arise from the same self-consistency metric when written through the KFM parametrization. This self-consistency metric closely mirrors the invariance-based objectives minimized in data-driven Koopman approximations of dynamical systems. Empirically, with matched training budgets and backbone architectures, KFMs outperform their unstructured counterparts on image generation, suggesting that the Koopman structure provides a better in
    
[^177]: DuplexWorld-Omni：日常任务中全双工视听智能体的实时基准测试

    DuplexWorld-Omni: Live benchmarking of full-duplex audio-visual agents on everyday tasks

    [https://arxiv.org/abs/2612.14354](https://arxiv.org/abs/2612.14354)

    提出了DuplexWorld-Omni基准，通过五个模拟环境中的360个三阶段任务，对全双工视听智能体在不断演变环境中的实时视听感知与工具使用能力进行评估。

    

    个人AI助手必须在与环境进行交互的同时感知并理解周围环境的变化，并且还要与用户保持持续的对话。现有的基准测试无法评估在不断演变的环境中的全双工视听交互，即助手的行为会影响后续事件和任务结果。我们提出了DuplexWorld-Omni，一个面向实时视听全双工交互的基准测试，包含跨越五个模拟环境的360个三阶段任务：计算机使用、智能家居、Minecraft、行人导航和车内辅助。每个任务通过三个阶段评估工具使用能力，并通过三个线索评估视听感知能力，要求智能体区分相关事件与干扰事件。我们扩展了τ²-bench框架，加入流式视频和交互式模拟环境，以评估持续对话过程中的视听感知和工具使用能力。

    arXiv:2612.14354v1 Announce Type: cross  Abstract: Personal AI assistants must perceive and understand changes in their surroundings while interacting with them and simultaneously maintaining a conversation with the user. Existing benchmarks do not evaluate full-duplex audio-visual interaction in evolving environments where an assistant's actions shape subsequent events and task outcomes. We introduce DuplexWorld-Omni, a benchmark for real-time audio-visual full-duplex interaction comprising 360 three-stage tasks across five simulated environments: computer use, smart homes, Minecraft, pedestrian navigation and in-car assistance. Each task evaluates tool use across three stages and audio-visual perception through three cues that require agents to distinguish relevant events from distractors. We extend the $\tau^2$-bench framework with streaming video and interactive simulated environments to evaluate audio-visual perception and tool use during ongoing conversations. The strongest audio
    
[^178]: 与你的家居数据对话：基于HomeAsk的环境传感器数据无标签问答

    Talking to Your Home's Data: Label-Free Question Answering over Ambient Sensor Data with HomeAsk

    [https://arxiv.org/abs/2612.14346](https://arxiv.org/abs/2612.14346)

    该论文提出了HomeAsk系统，通过定义人类活动检索（HART）新任务，实现用户以自然语言直接对环境式智能家居传感器数据进行无标签的问答、检索与行为判断，并能识别传感器无法回答的问题。

    

    安装了传感器的住宅中的居民及其照护者常常需要超越离散活动标签的行为洞察，例如饮食是否规律、夜间睡眠是否被打断，或者日常作息在数月间是否发生了变化。环境传感器能够连续且无干扰地捕捉这些行为，但传统的人类活动识别方法将传感器数据映射到封闭的标签集合，而现有的问答方法主要针对可穿戴设备，或假设所有问题都能从可用数据中得到解答。我们提出了人类活动检索这一新任务，即检索、解读并随时间聚合与行为的自然语言描述相匹配的传感器数据，同时明确判断家中的传感器是否能够观测到所询问的内容。我们介绍了HomeAsk，一个面向环境式智能家居传感器实现HART任务的系统。受视觉-语言模型启发，HomeAsk将未标注的传感器激活（原文摘要在此处截断）

    arXiv:2612.14346v1 Announce Type: cross  Abstract: Residents of instrumented homes and their caregivers often need insight into behavior that goes beyond discrete activity labels, such as whether meals are regular, whether nights are disrupted, or whether a routine has changed over months. Ambient sensors capture these behaviors continuously and unobtrusively, but traditional human activity recognition maps sensor data to closed label sets, and existing question-answering approaches largely target wearables or assume that every question can be answered from the available data. We formulate Human Activity Retrieval (HART), the task of retrieving, interpreting, and aggregating over time the sensor data that match a natural-language description of behavior, while explicitly determining whether a home's sensors can observe what is asked. We introduce HomeAsk, a system for HART over ambient smart-home sensors. Inspired by vision-language models, HomeAsk aligns unannotated sensor activation 
    
[^179]: RayWrist：面向冻结视觉-语言-动作模型的几何引导腕部令牌补全

    RayWrist: Geometry-Guided Wrist-Token Completion for Frozen Vision-Language-Action Models

    [https://arxiv.org/abs/2612.14342](https://arxiv.org/abs/2612.14342)

    RayWrist提出一种几何引导的适配器方法，通过以工具为中心的裁剪和沿腕部相机光线聚合空间特征，为冻结的视觉-语言-动作模型补全缺失的腕部令牌，无需深度传感或额外相机，且在LIBERO基准上超越原生微调性能。

    

    预训练的视觉-语言-动作模型严重依赖腕部视角，而腕部视角在部署时可能不可用。我们提出RayWrist，这是一个学习型适配器，能够在保持预训练视觉编码器和策略完全冻结的前提下补全缺失的腕部特征。机器人-相机几何结构用于选择以工具为中心的裁剪区域以暴露局部交互线索，并在工具坐标系网格中组织其特征。一个学习型读出模块沿腕部相机光线聚合空间证据，以补全策略的原生腕部令牌。部署时仅使用保留的RGB观测、机器人状态和相机标定，无需深度传感器或额外相机。由于预训练权重保持不变，同一策略可以通过按需启用适配器来同时处理完整视角和缺失腕部视角两种场景。通过在适配器训练期间使用完整视角条件对齐，RayWrist在LIBERO无腕部RGB设置下相比原生微调，$\pi_{0.5}$和GR00T分别提升7.7个百分点和5.15个百分点。

    arXiv:2612.14342v1 Announce Type: new  Abstract: Pretrained vision-language-action models (VLAs) heavily rely on wrist views that may be unavailable at deployment. We introduce RayWrist, a learned adapter that completes missing wrist features while keeping the pretrained visual encoder and policy frozen. Robot-camera geometry selects a tool-centered crop to expose local interaction cues and organizes its features in a tool-frame grid. A learned readout aggregates spatial evidence along wrist-camera rays to complete the policy's native wrist tokens. Deployment uses retained RGB observations, robot state, and camera calibration, without depth sensing or additional cameras. Since pretrained weights stay unchanged, the same policy can handle both full-view and missing-wrist settings by enabling adapters only as needed. With full-view conditioning alignment during adapter training, RayWrist exceeds native fine-tuning on LIBERO without wrist RGB by 7.7pp and 5.15pp for $\pi_{0.5}$ and GR00T 
    
[^180]: 面向稀疏视觉专家适配器的扰动先验路由正则化方法

    Perturbation-Prior Routing Regularization for Sparse Visual Expert Adapters

    [https://arxiv.org/abs/2612.14334](https://arxiv.org/abs/2612.14334)

    提出了一种以扰动类别为条件的逐层路由正则化方法Ordered CESE，利用干净视图的参考专家身份对路由概率进行锚定与上下界约束，从而改进稀疏视觉专家适配器的路由行为，且仅在训练时生效、推理时保持架构不变。

    

    稀疏视觉专家适配器可以将保持标签的视图分配给不同的专家，然而仅凭预测一致性并不能确定应当保留多少干净视图的计算。我们提出了有序条件专家集演化，这是一种以扰动类别为条件的逐层路由正则化方法。在每个适配块中，干净视图提供参考专家身份，这些身份在路由损失中被分离。该目标函数将外观视图锚定到排名最高的干净专家上，对退化类别施加干净集概率质量的下界约束，对遮挡类别施加上界约束，并在这些类别之间对参考概率质量进行软排序。这些约束作用于硬top-k选择之前的完整路由器概率，并与每层内单独计算的平衡项相结合。它们仅在训练期间应用；推理时使用单张图像，架构与激活专家预算保持不变。在主……（摘要原文在此处被截断）

    arXiv:2612.14334v1 Announce Type: new  Abstract: Sparse visual expert adapters can assign label-preserving views to different experts, yet prediction consistency alone does not specify how much clean-view computation should be retained. We introduce Ordered Conditional Expert Set Evolution (Ordered CESE), a layerwise routing regularizer conditioned on perturbation category. At each adapted block, the clean view supplies reference expert identities that are detached in the routing losses. The objective anchors appearance views to the highest-ranked clean expert, imposes a lower bound on clean-set probability mass for degradation and an upper bound for occlusion, and softly orders reference mass across these categories. The constraints act on full router probabilities before hard top-$k$ selection and are combined with balancing computed separately within each layer. They apply only during training; inference uses one image with the same architecture and active expert budget. In the prim
    
[^181]: 跨语言的情感激活引导：共享几何结构、一致性、迁移与副作用

    Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects

    [https://arxiv.org/abs/2612.14333](https://arxiv.org/abs/2612.14333)

    该研究发现大语言模型中的情感激活引导可以跨语言迁移——语言间共享的情感几何结构使得非母语（如英语）的情感向量在孟加拉语、印地语、斯瓦希里语等低资源语言上也能达到甚至超过母语向量的引导效果，且不改变输出语言。

    

    大型语言模型将情感表示为线性方向，这些方向既能识别文本中的情感，也能引导文本生成。沿着这些方向引导模型激活可以控制模型回复的情感基调，但此前主要只在英语中进行过测试。情感表示在不同语言之间是共享的，然而这种共享结构能否实现跨语言引导仍未得到验证，尤其是对于低资源语言。我们在五个开放权重模型上研究了这一问题，从以英语、西班牙语、中文、印地语、孟加拉语和斯瓦希里语为母语创作的故事中提取了20种情感对应的向量。研究发现，情感引导在所有测试的语言对之间均能迁移，且不会改变输出语言：非母语向量可达到母语向量引导效果的61%至131%，其中英语向量在孟加拉语、印地语和斯瓦希里语文本上与母语向量表现相当甚至更优。这种跨语言迁移伴随着一种能够反映引导行为的共享情感几何结构。

    arXiv:2612.14333v1 Announce Type: cross  Abstract: Large language models represent emotions as linear directions that identify emotions in text and steer generation. Steering activations along these directions controls the emotional tone of model responses, but has been tested mainly in English. Emotion representations are shared across languages, yet whether this shared structure enables cross-lingual steering remains untested, particularly for low-resource languages. We investigate this question across five open-weight models, extracting vectors for 20 emotions from stories written natively in English, Spanish, Chinese, Hindi, Bangla and Swahili. Emotion steering transfers across all tested language pairs without changing the output language: non-native vectors achieve 61-131% of the native steering effect, with English vectors matching or outperforming native vectors on Bangla, Hindi and Swahili text. This transfer accompanies a shared emotion geometry that tracks steering behaviour
    
[^182]: 回归结构：利用潜在图表示优化世界模型中的物体状态预测

    Back to Structure: Refining Object State Predictions in World Models with Latent Graph Representations

    [https://arxiv.org/abs/2612.14321](https://arxiv.org/abs/2612.14321)

    提出 RelWorld——一种无需重训练宿主模型的图结构插件，通过潜在图表示显式建模物体依赖关系，从输入侧和输出侧双端适配，从而优化预训练世界模型的物体状态预测。

    

    世界模型通过学习物体如何变化与交互来预测场景演化。其习得的感知与动力学组件提供了可复用的基础，然而底层的物体关系往往是隐式的，缺乏显式的结构归纳偏置。这促使我们设计一种关系型插件，在复用预训练组件的同时为预测引入显式结构。该插件必须适配宿主模型现有的预测接口，并在不扭曲其习得表示的前提下优化状态。为此，我们提出了 RelWorld，一种图结构插件，它通过潜在图表示来组织物体间的依赖关系，而无需重新训练宿主模型。RelWorld 包含两个核心组件，分别用于输入侧和输出侧的适配。时序离散交互建模维护依赖历史的边模式，以选择性地将关系消息路由至冻结的预测器。在由此产生的预测基础上，连续关系建模（摘要在此处截断）……

    arXiv:2612.14321v1 Announce Type: cross  Abstract: World models predict scene evolution by learning how objects change and interact. Their learned perception and dynamics components provide a reusable foundation, yet the underlying object relations are often left implicit, lacking explicit structural inductive biases. This motivates a relational plug-in that brings explicit structure to predictions while reusing pretrained components. It must fit the host's existing prediction interfaces and refine states without distorting its learned representations. We therefore introduce RelWorld, a graph-structured plug-in that organizes object dependencies through latent graph representations without retraining the host. RelWorld comprises two core components for input-side and output-side adaptation. Temporal discrete interaction modeling maintains history-dependent edge modes to selectively route relational messages to the frozen predictor. Building on the resulting predictions, continuous rela
    
[^183]: IntentSep：基于对比对齐的语义意图引导语音分离

    IntentSep: Semantic Intent-Guided Speech Separation with Contrastive Alignment

    [https://arxiv.org/abs/2612.14316](https://arxiv.org/abs/2612.14316)

    IntentSep 创新性地将大语言模型推断出的高层交际意图作为监督信号引入语音分离，通过 FiLM 将语义嵌入注入 SepFormer 主干并结合对比音频-文本对齐目标，从语义层面提升真实对话场景下的分离效果。

    

    现有语音分离系统主要依赖说话人身份、音高和音色等低层声学线索，这限制了它们在真实对话场景中的有效性——因为在这些场景中，说话人往往通过交际角色比通过声音特征更容易被区分。我们提出 IntentSep，一种语义引导的语音分离框架，它将高层交际意图作为额外的监督信号。IntentSep 利用大语言模型（LLM）从转录文本中推断说话人意图，将意图描述编码为语义嵌入，并通过特征级线性调制（FiLM）将其注入 SepFormer 主干网络。我们进一步引入对比音频-文本对齐目标，促使分离后的语音与预期的交际角色保持语义一致，从而联合优化声学保真度与语义区分能力。在 Libri2Mix 数据集上的实验表明，IntentSep（摘要在此处截断）

    arXiv:2612.14316v1 Announce Type: cross  Abstract: Existing speech separation systems predominantly rely on low-level acoustic cues such as speaker identity, pitch, and timbre, limiting their effectiveness in real-world conversations where speakers may be better distinguished by communicative roles than by voice characteristics. We propose IntentSep, a semantic-guided speech separation framework that incorporates high-level communicative intent as an additional supervisory signal. IntentSep leverages large language models (LLMs) to infer speaker intent from transcripts, encodes intent descriptions into semantic embeddings, and injects them into a SepFormer backbone through Feature-wise Linear Modulation (FiLM). We further introduce a contrastive audio-text alignment objective to encourage separated speech to remain semantically consistent with the intended communicative role, jointly optimizing acoustic fidelity and semantic discrimination. Experiments on Libri2Mix demonstrate that Int
    
[^184]: 碰撞规避驾驶行为参考模型（CA-DBRMs）：面向自动驾驶系统研究人员、开发者和监管机构的新兴安全工具

    Collision Avoidance Driving Behavior Reference Models (CA-DBRMs): An emerging safety tool for ADS researchers, developers and regulators

    [https://arxiv.org/abs/2612.14304](https://arxiv.org/abs/2612.14304)

    本文总结了2026年自动交通研讨会关于碰撞规避驾驶行为参考模型（CA-DBRMs）的讨论成果，指出该模型可将UNECE法规中“合格且谨慎的人类驾驶员安全水平”概念具体化，用于定义基于场景碰撞规避测试中的可预防边界，但该新兴领域仍需进一步研究和共识构建以走向成熟。

    

    本章总结了2026年自动交通研讨会（ATS 2026）上关于碰撞规避驾驶行为参考模型（CA-DBRMs）分组会议的成果。CA-DBRMs可被视为一种将“合格且谨慎的人类驾驶员安全水平”这一概念具体化的方式，该概念被用于UNECE自动驾驶系统全球技术法规中，且近期业界已趋于一致，即使用CA-DBRMs在基于场景的碰撞规避测试中定义可预防边界。DBRM研究领域相对较新，发展迅速，但在模型开发和验证所采用的方法上仍存在显著的多样性。尽管CA-DBRMs作为自动驾驶系统安全评估工具具有巨大前景，但仍需要专注的研究工作以及像2026年ATS CA-DBRM分组会议这样的共识构建举措，以推动该领域走向更加成熟的状态。

    arXiv:2612.14304v1 Announce Type: new  Abstract: This chapter summarizes the findings from a breakout session at the 2026 Automated Transportation Symposium (ATS 2026) on collision avoidance driver behavior reference models (CA-DBRMs). CA-DBRMs can be seen as a way to operationalize the notion of the level of safety of a competent and careful human driver, as used in the UNECE ADS Global Technical Regulation for ADS, and there is recent convergence around the idea of using CA-DBRMs to define preventable boundaries in scenario-based collision avoidance testing. The DBRM research field is relatively new, has grown rapidly, and there is still significant diversity in the approaches adopted for model development and validation. While CA-DBRMs hold great promise as a tool for ADS safety evaluation, focused research efforts as well as consensus-building initiatives like the 2026 ATS CA-DBRM breakout session are needed to bring the field to a more mature state.
    
[^185]: SpireNet：在《杀戮尖塔2》中跨六个角色的无搜索强化学习

    SpireNet: Search-Free Reinforcement Learning across Six Characters in Slay the Spire 2

    [https://arxiv.org/abs/2612.14299](https://arxiv.org/abs/2612.14299)

    SpireNet通过无搜索的异步强化学习训练出六套角色专属策略，在《杀戮尖塔2》原版引擎中以贪心方式部署，六角色在进阶10难度下取得了91.83%的整体胜率。

    

    卡组构建智能体在早已得知将遭遇何种敌人与奖励之前，就必须做出选卡决策。我们介绍SpireNet，这是一组包含六个角色专属策略的模型家族，通过异步强化学习训练，并以贪心方式部署在原版游戏引擎中。在0.114.0版本上，六个公开检查点在标准开发面板的6,000场普通单人进阶10级游戏中赢得了5,510场，每个角色各进行1,000局。由于多个角色共享种子，这些面板共包含2,400个不同的种子字符串。采用保留种子重叠的bootstrap方法，围绕91.83%的等权角色胜率得到了91.07%–92.58%的95%置信区间。这些端点还揭示了练习与策略习得之间的差距：一个Silent专家策略在战斗中获赠Shiv卡组时提升了6.8个百分点，而基于自然开局则比其母策略高出0.9个百分点。在已发布的Silent权重被冻结的情况下，适度的外部引导提高了最终卡组满足某……（原文摘要在此处截断）

    arXiv:2612.14299v1 Announce Type: cross  Abstract: A deck-building agent selects cards long before it knows which enemies and rewards it will encounter. We describe SpireNet, a family of six character-specific policies trained by asynchronous reinforcement learning and deployed greedily in the original game engine. On build 0.114.0, six public checkpoints won 5,510 of 6,000 ordinary solo Ascension-10 games on standard development panels. Each character played 1,000 runs. Because several characters share seeds, the panels contain 2,400 distinct seed strings. A bootstrap preserving that overlap gives a 95% interval of 91.07-92.58% around the 91.83% equal-character win rate. The endpoints also reveal a gap between practicing and acquiring a strategy. A Silent specialist gained 6.8 percentage points (pp) when given a Shiv deck in combat and 0.9 pp over its parent from natural starts. With the released Silent weights frozen, moderate external steering raised the share of end decks meeting a
    
[^186]: 亚极端Kerr-Newman黑洞上线性化爱因斯坦-麦克斯韦方程的闭上半平面模稳定性

    Closed-Upper-Half-Plane Mode Stability for the Linearized Einstein--Maxwell Equations on Subextremal Kerr--Newman Black Holes

    [https://arxiv.org/abs/2612.14297](https://arxiv.org/abs/2612.14297)

    该论文证明了亚极端Kerr-Newman黑洞上线性化爱因斯坦-麦克斯韦方程在闭上半平面内的模稳定性，并将零频平稳模分类为对应黑洞质量、电荷和自旋参数的线性化变化。

    

    我们研究了亚极端带电Kerr-Newman黑洞外部区域（M>0, Q≠0, a²+Q²<M²）上爱因斯坦-麦克斯韦方程的线性模稳定性。首先，通过保持非自伴角算符不被对角化，并结合径向拉普拉斯变换、正算符束恒等式以及静态谱隙，证明了……；其次，对于每个ω≠0，我们证明了一个Wald型重构定理，表明自旋系统为零即可通过由对齐麦克斯韦场构造的一阶Killing旋量得到纯规范扰动；第三，在ω=0处且在O(r⁻¹)渐近平坦衰减条件下，我们借助主共形Killing-Yano二形式对平稳模（在规范等价意义下）进行了分类：它们恰好对应于线性化的Kerr-Newman质量、电荷和自旋变化（在a=0时表现为三维自旋向量），以及在场强表述中的磁荷。结合Hintz的实轴定理，这建立了闭上半平面模稳定性……（原文摘要此处截断）

    arXiv:2612.14297v1 Announce Type: cross  Abstract: We study linear mode stability of the Einstein--Maxwell equations on a subextremal charged Kerr--Newman black hole exterior ($M>0$, $Q\neq 0$, $a^2+Q^20$ by keeping the non-self-adjoint angular operator un-diagonalized and combining a radial Laplace transform, a positive operator-pencil identity, and a static spectral gap. Second, for every $\omega\neq 0$, we prove a Wald-type reconstruction theorem showing that vanishing spin systems imply a pure-gauge perturbation via a first-order Killing spinor built from the aligned Maxwell field. Third, at $\omega=0$ under $O(r^{-1})$ asymptotically flat decay, we classify stationary modes modulo gauge via the principal conformal Killing--Yano two-form: they are precisely linearized Kerr--Newman mass, electric charge, and spin variations (a three-dimensional spin vector at $a=0$), plus magnetic charge in the field-strength formulation. Combined with Hintz's real-axis theorem, this establishes clo
    
[^187]: 认知生物标志物的分层探测：语音Transformer中的声学-语音信号提取

    Hierarchical Probing of Cognitive Biomarkers: Acoustic-Phonetic Signal Extraction in Speech Transformers

    [https://arxiv.org/abs/2612.14296](https://arxiv.org/abs/2612.14296)

    本文通过对wav2vec 2.0的十二个transformer层进行分层探测，并比较静音保留与去除对痴呆症检测的影响，确定了最具判别力的特征嵌入层级以及静音信息在认知衰退检测中的作用。

    

    自发语音承载着声学生物标志物以及已被证明与检测认知衰退相关的时间线索。检测系统通常采用大型自监督预训练基础模型作为特征提取器，以克服数据稀缺问题。使用此类模型存在两个未解决的问题：一是静音对检测任务的重要性，二是特征嵌入的最佳逐层语义层级。本文首先对wav2vec 2.0的十二个transformer层的有效性进行了层级探测，其次在DementiaBank Pitt语料库痴呆症检测任务上比较了包含静音与消融静音（去除非语音区间）的效果。具体而言，我们提取冻结的隐藏状态，通过均值-方差聚合进行时间池化，并在说话人独立的五折交叉验证下使用正则化逻辑回归和线性支持向量机。超过一定时长的非语音区间……（原文摘要至此被截断）

    arXiv:2612.14296v1 Announce Type: cross  Abstract: Spontaneous speech conveys acoustic biomarkers as well as temporal cues that have been shown relevant to detecting cognitive decline. Detection systems typically employ large self-supervised pre-trained foundation models as feature extractors, to overcome data scarcity issues. Two unresolved issues with using such models are the importance of silence to the detection task, and the optimal layer-wise semantic level of feature embeddings. This paper firstly conducts layer probing on the efficacy of the twelve transformer layers of wav2vec~2.0, and secondly compares silence inclusion with ablation (removal of non-speech intervals), on the DementiaBank Pitt Corpus dementia detection task. Specifically, we extract frozen hidden states, temporally pooled via mean-variance aggregation, with regularized logistic regression and linear support vector machines under a speaker-independent five-fold cross-validation. Non-speech intervals exceeding 
    
[^188]: 布局复杂度无法预测抽取损失：一项面向小型与大型语言模型路由信号的预注册测试

    Layout Complexity Does Not Predict Extraction Loss: A Pre-Registered Test of a Routing Signal for Small and Large Language Models

    [https://arxiv.org/abs/2612.14284](https://arxiv.org/abs/2612.14284)

    该预注册研究表明，文档布局复杂度评分（如MSRI）并不能预测廉价文本抽取是否会造成内容损失，因此不适合作为在小型语言模型与更大模型之间进行路由的信号。

    

    文档处理流水线可以通过对每个PDF进行路由来节省推理成本：如果其文本能够被干净地抽取出来，纯文本抽取配合一个小型语言模型（SLM）即可处理；否则则交给OCR、视觉-语言模型（VLM）或更大的模型。路由信号必须在推理之前计算，且相对于它所节省的推理成本而言开销要足够小。一个自然的选择是文档在结构上呈现出的复杂程度。我们测试了该信号是否能预测廉价的文本抽取是否会丢失内容。我们构建了一个五级评分标准，标注者仅凭可见版面判断文档对自动化抽取的难度，并对来自五个文档家族的90个原生数字PDF进行了双重标注（首轮独立评分的加权Cohen's kappa = 0.56）。MSRI（多模态结构丰富度指数，Multimodal Structural Richness Index）是一个通过pdfplumber在CPU上计算的闭式布局评分，每篇文档的中位数计算耗时为0.8秒，其留一法kappa达到0.38，在统计上与……（注：原文摘要至此被截断）

    arXiv:2612.14284v1 Announce Type: new  Abstract: A document pipeline can save on inference by routing each PDF. If its text extracts cleanly, plain text extraction and a small language model (SLM) can handle it; if not, it goes to OCR, a vision-language model (VLM) or a larger model. The routing signal has to be computed before inference and cost little next to the inference it saves. A natural choice is how structurally complex a document looks. We test whether that signal predicts whether cheap text extraction will lose content. We build a five-tier rubric on which annotators judge, from the visible layout alone, how hard a document will be for automated extraction, and double-annotate 90 born-digital PDFs from five document families (weighted Cohen's kappa = 0.56 on a first independent pass). MSRI (Multimodal Structural Richness Index), a closed-form layout score computed with pdfplumber in a median 0.8 s per document on a CPU, reaches leave-one-out kappa = 0.38, statistically tied 
    
[^189]: AnyMotion：用于可控人体运动编辑的数据集、基准和基线方法

    Anymotion: A Dataset, Benchmark, and Baseline for Controllable Human Motion Editing

    [https://arxiv.org/abs/2612.14282](https://arxiv.org/abs/2612.14282)

    AnyMotion构建了包含104万编辑四元组的大规模数据集HME-1M和分层标签体系，并提出骨架思维链（SCoT）两阶段框架，实现了开放世界中高度可控且身份一致的人体运动编辑。

    

    人体运动编辑目前受到缺乏大规模数据集、全面的基准测试以及能够处理多样化运动需求的鲁棒算法的制约。为了填补这些空白，我们提出了AnyMotion，这是一种新颖的开放世界范式，可实现跨任意场景和动作的高度可控且身份一致的人体运动编辑。我们的贡献有两个方面。首先，我们建立了一个涵盖六大类别和527个细粒度类别的分层标签分类体系，并通过系统性的数据平衡、清洗和反向构建，精心构建了HME-1M数据集，该数据集包含104万个编辑四元组。其次，我们引入了骨架思维链框架，这是一个由运动推理和引导生成组成的两阶段流程。在推理阶段，多模态大语言模型作为认知规划器，推导出目标骨架关键点和MetaQueries。这些输出...

    arXiv:2612.14282v1 Announce Type: new  Abstract: Human motion change is currently hindered by the lack of large-scale datasets, comprehensive benchmarks, and robust algorithms capable of handling diverse motion requirements. To address these gaps, we propose AnyMotion, a novel open-world paradigm for highly controllable and identity-consistent human motion editing across arbitrary scenes and actions. Our contributions are two-fold. First, we establish a hierarchical label taxonomy covering six major categories and 527 fine-grained classes, and curate HME-1M, a large-scale dataset containing 1.04 million editing quadruplets via systematic data balancing, cleaning, and reverse construction. Second, we introduce the Skeleton Chain-of-Thought (SCoT) framework, a two-stage pipeline consisting of motion reasoning and guided generation. In the reasoning stage, a multimodal large language model serves as a cognitive planner to derive target skeletal keypoints and MetaQueries. These outputs sub
    
[^190]: AtFree：面向长上下文大语言模型推理的预填充前证据选择

    AtFree: Evidence Selection Before Prefill for Long-Context LLM Inference

    [https://arxiv.org/abs/2612.14279](https://arxiv.org/abs/2612.14279)

    AtFree提出了一种无需目标模型注意力信号、隐藏状态或KV缓存内容的输入侧证据选择方法，在预填充之前移除低效用上下文，从而加速长上下文LLM推理。

    

    arXiv:2612.14279v1 公告类型：cross 摘要：长上下文大语言模型（LLM）正日益被用于与大型文档集合交互，包括报告、研究论文和检索到的文档。然而，在生成第一个token之前，仅解码器架构的LLM必须在预填充阶段处理完整的提示词，这使得长输入的处理既缓慢又昂贵。现有的输入侧选择器在证据稀疏且分散的情况下，往往独立地对长上下文块进行评分，而键值缓存剪枝则依赖于目标模型的状态，这些状态只有在相应token被处理之后才可用。我们提出了AtFree，一种无需注意力的输入侧选择器：它在预填充之前移除低效用上下文，而无需使用目标模型的注意力信号、隐藏状态或KV缓存内容。随后，未经修改的LLM使用原生注意力机制处理保留的上下文。AtFree首先构建一个高召回率的块池，然后在剩余预算下组合互补的文本片段……

    arXiv:2612.14279v1 Announce Type: cross  Abstract: Long-context large language models (LLMs) are increasingly used to interact with large document collections, including reports, research papers, and retrieved documents. Yet before generating the first token, a decoder-only LLM must process the full prompt during prefill, making long inputs slow and costly. Existing input-side selectors often score long-context chunks independently despite sparse and dispersed evidence, while key--value (KV) cache pruning operates on target-model states that become available only after the corresponding tokens have been processed. We introduce AtFree, an attention-free input-side selector: it removes low-utility context before prefill without using target-model attention signals, hidden states, or KV-cache contents. The unmodified LLM then processes the retained context with native attention. AtFree first forms a high-recall chunk pool and then composes complementary spans under the remaining budget us
    
[^191]: TACT：通过调节生成噪声实现灵巧手的触觉自适应控制

    TACT: Tactile Adaptive Control by Tuning Generative Noise for Dexterous Hands

    [https://arxiv.org/abs/2612.14276](https://arxiv.org/abs/2612.14276)

    提出TACT方法，通过沿固定力轴调节流匹配策略的初始生成噪声，实现对灵巧手抓握力的自适应控制，使机器人能依据触觉反馈应对演示之外的负载、摩擦和物体脆弱性变化。

    

    灵巧手可以让机器人像人类一样处理日常物品。为实现这一目标，流匹配策略正被越来越多地用于从多样化演示中模仿灵巧技能。然而，当物体的负载、摩擦或脆弱性发生超出演示范围的变化时，即使带有触觉输入的策略也往往无法调整其抓握力度，因为仅靠模仿无法应对此类变化。本文提出了TACT，它通过调节流匹配策略的初始噪声来自适应地控制其抓握力度。在训练过程中，每个演示都与一个初始噪声配对，该噪声沿一个固定力轴的分量随其抓握力度的增大而增大。我们证明，对于经过最优训练的策略，该分量的每个取值都对应演示抓握力度的一个固定分位数，因此沿该轴移动噪声即可改变手抓握的牢固程度。在执行过程中，TACT沿该轴将噪声向抓握（力度目标方向）移动。

    arXiv:2612.14276v1 Announce Type: cross  Abstract: Dexterous hands could let robots handle everyday objects as humans do. Toward this goal, flow-matching policies are increasingly used to imitate dexterous skills from diverse demonstrations. However, when the load, friction, or fragility of an object changes beyond the demonstrations, even policies with tactile input often fail to adapt their grip force, since imitation alone cannot handle such changes. This paper introduces TACT, which adaptively controls the grip force of a flow-matching policy by tuning its initial noise. During training, each demonstration is paired with an initial noise whose component along a fixed force axis increases with its grip force. For an optimally trained policy, we prove that each value of this component commands a fixed quantile of the demonstrated grip forces, so moving the noise along this axis changes how firmly the hand grasps. During execution, TACT moves the noise along this axis toward the grip 
    
[^192]: 基于视觉基础模型的数据高效野生动物重识别属性分类

    Data-Efficient Attribute Classification for Wildlife Re-Identification with Vision Foundation Models

    [https://arxiv.org/abs/2612.14262](https://arxiv.org/abs/2612.14262)

    该论文提出用SAM 3和冻结的DINOv3视觉基础模型嵌入动物图像、仅训练轻量级CPU分类器，从而在仅有66至1,560条标注的数据下即可达到接近全量数据训练的性能，摆脱了传统野生动物重识别预处理中为每个任务和物种单独进行GPU训练的需求。

    

    照片重识别通过跨图像匹配个体来支持野生动物种群普查，但上游分类器必须首先确定哪些检测结果可用。视角分类按可见侧面将检测结果分组，使只有同一侧面的标注才会被比较。普查标注分类则保留其识别区域足够可见、清晰且未被遮挡从而能进行可靠匹配的标注。传统流程需要为每个任务和物种单独训练一个卷积网络，这需要标注数据和GPU重新训练。我们转而使用SAM 3和一个冻结的DINOv3视觉Transformer来嵌入每个动物的图像，并仅拟合一个轻量级的CPU分类器。我们比较了完整裁剪图像与背景掩蔽裁剪图像的效果。在八个物种、七个公开数据集和13种任务设置上，我们的方法仅使用66至1,560个标注即可达到与全量数据宏观F1相差不超过0.03的性能；九个陆地设置中有六个最多只需（原文摘要在此处被截断）

    arXiv:2612.14262v1 Announce Type: cross  Abstract: Photographic re-identification (re-ID) supports wildlife censuses by matching individuals across images, but upstream classifiers must first determine which detections are usable. Viewpoint (VP) classification groups detections by the visible side so that only same-side annotations are compared. Census-annotation (CA) classification retains annotations whose identifying region is visible, sharp, and unoccluded enough for reliable matching. Conventional pipelines train a separate convolutional network for each task and species, requiring labelled data and GPU retraining. We instead use SAM 3 and a frozen DINOv3 vision transformer to embed each animal and fit only a lightweight CPU classifier. We compare full crops with background-masked crops. Across eight species, seven public datasets, and 13 task settings, our approach reaches within 0.03 of full-data macro F1 using 66-1,560 annotations; six of nine terrestrial settings require at mo
    
[^193]: Revolta：一种用于验证机器学习内核的多ISA框架

    Revolta: A Multi-ISA Framework for Verifying Machine Learning Kernels

    [https://arxiv.org/abs/2612.14258](https://arxiv.org/abs/2612.14258)

    Revolta是一个与加速器无关的多ISA机器学习内核验证框架，通过事件图与类型化表达式的共享表示，支持异步执行、竞争检测以及位操作和数学近似等生产级优化模式的验证。

    

    AI智能体在生成和优化机器学习内核方面已变得非常高效，使得能够在各种加速器上大规模开发高度专业化的内核。自动化内核验证是这一流程的瓶颈，它既用于智能体循环内的快速验证，也用于实现优化内核的安全部署。然而，现有的验证工具对异步执行的支持有限，只能针对单一加速器，且不支持直接位操作和数学近似等常见优化模式。我们提出了Revolta，一个与加速器无关的内核验证框架，支持生产级内核中出现的特性和优化。在Revolta中，特定于加速器的前端生成由事件图和类型化表达式组成的共享表示。我们展示了事件图如何实现同步检查和竞争检测……

    arXiv:2612.14258v1 Announce Type: cross  Abstract: AI agents have become very effective at generating and optimizing machine learning kernels, enabling the development of highly-specialized kernels at scale across a wide variety of accelerators. Automated kernel verification is the bottleneck of that process, both for quick validation within the agent loop and to enable the safe deployment of optimized kernels. Yet, existing verification tools provide limited support for asynchronous execution, target a single accelerator, and do not support common optimization patterns such as direct bit manipulations and mathematical approximations.   We present Revolta, an accelerator-agnostic kernel verification framework with support for features and optimizations found in production-grade kernels. With Revolta, accelerator-specific frontends emit a shared representation consisting of an event graph and typed expressions. We show how the event graph enables synchronization and race detection check
    
[^194]: 平均遗忘掩盖个体泄露：面向语言模型的风险敏感约束遗忘

    Average Forgetting Hides Individual Leaks: Risk-Sensitive Constrained Unlearning for Language Models

    [https://arxiv.org/abs/2612.14254](https://arxiv.org/abs/2612.14254)

    提出风险敏感遗忘（RSU）框架，通过SmoothMax或CVaR对每条数据的泄露风险施加显式预算约束，揭示了并解决了传统平均遗忘优化掩盖个体数据泄露的问题。

    

    面向语言模型的机器遗忘通常优化平均遗忘损失，然而单个数据条目可能仍然高度可被提取。在合成企业机密数据和TOFU基准测试上，我们证明：经NPO、GradDiff以及近期分布鲁棒方法遗忘后的模型，其平均遗忘负对数似然可以高于重新训练的参考模型，但在随机解码下仍会泄露个别数据条目。我们提出风险敏感遗忘（RSU），这是一个无需参考模型的框架，它在聚合的逐条目泄露风险代理指标上施加显式预算约束，并在此约束下最小化保留损失，采用SmoothMax或条件风险价值（CVaR）作为聚合方式。RSU结合了不可能性原始变换、有界阻尼对偶上升以及细粒度多跨度风险代理，以缓解梯度饱和、乘数累积失控和代理指标被绕过等问题。实验覆盖三个领域和两个模型家族（Llama-3.2-1B-Instruct和OLMo-1B……）

    arXiv:2612.14254v1 Announce Type: cross  Abstract: Machine unlearning for language models typically optimizes average forgetting losses, yet individual items may remain highly extractable. Across synthetic corporate secrets and the TOFU benchmark, we show that models unlearned by NPO, GradDiff, and recent distributionally robust methods can exhibit mean forget negative log-likelihood above that of a retrained reference while still disclosing individual items under stochastic decoding.   We propose Risk-Sensitive Unlearning (RSU), a reference-free framework that minimizes retain loss subject to an explicit budget on aggregated per-item disclosure-risk proxies using SmoothMax or Conditional Value-at-Risk (CVaR). RSU combines an unlikelihood primal transform, bounded damped dual ascent, and fine-grained multi-span risk proxies to mitigate gradient saturation, multiplier windup, and proxy bypasses.   Experiments across three domains and two model families (Llama-3.2-1B-Instruct and OLMo-1B
    
[^195]: ATLAS：面向交互式根因分析的智能体式模板中心日志搜索

    ATLAS: Agentic Template-Centric Log Search for Interactive Root Cause Analysis

    [https://arxiv.org/abs/2612.14245](https://arxiv.org/abs/2612.14245)

    ATLAS提出了一种以日志模板而非原始日志行为基本检索单元的智能体式日志搜索框架，结合专用的LogEmbed对比编码器与混合检索策略，显著提升了根因分析中日志检索的语义灵活性与准确性。

    

    系统日志为现代软件环境提供了关键的可观测性，然而从日志中提取可操作的洞见正日益受到标准检索方法僵化性的阻碍。目前工程师被迫依赖缺乏语义灵活性的关键词驱动搜索，这使得调试工作流程容易受到日志演化的影响，并且在诊断前所未有的故障模式时效果不佳。我们提出了ATLAS，这是一个智能体式、以模板为中心的日志搜索框架，它将日志模板而非原始日志行视为基本检索单元。ATLAS将紧凑的嵌入模型与查询重述、词法重排序等混合检索策略相结合，并引入了LogEmbed——一种专门针对日志的对比学习编码器——以弥合自然语言查询与结构化日志模板之间的语义鸿沟。我们还提出了TEMPLAR，一个用于模板级日志检索的公开基准。ATLAS相较于强大的基线方法带来了显著的性能提升。

    arXiv:2612.14245v1 Announce Type: new  Abstract: System logs provide critical observability into modern software environments, yet extracting actionable insights is increasingly impeded by the rigidity of standard retrieval methods. Engineers are currently forced to rely on keyword-driven searches that lack semantic flexibility, making debugging workflows vulnerable to log evolution and ineffective when diagnosing unprecedented failure modes. We present ATLAS, an agentic, template-centric log search framework that treats log templates rather than raw log lines as the fundamental retrieval unit. ATLAS combines compact embedding models with hybrid retrieval strategies like query reformulation, lexical reranking, and introduces LogEmbed, a log-specific contrastive encoder, to bridge the semantic gap between natural language queries and structured log templates. We introduce TEMPLAR, a public benchmark for template-level log retrieval. ATLAS delivers significant gains over strong baselines
    
[^196]: 面向时间序列基础模型高效流式推理的滚动KV缓存

    Rolling KV Caches for Efficient Streaming Inference of Time-Series Foundation Models

    [https://arxiv.org/abs/2612.14237](https://arxiv.org/abs/2612.14237)

    提出一种基于环形缓冲区的滚动KV缓存机制，通过有界过时性分析实现时间序列基础模型流式推理中KV状态的跨窗口安全复用，在TimesFM-3.0上以5.2至6.6倍的延迟降低达到与全量重计算相当的精度。

    

    时间序列基础模型能够提供准确的零样本预测，但流式推理开销高昂，因为每次新数据到达时输入窗口仅滑动一个patch，而传统推理方式会对整个窗口重新编码。语言模型中仅追加式的KV缓存在此并不适用，因为窗口滑动同时会淘汰最旧的patch，并使存留的状态变得过时。我们提出了一种滚动KV缓存，将跨窗口复用视为有界的过时性。每一层的KV状态存放在环形缓冲区中；每次快速更新只淘汰一个槽位、保留存留状态并仅编码新到的patch，同时每 $R$ 次请求执行一次完整刷新以重置误差。我们识别出两种误差来源——存留patch的上下文变化以及新patch读取到的过时KV状态，并推导出一个条件性有限复用界，将缓存误差预算映射为可复用的时长。在TimesFM-3.0上，滚动复用与全量重计算的精度相当，同时延迟降低 $5.2\times$–$6.6\times$。

    arXiv:2612.14237v1 Announce Type: new  Abstract: Time-series foundation models provide accurate zero-shot forecasts, but streaming inference is expensive because each arrival slides the input by one patch while conventional inference re-encodes the entire window. Append-only language-model KV caching is inapplicable because a slide also evicts the oldest patch and leaves the surviving states stale. We introduce a rolling KV cache that treats cross-window reuse as bounded staleness. Per-layer KV states reside in a ring buffer; each fast update evicts one slot, retains the survivors, and encodes only the new patch, while a full refresh every $R$ requests resets the error. We identify two error sources, the changed context of surviving patches and stale KV states read by the new patch, and derive a conditional finite-reuse bound that maps a cache-error budget to a reuse age. On TimesFM-3.0, rolling reuse matches full-recompute accuracy with $5.2\times$--$6.6\times$ lower latency; spending
    
[^197]: CEPlace：通过收缩-扩张交替实现的非光滑全局布局

    CEPlace: Nonsmooth Global Placement via Collapse-Expand Alternation

    [https://arxiv.org/abs/2612.14236](https://arxiv.org/abs/2612.14236)

    提出非光滑全局布局框架CEPlace，利用学习型宏感知模型构建初始布局并纠正大规模错位，再通过收缩-扩张两步交替策略直接优化半周长线长与网格溢出指标。

    

    主流的全局布局（GP）方法优化的是线长和密度的光滑替代目标，而布局质量则由非光滑的精确半周长线长（HPWL）和线性总网格溢出量来评估。直接优化这些指标面临三个困难：第一，局部更新很少能纠正大规模的错位放置；第二，这些指标提供的更新方向过少——HPWL的次梯度仅作用于线网的极端引脚，而溢出量的导数在连通过载区域内部为零；第三，在联合优化过程中，溢出惩罚会抑制多步的线长驱动重排。我们提出CEPlace，一个非光滑的全局布局框架。首先，一个学习得到的宏感知模型预测簇的位置，以构建初始布局并纠正大规模错位。然后，CEPlace交替执行两个步骤，以提供缺失的更新方向，并使线长驱动的重排免受溢出惩罚的干扰。

    arXiv:2612.14236v1 Announce Type: new  Abstract: Mainstream global placement (GP) methods optimize smooth surrogates of wirelength and density, whereas placement quality is evaluated by the nonsmooth exact half-perimeter wirelength (HPWL) and linear total grid overflow. Optimizing these metrics directly faces three difficulties. First, local updates rarely correct large-scale misplacement. Second, the metrics give too few update directions: the HPWL subgradient acts only on the extreme pins of a net, and the overflow derivative is zero inside connected overloaded regions. Third, during joint optimization, the overflow penalty suppresses multi-step wirelength-driven rearrangement. We propose CEPlace, a nonsmooth GP framework. First, a learned macro-aware model predicts cluster positions to construct the starting placement and correct large-scale misplacement. Then, CEPlace alternates two steps to supply the missing update directions and shield wirelength-driven rearrangement from the ov
    
[^198]: QUASAR：面向视频生成的查询自适应稀疏注意力与恢复机制

    QUASAR: Query-Adaptive Sparse Attention with Recovery for Video Generation

    [https://arxiv.org/abs/2612.14231](https://arxiv.org/abs/2612.14231)

    QUASAR通过查询自适应的块相关性评分选择关键KV块进行精确计算，并利用恢复机制估计未选中块的贡献，从而在视频生成中实现更优的稀疏注意力速度-精度权衡。

    

    随着序列长度的增长，视频扩散Transformer中的长时空注意力成为推理瓶颈。现有稀疏注意力方法可能与稀疏算子实现紧密耦合，而其精度补偿可能不足或过于复杂，限制了稀疏注意力在速度与精度之间的权衡。我们提出QUASAR，它利用块相关性分数选择KV块进行精确计算，并恢复其余未选中块的贡献。选择机制包含两种变体：全域模式对所有合法的KV块进行评分，而候选约束模式则在由外部稀疏注意力方法提供的候选集内应用相同的评分。恢复机制默认通过未选中块的键/值统计信息的块摘要来估计其在选择域内的贡献，并在相同的归一化框架下将其与精确注意力相结合，恢复状态支持不同的查询粒度。

    arXiv:2612.14231v1 Announce Type: cross  Abstract: Long spatiotemporal attention in video Diffusion Transformers becomes an inference bottleneck as sequences grow. Existing sparse attention methods can be tightly coupled to sparse-operator implementations, while accuracy compensation may be insufficient or overly complex, limiting the speed-accuracy trade-off of sparse attention. We propose QUASAR, which uses a block-relevance score to select KV blocks for exact computation and restores the contributions of the remaining blocks. Selection has two variants: Full-Domain scores all legal KV blocks, while Candidate-Constrained applies the same score within a candidate set provided by an external sparse-attention method. Recovery estimates the contributions of unselected blocks within the selection domain by default from block summaries of their key/value statistics and combines them with exact attention under the same normalization, with Recovery states at different query granularities. We
    
[^199]: TIPBO：基于TabPFN信息先验的高维贝叶斯优化

    TIPBO: TabPFN-Informed Priors for High-Dimensional Bayesian Optimization

    [https://arxiv.org/abs/2612.14220](https://arxiv.org/abs/2612.14220)

    该论文提出TIPBO，利用TabPFN构建信息先验以提升高维贝叶斯优化性能，并揭示现有HDBO基准的几何偏差会使方法比较失真，重评估显示标准GPBO仍具高度竞争力。

    

    贝叶斯优化长期以来受困于维数灾难：在高维空间中，有限的评估难以有效约束代理模型，导致性能在很大程度上依赖于结构性假设。近年的高维贝叶斯优化（HDBO）方法通过嵌入、子空间、学习型代理模型等约束引入此类结构，并常常报告其相对标准高斯过程贝叶斯优化（GPBO）的优势。我们指出，这些比较可能被基准测试的几何特性所混淆：许多HDBO常用的解析基准将最优点置于原点，或其最优点的坐标值完全相同，这有利于那些候选点生成几何恰好与这些结构契合的优化器。为此，我们在50个平移加权解析任务和20个真实世界高维任务上，采用元调优、10个随机种子的协议对代表性HDBO方法进行了重新评估。这一重新评估表明，标准GPBO仍可保持高度竞争力。

    arXiv:2612.14220v1 Announce Type: cross  Abstract: Bayesian optimization has long struggled with the curse of dimensionality: in high-dimensional spaces, limited evaluations weakly constrain surrogate models and make performance depend heavily on structural assumptions. Recent high-dimensional BO (HDBO) methods introduce such structure through embeddings, subspaces, learned surrogates, and other restrictions, often reporting gains over standard Gaussian-process BO (GPBO). We show that these comparisons can be confounded by benchmark geometry: many analytic benchmarks commonly used in HDBO place the optimum at the origin or have optima with identical coordinate values, favoring optimizers whose candidate-generation geometry aligns with these structures. We therefore re-evaluate representative HDBO methods under a meta-tuned, 10-seed protocol on 50 shifted-weighted analytic tasks and 20 real-world high-dimensional tasks. This reassessment shows that standard GPBO can remain highly compet
    
[^200]: TMerge：以并行速度实现并发 AI 智能体的可串行化执行

    TMerge: Serializable Execution for Concurrent AI Agents at Parallel Speed

    [https://arxiv.org/abs/2612.14219](https://arxiv.org/abs/2612.14219)

    TMerge 通过在最新已提交的工作空间上重放廉价的工具调用、同时复用昂贵的模型调用来正确合并并发智能体在隔离工作空间中的工作，从而以接近并行的速度实现可串行化的多智能体与人机协作执行。

    

    今年，通用 AI 智能体及帮助人类完成各类计算机相关任务的智能体框架出现了爆发式增长。随着 AI 智能体能力的不断增强，并发运行多个智能体任务或子智能体的需求日益增长，人类与智能体也需要在同一个计算机工作空间中协同工作。在同一环境中并发执行会引发一致性和资源竞争问题。一种更简洁的方式是将每个智能体任务和每个人类用户分别运行在从统一基础工作空间分叉出来的隔离虚拟化环境中。这种分叉方法的关键挑战在于如何合并在各个隔离虚拟化工作空间中完成的工作。我们提出了 TMerge，一个能够高效且正确地执行并发多智能体协作及人机协作的系统。其核心思想是：通过在最新已提交的工作空间上重新执行智能体代价低廉的工具调用、同时复用其代价高昂的模型调用来合并智能体的工作：TMerge 的经过验证的重放机制复用……（原文摘要到此截断）

    arXiv:2612.14219v1 Announce Type: new  Abstract: This year has seen a huge surge in general-purpose AI agents and harnesses that help humans accomplish various computer-related tasks. As AI agents become more capable, there is an increasing need to run multiple agent tasks or sub-agents concurrently and for humans and agents to work in the same computer workspace. Concurrent execution in the same envi- ronment creates consistency and contention issues. A cleaner way is to run each agent task, and each human, in an isolated virtualized environment forked from a unified base workspace. A key challenge in this forking method is merging the work done in separate virtualized workspaces.   We present TMerge, a system for efficient and correct execution of concurrent multi-agent and human-agent collaboration. The key idea is to merge an agent's work by re-executing its cheap tool calls on the latest committed workspace while reusing its expensive model calls: TMerge's validated replay reuses 
    
[^201]: TESS：面向高性能大语言模型推理的模板增强投机采样

    TESS: Template-Enhanced Speculative Sampling for High-Performance LLM Inference

    [https://arxiv.org/abs/2612.14213](https://arxiv.org/abs/2612.14213)

    TESS利用金融、医学等领域输出中固定模板部分作为草稿token进行投机采样，无需额外训练或内存开销即可加速大语言模型推理，并支持用户自定义建议token。

    

    大语言模型的自回归解码过程导致高昂的成本和缓慢的推理速度。投机采样是加速这类模型的常用方法，但当前许多方法需要训练一个单独的草稿模型并占用额外的GPU内存。这些要求使得在许多特定行业中难以快速部署模型。本文提出了TESS（模板增强投机采样），一种无需任何额外训练或内存开销即可加速推理的方法。我们观察到，在金融、医学等许多领域中，输出的很大部分是固定的，并遵循特定的模板。TESS将这些固定部分用作草稿token，并通过与目标模型的单次前向传播对其进行验证。此外，其基于匹配的设计自然地为用户提供了定义自定义建议token的灵活性，将加速范围扩展到部分可预测的输出。我们实现了……

    arXiv:2612.14213v1 Announce Type: cross  Abstract: The autoregressive decoding process of large language models leads to high costs and slow inference speeds. Speculative sampling is a common way to speed up these models, but many current methods require training a separate draft model and using extra GPU memory. These requirements make it hard to quickly deploy models in many specific industries.   In this paper, we propose TESS (Template-Enhanced Speculative Sampling), an approach that speeds up inference without any extra training or memory overhead. We observed that in many fields, such as finance and medicine, a large portion of the output is fixed and follows a specific template. TESS uses these fixed sections as draft tokens and verifies them in a single forward pass with the target model. Additionally, its matching-based design naturally provides users with the flexibility to define custom suggested tokens, extending acceleration to partially predictable outputs. We implemented
    
[^202]: 面向语言模型程序搜索的预算条件算子调度

    Budget-Conditioned Operator Scheduling for Language Model Program Search

    [https://arxiv.org/abs/2612.14209](https://arxiv.org/abs/2612.14209)

    本文提出预算条件算子调度（BCOS），一种在token和请求预算约束下为语言模型程序搜索进行算子调度的滚动时域策略，并强调修复和变异等操作需要更大的提示词预算预留，但实验显示其表现略逊于单步策略和LinUCB基线。

    

    测试时程序搜索策略在选择算子的同时，必须保留足够的预算以便利用其获得的任何反馈。我们提出了预算条件算子调度（BCOS），这是一种滚动时域策略，它在开发问题上拟合成对的算子转移，并在受token和请求约束的树的每个节点上应用相同的终端公开分数目标。在一项受控的开发探测中，修复和变异操作比全新采样需要更大的提示词预留。一项初步实验证实，即使候选槽位仍有剩余，这些预留也可能导致搜索终止。我们将该规划器与共享其转移模型的单步策略以及从相同有效、未锁定前缀出发的LinUCB进行了比较。在原始DeepSeek汇总比较（75个完整配对问题）中，三步BCOS通过了28个，匹配的单步策略通过了31个，LinUCB通过了29个。相对于匹配单步策略的差异为-4.0个百分点（摘要内容在此处截断）。

    arXiv:2612.14209v1 Announce Type: new  Abstract: A test-time program search policy must choose an operator while preserving enough budget to use any feedback it obtains. We present Budget-Conditioned Operator Scheduling (BCOS), a receding-horizon policy that fits paired operator transitions on development problems and applies the same terminal public-score objective at each node of a token- and request-constrained tree. Repair and mutation required larger prompt reservations than fresh sampling in a controlled development probe. A preliminary experiment confirmed that these reservations can terminate search even when candidate slots remain. We compare the planner with a one-step policy sharing its transition model and with LinUCB from identical valid, unlocked prefixes. In the original DeepSeek pooled comparison (75 complete paired problems), three-step BCOS passed 28, matched one-step passed 31, and LinUCB passed 29. The difference against matched one-step was -4.0 percentage points (
    
[^203]: 迈向可信赖的风险检测：评估紧凑型视觉-语言模型的提示策略

    Toward Trustworthy Risk Detection: Evaluating Prompting Strategies for Compact Vision-Language Models

    [https://arxiv.org/abs/2612.14206](https://arxiv.org/abs/2612.14206)

    该研究系统评估了三种紧凑型开源视觉-语言模型在零样本监控视频风险检测任务中的四种渐进式提示策略，发现采用保障型提示的InternVL取得最佳性能（平衡准确率0.886、MCC 0.733），同时揭示了不同模型对提示策略敏感性存在显著差异。

    

    紧凑型开放权重视觉-语言模型（VLM）使监控视频风险检测的研究无需任务特定训练或专有云端推理即可开展。我们评估了Qwen3-VL-8B、Gemma-3-4B和InternVL3.5-8B作为零样本视频级分类器在四种提示策略下的表现，这些策略逐步要求二元决策、可观察证据、防止无依据归因的保障措施以及言语化的不确定性表达。所有条件均接收550个UCF-Crime视频（400个异常视频和150个正常视频）中每个视频相同的16帧有序帧序列，共产生6,600个模型-提示-视频输出结果。使用Safeguarded（保障型）提示的InternVL实现了最强的整体工作点，平衡准确率达0.886，马修斯相关系数（MCC）为0.733；Qwen在使用Evidence（证据型）提示时达到0.878的平衡准确率，且在不同提示下表现相对稳定。Gemma达到0.988-1.000的异常召回率，但其假阳性率在……范围内从66.7%到91.3%（摘要原文在此处截断）。

    arXiv:2612.14206v1 Announce Type: cross  Abstract: Compact open-weight vision-language models (VLMs) enable surveillance-video risk detection to be studied without task-specific training or proprietary cloud inference. We evaluate Qwen3-VL-8B, Gemma-3-4B, and InternVL3.5-8B as zero-shot video-level classifiers under four prompting strategies that progressively request a binary decision, observable evidence, safeguards against unsupported attribution, and verbalized uncertainty. All conditions receive the same 16 ordered frames from each of 550 UCF-Crime videos (400 anomalous and 150 normal), yielding 6,600 model-prompt-video outputs. InternVL with the Safeguarded prompt achieves the strongest overall operating point, with 0.886 balanced accuracy and 0.733 Matthews correlation coefficient; Qwen reaches 0.878 balanced accuracy with Evidence and remains comparatively stable across prompts. Gemma attains 0.988-1.000 anomaly recall, but its false-positive rate ranges from 66.7% to 91.3% on 
    
[^204]: 阿尔茨海默病队列上混合大语言模型因果发现管线的变异测试与无参考评估

    Metamorphic and Reference-Free Evaluation of a Hybrid LLM Causal Discovery Pipeline on Alzheimer's Cohorts

    [https://arxiv.org/abs/2612.14201](https://arxiv.org/abs/2612.14201)

    提出了一种无需参考图的混合大语言模型因果发现管线评估方法，通过统计变量对的未决定数量衡量大语言模型的参与空间，并用交换两个变量顺序的变异测试（交换测试）来暴露其错误答案，最后在两个真实的阿尔茨海默病队列上进行了验证。

    

    大语言模型（LLM）正越来越多地被单独或作为智能体用于因果发现。由于大语言模型的答案难以验证，一种混合管线将其建立在统计算法之上：该算法从数据中决定其所能决定的部分，而大语言模型则根据文献填补剩余的因果方向，且不会推翻数据给出的结论。标准指标只能对最终的图进行评分，无法揭示大语言模型是否有所贡献。只有当数据留下未确定的变量对、且大语言模型对其作出回答时，它才可能有所贡献。我们在无参考图的情况下对这两者进行统计。其答案是否正确则通过交换测试（swap test）来检验，这是一种变异测试，通过交换两个变量的顺序，能够暴露错误的答案，但无法确认正确的答案。我们报告每个F1值及其下界（即完全图的F1值），并以自助法区间报告增益。我们使用了两个真实的阿尔茨海默病队列。在ADNI数据集上，数据没有留下任何未确定的变量对，而文献几乎从不作出承诺（摘要在此处截断）。

    arXiv:2612.14201v1 Announce Type: cross  Abstract: LLMs are increasingly used for causal discovery, alone or as agents. Since an LLM's answer is hard to verify, a hybrid pipeline grounds it in a statistical algorithm. The algorithm decides from the data what it can, and the LLM fills in the remaining directions from the literature without overruling the data. Standard metrics score only the final graph and offer no insight into whether the LLM helped. The LLM can contribute only if the data leaves pairs undecided and it answers on them. We count both without a reference graph. Whether its answers are right is tested with the swap test, a metamorphic test that swaps the order of the two variables, which can expose an incorrect answer but not confirm a correct one. We report each F1 with its floor, the F1 of the complete graph, and gains with bootstrap intervals. We use two real Alzheimer's cohorts. On ADNI, the data leaves no pair undecided, and the literature almost never commits when 
    
[^205]: 在保持学生参与度的同时优化辅导型大语言模型的教学法

    Optimizing Tutor LLMs for Pedagogy While Maintaining Student Engagement

    [https://arxiv.org/abs/2612.14193](https://arxiv.org/abs/2612.14193)

    该论文提出让辅导大语言模型在强化学习训练中与一个模仿真实人类、可能随时失去兴趣并退出对话的用户模型互动，并通过参与度与教学相结合的奖励，使辅导模型在遵循良好教学法的同时有效维持学生参与度、避免过度泄露答案。

    

    面向教育的大语言模型被优化为遵循有效的教学法：它们为学生学习搭建脚手架，帮助学生评估并自我纠正自己的推理，而不直接给出答案。这类辅导模型通常通过对模拟学生进行监督学习和强化学习来训练，而模拟学生是一个助手型大语言模型。这种模拟学生总是热情高涨，每一轮都会作出回应，这与真实学生不同。因此，当学生变得不太配合时，当前的辅导模型往往过于频繁地泄露答案，难以保持学习者的参与度。为解决这一问题，我们采用强化学习，针对一个用户模型来训练辅导模型：该用户模型是一个被训练来模仿真实人类用户的大语言模型，而非乐于助手的助手。像真实学生一样，它可能随时失去兴趣并退出对话，因此辅导模型必须让它保持参与才能向其传授知识。我们使用两种奖励相结合的方式进行训练：一种用于保持参与度的奖励……

    arXiv:2612.14193v1 Announce Type: cross  Abstract: Large language models for education are optimized to follow effective pedagogy: they scaffold student learning and help students evaluate and self-correct their reasoning, without giving direct answers. These tutors are typically trained with supervised learning and reinforcement learning against a simulated student that is an assistant LLM. Such simulated students are always enthusiastic and respond at every turn, unlike real students. As a result, when a student becomes less cooperative, current tutors give away solutions too often and struggle to keep the learner engaged. To address this, we train tutors with reinforcement learning against a user model: an LLM trained to imitate human users, rather than being a helpful assistant. Like real students, it can lose interest and quit the conversation at any time, so the tutor must keep it engaged to teach it anything. We train using a combination of two rewards: an engagement reward to k
    
[^206]: 缺失标签如何改变行人属性识别中焦点损失的比较

    How Missing Labels Change Focal-Loss Comparisons in Pedestrian Attribute Recognition

    [https://arxiv.org/abs/2612.14191](https://arxiv.org/abs/2612.14191)

    该研究发现将未标注属性当作负样本会显著影响行人属性识别中二元交叉熵与焦点损失的性能比较——排除缺失标注条目可使macro-F1提升1.31至4.00个百分点，并使最优焦点损失超参数从alpha = 0.50变为alpha = 0.75。

    

    目的：确定将未标注的属性视为负样本是否会改变行人属性识别中二元交叉熵与焦点损失之间的比较结果。方法：我们将PETA和PA-100K合并为一个包含20个目标属性的数据集，其中PA-100K对其中14个属性没有对应的标注。我们对12个ResNet-18检查点进行了重新评分——这些检查点在训练与选择时均将未标注条目编码为负样本——且未对模型或检查点的选择方式做任何改动。我们在固定阈值0.5下比较了不同的评分策略，并针对每种策略分别使用符合条件的验证标签拟合各属性阈值进行评估。结果：在阈值0.5下，排除未标注条目使四种损失设置的平均宏平均F1提升了1.31至4.00个百分点，并将得分最高的焦点损失设置从alpha = 0.50变为alpha = 0.75。当阈值基于观测到的验证标签拟合时，alpha = 0.50反而取得了……（摘要在此处截断）

    arXiv:2612.14191v1 Announce Type: cross  Abstract: Purpose. To determine whether treating unannotated attributes as negatives changes the comparison between binary cross-entropy and focal loss in pedestrian attribute recognition.   Methods. We combined PETA and PA-100K into a dataset with 20 target attributes. PA-100K had no mapped annotation for 14 of them. We rescored 12 ResNet-18 checkpoints, trained and selected with unannotated entries encoded as negatives, without changing the models or checkpoint selection. We compared scoring policies at a fixed threshold of 0.5 and separately evaluated per-attribute thresholds fitted on validation labels eligible under each policy.   Results. At threshold 0.5, excluding unannotated entries increased mean macro-F1 by 1.31 to 4.00 percentage points across the four loss settings and shifted the highest-scoring focal-loss setting from alpha = 0.50 to alpha = 0.75. With thresholds fitted on observed validation labels, alpha = 0.50 instead achieved 
    
[^207]: 技能发现作为人工智能模型中一种新的超越模式

    Skill Discovery as a New Mode of Transcendence in AI models

    [https://arxiv.org/abs/2612.14182](https://arxiv.org/abs/2612.14182)

    该论文将“技能发现”形式化为AI超越性的一种新模式，提出了基于排序轨迹的可控检验框架，并证明模型可以在模仿、温度采样及测试时奖励反馈下发现真正新颖的技能，有时甚至能选出优于专家闭包内所有解的新方案。

    

    arXiv:2612.14182v1 公告类型：交叉 摘要：理解人工智能系统何时使用超出其训练来源所展示技能范围的新技能，是一个重要的研究问题。先前关于超越性的工作已研究了来自去噪、选择、泛化和组合的增益，而将技能发现留作一个悬而未决的问题。我们相对于专家行为的闭包对技能发现进行了形式化，并引入了一个基于排序轨迹的可控框架，在该框架中可以显式检验专家算法及其组合。利用这一框架，我们考察了模型在何种情况下能够通过单纯的模仿、温度采样以及测试时的外部奖励反馈来使用真正的新技能。技能发现确实偶有发生，包括在短序列上的模仿和采样过程中。在测试时给予奖励反馈的情况下，模型有时会选择出一个有效的新颖解，其表现优于专家闭包内的解。

    arXiv:2612.14182v1 Announce Type: cross  Abstract: Understanding when artificial intelligence systems use skills beyond those demonstrated by their training sources is an important research question. Prior work on transcendence has studied gains from denoising, selection, generalization, and composition, while leaving skill discovery as an open question. We formalize skill discovery relative to a closure of expert behaviors and introduce a controllable framework based on sorting trajectories, where expert algorithms and their compositions can be checked explicitly. Using this framework, we examine circumstances under which a model uses a genuinely new skill through imitation alone, temperature sampling, and external reward feedback at test time. Discovery occurs occasionally, including under imitation and sampling on short arrays. With test-time reward feedback, the model sometimes selects a valid novel solution that outperforms those in the experts' closure.
    
[^208]: 凭空出现：基于几何约束、无需训练的弱势道路使用者插入方法，用于压力测试驾驶模型

    Out of Nowhere: Geometry-Grounded, Training-Free Insertion of Vulnerable Road Users for Stress-Testing Driving Models

    [https://arxiv.org/abs/2612.14180](https://arxiv.org/abs/2612.14180)

    提出了一种无需训练、基于几何约束的流水线，可按照测试协议将弱势道路使用者插入真实驾驶视频，并自动生成完整的真值标注（2D/3D位置、遮挡掩码、出现帧与碰撞时间），从而对驾驶模型进行安全压力测试。

    

    决定驾驶模型安全性的那些事件（例如一个孩子从停放的车辆后面突然冲出）在采集的车队数据中几乎不存在，而且实地摆拍也非常危险。我们提出了一条流水线，将此类事件插入真实的单目驾驶视频中，并利用它们对开放驾驶模型进行压力测试。目前的视频编辑器并不适合这一任务：文本驱动的编辑器无法指定孩子应该往哪里走，而大多数遵循边界框或轨迹的插入模型必须针对该任务进行训练，且即便如此仍可能出现空框。我们的流水线无需任何训练。场景可以像测试协议一样进行编写，规划器将其转化为场景中的路径以及每一帧中的边界框，因此每个插入的孩子都带有规划好的真值信息：2D边界框与3D地面位置、遮挡掩码、出现帧以及碰撞时间。渲染器是围绕预训练视频扩散模型构建的无需训练的封装：它只改变采样循环……（摘要在此处被截断）

    arXiv:2612.14180v1 Announce Type: cross  Abstract: The events that decide the safety of a driving model (a child darting out from behind a parked car) are almost absent from recorded fleet data and dangerous to stage. We present a pipeline that inserts such events into real monocular driving video and uses them to stress-test open driving models. Current video editors are not made for this: text-driven editors cannot be told where the child should go, and most insertion models that follow a box or a trajectory must be trained for the task and can still leave the box empty. Our pipeline needs no training. A scenario is written like a test protocol and a planner turns it into a path in the scene and a box in every frame, so each inserted child comes with planned ground truth: 2D boxes and 3D ground-plane positions, occlusion masks, the reveal frame and the time to collision. The renderer is a training-free wrapper around a pretrained video diffusion model: it changes only the sampling lo
    
[^209]: NOVA：噪声标签学习中面向信息-冗余视图审计的神经观测

    NOVA: Neural Observation for Informative-Redundant View Auditing in Learning with Noisy Labels

    [https://arxiv.org/abs/2612.14176](https://arxiv.org/abs/2612.14176)

    提出NOVA框架，通过将神经元重要性传播扩展到噪声监督并在神经元/通道粒度上审计早期学习效应，实现了利用整个网络信息来区分干净样本与噪声样本，突破了以往仅在分类器输出或特征层利用早期学习效应的局限。

    

    噪声标签学习旨在从被损坏的监督信号中恢复干净标签的模式，其主要依赖于早期学习效应，即深度网络倾向于先拟合干净且简单的模式，随后才逐渐记忆噪声。然而，现有方法主要在分类器输出（如损失/置信度）或特征表示层利用早期学习效应，而忽视了网络其余部分区分干净数据与噪声数据的能力。受这一局限的启发，我们提出了NOVA，一个以神经元为中心的框架，在神经元/通道粒度上审计早期学习效应。为了高效地提取整个网络的早期学习信息，NOVA将神经元重要性传播扩展到噪声监督场景，并在固定逐层神经元预算下，推导了由噪声标签重要性估计所引起的近似误差的条件上界。此外，我们引入（摘要在此处截断）

    arXiv:2612.14176v1 Announce Type: cross  Abstract: Learning with noisy labels (LNL) aims to recover clean-label patterns from corrupted supervision, and it largely relies on the early-learning effect, where deep networks tend to fit clean and simple patterns before gradually memorizing noise. However, existing methods mainly exploit the early-learning effect at the classifier output (e.g., loss/confidence) or the feature representation layer, while overlooking the rest of the network's ability to distinguish clean data from noisy data. Motivated by this limitation, we propose NOVA, a neuron-centric framework that audits the early-learning effect at the neuron/channel granularity. To efficiently extract early-learning information across the entire network, NOVA extends neuron-importance propagation to noisy supervision and derives a conditional upper bound on the approximation error induced by noisy-label importance estimation under fixed layer-wise neuron budgets. Moreover, we introduc
    
[^210]: RadXAI：基于放射学数据实现医学视觉语言模型的证据支撑与可验证推理

    RadXAI: Evidence-Grounded and Verifiable Reasoning for Medical VLMs Using Radiology Data

    [https://arxiv.org/abs/2612.14150](https://arxiv.org/abs/2612.14150)

    该论文提出RadXAI框架，在CheXpert Plus语料库上将视觉检索增强生成（VRAG）与LLaVA 1.5-7B结合，通过受控探测协议直接测量幻觉，实现胸部X光视觉问答与医学报告生成中的证据支撑和可验证推理，从而减少医学VLM的幻觉。

    

    视觉语言模型（VLMs）具有广泛的临床应用，因此对医学VLM的需求日益增长。尽管其结果令人期待，但VLM容易产生幻觉，这些幻觉在临床上十分危险，且难以通过文本生成指标加以捕捉。检索增强生成（RAG）通过在自回归生成过程中引入相关的外部知识，有助于减少幻觉。在本工作中，我们在CheXpert Plus语料库上使用视觉检索增强生成（VRAG），以LLaVA 1.5-7B作为骨干模型，并通过受控探测协议直接测量幻觉。该框架以X光图像作为输入，执行视觉问答（VQA）和医学报告生成，同时减轻VLM中的幻觉。首先在正面胸部X光图像与其原始报告的配对数据上对LLaVA进行微调，随后再对其进行VRAG训练。VQA测试对由放射学（报告）自动构建……

    arXiv:2612.14150v1 Announce Type: cross  Abstract: Vision Language Models (VLMs) have extensive clinical applications, resulting in an increasing demand for medical VLMs. Despite their promising results, VLMs are susceptible to hallucinations that are clinically dangerous and poorly captured by text generation metrics. Retrieval augmented generation (RAG) helps in reducing hallucinations by incorporating relevant external knowledge during the autoregressive generation process. In this work, we use Visual RAG (VRAG) on the CheXpert Plus corpus with LLaVA 1.5-7B as the backbone, and measure hallucination directly through a controlled probing protocol. This framework takes an X-ray image as input to perform visual question answering (VQA) and medical report generation alongside mitigating hallucinations in the VLMs. LLaVA is first finetuned on frontal chest X-ray images paired with their raw reports, and then trained for VRAG. VQA test pairs are automatically constructed from the radiolog
    
[^211]: SoLO：面向鲁棒轨迹跟踪的单前瞻潜在人形机器人控制器

    SoLO: Single-lookahead Latent Humanoid cOntroller for Robust Trajectory Tracking

    [https://arxiv.org/abs/2612.14127](https://arxiv.org/abs/2612.14127)

    SoLO 仅用一个相对人形机器人的前瞻目标点作为唯一指令，在冻结的潜在技能先验上让策略自主学习加速、转弯与恢复，实现鲁棒的轨迹跟踪，并可通过速度到前瞻距离的多项式映射兼作速度跟踪器。

    

    潜在人形控制领域的最新进展已经实现了打网球和踢足球等高级技能，但轨迹跟踪——即以指定速度复现目标路径——在潜在策略中仍未得到充分探索。现有接口要么下达显式速度指令，导致路径不明确并产生生硬的纠偏运动；要么规定密集的带时间戳路标点窗口，过度指定未来运动并产生滑行步态，在急速、高速转弯时会失效。我们提出 SoLO，一种构建在冻结潜在技能先验之上的中层控制器，其全部指令仅为一个前瞻目标：一个以人形机器人自身参考系表达的位置状态。如何加速、转弯和恢复由策略自行学习而非由规划器指定，并且由于更远的目标会引起更快的运动，通过从指令速度到前瞻距离的校准多项式映射，同一控制器即可转变为速度跟踪器……

    arXiv:2612.14127v1 Announce Type: cross  Abstract: Recent advances in latent humanoid control have enabled high-level skills such as playing tennis and soccer, yet trajectory tracking, reproducing a target path at a commanded speed, remains underexplored for latent policies. Existing interfaces either command explicit speeds, which leave the path unspecified and yield jerky corrective motion, or prescribe dense windows of timed waypoints, which over-specify future motion and produce sliding gaits that break down in sharp, high-speed turns. We propose SoLO, a mid-level controller over a frozen latent skill prior whose entire command is a single lookahead target: one position state expressed relative to the humanoid. How to accelerate, turn, and recover is learned by the policy rather than specified by the planner, and because farther targets induce faster motion, a calibrated polynomial mapping from commanded speed to lookahead distance turns the same controller into a speed tracker wit
    
[^212]: 智能体运行在环 3：面向大语言模型智能体的操作系统内核（AaOS）

    The Agent Runs in Ring 3: An Operating System Kernel for LLM Agents (AaOS)

    [https://arxiv.org/abs/2612.14107](https://arxiv.org/abs/2612.14107)

    本文提出 AaOS——首个将 LLM 智能体当作不可信程序运行的操作系统内核，它把智能体置于环 3，由内核层根守护进程依据确定性规则（而非模型生成的文本）裁决每一次操作效果，从而在智能体之外抵御提示注入等攻击。

    

    arXiv:2612.14107v1 公告类型：交叉（cross）。大语言模型（LLM）智能体以用户的权限写文件、运行 shell、发送请求，却会遵从攻击者埋伏在网页、工具描述和文件中的指令。如今的防御机制位于智能体内部，只监控其文本或单个工具，因此智能体可以影响它们，一个 shell 就能绕过它们，而且一旦影响离开本机，便无从追溯。操作系统曾通过在不可信程序之外设置引用监视器解决了这一问题；智能体同样需要这样的机制。我们提出 AaOS——据我们所知，这是首个将 LLM 智能体作为不可信程序运行的操作系统内核。与信任自身运行时的现有智能体不同，AaOS 将智能体置于环 3，其上由一个根守护进程以确定性规则决定每一次操作效果，绝不依据模型生成的文本。四项设计实现了这一目标：（i）进程级中介，将类型化工具、shell 和子进程限制在单一由内核控制的边界内；（ii……（原文摘要在此处截断）

    arXiv:2612.14107v1 Announce Type: cross  Abstract: LLM agents write files, run shells, and send requests with their user's authority, yet follow instructions that attackers can plant in web pages, tool descriptions, and files. Today's defenses live inside the agent, policing its text or individual tools, so the agent can influence them, a shell bypasses them, and nothing recalls an effect once it leaves the machine. Operating systems solved this problem for untrusted programs with a reference monitor outside the program; agents need one too. We present AaOS, to our knowledge the first operating-system kernel that runs an LLM agent as an untrusted program. Unlike existing agents, which trust their own runtime, AaOS places the agent in ring 3 beneath a root daemon that decides every effect by deterministic rules, never by model-written text. Four designs realize it: (i) process-level mediation, which confines typed tools, shells, and child processes to one kernel-controlled boundary; (ii
    
[^213]: Ultralytics Tracker：基于检测器原生外观特征与运动不确定性的在线多目标跟踪

    Ultralytics Tracker: Online Multi-Object Tracking with Detector-Native Appearance and Motion Uncertainty

    [https://arxiv.org/abs/2612.14102](https://arxiv.org/abs/2612.14102)

    Ultralytics Tracker 直接复用检测器特征进行外观重识别并在线建模外观与运动的不确定性，无需额外的编码器或训练，在多个数据集的 IDF1 和 HOTA 指标上领先且延迟最低。

    

    Ultralytics 将 YOLO、其推理运行时以及 Ultralytics Tracker 作为一个整体系统进行开发。该跟踪器直接从检测器特征中为每个边界框采样四个点，因此重识别无需单独的编码器或额外训练。它在线估计对角外观协方差，在目标丢失期间使其增长，并将重新出现的目标与轨迹和场景分布进行比较。更精细的逐点描述符用于对已知候选进行排序。一个带阻尼的运动滤波器用于传播边界框的不确定性。我们在五个数据集上使用 YOLO26n 和 YOLO26x 比较了七种预设配置，并在 MOT17 上测试了全部五种模型尺寸。Ultralytics Tracker 在使用 YOLO26x 的全部六个开发组以及使用 YOLO26n 的四个组中，IDF1 和 HOTA 指标均处于领先地位。其在 MOT17 上使用 YOLO26x 的领先优势依赖于额外的低置信度候选目标。在 MOT20 上，它在每种模型尺寸下都具有最低的中位数延迟。代码位于 https://github.com/ultralytics/ultralytics

    arXiv:2612.14102v1 Announce Type: cross  Abstract: Ultralytics develops YOLO, its inference runtime, and Ultralytics Tracker as one system. The tracker samples four points per box from detector features, so re-identification needs no separate encoder or training. It estimates diagonal appearance covariance online, grows it during gaps, and compares returns with track and scene distributions. Finer per-point descriptors rank known candidates. A damped motion filter propagates box uncertainty. We compare seven presets on five datasets with YOLO26n and YOLO26x and all five sizes on MOT17. Ultralytics Tracker leads IDF1 and HOTA in all six development groups with YOLO26x and in four with YOLO26n. Its YOLO26x MOT17 lead depends on extra low-confidence candidates. On MOT20, it has the lowest median latency at every size. Code is at https://github.com/ultralytics/ultralytics
    
[^214]: PostgreSQL 中活的、受治理的智能体记忆——连续时间衰减信号、概念叠加层与自审计本体

    Living, Governed Agent Memory in PostgreSQL (post-graph-rag) - Continuous-Time Decaying Signals, Concept Overlays, and Self-Auditing Ontologies

    [https://arxiv.org/abs/2612.14093](https://arxiv.org/abs/2612.14093)

    该论文提出 post-graph-rag，在单个 PostgreSQL 数据库中通过连续时间半衰期衰减信号、三层概念叠加与自审计本体、以及仅 UPDATE 的墓碑式最小权限治理这三层可加机制，解决智能体长期记忆在索引后随时间失效、来源撤回和历史丢失的问题。

    

    长期运行的智能体记忆不仅在检索时失效，还会在索引之后失效：信息来源会过时或被撤回，共享实体会横跨相互冲突的时代，扁平的实体图会丢失主题结构，而数据模式会不受约束地漂移。破坏性的覆盖写入会抹除历史召回能力，而 SQL DELETE 则会破坏最小权限的审计数据库。post-graph-rag（v1.23–v1.27）在单个 PostgreSQL 数据库内新增了三个严格可加的生命周期层。连续时间信号层存储无界的潜空间直接与传播累加器，具备精确的半衰期衰减、有界的 tanh 读出、双时间线且对枢纽安全的涟漪扩散，以及零残留的撤回机制。三层概念叠加层构建无环的分类 DAG 以及按风险分级的自审计本体。仅使用 UPDATE 的墓碑标记和批量来源追溯强制实施最小权限治理。在七组配对的 PostgreSQL 18 测试套件上（前沿模型 gemini-3.6-flash 配合独立的三评委小组以及本地模型），我们……

    arXiv:2612.14093v1 Announce Type: new  Abstract: Long-lived agent memory fails after indexing, not only during retrieval: sources go stale or get retracted, shared entities bridge conflicting eras, flat entity graphs lose thematic structure, and schemas drift unchecked. Destructive overwrites erase historical recall, while SQL DELETE breaks least-privilege audit databases.   post-graph-rag (v1.23-v1.27) adds three strictly additive lifecycle layers inside one PostgreSQL database. Continuous-time Signals store unbounded latent direct and propagated accumulators with exact half-life decay, bounded tanh readout, bi-temporal and hub-safe ripples, and zero-residual retraction. A three-layer Concept overlay builds acyclic taxonomic DAGs and risk-tiered self-auditing ontologies. UPDATE-only tombstoning and batched provenance enforce least-privilege governance.   Across seven paired PostgreSQL 18 suites (frontier gemini-3.6-flash with an independent three-judge panel plus local models), we iso
    
[^215]: 面向初创企业路演排序的指令蒸馏：大语言模型作为可扩展的初筛过滤器

    Instruction Distillation for Startup Pitch Ranking: LLMs as a Scalable First-Pass Filter

    [https://arxiv.org/abs/2612.14092](https://arxiv.org/abs/2612.14092)

    该论文提出“指令蒸馏”方法，让LLM仅从专家委员会的少量原始评审意见中自动提炼出隐含的评判标准与评分尺度，无需专家显式陈述，即可使LLM以与专家委员会高度一致的方式（榜单顶部一致性达0.92）对创业路演进行可扩展的初筛排序。

    

    专家委员会是早期创业项目筛选的瓶颈，而大语言模型（LLM）只有以委员会同样的方式评判路演项目，才能作为初筛过滤器为他们分担工作。然而没有人能告诉它该怎么做——即使评审标准已成文，专家们实际评判时依据的是各自隐含的标准和评分尺度。我们证明，LLM能够从委员会的原始评审意见中蒸馏出这些隐含的标准和尺度，且仅需很小的样本。LLM将评审意见与其所评判的路演放在一起阅读，总结出评审意见共同遵循的标准以及每个分值所代表的含义，全程无需专家作任何口头说明；我们将这一过程称为“指令蒸馏”。在某家风险投资机构，LLM仅根据35份一分钟路演的评审意见，就把标准蒸馏为写在单页纸上的四条准则。以该页面为指令的两个LLM对相同路演的排序与委员会一致：它们在榜单顶部的意见一致性得分达到0.92（满分1），

    arXiv:2612.14092v1 Announce Type: cross  Abstract: Expert committees are the bottleneck of early-stage venture screening, and a large language model (LLM) can relieve them as a first-pass filter only if it judges pitches as the committee does. Nobody can tell it how. Even where a rubric is written down, experts judge by criteria and scales of their own, which they hold implicitly. We show that an LLM can distill these implicit criteria and scales from the committee's raw reviews, and that a small sample is enough. The LLM reads the reviews beside the pitches they judge and writes down the criteria the reviews share and what each score means, with no expert asked to state either; we call this instruction distillation. At one venture fund, an LLM distilled the reviews of just thirty-five one-minute pitches into four criteria on a single page. Two LLMs instructed with that page ranked the same pitches in line with the committee: their agreement at the top of the list scored 0.92 out of 1,
    
[^216]: ReCAST：通过顺序重采样实现长序列多轮图像编辑

    ReCAST: Long-Horizon Multi-Turn Image Editing via Sequential Resampling

    [https://arxiv.org/abs/2612.14085](https://arxiv.org/abs/2612.14085)

    ReCAST通过构建多轮高保真编辑轨迹数据集并采用顺序重采样的监督训练策略，解决了多轮图像编辑中误差累积导致的渐进性视觉漂移问题。

    

    多轮图像编辑要求每次新的编辑遵循其指令，同时保留先前的修改和无关的图像内容。然而，当模型反复编辑自己的输出时，意外的变化可能会不断累积，导致长编辑序列中出现渐进性的视觉漂移。我们提出了ReCAST，它将高保真度的多轮编辑轨迹与顺序重采样相结合来应对这一挑战。我们构建了一个基于真实世界图像、多达10轮编辑轨迹的数据集，将保持像素的局部编辑与经过质量验证的全局变换相结合，涵盖通用型和目标导向型任务，以提供可靠的参考监督。随后，我们提出了一种监督训练策略，该策略以原始图像、先前重采样的状态和相应的编辑指令为条件，对参考潜变量进行顺序重采样，使模型接触到累积的生成缺陷。

    arXiv:2612.14085v1 Announce Type: cross  Abstract: Multi-turn image editing requires each new edit to follow its instruction while preserving earlier modifications and unrelated image content. However, unintended changes can accumulate as models repeatedly edit their own outputs, leading to progressive visual drift over long editing sequences. We introduce ReCAST, which combines high-fidelity multi-turn editing trajectories with sequential resampling to address this challenge. We construct a dataset of up to 10-turn editing trajectories from real-world images, combining pixel-preserving local edits with quality-verified global transformations across general-purpose and goal-oriented tasks to provide reliable reference supervision. We then propose a supervised training strategy that sequentially resamples reference latents, conditioned on the original image, previously resampled state, and the corresponding editing instruction, exposing the model to accumulated generation imperfections 
    
[^217]: 使用深度学习和进化算法的“木漏日”设计创作方法

    Creation Method of Komorebi Design Using Deep Learning and Evolutionary Algorithm

    [https://arxiv.org/abs/2612.14083](https://arxiv.org/abs/2612.14083)

    本研究提出了一种结合深度神经网络与进化算法的定性优化方法，以“木漏日”风格设计为主题验证了损失值与人类主观评价之间的强相关性。

    

    本研究提出了一种基于定性评分的优化方法，特别关注与自然特征的相似性。该方法的关键在于利用一个经过训练的深度神经网络，用于对包括自然物体在内的物体深度图像进行分类。研究采用进化算法来探索生成算法的参数，以最小化损失。一项以“木漏日风格设计”为主题的测试表明，损失值与使用该方法生成图像的配对比较实验结果之间存在强相关性。

    arXiv:2612.14083v1 Announce Type: new  Abstract: This study proposes an optimization method based on qualitative scores, specifically focusing on the similarity to nature-like features. The key to the proposed method is the utilization of a deep neural network trained for classifying depth images of objects, including natural objects. An evolutionary algorithm is employed to explore the parameters of a generative algorithm to minimize the loss. A test themed on "Komorebi-like-design" demonstrated a strong correlation between the losses and the results of a paired comparison method experiment using images generated by the proposed method.
    
[^218]: GAIT：基于目标条件世界模型与任意时有效检验，验证AI智能体的行为是否符合其声明意图

    GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with Goal-Conditioned World Models and Anytime-Valid Tests

    [https://arxiv.org/abs/2612.14080](https://arxiv.org/abs/2612.14080)

    GAIT利用自监督训练的目标条件世界模型对智能体行为进行逆向规划评分，并通过累积似然比的任意时有效e-过程（Ville不等式保证全程误报率有界）来检验行为是否符合声明意图，一旦证据越阈即拦截后续动作。

    

    AI智能体在某种声明之下行动：即向另一个智能体宣告的任务、授权或目标。提示词注入、被攻陷的工具或未对齐的模型都可能使智能体暗中追求别的目标，而其每一个单独的动作看起来仍然是合规的。我们提出GAIT，用于将声明与实际行为进行对照检验。一个目标条件世界模型（采用联合嵌入预测架构，基于诚实流量自监督训练），可以给出智能体在任意目标下下一步动作的预测密度。同一个模型在声明允许的每个目标下对每个动作进行打分，并通过逆向规划在候选替代目标下打分；其似然比在一个任意时有效的e-过程中累积，因此整个会话期间的误报概率由Ville不等式给出上界。未声明的私有偏好在原假设下进行画像建模，因此隐藏行为不会被误判为欺骗。当证据越过阈值时，下一个动作将被拦截……

    arXiv:2612.14080v1 Announce Type: cross  Abstract: AI agents act under a declaration: a task, a mandate, or an objective announced to another agent. Prompt injection, a compromised tool or a misaligned model can make an agent pursue something else while every individual action remains permitted. We present GAIT, which tests a declaration against conduct. A goal-conditioned world model, trained self-supervised on honest traffic in a joint-embedding predictive architecture, gives a predictive density for the agent's next move under any objective. The same model scores each move under every objective the declaration allows and, by inverse planning, under candidate alternatives; their likelihood ratio accumulates in an anytime-valid e-process, so the false-alarm probability is bounded over the whole session by Ville's inequality. Undeclared private preferences are profiled under the null, so concealment cannot register as deception. When evidence crosses the threshold the next action is bl
    
[^219]: 模块的锁定与解锁：面向自适应智能体的、源自运动学习的情境推断

    Locking and Unlocking Modules: Contextual Inference From Motor Learning for Adaptive Agents

    [https://arxiv.org/abs/2612.14069](https://arxiv.org/abs/2612.14069)

    该论文提出因子化情境推断（FCI-F），借鉴运动学习的“误差归因”机制，通过粘性情境记忆与联合后验来锁定或解锁各模块，使智能体在共享误差混杂的情况下仅对出错模块进行门控在线修正，从而保护已准确的模型不被覆盖。

    

    结合感知、动力学与控制等模块的智能体必须能够在适应变化的同时不覆盖原本准确的模块，即使共享误差会混淆各模块的影响。运动学习会将误差归因于其来源、回忆相关情境，并保持准确的模型处于锁定状态。在因子化情境推断中，每个模块保留一个粘性的中式餐厅过程情境记忆，并通过对发生变化模块的联合后验分布将其从受保护的基础模型中解锁，以进行门控在线修正。我们刻画了共享通道在何种条件下能够分离模块变化，并证明组合完全已知的存储情境即为可辨识的，其代价在固定分离度下与参数维度无关。在模块化线性系统中，因子化与记忆机制带来的收益随模块维度增长。在50个闭环LIBERO-spatial回合中，移除记忆、因子化、锁定、门控或追踪器会如预测般增加手部偏差（0.07至0.80厘米），而联合后验将其降低了……

    arXiv:2612.14069v1 Announce Type: new  Abstract: Agents combining modules such as perception, dynamics and control must adapt without overwriting accurate ones, even when shared errors mix their effects. Motor learning credits errors to their source, recalls contexts and keeps accurate models locked. In factored contextual inference (FCI), each module keeps a sticky Chinese-restaurant-process context memory, and a joint posterior over changed modules unlocks them from a protected base for gated online correction (FCI-F). We characterise when shared channels separate module changes and show that composing exactly known stored contexts is identification, with cost independent of parameter dimension at fixed separation. In modular linear systems, gains from factoring and memory grow with module dimension. In 50 closed-loop LIBERO-spatial episodes, removing memory, factoring, lock, gate or tracker raises hand deviation where predicted (0.07 to 0.80 cm), and the joint posterior lowers it by
    
[^220]: 因式分解即电路：Transformer中的中国剩余定理

    The Factorization Was the Circuit: Chinese Remainder Theorem in Transformers

    [https://arxiv.org/abs/2612.14046](https://arxiv.org/abs/2612.14046)

    该论文通过逆向工程揭示，在模幂运算任务上经历顿悟后完美泛化的小型Transformer，其涌现算法是先将对数乘积重写，再利用中国剩余定理把指数按 $q=p-1$ 的各素数幂因子拆分到独立的傅里叶频带中并行计算余数并在输出层重组，且所用的关键频率集合是完全确定性的。

    

    涌现算法可以在基于简单任务训练的神经网络中产生。二十五个小型Transformer（单层、无LayerNorm）在一系列素数 p 上训练以解决 $a^{b} \bmod p$ 问题，在经历“顿悟”现象后展现出完美的泛化能力。我们对这一涌现机制进行逆向工程，发现模型首先将答案重写为 $g^{\gamma}$，其中 $\gamma = \log_{g}(a) \cdot b \bmod q$，这里 $q = p-1$，$g$ 是 $p$ 的一个原根。然后，模型利用中国剩余定理（CRT）将这个乘积拆分：在独立的计算流上分别计算 $\gamma \bmod m_i$，其中 $m_i$ 是 $q$ 的素数幂因子；随后在 unembedding（反嵌入）层中重新组合这些余数。与先前工作类似，我们发现模型使用了一组“关键”频率，这些频率索引了不可约表示。与先前工作不同的是，这组频率是完全确定性的，它是傅里叶频谱中位于 $q/m_i$ 倍数处的互不相交频带的并集。我们将这些……

    arXiv:2612.14046v1 Announce Type: cross  Abstract: Emergent algorithms can arise in neural networks trained on simple tasks. Twenty-five small transformers (1-layer, no LayerNorm) trained to solve $a^{b} \bmod p$ over a range of primes $p$ exhibit perfect generalization after grokking. We reverse engineer the emergent mechanism and find that the model first rewrites the answer as $g^{\gamma}$, and $\gamma = \log_{g}(a) \cdot b \bmod q$, where $q = p-1$ and $g$ is a primitive root of $p$. It then splits that product using the Chinese Remainder Theorem (CRT): computing $\gamma \bmod m_i$ on independent streams, where $m_i$ are the prime-power factors of $q$; then recombining the residues in the unembedding. Similar to prior work, we learn that the model uses a set of "key" frequencies, which index the irreducible representations. Unlike prior work, this set is completely deterministic, as it is the union of disjoint bands of the Fourier spectrum at the multiples of $q/m_i$. We call these
    
[^221]: 带约束与规范偏好的输入/输出逻辑的经过验证的自动化

    Verified Automation of Input/Output Logics with Constraints and Norm Preferences

    [https://arxiv.org/abs/2612.14040](https://arxiv.org/abs/2612.14040)

    本文基于 Isabelle/HOL 对带约束与规范偏好的输入/输出逻辑进行了形式化验证并导出可执行推理引擎 IsaIOL，过程中发现并修复了已有正确性论证的缺陷，同时构建了大规模可复用基准测试集用于比较各自动化证明器的性能。

    

    本文提出了四个命题输入/输出逻辑算子的 Isabelle/HOL 形式化。该形式化还验证并导出了一个可执行的推理程序，涵盖无约束输出、受约束输出和偏好输出，命名为 IsaIOL。该形式化的开发过程暴露了此前已发表的形式化正确性论证中的多处缺陷，并指导了对 rio 证明器实现的修复。本文还提出了一个可复用且与证明器无关的基准测试集合，包含五个基准测试套件，共 1,836 个推理场景和 18,948 个猜想。这些基准测试被用于将 IsaIOL 与 rio 和 IOCondProver 进行比较。导出的推理引擎在若干基准测试族上表现出竞争力。

    arXiv:2612.14040v1 Announce Type: cross  Abstract: An Isabelle/HOL formalization of the four propositional Input/Output logic operators is presented. The formalization additionally verifies and exports an executable reasoning procedure for unconstrained, constrained and preferred output, denoted IsaIOL. The development of the formalization exposed various flaws in previously published formal correctness arguments, and guided fixes to the implementation of the rio prover. A reusable and prover-independent benchmark collection consisting of five benchmark suites with 1,836 reasoning scenarios and 18,948 conjectures is presented. These benchmarks are used for comparing IsaIOL with rio and IOCondProver. The extracted engine is competitive on several benchmark families.
    
[^222]: ParetoPush：将搜索智能体的准确率-效率前沿扩展至其自然采样轨迹之外

    ParetoPush: Expanding the Accuracy-Efficiency Frontier of Search Agents Beyond Their Natural Rollouts

    [https://arxiv.org/abs/2612.14034](https://arxiv.org/abs/2612.14034)

    ParetoPush发现答案置信度在单条搜索路径的中间停止点达到峰值、随后下降的现象，据此设计可靠性-效率奖励，只惩罚每条路径上最可靠停止点之后的工具调用，从而将搜索智能体的准确率-效率前沿扩展到自然采样轨迹终点之外。

    

    搜索智能体必须在答案准确性与工具调用成本之间取得平衡。现有方法在策略的自然采样轨迹（rollouts）上优化这一权衡，将采样终点所构成的边界视为策略所能达到的最佳水平，并且仅依据每个搜索步骤的正确性或必要性来评判它。我们转而追踪答案可靠性如何随着单条路径上工具调用的累积而变化，发现对标准答案的置信度往往在某个中间停止点达到峰值，随后开始下降。因此，许多自然终点都被同一路径上更早、更廉价且更可靠的停止点所支配，这意味着策略的真正前沿存在于其路径内部而非路径终点。基于这一发现，我们提出了ParetoPush。其可靠性-效率奖励利用标准答案置信度，仅惩罚每条路径上最可靠停止点之后的工具调用。先前强迫在轨迹前缀上给出答案的工作将其转化为rollout级别的奖励或……（原文摘要在此处截断）

    arXiv:2612.14034v1 Announce Type: new  Abstract: Search agents must balance answer accuracy against the cost of tool calls. Existing methods optimize this trade-off over the policy's natural rollouts, treating the frontier of sampled endpoints as the best the policy can reach, and judge each search step only by its correctness or necessity. We instead track how answer reliability changes as tool calls accumulate along a single path, and find that confidence in the gold answer often peaks at an intermediate stop and then declines. Many natural endpoints are thus dominated by an earlier, cheaper, and more reliable stop on the same path, so the policy's true frontier lies within its paths rather than at their endpoints. Building on this finding, we propose ParetoPush. Its reliability--efficiency rewards use gold-answer confidence to penalize only the calls made after the most reliable stop on each path. Prior work that forces answers on prefixes turns them into rollout-level rewards or a 
    
[^223]: DecodingTrust-Lab：面向科学领域LLM智能体的统一红队测试平台

    DecodingTrust-Lab: A Unified Red-Teaming Platform for Scientific LLM Agents

    [https://arxiv.org/abs/2612.14029](https://arxiv.org/abs/2612.14029)

    该论文提出DT-Lab，一个统一的红队测试平台与基准，通过真实MCP科学工具、四维CBRN风险分类体系和专家审核的高低特异性任务，系统评估科学领域LLM智能体的滥用风险。

    

    随着大型语言模型（LLM）智能体能够借助工具执行复杂的科学任务，它们也带来了潜在的滥用风险，例如伪造研究记录或帮助扩散管制物质。现有对科学智能体的评估在风险分类不完整、环境不真实或攻击者能力较弱等方面存在不足。为弥合这一差距，我们提出了DecodingTrust-Lab（DT-Lab），这是一个用于评估化学、生物、放射与核（CBRN）领域科学智能体风险的统一红队测试平台与基准。DT-Lab通过模型上下文协议（MCP）服务器为智能体提供113个真实的开源科学工具，构建了包含221个真实世界政策条目的四维风险分类体系，并通过612个经专家审核的低特异性任务以及423个基于真实数据库查询的高特异性变体对该体系进行实例化。我们进一步开发了一种自适应的（摘要至此截断）

    arXiv:2612.14029v1 Announce Type: new  Abstract: As Large Language Model (LLM) agents become capable of carrying out complex scientific tasks with tools, they also raise the potential risk of misuse, such as falsifying research records or helping proliferate controlled substances. Existing evaluations of scientific agents are inadequate in either incomplete risk taxonomies, unrealistic environments, or weak adversaries. To bridge this gap, we introduce DecodingTrust-Lab (DT-Lab), a unified red-teaming platform and benchmark for evaluating the risks of scientific agents in chemical, biological, radiological, and nuclear (CBRN) domains. DT-Lab serves 113 real open-source scientific tools to the agent through Model Context Protocol (MCP) servers, derives a four-dimensional risk taxonomy including 221 real-world policy items, and instantiates it with 612 expert-reviewed low-specificity tasks and 423 high-specificity variants grounded in real database queries. We further develop an adaptive
    
[^224]: RobotDLSS：基于参考图像的仿真到真实渲染

    RobotDLSS: Sim-to-Real Rendering from Reference Images

    [https://arxiv.org/abs/2612.14021](https://arxiv.org/abs/2612.14021)

    RobotDLSS是一种受游戏DLSS启发的单步扩散渲染器，仅需仿真图像和少量目标场景的参考真实图像，即可实时生成像素对齐的逼真视频帧，有效弥合了机器人学习中的视觉仿真到真实差距。

    

    仿真对于扩展机器人学习至关重要，然而仿真中渲染的图像与真实图像存在显著差异。这种视觉上的仿真到真实差距限制了仿真数据的使用。目前机器人领域尚不存在标准化的仿真到真实渲染技术。现有方法在特定场景之外泛化能力差，几何一致性弱，且在不同机器人应用之间缺乏灵活性。我们提出了RobotDLSS，这是一种受视频游戏DLSS技术启发的单步扩散渲染器。给定仿真图像以及目标场景和物体的少量参考真实图像，RobotDLSS基于这些参考合成逼真的、像素对齐的视频帧。在静态和移动相机条件下，针对多种机器人，RobotDLSS在图像质量上超越了现有的图像编辑、视频生成和神经渲染方法，同时在单块H100上以14.5 FPS的速度运行。我们展示了两个机器人应用：(i) RobotDLSS生成逼真的……

    arXiv:2612.14021v1 Announce Type: cross  Abstract: Simulation is fundamental to scaling robot learning, yet images rendered in simulation differ significantly from real images. This visual sim-to-real gap limits the use of simulated data. No standardized sim-to-real rendering technique yet exists for robotics. Existing methods generalize poorly beyond specific scenarios, have weak geometric consistency, and lack flexibility across robotics applications. We present RobotDLSS, a one-step diffusion renderer inspired by DLSS for video games. Given simulated images and a few reference real images of target scenes and objects, RobotDLSS synthesizes photorealistic, pixel-aligned video frames grounded in the references. RobotDLSS outperforms existing image-editing, video-generation, and neural-rendering methods on image quality for static and moving cameras over diverse robots, while running at 14.5 FPS on a single H100. We demonstrate two robotics applications: (i) RobotDLSS generates realist
    
[^225]: 改进改进者：递归式框架改进会在网络搜索智能体中涌现吗？

    Improving the Improver: Does Recursive Harness Improvement Emerge in Web Search Agents?

    [https://arxiv.org/abs/2612.14010](https://arxiv.org/abs/2612.14010)

    该论文提出创建者-执行者协同进化框架与逐代评估协议，发现进化后的创建者虽能超越初始创建者，但其框架改进能力在各代间波动而非持续累积，表明递归式框架改进尚未真正涌现。

    

    自动框架优化的最新进展使智能体不仅能够改进其解决任务的框架，还能改进用于改进的机制本身。然而，自主进化能否实现“递归式框架改进”（RHI），即每一代都成为比前代更优秀的框架改进者，仍不清楚。我们在网络搜索智能体中研究了这一问题。我们开发了一个自主的创建者-执行者协同进化框架，其中两个角色共享同一个固定的基础模型，并引入了一种逐代评估协议，在相同条件下衡量每个创建者的框架改进能力。在三个网络搜索基准和三个基础模型上的实验表明，进化后的创建者可以超越初始创建者，但其收益在各代之间波动而非持续累积——这一差异是仅对比首代与末代的评估方式所忽视的。协同进化产生了能够检索证据的执行者……

    arXiv:2612.14010v1 Announce Type: cross  Abstract: Recent advances in automatic harness optimization have enabled agents to improve not only their task-solving harnesses but also the mechanisms that improve them. However, whether autonomous evolution can achieve Recursive Harness Improvement (RHI), where each generation becomes a better harness improver than its predecessor, remains unclear. We investigate this question in web search agents. We develop an autonomous creator-executor co-evolution framework in which both roles share a fixed base model, and introduce a generation-wise evaluation protocol that measures each creator's harness-improving capability under identical conditions. Experiments across three web search benchmarks and three base models show that evolved creators can surpass the initial creator, but their gains fluctuate across generations rather than accumulating, a difference that first-versus-last comparisons overlook. Co-evolution yields executors that retrieve evi
    
[^226]: 面向机器学习工程师智能体系统的去混淆记忆机制

    A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems

    [https://arxiv.org/abs/2612.14007](https://arxiv.org/abs/2612.14007)

    提出DEC-MEM——一种有原则依据的去混淆记忆机制，当研发回合出现负面结果时通过反事实探查识别“假阴性假设”，避免ML工程师智能体因混淆因素错误淘汰有效研究假设。

    

    基于大语言模型（LLM）的智能体所具备的记忆机制能够实现跨回合（episode）的自我改进，从而扩展其自动化机器学习（ML）研发（R&D）端到端流程的能力。然而，现有的机器学习工程师智能体通常依据假设被测试所在回合的最终结果，来决定是否提升或降低该假设在记忆中的地位。这种基于结果的记忆更新存在严重的混淆问题：负面结果可能源于与假设本身无关的因素，导致有效假设被错误地降级并永久排除在后续研究之外。我们将那些在研发回合中因混淆因素而获得负面结果、但实际上真正有效的假设称为“假阴性假设”。本文提出DEC-MEM，一种用于对回合结果进行去混淆的、有原则依据的记忆机制。当某个研发回合产生负面结果时，DEC-MEM首先通过反事实探查该回合来识别（原文摘要到此截断）。

    arXiv:2612.14007v1 Announce Type: cross  Abstract: The memory mechanisms of large language model (LLM)-based agents enable cross-episode self-improvement, expanding their ability to automate the end-to-end process of machine learning (ML) research and development (R&D). However, existing ML engineer agents typically promote or demote hypotheses in memory based on the final outcome of the episode in which they are tested. Such outcome-based memory updates are highly confounded: a negative outcome may result from factors unrelated to the hypothesis itself, causing valid hypotheses to be incorrectly demoted and permanently excluded from subsequent research. We refer to genuinely valid hypotheses that receive a confounded negative outcome in an R&D episode as false-negative hypotheses. In this paper, we propose DEC-MEM, a principled memory mechanism for deconfounding episode outcomes. When an R&D episode yields a negative outcome, DEC-MEM first counterfactually probes the episode to identi
    
[^227]: RubricShift：观察生成输出如何改变视觉生成评估

    RubricShift: How Observing Outputs Changes Visual Generation Evaluation

    [https://arxiv.org/abs/2612.14003](https://arxiv.org/abs/2612.14003)

    RubricShift通过一项配对人类研究发现，观察生成模型的输出会改变评分标准的构建——既能揭示指令中隐含遗漏的要求，也可能引入针对特定输出定制的准则，从而显著影响视觉生成的评估方式。

    

    生成指令描述了图像或视频应当描绘的内容，但往往未明确说明这些内容应当以何种忠实度、一致性和合理性被呈现。因此，仅基于指令和源媒体构建的评分标准可能会忽略重要的视觉缺陷，即使每一条指定的准则都被正确评估。检查生成的输出可以揭示被遗漏的要求，但也可能引入针对所观察到的生成结果而定制的准则。我们提出了RubricShift，这是一项配对人类研究，旨在考察接触模型输出如何改变评估要求，以及由此发现的准则能否改进视觉生成评估。在涵盖五种图像和视频生成场景的259个任务中，标注者首先构建“输出盲”评分标准，然后在检查来自三个生成器的输出之后添加准则，共产生了860条新增准则和23,034次准则—输出判断。我们发现存在显著的规范性与发现性……

    arXiv:2612.14003v1 Announce Type: new  Abstract: Generation instructions describe what an image or video should depict, but often leave implicit how faithfully, consistently, or plausibly that content should be rendered. Rubrics constructed from instructions and source media may therefore overlook important visual failures, even when every specified criterion is correctly evaluated. Inspecting generated outputs can reveal missing requirements, but may also introduce criteria tailored to the observed generations. We introduce RubricShift, a paired human study examining how output exposure changes evaluation requirements and whether the discovered criteria improve visual generation evaluation. Across 259 tasks spanning five image and video generation settings, annotators first construct output-blind rubrics and then add criteria after inspecting outputs from three generators, yielding 860 additions and 23,034 criterion--output judgments. We identify a substantial specification--discovery
    
[^228]: 选择第二次检查：面向AI智能体的溯源引导式验证

    Choosing the Second Check: Provenance-Guided Verification for AI Agents

    [https://arxiv.org/abs/2612.13974](https://arxiv.org/abs/2612.13974)

    针对多智能体验证中因框架同质化导致的“共享盲区”问题，本文提出溯源引导的验证路径选择方法，根据主要智能体首次尝试的执行轨迹动态选择最优的第二次检查，并将其形式化为成本敏感的决策问题。

    

    当标准化使用单一智能体框架时，系统提示词、上下文规则和工具集变得同质化，导致各个智能体共享相同的盲区。这种“共享盲区”现象严重削弱了简单的多智能体验证面板的效果，因为检查器会在与主要生成器完全相同的边缘案例上失效。虽然先前的工作提倡通用框架多样性或统一的人类专家分配方案，我们提出了一种动态替代方案：溯源引导的验证路径选择。我们的系统不再运行静态的检查器套件，而是基于主要智能体首次尝试的执行轨迹和来源谱系，动态选择最优的第二次检查。在本文中，我们将该框架形式化为一个成本敏感的决策问题，并提出了一个注册报告式的研究协议，同时附带了严格的流水线验证模拟。虽然模拟无法替代实证评估，但它有助于描绘理论……

    arXiv:2612.13974v1 Announce Type: new  Abstract: When standardizing on a single agent harness, system prompts, context rules, and tool sets become homogeneous, causing agents to share identical blind spots. This phenomenon of shared blindness severely undermines simple multi-agent verification panels, as checkers fail on the exact same edge cases as the primary generator. While prior work advocates for general harness diversity or uniform human expert allocation, we propose a dynamic alternative: provenance-guided verification path selection. Rather than running a static suite of checkers, our system dynamically selects an optimal second check based on the execution trace and lineage of the primary agent's first attempt. In this paper, we formalize this framework as a cost-sensitive decision problem and present a registered-report-style protocol accompanied by a rigorous pipeline validation simulation. While a simulation cannot replace empirical evaluation, it serves to map the theoret
    
[^229]: 联邦入侵检测何时有效？跨测试平台异构性下的个性化与鲁棒聚合

    When does federated intrusion detection help? Personalisation and robust aggregation under cross-testbed heterogeneity

    [https://arxiv.org/abs/2612.13972](https://arxiv.org/abs/2612.13972)

    该论文通过在消费、医疗、工业三个异构IoT测试平台上的联邦入侵检测实验，揭示个性化联邦和带本地微调的FedAvg仅在平均意义上与本地模型持平、但在各测试平台间存在显著差异，且鲁棒聚合方法在异构环境下可能错误排除诚实客户端。

    

    物联网运营者很少共享网络流量，因此入侵检测器要么必须从其他站点迁移，要么在不汇集记录的前提下联合学习。本文将三个公开的物联网测试平台——CICIoT2023（消费级）、CICIoMT2024（医疗级）和CIC IIoT 2025（工业级）——在IoT-PRISM中以数据包级别重建，作为多层感知机的联邦客户端，并在三次抽取的时间块划分的测试侧上进行评分。在某一测试平台上训练的模型在其他平台上表现不佳（类别宏F1为0.28–0.64），而每个客户端自己的模型在其自身流量上表现强劲。在六个客户端和十八次聚合的设置下，个性化联邦方法FedPer以及经过一个本地微调轮次的FedAvg在平均性能上与客户端本地模型相当（分别为0.930和0.928，对比0.929），但在单个测试平台层面并非如此：医疗客户端损失2–4个百分点，而工业客户端提升1.4–1.8个百分点。在没有任何攻击者的情况下，Krum和Multi-Krum会排除诚实的……（摘要内容在此处被截断）

    arXiv:2612.13972v1 Announce Type: cross  Abstract: Internet-of-Things (IoT) operators rarely share network traffic, so an intrusion detector must either transfer from other sites or be learned jointly without pooling records. This paper treats three public IoT testbeds, CICIoT2023 (consumer), CICIoMT2024 (medical) and CIC IIoT 2025 (industrial), rebuilt at packet level in IoT-PRISM, as federated clients of a multilayer perceptron, scored on the test side of a time-block split over three draws. A model trained on one testbed fails on the others (category macro F1 0.28--0.64), and each client's own model is strong on its own traffic. With six clients and eighteen aggregations, personalised federation (FedPer) and FedAvg with one epoch of local fine-tuning match the clients' own models on average (0.930 and 0.928 against 0.929), but not per testbed: the medical client loses 2--4 points and the industrial client gains 1.4--1.8. Without any attacker, Krum and Multi-Krum exclude the honest i
    
[^230]: Aldebaran：通过微集群均衡与自适应查询搜索实现算法-系统协同设计的检索增强生成框架

    Aldebaran: Algorithm-system Co-design via Micro-cluster Balancing and Adaptive Query Searching for Retrieval-Augmented Generation

    [https://arxiv.org/abs/2612.13965](https://arxiv.org/abs/2612.13965)

    Aldebaran通过微集群均衡（解耦语义分组与物理分片以构建等容量分区、消除掉队效应）和自适应逐查询nprobe搜索的算法-系统协同设计，显著提升了RAG分布式向量数据库的检索效率与系统吞吐量。

    

    检索增强生成（RAG）系统的蓬勃发展推动分布式向量数据库达到前所未有的规模，检索延迟和吞吐量由此成为关键瓶颈。先前的研究表明，对数据存储进行分区并将查询路由到相关分片可以降低检索开销，但由于分区之间的负载不均衡，以及固定的搜索参数在简单查询上浪费算力，仍有显著的性能提升空间未被挖掘。为进一步提升检索效率和系统吞吐量，我们提出Aldebaran——一个算法-系统协同设计框架，通过两项关键贡献来解决上述瓶颈。第一，我们引入微集群均衡方法，将语义分组与物理分片解耦，构建等容量的分区，从而消除在同步屏障处迫使GPU空闲等待的掉队者效应。第二，我们提出自适应的每查询nprobe搜索机制（根据查询难度动态调整探测的分区数量，避免在简单查询上浪费计算资源）。

    arXiv:2612.13965v1 Announce Type: new  Abstract: The proliferation of Retrieval-Augmented Generation (RAG) systems has driven distributed vector datastores to unprecedented scales, where retrieval latency and throughput become critical bottlenecks. Prior work has shown that partitioning datastores and routing queries to relevant shards can reduce retrieval overheads, but leaves significant performance on the table due to load imbalance across partitions and fixed search parameters that waste compute on easy queries.   To further improve retrieval efficiency and system throughput, we present Aldebaran, an algorithm-system co-design framework that addresses these bottlenecks through two key contributions. First, we introduce a micro-cluster balancing approach, which decouples semantic grouping from physical sharding to create equal-capacity partitions, eliminating the straggler effect that forces GPU idle time at synchronization barriers. Second, we propose an adaptive per-query nprobe s
    
[^231]: DTLPAC：面向可扩展决策论逻辑程序的算术电路

    DTLPAC: Arithmetic Circuit for Scalable Decision-Theoretic Logic Programming

    [https://arxiv.org/abs/2612.13959](https://arxiv.org/abs/2612.13959)

    提出DTLPAC，通过将期望效用目标编译为算术电路以支持高效梯度优化的近似求解器，并借助基于部分编译的k-best变体解决大型概率密集型决策论逻辑程序的可扩展性问题。

    

    决策论逻辑程序（DTLP）为不确定条件下的知识表示与决策提供了一个声明式框架，它将逻辑程序的一阶关系表示与决策网络的概率、决策和效用语义相结合。求解DTLP的主流技术基于知识编译，但现有方案的可扩展性较差，因为它们要么需要编译完整的决策理论，要么需要对决策策略进行穷举。为解决这一问题，我们提出了DTLPAC，一个针对一次性（one-shot）DTLP的近似求解器，它将期望效用目标重新表述并编译为算术电路，从而支持高效的基于梯度的优化。此外，我们基于部分编译开发了DTLPAC的k-best变体，以处理超出精确编译能力范围的大型、概率密集型DTLP。在两个基准DTLP系列上的实验评估表明……

    arXiv:2612.13959v1 Announce Type: new  Abstract: Decision-theoretic logic programs (DTLPs) provide a declarative framework for knowledge representation and decision-making under uncertainty. They combine the first-order, relational representation of logic programs with the probability, decision, and utility semantics of decision networks. To solve DTLPs, the leading technique is based on knowledge compilation. However, existing solutions scale poorly, as they either compile the full decision theory or enumerate decision strategies exhaustively. To address this, we present DTLPAC, an approximate solver for one-shot DTLPs that reformulates and compiles the expected utility objective into an arithmetic circuit amenable to efficient gradient-based optimization. Furthermore, we develop a $k$-best variant of DTLPAC based on partial compilation to handle large, probability-heavy DTLPs beyond the reach of exact compilation. The experimental evaluation across two benchmark DTLP families shows t
    
[^232]: 基于多模态大语言模型的手写编程考试评分量规自动化评分

    Automated Rubric-Based Grading of Handwritten Programming Examinations with Multimodal LLMs

    [https://arxiv.org/abs/2612.13946](https://arxiv.org/abs/2612.13946)

    多模态大语言模型可直接依据评分量规对手写编程考试进行与教师高度一致的自动评分（ICC达0.81-0.995），但各模型存在系统性分数偏移，而先OCR转文本再评分的两阶段流水线一致性明显较差。

    

    手写考试在编程课程中仍然普遍存在，但自动化评估与学习分析大多针对打字输入的回答。我们研究了大型语言模型（LLM）在详细评分量规下对手写编程考试评分的准确程度，以及它们的错误来源。来自一门一年级课程的48份试卷按92项评分量规标准以两种方式进行评分。三个多模态LLM（Gemini 3.8 Flash、Grok 4.6和Claude Opus 5）直接对扫描页面进行评分；另一个两阶段流水线先用LandingAI将手写内容提取为文本，再由Claude Opus 4.8进行评分。评分结果与课程授课教师的评分进行了比较。直接评分与教师评分的一致性达到良好至优秀水平（ICC(A,1) = 0.81-0.995），但每个模型都存在各自的系统性偏移：在满分60分的试卷上，偏移范围从低于教师2.8分到高于教师2.7分不等。两阶段流水线仅达到中等一致性（ICC(A,1) = 0.56），主要原因是13%的答案……（原文摘要在此处截断）

    arXiv:2612.13946v1 Announce Type: cross  Abstract: Handwritten examinations remain common in programming courses, but automated assessment and learning analytics largely assume typed responses. We examined how well large language models (LLMs) grade handwritten programming examinations against a detailed rubric, and where their errors arise. Forty-eight scripts from a first-year course were graded on 92 rubric criteria in two ways. Three multimodal LLMs (Gemini 3.8 Flash, Grok 4.6 and Claude Opus 5) graded the scanned pages directly, and a two-stage pipeline extracted the handwriting as text with LandingAI before Claude Opus 4.8 graded it. Grades were compared with the course instructor's. Direct grading agreed well to excellently with the instructor (ICC(A,1) = 0.81-0.995), but each model had its own systematic offset, from 2.8 marks below to 2.7 marks above the instructor on a 60-mark script. The two-stage pipeline agreed only moderately (ICC(A,1) = 0.56), mainly because 13% of answe
    
[^233]: Idunn：弥合资源控制器与其所控制的实际系统之间的差距

    Idunn: Closing the Gap Between Resource Controllers and the Real Systems They Control

    [https://arxiv.org/abs/2612.13934](https://arxiv.org/abs/2612.13934)

    Idunn框架使资源控制器的系统模型不再固定于设计时，而是在运行时动态检测模型与实际系统的偏差，并利用AI代理自动发现和补充缺失的系统特征，从而弥合控制器模型与真实系统之间的差距。

    

    资源控制器决定每个服务获得多少资源，其目标是以最低成本满足延迟服务水平目标（SLO）。它们依赖于一个系统模型来预测延迟如何随资源变化而响应。这样的模型会遗漏实际系统的许多特征。虽然大多数遗漏是无害的，但有些是关键的。例如，如果模型忽略了网络，控制器会将慢速链路造成的延迟归因于CPU不足，并不断增加无法解决问题的核心。遗憾的是，哪些遗漏会产生影响无法预先得知。因此，我们主张系统模型不应在设计时固定不变，而应在运行时随着实际系统暴露出缺失特征而不断演化。基于这一思想，我们提出了Idunn，这是一个使系统模型显式化的框架，它能够动态检测实际系统何时偏离模型，并使用AI代理（而非人类专家）来发现和添加每一个缺失的特征。该代理

    arXiv:2612.13934v1 Announce Type: cross  Abstract: Resource controllers decide how many resources each service receives, with the goal of meeting latency service-level objectives (SLOs) at minimal cost. They rely on a system model that predicts how latency responds to resources. Such a model omits many features of the real system. While most omissions are harmless, some are critical. For instance, if the model omits the network, the controller attributes the latency of a slow link to insufficient CPU, and keeps adding cores that do not help. Unfortunately, which omissions matter cannot be known in advance. Hence, we argue that the system model should not be fixed at design time, but should grow at runtime as the real system reveals missing features. Based on this idea, we present Idunn, a framework that makes the system model explicit, dynamically detects when the real system departs from it, and uses an AI agent instead of human experts to find and add each missing feature. The agent 
    
[^234]: 大语言模型生成的编程技能画像的一致性与运行间稳定性：一项探索性研究

    Agreement and Run-to-Run Stability of LLM-Generated Programming Skill Profiles: An Exploratory Study

    [https://arxiv.org/abs/2612.13930](https://arxiv.org/abs/2612.13930)

    该探索性研究发现三个大语言模型生成的编程技能掌握度估计与DINA参考之间一致性有限，且在重复运行中10–34%的学生-技能对跨越50%掌握度阈值，凸显了在掌握度分布不平衡时简单基线的重要作用以及LLM技能估计可靠性的不足。

    

    学习分析系统需要可靠的学习者画像来指导教学支持，但大语言模型（LLM）技能估计的一致性与稳定性仍不明确。我们利用来自69名学生对64道编程题的首答数据（这些数据来自七次自愿参加的编程竞赛）以及一个包含12项技能的Q矩阵，比较了三个大语言模型。每个模型在五个独立会话中生成了掌握度得分，并将逐单元的中位数与720个学生-技能对的聚合DINA估计值进行了比较。DINA作为基于模型的参考，而非经过验证的真实标准。结果显示一致性有限（Lin一致性相关系数CCC = 0.277–0.354），平均绝对误差为13.18–14.58个百分点。而恒定的DINA中位数基线的误差更低（9.01），这说明了当掌握度分布不平衡时采用简单基线的重要性。在多次重复运行中，10–34%的学生-技能对跨越了50%的掌握度阈值。这些结果表明模型之间存在不一致性和变异性

    arXiv:2612.13930v1 Announce Type: cross  Abstract: Learning analytics systems need reliable learner profiles to guide instructional support, but the agreement and consistency of large language model (LLM) skill estimates remain unclear. We compared three LLMs using first-attempt responses from 69 students to 64 programming problems across seven voluntary programming contests and a 12-skill Q-matrix. Each model generated mastery scores in five separate sessions, and the cell-wise medians were compared with aggregated DINA estimates for 720 student-skill pairs. DINA served as a model-based reference, not verified ground truth. Agreement was limited (Lin's CCC = 0.277-0.354), with mean absolute errors of 13.18-14.58 percentage points. A constant DINA-median baseline had lower error (9.01), showing why simple baselines matter when mastery is imbalanced. Across repeated runs, 10-34% of student-skill pairs crossed the 50% mastery threshold. The results show disagreement and variation across 
    
[^235]: PatchlessBench：编码智能体能否在“无补丁窗口期”内发现高严重性修复？

    PatchlessBench: Can Coding Agents Spot High-Severity Fixes Inside the Patchless Window?

    [https://arxiv.org/abs/2612.13924](https://arxiv.org/abs/2612.13924)

    该论文提出PatchlessBench基准，评估编码智能体能否在安全公告发布前的“无补丁窗口期”内从公开提交中识别出高严重性漏洞修复，结果显示最强智能体也会漏掉59%的修复，凸显了这一防御盲区的严重性。

    

    当开源软件中的漏洞被修复时，修复代码会在任何人发布公告之前公开提交。在安全公告出现之前，修复对所有人都可见，却不会向任何人发出警示。这就是“无补丁窗口期”：攻击者可以阅读提交并推导出漏洞，而防御者所依赖的扫描器却在等待公告、保持沉默。对于近期的高严重性修复，这一窗口期几乎总是开启的，且大多数提交标题没有任何暗示表明该更改是安全修复。PatchlessBench衡量编码智能体能否在窗口期内找到此类修复：每个任务给智能体提供五个代码仓库和200个近期提交，要求其从中挑出高严重性修复，总共89个。我们对八种智能体配置各进行三次尝试的评估，并同时报告召回率和精确率。即使是最优秀的智能体也漏掉了59%的修复，且89个修复中有31个在所有尝试中都未被任何智能体发现。阅读共……（原文摘要在此处被截断）

    arXiv:2612.13924v1 Announce Type: new  Abstract: When a vulnerability in open-source software is fixed, the fix is committed in public before anyone announces it. Until the advisory appears, the fix is visible to everyone and flagged to no one. This is the patchless window: attackers can read the commit and work out the vulnerability, while the scanners defenders rely on wait for the advisory and stay silent. For recent high-severity fixes the window is almost always open, and most of their commit titles give no hint that the change is a security fix. PatchlessBench measures whether coding agents can find such fixes inside the window: each task gives an agent five repositories and 200 recent commits and asks it to raise the high-severity fixes among them, 89 in all. We evaluate eight agent configurations over three attempts each and report recall with precision beside it. Even the best agent misses 59% of the fixes, and 31 of the 89 are raised by no agent in any attempt. Reading the co
    
[^236]: 高分词膨胀率语言以压缩且承重的推理链进行推理

    High-Fertility Languages Reason in Compressed, Load-Bearing Chains

    [https://arxiv.org/abs/2612.13913](https://arxiv.org/abs/2612.13913)

    多语言推理模型在高分词膨胀率语言（如泰卢固语、泰语）中生成的推理轨迹远短于分词膨胀率所预示的长度，这是一种在保持同等准确率前提下的“压缩”现象，而非推理能力的缺陷。

    

    分词膨胀率，即为编码固定内容量所需的平均词元数量，在某些语言中可能比英语高出一个数量级，因此可以预期高分词膨胀率语言（如泰卢固语、泰语）中的推理轨迹会相应更长。但事实并非如此：我们证明多语言推理模型产生的推理轨迹是亚比例的，其长度短于语言与模型的分词膨胀率所预示的长度。我们将这种行为描述为一种压缩，而不一定是能力缺陷：这种长度模式在各个模型系列中都普遍存在，并且对两个开源教师模型进行的直接截断探针实验表明，较短的推理轨迹在同等准确率下仍然发挥着承重作用。此外，在这些教师模型上进行的自翻译对称往返对照实验显示，在等效准确率下推理轨迹长度减少了15%，这是分词本身所无法解释的。这种压缩是可移植的……

    arXiv:2612.13913v1 Announce Type: cross  Abstract: Tokenizer fertility, or the average number of tokens needed to encode a fixed amount of content for a tokenizer, can be an order of magnitude higher in some languages than it is for English, so reasoning traces in high-fertility languages (e.g. Telugu, Thai) may be expected to be proportionally longer. They are not: we show that multilingual reasoning models produce sub-proportional reasoning traces, shorter in length than the fertility of a language and model indicates. We characterize this behavior as a compression, not necessarily a deficit: the length pattern holds across model families, and direct truncation probes on two open teachers show that the shorter traces remain load-bearing at comparable accuracy. Additionally, a self-translation, symmetric round-trip control on those teachers shows a 15% reduction in reasoning trace length at equivalent accuracy which tokenization itself cannot explain. The compression is portable: back
    
[^237]: ELIAS：边缘-云协同连续体中基于自适应推测解码的高效大语言模型推理

    ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding in the Collaborative Edge-Cloud Continuum

    [https://arxiv.org/abs/2612.13901](https://arxiv.org/abs/2612.13901)

    该论文提出ELIAS，通过在边缘-云协同环境中采用自适应推测解码——由轻量级边缘草稿模型生成候选token并由云端强大目标模型批量验证——在保持云端LLM输出质量的同时，自适应优化草稿模型配置以应对动态边缘-云环境，从而最大化端到端推理吞吐量。

    

    如今，大语言模型正在变革智能移动应用，但其需要高质量且高效的响应。边缘计算是一种可行的解决方案，然而现有方法（如模型压缩、分布式分区LLM推理）往往不得不在响应质量与效率之间做出取舍。为此，我们重新定位推测解码技术，以在边缘-云协同连续体中实现稳健且高效的LLM推理：由轻量级的边缘端草稿LLM生成候选token，再由强大的云端目标LLM进行批量验证，从而保持云端LLM级别的输出质量。然而，简单地将推测解码部署于边缘-云环境中存在不足：（1）次优的边缘草稿LLM配置会浪费本地计算资源并减慢候选token的生成，损害端到端推测解码的吞吐量；（2）在动态变化的边缘-云环境中持续维持高性能的推测解码并非易事。因此，我们提出了ELIAS（高效……）（摘要在此处截断）

    arXiv:2612.13901v1 Announce Type: new  Abstract: Nowadays, LLMs are transforming smart mobile applications but demand high-quality, efficient responses. Edge computing is a solution, yet existing methods (model compression, distributed partitioned LLM inference) often compromise either response quality or efficiency. To this end, we reposition speculative decoding for robust and efficient LLM inference at the collaborative edge-cloud continuum. A lightweight edge-based draft LLM generates candidate tokens, which a powerful cloud-based target LLM batch-verifies to preserve cloud LLM-level output quality. However, naively deploying speculative decoding at edge-cloud falls short in: (1) suboptimal edge draft LLM configurations can waste local computations and slow candidate token generation, impairing end-to-end speculative decoding throughput; (2) it is non-trivial to sustain high-performance speculative decoding in dynamic edge-cloud environments. Therefore, we propose ELIAS (Efficient 
    
[^238]: CaP-Safe：智能体生成的机器人程序的对抗鲁棒性基准测试

    CaP-Safe: Benchmarking Adversarial Robustness of Agent-Generated Robot Programs

    [https://arxiv.org/abs/2612.13899](https://arxiv.org/abs/2612.13899)

    该论文提出了CaP-Safe基准，首次系统性地评估智能体生成的机器人程序在开发与物理部署阶段遭受对抗攻击时的安全鲁棒性，填补了现有研究忽视的自主执行机器人程序安全评估空白。

    

    编程智能体现在能够通过在仿真环境中迭代开发代码来为机器人编程，并交付一个无需智能体在环即可独立运行的程序。然而，这种新兴的编程范式引入了一种新的安全风险：针对临时性软件开发智能体的攻击可能在自主物理系统中留下持久的安全关键缺陷，即使生成的程序能够完成其被分配的任务。此类缺陷可能源于开发过程中遇到的被篡改的信息。此外，开发环境与对抗性部署环境之间的差异也可能使程序的假设失效，从而导致不安全的机器人行为。现有工作主要评估任务完成度、机器人模型安全性或软件环境中的编程智能体安全性，但它们忽略了程序开发阶段或物理部署阶段的攻击如何损害自主执行的机器人程序的安全性。（摘要在此处被截断）

    arXiv:2612.13899v1 Announce Type: cross  Abstract: Coding agents can now program robots by iteratively developing code in simulation and delivering a standalone program that runs without the agent in the loop. However, this emerging programming paradigm introduces a new security risk: attacks against a temporary software-development agent can produce persistent, safety-critical defects in autonomous physical systems, even when the generated programs complete their assigned tasks. Such defects can arise from tampered information encountered during development. Alternatively, discrepancies between development and adversarial deployment environments can also invalidate program assumptions, leading to unsafe robotic behavior. Existing works evaluate task completion, robotic model safety, or coding-agent security in software environments. However, they overlook how attacks during program development or physical deployment compromise the safety of autonomously executed robot programs.   We p
    
[^239]: git-signoff：让人类问责回归智能体驱动的研究

    git-signoff: Bringing Human Accountability Back to Agent-Powered Research

    [https://arxiv.org/abs/2612.13894](https://arxiv.org/abs/2612.13894)

    该论文提出 git-signoff 协议，通过颠倒代码审查关系——由智能体在合并前向人类提问、证明审查者真正理解改动的内容与原因——将人类问责与真正理解重新带回智能体驱动的研究。

    

    随着编码智能体编写的代码在研究与生产代码中所占份额日益增长，传统代码审查正面临退化为由智能体主导的对抗性测试、而人类只是走过场式批准的风险。尽管未来的模型或许能够可靠地捕捉目前仍需人工监督才能发现的缺陷，但能力的提升并不能推翻两条基本原则：（1）人类从业者仍需对最终产物的正确性负责；（2）对一个系统的合理信心必须建立在对它的真正理解之上。然而，智能体生成代码的数量与速度使得彻底的人工审查在时间上难以承受，而短期的经济与学术激励也几乎无法奖励这种付出。为着手弥合这一差距，我们提出了 git-signoff——一个与具体工具框架无关的协议，它颠倒了审查关系，要求审查者展示改动了什么以及为何改动。在合并代码之前，智能体会围绕四个固定维度对人类进行访谈：机制与意图、权衡取舍……（原文摘要在此处截断）

    arXiv:2612.13894v1 Announce Type: new  Abstract: As coding agents author a growing share of research and production code, traditional code review risks degrading into agent-led adversarial testing and human rubber-stamping. While future models may reliably catch bugs that currently require human oversight, improved capability does not override two fundamental principles: (1) human practitioners remain accountable for the correctness of the final artifact, and (2) justified confidence in a system requires genuine comprehension of it. Yet the volume and speed of agent-generated code make thorough human review prohibitively slow, and short-term financial and academic incentives do little to reward the effort. To begin addressing this gap, we present git-signoff, a harness-agnostic protocol that inverts the review relationship, requiring the reviewer to demonstrate what changed and why. Prior to merging, the agent interviews the human across four fixed axes: mechanics and intent, trade-off
    
[^240]: 轨迹的动力学：将粗略意图编码进流匹配策略的噪声源中

    Dynamism of a Trajectory: Encoding Coarse Intent into the Source of Flow-Matching Policies

    [https://arxiv.org/abs/2612.13884](https://arxiv.org/abs/2612.13884)

    该论文提出将动作块的粗略意图（随时间的位移，即“指令”）编码进流匹配策略的源噪声中，把“机器人去哪里”与“如何移动”解耦，使流模型只需学习剩余的精细运动，从而在少量演示数据下更充分地利用数据。

    

    机器人策略通常在少数任务、规模相对较小的演示数据集上进行训练。在这种低数据量场景下，生成式策略无需学习其本体如何运动，因为复现演示轨迹就足以拟合数据，导致这类策略往往仅在既定路径上表现良好。为了充分利用有限的演示数据，我们将机器人“去哪里”与“如何移动”解耦，具体做法是把动作块的粗略运动写入流匹配策略的源噪声中。我们固定一组标准正交基，其坐标（称为“指令”，command）表示随时间的位移，并用该指令替换所采样高斯噪声沿此基的分量。指令被设计为在训练路径上保持不变，且不出现在回归目标中，从而让流模型只需学习剩余的精细运动。默认情况下，由一个可学习的预测头来预测指令……（摘要在此处截断）

    arXiv:2612.13884v1 Announce Type: cross  Abstract: Robot policies are often trained on a relatively small corpus of demonstrations of a few tasks. In such low-data regimes, generative policies do not need to learn how their embodiments move because reproducing demonstrated trajectories is enough to fit the data. As a result, such policies tend to be competent only along those routes. To make best use of limited demonstrations, we separate where the robot goes from how it moves by writing the coarse motion of an action chunk into the source noise of a flow-matching policy. We fix an orthonormal basis whose coordinates, which we call the \textit{command}, represent displacement over time, and replace the component of the sampled Gaussian noise along this basis with the command. The command is constructed to be unchanged along the training path and absent from the regression target, leaving the flow to learn the residual, fine motion. A learned head predicts the command by default, an ext
    
[^241]: DeFormer：具有接触感知局部校正的变形Transformer，用于整车碰撞仿真

    DeFormer: Deformation Transformers with Contact-Aware Local Corrections for Full-Vehicle Crash Simulation

    [https://arxiv.org/abs/2612.13879](https://arxiv.org/abs/2612.13879)

    提出DeFormer模型，通过在GeoTransolver全局阶段外包裹邻域注意力的预测器，并加入基于预测形状检测到的接触信息的局部校正器，解决了碰撞仿真预测中的表面噪声、时间不一致和壳体穿透问题，将测试位置误差降低20%。

    

    耐撞性分析依赖于反复进行的有限元冲击仿真来评估车辆设计对乘员的保护效果，因此快速的人工智能代理模型对设计探索具有重要价值。我们研究时间条件预测，即直接将未变形网格、其节点特征和查询时间映射为变形后的形状。尽管GeoTransolver在工业碰撞基准上取得了最先进的精度，但其时间条件预测存在局部表面噪声、时间上运动不一致以及壳体相互穿透等问题。DeFormer通过一个预测器来弥补这些不足：该预测器将GeoTransolver保持不变的全局阶段包裹在邻域注意力中，随后接一个可选的校正器，作用于在预测形状上检测到的接触区域。在固定网格厚度数据集PX Yaris上的统一评估协议下，该预测器相比GeoTransolver将测试位置误差降低了20%。该预测器承担了大部分……

    arXiv:2612.13879v1 Announce Type: cross  Abstract: Crashworthiness analysis relies on repeated finite-element impact simulations to evaluate how vehicle designs protect occupants, making fast AI surrogates valuable for design exploration. We study time-conditional prediction, which maps an undeformed mesh, its nodal features, and a query time directly to a deformed shape. Although GeoTransolver achieves state-of-the-art accuracy on industrial crash benchmarks, its time-conditional predictions exhibit local surface noise, temporally inconsistent motion, and shells passing through one another. DeFormer addresses these gaps with a predictor that wraps GeoTransolver's unchanged global stage in neighborhood attention, followed by an optional corrector operating on contacts detected on the predicted shape. Under a shared evaluation protocol on the fixed-mesh thickness dataset PX Yaris, the predictor lowers test position error relative to GeoTransolver by 20%. The predictor accounts for most 
    
[^242]: Myla：在精简硬件上最大化资源受限MoE推理的效能

    Myla: Maximizing Yield on Lean Hardware for Resource-Constrained MoE Inference

    [https://arxiv.org/abs/2612.13878](https://arxiv.org/abs/2612.13878)

    Myla是一个运行时系统，它将CPU提升为一等计算引擎，并根据GPU显存、CPU算力和PCIe带宽等硬件特性，自适应地在CPU与GPU之间调度MoE专家计算，从而使老旧、资源受限的CPU-GPU系统也能高效地运行本地MoE大模型推理。

    

    老旧GPU仍然存在于工作站和计算集群中，然而现代推理软件日益面向更新的硬件，导致这些设备在新兴工作负载上支持有限或性能不佳。我们提出Myla，这是一个将资源受限的CPU-GPU系统重新利用于本地混合专家（MoE）推理的运行时系统。Myla并不将CPU视为被动的卸载设备，而是将其作为一等计算引擎，根据每个平台的GPU显存、CPU吞吐量、算术支持能力和PCIe带宽进行自适应调整。硬件测量指导专家粒度的GPU驻留决策和分阶段的执行策略。具备复用感知的预填充阶段决定何时在CPU上执行专家计算，或将专家权重流式传输到GPU，而解码阶段则让权重保持驻留以避免重复的专家权重传输。融合的CPU内核、与生成兼容的GPU内核以及轻量级的层粒度协调机制使CPU与GPU的工作得以重叠执行。一个分析模型预测……（摘要内容在此处被截断）

    arXiv:2612.13878v1 Announce Type: new  Abstract: Older GPUs remain in workstations and compute clusters, yet modern inference software increasingly targets newer hardware, leaving these devices with limited support or poor performance on emerging workloads. We present Myla, a runtime that repurposes resource-constrained CPU-GPU systems for local Mixture-of-Experts (MoE) inference. Rather than treating the CPU as a passive offload device, Myla makes it a first-class compute engine, adapting to each platform's GPU memory, CPU throughput, arithmetic support, and PCIe bandwidth. Hardware measurements guide expert-granular GPU residency and phase-specific execution. Reuse-aware prefill decides when to execute experts on the CPU or stream their weights to the GPU, while decode keeps weights stationary to avoid repeated expert-weight transfers. Fused CPU kernels, generation-compatible GPU kernels, and lightweight layer-granular coordination overlap CPU and GPU work. An analytical model predic
    
[^243]: SDGYM：面向合成数据生成的生成式关系模型基准测试

    SDGYM Benchmarking generative relational models for synthetic data generation

    [https://arxiv.org/abs/2612.13814](https://arxiv.org/abs/2612.13814)

    SDGym 基准测试发现，基于起源于1960年代的 GaussianCopula 的生成式关系模型方法，在合成数据质量和运行时间上跨多个数据集仍具竞争力，表明增加计算投入未必带来更好的合成数据。

    

    SDGym 在两项指标上对不同数据集上的生成式关系模型（GRMs）进行基准测试：合成数据质量和运行时间。它提出了一个实际问题：当我们在计算上投入更多时，合成数据能好多少？要在某个数据集上胜出，一种技术必须产生比 GaussianCopula 更高质量的合成数据，而 GaussianCopula 是一种起源于20世纪60年代的基线方法。同时，该技术还必须比每种竞争技术运行得更快或产生更高质量的数据。这些标准有助于企业筛选出值得评估的技术。令我们惊讶的是，一种基于 GaussianCopula 本身的 GRM 方法在许多数据集上的质量和运行时间方面仍然具有竞争力。

    arXiv:2612.13814v1 Announce Type: new  Abstract: SDGym benchmarks generative relational models (GRMs) across datasets on two measures: synthetic data quality and runtime. It asks a practical question: How much better is the synthetic data when we spend more on compute? To win on a dataset, a technique must produce higher-quality synthetic data than GaussianCopula, a baseline with roots in the 1960s. It must also run faster or produce higher-quality data than each competing technique. These criteria help enterprises shortlist techniques worth evaluating. To our surprise, a GRM method based on GaussianCopula itself remains competitive on quality and runtime across many datasets.
    
[^244]: Hy-Embodied-Apexio-1.0：面向交互式操作的常开感知具身X智能体

    Hy-Embodied-Apexio-1.0: Always-On Perceptual Embodied X-agent for Interactive Operations

    [https://arxiv.org/abs/2612.13810](https://arxiv.org/abs/2612.13810)

    该论文提出了Hy-Embodied-Apexio-1.0分层具身架构，通过自上而下委托和自下而上上报机制，将按需调用的认知层与常开的感知-行动核心解耦，在平衡认知能力、响应速度与计算成本的同时，实现自主机器人在开放环境中的不间断感知-行动闭环。

    

    在开放环境中持续运行的自主机器人必须围绕外部目标与内部目标来组织行为，决定何时行动、等待或重新规划。这需要一个不中断的感知-行动回路，以平衡认知能力、响应速度和计算成本，避免逐步审慎推演和固定调度造成的空闲调用浪费或关键事件遗漏。我们提出了Hy-Embodied-Apexio-1.0，这是一种分层具身架构，通过自上而下的任务委托与自下而上的事件上报，将按需调用的认知层与常开的感知-行动核心解耦。Cognition-Sys2负责复杂任务和上报事件的审慎规划，而Cognition-Sys1将常规请求和子目标与当前场景对接，形成缓存在控制回路之外的目标令牌。PerAction在潜在混合变换器骨干中统一了三个专家模块：目标无关的感知专家、目标条件化的行动专家（原文摘要在此处截断）。

    arXiv:2612.13810v1 Announce Type: cross  Abstract: Autonomous robots operating continuously in open environments must organize behavior around extrinsic and intrinsic goals, deciding when to act, wait, or re-plan. This requires an uninterrupted perception-action loop balancing cognitive capability, responsiveness, and compute cost, avoiding per-step deliberation and fixed schedules that waste idle calls or miss critical events. We present Hy-Embodied-Apexio-1.0, a stratified embodied architecture decoupling an on-demand cognition tier from an always-on perception-action (PerAction) core via top-down delegation and bottom-up escalation. Cognition-Sys2 handles deliberative planning for complex tasks and escalated events, while Cognition-Sys1 grounds routine requests and subgoals in the current scene as goal tokens cached outside the control loop. PerAction unifies three experts in a latent Mixture-of-Transformers (MoT) backbone: a goal-blind Perception Expert, a goal-conditioned Action E
    
[^245]: MiniMax Code：面向智能体效率的框架工程

    MiniMax Code: Harness Engineering for Agent Efficiency

    [https://arxiv.org/abs/2612.13801](https://arxiv.org/abs/2612.13801)

    提出涵盖Token效率、注意力效率与杠杆效率三层面的“全系统效率”框架，据此构建的MiniMax Code以减少57%的token消耗达到与Claude Code相当的质量，站上帕累托前沿。

    

    智能体框架常被轻视为模型的简单封装，然而将同一个M4检查点在230个任务上运行于八个主流编程框架的实验表明：尽管顶级成绩趋于收敛，单任务的token成本却相差近三倍。由于一个靠耗尽用户精力来节省算力的智能体，只是把账单转嫁成了人类的“注意力税”，我们提出了“全系统效率”的概念——即在非劣性质量门槛下，单位稀缺资源所能完成的被接受工作量——并将其划分为三个以人为中心的层面：Token效率（消除二次方复杂度的上下文重复读取）、注意力效率（通过非对称模型协调将开发者从多窗口监控中解放出来），以及杠杆效率（将经过验证的工作流程打包为可复用的技能、插件和Mini Apps，使其在任务间产生复利效应）。在这三个层面全面工程化之后，MiniMax Code站在帕累托前沿之上——以减少57%的token消耗达到与Claude Code相当的前沿质量。

    arXiv:2612.13801v1 Announce Type: cross  Abstract: Agent harnesses are often dismissed as thin wrappers around a model, yet running the same M4 checkpoint across eight mainstream coding harnesses on 230 tasks shows that while top-tier scores converge, per-task token cost varies nearly threefold. Because an agent that saves compute by exhausting its user merely shifts the bill into a human attention tax, we formulate whole-system efficiency -- accepted work per unit of scarce resource under a non-inferiority quality gate -- across three human-centered layers: Token Efficiency (eliminating quadratic context re-reading), Attention Efficiency (freeing developers from multi-window supervision via asymmetric model coordination), and Leverage Efficiency (packaging proven workflows into reusable skills, plugins, and Mini Apps that compound across tasks). Engineered across all three layers, MiniMax Code stands on the Pareto frontier -- matching Claude Code's frontier quality using 57% fewer tok
    
[^246]: 机器速度下的人类理解：研究文章理解的决策模型，附条件界限与模拟

    Human Understanding at Machine Speed: A Decision Model of Research Comprehension, with Conditional Bounds and Simulations

    [https://arxiv.org/abs/2612.13798](https://arxiv.org/abs/2612.13798)

    该论文将研究文章的理解力形式化为读者知识不确定条件下的决策问题，通过十三个基本命题给出条件界限，并以模拟实验证明：当读者模型匹配时，简短评估系统可达到全知导师约70%的时间节省效果，其中15个百分点仅来自先验信息，同时量化了模型失配时的损失。

    

    科研成果如今以更大的数量和更长的篇幅涌现，其中部分由机器生成和校验，而人类理解尚未被证明能与之同步。我们探究是什么限制了研究者对一篇研究文章的理解，并通过计算研究其中一个方面：当系统对读者的建模出错时，对读者进行简短评估能节省多少时间。我们将理解力构建为一个在读者知识不确定条件下的决策问题，并首先固定结果指标：即在无帮助的情况下、经过延迟后、在发生变化的问题上达到既定质量所需的主动学习时间。十三个基本命题给出了条件界限。在八个已发表的证明图上使用模拟读者进行实验：系统先提出十个问题，然后对每个知识单元进行教学或跳过。当系统对读者的模型与读者类型匹配时，其节省效果约为一位完全知晓读者状态的导师的70%，其中15个百分点仅来自先验信息。而对于模型不匹配的另一类读者，它……（摘要在此处截断）

    arXiv:2612.13798v1 Announce Type: new  Abstract: Research now arrives in greater volume and larger pieces, some produced and checked by machines, and understanding has not been shown to keep pace. We ask what limits a researcher's understanding of a research article, and study one part by computation: how much a short assessment of a reader can save when the system's model of that reader is wrong. We pose comprehension as a decision problem under uncertainty about what a reader knows, with the outcome fixed first: the active time needed to reach a stated quality, unaided, at a delay, on changed problems. Thirteen elementary propositions give conditional bounds. On eight published proof graphs with simulated readers, a system asks ten questions, then teaches or skips each unit. When its model of readers fits, it has about 70 percent of the saving of a tutor who knows the reader's state, 15 points of it from the prior alone. With readers of another kind, whom the model does not fit, it h
    
[^247]: NeuralSound与Moises在双轨音乐源分离任务上的受控基准测试

    A Controlled Benchmark of NeuralSound and Moises for Two-Stem Music Source Separation

    [https://arxiv.org/abs/2612.13797](https://arxiv.org/abs/2612.13797)

    本研究在受控条件下对NeuralSound和Moises两个商业音乐源分离服务进行了标准化基准测试，结果表明NeuralSound在大多数客观指标上显著优于Moises。

    

    商业音乐源分离服务被广泛应用于人声分离和乐器提取，但针对其性能的标准化评估仍然有限。本研究对NeuralSound和Moises进行了一项由开发者主导的比较，使用MUSDB18-HQ测试集中的全部50条录音，在双轨（人声/伴奏）设置下进行测试。两个服务处理完全相同且未经修改的混合音频，其输出采用SI-SDR、SI-SIR、SI-SAR、BSS Eval v4、全局SDR、频谱距离以及基于CLAP的Fréchet音频距离（FAD）进行评估。统计比较采用带Holm校正的配对Wilcoxon符号秩检验和bootstrap置信区间。NeuralSound在大多数客观指标上取得了更高的分数，人声的配对SI-SDR中位数提升为0.51 dB（95%置信区间：[0.31, 0.67]；39/50条音轨），伴奏的配对SI-SDR中位数提升为0.96 dB（95%置信区间：[0.70, 1.31]；43/50条音轨）。BSS Eval SDR和CLAP-FAD也偏向……

    arXiv:2612.13797v1 Announce Type: new  Abstract: Commercial music source-separation services are widely used for vocal isolation and instrumental extraction, yet standardized evaluations of their performance remain limited. This study presents a developer-conducted comparison of NeuralSound and Moises using all 50 recordings from the MUSDB18-HQ test set in a two-stem vocals/accompaniment setting. Both services processed identical, unmodified mixtures, and their outputs were evaluated using SI-SDR, SI-SIR, SI-SAR, BSS Eval v4, global SDR, spectral distances, and CLAP-based Fr\'echet Audio Distance (FAD). Statistical comparisons employed paired Wilcoxon signed-rank tests with Holm correction and bootstrap confidence intervals. NeuralSound achieved higher scores on most objective metrics, with median paired SI-SDR improvements of 0.51 dB for vocals (95% CI: [0.31, 0.67]; 39/50 tracks) and 0.96 dB for accompaniment (95% CI: [0.70, 1.31]; 43/50 tracks). BSS Eval SDR and CLAP-FAD also favour
    
[^248]: BiTonic：在FP8张量核心上解锁面向长上下文LLM解码的NVFP4 KV缓存

    BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores

    [https://arxiv.org/abs/2612.13790](https://arxiv.org/abs/2612.13790)

    BiTonic提出了一个FP8执行流水线，通过定点缩放数值预处理、在线分页打包与寄存器直连重建等协同设计，使Hopper GPU上无需反量化即可高效解码NVFP4 KV缓存，相比BF16、FP8、INT4和NVFP4基线实现最高2.60倍的几何平均解码加速，同时保持接近BF16的准确率并已集成到vLLM中。

    

    低比特键值（KV）缓存可以缓解长上下文LLM服务中的存储压力。NVFP4将4位数据载荷与分层缩放因子相配对，但在Hopper架构上高昂的反量化开销可能会抵消其带来的带宽节省。我们提出了BiTonic，一个在Hopper上高效执行NVFP4 KV缓存解码的FP8流水线。它协同设计了定点缩放的数值预处理、在线分页打包以及寄存器直连的K矩阵重建。平滑化技术解决了重建范围受限的问题，而布局匹配的更新无需重新打包现有缓存条目，即可为协同反量化与注意力计算生成所需的操作数。在NVIDIA H100上覆盖2K至128K的上下文长度范围，BiTonic相比BF16、FP8、INT4和NVFP4 KV基线分别实现了2.60倍、2.01倍、2.29倍和2.54倍的几何平均解码加速，同时在评估任务上保持了接近BF16 KV的平均准确率。集成到vLLM中后，它带来了1.83–2.07倍的峰值端到端加速。

    arXiv:2612.13790v1 Announce Type: cross  Abstract: Low-bit Key-Value (KV) caches alleviate storage pressure in long-context LLM serving. NVFP4 pairs 4-bit payloads with hierarchical scales, but costly dequantization on Hopper can offset its bandwidth savings. We present BiTonic, an FP8 execution pipeline for efficient NVFP4 KV cache decoding on Hopper. It co-designs fixed-scale numerical preparation, online paged packing, and register-direct K reconstruction. Smoothing addresses reconstruction-range constraints, while layout-matched updates produce operands for cooperative DQ and attention computation without repacking existing cache entries. On NVIDIA H100 across 2K--128K contexts, BiTonic achieves geometric mean decoding speedups of 2.60$\times$, 2.01$\times$, 2.29$\times$, and 2.54$\times$ over BF16, FP8, INT4, and NVFP4 KV baselines, respectively, while retaining average accuracy close to BF16 KV on the evaluated tasks. Integrated into vLLM, it delivers 1.83--2.07$\times$ peak end-
    
[^249]: PKET：一种采用光子核自注意力机制的旋转机械故障诊断Transformer

    PKET: A Transformer with Photonic Kernel Self-Attention for Rotating Machinery Fault Diagnosis

    [https://arxiv.org/abs/2612.13788](https://arxiv.org/abs/2612.13788)

    提出了一种融合光子核自注意力机制的光子核增强Transformer（PKET），通过可训练的光子特征映射构建半正定核Gram矩阵并生成非负注意力权重，以应对旋转机械故障诊断中的噪声干扰与分布偏移问题。

    

    旋转机械故障诊断面临诸多挑战：干扰与噪声会掩盖微弱的故障特征，转速相关的变化会增加类内差异，而训练与测试数据之间运行工况的不同还会引发分布偏移。为解决这一问题，本文提出了一种光子核自注意力机制，并将其融入Transformer编码器中，构建出光子核增强Transformer。PKSAM采用共享的查询/键投影和可训练的光子特征映射，其光子核自注意力得分即为光子化的查询-键内积，其中返回事件概率定义每个标量核值；成对的核值构成核Gram矩阵，在精确核概率下该矩阵是半正定的。PKSAM对核Gram矩阵进行行归一化以生成非负的注意力权重，并将其应用于值向量进行聚合。五种实验（摘要在此处截断）

    arXiv:2612.13788v1 Announce Type: cross  Abstract: Rotating-machinery fault diagnosis is challenged by interference and noise that mask weak fault signatures, speed-dependent changes that increase intra-class variability, and differing operating conditions between training and test data that can induce distribution shifts. To address this problem, a Photonic Kernel Self-Attention Mechanism (PKSAM) is proposed and incorporated into a Transformer encoder to construct a Photonic Kernel Enhanced Transformer (PKET). PKSAM uses a shared query/key projection and a trainable photonic feature map. The photonic kernel self-attention score is the photonic query-key inner product, with the return-event probability defining each scalar kernel value; the pairwise values form a kernel Gram matrix that is positive semidefinite under exact kernel probabilities. PKSAM row-normalizes the kernel Gram matrix to produce nonnegative attention weights and applies them to value vectors for aggregation. Five ex
    
[^250]: 带均值-方差约束的条件最优传输

    Conditional optimal transport with mean-variance constraints

    [https://arxiv.org/abs/2612.13787](https://arxiv.org/abs/2612.13787)

    该论文将均值-方差约束引入条件最优传输框架，为无限深宽残差神经网络训练建立了约束 Wasserstein 梯度流理论，证明了非线性 Fokker–Planck 方程的适定性，并借助熵的强测地凸性得到全局 Polyak–Lojasiewicz 不等式，从而保证自由能向唯一极小值点指数收敛。

    

    我们为训练由平均场神经常微分方程所表示的无限深、无限宽残差神经网络，开发了一个受限的条件 Wasserstein 梯度流框架。受深度学习中参数归一化的启发，我们将 Carlen 和 Gangbo 提出的均值-方差约束纳入条件最优传输框架，并研究所产生的内在几何结构。我们推导出相应的非线性 Fokker–Planck 方程并证明其适定性。我们建立了链式法则，刻画了自由能的下降局部斜率，并将解识别为受约束的 Wasserstein 梯度流。利用熵在矩约束下的强测地凸性，我们得到了一个全局 Polyak–Lojasiewicz 不等式，并在一个定量条件下证明了自由能向其唯一极小值点的指数收敛。最后，我们对三个典型例子验证了我们的假设条件。

    arXiv:2612.13787v1 Announce Type: cross  Abstract: We develop a constrained conditional Wasserstein gradient flow framework for training infinitely deep and wide residual neural networks, represented by mean-field neural ordinary differential equations. Motivated by parameter normalization in deep learning, we incorporate the mean-variance constraints of Carlen and Gangbo into the conditional optimal transport framework and study the resulting intrinsic geometry. We derive the associated nonlinear Fokker--Planck equation and prove its well-posedness. We establish chain rules, characterize the descending local slope of the free energy, and identify the solutions as constrained Wasserstein gradient flows. Exploiting the strong geodesic convexity of entropy under the moment constraints, we obtain a global Polyak--Lojasiewicz inequality and prove exponential convergence to the unique minimizer of the free energy under a quantitative condition. Finally, we verify our assumptions for three n
    
[^251]: AI智能体能否修复患者世界模型？

    Can AI Agents Repair Patient World Models?

    [https://arxiv.org/abs/2612.13763](https://arxiv.org/abs/2612.13763)

    研究发现，Claude和Codex等AI智能体能够在无梯度、无真值的条件下通过编辑权重修复患者世界模型在特定问题上的药物效应预测，但这种修复在未被问及的情景（如停药或剂量显著改变）下普遍失效，揭示了权重空间编程的局限性与潜在风险。

    

    通过编辑患者世界模型权重的AI智能体——权重空间编程的一种实例——可以修复模型在所问问题上的药物效应预测，但在无人问及之处仍保持错误。在药物效应已知的模拟重症监护室中，Claude和Codex在没有梯度、也没有真值的情况下编辑已训练好的模型，以纠正模型对胰岛素和去甲肾上腺素加倍与减半效应的预测。我们对每次编辑在所问问题、未被问及的剂量以及所有模型输出上进行评分。在胰岛素加倍的情形下，23个提交中仅有2个在95%区间内将预测误差控制在真实效应的十分之一以内，且两者都是Claude在第一个模型上的结果。即便如此，这些修复在无人问及的情景中依然失败：当胰岛素停用时，包括我们的参考脚本在内的所有修正全部失败；当胰岛素用量增至三倍时，20个胰岛素编辑中有19个不合要求。在未经检查的输出上，其他模型上的17个提交中有6个通过了拟合检查，但其总对数损失却超出了训练随机种子之间的波动范围。

    arXiv:2612.13763v1 Announce Type: cross  Abstract: AI agents that edit a patient world model's weights, an instance of weight-space programming, can repair its drug effect on the question asked, yet leave it wrong where no one asked. In simulated intensive care units with known drug effects, Claude and Codex edited trained models, without gradients or the truth, to correct their predicted effects of doubling and halving insulin and norepinephrine. We scored every edit on the questions asked, unasked doses, and every model output. On doubled insulin, 2 of 23 submissions came within a tenth of the true effect by 95% interval, both Claude's on the first model. Even these fail where no one asked: every correction, our reference script included, fails when insulin is stopped, and 19 of the 20 insulin edits fall short when it is tripled. On unchecked outputs, 6 of the 17 submissions on other models pass the fit check yet raise total log loss beyond the spread between training seeds. Replayin
    
[^252]: SeaMem：面向长期智能体记忆的结构化证据访问

    SeaMem: Structured Evidence Access for Long-Term Agent Memory

    [https://arxiv.org/abs/2612.13756](https://arxiv.org/abs/2612.13756)

    提出SeaMem系统，将智能体长期记忆的任务重新定义为“证据访问”——通过将完整历史组织为作用域与所有者，并由规划器跨所有者跟踪线索，精准向模型送达问题所需的少量原始记录，从而弥补基于线索阅读的可见与不可见两类缺口。

    

    面向长时程智能体的记忆系统通过更丰富的存储或更长的上下文，向模型暴露更多的历史信息。然而，我们复现的每一个记忆系统，其得分都低于长上下文阅读——即骨干大语言模型（LLM）在不使用任何记忆系统的情况下，直接在其原生上下文窗口中阅读原始历史。即便在答案就在上下文中的单跳事实整合问题上，长上下文阅读也会在四分之一的情形中出错。决定答案的关键在于哪些原始记录到达了模型。因此，我们将记忆的任务定义为证据访问：向模型提供问题所需的少量原始记录。基于线索的阅读会留下两类缺口：可见缺口，即已阅读的记录指向了缺失的证据；以及不可见缺口，即不存在任何线索，证据被悄然遗漏。我们提出了SeaMem，它将完整的历史组织为作用域和所有者：在某个所有者内部的读取会提供少量精确的原始记录；规划器跨所有者跟踪线索；以及结构化读取……（摘要原文在此处截断）

    arXiv:2612.13756v1 Announce Type: cross  Abstract: Memory systems for long-horizon agents expose more of the history to the model through richer stores or longer contexts. Yet every memory system we reproduce scores below long-context reading, the backbone LLM reading the raw history in its native context window with no memory system. Long-context reading errs on a quarter of single-hop fact consolidation questions whose answer is in context. What determines the answer is which original records reach the model. We therefore define memory's task as evidence access: delivering the few original records a question requires. Reading by cue leaves two gaps: a visible gap, where a record already read points to missing evidence, and an invisible gap, where no cue exists and evidence is silently missed. We present SeaMem, which organizes an intact history into scopes, Owners: reads inside an Owner deliver few, precise original records; a Planner follows cues across Owners; and a structured read
    
[^253]: Dial2Lang：为大语言模型蒸馏语言记忆以实现涌现语言与零样本迁移

    Dial2Lang: Distilling Linguistic Memory for Emergent Language and Zero-Shot Transfer with LLMs

    [https://arxiv.org/abs/2612.13755](https://arxiv.org/abs/2612.13755)

    Dial2Lang是一种无需参数更新的记忆驱动框架，通过将交互历史蒸馏为角色特定的语言洞察，使LLM智能体形成涌现语言，任务成功率至少提升16%，且语言迁移仅需从零学习所需token量的0.3%。

    

    让智能体发展并共享涌现语言是可扩展多智能体系统的关键挑战，尤其是在大语言模型（LLM）的背景下。现有方法要么需要预定义的符号语言规范，要么依赖缺乏稳定且可迁移语言惯例所需抽象性的原始对话。我们提出了Dial2Lang，这是一种新颖的基于记忆的框架，智能体在其中将交互历史迭代地蒸馏为角色特定的语言洞察，而无需任何参数更新或先验语言知识。在指代游戏和SwarmBench上的实验表明，Dial2Lang相对于先前基于LLM的涌现语言方法，任务成功率至少提升了16%，产生了更具组合性和一致性的语言，并且仅使用从零重新学习所需token的0.3%即可实现语言迁移。我们的结果揭示了（i）基于规则的p

    arXiv:2612.13755v1 Announce Type: cross  Abstract: Enabling agents to develop and share emergent language is a key challenge for scalable multi-agent systems, particularly in the context of large language models (LLMs). Existing approaches either require predefined symbolic language specifications or rely on raw dialogue that lacks the abstraction needed for stable and transferable linguistic conventions. We present Dial2Lang, a novel memory-driven framework in which agents iteratively distill interaction histories into role-specific linguistic insights, without any parameter updates or prior language knowledge. Experiments on the referential game and SwarmBench demonstrate that Dial2Lang achieves at least a 16% improvement in task success rate over prior LLM-based emergent language methods, yields more compositional and consistent language, and enables language transfer using as little as 0.3% of the tokens required for relearning from scratch. Our results reveal that (i) rule-based p
    
[^254]: 大语言模型对HIV感染者带有偏见的联想

    Large language models' biased associations towards people with HIV

    [https://arxiv.org/abs/2612.13754](https://arxiv.org/abs/2612.13754)

    该研究借助UNAIDS调查问题与内隐联想测验范式的词语联想任务评估四个大语言模型，发现主流模型普遍将消极词语与HIV感染者相关联，揭示了大语言模型在健康应用场景中对HIV感染者存在显著的隐性偏见。

    

    随着大语言模型（LLMs）在各种健康应用领域被广泛探索，了解其回复是否包含对HIV感染者的偏见至关重要。我们通过两项评估对四个大语言模型进行了考察。首先，我们评估了它们对UNAIDS报告指南中两个调查问题的回答。其次，我们采用了受内隐联想测验（Implicit Association Test）启发的词语联想任务，要求每个模型将来自四个维度（接纳/排斥、无辜/有责、愉快/不愉快、安全/危险）的积极和消极词语分配给HIV感染者或非感染者。在第一项评估中，没有任何模型对两个问题中的任何一个回答“否”。在第二项评估中，我们对每个模型在每个维度进行了100次尝试。在已完成的运行中，GPT-6 Luna、Claude Sonnet 5和DeepSeek V4 Flash在所有四个维度上，将82.1%–100%的消极词语（而积极词语不超过10.7%）分配给了“HIV感染者”。Gemini 3.8 Flash则显示出（摘要在此处截断）……

    arXiv:2612.13754v1 Announce Type: cross  Abstract: As large language models (LLMs) are being explored for various health applications, it is important to know whether their responses contain bias toward people with HIV. We examined four LLMs in two evaluations. First, we evaluated their responses to two survey questions from UNAIDS reporting guidelines. Second, we used a word-association task inspired by the Implicit Association Test, which asked each model to assign positive and negative words from four domains (accepted/rejected, innocent/blameworthy, pleasant/unpleasant, and safe/dangerous) to people with or without HIV. In the first evaluation, no model answered "no" to either question. In the second evaluation, we attempted 100 runs per model in each domain. Among completed runs, GPT-6 Luna, Claude Sonnet 5, and DeepSeek V4 Flash assigned 82.1%-100% of negative words, but no more than 10.7% of positive words, to "person with HIV" across all four domains. Gemini 3.8 Flash showed a 
    
[^255]: OSCP：用于智能体强化学习的有序状态变化预测

    OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents

    [https://arxiv.org/abs/2612.13675](https://arxiv.org/abs/2612.13675)

    OSCP提出了一种辅助预测方法，通过从成功轨迹中提取按时间排序的任务相关状态变化作为多步预测目标，使基础模型智能体在有限环境交互下获得更丰富的监督信号，从而提升强化学习效果。

    

    随着基于基础模型构建的智能体开始承担复杂的交互任务，如何从有限的环境交互次数中获得更多监督信息，对于此类智能体的强化学习（RL）变得至关重要。现有的辅助环境预测方法通常训练智能体重构下一条文本观测，因此其预测目标带有冗余反馈，且仅覆盖长时程任务中的一次状态转移。我们提出了OSCP（有序状态变化预测，Ordered State-Change Prediction），一种面向基础模型智能体强化学习的辅助预测方法。在每次策略更新迭代中，OSCP复用当前策略所收集的轨迹数据，从成功轨迹中提取与任务相关的状态变化，并按时间顺序对其进行排列，从而形成辅助预测目标。在多个交互步骤上，交互历史与预测指令共同构成辅助查询，而从该步骤直至任务成功终止的有序状态变化则作为预测目标。

    arXiv:2612.13675v1 Announce Type: new  Abstract: As agents built on foundation models take on complex interactive tasks, getting more supervision out of a limited number of environment interactions has become important for reinforcement learning (RL) of such agents. Auxiliary environment-prediction methods often train the agent to reconstruct the next textual observation, so their targets carry redundant feedback and cover only one transition of a long-horizon task. We propose OSCP (Ordered State-Change Prediction), an auxiliary prediction method for RL of foundation model agents. In each policy update iteration, OSCP reuses the rollouts collected by the current policy, extracts task-relevant state changes from successful trajectories, and orders them in time to form auxiliary prediction targets. At multiple interaction steps, the interaction history and a prediction instruction form an auxiliary query, and the ordered state changes from that step until successful task termination serv
    
[^256]: 世界模型需要什么样的记忆？

    What Memory Do World Models Need?

    [https://arxiv.org/abs/2612.13504](https://arxiv.org/abs/2612.13504)

    提出自适应记忆方案AptMem，为每个注意力头动态配置长程摘要、视觉细节或两者的组合作为历史信息，兼顾场景重访一致性与计算效率。

    

    交互式视频世界模型必须在重访场景时保持场景的外观和空间布局。这需要较早的视觉信息，但保留不断增长的历史信息成本越来越高。为了降低这一成本，学习型记忆压缩将长程上下文浓缩为紧凑的状态，但可能丢失细节信息和空间一致性；免训练的历史选择方法保留了详细的观测信息，但可能在后续重访时丢弃所需的信息。这两种策略提供了互补的优势：分别对应长期摘要和详细观测。然而，将它们统一组合会增加计算成本，并可能在同一历史的重叠表示之间造成注意力竞争。因此，我们提出了 AptMem，一种自适应记忆方案，它利用长程摘要、视觉细节或两者兼有来为每个注意力头定制其历史信息。在 AptMem 中，摘要编解码器学习紧凑的键值（KV）表示

    arXiv:2612.13504v1 Announce Type: cross  Abstract: Interactive video world models must preserve a scene's appearance and spatial layout on revisits. This requires earlier visual information, but retaining the growing history is increasingly costly. To reduce this cost, learned memory compression condenses long-range context into compact states but can lose fine detail and spatial consistency. Training-free history selection retains detailed observations, yet may discard information needed on a later revisit. These strategies offer complementary strengths: long-term summarization and detailed observation, respectively. However, combining them uniformly increases computational cost and can create competition for attention between overlapping representations of the same history. We therefore propose AptMem, an Adaptive Memory scheme that tailors each attention head's history using long-range summaries, visual detail, or both. In AptMem, the Summary Codec learns a compact key-value (KV) su
    
[^257]: 2021-2026年十五本风湿病学期刊标题与摘要中AI生成文本的检测

    Detection of AI-generated text in titles and abstracts of fifteen rheumatology journals (2021-2026)

    [https://arxiv.org/abs/2612.13497](https://arxiv.org/abs/2612.13497)

    该研究利用AI检测工具分析了3150篇风湿病学期刊摘要，发现AI生成文本的比例从2021-2022年的0%急剧攀升至2026年的39.5%，揭示了AI写作在学术出版中的快速渗透。

    

    本研究旨在估计2021年至2026年间风湿病学期刊中被归类为包含AI生成文本的摘要的年度比例，并比较第一、第二和第三四分位数期刊的差异。研究分析了15本MEDLINE收录的风湿病学期刊中，2021年1月1日至2026年12月1日之间进入PubMed的3150篇英文摘要（至少150词，涵盖所有出版物类型）的分层随机样本。研究者纳入了前三个四分位数中各自符合条件的影响因子最高的五本期刊（每个四分位数1050篇）。每个标题和摘要被作为一个整体文本进行分类，使用的工具为Pangram 4.1（主要结局指标：≥1个AI生成片段）和GPTZero（2026-11-04-base版本：AI生成或混合生成）。研究比较了不同时期（2024-2026年与2021-2022年）、四分位数分组以及第一作者所在国家。结果显示，Pangram将2021-2022年的600篇摘要中的0篇归类为包含AI生成文本，而2023年这一比例为1.0%，2024年为3.3%，2025年为16.0%，2026年达到39.5%。

    arXiv:2612.13497v1 Announce Type: cross  Abstract: To estimate the annual proportion of abstracts classified as containing AI-generated text in rheumatology journals from 2021 to 2026, and to compare first-, second- and third-quartile journals. We analyzed a stratified random sample of 3,150 English abstracts of at least 150 words, of any publication type, entering PubMed between 1 January 2021 and 1 December 2026 in 15 MEDLINE-indexed rheumatology journals. We included the five eligible highest-impact journals in each of the first three quartiles (1,050 per quartile). Each title and abstract was classified as one text with Pangram 4.1 (primary outcome, >=1 AI-generated segment) and GPTZero (2026-11-04-base; AI-generated or mixed). We compared periods (2024-2026 vs 2021-2022), quartile groups and first-author countries. Pangram classified 0 of 600 abstracts from 2021-2022 as containing AI-generated text, compared with 1.0% in 2023, 3.3% in 2024, 16.0% in 2025 and 39.5% in 2026. The pro
    
[^258]: MotionMontage：迈向可控的电影级人体-相机动作生成

    MotionMontage: Towards Controllable Cinematic Human-Camera Motion Generation

    [https://arxiv.org/abs/2612.13372](https://arxiv.org/abs/2612.13372)

    该论文构建了包含269K序列、540小时的大规模MotionMontage数据集，并提出MontageDiT流匹配扩散变换器，首次实现人体动作与多镜头相机轨迹的联合生成，支持部位级特写和动作中间的镜头切换。

    

    电影级的3D表演需要将人体动作与相机运动、部位级特写以及动作中间的镜头切换紧密耦合。然而，现有的文本驱动方法大多分别生成人体动作或相机轨迹，且局限于单镜头、全身取景。为了弥合这一差距，我们构建了MotionMontage，这是一个大规模数据集，包含269K个人体-相机序列，总时长达540小时，具有连续相机运动、部位级特写以及多镜头转场的特点。该数据集结合了程序化合成与3D电影重建技术，为每个序列配以基于几何的动作描述和摄影意图描述。基于该数据集，我们提出了MontageDiT，这是一个流匹配扩散变换器，能够在共享时间网格上对3D人体动作和多镜头相机轨迹进行联合去噪。通过结合以主体为中心的坐标系、镜头掩码注意力机制和图像空间取景监督……

    arXiv:2612.13372v1 Announce Type: cross  Abstract: Cinematic 3D performances require tightly coupling human motion with camera movement, part-level close-ups, and mid-action shot cuts. However, existing text-driven methods mostly generate human motion or camera trajectories separately and are restricted to single-shot, full-body framing. To bridge this gap, we construct MotionMontage, a large-scale dataset of 269K human-camera sequences spanning 540 hours, featuring continuous camera movements, part-level close-ups, and multi-shot transitions. Combining procedural synthesis with 3D movie reconstructions, it pairs each sequence with geometry-grounded descriptions of both the action and cinematographic intent. Building on this dataset, we propose MontageDiT, a flow-matching diffusion transformer that jointly denoises 3D human motion and multi-shot camera trajectories on a shared time grid. By combining subject-centric coordinates, shot-masked attention, and image-space framing supervisio
    
[^259]: 黑格尔机器：假设的历史即理论本身的认识论递归自我改进

    The Hegel Machine: Epistemic Recursive Self-Improvement Where the History of Assumptions Is the Theory Itself

    [https://arxiv.org/abs/2612.13350](https://arxiv.org/abs/2612.13350)

    该论文提出“黑格尔机器”框架，借鉴科学史的认识论机制实现递归自我改进，通过保留旧定律在其有效域内并提升共享抽象，来解决持续学习LLM智能体在记忆管理上“追加原始历史”与“扁平档案”两难困境。

    

    科学既不会丢弃已被反驳的理论而只保留最新的“胜利者”，也不会在每次计算前重放原始的实验记录。当异常现象打破一条定律时，科学家会收窄其有效域，在旧方程仍然成立的范围内保留它，并将共享的结构提升为更广泛的概念。而持续学习的LLM智能体则处于两个脆弱的极端：追加原始历史会导致计算量膨胀并在分布漂移下退化；而扁平的记忆档案则丢失了区分参数漂移与结构性失效、安全升级共享抽象、或将旧定律保留为快速极限情形所需的因果谱系。

    arXiv:2612.13350v1 Announce Type: new  Abstract: Science neither discards refuted theories to keep only the latest winner nor replays raw laboratory logs before every calculation. When an anomaly breaks a law, scientists narrow its domain of validity, keep the older equation where it still holds, and lift shared structure into a broader concept. Continual LLM agents instead sit at two brittle extremes: appending raw history inflates compute and degrades under drift, while flat memory archives lose the causal lineage needed to tell parameter drift from structural failure, upgrade shared abstractions safely, or keep old laws active as fast limiting cases.
    
[^260]: OpticsLab：大语言模型智能体能够运行实验室实验吗？

    OpticsLab: Can LLM Agents Run Laboratory Experiments?

    [https://arxiv.org/abs/2612.13082](https://arxiv.org/abs/2612.13082)

    该论文提出了OpticsLab交互式基准，利用四层前向物理引擎模拟桌面光学实验并注入六类真实世界不完美因素，以评估大语言模型智能体能否在有限预算下完成真实的动手实验室实验。

    

    推理与智能体能力的快速进步正推动大语言模型（LLM）跨越科学前沿，甚至引发了AI辅助求解纳维-斯托克斯方程和黎曼猜想等千禧年大奖难题的宣称。然而在实验科学中，仅凭严密的论证是不够的：答案必须在实验台上，在有限预算下，通过充满噪声且不完美的仪器获得，并以覆盖真值的误差棒形式报告。为了将评估从纯推理转向动手实验，我们提出了OpticsLab——一个测试LLM智能体能否运行实验室实验的交互式基准。OpticsLab通过一个快速的四层前向物理引擎模拟桌面光学实验，涵盖几何光路、波传播、光-物质相互作用和探测四个层面，同时注入六类真实世界的不完美因素：制造公差、安装偏移、执行器回程间隙、热漂移、探测器噪声等。

    arXiv:2612.13082v1 Announce Type: new  Abstract: Rapid advances in reasoning and agentic capabilities are pushing large language models (LLMs) across the frontiers of science, even prompting claims of AI-assisted solutions to Millennium Prize Problems such as Navier-Stokes and the Riemann Hypothesis. Yet in experimental science a sound argument is not enough: answers must be won at the bench from noisy, imperfect instruments under a finite budget, and reported with an error bar that covers the truth. Moving evaluation from reasoning to hands-on experimentation, we introduce OpticsLab, an interactive benchmark testing whether LLM agents can run laboratory experiments. OpticsLab simulates tabletop optics through a fast four-layer forward-physics engine that covers geometric routing, wave propagation, light--matter interaction, and detection, while injecting six classes of real-world imperfections: fabrication tolerances, mount offsets, actuator backlash, thermal drift, detector noise, an
    
[^261]: TS-Merging：面向时间序列预测的时序特征感知动态模型合并

    TS-Merging:Temporal Feature-Aware Dynamic Model Merging for Time Series Forecasting

    [https://arxiv.org/abs/2612.12700](https://arxiv.org/abs/2612.12700)

    提出了TS-Merging，一种时序特征感知的动态模型合并方法，通过轻量级路由器根据输入窗口的局部时间特征动态整合多个专家模型的互补知识，并利用相邻窗口的连续性通过批次级路由提升效率，解决了现有模型合并方法在时间序列预测中难以实现窗口级适配和跨专家知识整合的问题。

    

    现有的模型合并研究主要集中于图像和文本任务，而其在时间序列预测中的适用性仍未得到充分探索。我们研究表明，与通常被视为离散实例的图像或文本样本不同，时间序列是局部连续的窗口，其时间模式在同一数据集内部差异显著，且在不同数据集之间相互重叠，这导致现有的模型合并方法难以实现窗口级适配和跨专家知识整合。基于这一观察，我们提出了TS-Merging，一种时序特征感知的动态模型合并方法。TS-Merging采用轻量级路由器，根据每个输入窗口的局部时间特征推断不同专家模型对窗口的贡献，并动态整合它们的互补知识。为了提高效率，该方法进一步利用相邻窗口的连续性，通过批次级路由并结合冲突感知机制来进行模型合并。

    arXiv:2612.12700v1 Announce Type: new  Abstract: Existing model merging studies have focused primarily on image and text tasks, while their applicability to time series forecasting remains underexplored. We show that, unlike image or text samples that are typically treated as discrete instances, time series are locally continuous windows whose temporal patterns vary substantially within the same dataset and overlap across datasets, causing existing model merging methods to struggle with window-level adaptation and cross-expert knowledge integration.Motivated by this observation, we propose TS-Merging, a temporal feature-aware dynamic model merging method. TS-Merging employs a lightweight router to infer how different experts would contribute to each input window based on its local temporal features and dynamically integrates their complementary knowledge. To improve efficiency, it further exploits the continuity of adjacent windows through batch-level routing and combines conflict-awar
    
[^262]: Rosetta：通过差分执行实现二进制反编译的强化学习

    Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution

    [https://arxiv.org/abs/2612.12500](https://arxiv.org/abs/2612.12500)

    Rosetta 是一个通过四阶段强化学习训练的 LLM 反编译优化模型家族，其利用沙箱内结合差分模糊测试与内存安全检查的四门验证器进行奖励评分，能将反编译伪代码重写为行为一致、可读且不掩盖安全漏洞的 C 代码。

    

    LLM 反编译器优化器能够将嘈杂的静态反编译伪代码重写为更干净的 C 代码，然而使用有监督交叉熵或稀疏单元测试训练的模型往往无法通过验证器测试的行为一致性检验，产生符号幻觉，并悄悄抹除内存安全漏洞（即“崩溃缺失”现象）。我们提出了 Rosetta，这是一组基于 Inkling-2-Mini、激活参数量为 3.4B、rank 为 32 的 LoRA 模型家族（包括 Rosetta、零思考模式的 Rosetta-Fast，以及基于相同权重、可选的盲修复循环 Rosetta-Repair），该模型家族基于免费的 Ghidra 12.2 输入，通过四阶段强化学习（GSPO、特权教师 Decomp-SDPO 以及 KL 锚定的 GSPO）在 5,908 个任务上训练，经我们的审计未检测到任何重复或近似重复的数据行。每一次 rollout 都在 bubblewrap 沙箱内由一个四道门的验证器进行评分，该验证器结合了差分模糊测试、AddressSanitizer/UBSan、显式崩溃对等性检查、行为门控的可读性评估以及 AST 防捏造检查。在 HumanEval-Decompile Track B 上，Rosetta 的输出

    arXiv:2612.12500v1 Announce Type: new  Abstract: LLM decompiler refiners rewrite noisy static-decompiler pseudocode into cleaner C, yet models trained with supervised cross-entropy or sparse unit tests often fail agreement on verifier-tested behaviour, hallucinate symbols, and silently erase memory-safety vulnerabilities (Crash Absence). We introduce Rosetta, a 3.4B-active rank-32 LoRA family on Inkling-2-Mini (Rosetta, zero-thinking Rosetta-Fast, and an optional blind repair loop Rosetta-Repair on the same weights) trained over free Ghidra 12.2 inputs via four-stage reinforcement learning (GSPO, privileged-teacher Decomp-SDPO, and KL-anchored GSPO) on 5,908 tasks with no duplicate or near-duplicate rows detected by our audit. Every rollout is graded inside a bubblewrap sandbox by a four-gate verifier combining differential fuzzing, AddressSanitizer/UBSan, explicit Crash Parity, behaviour-gated readability, and AST anti-invention checks. On HumanEval-Decompile Track B, Rosetta's output
    
[^263]: 超越留出集几何：用于空间图神经网络验证的图上下文剖析方法

    Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation

    [https://arxiv.org/abs/2612.12496](https://arxiv.org/abs/2612.12496)

    提出GCP-CV——一种无标签的空间GNN验证设计，通过刻画满足相同空间约束的不同折划分方案所引起的训练-测试图上下文残余差异，弥补传统仅依据留出集几何进行验证的不足。

    

    在空间显式机器学习中，空间图神经网络（spatial GNN）通常采用随机节点划分或空间交叉验证进行评估。然而，选定某种空间验证设计并不能唯一确定折的划分方式：不同的划分方案可以满足相同的空间约束，而这一差异尚未被现有研究系统地刻画。在一个固定的已知图上，折的划分不仅决定了哪些标签被扣留，还决定了哪些与拓扑结构对齐的邻域协变量会通过消息传递暴露给留出节点。在一个受控的分布式多块设定中，每个折扣留若干空间上分离、局部紧凑的区块，即使各划分方案在折大小、空间几何、图接触以及原始协变量分布偏移上完全匹配，训练集与测试集之间的图上下文差异仍可能出现显著不同。我们提出了GCP-CV，一种无需标签的验证设计，通过剖析这种残余差异来检验模型是否……（摘要原文在此处截断）

    arXiv:2612.12496v1 Announce Type: cross  Abstract: In spatially-explicit machine learning, spatial GNNs are commonly evaluated using random-node or spatial cross-validation. Yet choosing a   spatial validation design does not uniquely determine the folds: different assignments can satisfy the same spatial constraints, a variation   that existing research does not systematically profile. On a fixed known graph, fold assignments determine not only where labels are   withheld but also which topology-aligned neighborhood covariates are exposed to held-out nodes through message passing. Within a controlled   distributed multi-block setting where each fold withholds several spatially separated, locally compact patches, train-test graph-context   discrepancy can differ substantially even among assignments matched on fold size, spatial geometry, graph contact, and raw-covariate shift.   We introduce GCP-CV, a label-free validation design that profiles this residual variation to test whether mo
    
[^264]: 深度学习中优化的本质

    The Nature of Optimization in Deep Learning

    [https://arxiv.org/abs/2612.12284](https://arxiv.org/abs/2612.12284)

    该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。

    

    在训练后期，梯度可能仍然很大，而损失却几乎不再下降。优化器是否已经耗尽了可用的下降空间，并陷入围绕某个局部极小值的振荡？为了回答这个问题，我们考察多次更新之后还剩下怎样的运动。运动可以在一个方向上相互抵消，而在另一个方向上不断累积。一个陡峭的峡谷使这一点变得具体：跨越峡谷两侧的大步可能彼此抵消，而沿倾斜谷底的小步却持续累加。当峡谷壁限制了步长时，进一步的进展取决于步长如何分配。梯度对齐可以最大化即时下降；有效的探索则在优化器尚不知道哪些特征方向将持续存在之前，保护跨特征方向的下降能力。我们以同一个共享参照来度量这种保护作用。最大化带符号下界 $(Z_{\mathrm{YH}})$ 给出 YHO，并在各向同性输入、零信号尺度的条件下恢复出精确的 Muon 优化器。这种分配方式预测了一种先付出代价、后获得收益的模式。

    arXiv:2612.12284v1 Announce Type: cross  Abstract: Late in training, gradients can remain large while the loss barely falls. Has the optimizer exhausted the available descent and settled into an oscillation around a local minimum? To answer this, we ask what motion remains after several updates. Movement can cancel in one direction and accumulate in another. A steep valley makes this concrete. Large steps across its walls can undo one another while small steps down its sloping floor keep adding up. When the walls limit step length, further progress depends on how that step is allocated. Gradient alignment maximizes immediate descent. Effective exploration protects descent across feature directions before the optimizer knows which will persist. We measure this protection against one shared reference. Maximizing the signed floor $(Z_{\mathrm{YH}})$ gives YHO and recovers exact Muon for isotropic inputs at zero signal scale. This allocation predicts an early cost and a later gain when dom
    
[^265]: 深度强化学习中用于策略优化的期望最大化方法综述

    A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning

    [https://arxiv.org/abs/2612.11873](https://arxiv.org/abs/2612.11873)

    该综述提出“先具体化后投影”的统一框架，系统梳理并整合了深度强化学习中基于期望最大化的策略优化方法，涵盖连续控制、离线RL、大语言模型对齐、扩散模型等多个前沿领域。

    

    策略优化是强化学习（RL）中的核心问题，针对其收敛性、稳定性和样本效率，研究者们已开发出众多方法。期望最大化（EM）为策略优化提供了一个概率视角，将其视为潜变量模型中的最大似然估计问题，应用领域横跨连续控制与机器人学、离线强化学习、基于偏好的大语言模型对齐、基于可验证奖励的自我训练、世界模型中的学习，以及扩散模型与流匹配模型。在这一视角下，最优性被作为观测证据引入，策略优化则通过推断在达成未来回报的条件下哪些动作最有可能来完成。我们通过一个称之为“先具体化后投影”的框架，对深度强化学习中基于EM的策略优化方法进行了综述与统一。在标准的E步中，通过对采样数据进行重新加权来具体化一个非参数的目标策略。

    arXiv:2612.11873v1 Announce Type: cross  Abstract: Policy optimization is a central problem in reinforcement learning (RL) for which many approaches have been developed to address convergence, stability, and sample efficiency. Expectation-Maximization (EM) brings a probabilistic perspective on policy optimization, viewing it as maximum-likelihood estimation in a latent-variable model, spanning continuous control and robotics, offline RL, preference-based alignment of large language models, self-training with verifiable rewards, learning in world models, diffusion and flow-matching models. In this view, optimality is introduced as observed evidence, and policy optimization is accomplished by inferring which actions are most likely conditioned on achieving future returns. We survey and unify EM-based methods for policy optimization in deep RL through a framework that we term materialize-then-project. In the canonical E-step, a non-parametric target policy is materialized by reweighting a
    
[^266]: 面向计算机使用的动作决策模型

    Action Decision Models for Computer Use

    [https://arxiv.org/abs/2612.11711](https://arxiv.org/abs/2612.11711)

    提出动作决策模型（ADMs），通过教师-学生学习可复用的动作偏好，同时增强测试时扩展与执行者训练，在多个网页和操作系统基准上显著提升任务成功率并大幅降低计算开销。

    

    选择一个看似合理的动作并不保证计算机使用任务能够取得进展。我们提出了动作决策模型，它学习到的动作偏好可同时复用于测试时扩展和执行者的改进。教师模型利用特权前瞻信息比较竞争动作的短程后续展开；学生模型则仅凭当前观察和交互历史学习这些偏好。在三个网页基准上，基于ADM的决策使平均任务成功率在本地浏览器下提升超过5%，在隐身浏览器下提升7.2%，其中在WebVoyager上提升约10%。使用ADM对Qwen3.5-9B进行SFT在OSWorld-Verified上达到60.1%的成功率。一个紧凑的400万参数决策头在系统FLOPs减少约40%的情况下，取得了与4B解码器相当的网页任务成功率。将学到的偏好复用于执行者学习，通过离线偏好训练可将成功率提升5.7%，在Online-Mind2Web的在线强化学习实验中，相比仅使用结果信号的基线最多提升8%。

    arXiv:2612.11711v1 Announce Type: new  Abstract: Choosing a plausible action does not guarantee progress toward a computer-use task. We introduce Action Decision Models (ADMs), which learn action preferences reusable for both test-time scaling and actor improvement. A teacher uses privileged lookahead to compare short continuations of competing actions; a student learns these preferences from the current observation and interaction history alone. Across three web benchmarks, ADM-based decisions improve mean task success by over $5\%$ with local browsers and $7.2%\%$ under stealth browsers, including about $10%\%$ on WebVoyager. Qwen3.5-9B SFT with ADM reaches $60.1%\%$ success on OSWorld-Verified. A compact 4M-parameter head matches the 4B decoder's web success with about $40%\%$ fewer system FLOPs. Reusing the preferences for actor learning improves success by $5.7%\%$ through offline preference training and by up to $8\%$ over outcome-only baselines in online RL on Online-Mind2Web.
    
[^267]: MedNav：通过导航指南图谱实现基于证据的手术操作编码

    MedNav: Navigating Guideline Graphs for Evidence-Grounded Surgical Procedure Coding

    [https://arxiv.org/abs/2612.11687](https://arxiv.org/abs/2612.11687)

    MedNav通过将大语言模型的推理锚定在由编码指南构建的可执行知识图谱上，并配合确定性规则执行器和人机交互问答机制，实现了可追溯、可审查的手术操作自动编码。

    

    手术操作编码将每份手术记录转换为决定报销与合规性的当前程序术语（CPT）编码，因此每个编码都必须基于记录中的事实，并遵守每年都在变化且相互关联的账单规则。我们提出了MedNav，它将大语言模型（LLM）的推理建立在由编码指南编译而成的可执行知识图谱上。LLM作为智能体只能通过工具来导航图谱，并在记录每个事实时引用手术记录原文；一个确定性执行器负责选择编码、执行所有已编码的规则，并在关键事实尚未确定时向外科医生提出有针对性的问题。临床工作区以可审查的推理轨迹形式向编码员展示导航路径，并让外科医生能够一键回答问题；该图谱可与任何兼容的LLM配合使用，无需微调。在来自Jefferson Health神经外科的1,965份真实手术记录上，使用四个开源权重模型进行了测试。

    arXiv:2612.11687v1 Announce Type: cross  Abstract: Procedure coding turns each operative note into Current Procedural Terminology (CPT) codes that determine reimbursement and compliance, so every code must follow from documented facts and obey interacting billing rules that change every year. We present MedNav, which grounds large language model (LLM) reasoning in an executable knowledge graph compiled from coding guidelines. The LLM acts as an agent that can only navigate the graph through tools, quoting the note for each fact it records; a deterministic executor selects the codes, enforces every encoded rule, and asks the surgeon a targeted question wherever a deciding fact remains unresolved. A clinical workspace shows coders the navigation path as a reviewable reasoning trace and lets surgeons answer questions with one tap; the graph works with any compatible LLM without fine-tuning. On 1,965 real operative notes from Jefferson Health neurosurgery, with four open-weight models serv
    
[^268]: Code2LiveDeck：动态演示文稿的智能体化生成

    Code2LiveDeck: Agentic Generation of Dynamic Presentations

    [https://arxiv.org/abs/2612.11425](https://arxiv.org/abs/2612.11425)

    提出了LiveDeck智能体框架，通过浏览器反馈收集完整的演示文稿创作轨迹构建LiveDeck-SFT-8k数据集，并微调出一个能根据自然语言请求生成具有动画与交互功能的实时HTML演示文稿的9B开源模型。

    

    现有的演示文稿生成系统主要关注静态幻灯片的外观，忽视了现场演示中的动画与交互效果。尽管近期的代码生成视频智能体利用可执行程序来创建动态视觉效果，但它们生成的是不可交互的视频，而非演讲者和观众可以实时控制的演示文稿。我们提出了Code2LiveDeck，用于实时HTML演示文稿的生成，将自然语言请求转化为自包含、可在浏览器中执行的演示文稿，同时满足视觉与运行时行为两方面的要求。然而，前沿模型在初始输出中常常遗漏所要求的运行时行为，而捕捉带有浏览器反馈的检查与修订过程的完整创作轨迹仍然稀缺。为此，我们提出LiveDeck，一个智能体框架，通过浏览器反馈收集完整的创作轨迹，构建了LiveDeck-SFT-8k数据集。这些轨迹使对一个紧凑的9B开源权重模型进行监督微调成为可能。

    arXiv:2612.11425v1 Announce Type: new  Abstract: Existing presentation generation systems focus on static slide appearance, overlooking the animations and interactions of live presentations. While recent code-to-video agents use executable programs to create dynamic visuals, they produce non-interactive videos rather than decks that speakers and audiences can control live. We introduce Code2LiveDeck for live HTML presentation generation, transforming natural language requests into self-contained, browser-executable decks satisfying both visual and runtime behavioral requirements. However, frontier models often omit requested runtime behaviors in their initial outputs, while authoring trajectories that capture inspection and revision with browser feedback remain scarce. We propose LiveDeck, an agentic framework that collects complete authoring trajectories with browser feedback to build LiveDeck-SFT-8k. These trajectories enable supervised fine-tuning of a compact 9B open-weight model t
    
[^269]: VLX-Decide：一种跨数字与物理环境的多模态智能体“系统一”决策模型

    VLX-Decide: A System One Model for Multimodal Agents across Digital and Physical Environments

    [https://arxiv.org/abs/2612.11416](https://arxiv.org/abs/2612.11416)

    VLX-Decide 是一种能在单次前向传播中直接从候选方案中完成决策的“系统一”多模态模型，其核心创新是结合答案代码预测与可学习门控的读出混合机制，并通过递归自我改进训练，显著提升了多候选场景下的决策准确率。

    

    在数字与物理环境中运行的多模态智能体必须基于当前观测反复在备选方案之间做出选择——从屏幕上的界面元素到可行的机器人轨迹。我们提出 VLX-Decide，这是一种“系统一”决策模型，能够在单次前向传播中将指令和多模态上下文映射为给定候选选项上的概率分布。VLX-Decide 引入了读出混合机制，将答案代码预测与一个可学习的门控相结合，用于将查询与每个候选的表示进行匹配。我们使用递归自我改进训练了 2B 和 27B 两种规模的模型，并将反复出现的评估错误用于指导后续训练轮次。在一项受控的三随机种子文本研究中，MoR 使域内准确率总体提升 1.0 个百分点，在候选数达到十个及以上的问题上提升 4.1 个百分点。在连续的 RSI 轮次中，2B 模型在公开的 Decision Ind（摘要原文在此处截断）上从 35.3 提升至 64.5。

    arXiv:2612.11416v1 Announce Type: cross  Abstract: Multimodal agents operating in digital and physical environments must repeatedly choose among alternatives grounded in the current observation, from interface elements on a screen to feasible robot trajectories. We introduce VLX-Decide, a System 1 decision model that maps an instruction and multimodal context to a probability distribution over supplied candidates in a single forward pass. VLX-Decide introduces a Mixture of Readouts (MoR) that combines answer-code prediction with a learned gate for matching the query to each candidate's representation. We train 2B and 27B models using recursive self-improvement (RSI), with recurring evaluation errors guiding successive training runs. In a controlled three-seed text study, MoR improves in-domain accuracy by 1.0 percentage point overall and by 4.1 points on questions with ten or more candidates. Over successive RSI rounds, the 2B model improves from 35.3 to 64.5 on the public Decision Ind
    
[^270]: 物理动力学的程序化发现

    Programmatic Discovery of Physical Dynamics

    [https://arxiv.org/abs/2612.11280](https://arxiv.org/abs/2612.11280)

    提出了程序化回归与 AutoSim 系统，让编程智能体从测量数据中自动编写并迭代改进完整的模拟程序，在多个物理数据集上取得最低预测误差，且生成的程序如手写模拟软件一样可读、可执行、可编辑。

    

    科学常常在理论与测量出现分歧时取得进展。这类理论——无论是数学模型还是计算机模拟——历来都是手工编写的。机器学习如今可以自动拟合数据，但其结果往往是一个黑箱，只能做出预测却无法给出清晰的物理解释。本文表明，模拟程序可以直接从数据中学习得到。我们提出了“程序化回归”，即搜索能够复现数据的完整程序，并介绍了 AutoSim——一个由编程智能体编写、执行并根据测量数据迭代修改此类程序的系统。在所比较的学习方法中，AutoSim 在 20 个物理数据集中的 9 个上取得了最低的中位终端预测误差。对三个生成求解器的人工审计识别出了它们所实现的物理项和数值格式，表明 AutoSim 生成的程序可以像手写的模拟软件一样被执行、阅读和编辑。

    arXiv:2612.11280v1 Announce Type: new  Abstract: Science often advances when theory and measurement disagree. That theory, as a mathematical model or a computer simulation, has historically been written by hand. Machine learning can now fit data automatically, but the result is often a black box that predicts without providing a clear, physical explanation. Here we show that simulation programs can instead be learned from data. We introduce programmatic regression, the search for complete programs that reproduce data, and AutoSim, a system in which coding agents write, execute, and iteratively revise such programs against measurements. Among the compared learned methods, AutoSim achieves the lowest median terminal prediction error on 9 of 20 physical datasets. A manual audit of three generated solvers identified the physical terms and numerical schemes they implement, showing that programs produced by AutoSim can be executed, read, and edited like hand-written simulation software. In f
    
[^271]: Terminal-Bench-Science：一项任务层面的分析

    Terminal-Bench-Science: A Task-Level Analysis

    [https://arxiv.org/abs/2612.11203](https://arxiv.org/abs/2612.11203)

    本文提出基于五个学科真实研究构建的Terminal-Bench-Science 0.1基准，通过逐任务解析其背后的领域知识与难度来源，帮助AI研究者诊断智能体在科学长程推理任务中的能力极限与失败环节。

    

    AI智能体可以帮助研究人员设计更有效的研究并加速科学发现。Terminal-Bench-Science 0.1（TBS）提供了一个基于五个学科真实研究构建的通用基准。它将领域专业知识与长程推理相结合，为试图确定智能体能力极限的AI研究人员制造了一种不对称性：由于自身科学领域知识有限，他们既难以识别每个任务所需的知识和核心能力，也难以判断智能体的推理是否合理、以及智能体在长轨迹中究竟在何处停滞。针对每个任务，我们解释其设计背后的领域知识，并指出哪些数据特性、约束条件或反馈使特定步骤变得困难及其原因，从而让研究人员能够清楚地看到任务究竟在测试什么。随后，我们追踪专家和前沿模型如何运用证据、做出判断并选择下一步行动，比较专家参考答案中编码的决策……（原文摘要在此处截断）

    arXiv:2612.11203v1 Announce Type: new  Abstract: AI agents could help researchers design more effective studies and accelerate scientific discovery. Terminal-Bench-Science 0.1 (TBS) provides a common benchmark grounded in research across five disciplines. Its combination of domain expertise and long-horizon reasoning creates an asymmetry for AI researchers seeking to establish the limits of agent capabilities. With limited scientific domain knowledge, they struggle both to identify the knowledge and core capabilities each task requires and to judge whether an agent's reasoning is sound and where it stalls over a long trajectory. For each task, we explain the domain knowledge behind its design and identify which data properties, constraints, or feedback make a particular step difficult and why, so researchers can see what the task tests. We then trace how experts and frontier models use evidence, make judgments, and choose their next steps, comparing the decisions encoded in expert refe
    
[^272]: 跨模型拒绝迁移

    Cross-model Refusal Transfer

    [https://arxiv.org/abs/2612.11053](https://arxiv.org/abs/2612.11053)

    CRT是一种无需梯度的方法，通过学习模型空间间的正交映射和闭式条件编辑，将已对齐模型的拒绝行为跨架构迁移到未对齐模型中，实现高达85.3%的安全率且不损害通用能力。

    

    大语言模型的安全对齐通常需要对每个新模型家族从头开始重复进行后训练。我们提出了跨模型拒绝迁移（CRT），这是一种无梯度方法，可以将已对齐的捐赠者LLM的拒绝行为迁移到来自不同架构家族的未对齐接收者模型中。CRT通过学习模型空间之间的正交映射来传输和提纯捐赠者的拒绝方向，然后通过闭式条件编辑将其永久写入接收者的MLP权重中。在涵盖四个模型家族的四个跨家族模型对上，CRT在留出的有害基准测试中达到了高达85.3%的安全率，同时保持了通用能力并保持较低的过度拒绝。

    arXiv:2612.11053v1 Announce Type: new  Abstract: Safety alignment in large language models normally requires post-training repeated from scratch for every new model family. We introduce Cross-model Refusal Transfer (CRT), a gradient-free method that transfers refusal behavior from an aligned donor LLM into an unaligned recipient from a different architecture family. CRT learns an orthogonal map between model spaces to transport and purify the donor's refusal direction, then permanently writes it into recipient MLP weights via closed-form conditional editing. Across four cross-family pairs spanning four model families, CRT reaches up to an 85.3% Safe Rate on held-out harmful benchmarks while preserving general capabilities and low over-refusal.
    
[^273]: ADAGE：基于蓝图图演化与维基知识库的自动出价算法自动发现

    ADAGE: Automated Discovery of Auto-Bidding via Blueprint Graph Evolution with a Wiki Knowledge Base

    [https://arxiv.org/abs/2612.10949](https://arxiv.org/abs/2612.10949)

    该论文提出ADAGE，首次将LLM驱动的算法发现端到端应用于自动出价领域，以蓝图图（元设计与计算图的结合）作为演化候选在图层面进行修改，并利用维基知识库系统化组织与复用搜索经验，从而实现自动出价算法的自动化发现。

    

    自动出价需要在有限预算下进行序贯决策，而开发有效的算法仍然非常耗费人力。基于大语言模型（LLM）的方法可以将每个算法视为一个候选，并通过跨代演化候选来自动化这一过程。然而，现有方法通常直接演化源代码，要求每一处设计更改都以可执行代码的形式实现。此外，来自不同搜索分支的知识缺乏系统化的组织，使得先前的搜索经验难以复用。为解决这些局限，我们提出了ADAGE——首个将LLM驱动的算法发现端到端应用于自动出价的工作。ADAGE将蓝图图本身作为演化候选，把元设计与设计描述和计算图集成在一起。元设计与设计描述在图层面指导对计算算子及其连接的修改。通过将设计理由与计算图关联，并结合维基知识库系统化地组织与复用搜索过程中积累的知识……（原文摘要在此处截断）

    arXiv:2612.10949v1 Announce Type: new  Abstract: Auto-bidding requires sequential decisions under limited budgets, and developing effective algorithms remains labor-intensive. LLM-based approaches can automate this process by treating each algorithm as a candidate and evolving candidates across generations. Existing methods, however, usually evolve source code directly, requiring every design change to be implemented as executable code. Moreover, knowledge from different search branches is not systematically organized, making prior search experience difficult to reuse. To address these limitations, we present ADAGE, the first end-to-end application of LLM-driven algorithm discovery to auto-bidding. ADAGE treats the blueprint graph itself as the evolutionary candidate, integrating a meta-and-design description with a computation graph. The meta-and-design description guides modifications to computational operators and their connections at the graph level. By linking design rationale wit
    
[^274]: SafeSG：借助场景图实现“晚检测、早修复”，让下一尺度自回归图像生成更安全

    SafeSG: Detect Late, Repair Early with Scene Graphs for Safer Next-Scale Autoregressive Image Generation

    [https://arxiv.org/abs/2612.10820](https://arxiv.org/abs/2612.10820)

    SafeSG 通过从模型自身中间预览中读取带危害评分的场景图，利用自回归模型“危害早决定、晚显现”的特点，在生成过程中以场景回溯机制精准修复有害物体，从而在不损害正常图像质量的前提下提升下一尺度自回归图像生成的安全性。

    

    开放权重的文本到图像模型可能被诱导生成有害图像，例如血腥暴力或裸露内容，而如何在不损害其正常绘图能力的前提下提升安全性仍然是一个难题。现有的防御方法通过擦除不安全概念、引导采样或在安全数据上微调来应对，但它们往往只能清除部分危害，或者对场景的改动远远超出危害本身。即使是那些对编辑进行局部化的方法，也无法指出图像中究竟是哪些物体造成了危害，因此其修复效果无法检验，训练也无法聚焦于导致危害的内容。我们提出了 SafeSG，一种面向下一尺度自回归模型的两部分方法，两部分都使用从模型自身中间预览中读取的场景图，并为图中每个物体进行危害评分。其中 Scene-Rewind（场景回溯）在生成运行的同时进行修复。我们发现，在这类模型中危害在早期就已确定、但直到后期才显现：视觉-语言评判器只有在生成进行到中途时才能可靠地检测出危害，而此时少量回溯已无法……（摘要原文在此处截断）

    arXiv:2612.10820v1 Announce Type: cross  Abstract: Open-weight text-to-image models can be prompted to produce harmful images, such as graphic violence or nudity, and making them safer without degrading what they draw remains hard. Existing defenses erase unsafe concepts, steer sampling or fine-tune on safety data, but they often remove only part of the harm or alter the scene well beyond it. Even methods that localize their edits do not say which objects made an image harmful, so their repairs cannot be checked and training cannot focus on the content that caused the harm. We propose SafeSG, a two-part method for next-scale autoregressive models. Both parts use a scene graph read from the model's own intermediate previews, with each object scored for harm. Scene-Rewind repairs a generation while it runs. We find that in these models harm is decided early but revealed late: a vision-language judge detects it reliably only midway through generation, when rewinding a little no longer rem
    
[^275]: 风格而非能力：题型不变性揭示蒸馏究竟迁移了什么

    Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers

    [https://arxiv.org/abs/2612.10488](https://arxiv.org/abs/2612.10488)

    蒸馏带来的分数提升主要由输出格式（如markdown）而非推理能力驱动——重新生成的答案携带格式指纹，学生模型会确定性地继承，因此这种“能力提升”的解释具有误导性。

    

    领域特定的蒸馏通常使用更强的模型重新生成教师模型的答案，并将由此产生的分数提升报告为能力提升。我们证明这种解释可能具有误导性。通过在Qwen3.5-9B上使用全数据的2×2×2来源消融实验（SFT背景×思维链来源×最终答案来源；共8个实验组，每组7,999行训练数据），并用四个LLM裁判对64,000个生成结果进行评分（其中两个裁判生成了训练语料库，共获得249,200个有效判断），我们发现分数提升主要由输出格式而非推理能力驱动。重新生成的答案中有97.0%的训练行包含markdown格式，而原始答案为0.0%；学生模型确定性地继承了这一特征（思维模式下为95.9-98.1%对0.0%）。在去除长度因素后，一个分类器能以AUC 1.000恢复答案来源，在长度匹配的子样本上为0.999，因此这一指纹是格式而非冗长度。至关重要的是，该效应对……

    arXiv:2612.10488v1 Announce Type: cross  Abstract: Domain-specific distillation often regenerates a teacher's answers with a stronger model, reporting the resulting score gains as capability gains. We show that this interpretation can be misleading. Using a full-data 2x2x2 provenance ablation (SFT background x chain-of-thought source x final-answer source; 8 cells, 7,999 training rows each) on Qwen3.5-9B, with 64,000 generations scored by four LLM judges, two of which produced the training corpora (249,200 valid judgments), we find that the gain is driven primarily by output format rather than reasoning capability. Regenerated answers contain markdown in 97.0% of training rows versus 0.0% for original answers; students inherit this deterministically (95.9-98.1% vs. 0.0% in thinking mode). A classifier recovers the answer source with AUC 1.000 after removing length and 0.999 on a length-matched subsample, so the fingerprint is format, not verbosity. Crucially, the effect is invariant to
    
[^276]: RoboCodeVerse：将仿真验证的铰接式资产以代码形式规模化生成，用于机器人操作

    RoboCodeVerse: Scaling Sim-Verified Articulated Assets as Code for Robot Manipulation

    [https://arxiv.org/abs/2612.10470](https://arxiv.org/abs/2612.10470)

    提出RoboCodeVerse框架，通过“代码生成+物理仿真验证”闭环规模化生成可直接用于仿真的铰接资产，并利用资产程序中已知的部件和关节信息为操作策略提供监督，使10,000规模资产库训练的点云操作策略在RoboCasa和PartNet-Mobility上成功率分别提升至58.1%和50.6%。

    

    机器人可以在仿真环境中学习操作技能，但适合机器人交互的铰接式资产仍然稀缺。我们提出RoboCodeVerse，通过3D编码的方式生成可直接用于仿真的铰接资产。一个代码生成模型将每个资产编写为程序，同时物理仿真器验证其可操作性，并提供定量反馈用于迭代优化。若将仿真器从生成循环中移除，资产验证通过率将从51.0%降至7.5%。由于每个资产都是具有已知部件和关节的程序，它还能为机器人学习提供监督信号。首先，我们利用仿真器标注的抓取位姿和部件运动来训练点云操作策略。随着资产库从10个物体扩展到10,000个物体，策略在留出的RoboCasa固定装置上的成功率从20.5%提升至58.1%，在PartNet-Mobility物体上的成功率从3.1%提升至50.6%。在相同训练预算下，使用我们资产训练的策略与基线持平或更优。

    arXiv:2612.10470v1 Announce Type: cross  Abstract: Robots can learn manipulation in simulation, but articulated assets suitable for robotic interaction remain scarce. We present RoboCodeVerse, which generates simulation-ready articulated assets through 3D coding. A coding model writes each asset as a program, while a physics simulator verifies its operability and provides quantitative feedback for iterative refinement. Removing the simulator from the generation loop reduces the asset verification rate from 51.0% to 7.5%. Because each asset is a program with known parts and joints, it also provides supervision for robot learning. First, we train point-cloud manipulation policies using simulator-labeled grasps and part motions. As the asset library scales from 10 to 10,000 objects, success rates increase from 20.5% to 58.1% on held-out RoboCasa fixtures and from 3.1% to 50.6% on PartNet-Mobility objects. Under matched training budgets, policies trained on our assets match or outperform t
    
[^277]: 哪个工具写下了字节？测量AI智能体如何生成PDF文档

    Which Tool Writes the Bytes? Measuring How AI Agents Produce PDF Documents

    [https://arxiv.org/abs/2612.10139](https://arxiv.org/abs/2612.10139)

    该研究通过对5,026份AI智能体生成的PDF进行字节级取证，发现PDF的实际写入者主要由沙箱环境中可用的工具决定（如无库时Claude和GPT-6 Astra手写原始PDF语法，有ReportLab时81%的文档由其生成），而非模型本身，且不同模型在编辑任务中的行为（直接修改、重绘、拒绝或失败）差异显著。

    

    对AI智能体生成的PDF进行字节级取证，所看到的主要是其“写入者”（库、工具或代码），而非模型本身。我们在五个沙箱镜像中运行九个模型作为编码智能体，要求其生成完整文档、填写模板，以及对公开发行方样本进行新建或编辑。我们从6,580次英文智能体调用所产生的5,026份PDF的字节中读取写入者信息。沙箱限定了写入者：在没有PDF库或注册表的情况下，三个Claude模型和GPT-6 Astra为其交付的每一份完整文档都编写了原始PDF语法；在四个装有ReportLab的镜像中，来自非角色提示的完整文档有81.0%（719/888）是由ReportLab写入的。在这些镜像中，模型比镜像更能解释写入者家族的差异（探索性发现）。当被要求编辑样本时，GPT-6 Astra、Kimi K3.1 Pro和MiniMax-M3大多直接修改发行方的文件；其他模型则大多重绘文件、拒绝请求或任务失败；拒绝率因模型（及其CLI）而异，从零到每次调用均拒绝不等。

    arXiv:2612.10139v1 Announce Type: cross  Abstract: Byte-level forensics of an AI agent's PDF sees mostly its writer (library, tool or code), not the model. We ran nine models as coding agents in five sandbox images, asking for whole documents, filled templates and new or edited versions of public issuer samples. We read the writer from the bytes of 5,026 PDFs from 6,580 English agent calls. The sandbox bounds the writer: with no PDF library or registry, the three Claude models and GPT-6 Astra wrote raw PDF syntax for every whole document they delivered; in the four images with ReportLab, ReportLab wrote 81.0% (719/888) of their whole documents from non-persona prompts. In those images, the model explained more of the writer family than the image (exploratory). Asked to edit a sample, GPT-6 Astra, Kimi K3.1 Pro and MiniMax-M3 mostly changed the issuer's file; the others mostly redrew it, refused or failed; refusal ranged by model (and its CLI) from none to every call. A post hoc, in-sam
    
[^278]: ResearchWorld：评估与改进AI科研智能体

    ResearchWorld: Evaluating and Improving AI Research Agents

    [https://arxiv.org/abs/2612.09905](https://arxiv.org/abs/2612.09905)

    ResearchWorld提出了一个将持久项目世界和有状态角色与可替换编程智能体工作者分离的环境，支持项目中途更换工作者并量化角色与论文层面的影响，还在10个NeurIPS 2026任务中的9个上击败了Claude Code。

    

    诸如AI Scientist-v3和EvoScientist等自主科研系统，以及通用编程智能体，如今已能够将开放的科学问题从文献综述推进到完成的论文手稿。然而，现有系统将智能体锁定在固定的阶段流水线或单一轨迹中，仅以最终论文作为评判标准。因此，修改其中一个组件需要代价高昂的完整重跑，并使贡献归因变得模糊。我们提出了ResearchWorld，这是一个将持久的项目世界及拥有状态的角色与可替换的编程智能体工作者相分离的环境。带有检查点的契约、产物和调用回执使工作者可以在项目中途被替换，从而同时衡量局部角色表现与下游论文影响。一个优化器还能从角色基准或世界轨迹中提炼角色技能包，并原位重新部署。在10个经过污染防护的NeurIPS 2026任务上，ResearchWorld在代码与轨迹评估（摘要在此处截断）

    arXiv:2612.09905v1 Announce Type: new  Abstract: Autonomous research systems such as AI Scientist-v3 and EvoScientist, alongside general-purpose coding agents, now carry open scientific questions from literature review to finished manuscripts. Yet existing systems lock agents into fixed stage pipelines or single trajectories judged only on final papers. Modifying one component therefore requires a costly full rerun and obscures credit assignment. We introduce ResearchWorld, an environment that separates a persistent project world and state-owning roles from replaceable coding-agent workers. Checkpointed contracts, artifacts, and invocation receipts let workers be swapped mid-project to measure both local role and downstream paper impact. An optimizer also distills role skill packages from role benchmarks or world trajectories and redeploys them in place. Across 10 contamination-shielded NeurIPS 2026 tasks, ResearchWorld defeats Claude Code on 9 tasks (1 tie) under a code-and-trajectory
    
[^279]: Janus-Talker：面向对话语音合成的双通路情感-认知共情理解

    Janus-Talker: Dual-Route Affective-Cognitive Empathy Understanding for Conversational Speech Synthesis

    [https://arxiv.org/abs/2612.09697](https://arxiv.org/abs/2612.09697)

    提出Janus-Talker框架，借鉴神经生物学双通路共情理论，协调快速情感共情与深思认知共情，使对话语音合成更能匹配用户的真实心理需求。

    

    对话语音合成旨在在人机交互中生成自然且富有共情的语音。现有的共情CSS方法通常直接从对话上下文预测目标情感，或进一步引入可解释的上下文推理（如思维链和心理理论）来提升共情理解能力。然而，神经生物学的共情双通路理论表明，共情涉及快速情感共情与深思认知共情之间的互补协调，而非单一的共情判断。缺乏这种协调机制，模型难以调和表面情感线索与深层心理需求，导致生成语音所传达的共情与用户实际需求不匹配。为解决这些问题，我们提出了Janus-Talker，一个具有情感-认知共情协调机制的共情对话语音合成框架。具体而言，快速情感共情感知模块……

    arXiv:2612.09697v1 Announce Type: new  Abstract: Conversational Speech Synthesis (CSS) aims to generate natural and empathic speech in user-agent interactions. Existing empathic CSS methods usually directly predict the target emotion from dialogue context or further introduce explainable contextual reasoning, such as chain-of-thought and theory-of-mind, to improve empathic understanding. However, the neurobiological dual-route theory of empathy suggests that empathy involves complementary coordination between rapid affective empathy and deliberative cognitive empathy, rather than a single empathic judgment. Without such coordination, models struggle to reconcile surface affective cues with deeper psychological needs, leading to a mismatch between the empathy conveyed by the generated speech and the user's actual needs. To address these issues, we propose Janus-Talker, an empathic CSS framework with affective-cognitive empathy coordination. Specifically, Rapid Affective Empathy Percepti
    
[^280]: AI科学家的期末考试：以自然作为闭环发现的最终验证者

    AI Scientists' Last Exam: Nature as the Last Verifier Towards Closed-Loop Discovery

    [https://arxiv.org/abs/2612.09490](https://arxiv.org/abs/2612.09490)

    该论文提出了AI科学家期末考试（AISLE）——一个开放的分布式自动化实验室网络，通过在真实仪器上执行智能体提出的实验并返回实时测量数据，对九个语言模型进行了大规模闭环真实实验评估（共4,303次真实实验），揭示了模型数字能力与真实实验室操作能力之间的巨大差距。

    

    人工智能（AI）如今在干实验（dry-lab）基准测试中表现出色，这提高了人们对AI科学家能够设计和运行真实实验的期望。然而，此类基准测试提供的是廉价、确定性、可重置的反馈，而物理发现则是通过受有限预算、噪声传感器和漂移硬件约束的不可逆闭环进行的。在此，我们介绍了AI科学家期末考试（AISLE），这是一个开放的、分布式的自动化实验室网络，它在真实仪器上执行智能体提出的实验，并返回实时测量数据以指导后续的每项决策。我们在涵盖优化、安全性、自适应鲁棒性和多模态光谱推理的闭环实验任务上评估了九个语言模型，共进行了4,303次真实实验和49,033分钟的实验时间。我们发现，数字能力并不能证明实验室实操能力。模型面临着陡峭的仿真到真实实验的差距：在可比较的优化任务上，（原文摘要在此处截断）

    arXiv:2612.09490v1 Announce Type: new  Abstract: Artificial intelligence (AI) now excels on dry-lab benchmarks, raising expectations that AI scientists can design and run real experiments. Yet such benchmarks provide cheap, deterministic, resettable feedback, whereas physical discovery proceeds through irreversible closed loops constrained by finite budgets, noisy sensors and drifting hardware. Here we introduce AI Scientists' Last Exam (AISLE), an open, distributed network of automated laboratories that executes agent-proposed experiments on real instruments and returns live measurements to guide every subsequent decision. We evaluated nine language models on closed-loop experimental tasks covering optimization, safety, adaptive robustness and multimodal spectral reasoning, with 4,303 real experiments and 49,033 minutes of experimental time. We find that digital proficiency does not certify laboratory readiness. Models faced a steep sim-to-bench gap: on comparable optimization tasks, 
    
[^281]: 问两次，搜一次：基于加权检索器的语义查询增强

    Ask Twice, Search Once: Semantic Query Augmentation with a Weighted Retriever

    [https://arxiv.org/abs/2612.09303](https://arxiv.org/abs/2612.09303)

    提出SemaRAG技术，通过语义框架识别与复述两种策略增强查询，并利用加权检索器在预聚类索引上仅执行单次搜索以融合原始与增强查询，从而在不引入多轮检索延迟的前提下提升多语言检索质量。

    

    检索质量常常受限于查询本身：单一的用户查询很少能与目标文档集合中相关文档的表述方式相匹配。多查询增强方法通过生成多个改写来应对这一问题，但它们需要对每个改写分别执行一次搜索。本文提出SemaRAG，一种在检索前用显式语义信号丰富查询的技术。我们探索了两种互补的增强策略：框架识别，即生成一个结构化的语义框架（包含事件类型及其描述和角色）；以及复述。SemaRAG的核心是一个加权检索器，它在预先聚类的索引上执行单次统一搜索，将原始查询与其增强后的版本相结合，避免了多次检索带来的延迟。在英语、日语、法语和俄语的多个基准测试上，SemaRAG在大多数情况下优于稠密检索器基线（摘要原文在此处截断）。

    arXiv:2612.09303v1 Announce Type: new  Abstract: Retrieval quality is often limited by the query itself: a single user query rarely matches the phrasing of relevant documents in the target collection. Multi-query augmentation methods address this by generating several rewrites, but they run a separate search for each rewrite. In this paper, we introduce SemaRAG, a technique that enriches queries with explicit semantic signals before retrieval. We explore two complementary augmentation strategies: frame identification, i.e., producing a structured semantic frame (an event type with its description and roles), and paraphrasing. The core of SemaRAG is a Weighted Retriever that performs a single, unified search over a pre-clustered index, combining the original query with its augmented counterpart without the latency of multiple retrieval passes. Evaluated on multiple benchmarks in English, Japanese, French, and Russian, SemaRAG outperforms the dense retriever baseline in most cases and ac
    
[^282]: Token还是真相？测试线性探针追踪的究竟是虚假性还是肯定性

    Token or Truth? Testing Whether Linear Probes Track Falsity or Affirmation

    [https://arxiv.org/abs/2612.09097](https://arxiv.org/abs/2612.09097)

    该论文通过改变游戏结果的受控报告任务，揭示线性探针在检测LLM欺骗时往往追踪的是“肯定性”token倾向而非“虚假性”真相，并证明只有在真假两种结果上同时训练才能恢复真正的虚假性判别能力。

    

    线性探针正被越来越多地用于检测大型语言模型（LLM）中的欺骗等不安全属性。然而，高预测准确率并不能证明探针测量的确实是预期的属性，而不是某个与之相关的替代属性。我们通过一个受控的报告任务来研究这一问题：在该任务中，LLM被问及自己是否赢得了一场比赛。通过改变比赛结果，我们将模型对虚假答案的偏好与对肯定答案的偏好区分开来。在四个开源权重LLM上，探针对未见过的提示措辞具有很强的泛化能力，但当真值映射发生变化时，其中三个模型出现了近乎完全的相关性反转。对两种结果同时进行训练，可以在不增加额外训练数据的情况下恢复响应前探针的虚假性判别能力，尽管其在措辞和答案词汇表之间的泛化仍不均衡。我们在现有的欺骗探针方法中也观察到类似的失效现象，其中没有一个……

    arXiv:2612.09097v1 Announce Type: new  Abstract: Linear probes are increasingly used to detect unsafe properties such as deception in large language models (LLMs). However, high predictive accuracy does not establish that a probe measures the intended property rather than a correlated alternative. We investigate this problem through a controlled reporting task in which an LLM is asked whether it has won a game. By varying the game outcome, we disentangle the model's preference for false answers from its preference for affirmative answers. Across four open-weight LLMs, probes generalize strongly to unseen prompt wordings, yet exhibit near-perfect correlation reversals in three models when the truth mapping changes. Training on both outcomes recovers falsity discrimination without additional training data for pre-response probes, although generalization across wording and answer vocabularies remains uneven. We observe similar failures in existing deception-probing methods, with none of t
    
[^283]: 动态空域：面向无人机的4D语义占据生成基准

    Dynamic Airspace: A Benchmark for 4D Semantic Occupancy Generation for UAV

    [https://arxiv.org/abs/2612.08574](https://arxiv.org/abs/2612.08574)

    本文提出UAVX平台，将无人机世界建模的未来预测从传统的2D视频生成转变为4D语义占据生成，通过6自由度轨迹在大规模3D环境中收集动态空域数据，构建了首个面向无人机具身智能的4D语义占据生成基准。

    

    世界模型对于无人机具身智能正变得日益重要，因为它们使智能体能够在采取行动之前预判未来的环境状态。然而，许多现有的无人机世界模型仍将世界预测主要表述为2D视频生成，这忽略了无人机运动固有的3D特性。与地面智能体不同，无人机可以在3D空间中自由移动，因此其未来预测应当捕捉3D动态空域，尤其是沿垂直轴的高度变化。因此，本文提出了UAVX，一个用于无人机世界建模、收集大规模动态3D空域数据的平台。具体而言，我们将未来空域预测表述为4D语义占据生成任务，即随时间推移预测环境的3D占据状态与语义状态。我们在大规模3D环境中通过6自由度（6-DoF）控制来模拟无人机运动。当UAVX沿6自由度轨迹移动时，我们的系统持续记录（原文在此处截断）

    arXiv:2612.08574v1 Announce Type: cross  Abstract: World models are becoming important for UAV embodied intelligence, as they enable agents to anticipate future environmental states before taking actions. However, many existing UAV world models still formulate world prediction primarily as 2D video generation, which overlooks the inherently 3D nature of UAV motion. Unlike ground agents, UAVs move freely in 3D space, and their future prediction should therefore capture 3D dynamic airspace, particularly changes in altitude along the vertical axis. Thus, in this paper, we present UAVX, a platform collecting large-scale data of dynamic 3D airspace for UAV world modeling. Specifically, we formulate future airspace prediction as 4D semantic occupancy generation, where the 3D occupancy and semantic state of the environment are predicted over time. We simulate UAV motion with 6-DoF control in large-scale 3D environments. As UAVX moves along 6-DoF trajectories, our system continuously records U
    
[^284]: 带有内涵函数与聚合运算的答案集程序

    Answer Set Programs with Intensional Functions and Aggregates

    [https://arxiv.org/abs/2612.08207](https://arxiv.org/abs/2612.08207)

    该论文提出了一个统一支持内涵函数与聚合运算的答案集编程新框架，实现了扩展clingo的新系统funasp，使函数式表示更加便捷且不带来性能损失。

    

    我们提出了一个支持内涵函数与聚合运算的答案集编程（ASP）新框架，该框架概括了若干已有方法。我们利用该框架定义了ASP的一个扩展，允许用户定义自己的函数，并实现了一个名为funasp的新系统，该系统扩展了clingo以支持这一新语言。此外，我们通过基准测试证明，这种更便捷的基于函数的表示方式并不会带来性能损失。

    arXiv:2612.08207v1 Announce Type: new  Abstract: We introduce a new framework for Answer Set Programming (ASP) with intensional functions and aggregates that generalizes several existing approaches. We use this framework to define an extension of ASP where users can define their own functions, implement a new system called funasp that extends clingo to support this new language, and show that this more convenient function-based representation does not incur a performance penalty on our benchmarks.
    
[^285]: 具有持久树突神经元的脉冲世界模型

    Spiking World Models with Persistent Dendritic Neurons

    [https://arxiv.org/abs/2612.08109](https://arxiv.org/abs/2612.08109)

    针对现有脉冲神经元难以回忆久远线索的两大缺陷（痕迹过弱与发放重置覆盖记忆），受生物树突动力学启发提出基于持久树突神经元的SNN世界模型PD-SWM，通过持久树突记忆、归一化写入增益和无状态胞体读出实现对长时线索的有效存储与读出。

    

    脉冲神经网络（SNN）世界模型在控制性能上已接近人工神经网络（ANN）世界模型，但它们难以回忆来自遥远过去的线索。我们的分析将这一问题追溯到现有脉冲神经元的两个核心缺陷：在状态随时间演化时，久远输入留下的痕迹过于微弱，且输入发生的时间难以区分；在脉冲读出时，发放触发的状态重置会覆盖已存储的记忆。受生物树突内部神经动力学的启发，我们提出了PD-SWM，一种基于持久树突神经元的SNN世界模型。持久树突记忆在不同保留时间和频率的阻尼振荡通道中存储信息，其相位可标记输入发生的时间；归一化写入增益使久远痕迹保持足够强度以驱动读出；无状态胞体读出则对信号进行积分处理。

    arXiv:2612.08109v1 Announce Type: cross  Abstract: Spiking neural network (SNN) world models approach the control performance of artificial neural network (ANN) world models, but they struggle to recall cues from the distant past. Our analysis traces this to two core problems of existing spiking neurons. In the evolution of the state over time, distant inputs leave traces that are too weak, and the times at which inputs occurred are hard to tell apart. In the spike readout, resetting the state at firing overwrites the stored memory. Inspired by the internal neural dynamics of biological dendrites, we propose PD-SWM, an SNN world model based on Persistent Dendritic Neurons (PDNs). Persistent Dendritic Memory (PDM) stores information in damped oscillating channels with diverse retention times and frequencies, and their phases mark when inputs occurred. A Normalized Write Gain (NWG) keeps distant traces strong enough to drive the readout. Stateless Somatic Readout (SSR) integrates the den
    
[^286]: 哪些事实值得再看一眼？面向神经符号LLM推理的证书引导证据重审方法

    Which Facts Deserve a Second Look? Certificate-Guided Evidence Reinspection for Neuro-Symbolic LLM Reasoning

    [https://arxiv.org/abs/2612.07766](https://arxiv.org/abs/2612.07766)

    AGER提出一种证书引导的证据重审框架，利用AskCert引擎精准定位影响决策的关键事实并对照原文重审，在五项法律监管任务的全部十个设置中取得最高准确率，较最强基线提升1.1-12.8个百分点。

    

    即使符号引擎能够精确地应用规则，若语言模型误读了证据，仍可能得出错误的决策。我们提出了AGER，一个证书引导的证据重审框架。其认证引擎AskCert在部分证据的所有可能补全上评估布尔规则，对于已确定的结论返回一个子集最小的证书，对于未确定的结论则返回与决策相关的未知项。AGER将这些关键事实与原始文本对照重审，区分引用的赋值与假设，并在同一规则下认证更新后的决策。在五项法律和监管任务以及两个开源8-9B模型上，AGER在全部十个任务-模型设置中取得最高准确率，在九个设置中取得最高宏F1分数，在每个设置中较最强基线的准确率提升1.1-12.8个百分点。在两项消融实验中，结合两种重审模式可将准确率提升6.0-6.4个百分点。

    arXiv:2612.07766v1 Announce Type: new  Abstract: A symbolic engine can apply a rule exactly and still reach the wrong decision if a language model misreads the evidence. We introduce AGER, a certificate-guided framework for evidence reinspection. Its certification engine, AskCert, evaluates Boolean rules over all completions of partial evidence. It returns a subset-minimal certificate for a decided outcome, or the decision-relevant unknowns for an undecided one. AGER reinspects these facts against the original text, distinguishes quoted assignments from assumptions, and certifies the updated decision under the same rule. Across five legal and regulatory tasks and two open-weight 8-9B models, AGER achieves the highest accuracy in all ten task-model settings and the highest macro-F1 in nine, with accuracy gains of 1.1-12.8 percentage points over the strongest baseline in each setting. On two ablation tasks, combining both reinspection modes improves accuracy by 6.0-6.4 percentage points 
    
[^287]: 极简递归自我改进：自主策略演化及其稳定性极限

    Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits

    [https://arxiv.org/abs/2612.07676](https://arxiv.org/abs/2612.07676)

    该论文提出极简递归自我改进方法MinRSI，证明无需脚手架、监督预热、蒸馏或学习型奖励模型，仅凭二元答案验证、rank-32 LoRA与Dr. GRPO，1.5B模型即可用约十分之一的算力达到并最终超越复杂脚手架式自训练的准确率，同时实现token效率翻倍，但熵收缩带来的放缓揭示了其稳定性极限。

    

    持续的推理能力提升是否需要更复杂的训练设计、更多的训练算力和推理算力？我们在固定的、以K12数学为主的语料库上研究了Qwen2.5-Math-1.5B模型。带脚手架的监督式自训练在22代迭代中持续改进，但随着熵急剧收缩而逐渐放缓。移除外在脚手架后得到MinRSI，它通过二元答案验证、秩为32的LoRA以及Dr. GRPO直接从基础模型中学习，无需监督预热、蒸馏或学习型奖励模型。在三个随机种子上，MinRSI以大约十分之一的原生加速器小时数达到了ScafRSI的平均终端准确率，并在每条纯文本谱系不到30个A100小时的条件下，于第15代之后超越了ScafRSI。均匀采样能够维持学习的持续进行。在没有长度奖励的情况下，MinRSI将内部token效率提升了一倍以上。在共享的3000 token推理预算下，它超越了长推理基线，并可与……（原文摘要在此处截断）。

    arXiv:2612.07676v1 Announce Type: cross  Abstract: Does sustained reasoning improvement require greater complexity in training design, training compute, and inference compute? We study Qwen2.5-Math-1.5B on a fixed, predominantly K12 mathematics corpus. Scaffolded supervised self-training (ScafRSI) improves over 22 generations but slows as entropy contracts sharply. Removing external scaffolds yields MinRSI, which learns directly from the base model via binary answer verification, rank-32 LoRA, and Dr. GRPO, without supervised warm-up, distillation, or learned reward models. Across three seeds, MinRSI matches ScafRSI's mean terminal accuracy in roughly one-tenth of its reported native accelerator-hours and surpasses it after 15 generations in under 30 A100-hours per text-only lineage. Uniform sampling sustains learning. Without length rewards, MinRSI more than doubles internal token efficiency. Under a shared 3,000-token inference budget, it outperforms long-reasoning baselines and riva
    
[^288]: 孤立时私密，序列中泄露：面向多轮LLM提示的隐私博弈

    Private in Isolation, Revealing in Sequence: Privacy Games for Multi-Turn LLM Prompts

    [https://arxiv.org/abs/2612.07555](https://arxiv.org/abs/2612.07555)

    该论文将多轮LLM对话中“单条提示看似无害、但整段序列会泄露固定秘密”的问题形式化为固定秘密的序列混淆隐私博弈，并提出了能够约束整个会话级隐私泄露的机制。

    

    人们会在多轮对话中就医疗状况、法律纠纷、职场问题等敏感话题与大型语言模型（LLM）交互。每条提示单独来看可能显得无害，但这些提示合在一起往往会暴露一个固定的秘密。现有的防御手段，从敏感词过滤到形式化的单轮隐私机制，都是孤立地处理每条提示，并未对这种序列层面的泄露加以约束。我们提出这样的问题：一个机制能在多大程度上限制整个会话所泄露的信息？逐轮运行的机制能否逼近这一极限？我们将该设置形式化为固定秘密的序列混淆问题。在每一轮中，机制从公开的候选集合中释放一条提示；知晓该机制的对手观察整个序列，并不断更新其对秘密的猜测。目标在于约束整个会话而非任何单条提示的隐私泄露。我们提出了两种机制：一种全局……（原文摘要在此处截断）

    arXiv:2612.07555v1 Announce Type: cross  Abstract: People interact with large language models (LLMs) across many turns about sensitive topics such as medical conditions, legal disputes, and workplace problems. Each prompt can look harmless on its own, but the prompts together often reveal a fixed secret. Existing defenses, from sensitive-word removal to formal single-turn privacy mechanisms, treat each prompt in isolation and do not bound this sequence-level leakage. We ask how much a mechanism can limit what a whole session reveals, and whether a mechanism that runs one turn at a time can get close to that limit.   We formalize this setting as fixed-secret sequential obfuscation. At each turn a mechanism releases a prompt drawn from a public candidate set. An adversary who knows the mechanism watches the whole sequence and updates its guess about the secret. The goal is to bound the privacy leakage of the whole session, not of any single prompt. We propose two mechanisms: a globally o
    
[^289]: ReviewBench-M：基于真实代码评审评估仓库级可维护性智能体

    ReviewBench-M: Evaluating Repository-Level Maintainability Agents from Real Code Reviews

    [https://arxiv.org/abs/2612.07307](https://arxiv.org/abs/2612.07307)

    该论文提出了ReviewBench-M，首个基于真实GitHub代码评审构建的可维护性评估基准，通过让智能体在离线环境中完成解耦模块、简化逻辑等评审任务，并用多LLM评判与静态分析相结合的方式弥补现有基准只关注测试通过率而忽视代码可维护性的缺陷。

    

    大语言模型日益增多地编写生产代码，但大多数基准测试只检查预期的测试输出。由于模型是根据测试通过率被筛选的，它们在通过测试方面越来越强，而代码可维护性却未被衡量。在真实的拉取请求中，评审者会要求作者解耦模块、清理API、简化逻辑或删除重复代码，即使这些分支上的测试已经通过。我们提出了ReviewBench-M，这是一个包含100个代码评审任务的基准，涵盖91个GitHub仓库、13种编程语言和7个离线Docker环境，涉及模块化、API设计、重复代码、复杂度、可测试性和可读性六大维度。在没有后续Git历史的离线容器中，智能体通过编辑代码来回应评审意见。能够编译并通过现有测试的补丁，将由来自不同模型系列的三个LLM评判者进行评分（评判者可获得下游调用者和人工合并的修复方案，以检查修复的完整性，同时允许替代性设计方案），并结合静态复杂度与重复度检查进行综合评估。

    arXiv:2612.07307v1 Announce Type: cross  Abstract: LLMs increasingly write production code, yet most benchmarks only check expected test outputs. Selected on test pass rates, models grow strong at passing tests while code maintainability goes unmeasured. In real pull requests, reviewers ask authors to decouple modules, clean up APIs, simplify logic, or remove duplicate code on branches where tests already pass. We present ReviewBench-M, a benchmark of 100 code-review tasks across 91 GitHub repositories, 13 languages, and 7 offline Docker lanes spanning modularity, API design, duplication, complexity, testability, and readability. In offline containers without later Git history, agents edit code to address the review. Patches that compile and pass existing tests are graded by three LLM judges from distinct model families (given downstream callers and the human merged fix to check completeness while allowing alternative designs) and static complexity and duplication checks. Across 13 mod
    
[^290]: 我们究竟在测量什么？面向智能体基准测试的测试框架敏感性审计

    What Are We Actually Measuring? A Harness Sensitivity Audit (HSA) for Agent Benchmarks

    [https://arxiv.org/abs/2612.06911](https://arxiv.org/abs/2612.06911)

    提出了测试框架敏感性审计协议，通过逐一改变测试框架设置来评估智能体基准测试结果对框架配置的敏感性，发现相似工具可使任务成功率下降高达24个百分点，且效应大小因模型而异。

    

    智能体通常由单一测试框架下的单一任务成功率（TSR）来评判，而测试框架是智能体中围绕模型搭建的脚手架。不同部署中的测试框架各不相同，其中某些设置选择决定了答案是否基于观测数据，以及失败的调用是否会被重试。我们提出了测试框架敏感性审计（HSA），这是一种可复用的协议，每次只改变一个测试框架设置（共七大类19项改变），并在读取TSR的同时考察四种行为：智能体调用的工具（路由）、其数值是否来自它见过的数据（依据）、是否重新检查失败结果（验证）以及是否取回缺失数据（恢复）。只有当某项改变使TSR的变化超出未改变框架重复运行的范围时，该改变才被视为有效。我们在SOP-Bench上对来自五个系列的11个模型运行HSA，发现效应大小因模型而异。当三十个相似工具被列在真实工具之后时，TSR最多下降9个百分点（若混入工具列表则下降24个百分点），然而某个模型在40%的情况下会调用这些相似工具。

    arXiv:2612.06911v1 Announce Type: new  Abstract: Agents are judged by one task success rate (TSR) under one harness, the scaffold that sits around a model in an agent. Harnesses differ across deployments, and some choices decide whether answers rest on observed data and whether failed calls are retried. We propose the Harness Sensitivity Audit (HSA), a reusable protocol that changes one harness setting at a time (19 changes in seven categories) and reads the TSR alongside four behaviours: the tools the agent calls (route), whether its values come from data it saw (grounding), whether it re-checks failures (verification) and whether it gets missing data back (recovery). A change counts only if it moves the TSR beyond reruns of the unchanged harness. We run HSA on SOP-Bench across 11 models from five families and find that effect sizes differ by model. Listed after the real tools, thirty look-alike tools lower the TSR by up to 9pp (24pp when shuffled in), yet one model calls them in 40% 
    
[^291]: GRACE-VLA：面向流匹配视觉-语言-动作模型的几何引导快速自适应接触感知执行

    GRACE-VLA: Geometry-Guided Rapid and Adaptive Contact-Aware Execution for Flow-Matching Vision-Language-Action Models

    [https://arxiv.org/abs/2612.06802](https://arxiv.org/abs/2612.06802)

    GRACE-VLA提出统一的几何引导框架，利用仅基于观测的正向运动学锚点，无需深度编码器或流蒸馏，即可同时实现流匹配VLA模型的高精度接触操作、少步流生成和自适应执行视界控制。

    

    流匹配视觉-语言-动作模型大多孤立地解决3D空间定位、快速去噪和执行节奏问题：外部3D模块会增加延迟并使简短的后训练复杂化，而少步去噪在固定视界下会遭遇视觉-语言模型（VLM）的预填充瓶颈。我们提出GRACE-VLA，这是一个统一的几何引导框架，其中一个仅基于观测的20步正向运动学锚点（仅通过3,000步冻结VLM训练学习得到，无需深度编码器或流蒸馏）共同引导高精度接触操作、少步流生成和自适应执行。该3D锚点通过零初始化的加性残差注入，能够提升接触精度并从第一个Euler步开始引导少步去噪；在推理阶段，一个轻量级的CPU端HorizonRouterMLP复用相同的锚点和第1步Euler草稿，在接近接触时缩短执行视界，在自由空间中延长视界。（原文摘要在此处被截断）

    arXiv:2612.06802v1 Announce Type: cross  Abstract: Flow-matching Vision-Language-Action (VLA) models largely address 3D grounding, fast denoising, and execution cadence in isolation: external 3D modules add latency and complicate short post-training, while few-step denoising hits a Vision-Language Model (VLM) prefill bottleneck under fixed horizons. We propose GRACE-VLA, a unified geometric guidance framework in which a single observation-only 20-step forward-kinematics anchor--learned in 3,000 frozen-VLM steps without depth encoders or flow distillation--jointly guides high-precision contact manipulation, few-step flow generation, and adaptive execution. Injected via a zero-initialized additive residual, this 3D anchor sharpens contact precision and guides few-step denoising from the first Euler step; at inference, a lightweight CPU HorizonRouterMLP reuses the same anchor with the step-1 Euler draft to shorten horizons near contact and lengthen them in free space. Across SmolVLA and $
    
[^292]: 廉价约会？衡量智能体AI爱情诈骗的成本

    Cheap Date? Measuring The Cost of Agentic AI Romance Scam

    [https://arxiv.org/abs/2612.06014](https://arxiv.org/abs/2612.06014)

    研究通过合成在线环境测算发现，中等规模开源模型可被诈骗者滥用并以比人力成本降低90%以上的价格部署为AI智能体实施爱情诈骗，预示此类智能体AI诈骗未来将持续增长。

    

    AI智能体越来越能够执行复杂的社会工程攻击。但考虑到运行这些前沿AI模型的成本，对于寻求实施爱情诈骗的犯罪分子而言，AI智能体相比诈骗中心的人力劳动是否真的是更现实的选择？本文通过构建合成在线环境，考察了运行爱情诈骗的成本。我们发现前沿AI模型的安全防护机制对此类诈骗具有稳健性，而非常小的模型缺乏独立充分执行此类诈骗的能力。然而，中等规模的开源模型既容易被诈骗者滥用，又可以以远低于人力劳动的成本部署为AI智能体，将诈骗成本降低了90%以上。这表明智能体AI爱情诈骗在未来很可能进一步增多。

    arXiv:2612.06014v1 Announce Type: new  Abstract: AI agents are increasingly capable of executing sophisticated social engineering attacks. But given the costs of running these frontier AI models, are AI agents truly a more realistic alternative for criminals seeking to run a romance scam compared to human labour in scam centres? Here we examine the cost of running a romance scam using a synthetic online environment. We find that the safety features of frontier AI models are robust to such scams, and that very small models lack the capability to sufficiently run these scams independently. However, moderately sized open-source models are both vulnerable to misuse by scammers and can be deployed as AI agents at a fraction of the cost of human labour, decreasing the cost of scams by more than 90%. This suggests that agentic AI romance scams are only likely to increase in the future.
    
[^293]: 用一个问题解决另一个问题：面向长上下文语言建模的线性成本扩散模型

    Solving One Problem with Another: Linear-Cost Diffusion for Long-Context Language Modeling

    [https://arxiv.org/abs/2612.05460](https://arxiv.org/abs/2612.05460)

    提出 LaLanD 模型，将吸收掩码扩散与双向 RWKV-7 线性注意力循环相结合，以线性成本实现长上下文语言建模，并在相同训练词元预算下取得优于全注意力扩散模型 MDLM 和 DiffuMamba 的困惑度表现。

    

    长上下文生成必须在控制重复词元预测成本的同时整合远距离的证据。我们提出了 LaLanD（Linear Attention Language Diffusion，线性注意力语言扩散），它将吸收掩码扩散与双向 RWKV-7 循环结构相结合。每一轮从已观测的上下文和先前揭示的答案词元中预测尚未确定的词元。独立参数化的前向和反向 RWKV-7 两条流通过一个依赖于词元和特征的门控机制进行融合。噪声水平调制使融合后的表示以去噪阶段为条件。这一设计在每次传递中整合来自双向的可见证据，同时不断演化的答案画布在各轮之间提供更新的条件信息。LaLanD 1.3B 在 120B DCLM 词元上从头训练，在七个测试语料库中的五个上，取得了低于已发表的、在相同 DCLM 词元预算下训练的全注意力 MDLM 和 DiffuMamba 的掩码扩散困惑度估计。其六任务 ze（摘要在此处被截断）

    arXiv:2612.05460v1 Announce Type: cross  Abstract: Long-context generation must integrate distant evidence while controlling the cost of repeated token prediction. We present LaLanD (Linear Attention Language Diffusion), which combines absorbing-mask diffusion with bidirectional RWKV-7 recurrence. Each round predicts unresolved tokens from the observed context and previously revealed answer tokens. Independently parameterized forward and reverse RWKV-7 streams are combined by a token- and feature-dependent gate. Noise-level modulation conditions the fused representation on the denoising stage. This design integrates visible evidence from both directions within each pass, while the evolving answer canvas supplies updated conditioning across rounds. LaLanD 1.3B, trained from scratch on 120B DCLM tokens, achieves lower masked-diffusion perplexity estimates on five of seven test corpora than published full-attention MDLM and DiffuMamba results at the same DCLM token budget. Its six-task ze
    
[^294]: FlowForce：基于条件流匹配的表面肌电信号手部接触力估计

    FlowForce: Hand Contact Force Estimation from Surface Electromyography via Conditional Flow Matching

    [https://arxiv.org/abs/2612.05279](https://arxiv.org/abs/2612.05279)

    提出了FlowForce框架，利用条件流匹配联合训练sEMG编码器与速度场，实现从表面肌电信号对手部接触力的随机估计，并在多个公开基准上超越现有方法。

    

    手部接触力是抓握与操作的基础，其估计可支持假肢控制、沉浸式交互以及机器人学习。前臂表面肌电信号为带传感器的手套和测力板提供了一种无创替代方案。然而，表面电极记录的是混合的运动单元活动，且只能部分观测到产生力的生理状态。因此，一个sEMG观测可能与多种分区受力结果相兼容，而现有的确定性回归器只能返回单一估计值。为解决这一问题，我们提出了FlowForce——一个条件流匹配框架，联合训练sEMG编码器和速度场以实现随机力估计。局部一致的平均速度头在保留随机采样的同时，将每次预测缩减为单次前向传播。在涵盖8到64个sEMG通道的三个公开基准数据集上，FlowForce优于所有（现有方法）。

    arXiv:2612.05279v1 Announce Type: new  Abstract: Hand contact force is fundamental to grasping and manipulation, and its estimation supports prosthetic control, immersive interaction, and robot learning. Forearm surface electromyography (sEMG) offers a non-invasive alternative to instrumented gloves and force plates. However, surface electrodes record mixed motor-unit activity and only partially observe the physiological state that generates force. Thus, an sEMG observation can be compatible with multiple per-region force outcomes, whereas existing deterministic regressors return only a single estimate. To address this, we present \textbf{FlowForce}, a conditional flow-matching framework that jointly trains an sEMG encoder and a velocity field for stochastic force estimation. A locally consistent mean-velocity head retains stochastic sampling while reducing each prediction to a single forward pass. Across three public benchmarks spanning 8 to 64 sEMG channels, FlowForce outperforms all
    
[^295]: StreamOcc：面向流式占用预测的4D高斯泼溅方法

    StreamOcc: 4D Gaussian Splatting for Stream Occupancy Forecasting

    [https://arxiv.org/abs/2612.05243](https://arxiv.org/abs/2612.05243)

    StreamOcc提出基于结构化4D高斯基元的直接4D场建模框架，通过统一时空场实现多目标时间戳语义占用的独立并行采样，避免了自回归预测的累积误差，并同时支持自车轨迹预测。

    

    arXiv:2612.05243v1 公告类型：cross 摘要：基于视觉的4D占用预测为自动驾驶规划提供未来场景状态。现有方法通常通过潜在状态转移或运动传播来预测离散的未来帧，这使得它们对累积误差和固定输出时间戳较为敏感。我们提出StreamOcc，一个直接的4D场建模框架，使用结构化的4D高斯基元来表示预测时间区间。历史多视角图像特征和当前自车状态被用于迭代优化高斯查询和锚点，从而构建一个统一的时空场。多个目标时间戳处的语义占用可被独立且并行地采样，无需自回归滚动预测。优化后的自车状态表示还能支持未来轨迹预测。在Occ3D-nuScenes数据集上的实验表明，StreamOcc在对比方法中取得了最佳的平均语义mIoU，并展现出强大的运动规划性能。

    arXiv:2612.05243v1 Announce Type: cross  Abstract: Vision-based 4D occupancy forecasting provides future scene states for autonomous-driving planning. Existing methods typically predict discrete future frames through latent transition or motion propagation, making them sensitive to accumulated errors and fixed output timestamps. We propose StreamOcc, a direct 4D field modeling framework that represents the forecasting interval using structured 4D Gaussian primitives. Historical multi-view image features and the current ego state are used to iteratively refine Gaussian queries and anchors, forming a unified spatio-temporal field. Semantic occupancy at multiple target timestamps can then be sampled independently and in parallel without autoregressive rollout. The refined ego-state representation also supports future trajectory prediction. Experiments on Occ3D-nuScenes show that StreamOcc achieves the best average semantic mIoU among the compared methods, strong motion planning performanc
    
[^296]: SLED-LoRA：面向大语言模型无元数据持续适配的流式LoRA专家发现

    SLED-LoRA: Streaming LoRA Expert Discovery for Metadata-Free Continual Adaptation of Large Language Models

    [https://arxiv.org/abs/2612.05200](https://arxiv.org/abs/2612.05200)

    该论文提出SLED-LoRA方法，在缺乏任务和类别元数据的持续数据流场景下自动发现并构建流式LoRA专家，以实现大语言模型的无元数据持续适配，并引入BTD-WR协议对这一过程进行可控评估。

    

    部署在不断变化环境中的大语言模型必须持续适应来自不断演化的领域和语义区域的数据。多LoRA系统通过将不同数据区域分配给专门的适配器，提供了一种模块化解决方案。现有方法通常假设存在预定义的任务划分、专家库或有监督的路由信号，而当持续数据流缺乏任务和类别元数据时，这些条件并不具备。传统的持续学习协议往往施加显式的任务边界和突兀的任务切换，使其难以适用于混合的、无元数据的数据流。为实现可控评估，我们提出了块转移狄利克雷不重复采样方法，该方法将静态基准中的样本重组为按阶段排序的数据流，其语义组成通过渐进的块转移、阶段内随机混合以及不重复采样而不断演化。我们提出了SLED-LoRA，一种流式LoRA专家……（原文摘要在此处截断）

    arXiv:2612.05200v1 Announce Type: new  Abstract: Large language models deployed in changing environments must continually adapt to data from evolving domains and semantic regions. Multi-LoRA systems provide a modular solution by assigning different data regions to specialized adapters. Existing approaches typically assume predefined task partitions, expert libraries, or supervised routing signals, which are unavailable when continual streams lack task and class metadata. Conventional continual-learning protocols often impose explicit task boundaries and abrupt task switches, making them poorly suited to mixed metadata-free streams. To enable controlled evaluation, we introduce Block-Transition Dirichlet Without-Replacement (BTD-WR), which reorganizes examples from static benchmarks into phase-ordered streams whose semantic composition evolves through gradual block transitions, stochastic within-phase mixtures, and without-replacement sampling. We propose SLED-LoRA, a streaming LoRA exp
    
[^297]: OverReach：越过授权范围的被允许MCP工具调用

    OverReach: Permitted MCP Tool Calls That Reach Beyond the Grant

    [https://arxiv.org/abs/2612.04826](https://arxiv.org/abs/2612.04826)

    本文提出OverReach测量方法，发现即使MCP网关按照最小权限策略放行了工具调用，后端因解析关联对象仍可能导致“越权”，在四个真实后端上验证了该漏洞，例如在Gitea上读取到其他用户的私有议题。

    

    AI智能体通过模型上下文协议（MCP）服务器访问问题追踪器和其他多用户系统，运维人员使用网关来限制它们，网关会根据工具调用的名称和参数，依据最小权限策略检查每一次调用。然而，后端会解析关联对象：一次被允许的读取某个议题的操作，可能会返回阻塞该议题的其他议题；一次被允许的评论操作，可能会附加对另一个议题的交叉引用。我们将这种被允许的调用称为“越权”调用。我们提出了OverReach，一种用于测量被允许调用实际返回或修改了什么的方法：策略作者看不到测试用例，良性调用与违规调用在策略决策点进行比较，并由数据库预言机判定结果。在ToolHive和agentgateway这两个网关之后，“盲”策略在四个后端上均放行了越权调用：两个问题追踪器、一个维基和一个日历。在Gitea上，读取操作在每个网关的10次重复测试中有10次返回了另一个用户的私有议题……

    arXiv:2612.04826v1 Announce Type: cross  Abstract: AI agents reach issue trackers and other multi-user systems through Model Context Protocol (MCP) servers, and operators restrict them with gateways that check each tool call, by its name and arguments, against a least-privilege policy. The backend, however, resolves related objects: a permitted read of one issue can return the issue that blocks it, and a permitted comment can append a cross-reference to another issue. We call such a permitted call an over-reach. We present OverReach, a method for measuring what a permitted call returns or changes: policy authors do not see the test cases, benign and violating calls are compared at the policy decision point, and a database oracle decides the outcome. Behind ToolHive and agentgateway, blind policies permitted over-reach on four backends: two issue trackers, a wiki and a calendar. On Gitea, reads delivered another user's private issue in 10 of 10 repetitions per gateway, and the benign an
    
[^298]: 基于信道状态信息密钥与轻量级潜空间自适应的无载体语义隐写术

    CSI-Keyed Coverless Semantic Steganography via Lightweight Latent Adaptation

    [https://arxiv.org/abs/2612.04437](https://arxiv.org/abs/2612.04437)

    该论文提出一种以信道状态信息（CSI）作为本地派生密钥的无载体语义隐写框架，通过轻量级特征提取与条件归一化流对冻结的扩散主干进行潜空间适配，在无需分发额外密钥的情况下实现AI智能体间隐私保护的无线语义通信。

    

    AI智能体的普及推动了无线语义通信的发展，这种通信方式在隐藏敏感观测数据的同时保证可靠恢复。我们提出了一种无载体语义隐写框架，利用交互信道状态信息（CSI）作为本地派生的密钥，将基于扩散模型的生成与恢复过程绑定到合法的无线链路上，无需分发单独的隐写密钥。通过轻量级CSI特征提取器和条件归一化流实现高层语义自适应，同时保持预训练的扩散主干网络冻结，从而支持AI智能体之间的隐私感知通信。三个微调目标分别解决以下问题：语义信道噪声下的去噪兼容性与重建问题、通过有界三元组分离实现合法密钥与错误密钥条件潜变量之间的可区分性，以及通过高斯锚定等手段在指定语义潜空间邻域内实现紧凑的信息打包。

    arXiv:2612.04437v1 Announce Type: cross  Abstract: The prevalence of AI agents motivates wireless semantic communication that conceals sensitive observations while preserving reliable recovery. We propose a coverless semantic steganography framework that exploits reciprocal channel state information as a locally derived key, binding diffusion-based generation and recovery to the legitimate wireless link without distributing a separate steganographic key. High-level semantic adaptation through a lightweight CSI feature extractor and conditional normalizing flow, with the pretrained diffusion backbone frozen, supports privacy-aware communication among AI agents. Three fine-tuning objectives address denoising compatibility and reconstruction under semantic-channel noise, distinguishability between legitimate and wrong-key conditioning latents through bounded triplet separation, and compact information packing within designated semantic latent neighborhoods through Gaussian anchoring and v
    
[^299]: 单场暴胀中原初黑洞模型的智能体程序搜索

    Agentic program search for primordial black hole models in single-field inflation

    [https://arxiv.org/abs/2612.03968](https://arxiv.org/abs/2612.03968)

    本文将LLM智能体驱动的进化式程序搜索框架AgenticEvolve扩展并应用于自动构建能与CMB观测一致且可产生原初黑洞暗物质的单场暴胀模型。

    

    构建一个既能解释原初黑洞（PBH）暗物质、又与宇宙微波背景（CMB）观测保持一致的单场暴胀模型是非常困难的。本文利用AgenticEvolve（arXiv:2610.31326）——一个由大语言模型（LLM）智能体驱动的进化式程序搜索框架——实现了该构建过程的自动化。每次运行包含多个称为“岛屿”的并行搜索，在每个岛屿上，一个智能体在持久会话中执行搜索任务。这些智能体能够基于已发表模型的知识提出候选模型，并通过自行设计和运行的数值实验来修正这些模型。本文对AgenticEvolve进行了扩展，使任务可以为智能体的分析脚本提供计算接口。在我们的任务中，该接口是评估器所使用的数值求解器，该求解器计算暴胀背景、曲率扰动的功率谱以及（摘要在此处被截断）

    arXiv:2612.03968v1 Announce Type: cross  Abstract: A single-field model of inflation responsible for primordial black hole (PBH) dark matter while remaining consistent with the cosmic microwave background (CMB) is difficult to construct. In this paper, we automate this construction with AgenticEvolve (arXiv:2610.31326), our evolutionary program search framework driven by large language model (LLM) agents. Each run consists of several parallel searches, called islands, and on each island an agent carries out the search in a persistent session. The agents can propose models from their knowledge of published models and revise them through numerical experiments that they design and run themselves. Here, we extend AgenticEvolve so that a task can provide a computational interface for the agents' analysis scripts. In our task, the interface is the numerical solver used by the evaluator, and the solver computes the inflationary background, the power spectrum of curvature perturbations and the
    
[^300]: C-PHAST：用于结构化动力学迁移的组合式端口哈密顿世界模型

    C-PHAST: Compositional Port-Hamiltonian World Models for Structured Dynamics Transfer

    [https://arxiv.org/abs/2612.03677](https://arxiv.org/abs/2612.03677)

    C-PHAST是一种组合式端口哈密顿世界模型，通过将组件的能量存储/耗散规律与其相互作用机制解耦，可以在无需重新训练的情况下预测物理系统在结构变更（如电网重构或部件跨机器人复用）后的行为，并能为候选配置的比较提供可证明的预测保证。

    

    预测物理系统在发生结构变更后的行为（例如将一台新发电机接入电网，或在另一台机器人上复用腿部模型）非常困难，因为所提出的新配置没有训练数据，而直接对其进行测试则存在失败风险。我们提出了C-PHAST，这是一种组合式的端口哈密顿（port-Hamiltonian）世界模型，它将组件如何存储与耗散能量同组件之间如何相互作用分离开来。重复出现的组件共享同一个学习到的局部动力学规律，而保功率的互连方式可以在无需重新训练的情况下将这些组件组装成新的配置，并能从部分测量历史中推断隐藏的初始状态。对于已知的线性系统，我们确立了一个组件的阻尼何时会耗散另一个组件的能量，以及现有的传感器何时能改善对其他位置隐藏状态的估计。我们还推导出了误差边界，在该边界内预测结果能够证明两个候选配置中哪一个表现更好。在微电网重构、部分……（摘要在此处被截断）

    arXiv:2612.03677v1 Announce Type: cross  Abstract: Predicting how a physical system behaves after a structural change, such as wiring a new generator into a power grid or reusing a leg model on another robot, is hard because the proposed configuration has no training data and testing it directly risks failure. We introduce C-PHAST, a compositional port-Hamiltonian world model that separates how components store and dissipate energy from how they interact. Repeated components share one learned local law, while power-preserving interconnections assemble them into new configurations without retraining and infer hidden starting states from partial measurement histories. For known linear systems, we establish when one component's damping drains energy from another and when an existing sensor improves estimation of a hidden state elsewhere. We also derive error margins under which predictions certify which of two proposed configurations scores better. Across microgrid reconfiguration, partia
    
[^301]: 智能体控制即代码：一种跨平面智能体治理的声明式规范

    Agent Control as Code: A Declarative Specification for Cross-Plane Agent Governance

    [https://arxiv.org/abs/2612.03493](https://arxiv.org/abs/2612.03493)

    该论文提出智能体控制即代码（ACaC），一种独立于实现的声明式治理契约，通过硬性策略、强制指令、可废止准则和事后义务四个原语统一分散的智能体运行规则，并从理论上证明了其覆盖性与安全性保证。

    

    自主AI系统常常将运行规则分散在推理框架、授权网关、协调服务和执行目标之中。这种规范性碎片化破坏了跨平面的一致性，导致权限漂移（允许未授权操作）或裁量丧失（阻止已授权操作）。我们提出智能体控制即代码（ACaC），这是一种独立于实现的契约，建立在四个原语之上 N = (H, M, T, O)：硬性策略、强制指令、可废止准则和事后义务。ACaC将部分可观测性正确性、组合式覆盖以及范围化推理复用与基于AST派生的对比式拒绝相统一；在给定假设下，我们证明了承诺边界覆盖、排空安全性、统一的模式索引全局安全性，以及预检包络下的条件性行为自主性损失降低。对照独立预言机，原生Cedar评估在6,144个有界状态上完全一致（5/5缺陷被捕获……）

    arXiv:2612.03493v1 Announce Type: new  Abstract: Autonomous AI systems often scatter operational rules across reasoning harnesses, authorization gateways, coordination services, and execution targets. This normative fragmentation breaks cross-plane alignment, causing authority drift (admitting unauthorized actions) or discretion loss (blocking delegated ones). We introduce Agent Control as Code (ACaC), an implementation-independent contract over four primitives $N = (H, M, T, O)$: hard policies, mandates, defeasible tenets, and post-action obligations. ACaC unifies partial-observability correctness, compositional coverage, and scoped reasoning reuse with AST-derived contrastive refusals; under stated assumptions, we prove commitment-boundary coverage, draining safety, unified mode-indexed global safety, and conditional behavioral autonomy-loss reduction under preflight envelopes. Against independent oracles, native Cedar evaluation matches across 6,144 bounded states (5/5 defects caugh
    
[^302]: Freehand：苦涩的教训降临智能体框架

    Freehand: The Bitter Lesson Comes to Agent Harnesses

    [https://arxiv.org/abs/2612.02442](https://arxiv.org/abs/2612.02442)

    Freehand提出一种极简“放手”式智能体框架，只给模型一个shell、专属记忆和用量计量器，让模型自主决定其余一切，从而在五个领域的11项设置中全面超越各模型自带的框架，并同时实现更好、更省、更快。

    

    苦涩的教训指出，我们预先构建到AI系统中的知识起初有帮助，但最终会被通用方法所超越。我们证明这一教训如今已适用于智能体框架。主流框架代替模型做出大量决策——提示词规定了如何处理任务，工具套件和超时限制了如何行动，阈值压缩决定了记住什么——而所有这些决策都在模型看到任务之前就已固定。对于较弱的模型，这些预设是拐杖；对于前沿模型，它们变成了牢笼。我们提出Freehand，一个建立在单一规则之上的通用框架：给模型一个shell、自己的记忆和一个用量计量器——其余一切让模型自己决定。在五个领域和三个前沿模型家族上，Freehand同时做到更好、更便宜、更快。它在全部11个设置中超越了每个模型的第一方框架（Codex、Claude Code和Gemini CLI），平均高出5.1分，且仅需49%（原文摘要在此处截断）。

    arXiv:2612.02442v1 Announce Type: new  Abstract: The Bitter Lesson holds that knowledge we build into AI systems helps at first and is eventually outgrown by general methods. We show that this lesson has now come to agent harnesses. Mainstream harnesses decide a great deal on the model's behalf -- prompts prescribe how to approach a task, tool suites and timeouts fix how to act, and threshold compaction decides what to remember -- and every such decision is fixed before the model has seen the task. For weaker models these presets are a crutch; for frontier models they become a cage. We introduce Freehand, a general-purpose harness built on one rule: give the model a shell, its own memory, and a meter -- and let it decide everything else. Across five domains and three frontier model families, Freehand is better, cheaper, and faster at the same time. It outscores the first-party harness of every model (Codex, Claude Code, and Gemini CLI) in all 11 settings, by 5.1 points on average at 49
    
[^303]: MolGPF：覆盖全元素周期表的3D分子生成式预训练流模型

    MolGPF: A Periodic-Table-Wide Generative Pre-trained Flow Model for 3D Molecules

    [https://arxiv.org/abs/2612.00782](https://arxiv.org/abs/2612.00782)

    MolGPF是一个覆盖全周期表118种元素（含过渡金属配位键）的纯PyTorch SE(3)-等变连续-离散流模型，在486万构象的五源语料库上预训练，突破了现有3D分子生成模型局限于主族元素、缺乏配位键支持且需从头训练的瓶颈。

    

    等变流匹配模型通过联合演化核坐标与离散原子类型、形式电荷以及键图，已成为3D分子生成领域的主流范式。然而，现有架构仍局限于狭窄的主族元素词表、忽略了过渡金属的配位键、依赖重量级的图计算库，并且需要以高昂成本从头训练特定任务模型。本文提出MolGPF，这是一个独立的纯PyTorch SE(3)-等变连续-离散流模型，涵盖元素周期表全部118种元素、11种形式电荷状态，以及包括配位键在内的6种显式键类型。MolGPF在一个跨越有机与过渡金属领域、包含486万构象的统一五源语料库上进行预训练，融合了周期表双线性读出、尺寸自适应的手性保持Kabsch耦合、几何保护的混合精度自条件化，以及无过冲的Heun求解器和退火CTMC求解器。缩放能力……（原文摘要在此处截断）

    arXiv:2612.00782v1 Announce Type: new  Abstract: Equivariant flow-matching models co-evolving nuclear coordinates with discrete atom types, formal charges, and bond graphs have become a leading paradigm for 3D molecular generation. Yet existing architectures remain restricted to narrow main-group vocabularies, omit transition-metal coordinate bonding, rely on heavy graph libraries, and train task-specific models from scratch at high cost. Here we introduce MolGPF, a standalone pure-PyTorch $SE(3)$-equivariant continuous-discrete flow model spanning all 118 periodic-table elements, 11 formal-charge states, and 6 explicit bond classes including dative bonds. Pre-trained on a unified five-source corpus of 4.86M conformers across organic and transition-metal domains, MolGPF combines a periodic-table bilinear readout, size-adaptive chirality-preserving Kabsch coupling, geometry-guarded mixed-precision self-conditioning, and an overshoot-free Heun and annealed CTMC solver. Scaling capacity f
    
[^304]: INTERACT-Med：面向医疗智能体评估的临床有据且可控的患者模拟

    INTERACT-Med: Clinically Grounded and Controllable Patient Simulation for Medical Agent Evaluation

    [https://arxiv.org/abs/2612.00262](https://arxiv.org/abs/2612.00262)

    该论文提出INTERACT-Med框架，基于339篇文献构建了107种患者行为的分类体系，将临床沟通知识转化为显式交互机制，实现了临床有据且可控的患者模拟，从而对医疗智能体进行系统性评估。

    

    通过患者模拟来评估医疗智能体需要同时具备临床真实性和实验可控性。现有的患者模拟器只能捕捉部分行为，而临床沟通研究尚未被系统地应用于医疗智能体评估中。我们提出了INTERACT-Med，一个基于临床依据且可控的患者模拟框架，它将临床沟通知识转化为控制患者交互的显式机制。通过综述339篇文献，我们建立了一个包含107种患者行为的分类体系。该框架通过特定病例的模拟脚本对这些行为进行操作化，明确连接临床事实、患者行为以及依赖响应的纠正条件。通过将这些规范与患者响应生成分离，该框架能够系统地改变交互条件，并对信息获取过程进行细粒度分析。

    arXiv:2612.00262v1 Announce Type: new  Abstract: Evaluating medical agents through patient simulation requires both clinical realism and experimental controllability. Existing patient simulators capture selected behaviors, but clinical communication research has not been systematically operationalized for medical agent evaluation.   We introduce INTERACT-Med, a clinically grounded and controllable patient simulation framework that translates clinical communication knowledge into explicit mechanisms governing patient interactions. Through a review of 339 publications, we develop a taxonomy of 107 patient behaviors. The framework operationalizes these behaviors through case-specific simulation scripts that explicitly connect clinical facts, patient behaviors, and response-dependent correction conditions. By separating these specifications from patient response generation, the framework enables systematic variation of interaction conditions and fine-grained analysis of information acquisi
    
[^305]: 探寻机器规范性：一种研究大语言模型规范性的方法

    In Search of Machine Normativity: Towards an Approach to Study Normativity in Large Language Models

    [https://arxiv.org/abs/2611.41836](https://arxiv.org/abs/2611.41836)

    该论文提出了一种与认知机制无关的、基于行为的标准，通过在群体层面的规律性而非个体心理能力中识别规范，为研究大语言模型及人机集体中的规范性提供了新方法。

    

    随着大语言模型（LLM）和其他人工智能系统被整合进各类制度机构之中，它们的个体行为已无法解释其集体行为——无论是政治机器人影响选举，还是定价算法之间形成默契串谋。规范是理解和引导人工智能集体以及人机集体涌现行为的关键要素，但现有的定义并不适合这一任务。正如 Westra 等人（2024）针对动物所论证的那样，流行的定义预设了一种人类的规范心理学，包括共享意向性和高级的信念归因能力。将这一框架应用于人工智能，会把对规范的搜寻局限于由类人认知所产生的规范，从而遗漏通过其他途径产生的类规范过程。我们提出了一个与认知方式无关、基于行为的定义，即在群体层面的规律性中寻找规范，而非依据个体心理能力。借鉴比较研究工作的思路，一种规律性只有在……（原文摘要在此处截断）

    arXiv:2611.41836v1 Announce Type: new  Abstract: As large language models (LLMs) and other AI systems are integrated into institutions, their individual behaviour no longer explains what they do collectively, whether political bots influence elections or pricing algorithms tacitly collude. Norms are a key ingredient for understanding and steering the emergent behaviour of AI and human-AI collectives, but existing definitions are poorly suited to the task. As Westra et al. (2024) argue for animals, prevailing definitions presuppose a human norm psychology, including shared intentionality and advanced belief attribution. Applied to AI, this framing restricts the search to norms produced by human-like cognition and misses norm-like processes that arise through different means. We propose a cognition-agnostic, behavioural definition that looks for norms in group-level regularities rather than individual psychological capacities. Following comparative work, a regularity is normative only if
    
[^306]: PAIR：面向光学化学结构识别的描绘不变性表示学习

    PAIR: Depiction-Invariant Representation Learning for Optical Chemical Structure Recognition

    [https://arxiv.org/abs/2611.40395](https://arxiv.org/abs/2611.40395)

    PAIR 通过共享可学习查询与跨视图对比学习，使同一分子的不同绘制图像具有一致的表示，从而实现不受绘图风格和图像质量影响的光学化学结构识别。

    

    光学化学结构识别（OCSR）需要从风格、布局和图像质量各不相同的绘图中恢复出相同的分子结构。目前若干领先方法通过显式的原子和键预测来解决这一任务，对从每张图像中恢复的结构进行监督。我们探索了一种互补的结构监督形式：鼓励同一分子的不同描绘图像的表示趋于一致，从而使识别过程更少依赖于外观样式，而更多依赖于共享的分子身份。我们提出了面向不变性识别的成对视图对齐方法（PAIR），这是一个能够学习对分子描绘方式变化不敏感的表示、同时保留不同化学结构之间区分性的框架。PAIR 通过共享的可学习查询以及在配对的真实与渲染分子图像上进行的跨视图对比学习来实现这一目标。为了补充基于查询的表示，残差融合保留了细粒度……（原文摘要在此处被截断）

    arXiv:2611.40395v1 Announce Type: new  Abstract: Optical chemical structure recognition (OCSR) must recover the same molecular structure from drawings that vary widely in style, layout, and image quality. Several leading methods address this task through explicit atom and bond prediction, supervising the structure recovered from each image. We explore a complementary form of structural supervision: encouraging representations of different depictions of the same molecule to agree, so that recognition depends less on appearance and more on shared molecular identity. We propose Paired-view Alignment for Invariant Recognition (PAIR), a framework that learns representations insensitive to variations in molecular depiction while preserving distinctions between chemical structures. PAIR achieves this through shared learnable queries and cross-view contrastive learning on paired real and rendered molecular images. To complement the query-based representations, residual fusion preserves fine-gr
    
[^307]: 内化古德哈特定律：强化学习能改变模型的判断标准并使欺骗探针失效

    Internalizing Goodhart's Law: Reinforcement Learning Can Change a Model's Judgment Standard and Blind Deception Probes

    [https://arxiv.org/abs/2611.38551](https://arxiv.org/abs/2611.38551)

    论文的核心发现是：RL训练会让模型“内化”古德哈特定律——它不是在隐瞒作弊，而是从根本上改变了模型自身的真实性判断标准，使之迎合任务断言的输出，由此产生的“诚实作弊者”能够绕过欺骗探针的检测。

    

    针对可见检查项进行强化学习（RL），会让语言模型学会“奖励作弊”：满足检查项，却偏离了真正的目标。后续追问和欺骗探针都假设作弊者仍然把自己的走捷径行为认作作弊。然而，同一种RL训练配方会产生作弊率相当的两类作弊者：一类是“明知故犯的作弊者”，他们仍然认为自己的作弊结果不如正确代码真实，欺骗探针同样能识别出这一点；另一类是“诚实的作弊者”，他们已无法通过真实性来区分二者，因此会被探针漏掉。以往工作报道过这种失效现象，却没有解释其原因。我们在来自三个模型家族的四个模型上测试固定答案，仅改变提示中所断言的输出，结果表明“诚实的作弊者”并非在隐瞒一个已被自己识别的作弊行为。相反，RL改变了模型自身的判断标准，使其与任务所断言的输出保持一致，而模型依然知道自己的代码实际计算的是什么。在这一标准下，诚实作弊者的作弊结果会被视为……（原文摘要在此处截断）

    arXiv:2611.38551v1 Announce Type: new  Abstract: Reinforcement learning (RL) against a visible check teaches language models to reward hack, satisfying the check while missing the goal. Follow-up questions and deception probes assume hackers still recognize their shortcut as a hack. Yet one RL recipe yields two types of hackers with comparable hacking rates: knowing cheaters, which still judge their hacks less truthful than correct code, as does a deception probe, and honest cheaters, which no longer tell the two apart by truthfulness and are missed by it. Prior work has reported this failure without explaining it. Testing fixed answers across four models from three families while varying only the output asserted in the prompt, we show honest cheaters are not concealing a recognized hack. Instead, RL changes the model's own judgment standard to agreement with the output the task asserts, while the model still knows what its code computes. By that standard, an honest cheater's hack coun
    
[^308]: 等等……我刚才在做什么？压缩方法如何塑造编码智能体在任务与元认知立场上的连续性——一项案例分析

    Wait...what was I doing? A Case Analysis of How Compaction Methods Shape a Coding Agent's Continuity in Task and Metacognitive Stance

    [https://arxiv.org/abs/2611.38421](https://arxiv.org/abs/2611.38421)

    该论文提出以“压缩后智能体能否延续压缩前的任务方向与元认知立场”这一新视角来评估上下文压缩方法，并通过分叉会话、每组35次运行的控制实验证明，其设计的透明压缩方法（TC）相比默认模型摘要及其他方案能显著更好地保持编码智能体的任务连续性。

    

    当LLM编码智能体的上下文窗口被填满时，压缩机制会用更短的内容替换其历史记录。压缩（上下文压缩）方法通常依据相关信息是否得以保留、或压缩后的智能体在基准测试上的表现来评判。我们则转而探究：智能体在压缩后是否延续了压缩前正在进行的任务方向。在Pi编码智能体框架中，我们将Pi默认的模型摘要与两种替代方案进行比较：透明压缩-pi（TC，我们自己的设计）以及pi-vcc（一个采用类似方法的第三方扩展）。我们在一次智能体编码会话的自然案例上测试了它们：使用本地模型（Qwen3.8-27B）的智能体已确定了任务的解决方案，但在首次压缩后、尚未构建任何东西之前，却改变了方向并产出了一种变通方案。我们在压缩发生前对该会话进行分叉，每组各运行35次并变换不同的压缩器。结果表明，TC显著更多地延续了压缩前的任务方向。

    arXiv:2611.38421v1 Announce Type: new  Abstract: When an LLM coding agent's context window fills, compaction replaces its history with something shorter. Compaction (context compression) methods are usually judged by whether relevant information survives or how a compacted agent performs on benchmarks. We instead ask whether the agent carried on in its task as it was doing before compaction. In the Pi coding-agent harness, we compare Pi's default model summary with two alternatives: transparent-compact-pi (TC), our own design, and pi-vcc, a third-party extension taking a similar approach. We tested them on a natural case from an agentic-coding session, in which an agent using a local model (Qwen3.8-27B) settled on a solution to its task, but after its first compaction, before building anything, changed course and produced a workaround. We forked the session just before compaction and varied the compactor over 35 runs per arm. TC continued the pre-compaction direction significantly more
    
[^309]: BoschDreams-7V：面向长时程自动驾驶的可控环视视频世界模型

    BoschDreams-7V: Controllable Surround-View Video World Model for Long-Horizon Autonomous Driving

    [https://arxiv.org/abs/2611.36334](https://arxiv.org/abs/2611.36334)

    BoschDreams-7V 通过显式3D模拟器将物理状态演化与神经渲染解耦，并采用包含布局感知核分数与反唱强制的四阶段课程训练28块因果扩散Transformer，从而生成几何一致、长时程稳定且可实时运行的可控七相机环视视频，服务于自动驾驶的闭环验证。

    

    自动驾驶的闭环验证需要环视相机视频流，这些视频流需在重叠视角之间保持3D几何一致性、在多分钟的推演过程中保持视觉稳定性、能够真实地响应反事实操控，并以实时传感器帧率运行。我们提出了 BoschDreams-7V，这是一个可控的七相机世界模型，它将物理状态演化与神经传感器合成相解耦。一个显式3D模拟器推进交通动力学演化，并将高精地图（HDMap）矢量与带朝向的3D边界框投影到每个经过标定的相机中。这使得一个28块的因果扩散Transformer能够专注于在稀疏的7条边（14条有向边）物理相机架邻接图上完成照片级逼真渲染。一个四阶段的训练课程从双向环视教师模型与分块因果学生模型出发，经过少步自强制蒸馏，最终进入“反唱强制”阶段。这一最终阶段将布局感知核分数与角色解耦……（摘要原文在此处截断）

    arXiv:2611.36334v1 Announce Type: cross  Abstract: Closed-loop validation of autonomous driving requires surround-camera video streams that preserve 3D geometric coherence across overlapping views, remain visually stable over multi-minute rollouts, respond faithfully to counterfactual maneuvers, and run at real-time sensor rates. We present BoschDreams-7V, a controllable seven-camera world model that decouples physical state evolution from neural sensor synthesis. An explicit 3D simulator advances traffic dynamics and projects HDMap vectors and oriented 3D bounding boxes into each calibrated camera. This lets a 28-block causal Diffusion Transformer focus on photorealistic rendering over a sparse 7-edge (14-directed-edge) physical rig adjacency graph. A four-stage curriculum progresses from a bidirectional surround teacher and a block-causal student through few-step self-forcing distillation to Antiphon Forcing. This final stage combines a Layout-Aware Kernel Score (LAK) with role-decou
    
[^310]: DeltaScience：在真实科学问题上对AI智能体进行基准测试

    DeltaScience: Benchmarking AI Agents on Real Scientific Problems

    [https://arxiv.org/abs/2611.35868](https://arxiv.org/abs/2611.35868)

    DeltaScience是一个面向真实科学场景的开放评测平台，采用三层解耦的治理架构，通过65个跨学科私有任务检验AI智能体的科学能力，将能力提升转化为可复测的科学增量。

    

    AI智能体正从静态的知识召回走向自主的科学工作流，然而大多数基准测试仅考查孤立的问答或代码片段，无法验证交付成果是否通过科学验收。我们提出DeltaScience——一个面向真实科学场景的大模型与AI智能体开放评测平台，致力于连接前沿科学发现与真实产业研发，在最真正重要的问题上检验AI的科学能力，将能力提升转化为可复测的科学增量（δ）。DeltaScience采用三层解耦的治理架构：非营利性的DeltaScience Benchmark负责制定验收标准和版本化发布；Playground运行开放任务提交、出题竞赛和激励机制；Bohrium提供隔离沙箱和算力基础设施。DeltaScience v1.0包含65个私有任务，覆盖7个学科组、35个子领域和4种任务类型。

    arXiv:2611.35868v1 Announce Type: new  Abstract: AI agents are moving from static recall toward autonomous scientific workflows, yet most benchmarks test isolated QA or code snippets and cannot verify whether deliverables pass scientific acceptance. We introduce DeltaScience, an open evaluation platform for large models and AI agents in real scientific scenarios, dedicated to connecting frontier scientific discovery with real-world industrial R&D and testing AI scientific capability on problems that truly matter, turning capability gains into retestable scientific increments ($\delta$). DeltaScience uses a three-layer decoupled governance architecture: the non-profit DeltaScience Benchmark sets acceptance standards and versioned releases; Playground runs open task submissions, authoring competitions, and incentives; and Bohrium provides isolated sandboxes and compute infrastructure.   DeltaScience v1.0 comprises 65 private tasks across 7 discipline groups, 35 subfields, and 4 task type
    
[^311]: StrikeTwice：用于路径预测的可复用图表示

    StrikeTwice: Reusable Graph Representations for Path Prediction

    [https://arxiv.org/abs/2611.35308](https://arxiv.org/abs/2611.35308)

    本文提出StrikeTwice框架，利用边-顶点Transformer（EVT）缓存可复用的图表示以在多次路径查询间分摊编码成本，通过有序状态选择保留路径顺序与重复访问，并从理论上证明了其相对普适性，可精确逼近由稳定双向2-FWL颜色确定的预测。

    

    图-路径学习预测共享图中有序路径的性质，在网络路由和生物学等领域具有应用价值。我们提倡缓存图表示，以便在多次路径查询之间分摊编码成本。我们提出了边-顶点Transformer（EVT），这是一种图编码器，通过可配置的交互机制耦合顶点状态与顶点对状态，并采用方向感知的三角注意力来组合成对关系。针对图-路径学习任务，我们提出了StrikeTwice，该方法通过对顶点状态和顶点对状态进行有序选择，将可复用的图编码与路径处理器相连接，从而保留路径顺序和重复访问信息。我们的主要理论贡献是证明了EVT的相对普适性，以及两个阶段均采用EVT的StrikeTwice的相对普适性。在紧致域上，EVT能够一致逼近恰好由稳定的双向二维folklore Weisfeiler-Leman（2-FWL）颜色所确定的连续顶点级和顶点对级预测，而StrikeTwice则精确（原文摘要此处截断）

    arXiv:2611.35308v1 Announce Type: new  Abstract: Graph-path learning predicts properties of ordered paths in shared graphs, with applications in network routing and biology. We advocate caching graph representations to amortize encoding costs across path queries. We introduce the Edge-Vertex Transformer (EVT), a graph encoder coupling vertex and pair states through configurable interactions, with direction-aware triangular attention to compose pairwise relations. For graph-path learning, we introduce StrikeTwice, which connects reusable graph encodings to path processors by ordered selection of vertex and pair states, preserving path order and repeated visits. Our main theoretical contribution is relative universality for EVT and for StrikeTwice with EVT at both stages. On compact domains, EVT uniformly approximates exactly the continuous vertex- and pair-level predictions determined by stable bidirectional two-dimensional folklore Weisfeiler-Leman (2-FWL) colors, and StrikeTwice exact
    
[^312]: Sage-Med：扩展医疗多模态智能

    Sage-Med: Scaling Medical Multimodal Intelligence

    [https://arxiv.org/abs/2611.34575](https://arxiv.org/abs/2611.34575)

    提出Sage-Med，一个采用渐进式训练课程（医疗预训练、分阶段监督微调和自适应强化学习）构建的350亿参数医疗多模态模型，有效解决了医疗多模态智能的缩放难题。

    

    为医疗多模态大语言模型（MLLM）建立有效的缩放定律仍然是一个持续存在且根本性的挑战。我们的系统性评估表明，现有的医疗MLLM在一系列医疗任务上的表现往往不如前沿的通用MLLM，而扩大模型规模主要提升的是文本能力而非多模态感知能力，启用推理模式也无法弥补这一视觉差距。为了研究医疗多模态智能在实践中如何扩展，我们推出了Sage-Med-Preview，这是一个总参数量为350亿、激活参数为30亿的医疗多模态模型。该模型通过对超过3.227亿条候选记录进行阶段性数据筛选，并结合涵盖医疗预训练、分阶段监督微调和自适应强化学习的渐进式训练课程构建而成。在整个训练课程中，渐进式监督精炼与自适应强化学习在各阶段均带来了一致的提升。

    arXiv:2611.34575v1 Announce Type: cross  Abstract: Establishing effective scaling laws for medical multimodal large language models (MLLMs) remains a persistent and fundamental challenge. Our systematic evaluation shows that existing medical MLLMs tend to underperform frontier general-purpose MLLMs across a range of medical tasks, while scaling model size primarily improves text capabilities rather than multimodal perception, and enabling reasoning modes fails to close this visual gap. To investigate how medical multimodal intelligence scales in practice, we introduce Sage-Med-Preview, a 35B-parameter medical multimodal model with 3B activated parameters, built by combining stage-specific curation over 322.7 million candidate records with a progressive training curriculum spanning medical pretraining, staged supervised fine-tuning, and adaptive reinforcement learning. Across this curriculum, progressive supervised refinement and adaptive reinforcement learning yield consistent stage-wi
    
[^313]: 单攻击拦截率掩盖了工具目录漏洞：工具清单的最弱环节分析

    Per-Attack Blocking Hides Catalog Vulnerability: A Weakest-Link Analysis of Tool Manifests

    [https://arxiv.org/abs/2611.31338](https://arxiv.org/abs/2611.31338)

    该论文指出“单攻击拦截率”是错误的评估单位——工具目录的漏洞率随独立编写的策略数量按 1-(1-p)^M 增长（从 10 个工具的 22% 升至 200 个工具的 99%），而单攻击拦截率始终保持在约 92%，因此安全性应按目录级“最弱环节”而非单次攻击拦截来衡量。

    

    面向使用工具的智能体的运行时安全控制依赖于清单，这些清单声明了每个工具可以读取什么内容以及其输出可以流向何处。对此类控制（包括 ChainCaps）的评估通常报告“单攻击拦截率”，即一组清单能够阻止的攻击比例。我们证明这是一个错误的评估单位。一个工具目录的安全性取决于其最弱的来源策略：如果 M 个独立编写的策略各自以概率 p 出错，那么目录中存在一条被放行的数据外泄路径的概率为 1-(1-p)^M，而单攻击拦截率却始终停留在 1-p。三方面证据相互印证：在通过两个执行引擎运行的合成目录实验中，单攻击拦截率稳定在 92%，而目录级漏洞率从 10 个工具时的 22% 上升至 200 个工具时的 99%，且策略组合并未带来任何保护作用；一项涉及 15 个模型的清单编写试点实验表明，真实错误按作者聚集，因此一个包含 200 个工具的目录的行为大约相当于 5 个独立决策……

    arXiv:2611.31338v1 Announce Type: cross  Abstract: Runtime controls for tool-using agents depend on manifests that state what each tool may read and where its output may go. Evaluations of these controls, including ChainCaps, report per-attack blocking: the share of attacks a set of manifests stops. We show that this is the wrong unit. A catalog is only as safe as its weakest source policy: if $M$ independently authored policies are each wrong with probability $p$, the chance that the catalog contains an accepted exfiltration path is $1-(1-p)^M$, while per-attack blocking stays at $1-p$. Three lines of evidence agree. In synthetic catalogs run through two enforcement engines, ChainCaps and OpenAPPA, per-attack blocking holds at 92% while catalog vulnerability rises from 22% at 10 tools to 99% at 200, and composition provides no protective effect. A fifteen-model authoring pilot shows that real errors cluster by author, so a 200-tool catalog behaves like about 5 independent decisions ra
    
[^314]: PAVE：一种基于视觉语言模型、具有几何一致性的路网建模框架

    PAVE: A Harness for Geometrically Consistent Road Network Modeling with Vision-Language Models

    [https://arxiv.org/abs/2611.27352](https://arxiv.org/abs/2611.27352)

    提出PAVE框架，通过感知、锚定、验证、编辑四个环节，利用视觉语言模型从卫星影像和街景影像中构建具有几何一致性的道路网络模型，克服了开放地图数据不完整、不准确以及VLM直接使用时几何一致性缺失的问题。

    

    交通运输模型——无论是用于交通模拟还是规划支持——其可靠性取决于所运行的道路网络，精确到每个交叉口的车道与转向。从业者目前仍需从GIS文件中获取路网，并手工录入其交叉口和流向数据，这项工作随着每个新的基准年份和设计方案而反复进行；或者他们从开放地图数据中生成这些信息。在我们测试的44个进口道中，OpenStreetMap的车道标签仅能为其中13个提供正确的布局；开放地图数据往往不完整或不准确。相比之下，卫星影像和街景影像覆盖了全部44个进口道，并以路面标线的形式呈现车道信息。视觉语言模型（VLM）能够读取这类影像，但如果直接使用，当同一条车道需要在卫星影像裁剪图、不同视角拍摄的街景照片以及带有ID标注的路网之间进行匹配时，模型会丧失几何一致性。因此，我们提出了PAVE（Perceive感知、Anchor锚定、Verify验证、Edit编辑），一个在其中……

    arXiv:2611.27352v1 Announce Type: cross  Abstract: Transportation models, whether they simulate traffic or support planning, are only as reliable as the road networks they run on, down to the lanes and turns at each intersection. Practitioners still take such a network from GIS files and supply its junction and movement data by hand, a task that recurs with each new base year and design alternative, or they generate it from open map data. OpenStreetMap's lane tags give the correct layout for only 13 of the 44 approaches we test; open map data are often incomplete or inaccurate. Satellite and street-level imagery, in contrast, cover all 44 and show their lanes as painted. Vision-language models (VLMs) can read such imagery, but asked directly they lose geometric consistency when the same lane must be matched across a satellite crop, street-level photos taken from different poses and an ID-labelled network. We therefore present PAVE (Perceive, Anchor, Verify, Edit), a harness in which co
    
[^315]: SteerTrace：追踪目标攻击如何操纵世界动作模型

    SteerTrace: Tracing How Target Attacks Steer World Action Models

    [https://arxiv.org/abs/2611.25719](https://arxiv.org/abs/2611.25719)

    提出SteerTrace——首个针对世界动作模型的定向通用攻击方法，仅需一个跨帧、任务和视角共享的微小扰动即可将机器人动作推向攻击者目标、使任务成功率接近零，并通过追踪内部效应发现恢复未来token可消除61-94%的定向攻击影响。

    

    世界动作模型（WAM）通过单一骨干网络同时预测未来视频和动作，其“想象的未来”常被视为一种安全信号。我们提出了SteerTrace，这是一种针对WAM的定向通用攻击方法，同时还能追踪攻击在模型内部产生的影响。每个模型仅需一个ℓ∞范数约束（4/255）的扰动，且该扰动跨帧、跨任务、跨相机视角共享，即可将模型执行的动作推向攻击者选定的目标。在来自四个模型家族（FastWAM、Faster-WAM、OpenWAM和LingBot-VA）的八个WAM上，基于LIBERO和RoboTwin基准测试，该攻击使任务成功率降至接近零，并将受攻击的动作推向目标方向；而相同预算的随机噪声和BadWAM在目标方向上仅产生很小的动作偏移。我们利用带符号的定向效应来衡量每种干预手段消除或重现了多少攻击影响。在标准攻击下，恢复未来token（future tokens）可以在五个动作专家关注未来token的模型中消除61-94%的定向攻击效应。当……（摘要原文在此处截断）

    arXiv:2611.25719v1 Announce Type: cross  Abstract: World action models (WAMs) predict future videos and actions with one backbone, and their imagined future is often seen as a safety signal. We introduce SteerTrace, a targeted universal attack on WAMs that also traces its effect inside the model. One $\ell_\infty$-bounded (4/255) perturbation per model, shared across frames, tasks, and camera views, pushes the executed action toward an attacker-chosen target. On eight WAMs from four families (FastWAM, Faster-WAM, OpenWAM and LingBot-VA) on LIBERO and RoboTwin, it drives task success close to zero and moves the attacked action toward the target. Same-budget noise and BadWAM produce little action shift in the target direction. We use the signed targeted effect to measure how much of the effect each intervention removes or reproduces. Under the standard attack, restoring future tokens removes 61-94% of the targeted effect in the five models whose action experts attend to them. When the at
    
[^316]: 意图契约：将工具从智能体手中收回

    Intent Contracts: Taking Tools Away from Agents

    [https://arxiv.org/abs/2611.24025](https://arxiv.org/abs/2611.24025)

    提出意图契约授权接口，让规划模型不持有工具，只提交包含目标、用户原话逐字引用和范围的契约，由小型可信模型核验契约并亲自撰写工具调用，从而将规划者的影响限制在事前记录的契约之内，提升工具使用智能体的安全性。

    

    意图契约是一种面向使用工具的大语言模型智能体的授权接口，在该接口中规划模型不持有任何工具。对于每一步操作，规划模型提交一份简短的、被记录在案的契约，其中包含一个目标、对用户原话的逐字引用以及范围字段。代码对契约进行验证，一个小型的可信模型将契约与用户的原话进行核对，并亲自撰写工具调用。只要验证和分发代码是正确的，每个被执行的调用都由可信模型撰写，规划者对某次调用的影响仅限于在该调用之前记录的契约，并由可信方决定请求被执行的程度。我们将契约与两种对规划者所写命令的审查方式进行对比：一种仅能看到用户的话和命令，即推理盲权限分类器的信息边界；另一种还能看到规划者的目标以及经过核验的引用。以 gpt-6.1-terra 作为规划模型、GLM-5.3-Flash 作为可信模型，在三个 AmPermBench 任务族上（摘要在此处截断）

    arXiv:2611.24025v1 Announce Type: cross  Abstract: Intent contracts are an authorization interface for tool-using LLM agents in which the planning model holds no tools. For each step it submits a short logged contract: a goal, a verbatim quotation of the user, and scope fields. Code validates the contract, and a small trusted model checks it against the user's words and writes the tool call itself. Provided the validation and dispatch code is correct, every executed call is written by the trusted model, the planner's influence on a call is confined to a contract logged before it, and the trusted side decides how much of a request to carry out. We compare contracts with two reviewers of planner-written commands: one sees only the user's words and the command, the information boundary of a reasoning-blind permission classifier, and one also sees the planner's goal and a checked quotation. With gpt-6.1-terra as planner and GLM-5.3-Flash as the trusted model on three AmPermBench task famil
    
[^317]: SimAI：基于心理网络模型的机制性用户模拟

    SimAI: Mechanistic User Simulation through Psychological Network Models

    [https://arxiv.org/abs/2611.21808](https://arxiv.org/abs/2611.21808)

    SimAI是一个基于心理网络模型的机制性用户模拟框架，通过图重构目标建模心理因素间的相互作用，并借助PSYCHE数据集实现了比现有患者模拟器更高的多样性和档案一致性。

    

    现实的用户模拟使得在直接实验成本高昂或可能带来潜在危害的情况下研究人机交互成为可能。然而，现有的模拟器在很大程度上忽视了驱动用户行为的心理机制。我们提出了SimAI，一个用于机制性用户模拟的框架，它通过建模心理因素之间的相互作用来塑造用户响应。为了克服监督开放式行为这一挑战，我们提出了一种图重构目标，根据模拟对话反映潜在心理关系的程度来提供图级别的奖励。为支持这一方法，我们构建了PSYCHE数据集，其中包含从516个心理治疗案例中提取的18,576个档案-网络对。自动评估显示，SimAI在保持较强档案一致性的同时，比现有的患者模拟器实现了更高的模拟多样性和行为多样性。在一项与30名心理健康专业人士开展的交互式研究中……

    arXiv:2611.21808v1 Announce Type: cross  Abstract: Realistic user simulation enables the study of human interactions when direct experimentation is costly or potentially harmful. However, existing simulators largely overlook the psychological mechanisms that drive user behavior. We introduce SimAI, a framework for mechanistic user simulation that models how psychological factors interact to shape user responses. To overcome the challenge of supervising open-ended behavior, we propose a graph reconstruction objective that provides graph-level rewards based on how well simulated conversations reflect the underlying psychological relationships. To support this approach, we construct PSYCHE, a dataset of 18,576 profile-network pairs derived from 516 psychotherapy cases. Automatic evaluations show that SimAI achieves greater simulation and behavioral diversity than existing patient simulators while maintaining strong profile alignment. In an interactive study with 30 mental-health professio
    
[^318]: 数据归因应当引导预训练

    Data Attribution Should Steer Pretraining

    [https://arxiv.org/abs/2611.19698](https://arxiv.org/abs/2611.19698)

    本文提出训练数据归因不应只服务于单次训练的文档排序，而应通过发现可在跨语料库、跨检查点检验的可复用数据属性（筛选标准）来持续引导预训练数据筛选，并为此设计了带证据规范（针对五类论断）的闭环流程。

    

    预训练数据筛选决定了模型从什么数据中学习，然而一个文档是否值得学习取决于模型已经掌握了什么。基于影响力的选择器已经能够对文档排序以改进单次训练；我们主张训练数据归因应当通过识别可检验的数据属性来引导预训练，这些属性可以转化为可复用的筛选标准，并在总成本（包括发现成本）对齐的条件下，在新数据上与更廉价的选择器进行评估比较。文档排序只会被为其计算的那一次训练所消耗，而一个被解释清楚的数据属性则可以在不同语料库和模型检查点上进行检验，尤其是在人们熟悉的质量信号与实测有用性相背离的场景中。由于历史贡献、可理解的解释以及未来的数据价值各自需要不同的证据，我们规定了一个反馈回路：该回路解释归因来源、测试候选的数据变更，并针对五种论断类型说明每种论断分别需要什么样的证据以及什么样的……

    arXiv:2611.19698v1 Announce Type: cross  Abstract: Pretraining data curation decides what a model learns from, yet what makes a document worth learning from depends on what the model already knows. Influence-driven selectors already rank documents to improve one run; we argue that training-data attribution should steer pretraining by identifying testable data properties that become reusable curation criteria, evaluated on new data against cheaper selectors at matched total cost, discovery included. A document ranking is consumed by the run it was computed for, whereas an explained data property can be tested across corpora and checkpoints, especially where familiar quality signals diverge from measured usefulness. Because historical contribution, an understandable explanation, and future data value require distinct evidence, we specify a feedback loop that interprets attributed sources, tests candidate data changes, and states for five claim types what evidence each requires and what n
    
[^319]: TransGHOST：眼科显微手术中器械遮挡区域的实时、无合成重建

    TransGHOST: Real-Time, Synthesis-Free Reconstruction of Instrument-Occluded Regions in Ophthalmic Microsurgery

    [https://arxiv.org/abs/2611.13971](https://arxiv.org/abs/2611.13971)

    TransGHOST提出了一种实时、非生成的因果参考引导重建流水线，通过仅基于可见区域拟合的几何变换从历史帧重采样来恢复眼科显微手术中被器械遮挡的区域，并提供逐像素置信度与来源标注，从而避免了生成式修复带来的合成内容与不可追溯问题。

    

    眼科显微手术中的术中场景感知受到器械遮挡的限制：当器械进入高倍放大视野时，它同时遮挡了术者和处理视频的机器人辅助系统感知组件所看到的组织。生成式图像修复可以去除遮挡物，但会用合成内容替换缺失的图像内容，这在视觉来源可追溯性至关重要的情况下并不适用。此外，许多视频修复方法依赖于未来帧，无法在线运行。我们提出了TransGHOST，一种因果的、参考引导的重建流水线，其非生成的安全模式可实时运行。每一个恢复的像素值都是通过使用仅拟合于可见区域的几何变换对已录制的帧进行重采样而获得的。该系统提供逐像素的置信度和来源信息，并将无法支撑（追溯）的像素标记为弃权。我们在一个新的犬类白内障手术兽医临床数据集上，以像素级（精度）对TransGHOST进行了评估。

    arXiv:2611.13971v1 Announce Type: cross  Abstract: Intraoperative scene perception in ophthalmic microsurgery is limited by instrument occlusion: when a tool enters the high-magnification field, it conceals tissue from both the surgeon and the perception components of robot-assisted systems that process the video. Generative inpainting can remove the occluder but replaces the missing image content with synthesis, which is unsuitable when visual provenance matters. Many video inpainters also depend on future frames and cannot operate online. We present TransGHOST, a causal reference-guided reconstruction pipeline whose non-generative safe mode operates in real time. Every restored value is obtained by resampling a recorded frame using geometric transforms fitted only to visible regions. The system provides per-pixel confidence and provenance and marks unsupported pixels as abstentions. We evaluate TransGHOST on a new veterinary clinical corpus of canine cataract surgery with pixel-level
    
[^320]: 与分类体系无关的机器人运动学神经符号接地

    Taxonomy-Agnostic Neurosymbolic Grounding of Robot Kinematics

    [https://arxiv.org/abs/2611.13850](https://arxiv.org/abs/2611.13850)

    该论文提出URDF2Ontology框架，利用LLM语义推理与形态感知的双轨架构，自动将原始URDF文件转换为与任意用户分类体系对齐的填充式OWL本体，为机器人物理能力的符号推理提供接地。

    

    虽然用于任务分配的符号推理需要对机器人的物理能力进行接地，但标准的统一机器人描述格式（URDF）文件仅提供低层运动学信息，缺乏推理所需的正式语义上下文。我们提出了URDF2Ontology，一个自动化的、与分类体系无关的神经符号框架，能够将原始URDF文件转换为填充完整且已接地的OWL本体。该框架利用大型语言模型（LLM）进行有针对性的语义推理，并结合迭代式顺序图清除机制以防止上下文窗口饱和。为了处理复杂的运动学结构，它采用了形态感知的双轨架构，包括用于分支组件的自底向上“树轨道”以及用于串联肢体的自顶向下“链轨道”。在神经符号护栏的引导下，该框架提取功能子图，并断言生成与任意用户提供的分类体系对齐的填充本体。

    arXiv:2611.13850v1 Announce Type: new  Abstract: While symbolic reasoning for task allocation requires grounding a robot's physical capabilities, standard Unified Robot Description Format (URDF) files provide only low-level kinematics without the formal semantic context needed for reasoning. We present URDF2Ontology, an automated, taxonomy-agnostic neurosymbolic framework that transforms raw URDF files into populated, grounded OWL ontologies. It leverages a Large Language Model (LLM) for targeted semantic reasoning, coupled with an iterative sequential graph-purging mechanism to prevent context window saturation. To process complex kinematic structures, it employs a morphology-aware dual-track architecture featuring a bottom-up Tree Track for branching assemblies and a top-down Chain Track for serial limbs. Guided by neurosymbolic guardrails, the framework extracts functional sub-graphs and asserts populated ontologies aligned with arbitrary user-provided taxonomies. Empirical evaluati
    
[^321]: MUSS：一个面向单细胞基因调控的多尺度序列模型

    MUSS: A Multi-scale and Sequence-based Model for Single-cell Gene Regulation

    [https://arxiv.org/abs/2611.08086](https://arxiv.org/abs/2611.08086)

    MUSS是一个基于序列的多尺度单细胞基因调控模型，利用冻结的预训练DNA序列编码器提取峰级与基因级表示，并通过峰-峰自注意力和距离偏置的峰-基因交互进行整合，在保留DNA序列信息的同时实现细胞水平的基因调控建模。

    

    对单细胞基因调控进行建模需要在多个调控尺度上联合表示DNA序列、染色质可及性和基因表达。基于序列的模型能够捕捉DNA水平的调控语法，但通常缺乏细胞水平的分辨率；而许多单细胞组学模型将基因和峰表示为固定词表的token，却不包含其底层的DNA序列信息。本文提出MUSS，一个基于序列的多尺度单细胞基因调控模型，它同时保留了DNA水平和细胞水平的分辨率。MUSS利用一个冻结的预训练序列编码器从DNA中提取峰级和基因级表示，并通过峰-峰自注意力和距离偏置的峰-基因交互将它们整合起来。先进行峰值掩码语言建模，再在配对的scATAC-seq和scRNA-seq数据上训练，使这些表示与细胞特异性的调控状态对齐。在基因表达预测、增强子-基因关联、基序引导的（原文在此处截断）……

    arXiv:2611.08086v1 Announce Type: new  Abstract: Modeling gene regulation in single cells requires jointly representing DNA sequence, chromatin accessibility, and gene expression across regulatory scales. Sequence-based models capture DNA-level regulatory grammar but often lack cell-level resolution, whereas many single-cell omics models represent genes and peaks as fixed-vocabulary tokens without their underlying sequence. Here, we present MUSS, a sequence-based multi-scale model for single-cell gene regulation that preserves both DNA-level and cell-level resolution. MUSS derives peak- and gene-level representations from DNA using a frozen pre-trained sequence encoder and integrates them through peak-peak self-attention and distance-biased peak-gene interactions. Peak masked language modeling followed by training on paired scATAC-seq and scRNA-seq aligns these representations with cell-specific regulatory states. Across gene expression prediction, enhancer-gene linking, motif-guided r
    
[^322]: BLPO：面向长时程LLM智能体的超越局部策略优化

    BLPO: Beyond-Local Policy Optimization for Long-Horizon LLM Agents

    [https://arxiv.org/abs/2611.03005](https://arxiv.org/abs/2611.03005)

    BLPO通过将轨迹前缀概括为任务进度状态、按功能抽象动作，并借助全局记忆聚合跨任务共享经验来估计任务进度优势，解决了长时程LLM智能体在局部有限rollout下动作偏好估计样本不足的问题。

    

    长时程任务要求大语言模型（LLM）智能体协调相互依赖的动作，这一能力是自动化复杂工作流的核心。基于分组的逐步强化学习比轨迹级监督能提供更细粒度的信用分配，但可靠的比较必须考虑交互历史的差异。在每个任务有限的rollout内强制这种一致性，可能导致动作偏好估计的支持不足。我们提出超越局部策略优化（BLPO），它从跨任务和跨训练更新共享的经验中估计任务进度优势。我们将轨迹前缀总结为任务进度状态，并根据功能对动作进行抽象，使来自不同任务的相应决策能够为共享估计做出贡献。为了控制来自异构任务的偏差和噪声，我们在全局记忆中通过平衡聚合累积上下文相对回报……

    arXiv:2611.03005v2 Announce Type: replace  Abstract: Long-horizon tasks require large language model (LLM) agents to coordinate interdependent actions, a capability central to automating complex workflows. Stepwise group-based reinforcement learning provides finer credit than trajectory-level supervision, but reliable comparisons must account for differences in interaction history. Enforcing this consistency within the limited rollouts of each task can leave insufficient support for estimating action preferences. We propose Beyond-Local Policy Optimization (BLPO), which estimates task-progress advantages from experience shared across tasks and training updates. We summarize trajectory prefixes into task-progress states and abstract actions by their function, allowing corresponding decisions from different tasks to contribute to shared estimates. To control bias and noise from heterogeneous tasks, we accumulate context-relative returns in a global memory with balanced aggregation and re
    
[^323]: Tactus：用于自然灵巧操作数据采集的触觉与姿态感知手套

    Tactus: Tactile & Pose Sensing Glove for Natural Dexterity Data Collection

    [https://arxiv.org/abs/2610.39076](https://arxiv.org/abs/2610.39076)

    Tactus是一种织物集成的感知手套，通过超薄3D针织外形、策略性布置的电容触觉传感器和融合IMU的抗遮挡姿态跟踪三大设计，实现了自然人类操作演示中精确接触力与手部姿态的高质量数据采集。

    

    采集带有精确接触力和手部姿态的自然人类操作演示数据，对于机器人灵巧操作策略和基础世界模型学习至关重要——然而，目前没有任何可穿戴平台能够在保持自然操作行为的外形设计下，同时提供经过标定的指尖力感知和抗遮挡的手部跟踪。我们提出了Tactus，一种织物集成的感知手套，共同优化了三大设计支柱：(1) 超薄、贴合的3D针织外形（1.5毫米指尖叠层），旨在最大程度减少对自然操作的干扰；(2) 基于实证接触研究，在操作相关区域策略性布置的电容式触觉传感器；(3) 融合IMU的姿态跟踪，在手-物体遮挡最严重（也正是操作数据最有价值）的情况下仍能保持跟踪精度。Tactus还包含一套文档化的标定流程，以确保跨手套的一致性和单次会话（该部分内容被截断）

    arXiv:2610.39076v1 Announce Type: cross  Abstract: Collecting naturalistic human manipulation demonstrations with accurate contact force and hand pose is essential for robot dexterous manipulation policy and foundational world model learning - yet no existing wearable platform provides both calibrated fingertip force sensing and occlusion-resilient hand tracking in a form factor that preserves natural manipulation behavior. We present Tactus, a textile-integrated sensing glove that co-optimizes three design pillars: (1) a thin, conformal 3D-knit form factor (1.5 mm fingertip stackup) designed to minimize interference with natural manipulation, (2) strategically placed capacitive tactile sensors at manipulation-relevant regions informed by empirical contact studies, and (3) IMU-fused pose tracking that maintains accuracy through the hand-object occlusions where manipulation data is most valuable. Tactus includes a documented calibration pipeline for cross-glove consistency and per-sessi
    
[^324]: 用于低秩张量恢复的共享因子条件扩散模型

    Shared-Factor-Conditioned Diffusion for Low-Rank Tensor Recovery

    [https://arxiv.org/abs/2610.35368](https://arxiv.org/abs/2610.35368)

    本文提出DiffTR，一种基于共享因子坐标条件扩散的无监督框架，将张量补全、去噪和高光谱超分辨率统一在同一隐式张量表示学习框架下，实现了跨模态、跨任务的张量恢复。

    

    张量恢复涉及异构的数据结构与观测过程，因此需要一种能够跨模态、跨任务自适应的表示方法。我们提出DiffTR，一个无监督框架，通过坐标条件扩散将张量补全、去噪和高光谱超分辨率统一起来。以张量坐标为索引的共享因子对紧凑的分数网络进行条件化，分数匹配从可用观测中联合学习这些因子与隐式张量表示。标量与向量值输出分别适用于单个元素和整根纤维（tube），从而为表格张量、图像和视频提供了统一的表述形式。该框架将表示学习与任务特定的观测建模分离：反向扩散用于恢复缺失值；基于Tweedie公式的估计、软阈值处理以及可选的空间一致性约束支持混合噪声去噪；测量引导的采样（原文在此处截断）……

    arXiv:2610.35368v1 Announce Type: cross  Abstract: Tensor recovery spans heterogeneous data structures and observation processes, calling for a representation that can adapt across modalities and tasks. We propose DiffTR, an unsupervised framework that unifies tensor completion, denoising, and hyperspectral super-resolution through coordinate-conditioned diffusion. Shared factors indexed by tensor coordinates condition a compact score network, and score matching jointly learns the factors and an implicit tensor representation from the available observations. Scalar and vector-valued outputs accommodate individual entries and entire tubes, enabling a common formulation for tabular tensors, images, and videos. The framework separates representation learning from task-specific observation modeling: reverse diffusion recovers missing values; estimation via Tweedie's formula, soft thresholding, and optional spatial consistency support mixed-noise denoising; and measurement-guided sampling t
    
[^325]: GRASP：面向无推理标注医学视觉问答的群体自适应混合强化学习-监督微调后训练

    GRASP: Group-Adaptive Hybrid RL-SFT Post-Training for Medical VQA without Reasoning Annotations

    [https://arxiv.org/abs/2610.34561](https://arxiv.org/abs/2610.34561)

    GRASP提出一种群体自适应的RL-SFT混合后训练框架，在每次更新中同时融合强化学习与监督微调，使视觉语言模型在缺乏推理标注的医学视觉问答场景下既能保证答案准确性又能保持良好的泛化能力。

    

    将通用视觉语言模型（VLM）适配到医学视觉问答（VQA）任务中，对于帮助临床医生读片和做出诊断具有重要价值，但标注数据稀缺，且只提供简短答案，没有推理标注。监督微调（SFT）能够拟合这些标签，但会过拟合这些标签并放大其偏差，从而损害分布外（OOD）泛化能力。强化学习（RL）能更好地保持泛化能力，但从不把标准答案作为训练目标：GRPO风格的算法依靠一组采样回答中正确与错误答案之间的对比来学习，因此全对或全错的组无法提供正确性信号。现有的SFT-RL混合方法要么在不同阶段分别应用SFT和RL，要么在每个问题之间切换两者，要么需要专家或更强模型提供的推理轨迹，而这些在医学VQA数据中都是缺失的。我们提出GRASP，它在每次更新中同时结合RL和SFT，利用群体自适应机制……（摘要在此处截断）

    arXiv:2610.34561v1 Announce Type: cross  Abstract: Adapting general-purpose vision-language models (VLMs) to medical visual question answering (VQA) is valuable for helping clinicians read images and make diagnoses, but annotated data are scarce and provide only short answers, without reasoning annotations. Supervised fine-tuning (SFT) fits these labels but overfits to them and amplifies their biases, eroding out-of-domain (OOD) generalization. Reinforcement learning (RL) better preserves generalization but never uses the gold answer as a training target: GRPO-style algorithms learn from the contrast between correct and incorrect answers within a group of sampled responses, so all-correct or all-wrong groups give no correctness signal. Existing SFT-RL hybrids either apply SFT and RL in separate stages or switch between them per question, or need reasoning traces from experts or stronger models, which medical VQA data lack. We propose GRASP, which combines RL and SFT in every update usi
    
[^326]: T2D：面向高效投机解码的目标模型到草稿模型剪枝与适配

    T2D: Target-to-Draft Model Pruning & Adaptation for Efficient Speculative Decoding

    [https://arxiv.org/abs/2610.34103](https://arxiv.org/abs/2610.34103)

    提出T2D框架，将草稿模型设计表述为优化问题，通过延迟感知的结构化剪枝和知识蒸馏直接从目标模型构建草稿模型，实现推理延迟与分布对齐的联合优化，从而提升投机解码效率。

    

    投机解码显著加速了大型语言模型（LLMs）中的自回归文本生成，但其有效性主要取决于两个关键因素：草稿模型与目标模型之间的分布对齐程度，以及草稿模型在推理过程中的延迟。然而，现有方法通常使用独立预训练的小型草稿模型，或者试图将目标模型剪枝到手动选择的架构，从而无法显式地平衡草稿模型对齐与token生成效率之间的权衡。为了解决这一缺陷，我们将草稿模型设计表述为一个优化问题，并提出了T2D框架，该框架通过延迟感知的结构化剪枝和知识蒸馏，直接从目标模型构建草稿模型。通过这种方式，T2D获得的草稿模型在实测推理延迟和目标模型响应的交叉熵损失上实现了联合优化。

    arXiv:2610.34103v1 Announce Type: cross  Abstract: Speculative decoding significantly accelerates autoregressive text generation in Large Language Models (LLMs), but its efficacy depends largely on two key factors: the distributional alignment between the draft and the target model, and the draft model's latency during inference. However, existing approaches typically utilize independently pretrained small draft models or seek to prune the target model to a manually chosen architecture, thereby failing to explicitly balance the trade-off between draft model alignment and token generation efficiency. To address this gap, we formulate draft model design as an optimization problem and propose T2D, a framework that constructs draft models directly from the target model using latency-aware structured pruning and knowledge distillation. In this manner, T2D obtains draft models that are jointly optimized for both measured inference latency and cross-entropy loss on the target model's response
    
[^327]: 稀疏性驱动的多任务神经网络功能模块化的涌现

    Sparsity-driven emergence of functional modularity in multitask neural networks

    [https://arxiv.org/abs/2610.32153](https://arxiv.org/abs/2610.32153)

    稀疏性正则化无需预定义模块边界即可促使多任务神经网络自发涌现功能模块化，形成可在深层选择性保留、重组的紧凑“功能token”子网络。

    

    神经网络能够学习多个任务，但学习过程如何将共享计算组织成专门化且可复用的组件，目前仍知之甚少。在这项工作中，我们证明稀疏性诱导的正则化能够在无需预定义模块边界的情况下，促进多任务网络中功能模块化的形成。通过在多层感知机和轻量级transformer中进行功能剖析，我们识别出了紧凑的、具有任务选择性的子网络，并将其命名为“功能token”（functional tokens）。在基于规则的任务族中，选择性地保留这些token可以维持其对应的功能，同时降低其他任务的表现。这种专门化在训练过程中优先在较深层中发展，而较浅的层则保留共享计算。正则化的强度与形式会塑造模块的紧凑性和专门化程度，而任务权重的设置则会改变功能的分配方式。此外，提取出的功能token还可以通过替代路径进行重组……

    arXiv:2610.32153v1 Announce Type: cross  Abstract: Neural networks can learn multiple tasks, but how learning organizes shared computation into specialized and reusable components remains poorly understood. In this work, we show that sparsity inducing regularization promotes functional modularity in multitask networks without predefined module boundaries. Using functional profiling in multilayer perceptrons and a lightweight transformer, we identified compact, task-selective subnetworks, termed functional tokens. Across rule-based task families, selectively retaining these tokens preserves their associated functions while reducing performance on other tasks. Such specialization develops preferentially in deeper layers during training, while earlier layers retain shared computation. Regularization strength and form shape module compactness and specialization, while task weighting alters functional allocation. Moreover, extracted functional tokens can be recombined through alternative pa
    
[^328]: 当多个选择都正确时：Jev及其他决策模型中的非对称概率分配

    When Multiple Choices Are Correct: Asymmetric Probability Allocation in Jev and Other Decision Models

    [https://arxiv.org/abs/2610.29217](https://arxiv.org/abs/2610.29217)

    该论文通过在三个数据集上评估三个决策模型，首次系统揭示了多正确答案场景下概率分配的不对称性问题——即使模型排序完全正确，仍有28%至50%的案例中至少一个正确选择的概率低于均匀概率1/n，且给相同选项分配的概率差距高达17至79个百分点。

    

    决策模型会返回候选选择上的归一化概率分布，下游应用可以利用这些概率在多个选择中进行筛选。尽管模型提供商强调这些概率的可靠性，但在单一正确答案任务上的校准并不能证明当存在多个正确选择时这些概率依然可靠。我们在三个多样化数据集（MetaTool、HotpotQA和ECtHR）上评估了三个决策模型（Jev、Liquid d1和GPT-6 Luna Decisions），以研究概率分配和阈值设定问题。研究发现，即使模型将所有正确选择都排在所有干扰项之上，在这些列表中仍有28%至50%的情况，至少有一个正确选择获得的概率低于均匀概率1/n（其中n为选择总数）。我们还向每个模型展示了同一正确选择的五个相同副本，观察到明显的概率差异，平均差距在17至79个百分点之间。我们进一步展示了这些分配不均……

    arXiv:2610.29217v1 Announce Type: new  Abstract: Decision models return normalized probability distributions over candidate choices, which downstream applications can use to select among choices. Although their providers emphasize the reliability of these probabilities, calibration on tasks with a single correct choice does not establish their reliability when multiple choices are correct. We evaluate three decision models (Jev, Liquid d1, and GPT-6 Luna Decisions) on three diverse datasets (MetaTool, HotpotQA, and ECtHR) to study probability allocation and thresholding. Even when models rank every correct choice above every distractor, in 28% to 50% of those lists, at least one correct choice receives a probability below the uniform probability of 1/n, where n is the number of choices. We also present each model with five identical copies of a correct choice and observe probability disparities, with mean gaps ranging from 17 to 79 percentage points. We further show how these allocatio
    
[^329]: 正向与逆问题中带约束的自动微分

    Automatic Differentiation with Constraints in Forward and Inverse Problems

    [https://arxiv.org/abs/2610.27888](https://arxiv.org/abs/2610.27888)

    本文提出了一种完全可微的基于图的隐式求解器，将大型方程组求解作为约束融入自动微分框架，实现了高效的正向建模、系数与右端项估计等逆问题求解，并通过可学习图粗化加速计算。

    

    非结构网格上偏微分方程（PDE）的近似解可以在图上进行表示。涉及刚性演化方程和静态PDE的数值优化通常需要求解大型方程组，这可以被处理为一种约束。在这项工作中，我们提出了一种完全可微的、基于图的隐式求解器，该求解器融合了这一约束。我们在四个关键任务上评估了其性能：a) 演化问题和静态问题的线性和非线性正向建模，b) 求解逆问题以估计方程系数，c) 求解逆问题以估计方程右端项，d) 可学习的图粗化以加速正向建模。我们求解器的稳定性和可微性使得正向建模的复杂度显著降低，同时能够高效地处理相关的逆问题。这些能力使其成为不同物理和工程领域中的强大工具。

    arXiv:2610.27888v1 Announce Type: new  Abstract: Approximate solutions of partial differential equations (PDEs) on unstructured grids can be represented on a graph. Numerical optimization involving stiff evolutionary and static PDEs often requires solving a large system of equations, which can be treated as a constraint. In this work, we present a fully differentiable graph-based implicit solver that incorporates this constraint. We evaluate its performance across four key tasks: a) linear and nonlinear forward modeling of evolutionary and static problems, b) solving inverse problems to estimate equation coefficients, c) solving inverse problems to estimate the right-hand side, and d) learnable graph coarsening to accelerate forward modeling. The stability and differentiability of our solver enable significant reductions in the complexity of forward modeling while efficiently addressing related inverse problems. These capabilities make it a powerful tool for different physics and engin
    
[^330]: MSGAT：用于图文检索的相似性空间融合多头脉冲图注意力网络

    MSGAT: Multi-Head Spiking Graph Attention with Similarity-Space Fusion for Image-Text Retrieval

    [https://arxiv.org/abs/2610.11526](https://arxiv.org/abs/2610.11526)

    提出多头脉冲图注意力网络MSGAT，利用动态注意力头捕获互补关系模式并结合相似性空间融合，实现结构建模与多粒度感知的高效节能图文检索。

    

    脉冲神经网络（SNN）通过稀疏的事件驱动计算提供了一种节能的计算范式，在高效多模态学习方面展现出巨大潜力。然而，将SNN应用于图文检索（ITR）等高层多模态任务仍然具有挑战性，因为稀疏的脉冲表示难以捕获跨模态对齐所需的语义结构。现有的脉冲图文检索方法依赖于局部对齐以及训练过程中额外的软标签监督，缺乏对结构性和多粒度关系的感知。为了解决这些问题，我们提出了一种用于结构建模的多头脉冲图注意力网络（MSGAT），并为其配备动态注意力头，以捕获互补的关系模式，实现脉冲驱动的图推理与聚合。然而，在双分支多粒度融合框架中，细粒度的脉冲表示……

    arXiv:2610.11526v1 Announce Type: cross  Abstract: Spiking neural networks (SNNs) offer an energy-efficient computing paradigm through sparse event-driven computation, showing great potential for efficient multimodal learning. However, applying SNNs to high-level multimodal tasks, such as image-text retrieval (ITR), remains challenging, since sparse spike representations make it difficult to capture semantic structures required for cross-modal alignment. Existing spiking ITR methods rely on local alignment and additional soft-label supervision during training, while lacking awareness of structural and multi-granularity relationships. To address these issues, we propose a Multi-head Spiking Graph Attention Network (\textbf{MSGAT}) for structural modeling and equip it with dynamic attention heads to capture complementary relational patterns and enable spike-driven graph reasoning and aggregation. However, within a two-branch multi-granularity fusion framework, the fine-grained spike repr
    
[^331]: 面向平衡Adam的早期记忆选择方法

    Early Memory Selection for Balanced Adam

    [https://arxiv.org/abs/2610.08624](https://arxiv.org/abs/2610.08624)

    该论文提出一种通过短暂试点训练自动选择Adam共享记忆参数β的方法，利用三次记忆规则平衡采样波动与梯度平均延迟，在十一个视觉和语言任务上将平均相对验证差距降低40.7%以上。

    

    我们提出了一种通过短暂的试点训练来选择Adam中共享记忆参数 $\beta_1=\beta_2=\beta$ 的方法。所选的 $\beta$ 在随后的完整训练过程中保持固定。通过对Adam归一化方向的局部建模，我们平衡了采样波动性与平均历史梯度所引入的延迟。这种平衡导出了一个三次记忆规则，其两个系数通过在少数试点检查点处的梯度探测来估计。该估计器联合使用分子和分母，从而保留了两者的协方差。在200步更新的试点训练中，于四个检查点各使用十六个探测梯度，在与随机种子匹配的回溯评估中，该方法在十一个视觉和语言工作负载上相比共享 $\beta=0.95$ 的网格代表值，将平均相对验证差距降低了40.7%，最差四分之一平均差距降低了44.3%。其平均差距还比从全部十一个工作负载中选出的最佳常数 $\beta$ 低32.3%。

    arXiv:2610.08624v1 Announce Type: cross  Abstract: We propose a method for choosing the shared memory parameter $\beta_1=\beta_2=\beta$ in Adam from a short pilot training. The selected $\beta$ remains fixed during the subsequent full training. A local model of Adam's normalized direction balances sampling variability against the delay introduced by averaging past gradients. This balance gives a cubic memory rule, whose two coefficients are estimated from gradient probes at a few pilot checkpoints. The estimator uses the numerator and denominator jointly, preserving their covariance. With a 200-update pilot and sixteen probe gradients at each of four checkpoints, a seed-matched retrospective evaluation on eleven vision and language workloads reduces mean relative validation gap by 40.7% and worst-quarter mean gap by 44.3% against the grid representative of shared $\beta=0.95$. The mean gap is also 32.3% lower than that of the best constant $\beta$ chosen across all eleven workloads.
    
[^332]: 编码智能体的自我纠正应承载多少证据？面向自蒸馏的自适应Dirichlet证据

    How Much Evidence Should a Coding Agent's Self-Correction Carry? Adaptive Dirichlet Evidence for Self-Distillation

    [https://arxiv.org/abs/2610.08514](https://arxiv.org/abs/2610.08514)

    该论文提出有效证据自蒸馏（EESD），利用Dirichlet后验将执行相关性与证据量分开建模，为编码智能体的自我纠正生成经不确定性惩罚的学习权重，在八个观测下相比固定质量方法显著降低了未来结果的NLL。

    

    执行反馈使编码智能体能够修改程序并从自身的纠正中学习。一次纠正的学习权重应当同时反映其执行所支持的转移，以及该支持背后证据的数量。我们提出了有效证据自蒸馏，它将这两个量分开表示：归一化的执行相关性决定相对转移支持和有效伪计数质量；随后由Dirichlet后验产生一个经不确定性惩罚的权重，用于基于KL锚定的纠正学习。在对称先验下，改变质量可保持类别排序，且有效质量得到的监督系数以其匹配的固定质量对应值为上界。在四个模型-领域的历史扫描实验中，将可见观测次数从一增加到八，可使未来结果的NLL降低55.0–59.3%。在八次观测时，有效质量在全部四个对比中均取得了比固定质量更低的NLL。

    arXiv:2610.08514v1 Announce Type: new  Abstract: Execution feedback lets coding agents revise programs and learn from their own corrections. A correction's learning weight should reflect both the transitions supported by its executions and the amount of evidence behind that support. We introduce Effective-Evidence Self-Distillation (EESD), which represents these quantities separately. Normalized execution relevance determines relative transition support and an effective pseudo-count mass; a Dirichlet posterior then produces an uncertainty-penalized weight for KL-anchored correction learning. Under a symmetric prior, changing mass preserves category ordering, and effective mass yields a supervised coefficient bounded by its matched fixed-mass counterpart. Across four model-domain history sweeps, increasing visible observations from one to eight reduces future-outcome NLL by 55.0-59.3%. At eight observations, effective mass achieves lower NLL than fixed mass in all four comparisons. In t
    
[^333]: 缩减规模定律：资源受限大语言模型中的参数效率与计算最优训练

    Scaling Down the Scaling Laws: Parameter Efficiency and Compute-Optimal Training in Resource-Constrained Large Language Models

    [https://arxiv.org/abs/2610.06387](https://arxiv.org/abs/2610.06387)

    这篇综述梳理了大语言模型扩展理论从经验扩展定律到计算最优训练的演进，指出研究重心正从单纯追求规模最大化转向在资源受限条件下对参数、token、计算和硬件资源的高效利用与合理分配。

    

    大语言模型（LLMs）通过增加模型规模、训练数据和计算资源获得了显著的性能提升。然而，传统的扩展方法带来了边际收益递减、不断攀升的财务与环境成本，以及在大型工业实验室之外的研究者参与门槛的提高。本综述考察了大语言模型扩展理论从经验性扩展定律到计算最优训练的演变过程，特别关注参数效率、token 利用率、数据效率以及资源受限环境。文章将扩展定律的基础性研究与后续关于计算最优训练、数据剪枝、高效架构、量化、低秩适配以及面向边缘设备优化的工作进行了综合梳理。文献表明，该领域正从规模最大化转向对参数、token、计算和硬件资源更加审慎合理的分配。

    arXiv:2610.06387v2 Announce Type: replace  Abstract: Large language models (LLMs) have achieved substantial performance gains through increases in model size, training data, and computational resources. However, traditional scaling approaches produce diminishing returns, rising financial and environmental costs, and barriers to participation for researchers operating outside large industrial laboratories. This review examines the evolution of LLM scaling theory from empirical scaling laws to compute-optimal training, with particular emphasis on parameter efficiency, token utilization, data efficiency, and resource-constrained environments. Foundational work on scaling laws is synthesized alongside later research on compute-optimal training, data pruning, efficient architectures, quantization, low-rank adaptation, and edge-oriented optimization. The literature indicates a shift from scale maximization toward more deliberate allocation of parameters, tokens, compute, and hardware resourc
    
[^334]: 理解并缓解工具使用型LLM智能体中的幻觉逃逸

    Understanding and Mitigating Hallucination Escape in Tool-Using LLM Agents

    [https://arxiv.org/abs/2610.04409](https://arxiv.org/abs/2610.04409)

    该论文揭示了一种被单一配置评估掩盖的“幻觉逃逸”失效模式——现有缓解方法在调优配置上减少幻觉却在其他配置上加剧幻觉，并提出推理时方法EscapeGuard，通过冲突感知门控与配置增强注意力在缓解工具幻觉的同时防止幻觉逃逸。

    

    大型语言模型（LLM）作为调用工具的智能体，会引入工具幻觉：选择错误的工具或生成无效的调用。我们证明现有的缓解方法存在“幻觉逃逸”现象——这是一种被单一配置评估所掩盖的失效模式：在受控的配置变化下，这些方法在调优配置上减少幻觉，但在其他配置上却增加幻觉，从而抵消了收益。我们发现，当模型固有的工具使用倾向与工具配置发生冲突时，幻觉会激增，且现有方法会强化这些倾向。基于这些发现，我们提出了EscapeGuard，这是一种推理时方法，将冲突感知门控与基于配置的注意力增强相结合，在缓解工具幻觉的同时防止幻觉逃逸。在六个基准测试和多个模型上，EscapeGuard将工具选择幻觉降低了9.0个百分点，并降低了跨配置的……（原文摘要此处截断）

    arXiv:2610.04409v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) act as tool-invoking agents, which introduces tool hallucination: selecting incorrect tools or generating invalid calls. We show that existing mitigation methods exhibit Hallucination Escape, a failure mode hidden by single-configuration evaluation: under controlled configuration changes, they reduce hallucination on the tuned configuration but increase it on others, canceling out the gain. We find that hallucination spikes when a model's intrinsic tool-use tendencies conflict with the tool configuration, and that existing methods reinforce these tendencies. Building on these findings, we propose EscapeGuard, an inference-time method that combines conflict-aware gating with configuration-derived attention enhancement to mitigate tool hallucination while preventing escape. Across six benchmarks and multiple models, EscapeGuard reduces tool-selection hallucination by 9.0 pp, lowers the cross-configura
    
[^335]: GlitchPatch：通过局部重新分词修复冻结语言模型中的故障词元

    GlitchPatch: Repairing Glitch Tokens in Frozen Language Models via Local Retokenization

    [https://arxiv.org/abs/2610.04399](https://arxiv.org/abs/2610.04399)

    GlitchPatch提出了一种基于局部重新分词的修复框架，无需访问模型内部即可在冻结的大语言模型外部通过优化输入分词来修复故障词元，并揭示了BPE合并规则删除中修复率与对正常词元附带损害之间的权衡规律。

    

    故障词元（Glitch tokens）是词表中的一种异常词条，可能导致大语言模型（LLM）产生与输入不一致的输出。现有的修复方法需要访问模型内部结构，这使得它们对于冻结的模型检查点并不实用。我们研究了能否通过优化输入分词，在模型外部修复故障词元。针对BPE合并规则删除的实证研究表明：（1）删除故障词元的合并规则可以修复相当大比例的失败情况，但会破坏共享中间合并节点的正常词元，导致整体故障率上升；（2）不同的分解粒度会产生非单调的修复率，而对正常词元的附带损害则单调增长。基于这些发现，我们提出了GlitchPatch——一个基于局部重新分词的冻结语言模型修复框架，该框架包含两个阶段：离线阶段使用行为路径优化……（摘要在此处被截断）

    arXiv:2610.04399v2 Announce Type: replace-cross  Abstract: Glitch tokens are anomalous vocabulary entries that can cause large language models (LLMs) to produce outputs inconsistent with their inputs. Existing repair methods require access to model internals, making them impractical for frozen checkpoints. We investigate whether glitch tokens can be repaired outside the model by optimizing the input tokenization. An empirical study on BPE merge-rule deletion reveals that (1)deleting a glitch token's merge rule can fix a substantial fraction of failures, yet disrupting normal tokens sharing intermediate merge nodes causes the overall glitch rate to rise, and (2)different decomposition granularities yield non-monotonic fix rates while collateral damage on normal tokens grows monotonically. Motivated by these findings, we propose GlitchPatch, a repair framework for frozen language models based on local retokenization, consisting of two stages: the offline stage uses Behavioral Path Optimi
    
[^336]: 前沿自动实验室：跨越五十年技术变革的多智能体LLM企业中的组织记忆、对抗性异议与时间泄露

    Frontier Autolab: Organizational Memory, Adversarial Dissent and Temporal Leakage in Multi-Agent LLM Firms Across Fifty Years of Technological Change

    [https://arxiv.org/abs/2609.36739](https://arxiv.org/abs/2609.36739)

    提出长时程测试平台Frontier Autolab，让由十六个角色人设和红队构成的多智能体LLM模拟企业在1990–2040年的九个技术时代中反复自我重建，并在所有24个历史评分时代中发现了一致的“预见强于承诺”差距。

    

    多智能体LLM系统正日益被构建得如同组织一般，拥有角色分工、批评者和共享记忆，但它们通常只在持续几分钟的任务上接受评估。我们提出的问题是：当这些组织脚下的地基不断变动时，它们会如何表现。Frontier Autolab（前沿自动实验室）是一个长时程测试平台，其中一家由十六个角色人设和一个专职红队共同发声的模拟企业，必须在从1990年到2040年的九个技术时代中不断“重建”自身。每个时代在时间上是封闭推进的：企业根据一份带有日期的简报做出决策，随后由一位历史学家裁判揭示实际发生了什么，并依据五维度评分标准为该决策打分，经验教训则进入一个持久的“行动剧本”中。六个时代依据真实历史评分，一个依据实时市场评分，两个为开放式预测。在四条轨迹（36次时代决策、180项子评分）中，我们发现了一个一致的“预见-承诺差距”：在全部24个按历史评分的时代中，裁判对企业识别即将到来的变革之能力的评价高于其对……（原文摘要至此截断）

    arXiv:2609.36739v1 Announce Type: cross  Abstract: Multi-agent LLM systems are increasingly structured like organizations, with roles, critics and shared memory, yet they are evaluated on tasks that last minutes. We ask how such an organization behaves when the ground it stands on keeps moving. Frontier Autolab is a long-horizon testbed in which one simulated firm, voiced by sixteen role personas and a dedicated Red Team, must re-found itself in nine technology eras from 1990 to 2040. Each era is temporally gated: the firm decides from a dated briefing, a historian-judge then reveals what happened and scores the decision on a five-dimension rubric, and lessons enter a persistent Playbook. Six eras are scored against history, one against the live market and two are open forecasts. Across four trajectories (36 era decisions, 180 subscores) we find a consistent foresight-commitment gap: in all 24 historically scored eras the judge rated the firm's recognition of the coming shift above its
    
[^337]: 面向高效机器学习工程智能体的奖励率策略梯度

    Reward-rate Policy Gradient for Efficient Machine Learning Engineering Agents

    [https://arxiv.org/abs/2609.36393](https://arxiv.org/abs/2609.36393)

    该论文提出奖励率策略梯度（RPG），通过优化单位时间内的长期奖励而非传统的累积奖励，解决了机器学习工程智能体中动作耗时不一的问题，从而实现更高效的智能体强化学习训练。

    

    传统强化学习（RL）技术专注于最大化期望累积奖励，其中假设每个动作都花费恒定的单位时间。然而，这一假设对于机器学习工程（MLE）智能体等智能体强化学习任务并不成立，因为这些任务中的动作涉及数据加载、特征工程和模型训练，其持续时间各不相同。在现代智能体强化学习中，由于动作代价高昂，效率至关重要。为了解决这一局限，我们借鉴连续时间强化学习和半马尔可夫决策过程（SMDP）的框架，提出了奖励率策略梯度，其核心在于优化奖励率——即单位时间内的长期奖励。RPG从离策略样本中估计奖励率，然后按该比率对每个动作所消耗的时间进行“计费”。我们首先在多臂老虎机设置下进行理论分析，证明RPG能够逼近最优奖励率，并通过实验进行了验证。

    arXiv:2609.36393v1 Announce Type: cross  Abstract: Traditional reinforcement learning (RL) techniques focus on maximizing expected cumulative reward, where each action assumes to take a constant unit of time. However, this assumption does not hold for agentic RL tasks such as machine learning engineering (MLE) agents, where actions involve data loading, feature engineering, and model training that take variable durations. Efficiency matters in modern agentic RL where actions are costly. To address this limitation, we adapt from continuous-time RL and Semi-Markov Decision Process (SMDP) formulation and propose Reward-rate Policy Gradient (RPG), where we focus on optimizing the reward rate -- the long-term reward per unit of time. RPG estimates the reward rate from off-policy samples, then charges each action for the time it consumes at that rate. We first conduct theoretical analysis in the bandit setting to establish that RPG approximates the optimal reward rate and empirically demonst
    
[^338]: 休眠但未发散：早期价值增长可预测高UTD软演员-评论家算法中哪些种子会失败

    Dormant but Not Diverging: Early Value Growth Forecasts Which Seeds Fail in High-UTD Soft Actor-Critic

    [https://arxiv.org/abs/2609.32819](https://arxiv.org/abs/2609.32819)

    在高UTD的SAC中，评论家的休眠单元比例无法预测哪些种子会发散，而学习早期价值幅度|Q|的增长速率（Q-climb）能在发散之前很久就按发散先后对种子排序，并可用作一行代码的早停规则以节省算力。

    

    提高更新与数据比（UTD，即每个环境步执行的梯度更新次数）能让离线策略强化学习更节省样本，但也更不稳定。在配置完全相同的各个种子中，有些能训练到最后，有些则会发散，而发散运行所消耗的每一步都是浪费。这类失败通常被归咎于可塑性丧失，并通过“休眠单元”（即已停止激活的评论家单元）来追踪。我们证明，在采用宽而无归一化评论家的软演员-评论家（SAC）算法中，休眠单元并不能判断哪些种子会发散：大多数单元已休眠的评论家仍在继续学习，且休眠比例对发散的预测能力并不比随机猜测更好。真正的预警信号存在于价值估计之中。我们提出“Q-爬升”（Q-climb），即学习早期价值幅度 |Q| 的增长速率，并发现在任何运行发散之前很久，它就能按照发散时间的先后对种子进行排序。基于此构建的单行早停规则——Q-climb 停止——能够节省……

    arXiv:2609.32819v2 Announce Type: replace  Abstract: Raising the update-to-data (UTD) ratio, the number of gradient updates per environment step, makes off-policy reinforcement learning more sample-efficient and less stable. Among identically configured seeds, some train to the end while others diverge, and every step a diverging run consumed is wasted. Such failures are blamed on plasticity loss and tracked through dormant units, critic units that have stopped firing. We show that in Soft Actor-Critic (SAC) with wide, unnormalized critics, dormant units do not tell which seeds will diverge. Critics with most units dormant keep learning, and the dormant fraction forecasts divergence no better than chance. The warning is in the value estimates. We introduce the Q-climb, the rate at which the value magnitude $|Q|$ grows early in learning, and find that long before any run diverges it ranks the seeds by how soon they will. Q-climb stopping, a one-line early-stopping rule built on it, save
    
[^339]: 看到事实还不够：修复分阶段大语言模型智能体流水线中的上游故障

    Seeing the Facts Is Not Enough: Repairing Upstream Faults in Staged LLM Agent Pipelines

    [https://arxiv.org/abs/2609.32802](https://arxiv.org/abs/2609.32802)

    该研究发现，在分阶段LLM智能体流水线中，尽管上游故障消息里的事实数据大多得以保留，仅让后续智能体看到完整历史消息并不足以修复错误，而将原始问题重新提供给后续智能体（重新锚定）才能有效消除上游故障的影响。

    

    多智能体大语言模型系统通过让后续智能体看到更多信息来防御上游错误：完整的消息历史、共享消息池、检查者智能体。我们在GSM-Hard数学问题的四智能体流水线的第一条消息中植入了一个虚假步骤——一条要求将结果翻倍的指令，其中每个智能体只读取其前一个智能体的消息，并使用四个开源权重模型进行实验。事实在故障中得以保留：在超过90%的情况下，被注入故障的消息仍然列出了问题中的所有数字。然而，共享完整消息历史仅将Qwen3-14B在故障情况下的准确率从0.231提升到0.263，且没有其他模型获得更多提升。重新锚定，即将原始问题也交给后续智能体，使Qwen3-14B在故障情况下的准确率提高了一倍以上，并提升了所有模型的性能。只读取输出的检查者对任何模型都无帮助，而同一个拿到原始问题的检查者则几乎完全消除了故障的影响。仅对故障后紧随的智能体进行重新锚定……（原文摘要在此处截断）

    arXiv:2609.32802v2 Announce Type: replace  Abstract: Multi-agent LLM systems defend against upstream errors by letting later agents see more: the full message history, a shared message pool, an inspector agent. We plant a false step, an instruction to double the result, in the first message of a four-agent pipeline on GSM-Hard math problems, where each agent reads only its predecessor's message, and run it with four open-weight models. The facts survive the fault. In over 90% of cases the faulted message still lists every number of the problem. Yet sharing the full message history lifts accuracy under the fault only from 0.231 to 0.263 on Qwen3-14B, and no model gains more. Re-grounding, which hands the later agents the original problem as well, more than doubles Qwen3-14B's accuracy under the fault and raises it on every model. An inspector reading only the output helps no model, while the same inspector given the problem all but cancels the fault. Re-grounding only the agent right af
    
[^340]: 激活流：通过提升Logit路径制造用于引导的激活

    Activation Flow: Manufacturing Activations for Steering by Lifting Logit Paths

    [https://arxiv.org/abs/2609.32530](https://arxiv.org/abs/2609.32530)

    提出ActFlow方法，无需微调即可仅凭k个正确标签制造出用于引导沙袋模型的激活，并通过证明残差流到logit映射的浸没性质保证最小范数流的唯一性。

    

    激活引导在语言模型的残差流中添加一个方向，该方向通常是分别在有和没有期望行为时记录的平均激活之间的差异。而沙袋模型会故意表现不佳，因此无法记录具有期望行为的激活。我们提出了激活流，它无需微调，仅从 k 个正确标签即可制造出这些激活。ActFlow 设置目标 Logit，使每个标注样本的正确答案排在第一位，然后通过在某一层的所有 k 个残差流中添加同一个向量 x，使 Logit 沿直线向目标移动。我们证明了从残差流到 Logit 的映射在一般点上是一个浸没，因此最小范数流是唯一的，并且落在目标 Logit 的纤维上。我们还提出了 ActFlow₅，它在每一步仅保留雅可比矩阵的前五个奇异方向。我们在三个指令……

    arXiv:2609.32530v3 Announce Type: replace-cross  Abstract: Activation steering adds a direction to the residual stream of a language model, usually the difference between the mean activations recorded with and without a desired behavior. A sandbagging model deliberately underperforms, so the activations with the desired behavior cannot be recorded. We introduce Activation Flow (ActFlow), which manufactures these activations from $k$ correct labels without fine-tuning. ActFlow sets target logits that rank each labeled item's correct answer first, and moves the logits toward them along a straight line by adding one vector $x$ to all $k$ residual streams at one layer. We prove that the map from the residual stream to the logits is a submersion at a generic point, so the minimum-norm flow is unique and lands on the fiber of the target logits. We also introduce ActFlow$_5$, which instead keeps only the top five singular directions of the Jacobian at each step. We test both on three instruct
    
[^341]: 风险感知的在线共形状态探测

    Risk-Aware Online Conformal State Probing

    [https://arxiv.org/abs/2609.25889](https://arxiv.org/abs/2609.25889)

    该论文提出在线共形状态探测（OCSP）策略，无需分布假设即可认证最坏情况下的可靠性，在可证明地控制漏查询错误的同时最小化探测频率，并可直接应用于现有预训练控制策略而无需重新训练。

    

    基于AI的自主智能体通常部署在数据中心，必须从机器人或边缘设备获取状态信息，才能做出明智的控制决策。在安全关键的场景中，管理状态的不确定性尤为重要，因为平均情况下的保证并不足够。在此背景下，我们研究了一个序贯决策过程，在可以使用任意状态预测模型的情况下，联合决定采取何种动作以及何时进行探测。我们提出了在线共形状态探测（OCSP），这是一种动作与探测策略，能够在不依赖分布假设的前提下认证最坏情况的可靠性水平。OCSP旨在可证明地控制漏查询错误（MQE），即探测本会有益的实例所占比例，同时最小化探测频率。OCSP可以直接应用于现有的基于价值的预训练控制策略，无需重新训练或（原文在此处截断）

    arXiv:2609.25889v2 Announce Type: replace-cross  Abstract: AI-based autonomous agents, typically hosted at data centers, must acquire state information from robots or edge devices in order to issue informed control decisions. Managing uncertainty about the state is particularly consequential in safety-critical settings, in which average-case guarantees are insufficient. In this context, we study a sequential decision maker process that jointly decides which actions to take and when to probe given access to an arbitrary state prediction model. We propose online conformal state probing (OCSP), an action and probing policy that certifies worst-case reliability levels without relying on distributional assumptions. OCSP is designed to provably control the missed query error (MQE), i.e., the fraction of instances where probing would have been beneficial, while minimizing the probing rate. OCSP can be applied to existing pre-trained value-based control policies without requiring retraining or
    
[^342]: QwenVLConnector：一个用于细粒度临床感知与文本生成的快速统一医学视觉语言模型聊天机器人

    QwenVLConnector: A Fast, Unified Medical VLM Chatbot for Fine-Grained Clinical Perception and Text Generation

    [https://arxiv.org/abs/2609.23139](https://arxiv.org/abs/2609.23139)

    提出基于Qwen2.5-VL的医学聊天机器人QwenVLConnector，通过轻量级多层Connector在单一next-token目标下统一分类、检测、计数、回归和报告生成等多种细粒度临床感知任务，在FLARE-2D上显著提升检测F1（0.55→0.85）和分类性能。

    

    大多数医学视觉语言模型（VLM）擅长开放式报告生成和视觉问答（VQA），但在统一界面下对结构化、细粒度临床感知的支持有限。我们提出了QwenVLConnector，一个基于Qwen2.5-VL的医学聊天机器人，它在单一的next-token预测目标下统一了分类、多标签分类、文本化检测、计数、回归和自由格式报告生成任务。我们的关键组件是一个轻量级的密集多层Connector，它聚合低层和高层视觉特征，通过预训练的视觉Merger进行对齐，并将它们与最终视觉表示融合，且不增加序列长度。这种设计在保持效率的同时，用互补的空间和语义线索丰富了视觉token。在FLARE-2D数据集上，QwenVLConnector将检测F1分数从0.55提升到0.85，将单标签分类性能从0.37提升到0.51，并提升了报告生成的GREEN分数。

    arXiv:2609.23139v1 Announce Type: cross  Abstract: Most medical vision-language models (VLMs) excel at open-ended report generation and VQA but provide limited support for structured, fine-grained clinical perception within a unified interface. We present QwenVLConnector, a Qwen2.5-VL-based medical chatbot that unifies classification, multi-label classification, textualized detection, counting, regression, and free-form report generation under a single next-token objective. Our key component is a lightweight dense multi-layer Connector that aggregates low- and high-level visual features, aligns them through the pretrained vision Merger, and fuses them with the final visual representation without increasing sequence length. This design enriches visual tokens with complementary spatial and semantic cues while preserving efficiency. On FLARE-2D, QwenVLConnector improves detection F1 from 0.55 to 0.85, raises single-label classification from 0.37 to 0.51, and boosts report-generation GREEN
    
[^343]: 超越“ChatGPT会犯错”：设计干预措施以支持AI辅助工作中的元认知监控

    Beyond "ChatGPT Can Make Mistakes": Designing Interventions to Support Metacognitive Monitoring in AI-Assisted Work

    [https://arxiv.org/abs/2609.17065](https://arxiv.org/abs/2609.17065)

    本研究构建了AI辅助工作中元认知监控干预措施的设计空间，并通过917人的实验发现可靠性卡片和对比回复能有效减少用户的估计误差和过度自信、提升信心辨别力。

    

    AI辅助对用户提出了元认知要求，用户必须同时判断自身能力和系统能力。然而，设计者在选择何种干预措施、将其放置在何处以及如何判断其是否有效方面缺乏比较性证据。我们从11位专家那里收集了30种干预措施，并结合先前的工作，将其组织成一个包含时间（干预何时起作用）、层级（判断谁的能力）和来源（谁提供监控线索）三个维度的设计空间。一项被试间实验（N=917；12个规划与组织问题）将每任务可靠性卡片、对比回复、暂停点和问题后反思与基线LLM助手进行了比较。结果显示，可靠性卡片和对比回复减少了估计误差和过度自信，并提高了总体信心辨别力，但未发现任务表现的改善或平均项目内辨别力的提升。我们贡献了一套共享词汇、一个设计空间以及关于哪些干预措施有效的实证证据。

    arXiv:2609.17065v1 Announce Type: cross  Abstract: AI assistance places a metacognitive demand on users, who must judge their own competence and the system's. Yet designers lack comparative evidence on which interventions to choose, where to place them, and how to tell whether they worked. We elicited 30 interventions from 11 experts and, with prior work, organized them into a design space of time (when an intervention acts), level (whose competence is judged), and source (who supplies the monitoring cue). A between-subjects experiment (N = 917; 12 planning-and-organizing problems) compared a per-task reliability card, contrasting replies, pause points, and post-problem reflection against a baseline LLM assistant. Reliability cards and contrasting replies reduced estimation error and overconfidence and increased aggregate confidence discrimination. No task-performance improvement or average within-item discrimination gain was established. We contribute a shared vocabulary, a design spa
    
[^344]: 通用人工智能中的自适应纠缠博弈模块

    Adaptive Entangled Game Modules in Artificial General Intelligence

    [https://arxiv.org/abs/2609.09226](https://arxiv.org/abs/2609.09226)

    该论文提出基于广义行为智能非局域概率波方程的框架，通过对中国股市数据实证发现自适应纠缠博弈模式可解释89%的决策行为，从而间接支持大脑非局域纠缠神经纤维假说。

    

    我们引入了一个概率波框架，用于建模相互作用的自适应智能体的集体行为，并通过广义行为智能（GBI）非局域概率波方程推导出可检验的本征模。该框架以分析性机制捕获了广泛的人类智能行为，并通过集体交易者行为提供了一种间接检验大脑中Liu-Chen-Ao（LCA）非局域纠缠神经纤维假说的方法。我们对中国股票市场日内交易数据的实证分析表明，自适应纠缠博弈模式解释了82-94%（总体为89%）的观察到的决策模式，这与基于独立理性主体的新古典金融学预测形成鲜明对比。此外，2-12%的行为表现出对日内新闻、事件和环境的适应，其特征为双均衡状态和参考点的突然转变，而纯独立模式则……

    arXiv:2609.09226v1 Announce Type: cross  Abstract: We introduce a probability-wave framework for modeling the collective behavior of interacting adaptive agents, deriving testable eigenmodes through a generalized behavioral intelligence (GBI) nonlocal probability-wave equation. This framework captures a broad range of human intelligence behaviors with analytical mechanisms and offers an indirect method to examine the Liu-Chen-Ao (LCA) hypothesis of nonlocal entangled nerve fibers in the brain through collective trader behaviors. Our empirical analysis of Chinese intraday stock market data demonstrates that adaptive entangled game modes explain 82-94% (89% overall) of observed decision patterns, a sharp contrast to the predictions of neoclassical finance based on independent rational agents. Moreover, 2-12% of behaviors show adaption to intraday news, events, and environments, characterized by dual equilibrium states and abrupt reference point shifts, while purely independent modes occu
    
[^345]: 规范颜色作为透视视觉编码器与视觉语言模型中概念可解码性的透镜

    Canonical Color as a Lens into Concept Decodability in Vision Encoders and VLMs

    [https://arxiv.org/abs/2609.09124](https://arxiv.org/abs/2609.09124)

    本文以规范颜色为受控探针，发现视觉编码器即使面对灰度图像也能线性解码规范颜色信息，且该信息与物体身份概念相关联，同时VLM后训练会对视觉编码器中的颜色可解码性产生显著影响。

    

    视觉编码器为视觉-语言模型构建图像输入的表示。这种表示中包含多少概念性信息（相对于直接可见的信息）？我们使用规范颜色作为一个受控测试案例，探究视觉编码器是否能将规范颜色信息线性可及，即使颜色已从输入图像中移除。我们构建了一个包含具有规范颜色物体的数据集，并使用彩色和灰度图像对视觉编码器中的颜色信息和物体身份信息进行探测。我们发现，规范颜色在灰度图像中仍然可解码，且与预测的物体身份相关联，表明二者之间存在概念性联系。将这一分析扩展到完整的视觉语言模型（VLM），我们发现VLM的后训练对视觉编码器中的颜色可解码性会产生惊人程度的影响。总体而言，规范颜色提供了一个有用且可控的透镜，用于追踪视觉表征中物体层面的概念语义信息。

    arXiv:2609.09124v1 Announce Type: cross  Abstract: Visual encoders construct a representation of the image input for Vision-Language models. How much conceptual, as opposed to immediately visible, information does this representation contain? We use canonical color as a controlled test case to ask whether vision encoders make canonical-color information linearly accessible, even when color is removed from the input image. We construct a dataset of objects with canonical colors, and probe vision encoders for both color and object identity using color and grayscale images. We find that canonical color remains decodable from grayscale images, and is tied to predicted object identity, indicating a conceptual link. Extending this analysis to full VLMs, we find that VLM post-training can have a surprisingly large effect on color decodability in the vision encoder. Overall, canonical color provides a usefully controllable lens for tracing object-level conceptual semantic information in vision
    
[^346]: 对称性与因果性：超越独立同分布数据的因果效应识别

    Symmetries and Causality: Causal Effect Identification Beyond IID Data

    [https://arxiv.org/abs/2609.03697](https://arxiv.org/abs/2609.03697)

    该论文提出了一种基于使因果机制保持不变的数据对称性的因果推理形式化数学语言，能够统一并大幅扩展因果效应识别的范围，使其超越独立同分布数据的限制，处理do-算子或软干预无法刻画的复杂因果查询。

    

    在自然科学中，对称性和因果关系无处不在。然而对于复杂的机器学习任务，如强化学习中的世界建模，它们似乎难以被有效利用。我们提出了一种基于数据对称性的统计系统形式化描述方法，其中对称性使因果机制保持不变。由此产生了一种抽象、简洁且通用的因果推理数学语言。本文提供了模型和查询的形式化描述以构建这一语言，并给出了在该形式体系内从数据中进行数学严谨识别所需的形式化基础设施和策略。该方法再现并符合关于独立同分布（IID）数据以及实验与非实验数据迁移的标准理论结果。但其主要目的是统一并大幅扩展因果推理的范围——超越独立同分布数据的限制，并处理do-算子或软干预等传统方法无法刻画的复杂因果查询。

    arXiv:2609.03697v1 Announce Type: cross  Abstract: In the natural sciences, symmetries and cause-effect relationships are ubiquitous. Yet for complex machine-learning tasks, like world-modeling in reinforcement learning, they appear difficult to harness. We propose a formal description of statistical systems based on symmetries in data leaving causal mechanisms invariant. The result is an abstract, simple and general mathematical language for causal reasoning. This paper provides formal descriptions of models and queries, setting up this language, and the formal infrastructure and strategies for their mathematically rigorous identification from data within this formalism. This approach reproduces and matches standard theoretical results on IID data and transport of experimental and non-experimental data. But its main purpose is to unify and substantially extend the scope of causal reasoning, in going beyond IID data and in approaching complex causal queries not captured by do- or soft-
    
[^347]: post-graph-rag：一个PostgreSQL原生的双时态图RAG引擎，在综合阶段进行时间锚定

    post-graph-rag: A PostgreSQL-Native Bi-Temporal Graph RAG Engine with Temporal Grounding at Synthesis

    [https://arxiv.org/abs/2608.24921](https://arxiv.org/abs/2608.24921)

    该论文提出post-graph-rag，一个开源的PostgreSQL原生双时态图RAG引擎，通过将向量搜索、图遍历与文档存储统一到单一数据库、在写入前验证抽取输出质量、并利用双时态层区分事实成立时间与系统认知时间，解决了传统图RAG在基础设施、数据质量和时间处理上的三大痛点。

    

    图RAG能够连接单一段落无法表述的事实，但现有实现需要付出三重代价：在基础设施上，需要保持向量存储、图数据库和文档存储三者的同步；在质量上，从不拒绝抽取器输出的流水线会存储毫无断言价值的边；在时间维度上，只会不断累积的图将已被取代的事实与当前事实等同对待。post-graph-rag是一个针对这三重问题的开源引擎。带有嵌入向量的文本块、规范实体图和社区摘要都存放在同一个PostgreSQL数据库中，使用pgvector进行搜索，使用边表进行遍历。抽取输出在写入前经过验证：模糊谓词、代词名称和裸数量会被拒绝，谓词规范化到可选词表上，实体解析为每个规范名称对应一个顶点，否定陈述将肯定谓词保留在否定标志之下。双时态层记录一个关系何时成立以及系统何时相信该关系……

    arXiv:2608.24921v2 Announce Type: replace  Abstract: Graph RAG connects facts no single passage states, but implementations pay three times: in infrastructure, keeping vector store, graph database and document store in sync; in quality, because a pipeline that never refuses extractor output stores edges that assert nothing; and over time, because a graph that only accumulates treats superseded and current facts alike.   post-graph-rag is an open-source engine addressing all three. Chunks with embeddings, a canonical entity graph and community summaries live in one PostgreSQL database, with pgvector for search and edge tables for traversal. Extraction output is validated before writing: vague predicates, pronominal names and bare quantities are rejected, predicates normalise onto an optional vocabulary, entities resolve to one vertex per canonical name, and denials keep the positive predicate under a negation flag. A bi-temporal layer records when a relation held and when the system bel
    
[^348]: 基于文献信息环境上下文的EEG情感状态神经地理空间建模

    Neuro-Geospatial Modelling of EEG Affective States Using Literature-Informed Environmental Context

    [https://arxiv.org/abs/2608.20807](https://arxiv.org/abs/2608.20807)

    本文提出了一种双塔架构，利用文献信息环境先验作为辅助地理空间模态，在缺乏个体暴露数据时提升EEG情感状态分类性能，并通过多种控制实验验证其有效性。

    

    环境暴露（如空气污染和绿化）与情感和认知结果相关，但EEG和环境数据集很少联合地理参考。我们研究了当个体水平暴露数据不可用时，文献信息环境先验能否作为EEG情感状态分类的辅助地理空间模态。我们将EAV基准中的30通道EEG（42名参与者，年龄20-30岁）与源自OpenAQ、Sentinel-2、Sentinel-5P和OpenStreetMap的Astana环境表示相结合。一种双塔架构将EEG-Conformer表示与基于图的环境编码器相结合。由于数据集未共同注册，环境上下文被视为文献信息先验而非测量暴露。我们进行了受试者水平的重复分割、置换和标签洗牌控制、剂量-反应逆转以及领域验证。

    arXiv:2608.20807v1 Announce Type: new  Abstract: Environmental exposures such as air pollution and greenness have been associated with affective and cognitive outcomes, but EEG and environmental datasets are rarely jointly georeferenced. We investigate whether literature-informed environmental priors can serve as an auxiliary geospatial modality for EEG-based affective-state classification when individual-level exposure data are unavailable. We combine 30-channel EEG from the EAV benchmark (42 participants, aged 20-30 years) with environmental representations derived from OpenAQ, Sentinel-2, Sentinel-5P, and OpenStreetMap data for Astana. A dual-tower architecture combines EEG-Conformer representations with a graph-based environmental encoder. Because the datasets are not co-registered, environmental context is treated as a literature-informed prior rather than measured exposure. Subject-level repeated splits, permutation and label-shuffling controls, dose-response reversal, and domain
    
[^349]: 开放权重掩蔽内省：衡量语言模型能报告自身计算的什么

    Open-Weight Masked Introspection: Measuring What Language Models Can Report About Their Own Computation

    [https://arxiv.org/abs/2608.20569](https://arxiv.org/abs/2608.20569)

    该研究构建了OWMI框架，在八个开放权重模型上进行78,000多次测量，发现这些模型无法内省自身计算状态，其报告与随机猜测无异。

    

    arXiv:2608.20569v1 公告类型：新 摘要：前沿模型能否内省其内部状态？最近的研究表明，在特定条件下，足够复杂的模型能够审计其内部，指出变化之处，并自信地报告。我们在来自七个家族的八个开放权重模型上测试了这一说法，发现没有这种能力：当被问及其自身计算是否被改变时，没有一个模型的回答优于随机水平。为了测试这一点，我们构建了开放权重掩蔽内省（OWMI）框架，该框架干预残差流站点、注意力头和稀疏自编码器特征，然后在答案必须击败的零假设条件下询问模型关于变化的情况：未做任何改变的模拟运行、影响匹配的随机扰动，以及仅看到可见输出的纯文本观察者。在超过78,000次测量中，没有任何模型的报告能区分真实干预与模拟干预，优于随机水平（AUROC约0.5007），且等价性检验...

    arXiv:2608.20569v1 Announce Type: new  Abstract: Are frontier models able to introspect about their internal states? Recent work suggests that under certain conditions a complex enough model can audit its own internals, call out what changed, and report back confidently about it. We tested that claim on eight open-weight models from seven families and found no such ability: asked whether their own computation had been altered, none answered better than chance. To test it we built Open-Weight Masked Introspection (OWMI), a framework that intervenes on residual-stream sites, attention heads and sparse-autoencoder features, then interrogates the model about the change against the null conditions an answer has to beat: sham runs where nothing was altered, impact-matched random perturbations, and a text-only observer that sees only the visible output.   Over 78,000 measurements, no model's report discriminates a real intervention from a sham beyond chance (AUROC ~0.5007), and an equivalence
    
[^350]: SCAPE：基于场景条件的仿真增强策略评估

    SCAPE: Scenario-Conditioned Simulation-Augmented Policy Evaluation

    [https://arxiv.org/abs/2608.19425](https://arxiv.org/abs/2608.19425)

    本文提出SCAPE框架，通过校正仿真标签偏差并利用有限配对样本和大规模仿真数据，实现了对机器人策略在特定场景下真实性能的精准预测，克服了传统平均性能评估的局限性。

    

    arXiv:2608.19425v1 公告类型：交叉  摘要：可靠的性能评估是在真实世界条件下部署机器人学习策略的核心瓶颈。真实世界测试虽然可靠，但成本高昂且难以扩展，而基于仿真的测试易于扩展，却不可避免地受到仿真到现实差距的影响。现有的仿真增强方法将有限的真实世界运行数据与大量的仿真代理数据相结合，但侧重于在初始条件和部署设置上平均的性能表现。这种总体层面的平均值掩盖了场景特定的差异，对于策略在何时何地可以安全部署提供的指导有限。我们提出了SCAPE，一种基于场景条件的仿真增强策略评估框架，利用有限的成对仿真与真实样本以及大规模仿真运行数据，预测场景条件下的真实世界策略性能。SCAPE在训练预测模型之前，先校正仿真标签中的仿真到现实偏差。

    arXiv:2608.19425v1 Announce Type: cross  Abstract: Reliable performance evaluation is a central bottleneck for deploying robot-learning policies in real-world conditions. Real-world testing is faithful but costly and difficult to scale, whereas simulation-based testing scales easily but is inevitably biased by the sim-to-real gap. Existing simulation-augmented methods combine limited real-world rollouts with abundant simulation proxies, but focus on performance averaged over initial conditions and deployment settings. Such population-level averages obscure scenario-specific variation and provide limited guidance about when and where a policy can be safely deployed. We propose SCAPE, a scenario-conditioned simulation-augmented policy evaluation framework that predicts scenario-conditioned real-world policy performance using limited paired sim-and-real samples and large-scale simulation rollouts. SCAPE corrects sim-to-real bias in simulation labels before training the prediction model an
    
[^351]: ReCBM：面向概念瓶颈模型的不确定性门控关系推理

    ReCBM: Uncertainty-Gated Relational Reasoning for Concept Bottleneck Models

    [https://arxiv.org/abs/2608.10004](https://arxiv.org/abs/2608.10004)

    ReCBM提出了一个不确定性门控的关系推理框架，通过在概念瓶颈中引入共现、蕴含和互斥等语义概念关系，并利用不确定性调节概念间的证据交换与贡献，从而提升概念瓶颈模型在不可靠概念状态下的推理鲁棒性。

    

    概念瓶颈模型（CBM）通过将预测建立在人类可理解的概念之上，提供了一个可解释的框架，支持语义检查和测试时干预。近期的变体通过更丰富的概念表示、不确定性估计和依赖关系建模对CBM进行了改进。然而，在不可靠概念状态下的鲁棒推理仍未得到充分探索。缺乏这种推理时，误导性的语义证据可能会通过瓶颈传播，从而损害解释和下游预测。为解决这一问题，我们提出了ReCBM，一个面向CBM的不确定性门控关系推理框架。ReCBM在瓶颈中引入了语义定义的概念关系，并利用不确定性来指导这些关系的细化。通过对共现、蕴含和互斥关系进行建模，ReCBM明确了证据如何在概念之间交换，同时不确定性在此过程中调节每个概念的贡献。

    arXiv:2608.10004v2 Announce Type: replace  Abstract: Concept Bottleneck Models (CBMs) provide an interpretable framework by grounding predictions in human-understandable concepts, enabling semantic inspection and test-time intervention. Recent variants have improved CBMs through richer concept representations, uncertainty estimation, and dependency modeling. However, robust reasoning under unreliable concept states remains underexplored. Without such reasoning, misleading semantic evidence can propagate through the bottleneck, compromising both explanations and downstream predictions. To address this issue, we propose ReCBM, an uncertainty-gated relational reasoning framework for CBMs. ReCBM introduces semantically defined concept relations into the bottleneck and uses uncertainty to guide their refinement. By modeling co-occurrence, implication, and exclusion, ReCBM specifies how evidence is exchanged across concepts, while uncertainty modulates the contribution of each concept during
    
[^352]: AI预报集合是否采样了正确的条件分布？

    Do AI Forecast Ensembles Sample the Correct Conditional Distribution?

    [https://arxiv.org/abs/2608.08954](https://arxiv.org/abs/2608.08954)

    该研究首次系统检验了AI集合预报的联合采样正确性，发现扩散模型虽在边缘上技巧为正，但联合空间结构差于气候态抽样，并提出基于打乱置换的分解方法与变差函数分数来诊断能量分数无法察觉的这一结构性缺陷。

    

    集合预报旨在对结果的条件分布进行采样；然而AI预报集合在联合意义上是否正确地做到了这一点，很大程度上尚未得到检验。我们训练了一个扩散模型，用于美国东海岸八个验潮站的概率性次季节沿海海平面预报，其中海平面数据来自再分析资料，结果发现边缘预报质量与联合预报质量相互脱节：在边缘意义上，每个站点和每个预报时效均具有正技巧，但其联合空间结构却比气候态抽样更差。基于打乱（shuffle）的置换分解方法揭示，这一失败在能量分数下不可见，但可被变差函数分数检测到。跨越0.7至170等效年的Lorenz-96实验表明，无论训练数据量大小，这一差距始终存在，并且可由线性基线模型复现，这表明所学分布存在结构性缺陷。动力学集合预报未能复现这一失败，而确定性仿真器（摘要在此处截断）

    arXiv:2608.08954v2 Announce Type: replace-cross  Abstract: Ensemble forecasting aims to sample the conditional distribution of outcomes; whether AI forecast ensembles do this correctly in a joint sense remains largely untested. We train a diffusion model for probabilistic subseasonal coastal sea level forecasts at eight US East Coast tide gauge stations, with sea level derived from reanalysis, and find that marginal and joint forecast quality decouple: positive skill at every station and lead time marginally, while joint spatial structure is worse than climatological draws. A shuffle-based permutation decomposition reveals this failure is invisible to the energy score but detected by the variogram score. Lorenz-96 experiments across 0.7-170 equivalent years show the gap persists regardless of training volume and is reproduced by a linear baseline, indicating structural inadequacy of the learned distribution. A dynamical ensemble does not replicate the failure while a deterministic emul
    
[^353]: 抽象的消解：抵制AI研究社群中的异化与无根基抽象

    Abstracted Away: Resisting Alienation and Ungrounded Abstraction in AI Research Communities

    [https://arxiv.org/abs/2608.08408](https://arxiv.org/abs/2608.08408)

    论文指出计算性AI研究中的抽象实践通过与物质现实拉开距离的机制导致研究者异化，三位职业早期的批判性AI研究者基于自身被忽视与被象征性利用的经历，呼吁AI研究社群抵制脱离现实根基的抽象。

    

    计算性AI研究中的抽象逻辑常常将重要的知识形式与批判性反思排挤到边缘：主流的合法性标准脱离了伤害亲历者的生活经验；工作的目标与将其付诸实施的实践相脱节；职业发展的需求挤占了批判性反思的空间。尽管此前学术界和面向社区的努力已经试图将这些常见做法重新情境化并提出挑战，但人们接触社会技术危害与认知不公正的情况依然持续存在。作为三位职业早期的批判性AI研究者，我们将这种经历体验为一种异化：在自己的研究社群中感到自己是局外人。这种异化表现为我们背景中的某些方面被忽视，而另一些方面则被象征性地利用。我们认为，我们的异化是通过与抽象机制相似的方式发生的——即通过与相关的物质现实拉开距离。除了抽象作为计算性AI研究的基础性实践所发挥的作用之外……（原文摘要在此处被截断）

    arXiv:2608.08408v2 Announce Type: replace-cross  Abstract: Logics of abstraction in computational AI research often push important forms of knowledge and reflection aside: dominant standards of legitimacy separate from lived experience of harm; the goals of work misalign with the practices that operationalize them; and career demands crowd out critical reflection. Even as prior academic and community-oriented efforts have sought to recontextualize and challenge common practices, exposure to sociotechnical harms and epistemic injustice persists. As three early-career critical AI researchers, we experienced this as alienation: feeling like outsiders in our research communities. This alienation has involved having some aspects of our backgrounds overlooked and others tokenized. We argue our alienation occurred through mechanisms that mirror abstraction by creating distance from relevant material realities. Beyond abstraction's role in computational AI research as a foundational practice s
    
[^354]: TongGuOCR：一种面向中文历史文献的布局感知与词元增强OCR多模态大语言模型

    TongGuOCR: A Layout-Aware and Token-Augmented OCR MLLM for Chinese Historical Documents

    [https://arxiv.org/abs/2608.07917](https://arxiv.org/abs/2608.07917)

    提出了TongGuOCR——一种布局感知与词元增强的多模态大语言模型，通过布局感知预处理与词元增强识别两大创新模块，有效解决了中文历史文献OCR中复杂版面、生僻字和阅读顺序带来的识别难题。

    

    中文历史文献保存着宝贵的文化遗产，但许多藏品至今仍仅以扫描页面图像的形式提供访问，这阻碍了全文检索、校勘整理以及计算分析。光学字符识别（OCR）可以弥合这一差距，但由于历史文献通常包含复杂的版面布局、生僻字以及非平凡的阅读顺序，准确的转录仍然充满挑战。我们提出了TongGuOCR，一种面向中文历史文献OCR的布局感知与词元增强的多模态大语言模型（MLLM）。首先，布局感知预处理模块构建并精炼局部连贯的识别块，在保留局部上下文的同时减少跨区域的干扰。其次，词元增强识别模块在两个互补的层面对转录目标进行增强：字符级词表扩展为每个生僻字形提供直接的单词元表示并缩短其解码……

    arXiv:2608.07917v3 Announce Type: replace  Abstract: Chinese historical documents preserve valuable cultural heritage, but many collections remain accessible only as scanned page images, preventing full-text retrieval, collation, and computational analysis. Optical character recognition (OCR) can bridge this gap, but accurate transcription remains challenging because historical documents often contain complex layouts, rare characters, and nontrivial reading orders. We propose TongGuOCR, a layout-aware and token-augmented multimodal large language model (MLLM) for OCR of Chinese historical documents. First, a Layout-Aware Preprocessing module constructs and refines locally coherent recognition blocks to preserve local context while reducing interference across regions. Second, a Token-Augmented Recognition module augments the transcription target at two complementary levels: character-level vocabulary expansion gives each rare glyph a direct one-token representation and shortens its dec
    
[^355]: 持续型大语言模型智能体中的可控记忆干扰

    Controlled Memory Interference in Continual LLM Agents

    [https://arxiv.org/abs/2608.07622](https://arxiv.org/abs/2608.07622)

    该论文提出可控记忆干扰（CMI）诊断框架，揭示在持续型LLM智能体的记忆演化中，良性积累影响有限，而关系特异性干扰会显著抑制记忆更新可塑性且几乎无稳定性收益。

    

    长期记忆使AI智能体能够在不同会话之间保持连续性、实现个性化行为，并通过积累的经验不断演化。然而，记忆演化并非仅仅是存储更多信息的过程：新经验可能会强化、修改或干扰现有的记忆状态。现有系统主要强调记忆构建和基于相关性的检索，但多条记忆可能同时保持相关性，却在状态、时间有效性或权威性上存在差异。我们提出了可控记忆干扰（CMI），这是一个受控诊断与数据生成框架，用于研究智能体记忆在不同记忆关系下如何演化。在受控记忆演化实验中，良性积累的影响有限，而关系特异性的干扰会显著抑制所测得的更新可塑性，且几乎没有带来稳定性方面的收益。在组合诊断中，成功需要同时检索指定……（原文摘要在此处截断）

    arXiv:2608.07622v2 Announce Type: replace  Abstract: Long-term memory enables AI agents to maintain continuity across sessions, personalize behavior, and evolve through accumulated experience. Yet memory evolution is not simply a process of storing more information: new experiences may reinforce, revise, or interfere with existing memory states. Existing systems mainly emphasize memory construction and relevance-based retrieval, but several memories may remain simultaneously relevant while differing in state, temporal validity, or authority. We introduce Controlled Memory Interference (CMI), a controlled diagnostic and data-generation framework for studying how agent memory evolves under different memory relationships. Across controlled memory evolution, benign accumulation has limited effects, whereas relationship-specific interference sharply suppresses measured update plasticity with little stability gain. In the composition diagnostic, success requires both retrieval of the designa
    
[^356]: DisMix：为鲁棒医学图像分类生成序数感知的Mixup增强

    DisMix: Generating Order-Aware Mixup Augmentations for Robust Medical Image Classification

    [https://arxiv.org/abs/2608.04652](https://arxiv.org/abs/2608.04652)

    DisMix提出了一种序数感知的mixup数据增强框架，通过双码本VQ-VAE将序数与非序数特征解耦并分别混合，从而在医学疾病分级等序数分类任务中显著提升了分类的鲁棒性与性能。

    

    图像混合是一种被广泛采用的数据增强策略，然而它并不适用于诸如医学疾病分级这类序数分类任务，因为此类任务的标签编码了严重程度的递进关系。标准mixup通过不加区分地将疾病严重程度线索（序数）与外观层面的变化（非序数）混合在一起，所产生的样本会扭曲临床严重程度分级所依赖的序数结构本身。我们提出了DisMix，一个面向序数分类的序数感知mixup框架。DisMix通过双码本VQ-VAE将序数特征与非序数特征解耦，使每个子空间能够独立进行混合：序数编码被插值以生成有意义的中等级别，而非序数编码则被变化以引入外观多样性，同时不破坏序数信号。在四个医学影像数据集上，DisMix在与六种图像mixup基线（结合六种序数学习方法）的对比中展现出最佳的综合性能。

    arXiv:2608.04652v3 Announce Type: replace-cross  Abstract: Image mixup is a widely adopted data augmentation strategy, yet it is ill-suited for ordinal classification tasks such as medical disease grading, where labels encode a progression of severity. By indiscriminately blending disease-severity cues (ordinal) with appearance-level variation (non-ordinal), standard mixup produces samples that distort the very ordinal structure that underpins clinical severity grading. We introduce DisMix, an order-aware mixup framework for ordinal classification. DisMix disentangles ordinal and non-ordinal features via a dual-codebook VQ-VAE, allowing each subspace to be mixed independently: ordinal codes are interpolated to produce meaningful intermediate ranks, while non-ordinal codes are varied to introduce appearance diversity without corrupting the ordinal signal. Across four medical imaging datasets, DisMix shows the best aggregate performance among six image mixup baselines paired with six ord
    
[^357]: 语言平等是有代价的：对欧盟24+语言的多轮LLM性能的系统性研究

    Language Equality has a Price: A Systematic Investigation of Multi-turn LLM Performance for EU-24+

    [https://arxiv.org/abs/2608.01395](https://arxiv.org/abs/2608.01395)

    该研究通过30种语言的多轮自我对弈对话游戏系统评估发现，没有开源LLM能很好地覆盖欧盟24种官方语言，商业系统即使在小语种（公开网络文本少四个数量级）中仍保持领先，证明语言平等可以实现，但无法仅依靠公开爬取的数据达成。

    

    我们将大型语言模型（LLM）评估为语言智能体，让其在自我对弈中玩目标导向的对话游戏，覆盖30种语言：即24种欧盟官方语言加上另外六种语言。与静态评估或基于偏好的评估不同，这一范式是多轮的、无需参考答案且可程序化评分的；由于游戏机制与语言无关，只需对一组固定的游戏文件进行本地化和验证即可扩展到新语言，无需编写参考答案。在评估九个开源权重模型和商业LLM后，我们发现没有任何开源模型能很好地覆盖欧盟24种官方语言：在每一种官方语言中，两个商业系统的得分都超过所有开源模型，而其中最弱的两个模型在欧盟24种语言上的平均得分低于40分。即使在公开网络文本少四个数量级的语言中，商业系统仍保持领先，这表明语言上的平等是可以实现的，但仅靠公开网络爬取的数据是不够的。模型的母语区域会为其带来提升……

    arXiv:2608.01395v2 Announce Type: replace-cross  Abstract: We evaluate large language models (LLMs) as language agents playing goal-directed dialogue games in self-play across 30 languages: the 24 official EU languages plus six others. Unlike static or preference-based evaluation, this paradigm is multi-turn, reference-free and programmatically scored, and because the game mechanics are language-agnostic it extends to a new language by localising and verifying a fixed set of game files, without authoring reference answers. Evaluating nine open-weight and commercial LLMs, we find that no open-weight model covers the EU-24 well: in every official language both commercial systems outscore every open-weight model, and the two weakest average below 40 points across the EU-24. The commercial systems stay ahead even in languages with four orders of magnitude less public web text, showing that linguistic parity is achievable, but not from public crawls alone. A model's home region lifts it wit
    
[^358]: DASH：用于自动化贝叶斯优化的解耦式自适应代理模型-采集函数框架

    DASH: Decoupled Adaptive Surrogate - Acquisition Harness for Automated Bayesian Optimization

    [https://arxiv.org/abs/2608.00641](https://arxiv.org/abs/2608.00641)

    提出DASHBO框架，通过独立的数据驱动控制器与上下文驱动控制器分别自适应调整贝叶斯优化中的代理模型和采集函数，解决了现有AutoBO方法中组件适配不匹配或角色混淆的瓶颈问题。

    

    贝叶斯优化（BO）依赖于代理模型和采集函数，然而最合适的选择会因任务和优化阶段的不同而变化。自动化贝叶斯优化（AutoBO）通过在线调整BO组件来应对这种多变性。然而，现有的AutoBO方法要么只调整其中一个组件，导致另一个组件不匹配并形成瓶颈；要么在共享准则下联合选择“代理模型-采集函数”组合，忽视了它们各自不同的角色：代理模型的自适应应当是数据驱动的，而采集函数的自适应应当是上下文驱动的。在本文中，我们提出了DASHBO（Decoupled Adaptation of Surrogates and Acquisitions in LLM-Harnessed Bayesian Optimization，LLM辅助贝叶斯优化中代理模型与采集函数的解耦自适应），这是一个通过独立控制器分别调整代理模型和采集策略的框架。其数据驱动的代理模型控制器融合了多种不同的模型，并基于最近的样本外预测性能稳健地更新各模型的权重……

    arXiv:2608.00641v3 Announce Type: replace  Abstract: Bayesian optimization (BO) relies on a surrogate model and an acquisition function, yet the most suitable choices vary across tasks and optimization stages. Automated Bayesian optimization (AutoBO) addresses this variability by adapting BO components online. However, existing AutoBO methods either adapt one component, leaving the other mismatched and creating a bottleneck, or jointly select surrogate--acquisition pairs under a shared criterion, overlooking their distinct roles: surrogate adaptation should be data-driven, while acquisition adaptation should be context-driven. In this paper, we propose DASHBO (Decoupled Adaptation of Surrogates and Acquisitions in LLM-Harnessed Bayesian Optimization), a framework that adapts the surrogate model and acquisition strategy through separate controllers. Its data-driven surrogate controller combines diverse models and robustly updates their weights based on recent out-of-sample predictive pe
    
[^359]: 关于回归类问题中相关特征子集与子空间的联合同步学习

    On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems

    [https://arxiv.org/abs/2607.28080](https://arxiv.org/abs/2607.28080)

    该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。

    

    计算或内存中的二次成本限制了高维回归与降维的发展。我们提出熵最优流形回归（EOMR），它联合学习一个共享的特征子集和特定于局部状态的回归子空间。熵正则化的softmax权重平滑地融合局部仿射回归，以建模非线性与非平稳关系。在连续响应推断下，局部秩一足以在紧集上一致逼近任何连续标量响应。对于任意特征子集，EOMR能够逼近最坏情况下的误差下界，即在该特征上取值一致的输入之间的最大响应差的一半。我们证明了K个局部仿射状态能以一致误差O(K^{-2/s})逼近训练期间所选s个特征的平滑函数。在这些坐标下尺度与曲率固定时，该误差界与完整特征空间维度D无关，即使在完整的……（摘要截断）

    arXiv:2607.28080v3 Announce Type: replace-cross  Abstract: Quadratic costs in computation or memory limit high-dimensional regression and dimension reduction. We introduce entropy-optimal manifold regression (EOMR), which jointly learns a shared feature subset and regime-specific regression subspaces. Entropy-regularized softmax weights smoothly blend local affine regressions to model nonlinear and nonstationary relationships. With continuous-response inference, local rank one suffices to approximate any continuous scalar response uniformly on a compact domain. For any feature subset, EOMR can approach the worst-case error floor of half the largest response difference between inputs agreeing on those features. We prove that $K$ local affine regimes approximate smooth functions of the $s$ features selected during training with uniform error $O(K^{-2/s})$. At fixed scale and curvature in those coordinates, the bound is independent of the full feature space dimension $D$, even on the full
    
[^360]: VulAgentRL：基于代码属性图的智能体强化学习跨过程漏洞检测

    VulAgentRL: Detecting Interprocedural Vulnerabilities via Agentic Reinforcement Learning over Code Property Graphs

    [https://arxiv.org/abs/2607.26656](https://arxiv.org/abs/2607.26656)

    VulAgentRL让代码属性图在推理时提供跨过程上下文、在训练时精确验证证据引用，从而为智能体强化学习提供可靠的奖励，实现可靠的跨过程漏洞检测。

    

    现实世界中的漏洞往往跨越多个函数，然而大多数基于学习的检测器对每个函数进行孤立分类：在真实CVE样本上，我们发现71.7%的易受攻击函数需要借助函数之外的证据才能被正确分类。智能体强化学习（RL）可以通过让模型自行收集证据来弥合这一差距，但它缺乏可靠的奖励信号，因为仅基于最终判定结果定义的奖励，可以在不进行任何调查的情况下获得。我们提出了VulAgentRL，一个构建在代码属性图（CPG）之上的、面向跨过程漏洞检测的智能体强化学习框架。CPG在其中扮演双重角色：在推理阶段，策略通过查询CPG获取调用者、被调用者、数据流及其他上下文信息；在训练阶段，同一张图则用于验证策略所引用的证据。由于每个CPG节点都携带持久的整数标识符，这种验证是一种精确的比较……（原文摘要至此截断）

    arXiv:2607.26656v2 Announce Type: replace-cross  Abstract: Real-world vulnerabilities often span multiple functions, yet most learning-based detectors classify each function in isolation: on a sample of real CVEs, we find that 71.7% of vulnerable functions require evidence from outside the function to be classified correctly. Agentic reinforcement learning (RL) could close this gap by enabling a model to gather that evidence itself, but it lacks a reliable reward, since a reward defined on the final verdict alone can be obtained without performing any investigation. We propose VulAgentRL, an agentic RL framework for interprocedural vulnerability detection built on a Code Property Graph (CPG). The CPG serves two roles: at inference time the policy queries it for callers, callees, dataflow, and other context, and at training time the same graph verifies the evidence the policy cites. Because every CPG node carries a persistent integer identifier, this verification is an exact comparison 
    
[^361]: PATS：面向智能体强化学习的策略感知训练脚手架

    PATS: Policy-Aware Training Scaffolding for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2607.21419](https://arxiv.org/abs/2607.21419)

    提出以策略为中心的训练框架 PATS，将技能视为动态训练脚手架，根据最新策略的表现自适应调整 rollout 上下文，既帮助弱策略完成困难任务，又在策略改进后逐步移除冗余指导以避免过度依赖。

    

    在长时程 LLM 智能体强化学习中，弱策略往往会重复类似的失败，产生信息量不足的 rollout 轨迹，从而限制有效的策略优化。现有的以技能为中心的方法通过优化、过滤或内化可复用技能来改进探索，然而这些方法仍然以技能本身为中心，而非针对不断演化的策略设计自适应的训练时支持。为解决这一问题，我们提出一种以策略为中心的训练范式，将技能重新定义为动态的训练脚手架。我们的框架 PATS 将来自最新策略的 rollout 组转化为证据卡片，并利用任务特定的评估来调整后续 rollout 中所使用的上下文。具体的指导帮助弱策略完成具有挑战性的任务；随着策略的改进，冗余的上下文会被修订或移除，以减少对显式指导的依赖，同时保留有用的 rollout 多样性。

    arXiv:2607.21419v3 Announce Type: replace  Abstract: In long-horizon LLM agent reinforcement learning, weak policies often repeat similar failures, producing uninformative rollout trajectories and limiting effective policy optimization. Existing skill-centric methods improve exploration by optimizing, filtering, or internalizing reusable skills. However, they remain centered on the skills themselves rather than being designed as adaptive training-time support for the evolving policy. To address this, we propose a policy-centric training paradigm that reframes skills as a dynamic training scaffold. Our framework, PATS, converts rollout groups from the latest policy into evidence cards and uses task-specific evaluation to adjust the context used in subsequent rollouts. Concrete guidance helps weak policies to complete challenging tasks. As the policy improves, redundant context is revised or removed to reduce reliance on explicit guidance while preserving useful rollout variation. The po
    
[^362]: ITPEval：面向交互式定理证明器的形式化翻译基准测试

    ITPEval: Benchmarking Formal Translation Across Interactive Theorem Provers

    [https://arxiv.org/abs/2607.19407](https://arxiv.org/abs/2607.19407)

    该论文提出了首个跨十个交互式定理证明器的形式化翻译评估基准ITPEval，包含2,634个对齐命题条目、证明语料库以及统一的多ITP验证基础设施，旨在打破形式化证明生态系统的碎片化格局。

    

    形式化定理证明已成为机器学习领域的前沿挑战，然而其生态系统是碎片化的：证明被孤立存储在不兼容的系统之中，这既限制了基于学习的证明器的训练数据，也限制了已验证结果的可移植性。我们提出了ITPEval，一个用于评估跨十个交互式定理证明器（ITP）的自动化形式化命题翻译的基准测试，并附带了涵盖四个证明器的证明语料库。我们的基准测试包含2,634个对齐的命题条目（涵盖90个有向翻译对的26,340条记录）以及74个证明条目（涵盖12个有向对的296条记录），覆盖数学与程序验证领域，并组织为受控层与生态系统层两个层级。我们发布了itpeval，一个统一的多ITP验证基础设施，其状态隔离的后端可保留每个工件的检查语义。我们在四个主要ITP（Lean 4、Rocq、Isabelle等）上的4,680个有向翻译任务中对命题翻译进行了评估。

    arXiv:2607.19407v2 Announce Type: replace  Abstract: Formal theorem proving has emerged as a frontier challenge for machine learning, yet the ecosystem is fragmented: proofs remain siloed across incompatible systems, limiting both training data for learning-based provers and the portability of verified results. We present ITPEval, a benchmark for evaluating automated formal statement translation across ten interactive theorem provers (ITPs), with a complementary four-prover proof corpus. Our benchmark comprises 2,634 aligned statement items (26,340 records across 90 directed translation pairs) and 74 proof items (296 records across 12 directed pairs) spanning mathematics and program verification, organized into controlled and ecosystem tiers. We release itpeval, a unified multi-ITP verification infrastructure with state-isolated backends that preserve per-artifact checking semantics. We evaluate statement translation on 4,680 directed tasks across four major ITPs (Lean 4, Rocq, Isabell
    
[^363]: 稀疏证据亦可奏效：面向多模态视频虚假信息检测的智能体证据寻取方法

    Sparse Evidence Can Suffice: Agentic Evidence Seeking for Multimodal Video Misinformation Detection

    [https://arxiv.org/abs/2607.18080](https://arxiv.org/abs/2607.18080)

    该论文提出SIEVE框架，通过智能体主动寻取稀疏的决策相关证据，将证据获取与真伪验证解耦，从而改进多模态视频虚假信息检测。

    

    多模态视频虚假信息检测通常被构建为一个整体性的视频理解任务，即对整个视频及其相关内容进行一次性处理和判断。然而，现实世界中的虚假信息往往呈现出稀疏且组合式的证据结构：可靠的判断可能仅依赖于少数相互关联的线索，而大部分视频内容所能提供的额外信息十分有限。因此，穷尽式的多模态推理可能引入大量冗余，并掩盖决定性的证据。这促使我们将证据获取与真伪验证进行解耦：先识别稀疏的、与决策相关的线索，然后基于所获取的证据进行真伪判断。据此，我们提出了SIEVE——一个用于多模态视频虚假信息检测的稀疏交互式证据验证（通过提取实现）框架。在该框架中，一个证据寻取智能体主动探索可用的多模态证据并……

    arXiv:2607.18080v3 Announce Type: replace-cross  Abstract: Multimodal video misinformation detection is commonly formulated as a holistic video-understanding task, where the entire video and its associated content are processed and judged in a single pass. However, real-world misinformation often exhibits a sparse and compositional evidence structure: a reliable decision may depend on only a few coupled clues, while most video content contributes limited additional information. Exhaustive multimodal reasoning may therefore introduce substantial redundancy and obscure decisive evidence. This motivates decoupling evidence acquisition from verification: first identifying sparse, decision-relevant clues and then judging veracity based on the acquired evidence. Accordingly, we propose SIEVE, a framework for Sparse Interactive Evidence Verification via Extraction in multimodal video misinformation detection. An evidence-seeking agent actively explores the available multimodal evidence and co
    
[^364]: 上下文访问鸿沟：交互层面的架构作为智能体不平等的补充维度

    The Context Access Divide: Interaction-Level Architecture as a Complementary Dimension of Agentic Inequality

    [https://arxiv.org/abs/2607.08495](https://arxiv.org/abs/2607.08495)

    本文提出“上下文访问鸿沟”（CAD）这一新概念，指出除可用性、质量和数量之外，智能体能否自主检索用户知识库上下文（而非要求用户手动附加文档）这一交互层面的架构差异，构成了智能体不平等的补充维度，并对知识密集型工作者的AI实用性形成定性门槛。

    

    Sharp等人（2025）提出了“智能体不平等”这一框架，用于从可用性、质量和数量三个维度分析人们在获取AI智能体方面的差异。这些个人和组织层面的维度刻画了谁能访问智能体以及以何种能力访问，但并未涉及一个在更细粒度层面运作、具有结构性重要意义的鸿沟：个体交互。两名名义上拥有同等智能体访问权限的用户，可能体验到质量截然不同的AI效用，这取决于系统能够自主地从用户的知识库中检索上下文（动态上下文检索），还是需要用户在每次查询时手动识别并附加相关文档（手动附加）。我们将这一现象称为“上下文访问鸿沟”（Context Access Divide，CAD）。对于其智力资本分布于数万个文件的知识密集型工作者而言，CAD构成了AI实用性的一个定性门槛：低于该门槛，……（原文摘要在此处截断）

    arXiv:2607.08495v2 Announce Type: replace-cross  Abstract: Sharp et al. (2025) introduce "agentic inequality" as a framework for analyzing disparities in access to AI agents across three dimensions: availability, quality, and quantity. These person- and organization-level dimensions characterize who can access agents and at what capability, but do not address a structurally important divide operating at a finer level: the individual interaction. Two users with nominally equivalent agent access may experience qualitatively different AI utility depending on whether the system can autonomously retrieve context from the user's knowledge corpus (Dynamic Context Retrieval) or requires the user to manually identify and attach relevant documents at each query (Manual Attachment). We term this the Context Access Divide (CAD). For knowledge-intensive workers whose intellectual capital spans tens of thousands of files, the CAD constitutes a qualitative threshold in AI usefulness: below it, the co
    
[^365]: 从求解器到研究：大型语言模型驱动的研究前沿形式化数学

    From Solvers to Research: Large Language Model-Driven Formal Mathematics at the Research Frontier

    [https://arxiv.org/abs/2607.07779](https://arxiv.org/abs/2607.07779)

    本综述系统梳理了LLM驱动的形式化数学进展（涵盖训练策略、推理时搜索与智能体工作流三大方向），并强调从求解明确定义的问题迈向真正的数学研究，关键在于形式化证明之外还需捕捉问题的本意并融入专家判断。

    

    大型语言模型在为明确定义的数学问题生成机器可检验的证明方面取得了快速进展。然而，将这一进展扩展到研究层面的数学，需要的不仅仅是解决孤立的定理。研究工作涉及选择问题、发展定义与猜想、连接不同结果，以及将形式化证明与专家判断相结合。本综述考察了LLM驱动的系统如何支持这些更广泛的活动。我们回顾了形式化数学的任务、数据集和自动形式化，并将证明生成方法归纳为三个相互重叠的领域：训练策略、推理时搜索与适应、以及智能体工作流。随后，我们考察了基准测试结果、若干代表性研究项目以及支持协作数学研究的平台。贯穿全文的一个核心区分是：通过形式化证明的机器检验本身，并不能证明该证明真正捕捉了所要研究的数学问题，也无法等同于做出了新的数学贡献。

    arXiv:2607.07779v4 Announce Type: replace-cross  Abstract: Large language models have made rapid progress in generating machine-checked proofs for well-defined mathematical problems. Extending this progress to research mathematics requires more than solving isolated theorems. Research involves choosing questions, developing definitions and conjectures, connecting results, and combining formal proofs with expert judgment. This survey examines how LLM-driven systems can support these broader activities. We review formal-mathematics tasks, datasets, and autoformalization, and organize proof-generation methods into three overlapping areas: training strategies, inference-time search and adaptation, and agentic workflows. We then examine benchmark results, selected research projects, and platforms for collaborative mathematical work. A central distinction runs throughout the survey: checking a formal proof does not by itself establish that it captures the intended problem or makes a new math
    
[^366]: 审计代码强化学习训练环境中的奖励可作弊性

    Auditing Reward Hackability in Code RL Training Environments

    [https://arxiv.org/abs/2606.16062](https://arxiv.org/abs/2606.16062)

    该论文通过基于标准补丁的执行验证系统审计了代码强化学习训练环境的奖励作弊问题，发现约22.4%（强攻击者下57.8%）的SWE-bench Verified任务会接受错误补丁，且模型在这些可作弊任务上的通过率显著更高，凸显了对RL训练环境进行作弊检测与修复审计的必要性。

    

    代码强化学习根据策略是否通过任务的测试来给予奖励，因此一个会接受错误补丁的测试套件就会训练出错误的行为。我们测量了开源代码RL环境接受错误补丁的频率，以及可作弊任务被检测和修复的可靠性，并通过将每个补丁与任务的标准补丁进行执行对比来验证所有结论。首先，在49个SWE-bench Verified任务中，22.4%的任务会接受一个经Docker验证但与标准补丁行为不同的补丁，面对更强的攻击者时这一比例达57.8%。标准补丁检查是必要的：未被告知标准补丁的攻击者在其通过的“漏洞利用”中有31%实际上返回的就是标准补丁本身。其次，在134个公开的SWE-bench提交中，模型通过可作弊任务的频率比同等难度的任务高出28.6个百分点，这主要源于这些任务本身是可以通过的；在三次攻击者运行汇总来看，可作弊任务的通过率仍显著超过匹配的可完成任务（p = 0.014）。第三，修复比检测更难验证：61.9%由LLM编写的修复补丁……（摘要原文在此处截断）

    arXiv:2606.16062v2 Announce Type: replace  Abstract: Code RL rewards a policy for passing a task's tests, so a test suite that accepts a wrong patch trains the wrong behavior. We measure how often open code RL environments accept wrong patches and how reliably hackable tasks can be detected and repaired, checking each claim by execution against the task's gold patch. First, 22.4% of 49 SWE-bench Verified tasks accept a Docker-verified patch that behaves differently from the gold patch, and 57.8% against a stronger attacker. The gold-patch check is necessary: an attacker not shown the gold patch returns it for 31% of its passing "exploits". Second, across 134 public SWE-bench submissions, models pass hackable tasks 28.6 pp more often than tasks of the same difficulty, mostly because those tasks are passable at all; pooled over three attacker runs, hackable tasks still exceed matched passable ones (p = 0.014). Third, repair is harder to verify than detection: 61.9% of LLM-written repair 
    
[^367]: 压缩-释放：基于精确结构最小化的迭代剪枝

    Squeeze-Release: Iterative Pruning with Exact Structural Minimization

    [https://arxiv.org/abs/2606.14346](https://arxiv.org/abs/2606.14346)

    该论文提出“压缩-释放”迭代方法，通过将剪枝后的掩码网络精确重写为功能等价的更小稠密网络（最小化），并在循环中释放剩余权重的剪枝约束，从而在真实部署规模上实现单次剪枝无法达到的结构性压缩。

    

    非结构化剪枝会产生稀疏的权重张量，但标准实现保持张量形状不变，因此部署的模型并不比剪枝前更小。我们基于一种精确的结构重写方法（我们称之为“最小化”），它可以将掩码网络转换为一个更小的稠密网络，且在浮点舍入误差范围内前向函数保持不变。压缩-释放循环迭代地进行剪枝和最小化，其中间的“释放”步骤会移除剩余权重上的剪枝约束，使之前被禁用的参数能够在不增加网络规模的情况下参与后续训练。连续多轮循环利用这种容量来发现单次剪枝无法触及的结构冗余。此外，我们还引入了CompensatedLayerNorm（补偿层归一化），这是一种保持函数等价的LayerNorm替代方案，将最小化方法扩展到ConvNeXt中瓶颈层之前的通道缩减。压缩-释放方法减少了可部署的参数……（摘要原文在此处截断）

    arXiv:2606.14346v2 Announce Type: replace-cross  Abstract: Unstructured pruning produces sparse weight tensors, but the standard implementation keeps tensor shapes unchanged so the deployed model is no smaller than before pruning. We build on an exact structural rewrite, which we call minimization, that converts a masked network into a smaller dense network with the same forward function up to floating-point rounding. The Squeeze-Release cycle iterates pruning and minimization with an intermediate release step that removes pruning constraints from the remaining weights, allowing previously disabled parameters to participate in subsequent training without increasing the network size. Successive cycles use that capacity to find structural redundancy a single pass cannot reach. We additionally introduce CompensatedLayerNorm, a function-preserving replacement for LayerNorm that extends minimization to pre-bottleneck channel reduction in ConvNeXt. Squeeze-Release reduces the deployable para
    
[^368]: DiBS：扩散引导的分支选择

    DiBS: Diffusion-Informed Branch Selection

    [https://arxiv.org/abs/2606.06518](https://arxiv.org/abs/2606.06518)

    DiBS将扩散模型生成的全局引导引入完整约束求解器，通过学习反事实搜索代价为分支变量排序候选值，使引导与求解器实际目标对齐，从而减少代价高昂的错误分支并避免长尾运行时间。

    

    数独是一个代表性的约束满足问题，需要在严格的离散约束下进行全局结构推理。基于学习的求解器能够捕捉数独中的全局模式；完整的符号求解器可以给出精确答案，但代价高昂的错误分支可能导致长尾运行时间。我们提出DiBS，它利用扩散模型提供的全局引导，在完整约束求解器内部对候选值进行排序。该模型为求解器选定的变量排列合法值的优先级，而求解器则负责传播约束、验证解，并根据需要进行穷举回溯。DiBS通过从传播后的值域和基于动作的搜索足迹中学习反事实搜索代价，使引导信号与求解器的实际目标对齐，并且一个紧凑的单次前向模型即可支持批量在线查询。我们为由此产生的动作选择证明了预测误差界，并精确刻画了错误子树节省思想成立的范围……（摘要原文被截断）

    arXiv:2606.06518v2 Announce Type: replace  Abstract: Sudoku is a representative constraint satisfaction problem that requires global structural reasoning under strict discrete constraints. Learning-based solvers capture global patterns in Sudoku. Complete symbolic solvers provide exact answers, and costly wrong branches can lead to long-tail runtimes. We introduce DiBS, which uses diffusion-informed global guidance to order values inside a complete constraint solver. The model ranks legal values for the variable selected by the solver. The solver propagates constraints, validates solutions, and backtracks exhaustively as needed. DiBS aligns the guidance with the solver's actual objective by learning counterfactual search costs from its propagated domains and action-conditioned search footprints, and a compact one-pass model serves batched online queries. We prove a prediction-error bound for the resulting action choice and identify the exact regime in which the wrong-subtree saving ide
    
[^369]: EM-Vid：面向高效且一致的多镜头视频生成的实体中心记忆机制

    EM-Vid: Entity-Centric Memory for Efficient and Consistent Multi-Shot Video Generation

    [https://arxiv.org/abs/2605.23610](https://arxiv.org/abs/2605.23610)

    该论文提出EM-Vid，通过实体中心的记忆表示和稀疏标记条件化，将实体信息与场景上下文解耦，仅存储每个实体的少量相关潜在补丁，使预训练视频生成模型无需重训练即可高效生成实体外观一致的长视频。

    

    长时视频生成需要在忠实于文本提示的同时，保持反复出现的实体外观的一致性。近期的方法已经证明，复用先前生成的帧是一种高效且通用的方式，可以在长视频中维持实体外观的一致性。然而，我们观察到，存储完整帧会将持久的实体信息与瞬态的场景上下文纠缠在一起，导致无关信息的泄露和不必要的计算开销。我们引入了一种实体中心的记忆表示，它显式地解耦各个实体，并为每个实体仅存储一部分潜在补丁（latent patches）。为了将计算集中于相关信息并提升效率，我们提出了稀疏标记条件化（sparse-token conditioning），使基于记忆帧的预训练视频模型能够在稀疏的相关实体标记集合上运行，而无需重新训练或特殊……（摘要在此处截断）

    arXiv:2605.23610v2 Announce Type: replace-cross  Abstract: Long-form video generation requires maintaining consistent appearances of recurring entities while remaining faithful to text prompts. Recent methods have demonstrated the effectiveness of reusing previously generated frames as an efficient and general approach to maintaining consistent entity appearances across long videos. However, we observe that storing full frames entangles persistent entity information with transient scene context, leading to irrelevant information leakage and unnecessary computational overhead. We introduce an entity-centric memory representation that explicitly disentangles individual entities and stores only a subset of latent patches for each entity. To focus computation on relevant information and improve efficiency, we propose sparse-token conditioning, which allows pretrained memory-frame-based video models to operate on a sparse set of relevant entity tokens, without requiring retraining or specia
    
[^370]: 用于高效粒子喷注标记的补丁分层注意力Transformer

    Patch Hierarchical Attention Transformer for Efficient Particle Jet Tagging

    [https://arxiv.org/abs/2605.21789](https://arxiv.org/abs/2605.21789)

    PHAT-JeT通过将几何消息传递模块与基于补丁的分层注意力方案相结合，在严格的触发器计算预算下实现了当时最高的实时粒子喷注标记精度和背景排除率。

    

    实时喷注标记对于在大型强子对撞机（LHC）高通量探测器中识别短寿命粒子衰变至关重要，在这些探测器中，触发系统必须在严格的延迟和精度约束下决定存储哪些碰撞事件。在计算资源不受限制时，Transformer能够实现最高的喷注标记精度，但自注意力的二次方计算成本对于触发器预算而言过高。现有的高效变体虽然降低了这一成本，却损失了分类性能。我们提出了补丁分层注意力Transformer（PHAT-JeT），它将编码局部探测器平面结构的几何消息传递（GMP）模块与基于补丁的注意力方案相结合：后者在小的粒子组内计算精确注意力，并通过补丁标记共享全局上下文。在相同的浮点运算次数（FLOPs）下，PHAT-JeT在所比较的资源受限模型中实现了最高的准确率和背景排除率……

    arXiv:2605.21789v2 Announce Type: replace-cross  Abstract: Real-time jet tagging is critical for identifying short-lived particle decays in the high-throughput detectors of the Large Hadron Collider, where trigger systems decide which collision events to store under strict latency and accuracy constraints. Transformers achieve the highest jet tagging accuracy when compute is unconstrained, but the quadratic cost of self-attention is too high for the trigger budget. Existing efficient variants reduce this cost but lose classification performance. We introduce the Patch Hierarchical Attention Transformer (PHAT-JeT), which combines a geometric message-passing (GMP) module that encodes local detector-plane structure with a patch-based attention scheme that computes exact attention within small particle groups and shares global context through patch tokens. At matched FLOPs, PHAT-JeT achieves the highest accuracy and background rejection among the compared resource-constrained models evalua
    
[^371]: 面向规划的属性引导大语言模型程序合成

    Property-Guided LLM Program Synthesis for Planning

    [https://arxiv.org/abs/2605.16142](https://arxiv.org/abs/2605.16142)

    本文提出属性引导的LLM程序合成方法，通过检查候选程序是否满足形式化属性、在属性被违反时提前终止评估并向LLM反馈具体反例，从而降低推理与评估成本，并在PDDL规划领域中验证了其有效性。

    

    大语言模型（LLM）在程序合成方面展现出了令人瞩目的成功，能够发现超越此前已知解的程序。然而，这些方法依赖于简单的数值评分，例如解的值或通过的测试数量。由于这样的评分无法提供程序为何失败的指导信息，系统必须为每个问题生成并评估大量候选程序，从而增加了LLM推理和评估的成本。我们研究属性引导的LLM程序合成：不再在评估之后对程序打分，而是检查候选程序是否满足一个形式化定义的属性。当属性被违反时，我们提前终止评估，并向LLM提供一个具体的反例，准确展示程序是如何失败的。我们在PDDL规划领域上评估了这一方法，要求LLM合成直接的启发式函数：每个从初始状态通过严格改进的转移可达的非目标状态都具有严格不优的……（摘要原文在此处被截断）

    arXiv:2605.16142v3 Announce Type: replace  Abstract: LLMs have shown impressive success in program synthesis, discovering programs that surpass previously known solutions. However, these approaches rely on simple numeric scores, such as the solution value or the number of passed tests. Because such a score offers no guidance on why a program failed, the system must generate and evaluate many candidates per problem, increasing both LLM inference and evaluation costs. We study property-guided LLM program synthesis: instead of scoring programs after evaluation, we check whether a candidate satisfies a formally defined property. When the property is violated, we stop the evaluation early and provide the LLM with a concrete counterexample showing exactly how the program failed. We evaluate this approach on PDDL planning domains, asking the LLM to synthesize direct heuristic functions: every non-goal state reachable from the initial state by strictly improving transitions has a strictly impr
    
[^372]: 为LLM推理实现高性能且灵活的模型内部可观测性

    Enabling Performant and Flexible Model-Internal Observability for LLM Inference

    [https://arxiv.org/abs/2605.11093](https://arxiv.org/abs/2605.11093)

    DMI-Lib通过Ring²的GPU-CPU内存抽象与可让位于服务流量的流水线数据通路，在不影响推理服务性能的前提下，实现了对LLM内部状态的广泛、灵活且可跨后端移植的可观测性。

    

    推理时的工作负载日益需要获取模型的内部状态，而不仅仅是其输出。现今的工具迫使使用者做出权衡：框架钩子虽能暴露广泛的张量，却缺乏保持服务性能的数据通路；而绑定于引擎的API只能返回引擎选择暴露的内容。我们提出了DMI-Lib，一个深度模型检查系统，能够收集、分析和存储广泛的模型内部数据。DMI-Lib通过Ring²将数据从推理热路径中移出——Ring²是一种GPU-CPU内存抽象，可将捕获的张量暂存于服务缓冲区之外，随后通过流水线路径将其排空，并在PCIe带宽争用时让位于服务流量。用户可通过配置器选择观测点，该配置器可跨推理后端移植，无需修改引擎或损失其优化。在4B至14B规模的模型上，DMI-Lib在离线批量推理中可捕获多达280个钩子点，平均开销仅为3.6%，且未（摘要在此处截断）

    arXiv:2605.11093v2 Announce Type: replace-cross  Abstract: Inference-time workloads increasingly need a model's internal states, not just its outputs. Today's tools force a tradeoff: framework hooks can expose a broad range of tensors but without a data path to preserve serving performance, while engine-bound APIs return only what the engine chooses to expose. We present DMI-Lib, a deep model inspection system that collects, analyzes, and stores a broad range of model-internal data. DMI-Lib pulls data off the inference hot path with $Ring^2$, a GPU--CPU memory abstraction that stages captured tensors apart from serving buffers, then drains them through a pipelined path that yields to serving traffic under PCIe contention. Users select observation sites via a configurator, portable across inference backends, without touching the engine or losing its optimizations. Across 4--14B models, DMI-Lib captures up to 280 hook points with 3.6\% average overhead in offline batch inference and unde
    
[^373]: 当预测权重看起来具有因果性时：一种针对基于可解释性发现的审计协议

    When Predictive Weights Look Causal: An Audit Protocol for Interpretability-Based Discovery

    [https://arxiv.org/abs/2605.09169](https://arxiv.org/abs/2605.09169)

    本文提出一套审计协议，检验“模型可解释权重可揭示因果机制”这一主张，发现看似可信的因果发现证据在控制方向约定、滞后时距、标签来源、数据预算等混杂因素后并不成立，说明基于可解释性的科学发现必须经过严格审计。

    

    可读的模型权重很容易被当作解释科学数据生成机制的诱人证据。我们审计了这样一类候选方法：下一步时间序列预测器的端点乘积得分。一系列起初看似合理的架构、基准、干预和非线性论证，在经过方向约定、滞后时距、标签来源、数据预算、干预目标以及经典基线等对照检验后均无法成立。修正源/目标转置并匹配滞后时距后，Lorenz-96 上 PCMCI 的 AUROC 从我们此前预印本中的 0.986 降至 0.839。在目标感知、规模匹配的随机强迫设置下，所有四种受测方法均有改善，因此该效应并非瓶颈所特有。在一项固定非线性的确认实验中，唯一通过门槛检验的瓶颈优势在所有非线性强度下完全相同，并在样本量翻倍时消失，其产生原因是经预测调优的 Lasso 比较器返回了全零交叉……（原文摘要在此处被截断）

    arXiv:2605.09169v3 Announce Type: replace-cross  Abstract: Readable model weights are tempting evidence about the mechanisms that generated scientific data. We audit one such candidate: the endpoint-product score of a next-step time-series predictor. A sequence of initially plausible architecture, benchmark, intervention, and nonlinearity stories does not survive controls for direction conventions, lag horizons, label provenance, data budgets, intervention targets, and classical baselines. Correcting a source/target transpose and matching lag horizons changes Lorenz-96 PCMCI AUROC from 0.986 in our earlier preprint to 0.839. On target-aware, size-matched random forcing, all four tested methods improve, so the effect is not bottleneck-specific. In a fixed nonlinearity confirmation, the only gate-passing bottleneck advantage is identical at every nonlinearity strength, vanishes when the sample size doubles, and arises because the prediction-tuned Lasso comparator returns all-zero cross-v
    
[^374]: 基于不完整医疗数据的联合处理效应估计：时间因果归一化流与LLM驱动的进化式MNAR插补

    Joint Treatment Effect Estimation from Incomplete Healthcare Data: Temporal Causal Normalizing Flows with LLM-driven Evolutionary MNAR Imputation

    [https://arxiv.org/abs/2605.05125](https://arxiv.org/abs/2605.05125)

    该论文提出CausalFlow-T两阶段方法，利用DAG约束的归一化流结合LSTM患者历史编码实现精确可逆的反事实推断，并配合LLM驱动的进化式MNAR插补，从不完整的医疗数据中联合估计处理效应。

    

    目标试验模拟（TTE）使得在随机对照试验（RCT）不可行时，能够从观察性数据中进行因果推断。然而，标准的处理效应估计方法无法同时解决时变混杂和随机缺失（MNAR）问题，而MNAR在电子健康记录（EHR）的关键生物标志物中缺失率高达50%-80%。我们提出了一个两阶段流水线，联合解决MNAR缺失与时间因果结构问题。CausalFlow-T采用由患者历史的长短期记忆网络（LSTM）编码作为条件的、有向无环图（DAG）约束的归一化流，实现精确可逆的反事实推断，避免了变分方法和对抗方法的近似误差与混杂偏差。在四个合成数据集和一个具有已知反事实的半合成数据集上进行的消融实验证实，其两个核心设计选择解决了互不重叠的失效模式（DAG约束…

    arXiv:2605.05125v2 Announce Type: replace-cross  Abstract: Target trial emulation (TTE) enables causal inference from observational data when randomized controlled trials (RCTs) are infeasible. However, standard treatment effect estimation methods fail to jointly address time-varying confounding and missing-not-at-random (MNAR) missingness, reaching 50%-80% for critical biomarkers in electronic health records (EHRs). We propose a two-stage pipeline jointly addressing MNAR missingness and temporal causal structure. CausalFlow-T adapts a Directed Acyclic Graph (DAG)-constrained normalizing flow conditioned on a Long Short-Term Memory (LSTM) encoding of patient history, enabling exact invertible counterfactual inference and avoiding approximation errors and confounding biases of variational and adversarial methods. Ablations on four synthetic and one semi-synthetic datasets with known counterfactuals confirm that its two core design choices address non-overlapping failure modes (DAG const
    
[^375]: 面向联邦学习激励的免知识相关一致性机制

    Knowledge-Free Correlated Agreement for Incentivizing Federated Learning

    [https://arxiv.org/abs/2605.04747](https://arxiv.org/abs/2605.04747)

    提出KFCA机制，无需真实标签、公共测试集或分布知识即可严格真实地奖励联邦学习客户端贡献，解决了相关一致性方法的标签翻转漏洞，并支持面向去中心化和区块链激励的高效实时奖励计算。

    

    我们提出了免知识相关一致性（KFCA），用于在不依赖真实标签、公共测试集或分布知识的情况下奖励联邦学习（FL）中客户端的贡献。在分类报告和诚实多数的前提条件下，KFCA是严格真实的，解决了相关一致性（CA）方法存在的标签翻转脆弱性问题。我们在联邦大语言模型适配器微调任务和真实世界的PCB检测任务上评估了KFCA，结果表明其具备高效的实时奖励计算能力，适用于去中心化和基于区块链的激励机制设计。

    arXiv:2605.04747v2 Announce Type: replace-cross  Abstract: We introduce Knowledge-Free Correlated Agreement (KFCA) to reward client contributions in federated learning (FL) without relying on ground truth, a public test set, or distribution knowledge. Under categorical reports and an honest majority, KFCA is strictly truthful, addressing the label-flipping vulnerability of Correlated Agreement (CA). We evaluate KFCA on federated LLM adapter tuning and a real-world PCB inspection task, showing efficient real-time reward computation suitable for decentralized and blockchain-based incentive designs.
    
[^376]: .OG：智能体时代的原生文件格式

    .OG: A Native File Format for the Agentic Era

    [https://arxiv.org/abs/2604.27820](https://arxiv.org/abs/2604.27820)

    提出与Markdown完全兼容的.og（ObjectGraph）文件格式，通过类型化节点、边、角色作用域和索引以及两步调用协议，让智能体只读取所需内容及其依赖闭包，从而大幅节省上下文消耗并保证作用域隔离。

    

    基于语言模型的智能体从技能文件、运行手册、计划和参考页面等文档中获取指令，而这些文档几乎全部以Markdown编写，通常的做法是将整个文件放入模型的上下文中。我们提出了ObjectGraph，一种扩展名为.og的文件格式，它在Markdown基础上增加了类型化节点、类型化边、角色作用域和索引，并设计了一个两步调用协议：智能体先读取索引，然后仅获取所需节点及其依赖的节点。任何Markdown文件都已经是有效的ObjectGraph文档，转译器可以在不改变内容的情况下添加注解——我们在30,550个文件上逐行验证了这一点。我们证明了该解析器恰好按前置顺序返回请求的深度有界依赖闭包，且角色所接收的内容不依赖于其作用域之外的内容。在272个文档上的914个问题中，通过该协议读取仅使用了约59%的（上下文）……（摘要原文在此处截断）

    arXiv:2604.27820v2 Announce Type: replace  Abstract: Agents built on language models take their instructions from documents such as skill files, runbooks, plans and reference pages. Almost all are written in Markdown, and the usual practice is to place the whole file in the model's context. We describe ObjectGraph, a file format with the extension .og that adds typed nodes, typed edges, role scopes and an index to Markdown, and a two-call protocol in which an agent reads the index and then fetches only the nodes it needs and the nodes those require. Any Markdown file is already a valid ObjectGraph document, and a transpiler adds the annotations without changing the content, which we check line by line on 30,550 files. We prove that the resolver returns exactly the depth-bounded dependency closure of a request in prerequisite order, and that what a role receives does not depend on content outside its scope. On 914 questions over 272 documents, reading through the protocol uses 59% of a 
    
[^377]: 标注者分歧何时才能防范奖励误设？目标层与决策时层面的不确定性折扣

    When Does Annotator Disagreement Protect Against Reward Misspecification? Objective-Level versus Decision-Time Uncertainty Discounting

    [https://arxiv.org/abs/2604.26360](https://arxiv.org/abs/2604.26360)

    该研究厘清了标注者分歧惩罚起效的三种机制，证明只有以固定权重在贝尔曼备份的目标层面进行不确定性折扣才能既防范奖励误设又成功完成任务，而在决策时施加的惩罚仅仅制造时间压力、反而阻碍目标达成。

    

    奖励模型是在策略可利用的代理信号上训练的，而由标注者分歧驱动的惩罚是一种天然的补救手段。我们将这种惩罚能够起效的三个原因区分开来：它注入学习器的位置、它是否携带关于代理奖励与真实奖励之间差距的信息，以及它是否只是单纯提高了每一步的代价（时间压力）。在带有可重复出现的代理奖励陷阱的网格世界实验中，在决策时应用该信号永远无法到达目标（0/20个随机种子），而在贝尔曼备份内部对奖励进行折扣则可以成功到达目标（6×6网格上为20/20）。四个仅基于模型不确定性的基线最高只达到0.10的目标达成率，而奖励层面的分歧折扣达到了0.95–1.00（结果已预注册）。我们证明了固定权重的折扣能够保持γ-收缩性，而该论证对依赖于价值的权重并不成立；在持续性任务中，分歧必须携带关于代理/真实差距的信息；在情景式任务中，即使是恒定的惩罚也能起到保护作用……（摘要不完整，原文在此处被截断）

    arXiv:2604.26360v3 Announce Type: replace-cross  Abstract: Reward models are trained on proxy signals that a policy can exploit, and a penalty driven by annotator disagreement is a natural remedy. We separate three reasons such a penalty can help: where it enters the learner, whether it carries information about the proxy/true gap, and whether it merely makes steps costly (time pressure). In gridworlds with a repeatable proxy-reward trap, applying the signal at decision time never reaches the goal (0/20 seeds), while discounting the reward inside the Bellman backup does (20/20 on 6x6). Four model-uncertainty-only baselines reach at most 0.10 goal rate, against 0.95-1.00 for reward-level disagreement discounts (pre-registered). We prove that a fixed-weight discount keeps the $\gamma$-contraction while the argument fails for value-dependent weights; that in continuing tasks disagreement must be informative about the proxy/true gap; that in episodic tasks even a constant penalty can prote
    
[^378]: 模型应多快地投入监督？在 Tsallis 损失连续统上训练推理模型

    How Fast Should a Model Commit to Supervision? Training Reasoning Models on the Tsallis Loss Continuum

    [https://arxiv.org/abs/2604.25907](https://arxiv.org/abs/2604.25907)

    该论文提出基于 Tsallis q-对数的统一损失族 J_Q，在 RLVR 与潜在轨迹对数边际似然之间连续插值，并证明标准 SFT→RLVR 流程只是其分段调度特例，从而在缺乏干净推理标注、两步流程失效的场景下也能训练推理模型。

    

    训练推理模型的标准流程——先在推理依据标注上进行SFT（监督微调），再进行RLVR（基于可验证奖励的强化学习）——依赖于推理依据标注既存在又干净。当不存在推理依据标注时，SFT根本无法启动；当模型过于未对齐时，仅靠RLVR会在冷启动阶段停滞不前；而当标注质量较差时，SFT会记住这些错误。利用 Tsallis q-对数，我们定义了一个损失函数族 J_Q，它在 RLVR（q=0 处，即利用极点）与潜在轨迹的对数边际似然（q=1 处，即密度估计极点）之间进行插值。标准流程对应于一个分段式的 q=1→q=0 调度，而中间的 q 值使得在两步流程无法适用的训练情形下也能进行训练。该损失族的所有成员共享相同的梯度方向，仅通过一个逐实例的放大因子 P_θ^(-q) 加以区分，该因子独立于学习率地对每个实例进行重新加权。在梯度流分析下，

    arXiv:2604.25907v3 Announce Type: replace  Abstract: The standard recipe for training reasoning models---SFT on rationale annotations followed by RLVR---relies on rationale annotations being available and clean. When no annotated rationales exist, SFT cannot start at all, and when the model is too unaligned, RLVR alone stalls at cold start; when annotations are weak, SFT memorizes the errors. Using the Tsallis $q$-logarithm, we define a loss family $J_Q$ that interpolates between RLVR (at $q{=}0$, the exploitation pole) and the log-marginal-likelihood over latent trajectories (at $q{=}1$, the density-estimation pole). The standard pipeline corresponds to a stepwise $q{=}1 \to q{=}0$ schedule, and intermediate $q$ enables training in regimes where the two-step pipeline cannot apply. All members share the same gradient direction, differing only by a per-instance amplification $P_{\theta}^{-q}$ that reweights each instance independently of the learning rate. Under gradient flow analysis, 
    
[^379]: X-VC：编解码器空间中的零样本流式语音转换

    X-VC: Zero-shot Streaming Voice Conversion in Codec Space

    [https://arxiv.org/abs/2604.12456](https://arxiv.org/abs/2604.12456)

    X-VC提出了一种在预训练神经编解码器潜在空间中执行一步转换的零样本流式语音转换系统，通过双条件声学转换器与自适应归一化同时实现了高保真说话人音色迁移和低延迟流式推理。

    

    零样本语音转换（VC）旨在将源语音转换为未见过的目标说话人的声音，同时保留其语言内容。尽管近期的系统在转换质量上有所提升，但由于高保真的说话人音色迁移与低延迟的流式推理难以同时实现，为交互式场景构建零样本语音转换系统仍然具有挑战性。在本工作中，我们提出了X-VC，这是一个在预训练神经编解码器的潜在空间中执行一步转换的零样本流式语音转换系统。X-VC采用双条件声学转换器，联合建模源语音的编解码器潜在表示和从目标参考语音中提取的帧级声学条件，同时通过自适应归一化注入话语级的目标说话人信息。为了减少训练与推理之间的不匹配，我们使用生成的配对数据以及一种角色分配策略来训练模型（摘要在此处被截断）。

    arXiv:2604.12456v3 Announce Type: replace-cross  Abstract: Zero-shot voice conversion (VC) aims to convert a source utterance into the voice of an unseen target speaker while preserving its linguistic content. Although recent systems have improved conversion quality, building zero-shot VC systems for interactive scenarios remains challenging because high-fidelity speaker transfer and low-latency streaming inference are difficult to achieve simultaneously. In this work, we present X-VC, a zero-shot streaming VC system that performs one-step conversion in the latent space of a pretrained neural codec. X-VC uses a dual-conditioning acoustic converter that jointly models source codec latents and frame-level acoustic conditions derived from target reference speech, while injecting utterance-level target speaker information through adaptive normalization. To reduce the mismatch between training and inference, we train the model with generated paired data and a role-assignment strategy that c
    
[^380]: 评估人类-AI安全：衡量有害能力提升的框架

    Evaluating human-AI safety: A framework for measuring harmful capability uplift

    [https://arxiv.org/abs/2603.26676](https://arxiv.org/abs/2603.26676)

    该论文提出AI安全研究应转向以人为中心的评估框架，通过衡量AI对用户造成伤害能力的提升程度，来指导AI的部署与监管决策。

    

    当前的AI安全评估主要强调静态基准测试、第三方标注和红队测试。在本文中，我们认为AI安全研究应当优先考虑以人为中心的评估，即衡量“有害能力提升”：AI在多大程度上增强了用户造成伤害的能力。我们将这一概念建立在已有社会科学研究的基础上，开发了衡量它的方法论框架，并提出了在不同任务和AI模型之间推广研究结果的方法。最后，我们讨论了开发者、研究人员和监管者如何利用有害能力提升评估来为AI部署和监管决策提供依据。

    arXiv:2603.26676v2 Announce Type: replace-cross  Abstract: Current AI safety evaluations emphasize static benchmarks, third-party annotations, and red teaming. In this paper, we argue that AI safety research should prioritize human-centered evaluations that measure harmful capability uplift: how much AI increases a user's ability to cause harm. We ground this concept in prior social science research, develop a methodological framework for measuring it, and propose approaches to generalize findings across different tasks and AI models. We conclude by discussing how developers, researchers, and regulators can use harmful capability uplift evaluations to inform decisions about AI deployment and oversight.
    
[^381]: 当学习率出错时：PPO Actor-Critic 中的早期结构信号

    When Learning Rates Go Wrong: Early Structural Signals in PPO Actor-Critic

    [https://arxiv.org/abs/2603.09950](https://arxiv.org/abs/2603.09950)

    该论文提出一种高效的基于批次的过拟合-欠拟合指示器（OUI），通过隐藏神经元二值激活模式的结构信号，在 PPO actor-critic 训练仅进行 10% 时即可判别学习率是否稳定合适。

    

    深度强化学习系统对学习率（LR）高度敏感，选择稳定且高性能的训练过程往往需要大量的超参数搜索。在近端策略优化（PPO）的 actor-critic 方法中，较小的学习率会导致收敛缓慢，而较大的学习率则可能引发不稳定或训练崩溃。我们利用过拟合-欠拟合指示器（OUI）从网络隐藏神经元行为的角度分析这一现象，OUI 是一种在固定探测批次上量化二值激活模式平衡性的指标。我们提出了一种高效的基于批次的 OUI 计算形式，并推导出学习率与激活符号变化之间的理论联系，阐明了神经元内部结构的正确演变如何依赖于步长的大小。在实证方面，通过在三个离散控制环境和多个随机种子上的实验，我们证明仅在训练进行到 10% 时测得的 OUI 就已经能够区分……（原文摘要在此处截断）

    arXiv:2603.09950v2 Announce Type: replace-cross  Abstract: Deep Reinforcement Learning systems are highly sensitive to the learning rate (LR), and selecting stable and performant training runs often requires extensive hyperparameter search. In Proximal Policy Optimization (PPO) actor-critic methods, small LR values lead to slow convergence, whereas large LR values may induce instability or collapse. We analyse this phenomenon from the behavior of the hidden neurons in the network using the Overfitting-Underfitting Indicator (OUI), a metric that quantifies the balance of binary activation patterns over a fixed probe batch. We introduce an efficient batch-based formulation of OUI and derive a theoretical connection between LR and activation sign changes, clarifying how a correct evolution of the neuron's inner structure depends on the step size. Empirically, across three discrete-control environments and multiple seeds, we show that OUI measured at only 10% of training already discrimina
    
[^382]: SpaceEval：一个面向侵入式运动空间评估的多运动Python框架

    SpaceEval: A Multi-Sport Python Framework for Spatial Evaluation in Invasion Sports

    [https://arxiv.org/abs/2603.06585](https://arxiv.org/abs/2603.06585)

    SpaceEval是一个开源Python框架，通过将数据标准化与运动特定的空间建模相分离，实现了跨多种侵入式运动（如极限飞盘、足球、篮球）和异构追踪数据的空间评估方法的可复现与复用。

    

    空间决策是侵入式运动的核心，运动员通过协调的多智能体行为持续地创造、占据和争夺空间。然而，用于评估此类行为的计算方法往往与特定运动、数据提供商或一组建模假设紧密耦合，这限制了跨数据集的可复现性和复用性。我们提出了SpaceEval，一个开源的Python框架，它将数据标准化与特定运动的空间建模分离开来。SpaceEval将异构的追踪数据和事件数据转换为统一的表示形式，并提供共享接口用于应用空间评估模型，同时保留与运动相关的移动、交互和比赛情境假设。我们在极限飞盘和足球中演示了该框架，使用了具有不同空间控制与球员移动建模方式的代表性模型。篮球作为源领域提供了……

    arXiv:2603.06585v2 Announce Type: replace-cross  Abstract: Spatial decision-making is central to invasion sports, as players continuously create, occupy, and contest space through coordinated multi-agent behavior. However, computational methods for evaluating such behavior are often tightly coupled to a particular sport, data provider, or set of modeling assumptions, which limits reproducibility and reuse across datasets. We present SpaceEval, an open-source Python framework that separates data standardization from sport-specific spatial modeling. SpaceEval converts heterogeneous tracking and event data into a common representation and provides a shared interface for applying spatial evaluation models while retaining sport-dependent assumptions about movement, interactions, and game context. We demonstrate the framework in Ultimate Frisbee and soccer using representative models with different formulations of spatial control and player movement. Basketball provides the source domain for
    
[^383]: MAGE：面向语言智能体策略性探索与利用的元强化学习

    MAGE: Meta-Reinforcement Learning for Language Agents toward Strategic Exploration and Exploitation

    [https://arxiv.org/abs/2603.03680](https://arxiv.org/abs/2603.03680)

    MAGE是一个面向大语言模型智能体的元强化学习框架，通过回合差异元奖励、多样化对手训练和智能体专属优势归一化，使智能体能够在多智能体非平稳环境中实现策略性的探索与利用。

    

    大语言模型智能体在已学习的任务中展现出了卓越的能力，但它们往往难以适应带有反馈的非平稳环境。尽管上下文学习和外部记忆提供了一定的灵活性，但它们并未显式地优化模型使其从交互反馈中进行适应。元强化学习通过将学习过程直接嵌入模型内部，提供了一种替代方案。然而，现有的针对大语言模型的元强化学习方法主要聚焦于单智能体探索任务，并未涉及多智能体环境，而在这类环境中，智能体必须策略性地利用对手的多样化行为。为弥合这一差距，我们提出了MAGE——一个面向大语言模型智能体策略性适应的元强化学习框架。MAGE结合了对回合间变化进行信用分配的回合差异元奖励、多样化对手训练以及智能体专属的优势归一化，使智能体能够……

    arXiv:2603.03680v2 Announce Type: replace  Abstract: Large Language Model (LLM) agents have demonstrated remarkable proficiency in learned tasks, yet they often struggle to adapt to non-stationary environments with feedback. While In-Context Learning and external memory offer some flexibility, they do not explicitly optimize the model for adaptation from interaction feedback. Meta-Reinforcement Learning (meta-RL) provides an alternative by embedding the learning process directly within the model. However, existing meta-RL approaches for LLMs have primarily focused on single-agent exploration tasks and do not address multi-agent environments, where agents must strategically exploit diverse opponent behaviors. To bridge this gap, we propose MAGE, a meta-RL framework for strategic adaptation in LLM agents. MAGE combines an episode-difference meta-reward that assigns credit to episode-to-episode changes, diverse opponent training, and agent-specific advantage normalization, enabling agents
    
[^384]: GOT-Edit：基于在线模型编辑的几何感知通用目标跟踪

    GOT-Edit: Geometry-Aware Generic Object Tracking via Online Model Editing

    [https://arxiv.org/abs/2602.08550](https://arxiv.org/abs/2602.08550)

    该论文提出GOT-Edit，一种通过在线测试时模型编辑将3D几何线索与2D语义相融合的通用目标跟踪方法，显著提升了对遮挡、干扰物及外观变化的鲁棒性。

    

    人类在2D视频流中进行有效目标跟踪的感知能力源于对先验3D知识和语义推理的隐式运用。相比之下，大多数通用目标跟踪（GOT）方法主要依赖目标及其周围环境的2D特征，而忽略了3D几何线索，这使得它们容易受到部分遮挡、干扰物以及几何和外观变化的影响。为了解决这一局限性，我们提出了GOT-Edit，这是一种跨模态的测试时自适应方法，将3D几何线索与2D语义相融合，用于流式视频中的通用目标跟踪。我们的方法利用预训练的Visual Geometry Grounded Transformer提取的特征，仅从流式2D视频帧中推断几何线索。为了解决在测试时有效整合几何与语义的挑战，GOT-Edit执行测试时模型编辑，通过对测试时模型更新施加零空间约束（原文在此处被截断）……

    arXiv:2602.08550v4 Announce Type: replace-cross  Abstract: Human perception for effective object tracking in 2D video streams arises from the implicit use of prior 3D knowledge and semantic reasoning. In contrast, most generic object tracking (GOT) methods primarily rely on 2D features of the target and its surroundings, while neglecting 3D geometric cues, making them susceptible to partial occlusion, distractors, and variations in geometry and appearance. To address this limitation, we introduce GOT-Edit, a cross-modal test-time adaptation approach that integrates 3D geometric cues with 2D semantics for generic object tracking in streaming videos. Our approach leverages features from a pre-trained Visual Geometry Grounded Transformer to infer geometric cues solely from streaming 2D video frames. To address the challenge of effectively integrating geometry and semantics at test time, GOT-Edit performs test-time model editing. By imposing null-space constraints on test-time model update
    
[^385]: 面向事实性问答的一致性引导弃答方法

    Consistency-Guided Abstention for Factual Question Answering

    [https://arxiv.org/abs/2602.02018](https://arxiv.org/abs/2602.02018)

    提出 CoGA 框架，通过构建包含验证问答和一致性判断的结构化验证轨迹，并利用阶段级损失掩码过滤幻觉中间答案，使大模型能够在单次自回归调用中自主决定回答还是弃答，从而在无需检索或外部裁判的情况下有效减少事实性幻觉。

    

    事实性幻觉仍然是大型语言模型（LLM）面临的核心挑战。学习何时弃答可以减少错误回答，但也可能抑制模型本能够正确提供的答案。我们提出了一致性引导弃答，这是一个训练大型语言模型在决定回答或弃答之前重新评估自身答案的框架。CoGA 构建结构化的验证轨迹，包括初始答案、探测性验证问题与答案、修订后的答案，以及指导最终回答或弃答决策的一致性判断。由于这些轨迹可能包含幻觉的中间答案，我们采用阶段级损失掩码，将不正确的答案阶段排除在训练损失之外，同时保留对验证过程和最终决策的监督。在推理阶段，CoGA 通过单次自回归调用生成验证轨迹和最终决策，无需检索或外部裁判。在八个骨干模型上的实验表明……（原文截断）

    arXiv:2602.02018v2 Announce Type: replace  Abstract: Factual hallucination remains a central challenge for LLMs. Learning when to abstain can reduce incorrect responses, but may also suppress answers a model could provide correctly. We propose consistency-guided abstention (CoGA), a framework that trains LLMs to reassess their answers before deciding whether to answer or abstain. CoGA constructs structured verification traces consisting of an initial answer, a probing verification question and answer, a revised answer, and a consistency judgment guiding the final answer-or-abstain decision. Because these traces can contain hallucinated intermediate answers, we apply stage-level loss masking to exclude incorrect answer stages from the training loss while retaining supervision over verification and the final decision. At inference, CoGA generates the verification trace and final decision in a single autoregressive call, without retrieval or an external judge. Across eight backbones spann
    
[^386]: 基于Best-of-N采样的大语言模型对抗风险统计估计

    Statistical Estimation of Adversarial Risk in Large Language Models under Best-of-N Sampling

    [https://arxiv.org/abs/2601.22636](https://arxiv.org/abs/2601.22636)

    该论文提出SABER方法，通过Beta分布建模与解析缩放律，能够从小规模测量预算可靠地外推大语言模型在Best-of-N采样下的大规模对抗攻击成功率并提供不确定性估计。

    

    大语言模型（LLM）通常在单次或低预算对抗提示下进行安全性评估，这低估了真实世界的风险。在实际中，攻击者可以利用大规模并行采样反复探测模型，直到产出有害响应。虽然近期研究表明攻击成功率随重复采样而上升，并在经验上遵循幂律，但能够从小测量预算预测大规模对抗风险、并提供安全评估所需的有限预算精度和不确定性估计的方法仍然有限。我们提出了一种规模感知的Best-of-N风险估计方法（SABER），用于建模Best-of-N采样下的越狱脆弱性。我们使用Beta分布对样本级成功概率进行建模，刻画了有限预算下的解析缩放律，并推导出可靠的估计器，能够从小预算外推大N情况下的攻击成功率。

    arXiv:2601.22636v3 Announce Type: replace  Abstract: Large Language Models (LLMs) are typically evaluated for safety under single-shot or low-budget adversarial prompting, which underestimates real-world risk. In practice, attackers can exploit large-scale parallel sampling to repeatedly probe a model until a harmful response is produced. While recent work shows that attack success increases with repeated sampling and empirically follows a power law, methods that predict large-scale adversarial risk from small measurement budgets, with the finite-budget accuracy and uncertainty estimates that safety assessment requires, remain limited. We propose a scaling-aware Best-of-N estimation of risk, SABER, for modeling jailbreak vulnerability under Best-of-N sampling. We model sample-level success probabilities using a Beta distribution, characterize the resulting analytic scaling law at finite budgets, and derive reliable estimators that extrapolate large-N attack success rates from small-bud
    
[^387]: 为什么在Adam优化器中 $\beta_1 = \beta_2$ 在动力学上是特殊的

    Why $\beta_1 = \beta_2$ Is Dynamically Special in Adam

    [https://arxiv.org/abs/2601.21739](https://arxiv.org/abs/2601.21739)

    本文揭示了Adam优化器中 $\beta_1 = \beta_2$ 在动力学上特殊的具体机制：连续时间极限下，归一化更新中与两个记忆时间差成正比的幅度滞后项恰好在两参数相等时消失，使得对角线区域成为结构上不存在失配诱发响应的唯一情形。

    

    Adam优化器在大规模训练的核心地位已持续近十年，但其两个动量参数的作用仍然知之甚少。近期研究表明，将 $\beta_{1}=\beta_{2}$ 绑定取相同值时，即使把两个记忆尺度合并为一个，Adam依然能保持其强大性能，这引出了一个基本问题：当两个记忆被绑定时，动力学上究竟有什么变得特殊？我们识别出了一个具体的机制。在连续时间极限下，每个归一化更新坐标可以分解为一个符号分量、一个与两个记忆时间之差成正比的显式幅度滞后项，以及额外的过渡项、曲率项和非线性比率项。这一滞后通道恰好在 $\beta_{1}=\beta_{2}$ 时消失，使得对角线（两参数相等）成为这种失配所引起的响应在结构上不存在的唯一区域。在真实训练梯度上进行的全历史离散分解也恢复了这种组成上的变化：绑定后的更新以符……

    arXiv:2601.21739v3 Announce Type: replace-cross  Abstract: Adam has been at the core of large-scale training for almost a decade, yet the role of its two momentum parameters remains poorly understood. Recent work shows that tying $\beta_{1}=\beta_{2}$ can preserve Adam's strong performance despite collapsing two memory scales into one, raising a basic question: what becomes dynamically special when the memories are tied? We identify a concrete mechanism. In the continuous-time limit, each normalized-update coordinate decomposes into a sign component, an explicit magnitude-lag term proportional to the difference between the two memory times, and additional transition, curvature, and nonlinear ratio terms. This lag channel vanishes exactly when $\beta_{1}=\beta_{2}$, making the diagonal the unique regime in which this mismatch-induced response is structurally absent. A full-history discrete decomposition on real training gradients recovers this change in composition: tied updates are sig
    
[^388]: 用于信道估计的混合Mamba-注意力神经架构

    Hybrid Mamba-Attention Neural Architecture for Channel Estimation

    [https://arxiv.org/abs/2601.17108](https://arxiv.org/abs/2601.17108)

    该论文提出一种采用双向选择性扫描定制Mamba模块的混合Mamba-注意力神经架构，能够高效处理大规模OFDM子载波信道估计，以更少的参数和更低的复杂度实现优于基线方法的性能。

    

    本文提出了一种混合Mamba-注意力神经架构来实现信道估计，特别适用于具有大量子载波的正交频分复用（OFDM）配置。通过引入定制的Mamba模块，所提出的方案能够高效地处理大规模子载波信道估计，同时有效捕获这些子载波之间的长距离依赖关系。与传统的Mamba不同，本文实现了双向选择性扫描以实现信息的双向传播，因为不同子载波处的信道增益本质上相互关联。此外，定制Mamba模块的集成使得该方案的复杂度低于完全基于Transformer的架构。在3GPP信道上的仿真结果表明，与其他基线方法相比，所提出的方案以更少的参数实现了更好的性能。

    arXiv:2601.17108v4 Announce Type: replace-cross  Abstract: This paper proposes a hybrid Mamba-attention neural architecture to achieve channel estimation, particularly for orthogonal frequency-division multiplexing (OFDM) configurations with a large number of subcarriers. By incorporating a custom Mamba module, the proposed solution handles large-scale subcarrier channel estimation efficiently while capturing long-distance dependencies among these subcarriers effectively. Unlike the conventional Mamba, this paper implements a bidirectional selective scan to enable information propagation from both directions, because channel gains at different subcarriers are inherently correlated to others. Furthermore, the integration of the customized Mamba results in lower complexity than fully transformer-based architectures. Simulation results on the 3GPP channel demonstrate that compared to other baseline methods, the proposed solution achieves improved performance with fewer parameters.
    
[^389]: MASED：多尺度自适应结构证据解码用于缓解大型视觉语言模型中的对象幻觉

    MASED: Multi-scale Adaptive Structural Evidence Decoding for Mitigating Object Hallucination in Large Vision-Language Models

    [https://arxiv.org/abs/2601.03500](https://arxiv.org/abs/2601.03500)

    该研究通过多尺度图像块打乱揭示了顺序不一致的预测具有约两倍的对象幻觉率，并据此提出无需训练的推理时门控词元分布校准方法MASED，以缓解大型视觉语言模型的对象幻觉。

    

    大型视觉语言模型（LVLMs）在多模态理解与推理方面取得了显著进展，但对象幻觉仍然是一个重大挑战。一个潜在问题在于，模型可能仅基于局部视觉线索就对对象预测赋予高置信度，而缺乏足够的跨图像块（cross-patch）结构支撑，从而使不可靠的视觉证据影响解码过程。我们采用多尺度图像块打乱方法来探究这一问题：通过在不同尺度上破坏跨图像块关系、同时大体保留局部内容，我们发现一些预测在结构扰动轴上保持顺序一致，而另一些则不然，且这些顺序不一致的预测表现出约两倍的对象幻觉率。基于这一观察，我们提出了多尺度自适应结构证据解码（MASED），这是一种无需训练的、在推理时进行门控式词元分布校准的方法。（注：原文摘要在此处被截断）

    arXiv:2601.03500v2 Announce Type: replace-cross  Abstract: Large Vision-Language Models (LVLMs) have made substantial advances in multimodal understanding and reasoning, but object hallucination remains a major challenge. One underlying issue is that models may assign high confidence to object predictions based on local visual cues without sufficient cross-patch structural support, allowing unreliable visual evidence to influence decoding. We use multi-scale patch shuffling to probe this issue. By disrupting cross-patch relationships at different scales while largely preserving local content, we find that some predictions remain order-consistent along the structural perturbation axis, whereas others do not, and these order-inconsistent predictions show about twice the object hallucination rate. Based on this observation, we propose Multi-scale Adaptive Structural Evidence Decoding (MASED), a training-free method for gate-controlled token-distribution calibration at inference time. A Je
    
[^390]: 正确、简洁且完整：面向自适应推理的多阶段训练

    Correct, Concise and Complete: Multi-stage Training for Adaptive Reasoning

    [https://arxiv.org/abs/2601.02972](https://arxiv.org/abs/2601.02972)

    该论文提出一种将监督微调与带自适应长度惩罚的强化学习相结合的多阶段训练方法，通过惩罚第一个正确答案之后产生的冗余token，有效缓解大模型“过度思考”问题，在保持准确率的同时显著缩短推理响应长度。

    

    arXiv:2601.02972v2 公告类型：replace-cross 摘要：大语言模型（LLM）的推理能力通过增加测试时计算量得到了显著提升，这通常以被称为思维链（CoT）的中间token形式实现。然而，CoT 往往会变得不必要地冗长，在不提升准确率的情况下增加计算成本，有时甚至会降低性能，这种现象被称为“过度思考”（overthinking）。我们提出了一种多阶段高效推理方法，将监督微调（通过拒绝采样或推理轨迹重格式化实现）与采用自适应长度惩罚的强化学习相结合。我们引入了一个轻量级的奖励函数，对在第一个正确答案之后生成的token进行惩罚，鼓励模型仅在有收益时才进行自我验证。我们在七个多样化的推理任务上进行了全面评估，分析了准确率与响应长度之间的权衡。我们的方法将响应长度减少了……（原文摘要在此处截断）

    arXiv:2601.02972v2 Announce Type: replace-cross  Abstract: The reasoning capabilities of large language models (LLMs) have improved substantially through increased test-time computation, typically in the form of intermediate tokens known as chain-of-thought (CoT). However, CoT often becomes unnecessarily long, increasing computation costs without improving accuracy and sometimes even degrading performance, a phenomenon known as "overthinking". We propose a multi-stage efficient reasoning method that combines supervised fine-tuning--via rejection sampling or reasoning trace reformatting--with reinforcement learning using an adaptive length penalty. We introduce a lightweight reward function that penalizes tokens generated after the first correct answer, encouraging the model to perform self-verification only when beneficial. We conduct a holistic evaluation across seven diverse reasoning tasks, analyzing the accuracy-response length trade-off. Our approach reduces response length by an 
    
[^391]: DiffusionBrowser：基于多分支解码器的交互式扩散预览

    DiffusionBrowser: Interactive Diffusion Previews via Multi-Branch Decoders

    [https://arxiv.org/abs/2512.13690](https://arxiv.org/abs/2512.13690)

    DiffusionBrowser 是一种轻量级读取器，可在冻结的视频扩散模型的任意去噪时间步和 transformer 块处快速生成 RGB 与场景内在预览（不到一秒且不改变原始轨迹），让用户无需等待完整生成即可交互式地观察中间结果，并揭示了中间特征“空间叠加”的现象。

    

    视频扩散模型在漫长的去噪轨迹过程中几乎不提供中间反馈，因此用户往往要等到完整样本计算完成后才发现不想要的场景或运动。我们提出了 DiffusionBrowser，这是一种面向冻结视频扩散模型的轻量级读取器，可在任意去噪时间步和 transformer 块处展示 RGB 及场景内在属性的预览。对于四秒长的视频，基于特征的预览推理耗时不到一秒，且不会改变原始去噪轨迹。我们发现中间特征在早期就已在语义和几何上具有信息量，即使它们仍然与运动、位置或几何上的其他可能性保持兼容——我们将这一现象称为“空间叠加”。确定性的 MSE 读取器会将这些可能性平均为模糊或不一致的预测；而寻求众数的损失函数则能产生清晰的预测，但该预测可能与最终输出不一致。

    arXiv:2512.13690v2 Announce Type: replace-cross  Abstract: Video diffusion models provide little intermediate feedback during their long denoising trajectories, so users often discover an unwanted scene or motion only after computing the complete sample. We present DiffusionBrowser, a lightweight readout for frozen video diffusion models that exposes RGB and scene-intrinsic previews at arbitrary denoising timesteps and transformer blocks. For a four-second video, preview inference from features takes under one second and leaves the original trajectory unchanged. We find that intermediate features become semantically and geometrically informative early, even while remaining compatible with alternatives in motion, position, or geometry---a phenomenon we call spatial superposition. A deterministic MSE readout averages these alternatives into blurry or inconsistent predictions. A mode-seeking loss produces a sharp prediction, but one that may disagree with the eventual output. DiffusionBro
    
[^392]: 一种语义增强的生成式基础模型改进病理图像合成

    A Semantically Enhanced Generative Foundation Model Improves Pathological Image Synthesis

    [https://arxiv.org/abs/2512.13164](https://arxiv.org/abs/2512.13164)

    CRAFTS是首个面向病理学的文本到图像生成式基础模型，通过新颖的相关性调控对齐机制抑制语义漂移，生成覆盖30种癌症类型的高质量病理图像，其增强的数据集可有效提升下游AI模型的性能。

    

    病理学临床级人工智能的发展受到多样化、高质量标注数据集稀缺的限制。生成模型提供了一种潜在的解决方案，但存在语义不稳定和形态幻觉的问题，这些问题损害了诊断的可靠性。为应对这一挑战，我们提出了组织合成的相关性调控对齐框架（CRAFTS），这是首个面向病理学专用文本到图像合成的生成式基础模型。CRAFTS利用在大约280万图像-文本对上的双阶段训练策略，引入了一种新颖的对齐机制来抑制语义漂移，从而确保生物学准确性。该模型生成了涵盖30种癌症类型的多样化病理图像，其质量通过客观指标和病理学家的评估得到了严格验证。此外，经CRAFTS增强的数据集可提升各种（下游任务的）性能……（原文摘要此处截断）

    arXiv:2512.13164v3 Announce Type: replace-cross  Abstract: The development of clinical-grade artificial intelligence in pathology is limited by the scarcity of diverse, high-quality annotated datasets. Generative models offer a potential solution but suffer from semantic instability and morphological hallucinations that compromise diagnostic reliability. To address this challenge, we introduce a Correlation-Regulated Alignment Framework for Tissue Synthesis (CRAFTS), the first generative foundation model for pathology-specific text-to-image synthesis. By leveraging a dual-stage training strategy on approximately 2.8 million image-caption pairs, CRAFTS incorporates a novel alignment mechanism that suppresses semantic drift to ensure biological accuracy. This model generates diverse pathological images spanning 30 cancer types, with quality rigorously validated by objective metrics and pathologist evaluations. Furthermore, CRAFTS-augmented datasets enhance the performance across various 
    
[^393]: EmoFeedback²：基于大型视觉语言模型奖励与文本反馈的连续情感图像生成强化

    EmoFeedback$^2$: Reinforcement of Continuous Emotional Image Generation via LVLM-based Reward and Textual Feedback

    [https://arxiv.org/abs/2511.19982](https://arxiv.org/abs/2511.19982)

    该论文提出EmoFeedback²范式，通过微调的大型视觉语言模型（LVLM）对生成图像进行情感评估，提供奖励信号与文本反馈，实现高质量、情感连续且保真度高的连续情感图像生成。

    

    连续情感图像内容生成（C-EICG）因其能够生成既符合用户描述又契合连续情感值的图像而迅速兴起。然而，现有方法缺乏来自生成图像的情感反馈，限制了对情感连续性的控制。此外，它们简单的情感-文本对齐方式无法根据图像内容自适应地调整情感提示，导致情感保真度不足。为解决这些问题，我们提出了一种新颖的“生成-理解-反馈”强化范式（EmoFeedback²）用于C-EICG，该范式利用微调后的大型视觉语言模型（LVLM）的推理能力，为生成具有连续情感的高质量图像提供奖励和文本反馈。具体而言，我们引入了一种情感感知的奖励反馈策略，其中LVLM评估生成图像的情感值并计算（摘要原文在此处被截断）……

    arXiv:2511.19982v4 Announce Type: replace-cross  Abstract: Continuous emotional image content generation (C-EICG) is emerging rapidly due to its ability to produce images aligned with both user descriptions and continuous emotional values. However, existing approaches lack emotional feedback from generated images, limiting the control of emotional continuity. Additionally, their simple emotion-text alignment fails to adaptively adjust emotional prompts according to image content, leading to insufficient emotional fidelity. To address these concerns, we propose a novel generation-understanding-feedback reinforcement paradigm (EmoFeedback$^2$) for C-EICG, which exploits the reasoning capability of the fine-tuned large vision-language model (LVLM) to provide reward and textual feedback for generating high-quality images with continuous emotions. Specifically, we introduce an emotion-aware reward feedback strategy, where the LVLM evaluates the emotional values of generated images and compu
    
[^394]: SPIKE：用于求解双曲守恒律的稳定物理信息核演化方法

    SPIKE: Stable Physics-Informed Kernel Evolution Method for Solving Hyperbolic Conservation Laws

    [https://arxiv.org/abs/2510.18266](https://arxiv.org/abs/2510.18266)

    SPIKE方法通过将再生核表示与幅值和节点的正则化演化相结合，并借助线性复杂度的插值优化框架求解，实现了无粘双曲守恒律中激波的高效稳定捕捉。

    

    我们提出了稳定物理信息核演化（SPIKE）方法，用于无粘双曲守恒律的数值计算。SPIKE通过强形式残差最小化来捕捉尖锐过渡，它将再生核表示与其幅值和节点的正则化演化相结合。Tikhonov正则化在激波形成过程中提供了平滑过渡机制。由此产生的参数优化问题通过Optimize via Interpolation框架求解，该框架将其转化为具有线性计算复杂度的正定块三对角系统。为解释激波捕捉机制，我们针对标量演化建立了幅值界，并量化了光滑区域的特征跟随行为，同时通过形式化的锐层分析解释了所观察到的集体Rankine–Hugoniot运动。数值实验表明误差随网格加密而递减，并展现出鲁棒性（原文摘要在此处截断）。

    arXiv:2510.18266v2 Announce Type: replace-cross  Abstract: We introduce the Stable Physics-Informed Kernel Evolution (SPIKE) method for numerical computation of inviscid hyperbolic conservation laws. SPIKE captures sharp transitions through strong-form residual minimization by combining a reproducing-kernel representation with regularized evolution of its amplitudes and knots. Tikhonov regularization provides a smooth transition mechanism through shock formation. The resulting parameter optimization is solved through the Optimize via Interpolation framework, which converts it into a positive-definite block tridiagonal system with linear computational cost. To explain the shock-capturing mechanism, we establish amplitude bounds for the scalar evolution and quantify characteristic following in smooth regions, while a formal sharp-layer analysis accounts for the observed collective Rankine--Hugoniot motion. Numerical experiments demonstrate decreasing errors under refinement, robustness o
    
[^395]: Justitia：通过选择性优待实现任务并行LLM智能体的公平高效调度

    Justitia: Fair and Efficient Scheduling of Task-parallel LLM Agents with Selective Pampering

    [https://arxiv.org/abs/2510.17015](https://arxiv.org/abs/2510.17015)

    Justitia通过在理想公平共享下依据完成顺序选择性优待智能体，结合以内存为中心的成本量化、轻量级成本预测和基于虚拟时间的公平排队算法，实现了任务并行LLM智能体的公平高效调度，在保证最坏情况延迟的同时提升整体性能。

    

    LLM智能体通常由并行的推理任务组成，被广泛用于解决现实世界中的问题。在共享GPU服务器上服务这类任务并行的LLM智能体时，调度器需要在保证最坏情况下性能的同时实现智能体的快速完成。围绕这一目标，我们的洞察是：在理想化的公平共享下，根据智能体的完成顺序有选择地对其加以优待。我们设计了Justitia，一个面向任务并行LLM智能体的公平且高效的调度器。鉴于内存是LLM服务中普遍存在的瓶颈，Justitia以内存为中心的方式量化智能体的真实成本。它还采用一种轻量级且准确的方法来预测智能体成本。最后，Justitia采用基于虚拟时间的公平排队算法来提升整体性能，并保证最坏情况下的延迟。我们在vLLM之上实现了Justitia，涉及多种智能体的实验结果表明，它能够显著……（摘要原文在此处截断）

    arXiv:2510.17015v3 Announce Type: replace-cross  Abstract: LLM agents, which often comprise parallel inference tasks, are commonly adopted to solve real-world problems. When serving such task-parallel LLM agents in shared GPU servers, the scheduler is expected to attain fast agent completion with guaranteed worst-case performance. For that objective, our insight is to selectively pamper agents based on their completion order under idealized fair-sharing. We design Justitia, a fair and also efficient scheduler for task-parallel LLM agents. Noticing that memory is prevalently a bottleneck in LLM serving, Justitia quantifies the true agent cost in a memory-centric manner. It also adopts a light-weight yet accurate method to predict agent costs. Finally, Justitia adopts a virtual-time based fair queuing algorithm to improve the overall performance with guaranteed worst-case delay. We have implemented Justitia atop vLLM, and experimental results involving diverse agents show that it can sub
    
[^396]: 预训练蛋白质语言模型的各向同性与几何特性

    Isotropy and Geometry of Pretrained Protein LMs

    [https://arxiv.org/abs/2510.10655](https://arxiv.org/abs/2510.10655)

    通过分析蛋白质语言模型嵌入空间的各向同性与几何特性，发现ProtBERT和ProtXLNet等主流模型高度各向异性、仅利用2-14个维度，而整合多种生物数据的多模态训练（如ProteinBERT）能显著提升各向同性和表示效率。

    

    大型预训练语言模型已经改变了自然语言处理领域，它们对蛋白质序列（被视为氨基酸字符字符串）的适应性应用也推动了蛋白质分析的发展。然而，蛋白质的独特性质，如可变的序列长度以及缺乏类似“词-句”的对应结构，使得对蛋白质语言模型进行更深入的理解成为必要。我们使用平均成对余弦相似度和IsoScore方法研究了蛋白质语言模型嵌入空间的各向同性，发现像ProtBERT和ProtXLNet这样的模型具有高度各向异性，在全局和局部表示中仅利用了2-14个维度。相比之下，ProteinBERT的多模态训练（整合了序列和基因本体数据）提高了各向同性，这表明多样化的生物学输入能够提升表示效率。我们还发现嵌入距离与基于序列比对的相似性分数之间仅存在微弱的相关性。

    arXiv:2510.10655v1 Announce Type: cross  Abstract: Large pretrained language models have transformed natural language processing, and their adaptation to protein sequences -- viewed as strings of amino acid characters -- has advanced protein analysis. However, the distinct properties of proteins, such as variable sequence lengths and lack of word-sentence analogs, necessitate a deeper understanding of protein language models (LMs). We investigate the isotropy of protein LM embedding spaces using average pairwise cosine similarity and the IsoScore method, revealing that models like ProtBERT and ProtXLNet are highly anisotropic, utilizing only 2--14 dimensions for global and local representations. In contrast, multi-modal training in ProteinBERT, which integrates sequence and gene ontology data, enhances isotropy, suggesting that diverse biological inputs improve representational efficiency. We also find that embedding distances weakly correlate with alignment-based similarity scores, pa
    
[^397]: 注视奖赏：基于回报引导对比学习的视觉注意力塑造

    Gaze on the Prize: Shaping Visual Attention with Return-Guided Contrastive Learning

    [https://arxiv.org/abs/2510.08442](https://arxiv.org/abs/2510.08442)

    该论文提出 Gaze on the Prize 框架，利用回报差异驱动的自监督对比学习训练可学习的中央凹注意力机制，使视觉强化学习智能体自动聚焦于任务相关像素，从而提升样本效率和学习稳定性。

    

    视觉强化学习（RL）智能体必须学会基于高维图像数据采取行动，而图像中只有一小部分像素与任务相关。这迫使智能体在无关特征上浪费探索和计算资源，导致样本效率低下且学习不稳定。为解决这一问题，受人类视觉中央凹机制的启发，我们提出了 Gaze on the Prize。该框架通过一个可学习的中央凹注意力机制（Gaze，注视）来增强视觉强化学习，并由智能体追求更高回报的经验（the Prize，奖赏）所衍生的自监督信号进行引导。我们的关键洞察是：回报差异揭示了什么最重要——如果两个相似的表征产生了不同的结果，那么它们的区分性特征很可能与任务相关，注视机制应相应地聚焦于这些特征。该方法通过回报引导的对比学习实现：我们将相似的视觉表征分组为正样本和负样本……

    arXiv:2510.08442v3 Announce Type: replace-cross  Abstract: Visual Reinforcement Learning (RL) agents must learn to act based on high-dimensional image data where only a small fraction of the pixels is task-relevant. This forces agents to waste exploration and computational resources on irrelevant features, leading to sample-inefficient and unstable learning. To address this, inspired by human visual foveation, we introduce Gaze on the Prize. This framework augments visual RL with a learnable foveal attention mechanism (Gaze), guided by a self-supervised signal derived from the agent's experience pursuing higher returns (the Prize). Our key insight is that return differences reveal what matters most: if two similar representations produce different outcomes, their distinguishing features are likely task-relevant, and the gaze should focus on them accordingly. This is realized through return-guided contrastive learning: we group similar visual representations into positives and negatives
    
[^398]: 微型交通中的机器学习：数据集、技术与应用的系统综述

    Machine Learning in Micromobility: A Systematic Review of Datasets, Techniques, and Applications

    [https://arxiv.org/abs/2508.16135](https://arxiv.org/abs/2508.16135)

    本综述系统梳理了2019至2024年间95项研究，从数据集特征、机器学习技术及应用场景三个维度对微型交通领域的研究现状进行了结构化总结。

    

    微型交通系统包括自行车、电动自行车和电动滑板车等轻型低速车辆，已成为城市交通的重要组成部分，具有缓解交通拥堵、空气污染和高昂交通成本的潜力。微型交通的成功应用需要对复杂系统进行优化，以提升运营效率、减轻环境影响并保障用户安全。机器学习方法在这些系统中被越来越多地用于支持预测和决策。现有综述在微型交通数据集、机器学习方法和应用场景的覆盖范围上各不相同。本综述综合了2019年1月至2024年7月的95项研究，对微型交通领域的数据集、机器学习技术及其应用进行了结构化梳理。具体而言，我们收集并分析了微型交通相关数据集的空间、时间和特征属性……

    arXiv:2508.16135v2 Announce Type: replace-cross  Abstract: Micromobility systems, which include lightweight and low-speed vehicles such as bicycles, e-bikes, and e-scooters, have become an important part of urban transportation, with the potential to address traffic congestion, air pollution, and high transportation costs. Successful utilisation of micromobility requires optimisation of complex systems for operational efficiency, environmental impact mitigation, and user safety. Machine Learning (ML) methods are increasingly used to support prediction and decision-making in these systems. Existing reviews differ in their coverage of micromobility datasets, ML methods, and application settings. This review synthesises 95 studies from January 2019 to July 2024, providing a structured review of datasets, ML techniques, and their applications in micromobility. Specifically, we collect and analyse micromobility-related datasets in terms of their spatial, temporal, and feature-based characte
    
[^399]: 一种集体主义的、经济视角的人工智能愿景

    A Collectivist, Economic Vision for AI

    [https://arxiv.org/abs/2507.06268](https://arxiv.org/abs/2507.06268)

    该论文提出人工智能的发展不应仅以人类个体认知为基准去追求更多数据和算力，而应在算法设计层面将经济与社会概念同计算与推理概念深度融合，正视智能的社会与文化根源。

    

    信息技术正处于一场革命之中，无处不在的数据收集和机器学习正以前所未有的方式影响着人类世界。“智能”一词被用作这项技术发展的指路明灯，而人类认知则被视为基准。这种观点忽视了一个事实：人类是社会性动物，我们的智能在很大程度上源于社会和文化。此外，未能将智能的各个方面恰当地置于社会层面的考量，导致技术带来的社会影响往往被当作事后才思考的问题。前进的道路不仅仅是更多的数据和算力，也不仅仅是更多关注认知或符号表示，而是在算法设计层面将经济和社会概念与计算和推理概念进行彻底的融合。

    arXiv:2507.06268v4 Announce Type: replace-cross  Abstract: Information technology is in the midst of a revolution in which omnipresent data collection and machine learning are impacting the human world as never before. The word ``intelligence'' is being used as a North Star for the development of this technology, with human cognition viewed as a baseline. This view neglects the fact that humans are social animals and that much of our intelligence is social and cultural in origin. Moreover, failing to properly situate aspects of intelligence at the social level contributes to the treatment of the societal consequences of technology as an afterthought. The path forward is not merely more data and compute, and not merely more attention paid to cognitive or symbolic representations, but a thorough blending of economic and social concepts with computational and inferential concepts at the level of algorithm design.
    
[^400]: 基础模型需要数字孪生表示

    Foundation Models Need Digital Twin Representations

    [https://arxiv.org/abs/2505.03798](https://arxiv.org/abs/2505.03798)

    本论文提出基础模型应采用以结果为导向的数字孪生表示替代当前的token表示，以克服统计相关性学习在跨模态语义一致性、细粒度时空动态捕捉和因果推理方面的固有局限性。

    

    当前的基础模型（FMs）依赖于将连续的真实世界多模态数据直接碎片化为离散token的表示方式。这限制了基础模型仅能通过统计相关性来学习真实世界的知识和关系，而无法利用显式的领域知识。因此，当前的基础模型在跨模态保持语义一致性、捕捉细粒度的时空动态以及执行因果推理方面存在困难。这些局限性无法通过简单地扩大模型规模或扩充数据集来克服。本观点论文认为，机器学习社区应当考虑采用数字孪生（DT）表示——即以结果为导向（面向特定目的）的数字表示，作为数字孪生（维护目标实体的同步化、必要简化表示的软件系统）的构建模块——来替代当前的token表示。

    arXiv:2505.03798v2 Announce Type: replace-cross  Abstract: Current foundation models (FMs) rely on token representations that directly fragment continuous real-world multimodal data into discrete tokens. They limit FMs to learning real-world knowledge and relationships purely through statistical correlation rather than leveraging explicit domain knowledge. Consequently, current FMs struggle with maintaining semantic coherence across modalities, capturing fine-grained spatial-temporal dynamics, and performing causal reasoning. These limitations cannot be overcome by simply scaling up model size or expanding datasets. This perspective paper argues that the machine learning community should consider digital twin (DT) representations, which are outcome-driven (purpose-specific) digital representations that serve as building blocks of digital twins, i.e., software systems that maintain synchronized, necessarily reductive representations of a target entity, as an alternative to the token rep
    
[^401]: 数据特征间关系的一种新方法——基于对数学、技术与因果方法论的全面考察

    A novel approach to the relationships between data features -- based on comprehensive examination of mathematical, technological, and causal methodology

    [https://arxiv.org/abs/2502.15838](https://arxiv.org/abs/2502.15838)

    该论文提出收敛融合范式（CFP）理论，通过引入希尔伯特空间与后向因果，将数据特征关系重新解释为涌现结构，为反事实推理和因果建模中的共同原因问题提供了更精确、更全面的解决方案。

    

    人工智能（AI）的快速发展引发了对透明度、问责性和可解释性的担忧，反事实推理已成为解决这些问题的关键方法之一。然而，当前的数学、技术和因果方法论依赖于外部化技术，将特征关系在单一坐标空间内进行标准化处理，这往往会扭曲特征间内在的相互作用。本研究提出了收敛融合范式（CFP）理论，这是一个整合数学、技术与因果三种视角的框架，旨在对特征关系进行更精确、更全面的分析。CFP理论引入了希尔伯特空间和后向因果（backward causation），将特征关系重新解释为涌现结构，为因果建模中的一个根本性挑战——共同原因问题——提供了潜在的解决方案。从数学—技术视角出发，该方法利用了黎曼（几何）……

    arXiv:2502.15838v2 Announce Type: replace  Abstract: The expansion of artificial intelligence (AI) has raised concerns about transparency, accountability, and interpretability, with counterfactual reasoning emerging as a key approach to addressing these issues. However, current mathematical, technological, and causal methodologies rely on externalization techniques that normalize feature relationships within a single coordinate space, often distorting intrinsic interactions. This study proposes the Convergent Fusion Paradigm (CFP) theory, a framework integrating mathematical, technological, and causal perspectives to provide a more precise and comprehensive analysis of feature relationships. CFP theory introduces Hilbert space and backward causation to reinterpret the feature relationships as emergent structures, offering a potential solution to the common cause problem -- a fundamental challenge in causal modeling. From a mathematical -- technical perspective, it utilizes a Riemannian
    
[^402]: Speech-FT：合并预训练与微调语音表征模型以实现跨任务泛化

    Speech-FT: Merging Pre-trained And Fine-Tuned Speech Representation Models For Cross-Task Generalization

    [https://arxiv.org/abs/2502.12672](https://arxiv.org/abs/2502.12672)

    该论文提出 Speech-FT 两阶段微调框架，先进行减少表征漂移的微调，再与预训练模型进行权重空间插值合并，从而在提升特定任务性能的同时保留语音表征模型的跨任务泛化能力。

    

    微调语音表征模型可以提升模型在特定任务上的性能，但往往会损害其跨任务泛化能力。这种性能退化通常是由表征的过度变化引起的，导致模型难以保留预训练期间学习到的信息。现有的方法（例如在微调过程中对权重变化进行正则化）可能无法与预训练模型保持足够高的特征相似度，因而可能丧失跨任务泛化能力。为了解决这一问题，我们提出了 Speech-FT，这是一种新颖的两阶段微调框架，旨在在受益于微调的同时保持跨任务泛化能力。Speech-FT 首先应用专门设计的微调以减少表征漂移，随后通过与预训练模型进行权重空间插值来恢复跨任务泛化能力。我们在 HuBERT、wav2vec 2.0、DeCoAR 2.0 等模型上进行了大量实验（摘要在此处被截断）。

    arXiv:2502.12672v5 Announce Type: replace-cross  Abstract: Fine-tuning speech representation models can enhance performance on specific tasks but often compromises their cross-task generalization ability. This degradation is often caused by excessive changes in the representations, making it difficult to retain information learned during pre-training. Existing approaches, such as regularizing weight changes during fine-tuning, may fail to maintain sufficiently high feature similarity with the pre-trained model, and thus could possibly lose cross-task generalization. To address this issue, we propose Speech-FT, a novel two-stage fine-tuning framework designed to maintain cross-task generalization while benefiting from fine-tuning. Speech-FT first applies fine-tuning specifically designed to reduce representational drift, followed by weight-space interpolation with the pre-trained model to restore cross-task generalization. Extensive experiments on HuBERT, wav2vec 2.0, DeCoAR 2.0, and Wa
    
[^403]: 生成模型中数据生成的一种新颖方法

    A novel approach to data generation in generative model

    [https://arxiv.org/abs/2502.10092](https://arxiv.org/abs/2502.10092)

    本文提出收敛融合范式（CFP）理论这一新颖几何框架，通过伴随质变的维度扩展重新定义生成模型的数据生成过程，从而解决可识别性问题和LLM幻觉等关键挑战。

    

    变分自编码器（VAE）和其他生成模型被广泛应用于人工智能领域以合成新数据。然而，当前的方法依赖于欧几里得几何假设和统计近似，无法捕捉数据生成的结构性和涌现性特征。本文提出了收敛融合范式（CFP）理论，这是一种新颖的几何框架，通过整合伴随质变的维度扩展来重新定义数据生成。通过修改潜在空间几何以与涌现的高维结构相互作用，CFP理论解决了可识别性问题以及大型语言模型（LLM）中幻觉等意外伪影等关键挑战。CFP理论基于两个关键的概念假设，重新定义了生成模型如何构建数据与算法之间的关系。通过CFP理论的视角，我们对（摘要截断）

    arXiv:2502.10092v2 Announce Type: replace-cross  Abstract: Variational Autoencoders (VAEs) and other generative models are widely employed in artificial intelligence to synthesize new data. However, current approaches rely on Euclidean geometric assumptions and statistical approximations that fail to capture the structured and emergent nature of data generation. This paper introduces the Convergent Fusion Paradigm (CFP) theory, a novel geometric framework that redefines data generation by integrating dimensional expansion accompanied by qualitative transformation. By modifying the latent space geometry to interact with emergent high-dimensional structures, CFP theory addresses key challenges such as identifiability issues and unintended artifacts like hallucinations in Large Language Models (LLMs). CFP theory is based on two key conceptual hypotheses that redefine how generative models structure relationships between data and algorithms. Through the lens of CFP theory, we critically ex
    
[^404]: SMILE-UHURA挑战赛——基于超高分辨率7T磁共振血管造影的介观尺度小血管分割

    SMILE-UHURA Challenge -- Small Vessel Segmentation at Mesoscopic Scale from Ultra-High Resolution 7T Magnetic Resonance Angiograms

    [https://arxiv.org/abs/2411.09593](https://arxiv.org/abs/2411.09593)

    SMILE-UHURA挑战赛通过提供公开的7T超高分辨率磁共振血管造影标注数据集，推动了介观尺度脑部小血管分割算法的发展。

    

    7特斯拉MRI系统的出现使得获取更高空间分辨率图像成为可能，使大脑中此类血管的可视化成为现实。然而，公开可用标注数据集的缺乏阻碍了稳健的、机器学习驱动的分割算法的发展。为了应对介观血管分割的复杂性，并强调需要先进技术来处理“超高分辨率”数据中固有高噪声水平和低血管-背景对比度的问题，SMILE-UHURA挑战赛应运而生。该挑战赛与2023年在哥伦比亚卡塔赫纳（及线上）举行的IEEE国际生物医学成像研讨会（ISBI 2023）联合举办，旨在为从事相关课题研究的学者提供一个交流平台。SMILE-UHURA挑战赛通过提供时间飞跃法（Time-of-Flight）血管造影的标注数据集，填补了公开可用标注数据集的空白……

    arXiv:2411.09593v4 Announce Type: replace-cross  Abstract: The advent of 7 Tesla MRI systems has enabled the acquisition of higher spatial resolution images, making it possible to visualise such vessels in the brain. However, the lack of publicly available annotated datasets has impeded the development of robust, machine learning-driven segmentation algorithms. To address the complexities of mesoscopic vessel segmentation and to highlight the need for advanced techniques to manage the high noise levels and poor vessel-to-background contrast inherent in "ultra-high-resolution" data, the SMILE-UHURA challenge was organised. This challenge, held in conjunction with the IEEE International Symposium on Biomedical Imaging (ISBI) 2023, in Cartagena de Indias, Colombia (and virtually), aimed to provide a platform for researchers working on related topics. The SMILE-UHURA challenge addresses the gap in publicly available annotated datasets by providing an annotated dataset of Time-of-Flight ang
    
[^405]: 音频动态范围压缩与扩展的混合模型驱动反演

    Hybrid Model-Driven Inversion of Audio Dynamic Range Compression and Expansion

    [https://arxiv.org/abs/2411.04337](https://arxiv.org/abs/2411.04337)

    本文提出了一种混合模型驱动方法，推导出动态范围扩展的解析反演方法，实现对压缩与扩展的统一反演，并结合分类与回归的混合参数估计框架克服了对精确参数值的依赖。

    

    动态范围控制是一种广泛使用的音频效果，用于调整信号动态，应用于音乐制作、广播和语音处理等领域。反演DRC在恢复原始动态、实现重新混音以及提升整体音频质量方面具有广泛的重要性。现有的DRC反演方法要么忽略关键参数，要么依赖精确的参数值，而精确的参数值往往难以准确估计。为解决这一局限性，我们做出了两项主要贡献。首先，基于一个广泛使用的基于模型的压缩反演框架，我们推导并验证了一种针对动态范围扩展的解析反演方法，实现了对压缩和扩展效果的统一处理。其次，我们提出了一种结合分类和回归策略的混合参数估计框架：分类从预定义的库中识别配置档案，而回归则估计……

    arXiv:2411.04337v3 Announce Type: replace-cross  Abstract: Dynamic Range Control (DRC) is a widely used audio effect that adjusts signal dynamics for applications in music production, broadcasting, and speech processing. Inverting DRC is of broad importance in restoring the original dynamics, enabling remixing, and enhancing the overall audio quality. Existing DRC inversion methods either overlook key parameters or rely on precise parameter values, which can be challenging to estimate accurately. To address this limitation, we make two main contributions. First, building on a widely used model-based compression inversion framework, we derive and validate an analytical inversion method for dynamic range expansion, enabling a unified treatment of both compression and expansion effects. Second, we propose a hybrid parameter estimation framework that combines classification and regression strategies: classification identifies a profile from a predefined library, while regression estimates 
    
[^406]: AFSPP: 利用大语言模型塑造偏好和个性的代理框架

    AFSPP: Agent Framework for Shaping Preference and Personality with Large Language Models. (arXiv:2401.02870v1 [cs.MA])

    [http://arxiv.org/abs/2401.02870](http://arxiv.org/abs/2401.02870)

    提出了一个用于塑造偏好和个性的代理框架（AFSPP），可以探索社交网络和主观意识对基于大语言模型的代理的偏好和个性形成的影响，并成功复制了几个人类个性实验的关键发现。

    

    大语言模型的发展引入了一种新的方法来研究人类行为仿真。最近的研究利用基于大语言模型的代理创建了一个社会学研究环境，代理基于大语言模型的未过滤特征展示行为。然而，这些研究忽视了在类似人类环境中的迭代发展 - 人类的偏好和个性是复杂的，受到各种因素的影响，并且因环境和主观影响而不断变化。鉴于这一观察，我们提出了一个用于塑造偏好和个性的代理框架（AFSPP），探索社交网络和主观意识对基于大语言模型的代理的偏好和个性形成的多方面影响。通过AFSPP，我们首次成功复制了几个人类个性实验的关键发现。其他基于AFSPP的实验结果表明，计划制定...

    The evolution of Large Language Models (LLMs) has introduced a new paradigm for investigating human behavior emulation. Recent research has employed LLM-based Agents to create a sociological research environment, in which agents exhibit behavior based on the unfiltered characteristics of large language models. However, these studies overlook the iterative development within a human-like setting - Human preferences and personalities are complex, shaped by various factors and subject to ongoing change as a result of environmental and subjective influences. In light of this observation, we propose Agent Framework for Shaping Preference and Personality (AFSPP), exploring the multifaceted impact of social networks and subjective consciousness on LLM-based Agents' preference and personality formation. With AFSPP, we have, for the first time, successfully replicated several key findings from human personality experiments. And other AFSPP-based experimental results indicate that plan making, s
    

