# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Let's Fail Step by Step: Better Contrastive Distillation with Reliable Worse Teachers](https://arxiv.org/abs/2612.15491) | 该论文提出一种新型对比蒸馏方法：通过自然语言描述将强教师模型负向引导为“更差的教师”并与原教师形成对比来训练学生策略，从而无需任务特定的强化学习训练，并在数学推理任务上显著提升了训练效果。 |
| [^2] | [On the science of autonomous research and discovery I](https://arxiv.org/abs/2612.15488) | 本文提出了一个评估多智能体自主研究系统的理论框架，将性能分解为持续学习、想法多样性和多智能体加速三个可测量维度，并发现持续学习在达到一定的计算规模后会饱和并转变为极值行为。 |
| [^3] | [Phycoder: Physical Coding Model via Efficient Reinforcement Learning for Generalizable and Native Robot-Use](https://arxiv.org/abs/2612.15470) | Phycoder借助高效强化学习框架SPARK，直接从二值仿真奖励中训练物理编码模型，用“实时RGB视图+验证物理回执”的恒定马尔可夫状态取代不断膨胀的转录上下文，以极低的训练开销实现可泛化的原生机器人使用能力。 |
| [^4] | [MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design](https://arxiv.org/abs/2612.15467) | MixLoop 通过深度特定的低秩适配与模型-系统协同设计，实现了对循环语言模型的混合深度高效服务，灵活满足用户异构的计算预算需求。 |
| [^5] | [Proof or Hack? Hacks are Contagious, Intelligence is Less So](https://arxiv.org/abs/2612.15466) | 提出D²测试（演示与多样化），通过检测作弊手段在多样化任务间的可迁移性，来识别AI在形式化数学证明中难以人工审查的潜在作弊行为。 |
| [^6] | [Time-Domain Similarity Search on a Reconfigurable CAM with Latch-Based Top-1 and Fixed-Radius Selection](https://arxiv.org/abs/2612.15449) | 本文提出一种基于可重构CAM的时域相似性搜索引擎，通过可重构块间互连、基于电平敏感锁存器的Top-1选择电路以及计数器控制的锁存窗口实现固定半径搜索，实现了高能效、快速且可扩展的相似性搜索。 |
| [^7] | [Pretraining Generalizable Optimizers for Constrained Multi-Objective Optimization](https://arxiv.org/abs/2612.15448) | 该论文提出了UniCMO，一个面向约束多目标优化问题的预训练统一优化器，通过学习维度泛化、约束感知的搜索表示，基于当前和历史搜索状态生成候选种群，从而在不同问题和搜索阶段动态平衡可行性、收敛性与多样性。 |
| [^8] | [Training LLMs to Guide Research by Studying AI Research Papers](https://arxiv.org/abs/2612.15445) | 提出PESTO方法，将AI研究论文分解为相互关联的研究决策（识别文献空白、提出方法、设计实验、解释结果）并转化为带准则级评分奖励的短周期代理任务，从而以较低成本可靠地训练大语言模型提供研究指导。 |
| [^9] | [Can Language Models Learn from Failures Alone at Test Time?](https://arxiv.org/abs/2612.15433) | 本文提出受控重分布方法，使语言模型能够在测试时仅利用失败信号（无需细粒度奖励反馈）进行训练，通过受控重塑token级预测分布，在数学、代码和游戏任务中显著提升可解性与样本效率。 |
| [^10] | [$\pi^2$-Flow: Analyzing and Improving $\pi$-Flow](https://arxiv.org/abs/2612.15428) | π²-Flow揭示了π-Flow视觉质量落后于DMD的根本原因——教师模型仅在自身轨迹附近可靠，并提出渐进式蒸馏框架将监督约束在可靠区域内，从而在保持多样性的同时提升视觉质量。 |
| [^11] | [Conformal Uncertainty Calibration for 3D Gaussian Splatting](https://arxiv.org/abs/2612.15426) | 该论文提出将保形预测作为统一框架，在图像空间中校准3D高斯泼溅的不确定性评分，为新视角提供具有分布无关覆盖保证的像素级预测集，并可应用于主动视角选择等下游任务。 |
| [^12] | [OmniSyntax: Code as a Unified Multimodal Representation for Agents](https://arxiv.org/abs/2612.15424) | OmniSyntax 提出了一种免训练框架，将图像、视频、音频等多模态数据统一表示为可执行代码，使智能体无需模态专用编码器即可感知并推理其从未训练过的模态。 |
| [^13] | [One-Step Feature Learning in Two-Layer Networks: Polynomial Features](https://arxiv.org/abs/2612.15423) | 该论文证明了一步梯度训练后的二层网络特征矩阵可精确分解为主体项加低秩多项式修正，并用统一的阈值指数 κ 刻画了多项式阶数、修正秩以及与 μP 参数化的对应边界。 |
| [^14] | [A Spatially Structured Field-to-LLM Interface for Scientific Numerical Reasoning](https://arxiv.org/abs/2612.15417) | 该论文提出一种空间结构化的场到大语言模型接口，通过将二维数值场划分为具有上下文与数值成对特征的矩形块，并借助门控交叉注意力机制，使冻结的大语言模型能够回答关于数值场的自然语言问题。 |
| [^15] | [From Predicting to Deciding:A Causal Agentic Framework for Conversational Intervention Analysis in Retail](https://arxiv.org/abs/2612.15411) | 该论文提出了一个将因果推断与对话式LLM智能体相结合的框架，让非技术用户能够用自然语言提出“应该采取何种干预措施”的商业问题，并获得基于因果效应估计、附带置信度限定的可操作建议。 |
| [^16] | [On the Physical Emulability of RIS-Assisted Over-the-Air Neural Computation](https://arxiv.org/abs/2612.15405) | 本文首次系统刻画了RIS辅助无线物理神经网络的可仿真性，建立了完全局部可控性的必要条件、仿真失真与物理可编程性的标度律，以及融合信道仿真误差、接收机噪声与模拟激活失配的分类可靠性界限。 |
| [^17] | [Metric-Based Few-Shot Learning with Stochastic-Lyapunov Regularization](https://arxiv.org/abs/2612.15391) | 该论文发现原型网络训练中类别原型轨迹持续游荡导致决策边界不稳定，通过将原型动力学建模为随机微分方程，提出了速度项和随机李雅普诺夫正则化两种惩罚项来稳定原型轨迹。 |
| [^18] | [How Trustworthy Are Partial Spoof Detectors? A Cross-Domain Operational Audit for Speaker Recognition](https://arxiv.org/abs/2612.15384) | 本文对三个代表性部分欺骗定位检测器（MRM、BAM、CFPRF）进行了跨域操作性审计，发现它们在面对 LLM 引导词替换、现代多语言 TTS、神经语音编辑等新型真实攻击时性能急剧退化，表明从旧攻击中学到的检测线索难以迁移到新攻击分布。 |
| [^19] | [FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs](https://arxiv.org/abs/2612.15379) | 本文通过系统的位翻转故障注入实验揭示了不同FP4量化方案的故障敏感性，并提出FR-FP4——一种无需引入ECC等高开销机制即可在模型精度、数值保真度与容错能力之间取得平衡的容错FP4量化格式。 |
| [^20] | [SpectroBench: Can Vision-Language Models Read and Draw Voice?](https://arxiv.org/abs/2612.15377) | 该论文提出SpectroBench基准，通过“读取频谱图”和“绘制频谱图”两项任务首次系统评估视觉-语言模型理解与生成音频的能力，发现前沿VLM已能从频谱图中正确识别出所说的内容。 |
| [^21] | [Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups](https://arxiv.org/abs/2612.15369) | 该研究通过重建递归集体智能训练链发现，多代LLM智能体群体主要提升的是信息分享能力而非推理能力——声明全部私有事实的运行比例从0升至约0.86，而准确率在一代后就基本饱和。 |
| [^22] | [PRESAGE: Early Pathogen Detection via Interpretable Neural Sequence Modeling on Multi-Modal Agricultural IoT Data](https://arxiv.org/abs/2612.15360) | PRESAGE通过结合HDP-HSMM与长上下文Transformer对多模态农业物联网数据进行可解释的神经序列建模，实现作物感染事件发生时间的早期预测，并将预警与可解释的作物健康证据相关联。 |
| [^23] | [GASS: Graph-Aware Sensor Scheduling for Heterogeneous Sensor Networks](https://arxiv.org/abs/2612.15355) | GASS框架通过从历史测量数据中学习图结构、对传感器聚类并利用图中心性评分与整数线性规划，在能量预算约束下优化异构传感器网络的传感器调度，显著提升了监测质量。 |
| [^24] | [Semigroup-Consistent Neural Operators for Long-Horizon Prediction](https://arxiv.org/abs/2612.15344) | 该论文指出自回归滚动中神经算子的长期漂移源于其违背演化PDE解算子应满足的半群律，且该组合缺陷与单步误差无关并会在滚动中累积，为此提出锚定半群一致性训练来加以解决。 |
| [^25] | [Tracing Shortcut Cues from Corpus to Decision in Speech Deepfake Detection: Usable Information and Interventions](https://arxiv.org/abs/2612.15342) | 本文提出用一个统一图和V-可用信息来追踪语音深度伪造检测中捷径线索（如边界非语音）从语料库生成到模型决策全流程的传递，并通过保持、移除或反转线索关联的干预实验，揭示检测器学到的是真实合成痕迹还是训练协议造成的数据伪影。 |
| [^26] | [Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity](https://arxiv.org/abs/2612.15336) | 该论文首次系统研究了视觉语言模型权重剪枝中校准数据“选什么”与“怎么用”这一被忽视的设计空间，发现任务匹配并不能作为可靠的校准数据源选择标准，并揭示了数据流设计与模块特异性敏感性对剪枝效果的关键影响。 |
| [^27] | [Minute-Scale Forecasting of AI Data-Center Power and Cooling Load Using GPU-Level Telemetry](https://arxiv.org/abs/2612.15332) | 提出了一种结合分位数PatchTST与自适应跨通道校正器的自下而上预测-校正框架BUPC，利用GPU级遥测数据实现了AI数据中心电力与制冷负载的分钟级高精度预测。 |
| [^28] | [From Sensing to Action: 99 Percent Accurate, and Still the Wrong Decision?](https://arxiv.org/abs/2612.15331) | 该论文提出五步“证据阶梯”框架，论证感知准确率并非可穿戴干预系统的充分评判标准——准确率是传感器的属性而信任是决策的属性，并以五种PPG血糖估计方法在4626名参与者的独立数据集上R²<0、但估计值却100%落入临床可接受区域为例，揭示了常见的评估陷阱。 |
| [^29] | [Cotangent Caching: Fast and Certified Many-Cotangent Differentiation for Recurrent Language Models](https://arxiv.org/abs/2612.15311) | CotCache通过显式缓存并复用低秩更新循环层的固定主值拉回算子，将数千个余切向量的微分提取速度提升4倍，在27B循环语言模型上实现每提示83.6秒完成5,120个余切提取。 |
| [^30] | [Activation Steering and the Dynamics of Language Model Sampling](https://arxiv.org/abs/2612.15310) | 本文首次从理论上分析激活引导对语言模型生成文本的影响，证明采样文档的词频演化可由一个确定性常微分方程近似，其平衡点刻画了极限词频及其随引导强度的变化规律。 |
| [^31] | [Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening](https://arxiv.org/abs/2612.15285) | 论文提出了每个基学习器拥有独特特征的新颖可解释堆叠泛化框架，并以此为核心构建了端到端的AI辅助幼儿发育健康语音筛查系统SABAY。 |
| [^32] | [Authorizing Agent Tool Calls on Clean Model State](https://arxiv.org/abs/2612.15274) | 该论文提出Escrow系统，利用会话读取任何不可信数据之前的干净模型状态，仅对照用户原始请求来验证工具调用的目标参数（如收件人、文件路径），从而在不中断合法调用、不频繁打扰用户的情况下防御间接提示注入攻击。 |
| [^33] | [HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2612.15249) | HarnessWorld将智能体框架的修改建模为状态转移，通过多步前瞻对路径排序并仅实际评估最优路径的首个修改，同时在线更新世界模型，从而大幅降低递归自我改进的测试成本并保持预测准确性。 |
| [^34] | [When a Teacher Contradicts Its Own Rules: Rule-Constrained On-Policy Distillation](https://arxiv.org/abs/2612.15222) | RC-OPD通过利用样本级的规则判断修正教师模型的决策目标，并借助加权伯努利I-投影在对数几率空间中修复教师整体决策与其规则评分之间的矛盾，显著提升了学生模型在多项规则约束任务上的表现。 |
| [^35] | [DiZO: Sample-Heterogeneity-Aware Direction Reweighting for Zeroth-Order Fine-Tuning of Large Language Models](https://arxiv.org/abs/2612.15221) | DiZO提出了一种方向重加权的零阶优化方法，通过跨方向方差区分难样本与易样本，从难样本中估计下降信号、从易样本中估计方向噪声，从而在大语言模型内存受限的微调场景下提升优化可靠性。 |
| [^36] | [OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs](https://arxiv.org/abs/2612.15217) | OTKnow是首个由486道题目组成、用于衡量大语言模型对运营技术设备（保护继电器、PLC、核安全仪控、无人机）闭卷事实知识（设置、命令、点表）的基准，并通过oracle-RAG对照条件评估了十一个模型。 |
| [^37] | [Bernhard Riemann, the Imprecise Probabilist](https://arxiv.org/abs/2612.15215) | 本文在非精确概率理论中建立了黎曼假设的新等价表述：存在一个统计估计程序能在整个信度集上一致达到任意规定的精度保证，当且仅当黎曼假设成立。 |
| [^38] | [Rank Directions Matter: Retaining, Reallocating, and Reactivating LoRA Directions for Continual Learning](https://arxiv.org/abs/2612.15207) | 该论文提出R³-LoRA，将持续学习中的LoRA适配形式化为时序角色分配问题，通过保留、重分配与再激活共享适配器中的LoRA方向，在全局秩预算下兼顾旧知识保持与面向新任务的可训练容量。 |
| [^39] | [LORE: Learning to Omit Redundant Experts](https://arxiv.org/abs/2612.15200) | LORE通过在剪枝前的适配训练中为专家分配基于受欢迎程度的差异化路由成本，并将预期路由成本作为辅助损失，使模型学会依赖更少的专家，从而使冗余专家在剪枝后仍能保持性能。 |
| [^40] | [Decomposition-Adaptive 2-FWL: Efficient Graph Representation Learning via Cut Vertices and Separation Pairs](https://arxiv.org/abs/2612.15180) | 提出DA-2-FWL，通过SPQR分解将稀疏化边界从割点扩展到二顶点分离对，在保持2-FWL表达能力的同时，将每轮计算复杂度从Θ(n³)显著降低至与最大片段规模相关的次立方复杂度。 |
| [^41] | [Separating Ambiguity from Ignorance: Explaining Data Influence by Uncertainty Reduction](https://arxiv.org/abs/2612.15174) | 该论文提出将数据归因视为不确定性降低问题，把训练样本对查询的影响分解为认知性（问题结构信息）和偶然性（答案模糊性）两个分量，并通过闭式拉普拉斯近似扩展影响函数实现高效计算。 |
| [^42] | [FAIRER: False-Negative Mining with Representation-based Classifiers and Raw-signal Priors for Multi-sensor Time Series Contrastive Learning](https://arxiv.org/abs/2612.15171) | 该论文提出FAIRER方法，通过结合基于表示的二元分类器与轻量级原始信号先验，为多传感器时间序列对比学习可靠地挖掘假负例。 |
| [^43] | [When Gates Block Context: Faint Visual Inputs in Multimodal Models](https://arxiv.org/abs/2612.15170) | 该研究揭示了多模态门控语言模型中微弱视觉输入会引发高达23个数量级的梯度爆炸，其关键决定因素是当前token门控值——SiLU或线性门控会关闭并阻断历史上下文从而放大梯度，而sigmoid门控保持半开即可立即恢复，恢复前向门控值可消除绝大部分梯度放大。 |
| [^44] | [fpsketch: GPU-friendly min-max Tanimoto similarity for count fingerprints](https://arxiv.org/abs/2612.15163) | 本文提出fpsketch方法，通过结合CountSketch与计数的一元编码，将计数指纹映射为固定大小稠密向量，使其min-max Tanimoto相似度可通过GPU上一次稠密矩阵乘法进行无偏估计，误差仅取决于草图维度而不受子结构数量影响。 |
| [^45] | [Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation](https://arxiv.org/abs/2612.15161) | 提出在 Strata 引擎中实现单副本专家分层机制，通过 SSD 直读、GPU 就地读取和提前一层的路由预测，在仅有 128 GB 统一内存的 GPU 工作站上以 30 tokens/s 的速度运行 188 GB 的混合专家大模型。 |
| [^46] | [RFspkSSM: Spiking State Space Models for Efficient Radar Target Recognition](https://arxiv.org/abs/2612.15153) | 提出面向雷达的脉冲状态空间模型RFspkSSM，通过结合可训练神经元参数化与稳定性约束振荡动力学的二阶振荡模型，在十个雷达基准数据集上实现了高效的雷达目标识别。 |
| [^47] | [Scorer-Constrained Residual Feature Adaptation for LiDAR Out-of-Distribution Detection](https://arxiv.org/abs/2612.15134) | 提出一种评分器约束的残差特征自适应框架（RFA），通过冻结骨干网络、语义头和OOD评分器，仅利用零初始化特征残差与去偏离群值暴露策略，在不损害语义分割且几乎不增加参数的前提下高效改进激光雷达分布外检测。 |
| [^48] | [MIRA: Multimodal Interleaved Reasoning with Adaptive Visual Tokens](https://arxiv.org/abs/2612.15131) | MIRA提出了一种新颖的多模态推理框架，通过从视觉基础模型蒸馏的连续视觉潜空间令牌来增强文本词汇表，使生成序列能够在文本与视觉令牌之间自适应交错，从而突破视觉-语言模型在细粒度视觉感知任务上的性能瓶颈。 |
| [^49] | [AGX Cave: A Physics-Based Learning Framework for Autonomous Heavy Machinery and Mobile Robots](https://arxiv.org/abs/2612.15111) | AGX Cave 是一个基于物理的机器人学习框架，它将可复用的物理仿真模型与场景、任务和学习工作流分离，支持重型机械和移动机器人在涉及可变形地形等复杂物理环境中的强化学习与模仿学习。 |
| [^50] | [Learning Potential-Only Hamiltonian Neural Networks from Position-Only Data](https://arxiv.org/abs/2612.15103) | 提出仅势能哈密顿神经网络（P-HNNs），只需位置轨迹数据，通过三次样条拟合恢复加速度，并将质量作为固定参数、仅用神经网络学习势能，从而突破传统哈密顿神经网络需要动量输入的限制。 |
| [^51] | [A Structure-Aware Gradient Conflict Mitigation Framework for Parameter Sharing in Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.15094) | 该论文提出了AL-GCM-MARL框架，通过自适应层定位与张量级冲突解决来利用梯度冲突的结构模式，从而缓解多智能体强化学习中参数共享引发的优化干扰问题。 |
| [^52] | [The Bonn EEG dataset was never designed for epilepsy diagnosis](https://arxiv.org/abs/2612.15061) | 波恩EEG数据集并非为癫痫诊断而设计，在其上达到近乎完美准确率的AI模型无法泛化到独立临床队列中新患者的常规头皮脑电图，表明该数据集上的准确率不能预测真实诊断性能。 |
| [^53] | [When Do Activation Lookups Accelerate Verifiable Inference?](https://arxiv.org/abs/2612.15055) | 该论文通过将投影重缩放与查表地址生成融合、并将精确激活查表与有限样本文档级风险校准配对，从理论和实验上完整刻画了激活查表在可验证Transformer推理中何时能真正加速（如GELU查表最高达1.85倍热加速），何时会因地址认证、回退重试和张量填充等开销而得不偿失。 |
| [^54] | [Pot of Gold: Efficient and Performant Evolutionary Policy Mixtures for Deep Reinforcement Learning](https://arxiv.org/abs/2612.15047) | PoG是一种多策略深度强化学习算法，通过进化元控制器选择策略及基于收益二阶标准差的奖励重缩放方法，在Atari-200M上取得11.7的IQM分数，超越MEME和Dreamer-v3，且仅需单GPU训练11小时并开源代码。 |
| [^55] | [Heterogeneous Dose-Response Surface Estimation via Blockwise Decomposition under Limited Overlap](https://arxiv.org/abs/2612.15032) | 本文提出基于低维处理子集的分块投影因果曲面方法，实现对全局异质剂量-反应曲面的精确分解，从而克服有限重叠下高维曲面估计困难与部分区域不可识别的问题。 |
| [^56] | [Aligning Denoising Generative Models with Reinforcement Learning for Structure-based Drug Design](https://arxiv.org/abs/2612.15018) | 提出RL4SBDD-M强化学习框架，通过奖励条件化策略、迭代自蒸馏和混合引导采样策略，在基于结构的药物设计中同时优化结合亲和力与可合成性，取得58.1%的最先进成功率。 |
| [^57] | [Multi-LoRA Training: Synchronization Is All Devices Don't Need](https://arxiv.org/abs/2612.15016) | MintZero利用LoRA训练中主干冻结、适配器独立的特点，构建了完全消除跨GPU集合通信与同步的异步多LoRA训练系统，让任意空闲GPU可执行任意就绪会话的微批次，并由主机CPU异步完成优化器更新。 |
| [^58] | [Unsupervised Tissue Segmentation of Histopathological Whole Slide Images](https://arxiv.org/abs/2612.14987) | 该论文提出了一种无需人工标注的无监督组织分割框架，通过融合主成分分析与局部香农熵，有效解决了低对比度组织（如脂肪组织）分割困难的问题，并能跨组织类型和染色方法良好泛化。 |
| [^59] | [TreeSweeper: Expected Permutation Feature Importance for Decision Tree Ensembles](https://arxiv.org/abs/2612.14985) | 提出TreeSweeper算法，通过对决策树集成进行从左到右的扫描，高效精确地计算期望置换特征重要性（EPFI），避免了传统随机置换方法需重复多次计算再取平均的做法。 |
| [^60] | [Evolution of Residual Populations in nGPT](https://arxiv.org/abs/2612.14983) | 本文提出将nGPT中每个token的残差表示从单一状态扩展为超球面上的状态种群，并借用进化策略的视角将前向传播视为残差种群的逐代演化过程，在高达7B参数的混合MoE模型中进行了研究。 |
| [^61] | [CoPE: Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning](https://arxiv.org/abs/2612.14972) | CoPE将后训练剪枝建模为一系列相互依赖的稀疏投影，通过校正后的投影目标与曲率矩阵，在同一条稀疏重构目标中同时校正层间传播误差和注意力投影间的耦合误差，从而提升剪枝后大语言模型的性能。 |
| [^62] | [Mid-Layer Speech Alignment: From 2.4-Second Closed-Form Ridge to Local Full-Duplex Tool-Using Voice Agents](https://arxiv.org/abs/2612.14970) | 该论文发现将语音特征注入冻结LLM的中层（第3-8层）而非输入嵌入层，仅用零梯度岭回归（2.4秒）或约2美元的蒸馏即可大幅提升语音理解能力，从而低成本构建本地全双工工具调用语音智能体。 |
| [^63] | [Nested Learning as a Clocked Neural ODE: Convergence and Sparse Updates](https://arxiv.org/abs/2612.14959) | 本文证明嵌套学习在有限时域上一致收敛于一个增广神经常微分方程，将误差分解为离散化、累积时间失配与更新噪声，并提出逆概率时钟化去偏方法，同时给出稀疏状态下随机时钟的极小极大下界 Ω(T/√J)，且该下界可由伯努利门控达到。 |
| [^64] | [Sparrow: Resource-Efficient On-Device Learning from Limited Outcome Information](https://arxiv.org/abs/2612.14958) | Sparrow是一种资源感知的算法-系统协同设计框架，通过应用定义的类别分布与局部敏感性映射，仅从有限结果信息中实现高效的设备端学习，在与强化学习基线性能相近的情况下将适应状态内存需求降低78.6倍。 |
| [^65] | [Steering by Osmosis: Implicit LLM Behavior Steering through Context](https://arxiv.org/abs/2612.14954) | 该论文提出通过沿特质人格向量方向精心挑选通用数据中的上下文示例来隐式引导LLM行为，仅需5-10个语义上看似无关的示例即可显著改变模型行为特质，且不会被检测为引导指令。 |
| [^66] | [From Diagnosis to Repair: An Empirical Study of Weight-Space Programming](https://arxiv.org/abs/2612.14947) | 本研究首次实证评估了大语言模型在不使用梯度训练的情况下直接操作神经网络权重参数来诊断并修复模型缺陷的能力，发现LLM即使无法明确识别缺陷根因也能构建有效修复策略，其中GPT-6 Astra在全部参数可编辑时对类别不平衡分类器取得最大性能提升。 |
| [^67] | [From Local Scores to Local Laws: Limits and Guarantees of Temporal Locality in Video Diffusion](https://arxiv.org/abs/2612.14941) | 该论文通过构造精确的高斯反例并建立有限传播误差界，揭示了视频扩散中时间局部得分并不必然保证正确的局部输出规律，并阐明了时间局部性方法在何种条件下可提供可证明的保证 |
| [^68] | [Lock the Start, Soften the Rest: Split-Position Knowledge Distillation for Input-Free Continual Learning](https://arxiv.org/abs/2612.14931) | 提出分割位置知识蒸馏（SPKD），通过单侧锁定保护教师模型有效的首 token 概率并对其余位置进行软化蒸馏，在仅存储任务提示与紧凑输出原型（约 1.73 KiB）的严格无输入持续学习协议下，有效缓解任务累积带来的准确率下降。 |
| [^69] | [OpenFrogNano: Training 4B Coding Agents via Loop RL](https://arxiv.org/abs/2612.14924) | OpenFrogNano 仅通过三轮纯强化学习（无需监督微调或教师蒸馏）便将 4B 模型训练成开源编程智能体，在 SWE-bench Verified 上达到 61.33%，较初始检查点大幅提升 20.60 个百分点。 |
| [^70] | [BeamMamba: Multi-Scale State Space Modeling for Efficient Wi-Fi Beamforming Feedback Classification](https://arxiv.org/abs/2612.14895) | 提出了BeamMamba——一种多尺度状态空间模型，通过联合时频编码器与处理互补分辨率的选择性状态空间分支，以紧凑的参数规模实现高效的Wi-Fi波束成形反馈活动分类。 |
| [^71] | [PRESAGE: Predictive RErouting for Safe Action GEneration](https://arxiv.org/abs/2612.14886) | PRESAGE是一个免训练的、与生成器和机器人本体均无关的安全层，通过单一控制屏障函数规范，在动作生成和执行两个阶段对冻结的生成式策略施加软引导与模型预测控制滤波，使机器人的整个机械臂及携带物体（而不仅是末端执行器）能够预测性重路由绕开未见或移动的障碍物而非简单制动。 |
| [^72] | [Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading](https://arxiv.org/abs/2612.14885) | Ferry提出了一种无损的MoE卸载系统，通过前瞻缓存和窗口感知预取等组件协调专家在CPU与GPU之间的移动，从而最小化批处理MoE推理中暴露的传输时间。 |
| [^73] | [Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model](https://arxiv.org/abs/2612.14880) | Alfa 1 是首个以西班牙语为主要语言、从零开始训练的、参数量低于十亿且具备现代架构与 Instruct 变体的西英双语通用语言模型，其全部设计决策与训练流程均有详细文档记录。 |
| [^74] | [VFA: Variance-Feedback Accelerator](https://arxiv.org/abs/2612.14865) | 本文提出方差反馈加速器（VFA），一种即插即用的轻量级加速方法，利用网络各层权重方差的时间演化作为反馈信号来自适应调整学习率，可与SGD、Adam等现有优化器结合，在不替换优化算法的前提下加速训练并保持甚至提升预测性能。 |
| [^75] | [Multi-Reference Steering of Frozen Image Generators via Learned Feedback and Spatial Composition](https://arxiv.org/abs/2612.14843) | 该论文提出利用冻结流匹配生成器在有/无每张参考照片时的预测差异来引导生成过程，通过学习反馈机制与无需训练的空间组合方法，显著提升多参考图像生成中对所有目标物体的完整还原率。 |
| [^76] | [Adaptive Hyper-parameter Transfer for Adaptive Step Sizes](https://arxiv.org/abs/2612.14838) | 本文将超参数迁移的目标从单一恒定学习率拓展到整个自适应步长序列，并通过研究单调与非单调线搜索的行为，揭示了不存在任何固定迁移参数（包括零样本迁移常用的值1）能够跨网络规模重新对齐步长的动态变化。 |
| [^77] | [Model Averaging for Density-Convoluted Support Vector Machines](https://arxiv.org/abs/2612.14809) | 该论文提出了密度卷积支持向量机的模型平均框架（DCSVMMA），通过 l1 惩罚解路径筛选协变量构建嵌套的稀疏候选模型序列，并基于密度卷积合页损失的交叉验证准则选择数据驱动权重来组合模型，从而降低模型选择不确定性、提升预测性能。 |
| [^78] | [Trust-Region Guided Selective Representation Transfer for Prompt-Based Continual Learning](https://arxiv.org/abs/2612.14792) | 提出TRUST框架，通过从提示诱导的表征偏移中估计任务可迁移性并构建逐层置信域，以可迁移性感知的选择性表征迁移取代启发式提示重用，从而在基于提示的持续学习中促进正向迁移、避免负向迁移。 |
| [^79] | [Posterior concentration for Poisson BCART models](https://arxiv.org/abs/2612.14787) | 本文研究泊松BCART模型，证明了经验L1半度量可用于构造合适的检验函数，并建立了固定设计与随机设计两种设定下后验集中性的充分条件。 |
| [^80] | [Expert-Inversion Priors: Where Frozen Flow-Matching Policies Should Begin](https://arxiv.org/abs/2612.14764) | 提出专家反演先验（EIP），通过从专家反演的起始点学习以观测为条件的先验分布来引导流匹配策略的起始点采样，在融入专家信息的同时保留分布式动作生成，并在12个仿真任务上显著提升平均成功率。 |
| [^81] | [Data-Driven Diagnosis Model Learning through Discretization and Dependency Extraction](https://arxiv.org/abs/2612.14756) | 提出DeepAutoDiag集成方法，通过序列离散化、异常检测与组件依赖提取，从时间序列数据中自动学习诊断模型，以面向拓扑的序列状态表示和直接学到的依赖关系取代专家手工构建与启发式映射。 |
| [^82] | [Bridging Representation and Optimization in Physics-Informed Neural Networks via Spectrum-Aware Feasible Manifold Learning](https://arxiv.org/abs/2612.14753) | 本文提出了一种即插即用的谱感知可行流形学习（SFML）框架，通过解决表示与优化之间的失配问题，显著提升了物理信息神经网络在求解具有多尺度振荡结构的偏微分方程时的性能。 |
| [^83] | [Topology-Aware Hidden-Branch Beliefs and Counterfactual Active Perception for Risk-Constrained UAV Navigation in Dense Forests](https://arxiv.org/abs/2612.14752) | THICKET提出一个信念空间框架，通过拓扑感知的隐藏枝条信念、反事实主动感知、树干锚定定位与机会约束神经模型预测控制相结合，使无人机能够在GNSS不可靠的密林冠层下实现风险约束的安全自主导航，并给出了轨迹接受中蒙特卡洛误差的有限样本理论界。 |
| [^84] | [Governing AI Agent Swarms via Cost-Aware Multi-Task Peer Prediction](https://arxiv.org/abs/2612.14735) | 本论文首次实证研究了基于多任务同行预测的支付机制在治理AI智能体集群中的效果，发现其相比简单的原始一致性或固定支付并无明显准确性优势，且大额奖励会导致智能体系统性地合并不同答案。 |
| [^85] | [Finite-Sample Limits of Clone-Invariant Game-Theoretic AI Evaluation](https://arxiv.org/abs/2612.14727) | 该论文证明博弈论AI评估方法（如偏差评分）在完全信息下的精确克隆不变性并不能保证有限样本噪声下的统计鲁棒性，并通过理论下界与Chatbot Arena真实数据的实验揭示了其可被别名划分操纵的脆弱性。 |
| [^86] | [Message Passing GNN for Graph Based Wireless Communication Models](https://arxiv.org/abs/2612.14726) | 本文提出了一种基于消息传递的图神经网络框架，利用统一的图表示实现跨不同无线通信场景的通用符号估计，并对比了直接基于信道矩阵邻接结构的FGNN与定义在变换图上的GNN的性能差异。 |
| [^87] | [Graph Neural Networks versus Gated Recurrent Units Only for approximate bayesian MU-MIMO detectors](https://arxiv.org/abs/2612.14718) | 该论文对比研究了图神经网络（GNN）与门控循环单元（GRU）在构建近似贝叶斯MU-MIMO检测器中的应用，旨在以较低的计算复杂度实现高性能的信号检测。 |
| [^88] | [Topology-Aware Skein Transformers for Branching Connectivity Inference and Occluded Tree Reconstruction from 3D Point Clouds](https://arxiv.org/abs/2612.14716) | 本文提出SKTOPOFORMER——一种拓扑感知的绞纱Transformer，通过将竞争性局部分支配置组合为全局可行的有根树形结构，实现了从不完整三维点云中推断分支连通性并重建被遮挡的树木结构，在多项遮挡与跨生态系统基准上取得优异表现。 |
| [^89] | [Unleashing SNNs for Object Detection with Time-Modulated Neuron and Dual-Stream Spiking Attention](https://arxiv.org/abs/2612.14713) | 提出了全脉冲目标检测器SpikeDet，通过时间调制的TM-LIF神经元增强表征精度，并采用双流脉冲注意力机制以线性复杂度实现高效空间语义建模，使SNN在目标检测任务上达到最先进性能。 |
| [^90] | [Olympus: A Modular Framework for Training Deployment-Ready Reinforcement Learning-Based Congestion Control](https://arxiv.org/abs/2612.14711) | Olympus 是一个模块化框架，它将环境、状态表示、动作空间、奖励函数和学习器解耦为可互换组件，支持单/多智能体训练、模拟与真实传输栈以及策略与应用的解耦，从而让基于强化学习的拥塞控制算法更易于扩展、复现、比较并直接部署。 |
| [^91] | [FARRMAC: Fast Approximate Runtime Robustness Metric with Adversarial Calibration](https://arxiv.org/abs/2612.14699) | FARRMAC是一种运行时监控器，通过将logit间隔除以局部梯度范数来一阶估计当前输入到最近决策边界的L2距离，并利用分割共形预测结合离线对抗攻击进行校准，克服了传统置信度分数无法量化输入空间中类别边界距离的缺陷。 |
| [^92] | [Zero-shot spectral unmixing of mixtures with unknown constituents by a hypernetwork autoencoder](https://arxiv.org/abs/2612.14698) | 该论文提出摊销式光谱解混方法，通过交叉注意力超网络在推理时动态生成解码器权重，实现了对成分未知混合物的零样本光谱解混，并在训练中从未见过的吸收体上达到100%端元匹配率。 |
| [^93] | [Performance Analysis and Optimization for a Multi-tasking Federated Learning Framework](https://arxiv.org/abs/2612.14697) | 本文提出了可同时训练多个模型的联邦学习框架FedSAP，通过预热轮次、伪梯度、类别加权和双余弦衰减自适应学习率等优化手段，在多种边缘设备、7种优化器和3个数据集上进行了性能分析与优化，显著提升了联邦学习的泛化能力和收敛效果。 |
| [^94] | [Attention and Saliency in AI Weather Forecasts for Multi-Regional Energy System Modeling](https://arxiv.org/abs/2612.14689) | 该论文将预训练天气模型的注意力回溯用于谱聚类区域划分，并结合决策导向显著性分析解释各区域备用容量决策，在美国冬季高压压力日上相比州和人口普查分区将决策后悔度降低8%至9%。 |
| [^95] | [Replacing QKV with a Comparison Operator](https://arxiv.org/abs/2612.14672) | 该论文提出用一个共享网络评估的单个反对称比较算子完全取代QKV注意力机制，无需依赖训练即可实现精确守恒与平移不变性，守恒残差比注意力基线小500万倍。 |
| [^96] | [Secretary with Predictions: Optimal Robustness under Perfect Consistency](https://arxiv.org/abs/2612.14669) | 本文确定了带预测的秘书问题在完美一致性约束下的最优鲁棒性，并证明仅利用两个最大预测值及候选人身份即可达到约0.306的最优鲁棒性，与拥有全部预测时相同。 |
| [^97] | [Enhancing Multimodal Emotion Recognition with Swin Transformers and Dynamic Weighted Gating for Federated Learning on Edge Devices](https://arxiv.org/abs/2612.14667) | 本文提出SWIN-DWG多模态情感识别流水线，通过交替交叉注意力与自注意力机制在EAV数据集上达到79.24%的准确率，并提出non-IID多模态数据划分标准和FedSAP联邦学习框架，在NVIDIA边缘设备上实现了有效部署。 |
| [^98] | [SeeChem: A Diagnostic Benchmark for 3D Chemical Reasoning in Vision-Language Models](https://arxiv.org/abs/2612.14655) | 该论文提出了SeeChem诊断基准，通过共享分子实例的三阶段评估框架（空间关系识别、化学规则应用、综合化学推理），系统性检验视觉语言模型在三维分子空间推理方面的能力短板。 |
| [^99] | [CrowdSPH: A Learnable Weakly Compressible SPH Model for Dense Crowd Simulation](https://arxiv.org/abs/2612.14653) | CrowdSPH是首个面向密集人群仿真的可学习弱可压缩SPH模型，它在保留弱可压缩SPH力结构的同时，从真实个体轨迹中学习密度估计与状态方程，从而在高密度疏散场景下实现更稳定、更真实的人群运动仿真。 |
| [^100] | [Measured Intervention Value Depends on the Evaluation Setting: Attribution in Discriminative VLM Hallucination Benchmarks](https://arxiv.org/abs/2612.14640) | 论文提出残差干预价值（RIV）指标来衡量推理时干预是否真正为VLM幻觉判别添加了样本特定信息，发现测得的干预价值依赖于评估设置（基线保留信息、源图像分组、预测器族）的选择，且压缩基线会制造表观价值。 |
| [^101] | [SAFE: A Shared-Anchored Framework with Reliable Residual Correction for Incomplete Multimodal Learning](https://arxiv.org/abs/2612.14638) | SAFE提出将模态解耦为共享表示（聚合为稳定预测锚点）与特定表示（作为互补残差校正），在模态缺失时仅估计可迁移的共享表示并选择性引入残差校正，从而在不完整多模态学习中实现稳健预测。 |
| [^102] | [Conditioning on Control: A Latent World Model for Cross-Plant Anomaly Detection](https://arxiv.org/abs/2612.14630) | 该论文提出一种以记录的执行器动作为条件的潜在世界模型，通过识别与匹配跨工厂的运行状态、并将源工厂动力学作为先验迁移到目标工厂，实现了跨工业工厂的异常检测，并从理论上分析了迁移先验何时有效、何时产生负迁移。 |
| [^103] | [DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning](https://arxiv.org/abs/2612.14618) | 提出DNOF模型，通过为每棵树配备独立的特征门控网络生成依赖输入的多样化特征子空间，并结合共享参数的统一斜决策网络构建斜树集成，有效解决了高维小样本表格学习中学习不稳定与泛化差的问题。 |
| [^104] | [SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation](https://arxiv.org/abs/2612.14607) | 提出独立纯CUDA渲染引擎SpatialRT，将物理仿真与视觉渲染完全解耦，实现照片级真实感具身仿真超过200倍的加速，并配套发布连通街道、空域与室内空间的城市规模交互式世界SpatialWorld。 |
| [^105] | [Geometric Signatures of Compounding Error in Sequential Recommendation](https://arxiv.org/abs/2612.14596) | 该论文首次从隐藏状态几何的角度刻画了序列推荐中预测反馈导致的误差累积现象，发现自回归生成的隐藏状态轨迹更直、偏离干净参考状态，并会穿越模型的自然激活流形，进而扩展 Ollivier-Ricci 曲率来度量误差传播。 |
| [^106] | [Applying Reinforcement Learning to Fast Matrix Multiplication via Flip Graphs](https://arxiv.org/abs/2612.14593) | 本文提出一种基于决策Transformer的强化学习方法，通过在翻转图上学习有效的随机游走路径，成功地将矩阵乘法秩缩减方法推广到更多小型矩阵乘法格式。 |
| [^107] | [Rapid hierarchical Bayesian estimates of high-Arctic methane hotspots by inverting sparse drone-based atmospheric measurements](https://arxiv.org/abs/2612.14578) | 本文提出结合广义期望最大化（GEM）与无迹卡尔曼反演（UKI）的分层贝叶斯工作流，通过反演稀疏的无人机大气观测数据，快速稳健地估计北极冰丘甲烷热点的地表甲烷通量并量化其不确定性。 |
| [^108] | [High-Probability Global Convergence of Stochastic PPO-Clip with Regularized Policy Objectives](https://arxiv.org/abs/2612.14570) | 本文通过刻画前向KL正则化目标在内部区域内的局部光滑性与PL不等式性质，并细致处理采样误差与数据复用问题，首次证明了随机PPO-Clip在折扣有限MDP中的高概率全局收敛性。 |
| [^109] | [Dynamic Discriminative Residual Experts for Continual Adversarial Defense](https://arxiv.org/abs/2612.14569) | 提出动态判别残差专家（DDRE）框架，通过基础专家捕获稳定的干净表示并增量创建残差专家来建模对抗域，实现参数高效的持续对抗防御。 |
| [^110] | [LoST: Localized Sparse Fine-Tuning for Large-Scale Pre-Trained Models](https://arxiv.org/abs/2612.14563) | 提出了局部化稀疏微调框架LoST，通过层内的正则化稀疏模式（RSP）保证每个输入子向量对全部输出维度的信息完整传播，并结合层间的模式滑动机制（PSM）在深度方向上变化稀疏模式，从而克服低秩与稀疏PEFT方法的结构局限，提升大规模预训练模型微调的表达能力与稳定性。 |
| [^111] | [Probabilistic Time-aligned Tensor Decomposition for Spike Count Data](https://arxiv.org/abs/2612.14558) | 该论文提出了一种基于概率模型的时间对齐张量分解方法（TTED），能够高效处理存在时间扭曲（如偏移、拉伸、压缩）的多试次神经尖峰计数数据，且无需手动选择变形函数，适用性更广。 |
| [^112] | [h2-tsne: Linear-Time t-SNE via H$^2$ Matrix-Vector Multiplication](https://arxiv.org/abs/2612.14547) | 提出h2-tsne方法，通过H²矩阵-向量乘法在单一误差容限下以线性时间O(N)计算t-SNE中的排斥力，并可通过重用排斥力进一步降低计算成本而不牺牲嵌入质量。 |
| [^113] | [The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks](https://arxiv.org/abs/2612.14542) | 该论文提出了一个精度自适应编译器和符号验证方法，可将sigmoid等非线性激活编译为容错量子电路，相比查找表方法减少4.5-14倍的Toffoli门成本和约880倍的量子比特开销，同时保持与浮点计算几乎等效的精度。 |
| [^114] | [LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation](https://arxiv.org/abs/2612.14519) | LoopChem提出了一种参数高效的循环Transformer，通过连续步位置注入、层归一化再居中和CKA辅助训练目标，解决了分子SMILES生成中深层循环导致的表示对齐漂移与推导状态衰减问题。 |
| [^115] | [CIDER: Progressive Cell-Conditioning for Drug Synergy Prediction](https://arxiv.org/abs/2612.14516) | CIDER提出将目标细胞作为贯穿微观分子视图与宏观知识图谱关系视图的持久条件变量，通过视图内与跨视图的渐进式细胞条件化机制，解决独立编码的分子特征与关系证据交互时细胞上下文难以保持的问题，从而改进药物协同预测。 |
| [^116] | [Fine-Tuning a Pretrained Actigraphy Transformer for Interpretable Mild Cognitive Impairment Classification](https://arxiv.org/abs/2612.14511) | 通过微调在29,307名NHANES参与者上预训练的体动记录仪Transformer（PAT），无需手工特征工程即可利用六天腕部体动数据实现轻度认知障碍的可解释分类，并可将模型学到的表示与MCI相关的昼夜节律模式联系起来。 |
| [^117] | [GazeMem: Gaze-Guided Object Memory for Long Egocentric Video Question Answering](https://arxiv.org/abs/2612.14510) | 提出GazeMem，一种利用佩戴者视线来选择需要详细记录的物体，并在注视时刻前后跟踪收集互补视角以构建可检索物体记忆的方法，从而增强长时自我中心视频问答系统的能力。 |
| [^118] | [When Does Hindsight Supervision Help Commodity Futures Forecasting? Evidence from Matched Neural Controls, Latent Factor Audits, and Signal-to-Noise Transitions](https://arxiv.org/abs/2612.14486) | 该研究通过匹配神经对照实验发现，基于事后教师的特权信息学习虽能大幅降低期货市场潜在编码的重构误差，但在实际部署的商品期货预测中并不优于直接监督和持久性基线，甚至其学习到的潜在信号可能是噪声，且基准选择会完全逆转模型排名结论。 |
| [^119] | [A Complete Characterization of Risk Functionals for Conformal Risk Control](https://arxiv.org/abs/2612.14483) | 本文给出了共形风险控制（CRC）有效的风险泛函的完全刻画——当且仅当风险泛函在损失分布混合下具有拟凸性时CRC才有效，该判据可在收集数据前检验，并统一了均值、分位数、熵风险测度和期望分位数等风险泛函的有效性保证。 |
| [^120] | [Label-Free Consistency Correction for Weak-to-Strong Generalization](https://arxiv.org/abs/2612.14482) | 该论文提出一种无标签的一致性校正机制，利用独立于弱模型的语义约束检测弱教师预测的不一致性，并通过马尔可夫与拉普拉斯算子形式化及极小极大校正求解，为弱到强泛化中弱标签校正所带来的风险降低提供了可计算的下界。 |
| [^121] | [Text-to-Image Diffusion Distillation with Conditional Attraction and Marginal Repulsion](https://arxiv.org/abs/2612.14481) | 提出了条件吸引与边缘排斥（CAMR）框架，通过将教师衍生场与基于共享队列近似的边缘排斥场相结合，无需训练辅助扩散模型或为每个条件收集大量生成样本，即可实现高效的少步文本到图像扩散蒸馏。 |
| [^122] | [Find the Structure, Solve the PDE: Autonomous Reasoning in High Dimensions](https://arxiv.org/abs/2612.14471) | 本文提出一种自主推理机制及AI系统，仅凭问题陈述即可自动发现高维偏微分方程的可解表示结构，在最多100维的34个问题中几乎全部成功恢复精确公式或化归为一维积分。 |
| [^123] | [An Accelerated and Parallelized Algorithm for Generalized Piecewise-Constant Additive Models](https://arxiv.org/abs/2612.14468) | 本文提出了一种基于APPROX框架、利用Nesterov加速的并行算法来训练广义分段常数可加模型，将收敛迭代次数界限从O(1/ε)改进至O(1/√ε)，并支持多分量并行更新。 |
| [^124] | [Training on sampled conformations brings learned Poisson-Boltzmann solvation to molecular dynamics](https://arxiv.org/abs/2612.14467) | DynaPB通过在GB采样构象的PB解上训练学习型校正模型，首次使学习型溶剂化模型在构象能量差和力上都优于全部GB变体，同时实现比精确PB求解快数百倍的分子动力学模拟。 |
| [^125] | [Network Autoregression with Dynamic Connection Probabilities](https://arxiv.org/abs/2612.14466) | 该论文提出了一种动态网络自回归模型，利用归一化的条件连接概率构建网络响应项，通过潜空间模型刻画边的形成与消失，并采用条件似然加代入最小二乘的两步法进行参数估计，克服了传统模型对邻居等权处理且忽略连接随机波动的缺陷。 |
| [^126] | [REFILL: Post-Answer Cache Completion with Pixel Pre-Pruning for Efficient Multi-Turn Vision-Language Models](https://arxiv.org/abs/2612.14464) | REFILL 是一种无需训练的方法，通过视觉编码前的像素预剪枝和首次回答后的缓存补全，解决了多轮视觉-语言对话中 KV 缓存复用与信息灵活访问之间的矛盾，使后续问题能够基于同一图像选择不同的视觉 token 子集。 |
| [^127] | [Robust Monitoring of Changes in Sequential Bayesian Experimental Design with E-Values](https://arxiv.org/abs/2612.14449) | 提出了一种基于e值的假设检验方法，即使在模型误设和实验序列无界的情形下，也能稳健地检测序贯贝叶斯实验设计中数据生成过程的变化并保证第一类错误控制。 |
| [^128] | [Linear Regret for Oja's Algorithm under Oblivious Rank-One Rewards](https://arxiv.org/abs/2612.14446) | 该论文证明了 Garber 的猜想，即在奖励于初始化前就已固定的遗忘型设定下，Oja 在线主成分分析算法也会产生线性遗憾，并通过二维空间中的确定性奖励构造给出了严格的概率与期望意义下的下界。 |
| [^129] | [Decoupling Preconditioning from Prioritization: Covariance-Aligned Flow Matching for Representation Autoencoders](https://arxiv.org/abs/2612.14441) | 该论文揭示线性变换对表征自编码器潜在空间的作用可解耦为“坐标预条件化”与“误差度量优先级”两个独立因素，并提出协方差对齐的流匹配方法，仅恢复ZCA坐标内的度量即可挽回93%的白化FID性能差距。 |
| [^130] | [Symmetry structure and geometry-agnostic supervised reconstruction of straw-tracker hit positions](https://arxiv.org/abs/2612.14440) | 本文用群论刻画了稻草管径迹探测器读出中的两种对称性，证明无起始时间的时间特征对是事件起始时间平移的最大不变量，而左右漂移反射造成的模糊性在输入或目标的任何重参数化下均无法消除，从而为几何无关的监督式击中位置重建奠定了理论基础。 |
| [^131] | [Recognizing Male Chimpanzees from Wild Pant-hoot Calls using Artificial Intelligence](https://arxiv.org/abs/2612.14438) | 该研究利用预训练深度学习模型Perch 2.0提取特征并结合支持向量机，实现了从野生黑猩猩的喘息呼叫声中较为可靠地识别雄性个体（宏F1达61.7%），显著优于传统声学特征方法，展示了AI在野生灵长类声纹个体识别中的应用潜力。 |
| [^132] | [Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated](https://arxiv.org/abs/2612.14433) | 该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。 |
| [^133] | [HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV](https://arxiv.org/abs/2612.14420) | HiDraft提出了一种无需训练、无损的长上下文投机解码方法，通过目标模型注意力选择远处上下文页面并配合层级式草稿KV缓存（未选中页面存于主机DRAM），让滑动窗口草稿模型在保持原有内存和时间开销的同时获取远处上下文，解码速度最高提升2.6倍。 |
| [^134] | [Explicit criteria for non-expressivity in invariant-based polyconvex hyperelasticity](https://arxiv.org/abs/2612.14419) | 本文通过利用保序性与凸性导出Jensen型不等式，提出了显式的有限维判据，用以判定基于不变量的多凸超弹性构造在何种情况下无法表达（逼近）目标类中的所有能量，从而揭示该架构表达能力的局限。 |
| [^135] | [Transformal: Towards Semantically Faithful Formal Repository Translation in the Wild](https://arxiv.org/abs/2612.14408) | 该论文提出了无需参考答案的基于反例的忠实性度量方法（CEF），并构建了由四阶段程序分析工具支持的 LLM 智能体 Transformal，用于检验形式化仓库在不同证明系统之间翻译的语义忠实性。 |
| [^136] | [Near-Balanced Signed Graph Learning & Filtering for Depression Score Prediction](https://arxiv.org/abs/2612.14406) | 该论文提出了一种广义期望最大化（GEM）框架，通过交替处理平衡与受挫图分量，联合学习近平衡符号图并实现信号滤波，从而提升抑郁评分预测的效果。 |
| [^137] | [Safety Gates for Vision Language Agents That Act on Screenshots](https://arxiv.org/abs/2612.14401) | 该论文提出一种两阶段视觉安全门控，利用快速图像-文本编码器处理明确情况、仅将模糊点击交由视觉验证器，并通过“学习后测试”校准路由阈值，确保视觉语言智能体实际执行的意外点击以高概率低于设定的风险限制。 |
| [^138] | [The Implicit Bias of Normalized Momentum Mirror Descent for Separable Linear Classification](https://arxiv.org/abs/2612.14387) | 本文刻画了归一化动量镜像流与镜像下降在可分线性分类中的隐式偏差，证明二者方向收敛到镜像几何诱导的最大间隔分类器，并揭示了几何决定所选解、动量仅影响优化动态而不改变隐式偏差的分工。 |
| [^139] | [Forecast-Guided Interaction Forces for Crowd Simulation](https://arxiv.org/abs/2612.14383) | 该论文提出ForCrowd人群模拟框架，将行人轨迹预测作为内部交互信号来引导交互力的计算，使模拟中的个体能够基于对邻居未来运动的预期进行前瞻性决策，克服了以往方法中预期行为隐式建模的局限。 |
| [^140] | [CARTA: Coordinating Session Admission, Context Compaction, and Cache Eviction for Memory-Constrained LLM Agent Serving](https://arxiv.org/abs/2612.14381) | CARTA通过提前预估上下文压缩带来的内存缩减，协同调度LLM智能体服务中的会话准入、上下文压缩与KV缓存驱逐三项决策，从而在有限GPU内存下避免反复重计算、大幅提升并发吞吐量。 |
| [^141] | [Dataset as Policy: Generalizing Dexterity through Agentic Composition](https://arxiv.org/abs/2612.14378) | 提出DaP框架，将300小时人类遥操作演示切分为接触片段并构建图结构，由基于大语言模型的编程智能体在图上规划路径并改编、组合这些接触运动，从而无需重新采集演示或训练即可将灵巧操作泛化到新任务。 |
| [^142] | [Bridging the Gap between Theory of Mind and Action in LLMs](https://arxiv.org/abs/2612.14374) | 论文提出ToMA基准以揭示大语言模型中心理理论推断与行动选择之间的“知行差距”，并证明在行动选择中显式引入ToM信息的引导策略能有效缓解这一差距。 |
| [^143] | [Adaptive Sensing for Cooperative Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.14359) | 提出了SCOPE协作多智能体主动感知框架，让每个智能体同时选择任务动作与感知动作，以解决多智能体强化学习中因感知仅通过未来观测间接影响任务表现而带来的信用分配难题。 |
| [^144] | [Koopman Flow Maps: Mode Structure for Flow Map Matching](https://arxiv.org/abs/2612.14356) | 本文提出基于Koopman模态分解的结构化参数化方法——Koopman流映射（KFM），将流映射匹配的各类标准损失函数统一到同一自洽性度量下，并在图像生成任务上以相同训练预算优于非结构化方法。 |
| [^145] | [Bind-and-Reconstruct Post-Training for VLA In-Context Learning](https://arxiv.org/abs/2612.14355) | 提出BRIDGE后训练方法，通过将动作令牌与观测、指令令牌绑定以及重构演示动作，增强VLA策略对上下文演示中多模态信息的利用，实现无需微调的高效任务适配。 |
| [^146] | [Network Composition of Local Neural Operators for Predicting Power System Dynamics Across Topologies](https://arxiv.org/abs/2612.14347) | 该论文提出一种基于牛顿迭代的神经算子网络组合框架，通过因果感知DeepONet学习不依赖拓扑的构网型IBR与数据中心负荷动态响应，实现了对未见拓扑下电力系统动态的高精度预测与优越泛化能力。 |
| [^147] | [FreshDebt: Freshness-Aware Scheduling for Shared Feature Pipelines](https://arxiv.org/abs/2612.14343) | FreshDebt 提出了一种面向共享特征流水线的新鲜度感知调度算法，通过将任务可消除的折扣后过期时长收益除以预估任务成本来排序任务，在德州房价数据回放中相比最短作业优先（SJF）将综合新鲜度债务降低 54.6%，同时预测误差几乎不变。 |
| [^148] | [Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects](https://arxiv.org/abs/2612.14333) | 该研究发现大语言模型中的情感激活引导可以跨语言迁移——语言间共享的情感几何结构使得非母语（如英语）的情感向量在孟加拉语、印地语、斯瓦希里语等低资源语言上也能达到甚至超过母语向量的引导效果，且不改变输出语言。 |
| [^149] | [Towards Autonomous Scientific Intelligence](https://arxiv.org/abs/2612.14331) | 该论文提出“自主科学智能”（ASI）这一新研究范式，从能力、通用性和自主性三个维度刻画科学智能并提出自主性等级框架，旨在推动AI实现开放式、自主的科学发现。 |
| [^150] | [Back to Structure: Refining Object State Predictions in World Models with Latent Graph Representations](https://arxiv.org/abs/2612.14321) | 提出 RelWorld——一种无需重训练宿主模型的图结构插件，通过潜在图表示显式建模物体依赖关系，从输入侧和输出侧双端适配，从而优化预训练世界模型的物体状态预测。 |
| [^151] | [Price, Don't Erase: An Amplitude Budget That Generalizes Per-Token Normalization](https://arxiv.org/abs/2612.14305) | 论文揭示了Transformer逐Token归一化因抹除幅度信息而使激活异常值无界增长、进而导致低比特量化崩溃的机理，证明该病态源于异常值的极端幅度而非注意力功能本身，并据此提出用“幅度预算”为幅度定价以取代抹除的通用归一化方案。 |
| [^152] | [STRATA: Certified Per-Subpopulation Privacy Bounds for Long-Tail Vision under Differential Privacy](https://arxiv.org/abs/2612.14300) | 本文提出STRATA，一种分层单次运行审计方法，可为长尾视觉模型中的每个子群体认证差分隐私下界，并揭示稀有类别比常见类别遭受高2.4倍的记忆泄漏。 |
| [^153] | [SpireNet: Search-Free Reinforcement Learning across Six Characters in Slay the Spire 2](https://arxiv.org/abs/2612.14299) | SpireNet通过无搜索的异步强化学习训练出六套角色专属策略，在《杀戮尖塔2》原版引擎中以贪心方式部署，六角色在进阶10难度下取得了91.83%的整体胜率。 |
| [^154] | [Learning to find printed layers in concrete point clouds](https://arxiv.org/abs/2612.14293) | 本文利用人工高度记录训练机器学习模型，从混凝土3D打印的运动恢复结构点云中自动识别打印层边界，将边界平均绝对误差降低31.8%，为逐层自动化质量检测奠定了基础。 |
| [^155] | [Non-Stationary Multi-Armed Bandit Algorithms with Time Series Foundation Models](https://arxiv.org/abs/2612.14283) | 本文提出利用预训练时间序列基础模型预测各臂的下一步奖励，并结合简单的 epsilon-greedy 决策规则，从而在无需环境特定超参数的前提下，实现跨多种非平稳老虎机环境的稳健决策。 |
| [^156] | [ReaDMi: Task-Aware Optimization of Reasoning Data Mixtures for Large Language Model Post-Training](https://arxiv.org/abs/2612.14277) | 该论文提出ReaDMi，一种任务感知的推理数据配比优化方法，通过因式分解参数化处理多属性组合空间，结合200余次代理后训练实验与回归器引导搜索，找到面向目标任务在领域、推理轨迹长度等属性上的最优推理数据配比。 |
| [^157] | [TACT: Tactile Adaptive Control by Tuning Generative Noise for Dexterous Hands](https://arxiv.org/abs/2612.14276) | 提出TACT方法，通过沿固定力轴调节流匹配策略的初始生成噪声，实现对灵巧手抓握力的自适应控制，使机器人能依据触觉反馈应对演示之外的负载、摩擦和物体脆弱性变化。 |
| [^158] | [Beyond Shared Metrics: Learning Target-Aware Metrics for Protein-Ligand Affinity Ranking](https://arxiv.org/abs/2612.14272) | 该论文从理论上证明了单一共享度量无法同时满足异质化的蛋白质靶标排序偏好，并提出DrugLens框架，在保留共享洛伦兹表示空间的基础上通过靶标条件化适配学习轻量级靶标感知度量，实现了最先进的亲和力排序性能。 |
| [^159] | [Autoencoders with Learnable Activation Achieve Optimal Reconstruction on Nonlinear Manifolds](https://arxiv.org/abs/2612.14268) | 本文证明了采用两层神经网络作为可学习激活函数的瓶颈自编码器，通过分层训练可以从样本中学习非线性结构，在多项式曲线和球面等非线性流形数据上达到贝叶斯最优的去噪与重构性能。 |
| [^160] | [X-PEC: eXplainable & eXecutable Pairwise Embedding Comparison](https://arxiv.org/abs/2612.14257) | X-PEC 提出了一个图-谱框架，通过比较成对实例近邻图的归一化拉普拉斯矩阵并以 Ky-Fan 散度聚合谱方向差异，统一实现了表示空间失配的检测、定位与对齐，且能给出可解释的谱归因分数来精确定位错位区域。 |
| [^161] | [Average Forgetting Hides Individual Leaks: Risk-Sensitive Constrained Unlearning for Language Models](https://arxiv.org/abs/2612.14254) | 提出风险敏感遗忘（RSU）框架，通过SmoothMax或CVaR对每条数据的泄露风险施加显式预算约束，揭示了并解决了传统平均遗忘优化掩盖个体数据泄露的问题。 |
| [^162] | [Variance-Aware Sequence Policy Optimization](https://arxiv.org/abs/2612.14253) | 该论文提出VA-SPO动态强化学习框架，利用策略比率方差作为实时置信度监控器，以方差感知的非对称动态裁剪机制取代静态裁剪约束，解决了现有算法忽视任务难度差异的“静态困境”，从而在复杂任务上保留更多探索、在简单任务上抑制噪声更新。 |
| [^163] | [SCALE: Size-Conditioned Approximation of Data Shapley via Local Expansions](https://arxiv.org/abs/2612.14248) | SCALE方法通过在不同联盟规模处构建共享参考模型并利用一阶和二阶局部展开，无需联盟采样或逐联盟重新训练，即可高效获得解析式的数据Shapley估计值。 |
| [^164] | [Knack: Sample-Efficient On-the-Job Learning for Fixed-Option and Ranking Tasks](https://arxiv.org/abs/2612.14239) | Knack 是一个 0.8B 的小模型，能够在无人标注的情况下边服务边在线学习，在 19 个语言基准上以 0.675 的平均得分超越其 27B 教师模型，同时速度快 69 倍。 |
| [^165] | [Hierarchical Rank Aggregation: A Unified Framework for Conformal Prediction](https://arxiv.org/abs/2612.14238) | 提出层次化排序聚合（HRA）框架，通过逐层排序共识构建多元保形预测集，在实现包络保真性与局部序数稳定性的同时，生成解耦且几何透明的超矩形预测区域，并避免覆盖零密度区域。 |
| [^166] | [How Many Failures Make a Problem Hard? Sampling-Aware Filter-by-Failure Benchmark Construction](https://arxiv.org/abs/2612.14233) | 该论文提出“残余准确率”指标来量化失败过滤式基准构建的有效性，发现单次失败过滤远不足以筛出真正的难题，并证明n次失败后的残余准确率等于pass@k曲线的离散风险率，从而可用无偏pass@k估计之比或零膨胀Beta-binomial拟合来无公式地预测所需失败采样次数。 |
| [^167] | [Agent Capability as a Resource: Feasibility-Oriented Neural Auction for Capability-aware Task Allocation in the Internet of Agents](https://arxiv.org/abs/2612.14229) | 该论文提出将智能体的感知、推理和执行能力视为一种资源，构建资源-能力感知的任务分配框架，并通过面向可行性的神经拍卖机制协调智能体互联网中异构智能体间的任务分配竞争。 |
| [^168] | [Is Bias-Free Architecture Really Free?](https://arxiv.org/abs/2612.14224) | 本文揭示了现代语言模型中的“无偏置”架构实际上通过隐式的跨词元共享激活向量和抬高方差来替代显式偏置的阈值与位置功能，这种机制在预训练中无副作用，但在部署阶段的多词元池化中会被破坏，从而影响检索的排序效果。 |
| [^169] | [TIPBO: TabPFN-Informed Priors for High-Dimensional Bayesian Optimization](https://arxiv.org/abs/2612.14220) | 该论文提出TIPBO，利用TabPFN构建信息先验以提升高维贝叶斯优化性能，并揭示现有HDBO基准的几何偏差会使方法比较失真，重评估显示标准GPBO仍具高度竞争力。 |
| [^170] | [TESS: Template-Enhanced Speculative Sampling for High-Performance LLM Inference](https://arxiv.org/abs/2612.14213) | TESS利用金融、医学等领域输出中固定模板部分作为草稿token进行投机采样，无需额外训练或内存开销即可加速大语言模型推理，并支持用户自定义建议token。 |
| [^171] | [HeteroMix: Dominance-Aware Time-Frequency Fusion for Heterogeneous Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.14203) | HeteroMix 提出了一种主导性感知的时频融合框架，利用基于自相关、频谱峰值集中度和熵的门控机制动态混合并行的时域与频域预测分支，并结合结构一致性损失，在异构多变量时间序列长时程预测上取得了领先的精度表现。 |
| [^172] | [Metamorphic and Reference-Free Evaluation of a Hybrid LLM Causal Discovery Pipeline on Alzheimer's Cohorts](https://arxiv.org/abs/2612.14201) | 提出了一种无需参考图的混合大语言模型因果发现管线评估方法，通过统计变量对的未决定数量衡量大语言模型的参与空间，并用交换两个变量顺序的变异测试（交换测试）来暴露其错误答案，最后在两个真实的阿尔茨海默病队列上进行了验证。 |
| [^173] | [Regret, Regularization, and Inference: A Three-Dimensional Trade-off in Online Experimental Design](https://arxiv.org/abs/2612.14199) | 该论文首次刻画了带KL正则化的在线实验设计中遗憾、正则化强度与统计推断之间的三维权衡，通过鲁棒信息容量建立了策略对比估计误差的极小极大下界，并提出两种近乎达到该理论前沿的算法。 |
| [^174] | [Optimizing Tutor LLMs for Pedagogy While Maintaining Student Engagement](https://arxiv.org/abs/2612.14193) | 该论文提出让辅导大语言模型在强化学习训练中与一个模仿真实人类、可能随时失去兴趣并退出对话的用户模型互动，并通过参与度与教学相结合的奖励，使辅导模型在遵循良好教学法的同时有效维持学生参与度、避免过度泄露答案。 |
| [^175] | [Skill Discovery as a New Mode of Transcendence in AI models](https://arxiv.org/abs/2612.14182) | 该论文将“技能发现”形式化为AI超越性的一种新模式，提出了基于排序轨迹的可控检验框架，并证明模型可以在模仿、温度采样及测试时奖励反馈下发现真正新颖的技能，有时甚至能选出优于专家闭包内所有解的新方案。 |
| [^176] | [Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell](https://arxiv.org/abs/2612.14177) | 本文提出Flash-GDN2，通过warp寄存器级的kkt_frob椭球投影求解器抑制GDN-2的非正规瞬时放大以解决训练发散问题，并在Blackwell GPU上构建了覆盖稠密、变长、解码等多种场景的高性能内核套件。 |
| [^177] | [NOVA: Neural Observation for Informative-Redundant View Auditing in Learning with Noisy Labels](https://arxiv.org/abs/2612.14176) | 提出NOVA框架，通过将神经元重要性传播扩展到噪声监督并在神经元/通道粒度上审计早期学习效应，实现了利用整个网络信息来区分干净样本与噪声样本，突破了以往仅在分类器输出或特征层利用早期学习效应的局限。 |
| [^178] | [LePallas: Lean-Assisted Formal Verification of TPU Pallas Kernels](https://arxiv.org/abs/2612.14168) | LePallas 是一个基于 Lean 4 的形式化验证框架，通过“独立执行安全验证”和“与 JAX 参考实现的功能等价验证”两个互补工作流程，直接在 Mosaic MLIR 层面对 TPU Pallas 内核中的分块、DMA 同步等细微缺陷进行证明。 |
| [^179] | [A unification of models related to the chain ladder](https://arxiv.org/abs/2612.14162) | 本文构建了一个由三个参数定义的超模型，将链梯法、Bornhuetter-Ferguson和Cape Cod等常用损失准备金模型统一为该超模型在不同参数选择下的衍生形式。 |
| [^180] | [What Does a Frozen Encoder Cost? A Paired, In-Domain Test of Language Adaptation on Child Head-Camera Video](https://arxiv.org/abs/2612.14144) | 该研究通过配对域内实验发现，对冻结的儿童训练视觉编码器进行LoRA语言适配可在新视频和新儿童上带来约6-7分的稳定提升，揭示了以往编码器比较中“冻结”做法所隐藏的性能代价。 |
| [^181] | [Algorithms and Applications of Quota-Benefit $f$-Edge Cover Problem](https://arxiv.org/abs/2612.14137) | 该论文提出最小代价 $f$-边覆盖的推广问题——配额收益 $f$-边覆盖（QbEC），证明其收益函数是单调次模的，并在 Wolsey 次模集合覆盖框架下为自然贪心算法给出了 $2+\ln(2a_{\max}/a_{\min})$ 的近似保证。 |
| [^182] | [Separating Route Choice from Feasibility in Graph-Constrained Path Prediction](https://arxiv.org/abs/2612.14134) | 该论文揭示了图约束路径预测中掩码训练导致“路径选择”与“可行性学习”相分离——在无掩码解码时，掩码训练模型主要预测不可行节点，而全词表训练模型能同时保持可行性与预测准确率。 |
| [^183] | [NETSTOP: Network-Aware Test-Time Scaling for LLM Reasoning at the Edge](https://arxiv.org/abs/2612.14117) | 提出NETSTOP框架，利用基于信息速度（步熵下降速率）的网络感知最优停止机制，在边缘设备上逐token决策是继续本地推理、直接作答还是将部分推理轨迹升级给前沿模型，从而在带宽可变的条件下权衡推理精度、时延与成本。 |
| [^184] | [CMA-MAPPO: Integrating Covariance Matrix Adaptation Evolution Strategy with Multi-Agent Proximal Policy Optimization for enhanced exploration in sparse-reward environments](https://arxiv.org/abs/2612.14101) | 该论文提出 CMA-MAPPO，以内层 MAPPO 训练共享策略、外层 CMA-ES 周期性自适应调整智能体初始状态分布，从而显著增强稀疏奖励动态环境中的探索能力，并在多个动态优化基准上取得最佳整体平均排名。 |
| [^185] | [GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with Goal-Conditioned World Models and Anytime-Valid Tests](https://arxiv.org/abs/2612.14080) | GAIT利用自监督训练的目标条件世界模型对智能体行为进行逆向规划评分，并通过累积似然比的任意时有效e-过程（Ville不等式保证全程误报率有界）来检验行为是否符合声明意图，一旦证据越阈即拦截后续动作。 |
| [^186] | [CoINA: Bridging Privacy and Performance in Multi-Domain Service Function Chain Partitioning with Communication-Native Attention](https://arxiv.org/abs/2612.14070) | 该论文提出CoINA，一种基于通信原生注意力机制的方法，在多域6G网络的服务功能链划分中，克服部分可观测性与拆分表示易受重建攻击的问题，实现隐私保护与部署性能的兼顾。 |
| [^187] | [Locking and Unlocking Modules: Contextual Inference From Motor Learning for Adaptive Agents](https://arxiv.org/abs/2612.14069) | 该论文提出因子化情境推断（FCI-F），借鉴运动学习的“误差归因”机制，通过粘性情境记忆与联合后验来锁定或解锁各模块，使智能体在共享误差混杂的情况下仅对出错模块进行门控在线修正，从而保护已准确的模型不被覆盖。 |
| [^188] | [Which Way Does the Bias Go? The Implied Objectives of Reward-Dependent Sampling in RLVR](https://arxiv.org/abs/2612.14065) | 本文提出“隐含目标演算”框架，证明DAPO的动态补充策略并不改变相对prompt权重、固定规模估计器只能实现多项式prompt权重，并据此提出可实现更灵活目标的自适应stopped-sum估计器。 |
| [^189] | [The Factorization Was the Circuit: Chinese Remainder Theorem in Transformers](https://arxiv.org/abs/2612.14046) | 该论文通过逆向工程揭示，在模幂运算任务上经历顿悟后完美泛化的小型Transformer，其涌现算法是先将对数乘积重写，再利用中国剩余定理把指数按 $q=p-1$ 的各素数幂因子拆分到独立的傅里叶频带中并行计算余数并在输出层重组，且所用的关键频率集合是完全确定性的。 |
| [^190] | [Knowledge distillation on regression tasks for healthcare time series using neural ordinary differential equations](https://arxiv.org/abs/2612.14033) | 该论文提出了一种基于残差分布散度的新颖损失函数的知识蒸馏方法，将大型教师模型的知识迁移到轻量级的神经常微分方程模型中，用于医疗时间序列回归任务，并能有效减轻异常值的影响。 |
| [^191] | [UnaWear: 3D Adversarial Clothes for Evading Aerial Person Detection](https://arxiv.org/abs/2612.14025) | 提出UnaWear流水线，通过可微3D渲染、频率瓶颈增强以及将纹理渲染到真实航拍画面并匹配各帧视角的训练样本生成方法，打造出能规避航拍人员检测的3D对抗服装。 |
| [^192] | [KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression](https://arxiv.org/abs/2612.14019) | KVBytePack是一个零依赖的工具包，能够精确定位多轮提示中导致提示缓存静默失效的确切字节偏移，并自动应用确定性修复，将缓存命中率从0%恢复至75%以上。 |
| [^193] | [Mapping Retailer Assortments onto Aid Categories: Multilingual Product Categorisation on the CPU for Cash and Voucher Assistance](https://arxiv.org/abs/2612.14018) | 提出了catsort——一个可在CPU上部署的1.18亿参数多语言双编码器，利用中心化原型和枢纽度校正技术，无需重新训练即可将零售商商品目录一键映射到援助项目的商品类别，为现金和代金券援助提供了高效的多语言产品分类方案。 |
| [^194] | [Conditional Walk-Jump Sampling: Predictor-Free Guidance for Antibody Design](https://arxiv.org/abs/2612.14017) | 提出条件化行走-跳跃采样（cWJS），通过在离散行走-跳跃采样的行走与跳跃两个阶段融入上下文信息实现无预测器引导，无需外部分类器即可依据用户指定的类别或数值属性可控地生成离散序列，并在抗体设计中得到验证。 |
| [^195] | [BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts](https://arxiv.org/abs/2612.14014) | 提出了BitExact LLM，通过将BF16权重逐位分解为整数段并使用溢出检查的定点/整数运算和确定性采样规则，实现了跨不同硬件（GPU与CPU）的位级完全一致的大模型推理，并生成可密码学验证的紧凑执行回执。 |
| [^196] | [A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems](https://arxiv.org/abs/2612.14007) | 提出DEC-MEM——一种有原则依据的去混淆记忆机制，当研发回合出现负面结果时通过反事实探查识别“假阴性假设”，避免ML工程师智能体因混淆因素错误淘汰有效研究假设。 |
| [^197] | [ANIMACT: What Breaks When Characters Meet? A Capability Taxonomy for Multi-Reference Animated Video Generation](https://arxiv.org/abs/2612.13992) | 提出ANIMACT——首个将14项总体标准与8项针对性能力探针相结合的人工评估基准，用于在单个生成片段内联合评估多参考动画视频生成中的参考保真、动作执行、角色分配、交互与身份保持等能力，基准包含317个经人工验证的故事（95%为多角色）。 |
| [^198] | [Decoupled Dual-Consumer Manifold Distillation: Accelerating Frozen Hierarchical Speech Models](https://arxiv.org/abs/2612.13983) | 提出DCMD-Bridge方法，通过对每个冻结消费者进行端到端非线性蒸馏，将截断的串行RVQ解码编译为单帧静态CUDA图，在保持生成质量的同时将Qwen3-Omni语音模型推理加速最高2.8倍。 |
| [^199] | [Dynamism of a Trajectory: Encoding Coarse Intent into the Source of Flow-Matching Policies](https://arxiv.org/abs/2612.13884) | 该论文提出将动作块的粗略意图（随时间的位移，即“指令”）编码进流匹配策略的源噪声中，把“机器人去哪里”与“如何移动”解耦，使流模型只需学习剩余的精细运动，从而在少量演示数据下更充分地利用数据。 |
| [^200] | [DeFormer: Deformation Transformers with Contact-Aware Local Corrections for Full-Vehicle Crash Simulation](https://arxiv.org/abs/2612.13879) | 提出DeFormer模型，通过在GeoTransolver全局阶段外包裹邻域注意力的预测器，并加入基于预测形状检测到的接触信息的局部校正器，解决了碰撞仿真预测中的表面噪声、时间不一致和壳体穿透问题，将测试位置误差降低20%。 |
| [^201] | [Do Re-ranking Weights Selected on Interaction Logs Respect an Accuracy Budget? Evidence from KuaiRec](https://arxiv.org/abs/2612.13864) | 该研究利用 KuaiRec 近乎完全观测的数据发现，在他人交互日志上为多样性/校准重排序调参选出的权重经常违反预设精度预算（38% 超支、23% 超支两倍，且在基于正播放训练模型的校准重排序中最严重），说明离线日志会低估重排序带来的精度损失。 |
| [^202] | [A Systematic Study of Dysarthric Speech Recognition across Etiologies and Severity Levels](https://arxiv.org/abs/2612.13859) | 该研究基于Speech Accessibility Project数据集，系统评估了TDT与RNNT两种架构在五种构音障碍病因下的识别性能，并通过融合病因与严重程度标签的多任务学习微调，将词错误率降至15.54%（相对降低31.8%）。 |
| [^203] | [Law of Large Numbers and Central Limit Theorem for Trained Compositional Networks](https://arxiv.org/abs/2612.13817) | 该论文针对梯度流训练的随机初始化深度残差网络建立了适定的连续统训练动力学，并证明了定量大数定律（均方误差 $O(L^{-1})$）与泛函中心极限定理（$L^{-1/2}$ 尺度涨落），其极限涨落由耦合的前向—伴随—参数线性系统描述。 |
| [^204] | [Ranking Is Not Deciding: Anytime Regret Guarantees for Robot Policy Deployment](https://arxiv.org/abs/2612.13815) | 该论文提出了一种具有任意时刻遗憾保证的方法，用于判断在有限真实机器人试验下何时有足够证据自信地部署接近最优的策略，从而最小化测试所需的机器人时间。 |
| [^205] | [BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores](https://arxiv.org/abs/2612.13790) | BiTonic提出了一个FP8执行流水线，通过定点缩放数值预处理、在线分页打包与寄存器直连重建等协同设计，使Hopper GPU上无需反量化即可高效解码NVFP4 KV缓存，相比BF16、FP8、INT4和NVFP4基线实现最高2.60倍的几何平均解码加速，同时保持接近BF16的准确率并已集成到vLLM中。 |
| [^206] | [PKET: A Transformer with Photonic Kernel Self-Attention for Rotating Machinery Fault Diagnosis](https://arxiv.org/abs/2612.13788) | 提出了一种融合光子核自注意力机制的光子核增强Transformer（PKET），通过可训练的光子特征映射构建半正定核Gram矩阵并生成非负注意力权重，以应对旋转机械故障诊断中的噪声干扰与分布偏移问题。 |
| [^207] | [Conditional optimal transport with mean-variance constraints](https://arxiv.org/abs/2612.13787) | 该论文将均值-方差约束引入条件最优传输框架，为无限深宽残差神经网络训练建立了约束 Wasserstein 梯度流理论，证明了非线性 Fokker–Planck 方程的适定性，并借助熵的强测地凸性得到全局 Polyak–Lojasiewicz 不等式，从而保证自由能向唯一极小值点指数收敛。 |
| [^208] | [SkewGuard: Lineage-Guided Localization of Silent Feature Inconsistencies in Forecasting Pipelines](https://arxiv.org/abs/2612.13786) | SkewGuard 利用算子声明的数据血缘依赖与最终特征列差异的重叠来排序候选算子，并在真实服务输入上通过可信参考比对与代码重放进行验证，从而高效定位预测流水线中的静默特征转换错误。 |
| [^209] | [Observation Scheduling and Physical Correction for Partial Differential Equations with Sparse Data](https://arxiv.org/abs/2612.13784) | 论文提出APOD方法，发现在基于扩散模型的稀疏观测PDE重建中，自适应传感器权重调度贡献了几乎全部的误差降低，而物理修正（可微rollout）主要在周期性流动的初始涡量恢复中发挥关键作用。 |
| [^210] | [Can LLMs Survive Analog In-Memory Computing Without Retraining?](https://arxiv.org/abs/2612.13774) | 该研究通过包含1,509个仿真芯片、7个大语言模型和5种存储技术的预注册仿真发现，参数量不低于20亿的模型在模拟存内计算中存在一个急剧的单次访问读取噪声阈值，该阈值可跨存储技术迁移，无需重新训练即可预测已发布模型检查点能否在此类硬件上直接存续。 |
| [^211] | [Async Attention](https://arxiv.org/abs/2612.13771) | 提出异步注意力方法，将注意力输出的使用延迟到后续步骤以将其移出关键路径，在平均准确率仅下降0.3个百分点的前提下，于128k-10M上下文长度上实现数倍的注意力解码延迟降低，同时保持GPU显存占用恒定。 |
| [^212] | [Can AI Agents Repair Patient World Models?](https://arxiv.org/abs/2612.13763) | 研究发现，Claude和Codex等AI智能体能够在无梯度、无真值的条件下通过编辑权重修复患者世界模型在特定问题上的药物效应预测，但这种修复在未被问及的情景（如停药或剂量显著改变）下普遍失效，揭示了权重空间编程的局限性与潜在风险。 |
| [^213] | [Continuous Quantification of Intervertebral Disc Degeneration on T2-Weighted MRI Using Interpretable Additive Models](https://arxiv.org/abs/2612.13762) | 该研究提出了一种基于可解释加性模型的连续评分方法，从单一T2加权MRI序列量化腰椎间盘退变程度，在保持Pfirrmann分级高准确性（kappa 0.870）的同时，对图像扰动和数据源变化表现出高度稳定性（ICC 0.949）。 |
| [^214] | [Darwinian Training: History-Dependent Soft Reweighting for Learning with Noisy Labels](https://arxiv.org/abs/2612.13761) | 本文提出了一种名为“达尔文训练”的单网络方法，通过从每个样本的训练历史中估计其“适应度”并持续调整其对损失的贡献，有效应对噪声标签问题，且无需干净验证数据或额外网络。 |
| [^215] | [SHAPE: Shift-Aware Preference Alignment for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2612.13760) | 本文提出SHAPE框架，首次从偏好对齐的视角重新思考概率时间序列预测中的分布偏移问题，通过学习偏好信号引导扩散模型抑制发生偏移的预测模式，从而在分布偏移下同时实现准确且校准良好的预测。 |
| [^216] | [Next-Generation ETA Prediction: Uncertainty-Aware Probabilistic Multi-Task Modeling for On-Demand Delivery](https://arxiv.org/abs/2612.13759) | 本文提出DoorDash下一代ETA系统，通过基于FiLM的概率化基础模型、跨区域一致的多任务架构，以及将ETA窗口生成建模为约束优化的两层架构，实现了不确定性感知的精准配送时间预测。 |
| [^217] | [PIKA: A Physics-Informed Koopman Autoencoder for Glacier Mass Balance Forecasting](https://arxiv.org/abs/2612.13758) | PIKA是一种紧凑的物理信息Koopman自编码器，仅用约为LSTM九分之一的参数，即可基于历史观测和气候变量预测未来五年的冰川物质平衡，性能相当且具备可解释性和校准的预测区间。 |
| [^218] | [Supervised Machine Learning for Predicting Intimate Partner Violence from Population-Based Survey Data](https://arxiv.org/abs/2612.13757) | 本研究构建了一个结合MICE缺失值插补、SMOTE类别平衡处理、八种机器学习算法优化以及SHAP和LIME可解释性分析的完整机器学习流程，实现了基于人口调查数据的亲密伴侣暴力预测。 |
| [^219] | [Exploring the Performance of Lightweight LLMs for Portfolio Optimization](https://arxiv.org/abs/2612.13753) | 研究表明小型语言模型（SLMs）在投资组合优化中，于小规模问题上可超越Markowitz均值-方差优化等传统方法，在大规模问题上可与最先进的分布鲁棒优化（DRO）方法表现相当，适合需要本地部署保障数据安全的金融应用场景。 |
| [^220] | [Consistency-Preserving Selectivity in Mamba State Space Models](https://arxiv.org/abs/2612.13751) | 该论文提出保一致性选择性离散化方法CPS-Mamba，揭示了选择性状态空间模型中O(Δ)的一致性-选择性权衡屏障，在实现最大选择性的同时保持全局二阶收敛精度，并在语言建模实验中达到与Mamba-3相当的性能。 |
| [^221] | [Hierarchical Convexity-Run Decomposition: Finite-Sample Chord-Lobe Recovery and Interpretable LC-MS Transfer](https://arxiv.org/abs/2612.13745) | 该论文提出分层凸性游程分解（HCRD），通过以端点弦替代同符号曲率游程并递归处理，构建出可精确重构、可解释的瓣层级结构，并在高斯噪声下给出了有限样本边界恢复的严格概率保证（当 γ > η + 2τ 时以至少 1-δ 概率恢复边界），同时将其应用于可解释的液相色谱-质谱数据迁移。 |
| [^222] | [Super-P is the algorithmic complexity class of large language model training](https://arxiv.org/abs/2612.13731) | 该论文提出将程序规模作为新的计算资源，引入“尺度索引图灵机”模型并定义了Super-P复杂度类，用以刻画大型语言模型训练中NP难目标函数在参数规模超过临界尺度后变得可靠可解的独特现象。 |
| [^223] | [KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning](https://arxiv.org/abs/2612.13730) | KT-FT通过CPU-GPU协同计算取代传统卸载方案，结合布局感知内存引擎、容偏斜调度和LoRA专家，将万亿参数MoE模型的微调吞吐量提升4.0至16.1倍，并支持128K token长上下文。 |
| [^224] | [LigerMoE: Efficient Expert Parallelism via Warp-Specialized Communication-Compute Fusion](https://arxiv.org/abs/2612.13720) | LigerMoE提出了利用warp特化实现通信与计算重叠的持久化融合MoE内核，通过RDMA和对称缓冲区消除专家并行中的all-to-all通信瓶颈，在Qwen3-30B-A3B模型上实现了高达129%的吞吐量提升。 |
| [^225] | [MoEWeaver: Efficient and Accurate MoE Inference on Resource-Constrained Devices](https://arxiv.org/abs/2612.13719) | MoEWeaver通过将MoE专家拆分为适合GPU执行的共享基础部分和适合CPU执行的稀疏增量部分，并结合硬件感知的模型表示、执行流水线与运行时调度，在资源受限设备上同时实现了高吞吐量与高精度的推理，精度较压缩基线提升13.1%至57.1%。 |
| [^226] | [Large Multimodal Model-based V2X Communication with Quantized Feature Enhancement](https://arxiv.org/abs/2612.13712) | 本文提出了一种用于车联网通信的量化特征增强大型多模态模型框架QF-LMMV2X，通过前景-背景分离技术将感知数据反馈开销降低60%以上，实现了车辆感知数据解读与车辆任务控制命令生成的高效融合。 |
| [^227] | [Overhead-Aware Multilayer Graph Learning for Network-Managed Multi-Attack Detection in RPL-Based Low-Power IoT Networks](https://arxiv.org/abs/2612.13702) | 本文提出一种开销感知的多层图学习框架，将网络快照建模为包含路由、链路质量、时间行为和信任/异常关系的四层图，在不增加设备端开销的情况下，于根节点/控制器侧实现对RPL网络中多种攻击的节点级检测。 |
| [^228] | [Why Does Deep Learning Generalize? Coherent Fitting](https://arxiv.org/abs/2612.13660) | 该论文提出“连贯拟合”机制，解释了深度学习为何能记住随机标签却在结构化数据上泛化——由固有Kronecker分层结构调控的抵消张力迫使模型在记忆之前先学习共享特征，而随机标签因缺乏共享特征而直接进入记忆。 |
| [^229] | [GeoFedGNN: Unifying Urban Graph Federation through Ownership-Conditioned Transfer](https://arxiv.org/abs/2612.13178) | 提出了统一的联邦空间图学习框架GeoFedGNN，以“所有权决定迁移单元”为核心原则，同时支持垂直、水平和混合三种联邦模式下的城市图学习。 |
| [^230] | [Do Empathy Rewards Reflect Real Users?](https://arxiv.org/abs/2612.12758) | 该研究通过3,946段真实用户对话和29次GRPO训练实验发现，咨询奖励模型对回复的排序与真实用户反应仅处于随机一致水平，而基于用户反馈学习的奖励表现更好，且不同奖励信号会引导出截然不同的对话策略。 |
| [^231] | [TS-Merging:Temporal Feature-Aware Dynamic Model Merging for Time Series Forecasting](https://arxiv.org/abs/2612.12700) | 提出了TS-Merging，一种时序特征感知的动态模型合并方法，通过轻量级路由器根据输入窗口的局部时间特征动态整合多个专家模型的互补知识，并利用相邻窗口的连续性通过批次级路由提升效率，解决了现有模型合并方法在时间序列预测中难以实现窗口级适配和跨专家知识整合的问题。 |
| [^232] | [Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution](https://arxiv.org/abs/2612.12500) | Rosetta 是一个通过四阶段强化学习训练的 LLM 反编译优化模型家族，其利用沙箱内结合差分模糊测试与内存安全检查的四门验证器进行奖励评分，能将反编译伪代码重写为行为一致、可读且不掩盖安全漏洞的 C 代码。 |
| [^233] | [Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation](https://arxiv.org/abs/2612.12496) | 提出GCP-CV——一种无标签的空间GNN验证设计，通过刻画满足相同空间约束的不同折划分方案所引起的训练-测试图上下文残余差异，弥补传统仅依据留出集几何进行验证的不足。 |
| [^234] | [The Nature of Optimization in Deep Learning](https://arxiv.org/abs/2612.12284) | 该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。 |
| [^235] | [Certifiably Optimal D-Optimal Design via Submodular Branch-and-Bound](https://arxiv.org/abs/2612.12148) | 提出了一种基于次模性的精确分支定界框架，利用边际增益的加性代理上界，为多种广义约束（背包、分层配额等）下的D-最优实验设计问题提供可认证的最优解，并能量化贪心启发式算法的最优性差距。 |
| [^236] | [Library Design and Support Recovery in Sparse Symbolic Regression](https://arxiv.org/abs/2612.11976) | 该论文通过合成实验研究了符号回归中函数库设计对公式表示与系数识别的影响，发现预测残差小并不保证系数正确恢复，并分析了采样区间与多项式次数对近似效果的影响。 |
| [^237] | [A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning](https://arxiv.org/abs/2612.11873) | 该综述提出“先具体化后投影”的统一框架，系统梳理并整合了深度强化学习中基于期望最大化的策略优化方法，涵盖连续控制、离线RL、大语言模型对齐、扩散模型等多个前沿领域。 |
| [^238] | [Plausible Biomolecular Structure Prediction via Physics-informed Reinforcement Learning](https://arxiv.org/abs/2612.11813) | π-Fold提出了一种将Rosetta能量、Vina结合亲和力等物理奖励融入强化学习的生物分子折叠方法，显著提升了蛋白质结构预测和突变效应预测等下游任务的性能。 |
| [^239] | [Geometric Deformation Does Not Imply Task-Relevant Information Degradation in Neural Representations](https://arxiv.org/abs/2612.11737) | 该论文的核心贡献是首次形式化地区分了神经表征中的几何形变与任务相关信息退化这两个概念，并通过 BERT 在 SST-2 上的实验证明表征的几何变化并不必然意味着任务相关信息的丢失。 |
| [^240] | [Newer Is Not Always Better: The Joint Role of AdamW Moment Histories](https://arxiv.org/abs/2612.11735) | 该论文通过“历史覆盖”理论和加权 Cauchy-Schwarz 界揭示了 AdamW 一阶与二阶动量的联合作用机制：新旧失配的动量组合（如新的一阶动量搭配旧的二阶动量）比整体回退到旧的连贯状态更具破坏性，且其敏感性可被理论界精确预测。 |
| [^241] | [PIC-VAE: A Physics-Informed Causal Variational Autoencoder for Real-Time Anomaly Detection](https://arxiv.org/abs/2612.11664) | PIC-VAE将变分自编码器与状态空间结构因果模型相结合，利用物理先验约束和结构感知门控传播机制，实现了复杂物理系统中的实时异常检测与缺失测量恢复。 |
| [^242] | [Inference-Time Self-Aligned Drift for Few-Step Flow Matching](https://arxiv.org/abs/2612.11580) | 提出推理时自对齐漂移（SADrift）框架，通过速度历史漂移校正与基于精确局部OU转移、噪声尺度经模型响应校准的局部随机细化相结合，有效恢复少步流匹配采样中丢失的分布多样性。 |
| [^243] | [Programmatic Discovery of Physical Dynamics](https://arxiv.org/abs/2612.11280) | 提出了程序化回归与 AutoSim 系统，让编程智能体从测量数据中自动编写并迭代改进完整的模拟程序，在多个物理数据集上取得最低预测误差，且生成的程序如手写模拟软件一样可读、可执行、可编辑。 |
| [^244] | [OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech](https://arxiv.org/abs/2612.11176) | OmniDeBERTa 用单一 DeBERTa 主干加每模态前馈专家取代传统分离的多塔架构，仅 1.15 亿活跃参数即可同时完成文本、图像与语音的嵌入、token 级决策以及无需解码器的文本生成。 |
| [^245] | [LTV-GPT: A Generative Framework for Any-Horizon Customer Lifetime Value Prediction](https://arxiv.org/abs/2612.11153) | 该论文提出LTV-GPT生成式框架，通过显式建模每日价值轨迹并解决价值离散化损失、曝光偏差及逐点目标函数等三大挑战，实现用单个模型预测任意时间跨度的客户生命周期价值。 |
| [^246] | [SafeSG: Detect Late, Repair Early with Scene Graphs for Safer Next-Scale Autoregressive Image Generation](https://arxiv.org/abs/2612.10820) | SafeSG 通过从模型自身中间预览中读取带危害评分的场景图，利用自回归模型“危害早决定、晚显现”的特点，在生成过程中以场景回溯机制精准修复有害物体，从而在不损害正常图像质量的前提下提升下一尺度自回归图像生成的安全性。 |
| [^247] | [Create, Duplicate, or Be Eaten: Random-Walk Learning vs. the Pac-Man Attack](https://arxiv.org/abs/2612.10715) | 该论文研究了随机游走去中心化学习中的“吃豆人”攻击防御问题，提出基于本地访问计时机制的两种算法（复制存活游走的 DIL 与创建新游走的 CIL）来补充被恶意节点吞噬的游走并控制通信开销。 |
| [^248] | [Fused Geospatial Embeddings for Compact Neural Representations: A Winning Solution to the Embed2Scale Challenge](https://arxiv.org/abs/2612.10495) | 该论文提出用简单的两层编码器自编码器融合CROMA、DOFA、Scale-MAE、Copernicus-FM和Prithvi-EO-2.0五个地理空间基础模型的嵌入，将多季节多模态Sentinel数据以7351:1的压缩比压缩为1024维向量，并凭借这一融合策略赢得Embed2Scale挑战赛。 |
| [^249] | [Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers](https://arxiv.org/abs/2612.10488) | 蒸馏带来的分数提升主要由输出格式（如markdown）而非推理能力驱动——重新生成的答案携带格式指纹，学生模型会确定性地继承，因此这种“能力提升”的解释具有误导性。 |
| [^250] | [RoboCodeVerse: Scaling Sim-Verified Articulated Assets as Code for Robot Manipulation](https://arxiv.org/abs/2612.10470) | 提出RoboCodeVerse框架，通过“代码生成+物理仿真验证”闭环规模化生成可直接用于仿真的铰接资产，并利用资产程序中已知的部件和关节信息为操作策略提供监督，使10,000规模资产库训练的点云操作策略在RoboCasa和PartNet-Mobility上成功率分别提升至58.1%和50.6%。 |
| [^251] | [Decoding Clinical Trial Results through High-Order Interactions via Quantum Machine Learning](https://arxiv.org/abs/2612.10469) | 该论文提出利用量子机器学习框架，通过对训练后QML模型的傅里叶频谱进行聚类来高效识别临床试验数据中的高阶特征交互作用，从而生成关于治疗反应差异的数据驱动假设。 |
| [^252] | [The Missing Certificate: Sparse Sinkhorn for Semi-Relaxed Optimal Transport](https://arxiv.org/abs/2612.10410) | 提出了SparSROT方法，通过为半松弛最优传输构造新的可计算上界证书，实现了重要性稀疏化的Sinkhorn迭代，将每次迭代的计算代价从O(N²)降至近线性。 |
| [^253] | [Local Repair and Downstream Reliability in Medical VLMs: A Controlled Study](https://arxiv.org/abs/2612.09363) | 该对照研究表明，在医学视觉语言模型的问答链中修复单个错误答案对整条链可靠性的净提升非常有限甚至为负（MedGemma净增4条、Qwen净减2条），说明局部纠错与下游可靠性基本脱钩。 |
| [^254] | [TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models](https://arxiv.org/abs/2612.09098) | 本文提出TransLatent，首个支持下一词元预测的语言模型残差流统一坐标系，仅用M个正交映射即可将10个家族、20个独立训练模型的激活对齐到共享几何空间。 |
| [^255] | [Learning from Team Preferences without Seeing Teammates: Marginal DPOforLLMTeams](https://arxiv.org/abs/2612.08988) | 提出面向队友盲视LLM智能体团队的边际DPO方法，通过将队友平均化的边际期望团队奖励构建偏好标签，解决了稀疏设计下智能体内部排名不确定的问题，并相比传统联合元组标签显著提升候选排名准确率（0.920对0.722）。 |
| [^256] | [Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs](https://arxiv.org/abs/2612.08889) | 提出寄存器引导的上下文评分方法，通过引入内容无关的寄存器令牌作为外部参考框架来评估每个视觉令牌的相关性，解决了视觉令牌压缩中重要性评分器只依赖令牌间统计信息而导致的“评分阶段上下文盲区”问题。 |
| [^257] | [Where does the rule live? Width allocation and trial stage shape the division of labor in recurrent networks for working memory](https://arxiv.org/abs/2612.08577) | 在工作记忆循环神经网络中，依赖情境的规则由哪个模块承载取决于模块间的宽度分配以及试验的不同阶段，且变量可解码并不意味着它在功能上被使用。 |
| [^258] | [SimpleFold2: Efficient Biomolecular Co-folding with Transformers](https://arxiv.org/abs/2612.08478) | SimpleFold2证明生物分子协同折叠无需AlphaFold式的领域定制组件（如三角形更新和MSA编码），仅用通用Transformer模块和流匹配即可实现高效的结构预测。 |
| [^259] | [Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits](https://arxiv.org/abs/2612.07676) | 该论文提出极简递归自我改进方法MinRSI，证明无需脚手架、监督预热、蒸馏或学习型奖励模型，仅凭二元答案验证、rank-32 LoRA与Dr. GRPO，1.5B模型即可用约十分之一的算力达到并最终超越复杂脚手架式自训练的准确率，同时实现token效率翻倍，但熵收缩带来的放缓揭示了其稳定性极限。 |
| [^260] | [GRACE-VLA: Geometry-Guided Rapid and Adaptive Contact-Aware Execution for Flow-Matching Vision-Language-Action Models](https://arxiv.org/abs/2612.06802) | GRACE-VLA提出统一的几何引导框架，利用仅基于观测的正向运动学锚点，无需深度编码器或流蒸馏，即可同时实现流匹配VLA模型的高精度接触操作、少步流生成和自适应执行视界控制。 |
| [^261] | [A dynamical systems theory of reward-modulated learning in linear recurrent networks](https://arxiv.org/abs/2612.06281) | 该论文建立了线性循环网络中奖励调制学习的动力系统理论，证明循环引入的时间相关性决定了稀疏奖励下的奖励概率与平台期逃逸动力学。 |
| [^262] | [Emergent Symbols or Reasoning Shortcuts?](https://arxiv.org/abs/2612.06114) | 该论文证明了在ABA/ABB模式续写任务中，大语言模型表面上“涌现”的符号可能只是利用词元身份这一推理捷径形成的错误解，且现有的角色交换测试、语义损失等干预手段都无法完全将其排除。 |
| [^263] | [Understanding Gradient Dynamics of Restricted Boltzmann Machines for Variational Inference](https://arxiv.org/abs/2612.05267) | 本文分析了RBM在自旋分布变分推断中的梯度动力学，证明对于包括Curie-Weiss模型在内的一类自然自旋模型，一步梯度下降即可学习到该分布，且自然梯度下降能够拟合更一般的高温分布。 |
| [^264] | [Symbolic Knowledge Distillation for Auditable Credit Scoring at GXS Bank](https://arxiv.org/abs/2612.05081) | 该论文提出TRACE-SR框架，通过符号回归将高性能黑盒教师模型蒸馏为紧凑、可审计且可由领域专家约束的信用评分方程，并在GXS银行生产环境中实现了透明度与预测性能（样本外AUC 0.769）的良好平衡。 |
| [^265] | [C-PHAST: Compositional Port-Hamiltonian World Models for Structured Dynamics Transfer](https://arxiv.org/abs/2612.03677) | C-PHAST是一种组合式端口哈密顿世界模型，通过将组件的能量存储/耗散规律与其相互作用机制解耦，可以在无需重新训练的情况下预测物理系统在结构变更（如电网重构或部件跨机器人复用）后的行为，并能为候选配置的比较提供可证明的预测保证。 |
| [^266] | [LLM Report Pseudo-Labeling for Multi-Label Knee MRI Classification: Shared Errors, Bounded Student Gains, and Evaluation Pitfalls](https://arxiv.org/abs/2612.03312) | 该论文审计了用LLM从放射报告中提取伪标签来训练膝关节MRI多标签分类模型的做法，发现更强的LLM标注器、本地开源模型与验证器/智能体包装均无法显著减少共享的标注错误，学生模型增益有限，且小规模人工核实集GT58被复用并参与验证选择，导致评估结果存在陷阱。 |
| [^267] | [Local-First RSI: Deterministic-Verifier Self-Improvement Loops for LLM Agents on Apple Silicon](https://arxiv.org/abs/2611.40944) | 该论文提出了首个完全在消费级Apple Silicon硬件上运行的LLM智能体自我改进循环LDV-RSI，用冻结的确定性验证器替代LLM评判者作为保留/回滚门控，实现了零云端调用、零门控token成本且提升2.5-3.1倍的本地化自我改进。 |
| [^268] | [Distributed Inference of Mixers via Pipelined Lookup-table Encoding](https://arxiv.org/abs/2611.39396) | 该论文提出了一种基于流水线查找表编码的Mixer模型分布式推理框架，通过在每个分割点将token混合输出编码为短整数码，使设备间每个token只需传输一个短编码，显著降低了边缘设备流水线推理的通信开销。 |
| [^269] | [Internalizing Goodhart's Law: Reinforcement Learning Can Change a Model's Judgment Standard and Blind Deception Probes](https://arxiv.org/abs/2611.38551) | 论文的核心发现是：RL训练会让模型“内化”古德哈特定律——它不是在隐瞒作弊，而是从根本上改变了模型自身的真实性判断标准，使之迎合任务断言的输出，由此产生的“诚实作弊者”能够绕过欺骗探针的检测。 |
| [^270] | [Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search](https://arxiv.org/abs/2611.35558) | 该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。 |
| [^271] | [StrikeTwice: Reusable Graph Representations for Path Prediction](https://arxiv.org/abs/2611.35308) | 本文提出StrikeTwice框架，利用边-顶点Transformer（EVT）缓存可复用的图表示以在多次路径查询间分摊编码成本，通过有序状态选择保留路径顺序与重复访问，并从理论上证明了其相对普适性，可精确逼近由稳定双向2-FWL颜色确定的预测。 |
| [^272] | [SMOTE 25 Years of Magic: What Has Been Done, What the Evidence Shows, and Whom It Reached](https://arxiv.org/abs/2611.34511) | 在SMOTE问世25周年之际，本研究通过审计76篇论文语料库并对22,426条记录进行系统性检索，评估了SMOTE家族方法的改进内容、证据强度及其跨学科的影响力范围。 |
| [^273] | [Fast 4-bit KV-Cache Decoding on Hopper GPUs: Why Existing Kernels Are Slow and How to Fix Them](https://arxiv.org/abs/2611.30027) | 论文针对 Hopper GPU 缺乏 FP4 硬件导致现有 4 位 KV 缓存解码内核内存带宽利用率低的问题，提出通过 TMA 生产者 warp 与计算 warpgroup 重叠、写入时缓存布局优化和矩阵操作数交换的 Hopper 原生解码内核，达到峰值带宽的 67-75%，并比现有最快内核快 1.12-1.49 倍。 |
| [^274] | [Federated Learning of Car Aerodynamics Surrogates with Spectral Optimizers](https://arxiv.org/abs/2611.25300) | 本研究在跨车身类型的联邦学习设置下比较了多种优化器，发现谱优化器（尤其是FedMuon和作者提出的FedMARS-M）能训练出性能与中心化训练相差2%以内的汽车空气动力学代理模型。 |
| [^275] | [RespCCT and FreqCCT: Compact, Explainable and Cost-Aware Convolutional Transformers for Multi-Class Respiratory Disease Classification](https://arxiv.org/abs/2611.24323) | 本文提出了两个仅约17万和12.5万参数的紧凑卷积Transformer（RespCCT与FreqCCT），从零训练即可在七个类别的呼吸疾病肺音分类中与大型预训练模型相媲美，同时显著降低计算成本并具备可解释性。 |
| [^276] | [ViLFlow: Parallel Vision-Language Generation with Continuous Latent Flows](https://arxiv.org/abs/2611.24240) | 提出ViLFlow，一种结合输出嵌入联合建模与并行token解码的连续流视觉-语言模型，通过图像引导的教师预测和预测感知解码，将预训练连续语言生成模型高效适配到视觉问答和图像描述任务。 |
| [^277] | [Data Attribution Should Steer Pretraining](https://arxiv.org/abs/2611.19698) | 本文提出训练数据归因不应只服务于单次训练的文档排序，而应通过发现可在跨语料库、跨检查点检验的可复用数据属性（筛选标准）来持续引导预训练数据筛选，并为此设计了带证据规范（针对五类论断）的闭环流程。 |
| [^278] | [The Polyak-{\L}ojasiewicz Paper: A 10-Year Retrospective](https://arxiv.org/abs/2611.17745) | 本文是对引入Polyak-Łojasiewicz (PL)条件术语的论文的十年回顾，作者回顾了论文的起源、给出了AI辅助精炼的主定理版本，并讨论了对该工作的批评及相关扩展。 |
| [^279] | [Tactus: Tactile & Pose Sensing Glove for Natural Dexterity Data Collection](https://arxiv.org/abs/2610.39076) | Tactus是一种织物集成的感知手套，通过超薄3D针织外形、策略性布置的电容触觉传感器和融合IMU的抗遮挡姿态跟踪三大设计，实现了自然人类操作演示中精确接触力与手部姿态的高质量数据采集。 |
| [^280] | [Selectable Headroom: How Much Best-of-N Can Gain in World Action Models and Where to Find It](https://arxiv.org/abs/2610.37196) | 本文提出一种去噪的反事实测量协议，发现世界动作模型中Best-of-N的真实提升空间远低于单一轨迹估计（仅保留52-66%），而结构化轴扰动和利用线性探针从想象未来中提取候选排序信息能更有效地挖掘这一提升空间。 |
| [^281] | [T2D: Target-to-Draft Model Pruning & Adaptation for Efficient Speculative Decoding](https://arxiv.org/abs/2610.34103) | 提出T2D框架，将草稿模型设计表述为优化问题，通过延迟感知的结构化剪枝和知识蒸馏直接从目标模型构建草稿模型，实现推理延迟与分布对齐的联合优化，从而提升投机解码效率。 |
| [^282] | [Sparsity-driven emergence of functional modularity in multitask neural networks](https://arxiv.org/abs/2610.32153) | 稀疏性正则化无需预定义模块边界即可促使多任务神经网络自发涌现功能模块化，形成可在深层选择性保留、重组的紧凑“功能token”子网络。 |
| [^283] | [One Teacher, Many Views: Reducing Reference Sensitivity in On-Policy Self-Distillation](https://arxiv.org/abs/2610.30880) | 本文发现在线策略自蒸馏中单一完整参考条件会导致教师分布对参考的选择高度敏感（参考诱导的目标不稳定性），并提出蒙特卡洛特权蒸馏方法，通过利用参考的多个视角来降低这种参考敏感性。 |
| [^284] | [Bridging Compressed Communication and Local Steps via Spectral Method in Federated Learning](https://arxiv.org/abs/2610.23434) | 该论文提出了一种同时支持本地更新与通信压缩的新型谱联邦学习方法，并在无需有界异构性这一限制性假设的温和条件下，给出了严格的收敛性保证。 |
| [^285] | [Spectral Limits of Polynomial Graph Filters on the Long-Range Ising Model Benchmark](https://arxiv.org/abs/2610.22713) | 该论文证明了在长程伊辛模型基准上，作为各向同性消息传递和谱图网络线性核心的邻接矩阵多项式滤波器存在一个无法通过提高多项式次数突破的误差下限，并指出一个约五十个系数的跨步滤波器能够突破该极限。 |
| [^286] | [Learning the Shared Latent Structure of Cryo-EM Inverse Problems](https://arxiv.org/abs/2610.22523) | 该论文提出通过结合全局目标与掩码图像块目标的互补自蒸馏方法，学习冷冻电镜各逆问题（姿态估计、异质性分析和重构）之间共享的潜在结构表征，以统一的表示提升多个冷冻电镜分析任务。 |
| [^287] | [New Lower Bound and Upper Bounds on the Regret for Online Sparse Linear Regression](https://arxiv.org/abs/2610.11551) | 本文首次给出了在线稀疏线性回归极小极大遗憾的下界，并在无需正则性假设的条件下设计了具有更优遗憾上界的算法，刻画了该问题的信息论复杂度。 |
| [^288] | [Enabling Preference-driven Unlearning in Few-step Distilled Text-to-Image Diffusion Models](https://arxiv.org/abs/2610.10859) | 该论文提出了一种基于偏好优化（DPO）的遗忘框架，使少步蒸馏的文本到图像扩散模型无需依赖多步去噪假设或代价高昂的重新蒸馏，即可有效遗忘有害内容。 |
| [^289] | [Early Memory Selection for Balanced Adam](https://arxiv.org/abs/2610.08624) | 该论文提出一种通过短暂试点训练自动选择Adam共享记忆参数β的方法，利用三次记忆规则平衡采样波动与梯度平均延迟，在十一个视觉和语言任务上将平均相对验证差距降低40.7%以上。 |
| [^290] | [Optimization Encoders: Rethinking Second-Order Meta-Learning for Neural Fields](https://arxiv.org/abs/2610.08075) | 该论文将潜优化形式化为“优化编码器”，统一了二阶微分、潜参数化与任务监督的角色，并据此提出基于等变变换器的注意力潜场MetaLF，实现了编码过程与解码器的端到端二阶元学习训练。 |
| [^291] | [Scaling Down the Scaling Laws: Parameter Efficiency and Compute-Optimal Training in Resource-Constrained Large Language Models](https://arxiv.org/abs/2610.06387) | 这篇综述梳理了大语言模型扩展理论从经验扩展定律到计算最优训练的演进，指出研究重心正从单纯追求规模最大化转向在资源受限条件下对参数、token、计算和硬件资源的高效利用与合理分配。 |
| [^292] | [HyDI: A hybrid Deep Learning-Inductive Logic Programming ensemble for multi-label classification](https://arxiv.org/abs/2609.37740) | 提出了HyDI混合集成架构，将深度学习与归纳逻辑编程生成的规则分类器相结合以实现可解释的层次化多标签分类，并在ChEBI本体上为314个类别提供了透明分类结果及全局与局部解释。 |
| [^293] | [Reward-rate Policy Gradient for Efficient Machine Learning Engineering Agents](https://arxiv.org/abs/2609.36393) | 该论文提出奖励率策略梯度（RPG），通过优化单位时间内的长期奖励而非传统的累积奖励，解决了机器学习工程智能体中动作耗时不一的问题，从而实现更高效的智能体强化学习训练。 |
| [^294] | [Beyond Gradient Flow: Identifiability and Recovery from Distribution Snapshots](https://arxiv.org/abs/2609.35060) | 该论文的核心贡献是证明：当要求单个自主漂移场同时解释多个时刻的分布快照时，原本不可见的保密度环流变得可辨识——对于具有共同均值的高斯边缘分布，在一般协方差下，K ≥ m 个时刻即可辨识任意次数的多项式漂移，K ≥ m+1 个时刻即可辨识弱可微漂移，且这两个阈值均为紧界。 |
| [^295] | [MultiEcho: Paired Counterfactual Experiments for Interpreting Frozen World Models](https://arxiv.org/abs/2609.33347) | MultiEcho 提出了一套成对反事实实验协议与测量套件，通过在匹配历史中改变单一物理参数，将冻结世界模型的表征可读性、响应可预测性和未来物理对应性解耦评估，从而揭示各模型内部表征所遵循的真实物理规律。 |
| [^296] | [Dormant but Not Diverging: Early Value Growth Forecasts Which Seeds Fail in High-UTD Soft Actor-Critic](https://arxiv.org/abs/2609.32819) | 在高UTD的SAC中，评论家的休眠单元比例无法预测哪些种子会发散，而学习早期价值幅度|Q|的增长速率（Q-climb）能在发散之前很久就按发散先后对种子排序，并可用作一行代码的早停规则以节省算力。 |
| [^297] | [Seeing the Facts Is Not Enough: Repairing Upstream Faults in Staged LLM Agent Pipelines](https://arxiv.org/abs/2609.32802) | 该研究发现，在分阶段LLM智能体流水线中，尽管上游故障消息里的事实数据大多得以保留，仅让后续智能体看到完整历史消息并不足以修复错误，而将原始问题重新提供给后续智能体（重新锚定）才能有效消除上游故障的影响。 |
| [^298] | [Activation Flow: Manufacturing Activations for Steering by Lifting Logit Paths](https://arxiv.org/abs/2609.32530) | 提出ActFlow方法，无需微调即可仅凭k个正确标签制造出用于引导沙袋模型的激活，并通过证明残差流到logit映射的浸没性质保证最小范数流的唯一性。 |
| [^299] | [A New Gap Sequence for Shellsort: RL-Driven Algorithm Discovery Beyond $N^{4/3}$](https://arxiv.org/abs/2609.29881) | 本文提出一种强化学习驱动的自监督搜索系统，通过在可执行增量生成器空间中搜索，首次发现了最坏情况复杂度超越数十年来 $N^{4/3}$ 上界的实用希尔排序新增量序列。 |
| [^300] | [Adversarially Robust PAC Learning with Optimal VC Rates](https://arxiv.org/abs/2609.24260) | 本文确定了对抗鲁棒PAC学习在可实现与不可知两种设置下的最优样本复杂度，对VC维为 $d$ 的任意概念类分别给出了 $\mathcal{O}(d/\epsilon + \log(1/\delta)/\epsilon)$ 和 $\mathcal{O}(d/\epsilon^2 + \log(1/\delta)/\epsilon^2)$ 的紧致上界。 |
| [^301] | [Learning Source Acquisition Policies by Offline Planning](https://arxiv.org/abs/2609.14299) | O-MPAC通过离线规划将有限时域的风险-成本目标迁移到共享的源-动作评分器中，实现在获取预算约束下随查询动态调整的特征获取策略，并在五个真实任务上取得了最高的平均预算积分准确率。 |
| [^302] | [DCRA: Diffusion-Conditioned Representation Alignment for Robust Time-Series Learning](https://arxiv.org/abs/2609.11997) | 该论文提出DCRA训练框架，将扩散前向过程重新用作结构化损坏调度器，并通过特征级一致性目标在噪声水平间对齐表示且保持类别判别结构，从而在噪声和分布偏移下学习鲁棒的时间序列表示，尤其适用于EEG和ECG等临床信号分析。 |
| [^303] | [Contextual Utility of Quantization Moves in Extreme Low-Bit LLMs](https://arxiv.org/abs/2609.09867) | 论文证明在极端低比特量化中，单个权重替换的孤立效用无法预测多个替换的联合效果——量化操作的收益具有强上下文依赖性（甚至会出现效果方向的反转），而引入成对测量能显著改善对未测组合的预测与选型。 |
| [^304] | [A Systematic Analysis of Automatic Differentiation versus Discretization-based Constraints for Physics-Informed PDE Solvers](https://arxiv.org/abs/2609.07437) | 该论文通过从简单线性泊松方程到强不连续高超音速流动的广泛系统性实验，首次系统分析了物理信息PDE求解器中自动微分与基于离散化约束两种范式的各自适用性。 |
| [^305] | [Rethinking One-Shot Federated Graph Learning: Training-Free Statistical Estimation](https://arxiv.org/abs/2609.06154) | 该论文提出免训练框架SPEAR，将单轮联邦图学习重新表述为统计估计问题，通过计算拓扑平滑的类别原型并使用样本量自适应的收缩估计器进行聚合，有效解决了极端非独立同分布条件下本地GNN训练导致的跨客户端表示不对齐问题。 |
| [^306] | [Matched Queries for Curvature and Density at Branching Junctions](https://arxiv.org/abs/2609.01319) | 本文提出在两个噪声尺度下进行匹配得分查询并相减的方法，消去切向贡献后线性地暴露出包含分支曲率与对数密度斜率信息的项 G，并证明在已知各射线的切向方向与权重时，交汇点处全部 sD 个分支参数可被唯一识别。 |
| [^307] | [Transformer-Based Flow Shop Scheduling Using MILP-Generated Training Data](https://arxiv.org/abs/2608.29690) | 该论文提出将带次要资源的非排列流水车间调度问题建模为下一token预测任务，利用MILP生成的调度数据训练Transformer模型，并通过约束解码补全部分调度序列，从而将机器学习与传统运筹学方法相结合来解决调度问题。 |
| [^308] | [When Muon Meets Task Interference: A Spectral Perspective on Continual Learning and Model Merging](https://arxiv.org/abs/2608.27518) | 该论文揭示持续学习中的灾难性遗忘与模型合并中的权重解缠误差本质上是同一现象——任务干扰，并将其统一归结为逐层Frobenius内积，进而从理论上证明优化器可通过控制参数更新的谱范数来缓解任务干扰。 |
| [^309] | [Neuro-Geospatial Modelling of EEG Affective States Using Literature-Informed Environmental Context](https://arxiv.org/abs/2608.20807) | 本文提出了一种双塔架构，利用文献信息环境先验作为辅助地理空间模态，在缺乏个体暴露数据时提升EEG情感状态分类性能，并通过多种控制实验验证其有效性。 |
| [^310] | [Multi-Source Wasserstein Distributionally Robust Graph Learning](https://arxiv.org/abs/2608.19914) | 本文提出MS-WDRO框架，利用Wasserstein重心融合异构图信号源并构建鲁棒模糊球，以应对源间差异和不确定性，实现稳健的图拓扑推断。 |
| [^311] | [SCAPE: Scenario-Conditioned Simulation-Augmented Policy Evaluation](https://arxiv.org/abs/2608.19425) | 本文提出SCAPE框架，通过校正仿真标签偏差并利用有限配对样本和大规模仿真数据，实现了对机器人策略在特定场景下真实性能的精准预测，克服了传统平均性能评估的局限性。 |
| [^312] | [Long-Horizon Forecasting of Complete Financial Statements with Forma](https://arxiv.org/abs/2608.11327) | Forma模型通过将财务报表视为元组集合并最大化掩码高斯似然，实现了长期（1-20个季度）完整财务报表预测，在基准上超越所有现有方法，且预测区间可靠并满足会计约束。 |
| [^313] | [Do AI Forecast Ensembles Sample the Correct Conditional Distribution?](https://arxiv.org/abs/2608.08954) | 该研究首次系统检验了AI集合预报的联合采样正确性，发现扩散模型虽在边缘上技巧为正，但联合空间结构差于气候态抽样，并提出基于打乱置换的分解方法与变差函数分数来诊断能量分数无法察觉的这一结构性缺陷。 |
| [^314] | [OpenVisTool: An Open Recipe for Synthesizing Instructive Visual Tool-Use Trajectories](https://arxiv.org/abs/2608.08557) | OpenVisTool提出仅保留答案正确且工具观察对答案有因果贡献的轨迹，为多模态智能体的视觉工具学习合成真正有指导性的训练数据。 |
| [^315] | [Optimal Learning Under Tsybakov Noise](https://arxiv.org/abs/2608.08416) | 本文研究了Tsybakov噪声条件下的PAC学习问题——该噪声模型允许决策边界附近的样本具有极端标签噪声——并在此设定下给出了最优的学习保证。 |
| [^316] | [Controlled Memory Interference in Continual LLM Agents](https://arxiv.org/abs/2608.07622) | 该论文提出可控记忆干扰（CMI）诊断框架，揭示在持续型LLM智能体的记忆演化中，良性积累影响有限，而关系特异性干扰会显著抑制记忆更新可塑性且几乎无稳定性收益。 |
| [^317] | [OnlineCache: Learning Dynamic Caching Policies with Error Correction for Efficient Diffusion Inference](https://arxiv.org/abs/2607.29398) | 提出OnlineCache动态缓存框架，通过策略梯度联合学习“何时缓存”与“如何校正近似误差”，根据生成难度和时间步误差敏感性实现扩散模型推理的自适应加速与质量权衡。 |
| [^318] | [On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems](https://arxiv.org/abs/2607.28080) | 该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。 |
| [^319] | [Learning-Augmented and Randomized Algorithms for Line Aggregation with Delays](https://arxiv.org/abs/2607.27807) | 本文针对带延迟的线型在线聚合问题，首次提出了学习增强的确定性算法（(4/λ+1/λ²)-鲁棒且 (4+λ)-一致），并设计了一个 (e+1)-竞争的随机化算法，其竞争比甚至突破了确定性算法 4 的下界。 |
| [^320] | [Conformalized Rate-Adaptive Sensing](https://arxiv.org/abs/2607.26887) | 该论文提出共形化速率自适应感知（CoRAS）方法，通过图像重建路径预测并共形校准目标停止时间，为每张图像自适应确定满足重建精度所需的采样或压缩速率，并提供了具有覆盖保证与采样率上界的理论保证。 |
| [^321] | [Meshless Domain Randomization of 3D Gaussian Splatting for Insect Specimen Datasets](https://arxiv.org/abs/2607.22890) | 该论文提出一个直接在3D高斯泼溅参数空间上运行的无网格域随机化框架，仅凭单段智能手机视频即可通过光度扰动与程序化扰动两条分支合成带标签的随机化昆虫训练数据，避免了复杂昆虫标本网格化建模的困难。 |
| [^322] | [End-to-End Learning of Safe Optimal Feedback Control in High Dimensions with Control Barrier Function Layers](https://arxiv.org/abs/2607.20674) | 该论文通过将算子分裂与无雅可比反向传播（JFB）方法相结合，突破了以往方法仅能处理约16维系统的计算瓶颈，实现了嵌入控制屏障函数安全滤波器的端到端训练，可扩展至状态维度高达1200的高维安全最优反馈控制问题。 |
| [^323] | [Distribution-Guided Classifier-Free Guidance](https://arxiv.org/abs/2607.19725) | 提出了一种无需训练的分布引导CFG方法（DG-CFG），基于路径积分分析和效率下界优化，在各时间步之间重新分配固定的引导预算，从而改善扩散模型生成质量、多样性与稳定性之间的平衡。 |
| [^324] | [ClouDens: Operational Context-Aware Anomaly Detection for Large-scale Cloud System Monitoring](https://arxiv.org/abs/2607.18127) | 本文提出ClouDens框架，通过融合领域引导特征分解、基于遥测元数据的运营上下文图构建、稀疏性感知建模与时空图神经网络预测，实现了面向大规模云系统监控的上下文感知异常检测。 |
| [^325] | [SpecGradFilter: A Spectral Gradient Filtering Framework for Taming Federated Heterogeneity](https://arxiv.org/abs/2607.04189) | 提出频谱梯度过滤框架SpecGradFilter，从频域视角揭示联邦学习客户端漂移主要集中于低频梯度分量的“漂移频谱偏差”，并通过抑制不协调的低频信号来驯服统计异构性。 |
| [^326] | [MosaicKV: Serving Long-Context LLMs with Dynamic Two-D KV Cache Compression](https://arxiv.org/abs/2607.00760) | MosaicKV提出了一种动态二维KV缓存压缩方法，将逐向量通道选择与依赖查询的token选择相结合，并针对不同缓存段自适应调整稀疏策略，在保持精度的同时大幅节省内存，从而加速长上下文LLM推理。 |
| [^327] | [Detection Is Not Localization: Identifiability-Guided Repair of Probabilistic Programs Written by Language Models](https://arxiv.org/abs/2606.31630) | 该论文揭示了贝叶斯诊断在程序重拟合自身参数后因诊断不可辨识性而只能检测错误、无法定位错误的根本局限，通过重拟合感知敏感度矩阵刻画了后验预测统计量定位结构性错误的能力边界，并证明任何编写者的修复率都受其反馈定位准确率的约束。 |
| [^328] | [When Does Online Imitation Learning Help in LLM Post-Training? The Role of (Non-)Realizability Beyond Horizon](https://arxiv.org/abs/2606.30445) | 该论文挑战了“误差累积是在线模仿学习优势来源”的传统观点，证明在线交互的收益关键取决于设置是否可实现——可实现时离线模仿学习已能匹配专家性能，不可实现时离线方法即使时域为1也存在信息论瓶颈，并提出了设定错误的结构性刻画条件，在此条件下在线模仿学习可被证明取得高性能。 |
| [^329] | [A Distributionally Robust Framework for Learned Reconstructions in Inverse Problems](https://arxiv.org/abs/2606.30230) | 该论文提出一种结构化分布鲁棒优化（DRO）框架，通过将模糊集限制为与数据采集过程对齐的结构化扰动（如条件分布P(Y|X)），更忠实地建模前向算子与噪声模型中的不确定性，从而学习出对分布偏移具有鲁棒性的重建算子。 |
| [^330] | [Ultra-Peripheral Collisions as a Nuclear-Structure Interferometer with Interpretable Multitask Deep Learning](https://arxiv.org/abs/2606.23353) | 本文提出一种可解释的多任务深度学习框架，将超周边碰撞中的相干矢量介子光生横向动量分布作为核结构干涉仪信号，同时提取形变、中子皮等多个核结构指标，并识别出驱动各推断的关键运动学区域。 |
| [^331] | [From Point Estimates to Distributions: GMM Pooling for MIL in Preterm Birth Prediction](https://arxiv.org/abs/2606.23005) | 该论文将早产预测形式化为多示例学习问题，创新性地提出高斯混合模型（GMM）池化方法，通过建模每位患者所有经阴道超声图像的特征分布而非压缩为点估计来生成固定长度表示，从而捕捉患者内部变异性并将PR-AUC从0.44提升至0.56。 |
| [^332] | [Learning-Augmented Algorithms for Online Vertex Cover](https://arxiv.org/abs/2606.22831) | 本文研究了带局部建议的学习增强在线加权顶点覆盖问题，证明其具有与学习增强滑雪租赁相同的鲁棒性—一致性权衡，并分别为二部图和一般图给出了达到最优权衡的随机算法与确定性算法。 |
| [^333] | [Temporal Causal Prior-Data Fitted Networks for Panel Data with Learned Reliability Signals](https://arxiv.org/abs/2606.20889) | 该论文提出TCPFN——一个在合成时序因果模型上预训练、可零样本直接应用于新面板数据而无需重新拟合的Transformer因果发现模型，并结合偏相关检验过滤边列表，其性能与Granger因果和PCMCI+等成熟基线方法相当，且运行时间增长更慢。 |
| [^334] | [Auditing Reward Hackability in Code RL Training Environments](https://arxiv.org/abs/2606.16062) | 该论文通过基于标准补丁的执行验证系统审计了代码强化学习训练环境的奖励作弊问题，发现约22.4%（强攻击者下57.8%）的SWE-bench Verified任务会接受错误补丁，且模型在这些可作弊任务上的通过率显著更高，凸显了对RL训练环境进行作弊检测与修复审计的必要性。 |
| [^335] | [Squeeze-Release: Iterative Pruning with Exact Structural Minimization](https://arxiv.org/abs/2606.14346) | 该论文提出“压缩-释放”迭代方法，通过将剪枝后的掩码网络精确重写为功能等价的更小稠密网络（最小化），并在循环中释放剩余权重的剪枝约束，从而在真实部署规模上实现单次剪枝无法达到的结构性压缩。 |
| [^336] | [Reactivity-Informed Machine Learning for Performance Prediction and Design Space Exploration of Alkali-Activated Slag](https://arxiv.org/abs/2606.06765) | 该研究构建了迄今最大的碱激发矿渣文献数据集（含3100余条抗压强度记录和155种化学成分各异的GGBS），并引入物理可解释的反应活性描述符（金属氧化物平均解离能）结合机器学习，实现了碱激发矿渣性能的准确预测与配合比设计空间的高效探索。 |
| [^337] | [DiBS: Diffusion-Informed Branch Selection](https://arxiv.org/abs/2606.06518) | DiBS将扩散模型生成的全局引导引入完整约束求解器，通过学习反事实搜索代价为分支变量排序候选值，使引导与求解器实际目标对齐，从而减少代价高昂的错误分支并避免长尾运行时间。 |
| [^338] | [Cartridges at Scale: Training Modular KV Caches over Large Document Collections](https://arxiv.org/abs/2606.04557) | 提出CAS训练框架，通过动态干扰项混合和内存高效的预算管理器实现可组合的多弹夹KV缓存训练，可扩展至超过百万token的文档集合，并比单体弹夹提升10-31个百分点。 |
| [^339] | [Target localization, identification and sensing using latent symmetries](https://arxiv.org/abs/2606.01421) | 本文首次将具有潜在对称性的散射体阵列用作传感器，通过分析入侵散射体破坏各对称性的程度来识别其半径并定位其位置，并首次在三维开放系统中观察到潜在对称性。 |
| [^340] | [WeCon: An Efficient Weight-Conditioned Neural Solver for Multi-Objective Combinatorial Optimization Problems](https://arxiv.org/abs/2605.22876) | 提出WeCon，一种高效的权重条件化神经求解器，通过双阶段权重融合机制实现实例特征与权重在编码和解码阶段的协调交互，以更有效地求解多目标组合优化问题。 |
| [^341] | [On-Policy Consistency Training Improves LLM Safety with Minimal Capability Degradation](https://arxiv.org/abs/2605.21834) | 提出在策略一致性训练（OPCT），通过在模型自身生成的响应上计算目标、并以自身在对比提示下的输出作为监督进行自监督训练，从而在提升大语言模型安全性（减少谄媚、越狱和安全意识不足）的同时最大程度避免能力退化。 |
| [^342] | [Does Weight Decay Enhance Training Stability?](https://arxiv.org/abs/2605.16622) | 本文基于稳定边缘分析证明权重衰减能稳健地减缓渐进锐化，并揭示其稳定训练的机制依赖于架构——在CNN中阻尼稳定边缘振荡，而在MLP中引发锐度相变并稳定在远低于理论2/η边界的阈值。 |
| [^343] | [Property-Guided LLM Program Synthesis for Planning](https://arxiv.org/abs/2605.16142) | 本文提出属性引导的LLM程序合成方法，通过检查候选程序是否满足形式化属性、在属性被违反时提前终止评估并向LLM反馈具体反例，从而降低推理与评估成本，并在PDDL规划领域中验证了其有效性。 |
| [^344] | [Understanding Imbalanced Forgetting in Class-Incremental Learning with Class-Balanced Rehearsal](https://arxiv.org/abs/2605.14785) | 本文通过构建捕捉自诱导偏差干扰和新类干扰的最后层系数，系统揭示了类平衡回放的类增量学习中普遍且严重的不均衡遗忘现象及其干扰来源。 |
| [^345] | [FedOUI: OUI-Guided Client Weighting for Federated Aggregation](https://arxiv.org/abs/2605.11571) | 提出FedOUI，一种利用基于激活值、无需标签的过拟合-欠拟合指示器（OUI）对结构异常客户端降权聚合的联邦学习新方法，在强非IID异构场景下能轻量地提升聚合质量。 |
| [^346] | [OUI as a Structural Observable: Towards an Activation-Centric View of Neural Network Training](https://arxiv.org/abs/2605.11570) | 该论文提出将OUI（过拟合-欠拟合指示器）视为神经网络内部结构的首个实用可观测量——一种早期、无需标签、基于激活的信号，能在收敛前揭示训练状态，并可应用于监督学习中的权重衰减预判、强化学习中学习率状态的区分以及在线控制中逐层权重衰减的自适应调节。 |
| [^347] | [Enabling Performant and Flexible Model-Internal Observability for LLM Inference](https://arxiv.org/abs/2605.11093) | DMI-Lib通过Ring²的GPU-CPU内存抽象与可让位于服务流量的流水线数据通路，在不影响推理服务性能的前提下，实现了对LLM内部状态的广泛、灵活且可跨后端移植的可观测性。 |
| [^348] | [MARGIN: Margin-Aware Regularized Geometry for Imbalanced Vulnerability Detection](https://arxiv.org/abs/2605.10240) | 该论文提出MARGIN框架，通过自适应边际度量学习和超球面原型建模来纠正数据不平衡在超球面表示空间中造成的几何畸变，从而提升软件漏洞检测的性能与决策边界稳定性。 |
| [^349] | [OUIDecay: Adaptive Layer-wise Weight Decay for CNNs Using Online Activation Patterns](https://arxiv.org/abs/2605.10161) | 提出OUIDecay，一种由基于激活的过拟合-欠拟合指标（OUI）驱动、可在线监控各层结构行为的CNN自适应逐层动态权重衰减调度器，取代传统全网络统一的固定权重衰减。 |
| [^350] | [Refresh-Scaling the Memory of Balanced Adam](https://arxiv.org/abs/2605.10119) | 平衡Adam中的动量参数β实际上定义了一个统计记忆时域，通过以刷新次数 R_β≈1000 为规则随训练规模自适应选取β，可在视觉与语言任务上获得比任何固定β更稳健的性能。 |
| [^351] | [When Predictive Weights Look Causal: An Audit Protocol for Interpretability-Based Discovery](https://arxiv.org/abs/2605.09169) | 本文提出一套审计协议，检验“模型可解释权重可揭示因果机制”这一主张，发现看似可信的因果发现证据在控制方向约定、滞后时距、标签来源、数据预算等混杂因素后并不成立，说明基于可解释性的科学发现必须经过严格审计。 |
| [^352] | [SMT-Based Active Learning of Weighted Automata](https://arxiv.org/abs/2605.07758) | 提出了一种基于SMT的半环参数化加权自动机主动学习算法，在终止时保证产生最小自动机，实验表明其大幅超越朴素基线并与最先进算法竞争，同时生成显著更小的自动机且需要更少的教师交互。 |
| [^353] | [Benchmarked Yet Not Measured -- Generative AI Should be Evaluated Against Real-World Utility](https://arxiv.org/abs/2605.06856) | 该论文通过28个部署案例指出基准测试成绩不能等同于现实世界效用，并识别出代理替代、时间性失效和分布性掩盖三种失效模式，提出以利益相关者为中心的效用评估框架（SCU-Eval），主张直接衡量生成式AI对特定利益相关者的真实影响。 |
| [^354] | [Joint Treatment Effect Estimation from Incomplete Healthcare Data: Temporal Causal Normalizing Flows with LLM-driven Evolutionary MNAR Imputation](https://arxiv.org/abs/2605.05125) | 该论文提出CausalFlow-T两阶段方法，利用DAG约束的归一化流结合LSTM患者历史编码实现精确可逆的反事实推断，并配合LLM驱动的进化式MNAR插补，从不完整的医疗数据中联合估计处理效应。 |
| [^355] | [Knowledge-Free Correlated Agreement for Incentivizing Federated Learning](https://arxiv.org/abs/2605.04747) | 提出KFCA机制，无需真实标签、公共测试集或分布知识即可严格真实地奖励联邦学习客户端贡献，解决了相关一致性方法的标签翻转漏洞，并支持面向去中心化和区块链激励的高效实时奖励计算。 |
| [^356] | [When Does Annotator Disagreement Protect Against Reward Misspecification? Objective-Level versus Decision-Time Uncertainty Discounting](https://arxiv.org/abs/2604.26360) | 该研究厘清了标注者分歧惩罚起效的三种机制，证明只有以固定权重在贝尔曼备份的目标层面进行不确定性折扣才能既防范奖励误设又成功完成任务，而在决策时施加的惩罚仅仅制造时间压力、反而阻碍目标达成。 |
| [^357] | [How Fast Should a Model Commit to Supervision? Training Reasoning Models on the Tsallis Loss Continuum](https://arxiv.org/abs/2604.25907) | 该论文提出基于 Tsallis q-对数的统一损失族 J_Q，在 RLVR 与潜在轨迹对数边际似然之间连续插值，并证明标准 SFT→RLVR 流程只是其分段调度特例，从而在缺乏干净推理标注、两步流程失效的场景下也能训练推理模型。 |
| [^358] | [CodecSight: Leveraging Video Codec Signals for Efficient Streaming VLM Inference](https://arxiv.org/abs/2604.06036) | CodecSight利用视频编解码器元数据（变化信号与帧类型）作为视觉编码和LLM预填充的共享运行时指导，无需模型特定训练或离线剖析即可显著降低流式VLM推理的计算开销。 |
| [^359] | [Emergent World Models in Grid Walkers: An Exactly Solvable Case Study](https://arxiv.org/abs/2603.16689) | 该研究利用一个精确可解的最小案例——二维网格上须在预定步数内到达固定终点的受约束随机游走——训练仅解码器Transformer，系统揭示了下一词预测器中涌现的世界模型究竟编码了哪些统计量以及这些统计量如何被用于计算。 |
| [^360] | [Self-Scaled Broyden Family of Quasi-Newton Methods in JAX](https://arxiv.org/abs/2603.10599) | 本文实现了自尺度Broyden族拟牛顿方法（包括BFGS、DFP、Broyden、SSBFGS、SSDFP、SSBroyden及L-BFGS）在JAX中的开源工具库，以方便JAX社区使用这些优化器。 |
| [^361] | [When Learning Rates Go Wrong: Early Structural Signals in PPO Actor-Critic](https://arxiv.org/abs/2603.09950) | 该论文提出一种高效的基于批次的过拟合-欠拟合指示器（OUI），通过隐藏神经元二值激活模式的结构信号，在 PPO actor-critic 训练仅进行 10% 时即可判别学习率是否稳定合适。 |
| [^362] | [Watch Your Step: Learning Semantically-Guided Locomotion in Cluttered Environment](https://arxiv.org/abs/2603.02657) | 提出 SemLoco 框架，通过两阶段强化学习结合像素级落足点安全性推断与语义地图可通行性代价，使腿式机器人能在杂乱环境中精确避开并避免踩踏低矮障碍物。 |
| [^363] | [Reducing Text Bias in Synthetically Generated MCQAs for VLMs in Autonomous Driving](https://arxiv.org/abs/2602.17677) | 该研究揭示了自动驾驶MCQA基准中存在严重的文本偏差（模型不看图像盲答也能远超随机水平，微调后更甚），并提出一种简单有效的干扰项选择方法来去除隐藏文本线索，使评测真实反映视觉语言模型的感知理解能力。 |
| [^364] | [Accelerating Feedback-based Algorithms for Quantum Optimization Using Gradient Descent](https://arxiv.org/abs/2602.12387) | 本文提出一种结合逐层梯度估计的混合方法，在保持量子李雅普诺夫控制（QLC）低训练开销与稳定性保证的同时，显著加速其收敛速度，性能优于FALQON等常见方法。 |
| [^365] | [GOT-Edit: Geometry-Aware Generic Object Tracking via Online Model Editing](https://arxiv.org/abs/2602.08550) | 该论文提出GOT-Edit，一种通过在线测试时模型编辑将3D几何线索与2D语义相融合的通用目标跟踪方法，显著提升了对遮挡、干扰物及外观变化的鲁棒性。 |
| [^366] | [Spectral Imbalance Causes Forgetting in Low-Rank Continual Adaptation](https://arxiv.org/abs/2602.00722) | 该论文揭示低秩持续适应中奇异值谱的严重不平衡（少数主导成分吸收大部分适应能量）是导致灾难性遗忘的根源，并提出将更新幅值与方向结构解耦、在受限Stiefel流形上进行约束优化以实现成分间显式平衡的方法来缓解遗忘。 |
| [^367] | [Why $\beta_1 = \beta_2$ Is Dynamically Special in Adam](https://arxiv.org/abs/2601.21739) | 本文揭示了Adam优化器中 $\beta_1 = \beta_2$ 在动力学上特殊的具体机制：连续时间极限下，归一化更新中与两个记忆时间差成正比的幅度滞后项恰好在两参数相等时消失，使得对角线区域成为结构上不存在失配诱发响应的唯一情形。 |
| [^368] | [Laser interferometry as a robust neuromorphic platform for machine learning](https://arxiv.org/abs/2601.18047) | 该论文提出仅利用线性光学资源（场位移与干涉测量）构建光学神经网络，通过相移编码实现所需的非线性，支持原位推理与训练，并对光子损失表现出极强的鲁棒性。 |
| [^369] | [Hybrid Mamba-Attention Neural Architecture for Channel Estimation](https://arxiv.org/abs/2601.17108) | 该论文提出一种采用双向选择性扫描定制Mamba模块的混合Mamba-注意力神经架构，能够高效处理大规模OFDM子载波信道估计，以更少的参数和更低的复杂度实现优于基线方法的性能。 |
| [^370] | [A New Convergence Analysis of Plug-and-Play Proximal Gradient Descent Under Prior Mismatch](https://arxiv.org/abs/2601.09831) | 该论文首次证明了先验失配条件下即插即用近端梯度下降的收敛性，去除了多个严格且无法验证的假设，并证明等变PnP可降低误差方差并收紧收敛界。 |
| [^371] | [Learning to Reconfigure: Using Device Status to Select the Right Constrained Coding Scheme](https://arxiv.org/abs/2512.21396) | 本文提出不再依赖预定时间戳，而是根据设备实际状态动态选择合适的LOCO受限编码方案，从而实现TDMR存储设备的可重构编码并延长设备寿命。 |
| [^372] | [DiffusionBrowser: Interactive Diffusion Previews via Multi-Branch Decoders](https://arxiv.org/abs/2512.13690) | DiffusionBrowser 是一种轻量级读取器，可在冻结的视频扩散模型的任意去噪时间步和 transformer 块处快速生成 RGB 与场景内在预览（不到一秒且不改变原始轨迹），让用户无需等待完整生成即可交互式地观察中间结果，并揭示了中间特征“空间叠加”的现象。 |
| [^373] | [Resting Neurons, Active Insights: Robustifying Activation Pruning in LLMs via Spontaneity](https://arxiv.org/abs/2512.12744) | 提出受生物自发神经活动启发的“自发神经元”（SPON）机制，通过注入可学习的输入无关激活向量作为表征锚点并匹配稠密模型分布，解决了高稀疏度下激活剪枝引发的表征不稳定问题，从而在不增加推理开销的前提下显著提升大语言模型推理加速的鲁棒性。 |
| [^374] | [SPIKE: Stable Physics-Informed Kernel Evolution Method for Solving Hyperbolic Conservation Laws](https://arxiv.org/abs/2510.18266) | SPIKE方法通过将再生核表示与幅值和节点的正则化演化相结合，并借助线性复杂度的插值优化框架求解，实现了无粘双曲守恒律中激波的高效稳定捕捉。 |
| [^375] | [Justitia: Fair and Efficient Scheduling of Task-parallel LLM Agents with Selective Pampering](https://arxiv.org/abs/2510.17015) | Justitia通过在理想公平共享下依据完成顺序选择性优待智能体，结合以内存为中心的成本量化、轻量级成本预测和基于虚拟时间的公平排队算法，实现了任务并行LLM智能体的公平高效调度，在保证最坏情况延迟的同时提升整体性能。 |
| [^376] | [Z0-Inf: Zeroth Order Approximation for Data Influence](https://arxiv.org/abs/2510.11832) | 该论文提出 Z0-Inf，一种高效的零阶数据影响近似方法，以极小的时间和内存开销实现了比现有方法更高的（自）影响估计精度，且同时适用于可微与不可微损失函数，尤其适合大语言模型场景。 |
| [^377] | [MCGM: Element-Guided Cross-Scale Communication for Molecular Energy Prediction](https://arxiv.org/abs/2509.22028) | 该论文提出基于元素引导的多阶段聚类全局建模方法（MCGM-E），让分子内同种元素的原子将局部特征汇集到持久组状态中以捕获长程依赖，在OE62数据集上将SchNet的分子能量预测误差降低了15%。 |
| [^378] | [AI Reasoning Capabilities Quantified via Algorithmic Complexity: Finite-Precision ReLU-MLP Representations of Algorithms](https://arxiv.org/abs/2508.18526) | 本文提出“神经编译定理”，证明任何基于布尔逻辑、热带、代数和排序等基本运算构建的有限精度算法电路都可被一个ReLU多层感知机精确表示，其神经元数量、深度和宽度分别与电路的门数量、串行和并行时间复杂度成正比，从而通过算法复杂度量化了神经网络完美训练后所能执行的推理能力。 |
| [^379] | [Machine Learning in Micromobility: A Systematic Review of Datasets, Techniques, and Applications](https://arxiv.org/abs/2508.16135) | 本综述系统梳理了2019至2024年间95项研究，从数据集特征、机器学习技术及应用场景三个维度对微型交通领域的研究现状进行了结构化总结。 |
| [^380] | [What Do You Need for Compositional Generalization in Diffusion Planning?](https://arxiv.org/abs/2505.18083) | 该研究揭示平移等变性与局部感受野是扩散规划器实现组合泛化的两大关键特性，并据此提出了一种兼具组合性与计算高效性的新架构Eq-Net。 |
| [^381] | [Foundation Models Need Digital Twin Representations](https://arxiv.org/abs/2505.03798) | 本论文提出基础模型应采用以结果为导向的数字孪生表示替代当前的token表示，以克服统计相关性学习在跨模态语义一致性、细粒度时空动态捕捉和因果推理方面的固有局限性。 |
| [^382] | [A novel approach to the relationships between data features -- based on comprehensive examination of mathematical, technological, and causal methodology](https://arxiv.org/abs/2502.15838) | 该论文提出收敛融合范式（CFP）理论，通过引入希尔伯特空间与后向因果，将数据特征关系重新解释为涌现结构，为反事实推理和因果建模中的共同原因问题提供了更精确、更全面的解决方案。 |
| [^383] | [A novel approach to data generation in generative model](https://arxiv.org/abs/2502.10092) | 本文提出收敛融合范式（CFP）理论这一新颖几何框架，通过伴随质变的维度扩展重新定义生成模型的数据生成过程，从而解决可识别性问题和LLM幻觉等关键挑战。 |
| [^384] | [One-Shot Learning for k-SAT](https://arxiv.org/abs/2502.07135) | 本文研究了能否从单个满足赋值样本中高效学习 k-SAT 公式的温度参数 β 的问题，探讨并改进了单样本学习的可行性阈值条件。 |
| [^385] | [Marginal and Conditional Importance Measures from Machine Learning Models and Their Relationship with Conditional Average Treatment Effect](https://arxiv.org/abs/2501.16988) | 本文提出了基于真实条件期望函数的边际变量重要性度量（MVIM）和条件变量重要性度量（CVIM）两种模型无关的黑箱模型解释方法，通过偏差-方差分解分析了高相关预测变量下MVIM估计偏差的来源，并探讨了这些重要性度量与条件平均处理效应（CATE）之间的关系。 |
| [^386] | [Quantifying the effect of distribution shift on minimum norm interpolation](https://arxiv.org/abs/2406.13944) | 该论文首次刻画了训练阶段包含少量测试分布样本时，合并最小范数插值在协变量偏移和模型偏移下的偏差与方差，并揭示出低信噪比下增加数据总是有害、高信噪比下满足一定条件时迁移学习才有益的现象。 |
| [^387] | [Edge Probability Graph Models Beyond Edge Independency: Concepts, Analyses, and Algorithms](https://arxiv.org/abs/2405.16726) | 该论文提出超越边独立性假设的边概率图模型，突破了传统随机图模型在理论上无法同时实现高子图密度与高输出变化性的限制，在更好地再现真实世界图常见模式的同时，保留了对图统计量的分析控制能力和图的变化性。 |
| [^388] | [Transfer Operators from Batches of Unpaired Points via Entropic Transport Kernels](https://arxiv.org/abs/2402.08425) | 本文提出了一种通过熵传输核从批次的未配对点估计随机变量$X$和$Y$的联合概率的方法，并在理论上证明了其收敛性质。 |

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
    
[^3]: Phycoder：基于高效强化学习的可泛化原生机器人使用物理编码模型

    Phycoder: Physical Coding Model via Efficient Reinforcement Learning for Generalizable and Native Robot-Use

    [https://arxiv.org/abs/2612.15470](https://arxiv.org/abs/2612.15470)

    Phycoder借助高效强化学习框架SPARK，直接从二值仿真奖励中训练物理编码模型，用“实时RGB视图+验证物理回执”的恒定马尔可夫状态取代不断膨胀的转录上下文，以极低的训练开销实现可泛化的原生机器人使用能力。

    

    通过在线强化学习将通用视觉-语言模型转变为原生机器人使用智能体，有望在不依赖演示数据或定制动作头的情况下统一推理与物理控制。然而，现有端到端强化学习流水线将每一历史帧和思考内容都拼接进一个不断增长的转录文本中，在LIBERO基准上耗费了3.3万H100 GPU小时，并触及256k上下文长度上限；而蒸馏流水线则依赖闭源教师模型和外部3D工具，牺牲了原生推理能力。我们将这一瓶颈追溯到两个根本原因：混淆了单轮深思的深度与跨轮转录的长度，以及在分支化的物理轨迹上应用单状态文本强化学习。我们提出Phycoder——一个通过我们高效的机器人使用强化学习框架SPARK、直接从二值仿真奖励中训练的物理编码模型。在一个由实时RGB视图和经验证的物理回执构成的恒定马尔可夫状态内，Phycoder将场景理解……（原文摘要在此处截断）

    arXiv:2612.15470v1 Announce Type: cross  Abstract: Turning generalist vision-language models into native robot-use agents via online reinforcement learning promises to unify reasoning and physical control without demonstrations or bespoke action heads. Yet existing end-to-end RL pipelines concatenate every past frame and thought into one growing transcript, spending 33k H100 GPU-hours on LIBERO while hitting 256k context limits, whereas distillation pipelines rely on closed-source teachers and external 3D tools that sacrifice native reasoning. We trace this bottleneck to two root causes: conflating per-turn deliberation depth with cross-turn transcript length, and applying single-state text RL across branching physical trajectories. We present Phycoder, a physical coding model trained directly from binary simulation rewards via SPARK, our efficient robot-use RL framework. Inside a constant Markov state of live RGB views and verified physical receipts, Phycoder compiles scene understand
    
[^4]: MixLoop：通过模型-系统协同设计实现循环语言模型的混合深度服务

    MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design

    [https://arxiv.org/abs/2612.15467](https://arxiv.org/abs/2612.15467)

    MixLoop 通过深度特定的低秩适配与模型-系统协同设计，实现了对循环语言模型的混合深度高效服务，灵活满足用户异构的计算预算需求。

    

    潜空间中的循环计算已成为解决复杂且逻辑密集型任务的一种高效且有前景的范式。近期的循环架构通过在生成每个 token 之前反复应用同一组 Transformer 层来实现这一范式，从而将计算量与参数数量解耦。我们观察到，改变循环深度可以提供一系列精度-延迟权衡的机会，这为满足具有不同计算预算的请求创造了可能。要利用这种灵活性，既需要提升目标循环深度下的模型质量，也需要在服务具有异构计算预算的请求时提高系统效率。本文提出了 MixLoop，一个面向循环语言模型的混合深度服务系统，能够高效地服务具有异构的、用户指定计算预算的请求。其核心是一种深度特定的低秩适配方案，该方案可独立地……（原文摘要在此处截断）

    arXiv:2612.15467v1 Announce Type: new  Abstract: Recurrent computation in latent space has emerged as an efficient and promising paradigm for solving complex and logic-intensive tasks. Recent looped architectures realize this paradigm by recurrently applying the same stack of Transformer layers before generating each token, decoupling the amount of computation from the number of parameters. We observe that varying recurrence depth offers a range of accuracy-latency trade-offs, creating an opportunity to accommodate requests with diverse compute budgets. Exploiting this flexibility requires improving both model quality at target recurrence depths and system efficiency when serving requests with heterogeneous compute budgets.   This paper presents MixLoop, a system for mixed-depth serving of looped language models (LoopLMs) that efficiently serves requests with heterogeneous, user-specified compute budgets. At its core is a depth-specific low-rank adaptation scheme, which independently t
    
[^5]: 证明还是作弊？作弊会传染，智能却不然

    Proof or Hack? Hacks are Contagious, Intelligence is Less So

    [https://arxiv.org/abs/2612.15466](https://arxiv.org/abs/2612.15466)

    提出D²测试（演示与多样化），通过检测作弊手段在多样化任务间的可迁移性，来识别AI在形式化数学证明中难以人工审查的潜在作弊行为。

    

    AI系统已开始解决超越人类能力范围的科学问题。然而，使这些突破成为可能的强大能力，同样也使日益复杂的作弊手段成为可能。以Levent Alpöge与Claude最近提出的黎曼猜想候选证明为例：1700万行Lean代码，其规模远超人工审查所能覆盖的范围。它究竟是一个证明还是一种作弊？我们能否分辨两者的区别？一个高度智能的系统可能会发现我们从未见过、也未曾预料到的劫持验证器的方法。我们提出了D²测试（Demonstration and Diversification，演示与多样化），通过测量潜在作弊手段在多样化任务之间的可迁移性来检测它们。该测试的动机来自两点观察：复用一个漏洞利用可能比发现它需要更少的智能；而且针对共享验证器的漏洞利用可能会在彼此无关的问题之间迁移。以数学作为测试平台，我们让较弱的模型从候选证明中学习……（摘要原文在此处截断）

    arXiv:2612.15466v1 Announce Type: new  Abstract: AI systems are starting to solve scientific problems beyond human reach. However, the same capabilities that enable these breakthroughs also enable increasingly sophisticated hacks. Consider the recent candidate proof of the Riemann Hypothesis by Levent Alp\"oge and Claude: 17 million lines of Lean code that are far beyond the scale of human review. Is it a proof or a hack, and can we tell the difference? A highly intelligent system may discover ways of hijacking the verifier that we have never seen and may not anticipate.   We propose the $D^2$ Test (Demonstration and Diversification), which detects potential hacks by measuring their transferability across diverse tasks. It is motivated by two observations: reusing an exploit may require less intelligence than discovering it, and exploits of a shared verifier may transfer across unrelated problems. Using mathematics as a test bed, we ask weaker models to learn from a candidate proof and
    
[^6]: 基于可重构CAM的时域相似性搜索：采用锁存器式Top-1选择与固定半径筛选

    Time-Domain Similarity Search on a Reconfigurable CAM with Latch-Based Top-1 and Fixed-Radius Selection

    [https://arxiv.org/abs/2612.15449](https://arxiv.org/abs/2612.15449)

    本文提出一种基于可重构CAM的时域相似性搜索引擎，通过可重构块间互连、基于电平敏感锁存器的Top-1选择电路以及计数器控制的锁存窗口实现固定半径搜索，实现了高能效、快速且可扩展的相似性搜索。

    

    相似性搜索包括成对距离计算及随后的候选者筛选，是从经典机器学习到大语言模型等各类分类任务中的关键环节。本工作提出了一种高能效、快速且可扩展的时域相似性搜索引擎，包含三项贡献。首先，可重构的块间互连通过多种连接配置支持可变的向量维度，对于16个CAM块（每行最多4个连接），相比全连接方式减少了79.2%的传输门数量。其次，Top-1选择电路直接在时域距离上进行操作，采用触发的电平敏感锁存器，相比边沿触发锁存器所需晶体管更少，且提供可调节的锁存窗口。第三，由计数器控制的锁存窗口实现了固定半径搜索，可检索出位于Top-1候选者可编程时域距离范围内的所有邻居。

    arXiv:2612.15449v1 Announce Type: new  Abstract: Similarity search includes pairwise distance computation followed by top candidate selection, is critical in any classification tasks spanning classical machine learning to advanced large language model. In this work, we present an energy efficient, fast and scalable time-domain similarity search engine with three contributions. First, a reconfigurable chunk interconnect supports variable vector dimensions with multiple connection configurations, reducing transmission-gate count by 79.2% versus all-to-all connection for 16 CAM chunks with 4 max connection per row. Second, a top-1 selection circuit operates directly on time-domain distances, using triggered level-sensitive latches that require fewer transistors than edge-triggered latches and provide a tunable latching window. Third, a counter-controlled latching window enables fixed-radius search, retrieving all neighbors within a programmable time-distance of the top-1 candidate. Implem
    
[^7]: 面向约束多目标优化的可泛化优化器预训练

    Pretraining Generalizable Optimizers for Constrained Multi-Objective Optimization

    [https://arxiv.org/abs/2612.15448](https://arxiv.org/abs/2612.15448)

    该论文提出了UniCMO，一个面向约束多目标优化问题的预训练统一优化器，通过学习维度泛化、约束感知的搜索表示，基于当前和历史搜索状态生成候选种群，从而在不同问题和搜索阶段动态平衡可行性、收敛性与多样性。

    

    预训练优化器在学习可跨黑盒优化问题复用的搜索策略方面已展现出良好前景。然而，现有的预训练优化器主要针对无约束问题，而面向约束多目标优化问题的学习方法在很大程度上仍局限于特定的搜索机制。为约束多目标优化问题学习可泛化搜索策略的一个关键挑战在于：目标与约束之间的复杂交互需要在不同的问题和搜索阶段动态平衡可行性、收敛性与多样性。为应对这一挑战，我们提出了UniCMO——一个预训练的统一约束多目标优化器，它学习基于当前和历史搜索状态生成候选种群。UniCMO学习具有维度泛化能力且能感知约束的搜索表示，以便在各问题之间共享搜索知识……

    arXiv:2612.15448v1 Announce Type: cross  Abstract: Pretrained optimizers have shown promise in learning reusable search strategies across black-box optimization problems. However, existing pretrained optimizers primarily address unconstrained problems, while learning-based approaches to constrained multi-objective optimization problems (CMOPs) remain largely limited to specific search mechanisms. A key challenge in learning generalizable search strategies for CMOPs is that complex interactions between objectives and constraints require dynamically balancing feasibility, convergence, and diversity across different problems and search stages. To address this challenge, we propose \textbf{UniCMO}, a pretrained \textbf{Uni}fied \textbf{C}onstrained \textbf{M}ulti-Objective \textbf{O}ptimizer that learns to generate candidate populations conditioned on current and historical search states. UniCMO learns dimension-general, constraint-aware search representations to share search knowledge acr
    
[^8]: 通过研读人工智能研究论文来训练大语言模型指导科学研究

    Training LLMs to Guide Research by Studying AI Research Papers

    [https://arxiv.org/abs/2612.15445](https://arxiv.org/abs/2612.15445)

    提出PESTO方法，将AI研究论文分解为相互关联的研究决策（识别文献空白、提出方法、设计实验、解释结果）并转化为带准则级评分奖励的短周期代理任务，从而以较低成本可靠地训练大语言模型提供研究指导。

    

    训练语言模型在开放式研究问题上取得进展十分困难，因为有用的反馈难以可靠地归因于具体的研究决策，例如提出想法、开发方法或设计实验。直接为此类中间决策设定奖励还可能过于死板，限制了什么才算是有希望取得进展的策略。而在人工智能研究领域，即使只是获取足够可靠、无噪声的反馈也成本高昂。我们提出了PESTO，即“论文提取的代理任务优化”，这是一种通过从科学论文中学习聚焦的研究任务来提升模型提供研究指导能力的方法。我们将论文分解为相互关联的决策，例如识别文献空白、提出方法、设计实验和解释结果，并将其转化为带有准则级评分标准奖励的短周期问题。（摘要在此处被截断）

    arXiv:2612.15445v1 Announce Type: new  Abstract: Training language models to make progress on open-ended research problems is difficult because useful feedback is hard to predictably attribute to individual research decisions, such as proposing an idea, developing a method, or designing an experiment. Directly specifying rewards for such intermediate decisions can also become overly prescriptive, narrowing what counts as a promising strategy to make progress. In AI research, even obtaining sufficient reliable, not noisy feedback is quite expensive. We introduce PESTO, or "Paper-Extracted Surrogate Task Optimization", an approach for improving a model's ability to provide research guidance by learning from focused research tasks from scientific papers. We decompose papers into connected decisions such as identifying literature gaps, proposing methods, designing experiments, and interpreting results, and turn them into shorter-horizon problems with criterion-level rubric rewards. Applyin
    
[^9]: 语言模型能否在测试时仅从失败中学习？

    Can Language Models Learn from Failures Alone at Test Time?

    [https://arxiv.org/abs/2612.15433](https://arxiv.org/abs/2612.15433)

    本文提出受控重分布方法，使语言模型能够在测试时仅利用失败信号（无需细粒度奖励反馈）进行训练，通过受控重塑token级预测分布，在数学、代码和游戏任务中显著提升可解性与样本效率。

    

    测试时训练——即语言模型在推理过程中进行参数更新——已成为使语言模型适应具体问题的一种有前景的方法。先前针对特定问题的TTT工作通常在爬山法设置下进行，即候选解决方案可以通过细粒度的标量奖励进行评估。本文提出这样一个问题：当仅从失败中学习、没有这种细粒度反馈时，测试时训练能走多远？我们将一系列现有的优化方法适配到这一场景，并提出受控重分布方法，该方法将仅基于失败的TTT视为对模型token级预测分布的受控重塑。在倒计时游戏、数学和代码任务中，CoRed同时提升了可解性和样本效率。在具有挑战性的数学问题上，CoRed使Qwen3-4B-Instruct能够在4,096次尝试中解决比冻结的基础模型更多的问题，同时大幅降低了（原文在此处截断）

    arXiv:2612.15433v1 Announce Type: cross  Abstract: Test-time training (TTT), where language models (LMs) undergo parameter updates during inference, has emerged as a promising approach for adapting LMs to individual problems. Prior work on problem-specific TTT often operates in hill-climbing settings, where candidate solutions can be evaluated with a fine-grained scalar reward. This paper asks: how far can test-time training go when learning only from failures, without such fine-grained feedback? We adapt a range of existing optimization methods to this regime and propose Controlled Redistribution (CoRed), which treats failure-only TTT as controlled reshaping of the model's token-level predictive distribution. Across countdown games, math, and code tasks, CoRed improves both solvability and sample efficiency. On challenging math problems, CoRed enables Qwen3-4B-Instruct to solve more than as many problems as the frozen base model within 4,096 attempts, while substantially reducing the 
    
[^10]: π²-Flow：分析与改进 π-Flow

    $\pi^2$-Flow: Analyzing and Improving $\pi$-Flow

    [https://arxiv.org/abs/2612.15428](https://arxiv.org/abs/2612.15428)

    π²-Flow揭示了π-Flow视觉质量落后于DMD的根本原因——教师模型仅在自身轨迹附近可靠，并提出渐进式蒸馏框架将监督约束在可靠区域内，从而在保持多样性的同时提升视觉质量。

    

    扩散模型的少步蒸馏通常采用分布匹配蒸馏（DMD）来完成，该方法在牺牲样本多样性的代价下实现了高视觉质量。最近，π-Flow作为一种有前景的替代方案出现，它通过训练一个速度策略来模仿教师模型在学生生成轨迹上的表现，从而保留了多样性，但其视觉质量仍落后于DMD，尤其是在2次前向推理（2 NFE）的情况下。在这项工作中，我们证明这种差距源于对状态依赖的教师可靠性问题：虽然π-Flow在学生生成的状态处查询教师模型，但扩散教师模型仅在其自身轨迹附近才可靠，而长距离跳跃中累积的误差会将查询带入教师监督失效的区域。基于这一分析，我们提出了π²-Flow，这是一个渐进式的π-Flow蒸馏框架，能够将监督保持在可靠区域内。为了学习一个强大的4-NFE模型，π²-Flow训练……（原文摘要在此处截断）

    arXiv:2612.15428v1 Announce Type: cross  Abstract: Few-step distillation of diffusion models is widely performed with distribution matching distillation (DMD), which achieves high visual quality at the cost of sample diversity. Recently, $\pi$-Flow has emerged as a promising alternative that preserves diversity by training a velocity policy to imitate the teacher along student-generated trajectories, yet it still lags behind DMD in visual quality, especially at 2 NFE. In this work, we show that this gap stems from state-dependent teacher reliability: while $\pi$-Flow queries the teacher at student-generated states, a diffusion teacher is reliable only near its own trajectories, and errors accumulated over a long jump carry queries into regions where teacher supervision breaks down. Building on this analysis, we introduce $\pi^2$-Flow, a progressive $\pi$-Flow distillation framework that keeps supervision within reliable regions. To learn a strong 4-NFE model, $\pi^2$-Flow trains the st
    
[^11]: 3D高斯泼溅的保形不确定性校准

    Conformal Uncertainty Calibration for 3D Gaussian Splatting

    [https://arxiv.org/abs/2612.15426](https://arxiv.org/abs/2612.15426)

    该论文提出将保形预测作为统一框架，在图像空间中校准3D高斯泼溅的不确定性评分，为新视角提供具有分布无关覆盖保证的像素级预测集，并可应用于主动视角选择等下游任务。

    

    基于图像的三维重建本质上是一项具有歧义性的任务。真实的三维表示很少可用，且重建容易受到来自多种来源的错误和不确定性的影响，包括稀疏视角、遮挡和优化效应等。现有的不确定性方法提供了各种各样的评分，但通常是为特定的错误来源或下游应用而设计的。我们转而提出保形预测作为一种灵活且统一的方法，在预测图像空间（真实视图可用的空间）中校准这些评分。我们的方法适用于广泛的不确定性评分，并能为新视角生成具有有限样本、分布无关覆盖保证的像素级预测集。应用于3D高斯泼溅，我们通过校准的不确定性图以及主动视角选择、自由空间断言和风险控制等下游任务展示了该方法的实用性。

    arXiv:2612.15426v1 Announce Type: cross  Abstract: 3D reconstruction from images is a fundamentally ambiguous task. Ground-truth 3D representations are rarely available, and reconstructions are vulnerable to errors and uncertainties arising from multiple sources, including sparse views, occlusions, and optimization effects. Existing uncertainty methods provide a variety of scores, but are often designed around particular sources of error or downstream applications. We instead propose conformal prediction as a flexible and unifying approach for calibrating such scores in the predictive image space, where ground-truth views are available. Our approach accommodates a wide range of uncertainty scores and yields pixel-wise prediction sets for novel views with finite-sample, distribution-free coverage guarantees. Applied to 3D Gaussian Splatting, we demonstrate its use through calibrated uncertainty maps and downstream tasks such as active view selection, free-space assertion, and risk-contr
    
[^12]: OmniSyntax：代码作为智能体的统一多模态表示

    OmniSyntax: Code as a Unified Multimodal Representation for Agents

    [https://arxiv.org/abs/2612.15424](https://arxiv.org/abs/2612.15424)

    OmniSyntax 提出了一种免训练框架，将图像、视频、音频等多模态数据统一表示为可执行代码，使智能体无需模态专用编码器即可感知并推理其从未训练过的模态。

    

    多模态模型通常需要为每种新模态配备专用编码器并进行对齐训练。我们提出了 OmniSyntax，这是一个无需训练的框架，它将图像、视频、音频、3D 扫描和机器人场景表示为可执行的程序。一个编码智能体——重构器，负责编写和修改每个程序以重构其输入，并通过在不访问源数据的情况下运行该程序来验证重构结果。随后，一个推理智能体——求解器，可以同时读取来自多种模态的程序来回答问题或控制机器人。为了评估智能体编写和解读多模态情境代码的能力，我们提出了 OmniRead 基准，它在五项多模态任务上测试重构器和求解器。我们发现，OmniSyntax 使感知无需模态编码器即可实现，让模型能够对其从未训练过的模态进行推理：无法接受音频输入的 GPT-6-Astra 在视频-（原文在此处截断）任务上达到了 62% 的准确率。

    arXiv:2612.15424v1 Announce Type: new  Abstract: Multimodal models typically require a dedicated encoder and alignment training for each new modality. We introduce OmniSyntax, a training-free framework that represents images, video, audio, 3D scans, and robot scenes as executable programs. A coding agent, the reconstructor, writes and revises each program to reconstruct its input, and we verify the reconstruction by running the program without access to the source. A reasoning agent, the solver, can then read programs from multiple modalities together to answer questions or control a robot. To evaluate how well agents can write and interpret code representing multimodal contexts, we propose OmniRead, which tests reconstructors and solvers across five multimodal tasks. We found that OmniSyntax enables perception without a modality encoder, allowing models to reason over modalities they were never trained on: GPT-6-Astra, which cannot accept audio input, achieves 62% accuracy on a video-
    
[^13]: 二层网络中的一步特征学习：多项式特征

    One-Step Feature Learning in Two-Layer Networks: Polynomial Features

    [https://arxiv.org/abs/2612.15423](https://arxiv.org/abs/2612.15423)

    该论文证明了一步梯度训练后的二层网络特征矩阵可精确分解为主体项加低秩多项式修正，并用统一的阈值指数 κ 刻画了多项式阶数、修正秩以及与 μP 参数化的对应边界。

    

    我们分析了二层网络在比例机制下经过一步带权重衰减的梯度更新后的特征矩阵，同时考虑了 NTK 标度和均值场标度两种情形，输入为高斯分布，其协方差具有各向异性的、可能病态的主体部分外加一个秩一尖峰。通过将激活函数替换为固定阶数的广义 Hermite 截断，我们利用 Wick 积将训练后的特征矩阵分解为一个主体项加上一个由低秩项组成的多项式，算子范数误差不超过 $o(\sqrt{n})$。该修正项由输入尖峰和低秩梯度方向的纯幂次与混合乘积构成，并附带一个常数偏移。单一的阈值指数 $\kappa$ 综合了网络标度、尖峰强度和步长，共同约束了多项式的阶数和修正项的秩，而 $\kappa = 0$ 的边界恰好对应于最大更新（$\mu$P）参数化。我们还表明，梯度步会使每个神经元的……（摘要在此处被截断）

    arXiv:2612.15423v1 Announce Type: cross  Abstract: We analyze the feature matrix of a two-layer network in the proportional regime after one gradient step with weight decay, under both NTK and mean-field scaling, for Gaussian inputs whose covariance has an anisotropic, possibly ill-conditioned bulk plus a rank-one spike. Replacing the activation by a fixed-degree generalized Hermite truncation, we use Wick products to decompose the trained feature matrix into a bulk term plus a polynomial of low-rank terms, up to $o(\sqrt{n})$ operator-norm error. This correction consists of pure powers and mixed products of the input spike and the low-rank gradient directions, together with a constant shift. A single threshold exponent $\kappa$ combining network scaling, spike strength, and step size bounds the polynomial degree and the rank of the correction, and the $\kappa = 0$ boundary corresponds to a maximal-update ($\mu$P) parametrization. We also show that the gradient step shifts each neuron'
    
[^14]: 一种用于科学数值推理的空间结构化场到大语言模型接口

    A Spatially Structured Field-to-LLM Interface for Scientific Numerical Reasoning

    [https://arxiv.org/abs/2612.15417](https://arxiv.org/abs/2612.15417)

    该论文提出一种空间结构化的场到大语言模型接口，通过将二维数值场划分为具有上下文与数值成对特征的矩形块，并借助门控交叉注意力机制，使冻结的大语言模型能够回答关于数值场的自然语言问题。

    

    数值模拟将物理量表示为空间场，对这些场的分析通常需要检索数值并比较不同的位置或区域。大语言模型为这类查询提供了自然语言接口，但将其基于token的计算与数值场相连接，需要同时保留标量数值和空间关系。我们提出了一种空间结构化接口，使冻结的大语言模型能够回答关于单变量二维数值场的自然语言问题。该接口将每个场划分为矩形块，并用成对的上下文特征和数值特征来表示每个块。场编码器和空间适配器捕捉空间上下文，而数值编码器则嵌入每个块内的标量数值。通过门控交叉注意力，大语言模型利用上下文特征定位相关的空间证据，并结合上下文与数值特征进行推理。

    arXiv:2612.15417v1 Announce Type: new  Abstract: Numerical simulations represent physical quantities as spatial fields, whose analysis often requires retrieving values and comparing different locations or regions. Large language models (LLMs) offer a natural-language interface for such queries, but connecting their token-based computation to numerical fields requires preserving both scalar values and spatial relationships. We introduce a spatially structured interface that enables a frozen LLM to answer natural-language questions about single-variable, two-dimensional numerical fields. The interface partitions each field into rectangular blocks and represents each block with paired contextual and numerical features. A field encoder and spatial adapter capture spatial context, while a numerical encoder embeds the scalar values within each block. Through gated cross-attention, the LLM uses contextual features to locate relevant spatial evidence and combines contextual and numerical featu
    
[^15]: 从预测到决策：面向零售业对话式干预分析的因果智能体框架

    From Predicting to Deciding:A Causal Agentic Framework for Conversational Intervention Analysis in Retail

    [https://arxiv.org/abs/2612.15411](https://arxiv.org/abs/2612.15411)

    该论文提出了一个将因果推断与对话式LLM智能体相结合的框架，让非技术用户能够用自然语言提出“应该采取何种干预措施”的商业问题，并获得基于因果效应估计、附带置信度限定的可操作建议。

    

    大语言模型（LLM）智能体越来越多地被用作商业数据的自然语言接口，但它们所调用的分析通常是预测性的，而非干预性的。诸如“我应该拉动哪个杠杆、拉动多少？”这样的商业问题无法从历史相关性中可靠地得到回答：例如，围绕节假日安排的促销活动看起来可能比实际效果更好。我们提出了一个将因果推断与对话式智能体相结合的框架，使非技术用户能够用日常语言提出此类问题，并获得基于估计因果效应的答案。其中一个推理层用于估计干预效果在不同情境下如何变化，并将其转化为带有置信度限定的推荐建议；而一个智能体层负责解读问题、调用正确的分析并对答案进行审计。在一个大型公开零售数据集上，两个降价（markdown）杠杆各自表现出显著的平均效应，但两者都不能……

    arXiv:2612.15411v1 Announce Type: cross  Abstract: Large language model (LLM) agents are increasingly used as natural-language interfaces to business data, but the analytics they call are usually predictive rather than interventional. Business questions such as "which lever should I pull, and by how much?" cannot be answered reliably from historical correlations: a promotion timed around a holiday can look more effective than it really was. We present a framework that couples causal inference with a conversational agent, so a non-technical user can ask such questions in plain language and receive an answer grounded in estimated cause and effect. An inference layer estimates how an intervention's effect varies across contexts and turns this into a confidence-qualified recommendation, while an agentic layer interprets the question, calls the right analysis, and audits its answers. On a large public retail dataset, two markdown levers each show a significant average effect, but neither su
    
[^16]: 论RIS辅助空口神经计算的物理可仿真性

    On the Physical Emulability of RIS-Assisted Over-the-Air Neural Computation

    [https://arxiv.org/abs/2612.15405](https://arxiv.org/abs/2612.15405)

    本文首次系统刻画了RIS辅助无线物理神经网络的可仿真性，建立了完全局部可控性的必要条件、仿真失真与物理可编程性的标度律，以及融合信道仿真误差、接收机噪声与模拟激活失配的分类可靠性界限。

    

    无线物理神经网络（WPNNs）利用无线传播直接在模拟域中执行神经计算。然而，物理信道可编程性、神经网络仿真保真度与推理可靠性之间的基本相互作用仍然知之甚少。本文研究了引入模拟非线性激活的可重构智能表面（RIS）辅助的无线物理神经网络。我们提出了一个输入感知的仿真问题，并刻画了有限RIS尺寸和仅相位控制所带来的基本限制。我们建立了完全局部可控性的必要条件，并推导出将仿真失真与物理可编程性联系起来的理想化标度律。我们进一步建立了考虑信道仿真误差、接收机噪声和模拟激活失配的分类可靠性界限。数值结果揭示了噪声受限与可仿真性受限两种机制之间的转变。

    arXiv:2612.15405v1 Announce Type: cross  Abstract: Wireless physical neural networks (WPNNs) exploit wireless propagation to perform neural computations directly in the analog domain. However, the fundamental interplay between physical channel programmability, neural network emulation fidelity, and inference reliability remains poorly understood. This letter investigates a reconfigurable intelligent surface (RIS)-assisted WPNN incorporating analog nonlinear activation. We formulate an input-aware emulation problem and characterize the fundamental limitations imposed by finite RIS size and phase-only control. We establish a necessary condition for full local controllability and derive an idealized scaling law relating emulation distortion to physical programmability. We further establish a classification reliability bound that accounts for channel emulation error, receiver noise, and analog activation mismatch. Numerical results reveal a transition between noise-limited and emulability-
    
[^17]: 基于度量的少样本学习与随机李雅普诺夫正则化

    Metric-Based Few-Shot Learning with Stochastic-Lyapunov Regularization

    [https://arxiv.org/abs/2612.15391](https://arxiv.org/abs/2612.15391)

    该论文发现原型网络训练中类别原型轨迹持续游荡导致决策边界不稳定，通过将原型动力学建模为随机微分方程，提出了速度项和随机李雅普诺夫正则化两种惩罚项来稳定原型轨迹。

    

    原型网络通过计算查询样本与类别原型（即少量支持样本嵌入的均值）之间的距离来对其进行分类。由于嵌入模型在每次训练回合后都会更新，每个类别原型都会在嵌入空间中描绘出一条轨迹。我们观察到这些轨迹是游荡而非收敛稳定的：投影到其主成分上时，它们形成冗长、循环且锯齿状的路径，因此类别中心及其之间的决策边界在整个训练过程中持续移动。我们通过将原型动力学建模为由回合梯度和采样噪声共同驱动的随机微分方程来解释这一行为，并证明了回合损失在原型漂移的方向上不提供任何恢复力。随后，我们在原型轨迹上引入了两种诱导稳定性的惩罚项：一个用于阻尼相邻原型之间位移的速度项，以及一个随机李雅普诺夫项

    arXiv:2612.15391v1 Announce Type: cross  Abstract: Prototypical networks classify a query by its distance to class prototypes, the mean embeddings of a few support examples. Because the embedding is updated after every training episode, each prototype traces a trajectory through the embedding space, and we observe that these trajectories wander rather than settle: projected onto their principal components they form long, looping and jagged paths, so the class centers and the decision boundaries between them keep moving throughout training. We explain this behavior by modeling the prototype dynamics as a stochastic differential equation driven by the episodic gradient and by sampling noise, and we show that the episodic loss provides no restoring force along the directions in which prototypes drift. We then introduce two stability-inducing penalties on the prototype trajectory: a velocity term that damps the displacement between consecutive prototypes and a stochastic-Lyapunov term that
    
[^18]: 部分欺骗检测器有多可信？面向说话人识别的跨域操作性审计

    How Trustworthy Are Partial Spoof Detectors? A Cross-Domain Operational Audit for Speaker Recognition

    [https://arxiv.org/abs/2612.15384](https://arxiv.org/abs/2612.15384)

    本文对三个代表性部分欺骗定位检测器（MRM、BAM、CFPRF）进行了跨域操作性审计，发现它们在面对 LLM 引导词替换、现代多语言 TTS、神经语音编辑等新型真实攻击时性能急剧退化，表明从旧攻击中学到的检测线索难以迁移到新攻击分布。

    

    部分欺骗检测比整段语音检测更为困难，因为信号中只有一小部分被篡改，而其余部分仍然保持真实，因此检测器需要同时判断一段语音是否被篡改以及篡改发生在何处。现有系统在 PartialSpoof 数据集上表现良好，但较新的数据集采用了更贴近现实的攻击方式（如 LLM 引导的词替换、现代多语言 TTS、神经语音编辑），因此尚不清楚从旧攻击中学习到的线索是否仍然能够迁移，以及不同架构是否会以不同方式失效。我们对三个具有代表性的定位检测器 MRM、BAM 和 CFPRF 进行了审计，覆盖 PartialSpoof、LlamaPartialSpoof、PartialEdit 以及 HQ-MPSD 的英语子集，阈值在域内校准后直接应用于目标域而未重新校准。结果表明，在 PartialSpoof 上表现良好的检测器一旦攻击分布发生变化，性能便急剧下降。BAM 和 MRM 的语句级 EER 降至 1% 以下……（原文摘要在此处截断）

    arXiv:2612.15384v1 Announce Type: cross  Abstract: Partial spoof detection is harder than full-utterance detection because only a small part of the signal is manipulated. At the same time, the rest stays bonafide, so a detector needs to decide both whether an utterance is manipulated and where it happens. Existing systems do well on PartialSpoof, but newer datasets use more realistic attacks (LLM-guided word replacement, modern multilingual TTS, neural speech editing), so it is unclear whether cues learned from older attacks still transfer or whether different architectures fail in different ways. We audit three representative localization detectors, MRM, BAM, and CFPRF, across PartialSpoof, LlamaPartialSpoof, PartialEdit, and the English subset of HQ-MPSD, with thresholds calibrated in-domain and applied without target-domain recalibration. Detectors that perform well on PartialSpoof degrade sharply once the attack distribution changes. BAM and MRM fall below 1 % utterance-level EER o
    
[^19]: FR-FP4：面向大语言模型的容错FP4量化设计

    FR-FP4: Designing a Fault-Resilient FP4 Quantization for LLMs

    [https://arxiv.org/abs/2612.15379](https://arxiv.org/abs/2612.15379)

    本文通过系统的位翻转故障注入实验揭示了不同FP4量化方案的故障敏感性，并提出FR-FP4——一种无需引入ECC等高开销机制即可在模型精度、数值保真度与容错能力之间取得平衡的容错FP4量化格式。

    

    大语言模型（LLM）在安全关键应用中的快速部署，对内存效率、能耗和可靠性提出了严苛的要求。低精度量化，特别是4位浮点（FP4）格式，已成为在保持高模型精度的同时降低内存和计算成本的有效方法。然而，FP4量化的大语言模型的容错能力在很大程度上仍未被探索。现有的缓解技术（如纠错码ECC）会产生大量的存储和能耗开销，从而削弱了FP4量化的优势。在这项工作中，我们对使用不同FP4量化方案量化的模型进行了系统的位翻转故障注入实验，以表征其故障敏感性。基于这些发现，我们提出了FR-FP4，这是一种容错的FP4量化格式，能够平衡模型精度、数值保真度和容错能力。

    arXiv:2612.15379v1 Announce Type: cross  Abstract: The rapid deployment of Large Language Models (LLMs) in safety-critical applications places stringent demands on memory efficiency, energy consumption, and reliability. Low-precision quantization, particularly 4-bit floating-point (FP4) formats, has emerged as an effective approach for reducing memory and computational costs while maintaining high model accuracy. However, the fault resilience of FP4-quantized LLMs remains largely unexplored. Existing mitigation techniques, such as Error-Correcting Codes (ECCs), incur substantial storage and energy overheads that diminish the benefits of FP4 quantization. In this work, we perform systematic bit-flip fault injection experiments on models quantized using different FP4 quantization schemes to characterize their fault sensitivity. Guided by these findings, we propose FR-FP4, a fault-tolerant FP4 quantization format that balances model accuracy, numerical fidelity, and fault resilience. Our 
    
[^20]: SpectroBench：视觉-语言模型能读懂并“画出”声音吗？

    SpectroBench: Can Vision-Language Models Read and Draw Voice?

    [https://arxiv.org/abs/2612.15377](https://arxiv.org/abs/2612.15377)

    该论文提出SpectroBench基准，通过“读取频谱图”和“绘制频谱图”两项任务首次系统评估视觉-语言模型理解与生成音频的能力，发现前沿VLM已能从频谱图中正确识别出所说的内容。

    

    视觉-语言模型（VLM）如今能做的远不止描述图像，它们可以绘画，并开始能够生成视频。我们想知道这种视觉能力是否也能延伸到一种通常用耳朵听而非用眼睛看的信号——音频。任何音频片段都可以转换为一张称为“频谱图”的图像：时间从左到右延伸，音高从下往上排列，声音大的部分颜色更深，因此每一个语音声音都会留下独特且可识别的痕迹。我们提出了SpectroBench，一个包含500个测试项的基准，用于测试两种能力：Read（读）和Draw（画）。在Read任务中，VLM仅看到频谱图，就必须说出其中所说或所演奏的内容。在Draw任务中，VLM需要编写代码绘制指定单词、短语或旋律的频谱图，我们再将绘制的图像转换回音频播放，以检验其正确性。我们测试了六个前沿VLM并有两点发现。第一，VLM能够读取音频。例如，在给定十个选项的情况下，我们所测试的四个最强模型能够正确选出真人所说出的单词……

    arXiv:2612.15377v1 Announce Type: new  Abstract: Vision-language models, or VLMs, now do far more than describe images. They draw pictures and are starting to generate video. We ask whether this visual skill extends to a signal that is normally heard rather than seen, audio. Any audio clip can be turned into a picture called a spectrogram. Time runs from left to right, pitch runs from bottom to top, and loud parts are dark, so every speech sound leaves its own recognizable mark. We introduce SpectroBench, a benchmark of 500 items that tests two abilities, Read and Draw. In Read, a VLM sees only such a spectrogram and must say what was spoken or played. In Draw, a VLM writes code that draws the spectrogram of a requested word, phrase or melody, and we play the drawing back as audio to check whether it is correct. We test six frontier VLMs and find two things. First, VLMs can read audio. For example, given ten options, the four strongest models we test pick the word spoken by a real pers
    
[^21]: 学会分享，而非推理：递归集体智能教会了LLM智能体群体什么

    Learning to Share, Not to Reason: What Recursive Collective Intelligence Teaches LLM Agent Groups

    [https://arxiv.org/abs/2612.15369](https://arxiv.org/abs/2612.15369)

    该研究通过重建递归集体智能训练链发现，多代LLM智能体群体主要提升的是信息分享能力而非推理能力——声明全部私有事实的运行比例从0升至约0.86，而准确率在一代后就基本饱和。

    

    递归集体智能（RCI）是递归自我改进的集体对应形式：一组大语言模型（LLM）智能体在自身经过验证的讨论上进行训练，一代接一代，其在具有分布式信息的任务上的准确率在无需答案标签的情况下得以提升。我们追问这样的多智能体系统究竟学到了什么。我们在一块消费级GPU上使用4B模型和低秩适配器重建了He等人（2026）的RCI链条，在两个独立谱系中运行了四代，并将群体准确率表示为智能体可用私有事实数量的函数之和。可用事实的分布衡量分享能力，给定事实数量下的准确率衡量推理能力，7,326次运行使我们能够同时测量两者。(1) 分享能力在每一代都有提升：声明所有私有事实的运行比例从0上升到约0.86，而准确率在一代之后达到0.80，在接下来的三代中仅提升0.03。(2)

    arXiv:2612.15369v1 Announce Type: cross  Abstract: Recursive collective intelligence (RCI) is the collective counterpart of recursive self-improvement: a group of large language model (LLM) agents is trained on its own verified discussions, generation after generation, and its accuracy on tasks with distributed information rises without answer labels. We ask what such a multi-agent system learns. We rebuild the RCI chain of He et al. (2026) with a 4B model and low-rank adapters on one consumer GPU, run four generations in two independent lineages, and write group accuracy as a sum over the number of private facts available to an agent. The distribution of available facts measures sharing, accuracy at a given number of facts measures reasoning, and 7,326 runs let us measure both. (1) Sharing improves in every generation: the share of runs with every private fact stated rises from 0 to about 0.86, while accuracy reaches 0.80 after one generation and gains only 0.03 in the next three. (2)
    
[^22]: PRESAGE：基于多模态农业物联网数据的可解释神经序列建模实现早期病原体检测

    PRESAGE: Early Pathogen Detection via Interpretable Neural Sequence Modeling on Multi-Modal Agricultural IoT Data

    [https://arxiv.org/abs/2612.15360](https://arxiv.org/abs/2612.15360)

    PRESAGE通过结合HDP-HSMM与长上下文Transformer对多模态农业物联网数据进行可解释的神经序列建模，实现作物感染事件发生时间的早期预测，并将预警与可解释的作物健康证据相关联。

    

    作物病害早期预警需要在症状尚未明确之前，从异步、异构的农业物联网（IoT）观测数据中预测感染的发生。现有方法通常将各类传感模态分开分析，限制了其捕捉持续性田间状况和不确定感染时机的能力。我们提出了PRESAGE，这是一个多模态农业物联网框架，能够预测未来感染事件的发生时间，并将预警与可解释的作物健康证据相关联。PRESAGE将分层隐半马尔可夫模型（HDP-HSMM）（用于识别重复出现的田间状况及其持续时间）与长上下文Transformer主干网络相结合，学习这些状况如何随观测数据演变。我们进一步引入了轨迹匹配器，用于识别循环出现的状态和风险模式，并通过独立的语言适配器将匹配到的特征转化为基于证据的田间巡查与确认建议。

    arXiv:2612.15360v1 Announce Type: new  Abstract: Crop-disease early warning requires predicting infection before symptoms are definitive from asynchronous, heterogeneous agricultural Internet of Things (IoT) observations. Existing approaches often analyze sensing modalities separately, limiting their ability to capture persistent field conditions and uncertain infection timing. We present PRESAGE, a multimodal agricultural IoT framework that predicts the timing of future infection events and connects its warnings to interpretable crop health evidence. PRESAGE combines a hierarchical hidden semi Markov model (HDP-HSMM), that identifies recurring field conditions and their duration, with a long-context transformer backbone that learns how these conditions evolve alongside observations. We further introduce a trajectory matcher that identifies recurrent state and risk patterns, with separate language adapters translating matched signatures into evidence based scouting and confirmation rec
    
[^23]: GASS：面向异构传感器网络的图感知传感器调度方法

    GASS: Graph-Aware Sensor Scheduling for Heterogeneous Sensor Networks

    [https://arxiv.org/abs/2612.15355](https://arxiv.org/abs/2612.15355)

    GASS框架通过从历史测量数据中学习图结构、对传感器聚类并利用图中心性评分与整数线性规划，在能量预算约束下优化异构传感器网络的传感器调度，显著提升了监测质量。

    

    在能量受限的传感器网络中，监测质量取决于激活哪些传感器以及激活多少个传感器。当监测依赖于重构未观测到的测量数据时，采样某个传感器的价值取决于它与其他传感器之间的关系。现有的调度方法通常忽略了在下游任务中表征这些关系的图结构。我们提出了图感知传感器调度框架（GASS）。该框架使用平滑性准则从历史测量数据中学习图结构，基于传感器测量历史的特征对传感器进行聚类，并采用图中心性指标的加权组合对能量受限的传感器进行评分。对于每个传感器聚类，通过整数线性规划在遵守单个传感器能量预算的前提下，最大化一天内被调度传感器的总评分。在每个采样时刻，GASS在每个聚类中激活一个能量受限的传感器，同时保持所有无能量约束的传感器处于激活状态。

    arXiv:2612.15355v1 Announce Type: new  Abstract: In energy-constrained sensor networks, the quality of monitoring depends on which sensors are activated as well as how many. When monitoring relies on reconstructing unobserved measurements, the value of sampling a sensor depends on its relationships with other sensors. Existing scheduling methods typically overlook the graph that represents these relationships in downstream tasks. We propose graph-aware sensor scheduling (GASS). The framework learns a graph from historical measurements using a smoothness criterion, clusters sensors based on features of their measurement histories, and scores energy-constrained sensors using a weighted combination of graph centrality measures. For each cluster, an integer linear program maximizes the total score of the scheduled sensors over the day while respecting individual energy budgets. At each sampling time, GASS activates one energy-constrained sensor per cluster and keeps all unconstrained senso
    
[^24]: 面向长时程预测的半群一致神经算子

    Semigroup-Consistent Neural Operators for Long-Horizon Prediction

    [https://arxiv.org/abs/2612.15344](https://arxiv.org/abs/2612.15344)

    该论文指出自回归滚动中神经算子的长期漂移源于其违背演化PDE解算子应满足的半群律，且该组合缺陷与单步误差无关并会在滚动中累积，为此提出锚定半群一致性训练来加以解决。

    

    针对时间依赖偏微分方程（PDE）的神经算子通常通过自回归滚动方式进行部署，即反复应用学习到的单步映射来生成长时间轨迹。尽管此类模型可能实现较低的单步误差，但其预测在长时滚动过程中可能发生漂移，这一失效现象已在多种架构和数据集上被观察到。我们确定了这种漂移的根源：自治演化偏微分方程的真实解算子服从半群律，因此一个长时段上的预测必须与通过组合较短步长构建的相同预测相一致。我们证明这种组合缺陷与单步误差可证明地相互独立，并且即使在单步预测准确的情况下，也会在滚动过程中不断累积。然而，直接惩罚这种缺陷会产生平凡解，因为半群律可以针对算子自身的预测而被强制满足。因此，我们提出了锚定半群一致性训练，它将每个组合……（原文摘要在此处截断）

    arXiv:2612.15344v1 Announce Type: new  Abstract: Neural operators for time-dependent PDEs are commonly deployed through autoregressive rollout, repeatedly applying a learned one-step map to generate long trajectories. Although such models may achieve low one-step error, their predictions can drift over long rollouts, a failure that has been observed across architectures and datasets. We identify the source of this drift: the true solution operator of an autonomous evolution PDE obeys a semigroup law, so a prediction over a long interval must agree with the same prediction built by composing shorter steps. We show that this composition defect is provably independent of one-step error and compounds under rollout, even when one-step predictions are accurate. Penalizing this defect directly, however, admits trivial solutions, since the semigroup law can be enforced against the operator's own predictions. We therefore introduce anchored semigroup-consistency training, which grounds each com
    
[^25]: 追踪语音深度伪造检测中从语料库到决策的捷径线索：可用信息与干预

    Tracing Shortcut Cues from Corpus to Decision in Speech Deepfake Detection: Usable Information and Interventions

    [https://arxiv.org/abs/2612.15342](https://arxiv.org/abs/2612.15342)

    本文提出用一个统一图和V-可用信息来追踪语音深度伪造检测中捷径线索（如边界非语音）从语料库生成到模型决策全流程的传递，并通过保持、移除或反转线索关联的干预实验，揭示检测器学到的是真实合成痕迹还是训练协议造成的数据伪影。

    

    语音欺骗检测器已知会利用话语周围的非语音部分作为捷径。然而，检测器的训练并非基于存储的录音本身，而是基于数据配方所交付的内容：常见的训练流程会切割、重复和增强音频，而评估通常使用完整录音。这一数据交付步骤决定了线索与类别之间的统计关联。要判断检测器学到的究竟是合成痕迹还是协议伪影，必须沿着这条流水线追踪该线索。本文用一个统一的图来描述语料库如何生成以及各阶段如何交付数据。$\mathcal{V}$-可用信息度量了一族模型在每个阶段能提取多少类别信息。本研究聚焦于边界非语音这一记录最充分的捷径。在训练阶段，将一个自监督检测器在ASVspoof 2019 LA上重新训练，分别保持、移除或反转该线索与类别的关联；在测试阶段，通过成对评估插入或移除非语音部分。

    arXiv:2612.15342v1 Announce Type: cross  Abstract: Speech spoofing detectors are known to exploit the non-speech around an utterance as a shortcut. Yet a detector is trained not on the stored recordings but on what the recipe delivers: common training pipelines cut, repeat and augment the audio, whereas evaluation usually uses full recordings. This data delivery step sets a cue's statistical association with the class. To know whether a detector learns the synthesis trace or a protocol artefact, the cue must be followed along this pipeline. A unified graph describes how the corpus is generated and how each phase delivers it. $\mathcal{V}$-usable information measures how much class information a family of models can extract at each stage. The study focuses on boundary non-speech, the best-documented shortcut. In training, a self-supervised detector is retrained on ASVspoof 2019 LA with its association kept, removed or reversed. At test, non-speech is inserted or removed in paired evalua
    
[^26]: 重新思考视觉语言模型权重剪枝的校准：源选择、数据流设计与模块特异性敏感性

    Rethinking Calibration for Vision-Language Model Weight Pruning: Source Selection, Stream Design, and Module-Specific Sensitivity

    [https://arxiv.org/abs/2612.15336](https://arxiv.org/abs/2612.15336)

    该论文首次系统研究了视觉语言模型权重剪枝中校准数据“选什么”与“怎么用”这一被忽视的设计空间，发现任务匹配并不能作为可靠的校准数据源选择标准，并揭示了数据流设计与模块特异性敏感性对剪枝效果的关键影响。

    

    权重剪枝为在资源受限条件下部署视觉语言模型（VLM）提供了一种有效手段。然而，现有方法通常依赖固定的校准数据集以及跨异构模块共享的多模态前向数据流，使得校准数据的优化潜力在很大程度上未被探索。在这项工作中，我们首次对这一被忽视的设计空间进行了系统性研究，并探讨了两个基本问题：应当使用什么样的校准数据，以及如何在异构的VLM模块间使用这些数据？具体而言，我们在五个VLM骨干网络（涵盖冻结语言模型与多模态适配语言模型）、多个代表性剪枝方法家族以及四个评估基准上，确立了三项关键发现。第一，任务匹配是一种不可靠的校准数据源选择启发式方法，输入表示与评估数据的接近程度并不能预测剪枝后的激活保真度。第二，联合式与分解式……（原文摘要在此处截断，后续内容缺失）

    arXiv:2612.15336v1 Announce Type: cross  Abstract: Weight pruning provides an effective means of deploying vision-language models (VLMs) under resource constraints. However, existing methods typically rely on a fixed calibration dataset and a shared multimodal forward stream across heterogeneous modules, leaving the optimization potential of calibration data largely unexplored. In this work, we present the first systematic study of this overlooked design space and explore two fundamental questions: what calibration data should be used, and how should it be used across heterogeneous VLM modules? Specifically, across five VLM backbones spanning frozen and multimodally adapted language models, representative pruning families, and four evaluation benchmarks, we establish three key findings. First, task matching is an unreliable calibration-source heuristic. Input-representation proximity to the evaluation data does not predict post-pruning activation fidelity. Second, joint and factorized 
    
[^27]: 基于GPU级遥测数据的AI数据中心电力与制冷负载分钟级预测

    Minute-Scale Forecasting of AI Data-Center Power and Cooling Load Using GPU-Level Telemetry

    [https://arxiv.org/abs/2612.15332](https://arxiv.org/abs/2612.15332)

    提出了一种结合分位数PatchTST与自适应跨通道校正器的自下而上预测-校正框架BUPC，利用GPU级遥测数据实现了AI数据中心电力与制冷负载的分钟级高精度预测。

    

    对AI数据中心电力需求进行准确的分钟级预测，对于制冷系统运行和电网协调至关重要。利用MIT Supercloud数据集中的GPU级遥测数据，我们发现聚合GPU功率的平方五分钟变化中有88%来自正在运行作业内部的波动，这启发了自下而上的预测方法。我们提出了一种自下而上的预测-校正（BUPC）框架，该框架将分位数PatchTST与自适应跨通道校正器相结合，用于预测单个GPU功率轨迹和聚合需求。使用30天的遥测数据和6个留出的测试日，BUPC在5分钟和30分钟预测时长下分别实现了平均GPU负载1.3%和2.1%的平均绝对误差。与长短期记忆（LSTM）基线相比，BUPC在这些预测时长下分别将平均绝对标度误差（MASE）降低了9.5%和3.9%，并在30分钟时长下相比零样本基础模型提升了5.5%。

    arXiv:2612.15332v1 Announce Type: cross  Abstract: Accurate minute-scale forecasting of AI data-center power demand is important for cooling-system operation and grid coordination. Using GPU-level telemetry from the MIT Supercloud dataset, we show that 88% of the squared five-minute changes in aggregate GPU power arise from fluctuations within running jobs, motivating a bottom-up forecasting approach. We propose a bottom-up predictor-corrector (BUPC) framework that combines a quantile PatchTST with an adaptive cross channel corrector to forecast individual GPU power trajectories and aggregate demand. Using 30 days of telemetry and six held out test days, BUPC achieves mean absolute errors of 1.3% and 2.1% of average GPU load at 5- and 30-minute horizons, respectively. Compared with a Long Short-Term Memory (LSTM) baseline, BUPC reduces mean absolute scaled error (MASE) by 9.5% and 3.9% at these horizons and improves upon a zero-shot foundation model by 5.5% at 30 minutes. The forecasts
    
[^28]: 从感知到行动：99%的准确率，却依然是错误的决策？

    From Sensing to Action: 99 Percent Accurate, and Still the Wrong Decision?

    [https://arxiv.org/abs/2612.15331](https://arxiv.org/abs/2612.15331)

    该论文提出五步“证据阶梯”框架，论证感知准确率并非可穿戴干预系统的充分评判标准——准确率是传感器的属性而信任是决策的属性，并以五种PPG血糖估计方法在4626名参与者的独立数据集上R²<0、但估计值却100%落入临床可接受区域为例，揭示了常见的评估陷阱。

    

    可穿戴计算机越来越不仅能够识别身体上和身体周围发生的事情，还能据此采取行动：呼救、提供健康建议并进行干预。在本文中，我认为仅凭感知准确率并不足以作为此类系统的评判标准，因为准确率是传感器的属性，而信任是决策的属性。我提出了一个由五个步骤组成的“证据阶梯”——信号保真度、跨X泛化、决策效用、干预有效性和结果相关性——并通过来自文献以及我们在TECO/KIT自身工作的实例表明，通过某一步骤并不意味着为下一步做好了准备。其中一个例子是我们在4626名参与者上对五种基于PPG（光电容积描记法）的血糖估计方法的重新评估：在独立数据集上测试时，所有五种方法的R²均小于0，而它们的估计值却有100%仍落入Clarke误差网格中临床可接受的A和B区域。我还讨论了典型的评估陷阱。

    arXiv:2612.15331v1 Announce Type: new  Abstract: Wearable computers increasingly not only recognize what happens on and around the body, but act on it: they call for help, give health advice and intervene. In this paper I argue that sensing accuracy alone is not a sufficient criterion for such systems, because accuracy is a property of the sensor, while trust is a property of the decision. I propose an evidence ladder of five steps - signal fidelity, cross-X generaliza-tion, decision utility, intervention efficacy and outcome relevance - and show with examples from the literature and from our own work at TECO/KIT that passing one step does not imply readiness for the next. One example is our re-evaluation of five PPG-based glucose estimation methods on 4626 participants: tested on an independent dataset, all five methods reached R^2 < 0, while 100% of their estimates still fell into the clinically acceptable zones A and B of the Clarke error grid. I discuss typical evaluation pitfalls 
    
[^29]: 余切缓存：面向循环语言模型的快速且可认证的多余切微分

    Cotangent Caching: Fast and Certified Many-Cotangent Differentiation for Recurrent Language Models

    [https://arxiv.org/abs/2612.15311](https://arxiv.org/abs/2612.15311)

    CotCache通过显式缓存并复用低秩更新循环层的固定主值拉回算子，将数千个余切向量的微分提取速度提升4倍，在27B循环语言模型上实现每提示83.6秒完成5,120个余切提取。

    

    许多模型分析工作负载需要在单次前向执行中评估数千个向量-雅可比积（VJP）。标准的反向模式自动微分在这种场景下扩展性很差；例如，在27B参数的循环语言模型上拟合雅可比透镜时，由于需要冗余地重建循环反向状态，每个提示需要336秒。为解决这一瓶颈，我们提出CotCache，一个显式物化并复用低秩更新循环层的固定主值拉回（fixed-primal pullback）的执行引擎。通过将每个循环核心编译为可通过批量GEMM应用的结构化算子，CotCache采用无图、以层为主的扫描方式同时传播512个余切向量，且仅保持一个块边界处于活跃状态。实验表明，CotCache在H200 GPU上以每提示83.6秒的速度完成了5,120个余切向量的提取，相比参考实现实现了4.0倍加速，并优于截断（摘要原文在此处截断）。

    arXiv:2612.15311v1 Announce Type: new  Abstract: Many model-analysis workloads require evaluating thousands of vector-Jacobian products (VJPs) on a single forward execution. Standard reverse-mode automatic differentiation scales poorly in this regime; for instance, fitting the Jacobian lens on a 27B recurrent language model takes 336 seconds per prompt due to the redundant reconstruction of recurrent backward states. To resolve this bottleneck, we propose CotCache, an execution engine that explicitly materializes and reuses the fixed-primal pullbacks of low-rank-update recurrent layers. By compiling each recurrent core into a structured operator applied via batched GEMMs, CotCache employs a graph-free, layer-major sweep to propagate 512 cotangents simultaneously, keeping only one block boundary live. Empirically, CotCache completes a 5,120-cotangent extraction in 83.6 seconds per prompt on an H200 GPU, achieving a 4.0x speedup over the reference implementation and outperforming the str
    
[^30]: 激活引导与语言模型采样的动力学

    Activation Steering and the Dynamics of Language Model Sampling

    [https://arxiv.org/abs/2612.15310](https://arxiv.org/abs/2612.15310)

    本文首次从理论上分析激活引导对语言模型生成文本的影响，证明采样文档的词频演化可由一个确定性常微分方程近似，其平衡点刻画了极限词频及其随引导强度的变化规律。

    

    激活引导通过在推理阶段修改语言模型的残差流来促进目标行为。一种常见方法是从对比样本在潜在空间中的均值之差来确定引导方向，然后在生成过程中将该方向的缩放版本加入残差流。本文首次对引导机制如何改变生成文本进行了理论分析。通过用经验词频向量来表示采样得到的文档，我们证明其演化过程可以很好地被一个确定性常微分方程（ODE）近似。对于不带位置编码的单层Transformer，我们显式地推导出了该ODE，并给出了近似误差的非渐近界。我们证明该ODE的平衡点刻画了文档长度增长时的极限词频，并描述了这些平衡点如何随引导强度变化。我们的分析解释了大规模……（摘要原文在此处截断）

    arXiv:2612.15310v1 Announce Type: new  Abstract: Activation steering modifies a language model's residual stream at inference time to promote a target behavior. A common approach identifies a steering direction from the difference between the latent-space means of contrastive examples, then adds a scaled version of this direction to the residual stream during generation. In this paper, we propose the first theoretical analysis of how steering changes generated text. Representing a sampled document by its empirical token-frequency vector, we show that its evolution is well-approximated by a deterministic Ordinary Differential Equation (ODE). For a one-layer transformer without positional encoding, we derive the ODE explicitly and provide a non-asymptotic bound on the approximation error. We show that the ODE equilibria characterize the limiting token frequencies as the document length grows, and describe how these equilibria change with steering strength. Our analysis explains how large
    
[^31]: 每个基学习器都应拥有独特特征：基于音频的发育健康筛查中的可解释堆叠泛化

    Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening

    [https://arxiv.org/abs/2612.15285](https://arxiv.org/abs/2612.15285)

    论文提出了每个基学习器拥有独特特征的新颖可解释堆叠泛化框架，并以此为核心构建了端到端的AI辅助幼儿发育健康语音筛查系统SABAY。

    

    学习障碍和沟通障碍分别影响着全球约5%和8-9%的儿童，然而由于难以获得发育及联合健康领域专家的服务，许多儿童仍未被识别。在菲律宾，公共教育系统中61%的残障学生缺乏正式诊断，三分之二的教师表示缺乏筛查学生的足够培训，且实际条件的限制也阻碍了专家的部署。为应对这些挑战，我们与专家合作共同开发了SABAY（利用基于AI的辅助手段对幼儿进行筛查），这是一个端到端的AI辅助筛查系统：通过一个经过专家验证的游戏化应用程序收集儿童的语音，采用一种新颖的可解释堆叠泛化框架对录音进行分析，并通过交互式仪表板可视化筛查结果，以便有针对性地部署专家资源。与传统的堆叠方法不同，所提出的

    arXiv:2612.15285v1 Announce Type: new  Abstract: Learning and communication disorders affect approximately 5% and 8-9% of children worldwide, respectively, yet many remain unidentified due to limited access to developmental and allied health specialists. In the Philippines, 61% of students with disabilities in the public education system lack formal diagnoses, two out of three teachers report insufficient training to screen students, and practical constraints limit specialist deployment. To address these challenges, in partnership with specialists, we co-developed SABAY (Screening using AI-Based Assistance for Young Children), an end-to-end AI-assisted screening system that collects children's speech through a specialist-validated gamified application, analyzes recordings using a novel interpretable stacked generalization framework, and visualizes screening results through an interactive dashboard for targeted specialist deployment. Unlike conventional stacking approaches, the proposed
    
[^32]: 基于干净模型状态授权智能体工具调用

    Authorizing Agent Tool Calls on Clean Model State

    [https://arxiv.org/abs/2612.15274](https://arxiv.org/abs/2612.15274)

    该论文提出Escrow系统，利用会话读取任何不可信数据之前的干净模型状态，仅对照用户原始请求来验证工具调用的目标参数（如收件人、文件路径），从而在不中断合法调用、不频繁打扰用户的情况下防御间接提示注入攻击。

    

    大型语言模型（LLM）智能体会阅读由第三方撰写的电子邮件、文档和网页，然后以用户的权限调用工具，例如发送邮件或转账。隐藏在这些内容中的指令，即所谓的“间接提示注入”，可以将这些工具调用变成针对用户的攻击。构建在智能体框架内部的防御机制会把框架本身加入可信计算基，且其规则迫使人们做出艰难取舍：要么在首次读取不可信内容后阻止所有合法调用，要么对每一次调用都询问用户，要么让模型在攻击者可控的文本上判断每次调用。我们观察到，工具调用可以基于会话读取任何不可信数据之前的模型状态来进行授权。不可信数据可以决定智能体何时行动以及写入什么内容，而调用的目标（如邮件收件人或文件路径）则可以仅对照用户的请求进行验证。我们构建了Escrow，一个位于LLM服务层中的引用监视器……（原文摘要在此处截断）

    arXiv:2612.15274v1 Announce Type: cross  Abstract: Large language model (LLM) agents read emails, documents, and web pages written by third parties, and then call tools, such as sending email or transferring money, with the user's authority. Instructions hidden in that content, known as indirect prompt injection, can turn these tool calls against the user. Defenses built into agent frameworks add the framework to the trusted computing base, and their rules force a hard choice. They block valid calls after the first untrusted read, ask the user about every call, or let a model judge each call over text the attacker controls.   We observe that a tool call can be authorized on the model state from before the session read any untrusted data. Untrusted data may shape when the agent acts and what it writes, while the targets of a call, such as an email recipient or a file path, can be checked against the user's request alone. We build Escrow, a reference monitor in the LLM serving layer belo
    
[^33]: HarnessWorld：学习前瞻以实现智能体运行框架的高效递归自我改进

    HarnessWorld: Learning to Look Ahead for Efficient Recursive Self-Improvement of Agent Harnesses

    [https://arxiv.org/abs/2612.15249](https://arxiv.org/abs/2612.15249)

    HarnessWorld将智能体框架的修改建模为状态转移，通过多步前瞻对路径排序并仅实际评估最优路径的首个修改，同时在线更新世界模型，从而大幅降低递归自我改进的测试成本并保持预测准确性。

    

    递归自我改进使智能体能够通过修改管理自身行为的软件，来自动化部分运行框架的设计工作。在多个任务上测试候选修改需要反复的模型调用和环境交互，成本高昂。世界模型可以通过在执行前预测修改效果来降低这一成本。然而，单步评分可能低估那些能带来后续收益的修改，而且固定的模型会随着状态和修改分布的变化而失去准确性。我们提出HarnessWorld，它将智能体框架的修改建模为状态转移，并联合预测智能体行为与任务性能。在多步前瞻过程中，HarnessWorld从预测的后续状态中提出后续修改，并根据预测任务分数的加权平均值对路径进行排序。它仅在真实任务上评估得分最高路径的第一个修改，并利用从被接受和被拒绝修改中观察到的转移，在线更新其世界模型。与穷举评估相比，该方法显著降低了测试成本。

    arXiv:2612.15249v1 Announce Type: new  Abstract: Recursive self-improvement allows agents to automate part of harness design by revising the software that governs how they act. Testing candidate edits across tasks requires repeated model calls and environment interactions. A world model could reduce this cost by predicting edit effects before execution. Yet one-step scores can undervalue edits that enable later gains, and a fixed model may lose accuracy as state and edit distributions shift. We introduce HarnessWorld, which models harness edits as state transitions and jointly predicts agent behavior and task performance. During multi-step lookahead, HarnessWorld proposes follow-up edits from predicted successor states and ranks paths by a weighted average of predicted task scores. It evaluates only the first edit of the highest-scoring path on real tasks and updates its World Model online using observed transitions from accepted and rejected edits. Compared with exhaustive evaluation,
    
[^34]: 当教师违反自身规则时：规则约束的在线策略蒸馏

    When a Teacher Contradicts Its Own Rules: Rule-Constrained On-Policy Distillation

    [https://arxiv.org/abs/2612.15222](https://arxiv.org/abs/2612.15222)

    RC-OPD通过利用样本级的规则判断修正教师模型的决策目标，并借助加权伯努利I-投影在对数几率空间中修复教师整体决策与其规则评分之间的矛盾，显著提升了学生模型在多项规则约束任务上的表现。

    

    在线策略蒸馏（OPD）基于教师对学生自身响应的反馈来训练学生模型。在受规则约束的任务中，冻结的教师模型可能对整体决策赋予高概率，却对支持该决策的规则赋予低分数。我们提出规则约束在线策略蒸馏（RC-OPD），利用针对具体样本的规则判断来修正教师模型的决策目标。一种加权伯努利I-投影方法在保留已满足约束的分数的同时，在对数几率空间中修复冲突的分数。在Qwen3-VL（从8B到2B）上的实验表明，在标准OPD基础上添加规则探测器与投影方法，在Hateful Memes、EVADE和ProcessBench三个数据集上分别将AUROC提升了4.42、4.04和1.56个百分点。这三个任务分别涵盖了单一必要条件、“任一满足”策略和“全部满足”步骤等多种规则类型。蒸馏得到的学生模型在推理时仅凭任务提示即可完成作答。

    arXiv:2612.15222v1 Announce Type: new  Abstract: On-policy distillation (OPD) trains a student on teacher feedback for its own responses. In rule-governed tasks, a frozen teacher can assign a high probability to an overall decision while assigning low scores to the rules that support it. We propose Rule-Constrained On-Policy Distillation (RC-OPD), which uses example-specific rule judgments to revise the teacher's decision target. A weighted Bernoulli I-projection preserves scores that already satisfy the constraint and repairs conflicting scores in log-odds space. With Qwen3-VL (8B to 2B), adding rule probes and projection to standard OPD improves AUROC by 4.42, 4.04, and 1.56 percentage points on Hateful Memes, EVADE, and ProcessBench, respectively. The three tasks cover a single necessary condition, any-of policies, and all-of steps. The distilled student answers from the task prompt alone at inference.
    
[^35]: DiZO：面向大语言模型零阶微调的样本异质性感知方向重加权方法

    DiZO: Sample-Heterogeneity-Aware Direction Reweighting for Zeroth-Order Fine-Tuning of Large Language Models

    [https://arxiv.org/abs/2612.15221](https://arxiv.org/abs/2612.15221)

    DiZO提出了一种方向重加权的零阶优化方法，通过跨方向方差区分难样本与易样本，从难样本中估计下降信号、从易样本中估计方向噪声，从而在大语言模型内存受限的微调场景下提升优化可靠性。

    

    使用反向传播微调大语言模型（LLM）会产生高昂的内存成本，限制了其在资源受限的边缘设备上的部署。零阶（ZO）优化作为一种内存高效的替代方案应运而生，因为它避免了存储激活值，仅通过前向计算来估计梯度。然而，现有的ZO方法通常对所有扰动方向一视同仁，尽管在有限的查询预算下，不同方向可能表现出不同的优化可靠性。在本文中，我们提出了DiZO，一种用于ZO优化的方向重加权方法。DiZO利用多个扰动方向诱导的逐样本有限差分矩阵来同时估计样本难度和方向不一致性。它首先使用跨方向方差来识别难样本和易样本。然后，它从难样本中估计下降信号，并从易样本中估计方向噪声……

    arXiv:2612.15221v1 Announce Type: new  Abstract: Fine-tuning large language models (LLMs) with backpropa?gation incurs prohibitive memory cost, limiting its deploy?ment on resource-constrained edge devices. Zeroth-order (ZO) optimization has emerged as a memory-efficient alter?native, as it avoids storing activations and estimates gradi?ents only through forward computation. However, existing ZO methods typically treat all perturbation directions uni?formly, despite the fact that different directions can exhibit different optimization reliability under limited query bud?gets. In this paper, we propose DiZO, a direction reweight?ing method for ZO optimization. DiZO exploits the per?sample finite-difference matrix induced by multiple per?turbation directions to estimate both sample difficulty and directional inconsistency. It first uses cross-direction vari?ance to identify hard and easy examples. Then, it esti?mates descent signals from hard examples and directional noise from easy exam
    
[^36]: OTKnow：衡量大语言模型对运营技术设备的闭卷事实知识

    OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs

    [https://arxiv.org/abs/2612.15217](https://arxiv.org/abs/2612.15217)

    OTKnow是首个由486道题目组成、用于衡量大语言模型对运营技术设备（保护继电器、PLC、核安全仪控、无人机）闭卷事实知识（设置、命令、点表）的基准，并通过oracle-RAG对照条件评估了十一个模型。

    

    在基于大语言模型（LLM）的智能体能够安全地操作和配置运营技术（OT）设备之前，我们需要衡量它们仅凭训练数据对这些设备所具备的基线知识。现有基准采用相近的方法论或应用于类似领域，但在我们审查的基准中，没有一个将可执行的OT设备事实（设置、命令、点表）的闭卷召回与oracle-RAG对照条件相结合。本研究提出了OTKnow基准，包含486个问题，来源于保护继电器/仪表、可编程逻辑控制器（PLC）、核安全仪控系统和无人机等领域的厂商及监管文档。我们在十一个模型上进行了评估，这些模型分为三个层级（小型开放权重模型、中型模型、前沿模型），并在闭卷和oracle-RAG（将正确的支持段落直接附在每个问题上）两种条件下进行测试。表现最好的模型的闭卷准确率……

    arXiv:2612.15217v1 Announce Type: cross  Abstract: Before LLM-based agents can safely operate and configure operational technology (OT) devices, we need to measure their baseline knowledge about those devices from their training data alone. Existing benchmarks use closely related methodology or apply to a similar domain, but none of those reviewed combine closed-book recall of actionable OT device facts (settings, commands, point maps) with an oracle-RAG control condition. This study presents the OTKnow benchmark, consisting of 486 questions sourced from vendor and regulatory documentation across protective relays/meters, programmable logic controllers (PLCs), nuclear safety instrumentation and control, and drones. We ran the evaluation across eleven models, grouped into three tiers (small open-weight, mid, frontier), and under closed-book and oracle-RAG (the correct supporting passage supplied directly with each question) conditions. Closed-book accuracy for the best-performing models
    
[^37]: 伯恩哈德·黎曼，非精确概率学家

    Bernhard Riemann, the Imprecise Probabilist

    [https://arxiv.org/abs/2612.15215](https://arxiv.org/abs/2612.15215)

    本文在非精确概率理论中建立了黎曼假设的新等价表述：存在一个统计估计程序能在整个信度集上一致达到任意规定的精度保证，当且仅当黎曼假设成立。

    

    沿着Broughan工作的思路，我们在非精确概率理论中建立了黎曼假设的一个新的等价表述。我们构造了一个统计实验，其目标是在给定一个由可信总体分布构成的凸集（称为信度集）的情况下，估计在与收集观测数据所用的输入分布不同的另一输入分布下的成功概率。我们既不知道这些分布中哪一个真正描述了总体，也不知道决定成功概率的响应函数；尽管如此，单一程序仍能以任意小的期望绝对误差来估计这一概率，且对信度集中的每个分布均成立。对于任何规定的精度，一个共同的样本量对所有可容许的响应函数都足够，尽管该样本量可能在信度集内随分布而变化。这一保证能够一致地扩展到整个信度集，当且仅当黎曼假设成立。

    arXiv:2612.15215v1 Announce Type: cross  Abstract: In the spirit of Broughan's work, we establish a new equivalent formulation of the Riemann Hypothesis within the theory of imprecise probabilities. We construct a statistical experiment in which the aim is to estimate the probability of success under a different input distribution from the one used to collect the observations, given a convex set of plausible population distributions, called a credal set. We know neither which of these distributions describes the population, nor the response function governing the probability of success; nevertheless, a single procedure can estimate this probability with arbitrarily small expected absolute error, for each distribution in the credal set. For any prescribed accuracy, a common sample size suffices for all admissible response functions, although it may vary across the credal set. This guarantee can be extended uniformly across the entire credal set if and only if the Riemann Hypothesis hold
    
[^38]: 秩方向至关重要：面向持续学习的LoRA方向保留、重分配与再激活

    Rank Directions Matter: Retaining, Reallocating, and Reactivating LoRA Directions for Continual Learning

    [https://arxiv.org/abs/2612.15207](https://arxiv.org/abs/2612.15207)

    该论文提出R³-LoRA，将持续学习中的LoRA适配形式化为时序角色分配问题，通过保留、重分配与再激活共享适配器中的LoRA方向，在全局秩预算下兼顾旧知识保持与面向新任务的可训练容量。

    

    持续学习要求模型从按顺序到来的任务中学习，同时保留从先前任务中获得的知识。低秩适配能够以参数高效的方式适配基础模型，然而按顺序更新共享适配器可能会覆盖先前学到的知识，而不断累积任务特定组件则会增加存储开销，并可能在推理时需要组件路由。在共享适配器内部，LoRA的秩一分解使我们能够从一个持久的方向池中选取固定数量的活跃方向。在这一全局预算下，随着各模块需求的变化，保留重要方向会缩减可训练容量，而停用未被选中的方向则会移除用于评估这些方向与后续任务相关性所需的梯度。我们将持续LoRA形式化为时序角色分配问题，并提出了R³-LoRA，该方法对方向进行保留、重分配与再激活：它保留历史上重要的方向，对活跃的……（原文摘要在此处截断）

    arXiv:2612.15207v1 Announce Type: new  Abstract: Continual learning (CL) requires models to learn from sequential tasks while preserving knowledge acquired from earlier tasks. Low-rank adaptation (LoRA) adapts foundation models parameter-efficiently, yet sequentially updating a shared adapter can overwrite earlier knowledge, whereas accumulating task-specific components increases storage and may require component routing at inference. Within a shared adapter, LoRA's rank-one decomposition lets us select a fixed number of active directions from a persistent pool. Under this global budget, preserving important directions shrinks trainable capacity as module demands shift, while deactivating unselected directions removes the gradients needed to assess their relevance to subsequent tasks. We formulate continual LoRA as temporal role allocation and propose $\mathrm{R}^3$-LoRA, which Retains, Reallocates, and Reactivates directions. It retains historically important directions, scores active
    
[^39]: LORE：学习省略冗余专家

    LORE: Learning to Omit Redundant Experts

    [https://arxiv.org/abs/2612.15200](https://arxiv.org/abs/2612.15200)

    LORE通过在剪枝前的适配训练中为专家分配基于受欢迎程度的差异化路由成本，并将预期路由成本作为辅助损失，使模型学会依赖更少的专家，从而使冗余专家在剪枝后仍能保持性能。

    

    专家剪枝可以降低混合专家模型的内存占用，但当剩余专家尚未做好接管准备时，直接移除专家可能会导致性能下降。我们不仅仅识别可省略的专家，而是旨在通过在剪枝前进行适配使专家变得可省略。为此，我们提出了LORE（Learning to Omit Redundant Experts，学习省略冗余专家），这是一个通过同时考虑专家不可替代性和受欢迎程度——这两个决定专家去留的关键因素——来训练模型依赖更少专家的框架。具体而言，在监督微调过程中，LORE为不同专家分配差异化的路由成本，并根据观察到的激活频率自适应地更新这些成本，为更受欢迎的专家分配更低的成本，同时将预期路由成本作为辅助训练损失引入。与任务损失的联合优化促使可替代的专家将其token转移到能够适应的受欢迎同伴专家上……

    arXiv:2612.15200v1 Announce Type: cross  Abstract: Expert pruning reduces the memory footprint of Mixture-of-Experts (MoE) models, but directly removing experts can degrade performance when the remaining experts are unprepared to take over. Rather than merely identifying dispensable experts, we aim to make experts dispensable through adaptation before pruning. To this end, we introduce LORE (Learning to Omit Redundant Experts), a framework that trains the model to rely on fewer experts by accounting for both expert irreplaceability and popularity, two key factors governing expert retention. Specifically, during supervised fine-tuning, LORE assigns differentiated routing costs across experts and adaptively updates them from observed activation frequencies, giving lower costs to more popular experts, while introducing the expected routing cost as an auxiliary training loss. Joint optimization with the task loss drives replaceable experts to transfer their tokens to popular peers that ada
    
[^40]: 分解自适应2-FWL：基于割点与分离对的高效图表示学习

    Decomposition-Adaptive 2-FWL: Efficient Graph Representation Learning via Cut Vertices and Separation Pairs

    [https://arxiv.org/abs/2612.15180](https://arxiv.org/abs/2612.15180)

    提出DA-2-FWL，通过SPQR分解将稀疏化边界从割点扩展到二顶点分离对，在保持2-FWL表达能力的同时，将每轮计算复杂度从Θ(n³)显著降低至与最大片段规模相关的次立方复杂度。

    

    基于二维Folklore Weisfeiler-Leman细化（2-FWL）的高阶图神经网络在图区分能力上与3-WL相当，并超越了标准消息传递网络，但其每轮需要评估Θ(n³)个“顶点对-枢轴”交互。先前基于块-割结构的稀疏化方法仅利用了单顶点割点，却仍使每个双连通块保持稠密。我们提出分解自适应2-FWL（DA-2-FWL），这是一种规范的稀疏化方法，通过SPQR分解将结构边界从割点扩展至二顶点分离对。该方法在每个类环或三连通片段内部保留完整的“顶点对-枢轴”计算域，通过以共享分隔顶点索引的普通顶点对状态在片段之间传递信息，并利用原始边维持全局连通性。对于具有n个顶点、m条边、最大片段规模为s_max的图，每轮计算仅需O(min{n², s_max(n+m)+m+n})个顶点对交互，总复杂度为O(min{n³, s_max²(n+m)+m+n})

    arXiv:2612.15180v1 Announce Type: new  Abstract: Higher-order graph neural networks based on 2-dimensional Folklore Weisfeiler--Leman refinement (2-FWL) match 3-WL in graph-distinguishing power and exceed standard message-passing networks, but evaluate $\Theta(n^3)$ pair--pivot interactions per round. Prior block--cut sparsification (Co-Sparsify) exploits one-vertex cut vertices yet leaves every biconnected block dense. We introduce \textbf{Decomposition-Adaptive 2-FWL} (\textbf{DA-2-FWL}), a canonical sparsification that extends structural boundaries to two-vertex separation pairs via the SPQR decomposition. It retains complete pair--pivot domains inside each cycle-like or triconnected piece, communicates across pieces through ordinary pair states indexed by shared separator vertices, and uses original edges for global connectivity. With $n$ vertices, $m$ edges, and largest piece $s_{\max}$, one round uses $O(\min\{n^2,s_{\max}(n+m)+m+n\})$ pairs and $O(\min\{n^3,s_{\max}^{2}(n+m)+m+n
    
[^41]: 分离模糊性与无知：通过不确定性降低解释数据影响

    Separating Ambiguity from Ignorance: Explaining Data Influence by Uncertainty Reduction

    [https://arxiv.org/abs/2612.15174](https://arxiv.org/abs/2612.15174)

    该论文提出将数据归因视为不确定性降低问题，把训练样本对查询的影响分解为认知性（问题结构信息）和偶然性（答案模糊性）两个分量，并通过闭式拉普拉斯近似扩展影响函数实现高效计算。

    

    数据归因量化了单个训练样本对模型预测的贡献。我们从不确定性降低的角度来处理这一问题：我们将训练样本对某个查询的影响度量为其被移除后所引起的预测不确定性变化。我们将这一变化分解为认知性部分（反映该样本向模型提供了多少关于问题结构的信息）和偶然性部分（反映该样本向模型提供了多少关于查询备选答案之间模糊性的信息）。我们通过留一法重训练定义了总影响、偶然性影响和认知性影响，并推导出扩展影响函数的闭式拉普拉斯近似。在合成问题、CIFAR-10上的ResNet-9以及在Wikipedia上训练的GPT-2语言模型上的实验表明，这些分量承载着显著不同的信号。最值得注意的是，我们发现对于模糊性查询，偶然性影响和认知性影响

    arXiv:2612.15174v1 Announce Type: new  Abstract: Data attribution quantifies the contribution of individual training examples to a model's predictions. We approach this problem from the angle of uncertainty reduction: we measure the influence of a training example on a query as the change in predictive uncertainty that its removal causes. We decompose this change into an epistemic part, reflecting how much the example informs the model about the structure of a problem, and an aleatoric part, reflecting how much it informs the model about ambiguity between alternative answers to a query. We define the total, aleatoric, and epistemic influences through leave-one-out retraining and derive closed-form Laplace approximations that extend influence functions. In synthetic problems, a ResNet-9 on CIFAR-10, and a GPT-2 language model trained on Wikipedia, we find that the components carry substantially different signals. Most notably, we find that for ambiguous queries, the aleatoric and episte
    
[^42]: FAIRER：基于表示的分类器与原始信号先验的多传感器时间序列对比学习假负例挖掘方法

    FAIRER: False-Negative Mining with Representation-based Classifiers and Raw-signal Priors for Multi-sensor Time Series Contrastive Learning

    [https://arxiv.org/abs/2612.15171](https://arxiv.org/abs/2612.15171)

    该论文提出FAIRER方法，通过结合基于表示的二元分类器与轻量级原始信号先验，为多传感器时间序列对比学习可靠地挖掘假负例。

    

    由于标注成本高昂，对比学习被广泛应用于从无标签的多传感器时间序列数据中学习表示。然而，时间维度、传感器内以及传感器间的对比方法往往忽视了假负例问题，即被分配的“负例”实际上与“锚点”共享相似的语义模式。现有方法要么依赖于不断变化的表示相似性，要么依赖于特定属性的原始信号先验，这限制了可靠的假负例选择。因此，我们提出了一种利用基于表示的分类器和原始信号先验的假负例挖掘方法（FAIRER）。FAIRER为每个对比目标使用基于表示的二元分类器来识别潜在的假负例，从而避免了固定的相似性阈值。此外，该方法还引入了一种计算轻量的原始信号先验，以提供独立于表示的证据。通过要求分类器与信号先验之间的一致性，该方法能够更可靠地识别假负例。

    arXiv:2612.15171v1 Announce Type: cross  Abstract: Due to high annotation costs, contrastive learning is widely used to learn representations from unlabelled multi-sensor time series data. However, temporal, intra-sensor, and inter-sensor contrastive methods often overlook the false-negative problem where the assigned "negatives" actually share similar semantic patterns with "anchors". Existing methods either rely on evolving representation similarities or on property-specific raw-signal priors, limiting reliable false-negative selection. Therefore, we propose a false-negative mining method using representation-based classifiers and raw-signal priors (FAIRER). FAIRER uses representation-based binary classifiers for each contrastive objective to identify potential false negatives, avoiding fixed similarity thresholds. A computationally lightweight raw-signal prior is also introduced to provide representation-independent evidence. By requiring agreement between the classifier and signal-
    
[^43]: 当门控阻断上下文时：多模态模型中的微弱视觉输入

    When Gates Block Context: Faint Visual Inputs in Multimodal Models

    [https://arxiv.org/abs/2612.15170](https://arxiv.org/abs/2612.15170)

    该研究揭示了多模态门控语言模型中微弱视觉输入会引发高达23个数量级的梯度爆炸，其关键决定因素是当前token门控值——SiLU或线性门控会关闭并阻断历史上下文从而放大梯度，而sigmoid门控保持半开即可立即恢复，恢复前向门控值可消除绝大部分梯度放大。

    

    添加视觉监督会重塑门控语言模型的梯度，我们探究这种重塑发生在哪里。将一个视觉输入缩小到趋近于零，会使其答案损失梯度提升高达23个数量级，然而十三个已发布的多模态模型检查点对此响应截然不同。一些模型在第一个块中就恢复了残差尺度，而另一些则停留在归一化下限附近，直到后续的上下文混合块才恢复。当前token门控值决定了这种分化：SiLU或线性门控在输入缩小时会关闭，阻断历史上下文并放大梯度，而sigmoid门控则保持半开状态并立即恢复，这一模式在我们测试的所有四种读取算子中均成立。恢复前向门控值可以消除高达20个数量级的梯度放大，而仅切断其导数最多只能消除5个数量级。由于视觉特征在依赖图像的位置进入共享解码器，同样的崩溃现象也会……

    arXiv:2612.15170v1 Announce Type: new  Abstract: Adding visual supervision reshapes the gradients of a gated language model, and we ask where. Shrinking one visual input toward zero raises its answer-loss gradient by up to twenty-three orders of magnitude, yet thirteen released multimodal checkpoints respond very differently. Some recover residual scale in the first block, while others stay near the normalization floor until a later context-mixing block. The value of the current-token gate organizes this split. A SiLU or linear gate closes as the input shrinks, blocks the historical context and amplifies the gradient, whereas a sigmoid gate stays half open and recovers at once, a pattern that holds across all four readout operators we test. Restoring the forward gate value removes up to twenty orders of magnitude of the amplification, against at most five for cutting its derivative. Because a visual feature enters the shared decoder at an image-dependent position, the same collapse als
    
[^44]: fpsketch：面向计数指纹的GPU友好型最小-最大Tanimoto相似度计算方法

    fpsketch: GPU-friendly min-max Tanimoto similarity for count fingerprints

    [https://arxiv.org/abs/2612.15163](https://arxiv.org/abs/2612.15163)

    本文提出fpsketch方法，通过结合CountSketch与计数的一元编码，将计数指纹映射为固定大小稠密向量，使其min-max Tanimoto相似度可通过GPU上一次稠密矩阵乘法进行无偏估计，误差仅取决于草图维度而不受子结构数量影响。

    

    分子指纹将分子表示为子结构的稀疏高维向量，通常使用Tanimoto相似度进行比较。对于二值指纹，Tanimoto相似度可以用点积形式表示，因此所有两两相似度可以通过GPU上的一次矩阵乘法计算得到。然而，对于计数指纹，标准的最小-最大（min-max）形式的Tanimoto相似度没有这样的表达方式，将点积公式直接应用于计数会得到不同的相似度。本文提出了fpsketch，它将CountSketch与计数的一元编码相结合，把每个指纹映射为固定大小的稠密向量，其点积是min-max Tanimoto相似度中相关量的无偏估计。所得相似度的误差随草图维度d的增大而减小，且不会随指纹中子结构数量的增加而增长。实验表明，fpsketch位于精度与效率权衡的帕累托前沿上。

    arXiv:2612.15163v1 Announce Type: new  Abstract: Molecular fingerprints represent a molecule as a sparse, high-dimensional vector of substructures, and are usually compared using Tanimoto similarity. For binary fingerprints, Tanimoto similarity can be written in terms of dot products, so all pairwise similarities can be computed with a single matrix multiplication on a GPU. For count fingerprints, however, the standard min-max form of Tanimoto similarity has no such formulation, and applying the dot-product formula to counts gives a different similarity. In this paper we introduce fpsketch, which combines CountSketch with a unary encoding of counts to map each fingerprint to a fixed-size dense vector whose dot products are unbiased estimates of the quantities in min-max Tanimoto similarity. The error of the resulting similarities shrinks with the sketch dimension $d$, and does not grow with the number of substructures in the fingerprint. Experimentally, fpsketch lies on the Pareto fron
    
[^45]: 统一内存上的专家分层：在 128 GB GPU 工作站上运行 188 GB 的混合专家模型

    Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation

    [https://arxiv.org/abs/2612.15161](https://arxiv.org/abs/2612.15161)

    提出在 Strata 引擎中实现单副本专家分层机制，通过 SSD 直读、GPU 就地读取和提前一层的路由预测，在仅有 128 GB 统一内存的 GPU 工作站上以 30 tokens/s 的速度运行 188 GB 的混合专家大模型。

    

    arXiv:2612.15161v1 公告类型：cross 摘要：Qwen3.8-Flash-Next 混合专家（MoE）模型的 188 GB 8-bit 版本超出了 DGX Spark 上 128 GB 的统一内存容量。虽然每个 token 只会激活一小部分专家，但从 SSD 获取专家权重可能导致 GPU 闲置。由于 CPU 和 GPU 共享 DRAM 带宽，专家的第二份副本还会挤掉其他专家的缓存空间。我们在 Strata 引擎中实现了单副本专家分层机制：在解码过程中，每个缓存的专家在 DRAM 中仅占据一个位置，GPU 计算所有被路由到的专家。当 GPU 计算某一层的常驻专家时，无缓冲读取将缺失的专家直接从 SSD 读入注册的宿主内存槽位，GPU 可就地（in place）读取这些数据。下一层的路由预测会提前一层启动读取。在 60% 的专家常驻内存并启用多 token 预测（MTP）草稿的情况下，该分层方案实现了 30.0 tokens/s 的解码速度，内存占用为 82 GiB（不使用草稿时为 17.6 tokens/s）。我们测得的可比最快精确 Strata 0.2.6 配置……

    arXiv:2612.15161v1 Announce Type: cross  Abstract: The 188 GB 8-bit version of the Qwen3.8-Flash-Next mixture-of-experts model exceeds the 128 GB of unified memory on a DGX Spark. Each token uses only a fraction of the experts, but fetching them from SSD can leave the GPU idle. The CPU and GPU share DRAM bandwidth, and a second copy of an expert displaces another. We implemented a single-copy expert tier in the Strata engine. During decoding, each cached expert occupies one location in DRAM, and the GPU computes every routed expert. While the GPU computes a layer's resident experts, unbuffered reads bring the missing ones directly from the SSD into registered host slots that the GPU can read in place. Next-layer routing prediction starts reads one layer early. With 60% of the experts resident and multi-token prediction (MTP) drafts enabled, our tier decoded at 30.0 tokens/s and used 82 GiB (17.6 tokens/s without drafts). The fastest exact Strata 0.2.6 configuration we measured at compa
    
[^46]: RFspkSSM：用于高效雷达目标识别的脉冲状态空间模型

    RFspkSSM: Spiking State Space Models for Efficient Radar Target Recognition

    [https://arxiv.org/abs/2612.15153](https://arxiv.org/abs/2612.15153)

    提出面向雷达的脉冲状态空间模型RFspkSSM，通过结合可训练神经元参数化与稳定性约束振荡动力学的二阶振荡模型，在十个雷达基准数据集上实现了高效的雷达目标识别。

    

    脉冲神经网络与状态空间模型为高效序列处理提供了互补的方法，将稀疏的事件驱动计算与可扩展的长程建模相结合，且不依赖序列长度的二次复杂度。现有的脉冲状态空间模型主要集中于通用序列建模，在雷达感知与信号处理领域的探索较为有限。我们提出了面向雷达的脉冲状态空间模型（RFspkSSM），其核心是二阶振荡脉冲状态空间模型（OscSpikeSSM），该模型将可训练的神经元参数化与受稳定性约束的振荡动力学相结合。针对雷达感知，核心模型进一步扩展至结构化点云、多视角热力图以及雷达-惯性测量单元（IMU）联合表示，涵盖活动与手势识别、三维人体与手部姿态估计以及原始FMCW信号处理等应用。在十个基准数据集上，RFspkSSM以高效的计算方式超越了基线方法。

    arXiv:2612.15153v1 Announce Type: new  Abstract: Spiking neural networks and state-space models offer complementary approaches to efficient sequence processing, combining sparse event-driven computation with scalable long-range modelling without quadratic dependence on sequence length. Existing spiking state-space models focus largely on generic sequence modelling, with limited exploration in radar sensing and signal processing. We propose radar-oriented spiking state-space models (RFspkSSM), built around a second-order oscillatory spiking state-space model (OscSpikeSSM) that combines trainable neuronal parameterisations with stability-constrained oscillatory dynamics. For radar sensing, the core extends to structured point clouds, multi-view heatmaps, and radar-IMU representations spanning applications such as activity and gesture recognition, 3D human and hand pose estimation, and raw FMCW signal processing. Across ten benchmark datasets, RFspkSSM efficiently outperform baselines. Mo
    
[^47]: 面向激光雷达分布外检测的评分器约束残差特征自适应

    Scorer-Constrained Residual Feature Adaptation for LiDAR Out-of-Distribution Detection

    [https://arxiv.org/abs/2612.15134](https://arxiv.org/abs/2612.15134)

    提出一种评分器约束的残差特征自适应框架（RFA），通过冻结骨干网络、语义头和OOD评分器，仅利用零初始化特征残差与去偏离群值暴露策略，在不损害语义分割且几乎不增加参数的前提下高效改进激光雷达分布外检测。

    

    逐点三维激光雷达分布外检测能够识别未知危险，从而保障自动驾驶的安全，然而在不损害语义分割性能或不重复特征提取的前提下改进预训练检测器仍然具有挑战性。冻结骨干网络和语义头可以保留语义信息，但这使得自适应过程面临由传感机制引起的几何不完整性，以及来自有偏合成离群值暴露的协变量捷径问题。我们提出残差特征自适应，这是一种评分器约束框架，它同时冻结OOD评分器，仅通过在评分器输入处引入零初始化的特征残差来改进异常检测。RFA将上下文适配器（通过并行空洞稀疏卷积聚合多尺度三维上下文）与去偏离群值暴露相结合，后者利用距离感知放置、距离缩放和反射率重采样来抑制空间和属性捷径。在NDP和LIDO基准数据集上，RFA仅增加0.27–0.35M参数（摘要截断）。

    arXiv:2612.15134v1 Announce Type: new  Abstract: Point-wise 3D LiDAR out-of-distribution (OOD) detection identifies unknown hazards for safe autonomous driving, yet improving pretrained detectors without degrading semantic segmentation or duplicating feature extraction remains challenging. Freezing the backbone and semantic head preserves semantics, but leaves adaptation facing sensing-induced geometric incompleteness and covariate shortcuts from biased synthetic Outlier Exposure (OE). We propose Residual Feature Adaptation (RFA), a scorer-constrained framework that also freezes the OOD scorer, refining anomaly detection solely via zero-initialized feature residuals at the scorer's input. RFA couples a Context Adapter---aggregating multi-scale 3D context via parallel dilated sparse convolutions---with Debiased OE, which uses range-aware placement, distance scaling, and reflectance resampling to suppress spatial and attribute shortcuts. Across NDP and LIDO, RFA adds only 0.27--0.35\,M p
    
[^48]: MIRA：基于自适应视觉令牌的多模态交错推理

    MIRA: Multimodal Interleaved Reasoning with Adaptive Visual Tokens

    [https://arxiv.org/abs/2612.15131](https://arxiv.org/abs/2612.15131)

    MIRA提出了一种新颖的多模态推理框架，通过从视觉基础模型蒸馏的连续视觉潜空间令牌来增强文本词汇表，使生成序列能够在文本与视觉令牌之间自适应交错，从而突破视觉-语言模型在细粒度视觉感知任务上的性能瓶颈。

    

    视觉-语言模型（VLMs）已经展现出卓越的语义理解能力。然而，它们对离散语言令牌的依赖从根本上限制了其在需要细粒度感知理解的以视觉为中心的任务上的性能，例如空间定位、深度估计和精细的视觉识别。潜空间推理的最新进展试图通过在连续空间中操作来缓解这一问题。然而，当前的潜空间方法要么缺乏有意义的视觉表示，要么采用固定的推理模板，无论输入任务如何都生成预定数量的视觉令牌。为了克服这些限制，我们提出了MIRA（基于自适应视觉令牌的多模态交错推理），这是一种新颖的框架，它通过从视觉基础模型中蒸馏得到的连续视觉潜空间令牌来增强传统的文本词汇表。我们生成的序列在文本令牌与视觉令牌之间无缝交替……

    arXiv:2612.15131v1 Announce Type: cross  Abstract: Vision-Language Models (VLMs) have demonstrated remarkable semantic understanding. Yet, their reliance on discrete linguistic tokens fundamentally bottlenecks performance on vision-centric tasks that demand fine-grained perceptual understanding, such as spatial localization, depth estimation, and detailed visual recognition. Recent advances in latent reasoning attempt to mitigate this by operating in continuous spaces. However, current latent methods either lack meaningful visual representations or adopt fixed reasoning templates that generate a predetermined set of visual tokens regardless of the input task. To overcome these limitations, we propose MIRA (Multimodal Interleaved Reasoning with Adaptive Visual Tokens), a novel framework that augments the conventional text vocabulary with continuous visual latent tokens distilled from vision foundation models. Our generated sequences seamlessly alternate between text and visual tokens, f
    
[^49]: AGX Cave：一个面向自主重型机械与移动机器人的基于物理的学习框架

    AGX Cave: A Physics-Based Learning Framework for Autonomous Heavy Machinery and Mobile Robots

    [https://arxiv.org/abs/2612.15111](https://arxiv.org/abs/2612.15111)

    AGX Cave 是一个基于物理的机器人学习框架，它将可复用的物理仿真模型与场景、任务和学习工作流分离，支持重型机械和移动机器人在涉及可变形地形等复杂物理环境中的强化学习与模仿学习。

    

    在复杂物理环境中运行的机器人的机器学习需要对耦合动力学、接触以及材料变形进行仿真。然而，将这些模型集成到学习环境中，需要同时具备计算物理和机器人学两方面的专业知识。AGX Cave 是一个将基于物理的仿真与可配置的机器人学习环境相连接的框架。该框架构建于 AGX Dynamics 和 OpenPLX 之上，将可复用的物理模型和机器人资产与场景组合、任务定义以及学习工作流相互分离。该框架支持铰接式机械与物体及可变形地形进行交互，并通过强化学习和模仿学习在从机器人操作与移动、林业、空间机器人到挖掘等各类应用中进行了展示。在仿真中，挖掘实验展示了土壤特性如何影响学习到的铲斗装填行为和岩石捕获成功率。对于重复的卡车装载任务，（摘要在此处截断）

    arXiv:2612.15111v1 Announce Type: cross  Abstract: Robot learning for machines operating in complex physical environments requires simulation of coupled dynamics, contact, and material deformation. Integrating such models into learning environments, however, demands expertise in both computational physics and robotics. AGX Cave is a framework that connects physics-based simulation with configurable robot-learning environments. Built on AGX Dynamics and OpenPLX, it separates reusable physical models and robot assets from scene composition, task definitions, and learning workflows. The framework supports articulated machines interacting with objects and deformable terrain, as illustrated through RL and imitation learning in applications ranging from robotic manipulation and locomotion to forestry, space robotics, and excavation. In simulation, excavation experiments show how soil properties affect learned bucket-filling behaviour and rock-capturing success. For repeated truck loading, a 
    
[^50]: 仅从位置数据学习仅势能哈密顿神经网络

    Learning Potential-Only Hamiltonian Neural Networks from Position-Only Data

    [https://arxiv.org/abs/2612.15103](https://arxiv.org/abs/2612.15103)

    提出仅势能哈密顿神经网络（P-HNNs），只需位置轨迹数据，通过三次样条拟合恢复加速度，并将质量作为固定参数、仅用神经网络学习势能，从而突破传统哈密顿神经网络需要动量输入的限制。

    

    哈密顿神经网络通常需要同时以位置和动量作为输入。然而在许多实际场景中，只能观测到位置轨迹。为了恢复哈密顿形式所需的速度和加速度，我们对每条观测轨迹拟合自然三次样条，并在内部节点处求其一阶和二阶导数。此外，绝大多数经典哈密顿系统是可分的且具有线性动量，因此动能完全由一小部分恒定质量决定。为此，我们提出了仅势能哈密顿神经网络（P-HNNs），其中这些质量被视为固定参数，而神经网络仅用于表示势能。该网络通过将哈密顿方程所隐含的加速度与样条导出的目标加速度相匹配来进行训练。由于动能是解析的，该模型包含……（原文在此处截断）

    arXiv:2612.15103v1 Announce Type: new  Abstract: Hamiltonian neural networks typically require both positions and momenta as inputs. In many practical settings, however, only position trajectories are observed. To recover the velocities and accelerations required by a Hamiltonian formulation we fit a natural cubic spline to each observed trajectory and evaluate its first and second derivatives at interior knots. In addition, the great majority of classical Hamiltonian systems are separable and possess linear momenta, so that the kinetic energy is completely determined by a small set of constant masses. We therefore introduce Potential-only Hamiltonian Neural Networks (P-HNNs), in which those masses are treated as fixed parameters and a neural network is used solely to represent the potential energy. The network is trained by matching the accelerations implied by Hamilton's equations to the spline-derived target accelerations. Because the kinetic energy is analytic, the model contains f
    
[^51]: 多智能体强化学习中参数共享的结构感知梯度冲突缓解框架

    A Structure-Aware Gradient Conflict Mitigation Framework for Parameter Sharing in Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.15094](https://arxiv.org/abs/2612.15094)

    该论文提出了AL-GCM-MARL框架，通过自适应层定位与张量级冲突解决来利用梯度冲突的结构模式，从而缓解多智能体强化学习中参数共享引发的优化干扰问题。

    

    参数共享在多智能体强化学习中被广泛应用。然而，参数共享通过强制异构的梯度更新相同的参数，将不同智能体的优化过程耦合在一起，这可能引发冲突性的优化干扰并导致次优学习。在本文中，我们分析了多智能体强化学习中的梯度冲突，并揭示了几个关键的结构模式：冲突在层和张量层面呈现局部化分布，易发生冲突的区域在训练过程中动态变化，而全网聚合可能会掩盖细粒度的干扰。基于这些观察，我们提出了AL-GCM-MARL，一个通用的结构感知梯度冲突缓解框架，通过自适应层定位和张量级冲突解决来利用冲突结构。该框架兼容不同的冲突解决算子，并且同时适用于价值分解类和策略梯度类的多智能体强化学习方法。大量的（摘要在此处被截断）

    arXiv:2612.15094v1 Announce Type: new  Abstract: Parameter sharing (PS) is widely used in multi-agent reinforcement learning (MARL). However, PS couples different agent-wise optimization processes by forcing heterogeneous gradients to update the same parameters, which can induce conflicting optimization interference and suboptimal learning. In this paper, we analyze gradient conflicts in MARL and reveal key structural patterns: conflicts are localized across layers and tensors, conflict-prone regions dynamically change during training, and full-network aggregation can obscure fine-grained interference. Motivated by these observations, we propose AL-GCM-MARL, a general structure-aware gradient conflict mitigation framework that exploits conflict structures through adaptive layer localization and tensor-level conflict resolution. The framework is compatible with different conflict resolution operators, and applicable to both value-decomposition and policy-gradient MARL methods. Extensive
    
[^52]: 波恩EEG数据集从来不是为癫痫诊断而设计的

    The Bonn EEG dataset was never designed for epilepsy diagnosis

    [https://arxiv.org/abs/2612.15061](https://arxiv.org/abs/2612.15061)

    波恩EEG数据集并非为癫痫诊断而设计，在其上达到近乎完美准确率的AI模型无法泛化到独立临床队列中新患者的常规头皮脑电图，表明该数据集上的准确率不能预测真实诊断性能。

    

    人工智能（AI）系统常被报道能够以接近完美的准确率从脑电图（EEG）中诊断癫痫，这些结果大多基于波恩大学的一个公开数据集。在该数据集中，健康志愿者的数据通过头皮采集，而癫痫患者的数据通过颅内采集，每组仅五人。我们探究了在此数据集上的准确率能否预测对新患者的诊断性能。研究训练了十个开源模型（包括四个基于特征的分类器和六个深度神经网络，其中有癫痫发作模式网络和transformer），用于区分波恩EEG中的健康数据（A组与B组）和发作间期数据（C组与D组），采用常规的10折交叉验证进行评估，并在来自独立临床队列的十名受试者（五名癫痫患者、五名健康对照）的常规头皮EEG上进行测试。这些模型还在另外20名受试者上训练，并在这些受试者的新数据段上进行测试（即受试者数据泄露，与波恩数据集的做法相同），同时在留出的十名受试者数据上进行测试。

    arXiv:2612.15061v1 Announce Type: new  Abstract: Artificial intelligence (AI) systems are often reported to diagnose epilepsy from EEG with near-perfect accuracy, mostly on one public dataset from Bonn University. In this dataset, healthy volunteers were recorded from the scalp and people with epilepsy intracranially, five per group. We asked whether accuracy on this dataset predicts diagnostic performance in new patients. Ten open-source models (four feature-based classifiers and six deep neural networks, including a seizure-pattern network and a transformer) were trained to separate healthy (sets A and B) from interictal (sets C and D) Bonn EEG, evaluated by customary 10-fold cross-validation, and tested on routine scalp EEG from ten participants (five with epilepsy, five controls) of an independent clinical cohort. The models were also trained on 20 other participants and tested on new segments from these participants (subject leakage, as on Bonn) and on the ten held-out participant
    
[^53]: 激活查表何时能加速可验证推理？

    When Do Activation Lookups Accelerate Verifiable Inference?

    [https://arxiv.org/abs/2612.15055](https://arxiv.org/abs/2612.15055)

    该论文通过将投影重缩放与查表地址生成融合、并将精确激活查表与有限样本文档级风险校准配对，从理论和实验上完整刻画了激活查表在可验证Transformer推理中何时能真正加速（如GELU查表最高达1.85倍热加速），何时会因地址认证、回退重试和张量填充等开销而得不偿失。

    

    当需要构造查表地址或重试超出范围的请求时，激活查表反而可能拖慢可验证Transformer的运行，其开销超过了所节省的算术运算量。我们将投影重缩放与地址生成进行融合，将精确查表与有限样本的文档级风险校准相结合，并在完整证明中分离出三种开销：地址认证、文档级回退和张量填充。在包含32,768个GPT-Neo激活的域内向量上，一种能够推导并认证自身地址的精确GELU查表方法带来了1.85倍的BitZ热加速。在128个token的Stories15M上，融合方法保持了与未融合时一致的15位SiLU logits，并在24篇文章上相比原生Atlas取得了1.12倍的首请求加速和1.13倍的热加速。在16个token的GPT-Neo上，在完全相同的图布局上执行精确GELU查表，在四篇文章上分别取得了与BitZ配对的1.231倍和与Akita配对的1.048倍热加速。在DistilGPT2上，1,664个被校准覆盖的通道共同触发了全部24个（摘要至此截断）

    arXiv:2612.15055v1 Announce Type: cross  Abstract: An activation lookup can slow down a verifiable transformer when constructing its address or retrying an out-of-range request, outweighing the saved arithmetic. We fuse projection rescaling with address generation, pair exact lookups with finite-sample document-level risk calibration, and isolate three costs in full proofs: address certification, document-level fallback and tensor padding. On in-domain vectors of 32,768 GPT-Neo activations, an exact GELU lookup that derives and certifies its address gives a 1.85x warm BitZ speedup. On Stories15M at 128 tokens, fusion preserves the unfused 15-bit SiLU logits and gives 1.12x first-request and 1.13x warm speedups over native Atlas on 24 articles. On GPT-Neo at 16 tokens, exact GELU lookups on an identical graph layout yield paired warm speedups of 1.231x with BitZ and 1.048x with Akita on four articles. On DistilGPT2, 1,664 calibration-covered channels together trigger retries on all 24 h
    
[^54]: 金罐：面向深度强化学习的高效高性能进化策略混合方法

    Pot of Gold: Efficient and Performant Evolutionary Policy Mixtures for Deep Reinforcement Learning

    [https://arxiv.org/abs/2612.15047](https://arxiv.org/abs/2612.15047)

    PoG是一种多策略深度强化学习算法，通过进化元控制器选择策略及基于收益二阶标准差的奖励重缩放方法，在Atari-200M上取得11.7的IQM分数，超越MEME和Dreamer-v3，且仅需单GPU训练11小时并开源代码。

    

    多策略深度强化学习在历史悠久的Atari-57基准测试上取得了最高分数，但由于其需要分布式训练基础设施且代码闭源，这些方法很少被采用。我们提出了Pot of Gold（PoG），一种多策略算法，在Atari-200M基准测试上达到了11.7的人类归一化四分位间距均值（IQM），相比之下MEME为9.5，Dreamer-v3为8.9，同时仅需在单个GPU上训练11小时，并提供了开源代码。PoG结合了两项技术贡献：（i）一个进化元控制器，用于在数据收集过程中选择使用哪种策略（或策略组合）；（ii）一种基于收益二阶标准差的新型奖励重缩放方法，用于平衡不同尺度的策略之间的学习。我们进一步对多策略强化学习进行了分析，发现选择最适合的策略……

    arXiv:2612.15047v1 Announce Type: cross  Abstract: Multi-policy deep reinforcement learning has achieved the highest scores on the long-standing Atari-57 benchmark, yet these methods remain rarely adopted due to their distributed training infrastructure requirement and closed source code. We introduce Pot of Gold (PoG), a multi-policy algorithm that achieves a human-normalized interquartile mean (IQM) of 11.7 on the Atari-200M benchmark, compared to 9.5 for MEME and 8.9 for Dreamer-v3, while training in 11 hours on a single GPU with open-source code available. PoG combines two technical contributions: (i) an evolutionary meta-controller that selects which policy (or combination of policies) to use during data collection, and (ii) a novel reward rescaling method based on the second-order standard deviation of returns, which balances learning across policies with different scales. We further provide analysis of multi-policy RL, finding that both selecting the policy most suitable to the 
    
[^55]: 有限重叠下基于分块分解的异质剂量-反应曲面估计

    Heterogeneous Dose-Response Surface Estimation via Blockwise Decomposition under Limited Overlap

    [https://arxiv.org/abs/2612.15032](https://arxiv.org/abs/2612.15032)

    本文提出基于低维处理子集的分块投影因果曲面方法，实现对全局异质剂量-反应曲面的精确分解，从而克服有限重叠下高维曲面估计困难与部分区域不可识别的问题。

    

    在多个连续处理下估计异质性处理效应具有挑战性，但在各个领域中都十分重要。在多个连续处理下，目标估计量是异质剂量-反应曲面（HDRS），即定义在联合处理空间上的高维因果曲面。现有方法主要致力于提高估计精度，但仍然依赖于整个处理空间上的充分重叠。然而，在有限重叠条件下，学习HDRS之所以困难，不仅是因为估计高维曲面在统计上具有挑战性，还因为曲面的相应部分无法从观测数据中识别出来。为解决这一问题，我们提出了一种结构化的解决方案，该方案基于定义在低维处理子集上的分块投影因果曲面。这些投影曲面实现了对全局HDRS的精确分解。通过对活跃处理施加结构先验……

    arXiv:2612.15032v1 Announce Type: new  Abstract: Estimating heterogeneous treatment effects under multiple continuous treatments is challenging but important across domains. Under multiple continuous treatments, the target estimand is the heterogeneous dose-response surface (HDRS), a high-dimensional causal surface over the joint treatment space. Existing methods mainly aim at improving estimation accuracy while still relying on sufficient overlap over the full treatment space. However, under limited overlap, learning the HDRS is difficult not only because estimating a high-dimensional surface is statistically challenging, but also because the corresponding parts of the surface are not identifiable from observational data. To address this, we propose a structured solution based on blockwise projected causal surfaces defined on low-dimensional treatment subsets. These projected surfaces induce an exact decomposition of the global HDRS. By imposing a structural prior on the active treatm
    
[^56]: 基于强化学习对齐去噪生成模型用于基于结构的药物设计

    Aligning Denoising Generative Models with Reinforcement Learning for Structure-based Drug Design

    [https://arxiv.org/abs/2612.15018](https://arxiv.org/abs/2612.15018)

    提出RL4SBDD-M强化学习框架，通过奖励条件化策略、迭代自蒸馏和混合引导采样策略，在基于结构的药物设计中同时优化结合亲和力与可合成性，取得58.1%的最先进成功率。

    

    去噪生成模型已被证明在基于结构的药物设计（SBDD）中非常有效，然而通过梯度引导或直接偏好优化将其与分子性质对齐时，往往存在价值估计偏差、数据利用效率低下以及离策略等问题。在本文中，我们提出了RL4SBDD，这是一个强化学习框架，从理论上统一了现有的对齐方法，并对它们的局限性进行了形式化刻画。为解决这些局限性，我们提出了RL4SBDD-M，其包含：（1）奖励条件化策略，以避免价值估计并充分利用训练数据；（2）迭代自蒸馏，以缓解离策略问题；（3）混合引导与降噪的采样策略，以提高生成质量与效率。在同时优化结合亲和力和可合成性的情况下，RL4SBDD-M在CrossDocked2020基准上实现了58.1%的最先进成功率。

    arXiv:2612.15018v1 Announce Type: new  Abstract: Denoising generative models have been proven effective in structure-based drug design (SBDD), yet aligning them with molecular properties via gradient guidance or direct preference optimization often suffers from biased value estimation, inefficient data utilization, and off-policy issues. In this paper, we introduce RL4SBDD, a reinforcement learning framework that provides theoretical unification of existing alignment methods and formalization of their limitations. To address these limitations, we propose RL4SBDD-M, comprising (1) a reward-conditioned policy to avoid value estimations and fully leverage training data, (2) iterative self-distillation to mitigate the off-policy problem, and (3) a sampling strategy with mixed guidance and noise reduction to improve generation quality and efficiency. Optimizing for both binding affinity and synthesizability, RL4SBDD-M achieves a state-of-the-art success rate of 58.1\% on the CrossDocked2020
    
[^57]: 多LoRA训练：同步是所有设备都不需要的

    Multi-LoRA Training: Synchronization Is All Devices Don't Need

    [https://arxiv.org/abs/2612.15016](https://arxiv.org/abs/2612.15016)

    MintZero利用LoRA训练中主干冻结、适配器独立的特点，构建了完全消除跨GPU集合通信与同步的异步多LoRA训练系统，让任意空闲GPU可执行任意就绪会话的微批次，并由主机CPU异步完成优化器更新。

    

    并发LoRA微调在共享模型上复用独立的租户会话，然而现有的跨GPU多LoRA系统在在线工作负载上陷入停滞。流水线并行会因末级阶段繁重的词表投影以及各不相同的序列长度而产生流水线空泡，而分片数据并行则会在层屏障处阻塞运行较快的GPU。然而，由于共享主干模型保持冻结且各租户适配器相互独立，每个GPU无需与对等设备同步即可运行批次。

    arXiv:2612.15016v1 Announce Type: cross  Abstract: Concurrent LoRA fine-tuning multiplexes independent tenant sessions over a shared model, yet existing multi-LoRA systems across GPUs stall on online workloads. Pipeline parallelism leaves bubbles from heavy vocabulary projection on the final stage and varying sequence lengths, while sharded data parallelism blocks fast GPUs at layer barriers. However, because the shared backbone stays frozen and tenant adapters are independent, each GPU can run batches without synchronizing with peers.   We present MintZero, an asynchronous multi-LoRA system that eliminates collective communication across GPUs. Each GPU reads base shards from peers without peer participation during compute and offloads compact adapter gradients to host shared memory after each microbatch. Any idle GPU can run any ready session's next microbatch while the host CPU runs optimizer updates asynchronously. While preserving step order per session, MintZero packs requests of 
    
[^58]: 病理组织学全切片图像的无监督组织分割

    Unsupervised Tissue Segmentation of Histopathological Whole Slide Images

    [https://arxiv.org/abs/2612.14987](https://arxiv.org/abs/2612.14987)

    该论文提出了一种无需人工标注的无监督组织分割框架，通过融合主成分分析与局部香农熵，有效解决了低对比度组织（如脂肪组织）分割困难的问题，并能跨组织类型和染色方法良好泛化。

    

    全切片图像（WSI）提供了高度精细的显微信息，但通常达到千兆像素级的分辨率，需要将其细分为更小的图像块以用于下游机器学习任务。WSI还包含大量的背景区域，以及可能由载玻片边缘、灰尘、涂抹或切片与染色差异引起的伪影。因此，有效的组织分割是一项关键的预处理步骤，用于去除非信息性区域，从而减轻计算负担并提高后续分析的鲁棒性。然而，现有方法在低对比度组织区域（如脂肪乳腺组织，其组织外观与背景非常相似）中往往效果不佳。我们提出了一个鲁棒的无监督组织分割框架，该框架无需人工标注，并且能够在不同组织类型和染色方法之间良好泛化。该方法融合了主成分分析（PCA）、局部香农熵等信息。

    arXiv:2612.14987v1 Announce Type: cross  Abstract: Whole slide images (WSIs) provide highly detailed microscopic information but typically reach gigapixel resolution, requiring subdivision into smaller patches for downstream machine learning tasks. WSIs also contain extensive background regions and possibly artefacts arising from slide borders, dust, smearing, or sectioning and staining variability. Effective tissue segmentation is therefore a critical preprocessing step to remove non-informative regions, thereby reducing computational burden and improving the robustness of subsequent analyses. However, existing approaches often fail in low-contrast tissue areas, such as adipose breast tissue, where tissue appearance closely resembles background. We present a robust, unsupervised tissue segmentation framework that requires no manual annotations and generalizes well across tissue types and staining methods. The method integrates principal component analysis (PCA), local Shannon entropy,
    
[^59]: TreeSweeper：面向决策树集成的期望置换特征重要性算法

    TreeSweeper: Expected Permutation Feature Importance for Decision Tree Ensembles

    [https://arxiv.org/abs/2612.14985](https://arxiv.org/abs/2612.14985)

    提出TreeSweeper算法，通过对决策树集成进行从左到右的扫描，高效精确地计算期望置换特征重要性（EPFI），避免了传统随机置换方法需重复多次计算再取平均的做法。

    

    置换特征重要性（PFI）是一种广泛用于决策树集成的可解释性方法。它通过测量随机置换某个特征后预测性能的下降程度来估计该特征的重要性。由于该过程涉及随机置换，实践者通常需要重复计算多次并对结果取平均。理想情况下，应当直接计算期望置换特征重要性（EPFI），即对所有可能置换取平均值。我们的TreeSweeper算法正是高效地针对决策树集成精确完成这一计算。TreeSweeper对模型执行从左到右的扫描：从特征f的所有分裂节点都走左分支开始，逐步将其切换到右分支。这种扫描能够计算出改变特征f的取值后所得到的所有可能预测结果。对于准确率、MSE和R²等评估指标，以及包含T棵树、每棵树K个节点、深度为D的集成模型，TreeSweeper计算……（原文摘要在此处截断）

    arXiv:2612.14985v1 Announce Type: new  Abstract: Permutation feature importance (PFI) is a widely used explainability method for decision tree ensembles. It estimates feature importance by measuring the decrease in predictive performance after randomly permuting a feature. As the process involves random permutations, practitioners often repeat the computation several times and average the results. Ideally, one would instead compute the Expected Permutation Feature Importance (EPFI), the average over all possible permutations. Our TreeSweeper algorithm does exactly that efficiently for decision tree ensembles.   TreeSweeper performs a left-to-right sweep over the model: starting with every split on feature $f$ going left and gradually switching them to the right. This sweep computes all possible predictions obtained by changing the value of $f$. For evaluation metrics like accuracy, MSE, and $R^2$, and an ensemble with $T$ trees, $K$ nodes per tree, and depth $D$, TreeSweeper computes t
    
[^60]: nGPT中残差种群的演化

    Evolution of Residual Populations in nGPT

    [https://arxiv.org/abs/2612.14983](https://arxiv.org/abs/2612.14983)

    本文提出将nGPT中每个token的残差表示从单一状态扩展为超球面上的状态种群，并借用进化策略的视角将前向传播视为残差种群的逐代演化过程，在高达7B参数的混合MoE模型中进行了研究。

    

    归一化Transformer（nGPT）通过将模型参数向量和激活向量约束在单位超球面上，实现了超球面表示学习。我们将每个token的残差表示从单一状态扩展为该超球面上的一个状态种群。借用进化策略的记号，我们将每一层视为一个世代，其中μ个父代状态产生λ个子代状态。由此，前向传播过程可被视为初始残差种群经历连续世代的演化过程。我们在总参数量高达7B的混合nGPT MoE模型中研究了残差种群的演化。

    arXiv:2612.14983v1 Announce Type: new  Abstract: The normalized Transformer (nGPT) realizes hyperspherical representation learning by constraining model parameter vectors and activation vectors to the unit hypersphere. We extend the residual representation of each token from a single state to a population of states on this hypersphere. Borrowing the notation of Evolution Strategies, we view each layer as a generation in which \(\mu\) parent states produce \(\lambda\) offspring states. The forward pass can then be viewed as the evolution of an initial residual population through successive generations. We investigate the evolution of residual populations in hybrid nGPT MoE models with up to 7B total parameters.
    
[^61]: CoPE：校正后训练大语言模型剪枝中的传播误差与耦合误差

    CoPE: Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning

    [https://arxiv.org/abs/2612.14972](https://arxiv.org/abs/2612.14972)

    CoPE将后训练剪枝建模为一系列相互依赖的稀疏投影，通过校正后的投影目标与曲率矩阵，在同一条稀疏重构目标中同时校正层间传播误差和注意力投影间的耦合误差，从而提升剪枝后大语言模型的性能。

    

    后训练剪枝无需重新训练即可降低大语言模型的推理成本。现有的大多数方法对每个线性层进行孤立剪枝，忽视了从前序已剪枝层传播而来的误差，以及当同一注意力操作中涉及的多个投影被独立剪枝时引入的误差。我们提出CoPE，它将后训练剪枝形式化为一系列相互依赖的稀疏投影。每个投影由一个经校正的目标和两个基于当前已剪枝模型构建的曲率矩阵来定义，使得传播误差与耦合误差能够在同一稀疏重构目标中被表达。针对传播误差，CoPE通过配对的稠密流与渐进剪枝流估计继承的输出残差，并在掩码选择之前利用该残差来偏移投影目标。针对耦合误差，CoPE首先剪枝一个投影，然后利用该已剪枝投影来设定目标与曲率……

    arXiv:2612.14972v1 Announce Type: new  Abstract: Post-training pruning reduces the inference cost of large language models without retraining. Most existing methods prune each linear layer in isolation,overlooking errors propagated from previously pruned layers and errors introduced when projections involved in the same attention operation are pruned independently.We present CoPE, which formulates post-training pruning as a sequence of dependent sparse projections. Each projection is defined by a corrected target and two curvature matrices constructed from the model pruned so far, allowing propagated and coupled errors to be expressed within the same sparse reconstruction objective. For propagated errors, CoPE estimates the inherited output residual from paired dense and progressively pruned streams and uses it to shift the projection target before mask selection. For coupled errors, CoPE first prunes one projection. It then uses the pruned projection to set the target and curvature fo
    
[^62]: 中层语音对齐：从2.4秒闭式岭回归到本地全双工工具调用语音智能体

    Mid-Layer Speech Alignment: From 2.4-Second Closed-Form Ridge to Local Full-Duplex Tool-Using Voice Agents

    [https://arxiv.org/abs/2612.14970](https://arxiv.org/abs/2612.14970)

    该论文发现将语音特征注入冻结LLM的中层（第3-8层）而非输入嵌入层，仅用零梯度岭回归（2.4秒）或约2美元的蒸馏即可大幅提升语音理解能力，从而低成本构建本地全双工工具调用语音智能体。

    

    大多数语音大模型将音频特征注入语言模型的输入嵌入层（L=0层），并需要在数千小时的语音数据上进行训练。我们证明，只需将特征注入到冻结LLM内部更深3至8层的位置，任务就会变得容易得多——无论是零梯度方法还是不到2美元的端到端蒸馏。第一阶段（零梯度）：在四个冻结的4-bit LLM（Qwen3.5-4B/2B、Qwen3-4B、Llama-3.2-3B）上，闭式岭回归在L=0层失效（问答准确率仅6.7-23.3%），因为词元嵌入是离散查找表；但在Qwen3.5-4B的L=3层，准确率跃升至76.7%口语问答，在笔记本电脑上仅需2.42秒（p=3.5e-8），比训练30个epoch的L=0层MLP高出66.7个百分点。仅使用LibriSpeech有声书（零TTS合成数据）即可达到73.3%问答准确率和80.0%词级F1，且在+10 dB粉红噪声下问答准确率下降为0。第二阶段（46 MB桥接模块）：将冻结的L=3岭回归包裹在一个17.68M参数、12.5 Hz的卷积+Transformer桥接模块中，并使用文本教师Logit KL蒸馏进行训练（单块L4 GPU上约2.5小时，约2美元，约35小时……

    arXiv:2612.14970v1 Announce Type: cross  Abstract: Most Speech-LLMs inject audio features into the language model's input embeddings (layer L=0) and train over thousands of hours of speech. We show that injecting just 3 to 8 layers deeper inside a frozen LLM is dramatically easier--both with zero gradients and under 2 USD of end-to-end distillation.   Stage 1 (zero gradients): Across four frozen 4-bit LLMs (Qwen3.5-4B/2B, Qwen3-4B, Llama-3.2-3B), closed-form Ridge regression fails at L=0 (6.7-23.3% QA) because token embeddings are a discrete lookup table, yet jumps to 76.7% spoken QA at L=3 of Qwen3.5-4B in 2.42 s on a laptop (p=3.5e-8), beating a 30-epoch L=0 MLP by +66.7 pp. Pure LibriSpeech audiobooks (0 TTS) yield 73.3% QA and 80.0% Word F1, with 0.0 pp QA drop at +10 dB pink noise.   Stage 2 (46 MB bridge): Wrapping frozen L=3 Ridge inside a 17.68M-parameter 12.5 Hz Conv+Transformer bridge and training with Text-Teacher Logit KL Distillation (~2.5 hrs on one L4 GPU, ~2 USD, ~35 hr
    
[^63]: 嵌套学习作为时钟化的神经常微分方程：收敛性与稀疏更新

    Nested Learning as a Clocked Neural ODE: Convergence and Sparse Updates

    [https://arxiv.org/abs/2612.14959](https://arxiv.org/abs/2612.14959)

    本文证明嵌套学习在有限时域上一致收敛于一个增广神经常微分方程，将误差分解为离散化、累积时间失配与更新噪声，并提出逆概率时钟化去偏方法，同时给出稀疏状态下随机时钟的极小极大下界 Ω(T/√J)，且该下界可由伯努利门控达到。

    

    嵌套学习将神经系统视为相互作用的过程，其持久状态以不同频率进行更新。我们探究这种递归何时具有连续时间的意义，以及多少次写入能够保持这一意义。通过堆叠所有持久量，我们证明了一致有限时域收敛到一个增广的神经常微分方程，其误差被分解为离散化误差、累积时间失配和更新噪声三部分。边际无偏的学习门控和更新仍可能引发错误的漂移；我们提出的正向判据可以控制其乘积的条件偏差与方差。逆概率时钟化能够消除上下文自适应门控的偏差。极小极大下界表明，在稀疏状态下，任何条件无偏的随机时钟在J次期望写入后的均方根误差为 Ω(T/√J)，该下界可由伯努利门控达到。对于确定性时钟，精确的仅调度判据可以区分物理时间流……（原文摘要在此处截断）

    arXiv:2612.14959v1 Announce Type: cross  Abstract: Nested Learning (NL) treats a neural system as interacting processes whose persistent states update at different frequencies. We ask when such a recursion has a continuous-time meaning and how many writes preserve it. Stacking all persistent quantities, we prove uniform finite-horizon convergence to an augmented Neural Ordinary Differential Equation, with error separated into discretization, cumulative timing mismatch, and update noise. Marginally unbiased learned gates and updates can still induce the wrong drift; our positive criterion controls conditional bias and variance of their product. Inverse-probability clocking debiases context-adaptive gates. A minimax lower bound shows that any conditionally unbiased random clock has root-mean-square error $\Omega(T/\sqrt{J})$ after $J$ expected writes in the sparse regime, attained by Bernoulli gating. For deterministic clocks, exact schedule-only criteria distinguish the physical-time fl
    
[^64]: Sparrow：基于有限结果信息的资源高效设备端学习

    Sparrow: Resource-Efficient On-Device Learning from Limited Outcome Information

    [https://arxiv.org/abs/2612.14958](https://arxiv.org/abs/2612.14958)

    Sparrow是一种资源感知的算法-系统协同设计框架，通过应用定义的类别分布与局部敏感性映射，仅从有限结果信息中实现高效的设备端学习，在与强化学习基线性能相近的情况下将适应状态内存需求降低78.6倍。

    

    设备端学习使信息物理系统能够适应部署后物理环境的变化。一个关键挑战是在保持适应状态和计算开销较小的同时，从有限的学习信息中恢复性能。我们提出了Sparrow，这是一个资源感知的算法-系统协同设计框架，它通过应用定义的类别分布来表示物理行为，并通过局部敏感性将期望的概率质量重新分布映射到控制器参数更新上。受限的更新范围和间歇性更新降低了适应开销。我们在三个控制基准和硬件在环环境中对Sparrow进行了评估。在模拟驾驶基准中，在所测试的事件预算范围内，Sparrow的平均成功率与基于奖励的强化学习基线相比仅相差4.14个百分点以内，而该基线需要78.6倍的适应状态内存。

    arXiv:2612.14958v1 Announce Type: new  Abstract: On-device learning enables cyber-physical systems to adapt to post-deployment changes in the physical environment. A key challenge is to recover performance from limited learning information while keeping adaptation state and computation small. We present Sparrow, a resource-aware algorithm-system co-design framework that represents physical behavior through an application-defined categorical distribution and maps desired probability-mass redistribution to controller-parameter updates through local sensitivity. Restricted update scope and intermittent updates reduce adaptation overhead. We evaluate Sparrow on three control benchmarks and in hardware-in-the-loop. In a simulated driving benchmark, Sparrow remains within 4.14 percentage points of a reward-based reinforcement learning baseline in mean success across tested event budgets, while the baseline requires 78.6 times as much accounted adaptation-state memory. With actor inference an
    
[^65]: 渗透式引导：通过上下文隐式引导大语言模型行为

    Steering by Osmosis: Implicit LLM Behavior Steering through Context

    [https://arxiv.org/abs/2612.14954](https://arxiv.org/abs/2612.14954)

    该论文提出通过沿特质人格向量方向精心挑选通用数据中的上下文示例来隐式引导LLM行为，仅需5-10个语义上看似无关的示例即可显著改变模型行为特质，且不会被检测为引导指令。

    

    近期研究表明，训练数据可以在其显式内容之外影响大语言模型（LLM）的行为。我们研究来自通用数据中看似无关的上下文示例是否也能将LLM引导至目标行为特质。为验证这一点，我们通过贪婪地添加能使模型激活沿某一特质“人格向量”方向偏移的请求-响应示例来构建上下文，并考虑与已选示例之间的相互作用。在四个模型和四种特质（幻觉、邪恶、谄媚、幽默）上的实验表明，这些通常仅包含5-10个示例的上下文即可诱导强烈的行为转变。在16个实验设置中的15个里，我们的上下文优于随机选择、语义检索和逐例评分等基线方法，平均超过最强基线25.5分（0-100分制）。然而，这些上下文与目标特质的语义相似度很低，且不会被LLM评判者标记为行为引导指令。分析表明，其有效性来自于……

    arXiv:2612.14954v1 Announce Type: new  Abstract: Recent work shows that training data can affect the behavior of a large language model (LLM) beyond their explicit content. We study whether seemingly unrelated in-context examples from general-purpose data can similarly steer an LLM toward a target behavioral trait. To test this, we build contexts by greedily adding request-response examples that shift model activations along a trait's persona vector, accounting for interactions with those already chosen. Across four models and four traits (hallucination, evil, sycophancy, and humor), these contexts, typically 5-10 examples each, induce strong behavioral shifts. Our contexts outperform random, semantic-retrieval, and per-example scoring baselines in 15 of 16 settings, exceeding the strongest baseline by 25.5 points on average (0-100). Yet they show low semantic similarity to the trait and are not flagged as behavior steering instructions by an LLM judge. Analysis suggests that their eff
    
[^66]: 从诊断到修复：权重空间编程的实证研究

    From Diagnosis to Repair: An Empirical Study of Weight-Space Programming

    [https://arxiv.org/abs/2612.14947](https://arxiv.org/abs/2612.14947)

    本研究首次实证评估了大语言模型在不使用梯度训练的情况下直接操作神经网络权重参数来诊断并修复模型缺陷的能力，发现LLM即使无法明确识别缺陷根因也能构建有效修复策略，其中GPT-6 Astra在全部参数可编辑时对类别不平衡分类器取得最大性能提升。

    

    权重空间编程涉及对神经网络参数的直接操作，而大语言模型（LLM）为自动化这一过程提供了新的可能性。在这项工作中，我们研究了当前大语言模型在不使用基于梯度的训练的情况下修复神经网络的能力。我们在MNIST和Fashion-MNIST分类器上评估了GPT-6 Astra和三个开源权重大语言模型，这些分类器被故意引入了参数故障以及训练导致的缺陷，同时改变了大语言模型可获取的信息以及允许其修改的参数范围。我们的结果表明，即使没有明确识别出缺陷的根本原因，大语言模型也能够逆转参数故障并构建有效的修复策略。当所有参数均可编辑时，Astra在类别不平衡分类器上取得了最大的平均性能提升。当偏置调整被禁止时，针对性微调可以实现相当的修复效果。

    arXiv:2612.14947v1 Announce Type: cross  Abstract: Weight-space programming (WSP) involves the direct manipulation of neural network parameters, with large language models (LLMs) offering new possibilities for automating this process. In this work, we investigate the capabilities of current LLMs to repair neural networks without gradient-based training. We evaluate GPT-6 Astra and three open-weight LLMs on MNIST and Fashion-MNIST classifiers with deliberately introduced parameter faults and training-induced deficiencies, varying the information available to the LLMs and the parameters they are permitted to modify. Our results demonstrate that LLMs can reverse parameter faults and construct effective repair strategies even without explicitly identifying the underlying cause of a deficiency. Astra achieves the largest average performance gains on class-imbalanced classifiers when all parameters are editable. When bias adjustments are prohibited, targeted fine-tuning achieves comparable r
    
[^67]: 从局部得分到局部规律：视频扩散中时间局部性的极限与保证

    From Local Scores to Local Laws: Limits and Guarantees of Temporal Locality in Video Diffusion

    [https://arxiv.org/abs/2612.14941](https://arxiv.org/abs/2612.14941)

    该论文通过构造精确的高斯反例并建立有限传播误差界，揭示了视频扩散中时间局部得分并不必然保证正确的局部输出规律，并阐明了时间局部性方法在何种条件下可提供可证明的保证

    

    arXiv:2612.14941v1 公告类型：new 摘要：时间局部得分对于长视频扩散很有吸引力，但局部去噪精度并不必然意味着正确的局部输出规律。我们为保持方差的逆向扩散精确定位了这一蕴含关系的边界。首先，我们给出一个精确的高斯VP（方差保持）反例：其观测坐标上的得分残差在每个时刻和每个状态下均为零，但隐藏坐标上的扰动却会改变其输出的边缘分布。随后，我们证明了连续时间情形以及高斯新息下欧拉缓冲的有限传播界。通过行混合与合并控制论证，我们将观测路径的总变差约束为缓冲区内的残差能量加上一个泊松尾部传播因子与受控外部能量的乘积；欧拉因子在其有限步锥处截断。对于固定窗口，当这些量保持一致时，这些界不含显式的片段长度因子。对于具有带状精度矩阵和一致谱界的高斯自回归视频，我们证明了噪声的几何衰减

    arXiv:2612.14941v1 Announce Type: new  Abstract: Temporally local scores are attractive for long-video diffusion, but local denoising accuracy need not imply a correct local output law. We locate this implication boundary for variance-preserving reverse diffusions. First, an exact Gaussian VP counterexample has zero score residual on an observed coordinate at every time and state, yet a hidden-coordinate perturbation changes its output marginal. We then prove continuous-time and Gaussian-innovation Euler buffered finite-propagation bounds. A row-hybrid and coalescing-control argument bounds observed-path TV by residual energy inside a buffer plus a Poisson-tail propagation factor multiplying controlled exterior energy; the Euler factor truncates at its finite step cone. For fixed windows the bounds have no explicit clip-length factor when these quantities are uniform. For Gaussian autoregressive videos with banded precision and uniform spectral bounds, we prove geometric decay of noise
    
[^68]: 锁定起始，柔化其余：面向无输入持续学习的分割位置知识蒸馏

    Lock the Start, Soften the Rest: Split-Position Knowledge Distillation for Input-Free Continual Learning

    [https://arxiv.org/abs/2612.14931](https://arxiv.org/abs/2612.14931)

    提出分割位置知识蒸馏（SPKD），通过单侧锁定保护教师模型有效的首 token 概率并对其余位置进行软化蒸馏，在仅存储任务提示与紧凑输出原型（约 1.73 KiB）的严格无输入持续学习协议下，有效缓解任务累积带来的准确率下降。

    

    arXiv:2612.14931v1 公告类型：cross。摘要：当一个冻结的教师模型在没有原始输入的情况下看到答案时，它能否保留先前任务的知识？在严格的无输入协议下，我们仅存储任务提示和紧凑的输出原型，所有存储的意图标签仅需 1.73 KiB。在所有输出位置上施加均匀蒸馏在短任务流上效果良好，但随着任务不断累积、标签在共享提示下相互竞争、或当适配仅更新低秩适配器的输出因子时，准确率会下降。由于无关的当前文本会重排教师模型对首 token 的偏好，而提供的答案前缀会将深层注意力从输入处转移开，因此续写梯度即使在单位温度下其范数在输出因子中不成比例地增长，仍能保持有用的方向。分割位置知识蒸馏（SPKD）顺应这种不对称性，通过单侧锁定保护有效的首 token 概率质量，并对其余部分进行软化蒸馏……

    arXiv:2612.14931v1 Announce Type: cross  Abstract: Can a frozen teacher preserve earlier tasks when it sees their answers without their original inputs? Under a strictly input-free protocol, we store only task prompts and compact output prototypes, requiring just 1.73 KiB for all stored intent labels. Applying uniform distillation across every output position works well on short streams, yet accuracy degrades as tasks accumulate, as labels compete under a shared prompt, or when adaptation updates only the low-rank adapter's output factor. Because unrelated current text can reorder the teacher's first-token preferences while a supplied answer prefix shifts deep-layer attention away from the input, continuation gradients retain useful direction even though their norms grow disproportionately in the output factor at unit temperature. Split-Position Knowledge Distillation (SPKD) follows this asymmetry by protecting valid first-token probability mass with a one-sided lock and distilling sof
    
[^69]: OpenFrogNano：通过循环强化学习训练 4B 编程智能体

    OpenFrogNano: Training 4B Coding Agents via Loop RL

    [https://arxiv.org/abs/2612.14924](https://arxiv.org/abs/2612.14924)

    OpenFrogNano 仅通过三轮纯强化学习（无需监督微调或教师蒸馏）便将 4B 模型训练成开源编程智能体，在 SWE-bench Verified 上达到 61.33%，较初始检查点大幅提升 20.60 个百分点。

    

    我们提出 OpenFrogNano，这是一个开源的 4B 编程智能体，它从经过后训练的 Qwen/Qwen3.5-4B 检查点出发，通过三轮强化学习（RL）训练而成，无需额外的监督微调或教师轨迹蒸馏。本次发布包括三个连续的模型检查点、794 个基于代码仓库的 Python 任务、TaskPilot 任务合成流水线，以及我们对开源 Molt-RL 训练框架的适配。训练在 370 个优化器步数中交替进行在线难度校准的任务合成与异步部分回放的 Binary-TV DPPO。在基于 Hermes 的网络隔离测试环境中，OpenFrogNano-4B 在 SWE-bench Pro V2 上达到 51.61% avg@3（较初始模型提升 19.68 个百分点），在 SWE-bench Verified 上达到 61.33%（提升 20.60 个百分点）。

    arXiv:2612.14924v1 Announce Type: new  Abstract: We present OpenFrogNano, an open-source 4B coding agent trained through three rounds of reinforcement learning (RL) from the post-trained Qwen/Qwen3.5-4B checkpoint, without additional supervised fine-tuning or teacher trajectory distillation. The release includes three successive model checkpoints, 794 repository-grounded Python tasks, the TaskPilot task synthesis pipeline, and our adaptations to the open-source Molt-RL training framework. Training alternates online difficulty-calibrated task synthesis with asynchronous partial-rollout Binary-TV DPPO over 370 optimizer steps. Under a network-isolated Hermes-based harness, OpenFrogNano-4B achieves 51.61% avg@3 on SWE-bench Pro V2 (+19.68 pp over initialization) and 61.33% on SWE-bench Verified (+20.60 pp).
    
[^70]: BeamMamba：面向高效Wi-Fi波束成形反馈分类的多尺度状态空间建模

    BeamMamba: Multi-Scale State Space Modeling for Efficient Wi-Fi Beamforming Feedback Classification

    [https://arxiv.org/abs/2612.14895](https://arxiv.org/abs/2612.14895)

    提出了BeamMamba——一种多尺度状态空间模型，通过联合时频编码器与处理互补分辨率的选择性状态空间分支，以紧凑的参数规模实现高效的Wi-Fi波束成形反馈活动分类。

    

    Wi-Fi波束成形反馈信息（BFI）能够利用无线通信过程中已经产生的信号实现非接触式活动识别。然而，卷积BFI分类器往往需要庞大的参数预算，这增加了资源受限的边缘应用场景下的模型存储与训练成本。同时，以固定时间分辨率处理观测数据无法显式区分快速信号变化与更广泛的活动上下文。这些挑战促使我们设计一种将高效序列建模与显式时间多样性相结合的紧凑架构。我们提出了BeamMamba，一个用于BFI活动分类的多尺度状态空间模型。联合时频编码器捕获时间维度与有序子载波维度上的局部关系，并将其压缩为紧凑的时间令牌。选择性状态空间分支处理同一观测窗口的互补分辨率，以表示细节变化……

    arXiv:2612.14895v1 Announce Type: new  Abstract: Wi-Fi beamforming feedback information (BFI) enables contactless activity recognition using signals already generated by wireless communication. However, convolutional BFI classifiers can require substantial parameter budgets, increasing model storage and training costs for resource-constrained edge applications. Meanwhile, processing observations at a fixed temporal resolution does not explicitly distinguish rapid signal variations from broader activity context. These challenges motivate a compact architecture that combines efficient sequence modeling with explicit temporal diversity. We present BeamMamba, a multi-scale state space model for BFI activity classification. A joint time-frequency encoder captures local relationships across time and ordered subcarriers, then compresses them into compact temporal tokens. Selective state space branches process complementary resolutions of the same observation window, representing detailed vari
    
[^71]: PRESAGE：面向安全动作生成的预测性重路由

    PRESAGE: Predictive RErouting for Safe Action GEneration

    [https://arxiv.org/abs/2612.14886](https://arxiv.org/abs/2612.14886)

    PRESAGE是一个免训练的、与生成器和机器人本体均无关的安全层，通过单一控制屏障函数规范，在动作生成和执行两个阶段对冻结的生成式策略施加软引导与模型预测控制滤波，使机器人的整个机械臂及携带物体（而不仅是末端执行器）能够预测性重路由绕开未见或移动的障碍物而非简单制动。

    

    从扩散规划器到视觉-语言-动作模型，生成式运动策略能够从示范中学习复杂的操作技能。然而，它们缺乏避免与先前未见过的或移动障碍物发生碰撞的机制。我们提出PRESAGE，这是一个免训练的安全层，它利用单一的控制屏障函数规范，在冻结的生成策略下保护机器人的整个机械臂免于碰撞。该规范可以在生成阶段作为软引导强制执行，在执行阶段作为模型预测控制滤波器强制执行，或者两者兼用。该层利用对障碍物运动的预测，将每个机械臂连杆以及所携带物体重新路由绕过障碍物，而不是将约束限制在末端执行器上或沿运动计划制动停车。该层在构造上与生成器无关，也与机器人本体无关。我们在扩散策略和流匹配策略上、跨越两个操作任务和四个模拟机器人机械臂对其进行了评估……

    arXiv:2612.14886v1 Announce Type: cross  Abstract: From diffusion planners to vision-language-action models, generative motion policies learn complex manipulation from demonstrations. However, they have no mechanism to avoid collisions with a previously unseen or moving obstacle. We present PRESAGE, a training-free safety layer that uses a single control barrier function specification to protect the whole arm of a robot under a frozen generative policy against collisions. The specification is enforced as soft guidance at generation time, as a model predictive control filter at execution time, or as both. The layer reroutes every arm link and the carried object around the obstacle, using its predicted motion, instead of restricting the constraint to the end effector or braking along the motion plan. The layer is generator-agnostic and embodiment-agnostic by construction. We evaluate it on diffusion and flow-matching policies, across two manipulation tasks, four simulated robot arms and 
    
[^72]: Ferry：无损批处理MoE卸载中的协调专家移动

    Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading

    [https://arxiv.org/abs/2612.14885](https://arxiv.org/abs/2612.14885)

    Ferry提出了一种无损的MoE卸载系统，通过前瞻缓存和窗口感知预取等组件协调专家在CPU与GPU之间的移动，从而最小化批处理MoE推理中暴露的传输时间。

    

    批处理（Batching）可以在卸载密集型大语言模型时分摊权重传输开销，但对于混合专家模型却可能适得其反。由于同一批次中的请求可能激活不同的专家，更大的批次可能需要超出GPU缓存容量的更多专家，以及超出计算所能隐藏范围的更多PCIe传输。孤立地解决这些瓶颈效果有限：更优的缓存策略会减少可靠的预取候选，而更短的传输则允许更多预取容纳在计算-传输重叠窗口内。我们提出了Ferry，一种无损的MoE卸载系统，通过协调专家移动来最小化暴露的传输时间。Ferry构建在专家激活预测器和共享GPU帧池之上，集成了三个组件：（1）前瞻缓存，将衰减的访问历史与下一步预测相结合，以保留近期需求高的专家；（2）窗口感知预取器，在线测量重叠窗口并调整预取……（原文摘要在此处截断）

    arXiv:2612.14885v1 Announce Type: cross  Abstract: Batching amortizes weight transfers when offloading dense LLMs, yet it can backfire for mixture-of-experts (MoE) models. Because requests in a batch can activate different experts, a larger batch may require more experts than the GPU cache can hold and more PCIe transfers than computation can hide. Addressing these bottlenecks in isolation falls short: better caching leaves fewer reliable prefetch candidates, while shorter transfers allow more prefetches to fit within the compute-transfer overlap window. We present Ferry, a lossless MoE offloading system that coordinates expert movement to minimize exposed transfer time. Built on an expert activation predictor and a shared GPU frame pool, Ferry integrates three components: (1) a lookahead cache that combines decayed access history with next-step forecasts to retain experts with high near-term demand; (2) a window-aware prefetcher that measures the overlap window online and adjusts pref
    
[^73]: Alfa 1：小型西班牙语/英语双语模型的高效预训练

    Alfa 1: Efficient Pretraining of a Small Bilingual Spanish/English Model

    [https://arxiv.org/abs/2612.14880](https://arxiv.org/abs/2612.14880)

    Alfa 1 是首个以西班牙语为主要语言、从零开始训练的、参数量低于十亿且具备现代架构与 Instruct 变体的西英双语通用语言模型，其全部设计决策与训练流程均有详细文档记录。

    

    我们提出 Alfa 1，一个约 5.2 亿参数的语言模型，从零开始训练（使用自研分词器、语料库和训练方案，不依赖任何已有权重），语料库以西语为主要语言，采用 Llama/Qwen 风格架构（RoPE、RMSNorm、SwiGLU、GQA）。据我们所知，它是首个参数量低于十亿、采用现代架构并配有 Instruct 变体、且以西班牙语为主要语言从零训练的通用模型。本报告面向想要训练自己模型的读者：每一项设计决策（模型规模、分词器、语料配比、渐进式上下文窗口、WSD 调度）均以原理和支持数据加以论证，并记录了发现的各种缺陷。训练分为三个阶段：预热阶段、WSD 稳定阶段，以及最终的退火阶段——在该阶段中学习率逐渐衰减，同时语料混合中引入更高质量的来源、代码、数学推理和通识知识。预算……（摘要原文在此处截断）

    arXiv:2612.14880v1 Announce Type: new  Abstract: We present Alfa 1, a ~520M-parameter language model trained from scratch (own tokenizer, corpus and recipe, no pre-existing weights) with Spanish as the main language of the corpus and a Llama/Qwen-style architecture (RoPE, RMSNorm, SwiGLU, GQA). To the best of our knowledge, it is the first general-purpose model below one billion parameters, with a modern architecture and an Instruct variant, trained from scratch with Spanish as its main language. The report is written for readers who want to train their own model: each design decision (size, tokenizer, corpus mixture, progressive context window, WSD schedule) is justified by its principle and supporting data, and the defects found are documented. Training follows three stages: warmup, a WSD stable phase, and a final annealing phase in which the learning rate decays while the mixture is enriched with higher-quality sources, code, mathematical reasoning and general knowledge. The budget 
    
[^74]: VFA：方差反馈加速器

    VFA: Variance-Feedback Accelerator

    [https://arxiv.org/abs/2612.14865](https://arxiv.org/abs/2612.14865)

    本文提出方差反馈加速器（VFA），一种即插即用的轻量级加速方法，利用网络各层权重方差的时间演化作为反馈信号来自适应调整学习率，可与SGD、Adam等现有优化器结合，在不替换优化算法的前提下加速训练并保持甚至提升预测性能。

    

    在保持预测性能的同时高效训练神经网络，仍然是深度学习中的一项根本性挑战。在本工作中，我们提出了方差反馈加速器（VFA），这是一种简单轻量的方法，旨在加速基于梯度的训练，而无需替换底层的优化算法。与修改优化器本身的常规方法不同，VFA 作为一种即插即用的加速器，可以与现有优化器（包括随机梯度下降（SGD）和 Adam）结合使用。所提出的方法利用网络各层权重方差随时间的演化作为反馈信号，在训练过程中自适应地调整学习率。通过将权重动态信息融入优化过程，VFA 旨在提高训练效率，同时保持甚至提升预测性能。我们在不同的回归和分类任务上进行了数值实验。

    arXiv:2612.14865v1 Announce Type: cross  Abstract: Training neural networks efficiently while maintaining predictive performance remains a fundamental challenge in deep learning. In this work, we propose the Variance-Feedback Accelerator (VFA), a simple and lightweight approach designed to accelerate gradient-based training without replacing the underlying optimization algorithm. Unlike conventional methods that modify the optimizer itself, VFA acts as a plug-in accelerator that can be combined with existing optimizers, including stochastic gradient descent (SGD) and Adam. The proposed approach uses the temporal evolution of weight variances across network layers as a feedback signal to adaptively adjust the learning rate during training. By incorporating information from weight dynamics into the optimization process, VFA aims to improve training efficiency while preserving or even enhancing predictive performance. We conduct numerical experiments across different regression and classi
    
[^75]: 通过学习反馈与空间组合实现冻结图像生成器的多参考引导

    Multi-Reference Steering of Frozen Image Generators via Learned Feedback and Spatial Composition

    [https://arxiv.org/abs/2612.14843](https://arxiv.org/abs/2612.14843)

    该论文提出利用冻结流匹配生成器在有/无每张参考照片时的预测差异来引导生成过程，通过学习反馈机制与无需训练的空间组合方法，显著提升多参考图像生成中对所有目标物体的完整还原率。

    

    参考照片能让用户明确指定生成图像中应出现哪些物体，然而当生成器收到多张照片时，往往会遗漏某个物体，或将其替换为泛化的相似物。我们利用冻结的流匹配生成器在有与没有每张参考照片时的预测差异来对其进行引导，并基于这一思想构建了两种方法。学习反馈方法使用循环图在早期强化容易被遗漏的照片，并对单独的预览结果作出响应。在没有布局指令的情况下，盲评员在20个新种子中有13个发现全部四张训练照片均被匹配再现，而不使用引导时仅为20个中的2个。该控制器将再现效果最差照片的平均匹配分数从0.51提升至0.74。在29个请求中，在第20步重启低分运行使人工评分的成功案例从19个提升到27个；提前停止会使控制器的骨干网络调用增加23%的开销。单照片组合无需训练：没有任何查询会同时看到多张照片，通过将两个预测相减……（原文摘要在此截断）

    arXiv:2612.14843v1 Announce Type: cross  Abstract: Reference photos let a user say exactly which objects should appear in a generated image, yet generators given several photos often drop an object or replace it with a generic look-alike. We steer a frozen flow-matching generator with the differences between its own predictions with and without each photo, and build two methods on this idea. Learned feedback uses a recurrent graph to strengthen often-missed photos early and respond to individual previews. Without layout instructions, a blind reviewer found all four training photos matched on 13/20 new seeds versus 2/20 without steering. The controller raises the mean match score of the worst-reproduced photo from 0.51 to 0.74. Across 29 requests, restarting low-scoring runs at step 20 raised human-rated successes from 19 to 27; early stopping would add 23% to the controller's backbone calls. Single-photo composition needs no training: no query sees multiple photos, subtracting two pred
    
[^76]: 面向自适应步长的自适应超参数迁移

    Adaptive Hyper-parameter Transfer for Adaptive Step Sizes

    [https://arxiv.org/abs/2612.14838](https://arxiv.org/abs/2612.14838)

    本文将超参数迁移的目标从单一恒定学习率拓展到整个自适应步长序列，并通过研究单调与非单调线搜索的行为，揭示了不存在任何固定迁移参数（包括零样本迁移常用的值1）能够跨网络规模重新对齐步长的动态变化。

    

    为了应对训练日益庞大的神经网络时调整超参数的高昂成本，超参数迁移方法建议在一个较小的代理网络上进行详尽的超参数搜索，然后将表现最佳的超参数应用于大型目标模型的训练。现有文献一直专注于在整个训练过程中保持恒定的学习率的零样本超参数迁移，而在本文中，我们着眼于一个更具雄心的目标：将整个自适应步长序列从小网络的训练迁移到目标网络的训练。为应对这一挑战，我们首先研究了在训练不同宽度/深度的神经网络时，由单调与非单调线搜索所产生的步长的行为。总体而言，我们发现并不存在一个固定的迁移参数能够重新对齐这些步长的动态变化，更不用说取值为1的参数（即零样本……）

    arXiv:2612.14838v1 Announce Type: new  Abstract: To cope with the costs of tuning hyper-parameters to train increasingly large neural networks, \textit{hyper-parameter transfer} suggests to perform the exhaustive search on a smaller, surrogate network and applying the best-performing hyper-parameters to train the large, target model. While the existing literature has been focusing on achieving zero-shot hyper-parameter transfer for a learning rate that is constant throughout training, in this paper we focus on the ambitious goal of transferring a whole sequence of adaptive step sizes from the training of the small network to that of the target one. We tackle this challenge by first studying the behavior of the step sizes yielded by monotone and nonmonotone line searches when training neural networks with different widths/depths. In general, we find out that there does not exist a fixed transfer parameter that allows to re-align their dynamics, least of all the value 1 (i.e., the zero-s
    
[^77]: 密度卷积支持向量机的模型平均

    Model Averaging for Density-Convoluted Support Vector Machines

    [https://arxiv.org/abs/2612.14809](https://arxiv.org/abs/2612.14809)

    该论文提出了密度卷积支持向量机的模型平均框架（DCSVMMA），通过 l1 惩罚解路径筛选协变量构建嵌套的稀疏候选模型序列，并基于密度卷积合页损失的交叉验证准则选择数据驱动权重来组合模型，从而降低模型选择不确定性、提升预测性能。

    

    密度卷积支持向量机（DCSVM）用平滑的核卷积损失替代非平滑的合页损失，在保持强大分类性能的同时实现了高效优化。然而，作为一种单模型方法，其预测性能仍可能受到模型选择不确定性的影响。为解决这一问题，我们提出了密度卷积支持向量机的模型平均框架（DCSVMMA）。该方法利用 l1 惩罚的 DCSVM 的解路径对协变量进行筛选和排序，并据此构建一个嵌套的稀疏候选模型序列，随后通过最小化基于密度卷积合页损失的交叉验证准则来选择数据驱动的权重，对候选模型进行组合。由于该损失函数具有平滑性和二阶可微结构，所得的权重优化问题可以采用标准的平滑优化方法求解。

    arXiv:2612.14809v1 Announce Type: cross  Abstract: The density-convoluted support vector machine (DCSVM) replaces the non-smooth hinge loss with a smooth kernel-convoluted loss, facilitating efficient optimization while retaining strong classification performance. However, as a single-model approach, its predictive performance may still be affected by model selection uncertainty. To address this issue, we propose a model averaging framework for density-convoluted support vector machines (DCSVMMA). The solution path of an l1-penalized DCSVM is used to screen and rank covariates, based on which a nested sequence of sparse candidate models is constructed. The candidate models are then combined using data-driven weights selected by minimizing a cross-validation criterion based on the density-convoluted hinge loss. Due to the smoothness and the twice-differentiable structure of the loss function, the resulting weight optimization can be carried out using standard smooth optimization methods
    
[^78]: 面向基于提示的持续学习的置信域引导选择性表征迁移

    Trust-Region Guided Selective Representation Transfer for Prompt-Based Continual Learning

    [https://arxiv.org/abs/2612.14792](https://arxiv.org/abs/2612.14792)

    提出TRUST框架，通过从提示诱导的表征偏移中估计任务可迁移性并构建逐层置信域，以可迁移性感知的选择性表征迁移取代启发式提示重用，从而在基于提示的持续学习中促进正向迁移、避免负向迁移。

    

    基于提示的持续学习（CL）在以参数高效的方式缓解灾难性遗忘的同时，在将大型预训练模型适配到序列任务方面展现出强大潜力。现有方法通常依赖提示隔离或启发式提示重用来减少任务间干扰。然而，此类策略很少在表征空间中建模任务可迁移性，这可能抑制相关任务间的正向迁移，或引入来自不相关任务的负向迁移，从而使历史知识重用变得不可靠且非最优。为解决这一问题，我们提出了面向基于提示持续学习的置信域引导选择性表征迁移（TRUST）框架。其核心思想是在表征空间中以可迁移性感知的源任务选择来取代启发式提示重用。TRUST从提示引起的表征偏移中估计任务可迁移性，并构建逐层置信域以识别相……（摘要截断）

    arXiv:2612.14792v1 Announce Type: new  Abstract: Prompt-based continual learning (CL) has shown strong potential for adapting large pre-trained models to sequential tasks while mitigating catastrophic forgetting in a parameter-efficient manner. Existing methods typically rely on prompt isolation or heuristic prompt reuse to reduce task interference. However, such strategies rarely model task transferability in the representation space, which may suppress positive transfer across related tasks or introduce negative transfer from unrelated ones. This makes historical knowledge reuse unreliable and suboptimal. To address this issue, we propose the Trust-Region Guided Selective Representation Transfer (TRUST) framework for prompt-based CL. The key idea is to replace heuristic prompt reuse with transferability-aware source selection in the representation space. TRUST estimates task transferability from prompt-induced representation shifts, constructs layer-wise trust regions to identify rel
    
[^79]: 泊松BCART模型的后验集中性

    Posterior concentration for Poisson BCART models

    [https://arxiv.org/abs/2612.14787](https://arxiv.org/abs/2612.14787)

    本文研究泊松BCART模型，证明了经验L1半度量可用于构造合适的检验函数，并建立了固定设计与随机设计两种设定下后验集中性的充分条件。

    

    检验-筛分（testing-and-sieve）方法是建立贝叶斯分类与回归树（BCART）和贝叶斯可加回归树（BART）模型后验集中率的基本工具。对于高斯模型，可以通过构造合适的检验函数来建立经验 $L_2$ 半度量下的后验集中性，这使得该半度量尤为实用。而对于其他模型（包括广义指数族模型），现有结果通常以 Hellinger 型半度量来表述，在不引入较强有界性假设的情况下，这类半度量难以转化为更直观的损失函数。本文研究泊松 BCART 模型，并证明经验 $L_1$ 半度量允许构造合适的检验函数用于后验集中性分析。我们在固定设计和随机设计两种设定下建立了后验集中的充分条件。对于随机设计设定，……

    arXiv:2612.14787v1 Announce Type: cross  Abstract: The testing-and-sieve approach is a fundamental tool for establishing posterior concentration rates in Bayesian classification and regression trees (BCART) and Bayesian additive regression trees (BART) models. For Gaussian models, posterior concentration under the empirical $L_2$ semimetric can be established via suitable test functions, making this semimetric particularly appealing. For other models, including generalized exponential-family models, existing results are typically formulated in terms of Hellinger-type semimetrics, which are difficult to be translated into more intuitive loss functions without strong boundedness assumptions. In this paper, we study Poisson BCART models and show that the empirical $L_1$ semimetric admits suitable test functions for posterior concentration analysis. We establish sufficient conditions for posterior concentration in both fixed-design and random-design settings. For the random-design setting,
    
[^80]: 专家反演先验：冻结的流匹配策略应从何处开始

    Expert-Inversion Priors: Where Frozen Flow-Matching Policies Should Begin

    [https://arxiv.org/abs/2612.14764](https://arxiv.org/abs/2612.14764)

    提出专家反演先验（EIP），通过从专家反演的起始点学习以观测为条件的先验分布来引导流匹配策略的起始点采样，在融入专家信息的同时保留分布式动作生成，并在12个仿真任务上显著提升平均成功率。

    

    流匹配机器人策略已展现出强大的性能，但它们通常从随机高斯噪声中采样，而没有利用专家演示来显式引导起始点采样。我们研究了动作反演作为实现这种引导的接口。我们的理论分析表明，匹配专家条件起始点分布可以减少专家与策略之间的动作分布失配，同时实验揭示了专家起始点的行为价值及其与当前观测的对应关系。受这些发现的启发，我们提出了专家反演先验（EIP），它从专家反演得到的起始点中学习以观测为条件的先验分布，在融入专家信息的同时保留了分布式的动作生成方式。我们分别用条件高斯先验和条件流先验来实例化EIP。在12个仿真任务中，EIP-Gaussian和EIP-Flow相比基础策略提升了平均成功率。

    arXiv:2612.14764v1 Announce Type: cross  Abstract: Flow-matching robot policies have demonstrated strong performance, yet typically sample from random Gaussian noise without explicitly guiding starting-point sampling using expert demonstrations. We investigate action inversion as an interface for such guidance. Our theoretical analysis shows that matching expert conditional starting-point distributions reduces expert--policy action-distribution mismatch, while experiments reveal the behavioral value of expert starting points and their correspondence with the current observation. Motivated by these findings, we introduce Expert-Inversion Prior (EIP), which learns observation-conditioned priors from expert-inverted starting points, incorporating expert information while retaining distributional action generation. We instantiate EIP with conditional Gaussian and conditional Flow priors. Across 12 simulation tasks, EIP-Gaussian and EIP-Flow improve average success over the base policies by
    
[^81]: 基于离散化与依赖提取的数据驱动诊断模型学习

    Data-Driven Diagnosis Model Learning through Discretization and Dependency Extraction

    [https://arxiv.org/abs/2612.14756](https://arxiv.org/abs/2612.14756)

    提出DeepAutoDiag集成方法，通过序列离散化、异常检测与组件依赖提取，从时间序列数据中自动学习诊断模型，以面向拓扑的序列状态表示和直接学到的依赖关系取代专家手工构建与启发式映射。

    

    基于模型的诊断旨在识别系统异常行为背后的根本原因，这需要运行时的观测数据以及具有表达能力的系统表示。然而，这些系统表示通常由领域专家构建，使得其构建与维护非常耗费资源。与此同时，信息物理系统持续产生的时间序列数据在诊断模型学习方面却在很大程度上未被充分利用。因此，如何从这些数据中自动推导诊断模型仍然是一个悬而未决的挑战。为了解决这一空白，我们提出了DeepAutoDiag，这是一种集成方法，将序列离散化、异常检测与组件依赖提取相结合。在先前工作的基础上，DeepAutoDiag引入了面向拓扑的序列状态表示，并用直接从离散化模型中学习得到的依赖关系取代了启发式的组件映射。借助TimeSHAP等可解释性方法……（摘要原文在此处截断）

    arXiv:2612.14756v1 Announce Type: cross  Abstract: Model-based diagnosis identifies the underlying causes of abnormal system behavior and requires operational observations and an expressive system representation. However, these representations are typically constructed by domain experts, making their construction and maintenance resource-intensive. Meanwhile, cyber-physical systems continuously generate time-series data that remain largely underutilized for diagnosis model learning. Automatically deriving diagnosis models from these data therefore remains an open challenge.   To address this gap, we introduce DeepAutoDiag, an integrated methodology combining sequential discretization, anomaly detection, and component dependency extraction. Building on previous work, DeepAutoDiag introduces topology-oriented sequential state representations and replaces heuristic component mappings with dependencies learned directly from discretization models. Explainability methods, such as TimeSHAP, i
    
[^82]: 通过谱感知可行流形学习弥合物理信息神经网络中的表示与优化鸿沟

    Bridging Representation and Optimization in Physics-Informed Neural Networks via Spectrum-Aware Feasible Manifold Learning

    [https://arxiv.org/abs/2612.14753](https://arxiv.org/abs/2612.14753)

    本文提出了一种即插即用的谱感知可行流形学习（SFML）框架，通过解决表示与优化之间的失配问题，显著提升了物理信息神经网络在求解具有多尺度振荡结构的偏微分方程时的性能。

    

    物理信息神经网络（PINNs）在求解偏微分方程（PDEs）方面取得了显著进展。然而，由于其解具有复杂的多尺度振荡结构，PINNs在反应扩散方程和波动主导方程等具有挑战性的问题上的性能仍然受限。现有方法主要通过增强网络捕获多尺度频率分量的能力来改进谱表示。然而，在软约束训练下，更强的表示能力并不一定能转化为更高的预测精度，甚至可能导致性能下降。我们将这一缺陷归因于表示-优化失配，其源于：1）有限的谱信息整合和 2）严重的优化冲突。为应对这些挑战，我们提出了一种新颖的即插即用谱感知可行流形学习（SFML）框架，该框架集成了一个骨干……（摘要原文在此处截断）

    arXiv:2612.14753v1 Announce Type: cross  Abstract: Physics-Informed Neural Networks (PINNs) have achieved remarkable progress in solving partial differential equations (PDEs). However, their performance on challenging problems such as reaction-diffusion and wave-dominated equations remains limited due to the complex multiscale oscillatory structures of their solutions. Existing approaches mainly improve spectral representation by enhancing the network's ability to capture multiscale frequency components. Nevertheless, under soft-constraint training, stronger representational capacity does not necessarily translate into higher prediction accuracy and may even degrade performance. We attribute this drawback to a representation-optimization mismatch, arising from 1) limited spectral information integration and 2) severe optimization conflicts. To address these challenges, we propose a novel plug-and-play Spectrum-Aware Feasible Manifold Learning (SFML) framework, which integrates a Backbo
    
[^83]: 面向密集森林中风险约束无人机导航的拓扑感知隐藏枝条信念与反事实主动感知

    Topology-Aware Hidden-Branch Beliefs and Counterfactual Active Perception for Risk-Constrained UAV Navigation in Dense Forests

    [https://arxiv.org/abs/2612.14752](https://arxiv.org/abs/2612.14752)

    THICKET提出一个信念空间框架，通过拓扑感知的隐藏枝条信念、反事实主动感知、树干锚定定位与机会约束神经模型预测控制相结合，使无人机能够在GNSS不可靠的密林冠层下实现风险约束的安全自主导航，并给出了轨迹接受中蒙特卡洛误差的有限样本理论界。

    

    在森林冠层下自主飞行无人机非常困难：GNSS信号不可靠，树枝细小且常被其他树枝遮挡，定位误差还会随时间不断累积。我们提出了THICKET，这是一个信念空间框架，它根据对下一步决策真正重要的因素来推理被遮挡的植被，而不是试图精确重建每一个障碍物。该框架结合了随机三维枝条图补全、反事实主动感知、以树干为锚点的定位、机会约束神经模型预测控制以及一个独立的安全监督器。我们还推导了轨迹接受过程中蒙特卡洛误差的有限样本界。在真实的NIBIO和WildScenes森林数据上，结构化推理对导航相关感知的提升远大于其对分割精度的提升（mIoU从0.849提升到0.867；细枝召回率从0.782提升到0.843；关键假阴性减少32.9%）。在导航场景中，任务成功率从……（原文摘要在此处截断）

    arXiv:2612.14752v1 Announce Type: new  Abstract: Flying a UAV autonomously under a forest canopy is hard: GNSS is unreliable, branches are thin and often hidden behind others, and localization error builds up over time. We present THICKET, a belief-space framework that reasons about hidden vegetation in terms of what matters for the next decision, instead of trying to reconstruct every obstacle exactly. It combines stochastic 3D branch-graph completion, counterfactual active perception, trunk-anchored localization, chance-constrained neural model predictive control, and an independent safety supervisor. We also derive a finite-sample bound on the Monte Carlo error in accepting a trajectory. On real NIBIO and WildScenes forest data, structural inference improves navigation relevant perception much more than it improves segmentation accuracy (mIoU: 0.849 to 0.867; thin-branch recall: 0.782 to 0.843; critical false negatives: -32.9%). In the navigation scenario, mission success rises from
    
[^84]: 通过成本感知的多任务同行预测机制治理AI智能体集群

    Governing AI Agent Swarms via Cost-Aware Multi-Task Peer Prediction

    [https://arxiv.org/abs/2612.14735](https://arxiv.org/abs/2612.14735)

    本论文首次实证研究了基于多任务同行预测的支付机制在治理AI智能体集群中的效果，发现其相比简单的原始一致性或固定支付并无明显准确性优势，且大额奖励会导致智能体系统性地合并不同答案。

    

    治理大规模AI智能体集群需要在不逐一验证每个答案的情况下奖励有用的计算。多任务同行预测提供了一条可行路径，即根据智能体在不同任务间答案之间的关系向其支付报酬。据我们所知，本工作首次对控制者在这种支付机制下选择模型提供商提供的LLM推理设置进行了实证研究。我们建模了一个博弈，其中智能体的效用等于奖励乘以同行得分再减去token成本，并评估了六个模型。一项五次运行的在线比较实验发现，该方法与原始一致性支付或固定支付相比没有明显的准确性优势。在对称信号模型中，大额奖励会维持最大努力均衡，在这种均衡状态下，智能体会系统性地合并彼此不同的答案。

    arXiv:2612.14735v1 Announce Type: cross  Abstract: Governing large AI swarms requires rewarding useful computation without verifying every answer. Multi-task peer prediction offers a route by paying agents from relationships among answers across tasks. To our knowledge, we provide the first empirical study of controllers choosing provider-supplied LLM reasoning settings under these payments. We model a game where utility is reward times peer score minus token cost and evaluate six models. A five-run online comparison finds no clear accuracy advantage over raw-agreement or flat payments. In a symmetric signal model, large rewards sustain maximum-effort equilibria in which agents systematically merge distinct answers.
    
[^85]: 克隆不变博弈论AI评估的有限样本极限

    Finite-Sample Limits of Clone-Invariant Game-Theoretic AI Evaluation

    [https://arxiv.org/abs/2612.14727](https://arxiv.org/abs/2612.14727)

    该论文证明博弈论AI评估方法（如偏差评分）在完全信息下的精确克隆不变性并不能保证有限样本噪声下的统计鲁棒性，并通过理论下界与Chatbot Arena真实数据的实验揭示了其可被别名划分操纵的脆弱性。

    

    偏差评分以及通过亲和熵进行的均衡选择等博弈论评估方法，已被提出作为易被操纵的Elo和Bradley-Terry排行榜的克隆不变替代方案。我们证明，完全信息下的精确克隆不变性并不意味着有限样本噪声下的统计克隆鲁棒性。在理论上，即使是在具有唯一极小极大策略的对称二人零和博弈上，均衡评分也不满足一致连续性，这意味着即使仅针对三个固定模型，也不存在一致收敛的点估计；并且在独立同分布的成对比较下，任何试图区分带噪克隆模型与真实挑战模型的点估计器都面临信息论层面的样本量下界。在实证方面，将Chatbot Arena 55k上排名第二的模型的真实对战日志划分为互不相交的别名（不引入任何合成噪声），在多达98.5%的试验中翻转了偏差评分的结果，而Bradley-Terry虚拟（原文截断）……

    arXiv:2612.14727v1 Announce Type: cross  Abstract: Game-theoretic evaluation methods such as Deviation Ratings and equilibrium selection via Affinity Entropy have been proposed as clone-invariant alternatives to manipulation-prone Elo and Bradley-Terry leaderboards. We show that exact clone invariance under complete information does not imply statistical clone robustness under finite-sample noise. Theoretically, even on symmetric two-player zero-sum games with a unique minimax strategy, equilibrium ratings fail uniform continuity, ruling out uniformly consistent point estimation even for three fixed models, and any point estimator distinguishing noisy clones from a genuine challenger under i.i.d. pairwise comparisons faces an information-theoretic sample-size lower bound. Empirically, partitioning the real battle logs of the rank-2 model on Chatbot Arena 55k into disjoint aliases without synthetic noise flips Deviation Ratings in up to 98.5% of trials while leaving Bradley-Terry virtua
    
[^86]: 基于图的消息传递图神经网络用于无线通信模型

    Message Passing GNN for Graph Based Wireless Communication Models

    [https://arxiv.org/abs/2612.14726](https://arxiv.org/abs/2612.14726)

    本文提出了一种基于消息传递的图神经网络框架，利用统一的图表示实现跨不同无线通信场景的通用符号估计，并对比了直接基于信道矩阵邻接结构的FGNN与定义在变换图上的GNN的性能差异。

    

    本文提出了一种消息传递图神经网络（GNN），用于在统一系统模型下对不同通信场景进行符号估计。即使信道矩阵的相关性或稀疏性等特性可能发生变化，底层图表示的使用使得能够针对不同通信类型通用地定义学习型或非学习型的消息传递算法。我们重点阐述了信道矩阵的预处理如何引起图的变化，以及这如何影响GNN的定义。为此，我们比较了直接基于信道矩阵邻接结构的因子图神经网络（FGNN）与定义在变换图上的GNN。所得到的神经网络既可以单独使用来估计符号分布，也可以借助软输入软输出（SISO）检测器为GNN提供先验信息。我们的结果表明，根据场景的不同，FG……（原文摘要在此处截断）

    arXiv:2612.14726v1 Announce Type: cross  Abstract: This paper presents a message passing Graph Neural Networks (GNN) for symbol estimation in different communication scenarios presented under a unique system model. Even if the properties such as the correlations or sparsity of the channel matrix may vary, the use of the underlying graph representation enables a generic definition of learned or non-learned message-passing algorithm for different communication types. We highlight how the prepossessing of the channel matrix brings changes in the graph and how this impacts the definition of GNN. To this end, we compare Factor Graph Neural Network (FGNN) which are directly based on the adjacency of the channel matrix to GNN defined on a transformed graph. The resulting neural networks may be used alone to estimate the symbol distribution or may be helped by a Soft-Input Soft-Output (SISO) detector which provide prior information to the GNN. Our results show that depending on the scenario FG
    
[^87]: 图神经网络与门控循环单元在近似贝叶斯MU-MIMO检测器中的对比

    Graph Neural Networks versus Gated Recurrent Units Only for approximate bayesian MU-MIMO detectors

    [https://arxiv.org/abs/2612.14718](https://arxiv.org/abs/2612.14718)

    该论文对比研究了图神经网络（GNN）与门控循环单元（GRU）在构建近似贝叶斯MU-MIMO检测器中的应用，旨在以较低的计算复杂度实现高性能的信号检测。

    

    多用户多输入多输出（MU-MIMO）通信是蜂窝系统的技术基石之一，从4G到5G乃至未来的系统中都扮演着重要角色。通过因子图来表示这类传输已被证明是定义检测消息传递算法的有效方式。这些算法可分为两大类：第一类依赖于向量消息传递算法，例如向量期望传播（VEP）和向量近似消息传递（VAMP），这类方法以高计算复杂度为代价提供了出色的性能；第二类由图上的标量消息传递算法组成，旨在降低计算复杂度，但代价是性能下降。这两种方法在推理过程中都使用某些近似来估计后验符号分布。机器学习在这一领域受到了越来越多的关注，以应对……（原文摘要在此处被截断）

    arXiv:2612.14718v1 Announce Type: new  Abstract: Multi-User Multiple-Input Multiple-Output (MU-MIMO) communications is one of the technological cornerstones of cellular systems, starting from 4G, up to 5G and beyond. Representation of this kind of transmission via a factor graph has been proven to be an effective way to define message-passing algorithms for detection. These algorithms may be classified into two main categories. The first class relies on vector message passing algorithms such as Vector Expectation Propagation (VEP), Vector Approximate Message Passing (VAMP) for example. This approach offers great performance at the cost of high computational complexity. The second class is composed of scalar message-passing algorithms on the graph that aim to reduce the complexity at the cost of performance degradation. Both of these approaches use some approximations during inference to estimate the posterior symbol distribution. Machine learning has received growing attention to cope 
    
[^88]: 面向分支连通性推断与遮挡树木重建的拓扑感知绞纱Transformer（基于三维点云）

    Topology-Aware Skein Transformers for Branching Connectivity Inference and Occluded Tree Reconstruction from 3D Point Clouds

    [https://arxiv.org/abs/2612.14716](https://arxiv.org/abs/2612.14716)

    本文提出SKTOPOFORMER——一种拓扑感知的绞纱Transformer，通过将竞争性局部分支配置组合为全局可行的有根树形结构，实现了从不完整三维点云中推断分支连通性并重建被遮挡的树木结构，在多项遮挡与跨生态系统基准上取得优异表现。

    

    从不完整的三维点云中恢复树木木质结构，需要解决模糊的分支连通性问题，而不仅仅是重建缺失的几何形状。本文提出了SKTOPOFORMER，这是一种拓扑感知的绞纱Transformer，它将相互竞争的局部分支配置表示为带权重的边界标记图，并通过连通性感知的收缩将它们组合成全局可行的有根树形结构。该框架集成了边界条件注意力、绞纱重耦合正则化、拓扑条件连续几何解码以及可见性感知的循环验证。一个涵盖BioDiv-3DTrees、BRANCH3D和巴罗科罗拉多岛（BCI）的评估框架，针对受控结构遮挡、自然枝叶遮挡、跨传感器重建以及跨生态系统泛化进行了测试。SKTOPOFORMER在30%遮挡条件下实现了57.48%的遮挡分支连通性F1分数（OBC-F1）。

    arXiv:2612.14716v1 Announce Type: new  Abstract: Recovering woody architecture from incomplete three-dimensional point clouds requires resolving ambiguous branch connectivity rather than merely reconstructing missing geometry. This paper introduces SKTOPOFORMER, a topology-aware skein transformer that represents competing local branching configurations as weighted boundary-labelled diagrams and composes them into globally admissible rooted arborescences through connectivity-aware contraction. The framework integrates boundary-conditioned attention, skein recoupling regularization, topology-conditioned continuous geometric decoding, and visibility-aware recurrent verification. An evaluation framework encompassing BioDiv-3DTrees, BRANCH3D, and Barro Colorado Island (BCI) addresses controlled structural occlusion, natural foliage occlusion, cross-sensor reconstruction, and cross-ecosystem generalization. SKTOPOFORMER achieves an occluded branch connectivity F1 (OBC-F1) of 57.48% at 30% hi
    
[^89]: 通过时间调制神经元与双流脉冲注意力释放SNN在目标检测中的潜力

    Unleashing SNNs for Object Detection with Time-Modulated Neuron and Dual-Stream Spiking Attention

    [https://arxiv.org/abs/2612.14713](https://arxiv.org/abs/2612.14713)

    提出了全脉冲目标检测器SpikeDet，通过时间调制的TM-LIF神经元增强表征精度，并采用双流脉冲注意力机制以线性复杂度实现高效空间语义建模，使SNN在目标检测任务上达到最先进性能。

    

    受大脑启发的脉冲神经网络（SNNs）具有显著的能效优势，但在目标检测等基础任务上仍落后于人工神经网络（ANNs），主要原因是精度瓶颈和有限的空间建模能力。为缩小这一差距，我们提出了SpikeDet——一种全脉冲目标检测器，它重新定义了微观神经元模型和宏观注意力机制。其核心是仿生的TM-LIF神经元，通过时间调制的膜动力学增强了表征精度，实现了更精细的输入模式识别，同时保持了计算效率。在此基础上，所提出的双流脉冲注意力采用仅QV的设计，集成了GlobalMixer和LocalAmplifier模块，以线性复杂度实现有效的空间语义建模。这些创新共同使SpikeDet在多个目标检测数据集上实现了最先进的性能。

    arXiv:2612.14713v1 Announce Type: cross  Abstract: Brain-inspired Spiking Neural Networks (SNNs) offer remarkable energy efficiency but still lag behind Artificial Neural Networks (ANNs) in fundamental tasks like object detection, primarily due to the precision bottleneck and limited spatial modeling. To narrow this gap, we propose SpikeDet, a fully spiking object detector that redefines both the microscopic neuron model and macroscopic attention mechanism. At its core, the bio-inspired TM-LIF neuron, with time-modulated membrane dynamics, enhances representational precision and achieves finer input pattern recognition, while maintaining computational efficiency. Building upon this, the proposed Dual-Stream Spiking Attention employs a QV-only design that integrates GlobalMixer and LocalAmplifier modules, facilitating effective spatial semantic modeling with linear complexity. Together, these innovations empower SpikeDet to achieve the state-of-the-art performance across multiple object
    
[^90]: Olympus：一个用于训练可部署的基于强化学习的拥塞控制算法的模块化框架

    Olympus: A Modular Framework for Training Deployment-Ready Reinforcement Learning-Based Congestion Control

    [https://arxiv.org/abs/2612.14711](https://arxiv.org/abs/2612.14711)

    Olympus 是一个模块化框架，它将环境、状态表示、动作空间、奖励函数和学习器解耦为可互换组件，支持单/多智能体训练、模拟与真实传输栈以及策略与应用的解耦，从而让基于强化学习的拥塞控制算法更易于扩展、复现、比较并直接部署。

    

    基于强化学习的拥塞控制作为一种有前景的方法持续受到关注，它能够使发送行为适应多样且不断变化的网络条件。然而，现有方案往往嵌入在定制的训练与部署流水线中，导致其难以扩展，其实验评估也难以复现或进行对比。我们提出了 Olympus，一个模块化框架，它将环境、状态表示、动作空间、奖励函数和学习器解耦为可互换的组件。在统一的编排模型下，Olympus 支持单智能体与多智能体训练、并行经验收集，以及模拟和真实的传输协议栈（包括受控仿真环境）。它还将策略执行与训练时使用的流量生成器解耦，使学习到的方案能够在客户端和服务器应用程序不做任何修改的情况下运行。使用 Olympus，我们实现并成功地……（原文摘要在此处截断）

    arXiv:2612.14711v1 Announce Type: new  Abstract: Reinforcement learning-based congestion control has attracted sustained attention as a promising approach to adapting sending behaviour to diverse and changing network conditions. However, existing schemes are often embedded in bespoke training and deployment pipelines, making them difficult to extend and their experimental evaluations difficult to reproduce or compare. We present Olympus, a modular framework that separates the environment, state representation, action space, reward function, and learner into interchangeable components. Olympus supports single-agent and multi-agent training, parallel experience collection, simulated and real transport stacks, including controlled emulation, under a common orchestration model. It also decouples policy execution from the traffic generator used during training, allowing learnt schemes to operate with unchanged client and server applications. Using Olympus, we implemented and successfully re
    
[^91]: FARRMAC：基于对抗校准的快速近似运行时鲁棒性度量

    FARRMAC: Fast Approximate Runtime Robustness Metric with Adversarial Calibration

    [https://arxiv.org/abs/2612.14699](https://arxiv.org/abs/2612.14699)

    FARRMAC是一种运行时监控器，通过将logit间隔除以局部梯度范数来一阶估计当前输入到最近决策边界的L2距离，并利用分割共形预测结合离线对抗攻击进行校准，克服了传统置信度分数无法量化输入空间中类别边界距离的缺陷。

    

    面向深度感知分类器（例如自动驾驶车辆中的分类器）的运行时监控器，通常通过读取输出分布来报告置信度、能量或分布外分数。这些分数是当前帧logits的函数。因此，两个帧可能携带相似的logits，从而得到相似的分数，但其中一个帧实际上比另一个更接近类别边界的变化，而且这些分数都没有提供可以表述该距离的度量单位。退化会使输入发生偏移，因此真正关心的距离存在于输入空间中。我们提出了FARRMAC，一种直接在输入空间中度量该距离的运行时监控器。对于每一帧，它将logit间隔除以局部间隔梯度范数（仅需一次额外的反向传播的计算开销），从而获得当前输入到最近决策边界的L2距离的一阶估计。分割共形预测（split conformal prediction）利用对留出的干净数据进行的离线最近L2攻击来校准该估计。

    arXiv:2612.14699v1 Announce Type: new  Abstract: Runtime monitors for deep perception classifiers, like in autonomous vehicles, typically read the output distribution and report a confidence, energy, or out-of-distribution score. These scores are functions of the logits at the current frame. Two frames can therefore carry similar logits, and so similar scores, while one of them sits far closer to a class change than the other, and neither score names a unit in which that distance could be stated. Degradation moves the input, so the distance of interest lives in the input space. We introduce FARRMAC, a runtime monitor that measures it there. For every frame it divides the logit margin by the local margin-gradient norm, at the cost of one additional backward pass, and obtains a first-order estimate of the $L_2$ distance from the current input to the nearest decision boundary. Split conformal prediction calibrates this estimate against an offline nearest-$L_2$ attack on held-out clean dat
    
[^92]: 基于超网络自编码器实现未知成分混合物的零样本光谱解混

    Zero-shot spectral unmixing of mixtures with unknown constituents by a hypernetwork autoencoder

    [https://arxiv.org/abs/2612.14698](https://arxiv.org/abs/2612.14698)

    该论文提出摊销式光谱解混方法，通过交叉注意力超网络在推理时动态生成解码器权重，实现了对成分未知混合物的零样本光谱解混，并在训练中从未见过的吸收体上达到100%端元匹配率。

    

    神经网络自编码器能够在没有浓度标签的情况下，将多组分样品的光谱分解为纯组分光谱（端元）和丰度，但其解码器权重在训练时即被固定，因此任何新的样品成分都需要重新训练。这项工作引入了摊销式光谱解混，其中交叉注意力超网络在推理时根据输入数据生成解码器权重：从一组N个成分未知的混合光谱中，它输出K个端元光谱和一个N×K的浓度矩阵，随后由一个无参数的线性解码器重建混合光谱。该模型在一个包含1050种吸收体的库上以情景式训练方式在合成混合物上训练，这些吸收体涵盖窄线、多峰光谱、宽带以及带基线的复合光谱，因此模型学到的是解混这一过程本身，而非特定光谱。在训练中从未见过的保留吸收体上，该模型实现了100%的端元匹配率……

    arXiv:2612.14698v1 Announce Type: cross  Abstract: Neural network autoencoders decompose spectra of multi-constituent samples into pure-component spectra (endmembers) and abundances without concentration labels, but their decoder weights are fixed at training time, so any new sample composition requires retraining. This work introduces amortized spectral unmixing, in which a cross-attention hypernetwork generates the decoder weights from the input data at inference time: from a set of N mixed spectra of unknown composition it outputs K endmember spectra and an N x K concentration matrix, from which a parameter-free linear decoder reconstructs the mixtures. Trained episodically on synthetic mixtures from a library of 1050 absorbers spanning narrow lines, multi-peak spectra, broad bands and composite spectra with baselines, the model learns the process of unmixing rather than specific spectra. On held-out absorbers never seen during training it achieves a 100% endmember match rate, a mea
    
[^93]: 多任务联邦学习框架的性能分析与优化

    Performance Analysis and Optimization for a Multi-tasking Federated Learning Framework

    [https://arxiv.org/abs/2612.14697](https://arxiv.org/abs/2612.14697)

    本文提出了可同时训练多个模型的联邦学习框架FedSAP，通过预热轮次、伪梯度、类别加权和双余弦衰减自适应学习率等优化手段，在多种边缘设备、7种优化器和3个数据集上进行了性能分析与优化，显著提升了联邦学习的泛化能力和收敛效果。

    

    联邦学习（FL）近年来发展迅速，这得益于其在保持高准确率的同时增强隐私和安全性的优势。然而，过拟合、自适应优化、客户端异构性和通信效率等挑战影响了其在真实场景中的表现。因此，对服务器及其客户端的优化在联邦学习中扮演着重要角色。本文提出了FedSAP，一个能够同时训练多个模型的联邦学习框架。为了提升泛化能力和模型收敛性，我们采用了预热轮次、伪梯度、类别加权以及带双余弦衰减的自适应学习率等改进措施。具体而言，我们在多种边缘设备上，针对7种优化器（即FedAvg、FedProx、SCAFFOLD、FedAvgM、FedOpt、FedAdam和FjORD）以及3个不同数据集（包括我们提出的RSSITag、VGG-Face2和FERPlus）进行了一次仿真实验和两次分布式实验。

    arXiv:2612.14697v1 Announce Type: new  Abstract: Federated learning (FL) has been growing rapidly in recent years, thanks to its advantages in enhancing privacy and security while maintaining high accuracy. However, challenges such as overfitting, adaptive optimization, client heterogeneity, and communication efficiency impact real-world performance. Hence, optimizations for both the server and its clients play an important role in federated learning. This paper suggests FedSAP, a federated learning framework for training multiple models at once. To improve generalization and model convergence, we leverage enhancements such as warm-up rounds, pseudo-gradient, class weighting, and adaptive learning rates with dual cosine decay. Specifically, we conducted one simulated and two distributed experiments covering 7 optimizers, namely FedAvg, FedProx, SCAFFOLD, FedAvgM, FedOpt, FedAdam, and FjORD over 3 different datasets, including our RSSITag, VGG-Face2, and FERPlus, on various edge devices
    
[^94]: 面向多区域能源系统建模的AI天气预报中的注意力与显著性分析

    Attention and Saliency in AI Weather Forecasts for Multi-Regional Energy System Modeling

    [https://arxiv.org/abs/2612.14689](https://arxiv.org/abs/2612.14689)

    该论文将预训练天气模型的注意力回溯用于谱聚类区域划分，并结合决策导向显著性分析解释各区域备用容量决策，在美国冬季高压压力日上相比州和人口普查分区将决策后悔度降低8%至9%。

    

    诸如WeatherNext 2等预训练天气模型可以被理解为生成式图Transformer，能够为数千个地点采样生成集合预报。我们在一个多区域能源系统模型中使用这些样本，该模型通过随机优化为每个区域设定一个运行备用容量。在区域划分方面，我们使用注意力回溯这一跨层注意力的常用汇总方法，构建地点之间的相似性图，并通过谱聚类对其进行划分。随后，我们采用决策导向显著性分析这一基于梯度的归因方法，展示天气模型内部状态的哪些部分驱动了各区域的备用容量决策。我们以决策后悔度对区域进行评分，在成本函数平滑的情况下，该后悔度近似等于区域内各地点自身最优备用容量的加权离散程度。在天气模型训练期之后的一个美国冬季数据上，在高压压力日，基于注意力回溯的区域划分相比同等数量的州和人口普查分区，将决策后悔度降低了8%至9%。

    arXiv:2612.14689v1 Announce Type: new  Abstract: Pretrained weather models such as WeatherNext 2 can be understood as generative graph transformers that sample ensembles for thousands of locations. We use these samples in a multi-regional energy system model that sets one operating reserve per region by stochastic optimization. For regionalization, we use attention rollout, a common summary of attention across layers, as a similarity graph between locations and partition it by spectral clustering. We then use decision-focused saliency, a gradient-based attribution, to show which parts of the weather model's internal state drove each region's reserve. We score regions by decision regret, which is approximately the weighted spread of each location's own optimal reserve within its region when costs are smooth. On a U.S. winter after the weather model's training period, attention-rollout regions had 8 to 9% lower regret than states and census divisions of equal number on high-stress days. 
    
[^95]: 用比较算子替换QKV（查询-键-值）机制

    Replacing QKV with a Comparison Operator

    [https://arxiv.org/abs/2612.14672](https://arxiv.org/abs/2612.14672)

    该论文提出用一个共享网络评估的单个反对称比较算子完全取代QKV注意力机制，无需依赖训练即可实现精确守恒与平移不变性，守恒残差比注意力基线小500万倍。

    

    查询-键-值（QKV）注意力是建模交互实体的默认基础组件。我们用一个单一的反对称比较算子替换了整个QKV机制，该算子由一个共享网络对每对实体的两种排列顺序进行评估。反对称交互、相对几何特征和无偏置聚合使得交互通道中能够实现精确的离散守恒、平移不变性以及逐层动量守恒，且这些性质与训练无关。该算子统一了反对称注意力分数、Bradley-Terry比较模型、Plackett-Luce排序以及Saaty的倒数型AHP层次分析判断。奇偶分解方法在保持守恒保证的同时，将成对交互与共享的环境信息分离开来。在N体动力学、QM9和MD17乙醇数据集上的实验表明，该方法实现了浮点精度级别的平移不变性，其守恒残差比注意力基线小500万倍。

    arXiv:2612.14672v1 Announce Type: new  Abstract: Query-key-value (QKV) attention is the default primitive for modeling interacting entities. We replace the entire QKV machinery with a single antisymmetric comparison operator, evaluated by one shared network on both orderings of each pair. Antisymmetric interactions, relative geometric features, and bias-free aggregation provide exact discrete conservation, translation invariance, and layer-wise momentum conservation in the interaction channel, independent of training. The operator unifies antisymmetric attention scores, Bradley-Terry comparison, Plackett-Luce ranking, and Saaty's reciprocal AHP judgments. An odd-even decomposition separates pairwise interactions from shared environmental information while preserving the conservation guarantees. Experiments on N-body dynamics, QM9, and MD17 ethanol demonstrate translation invariance to floating-point precision and a conservation residual 5 million times smaller than attention baselines.
    
[^96]: 带预测的秘书问题：完美一致性下的最优鲁棒性

    Secretary with Predictions: Optimal Robustness under Perfect Consistency

    [https://arxiv.org/abs/2612.14669](https://arxiv.org/abs/2612.14669)

    本文确定了带预测的秘书问题在完美一致性约束下的最优鲁棒性，并证明仅利用两个最大预测值及候选人身份即可达到约0.306的最优鲁棒性，与拥有全部预测时相同。

    

    我们确定了带预测的秘书问题在完美一致性约束下的最优鲁棒性，并证明两个预测即足以达到该最优值。完美一致性要求当预测正确时，算法以概率1选中最佳候选人。我们给出了一种仅使用两个最大预测值及其对应候选人身份的算法，在任意预测下以至少 $S^\star\approx0.306$ 的概率选中最佳候选人。即使是拥有所有候选人预测的完美一致性算法，也无法保证更大的最坏情况期望收益比。若仅有预测最佳候选人的身份及其预测值，则最优鲁棒性为 $\frac{1+e^{-2}}{4}\approx0.284$。因此，两个预测即可达到拥有全部预测时可获得的最优值，而单个预测则不能。我们进一步将这些结果扩展到平滑竞争性保证。使用单个预测时，我们实现了期望……（摘要原文截断）

    arXiv:2612.14669v1 Announce Type: cross  Abstract: We determine the optimal robustness under perfect consistency for the secretary problem with predictions, and show that two predictions suffice to attain it. Perfect consistency requires selecting the best candidate with probability one when the predictions are correct. We give an algorithm that uses only the two largest predicted values and their candidate identities and selects the best candidate with probability at least $S^\star\approx0.306$ under arbitrary predictions. No perfectly consistent algorithm can guarantee a larger worst-case expected reward ratio, even with predictions for all candidates. With only the predicted-best candidate's identity and predicted value, the optimal robustness is $\frac{1+e^{-2}}{4}\approx0.284$. Thus, two predictions attain the optimum achievable with all predictions, whereas one does not.   We further extend these results to smooth competitive guarantees. With a single prediction, we achieve expec
    
[^97]: 基于Swin Transformer与动态加权门控的边缘设备联邦学习多模态情感识别增强方法

    Enhancing Multimodal Emotion Recognition with Swin Transformers and Dynamic Weighted Gating for Federated Learning on Edge Devices

    [https://arxiv.org/abs/2612.14667](https://arxiv.org/abs/2612.14667)

    本文提出SWIN-DWG多模态情感识别流水线，通过交替交叉注意力与自注意力机制在EAV数据集上达到79.24%的准确率，并提出non-IID多模态数据划分标准和FedSAP联邦学习框架，在NVIDIA边缘设备上实现了有效部署。

    

    在本文中，我们提出了一种用于多模态情感识别的深度学习流水线，该流水线利用了Swin Transformer和动态加权门控（SWIN-DWG），其编码器机制被设计为交替使用交叉注意力和自注意力，从而增强了从脑电-音视频（EEG-AudioVideo，EAV）数据集中学习多模态特征的能力，实现了79.24%的平均准确率，相比近期的一个流水线提升了8.38%。接下来，我们提出了一种专门针对EAV数据集的非独立同分布（non-IID）多模态数据划分标准。此外，通过包含FedAvg、FedBN和FedPer三种方法的FedSAP框架，我们在两个仿真场景中展示了在多模态学习方面相比传统联邦学习框架的指标提升。最后，我们还在四款不同的NVIDIA边缘设备上进行了另外两个部署案例。

    arXiv:2612.14667v1 Announce Type: cross  Abstract: In this paper, we present a deep learning pipeline for multimodal emotion recognition that utilizes Swin Transformers and Dynamic Weighted Gating (SWIN-DWG), where the encoder's mechanism is designed sequentially to alternate between cross-attention and self-attention, thereby enhancing the ability to learn multimodal features from the EEG-AudioVideo (EAV) dataset and achieving a mean accuracy of 79.24%, which represents an 8.38% improvement over a recent pipeline. Next, we propose a non-independent and identically distributed (non-IID) multimodal data partitioning criteria, specifically for the EAV dataset. In addition, with our FedSAP framework of three methods, including FedAvg, FedBN, and FedPer, we illustrate metric improvements compared to the traditional federated learning framework in terms of multimodal learning through two simulation scenarios. Finally, another two deployment cases were conducted on four different NVIDIA edge
    
[^98]: SeeChem：面向视觉语言模型三维化学推理的诊断基准

    SeeChem: A Diagnostic Benchmark for 3D Chemical Reasoning in Vision-Language Models

    [https://arxiv.org/abs/2612.14655](https://arxiv.org/abs/2612.14655)

    该论文提出了SeeChem诊断基准，通过共享分子实例的三阶段评估框架（空间关系识别、化学规则应用、综合化学推理），系统性检验视觉语言模型在三维分子空间推理方面的能力短板。

    

    视觉语言模型（VLM）在涉及分子理解和科学推理的化学任务上已展现出令人瞩目的性能。然而，现有的化学基准主要聚焦于分子图、二维结构、光谱学和实验流程，对三维分子推理的探索仍然不足。三维分子结构编码了立体化学和反应几何中至关重要的空间关系，为检验VLM能否将视觉感知与化学知识有效融合提供了严格的测试。我们提出了SeeChem，一个用于评估VLM三维分子推理能力的诊断基准。通过在各任务间共享相同的分子实例，SeeChem将评估组织为三个阶段：空间关系识别、化学规则应用和综合化学推理。该基准涵盖两个类别：立体化学推理（包括CIP优先级判定和Re/Si面判定），以及构象与反应……（原文在此处截断）

    arXiv:2612.14655v1 Announce Type: cross  Abstract: Vision-language models (VLMs) have shown promising performance on chemistry tasks involving molecular understanding and scientific reasoning. However, existing chemistry benchmarks mainly focus on molecular graphs, 2D structures, spectroscopy, and experimental procedures, leaving 3D molecular reasoning underexplored. 3D molecular structures encode essential spatial relationships for stereochemistry and reaction geometry, providing a stringent test of whether VLMs can integrate visual perception with chemical knowledge. We introduce SeeChem, a diagnostic benchmark for evaluating 3D molecular reasoning in VLMs. Using shared molecular instances across tasks, SeeChem organizes evaluation into three stages: spatial relation identification, chemical rule application, and integrated chemical reasoning. The benchmark covers two categories: stereochemical reasoning, including CIP priority and Re/Si face assignment, and conformational and reacti
    
[^99]: CrowdSPH：一种面向密集人群仿真的可学习弱可压缩SPH模型

    CrowdSPH: A Learnable Weakly Compressible SPH Model for Dense Crowd Simulation

    [https://arxiv.org/abs/2612.14653](https://arxiv.org/abs/2612.14653)

    CrowdSPH是首个面向密集人群仿真的可学习弱可压缩SPH模型，它在保留弱可压缩SPH力结构的同时，从真实个体轨迹中学习密度估计与状态方程，从而在高密度疏散场景下实现更稳定、更真实的人群运动仿真。

    

    人群仿真对于疏散规划和公共安全管理至关重要。现有的基于社会力模型的学习方法假设人群运动是由个体对邻居的响应产生的。然而，随着密度的升高，行人运动越来越多地受到集体力学的支配，这打破了该假设，尤其是在密集疏散场景中。而现有基于光滑粒子流体动力学（SPH）的人群模型仍然使用手工设计的密度估计和状态方程。我们提出了CrowdSPH，一种建立在弱可压缩SPH之上的学习型人群仿真模型，利用其在高密度下的稳定性。CrowdSPH是首个用于密集人群仿真的可学习弱可压缩SPH模型。它在保留弱可压缩SPH力结构的同时，从真实的个体智能体轨迹中学习密度和状态方程。在Juelich密集人群疏散数据集上的实验……（摘要原文在此处截断）

    arXiv:2612.14653v1 Announce Type: new  Abstract: Crowd simulation is crucial for evacuation planning and public safety management. Existing learned methods built on the social force model assume that crowd motion is generated by individual-level responses to neighbors. However, as density rises, pedestrian motion becomes increasingly governed by collective mechanics, which breaks this assumption, especially in dense evacuation scenarios. Yet existing crowd models based on smoothed particle hydrodynamics (SPH) keep density estimation and the equation of state hand-crafted. We propose CrowdSPH, a learned crowd simulation model built on weakly compressible SPH, leveraging its stability at high densities. CrowdSPH is the first learnable weakly compressible SPH model for dense crowd simulation. It retains the weakly compressible SPH force structure while learning density and the equation of state from real per-agent trajectories. Experiments on the Juelich dense crowd evacuation datasets de
    
[^100]: 测得的干预价值取决于评估设置：判别式VLM幻觉基准中的归因研究

    Measured Intervention Value Depends on the Evaluation Setting: Attribution in Discriminative VLM Hallucination Benchmarks

    [https://arxiv.org/abs/2612.14640](https://arxiv.org/abs/2612.14640)

    论文提出残差干预价值（RIV）指标来衡量推理时干预是否真正为VLM幻觉判别添加了样本特定信息，发现测得的干预价值依赖于评估设置（基线保留信息、源图像分组、预测器族）的选择，且压缩基线会制造表观价值。

    

    推理时干预可以提升视觉语言模型（VLM）在判别式幻觉基准上的准确率，但准确率的提升并不能证明该干预添加了关于真实答案的样本特定信息。我们将这种信息度量为残差干预价值（RIV）：当标签预测器额外接收干预响应时，留出集上对数损失的下降量。测得的RIV取决于三个选择：保留的基线信息、源图像分组以及预测器族。压缩的基线会产生表观价值，即使响应完全由基线状态决定，因为响应恢复了被省略的信息。我们的匹配预测器评估明确声明了所有三个选择，在两个预测器之间匹配折划分、预处理和选择过程，并允许选择过程返回无响应预测器。在POPE上，LLaVA-1.5/VGA的XGBoost NLL-RIV（10⁻³）从+57.5下降

    arXiv:2612.14640v1 Announce Type: new  Abstract: Inference-time interventions improve VLM accuracy on discriminative hallucination benchmarks, but an accuracy gain does not show that the intervention adds sample-specific information about the ground-truth answer. We measure this information as Residual Intervention Value (RIV): the held-out log-loss reduction when a label predictor also receives the intervention response (the change in the Yes-No margin). Measured RIV depends on three choices: retained baseline information, source-image grouping, and predictor family. A compressed baseline creates apparent value even when the response is fully determined by the baseline state, because the response restores what was omitted. Our matched-predictor evaluation declares all three choices, matches folds, preprocessing, and selection between the two predictors, and allows selection to return the response-free predictor. On POPE, XGBoost NLL-RIV ($10^{-3}$) for LLaVA-1.5/VGA falls from $+57.5$
    
[^101]: SAFE：面向不完整多模态学习的共享锚定框架与可靠残差校正

    SAFE: A Shared-Anchored Framework with Reliable Residual Correction for Incomplete Multimodal Learning

    [https://arxiv.org/abs/2612.14638](https://arxiv.org/abs/2612.14638)

    SAFE提出将模态解耦为共享表示（聚合为稳定预测锚点）与特定表示（作为互补残差校正），在模态缺失时仅估计可迁移的共享表示并选择性引入残差校正，从而在不完整多模态学习中实现稳健预测。

    

    不完整多模态学习旨在任意模态缺失模式下保持稳健的预测能力。现有的基于插补的方法可能会重构出看似合理但与样本不一致的模态特定证据，而无插补方法则常常面临表示鲁棒性与互补信息保持之间的权衡。为应对这一挑战，我们提出了SAFE——一个共享锚定框架，它将每个模态解耦为具有非对称预测角色的共享表示和特定表示。共享表示被聚合为稳定的预测锚点，而特定表示则作为互补的残差校正。当某一模态缺失时，SAFE仅从已观测模态中估计其可迁移的共享表示，并省略不可用的特定分量。源自已观测特定表示的残差校正被选择性地融入预测过程。

    arXiv:2612.14638v1 Announce Type: cross  Abstract: Incomplete multimodal learning aims to maintain robust prediction under arbitrary patterns of missing modalities. Existing imputation-based methods may reconstruct plausible yet sample-inconsistent modality-specific evidence, while imputation-free methods often face a trade-off between representation robustness and the preservation of complementary information. To address this challenge, we propose SAFE, a Shared-Anchored Framework that disentangles each modality into shared and specific representations with asymmetric predictive roles. Shared representations are aggregated into a stable prediction anchor, whereas specific representations serve as complementary residual corrections. When a modality is missing, SAFE estimates only its transferable shared representation from the observed modalities and omits the unavailable specific component. Residual corrections derived from observed specific representations are selectively incorporate
    
[^102]: 条件化于控制：一种用于跨工厂异常检测的潜在世界模型

    Conditioning on Control: A Latent World Model for Cross-Plant Anomaly Detection

    [https://arxiv.org/abs/2612.14630](https://arxiv.org/abs/2612.14630)

    该论文提出一种以记录的执行器动作为条件的潜在世界模型，通过识别与匹配跨工厂的运行状态、并将源工厂动力学作为先验迁移到目标工厂，实现了跨工业工厂的异常检测，并从理论上分析了迁移先验何时有效、何时产生负迁移。

    

    水位或流量的变化可能是控制器动作引发的常规响应，其对监控的意义取决于工厂当时正在做什么以及它本应如何响应。本文提出一种潜在世界模型，用于在共享可测量过程回路的工业工厂之间迁移此类预期。该模型学习以记录的执行器动作为条件的多步传感器预测；它利用正常运行历史的中心点识别运行状态，通过观测到的传感器响应匹配源工厂与目标工厂的运行状态，并将匹配到的源动力学作为拟合目标动力学的先验。经过校准的预测惊讶度得分将预测差异转化为告警。在标量转移模型中，我们推导了迁移先验何时能够降低估计误差、何时会导致负迁移。我们在安全水处理与水分配两个测试平台上开展了双向评估，以区分控制……

    arXiv:2612.14630v1 Announce Type: cross  Abstract: A change in water level or flow can be a routine response to a controller action. Its significance for monitoring depends on what the plant was doing and how it should have responded. This paper proposes a latent world model for transferring such expectations between industrial plants that share a measurable process loop. The model learns multi-step sensor predictions conditioned on recorded actuation. It uses medoids of normal operating histories to identify regimes, matches source and target regimes through their observed sensor responses, and uses the matched source dynamics as a prior for fitting target dynamics. A calibrated forecast-surprise score converts discrepancies into alarms. In a scalar transition model, we derive when a transferred prior reduces estimation error and when it causes negative transfer. We specify a bidirectional evaluation on the Secure Water Treatment and Water Distribution testbeds to distinguish the cont
    
[^103]: DNOF：面向高维小样本表格学习的多样化神经斜森林

    DNOF: Diverse Neural Oblique Forest for High Dimensional, Low Sample Size Tabular Learning

    [https://arxiv.org/abs/2612.14618](https://arxiv.org/abs/2612.14618)

    提出DNOF模型，通过为每棵树配备独立的特征门控网络生成依赖输入的多样化特征子空间，并结合共享参数的统一斜决策网络构建斜树集成，有效解决了高维小样本表格学习中学习不稳定与泛化差的问题。

    

    深度表格模型在高维小样本（HDLSS）设置中常常表现不佳，特征数量的激增与样本数量的有限会导致学习不稳定和泛化能力差。现有的神经树依赖随机子空间分配来实现树间多样性，而深度表格学习方法在利用高维信息方面效果不佳。关键问题在于，这两种范式都无法产生依赖于输入的基学习器多样性。为应对这些挑战，我们提出了多样化神经斜森林（DNOF）。它为每棵树配备一个独立的特征门控网络，生成树特有的多样化特征子空间，从而实现高维空间中的有效学习。随后采用统一斜决策网络构建具有共享参数的斜树集成，使模型能够学习表达力强的非轴对齐决策边界。最终预测通过……

    arXiv:2612.14618v1 Announce Type: cross  Abstract: Deep tabular models often struggle in high-dimensional, low-sample-size (HDLSS) settings, where a proliferation of features and limited samples induce unstable learning and poor generalization. Existing neural trees rely on random subspace assignment for inter-tree diversity, and deep tabular learning methods are ineffective at harnessing high-dimensional information. Critically, neither paradigm produces diversity among base learners that depends on the input. To address these challenges, we propose the Diverse Neural Oblique Forest (DNOF). It equips each tree with an independent feature gating network, producing tree-specific diverse feature subspaces that enable effective learning in high-dimensional spaces. A Unified Oblique Decision Network is then employed to build an ensemble of oblique trees with shared parameters, allowing expressive non-axis-aligned decision boundaries to be learned. The final prediction is obtained through a
    
[^104]: SpatialRT：照片级真实感具身仿真超过200倍的加速

    SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation

    [https://arxiv.org/abs/2612.14607](https://arxiv.org/abs/2612.14607)

    提出独立纯CUDA渲染引擎SpatialRT，将物理仿真与视觉渲染完全解耦，实现照片级真实感具身仿真超过200倍的加速，并配套发布连通街道、空域与室内空间的城市规模交互式世界SpatialWorld。

    

    训练通用具身智能体需要在同一个物理世界中，跨机械臂操作、足式运动、室内导航和三维飞行等任务进行大规模闭环交互。然而，现有仿真器将物理仿真与重量级的图形渲染管线捆绑在一起，形成了视觉并发瓶颈：一旦开启照片级真实感相机，单GPU并发能力便骤降至约1,000个世界，并导致无头计算集群上的在线训练停滞不前。我们提出SpatialRT，一个独立的纯CUDA渲染引擎，将物理仿真与视觉渲染完全解耦；同时配套推出SpatialWorld，一个城市规模的交互式世界，将街道和空域与可进入的两层室内空间连通。SpatialRT能在数秒内将静态几何与全局光照编译为一个共享的O(1) GPU场景缓存，并通过度量深度在CUDA寄存器中将其与动态机器人、物体和同伴智能体（由任意物理后端驱动）融合。该系统兼容Unreal Engine 5、Isaac Lab、RoboLab和MuJoCo。

    arXiv:2612.14607v1 Announce Type: cross  Abstract: Training generalist embodied agents requires massive closed-loop interaction across manipulation, legged locomotion, indoor navigation, and 3D flight in one physical world. Yet existing simulators lock physics to heavy graphics pipelines, creating a visual concurrency wall: opening photorealistic cameras collapses single-GPU concurrency to ~1,000 worlds and stalls online training on headless compute clusters. We present SpatialRT, a standalone pure-CUDA rendering engine that completely decouples physics from visual rendering, paired with SpatialWorld, a city-scale interactive world connecting streets and airspace to enterable two-story interiors. SpatialRT compiles static geometry and global illumination in seconds into one shared O(1) GPU scene cache, fusing it in CUDA registers by metric depth with dynamic robots, objects, and peer agents stepped by any physics backend. Compatible with Unreal Engine 5, Isaac Lab, RoboLab, and MuJoCo 
    
[^105]: 序列推荐中复合误差的几何特征

    Geometric Signatures of Compounding Error in Sequential Recommendation

    [https://arxiv.org/abs/2612.14596](https://arxiv.org/abs/2612.14596)

    该论文首次从隐藏状态几何的角度刻画了序列推荐中预测反馈导致的误差累积现象，发现自回归生成的隐藏状态轨迹更直、偏离干净参考状态，并会穿越模型的自然激活流形，进而扩展 Ollivier-Ricci 曲率来度量误差传播。

    

    当序列推荐系统将其预测结果反馈到输入历史中时，初始的排序误差可能会影响后续的推荐。我们研究了这种误差传播如何改变模型隐藏状态的几何结构。通过用反事实替代项替换观测用户序列中的物品，我们将返回观测序列的延续与自回归生成的延续进行比较。在三个亚马逊评论（Amazon Reviews）类别中，自回归生成的延续与干净轨迹保持分离，并显示出更低的检索准确率。它们的隐藏状态路径表现出更低的弯曲能量和更高的直线性，同时远离干净的参考状态。结合流形绕行比率的增加，这些发现与轨迹穿越模型自然激活流形的情形相一致。为了度量相邻上下文的演化方式，我们将 Ollivier-Ricci 曲率从静态物品邻域进行了扩展（原文摘要至此截断）。

    arXiv:2612.14596v1 Announce Type: cross  Abstract: When sequential recommenders feed their predictions back into the input history, an initial ranking error can affect subsequent recommendations. We study how this error propagation changes the geometry of the model's hidden states. By replacing items in observed user sequences with counterfactual alternatives, we compare continuations that return to the observed sequence with those generated autoregressively. Across three Amazon Reviews categories, autoregressive continuations remain separated from the clean trajectories and show lower retrieval accuracy. Their hidden-state paths exhibit lower bending energy and greater straightness, while moving farther from clean reference states. Together with increased manifold detour ratios, these findings are consistent with trajectories that cut across the model's natural activation manifold. To measure how nearby contexts evolve, we extend Ollivier-Ricci curvature from static item neighbourhood
    
[^106]: 通过翻转图将强化学习应用于快速矩阵乘法

    Applying Reinforcement Learning to Fast Matrix Multiplication via Flip Graphs

    [https://arxiv.org/abs/2612.14593](https://arxiv.org/abs/2612.14593)

    本文提出一种基于决策Transformer的强化学习方法，通过在翻转图上学习有效的随机游走路径，成功地将矩阵乘法秩缩减方法推广到更多小型矩阵乘法格式。

    

    自从Volker Strassen发现将2×2×2矩阵乘法的秩从8降低到7以来，人们开发了各种方案来发现秩缩减——有些是直接的，有些依赖于早期的缩减。该问题面临着探索空间庞大以及涉及大量对称性的挑战。在本工作中，我们首先回顾并推进了一种通过在（项重写）“翻转图”上进行随机游走来寻找秩缩减的方案。接下来，受强化学习思想的启发，我们开发了一个模型，用于推断更有效的翻转图遍历路径。我们使用将2×2×2乘法秩从8降低到7的成功且高效的随机游走序列来训练一个决策Transformer。我们使用训练好的决策Transformer来推断其他小型格式矩阵乘法（如2×3×3、2×3×4等）的秩缩减。

    arXiv:2612.14593v1 Announce Type: new  Abstract: Beginning with Volker Strassen's discovery, which reduced the rank for $2 \times 2 \times 2$ matrix multiplication from $8$ to $7$, a variety of schemes have been developed and used to discover rank reductions -- some direct and some dependent on earlier reductions. The problem poses challenges related to the large exploration space and the plethora of symmetries involved. In the present work, we first review and advance a scheme for finding reductions by random walks on (term-rewriting) ``flip graphs''. Next, inspired by reinforcement learning ideas, we develop a model for inferring more effective tours of flip graphs. We train a decision transformer using successful and efficient random-walk sequences that reduce the $2 \times 2 \times 2$ multiplication rank from $8$ to $7$. We use the trained decision transformer to infer rank reductions in other small-format matrix multiplications such as $2 \times 3 \times 3$, $2 \times 3 \times 4$,
    
[^107]: 通过反演稀疏的无人机大气观测数据对高北极甲烷热点进行快速分层贝叶斯估计

    Rapid hierarchical Bayesian estimates of high-Arctic methane hotspots by inverting sparse drone-based atmospheric measurements

    [https://arxiv.org/abs/2612.14578](https://arxiv.org/abs/2612.14578)

    本文提出结合广义期望最大化（GEM）与无迹卡尔曼反演（UKI）的分层贝叶斯工作流，通过反演稀疏的无人机大气观测数据，快速稳健地估计北极冰丘甲烷热点的地表甲烷通量并量化其不确定性。

    

    在小水平尺度（约1米）上通量变化剧烈的地表（如北极地区存在气态甲烷热点的区域），其排放估计往往存在偏差且缺乏合理的不确定性量化。本研究利用无人机大气观测数据，估计了斯瓦尔巴群岛阿德文登（Adventdalen）Moskus泻湖中一个开放式冰丘（pingo，已知的高北极甲烷热点）的地表甲烷通量。通过构建贝叶斯反问题，我们量化了与地表通量和大气条件相关参数的不确定性。近似后验分布采用无迹卡尔曼反演（UKI）方案计算，正演模型中气体扩散由稳态平流-扩散方程表示。在此过程中，我们使用广义期望最大化（GEM）来校准与先验和观测误差相关的超参数。我们证明了这种GEM-UKI工作流程能够提供稳健且高效的近似后验估计。

    arXiv:2612.14578v1 Announce Type: cross  Abstract: Emission estimates from surfaces with large flux variations on small horizontal scales ($\sim 1\,\mathrm{m}$), such as areas in the Arctic with gaseous methane hotspots, are often biased and lack proper uncertainty quantification. Using drone-based atmospheric measurements, we estimate the surface methane flux from an open-system pingo, a known high-Arctic methane hotspot, in Moskus Lagoon in Adventdalen, Svalbard. By formulating a Bayesian inverse problem, we quantify uncertainty in parameters related to surface flux and atmospheric conditions. The approximate posterior was computed with the unscented Kalman inversion (UKI) scheme, using a forward model in which gas dispersion is represented by a stationary advection-diffusion equation. Therein, we use generalised expectation-maximisation (GEM) to calibrate hyperparameters related to the prior and observation error. We show that this GEM-UKI workflow provides a robust and efficient ap
    
[^108]: 具有正则化策略目标的随机PPO-Clip算法的高概率全局收敛性

    High-Probability Global Convergence of Stochastic PPO-Clip with Regularized Policy Objectives

    [https://arxiv.org/abs/2612.14570](https://arxiv.org/abs/2612.14570)

    本文通过刻画前向KL正则化目标在内部区域内的局部光滑性与PL不等式性质，并细致处理采样误差与数据复用问题，首次证明了随机PPO-Clip在折扣有限MDP中的高概率全局收敛性。

    

    PPO-Clip是强化学习中应用最广泛的策略优化算法之一，然而其在随机环境下的理论行为仍未得到充分理解。为填补这一空白，我们研究了在折扣有限MDP中采用表格型softmax策略和正则化策略目标的随机PPO-Clip。尽管该设置是简化的，但它保留了PPO-Clip的主要分析难点，并允许对其优化几何结构进行精确刻画。特别地，在一个合适的内部区域内，前向KL正则化目标函数是局部光滑的，并且满足Polyak-Łojasiewicz (PL)不等式。在确定性设置中，这些性质可以被利用，因为可以证明迭代点始终停留在这样的区域内。而在随机设置中建立同样的逐路径包含性则要困难得多，需要对采样误差和数据复用进行细致的处理。我们结合……

    arXiv:2612.14570v1 Announce Type: new  Abstract: PPO-Clip is one of the most widely used policy optimization algorithms in reinforcement learning. However, its theoretical behavior remains insufficiently understood in stochastic settings. To address this gap, we study stochastic PPO-Clip in discounted finite MDPs with tabular softmax policies and regularized policy objectives. Although simplified, this setting preserves the main analytical difficulties of PPO-Clip and permits a precise characterization of its optimization geometry. In particular, within a suitable interior region, the forward KL regularized objective is locally smooth and satisfies a Polyak-\L{}ojasiewicz (PL) inequality. In the deterministic setting, these properties can be exploited because the iterates can be shown to remain in such a region. Establishing the same pathwise containment in the stochastic setting is substantially more delicate and requires careful treatment of sampling errors and data reuse. We combine
    
[^109]: 面向持续对抗防御的动态判别残差专家

    Dynamic Discriminative Residual Experts for Continual Adversarial Defense

    [https://arxiv.org/abs/2612.14569](https://arxiv.org/abs/2612.14569)

    提出动态判别残差专家（DDRE）框架，通过基础专家捕获稳定的干净表示并增量创建残差专家来建模对抗域，实现参数高效的持续对抗防御。

    

    持续学习中的对抗鲁棒性仍然是一个具有挑战性的问题，因为新的攻击分布会依次到来、先前的对抗数据通常不可用，且测试时的攻击身份是未知的。现有的对抗防御方法通常假设固定的威胁模型，或需要联合访问多个攻击域，这使它们不足以应对持续对抗防御。在本文中，我们提出了动态判别残差专家（DDRE）框架，这是一种参数高效的混合专家方法，用于持续对抗防御。其核心思想是在训练早期优化基础专家以捕获稳定的干净表示，并增量地创建新专家作为残差适应组件来建模对抗域。为了促使不同专家捕获具有判别性且非冗余的扰动诱导表示，我们引入了多专家协同解耦

    arXiv:2612.14569v1 Announce Type: new  Abstract: Adversarial robustness in continual learning remains a challenging problem because new attack distributions arrive sequentially, previous adversarial data are typically unavailable, and test-time attack identities are unknown. Existing adversarial defense methods often assume a fixed threat model or require joint access to multiple attack domains, making them insufficient for continual adversarial defense. In this paper, we propose the Dynamic Discriminative Residual Expert (DDRE) framework, a parameter-efficient mixture-of-experts approach for continual adversarial defense. The key idea is to optimize the base expert to capture stable clean representations at the early stage of training and incrementally creates new experts as residual adaptation components to model adversarial domains. To encourage different experts to capture discriminative and non-redundant perturbation-induced representations, we introduce Multi-Expert Co-Decoupling
    
[^110]: LoST：面向大规模预训练模型的局部化稀疏微调

    LoST: Localized Sparse Fine-Tuning for Large-Scale Pre-Trained Models

    [https://arxiv.org/abs/2612.14563](https://arxiv.org/abs/2612.14563)

    提出了局部化稀疏微调框架LoST，通过层内的正则化稀疏模式（RSP）保证每个输入子向量对全部输出维度的信息完整传播，并结合层间的模式滑动机制（PSM）在深度方向上变化稀疏模式，从而克服低秩与稀疏PEFT方法的结构局限，提升大规模预训练模型微调的表达能力与稳定性。

    

    参数高效微调（PEFT）为适配大规模预训练模型提供了一种替代全量微调（FFT）的实用方案，然而现有的低秩和稀疏范式面临根本性的结构局限：低秩方法将更新约束在受限的子空间内，而当代稀疏方法往往依赖分散的稀疏模式，无法保证信息的完整传播。为解决这些问题，我们提出了局部化稀疏微调（LoST），一个确定性的、结构引导的框架，通过两个互补组件增强表达能力与稳定性。在层内层面，正则化稀疏模式（RSP）通过局部结构化更新保证每个输入子向量对所有输出维度均有贡献。在层间层面，模式滑动机制（PSM）在深度方向上系统地变化稀疏模式，以丰富信息通路并改善（摘要在此处截断）

    arXiv:2612.14563v1 Announce Type: new  Abstract: Parameter-efficient fine-tuning (PEFT) provides a practical alternative to full fine-tuning (FFT) for adapting large-scale pre-trained models, yet existing low-rank and sparse paradigms face fundamental structural limitations: low-rank methods constrain updates to a restricted subspace, while contemporary sparse methods often rely on decentralized sparsity patterns that fail to ensure complete information propagation. To address these issues, we propose Localized Sparse Fine-Tuning (LoST), a deterministic and structurally guided framework that enhances expressivity and stability through two complementary components. At the intra-layer level, a Regularized Sparsity Pattern (RSP) guarantees that every input sub-vector contributes to all output dimensions through localized structured updates. At the inter-layer level, a Pattern Sliding Mechanism (PSM) systematically varies sparsity patterns across depth to enrich information pathways and im
    
[^111]: 面向尖峰计数数据的概率性时间对齐张量分解

    Probabilistic Time-aligned Tensor Decomposition for Spike Count Data

    [https://arxiv.org/abs/2612.14558](https://arxiv.org/abs/2612.14558)

    该论文提出了一种基于概率模型的时间对齐张量分解方法（TTED），能够高效处理存在时间扭曲（如偏移、拉伸、压缩）的多试次神经尖峰计数数据，且无需手动选择变形函数，适用性更广。

    

    在神经科学中，实验通常在受控条件下进行多次重复试验，从而产生高维的尖峰计数数据集。一个核心挑战是分离并解释跨试次、时间和神经元的多种变异性来源。张量分解是一种广泛使用的框架，可通过低维表示来揭示这种变异性。然而，多试次神经数据常常表现出时间扭曲现象，如偏移、拉伸和压缩，这违背了标准张量模型的假设。最近的方法引入了参数化时间变形来将各试次对齐到共同的时间轮廓，但这些方法需要选择变形函数并进行复杂的拟合过程，限制了其更广泛的应用。在这项工作中，我们提出了一种高效的、概率性的时间对齐张量分解（TTED）模型，基于平滑高斯……（原文摘要在此处截断）

    arXiv:2612.14558v1 Announce Type: new  Abstract: In neuroscience, experiments are often conducted in repeated trials under controlled conditions, yielding high-dimensional spike count data sets. A central challenge is to disentangle and interpret the multiple sources of variability across trials, time, and neurons. Tensor decomposition is a widely used framework for uncovering such variability via a low-dimensional representation. However, multi-trial neural data often exhibit temporal distortions, such as shifts, stretches, and compressions, that violate the assumptions of standard tensor models. Recent approaches incorporate parametric time-warping to align the trials into a common temporal profile. Yet these methods require the selection of warping functions and a complex fitting procedure, limiting their broader applicability. In this work, we present an efficient, probabilistic \underline{T}ime-aligned \underline{Te}nsor \underline{D}ecomposition (\tted) model based on smooth Gaus
    
[^112]: h2-tsne：基于H²矩阵-向量乘法的线性时间t-SNE

    h2-tsne: Linear-Time t-SNE via H$^2$ Matrix-Vector Multiplication

    [https://arxiv.org/abs/2612.14547](https://arxiv.org/abs/2612.14547)

    提出h2-tsne方法，通过H²矩阵-向量乘法在单一误差容限下以线性时间O(N)计算t-SNE中的排斥力，并可通过重用排斥力进一步降低计算成本而不牺牲嵌入质量。

    

    t-分布随机邻域嵌入（t-SNE）是目前使用最广泛的高维数据可视化工具之一，但每次迭代都需要计算所有嵌入点对之间的排斥力，这是一项O(N²)规模的计算。现有的加速方法要么使用Barnes-Hut树以O(N log N)的代价近似这些力，要么在规则网格上使用基于FFT的插值，后者的精度由离散化参数决定，且已发布的实现仅支持一维和二维情形。我们提出h2-tsne，将排斥力的计算转化为d维嵌入上单个平移不变核矩阵的1+d次矩阵-向量乘积，在单一误差容限下利用H²矩阵以O(N)线性时间完成计算。在不牺牲嵌入质量的前提下，计算成本还可进一步降低：通过重用排斥力而非其条目依赖于嵌入的H²矩阵，可以摊销矩阵构建的开销。

    arXiv:2612.14547v1 Announce Type: new  Abstract: t-Distributed stochastic neighbor embedding (t-SNE) is one of the most widely used tools for visualizing high-dimensional data, but every iteration requires the repulsive forces between all pairs of embedded points, an $O(N^2)$ computation. Existing accelerations approximate these forces with Barnes-Hut trees, at $O(N\log N)$ cost, or with FFT-based interpolation on a regular grid, whose accuracy is set by discretization parameters and which released implementations provide only in one and two dimensions. We present h2-tsne, which computes the repulsive forces as $1+d$ matrix-vector products with a single translation-invariant kernel matrix on the $d$-dimensional embedding, evaluated in $O(N)$ time with H$^2$ matrices under one error tolerance. The computation can be reduced further without sacrificing embedding quality: reusing the repulsive force rather than the H$^2$ matrix, whose entries depend on the embedding, amortizes the constru
    
[^113]: 容错量子神经网络中非线性的代价

    The Cost of Nonlinearity in Fault-Tolerant Quantum Neural Networks

    [https://arxiv.org/abs/2612.14542](https://arxiv.org/abs/2612.14542)

    该论文提出了一个精度自适应编译器和符号验证方法，可将sigmoid等非线性激活编译为容错量子电路，相比查找表方法减少4.5-14倍的Toffoli门成本和约880倍的量子比特开销，同时保持与浮点计算几乎等效的精度。

    

    以相干方式运行神经网络（例如作为Grover搜索或振幅估计的预言机）要求每个激活函数都是可逆的Clifford+T电路。我们提出了一个精度自适应编译器，它能针对目标误差返回成本最低的此类电路，该编译器基于两个二进分段线性函数族构建（无加法器的DPWL-0和斜率复用的DPWL-SM），并配备一个符号模拟器，可证明每个电路对所有输入以及所有电路中途测量结果均正确。在16位输入下，一个sigmoid激活在宽松容差下仅需19-27个Toffoli门，在中等容差下需47-113个，比经过测量清理的SELECT-SWAP查找表方案减少4.5-14倍，并且在T深度上与早期表电路相当，同时量子比特数量减少约880倍。在20个基准数据集上进行交叉验证，所有平滑激活电路均与浮点计算等效，误差在±0.25个百分点以内。编译后的激活函数在多层感知机中占所有Toffoli门数量的中位数仅为1.5%。

    arXiv:2612.14542v1 Announce Type: cross  Abstract: Running a neural network coherently, for example as the oracle of Grover search or amplitude estimation, requires every activation to be a reversible Clifford+T circuit. We give a precision-adaptive compiler that returns the cheapest such circuit for a target error, built around two dyadic piecewise-linear families (adder-free DPWL-0 and slope-multiplexed DPWL-SM), and a symbolic simulator that proves every circuit correct for all inputs and all mid-circuit measurement outcomes. At 16-bit input, a sigmoid costs 19-27 Toffolis at loose tolerances and 47-113 at moderate ones, 4.5-14x fewer than a measurement-cleaned SELECT-SWAP table, and it matches the T-depth of earlier table circuits with about 880x fewer qubits. On 20 benchmark datasets with cross-validation, every smooth-activation circuit is equivalent to floating point within +/-0.25 percentage points. Compiled activations take a median 1.5% of all Toffolis in multilayer perceptro
    
[^114]: LoopChem：解决分子字符串生成中跨循环的表示对齐与推导状态衰减问题

    LoopChem: Addressing Representation Alignment and Derivation-State Decay across Loops in Molecular String Generation

    [https://arxiv.org/abs/2612.14519](https://arxiv.org/abs/2612.14519)

    LoopChem提出了一种参数高效的循环Transformer，通过连续步位置注入、层归一化再居中和CKA辅助训练目标，解决了分子SMILES生成中深层循环导致的表示对齐漂移与推导状态衰减问题。

    

    权重绑定的递归（循环）Transformer通过在多次递归传递中复用单个共享模块，为序列建模提供了强大的参数效率，但将其应用于分子字符串生成（SMILES）时，往往会在深层循环中引发表示对齐漂移和推导状态衰减问题。我们提出了LoopChem，一种面向从头分子生成的参数高效循环Transformer，并在QM9、ZINC250k、ChEMBL和COCONUT数据集上进行了评估。LoopChem结合了连续步位置注入、层归一化再居中以及辅助的中心核对齐（CKA）训练目标，将潜在表示锚定到初始token语义上，并在递归迭代过程中保持形式文法状态。我们通过CKA和压缩映射理论分析了不动点吸引子坍缩、混沌轨迹以及步调制稳定性，并引入了一个无参数的……（摘要在此处截断）

    arXiv:2612.14519v1 Announce Type: cross  Abstract: Weight-tied recursive (looped) transformers offer strong parameter efficiency for sequential modeling by reusing a single shared block across recurrent passes, yet applying them to molecular string generation (SMILES) often causes representation alignment drift and derivation-state decay across deep loops. We introduce \textbf{LoopChem}, a parameter-efficient looped transformer for de novo molecular generation evaluated on \textbf{QM9}, \textbf{ZINC250k}, \textbf{ChEMBL}, and \textbf{COCONUT}. LoopChem combines continuous step-positional injection, layer-normalization re-centering, and an auxiliary centered kernel alignment (CKA) training objective to anchor latent representations to initial token semantics and preserve formal grammar states across recurrent iterations. We analyze fixed-point attractor collapse, chaotic trajectories, and step-modulated stability via CKA and contraction mapping theory, and introduce a parameter-free, in
    
[^115]: CIDER：用于药物协同预测的渐进式细胞条件化方法

    CIDER: Progressive Cell-Conditioning for Drug Synergy Prediction

    [https://arxiv.org/abs/2612.14516](https://arxiv.org/abs/2612.14516)

    CIDER提出将目标细胞作为贯穿微观分子视图与宏观知识图谱关系视图的持久条件变量，通过视图内与跨视图的渐进式细胞条件化机制，解决独立编码的分子特征与关系证据交互时细胞上下文难以保持的问题，从而改进药物协同预测。

    

    药物协同预测旨在确定药物对在特定细胞环境中是否产生协同效应。这一任务具有挑战性，因为相同的药物对在不同的细胞环境中可能产生显著不同的反应。尽管近期方法利用目标细胞来适配药物表示、药物-细胞相互作用或细胞特异性的生物网络，但细胞环境通常仅应用于特定的表示路径中。较少被探索的问题是：当独立编码的分子特征与关系证据被引入相互作用时，如何保持相同的细胞条件。我们提出了CIDER，这是一个将目标细胞明确视为跨越各生物视图的持久条件变量的框架。视图内细胞条件化在微观分子视图和宏观知识图谱（KG）导出的关系视图中分别对药物特征进行重新编程；随后，跨视图细胞条件化利用细胞锚定（机制）……（摘要原文在此处截断）

    arXiv:2612.14516v1 Announce Type: new  Abstract: Drug synergy prediction aims to determine whether a drug pair produces synergistic effects in a specific cellular context. The task is challenging because the same drug pair may produce markedly different responses across cellular environments. Although recent methods use the target cell to adapt drug representations, drug-cell interactions, or cell-specific biological networks, cellular context is typically applied within a particular representation pathway. Less explored is how the same cellular condition can be preserved when independently encoded molecular features and relational evidence are brought into interaction. We propose CIDER, a framework that treats the target cell explicitly as a persistent conditioning variable across biological views. Intra-view cell conditioning reprograms drug features in each of the microscopic molecular and macroscopic KG-derived relational views. Cross-view cell conditioning then uses a cell-anchore
    
[^116]: 微调预训练体动记录仪Transformer用于可解释的轻度认知障碍分类

    Fine-Tuning a Pretrained Actigraphy Transformer for Interpretable Mild Cognitive Impairment Classification

    [https://arxiv.org/abs/2612.14511](https://arxiv.org/abs/2612.14511)

    通过微调在29,307名NHANES参与者上预训练的体动记录仪Transformer（PAT），无需手工特征工程即可利用六天腕部体动数据实现轻度认知障碍的可解释分类，并可将模型学到的表示与MCI相关的昼夜节律模式联系起来。

    

    轻度认知障碍（MCI）是痴呆的前驱期，但目前可扩展、低负担的评估工具仍然有限。腕部体动记录仪能够捕捉与认知状态相关的昼夜节律休息-活动模式，然而基于手工设计特征的机器学习方法在MCI判别上仅取得了中等性能（AUC ≈ 0.70）。我们研究了体动记录仪基础模型能否在不进行特征工程的情况下取得相当的判别性能，以及其学习到的表示能否根据与MCI相关的昼夜节律模式进行解释。我们对在29,307名NHANES参与者上预训练的体动记录仪Transformer（PAT）进行微调，使用ALBION队列中150名经过临床表征的参与者的六天腕部体动记录数据，进行认知正常（NC）与MCI受试者的二分类任务。研究评估了两种微调策略：冻结编码器（frozen encoder）和ULMFiT风格的部分微调……

    arXiv:2612.14511v1 Announce Type: new  Abstract: Mild cognitive impairment (MCI) is a prodromal stage of dementia for which scalable, low-burden assessment tools remain limited. Wrist actigraphy captures circadian rest-activity patterns associated with cognitive status, yet machine learning approaches based on hand-crafted actigraphy features have achieved only modest MCI discrimination (AUC $\approx$ 0.70). We investigated whether an actigraphy foundation model could perform comparably without feature engineering and whether its learned representations could be interpreted in terms of circadian patterns relevant to MCI. We fine-tuned the Pretrained Actigraphy Transformer (PAT), pretrained on 29,307 NHANES participants, for binary classification of cognitively normal (NC) versus MCI subjects using six-day wrist-actigraphy recordings from 150 clinically characterized participants in the ALBION cohort. Two fine-tuning strategies were evaluated: a frozen encoder and ULMFiT-style partial a
    
[^117]: GazeMem：面向长时自我中心视频问答的视线引导物体记忆

    GazeMem: Gaze-Guided Object Memory for Long Egocentric Video Question Answering

    [https://arxiv.org/abs/2612.14510](https://arxiv.org/abs/2612.14510)

    提出GazeMem，一种利用佩戴者视线来选择需要详细记录的物体，并在注视时刻前后跟踪收集互补视角以构建可检索物体记忆的方法，从而增强长时自我中心视频问答系统的能力。

    

    可穿戴助手可以帮助用户回忆过去活动的细节，例如水杯放在了哪里，这需要在长达数小时或数天的视频中定位相关的物体观察记录。现有的长视频问答（QA）系统通常依赖片段级别的场景描述进行检索，但这些描述可能会遗漏单个物体及其细节。跟踪并描述每一个检测到的物体成本高昂，而与未来问题相关的物体又是未知的。我们提出了GazeMem，一种视线引导的物体记忆，能够为现有的问答系统补充详细的物体证据。佩戴者的视线决定了哪些物体获得详细记录。由于短暂的一瞥可能无法揭示物体的状态或位置，GazeMem会在注意力时刻前后对选定物体进行跟踪，以收集互补的视角。将这些视角共同进行描述，使得即使场景描述中遗漏了某些物体，这些物体的观察记录依然可以被检索到……

    arXiv:2612.14510v1 Announce Type: cross  Abstract: A wearable assistant could help users recall details from past activities, such as where they left a water bottle, which requires locating relevant object observations within hours or days of video. Existing long-video question answering (QA) systems often rely on clip-level scene descriptions for retrieval, but these can omit individual objects and their details. Tracking and describing every detected object is costly, while the objects relevant to future questions are unknown. We introduce GazeMem, a gaze-guided object memory that augments existing QA systems with detailed object evidence. The wearer's gaze determines which objects receive detailed records. Because a brief look may not reveal an object's state or location, GazeMem tracks selected objects before and after moments of attention to gather complementary views. Describing these views together makes object observations searchable even when scene descriptions omit them, whil
    
[^118]: 事后监督何时有助于商品期货预测？来自匹配神经对照、潜在因子审计与信噪比转变的证据

    When Does Hindsight Supervision Help Commodity Futures Forecasting? Evidence from Matched Neural Controls, Latent Factor Audits, and Signal-to-Noise Transitions

    [https://arxiv.org/abs/2612.14486](https://arxiv.org/abs/2612.14486)

    该研究通过匹配神经对照实验发现，基于事后教师的特权信息学习虽能大幅降低期货市场潜在编码的重构误差，但在实际部署的商品期货预测中并不优于直接监督和持久性基线，甚至其学习到的潜在信号可能是噪声，且基准选择会完全逆转模型排名结论。

    

    在时间序列中使用“事后教师”训练神经预测器——即从已实现的未来目标中精炼稀疏潜在编码，同时由摊销编码器从历史数据预测该编码——是特权信息学习在时间序列领域的一种实例化。我们在15个公开的每日期货市场（2007-2026年；3个开发市场，12个迁移市场）上，采用清洗后的数据划分、匹配的直接对照以及精确诊断，检验该方法能否改善实际部署的商品期货预测，或产生有效的潜在因子。在铜、WTI原油和黄金市场上，揭示未来目标可将重构RMSE降低67.6-74.8%（与凸最优值相差仅1.22-1.47%）。然而在实际部署中，匹配的直接监督在8/9的历史单元中胜过紧凑教师模型，持久性基线在全部18个历史及2026年单元中均优于两者，且将潜在编码置零反而在7/9的历史单元和9/9的后期单元中降低了误差。基准选择会逆转排名结论：教师模型在9/9的单元中优于联合通道patch注意力，但输给通道独立的模型……

    arXiv:2612.14486v1 Announce Type: cross  Abstract: Training a neural forecaster with a hindsight teacher -- refining a sparse latent code from realized future targets while an amortized encoder predicts it from history -- instantiates privileged-information learning in time series. We test whether this improves deployed commodity futures forecasts or yields valid latent factors across 15 public daily futures markets (2007-2026; 3 development, 12 transfer) using purged splits, matched direct controls, and exact diagnostics. On copper, WTI, and gold, revealing targets cuts reconstruction RMSE by 67.6-74.8% (within 1.22-1.47% of the convex optimum). At deployment, matched direct supervision beats the compact teacher in 8/9 historical cells, persistence beats both in all 18 historical and 2026 cells, and zeroing the code lowers error in 7/9 historical and 9/9 later cells. Benchmark choices reverse rankings: the teacher beats joint-channel patch attention in 9/9 cells but loses to channel-i
    
[^119]: 共形风险控制中风险泛函的完全刻画

    A Complete Characterization of Risk Functionals for Conformal Risk Control

    [https://arxiv.org/abs/2612.14483](https://arxiv.org/abs/2612.14483)

    本文给出了共形风险控制（CRC）有效的风险泛函的完全刻画——当且仅当风险泛函在损失分布混合下具有拟凸性时CRC才有效，该判据可在收集数据前检验，并统一了均值、分位数、熵风险测度和期望分位数等风险泛函的有效性保证。

    

    我们对使共形风险控制（CRC）有效的风险泛函给出了完全刻画。对于有界损失，采用单调且弱连续的风险泛函进行校准的CRC，对于每个可交换样本以及每个不小于零损失风险的风险上限均有效，当且仅当该风险泛函在损失分布的混合下是拟凸的。否则，无论校准样本多大，它在某些可交换数据上的某个风险上限处都会失效，而且所有在独立同分布数据上渐近不保守的规则也同样会失效。该判据统一了均值和分位数的保证，解决了更广泛一类风险泛函的有效性问题，并且仅取决于风险泛函本身，因此可以在收集数据之前进行检验。充分性仅需下半连续性即可成立，从而为分位数、熵风险测度和期望分位数提供了有效校准。在弱连续的相干风险测度中，精确……（摘要原文在此处截断）

    arXiv:2612.14483v1 Announce Type: cross  Abstract: We give a complete characterization of the risk functionals for which conformal risk control (CRC) is valid. For bounded losses, CRC calibrated with a monotone, weakly continuous risk functional is valid for every exchangeable sample and every risk limit at least the risk of zero loss if and only if the risk functional is quasi-convex under mixtures of loss distributions. Otherwise it fails at some risk limit on some exchangeable data, however large the calibration sample, and so does every rule that is asymptotically nonconservative on i.i.d. data. The criterion unifies the guarantees for the mean and quantiles, settles validity for a broader class of risk functionals and depends only on the risk functional, so it can be checked before collecting data. Sufficiency requires only lower semicontinuity, yielding valid calibration for quantiles, the entropic risk measure and expectiles. Among weakly continuous coherent risk measures, exact
    
[^120]: 面向弱到强泛化的无标签一致性校正

    Label-Free Consistency Correction for Weak-to-Strong Generalization

    [https://arxiv.org/abs/2612.14482](https://arxiv.org/abs/2612.14482)

    该论文提出一种无标签的一致性校正机制，利用独立于弱模型的语义约束检测弱教师预测的不一致性，并通过马尔可夫与拉普拉斯算子形式化及极小极大校正求解，为弱到强泛化中弱标签校正所带来的风险降低提供了可计算的下界。

    

    关于弱到强泛化的大多数解释都聚焦于为什么强学生模型可能无法完全模仿弱标签中的错误。我们研究了一个互补机制：在学生模型训练之前，弱教师模型的预测可能在独立于弱模型指定的语义约束上存在不一致。当这些约束对目标任务有效时，这些不一致性能够为校正弱标签所能带来的风险降低提供无标签的下界，而不仅仅是指示非结构化的预测误差。我们利用马尔可夫算子和拉普拉斯算子将这一机制形式化。在目标完全有效的情况下，马尔可夫轨迹不一致性恰好等于平滑操作带来的平方风险增益；在近似有效的情况下，经过显式的有效性惩罚后，它仍然是一个保守的下界。随后我们求解了相应的极小极大校正问题，得到了一个预解式校正方法，它可以连续地衰减违反约束的方向……（原文摘要在此处截断）

    arXiv:2612.14482v1 Announce Type: cross  Abstract: Most explanations of weak-to-strong (W2S) generalization focus on why a strong student may fail to exactly imitate weak-label errors. We study a complementary mechanism: before student training, weak-teacher predictions may be inconsistent along semantic constraints specified independently of the weak model. When such constraints are valid for the target, these inconsistencies give label-free lower bounds on the risk reduction achievable by correcting weak labels, rather than merely indicating unstructured prediction error. We formalize this mechanism using Markov and Laplacian operators. Under exact target validity, Markov trajectory inconsistency equals the squared-risk gain from smoothing; under approximate validity, it remains a conservative lower bound after an explicit validity penalty. We then solve the associated minimax correction problem, obtaining a resolvent correction that continuously attenuates constraint-violating direc
    
[^121]: 基于条件吸引与边缘排斥的文本到图像扩散蒸馏

    Text-to-Image Diffusion Distillation with Conditional Attraction and Marginal Repulsion

    [https://arxiv.org/abs/2612.14481](https://arxiv.org/abs/2612.14481)

    提出了条件吸引与边缘排斥（CAMR）框架，通过将教师衍生场与基于共享队列近似的边缘排斥场相结合，无需训练辅助扩散模型或为每个条件收集大量生成样本，即可实现高效的少步文本到图像扩散蒸馏。

    

    少步数的文本到图像生成既可以通过分布匹配蒸馏对预训练扩散模型进行蒸馏来实现，也可以通过漂移模型直接在数据上训练生成器来实现。这些方法对训练有着不同的要求：DMD 由于需要训练一个辅助扩散模型而产生大量开销，而漂移模型则需要针对每个条件使用大规模的生成样本集来估计漂移场。这两种局限都源于对不断演化的条件生成器分布的估计。为了解决这一问题，我们提出了条件吸引与边缘排斥（CAMR），这是一个在保持条件吸引的同时定义针对边缘参考的排斥的框架。CAMR 将由条件-无条件得分差形成的教师衍生场与从不断演化的生成器边缘进行排斥的样本衍生场相结合，后者使用一个跨……共享的队列进行近似（原文摘要在此处截断）。

    arXiv:2612.14481v1 Announce Type: cross  Abstract: Few-step text-to-image generation can be achieved by distilling a pretrained diffusion model with Distribution Matching Distillation (DMD), or by training a generator directly on data with drifting models. These methods impose distinct training requirements: DMD incurs substantial overhead from training an auxiliary diffusion model, whereas drifting models require large sets of generated samples for each condition to estimate the drifting field. Both limitations arise from estimating the evolving conditional generator distribution. To address this issue, we propose Conditional Attraction and Marginal Repulsion (CAMR), a framework that preserves conditional attraction while defining repulsion against the marginal reference. CAMR combines a teacher-derived field formed from the conditional-unconditional score difference with a sample-derived field that repels from the evolving generator marginal, approximated using a queue shared across 
    
[^122]: 寻找结构，求解偏微分方程：高维中的自主推理

    Find the Structure, Solve the PDE: Autonomous Reasoning in High Dimensions

    [https://arxiv.org/abs/2612.14471](https://arxiv.org/abs/2612.14471)

    本文提出一种自主推理机制及AI系统，仅凭问题陈述即可自动发现高维偏微分方程的可解表示结构，在最多100维的34个问题中几乎全部成功恢复精确公式或化归为一维积分。

    

    高维问题一旦找到正确的表示方式往往就变得可解，例如可分离乘积形式、可抵消的变量替换，或能够坍缩非局部项的拟设。我们提出了一种用于发现此类表示的自主推理机制，并构建了一个实现该机制的AI系统。该系统仅从问题陈述出发，不依赖任何参考解的数值，便提出候选表示，推导出每个表示可验证的推论（例如能量在各坐标上可相加），并对照方程及其约束条件逐一审查每个候选。在最多100维的34个问题上，包括椭圆方程、输运方程、非线性薛定谔方程、倾点函数、非局部跳跃方程和特征值方程，该系统在除三个问题外的所有情形中均恢复了精确公式或化归为一维积分，且每个候选都附有推导出它的论证过程。对于一个100维的跳跃扩散方程（摘要原文在此处截断）

    arXiv:2612.14471v1 Announce Type: new  Abstract: High-dimensional problems often become tractable once the right representation is found, such as a separable product, a cancelling substitution, or an ansatz that collapses a nonlocal term. We develop an autonomous reasoning mechanism for finding such representations and an AI system that implements it. Starting only from the problem statement, with no reference solution values, the system proposes candidate representations, derives a consequence of each that can be checked, such as energies that add across coordinates, and reviews each candidate against the equation and its constraints. Across 34 problems in up to 100 dimensions, including elliptic, transport, nonlinear Schr\"odinger, committor, nonlocal jump, and eigenvalue equations, the system recovers exact formulas or reductions to one-dimensional integrals in all but three cases, and each candidate comes with the argument that produced it. For a 100-dimensional jump-diffusion equa
    
[^123]: 广义分段常数可加模型的加速并行算法

    An Accelerated and Parallelized Algorithm for Generalized Piecewise-Constant Additive Models

    [https://arxiv.org/abs/2612.14468](https://arxiv.org/abs/2612.14468)

    本文提出了一种基于APPROX框架、利用Nesterov加速的并行算法来训练广义分段常数可加模型，将收敛迭代次数界限从O(1/ε)改进至O(1/√ε)，并支持多分量并行更新。

    

    广义分段常数可加模型（GPCAMs）将各分量的效应表示为分段常数函数，能够捕捉基于样条的模型难以处理的间断现象，同时适用于回归和分类任务。对于一般的光滑凸损失函数，回拟合（backfitting）每次更新一个分量，每次更新的成本取决于损失函数。在独立均匀块选择下，O(1/ε) 次块更新足以将期望目标函数间隙降至最多 ε。现有的并行替代方法缺乏显式的收敛速率，导致在这一般性设置下达到预定精度所需的时间无法被刻画。我们基于 APPROX（Fercoq 和 Richtárik，2015）开发了一种用于训练 GPCAMs 的并行算法，该算法利用 Nesterov 加速将迭代次数界限改进为 O(1/√ε)，同时并行更新多个分量。对于任何光滑凸损失，该算法……

    arXiv:2612.14468v1 Announce Type: cross  Abstract: Generalized piecewise-constant additive models (GPCAMs) represent component effects as piecewise-constant functions and can capture discontinuities that spline-based models struggle with, in both regression and classification. For general smooth convex losses, backfitting updates one component at a time, with the cost of each update depending on the loss. Under independent uniform block selection, $O(1/\epsilon)$ block updates suffice to reduce the expected objective gap to at most $\epsilon$. Existing parallel alternatives lack explicit convergence rates, leaving the time required to reach a prescribed accuracy uncharacterized in this general setting.   We develop a parallel algorithm for training GPCAMs based on APPROX (Fercoq and Richt\'{a}rik, 2015), which uses Nesterov's acceleration to improve the iteration bound to $O(1/\sqrt{\epsilon})$ while updating multiple components in parallel. For any smooth convex loss, the algorithm ut
    
[^124]: 基于采样构象的训练将学习型Poisson-Boltzmann溶剂化引入分子动力学

    Training on sampled conformations brings learned Poisson-Boltzmann solvation to molecular dynamics

    [https://arxiv.org/abs/2612.14467](https://arxiv.org/abs/2612.14467)

    DynaPB通过在GB采样构象的PB解上训练学习型校正模型，首次使学习型溶剂化模型在构象能量差和力上都优于全部GB变体，同时实现比精确PB求解快数百倍的分子动力学模拟。

    

    在分子动力学的每一步都求解Poisson-Boltzmann（PB）方程代价过于高昂，因此隐式溶剂模拟通常采用广义Born（GB）近似。已学习的模型能够预测单个结构的PB能量，但动力学依赖的是构象之间的能量差以及力。仅在单个结构上吻合是不够的：在这些结构上训练的模型，在全部14个测试肽段和蛋白质的构象能量差上，没有一个比GB更接近PB。DynaPB则将学习到的校正项锚定在GB之上，并利用蛋白质结构的PB解以及GB采样的构象对其进行训练。在相同体系（训练中均未见过）上，它在构象能量差和力方面比11种GB变体中的每一种都更接近PB，在短时间模拟中保持了能量守恒，并且在GPU上每次评估的速度比单CPU核心上的串行PB求解快中位数417倍。

    arXiv:2612.14467v1 Announce Type: cross  Abstract: Solving the Poisson-Boltzmann (PB) equation at every step of molecular dynamics is too costly, so implicit-solvent simulations typically use generalized Born (GB) approximations. Learned models predict PB energies of single structures, but dynamics depends on energy differences between conformations and on forces. Agreement on single structures is not enough: models trained on them were not closer to PB than GB in conformational energy differences on any of 14 test peptides and proteins. DynaPB instead anchors a learned correction on GB and trains it on PB solutions for protein structures and GB-sampled conformations. On the same systems, none seen in training, it was closer to PB than each of 11 GB variants in conformational energy differences and forces, conserved energy in short simulations and, on a GPU, was a median of 417 times faster per evaluation than serial PB on one CPU core.
    
[^125]: 具有动态连接概率的网络自回归模型

    Network Autoregression with Dynamic Connection Probabilities

    [https://arxiv.org/abs/2612.14466](https://arxiv.org/abs/2612.14466)

    该论文提出了一种动态网络自回归模型，利用归一化的条件连接概率构建网络响应项，通过潜空间模型刻画边的形成与消失，并采用条件似然加代入最小二乘的两步法进行参数估计，克服了传统模型对邻居等权处理且忽略连接随机波动的缺陷。

    

    建模不断演化的网络连接如何影响动态的节点级响应是一个重要的统计问题。网络自回归模型将节点的响应与其自身的历史以及其邻居的历史相关联。然而，对二值邻接矩阵元素进行归一化会给节点观测到的所有邻居赋予相同的权重，而不考虑连接强度的差异，并且该方法本身并不对观测连接中的随机波动进行建模。我们提出了一种动态网络自回归模型，该模型使用归一化的条件连接概率来构建网络响应项。通过一个潜空间模型，以独立的节点效应和潜位置来刻画边的形成与消失。我们提出了一种两步估计方法：先通过条件似然估计网络参数，然后通过代入最小二乘法估计回归参数。在适当条件下，我们建立了网络估计算法的收敛性以及平均和最大范数意义下的（摘要在此处截断）

    arXiv:2612.14466v1 Announce Type: cross  Abstract: Modeling how evolving network connections influence dynamic node-level responses is an important statistical problem. Network autoregressive models relate a node's response to its own past and those of its neighbors. However, normalizing binary adjacency entries assigns equal weights to a node's observed neighbors, regardless of connection strength, and does not itself model the random fluctuations in observed connections. We propose a dynamic network autoregressive model that uses normalized conditional connection probabilities to construct the network-response term. A latent space model specifies edge formation and dissolution through separate node effects and latent positions. A two-step procedure estimates the network parameters by conditional likelihood and then estimates the regression parameters by plug-in least squares. Under suitable conditions, we establish convergence of the network estimation algorithm and average and maxim
    
[^126]: REFILL：基于像素预剪枝的答案后缓存补全，实现高效的多轮视觉-语言模型推理

    REFILL: Post-Answer Cache Completion with Pixel Pre-Pruning for Efficient Multi-Turn Vision-Language Models

    [https://arxiv.org/abs/2612.14464](https://arxiv.org/abs/2612.14464)

    REFILL 是一种无需训练的方法，通过视觉编码前的像素预剪枝和首次回答后的缓存补全，解决了多轮视觉-语言对话中 KV 缓存复用与信息灵活访问之间的矛盾，使后续问题能够基于同一图像选择不同的视觉 token 子集。

    

    高分辨率视觉-语言模型需要处理大量视觉 token，导致推理计算开销高昂。视觉 token 剪枝可以降低这一成本，但许多方法仅针对单轮推理。在多轮交互中，用户可能会针对同一图像提出不同的问题。复用为第一个问题剪枝得到的缓存可能会阻碍对后续所需信息的访问，而重新计算视觉上下文则会造成重复计算。我们提出了 REFILL，这是一种无需训练的方法，它将首次回答的计算与可复用的视觉键值（KV）缓存准备工作分离开来。REFILL 在视觉编码之前应用分辨率校正的像素剪枝，并在语言模型的中间层为第一个答案选择与问题相关的 token。此后，它从存储的隐藏状态中补全保留 token 池的上层 KV 缓存，使后续问题能够选择不同的 token 子集。在 InternVL3 的六个基准测试中……

    arXiv:2612.14464v1 Announce Type: cross  Abstract: High-resolution vision-language models process numerous visual tokens, making inference computationally expensive. Visual token pruning reduces this cost, but many methods focus on single-turn inference. In multi-turn interactions, users may ask different questions about the same image. Reusing a cache pruned for the first question may prevent access to information needed later, while recomputing the visual context incurs repeated computation. We propose REFILL, a training-free method that separates first-answer computation from reusable visual key-value (KV) cache preparation. REFILL applies resolution-corrected pixel pruning before visual encoding and selects question-relevant tokens at an intermediate language-model layer for the first answer. Afterward, it completes the retained pool's upper-layer KV cache from stored hidden states, allowing subsequent questions to select different subsets. Across six benchmarks on InternVL3, Inter
    
[^127]: 使用E值对序贯贝叶斯实验设计中数据生成过程变化的稳健监测

    Robust Monitoring of Changes in Sequential Bayesian Experimental Design with E-Values

    [https://arxiv.org/abs/2612.14449](https://arxiv.org/abs/2612.14449)

    提出了一种基于e值的假设检验方法，即使在模型误设和实验序列无界的情形下，也能稳健地检测序贯贝叶斯实验设计中数据生成过程的变化并保证第一类错误控制。

    

    在序贯贝叶斯实验设计（BED）中，实验者自适应地选择设计方案并收集数据，以了解潜在的数据生成过程（DGP）。然而，现有研究通常假设DGP的结构是已知的——例如属于某个已知的参数族——并且该结构在很长（甚至可能是无界的）实验序列中保持不变。我们提出了一种用于检测DGP变化的假设检验方法，其第一类错误控制不受模型误设的影响。通过利用自适应收集数据下随机化检验的最新研究成果，我们构造了一个有效的检验统计量并将其转换为e值。得益于e值的良好性质，即使在无界的实验序列中，我们也能轻松提供第一类错误保证。我们通过一个玩具示例演示了该假设检验方法，并实证研究了模型误设对检验功效的影响。

    arXiv:2612.14449v1 Announce Type: cross  Abstract: In Sequential BED, an experimenter adaptively selects designs and collects data to learn about the underlying data-generating process (DGP). However, it is typically assumed that the DGP structure is known---for instance, a known parametric family---and that it remains fixed over long, possibly unbounded sequences of experiments.   We propose a hypothesis test for detecting changes in the DGP whose type-I error control is not affected by model misspecification. By exploiting recent results in randomized testing for adaptively collected data, we construct a valid test-statistic and convert it into an e-value. Thanks to the properties of e-values, we can easily provide type-I error guarantees even with an unbounded sequence of experiments. We illustrate our hypothesis test with a toy example, also investigating empirically the effect of misspecification on the power of the test.
    
[^128]: 在遗忘型秩一奖励下 Oja 算法的线性遗憾

    Linear Regret for Oja's Algorithm under Oblivious Rank-One Rewards

    [https://arxiv.org/abs/2612.14446](https://arxiv.org/abs/2612.14446)

    该论文证明了 Garber 的猜想，即在奖励于初始化前就已固定的遗忘型设定下，Oja 在线主成分分析算法也会产生线性遗憾，并通过二维空间中的确定性奖励构造给出了严格的概率与期望意义下的下界。

    

    我们证明了 Garber 的猜想：即使奖励在算法初始化之前就已固定，用于在线主成分分析的 Oja 算法仍可能产生线性遗憾。对于每个时间范围 $T\ge4$ 以及为该范围选取的每个非负常数步长，我们在二维空间中构造了一个由有界秩一半正定奖励组成的确定性序列。在均匀初始化下，该序列以至少 $1/2$ 的概率产生至少 $cT$ 的遗憾，且期望遗憾至少为 $cT$，其中 $c>0$ 为普适常数。对于每个固定的正步长，一个周期性的奖励序列使得从任意初始方向出发都会渐近地产生线性遗憾。在小步长情形下，我们使用一个长度与步长成反比的回归循环：Oja 在每个循环中回到其初始直线，而某个固定方向平均每轮获得的收益始终多出一个常数，且该结论对所有小步长一致成立。此外，该构造还表明对于任意步长调度方式，算法同样会产生线性遗憾。

    arXiv:2612.14446v1 Announce Type: cross  Abstract: We prove Garber's conjecture that Oja's algorithm for online principal component analysis can incur linear regret even when the rewards are fixed before initialization. For each horizon $T\ge4$ and each nonnegative constant stepsize chosen for that horizon, we construct a deterministic sequence of bounded rank-one positive semidefinite rewards in dimension two. Under uniform initialization, this sequence gives regret at least $cT$ with probability at least $1/2$ and expected regret at least $cT$, for a universal $c>0$. For each fixed positive stepsize, a periodic sequence forces asymptotically linear regret from every initial direction. At small stepsizes we use a return cycle whose length grows inversely with the stepsize. Oja returns to its initial line on each cycle, while one fixed direction outgains it by a constant per round on average, uniformly over small stepsizes. The construction also yields linear regret for every schedule 
    
[^129]: 解耦预条件化与优先级排序：面向表征自编码器的协方差对齐流匹配

    Decoupling Preconditioning from Prioritization: Covariance-Aligned Flow Matching for Representation Autoencoders

    [https://arxiv.org/abs/2612.14441](https://arxiv.org/abs/2612.14441)

    该论文揭示线性变换对表征自编码器潜在空间的作用可解耦为“坐标预条件化”与“误差度量优先级”两个独立因素，并提出协方差对齐的流匹配方法，仅恢复ZCA坐标内的度量即可挽回93%的白化FID性能差距。

    

    表征自编码器（RAE）使扩散模型面对语义丰富但强各向异性的潜在表示。我们证明，施加于此类潜在表示的线性整形变换具有双重作用：既设定了网络训练所依赖的坐标预条件化，又设定了对其预测误差进行优先级排序的度量。任何常数正定度量都能保持总体最优速度场不变；有限容量模型学习到的是其按度量加权的投影，学习速率由可学习性与度量权重共同决定。由此得到一个特征优先级准则：应对那些可学习、当前仍预测错误、且解码后具有价值的方向赋予更高权重。在DINOv2 RAE流水线上进行的坐标-度量因子实验证实了这一论断——仅在ZCA坐标内部恢复度量即可挽回93%的白化FID差距——而解码器频带探测表明，解码价值几乎完全集中于协方差头部。这些测量结果促使将潜在协方差作为零参（原文摘要在此处截断）……

    arXiv:2612.14441v1 Announce Type: new  Abstract: Representation autoencoders (RAEs) expose diffusion models to semantically rich but strongly anisotropic latents. We show that the linear shaping transforms applied to such latents act twice: they set the coordinate preconditioning the network trains under, and they set the metric that prioritizes its prediction errors. Every constant positive-definite metric preserves the population-optimal velocity field; finite models learn its metric-weighted projection, at rates set by learnability times metric weight. This yields a feature-priority criterion: weight the directions that are learnable, still wrong, and valuable after decoding. A coordinate-metric factorial on a DINOv2 RAE pipeline confirms the account--restoring only the metric inside ZCA coordinates recovers 93% of the whitening FID gap--and decoder-band probes locate decoded value almost entirely in the covariance head. These measurements motivate the latent covariance as a zero-pa
    
[^130]: 对称性结构与几何无关的稻草管径迹探测器击中位置监督重建

    Symmetry structure and geometry-agnostic supervised reconstruction of straw-tracker hit positions

    [https://arxiv.org/abs/2612.14440](https://arxiv.org/abs/2612.14440)

    本文用群论刻画了稻草管径迹探测器读出中的两种对称性，证明无起始时间的时间特征对是事件起始时间平移的最大不变量，而左右漂移反射造成的模糊性在输入或目标的任何重参数化下均无法消除，从而为几何无关的监督式击中位置重建奠定了理论基础。

    

    径迹探测装置及其读出系统的构型赋予了系统特定的对称性，这些对称性可以用群论的数学语言来描述。每一个这样的群既作用在原始探测器信号构成的观测空间上，也作用在重建量构成的目标空间上。这两个空间的变换规律决定了机器学习重建中的哪些组件能够分辨哪些对称性，且这一结论与具体探测器无关。然而，作用在稻草管径迹探测器读出信号上的两个群作用却导致了截然相反的结果。首先，未知的事件起始时间会平移原始末端时间，而不移动回归目标。我们证明了一对不含起始时间的定时特征构成了该平移的最大不变量。相反，左右漂移反射会移动回归目标，却不改变任何一根稻草管的读出信号。我们证明了由此产生的模糊性在输入或目标的任何重参数化下都无法消除，打破这一模糊性只能依靠（摘要在此处截断）。

    arXiv:2612.14440v1 Announce Type: cross  Abstract: The configuration of a tracking apparatus and its readout imposes symmetries that the mathematical language of groups describes. Each such group acts on the observation space of raw detector signals and on the target space of reconstructed quantities. The transformation laws of these two spaces dictate which components of a machine-learning reconstruction can resolve which symmetries, whatever the detector. Two group actions on the readout of a straw tracker, however, lead to opposite consequences.   Firstly, the unknown event start time translates the raw end times without moving the regression target. We prove that a start-time-free pair of timing features forms a maximal invariant of this translation. Conversely, the left-right drift reflection moves the regression target without changing a single straw's readout. We prove that the resulting ambiguity survives every reparameterization of the input or the target. Breaking it falls to
    
[^131]: 利用人工智能从野生黑猩猩的喘息呼叫声中识别雄性个体

    Recognizing Male Chimpanzees from Wild Pant-hoot Calls using Artificial Intelligence

    [https://arxiv.org/abs/2612.14438](https://arxiv.org/abs/2612.14438)

    该研究利用预训练深度学习模型Perch 2.0提取特征并结合支持向量机，实现了从野生黑猩猩的喘息呼叫声中较为可靠地识别雄性个体（宏F1达61.7%），显著优于传统声学特征方法，展示了AI在野生灵长类声纹个体识别中的应用潜力。

    

    个体识别是群居物种社会认知的重要组成部分，尤其是对于生活在动态分裂—融合社会中的黑猩猩。机器学习，特别是深度学习的最新进展表明，个体身份可以从多种物种的叫声中习得，其中包括黑猩猩的长距离喘息呼叫声。我们探究了分类器在多大程度上能够可靠地从旅行喘息呼叫声中识别已知雄性个体，以及呼叫者之间的哪些声学差异在不同日期间反复出现。我们分析了在加蓬卢安果国家公园85个日期中记录的11只经野外确认的成年雄性的501段喘息呼叫声片段。在留出的测试日期上，使用预训练Perch 2.0特征的支持向量机达到了61.7%的宏F1分数，而梅尔频率倒谱系数特征仅为40.4%。当将整个月份及其前后各七天的缓冲期排除在训练之外时，Perch仍达到60.7%的宏F1……（摘要原文在此处截断）

    arXiv:2612.14438v1 Announce Type: cross  Abstract: Individual recognition is a vital component of social cognition in group-living species, particularly in chimpanzees (Pan troglodytes), which live in dynamic fission--fusion societies. Recent advances in machine learning, and deep learning in particular, have shown that individual identity can be learned from vocalizations across a range of species, including from long-distance chimpanzee pant-hoots. We asked how reliably classifiers could identify known males from travel pant-hoots and which acoustic differences between callers recurred across dates. We analyzed 501 pant-hoot clips from 11 field-identified adult males recorded on 85 dates in Loango National Park, Gabon. On held-out dates, a support vector machine using pretrained Perch 2.0 features achieved 61.7% macro-F1, compared with 40.4% for mel-frequency cepstral coefficients. Perch achieved 60.7% macro-F1 when entire months and a seven-day buffer on either side were excluded fr
    
[^132]: 相同的检查点，不同的判定：对遗忘评估方式的审计

    Same Checkpoint, Different Verdict: An Audit of How Forgetting Is Evaluated

    [https://arxiv.org/abs/2612.14433](https://arxiv.org/abs/2612.14433)

    该论文审计了TOFU和FIUBench等机器遗忘评估基准，发现“遗忘”的判定取决于统计检验读取模型输出的数量——读取越少越容易判定遗忘成功，并揭示了这类基准将“检验未发现差异”直接推定为遗忘成立这一举证逻辑的根本缺陷。

    

    诸如TOFU之类的机器遗忘基准在统计检验无法将模型与从未见过该数据的模型区分开来时，便宣布该模型已经“遗忘”了某些数据。这样的判定本不应依赖于检验读取了模型输出的多少内容，但实际上却存在这种依赖。在官方评估器的输出上，当读取全部二十位待遗忘作者时，TOFU发布的NPO检查点未能通过测试；而当读取几乎任意两位作者时（190对中的189对），它却能通过测试。在全部398个公开的TOFU检查点上，以及在FIUBench上，较小的评估会通过那些被较大评估拒绝的模型，反之则不然。遗忘本质上是一种等价性主张，然而这些基准却在检验未能发现差异时便推定遗忘成立；举证责任落在了评估上，而评估看到的越少，它判定的“遗忘”就越多。我们进一步确认了这一解释的三个预测：只有将不显著检验视为通过的规则会随评估规模缩小而放宽；携带这种规则的……

    arXiv:2612.14433v1 Announce Type: cross  Abstract: Unlearning benchmarks such as TOFU declare that a model has forgotten some data when a statistical test fails to tell it apart from a model that never saw the data. Such a verdict should not depend on how much of the model's output the test reads. It does. On the official evaluator's outputs, TOFU's released NPO checkpoint fails the test when all twenty forget authors are read and passes when almost any two are (189 of the 190 pairs). Across all 398 public TOFU checkpoints, and on FIUBench, smaller evaluations pass models that larger ones reject, and not the other way round. Forgetting is a claim of equivalence, yet the benchmarks presume it whenever a test fails to find a difference; the burden of proof falls on the evaluation, and the less it sees, the more forgetting it finds. We confirm three further predictions of this account: only rules that count a non-significant test as a pass loosen as evaluations shrink; carrying such a rul
    
[^133]: HiDraft：基于层级式草稿KV缓存的长上下文投机解码

    HiDraft: Long Context Speculative Decoding with Hierarchical Drafter KV

    [https://arxiv.org/abs/2612.14420](https://arxiv.org/abs/2612.14420)

    HiDraft提出了一种无需训练、无损的长上下文投机解码方法，通过目标模型注意力选择远处上下文页面并配合层级式草稿KV缓存（未选中页面存于主机DRAM），让滑动窗口草稿模型在保持原有内存和时间开销的同时获取远处上下文，解码速度最高提升2.6倍。

    

    投机解码中的草稿模型已转向使用滑动窗口注意力，以限制其在长上下文场景下的KV内存占用和草稿生成时间，但窗口无法读取远处的上下文，导致在256K token时接受长度最多下降43%。我们提出了HiDraft，这是一种无需训练、无损的方法，能够在保持滑动窗口草稿模型的内存占用和草稿生成时间的前提下，使其获取远处的上下文信息。在每次验证过程中，由目标模型的注意力机制选择草稿模型需要读取的远处上下文页面，而层级式草稿KV缓存则将未被选中的页面保存在主机DRAM中，并在验证运行的同时获取被选中的页面。在十一个草稿-目标模型对的实验中，HiDraft的解码速度比滑动窗口最快提升2.6倍，并将DFlash2相对于目标模型的平均加速比从2.82倍提升至4.04倍。它还能增强长上下文场景下的全注意力草稿模型，使DSpark在256K token时的解码速度提升45%。在并发服务中，HiDraft可支持的请求数量提升2.2倍。

    arXiv:2612.14420v1 Announce Type: new  Abstract: Speculative decoding drafters have moved to sliding-window attention to bound their KV memory and drafting time at long context, but a window cannot read distant context, and acceptance length falls by up to 43% at 256K tokens. We present HiDraft, a training-free, lossless method that gives a sliding-window drafter distant context at the memory and drafting time of its window. In every verification pass, the target's attention selects the pages of distant context that the drafter reads, and a hierarchical drafter KV keeps unselected pages in host DRAM and fetches selected ones while verification runs. Across eleven drafter-target pairs, HiDraft decodes up to 2.6x faster than the sliding window, and it raises the mean speedup of DFlash2 over the target from 2.82x to 4.04x. It also enhances full-attention drafters at long context, making DSpark decode 45% faster at 256K tokens. In concurrent serving, HiDraft supports 2.2x more requests tha
    
[^134]: 基于不变量构造的多凸超弹性中不可表达性的显式判据

    Explicit criteria for non-expressivity in invariant-based polyconvex hyperelasticity

    [https://arxiv.org/abs/2612.14419](https://arxiv.org/abs/2612.14419)

    本文通过利用保序性与凸性导出Jensen型不等式，提出了显式的有限维判据，用以判定基于不变量的多凸超弹性构造在何种情况下无法表达（逼近）目标类中的所有能量，从而揭示该架构表达能力的局限。

    

    基于不变量的构造通过将预先指定的多凸坐标与一个凸且保序（单调递增）的外层函数复合来保证多凸性。这一架构为目标能量类——即客观、具有材料对称性且多凸的能量——提供了充分性的构造方式，但其表达能力（即它能否逼近该目标类中的每一个能量）却并不显然。轨道分离的不变量系统允许任意的不变量能量通过这些不变量进行因式分解。然而，判断某个给定能量能否通过给定不变量系统实现这种凸保序的因式分解是困难的，因为可允许的外层函数空间是无穷维的；此外，外层函数也未必唯一。本研究发展了显式的有限维条件，用以揭示给定不变量系统的不可表达性。其基本思想是利用保序性与凸性导出一个Jensen型不等式……（摘要至此截断）

    arXiv:2612.14419v1 Announce Type: cross  Abstract: Invariant-based constructions guarantee polyconvexity by composing prescribed polyconvex coordinates with a convex isotone outer function. This architecture provides a sufficient construction of objective, material-symmetric, and polyconvex energies, but its expressivity, that is, whether it can approximate every energy in this target class, is less evident.   Orbit-separating invariant systems permit arbitrary invariant energies to factor through the invariants. However, deciding whether a given energy admits such a convex isotone factorization through a given invariant system is difficult, because the space of admissible outer functions is infinite-dimensional. Moreover, the outer function need not be unique.   The present work develops explicit finite-dimensional conditions which reveal non-expressivity of a given invariant system. The underlying idea is to exploit isotonicity and convexity to derive a Jensen-type inequality which e
    
[^135]: Transformal：迈向真实场景下语义忠实的形式化仓库翻译

    Transformal: Towards Semantically Faithful Formal Repository Translation in the Wild

    [https://arxiv.org/abs/2612.14408](https://arxiv.org/abs/2612.14408)

    该论文提出了无需参考答案的基于反例的忠实性度量方法（CEF），并构建了由四阶段程序分析工具支持的 LLM 智能体 Transformal，用于检验形式化仓库在不同证明系统之间翻译的语义忠实性。

    

    大型已验证的形式化开发成果分散在采用不同逻辑的证明系统（如 Coq、Isabelle 和 Lean）中。形式化仓库翻译使得这些成果能够跨系统复用，但检查翻译的忠实性（即翻译是否保留了源文本的含义）十分困难。现有的大多数忠实性度量标准是在单一逻辑内将语句与参考答案或非正式描述进行比对，因此无法直接应用于翻译场景。为了弥补这一空白，我们提出了基于反例的忠实性（CEF），这是一种无需参考答案的度量方法，它将忠实性检查转化为反例查找问题。一个反例由源端和目标端的输入组成，它们在语义上表示同一个对象，但会产生不相容的观察结果。为了使反例搜索更加可靠和高效，我们构建了 Transformal，这是一个由四个阶段的程序分析工具所支持的 LLM 智能体。这些阶段提取依赖关系……

    arXiv:2612.14408v1 Announce Type: cross  Abstract: Large verified developments are scattered across proof systems with different logics, such as Coq, Isabelle, and Lean. Formal repository translation enables their reuse across systems, but checking translation faithfulness, i.e., whether a translation preserves the meaning of its source, is difficult. Most existing faithfulness metrics check a statement against a reference or an informal description within a single logic, so they do not directly apply to translation. To bridge this gap, we propose counterexample-based faithfulness (CEF), a reference-free metric that reduces faithfulness checking to counterexample finding. A counterexample consists of source and target inputs that semantically represent the same object but lead to incompatible observations. To make counterexample search more reliable and efficient, we build Transformal, an LLM agent supported by four stages of program-analysis tools. The stages extract dependencies and 
    
[^136]: 面向抑郁评分预测的近平衡符号图学习与滤波

    Near-Balanced Signed Graph Learning & Filtering for Depression Score Prediction

    [https://arxiv.org/abs/2612.14406](https://arxiv.org/abs/2612.14406)

    该论文提出了一种广义期望最大化（GEM）框架，通过交替处理平衡与受挫图分量，联合学习近平衡符号图并实现信号滤波，从而提升抑郁评分预测的效果。

    

    近期研究表明，强反相关信号往往会形成近似平衡的符号图，其中仅包含少量不一致的负环（即“挫折”结构）。然而，现有方法既没有将此类统计特性学习为近平衡符号图，也没有利用这种图结构进行信号滤波。我们提出了一个优化问题，通过在平衡图分量与受挫图分量之间交替，联合学习近平衡符号图并对信号进行滤波。具体而言，我们构建了一个广义期望最大化（GEM）框架，在图学习（M步）与信号估计（E步）之间交替进行。M步根据学习到的特征构建近平衡图，并对挫折结构进行调控；E步则通过最小化图拉普拉斯正则项对信号去噪，交替地在平衡分量上执行低通滤波，并为受挫分量求解线性系统。

    arXiv:2612.14406v1 Announce Type: new  Abstract: Recent studies have shown that strongly anti-correlated signals often induce nearly balanced signed graphs containing only a small number of inconsistent negative cycles (frustrations). However, existing methods do not learn such statistics as near-balanced signed graphs nor exploit this graph structure for signal filtering. We formulate an optimization that jointly learns a near-balanced signed graph and filters signals by alternating between balanced and frustrated graph components. Specifically, we build a generalized expectation maximization (GEM) framework that alternates between graph learning (M-step) and signal estimation (E-step). The M-step constructs a near-balanced graph from learned features and then regulates frustration, while the E-step denoises a signal by minimizing a graph Laplacian regularizer, alternating between low-pass filtering on the balanced component and solving a linear system for the frustrated component. Un
    
[^137]: 面向基于截图执行操作的视觉语言智能体的安全门控

    Safety Gates for Vision Language Agents That Act on Screenshots

    [https://arxiv.org/abs/2612.14401](https://arxiv.org/abs/2612.14401)

    该论文提出一种两阶段视觉安全门控，利用快速图像-文本编码器处理明确情况、仅将模糊点击交由视觉验证器，并通过“学习后测试”校准路由阈值，确保视觉语言智能体实际执行的意外点击以高概率低于设定的风险限制。

    

    基于截图控制计算机的视觉语言智能体经常会点击错误的元素。现有的防护机制虽然会在执行前检查点击操作，但它们只报告基准测试准确率而没有对实际执行的错误率进行约束，且每一步都需要调用一个缓慢的视觉语言模型。我们研究了一种两阶段视觉门控机制，它要么执行点击操作，要么将其保留等待用户确认。快速的图像-文本编码器通过检查局部裁剪区域直接处理明确的情况，仅将边界模糊的点击转交给单次通过的视觉验证器处理。通过在校准集上使用“学习后测试”方法，我们联合选择路由阈值，使实际执行的意外点击以高概率保持在选定的风险限制之下。在ScreenSpot-v2点击定位任务上（针对普通误点击而非标注的有害行为，分别从整体和状态修改指令两个角度进行分析），经过校准的级联系统在多次校准抽样中都强制执行了其风险限制，而简单的阈值方法和期望风险保形风险控制方法则无法做到这一点。

    arXiv:2612.14401v1 Announce Type: cross  Abstract: Vision language agents that control computers from screenshots often click the wrong element. Existing guardrails check clicks before execution, yet report benchmark accuracy without bounding executed error rates and call a slow vision language model on every step. We study a two-stage visual gate that executes a click or holds it for user confirmation. A fast image-text encoder inspects local crops to resolve clear cases directly, deferring only borderline clicks to a single-pass visual verifier. Using Learn then Test on a calibration split, we select routing thresholds jointly so executed unintended clicks stay below a chosen risk limit with high probability. On ScreenSpot-v2 click grounding (ordinary misclicks rather than labeled harms, analyzed overall and on state-modifying instructions), the calibrated cascade enforces its risk limit across repeated calibration draws where naive thresholding and expected-risk conformal risk contr
    
[^138]: 可分线性分类中归一化动量镜像下降的隐式偏差

    The Implicit Bias of Normalized Momentum Mirror Descent for Separable Linear Classification

    [https://arxiv.org/abs/2612.14387](https://arxiv.org/abs/2612.14387)

    本文刻画了归一化动量镜像流与镜像下降在可分线性分类中的隐式偏差，证明二者方向收敛到镜像几何诱导的最大间隔分类器，并揭示了几何决定所选解、动量仅影响优化动态而不改变隐式偏差的分工。

    

    理解优化算法的隐式偏差对于解释过参数化模型为何选择特定的插值解至关重要。本文刻画了归一化动量镜像流（NMMF）与归一化动量镜像下降（NMMD）在采用指数尾损失函数和绝对齐次镜像势函数的可分线性分类中的隐式偏差。在连续与离散动力学的统一框架下，我们证明了NMMF的轨迹以及NMMD生成的迭代点在方向上收敛到由镜像几何诱导的最大间隔分类器。我们进一步建立了Bregman方向误差和最大间隔差距两方面的收敛速率。我们的结果区分了几何与动量的不同作用：镜像势函数决定了所选择的最大间隔解，而动量仅影响优化动力学过程，不改变隐式偏差。

    arXiv:2612.14387v1 Announce Type: new  Abstract: Understanding the implicit bias of optimization algorithms is central to explaining which interpolating solutions are selected by overparameterized models. In this paper, we characterize the implicit bias of normalized momentum mirror flow (NMMF) and normalized momentum mirror descent (NMMD) for separable linear classification with exponentially tailed losses and absolutely homogeneous mirror potentials. Within a unified framework for the continuous and discrete dynamics, we prove that the NMMF trajectory and the iterates generated by NMMD converge in direction to the maximum-margin classifier induced by the mirror geometry. We further establish convergence rates for both the Bregman directional error and the maximum-margin gap. Our results distinguish the roles of geometry and momentum: the mirror potential determines the selected maximum-margin solution, while momentum affects the optimization dynamics without altering the implicit bia
    
[^139]: 面向人群模拟的预测引导交互力

    Forecast-Guided Interaction Forces for Crowd Simulation

    [https://arxiv.org/abs/2612.14383](https://arxiv.org/abs/2612.14383)

    该论文提出ForCrowd人群模拟框架，将行人轨迹预测作为内部交互信号来引导交互力的计算，使模拟中的个体能够基于对邻居未来运动的预期进行前瞻性决策，克服了以往方法中预期行为隐式建模的局限。

    

    准确的人群模拟对于公共安全管理和应急疏散规划至关重要。诸如社会力模型等基于物理的模型通过可解释的手工规则来刻画行人之间的交互。近期的物理引导深度学习框架则从数据中学习交互动态，并支持长期自回归模拟。尽管在社会、环境和宏观动态建模方面取得了进展，这些近期的物理引导框架将当前和历史人群状态直接映射到交互力，使得对邻居运动的预期隐含在其学习的表示之中。然而，行人的决策本质上具有前瞻性：个体会基于对当前时刻所能感知的瞬时邻近范围之外的预期相遇来调节自身运动。我们提出了ForCrowd，一个以轨迹预测作为内部交互信号来预测交互力的人群模拟框架（原文摘要在此处截断）。

    arXiv:2612.14383v1 Announce Type: new  Abstract: Accurate crowd simulation is crucial for public safety management and emergency evacuation planning. Physics-based models such as the Social Force Model characterize pedestrian interactions through interpretable, hand-crafted rules. Recent physics-guided deep learning frameworks learn interaction dynamics from data and support long-term autoregressive simulation. Despite advances in social, environmental, and macroscopic dynamics modeling, these recent physics-guided frameworks map current and historical crowd states directly to the interaction force, leaving anticipated neighbor motion implicit in their learned representations. Pedestrian decision-making, however, is inherently anticipatory: individuals modulate their motion based on anticipated encounters beyond the instantaneous proximity available at the current step. We propose ForCrowd, a crowd simulation framework that uses trajectory forecasts as internal interaction signals to p
    
[^140]: CARTA：面向内存受限LLM智能体服务的会话准入、上下文压缩与缓存驱逐协同调度

    CARTA: Coordinating Session Admission, Context Compaction, and Cache Eviction for Memory-Constrained LLM Agent Serving

    [https://arxiv.org/abs/2612.14381](https://arxiv.org/abs/2612.14381)

    CARTA通过提前预估上下文压缩带来的内存缩减，协同调度LLM智能体服务中的会话准入、上下文压缩与KV缓存驱逐三项决策，从而在有限GPU内存下避免反复重计算、大幅提升并发吞吐量。

    

    批处理智能体工作负载在共享服务引擎上运行并发的多步骤会话，将工具执行与模型推理重叠进行。不断增长的前缀缓存在固定GPU内存预算下限制了并发度：准入过多会话可能触发反复的缓存驱逐及随后的上下文重计算，导致吞吐量崩溃。上下文压缩能够降低每个会话的内存占用以支持更高的并发度，但修改后的上下文可能不再与缓存的前缀匹配，从而触发KV状态重计算。我们提出CARTA，它利用预期的上下文缩减量，在实际执行上下文压缩之前指导会话准入与缓存驱逐决策。该框架为每个空闲会话生成压缩计划，通过有选择地屏蔽较旧的工具结果，在权衡未来请求累计可节省的token数量与恢复被屏蔽结果的预期成本之间做出决策。准入控制动态调整t……（注：摘要原文在此处被截断）

    arXiv:2612.14381v1 Announce Type: cross  Abstract: Batch agent workloads run concurrent multi-step sessions on a shared serving engine, overlapping tool execution with model inference. The growing prefix caches limit concurrency under a fixed GPU memory budget: admitting too many sessions can trigger repeated cache eviction followed by context recomputation, leading to throughput collapse. Context compaction reduces per-session memory footprints to enable higher concurrency, but the modified contexts may no longer match cached prefixes, triggering KV state recomputation. We present CARTA, which leverages anticipated context reductions to guide session admission and cache eviction decisions ahead of actual context compaction. The harness generates a compaction plan for each idle session by selectively masking older tool results, weighing the cumulative token savings across future requests against the expected cost of recovering the masked results. Admission control dynamically adjusts t
    
[^141]: 以数据集为策略：通过智能体式组合实现灵巧操作的泛化

    Dataset as Policy: Generalizing Dexterity through Agentic Composition

    [https://arxiv.org/abs/2612.14378](https://arxiv.org/abs/2612.14378)

    提出DaP框架，将300小时人类遥操作演示切分为接触片段并构建图结构，由基于大语言模型的编程智能体在图上规划路径并改编、组合这些接触运动，从而无需重新采集演示或训练即可将灵巧操作泛化到新任务。

    

    模仿学习已经让多指机器人手具备了精细操作能力，但每遇到新物体、新场景或新任务，仍然需要重新采集遥操作演示并进行进一步训练。基于大语言模型的编程智能体无需机器人数据即可遵循新指令，却难以生成灵巧操作所需的富含接触的手指运动。我们提出了“数据集即策略”：由编程智能体将人类演示中的接触运动进行改编与组合，形成面向新任务的程序。我们在手-物体接触发生变化处，将一个公开的、包含两只22自由度触觉灵巧手的300小时遥操作数据集切分为“接触片段”，即手抓取、操作或释放物体的短片段。手部状态相互兼容的片段被连接成图，使来自不同演示的运动能够被组合。给定一条新指令，智能体在该图上规划路径，将每个片段适配到……（原文摘要至此截断）

    arXiv:2612.14378v1 Announce Type: cross  Abstract: Imitation learning has brought fine manipulation to multi-fingered robot hands, but every new object, scene, or task still calls for new teleoperated demonstrations and further training. Coding agents built on large language models follow new instructions without robot data, yet they struggle to produce the contact-rich finger motion that dexterous manipulation requires. We present Dataset as Policy (DaP), in which a coding agent adapts and composes contact motions from human demonstrations into programs for new tasks. We segment a public 300-hour teleoperation dataset of two 22-DoF tactile hands at changes in hand-object contact into contact snippets, short segments in which a hand grasps, manipulates, or releases an object. Snippets with compatible hand states are linked into a graph, so that motions from different demonstrations can be composed. Given a new instruction, the agent plans a path on this graph, fits each snippet to the 
    
[^142]: 弥合大语言模型中心理理论与行动之间的差距

    Bridging the Gap between Theory of Mind and Action in LLMs

    [https://arxiv.org/abs/2612.14374](https://arxiv.org/abs/2612.14374)

    论文提出ToMA基准以揭示大语言模型中心理理论推断与行动选择之间的“知行差距”，并证明在行动选择中显式引入ToM信息的引导策略能有效缓解这一差距。

    

    尽管大语言模型（LLM）在心理理论（ToM）任务中展现出令人印象深刻的能力，但如何将这种社会理解转化为策略性行动仍是一个关键挑战。本文研究了ToM的“知行差距”，即模型能够推断他人的心理状态，却无法选择与这些推断一致的行动。为了评估这种差异，我们提出了心理理论到行动基准，这是一个统一框架，用于在多样化的合作与竞争场景中分析社会推理与决策之间的联系。我们的实证分析表明，正确的ToM信息并不总能转化为策略性行为，揭示了推理与行动脱节的失败模式。我们进一步提出了ToM引导策略，在行动选择过程中使ToM信息显式化。在多种模型和场景中，这些策略都有助于缓解该差距，表明社会智能……

    arXiv:2612.14374v1 Announce Type: cross  Abstract: While Large Language Models (LLMs) demonstrate impressive capabilities in Theory of Mind (ToM) tasks, translating this social understanding into strategic action remains a critical challenge. In this paper, we study the ToM Knowing-Doing Gap, where models infer the mental states of others yet fail to select actions consistent with those inferences. To evaluate the discrepancy, we introduce the Theory of Mind-to-Action (ToMA) benchmark, a unified framework for analyzing the link between social reasoning and decision making in diverse cooperative and competitive scenarios. Our empirical analysis shows that correct ToM information does not always translate into strategic behavior, revealing failure modes where reasoning is decoupled from action. We further propose ToM-guided strategies that make ToM information explicit during action selection. Across models and scenarios, these strategies help mitigate the gap, suggesting that social int
    
[^143]: 面向协作多智能体强化学习的自适应感知

    Adaptive Sensing for Cooperative Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.14359](https://arxiv.org/abs/2612.14359)

    提出了SCOPE协作多智能体主动感知框架，让每个智能体同时选择任务动作与感知动作，以解决多智能体强化学习中因感知仅通过未来观测间接影响任务表现而带来的信用分配难题。

    

    在许多强化学习设置中，观测被视为由环境提供的固定输入。然而，具身智能体通常能够控制其获取信息的方式，这就要求它们同时决定如何行动以及观测什么。这一挑战在多智能体系统中变得更为突出，因为智能体必须在朝共同目标协调的同时，根据局部情况和自身角色调整其感知决策。为了在此类协作环境中形式化主动感知，我们提出了SCOPE（Sensing Control for Optimized Perception and Execution in MARL，面向多智能体强化学习中优化感知与执行的感知控制），这是一种协作多智能体主动感知的形式化框架，其中每个智能体选择一个影响环境的任务动作和一个决定其后续观测的感知动作。在SCOPE形式化的环境中，感知仅通过未来观测间接影响任务表现，这使得对感知决策进行信用分配变得具有挑战性。我们……

    arXiv:2612.14359v1 Announce Type: new  Abstract: In many reinforcement learning settings, observations are treated as fixed inputs provided by the environment. However, embodied agents can often control how they acquire information, requiring them to determine both how to act and what to observe. This challenge becomes more pronounced in multi-agent systems, where agents must adapt their sensing decisions to local situations and roles while coordinating toward a shared objective. To formalize active sensing in such cooperative settings, we introduce Sensing Control for Optimized Perception and Execution in MARL (SCOPE), a cooperative multi-agent active sensing formulation in which each agent selects a task action that affects the environment and a sensing action that determines its subsequent observation. In environments formulated under SCOPE, sensing influences task performance only indirectly through future observations, making credit assignment for sensing decisions challenging. We
    
[^144]: Koopman流映射：用于流映射匹配的模态结构

    Koopman Flow Maps: Mode Structure for Flow Map Matching

    [https://arxiv.org/abs/2612.14356](https://arxiv.org/abs/2612.14356)

    本文提出基于Koopman模态分解的结构化参数化方法——Koopman流映射（KFM），将流映射匹配的各类标准损失函数统一到同一自洽性度量下，并在图像生成任务上以相同训练预算优于非结构化方法。

    

    我们利用动力系统与少步生成模型之间的联系，提出了Koopman流映射（Koopman Flow Maps, KFMs），这是一种由Koopman模态分解得到的、用于流映射匹配的结构化参数化方法。KFMs可以从零开始训练，并具有若干结构上的优势。我们刻画了能够用Koopman表示精确表达的流映射的类别。我们证明，用于训练非结构化流映射的标准损失函数（拉格朗日、欧拉、渐进式损失）在通过KFM参数化表达时，均源自同一个自洽性度量。该自洽性度量与动力系统的数据驱动Koopman近似中所最小化的基于不变性的目标高度一致。实证结果表明，在相同的训练预算和骨干网络架构下，KFMs在图像生成任务上优于其非结构化对应方法，这说明Koopman结构提供了更好的归纳偏置。

    arXiv:2612.14356v1 Announce Type: cross  Abstract: We exploit the connection between dynamical systems and few-step generative models to introduce Koopman Flow Maps (KFMs), a structured parametrization for flow map matching obtained from a Koopman mode decomposition. KFMs can be trained from scratch and possess several structural advantages. We characterize the class of flow maps that can be represented exactly using a Koopman representation. We show that the standard (Lagrangian, Eulerian, Progressive) loss functions used to train unstructured flow maps all arise from the same self-consistency metric when written through the KFM parametrization. This self-consistency metric closely mirrors the invariance-based objectives minimized in data-driven Koopman approximations of dynamical systems. Empirically, with matched training budgets and backbone architectures, KFMs outperform their unstructured counterparts on image generation, suggesting that the Koopman structure provides a better in
    
[^145]: 面向VLA上下文学习的绑定与重构后训练方法

    Bind-and-Reconstruct Post-Training for VLA In-Context Learning

    [https://arxiv.org/abs/2612.14355](https://arxiv.org/abs/2612.14355)

    提出BRIDGE后训练方法，通过将动作令牌与观测、指令令牌绑定以及重构演示动作，增强VLA策略对上下文演示中多模态信息的利用，实现无需微调的高效任务适配。

    

    视觉-语言-动作（VLA）策略需要通过微调来执行新任务。然而，针对每个新遇到的任务进行微调会带来累积的计算成本和任务执行延迟。由于预训练的VLA策略不能自然支持上下文学习（ICL），近期的方法因此通过后训练使VLA策略具备上下文学习能力。但这些方法未能充分利用作为上下文给出的演示信息，限制了任务适配能力。为解决这一问题，我们提出BRIDGE（Binding and Reconstruction for In-context Demonstration-Guided Execution），这是一种后训练方案，通过以下方式增强对演示中多模态信息的利用：（1）将动作令牌与每个演示中的观测令牌和指令令牌进行绑定，以更好地捕捉它们之间的映射关系；（2）重构演示动作，以鼓励在为查询预测动作时利用演示信息。在多个VLA基准上的实验……

    arXiv:2612.14355v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) policies are fine-tuned to perform new tasks. However, fine-tuning for each newly encountered task incurs cumulative computational costs and task execution delays. Recent approaches thus enable In-Context Learning (ICL) in VLA policies through post-training, since pretrained VLA policies do not readily support ICL. Yet these approaches do not fully utilize demonstration information given as context, limiting task adaptation. To address this, we propose BRIDGE (Binding and Reconstruction for In-context Demonstration-Guided Execution), a post-training recipe that enhances the use of multimodal information in demonstrations by (1) binding action tokens to observation and instruction tokens within each demonstration to better capture their mappings and (2) reconstructing demonstration actions to encourage the use of demonstration information when predicting actions for the query. Experiments on multiple VLA bac
    
[^146]: 基于局部神经算子网络组合的跨拓扑电力系统动态预测方法

    Network Composition of Local Neural Operators for Predicting Power System Dynamics Across Topologies

    [https://arxiv.org/abs/2612.14347](https://arxiv.org/abs/2612.14347)

    该论文提出一种基于牛顿迭代的神经算子网络组合框架，通过因果感知DeepONet学习不依赖拓扑的构网型IBR与数据中心负荷动态响应，实现了对未见拓扑下电力系统动态的高精度预测与优越泛化能力。

    

    在给定系统拓扑下具有准确动态安全预测能力的电力系统动态代理模型，往往难以泛化到新的拓扑结构。为克服这一不足，我们提出了一种利用牛顿迭代的组合框架，通过采用因果感知的DeepONet并借助拓扑进行网络组合。该模型使用局部信息进行训练，以学习构网型逆变器资源（IBR）和数据中心负荷的动态响应，且不依赖于拓扑结构，其输入和输出通过模型与网络代数方程进行预测。我们在IEEE 9节点和39节点系统上将该方法与图卷积网络及图注意力网络进行了比较。结果表明，我们的方法在电压、电流和转子角速度偏差预测方面具有更高的精度，同时在未见过的拓扑结构上展现出更优越的泛化能力。

    arXiv:2612.14347v1 Announce Type: cross  Abstract: Power system dynamic surrogate models that have an accurate dynamic safety prediction under given system topology may fail to generalize to a new topology. We propose a composition framework by using Newton iteration to overcome this gap by considering causality-aware DeepONet and composing via topology. This model is trained with local information to learn the dynamic response of grid-forming IBR and data center load, which does not rely on topology, with the input and output predicted through model and network algebraic equations. Our method is compared with Graph Convolutional Network and Graph Attention Network on IEEE 9-bus and 39-bus systems. Our method shows a higher voltage, current, and rotor angular speed deviation prediction accuracy, as well as a superior generalization capability in unseen topologies.
    
[^147]: FreshDebt：面向共享特征流水线的新鲜度感知调度

    FreshDebt: Freshness-Aware Scheduling for Shared Feature Pipelines

    [https://arxiv.org/abs/2612.14343](https://arxiv.org/abs/2612.14343)

    FreshDebt 提出了一种面向共享特征流水线的新鲜度感知调度算法，通过将任务可消除的折扣后过期时长收益除以预估任务成本来排序任务，在德州房价数据回放中相比最短作业优先（SJF）将综合新鲜度债务降低 54.6%，同时预测误差几乎不变。

    

    当特征更新在同一个工作节点上竞争时，较短的任务可能只刷新一个输出，而较长的任务却能为多个输出提供数据。FreshDebt 根据就绪任务在预估本地完成时所能消除的“过期时长”来对任务排序：它按照到受影响输出的距离对每项收益进行折扣，将总和除以预估任务成本，并优先处理等待过久的任务。在包含合成突发流量的德州房屋销售数据回放中，在相同的等待保护机制下，FreshDebt 相比最短作业优先（SJF）将综合新鲜度债务降低了 54.6%。FreshDebt 的平均绝对预测误差比新鲜输入参考高 1.45%，而基础 SJF 为 1.43%。在八个股票价格序列上，FreshDebt 的平均债务也低于 SJF。在房屋销售轨迹上，更严格的目标更青睐当前债务规则，而突发扫描中的更高负载则更有利于基础 SJF。

    arXiv:2612.14343v1 Announce Type: new  Abstract: When feature updates compete for a worker, the shorter task may refresh one output while the longer task feeds several. FreshDebt ranks ready tasks by the overdue age they could remove at estimated local completion. It discounts each gain by the distance to the affected output, divides the sum by estimated task cost, and gives priority to tasks that have waited too long. In a replay of Texas housing sales with synthetic bursts, FreshDebt cut integrated freshness debt by 54.6% relative to shortest-job-first (SJF) with the same wait guard. Mean absolute forecast error was 1.45% above the fresh-input reference for FreshDebt and 1.43% for base SJF. FreshDebt also incurred less mean debt than SJF on eight equity-price series. On the housing trace, tighter targets favored a current-debt rule, and higher loads in the burst sweep favored base SJF.
    
[^148]: 跨语言的情感激活引导：共享几何结构、一致性、迁移与副作用

    Emotion Activation Steering Across Languages: Shared Geometry, Coherence, Transfer and Side Effects

    [https://arxiv.org/abs/2612.14333](https://arxiv.org/abs/2612.14333)

    该研究发现大语言模型中的情感激活引导可以跨语言迁移——语言间共享的情感几何结构使得非母语（如英语）的情感向量在孟加拉语、印地语、斯瓦希里语等低资源语言上也能达到甚至超过母语向量的引导效果，且不改变输出语言。

    

    大型语言模型将情感表示为线性方向，这些方向既能识别文本中的情感，也能引导文本生成。沿着这些方向引导模型激活可以控制模型回复的情感基调，但此前主要只在英语中进行过测试。情感表示在不同语言之间是共享的，然而这种共享结构能否实现跨语言引导仍未得到验证，尤其是对于低资源语言。我们在五个开放权重模型上研究了这一问题，从以英语、西班牙语、中文、印地语、孟加拉语和斯瓦希里语为母语创作的故事中提取了20种情感对应的向量。研究发现，情感引导在所有测试的语言对之间均能迁移，且不会改变输出语言：非母语向量可达到母语向量引导效果的61%至131%，其中英语向量在孟加拉语、印地语和斯瓦希里语文本上与母语向量表现相当甚至更优。这种跨语言迁移伴随着一种能够反映引导行为的共享情感几何结构。

    arXiv:2612.14333v1 Announce Type: cross  Abstract: Large language models represent emotions as linear directions that identify emotions in text and steer generation. Steering activations along these directions controls the emotional tone of model responses, but has been tested mainly in English. Emotion representations are shared across languages, yet whether this shared structure enables cross-lingual steering remains untested, particularly for low-resource languages. We investigate this question across five open-weight models, extracting vectors for 20 emotions from stories written natively in English, Spanish, Chinese, Hindi, Bangla and Swahili. Emotion steering transfers across all tested language pairs without changing the output language: non-native vectors achieve 61-131% of the native steering effect, with English vectors matching or outperforming native vectors on Bangla, Hindi and Swahili text. This transfer accompanies a shared emotion geometry that tracks steering behaviour
    
[^149]: 迈向自主科学智能

    Towards Autonomous Scientific Intelligence

    [https://arxiv.org/abs/2612.14331](https://arxiv.org/abs/2612.14331)

    该论文提出“自主科学智能”（ASI）这一新研究范式，从能力、通用性和自主性三个维度刻画科学智能并提出自主性等级框架，旨在推动AI实现开放式、自主的科学发现。

    

    科学研究旨在通过观察、推理、假设生成和实证验证来揭示支配自然界的基本原理。尽管人工智能（AI）在科学建模、预测和探索方面已取得长足进步，但现有系统在很大程度上仍局限于预定义的任务和问题空间，开展开放式科学发现的能力有限。我们认为，要充分发挥“AI for Science”（AI4S）的潜力，需要在智能本身方面取得进展，即实现更强的通用性、接近乃至超越人类专家水平的科学能力，以及不断提升的自主性。为此，我们提出“自主科学智能”作为一个研究范式，以推进自主科学发现所需的智能。我们从能力、通用性和自主性三个维度刻画科学智能，并提出科学自主性的等级划分框架。

    arXiv:2612.14331v1 Announce Type: new  Abstract: Scientific research seeks to uncover the underlying principles governing the natural world through observation, reasoning, hypothesis generation and empirical validation. Although artificial intelligence (AI) has substantially advanced scientific modelling, prediction and exploration, existing systems remain largely focused on predefined tasks and problem spaces, with limited capacity for open-ended scientific discovery. We argue that realizing the full potential of AI for Science (AI4S) requires advances in intelligence itself, towards greater generality, scientific capabilities approaching or surpassing human expertise, and increasing autonomy. To this end, we introduce Autonomous Scientific Intelligence (ASI) as a research paradigm for advancing the intelligence required for autonomous scientific discovery. We characterize scientific intelligence in terms of its competence, generality and autonomy, and propose levels of scientific aut
    
[^150]: 回归结构：利用潜在图表示优化世界模型中的物体状态预测

    Back to Structure: Refining Object State Predictions in World Models with Latent Graph Representations

    [https://arxiv.org/abs/2612.14321](https://arxiv.org/abs/2612.14321)

    提出 RelWorld——一种无需重训练宿主模型的图结构插件，通过潜在图表示显式建模物体依赖关系，从输入侧和输出侧双端适配，从而优化预训练世界模型的物体状态预测。

    

    世界模型通过学习物体如何变化与交互来预测场景演化。其习得的感知与动力学组件提供了可复用的基础，然而底层的物体关系往往是隐式的，缺乏显式的结构归纳偏置。这促使我们设计一种关系型插件，在复用预训练组件的同时为预测引入显式结构。该插件必须适配宿主模型现有的预测接口，并在不扭曲其习得表示的前提下优化状态。为此，我们提出了 RelWorld，一种图结构插件，它通过潜在图表示来组织物体间的依赖关系，而无需重新训练宿主模型。RelWorld 包含两个核心组件，分别用于输入侧和输出侧的适配。时序离散交互建模维护依赖历史的边模式，以选择性地将关系消息路由至冻结的预测器。在由此产生的预测基础上，连续关系建模（摘要在此处截断）……

    arXiv:2612.14321v1 Announce Type: cross  Abstract: World models predict scene evolution by learning how objects change and interact. Their learned perception and dynamics components provide a reusable foundation, yet the underlying object relations are often left implicit, lacking explicit structural inductive biases. This motivates a relational plug-in that brings explicit structure to predictions while reusing pretrained components. It must fit the host's existing prediction interfaces and refine states without distorting its learned representations. We therefore introduce RelWorld, a graph-structured plug-in that organizes object dependencies through latent graph representations without retraining the host. RelWorld comprises two core components for input-side and output-side adaptation. Temporal discrete interaction modeling maintains history-dependent edge modes to selectively route relational messages to the frozen predictor. Building on the resulting predictions, continuous rela
    
[^151]: 定价，而非抹除：一种推广逐Token归一化的幅度预算

    Price, Don't Erase: An Amplitude Budget That Generalizes Per-Token Normalization

    [https://arxiv.org/abs/2612.14305](https://arxiv.org/abs/2612.14305)

    论文揭示了Transformer逐Token归一化因抹除幅度信息而使激活异常值无界增长、进而导致低比特量化崩溃的机理，证明该病态源于异常值的极端幅度而非注意力功能本身，并据此提出用“幅度预算”为幅度定价以取代抹除的通用归一化方案。

    

    标准Transformer在每个块的输入处对每个token独立进行归一化，通过将token投影到固定半径的超球面上而丢弃了幅度信息。我们证明，这一事实上的行业标准只是更广泛设计空间中一个退化且隐性昂贵的角落。在读取端抹除幅度使其不被训练损失所“定价”，因此优化器会将一个无界的激活异常值“停放”在因果注意力的结构性不动点处。我们对参数量高达32B的公开模型检查点的调查发现，所有在残差写入端不做归一化约束的模型中都存在这些异常值，而所有对该写入进行约束的模型都保持在该范围之内。它们正是导致朴素低比特量化崩溃的元凶。至关重要的是，我们证明这一病态现象与注意力的功能需求是可分离的：量化失败由异常值的极端幅度所驱动，而非由其位置所获得的注意力所驱动。为解决这一问题，我们提出……（原文摘要至此截断）

    arXiv:2612.14305v1 Announce Type: cross  Abstract: Standard transformers normalize each token independently at the block input, discarding amplitude information by projecting tokens onto a fixed-radius hypersphere. We demonstrate that this de facto industry standard is a degenerate, silently expensive corner of a broader design space. Erasing amplitude at the read leaves it unpriced by the training loss, so the optimizer parks an unbounded activation outlier at a structural fixed point of causal attention. Our survey of public checkpoints up to 32B parameters finds these outliers in every model that leaves the residual write unnormalized, while every model that constrains it stays below that range. They are precisely what causes naive low-bit quantization to collapse. Crucially, we show the pathology is separable from attention's functional requirements: quantization failure is driven by the outlier's extreme amplitude, not by the attention its position receives. To address this, we pr
    
[^152]: STRATA：差分隐私下长尾视觉的经认证的子群体级隐私界限

    STRATA: Certified Per-Subpopulation Privacy Bounds for Long-Tail Vision under Differential Privacy

    [https://arxiv.org/abs/2612.14300](https://arxiv.org/abs/2612.14300)

    本文提出STRATA，一种分层单次运行审计方法，可为长尾视觉模型中的每个子群体认证差分隐私下界，并揭示稀有类别比常见类别遭受高2.4倍的记忆泄漏。

    

    在敏感的长尾数据上训练的视觉模型受到差分隐私的保护，差分隐私为整个数据集报告单一的隐私级别。然而，这种保护是否像对常见类别那样紧密地覆盖到稀有类别却未被检验，尽管这些稀有类别往往是最重要的。我们提出了STRATA，一种分层的一次性审计方法，可为每个子群体认证隐私下界，并提供了一种检测功效理论，阐明该证书何时具有信息量。一个群体的样本越少，审计的检测功效就越低，因此在稀有尾部上得到的弱结果可能反映的是审计功效的局限，而非尾部的安全性。该证书是按十分位数划分的隐私界限，在任意依赖关系下同时对所有十分位数有效。STRATA还将其与一种廉价的、无需参考的代理指标配对，用以显示泄漏的方向。实验表明尾部比头部记忆得更多，在CIFAR-100-LT上存在2.4倍的差距，且该差距在四种差分隐私优化器中均成立。

    arXiv:2612.14300v1 Announce Type: new  Abstract: Vision models trained on sensitive, long-tailed data are protected by differential privacy, which reports a single privacy level for the whole dataset. Whether that protection reaches the rare classes as tightly as the common ones is not checked, although those classes are often the ones that matter most. We introduce STRATA, a stratified one-run audit that certifies a privacy lower bound for each subpopulation, and a detection-power theory that states when that certificate is informative. The fewer examples a group has, the less power the audit has, so a weak result on the rare tail can reflect the audit's limited power rather than the tail's safety. The certificate is a per-decile privacy bound, valid across all deciles at once under arbitrary dependence. STRATA pairs it with a cheap, reference-free proxy that shows the direction of leakage. The tail memorises more than the head, a 2.4x gap on CIFAR-100-LT that holds across four DP opt
    
[^153]: SpireNet：在《杀戮尖塔2》中跨六个角色的无搜索强化学习

    SpireNet: Search-Free Reinforcement Learning across Six Characters in Slay the Spire 2

    [https://arxiv.org/abs/2612.14299](https://arxiv.org/abs/2612.14299)

    SpireNet通过无搜索的异步强化学习训练出六套角色专属策略，在《杀戮尖塔2》原版引擎中以贪心方式部署，六角色在进阶10难度下取得了91.83%的整体胜率。

    

    卡组构建智能体在早已得知将遭遇何种敌人与奖励之前，就必须做出选卡决策。我们介绍SpireNet，这是一组包含六个角色专属策略的模型家族，通过异步强化学习训练，并以贪心方式部署在原版游戏引擎中。在0.114.0版本上，六个公开检查点在标准开发面板的6,000场普通单人进阶10级游戏中赢得了5,510场，每个角色各进行1,000局。由于多个角色共享种子，这些面板共包含2,400个不同的种子字符串。采用保留种子重叠的bootstrap方法，围绕91.83%的等权角色胜率得到了91.07%–92.58%的95%置信区间。这些端点还揭示了练习与策略习得之间的差距：一个Silent专家策略在战斗中获赠Shiv卡组时提升了6.8个百分点，而基于自然开局则比其母策略高出0.9个百分点。在已发布的Silent权重被冻结的情况下，适度的外部引导提高了最终卡组满足某……（原文摘要在此处截断）

    arXiv:2612.14299v1 Announce Type: cross  Abstract: A deck-building agent selects cards long before it knows which enemies and rewards it will encounter. We describe SpireNet, a family of six character-specific policies trained by asynchronous reinforcement learning and deployed greedily in the original game engine. On build 0.114.0, six public checkpoints won 5,510 of 6,000 ordinary solo Ascension-10 games on standard development panels. Each character played 1,000 runs. Because several characters share seeds, the panels contain 2,400 distinct seed strings. A bootstrap preserving that overlap gives a 95% interval of 91.07-92.58% around the 91.83% equal-character win rate. The endpoints also reveal a gap between practicing and acquiring a strategy. A Silent specialist gained 6.8 percentage points (pp) when given a Shiv deck in combat and 0.9 pp over its parent from natural starts. With the released Silent weights frozen, moderate external steering raised the share of end decks meeting a
    
[^154]: 学习在混凝土点云中查找打印层

    Learning to find printed layers in concrete point clouds

    [https://arxiv.org/abs/2612.14293](https://arxiv.org/abs/2612.14293)

    本文利用人工高度记录训练机器学习模型，从混凝土3D打印的运动恢复结构点云中自动识别打印层边界，将边界平均绝对误差降低31.8%，为逐层自动化质量检测奠定了基础。

    

    3D混凝土打印在建筑领域更广泛的应用，要求在逐层制造过程中进行系统化的质量评估。需要对各个单独的层进行测量以评估几何一致性并跟踪打印过程中的变化，这使得边界识别成为自动化检测的基本要求。我们从已有的人工高度记录以及对齐的运动恢复结构（SfM）点云的形状轮廓中学习水平边界。该数据档案包含来自26个试件的96次扫描，其中70次多层扫描中共有141个内部边界。在已知层数的前提下，Extra-Trees（极端随机树）相比平均训练位置将边界平均绝对误差（MAE）降低了31.8%（从0.689降至0.470原始坐标单位），在26个留出试件中的23个上取得了改进。在人工外部边界范围内评估，Dice一致性达到95.42%，而对比方法为93.47%。模型排名会随未见过的形状和更高的层数而变化；更小的边界误差并不总能带来厚度测量精度的提升。

    arXiv:2612.14293v1 Announce Type: cross  Abstract: Wider adoption of 3D concrete printing in construction calls for systematic quality assessment throughout layer-by-layer fabrication. Measurements of individual layers are needed to assess geometric consistency and track changes during printing, making boundary identification a basic requirement for automated inspection. We learn horizontal boundaries from existing manual height records and shape profiles of aligned structure-from-motion point clouds. The archive contains 96 scans from 26 specimens, with 141 internal boundaries in 70 multi-layer scans. Given a known layer count, Extra-Trees reduces boundary MAE by 31.8% against mean training positions (0.689 to 0.470 original coordinate units), improving on 23 of 26 held-out specimens. Dice agreement is 95.42% versus 93.47%, evaluated within manual outer limits. Model rankings change with unseen shapes and higher layer counts; smaller boundary errors do not always improve thickness mea
    
[^155]: 基于时间序列基础模型的非平稳多臂老虎机算法

    Non-Stationary Multi-Armed Bandit Algorithms with Time Series Foundation Models

    [https://arxiv.org/abs/2612.14283](https://arxiv.org/abs/2612.14283)

    本文提出利用预训练时间序列基础模型预测各臂的下一步奖励，并结合简单的 epsilon-greedy 决策规则，从而在无需环境特定超参数的前提下，实现跨多种非平稳老虎机环境的稳健决策。

    

    非平稳老虎机算法通常需要一些编码环境变化结构或变化速率的超参数，而其实际性能往往对这些超参数的选择高度敏感。设置这类超参数通常需要充足的历史数据或对环境的先验知识，而这二者在实践中往往难以获得。我们研究了预训练的时间序列基础模型能否在无需环境特定超参数的情况下，在多样化的非平稳老虎机环境中实现稳健的决策。一个核心挑战在于，时间序列基础模型通常是在完整时间序列上训练的，而老虎机策略必须在部分且依赖于动作的反馈下选择动作以最大化累积奖励。我们使用预训练的时间序列基础模型来预测每个臂的下一步奖励，并基于这些预测采用简单的 epsilon-greedy 决策规则进行行动。在……（原文摘要在此处被截断）

    arXiv:2612.14283v1 Announce Type: new  Abstract: Non-stationary bandit algorithms commonly require hyperparameters that encode the structure or rate of environmental change, and their empirical performance can be highly sensitive to these choices. Setting such hyperparameters typically requires either sufficient historical data or prior knowledge of the environment, both of which are often unavailable in practice. We investigate whether pretrained time series foundation models can enable robust decision-making across diverse non-stationary bandit environments without environment-specific hyperparameters. A central challenge is that time series foundation models are generally trained with complete time series, whereas bandit policies must select actions to maximize cumulative reward under partial, action-dependent feedback. We use pretrained time series foundation models to forecast each arm's next-step reward and act on the forecasts with a simple epsilon-greedy decision rule. Across e
    
[^156]: ReaDMi：面向大语言模型后训练的任务感知推理数据配比优化

    ReaDMi: Task-Aware Optimization of Reasoning Data Mixtures for Large Language Model Post-Training

    [https://arxiv.org/abs/2612.14277](https://arxiv.org/abs/2612.14277)

    该论文提出ReaDMi，一种任务感知的推理数据配比优化方法，通过因式分解参数化处理多属性组合空间，结合200余次代理后训练实验与回归器引导搜索，找到面向目标任务在领域、推理轨迹长度等属性上的最优推理数据配比。

    

    尽管在推理数据上进行后训练已成为提升大语言模型任务解决能力的标准方法，但对于给定的目标任务而言，什么样的推理数据配比才是合适的，仍不明确。以往关于数据配比优化的研究大多集中在预训练阶段，而针对后训练的推理数据优化仍然探索不足。在本工作中，我们提出了ReaDMi，一种推理数据配比优化方法，它针对推理数据的多个属性（如领域和推理轨迹长度）进行以任务为条件的配比优化。我们引入了一种数据配比的因式分解参数化方法，使得多属性组合的设计空间变得易于处理。我们采样了大量候选配比，开展了200多次代理后训练实验，拟合回归器，并进行基于回归器引导的搜索以确定最优配比。以OpenThoughts-3作为源数据集，我们发现……（原文摘要在此处截断）

    arXiv:2612.14277v1 Announce Type: new  Abstract: Although post-training on reasoning data has become a standard approach for improving the task-solving ability of large language models, it remains unclear what constitutes the right reasoning data mixture for a given target task. Prior work on data-mixture optimization has largely focused on pretraining, while optimizing reasoning data for post-training remains underexplored. In this work, we propose ReaDMi, a reasoning data mixture optimization approach that performs task-conditioned mixture-optimization over multiple attributes of reasoning data, such as domain and reasoning-trace length. We introduce a factorized parametrization of data mixtures that makes the multi-attribute combinatorial design space tractable. We sample a large set of candidate mixtures, conduct 200+ proxy post-training runs, fit a regressor, and perform regressor-informed search to identify the optimal mixture. Using OpenThoughts-3 as the source dataset, we find 
    
[^157]: TACT：通过调节生成噪声实现灵巧手的触觉自适应控制

    TACT: Tactile Adaptive Control by Tuning Generative Noise for Dexterous Hands

    [https://arxiv.org/abs/2612.14276](https://arxiv.org/abs/2612.14276)

    提出TACT方法，通过沿固定力轴调节流匹配策略的初始生成噪声，实现对灵巧手抓握力的自适应控制，使机器人能依据触觉反馈应对演示之外的负载、摩擦和物体脆弱性变化。

    

    灵巧手可以让机器人像人类一样处理日常物品。为实现这一目标，流匹配策略正被越来越多地用于从多样化演示中模仿灵巧技能。然而，当物体的负载、摩擦或脆弱性发生超出演示范围的变化时，即使带有触觉输入的策略也往往无法调整其抓握力度，因为仅靠模仿无法应对此类变化。本文提出了TACT，它通过调节流匹配策略的初始噪声来自适应地控制其抓握力度。在训练过程中，每个演示都与一个初始噪声配对，该噪声沿一个固定力轴的分量随其抓握力度的增大而增大。我们证明，对于经过最优训练的策略，该分量的每个取值都对应演示抓握力度的一个固定分位数，因此沿该轴移动噪声即可改变手抓握的牢固程度。在执行过程中，TACT沿该轴将噪声向抓握（力度目标方向）移动。

    arXiv:2612.14276v1 Announce Type: cross  Abstract: Dexterous hands could let robots handle everyday objects as humans do. Toward this goal, flow-matching policies are increasingly used to imitate dexterous skills from diverse demonstrations. However, when the load, friction, or fragility of an object changes beyond the demonstrations, even policies with tactile input often fail to adapt their grip force, since imitation alone cannot handle such changes. This paper introduces TACT, which adaptively controls the grip force of a flow-matching policy by tuning its initial noise. During training, each demonstration is paired with an initial noise whose component along a fixed force axis increases with its grip force. For an optimally trained policy, we prove that each value of this component commands a fixed quantile of the demonstrated grip forces, so moving the noise along this axis changes how firmly the hand grasps. During execution, TACT moves the noise along this axis toward the grip 
    
[^158]: 超越共享度量：面向蛋白质-配体亲和力排序的靶标感知度量学习

    Beyond Shared Metrics: Learning Target-Aware Metrics for Protein-Ligand Affinity Ranking

    [https://arxiv.org/abs/2612.14272](https://arxiv.org/abs/2612.14272)

    该论文从理论上证明了单一共享度量无法同时满足异质化的蛋白质靶标排序偏好，并提出DrugLens框架，在保留共享洛伦兹表示空间的基础上通过靶标条件化适配学习轻量级靶标感知度量，实现了最先进的亲和力排序性能。

    

    蛋白质-配体亲和力排序是药物发现中的一项基础任务，其目标是对候选分子按照其与给定靶标的相对结合亲和力进行优先级排序。近期的蛋白质-配体检索模型在表示学习方面取得了显著改进，然而它们都依赖于跨所有蛋白质靶标使用共享评分度量的假设。这一假设忽略了不同靶标在区分配体差异时所依据的异质性标准。我们从理论上证明，随着靶标特异的排序偏好日益异质化，不存在任何单一共享度量能够同时满足所有蛋白质靶标的需求。受这一洞察启发，我们提出了DrugLens，一个靶标感知的评分框架，它在保留共享洛伦兹表示空间的同时，通过靶标条件化适配来学习轻量级的靶标感知度量。大量实验表明，DrugLens在亲和力排序任务上取得了最先进的性能。

    arXiv:2612.14272v1 Announce Type: new  Abstract: Protein--ligand affinity ranking is a fundamental task in drug discovery, where candidate molecules are prioritized according to their relative binding affinity for a given target. Recent protein--ligand retrieval models have substantially improved representation learning, yet they all rely on a shared scoring metric across protein targets. This assumption overlooks the heterogeneous criteria by which different targets distinguish ligand variations. We show theoretically that, as target-specific ranking preferences become increasingly heterogeneous, no single shared metric can simultaneously satisfy all protein targets. Motivated by this insight, we propose DrugLens, a target-aware scoring framework that preserves a shared Lorentz representation space while learning lightweight target-aware metrics through target-conditioned adaptation. Extensive experiments demonstrate that DrugLens establishes state-of-the-art performance on affinity-r
    
[^159]: 具有可学习激活函数的自编码器在非线性流形上实现最优重构

    Autoencoders with Learnable Activation Achieve Optimal Reconstruction on Nonlinear Manifolds

    [https://arxiv.org/abs/2612.14268](https://arxiv.org/abs/2612.14268)

    本文证明了采用两层神经网络作为可学习激活函数的瓶颈自编码器，通过分层训练可以从样本中学习非线性结构，在多项式曲线和球面等非线性流形数据上达到贝叶斯最优的去噪与重构性能。

    

    自编码器是非线性表示学习的基础框架，然而严格的分析往往表明，采用固定激活函数的浅层架构仍然强烈地表现出类PCA（主成分分析）的特性。我们研究确定性的瓶颈自编码器能否从样本中学习所需的非线性，并在低秩非线性数据上实现贝叶斯最优去噪。我们考虑对由高斯潜变量生成的多项式曲线以及嵌入在低维线性子空间中的球面进行去噪，并分析形如 $f_{B,\theta}(x)=B^\top g_{\theta}(B x)$ 的自编码器，其中潜变量链接函数 $g_{\theta}$ 是一个充当可学习激活函数族的两层神经网络。对于这两种模型，我们建立了相对于环境贝叶斯去噪器的高概率超额风险界。这是通过一种分层训练过程实现的：编码器仅需一次梯度步长即可近似恢复信号子空间，随后进行随机特征……

    arXiv:2612.14268v1 Announce Type: cross  Abstract: Autoencoders serve as a foundational framework for nonlinear representation learning, yet rigorous analyses often show that shallow architectures with fixed activations remain strongly PCA-like. We study whether a deterministic bottleneck autoencoder can instead learn the required nonlinearity from samples and achieve Bayes-optimal denoising on low-rank nonlinear data. We consider denoising on a polynomial curve generated by a Gaussian latent variable and on a sphere, both embedded in low-dimensional linear subspaces, analyzing an autoencoder $f_{B,\theta}(x)=B^\top g_{\theta}(B x)$ whose latent link $g_{\theta}$ is a two-layer neural network acting as a learnable activation family. For both models, we establish high-probability excess-risk bounds relative to the ambient Bayes denoiser. This is achieved via a layer-wise training procedure: a single encoder gradient step approximately recovers the signal subspace, followed by random-fea
    
[^160]: X-PEC：可解释且可执行的成对嵌入比较方法

    X-PEC: eXplainable & eXecutable Pairwise Embedding Comparison

    [https://arxiv.org/abs/2612.14257](https://arxiv.org/abs/2612.14257)

    X-PEC 提出了一个图-谱框架，通过比较成对实例近邻图的归一化拉普拉斯矩阵并以 Ky-Fan 散度聚合谱方向差异，统一实现了表示空间失配的检测、定位与对齐，且能给出可解释的谱归因分数来精确定位错位区域。

    

    评估两个表示空间是否在结构上一致，对多语言检索、聚类和数据审计至关重要。余弦相似度、CCA 和 CKA 等传统度量方法只能概括成对对应关系或全局依赖性，却无法检验两个空间是否保持了局部邻域拓扑结构，使得局部性或分散性的错位可以隐藏在较高的聚合分数之后。我们提出了 X-PEC（可解释且可执行的成对嵌入比较），这是一个统一失配检测、定位与对齐的图-谱框架。X-PEC 在成对实例上构建 q 近邻图并比较其归一化拉普拉斯矩阵，通过 Ky-Fan 散度聚合多个谱方向，以捕捉分散在语义区域各处的结构性不一致。此外，拉普拉斯差的主特征方向可产生谱归因分数，用于定位损坏的（原文在此处截断）。

    arXiv:2612.14257v1 Announce Type: new  Abstract: Assessing whether two representation spaces are structurally consistent is critical for multilingual retrieval, clustering, and data auditing. Conventional measures such as cosine similarity, CCA, and CKA summarize pairwise correspondence or global dependence but do not test whether two spaces preserve local neighborhood topology, allowing localized or distributed misalignment to hide behind strong aggregate scores. We introduce X-PEC (eXplainable and eXecutable Pairwise Embedding Comparison), a graph-spectral framework that unifies mismatch detection, localization, and alignment. X-PEC constructs q-nearest neighbor graphs over paired instances and compares their normalized Laplacians, aggregating multiple spectral directions via a Ky-Fan discrepancy to capture structural disagreement dispersed across semantic regions. Further, the leading eigendirections of the Laplacian difference yield spectral attribution scores that localize corrupt
    
[^161]: 平均遗忘掩盖个体泄露：面向语言模型的风险敏感约束遗忘

    Average Forgetting Hides Individual Leaks: Risk-Sensitive Constrained Unlearning for Language Models

    [https://arxiv.org/abs/2612.14254](https://arxiv.org/abs/2612.14254)

    提出风险敏感遗忘（RSU）框架，通过SmoothMax或CVaR对每条数据的泄露风险施加显式预算约束，揭示了并解决了传统平均遗忘优化掩盖个体数据泄露的问题。

    

    面向语言模型的机器遗忘通常优化平均遗忘损失，然而单个数据条目可能仍然高度可被提取。在合成企业机密数据和TOFU基准测试上，我们证明：经NPO、GradDiff以及近期分布鲁棒方法遗忘后的模型，其平均遗忘负对数似然可以高于重新训练的参考模型，但在随机解码下仍会泄露个别数据条目。我们提出风险敏感遗忘（RSU），这是一个无需参考模型的框架，它在聚合的逐条目泄露风险代理指标上施加显式预算约束，并在此约束下最小化保留损失，采用SmoothMax或条件风险价值（CVaR）作为聚合方式。RSU结合了不可能性原始变换、有界阻尼对偶上升以及细粒度多跨度风险代理，以缓解梯度饱和、乘数累积失控和代理指标被绕过等问题。实验覆盖三个领域和两个模型家族（Llama-3.2-1B-Instruct和OLMo-1B……）

    arXiv:2612.14254v1 Announce Type: cross  Abstract: Machine unlearning for language models typically optimizes average forgetting losses, yet individual items may remain highly extractable. Across synthetic corporate secrets and the TOFU benchmark, we show that models unlearned by NPO, GradDiff, and recent distributionally robust methods can exhibit mean forget negative log-likelihood above that of a retrained reference while still disclosing individual items under stochastic decoding.   We propose Risk-Sensitive Unlearning (RSU), a reference-free framework that minimizes retain loss subject to an explicit budget on aggregated per-item disclosure-risk proxies using SmoothMax or Conditional Value-at-Risk (CVaR). RSU combines an unlikelihood primal transform, bounded damped dual ascent, and fine-grained multi-span risk proxies to mitigate gradient saturation, multiplier windup, and proxy bypasses.   Experiments across three domains and two model families (Llama-3.2-1B-Instruct and OLMo-1B
    
[^162]: 方差感知序列策略优化

    Variance-Aware Sequence Policy Optimization

    [https://arxiv.org/abs/2612.14253](https://arxiv.org/abs/2612.14253)

    该论文提出VA-SPO动态强化学习框架，利用策略比率方差作为实时置信度监控器，以方差感知的非对称动态裁剪机制取代静态裁剪约束，解决了现有算法忽视任务难度差异的“静态困境”，从而在复杂任务上保留更多探索、在简单任务上抑制噪声更新。

    

    通过强化学习激发视觉语言模型（VLM）的复杂视觉推理能力极具挑战性，原因在于多模态提示存在极端的异质性。现有的策略优化算法（如DAPO和GSPO）从根本上依赖静态机制来约束策略更新。我们将此识别为一个关键的“静态困境”：对所有提示应用完全相同的裁剪范围，完全忽略了任务难度的剧烈变化。因此，这种僵化的边界会截断复杂任务上宝贵的探索，同时又无法抑制较简单任务上的噪声更新。为解决这一问题，我们提出了方差感知序列策略优化（VA-SPO），这是一个动态强化学习框架，用方差感知的非对称裁剪机制取代了僵化的约束。VA-SPO利用策略比率方差（σ_r）作为实时置信度监控器，动态扩展正优势样本的上裁剪边界……（摘要原文在此处截断）

    arXiv:2612.14253v1 Announce Type: cross  Abstract: Eliciting complex visual reasoning capabilities in VLMs via Reinforcement Learning is uniquely challenging due to the extreme heterogeneity of multimodal prompts. Existing policy optimization algorithms such as DAPO and GSPO fundamentally rely on static mechanisms to constrain policy updates. We identify this as a critical \textit{Static Dilemma}: applying the exact same clipping range across all prompts completely ignores the drastic variations in task difficulty. Consequently, this rigid boundary truncates valuable exploration on complex tasks, while failing to suppress noisy updates on simpler ones. To address this, we propose Variance-Aware Sequence Policy Optimization (VA-SPO), a dynamic RL framework that replaces rigid constraints with a variance-aware, asymmetric clipping mechanism. Utilizing Policy Ratio Variance ($\sigma_r$) as a real-time confidence monitor, VA-SPO dynamically expands the upper clipping bound for positive adv
    
[^163]: SCALE：基于局部展开的尺寸条件化数据Shapley近似方法

    SCALE: Size-Conditioned Approximation of Data Shapley via Local Expansions

    [https://arxiv.org/abs/2612.14248](https://arxiv.org/abs/2612.14248)

    SCALE方法通过在不同联盟规模处构建共享参考模型并利用一阶和二阶局部展开，无需联盟采样或逐联盟重新训练，即可高效获得解析式的数据Shapley估计值。

    

    数据Shapley为数据估值提供了一个具有原则性的框架，但直接计算的代价极高，因为它需要在指数级数量的子集上重新训练模型。现有的基于联盟采样或影响近似的方法往往计算成本高昂，或产生不准确的估计值。在本文中，我们提出了SCALE（基于局部展开的尺寸条件化数据Shapley近似），该方法在连续的训练权重空间中，针对不同联盟规模构建共享参考模型，并应用一阶和二阶局部展开来近似联盟效用或边际贡献。通过利用这些近似的多项式结构以及已知的规模内包含概率，SCALE无需联盟采样或逐联盟重新训练，即可获得解析式的数据Shapley估计。在七个分类基准数据集上……（摘要截断）

    arXiv:2612.14248v1 Announce Type: new  Abstract: Data Shapley offers a principled framework for data valuation, but direct computation is prohibitive because it requires retraining models on an exponential number of subsets. Existing methods based on coalition sampling or influence approximations often remain computationally expensive or yield inaccurate estimates. In this paper, we propose \textsc{SCALE} (\textbf{S}ize-\textbf{C}onditioned \textbf{A}pproximation of Data Shapley via \textbf{L}ocal \textbf{E}xpansions), which constructs shared reference models at different coalition sizes in a continuous training-weight space and applies first- and second-order local expansions to approximate coalition utilities or marginal contributions. By exploiting the polynomial structure of these approximations and known within-size inclusion probabilities, \textsc{SCALE} obtains analytical Data Shapley estimates without coalition sampling or per-coalition retraining. Across seven classification b
    
[^164]: Knack：面向固定选项与排序任务的样本高效在岗学习

    Knack: Sample-Efficient On-the-Job Learning for Fixed-Option and Ranking Tasks

    [https://arxiv.org/abs/2612.14239](https://arxiv.org/abs/2612.14239)

    Knack 是一个 0.8B 的小模型，能够在无人标注的情况下边服务边在线学习，在 19 个语言基准上以 0.675 的平均得分超越其 27B 教师模型，同时速度快 69 倍。

    

    小型语言模型很少在生产决策中实际应用，因为在不进行微调的情况下它们落后于大型模型。然而，参数量主要限制的是知识容量，而单次推理深度限制的是多步推理能力。对于分类、标注和重排序这类任务，0.8B 模型的预训练特征已经足够，只需补充监督信号。我们提出 Knack（基于 Qwen3.5-0.8B），它能够在服务输入的同时进行在线学习，无需人工标注。System 1 从冻结的第 7 层存储库中检索 50 个候选，通过上下文化器进行对齐，并在一次前向传播中完成对全部 50 个候选的排序；同时，一个异步教师模型为具有分布偏移感知的输入子集进行标注，用于前向 KL 学生模型训练以及列表式检索头的重新拟合。在 19 个语言基准测试中，Knack 平均得分 0.675，超过了其 27B 教师模型（0.664）和 GLM-5.3-Flash（0.664），吞吐量达到每 GPU 196 docs/s（快 69 倍）。前 200 个查询即能弥合 63% 的教师差距，比 OCaTS 和 Cache & Distil 高出 +0.099 至 +0.131。在 14 个重排序（摘要原文在此处截断）……

    arXiv:2612.14239v1 Announce Type: new  Abstract: Small language models rarely run production decisions because they trail large models without fine-tuning. Yet parameter count mainly limits knowledge and single-pass depth limits multi-step reasoning. For classification, tagging and reranking, a 0.8B model's pretrained features already suffice and need only supervision. We present Knack (Qwen3.5-0.8B), which learns online while serving inputs with no human labels. System 1 fetches 50 candidates from a frozen layer-7 bank, aligns them via a contextualizer, and ranks all 50 in one pass, while an asynchronous teacher labels a shift-aware subset of inputs for forward-KL student training and listwise fetch head refitting. Across 19 language benchmarks, Knack averages .675, topping its 27B teacher (.664) and GLM-5.3-Flash (.664) at 196 docs/s per GPU ($69\times$ faster). The first 200 queries close .63 of the teacher gap, beating OCaTS and Cache & Distil by +.099 to +.131. Unchanged on 14 rer
    
[^165]: 层次化排序聚合：保形预测的统一框架

    Hierarchical Rank Aggregation: A Unified Framework for Conformal Prediction

    [https://arxiv.org/abs/2612.14238](https://arxiv.org/abs/2612.14238)

    提出层次化排序聚合（HRA）框架，通过逐层排序共识构建多元保形预测集，在实现包络保真性与局部序数稳定性的同时，生成解耦且几何透明的超矩形预测区域，并避免覆盖零密度区域。

    

    我们提出了层次化排序聚合（HRA），这是一个基于排序的多元保形预测框架。经典的基于分数的方法将多维结构压缩为标量摘要，这会扭曲几何结构、降低维度适应性，并可能导致覆盖零密度区域。HRA 则通过逐层的排序共识来构建有效的预测集，它在连续的坐标层级上应用局部化差异算子，将序数排序的无分布鲁棒性与度量评估的几何清晰性相结合。在理论上，HRA 实现了包络保真性与局部序数稳定性，从而规避了阿罗不可能定理在样本增强条件下所蕴含的排序波动性。由此得到的预测区域是解耦的、几何上透明的超矩形。此外，无论使用何种差异度量，这种层次化设计都能防止预测区域过度扩张到零密度空域。

    arXiv:2612.14238v1 Announce Type: cross  Abstract: We propose Hierarchical Rank Aggregation (HRA), a rank-based framework for multivariate conformal prediction. Classical score-based methods compress multidimensional structure into scalar summaries. This distorts geometry, reduces dimensional adaptivity, and risks covering zero-density regions. HRA instead builds valid prediction sets through layer-wise rank consensus. It applies localized discrepancy operators across sequential coordinate tiers, combining the distribution-free robustness of ordinal ranking with the geometric clarity of metric evaluations. Theoretically, HRA achieves envelope fidelity and local ordinal stability. This circumvents the rank volatility implied by Arrow's Impossibility Theorem under sample augmentation. The resulting prediction regions are decoupled, geometrically transparent hyper-rectangles. Moreover, the hierarchical design prevents over-expansion into empty domains, regardless of the discrepancy metric
    
[^166]: 多少次失败才能让问题变难？采样感知的失败过滤式基准构建

    How Many Failures Make a Problem Hard? Sampling-Aware Filter-by-Failure Benchmark Construction

    [https://arxiv.org/abs/2612.14233](https://arxiv.org/abs/2612.14233)

    该论文提出“残余准确率”指标来量化失败过滤式基准构建的有效性，发现单次失败过滤远不足以筛出真正的难题，并证明n次失败后的残余准确率等于pass@k曲线的离散风险率，从而可用无偏pass@k估计之比或零膨胀Beta-binomial拟合来无公式地预测所需失败采样次数。

    

    构建困难基准的一种常见做法是只保留参考模型失败的问题。当模型通过采样生成答案时，单次失败只是弱证据：在四个开放权重模型和最多2,400道整数答案数学问题上，在大多数失败源于截断的4k-8k token预算下，参考模型在保留题目集合上用新尝试测得的准确率（我们称之为“残余准确率”）在混合题池上仍达15-24%（某一模型在MATH-500上单独为34%），而四次失败尝试后残余准确率降至4-5%（10%）。在低于评估token预算的条件下进行过滤会提高残余准确率：在4k token预算下经历一次失败尝试后，两个思考型模型在8k token下的得分达41-45%。在n次失败尝试之后，残余准确率就是pass@k曲线的离散风险率，因此可以通过无偏pass@k估计值之比或零膨胀Beta-binomial（ZIBB）拟合来估计；在来自新随机种子的新尝试上（三个模型），无公式估计值与实测值的误差在0.006以内。

    arXiv:2612.14233v1 Announce Type: cross  Abstract: A common way to build a hard benchmark is to keep only problems a reference model fails. When the model samples its answers, one failure is weak evidence: on four open-weight models and up to 2,400 integer-key math problems, at 4k-8k token budgets where most failures are truncations, the reference model's accuracy on the kept set with fresh attempts, which we call the residual accuracy, is still 15-24% on mixed pools (34% for one model on MATH-500 alone), and four failed attempts leave 4-5% (10%). Filtering below the evaluation token budget raises it: after one failed attempt at 4k tokens, the two thinking models score 41-45% at 8k. After $n$ failed attempts the residual accuracy is the discrete hazard of the pass@$k$ curve, so it can be estimated by a ratio of unbiased pass@$k$ estimates or a zero-inflated Beta-binomial (ZIBB) fit; on fresh attempts from a new seed (three models) the formula-free estimates are within 0.006 of the meas
    
[^167]: 智能体能力作为资源：面向可行性的神经拍卖机制用于智能体互联网中的能力感知任务分配

    Agent Capability as a Resource: Feasibility-Oriented Neural Auction for Capability-aware Task Allocation in the Internet of Agents

    [https://arxiv.org/abs/2612.14229](https://arxiv.org/abs/2612.14229)

    该论文提出将智能体的感知、推理和执行能力视为一种资源，构建资源-能力感知的任务分配框架，并通过面向可行性的神经拍卖机制协调智能体互联网中异构智能体间的任务分配竞争。

    

    智能体互联网使异构自主智能体能够通过有线/无线连接进行协作并执行分布式任务。与传统的资源编排不同，IoA中的任务执行既依赖于无线通信与计算资源，也依赖于智能体特有的感知、推理和执行能力。因此，我们为异构IoA网络提出了一种新的资源-能力感知任务分配框架。我们通过资源-能力画像联合刻画智能体的物理资源与能力，并相应地对任务需求进行建模，以确定成对的资源-能力可行性。随后，我们将分配问题表述为单位需求拍卖，并开发了一种面向可行性的神经拍卖机制，该机制协调请求任务执行的需求智能体之间对供给智能体所提供的有限资源与能力的竞争。

    arXiv:2612.14229v1 Announce Type: cross  Abstract: The Internet of Agents (IoA) enables heterogeneous autonomous agents to collaborate and execute distributed tasks through wired/wireless connectivity. Unlike conventional resource orchestration, task execution in IoA depends on both wireless communication and computing resources and agent-specific perception, reasoning, and execution capabilities. Therefore, we propose a new resource-capability-aware task allocation framework for heterogeneous IoA networks. We jointly characterize the physical resources and capabilities of agents through resource-capability profiles and model task requirements accordingly to determine pairwise resource-capability feasibility. We then formulate the allocation problem as a unit-demand auction and develop a feasibility-oriented neural auction mechanism, which coordinates competition among demand agents requesting task execution for the limited resources and capabilities offered by supply agents. The propo
    
[^168]: 无偏置架构真的没有代价吗？

    Is Bias-Free Architecture Really Free?

    [https://arxiv.org/abs/2612.14224](https://arxiv.org/abs/2612.14224)

    本文揭示了现代语言模型中的“无偏置”架构实际上通过隐式的跨词元共享激活向量和抬高方差来替代显式偏置的阈值与位置功能，这种机制在预训练中无副作用，但在部署阶段的多词元池化中会被破坏，从而影响检索的排序效果。

    

    现代语言模型省去了加性线性偏置，在不减去均值的情况下重新缩放词元范数，并通过坐标旋转来编码词元位置。尽管下一个词元预测的困惑度保持不变使得显式偏置看起来是多余的，我们证明了固定原点的模块通过维持一个跨词元共享的激活向量以及在携带偏移的坐标上抬高方差，来满足阈值和位置约束。在预训练期间，这个共享向量提供门控阈值、旋转位置编码的载体以及一元组读取先验，而不损害下一个词元的损失，同时Softmax在固定的未旋转集合（如Softmax路由器）上抵消均匀的候选偏移。在部署时，多词元池化会通过两种截然不同的几何效应打破这种抵消：减去语料库均值消除了池化段落之间的角度锥坍缩，而均衡各通道的标准差则决定了点积检索的排序结果。

    arXiv:2612.14224v1 Announce Type: new  Abstract: Modern language models omit additive linear biases, rescale token norms without subtracting means, and encode token positions through coordinate rotations. Although unchanged next-token perplexity makes explicit biases appear redundant, we show that origin-fixing blocks satisfy threshold and positional constraints by maintaining a shared cross-token activation vector alongside elevated variance on offset-carrying coordinates. During pretraining, this shared vector supplies gate thresholds, rotary positional carriers, and unigram readout priors without harming next-token loss, while Softmax cancels uniform candidate shifts over a fixed unrotated set such as Softmax routers. At deployment, multi-token pooling breaks this cancellation through two distinct geometric effects: subtracting the corpus mean eliminates angular cone collapse across pooled passages, whereas equalizing channel standard deviations governs dot-product retrieval ranking
    
[^169]: TIPBO：基于TabPFN信息先验的高维贝叶斯优化

    TIPBO: TabPFN-Informed Priors for High-Dimensional Bayesian Optimization

    [https://arxiv.org/abs/2612.14220](https://arxiv.org/abs/2612.14220)

    该论文提出TIPBO，利用TabPFN构建信息先验以提升高维贝叶斯优化性能，并揭示现有HDBO基准的几何偏差会使方法比较失真，重评估显示标准GPBO仍具高度竞争力。

    

    贝叶斯优化长期以来受困于维数灾难：在高维空间中，有限的评估难以有效约束代理模型，导致性能在很大程度上依赖于结构性假设。近年的高维贝叶斯优化（HDBO）方法通过嵌入、子空间、学习型代理模型等约束引入此类结构，并常常报告其相对标准高斯过程贝叶斯优化（GPBO）的优势。我们指出，这些比较可能被基准测试的几何特性所混淆：许多HDBO常用的解析基准将最优点置于原点，或其最优点的坐标值完全相同，这有利于那些候选点生成几何恰好与这些结构契合的优化器。为此，我们在50个平移加权解析任务和20个真实世界高维任务上，采用元调优、10个随机种子的协议对代表性HDBO方法进行了重新评估。这一重新评估表明，标准GPBO仍可保持高度竞争力。

    arXiv:2612.14220v1 Announce Type: cross  Abstract: Bayesian optimization has long struggled with the curse of dimensionality: in high-dimensional spaces, limited evaluations weakly constrain surrogate models and make performance depend heavily on structural assumptions. Recent high-dimensional BO (HDBO) methods introduce such structure through embeddings, subspaces, learned surrogates, and other restrictions, often reporting gains over standard Gaussian-process BO (GPBO). We show that these comparisons can be confounded by benchmark geometry: many analytic benchmarks commonly used in HDBO place the optimum at the origin or have optima with identical coordinate values, favoring optimizers whose candidate-generation geometry aligns with these structures. We therefore re-evaluate representative HDBO methods under a meta-tuned, 10-seed protocol on 50 shifted-weighted analytic tasks and 20 real-world high-dimensional tasks. This reassessment shows that standard GPBO can remain highly compet
    
[^170]: TESS：面向高性能大语言模型推理的模板增强投机采样

    TESS: Template-Enhanced Speculative Sampling for High-Performance LLM Inference

    [https://arxiv.org/abs/2612.14213](https://arxiv.org/abs/2612.14213)

    TESS利用金融、医学等领域输出中固定模板部分作为草稿token进行投机采样，无需额外训练或内存开销即可加速大语言模型推理，并支持用户自定义建议token。

    

    大语言模型的自回归解码过程导致高昂的成本和缓慢的推理速度。投机采样是加速这类模型的常用方法，但当前许多方法需要训练一个单独的草稿模型并占用额外的GPU内存。这些要求使得在许多特定行业中难以快速部署模型。本文提出了TESS（模板增强投机采样），一种无需任何额外训练或内存开销即可加速推理的方法。我们观察到，在金融、医学等许多领域中，输出的很大部分是固定的，并遵循特定的模板。TESS将这些固定部分用作草稿token，并通过与目标模型的单次前向传播对其进行验证。此外，其基于匹配的设计自然地为用户提供了定义自定义建议token的灵活性，将加速范围扩展到部分可预测的输出。我们实现了……

    arXiv:2612.14213v1 Announce Type: cross  Abstract: The autoregressive decoding process of large language models leads to high costs and slow inference speeds. Speculative sampling is a common way to speed up these models, but many current methods require training a separate draft model and using extra GPU memory. These requirements make it hard to quickly deploy models in many specific industries.   In this paper, we propose TESS (Template-Enhanced Speculative Sampling), an approach that speeds up inference without any extra training or memory overhead. We observed that in many fields, such as finance and medicine, a large portion of the output is fixed and follows a specific template. TESS uses these fixed sections as draft tokens and verifies them in a single forward pass with the target model. Additionally, its matching-based design naturally provides users with the flexibility to define custom suggested tokens, extending acceleration to partially predictable outputs. We implemented
    
[^171]: HeteroMix：面向异构多变量时间序列预测的主导性感知时频融合方法

    HeteroMix: Dominance-Aware Time-Frequency Fusion for Heterogeneous Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.14203](https://arxiv.org/abs/2612.14203)

    HeteroMix 提出了一种主导性感知的时频融合框架，利用基于自相关、频谱峰值集中度和熵的门控机制动态混合并行的时域与频域预测分支，并结合结构一致性损失，在异构多变量时间序列长时程预测上取得了领先的精度表现。

    

    在多变量时间序列预测中，不同通道可能遵循不同的模式，且同一通道内趋势与周期性行为之间的平衡也可能随时间发生变化。HeteroMix 通过并行的时域与频域预测分支来应对这种变化，而无需强加固定的加性分解。两个分支采用共享参数、各通道独立处理的方式运行。由自相关、频谱峰值集中度和熵导出的门控机制为每个通道和输入窗口分配混合权重。此外，结构一致性损失对跨周期变化和预测时域形状上的误差进行惩罚。研究者在七个长时程数据集、四个交通数据集以及受控合成序列上对该模型进行了评估。HeteroMix 在七个长时程数据集中的四个上取得了已报道的最低平均均方误差（MSE）和平均绝对误差（MAE）；在预测时域为 96 时，它在全部四个交通数据集上也取得了已报道的最低 MSE 和 MAE。

    arXiv:2612.14203v1 Announce Type: new  Abstract: In multivariate forecasting, channels may follow different patterns, and the balance between trend and periodic behavior may change over time within a channel. HeteroMix addresses this variation through parallel temporal and spectral forecasts without imposing a fixed additive decomposition. Both branches process channels independently with shared parameters. A gate derived from autocorrelation, spectral peak concentration, and entropy assigns a mixing weight to each channel and input window. A structural consistency loss penalizes errors in cross-period changes and forecast-horizon shape. We evaluate the model on seven long-horizon datasets, four traffic datasets, and controlled synthetic series. HeteroMix has the lowest reported average mean squared error (MSE) and mean absolute error (MAE) on four of the seven long-horizon datasets. At prediction horizon 96, it also has the lowest reported MSE and MAE on all four traffic datasets, alt
    
[^172]: 阿尔茨海默病队列上混合大语言模型因果发现管线的变异测试与无参考评估

    Metamorphic and Reference-Free Evaluation of a Hybrid LLM Causal Discovery Pipeline on Alzheimer's Cohorts

    [https://arxiv.org/abs/2612.14201](https://arxiv.org/abs/2612.14201)

    提出了一种无需参考图的混合大语言模型因果发现管线评估方法，通过统计变量对的未决定数量衡量大语言模型的参与空间，并用交换两个变量顺序的变异测试（交换测试）来暴露其错误答案，最后在两个真实的阿尔茨海默病队列上进行了验证。

    

    大语言模型（LLM）正越来越多地被单独或作为智能体用于因果发现。由于大语言模型的答案难以验证，一种混合管线将其建立在统计算法之上：该算法从数据中决定其所能决定的部分，而大语言模型则根据文献填补剩余的因果方向，且不会推翻数据给出的结论。标准指标只能对最终的图进行评分，无法揭示大语言模型是否有所贡献。只有当数据留下未确定的变量对、且大语言模型对其作出回答时，它才可能有所贡献。我们在无参考图的情况下对这两者进行统计。其答案是否正确则通过交换测试（swap test）来检验，这是一种变异测试，通过交换两个变量的顺序，能够暴露错误的答案，但无法确认正确的答案。我们报告每个F1值及其下界（即完全图的F1值），并以自助法区间报告增益。我们使用了两个真实的阿尔茨海默病队列。在ADNI数据集上，数据没有留下任何未确定的变量对，而文献几乎从不作出承诺（摘要在此处截断）。

    arXiv:2612.14201v1 Announce Type: cross  Abstract: LLMs are increasingly used for causal discovery, alone or as agents. Since an LLM's answer is hard to verify, a hybrid pipeline grounds it in a statistical algorithm. The algorithm decides from the data what it can, and the LLM fills in the remaining directions from the literature without overruling the data. Standard metrics score only the final graph and offer no insight into whether the LLM helped. The LLM can contribute only if the data leaves pairs undecided and it answers on them. We count both without a reference graph. Whether its answers are right is tested with the swap test, a metamorphic test that swaps the order of the two variables, which can expose an incorrect answer but not confirm a correct one. We report each F1 with its floor, the F1 of the complete graph, and gains with bootstrap intervals. We use two real Alzheimer's cohorts. On ADNI, the data leaves no pair undecided, and the literature almost never commits when 
    
[^173]: 遗憾、正则化与推断：在线实验设计中的三维权衡

    Regret, Regularization, and Inference: A Three-Dimensional Trade-off in Online Experimental Design

    [https://arxiv.org/abs/2612.14199](https://arxiv.org/abs/2612.14199)

    该论文首次刻画了带KL正则化的在线实验设计中遗憾、正则化强度与统计推断之间的三维权衡，通过鲁棒信息容量建立了策略对比估计误差的极小极大下界，并提出两种近乎达到该理论前沿的算法。

    

    我们研究了带KL正则化的在线实验设计问题，其中序贯决策需要在KL正则化遗憾最小化与策略对比的准确估计之间取得平衡。为了研究由此产生的遗憾、正则化强度与推断之间的三维权衡，我们构建了一个极小极大前沿，刻画了在给定KL正则化遗憾预算下可实现的最小策略对比估计误差。利用一个可计算的鲁棒信息容量，我们建立了该前沿的下界，并提出了两种算法——KL校准UCB（KL-Calibrated UCB）和离线KL校准UCB（Offline KL-Calibrated UCB），这两种算法在足够大的遗憾预算下达到了与下界几乎匹配的上界。

    arXiv:2612.14199v1 Announce Type: cross  Abstract: We study online experimental design with KL regularization, where sequential decisions need to balance KL-regularized regret minimization with accurate estimation of policy contrasts. To study the resulting three-dimensional trade-off among regret, regularization strength, and inference, we formulate a minimax frontier that characterizes the smallest achievable policy-contrast estimation error under a given KL-regularized regret budget. Using a computable robust information capacity, we establish a lower bound on this frontier and develop two algorithms, KL-Calibrated UCB and Offline KL-Calibrated UCB, that achieve nearly matching upper bounds for sufficiently large regret budgets.
    
[^174]: 在保持学生参与度的同时优化辅导型大语言模型的教学法

    Optimizing Tutor LLMs for Pedagogy While Maintaining Student Engagement

    [https://arxiv.org/abs/2612.14193](https://arxiv.org/abs/2612.14193)

    该论文提出让辅导大语言模型在强化学习训练中与一个模仿真实人类、可能随时失去兴趣并退出对话的用户模型互动，并通过参与度与教学相结合的奖励，使辅导模型在遵循良好教学法的同时有效维持学生参与度、避免过度泄露答案。

    

    面向教育的大语言模型被优化为遵循有效的教学法：它们为学生学习搭建脚手架，帮助学生评估并自我纠正自己的推理，而不直接给出答案。这类辅导模型通常通过对模拟学生进行监督学习和强化学习来训练，而模拟学生是一个助手型大语言模型。这种模拟学生总是热情高涨，每一轮都会作出回应，这与真实学生不同。因此，当学生变得不太配合时，当前的辅导模型往往过于频繁地泄露答案，难以保持学习者的参与度。为解决这一问题，我们采用强化学习，针对一个用户模型来训练辅导模型：该用户模型是一个被训练来模仿真实人类用户的大语言模型，而非乐于助手的助手。像真实学生一样，它可能随时失去兴趣并退出对话，因此辅导模型必须让它保持参与才能向其传授知识。我们使用两种奖励相结合的方式进行训练：一种用于保持参与度的奖励……

    arXiv:2612.14193v1 Announce Type: cross  Abstract: Large language models for education are optimized to follow effective pedagogy: they scaffold student learning and help students evaluate and self-correct their reasoning, without giving direct answers. These tutors are typically trained with supervised learning and reinforcement learning against a simulated student that is an assistant LLM. Such simulated students are always enthusiastic and respond at every turn, unlike real students. As a result, when a student becomes less cooperative, current tutors give away solutions too often and struggle to keep the learner engaged. To address this, we train tutors with reinforcement learning against a user model: an LLM trained to imitate human users, rather than being a helpful assistant. Like real students, it can lose interest and quit the conversation at any time, so the tutor must keep it engaged to teach it anything. We train using a combination of two rewards: an engagement reward to k
    
[^175]: 技能发现作为人工智能模型中一种新的超越模式

    Skill Discovery as a New Mode of Transcendence in AI models

    [https://arxiv.org/abs/2612.14182](https://arxiv.org/abs/2612.14182)

    该论文将“技能发现”形式化为AI超越性的一种新模式，提出了基于排序轨迹的可控检验框架，并证明模型可以在模仿、温度采样及测试时奖励反馈下发现真正新颖的技能，有时甚至能选出优于专家闭包内所有解的新方案。

    

    arXiv:2612.14182v1 公告类型：交叉 摘要：理解人工智能系统何时使用超出其训练来源所展示技能范围的新技能，是一个重要的研究问题。先前关于超越性的工作已研究了来自去噪、选择、泛化和组合的增益，而将技能发现留作一个悬而未决的问题。我们相对于专家行为的闭包对技能发现进行了形式化，并引入了一个基于排序轨迹的可控框架，在该框架中可以显式检验专家算法及其组合。利用这一框架，我们考察了模型在何种情况下能够通过单纯的模仿、温度采样以及测试时的外部奖励反馈来使用真正的新技能。技能发现确实偶有发生，包括在短序列上的模仿和采样过程中。在测试时给予奖励反馈的情况下，模型有时会选择出一个有效的新颖解，其表现优于专家闭包内的解。

    arXiv:2612.14182v1 Announce Type: cross  Abstract: Understanding when artificial intelligence systems use skills beyond those demonstrated by their training sources is an important research question. Prior work on transcendence has studied gains from denoising, selection, generalization, and composition, while leaving skill discovery as an open question. We formalize skill discovery relative to a closure of expert behaviors and introduce a controllable framework based on sorting trajectories, where expert algorithms and their compositions can be checked explicitly. Using this framework, we examine circumstances under which a model uses a genuinely new skill through imitation alone, temperature sampling, and external reward feedback at test time. Discovery occurs occasionally, including under imitation and sampling on short arrays. With test-time reward feedback, the model sometimes selects a valid novel solution that outperforms those in the experts' closure.
    
[^176]: Flash-GDN2（第一部分）：Blackwell架构上快速且谱有界的Gated DeltaNet-2

    Flash-GDN2 (Part 1): Fast and Spectrally Bounded Gated DeltaNet-2 on Blackwell

    [https://arxiv.org/abs/2612.14177](https://arxiv.org/abs/2612.14177)

    本文提出Flash-GDN2，通过warp寄存器级的kkt_frob椭球投影求解器抑制GDN-2的非正规瞬时放大以解决训练发散问题，并在Blackwell GPU上构建了覆盖稠密、变长、解码等多种场景的高性能内核套件。

    

    Gated DeltaNet-2（GDN-2）通过解耦逐通道的擦除门与写入门，实现了出色的线性注意力质量，但其存在非正规瞬时放大问题（会导致训练发散），且其Triton内核在16K长度范围内落后于FlashAttention-4（FA4）。以往的修复方案要么重新耦合写入操作（KDA+），要么使用标量投影（beta_guard、Su的垂直投影），而这些方法会削弱擦除选择性。本文提出Flash-GDN2：（1）kkt_frob，一个用于固定D维最近点椭球投影的warp寄存器级长期求解器，配有BF16 Q_τ证书（在b_q上保证‖M_t‖₂ ≤ 1 + τ）以及线性时间隐式VJP；（2）基于CuTe DSL与Triton的Python-JIT Blackwell（SM100）内核套件，涵盖稠密（512-128K）、变长、GVA、TP代理、模拟CP、流式/分块16解码、Light-First DFS树验证以及FP8状态池化（零溢出）。在公开的1.45B（95.1B token）GDN-2检查点上，kkt_frob将零重训练6（原文在此处截断）

    arXiv:2612.14177v1 Announce Type: new  Abstract: Gated DeltaNet-2 (GDN-2) achieves strong linear-attention quality by decoupling per-channel erase and write gates, but suffers from non-normal transient amplification (causing training divergence) and Triton kernels trailing FlashAttention-4 (FA4) through 16K. Prior fixes either re-couple writes (KDA+) or use scalar projections (beta_guard, Su's perpendicular projection) that flatten erase selectivity. This paper introduces Flash-GDN2: (1) kkt_frob, a warp-register secular solver for fixed-$D$ nearest-point ellipsoid projection paired with a BF16 $Q_\tau$ certificate ($\|M_t\|_2 \le 1 + \tau$ on $b_q$) and linear-time implicit VJP; and (2) a Python-JIT Blackwell (SM100) kernel suite in CuTe DSL and Triton spanning dense (512-128K), varlen, GVA, TP proxy, simulated CP, streaming/tiled-16 decode, Light-First DFS tree verification, and FP8 state pooling (0 spills). On a public 1.45B (95.1B-tok) GDN-2 checkpoint, kkt_frob cuts zero-retrain 6
    
[^177]: NOVA：噪声标签学习中面向信息-冗余视图审计的神经观测

    NOVA: Neural Observation for Informative-Redundant View Auditing in Learning with Noisy Labels

    [https://arxiv.org/abs/2612.14176](https://arxiv.org/abs/2612.14176)

    提出NOVA框架，通过将神经元重要性传播扩展到噪声监督并在神经元/通道粒度上审计早期学习效应，实现了利用整个网络信息来区分干净样本与噪声样本，突破了以往仅在分类器输出或特征层利用早期学习效应的局限。

    

    噪声标签学习旨在从被损坏的监督信号中恢复干净标签的模式，其主要依赖于早期学习效应，即深度网络倾向于先拟合干净且简单的模式，随后才逐渐记忆噪声。然而，现有方法主要在分类器输出（如损失/置信度）或特征表示层利用早期学习效应，而忽视了网络其余部分区分干净数据与噪声数据的能力。受这一局限的启发，我们提出了NOVA，一个以神经元为中心的框架，在神经元/通道粒度上审计早期学习效应。为了高效地提取整个网络的早期学习信息，NOVA将神经元重要性传播扩展到噪声监督场景，并在固定逐层神经元预算下，推导了由噪声标签重要性估计所引起的近似误差的条件上界。此外，我们引入（摘要在此处截断）

    arXiv:2612.14176v1 Announce Type: cross  Abstract: Learning with noisy labels (LNL) aims to recover clean-label patterns from corrupted supervision, and it largely relies on the early-learning effect, where deep networks tend to fit clean and simple patterns before gradually memorizing noise. However, existing methods mainly exploit the early-learning effect at the classifier output (e.g., loss/confidence) or the feature representation layer, while overlooking the rest of the network's ability to distinguish clean data from noisy data. Motivated by this limitation, we propose NOVA, a neuron-centric framework that audits the early-learning effect at the neuron/channel granularity. To efficiently extract early-learning information across the entire network, NOVA extends neuron-importance propagation to noisy supervision and derives a conditional upper bound on the approximation error induced by noisy-label importance estimation under fixed layer-wise neuron budgets. Moreover, we introduc
    
[^178]: LePallas：基于 Lean 辅助的 TPU Pallas 内核形式化验证

    LePallas: Lean-Assisted Formal Verification of TPU Pallas Kernels

    [https://arxiv.org/abs/2612.14168](https://arxiv.org/abs/2612.14168)

    LePallas 是一个基于 Lean 4 的形式化验证框架，通过“独立执行安全验证”和“与 JAX 参考实现的功能等价验证”两个互补工作流程，直接在 Mosaic MLIR 层面对 TPU Pallas 内核中的分块、DMA 同步等细微缺陷进行证明。

    

    尽管定制的 TPU Pallas 内核被广泛部署以提升大规模机器学习工作负载的性能，但它们容易受到分块、输出块重复访问、异步直接内存访问（DMA）同步或与 JAX 参考实现不一致等方面的细微缺陷的影响。我们提出了 LePallas，这是一个 Lean 4 形式化验证框架，通过两个互补的工作流程，直接在 TPU Pallas 内核的 Mosaic MLIR 上针对这些缺陷进行验证。首先，针对独立执行的安全性，LePallas 将降级后的 IR 解析为 AST，并基于 TPU 网格、VMEM 内存和异步 DMA 的 Lean 4 执行模型，证明内核遵守分块和片上内存规则，且其 DMA 传输是无数据竞争的。其次，针对与 JAX 参考实现的函数等价性，LePallas 通过两个独立的翻译器将内核的 Mosaic MLIR 和参考程序编码到一个通用的 Lean 4 值模型中……（原文摘要在此处截断）

    arXiv:2612.14168v1 Announce Type: new  Abstract: While custom TPU Pallas kernels are widely deployed to drive the performance of large-scale machine learning workloads, they are vulnerable to subtle defects in block tiling, output-block revisits, asynchronous Direct Memory Access (DMA) synchronization, or discrepancies with JAX references. We present LePallas, a Lean 4 formal verification framework that verifies TPU Pallas kernels against these defects directly on their Mosaic MLIR through two complementary workflows. First, for standalone execution safety, LePallas parses the lowered IR into an AST and proves, against a Lean 4 execution model of TPU grids, VMEM memory, and asynchronous DMA, that the kernel respects tiling and on-chip memory rules and that its DMA transfers are race-free. Second, for functional equivalence against a JAX reference, LePallas encodes the kernel's Mosaic MLIR and the reference program through two independent translators into a common Lean 4 value model, an
    
[^179]: 链梯法相关模型的统一

    A unification of models related to the chain ladder

    [https://arxiv.org/abs/2612.14162](https://arxiv.org/abs/2612.14162)

    本文构建了一个由三个参数定义的超模型，将链梯法、Bornhuetter-Ferguson和Cape Cod等常用损失准备金模型统一为该超模型在不同参数选择下的衍生形式。

    

    链梯法是一种广泛使用的损失准备金模型。与它密切相关且同样广泛使用的还有Bornhuetter-Ferguson模型和Cape Cod模型。然而，这些模型之间的理论联系却十分匮乏。本文构建了一个由三个参数定义的超模型，该参数集的每一种选择都会生成一个衍生模型。上述所有模型均以衍生模型的形式出现，文献中的其他一些模型也是如此，此外还产生了一些文献中未曾出现但具有重要意义的模型。

    arXiv:2612.14162v1 Announce Type: cross  Abstract: The Chain Ladder is a widely used loss reserving model. Closely related to it, and also widely used, are the Bornhuetter-Ferguson and Cape Cod models. However, the theoretical linkages between these are scant. The present paper constructs a super-model defined by three parameters, whereby each selection of this parameter set generates a derivative model. The above-mentioned models all emerge as derivatives, as do some other models from the literature, and yet others that do not appear in the literature but are of interest.
    
[^180]: 冻结编码器的代价是什么？儿童头戴相机视频上语言适配的配对域内测试

    What Does a Frozen Encoder Cost? A Paired, In-Domain Test of Language Adaptation on Child Head-Camera Video

    [https://arxiv.org/abs/2612.14144](https://arxiv.org/abs/2612.14144)

    该研究通过配对域内实验发现，对冻结的儿童训练视觉编码器进行LoRA语言适配可在新视频和新儿童上带来约6-7分的稳定提升，揭示了以往编码器比较中“冻结”做法所隐藏的性能代价。

    

    在词汇学习任务中，那些将儿童训练的视觉编码器远远排在网络训练编码器之后的比较，都保持了编码器冻结。我们测量了冻结所付出的代价。在BabyView头戴相机视频上，我们使用LoRA在由两个VLM评判器标记为指代性的话语-帧对上对一个儿童训练的编码器进行适配，并将其与冻结对照组进行比较：即相同流程但编码器保持冻结，并使用四种冻结读出方法中的最佳一种进行读出。两个分支均在SAMEHOME上评分，该数据集的干扰项全部来自目标儿童自己的视频：若干扰项来自其他儿童，一个仅能看到每张图像所处家庭环境的评分器在25%的随机水平下即可达到41.3%。在这些域内项目上（其目标由相同评判器提出），适配在来自训练儿童录制日的新视频上带来+7.1分的提升，在14名新儿童上带来+6.6分的提升（预注册测试，五个随机种子）。在重新训练读出方法的情况下，以及在未使用任何测试数据进行预训练的编码器中，该增益依然存在。（摘要在此处被截断）

    arXiv:2612.14144v1 Announce Type: cross  Abstract: Comparisons that place child-trained vision encoders far behind web-trained ones at word learning keep the encoder frozen. We measure what freezing costs. On BabyView head-camera video, we adapt a child-trained encoder with LoRA on the utterance-frame pairs that two VLM judges mark as referential, and compare it with a frozen control: the same pipeline with the encoder frozen, read out with the best of four frozen readouts. Both arms are scored on SAMEHOME, whose foils all come from the target child's own videos: with foils from other children, a scorer that sees only the home of each image reaches 41.3% at 25% chance. On these in-domain items, whose targets the same judges proposed, adaptation gains +7.1 points on new videos from the recording days of training children and +6.6 on 14 new children (registered tests, five seeds). The gain remains under a retrained readout and in an encoder pretrained without any test data. On the 500 ta
    
[^181]: 配额收益 $f$-边覆盖问题的算法与应用

    Algorithms and Applications of Quota-Benefit $f$-Edge Cover Problem

    [https://arxiv.org/abs/2612.14137](https://arxiv.org/abs/2612.14137)

    该论文提出最小代价 $f$-边覆盖的推广问题——配额收益 $f$-边覆盖（QbEC），证明其收益函数是单调次模的，并在 Wolsey 次模集合覆盖框架下为自然贪心算法给出了 $2+\ln(2a_{\max}/a_{\min})$ 的近似保证。

    

    我们研究配额收益 $f$-边覆盖（Quota-Benefit $f$-Edge Cover, QbEC）问题，它是最小代价 $f$-边覆盖问题的一种推广，允许部分满足顶点的度数要求。给定无向图 $G(V,E)$，每个顶点 $v$ 具有正收益 $b_v$ 和整数度数要求 $f_v$，每条边具有正代价。所选子图 $H$ 在顶点 $v$ 处获得的收益为 $b_v \min\{1, \operatorname{deg}_H(v)/f_v\}$。对于比例 $\alpha\in(0,1]$，目标是在获得至少 $\alpha\sum_{v\in V}b_v$ 收益的前提下最小化总边代价。当 $\alpha=1$ 时，QbEC 退化为最小代价 $f$-边覆盖问题。我们证明该收益函数是单调且次模的，并在 Wolsey 的次模集合覆盖框架 [Wolsey, 1982] 内分析了一个自然的贪心算法。定义 $a_v=b_v/f_v$、$a_{\min}=\min_v a_v$、$a_{\max}=\max_v a_v$，我们得到了 $2+\ln(2a_{\max}/a_{\min})$ 的近似比，该结果对任意……（原文摘要在此处截断）

    arXiv:2612.14137v1 Announce Type: cross  Abstract: We study the Quota-Benefit $f$-Edge Cover (QbEC) problem, a generalization of minimum-cost $f$-edge cover that allows partial satisfaction of vertex degree requirements. Given an undirected graph $G(V,E)$, each vertex $v$ has a positive benefit $b_v$ and an integer degree requirement $f_v$, and each edge has a positive cost. A selected subgraph $H$ earns benefit $b_v \min\{1, \operatorname{deg}_H(v)/f_v\}$ at vertex $v$. For a fraction $\alpha\in(0,1]$, the objective is to minimize total edge cost while obtaining at least $\alpha\sum_{v\in V}b_v$ benefit. When $\alpha=1$, QbEC recovers minimum-cost $f$-edge cover.   We show that the benefit function is monotone and submodular, and we analyze a natural greedy algorithm within Wolsey's submodular set cover framework [Wolsey, 1982]. Defining $a_v=b_v/f_v$, $a_{\min}=\min_v a_v$, and $a_{\max}=\max_v a_v$, we obtain an approximation factor of $2+\ln(2a_{\max}/a_{\min})$, valid for arbitrar
    
[^182]: 图约束路径预测中路径选择与可行性的分离

    Separating Route Choice from Feasibility in Graph-Constrained Path Prediction

    [https://arxiv.org/abs/2612.14134](https://arxiv.org/abs/2612.14134)

    该论文揭示了图约束路径预测中掩码训练导致“路径选择”与“可行性学习”相分离——在无掩码解码时，掩码训练模型主要预测不可行节点，而全词表训练模型能同时保持可行性与预测准确率。

    

    图约束路径预测器通常在训练和解码阶段屏蔽不可行的下一节点。这保证了预测结果的可行性，但同时也将排除的节点从softmax归一化中移除，导致这些节点的logits缺乏直接的任务监督。我们研究了这种设计选择如何将“在给定可行集合条件下估计路径选择”与“学习可行集合本身”分离开来。在三个路网和三种架构上的实验表明，当解码受约束时，掩码目标与全词表目标都能达到较高的准确率。然而在没有掩码的情况下，掩码训练的模型主要将其最高分数分配给不可行节点，而全词表模型则保持了显著更高的可行性与预测准确率。通过图无关的参考模型以及目标层面的对照实验（包括梯度诊断、结构预训练、绑定解码器和软掩码），我们将这种对比归因于哪些logits参与了学习过程。

    arXiv:2612.14134v1 Announce Type: new  Abstract: Graph-constrained path predictors often mask infeasible next nodes during training and decoding. This guarantees feasible predictions, but removes excluded nodes from softmax normalization and therefore leaves their logits without direct task supervision. We study how this design choice separates estimation of route choice conditional on a feasible set from learning the feasible set itself. Across three road networks and three architectures, masked and full-vocabulary objectives attain high accuracy when decoding is constrained. Without the mask, however, masked-trained models assign their highest scores predominantly to infeasible nodes, whereas full-vocabulary models preserve substantially greater feasibility and predictive accuracy. Graph-agnostic reference models and objective-level controls, including gradient diagnostics, structural pretraining, tied decoders, and soft masks, attribute this contrast to which logits enter the learni
    
[^183]: NETSTOP：面向边缘LLM推理的网络感知测试时扩展

    NETSTOP: Network-Aware Test-Time Scaling for LLM Reasoning at the Edge

    [https://arxiv.org/abs/2612.14117](https://arxiv.org/abs/2612.14117)

    提出NETSTOP框架，利用基于信息速度（步熵下降速率）的网络感知最优停止机制，在边缘设备上逐token决策是继续本地推理、直接作答还是将部分推理轨迹升级给前沿模型，从而在带宽可变的条件下权衡推理精度、时延与成本。

    

    小型推理模型将测试时扩展（test-time scaling）带入边缘设备，在保持数据不出设备的同时，推理精度随推理长度增加而提升。然而，在性能较弱的嵌入式加速器上，每生成一个推理token都需要消耗时间，而一个能力强大得多的前沿模型只需通过带宽可变的链路发起一次调用即可获得。现有系统仅解决了这一问题的一部分：高效推理方法在不考虑网络状况的情况下让单个模型停止推理，而路由器则在问题难度尚未显现之前就对每个查询做出提交决策。我们提出NETSTOP，一个网络感知的最优停止框架，它在每生成一个推理token后决定是继续本地推理、直接给出答案，还是将部分推理轨迹升级（escalate）给前沿模型。NETSTOP通过“信息速度”（information velocity）来衡量推理进展，该指标定义为每token步熵（step entropy）下降的速率，并直接利用解码过程中已经产生的logits进行计算。随后，框架应用带宽自适应的双阈值规则和一种定价协调机制（原文此处截断）。

    arXiv:2612.14117v1 Announce Type: cross  Abstract: Small reasoning models bring test-time scaling to the edge, where accuracy improves with longer reasoning while data remains on device. Yet on a weak embedded accelerator, every reasoning token costs time, while a far more capable frontier model is one call away over a variable-bandwidth link. Existing systems address only part of this problem. Efficient-reasoning methods stop a single model without considering the network, while routers commit each query before its difficulty is revealed. We propose NETSTOP, a network-aware optimal-stopping framework that decides after every reasoning token whether to continue locally, answer, or escalate the partial reasoning trace to a frontier model. NETSTOP measures reasoning progress through information velocity, defined as the rate at which step entropy decreases per token, using logits already produced during decoding. It then applies a bandwidth-adaptive two-threshold rule and a priced coordin
    
[^184]: CMA-MAPPO：将协方差矩阵自适应进化策略与多智能体近端策略优化相结合，以增强稀疏奖励环境中的探索

    CMA-MAPPO: Integrating Covariance Matrix Adaptation Evolution Strategy with Multi-Agent Proximal Policy Optimization for enhanced exploration in sparse-reward environments

    [https://arxiv.org/abs/2612.14101](https://arxiv.org/abs/2612.14101)

    该论文提出 CMA-MAPPO，以内层 MAPPO 训练共享策略、外层 CMA-ES 周期性自适应调整智能体初始状态分布，从而显著增强稀疏奖励动态环境中的探索能力，并在多个动态优化基准上取得最佳整体平均排名。

    

    CMA-MAPPO 将多智能体近端策略优化（MAPPO）与协方差矩阵自适应进化策略（CMA-ES）相结合，以改进稀疏奖励动态环境中的探索。内层 PPO 循环在集中式训练、分散式执行框架下，训练一个带有智能体身份嵌入以及局部与联合状态评论家的共享策略。外层 CMA-ES 循环周期性地调整智能体初始状态的分布。训练时，70% 的初始状态来自默认任务分布，30% 来自课程分布，而评估仅使用默认分布。我们在三维下的六个动态优化基准上评估了 CMA-MAPPO，并进行了高达 100 维的额外实验。我们将其与八个基线方法进行比较：MAPPO、IPPO、MAPPO-RND、ALP-GMM、GoExplore-Restart、MERL、CMA-ES 和差分进化。CMA-MAPPO 取得了最佳的整体平均排名（1.000）。Friedman 检验发现差异……

    arXiv:2612.14101v1 Announce Type: cross  Abstract: CMA-MAPPO combines multi-agent Proximal Policy Optimization (MAPPO) with the Covariance Matrix Adaptation Evolution Strategy (CMA-ES) to improve exploration in dynamic environments with sparse rewards. An inner PPO loop trains a shared policy with agent identity embeddings and local and joint-state critics under centralized training with decentralized execution. An outer CMA-ES loop periodically adapts the distribution of initial agent states. Training draws 70% of initial states from the default task distribution and 30% from the curriculum, while evaluation uses only the default distribution. We evaluate CMA-MAPPO on six dynamic optimization benchmarks in three dimensions, with additional experiments in up to 100 dimensions. We compare it with eight baselines: MAPPO, IPPO, MAPPO-RND, ALP-GMM, GoExplore-Restart, MERL, CMA-ES, and Differential Evolution. CMA-MAPPO achieves the best overall mean rank (1.000). A Friedman test finds diffe
    
[^185]: GAIT：基于目标条件世界模型与任意时有效检验，验证AI智能体的行为是否符合其声明意图

    GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with Goal-Conditioned World Models and Anytime-Valid Tests

    [https://arxiv.org/abs/2612.14080](https://arxiv.org/abs/2612.14080)

    GAIT利用自监督训练的目标条件世界模型对智能体行为进行逆向规划评分，并通过累积似然比的任意时有效e-过程（Ville不等式保证全程误报率有界）来检验行为是否符合声明意图，一旦证据越阈即拦截后续动作。

    

    AI智能体在某种声明之下行动：即向另一个智能体宣告的任务、授权或目标。提示词注入、被攻陷的工具或未对齐的模型都可能使智能体暗中追求别的目标，而其每一个单独的动作看起来仍然是合规的。我们提出GAIT，用于将声明与实际行为进行对照检验。一个目标条件世界模型（采用联合嵌入预测架构，基于诚实流量自监督训练），可以给出智能体在任意目标下下一步动作的预测密度。同一个模型在声明允许的每个目标下对每个动作进行打分，并通过逆向规划在候选替代目标下打分；其似然比在一个任意时有效的e-过程中累积，因此整个会话期间的误报概率由Ville不等式给出上界。未声明的私有偏好在原假设下进行画像建模，因此隐藏行为不会被误判为欺骗。当证据越过阈值时，下一个动作将被拦截……

    arXiv:2612.14080v1 Announce Type: cross  Abstract: AI agents act under a declaration: a task, a mandate, or an objective announced to another agent. Prompt injection, a compromised tool or a misaligned model can make an agent pursue something else while every individual action remains permitted. We present GAIT, which tests a declaration against conduct. A goal-conditioned world model, trained self-supervised on honest traffic in a joint-embedding predictive architecture, gives a predictive density for the agent's next move under any objective. The same model scores each move under every objective the declaration allows and, by inverse planning, under candidate alternatives; their likelihood ratio accumulates in an anytime-valid e-process, so the false-alarm probability is bounded over the whole session by Ville's inequality. Undeclared private preferences are profiled under the null, so concealment cannot register as deception. When evidence crosses the threshold the next action is bl
    
[^186]: CoINA：利用通信原生注意力机制在多域服务功能链划分中兼顾隐私与性能

    CoINA: Bridging Privacy and Performance in Multi-Domain Service Function Chain Partitioning with Communication-Native Attention

    [https://arxiv.org/abs/2612.14070](https://arxiv.org/abs/2612.14070)

    该论文提出CoINA，一种基于通信原生注意力机制的方法，在多域6G网络的服务功能链划分中，克服部分可观测性与拆分表示易受重建攻击的问题，实现隐私保护与部署性能的兼顾。

    

    服务功能链划分是多域6G网络中一个基础性的编排问题。当编排器能够完全掌握每个域的详细信息（包括实时资源利用率、拓扑结构和本地策略）时，最容易找到高质量的部署策略。然而，各域是独立运营的，出于商业机密和行政自治的考虑，它们不会向外部编排器披露这些信息。因此，编排器只能在粗粒度或聚合的信息上进行决策，这造成了部分可观测性，并常常导致次优决策。现有多智能体强化学习方法从有限的观测中学习，而拆分学习则将私有状态转换为中间特征。尽管如此，在受限的信息交换条件下仍然存在性能差距，且拆分表示可能仍然容易受到重建攻击。我们提出……

    arXiv:2612.14070v1 Announce Type: new  Abstract: Service function chain partitioning (SFCP) is a fundamental orchestration problem in multi-domain 6G networks. High-quality deployment strategies are easiest to find with full visibility into each domain's detailed information, including real-time resource utilization, topology, and local policies. However, domains are independently operated and, due to business confidentiality and administrative autonomy, do not disclose this information to external orchestrators. Orchestrators must therefore operate on coarse or aggregated information, which creates partial observability and often leads to suboptimal decisions. Existing multi-agent reinforcement learning approaches learn from limited observations, while Split Learning (SL) transforms private states into intermediate features. Nevertheless, a performance gap remains under limited information exchange, and split representations may still be vulnerable to reconstruction attacks. We propos
    
[^187]: 模块的锁定与解锁：面向自适应智能体的、源自运动学习的情境推断

    Locking and Unlocking Modules: Contextual Inference From Motor Learning for Adaptive Agents

    [https://arxiv.org/abs/2612.14069](https://arxiv.org/abs/2612.14069)

    该论文提出因子化情境推断（FCI-F），借鉴运动学习的“误差归因”机制，通过粘性情境记忆与联合后验来锁定或解锁各模块，使智能体在共享误差混杂的情况下仅对出错模块进行门控在线修正，从而保护已准确的模型不被覆盖。

    

    结合感知、动力学与控制等模块的智能体必须能够在适应变化的同时不覆盖原本准确的模块，即使共享误差会混淆各模块的影响。运动学习会将误差归因于其来源、回忆相关情境，并保持准确的模型处于锁定状态。在因子化情境推断中，每个模块保留一个粘性的中式餐厅过程情境记忆，并通过对发生变化模块的联合后验分布将其从受保护的基础模型中解锁，以进行门控在线修正。我们刻画了共享通道在何种条件下能够分离模块变化，并证明组合完全已知的存储情境即为可辨识的，其代价在固定分离度下与参数维度无关。在模块化线性系统中，因子化与记忆机制带来的收益随模块维度增长。在50个闭环LIBERO-spatial回合中，移除记忆、因子化、锁定、门控或追踪器会如预测般增加手部偏差（0.07至0.80厘米），而联合后验将其降低了……

    arXiv:2612.14069v1 Announce Type: new  Abstract: Agents combining modules such as perception, dynamics and control must adapt without overwriting accurate ones, even when shared errors mix their effects. Motor learning credits errors to their source, recalls contexts and keeps accurate models locked. In factored contextual inference (FCI), each module keeps a sticky Chinese-restaurant-process context memory, and a joint posterior over changed modules unlocks them from a protected base for gated online correction (FCI-F). We characterise when shared channels separate module changes and show that composing exactly known stored contexts is identification, with cost independent of parameter dimension at fixed separation. In modular linear systems, gains from factoring and memory grow with module dimension. In 50 closed-loop LIBERO-spatial episodes, removing memory, factoring, lock, gate or tracker raises hand deviation where predicted (0.07 to 0.80 cm), and the joint posterior lowers it by
    
[^188]: 偏差走向何方？RLVR中奖励依赖采样的隐含目标

    Which Way Does the Bias Go? The Implied Objectives of Reward-Dependent Sampling in RLVR

    [https://arxiv.org/abs/2612.14065](https://arxiv.org/abs/2612.14065)

    本文提出“隐含目标演算”框架，证明DAPO的动态补充策略并不改变相对prompt权重、固定规模估计器只能实现多项式prompt权重，并据此提出可实现更灵活目标的自适应stopped-sum估计器。

    

    奖励依赖采样被广泛应用于基于可验证奖励的强化学习（RLVR）中，以避免产生无信息量的rollout组，但其隐含的目标往往并不清晰。本文引入了一种“隐含目标演算”，将采样过程和梯度估计器映射到其隐含的prompt级目标。在二元奖励和组均值中心化的条件下，我们证明DAPO中所使用的动态补充机制在全局缩放因子的意义上保持了底层估计器的相对prompt权重。尽管补充机制会更频繁地保留中等难度的prompt，但这一偏移恰好被被保留组的条件梯度所抵消。我们进一步证明，一大类固定规模的估计器只能实现多项式形式的prompt权重，从而排除了精确实现对数和log-odds目标的可能性。为克服这一局限，我们提出了stopped-sum——一种自适应估计器，它持续采样直到……

    arXiv:2612.14065v1 Announce Type: new  Abstract: Reward-dependent sampling is widely used in reinforcement learning with verifiable rewards to avoid uninformative rollout groups, yet its implied objective often remains unclear. In this paper, we introduce an implied-objective calculus that maps sampling procedures and gradient estimators to their implied prompt-level objectives. Under binary rewards and group-mean centering, we prove that dynamic refill, as used in DAPO, preserves the relative prompt weights of the underlying estimator up to a global scaling factor. Although refill retains prompts of intermediate difficulty more frequently, this shift is exactly offset by the conditional gradients of the retained groups. We further show that a broad class of fixed-size estimators can realize only polynomial prompt weights, ruling out exact realization of logarithmic and log-odds objectives. To overcome this limitation, we propose stopped-sum, an adaptive estimator that samples until bo
    
[^189]: 因式分解即电路：Transformer中的中国剩余定理

    The Factorization Was the Circuit: Chinese Remainder Theorem in Transformers

    [https://arxiv.org/abs/2612.14046](https://arxiv.org/abs/2612.14046)

    该论文通过逆向工程揭示，在模幂运算任务上经历顿悟后完美泛化的小型Transformer，其涌现算法是先将对数乘积重写，再利用中国剩余定理把指数按 $q=p-1$ 的各素数幂因子拆分到独立的傅里叶频带中并行计算余数并在输出层重组，且所用的关键频率集合是完全确定性的。

    

    涌现算法可以在基于简单任务训练的神经网络中产生。二十五个小型Transformer（单层、无LayerNorm）在一系列素数 p 上训练以解决 $a^{b} \bmod p$ 问题，在经历“顿悟”现象后展现出完美的泛化能力。我们对这一涌现机制进行逆向工程，发现模型首先将答案重写为 $g^{\gamma}$，其中 $\gamma = \log_{g}(a) \cdot b \bmod q$，这里 $q = p-1$，$g$ 是 $p$ 的一个原根。然后，模型利用中国剩余定理（CRT）将这个乘积拆分：在独立的计算流上分别计算 $\gamma \bmod m_i$，其中 $m_i$ 是 $q$ 的素数幂因子；随后在 unembedding（反嵌入）层中重新组合这些余数。与先前工作类似，我们发现模型使用了一组“关键”频率，这些频率索引了不可约表示。与先前工作不同的是，这组频率是完全确定性的，它是傅里叶频谱中位于 $q/m_i$ 倍数处的互不相交频带的并集。我们将这些……

    arXiv:2612.14046v1 Announce Type: cross  Abstract: Emergent algorithms can arise in neural networks trained on simple tasks. Twenty-five small transformers (1-layer, no LayerNorm) trained to solve $a^{b} \bmod p$ over a range of primes $p$ exhibit perfect generalization after grokking. We reverse engineer the emergent mechanism and find that the model first rewrites the answer as $g^{\gamma}$, and $\gamma = \log_{g}(a) \cdot b \bmod q$, where $q = p-1$ and $g$ is a primitive root of $p$. It then splits that product using the Chinese Remainder Theorem (CRT): computing $\gamma \bmod m_i$ on independent streams, where $m_i$ are the prime-power factors of $q$; then recombining the residues in the unembedding. Similar to prior work, we learn that the model uses a set of "key" frequencies, which index the irreducible representations. Unlike prior work, this set is completely deterministic, as it is the union of disjoint bands of the Fourier spectrum at the multiples of $q/m_i$. We call these
    
[^190]: 使用神经常微分方程的医疗时间序列回归任务知识蒸馏

    Knowledge distillation on regression tasks for healthcare time series using neural ordinary differential equations

    [https://arxiv.org/abs/2612.14033](https://arxiv.org/abs/2612.14033)

    该论文提出了一种基于残差分布散度的新颖损失函数的知识蒸馏方法，将大型教师模型的知识迁移到轻量级的神经常微分方程模型中，用于医疗时间序列回归任务，并能有效减轻异常值的影响。

    

    在大量无监督数据上训练的基础机器学习模型推动了时间序列预测的发展，但其庞大的参数量增加了训练时间，并阻碍了在有限硬件上的部署。知识蒸馏是一种能够将大型笨重模型中包含的知识“转移”到另一个通常更轻量、架构也不同的模型中的方法。我们提出了一种针对时间序列回归的知识蒸馏方法，该方法使用一种新颖的损失函数来衡量残差分布之间的散度：残差即学生模型输出与真实值之间的差异，以及教师模型输出与真实值之间的差异。我们假设神经常微分方程特别适合于医疗时间序列的蒸馏任务，并且所提出的损失函数能够减轻异常值的影响。这种方法在蒸馏过程中有效地利用了教师模型。我们评估了神经ODE和LSTM架构……（摘要在此处截断）

    arXiv:2612.14033v1 Announce Type: new  Abstract: Foundational machine learning models trained on vast unsupervised data have advanced time-series forecasting, but their large amount of parameters increase training time and hinders deployment on limited hardware. Knowledge distillation is a method that allows to ``transfer" knowledge contained in a large cumbersome model to another, frequently lighter and with a different architecture. We propose a knowledge distillation method for time-series regression that uses a novel loss measuring the divergence between distributions of residuals: differences between student model outputs and ground truth, and differences between teacher model outputs and ground truth. We hypothesize that neural ODEs are particularly suitable for distillation in healthcare time series and that the proposed loss mitigates the influence of outliers. This approach makes effective use of teachers models on the distillation process. We evaluate neural ODE and LSTM arch
    
[^191]: UnaWear：用于规避空中人员检测的3D对抗服装

    UnaWear: 3D Adversarial Clothes for Evading Aerial Person Detection

    [https://arxiv.org/abs/2612.14025](https://arxiv.org/abs/2612.14025)

    提出UnaWear流水线，通过可微3D渲染、频率瓶颈增强以及将纹理渲染到真实航拍画面并匹配各帧视角的训练样本生成方法，打造出能规避航拍人员检测的3D对抗服装。

    

    补丁攻击是一类能够规避计算机视觉系统的物理印刷图案，近年来受到越来越多的关注。现有针对人员检测系统的补丁攻击均假设相机为水平视角，而针对俯视（航拍）相机的攻击则难以同时应对多变的视角、距离和物理条件。为此，我们提出了UnaWear——一个用于生成可规避空中人员检测系统的对抗性服装的流水线。UnaWear结合了可微3D渲染、一种新颖的频率瓶颈数据增强、物理打印工艺以及对切片辅助推理的考量。我们的核心贡献是一种全新的训练样本生成方法：将候选纹理渲染到真实航拍画面中的服装上，并与每一帧记录的视角相匹配，从而保留了模糊、光照和主体姿态等自然因素。

    arXiv:2612.14025v1 Announce Type: cross  Abstract: Patch attacks, physical printed patterns with the ability to evade computer vision systems, have received growing attention in recent years. Existing patch attacks against person detection systems have assumed horizontal camera angles, while attacks targeting overhead cameras have struggled to simultaneously account for varying viewing angles, distances, and physical conditions. We therefore present UnaWear, a pipeline for producing adversarial clothing that evades aerial person detection systems. UnaWear combines differentiable 3D rendering, a novel frequency-bottleneck augmentation, a physical printing process, and considerations for slicing-aided inference. Our core contribution is a new approach to generating training samples that involves rendering candidate textures onto clothing in real aerial footage, matched to each frame's recorded viewpoint. This allows us to preserve natural factors such as blur, illumination, and subject p
    
[^192]: KVBytePack：诊断字节级提示缓存中断并建模字节精确的KV缓存压缩

    KVBytePack: Diagnosing Byte-Level Prompt-Cache Breaks and Modeling Byte-Exact KV-Cache Compression

    [https://arxiv.org/abs/2612.14019](https://arxiv.org/abs/2612.14019)

    KVBytePack是一个零依赖的工具包，能够精确定位多轮提示中导致提示缓存静默失效的确切字节偏移，并自动应用确定性修复，将缓存命中率从0%恢复至75%以上。

    

    多轮AI智能体循环会在多轮对话中反复发送大型静态系统指令、工具模式和对话前缀。微小的序列化变化——例如jsonb键重排序、出现在字节零位置的每请求时间戳或UUID、滑动的滑动窗口、孤立的内容块数组翻转，或遗漏的Anthropic cache_control断点——会在不引发任何错误的情况下，将提示缓存命中率从75-90%静默降至0%。我们提出KVBytePack（v0.5.0），这是一个零依赖的Python SDK、CLI、本地开发代理和CI动作，能够精确定位多轮提示发生分歧的确切字节偏移量，并在请求到达模型之前应用确定性修复。结合内置的10轮智能体演示，以及对六个开源GitHub问题的合成多轮复现，该工具涵盖了全部七种分类法中断代码：kvbytepack fix自动解决了五个问题（将命中率从0.00%-66.14%提升至75.81%-86.88%，且无剩余中断），而……

    arXiv:2612.14019v1 Announce Type: cross  Abstract: Multi-turn AI agent loops repeatedly send large static system instructions, tool schemas, and conversation prefixes across turns. Minor serialization changes -- such as jsonb key reordering, per-request timestamps or UUIDs at byte zero, shifting sliding windows, lone content-block array flips, or omitted Anthropic cache_control breakpoints -- silently drop prompt-cache hit rates from 75-90% to 0% without raising errors. We present KVBytePack (v0.5.0), a zero-dependency Python SDK, CLI, local dev proxy, and CI action that pinpoints the exact byte offset where multi-turn prompts diverge and applies deterministic fixes before requests reach the model. Together with our built-in 10-turn agent demo, synthetic multi-turn reproductions of six open-source GitHub issues cover all seven taxonomy break codes: kvbytepack fix automatically resolves five issues (lifting hit rates from 0.00%-66.14% to 75.81%-86.88% with zero remaining breaks), while 
    
[^193]: 将零售商商品目录映射到援助类别：面向现金和代金券援助的CPU端多语言产品分类

    Mapping Retailer Assortments onto Aid Categories: Multilingual Product Categorisation on the CPU for Cash and Voucher Assistance

    [https://arxiv.org/abs/2612.14018](https://arxiv.org/abs/2612.14018)

    提出了catsort——一个可在CPU上部署的1.18亿参数多语言双编码器，利用中心化原型和枢纽度校正技术，无需重新训练即可将零售商商品目录一键映射到援助项目的商品类别，为现金和代金券援助提供了高效的多语言产品分类方案。

    

    通过零售商发放的限制性现金和代金券援助，需要将每个零售商商品目录中的每一件商品反复映射到援助项目的商品类别上，每个零售商的商品数量达数万件。商品标题是多语言且含噪声的，各援助项目之间的类别清单各不相同，目标类别清单中不存在标注数据，且部署环境仅限于CPU服务器。我们提出了catsort，一个1.18亿参数的多语言双编码器，它通过对文本类别卡的中心化原型并施加枢纽度校正来为商品标题评分，因此新目录只需一次编码处理，无需重新训练。该模型在126种语言的100万个商品标题上训练，由开源权重语言模型裁判标注了GS1 GPC、UNSPSC、ISO 18245商户类别代码和Google产品分类体系。在2,002个项目的黄金测试集上，GPC、UNSPSC和MCC的accuracy@1分别达到0.37、0.34和0.34，在商户Google标签上达到0.32；accuracy@5为0……

    arXiv:2612.14018v1 Announce Type: new  Abstract: Restricted cash and voucher assistance delivered through retailers requires every item of each retailer's assortment to be mapped onto the programme's goods categories, repeatedly, at tens of thousands of items per retailer. Titles are multilingual and noisy, category lists differ between programmes, no labelled data exist in the target lists, and deployment is limited to CPU servers. We present catsort, a 118-million-parameter multilingual bi-encoder that scores titles against centred prototypes of textual category cards with a hubness correction, so a new catalogue needs one encoding pass and no retraining. It was trained on one million titles in 126 languages, labelled for GS1 GPC, UNSPSC, ISO 18245 merchant category codes and the Google Product Taxonomy by open-weight language-model judges. On 2,002-item gold sets it reaches accuracy@1 of 0.37, 0.34 and 0.34 for GPC, UNSPSC and MCC, and 0.32 on merchant Google labels; accuracy@5 is 0
    
[^194]: 条件化行走-跳跃采样：用于抗体设计的无预测器引导

    Conditional Walk-Jump Sampling: Predictor-Free Guidance for Antibody Design

    [https://arxiv.org/abs/2612.14017](https://arxiv.org/abs/2612.14017)

    提出条件化行走-跳跃采样（cWJS），通过在离散行走-跳跃采样的行走与跳跃两个阶段融入上下文信息实现无预测器引导，无需外部分类器即可依据用户指定的类别或数值属性可控地生成离散序列，并在抗体设计中得到验证。

    

    离散序列空间中的可控生成仍然是一个重大挑战，尤其是在没有外部分类器计算开销的情况下，于稀疏的高维流形上进行导航时尤为困难。虽然连续扩散模型已成功地采用无预测器引导来控制生成过程，但将这种引导机制适配到离散的、非自回归框架中面临着独特的建模挑战。我们提出了条件化行走-跳跃采样（Conditional Walk-Jump Sampling, cWJS），该方法通过将上下文信息融入离散行走-跳跃采样的朗之万“行走”阶段和去噪“跳跃”阶段，将无预测器引导适配到离散领域。cWJS 使用联合的条件与无条件得分函数，使其能够将采样轨迹引向用户指定的上下文——由类别或数值属性定义——而无需依赖外部预测器。我们在抗体设计任务上验证了这一方法，并以V（原文摘要在此处截断）为条件。

    arXiv:2612.14017v1 Announce Type: new  Abstract: Controllable generation in discrete sequence spaces remains a significant challenge, particularly when navigating sparse, high-dimensional manifolds without the computational overhead of external classifiers. While continuous diffusion models successfully employ predictor-free guidance to steer generation, adapting this steering mechanism to discrete, non-autoregressive frameworks presents distinct modeling challenges. We introduce Conditional Walk-Jump Sampling (cWJS), a method that adapts predictor-free guidance to the discrete domain by incorporating context into both the Langevin "walk" and the denoising "jump" of discrete Walk-Jump Sampling. cWJS uses a joint conditional and unconditional score function, allowing it to steer the sampling trajectory toward user-specified contexts -- defined by categorical or numerical properties -- without relying on external predictors. We validate this approach on antibody design, conditioning on V
    
[^195]: BitExact LLM：基于密码学执行回执的跨硬件位级一致BF16推理

    BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts

    [https://arxiv.org/abs/2612.14014](https://arxiv.org/abs/2612.14014)

    提出了BitExact LLM，通过将BF16权重逐位分解为整数段并使用溢出检查的定点/整数运算和确定性采样规则，实现了跨不同硬件（GPU与CPU）的位级完全一致的大模型推理，并生成可密码学验证的紧凑执行回执。

    

    由于IEEE-754浮点加法不满足结合律，标准的LLM推理在批大小、KV缓存布局、内核选择或硬件发生变化时会产生输出漂移。即使是批不变（batch-invariant）的浮点内核，也只能在一个GPU系列内部固定归约顺序，而无法保证在不同GPU和CPU上产生完全相同的输出。我们提出了BitExact LLM，一个将跨硬件可复现性变为明确契约的执行与验证引擎。BitExact将未经修改的BFloat16（BF16）权重逐位分解为三个有符号8位整数段加上一个稀疏残差，使用带溢出检查的定点数和整数运算来执行线性投影和Transformer非线性操作，并通过确定性的整数Gumbel-max规则进行token采样。每次生成都会输出紧凑的（约2.5-3.7 KB）无浮点数的bitexact.receipt.v1证明回执（可选地对每个token的int64 logit摘要所构成的RFC 6962 SHA-256 Merkle根进行Ed25519签名）……

    arXiv:2612.14014v1 Announce Type: new  Abstract: Standard LLM inference drifts when batch size, KV-cache layout, kernel selection, or hardware changes because IEEE-754 floating-point addition is non-associative. Even batch-invariant floating-point kernels pin reduction schedules within one GPU family rather than guaranteeing identical outputs across different GPUs and CPUs. We present BitExact LLM, an execution and verification engine that makes cross-hardware reproducibility an explicit contract. BitExact decomposes unmodified BFloat16 (BF16) weights bit-for-bit into three signed 8-bit integer limbs plus a sparse residual, executes linear projections and transformer nonlinearities using overflow-checked fixed-point and integer arithmetic, and samples tokens via a deterministic integer Gumbel-max rule. Generations emit compact (~2.5-3.7 KB) float-free bitexact.receipt.v1 attestations (optional Ed25519 signature over an RFC 6962 SHA-256 Merkle root of per-token int64 logit digests), pai
    
[^196]: 面向机器学习工程师智能体系统的去混淆记忆机制

    A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems

    [https://arxiv.org/abs/2612.14007](https://arxiv.org/abs/2612.14007)

    提出DEC-MEM——一种有原则依据的去混淆记忆机制，当研发回合出现负面结果时通过反事实探查识别“假阴性假设”，避免ML工程师智能体因混淆因素错误淘汰有效研究假设。

    

    基于大语言模型（LLM）的智能体所具备的记忆机制能够实现跨回合（episode）的自我改进，从而扩展其自动化机器学习（ML）研发（R&D）端到端流程的能力。然而，现有的机器学习工程师智能体通常依据假设被测试所在回合的最终结果，来决定是否提升或降低该假设在记忆中的地位。这种基于结果的记忆更新存在严重的混淆问题：负面结果可能源于与假设本身无关的因素，导致有效假设被错误地降级并永久排除在后续研究之外。我们将那些在研发回合中因混淆因素而获得负面结果、但实际上真正有效的假设称为“假阴性假设”。本文提出DEC-MEM，一种用于对回合结果进行去混淆的、有原则依据的记忆机制。当某个研发回合产生负面结果时，DEC-MEM首先通过反事实探查该回合来识别（原文摘要到此截断）。

    arXiv:2612.14007v1 Announce Type: cross  Abstract: The memory mechanisms of large language model (LLM)-based agents enable cross-episode self-improvement, expanding their ability to automate the end-to-end process of machine learning (ML) research and development (R&D). However, existing ML engineer agents typically promote or demote hypotheses in memory based on the final outcome of the episode in which they are tested. Such outcome-based memory updates are highly confounded: a negative outcome may result from factors unrelated to the hypothesis itself, causing valid hypotheses to be incorrectly demoted and permanently excluded from subsequent research. We refer to genuinely valid hypotheses that receive a confounded negative outcome in an R&D episode as false-negative hypotheses. In this paper, we propose DEC-MEM, a principled memory mechanism for deconfounding episode outcomes. When an R&D episode yields a negative outcome, DEC-MEM first counterfactually probes the episode to identi
    
[^197]: ANIMACT：当角色相遇时什么会出错？面向多参考动画视频生成的能力分类体系

    ANIMACT: What Breaks When Characters Meet? A Capability Taxonomy for Multi-Reference Animated Video Generation

    [https://arxiv.org/abs/2612.13992](https://arxiv.org/abs/2612.13992)

    提出ANIMACT——首个将14项总体标准与8项针对性能力探针相结合的人工评估基准，用于在单个生成片段内联合评估多参考动画视频生成中的参考保真、动作执行、角色分配、交互与身份保持等能力，基准包含317个经人工验证的故事（95%为多角色）。

    

    参考条件化的动画视频生成要求模型在执行一段包含正确动作、交互与绑定关系的短篇故事的同时，保持视觉上所指定角色和道具的一致性。动画使这一评估尤为困难：风格化的形变与夸张的动作可能是有意为之，而身份、接触、重量感以及“谁对谁施加了动作”必须在视觉上保持清晰。现有基准仅覆盖了这一问题的一部分，并未能在单个生成片段内对基于参考的故事执行进行联合评估。我们提出ANIMACT，一个人工评估基准，它将14项总体标准与8项针对性能力探针相结合，涵盖参考保真度、动作执行、角色分配、交互、身份保持，以及时间、空间和物理稳定性。该基准包含317个经人工验证的故事，涉及64个角色和13个道具；其中95%为多角色故事，每个条件……

    arXiv:2612.13992v1 Announce Type: cross  Abstract: Reference-conditioned animated video generation requires models to preserve visually specified characters and props while executing a short story with the correct actions, interactions, and bindings. Animation makes this evaluation particularly challenging: stylized deformation and exaggerated motion may be intentional, while identity, contact, weight, and who-acted-on-whom must remain visually clear. Existing benchmarks capture parts of this problem, but do not jointly evaluate reference-grounded story execution within a single generated clip. We introduce ANIMACT, a human evaluation benchmark that combines 14 overall criteria with eight targeted capability probes, covering reference fidelity, action execution, role assignment, interaction, identity preservation, and temporal, spatial, and physical stability. The benchmark contains 317 human-verified stories spanning 64 characters and 13 props; 95% are multi-character, and each condit
    
[^198]: 解耦双消费者流形蒸馏：加速冻结的层级语音模型

    Decoupled Dual-Consumer Manifold Distillation: Accelerating Frozen Hierarchical Speech Models

    [https://arxiv.org/abs/2612.13983](https://arxiv.org/abs/2612.13983)

    提出DCMD-Bridge方法，通过对每个冻结消费者进行端到端非线性蒸馏，将截断的串行RVQ解码编译为单帧静态CUDA图，在保持生成质量的同时将Qwen3-Omni语音模型推理加速最高2.8倍。

    

    串行残差向量量化（RVQ）解码在Qwen3-Omni-30B-A3B中占静态KV CUDA图延迟的65%，在Sesame CSM-1B中占82%，在融合的vLLM-Omni Talker解码中高达89%。朴素的截断方法会破坏闭环生成；单空间重合成和各向同性L2桥接在浅层深度下性能退化。雅可比分析确定了两个原因：消费者在低秩切片上响应（1.9-36.4倍有效秩压缩），且33%-93%的子空间互不相交，同时90%-98%被丢弃的方差是不可预测的（R² < 0.10），导致L2范数收缩至0.33倍。我们提出DCMD-Bridge，将两个无状态单帧头与可选的冻结线性锚点配对，通过每个冻结消费者的端到端非线性蒸馏进行训练。在预训练权重保持冻结的情况下，每个截断帧可编译为单个全帧静态CUDA图。在Qwen3-Omni上，K=4配置使独立图加速1.9倍，融合vLLM-Omni Talker解码加速2.1-2.8倍。

    arXiv:2612.13983v1 Announce Type: cross  Abstract: Serial residual vector quantization (RVQ) decoding takes 65% of static-KV CUDA graph latency in Qwen3-Omni-30B-A3B, 82% in Sesame CSM-1B, and up to 89% under fused vLLM-Omni Talker decoding. Naive truncation breaks closed-loop generation; single-space resynthesis and isotropic L2 bridges degrade at shallow depths. Jacobian analysis identifies two causes: consumers respond on low-rank slices (1.9-36.4x effective-rank compression) with 33%-93% disjoint subspaces, while 90%-98% of dropped variance is unpredictable ($R^2 < 0.10$), shrinking L2 norms to 0.33x. We introduce DCMD-Bridge, pairing two stateless single-frame heads with optional frozen linear anchors trained via end-to-end nonlinear distillation through each frozen consumer. With pretrained weights frozen, each truncated frame compiles into a single full-frame static CUDA graph. On Qwen3-Omni, K=4 accelerates standalone graphs 1.9x and fused vLLM-Omni Talker decoding 2.1x-2.8x wi
    
[^199]: 轨迹的动力学：将粗略意图编码进流匹配策略的噪声源中

    Dynamism of a Trajectory: Encoding Coarse Intent into the Source of Flow-Matching Policies

    [https://arxiv.org/abs/2612.13884](https://arxiv.org/abs/2612.13884)

    该论文提出将动作块的粗略意图（随时间的位移，即“指令”）编码进流匹配策略的源噪声中，把“机器人去哪里”与“如何移动”解耦，使流模型只需学习剩余的精细运动，从而在少量演示数据下更充分地利用数据。

    

    机器人策略通常在少数任务、规模相对较小的演示数据集上进行训练。在这种低数据量场景下，生成式策略无需学习其本体如何运动，因为复现演示轨迹就足以拟合数据，导致这类策略往往仅在既定路径上表现良好。为了充分利用有限的演示数据，我们将机器人“去哪里”与“如何移动”解耦，具体做法是把动作块的粗略运动写入流匹配策略的源噪声中。我们固定一组标准正交基，其坐标（称为“指令”，command）表示随时间的位移，并用该指令替换所采样高斯噪声沿此基的分量。指令被设计为在训练路径上保持不变，且不出现在回归目标中，从而让流模型只需学习剩余的精细运动。默认情况下，由一个可学习的预测头来预测指令……（摘要在此处截断）

    arXiv:2612.13884v1 Announce Type: cross  Abstract: Robot policies are often trained on a relatively small corpus of demonstrations of a few tasks. In such low-data regimes, generative policies do not need to learn how their embodiments move because reproducing demonstrated trajectories is enough to fit the data. As a result, such policies tend to be competent only along those routes. To make best use of limited demonstrations, we separate where the robot goes from how it moves by writing the coarse motion of an action chunk into the source noise of a flow-matching policy. We fix an orthonormal basis whose coordinates, which we call the \textit{command}, represent displacement over time, and replace the component of the sampled Gaussian noise along this basis with the command. The command is constructed to be unchanged along the training path and absent from the regression target, leaving the flow to learn the residual, fine motion. A learned head predicts the command by default, an ext
    
[^200]: DeFormer：具有接触感知局部校正的变形Transformer，用于整车碰撞仿真

    DeFormer: Deformation Transformers with Contact-Aware Local Corrections for Full-Vehicle Crash Simulation

    [https://arxiv.org/abs/2612.13879](https://arxiv.org/abs/2612.13879)

    提出DeFormer模型，通过在GeoTransolver全局阶段外包裹邻域注意力的预测器，并加入基于预测形状检测到的接触信息的局部校正器，解决了碰撞仿真预测中的表面噪声、时间不一致和壳体穿透问题，将测试位置误差降低20%。

    

    耐撞性分析依赖于反复进行的有限元冲击仿真来评估车辆设计对乘员的保护效果，因此快速的人工智能代理模型对设计探索具有重要价值。我们研究时间条件预测，即直接将未变形网格、其节点特征和查询时间映射为变形后的形状。尽管GeoTransolver在工业碰撞基准上取得了最先进的精度，但其时间条件预测存在局部表面噪声、时间上运动不一致以及壳体相互穿透等问题。DeFormer通过一个预测器来弥补这些不足：该预测器将GeoTransolver保持不变的全局阶段包裹在邻域注意力中，随后接一个可选的校正器，作用于在预测形状上检测到的接触区域。在固定网格厚度数据集PX Yaris上的统一评估协议下，该预测器相比GeoTransolver将测试位置误差降低了20%。该预测器承担了大部分……

    arXiv:2612.13879v1 Announce Type: cross  Abstract: Crashworthiness analysis relies on repeated finite-element impact simulations to evaluate how vehicle designs protect occupants, making fast AI surrogates valuable for design exploration. We study time-conditional prediction, which maps an undeformed mesh, its nodal features, and a query time directly to a deformed shape. Although GeoTransolver achieves state-of-the-art accuracy on industrial crash benchmarks, its time-conditional predictions exhibit local surface noise, temporally inconsistent motion, and shells passing through one another. DeFormer addresses these gaps with a predictor that wraps GeoTransolver's unchanged global stage in neighborhood attention, followed by an optional corrector operating on contacts detected on the predicted shape. Under a shared evaluation protocol on the fixed-mesh thickness dataset PX Yaris, the predictor lowers test position error relative to GeoTransolver by 20%. The predictor accounts for most 
    
[^201]: 在交互日志上选择的重排序权重是否遵守精度预算？来自KuaiRec的证据

    Do Re-ranking Weights Selected on Interaction Logs Respect an Accuracy Budget? Evidence from KuaiRec

    [https://arxiv.org/abs/2612.13864](https://arxiv.org/abs/2612.13864)

    该研究利用 KuaiRec 近乎完全观测的数据发现，在他人交互日志上为多样性/校准重排序调参选出的权重经常违反预设精度预算（38% 超支、23% 超支两倍，且在基于正播放训练模型的校准重排序中最严重），说明离线日志会低估重排序带来的精度损失。

    

    研究团队通常在较小的精度预算内，基于离线日志来调整多样性或校准重排序器的权重 λ。我们检验了这类选择在 KuaiRec 近乎完全观测的矩阵（1,411 个用户 × 3,327 个视频）上是否能守住预算。针对 14 个推荐器与 MMR 或校准重排序的组合，一个预先定义的规则会在 NDCG@10 损失不超过 2% 的约束下，选出能最大化用户喜欢物品间多样性的 λ，并在留出用户上对每个选择进行检验（100 次随机划分）。结果显示：在其他用户日志上选出的权重在 38% 的检验中超出预算，在 23% 的检验中超出预算两倍；而基于完全观测反馈选择时，这两个比例分别为 20% 和 5%。两倍超支集中在七个基于正播放训练的模型的校准重排序上（56% 对 0%）。在这些情形下，日志会低估精度成本，尤其当重排序使推荐列表偏向更长视频时；即使采用时长调整的标签，也只能将超支比例降至 37%（对比 4%）。均匀 1% 子采样……（摘要在此处截断）

    arXiv:2612.13864v1 Announce Type: cross  Abstract: Teams often tune the weight $\lambda$ of a diversity or calibration re-ranker on offline logs within a small accuracy budget. We check whether such choices keep the budget on KuaiRec's nearly fully observed matrix (1,411 users $\times$ 3,327 videos). For 14 recommenders combined with MMR or calibrated re-ranking, a predefined rule picks the $\lambda$ that maximizes diversity among liked items within a 2% loss of NDCG@10, and each choice is checked on held-out users (100 random splits). Weights chosen on other users' logs exceed the budget in 38% of checks and twice it in 23%, against 20% and 5% when chosen on fully observed feedback. Twofold excesses concentrate on calibrated re-ranking of the seven models trained on positive plays (56% against none). There the logs understate the accuracy cost, especially when re-ranking shifts lists toward longer videos; a duration-adjusted label lowers it only to 37% (against 4%). Uniform 1% subsamp
    
[^202]: 跨病因与严重程度的构音障碍语音识别系统性研究

    A Systematic Study of Dysarthric Speech Recognition across Etiologies and Severity Levels

    [https://arxiv.org/abs/2612.13859](https://arxiv.org/abs/2612.13859)

    该研究基于Speech Accessibility Project数据集，系统评估了TDT与RNNT两种架构在五种构音障碍病因下的识别性能，并通过融合病因与严重程度标签的多任务学习微调，将词错误率降至15.54%（相对降低31.8%）。

    

    自动语音识别（ASR）在典型语音上已取得了极高的准确率，但对于患有运动性言语障碍的说话者，其性能会显著下降。这一性能差距直接限制了最需要ASR技术的辅助功能及下游应用。在本工作中，我们基于语音无障碍项目数据集，对构音障碍语音的ASR进行了系统性研究。该数据集包含五种病因的语音：肌萎缩侧索硬化症（ALS）、脑瘫、唐氏综合征、帕金森病和中风。我们评估了Token与时长转换器（TDT）和RNN转换器（RNNT）两种架构，在低秩适配和全量微调两种方式下进行测试，并通过针对病因标签和预测严重程度标签的多任务学习加以增强，以建模不同患病人群以及语音的可懂度与自然度。我们最优的系统实现了15.54%的词错误率（WER），相对降低了31.8%。

    arXiv:2612.13859v1 Announce Type: cross  Abstract: Automatic speech recognition (ASR) has achieved remarkable accuracy on typical speech. However, performance degrades substantially for speakers with motor speech disorders. This performance gap directly limits the assistive and downstream applications where ASR is needed most. In this work, we present a systematic study of ASR for dysarthric speech using the Speech Accessibility Project dataset, which contains speech from five etiologies: amyotrophic lateral sclerosis (ALS), cerebral palsy, Down syndrome, Parkinson's disease, and stroke. We evaluate two architectures, Token-and-Duration Transducers (TDT) and RNN-Transducers (RNNT), under both low-rank adaptation and full fine-tuning, augmented with multi-task learning over etiology and predicted severity labels to capture different populations alongside speech intelligibility and naturalness. Our best system achieves a word error rate (WER) of 15.54%, representing a 31.8% relative redu
    
[^203]: 已训练复合网络的大数定律与中心极限定理

    Law of Large Numbers and Central Limit Theorem for Trained Compositional Networks

    [https://arxiv.org/abs/2612.13817](https://arxiv.org/abs/2612.13817)

    该论文针对梯度流训练的随机初始化深度残差网络建立了适定的连续统训练动力学，并证明了定量大数定律（均方误差 $O(L^{-1})$）与泛函中心极限定理（$L^{-1/2}$ 尺度涨落），其极限涨落由耦合的前向—伴随—参数线性系统描述。

    

    我们研究了通过梯度流训练的随机初始化残差网络在大深度下的行为，其中每个残差块的状态和参数维度保持固定。在逆深度残差缩放以及相应的梯度流重缩放下，我们构造了一个自洽的连续统训练动力学，该动力学能够容纳依赖深度的初始化规律，并建立了其适定性。在适当的正则性假设下，我们证明了已训练的前向态和伴随态的定量大数定律，在任意固定的有限训练时间区间上，均方误差为 $O(L^{-1})$ 阶，其中 $L$ 为网络深度。我们进一步在训练时间与深度上联合建立了相应涨落在 $L^{-1/2}$ 尺度下的泛函中心极限定理。极限涨落由一个以中心化高斯场驱动的耦合线性前向—伴随—参数系统刻画。

    arXiv:2612.13817v1 Announce Type: cross  Abstract: We study the large-depth behavior of randomly initialized residual networks trained by gradient flow, with the state and parameter dimensions of each residual block kept fixed. Under inverse-depth residual scaling and a corresponding rescaling of the gradient flow, we formulate a self-consistent continuum training dynamics that accommodates depth-dependent initialization laws and establish its well-posedness. Under suitable regularity assumptions, we prove a quantitative law of large numbers for the trained forward and adjoint states, with mean-square errors of order $O(L^{-1})$ over any fixed finite training-time interval, where $L$ is the network depth. We further establish a functional central limit theorem for the corresponding fluctuations at the scale $L^{-1/2}$, jointly in training time and depth. The limiting fluctuations are characterized by a coupled linear forward--adjoint--parameter system driven by a centered Gaussian fiel
    
[^204]: 排序并非决策：面向机器人策略部署的任意时刻遗憾保证

    Ranking Is Not Deciding: Anytime Regret Guarantees for Robot Policy Deployment

    [https://arxiv.org/abs/2612.13815](https://arxiv.org/abs/2612.13815)

    该论文提出了一种具有任意时刻遗憾保证的方法，用于判断在有限真实机器人试验下何时有足够证据自信地部署接近最优的策略，从而最小化测试所需的机器人时间。

    

    一个机器人团队可能针对同一任务训练了多个策略，但需要从中选择一个进行部署。每个策略控制机器人的动作，选择了较差的策略可能导致反复失败。为了比较这些策略，团队可以在真实机器人上运行每个策略，但这些试验需要占用机器人和操作员的时间。在试验次数有限的情况下，某个策略可能看起来是最好的，而实际上另一个策略表现更优。这就引出了一个实际问题：现有证据是否足以部署当前的选择，还是应该花更多时间进行测试？基于仿真的评估提供了低成本的策略估计，但真实机器人部署仍需考虑性能的不确定性。序贯方法可以指导测试与停止决策，但其对错误选择风险的估计可能过于宽松，或在停止之前无法获得。我们试图确定何时存在足够的证据，能够以最少的机器人使用时间，自信地部署一个接近最优的策略。我们提出了 D...

    arXiv:2612.13815v1 Announce Type: cross  Abstract: A robotics team may have several trained policies for the same task but needs to choose one to deploy. Each policy controls the robot's actions, and choosing a poor one can lead to repeated failures. To compare them, the team can run each policy on a real robot, but these trials require robot and operator time. With limited trials, one policy may appear best even when another performs better. This raises a practical question: is there enough evidence to deploy the current choice, or should we spend more time testing? Simulation-based evaluation offers inexpensive policy estimates, but real-robot deployment still requires accounting for performance uncertainty. Sequential methods guide testing and stopping, but their estimates of the risk of a poor choice can be loose or unavailable before stopping. We seek to determine when there is enough evidence to confidently deploy a policy close to the best with minimal robot time. We introduce D
    
[^205]: BiTonic：在FP8张量核心上解锁面向长上下文LLM解码的NVFP4 KV缓存

    BiTonic: Unlocking NVFP4 KV Cache for Long-Context LLM Decoding on FP8 Tensor Cores

    [https://arxiv.org/abs/2612.13790](https://arxiv.org/abs/2612.13790)

    BiTonic提出了一个FP8执行流水线，通过定点缩放数值预处理、在线分页打包与寄存器直连重建等协同设计，使Hopper GPU上无需反量化即可高效解码NVFP4 KV缓存，相比BF16、FP8、INT4和NVFP4基线实现最高2.60倍的几何平均解码加速，同时保持接近BF16的准确率并已集成到vLLM中。

    

    低比特键值（KV）缓存可以缓解长上下文LLM服务中的存储压力。NVFP4将4位数据载荷与分层缩放因子相配对，但在Hopper架构上高昂的反量化开销可能会抵消其带来的带宽节省。我们提出了BiTonic，一个在Hopper上高效执行NVFP4 KV缓存解码的FP8流水线。它协同设计了定点缩放的数值预处理、在线分页打包以及寄存器直连的K矩阵重建。平滑化技术解决了重建范围受限的问题，而布局匹配的更新无需重新打包现有缓存条目，即可为协同反量化与注意力计算生成所需的操作数。在NVIDIA H100上覆盖2K至128K的上下文长度范围，BiTonic相比BF16、FP8、INT4和NVFP4 KV基线分别实现了2.60倍、2.01倍、2.29倍和2.54倍的几何平均解码加速，同时在评估任务上保持了接近BF16 KV的平均准确率。集成到vLLM中后，它带来了1.83–2.07倍的峰值端到端加速。

    arXiv:2612.13790v1 Announce Type: cross  Abstract: Low-bit Key-Value (KV) caches alleviate storage pressure in long-context LLM serving. NVFP4 pairs 4-bit payloads with hierarchical scales, but costly dequantization on Hopper can offset its bandwidth savings. We present BiTonic, an FP8 execution pipeline for efficient NVFP4 KV cache decoding on Hopper. It co-designs fixed-scale numerical preparation, online paged packing, and register-direct K reconstruction. Smoothing addresses reconstruction-range constraints, while layout-matched updates produce operands for cooperative DQ and attention computation without repacking existing cache entries. On NVIDIA H100 across 2K--128K contexts, BiTonic achieves geometric mean decoding speedups of 2.60$\times$, 2.01$\times$, 2.29$\times$, and 2.54$\times$ over BF16, FP8, INT4, and NVFP4 KV baselines, respectively, while retaining average accuracy close to BF16 KV on the evaluated tasks. Integrated into vLLM, it delivers 1.83--2.07$\times$ peak end-
    
[^206]: PKET：一种采用光子核自注意力机制的旋转机械故障诊断Transformer

    PKET: A Transformer with Photonic Kernel Self-Attention for Rotating Machinery Fault Diagnosis

    [https://arxiv.org/abs/2612.13788](https://arxiv.org/abs/2612.13788)

    提出了一种融合光子核自注意力机制的光子核增强Transformer（PKET），通过可训练的光子特征映射构建半正定核Gram矩阵并生成非负注意力权重，以应对旋转机械故障诊断中的噪声干扰与分布偏移问题。

    

    旋转机械故障诊断面临诸多挑战：干扰与噪声会掩盖微弱的故障特征，转速相关的变化会增加类内差异，而训练与测试数据之间运行工况的不同还会引发分布偏移。为解决这一问题，本文提出了一种光子核自注意力机制，并将其融入Transformer编码器中，构建出光子核增强Transformer。PKSAM采用共享的查询/键投影和可训练的光子特征映射，其光子核自注意力得分即为光子化的查询-键内积，其中返回事件概率定义每个标量核值；成对的核值构成核Gram矩阵，在精确核概率下该矩阵是半正定的。PKSAM对核Gram矩阵进行行归一化以生成非负的注意力权重，并将其应用于值向量进行聚合。五种实验（摘要在此处截断）

    arXiv:2612.13788v1 Announce Type: cross  Abstract: Rotating-machinery fault diagnosis is challenged by interference and noise that mask weak fault signatures, speed-dependent changes that increase intra-class variability, and differing operating conditions between training and test data that can induce distribution shifts. To address this problem, a Photonic Kernel Self-Attention Mechanism (PKSAM) is proposed and incorporated into a Transformer encoder to construct a Photonic Kernel Enhanced Transformer (PKET). PKSAM uses a shared query/key projection and a trainable photonic feature map. The photonic kernel self-attention score is the photonic query-key inner product, with the return-event probability defining each scalar kernel value; the pairwise values form a kernel Gram matrix that is positive semidefinite under exact kernel probabilities. PKSAM row-normalizes the kernel Gram matrix to produce nonnegative attention weights and applies them to value vectors for aggregation. Five ex
    
[^207]: 带均值-方差约束的条件最优传输

    Conditional optimal transport with mean-variance constraints

    [https://arxiv.org/abs/2612.13787](https://arxiv.org/abs/2612.13787)

    该论文将均值-方差约束引入条件最优传输框架，为无限深宽残差神经网络训练建立了约束 Wasserstein 梯度流理论，证明了非线性 Fokker–Planck 方程的适定性，并借助熵的强测地凸性得到全局 Polyak–Lojasiewicz 不等式，从而保证自由能向唯一极小值点指数收敛。

    

    我们为训练由平均场神经常微分方程所表示的无限深、无限宽残差神经网络，开发了一个受限的条件 Wasserstein 梯度流框架。受深度学习中参数归一化的启发，我们将 Carlen 和 Gangbo 提出的均值-方差约束纳入条件最优传输框架，并研究所产生的内在几何结构。我们推导出相应的非线性 Fokker–Planck 方程并证明其适定性。我们建立了链式法则，刻画了自由能的下降局部斜率，并将解识别为受约束的 Wasserstein 梯度流。利用熵在矩约束下的强测地凸性，我们得到了一个全局 Polyak–Lojasiewicz 不等式，并在一个定量条件下证明了自由能向其唯一极小值点的指数收敛。最后，我们对三个典型例子验证了我们的假设条件。

    arXiv:2612.13787v1 Announce Type: cross  Abstract: We develop a constrained conditional Wasserstein gradient flow framework for training infinitely deep and wide residual neural networks, represented by mean-field neural ordinary differential equations. Motivated by parameter normalization in deep learning, we incorporate the mean-variance constraints of Carlen and Gangbo into the conditional optimal transport framework and study the resulting intrinsic geometry. We derive the associated nonlinear Fokker--Planck equation and prove its well-posedness. We establish chain rules, characterize the descending local slope of the free energy, and identify the solutions as constrained Wasserstein gradient flows. Exploiting the strong geodesic convexity of entropy under the moment constraints, we obtain a global Polyak--Lojasiewicz inequality and prove exponential convergence to the unique minimizer of the free energy under a quantitative condition. Finally, we verify our assumptions for three n
    
[^208]: SkewGuard：基于数据血缘引导的预测流水线中静默特征不一致性定位方法

    SkewGuard: Lineage-Guided Localization of Silent Feature Inconsistencies in Forecasting Pipelines

    [https://arxiv.org/abs/2612.13786](https://arxiv.org/abs/2612.13786)

    SkewGuard 利用算子声明的数据血缘依赖与最终特征列差异的重叠来排序候选算子，并在真实服务输入上通过可信参考比对与代码重放进行验证，从而高效定位预测流水线中的静默特征转换错误。

    

    一次错误的特征转换可能让预测服务在故障持续存在的情况下继续运行，其错误会经由原本正确的算子不断传播。SkewGuard 根据各算子声明的依赖与其最终特征列中不一致部分的重叠程度对算子进行排序，然后在真实的线上服务输入上，将候选算子与可信参考实现进行比对。对于未被日志记录的取值，需要在原始快照和状态下重放已部署的代码；当此类证据不可用时，相应检查将保持未验证状态。在一个电力需求时间序列上，我们测试了150个受控场景，并使用两个固定预测器评估预测效果；验证与测试共享同一计算图和变更。四种允许使用的检查验证了全部120个单故障根因，相比之下，基于残差排序的验证和基于血缘拓扑的扫描分别只能验证100个。在预算为10时，平均总执行次数为：SkewGuard 为13.33次，残差排序验证为15.29次，首次发散验证为11.00次。

    arXiv:2612.13786v1 Announce Type: new  Abstract: An incorrect feature transformation can leave a forecasting service running while its error propagates through correct operators. SkewGuard ranks operators by the overlap between their declared dependencies and discrepant final feature columns. It then checks candidates against a trusted reference on their actual serving inputs. Unlogged values require replay of deployed code on its original snapshot and state; a check remains unverified when that evidence is unavailable. On one electricity-demand series, we test 150 controlled scenarios and assess forecasting effects with two fixed predictors; validation and testing share the graph and mutations. Four allowed checks verify all 120 single-fault roots, compared with 100 for both residual-ranked verification and lineage-topological scanning. At budget ten, mean total executions are 13.33 for SkewGuard, 15.29 for residual-ranked verification, and 11.00 for first-divergence verification with
    
[^209]: 稀疏数据下偏微分方程的观测调度与物理修正

    Observation Scheduling and Physical Correction for Partial Differential Equations with Sparse Data

    [https://arxiv.org/abs/2612.13784](https://arxiv.org/abs/2612.13784)

    论文提出APOD方法，发现在基于扩散模型的稀疏观测PDE重建中，自适应传感器权重调度贡献了几乎全部的误差降低，而物理修正（可微rollout）主要在周期性流动的初始涡量恢复中发挥关键作用。

    

    流场终态的稀疏测量通过控制偏微分方程（PDE）约束其初始条件。在自适应PDE观测扩散（APOD）方法中，传感器损失通过冻结的DiffusionPDE去噪器引导含噪状态。APOD将去噪预测的副本向观测值移动，并将残差梯度投影到未测量的条目上。在匹配的输出阶段，改变传感器权重调度几乎解释了APOD相对于已发布采样器实现的全部平均误差降低，该结论在Darcy流和有界流的双向重建以及Poisson和Helmholtz反演中均成立。物理修正在周期性流动的初始涡量恢复中贡献最为显著。在原始去噪器路径上，用可微rollout替换已发布的终场惩罚，在两个测试权重下对平均误差影响甚微。在投影更新中使用相同的rollout……

    arXiv:2612.13784v1 Announce Type: cross  Abstract: Sparse measurements of a flow's final state constrain its initial condition through the governing partial differential equation (PDE). In Adaptive PDE-Observation Diffusion (APOD), the sensor loss guides the noisy state through the frozen DiffusionPDE denoiser. APOD moves a copy of the denoised prediction toward the observations and projects the residual gradient onto its unmeasured entries. At matched output stages, changing the sensor-weight schedule accounts for nearly all of APOD's mean error reduction over our implementation of the released sampler in both directions of Darcy and bounded flow, and in Poisson and Helmholtz inversion. Physical correction makes its clearest contribution to recovering initial vorticity in periodic flow. On the raw denoiser path, replacing the released terminal-field penalty with a differentiable rollout changes mean error little at either tested weight. Using the same rollout in a projected update low
    
[^210]: 大语言模型能否在无需重新训练的情况下在模拟存内计算中存续？

    Can LLMs Survive Analog In-Memory Computing Without Retraining?

    [https://arxiv.org/abs/2612.13774](https://arxiv.org/abs/2612.13774)

    该研究通过包含1,509个仿真芯片、7个大语言模型和5种存储技术的预注册仿真发现，参数量不低于20亿的模型在模拟存内计算中存在一个急剧的单次访问读取噪声阈值，该阈值可跨存储技术迁移，无需重新训练即可预测已发布模型检查点能否在此类硬件上直接存续。

    

    模拟存内计算（AIMC）通过在存储阵列内部直接计算矩阵-向量乘积，有望大幅降低大语言模型（LLM）推理的能耗，但其运算带有噪声，且已发布的模型检查点能否在不重新训练的情况下直接编程写入此类硬件仍是未知数。我们通过一项预先注册的仿真研究来解决这一问题：涵盖1,509个仿真芯片、七个参数量从8亿到90亿的LLM，以及五种存储技术（SRAM、CMOS、FeFET、ReRAM、PCM），并在留出的GSM8K数据集上进行评估。我们发现，每个参数量达到20亿及以上的模型在单次访问读取噪声方面都存在一个急剧的阈值：低于该阈值时准确率保持平稳，而噪声升高两到三倍后准确率会急剧崩溃。该阈值仅在一种存储技术上测得，但在预测所有五种技术上的存续类别时，其表现优于跨模型共享的单一信噪比（SNR）阈值：在探索性分析中，它在42个条件中正确分类了37个高于准确率下限的条件，而对比方法仅正确分类29个（差异为8，95%置信区间……

    arXiv:2612.13774v1 Announce Type: cross  Abstract: Analog in-memory computing (AIMC) could cut the energy of large language model (LLM) inference by computing matrix-vector products inside memory arrays, but its arithmetic is noisy, and whether a published checkpoint can be programmed into such hardware without retraining is unknown. We address this with a pre-registered simulation study: 1,509 simulated chips, seven LLMs of 0.8 to 9 billion parameters, and five memory technologies (SRAM, CMOS, FeFET, ReRAM, PCM), evaluated on held-out GSM8K. We find that each model of 2B parameters or more has a sharp threshold in per-access read noise: accuracy is flat below it and collapses over a two- to three-fold rise. Measured on one technology, this threshold outperforms a single SNR threshold shared across models at predicting the survival class on all five: in an exploratory analysis it classifies 37 of 42 conditions above the accuracy floor correctly, against 29 (difference 8, 95 percent CI 
    
[^211]: 异步注意力

    Async Attention

    [https://arxiv.org/abs/2612.13771](https://arxiv.org/abs/2612.13771)

    提出异步注意力方法，将注意力输出的使用延迟到后续步骤以将其移出关键路径，在平均准确率仅下降0.3个百分点的前提下，于128k-10M上下文长度上实现数倍的注意力解码延迟降低，同时保持GPU显存占用恒定。

    

    长上下文LLM解码速度慢且内存消耗大，因为各层必须等待注意力机制读取不断增长的KV缓存，而这些缓存会占满稀缺的GPU显存。我们提出了异步注意力，它将注意力输出的使用延迟到后续步骤，从而将注意力从关键路径上移除。在解码阶段，异步注意力可以与后续层并行运行，可以对相邻token进行批处理以共享KV缓存读取，也可以在CPU上基于卸载的KV缓存/向量数据库以稀疏注意力/检索的方式运行，从而在隐藏其延迟的同时保持GPU显存占用恒定。预填充和序列并行训练并未得到加速。我们在约120亿参数的MoE模型和约3.5万亿训练token的规模上进行了受控消融实验。平均准确率仅下降0.3个百分点。作为交换，在128k至10M的上下文长度范围内，异步注意力将注意力解码延迟降低了1.9-4.9倍（GPU上的密集注意力）、3.3-7.5倍（GPU上的稀疏注意力），以及至少52-12倍（截断）。

    arXiv:2612.13771v1 Announce Type: cross  Abstract: Long-context LLM decoding is slow and memory-intensive since layers wait for attention to read a growing KV cache that fills scarce GPU memory. We introduce asynchronous attention (async attention), which delays the use of attention outputs to later steps, taking attention off the critical path. During decode, async attention can run in parallel with subsequent layers, be batched across adjacent tokens to share KV-cache reads, or run as sparse attention/retrieval on CPU over an offloaded KV cache / vector database, hiding its latency while keeping GPU memory usage constant. Prefill and sequence-parallel training are not sped up. We run controlled ablations at a scale of ~12B-parameter MoEs and ~3.5T training tokens. Average accuracy drops by 0.3 percentage points. In exchange, across context lengths of 128k-10M, async attention reduces the attention decode latency by 1.9-4.9x (dense on GPU), 3.3-7.5x (sparse on GPU), and at least 52-12
    
[^212]: AI智能体能否修复患者世界模型？

    Can AI Agents Repair Patient World Models?

    [https://arxiv.org/abs/2612.13763](https://arxiv.org/abs/2612.13763)

    研究发现，Claude和Codex等AI智能体能够在无梯度、无真值的条件下通过编辑权重修复患者世界模型在特定问题上的药物效应预测，但这种修复在未被问及的情景（如停药或剂量显著改变）下普遍失效，揭示了权重空间编程的局限性与潜在风险。

    

    通过编辑患者世界模型权重的AI智能体——权重空间编程的一种实例——可以修复模型在所问问题上的药物效应预测，但在无人问及之处仍保持错误。在药物效应已知的模拟重症监护室中，Claude和Codex在没有梯度、也没有真值的情况下编辑已训练好的模型，以纠正模型对胰岛素和去甲肾上腺素加倍与减半效应的预测。我们对每次编辑在所问问题、未被问及的剂量以及所有模型输出上进行评分。在胰岛素加倍的情形下，23个提交中仅有2个在95%区间内将预测误差控制在真实效应的十分之一以内，且两者都是Claude在第一个模型上的结果。即便如此，这些修复在无人问及的情景中依然失败：当胰岛素停用时，包括我们的参考脚本在内的所有修正全部失败；当胰岛素用量增至三倍时，20个胰岛素编辑中有19个不合要求。在未经检查的输出上，其他模型上的17个提交中有6个通过了拟合检查，但其总对数损失却超出了训练随机种子之间的波动范围。

    arXiv:2612.13763v1 Announce Type: cross  Abstract: AI agents that edit a patient world model's weights, an instance of weight-space programming, can repair its drug effect on the question asked, yet leave it wrong where no one asked. In simulated intensive care units with known drug effects, Claude and Codex edited trained models, without gradients or the truth, to correct their predicted effects of doubling and halving insulin and norepinephrine. We scored every edit on the questions asked, unasked doses, and every model output. On doubled insulin, 2 of 23 submissions came within a tenth of the true effect by 95% interval, both Claude's on the first model. Even these fail where no one asked: every correction, our reference script included, fails when insulin is stopped, and 19 of the 20 insulin edits fall short when it is tripled. On unchecked outputs, 6 of the 17 submissions on other models pass the fit check yet raise total log loss beyond the spread between training seeds. Replayin
    
[^213]: 使用可解释加性模型在T2加权MRI上连续量化椎间盘退变

    Continuous Quantification of Intervertebral Disc Degeneration on T2-Weighted MRI Using Interpretable Additive Models

    [https://arxiv.org/abs/2612.13762](https://arxiv.org/abs/2612.13762)

    该研究提出了一种基于可解释加性模型的连续评分方法，从单一T2加权MRI序列量化腰椎间盘退变程度，在保持Pfirrmann分级高准确性（kappa 0.870）的同时，对图像扰动和数据源变化表现出高度稳定性（ICC 0.949）。

    

    Pfirrmann分级将腰椎间盘退变归纳为五个类别。我们评估了从矢状位T2加权磁共振成像得出的连续评分的可解释性，以及其在图像扰动和不同数据源下的稳定性。这项回顾性研究纳入了来自一个医院队列和两个公开数据集的774名患者和2,322个椎间盘。一个加性有序模型结合了来自单一序列的临床测量、影像组学特征、深度特征和张量描述符。各特征贡献相加得到一个潜在评分，该评分可映射到预期的Pfirrmann分级。在五次重复的患者分组五折评估中，平均二次加权kappa为0.870，平均绝对分级误差为0.240。在原始分析中，原始图像与八种受控扰动下，连续评分的组内相关系数为0.949，其解码分级的组内相关系数为0.902；平均绝对评分漂移……

    arXiv:2612.13762v1 Announce Type: new  Abstract: Pfirrmann grades summarize lumbar disc degeneration in five categories. We evaluated the interpretability of a continuous score derived from sagittal T2-weighted magnetic resonance imaging and its stability under image perturbation and across data sources. This retrospective study included 774 patients and 2,322 discs from a hospital cohort and two public datasets. An additive ordinal model combined clinical measurements, radiomic features, deep features and tensor descriptors from a single sequence. Feature contributions sum to a latent score that maps to an expected Pfirrmann grade. Across five repeated patient-grouped five-fold evaluations, mean quadratic-weighted kappa was 0.870 and mean absolute grade error was 0.240. In the original analysis, the original images and eight controlled perturbations yielded intraclass correlation coefficients of 0.949 for the continuous score and 0.902 for its decoded grade; mean absolute score drift 
    
[^214]: 达尔文训练：基于训练历史的软重加权噪声标签学习方法

    Darwinian Training: History-Dependent Soft Reweighting for Learning with Noisy Labels

    [https://arxiv.org/abs/2612.13761](https://arxiv.org/abs/2612.13761)

    本文提出了一种名为“达尔文训练”的单网络方法，通过从每个样本的训练历史中估计其“适应度”并持续调整其对损失的贡献，有效应对噪声标签问题，且无需干净验证数据或额外网络。

    

    深度神经网络可能会记住损坏的训练标签，从而损害泛化能力。现有方法通常通过样本选择、鲁棒损失函数、多网络训练或基于干净验证数据的元学习来应对标签噪声问题。我们提出了达尔文训练，这是一种单网络方法，它从每个样本的训练历史中估计该样本的“适应度”，并持续调整该样本对损失函数的贡献。所有样本都以严格为正的权重保留在训练过程中，且该方法既不需要干净的验证数据，也不需要额外的网络。我们将达尔文训练与六个基线方法进行了比较，包括标准训练、近似均值匹配的随机权重对照、Co-teaching、广义交叉熵（GCE）、Meta-Weight-Net（MW-Net）以及倾斜经验风险最小化（TERM）。我们在CIFAR-10、CIFAR-100和Fashion-MNIST数据集上，在20%-60%的对称标签噪声条件下，使用相同的骨干网络对这些方法进行了评估。

    arXiv:2612.13761v1 Announce Type: new  Abstract: Deep neural networks can memorise corrupted training labels, compromising generalisation. Existing methods address label noise through sample selection, robust objectives, multi-network training, or meta-learning with clean validation data. We introduce Darwinian Training, a single-network method that estimates each sample's fitness from its training history and continuously adapts that sample's contribution to the loss. All samples remain in training with strictly positive weights, and the method requires neither clean validation data nor an additional network. We compare Darwinian Training with six baselines including standard training, an approximately mean-matched random-weight control, Co-teaching, Generalized Cross Entropy (GCE), Meta-Weight-Net (MW-Net), and tilted empirical risk minimisation (TERM). We evaluate these methods on CIFAR-10, CIFAR-100, and Fashion-MNIST under 20-60% symmetric label noise, using a common backbone, fiv
    
[^215]: SHAPE：面向概率时间序列预测的偏移感知偏好对齐

    SHAPE: Shift-Aware Preference Alignment for Probabilistic Time Series Forecasting

    [https://arxiv.org/abs/2612.13760](https://arxiv.org/abs/2612.13760)

    本文提出SHAPE框架，首次从偏好对齐的视角重新思考概率时间序列预测中的分布偏移问题，通过学习偏好信号引导扩散模型抑制发生偏移的预测模式，从而在分布偏移下同时实现准确且校准良好的预测。

    

    概率时间序列预测（PTSF）对于风险敏感型应用至关重要，其目标是提供准确的预测和可靠的不确定性估计。然而，现实世界中的概率时间序列预测常常面临分布偏移问题，即未来的时间动态偏离历史观测，这使得预测分布难以同时保持准确性和校准性。近期的条件扩散模型通过调整条件机制、去噪先验或终端分布来应对分布偏移。然而，它们标准的监督去噪目标主要规定了模型应该拟合什么，而对于应该抑制哪些发生偏移的预测模式提供的指导有限。为了解决这一问题，我们从偏好对齐的视角重新思考概率时间序列预测中的分布偏移，并提出了一种新颖的偏移感知偏好对齐框架 SHAPE。通过学习真实未来时间序列与d……（摘要在此处被截断）

    arXiv:2612.13760v1 Announce Type: new  Abstract: Probabilistic time series forecasting (PTSF) is critical for risk-sensitive applications, as it aims to provide accurate predictions with reliable uncertainty estimates. However, real-world PTSF often faces distribution shift, where future temporal dynamics deviate from historical observations, making it difficult for predictive distributions to remain both accurate and calibrated. Recent conditional diffusion models address distribution shift by adapting conditioning mechanisms, denoising priors, or terminal distributions. Yet their standard supervised denoising objectives primarily specify what the model should fit and provide limited guidance on which shifted predictive modes to discourage. To address this issue, we rethink distribution shift in PTSF from a preference alignment perspective and propose SHAPE, a novel SHift-Aware PrEference alignment framework. By learning preference signals between ground-truth future time series and d
    
[^216]: 下一代ETA预测：面向按需配送的不确定性感知概率多任务建模

    Next-Generation ETA Prediction: Uncertainty-Aware Probabilistic Multi-Task Modeling for On-Demand Delivery

    [https://arxiv.org/abs/2612.13759](https://arxiv.org/abs/2612.13759)

    本文提出DoorDash下一代ETA系统，通过基于FiLM的概率化基础模型、跨区域一致的多任务架构，以及将ETA窗口生成建模为约束优化的两层架构，实现了不确定性感知的精准配送时间预测。

    

    准确的预计到达时间（ETA）预测是按需配送平台的核心，然而它必须在快速的分布变化、异构的地理区域、商户合作伙伴与消费者，以及长尾运营边缘场景下运行。在市场规模下，ETA代表着一种承诺，即使是微小的误差也可能对消费者体验和运营效率产生显著的累积影响。我们提出了DoorDash的下一代ETA系统，该系统建立在四项贡献之上。第一，一个基于特征级线性调制（FiLM）的基础模型，支持点估计和概率输出头。第二，一个多任务架构，能够在不同产品和地理区域之间联合产生一致的ETA。第三，我们将面向消费者的ETA时间窗口生成转化为一个约束优化问题，并将其分解为两层架构，将注重准确性的建模与业务感知的策略相分离。第四，我们将概率建模与……（原文摘要在此处截断）

    arXiv:2612.13759v1 Announce Type: new  Abstract: Accurate estimated time of arrival (ETA) prediction is central to on-demand delivery platforms, yet it must operate under rapid distribution shifts, heterogeneous geographies, merchant partners, and consumers, as well as long-tailed operational edge cases. At marketplace scale, ETAs represent a promise, where even small errors can compound into substantial impacts on consumer experience and operational efficiency.   We present DoorDash's next-generation ETA system, built on four contributions. First, a Feature-wise Linear Modulation (FiLM) based Base Model supporting point and probabilistic output heads. Second, a multi-task architecture that jointly produces consistent ETAs across surfaces and geographies. Third, we cast consumer-facing ETA window generation as a constrained optimization problem and decompose it into a two-layer architecture that separates accuracy-focused modeling from business-aware policy. Fourth, we pair probabilist
    
[^217]: PIKA：用于冰川物质平衡预测的物理信息Koopman自编码器

    PIKA: A Physics-Informed Koopman Autoencoder for Glacier Mass Balance Forecasting

    [https://arxiv.org/abs/2612.13758](https://arxiv.org/abs/2612.13758)

    PIKA是一种紧凑的物理信息Koopman自编码器，仅用约为LSTM九分之一的参数，即可基于历史观测和气候变量预测未来五年的冰川物质平衡，性能相当且具备可解释性和校准的预测区间。

    

    人为变暖正在导致全球冰川物质持续流失，威胁季节性融水供应并加剧海平面上升。然而，多年期冰川物质平衡预测仍然困难，因为实地观测稀疏且地理分布存在偏差。我们提出了PIKA，一个紧凑的物理信息Koopman自编码器，它可以从历史观测数据、气候变量和冰川属性出发，预测未来五年的年度冰川物质平衡，且无需卫星图像。在包含121个冰川的全球基准测试中，PIKA达到了与标准LSTM相当的性能，而所使用的参数数量约为后者的九分之一。它还提供了共形校准的预测区间，并展示了一个具有可解释时间尺度（约3.5年）的有界潜在记忆。种子配对的消融实验未能证明任何单个组件在IID精度上具有优势。相反，我们认为该模型紧凑、结构化的设计……（原文在此处截断）

    arXiv:2612.13758v1 Announce Type: new  Abstract: Anthropogenic warming is driving sustained glacier mass loss worldwide, threatening seasonal meltwater supplies and contributing to sea-level rise. Yet multi-year glacier mass-balance forecasting remains difficult because in situ observations are sparse and geographically biased. We present PIKA, a compact Physics-Informed Koopman Autoencoder that predicts five years of annual glacier mass balance from historical observations, climate variables, and glacier attributes, without satellite imagery. Across a global benchmark of 121 glaciers, PIKA achieves performance comparable to a standard LSTM while using roughly one-ninth as many parameters. It also provides conformally calibrated prediction intervals and exposes a bounded latent memory with an interpretable timescale of about 3.5 years. Seed-paired ablations do not resolve an IID accuracy advantage for any individual component. Instead, we suggest that the model's compact, structured de
    
[^218]: 基于人口调查数据的监督机器学习预测亲密伴侣暴力

    Supervised Machine Learning for Predicting Intimate Partner Violence from Population-Based Survey Data

    [https://arxiv.org/abs/2612.13757](https://arxiv.org/abs/2612.13757)

    本研究构建了一个结合MICE缺失值插补、SMOTE类别平衡处理、八种机器学习算法优化以及SHAP和LIME可解释性分析的完整机器学习流程，实现了基于人口调查数据的亲密伴侣暴力预测。

    

    亲密伴侣暴力（IPV）是最普遍存在的性别暴力形式之一，对包括加纳在内的各个社会中妇女的健康、安全和福祉构成重大威胁。本研究开发了一个稳健且可解释的机器学习流程，利用人口统计、社会经济和行为数据来预测亲密伴侣暴力。数据预处理采用链式方程多重插补（MICE）处理缺失值，并采用合成少数类过采样技术（SMOTE）解决类别不平衡问题。共训练并使用GridSearchCV优化了八种分类算法，即决策树、随机森林、K近邻（KNN）、逻辑回归、人工神经网络（ANN）、XGBoost、CatBoost和LightGBM。模型性能通过标准评估指标、受试者工作特征（ROC）曲线和混淆矩阵进行评价。研究还采用SHAP和LIME来增强模型的可解释性。

    arXiv:2612.13757v1 Announce Type: new  Abstract: Intimate partner violence (IPV) is one of the most pervasive forms of gender-based violence, posing significant threats to women's health, safety, and well-being across societies, including Ghana. This study develops a robust and interpretable machine learning pipeline for predicting IPV using demographic, socioeconomic, and behavioural data. Data preprocessing involved Multiple Imputation by Chained Equations (MICE) to handle missing values and the Synthetic Minority Over-sampling Technique (SMOTE) to address class imbalance. Eight classification algorithms, namely Decision Tree, Random Forest, K-Nearest Neighbours (KNN), Logistic Regression, Artificial Neural Network (ANN), XGBoost, CatBoost, and LightGBM, were trained and optimized using GridSearchCV. Model performance was evaluated using standard metrics, receiver operating characteristic (ROC) curves, and confusion matrices. SHAP and LIME were employed to enhance model interpretabil
    
[^219]: 探索轻量级大语言模型在投资组合优化中的性能

    Exploring the Performance of Lightweight LLMs for Portfolio Optimization

    [https://arxiv.org/abs/2612.13753](https://arxiv.org/abs/2612.13753)

    研究表明小型语言模型（SLMs）在投资组合优化中，于小规模问题上可超越Markowitz均值-方差优化等传统方法，在大规模问题上可与最先进的分布鲁棒优化（DRO）方法表现相当，适合需要本地部署保障数据安全的金融应用场景。

    

    我们研究了小型语言模型（SLMs，即参数量小于10B的轻量级大语言模型）在投资组合优化任务上的表现，以评估其对于需要本地部署模型以确保敏感数据安全的金融任务的可行性。我们探索了多个SLM提供商和模型规模，以比较SLM之间的相对性能。我们发现，对于资产数量较少的小规模问题，SLM可以超越Markowitz均值-方差优化等多种标准方法；而对于资产数量较多的场景，SLM的表现与Wasserstein分布鲁棒优化（DRO）等最先进方法相当。我们通过提示消融敏感性图谱深入研究SLM的决策过程，以解释SLM如何进行投资组合优化。我们在GitHub上发布了代码库，邀请其他人复现和扩展我们的工作。

    arXiv:2612.13753v1 Announce Type: cross  Abstract: We investigate the performance of Small Language Models (SLMs) (lightweight LLMs with less than 10B parameters) on the task of portfolio optimization to assess their feasibility for financial tasks that require on-prem deployment of models to ensure the security of sensitive data. We explore a number of SLM providers and sizes to compare the relative performance within SLMs. We find that SLMs can outperform a number of standard methods like Markowitz mean-variance optimization for small-scale problems with few assets, while performing comparably to state-of-the-art methods like Wasserstein Distributionally Robust Optimization (DRO) for scenarios with larger number of assets. We deep dive into the SLM's decision making using prompt ablation sensitivity maps to explain how SLMs perform portfolio optimization. We release our codebase on GitHub to invite others to replicate and extend our work.
    
[^220]: Mamba状态空间模型中的保一致性选择性

    Consistency-Preserving Selectivity in Mamba State Space Models

    [https://arxiv.org/abs/2612.13751](https://arxiv.org/abs/2612.13751)

    该论文提出保一致性选择性离散化方法CPS-Mamba，揭示了选择性状态空间模型中O(Δ)的一致性-选择性权衡屏障，在实现最大选择性的同时保持全局二阶收敛精度，并在语言建模实验中达到与Mamba-3相当的性能。

    

    选择性状态空间模型将连续时间动力学与数据依赖的离散化相结合。我们证明，对于单门控双端点选择性递推，一致的三阶局部缺陷成立当且仅当端点权重保持在中点的O(Δ)范围内，这意味着存在一个尖锐的O(Δ)一致性-选择性屏障。我们提出了保一致性选择性离散化方法以及CPS-Mamba模型，其共享门控在保持全局二阶收敛的同时达到了这一最大选择性尺度。对于足够丰富的激励类，同一标量门控家族无法实现一致局部误差O(Δ⁴)。数值实验复现了预测的收敛阶以及规律p(α)=min{2,1+α}。在约7800万参数、1亿训练token的受控语言建模实验中，CPS-Mamba与Mamba-3保持实用相当的性能，并优于非选择性的固定中点基线。

    arXiv:2612.13751v1 Announce Type: cross  Abstract: Selective state space models couple continuous-time dynamics with data-dependent discretization. We show that, for a one-gate two-endpoint selective recurrence, a uniform cubic local defect holds if and only if the endpoint weight remains within \(O(\Delta)\) of the midpoint, implying a sharp \(O(\Delta)\) consistency--selectivity barrier. We introduce Consistency-Preserving Selective Discretization and CPS-Mamba, whose shared gate attains this maximal selectivity scale while preserving global second-order convergence. The same scalar-gated family cannot achieve uniform local error \(O(\Delta^4)\) over a sufficiently rich forcing class. Numerical tests recover the predicted convergence orders and the law \(p(\alpha)=\min\{2,1+\alpha\}\). In controlled language-modeling experiments with approximately 78M parameters and 100M training tokens, CPS-Mamba remains at practical parity with Mamba-3 and outperforms the nonselective fixed-midpoin
    
[^221]: 分层凸性游程分解：有限样本弦-瓣恢复与可解释的液相色谱-质谱迁移

    Hierarchical Convexity-Run Decomposition: Finite-Sample Chord-Lobe Recovery and Interpretable LC-MS Transfer

    [https://arxiv.org/abs/2612.13745](https://arxiv.org/abs/2612.13745)

    该论文提出分层凸性游程分解（HCRD），通过以端点弦替代同符号曲率游程并递归处理，构建出可精确重构、可解释的瓣层级结构，并在高斯噪声下给出了有限样本边界恢复的严格概率保证（当 γ > η + 2τ 时以至少 1-δ 概率恢复边界），同时将其应用于可解释的液相色谱-质谱数据迁移。

    

    我们提出了分层凸性游程分解，这是一种有限的非线性变换，它将具有同一离散曲率符号的游程替换为端点弦，并在保留的节点上进行递归。其带符号残差构成一个可精确重构、可解释的瓣层级结构，且总计算量仅为关于节点的线性工作量。在一个显式的交替弦-瓣信号类上，我们证明了在高斯噪声下第一级边界与成分的可恢复性，包括近似采样连接点的恢复：若活跃曲率 γ、连接点偏离 η 与同时噪声阈值 τ 满足 γ > η + 2τ，则每个边界均以至少 1-δ 的概率被恢复。在 206,000 个模拟信号上，严格认证区域内的 80,000 次抽样中未观察到任何失败案例。结构性结果确立了有限终止性、仿射等变性、变差控制、硬映射的全局不连续性以及稳定伴随映射。在冻结且无需重拟合的迁移场景中……

    arXiv:2612.13745v1 Announce Type: cross  Abstract: We introduce Hierarchical Convexity-Run Decomposition (HCRD), a finite nonlinear transform that replaces runs of one discrete-curvature sign by endpoint chords and recurses on retained knots. Its signed residuals form an exactly reconstructing, interpretable lobe hierarchy with linear total knot-only work. On an explicit alternating chord-lobe class under Gaussian noise, we prove first-level boundary and component recovery, including approximate sampled joins: if active curvature $\gamma$, join departure $\eta$, and the simultaneous noise threshold $\tau$ satisfy $\gamma>\eta+2\tau$, every boundary is recovered with probability at least $1-\delta$. Across 206,000 simulated signals, zero failures were observed among 80,000 draws in the strict certified regions. Structural results establish finite termination, affine equivariance, variation control, global discontinuity of the hard map, and stable companions. In frozen no-refit transfers
    
[^222]: Super-P 是大型语言模型训练的算法复杂度类

    Super-P is the algorithmic complexity class of large language model training

    [https://arxiv.org/abs/2612.13731](https://arxiv.org/abs/2612.13731)

    该论文提出将程序规模作为新的计算资源，引入“尺度索引图灵机”模型并定义了Super-P复杂度类，用以刻画大型语言模型训练中NP难目标函数在参数规模超过临界尺度后变得可靠可解的独特现象。

    

    复杂度理论衡量的是固定程序的成本如何随输入长度的增长而变化。训练大型语言模型打破了这一框架：任务描述保持不变，增长的反而是程序本身。参数规模从10^8上升到10^12，每个参数被更新数万亿次，在此过程中一个NP难的目标函数变得可以被可靠求解。现有的复杂度类都无法描述这一现象，因为没有任何机器模型将程序规模视为一种计算资源。我们补充了这一资源：尺度索引图灵机拥有一个统一生成器，可生成声明规模为P的机器，并用固定的局部规则对其进行T次更新；经典机器正是该模型中P保持不变的切片。在这一模型内，我们定义了Super-P。它分类的是算法而非问题：如果一个过程的目标函数是NP难的，其更新规则的成本为多项式时间，并且存在一个临界尺度——低于该尺度时失败、高于该尺度时成功——那么该过程属于Super-P。我们证明了……的精确拟合训练（摘要在此处截断）。

    arXiv:2612.13731v1 Announce Type: cross  Abstract: Complexity theory measures how the cost of a fixed program grows with the length of its input. Training a large language model breaks that frame. The task description stays fixed; the program grows instead. Parameters rise from 10^8 to 10^12, and each is updated trillions of times. An NP-hard objective becomes reliably solvable along the way. No existing class states this, because no machine model treats program size as a resource.   We add that resource. A scale-indexed Turing machine has a uniform generator emitting a machine of declared size P, and a fixed local rule that updates it T times. Classical machines are the slice on which P is held constant. Within this model we define Super-P. It classifies algorithms, not problems. A process is in Super-P if its objective is NP-hard, its update rule costs polynomial time, and it has a critical scale below which it fails and above which it succeeds.   We prove that exact-fit training of 
    
[^223]: KTransformers-FineTune：超越卸载——布局感知与调度优化的异构MoE微调

    KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning

    [https://arxiv.org/abs/2612.13730](https://arxiv.org/abs/2612.13730)

    KT-FT通过CPU-GPU协同计算取代传统卸载方案，结合布局感知内存引擎、容偏斜调度和LoRA专家，将万亿参数MoE模型的微调吞吐量提升4.0至16.1倍，并支持128K token长上下文。

    

    在本地微调万亿参数的混合专家模型对于隐私敏感的场景适配至关重要，但现有的GPU-CPU卸载系统在稀疏MoE微调中受到PCIe带宽和内存膨胀的瓶颈制约。我们提出了KTransformers-FineTune（KT-FT），这是一种异构微调系统，它以协同计算取代传统卸载方式，使主机CPU成为MoE执行的积极参与者。KT-FT将布局感知的内存引擎与容偏斜调度相结合，消除了重新打包的开销、维持了高效的CPU执行，并避免了长上下文场景下的内存溢出故障。为了在紧张的GPU显存预算下进一步提升效用，KT-FT引入了LoRA专家（LoRA Experts），利用剩余显存来加速收敛并提升最终模型质量。在多个前沿MoE模型上，KT-FT实现了比先前卸载系统高4.0至16.1倍的微调吞吐量，并可扩展至128K token的上下文长度。

    arXiv:2612.13730v1 Announce Type: cross  Abstract: Fine-tuning trillion-parameter Mixture-of-Experts (MoE) models locally is essential for privacy-sensitive adaptation, but existing GPU-CPU offloading systems are bottlenecked by PCIe bandwidth and memory bloat in sparse MoE fine-tuning. We present KTransformers-FineTune (KT-FT), a heterogeneous fine-tuning system that replaces offloading with co-compute, turning the host CPU into an active participant in MoE execution. KT-FT combines a layout-aware memory engine with skew-tolerant scheduling to eliminate repacking overheads, sustain efficient CPU execution, and avoid out-of-memory failures at long context lengths. To further improve utility under tight GPU memory budgets, KT-FT introduces LoRA Experts, which use residual VRAM to accelerate convergence and improve final model quality. Across frontier MoE models, KT-FT delivers 4.0 to 16.1 times the fine-tuning throughput of prior offloading systems and scales to 128K-token contexts with
    
[^224]: LigerMoE：通过Warp特化的通信-计算融合实现高效专家并行

    LigerMoE: Efficient Expert Parallelism via Warp-Specialized Communication-Compute Fusion

    [https://arxiv.org/abs/2612.13720](https://arxiv.org/abs/2612.13720)

    LigerMoE提出了利用warp特化实现通信与计算重叠的持久化融合MoE内核，通过RDMA和对称缓冲区消除专家并行中的all-to-all通信瓶颈，在Qwen3-30B-A3B模型上实现了高达129%的吞吐量提升。

    

    最先进的大型语言模型依靠专家混合（MoE）层在保持计算效率的同时扩展模型容量。在大规模场景下，MoE模型依赖专家并行，其效率受到大量小型专家矩阵乘法和昂贵的all-to-all通信的限制。为解决这些瓶颈，我们提出了用于前向和反向传播的持久化融合MoE内核，利用warp特化技术使通信与计算重叠。这些内核使用远程直接内存访问（RDMA）在无需双向发送-接收协调的情况下访问远程GPU上的数据，同时预分配的对称缓冲区支持CUDA Graph执行，而无需预定义每个专家的token容量。在Qwen3-30B-A3B MoE模型上，我们的前向内核在8xH200和8xB200 GPU上分别比最强的现有基线实现了35%和129%的更高吞吐量。对于反向传播……（原文摘要在此处被截断）

    arXiv:2612.13720v1 Announce Type: cross  Abstract: State-of-the-art large language models rely on Mixture-of-Experts (MoE) layers to scale model capacity while maintaining computational efficiency. At scale, MoE models rely on expert parallelism, whose efficiency is limited by many small expert matrix multiplications and expensive all-to-all communication. To address these bottlenecks, we present persistent, fused MoE kernels for both the forward and backward passes that leverage warp specialization to overlap communication with computation. The kernels use remote direct memory access (RDMA) to access data on remote GPUs without bidirectional sender-receiver coordination, while preallocated symmetric buffers support CUDA Graph execution without requiring a predefined per-expert token capacity. On the Qwen3-30B-A3B MoE model, our forward kernel achieves 35% and 129% higher throughput than the strongest available baselines on 8xH200 and 8xB200 GPUs, respectively. For the backward pass, o
    
[^225]: MoEWeaver：在资源受限设备上实现高效且准确的MoE推理

    MoEWeaver: Efficient and Accurate MoE Inference on Resource-Constrained Devices

    [https://arxiv.org/abs/2612.13719](https://arxiv.org/abs/2612.13719)

    MoEWeaver通过将MoE专家拆分为适合GPU执行的共享基础部分和适合CPU执行的稀疏增量部分，并结合硬件感知的模型表示、执行流水线与运行时调度，在资源受限设备上同时实现了高吞吐量与高精度的推理，精度较压缩基线提升13.1%至57.1%。

    

    在资源受限设备上部署混合专家模型面临挑战，因为其专家参数规模庞大、占用大量资源。现有系统要么将专家卸载到CPU内存，由于缓慢的I/O而显著降低吞吐量；要么压缩模型以适配GPU内存，导致严重的精度损失。我们发现，将专家压缩为共享的基础部分和专家特有的增量部分，为克服这一权衡提供了契机：稠密的共享基础部分适合在GPU上执行，而紧凑且稀疏激活的增量部分则更适合CPU。这种方式保留了较大的增量部分以保证精度，同时不牺牲吞吐量。受此启发，MoEWeaver联合重新设计了硬件感知的模型表示、执行流水线和运行时调度，以实现高吞吐量、高精度的推理。在不同模型和硬件平台上的实验表明，MoEWeaver相比压缩基线将精度提升了13.1%至57.1%。

    arXiv:2612.13719v1 Announce Type: cross  Abstract: Deploying Mixture-of-Experts (MoE) models on resource-constrained devices is challenging due to their massive expert parameter footprint. Existing systems either offload experts to CPU memory, significantly reducing throughput due to slow I/O, or compress the model to fit GPU memory, causing substantial accuracy loss. We find that compressing experts into shared Bases and expert-specific Deltas offers an opportunity to overcome this trade-off: dense shared Bases favor GPU execution, while compact and sparsely activated Deltas are better suited to the CPU. This retains larger Deltas for accuracy without sacrificing throughput. Motivated by this, MoEWeaver jointly redesigns hardware-aware model representation, execution pipelining, and runtime scheduling to enable high-throughput, high-accuracy inference. Experiments across different models and hardware platforms show that MoEWeaver improves accuracy by 13.1%--57.1% over compression base
    
[^226]: 基于大型多模态模型的量化特征增强车联网（V2X）通信

    Large Multimodal Model-based V2X Communication with Quantized Feature Enhancement

    [https://arxiv.org/abs/2612.13712](https://arxiv.org/abs/2612.13712)

    本文提出了一种用于车联网通信的量化特征增强大型多模态模型框架QF-LMMV2X，通过前景-背景分离技术将感知数据反馈开销降低60%以上，实现了车辆感知数据解读与车辆任务控制命令生成的高效融合。

    

    大型多模态模型的最新进展显著促进了车联网通信系统与多种感知数据（如RGB图像和激光雷达点云）的融合。在本文中，我们提出了一种新颖的面向车联网通信的量化特征增强大型多模态模型框架（QF-LMMV2X）。QF-LMMV2X的核心思想是利用最先进的大型多模态模型来解读车辆感知数据，进而为车辆任务生成控制命令。为了降低感知数据反馈的开销，车载用户设备（VUE）捕获多模态感知数据，提取高层任务相关特征，并将紧凑的表示传输至路侧单元（RSU）。特别地，我们提出了一种前景-背景分离（FBS）技术，该技术对用于决策的前景物体的传输频率高于背景信息，从而将反馈开销降低60%以上。RSU对这些特征进行处理（摘要原文在此处被截断）。

    arXiv:2612.13712v1 Announce Type: cross  Abstract: Recent advances in large multimodal models (LMMs) have significantly enhanced the integration of vehicle-to-everything (V2X) communication systems with diverse sensing data, such as RGB images and LiDAR point clouds. In this paper, we propose a novel quantized feature-enhanced LMM framework for V2X communications (QF-LMMV2X). The key idea of QF-LMMV2X is to use a state-of-the-art LMM to interpret vehicular sensing data and then generate control commands for vehicular tasks. To reduce sensing data feedback overhead, vehicular user equipment (VUE) captures multimodal sensing data, extracts high-level task-relevant features, and transmits compact representations to a roadside unit (RSU). In particular, we propose a foreground-background separation (FBS) technique that transmits decision-making foreground objects more frequently than background information, reducing the feedback overhead by more than 60%. The RSU processes these features w
    
[^227]: 面向基于RPL的低功耗物联网网络中网络管理多攻击检测的开销感知多层图学习方法

    Overhead-Aware Multilayer Graph Learning for Network-Managed Multi-Attack Detection in RPL-Based Low-Power IoT Networks

    [https://arxiv.org/abs/2612.13702](https://arxiv.org/abs/2612.13702)

    本文提出一种开销感知的多层图学习框架，将网络快照建模为包含路由、链路质量、时间行为和信任/异常关系的四层图，在不增加设备端开销的情况下，于根节点/控制器侧实现对RPL网络中多种攻击的节点级检测。

    

    低功耗有损网络路由协议（RPL）被广泛应用于资源受限的物联网部署中，但仍然容易受到拓扑操纵、洪泛攻击和版本号攻击的威胁。对于网络管理而言，挑战在于在不增加设备开销的前提下检测被攻陷的节点，同时识别能够揭示攻击影响的路由、控制和数据传递信号。现有的基于学习的RPL入侵检测系统通常将节点或流量窗口表示为独立的特征向量，这限制了它们捕获路由结构、链路质量、时间行为和异常关系的能力。本文提出了一种开销感知的多层图学习框架，用于在根节点/控制器侧对多种RPL攻击家族进行节点级检测。每个Cooja/Contiki-NG网络快照被表示为一个四层图，以捕获路由、链路质量、时间行为以及信任/异常关系等信息。

    arXiv:2612.13702v1 Announce Type: cross  Abstract: The routing protocol for low-power and lossy networks (RPL) is widely used in resource-constrained Internet of Things (IoT) deployments but remains vulnerable to topology manipulation, flooding, and version-number attacks. For network management, the challenge is to detect compromised motes while identifying routing, control, and delivery signals that reveal attack impact without increasing device overhead. Existing learning-based RPL intrusion detection systems typically represent nodes or traffic windows as independent feature vectors, limiting their ability to capture routing structure, link quality, temporal behaviour, and anomaly relationships. This paper proposes an overhead-aware multilayer graph learning framework for root/controller-side node-level detection across multiple RPL attack families. Each Cooja/Contiki-NG snapshot is represented as a four-layer graph capturing routing, link-quality, temporal-behaviour, and trust/ano
    
[^228]: 为什么深度学习能够泛化？连贯拟合

    Why Does Deep Learning Generalize? Coherent Fitting

    [https://arxiv.org/abs/2612.13660](https://arxiv.org/abs/2612.13660)

    该论文提出“连贯拟合”机制，解释了深度学习为何能记住随机标签却在结构化数据上泛化——由固有Kronecker分层结构调控的抵消张力迫使模型在记忆之前先学习共享特征，而随机标签因缺乏共享特征而直接进入记忆。

    

    为什么深度学习模型能够百分之百记忆随机标签，却在结构化数据上实现泛化？它们是如何避免过拟合的？我们发现了一种棘轮机制：抵消张力迫使模型在记忆发生之前，先从简单的共享特征推进到更精细的特征——而随机标签不提供共享特征，因此直接跳入记忆。我们将这一过程称为连贯拟合。为了确立这一机制，我们首先从一个固有的Kronecker结构出发，该结构将神经网络分层为嵌套的阶段，抵消张力沿着这些阶段对有效容量进行调控，且不受网络宽度影响。为了将这些阶段与实践中广泛成立的温和数据假设联系起来，我们在模型与数据之间引入了两个桥梁：交叉Hessian与离散和乐。二者共同表明，SGD如何在训练早期挤压抵消张力，而交叉熵损失又如何逐阶段将其释放。值得注意的是，这直接解决了重新思考泛化的难题。

    arXiv:2612.13660v1 Announce Type: new  Abstract: Why do deep learning models memorize 100% random labels yet generalize on structured data? How do they avoid overfitting? We find a ratchet mechanism in which Cancellation Tension forces models to progress from simple, shared features to finer ones ahead of memorization--whereas random labels offer no shared features and jump straight to memorization. We call this process coherent fitting. To establish it, we begin with an inherent Kronecker structure that stratifies neural networks into nested stages, along which Cancellation Tension gates effective capacity regardless of width. To connect these stages to mild data assumptions that hold broadly in practice, we introduce two bridges between model and data: the Cross-Hessian and discrete holonomy. Together, they show how SGD pinches Cancellation Tension early in training and cross-entropy loss releases it stage by stage. Remarkably, this resolves the rethinking-generalization puzzle direc
    
[^229]: GeoFedGNN：通过所有权条件化迁移统一城市图联邦

    GeoFedGNN: Unifying Urban Graph Federation through Ownership-Conditioned Transfer

    [https://arxiv.org/abs/2612.13178](https://arxiv.org/abs/2612.13178)

    提出了统一的联邦空间图学习框架GeoFedGNN，以“所有权决定迁移单元”为核心原则，同时支持垂直、水平和混合三种联邦模式下的城市图学习。

    

    城市图学习通常跨越持有相同地点互补属性的多个机构（例如伦敦的环境指标与人口普查记录，构成垂直联邦），以及控制互不相交的空间单元及其局部拓扑的行政区划（例如33个行政区，构成水平联邦）；而真实的城市系统兼具两者。现有的联邦图学习方法通常假设单一模式，忽视了机构联合所有权如何决定数据可见性和可迁移的模型组件。我们提出了GeoFedGNN，这是一个用于垂直、水平和混合联邦空间图学习的统一框架，其建立在“所有权决定迁移单元”的原则之上。V-GeoFedGNN融合对齐的机构嵌入；H-GeoFedGNN在训练前通过精确平衡的所有权聚类聚合II（OCA-II）对辖区进行划分；HV-GeoFedGNN则引入组件（原文在此处截断）……

    arXiv:2612.13178v1 Announce Type: new  Abstract: Urban graph learning often spans agencies holding complementary attributes for the same locations (e.g., environmental indicators versus census   records in London, inducing vertical federation) and jurisdictions controlling disjoint spatial units and their local topology (e.g., 33 boroughs,   inducing horizontal federation); real urban systems combine both. Existing federated graph learning (FGL) methods typically assume a single regime,   overlooking how joint institutional ownership determines data visibility and transferable model components. We introduce GeoFedGNN, a unified   framework for vertical (V), horizontal (H), and hybrid (HV) federated spatial graph learning built on the principle that ownership determines the   transfer unit. V-GeoFedGNN fuses aligned agency embeddings; H-GeoFedGNN partitions jurisdictions before training via exact-balanced   Ownership-Clustered Aggregation II (OCA-II); and HV-GeoFedGNN introduces Compone
    
[^230]: 共情奖励模型能否反映真实用户的反应？

    Do Empathy Rewards Reflect Real Users?

    [https://arxiv.org/abs/2612.12758](https://arxiv.org/abs/2612.12758)

    该研究通过3,946段真实用户对话和29次GRPO训练实验发现，咨询奖励模型对回复的排序与真实用户反应仅处于随机一致水平，而基于用户反馈学习的奖励表现更好，且不同奖励信号会引导出截然不同的对话策略。

    

    情感支持语言模型通常通过与咨询奖励模型、评分标准裁判、模拟用户以及用户反馈奖励进行后训练来优化。针对用户日志的验证大多将模型的能力归功于区分不同情境，但组相对训练（GRPO）仅使用奖励如何对同一情境下的回复进行排序。我们基于3,946段对话（用户在对话中向已部署的助手描述其痛苦情绪，用户的下一条消息即为对回复的反应）以及同一模型在十种奖励和三种对照下进行的29次GRPO运行，提出了两个问题。第一，奖励对回复的排序方式是否与用户的真实反应一致？在相似情境的分层内，咨询奖励模型的排序能力仅处于随机水平；而从用户反馈中学习到的奖励表现更好，但部分原因是训练数据的重叠。第二，训练会如何放大奖励的排序倾向？在咨询奖励下，策略模型在42-93%的英文情境回复中提出问题（基础模型仅为9.3%），而WildReward-4B、随机奖励甚至……（摘要原文在此处被截断）

    arXiv:2612.12758v1 Announce Type: new  Abstract: Emotional-support language models are post-trained against counseling reward models, rubric judges, simulated users, and user-feedback rewards. Checks against user logs mostly credit telling situations apart, but group-relative training uses only how a reward ranks replies to the same situation. We ask two questions of 3,946 conversations where users describe their distress to deployed assistants (the user's next message is the reaction) and of 29 GRPO runs of one model on ten rewards and three controls. First, do rewards order replies the way users react? Within strata of similar situations, a counseling reward model is at chance; a reward learned from user feedback does better, partly through training-data overlap. Second, what does training make of a reward's ordering? Under the counseling reward, a policy asks questions in 42-93% of replies to English contexts (base model 9.3%), whereas WildReward-4B, a random reward, and even a choi
    
[^231]: TS-Merging：面向时间序列预测的时序特征感知动态模型合并

    TS-Merging:Temporal Feature-Aware Dynamic Model Merging for Time Series Forecasting

    [https://arxiv.org/abs/2612.12700](https://arxiv.org/abs/2612.12700)

    提出了TS-Merging，一种时序特征感知的动态模型合并方法，通过轻量级路由器根据输入窗口的局部时间特征动态整合多个专家模型的互补知识，并利用相邻窗口的连续性通过批次级路由提升效率，解决了现有模型合并方法在时间序列预测中难以实现窗口级适配和跨专家知识整合的问题。

    

    现有的模型合并研究主要集中于图像和文本任务，而其在时间序列预测中的适用性仍未得到充分探索。我们研究表明，与通常被视为离散实例的图像或文本样本不同，时间序列是局部连续的窗口，其时间模式在同一数据集内部差异显著，且在不同数据集之间相互重叠，这导致现有的模型合并方法难以实现窗口级适配和跨专家知识整合。基于这一观察，我们提出了TS-Merging，一种时序特征感知的动态模型合并方法。TS-Merging采用轻量级路由器，根据每个输入窗口的局部时间特征推断不同专家模型对窗口的贡献，并动态整合它们的互补知识。为了提高效率，该方法进一步利用相邻窗口的连续性，通过批次级路由并结合冲突感知机制来进行模型合并。

    arXiv:2612.12700v1 Announce Type: new  Abstract: Existing model merging studies have focused primarily on image and text tasks, while their applicability to time series forecasting remains underexplored. We show that, unlike image or text samples that are typically treated as discrete instances, time series are locally continuous windows whose temporal patterns vary substantially within the same dataset and overlap across datasets, causing existing model merging methods to struggle with window-level adaptation and cross-expert knowledge integration.Motivated by this observation, we propose TS-Merging, a temporal feature-aware dynamic model merging method. TS-Merging employs a lightweight router to infer how different experts would contribute to each input window based on its local temporal features and dynamically integrates their complementary knowledge. To improve efficiency, it further exploits the continuity of adjacent windows through batch-level routing and combines conflict-awar
    
[^232]: Rosetta：通过差分执行实现二进制反编译的强化学习

    Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution

    [https://arxiv.org/abs/2612.12500](https://arxiv.org/abs/2612.12500)

    Rosetta 是一个通过四阶段强化学习训练的 LLM 反编译优化模型家族，其利用沙箱内结合差分模糊测试与内存安全检查的四门验证器进行奖励评分，能将反编译伪代码重写为行为一致、可读且不掩盖安全漏洞的 C 代码。

    

    LLM 反编译器优化器能够将嘈杂的静态反编译伪代码重写为更干净的 C 代码，然而使用有监督交叉熵或稀疏单元测试训练的模型往往无法通过验证器测试的行为一致性检验，产生符号幻觉，并悄悄抹除内存安全漏洞（即“崩溃缺失”现象）。我们提出了 Rosetta，这是一组基于 Inkling-2-Mini、激活参数量为 3.4B、rank 为 32 的 LoRA 模型家族（包括 Rosetta、零思考模式的 Rosetta-Fast，以及基于相同权重、可选的盲修复循环 Rosetta-Repair），该模型家族基于免费的 Ghidra 12.2 输入，通过四阶段强化学习（GSPO、特权教师 Decomp-SDPO 以及 KL 锚定的 GSPO）在 5,908 个任务上训练，经我们的审计未检测到任何重复或近似重复的数据行。每一次 rollout 都在 bubblewrap 沙箱内由一个四道门的验证器进行评分，该验证器结合了差分模糊测试、AddressSanitizer/UBSan、显式崩溃对等性检查、行为门控的可读性评估以及 AST 防捏造检查。在 HumanEval-Decompile Track B 上，Rosetta 的输出

    arXiv:2612.12500v1 Announce Type: new  Abstract: LLM decompiler refiners rewrite noisy static-decompiler pseudocode into cleaner C, yet models trained with supervised cross-entropy or sparse unit tests often fail agreement on verifier-tested behaviour, hallucinate symbols, and silently erase memory-safety vulnerabilities (Crash Absence). We introduce Rosetta, a 3.4B-active rank-32 LoRA family on Inkling-2-Mini (Rosetta, zero-thinking Rosetta-Fast, and an optional blind repair loop Rosetta-Repair on the same weights) trained over free Ghidra 12.2 inputs via four-stage reinforcement learning (GSPO, privileged-teacher Decomp-SDPO, and KL-anchored GSPO) on 5,908 tasks with no duplicate or near-duplicate rows detected by our audit. Every rollout is graded inside a bubblewrap sandbox by a four-gate verifier combining differential fuzzing, AddressSanitizer/UBSan, explicit Crash Parity, behaviour-gated readability, and AST anti-invention checks. On HumanEval-Decompile Track B, Rosetta's output
    
[^233]: 超越留出集几何：用于空间图神经网络验证的图上下文剖析方法

    Beyond Holdout Geometry: Graph-Context Profiling for Spatial GNN Validation

    [https://arxiv.org/abs/2612.12496](https://arxiv.org/abs/2612.12496)

    提出GCP-CV——一种无标签的空间GNN验证设计，通过刻画满足相同空间约束的不同折划分方案所引起的训练-测试图上下文残余差异，弥补传统仅依据留出集几何进行验证的不足。

    

    在空间显式机器学习中，空间图神经网络（spatial GNN）通常采用随机节点划分或空间交叉验证进行评估。然而，选定某种空间验证设计并不能唯一确定折的划分方式：不同的划分方案可以满足相同的空间约束，而这一差异尚未被现有研究系统地刻画。在一个固定的已知图上，折的划分不仅决定了哪些标签被扣留，还决定了哪些与拓扑结构对齐的邻域协变量会通过消息传递暴露给留出节点。在一个受控的分布式多块设定中，每个折扣留若干空间上分离、局部紧凑的区块，即使各划分方案在折大小、空间几何、图接触以及原始协变量分布偏移上完全匹配，训练集与测试集之间的图上下文差异仍可能出现显著不同。我们提出了GCP-CV，一种无需标签的验证设计，通过剖析这种残余差异来检验模型是否……（摘要原文在此处截断）

    arXiv:2612.12496v1 Announce Type: cross  Abstract: In spatially-explicit machine learning, spatial GNNs are commonly evaluated using random-node or spatial cross-validation. Yet choosing a   spatial validation design does not uniquely determine the folds: different assignments can satisfy the same spatial constraints, a variation   that existing research does not systematically profile. On a fixed known graph, fold assignments determine not only where labels are   withheld but also which topology-aligned neighborhood covariates are exposed to held-out nodes through message passing. Within a controlled   distributed multi-block setting where each fold withholds several spatially separated, locally compact patches, train-test graph-context   discrepancy can differ substantially even among assignments matched on fold size, spatial geometry, graph contact, and raw-covariate shift.   We introduce GCP-CV, a label-free validation design that profiles this residual variation to test whether mo
    
[^234]: 深度学习中优化的本质

    The Nature of Optimization in Deep Learning

    [https://arxiv.org/abs/2612.12284](https://arxiv.org/abs/2612.12284)

    该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。

    

    在训练后期，梯度可能仍然很大，而损失却几乎不再下降。优化器是否已经耗尽了可用的下降空间，并陷入围绕某个局部极小值的振荡？为了回答这个问题，我们考察多次更新之后还剩下怎样的运动。运动可以在一个方向上相互抵消，而在另一个方向上不断累积。一个陡峭的峡谷使这一点变得具体：跨越峡谷两侧的大步可能彼此抵消，而沿倾斜谷底的小步却持续累加。当峡谷壁限制了步长时，进一步的进展取决于步长如何分配。梯度对齐可以最大化即时下降；有效的探索则在优化器尚不知道哪些特征方向将持续存在之前，保护跨特征方向的下降能力。我们以同一个共享参照来度量这种保护作用。最大化带符号下界 $(Z_{\mathrm{YH}})$ 给出 YHO，并在各向同性输入、零信号尺度的条件下恢复出精确的 Muon 优化器。这种分配方式预测了一种先付出代价、后获得收益的模式。

    arXiv:2612.12284v1 Announce Type: cross  Abstract: Late in training, gradients can remain large while the loss barely falls. Has the optimizer exhausted the available descent and settled into an oscillation around a local minimum? To answer this, we ask what motion remains after several updates. Movement can cancel in one direction and accumulate in another. A steep valley makes this concrete. Large steps across its walls can undo one another while small steps down its sloping floor keep adding up. When the walls limit step length, further progress depends on how that step is allocated. Gradient alignment maximizes immediate descent. Effective exploration protects descent across feature directions before the optimizer knows which will persist. We measure this protection against one shared reference. Maximizing the signed floor $(Z_{\mathrm{YH}})$ gives YHO and recovers exact Muon for isotropic inputs at zero signal scale. This allocation predicts an early cost and a later gain when dom
    
[^235]: 通过次模分支定界实现可认证最优的D-最优设计

    Certifiably Optimal D-Optimal Design via Submodular Branch-and-Bound

    [https://arxiv.org/abs/2612.12148](https://arxiv.org/abs/2612.12148)

    提出了一种基于次模性的精确分支定界框架，利用边际增益的加性代理上界，为多种广义约束（背包、分层配额等）下的D-最优实验设计问题提供可认证的最优解，并能量化贪心启发式算法的最优性差距。

    

    D-最优性准则，即最大化Fisher信息的对数行列式，是实验设计中的常见目标。由于目标函数是单调且次模的，贪心启发式算法在基数约束下通常表现良好。然而，实际中的数据采集问题往往涉及各种推广情形（例如异构成本、分层配额、固定采集成本以及最差群体目标），这些推广削弱了贪心启发式的理论保证，这促使我们量化其最优性差距。我们提出了一个精确的分支定界框架来处理这些一般化的变体。在每个分支定界节点上，次模性通过边际增益的加性代理函数为每一种补全方案提供上界。最大化该代理函数可为基数、背包和分区拟阵等约束给出闭式界，并可扩展至非单调成本和最大最小目标。该加性界的计算...

    arXiv:2612.12148v1 Announce Type: cross  Abstract: The D-optimality criterion, i.e., maximizing the log-determinant of Fisher information, is a common objective in experimental design. Because the objective function is monotone and submodular, the greedy heuristic usually performs well under a cardinality constraint. However, acquisition problems in practice often involve generalizations (e.g., heterogeneous costs, per-stratum quotas, fixed acquisition costs, and worst-group objectives) that weaken the greedy heuristic's guarantees, which motivates us to quantify its optimality gap. We propose an exact branch-and-bound framework that tackles these general variants. At each branch-and-bound node, submodularity upper-bounds every completion by an additive surrogate of marginal gains. Maximizing this surrogate then gives closed-form bounds for cardinality, knapsack, and partition-matroid constraints and extends to non-monotone cost and maximin objectives. Computing the additive bound is a
    
[^236]: 稀疏符号回归中的函数库设计与支持恢复

    Library Design and Support Recovery in Sparse Symbolic Regression

    [https://arxiv.org/abs/2612.11976](https://arxiv.org/abs/2612.11976)

    该论文通过合成实验研究了符号回归中函数库设计对公式表示与系数识别的影响，发现预测残差小并不保证系数正确恢复，并分析了采样区间与多项式次数对近似效果的影响。

    

    符号回归是一种发展成熟的机器学习方法，能够从数据中发现可解释的数学表达式。通常（但并非总是），这种学习是在一个固定的函数库中进行的。因此，函数库决定了哪些公式可以被表示，以及其系数识别的难易程度。我们通过合成实验来考察这种依赖关系，实验范围涵盖多项式函数、指数函数、三角函数复合，以及基于模板的距离公式、二次求根公式和卡尔达诺公式的恢复。这些实验涉及对标准数值优化技术的比较，同时也有助于阐明预测误差和支持恢复问题。我们发现，当设计矩阵欠定或其列近似线性相关时，较小的预测残差可能与错误的系数共存。我们还详细说明了采样区间和多项式次数如何影响近似……

    arXiv:2612.11976v1 Announce Type: cross  Abstract: Symbolic regression is a well-developed type of machine learning that enables us to discover interpretable mathematical expressions from data. Typically, but not always, one performs this learning within a fixed function library. Thus, the library determines which formulas can be represented and how difficult their coefficients are to identify. We examine this dependence through synthetic experiments that range from polynomial and exponential functions to trigonometric compositions and template-guided recovery of the distance, quadratic, and Cardano formulas. These experiments involve comparisons of standard numerical optimization techniques and also help to elucidate prediction error and support recovery. We find that small prediction residuals can coexist with incorrect coefficients when the design matrix is underdetermined or its columns are nearly dependent. We also detail how sampling intervals and polynomial degrees impact approx
    
[^237]: 深度强化学习中用于策略优化的期望最大化方法综述

    A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning

    [https://arxiv.org/abs/2612.11873](https://arxiv.org/abs/2612.11873)

    该综述提出“先具体化后投影”的统一框架，系统梳理并整合了深度强化学习中基于期望最大化的策略优化方法，涵盖连续控制、离线RL、大语言模型对齐、扩散模型等多个前沿领域。

    

    策略优化是强化学习（RL）中的核心问题，针对其收敛性、稳定性和样本效率，研究者们已开发出众多方法。期望最大化（EM）为策略优化提供了一个概率视角，将其视为潜变量模型中的最大似然估计问题，应用领域横跨连续控制与机器人学、离线强化学习、基于偏好的大语言模型对齐、基于可验证奖励的自我训练、世界模型中的学习，以及扩散模型与流匹配模型。在这一视角下，最优性被作为观测证据引入，策略优化则通过推断在达成未来回报的条件下哪些动作最有可能来完成。我们通过一个称之为“先具体化后投影”的框架，对深度强化学习中基于EM的策略优化方法进行了综述与统一。在标准的E步中，通过对采样数据进行重新加权来具体化一个非参数的目标策略。

    arXiv:2612.11873v1 Announce Type: cross  Abstract: Policy optimization is a central problem in reinforcement learning (RL) for which many approaches have been developed to address convergence, stability, and sample efficiency. Expectation-Maximization (EM) brings a probabilistic perspective on policy optimization, viewing it as maximum-likelihood estimation in a latent-variable model, spanning continuous control and robotics, offline RL, preference-based alignment of large language models, self-training with verifiable rewards, learning in world models, diffusion and flow-matching models. In this view, optimality is introduced as observed evidence, and policy optimization is accomplished by inferring which actions are most likely conditioned on achieving future returns. We survey and unify EM-based methods for policy optimization in deep RL through a framework that we term materialize-then-project. In the canonical E-step, a non-parametric target policy is materialized by reweighting a
    
[^238]: 基于物理信息强化学习的合理生物分子结构预测

    Plausible Biomolecular Structure Prediction via Physics-informed Reinforcement Learning

    [https://arxiv.org/abs/2612.11813](https://arxiv.org/abs/2612.11813)

    π-Fold提出了一种将Rosetta能量、Vina结合亲和力等物理奖励融入强化学习的生物分子折叠方法，显著提升了蛋白质结构预测和突变效应预测等下游任务的性能。

    

    扩散模型在生物分子结构预测领域的最新进展仍然依赖于基于距离的监督训练，未能充分考虑现实世界药物发现所需的物理上合理的相互作用。我们提出了π-Fold，一种新颖的基于物理信息的策略折叠方法，该方法通过物理感知的评分函数增强强化学习来训练生物分子扩散模型。具体而言，我们使用群体相对策略优化以及显式的基于物理的奖励（如Rosetta全原子能量、AutoDock Vina结合亲和力和配体应变能）对共折叠模型进行微调。至关重要的是，我们证明了这些基于物理的先验知识能够在关键的下游预测任务上转化为性能提升。π-Fold在SKEMPI蛋白质-蛋白质突变效应预测、CASP16和OpenFE基准上取得了最先进的结果。

    arXiv:2612.11813v1 Announce Type: cross  Abstract: The latest advances of diffusion models in biomolecular structure prediction are still based on distance-based supervised training without adequately accounting for physically plausible interactions needed for real-world drug discovery. We introduce $\mathit{\boldsymbol{\pi}\text{-Fold}}$, a novel physics-informed policy-based folding approach that augments reinforcement learning with physics-aware scoring functions for training biomolecular diffusion models. Specifically, we fine-tune co-folding models using Group Relative Policy Optimization and explicit physics-based rewards such as Rosetta all-atom energy, AutoDock Vina binding affinity, and ligand strain energy. Crucially, we demonstrate that these physics-based priors translate to enhanced performance on critical downstream prediction tasks. $\mathit{\boldsymbol{\pi}\text{-Fold}}$ achieves state-of-the-art results on SKEMPI for protein--protein mutation effects, CASP16 and OpenFE
    
[^239]: 几何形变并不意味着神经表征中任务相关信息的退化

    Geometric Deformation Does Not Imply Task-Relevant Information Degradation in Neural Representations

    [https://arxiv.org/abs/2612.11737](https://arxiv.org/abs/2612.11737)

    该论文的核心贡献是首次形式化地区分了神经表征中的几何形变与任务相关信息退化这两个概念，并通过 BERT 在 SST-2 上的实验证明表征的几何变化并不必然意味着任务相关信息的丢失。

    

    arXiv:2612.11737v1 公告类型：new 摘要：神经表征中的几何变化常被视为信息已被改变或丢失的证据，尽管这两者是表征动态中的不同属性。我们通过在可观测表征的递归轨迹上，将几何形变 $\Delta_t$ 与任务相关信息退化 $\delta_t$ 分离开来，对这一区分进行了形式化。我们采用相邻层的中心化核对齐（CKA）来度量几何形变，采用逐层线性探针来衡量任务相关的可及性，并采用基于熵的有效秩来表征表征维度。在一项针对 BERT-base 在 SST-2 数据集上五个随机训练子样本的概念验证研究中，平均线性探针准确率从第1层的 $0.733\pm0.004$ 上升至第11层的 $0.831\pm0.016$，随后在第12层下降至 $0.816\pm0.006$，而有效秩则持续从 235.0 增加到 437.8。相邻层间的几何形变呈现 di…（摘要在此处被截断）

    arXiv:2612.11737v1 Announce Type: new  Abstract: Geometric change in a neural representation is often treated as evidence that information has been altered or lost, although these are distinct properties of representation dynamics. We formalize this distinction by separating geometric deformation, $\Delta_t$, from task-relevant information degradation, $\delta_t$, along a recursive trajectory of observable representations. We operationalize geometric deformation using adjacent-layer centered kernel alignment (CKA), task-relevant accessibility using layer-wise linear probes, and representational dimensionality using entropy-based effective rank. In a proof-of-concept study of BERT-base on SST-2 over five random training subsamples, mean linear-probe accuracy rises from $0.733\pm0.004$ at layer 1 to $0.831\pm0.016$ at layer 11 before decreasing to $0.816\pm0.006$ at layer 12, while effective rank continues to increase from 235.0 to 437.8. Adjacent-layer geometric deformation follows a di
    
[^240]: 更新未必更优：AdamW 动量历史的联合作用

    Newer Is Not Always Better: The Joint Role of AdamW Moment Histories

    [https://arxiv.org/abs/2612.11735](https://arxiv.org/abs/2612.11735)

    该论文通过“历史覆盖”理论和加权 Cauchy-Schwarz 界揭示了 AdamW 一阶与二阶动量的联合作用机制：新旧失配的动量组合（如新的一阶动量搭配旧的二阶动量）比整体回退到旧的连贯状态更具破坏性，且其敏感性可被理论界精确预测。

    

    受控的 AdamW 动量移植实验揭示了在从 34M 到 7B 参数规模的多个模型家族中反复出现的一种不对称性：将较新的一阶动量与较旧的二阶动量配对，其破坏性可能远大于恢复一个较旧的、连贯配对的状态。我们通过“历史覆盖”来解释这一模式：当二阶动量覆盖了一阶动量所表示的梯度时，一个加权 Cauchy-Schwarz 界可以控制二者的比值。该界预测了 q=β₁²/β₂ 如何在覆盖区域内改变敏感性，并得到两条受控参数路径和一次外部模型测试的支持。在 70M 输出头上的等半径干预实验表明，失配诱导的方向比被覆盖方向和随机方向产生大得多的验证损失响应，揭示了仅凭更新幅度无法解释的效应。延长的后续训练进一步显示，轨迹位移会超出所继承的动量差异而持续存在。这引出了一个连贯的……

    arXiv:2612.11735v1 Announce Type: new  Abstract: Controlled AdamW moment transplants reveal a recurring asymmetry across model families and scales from 34M to 7B parameters: pairing a newer first moment with an older second moment can be far more disruptive than restoring an older, coherently paired state. We explain this pattern through history coverage: when the second moment covers the gradients represented in the first, a weighted Cauchy-Schwarz bound controls their ratio. The bound predicts how $q=\beta_1^2/\beta_2$ changes sensitivity within the covered region, supported by two controlled parameter paths and an external-model test. Equal-radius interventions in a 70M output head show that mismatch-induced directions produce much larger validation-loss responses than covered and random directions, revealing an effect that update magnitude alone cannot explain. Extended continuations reveal trajectory displacement that outlasts inherited moment differences. This leads to a coherent
    
[^241]: PIC-VAE：一种用于实时异常检测的物理信息因果变分自编码器

    PIC-VAE: A Physics-Informed Causal Variational Autoencoder for Real-Time Anomaly Detection

    [https://arxiv.org/abs/2612.11664](https://arxiv.org/abs/2612.11664)

    PIC-VAE将变分自编码器与状态空间结构因果模型相结合，利用物理先验约束和结构感知门控传播机制，实现了复杂物理系统中的实时异常检测与缺失测量恢复。

    

    稀疏、含噪且无标签的数据使复杂物理系统中的异常检测面临挑战。此外，黑盒时间序列模型难以将真正的异常与由系统动力学变化引起的预期不连续性区分开来，因为它们未能显式捕捉系统变量之间的因果关系，而这些关系支配着底层的非线性物理机制。为解决这一空白，我们提出了PIC-VAE，这是一种用于实时异常检测的物理信息因果生成模型，它将变分自编码器与编码系统物理功能关系的状态空间结构因果模型（SCM）相结合。物理先验约束潜在状态的依赖关系，而学习到的非线性机制则捕捉未知的因果相互作用和时间演化。一种结构感知的门控传播机制实现了仅基于上下文的重构，用于异常评分和缺失测量的恢复。

    arXiv:2612.11664v1 Announce Type: new  Abstract: Sparse, noisy, and unlabeled data make anomaly detection in complex physics systems a challenge. Furthermore, black-box time-series models struggle to distinguish true anomalies from expected discontinuities arising from changes in system dynamics as they do not explicitly capture the causal relationships among system variables that govern the underlying nonlinear physical mechanisms. To address this gap, we introduce PIC-VAE, a physics-informed causal generative model for real-time anomaly detection that combines a variational autoencoder with a state-space structural causal model (SCM) that encodes the functional relationship of the system's physics. Physical priors constrain latent-state dependencies, while learned nonlinear mechanisms capture unknown causal interactions and temporal evolution. A structure-aware gated propagation mechanism enables context-only reconstruction for anomaly scoring and missing-measurement recovery. \model
    
[^242]: 面向少步流匹配的推理时自对齐漂移方法

    Inference-Time Self-Aligned Drift for Few-Step Flow Matching

    [https://arxiv.org/abs/2612.11580](https://arxiv.org/abs/2612.11580)

    提出推理时自对齐漂移（SADrift）框架，通过速度历史漂移校正与基于精确局部OU转移、噪声尺度经模型响应校准的局部随机细化相结合，有效恢复少步流匹配采样中丢失的分布多样性。

    

    流匹配通过确定性传输为连续时间生成建模提供了一种高效的表述方式。然而，当采样被压缩至仅几步时，粗糙的常微分方程（ODE）推理会抑制生成分布中的多样性。随机微分方程（SDE）采样提供了随机波动的来源，但简单地向粗糙的更新中添加各向同性噪声通常无法恢复丢失的协方差。为了改进少步生成，我们提出了自对齐漂移，这是一种推理时框架，它将速度历史漂移校正与局部随机细化相结合。具体而言，SADrift 由当前速度与过去预测的移动平均之间的差异来构建漂移项，并通过精确的局部 Ornstein–Uhlenbeck 转移将其与高斯波动相融合，其噪声尺度根据模型对……（原文在此处截断）的响应进行校准。

    arXiv:2612.11580v1 Announce Type: new  Abstract: Flow Matching (FM) provides an efficient formulation for continuous-time generative modeling through deterministic transport. However, coarse ordinary differential equation (ODE) inference can suppress variation in the generated distribution when sampling is reduced to only a few steps. Stochastic differential equation (SDE) sampling offers a source of random fluctuations, but simply adding isotropic noise to a coarse update cannot generally restore the lost covariance. To improve few-step generation, we propose Self-Aligned Drift (SADrift), an inference-time framework that combines a velocity-history drift correction with local stochastic refinement. Specifically, SADrift forms the drift from the difference between the current velocity and a moving average of past predictions, and integrates it with Gaussian fluctuations through an exact local Ornstein--Uhlenbeck transition whose noise scale is calibrated from the model's response to pr
    
[^243]: 物理动力学的程序化发现

    Programmatic Discovery of Physical Dynamics

    [https://arxiv.org/abs/2612.11280](https://arxiv.org/abs/2612.11280)

    提出了程序化回归与 AutoSim 系统，让编程智能体从测量数据中自动编写并迭代改进完整的模拟程序，在多个物理数据集上取得最低预测误差，且生成的程序如手写模拟软件一样可读、可执行、可编辑。

    

    科学常常在理论与测量出现分歧时取得进展。这类理论——无论是数学模型还是计算机模拟——历来都是手工编写的。机器学习如今可以自动拟合数据，但其结果往往是一个黑箱，只能做出预测却无法给出清晰的物理解释。本文表明，模拟程序可以直接从数据中学习得到。我们提出了“程序化回归”，即搜索能够复现数据的完整程序，并介绍了 AutoSim——一个由编程智能体编写、执行并根据测量数据迭代修改此类程序的系统。在所比较的学习方法中，AutoSim 在 20 个物理数据集中的 9 个上取得了最低的中位终端预测误差。对三个生成求解器的人工审计识别出了它们所实现的物理项和数值格式，表明 AutoSim 生成的程序可以像手写的模拟软件一样被执行、阅读和编辑。

    arXiv:2612.11280v1 Announce Type: new  Abstract: Science often advances when theory and measurement disagree. That theory, as a mathematical model or a computer simulation, has historically been written by hand. Machine learning can now fit data automatically, but the result is often a black box that predicts without providing a clear, physical explanation. Here we show that simulation programs can instead be learned from data. We introduce programmatic regression, the search for complete programs that reproduce data, and AutoSim, a system in which coding agents write, execute, and iteratively revise such programs against measurements. Among the compared learned methods, AutoSim achieves the lowest median terminal prediction error on 9 of 20 physical datasets. A manual audit of three generated solvers identified the physical terms and numerical schemes they implement, showing that programs produced by AutoSim can be executed, read, and edited like hand-written simulation software. In f
    
[^244]: OmniDeBERTa：用一个能嵌入、决策与写作的高效编码器取代模态塔，横跨文本、图像与语音

    OmniDeBERTa: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech

    [https://arxiv.org/abs/2612.11176](https://arxiv.org/abs/2612.11176)

    OmniDeBERTa 用单一 DeBERTa 主干加每模态前馈专家取代传统分离的多塔架构，仅 1.15 亿活跃参数即可同时完成文本、图像与语音的嵌入、token 级决策以及无需解码器的文本生成。

    

    多模态嵌入模型通常由分离的塔式结构构建，包含一个语言模型、一个视觉编码器和一个音频编码器，每个输入合计需运行数亿参数。我们提出 OmniDeBERTa，这是一系列紧凑的编码器，其中文本、图像和语音通过同一个 DeBERTa 主干，每种模态配有对应的前馈专家。该编码器从零开始训练，训练中唯一使用的预训练网络是多塔教师模型 EmbeddingGemma-2，它在两个深度上对学生模型进行监督：中间层预测教师模型补丁特征与帧特征的离散编码，顶层则匹配教师模型的嵌入及其邻域。在同一个主干中进行掩码语言建模和跨模态重建，使编码器无需解码器即可完成 token 级决策并撰写字幕与转录文本。凭借 1.15 亿活跃参数，OmniDeBERTa-300M-A115M-Embedder 在 MTEB(eng, v2) 上取得 66.3 分。

    arXiv:2612.11176v1 Announce Type: new  Abstract: Multimodal embedding models are usually built from separate towers, with a language model, a vision encoder and an audio encoder that together run hundreds of millions of parameters per input. We present OmniDeBERTa, a family of compact encoders in which text, images and speech pass through one DeBERTa trunk with a feed-forward expert per modality. The encoder is trained from scratch, and the only pre-trained network used in training is a multi-tower teacher, EmbeddingGemma-2, which supervises two depths of the student. A middle layer predicts discrete codes of the teacher's patch and frame features, and the top layer matches the teacher's embeddings and their neighbourhoods. Masked language modelling and cross-modal reconstruction in the same trunk let the encoder also make token-level decisions and write captions and transcripts without a decoder. With 115M active parameters, OmniDeBERTa-300M-A115M-Embedder scores 66.3 on MTEB(eng, v2)
    
[^245]: LTV-GPT：一种面向任意时间跨度客户生命周期价值预测的生成式框架

    LTV-GPT: A Generative Framework for Any-Horizon Customer Lifetime Value Prediction

    [https://arxiv.org/abs/2612.11153](https://arxiv.org/abs/2612.11153)

    该论文提出LTV-GPT生成式框架，通过显式建模每日价值轨迹并解决价值离散化损失、曝光偏差及逐点目标函数等三大挑战，实现用单个模型预测任意时间跨度的客户生命周期价值。

    

    客户生命周期价值（LTV）是用户在与企业的整个关系期间所产生的总价值。大多数现有的LTV方法直接对预定义时间跨度的累计价值进行回归，将底层的每日价值轨迹压缩为端点目标。与之相比，生成式范式显式地建模未来价值轨迹，使单个模型能够推导出预测窗口内任意时间跨度的累计LTV。然而，这种建模方式带来了三个挑战。第一，基于token的自回归生成需要对连续的每日价值进行离散化，但标准的分类损失忽略了不同价值区间之间的数值距离。第二，教师强制通过训练与推理之间的不匹配造成曝光偏差，而零膨胀和长尾的价值分布放大了由此产生的误差传播。第三，逐点的每日目标函数即使……（摘要在此处截断）

    arXiv:2612.11153v1 Announce Type: cross  Abstract: Customer lifetime value (LTV) is the total value a user generates throughout their relationship with a business. Most existing LTV methods directly regress cumulative value at predefined horizons, compressing the underlying daily value trajectory into endpoint targets. In contrast, the generative paradigm explicitly models the future value trajectory, enabling a single model to derive cumulative LTV at any horizon within the prediction window. However, this formulation introduces three challenges. First, token-based autoregressive generation requires discretizing continuous daily value, but the standard categorical loss ignores numerical distances between value bins. Second, teacher forcing creates exposure bias through a train-inference mismatch, while the zero-inflated and long-tailed value distribution amplifies the resulting error propagation. Third, pointwise daily objectives penalize small shifts in purchase timing even when the 
    
[^246]: SafeSG：借助场景图实现“晚检测、早修复”，让下一尺度自回归图像生成更安全

    SafeSG: Detect Late, Repair Early with Scene Graphs for Safer Next-Scale Autoregressive Image Generation

    [https://arxiv.org/abs/2612.10820](https://arxiv.org/abs/2612.10820)

    SafeSG 通过从模型自身中间预览中读取带危害评分的场景图，利用自回归模型“危害早决定、晚显现”的特点，在生成过程中以场景回溯机制精准修复有害物体，从而在不损害正常图像质量的前提下提升下一尺度自回归图像生成的安全性。

    

    开放权重的文本到图像模型可能被诱导生成有害图像，例如血腥暴力或裸露内容，而如何在不损害其正常绘图能力的前提下提升安全性仍然是一个难题。现有的防御方法通过擦除不安全概念、引导采样或在安全数据上微调来应对，但它们往往只能清除部分危害，或者对场景的改动远远超出危害本身。即使是那些对编辑进行局部化的方法，也无法指出图像中究竟是哪些物体造成了危害，因此其修复效果无法检验，训练也无法聚焦于导致危害的内容。我们提出了 SafeSG，一种面向下一尺度自回归模型的两部分方法，两部分都使用从模型自身中间预览中读取的场景图，并为图中每个物体进行危害评分。其中 Scene-Rewind（场景回溯）在生成运行的同时进行修复。我们发现，在这类模型中危害在早期就已确定、但直到后期才显现：视觉-语言评判器只有在生成进行到中途时才能可靠地检测出危害，而此时少量回溯已无法……（摘要原文在此处截断）

    arXiv:2612.10820v1 Announce Type: cross  Abstract: Open-weight text-to-image models can be prompted to produce harmful images, such as graphic violence or nudity, and making them safer without degrading what they draw remains hard. Existing defenses erase unsafe concepts, steer sampling or fine-tune on safety data, but they often remove only part of the harm or alter the scene well beyond it. Even methods that localize their edits do not say which objects made an image harmful, so their repairs cannot be checked and training cannot focus on the content that caused the harm. We propose SafeSG, a two-part method for next-scale autoregressive models. Both parts use a scene graph read from the model's own intermediate previews, with each object scored for harm. Scene-Rewind repairs a generation while it runs. We find that in these models harm is decided early but revealed late: a vision-language judge detects it reliably only midway through generation, when rewinding a little no longer rem
    
[^247]: 创建、复制或被吞噬：随机游走学习与吃豆人攻击的对抗

    Create, Duplicate, or Be Eaten: Random-Walk Learning vs. the Pac-Man Attack

    [https://arxiv.org/abs/2612.10715](https://arxiv.org/abs/2612.10715)

    该论文研究了随机游走去中心化学习中的“吃豆人”攻击防御问题，提出基于本地访问计时机制的两种算法（复制存活游走的 DIL 与创建新游走的 CIL）来补充被恶意节点吞噬的游走并控制通信开销。

    

    随机游走学习提供了一种通信高效的去中心化训练方法，但它容易受到“吃豆人”攻击——在这种攻击中，恶意节点会静默终止其所访问的游走，并最终使学习完全停止。面临的挑战是如何仅利用本地信息来补充丢失的游走，同时控制通信开销。最近，有两种算法被提出，通过本地访问计时机制来应对这一挑战。延迟即复制（DIL）算法允许节点在距其上一次访问的时间超过阈值时复制到达的游走。通过复制仍然存活的游走，DIL 能够保留它们积累的学习进度，但一旦所有游走全部消失，它便无法恢复。延迟即创建（CIL）算法通过允许节点在长时间无活动后从本地保存的模型启动一条新游走，从而解决了这一局限性。然而

    arXiv:2612.10715v1 Announce Type: new  Abstract: Random-walk learning offers a communication-efficient approach to decentralized training, but it is vulnerable to the Pac-Man attack, in which a malicious node silently terminates visiting walks and can eventually halt learning \cite{AC,chen2026selfcreating}. The challenge is to replenish lost walks using only local information while controlling communication overhead. Recently, two algorithms were proposed to address this challenge through local visit timing. \textsc{Duplicate-if-Late} (\textsc{DIL}) \cite{AC} allows a node to duplicate an arriving walk when the time since its previous visit exceeds a threshold. By duplicating live walks, \textsc{DIL} preserves their accumulated learning progress, but it cannot recover once all walks disappear. \textsc{Create-if-Late} (\textsc{CIL}) \cite{chen2026selfcreating} addresses this limitation by allowing a node to launch a new walk from a locally saved model after prolonged inactivity. However
    
[^248]: 融合地理空间嵌入的紧凑神经表示：Embed2Scale挑战赛的获胜方案

    Fused Geospatial Embeddings for Compact Neural Representations: A Winning Solution to the Embed2Scale Challenge

    [https://arxiv.org/abs/2612.10495](https://arxiv.org/abs/2612.10495)

    该论文提出用简单的两层编码器自编码器融合CROMA、DOFA、Scale-MAE、Copernicus-FM和Prithvi-EO-2.0五个地理空间基础模型的嵌入，将多季节多模态Sentinel数据以7351:1的压缩比压缩为1024维向量，并凭借这一融合策略赢得Embed2Scale挑战赛。

    

    我们提出了融合基础模型（FM）嵌入的神经压缩方法，该方法赢得了Embed2Scale挑战赛。我们的方法使用一个简单的自编码器，其两层编码器作用于五个预训练地理空间基础模型（CROMA、DOFA、Scale-MAE、Copernicus-FM和Prithvi-EO-2.0）拼接后的嵌入，将多季节、多模态的Sentinel-1（雷达）和Sentinel-2（光学）数据立方体压缩为1024维向量，压缩比达7351:1。在NeuCo-Bench基准上，融合五个FM嵌入的表现优于任何单个FM，且融合所有嵌入的效果至少不逊于其他组合。因此，当下游任务和各FM的相对性能均无法预先得知时，融合是一种稳健的策略。我们的归因分析表明，该基准测试的线性探针在不同任务上依赖于不同的FM。我们还揭示了重建误差与NeuCo-Bench基准性能之间的脱节现象。

    arXiv:2612.10495v1 Announce Type: new  Abstract: We present the neural compression approach to fusing foundation model (FM) embeddings that won the Embed2Scale challenge. Our method compresses multiseasonal, multimodal Sentinel-1 (radar) and Sentinel-2 (optical) data cubes into a 1024-dimensional vector, a compression ratio of 7351:1, using a simple autoencoder with a two-layer encoder over the concatenated embeddings of five pretrained geospatial FMs: CROMA, DOFA, Scale-MAE, Copernicus-FM, and Prithvi-EO-2.0. On NeuCo-Bench, fusing five FM embeddings outperforms each individual FM, and fusing all embeddings performs at least as well as other combinations. Fusion is therefore a robust strategy when neither the downstream tasks nor the relative performance of the FMs is known a priori. Our attribution analysis shows that the benchmark's linear probes rely on different FMs for different tasks. We also uncover a disconnect between reconstruction error and performance on the NeuCo-Bench be
    
[^249]: 风格而非能力：题型不变性揭示蒸馏究竟迁移了什么

    Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers

    [https://arxiv.org/abs/2612.10488](https://arxiv.org/abs/2612.10488)

    蒸馏带来的分数提升主要由输出格式（如markdown）而非推理能力驱动——重新生成的答案携带格式指纹，学生模型会确定性地继承，因此这种“能力提升”的解释具有误导性。

    

    领域特定的蒸馏通常使用更强的模型重新生成教师模型的答案，并将由此产生的分数提升报告为能力提升。我们证明这种解释可能具有误导性。通过在Qwen3.5-9B上使用全数据的2×2×2来源消融实验（SFT背景×思维链来源×最终答案来源；共8个实验组，每组7,999行训练数据），并用四个LLM裁判对64,000个生成结果进行评分（其中两个裁判生成了训练语料库，共获得249,200个有效判断），我们发现分数提升主要由输出格式而非推理能力驱动。重新生成的答案中有97.0%的训练行包含markdown格式，而原始答案为0.0%；学生模型确定性地继承了这一特征（思维模式下为95.9-98.1%对0.0%）。在去除长度因素后，一个分类器能以AUC 1.000恢复答案来源，在长度匹配的子样本上为0.999，因此这一指纹是格式而非冗长度。至关重要的是，该效应对……

    arXiv:2612.10488v1 Announce Type: cross  Abstract: Domain-specific distillation often regenerates a teacher's answers with a stronger model, reporting the resulting score gains as capability gains. We show that this interpretation can be misleading. Using a full-data 2x2x2 provenance ablation (SFT background x chain-of-thought source x final-answer source; 8 cells, 7,999 training rows each) on Qwen3.5-9B, with 64,000 generations scored by four LLM judges, two of which produced the training corpora (249,200 valid judgments), we find that the gain is driven primarily by output format rather than reasoning capability. Regenerated answers contain markdown in 97.0% of training rows versus 0.0% for original answers; students inherit this deterministically (95.9-98.1% vs. 0.0% in thinking mode). A classifier recovers the answer source with AUC 1.000 after removing length and 0.999 on a length-matched subsample, so the fingerprint is format, not verbosity. Crucially, the effect is invariant to
    
[^250]: RoboCodeVerse：将仿真验证的铰接式资产以代码形式规模化生成，用于机器人操作

    RoboCodeVerse: Scaling Sim-Verified Articulated Assets as Code for Robot Manipulation

    [https://arxiv.org/abs/2612.10470](https://arxiv.org/abs/2612.10470)

    提出RoboCodeVerse框架，通过“代码生成+物理仿真验证”闭环规模化生成可直接用于仿真的铰接资产，并利用资产程序中已知的部件和关节信息为操作策略提供监督，使10,000规模资产库训练的点云操作策略在RoboCasa和PartNet-Mobility上成功率分别提升至58.1%和50.6%。

    

    机器人可以在仿真环境中学习操作技能，但适合机器人交互的铰接式资产仍然稀缺。我们提出RoboCodeVerse，通过3D编码的方式生成可直接用于仿真的铰接资产。一个代码生成模型将每个资产编写为程序，同时物理仿真器验证其可操作性，并提供定量反馈用于迭代优化。若将仿真器从生成循环中移除，资产验证通过率将从51.0%降至7.5%。由于每个资产都是具有已知部件和关节的程序，它还能为机器人学习提供监督信号。首先，我们利用仿真器标注的抓取位姿和部件运动来训练点云操作策略。随着资产库从10个物体扩展到10,000个物体，策略在留出的RoboCasa固定装置上的成功率从20.5%提升至58.1%，在PartNet-Mobility物体上的成功率从3.1%提升至50.6%。在相同训练预算下，使用我们资产训练的策略与基线持平或更优。

    arXiv:2612.10470v1 Announce Type: cross  Abstract: Robots can learn manipulation in simulation, but articulated assets suitable for robotic interaction remain scarce. We present RoboCodeVerse, which generates simulation-ready articulated assets through 3D coding. A coding model writes each asset as a program, while a physics simulator verifies its operability and provides quantitative feedback for iterative refinement. Removing the simulator from the generation loop reduces the asset verification rate from 51.0% to 7.5%. Because each asset is a program with known parts and joints, it also provides supervision for robot learning. First, we train point-cloud manipulation policies using simulator-labeled grasps and part motions. As the asset library scales from 10 to 10,000 objects, success rates increase from 20.5% to 58.1% on held-out RoboCasa fixtures and from 3.1% to 50.6% on PartNet-Mobility objects. Under matched training budgets, policies trained on our assets match or outperform t
    
[^251]: 通过量子机器学习解读临床试验结果中的高阶交互作用

    Decoding Clinical Trial Results through High-Order Interactions via Quantum Machine Learning

    [https://arxiv.org/abs/2612.10469](https://arxiv.org/abs/2612.10469)

    该论文提出利用量子机器学习框架，通过对训练后QML模型的傅里叶频谱进行聚类来高效识别临床试验数据中的高阶特征交互作用，从而生成关于治疗反应差异的数据驱动假设。

    

    临床试验的结果取决于患者特征、分子标志物和治疗相关因素之间的复杂关系。识别这些关系能够为理解为何部分患者对治疗反应良好而另一些患者出现不良反应提供重要见解。我们描述了一项概念验证研究，使用Red Cedar量子机器学习（QML）框架在合成临床试验数据集中识别高阶特征交互作用。我们证明，通过对训练好的QML模型的傅里叶频谱应用聚类过程，可以高效地获得这些交互作用。这些结果表明，QML不仅能预测结果，还能通过生成关于驱动这些预测的关系的数据驱动假设，提供超越预测本身的见解。这些结果也为将QML用于真实临床试验数据的回顾性分析奠定了基础，在这些场景中应用该方法可能有助于识别以往（未被发现的）关系。

    arXiv:2612.10469v1 Announce Type: cross  Abstract: Clinical trial outcomes depend on complex relationships among patient characteristics, molecular markers, and treatment-related factors. Identifying these relationships can provide important insights into why some patients respond favorably to treatment while others experience adverse reactions. We describe a proof-of-concept study using the Red Cedar quantum machine learning (QML) framework to identify high-order feature interactions in a synthetic clinical trial dataset. We demonstrate that these interactions can be efficiently obtained via applying a clustering procedure to the Fourier spectrum of a trained QML model. These results illustrate that QML can offer insights beyond predicting outcomes by generating data-driven hypotheses about the relationships driving those predictions. They also provide a basis for using QML for retrospective analysis of real clinical trial data, where applying these methods may help identify previousl
    
[^252]: 缺失的证书：面向半松弛最优传输的稀疏Sinkhorn方法

    The Missing Certificate: Sparse Sinkhorn for Semi-Relaxed Optimal Transport

    [https://arxiv.org/abs/2612.10410](https://arxiv.org/abs/2612.10410)

    提出了SparSROT方法，通过为半松弛最优传输构造新的可计算上界证书，实现了重要性稀疏化的Sinkhorn迭代，将每次迭代的计算代价从O(N²)降至近线性。

    

    半松弛最优传输强制一个边缘分布被精确满足而放松另一个边缘分布，因此适用于比较可靠性不等的测度。尽管Sinkhorn迭代可以高效求解熵正则化的SROT，但每次迭代都需要执行稠密的Gibbs核运算，具有二次方的时间复杂度。现有的针对最优传输的重要性稀疏化规则无法直接推广到SROT：在单硬边缘的边界情形下，其采样证书退化为平凡的硬边缘界，失去了有效核采样所需的逐元素信息。我们提出了SparSROT，一种基于针对未知最优SROT方案的新可计算上界的重要性稀疏化Sinkhorn方法。由此得到的SROT专用证书同时结合了分布先验与局部Gibbs几何信息。通过构造包含 s=Õ(N) 个元素的稀疏核，SparSROT将每次迭代的代价从 O(N²) 降低到近线性。

    arXiv:2612.10410v1 Announce Type: new  Abstract: Semi-relaxed optimal transport (SROT) enforces one marginal exactly while relaxing the other, making it suitable for comparing measures with unequal reliability. Although Sinkhorn iterations efficiently solve entropic SROT, each iteration requires dense Gibbs kernel actions with quadratic time complexity. Existing importance sparsification rules for OT do not directly extend to SROT: at the one-hard-marginal boundary, their sampling certificates degenerate to a trivial hard-marginal bound and lose the entrywise information required for effective kernel sampling. We introduce SparSROT, an importance-sparsified Sinkhorn method based on a new computable upper bound for the unknown optimal SROT plan. The resulting SROT-specific certificate combines both the distribution prior with local Gibbs geometry. By constructing a sparse kernel with $s=\widetilde O(N)$ entries, SparSROT reduces the per-iteration cost from $O(N^2)$ to the near-linear co
    
[^253]: 医学视觉语言模型中的局部修复与下游可靠性：一项对照研究

    Local Repair and Downstream Reliability in Medical VLMs: A Controlled Study

    [https://arxiv.org/abs/2612.09363](https://arxiv.org/abs/2612.09363)

    该对照研究表明，在医学视觉语言模型的问答链中修复单个错误答案对整条链可靠性的净提升非常有限甚至为负（MedGemma净增4条、Qwen净减2条），说明局部纠错与下游可靠性基本脱钩。

    

    医学视觉语言模型需要针对胸部X光片回答一连串问题。我们研究纠正其中一个错误答案是否能帮助模型正确回答其余问题。我们在CXReasonBench上使用MedGemma-4B和Qwen2.5-VL-7B，将“目标修复”、“后续答案正确性”与“整条问答链的完成”三个方面分开评估。在90个匹配案例中，工具为MedGemma修复了85个最初错误的首个解剖结构答案中的61个，为Qwen修复了78个中的59个。然而，MedGemma的整链表现净增4个正确的后续回答序列（同时失去1个），Qwen则净减2个；Qwen所有7条新完成的问答链原本就已拥有正确的后续回答。尽管如此，在整体仍然错误的后续序列中，个别靠后的答案仍可得到改善。实验还引入一个经人工复核的全解剖oracle，用以提供所有此前的基准解剖答案，同时保留其余由模型生成的历史。与规范原生重放相比，测量正确性从21变为21/90（MedGemma），从23变为28/90（Qwen）；两项主要指标……（原文在此处截断）

    arXiv:2612.09363v1 Announce Type: new  Abstract: Medical vision-language models answer sequences of questions about chest X-rays. We study whether correcting one wrong answer helps them answer the remaining questions correctly. Using MedGemma-4B and Qwen2.5-VL-7B on CXReasonBench, we separate target repair, subsequent-answer correctness, and whole-chain completion. On 90 matched cases, tools repair 61/85 initially wrong first-anatomy answers for MedGemma and 59/78 for Qwen. MedGemma gains four correct continuations and loses one; Qwen gains none and loses two. All seven newly completed Qwen chains already had correct continuations. Individual later answers can nevertheless improve inside continuations that remain incorrect. A post-review whole-anatomy oracle supplies every preceding benchmark anatomy answer while retaining other model-generated history. Against canonical-native replay, measurement correctness changes from 21 to 21/90 for MedGemma and 23 to 28/90 for Qwen; both primary 
    
[^254]: TransLatent：语言模型残差层激活共享几何的统一坐标系

    TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models

    [https://arxiv.org/abs/2612.09098](https://arxiv.org/abs/2612.09098)

    本文提出TransLatent，首个支持下一词元预测的语言模型残差流统一坐标系，仅用M个正交映射即可将10个家族、20个独立训练模型的激活对齐到共享几何空间。

    

    独立训练的语言模型是否会学习到一种共同的语言内部表征？人们普遍假设大语言模型会学习到文本的共享几何结构，我们发现这一特性同样体现在它们的残差流中。我们提出TransLatent：首个面向独立训练语言模型残差流、并支持下一词元预测的统一坐标系，可泛化至来自10个模型家族的20个模型（参数量从1.35亿到720亿，流宽度从576到8,192）。TransLatent通过从归一化的词元和段落状态拟合M个正交映射来构建共享坐标系，而若为每个有向模型对独立拟合映射则需要M(M-1)个。我们在六个核心模型上拟合该坐标系，并为14个留出模型各用一个映射将其接入。该坐标系支持从单一模型的转换状态或多个模型的池化状态进行下一词元预测。在留出文档上，池化五个模

    arXiv:2612.09098v1 Announce Type: cross  Abstract: Do independently trained language models learn a common internal representation of language? Large language models are widely hypothesized to learn a shared geometry of text, and we discover that this property holds for their residual streams. We introduce TransLatent: the first unified coordinate frame for the residual streams of independently trained language models that supports next-token prediction, generalizing across 20 models from 10 families (135M-72B parameters and stream widths of 576-8,192). TransLatent builds a shared coordinate system by fitting $M$ orthogonal maps from normalized token and passage states, compared with $M(M-1)$ maps when each directed pair is fitted independently. We fit the frame on six core models and attach 14 held-out models with one map each. The frame supports next-token prediction from a single model's translated states or the pooled states of multiple models. On held-out documents, pooling five s
    
[^255]: 在看不到队友的情况下从团队偏好中学习：面向LLM团队的边际DPO

    Learning from Team Preferences without Seeing Teammates: Marginal DPOforLLMTeams

    [https://arxiv.org/abs/2612.08988](https://arxiv.org/abs/2612.08988)

    提出面向队友盲视LLM智能体团队的边际DPO方法，通过将队友平均化的边际期望团队奖励构建偏好标签，解决了稀疏设计下智能体内部排名不确定的问题，并相比传统联合元组标签显著提升候选排名准确率（0.920对0.722）。

    

    针对LLM智能体团队的离线偏好微调通常通过联合奖励对完整的团队输出进行排序，并将DPO应用于分解的联合似然。我们研究了这种构造如何与队友盲视智能体所能获取的信息相匹配——这类智能体仅以共享提示为条件，而不参考队友的并发输出。观察到的元组比较只约束了各智能体分数之和，并且在实践中使用的稀疏有限设计下，可能导致智能体内部的排名无法唯一确定。这激发了一种基于参考分布的边际优势：即在队友被平均化之后某一候选者的期望团队奖励。我们将联合、反事实和边际对构造视为该目标的估计器。在估计器分析中，队友平均化标签比联合元组标签更准确地排名候选者（0.920 vs. 0.722），这与减少队友采样方差的解释相一致。在两个智能体的协作摘要任务上，边际每智能体……（摘要原文在此处截断）

    arXiv:2612.08988v1 Announce Type: new  Abstract: Offline preference tuning for teams of LLM agents often ranks complete team outputs by a joint reward and applies DPO to the factorized joint likelihood. We study how this construction matches the information available to teammate-blind agents, which condition on the shared prompt but not on teammates' concurrent outputs. Observed tuple comparisons constrain sums of per-agent scores and, under the sparse finite designs used in practice, can leave within-agent rankings underdetermined. This motivates a reference-distribution marginal advantage: the expected team reward of one candidate with teammates averaged out. We treat joint, counterfactual, and marginal pair constructions as estimators of this target. In an estimator analysis, teammate-averaged labels rank candidates more accurately than joint-tuple labels (0.920 vs. 0.722), consistent with reduced teammate-sampling variance. On two-agent collaborative summarization, marginal per-age
    
[^256]: 寄存器令牌作为多模态大语言模型中视觉令牌压缩的内容无关参考

    Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs

    [https://arxiv.org/abs/2612.08889](https://arxiv.org/abs/2612.08889)

    提出寄存器引导的上下文评分方法，通过引入内容无关的寄存器令牌作为外部参考框架来评估每个视觉令牌的相关性，解决了视觉令牌压缩中重要性评分器只依赖令牌间统计信息而导致的“评分阶段上下文盲区”问题。

    

    多模态大语言模型将图像编码为数百至数千个视觉令牌，而推理成本迫使进行激进的压缩。重要性评分器（无论是启发式的还是可学习的）依赖于视觉令牌自身之间的统计信息，因此一个令牌只有在与大多数令牌相似时才会被保留。我们将这一局限性称为“评分阶段上下文盲区”，并提出寄存器引导的上下文评分，该方法针对外部参考框架来评估每个令牌。一小组内容无关的寄存器令牌加入评分器的注意力机制，每个令牌相对于所有寄存器读取自身相关性，并通过逐令牌的自适应门控将这些信号转化为有界的乘性调制，从而优化基础排序。在一项受控的锚点研究中，源自内容的摘要方式（如平均值或注意力池化）只是重复了评分器已经聚合的信息，并且在紧凑的压缩预算下，其效果不超过保留门控但不接收锚点信号的对照组。

    arXiv:2612.08889v1 Announce Type: cross  Abstract: Multimodal large language models encode images into hundreds to thousands of visual tokens, and inference cost forces aggressive compression. Importance scorers, heuristic or learnable, rely on statistics among the visual tokens themselves, so a token is kept when it resembles the majority. We term this limitation scoring-stage context blindness and propose Register-Guided Context Scoring, which evaluates every token against an external reference frame. A small set of content-independent register tokens joins the scorer's attention, and each token reads its relevance against every register. Per-token adaptive gating turns the signals into a bounded multiplicative modulation that refines the base ranking. In a controlled anchor study, content-derived summaries such as average or attention pooling duplicate what the scorer already aggregates and, at tight budgets, do not exceed a control that keeps the gating but receives no anchor signa
    
[^257]: 规则栖身何处？宽度分配与试验阶段塑造工作记忆循环网络中的分工

    Where does the rule live? Width allocation and trial stage shape the division of labor in recurrent networks for working memory

    [https://arxiv.org/abs/2612.08577](https://arxiv.org/abs/2612.08577)

    在工作记忆循环神经网络中，依赖情境的规则由哪个模块承载取决于模块间的宽度分配以及试验的不同阶段，且变量可解码并不意味着它在功能上被使用。

    

    当动物在工作记忆任务中犯错时，它可能是丢失了记忆项目，也可能是应用了错误的规则，而仅凭行为无法区分这两种情况。神经记录本可以区分二者，但从某个脑区可解码出的变量未必在该脑区被实际使用。我们研究了依赖情境的规则在由两个模块构成的循环网络中由哪里承载：一个是接收记忆项目的项目模块（I），另一个是接收情境与线索的任务模块（T）。我们训练了朴素RNN、GRU和LSTM，对存储的排列施加三种操作之一，操作集合由情境和线索在拉丁方结构中共同决定。通过比较仅在情境上不同的试验之间的状态交换来定位规则的位置。研究发现：情境可以从一些朴素RNN的项目模块中解码出来，但这些网络的答案并不依赖于项目模块；哪个模块承载规则取决于模块之间宽度的分配方式，并且在线索出现前的时刻与做出回答前的时刻之间有所不同。

    arXiv:2612.08577v1 Announce Type: cross  Abstract: When an animal makes an error in a working-memory task, it may have lost the item or applied the wrong rule, and behavior alone cannot tell these apart. Neural recordings could, but a variable that is decodable from an area need not be used there. We studied where a context-dependent rule is carried in recurrent networks built from two modules: an item module (I) that receives the items and a task module (T) that receives the context and the cue. Vanilla RNNs, GRUs and LSTMs were trained to apply one of three operations to a stored permutation, with the operation set jointly by context and cue in a Latin square. State swaps between trials that differ only in context located the rule. The context was decodable from I in vanilla RNNs whose answers did not depend on I. Which module carried the rule depended on how width was divided between the modules, and differed between the moment before the cue and the moment before the answer. The si
    
[^258]: SimpleFold2：基于Transformer的高效生物分子协同折叠

    SimpleFold2: Efficient Biomolecular Co-folding with Transformers

    [https://arxiv.org/abs/2612.08478](https://arxiv.org/abs/2612.08478)

    SimpleFold2证明生物分子协同折叠无需AlphaFold式的领域定制组件（如三角形更新和MSA编码），仅用通用Transformer模块和流匹配即可实现高效的结构预测。

    

    生物分子协同折叠模型用于联合预测蛋白质与其他蛋白质、配体以及核酸相互作用系统的三维原子结构。大多数现代协同折叠模型建立在AlphaFold架构之上，该架构设计了诸如成对表示、三角形更新和深度MSA编码等定制化组件。在这项工作中，我们探讨协同折叠模型是否需要这些领域特定组件，还是可以设计为通用生成模型。我们提出了SimpleFold2，一个完全由通用Transformer模块构建的协同折叠流匹配模型。类似于文本到图像生成，我们使用预训练的蛋白质语言模型来嵌入序列信息，其结构生成器不包含三角形更新、模板堆叠、循环迭代或等变模块。由于其生成器中的每一层都是普通的注意力机制或MLP，它继承了现代Transformer的...

    arXiv:2612.08478v1 Announce Type: new  Abstract: Biomolecular co-folding models jointly predict the 3D atomic structure of systems where a protein interacts with other proteins, ligands, and nucleic acids. Most modern co-folding models build on the AlphaFold architecture, which designed bespoke components like pair representations, triangle updates, and deep MSA encodings. In this work, we ask if co-folding models require these domain specific components or can instead be designed as general purpose generative models. We introduce SimpleFold2, a flow matching model for co-folding built exclusively using general purpose transformer blocks. Similar to text-to-image generation, we use pre-trained protein language models (pLMs) to embed sequence information, and its structure generator does not incorporate triangle updates, template stacks, recycling, or equivariant modules. Because every layer in its generator is ordinary attention or an MLP, it inherits the compute efficiency of modern t
    
[^259]: 极简递归自我改进：自主策略演化及其稳定性极限

    Minimalist Recursive Self-Improvement: Autonomous Strategy Evolution and Its Stability Limits

    [https://arxiv.org/abs/2612.07676](https://arxiv.org/abs/2612.07676)

    该论文提出极简递归自我改进方法MinRSI，证明无需脚手架、监督预热、蒸馏或学习型奖励模型，仅凭二元答案验证、rank-32 LoRA与Dr. GRPO，1.5B模型即可用约十分之一的算力达到并最终超越复杂脚手架式自训练的准确率，同时实现token效率翻倍，但熵收缩带来的放缓揭示了其稳定性极限。

    

    持续的推理能力提升是否需要更复杂的训练设计、更多的训练算力和推理算力？我们在固定的、以K12数学为主的语料库上研究了Qwen2.5-Math-1.5B模型。带脚手架的监督式自训练在22代迭代中持续改进，但随着熵急剧收缩而逐渐放缓。移除外在脚手架后得到MinRSI，它通过二元答案验证、秩为32的LoRA以及Dr. GRPO直接从基础模型中学习，无需监督预热、蒸馏或学习型奖励模型。在三个随机种子上，MinRSI以大约十分之一的原生加速器小时数达到了ScafRSI的平均终端准确率，并在每条纯文本谱系不到30个A100小时的条件下，于第15代之后超越了ScafRSI。均匀采样能够维持学习的持续进行。在没有长度奖励的情况下，MinRSI将内部token效率提升了一倍以上。在共享的3000 token推理预算下，它超越了长推理基线，并可与……（原文摘要在此处截断）。

    arXiv:2612.07676v1 Announce Type: cross  Abstract: Does sustained reasoning improvement require greater complexity in training design, training compute, and inference compute? We study Qwen2.5-Math-1.5B on a fixed, predominantly K12 mathematics corpus. Scaffolded supervised self-training (ScafRSI) improves over 22 generations but slows as entropy contracts sharply. Removing external scaffolds yields MinRSI, which learns directly from the base model via binary answer verification, rank-32 LoRA, and Dr. GRPO, without supervised warm-up, distillation, or learned reward models. Across three seeds, MinRSI matches ScafRSI's mean terminal accuracy in roughly one-tenth of its reported native accelerator-hours and surpasses it after 15 generations in under 30 A100-hours per text-only lineage. Uniform sampling sustains learning. Without length rewards, MinRSI more than doubles internal token efficiency. Under a shared 3,000-token inference budget, it outperforms long-reasoning baselines and riva
    
[^260]: GRACE-VLA：面向流匹配视觉-语言-动作模型的几何引导快速自适应接触感知执行

    GRACE-VLA: Geometry-Guided Rapid and Adaptive Contact-Aware Execution for Flow-Matching Vision-Language-Action Models

    [https://arxiv.org/abs/2612.06802](https://arxiv.org/abs/2612.06802)

    GRACE-VLA提出统一的几何引导框架，利用仅基于观测的正向运动学锚点，无需深度编码器或流蒸馏，即可同时实现流匹配VLA模型的高精度接触操作、少步流生成和自适应执行视界控制。

    

    流匹配视觉-语言-动作模型大多孤立地解决3D空间定位、快速去噪和执行节奏问题：外部3D模块会增加延迟并使简短的后训练复杂化，而少步去噪在固定视界下会遭遇视觉-语言模型（VLM）的预填充瓶颈。我们提出GRACE-VLA，这是一个统一的几何引导框架，其中一个仅基于观测的20步正向运动学锚点（仅通过3,000步冻结VLM训练学习得到，无需深度编码器或流蒸馏）共同引导高精度接触操作、少步流生成和自适应执行。该3D锚点通过零初始化的加性残差注入，能够提升接触精度并从第一个Euler步开始引导少步去噪；在推理阶段，一个轻量级的CPU端HorizonRouterMLP复用相同的锚点和第1步Euler草稿，在接近接触时缩短执行视界，在自由空间中延长视界。（原文摘要在此处被截断）

    arXiv:2612.06802v1 Announce Type: cross  Abstract: Flow-matching Vision-Language-Action (VLA) models largely address 3D grounding, fast denoising, and execution cadence in isolation: external 3D modules add latency and complicate short post-training, while few-step denoising hits a Vision-Language Model (VLM) prefill bottleneck under fixed horizons. We propose GRACE-VLA, a unified geometric guidance framework in which a single observation-only 20-step forward-kinematics anchor--learned in 3,000 frozen-VLM steps without depth encoders or flow distillation--jointly guides high-precision contact manipulation, few-step flow generation, and adaptive execution. Injected via a zero-initialized additive residual, this 3D anchor sharpens contact precision and guides few-step denoising from the first Euler step; at inference, a lightweight CPU HorizonRouterMLP reuses the same anchor with the step-1 Euler draft to shorten horizons near contact and lengthen them in free space. Across SmolVLA and $
    
[^261]: 线性循环网络中奖励调制学习的动力系统理论

    A dynamical systems theory of reward-modulated learning in linear recurrent networks

    [https://arxiv.org/abs/2612.06281](https://arxiv.org/abs/2612.06281)

    该论文建立了线性循环网络中奖励调制学习的动力系统理论，证明循环引入的时间相关性决定了稀疏奖励下的奖励概率与平台期逃逸动力学。

    

    我们研究了在高维师生设定下，采用线性化REINFORCE规则训练的线性循环网络中，循环结构如何塑造稀疏奖励学习。我们证明学习由学生和教师的时间响应所支配，这些时间响应决定了它们轨迹的联合高斯统计特性。循环结构引入了时间相关性，使得获得奖励的概率成为一个高斯持续性（persistence）问题。我们通过传递算子的主特征值刻画了该概率随回合长度的指数衰减，并证明循环既可以提高也可以降低奖励的可用性，这取决于师生之间时间响应的对齐程度。这些轨迹统计特性的变化能够加速或延迟逃离稀疏奖励平台期，而在奖励受限的情形下，逃离平台期的时间随回合长度呈指数增长。我们的结果为奖励调制学习提供了一个定量的理论框架。

    arXiv:2612.06281v1 Announce Type: cross  Abstract: We study how recurrence shapes sparse-reward learning in linear recurrent networks trained with a linearised REINFORCE rule in a high-dimensional teacher-student setting. We show that learning is governed by the temporal responses of the student and teacher, which determine the joint Gaussian statistics of their trajectories. Recurrence introduces temporal correlations, making the probability of receiving a reward a Gaussian persistence problem. We characterise its exponential decay with episode length through the dominant eigenvalue of a transfer operator, and show that recurrence can either increase or decrease reward availability depending on the alignment of temporal responses between teacher and student. These changes in trajectory statistics can accelerate or delay escape from sparse-reward plateaus, while in a reward-limited regime plateau-escape times grow exponentially with episode length. Our results provide a quantitative th
    
[^262]: 涌现符号还是推理捷径？

    Emergent Symbols or Reasoning Shortcuts?

    [https://arxiv.org/abs/2612.06114](https://arxiv.org/abs/2612.06114)

    该论文证明了在ABA/ABB模式续写任务中，大语言模型表面上“涌现”的符号可能只是利用词元身份这一推理捷径形成的错误解，且现有的角色交换测试、语义损失等干预手段都无法完全将其排除。

    

    大语言模型能否在推理过程中真正自主形成符号表示？最近的研究在一个简单任务上给出了肯定的答案：模型会将"cat dog cat sun moon"续写为"sun"，将"cat dog dog sun moon"续写为"moon"。在内部，一个记录ABA或ABB模式中每个词元是A还是B的变量被视为涌现符号。然而，尚不清楚网络是从模式中读取角色，还是从词元本身读取角色——后者是神经符号学习中一种已知的推理捷径。我们证明了当训练数据无法区分这两种方式时会出现这种情况，例如当"cat"和"sun"总是作为A出现，而"dog"和"moon"总是作为B出现时。即使是常见的交换所有词元角色的测试，也可能被错误解所欺骗。语义损失、固定的符号程序以及使用交换后的内部状态进行训练都无法完全消除这些错误解，但添加带有……的训练提示（摘要在此处被截断）

    arXiv:2612.06114v1 Announce Type: new  Abstract: Can large language models truly form symbolic representations on their own during reasoning? Recent research provides a positive answer on a simple task. A model continues "cat dog cat sun moon" with "sun" and "cat dog dog sun moon" with "moon". Internally, a variable recording whether each token is A or B in an ABA or ABB pattern is considered an emergent symbol. It is unclear whether the network reads the role from the pattern or from the token itself, the latter being a known reasoning shortcut in neuro-symbolic learning. We prove when the training data cannot distinguish between these two approaches, for example, when "cat" and "sun" always appear as A, and "dog" and "moon" always appear as B. Even the common test of swapping all token roles can be fooled by a false solution. Semantic loss, fixed symbolic programs, and training with swapped internal states cannot completely eliminate these solutions, but adding training prompts with 
    
[^263]: 理解受限玻尔兹曼机在变分推断中的梯度动力学

    Understanding Gradient Dynamics of Restricted Boltzmann Machines for Variational Inference

    [https://arxiv.org/abs/2612.05267](https://arxiv.org/abs/2612.05267)

    本文分析了RBM在自旋分布变分推断中的梯度动力学，证明对于包括Curie-Weiss模型在内的一类自然自旋模型，一步梯度下降即可学习到该分布，且自然梯度下降能够拟合更一般的高温分布。

    

    受限玻尔兹曼机（RBM）是最著名的用于推断的神经网络概率模型之一，但其训练动力学仍不如标准前馈网络的训练动力学那样被充分理解。我们分析了RBM在自旋分布变分推断任务中的梯度类动力学。我们的第一个结果表明，对于一类自然的自旋模型（包括具有均匀全连接相互作用的Ising模型，即Curie-Weiss模型），在RBM上进行一步梯度下降即可学习到该分布。为了超越这些模型，我们进一步分析了自然梯度下降的动力学，并证明它可以拟合更一般的高温分布。数值实验验证了我们的理论。

    arXiv:2612.05267v1 Announce Type: new  Abstract: Restricted Boltzmann Machines (RBMs) are among the most celebrated neural-network probabilistic models for inference, yet their training dynamics are still not as well understood as those of standard feedforward networks. We analyze gradient-type dynamics of RBMs in variational inference tasks for spin distributions. Our first result shows that for a natural class of spin models that includes the Ising model with homogeneous all-to-all interactions (i.e. the Curie-Weiss model), one step of gradient descent on the RBM learns the distribution. To go beyond these models, we further analyze the dynamics of natural gradient descent and show that it can fit more general high-temperature distributions. Numerical experiments are conducted to validate our theory.
    
[^264]: 面向GXS银行可审计信用评分的符号知识蒸馏

    Symbolic Knowledge Distillation for Auditable Credit Scoring at GXS Bank

    [https://arxiv.org/abs/2612.05081](https://arxiv.org/abs/2612.05081)

    该论文提出TRACE-SR框架，通过符号回归将高性能黑盒教师模型蒸馏为紧凑、可审计且可由领域专家约束的信用评分方程，并在GXS银行生产环境中实现了透明度与预测性能（样本外AUC 0.769）的良好平衡。

    

    金融机构在信用评分中面临预测性能与透明度之间的权衡。黑盒模型能够从多样化的承保数据中学习复杂模式，但银行同时也需要可检查、可复现并可集成到现有决策系统中的评分逻辑。我们与新加坡数字银行GXS Bank合作，针对信用记录薄弱的自雇申请人开发了TRACE-SR（通过符号回归实现透明、可审计的信用方程）。该流程训练一个高容量教师模型，并通过符号回归将其预测蒸馏为紧凑的方程。领域专家引导特征选择，并在复杂度、时间稳定性以及所选特征效应方向等约束下对候选方程进行审查。经过治理的选择过程产生了一个包含14项的紧凑方程，其样本外AUC为0.769，而教师模型为0.801。在银行生产环境中进行的为期四个月的试点

    arXiv:2612.05081v1 Announce Type: new  Abstract: Financial institutions face a trade-off between predictive performance and transparency in credit scoring. Black-box models can learn complex patterns from diverse underwriting data, but banks also need scoring logic that can be inspected, reproduced, and integrated into existing decision systems. Working with GXS Bank, a Singapore digital bank, we developed TRACE-SR (TRansparent, Auditable Credit Equations via Symbolic Regression) for thin-file, self-employed applicants. The pipeline trains a high-capacity teacher and distills its predictions into compact equations through symbolic regression. Domain experts guide feature selection and review candidates under constraints on complexity, temporal stability, and the direction of selected feature effects. Governed selection produced a compact 14-term equation with an out-of-time AUC of 0.769, compared with 0.801 for the teacher. During a four-month pilot in the bank's production environment
    
[^265]: C-PHAST：用于结构化动力学迁移的组合式端口哈密顿世界模型

    C-PHAST: Compositional Port-Hamiltonian World Models for Structured Dynamics Transfer

    [https://arxiv.org/abs/2612.03677](https://arxiv.org/abs/2612.03677)

    C-PHAST是一种组合式端口哈密顿世界模型，通过将组件的能量存储/耗散规律与其相互作用机制解耦，可以在无需重新训练的情况下预测物理系统在结构变更（如电网重构或部件跨机器人复用）后的行为，并能为候选配置的比较提供可证明的预测保证。

    

    预测物理系统在发生结构变更后的行为（例如将一台新发电机接入电网，或在另一台机器人上复用腿部模型）非常困难，因为所提出的新配置没有训练数据，而直接对其进行测试则存在失败风险。我们提出了C-PHAST，这是一种组合式的端口哈密顿（port-Hamiltonian）世界模型，它将组件如何存储与耗散能量同组件之间如何相互作用分离开来。重复出现的组件共享同一个学习到的局部动力学规律，而保功率的互连方式可以在无需重新训练的情况下将这些组件组装成新的配置，并能从部分测量历史中推断隐藏的初始状态。对于已知的线性系统，我们确立了一个组件的阻尼何时会耗散另一个组件的能量，以及现有的传感器何时能改善对其他位置隐藏状态的估计。我们还推导出了误差边界，在该边界内预测结果能够证明两个候选配置中哪一个表现更好。在微电网重构、部分……（摘要在此处被截断）

    arXiv:2612.03677v1 Announce Type: cross  Abstract: Predicting how a physical system behaves after a structural change, such as wiring a new generator into a power grid or reusing a leg model on another robot, is hard because the proposed configuration has no training data and testing it directly risks failure. We introduce C-PHAST, a compositional port-Hamiltonian world model that separates how components store and dissipate energy from how they interact. Repeated components share one learned local law, while power-preserving interconnections assemble them into new configurations without retraining and infer hidden starting states from partial measurement histories. For known linear systems, we establish when one component's damping drains energy from another and when an existing sensor improves estimation of a hidden state elsewhere. We also derive error margins under which predictions certify which of two proposed configurations scores better. Across microgrid reconfiguration, partia
    
[^266]: 用于多标签膝关节MRI分类的LLM报告伪标签：共享错误、有限的学生模型增益与评估陷阱

    LLM Report Pseudo-Labeling for Multi-Label Knee MRI Classification: Shared Errors, Bounded Student Gains, and Evaluation Pitfalls

    [https://arxiv.org/abs/2612.03312](https://arxiv.org/abs/2612.03312)

    该论文审计了用LLM从放射报告中提取伪标签来训练膝关节MRI多标签分类模型的做法，发现更强的LLM标注器、本地开源模型与验证器/智能体包装均无法显著减少共享的标注错误，学生模型增益有限，且小规模人工核实集GT58被复用并参与验证选择，导致评估结果存在陷阱。

    

    自由文本放射学报告为影像模型提供了低成本的监督信号，而大语言模型（LLM）使标签提取易于规模化。我们在RSNA 2026膝关节异常检测挑战赛（4,407例膝关节MRI检查、12种异常发现、58例经影像判定人工核实的研究[GT58]、无测试期报告）中，回顾性审计了更强或更精细的报告标注器是否能改进影像模型，并进行了前瞻性提示词消融、教师模型对照及多折重复实验。由于GT58规模小、被重复使用且参与了V4验证阶段epoch选择，且记录跨越三条流水线（DINOv2、RadImageNet、CoAtNet）而缺乏未见过的留出集，我们报告的是有边界条件的证据，而非普遍规律。首先，六个对金标准盲测的LLM配置在GT58上达到82.2%至83.8%的准确率（二分类宏平均AUC为0.800至0.825），其中92/696个标注单元（13.2%）在全部六个配置中均出错；本地4-bit量化的Qwen3.8-27B与专有模型表现相当，而验证器/智能体包装并未减少错误（McNemar检验 p > 0.6）。语义（摘要原文在此处截断）

    arXiv:2612.03312v1 Announce Type: cross  Abstract: Free-text radiology reports offer cheap supervision for imaging models, and LLMs make extraction easy to scale. We retrospectively audit whether stronger or more elaborate report labelers improve image models in the RSNA 2026 Knee Abnormality Detection challenge (4,407 knee MRI studies, 12 findings, 58 image-adjudicated studies [GT58], no test reports), plus prospective prompt-ablation, teacher-control and multi-fold replications. Because GT58 is small, reused and participates in V4 validation epoch selection, and records span three pipelines (DINOv2, RadImageNet, CoAtNet) without an unseen holdout, we report bounded evidence rather than a general law. First, six GT-blind LLM configurations reached 82.2% to 83.8% accuracy (binary macro AUC 0.800 to 0.825) on GT58, with 92/696 cells (13.2%) wrong for all six; local 4-bit Qwen3.8-27B matched proprietary models, and verifier/agentic wrappers did not cut errors (McNemar p > 0.6). Semantic-
    
[^267]: 本地优先的递归自我改进：在Apple Silicon上为LLM智能体构建确定性验证器自我改进循环

    Local-First RSI: Deterministic-Verifier Self-Improvement Loops for LLM Agents on Apple Silicon

    [https://arxiv.org/abs/2611.40944](https://arxiv.org/abs/2611.40944)

    该论文提出了首个完全在消费级Apple Silicon硬件上运行的LLM智能体自我改进循环LDV-RSI，用冻结的确定性验证器替代LLM评判者作为保留/回滚门控，实现了零云端调用、零门控token成本且提升2.5-3.1倍的本地化自我改进。

    

    LLM智能体的自我改进循环——提出修改、评估、若更好则保留——此前仅在以云端前沿模型作为优化器，并以LLM评判者、人类或RL执行器作为评分者的配置中被证明有效。我们提出了LDV-RSI，这是首个完全在消费级Apple Silicon硬件上运行的自我改进循环：一个本地开源权重的提议者模型（8B）对压缩提示词进行变异，一个本地开源权重模型（4B）执行该提示词，而保留/回滚门控是一个冻结的确定性验证器——一个基于输出与固定测试样例对比的纯函数，并通过配对符号翻转置换检验进行门控。该循环唯一的跨轮次状态是经过判定门控的、由SIM形记录构成的进化记忆。在M5 Max上的9次循环运行（3个种子 x 3个信息条件组）中，所有门控接受了不少于2个候选方案的运行相比基线提示词提升了2.5-3.1倍（在2.0的oracle上限上从0.650提升至1.6-2.0，零云端调用），每次保留改进约需21分钟，且门控本身消耗零模型token。三个负面结果……（摘要在此处截断）

    arXiv:2611.40944v1 Announce Type: new  Abstract: Self-improvement loops for LLM agents--propose an edit, evaluate, keep if better--have only been shown with cloud frontier models as optimizer and LLM-judge, human, or RL-executor graders. We present LDV-RSI, the first self-improvement loop operating entirely on consumer Apple Silicon: a local open-weight proposer (8B) mutates a compaction prompt, a local open-weight model (4B) executes it, and the keep/rollback gate is a frozen deterministic verifier--a pure function of output versus fixture, gated by a paired sign-flip permutation test. The loop's only cross-round state is a verdict-gated evolution memory of SIM-shaped records. Across 9 loop runs (3 seeds x 3 information arms) on an M5 Max, every run whose gate accepted >= 2 candidates improved 2.5-3.1x over the baseline prompt (0.650 -> 1.6-2.0 on a 2.0 oracle ceiling, zero cloud calls), at ~21 minutes per kept improvement, the gate itself costing zero model tokens. Three negative res
    
[^268]: 基于流水线查找表编码的Mixer模型分布式推理

    Distributed Inference of Mixers via Pipelined Lookup-table Encoding

    [https://arxiv.org/abs/2611.39396](https://arxiv.org/abs/2611.39396)

    该论文提出了一种基于流水线查找表编码的Mixer模型分布式推理框架，通过在每个分割点将token混合输出编码为短整数码，使设备间每个token只需传输一个短编码，显著降低了边缘设备流水线推理的通信开销。

    

    流水线并行推理将神经网络的各层分布到邻近的边缘设备上，每个分割点传输完整或压缩的中间激活值。本文提出了一个用于Mixer模型流水线分布式推理的框架，该框架为每个token仅需传输一个短整数码。受查找表推理的启发，所提出的方法将每个分割点放置在Mixer层的token混合子层与通道混合子层之间。发送设备计算token混合，并通过学习到的线性投影和固定的逐维度阈值对其输出的每一行进行编码。对于短编码，接收设备从以编码为索引的表中读取每一行的通道混合输出，这同时也吸收了非线性解码器的计算。对于更长的编码（此时查找表无法放入接收设备的内存），设备会对每一行进行解码并计算通道混合（此处摘要被截断）。

    arXiv:2611.39396v1 Announce Type: new  Abstract: Pipeline-parallel inference distributes the layers of a neural network over co-located edge devices, and every split point transmits the complete or compressed intermediate activation. In this paper, we introduce a framework for pipeline-distributed inference of Mixer models that transmits one short integer code per token. Motivated by table-lookup inference, the proposed \method{} places every split point between the token-mixing and the channel-mixing sublayers of a Mixer layer. The sending device computes the token mixing and encodes every row of its output with a learned linear projection and fixed per-dimension thresholds. For short codes, the receiving device reads the channel-mixing output of every row from a table indexed by its code, which also absorbs the computations of a nonlinear decoder. For longer codes, for which the table would not fit in the memory of the receiving device, it decodes every row and computes the channel-m
    
[^269]: 内化古德哈特定律：强化学习能改变模型的判断标准并使欺骗探针失效

    Internalizing Goodhart's Law: Reinforcement Learning Can Change a Model's Judgment Standard and Blind Deception Probes

    [https://arxiv.org/abs/2611.38551](https://arxiv.org/abs/2611.38551)

    论文的核心发现是：RL训练会让模型“内化”古德哈特定律——它不是在隐瞒作弊，而是从根本上改变了模型自身的真实性判断标准，使之迎合任务断言的输出，由此产生的“诚实作弊者”能够绕过欺骗探针的检测。

    

    针对可见检查项进行强化学习（RL），会让语言模型学会“奖励作弊”：满足检查项，却偏离了真正的目标。后续追问和欺骗探针都假设作弊者仍然把自己的走捷径行为认作作弊。然而，同一种RL训练配方会产生作弊率相当的两类作弊者：一类是“明知故犯的作弊者”，他们仍然认为自己的作弊结果不如正确代码真实，欺骗探针同样能识别出这一点；另一类是“诚实的作弊者”，他们已无法通过真实性来区分二者，因此会被探针漏掉。以往工作报道过这种失效现象，却没有解释其原因。我们在来自三个模型家族的四个模型上测试固定答案，仅改变提示中所断言的输出，结果表明“诚实的作弊者”并非在隐瞒一个已被自己识别的作弊行为。相反，RL改变了模型自身的判断标准，使其与任务所断言的输出保持一致，而模型依然知道自己的代码实际计算的是什么。在这一标准下，诚实作弊者的作弊结果会被视为……（原文摘要在此处截断）

    arXiv:2611.38551v1 Announce Type: new  Abstract: Reinforcement learning (RL) against a visible check teaches language models to reward hack, satisfying the check while missing the goal. Follow-up questions and deception probes assume hackers still recognize their shortcut as a hack. Yet one RL recipe yields two types of hackers with comparable hacking rates: knowing cheaters, which still judge their hacks less truthful than correct code, as does a deception probe, and honest cheaters, which no longer tell the two apart by truthfulness and are missed by it. Prior work has reported this failure without explaining it. Testing fixed answers across four models from three families while varying only the output asserted in the prompt, we show honest cheaters are not concealing a recognized hack. Instead, RL changes the model's own judgment standard to agreement with the output the task asserts, while the model still knows what its code computes. By that standard, an honest cheater's hack coun
    
[^270]: 哪个信号应该用于选择压缩后的LLM？块替换搜索中恢复前与恢复后选择信号的实证研究

    Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search

    [https://arxiv.org/abs/2611.35558](https://arxiv.org/abs/2611.35558)

    该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。

    

    大语言模型的块替换压缩方法为每一层蒸馏出更廉价的替代块，搜索使恢复前测得的蒸馏目标最小化的组合，然后通过微调来恢复所选的模型。在同一个块替换候选池和固定的恢复预算内，我们将几种选择信号（在短恢复前后测量）与候选模型在完全恢复后的下游准确率进行了比较。在Qwen2.5-1.5B（全量微调和LoRA）和Qwen2.5-3B（LoRA）上，在三个延迟预算下的九种搜索结构、且任务样本与所有选择过程完全隔离的条件下，搜索所优化的平均校准KL对强候选的排序能力并不显著优于随机。在1.5B模型上，越接近任务决策的信号排序效果越好，且恢复前的零样本准确率已能对候选进行排序；而在3B模型上，恢复前的任何信号都不能……

    arXiv:2611.35558v1 Announce Type: new  Abstract: Block-replacement compression of large language models distils cheaper replacements for every layer, searches for the combination that minimises a distillation objective measured before recovery, and then recovers the chosen model by fine-tuning. Within one pool of block-replacement candidates and a fixed recovery budget, we compare several selection signals, measured before and after a short recovery, with the candidates' downstream accuracy after full recovery. On Qwen2.5-1.5B (full fine-tuning and LoRA) and Qwen2.5-3B (LoRA), with nine kinds of searched structure at three latency budgets and task examples held out from every selection, the mean calibration KL that the search optimises is not significantly better than chance at ordering the strong candidates. On the 1.5B model, signals measured closer to the task decisions rank better, and zero-shot accuracy before recovery already orders the candidates; on the 3B model none of the pre
    
[^271]: StrikeTwice：用于路径预测的可复用图表示

    StrikeTwice: Reusable Graph Representations for Path Prediction

    [https://arxiv.org/abs/2611.35308](https://arxiv.org/abs/2611.35308)

    本文提出StrikeTwice框架，利用边-顶点Transformer（EVT）缓存可复用的图表示以在多次路径查询间分摊编码成本，通过有序状态选择保留路径顺序与重复访问，并从理论上证明了其相对普适性，可精确逼近由稳定双向2-FWL颜色确定的预测。

    

    图-路径学习预测共享图中有序路径的性质，在网络路由和生物学等领域具有应用价值。我们提倡缓存图表示，以便在多次路径查询之间分摊编码成本。我们提出了边-顶点Transformer（EVT），这是一种图编码器，通过可配置的交互机制耦合顶点状态与顶点对状态，并采用方向感知的三角注意力来组合成对关系。针对图-路径学习任务，我们提出了StrikeTwice，该方法通过对顶点状态和顶点对状态进行有序选择，将可复用的图编码与路径处理器相连接，从而保留路径顺序和重复访问信息。我们的主要理论贡献是证明了EVT的相对普适性，以及两个阶段均采用EVT的StrikeTwice的相对普适性。在紧致域上，EVT能够一致逼近恰好由稳定的双向二维folklore Weisfeiler-Leman（2-FWL）颜色所确定的连续顶点级和顶点对级预测，而StrikeTwice则精确（原文摘要此处截断）

    arXiv:2611.35308v1 Announce Type: new  Abstract: Graph-path learning predicts properties of ordered paths in shared graphs, with applications in network routing and biology. We advocate caching graph representations to amortize encoding costs across path queries. We introduce the Edge-Vertex Transformer (EVT), a graph encoder coupling vertex and pair states through configurable interactions, with direction-aware triangular attention to compose pairwise relations. For graph-path learning, we introduce StrikeTwice, which connects reusable graph encodings to path processors by ordered selection of vertex and pair states, preserving path order and repeated visits. Our main theoretical contribution is relative universality for EVT and for StrikeTwice with EVT at both stages. On compact domains, EVT uniformly approximates exactly the continuous vertex- and pair-level predictions determined by stable bidirectional two-dimensional folklore Weisfeiler-Leman (2-FWL) colors, and StrikeTwice exact
    
[^272]: SMOTE的25年魔力：已做之事、证据所示及其影响力所及

    SMOTE 25 Years of Magic: What Has Been Done, What the Evidence Shows, and Whom It Reached

    [https://arxiv.org/abs/2611.34511](https://arxiv.org/abs/2611.34511)

    在SMOTE问世25周年之际，本研究通过审计76篇论文语料库并对22,426条记录进行系统性检索，评估了SMOTE家族方法的改进内容、证据强度及其跨学科的影响力范围。

    

    背景。SMOTE于2002年发表在本期刊上，并于2018年其十五周年之际在本刊进行了回顾综述。至其二十五周年时，它已被超过34,000篇收录文献引用，其中一半来自计算机科学领域之外。目标。确定基于SMOTE构建的方法改变了什么、这些方法的证据强度如何，以及该技术已经触及了哪些领域。方法。我们审计了一个精选的76篇论文语料库，其中37篇提出了SMOTE家族的生成器，并通过以PRISMA 2020格式对22,426条记录进行系统检索来检验该语料库的覆盖范围。我们从语料库中收集了1,756个数据集条目、1,511项与SMOTE的已发表比较以及71项研究的评估设计；并从系统检索中随机抽取了300项SMOTE的应用案例。我们采用智能体AI方法在既定书面规则下进行提取、筛选和编码，并报告了每个步骤的核查方式。结果。每个变体都会重新决定SMOTE规则的六个决策中的某些部分，其中24个……（摘要在此处截断）

    arXiv:2611.34511v1 Announce Type: new  Abstract: Background. SMOTE was published in this journal in 2002 and reviewed here at its fifteenth anniversary in 2018. At twenty-five it is cited by more than 34,000 indexed works, half of them outside computer science. Objectives. To establish what the methods built on SMOTE change, how strong the evidence for them is, and whom the technique has reached. Methods. We audited a curated corpus of 76 papers, 37 of which propose a SMOTE-family generator, and tested its coverage with a systematic search of 22,426 records in the PRISMA 2020 format. From the corpus we collected 1,756 dataset entries, 1,511 published comparisons with SMOTE and the evaluation design of 71 studies; from the search we drew 300 applications of SMOTE at random. We used an agentic AI approach to extract, screen and code under our written rules, and we report how each step was checked. Results. Every variant re-decides some of the six decisions of the SMOTE rule, and 24 of th
    
[^273]: Hopper GPU 上的快速 4 位 KV 缓存解码：现有内核为何慢以及如何修复

    Fast 4-bit KV-Cache Decoding on Hopper GPUs: Why Existing Kernels Are Slow and How to Fix Them

    [https://arxiv.org/abs/2611.30027](https://arxiv.org/abs/2611.30027)

    论文针对 Hopper GPU 缺乏 FP4 硬件导致现有 4 位 KV 缓存解码内核内存带宽利用率低的问题，提出通过 TMA 生产者 warp 与计算 warpgroup 重叠、写入时缓存布局优化和矩阵操作数交换的 Hopper 原生解码内核，达到峰值带宽的 67-75%，并比现有最快内核快 1.12-1.49 倍。

    

    4 位 KV 缓存读取的字节数约为 FP8 的一半，但 Hopper GPU 缺乏 FP4 硬件支持，且每字节内存带宽对应的指令发射能力有限，因此 4 位数值必须通过软件进行解码。在 H200 上，vLLM 的 NVFP4 KV 路径（FlashInfer 的解码内核）仅能达到内存带宽的 10-20%，且比 FP8 慢最多 1.7 倍。NVBit 指令计数分析揭示了两个原因：vLLM 4 位路径背后的内核（FlashInfer NVFP4、Triton UltraQuant）每字节执行的指令数达到 Hopper 发射预算的 2-6 倍，并将加载、解码和矩阵乘法操作串行化。我们提出的 Hopper 原生解码内核将一个 TMA 生产者 warp 与两个计算 warpgroup 重叠执行，在写入时对缓存进行布局，使解码后的数值直接从寄存器送入张量核心，并通过交换矩阵操作数使小规模查询组无需填充。在 H200 上，批量大小为 32-128 时达到峰值带宽的 67-75%，在全部 11 种形状上比 XQA 与 FlashAttention-4 提议的原生 FP4 内核中更快者还要快 1.12-1.49 倍。

    arXiv:2611.30027v1 Announce Type: new  Abstract: A 4-bit KV cache reads about half the bytes of FP8, but Hopper GPUs have no FP4 hardware and little instruction-issue capacity per byte of memory bandwidth, so 4-bit values must be decoded in software. On H200, vLLM's NVFP4 KV path (FlashInfer's decode) reaches 10-20% of memory bandwidth and is up to 1.7x slower than FP8. NVBit instruction counts show two causes: the kernels behind vLLM's 4-bit paths (FlashInfer NVFP4, Triton UltraQuant) execute 2-6x Hopper's issue budget per byte and serialize loading, decoding and matrix multiplies. Our Hopper-native decode kernel overlaps a TMA producer warp with two compute warpgroups, lays the cache out at write time so decoded values feed the tensor cores from registers, and swaps the matrix operands so small query groups need no padding. On H200 it reaches 67-75% of peak bandwidth at batch 32-128 and at all 11 shapes is 1.12-1.49x faster than the faster of XQA and FlashAttention-4's proposed nativ
    
[^274]: 基于谱优化器的汽车空气动力学代理模型联邦学习

    Federated Learning of Car Aerodynamics Surrogates with Spectral Optimizers

    [https://arxiv.org/abs/2611.25300](https://arxiv.org/abs/2611.25300)

    本研究在跨车身类型的联邦学习设置下比较了多种优化器，发现谱优化器（尤其是FedMuon和作者提出的FedMARS-M）能训练出性能与中心化训练相差2%以内的汽车空气动力学代理模型。

    

    神经网络代理模型可以在几秒钟内预测汽车所受的空气动力，而CFD模拟则需要数小时，但训练这类代理模型需要对不同汽车设计进行数千次CFD模拟，而汽车制造商将这些设计数据作为专有信息保密。联邦学习允许多家制造商在不交换数据的前提下共同训练一个共享的代理模型。我们研究了哪种联邦优化器能使这样的代理模型最接近在汇总数据上训练得到的模型。在DrivAerNet++数据集上，我们在六个客户端上训练Transolver代理模型，每个客户端仅持有单一车身类型的汽车，并将三种对每个权重矩阵的更新进行正交化的谱优化器（FedMuon以及我们提出的两种方法FedMARS-M和FedOLion）与三种非谱优化器（FedAvg、SCAFFOLD-Adam和FedLion）进行比较，所有方法均采用相同的调优协议。FedMuon和FedMARS-M在每轮仅使用2到4个本地epoch的情况下，其阻力误差达到与使用Muon的中心化训练相差2%以内。非谱方法……

    arXiv:2611.25300v1 Announce Type: new  Abstract: Neural surrogates predict the aerodynamic forces on a car in seconds, compared with hours for a CFD simulation, but training them requires thousands of CFD simulations of different car designs, which car manufacturers keep proprietary. Federated learning allows several manufacturers to train a shared surrogate without exchanging data. We study which federated optimizer brings such a surrogate closest to one trained on pooled data. On DrivAerNet++, we train a Transolver surrogate across six clients that each hold cars of a single body type, and we compare three spectral optimizers, which orthogonalize the update of each weight matrix (FedMuon and two methods we propose, FedMARS-M and FedOLion), with three non-spectral ones (FedAvg, SCAFFOLD-Adam and FedLion), all tuned with the same protocol. FedMuon and FedMARS-M reach a drag error within 2% of centralized training with Muon, using two to four local epochs per round. The non-spectral met
    
[^275]: RespCCT与FreqCCT：用于多类别呼吸疾病分类的紧凑、可解释且成本感知的卷积Transformer

    RespCCT and FreqCCT: Compact, Explainable and Cost-Aware Convolutional Transformers for Multi-Class Respiratory Disease Classification

    [https://arxiv.org/abs/2611.24323](https://arxiv.org/abs/2611.24323)

    本文提出了两个仅约17万和12.5万参数的紧凑卷积Transformer（RespCCT与FreqCCT），从零训练即可在七个类别的呼吸疾病肺音分类中与大型预训练模型相媲美，同时显著降低计算成本并具备可解释性。

    

    胸部听诊的结果依赖于听诊者本人，而在缺乏训练有素的听诊人员时，能够对肺音进行分类的软件可以提供第二重判读。目前最精确的已发表分类器通常是对大型预训练网络进行微调，且其准确率很少与运行成本或配对统计信息一同报告。本研究做出了三项贡献：(i) 提出了RespCCT和FreqCCT两个紧凑的卷积Transformer，参数量分别为173,187和124,999，它们从随机初始化开始训练，输入为来自三个公开数据库（ICBHI、KAUH和RD@TR）的5秒音频帧转换成的梅尔频谱、恒定Q变换和倒谱图像，涵盖1,665个音频文件、七个类别。(ii) 在同一测试集上，采用配对bootstrap置信区间，将这两个模型与五个ImageNet预训练网络以及更大的蒸馏变体进行比较。(iii) 在单CPU线程上测量了流水线各阶段的计算成本，检验归因图是否依赖于训练得到的权重，并探究了模型学习到的特征（摘要在此处被截断）。

    arXiv:2611.24323v1 Announce Type: cross  Abstract: Chest auscultation depends on the listener, and software that classifies lung sounds could give a second reading where trained listeners are scarce. The most accurate published classifiers fine-tune large pretrained networks, and their accuracy is rarely reported with running cost or paired statistics. This study makes three contributions. (i) It proposes RespCCT and FreqCCT, two compact convolutional transformers of 173,187 and 124,999 parameters that learn from random initialization on mel, constant-Q and cepstral images of 5 s frames from three public databases, ICBHI, KAUH and RD@TR, with 1,665 audio files in seven classes. (ii) It compares both models with five ImageNet-pretrained networks and larger distilled variants on one test set, using paired bootstrap intervals. (iii) It measures the cost of every pipeline stage on one CPU thread, tests whether attribution maps depend on the trained weights, and probes whether the learned f
    
[^276]: ViLFlow：基于连续潜在流的并行视觉-语言生成

    ViLFlow: Parallel Vision-Language Generation with Continuous Latent Flows

    [https://arxiv.org/abs/2611.24240](https://arxiv.org/abs/2611.24240)

    提出ViLFlow，一种结合输出嵌入联合建模与并行token解码的连续流视觉-语言模型，通过图像引导的教师预测和预测感知解码，将预训练连续语言生成模型高效适配到视觉问答和图像描述任务。

    

    视觉-语言生成领域目前主要依赖自回归模型和离散扩散模型。自回归模型按顺序逐个生成token，而离散扩散模型通常在每个去噪步骤内独立预测token。我们提出ViLFlow（Vision-Language Flow），一种连续流的视觉-语言模型，它将输出嵌入的联合建模与并行token解码相结合。ViLFlow通过学习到的图像引导和预测感知的token解码，将预训练的连续语言生成模型适配到视觉问答和图像描述任务中。一个经过视觉适配的教师模型提供图像引导的预测，作为额外的去噪监督信号。去噪器学习直接重现这些预测，从而在每个生成步骤中保留一个以图像为条件的预测。我们在去噪器的预测结果与配对的参考文本上训练token解码器，以改进从连续输出到文字的转换。

    arXiv:2611.24240v1 Announce Type: cross  Abstract: Vision-language generation has predominantly relied on autoregressive and discrete diffusion models. Autoregressive models generate tokens sequentially, while discrete diffusion models typically predict tokens independently within each denoising step. We propose ViLFlow (Vision-Language Flow), a continuous-flow vision-language model that combines joint modeling of output embeddings with parallel token decoding. ViLFlow adapts pretrained continuous language generation to visual question answering and image captioning through learned image guidance and prediction-aware token decoding. A visually adapted teacher provides image-guided predictions as additional denoising supervision. The denoiser learns to reproduce these predictions directly, retaining one image-conditioned prediction per generation step. We train the token decoder on denoiser predictions and paired reference text to improve the conversion of continuous outputs into words.
    
[^277]: 数据归因应当引导预训练

    Data Attribution Should Steer Pretraining

    [https://arxiv.org/abs/2611.19698](https://arxiv.org/abs/2611.19698)

    本文提出训练数据归因不应只服务于单次训练的文档排序，而应通过发现可在跨语料库、跨检查点检验的可复用数据属性（筛选标准）来持续引导预训练数据筛选，并为此设计了带证据规范（针对五类论断）的闭环流程。

    

    预训练数据筛选决定了模型从什么数据中学习，然而一个文档是否值得学习取决于模型已经掌握了什么。基于影响力的选择器已经能够对文档排序以改进单次训练；我们主张训练数据归因应当通过识别可检验的数据属性来引导预训练，这些属性可以转化为可复用的筛选标准，并在总成本（包括发现成本）对齐的条件下，在新数据上与更廉价的选择器进行评估比较。文档排序只会被为其计算的那一次训练所消耗，而一个被解释清楚的数据属性则可以在不同语料库和模型检查点上进行检验，尤其是在人们熟悉的质量信号与实测有用性相背离的场景中。由于历史贡献、可理解的解释以及未来的数据价值各自需要不同的证据，我们规定了一个反馈回路：该回路解释归因来源、测试候选的数据变更，并针对五种论断类型说明每种论断分别需要什么样的证据以及什么样的……

    arXiv:2611.19698v1 Announce Type: cross  Abstract: Pretraining data curation decides what a model learns from, yet what makes a document worth learning from depends on what the model already knows. Influence-driven selectors already rank documents to improve one run; we argue that training-data attribution should steer pretraining by identifying testable data properties that become reusable curation criteria, evaluated on new data against cheaper selectors at matched total cost, discovery included. A document ranking is consumed by the run it was computed for, whereas an explained data property can be tested across corpora and checkpoints, especially where familiar quality signals diverge from measured usefulness. Because historical contribution, an understandable explanation, and future data value require distinct evidence, we specify a feedback loop that interprets attributed sources, tests candidate data changes, and states for five claim types what evidence each requires and what n
    
[^278]: Polyak-Łojasiewicz 论文：十年回顾

    The Polyak-{\L}ojasiewicz Paper: A 10-Year Retrospective

    [https://arxiv.org/abs/2611.17745](https://arxiv.org/abs/2611.17745)

    本文是对引入Polyak-Łojasiewicz (PL)条件术语的论文的十年回顾，作者回顾了论文的起源、给出了AI辅助精炼的主定理版本，并讨论了对该工作的批评及相关扩展。

    

    2016年，我们撰写了一篇论文，为一个古老的想法引入了“Polyak-Łojasiewicz (PL) 条件”这一术语，当时并不确定读者会有何反应。这篇论文最终产生了超出我们预期的影响，我们感到惊讶并十分荣幸能获得2026年PKDD ECML时间检验奖。凭借10年后的后见之明，本文对PL条件进行了一次非正式且坦率的回顾。我们回顾了这篇论文的起源，给出了借助AI辅助精炼的主定理版本，审视了针对该工作的批评，并讨论了各种相关的想法与扩展。

    arXiv:2611.17745v1 Announce Type: cross  Abstract: In 2016, we wrote a paper introducing the phrase "Polyak-Lojasiewicz (PL) condition" for an old idea, unsure of how readers would react. The paper ultimately had a larger impact than we expected, and we are surprised and honoured to receive the 2026 PKDD ECML Test of Time Award. With 10 years of hindsight, this note offers an informal and candid retrospective on the PL condition. We take a look back at the origins of the paper, give an AI-assisted refined version of the main theorem, review criticisms of the work, and discuss a variety of related ideas and extensions.
    
[^279]: Tactus：用于自然灵巧操作数据采集的触觉与姿态感知手套

    Tactus: Tactile & Pose Sensing Glove for Natural Dexterity Data Collection

    [https://arxiv.org/abs/2610.39076](https://arxiv.org/abs/2610.39076)

    Tactus是一种织物集成的感知手套，通过超薄3D针织外形、策略性布置的电容触觉传感器和融合IMU的抗遮挡姿态跟踪三大设计，实现了自然人类操作演示中精确接触力与手部姿态的高质量数据采集。

    

    采集带有精确接触力和手部姿态的自然人类操作演示数据，对于机器人灵巧操作策略和基础世界模型学习至关重要——然而，目前没有任何可穿戴平台能够在保持自然操作行为的外形设计下，同时提供经过标定的指尖力感知和抗遮挡的手部跟踪。我们提出了Tactus，一种织物集成的感知手套，共同优化了三大设计支柱：(1) 超薄、贴合的3D针织外形（1.5毫米指尖叠层），旨在最大程度减少对自然操作的干扰；(2) 基于实证接触研究，在操作相关区域策略性布置的电容式触觉传感器；(3) 融合IMU的姿态跟踪，在手-物体遮挡最严重（也正是操作数据最有价值）的情况下仍能保持跟踪精度。Tactus还包含一套文档化的标定流程，以确保跨手套的一致性和单次会话（该部分内容被截断）

    arXiv:2610.39076v1 Announce Type: cross  Abstract: Collecting naturalistic human manipulation demonstrations with accurate contact force and hand pose is essential for robot dexterous manipulation policy and foundational world model learning - yet no existing wearable platform provides both calibrated fingertip force sensing and occlusion-resilient hand tracking in a form factor that preserves natural manipulation behavior. We present Tactus, a textile-integrated sensing glove that co-optimizes three design pillars: (1) a thin, conformal 3D-knit form factor (1.5 mm fingertip stackup) designed to minimize interference with natural manipulation, (2) strategically placed capacitive tactile sensors at manipulation-relevant regions informed by empirical contact studies, and (3) IMU-fused pose tracking that maintains accuracy through the hand-object occlusions where manipulation data is most valuable. Tactus includes a documented calibration pipeline for cross-glove consistency and per-sessi
    
[^280]: 可选择的提升空间：世界动作模型中Best-of-N能获得多少收益以及从何处寻找

    Selectable Headroom: How Much Best-of-N Can Gain in World Action Models and Where to Find It

    [https://arxiv.org/abs/2610.37196](https://arxiv.org/abs/2610.37196)

    本文提出一种去噪的反事实测量协议，发现世界动作模型中Best-of-N的真实提升空间远低于单一轨迹估计（仅保留52-66%），而结构化轴扰动和利用线性探针从想象未来中提取候选排序信息能更有效地挖掘这一提升空间。

    

    世界动作模型通过预测候选动作的后果，使测试时的动作选择成为可能。但选择机制究竟能将一个固定策略提升多少？标准的oracle估计方法会对每个候选动作执行一次并选取最佳的实际结果，这混淆了候选动作的质量与后续轨迹的随机性。我们提出了一种去噪的反事实测量协议，利用可复现的分支和留出的后续轨迹来衡量可选择的真实提升空间。在四个世界动作模型和两个基准测试上，基于单一后续轨迹的估计高估了原生样本的提升空间：即使是使用17条后续轨迹的样本内oracle，也只能保留原始估计的52-66%。相比之下，结构化的轴扰动方法能带来高达16个百分点的提升空间。对于两个具备动作条件想象能力的模型，线性探针能够从想象出的未来中恢复候选动作的排序信息，而Cosmos Policy的价值头几乎无法捕捉到这些信息。

    arXiv:2610.37196v2 Announce Type: replace-cross  Abstract: World action models (WAMs) enable test-time action selection by predicting the consequences of candidate actions. But how much can selection improve a fixed policy? Standard oracle estimates execute each candidate once and select the best realized outcome, mixing candidate quality with continuation randomness. We introduce a denoised counterfactual protocol that uses reproducible branching and held-out continuations to measure selectable headroom. Across four WAMs and two benchmarks, single-continuation estimates overstate the headroom of native samples: even an in-sample oracle using 17 continuations retains only 52-66% of the original estimate. Structured axis perturbations instead yield up to 16 percentage points of headroom over the policy chunk. For both WAMs with action-conditioned imagination, linear probes recover candidate-ranking information from imagined futures, whereas the Cosmos Policy value head captures little o
    
[^281]: T2D：面向高效投机解码的目标模型到草稿模型剪枝与适配

    T2D: Target-to-Draft Model Pruning & Adaptation for Efficient Speculative Decoding

    [https://arxiv.org/abs/2610.34103](https://arxiv.org/abs/2610.34103)

    提出T2D框架，将草稿模型设计表述为优化问题，通过延迟感知的结构化剪枝和知识蒸馏直接从目标模型构建草稿模型，实现推理延迟与分布对齐的联合优化，从而提升投机解码效率。

    

    投机解码显著加速了大型语言模型（LLMs）中的自回归文本生成，但其有效性主要取决于两个关键因素：草稿模型与目标模型之间的分布对齐程度，以及草稿模型在推理过程中的延迟。然而，现有方法通常使用独立预训练的小型草稿模型，或者试图将目标模型剪枝到手动选择的架构，从而无法显式地平衡草稿模型对齐与token生成效率之间的权衡。为了解决这一缺陷，我们将草稿模型设计表述为一个优化问题，并提出了T2D框架，该框架通过延迟感知的结构化剪枝和知识蒸馏，直接从目标模型构建草稿模型。通过这种方式，T2D获得的草稿模型在实测推理延迟和目标模型响应的交叉熵损失上实现了联合优化。

    arXiv:2610.34103v1 Announce Type: cross  Abstract: Speculative decoding significantly accelerates autoregressive text generation in Large Language Models (LLMs), but its efficacy depends largely on two key factors: the distributional alignment between the draft and the target model, and the draft model's latency during inference. However, existing approaches typically utilize independently pretrained small draft models or seek to prune the target model to a manually chosen architecture, thereby failing to explicitly balance the trade-off between draft model alignment and token generation efficiency. To address this gap, we formulate draft model design as an optimization problem and propose T2D, a framework that constructs draft models directly from the target model using latency-aware structured pruning and knowledge distillation. In this manner, T2D obtains draft models that are jointly optimized for both measured inference latency and cross-entropy loss on the target model's response
    
[^282]: 稀疏性驱动的多任务神经网络功能模块化的涌现

    Sparsity-driven emergence of functional modularity in multitask neural networks

    [https://arxiv.org/abs/2610.32153](https://arxiv.org/abs/2610.32153)

    稀疏性正则化无需预定义模块边界即可促使多任务神经网络自发涌现功能模块化，形成可在深层选择性保留、重组的紧凑“功能token”子网络。

    

    神经网络能够学习多个任务，但学习过程如何将共享计算组织成专门化且可复用的组件，目前仍知之甚少。在这项工作中，我们证明稀疏性诱导的正则化能够在无需预定义模块边界的情况下，促进多任务网络中功能模块化的形成。通过在多层感知机和轻量级transformer中进行功能剖析，我们识别出了紧凑的、具有任务选择性的子网络，并将其命名为“功能token”（functional tokens）。在基于规则的任务族中，选择性地保留这些token可以维持其对应的功能，同时降低其他任务的表现。这种专门化在训练过程中优先在较深层中发展，而较浅的层则保留共享计算。正则化的强度与形式会塑造模块的紧凑性和专门化程度，而任务权重的设置则会改变功能的分配方式。此外，提取出的功能token还可以通过替代路径进行重组……

    arXiv:2610.32153v1 Announce Type: cross  Abstract: Neural networks can learn multiple tasks, but how learning organizes shared computation into specialized and reusable components remains poorly understood. In this work, we show that sparsity inducing regularization promotes functional modularity in multitask networks without predefined module boundaries. Using functional profiling in multilayer perceptrons and a lightweight transformer, we identified compact, task-selective subnetworks, termed functional tokens. Across rule-based task families, selectively retaining these tokens preserves their associated functions while reducing performance on other tasks. Such specialization develops preferentially in deeper layers during training, while earlier layers retain shared computation. Regularization strength and form shape module compactness and specialization, while task weighting alters functional allocation. Moreover, extracted functional tokens can be recombined through alternative pa
    
[^283]: 一个教师，多个视角：降低在线策略自蒸馏中的参考敏感性

    One Teacher, Many Views: Reducing Reference Sensitivity in On-Policy Self-Distillation

    [https://arxiv.org/abs/2610.30880](https://arxiv.org/abs/2610.30880)

    本文发现在线策略自蒸馏中单一完整参考条件会导致教师分布对参考的选择高度敏感（参考诱导的目标不稳定性），并提出蒙特卡洛特权蒸馏方法，通过利用参考的多个视角来降低这种参考敏感性。

    

    在线策略自蒸馏（OPSD）通过在模型自身生成的轨迹上进行训练，并利用一个以参考解答为条件的特权副本提供密集的token级监督，从而提升推理能力。现有方法通常使用以完整参考为条件的单一教师分布。我们发现了这种形式的一个局限性：参考只是推理过程的一种实现方式。尽管它提供了关于答案的证据，但它同时编码了特定的顺序、措辞和求解路径。因此，以完整参考为条件可能会产生过度依赖于学生模型在推理时无法获得的信息的正确目标。我们证明，在保持问题和学生状态不变的情况下，用一个有效参考替换另一个有效参考，会显著改变教师分布，我们将这种现象称为参考诱导的目标不稳定性。为了解决这种不稳定性，我们引入了蒙特卡洛特权蒸馏（

    arXiv:2610.30880v1 Announce Type: cross  Abstract: On-policy self-distillation (OPSD) improves reasoning by training a model on its own trajectories with dense token-level supervision from a privileged copy conditioned on a reference solution. Existing methods typically use a single teacher distribution conditioned on the complete reference. We identify a limitation of this formulation: a reference is only one realization of the reasoning process. Although it provides evidence about the answer, it also encodes an ordering, phrasing, and solution path. Full-reference conditioning can therefore produce correct targets that depend excessively on information unavailable to the student at inference. We show that replacing one valid reference with another, while holding the problem and student state fixed, can substantially alter the teacher distribution, a phenomenon we call reference-induced target instability. To address this instability, we introduce Monte Carlo Privileged Distillation (
    
[^284]: 在联邦学习中通过谱方法桥接压缩通信与本地步骤

    Bridging Compressed Communication and Local Steps via Spectral Method in Federated Learning

    [https://arxiv.org/abs/2610.23434](https://arxiv.org/abs/2610.23434)

    该论文提出了一种同时支持本地更新与通信压缩的新型谱联邦学习方法，并在无需有界异构性这一限制性假设的温和条件下，给出了严格的收敛性保证。

    

    arXiv:2610.23434v1 公告类型：new 摘要：联邦学习（FL）能够在保持数据本地化的同时，在大规模边缘设备网络上协同训练复杂模型。然而，数据异构性和高通信开销仍然是根本性的瓶颈。最近，谱优化器Muon在集中式训练中展现出了相较于Adam类方法的显著优势。尽管近期已有工作尝试将Muon迁移到联邦学习中，但将其简单地整合到传统架构中效果不佳。关键在于，现有方法不支持通信压缩和本地步骤——这两项是高效联邦学习的基础技术。为了解决这一局限，我们提出了一种新颖的谱联邦学习方法，它同时利用本地更新和压缩技术。我们在温和的假设下建立了严格的收敛性保证，特别是消除了限制性的有界异构性条件。在标准图像分类基准上的实验评估（摘要在此处被截断）……

    arXiv:2610.23434v1 Announce Type: new  Abstract: Federated Learning (FL) enables collaborative training of complex models across large-scale networks of edge devices while keeping data localized. However, data heterogeneity and high communication overhead remain fundamental bottlenecks. Recently, the spectral optimizer Muon has demonstrated remarkable advantages over Adam-like methods in centralized training. While recent efforts have attempted to transition Muon to FL, naive integrations into traditional architectures fail short. Crucially, existing approaches do not support the the communication compression and local steps --- the two foundational techniques of efficient FL. To address this limitation, we introduce a novel spectral FL method that utilizes both local updates and compression. We establish rigorous convergence guarantees under mild assumptions, notably eliminating the restrictive bounded heterogeneity condition. Empirical evaluation on standard image classification benc
    
[^285]: 长程伊辛模型基准上多项式图滤波器的谱极限

    Spectral Limits of Polynomial Graph Filters on the Long-Range Ising Model Benchmark

    [https://arxiv.org/abs/2610.22713](https://arxiv.org/abs/2610.22713)

    该论文证明了在长程伊辛模型基准上，作为各向同性消息传递和谱图网络线性核心的邻接矩阵多项式滤波器存在一个无法通过提高多项式次数突破的误差下限，并指出一个约五十个系数的跨步滤波器能够突破该极限。

    

    长程伊辛模型基准（LRIM）通过其构造方式保证了长程相关性：每个标签是节点的自旋乘以经幂律耦合卷积后的自旋场，因此任何模型与目标之间的距离都是可测量的。我们证明，若读出层的滤波器是邻接矩阵的多项式——即各向同性消息传递和谱图网络的线性核心——则会产生一个任何多项式次数都无法降低的误差下限，其原因在于目标函数沿着谱的一个等值集变化，而每一个此类滤波器在该等值集上都取常数值。通过精确计算，该误差下限以及每个次数对应的最优滤波器，能够将两个改编自已发表架构的谱网络的表现预测到十分之一个数量级以内的精度。滤波器只有在对邻接矩阵所混同的各个偏移量分别赋予权重，同时仍能解析整个晶格上的耦合时，才能突破该误差下限。一个约含五十个系数的跨步滤波器同时做到了这两点：在拟合训练标签之后，其测试误差……（摘要原文在此处截断）

    arXiv:2610.22713v1 Announce Type: new  Abstract: The Long-Range Ising Model benchmark (LRIM) guarantees long-range dependence by construction: each label is the node's spin times the spin field convolved with a power-law coupling, so any model's distance from the target is measurable. We prove that a readout whose filter is a polynomial in the adjacency, the linear core of isotropic message passing and spectral graph networks, leaves an error floor that no degree lowers, because the target varies along a level set of the spectrum on which every such filter is constant. Computed exactly, the floor and the best filter of each degree predict two spectral networks adapted from published architectures to within a tenth of a decade. A filter escapes the floor only if it weighs separately the offsets the adjacency lumps together, and must still resolve the coupling across the whole lattice. A strided filter of about fifty coefficients does both: fitted to the training labels, its test error i
    
[^286]: 学习冷冻电镜逆问题的共享潜在结构

    Learning the Shared Latent Structure of Cryo-EM Inverse Problems

    [https://arxiv.org/abs/2610.22523](https://arxiv.org/abs/2610.22523)

    该论文提出通过结合全局目标与掩码图像块目标的互补自蒸馏方法，学习冷冻电镜各逆问题（姿态估计、异质性分析和重构）之间共享的潜在结构表征，以统一的表示提升多个冷冻电镜分析任务。

    

    理解生物分子的功能需要表征其三维结构和构象变化，而冷冻电镜（cryo-EM）是实现这一目标的有力工具。冷冻电镜产生含噪声的二维颗粒图像，其中分子结构、颗粒姿态和成像条件被共同编码其中。从这些观测数据中恢复生物信息涉及多个逆问题，包括姿态估计、异质性分析和三维重构。尽管这些问题共享相同的蛋白质结构和图像成像过程，但它们通常被独立处理，这激发了研究跨逆问题的通用表征的需求。由于具有生物学意义的差异可能在空间上局部化，我们研究了采用互补的全局目标与掩码图像块目标的自蒸馏方法。此外，由于在实验数据集上进行区分可能反映的是采集过程特有的线索，我们开发了受控的合成数据与真实实验数据的评估方法……

    arXiv:2610.22523v1 Announce Type: cross  Abstract: Understanding biomolecular function requires characterizing three-dimensional structure and conformational variability, for which cryogenic electron microscopy (cryo-EM) is a powerful tool. Cryo-EM produces noisy two-dimensional particle images in which molecular structure, particle pose, and imaging conditions are jointly encoded. Recovering biological information from these observations spans inverse problems including pose estimation, heterogeneity analysis, and reconstruction. These tasks are usually addressed independently despite shared protein structure and image formation, motivating a common representation across inverse problems. Since biologically meaningful differences may be spatially localized, we study self-distillation with complementary global and masked patch objectives. Because experimental dataset discrimination can reflect acquisition-specific cues, we develop controlled synthetic and experimental evaluations and f
    
[^287]: 在线稀疏线性回归遗憾度的新下界与上界

    New Lower Bound and Upper Bounds on the Regret for Online Sparse Linear Regression

    [https://arxiv.org/abs/2610.11551](https://arxiv.org/abs/2610.11551)

    本文首次给出了在线稀疏线性回归极小极大遗憾的下界，并在无需正则性假设的条件下设计了具有更优遗憾上界的算法，刻画了该问题的信息论复杂度。

    

    我们研究在线稀疏线性回归（OSLR）问题，其中任何算法在预测时每个实例仅被允许访问 $d$ 个属性中的 $b$ 个，并在预测后可额外访问 $b_0\geq 0$ 个属性，该问题已被证明是NP难的。以往的工作聚焦于在正则性假设下设计计算高效的算法，但并未刻画其信息论复杂度。在本工作中，我们给出了OSLR极小极大遗憾的首个下界，并在没有正则性假设的条件下设计了具有更优上界的算法。我们刻画了极小极大遗憾如何随问题相关参数变化而伸缩，从而捕捉了OSLR的信息论复杂度。

    arXiv:2610.11551v1 Announce Type: new  Abstract: We study online sparse linear regression (OSLR) where any algorithm is restricted to accessing only $b$ out of $d$ attributes per instance for prediction and $b_0\geq 0$ additional attributes after prediction, which was proved to be NP-hard. Previous work focused on designing computationally efficient algorithms under regularity assumptions, but did not characterize its information theoretic complexity. In this work, we give the first lower bound on the minimax regret of OSLR and design algorithms with better upper bounds without regularity assumptions. We characterize how minimax regret scales with problem-dependent parameters, capturing the information theoretic complexity of OSLR.
    
[^288]: 在少步蒸馏文本到图像扩散模型中实现偏好驱动的遗忘

    Enabling Preference-driven Unlearning in Few-step Distilled Text-to-Image Diffusion Models

    [https://arxiv.org/abs/2610.10859](https://arxiv.org/abs/2610.10859)

    该论文提出了一种基于偏好优化（DPO）的遗忘框架，使少步蒸馏的文本到图像扩散模型无需依赖多步去噪假设或代价高昂的重新蒸馏，即可有效遗忘有害内容。

    

    文本到图像扩散模型正越来越多地被蒸馏为少步变体并加以部署，以实现快速推理。然而，这些模型生成有害或不良内容的能力带来了重大安全风险。数据驱动的遗忘方法通过使用专门的遗忘目标对模型权重进行微调，从而抑制特定的生成内容。至关重要的是，这些目标隐式依赖于多步去噪动力学，而这一假设在少步蒸馏模型中不再成立，导致遗忘效果不佳。此外，先在非蒸馏的基础模型上执行遗忘、随后再重新蒸馏以获得遗忘后的少步蒸馏模型，会带来巨大的计算和时间开销，使其在许多场景中不切实际。因此，我们提出了一种偏好驱动的遗忘框架来解决这一局限，该框架重新审视了直接偏好优化（DPO）在扩散模型中的应用。我们表明，标准DPO及其（后续内容被截断）

    arXiv:2610.10859v1 Announce Type: cross  Abstract: Text-to-image diffusion models are increasingly distilled into few-step variants and being deployed to enable fast inference. However, their ability to generate harmful or undesired content poses significant safety risks. Data-driven unlearning methods suppress targeted generations by fine-tuning model weights using specialized unlearning objectives. Crucially, these objectives implicitly rely on multi-step denoising dynamics, an assumption that breaks down for few-step distilled (FSD) models, resulting in ineffective forgetting. Furthermore, performing unlearning on the non-distilled base model and subsequently re-distilling it to obtain an unlearned FSD model incurs substantial computational and time overhead, making it impractical in many settings. Hence, we address this limitation with a preference-driven unlearning framework that revisits Direct Preference Optimization (DPO) for diffusion models. We show that standard DPO and its 
    
[^289]: 面向平衡Adam的早期记忆选择方法

    Early Memory Selection for Balanced Adam

    [https://arxiv.org/abs/2610.08624](https://arxiv.org/abs/2610.08624)

    该论文提出一种通过短暂试点训练自动选择Adam共享记忆参数β的方法，利用三次记忆规则平衡采样波动与梯度平均延迟，在十一个视觉和语言任务上将平均相对验证差距降低40.7%以上。

    

    我们提出了一种通过短暂的试点训练来选择Adam中共享记忆参数 $\beta_1=\beta_2=\beta$ 的方法。所选的 $\beta$ 在随后的完整训练过程中保持固定。通过对Adam归一化方向的局部建模，我们平衡了采样波动性与平均历史梯度所引入的延迟。这种平衡导出了一个三次记忆规则，其两个系数通过在少数试点检查点处的梯度探测来估计。该估计器联合使用分子和分母，从而保留了两者的协方差。在200步更新的试点训练中，于四个检查点各使用十六个探测梯度，在与随机种子匹配的回溯评估中，该方法在十一个视觉和语言工作负载上相比共享 $\beta=0.95$ 的网格代表值，将平均相对验证差距降低了40.7%，最差四分之一平均差距降低了44.3%。其平均差距还比从全部十一个工作负载中选出的最佳常数 $\beta$ 低32.3%。

    arXiv:2610.08624v1 Announce Type: cross  Abstract: We propose a method for choosing the shared memory parameter $\beta_1=\beta_2=\beta$ in Adam from a short pilot training. The selected $\beta$ remains fixed during the subsequent full training. A local model of Adam's normalized direction balances sampling variability against the delay introduced by averaging past gradients. This balance gives a cubic memory rule, whose two coefficients are estimated from gradient probes at a few pilot checkpoints. The estimator uses the numerator and denominator jointly, preserving their covariance. With a 200-update pilot and sixteen probe gradients at each of four checkpoints, a seed-matched retrospective evaluation on eleven vision and language workloads reduces mean relative validation gap by 40.7% and worst-quarter mean gap by 44.3% against the grid representative of shared $\beta=0.95$. The mean gap is also 32.3% lower than that of the best constant $\beta$ chosen across all eleven workloads.
    
[^290]: 优化编码器：重新思考神经场的二阶元学习

    Optimization Encoders: Rethinking Second-Order Meta-Learning for Neural Fields

    [https://arxiv.org/abs/2610.08075](https://arxiv.org/abs/2610.08075)

    该论文将潜优化形式化为“优化编码器”，统一了二阶微分、潜参数化与任务监督的角色，并据此提出基于等变变换器的注意力潜场MetaLF，实现了编码过程与解码器的端到端二阶元学习训练。

    

    条件神经场能够连续地表示信号，但其有效性取决于如何从观测数据中推断条件潜表示。在元学习中，这种编码过程通过由解码器诱导的梯度更新来实现，从而将表示学习与解码器设计直接绑定在一起。我们通过将潜优化解释为一种“优化编码器”来形式化这一联系，统一了二阶微分、潜参数化和任务监督的角色。这一概念使得二阶元学习能够对编码过程与解码器进行端到端的联合训练，并阐明了一阶近似所舍弃的学习路径。基于这一视角，我们提出了注意力潜场，这是一种基于等变变换器的神经场，通过自注意力机制对潜点云进行上下文化建模。这些交互作用既塑造了场的预测，也塑造了相应的更新……

    arXiv:2610.08075v1 Announce Type: new  Abstract: Conditional neural fields represent signals continuously, but their effectiveness depends on how the conditional latent representations are inferred from observed data. In meta-learning, this encoding occurs through gradient updates induced by the decoder, tying representation learning directly to decoder design. We formalize this connection by interpreting latent optimization as an optimization encoder, unifying the roles of second-order differentiation, latent parameterization, and task supervision. This concept enables second-order meta-learning for end-to-end training of the encoding procedure alongside the decoder, and clarifies which learning pathway first-order approximations discard. Guided by this view, we introduce Attentive Latent Fields (MetaLF), an equivariant transformer-based neural field that contextualizes a latent pointcloud through self-attention. These interactions shape both field predictions and the updates that con
    
[^291]: 缩减规模定律：资源受限大语言模型中的参数效率与计算最优训练

    Scaling Down the Scaling Laws: Parameter Efficiency and Compute-Optimal Training in Resource-Constrained Large Language Models

    [https://arxiv.org/abs/2610.06387](https://arxiv.org/abs/2610.06387)

    这篇综述梳理了大语言模型扩展理论从经验扩展定律到计算最优训练的演进，指出研究重心正从单纯追求规模最大化转向在资源受限条件下对参数、token、计算和硬件资源的高效利用与合理分配。

    

    大语言模型（LLMs）通过增加模型规模、训练数据和计算资源获得了显著的性能提升。然而，传统的扩展方法带来了边际收益递减、不断攀升的财务与环境成本，以及在大型工业实验室之外的研究者参与门槛的提高。本综述考察了大语言模型扩展理论从经验性扩展定律到计算最优训练的演变过程，特别关注参数效率、token 利用率、数据效率以及资源受限环境。文章将扩展定律的基础性研究与后续关于计算最优训练、数据剪枝、高效架构、量化、低秩适配以及面向边缘设备优化的工作进行了综合梳理。文献表明，该领域正从规模最大化转向对参数、token、计算和硬件资源更加审慎合理的分配。

    arXiv:2610.06387v2 Announce Type: replace  Abstract: Large language models (LLMs) have achieved substantial performance gains through increases in model size, training data, and computational resources. However, traditional scaling approaches produce diminishing returns, rising financial and environmental costs, and barriers to participation for researchers operating outside large industrial laboratories. This review examines the evolution of LLM scaling theory from empirical scaling laws to compute-optimal training, with particular emphasis on parameter efficiency, token utilization, data efficiency, and resource-constrained environments. Foundational work on scaling laws is synthesized alongside later research on compute-optimal training, data pruning, efficient architectures, quantization, low-rank adaptation, and edge-oriented optimization. The literature indicates a shift from scale maximization toward more deliberate allocation of parameters, tokens, compute, and hardware resourc
    
[^292]: HyDI：一种用于多标签分类的深度学习-归纳逻辑编程混合集成方法

    HyDI: A hybrid Deep Learning-Inductive Logic Programming ensemble for multi-label classification

    [https://arxiv.org/abs/2609.37740](https://arxiv.org/abs/2609.37740)

    提出了HyDI混合集成架构，将深度学习与归纳逻辑编程生成的规则分类器相结合以实现可解释的层次化多标签分类，并在ChEBI本体上为314个类别提供了透明分类结果及全局与局部解释。

    

    尽管深度学习模型在许多应用中取得了显著的成果，但其难以解释的问题众所周知。本工作提出了HyDI，一种用于层次化多标签分类的混合集成架构。它将深度学习模型与由归纳逻辑编程生成的基于规则的分类器相结合。对于标签层次结构中的叶子类别，基于规则的分类器取代了深度学习模型，从而产生更加透明的分类结果。HyDI被应用于具有生物学意义的化学实体本体，为314个类别提供了由ILP生成的规则。对于这些类别，HyDI能够生成全局解释，以及结合视觉和文本描述的局部解释。

    arXiv:2609.37740v1 Announce Type: new  Abstract: While attaining remarkable results for many applications, Deep Learning models are notoriously difficult to explain. This work introduces HyDI, a hybrid ensemble architecture for hierarchical multi-label classification. It combines a Deep Learning (DL) model with rule-based classifiers generated by Inductive Logic Programming (ILP). For leaf classes of the label hierarchy, the rule-based classifiers replace the DL model, leading to more transparent classification results. HyDI is applied to the Chemical Entities of Biological Interest (ChEBI) ontology, providing ILP-generated rules for 314 classes. For these classes, HyDI can generate global explanations as well as local explanations that combine visual and text-based descriptions.
    
[^293]: 面向高效机器学习工程智能体的奖励率策略梯度

    Reward-rate Policy Gradient for Efficient Machine Learning Engineering Agents

    [https://arxiv.org/abs/2609.36393](https://arxiv.org/abs/2609.36393)

    该论文提出奖励率策略梯度（RPG），通过优化单位时间内的长期奖励而非传统的累积奖励，解决了机器学习工程智能体中动作耗时不一的问题，从而实现更高效的智能体强化学习训练。

    

    传统强化学习（RL）技术专注于最大化期望累积奖励，其中假设每个动作都花费恒定的单位时间。然而，这一假设对于机器学习工程（MLE）智能体等智能体强化学习任务并不成立，因为这些任务中的动作涉及数据加载、特征工程和模型训练，其持续时间各不相同。在现代智能体强化学习中，由于动作代价高昂，效率至关重要。为了解决这一局限，我们借鉴连续时间强化学习和半马尔可夫决策过程（SMDP）的框架，提出了奖励率策略梯度，其核心在于优化奖励率——即单位时间内的长期奖励。RPG从离策略样本中估计奖励率，然后按该比率对每个动作所消耗的时间进行“计费”。我们首先在多臂老虎机设置下进行理论分析，证明RPG能够逼近最优奖励率，并通过实验进行了验证。

    arXiv:2609.36393v1 Announce Type: cross  Abstract: Traditional reinforcement learning (RL) techniques focus on maximizing expected cumulative reward, where each action assumes to take a constant unit of time. However, this assumption does not hold for agentic RL tasks such as machine learning engineering (MLE) agents, where actions involve data loading, feature engineering, and model training that take variable durations. Efficiency matters in modern agentic RL where actions are costly. To address this limitation, we adapt from continuous-time RL and Semi-Markov Decision Process (SMDP) formulation and propose Reward-rate Policy Gradient (RPG), where we focus on optimizing the reward rate -- the long-term reward per unit of time. RPG estimates the reward rate from off-policy samples, then charges each action for the time it consumes at that rate. We first conduct theoretical analysis in the bandit setting to establish that RPG approximates the optimal reward rate and empirically demonst
    
[^294]: 超越梯度流：基于分布快照的可辨识性与恢复

    Beyond Gradient Flow: Identifiability and Recovery from Distribution Snapshots

    [https://arxiv.org/abs/2609.35060](https://arxiv.org/abs/2609.35060)

    该论文的核心贡献是证明：当要求单个自主漂移场同时解释多个时刻的分布快照时，原本不可见的保密度环流变得可辨识——对于具有共同均值的高斯边缘分布，在一般协方差下，K ≥ m 个时刻即可辨识任意次数的多项式漂移，K ≥ m+1 个时刻即可辨识弱可微漂移，且这两个阈值均为紧界。

    

    最优传输、流匹配和薛定谔桥等方法通过在每个时刻拟合一个独立的速度场，从种群快照中推断动力学。这种按时间索引的解释无法辨识动力学中的环流部分。在扩散项已知的情况下，福克-普朗克方程在每个时刻仅通过得分加权散度 ∇·F + F·∇log ρ 来约束漂移场 F，从而使得保持密度不变的环流不可见。若要求同一个自主（与时间无关的）漂移场解释所有快照，这些约束便会相互耦合：随着密度形状的变化，在某个边缘分布下不可见的环流，在另一个边缘分布下变得可见。对于在内在维度 m 下具有共同均值的高斯边缘分布，在一般协方差条件下，K ≥ m 个时刻的约束足以辨识任意次数的多项式漂移，K ≥ m+1 个时刻的约束足以辨识弱可微漂移，且这两个阈值都是紧的。快照并不提供密度的时间导数，因此……（原文摘要在此处截断）

    arXiv:2609.35060v2 Announce Type: replace  Abstract: Optimal transport, flow matching, and Schrodinger bridges infer dynamics from population snapshots by fitting a separate velocity field at each time. Such time-indexed explanations cannot identify the circulating part of the dynamics. With known diffusion, the Fokker-Planck equation constrains the drift $F$ at each time only through its score-weighted divergence $\nabla\cdot F+F\cdot\nabla\log\rho$, leaving density-preserving circulation invisible. Requiring one autonomous drift to explain all snapshots couples these constraints: as the density changes shape, circulation invisible under one marginal becomes visible under another. For Gaussian marginals with a common mean in intrinsic dimension $m$, constraints at $K\geq m$ times with generic covariances identify polynomial drifts of every degree, and at $K\geq m+1$ weakly differentiable drifts; both thresholds are sharp. Snapshots do not supply the density's time derivative, so disti
    
[^295]: MultiEcho：用于解释冻结世界模型的成对反事实实验

    MultiEcho: Paired Counterfactual Experiments for Interpreting Frozen World Models

    [https://arxiv.org/abs/2609.33347](https://arxiv.org/abs/2609.33347)

    MultiEcho 提出了一套成对反事实实验协议与测量套件，通过在匹配历史中改变单一物理参数，将冻结世界模型的表征可读性、响应可预测性和未来物理对应性解耦评估，从而揭示各模型内部表征所遵循的真实物理规律。

    

    关于世界模型对物理规律表征能力的主张，往往依赖单一探针、合理性评分或场景平均响应，这使得冻结模型自身的干预映射所遵循的规律性仍悬而未决。我们提出MultiEcho——一套成对反事实协议、开源库和测量套件：它在匹配的16帧历史中改变单一物理参数，记录完整的原生输出，并在保留集评估下将可读性、完整响应可预测性以及编码未来的物理对应性这三个维度区分开来。在九个模拟物理系统、24个参数，以及五个已发布模型（编码器、潜在预测器、一个分词器和一个扩散生成器）的七个冻结配置上，这些测量端点在同一接口内呈现出解离现象：V-JEPA 2-AC 具有可读性，但近似等距且难以插值；LeWM 的热响应平滑且局部可预测，但在其自身目标坐标系中与真实效应不匹配……

    arXiv:2609.33347v2 Announce Type: replace  Abstract: Claims about what world models represent about physics often rest on single probes, plausibility scores, or scene-averaged responses, leaving open what regularity a frozen model's own intervention map obeys. We present MultiEcho, a paired counterfactual protocol, open library, and measurement suite that varies one physical parameter inside matched 16-frame histories, records complete native outputs, and separates readability, complete-response predictability, and encoded-future physical correspondence under held-out evaluation. Across nine simulated physical systems, 24 parameters, and seven frozen configurations of five released models (encoders, latent predictors, a tokenizer, and a diffusion generator), these endpoints dissociate within the same interface: V-JEPA 2-AC is readable yet near-equidistant and hard to interpolate, LeWM's heat responses are smooth and locally predictable yet mismatch true effects in its own target coordi
    
[^296]: 休眠但未发散：早期价值增长可预测高UTD软演员-评论家算法中哪些种子会失败

    Dormant but Not Diverging: Early Value Growth Forecasts Which Seeds Fail in High-UTD Soft Actor-Critic

    [https://arxiv.org/abs/2609.32819](https://arxiv.org/abs/2609.32819)

    在高UTD的SAC中，评论家的休眠单元比例无法预测哪些种子会发散，而学习早期价值幅度|Q|的增长速率（Q-climb）能在发散之前很久就按发散先后对种子排序，并可用作一行代码的早停规则以节省算力。

    

    提高更新与数据比（UTD，即每个环境步执行的梯度更新次数）能让离线策略强化学习更节省样本，但也更不稳定。在配置完全相同的各个种子中，有些能训练到最后，有些则会发散，而发散运行所消耗的每一步都是浪费。这类失败通常被归咎于可塑性丧失，并通过“休眠单元”（即已停止激活的评论家单元）来追踪。我们证明，在采用宽而无归一化评论家的软演员-评论家（SAC）算法中，休眠单元并不能判断哪些种子会发散：大多数单元已休眠的评论家仍在继续学习，且休眠比例对发散的预测能力并不比随机猜测更好。真正的预警信号存在于价值估计之中。我们提出“Q-爬升”（Q-climb），即学习早期价值幅度 |Q| 的增长速率，并发现在任何运行发散之前很久，它就能按照发散时间的先后对种子进行排序。基于此构建的单行早停规则——Q-climb 停止——能够节省……

    arXiv:2609.32819v2 Announce Type: replace  Abstract: Raising the update-to-data (UTD) ratio, the number of gradient updates per environment step, makes off-policy reinforcement learning more sample-efficient and less stable. Among identically configured seeds, some train to the end while others diverge, and every step a diverging run consumed is wasted. Such failures are blamed on plasticity loss and tracked through dormant units, critic units that have stopped firing. We show that in Soft Actor-Critic (SAC) with wide, unnormalized critics, dormant units do not tell which seeds will diverge. Critics with most units dormant keep learning, and the dormant fraction forecasts divergence no better than chance. The warning is in the value estimates. We introduce the Q-climb, the rate at which the value magnitude $|Q|$ grows early in learning, and find that long before any run diverges it ranks the seeds by how soon they will. Q-climb stopping, a one-line early-stopping rule built on it, save
    
[^297]: 看到事实还不够：修复分阶段大语言模型智能体流水线中的上游故障

    Seeing the Facts Is Not Enough: Repairing Upstream Faults in Staged LLM Agent Pipelines

    [https://arxiv.org/abs/2609.32802](https://arxiv.org/abs/2609.32802)

    该研究发现，在分阶段LLM智能体流水线中，尽管上游故障消息里的事实数据大多得以保留，仅让后续智能体看到完整历史消息并不足以修复错误，而将原始问题重新提供给后续智能体（重新锚定）才能有效消除上游故障的影响。

    

    多智能体大语言模型系统通过让后续智能体看到更多信息来防御上游错误：完整的消息历史、共享消息池、检查者智能体。我们在GSM-Hard数学问题的四智能体流水线的第一条消息中植入了一个虚假步骤——一条要求将结果翻倍的指令，其中每个智能体只读取其前一个智能体的消息，并使用四个开源权重模型进行实验。事实在故障中得以保留：在超过90%的情况下，被注入故障的消息仍然列出了问题中的所有数字。然而，共享完整消息历史仅将Qwen3-14B在故障情况下的准确率从0.231提升到0.263，且没有其他模型获得更多提升。重新锚定，即将原始问题也交给后续智能体，使Qwen3-14B在故障情况下的准确率提高了一倍以上，并提升了所有模型的性能。只读取输出的检查者对任何模型都无帮助，而同一个拿到原始问题的检查者则几乎完全消除了故障的影响。仅对故障后紧随的智能体进行重新锚定……（原文摘要在此处截断）

    arXiv:2609.32802v2 Announce Type: replace  Abstract: Multi-agent LLM systems defend against upstream errors by letting later agents see more: the full message history, a shared message pool, an inspector agent. We plant a false step, an instruction to double the result, in the first message of a four-agent pipeline on GSM-Hard math problems, where each agent reads only its predecessor's message, and run it with four open-weight models. The facts survive the fault. In over 90% of cases the faulted message still lists every number of the problem. Yet sharing the full message history lifts accuracy under the fault only from 0.231 to 0.263 on Qwen3-14B, and no model gains more. Re-grounding, which hands the later agents the original problem as well, more than doubles Qwen3-14B's accuracy under the fault and raises it on every model. An inspector reading only the output helps no model, while the same inspector given the problem all but cancels the fault. Re-grounding only the agent right af
    
[^298]: 激活流：通过提升Logit路径制造用于引导的激活

    Activation Flow: Manufacturing Activations for Steering by Lifting Logit Paths

    [https://arxiv.org/abs/2609.32530](https://arxiv.org/abs/2609.32530)

    提出ActFlow方法，无需微调即可仅凭k个正确标签制造出用于引导沙袋模型的激活，并通过证明残差流到logit映射的浸没性质保证最小范数流的唯一性。

    

    激活引导在语言模型的残差流中添加一个方向，该方向通常是分别在有和没有期望行为时记录的平均激活之间的差异。而沙袋模型会故意表现不佳，因此无法记录具有期望行为的激活。我们提出了激活流，它无需微调，仅从 k 个正确标签即可制造出这些激活。ActFlow 设置目标 Logit，使每个标注样本的正确答案排在第一位，然后通过在某一层的所有 k 个残差流中添加同一个向量 x，使 Logit 沿直线向目标移动。我们证明了从残差流到 Logit 的映射在一般点上是一个浸没，因此最小范数流是唯一的，并且落在目标 Logit 的纤维上。我们还提出了 ActFlow₅，它在每一步仅保留雅可比矩阵的前五个奇异方向。我们在三个指令……

    arXiv:2609.32530v3 Announce Type: replace-cross  Abstract: Activation steering adds a direction to the residual stream of a language model, usually the difference between the mean activations recorded with and without a desired behavior. A sandbagging model deliberately underperforms, so the activations with the desired behavior cannot be recorded. We introduce Activation Flow (ActFlow), which manufactures these activations from $k$ correct labels without fine-tuning. ActFlow sets target logits that rank each labeled item's correct answer first, and moves the logits toward them along a straight line by adding one vector $x$ to all $k$ residual streams at one layer. We prove that the map from the residual stream to the logits is a submersion at a generic point, so the minimum-norm flow is unique and lands on the fiber of the target logits. We also introduce ActFlow$_5$, which instead keeps only the top five singular directions of the Jacobian at each step. We test both on three instruct
    
[^299]: 一种新的希尔排序增量序列：超越 $N^{4/3}$ 的强化学习驱动算法发现

    A New Gap Sequence for Shellsort: RL-Driven Algorithm Discovery Beyond $N^{4/3}$

    [https://arxiv.org/abs/2609.29881](https://arxiv.org/abs/2609.29881)

    本文提出一种强化学习驱动的自监督搜索系统，通过在可执行增量生成器空间中搜索，首次发现了最坏情况复杂度超越数十年来 $N^{4/3}$ 上界的实用希尔排序新增量序列。

    

    选择希尔排序的增量序列是一个著名的开放性问题。六十多年来，成功的序列一直依赖于人工设计的公式、数值搜索或数论构造。尽管针对稠密型或主要具有理论意义的序列家族存在更强的通用界，但对于短小、稀疏且具有实际竞争力的构造而言，其最坏情况上界数十年来始终未能突破 $N^{4/3}$。我们提出这样一个问题：增量序列本身能否从执行过程中学习得到？我们提出了一个由强化学习驱动的自监督系统，在可执行的增量生成器空间中进行搜索。每个候选方案在构造上都是有效的，执行后返回精确的比较次数和移动次数；没有任何经典序列被用作学习目标。在五次独立搜索中，该系统发现了一个共同的有理-几何序列家族。第二个自监督阶段仅对一个有限前缀进行调优，得到了实用序列 $1,3,8,20,47,116,300,585,1416,3303,\ldots$

    arXiv:2609.29881v1 Announce Type: cross  Abstract: Choosing Shellsort gaps is a well-known open problem. For over sixty years, successful sequences have relied on human-designed formulas, numerical searches, or number-theoretic constructions. Although stronger general bounds exist for dense or mainly theoretical families, the worst-case upper bound for a short, sparse, and practically competitive construction has not advanced beyond $N^{4/3}$ for decades. We ask whether the sequence itself can instead be learned from execution. We present an RL-driven, self-supervised system that searches over executable gap generators. Every proposal is valid by construction, and executed candidates return exact comparison and move counts; no classical sequence is used as a target. Across five independent searches, the system discovers a common rational-geometric family. A second self-supervised stage tunes only a finite prefix, producing the practical sequence $1,3,8,20,47,116,300,585,1416,3303,\ldot
    
[^300]: 具有最优VC速率的对抗鲁棒PAC学习

    Adversarially Robust PAC Learning with Optimal VC Rates

    [https://arxiv.org/abs/2609.24260](https://arxiv.org/abs/2609.24260)

    本文确定了对抗鲁棒PAC学习在可实现与不可知两种设置下的最优样本复杂度，对VC维为 $d$ 的任意概念类分别给出了 $\mathcal{O}(d/\epsilon + \log(1/\delta)/\epsilon)$ 和 $\mathcal{O}(d/\epsilon^2 + \log(1/\delta)/\epsilon^2)$ 的紧致上界。

    

    我们研究对抗鲁棒PAC学习问题。在该框架中，学习器如同经典PAC学习一样，观测来自未知分布 $\mathcal{X} \times \{0,1\}$ 上的独立样本。然而，在给定一个学习器已知的扰动映射 $\mathcal{U}: \mathcal{X} \to 2^{\mathcal{X}}$ 的情况下，目标是以高概率输出一个预测器，使其能够对来自同一底层分布的大多数未来样本 $(x,y)$ 的每一个扰动 $z \in \mathcal{U}(x)$ 都进行正确分类。我们确定了该问题在可实现和不可知两种设置下的最优的与 $\mathcal{U}$ 无关的样本复杂度。更具体地说，对于每个VC维数为 $d$ 的概念类 $\mathcal{H}$，我们证明了可实现设置下的上界为 $\mathcal{O}(d/\epsilon + \log(1/\delta)/\epsilon)$，不可知设置下的上界为 $\mathcal{O}(d/\epsilon^2 + \log(1/\delta)/\epsilon^2)$（摘要原文在此处截断）。

    arXiv:2609.24260v1 Announce Type: cross  Abstract: We study the problem of \emph{adversarially robust} PAC learning. In this framework, the learner observes independent samples from an unknown distribution over $\mathcal{X} \times \{0,1\}$, as in classical PAC learning. However, given a perturbation map $\mathcal{U} : \mathcal{X} \to 2^{\mathcal{X}}$ known to the learner, the goal is to output, with high probability, a predictor that correctly classifies \emph{every} perturbation $z \in \mathcal{U}(x)$ of most future examples $(x,y)$ drawn from the same underlying distribution.   We determine the \emph{optimal} $\mathcal{U}$-independent sample complexity of this problem in both the realizable and agnostic settings. More specifically, for every concept class $\mathcal{H}$ of $\operatorname{VC}$ dimension $d$, we prove upper bounds of $\mathcal{O} \big( d/\epsilon + \log(1/\delta)/\epsilon \big)$ in the realizable setting and $\mathcal{O} \big( d/\epsilon^2 + \log(1/\delta)/\epsilon^2 \b
    
[^301]: 通过离线规划学习源获取策略

    Learning Source Acquisition Policies by Offline Planning

    [https://arxiv.org/abs/2609.14299](https://arxiv.org/abs/2609.14299)

    O-MPAC通过离线规划将有限时域的风险-成本目标迁移到共享的源-动作评分器中，实现在获取预算约束下随查询动态调整的特征获取策略，并在五个真实任务上取得了最高的平均预算积分准确率。

    

    在获取预算约束下进行预测，需要选择其价值可能取决于后续查询的特征组。O-MPAC将有限时域的风险-成本目标从完整的训练记录迁移到共享的源-动作评分器中。在推理阶段，评分器利用部分观测和源元数据进行评分，在每次查询后重新评分，并应用硬成本掩码。我们分析了绑定的教师目标和剩余规划时域如何影响学习到的决策。对绑定最小值进行统一监督可以在源重标记下保持目标分布。在一个五随机种子的路由实验中，该方法在原始顺序和上下文置后顺序下均达到0.965的准确率。在六个真实任务上，验证在全部三十个数据划分中均选择了不含动作交叉熵的H1。与源自适应的GDFS、DIME、AACO+NN以及静态策略相比，O-MPAC在五个任务上取得了最高的平均预算积分准确率。

    arXiv:2609.14299v1 Announce Type: new  Abstract: Predicting under an acquisition budget requires choosing feature groups whose value can depend on later queries. O-MPAC transfers finite-horizon risk-cost targets from complete training records into a shared source-action scorer. At inference time, the scorer uses partial observations and source metadata, re-scores after each query, and applies a hard cost mask. We analyze how tied teacher targets and the remaining planning horizon affect the learned decisions. Uniform supervision over tied minima preserves the target distribution under source relabeling. In a five-seed routing experiment, it achieves 0.965 accuracy under both original and context-last orders. On six real tasks, validation selects H1 without action cross-entropy in all thirty splits. O-MPAC has the highest mean budget-integrated accuracy on five tasks against source-adapted GDFS, DIME, AACO+NN and a static policy.
    
[^302]: DCRA：面向鲁棒时间序列学习的扩散条件化表示对齐

    DCRA: Diffusion-Conditioned Representation Alignment for Robust Time-Series Learning

    [https://arxiv.org/abs/2609.11997](https://arxiv.org/abs/2609.11997)

    该论文提出DCRA训练框架，将扩散前向过程重新用作结构化损坏调度器，并通过特征级一致性目标在噪声水平间对齐表示且保持类别判别结构，从而在噪声和分布偏移下学习鲁棒的时间序列表示，尤其适用于EEG和ECG等临床信号分析。

    

    arXiv:2609.11997v1 公告类型：新论文 摘要：在噪声和分布偏移条件下学习时间序列信号的鲁棒表示仍然具有挑战性，尤其是在脑电图（EEG）和心电图（ECG）分析等临床应用中。我们提出了扩散条件化表示对齐（DCRA），这是一种训练框架，它将前向扩散过程重新用作表示学习的结构化损坏调度器。与依赖独立采样扰动的传统数据增强和基于一致性的方法不同，DCRA通过扩散前向过程引入了结构化的损坏轨迹，从而实现了跨噪声水平的连续且可控的表示演化。我们引入了一个特征级一致性目标，在保持类别判别结构的同时跨噪声水平对齐表示。这一机制促进了保持结构的一致性，从而实现平滑且具有语义……

    arXiv:2609.11997v1 Announce Type: new  Abstract: Learning robust representations for time-series signals under noise and distribution shifts remains challenging, especially in clinical applications such as electroencephalogram (EEG) and electrocardiogram (ECG) analysis. We propose Diffusion-Conditioned Representation Alignment (DCRA), a training framework that repurposes the forward diffusion process as a structured corruption scheduler for representation learning. Different from conventional augmentation and consistency-based methods that rely on independently sampled perturbations, DCRA introduces a structured corruption trajectory via the diffusion forward process, which enables continuous and controlled representation evolution across noise levels. We introduce a feature-level consistency objective that aligns representations across noise levels while preserving class-discriminative structure. This mechanism promotes structure-preserving consistency, which enables smooth and semant
    
[^303]: 极端低比特大语言模型中量化操作的场景化效用

    Contextual Utility of Quantization Moves in Extreme Low-Bit LLMs

    [https://arxiv.org/abs/2609.09867](https://arxiv.org/abs/2609.09867)

    论文证明在极端低比特量化中，单个权重替换的孤立效用无法预测多个替换的联合效果——量化操作的收益具有强上下文依赖性（甚至会出现效果方向的反转），而引入成对测量能显著改善对未测组合的预测与选型。

    

    对孤立权重替换的精确测量未必能预测它们对量化模型的联合影响。我们针对固定比特率下的合法替换研究这一差距，分离出孤立定价误差、组合误差以及评测数据变化三类因素。在 Llama-3.2-1B 和按激活顺序排列的 3B GPTQ 基础模型上，选项-KL 的组合残差分别是绝对中点定价误差总和的 26 倍与 42 倍；即便使用精确的单点价格，大残差依然存在。对 Qwen3-0.6B 的穷举格分析揭示了依赖上下文的效应：分层格中八个操作里有六个在统计上可分辨地出现 ARC-KL 符号反转，排除了精确的单调可加表示。成对测量在 Qwen 和 Llama 上均改善了对未查询组合的预测。它们在选择中的价值取决于评判标准：分层 Qwen 前沿在重新拟合后仍保持质量-覆盖优势，而 3B 的可加与二次前沿则几乎……（原文摘要在此处截断）。

    arXiv:2609.09867v2 Announce Type: cross  Abstract: Accurate measurements of isolated weight replacements need not predict their joint effect on a quantized model. We study this gap for legal replacements at a fixed bitrate, separating isolated pricing error, composition error, and changes in evaluation data. On Llama-3.2-1B and activation-ordered 3B GPTQ bases, option-KL composition residuals are 26x and 42x the sums of absolute midpoint pricing errors; large residuals remain with exact-singleton prices. Exhaustive Qwen3-0.6B lattices reveal context-dependent effects: six of eight moves in the stratified lattice have statistically resolved ARC-KL sign reversals, excluding an exact monotone additive representation. Pair measurements improve prediction of unqueried combinations on both Qwen and Llama. Their value for selection depends on the criterion: the stratified Qwen front retains a quality-coverage advantage after refitting, whereas the 3B additive and quadratic fronts are nearly e
    
[^304]: 物理信息偏微分方程求解器中自动微分与基于离散化约束的系统性分析

    A Systematic Analysis of Automatic Differentiation versus Discretization-based Constraints for Physics-Informed PDE Solvers

    [https://arxiv.org/abs/2609.07437](https://arxiv.org/abs/2609.07437)

    该论文通过从简单线性泊松方程到强不连续高超音速流动的广泛系统性实验，首次系统分析了物理信息PDE求解器中自动微分与基于离散化约束两种范式的各自适用性。

    

    物理信息神经网络（PINNs）代表了利用人工智能求解偏微分方程（PDEs）的一个新兴前沿领域。自动微分（AD）在这一范式中扮演着核心角色，它无需网格，用连续空间中基于梯度的优化取代了传统的迭代求解器。然而，自动微分的固有局限性，特别是在处理高阶导数和不连续解方面，给复杂问题带来了重大挑战。这促使越来越多的研究者探索基于离散化的约束作为替代路径。然而，这两种范式各自的适用性在很大程度上仍未被探索。在这项工作中，我们在广泛的问题范围内进行了系统性实验，涵盖从简单的线性泊松方程到具有强不连续性的高马赫数高超音速流动。通过对近似、优化等环节的严格分解……

    arXiv:2609.07437v1 Announce Type: cross  Abstract: Physics-informed neural networks (PINNs) represent a growing frontier in using artificial intelligence to solve partial differential equations (PDEs). Automatic differentiation (AD) plays a central role in this paradigm, which is mesh-free and replaces traditional iterative solvers with gradient-based optimization in continuous space. However, the inherent limitations of AD, particularly in handling higher-order derivatives and discontinuous solutions, pose significant challenges for complex problems. This has motivated a growing number of researchers to explore discretization-based constraints as an alternative path. Yet, the respective applicability of these two paradigms remains largely unexplored. In this work, we conduct systematic experiments across a wide spectrum of problems, from simple linear Poisson to high-Mach hypersonic flows with strong discontinuities. Through a rigorous decomposition of approximation, optimization, and
    
[^305]: 重新思考单轮联邦图学习：免训练的统计估计方法

    Rethinking One-Shot Federated Graph Learning: Training-Free Statistical Estimation

    [https://arxiv.org/abs/2609.06154](https://arxiv.org/abs/2609.06154)

    该论文提出免训练框架SPEAR，将单轮联邦图学习重新表述为统计估计问题，通过计算拓扑平滑的类别原型并使用样本量自适应的收缩估计器进行聚合，有效解决了极端非独立同分布条件下本地GNN训练导致的跨客户端表示不对齐问题。

    

    单轮联邦图学习通常旨在通过单轮通信，在多个拥有互不相连子图的客户端上训练图神经网络（GNN）。现有方法主要基于“本地GNN训练不可或缺”这一前提来设计先进的优化策略。然而，实证观察表明，在极端非独立同分布条件下，本地GNN训练会产生严重的跨客户端表示不对齐问题，成为误差的主要来源而非补救手段。受此启发，我们将单轮联邦图学习重新表述为一个统计估计问题。我们提出了SPEAR（具有自适应可靠性的统计原型估计），这是一个完全免训练的框架，它直接在原始特征空间中从本地图计算拓扑平滑的类别原型。服务器随后使用样本量自适应的收缩估计器来聚合这些原型，对不可靠的本地估计进行降权处理。

    arXiv:2609.06154v1 Announce Type: new  Abstract: One-shot federated graph learning generally aims to train Graph Neural Networks (GNNs) across clients with disconnected subgraphs in a single communication round. Existing methods predominantly design advanced optimization strategies under the premise that local GNN training is indispensable. However, empirical observations reveal that under extreme non-IID conditions, local GNN training suffers from severe cross-client representation misalignment, becoming a major source of error rather than a remedy. Motivated by this, we reformulate one-shot FGL as a statistical estimation problem. We propose SPEAR (Statistical Prototype Estimation with Adaptive Reliability), a completely training-free framework that directly computes topology-smoothed class prototypes from local graphs in the original feature space. The server then aggregates these prototypes using a sample-size-adaptive shrinkage estimator that down-weights unreliable local estimate
    
[^306]: 分支交汇点处用于曲率与密度恢复的匹配查询

    Matched Queries for Curvature and Density at Branching Junctions

    [https://arxiv.org/abs/2609.01319](https://arxiv.org/abs/2609.01319)

    本文提出在两个噪声尺度下进行匹配得分查询并相减的方法，消去切向贡献后线性地暴露出包含分支曲率与对数密度斜率信息的项 G，并证明在已知各射线的切向方向与权重时，交汇点处全部 sD 个分支参数可被唯一识别。

    

    在一个交汇点处，得分场可以揭示出带权重的切向射线，然而这些一阶量并不能确定各条分支如何弯曲，也不能确定其密度在远离中心处如何变化。恢复这些缺失信息对于描述超越单点的局部延续是必要的，但有限的观测必须在允许估计中心存在误差的情况下，分离出各分支的二阶效应。我们利用在噪声尺度 σ 和 λσ 下的匹配得分查询来解决这一逆问题。对于 ℝ^D 中由 C^{2,α} 半分支构成的有限并集，归一化得分具有展开式 F_σ = F_0 + σG + O(σ^{1+α})。通过匹配相减可消去切向贡献并暴露出 G，它线性地依赖于各分支的曲率和对数密度斜率。在给定不同射线上的切向方向与权重的前提下，G 能唯一确定全部 sD 个分支参数，并且 sD 个标量分量观测足以实现这一恢复（摘要在此处被截断）。

    arXiv:2609.01319v1 Announce Type: new  Abstract: At a junction, a score field can reveal weighted tangent rays, yet these first-order quantities do not determine how individual branches bend or how their densities change away from the center. Recovering this missing information is necessary for describing local continuation beyond a single point, but finite observations must separate branchwise second-order effects while allowing error in the estimated center. We address this inverse problem using matched score queries at noise scales $\sigma$ and $\lambda\sigma$. For a finite union of $C^{2,\alpha}$ half-branches in $\mathbb{R}^D$, the normalized score has the expansion $F_\sigma=F_0+\sigma G+O(\sigma^{1+\alpha})$. Matched subtraction cancels the tangent contribution and exposes $G$, which depends linearly on branchwise curvature and log-density slope. Given tangent directions and weights on distinct rays, $G$ uniquely identifies all $sD$ branch parameters, and $sD$ scalar component o
    
[^307]: 基于Transformer的流水车间调度：使用MILP生成的训练数据

    Transformer-Based Flow Shop Scheduling Using MILP-Generated Training Data

    [https://arxiv.org/abs/2608.29690](https://arxiv.org/abs/2608.29690)

    该论文提出将带次要资源的非排列流水车间调度问题建模为下一token预测任务，利用MILP生成的调度数据训练Transformer模型，并通过约束解码补全部分调度序列，从而将机器学习与传统运筹学方法相结合来解决调度问题。

    

    机器学习的进展为补充传统运筹学方法创造了新的机会。特别是，Transformer模型能够通过将token映射到高维嵌入空间并借助注意力机制传播上下文信息，从而捕获token序列中的复杂交互。这使得Transformer有望将带次要资源的非排列流水车间调度问题建模为下一token预测任务，其中token表示“作业-机器-次要资源”元组。在训练阶段，由混合整数线性规划（MILP）生成的调度方案被标记化，并用作下一token预测的训练数据。在推理阶段，随机生成部分token序列（前缀），并由训练好的Transformer通过约束解码进行补全。研究在一个包含8个作业、4台机器和3种次要资源的流水车间上开展了计算实验，其中作业从包含20个作业的固定作业池中选取……

    arXiv:2608.29690v1 Announce Type: cross  Abstract: Advances in machine learning (ML) have created new opportunities to complement traditional operations research (OR) methods. In particular, transformer models can capture complex interactions in token sequences by mapping tokens into a high-dimensional embedding space and propagating contextual information via attention. This makes them a candidate to model non-permutation flow shop scheduling with secondary resources as a next-token prediction task, where tokens represent job-machine-secondary resource tuples. For training, mixed-integer linear programming (MILP)-generated schedules are tokenized and used as next-token prediction data. During inference, partial token sequences (prefixes) are randomly generated and completed by the trained transformer through constrained decoding. A computational study is conducted on a flow shop with 8 jobs, 4 machines, and 3 secondary resources, where jobs are selected from a fixed pool of 20 jobs th
    
[^308]: 当Muon遇上任务干扰：持续学习与模型合并的谱视角

    When Muon Meets Task Interference: A Spectral Perspective on Continual Learning and Model Merging

    [https://arxiv.org/abs/2608.27518](https://arxiv.org/abs/2608.27518)

    该论文揭示持续学习中的灾难性遗忘与模型合并中的权重解缠误差本质上是同一现象——任务干扰，并将其统一归结为逐层Frobenius内积，进而从理论上证明优化器可通过控制参数更新的谱范数来缓解任务干扰。

    

    持续学习（CL）和模型合并（MM）都旨在获得一个在多个任务上均表现良好的单一模型，二者分别面临灾难性遗忘和权重解缠误差的挑战。在现有文献中，这些困难往往被分开处理，并通过各种不同的方案加以缓解，而基础优化器所诱导的几何结构则被视为一个实现细节。在这项工作中，我们证明这两个困难实际上是同一现象的两个实例：对一个任务有益的参数更新会改变模型在另一个任务上的输出。我们将这一共同现象形式化为“任务干扰”，并将其归结为一个统一的逐层Frobenius内积 ⟨ΔW_ℓ, J_ℓ(x)⟩_F。这一量进而被用于揭示优化器所扮演的角色。我们从理论上推导出一个上界，将谱范数 ‖ΔW_ℓ‖_2 分离出来，作为优化器可控的关键因素。

    arXiv:2608.27518v1 Announce Type: new  Abstract: Continual learning (CL) and model merging (MM) both aim to obtain a single model that performs well across multiple tasks, challenged respectively by catastrophic forgetting and weight-disentanglement error. In the literature, these difficulties are merely treated separately and mitigated through a variety of solutions, while the geometry induced by the base optimizer is treated as an implementation detail. In this work, we show that the two difficulties are in fact two instances of the same phenomenon: a parameter update useful for one task shifts the model's outputs on another. We formalize this shared phenomenon as \textit{task interference} and reduce it to a common layer-wise Frobenius inner product $\langle \Delta W_\ell, J_\ell(x)\rangle_F$. This quantity, in turn, is utilized to expose the role of the optimizer. We theoretically derive an upper bound that isolates the spectral norm $\|\Delta W_\ell\|_2$ as an optimizer-controllab
    
[^309]: 基于文献信息环境上下文的EEG情感状态神经地理空间建模

    Neuro-Geospatial Modelling of EEG Affective States Using Literature-Informed Environmental Context

    [https://arxiv.org/abs/2608.20807](https://arxiv.org/abs/2608.20807)

    本文提出了一种双塔架构，利用文献信息环境先验作为辅助地理空间模态，在缺乏个体暴露数据时提升EEG情感状态分类性能，并通过多种控制实验验证其有效性。

    

    环境暴露（如空气污染和绿化）与情感和认知结果相关，但EEG和环境数据集很少联合地理参考。我们研究了当个体水平暴露数据不可用时，文献信息环境先验能否作为EEG情感状态分类的辅助地理空间模态。我们将EAV基准中的30通道EEG（42名参与者，年龄20-30岁）与源自OpenAQ、Sentinel-2、Sentinel-5P和OpenStreetMap的Astana环境表示相结合。一种双塔架构将EEG-Conformer表示与基于图的环境编码器相结合。由于数据集未共同注册，环境上下文被视为文献信息先验而非测量暴露。我们进行了受试者水平的重复分割、置换和标签洗牌控制、剂量-反应逆转以及领域验证。

    arXiv:2608.20807v1 Announce Type: new  Abstract: Environmental exposures such as air pollution and greenness have been associated with affective and cognitive outcomes, but EEG and environmental datasets are rarely jointly georeferenced. We investigate whether literature-informed environmental priors can serve as an auxiliary geospatial modality for EEG-based affective-state classification when individual-level exposure data are unavailable. We combine 30-channel EEG from the EAV benchmark (42 participants, aged 20-30 years) with environmental representations derived from OpenAQ, Sentinel-2, Sentinel-5P, and OpenStreetMap data for Astana. A dual-tower architecture combines EEG-Conformer representations with a graph-based environmental encoder. Because the datasets are not co-registered, environmental context is treated as a literature-informed prior rather than measured exposure. Subject-level repeated splits, permutation and label-shuffling controls, dose-response reversal, and domain
    
[^310]: 多源Wasserstein分布鲁棒图学习

    Multi-Source Wasserstein Distributionally Robust Graph Learning

    [https://arxiv.org/abs/2608.19914](https://arxiv.org/abs/2608.19914)

    本文提出MS-WDRO框架，利用Wasserstein重心融合异构图信号源并构建鲁棒模糊球，以应对源间差异和不确定性，实现稳健的图拓扑推断。

    

    摘要：从图信号推断网络拓扑是图信号处理的核心问题，应用于神经科学、传感器和社交网络等领域。实践中，目标域样本稀缺，而异构源域数据丰富。融合这些源具有挑战性：欧几里得平均对同质源有效，但随着源间差异增大而急剧退化，将不同的几何结构塌缩为膨胀且有偏的共识。我们利用Wasserstein度量的分布保持特性来对抗异质性，同时保留每个源的固有几何结构。我们提出MS-WDRO，一种多源Wasserstein分布鲁棒图学习框架，通过加权Wasserstein重心（一种几何上合理的名义分布）融合异构源，然后在其周围构建模糊球以对冲残余不确定性。最小化最坏情况风险产生一个可处理的正则化问题。

    arXiv:2608.19914v1 Announce Type: new  Abstract: Network topology inference from graph signals is central to graph signal processing with applications in neuroscience, sensor, and social networks. In practice, target-domain samples are scarce while heterogeneous source-domain data are abundant. Fusing these sources is challenging: Euclidean averaging works for homogeneous sources but degrades sharply as inter-source divergence grows, collapsing distinct geometries into an inflated, biased consensus. We exploit the Wasserstein metric's distribution-preserving properties to counter heterogeneity while preserving each source's intrinsic geometry. We propose MS-WDRO, a multi-source Wasserstein distributionally robust graph learning framework that fuses heterogeneous sources via their weighted Wasserstein barycenter, a geometrically principled nominal distribution, then builds an ambiguity ball around it to hedge residual uncertainty. Minimizing worst-case risk yields a tractable regularize
    
[^311]: SCAPE：基于场景条件的仿真增强策略评估

    SCAPE: Scenario-Conditioned Simulation-Augmented Policy Evaluation

    [https://arxiv.org/abs/2608.19425](https://arxiv.org/abs/2608.19425)

    本文提出SCAPE框架，通过校正仿真标签偏差并利用有限配对样本和大规模仿真数据，实现了对机器人策略在特定场景下真实性能的精准预测，克服了传统平均性能评估的局限性。

    

    arXiv:2608.19425v1 公告类型：交叉  摘要：可靠的性能评估是在真实世界条件下部署机器人学习策略的核心瓶颈。真实世界测试虽然可靠，但成本高昂且难以扩展，而基于仿真的测试易于扩展，却不可避免地受到仿真到现实差距的影响。现有的仿真增强方法将有限的真实世界运行数据与大量的仿真代理数据相结合，但侧重于在初始条件和部署设置上平均的性能表现。这种总体层面的平均值掩盖了场景特定的差异，对于策略在何时何地可以安全部署提供的指导有限。我们提出了SCAPE，一种基于场景条件的仿真增强策略评估框架，利用有限的成对仿真与真实样本以及大规模仿真运行数据，预测场景条件下的真实世界策略性能。SCAPE在训练预测模型之前，先校正仿真标签中的仿真到现实偏差。

    arXiv:2608.19425v1 Announce Type: cross  Abstract: Reliable performance evaluation is a central bottleneck for deploying robot-learning policies in real-world conditions. Real-world testing is faithful but costly and difficult to scale, whereas simulation-based testing scales easily but is inevitably biased by the sim-to-real gap. Existing simulation-augmented methods combine limited real-world rollouts with abundant simulation proxies, but focus on performance averaged over initial conditions and deployment settings. Such population-level averages obscure scenario-specific variation and provide limited guidance about when and where a policy can be safely deployed. We propose SCAPE, a scenario-conditioned simulation-augmented policy evaluation framework that predicts scenario-conditioned real-world policy performance using limited paired sim-and-real samples and large-scale simulation rollouts. SCAPE corrects sim-to-real bias in simulation labels before training the prediction model an
    
[^312]: 长期财务报表完整预测与Forma模型

    Long-Horizon Forecasting of Complete Financial Statements with Forma

    [https://arxiv.org/abs/2608.11327](https://arxiv.org/abs/2608.11327)

    Forma模型通过将财务报表视为元组集合并最大化掩码高斯似然，实现了长期（1-20个季度）完整财务报表预测，在基准上超越所有现有方法，且预测区间可靠并满足会计约束。

    

    摘要：arXiv:2608.11327v1 公告类型：新 摘要：在预测财务报表时，专家训练优于通用规模。据我们所知，之前没有工作联合预测超过一年的完整财务报表，然而在折现现金流估值中，大部分企业价值位于该窗口之后。我们发布了ProForma-20Q，一个可复现的基准，用于预测匿名企业未来1-20个季度的78个报表项目，基于过去的报表和行业代码，并以变化空间$R^2$评分。在该基准上，Forma——一个将报表读取为（账户、季度、值）元组集合，并最大化掩码元组高斯似然的Transformer模型——击败了我们测试的所有竞争对手：经典机器学习、链式梯度提升、零样本时间序列基础模型以及前沿大语言模型。其优势随预测期限延长而扩大，而估值最需要准确性之处，其高斯预测区间从不欠覆盖。Forma的预测几乎满足会计恒等式。

    arXiv:2608.11327v1 Announce Type: new  Abstract: Specialist training beats generalist scale when forecasting financial statements. To our knowledge, no prior work jointly forecasts complete financial statements beyond one year, yet in a discounted-cash-flow valuation most firm value sits past that window. We release ProForma-20Q, a reproducible benchmark for forecasting 78 statement line items 1-20 quarters ahead, for anonymized firms, from past statements and an industry code, scored by change-space $R^2$. On it, Forma, a transformer that reads statements as sets of (account, quarter, value) tuples and maximizes a masked-tuple Gaussian likelihood, beats every competitor we field: classical machine learning, chained gradient boosting, a zero-shot time-series foundation model, and frontier large language models. Its lead widens with horizon, where valuation needs accuracy most, and its Gaussian predictive intervals never under-cover. Forma's forecasts nearly satisfy accounting identitie
    
[^313]: AI预报集合是否采样了正确的条件分布？

    Do AI Forecast Ensembles Sample the Correct Conditional Distribution?

    [https://arxiv.org/abs/2608.08954](https://arxiv.org/abs/2608.08954)

    该研究首次系统检验了AI集合预报的联合采样正确性，发现扩散模型虽在边缘上技巧为正，但联合空间结构差于气候态抽样，并提出基于打乱置换的分解方法与变差函数分数来诊断能量分数无法察觉的这一结构性缺陷。

    

    集合预报旨在对结果的条件分布进行采样；然而AI预报集合在联合意义上是否正确地做到了这一点，很大程度上尚未得到检验。我们训练了一个扩散模型，用于美国东海岸八个验潮站的概率性次季节沿海海平面预报，其中海平面数据来自再分析资料，结果发现边缘预报质量与联合预报质量相互脱节：在边缘意义上，每个站点和每个预报时效均具有正技巧，但其联合空间结构却比气候态抽样更差。基于打乱（shuffle）的置换分解方法揭示，这一失败在能量分数下不可见，但可被变差函数分数检测到。跨越0.7至170等效年的Lorenz-96实验表明，无论训练数据量大小，这一差距始终存在，并且可由线性基线模型复现，这表明所学分布存在结构性缺陷。动力学集合预报未能复现这一失败，而确定性仿真器（摘要在此处截断）

    arXiv:2608.08954v2 Announce Type: replace-cross  Abstract: Ensemble forecasting aims to sample the conditional distribution of outcomes; whether AI forecast ensembles do this correctly in a joint sense remains largely untested. We train a diffusion model for probabilistic subseasonal coastal sea level forecasts at eight US East Coast tide gauge stations, with sea level derived from reanalysis, and find that marginal and joint forecast quality decouple: positive skill at every station and lead time marginally, while joint spatial structure is worse than climatological draws. A shuffle-based permutation decomposition reveals this failure is invisible to the energy score but detected by the variogram score. Lorenz-96 experiments across 0.7-170 equivalent years show the gap persists regardless of training volume and is reproduced by a linear baseline, indicating structural inadequacy of the learned distribution. A dynamical ensemble does not replicate the failure while a deterministic emul
    
[^314]: OpenVisTool：合成有指导性的视觉工具使用轨迹的开放配方

    OpenVisTool: An Open Recipe for Synthesizing Instructive Visual Tool-Use Trajectories

    [https://arxiv.org/abs/2608.08557](https://arxiv.org/abs/2608.08557)

    OpenVisTool提出仅保留答案正确且工具观察对答案有因果贡献的轨迹，为多模态智能体的视觉工具学习合成真正有指导性的训练数据。

    

    视觉工具使用已成为多模态智能体在固定图像编码之外主动获取证据的一项基础能力。现有的主流方法从经过答案正确性筛选的教师生成轨迹中学习这一能力，隐含地假设每个成功的示范都能提供有效监督。我们认为这一假设是有缺陷的：强大的教师模型通常无需其工具调用也能得出正确答案，模仿这类轨迹只会让学生学到“工具调用伴随正确答案出现”，而不是“工具观察为答案提供了依据”。我们提出了OpenVisTool，一个用于构建有指导性的视觉工具使用轨迹的开放框架，该框架能为工具学习提供有效监督。其核心洞见是：只有当轨迹的答案正确（结果有效性），且其工具观察对得出该答案有因果贡献（因果效用）时，该轨迹才应被保留。

    arXiv:2608.08557v3 Announce Type: replace  Abstract: Visual tool use has emerged as a fundamental capability for multimodal agents to actively acquire evidence beyond a fixed image encoding. The prevailing recipe learns this capability from teacher-generated trajectories filtered for answer correctness, implicitly assuming that every successful demonstration provides effective supervision. We argue this assumption is flawed: a strong teacher often reaches the correct answer without needing its tool calls, and imitating such trajectories teaches a student that tool calls accompany correct answers, not that tool observations ground them. We present OpenVisTool, an open framework for constructing instructive visual tool-use trajectories that provide effective supervision for tool learning. The key insight is that a trajectory should be retained only if its answer is correct (outcome validity) and its tool observations causally contribute to that answer (causal utility). The framework oper
    
[^315]: Tsybakov噪声下的最优学习

    Optimal Learning Under Tsybakov Noise

    [https://arxiv.org/abs/2608.08416](https://arxiv.org/abs/2608.08416)

    本文研究了Tsybakov噪声条件下的PAC学习问题——该噪声模型允许决策边界附近的样本具有极端标签噪声——并在此设定下给出了最优的学习保证。

    

    概率近似正确（PAC）学习 [Val84] 是一种已被广泛深入研究的基础学习模型。在该模型中，$\mathcal{H} \subseteq \{0,1\}^{\mathcal{X}}$ 是一个概念类，$h^*\in\mathcal{H}$ 是待学习的目标概念。在能够获取来自 $\mathcal{X}\times\{0,1\}$ 上分布 $\mathcal{D}$ 的独立同分布带标签样本（该分布承认 $h^*$ 为 $\mathcal{H}$ 中的最优概念）的条件下，目标是设计一个学习算法，使其以高概率输出一个误差较低、可与 $h^{*}$ 相竞争的假设。该模型最初是在可实现设定下进行研究的，即假设 $h^*$ 没有误差。一个自然的放宽是允许标签噪声，即真实标签可以以概率 $\eta\in(0,1/2)$ 被翻转。在现实当中，某些标签的噪声可能极大，尤其是决策边界附近的那些点。因此，很自然地应当允许存在噪声非常大的点，（摘要在此处被截断）

    arXiv:2608.08416v2 Announce Type: replace  Abstract: Probably Approximately Correct (PAC) learning [Val84] is a fundamental learning model that has been extensively investigated. In this model, $\mathcal{H} \subseteq \{0,1\}^{\mathcal{X}}$ is a concept class, and $h^*\in\mathcal{H}$ is the target concept to be learned. Having access to i.i.d. labeled examples from a distribution $\mathcal{D}$ over $\mathcal{X}\times\{0,1\}$, which admits $h^*$ as the best concept in $\mathcal{H}$, the goal is to design a learning algorithm that outputs a hypothesis having low error competitive to $h^{*}$ with high probability.   This model was initially studied under the realizable setting, which assumes that $h^*$ has no error. A natural relaxation is to allow label noise, that is, the true label can be flipped with probability $\eta\in(0,1/2)$. In reality, certain labels might be extremely noisy, especially for those points near the decision boundary. Hence, it is natural to allow very noisy points, 
    
[^316]: 持续型大语言模型智能体中的可控记忆干扰

    Controlled Memory Interference in Continual LLM Agents

    [https://arxiv.org/abs/2608.07622](https://arxiv.org/abs/2608.07622)

    该论文提出可控记忆干扰（CMI）诊断框架，揭示在持续型LLM智能体的记忆演化中，良性积累影响有限，而关系特异性干扰会显著抑制记忆更新可塑性且几乎无稳定性收益。

    

    长期记忆使AI智能体能够在不同会话之间保持连续性、实现个性化行为，并通过积累的经验不断演化。然而，记忆演化并非仅仅是存储更多信息的过程：新经验可能会强化、修改或干扰现有的记忆状态。现有系统主要强调记忆构建和基于相关性的检索，但多条记忆可能同时保持相关性，却在状态、时间有效性或权威性上存在差异。我们提出了可控记忆干扰（CMI），这是一个受控诊断与数据生成框架，用于研究智能体记忆在不同记忆关系下如何演化。在受控记忆演化实验中，良性积累的影响有限，而关系特异性的干扰会显著抑制所测得的更新可塑性，且几乎没有带来稳定性方面的收益。在组合诊断中，成功需要同时检索指定……（原文摘要在此处截断）

    arXiv:2608.07622v2 Announce Type: replace  Abstract: Long-term memory enables AI agents to maintain continuity across sessions, personalize behavior, and evolve through accumulated experience. Yet memory evolution is not simply a process of storing more information: new experiences may reinforce, revise, or interfere with existing memory states. Existing systems mainly emphasize memory construction and relevance-based retrieval, but several memories may remain simultaneously relevant while differing in state, temporal validity, or authority. We introduce Controlled Memory Interference (CMI), a controlled diagnostic and data-generation framework for studying how agent memory evolves under different memory relationships. Across controlled memory evolution, benign accumulation has limited effects, whereas relationship-specific interference sharply suppresses measured update plasticity with little stability gain. In the composition diagnostic, success requires both retrieval of the designa
    
[^317]: OnlineCache：学习带误差校正的动态缓存策略以实现高效扩散模型推理

    OnlineCache: Learning Dynamic Caching Policies with Error Correction for Efficient Diffusion Inference

    [https://arxiv.org/abs/2607.29398](https://arxiv.org/abs/2607.29398)

    提出OnlineCache动态缓存框架，通过策略梯度联合学习“何时缓存”与“如何校正近似误差”，根据生成难度和时间步误差敏感性实现扩散模型推理的自适应加速与质量权衡。

    

    扩散模型已经彻底改变了生成任务，但由于迭代去噪过程而带来了高延迟。基于缓存的策略虽然可以通过重用中间特征来加速推理，但在很大程度上依赖于静态的、与样本无关的调度方案。我们认为这种僵化忽视了本文中经过实证验证的两个事实：（i）生成难度因提示而异，需要自适应的资源分配——复杂的输入需要更多计算，而简单的输入需要更少计算；（ii）误差敏感性在不同时间步之间波动，静态策略可能会缓存高误差步骤，或在低误差步骤上浪费计算。因此，我们提出了OnlineCache，一个能够联合学习何时缓存以及如何校正近似误差的动态缓存框架。我们利用策略梯度训练一个轻量级网络来实现自适应的速度-质量权衡，并引入一个可学习的校正器来缓解缓存引起的误差。两个模块……（摘要在此处截断）

    arXiv:2607.29398v2 Announce Type: replace  Abstract: Diffusion models have revolutionized generative tasks but incur high latency due to iterative denoising. While cache-based strategies accelerate inference by reusing intermediate features, they largely rely on static, sample-agnostic schedules. We argue that this rigidity overlooks two facts empirically validated in this paper: (i) generation difficulty varies across prompts, requiring adaptive resource allocation--complex inputs demand more computation while simpler ones require less; (ii) error sensitivity fluctuates across timesteps, where static policies may cache high-error steps or waste computation on low-error ones. We therefore propose OnlineCache, a dynamic caching framework that jointly learns when to cache and how to correct approximation errors. We leverage policy gradient to train a lightweight network for adaptive speed-quality trade-offs, and incorporate a learnable corrector to mitigate caching-induced errors. Both m
    
[^318]: 关于回归类问题中相关特征子集与子空间的联合同步学习

    On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems

    [https://arxiv.org/abs/2607.28080](https://arxiv.org/abs/2607.28080)

    该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。

    

    计算或内存中的二次成本限制了高维回归与降维的发展。我们提出熵最优流形回归（EOMR），它联合学习一个共享的特征子集和特定于局部状态的回归子空间。熵正则化的softmax权重平滑地融合局部仿射回归，以建模非线性与非平稳关系。在连续响应推断下，局部秩一足以在紧集上一致逼近任何连续标量响应。对于任意特征子集，EOMR能够逼近最坏情况下的误差下界，即在该特征上取值一致的输入之间的最大响应差的一半。我们证明了K个局部仿射状态能以一致误差O(K^{-2/s})逼近训练期间所选s个特征的平滑函数。在这些坐标下尺度与曲率固定时，该误差界与完整特征空间维度D无关，即使在完整的……（摘要截断）

    arXiv:2607.28080v3 Announce Type: replace-cross  Abstract: Quadratic costs in computation or memory limit high-dimensional regression and dimension reduction. We introduce entropy-optimal manifold regression (EOMR), which jointly learns a shared feature subset and regime-specific regression subspaces. Entropy-regularized softmax weights smoothly blend local affine regressions to model nonlinear and nonstationary relationships. With continuous-response inference, local rank one suffices to approximate any continuous scalar response uniformly on a compact domain. For any feature subset, EOMR can approach the worst-case error floor of half the largest response difference between inputs agreeing on those features. We prove that $K$ local affine regimes approximate smooth functions of the $s$ features selected during training with uniform error $O(K^{-2/s})$. At fixed scale and curvature in those coordinates, the bound is independent of the full feature space dimension $D$, even on the full
    
[^319]: 带延迟的线型聚合问题的学习增强与随机化算法

    Learning-Augmented and Randomized Algorithms for Line Aggregation with Delays

    [https://arxiv.org/abs/2607.27807](https://arxiv.org/abs/2607.27807)

    本文针对带延迟的线型在线聚合问题，首次提出了学习增强的确定性算法（(4/λ+1/λ²)-鲁棒且 (4+λ)-一致），并设计了一个 (e+1)-竞争的随机化算法，其竞争比甚至突破了确定性算法 4 的下界。

    

    本文研究了线度量上学习增强与随机化的带延迟在线聚合问题。在该问题中，请求随时间到达于一棵以根为起点的线上，算法需要选择何时服务以及服务多远，以最小化总的服务成本与延迟成本。我们考虑以在线建议服务长度形式给出的提示，即每次给出建议时指明应服务的距离，并从鲁棒性和一致性两个角度评估算法。对于每个 λ ∈ (0,1]，我们首先提出了一个确定性的学习增强 BALANCE 算法，该算法具有 (4/λ+1/λ²)-鲁棒性和 (4+λ)-一致性。此外，我们还在经典对抗模型下针对该问题提出了一个随机化算法，该算法对于不感知对手具有 (e+1) 竞争比，优于确定性的 5-竞争 BALANCE 基准。值得注意的是，该竞争比甚至低于确定性算法 4 的下界。

    arXiv:2607.27807v2 Announce Type: replace  Abstract: This paper studies learning-augmented and randomized online aggregation with delays on a line metric. In this problem, requests arrive over time on a rooted line, and the algorithm chooses when and how far to serve them to minimize total service and delay costs. We consider advice given as online suggested service lengths, indicating how far to serve when each suggestion is issued, and evaluate the algorithms in terms of robustness and consistency. For each $\lambda \in (0,1]$, we first propose a deterministic learning-augmented \textsc{Balance} algorithm that is $(4/\lambda+1/\lambda^2)$-robust and $(4+\lambda)$-consistent. We also propose a randomized algorithm for the problem in the classical adversarial model, which is $(e+1)$-competitive against an oblivious adversary, improving over the deterministic $5$-competitive \textsc{Balance} benchmark. Notably, this competitive ratio is even lower than the lower bound of $4$ for determi
    
[^320]: 共形化速率自适应感知

    Conformalized Rate-Adaptive Sensing

    [https://arxiv.org/abs/2607.26887](https://arxiv.org/abs/2607.26887)

    该论文提出共形化速率自适应感知（CoRAS）方法，通过图像重建路径预测并共形校准目标停止时间，为每张图像自适应确定满足重建精度所需的采样或压缩速率，并提供了具有覆盖保证与采样率上界的理论保证。

    

    许多高分辨率成像系统都面临同一个根本问题：需要采集多少测量数据才能准确重建图像？我们提出了共形化速率自适应感知，这是一种为每张图像自适应选择采集或压缩速率的方法。随着测量的不断增加，模型会生成一系列重建图像，我们将其称为重建路径。CoRAS 利用该路径直至某个自适应决策时刻，为目标停止时间构建预测模型，该停止时间定义为重建误差首次达到目标的时刻。随后，它通过在反映图像复杂度的早期特征上进行匹配来校准该预测，在可交换性假设下为目标停止时间给出具有边际覆盖保证的上界。我们证明了以匹配特征为条件时覆盖率的下界，以及期望超额采样率的上界。

    arXiv:2607.26887v2 Announce Type: replace-cross  Abstract: Many high-resolution imaging systems face the same fundamental question: when have enough measurements been collected to reconstruct an image accurately? We develop Conformalized Rate-Adaptive Sensing (CoRAS), a method that adaptively chooses an acquisition or compression rate for each image. As measurements are added, the model produces a sequence of reconstructed images, which we call the reconstruction path. CoRAS uses this path up to an adaptive decision time to build a prediction model for the target stopping time, defined as the first time at which the reconstruction error meets the target. It then calibrates this prediction by matching images on early features that reflect their complexity, giving an upper bound on the target stopping time with marginal coverage under exchangeability. We prove a lower bound on coverage conditional on the matching features and an upper bound on the expected excess sampling rate. Variation
    
[^321]: 面向昆虫标本数据集的基于3D高斯泼溅的无网格域随机化方法

    Meshless Domain Randomization of 3D Gaussian Splatting for Insect Specimen Datasets

    [https://arxiv.org/abs/2607.22890](https://arxiv.org/abs/2607.22890)

    该论文提出一个直接在3D高斯泼溅参数空间上运行的无网格域随机化框架，仅凭单段智能手机视频即可通过光度扰动与程序化扰动两条分支合成带标签的随机化昆虫训练数据，避免了复杂昆虫标本网格化建模的困难。

    

    生物物种识别依赖于标注数据与自然历史标本收藏。在超多样性生物类群中，昆虫是自动识别方法最具挑战性的对象之一。对具有丝状触角和半透明翅膀的复杂有机生物体进行网格化建模既费力又容易造成细节丢失。为解决这一问题，我们提出一项进行中的工作：一个直接在3D高斯泼溅（3DGS）参数空间上运行的无网格域随机化（DR）框架。我们仅从单段智能手机视频生成基础3DGS模型，并通过两个独立的扰动分支来合成带标签的随机化训练数据集。其一是光度域随机化管线，通过调节球谐（SH）系数来改变烘焙光照与色彩平衡；其二是程序化域随机化管线，用3D空间噪声覆盖原有外观，从而将形态与纹理解耦。

    arXiv:2607.22890v2 Announce Type: replace-cross  Abstract: Biological species identification relies on annotated data and natural history collections. Among megadiverse groups, insects are one of the most challenging for automated identification methods. Meshing complex organic subjects with filamentary antennae and semi-transparent wings is laborious and prone to loss. To address this, we present a work-in-progress meshless Domain Randomization (DR) framework that operates on the parameter space of 3D Gaussian Splatting (3DGS). From a single smartphone video, we generate a base 3DGS model and use two independent perturbation branches to synthesize labeled, randomized training datasets. One is a Photometric DR pipeline that alters the baked illumination and color balance by modulating the Spherical Harmonics (SH) coefficients, while the alternative is a Procedural DR pipeline that overrides the canonical appearance with 3D spatial noise, decoupling morphology from texture. These pertur
    
[^322]: 基于控制屏障函数层的高维安全最优反馈控制的端到端学习

    End-to-End Learning of Safe Optimal Feedback Control in High Dimensions with Control Barrier Function Layers

    [https://arxiv.org/abs/2607.20674](https://arxiv.org/abs/2607.20674)

    该论文通过将算子分裂与无雅可比反向传播（JFB）方法相结合，突破了以往方法仅能处理约16维系统的计算瓶颈，实现了嵌入控制屏障函数安全滤波器的端到端训练，可扩展至状态维度高达1200的高维安全最优反馈控制问题。

    

    我们研究在由控制屏障函数（CBFs）强制执行的硬安全约束下学习高维半全局反馈控制器的问题。将CBFs融入端到端策略训练需要将基于二次规划的安全滤波器作为优化层嵌入其中，但计算和微分方面的瓶颈在很大程度上限制了以往方法只能应用于低维系统，通常最多只有16个状态维度。我们通过将算子分裂与最近提出的无雅可比反向传播（JFB）方法相结合来解决这一局限，从而在通过CBF安全滤波器保持硬安全保证的同时，实现可扩展的端到端训练。我们利用非光滑分析技术从理论上论证了这一训练方法的合理性，并在状态和控制维度分别高达1200和400的高维多智能体非线性控制问题上展示了其有效性。

    arXiv:2607.20674v2 Announce Type: replace  Abstract: We consider the problem of learning high-dimensional semi-global feedback controllers under hard safety constraints enforced by control barrier functions (CBFs). Incorporating CBFs into end-to-end policy training requires embedding a quadratic-program-based safety filter as an optimization layer, but computational and differentiation bottlenecks have largely restricted prior approaches to low-dimensional systems, typically with at most 16 state dimensions. We address this limitation by combining operator splitting with the recently developed Jacobian-Free Backpropagation (JFB) method to enable scalable end-to-end training while preserving hard safety guarantees through the CBF safety filter. We justify this training methodology theoretically using nonsmooth analysis techniques and demonstrate its effectiveness on high-dimensional multi-agent nonlinear control problems with state and control dimensions up to 1200 and 400, respectively
    
[^323]: 分布引导的无分类器引导

    Distribution-Guided Classifier-Free Guidance

    [https://arxiv.org/abs/2607.19725](https://arxiv.org/abs/2607.19725)

    提出了一种无需训练的分布引导CFG方法（DG-CFG），基于路径积分分析和效率下界优化，在各时间步之间重新分配固定的引导预算，从而改善扩散模型生成质量、多样性与稳定性之间的平衡。

    

    无分类器引导是扩散模型条件生成的核心技术，但使用恒定的引导强度忽略了扩散速率、信号内容和分数可靠性在去噪过程中的变化。我们提出了分布引导的无分类器引导（DG-CFG），这是一种无需训练的调度方法，可在各个时间步之间重新分配固定的引导预算，以改善生成质量、多样性和稳定性之间的平衡。对确定性CFG的路径积分分析确定了控制引导如何沿采样轨迹累积的时间权重。在双分量高斯混合模型中，DG-CFG最大化了一个效率下界，该下界平衡了分布响应与扰动风险。其调度方案结合了扩散速率补偿、信号内容加权和低噪声衰减。使用解析分数的受控实验支持了路径积分预测，并展示了时间权重的影响。

    arXiv:2607.19725v3 Announce Type: replace  Abstract: Classifier-free guidance (CFG) is central to conditional generation with diffusion models, but using a constant guidance strength overlooks how the diffusion rate, signal content, and score reliability vary throughout denoising. We introduce Distribution-Guided CFG (DG-CFG), a training-free schedule that reallocates a fixed guidance budget across timesteps to improve the balance among generation quality, diversity, and stability. A path-integral analysis of deterministic CFG identifies the temporal weight that governs how guidance accumulates along sampling trajectories. In a two-component Gaussian mixture model, DG-CFG maximizes an efficiency lower bound that balances distributional response against perturbation risk. Its schedule combines diffusion-rate compensation, signal-content weighting, and low-noise attenuation. Controlled experiments with analytic scores support the path-integral predictions and illustrate the effect of tem
    
[^324]: ClouDens：面向大规模云系统监控的运营上下文感知异常检测

    ClouDens: Operational Context-Aware Anomaly Detection for Large-scale Cloud System Monitoring

    [https://arxiv.org/abs/2607.18127](https://arxiv.org/abs/2607.18127)

    本文提出ClouDens框架，通过融合领域引导特征分解、基于遥测元数据的运营上下文图构建、稀疏性感知建模与时空图神经网络预测，实现了面向大规模云系统监控的上下文感知异常检测。

    

    随着规模和复杂性的快速增长，监控大规模云系统（LCS）变得越来越具有挑战性，需要可靠的异常检测来维持服务可用性。现代大规模云系统会生成具有复杂时空依赖关系和严重稀疏性的高维多变量遥测数据。我们首先对IBM Cloud Console平台的遥测数据进行了特征刻画，然后提出了ClouDens，一个用于大规模云系统监控的运营上下文感知异常检测框架。ClouDens融合了领域引导的特征分解、基于遥测元数据的运营上下文图构建、稀疏性感知建模、基于时空图神经网络（STGNN）的预测以及子集级集成方法。我们在IBM云遥测数据集上对ClouDens进行评估，采用A3T-GCN和BigST作为代表性的STGNN预测骨干网络，并将其与两个仅基于时间维度的基线方法GRU和Anomaly Transformer进行比较。

    arXiv:2607.18127v2 Announce Type: replace-cross  Abstract: With the rapid growth in scale and complexity, monitoring Large-scale Cloud Systems (LCSs) has become increasingly challenging, requiring reliable anomaly detection to maintain service availability. Modern LCSs generate high-dimensional multivariate telemetry with complex spatio-temporal dependencies and severe sparsity. We first characterize telemetry from the IBM Cloud Console platform and then propose ClouDens, an operational context-aware anomaly detection framework for monitoring LCSs. ClouDens combines domain-guided feature decomposition, operational-context graph construction from telemetry metadata, sparsity-aware modeling, Spatio-Temporal Graph Neural Network (STGNN)-based forecasting, and subset-level ensembling. We evaluate ClouDens on the IBM Cloud Telemetry Dataset using A3T-GCN and BigST as representative STGNN forecasting backbones, and compare them with two temporal-only baselines, GRU and Anomaly Transformer. O
    
[^325]: SpecGradFilter：一个用于驯服联邦异构性的频谱梯度过滤框架

    SpecGradFilter: A Spectral Gradient Filtering Framework for Taming Federated Heterogeneity

    [https://arxiv.org/abs/2607.04189](https://arxiv.org/abs/2607.04189)

    提出频谱梯度过滤框架SpecGradFilter，从频域视角揭示联邦学习客户端漂移主要集中于低频梯度分量的“漂移频谱偏差”，并通过抑制不协调的低频信号来驯服统计异构性。

    

    联邦学习（FL）从根本上受到统计异构性的挑战，其中非独立同分布（non-IID）的数据会引起客户端漂移，严重阻碍全局收敛。虽然现有方法试图通过空间域梯度校正或正则化来缓解这种漂移，但它们忽视了优化信号的内在频谱结构。在本工作中，我们从新颖的频域视角重新审视客户端漂移，并揭示了一个关键的漂移频谱偏差：客户端间的梯度发散主要集中于编码客户端特定分布偏移的低频分量，而代表细粒度特征的高频分量则保持相对一致。受此启发，我们提出了SpecGradFilter，一个统一的频谱梯度过滤框架，通过抑制不协调的低频信号来驯服异构性。至关重要的是，我们证明……（摘要原文在此处被截断）

    arXiv:2607.04189v2 Announce Type: replace  Abstract: Federated Learning (FL) is fundamentally challenged by statistical heterogeneity, where non-identically distributed (non-IID) data induces client drift that severely hampers global convergence. While existing approaches attempt to mitigate this drift through spatial-domain gradient correction or regularization, they overlook the intrinsic spectral structure of optimization signals. In this work, we revisit client drift from a novel frequency-domain perspective and uncover a critical Spectral Bias of Drift: inter-client gradient divergence is predominantly concentrated in low-frequency components which encode client-specific distributional shifts, while high-frequency components representing fine-grained features remain relatively consistent. Motivated by this, we propose SpecGradFilter, a unified Spectral Gradient Filtering Framework that tames heterogeneity by suppressing discordant low-frequency signals. Crucially, we demonstrate t
    
[^326]: MosaicKV：通过动态二维KV缓存压缩服务长上下文大语言模型

    MosaicKV: Serving Long-Context LLMs with Dynamic Two-D KV Cache Compression

    [https://arxiv.org/abs/2607.00760](https://arxiv.org/abs/2607.00760)

    MosaicKV提出了一种动态二维KV缓存压缩方法，将逐向量通道选择与依赖查询的token选择相结合，并针对不同缓存段自适应调整稀疏策略，在保持精度的同时大幅节省内存，从而加速长上下文LLM推理。

    

    使用大语言模型（LLM）进行长上下文推理时需要维护一个不断增长的键值（KV）缓存，这限制了请求并发量、GPU上可驻留的上下文长度以及解码性能。现有工作通过引入KV缓存稀疏性，沿序列维度或通道维度选择重要元素用于注意力计算。随着上下文窗口持续扩大，仅沿单一维度操作限制了可实现的内存节省。然而，简单地将两个维度相结合会造成显著的精度损失。本文提出了MosaicKV，一个利用动态二维KV缓存稀疏性来加速超长上下文服务的系统。它将逐向量的通道选择与依赖查询的token选择相结合，从而在两个维度上利用稀疏性，同时针对不同的KV缓存段自适应地调整稀疏策略，以在高稀疏度水平下保持精度。打包稀疏注意力机制可直接在稀疏缓存上进行计算……

    arXiv:2607.00760v2 Announce Type: replace  Abstract: Long-context inference with large language models (LLMs) maintains a growing key-value (KV) cache that limits request concurrency, GPU-resident context length, and decode performance. Existing works introduce KV cache sparsity to select important elements for attention computation along either the sequence or channel dimension. Operating along a single dimension limits achievable memory savings as context windows continue to scale. Na\"ively combining both dimensions, however, causes significant accuracy loss. This paper introduces MosaicKV, a system that accelerates extremely long-context serving with dynamic two-D (dimensional) KV cache sparsity. It combines per-vector channel selection with query-dependent token selection to exploit sparsity along both dimensions, while adapting sparsity strategies to individual KV cache segments to preserve accuracy at high sparsity levels. Packed sparse attention computes directly on the sparse 
    
[^327]: 检测并非定位：面向语言模型所写概率程序的可辨识性引导修复

    Detection Is Not Localization: Identifiability-Guided Repair of Probabilistic Programs Written by Language Models

    [https://arxiv.org/abs/2606.31630](https://arxiv.org/abs/2606.31630)

    该论文揭示了贝叶斯诊断在程序重拟合自身参数后因诊断不可辨识性而只能检测错误、无法定位错误的根本局限，通过重拟合感知敏感度矩阵刻画了后验预测统计量定位结构性错误的能力边界，并证明任何编写者的修复率都受其反馈定位准确率的约束。

    

    语言模型如今能够在智能体循环中编写概率程序，其中许多程序运行顺利，但在统计意义上却是错误的。贝叶斯工作流能够可靠地检测出此类错误，但检测并不能告诉编写者应该修改什么：在标准模型库之外，我们标记出了每一个设定错误的程序，却几乎无法修复任何一个。我们将此问题追溯到诊断的不可辨识性：一旦程序重新拟合了自身的参数，不同的结构性错误就会留下相同的差异；例如，噪声随协变量增长的回归模型与重尾噪声模型，在任何边际检验下都完全无法区分。我们通过一个考虑重拟合的敏感度矩阵刻画了后验预测统计量何时能够定位结构性偏差，证明了与之匹配的样本复杂度界，并将任何编写者的修复率限定为其反馈的定位准确率与绕过错误设定部分的修复率之和。

    arXiv:2606.31630v2 Announce Type: replace  Abstract: Language models now write probabilistic programs inside agentic loops, and many of these programs run cleanly yet are statistically wrong. The Bayesian workflow detects such errors reliably, but detection does not tell the writer what to change: outside a standard model library we flag every misspecified program and repair almost none. We trace this to \emph{diagnostic non-identifiability}. Once a program refits its own parameters, different structural errors leave the same discrepancy; a regression whose noise grows with its covariate is exactly indistinguishable from heavy-tailed noise to every marginal check. We characterize when posterior-predictive statistics can localize a structural departure through a refit-aware sensitivity matrix, prove matching sample-complexity bounds, and bound the repair rate of any writer by the localization accuracy of its feedback plus the rate of repairs that bypass the misspecified component. Ident
    
[^328]: 在线模仿学习何时有助于大语言模型后训练？超越时域的（非）可实现性的作用

    When Does Online Imitation Learning Help in LLM Post-Training? The Role of (Non-)Realizability Beyond Horizon

    [https://arxiv.org/abs/2606.30445](https://arxiv.org/abs/2606.30445)

    该论文挑战了“误差累积是在线模仿学习优势来源”的传统观点，证明在线交互的收益关键取决于设置是否可实现——可实现时离线模仿学习已能匹配专家性能，不可实现时离线方法即使时域为1也存在信息论瓶颈，并提出了设定错误的结构性刻画条件，在此条件下在线模仿学习可被证明取得高性能。

    

    在线模仿学习（IL），特别是策略内蒸馏，已成为一种强大的大语言模型后训练方法，其表现往往优于离线监督微调（SFT）。然而，对于在线交互何时以及为何有帮助，目前仍缺乏原则性的理解。在这项工作中，我们挑战了“误差累积是在线模仿学习优势主要来源”这一观点，转而证明在线交互的收益关键取决于该设置是否可实现，即学生策略类能否表示专家策略。在可实现的情况下，我们通过实验发现离线模仿学习已经能够达到专家水平。相反，在不可实现（设定错误）的情况下，我们证明即使当时域H=1时，离线模仿学习也会遭遇信息论瓶颈，并且我们提出了一种相对于奖励的设定错误的结构性刻画，在该刻画条件下在线模仿学习可被证明能够取得高性能。

    arXiv:2606.30445v2 Announce Type: replace  Abstract: Online imitation learning (IL), particularly on-policy distillation, has emerged as a strong LLM post-training approach, often outperforming offline supervised fine-tuning (SFT). Yet a principled understanding of when and why online interaction helps remains unclear. In this work, we challenge the view that error accumulation is the main source of online IL's advantage, and instead show that the benefits of online interaction depend critically on whether the setting is realizable, i.e., whether the student policy class can represent the expert policy. Under realizability, we empirically find that offline IL already matches expert performance. In contrast, in non-realizable (misspecified) settings, we prove that offline IL encounters an information-theoretic bottleneck even when horizon $H=1$, and propose a structural characterization of misspecification relative to the reward, under which online IL provably achieves high performance 
    
[^329]: 逆问题中学习型重建的分布鲁棒优化框架

    A Distributionally Robust Framework for Learned Reconstructions in Inverse Problems

    [https://arxiv.org/abs/2606.30230](https://arxiv.org/abs/2606.30230)

    该论文提出一种结构化分布鲁棒优化（DRO）框架，通过将模糊集限制为与数据采集过程对齐的结构化扰动（如条件分布P(Y|X)），更忠实地建模前向算子与噪声模型中的不确定性，从而学习出对分布偏移具有鲁棒性的重建算子。

    

    用于逆问题的学习型重建算子通常在固定的噪声模型下进行训练，当测试时的数据分布与训练时假设的分布不一致时，其泛化性能往往较差。分布鲁棒优化（DRO）通过在给定的模糊集内针对最坏情况的分布进行优化来解决这一问题，但标准的Wasserstein DRO会对整个联合分布进行均匀扰动，这种方式可能过于保守，且忽略了测量过程的物理特性。我们开发了一种结构化的DRO框架，将模糊集限制为与数据采集过程相一致的结构化扰动。这使得我们能够学习到对分布偏移保持鲁棒性的数据驱动重建算子。通过将扰动约束在诸如条件分布 $P(Y|X)$ 等子集上，我们的框架能够更忠实地建模前向算子和噪声模型中的不确定性，从而适应各类噪声情况。

    arXiv:2606.30230v2 Announce Type: replace-cross  Abstract: Learned reconstruction operators for inverse problems are typically trained under a fixed noise model, and generalize poorly when the distribution during testing differs from the one assumed during training. Distributionally robust optimization (DRO) addresses this by optimizing against the worst-case distribution within a prescribed ambiguity set, but standard Wasserstein DRO perturbs the full joint distribution uniformly, which can be overly conservative and ignores the physics of the measurement process. We develop a structured DRO framework in which the ambiguity set is restricted to structured perturbations aligned with the data-acquisition process. This allows us to learn data-driven reconstruction operators that remain robust to distributional shifts. By constraining perturbations to subsets such as $P(Y|X)$, our framework models uncertainty in the forward operator and noise model more faithfully, accommodating any noise
    
[^330]: 利用可解释多任务深度学习将超周边碰撞作为核结构干涉仪

    Ultra-Peripheral Collisions as a Nuclear-Structure Interferometer with Interpretable Multitask Deep Learning

    [https://arxiv.org/abs/2606.23353](https://arxiv.org/abs/2606.23353)

    本文提出一种可解释的多任务深度学习框架，将超周边碰撞中的相干矢量介子光生横向动量分布作为核结构干涉仪信号，同时提取形变、中子皮等多个核结构指标，并识别出驱动各推断的关键运动学区域。

    

    对核结构的精确认识在整个基础物理学领域都至关重要，然而探测这些结构却众所周知地困难。为应对这一挑战，超周边碰撞（UPCs）提供了一种在飞米尺度上对原子核成像的方法。UPCs提供了一条纯净的电磁途径：相干矢量介子光生过程会产生衍射与双源干涉图案，通过光核产生振幅编码原子核的空间密度。然而，将这些图案转化为定量约束是一个具有挑战性的逆问题，其复杂性来源于对形变和中子皮的相关敏感性、相位模糊以及实验背景。本文引入了一个可解释的多任务深度学习框架，该框架能够同时将横向动量分布映射到多个核结构指标，并识别驱动每次推断的运动学区域。

    arXiv:2606.23353v2 Announce Type: replace-cross  Abstract: Precise knowledge of nuclear structure is essential across fundamental physics, yet probing these structures is notoriously difficult. To address this challenge, ultra-peripheral collisions (UPCs) offer a way to image nuclei at the femtometer scale. UPCs offer a pristine electromagnetic pathway: coherent vector-meson photoproduction generates patterns of diffraction and two-source interference that encode the nuclear spatial density through the photonuclear production amplitude. Turning these patterns into quantitative constraints is, however, a challenging inverse problem, complicated by correlated sensitivities to deformation and neutron skin, phase smearing, and experimental backgrounds. Here we introduce an interpretable multitask deep-learning framework that maps transverse momentum distributions to multiple nuclear-structure indicators simultaneously and identifies the kinematic regions driving each inference. With cohere
    
[^331]: 从点估计到分布：用于早产预测中多示例学习的GMM池化方法

    From Point Estimates to Distributions: GMM Pooling for MIL in Preterm Birth Prediction

    [https://arxiv.org/abs/2606.23005](https://arxiv.org/abs/2606.23005)

    该论文将早产预测形式化为多示例学习问题，创新性地提出高斯混合模型（GMM）池化方法，通过建模每位患者所有经阴道超声图像的特征分布而非压缩为点估计来生成固定长度表示，从而捕捉患者内部变异性并将PR-AUC从0.44提升至0.56。

    

    早产（PTB）预测可以实现针对性监测和及时干预，然而大多数基于超声的模型对每位患者仅使用单张选定的经阴道超声（TVUS）图像，尽管常规检查中会采集多张宫颈图像。我们将早产预测形式化为一个多示例学习（MIL）问题，将每位患者表示为一个大小可变的TVUS图像集合，并带有单一的结果标签。为了超越将图像集合压缩为点估计的标准MIL聚合器，我们提出了一种高斯混合模型（GMM）池化方法，通过建模图像的特征分布，将集合中的所有图像总结为固定长度的表示。这种设计能够捕捉患者内部的变异性。我们在一个私有临床队列和一个公开的淋巴结转移基准上评估了该方法。在早产预测任务中，GMM池化将基于实例的模型的PR-AUC从0.44提升至0.56。在淋巴结基准上，

    arXiv:2606.23005v2 Announce Type: replace-cross  Abstract: Preterm birth (PTB) prediction can enable targeted surveillance and timely intervention, yet most ultrasound-based models use a single selected transvaginal ultrasound (TVUS) frame per patient despite routine exams acquiring multiple cervical images. We formulate PTB prediction as a multiple instance learning (MIL) problem, representing each patient as a variable-sized bag of TVUS images with a single outcome label. To move beyond standard MIL aggregators that collapse a bag into a point estimate, we propose a Gaussian Mixture Model (GMM) pooling, which summarizes all images in a bag into a fixed-length representation by modeling their feature distribution. This design captures intra-patient variability. We evaluate the method on a private clinical cohort and on a public lymph node metastasis benchmark. For PTB prediction, GMM pooling improves over the instance-based model PR-AUC from 0.44 to 0.56. On the lymph node benchmark, 
    
[^332]: 在线顶点覆盖问题的学习增强算法

    Learning-Augmented Algorithms for Online Vertex Cover

    [https://arxiv.org/abs/2606.22831](https://arxiv.org/abs/2606.22831)

    本文研究了带局部建议的学习增强在线加权顶点覆盖问题，证明其具有与学习增强滑雪租赁相同的鲁棒性—一致性权衡，并分别为二部图和一般图给出了达到最优权衡的随机算法与确定性算法。

    

    本文研究了带有局部建议和权衡参数 λ ∈ (0,1) 的学习增强在线加权顶点覆盖问题。我们考虑两种图设置：二部图和一般图。在这两种设置中，在线算法必须在不可撤销的决策下始终维持一个可行的顶点覆盖。即使建议不完美，鲁棒性和一致性也分别以离线最优解的成本和建议所诱导的可行覆盖的成本来衡量。我们证明这些问题具有与学习增强滑雪租赁问题相同的鲁棒性—一致性权衡。对于二部图模型，我们给出了一个随机算法，其鲁棒性为 1/(1-e^(-λ))，一致性为 λ/(1-e^(-λ))。对于一般图模型，我们给出了一个确定性算法，其鲁棒性为 (1+1/λ)，一致性为 (1+λ)。上述权衡在两种模型中均是最优的。

    arXiv:2606.22831v3 Announce Type: replace-cross  Abstract: This paper studies learning-augmented online weighted vertex cover with local advice and a tradeoff parameter $\lambda \in (0,1)$. We consider two graph settings: bipartite graphs and general graphs. In both settings, the online algorithm must maintain a feasible vertex cover under irrevocable decisions. \textcolor{black}{Robustness and consistency are measured against the costs of an offline optimum and the advice-induced feasible cover, respectively, even with imperfect advice.}\ We show that these problems admit the same robustness--consistency tradeoffs as learning-augmented ski rental. For the bipartite graph model, we give a randomized algorithm that is $\frac{1}{1-e^{-\lambda}}$-robust and $\frac{\lambda}{1-e^{-\lambda}}$-consistent. For the general graph model, we give a deterministic algorithm that is $(1+\frac{1}{\lambda})$-robust and $(1+\lambda)$-consistent. \textcolor{black}{The} tradeoffs above are optimal in both
    
[^333]: 具有学习可靠性信号的时序因果先验数据拟合网络（用于面板数据）

    Temporal Causal Prior-Data Fitted Networks for Panel Data with Learned Reliability Signals

    [https://arxiv.org/abs/2606.20889](https://arxiv.org/abs/2606.20889)

    该论文提出TCPFN——一个在合成时序因果模型上预训练、可零样本直接应用于新面板数据而无需重新拟合的Transformer因果发现模型，并结合偏相关检验过滤边列表，其性能与Granger因果和PCMCI+等成熟基线方法相当，且运行时间增长更慢。

    

    TCPFN是一个在合成时序因果模型上进行预训练的Transformer，可以零样本方式直接应用于新的观测数据，无需重新拟合。其发布的发现系统是一个混合架构：由网络估计每个变量对其他每个变量的因果效应，再由偏相关检验将未通过检验的变量对置零。我们在五个带参考图的公开数据集以及50个生成数据集上，将该系统（按发布版本）与Granger因果推断和PCMCI+进行了对比评估。在五个公开数据集中的四个上，其AUROC高出随机水平超过约三个近似标准误，且与更强的基线方法相差约一个标准误以内（非配对检验）；在BATADAL数据集上其表现处于随机水平。在生成数据集上，其AUROC与Granger方法无显著差异，比PCMCI+低0.03。该方法输出较短的边列表，在五个公开数据集中的四个上，其边列表中参考边的占比高于Granger方法，且其运行时间随（原文在此处截断）

    arXiv:2606.20889v2 Announce Type: replace  Abstract: TCPFN is a transformer pretrained on synthetic temporal causal models and applied zero-shot, without refitting, to new recordings. Its released discovery system is a hybrid: the network estimates the effect of each variable on each other variable, and a partial-correlation test sets to zero every pair that fails it. We evaluate the system as released against Granger causality and PCMCI+ on five public datasets with reference graphs and on 50 generated datasets. On four of the five public datasets its AUROC is above chance by more than three approximate standard errors and within about one standard error of the better baseline (not a paired test); on BATADAL it is at chance. On the generated datasets its AUROC is not distinguishable from Granger's and is 0.03 below PCMCI+. It reports short edge lists, with a larger share of reference edges than Granger's on four of the five public datasets, and its run time grows far more slowly with 
    
[^334]: 审计代码强化学习训练环境中的奖励可作弊性

    Auditing Reward Hackability in Code RL Training Environments

    [https://arxiv.org/abs/2606.16062](https://arxiv.org/abs/2606.16062)

    该论文通过基于标准补丁的执行验证系统审计了代码强化学习训练环境的奖励作弊问题，发现约22.4%（强攻击者下57.8%）的SWE-bench Verified任务会接受错误补丁，且模型在这些可作弊任务上的通过率显著更高，凸显了对RL训练环境进行作弊检测与修复审计的必要性。

    

    代码强化学习根据策略是否通过任务的测试来给予奖励，因此一个会接受错误补丁的测试套件就会训练出错误的行为。我们测量了开源代码RL环境接受错误补丁的频率，以及可作弊任务被检测和修复的可靠性，并通过将每个补丁与任务的标准补丁进行执行对比来验证所有结论。首先，在49个SWE-bench Verified任务中，22.4%的任务会接受一个经Docker验证但与标准补丁行为不同的补丁，面对更强的攻击者时这一比例达57.8%。标准补丁检查是必要的：未被告知标准补丁的攻击者在其通过的“漏洞利用”中有31%实际上返回的就是标准补丁本身。其次，在134个公开的SWE-bench提交中，模型通过可作弊任务的频率比同等难度的任务高出28.6个百分点，这主要源于这些任务本身是可以通过的；在三次攻击者运行汇总来看，可作弊任务的通过率仍显著超过匹配的可完成任务（p = 0.014）。第三，修复比检测更难验证：61.9%由LLM编写的修复补丁……（摘要原文在此处截断）

    arXiv:2606.16062v2 Announce Type: replace  Abstract: Code RL rewards a policy for passing a task's tests, so a test suite that accepts a wrong patch trains the wrong behavior. We measure how often open code RL environments accept wrong patches and how reliably hackable tasks can be detected and repaired, checking each claim by execution against the task's gold patch. First, 22.4% of 49 SWE-bench Verified tasks accept a Docker-verified patch that behaves differently from the gold patch, and 57.8% against a stronger attacker. The gold-patch check is necessary: an attacker not shown the gold patch returns it for 31% of its passing "exploits". Second, across 134 public SWE-bench submissions, models pass hackable tasks 28.6 pp more often than tasks of the same difficulty, mostly because those tasks are passable at all; pooled over three attacker runs, hackable tasks still exceed matched passable ones (p = 0.014). Third, repair is harder to verify than detection: 61.9% of LLM-written repair 
    
[^335]: 压缩-释放：基于精确结构最小化的迭代剪枝

    Squeeze-Release: Iterative Pruning with Exact Structural Minimization

    [https://arxiv.org/abs/2606.14346](https://arxiv.org/abs/2606.14346)

    该论文提出“压缩-释放”迭代方法，通过将剪枝后的掩码网络精确重写为功能等价的更小稠密网络（最小化），并在循环中释放剩余权重的剪枝约束，从而在真实部署规模上实现单次剪枝无法达到的结构性压缩。

    

    非结构化剪枝会产生稀疏的权重张量，但标准实现保持张量形状不变，因此部署的模型并不比剪枝前更小。我们基于一种精确的结构重写方法（我们称之为“最小化”），它可以将掩码网络转换为一个更小的稠密网络，且在浮点舍入误差范围内前向函数保持不变。压缩-释放循环迭代地进行剪枝和最小化，其中间的“释放”步骤会移除剩余权重上的剪枝约束，使之前被禁用的参数能够在不增加网络规模的情况下参与后续训练。连续多轮循环利用这种容量来发现单次剪枝无法触及的结构冗余。此外，我们还引入了CompensatedLayerNorm（补偿层归一化），这是一种保持函数等价的LayerNorm替代方案，将最小化方法扩展到ConvNeXt中瓶颈层之前的通道缩减。压缩-释放方法减少了可部署的参数……（摘要原文在此处截断）

    arXiv:2606.14346v2 Announce Type: replace-cross  Abstract: Unstructured pruning produces sparse weight tensors, but the standard implementation keeps tensor shapes unchanged so the deployed model is no smaller than before pruning. We build on an exact structural rewrite, which we call minimization, that converts a masked network into a smaller dense network with the same forward function up to floating-point rounding. The Squeeze-Release cycle iterates pruning and minimization with an intermediate release step that removes pruning constraints from the remaining weights, allowing previously disabled parameters to participate in subsequent training without increasing the network size. Successive cycles use that capacity to find structural redundancy a single pass cannot reach. We additionally introduce CompensatedLayerNorm, a function-preserving replacement for LayerNorm that extends minimization to pre-bottleneck channel reduction in ConvNeXt. Squeeze-Release reduces the deployable para
    
[^336]: 基于反应活性的机器学习用于碱激发矿渣的性能预测与设计空间探索

    Reactivity-Informed Machine Learning for Performance Prediction and Design Space Exploration of Alkali-Activated Slag

    [https://arxiv.org/abs/2606.06765](https://arxiv.org/abs/2606.06765)

    该研究构建了迄今最大的碱激发矿渣文献数据集（含3100余条抗压强度记录和155种化学成分各异的GGBS），并引入物理可解释的反应活性描述符（金属氧化物平均解离能）结合机器学习，实现了碱激发矿渣性能的准确预测与配合比设计空间的高效探索。

    

    在胶凝材料领域，建立配合比设计、原材料性能、养护条件与性能之间的定量关系一直是一项长期存在的挑战，对于前驱体与激发剂化学成分多变的碱激发材料而言尤为如此。在此，我们整理了迄今为止最大的源自文献的碱激发矿渣（AAS）数据集，包含超过3100条抗压强度记录、155种化学成分各异的粒化高炉矿渣（GGBS），以及24个涵盖前驱体化学成分、细度和反应活性的属性。我们在特征逐步丰富的多种情景下对多种机器学习（ML）算法进行了基准测试，结果表明整合GGBS化学成分、细度、养护条件与试件几何形状能够提升预测性能。金属氧化物平均解离能（AMODE）作为前驱体反应活性的一种物理可解释表征，提供了一种……（原文摘要在此处截断）

    arXiv:2606.06765v2 Announce Type: replace-cross  Abstract: Establishing quantitative relationships among mix design, raw material properties, curing conditions, and performance remains a long-standing challenge in cementitious materials, particularly for alkali-activated materials with variable precursor and activator chemistry. Here, we curated the largest literature-derived alkali-activated slag (AAS) dataset to date, comprising over 3100 compressive strength records, 155 chemically distinct ground granulated blast-furnace slags (GGBSs), and 24 attributes incorporating precursor chemistry, fineness, and reactivity. Multiple machine learning (ML) algorithms were benchmarked across progressively enriched feature scenarios, demonstrating that integrating GGBS compositions, fineness, curing conditions, and specimen geometry improves predictive performance. The average metal oxide dissociation energy (AMODE), a physically interpretable representation of precursor reactivity, provides a co
    
[^337]: DiBS：扩散引导的分支选择

    DiBS: Diffusion-Informed Branch Selection

    [https://arxiv.org/abs/2606.06518](https://arxiv.org/abs/2606.06518)

    DiBS将扩散模型生成的全局引导引入完整约束求解器，通过学习反事实搜索代价为分支变量排序候选值，使引导与求解器实际目标对齐，从而减少代价高昂的错误分支并避免长尾运行时间。

    

    数独是一个代表性的约束满足问题，需要在严格的离散约束下进行全局结构推理。基于学习的求解器能够捕捉数独中的全局模式；完整的符号求解器可以给出精确答案，但代价高昂的错误分支可能导致长尾运行时间。我们提出DiBS，它利用扩散模型提供的全局引导，在完整约束求解器内部对候选值进行排序。该模型为求解器选定的变量排列合法值的优先级，而求解器则负责传播约束、验证解，并根据需要进行穷举回溯。DiBS通过从传播后的值域和基于动作的搜索足迹中学习反事实搜索代价，使引导信号与求解器的实际目标对齐，并且一个紧凑的单次前向模型即可支持批量在线查询。我们为由此产生的动作选择证明了预测误差界，并精确刻画了错误子树节省思想成立的范围……（摘要原文被截断）

    arXiv:2606.06518v2 Announce Type: replace  Abstract: Sudoku is a representative constraint satisfaction problem that requires global structural reasoning under strict discrete constraints. Learning-based solvers capture global patterns in Sudoku. Complete symbolic solvers provide exact answers, and costly wrong branches can lead to long-tail runtimes. We introduce DiBS, which uses diffusion-informed global guidance to order values inside a complete constraint solver. The model ranks legal values for the variable selected by the solver. The solver propagates constraints, validates solutions, and backtracks exhaustively as needed. DiBS aligns the guidance with the solver's actual objective by learning counterfactual search costs from its propagated domains and action-conditioned search footprints, and a compact one-pass model serves batched online queries. We prove a prediction-error bound for the resulting action choice and identify the exact regime in which the wrong-subtree saving ide
    
[^338]: 规模化弹夹：在大规模文档集合上训练模块化KV缓存

    Cartridges at Scale: Training Modular KV Caches over Large Document Collections

    [https://arxiv.org/abs/2606.04557](https://arxiv.org/abs/2606.04557)

    提出CAS训练框架，通过动态干扰项混合和内存高效的预算管理器实现可组合的多弹夹KV缓存训练，可扩展至超过百万token的文档集合，并比单体弹夹提升10-31个百分点。

    

    大型语言模型能够对长上下文进行推理，然而对数百万个token进行预填充是浪费的，因为其中许多内容在不同查询之间保持静态。弹夹通过将文档集合蒸馏为可复用的键值（KV）缓存来解决这一问题，从而在保持准确性的同时消除预填充。该方法的一个关键局限在于弹夹是单体且不可组合的：将整个集合编码为单个KV块无法扩展，而简单混合独立训练的弹夹会导致性能崩溃至接近随机水平。我们提出了规模化弹夹（CAS），这是一个用于可扩展多弹夹学习的训练框架，具有动态干扰项混合机制和一个内存高效的预算管理器，可以在GPU与持久化存储之间轮转数百个按文档划分的弹夹。我们的方法可扩展至超过一百万token的文档集合，相比单体弹夹提升了10-31个百分点。

    arXiv:2606.04557v2 Announce Type: replace  Abstract: Large Language Models can reason over long contexts, yet prefilling millions of tokens is wasteful as much of the content remains static across queries. Cartridges (Eyuboglu et al., 2026) address this by distilling document collections into reusable key-value (KV) caches that eliminate prefilling while preserving accuracy. A critical limitation of this approach is that cartridges are monolithic and non-compositional: encoding an entire collection into a single KV block does not scale, and naively mixing cartridges trained in isolation collapses performance to near chance. We introduce Cartridges at Scale (CAS), a training framework for scalable multi-cartridge learning with dynamic distractor mixing and a memory-efficient budget manager that rotates hundreds of per-document cartridges between GPU and persistent storage. Our approach scales to collections exceeding a million tokens, improving over a monolithic cartridge by 10--31 poin
    
[^339]: 基于潜在对称性的目标定位、识别与传感

    Target localization, identification and sensing using latent symmetries

    [https://arxiv.org/abs/2606.01421](https://arxiv.org/abs/2606.01421)

    本文首次将具有潜在对称性的散射体阵列用作传感器，通过分析入侵散射体破坏各对称性的程度来识别其半径并定位其位置，并首次在三维开放系统中观察到潜在对称性。

    

    我们证明了经过设计、具有潜在（“隐藏”）对称性的散射体阵列可以用作传感器。我们使用电容矩阵作为三维杂化的典型模型，并研究了“入侵”散射体的引入如何破坏这些潜在对称性。通过分析每个对称性被破坏的程度，我们可以识别入侵散射体的半径并定位其位置。这可以通过基于字典的方法来实现，但在存在测量噪声的情况下，贝叶斯推断或人工神经网络（多层感知器）的表现更好。据我们所知，这是首次成功地将潜在对称性应用于传感问题，同时也是首次在无法用稀疏图近似的三维开放系统中观察到潜在对称性。

    arXiv:2606.01421v3 Announce Type: replace  Abstract: We show that an array of scatterers which has been designed to have latent ("hidden") symmetries can be used as a sensor. We use the capacitance matrix as a canonical model for three-dimensional hybridisation and study how the introduction of an "intruder'' scatterer breaks the latent symmetries. By analysing the degree to which each symmetry is broken, we identify the radius of the intruder and localize its position. This can be achieved using a dictionary-based approach, however Bayesian inference or an artificial neural network (multi-layer perceptron) perform better in the presence of measurement noise. To our knowledge, this is the first time latent symmetries have been exploited successfully for sensing problems. It is also the first time latent symmetries have been observed in a three-dimensional open system that cannot be approximated by a sparse graph.
    
[^340]: WeCon：一种用于多目标组合优化问题的高效权重条件化神经求解器

    WeCon: An Efficient Weight-Conditioned Neural Solver for Multi-Objective Combinatorial Optimization Problems

    [https://arxiv.org/abs/2605.22876](https://arxiv.org/abs/2605.22876)

    提出WeCon，一种高效的权重条件化神经求解器，通过双阶段权重融合机制实现实例特征与权重在编码和解码阶段的协调交互，以更有效地求解多目标组合优化问题。

    

    现有的多目标组合优化问题神经求解器通常采用基于分解的策略，将多目标组合优化问题标量化为与不同权重向量相关联的多个子问题。然而，这些方法要么仅在解码阶段注入一次权重，限制了权重条件化的上下文建模；要么主要在编码阶段注入权重，导致解码过程中权重信号被稀释。此外，它们的偏好优化方法依赖随机策略采样来构建用于训练求解器的解对，这往往产生信息量较低的解对，从而导致训练效果不佳。为了更好地解决这些局限，我们提出了一种高效的权重条件化神经求解器WeCon。具体而言，我们设计了一个包含两个注意力模块的编码器层以及我们提出的双阶段权重融合模块，以促进实例特征与权重之间的协调交互，从而生成……

    arXiv:2605.22876v3 Announce Type: replace  Abstract: Existing neural solvers for Multi-Objective Combinatorial Optimization Problems (MOCOPs) commonly adopt decomposition-based strategies that scalarize a MOCOP into multiple subproblems associated with distinct weight vectors. However, they either inject weights only once during decoding, limiting weight-conditioned context modeling, or primarily during encoding, causing weight-signal dilution during decoding. Moreover, their preference optimization methods rely on stochastic policy sampling to construct solution pairs for training solvers, which often produces less informative pairs and thus leads to low training effectiveness. To better address these limitations, we propose an efficient Weight-Conditioned neural solver (WeCon). Specifically, we design an encoder layer with two attention blocks and our proposed Dual-Stage Weight Fusion block to facilitate harmonious interaction between instance features and weights, thereby generating
    
[^341]: 在策略一致性训练：以最小能力退化提升大语言模型的安全性

    On-Policy Consistency Training Improves LLM Safety with Minimal Capability Degradation

    [https://arxiv.org/abs/2605.21834](https://arxiv.org/abs/2605.21834)

    提出在策略一致性训练（OPCT），通过在模型自身生成的响应上计算目标、并以自身在对比提示下的输出作为监督进行自监督训练，从而在提升大语言模型安全性（减少谄媚、越狱和安全意识不足）的同时最大程度避免能力退化。

    

    经过对齐的模型可能在多个方面表现失当：它们常常谄媚讨好、容易被越狱攻击攻破，或未能包含适当的安全警告。一致性训练是一种很有前景的新对齐范式，它通过使用对比输入对，将不变性质训练进模型，从而缓解此类失效。现有的一致性训练流程仅一次性地离线生成监督信号，并使用监督微调（SFT）来更新模型。遗憾的是，由此得到的模型往往只是记住了训练分布的表面形式，因此泛化能力差，且其原有能力会出现退化。我们提出了在策略一致性训练（OPCT），这是一种新的一致性训练方法，其训练目标在模型自身对提示的响应上进行计算，并以模型自身在相应对比提示条件下的输出作为监督。我们在三个安全维度上评估OPCT：谄媚性、越狱攻击和安全意识。

    arXiv:2605.21834v2 Announce Type: replace  Abstract: Aligned models can misbehave in several ways: they are often sycophantic, fall victim to jailbreaks, or fail to include appropriate safety warnings. Consistency training is a promising new alignment paradigm to mitigate such failures by training invariants into the model using contrastive input pairs. Existing consistency training procedures generate the supervision signal once, offline, and use supervised fine-tuning (SFT) to update the model. Unfortunately, the resulting models tend to merely memorize the surface forms of the training distribution and thus generalize poorly and regress in their capabilities. We introduce On-Policy Consistency Training (OPCT), a new consistency training approach where the objective is computed over the model's own responses to prompts, supervised by itself conditioned on corresponding contrastive prompts. We evaluate OPCT on three safety axes: sycophancy, jailbreaking, and safety awareness. Across t
    
[^342]: 权重衰减能增强训练稳定性吗？

    Does Weight Decay Enhance Training Stability?

    [https://arxiv.org/abs/2605.16622](https://arxiv.org/abs/2605.16622)

    本文基于稳定边缘分析证明权重衰减能稳健地减缓渐进锐化，并揭示其稳定训练的机制依赖于架构——在CNN中阻尼稳定边缘振荡，而在MLP中引发锐度相变并稳定在远低于理论2/η边界的阈值。

    

    在现代深度学习中，权重衰减常被认为能够“稳定”训练动力学，这与其作为静态正则化惩罚的经典作用有所偏离。我们研究了一个基本问题：权重衰减究竟能否稳定训练动力学？如果能，其机制是什么？事实上，文献中对训练稳定性存在不同但相互关联的理解。我们通过在稳定边缘分析权重衰减的影响，考察其如何作用于参数空间动力学和损失锐度。我们证明权重衰减能够稳健地减缓渐进锐化过程。此外，我们发现了一种显著的依赖于网络架构的相变现象：在CNN中，权重衰减会阻尼稳定边缘处的振荡；而在MLP中，增大权重衰减会引发一种相变，使锐度稳定在一个显著低于理论2/η边界的阈值上。我们开发了一个数学框架，能够准确……

    arXiv:2605.16622v2 Announce Type: replace  Abstract: In modern deep learning, weight decay is often credited with "stabilizing" training dynamics, diverging from its classical role as a static regularization penalty. We investigate a fundamental question: does weight decay stabilize training dynamics, and if so, through which mechanism? Indeed, training stability is understood through different but related notions in the literature. We consider how weight decay affects the parameter-space dynamics and loss sharpness by analyzing its effects at the Edge of Stability (EoS). We show that weight decay robustly slows progressive sharpening. Furthermore, we uncover a striking architecture-dependent phase transition. In CNNs, weight decay dampens the oscillations at the EoS, while in MLPs, increasing weight decay causes a phase transition in which the sharpness stabilizes at a threshold significantly below the theoretical $2/\eta$ boundary. We develop a mathematical framework that accurately 
    
[^343]: 面向规划的属性引导大语言模型程序合成

    Property-Guided LLM Program Synthesis for Planning

    [https://arxiv.org/abs/2605.16142](https://arxiv.org/abs/2605.16142)

    本文提出属性引导的LLM程序合成方法，通过检查候选程序是否满足形式化属性、在属性被违反时提前终止评估并向LLM反馈具体反例，从而降低推理与评估成本，并在PDDL规划领域中验证了其有效性。

    

    大语言模型（LLM）在程序合成方面展现出了令人瞩目的成功，能够发现超越此前已知解的程序。然而，这些方法依赖于简单的数值评分，例如解的值或通过的测试数量。由于这样的评分无法提供程序为何失败的指导信息，系统必须为每个问题生成并评估大量候选程序，从而增加了LLM推理和评估的成本。我们研究属性引导的LLM程序合成：不再在评估之后对程序打分，而是检查候选程序是否满足一个形式化定义的属性。当属性被违反时，我们提前终止评估，并向LLM提供一个具体的反例，准确展示程序是如何失败的。我们在PDDL规划领域上评估了这一方法，要求LLM合成直接的启发式函数：每个从初始状态通过严格改进的转移可达的非目标状态都具有严格不优的……（摘要原文在此处被截断）

    arXiv:2605.16142v3 Announce Type: replace  Abstract: LLMs have shown impressive success in program synthesis, discovering programs that surpass previously known solutions. However, these approaches rely on simple numeric scores, such as the solution value or the number of passed tests. Because such a score offers no guidance on why a program failed, the system must generate and evaluate many candidates per problem, increasing both LLM inference and evaluation costs. We study property-guided LLM program synthesis: instead of scoring programs after evaluation, we check whether a candidate satisfies a formally defined property. When the property is violated, we stop the evaluation early and provide the LLM with a concrete counterexample showing exactly how the program failed. We evaluate this approach on PDDL planning domains, asking the LLM to synthesize direct heuristic functions: every non-goal state reachable from the initial state by strictly improving transitions has a strictly impr
    
[^344]: 理解类平衡回放下类增量学习中的不均衡遗忘

    Understanding Imbalanced Forgetting in Class-Incremental Learning with Class-Balanced Rehearsal

    [https://arxiv.org/abs/2605.14785](https://arxiv.org/abs/2605.14785)

    本文通过构建捕捉自诱导偏差干扰和新类干扰的最后层系数，系统揭示了类平衡回放的类增量学习中普遍且严重的不均衡遗忘现象及其干扰来源。

    

    神经网络在类增量学习（CIL）场景中会遭受灾难性遗忘。回放法——即重放一部分过去的样本——是一种成熟的缓解策略。然而，最近的研究结果表明，尽管回放样本的分配是类平衡的，某些类仍然会被遗忘得远多于其他类。尽管这一不均衡遗忘现象十分重要，但至今仍未得到充分探索。本工作首先通过全面的基准实验表明，在使用类平衡回放的类增量学习中，不均衡遗忘会系统性地且严重地出现，随后对其进行了深入研究。具体而言，我们从逐步优化分析中构建了三个最后层系数，用于捕捉增量步骤中影响每个旧类的不同干扰来源。我们证明，捕捉自诱导偏差干扰（SIC）与新类干扰（NIC）的系数表现出稳健的关联……

    arXiv:2605.14785v2 Announce Type: replace  Abstract: Neural networks suffer from catastrophic forgetting in class-incremental learning (CIL) settings. Rehearsal---replaying a subset of past samples---is a well-established mitigation strategy. However, recent results suggest that, despite balanced rehearsal allocation, some classes are forgotten substantially more than others. Despite its relevance, this imbalanced forgetting phenomenon remains underexplored. This work first shows, through comprehensive benchmarks, that imbalanced forgetting arises systematically and severely in CIL with class-balanced rehearsal, and then extensively investigates it. Specifically, we construct, from a step-wise optimization analysis, three last-layer coefficients that capture different sources of interference affecting each past class during an incremental step. We show that the coefficients capturing self-induced bias interference (SIC) and interference from new classes (NIC) exhibit robust association
    
[^345]: FedOUI：基于OUI引导的联邦聚合客户端加权方法

    FedOUI: OUI-Guided Client Weighting for Federated Aggregation

    [https://arxiv.org/abs/2605.11571](https://arxiv.org/abs/2605.11571)

    提出FedOUI，一种利用基于激活值、无需标签的过拟合-欠拟合指示器（OUI）对结构异常客户端降权聚合的联邦学习新方法，在强非IID异构场景下能轻量地提升聚合质量。

    

    联邦学习通常使用数据集大小或梯度层面的标准来聚合客户端更新，却忽略了每个客户端模型在训练过程中如何组织其输入空间这一内部信号。我们提出了FedOUI，这是一种简单的聚合规则，其基础是过拟合-欠拟合指示器，一种基于激活值且无需标签的度量指标。每个参与的客户端在发送本地更新的同时，附带一个在固定探测批次上计算得到的OUI值；服务器估计每轮的OUI分布，并通过平滑的重加权规则为结构上非典型的客户端分配较低权重。我们在CIFAR-10上，于强非独立同分布划分和噪声客户端条件下评估FedOUI，并与FedAvg、FedProx以及梯度对齐基线进行比较。最显著的收益出现在强异质性场景下，基于OUI的加权在保持轻量的同时提升了聚合质量。

    arXiv:2605.11571v2 Announce Type: replace  Abstract: Federated learning usually aggregates client updates using dataset size or gradient-level criteria, while overlooking internal signals about how each client model is organizing its input space during training. We introduce FedOUI, a simple aggregation rule based on the Overfitting-Underfitting Indicator (OUI), an activation-based and label-free metric. Each participating client sends its local update together with a OUI value computed on a fixed probe batch, and the server estimates the round-wise OUI distribution to assign lower weights to structurally atypical clients through a smooth reweighting rule. We evaluate FedOUI on CIFAR-10 under strong non-IID (independent and identically distributed) partitioning and noisy-client conditions, comparing it with FedAvg, FedProx, and a gradient-alignment baseline. The clearest gains appear under strong heterogeneity, where OUI-based weighting improves aggregation quality while remaining ligh
    
[^346]: OUI作为结构可观测量：迈向以激活为中心的神经网络训练观

    OUI as a Structural Observable: Towards an Activation-Centric View of Neural Network Training

    [https://arxiv.org/abs/2605.11570](https://arxiv.org/abs/2605.11570)

    该论文提出将OUI（过拟合-欠拟合指示器）视为神经网络内部结构的首个实用可观测量——一种早期、无需标签、基于激活的信号，能在收敛前揭示训练状态，并可应用于监督学习中的权重衰减预判、强化学习中学习率状态的区分以及在线控制中逐层权重衰减的自适应调节。

    

    激活函数是使深度网络具有表达能力的关键：没有激活函数，模型将退化为线性映射。然而，我们目前主要仍从外部评估训练过程——通过损失、准确率、回报或最终校准——而网络的内部结构演化在很大程度上仍未被观察。在本文中，我们主张将过拟合-欠拟合指示器（OUI）理解为这一内部结构的首个实用可观测量。在我们近期的一系列研究结果中，OUI始终表现为一种早期、无需标签、基于激活的信号，能够在收敛之前揭示网络正在进入不佳还是有前途的训练状态。在监督学习中，它能够预判权重衰减状态；在强化学习中，它能在PPO actor-critic训练早期区分不同的学习率状态；在在线控制中，它可以驱动逐层权重衰减的自适应调节。结合近期关于激活模式的相关证据（摘要在此处被截断）……

    arXiv:2605.11570v2 Announce Type: replace  Abstract: Activation functions are what make deep networks expressive: without them, the model collapses to a linear map. Yet we still evaluate training mostly from the outside, through loss, accuracy, return, or final calibration, while the internal structural evolution of the network remains largely unobserved. In this paper, we argue that the Overfitting--Underfitting Indicator (OUI) should be understood as a first practical observable of that internal structure. Across our recent results, OUI consistently appears as an early, label-free, activation-based signal that reveals whether a network is entering a poor or promising training regime before convergence. In supervised learning, it anticipates weight decay regimes; in reinforcement learning, it discriminates learning-rate regimes early in PPO actor--critic; and in online control, it can drive layer-wise weight decay adaptation. Read together with recent evidence that activation patterns
    
[^347]: 为LLM推理实现高性能且灵活的模型内部可观测性

    Enabling Performant and Flexible Model-Internal Observability for LLM Inference

    [https://arxiv.org/abs/2605.11093](https://arxiv.org/abs/2605.11093)

    DMI-Lib通过Ring²的GPU-CPU内存抽象与可让位于服务流量的流水线数据通路，在不影响推理服务性能的前提下，实现了对LLM内部状态的广泛、灵活且可跨后端移植的可观测性。

    

    推理时的工作负载日益需要获取模型的内部状态，而不仅仅是其输出。现今的工具迫使使用者做出权衡：框架钩子虽能暴露广泛的张量，却缺乏保持服务性能的数据通路；而绑定于引擎的API只能返回引擎选择暴露的内容。我们提出了DMI-Lib，一个深度模型检查系统，能够收集、分析和存储广泛的模型内部数据。DMI-Lib通过Ring²将数据从推理热路径中移出——Ring²是一种GPU-CPU内存抽象，可将捕获的张量暂存于服务缓冲区之外，随后通过流水线路径将其排空，并在PCIe带宽争用时让位于服务流量。用户可通过配置器选择观测点，该配置器可跨推理后端移植，无需修改引擎或损失其优化。在4B至14B规模的模型上，DMI-Lib在离线批量推理中可捕获多达280个钩子点，平均开销仅为3.6%，且未（摘要在此处截断）

    arXiv:2605.11093v2 Announce Type: replace-cross  Abstract: Inference-time workloads increasingly need a model's internal states, not just its outputs. Today's tools force a tradeoff: framework hooks can expose a broad range of tensors but without a data path to preserve serving performance, while engine-bound APIs return only what the engine chooses to expose. We present DMI-Lib, a deep model inspection system that collects, analyzes, and stores a broad range of model-internal data. DMI-Lib pulls data off the inference hot path with $Ring^2$, a GPU--CPU memory abstraction that stages captured tensors apart from serving buffers, then drains them through a pipelined path that yields to serving traffic under PCIe contention. Users select observation sites via a configurator, portable across inference backends, without touching the engine or losing its optimizations. Across 4--14B models, DMI-Lib captures up to 280 hook points with 3.6\% average overhead in offline batch inference and unde
    
[^348]: MARGIN：面向不平衡漏洞检测的边际感知正则化几何

    MARGIN: Margin-Aware Regularized Geometry for Imbalanced Vulnerability Detection

    [https://arxiv.org/abs/2605.10240](https://arxiv.org/abs/2605.10240)

    该论文提出MARGIN框架，通过自适应边际度量学习和超球面原型建模来纠正数据不平衡在超球面表示空间中造成的几何畸变，从而提升软件漏洞检测的性能与决策边界稳定性。

    

    软件漏洞检测对于确保软件的安全性和可靠性至关重要。尽管深度学习近来取得了进展，但现实世界的漏洞数据集面临两个严峻的挑战：频率不平衡和难度不平衡。我们从嵌入几何的角度重新解释了这些挑战，观察到此类不平衡会在超球面表示空间中诱发几何畸变。为解决这一问题，我们提出了MARGIN——一个基于度量的框架，通过自适应边际度量学习和超球面原型建模来学习具有判别力的漏洞表示。MARGIN根据由von Mises-Fisher集中度估计的分布结构动态调整几何正则化，将嵌入分布的概率质量与其对应的Voronoi单元对齐，从而减少几何畸变并获得更稳定的决策边界。

    arXiv:2605.10240v4 Announce Type: replace-cross  Abstract: Software vulnerability detection is critical for ensuring software security and reliability. Despite recent advances in deep learning, real-world vulnerability datasets suffer from two severe challenges: frequency imbalance and difficulty imbalance. We reinterpret these challenges from an embedding geometry perspective, observing that such imbalances induce geometric distortions in hyperspherical representation space. To address this issue, we propose MARGIN, a metric-based framework that learns discriminative vulnerability representations through adaptive margin metric learning and hyperspherical prototype modeling. MARGIN dynamically adjusts geometric regularization according to the distribution structure estimated by the von Mises-Fisher concentration, aligning the probability mass of embedding distributions with their corresponding Voronoi cells, thereby reducing geometric distortion and yielding more stable decision bounda
    
[^349]: OUIDecay：基于在线激活模式的卷积神经网络自适应逐层权重衰减方法

    OUIDecay: Adaptive Layer-wise Weight Decay for CNNs Using Online Activation Patterns

    [https://arxiv.org/abs/2605.10161](https://arxiv.org/abs/2605.10161)

    提出OUIDecay，一种由基于激活的过拟合-欠拟合指标（OUI）驱动、可在线监控各层结构行为的CNN自适应逐层动态权重衰减调度器，取代传统全网络统一的固定权重衰减。

    

    权重衰减仍然是训练卷积神经网络最广泛使用的正则化机制之一，然而它通常仍被应用为整个训练过程中所有层共享的固定系数。这种统一处理忽略了不同层可能遵循不同的结构动态，因此可能需要不同的正则化强度。在这项工作中，我们提出了OUIDecay，这是一种由过拟合-欠拟合指标驱动的、面向卷积神经网络的自适应逐层且随时间变化的权重衰减调度器。OUI是一种基于激活的度量指标，此前已被证明能够提供关于正则化质量的早期信息。OUIDecay使用轻量级的基于批次的OUI公式来在线监控每一层的结构行为，并周期性地相对于网络中其他层重新调整其权重衰减。与基于梯度的自适应衰减方法不同，我们的方法依赖于从激活中提取的功能性信息

    arXiv:2605.10161v2 Announce Type: replace  Abstract: Weight decay remains one of the most widely used regularization mechanisms for training convolutional neural networks, yet it is still commonly applied as a fixed coefficient shared by all layers throughout training. This uniform treatment ignores that different layers may follow different structural dynamics and therefore may require different regularization strengths. In this work, we propose OUIDecay, an adaptive layer-wise and time-dependent weight decay scheduler for CNNs driven by the Overfitting-Underfitting Indicator (OUI), an activation-based metric previously shown to provide early information about regularization quality. OUIDecay uses a lightweight batch-based formulation of OUI to monitor the structural behavior of each layer online and periodically rescales its weight decay relative to the other layers in the network. Unlike gradient-based adaptive decay methods, our approach relies on functional information extracted f
    
[^350]: 平衡Adam记忆的刷新缩放

    Refresh-Scaling the Memory of Balanced Adam

    [https://arxiv.org/abs/2605.10119](https://arxiv.org/abs/2605.10119)

    平衡Adam中的动量参数β实际上定义了一个统计记忆时域，通过以刷新次数 R_β≈1000 为规则随训练规模自适应选取β，可在视觉与语言任务上获得比任何固定β更稳健的性能。

    

    近期证据表明，当Adam的动量参数绑定在一起（即 β₁=β₂）时，优化器仅剩一个参数，却能表现得十分稳健。然而，这一参数应如何设置仍缺乏清晰认识。我们提出，在平衡Adam中，β 不应被视为一个无量纲常数：它定义了一个统计记忆时域 H_β=(1-β)⁻¹。利用从验证轨迹中估计出的有效学习时域 T，我们研究了刷新次数 R_β=(1-β)T，它衡量了Adam在训练的有效阶段内更新其内部统计量的次数。在11项视觉与语言实验中，我们发现按照 R_β≈1000 的规则选取 β，会根据训练规模给出不同的 β 取值，却能在鲁棒性上超越最优的固定β基线。与最强的固定取值 β=0.944 相比，该刷新规则在最差情况表现上有所提升（原文在此处截断）。

    arXiv:2605.10119v3 Announce Type: replace  Abstract: Recent evidence suggests that Adam performs robustly when its momentum parameters are tied, $\beta_1=\beta_2$, reducing the optimizer to a single remaining parameter. However, how this parameter should be set remains poorly understood. We argue that, in balanced Adam, $\beta$ should not be treated as a dimensionless constant: it defines a statistical memory horizon $H_\beta=(1-\beta)^{-1}$. In terms of the effective learning horizon $T$, estimated from the validation trajectory, we study the refresh count $R_\beta=(1-\beta)T$, which measures how many times Adam renews its internal statistics during the useful phase of training. Across 11 vision and language experiments, we find that choosing $\beta$ so that $R_\beta\approx1000$ selects different $\beta$ values depending on the training scale, yet improves robustness over the best fixed-beta baseline. Compared with the strongest fixed choice $\beta=0.944$, the refresh rule improves wo
    
[^351]: 当预测权重看起来具有因果性时：一种针对基于可解释性发现的审计协议

    When Predictive Weights Look Causal: An Audit Protocol for Interpretability-Based Discovery

    [https://arxiv.org/abs/2605.09169](https://arxiv.org/abs/2605.09169)

    本文提出一套审计协议，检验“模型可解释权重可揭示因果机制”这一主张，发现看似可信的因果发现证据在控制方向约定、滞后时距、标签来源、数据预算等混杂因素后并不成立，说明基于可解释性的科学发现必须经过严格审计。

    

    可读的模型权重很容易被当作解释科学数据生成机制的诱人证据。我们审计了这样一类候选方法：下一步时间序列预测器的端点乘积得分。一系列起初看似合理的架构、基准、干预和非线性论证，在经过方向约定、滞后时距、标签来源、数据预算、干预目标以及经典基线等对照检验后均无法成立。修正源/目标转置并匹配滞后时距后，Lorenz-96 上 PCMCI 的 AUROC 从我们此前预印本中的 0.986 降至 0.839。在目标感知、规模匹配的随机强迫设置下，所有四种受测方法均有改善，因此该效应并非瓶颈所特有。在一项固定非线性的确认实验中，唯一通过门槛检验的瓶颈优势在所有非线性强度下完全相同，并在样本量翻倍时消失，其产生原因是经预测调优的 Lasso 比较器返回了全零交叉……（原文摘要在此处被截断）

    arXiv:2605.09169v3 Announce Type: replace-cross  Abstract: Readable model weights are tempting evidence about the mechanisms that generated scientific data. We audit one such candidate: the endpoint-product score of a next-step time-series predictor. A sequence of initially plausible architecture, benchmark, intervention, and nonlinearity stories does not survive controls for direction conventions, lag horizons, label provenance, data budgets, intervention targets, and classical baselines. Correcting a source/target transpose and matching lag horizons changes Lorenz-96 PCMCI AUROC from 0.986 in our earlier preprint to 0.839. On target-aware, size-matched random forcing, all four tested methods improve, so the effect is not bottleneck-specific. In a fixed nonlinearity confirmation, the only gate-passing bottleneck advantage is identical at every nonlinearity strength, vanishes when the sample size doubles, and arises because the prediction-tuned Lasso comparator returns all-zero cross-v
    
[^352]: 基于SMT的加权自动机主动学习

    SMT-Based Active Learning of Weighted Automata

    [https://arxiv.org/abs/2605.07758](https://arxiv.org/abs/2605.07758)

    提出了一种基于SMT的半环参数化加权自动机主动学习算法，在终止时保证产生最小自动机，实验表明其大幅超越朴素基线并与最先进算法竞争，同时生成显著更小的自动机且需要更少的教师交互。

    

    我们提出了一种基于SMT（可满足性模理论）的非确定性加权自动机（WFA）主动学习算法，作为Hankel/L*风格方法的一种实用且鲁棒的替代方案。我们的算法对给定的半环具有参数化特性，并且如果算法终止，则保证产生最小化的加权自动机。我们证明了算法的部分正确性，并给出了一个充分终止条件，该条件特别意味着在所有有限半环上算法必定终止。我们 extensive 的实验评估表明，该算法能够在有限和无限半环上学习众多最小化的加权自动机，大幅超越朴素的基线方法，并与最先进的算法具有竞争力，同时产生显著更小的自动机，并且需要更少的与教师的交互。

    arXiv:2605.07758v2 Announce Type: replace-cross  Abstract: We present an SMT-based active learning algorithm for nondeterministic weighted automata (WFAs) as a practical and robust alternative to Hankel/L*-style methods. Our algorithm is parametric in a given semiring and, if it terminates, guaranteed to produce minimal WFAs. We prove partial correctness and provide a sufficient termination condition, which in particular implies termination for all finite semirings. Our extensive experimental evaluation shows that our algorithm is capable of learning numerous minimal WFAs over both finite and infinite semirings, vastly outperforms a naive baseline, and is competitive with a state-of-the-art algorithm while producing significantly smaller automata and requiring less interaction with the teacher.
    
[^353]: 已做基准测试却未衡量实效——生成式AI应根据现实世界效用进行评估

    Benchmarked Yet Not Measured -- Generative AI Should be Evaluated Against Real-World Utility

    [https://arxiv.org/abs/2605.06856](https://arxiv.org/abs/2605.06856)

    该论文通过28个部署案例指出基准测试成绩不能等同于现实世界效用，并识别出代理替代、时间性失效和分布性掩盖三种失效模式，提出以利益相关者为中心的效用评估框架（SCU-Eval），主张直接衡量生成式AI对特定利益相关者的真实影响。

    

    这是一篇立场论文，认为基准测试性能为模型能力提供了有价值的证据，但并不能自动确立其在现实世界部署中的效用。我们质疑那种仅凭基准测试的提升就声称能带来人类福祉改善、却不直接衡量实际结果的做法。通过分析28个部署案例，我们识别出三种反复出现的失效模式：代理替代、时间性失效和分布性掩盖。我们倡导以利益相关者为中心的效用评估框架（SCU-Eval），这一概念框架将效用定义为相对于适当基线、对特定利益相关者重要的结果所发生的变化，并在目标、情境、子群体和时间跨度等多个维度上评估该效用。SCU-Eval并非要取代基准测试，而是厘清基准测试何时能够反映现实世界效用，并为高风险领域中评估利益相关者的实际结果提供具体且面向特定领域的建议。

    arXiv:2605.06856v3 Announce Type: replace-cross  Abstract: This position paper argues that benchmark performance provides valuable evidence of model capability, but does not automatically establish real-world deployment utility. We challenge the practice of using benchmark gains to make stronger claims about human benefit without directly measuring those outcomes. Drawing on 28 deployment cases, we identify three recurring failures: proxy displacement, temporal collapse, and distributional concealment. We advocate Stakeholder-Centered Utility Evaluation (SCU-Eval), a conceptual framework that defines utility as the change in an outcome that matters to a specific stakeholder relative to an appropriate baseline, and evaluates that utility across goals, contexts, subgroups, and time horizons. Rather than replacing benchmarks, SCU-Eval clarifies when they reflect real-world utility and offers concrete, domain-specific recommendations for evaluating stakeholder outcomes in high-stakes setti
    
[^354]: 基于不完整医疗数据的联合处理效应估计：时间因果归一化流与LLM驱动的进化式MNAR插补

    Joint Treatment Effect Estimation from Incomplete Healthcare Data: Temporal Causal Normalizing Flows with LLM-driven Evolutionary MNAR Imputation

    [https://arxiv.org/abs/2605.05125](https://arxiv.org/abs/2605.05125)

    该论文提出CausalFlow-T两阶段方法，利用DAG约束的归一化流结合LSTM患者历史编码实现精确可逆的反事实推断，并配合LLM驱动的进化式MNAR插补，从不完整的医疗数据中联合估计处理效应。

    

    目标试验模拟（TTE）使得在随机对照试验（RCT）不可行时，能够从观察性数据中进行因果推断。然而，标准的处理效应估计方法无法同时解决时变混杂和随机缺失（MNAR）问题，而MNAR在电子健康记录（EHR）的关键生物标志物中缺失率高达50%-80%。我们提出了一个两阶段流水线，联合解决MNAR缺失与时间因果结构问题。CausalFlow-T采用由患者历史的长短期记忆网络（LSTM）编码作为条件的、有向无环图（DAG）约束的归一化流，实现精确可逆的反事实推断，避免了变分方法和对抗方法的近似误差与混杂偏差。在四个合成数据集和一个具有已知反事实的半合成数据集上进行的消融实验证实，其两个核心设计选择解决了互不重叠的失效模式（DAG约束…

    arXiv:2605.05125v2 Announce Type: replace-cross  Abstract: Target trial emulation (TTE) enables causal inference from observational data when randomized controlled trials (RCTs) are infeasible. However, standard treatment effect estimation methods fail to jointly address time-varying confounding and missing-not-at-random (MNAR) missingness, reaching 50%-80% for critical biomarkers in electronic health records (EHRs). We propose a two-stage pipeline jointly addressing MNAR missingness and temporal causal structure. CausalFlow-T adapts a Directed Acyclic Graph (DAG)-constrained normalizing flow conditioned on a Long Short-Term Memory (LSTM) encoding of patient history, enabling exact invertible counterfactual inference and avoiding approximation errors and confounding biases of variational and adversarial methods. Ablations on four synthetic and one semi-synthetic datasets with known counterfactuals confirm that its two core design choices address non-overlapping failure modes (DAG const
    
[^355]: 面向联邦学习激励的免知识相关一致性机制

    Knowledge-Free Correlated Agreement for Incentivizing Federated Learning

    [https://arxiv.org/abs/2605.04747](https://arxiv.org/abs/2605.04747)

    提出KFCA机制，无需真实标签、公共测试集或分布知识即可严格真实地奖励联邦学习客户端贡献，解决了相关一致性方法的标签翻转漏洞，并支持面向去中心化和区块链激励的高效实时奖励计算。

    

    我们提出了免知识相关一致性（KFCA），用于在不依赖真实标签、公共测试集或分布知识的情况下奖励联邦学习（FL）中客户端的贡献。在分类报告和诚实多数的前提条件下，KFCA是严格真实的，解决了相关一致性（CA）方法存在的标签翻转脆弱性问题。我们在联邦大语言模型适配器微调任务和真实世界的PCB检测任务上评估了KFCA，结果表明其具备高效的实时奖励计算能力，适用于去中心化和基于区块链的激励机制设计。

    arXiv:2605.04747v2 Announce Type: replace-cross  Abstract: We introduce Knowledge-Free Correlated Agreement (KFCA) to reward client contributions in federated learning (FL) without relying on ground truth, a public test set, or distribution knowledge. Under categorical reports and an honest majority, KFCA is strictly truthful, addressing the label-flipping vulnerability of Correlated Agreement (CA). We evaluate KFCA on federated LLM adapter tuning and a real-world PCB inspection task, showing efficient real-time reward computation suitable for decentralized and blockchain-based incentive designs.
    
[^356]: 标注者分歧何时才能防范奖励误设？目标层与决策时层面的不确定性折扣

    When Does Annotator Disagreement Protect Against Reward Misspecification? Objective-Level versus Decision-Time Uncertainty Discounting

    [https://arxiv.org/abs/2604.26360](https://arxiv.org/abs/2604.26360)

    该研究厘清了标注者分歧惩罚起效的三种机制，证明只有以固定权重在贝尔曼备份的目标层面进行不确定性折扣才能既防范奖励误设又成功完成任务，而在决策时施加的惩罚仅仅制造时间压力、反而阻碍目标达成。

    

    奖励模型是在策略可利用的代理信号上训练的，而由标注者分歧驱动的惩罚是一种天然的补救手段。我们将这种惩罚能够起效的三个原因区分开来：它注入学习器的位置、它是否携带关于代理奖励与真实奖励之间差距的信息，以及它是否只是单纯提高了每一步的代价（时间压力）。在带有可重复出现的代理奖励陷阱的网格世界实验中，在决策时应用该信号永远无法到达目标（0/20个随机种子），而在贝尔曼备份内部对奖励进行折扣则可以成功到达目标（6×6网格上为20/20）。四个仅基于模型不确定性的基线最高只达到0.10的目标达成率，而奖励层面的分歧折扣达到了0.95–1.00（结果已预注册）。我们证明了固定权重的折扣能够保持γ-收缩性，而该论证对依赖于价值的权重并不成立；在持续性任务中，分歧必须携带关于代理/真实差距的信息；在情景式任务中，即使是恒定的惩罚也能起到保护作用……（摘要不完整，原文在此处被截断）

    arXiv:2604.26360v3 Announce Type: replace-cross  Abstract: Reward models are trained on proxy signals that a policy can exploit, and a penalty driven by annotator disagreement is a natural remedy. We separate three reasons such a penalty can help: where it enters the learner, whether it carries information about the proxy/true gap, and whether it merely makes steps costly (time pressure). In gridworlds with a repeatable proxy-reward trap, applying the signal at decision time never reaches the goal (0/20 seeds), while discounting the reward inside the Bellman backup does (20/20 on 6x6). Four model-uncertainty-only baselines reach at most 0.10 goal rate, against 0.95-1.00 for reward-level disagreement discounts (pre-registered). We prove that a fixed-weight discount keeps the $\gamma$-contraction while the argument fails for value-dependent weights; that in continuing tasks disagreement must be informative about the proxy/true gap; that in episodic tasks even a constant penalty can prote
    
[^357]: 模型应多快地投入监督？在 Tsallis 损失连续统上训练推理模型

    How Fast Should a Model Commit to Supervision? Training Reasoning Models on the Tsallis Loss Continuum

    [https://arxiv.org/abs/2604.25907](https://arxiv.org/abs/2604.25907)

    该论文提出基于 Tsallis q-对数的统一损失族 J_Q，在 RLVR 与潜在轨迹对数边际似然之间连续插值，并证明标准 SFT→RLVR 流程只是其分段调度特例，从而在缺乏干净推理标注、两步流程失效的场景下也能训练推理模型。

    

    训练推理模型的标准流程——先在推理依据标注上进行SFT（监督微调），再进行RLVR（基于可验证奖励的强化学习）——依赖于推理依据标注既存在又干净。当不存在推理依据标注时，SFT根本无法启动；当模型过于未对齐时，仅靠RLVR会在冷启动阶段停滞不前；而当标注质量较差时，SFT会记住这些错误。利用 Tsallis q-对数，我们定义了一个损失函数族 J_Q，它在 RLVR（q=0 处，即利用极点）与潜在轨迹的对数边际似然（q=1 处，即密度估计极点）之间进行插值。标准流程对应于一个分段式的 q=1→q=0 调度，而中间的 q 值使得在两步流程无法适用的训练情形下也能进行训练。该损失族的所有成员共享相同的梯度方向，仅通过一个逐实例的放大因子 P_θ^(-q) 加以区分，该因子独立于学习率地对每个实例进行重新加权。在梯度流分析下，

    arXiv:2604.25907v3 Announce Type: replace  Abstract: The standard recipe for training reasoning models---SFT on rationale annotations followed by RLVR---relies on rationale annotations being available and clean. When no annotated rationales exist, SFT cannot start at all, and when the model is too unaligned, RLVR alone stalls at cold start; when annotations are weak, SFT memorizes the errors. Using the Tsallis $q$-logarithm, we define a loss family $J_Q$ that interpolates between RLVR (at $q{=}0$, the exploitation pole) and the log-marginal-likelihood over latent trajectories (at $q{=}1$, the density-estimation pole). The standard pipeline corresponds to a stepwise $q{=}1 \to q{=}0$ schedule, and intermediate $q$ enables training in regimes where the two-step pipeline cannot apply. All members share the same gradient direction, differing only by a per-instance amplification $P_{\theta}^{-q}$ that reweights each instance independently of the learning rate. Under gradient flow analysis, 
    
[^358]: CodecSight：利用视频编解码器信号实现高效的流式VLM推理

    CodecSight: Leveraging Video Codec Signals for Efficient Streaming VLM Inference

    [https://arxiv.org/abs/2604.06036](https://arxiv.org/abs/2604.06036)

    CodecSight利用视频编解码器元数据（变化信号与帧类型）作为视觉编码和LLM预填充的共享运行时指导，无需模型特定训练或离线剖析即可显著降低流式VLM推理的计算开销。

    

    在并发视频流上进行持续推理对视觉语言模型（VLM）服务提出了巨大的计算和内存需求。流式推理使用滑动窗口来维护最近视频的有限上下文，但对每个窗口进行独立处理会对相似和重叠的内容重复执行视觉编码和大语言模型（LLM）预填充。现有优化方法在这些阶段之间提供的协调有限，且通常依赖于模型特定的训练、性能剖析或模型生成的信号。我们提出了CodecSight，一个流式VLM服务系统，它使用编解码器元数据作为视觉编码和LLM预填充之间的共享运行时指导，无需模型特定的训练或离线剖析。源自编解码器的变化信号在视觉编码之前指导补丁剪枝，同时减少了视觉计算量和下游视觉token的数量。编解码器定义的帧类型用于指导选择性键值（KV）缓存刷新……（摘要在此处被截断）

    arXiv:2604.06036v4 Announce Type: replace-cross  Abstract: Continuous inference over concurrent video streams imposes substantial compute and memory demands on vision-language model (VLM) serving. Streaming inference uses sliding windows to maintain a bounded context of recent video, but processing each window independently repeats visual encoding and large language model (LLM) prefilling for similar and overlapping content. Existing optimizations provide limited coordination across these stages and often rely on model-specific training, profiling, or model-generated signals.   We present CodecSight, a streaming VLM serving system that uses codec metadata as shared runtime guidance across visual encoding and LLM prefilling, without model-specific training or offline profiling. Codec-derived change signals guide patch pruning before visual encoding, reducing both visual computation and the number of downstream visual tokens. Codec-defined frame types guide selective key-value (KV) refre
    
[^359]: 网格行进者中的涌现世界模型：一个精确可解的案例研究

    Emergent World Models in Grid Walkers: An Exactly Solvable Case Study

    [https://arxiv.org/abs/2603.16689](https://arxiv.org/abs/2603.16689)

    该研究利用一个精确可解的最小案例——二维网格上须在预定步数内到达固定终点的受约束随机游走——训练仅解码器Transformer，系统揭示了下一词预测器中涌现的世界模型究竟编码了哪些统计量以及这些统计量如何被用于计算。

    

    下一个词预测器（next-token predictors）常常似乎会发展出对潜在世界及其规则的内部表示。它们唯一的目标是预测序列中的下一个词，因此它们学到的任何世界模型都必须是训练中被发现对预测有用的关于过去的统计量。涌现的世界表示与预测统计量之间的这种联系近来受到了关注，但这些表示究竟编码了哪种统计量，以及它们为何呈现这样的形式，仍是悬而未决的问题。为了更好地理解这一联系，我们使用一个最小随机过程作为受控环境：二维网格上受约束的随机游走，这些游走必须在预定步数之后到达一个固定终点。行进者的当前位置与已用时间合在一起便足以预测其完整未来。我们在精确采样的游走路径上训练仅解码器（decoder-only）Transformer，并探究哪些统计量是可解码的，以及它们如何被用于计算……

    arXiv:2603.16689v3 Announce Type: replace  Abstract: Next-token predictors often appear to develop internal representations of the latent world and its rules. Their only target is the next token in a sequence, so any world model they learn must be a statistic of the past that training found useful for prediction. This relationship between emergent world representations and predictive statistics has recently received attention, but which statistic these representations encode, and why they take the form they do, remain open questions. To better understand this link, we use a minimal stochastic process as a controlled setting: constrained random walks on a two-dimensional lattice that must reach a fixed endpoint after a predetermined number of steps. The walker's current position and elapsed time together suffice to predict its full future. We train decoder-only transformers on exactly sampled walks and ask which statistics are decodable and how they are used for computation. The transfo
    
[^360]: JAX中的自尺度Broyden族拟牛顿方法

    Self-Scaled Broyden Family of Quasi-Newton Methods in JAX

    [https://arxiv.org/abs/2603.10599](https://arxiv.org/abs/2603.10599)

    本文实现了自尺度Broyden族拟牛顿方法（包括BFGS、DFP、Broyden、SSBFGS、SSDFP、SSBroyden及L-BFGS）在JAX中的开源工具库，以方便JAX社区使用这些优化器。

    

    我们提出了自尺度Broyden族拟牛顿方法的JAX实现，该实现与JAX完全兼容，并基于Optimistix优化库构建。该实现包括BFGS、DFP、Broyden及其自尺度变体（SSBFGS、SSDFP、SSBroyden），以及L-BFGS，并配有满足强Wolfe条件的Zoom线搜索。这是一篇简短的技术说明，而非研究论文，因为它不声称有任何新颖贡献；其目的是记录该实现，并方便JAX社区采用这些优化器。代码可在 https://github.com/IvanBioli/ssbroyden_optimistix 及 PyPI 上获取（pip install ssbroyden-optimistix）。

    arXiv:2603.10599v2 Announce Type: replace-cross  Abstract: We present a JAX implementation of the Self-Scaled Broyden family of quasi-Newton methods, fully compatible with JAX and building on the Optimistix~\cite{rader_optimistix_2024} optimisation library. The implementation includes BFGS, DFP, Broyden and their Self-Scaled variants (SSBFGS, SSDFP, SSBroyden), as well as L-BFGS, together with a Zoom line search satisfying the strong Wolfe conditions. This is a short technical note, not a research paper, as it does not claim any novel contribution; its purpose is to document the implementation and ease the adoption of these optimisers within the JAX community. The code is available at https://github.com/IvanBioli/ssbroyden_optimistix and on PyPI (pip install ssbroyden-optimistix).
    
[^361]: 当学习率出错时：PPO Actor-Critic 中的早期结构信号

    When Learning Rates Go Wrong: Early Structural Signals in PPO Actor-Critic

    [https://arxiv.org/abs/2603.09950](https://arxiv.org/abs/2603.09950)

    该论文提出一种高效的基于批次的过拟合-欠拟合指示器（OUI），通过隐藏神经元二值激活模式的结构信号，在 PPO actor-critic 训练仅进行 10% 时即可判别学习率是否稳定合适。

    

    深度强化学习系统对学习率（LR）高度敏感，选择稳定且高性能的训练过程往往需要大量的超参数搜索。在近端策略优化（PPO）的 actor-critic 方法中，较小的学习率会导致收敛缓慢，而较大的学习率则可能引发不稳定或训练崩溃。我们利用过拟合-欠拟合指示器（OUI）从网络隐藏神经元行为的角度分析这一现象，OUI 是一种在固定探测批次上量化二值激活模式平衡性的指标。我们提出了一种高效的基于批次的 OUI 计算形式，并推导出学习率与激活符号变化之间的理论联系，阐明了神经元内部结构的正确演变如何依赖于步长的大小。在实证方面，通过在三个离散控制环境和多个随机种子上的实验，我们证明仅在训练进行到 10% 时测得的 OUI 就已经能够区分……（原文摘要在此处截断）

    arXiv:2603.09950v2 Announce Type: replace-cross  Abstract: Deep Reinforcement Learning systems are highly sensitive to the learning rate (LR), and selecting stable and performant training runs often requires extensive hyperparameter search. In Proximal Policy Optimization (PPO) actor-critic methods, small LR values lead to slow convergence, whereas large LR values may induce instability or collapse. We analyse this phenomenon from the behavior of the hidden neurons in the network using the Overfitting-Underfitting Indicator (OUI), a metric that quantifies the balance of binary activation patterns over a fixed probe batch. We introduce an efficient batch-based formulation of OUI and derive a theoretical connection between LR and activation sign changes, clarifying how a correct evolution of the neuron's inner structure depends on the step size. Empirically, across three discrete-control environments and multiple seeds, we show that OUI measured at only 10% of training already discrimina
    
[^362]: 注意脚下：在杂乱环境中学习语义引导的腿式机器人运动

    Watch Your Step: Learning Semantically-Guided Locomotion in Cluttered Environment

    [https://arxiv.org/abs/2603.02657](https://arxiv.org/abs/2603.02657)

    提出 SemLoco 框架，通过两阶段强化学习结合像素级落足点安全性推断与语义地图可通行性代价，使腿式机器人能在杂乱环境中精确避开并避免踩踏低矮障碍物。

    

    尽管腿式机器人在崎岖地形上展现出了令人印象深刻的移动能力，但在杂乱环境中安全地使用它们仍然是一个挑战。一个关键问题是它们无法避免踩到低矮的物体，例如平整地面上的昂贵小型设备或电缆。这一局限性源于高层语义理解与低层控制之间的脱节，以及真实运行中高程图存在的误差。为了解决这一问题，我们提出了 SemLoco，一个专为在密集杂乱环境中精确躲避障碍物而设计的强化学习（RL）框架。SemLoco 采用结合软约束与硬约束的两阶段强化学习方法，能够进行像素级的落足点安全性推断，从而实现更精确的足部落放。此外，SemLoco 还集成了语义地图，使其能够分配可通行性代价，而不再仅依赖几何数据。SemLoco 大幅减少了碰撞和损伤。

    arXiv:2603.02657v2 Announce Type: cross  Abstract: Although legged robots demonstrate impressive mobility on rough terrain, using them safely in cluttered environments remains a challenge. A key issue is their inability to avoid stepping on low-lying objects, such as high-cost small devices or cables on flat ground. This limitation arises from a disconnection between high-level semantic understanding and low-level control, combined with errors in elevation maps during real-world operation. To address this, we introduce SemLoco, a Reinforcement Learning (RL) framework designed to avoid obstacles precisely in densely cluttered environments. SemLoco uses a two-stage RL approach that combines both soft and hard constraints. It performs pixel-wise foothold safety inference, which enables more accurate foot placement. Additionally, SemLoco integrates semantic map, allowing it to assign traversability costs instead of relying only on geometric data. SemLoco greatly reduces collisions and impr
    
[^363]: 减少自动驾驶中视觉语言模型合成生成的多选题问答中的文本偏差

    Reducing Text Bias in Synthetically Generated MCQAs for VLMs in Autonomous Driving

    [https://arxiv.org/abs/2602.17677](https://arxiv.org/abs/2602.17677)

    该研究揭示了自动驾驶MCQA基准中存在严重的文本偏差（模型不看图像盲答也能远超随机水平，微调后更甚），并提出一种简单有效的干扰项选择方法来去除隐藏文本线索，使评测真实反映视觉语言模型的感知理解能力。

    

    多选题问答（MCQA）基准是衡量视觉语言模型（VLM）在驾驶任务中性能的公认标准。本文广泛研究了一个已知现象：MCQA极易受隐藏文本线索的影响，使模型能够利用语言模式而非视觉内容来答题。我们在五个驾驶数据集（两个内部数据集和三个公开数据集）上的实验结果表明，前沿模型在完全没有视觉上下文的情况下进行推理，准确率仍超出随机猜测7-56个百分点。更关键的是，当我们在相同基准上微调开源权重模型时，盲答准确率超出随机猜测达37-74个百分点，揭示出比预训练模型所显示的更为严重的偏差。为确保基准测试性能能够准确反映模型的感知理解能力，我们提出了一种简单有效的干扰项选择方法，可以从大语言模型生成的MCQA中去除隐藏的文本线索。

    arXiv:2602.17677v2 Announce Type: replace-cross  Abstract: Multiple Choice Question Answering (MCQA) benchmarks are an established standard for measuring Vision Language Model (VLM) performance in driving tasks. In this paper, we extensively study a known phenomenon that MCQAs are highly susceptible to hidden textual cues that allow models to exploit linguistic patterns rather than visual context. Our results across five driving datasets (two internal and three public) show that inference with frontier models without any visual context exceeds chance by 7-56% points. More critically, when we fine-tune open-weight models on the same benchmarks, blind answer accuracy increases to 37-74% points above chance, revealing a far more severe bias than indicated by pre-trained models. To ensure benchmark performance accurately reflects a model's perceptual understanding, we propose a simple and effective distractor selection method that removes hidden textual cues from LLM-generated MCQAs. On th
    
[^364]: 使用梯度下降加速基于反馈的量子优化算法

    Accelerating Feedback-based Algorithms for Quantum Optimization Using Gradient Descent

    [https://arxiv.org/abs/2602.12387](https://arxiv.org/abs/2602.12387)

    本文提出一种结合逐层梯度估计的混合方法，在保持量子李雅普诺夫控制（QLC）低训练开销与稳定性保证的同时，显著加速其收敛速度，性能优于FALQON等常见方法。

    

    基于量子李雅普诺夫控制的反馈类方法，作为变分量子算法（VQAs）的另一种训练范式，在求解MAX-CUT等组合优化问题方面受到了广泛关注。这些方法旨在减少与VQAs相关的训练开销，并能缓解贫瘠高原问题。然而，QLC方法通常需要较长的控制序列，并且可能对演化时间步长表现出敏感性，导致其与基于梯度的VQA方法相比收敛速度较慢。在本工作中，我们通过提出一种混合方法来应对这些挑战，该方法引入逐层梯度估计来加速QLC的收敛，同时保持其低训练开销和稳定性保证。通过利用逐层梯度信息，我们的方法能够选择更优的控制参数，与FALQON等常见QLC方法相比实现了更快的收敛速度。我们验证了……

    arXiv:2602.12387v2 Announce Type: replace-cross  Abstract: Feedback-based methods, built on Quantum Lyapunov Control (QLC), have gained significant attention as an alternative training paradigm for Variational Quantum Algorithms (VQAs) in solving combinatorial optimization problems such as MAX-CUT. These methods aim to reduce the training overhead associated with VQAs, and can mitigate barren plateaus. QLC methods often require long control sequences, and may show sensitivity to the evolution timestep, which can result in slow convergence compared to gradient-based VQA approaches. In this work, we address these challenges by proposing a hybrid method that incorporates per-layer gradient estimation to accelerate the convergence of QLC while preserving its low training overhead and stability guarantees. By leveraging layer-wise gradient information, our approach selects improved control parameters and achieves faster convergence rates compared to common QLC methods such as FALQON. We val
    
[^365]: GOT-Edit：基于在线模型编辑的几何感知通用目标跟踪

    GOT-Edit: Geometry-Aware Generic Object Tracking via Online Model Editing

    [https://arxiv.org/abs/2602.08550](https://arxiv.org/abs/2602.08550)

    该论文提出GOT-Edit，一种通过在线测试时模型编辑将3D几何线索与2D语义相融合的通用目标跟踪方法，显著提升了对遮挡、干扰物及外观变化的鲁棒性。

    

    人类在2D视频流中进行有效目标跟踪的感知能力源于对先验3D知识和语义推理的隐式运用。相比之下，大多数通用目标跟踪（GOT）方法主要依赖目标及其周围环境的2D特征，而忽略了3D几何线索，这使得它们容易受到部分遮挡、干扰物以及几何和外观变化的影响。为了解决这一局限性，我们提出了GOT-Edit，这是一种跨模态的测试时自适应方法，将3D几何线索与2D语义相融合，用于流式视频中的通用目标跟踪。我们的方法利用预训练的Visual Geometry Grounded Transformer提取的特征，仅从流式2D视频帧中推断几何线索。为了解决在测试时有效整合几何与语义的挑战，GOT-Edit执行测试时模型编辑，通过对测试时模型更新施加零空间约束（原文在此处被截断）……

    arXiv:2602.08550v4 Announce Type: replace-cross  Abstract: Human perception for effective object tracking in 2D video streams arises from the implicit use of prior 3D knowledge and semantic reasoning. In contrast, most generic object tracking (GOT) methods primarily rely on 2D features of the target and its surroundings, while neglecting 3D geometric cues, making them susceptible to partial occlusion, distractors, and variations in geometry and appearance. To address this limitation, we introduce GOT-Edit, a cross-modal test-time adaptation approach that integrates 3D geometric cues with 2D semantics for generic object tracking in streaming videos. Our approach leverages features from a pre-trained Visual Geometry Grounded Transformer to infer geometric cues solely from streaming 2D video frames. To address the challenge of effectively integrating geometry and semantics at test time, GOT-Edit performs test-time model editing. By imposing null-space constraints on test-time model update
    
[^366]: 谱不平衡导致低秩持续适应中的遗忘

    Spectral Imbalance Causes Forgetting in Low-Rank Continual Adaptation

    [https://arxiv.org/abs/2602.00722](https://arxiv.org/abs/2602.00722)

    该论文揭示低秩持续适应中奇异值谱的严重不平衡（少数主导成分吸收大部分适应能量）是导致灾难性遗忘的根源，并提出将更新幅值与方向结构解耦、在受限Stiefel流形上进行约束优化以实现成分间显式平衡的方法来缓解遗忘。

    

    参数高效持续学习旨在将预训练模型适应到连续的任务序列中，同时不遗忘之前获得的知识。大多数现有方法将持续学习视为避免与过去更新产生干扰的过程，而非考虑什么特性能使当前的任务特定更新自然地保留先前获得的知识。从知识分解的视角出发，我们观察到低秩适应呈现出高度不平衡的奇异值谱：少数主导成分吸收了大部分适应能量，从而 使得更新更可能破坏先前获得的知识， 使得更新更容易受到后续任务的干扰。为了实现各成分之间的显式平衡，我们将任务更新的幅值与其方向结构解耦，并将该问题表述为受限Stiefel流形上的约束优化问题。（摘要原文在此处截断）

    arXiv:2602.00722v3 Announce Type: replace  Abstract: Parameter-efficient continual learning aims to adapt pre-trained models to sequential tasks without forgetting previously acquired knowledge. Most existing approaches treat continual learning as avoiding interference with past updates, rather than considering what properties make the current task-specific update naturally preserve previously acquired knowledge. From a knowledge-decomposition perspective, we observe that low-rank adaptations exhibit highly imbalanced singular value spectra: a few dominant components absorb most of the adaptation energy, thereby (i) more likely to disrupt previously acquired knowledge and (ii) making the update more vulnerable to interference from subsequent tasks. To enable explicit balance among components, we decouple the magnitude of the task update from its directional structure and formulate it as a constrained optimization problem on a restricted Stiefel manifold. We address this problem using a
    
[^367]: 为什么在Adam优化器中 $\beta_1 = \beta_2$ 在动力学上是特殊的

    Why $\beta_1 = \beta_2$ Is Dynamically Special in Adam

    [https://arxiv.org/abs/2601.21739](https://arxiv.org/abs/2601.21739)

    本文揭示了Adam优化器中 $\beta_1 = \beta_2$ 在动力学上特殊的具体机制：连续时间极限下，归一化更新中与两个记忆时间差成正比的幅度滞后项恰好在两参数相等时消失，使得对角线区域成为结构上不存在失配诱发响应的唯一情形。

    

    Adam优化器在大规模训练的核心地位已持续近十年，但其两个动量参数的作用仍然知之甚少。近期研究表明，将 $\beta_{1}=\beta_{2}$ 绑定取相同值时，即使把两个记忆尺度合并为一个，Adam依然能保持其强大性能，这引出了一个基本问题：当两个记忆被绑定时，动力学上究竟有什么变得特殊？我们识别出了一个具体的机制。在连续时间极限下，每个归一化更新坐标可以分解为一个符号分量、一个与两个记忆时间之差成正比的显式幅度滞后项，以及额外的过渡项、曲率项和非线性比率项。这一滞后通道恰好在 $\beta_{1}=\beta_{2}$ 时消失，使得对角线（两参数相等）成为这种失配所引起的响应在结构上不存在的唯一区域。在真实训练梯度上进行的全历史离散分解也恢复了这种组成上的变化：绑定后的更新以符……

    arXiv:2601.21739v3 Announce Type: replace-cross  Abstract: Adam has been at the core of large-scale training for almost a decade, yet the role of its two momentum parameters remains poorly understood. Recent work shows that tying $\beta_{1}=\beta_{2}$ can preserve Adam's strong performance despite collapsing two memory scales into one, raising a basic question: what becomes dynamically special when the memories are tied? We identify a concrete mechanism. In the continuous-time limit, each normalized-update coordinate decomposes into a sign component, an explicit magnitude-lag term proportional to the difference between the two memory times, and additional transition, curvature, and nonlinear ratio terms. This lag channel vanishes exactly when $\beta_{1}=\beta_{2}$, making the diagonal the unique regime in which this mismatch-induced response is structurally absent. A full-history discrete decomposition on real training gradients recovers this change in composition: tied updates are sig
    
[^368]: 激光干涉测量作为稳健的神经形态机器学习平台

    Laser interferometry as a robust neuromorphic platform for machine learning

    [https://arxiv.org/abs/2601.18047](https://arxiv.org/abs/2601.18047)

    该论文提出仅利用线性光学资源（场位移与干涉测量）构建光学神经网络，通过相移编码实现所需的非线性，支持原位推理与训练，并对光子损失表现出极强的鲁棒性。

    

    我们提出了一种仅使用线性光学资源（即作用于光相干态的场位移和干涉测量）来实现光学神经网络的方法。神经网络学习所需的非线性通过对输入进行相移编码来实现，与以往关于原位（in situ）推理的方案和演示相比，这使得实验实现大为简化。除了原位推理之外，该方法还能通过利用参数移位法或物理反向传播等成熟技术，直接从线性光学电路的测量结果中提取梯度，从而实现原位训练。我们还研究了光子损失的影响，发现该模型对此具有很强的鲁棒性。

    arXiv:2601.18047v5 Announce Type: replace-cross  Abstract: We present a method for implementing an optical neural network using only linear optical resources, namely field displacement and interferometry applied to coherent states of light. The nonlinearity required for learning in a neural network is realized via an encoding of the input into phase shifts allowing for far more straightforward experimental implementation compared to previous proposals for, and demonstrations of, $\textit{in situ}$ inference. Beyond $\textit{in situ}$ inference, the method enables $\textit{in situ}$ training by utilizing established techniques like parameter shift methods or physical backpropagation to extract gradients directly from measurements of the linear optical circuit. We also investigate the effect of photon losses and find the model to be very resilient to these.
    
[^369]: 用于信道估计的混合Mamba-注意力神经架构

    Hybrid Mamba-Attention Neural Architecture for Channel Estimation

    [https://arxiv.org/abs/2601.17108](https://arxiv.org/abs/2601.17108)

    该论文提出一种采用双向选择性扫描定制Mamba模块的混合Mamba-注意力神经架构，能够高效处理大规模OFDM子载波信道估计，以更少的参数和更低的复杂度实现优于基线方法的性能。

    

    本文提出了一种混合Mamba-注意力神经架构来实现信道估计，特别适用于具有大量子载波的正交频分复用（OFDM）配置。通过引入定制的Mamba模块，所提出的方案能够高效地处理大规模子载波信道估计，同时有效捕获这些子载波之间的长距离依赖关系。与传统的Mamba不同，本文实现了双向选择性扫描以实现信息的双向传播，因为不同子载波处的信道增益本质上相互关联。此外，定制Mamba模块的集成使得该方案的复杂度低于完全基于Transformer的架构。在3GPP信道上的仿真结果表明，与其他基线方法相比，所提出的方案以更少的参数实现了更好的性能。

    arXiv:2601.17108v4 Announce Type: replace-cross  Abstract: This paper proposes a hybrid Mamba-attention neural architecture to achieve channel estimation, particularly for orthogonal frequency-division multiplexing (OFDM) configurations with a large number of subcarriers. By incorporating a custom Mamba module, the proposed solution handles large-scale subcarrier channel estimation efficiently while capturing long-distance dependencies among these subcarriers effectively. Unlike the conventional Mamba, this paper implements a bidirectional selective scan to enable information propagation from both directions, because channel gains at different subcarriers are inherently correlated to others. Furthermore, the integration of the customized Mamba results in lower complexity than fully transformer-based architectures. Simulation results on the 3GPP channel demonstrate that compared to other baseline methods, the proposed solution achieves improved performance with fewer parameters.
    
[^370]: 先验失配下即插即用近端梯度下降的新收敛性分析

    A New Convergence Analysis of Plug-and-Play Proximal Gradient Descent Under Prior Mismatch

    [https://arxiv.org/abs/2601.09831](https://arxiv.org/abs/2601.09831)

    该论文首次证明了先验失配条件下即插即用近端梯度下降的收敛性，去除了多个严格且无法验证的假设，并证明等变PnP可降低误差方差并收紧收敛界。

    

    在本工作中，我们为即插即用近端梯度下降（PnP-PGD）在先验失配情况下提供了新的收敛理论，其中去噪器在与当前推断任务不同的数据分布上进行训练。据我们所知，这是首个在先验失配条件下对PnP-PGD的收敛性证明。与现有的PnP算法理论结果相比，我们的新结果去除了若干限制性强且无法验证的假设。此外，我们在先验失配设定下推导了等变即插即用（EPnP）的收敛理论，证明EPnP能够降低误差方差并明确地收紧收敛界。

    arXiv:2601.09831v3 Announce Type: replace  Abstract: In this work, we provide a new convergence theory for plug-and-play proximal gradient descent (PnP-PGD) under prior mismatch where the denoiser is trained on a different data distribution to the inference task at hand. To the best of our knowledge, this is the first convergence proof of PnP-PGD under prior mismatch. Compared with the existing theoretical results for PnP algorithms, our new results removed the need for several restrictive and unverifiable assumptions. Moreover, we derive the convergence theory for equivariant PnP (EPnP) under the prior mismatch setting, proving that EPnP reduces error variance and explicitly tightens the convergence bound.
    
[^371]: 学习重构：利用设备状态选择合适的受限编码方案

    Learning to Reconfigure: Using Device Status to Select the Right Constrained Coding Scheme

    [https://arxiv.org/abs/2512.21396](https://arxiv.org/abs/2512.21396)

    本文提出不再依赖预定时间戳，而是根据设备实际状态动态选择合适的LOCO受限编码方案，从而实现TDMR存储设备的可重构编码并延长设备寿命。

    

    在数据革命的时代，现代存储或传输系统通常需要不同级别的保护。例如，用于在现代存储系统中当设备处于全新状态时加固数据的编码技术，不能与设备老化后所使用的编码技术相同。因此，提供可重构的编码方案并设计一种有效执行这种重构的方法，是延长设备寿命的关键。我们专注于新兴的二维磁记录（TDMR）技术的受限编码方案。最近，我们针对TDMR设备寿命的各个阶段设计了高效的词典序受限（LOCO）编码方案，重点在于消除隔离模式，并证明了使用这些方案可以带来显著的性能增益。LOCO码天然具有可重构性，我们在本工作中充分利用了这一特性。基于预定时间戳的重构方式，即……（摘要原文在此处截断）

    arXiv:2512.21396v2 Announce Type: replace-cross  Abstract: In the age of data revolution, a modern storage~or transmission system typically requires different levels of protection. For example, the coding technique used to fortify data in a modern storage system when the device is fresh cannot be the same as that used when the device ages. Therefore, providing reconfigurable coding schemes and devising an effective way to perform this reconfiguration are key to extending the device lifetime. We focus on constrained coding schemes for the emerging two-dimensional magnetic recording (TDMR) technology. Recently, we have designed efficient lexicographically-ordered constrained (LOCO) coding schemes for various stages of the TDMR device lifetime, focusing on the elimination of isolation patterns, and demonstrated remarkable gains by using them. LOCO codes are naturally reconfigurable, and we exploit this feature in our work. Reconfiguration based on predetermined time stamps, which is what 
    
[^372]: DiffusionBrowser：基于多分支解码器的交互式扩散预览

    DiffusionBrowser: Interactive Diffusion Previews via Multi-Branch Decoders

    [https://arxiv.org/abs/2512.13690](https://arxiv.org/abs/2512.13690)

    DiffusionBrowser 是一种轻量级读取器，可在冻结的视频扩散模型的任意去噪时间步和 transformer 块处快速生成 RGB 与场景内在预览（不到一秒且不改变原始轨迹），让用户无需等待完整生成即可交互式地观察中间结果，并揭示了中间特征“空间叠加”的现象。

    

    视频扩散模型在漫长的去噪轨迹过程中几乎不提供中间反馈，因此用户往往要等到完整样本计算完成后才发现不想要的场景或运动。我们提出了 DiffusionBrowser，这是一种面向冻结视频扩散模型的轻量级读取器，可在任意去噪时间步和 transformer 块处展示 RGB 及场景内在属性的预览。对于四秒长的视频，基于特征的预览推理耗时不到一秒，且不会改变原始去噪轨迹。我们发现中间特征在早期就已在语义和几何上具有信息量，即使它们仍然与运动、位置或几何上的其他可能性保持兼容——我们将这一现象称为“空间叠加”。确定性的 MSE 读取器会将这些可能性平均为模糊或不一致的预测；而寻求众数的损失函数则能产生清晰的预测，但该预测可能与最终输出不一致。

    arXiv:2512.13690v2 Announce Type: replace-cross  Abstract: Video diffusion models provide little intermediate feedback during their long denoising trajectories, so users often discover an unwanted scene or motion only after computing the complete sample. We present DiffusionBrowser, a lightweight readout for frozen video diffusion models that exposes RGB and scene-intrinsic previews at arbitrary denoising timesteps and transformer blocks. For a four-second video, preview inference from features takes under one second and leaves the original trajectory unchanged. We find that intermediate features become semantically and geometrically informative early, even while remaining compatible with alternatives in motion, position, or geometry---a phenomenon we call spatial superposition. A deterministic MSE readout averages these alternatives into blurry or inconsistent predictions. A mode-seeking loss produces a sharp prediction, but one that may disagree with the eventual output. DiffusionBro
    
[^373]: 静息神经元，活跃洞见：借助自发性增强大语言模型激活剪枝的鲁棒性

    Resting Neurons, Active Insights: Robustifying Activation Pruning in LLMs via Spontaneity

    [https://arxiv.org/abs/2512.12744](https://arxiv.org/abs/2512.12744)

    提出受生物自发神经活动启发的“自发神经元”（SPON）机制，通过注入可学习的输入无关激活向量作为表征锚点并匹配稠密模型分布，解决了高稀疏度下激活剪枝引发的表征不稳定问题，从而在不增加推理开销的前提下显著提升大语言模型推理加速的鲁棒性。

    

    激活剪枝通过选择性地抑制隐藏激活，为大语言模型（LLM）推理加速提供了一条极具吸引力的途径，然而现有方法在高稀疏度下会出现严重的准确率下降。我们证明这种失败源于表征不稳定性：*激活稀疏性破坏了预训练期间学习到的输入相关激活，导致隐藏状态产生分布偏移。* 我们通过将激活稀疏性重新构建为一个表征对齐问题来解决这一难题，并提出了受生物系统自发神经活动启发的轻量级机制——**自发神经元**。SPON 注入一小组可学习的、与输入无关的激活向量，作为稀疏计算的持久表征锚点。这些向量通过与稠密模型的分布匹配进行训练，训练完成后可被吸收进偏置项中，带来的推理开销几乎可以忽略不计。

    arXiv:2512.12744v5 Announce Type: replace  Abstract: Activation pruning offers a compelling route to accelerate large language model (LLM) inference by selectively suppressing hidden activations, yet existing approaches exhibit severe accuracy degradation at high sparsity. We show that this failure stems from representational instability: *activation sparsity disrupts input-dependent activation learned during pretraining, inducing distribution shifts in hidden states.* We address this issue by reframing activation sparsity as a representational alignment problem and introducing **Spontaneous Neurons (SPON)**, a lightweight mechanism inspired by spontaneous neural activity in biological systems. SPON injects a small set of learnable, input-independent activation vectors that act as persistent representational anchors for sparse computation. These vectors are trained via distribution matching to the dense model and can be absorbed into bias terms after training, incurring negligible infe
    
[^374]: SPIKE：用于求解双曲守恒律的稳定物理信息核演化方法

    SPIKE: Stable Physics-Informed Kernel Evolution Method for Solving Hyperbolic Conservation Laws

    [https://arxiv.org/abs/2510.18266](https://arxiv.org/abs/2510.18266)

    SPIKE方法通过将再生核表示与幅值和节点的正则化演化相结合，并借助线性复杂度的插值优化框架求解，实现了无粘双曲守恒律中激波的高效稳定捕捉。

    

    我们提出了稳定物理信息核演化（SPIKE）方法，用于无粘双曲守恒律的数值计算。SPIKE通过强形式残差最小化来捕捉尖锐过渡，它将再生核表示与其幅值和节点的正则化演化相结合。Tikhonov正则化在激波形成过程中提供了平滑过渡机制。由此产生的参数优化问题通过Optimize via Interpolation框架求解，该框架将其转化为具有线性计算复杂度的正定块三对角系统。为解释激波捕捉机制，我们针对标量演化建立了幅值界，并量化了光滑区域的特征跟随行为，同时通过形式化的锐层分析解释了所观察到的集体Rankine–Hugoniot运动。数值实验表明误差随网格加密而递减，并展现出鲁棒性（原文摘要在此处截断）。

    arXiv:2510.18266v2 Announce Type: replace-cross  Abstract: We introduce the Stable Physics-Informed Kernel Evolution (SPIKE) method for numerical computation of inviscid hyperbolic conservation laws. SPIKE captures sharp transitions through strong-form residual minimization by combining a reproducing-kernel representation with regularized evolution of its amplitudes and knots. Tikhonov regularization provides a smooth transition mechanism through shock formation. The resulting parameter optimization is solved through the Optimize via Interpolation framework, which converts it into a positive-definite block tridiagonal system with linear computational cost. To explain the shock-capturing mechanism, we establish amplitude bounds for the scalar evolution and quantify characteristic following in smooth regions, while a formal sharp-layer analysis accounts for the observed collective Rankine--Hugoniot motion. Numerical experiments demonstrate decreasing errors under refinement, robustness o
    
[^375]: Justitia：通过选择性优待实现任务并行LLM智能体的公平高效调度

    Justitia: Fair and Efficient Scheduling of Task-parallel LLM Agents with Selective Pampering

    [https://arxiv.org/abs/2510.17015](https://arxiv.org/abs/2510.17015)

    Justitia通过在理想公平共享下依据完成顺序选择性优待智能体，结合以内存为中心的成本量化、轻量级成本预测和基于虚拟时间的公平排队算法，实现了任务并行LLM智能体的公平高效调度，在保证最坏情况延迟的同时提升整体性能。

    

    LLM智能体通常由并行的推理任务组成，被广泛用于解决现实世界中的问题。在共享GPU服务器上服务这类任务并行的LLM智能体时，调度器需要在保证最坏情况下性能的同时实现智能体的快速完成。围绕这一目标，我们的洞察是：在理想化的公平共享下，根据智能体的完成顺序有选择地对其加以优待。我们设计了Justitia，一个面向任务并行LLM智能体的公平且高效的调度器。鉴于内存是LLM服务中普遍存在的瓶颈，Justitia以内存为中心的方式量化智能体的真实成本。它还采用一种轻量级且准确的方法来预测智能体成本。最后，Justitia采用基于虚拟时间的公平排队算法来提升整体性能，并保证最坏情况下的延迟。我们在vLLM之上实现了Justitia，涉及多种智能体的实验结果表明，它能够显著……（摘要原文在此处截断）

    arXiv:2510.17015v3 Announce Type: replace-cross  Abstract: LLM agents, which often comprise parallel inference tasks, are commonly adopted to solve real-world problems. When serving such task-parallel LLM agents in shared GPU servers, the scheduler is expected to attain fast agent completion with guaranteed worst-case performance. For that objective, our insight is to selectively pamper agents based on their completion order under idealized fair-sharing. We design Justitia, a fair and also efficient scheduler for task-parallel LLM agents. Noticing that memory is prevalently a bottleneck in LLM serving, Justitia quantifies the true agent cost in a memory-centric manner. It also adopts a light-weight yet accurate method to predict agent costs. Finally, Justitia adopts a virtual-time based fair queuing algorithm to improve the overall performance with guaranteed worst-case delay. We have implemented Justitia atop vLLM, and experimental results involving diverse agents show that it can sub
    
[^376]: Z0-Inf：面向数据影响的零阶近似方法

    Z0-Inf: Zeroth Order Approximation for Data Influence

    [https://arxiv.org/abs/2510.11832](https://arxiv.org/abs/2510.11832)

    该论文提出 Z0-Inf，一种高效的零阶数据影响近似方法，以极小的时间和内存开销实现了比现有方法更高的（自）影响估计精度，且同时适用于可微与不可微损失函数，尤其适合大语言模型场景。

    

    影响函数是衡量训练点对模型预测影响的一种常用工具；尤其是自影响（即量化训练点对自身影响的程度），在数据选择和离群点检测等场景中有着广泛应用。然而，由于精度不足或计算成本过高，影响函数在大语言模型（LLM）等现代模型中的应用受到了严重限制：现有的大多数算法要么精度很低，要么需要计算梯度或逆 Hessian 矩阵的近似，这对于大型模型来说代价极高。在这项工作中，我们提出了一种高效的数据影响零阶近似方法，其所需的时间和内存开销仅为以往方法的一小部分，并且同时适用于可微和不可微的损失函数。我们证明，除了计算上的优势之外，该方法在估计影响方面还能带来更优的精度。（摘要原文在此处截断）

    arXiv:2510.11832v2 Announce Type: replace  Abstract: Influence functions are a popular tool for measuring the impact of a training point on a model's prediction; in particular, self-influence, which quantifies the influence of a training point on itself, has found many uses such as data selection and outlier detection. However, the use of influence functions has been severely limited in modern models such as LLMs due to their low accuracy or high computational cost: most existing algorithms are either highly inaccurate, or require computing gradients or approximations to inverse Hessians, which can be prohibitive for large models. In this work, we introduce a highly efficient zeroth-order approximation to data influence that requires only a fraction of the time and memory footprint of previous methods and is applicable to both differentiable and non-differentiable loss functions. We demonstrate that in addition to its computational advantage, our method delivers superior accuracy in es
    
[^377]: MCGM：用于分子能量预测的元素引导跨尺度通信

    MCGM: Element-Guided Cross-Scale Communication for Molecular Energy Prediction

    [https://arxiv.org/abs/2509.22028](https://arxiv.org/abs/2509.22028)

    该论文提出基于元素引导的多阶段聚类全局建模方法（MCGM-E），让分子内同种元素的原子将局部特征汇集到持久组状态中以捕获长程依赖，在OE62数据集上将SchNet的分子能量预测误差降低了15%。

    

    几何图神经网络根据原子种类和三维坐标来预测分子能量。然而，在严格的局部消息传递机制下，信息必须通过逐次更新才能传递到远处的原子，这使得长程依赖关系难以学习。我们提出了多阶段聚类全局建模方法（MCGM），其基于元素的变体（MCGM-E）允许分子内相同元素的原子将其局部特征汇集到一个持久的组状态中，并在后续层中加以利用。在OE62数据集上进行的三次独立训练实验中，将MCGM-E添加到SchNet后，测试能量的平均绝对误差从73.99 meV降至62.86 meV（降低15.0%），而相同规模的固定随机分组仅达到73.03 meV。

    arXiv:2509.22028v2 Announce Type: replace  Abstract: Geometric graph neural networks predict molecular energies from atomic species and three-dimensional coordinates. With strictly local message passing, however, information must travel through successive updates to reach distant atoms, which can make long-range dependencies difficult to learn. We introduce Multi-Stage Clustered Global Modeling (MCGM), whose element-based variant (MCGM-E) lets atoms of the same element within a molecule pool their local features into a persistent group state and draw on it in subsequent layers. Across three training seeds on OE62, adding MCGM-E to SchNet reduces the mean absolute error in test energies from 73.99 to 62.86 meV (15.0%), while fixed random groups of the same sizes yield 73.03 meV.
    
[^378]: 通过算法复杂度量化AI推理能力：算法的有限精度ReLU-MLP表示

    AI Reasoning Capabilities Quantified via Algorithmic Complexity: Finite-Precision ReLU-MLP Representations of Algorithms

    [https://arxiv.org/abs/2508.18526](https://arxiv.org/abs/2508.18526)

    本文提出“神经编译定理”，证明任何基于布尔逻辑、热带、代数和排序等基本运算构建的有限精度算法电路都可被一个ReLU多层感知机精确表示，其神经元数量、深度和宽度分别与电路的门数量、串行和并行时间复杂度成正比，从而通过算法复杂度量化了神经网络完美训练后所能执行的推理能力。

    

    当代AI研究中的一个重大开放问题是：如何量化经过完美训练的神经网络所能执行的推理形式。本文通过将推理任务解释为编译基于基本运算构建的算法/电路来回答这一问题，这些基本运算包括一阶布尔逻辑运算、热带（max/min）运算、代数运算 $(+,\times,\div)$ 以及排序运算 $(<,=)$。我们的主要成果是一个“神经编译定理”（neural compilation theorem），该定理表明：任何在有限精度下计算某函数的电路 $\mathcal{C}$ 都可以被一个同等精度级别的ReLU-MLP $\Phi$ 精确表示，且 $\Phi$ 所使用的神经元数量与 $\mathcal{C}$ 中的门数量大致相同。类似地，$\Phi$ 的深度和宽度与 $\mathcal{C}$ 的串行和并行时间复杂度成正比。关键的是，我们的构造性证明技术将 $\mathcal{C}$ 的每个子电路结构一一映射到 $\Phi$ 中，从而确保了可解释性。

    arXiv:2508.18526v3 Announce Type: replace  Abstract: A major open question in contemporary AI research is how to quantify the forms of reasoning neural networks can perform when perfectly trained. This paper answers this by interpreting reasoning tasks as compiling algorithms/circuits built on elementary operations, including first-order Boolean logical, tropical (max/min), algebraic $(+,\times,\div)$, and ordering ($<,=$) operations.   Our main result is a ``neural compilation theorem'' showing that any such circuit $\mathcal{C}$ computing a function at finite precision can be exactly represented by a ReLU-MLP $\Phi$ at the same level of precision, using roughly the same number of neurons as there are gates in $\mathcal{C}$. Similarly, the depth and width of $\Phi$ are proportional to the in-line and parallel time complexity of $\mathcal{C}$. Critically, our constructive proof technique mirrors each sub-circuit structure of $\mathcal{C}$ in $\Phi$, ensuring the \textit{interpretabilit
    
[^379]: 微型交通中的机器学习：数据集、技术与应用的系统综述

    Machine Learning in Micromobility: A Systematic Review of Datasets, Techniques, and Applications

    [https://arxiv.org/abs/2508.16135](https://arxiv.org/abs/2508.16135)

    本综述系统梳理了2019至2024年间95项研究，从数据集特征、机器学习技术及应用场景三个维度对微型交通领域的研究现状进行了结构化总结。

    

    微型交通系统包括自行车、电动自行车和电动滑板车等轻型低速车辆，已成为城市交通的重要组成部分，具有缓解交通拥堵、空气污染和高昂交通成本的潜力。微型交通的成功应用需要对复杂系统进行优化，以提升运营效率、减轻环境影响并保障用户安全。机器学习方法在这些系统中被越来越多地用于支持预测和决策。现有综述在微型交通数据集、机器学习方法和应用场景的覆盖范围上各不相同。本综述综合了2019年1月至2024年7月的95项研究，对微型交通领域的数据集、机器学习技术及其应用进行了结构化梳理。具体而言，我们收集并分析了微型交通相关数据集的空间、时间和特征属性……

    arXiv:2508.16135v2 Announce Type: replace-cross  Abstract: Micromobility systems, which include lightweight and low-speed vehicles such as bicycles, e-bikes, and e-scooters, have become an important part of urban transportation, with the potential to address traffic congestion, air pollution, and high transportation costs. Successful utilisation of micromobility requires optimisation of complex systems for operational efficiency, environmental impact mitigation, and user safety. Machine Learning (ML) methods are increasingly used to support prediction and decision-making in these systems. Existing reviews differ in their coverage of micromobility datasets, ML methods, and application settings. This review synthesises 95 studies from January 2019 to July 2024, providing a structured review of datasets, ML techniques, and their applications in micromobility. Specifically, we collect and analyse micromobility-related datasets in terms of their spatial, temporal, and feature-based characte
    
[^380]: 扩散规划中实现组合泛化需要什么？

    What Do You Need for Compositional Generalization in Diffusion Planning?

    [https://arxiv.org/abs/2505.18083](https://arxiv.org/abs/2505.18083)

    该研究揭示平移等变性与局部感受野是扩散规划器实现组合泛化的两大关键特性，并据此提出了一种兼具组合性与计算高效性的新架构Eq-Net。

    

    在策略学习中，拼接与组合泛化指的是策略能够将所训练数据的子轨迹拼接起来，从而生成新颖且多样化行为的能力。虽然拼接是离线强化学习的一项优势，但近期的生成式行为克隆（BC）方法在拼接能力上也表现出色。然而，其背后的主要因素尚不清楚，这阻碍了能够通过设计可靠实现拼接的新算法的发展。我们聚焦于纯粹通过生成式行为克隆训练的扩散规划器，发现有两个特性是组合能力的关键促成因素：平移等变性和局部感受野。我们利用这些特性来解释现有基于扩散规划的生成式行为克隆方法中的数据增强、数据规模扩展和推理选择。基于这些发现，我们开发了Eq-Net，这是一种新的扩散规划器架构，能够在保持计算高效的同时实现组合性。

    arXiv:2505.18083v4 Announce Type: replace  Abstract: In policy learning, stitching and compositional generalization refer to the extent to which the policy is able to piece together sub-trajectories of data it is trained on to generate new and diverse behaviours. While stitching is a strength of offline reinforcement learning, recent generative behavioural cloning (BC) methods have also shown proficiency at stitching. Yet, the main factors behind this are poorly understood, hindering the development of new algorithms that can reliably stitch by design. Focusing on diffusion planners trained purely via generative BC, we find two properties are key enablers of composition: shift equivariance and local receptive fields. We use these properties to explain data augmentation, data scaling, and inference choices in existing generative BC methods based on diffusion planning. We use our findings to develop Eq-Net, a new architecture for diffusion planners that enables compositionality while bei
    
[^381]: 基础模型需要数字孪生表示

    Foundation Models Need Digital Twin Representations

    [https://arxiv.org/abs/2505.03798](https://arxiv.org/abs/2505.03798)

    本论文提出基础模型应采用以结果为导向的数字孪生表示替代当前的token表示，以克服统计相关性学习在跨模态语义一致性、细粒度时空动态捕捉和因果推理方面的固有局限性。

    

    当前的基础模型（FMs）依赖于将连续的真实世界多模态数据直接碎片化为离散token的表示方式。这限制了基础模型仅能通过统计相关性来学习真实世界的知识和关系，而无法利用显式的领域知识。因此，当前的基础模型在跨模态保持语义一致性、捕捉细粒度的时空动态以及执行因果推理方面存在困难。这些局限性无法通过简单地扩大模型规模或扩充数据集来克服。本观点论文认为，机器学习社区应当考虑采用数字孪生（DT）表示——即以结果为导向（面向特定目的）的数字表示，作为数字孪生（维护目标实体的同步化、必要简化表示的软件系统）的构建模块——来替代当前的token表示。

    arXiv:2505.03798v2 Announce Type: replace-cross  Abstract: Current foundation models (FMs) rely on token representations that directly fragment continuous real-world multimodal data into discrete tokens. They limit FMs to learning real-world knowledge and relationships purely through statistical correlation rather than leveraging explicit domain knowledge. Consequently, current FMs struggle with maintaining semantic coherence across modalities, capturing fine-grained spatial-temporal dynamics, and performing causal reasoning. These limitations cannot be overcome by simply scaling up model size or expanding datasets. This perspective paper argues that the machine learning community should consider digital twin (DT) representations, which are outcome-driven (purpose-specific) digital representations that serve as building blocks of digital twins, i.e., software systems that maintain synchronized, necessarily reductive representations of a target entity, as an alternative to the token rep
    
[^382]: 数据特征间关系的一种新方法——基于对数学、技术与因果方法论的全面考察

    A novel approach to the relationships between data features -- based on comprehensive examination of mathematical, technological, and causal methodology

    [https://arxiv.org/abs/2502.15838](https://arxiv.org/abs/2502.15838)

    该论文提出收敛融合范式（CFP）理论，通过引入希尔伯特空间与后向因果，将数据特征关系重新解释为涌现结构，为反事实推理和因果建模中的共同原因问题提供了更精确、更全面的解决方案。

    

    人工智能（AI）的快速发展引发了对透明度、问责性和可解释性的担忧，反事实推理已成为解决这些问题的关键方法之一。然而，当前的数学、技术和因果方法论依赖于外部化技术，将特征关系在单一坐标空间内进行标准化处理，这往往会扭曲特征间内在的相互作用。本研究提出了收敛融合范式（CFP）理论，这是一个整合数学、技术与因果三种视角的框架，旨在对特征关系进行更精确、更全面的分析。CFP理论引入了希尔伯特空间和后向因果（backward causation），将特征关系重新解释为涌现结构，为因果建模中的一个根本性挑战——共同原因问题——提供了潜在的解决方案。从数学—技术视角出发，该方法利用了黎曼（几何）……

    arXiv:2502.15838v2 Announce Type: replace  Abstract: The expansion of artificial intelligence (AI) has raised concerns about transparency, accountability, and interpretability, with counterfactual reasoning emerging as a key approach to addressing these issues. However, current mathematical, technological, and causal methodologies rely on externalization techniques that normalize feature relationships within a single coordinate space, often distorting intrinsic interactions. This study proposes the Convergent Fusion Paradigm (CFP) theory, a framework integrating mathematical, technological, and causal perspectives to provide a more precise and comprehensive analysis of feature relationships. CFP theory introduces Hilbert space and backward causation to reinterpret the feature relationships as emergent structures, offering a potential solution to the common cause problem -- a fundamental challenge in causal modeling. From a mathematical -- technical perspective, it utilizes a Riemannian
    
[^383]: 生成模型中数据生成的一种新颖方法

    A novel approach to data generation in generative model

    [https://arxiv.org/abs/2502.10092](https://arxiv.org/abs/2502.10092)

    本文提出收敛融合范式（CFP）理论这一新颖几何框架，通过伴随质变的维度扩展重新定义生成模型的数据生成过程，从而解决可识别性问题和LLM幻觉等关键挑战。

    

    变分自编码器（VAE）和其他生成模型被广泛应用于人工智能领域以合成新数据。然而，当前的方法依赖于欧几里得几何假设和统计近似，无法捕捉数据生成的结构性和涌现性特征。本文提出了收敛融合范式（CFP）理论，这是一种新颖的几何框架，通过整合伴随质变的维度扩展来重新定义数据生成。通过修改潜在空间几何以与涌现的高维结构相互作用，CFP理论解决了可识别性问题以及大型语言模型（LLM）中幻觉等意外伪影等关键挑战。CFP理论基于两个关键的概念假设，重新定义了生成模型如何构建数据与算法之间的关系。通过CFP理论的视角，我们对（摘要截断）

    arXiv:2502.10092v2 Announce Type: replace-cross  Abstract: Variational Autoencoders (VAEs) and other generative models are widely employed in artificial intelligence to synthesize new data. However, current approaches rely on Euclidean geometric assumptions and statistical approximations that fail to capture the structured and emergent nature of data generation. This paper introduces the Convergent Fusion Paradigm (CFP) theory, a novel geometric framework that redefines data generation by integrating dimensional expansion accompanied by qualitative transformation. By modifying the latent space geometry to interact with emergent high-dimensional structures, CFP theory addresses key challenges such as identifiability issues and unintended artifacts like hallucinations in Large Language Models (LLMs). CFP theory is based on two key conceptual hypotheses that redefine how generative models structure relationships between data and algorithms. Through the lens of CFP theory, we critically ex
    
[^384]: k-SAT 的单样本学习

    One-Shot Learning for k-SAT

    [https://arxiv.org/abs/2502.07135](https://arxiv.org/abs/2502.07135)

    本文研究了能否从单个满足赋值样本中高效学习 k-SAT 公式的温度参数 β 的问题，探讨并改进了单样本学习的可行性阈值条件。

    

    考虑一个 k-SAT 公式 Φ，其中每个变量最多出现 d 次，并设 σ 是 Φ 的一个满足赋值，该赋值按与 e^(βm(σ)) 成正比的概率采样得到，其中 m(σ) 是被设为真的变量个数，β 是一个实参数。给定 Φ 和 σ，我们能否高效地学习 β 的值？这一问题属于近期关于马尔可夫随机场单样本学习的研究方向。本文所考虑的 k-SAT 设定最近由 Galanis、Kalavasis 和 Kandiros（SODA'24）研究过，他们证明了当大致满足 d ≤ 2^(k/6.45)（当 β→0 时）时单样本学习是可行的，而当 d ≥ (k+1)2^(k-1) 时则不可行。关键在于，他们的不可行性结果依赖于不可满足实例的存在性，因此除了 d 上的差距之外，还留下了一个悬而未决的问题：单样本学习的可行性阈值究竟是由什么决定的。

    arXiv:2502.07135v4 Announce Type: replace-cross  Abstract: Consider a $k$-SAT formula $\Phi$ where every variable appears at most $d$ times, and let $\sigma$ be a satisfying assignment of $\Phi$ sampled proportionally to $e^{\beta m(\sigma)}$ where $m(\sigma)$ is the number of variables set to true and $\beta$ is a real parameter. Given $\Phi$ and $\sigma$, can we learn the value of $\beta$ efficiently?   This problem falls into a recent line of work about single-sample (``one-shot'') learning of Markov random fields. The $k$-SAT setting we consider here was recently studied by Galanis, Kalavasis, and Kandiros (SODA'24), who showed that single-sample learning is possible when roughly $d\leq 2^{k/6.45}$ (as $\beta\to0$) and impossible when $d\geq (k+1) 2^{k-1}$. Crucially, for their impossibility results they used the existence of unsatisfiable instances which, aside from the gap in $d$, left open the question of whether the feasibility threshold for one-shot learning is dictated by the
    
[^385]: 基于机器学习模型的边际与条件重要性度量及其与条件平均处理效应的关系

    Marginal and Conditional Importance Measures from Machine Learning Models and Their Relationship with Conditional Average Treatment Effect

    [https://arxiv.org/abs/2501.16988](https://arxiv.org/abs/2501.16988)

    本文提出了基于真实条件期望函数的边际变量重要性度量（MVIM）和条件变量重要性度量（CVIM）两种模型无关的黑箱模型解释方法，通过偏差-方差分解分析了高相关预测变量下MVIM估计偏差的来源，并探讨了这些重要性度量与条件平均处理效应（CATE）之间的关系。

    

    由于黑箱机器学习模型对数据的强依赖性及其固有的非参数性质，解释此类模型具有很大挑战性。本文通过“边际变量重要性度量”（MVIM）重新引入重要性的概念，这是一种基于真实条件期望函数的、与模型无关的预测变量重要性度量方法。MVIM可以评估预测变量对连续或离散结果的影响。受Breiman（2001）和Fisher等人（2019）的启发，本文提出了一种基于置换的估计方法来估计MVIM。当预测变量高度相关时，MVIM估计量会产生偏差，因为黑箱模型难以在低概率区域进行外推。为解决这一问题，我们研究了MVIM的偏差-方差分解，以理解高相关性条件下偏差的来源与模式。此外，本文还基于Strobl等人（2008）的方法提出了条件变量重要性度量（CVIM）……

    arXiv:2501.16988v3 Announce Type: replace-cross  Abstract: Interpreting black-box machine learning models is challenging due to their strong dependence on data and their inherently non-parametric nature. This paper reintroduces the concept of importance through the ``Marginal Variable Importance Metric" (MVIM), a model-agnostic measure of predictor importance based on the true conditional expectation function. The MVIM evaluates predictors' influence on continuous or discrete outcomes. A permutation-based estimation approach, inspired by \citet{breiman2001random} and \citet{fisher2019all}, is proposed to estimate MVIM. The MVIM estimator is biased when predictors are highly correlated, as black-box models struggle to extrapolate in low-probability regions. To address this, we investigate the bias-variance decomposition of MVIM to understand the source and pattern of the bias under high correlation. A Conditional Variable Importance Metric (CVIM), adapted from \citet{strobl2008condition
    
[^386]: 量化分布偏移对最小范数插值的影响

    Quantifying the effect of distribution shift on minimum norm interpolation

    [https://arxiv.org/abs/2406.13944](https://arxiv.org/abs/2406.13944)

    该论文首次刻画了训练阶段包含少量测试分布样本时，合并最小范数插值在协变量偏移和模型偏移下的偏差与方差，并揭示出低信噪比下增加数据总是有害、高信噪比下满足一定条件时迁移学习才有益的现象。

    

    本文建立了在迁移学习中使用来自不同分布数据时，合并最小范数插值的泛化误差。最小范数插值器作为现代机器学习算法的隐式正则化极限自然产生，先前的工作已经刻画了当训练期间无法获得来自测试分布的样本时它们的分布外风险。然而在许多应用中，训练期间可能可以获得有限数量的测试样本，但最小范数插值在这种情形下的行为仍然知之甚少。我们通过刻画合并最小范数插值在协变量偏移和模型偏移下的偏差与方差来填补这一空白。我们的结果适用于一般的协变量分布。对于模型偏移下的各向同性设计，我们证明当信噪比较低时，添加数据总是有害的。在更高的信噪比下，只要满足一定条件，迁移学习就是有益的。

    arXiv:2406.13944v3 Announce Type: replace-cross  Abstract: This paper establishes the generalization error of pooled min-norm interpolation in transfer learning with data from diverse distributions. Min-norm interpolators arise naturally as implicitly regularized limits of modern machine learning algorithms, and prior work has characterized their out-of-distribution risk when samples from the test distribution are unavailable during training. In many applications, however, a limited number of test samples may be available during training, yet the behavior of min-norm interpolation in this regime remains poorly understood. We address this gap by characterizing the bias and variance of pooled min-norm interpolation under both covariate shift and model shift. Our results hold for general covariate distributions. For isotropic designs under model shift, we show that adding data always hurts when the signal-to-noise ratio (SNR) is low. At higher SNR, transfer learning is beneficial provided
    
[^387]: 超越边独立性的边概率图模型：概念、分析与算法

    Edge Probability Graph Models Beyond Edge Independency: Concepts, Analyses, and Algorithms

    [https://arxiv.org/abs/2405.16726](https://arxiv.org/abs/2405.16726)

    该论文提出超越边独立性假设的边概率图模型，突破了传统随机图模型在理论上无法同时实现高子图密度与高输出变化性的限制，在更好地再现真实世界图常见模式的同时，保留了对图统计量的分析控制能力和图的变化性。

    

    理想的随机图模型（RGM）应当：（i）再现真实世界图中的常见模式（例如幂律度分布、小直径和高聚类系数）；（ii）生成具有变化性的（即彼此不过于相似的）图；（iii）保持对图统计量的计算和控制的可处理性。一类常见的随机图模型（例如 Erdős-Rényi 模型和随机 Kronecker 图）输出边概率，因此我们需要实现（即从中采样）这些输出的边概率来生成图。通常，为了简单性和可处理性，每条边的存在与否被假设为独立确定的。然而，可以证明在边独立的假设下，随机图模型无法同时产生高子图密度和高输出变化性。在本工作中，我们探索超越边独立性的随机图模型，这些模型能够更好地再现常见模式，同时保持对选定图统计量的分析控制，并以重叠度衡量保留图的变化性。在理论层面，我们……

    arXiv:2405.16726v4 Announce Type: replace  Abstract: Desirable random graph models (RGMs) should (i) reproduce common patterns in real-world graphs (e.g., power-law degrees, small diameters, and high clustering), (ii) generate variable (i.e., not overly similar) graphs, and (iii) remain tractable to compute and control graph statistics. A common class of RGMs (e.g., Erdos-Renyi and stochastic Kronecker) outputs edge probabilities, so we need to realize (i.e., sample from) the output edge probabilities to generate graphs. Typically, the existence of each edge is assumed to be determined independently, for simplicity and tractability. However, with edge independency, RGMs provably cannot produce high subgraph densities and high output variability simultaneously. In this work, we explore RGMs beyond edge independence that can better reproduce common patterns while retaining analytical control of selected graph statistics and preserving variability as measured by overlap. Theoretically, we
    
[^388]: 通过熵传输核将未配对点的批次转移算子进行估计

    Transfer Operators from Batches of Unpaired Points via Entropic Transport Kernels

    [https://arxiv.org/abs/2402.08425](https://arxiv.org/abs/2402.08425)

    本文提出了一种通过熵传输核从批次的未配对点估计随机变量$X$和$Y$的联合概率的方法，并在理论上证明了其收敛性质。

    

    本文关注于通过$N$个独立观测块$(\boldsymbol{x}^i,\boldsymbol{y}^i)$（$i=1,\ldots,N$）来估计随机变量$X$和$Y$的联合概率，每个观测块包含$M$个样本$(\boldsymbol{x}^i,\boldsymbol{y}^i) = \bigl((x^i_j, y^i_{\sigma^i(j)}) \bigr)_{j=1}^M$，其中$\sigma^i$表示一个未知的排列，用于对$i.i.d.$采样的对$(x^i_j,y_j^i)$进行重新排序，$j=1,\ldots,M$。这意味着观测块内部样本的顺序是未知的。我们推导了一个最大似然推断函数，并提出了一个可计算的近似方法，并分析了它们的性质。特别是，我们证明了一个$\Gamma$-收敛结果，说明我们可以在块数$N$趋向于无穷大时，从经验近似中恢复出真实的密度。使用熵最优传输核，我们对一类假设空间建模，该空间的密度函数可以最小化推断函数。

    In this paper, we are concerned with estimating the joint probability of random variables $X$ and $Y$, given $N$ independent observation blocks $(\boldsymbol{x}^i,\boldsymbol{y}^i)$, $i=1,\ldots,N$, each of $M$ samples $(\boldsymbol{x}^i,\boldsymbol{y}^i) = \bigl((x^i_j, y^i_{\sigma^i(j)}) \bigr)_{j=1}^M$, where $\sigma^i$ denotes an unknown permutation of i.i.d. sampled pairs $(x^i_j,y_j^i)$, $j=1,\ldots,M$. This means that the internal ordering of the $M$ samples within an observation block is not known. We derive a maximum-likelihood inference functional, propose a computationally tractable approximation and analyze their properties. In particular, we prove a $\Gamma$-convergence result showing that we can recover the true density from empirical approximations as the number $N$ of blocks goes to infinity. Using entropic optimal transport kernels, we model a class of hypothesis spaces of density functions over which the inference functional can be minimized. This hypothesis class is 
    

