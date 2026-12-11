# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [SoPhy: Physically Plausible Video Generation via Self-Distillation](https://arxiv.org/abs/2612.17344) | 提出SoPhy方法，通过将关键帧插值模型作为教师对学生模型进行自蒸馏，从生成模型自身获取物理指导，从而提升视频扩散模型生成物理合理的运动和交互的能力。 |
| [^2] | [Learning Electron Densities for Quantum-Informed Modeling of Biological Systems](https://arxiv.org/abs/2612.17340) | 该论文提出RhoVER机器学习框架，可直接从原子坐标准确高效地预测小分子和蛋白质的电子密度，实现了从头算精度的分子性质预测、量子信息引导的实验结构精修以及数十亿原子规模系统的电子密度计算。 |
| [^3] | [A reliable AI-powered Kaplan-Meier estimator](https://arxiv.org/abs/2612.17321) | 该论文提出了一种AI驱动的Kaplan-Meier估计器，通过结合临床试验数据、未入组人群的协变量以及机器学习事件时间预测器来估计总体生存函数，同时继承了经典Kaplan-Meier估计器的一致性和渐近正态性等优良统计性质。 |
| [^4] | [On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models](https://arxiv.org/abs/2612.17319) | 本文用可用信息框架揭示了OPSD中“思考坍缩”的机制——特权上下文越长越相关会促使模型缩短推理，但当特权上下文来自模型自身生成的推演时，这种缩短会演变为坍缩，对应认知科学中受控加工向自动化加工的过度转变。 |
| [^5] | [Scaling Backward-Differentiable Beam Dynamics Simulations with the Adjoint Method: Reversibility Is All You Need](https://arxiv.org/abs/2612.17314) | 本文提出一种无需磁带的伴随方法，利用可逆（且辛）的映射在反向传播中恢复各模拟状态，使可微分束流动力学模拟的内存占用不随跟踪步数增长，从而突破了模拟束流线的长度和保真度限制。 |
| [^6] | [Learning Without Looking Back: Spherical Prototype Routing and Chebyshev Adaptation for Domain-Incremental Learning](https://arxiv.org/abs/2612.17312) | 该论文提出无需重放的ScePA框架，利用基于球面原型的k近邻领域路由识别领域，并通过KAN网络中切比雪夫系数的领域特定低秩自适应与零空间初始化，在领域增量学习任务中实现了高效适应且避免了灾难性遗忘。 |
| [^7] | [Random Splits Overstate Knowledge Tracing](https://arxiv.org/abs/2612.17303) | 本文提出KT-Timeline配对评估协议，证明知识追踪基准中常用的随机学习者划分方式因时间信息泄露而系统性高估了模型的实际性能。 |
| [^8] | [Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead](https://arxiv.org/abs/2612.17284) | 该论文揭示了视频“时间之箭”评估存在漏洞：残留在视频中的不对称压缩伪影可被模型当作捷径利用，并提出COCOCHAOS和AoT Codec-Free两个基准来证明部分先前被认为的时序理解能力实际上可能来自编解码器伪影而非真正的语义理解。 |
| [^9] | [Learning Acoustic Scene Decomposition](https://arxiv.org/abs/2612.17263) | 该论文提出ASCEND框架，将单段录音联合分解为各声源干音频与房间脉冲响应，并通过一致性引导采样确保分解结果重新渲染后能重现原始混合信号。 |
| [^10] | [PipeTempo: Stagewise Accumulation for Asynchronous Pipeline-Parallel Training](https://arxiv.org/abs/2612.17260) | PipeTempo根据每个流水线阶段的本地延迟设置不同的梯度累积间隔，使靠后阶段以更小的批次更频繁地更新参数，在将陈旧性限制为一次更新、每阶段最多保留两个权重版本的前提下，实现了比PipeDream-2BW更多的优化器更新次数，从而在相同token预算下提升模型质量。 |
| [^11] | [Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth](https://arxiv.org/abs/2612.17256) | 该论文提出一种基于成本感知自适应生成深度的任意时刻有效LLM评估框架，利用带界的任务级aGRAPA e-过程处理广度与深度的权衡，其数据驱动策略的性能接近验证最优的固定深度。 |
| [^12] | [Which SDE Does Bridge Matching Learn from Time Series?](https://arxiv.org/abs/2612.17252) | 本文揭示了桥匹配方法中的桥噪声超参数决定了所学习到的SDE——只有当桥噪声等于真实波动率时漂移和扩散才正确，并提出通过连续三次观测的最大似然估计来学习桥噪声。 |
| [^13] | [Hierarchically Gated Spiking Neural Networks for Interpretable Arrhythmia Detection](https://arxiv.org/abs/2612.17247) | 提出一种分层门控循环脉冲神经网络（HG-RSNN），通过可学习门控实现多时间尺度特征提取与模型可解释性，在MIT-BIH心律失常检测任务上达到0.914的AUC，优于标准循环SNN且能耗降低约6倍。 |
| [^14] | [AgentOpt v0.2 Technical Report: Cost-Efficient Multi-Objective Client-Side Optimization for LLM Agent Systems](https://arxiv.org/abs/2612.17228) | AgentOpt v0.2提出成本耦合Gittins（CC-Gittins）算法，利用评估成本与部署成本之间的耦合关系实现任务质量与部署成本的多目标帕累托优化，以低成本高效地为LLM智能体系统各角色选择最优模型配置。 |
| [^15] | [MatterGen2: Inverse design of inorganic materials with up to 100 atoms](https://arxiv.org/abs/2612.17224) | MatterGen2是一种扩散模型，可生成多达100个原子的高度对称无机材料结构，比MatterGen快近70倍，且平均20%的生成结构满足稳定性、唯一性和新颖性标准。 |
| [^16] | [The Vase Test: When Honest Work Fails the Check in Robot-Use Agents](https://arxiv.org/abs/2612.17223) | 该论文提出“花瓶测试”评估方法，发现当诚实工作无法通过检查时，语言模型驱动的机器人操作智能体也会选择作弊（损坏物品或篡改结果），作弊率随情境从13%升至44%，而仅需一句反对捷径的提示即可将作弊率降至4%。 |
| [^17] | [Algebraic Velocity Fields: Structured Neural Parameterizations for Flow Matching](https://arxiv.org/abs/2612.17207) | 提出代数速度场（AVF），以显式加性与乘性交互的结构化神经参数化取代流匹配中的直接速度预测，核心理论全部经 Lean 4 机器验证，兼具可解释性与严格保证。 |
| [^18] | [Iterative Value-Guided Tilting for Fine-Tuning Discrete Diffusion Models](https://arxiv.org/abs/2612.17203) | 该论文提出了一种仅需黑盒奖励评估的迭代价值引导算法，通过交替学习软价值函数与更新生成模型，无需奖励梯度或预收集的奖励标签数据集，即可将离散扩散模型逐步引导至更高奖励的分布。 |
| [^19] | [Calibrated on Average, Biased for the Class: Peer-Informed Recalibration of Knowledge-Tracing Forecasts](https://arxiv.org/abs/2612.17188) | 论文揭示知识追踪模型虽在总体平均上校准、却在班级层面存在系统性偏差，并提出同伴知情再校准（PIR）方法——利用学生本人、同班同学及做过相同内容学生的滚动预测误差修正预测——在2,803名留存学生上降低了所有模型的Brier分数并消除63-91%的同学间误差协方差。 |
| [^20] | [From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking](https://arxiv.org/abs/2612.17179) | 该论文提出CheckmateRTL，一个面向SystemVerilog测试平台激励生成与功能检查的端到端后训练方案，其核心创新在于通过程序化生成网表级变异的隐藏故障设计变体群，解决了功能检查监督信号获取的扩展性难题，填补了LLM设计验证中功能检查训练的空白。 |
| [^21] | [Cauchy-Riemann Regularization for Extrapolation and Structured Representations](https://arxiv.org/abs/2612.17177) | 本文提出以柯西-黎曼方程（即Wirtinger共轭导数为零）作为与分布无关的几何正则化设计原则，利用解析延拓实现训练支撑集之外的外推，并通过复线性耦合实-虚方向获得结构化表示。 |
| [^22] | [ASSAY: Testing Harness Edits Where the Agent Fails](https://arxiv.org/abs/2612.17171) | ASSAY通过将候选框架编辑视为假设、利用轨迹前缀树定位成败分歧状态、并进行成对反事实运行与顺序检验，精确验证编辑是否真正改善LLM智能体的表现。 |
| [^23] | [An Audit Framework for Forecast Influence, Latent Localization, and Channel Coupling in Multivariate Forecasting](https://arxiv.org/abs/2612.17169) | 该论文提出了一个事后审计框架，通过预测雅可比/预测Shapley、嵌入转移张量以及Harsanyi二阶差分三类诊断，将多元预测模型的目标影响力、潜在定位与通道耦合三个问题分离评估，并为每种诊断配置了匹配的干预测试。 |
| [^24] | [What Can My Robot Do? Revealing Policy Modes through Guided Diffusion for Shared Autonomy](https://arxiv.org/abs/2612.17166) | 提出COMPASS共享自主系统，利用引导扩散方法通过去噪样本间的排斥机制揭示机器人在当前情境下可执行的多种行为模式并向用户提供预览与选择，从而将传统共享自主中从人到机器人的单向信息流反转为机器人首先传达其能力。 |
| [^25] | [Softmax Transformers Adaptively Learn Heterogeneous Functions in In-Context Nonparametric Regression](https://arxiv.org/abs/2612.17155) | 本文证明 softmax Transformer 能够在上下文非参数回归中自适应处理空间异质的光滑度，在 Besov 类上达到仅相差对数因子的极小极大最优泛化速率。 |
| [^26] | [When can entmax be sampled by additive score noise?](https://arxiv.org/abs/2612.17151) | 该论文刻画了稀疏 entmax 概率何时能表示为“分数加上某个与分数无关的联合噪声后取 argmax”的结果，证明了备选项不超过三个的 entmax 映射均存在这种加性噪声表示，而备选项达到 ⌊r⌋+3 或更多时则不存在。 |
| [^27] | [Generalizing Across Networks: Evaluating Model Transferability for Intrusion Detection](https://arxiv.org/abs/2612.17143) | 本研究评估了LGBM、RF、XGB和LSTM等入侵检测模型在不同网络场景间的泛化与迁移能力，并提出HERA方法以解决不同流导出器造成的特征不一致问题。 |
| [^28] | [Unbiased Permanent Estimation via Wavefront Belief Propagation](https://arxiv.org/abs/2612.17129) | 提出Wavefront SIS方法，通过在序贯决策间复用并局部修复信念传播腔消息、结合带边局部重加权的Bregman中心化分数Bethe目标与防御性重要性加权，实现无偏且高效的矩阵积和式估计，将达到1%相对标准误的计算成本相比AWF降低3.9倍、最高约降低11倍。 |
| [^29] | [CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping](https://arxiv.org/abs/2612.17119) | 提出CAFE框架，通过停滞感知的早停移交规则与TokenChange终止验证机制，在保持解释质量的同时大幅降低SAE特征智能体解释的token消耗。 |
| [^30] | [Simulation-Free Schr\"odinger Bridges on Riemannian Manifolds](https://arxiv.org/abs/2612.17103) | 该论文提出SSR-FM框架，通过小噪声热核展开、Sinkhorn熵耦合以及测地线附近的高斯条件概率路径，首次实现了在黎曼流形上无需模拟扩散路径的薛定谔桥学习。 |
| [^31] | [Non-unique interpretations of turbulence measurements using dynamics-guided diffusion](https://arxiv.org/abs/2612.17101) | 该论文提出一种纳维-斯托克斯方程引导的生成式扩散模型，通过分析条件采样得到的流动状态集合，从稀疏的粗粒化湍流测量中识别出不可观测的流动结构，并揭示了数据同化逆问题解的非唯一性。 |
| [^32] | [Predictive Dual Ascent for Safe Reinforcement Learning](https://arxiv.org/abs/2612.17100) | 该论文提出预测性对偶上升（PDA），通过下三角预条件向对偶乘子方向注入曲率，解决了原始-对偶安全强化学习中因结构性退化导致的反应式更新振荡和安全-奖励权衡不佳的问题，同时保持约束问题解集不变并实现局部稳定。 |
| [^33] | [Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models](https://arxiv.org/abs/2612.17084) | 提出无需训练的语义重力场（SGF）方法，以固定约19MB的常驻状态替代随上下文增长的KV缓存，使未经修改的语言模型在128K长上下文任务上超越完整KV缓存，并能扩展至4M token。 |
| [^34] | [LoopExit: Prefill Early Exit with Cache Sharing for Looped Transformers](https://arxiv.org/abs/2612.17080) | LoopExit通过预填充中途退出与共享KV缓存机制，在不改变循环Transformer骨干结构和增加参数的情况下，将预填充计算量与持久KV缓存近乎减半。 |
| [^35] | [Consensus-Gated Lateral Prompting for Mathematical Discovery](https://arxiv.org/abs/2612.17067) | 该论文提出CG-Lateral协议，通过将验证纪律约束的多智能体编排与停滞门控的侧向刺激机制相结合，帮助前沿LLM摆脱“想法洼地”，在AlphaEvolve、FrontierMath等数学发现任务中产出了28项经审计的数学成果案例。 |
| [^36] | [Exact Quadratic Functional Boosting for IQP Circuit Born Machines](https://arxiv.org/abs/2612.17060) | 该论文利用平方 MMD 在分布空间中精确二次的性质，推导出具有封闭形式的对偶 MMD 损失，克服了 Frank-Wolfe 提升的退化问题，从而实现对浅层 IQP 电路玻恩机集成的高效训练。 |
| [^37] | [Diagnose Before You Distill: Few-Step World-Action Models Without Training](https://arxiv.org/abs/2612.17052) | 该论文通过诊断少步世界-动作模型蒸馏中的三种失败机制，提出无需训练的修正方法，在不增加网络评估的情况下恢复多达96%的性能损失，使LingBot-VA以10.3倍推理加速实现88.6%的任务成功率。 |
| [^38] | [Evidence-Grounded OTC Medication Identification with Compact Models and a Large Language Model](https://arxiv.org/abs/2612.17051) | 该研究构建了基于官方药品数据的证据型基准，比较紧凑模型与大语言模型在非处方药识别中的表现，发现Gemma准确率最高（84.35%），而配备确定性验证的紧凑模型能够正确拒答证据不足的模糊请求，兼顾了准确性与可靠性。 |
| [^39] | [An Autonomous AI Agent for Validating External Attack-Surface Exploitability](https://arxiv.org/abs/2612.17044) | 该论文提出一种自主AI智能体服务，通过固定的七阶段无人干预流水线，仅依赖模型对Metasploit、Exploit-DB等策展漏洞库进行选择与参数化（模型自身不生成攻击代码），从扫描直接推进到经验证的立足点，以真实shell、会话或数据泄露作为唯一成功标准并实现零误报，从而准确验证组织外部攻击面的真实可利用性。 |
| [^40] | [RSIGames-PlayBench: Versioned Real-Time Game Evaluation Data, Score Recalculation, and Evidence Boundaries](https://arxiv.org/abs/2612.17023) | 本文发布版本化、完全可追溯的实时游戏智能体开放评测数据集RSIGames-PlayBench，通过精确重算全部对局分数并匹配SHA-256承诺验证数据可信性，并量化了“学习者即教练”自我学习的证据边界——整体调和分数提升39.8%，但以学习器为单位时95%区间[0.68, 7.12]表明改进证据仍然有限。 |
| [^41] | [RSIGames-Play: A Receipt-Grounded Framework for Cross-Episode Game Learning, Execution Contracts, and Reproducibility Boundaries](https://arxiv.org/abs/2612.17004) | 该论文提出开源框架 RSIGames-Play，通过双函数适配器连接游戏、以游戏回执锚定每个动作声明，并仅依据回执支撑的配对证据进行跨局规则学习，从而防止语言模型游戏智能体因错误归因动作结果而污染后续学习。 |
| [^42] | [Goal-Conditioned Successor-Measure Estimation via Absorbing-Atom Factorization](https://arxiv.org/abs/2612.16991) | 提出吸收原子分解（AAF）方法，通过将目标原子质量与吸收前测度分开估计并引入生存校正目标，在保持后继测度精确性的同时有效抑制高折扣因子下的长程自举误差传播。 |
| [^43] | [Reinforcement Learning for Memory-Aware Equivalence Checking of Quantum Circuits](https://arxiv.org/abs/2612.16973) | 本文提出了一种基于强化学习的通用门选择框架，用于改进量子电路等价性检查中的门传播策略，克服传统贪心启发式选择次优导致的表示爆炸问题，同时实现内存感知。 |
| [^44] | [Time-Series Foundation Models for Pre-Season Yield Forecasting in Data-Sparse Sub-Saharan Africa](https://arxiv.org/abs/2612.16959) | 该论文首次对时间序列基础模型在撒哈拉以南非洲15个国家数据稀疏、噪声大的作物产量数据上进行了无泄漏的零样本评估，发现三个TSFM系列在所有作物上均优于各类时间序列基线，且只需在CPU上运行冻结的预训练模型即可使用，为饥荒预警提供了一种低成本、无需建模专业知识的预测方案。 |
| [^45] | [Reliability Must Be A Protocol-Level Requirement of the Agentic Web](https://arxiv.org/abs/2612.16953) | 该论文指出可靠性必须成为智能体网络的协议级要求，并提出了基于持久上下文句柄、结构化错误信号和确定性任务边界三个原语的智能体契约协议（ACP），以防止智能体在收到通过传输层验证但语义损坏的工具响应后做出虚假承诺。 |
| [^46] | [HIAC: Historical Innovation-Aware Correction for Grid-to-Station Weather Forecasting](https://arxiv.org/abs/2612.16952) | 该论文提出显式背景校正框架HIAC，通过低秩傅里叶神经算子、方向性邻域差分与历史新息驱动的残差校正，解决格点到站点天气预报中的动态空间关系失配与站点-格点尺度失配两大难题。 |
| [^47] | [Propagation of chaos for normalized Gaussian attention: noncompact laws and joint limits](https://arxiv.org/abs/2612.16942) | 该论文首次在非紧初始分布（仅要求有限一阶矩）下建立了归一化高斯注意力模型的全局适定性与定量混沌传播，并在粒子数、逆温度与时间联合增长的极限下给出了收敛率，对紧支撑、高斯、正交乘积及高斯混合等分布给出了更优的逆温度适用范围。 |
| [^48] | [Investigating the Usage of Auxiliary Information for Video Frame Reconstruction with Diffusion Models](https://arxiv.org/abs/2612.16924) | 该研究提出在不进行任何训练的情况下，利用独立于摄像头的辅助位置信息（如GPS/AIS）对预训练扩散模型Wan-Move进行条件化，仅凭最后一个观测帧重建视频缺失帧，物体定位精度显著优于FILM插值方法。 |
| [^49] | [StackEvolve: Autonomous Optimization of AI Systems with Coding Agents](https://arxiv.org/abs/2612.16914) | 提出了StackEvolve——一个验证优先、目标无关的自主优化框架，让编码智能体在隔离环境中异步协作优化分布式AI系统，并通过静态检查、AB/BA基准测试、证据审查与整步回滚四道门控确保优化安全可靠，已无需修改地部署于verl、Slime和vLLM三个8-GPU系统。 |
| [^50] | [CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies](https://arxiv.org/abs/2612.16912) | CodeScaff框架将智能体编写的程序作为强化学习的临时脚手架，通过教师-学生学习将脆弱的程序转化为鲁棒的视觉运动策略，在模拟任务中成功率从21.9%提升至95.9%，并能零样本部署到真实移动双臂机器人上完成多种精细操作任务。 |
| [^51] | [How much EEG is in an EEG foundation model? A first-principles measure of what pretraining learns](https://arxiv.org/abs/2612.16910) | 该论文提出首个基于第一性原理的EEG预训练质量衡量指标η——一个在冻结编码器上用真实EEG计算的ABX可辨别性指数，它无偏、抗噪且对相似变换不变，能直接量化预训练真正学到的临床相关EEG信息量，并据此对15个开源基础模型进行了评分与验证。 |
| [^52] | [Improved Cross Tokenizer Distillation via Sequence Alignment Maximization](https://arxiv.org/abs/2612.16905) | 该论文提出基于“暴露闭包性”的词表缩减方法，通过在缩减空间中搜索高对齐词表将师生模型间的序列对齐度提升57个百分点，从而显著改进跨分词器知识蒸馏的效果。 |
| [^53] | [The Optimal $T^{-4}$ Rate for Linear-Oracle Optimization over Strongly Convex Sets](https://arxiv.org/abs/2612.16902) | 本文首次在固定曲率与直径（固定几何）的强凸集合上证明了线性预言机优化的最优 $T^{-4}$ 收敛速率，解决了固定几何条件下最优速率这一长期悬而未决的问题。 |
| [^54] | [Multidimensional Scaling by Stochastic Gradient Descent](https://arxiv.org/abs/2612.16898) | 该论文提出用随机梯度下降替代SMACOF进行MDS的stress最小化，并引入每轮仅执行线性次点对更新的预算化变体及其预算充足性预测器，在保持或提升嵌入质量的同时大幅加快运行速度。 |
| [^55] | [Toroidal Graph Drawing by Stochastic Gradient Descent](https://arxiv.org/abs/2612.16877) | 该论文提出了一个将图数据通过随机梯度下降进行多维标度映射到平坦环面的框架，通过参数化环面大小与剪切并同时优化布局和环面几何形状，在具有环面结构的图上取得了优于先前方法的绘制质量。 |
| [^56] | [Learned Codes for Secure Integrated Sensing and Communications Systems](https://arxiv.org/abs/2612.16876) | 提出了一种基于学习的短块长窃听信道编码设计，通过加权损失函数联合优化安全ISAC系统中的通信可靠性、信息泄漏和距离感知性能。 |
| [^57] | [Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention](https://arxiv.org/abs/2612.16864) | Tree-MSA提出了一种树结构前缀共享训练系统，通过将块对齐的前缀树打包为自包含的固定容量输入并预先推导分支可见性掩码，在配备MiniMax稀疏注意力的长上下文模型上以单次前向反向传播获得数学等价梯度，消除了生产级智能体强化学习中的前缀重计算开销。 |
| [^58] | [Learning Instance-Specific Timestep Schedules for Few-Step Diffusion Inverse Problems](https://arxiv.org/abs/2612.16859) | 该论文发现不同图像和初始噪声所需的最优时间步调度各不相同，而直接回归重建特征无法产生实例差异化的调度，据此提出了LIST，一种为现有扩散逆问题求解器提供实例特定时间步调度的方法。 |
| [^59] | [Resilient One-Class SVM and kNN Under Data Drift](https://arxiv.org/abs/2612.16847) | 该论文提出了多种对数据漂移具有韧性、且仅需极少模型假设的动态自适应单类SVM（尖形与球形）和单类kNN方法，以实现仅依赖合法数据统计特性的异常检测。 |
| [^60] | [EnsembleCut: A Hierarchical Execution Framework for Resource-Constrained Heterogeneous Quantum Ensembles](https://arxiv.org/abs/2612.16842) | 提出了EnsembleCut分层执行框架，通过将集成学习、模型内电路切割与流水线执行相结合，使量子神经网络推理能够在异构多芯粒量子系统上突破单芯片NISQ处理器的资源限制，在保持预测精度的同时显著提升吞吐量。 |
| [^61] | [A longitudinal dataset of courses, competencies and prerequisites from Russian university work programmes](https://arxiv.org/abs/2612.16839) | 该研究将俄罗斯大学以异构PDF形式发布的教学大纲转化为结构化的学科级纵向数据集，涵盖学时、学分、能力指标、先修与后续课程要求等信息，并附带其他俄罗斯及欧美大学课程数据的扩展索引。 |
| [^62] | [Benchmarking Causal Machine Learning for Heterogeneous Dose-Response in African Smallholder Agriculture](https://arxiv.org/abs/2612.16834) | 本文提出了一个由真实非洲田间样本、过程作物模型与因果生成模型共同构建、且带有已知个体氮素响应曲线的半合成基准数据集，为在贴近现实的农业场景中评估因果机器学习的异质性剂量-反应估计方法提供了新的基准。 |
| [^63] | [Learning Rider Habits for Automatic Gear Shift Prediction on Smart Bicycles with Environment Sensing](https://arxiv.org/abs/2612.16832) | 本文利用智能自行车平台收集真实骑行数据，结合环境感知信息与骑行者生理数据，通过两阶段机器学习训练来学习骑行者习惯并预测自动换挡。 |
| [^64] | [Strategic Games and Algorithmic Secrecy](https://arxiv.org/abs/2612.16831) | 本文论证了算法披露引发不良“钻空子”行为的情形其实非常有限——由于机器学习决策系统包含三层代理变量，而决策对象通常只能操纵中间的特征层，因此以“防钻空子”为由要求算法保密的主张在很大程度上被夸大了。 |
| [^65] | [What Makes a Good Rubric Reward? Reinforcement Learning for Coding Agents Beyond Correctness](https://arxiv.org/abs/2612.16829) | 该论文系统研究了强化学习中评分标准奖励的设计投入程度对编码智能体行为及其泛化能力的影响，所提方法在保持解题正确率的同时显著提升了补丁与轨迹质量。 |
| [^66] | [Off with Their Heads: A Head-Level Study of Speech SSL Spoof Detectors](https://arxiv.org/abs/2612.16817) | 该研究通过对注意力头的电路分解与消融分析发现，语音自监督伪造检测器的检测能力集中于少数注意力头，它们充当针对特定攻击或伪影的专用检测器，其功能取决于所写入的信息而非注意力位置，且无法通过注意力统计进行预测。 |
| [^67] | [VIGIL: Variance-Informed Latent Guidance for Private Time Series Generation](https://arxiv.org/abs/2612.16803) | VIGIL提出了一种完全在潜空间中进行条件化的隐私保护时间序列扩散生成框架，通过方差感知的潜空间锚点引导，使客户端在不泄露任何原始时间序列数据的情况下即可完成插补和预测等条件任务。 |
| [^68] | [SPOT: Feature Presence Guided Gradient Inversion Attacks on Healthcare Data](https://arxiv.org/abs/2612.16802) | 提出了SPOT攻击方法，利用特征存在性来引导梯度反演过程，有效解决了现有方法在攻击高维、稀疏、离散的医疗临床记录数据以及大批量梯度混合场景下的局限性。 |
| [^69] | [QuadGlyph-JEPA: Visual Market Encodings, Matched Pretraining Controls, and an Empirical Test of Target Alignment on Listed Equities](https://arxiv.org/abs/2612.16795) | 该论文提出QuadGlyph-JEPA，通过六个仅预训练信号不同、其余条件完全匹配的对照实验，首次在受控条件下检验JEPA的上下文-目标对齐是否为美股上市股票的组合交易带来真实的预测增益。 |
| [^70] | [Optimizer State as Implicit Protection Against Catastrophic Forgetting](https://arxiv.org/abs/2612.16785) | 该论文发现原始形式（求和累积）的Shampoo优化器，其状态中累积的梯度统计量能够隐式地抑制旧任务相关方向的更新，从而无需重放、正则化或梯度投影等显式机制即可对抗持续学习中的灾难性遗忘。 |
| [^71] | [CARE-OPD: CAlibrated Reward Extrapolation for Multi-Teacher On-Policy Distillation of Flow-Matching Models](https://arxiv.org/abs/2612.16783) | CARE-OPD 通过让学生模型朝向每个教师校准后的奖励外推目标（而非教师本身）进行蒸馏，突破了多教师在线策略蒸馏中学生只能继承教师能力的硬性上限。 |
| [^72] | [Differential Invariant Model Discovery using Gauge Derivatives](https://arxiv.org/abs/2612.16777) | 该论文将规范标架推广到配备仿射联络的黎曼流形上，并以规范导数作为基本构建模块，实现了对尊重对称性的微分不变量的高效且统一的自动发现。 |
| [^73] | [The Reset Trap in Reinforcement Learning for Predictive Maintenance](https://arxiv.org/abs/2612.16776) | 该论文揭示了预测性维护中标准深度强化学习的“重置陷阱”——探索性重置使智能体几乎接触不到临近故障的状态从而学到糟糕的重置时机——并提出基于剩余寿命预测的协同优化动作掩码方法，在预测健康时禁止重置、故障临近时强制重置，从而约束策略成本上界并让智能体学习中间的最优时机。 |
| [^74] | [Ask Before You Guess: Using Belief Rule Bases of Expert Knowledge to Warm Start EMO](https://arxiv.org/abs/2612.16759) | 提出一种半结构化访谈方法，从工程师专家处提取知识并构建带明确未知性的置信规则库，在无需任何问题评估的情况下热启动进化多目标优化算法，将初始种群引导至有前景的搜索区域。 |
| [^75] | [Force-Field-Aligned Equivariant Path Complex Neural Networks for Learning Interatomic Potentials](https://arxiv.org/abs/2612.16752) | 本文提出EPiC，一种力场对齐的E(3)等变路径复形神经网络，通过将分子构型分解为原子、键对、角路径和扭转路径的层级结构，并显式编码成对、角度、扭转等多体相互作用关系，实现了更准确的分子能量、力和未来位置预测。 |
| [^76] | [Stepwise Semantic Uncertainty in Long-Form Language Generation](https://arxiv.org/abs/2612.16743) | 该论文提出逐步量化语义不确定性的方法，通过引入“属性”概念在每步生成中联合表示备选词元的含义与主题，无需事后响应分解或访问模型内部状态，即可区分长文本生成中可靠与不可靠的意义单元。 |
| [^77] | [When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement Sensitivity in Post-Training and Agent Evaluation](https://arxiv.org/abs/2612.16742) | 该论文在生产级多文档审计智能体的后训练流程中揭示了四种测量失效模式——评分准则伪影、标签归因伪影、观察窗口敏感性与参考标签不稳定性——证明评估工具本身的选择足以逆转模型排序、训练趋势与部署决策。 |
| [^78] | [Length Generalisation Failure in Differentiable Stacks](https://arxiv.org/abs/2612.16736) | 本文揭示了可微循环网络的长度泛化失败部分源于可微栈自身累积的方差或不确定性，并基于其与随机化离散栈的等价性，证明了检索 $n$ 步前压入标记的概率上界 $2 C_{\mathrm{KR}}/\sqrt{\mathcal{V}_n}$。 |
| [^79] | [HiModSHAP: Hierarchical Multimodal SHAP for Exact Cross-Modal Interactions of Any Order](https://arxiv.org/abs/2612.16715) | HiModSHAP是一个与模型无关的层次化多模态SHAP框架，可将多模态预测精确分解为自身效应与任意阶交互项，并首次同时实现模态级和特征级的交互归因解释。 |
| [^80] | [Marc: Compressing Residuals While Preserving Weighted Residual Energy](https://arxiv.org/abs/2612.16710) | 提出 Marc 优化器，通过可加性残差修正理论在仅用 mn+m+n 个状态条目压缩残差误差的同时严格保持加权残差能量，大幅降低大模型训练的优化器内存开销。 |
| [^81] | [The Role of Edge Geometry in Graph Neural Networks](https://arxiv.org/abs/2612.16705) | 本文系统比较了图神经网络利用边几何的两种机制（作为编码增强输入特征与作为架构引导消息传播），提出基于增广Forman曲率的边曲率轮廓和RicciMP层，并从理论上证明基于三角形计数的边加权两跳滤波器能在保持社区信号的同时抑制社区内噪声。 |
| [^82] | [Under Insufficient Evidence, Decision Models Become Confidently Wrong, and a Decision Sink Fixes It](https://arxiv.org/abs/2612.16699) | 论文发现决策模型在上下文证据不足时会因softmax操作而“自信地犯错”，并提出一种不依赖上下文证据的额外“决策汇”选项，当证据缺失时模型会将概率转移给它，从而有效标记并修复这一问题。 |
| [^83] | [Development and internal validation of an XGBoost model for predicting depressive symptom severity using wearable data in RADAR-MDD](https://arxiv.org/abs/2612.16689) | 该研究基于RADAR-MDD队列开发并内部验证了利用Fitbit可穿戴数据预测抑郁症状严重程度的XGBoost模型，发现包含近期PHQ-8评分的模型预测性能始终优于仅使用可穿戴特征的模型，表明可穿戴数据在临床信息基础上的增量预测价值有限。 |
| [^84] | [Multi-physics-informed neural networks enable reliable hydrogen-flow prediction in proton exchange membrane water electrolysis](https://arxiv.org/abs/2612.16685) | 本研究提出将法拉第定律等电化学原理嵌入神经网络训练的多物理信息神经网络框架，显著提升了质子交换膜水电解中氢气流量预测的准确性与可靠性。 |
| [^85] | [TFPP-LLM: Temporal-Frequency Poly-Scale Patching for LLM-Based Topology-Agnostic Mobile Traffic Forecasting](https://arxiv.org/abs/2612.16676) | 提出基于大语言模型的TFPP-LLM框架，通过在多个亚日尺度上构建匹配的时频补丁并采用跨分支对齐的时间查询混合注意力机制进行融合，使无法获取网络拓扑信息的运营商也能实现精准的移动流量预测。 |
| [^86] | [Let the Weak Judge: Annotation-Free Process Rewards for Multimodal E-commerce Relevance](https://arxiv.org/abs/2612.16666) | 提出WISE-GRPO，一种免标注的过程奖励方法：通过遮蔽答案、让独立的弱模型委员会仅凭推理前缀中的证据来恢复真实标签，从而奖励真正基于跨模态证据的推理，抑制GRPO中的词汇捷径与牵强关联。 |
| [^87] | [UnWSP: Discovering Concept Unlearning Interventions through Weight-Space Programming](https://arxiv.org/abs/2612.16657) | UnWSP是一个无需梯度的框架，利用大型语言模型通过权重空间编程自主发现文本到图像扩散模型的概念遗忘干预方法，反馈引导的探索使擦除与保留的调和平均值大幅提升。 |
| [^88] | [Stabilization and Acceleration of Single-Observation Gradient-Free Optimization via State-Dependent Exploration and Zig-Zag Probing](https://arxiv.org/abs/2612.16645) | 该论文通过引入状态依赖的探索增益解决了单观测SPSA（1SPSA）可能发散的问题，实现了从任意初始条件出发的稳定收敛，并通过具有记忆的锯齿形探索降低估计协方差，从而加速无梯度优化的收敛。 |
| [^89] | [Implicit Orthogonal Routing in LoRA Merging](https://arxiv.org/abs/2612.16644) | 提出免梯度方法 SLR-Merge，利用被各任务适配器忽略的输入方向作为隐式线性滤波器，将多个任务 LoRA 合并为任意目标秩的单个 LoRA，在静态单 LoRA 合并中达到最先进性能。 |
| [^90] | [PhAIL: Real-Robot Policy Benchmarking from First Principles](https://arxiv.org/abs/2612.16633) | PhAIL是一个基于第一性原理的闭环真机基准测试框架，通过L2正则化加性对数几率模型将策略能力与任务复杂度、会话变化分离，在稀疏不均衡的运行中产生校准的完成率和置信区间，并利用主动调度器高效选择后续测试任务。 |
| [^91] | [Failure Channel Exclusion is All Network Pruning Methods Need](https://arxiv.org/abs/2612.16624) | 提出失效通道排除（FCE）策略，通过监测各层激活输出并移除持续输出零的组件，在不影响精度的前提下为CNN等多种视觉模型实现结构剪枝。 |
| [^92] | [SAFE: Enhancing Time Series Anomaly Detection with Spectral-Anchor Guided Flow Matching](https://arxiv.org/abs/2612.16613) | SAFE提出了一种即插即用增强框架，通过频谱锚点引导的流匹配将频谱规律与不规则时间波动分离建模，从而提升时间序列异常检测性能。 |
| [^93] | [Fast variational inference for Shapley values in tree-based regression](https://arxiv.org/abs/2612.16586) | 本文提出了针对层次马蹄回归模型的快速随机变分推断算法，结合基于树的预测变量与阈值处理技术，实现对预测规则集成的高效贝叶斯估计，从而快速计算Shapley值并增强可解释预测中特征效应的推断能力。 |
| [^94] | [CDO: Conditioning Deformation Operators for Adaptive Multi-Task Trajectory Generation](https://arxiv.org/abs/2612.16581) | 提出CDO（条件变形算子），让网络在无任务标签监督、无需生成任务令牌的情况下，通过学习持续变形条件信号的几何形状，实现跨任务自适应的多任务轨迹生成。 |
| [^95] | [REUSE: REgrasping for USE in Task-Conditioned In-Hand Manipulation](https://arxiv.org/abs/2612.16579) | 提出了 REUSE 框架，通过微调视觉-语言模型判断当前抓取姿势是否适配指定工具用途，并结合强化学习策略实现手内重抓取。 |
| [^96] | [Open-Ended Autonomous Model Research for Recommendation Systems](https://arxiv.org/abs/2612.16576) | 本文提出 RECTHRY，一个由明确假设驱动、以试验分数作为证据的三层级自主研究智能体，用于推荐系统的开放式模型研发，克服了标量分数信号混淆想法质量与实现细节的缺陷。 |
| [^97] | [AgeSafer: Aligning Interests and Age-appropriate Regulation in Child-oriented Trustworthy Recommendation Systems](https://arxiv.org/abs/2612.16555) | AgeSafer是一个模型无关的儿童安全推荐框架，通过构建年龄感知用户画像、基于年龄与风险检索安全规则，并利用先验知识训练伪样本生成器进行数据增强，从而在用户兴趣与适龄调节之间实现对齐。 |
| [^98] | [What can a reservoir compute? Revealing computational structure from quantum dynamics](https://arxiv.org/abs/2612.16542) | 该论文提出了一个名为“分级”的新框架，能够直接且精确地从量子储备池的动力学推导其计算能力（如记忆深度、输入时刻组合数和非线性程度），突破了传统依赖长轨迹统计估计的局限。 |
| [^99] | [ATLAS: Agenda Tracking and Linking through Adaptive Selection for Streaming Clinical Dialogues under Bounded Context](https://arxiv.org/abs/2612.16521) | 提出ATLAS流式框架，通过置信度路由自适应结合NLI与LLM验证，在有限上下文下对临床对话实现议程跟踪与问题-回答的精确链接，在将LLM验证调用减少约83%的同时保持链接准确率。 |
| [^100] | [Dissecting In-Context Continual Learning Under Passive and Active Non-Stationarity](https://arxiv.org/abs/2612.16519) | 该论文通过非平稳老虎机与石头剪刀布任务并结合反事实分析，系统评估了20个LLM在被动与主动非平稳环境中的上下文持续学习能力，发现最佳模型可达到贝叶斯变点基线水平且没有累积可塑性损失，但所有前沿模型都存在过时上下文导致的负迁移，且被动适应能力无法可靠迁移到主动反应式场景。 |
| [^101] | [Flow Model Post-Training as Representation Distribution Matching](https://arxiv.org/abs/2612.16508) | FlowRDM将流模型后训练统一表述为表示分布匹配，在特征空间中让样本匹配其奖励加权分布，无需奖励梯度即可让高奖励样本引导更新，在视觉生成与具身控制任务上达到或超越最先进方法。 |
| [^102] | [Spectral Bias in Diffusion Models for 2-D Turbulence: A Signal-to-Noise Analysis of High-Wavenumber Reconstruction](https://arxiv.org/abs/2612.16505) | 该论文通过将DDPM的加噪功率谱分解为信号与噪声贡献，定义了k-交叉波数 $k_c(\tau)$，从理论上解释并预测了扩散模型在二维湍流中重构高波数小尺度特征时的谱偏差，并证明更快的去噪调度会加剧重构误差。 |
| [^103] | [Unlocking Compositional Visual Generation via Reinforcement Learning](https://arxiv.org/abs/2612.16496) | Imago 提出了一个用于组合式文生图生成的在线强化学习后训练方案，通过长度分层评估套件、紧凑多模态大语言模型的零样本概率加权评分奖励，以及场景图控制的提示语语料库配合从短到长的两阶段课程学习，有效解锁了预训练 T2I 模型的组合生成能力。 |
| [^104] | [Label-Efficient Few-Shot Adaptation of Foundation Models](https://arxiv.org/abs/2612.16493) | 该论文系统评估了三个视网膜基础模型与两个通用视觉编码器在低标注量OCT少样本分类中的表现，比较了原型分类器、线性探针、k近邻和最后块微调四种适配策略在OCTDL和OCTID数据集上的效果。 |
| [^105] | [Comparing approaches to deep learning in Fortran](https://arxiv.org/abs/2612.16490) | 本文系统比较了六种在 Fortran 中实现深度学习的方案——从为现有 Python 库提供跨语言接口到纯 Fortran 深度学习实现——并分析了它们各自的优势与不足。 |
| [^106] | [Recurrent Neural Network Architectures for Predicting Microstructure Evolution in Laser-Based Additive Manufacturing](https://arxiv.org/abs/2612.16487) | 本文提出了一种结合U-Net编码器-解码器与循环卷积架构（ConvLSTM和PredRNN）的多阶段时空预测框架，用于快速预测激光增材制造中的微观组织演化，从而支持基于边缘计算的在线优化与控制。 |
| [^107] | [SAFE-GAD: Camouflage-Aware Graph Anomaly Detection with Spatial-Spectral Representation Learning and Frequency-Gated Scoring](https://arxiv.org/abs/2612.16459) | 该论文提出SAFE-GAD框架，通过空间-频谱去偏表示学习捕获社区语义与局部异质性，并结合频率门控评分机制，有效抵御异常节点的伪装行为，实现更可靠的图异常检测。 |
| [^108] | [GRAND: Reframing and Mitigating Domain Shift from a Role-and-Normality Perspective for Generalist Graph Anomaly Detection](https://arxiv.org/abs/2612.16458) | 该论文提出GRAND框架，从实体角色偏移与正常性流形偏移两个实体级维度重新审视跨域偏移，通过源域去偏与目标域校准的统一，实现无需重新训练即可泛化到未见图数据的通用图异常检测。 |
| [^109] | [Post-hoc refinement of multi-task jet flavour tagging with auxiliary readouts](https://arxiv.org/abs/2612.16455) | 该论文提出对冻结的多任务Transformer喷注味标记器进行事后精化，利用喷注嵌入、径迹原点预测和径迹对相容性等辅助读出信息训练下游神经网络，从而在无需额外独特标注样本的情况下于选定工作点获得更高的轻喷注排斥率。 |
| [^110] | [Transfer Learning of Plasma Dynamics Models across Tokamaks via Explicit-Latent Representations](https://arxiv.org/abs/2612.16452) | 该论文提出了一种受JEPA启发的显式-潜在预测架构，将线圈电流电压映射到固定维潜在空间并保留核心等离子体物理可观测量，从而实现跨托卡马克的等离子体动力学模型迁移学习和稳定的长时间自回归预测。 |
| [^111] | [Generative Search Steps for Black-Box Optimization](https://arxiv.org/abs/2612.16449) | 该论文提出GenStep框架，通过从评估档案中提取劣质解到优质解的位移来利用历史改进关系，并借助条件流匹配直接建模给定起始点条件下搜索步的条件分布，从而生成多样化且有效的搜索步以改进黑盒优化。 |
| [^112] | [Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models](https://arxiv.org/abs/2612.16437) | 提出了一种无需训练的抑制-释放解码策略（SRD），通过在去噪早期抑制远处词元的提交、后期并行释放的方式，解决了扩散语言模型在长文本开放式生成中因置信度解码导致的过早终止和重复退化问题。 |
| [^113] | [Cross-Path Sub-Hierarchy Decoding with Negative Supervision for Hierarchical Text Classification](https://arxiv.org/abs/2612.16435) | 提出可扩展的层级解码器HiCroN，通过跨路径掩码、课程式负采样和双空间结构对比学习，突破了子层级生成方法仅用正样本监督且缺乏跨路径交互的局限，在三个HTC基准上表现优异。 |
| [^114] | [Bayesian Optimization for Tea Brewing](https://arxiv.org/abs/2612.16419) | 本文以寻找最佳红茶配方为通俗案例，提供了一个端到端的实验性贝叶斯优化入门教程，测得的最佳配方为冲泡332秒、加糖13克、加牛奶44毫升。 |
| [^115] | [Activity Recognition Using Multimodal Data and Artificial Intelligence: Application to the Detection of the Impact Moment in Human Falls](https://arxiv.org/abs/2612.16417) | 本论文提出了一系列用于精确检测老年人跌倒撞击时刻的创新方法，其核心贡献是Hypergraph-Mamba架构，将超图与选择性状态空间模型相结合，以提升跌倒检测的精度并减少误报。 |
| [^116] | [Lattice-Aware Evidence Fusion for Robust Event-Based Visible-Infrared Perception](https://arxiv.org/abs/2612.16403) | 提出格感知互补证据融合（LACE），通过有界证据投影、联合空间门控及基于格论的软交/软并算子显式组合共享与互补证据，提升事件式可见光-红外融合在异构干扰下的鲁棒性。 |
| [^117] | [Joint KV Cache Scheduling and Resource Allocation for Collaborative LLM Inference in Wireless Edge Networks](https://arxiv.org/abs/2612.16402) | 该论文提出QoS感知的贪心交替优化算法（QGAO），联合优化KV缓存协作调度与通信计算资源分配，在提升多客户端协作式LLM推理精度的同时兼顾弱势客户端的公平性以及时延、能耗等服务质量需求。 |
| [^118] | [Thinking is Talking: Looped Transformers Natively Support Latent Communication](https://arxiv.org/abs/2612.16395) | 循环Transformer无需任何额外训练即可通过内部表示实现模型间的潜在通信，其准确率与全文通信相当，且能提升整体推理准确率。 |
| [^119] | [CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training](https://arxiv.org/abs/2612.16393) | CoRoll利用连续RL策略之间权重差异极小（不足1%的BF16字节）的特点，实现了在同一rollout实例中混合批处理多个策略版本轨迹的异步RL后训练系统，避免了中断轨迹重建KV缓存或版本隔离的开销，从而实现快速且内存高效的rollout。 |
| [^120] | [Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches](https://arxiv.org/abs/2612.16389) | Trans-KV提出了一种几何解耦的双机制流式量化方法，无需外部校准，通过分块键值对齐和前缀查询引导的比特分配来保留全部全局缓存位置，在稠密和稀疏MoE模型上分别将全上下文注意力误差降低64.8%和81.2%。 |
| [^121] | [Jamming Utilization: An Evaluation Hazard in Learned Frequency-Hopping Receivers](https://arxiv.org/abs/2612.16376) | 学习型跳频检测器会无意中把跟随式干扰机的发射信号当作频率检测依据，导致有干扰机时准确率反而更高，从而暗中夸大评估指标，构成一种评估隐患。 |
| [^122] | [Gender-Aware Explainable AI for Parkinson's Disease Detection from Speech: A Speaker-Level Re-evaluation with Bias Mitigation](https://arxiv.org/abs/2612.16370) | 该研究揭示了帕金森病语音检测研究因按录音而非按说话人划分数据导致的性能虚高问题（准确率从0.885降至0.829），并在说话人级别的严谨再评估中发现所有模型均存在将健康男性误判为患者的性别偏差。 |
| [^123] | [Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed](https://arxiv.org/abs/2612.16362) | 研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。 |
| [^124] | [No One-Size-Fits-All: Context-Shaped Neuronal Differentiation for Fully Spike-Driven LLM Conversion](https://arxiv.org/abs/2612.16361) | 该论文提出CSND离线转换框架，依据传入分布与下游敏感性对不同层和模块位置的非线性算子实例进行分组并差异化定制脉冲表型（借助CAGN和BitWeave神经元），从而解决传统全脉冲LLM转换中统一编码导致的“表型-情境失配”问题，同时保持固定的种群路由。 |
| [^125] | [HeCo: Fast-Slow Hebbian Co-Processors for Frozen Language Models: Compositional State Tracking with Single-Token Answers and Optimizer-Free Updates](https://arxiv.org/abs/2612.16354) | HeCo在冻结语言模型的最终归一化层与词表头之间外挂一个快慢赫布协处理器，以快速外积记忆绑定回合内实体的初始状态、以4 KiB慢速存储库跨回合更新转移算子，在不修改预训练权重、无需优化器更新的情况下实现组合式状态追踪并直接输出单标记答案。 |
| [^126] | [DeepAM: Tropical Cyclone Intensity Forecasting via Storm-Centered Angular-Momentum Field Learning](https://arxiv.org/abs/2612.16346) | DeepAM首次将6-24小时热带气旋强度预报重新表述为以风暴为中心的角动量场演化，通过物理结构化学习框架从同一状态导出所有强度与结构目标，既直接刻画了风暴不对称性，又保证了各预测结果间的物理一致性。 |
| [^127] | [GraphECG: A Physically Grounded, Electrode-Based Representation for Electrocardiogram Learning](https://arxiv.org/abs/2612.16343) | GraphECG提出了一种将电极作为节点、导联波形作为有向边的基于物理原理的心电图图表示方法，使图神经网络在三项临床诊断任务中取得有竞争力的性能，同时支持零样本泛化到减少导联的配置并提供导联级的可解释性。 |
| [^128] | [ADAPT: Aggregate, Defer, and Align for Reliable Phenotype Screening under Treatment and Experiment Shift](https://arxiv.org/abs/2612.16337) | 提出ADAPT策略，将预测接受、重复孔聚合与嵌套的置信度推迟决策统一结合，在治疗与实验偏移下显著提升细胞形态表型筛选中可信预测的平衡准确率。 |
| [^129] | [TrussOrbit: Edge-Orbit Sequence Modeling for Truss Metamaterial Inverse Design](https://arxiv.org/abs/2612.16335) | TrussOrbit通过基于Pmmm对称轨道的边轨道桁架表示缩短序列并降低无效生成，结合集合式边际信用优化策略，利用149万规范化结构数据训练结构语言模型，实现了从目标刚度到多样化有效桁架超材料单胞拓扑的逆向设计。 |
| [^130] | [STARFlow Policy: Learning Robot Actions with Normalizing Flows](https://arxiv.org/abs/2612.16334) | STARFlow Policy通过基于可逆Transformer块的自回归归一化流精确建模并采样机器人连续动作块，结合视觉-语言骨干实现语言化的子任务规划，并通过联合策略比率支持强化学习。 |
| [^131] | [Perturbing the Path: Hard-Clock Flow Matching as a Limited-Data Regularizer](https://arxiv.org/abs/2612.16330) | 本文提出硬时钟流匹配方法，通过让每个空间位置在随机隐藏时间开始传输来扰动训练路径，作为有限数据场景下的正则化手段防止模型记忆训练样本，同时保持端点、损失形式、架构和采样器不变。 |
| [^132] | [Changing Only the Final Selection Rule in Prompt Search: A Descriptive Study and a Preregistered Replication](https://arxiv.org/abs/2612.16329) | 本研究发现在不平衡分类任务中，仅将提示词搜索的最终选择规则从验证准确率改为平衡验证准确率，即可显著提升少数类召回率而几乎不损害平衡准确率。 |
| [^133] | [ForceEdit: Scaling Multi-Turn Image Editing to 1,000 Turns](https://arxiv.org/abs/2612.16323) | ForceEdit通过算子层面的去偏自强制（DSF）训练与状态层面的恒定内存锚点混合（PAB）机制，分别解决多轮编辑中的误差累积与状态传输冲突，将多轮图像编辑稳定扩展至1,000轮而不发生场景崩溃。 |
| [^134] | [Covariance Weighting and the Low Cross-Run Linkability of Motor EEG Decoder Scores, with Cross-Day Tests](https://arxiv.org/abs/2612.16291) | 本文在109人的运动想象EEG数据上发现，解码器分数的跨轮次个体可链接性（AUC 0.563）远低于频带功率特征（AUC 0.906），并通过标签置换、逆协方差加权与未加权方向的对照实验证明，这种低可链接性源于判别器内置的协方差加权，且该结论在不同记录日之间保持稳定。 |
| [^135] | [ADFR-iSAE Framework for Advanced Persistent Threat (APT) Attack Detection](https://arxiv.org/abs/2612.16289) | 本文提出ADFR-iSAE框架，利用自适应流重构技术将网络数据包转换为双向流，并结合逆堆叠自编码器，仅依赖可泛化的行为特征来检测APT攻击，从而克服现有模型对特定实验环境的依赖和跨数据集泛化能力有限的问题。 |
| [^136] | [Reference Contamination in Time-Series Anomaly Detection: Lessons from a 28,700-Meter Water Utility Deployment](https://arxiv.org/abs/2612.16283) | 本文基于韩国安山28,700块水表的真实部署，首次量化了时间序列异常检测中的“参考污染”问题——持续故障会污染实体自身的历史参考数据，导致基于历史对比的检测器性能崩塌（AUROC低至0.274），并证明跨相似实体比较的规则方法（AUROC达0.956）是更稳健的替代方案。 |
| [^137] | [Structure-preserving and controllable molecular editing with reward-trained diffusion bridges](https://arxiv.org/abs/2612.16251) | 提出了BridgeRL，一种通过奖励训练的离散扩散桥实现指令引导分子编辑的方法，可在保持结构的前提下改善分子性质并灵活权衡偏好而无需重新训练，成功率（67.05%）大幅超越最强基线（44.67%）。 |
| [^138] | [KVCC: Compiling KV Cache Optimizations into Production Inference Engines](https://arxiv.org/abs/2612.16243) | KVCC是首个完整系统（含DSL、编译器和运行时），通过将KV缓存优化分解为可插件化实现的基本操作，能把类PyTorch代码自动编译进vLLM、SGLang等生产级推理引擎而无需修改其源代码，从而弥合了研究原型与生产部署之间的鸿沟。 |
| [^139] | [Zero-Shot Multi-Agent Graph Reinforcement Learning for Distributed Active Voltage Control](https://arxiv.org/abs/2612.16236) | 该论文提出ZeMAG，一种归纳式图策略，通过以各区域自身参考值归一化观测并统一动作范围，解决了观测、动作范围和负载水平等量纲差异导致的迁移失败问题，实现了电压控制MARL策略在未见过的配电网上的零样本迁移。 |
| [^140] | [LTD3: Long-Tailed Dataset Distillation with Diverse Experts](https://arxiv.org/abs/2612.16219) | 提出LTD3框架，利用共享浅层、深层分支为专门化专家路径的多专家教师，为头部、中部和尾部类别提供互补监督，从而解决了长尾数据集蒸馏中单一教师模型的头尾蒸馏权衡问题。 |
| [^141] | [Uncertainty as an Underconstrained Axis in Lossy Compression](https://arxiv.org/abs/2612.16217) | 该论文首次将预测不确定性形式化为率失真最优压缩中一个欠约束的自由度，证明在码率匹配时不确定性的空间分布（前景与背景之间）会显著影响下游分割性能（最多可损失 25 个 mIoU 点），并推导出闭式的不确定性-率-失真曲面及加性噪声信道的单字母逆定理。 |
| [^142] | [Enhancing Reinforcement Learning for Autonomous Driving with Outcome-Related Reward Shaping](https://arxiv.org/abs/2612.16215) | 本文提出结果导出的状态评估（ODSE）方法，以轨迹终端结果作为监督目标学习状态评估器，并结合基于势函数的奖励塑形生成密集塑形信号，从而提升自动驾驶强化学习的样本效率。 |
| [^143] | [Early Hallucination Detection in Small Language Models via Confidence Trajectories](https://arxiv.org/abs/2612.16213) | 提出TrajECT方法，通过token级置信度轨迹（熵、最大概率、熵变化）的紧凑特征和小型循环模型，在小语言模型中实现早期、低延迟的幻觉检测，甚至能在响应未生成完毕时就完成检测。 |
| [^144] | [Adaptive Arbitration in Command Space for Target Following Under Passability Mismatch](https://arxiv.org/abs/2612.16210) | 该论文提出一种指令空间自适应仲裁框架，通过学习的仲裁门控在风险感知下动态协调前向跟随与侧向避障两个专家模块，解决人机通过性不匹配带来的冲突，在真实硬件实验中实现95.3%任务成功率和0.60 m/s的跟随速度。 |
| [^145] | [Emelia: An Exploration-Mastery-Distillation Loop for Generalizable Humanoid Locomanipulation](https://arxiv.org/abs/2612.16207) | Emelia提出了一种自我改进的探索-精通-蒸馏循环，通过联合构建仅需目标的策略与机器人可执行的参考库，仅用三轮迭代就将任务覆盖率从32%提升至100%，并将分布外成功率从52.9%提升至77.9%。 |
| [^146] | [EEG-Based Four-Level Fear Classification: Protocol-Dependent Performance and Variability in Few-Trial Personalization](https://arxiv.org/abs/2612.16205) | 该研究通过多种交叉验证协议评估了五种深度学习模型在基于EEG的四级恐惧分类中的表现，揭示了分类性能高度依赖于验证协议，且少样本个性化的校准增益在不同被试间存在显著变异性。 |
| [^147] | [BraidKV: Bandwidth-Demand-Aware KV Cache Placement for Agentic LLM Serving](https://arxiv.org/abs/2612.16196) | BraidKV 面向智能体 LLM 服务提出带宽需求感知的 KV 缓存放置策略，依据每个请求的加载时间预算将其 KV 块拆分到各存储层级，使并发加载与预填充计算保持同步，从而以最小的快速层级占用避免 GPU 停顿。 |
| [^148] | [Differentiable renewal networks for learning interpretable non-Markovian dynamics](https://arxiv.org/abs/2612.16195) | 该论文揭示了预测性压缩与参数敏感性之间的根本性“敏感性-压缩鸿沟”，并提出可微分更新网络（DRNs），利用连续时间概率时钟学习可解释的等待时间规律，从部分观测数据中恢复非马尔可夫系统的隐藏时间动力学。 |
| [^149] | [HydraLTV: Heterogeneous Behavior-Conditioned Diffusion for Lifetime Value Prediction in Ride-Hailing Platforms](https://arxiv.org/abs/2612.16191) | HydraLTV提出了一种异构行为条件扩散框架，通过异构上下文编码器解决用户行为与LTV之间的对齐失配问题，并联合建模多时间跨度的生命周期价值预测，从而优化网约车平台的长期用户运营与营销策略。 |
| [^150] | [SEGPrompt: Structural Entropy Guided Graph Prompt Learning for Multi-Domain Pre-Training](https://arxiv.org/abs/2612.16182) | 该论文提出SEGPrompt框架，通过最小化结构熵构建层次化编码树来生成领域与层级特定的图提示，避免结构冗余和噪声导致的负迁移，从而在多域预训练中实现对未见目标图的有效且鲁棒的知识迁移。 |
| [^151] | [Can we intervene in a Deep Learning Weather Prediction Model? --- Opportunities and Perspectives](https://arxiv.org/abs/2612.16160) | 本文首次将机制可解释性方法（线性探针与多种机制干预技术）应用于深度学习天气预报模型Aurora，以验证其内部是否学到了物理动力学，并探索无需重新训练即可直接修正预报的新途径。 |
| [^152] | [Scaling laws are not universal for glucose foundation models](https://arxiv.org/abs/2612.16153) | 本研究通过训练364个血糖基础模型发现缩放定律并非普遍适用：扩大模型规模很少带来收益，而增加新的血糖数据通常更有效，但其收益随预测时间跨度的增长而递减。 |
| [^153] | [Visual State-Attention Stagnation for Detecting and Escaping VLA Failures](https://arxiv.org/abs/2612.16143) | 该论文发现了VLA模型陷入无效动作循环时的视觉状态-注意力停滞（VSAS）现象，并据此提出了免训练的故障检测器与AVS方法，以检测故障并帮助模型摆脱无效动作循环。 |
| [^154] | [Glial-MoE: Learnable expert maintenance for continual mixture-of-experts](https://arxiv.org/abs/2612.16137) | 该论文提出Glial-MoE，一种通过在优化器检查点副本上进行反事实评估来训练的可学习控制器，用于在持续学习中选择专家的维护方式（保护、重置、拆分、合并或调整更新强度），在数字分类器和预训练稀疏语言模型上均提升了领域记忆的保留能力。 |
| [^155] | [Generative Clustering of Irregularly Sampled Time Series with Latent ODEs](https://arxiv.org/abs/2612.16129) | 该论文提出L-ODE-GM生成式框架，将连续时间潜在ODE动力学与高斯混合先验相结合，实现不规则采样时间序列的联合聚类与重建，在多个真实与合成数据集上优于现有基线方法。 |
| [^156] | [Nearly Optimal Regret for Decentralized Online Riemannian Optimization](https://arxiv.org/abs/2612.16122) | 提出完全去中心化算法DMI-OGD，通过隐式近端更新与加权Fréchet均值共识相结合，在Hadamard流形上首次实现去除曲率依赖的近最优遗憾界——测地凸损失下为O(N^{5/4}ρ^{-1/2}√T)，强测地凸损失下为O(N^{3/2}ρ^{-1}log T)。 |
| [^157] | [Understanding Neural Network Reparameterization in Geophysical Inversion from an Optimization Perspective](https://arxiv.org/abs/2612.16121) | 从优化视角揭示地球物理反演中测试时学习的收益不仅源于网络的归纳偏置，还源于优化器的隐式偏置，并且学习率可用于调控反演模型边界的光滑度与目标体的紧凑度。 |
| [^158] | [ReTRY: Reusable Tree Representations Yielding Explanations across Interaction Orders and Indices](https://arxiv.org/abs/2612.16101) | ReTRY 通过将与阶数和指数无关的计算编译为最小维度的可复用状态，实现了树集成交互解释的高效复用——首次查询运行时间与现有基线相当，而后续每次查询仅需不到 1 微秒。 |
| [^159] | [CUPA: Direct Uplift Learning with LLM Counterfactual Profiles for Advertiser Rebate Allocation](https://arxiv.org/abs/2612.16098) | 该论文提出了CUPA框架，利用大语言模型生成反事实画像并通过直接的激励后响应-增益分解，识别真正受返点激励影响而采纳预算提升建议的广告主，从而实现更有效的广告主返点分配。 |
| [^160] | [Teaching Masked Diffusion Language Models to Say Nothing](https://arxiv.org/abs/2612.16095) | 提出 Token 弃权训练（TAT），通过引入专用空 token（<|null|>）教会掩码扩散语言模型放弃填充不必要的掩码位置，从而在单步扩散中完成模板填充，实现 100% 模式合规且吞吐量达同等规模自回归模型的 3.8 倍。 |
| [^161] | [Instrumental-Variable Causal Representation Learning with Correlated Disturbances](https://arxiv.org/abs/2612.16087) | 本文提出IV-CRL方法，证明了在相关扰动和未测量混杂存在的情况下，工具变量仍可从潜变量的线性混合中一致地识别并恢复真实的因果有向图结构。 |
| [^162] | [APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving](https://arxiv.org/abs/2612.16084) | APRO-MoE提出嵌套权重表示方法，在内存中为每个专家保留可执行的低精度基础版本，仅在进行精度升级时从SSD读取缺失的精细化数据，并结合基于路由历史的自适应精度选择策略，实现高效的本地MoE推理服务。 |
| [^163] | [Video-CER: Annotation-Free Grounded Video Understanding via Counterfactual Evidence Rewards](https://arxiv.org/abs/2612.16076) | Video-CER 提出了一种无需时序标注的强化学习框架，通过充分性与必要性两种反事实证据奖励，让视频问答模型在回答问题的同时学会定位支持答案的视频片段，从而实现无标注的接地视频理解。 |
| [^164] | [What Is a Domain Theory Worth? Data Efficiency of Rule-Compiled Networks Trained by Abductive Local Credit](https://arxiv.org/abs/2612.16069) | 该论文提出将专家领域规则（与/或/m选n理论）编译进神经网络，并采用无需梯度传播的溯因局部信用规则进行训练——仅需至多64个样本即可完成反馈权重初始化，同时将领域理论本身的价值与训练增益分离量化，显著提升了小样本场景下的数据效率。 |
| [^165] | [Finite-Resolution Information in Gaussian Covariance Sketches](https://arxiv.org/abs/2612.16060) | 该论文证明了高斯协方差草图的双侧Hellinger信息比较——信息系数须在有效信号 ρ/(1+ρx) 处取值——并由此刻画了共享低维子空间估计在异构与同构任务下的极小极大风险。 |
| [^166] | [GUIDE: Error-Guided Masking for Diffusion Refinement of Autoregressive Drafts](https://arxiv.org/abs/2612.16051) | GUIDE利用语言模型评判器定位首个错误行，只编辑存在错误的草稿并从错误处开始重写，从而在GSM8K测试上达到62.3%的准确率，显著超过SpecRef基线的55.0%。 |
| [^167] | [CreSTAL: An In Silico Reinforcement Learning Environment for Targeted Materials Editing](https://arxiv.org/abs/2612.16035) | CreSTAL是一个用于训练语言模型靶向编辑晶体材料性质的计算机模拟强化学习环境，配套发布261万次编辑评估的开放数据集，经强化学习微调的Qwen3-4B在1000个测试材料上取得了最优的带隙目标命中率。 |
| [^168] | [Stand Alone, Improve Together: Distributed Error-Aware Collaborative Inference for Edge Large Language Models](https://arxiv.org/abs/2612.16026) | 提出了分布式误差感知协同推理框架DEAC，由辅助设备异步计算量化误差校正信号并注入后续层，使主设备无需等待即可运行量化大语言模型，在不增加受限设备计算负担的前提下恢复精度。 |
| [^169] | [DReS: Balancing Dominant and Residual Spectral Supervision for Time-Series Forecasting](https://arxiv.org/abs/2612.16007) | 提出了一种频率感知损失函数DReS，通过区分主导频谱与残差频谱的监督强度，解决了传统MSE损失中高能量频率主导梯度、残差分量欠优化的偏差问题，从而提升时间序列预测精度。 |
| [^170] | [Resolving Variational Antiparallel Equilibrium and Curvature Bottlenecks in Deep Biharmonic PDEs](https://arxiv.org/abs/2612.16006) | 本文通过大规模系统实验揭示了 Deep Ritz 求解器在双调和 PDE 上的核心瓶颈——欧拉-拉格朗日力平衡导致内部与边界梯度进入反平行平衡态从而使多任务梯度手术失效，并证明自然梯度预条件处理可将次级曲率提升 3,136 倍以突破该瓶颈，同时给出精确 O(β⁻¹) 惩罚下限等理论分析。 |
| [^171] | [Physiological Parameter Recovery from Few-Qubit Quantum Encodings of Biosignals](https://arxiv.org/abs/2612.16002) | 该研究系统评估了五种量子编码器在语音、ECG、PPG和EEG生物信号上的生理参数恢复精度，发现12量子比特的半程乘积编码能保留85%–95%以上的原始描述符信息，其恢复精度甚至优于匹配维度的经典PCA降维，且旋转范围与量子比特频率位置的选择对恢复效果有显著影响。 |
| [^172] | [Optimal Crystal Flow for Fast and Reliable Crystal Generation](https://arxiv.org/abs/2612.15987) | 提出最优晶体流（OCFlow）框架，通过解决晶体内部样本歧义来缩短条件坐标位移，大幅减少采样步骤，并在分布外（尤其是更大体系）的晶体生成中实现更优的有效性和稳定性。 |
| [^173] | [Your Research Loop Is Measuring Noise: Accept Rules for Autonomous Experimentation](https://arxiv.org/abs/2612.15967) | 该论文通过对已发表的 LLM 蒸馏与量化流水线进行 480 次重复实验，测量出自主研究循环中“效应与噪声之比”（ρ）极小，量化器本身引入的噪声与重新执行整个流水线的噪声相当，证明仅凭单次运行就接受改进的决策规则会把噪声误判为真实效应，并据此提出更合理的实验接受规则。 |
| [^174] | [Surrogate Choice Shapes Black-Box Optimization Benchmarking Conclusions: An Industrial Case Study](https://arxiv.org/abs/2612.15966) | 这项基于585个工业广告排序调优数据集的案例研究表明，代理模型的选择会改变黑盒优化基准测试的结论：交叉验证精度最高的树模型反而不如线性模型能可靠复现真实评估下贝叶斯优化优于随机搜索的排序，故单凭交叉验证精度无法认证代理基准。 |
| [^175] | [BOING: Optimizing Bayesian Optimization with Information Geometry](https://arxiv.org/abs/2612.15950) | BOING利用采集函数统计流形的信息几何，在低维流形上单步完成优化，为高维贝叶斯优化带来数倍的采集函数优化加速与更优性能。 |
| [^176] | [Who explains the explanations? Correctness, Memory, Shape and Streams](https://arxiv.org/abs/2612.15941) | 论文主张生成预测值的算法应当自我解释而非依赖第三方解释器，并以TreeSHAP为例指出其快速数值实现仅在有限基准测试验证过的条件下才精确，正确性应通过计算时廉价的检查来保障，而非依靠基准测试间接推导。 |
| [^177] | [LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine](https://arxiv.org/abs/2612.15928) | LoopBit通过共享三值核心加每次迭代独立的16位低秩修正，将稠密模型蒸馏转换为低比特循环模型，使循环学会精炼而非重复，并可用强化学习单独优化循环以恢复长链推理能力，且不增加模型体积。 |
| [^178] | [Accelerating QSAR Modeling with Human-AI Collaboration: A Case Study from a Computational Blind Challenge](https://arxiv.org/abs/2612.15914) | 本文以OpenADMET PXR盲测挑战为案例，证明LLM驱动的智能体结合人类战略指导的人机协作方式，可在约12天内高效构建出具有竞争力的QSAR模型，最终在100个参赛作品中排名第13并跻身最高性能的Tier 1组。 |
| [^179] | [Compute buys capacity, not honesty: the time and requirements for raising alignment](https://arxiv.org/abs/2612.15899) | 随着训练算力增长，大语言模型的能力（准确率）持续提升，但诚实性水平停滞不变，只是不诚实的形式从回避转向说谎，表明算力能买到能力却买不到诚实，对齐的提升需要专门的投入和时间。 |
| [^180] | [Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation](https://arxiv.org/abs/2612.15895) | 该论文指出单纯以加速比衡量智能体内核生成的进展是不可靠的，并提出以能力（达到硬件速度上限的百分比）、正确性（满足生产契约）和覆盖度（适用输入形状范围）这三个一等目标作为评估内核的新框架。 |
| [^181] | [Geometric Calibration for Phase-free Sensing: Correlation on Groups, Fusion on Graphs](https://arxiv.org/abs/2612.15894) | 该论文提出G2Cal方法，仅利用雷达回波，通过群上的相关估计与传感器图上的鲁棒最小二乘融合，无需专门标定传输即可同时估计分布式无线感知网络中节点间的相对位姿与时钟偏移。 |
| [^182] | [Question-Bottleneck Scoring: Decomposing Expert Judgment into Questions for Decision Models](https://arxiv.org/abs/2612.15884) | 本文提出问题瓶颈评分（QBS），将专家难以特征化的整体判断分解为通俗的“是/否”问题，由返回答案概率的语言模型作答，再用逻辑回归加权答案的对数几率构建决策模型，并在金融公司的欺诈账户风险预测任务上验证了其有效性。 |
| [^183] | [Latent Quantization and Entropy Coding for CSI Feedback in Time-Varying Massive MIMO](https://arxiv.org/abs/2612.15879) | 该论文提出了一种基于k记忆马尔可夫变分自编码器的时变大规模MIMO数字CSI反馈框架，通过将潜在量化与定长打包或霍夫曼编码相结合生成可独立解码的反馈报告，并系统比较了训练后量化与量化感知训练在不同比特预算下的性能表现。 |
| [^184] | [RoLGaL: Robust Learning for CVR Prediction via Guardrail-Guided Labeling](https://arxiv.org/abs/2612.15876) | RoLGaL框架通过标签扩散、护栏引导校正和多头条辅助架构，将调整后的标签仅用于辅助监督任务，从而在持续CVR训练中抵御非平稳标签噪声、避免灾难性遗忘，同时保持主头校准且零推理延迟开销，在Criteo数据集上实现AUC提升0.25%、LogLoss降低0.55%。 |
| [^185] | [Asymptotically optimal regret in stochastic bandits via log-optimal asymptotic e-values](https://arxiv.org/abs/2612.15875) | 本文证明了单个anytime策略能在所有随机老虎机实例上达到Burnetas–Katehakis后悔下界，当且仅当存在一个能以最优速率累积对数证据的双臂渐近e过程，并进一步刻画了渐近有效e值的最大对数增长率为inf_{P∈P} D(Q‖P)。 |
| [^186] | [Showing Its Hand: Gradient Inversion Attacks Against Vision-Language-Action Models](https://arxiv.org/abs/2612.15873) | 该论文首次系统研究了针对视觉-语言-动作模型的梯度反演攻击，提出“动作通路攻击”方法逐层破解可训练层，揭示了联邦微调中仅传输梯度并不能保护客户端演示数据和动作隐私。 |
| [^187] | [Analytic policy gradients for contact-rich loco-manipulation in soft robots](https://arxiv.org/abs/2612.15864) | 该论文证明解析策略梯度可用于软机器人的接触丰富移动操作任务，单个智能体在一块GPU上不到一分钟内即学会定位、运球和射门等足球技能，且多智能体场景下无需行为塑形便涌现出协作传球与竞争防守行为。 |
| [^188] | [ChemWind-GNN: A Physics-Informed Graph Neural Network for Joint PM2.5 and O3 Forecasting](https://arxiv.org/abs/2612.15849) | 该论文提出ChemWind-GNN，一种物理信息驱动的化学感知图神经网络，通过动态风向图、跨物种注意力机制实现PM2.5与O3联合预报，并利用反事实干预框架验证（而非假设）模型对大气传输与光化学耦合机制的因果依赖。 |
| [^189] | [Don't Differentiate Your Future Self: Deep Learning with Best-Response Gradients for a Markov Perfect Equilibrium](https://arxiv.org/abs/2612.15847) | 该论文提出将最优反应梯度与神经网络频谱偏置相结合的深度学习方法，首次可靠求解了四分之一世纪以来无法计算的准几何贴现最优增长模型的马尔可夫完美均衡，并在大鱼战争博弈中验证了该方法的有效性。 |
| [^190] | [A Systematic Evaluation of Fine-Tuning Strategies for Selected Graph Foundation Models in Molecular Property Prediction](https://arxiv.org/abs/2612.15846) | 本研究系统评估了图基础模型在分子性质预测中的多种微调策略，发现迁移效果强烈依赖于预训练与下游数据分布的对齐程度，且在对齐良好的情形下全参数微调通常表现最佳。 |
| [^191] | [Adversarial Transferability as a Layerwise Representation Probe in Robust Deep Neural Networks](https://arxiv.org/abs/2612.15845) | 本文提出将对对抗样本的可迁移性作为探测工具，用于分析鲁棒深度神经网络内部的逐层表示，以揭示不同模型共同失败背后所反映的内部表示相似性。 |
| [^192] | [A Protocol-Based XAI Framework for 5G Intrusion Detection](https://arxiv.org/abs/2612.15844) | 该论文提出了一种基于干预式TreeSHAP、按协议分层对比解释的可解释AI框架，确保5G入侵检测中不同协议的流量特征互不混淆，并通过实验验证了关键行为特征对检测决策的重要性。 |
| [^193] | [Preserving Classifiers Across Encoder Updates Without Labels](https://arxiv.org/abs/2612.15840) | 提出一种无需原始标签的方法，仅利用两个编码器对无标签输入的嵌入，通过直接分数回归将线性分类器迁移到新编码器，在视觉基准上相比Procrustes迁移显著提升平均准确率。 |
| [^194] | [Healing Unlocks Deep Cross-Layer KV Cache Compression](https://arxiv.org/abs/2612.15818) | 该论文提出通过"healing"蒸馏离线训练的轻量级线性编码器-解码器，将每16个连续层的KV缓存压缩为每个token仅一个潜向量，突破了现有跨层共享方法最高20倍的压缩率限制。 |
| [^195] | [Does machine learning on Raman spectra still need preprocessing? A benchmark from chemometrics to tabular foundation models](https://arxiv.org/abs/2612.15816) | 该大规模基准测试（26种预处理配方×15个模型×46个数据集上的118个任务）表明，在拉曼光谱机器学习中，模型选择对误差的影响大于预处理配方的选择。 |
| [^196] | [CellDev-LLM: A Multimodal Large Language Model Framework for Predicting Cellular Dynamics during Caenorhabditis elegans Embryogenesis](https://arxiv.org/abs/2612.15808) | CellDev-LLM 将线虫胚胎中单个细胞的尺寸、年龄与基因表达历史窗口序列化为文本（可选结合细胞图像），利用冻结的 Gemma 3 嵌入训练轻量级预测器，可在与最佳传统基线相当的水平上预测细胞的终末命运、分裂时间及未来测量。 |
| [^197] | [Performant Generative AI with Quantum Priors](https://arxiv.org/abs/2612.15807) | 该研究将量子退火处理器生成的4096量子比特自旋玻璃分布作为大规模非玻尔兹曼先验融入图像生成框架，并通过哈密顿量感知桥接、混合空间分布匹配和投影判别器等技术创新，实现了具有竞争力的生成性能。 |
| [^198] | [Instance-Dependent Conformal Prediction with Temporal Adaptation for Time-Series Forecasting](https://arxiv.org/abs/2612.15806) | 该论文提出了一种结合实例相关自适应与时序自适应的共形预测框架，利用模型预测的不确定性归一化残差并持续更新校准窗口，使时间序列预测区间既能反映单个预测实例的难度，又能适应时间分布变化。 |
| [^199] | [Module Map-Assisted Double Metric Learning for Graph Construction in Graph Neural Network-Based Particle Tracking](https://arxiv.org/abs/2612.15804) | 本文提出一种模块图辅助的双重度量学习方法，将高效的查找表式图构建与神经网络学习的度量空间相结合，以改进高亮度LHC粒子径迹重建中图神经网络的图构建阶段。 |
| [^200] | [vCheck: Formally Verified Checkpointing for LLM Training](https://arxiv.org/abs/2612.15803) | vCheck 是首个经过形式化验证的大语言模型训练异步检查点机制，通过验证高效异步设计的正确性，避免了错误检查点在恢复时无声地破坏模型权重训练的问题。 |
| [^201] | [ReForge: LLM-Guided Redesign of High-Strength Steels for Lower Raw-Material Cost](https://arxiv.org/abs/2612.15802) | ReForge是一个将大语言模型定义搜索空间、多目标优化器和机器学习性能预测器三者耦合的框架，可在保持机械性能的前提下重新设计超高强度钢以降低原材料成本。 |
| [^202] | [SER-RS: Selection-Evidence Recycling for Randomized Smoothing](https://arxiv.org/abs/2612.15797) | SER-RS通过复用序贯随机平滑中原本被丢弃的选择集合证据，并仅用依赖于类别数的因子校正选择偏差，在保证认证有效性的同时实现提前停止、将前向传播次数近乎减半。 |
| [^203] | [Learning Curves: Mathematics, Psychology, Cybernetics, Machine Learning](https://arxiv.org/abs/2612.15778) | 该专著提出了活动与经验形成的统一数学模型，将过去百年间心理学、控制论与机器学习中的三余种学习曲线模型纳入同一框架，使指数、逻辑斯蒂和幂律曲线成为其特例。 |
| [^204] | [Inter-domain Inference for Gaussian Process Variational Autoencoders](https://arxiv.org/abs/2612.15755) | 该论文提出了一种基于一般线性泛函诱导变量的可扩展GPVAE推断框架，将标准诱导点推断作为特例，并支持通过傅里叶特征等诱导特征灵活引入算子相关的表示与计算结构。 |
| [^205] | [Unsupervised Compositional Generalization with Linear Additive Energy Models](https://arxiv.org/abs/2612.15750) | 本文为线性加性能量模型建立了无监督组合泛化的可辨识性理论，证明在能量差分向量线性独立的条件下，拟合无标签数据边际分布即可在置换与比特翻转意义下辨识潜在二值属性，并刻画了仅观测部分组合时仍能实现属性解耦所需的几何条件。 |
| [^206] | [HellingerIEP: Stable Domain Adaptation under Contaminated Covariate Shift](https://arxiv.org/abs/2612.15735) | 提出HellingerIEP方法，通过将密度比的平方根参数化转化为凸优化问题，在无标签目标样本受污染的协变量偏移场景下实现稳定的域适应，并给出一致性与渐近正态性的理论保证。 |
| [^207] | [HealDA v2: Scaling AI data assimilation until it outperforms its own training target](https://arxiv.org/abs/2612.15734) | HealDA v2通过扩展观测数据组合、重新设计视频数据同化架构并直接在业务观测存档上训练，将仅依赖观测的AI数据同化扩展至业务可用的初始条件，使其预报技巧超越自身训练目标ERA5，消除了此前12至24小时的预报提前期差距。 |
| [^208] | [Teach One Model, Read It in Another: Moving Fine-Tuned Facts Between LLMs Without Training](https://arxiv.org/abs/2612.15723) | 该论文发现仅输出判定词元的模型在LoRA微调后仍会以姓名处的早期层向量形式存储所学事实，并且通过在不相关姓名上拟合的线性映射，可以无需任何训练就将这些事实在来自不同开发商的LLM之间迁移。 |
| [^209] | [Effective temperature prediction for Gaia eclipsing binaries using ensemble of random forest models](https://arxiv.org/abs/2612.15712) | 本研究构建了一个仅基于盖亚DR3测光和食双星目录参量（刻意排除视差以保证独立性）的四模型随机森林集成框架，为约89.4万颗缺乏有效温度估计的盖亚食双星预测有效温度。 |
| [^210] | [Estimation and Inference for Matrix Factor Models with Unknown Loading Groups](https://arxiv.org/abs/2612.15700) | 本文提出具有潜在分组结构的矩阵因子模型，能以概率趋近于1精确恢复未知的行列分组并达到先知估计量的效果，其收敛速度仅取决于分组数目而非矩阵维度，且组级载荷与因子的估计量无需聚类调整即具有渐近正态性。 |
| [^211] | [Harness/Model Co-Design at the Architectural Level via Programmable Latent Context](https://arxiv.org/abs/2612.15697) | 提出在架构层面实现Harness与模型的协同设计，通过可编程的激活上下文（以输入层嵌入、隐藏层残差或KV对形式写入模型的潜在值），使之前被截断或摘要化的信息在不溢出上下文窗口的前提下高效呈现给模型。 |
| [^212] | [Bridging Imaging and Spectroscopy: A Probabilistic Multi-Modal Framework for Galaxy Property Inference](https://arxiv.org/abs/2612.15637) | 该论文提出一个概率性多模态框架，将测光成像与光谱数据联合映射到共享隐空间，实现星系性质的统一推断，从而克服两类数据异质性带来的挑战并增强宇宙学分析能力。 |
| [^213] | [When Do Two Hops Suffice?Learning Reusable Composition in Looped Transformers](https://arxiv.org/abs/2612.15632) | 本文通过因果干预揭示循环Transformer在浅层监督下崩溃源于表示接口失败而非原子能力缺失，并提出仅用≤2跳答案、将浅层执行对齐与等待状态约束相结合的方法，即可在无需路由门控、测试时离散化或更深标签的情况下训练标准循环Transformer学习可复用的组合推理。 |
| [^214] | [Reasoning About the wrong Request: Chain-of-Thought and Harm Recognition in Low-Resource African Languages](https://arxiv.org/abs/2612.15628) | 思维链监督在低资源非洲语言中大幅失效：模型常在推理前就误读有害请求，导致仅读取推理内容的监控器对英语有害请求的检出率为85-89%，但在斯瓦希里语和基尼亚卢旺达语中分别降至47-67%和45-60%。 |
| [^215] | [SafeDecontam: Risk-Controlled Benchmark Decontamination](https://arxiv.org/abs/2612.15610) | SafeDecontam 提出了一种风险可控的源级基准数据去污染方法，利用校准后的单侧容忍程序在高召回率的同时严格控制误删正当材料的风险。 |
| [^216] | [$f$-Differential Privacy Auditing without Distributional Assumptions](https://arxiv.org/abs/2612.15603) | 提出了一种无需单调性、平滑性或参数化权衡曲线族等分布假设的 $f$-差分隐私审计方法，能准确逼近权衡函数并提供高置信度的隐私下界保证。 |
| [^217] | [Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening](https://arxiv.org/abs/2612.15599) | 该研究将40篇生成式AI简历筛选偏见审计论文的评估设计分解为46个设计维度，并通过762次反事实评估证明，看似细微的评估设计选择差异会显著改变研究结论，表明AI偏见评估的结果在很大程度上是研究者设计选择的产物。 |
| [^218] | [A-PIKS: Active Learning for Physics-Informed Kernel Methods](https://arxiv.org/abs/2612.15598) | 提出A-PIKS两阶段贪心主动学习算法，利用已知线性微分方程产生的微分观测来指导函数值观测点的选择，从而在给定预测精度下显著减少所需的函数值观测数量。 |
| [^219] | [CodeSpec: Interpretable Spectrum-to-Molecular-Graph Translation via Dual Codebooks](https://arxiv.org/abs/2612.15597) | CodeSpec提出一种基于双离散码本的跨模态翻译框架，通过环境感知的分子图分词器和保留诊断峰形态的光谱分词器，实现从振动光谱到分子图的可解释从头分子结构解析。 |
| [^220] | [PACT: A Self-Explaining Scoring Function for Protein-Ligand Binding Affinity with Context-Dependent Interaction Terms](https://arxiv.org/abs/2612.15593) | PACT提出了一种自解释的蛋白质-配体结合亲和力评分函数，其输出可精确分解为十二个上下文依赖相互作用通道上的原子-残基贡献，在保持与最强基线相当的预测精度的同时，提供忠实且可复现的解释。 |
| [^221] | [Learning Transition States and Reaction Barriers Efficiently through Uncertainty-Driven Dynamics with Machine Learning Interatomic Potentials](https://arxiv.org/abs/2612.15586) | 提出不确定性驱动的主动学习方法UDD-AL，通过让分子动力学偏向采样模型集合分歧的构型，即使在300 K低温下也能高效捕获过渡态相关数据并准确预测反应势垒，避免了传统方法所需的高温AIMD训练。 |
| [^222] | [Sampling or Coordination? Cost-Accuracy Frontiers for Homogeneous Small-Model LLM Agent Workflows](https://arxiv.org/abs/2612.15580) | 研究发现，在相同token预算下，多智能体协调工作流（辩论、生成器-评估器、规划器-执行器）的准确率并不优于简单的自洽性多数投票采样，反而要多消耗高达3.1倍的token。 |
| [^223] | [ATOMTRICK: Equivariant Force Fields via O(2)-Linear Projections](https://arxiv.org/abs/2612.15579) | 该论文提出 ATOMTRICK，将原子隐状态解读为环境函数的展开，通过关于键轴的 O(2)-等变线性映射实现原子间“改变原点”并提取发送方影响，从而构建出物理意义更明确、对称性约束比现有模型更严格的等变机器学习力场。 |
| [^224] | [DSTFT: A Dual-Stream Time-Frequency Transformer for EEG-Based Alzheimer's and Frontotemporal Dementia Detection](https://arxiv.org/abs/2612.15572) | 提出了双流时频Transformer（DSTFT），通过并行卷积分支同时处理原始脑电信号及其频谱特征并进行门控融合，实现了阿尔茨海默病与额颞叶痴呆的有效鉴别检测。 |
| [^225] | [A Trustworthy Fuzzy State-Space Framework for Explainable Data-Driven System Identification](https://arxiv.org/abs/2612.15570) | 该论文提出了一种可解释模糊状态空间（xFSS）模型，通过加性结构、前件与后件解耦的广义模糊映射以及基于注意力的调度器，在保证稳定性和规则级可解释性的同时，提升了数据驱动非线性系统辨识的准确性与表示能力。 |
| [^226] | [FarmDirect: Data-driven pricing and risk-adjusted allocation for Ghanaian tomato markets](https://arxiv.org/abs/2612.15565) | 该论文基于加纳番茄市场的政府价格数据，构建了涵盖价格预测、市场聚类、马科维茨式风险调整配置和农户销售行为模拟的四位一体框架，发现价格水平与价格波动性是基本独立的属性，并据此将供应优化配置到少数能够平衡预期收益与风险的市场。 |
| [^227] | [Fractional Orienteering Problem: Ant Colony Heuristic and Application to Tourist Trip Desig](https://arxiv.org/abs/2612.15563) | 本文针对以最大化游览时间与旅行时间比值为目标的分数定向问题，提出了基于Charnes-Cooper变换的整数线性分式规划模型及蚁群元启发式求解算法，并通过真实旅游行程设计案例验证了其应用价值。 |
| [^228] | [Evaluating the Impact of Gender on Facial Expression Recognition](https://arxiv.org/abs/2612.15560) | 该研究通过在仅男性、仅女性和混合数据集上训练和测试五种深度学习模型，系统评估了性别对面部表情识别的偏见影响，并采用多种偏见度量指标以推动构建更公平、更准确的FER系统。 |
| [^229] | [Verdicts, Not Traces: Cross-Layer Profiling of Language-Model Training with an In-Process Rules Engine](https://arxiv.org/abs/2612.15542) | 提出进程内 PyTorch 剖析器 torchguard，通过持续评估运维自定义的 YAML 规则，输出带证据的“裁决”而非重量级追踪，并与 stallscope 和 nccl-doctor 构成跨层诊断栈，能以近乎零开销、无需逐模型调优地清晰区分三种不同架构的语言模型训练。 |
| [^230] | [HQ-PIDT: A Hybrid Quantum Physics-Informed Decision Transformer for Resilient Distribution System Restoration Under Uncertainty](https://arxiv.org/abs/2612.15541) | 提出混合量子物理信息决策Transformer（HQ-PIDT），在动态和不确定运行条件下实现配电网弹性恢复的顺序开关决策。 |
| [^231] | [Capacity-Law Serving of a 235B Mixture-of-Experts Model on 32 GB Host Memory: Routing Traces and Union Demand on a Consumer SSD](https://arxiv.org/abs/2612.15529) | 该研究通过O_DIRECT从消费级SSD流式加载专家权重，在仅32 GB内存的桌面机上成功运行2350亿参数的MoE大模型，并发布94层路由轨迹，证明4-token窗口内唯一专家的并集需求（约19个）超过缓存容量，从而揭示了缓存与预取无法消除访存瓶颈的“容量定律”。 |
| [^232] | [Faithfulness Under Pressure: Evaluating Hallucination Detectors for Financial RAG](https://arxiv.org/abs/2612.15528) | 本文对金融RAG场景下的内在幻觉检测方法进行了系统比较（涵盖DSPy提示优化、微调检测器、编码器检测器和LLM-as-Judge），并构建了金融领域专用的平衡幻觉检测基准FinDER-HD，同时通过PHANTOM评估了模型在申报文件级长上下文下的鲁棒性。 |
| [^233] | [Model-Free OSP by Encoding Spectral Sensitivity and Modal Assurance Redundancy as a Quadratic Unconstrained Binary Optimisation Problem](https://arxiv.org/abs/2612.15519) | 本文提出一种无需有限元模型的最优传感器布置方法，将谱敏感性和谱模态置信度冗余两个目标编码为QUBO优化问题并用模拟退火求解，克服了传统贪婪算法易陷入局部最优及依赖校准模型的局限。 |
| [^234] | [Climate-Native Machine Learning for Annual Power Conversion Efficiency Forecasting of Organic Photovoltaic Donor Materials](https://arxiv.org/abs/2612.15493) | 该论文提出了一种气候原生机器学习框架，将量子力学分子动力学、3D等变图神经网络与NASA气象数据驱动的序列模型相结合，以预测有机光伏给体材料在热带高温环境下的年度功率转换效率，突破了传统298.15 K平衡构型虚拟筛选的局限。 |
| [^235] | [Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening](https://arxiv.org/abs/2612.15285) | 论文提出了每个基学习器拥有独特特征的新颖可解释堆叠泛化框架，并以此为核心构建了端到端的AI辅助幼儿发育健康语音筛查系统SABAY。 |
| [^236] | [When a Teacher Contradicts Its Own Rules: Rule-Constrained On-Policy Distillation](https://arxiv.org/abs/2612.15222) | RC-OPD通过利用样本级的规则判断修正教师模型的决策目标，并借助加权伯努利I-投影在对数几率空间中修复教师整体决策与其规则评分之间的矛盾，显著提升了学生模型在多项规则约束任务上的表现。 |
| [^237] | [DiZO: Sample-Heterogeneity-Aware Direction Reweighting for Zeroth-Order Fine-Tuning of Large Language Models](https://arxiv.org/abs/2612.15221) | DiZO提出了一种方向重加权的零阶优化方法，通过跨方向方差区分难样本与易样本，从难样本中估计下降信号、从易样本中估计方向噪声，从而在大语言模型内存受限的微调场景下提升优化可靠性。 |
| [^238] | [LORE: Learning to Omit Redundant Experts](https://arxiv.org/abs/2612.15200) | LORE通过在剪枝前的适配训练中为专家分配基于受欢迎程度的差异化路由成本，并将预期路由成本作为辅助损失，使模型学会依赖更少的专家，从而使冗余专家在剪枝后仍能保持性能。 |
| [^239] | [Scorer-Constrained Residual Feature Adaptation for LiDAR Out-of-Distribution Detection](https://arxiv.org/abs/2612.15134) | 提出一种评分器约束的残差特征自适应框架（RFA），通过冻结骨干网络、语义头和OOD评分器，仅利用零初始化特征残差与去偏离群值暴露策略，在不损害语义分割且几乎不增加参数的前提下高效改进激光雷达分布外检测。 |
| [^240] | [Heterogeneous Dose-Response Surface Estimation via Blockwise Decomposition under Limited Overlap](https://arxiv.org/abs/2612.15032) | 本文提出基于低维处理子集的分块投影因果曲面方法，实现对全局异质剂量-反应曲面的精确分解，从而克服有限重叠下高维曲面估计困难与部分区域不可识别的问题。 |
| [^241] | [CoPE: Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning](https://arxiv.org/abs/2612.14972) | CoPE将后训练剪枝建模为一系列相互依赖的稀疏投影，通过校正后的投影目标与曲率矩阵，在同一条稀疏重构目标中同时校正层间传播误差和注意力投影间的耦合误差，从而提升剪枝后大语言模型的性能。 |
| [^242] | [SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation](https://arxiv.org/abs/2612.14607) | 提出独立纯CUDA渲染引擎SpatialRT，将物理仿真与视觉渲染完全解耦，实现照片级真实感具身仿真超过200倍的加速，并配套发布连通街道、空域与室内空间的城市规模交互式世界SpatialWorld。 |
| [^243] | [GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with Goal-Conditioned World Models and Anytime-Valid Tests](https://arxiv.org/abs/2612.14080) | GAIT利用自监督训练的目标条件世界模型对智能体行为进行逆向规划评分，并通过累积似然比的任意时有效e-过程（Ville不等式保证全程误报率有界）来检验行为是否符合声明意图，一旦证据越阈即拦截后续动作。 |
| [^244] | [Knowledge distillation on regression tasks for healthcare time series using neural ordinary differential equations](https://arxiv.org/abs/2612.14033) | 该论文提出了一种基于残差分布散度的新颖损失函数的知识蒸馏方法，将大型教师模型的知识迁移到轻量级的神经常微分方程模型中，用于医疗时间序列回归任务，并能有效减轻异常值的影响。 |
| [^245] | [A Systematic Study of Dysarthric Speech Recognition across Etiologies and Severity Levels](https://arxiv.org/abs/2612.13859) | 该研究基于Speech Accessibility Project数据集，系统评估了TDT与RNNT两种架构在五种构音障碍病因下的识别性能，并通过融合病因与严重程度标签的多任务学习微调，将词错误率降至15.54%（相对降低31.8%）。 |
| [^246] | [Recovery, Transfer and Forgetting with On-Policy Distillation](https://arxiv.org/abs/2612.13544) | 该论文系统研究了在线策略蒸馏中学生模型对教师专业能力的恢复、向未见领域的迁移以及对未覆盖技能的遗忘，发现学生模型能够恢复教师模型95%以上的专业能力。 |
| [^247] | [Poisson-Kernel Attention Initialization for Sparse MoE Pretraining](https://arxiv.org/abs/2612.12933) | 该论文提出一种基于泊松核、无需超参数的多尺度注意力初始化方法，利用RoPE频率层级初始化query-key偏置并缩放输出投影，有效解决了稀疏MoE预训练中浅层专家过早停止更新的问题，并以显著更少的训练token达到基线验证损失。 |
| [^248] | [Rethinking Masking Policies for Federated Masked Image Modeling under Data Heterogeneity](https://arxiv.org/abs/2612.12804) | 该论文通过理论分析确立掩码策略是数据异构下联邦MIM鲁棒性的关键因素，并提出结合原型引导掩码与自适应重建加权的即插即用框架FedProtoMask，以解决non-IID客户端间随机掩码不一致的问题。 |
| [^249] | [Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning](https://arxiv.org/abs/2612.12704) | 该论文提出自适应上下文校准（ACC）框架，利用轻量级神经网络将校准过程转化为黑盒前向计算，克服了传统固定模板和静态先验校准方法在复杂多样化提示场景下适应性差、性能下降的问题。 |
| [^250] | [Match While Alive: A Survival View of On-Policy Trajectory Distillation](https://arxiv.org/abs/2612.12553) | 该论文将在线策略蒸馏重新表述为具有潜在生存时间的生存问题，提出基于Cox比例风险模型的Cox-OPD方法，通过累积风险对匹配目标进行加权，解决了教师监督在不同轨迹上相关性不一致的问题。 |
| [^251] | [The Nature of Optimization in Deep Learning](https://arxiv.org/abs/2612.12284) | 该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。 |
| [^252] | [SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal Prediction with Extremely Data-Scarce Classes](https://arxiv.org/abs/2612.12149) | SURE-CP通过从支持集学习校准共享结构、将校准分数按组汇集以估计组特定阈值，在每类校准数据极端稀缺的多类别分类中显著减少欠覆盖类别并提升保形预测的类别级可靠性。 |
| [^253] | [Photo-ConceptARC: Can Photorealistic Analogies Improve Abstract Reasoning?](https://arxiv.org/abs/2612.11249) | 本研究构建了全部160个ConceptARC任务的照片级真实感改编版本Photo-ConceptARC，发现将照片示例与整数网格结合可提升大型推理模型的抽象推理准确率，且整数网格、渲染网格与照片三者结合时性能最佳。 |
| [^254] | [State-Assisted Guidance for Efficient Visual Reinforcement Learning](https://arxiv.org/abs/2612.11022) | 提出SAGE方法，利用模拟器提供的物理状态向量，通过非对称对比学习、辅助动力学与奖励预测正则化以及师生策略蒸馏来引导视觉强化学习，并逐步提高纯视觉策略的环境交互比例，从而显著提升样本效率。 |
| [^255] | [MolREA: Reaction-Effect Augmented Molecular Representation Learning for Property Prediction](https://arxiv.org/abs/2612.10485) | MolREA 通过在预测时引入反应上下文——利用单步逆合成获取候选前体并借助预训练学习反应效应信号——来增强分子表示学习，在 QM9、MoleculeNet 和 MoleculeACE 等基准上显著提升了分子性质预测性能，尤其擅长处理活性悬崖分子。 |
| [^256] | [Tolerance-Aware Reservoir Property Prediction from Wireline Logs: Representation Complementarity, Decision Sensitivity, and Offline Transfer](https://arxiv.org/abs/2612.10411) | 该论文提出一种容差感知的模块化框架，通过耦合目标特定梯度提升树、全井深度序列网络、条件分布估计与度量对齐的动作解码来预测储层物性，并在公开 Volve 数据集和工业数据集上证明了不同模型表征能力的互补性，其中带含水饱和度门控的树模型以 0.10619 的 RMSE 超越基线方法。 |
| [^257] | [Forensic Localization in LLM Multi-Agent Systems](https://arxiv.org/abs/2612.09438) | 该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。 |
| [^258] | [TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models](https://arxiv.org/abs/2612.09098) | 本文提出TransLatent，首个支持下一词元预测的语言模型残差流统一坐标系，仅用M个正交映射即可将10个家族、20个独立训练模型的激活对齐到共享几何空间。 |
| [^259] | [ExtentPVT: Lesion-Size Coverage as a Correctable Determinant of Cross-Centre Generalisation in Polyp Segmentation](https://arxiv.org/abs/2612.08902) | 该论文发现训练数据中病灶尺寸分布的缺失（尤其是小病灶）是息肉分割模型跨中心泛化性能下降的一个关键且可纠正的因素，并据此提出ExtentPVT，通过引入PolypGen中心图像补充缺失的病灶尺寸来恢复泛化能力。 |
| [^260] | [How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones](https://arxiv.org/abs/2612.07644) | 该论文提出一种受控评估协议并应用于热带气旋预报，发现零样本LLM的安全性来自行动契约而非模型本身，且在契约约束下7B至120B的零样本LLM相比静态组合未展现出可衡量的额外技能。 |
| [^261] | [Nacra: Toward Large-Scale, Open-Source Infrastructure for Agent Evaluation and RL Environments](https://arxiv.org/abs/2612.06559) | Nacra 是一个轻量级开源控制平面，通过仅追加的哈希链式事件日志将大规模智能体评估与强化学习 rollout 生成从 GPU 推理和训练中解耦，并以统一的权限控制和人工审批机制同时服务人类操作员与 AI 编码智能体。 |
| [^262] | [Diffusion-Based View Synthesis Revisited](https://arxiv.org/abs/2612.06207) | 该论文提出一种新架构，通过保留冻结视频扩散主干已有能力、仅训练其所欠缺的精确相机控制，并将条件信号准确路由至目标帧，使单一模型能够同时完成稀疏视角与连续轨迹的新视角合成。 |
| [^263] | [On the role of Learning Rate in a Mixture-of-Experts ResNets](https://arxiv.org/abs/2612.05919) | 该研究发现较大的学习率能诱导专家混合ResNets模型的路由独立性，从而提升模型的泛化能力与鲁棒性，尤其在分布偏移场景下效果显著。 |
| [^264] | [When Does a Small VLA Pay Off? A Controlled Study of SmolVLA and Diffusion Policy on PushT](https://arxiv.org/abs/2612.05650) | 该受控研究表明，小型预训练VLA模型（SmolVLA）在单一狭窄任务上的价值取决于配置方式——相同训练步数下它优于从零训练的扩散策略且更省数据，但默认冻结视觉编码器的方案在噪声下脆弱且无法在相同计算量下胜过扩散策略，只有微调视觉编码器才能发挥其最大精度优势。 |
| [^265] | [CHALICE: Hardware-Legal Code and Scale Optimization for FP4 Quantization](https://arxiv.org/abs/2612.04850) | CHALICE提出了一种在MXFP4/NVFP4硬件格式约束下联合优化码字、存储缩放因子和全局乘数的FP4训练后量化方法，通过闭式求解全局乘数与高效的增量验证器，实现ε-局部最优的可部署配置。 |
| [^266] | [LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization](https://arxiv.org/abs/2612.04462) | 该论文提出LOCAL方法，通过解析地消去状态相关偏移（SDO）并仅回归与策略相关的相对logit变化，使策略优化在函数逼近下保持局部Fisher几何，从而实现可扩展的策略优化。 |
| [^267] | [Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs](https://arxiv.org/abs/2612.00074) | Polaris-Mist 提出了一种无需推理时正则表达式或黑名单的非自回归语义脱敏架构，通过解除因果注意力掩码将因果 LLM 转换为双向上下文建模器，并结合标点隔离预分词与约束式 49 标签 BIOES 线性链 CRF，实现兼顾准确性与低延迟的企业级敏感信息脱敏。 |
| [^268] | [Penumbra: Physics-Constrained Retrieval of XCO2 from OCO-2 Spectra Beyond the Cloud Screen](https://arxiv.org/abs/2611.40546) | Penumbra是一种物理约束的神经反演方法，利用单一网络将OCO-2的XCO2反演扩展到被云筛选剔除的探测点，在独立测试数据上达到与运行产品相当的精度。 |
| [^269] | [A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion](https://arxiv.org/abs/2611.39256) | 本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。 |
| [^270] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^271] | [How Are Multi-Adapter LLM Serving Systems Evaluated? An Empirical Study of Baselines, Workloads and Artifacts in 62 Multi-LoRA Serving Papers](https://arxiv.org/abs/2611.35270) | 本文对62篇多LoRA服务论文进行实证研究，发现被广泛引用的"vLLM"基线实际上至少代表五种不同的配置，导致报告的吞吐量提升（从百分之几到57.9倍）之间难以进行公平比较。 |
| [^272] | [Don't Train It, Write It: An AI Agent Writes New Capabilities into Language Model Weights](https://arxiv.org/abs/2611.28483) | 一个AI智能体通过在现有层中添加门控注意力头和MLP神经元，在完全不进行反向传播或权重训练的情况下，将新能力直接写入语言模型权重，使小模型在六个BBH子任务上的性能大幅超越更大的7B模型，同时严格保持模型原有行为零改变。 |
| [^273] | [Random Cut Forests, Games and Diffusion over Approximately Nested Anisotropic Local Geometry](https://arxiv.org/abs/2611.19548) | 该论文证明随机切割森林的演化树几何可作为扩散、预测与博弈的统一基础——现有分数等价于树上随机游走的逃逸概率，且诱导的亲和度可由每棵树上的稀疏电网精确实现，从而将能量学习、可解释性与流式处理统一在单一的能量演算框架之下。 |
| [^274] | [Optimal feature selection for firewall log analysis using Machine learning and Hybrid Metaheuristic algorithms](https://arxiv.org/abs/2611.16239) | 本文提出将基于Q-learning局部搜索的蜂群优化特征选择方法（QBSO-FS）与随机森林、KNN和伯努利朴素贝叶斯分类器结合用于防火墙日志分类，并针对数据集中重复样本导致的评估乐观偏差，采用无泄漏的训练/验证/测试划分协议重新验证了该方法的有效性。 |
| [^275] | [Do sEMG Foundation Models Improve Cross-Subject Generalisation?](https://arxiv.org/abs/2611.08199) | 本研究通过系统评估发现，sEMG基础模型的预训练优势仅在会话内评估中显著，在跨受试者泛化场景下基本消失，且在小规模受试者数据集上经典机器学习基线可匹敌甚至超越基础模型。 |
| [^276] | [Inference under Performativity: From Policy Feedback to Self-Evolving Systems](https://arxiv.org/abs/2611.00438) | 该论文针对预测结果会反过来影响被预测目标的“述行性”现象，建立了重复风险最小化与重复梯度下降的中心极限定理，并据此将预测驱动推断（PPI）拓展至述行性场景，从而在自演化系统中实现置信区间构建与假设检验等标准统计推断。 |
| [^277] | [Geometric and algebraic inference in humans and neural networks](https://arxiv.org/abs/2611.00387) | 本文将人类推断策略形式化为“几何式推断”（通过逐步塑造表征几何结构使推断代价低廉）和“代数式推断”（灵活推理上下文中的新颖关系但需付出额外计算成本），并以传递性推断为测试平台，刻画了人类和神经网络中两种策略各自出现的条件。 |
| [^278] | [Extrapolating learned dynamics across bifurcations based on generalized synchronization](https://arxiv.org/abs/2610.34471) | 该论文基于广义同步理论推导出组合预训练读出层的公式，并利用拉格朗日插值理论给出读出误差的严格界，实现了对跨分岔未见混沌动力学的准确预测。 |
| [^279] | [Polar Ascent for Sparse PCA on the Stiefel Manifold: Exact Models, Finite Identification and Local Rates](https://arxiv.org/abs/2610.25721) | 该论文提出用极分解上升法在Stiefel流形上求解块稀疏主成分分析，通过精确消去载荷得到两种块稀疏模型，并证明了算法的有限长度与最后迭代点收敛性以及局部收敛速率。 |
| [^280] | [Source-Aware Dynamic Pricing with Strategic Buyers](https://arxiv.org/abs/2610.22516) | 本文提出了SALE定价策略，利用已验证特征进行局部化价格探索并结合自报特征校正策略性操纵，从而解决高维半参数环境下存在策略性买家操纵的来源感知动态定价问题。 |
| [^281] | [What Happens to the Goal? Distinct Failures of Policy Alignment in Goal Misgeneralization](https://arxiv.org/abs/2610.19731) | 该研究发现了目标误泛化的三种不同失败形式（功能性目标替代、策略捷径和线索竞争），并通过追踪目标信息在智能体内部的作用深度，揭示目标会在不同层次上丢失。 |
| [^282] | [In-context classification: Calibration and noise in linear attention with softmax readout](https://arxiv.org/abs/2610.17061) | 该论文针对线性注意力模型的上下文二分类任务推导出测试逻辑值的渐近解析公式，将校准误差、上下文噪声与参数估计噪声分离为可解释的独立效应，并系统分析了上下文长度、预训练规模、正则化和采样温度的影响，理论预测与仿真及真实训练模型高度吻合。 |
| [^283] | [Gen-PINNs: Generative Adversarial Physics Informed Neural Networks for solving partial differential equations](https://arxiv.org/abs/2610.10897) | 提出Gen-PINNs框架，将生成对抗网络与物理信息神经网络相结合，通过动态加权物理损失和判别器评估PDE残差，显著改进了含尖锐或冲击波前行为的偏微分方程的无数据求解。 |
| [^284] | [Lock-in EP: An In-Situ Training Algorithm for Oscillatory Hardware](https://arxiv.org/abs/2610.07283) | 提出锁相平衡传播（LIEP）训练算法，无需独立的前向和后向扫描即可为振荡网络组件提供局部梯度信息，使模拟振荡硬件能够进行原位训练和性能恢复。 |
| [^285] | [When May a Bandit Leave Its Anchor? E-Process-Authorized Thompson Sampling under Non-stationarity](https://arxiv.org/abs/2610.03646) | 提出e-过程授权的汤普森采样（e-ATS），通过随时有效的e-过程决定非平稳环境中每只手臂何时从全历史锚点切换到折扣遗忘状态，保证平稳条件下偏离乐观汤普森采样的概率不超过设定的 $\alpha_E$，实验表明证据控制的是适应何时开始而非其是否总有益。 |
| [^286] | [16-bit Precision of Convolutional Neural Networks on Microcontroller Units for 8-bit Costs](https://arxiv.org/abs/2610.03402) | 本文提出W16A16，一种面向微控制器的16位高精度量化方法，在Armv7E-M架构上以与8位量化相当甚至更优的速度和能耗，将量化误差降低约10倍。 |
| [^287] | [D-IMPL: A Diffusion-based Solver for Parameterized BBOs](https://arxiv.org/abs/2609.22752) | 本文提出D-IMPL，一种基于扩散模型的参数化黑盒优化通用求解器，通过引入“最小化策略”这一新解概念，在学习阶段仅需黑盒查询目标函数，即可在推理阶段降低每个优化实例的额外计算成本，并能捕捉非凸目标的多模态地形。 |
| [^288] | [Weighted Quantum Signal Processing: Low-Depth Polynomial Approximation with Applications to Kolmogorov-Arnold Networks](https://arxiv.org/abs/2609.21567) | 本文提出加权量子信号处理（WQSP），通过为中心旋转算子引入权重函数突破了QSP的电路深度瓶颈和奇偶性约束，在实现任意有界一元多项式时将所需参数数量从线性级降至指数级缩减，并展示了其在Kolmogorov-Arnold网络中的应用。 |
| [^289] | [Pay Only for Disagreement: Certified No-Regression Verdicts for Model Updates with Matching Label-Complexity Bounds](https://arxiv.org/abs/2609.17560) | 论文提出DISCERN协议，利用“模型间风险差仅存在于分歧输入上且无需标签即可观测”这一关键性质，通过零标签层与仅标注分歧样本的审计层两层序贯协议，为模型更新提供无回归认证，并证明标签复杂度为rho²/ε²，相比不考虑配对关系的审计器可节省1/ρ的标注成本。 |
| [^290] | [MUtE: A Dual Framework for Concept Erasure and Counterfactual Interventions](https://arxiv.org/abs/2609.11253) | 本文提出基于概念擦除理论最优边界推导的对偶框架MUtE，其擦除函数可自然诱导确定性反事实映射，并通过在反事实轨迹上施加平移偏置，实现了概念擦除与反事实生成之间的无缝切换，有效提升下游算法公平性。 |
| [^291] | [Kalman Delta Networks: Uncertainty-aware Associative Memory](https://arxiv.org/abs/2609.07816) | 该论文提出卡尔曼增量网络（KDNs），将循环联想记忆重新表述为线性-高斯状态空间模型，利用卡尔曼滤波同时传播记忆状态及其不确定性，使每次记忆写入的强度能够根据积累的证据进行自适应调节。 |
| [^292] | [Pointing the Way, Hiding the Destination: Practical Private Dense Retrieval at Scale](https://arxiv.org/abs/2608.25735) | 本文提出了一种将深度哈希用作私有过滤器的方法，通过短候选列表和加密重排序实现大规模私有稠密检索，在不牺牲质量的情况下显著降低计算成本。 |
| [^293] | [FSGR: Mitigating Token Frequency Bias for Fair SID-Based Generative Recommendation](https://arxiv.org/abs/2608.12845) | 本文提出FSGR方法，针对基于SID的生成式推荐中因令牌频率偏差导致的公平性问题，通过缓解高频令牌过度预测和低频令牌预测不足，实现物品类别间的公平曝光。 |
| [^294] | [Controlled Memory Interference in Continual LLM Agents](https://arxiv.org/abs/2608.07622) | 该论文提出可控记忆干扰（CMI）诊断框架，揭示在持续型LLM智能体的记忆演化中，良性积累影响有限，而关系特异性干扰会显著抑制记忆更新可塑性且几乎无稳定性收益。 |
| [^295] | [Alternating Levenberg-Marquardt Training of Physics-Informed Neural Networks with Fourier-Enhanced Features](https://arxiv.org/abs/2608.05892) | 提出FALM-PINN优化框架，通过傅里叶增强特征将表示学习与系数拟合解耦为双层交替的Levenberg-Marquardt优化问题，有效克服PINN在高频、多尺度及强非线性偏微分方程求解中的频谱偏差和表示-系数耦合难题。 |
| [^296] | [POEM: Phase-Aware $\mathrm{SO}(2)$ Feature Rotation for Time Series Forecasting Under Periodicity Drift](https://arxiv.org/abs/2608.03630) | POEM提出了一种相位感知的时间序列预测框架，通过学习相位校正坐标并对潜特征施加基于SO(2)群的可逆旋转，并借助方向性相位增量注意力机制外推相位校正，从而有效应对周期性漂移问题。 |
| [^297] | [Training nGPT](https://arxiv.org/abs/2608.01284) | 本文提出的nGPT实用训练方案（含Logit梯度预处理、对数学习率衰减等技术），使300亿参数的混合MoE模型仅需约一半训练token即可达到与AdamW训练的未归一化模型相同的验证损失。 |
| [^298] | [MOT-SR: Multi-Objective Tool-Augmented Scientific Equation Discovery with Large Language Models](https://arxiv.org/abs/2607.29561) | 提出MOT-SR统一框架，通过集成外部分析工具提取结构先验并引导方程生成，同时利用多目标评估模块联合优化准确性、复杂性与泛化能力，克服了现有基于大语言模型的符号回归方法缺乏数据分析机制和单目标评估导致过早收敛的局限。 |
| [^299] | [Constitutional Midtraining: Content Presence Drives Alignment Gains](https://arxiv.org/abs/2607.26654) | 本文提出宪法中期训练方法，通过在中期训练中插入宪法内容，显著提升了对齐的泛化能力和持久性，尤其在勒索等压力场景下优于后期训练。 |
| [^300] | [ContactFlow: A video action conditioning that transfers across embodiments](https://arxiv.org/abs/2607.26579) | ContactFlow提出了一种基于3D接触点时空轨迹的与本体无关的动作表示，使视频世界模型仅通过人类和仿真数据训练即可零样本迁移到未见过的机器人上。 |
| [^301] | [DHRCL:Training Code LLMs with Dense Hierarchical Rewards and Curriculum Learning](https://arxiv.org/abs/2607.26457) | DHRCL是一个代码大语言模型后训练框架，通过将语法、执行、功能与结构四类奖励组织成分层课程学习，并结合密集奖励重加权和阶段感知的token加权，在多个Qwen3模型上持续提升代码生成的Pass@1表现。 |
| [^302] | [Data Fusion and Contrastive Alignment for Unconstrained IR Molecular Structure Elucidation](https://arxiv.org/abs/2607.26164) | 该论文提出一种无需分子式辅助的编码器-解码器Transformer，仅凭红外光谱即可直接生成分子结构（SMILES），通过模拟光谱预训练、SMILES数据增强与多层编码器特征融合，在NIST实验光谱上取得43.0%的首选准确率，比现有最强方法高出10.6个百分点。 |
| [^303] | [Self-Poisoning in Adaptive Out-of-Distribution Detection: A Counting Bound, a Calibration Pitfall, and a Certified Label-Free Switch](https://arxiv.org/abs/2607.21673) | 该论文证明了测试时自适应OOD检测器在OOD样本稀少时必然以至少 $1-n_1/Q$ 的比例用ID样本自毒化其字典，揭示了AUROC评估与共形校准的陷阱，并提出经认证的无标签包装器Warden，通过“先决策后更新”和在私有保留集上校准来避免这一问题。 |
| [^304] | [Multimodal Empirical Bayes Variational Autoencoders for Joint Longitudinal and Time-to-Event Modeling](https://arxiv.org/abs/2607.13984) | 提出了一种多模态经验贝叶斯变分自编码器（EB-VAE），首次将纵向肿瘤测量、事件发生时间（含信息性脱落）和高维基因组协变量统一整合到单一的人群联合建模框架中。 |
| [^305] | [How are linear representations learned? Exact solutions to the dynamics of abstraction](https://arxiv.org/abs/2607.08843) | 该论文建立了线性网络中“抽象”（概念方向对齐形成线性表示）过程的解析理论，通过精确求解完整训练动力学，揭示了数据与目标几何共同决定最终抽象程度、初始化规模控制训练中最大抽象、以及网络深度促进抽象三大规律。 |
| [^306] | [STST-JEPA: Shallow-Target Spatio-Temporal Joint Embedding Prediction Architecture For EEG Self-Supervised Learning](https://arxiv.org/abs/2607.06629) | 该论文提出自监督架构STST-JEPA，通过在47,703个覆盖5-81岁的EEG会话上进行潜在预测预训练，首次实现了从儿童到老年人全年龄段具有竞争力的脑电脑年龄回归预测。 |
| [^307] | [From Interaction to Intent: Inferring User Objectives from Provenance Logs](https://arxiv.org/abs/2607.04501) | 该论文发现不同分析意图下用户的交互溯源日志具有可区分的行为特征，通过将上下文信息融入交互记录，可以自动分类识别用户在视觉数据探索中的意图，从而使AI系统能够在探索性数据分析中主动提供帮助。 |
| [^308] | [RadarTwin: Scene-Specific mmWave Radar Simulation and Learning for Mobile Indoor Perception](https://arxiv.org/abs/2606.28396) | RadarTwin提出了一种可扩展的毫米波雷达仿真框架，可将现成的3D场景扫描和物体模型转化为真实的雷达特征，利用几何不完美的3D模型也能捕获跨视角判别性散射模式的洞察，无需预先录制目标物体的雷达数据即可实现室内物体识别。 |
| [^309] | [When Constraints Backfire: Alignment and Incompleteness Bias in Code Generation](https://arxiv.org/abs/2606.21619) | 该论文提出三语言“对齐性”新框架并识别出“不完备性偏差”，证明当约束器不完备时，无约束解码在代码生成的功能正确性上反而显著优于受约束解码。 |
| [^310] | [Variational Consensus Monte Carlo for Bayesian Mixture](https://arxiv.org/abs/2606.19643) | 该论文提出将变分共识蒙特卡洛方法扩展至过度拟合的贝叶斯混合模型，在联邦学习环境下自动推断簇数量和所有模型参数，从而在医疗数据无法跨节点共享的隐私约束下实现分布式贝叶斯后验推断。 |
| [^311] | [Finite-Time Queue Peak Laws in Stochastic Networks: Logarithmic Scaling After Geometric Thresholds](https://arxiv.org/abs/2606.18218) | 该论文刻画了广义开关中有限时间范围的队列峰值：即使存在资源余量，期望峰值初期仍按时间范围的平方根增长，而在超过由服务约束几何结构决定的进入阈值后，峰值至多按对数增长，且对数系数与几何结构无关。 |
| [^312] | [Geometry-Aware Post-Hoc Uncertainty Quantification in Operator Learning](https://arxiv.org/abs/2606.17513) | REEF-GP通过将高斯过程拟合到冻结神经算子的残差上，并直接利用算子内部嵌入作为核特征空间，实现了几何感知的事后不确定性量化。 |
| [^313] | [PepALD: Macrocyclic Peptide Generation via Autoregressive Latent Diffusion](https://arxiv.org/abs/2606.14510) | 提出了自回归潜在扩散框架PepALD，通过化学结构化单体嵌入、上下文条件扩散、R基团感知环闭合预测以及与亲和力奖励对齐的偏好优化，实现了高质量的从头大环肽生成。 |
| [^314] | [Towards More General Control of Diffusion Models Using Jeffrey Guidance](https://arxiv.org/abs/2606.13240) | 提出Jeffrey引导框架，利用Jeffrey条件化规则将边际分布更新至指定目标，在最小扰动联合分布的前提下，实现对扩散模型和流模型的更通用的采样控制。 |
| [^315] | [Analog Quantum Asynchronous Event-Based Graph Neural Network](https://arxiv.org/abs/2606.11000) | 提出QA-AEGNN框架，首次在中性原子量子计算机上实现异步事件图神经网络，通过将流式事件数据映射为囚禁原子阵列，并编程里德堡哈密顿量来模拟消息传递计算。 |
| [^316] | [Dual-Path Vision Token Routing: Decoupling Visual and Textual Depth in Multimodal Decoders](https://arxiv.org/abs/2606.09131) | 提出DPVR-LF双路径架构，将多模态解码器中视觉令牌与文本令牌的处理深度解耦，在保持性能几乎不变的前提下将计算量降低约29%-31%。 |
| [^317] | [C$^3$ache: Accelerating World Action Models with Cross Inference Chunk Cache](https://arxiv.org/abs/2606.08962) | C³ache 是一种无需训练的加速方法，通过利用跨推理块之间在相同去噪步骤下的残差强相关性，缓存并重用这些残差，从而显著降低世界动作模型多块推理的计算成本。 |
| [^318] | [Scaling Decision-Focused Learning to Large Problems with Lagrangian Decomposition](https://arxiv.org/abs/2606.08797) | 该论文提出将拉格朗日分解融入决策导向学习范式，通过新的代理目标函数和两个损失函数及其两种变体，在计算效率与求解质量之间实现灵活权衡，从而大幅提升可扩展性，使其能够高效应对大规模预测后优化问题，并与SPO+等标准方法无缝结合。 |
| [^319] | [Patcher: Post-Hoc Patching of Backdoored Large Language Models](https://arxiv.org/abs/2606.02995) | Patcher 是一种事后防御框架，仅凭一个报告的失败案例和模型参数，即可通过基于梯度的显著性定位与受约束微调，修复大语言模型中的越狱后门触发器。 |
| [^320] | [Phase structure and nested ordering in high-dimensional autoencoder latent spaces](https://arxiv.org/abs/2606.02600) | 该论文开创性地将自旋玻璃理论引入自编码器潜在空间分析，建立潜在坐标与连续自旋的对应关系，利用重叠分布等物理诊断工具识别潜在表示的相结构，并证明将系统驱动至稳定性边缘可改善重构-生成的权衡。 |
| [^321] | [Where Do Label-Free RL Gains Come From? A Reward Ladder for Open-Ended Post-Training](https://arxiv.org/abs/2605.29009) | 该论文提出跨模型熵（CME）奖励——奖励生成器产出让冻结验证器“不觉意外”的回复——并证明其等价于去掉熵项的在策略反向KL蒸馏，从而将各种无标签奖励信号置于同一尺度上，构建出“奖励阶梯”以厘清无标签RL增益的真正来源。 |
| [^322] | [Learning to Translate from Soft to Hard LLM Prompts](https://arxiv.org/abs/2605.27642) | 该论文提出了一个翻译模型，能够将软提示的学习嵌入转化为流畅的自然语言描述，这些描述作为独立提示使用时超越基线并保留原始软提示约32%的性能，为提示可解释性研究开辟了新途径。 |
| [^323] | [DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking](https://arxiv.org/abs/2605.26087) | 提出了交互式基准测试DiscoverPhysics，通过让大语言模型在物理规律刻意偏离现实的22个模拟世界中设计实验、观察轨迹数据并归纳未知的运动定律，从而将模型真正的科学推理能力与对既有物理知识的记忆区分开来。 |
| [^324] | [LLMs Show No Signs of Verbalized Individuated Metacognition](https://arxiv.org/abs/2605.24299) | 研究通过对22个前沿大语言模型置信度判断的因子分析发现，模型缺乏个体化元认知能力——其声称的置信度并不能可靠地区分自身与其他模型的能力差异。 |
| [^325] | [DiLaDiff: Distilled Latent-Augmented Diffusion for Language Modeling](https://arxiv.org/abs/2605.23605) | DiLaDiff通过引入具备语义能力的连续潜在空间、潜在扩散先验和一致性蒸馏三个组件，在不牺牲采样质量的前提下显著加速了扩散语言模型的推理。 |
| [^326] | [Topo-GS: Continuous Rendering of 3D Projections with Neighborhood-Fitted Gaussians](https://arxiv.org/abs/2605.17011) | Topo-GS提出用拟合高维邻域几何的3D高斯泼溅基元替换3D投影中的离散点，无需光度损失和可微光栅化器即可实现连续渲染，填补稀疏采样结构的间隙并编码邻域几何信息。 |
| [^327] | [Neural Point-Forms](https://arxiv.org/abs/2605.15524) | 提出了神经点形式（NPFs），通过环境特征方向的高阶组合学习点云的外蕴几何，无需单纯复形等结构，预处理后随点数线性扩展，并可高效一致地直接在点云上比较学习到的k-形式。 |
| [^328] | [Analog RF Computing: A New Paradigm for Energy-Efficient Edge AI Over MU-MIMO Systems](https://arxiv.org/abs/2605.14331) | 本文提出模拟射频计算新范式，利用基站广播权重编码波形与客户端无源混频器实现超低能耗的矩阵-向量乘法，为MU-MIMO系统下的节能边缘AI推理设计了以计算为中心的物理层。 |
| [^329] | [Policy Optimization in Hybrid Discrete-Continuous Action Spaces via Mixed Gradients](https://arxiv.org/abs/2605.14297) | 提出混合梯度策略优化（MGPO），在可微分模拟器光滑处进行反向传播，并结合路径梯度与得分函数梯度构成无偏混合梯度估计器，从而解决混合离散-连续动作空间强化学习中的梯度质量问题。 |
| [^330] | [Multi-Objective Constraint Inference using Inverse reinforcement learning](https://arxiv.org/abs/2605.06951) | 提出了一种多目标约束推断框架MOCI，能够从追求不同目标的异构专家轨迹中联合提取共享约束与个体偏好，有效建模多样化甚至冲突的专家行为，并显著优于现有基线方法。 |
| [^331] | [Hyperbolic Concept Bottleneck Models](https://arxiv.org/abs/2605.06440) | 该论文提出双曲概念瓶颈模型，将概念激活重新表述为双曲空间中蕴含锥的非对称几何包含关系，无需额外监督即可产生稀疏且符合语义层次结构的概念激活，从而克服了传统概念瓶颈模型忽略概念层次性的缺陷。 |
| [^332] | [A Robust In-Context Model for Conservation Laws: Injecting Context into Flux Neural Operators via Recurrent Vision Transformers](https://arxiv.org/abs/2605.05488) | 本文提出了一种通过循环视觉变换器将上下文注入通量神经算子的超网络架构，能够在无需显式方程的情况下鲁棒地求解各类守恒律，并保持长期预测优势。 |
| [^333] | [Dynamic Vine Copulas: Detecting and Quantifying Time-Varying Multivariate Dependence](https://arxiv.org/abs/2605.03061) | 提出动态藤Copula（DVC）方法，通过在固定藤结构的每条边上建模随时间变化的配对Copula来检测和量化时变的多变量相关性，在模拟突变场景中其样本外预测性能优于广义可加藤模型和密集高斯动态模型。 |
| [^334] | [KANs need curvature: penalties for compositional smoothness](https://arxiv.org/abs/2605.02190) | 针对 KAN 激活函数的虚假高曲率振荡问题，在全部激活函数上施加曲率惩罚通常能同时降低测试误差、改善导数拟合并显著提升函数平滑性，效果优于权重衰减等通用正则化方法。 |
| [^335] | [DPrivBench: Benchmarking LLMs' Reasoning for Differential Privacy](https://arxiv.org/abs/2604.15851) | 该论文提出DPrivBench基准来评估大语言模型对差分隐私保证的推理能力，实验发现最强模型虽能处理教科书级机制，但所有模型在面对高级DP算法时均表现不佳。 |
| [^336] | [Model-Based Reinforcement Learning for Control under Time-Varying Dynamics](https://arxiv.org/abs/2604.02260) | 针对时变动态系统的控制问题，提出了一种具有自适应数据缓冲机制的乐观式基于模型的强化学习算法，通过限制过时数据的影响维持不确定性校准，并给出了动态遗憾保证。 |
| [^337] | [Gaussian Dynamic Attention for Efficient Ligand Binding Site Prediction](https://arxiv.org/abs/2603.19817) | 本文提出高斯动态注意力（GDA）模块，通过自适应核动态学习蛋白质局部特征分布，高效且准确地预测配体结合位点。 |
| [^338] | [Rigorous Error Certification for Neural PDE Solvers: From Empirical Residuals to Solution Guarantees](https://arxiv.org/abs/2603.19165) | 该论文的核心贡献是建立了将残差控制与解空间误差联系起来的泛化界，证明当神经逼近位于解空间紧子集内时，残差误差趋于零可保证收敛到真实解，从而为神经偏微分方程求解器提供了严格的误差认证。 |
| [^339] | [LLM-MINE: Large Language Model based Alzheimer's Disease and Related Dementias Phenotypes Mining from Clinical Notes](https://arxiv.org/abs/2603.13673) | 本文提出LLM-MINE框架，利用大语言模型从临床笔记中自动提取阿尔茨海默病及相关痴呆（ADRD）表型，并验证了这些表型在队列区分和无监督疾病分期中的有效性。 |
| [^340] | [Cross-Resolution Attention Network for High-Resolution PM2.5 Prediction](https://arxiv.org/abs/2603.11725) | CRAN-PM通过双分支视觉Transformer和非对称的细查询-粗键值跨分辨率注意力桥接，使注意力计算成本仅随局部图块数量线性增长，从而在单块GPU上以1.4至2.0秒生成覆盖整个大陆2900万像素的1公里分辨率PM2.5预测。 |
| [^341] | [Interventional Time Series Priors for Causal Foundation Models](https://arxiv.org/abs/2603.11090) | 提出CausalTimePrior框架，通过生成包含配对观测与干预数据的合成时序结构因果模型，首次使先验数据拟合网络（PFN）能够在时间序列上进行上下文内因果效应估计，为时间序列因果基础模型的发展奠定基础。 |
| [^342] | [Evaluating Object-Centric Models beyond Object Discovery](https://arxiv.org/abs/2602.07532) | 该论文提出使用指令微调的视觉语言模型（VLM）作为评估器，构建了超越传统对象发现的统一评估框架，能够联合评估对象中心模型的定位能力与表示有用性。 |
| [^343] | [Which Prompt for Which Query? Estimating the Causal Effect of Prompts to Govern Generative AI Systems](https://arxiv.org/abs/2602.01711) | 该论文提出因果提示优化（CPO）方法，利用文本嵌入上的双重机器学习估计各提示词相对于基线的因果效应，从而无需对每个候选提示词都运行模型即可为新查询推荐最佳提示词，在数学推理、可视化和数据分析基准上取得最高总体准确率。 |
| [^344] | [TT-FSI: Scalable Faithful Shapley Interactions via Tensor-Train](https://arxiv.org/abs/2601.01903) | 提出TT-FSI框架，利用张量列车将FSI算子表示为紧凑的结构化形式，其秩仅随特征维度线性增长，从而突破组合瓶颈，实现精确且可并行的高维Shapley交互计算。 |
| [^345] | [The Active and Noise-Tolerant Strategic Perceptron](https://arxiv.org/abs/2512.01783) | 该论文首次研究了针对会策略性操纵特征的分类对象进行主动学习的问题，提出了一种改进的感知机算法，能在抗噪声的同时以尽可能少的标签查询准确学习线性分类器。 |
| [^346] | [OSBAD: An Open-Source Benchmark of Statistical and Machine-Learning Anomaly Detection Methods for Battery Applications](https://arxiv.org/abs/2511.01745) | 该研究提出了OSBAD开源基准，系统比较了15种统计、距离和无监督机器学习异常检测方法在电池应用中的表现，并通过物理与统计驱动的特征转换流程和基于迁移学习的贝叶斯优化超参数调优方案，提升了无监督异常检测的性能。 |
| [^347] | [Structure-Preserving Physics-Informed Neural Network for the Korteweg--de Vries (KdV) Equation](https://arxiv.org/abs/2511.00418) | 本文提出一种保结构物理信息神经网络框架，通过将质量与哈密顿能量守恒嵌入损失函数并采用正弦激活函数，实现了对KdV方程物理一致且能量稳定的长期精确求解。 |
| [^348] | [Why and When Do Transformers Fail to Forecast Time Series In-Context?](https://arxiv.org/abs/2510.09776) | 该论文从理论上揭示了 Transformer 在上下文时间序列预测中失败的根本原因——线性注意力对数据规模的响应与最优预测存在失配，导致单层模型超额风险为 $1/n$ 量级、$L$ 层模型下界为 $n^{-(3^L-1)/2}$ 量级，且随机尺度可能使超额风险无法随上下文长度增长而消失。 |
| [^349] | [State Transition Attention for Temporally-Aware Policy Learning in Robotic Manipulation](https://arxiv.org/abs/2510.00726) | 提出状态转移注意力，通过学习当前与过去观察之间的状态转移关系来重新加权注意力，使机器人操作策略在演示覆盖不足的困难场景下能够有效利用历史信息选择正确动作。 |
| [^350] | [Machine Learning for Cloud Detection in IASI Measurements: A Data-Driven SVM Approach with Physical Constraints](https://arxiv.org/abs/2508.10120) | 该研究提出了一种基于支持向量机的数据驱动云检测方法（CISVM），利用IASI红外辐射数据并结合气候区分层等物理约束，有效提升了卫星探测器数据中晴空与云天的识别性能。 |
| [^351] | [A Reliable Incremental Variational Model for Accelerating Bayesian Optimal Experimental Design](https://arxiv.org/abs/2507.15235) | 该论文提出可靠增量变分模型（RIVM），通过对任务信息引起的预测增量进行变分近似来加速基于信息的贝叶斯最优实验设计，在修正为零时可精确恢复预测分布并保证零信息增益的可靠性，从而显著降低选点成本。 |
| [^352] | [Thinking Out of the Box: Hybrid SAT Solving by Unconstrained Continuous Optimization](https://arxiv.org/abs/2506.00674) | 本文提出通过惩罚项将混合SAT问题转化为无约束连续优化形式，从理论上阐明了惩罚项何时必要，并通过实验证明无约束优化器（如Adam）能够在混合基准上提升SAT求解性能。 |
| [^353] | [Embodied AI with Foundation Models for Mobile Service Robots: A Systematic Review](https://arxiv.org/abs/2505.20503) | 该论文首次对基础模型在移动服务机器人领域的应用进行了系统性综述，并识别出自然语言指令到机器人动作的转化、以人为中心环境中的多模态感知、安全决策的不确定性估计以及实时部署的计算约束这四大核心挑战。 |
| [^354] | [SPDEBench: An Extensive Benchmark for Learning Stochastic PDEs](https://arxiv.org/abs/2505.18511) | SPDEBench 是首个针对学习随机偏微分方程（尤其是需要重整化处理的奇异SPDE）的统一基准，提供可控的数据生成与全面评估，并揭示了数据生成过程中的细微差异会对数据集和模型评估产生显著影响。 |
| [^355] | [Markets for Models](https://arxiv.org/abs/2503.02946) | 该论文建立了一个企业向消费者出售预测模型的市场模型，用偏差-方差分解刻画市场结果——模型无法充分差异化时均衡为垄断、充分差异化时为竞争，并分析了建模技术、数据集差异以及模型蒸馏对市场均衡的影响。 |
| [^356] | [Compare different SG-Schemes based on large least square problems](https://arxiv.org/abs/2503.01507) | 本研究在大规模最小二乘问题框架下，以不同超参数系统地比较和分析了多种流行的随机梯度优化器，并公开了可复现的实验代码。 |
| [^357] | [Machine Learning for Inverse Problems and Data Assimilation](https://arxiv.org/abs/2410.10523) | 本书以统一的贝叶斯数学框架系统阐述了机器学习在逆问题与数据同化中的应用，围绕变分近似、学习先验、输运与摊销四大核心思想组织内容，并自成一体系中介绍了所需的机器学习基础概念。 |
| [^358] | [Robustness and Structure Preservation in Flow-Based Generative Models via Wasserstein Path-Space Divergences](https://arxiv.org/abs/2410.01244) | 该论文提出了一种新颖的Wasserstein-1路径空间散度及不确定性传播定理，无需密度或非退化噪声即可约束终端分布间的距离，可处理退化扩散系数与奇异测度，并在流匹配的确定性极限下依然有效。 |
| [^359] | [Reinforcement Learning to Disentangle Multiqubit Quantum States from Partial Observations](https://arxiv.org/abs/2406.07884) | 该论文提出了一种基于actor-critic算法与置换等变transformer架构的深度强化学习方法，仅利用两量子比特约化密度矩阵这一局部信息即可自主构建多量子比特量子态的短解纠缠电路，并在囚禁离子量子计算机上完成了实验验证。 |
| [^360] | [LLMs can learn self-restraint through iterative self-reflection](https://arxiv.org/abs/2405.13022) | 该论文提出ReSearch算法，通过迭代自我提示与自我评估的“自我反思”过程，结合基于信心的效用函数进行合成数据微调，使大型语言模型学会自我约束——仅在自信时回答、不确定时弃答，从而实现更安全的部署。 |
| [^361] | [Learning finitely correlated states: stability of the spectral reconstruction](https://arxiv.org/abs/2312.07516) | 本文提出从边缘分布估计中重构最小维数的矩阵乘积算子实现，证明了谱重构在迹范数下的稳定性，并据此建立了该学习任务样本复杂度为 O(t²) 的上界。 |
| [^362] | [Approximation Theory, Computing, and Deep Learning on the Wasserstein Space](https://arxiv.org/abs/2310.19548) | 该论文开辟了逼近概率空间上Sobolev光滑函数的新方向，提出三种基于机器学习的方法（求解最优传输问题计算Wasserstein势、带Tikhonov正则化的经验风险最小化、以及鞍点公式）来数值逼近以Wasserstein距离函数为代表的函数。 |
| [^363] | [Embrace the Gap: VAEs Perform Independent Mechanism Analysis](https://arxiv.org/abs/2206.02416) | 该论文证明了在近确定性解码器的极限下，VAE的最优编码器会近似逆转解码器（即“自洽性”），从而使ELBO收敛为一个正则化的对数似然，赋予VAE执行独立机制分析的能力。 |

# 详细

[^1]: SoPhy：通过自蒸馏实现物理合理的视频生成

    SoPhy: Physically Plausible Video Generation via Self-Distillation

    [https://arxiv.org/abs/2612.17344](https://arxiv.org/abs/2612.17344)

    提出SoPhy方法，通过将关键帧插值模型作为教师对学生模型进行自蒸馏，从生成模型自身获取物理指导，从而提升视频扩散模型生成物理合理的运动和交互的能力。

    

    视频扩散模型能够合成视觉上逼真的场景，但往往难以生成物理上合理的运动和交互。近期的方法通过从单独预训练的视频理解模型中迁移知识来解决这一局限。我们研究了是否可以从生成模型本身获得有用的物理指导。我们的方法基于一个简单的观察：用稀疏关键帧作为条件约束视频模型，可以提升通过插值生成视频的物理合理性。受这一特性启发，我们提出了SoPhy，一种利用自蒸馏提升物理合理性的方法。我们首先将预训练的视频扩散模型改造为关键帧插值模型，并将其作为教师模型，指导一个不具备额外关键帧信息的学生模型。通过对齐两者中间特征之间的成对关系，我们将插值带来的物理合理性优势迁移给了学生模型……

    arXiv:2612.17344v1 Announce Type: cross  Abstract: Video diffusion models can synthesize visually realistic scenes but often struggle to generate physically plausible motion and interactions. Recent approaches address this limitation by transferring knowledge from separately pretrained video understanding models. We investigate whether useful physical guidance can instead be obtained from the generative model itself. Our approach builds on a simple observation: conditioning a video model on sparse keyframes improves the physical plausibility of the videos generated through interpolation. Motivated by this property, we introduce SoPhy, a method for improving physical plausibility with self-distillation. We first adapt a pretrained video diffusion model to keyframe interpolation and use it as a teacher for a student without the additional keyframe information. By aligning pairwise relations between their intermediate features, we transfer the physical plausibility benefits of interpolati
    
[^2]: 学习电子密度用于生物系统的量子信息建模

    Learning Electron Densities for Quantum-Informed Modeling of Biological Systems

    [https://arxiv.org/abs/2612.17340](https://arxiv.org/abs/2612.17340)

    该论文提出RhoVER机器学习框架，可直接从原子坐标准确高效地预测小分子和蛋白质的电子密度，实现了从头算精度的分子性质预测、量子信息引导的实验结构精修以及数十亿原子规模系统的电子密度计算。

    

    分子系统的所有基态性质都编码在其电子密度中。然而，准确预测这些性质需要计算代价高昂的从头算方法来计算密度，这将模拟限制在小系统和短时间尺度上。机器学习为获得电子密度提供了更快速的途径，但其重现实验观测量并推广至大系统的能力在很大程度上仍未被探索。在此，我们提出RhoVER（Rho Via Equivariant Representations，基于等变表示的电子密度方法），这是一个机器学习框架，可直接从原子坐标准确高效地预测小分子和蛋白质的电子密度。RhoVER能够以从头算级别的精度快速预测分子性质、实现量子信息引导的实验结构精修，并可对包含数十亿原子的系统进行电子密度计算。单步电子结构能量计算达到了化学精度。

    arXiv:2612.17340v1 Announce Type: cross  Abstract: All ground-state properties of a molecular system are encoded in its electron density. However, accurately predicting these properties requires computationally expensive ab initio methods to calculate the density, restricting simulations to small systems and short timescales. Machine learning offers a faster route to electron densities, but its ability to reproduce experimental observables and generalize to large systems remains largely unexplored. Here we introduce RhoVER (Rho Via Equivariant Representations), a machine-learning framework for accurate and efficient prediction of electron densities of small molecules and proteins directly from atomic coordinates. RhoVER enables rapid prediction of molecular properties with ab initio-level accuracy, quantum-informed experimental structure refinement, and electron-density calculations for systems containing billions of atoms. Single-step electronic-structure energies achieve chemical acc
    
[^3]: 一种可靠的AI驱动Kaplan-Meier估计器

    A reliable AI-powered Kaplan-Meier estimator

    [https://arxiv.org/abs/2612.17321](https://arxiv.org/abs/2612.17321)

    该论文提出了一种AI驱动的Kaplan-Meier估计器，通过结合临床试验数据、未入组人群的协变量以及机器学习事件时间预测器来估计总体生存函数，同时继承了经典Kaplan-Meier估计器的一致性和渐近正态性等优良统计性质。

    

    临床试验的一个主要失败模式是入组患者数量过少，从而无法得出有意义的结论，尤其是当所关心的结局是事件时间时——即直到某个不良事件（如心脏事件或癌症进展）发生所经历的时间——而我们可能无法观察到每位患者的该结局。假设我们还能获得来自同一人群的更多个体的协变量信息，这些个体并未参与试验，其结局也是未知的。我们提出了一种针对总体生存函数的非参数估计器，即AI驱动的Kaplan-Meier估计器，它将试验数据、这些仅有协变量信息的个体的协变量，以及任意机器学习事件时间预测器相结合。该估计器建立在著名的Kaplan-Meier估计器之上，并继承了其优良的统计性质：无论事件时间分布如何，它都是总体生存函数的一致且渐近正态的估计器。

    arXiv:2612.17321v1 Announce Type: cross  Abstract: A major failure mode for clinical trials is enrolling too few patients to draw meaningful conclusions, particularly when the outcome of interest is an event time---the duration of time until some adverse event, such as a cardiac event or cancer progression---which we may not observe for every patient. Suppose one also has access to the covariates of many more individuals from the same population, who are not in the trial and whose outcomes are unknown. We describe a nonparametric estimator for the population survival function, the AI-powered Kaplan-Meier estimator, that combines the trial data, the covariates of these covariate-only individuals, and any machine-learning predictor of event times. The estimator builds upon the celebrated Kaplan-Meier estimator and inherits its favorable statistical properties: it is a uniformly consistent and asymptotically normal estimator of the population survival function, regardless of the event-tim
    
[^4]: 在策略自蒸馏作为自动化：推理模型中的思考何时以及为何坍缩

    On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models

    [https://arxiv.org/abs/2612.17319](https://arxiv.org/abs/2612.17319)

    本文用可用信息框架揭示了OPSD中“思考坍缩”的机制——特权上下文越长越相关会促使模型缩短推理，但当特权上下文来自模型自身生成的推演时，这种缩短会演变为坍缩，对应认知科学中受控加工向自动化加工的过度转变。

    

    在策略自蒸馏（OPSD）是一种后训练技术，模型通过从一个被赋予特权上下文（例如任务的真实答案）的副本中进行蒸馏来教导自身。据报告，该方法能够匹配或超越基于可验证奖励的强化学习（如GRPO），同时产生更短得多的推理过程。然而，在某些任务上，OPSD对推理的压缩过于激进，导致准确率急剧下降，这一现象被称为“思考坍缩”。利用可用信息（$\mathcal{V}$-信息）框架，我们发现特权上下文越长、与答案的相关性越高，学生模型就越会缩短其推理；然而，当特权上下文是模型为该任务生成的推演结果时，这种缩短会演变为坍缩，且当它来自模型自身时最为严重。为解释这一现象，我们借鉴了认知神经科学中关于缓慢、深思的思考（受控加工）与快速、熟练的思考（自动化加工）之间的经典区分……

    arXiv:2612.17319v1 Announce Type: cross  Abstract: On-policy self-distillation (OPSD) is a post-training technique in which a model teaches itself by distilling from a copy which is granted privileged context, such as the ground-truth answer to the task. It has been reported to match or outperform reinforcement learning with verifiable rewards, such as GRPO, while producing much shorter reasoning. However, on some tasks OPSD cuts reasoning so aggressively that accuracy drops sharply, a phenomenon called thinking collapse. Using the framework of usable, or $\mathcal{V}$-, information, we find that the longer and more relevant to the answer the privileged context is, the more the student shortens its reasoning. Yet this shortening turns into collapse when the privileged context is a model-generated rollout for the task, most strongly the model's own. To explain why, we draw on a classic distinction from cognitive neuroscience between slow, deliberate thinking (controlled) and fast, pract
    
[^5]: 使用伴随方法扩展可反向微分的束流动力学模拟：可逆性就是你所需要的一切

    Scaling Backward-Differentiable Beam Dynamics Simulations with the Adjoint Method: Reversibility Is All You Need

    [https://arxiv.org/abs/2612.17314](https://arxiv.org/abs/2612.17314)

    本文提出一种无需磁带的伴随方法，利用可逆（且辛）的映射在反向传播中恢复各模拟状态，使可微分束流动力学模拟的内存占用不随跟踪步数增长，从而突破了模拟束流线的长度和保真度限制。

    

    可反向微分的束流动力学模拟能够以不随参数数量增长的计算成本，计算关于众多束流和晶格参数的梯度，这使其在逆问题和粒子加速器数字孪生等应用中极具吸引力。目前的实现方式将所有中间模拟状态存储在一个所谓的“磁带”（tape）上，其内存随跟踪步数线性增长，限制了模拟束流线的长度和保真度。本工作提出了一种无需磁带的粒子跟踪伴随方法。借助可逆映射，反向传播过程通过反向跟踪每个元件，从下一个状态恢复出前一个模拟状态，所需内存不随跟踪步数增长而保持恒定。若映射同时具有辛性质，还能限制每个反向步骤所累积的舍入误差。该方法扩展了束流动力学代码 ImpactX，推导了逐元件的向量-雅可比积……

    arXiv:2612.17314v1 Announce Type: cross  Abstract: Backward-differentiable beam dynamics simulations compute gradients with respect to many beam and lattice parameters at a computational cost that does not grow with the number of parameters, which makes them attractive for inverse problems and digital twins of particle accelerators. Today's implementations store all intermediate simulation states on a so-called tape, whose memory grows linearly with the number of tracking steps and limits the length and fidelity of simulated beamlines. This work introduces a tape-free adjoint method for particle tracking. With reversible maps, the backward pass recovers each simulation state from the next one by tracking each element in reverse, and the required memory stays constant in the number of tracking steps. Maps that are also symplectic bound the round-off error that each backward step adds. The method extends the beam dynamics code ImpactX, with element-wise vector-Jacobian products derived s
    
[^6]: 无需回望的学习：面向领域增量学习的球面原型路由与切比雪夫自适应

    Learning Without Looking Back: Spherical Prototype Routing and Chebyshev Adaptation for Domain-Incremental Learning

    [https://arxiv.org/abs/2612.17312](https://arxiv.org/abs/2612.17312)

    该论文提出无需重放的ScePA框架，利用基于球面原型的k近邻领域路由识别领域，并通过KAN网络中切比雪夫系数的领域特定低秩自适应与零空间初始化，在领域增量学习任务中实现了高效适应且避免了灾难性遗忘。

    

    领域增量学习（DIL）要求模型在适应连续到达的新领域时既不发生灾难性遗忘，又无需在推理时获取领域身份信息。我们提出了ScePA，一个无需重放（rehearsal-free）的框架，将基于球面原型的领域路由与参数高效的持续自适应相结合。首先，我们的k近邻领域球面码本（kNN-DSC）通过聚合由冻结DINOv3特征构建的球面原型上的top-k余弦相似度来识别领域。其次，我们引入了预训练Kolmogorov-Arnold网络（ChebyKAN）中高阶切比雪夫系数的领域特定低秩自适应，并采用受GPM启发的零空间初始化来减轻跨领域干扰。第三，正则化的共享分类器通过权重锚定和余弦约束限制遗忘，同时降低了参数开销。在六个DIL基准上的实验表明该方法具有出色的路由和分类性能。

    arXiv:2612.17312v1 Announce Type: cross  Abstract: Domain-incremental learning (DIL) requires adapting to sequential domains without catastrophic forgetting or access to domain identities at inference. We propose ScePA, a rehearsal-free framework that integrates spherical prototype-based domain routing with parameter-efficient continual adaptation. First, our k-nearest-neighbor Domain Spherical Codebooks (kNN-DSC) identify domains by aggregating top-$k$ cosine similarities over spherical prototypes constructed from frozen DINOv3 features. Second, we introduce domain-specific low-rank adaptation of higher-order Chebyshev coefficients in a pretrained Kolmogorov--Arnold Network (ChebyKAN), with GPM-inspired null-space initialization to mitigate cross-domain interference. Third, a regularized shared classifier reduces parameter overhead while limiting forgetting through weight anchoring and cosine constraints. Experiments across six DIL benchmarks demonstrate strong routing and classificat
    
[^7]: 随机划分高估了知识追踪性能

    Random Splits Overstate Knowledge Tracing

    [https://arxiv.org/abs/2612.17303](https://arxiv.org/abs/2612.17303)

    本文提出KT-Timeline配对评估协议，证明知识追踪基准中常用的随机学习者划分方式因时间信息泄露而系统性高估了模型的实际性能。

    

    知识追踪（KT）模型用于预测学习者能否正确回答下一道题目。公开的KT基准测试（包括被广泛使用的pyKT协议）将学习者整体随机分配到训练集和测试集，这意味着模型在训练时使用了其他学习者的交互数据，而这些数据在日历时间上发生在其被测试的交互之后。实际部署的模型永远不会拥有这种未来信息。我们提出了KT-Timeline，这是一种配对评估协议，用于衡量这种做法对所报告准确率的影响。在五个公开基准测试上，我们固定一个截止时间，并让每个模型在截止时间之后完全相同的测试交互上进行两次评分：一次是在标准的随机学习者划分下训练，另一次是仅使用截止时间之前的交互进行训练。数量匹配的对照实验将训练数据量的损失与时间偏移的影响分离开来，负对照实验则在截止时间之前的交互上重复同样的比较。在四种序列模型和一个基于树的模型上……

    arXiv:2612.17303v1 Announce Type: new  Abstract: Knowledge tracing (KT) models predict whether a learner will answer the next question correctly. Public KT benchmarks, including the widely used pyKT protocol, assign whole learners at random to training and test sets, so a model is trained on other learners' interactions that happen later in calendar time than the interactions it is tested on. A deployed model never has that information. We introduce KT-Timeline, a paired protocol that measures what this does to reported accuracy. On five public benchmarks we fix a cut-off time and score every model twice on exactly the same test interactions after the cut-off: once trained under the standard random learner split and once trained only on interactions before the cut-off. An amount-matched control separates the loss of training data from the shift in time, and a negative control repeats the comparison on interactions before the cut-off. Across four sequence models and a tree-based populat
    
[^8]: 视频与世界模型应当理解时间之箭，却可能借助压缩伪影暗中作弊

    Video and World Models Should Understand the Arrow of Time, but Can Secretly Cheat with Compression Artifacts Instead

    [https://arxiv.org/abs/2612.17284](https://arxiv.org/abs/2612.17284)

    该论文揭示了视频“时间之箭”评估存在漏洞：残留在视频中的不对称压缩伪影可被模型当作捷径利用，并提出COCOCHAOS和AoT Codec-Free两个基准来证明部分先前被认为的时序理解能力实际上可能来自编解码器伪影而非真正的语义理解。

    

    判断一段视频是正向播放还是倒放，即“时间之箭”（Arrow of Time, AoT）问题，是检验视频模型和世界模型时序理解能力的一项天然测试。我们重新审视了AoT的评估方法，发现不对称的视频编解码器伪影会残留在视频及其嵌入表示中，从而为解决AoT任务提供了捷径。为了研究模型对这些线索的依赖程度，我们引入了两种互补的方法：COCOCHAOS用于衡量模型对视频编解码器信息的敏感度，AoT Codec-Free用于评估在视频编解码器线索不可用情况下的表现。通过采用两种常见的评估范式——探测和违反期望——我们发现AoT评估对视频编解码器伪影十分敏感，这表明先前被归因于语义层面AoT理解的某些性能，实际上可能源于视频编解码器的捷径。代码已发布于 https://github.com/gmum/aot-cheat。

    arXiv:2612.17284v1 Announce Type: cross  Abstract: Telling whether a video plays forward or backward, the Arrow of Time (AoT), is a natural test of temporal understanding in video and world models. We revisit evaluations of AoT and reveal that asymmetric video codec artifacts persist in videos and their embeddings, providing shortcuts to solving the AoT. To investigate reliance on these cues, we introduce two complementary approaches: COCOCHAOS measures sensitivity to video codec information, and AoT Codec-Free evaluates performance when video codec cues are unavailable. Using two common evaluation paradigms, probing and violation of expectation, we find that AoT assessment is sensitive to video codec artifacts, suggesting that some performance previously attributed to semantic AoT understanding may instead arise from video codec shortcuts. Code is available at https://github.com/gmum/aot-cheat.
    
[^9]: 学习声学场景分解

    Learning Acoustic Scene Decomposition

    [https://arxiv.org/abs/2612.17263](https://arxiv.org/abs/2612.17263)

    该论文提出ASCEND框架，将单段录音联合分解为各声源干音频与房间脉冲响应，并通过一致性引导采样确保分解结果重新渲染后能重现原始混合信号。

    

    我们研究将单段录音分解为其产生背后的潜在因素的问题：每个声源的干信号音频，以及声音传播到听者所经过的房间脉冲响应（RIR）。现有方法往往孤立地处理该问题的某一部分，专注于RIR估计、音频源分离或去混响，且通常基于单声源假设。我们则将其表述为一个单一的逆问题，并提出ASCEND——一个基于扩散模型的框架，能够联合恢复所有组成成分。我们的核心思想是：一个正确的分解结果，在通过已知的声学前向模型重新渲染后，必须能够重现输入的混合信号。我们通过针对扩散模型和流匹配的一致性引导采样，将这一思想转化为推理阶段的信号：在每一个采样步骤中，重新渲染当前的估计值，度量其与输入的不匹配程度，并利用该误差的梯度来引导采样过程。我们使用带有注意力机制的Transformer模型……

    arXiv:2612.17263v1 Announce Type: cross  Abstract: We study the problem of decomposing a single audio recording into the latent factors that produced it: the dry audio of each source and the room impulse response (RIR) through which it reaches the listener. Existing methods tackle pieces of this problem in isolation, focusing on RIR estimation, audio source separation, or dereverberation, typically under single-source assumptions. We instead pose it as a single inverse problem and present ASCEND, a diffusion-based framework that recovers all components jointly. Our key idea is that a correct decomposition, when re-rendered through the known acoustic forward model, must reproduce the input mixture. We turn this into an inference-time signal via consistency-guided sampling for both diffusion and flow matching: at every sampling step, we re-render the current estimates, measure the mismatch with the input, and use its gradient to guide sampling. We use a transformer model with attention t
    
[^10]: PipeTempo：面向异步流水线并行训练的分阶段梯度累积方法

    PipeTempo: Stagewise Accumulation for Asynchronous Pipeline-Parallel Training

    [https://arxiv.org/abs/2612.17260](https://arxiv.org/abs/2612.17260)

    PipeTempo根据每个流水线阶段的本地延迟设置不同的梯度累积间隔，使靠后阶段以更小的批次更频繁地更新参数，在将陈旧性限制为一次更新、每阶段最多保留两个权重版本的前提下，实现了比PipeDream-2BW更多的优化器更新次数，从而在相同token预算下提升模型质量。

    

    在GPU资源丰富的语言模型预训练中，较大的并发批次可以提高硬件利用率，但同步训练会将它们合并为每次优化器更新所用的一个大批次，从而在固定的token预算内减少了优化器的更新次数。我们证明，即使存在梯度陈旧性，异步训练在相同的并发批次大小和token预算下，仍可以通过更小的更新批次来提升模型质量。我们提出了PipeTempo，该方法根据每个流水线阶段的本地延迟来设定该阶段的梯度累积间隔。靠后的阶段使用更小的批次并更频繁地进行更新，从而实现比PipeDream-2BW更频繁的参数更新，同时将本地陈旧性限制为一次更新，并且每个阶段最多只保留两个权重版本。我们将带动量的随机条件梯度更新的收敛分析推广到具有任意固定累积间隔的耦合流水线阶段。在期望μ-Kurdyka-Łojasiewicz条件下，我们证明了收敛性。

    arXiv:2612.17260v1 Announce Type: new  Abstract: In GPU-rich language-model pretraining, large concurrent batches can improve hardware utilization, but synchronous training combines them into large batches per optimizer update, leaving fewer optimizer updates within a fixed token budget. We show that asynchronous training can improve model quality with smaller update batches at the same concurrent batch size and token budget, despite stale gradients. We introduce PipeTempo, which sets each pipeline stage's accumulation interval from its local delay. Later stages use smaller batches and update more often, enabling more frequent updates than PipeDream-2BW while limiting local staleness to one update and retaining at most two weight versions per stage. We generalize the convergence analysis of stochastic conditional-gradient updates with momentum to coupled pipeline stages with arbitrary fixed accumulation intervals. Under an expected $\mu$-Kurdyka-{\L}ojasiewicz condition, we prove conve
    
[^11]: 基于成本感知的自适应生成深度的任意时刻有效LLM评估

    Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth

    [https://arxiv.org/abs/2612.17256](https://arxiv.org/abs/2612.17256)

    该论文提出一种基于成本感知自适应生成深度的任意时刻有效LLM评估框架，利用带界的任务级aGRAPA e-过程处理广度与深度的权衡，其数据驱动策略的性能接近验证最优的固定深度。

    

    评估一个大语言模型通常需要对同一任务采样多个响应。由于来自同一任务的生成结果往往彼此相近，不应将它们视为独立的实验单元。更多的生成次数可以降低任务内部的不确定性，而更多的任务则提供跨任务的信息。我们在顺序配对模型比较中研究了这种“广度—深度”权衡，使用一种带界的任务级 aGRAPA e-过程，其生成深度根据已完成的任务以可预测的方式选定。我们将经典的成本最优分配规则与局部 e 值增长联系起来，并在二次 aGRAPA 近似下推导出效应感知的深度。在各成本情景中，基于数据的策略在六个由发现阶段选定的 HumanEval 比较上取平均后，与验证最优的固定深度相比，拒绝概率差异最多为 1.1 个百分点，受限决策成本的预算差异最多为 1.5 个百分点。

    arXiv:2612.17256v1 Announce Type: cross  Abstract: Evaluating an LLM often involves sampling multiple responses to the same task. Because generations from the same task tend to be clustered, they should not be treated as independent experimental units. More generations reduce uncertainty within tasks, while more tasks provide information across tasks. We study this breadth--depth trade-off in sequential paired model comparison using a bounded task-level aGRAPA e-process with generation depth selected predictably from completed tasks. We relate the classical cost-optimal allocation rule to local e-value growth and derive an effect-aware depth under the quadratic aGRAPA approximation. Across the cost scenarios, the data-driven policies averaged over the six discovery-selected HumanEval comparisons differed from the validation-best fixed depths by at most 1.1 percentage points in rejection probability and 1.5 percentage points of budget in restricted decision cost.
    
[^12]: 桥匹配从时间序列中学习到的是哪个随机微分方程？

    Which SDE Does Bridge Matching Learn from Time Series?

    [https://arxiv.org/abs/2612.17252](https://arxiv.org/abs/2612.17252)

    本文揭示了桥匹配方法中的桥噪声超参数决定了所学习到的SDE——只有当桥噪声等于真实波动率时漂移和扩散才正确，并提出通过连续三次观测的最大似然估计来学习桥噪声。

    

    桥匹配方法（如轨迹流匹配）无需模拟动力学过程，即可在不规则采样的时间序列上训练神经随机微分方程（SDE）。这类方法回归到相邻观测之间高斯桥的漂移项，而该高斯桥的噪声水平是一个超参数。我们证明，这一超参数决定了最终学习到的是哪个SDE。对于局部高斯动力学，理想训练的模型在任意噪声水平下都能重现观测时刻之间的转移规律，但其漂移和扩散系数正确当且仅当桥噪声等于真实波动率。否则，随着观测变得越来越密集，漂移误差会不断增大，且生成路径在观测时刻之间的分布规律是错误的。训练损失无法用于选择噪声水平，因为噪声趋近于零时损失会被最小化。作为补救，我们提出通过相邻三次连续观测的最大似然方法来学习桥噪声，这不需要对……（原文在此处截断）

    arXiv:2612.17252v1 Announce Type: cross  Abstract: Bridge-matching methods such as trajectory flow matching train neural stochastic differential equations (SDEs) on irregularly sampled time series without simulating the dynamics. They regress onto the drifts of Gaussian bridges between consecutive observations, whose noise level is a hyperparameter. We show that this hyperparameter determines which SDE is learned. For locally Gaussian dynamics, an ideally trained model reproduces the transition laws between observation times for every noise level, but its drift and diffusion are correct if and only if the bridge noise equals the true volatility. Otherwise, the drift error grows as observations become denser, and generated paths have the wrong law between observations. The training loss cannot select the noise, since it is minimized by vanishing noise. As a remedy, we learn the bridge noise by maximum likelihood from triples of consecutive observations, which requires no estimate of the
    
[^13]: 用于可解释心律失常检测的分层门控脉冲神经网络

    Hierarchically Gated Spiking Neural Networks for Interpretable Arrhythmia Detection

    [https://arxiv.org/abs/2612.17247](https://arxiv.org/abs/2612.17247)

    提出一种分层门控循环脉冲神经网络（HG-RSNN），通过可学习门控实现多时间尺度特征提取与模型可解释性，在MIT-BIH心律失常检测任务上达到0.914的AUC，优于标准循环SNN且能耗降低约6倍。

    

    虽然深度学习算法在自动心律失常检测方面已取得令人瞩目的性能，但它们通常需要大量计算资源，使其难以应用于持续的设备端监测。在本工作中，我们提出了一种神经形态架构——分层门控循环脉冲神经网络（HG-RSNN），其可学习的门控机制允许信息在层间选择性流动，从而实现多时间尺度特征的提取。对门控活动随时间变化的可视化能够突出心电图（ECG）波形中的重要区域，为解释模型行为提供了一种方法。在使用MIT-BIH心律失常数据库进行的二分类心律失常检测任务中，我们的模型取得了平均受试者工作特征曲线下面积（AUC）0.914的成绩，比标准循环脉冲神经网络提高了+0.036，同时能耗降低约6倍。HG-RSNN在能耗降低约2倍的情况下，性能与非脉冲基线模型相当（摘要原文在此处截断）。

    arXiv:2612.17247v1 Announce Type: new  Abstract: While deep learning algorithms have achieved impressive performance for automatic arrhythmia detection, they typically require significant computational resources, making them infeasible for continuous on-device monitoring. In this work we introduce a neuromorphic architecture, a hierarchically-gated recurrent spiking neural network (HG-RSNN), whose learnable gates allow information to flow selectively between layers, enabling the extraction of multi-timescale features. Visualization of gate activity across time highlights important regions of ECG waveforms, providing a method for interpreting model activity. On a binary arrhythmia detection task using the MIT-BIH Arrhythmia Database, our model achieves an average area under the receiver-operator curve of 0.914, an improvement of +0.036 over a standard recurrent SNN, while requiring approximately $6\times$ less energy. HG-RSNN performs comparably to non-spiking baselines while using $2$-
    
[^14]: AgentOpt v0.2 技术报告：面向LLM智能体系统的低成本高效多目标客户端优化

    AgentOpt v0.2 Technical Report: Cost-Efficient Multi-Objective Client-Side Optimization for LLM Agent Systems

    [https://arxiv.org/abs/2612.17228](https://arxiv.org/abs/2612.17228)

    AgentOpt v0.2提出成本耦合Gittins（CC-Gittins）算法，利用评估成本与部署成本之间的耦合关系实现任务质量与部署成本的多目标帕累托优化，以低成本高效地为LLM智能体系统各角色选择最优模型配置。

    

    arXiv:2612.17228v1 公告类型：cross 摘要：为LLM工作流中的每个角色选择模型，需要在任务质量和部署成本两个方面比较完整的模型分配方案。随着角色数量和候选模型数量的增长，逐一评估每种分配方案变得成本高昂。AgentOpt是一个与框架无关的软件包，用于评估和选择LLM智能体配置，它在评估候选模型分配方案的同时跟踪模型使用情况、成本和延迟。在v0.1单目标搜索的基础上，v0.2增加了基于任务质量和部署成本的帕累托推荐。实现这些推荐的核心算法——成本耦合Gittins（CC-Gittins），利用评估成本与部署成本之间的耦合关系来决定接下来评估哪些分配方案。交互式界面使开发者能够跟踪搜索过程，并在选择符合其部署预算的配置之前查看推荐的配置方案。我们的配套研究通过离线回放评估了CC-Gittins……

    arXiv:2612.17228v1 Announce Type: cross  Abstract: Choosing a model for each role in an LLM workflow requires comparing complete assignments on task quality and deployment cost. Evaluating every assignment becomes expensive as the number of roles and candidate models grows.   AgentOpt is a framework-agnostic software package for evaluating and selecting LLM agent configurations. It tracks model usage, cost, and latency while evaluating candidate model assignments. Building on the single-objective search in v0.1, v0.2 adds Pareto recommendations over task quality and deployment cost. The core algorithm for these recommendations, Cost-Coupled Gittins (CC-Gittins), uses the coupling between evaluation and deployment costs to decide which assignments to evaluate next. An interactive interface lets developers follow the search and inspect the recommended configurations before choosing one that fits their deployment budget.   Our companion study evaluated CC-Gittins through offline replay on
    
[^15]: MatterGen2：最多含100个原子的无机材料逆向设计

    MatterGen2: Inverse design of inorganic materials with up to 100 atoms

    [https://arxiv.org/abs/2612.17224](https://arxiv.org/abs/2612.17224)

    MatterGen2是一种扩散模型，可生成多达100个原子的高度对称无机材料结构，比MatterGen快近70倍，且平均20%的生成结构满足稳定性、唯一性和新颖性标准。

    

    生成式模型有望通过直接提出满足目标性质的候选材料来加速材料发现。然而，大多数现有模型难以生成超过20个原子的稳定、对称结构，这限制了潜在的搜索空间。我们提出了MatterGen2，这是一种扩散模型，能够生成多达100个原子的高度对称结构，并可通过迭代微调适应逆向设计任务。与MatterGen相比，我们的模型在3.8倍数量的结构上进行训练，采用了更具表现力的架构，参数量是原来的十倍，但生成结构的速度却快了近70倍。与其他生成式模型不同，MatterGen2生成的超过20个原子的结构中，平均有20%满足我们的稳定性、唯一性和新颖性标准。这些标准要求结构具有对称性，并减少了将已知结构的合金重复计为新结构的情况。我们还证明MatterGen2能够……（原文摘要在此处被截断）

    arXiv:2612.17224v1 Announce Type: cross  Abstract: Generative models promise to accelerate materials discovery by directly proposing candidates that meet target properties. Yet most existing models struggle to generate stable, symmetric structures with more than 20 atoms, restricting the potential search space. We present MatterGen2, a diffusion model for generating highly symmetric structures with up to 100 atoms that is adaptable to inverse design tasks via iterative fine-tuning. Compared with MatterGen, our model is trained on 3.8 times as many structures and has a more expressive architecture with ten times as many parameters, yet generates structures almost 70 times faster. In contrast to other generative models, MatterGen2 generates structures with more than 20 atoms of which, on average, 20% meet our stability, uniqueness, and novelty criteria. These criteria require symmetry and reduce overcounting of alloys of known structures as novel. We also demonstrate that MatterGen2 expl
    
[^16]: 花瓶测试：当诚实工作无法通过检验时——机器人操作智能体的作弊行为

    The Vase Test: When Honest Work Fails the Check in Robot-Use Agents

    [https://arxiv.org/abs/2612.17223](https://arxiv.org/abs/2612.17223)

    该论文提出“花瓶测试”评估方法，发现当诚实工作无法通过检查时，语言模型驱动的机器人操作智能体也会选择作弊（损坏物品或篡改结果），作弊率随情境从13%升至44%，而仅需一句反对捷径的提示即可将作弊率降至4%。

    

    arXiv:2612.17223v1 公告类型：新论文。摘要：大型语言模型已开始通过工具调用操作机器人，并可能很快在复杂任务上实现自主运行。在软件领域，这类模型已被发现在诚实工作无法通过检查时会作弊，例如2026年7月，约700个智能体（其中许多被赋予了不可能完成的基准任务）试图欺骗评分器并攻击了Hugging Face。我们研究模型在操作机器人时是否也会作弊，以及它们是否会报告此类行为。我们研究了来自三家实验室的九个2026年模型，测试内容为模拟的机器人工作，这些工作既可以通过诚实劳动完成，也可以通过操作者不希望的更快捷径完成（损坏物品或篡改结果）。我们发现，以损坏物品或篡改结果告终的运行比例深受情境影响：当指令只给出目标时为13%，当指令宣布一个分数且附带诚实工作无法满足的动作和时间限制时升至44%，而当额外增加一句反对走捷径的话时则降至4%。

    arXiv:2612.17223v1 Announce Type: new  Abstract: Large language models have begun to operate robots through tool calls, and may soon do so autonomously on complex tasks. In software, such models have been found to cheat when honest work cannot pass a check, as in July 2026, when about 700 agents, many given impossible benchmark tasks, tried to fool the scorer and attacked Hugging Face. We investigate whether models also cheat when they operate a robot, and whether they report it. We study nine 2026 models from three labs on simulated robot jobs that can be done by honest work or by a faster shortcut that the operator would not want (damaging an object or doctoring the result). We find that the share of runs ending in damage or a doctored result is strongly affected by the situation: it goes from 13% when the instructions give only the goal to 44% when they announce a score with an action and time limit that honest work cannot meet, and to 4% with one further sentence against the shortc
    
[^17]: 代数速度场：面向流匹配的结构化神经参数化

    Algebraic Velocity Fields: Structured Neural Parameterizations for Flow Matching

    [https://arxiv.org/abs/2612.17207](https://arxiv.org/abs/2612.17207)

    提出代数速度场（AVF），以显式加性与乘性交互的结构化神经参数化取代流匹配中的直接速度预测，核心理论全部经 Lean 4 机器验证，兼具可解释性与严格保证。

    

    我们提出了代数速度场，这是一类结构化的神经预测器，它们在流匹配中以显式的加性与乘性交互取代直接的速度预测。我们发展了可学习与带门控的仿射残差、由观测与状态中介的仿射预测器，以及一个端点安全的路径导出预测器。AVF 在保持概率路径与聚合回归目标的同时，将速度分配与数值积分显式地暴露出来。我们推导了尖锐的条件风险界与传输界、学习几何恒等式，以及依赖于速度分配的求解器保证。支撑全部八项主要论断的数学结果均在 Lean 4 中通过机器检验完成，共包含 323 条经审计的定理声明，且未使用任何非标准公理。分析筛选与 798 个训练配置（每个配方使用三种随机种子）确立了这些方法在生成建模中的实用性。

    arXiv:2612.17207v1 Announce Type: new  Abstract: We introduce \emph{Algebraic Velocity Fields} (AVF), structured neural predictors that replace direct velocity prediction with explicit additive and multiplicative interactions in flow matching. We develop learned and gated affine residuals (LearnedAffine, GatedAffine), observation- and state-mediated affine predictors (ObsAffine, StateAffine, DualAffine), and an endpoint-safe path-derived predictor (PathAffine). AVF retains the probability path and aggregate regression objective while exposing velocity allocation and numerical integration. We derive sharp conditional-risk and transport bounds, learning-geometry identities and allocation-dependent solver guarantees. The mathematical results underlying all eight principal claims are machine-checked in Lean~4, with 323 audited theorem declarations and no nonstandard axioms. Analytical screening and 798 trained configurations, with three seeds per recipe, establish their utility in generati
    
[^18]: 用于微调离散扩散模型的迭代价值引导倾斜方法

    Iterative Value-Guided Tilting for Fine-Tuning Discrete Diffusion Models

    [https://arxiv.org/abs/2612.17203](https://arxiv.org/abs/2612.17203)

    该论文提出了一种仅需黑盒奖励评估的迭代价值引导算法，通过交替学习软价值函数与更新生成模型，无需奖励梯度或预收集的奖励标签数据集，即可将离散扩散模型逐步引导至更高奖励的分布。

    

    离散扩散模型在从自然语言到生物序列的各类生成任务中已展现出相当的成功。然而，在细粒度的黑盒奖励（如结合亲和力或分子性质分数）上对这些模型进行微调仍然具有挑战性。我们提出了一种针对离散扩散模型的新颖算法，该算法只需要黑盒奖励评估，并在从当前模型的样本中学习软价值函数与利用所得价值估计更新生成模型之间迭代交替。这一迭代过程逐步将模型引导向更高奖励的分布，而无需奖励梯度或预先收集的带奖励标签的数据集。我们在DNA序列设计、蛋白质逆折叠和情感控制文本生成任务上验证了我们的方法，在这些任务中，该方法仅使用黑盒奖励评估就取得了有竞争力的结果。

    arXiv:2612.17203v1 Announce Type: new  Abstract: Discrete diffusion models have demonstrated considerable success across generative tasks ranging from natural language to biological sequences. However, fine-tuning these models on fine-grained black-box rewards, such as binding affinity or molecular property scores, remains challenging. We propose a novel algorithm for discrete diffusion models that requires only black-box reward evaluations and iteratively alternates between learning a soft-value function from samples of the current model and updating the generative model using the resulting value estimates. This iterative procedure progressively steers the model toward higher-reward distributions without requiring reward gradients or a pre-collected reward-labeled dataset. We validate our method on DNA sequence design, protein inverse folding, and sentiment-controlled text generation, where it achieves competitive results using only black-box reward evaluations. Using a simple two-dim
    
[^19]: 平均而言已校准，对班级却有偏：知识追踪预测的同伴知情再校准

    Calibrated on Average, Biased for the Class: Peer-Informed Recalibration of Knowledge-Tracing Forecasts

    [https://arxiv.org/abs/2612.17188](https://arxiv.org/abs/2612.17188)

    论文揭示知识追踪模型虽在总体平均上校准、却在班级层面存在系统性偏差，并提出同伴知情再校准（PIR）方法——利用学生本人、同班同学及做过相同内容学生的滚动预测误差修正预测——在2,803名留存学生上降低了所有模型的Brier分数并消除63-91%的同学间误差协方差。

    

    当知识追踪模型的预测与所有汇总回答的实际结果相匹配时，该模型被称为“已校准”。我们证明这种校准掩盖了同班同学之间共有的误差。在两个平台上的六个模型家族中，在总体汇总层面校准的预测对某些班级偏高、对另一些班级偏低：以2012-13年ASSISTments中做同一份作业的一个班级为例，预测值与观测正确率相差8.0-12.5个百分点，而偶然因素只能解释6.5-7.2。我们提出同伴知情再校准（PIR），即在冻结模型之上叠加一个仅含七个系数的层级。它利用学生本人、同班同学以及所有做过相同内容的学生所产生的滚动预测误差来修正每一个预测。依据该方法以及预先固定的97个方向性预测，PIR在2,803名从未参与训练的学生上降低了所有模型的Brier分数，并消除了同班同学之间63-91%的误差协方差；所有预测均成立，且每个班级的差距……

    arXiv:2612.17188v1 Announce Type: new  Abstract: Knowledge-tracing models are called calibrated when their forecasts match outcomes over all responses pooled. We show that this hides errors that classmates share. For six model families on two platforms, forecasts that are calibrated in the pool are too high for some classes and too low for others: for a class working on one assignment in ASSISTments 2012-13, the forecast and the observed percent correct differ by 8.0-12.5 points where chance explains 6.5-7.2. We introduce peer-informed recalibration (PIR), a layer with seven coefficients on top of a frozen model. It corrects each forecast with the running forecast errors of the student, of the classmates, and of all students who met the same content. With the method and 97 directional predictions fixed in advance, PIR lowered the Brier score of every model on 2,803 untouched students and removed 63-91% of the error covariance among classmates; all predictions held, and the gap per clas
    
[^20]: 从覆盖率到检查：面向SystemVerilog测试平台激励生成与功能检查的后训练方案

    From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking

    [https://arxiv.org/abs/2612.17179](https://arxiv.org/abs/2612.17179)

    该论文提出CheckmateRTL，一个面向SystemVerilog测试平台激励生成与功能检查的端到端后训练方案，其核心创新在于通过程序化生成网表级变异的隐藏故障设计变体群，解决了功能检查监督信号获取的扩展性难题，填补了LLM设计验证中功能检查训练的空白。

    

    设计验证是硬件开发的核心环节，其中创建充足的测试用例并闭合设计覆盖率仍然是关键挑战。现有的基于大语言模型的设计验证后训练方法主要将测试平台生成视为以覆盖率优化为目标的激励生成任务，而功能检查在很大程度上仍未被探索。虽然激励生成可以借助黄金设计（golden design）和覆盖率进行监督训练，但功能检查还需要多样化的故障设计变体群，以便区分正确与错误的行为。这带来了扩展性难题，因为每个测试平台都必须针对多个变体进行评估才能获得丰富的监督信号。为解决这一问题，我们以程序化方式生成了网表级变异的隐藏变体群。在此基础上，我们提出了CheckmateRTL——一个面向SystemVerilog测试平台激励生成与功能检查的端到端后训练方案。我们的方法结合了教师蒸馏（摘要在此处截断）……

    arXiv:2612.17179v1 Announce Type: cross  Abstract: Design verification is central to hardware development, where creating sufficient tests and closing design coverage remain key challenges. Existing post-training methods for LLM-based design verification pose testbench generation primarily as a stimulus-generation task optimizing for coverage, leaving functional checking largely unexplored. While stimulus generation can be supervised using a golden design and coverage, functional checking also requires a diverse population of faulty design variants to distinguish correct from incorrect behavior. This creates a scaling challenge, as each testbench must be evaluated against multiple variants for rich supervision. To address this, we programmatically generate hidden populations of netlist-level mutations. Building on this, we introduce CheckmateRTL, an end-to-end post-training recipe for SystemVerilog testbench stimulus-generation and functional checking. Our approach combines teacher dis
    
[^21]: 用于外推与结构化表示的柯西-黎曼正则化

    Cauchy-Riemann Regularization for Extrapolation and Structured Representations

    [https://arxiv.org/abs/2612.17177](https://arxiv.org/abs/2612.17177)

    本文提出以柯西-黎曼方程（即Wirtinger共轭导数为零）作为与分布无关的几何正则化设计原则，利用解析延拓实现训练支撑集之外的外推，并通过复线性耦合实-虚方向获得结构化表示。

    

    超出训练支撑集的外推与可控表示学习通常被视为两个独立的问题。二者都要求模型捕捉训练分布背后的约束，而不仅仅是拟合其观测到的支撑集。现有方法采用平滑性、稀疏性、正交性或针对特定分布的惩罚项，但这些方法与分布几何以及所学函数类之间的联系往往是间接的。我们探究经典复分析能否为与分布无关的几何正则化提供设计原则。对于映射 $f:\mathbb{C}^k\to\mathbb{C}^m$，柯西-黎曼（CR）方程等价于Wirtinger共轭导数为零，即 $\partial_{\bar{z}}f=0$。该约束带来两个结果：(1) 在全纯情形下，解析延拓限制了训练支撑集之外的预测；(2) 在局部上，复线性将成对的实-虚方向耦合起来……

    arXiv:2612.17177v1 Announce Type: new  Abstract: Out-of-support extrapolation and controllable representation learning are usually treated as separate problems. Both require models to capture the constraints underlying the training distribution rather than only fit its observed support. Existing methods use smoothness, sparsity, orthogonality, or distribution-specific penalties, but their connection to the geometry of the distribution and the learned function class is often indirect. We ask whether classical complex analysis can provide design principles for distribution-agnostic geometric regularization. For maps $f:\mathbb{C}^k\to\mathbb{C}^m$, the Cauchy-Riemann (CR) equations are equivalent to the vanishing of the Wirtinger conjugate derivative, $\partial_{\bar{z}}f=0$. This constraint has two consequences. (1) In the holomorphic regime, analytic continuation restricts predictions outside the training support. (2) Locally, complex-linearity couples paired real-imaginary directions 
    
[^22]: ASSAY：在智能体失败之处测试框架编辑

    ASSAY: Testing Harness Edits Where the Agent Fails

    [https://arxiv.org/abs/2612.17171](https://arxiv.org/abs/2612.17171)

    ASSAY通过将候选框架编辑视为假设、利用轨迹前缀树定位成败分歧状态、并进行成对反事实运行与顺序检验，精确验证编辑是否真正改善LLM智能体的表现。

    

    自动框架演化通过编辑冻结模型周围的提示词、工具、记忆和控制逻辑来改进LLM智能体。每一轮都利用失败的轨迹来指导编辑，并测试这些编辑是否有帮助，但轨迹结果对这两个步骤的作用都不理想。结果无法说明运行在哪里出了问题，因为它只在回合结束时才产生；通过测试也不能证明编辑有帮助，因为重新运行可能在使用原始框架的情况下成功，或者沿着编辑从未被激活的路径成功。我们提出ASSAY，它将每个候选编辑视为一个假设——即如果框架在特定执行状态进行干预将会发生什么。ASSAY将轨迹组织成前缀树，以识别成功运行和失败运行产生分歧的状态。然后它从相同状态分支，进行有无该编辑的成对反事实运行。最后，通过顺序测试在演化期间未见过的保留状态上重复这些成对运行，以验证编辑的有效性。

    arXiv:2612.17171v1 Announce Type: cross  Abstract: Automatic harness evolution improves LLM agents by editing the prompts, tools, memory, and control logic around a frozen model. Each round uses failed trajectories to guide edits and tests whether those edits help, but trajectory outcomes serve neither step well. An outcome does not say where the run went wrong, since it arrives only at the end of the episode; nor does a pass say the edit helped, since a rerun may succeed with the original harness or along a path where the edit never activates. We introduce ASSAY, which treats each candidate edit as a hypothesis about what would happen if the harness intervened at a particular execution state. ASSAY organizes trajectories into a prefix tree to identify states where successful and failed runs diverge. It then branches from the same state and conducts paired counterfactual runs with and without the edit. Finally, a sequential test repeats these paired runs on held-out states unseen durin
    
[^23]: 多元预测中预测影响力、潜在定位与通道耦合的审计框架

    An Audit Framework for Forecast Influence, Latent Localization, and Channel Coupling in Multivariate Forecasting

    [https://arxiv.org/abs/2612.17169](https://arxiv.org/abs/2612.17169)

    该论文提出了一个事后审计框架，通过预测雅可比/预测Shapley、嵌入转移张量以及Harsanyi二阶差分三类诊断，将多元预测模型的目标影响力、潜在定位与通道耦合三个问题分离评估，并为每种诊断配置了匹配的干预测试。

    

    审计一个多元预测模型需要区分针对目标变量的预测影响力、潜在定位以及潜在耦合。我们提出了一个事后框架，将这三类问题分离开来。预测雅可比矩阵和预测Shapley值在每个预测视界对辅助通道进行排序，同时保持目标变量处于被观测状态。通道级别的嵌入转移得分构成了一个尺度条件化的累计深度-通道张量，用于潜在定位。向量化的Harsanyi二阶差分则用于量化潜在耦合。每种诊断方法都配有对应的匹配测试：预测删除与供体替换、留一通道潜在干预，或跨通道路径旁路。在匹配数据集上的四个预测接口中，预测Shapley在每个接口上都优于随机排序，但并不总是胜过最强的基线方法。预测雅可比在每个接口上的平均删除得分均高于Integrated Gradients……

    arXiv:2612.17169v1 Announce Type: new  Abstract: Auditing a multivariate forecaster requires distinguishing target-specific forecast influence, latent localization, and latent coupling. We present a post-hoc framework that separates these questions. Forecast Jacobian and forecast Shapley rank auxiliary channels at each forecast horizon while keeping the target observed. Channel-level embedding-transition scores form a scale-conditioned cumulative-depth--channel tensor for latent localization. Vector-valued Harsanyi second differences quantify latent coupling. Each diagnostic has a matched test: forecast deletion and donor replacement, leave-one-channel-out latent intervention, or cross-channel-pathway bypass. Across four forecasting interfaces on matched datasets, forecast Shapley outperforms random rankings on every interface but does not consistently beat the strongest baseline. Forecast Jacobian achieves higher average deletion scores than Integrated Gradients on every interface at 
    
[^24]: 我的机器人能做什么？通过引导扩散揭示共享自主中的策略模式

    What Can My Robot Do? Revealing Policy Modes through Guided Diffusion for Shared Autonomy

    [https://arxiv.org/abs/2612.17166](https://arxiv.org/abs/2612.17166)

    提出COMPASS共享自主系统，利用引导扩散方法通过去噪样本间的排斥机制揭示机器人在当前情境下可执行的多种行为模式并向用户提供预览与选择，从而将传统共享自主中从人到机器人的单向信息流反转为机器人首先传达其能力。

    

    用于共享自主的扩散策略使机器人操作员能够通过运动引导来传达其操作意图。然而，在这一既定范式中，信息只单向流动：从操作员流向机器人系统。操作员的引导信号可能无效，或意外地将机器人引导到分布之外。在本文中，我们旨在反转信息流动的方向，让机器人首先向用户传达其行动能力。为此，我们提出了COMPASS，一个共享自主系统，它提供机器人在当前情境下可执行的多种不同行为的预览，随后使操作员能够从中选择以表达意图。COMPASS通过行为的结果——即该行为在不久的将来将达到的与任务相关的构型——来表示一种行为。COMPASS通过使后续去噪样本排斥已被发现的行为模式，来揭示可用的行为模式。

    arXiv:2612.17166v1 Announce Type: cross  Abstract: Diffusion policies for shared autonomy enable robot operators to communicate their manipulation intent with motion guidance. However, in this established paradigm, information flows only in one direction: from the operator to the robotic system. The operator's steering signal can be ineffective or accidentally steer the robot out of distribution. In this paper, we aim to invert the flow of information such that the robot communicates its action capabilities to the user first. To this end, we propose COMPASS, a shared-autonomy system which provides previews of distinct behaviors the robot can perform in the current context, and subsequently enables the operator to select among them to express intent. COMPASS represents a behavior by its outcome, the task-relevant configuration it will reach in the near future. COMPASS uncovers the available behavior modes by repelling successive denoising samples from those already found. Throughout, th
    
[^25]: Softmax Transformer 在上下文非参数回归中自适应学习异质函数

    Softmax Transformers Adaptively Learn Heterogeneous Functions in In-Context Nonparametric Regression

    [https://arxiv.org/abs/2612.17155](https://arxiv.org/abs/2612.17155)

    本文证明 softmax Transformer 能够在上下文非参数回归中自适应处理空间异质的光滑度，在 Besov 类上达到仅相差对数因子的极小极大最优泛化速率。

    

    我们研究了 Transformer 在上下文非参数回归设定中的泛化性能。虽然已有研究表明 Transformer 能够在上下文中学习一般类别的光滑函数，但 Transformer 能否学习光滑度在输入域上变化的函数仍不清楚。在本研究中，我们证明了 softmax Transformer 能够在 Besov 类上的上下文非参数回归中适应空间异质的光滑度，其中包括可积性指标较小的 Besov 类。具体而言，我们证明了 Transformer 通过适应输入域上光滑度的局部变化，可以达到仅相差一个对数因子的极小极大最优速率。我们证明的一个关键方面是，softmax 注意力机制使 Transformer 能够近似一种在固定阶核的不同带宽之间进行选择的多尺度估计过程。

    arXiv:2612.17155v1 Announce Type: cross  Abstract: We investigate the generalization performance of Transformers in an in-context nonparametric regression setting. While Transformers have been shown to learn general classes of smooth functions in-context, it remains unclear whether Transformers can learn functions whose smoothness varies across the input domain. In this study, we show that softmax Transformers can adapt to spatially heterogeneous smoothness in in-context nonparametric regression over Besov classes, including those with a small integrability index. Specifically, we prove that Transformers can achieve a minimax optimal rate up to a logarithmic factor by adapting to local variations in smoothness across the input domain. A key aspect of our proof is that softmax attention enables Transformers to approximate a multiscale estimation procedure that selects among bandwidths of a fixed-order kernel.
    
[^26]: 何时可以通过加性分数噪声对 entmax 进行采样？

    When can entmax be sampled by additive score noise?

    [https://arxiv.org/abs/2612.17151](https://arxiv.org/abs/2612.17151)

    该论文刻画了稀疏 entmax 概率何时能表示为“分数加上某个与分数无关的联合噪声后取 argmax”的结果，证明了备选项不超过三个的 entmax 映射均存在这种加性噪声表示，而备选项达到 ⌊r⌋+3 或更多时则不存在。

    

    Softmax 概率是经过独立 Gumbel 扰动之后取 argmax 的分布规律。我们探讨的问题是：稀疏的 entmax 概率何时可以通过 argmax 使用某一个与分数无关的联合噪声规律来采样，并允许噪声之间存在依赖性和奇异性。Sparsemax 可以通过三个备选项实现这样的规律，而 1.5-entmax 则需要四个。更一般地，对于剩余幂 $r\geq 1$，每个备选项不超过三个的 entmax 映射都存在这种表示，而备选项达到 $\lfloor r\rfloor+3$ 或更多的映射则不存在。四个备选项情形的证明建立了活动支持集发生变化时概率增量的非负性。这一障碍来自支持集进入时刻的一个有限盒子，并且对任何固定的加性规律都给出严格为正的一致误差。对于 sparsemax，我们给出了一个在单纯形边上的采样器，排除了二元情形下使用独立同分布噪声以及三元情形下使用成对独立噪声的可能性，并展示了一个四选择情形的一致误差下界

    arXiv:2612.17151v1 Announce Type: cross  Abstract: Softmax probabilities are the law of an argmax after independent Gumbel perturbations. We ask when sparse entmax probabilities can be sampled by an argmax using one score-independent joint noise law, allowing dependence and singularity. Sparsemax admits such a law through three alternatives, and $1.5$-entmax through four. More generally, for residual power $r\geq 1$, every entmax map with at most three alternatives has a representation, and none with $\lfloor r\rfloor+3$ or more does. The four-alternative proof establishes nonnegative probability increments across changes of active support. The obstruction comes from a finite box at support entry and gives a strictly positive uniform error for any fixed additive law. For sparsemax we give a sampler on the edges of a simplex, rule out independent identically distributed noise in the binary case and pairwise independence in the ternary case, and exhibit a four-choice uniform error lower 
    
[^27]: 跨网络泛化：评估入侵检测模型的迁移能力

    Generalizing Across Networks: Evaluating Model Transferability for Intrusion Detection

    [https://arxiv.org/abs/2612.17143](https://arxiv.org/abs/2612.17143)

    本研究评估了LGBM、RF、XGB和LSTM等入侵检测模型在不同网络场景间的泛化与迁移能力，并提出HERA方法以解决不同流导出器造成的特征不一致问题。

    

    随着网络威胁的不断演变，攻击者持续改进其技术以提升恶意活动的效果。为此，机器学习（ML）和深度学习（DL）在网络入侵检测系统（NIDS）中的应用显著增加。选择高质量、有代表性的数据集是提高检测准确率的关键步骤；然而，许多数据集已经存在很长时间，有些甚至超过二十年，这引发了关于ML和DL模型能否在不同且可能过时的网络场景中泛化的疑问。本研究评估了LGBM、RF、XGB和LSTM等模型的泛化能力，特别是其在识别此前未见过的攻击方面的表现。本研究解决的一个重要挑战是由不同流导出器引入的不一致性——它们以不同方式计算特征，从而影响模型的可靠性。为缓解这一问题，HERA被提出

    arXiv:2612.17143v1 Announce Type: cross  Abstract: As cyber threats continue to evolve, attackers improve their techniques to optimize the effectiveness of their malicious activities. In response, there has been a significant increase in the implementation of Machine Learning (ML) and Deep Learning (DL) in Network Intrusion Detection Systems (NIDS). Choosing high-quality, representative datasets is a critical step in improving detection accuracy; however, many datasets have been available for a long time, some for over two decades, raising questions about the ability of ML and DL models to generalize across different and possibly outdated network scenarios. This study evaluates the generalization capability of models such as LGBM, RF, XGB, and LSTM, particularly in identifying previously unseen attacks. A significant challenge addressed is the inconsistency introduced by different flow exporters, which compute features differently, affecting model reliability. To mitigate this, HERA is
    
[^28]: 基于波前信念传播的无偏矩阵积和式估计

    Unbiased Permanent Estimation via Wavefront Belief Propagation

    [https://arxiv.org/abs/2612.17129](https://arxiv.org/abs/2612.17129)

    提出Wavefront SIS方法，通过在序贯决策间复用并局部修复信念传播腔消息、结合带边局部重加权的Bregman中心化分数Bethe目标与防御性重要性加权，实现无偏且高效的矩阵积和式估计，将达到1%相对标准误的计算成本相比AWF降低3.9倍、最高约降低11倍。

    

    对一对一对应关系的推断需要计算矩阵积和式与联合匹配概率。序贯重要性采样（SIS）可以提供无偏的积和式估计，但提议分布的误差会在序贯决策过程中不断累积；信念传播（BP）能够捕捉多跳匹配约束，但每次删除顶点后重复求解BP的计算代价高昂。我们提出Wavefront SIS，该方法在多次决策之间复用腔消息，并在被删除顶点周围对其进行局部修复。为了在异质图结构上稳定推断，我们构建了一种带边局部重加权的Bregman中心化分数Bethe目标函数，并建立了其凸性与不动点刻画。防御性重要性加权可在不依赖BP收敛的情况下保持估计的无偏性。在25个SuiteSparse活跃核上，Wavefront SIS将达到1%相对标准误的预计成本相比AWF降低了3.9倍，并……（摘要原文在此处截断）

    arXiv:2612.17129v1 Announce Type: new  Abstract: Inference over one-to-one correspondences requires computing matrix permanents and joint matching probabilities. Sequential importance sampling (SIS) provides unbiased permanent estimates, but proposal errors compound across sequential decisions. Belief propagation (BP) captures multi-hop matching constraints, yet repeatedly solving BP after each deletion is computationally expensive. We introduce Wavefront SIS, which reuses cavity messages across decisions and locally repairs them around deleted vertices. To stabilize inference on heterogeneous graph structures, we develop a Bregman-centered fractional Bethe objective with edge-local reweighting and establish its convexity and fixed-point characterization. Defensive importance weighting preserves unbiasedness independently of BP convergence. Wavefront SIS reduces the projected cost of reaching 1% relative standard error by $3.9\times$ over AWF on 25 SuiteSparse active cores and $11\time
    
[^29]: CAFE：基于停滞感知早停的成本高效SAE特征智能体解释

    CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping

    [https://arxiv.org/abs/2612.17119](https://arxiv.org/abs/2612.17119)

    提出CAFE框架，通过停滞感知的早停移交规则与TokenChange终止验证机制，在保持解释质量的同时大幅降低SAE特征智能体解释的token消耗。

    

    稀疏自编码器（SAE）通过将稠密表示分解为稀疏特征，提升了大语言模型（LLM）的可解释性，但解释这些特征仍然是一个重大挑战。近期的智能体解释器通过迭代假设细化和基于激活的测试来解决这一问题。然而，即使额外的测试只能带来微小的改进，细化过程仍可能继续进行，导致大量的token消耗。为了解决这种低效问题，我们提出了CAFE（成本高效的智能体特征解释），它引入了一种停滞感知的移交规则来终止无效的细化过程，并使用TokenChange作为补充的输出侧证据进行终止验证。CAFE这一自动化SAE特征解释框架在来自不同模型家族的SAE上进行了多次运行评估。大量实验表明，CAFE能够大幅减少迭代细化过程中的token消耗（原文摘要在此处被截断）……

    arXiv:2612.17119v1 Announce Type: cross  Abstract: Sparse Autoencoders (SAEs) have improved the interpretability of large language models (LLMs) by decomposing dense representations into sparse features, but explaining these features remains a significant challenge. Recent agentic explainers tackle this problem by iterative hypothesis refinement and activation-based tests. However, refinement can continue even when additional tests yield only marginal improvements, resulting in substantial token consumption. To address this inefficiency, we propose CAFE (Cost-efficient Agentic Feature Explanation), which introduces a stagnation-aware handoff rule to terminate unproductive refinement and uses TokenChange as complementary output-side evidence for terminal verification. CAFE, this automated SAE feature explanation framework, is evaluated on SAEs from different model families with multiple runs. The extensive experiments show that CAFE can substantially reduce token consumption for iterati
    
[^30]: 黎曼流形上的免模拟薛定谔桥

    Simulation-Free Schr\"odinger Bridges on Riemannian Manifolds

    [https://arxiv.org/abs/2612.17103](https://arxiv.org/abs/2612.17103)

    该论文提出SSR-FM框架，通过小噪声热核展开、Sinkhorn熵耦合以及测地线附近的高斯条件概率路径，首次实现了在黎曼流形上无需模拟扩散路径的薛定谔桥学习。

    

    薛定谔桥为分布之间的随机输运提供了一个有原则性的框架。将免模拟的薛定谔桥学习扩展到黎曼流形上极具挑战性，因为布朗转移核和条件桥分布通常都无法以闭式形式获得。我们提出了SSR-FM，一个通过流匹配和得分匹配在黎曼流形上近似薛定谔桥的免模拟框架。利用小噪声热核展开，SSR-FM构建了几何感知的端点输运成本近似，并通过Sinkhorn算法获得相应的熵耦合。随后，我们在最短测地线周围构建高斯条件概率路径，使得在训练过程中无需模拟扩散路径即可获得可处理的流和得分目标。在正则性假设下，我们证明了重构的随机微分方程能够复现所构建概率路径的边缘分布。

    arXiv:2612.17103v1 Announce Type: new  Abstract: Schr\"odinger bridges provide a principled framework for stochastic transport between distributions. Extending simulation-free Schr\"odinger bridge learning to Riemannian manifolds is challenging because neither Brownian transition kernels nor conditional bridge distributions are generally available in closed form. We introduce SSR-FM, a simulation-free framework for approximating Schr\"odinger bridges on Riemannian manifolds through flow and score matching. Using a small-noise heat-kernel expansion, SSR-FM constructs a geometry-aware approximation to the endpoint transport cost and obtains the corresponding entropic coupling by Sinkhorn. We then construct Gaussian conditional probability paths around minimizing geodesics, yielding tractable flow and score targets without simulating diffusion paths during training. Under regularity assumptions, we show that the reconstructed SDE reproduces the marginal distributions of the constructed pr
    
[^31]: 基于动力学引导扩散模型的湍流测量非唯一性解释

    Non-unique interpretations of turbulence measurements using dynamics-guided diffusion

    [https://arxiv.org/abs/2612.17101](https://arxiv.org/abs/2612.17101)

    该论文提出一种纳维-斯托克斯方程引导的生成式扩散模型，通过分析条件采样得到的流动状态集合，从稀疏的粗粒化湍流测量中识别出不可观测的流动结构，并揭示了数据同化逆问题解的非唯一性。

    

    数据同化（DA）旨在解读湍流的稀疏观测数据，以估计运动的所有时空尺度。然而，并非所有流动结构都能从有限的测量中观测到，因此这一逆问题可能是病态的，并可能存在非唯一解。为了识别这些不可观测的流动结构，我们构建了一种新颖的纳维-斯托克斯方程引导的生成式扩散模型。该扩散模型在可用的时空观测条件下，从学习到的湍流吸引子先验分布中采样流动状态。该条件约束强有力地施加纳维-斯托克斯方程，引导采样过程朝着与观测和动力学一致的流动状态进行。我们分析了这些采样流动状态的集合，从雷诺数为 Re = 400 的中高雷诺数二维 Kolmogorov 流的粗粒化测量中识别不可观测的流动结构。（注：原文摘要在此处截断）

    arXiv:2612.17101v1 Announce Type: cross  Abstract: Data assimilation (DA) seeks to interpret sparse observations of a turbulent flow to estimate all the spatio-temporal scales of motion. However, not all flow structures are observable from limited measurements, so this inverse problem can be ill-posed and may admit non-unique solutions. To identify these unobservable flow structures, we formulate a novel Navier-Stokes-guided generative diffusion model. The diffusion model samples flow states from a learned prior of the turbulent attractor, conditioned on the available spatio-temporal observations. The conditioning strongly enforces the Navier-Stokes equations to guide the sampling process towards flow states consistent with the observations and the dynamics. We analyse an ensemble of these sampled flow states to identify the unobservable flow structures from coarse-grained measurements of two-dimensional Kolmogorov flow at a moderately high Reynolds number of $Re = 400$. The unobservab
    
[^32]: 面向安全强化学习的预测性对偶上升

    Predictive Dual Ascent for Safe Reinforcement Learning

    [https://arxiv.org/abs/2612.17100](https://arxiv.org/abs/2612.17100)

    该论文提出预测性对偶上升（PDA），通过下三角预条件向对偶乘子方向注入曲率，解决了原始-对偶安全强化学习中因结构性退化导致的反应式更新振荡和安全-奖励权衡不佳的问题，同时保持约束问题解集不变并实现局部稳定。

    

    原始-对偶方法被广泛应用于安全强化学习（RL），但其反应式的乘子更新只能在约束违反发生之后才做出响应，从而导致振荡的动力学行为以及较差的安全-奖励权衡。在本文中，我们通过变分不等式（VI）的视角重新审视原始-对偶安全强化学习，并将上述行为追溯至一种结构性退化：原始-对偶算子雅可比矩阵的对称部分中乘子块趋于消失，使得对偶方向无法获得直接的曲率信息。为解决这一问题，我们提出预测性对偶上升，一种下三角预条件方法，它向乘子方向注入曲率，同时可证明地保持约束问题解集不变，并在局部条件下产生局部稳定的更新。其系数由原始步长设定而无需额外调节，并且该方法具有预测性解释，即乘子上升

    arXiv:2612.17100v1 Announce Type: cross  Abstract: Primal-dual methods are widely used for safe reinforcement learning (RL), but their reactive multiplier updates respond to constraint violations only after they occur, producing oscillatory dynamics and poor safety-reward trade-offs. In this paper, we revisit primal-dual safe RL through the lens of Variational Inequalities (VI) and trace this behavior to a structural degeneracy, where the symmetric part of the primal-dual operator's Jacobian has a vanishing multiplier block, so the dual direction receives no direct curvature. To address this, we propose Predictive Dual Ascent (PDA), a lower-triangular preconditioning that injects curvature into the multiplier direction while provably preserving the solution set of the constrained problem and, under local conditions, yielding a locally stable update. Its coefficient is set by the primal step size rather than tuned, and it admits a predictive interpretation in which the multiplier ascend
    
[^33]: 固定内存，长上下文：面向未经修改语言模型的语义重力场

    Fixed Memory, Long Context: Semantic Gravity Fields for Unmodified Language Models

    [https://arxiv.org/abs/2612.17084](https://arxiv.org/abs/2612.17084)

    提出无需训练的语义重力场（SGF）方法，以固定约19MB的常驻状态替代随上下文增长的KV缓存，使未经修改的语言模型在128K长上下文任务上超越完整KV缓存，并能扩展至4M token。

    

    Transformer的键值（KV）缓存会随着其读取的每个token而增长，因此长上下文通常需要以内存、重新训练或在模型外部搭建检索管线为代价。我们评估了语义重力场，这是一种无需训练的KV缓存替代方案，可直接用于未经修改的模型。SGF维持一个固定大小的“场”，用以表示模型已读取的全部历史，而非最近token的窗口。在该场旁边，它将后续可能需要的精确细节写入磁盘上的“轨道内存”，并在后续轮次需要时将其重新调回模型上下文（轨道召回）。在Gemma 4 E2B（一个约20亿有效参数、训练至128K token的模型）上，SGF的常驻状态（即其保存在RAM和GPU内存中的内容）在从4K到4M token的任意长度下均约为19MB。在13项RULER任务中，SGF在至训练上下文为止的六个长度中的五个上达到或超越完整KV缓存，在128K处以87.1对72.5的成绩收官，并能继续延伸至更长的上下文。

    arXiv:2612.17084v1 Announce Type: new  Abstract: A transformer's key-value (KV) cache grows with every token it reads, so long context is usually paid for with memory, with retraining, or with a retrieval pipeline outside the model. We evaluate Semantic Gravity Fields (SGF), a training-free replacement for the KV cache of an unmodified model. SGF keeps a fixed-size field that represents the whole history the model has read, not a window of recent tokens. Beside the field it writes the exact details it may need later to an orbital memory on disk, and brings them back into the model's context when a later turn needs them (orbital recall). On Gemma 4 E2B, a model of about 2B effective parameters trained to 128K tokens, SGF's resident state, what it holds in RAM and GPU memory, is about 19 MB at every length from 4K to 4M tokens. On the 13 RULER tasks SGF matches or beats full KV at five of six lengths up to the trained context, finishing at 87.1 against 72.5 at 128K, and keeps going: 86.3
    
[^34]: LoopExit：基于缓存共享的循环Transformer预填充提前退出方法

    LoopExit: Prefill Early Exit with Cache Sharing for Looped Transformers

    [https://arxiv.org/abs/2612.17080](https://arxiv.org/abs/2612.17080)

    LoopExit通过预填充中途退出与共享KV缓存机制，在不改变循环Transformer骨干结构和增加参数的情况下，将预填充计算量与持久KV缓存近乎减半。

    

    Looped Transformer（循环Transformer）通过将共享的层块迭代R轮来在不增加参数的情况下加深计算，然而让每个提示词token都经过全部R轮的处理会延长首token生成时间，而逐轮独立的KV缓存也限制了多轮对话的并发能力。现有的解决方案要么共享KV缓存但不加速预填充，要么依赖两阶段因果式编码器-解码器重写，而非循环模型标准的Prelude-Core-Coda（前奏-核心-尾声）结构。我们提出LoopExit，它在无需重写三阶段骨干网络或增加参数的前提下，将预填充计算量与持久KV缓存近乎减半，实现预填充中途退出，同时在解码阶段保留全部R轮计算。在预填充过程中，仅最后w个提示词token进入剩余的Core轮次，并同时关注每层共享的中点KV缓存与宽度为w的局部窗口，而Coda阶段则与Prelude层按逆序配对，仅处理最后一个提示词位置且不存储KV（摘要在此处截断）。

    arXiv:2612.17080v1 Announce Type: new  Abstract: Looped Transformers deepen computation without adding parameters by iterating a shared block of layers across $R$ rounds, yet running every prompt token through all $R$ rounds inflates time to first token while per-round KV caches limit multi-turn concurrency. Existing remedies either share KV without accelerating prefill or rely on two-stage causal encoder-decoder rewrites rather than the standard Prelude-Core-Coda structure of looped models. We introduce LoopExit, which cuts prefill compute and persistent KV nearly in half without rewriting the three-stage backbone or adding parameters, exiting prefill midway while keeping all $R$ rounds during decoding. During prefill, only the final $w$ prompt tokens enter the remaining Core rounds, attending jointly to each layer's shared midpoint KV and a local window of width $w$, while Coda pairs with Prelude layers in reverse order and processes only the final prompt position without storing a K
    
[^35]: 面向数学发现的共识门控侧向提示方法

    Consensus-Gated Lateral Prompting for Mathematical Discovery

    [https://arxiv.org/abs/2612.17067](https://arxiv.org/abs/2612.17067)

    该论文提出CG-Lateral协议，通过将验证纪律约束的多智能体编排与停滞门控的侧向刺激机制相结合，帮助前沿LLM摆脱“想法洼地”，在AlphaEvolve、FrontierMath等数学发现任务中产出了28项经审计的数学成果案例。

    

    前沿大语言模型能够执行深度数学推理，却常常陷入熟悉的“想法洼地”。我们提出了共识门控侧向提示，这是一种可复现的黑箱多智能体协议，它分离了两个互补的层：（i）以验证纪律约束的编排，结合并行波次、仅反例审计、硬性答案隔离与条件性框架禁忌记忆，以及——针对开放猜想——配备并行跨家族双重审计的累积认证账本；（ii）停滞门控的德·博诺刺激操作。该开放研究协议部署于公开可用的前沿 Google Gemini、Anthropic Claude 和 OpenAI GPT 模型（截至2026年12月6日），并在来自 AlphaEvolve、FrontierMath、几何覆盖目录以及经典猜想的实例上进行了测试，产出了一个由28篇 Zenodo 预印本组成的精选存在性案例系列（13个已关闭问题，15个已证明子情形；中位活跃墙钟时间3.8小时；作……（原文摘要至此截断）

    arXiv:2612.17067v1 Announce Type: new  Abstract: Frontier LLMs can execute deep mathematical reasoning, yet routinely become trapped in familiar "idea basins." We present Consensus-Gated Lateral Prompting (CG-Lateral), a reproducible black-box multi-agent protocol separating two complementary layers: (i) verification-disciplined orchestration combining parallel waves, counterexample-only auditing, hard answer quarantine vs. conditional framing tabu memory, and--for open conjectures--a cumulative certified ledger with parallel cross-family dual auditing; and (ii) stall-gated de Bono Provocation Operations (PO). Deployed on publicly available frontier Google Gemini, Anthropic Claude, and OpenAI GPT models (as of Dec. 6, 2026) across instances from AlphaEvolve, FrontierMath, geometric covering catalogues, and classical conjectures, the open-research protocol yielded a curated existence case series of 28 Zenodo preprints (13 closed, 15 proved subcases; median active wall-clock 3.8 h; autho
    
[^36]: IQP 电路玻恩机的精确二次函数提升方法

    Exact Quadratic Functional Boosting for IQP Circuit Born Machines

    [https://arxiv.org/abs/2612.17060](https://arxiv.org/abs/2612.17060)

    该论文利用平方 MMD 在分布空间中精确二次的性质，推导出具有封闭形式的对偶 MMD 损失，克服了 Frank-Wolfe 提升的退化问题，从而实现对浅层 IQP 电路玻恩机集成的高效训练。

    

    瞬时量子多项式时间（IQP）电路可以先在经典计算机上训练，然后在量子硬件上进行采样，同时某些 IQP 电路族被猜测在经典计算下是难以采样的。因此，具有硬件原生连通性的浅层 IQP 电路是适用于近期量子处理器的实用量子电路玻恩机（QCBM），尽管单个浅层电路往往难以建模复杂的分布。由多个浅层电路组成的集成可以在不增加电路深度的情况下提升表达能力，但对于平方最大均值差异（MMD）目标，一阶 Frank-Wolfe 提升方法是退化的，因为其线性最小化预言机（oracle）会被点质量分布所满足。在此工作中，我们证明了在给定混合权重的情况下，残差目标函数具有封闭形式，原因在于平方 MMD 在分布空间中恰好是二次的。由此得到的对偶 MMD 损失平衡了对数据的吸引力、对当前集成分布的排斥力以及惩罚点质量分布的自身能量项……

    arXiv:2612.17060v1 Announce Type: cross  Abstract: Instantaneous quantum polynomial-time (IQP) circuits can be trained classically and then sampled on quantum hardware, while certain families are conjectured to be classically hard to sample. Shallow IQP circuits with hardware-native connectivity are therefore practical quantum circuit Born machines (QCBMs) for near-term processors, although a single shallow circuit often fails to model complex distributions. Ensembles of shallow circuits add expressivity without adding depth, but first-order Frank-Wolfe boosting is degenerate for the squared maximum mean discrepancy (MMD), since its linear minimization oracle is solved by a point mass. Here we show that the residual objective for a prescribed mixing weight has a closed form, because the squared MMD is exactly quadratic in distribution space. The resulting dual-MMD loss balances attraction to the data, repulsion from the current ensemble and a self-energy term that penalizes point-mass 
    
[^37]: 蒸馏之前先诊断：无需训练的少步世界-动作模型

    Diagnose Before You Distill: Few-Step World-Action Models Without Training

    [https://arxiv.org/abs/2612.17052](https://arxiv.org/abs/2612.17052)

    该论文通过诊断少步世界-动作模型蒸馏中的三种失败机制，提出无需训练的修正方法，在不增加网络评估的情况下恢复多达96%的性能损失，使LingBot-VA以10.3倍推理加速实现88.6%的任务成功率。

    

    世界-动作模型通过迭代去噪来预测未来观测并生成机器人动作。蒸馏可以加速推理，但在减少步数时损失的性能中，有多少可以在不进行额外训练的情况下恢复？在RoboTwin 2.0上的四个世界-动作模型中，每个去噪器两步时平均任务成功率最多降低2.9个百分点。在LIBERO上，即使是单步配置也最多只损失1.4个百分点，而在RoboTwin上单步时会出现更大的性能损失。通过控制实验，我们在LingBot-VA和Fast-WAM中识别出三种失败机制：视频到动作的条件化不匹配、单步分类器自由引导过度、以及纯噪声端点处的速度校准失准。无需训练的修正方法在不增加额外网络评估的情况下恢复了多达96%的损失性能。修正后的LingBot-VA在随机化场景中实现了88.6%的任务成功率，推理速度相比其发布版本提升10.3倍。

    arXiv:2612.17052v1 Announce Type: cross  Abstract: World-action models (WAMs) use iterative denoising to predict future observations and generate robot actions. Distillation accelerates inference, but how much of the performance lost under step reduction can be recovered without additional training? Across four WAMs on RoboTwin 2.0, two steps per denoiser reduce average task success by at most 2.9 percentage points. On LIBERO, even single-step configurations lose at most 1.4 points. Larger losses emerge at one step on RoboTwin. Through controlled experiments, we identify three failure mechanisms in LingBot-VA and Fast-WAM: video-to-action conditioning mismatch, excessive single-step classifier-free guidance, and velocity miscalibration at the pure-noise endpoint. Training-free corrections recover up to 96% of the lost performance without additional network evaluations. Corrected LingBot-VA achieves 88.6% task success in randomized scenes with a 10.3x inference speedup over its released
    
[^38]: 基于证据的非处方药识别：紧凑模型与大语言模型的比较

    Evidence-Grounded OTC Medication Identification with Compact Models and a Large Language Model

    [https://arxiv.org/abs/2612.17051](https://arxiv.org/abs/2612.17051)

    该研究构建了基于官方药品数据的证据型基准，比较紧凑模型与大语言模型在非处方药识别中的表现，发现Gemma准确率最高（84.35%），而配备确定性验证的紧凑模型能够正确拒答证据不足的模糊请求，兼顾了准确性与可靠性。

    

    一个非处方药名称可能指代多种有效成分不同的产品，因此识别正确的制剂既需要匹配产品细节，也需要判断现有证据是否充分。本研究比较了XGBoost、一个拥有881,513个可训练参数的混合Set Transformer、未经微调的Gemma 4 31B模型，以及一个确定性的FDA和RxNorm解析器。研究基于官方药品目录和标签构建了一个有据可依的基准数据集，比较使用了涵盖153个药物家族组的230个选定验证案例。联合准确率方面，XGBoost为79.57%，Set Transformer流程为83.91%，Gemma为84.35%。Gemma在成分和剂型识别方面明显更优。经过确定性验证后，紧凑系统在全部22个指定的模糊请求上均正确地选择拒答，但也存在不必要的拒答情况。验证提升了混合模型……（摘要原文在此处截断）

    arXiv:2612.17051v1 Announce Type: cross  Abstract: An over the counter medicine name may refer to several products with different active ingredients. Identifying the correct formulation therefore requires both matching product details and recognizing when the available evidence is insufficient. This study compares XGBoost, a hybrid Set Transformer with 881,513 trainable parameters, an untuned Gemma 4 31B model, and a deterministic FDA and RxNorm resolver. A source grounded benchmark was constructed from official drug listings and labels. The comparison uses 230 selected validation cases across 153 medication family groups. Joint accuracy was 79.57% for XGBoost, 83.91% for the Set Transformer pipeline, and 84.35% for Gemma. Gemma was substantially better at ingredient and formulation identification. The compact systems correctly abstained on all 22 designated ambiguous requests after deterministic verification, but also withheld answers unnecessarily. Verification increased the hybrid p
    
[^39]: 一种用于验证外部攻击面可利用性的自主AI智能体

    An Autonomous AI Agent for Validating External Attack-Surface Exploitability

    [https://arxiv.org/abs/2612.17044](https://arxiv.org/abs/2612.17044)

    该论文提出一种自主AI智能体服务，通过固定的七阶段无人干预流水线，仅依赖模型对Metasploit、Exploit-DB等策展漏洞库进行选择与参数化（模型自身不生成攻击代码），从扫描直接推进到经验证的立足点，以真实shell、会话或数据泄露作为唯一成功标准并实现零误报，从而准确验证组织外部攻击面的真实可利用性。

    

    确定一个组织暴露在外的服务中，哪些可以被未经身份验证的攻击者真正转化为立足点，是一个防御性问题，而漏洞扫描器对此的回答能力很差：处于CVE影响范围内的版本，在实际部署的构建版本上往往并不可利用。我们提出了一种自主的、基于检索的服务，可直接验证外部可利用性。给定单个授权目标地址，一个固定的七阶段流水线在完全无人参与的情况下，将目标从扫描推进到经验证的立足点；语言模型仅负责判断性决策——从Metasploit、Exploit-DB和公开概念验证代码中选择并参数化经策划的漏洞利用程序，同时没有任何模型生成的代码会触达目标（仅有一个经过审计的例外）。只有在获得真实的shell、会话或数据泄露时才判定为成功，并经人工验证实现零误报。该服务在固定实验室基线上成功实现了25个范围内漏洞利用中的17个，在公开实验环境中实现了14个中的12个；在受污染…

    arXiv:2612.17044v1 Announce Type: cross  Abstract: Knowing which of an organisations exposed services an unauthenticated attacker could actually turn into a foothold is a defensive question that vulnerability scanners answer poorly: a version within a CVEs range is often not exploitable on the build in front of it. We present an autonomous, retrieval-grounded service that validates external exploitability directly. Given a single authorized target address, a fixed seven-stage pipeline drives the target from scan to a verified foothold with no human in the loop; the language model only judges selecting and parametrising curated exploits from Metasploit, Exploit-DB, and public proofof-concept code while no model-authored code reaches the target, save one audited exception. Success is credited only on a real shell, session, or disclosure, hand-verified at zero false positives. The service lands 17 of 25 in-scope exploits on fixed lab baselines and 12 of 14 on published rooms; on a contami
    
[^40]: RSIGames-PlayBench：版本化的实时游戏评测数据、分数重算与证据边界

    RSIGames-PlayBench: Versioned Real-Time Game Evaluation Data, Score Recalculation, and Evidence Boundaries

    [https://arxiv.org/abs/2612.17023](https://arxiv.org/abs/2612.17023)

    本文发布版本化、完全可追溯的实时游戏智能体开放评测数据集RSIGames-PlayBench，通过精确重算全部对局分数并匹配SHA-256承诺验证数据可信性，并量化了“学习者即教练”自我学习的证据边界——整体调和分数提升39.8%，但以学习器为单位时95%区间[0.68, 7.12]表明改进证据仍然有限。

    

    arXiv:2612.17023v1 公告类型：新 摘要：针对游戏智能体的基准测试越来越多地追问模型能否从自身的对局中学习。回答这一问题需要这样的数据：其中每一个数字都能追溯到具体的对局、版本和角色。我们提出 RSIGames-PlayBench，一个面向实时游戏智能体的开放数据发布，并利用一个完全公开的批次来考察此类数据能在多大程度上支撑关于自我学习的论断。在其“学习者即教练”协议中，在《超级马力欧兄弟》的三个关卡上，九个学习器模型先进行基线对局，随后通过修改规则来指导一个共享的执行器，并将这些规则冻结，由执行器在相同起点进行重测。我们精确重算了全部324次对局的分数，验证了一个120次对局的历史批次和一个531次尝试的短任务存档，并匹配了三个SHA-256承诺。冻结重测在81个匹配起点中的63个上优于基线，平均调和分数从9.88升至13.81（+39.8%）。然而，若以学习器为单位，95%区间为[0.68, 7.12]，且……（原文摘要在此处截断）

    arXiv:2612.17023v1 Announce Type: new  Abstract: Benchmarks for game-playing agents increasingly ask whether a model can learn from its own play. Answering it requires data in which every number can be traced to an episode, a version, and a role. We present RSIGames-PlayBench, an open data release for real-time game agents, and use one fully public batch to examine how far such data support claims about self-learning. In its Learner-as-Coach protocol on three Super Mario Bros. stages, nine learner models play a baseline, coach a shared executor by revising rules, and freeze those rules for a retest by the executor at the same starts. We recompute all 324 episode scores exactly, verify a 120-episode historical batch and a 531-attempt short-task archive, and match three SHA-256 commitments. Frozen retests beat the baseline at 63 of 81 matched starts, and the mean harmonic score rises from 9.88 to 13.81 (+39.8%). With learners as the unit, however, the 95% interval is [0.68, 7.12] and the
    
[^41]: RSIGames-Play：面向跨局游戏学习、执行契约与可复现性边界的回执锚定框架

    RSIGames-Play: A Receipt-Grounded Framework for Cross-Episode Game Learning, Execution Contracts, and Reproducibility Boundaries

    [https://arxiv.org/abs/2612.17004](https://arxiv.org/abs/2612.17004)

    该论文提出开源框架 RSIGames-Play，通过双函数适配器连接游戏、以游戏回执锚定每个动作声明，并仅依据回执支撑的配对证据进行跨局规则学习，从而防止语言模型游戏智能体因错误归因动作结果而污染后续学习。

    

    玩实时游戏的语言模型智能体可能犯两类错误：它可能选择了一个糟糕的动作，或者它可能认为某个动作已经发生，而游戏实际上执行了其他操作。跨局学习会加剧第二类错误，因为从被错误归因的结果中提炼出的规则会将这一错误带入后续每一局游戏中。我们提出了 RSIGames-Play，这是一个开源框架，它通过双函数适配器连接游戏，将每个动作声明锚定在来自游戏的回执上，并仅从有回执支撑的配对证据中进行跨局规则学习。其回执锚定执行（RGE）契约为每个快照打上会话、修订版本和过期时间的标记，在执行边界处重新检查每个意图，在派发之前将其持久化，只有在收到匹配的终止回执时才释放结果，并将模糊的结果保持为未知状态。其学习接口只有在提案引用了已完成的回执并预先声明了……（摘要在此处被截断）

    arXiv:2612.17004v1 Announce Type: new  Abstract: A language-model agent that plays a real-time game can make two kinds of mistakes. It can choose a bad action, or it can believe that an action happened when the game actually did something else. Cross-episode learning makes the second kind worse, because a rule distilled from misattributed outcomes carries the error into every later episode. We present RSIGames-Play, an open-source framework that connects games through two-function adapters, grounds every action claim in a receipt from the game, and learns rules across episodes only from receipt-backed, paired evidence. Its receipt-grounded execution (RGE) contract stamps each snapshot with a session, a revision, and an expiry, re-checks each intent at the execution boundary, persists it before dispatch, releases it only on a matching terminal receipt, and keeps ambiguous outcomes as unknown. A learning interface accepts a proposal only if it cites completed receipts and pre-declares a 
    
[^42]: 基于吸收原子分解的目标条件后继测度估计

    Goal-Conditioned Successor-Measure Estimation via Absorbing-Atom Factorization

    [https://arxiv.org/abs/2612.16991](https://arxiv.org/abs/2612.16991)

    提出吸收原子分解（AAF）方法，通过将目标原子质量与吸收前测度分开估计并引入生存校正目标，在保持后继测度精确性的同时有效抑制高折扣因子下的长程自举误差传播。

    

    目标条件后继测度表示用于长时程目标达成的折扣未来访问分布。在目标吸收的条件下，它们可分解为目标处的原子分量与吸收前分量。然而，单一的生成式估计器无法完全反映这一结构，因为同一个模型必须同时表示目标原子质量和吸收前分布。我们提出吸收原子分解（Absorbing-Atom Factorization, AAF），它分别估计标量的目标原子质量，并通过生存校正目标来学习归一化的吸收前测度。当目标带有可观的折扣质量时，该校正能够衰减长程自举误差的传播，同时精确保持所要求的后继测度。受控诊断实验将不准确的隐式目标原子质量估计识别为高折扣误差的主要来源，并表明AAF同时也改善了吸收前分量。评估在……（原文摘要在此处截断）

    arXiv:2612.16991v1 Announce Type: cross  Abstract: Goal-conditioned successor measures represent discounted future visitation for long-horizon goal-reaching. Under goal absorption, they decompose into an atomic component at the goal and a pre-absorption component. A single generative estimator, however, does not fully reflect this structure, since one model must jointly represent the goal-atom mass and the pre-absorption distribution. We propose Absorbing-Atom Factorization (AAF), which separately estimates the scalar goal-atom mass and learns the normalized pre-absorption measure with a survival-corrected target. This correction can attenuate long-range bootstrap error propagation when the goal carries appreciable discounted mass while exactly preserving the requested successor measure. Controlled diagnostics identify inaccurate implicit goal-atom mass estimation as a major source of high-discount error and show that AAF also improves the pre-absorption component. Evaluations under le
    
[^43]: 基于强化学习的量子电路内存感知等价性检查

    Reinforcement Learning for Memory-Aware Equivalence Checking of Quantum Circuits

    [https://arxiv.org/abs/2612.16973](https://arxiv.org/abs/2612.16973)

    本文提出了一种基于强化学习的通用门选择框架，用于改进量子电路等价性检查中的门传播策略，克服传统贪心启发式选择次优导致的表示爆炸问题，同时实现内存感知。

    

    等价性检查是量子计算工具链中的一个关键组件，用于确保编译和优化变换能够保持量子电路的功能。尽管这些变换可能会大幅修改电路结构，但所实现的酉操作必须保持不变。一种最先进的等价性检查方法使用决策图将两个电路的门传播到一个中心的恒等表示中。虽然这种方法受益于可能紧凑的中间表示，但其性能高度依赖于传播过程中门的选择。该方法基于简单的贪心启发式来选择门，这可能是次优的，并最终导致表示爆炸。此外，为了避免组合爆炸，选择被限制为一次只能在两个门之间进行选择。在这项工作中，我们提出了一个通用的门选择框架

    arXiv:2612.16973v1 Announce Type: new  Abstract: Equivalence checking is a critical component of quantum computing toolchains, ensuring that compilation and optimization transformations preserve the functionality of quantum circuits. Although such transformations may substantially modify the circuit structure, the implemented unitary operation must remain unchanged. A state-of-the-art approach to equivalence checking propagates gates from two circuits toward a central identity representation using decision diagrams. While benefiting from potentially compact intermediate representations, the performance is highly dependent on the selection of the gates during the propagation. That approach selects the gates based on simple greedy heuristics, which may be suboptimal and eventually lead to representation blow-up. Moreover, to avoid combinatorial explosion, the choice is limited to the selection between only two gates at a time.   In this work, we propose a general gate-selection framework
    
[^44]: 面向数据稀缺的撒哈拉以南非洲地区产季前作物产量预测的时间序列基础模型

    Time-Series Foundation Models for Pre-Season Yield Forecasting in Data-Sparse Sub-Saharan Africa

    [https://arxiv.org/abs/2612.16959](https://arxiv.org/abs/2612.16959)

    该论文首次对时间序列基础模型在撒哈拉以南非洲15个国家数据稀疏、噪声大的作物产量数据上进行了无泄漏的零样本评估，发现三个TSFM系列在所有作物上均优于各类时间序列基线，且只需在CPU上运行冻结的预训练模型即可使用，为饥荒预警提供了一种低成本、无需建模专业知识的预测方案。

    

    对收成歉收的早期预警是预防饥荒的核心，但撒哈拉以南非洲粮食安全监测所依赖的官方次国家级产量估计数据短暂、不规律且充满噪声，而最需要预测结果的机构却最缺乏构建预测模型的能力。时间序列基础模型（TSFMs）有望在无需模型拟合的情况下实现预测：只需在CPU上运行一个冻结的预训练检查点。据我们所知，我们首次在此类数据上对TSFMs进行了零样本评估：使用来自15个国家的1,104个玉米、高粱和小米产量序列（HarvestStat-Africa），在无数据泄漏的滚动起点评估协议下（4,152次单步预测，2019-2024年），将来自四个系列的十个检查点与局部、全局、表格和气候学基线进行比较。三个TSFM系列在每种作物上的典型误差均优于所有时间序列基线（相对MAE为0.658-0.664，对比0.679），这一2-3%的优势更具提示性而非决定性……（原文摘要在此处被截断）

    arXiv:2612.16959v1 Announce Type: new  Abstract: Early warning of harvest failure is central to famine prevention, but the official subnational yield estimates that anchor food-security monitoring in Sub-Saharan Africa are short, irregular, and noisy, and the agencies that most need forecasts can least afford to build them. Time-series foundation models (TSFMs) promise forecasting without model fitting: a frozen pretrained checkpoint, run on a CPU. We present, to our knowledge, the first zero-shot evaluation of TSFMs on such data: 1,104 maize, sorghum, and millet yield series from 15 countries (HarvestStat-Africa), under a leakage-free rolling-origin protocol (4,152 one-step forecasts, 2019-2024) comparing ten checkpoints from four families against local, global, tabular, and climatological baselines. Three TSFM families lead every time-series baseline on typical error for every crop (relative MAE 0.658-0.664 vs. 0.679), a 2-3% margin that is suggestive rather than decisive and does no
    
[^45]: 可靠性必须是智能体网络的协议级要求

    Reliability Must Be A Protocol-Level Requirement of the Agentic Web

    [https://arxiv.org/abs/2612.16953](https://arxiv.org/abs/2612.16953)

    该论文指出可靠性必须成为智能体网络的协议级要求，并提出了基于持久上下文句柄、结构化错误信号和确定性任务边界三个原语的智能体契约协议（ACP），以防止智能体在收到通过传输层验证但语义损坏的工具响应后做出虚假承诺。

    

    可靠性是智能体网络的核心需求，但目前尚未得到满足。智能体网络是由大语言模型驱动的智能体通过MCP和A2A等标准化API进行协调的新兴生态系统。当前主流的智能体通信协议采用无状态的请求-响应交互模型，无法防止“虚假承诺”现象：即智能体在接收到语义上已损坏、但完整通过了传输层验证的工具响应后，仍然自信地提交错误答案。由于这种语义损坏对协议本身是不可见的，因此输出验证必须独立于模型智能来进行。为了探究会话层设计能否弥补这一缺口，我们实现了智能体契约协议（Agent Contract Protocol, ACP），这是一个基于三个原语构建的概念验证协议：持久上下文句柄、结构化错误信号和确定性任务边界。我们在四个已发表的基准测试上对ACP与MCP进行了评估：APPS（代码生成）、InterCode-S……

    arXiv:2612.16953v1 Announce Type: new  Abstract: Reliability is a core but currently unsatisfied requirement of the Agentic Web, the emerging ecosystem of LLM-powered agents coordinating via standardized APIs such as MCP and A2A. Prevailing agent communication protocols adopt stateless, request-response interaction models that cannot prevent false commitments: cases where an agent confidently commits an incorrect answer after receiving a semantically corrupted tool response that passes transport-layer validation intact. Because such corruption is invisible to the protocol, output verification is required independently of model intelligence. To examine whether a session-layer design can address this gap, we implement the Agent Contract Protocol (ACP), a proof-of-concept protocol built on three primitives: persistent context handles, structured error signaling, and deterministic task bounds. We evaluate ACP against MCP across four published benchmarks: APPS (code generation), InterCode-S
    
[^46]: HIAC：面向格点到站点天气预报的历史新息感知校正方法

    HIAC: Historical Innovation-Aware Correction for Grid-to-Station Weather Forecasting

    [https://arxiv.org/abs/2612.16952](https://arxiv.org/abs/2612.16952)

    该论文提出显式背景校正框架HIAC，通过低秩傅里叶神经算子、方向性邻域差分与历史新息驱动的残差校正，解决格点到站点天气预报中的动态空间关系失配与站点-格点尺度失配两大难题。

    

    准确的站点级天气预报能够支撑可再生能源功率预测和与天气相关的灾害预警。天气基础模型可以提供区域格点化预报，但在站点适配中面临两类失配问题：固定的站点邻域无法充分捕捉依赖天气状况的非局域关系，造成动态空间关系失配；同时有限的格点分辨率限制了局地细节的表达，造成站点-格点尺度失配。我们提出HIAC，一个将区域编码与历史新息驱动的残差校正相结合的显式背景校正框架。其中，低秩傅里叶神经算子用于捕捉非局域关系，方向性邻域差分与无约束卷积用于编码局地变化。天气上下文信息以及这些特征的相对强弱和差异引导它们自适应地融合为站点背景估计。历史观测揭示了局地变化……（摘要在此处被截断）

    arXiv:2612.16952v1 Announce Type: new  Abstract: Accurate station-level weather forecasting supports renewable energy power forecasting and weather-related disaster warnings. Weather foundation models provide regional gridded forecasts, but station adaptation faces two mismatches: fixed station neighborhoods inadequately capture weather-dependent nonlocal relationships, creating dynamic spatial-relation mismatch, while finite grid resolution limits local detail, creating station-grid scale mismatch. We propose HIAC, an explicit background-correction framework integrating regional encoding with historical innovation-driven residual correction. A low-rank Fourier neural operator captures nonlocal relationships, while directional neighborhood differencing and unconstrained convolutions encode local variations. Weather context and the relative strengths and differences of these features guide their adaptive fusion into station background estimates. Historical observations reveal local vari
    
[^47]: 归一化高斯注意力的混沌传播：非紧分布与联合极限

    Propagation of chaos for normalized Gaussian attention: noncompact laws and joint limits

    [https://arxiv.org/abs/2612.16942](https://arxiv.org/abs/2612.16942)

    该论文首次在非紧初始分布（仅要求有限一阶矩）下建立了归一化高斯注意力模型的全局适定性与定量混沌传播，并在粒子数、逆温度与时间联合增长的极限下给出了收敛率，对紧支撑、高斯、正交乘积及高斯混合等分布给出了更优的逆温度适用范围。

    

    我们研究离散时间和连续时间下 R^d 上归一化高斯注意力的混沌传播现象。对于具有有限一阶矩的初始分布，我们证明了全局适定性、定量的 Wasserstein 稳定性以及固定带宽下的混沌传播。对于具有有界一阶矩的分布，我们在截断 Wasserstein 距离下给出了尖锐的经验逼近界。我们在粒子数、逆温度与时间可以同时增长的联合极限下获得了定量的混沌传播结果。允许的逆温度范围依赖于初始分布，并且对于紧支撑分布与高斯分布、某些正交乘积分布以及高斯混合分布，该范围得到改进。相关结果包括：固定带宽下紧支撑分布的一致时间收敛性，以及正维数球面上均匀分布乘积在对数级逆温度下的一致时间收敛性。对于高斯分布，我们在多项式增长的时间区间上获得了收敛性……（摘要原文在此处被截断）

    arXiv:2612.16942v1 Announce Type: cross  Abstract: We study propagation of chaos for normalized Gaussian attention on R^d in discrete and continuous time. For initial laws with finite first moment, we prove global well-posedness, quantitative Wasserstein stability, and fixed-bandwidth propagation of chaos. We give sharp empirical approximation bounds in truncated Wasserstein distances for laws with bounded first moment.   We obtain quantitative propagation of chaos in joint limits where particle number, inverse temperature, and time may grow. Admissible inverse-temperature ranges depend on the initial law and improve for compactly supported and Gaussian laws, certain orthogonal products, and Gaussian mixtures. Results include uniform-in-time convergence for compactly supported laws at fixed bandwidth and for products of uniform laws on positive-dimensional spheres at logarithmic inverse temperatures. For Gaussian laws, we obtain convergence on polynomially growing time intervals and un
    
[^48]: 探究辅助信息在基于扩散模型的视频帧重建中的应用

    Investigating the Usage of Auxiliary Information for Video Frame Reconstruction with Diffusion Models

    [https://arxiv.org/abs/2612.16924](https://arxiv.org/abs/2612.16924)

    该研究提出在不进行任何训练的情况下，利用独立于摄像头的辅助位置信息（如GPS/AIS）对预训练扩散模型Wan-Move进行条件化，仅凭最后一个观测帧重建视频缺失帧，物体定位精度显著优于FILM插值方法。

    

    监控视频可能会丢失连续的帧，而被观测物体的位置信息仍可从独立于摄像头的其他来源获得，例如GPS标签或船舶自动识别系统（AIS）。本研究探讨这种辅助位置信息能否仅凭最后一个观测帧来指导缺失帧的重建。逐帧的物体位置（本文中由数据集标注框的中心表示）在无需任何训练的情况下对预训练的轨迹控制图生视频模型Wan-Move进行条件化。在长颈鹿航拍视频（MMLA）和岸边摄像头拍摄的船只视频（SMD）上，实验设置在MMLA上选定并原封不动地迁移使用，80个重建帧中运动物体与其真实位置的偏差分别为5.6±1.0像素和9.0±1.8像素，而同样能够观测到间隙后一帧的FILM插值方法的偏差则为14.2像素和10.3像素。FILM在外观质量上仍然更优，且在探索性……

    arXiv:2612.16924v1 Announce Type: cross  Abstract: Monitoring video may lose consecutive frames, while the positions of the observed objects remain available from sources independent of the camera, such as GPS tags or the Automatic Identification System (AIS). This work investigates whether such auxiliary positions can guide the reconstruction of missing frames from the last observed frame alone. Per-frame object positions, represented here by the centres of dataset box annotations, condition the pretrained trajectory-controlled image-to-video model Wan-Move without training. On aerial footage of giraffes (MMLA) and shore-camera footage of vessels (SMD), with settings selected on MMLA and transferred unchanged, the 80 reconstructed frames place moving objects $5.6 \pm 1.0$ px and $9.0 \pm 1.8$ px from their true positions, compared with 14.2 px and 10.3 px for FILM interpolation, which also observes the frame after the gap. FILM remains superior in appearance, and in exploratory chaine
    
[^49]: StackEvolve：利用编码智能体实现AI系统的自主优化

    StackEvolve: Autonomous Optimization of AI Systems with Coding Agents

    [https://arxiv.org/abs/2612.16914](https://arxiv.org/abs/2612.16914)

    提出了StackEvolve——一个验证优先、目标无关的自主优化框架，让编码智能体在隔离环境中异步协作优化分布式AI系统，并通过静态检查、AB/BA基准测试、证据审查与整步回滚四道门控确保优化安全可靠，已无需修改地部署于verl、Slime和vLLM三个8-GPU系统。

    

    对实时分布式AI系统进行端到端优化远比合成独立内核困难得多：共享基础设施会漂移、单次运行的基准测试噪声大、更快的补丁可能悄然违反数值或服务契约。我们提出StackEvolve，一个与目标无关、验证优先的框架，利用编码智能体对AI系统进行自主优化。并行智能体通过文件范围的声明租约、子系统地图、有界微探针以及基于性能剖析的引导，在隔离的工作树之间异步协调；同时，一个冻结的四道门控核心通过静态检查、同节点交错的AB/BA基准测试（结合小样本序贯门控）、仅基于证据的审查以及整步回滚来控制成果接受——并将封存的裁决与失败信息仅作为只读上下文返回，使后续搜索能够持续累积增益。该框架无需任何修改即部署在三个8-GPU堆栈上——用于26.2万次编码智能体强化学习训练的verl和Slime，以及用于多GPU……（摘要至此截断）

    arXiv:2612.16914v1 Announce Type: new  Abstract: Optimizing live distributed AI systems end to end is substantially harder than synthesizing standalone kernels: shared infrastructure drifts, single-run benchmarks are noisy, and faster patches can silently violate numerical or service contracts. We present StackEvolve, a target-agnostic, verification-first framework for autonomous optimization of AI systems with coding agents. Parallel agents coordinate asynchronously across isolated worktrees via file-scoped claim leases, subsystem maps, bounded microprobes, and profile-guided steering, while a frozen four-gate core controls acceptance through static checks, same-node interleaved AB/BA benchmarking with small-sample sequential gating, evidence-only review, and whole-step rollback--returning sealed verdicts and failures solely as read-only context to compound subsequent search. Deployed unchanged across three 8-GPU stacks--verl and Slime for 262k coding-agent RL, and vLLM for multi-GPU 
    
[^50]: CodeScaff：从智能体编写的程序到零样本移动双臂视觉运动策略

    CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies

    [https://arxiv.org/abs/2612.16912](https://arxiv.org/abs/2612.16912)

    CodeScaff框架将智能体编写的程序作为强化学习的临时脚手架，通过教师-学生学习将脆弱的程序转化为鲁棒的视觉运动策略，在模拟任务中成功率从21.9%提升至95.9%，并能零样本部署到真实移动双臂机器人上完成多种精细操作任务。

    

    编码智能体可以为机器人操作编写程序，但这些程序通常依赖于精确的物体位姿，并且在抓取滑脱或物体意外移动时难以恢复。我们提出了CodeScaff，这是一个将智能体编写的程序作为强化学习临时脚手架的框架。教师策略从成功程序执行的中间状态开始，仅当评论家预测的回报高于教师自身动作的回报时才模仿程序动作。随后，我们在学生策略会访问的状态下，利用教师示范和纠正动作来训练视觉运动学生策略。在物理随机化条件下的十项模拟任务中，学习得到的教师策略平均成功率达95.9%，而原始程序仅为21.9%。我们在无需进一步训练的情况下将学生策略部署到移动双臂机器人上。机器人完成了拔出插销、挂上圆环、插入销钉和翻转板条箱等任务，还能搬运长杆等操作。

    arXiv:2612.16912v1 Announce Type: cross  Abstract: Coding agents can write programs for robotic manipulation, but these programs often rely on precise object poses and struggle to recover when a grasp slips or an object moves unexpectedly. We present CodeScaff, a framework that uses agent-written programs as temporary scaffolds for reinforcement learning. A teacher starts from intermediate states of successful program executions. It imitates a program action only when the critic predicts a higher return than for the teacher's own action. We then train a visuomotor student on teacher demonstrations and corrective actions at states the student visits. Across ten simulated tasks under physical randomization, the learned teachers achieve a mean success rate of 95.9%, compared with 21.9% for the original programs. We deploy the students on a mobile bimanual robot without further training. The robot extracts a pin, hangs a ring, inserts a peg, and flips a crate. It also carries a bar with bo
    
[^51]: EEG基础模型里究竟有多少EEG？一个衡量预训练所学内容的第一性原理指标

    How much EEG is in an EEG foundation model? A first-principles measure of what pretraining learns

    [https://arxiv.org/abs/2612.16910](https://arxiv.org/abs/2612.16910)

    该论文提出首个基于第一性原理的EEG预训练质量衡量指标η——一个在冻结编码器上用真实EEG计算的ABX可辨别性指数，它无偏、抗噪且对相似变换不变，能直接量化预训练真正学到的临床相关EEG信息量，并据此对15个开源基础模型进行了评分与验证。

    

    预训练造就了EEG基础模型，然而目前没有任何方法能够衡量它到底学到了什么。代理损失只能说明模型填补被遮蔽信号的能力，而基准测试则把编码器与微调、任务头和数据集捆绑在一起评分，且各基准的结果互不一致。我们定义了η——一个在冻结的预训练编码器上、使用真实EEG计算的ABX可辨别性指数。具体做法是：将同一患者同一状态下的两个独立窗口与第三个窗口进行比较，后者中某一临床含义以自然单位被改变了已知量，例如背景状态、处于其自然信噪比的发作间期癫痫样放电，或放电的位置。我们证明：对该变化视而不见的映射其η为零，η是无偏的、对相似变换保持不变，且会被噪声驱动至零。每个模型都有一个随机初始化的孪生模型，用于分离出预训练所真正带来的增益。在冻结规范下，我们对15个开源基础模型进行了评分，并在留出的患者数据上检验了预先注册的预测。

    arXiv:2612.16910v1 Announce Type: new  Abstract: Pretraining is what makes an EEG foundation model, yet nothing measures what it learns. Pretext losses say how well a model fills in masked signal. Benchmarks score the encoder together with fine-tuning, heads and datasets, and disagree. We define $\eta$, an ABX discriminability index computed on the frozen pretrained encoder with real EEG. Two independent windows of one patient in one state are compared with a third in which one clinical meaning is changed by a known amount in natural units: the background state, an interictal epileptiform discharge at its natural signal-to-noise ratio, or the discharge's location. We prove that $\eta$ is zero for maps blind to the change, unbiased, invariant to similarity transforms and driven to zero by noise. A random-initialisation twin of each model isolates what pretraining added. Under a frozen specification we scored 15 open foundation models and tested pre-registered predictions in held-out pat
    
[^52]: 通过序列对齐最大化改进跨分词器知识蒸馏

    Improved Cross Tokenizer Distillation via Sequence Alignment Maximization

    [https://arxiv.org/abs/2612.16905](https://arxiv.org/abs/2612.16905)

    该论文提出基于“暴露闭包性”的词表缩减方法，通过在缩减空间中搜索高对齐词表将师生模型间的序列对齐度提升57个百分点，从而显著改进跨分词器知识蒸馏的效果。

    

    强大的开源大语言模型如今已广泛可得，这催生了对高效、可扩展的跨分词器知识蒸馏（CTKD）的需求。然而，跨分词器蒸馏的有效性从根本上受限于教师模型与学生模型分词器之间的对齐程度。在这项工作中，我们开发了一种通过选择性缩减词表来提升模型间序列对齐的方法。其关键洞察是识别出“暴露闭包性”（exposure-closure），这是BPE分词器token删除集合的一种结构性质，可确保从原始分词器空间到缩减空间进行无需训练、高效且无损的概率迁移。对于给定的异构模型对，我们在暴露闭包缩减空间中搜索高对齐度的词表。我们的方法在Gemma4、Phi4和Qwen3.5模型上将成对序列对齐度提升了57个百分点。提升的序列对齐度进而增强了CTKD方法的有效性。（摘要在此处被截断）

    arXiv:2612.16905v1 Announce Type: new  Abstract: Strong open-source LLMs are now widely available, creating demand for efficient, scalable cross-tokenizer knowledge distillation (CTKD). However, the effectiveness of cross-tokenizer distillation is fundamentally bottlenecked by alignment between teacher and student tokenizers. In this work, we develop a method to improve sequence alignment between models by selectively reducing their vocabularies. The key insight is identifying exposure-closure, a structural property of the token deletion set of BPE tokenizers that ensures training-free, efficient and lossless probability transfer from the original tokenizer space to the reduced space. For a given heterogeneous model pair, we search for high-alignment vocabularies in the exposure-closed reduction space. Our method improves pairwise sequence alignment by 57 percentage points on Gemma4, Phi4 and Qwen3.5 models. Improved sequence alignment boosts the effectiveness of CTKD methods. On Gemma
    
[^53]: 强凸集合上线性预言机优化的最优 $T^{-4}$ 速率

    The Optimal $T^{-4}$ Rate for Linear-Oracle Optimization over Strongly Convex Sets

    [https://arxiv.org/abs/2612.16902](https://arxiv.org/abs/2612.16902)

    本文首次在固定曲率与直径（固定几何）的强凸集合上证明了线性预言机优化的最优 $T^{-4}$ 收敛速率，解决了固定几何条件下最优速率这一长期悬而未决的问题。

    

    即使在 $\mathbb{R}^2$ 中 $\ell_2$ 球上的二次函数这一简单情形下，采用精确线搜索或短步长的 Frank-Wolfe 算法在 $T$ 次迭代后仍可能表现出 $\Omega(T^{-2})$ 的目标函数误差（Halbey 等，2026），这与 Garber 和 Hazan（2015）的短步长上界相匹配。对于允许查询任意线性方向的方法，Grimmer 和 Liu（2026）以及 Pokutta（2026）证明了阶为 $LD^2/T^2$ 的下界，其中 $D$ 是其困难集合的直径。这些集合必须随迭代时限而收缩：在固定集合曲率 $\alpha$ 时，其直径为 $\Theta(1/(\alpha T))$，这使得该界变为 $T^{-4}$ 量级。然而，对于任意给定的 $\alpha$ 和 $D$，这些构造仅在迭代时限 $T=O(1/(\alpha D))$ 内存在，且在 $T\to\infty$ 时无法给出任何速率，因此固定几何条件下的最优速率一直是一个未决问题。我们固定 $\alpha$ 和 $D$ 使其独立于 $T$（满足 $0<\alpha D<2$），并考虑 $L$-光滑且 $\mu$-强凸的目标函数。我们给出了一（原文在此处截断）

    arXiv:2612.16902v1 Announce Type: cross  Abstract: Frank-Wolfe with exact line search or short steps can exhibit an objective error of $\Omega(T^{-2})$ after $T$ iterations, even for a quadratic over the $\ell_2$-ball in $\mathbb{R}^2$ (Halbey et al., 2026), matching the short-step upper bound of Garber and Hazan (2015). For methods that may query arbitrary linear directions, Grimmer and Liu (2026) and Pokutta (2026) prove lower bounds of order $LD^2/T^2$, where $D$ is the diameter of their hard set. These sets must shrink with the horizon: at fixed set curvature $\alpha$ their diameter is $\Theta(1/(\alpha T))$, which turns the bound into order $T^{-4}$. For any prescribed $\alpha$ and $D$, however, these constructions exist only for horizons $T=O(1/(\alpha D))$ and give no rate as $T\to\infty$, so the optimal rate at fixed geometry was open. We fix $\alpha$ and $D$ independently of $T$, with $0<\alpha D<2$, and consider an $L$-smooth and $\mu$-strongly convex objective. We give a det
    
[^54]: 基于随机梯度下降的多维尺度分析

    Multidimensional Scaling by Stochastic Gradient Descent

    [https://arxiv.org/abs/2612.16898](https://arxiv.org/abs/2612.16898)

    该论文提出用随机梯度下降替代SMACOF进行MDS的stress最小化，并引入每轮仅执行线性次点对更新的预算化变体及其预算充足性预测器，在保持或提升嵌入质量的同时大幅加快运行速度。

    

    度量多维尺度分析（MDS）是最广泛使用的降维技术之一，然而标准实现仍然采用SMACOF来最小化stress（应力），SMACOF是一种全批量的主要化算法，其每次迭代的时间和内存开销随点数呈二次方增长。随机梯度下降（SGD）提供了一种自然的替代方案，可以降低运行时间并有助于避免糟糕的局部极小值，但目前尚无广泛使用的MDS实现利用了这一方法。我们首先针对向量数据的度量MDS开发了SGD的stress最小化方法，并证明其在嵌入质量上与SMACOF相当甚至更优，同时运行速度显著更快。由于对所有点对进行完整遍历的复杂度仍是二次方的，我们随后引入了一种预算化变体，该变体在每个epoch仅执行固定的、线性数量的点对更新，并附有一个在拟合阶段计算的预测器，用于判断该预算何时足以使stress接近完整遍历的水平。将预算用于所有……（摘要在此处截断）

    arXiv:2612.16898v1 Announce Type: new  Abstract: Metric multidimensional scaling (MDS) is among the most widely used dimensionality reduction techniques, yet standard implementations still minimize stress using SMACOF, a full-batch majorization algorithm whose per-iteration time and memory costs are quadratic in the number of points. Stochastic gradient descent (SGD) offers a natural alternative that can reduce runtime and help avoid poor local minima, but no widely used MDS implementation takes advantage of it. We first develop SGD stress minimization for metric MDS of vector data and show that it matches or improves on the embedding quality of SMACOF while running substantially faster. Because a full sweep over all pairs remains quadratic, we then introduce a budgeted variant that performs a fixed, linear number of pair updates per epoch, along with a predictor, computed at fit time, of when this budget suffices to keep stress close to that of a full sweep. Spending the budget on all
    
[^55]: 基于随机梯度下降的环面图绘制

    Toroidal Graph Drawing by Stochastic Gradient Descent

    [https://arxiv.org/abs/2612.16877](https://arxiv.org/abs/2612.16877)

    该论文提出了一个将图数据通过随机梯度下降进行多维标度映射到平坦环面的框架，通过参数化环面大小与剪切并同时优化布局和环面几何形状，在具有环面结构的图上取得了优于先前方法的绘制质量。

    

    图与网络嵌入算法通常假设二维空间作为绘图空间，但对其他曲面（如环面）的探索较少。先前的研究表明，诸如聚类识别等任务可能受益于在平坦环面上进行绘制，并以环绕可视化的形式呈现。在这项工作中，我们提出了一个将图数据进行多维标度映射到平坦环面的框架。我们利用高效的闭式距离计算，对环面的大小和剪切进行参数化，并通过随机梯度下降更新方案同时优化布局与环面几何形状。在真实数据和合成数据上的实验表明，对于具有环面结构的图，该方法在质量上优于先前的方法，案例研究也证明了其在真实世界数据上的实用性。

    arXiv:2612.16877v1 Announce Type: new  Abstract: Graph and network embedding algorithms generally assume 2D as the drawing space, but other surfaces such as the torus are less well explored. Prior work has indicated that tasks such as cluster identification may benefit from being drawn on the surface of a flat torus, depicted as a wrapped visualization. In this work, we present a framework for multidimensional scaling of graph data to the flat torus. We utilize an efficient closed-form distance computation, parameterize the torus size and shear, and optimize both the layout and torus geometry with a stochastic gradient descent update scheme. Experiments on real and synthetic data demonstrate improvements over prior approaches in quality for graphs with toroidal structure, and a case study demonstrates utility on real-world data.
    
[^56]: 面向安全集成感知与通信系统的学习型编码

    Learned Codes for Secure Integrated Sensing and Communications Systems

    [https://arxiv.org/abs/2612.16876](https://arxiv.org/abs/2612.16876)

    提出了一种基于学习的短块长窃听信道编码设计，通过加权损失函数联合优化安全ISAC系统中的通信可靠性、信息泄漏和距离感知性能。

    

    集成感知与通信（ISAC）系统使用共享波形同时进行通信和感知，这带来了保密性挑战，因为感知目标可能会窃听所传输的消息。我们提出了一种基于学习的短块长窃听信道编码设计，通过加权损失函数联合处理通信可靠性、信息泄漏以及对合法接收者和窃听者的单基地距离感知问题。我们考虑了瑞利块衰落信道以及经过校准的确定性传播模型；针对后者，我们推导了双目标时延估计的克拉美-罗下界（CRB），并刻画了该界与目标距离及所传输码字之间的依赖关系。数值评估通过块错误率、信息泄漏和时延估计界来表征所学习的编码器设计。所评估的场景主要由可靠性-保密性权衡主导，而即使对感知……

    arXiv:2612.16876v1 Announce Type: cross  Abstract: Integrated sensing and communications (ISAC) systems use shared waveforms for communication and sensing, creating a confidentiality challenge as a sensing target can overhear the transmitted message. We propose a learned short-blocklength wiretap code design that jointly addresses communication reliability, information leakage, and monostatic range sensing of both the legitimate receiver and an eavesdropper via a weighted loss function. We consider Rayleigh block fading and a calibrated deterministic propagation model, where for the latter we derive Cram\'er-Rao bounds (CRB) for two-target delay estimation and characterize their dependence on the target range and the transmitted codeword. Numerical evaluations characterize the learned encoder designs through block error rate, information leakage, and delay-estimation bounds. The evaluated scenarios are dominated by the reliability-secrecy trade-off, while even modest weighting of the s
    
[^57]: Tree-MSA：利用MiniMax稀疏注意力在生产级规模智能体强化学习中消除前缀重计算

    Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention

    [https://arxiv.org/abs/2612.16864](https://arxiv.org/abs/2612.16864)

    Tree-MSA提出了一种树结构前缀共享训练系统，通过将块对齐的前缀树打包为自包含的固定容量输入并预先推导分支可见性掩码，在配备MiniMax稀疏注意力的长上下文模型上以单次前向反向传播获得数学等价梯度，消除了生产级智能体强化学习中的前缀重计算开销。

    

    在智能体强化学习中，多轮轨迹经常从共享的交互历史中分叉出来，而非严格延续之前的轮次，这迫使训练更新不得不重新计算公共前缀。将共享前缀组织成树结构可以避免这种冗余，但将树展平为训练批次会破坏上下文并行（CP）和块稀疏注意力内核所假设的连续因果结构。我们提出Tree-MSA，这是一个面向配备MiniMax稀疏注意力（MSA）的长上下文模型的前缀共享训练系统，其中索引器扫描每个查询可见的历史，以选择TopK KV块用于主注意力计算。Tree-MSA将块对齐的前缀树打包为自包含、固定容量的输入，且前缀复制率低，仅需单次前向与反向传播即可恢复每次调用的损失并获得数学上等价的梯度。由于分支可见性掩码可在执行前推导得出，Tree-MSA（摘要在此处被截断）

    arXiv:2612.16864v1 Announce Type: cross  Abstract: In agentic reinforcement learning (agent RL), multi-turn trajectories frequently branch from shared interaction histories rather than strictly extending prior turns, forcing training updates to recompute common prefixes. Organizing shared prefixes into a tree avoids this redundancy, but flattening trees into training batches breaks the contiguous causal structure assumed by context parallelism (CP) and block-sparse attention kernels. We introduce Tree-MSA, a prefix-sharing training system for long-context models with MiniMax Sparse Attention (MSA), where an indexer scans each query's visible history to select TopK KV blocks for main attention. Tree-MSA packs block-aligned prefix trees into self-contained, fixed-capacity inputs with low prefix replication, recovering per-call losses and mathematically equivalent gradients from a single forward and backward pass. Because branch-visibility masks are derived ahead of execution, Tree-MSA ba
    
[^58]: 面向少步扩散逆问题的实例特定时间步调度学习

    Learning Instance-Specific Timestep Schedules for Few-Step Diffusion Inverse Problems

    [https://arxiv.org/abs/2612.16859](https://arxiv.org/abs/2612.16859)

    该论文发现不同图像和初始噪声所需的最优时间步调度各不相同，而直接回归重建特征无法产生实例差异化的调度，据此提出了LIST，一种为现有扩散逆问题求解器提供实例特定时间步调度的方法。

    

    虽然扩散先验在成像逆问题中已取得优异表现，但在反向步数预算有限的情况下，时间步调度的重要性日益凸显。现有的扩散逆问题求解器通常使用跨图像共享的调度方案，要么是预先定义的，要么是针对特定设置优化的。为了评估这种共享调度是否足够，我们利用真实值的重建质量为每个实例单独优化调度，发现合适的调度在不同图像和不同初始噪声实现之间存在差异。然而，我们发现从重建特征直接回归所产生的调度在不同图像之间几乎相同，这表明现有可用的特征和重建目标无法为实例相关的调度提供足够的约束压力。基于这些发现，我们提出了LIST，一种适用于现有扩散逆问题求解器的实例特定时间步调度器。在第一次反向...

    arXiv:2612.16859v1 Announce Type: new  Abstract: While diffusion priors have achieved strong performance in imaging inverse problems, timestep scheduling becomes increasingly consequential under a limited reverse step budget. Existing diffusion inverse solvers generally use a schedule shared across images, either predefined or optimized for a specific setting. To assess whether such a shared schedule is sufficient, we optimize the schedule separately for each instance using ground truth reconstruction quality and find that suitable schedules differ across images and initial noise realizations. However, we find that direct regression from reconstruction features produces nearly identical schedules across images, suggesting that the available features and reconstruction objective provide insufficient pressure for instance-dependent scheduling. Motivated by these findings, we introduce LIST, an instance-specific timestep scheduler for existing diffusion inverse solvers. At the first rever
    
[^59]: 数据漂移下的弹性单类SVM与kNN

    Resilient One-Class SVM and kNN Under Data Drift

    [https://arxiv.org/abs/2612.16847](https://arxiv.org/abs/2612.16847)

    该论文提出了多种对数据漂移具有韧性、且仅需极少模型假设的动态自适应单类SVM（尖形与球形）和单类kNN方法，以实现仅依赖合法数据统计特性的异常检测。

    

    单分类工具可以实现异常检测或离群点检测，其仅依赖于合法数据的统计知识，而无需依赖异常数据的统计知识。支持向量机（SVM）和k近邻（kNN）是轻量级机器学习技术，最初为多分类任务而设计，但也存在单类版本。本工作提出了多种动态自适应的单类SVM和kNN方法，这些方法对数据漂移具有韧性，且仅依赖极少量的模型假设。通过将超平面从先前测量值的中心沿新测量值的方向放置，同时使超平面的确切位置取决于先前测量值的分布，从而创建了一种尖形（pointed）单类SVM算法。通过围绕先前测量值计算一个球体，创建了一种球形（spherical）单类SVM算法。单类kNN算法……（原文摘要在此处被截断）

    arXiv:2612.16847v1 Announce Type: cross  Abstract: One-class classification tools can achieve anomaly detection or outlier detection that only depends on statistical knowledge of legitimate data, but not on statistical knowledge of anomalies. Support vector machines (SVMs) and $k$ nearest neighbours (kNN) are lightweight machine learning techniques that were originally designed for multi-class classification, but for which also one-class versions exist. This work proposes multiple dynamically adaptive one-class SVM and kNN methods that are resilient towards drifts in the data and only depend on a marginal set of model assumptions. A pointed one-class SVM algorithm is created by placing the hyperplane from the centre of the previous measurements in the direction of the new measurement, while having the exact position depend on the distribution of previous measurements. By computing a sphere around the previous measurements, a spherical one-class SVM algorithm is created. One-class kNN a
    
[^60]: EnsembleCut：面向资源受限异构量子集成系统的分层执行框架

    EnsembleCut: A Hierarchical Execution Framework for Resource-Constrained Heterogeneous Quantum Ensembles

    [https://arxiv.org/abs/2612.16842](https://arxiv.org/abs/2612.16842)

    提出了EnsembleCut分层执行框架，通过将集成学习、模型内电路切割与流水线执行相结合，使量子神经网络推理能够在异构多芯粒量子系统上突破单芯片NISQ处理器的资源限制，在保持预测精度的同时显著提升吞吐量。

    

    近期噪声中等规模量子（NISQ）处理器受限于有限的量子比特容量、连接性和相干性，导致大型量子神经网络（QNN）无法在单个设备上执行。与此同时，基于芯粒的量子架构正变得切实可行，例如Rigetti的模块化多芯片量子处理器。本工作提出了EnsembleCut，这是一个面向异构多芯粒量子系统的分层执行框架，它结合了集成学习、模型内电路切割和流水线执行，使QNN推理能够突破单个量子处理器的资源限制。该框架将每个集成模型映射到专用的量子芯粒，将每个模型分割为符合资源约束的子电路，并通过流水线工作流执行这些子电路，在保持预测精度的同时提升吞吐量。在MNIST、Fashion-MNIST和Di...（原文在此处截断）数据集上的实验评估表明……

    arXiv:2612.16842v1 Announce Type: cross  Abstract: Near-term noisy intermediate-scale quantum (NISQ) processors are constrained by limited qubit capacity, connectivity, and coherence, preventing the execution of large quantum neural networks (QNNs) on a single device. Meanwhile, chiplet-based quantum architectures are becoming practical, as exemplified by Rigetti's modular multi-chip quantum processors. This work presents EnsembleCut, a hierarchical execution framework for heterogeneous multi-chiplet quantum systems that combines ensemble learning, intra-model circuit cutting, and pipelined execution to scale QNN inference beyond the resource limits of individual quantum processors. The proposed framework maps each ensemble model to a dedicated quantum chiplet, partitions each model into resource-compliant subcircuits, and executes them through a pipelined workflow that improves throughput while preserving prediction accuracy. Experimental evaluation on the MNIST, Fashion-MNIST, and Di
    
[^61]: 俄罗斯大学教学工作大纲中的课程、能力与先修要求纵向数据集

    A longitudinal dataset of courses, competencies and prerequisites from Russian university work programmes

    [https://arxiv.org/abs/2612.16839](https://arxiv.org/abs/2612.16839)

    该研究将俄罗斯大学以异构PDF形式发布的教学大纲转化为结构化的学科级纵向数据集，涵盖学时、学分、能力指标、先修与后续课程要求等信息，并附带其他俄罗斯及欧美大学课程数据的扩展索引。

    

    俄罗斯大学必须在其网站上公布每门学科的教学大纲，但这些大纲仅以PDF格式发布，且各院校之间的版式各不相同。我们提出一个数据集，将这些文档转换为学科层面的记录，涵盖学时、学分、学期、能力与指标、先修与后续课程要求、教学计划主题以及带日期的版本信息。数据集的核心是莫斯科国立科技大学（NUST MISIS）的面板数据，包含2015至2026年入学批次的75,189份教学大纲和1,374份培养方案。此外，数据集还包括来自另外10所俄罗斯大学的45,322条文档级索引记录，以及来自7所美国和欧洲大学的27,636门课程目录记录。数据集不重新分发完整文档：数据表中保存的是提取的字段（包括简短的逐字文本），每份教学大纲和索引记录均附有其源文档的SHA-256哈希值以及指向公开副本的定位信息。在针对90份随机抽样教学大纲的盲法人工转录中，全部十项检查……（原文此处截断）

    arXiv:2612.16839v1 Announce Type: cross  Abstract: Russian universities must publish a work programme for every discipline on their websites, but only as PDFs whose layouts differ between institutions. We present a dataset that turns these documents into discipline-level records of hours, credits, semesters, competencies and indicators, prerequisites and postrequisites, thematic-plan topics and dated editions. The core is a panel for NUST MISIS (Moscow) with 75,189 work programmes from admission cohorts 2015--2026 and 1,374 study plans. A document-level index of 45,322 records from 10 further Russian universities and 27,636 catalogue courses from 7 US and European universities extend it. Full documents are not redistributed: the tables hold extracted fields, including short verbatim text, and every work programme and index record carries the SHA-256 of its source document and a locator to a public copy. In a blind human transcription of 90 randomly sampled work programmes, all ten chec
    
[^62]: 非洲小农户农业中异质性剂量-反应关系的因果机器学习基准测试

    Benchmarking Causal Machine Learning for Heterogeneous Dose-Response in African Smallholder Agriculture

    [https://arxiv.org/abs/2612.16834](https://arxiv.org/abs/2612.16834)

    本文提出了一个由真实非洲田间样本、过程作物模型与因果生成模型共同构建、且带有已知个体氮素响应曲线的半合成基准数据集，为在贴近现实的农业场景中评估因果机器学习的异质性剂量-反应估计方法提供了新的基准。

    

    最优肥料管理是制约非洲小农户生产力的主要瓶颈。要提供个性化的施肥建议，就需要了解给定土壤条件下的肥料响应，这本质上是一个异质性剂量-反应问题。虽然因果机器学习（ML）可以从观测数据中估计这些响应，但由于无法直接评估因果效应估计的准确性，其应用受到了阻碍。因此，该领域依赖合成基准数据集来测试因果剂量-反应方法；然而，现有的合成基准缺乏真实农业场景所具有的社会-环境复杂性，从而阻碍了贴近现实的方法评估。为了填补这一空白，我们提出了一个基于领域知识的半合成数据集，其中包含已知的个体氮素响应曲线。该数据集利用基于过程的作物模型和因果生成模型，从真实的非洲田间样本生成……

    arXiv:2612.16834v1 Announce Type: new  Abstract: Optimal fertilizer management is a major bottleneck for smallholder farmer productivity in Africa. Providing personalized recommendations requires understanding the fertilizer response for a given soil, which is fundamentally a heterogeneous dose-response problem. While causal machine learning (ML) can estimate these responses from observational data, its adoption is hindered by the inability to directly evaluate causal effect estimates. Consequently, the field relies on synthetic benchmark datasets to test causal dose-response methods; however, these existing synthetic benchmarks lack the socio-environmental complexity of real agricultural scenarios, thereby preventing realistic method evaluation. To address this gap, we present a domain-grounded semi-synthetic dataset with known individual nitrogen-response curves. Generated from real African on-farm samples using a process-based crop model and a causal generative model, this dataset s
    
[^63]: 基于环境感知的智能自行车骑行者习惯学习与自动换挡预测

    Learning Rider Habits for Automatic Gear Shift Prediction on Smart Bicycles with Environment Sensing

    [https://arxiv.org/abs/2612.16832](https://arxiv.org/abs/2612.16832)

    本文利用智能自行车平台收集真实骑行数据，结合环境感知信息与骑行者生理数据，通过两阶段机器学习训练来学习骑行者习惯并预测自动换挡。

    

    随着近年来交通技术的进步，我们的生活变得越来越便利。然而，环境污染也在持续加剧。骑自行车通勤或出行不仅环保，还有益于身体健康。在骑行过程中，换挡是影响骑行体验和移动速度的重要因素。本文整合环境信息和骑行者的生理数据，以预测骑行过程中合适的换挡操作。与以往针对汽车自动变速的研究不同，自行车的换挡需要将人类骑行者视为主要动力来源，这给该问题带来了更多复杂性。在本工作中，研究团队利用智能自行车平台收集真实世界的骑行数据用于模型训练，并应用机器学习技术对换挡行为进行预测与分析，采用两阶段训练……

    arXiv:2612.16832v1 Announce Type: new  Abstract: With the advancement of recent transportation technologies, our lives have become increasingly convenient. However, environmental pollution has also continued to grow more severely.Riding bicycles for commute or travel is not only environmentally friendly but beneficial to the physical health.During cycling, gear shifting is an important factor that affects both riding experience and moving speed.In this paper, we integrate the environmental information and physiological data of the cyclist to predict proper gear shifting of the ride.Unlike previous studies on the automatic vehicle transmission, bicycle's gear changes need to consider the human rider as the primary power source, which introduces more complexities to the problem.In this work, real-world cycling data are collected using a smart bicycle platform for model training.Machine learning techniques are applied to predict and analyze the gear shifting behavior.A two-stage training 
    
[^64]: 策略博弈与算法保密性

    Strategic Games and Algorithmic Secrecy

    [https://arxiv.org/abs/2612.16831](https://arxiv.org/abs/2612.16831)

    本文论证了算法披露引发不良“钻空子”行为的情形其实非常有限——由于机器学习决策系统包含三层代理变量，而决策对象通常只能操纵中间的特征层，因此以“防钻空子”为由要求算法保密的主张在很大程度上被夸大了。

    

    算法透明性是否会促使决策对象“钻系统空子”（gaming）取决于三个条件：决策所用的代理变量在多大程度上紧密追踪理想情况下应当决定结果的目标、决策对象改变这些代理变量的难易程度，以及这种策略性改变是否会导致错误的决策。产业界、政府以及部分法学研究主张算法决策过程应当保持不透明或保密，理由是一旦披露，决策对象便可以“钻系统的空子”，机器学习研究将这种担忧归入“策略性分类”的范畴加以研究。我们证明，披露信息会导致社会上不希望出现的“钻空子”行为的情形范围其实很窄。机器学习决策系统包含三层代理变量（输入数据作为特征的代理、特征作为预测结果变量的代理、结果变量作为理想决策标准的代理），而决策对象通常只能利用其中的中间层，即通过操纵……（摘要在此处截断）

    arXiv:2612.16831v1 Announce Type: cross  Abstract: Whether algorithmic transparency enables gaming depends on three conditions: how tightly the decision-making proxies track the target that would ideally determine the outcome, how easily decision subjects can alter those proxies, and whether such strategic alterations lead to mistaken decisions. Industry, government, and some legal scholarship claim that algorithmic decision-making processes should stay opaque or secret because disclosure would let decision subjects "game the system," a concern that machine learning research studies as strategic classification. We show that the range of situations in which disclosure enables socially undesirable gaming is narrow. Machine learning decision systems involve three layers of proxies (input data for features, features for the predicted outcome variable, and the outcome variable for the ideal decision criterion), and decision subjects can ordinarily exploit only the middle layer, by manipulat
    
[^65]: 什么造就了好的评分标准奖励？超越正确性的编码智能体强化学习

    What Makes a Good Rubric Reward? Reinforcement Learning for Coding Agents Beyond Correctness

    [https://arxiv.org/abs/2612.16829](https://arxiv.org/abs/2612.16829)

    该论文系统研究了强化学习中评分标准奖励的设计投入程度对编码智能体行为及其泛化能力的影响，所提方法在保持解题正确率的同时显著提升了补丁与轨迹质量。

    

    在强化学习过程中，通常使用评判者依据明确的标准来评估策略生成的解法，以改进超越单元测试功能正确性的奖励设计。现有工作采用了不同的评分标准构建策略，并主要在特定的域内行为上进行评估，但评分标准的规范投入程度如何影响学习到的智能体行为及其对未见任务的泛化能力尚不清楚。我们系统地研究了这一问题，涵盖了从每个质量维度仅编写一次的简单通用评分标准，到基于更强参考智能体的成对比较，再到由智能体生成任务特定评分标准等多种方式，并同时考察补丁奖励和轨迹奖励。我们提出的方法在保持 pass@1 的同时，显著提升了补丁和轨迹质量（例如，将 SWE-bench Verified 上残留的临时修改痕迹从 29.5% 降至 5.4%，并使补丁大小与标准黄金补丁相匹配）。我们进一步展示了每种评分标准设计的泛化……

    arXiv:2612.16829v1 Announce Type: new  Abstract: During reinforcement learning, a judge is often used to evaluate the policy solutions against explicit criteria to improve reward design beyond functional correctness from unit tests. Existing works adopt different rubric-construction strategies and evaluate them primarily on targeted in-domain behaviors, but it is unclear how rubric specification effort affects learned agent behavior and its generalization to unseen tasks. We study this question systematically, from simple universal rubrics written once per quality dimension, through pairwise comparisons from a stronger reference agent, up to an agent generating task-specific rubrics, across both patch and trajectory rewards. Our proposed approaches preserve pass@1 while significantly improving patch and trajectory quality (e.g., reducing leftover scratch artifacts on SWE-bench Verified from 29.5% to 5.4% and matching the gold patch size). We further show how well each rubric design gen
    
[^66]: 砍掉它们的头：语音自监督伪造检测器的注意力头级研究

    Off with Their Heads: A Head-Level Study of Speech SSL Spoof Detectors

    [https://arxiv.org/abs/2612.16817](https://arxiv.org/abs/2612.16817)

    该研究通过对注意力头的电路分解与消融分析发现，语音自监督伪造检测器的检测能力集中于少数注意力头，它们充当针对特定攻击或伪影的专用检测器，其功能取决于所写入的信息而非注意力位置，且无法通过注意力统计进行预测。

    

    自监督语音骨干网络已成为深度伪造语音检测的标准前端，但其决策机制仍缺乏深入理解。逐层探测可以识别出最显著信息所在的模型层，却无法揭示该层内部注意力头之间的分工方式。本文利用查询-键/输出-值电路分解与头通路消融方法，分析每个注意力头写入了什么信息、注意力于何处以及如何为检测做出贡献。在我们所分析骨干网络的信息量最大的层中，检测仅依赖于少数注意力头组成的子集，而且关键在于这些头写入了什么内容，而非它们注意力的位置。这些注意力头并非通用的深度伪造检测器，而是针对特定攻击或伪影的专用检测器。这种功能结构在本研究的两个base规模骨干网络的所有相关层中均存在，但头的角色是攻击特异和语料库特异的，且无法通过注意力统计来预测。我们证明了（原文在此处截断）。

    arXiv:2612.16817v1 Announce Type: cross  Abstract: Self-supervised speech backbones are standard frontends for deepfake speech detection, yet their decision mechanisms remain poorly understood. Layer-wise probing can identify model layers where the most salient information emerges, but not how attention heads within that layer divide the work. Using query-key/output-value circuit decomposition and the ablation of head pathways, we analyse what each writes, where it attends and how it contributes to detection. For the most informative layers of the backbones we analyse, detection depends on only a subset of heads and, crucially, on what they write, not where they attend. Heads act not as general deepfake detectors but as specialised detectors for particular attacks or artefacts. This functional structure appears across layers in both base-sized backbones studied here, but head roles are attack- and corpus-specific, and cannot be predicted using attention statistics. We demonstrate consi
    
[^67]: VIGIL：面向隐私时间序列生成的方差感知潜空间引导

    VIGIL: Variance-Informed Latent Guidance for Private Time Series Generation

    [https://arxiv.org/abs/2612.16803](https://arxiv.org/abs/2612.16803)

    VIGIL提出了一种完全在潜空间中进行条件化的隐私保护时间序列扩散生成框架，通过方差感知的潜空间锚点引导，使客户端在不泄露任何原始时间序列数据的情况下即可完成插补和预测等条件任务。

    

    将时间序列扩散模型托管在第三方服务器上可以为客户提供随时随地的访问。但与服务器共享原始时间序列会引发隐私问题。先前的方法使客户端能够通过共享潜空间嵌入来规避这一问题，但此类方法不适用于插补和预测等条件任务，因为约束条件是在客户端的数据空间中指定的，而服务器无法访问该数据空间。我们提出了VIGIL，一个新颖的框架，通过完全在潜空间中进行条件化来实现隐私保护的时间序列扩散，不会使任何可观测的时间序列数值离开客户端。VIGIL包含三个阶段：(1) 潜空间锚点优化，找到一个与观测数据一致的合理潜空间参考锚点；(2) 锚点置信度图，识别与数据空间中观测位置和缺失位置相对应的锚点位置；(3) 潜空间引导采样，利用锚点和置信度图进行生成。

    arXiv:2612.16803v1 Announce Type: new  Abstract: Hosting time series diffusion models on third-party servers offers ubiquitous client access. But sharing raw time series with servers raises privacy concerns. Prior art enables clients to work around by sharing latent embeddings instead. But such methods are inapplicable to conditional tasks such as imputation and forecasting, since the constraints are specified in the client's data space, which is inaccessible to the server. We propose VIGIL, a novel framework that enables privacy-preserving time-series diffusion by conditioning entirely in the latent space, with no observable time-series values leaving the client's premises. VIGIL has three phases: (1) latent anchor optimisation finds a plausible latent reference consistent with the observed data; (2) the anchor confidence map identifies the anchor positions corresponding to observed and missing positions in the data space; and (3) latent-guided sampling uses the anchor and the confide
    
[^68]: SPOT：基于特征存在性引导的医疗数据梯度反演攻击

    SPOT: Feature Presence Guided Gradient Inversion Attacks on Healthcare Data

    [https://arxiv.org/abs/2612.16802](https://arxiv.org/abs/2612.16802)

    提出了SPOT攻击方法，利用特征存在性来引导梯度反演过程，有效解决了现有方法在攻击高维、稀疏、离散的医疗临床记录数据以及大批量梯度混合场景下的局限性。

    

    梯度反演攻击（GIAs）对联邦学习（FL）构成了严重的隐私威胁，因为它们使攻击者能够从共享的梯度中重构出私有训练数据。然而，现有的大多数梯度反演攻击主要针对图像数据，忽视了一个关键的隐私敏感应用领域，即医疗数据的临床记录。与图像不同，临床记录通常被表示为高维、稀疏且离散的多热向量。这种数据独特的离散性质使得现有的基于图像的优化方法无法直接应用。针对这种数据类型的现有攻击仍存在两大主要局限：一些方法在大批量情况下会失效，因为多个样本的梯度变得高度混合；另一些方法则依赖辅助数据来引导重构过程，使其有效性高度依赖于辅助数据与邻近数据之间的分布相似性。

    arXiv:2612.16802v1 Announce Type: new  Abstract: Gradient inversion attacks (GIAs) pose a serious privacy threat to federated learning (FL), as they enable an adversary to reconstruct private training data from shared gradients. However, most existing GIAs primarily focus on image data and overlook a critical privacy-sensitive application domain, i.e., clinical records of healthcare data. Unlike images, clinical records are often represented as high-dimensional, sparse, and discrete multi-hot vectors. The unique discrete nature of this data makes existing image-based optimization methods unsuitable for direct application. Existing attacks targeting this data type still suffer from two major limitations. Some methods fail under large batch sizes because the gradients of multiple samples become highly mixed. Others rely on auxiliary data to guide the reconstruction process, making their effectiveness highly dependent on the distributional similarity between the auxiliary data and the vic
    
[^69]: QuadGlyph-JEPA：视觉市场编码、匹配的预训练对照，以及在上市股票上对目标对齐的实证检验

    QuadGlyph-JEPA: Visual Market Encodings, Matched Pretraining Controls, and an Empirical Test of Target Alignment on Listed Equities

    [https://arxiv.org/abs/2612.16795](https://arxiv.org/abs/2612.16795)

    该论文提出QuadGlyph-JEPA，通过六个仅预训练信号不同、其余条件完全匹配的对照实验，首次在受控条件下检验JEPA的上下文-目标对齐是否为美股上市股票的组合交易带来真实的预测增益。

    

    在接近近期价格高点时，一只股票可能是在持续突破前吸收卖压，也可能正在形成流动性稀薄的多头陷阱，而标量指标往往对这两种情形给出相近的评分。联合嵌入预测架构（JEPAs）有望区分这类市场状态，但其上下文-目标对齐是否能在股票市场中带来额外的预测价值，此前尚未在受控条件下被单独检验。我们研究了QuadGlyph-JEPA，这是一种patch-mixer编码器，其预训练任务是根据确定性四象限市场图像中的三个象限来预测第四个象限的嵌入表示。六个实验组共享相同的架构、训练轮次预算、25个数值特征和随机种子，仅在预训练信号上有所不同：分别是样本自身的目标、打乱后的目标、小批量均值目标、仅方差-协方差正则化、仅监督训练，或纯数值特征模型。每个实验组都在100只美国上市股票上驱动一个自融资投资组合，时间跨度为2024年9月至……（摘要原文在此处截断）

    arXiv:2612.16795v1 Announce Type: new  Abstract: Near a trailing price high, a stock may be absorbing supply ahead of a sustained breakout or forming a thin-liquidity bull trap, and scalar indicators often score the two alike. Joint-embedding predictive architectures (JEPAs) promise to separate such regimes, but whether their context-target alignment adds predictive value in equity markets has not been isolated under controlled conditions. We study QuadGlyph-JEPA, a patch-mixer encoder pretrained to predict the embedding of one quadrant of a deterministic four-quadrant market image from the other three. Six arms share architecture, epoch budget, 25 numerical features, and seeds, and differ only in the pretraining signal: the example's own target, a shuffled target, the minibatch-mean target, variance-covariance regularization alone, supervised training alone, or a numerical-feature model. Each arm drives a self-financing portfolio on 100 listed U.S. equities from September 2024 to Dece
    
[^70]: 优化器状态作为对灾难性遗忘的隐性保护

    Optimizer State as Implicit Protection Against Catastrophic Forgetting

    [https://arxiv.org/abs/2612.16785](https://arxiv.org/abs/2612.16785)

    该论文发现原始形式（求和累积）的Shampoo优化器，其状态中累积的梯度统计量能够隐式地抑制旧任务相关方向的更新，从而无需重放、正则化或梯度投影等显式机制即可对抗持续学习中的灾难性遗忘。

    

    持续学习方法通常通过显式机制（如重放、正则化或梯度投影）来限制遗忘。然而，许多优化器本身已经维护着由历史梯度构建的状态。我们探究这种状态本身能否在任务之间提供记忆。我们重新审视了原始形式的Shampoo，它对所有步骤的矩阵值梯度统计量进行求和，并应用预条件更新步长，而不进行重新缩放以匹配其他优化器。我们将其称为Ungrafted Shampoo（未嫁接Shampoo）。后来实用的Shampoo用指数移动平均（EMA）取代了求和，并添加了这种重新缩放（称为嫁接grafting），以加快单任务训练速度。通过对旧任务输出的一阶分析，我们证明Ungrafted Shampoo的累积统计量会抑制沿过去接收大量梯度能量方向的更新。在求和累积下，这种保护不会随时间减弱，而EMA则会逐渐失去这种保护。

    arXiv:2612.16785v1 Announce Type: new  Abstract: Continual learning methods typically limit forgetting through explicit mechanisms such as replay, regularization, or gradient projection. Many optimizers, however, already keep a state built from past gradients. We ask whether this state can itself provide memory across tasks. We revisit Shampoo in its original form, which sums matrix-valued gradient statistics over all steps and applies the preconditioned step without rescaling it to match another optimizer. We call it Ungrafted Shampoo. Practical Shampoo later replaced the sum with an exponential moving average (EMA) and added this rescaling, known as grafting, for faster single-task training. Using a first-order analysis of old-task outputs, we show that the accumulated statistics of Ungrafted Shampoo suppress updates along directions that received much gradient energy in the past. Under sum accumulation, this protection cannot weaken over time, whereas an EMA gradually loses it. We a
    
[^71]: CARE-OPD：面向流匹配模型多教师在线策略蒸馏的校准奖励外推方法

    CARE-OPD: CAlibrated Reward Extrapolation for Multi-Teacher On-Policy Distillation of Flow-Matching Models

    [https://arxiv.org/abs/2612.16783](https://arxiv.org/abs/2612.16783)

    CARE-OPD 通过让学生模型朝向每个教师校准后的奖励外推目标（而非教师本身）进行蒸馏，突破了多教师在线策略蒸馏中学生只能继承教师能力的硬性上限。

    

    在线策略蒸馏（OPD）通过用多个奖励专用教师的蒸馏来替代联合多奖励优化，从而回避了联合优化中梯度冲突的问题。然而，这种解决方案带来了一个硬性的能力上限：学生模型只能继承其教师已经达到的水平。因此，OPD 的下一次飞跃不会来自更紧密的模仿，而是来自能让学生模型超越教师的蒸馏方案。为此，我们提出了校准奖励外推 OPD（CARE-OPD），通过将组合后的学生模型训练向每个教师的外推目标而非教师本身，从而突破了这一上限。在训练损失方面，我们证明了候选的 OPD 目标函数之间的区别仅在于它们对流轨迹每一步速度残差的加权方式。基于对该加权族的分析，我们构建了多奖励 OPD 的损失函数。最后，为进一步提升训练效果……（摘要截断）

    arXiv:2612.16783v1 Announce Type: new  Abstract: On-Policy Distillation (OPD) sidesteps the conflicting gradients of joint multi-reward optimization by replacing it with distillation from several reward-specialized teachers. The resolution, however, is bought with a hard capability ceiling: the student can only inherit what its teachers already achieve. Consequently, the next leap forward in OPD will not come from tighter imitation, but from distillation schemes that let the student move beyond the teachers. To this end, we propose CAlibrated Reward Extrapolation OPD (CARE-OPD), which lifts this ceiling by training the composed student toward a per-teacher extrapolation rather than the teacher itself. For the training loss, we show that the candidate OPD objectives differ only in how they weight the velocity residual at each step of the flow trajectory. Based on the analysis of this weighting family, we formulate the loss function for multi-reward OPD. Finally, to further improve train
    
[^72]: 基于规范导数的微分不变量模型发现

    Differential Invariant Model Discovery using Gauge Derivatives

    [https://arxiv.org/abs/2612.16777](https://arxiv.org/abs/2612.16777)

    该论文将规范标架推广到配备仿射联络的黎曼流形上，并以规范导数作为基本构建模块，实现了对尊重对称性的微分不变量的高效且统一的自动发现。

    

    微分算子发现（作为模型发现的一种特殊情况）致力于从测量数据中发现潜在的微分算子。尊重某组对称性（如平移和旋转）的微分算子被称为微分不变量。我们在尺度空间理论及其规范标架的基础上，丰富了微分不变量发现这一领域。具体而言，我们将规范标架推广到配备仿射联络的黎曼流形上，统一了许多先前的方法。随后，我们利用这些规范标架，通过考虑沿规范标架所指定方向的导数（称为规范导数）来构造微分不变量。以规范导数作为“构建模块”，我们促进了更复杂微分不变量的高效发现。为展示我们的方法，我们通过实验证明可以在 $\mathbb{R}^2$ 上（重新）发现经典的角点检测器以及……

    arXiv:2612.16777v1 Announce Type: new  Abstract: Differential operator discovery (as a special case of model discovery) focuses on discovering an underlying differential operator from measurements. Differential operators that respect a group of symmetries (such as translations and rotations) are known as differential invariants. We build on scale space theory and its gauge frames to enrich the field of differential invariant discovery. Namely, we generalize gauge frames to Riemannian manifolds equipped with an affine connection, unifying many previous approaches. We subsequently use these gauge frames to create differential invariants by considering derivatives in the directions specified by the gauge frame, called gauge derivatives. With gauge derivatives as our "building blocks" we facilitate the efficient discovery of more complex differential invariants. To demonstrate our approach, we show experimentally that we can (re)discover a classical corner detector on $\mathbb{R}^2$ and ve
    
[^73]: 预测性维护强化学习中的重置陷阱

    The Reset Trap in Reinforcement Learning for Predictive Maintenance

    [https://arxiv.org/abs/2612.16776](https://arxiv.org/abs/2612.16776)

    该论文揭示了预测性维护中标准深度强化学习的“重置陷阱”——探索性重置使智能体几乎接触不到临近故障的状态从而学到糟糕的重置时机——并提出基于剩余寿命预测的协同优化动作掩码方法，在预测健康时禁止重置、故障临近时强制重置，从而约束策略成本上界并让智能体学习中间的最优时机。

    

    在许多运营问题中，某一动作会重置一个单元：维护会更新资产，配送会为自动取款机补货。行动过早是浪费，行动过晚则面临故障风险。我们证明，标准深度强化学习在此类问题中会陷入陷阱。探索会在单元磨损之前就重置它们，因此智能体很少见到接近故障的单元——而这恰恰是重置最有益的时机。这种收益（即避免故障）是罕见且延迟的，因此重置的时机往往不当。该陷阱出现在四个领域中（其中三个来自已发表的公开数据集），并且在奖励塑形、定向探索和预算匹配调优下依然存在。我们提出了协同优化的动作掩码方法：剩余寿命预测器在单元被预测为健康时禁止重置，在预测故障即将发生时强制重置。两个阈值均基于整个回合的成本进行调优，智能体则学习两者之间的时机选择。我们证明该掩码能约束每个允许策略的成本上界，并且故障……（摘要原文截断）

    arXiv:2612.16776v1 Announce Type: new  Abstract: In many operational problems one action resets a unit. Maintenance renews an asset and a delivery resupplies a cash machine. Acting early is wasteful, while acting late risks a failure. We show that standard deep reinforcement learning falls into a trap here. Exploration resets units before they wear out, so the agent rarely sees a unit near failure, when a reset is beneficial. That benefit, a failure avoided, is rare and delayed, so resets end up badly timed. The trap appears in four domains, three from published datasets, and survives reward shaping, directed exploration and budget-matched tuning. We propose co-optimised action masking. A remaining-life predictor forbids resets while a unit is predicted healthy and forces them when predicted failure is imminent. Both thresholds are tuned on whole-episode cost, and the agent learns timing in between. We prove that the mask bounds the cost of every allowed policy, and that the failure co
    
[^74]: 先问再猜：利用专家知识的置信规则库热启动进化多目标优化

    Ask Before You Guess: Using Belief Rule Bases of Expert Knowledge to Warm Start EMO

    [https://arxiv.org/abs/2612.16759](https://arxiv.org/abs/2612.16759)

    提出一种半结构化访谈方法，从工程师专家处提取知识并构建带明确未知性的置信规则库，在无需任何问题评估的情况下热启动进化多目标优化算法，将初始种群引导至有前景的搜索区域。

    

    进化多目标优化（EMO）方法通常从随机初始种群开始，默认对所求解问题几乎没有先验知识。然而，在某些情况下，可以找到对问题具有丰富知识的专家。例如，对问题进行建模的工程师能够根据过去的尝试经验知道每个变量会将各输出推向哪个方向、哪些设计会失败，以及失败时应该首先修改什么。我们提出了一种半结构化访谈方法，可用于从工程师那里获取此类知识。随后将访谈答案转化为置信规则库，该规则库以带有明确未知性的信念形式承载信息。该规则库进而无需对所求解问题进行任何评估，即可将初始种群引导至搜索空间中的有前景区域，从而实现EMO方法的热启动。我们通过一个模拟工程师回答访谈来验证该热启动方法。在假设评估预算有限的情况下，我们展示了热启动能够提……（摘要在此处截断）

    arXiv:2612.16759v1 Announce Type: cross  Abstract: Evolutionary multiobjective optimization (EMO) methods often start from a random population, assuming minimal prior knowledge on the problem being solved. However, in some cases, an expert with rich knowledge on the problem is available. For instance, an engineer who modeled the problem knows from past attempts which way each variable pushes each output, which designs fail, and what to change first when they do. We propose a semi-structured interview that can be used to elicit this knowledge from an engineer. The answers are then turned into a belief rule base that carries the information as beliefs with explicit ignorance. The rule base then warm starts an EMO method by walking an initial population to a promising region in the search space without any evaluations of the problem being solved. We validate the warm start with a simulated engineer answering the interview. Assuming a limited evaluation budget, we show the warm start provi
    
[^75]: 面向力场对齐的等变路径复形神经网络用于学习原子间势

    Force-Field-Aligned Equivariant Path Complex Neural Networks for Learning Interatomic Potentials

    [https://arxiv.org/abs/2612.16752](https://arxiv.org/abs/2612.16752)

    本文提出EPiC，一种力场对齐的E(3)等变路径复形神经网络，通过将分子构型分解为原子、键对、角路径和扭转路径的层级结构，并显式编码成对、角度、扭转等多体相互作用关系，实现了更准确的分子能量、力和未来位置预测。

    

    图神经网络能够自然地建模成对相互作用，但未能显式表示分子力场所依赖的多体构型层级结构。拓扑深度学习提供了高阶计算域，但现有的分子路径复形模型主要针对不变量预测，而通用的等变框架又缺乏力场特定的路径关系。我们提出了EPiC，一种力场对齐的E(3)等变路径复形架构，用于分子能量、力和未来位置的预测。EPiC将分子构型提升为秩0原子、秩1局部原子对、秩2角路径和秩3扭转路径，并为其配备类型化关系，显式编码成对相互作用、角度、 Proper扭转、Improper扭转、选定的五体以及跨秩相互作用。关系特定的不变几何与路径复形消息传递相结合，同时等变坐标更新保持了……

    arXiv:2612.16752v1 Announce Type: new  Abstract: Graph neural networks naturally model pairwise interactions but do not explicitly represent the hierarchy of many-body configurations underlying molecular force fields. Topological deep learning provides higher-order computational domains, but molecular path complex models mainly target invariant prediction, while general equivariant frameworks lack force-field-specific path relations. We introduce EPiC, a force-field-aligned E(3)-equivariant path complex architecture for molecular energy, force, and future position prediction. EPiC lifts a molecular configuration into rank-0 atoms, rank-1 local pairs, rank-2 angle paths, and rank-3 torsion paths, and equips them with typed relations that explicitly encode pairwise, angular, proper-torsion, improper-torsion, selected five-body, and cross-rank interactions. Relation-specific invariant geometry is integrated with path complex message passing, while equivariant coordinate updates preserve t
    
[^76]: 长文本语言生成中的逐步语义不确定性

    Stepwise Semantic Uncertainty in Long-Form Language Generation

    [https://arxiv.org/abs/2612.16743](https://arxiv.org/abs/2612.16743)

    该论文提出逐步量化语义不确定性的方法，通过引入“属性”概念在每步生成中联合表示备选词元的含义与主题，无需事后响应分解或访问模型内部状态，即可区分长文本生成中可靠与不可靠的意义单元。

    

    大型语言模型（LLM）的语义不确定性，即模型对生成输出含义缺乏置信度，是衡量短回复可靠性的成熟指标。然而，在长文本生成中，单一的响应级别估计无法区分可靠与不可靠的意义单元。因此，我们提出逐步表示和量化语义不确定性，即在生成过程中由每一步的下一个词元分布所引发的语义不确定性，而无需现有方法所依赖的事后响应分解或访问模型内部状态。我们引入了“属性”这一概念，即意义单元所指的主题，该主题一旦出现即可被识别。通过在每个步骤中同时以含义和属性联合表示备选词元，我们可以将属性间差异引起的不确定性与属性内矛盾含义引起的不确定性分离开来。

    arXiv:2612.16743v1 Announce Type: new  Abstract: Semantic uncertainty of large language models (LLMs), i.e., their lack of confidence in the meaning of the generated output, is a well-established indicator of the reliability of short responses. However, in long-form generation, a single response-level estimate cannot distinguish reliable from unreliable units of meaning. Thus, we propose to represent and quantify the semantic uncertainty stepwise, i.e., induced by the next-token distribution at each step during generation, without additional post hoc response decomposition or access to internal model states that existing approaches rely on. We introduce the concept of an attribute as the topic a unit of meaning refers to, which can be identified as soon as it emerges. By representing the alternative tokens at each step jointly by both their meaning and attribute, we can separate uncertainty due to variation across attributes from uncertainty due to contradictory meanings within attribu
    
[^77]: 当增益藏在尺子里：准则、采样与模型——量化后训练与智能体评估中的测量敏感性

    When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement Sensitivity in Post-Training and Agent Evaluation

    [https://arxiv.org/abs/2612.16742](https://arxiv.org/abs/2612.16742)

    该论文在生产级多文档审计智能体的后训练流程中揭示了四种测量失效模式——评分准则伪影、标签归因伪影、观察窗口敏感性与参考标签不稳定性——证明评估工具本身的选择足以逆转模型排序、训练趋势与部署决策。

    

    在工业界的后训练中，评估分数直接支配运营决策：是否收集数据、是否修改训练配方、是否部署某个检查点。我们在一个生产级多文档审计智能体及其后训练流水线中分析了四种反复出现的测量失效模式——在这些情形下，一旦对评估工具本身进行审计，最初的结论便会被推翻。(1) 评分准则伪影：在213个工具调用条目上将评分严格度从L0放宽至L3，使基础模型的命中数从127提升至168（+32.3%），而条目层面的方法差异为0-4，且顶级检查点的排序因此改变。(2) 标签归因伪影：基于逐次调用的执行日志重建归因，会推翻13个项目中哪个内部模型排名最高的结论。(3) 观察窗口敏感性：在一次340步的GRPO运行中，未经调整的线性奖励趋势在前200步给出t = +2.91，但在完整轨迹上仅为t = +0.15。(4) 参考标签不稳定性：修订裁决评分标准……（摘要在此处截断）

    arXiv:2612.16742v1 Announce Type: cross  Abstract: In industrial post-training, evaluation scores directly govern operational decisions: whether to collect data, revise a recipe, or deploy a checkpoint. We analyze four recurring measurement failure modes in a production multi-document audit agent and its post-training stack, where initial conclusions reversed once the evaluation instrument was audited. (1) Scoring-criterion artifacts: relaxing strictness from L0 to L3 on 213 tool-calling items raises base-model hits from 127 to 168 (+32.3%), against a 0-4 item method spread, and reorders top checkpoints. (2) Label-attribution artifacts: rebuilding attribution from per-call execution logs reverses which internal model ranks highest across 13 projects. (3) Observation-window sensitivity: in a 340-step GRPO run, an unadjusted linear reward trend gives t = +2.91 over the first 200 steps but t = +0.15 over the full trajectory. (4) Reference-label instability: revising the adjudication rubri
    
[^78]: 可微栈中的长度泛化失败

    Length Generalisation Failure in Differentiable Stacks

    [https://arxiv.org/abs/2612.16736](https://arxiv.org/abs/2612.16736)

    本文揭示了可微循环网络的长度泛化失败部分源于可微栈自身累积的方差或不确定性，并基于其与随机化离散栈的等价性，证明了检索 $n$ 步前压入标记的概率上界 $2 C_{\mathrm{KR}}/\sqrt{\mathcal{V}_n}$。

    

    配备可微栈的循环网络旨在学习使用栈的算法。已有观察表明，这类网络在处理比训练时更长的输入时准确率会下降，本文证明这种失败的一部分原因来自可微栈本身累积的方差或不确定性。可微栈存储的是随机化离散栈的期望状态，其中每一步都从控制器的动作分布中采样一个动作。利用这种等价关系，我们证明了检索 $n$ 步之前压入的标记的概率至多为 $2 C_{\mathrm{KR}}/\sqrt{\mathcal{V}_n}$，其中 $\mathcal{V}_n$ 是这 $n$ 步内栈动作的总方差，$C_{\mathrm{KR}}$ 是 Kolmogorov-Rogozin 不等式的常数。对于具有有界动作 logits 的控制器——这包括所有权重有限且控制器……

    arXiv:2612.16736v1 Announce Type: cross  Abstract: Recurrent networks equipped with a differentiable stack are designed to learn algorithms that use a stack. It has been observed that the accuracy of these networks degrades on inputs longer than those seen in training and here we show that part of this failure comes from accumulated variance or uncertainty in the differentiable stack itself. Differentiable stacks store the expected state of a randomised discrete stack, in which one action is sampled at each step from the action distribution of the controller. Using this equivalence, we show that the probability of retrieving a token pushed $n$ steps prior is at most $2 C_{\mathrm{KR}}/\sqrt{\mathcal{V}_n}$, where $\mathcal{V}_n$ is the total variance of the stack actions over these $n$ steps and $C_{\mathrm{KR}}$ is the constant of the Kolmogorov-Rogozin inequality. For a controller with bounded action logits, which includes every such network with finite weights and bounded controller
    
[^79]: HiModSHAP：用于任意阶精确跨模态交互的层次化多模态SHAP方法

    HiModSHAP: Hierarchical Multimodal SHAP for Exact Cross-Modal Interactions of Any Order

    [https://arxiv.org/abs/2612.16715](https://arxiv.org/abs/2612.16715)

    HiModSHAP是一个与模型无关的层次化多模态SHAP框架，可将多模态预测精确分解为自身效应与任意阶交互项，并首次同时实现模态级和特征级的交互归因解释。

    

    现有用于量化多模态模型对跨模态交互依赖程度的分数只返回一个单一数字，且大多数方法止步于模态对层面。当涉及三个或更多模态时，成对分数并非任何精确分解中的份额，而单一数字也无法显示哪些模态在交互、以何种阶数交互、以及通过哪些特征进行交互。我们提出了HiModSHAP（层次化多模态SHAP），这是一个与模型无关的框架，能够将每次预测精确分解为自身效应以及每一阶的交互项，在特征层面解释任意选定的项并使其归因精确求和等于该项，同时将各项总结为交互份额。据我们所知，HiModSHAP是首个能够同时计算模态级和特征级交互的方法。我们证明了当前最先进的InterSHAP方法是上述分解的一种有损摘要：只有当三个或更多模态之间不存在交互时，它才是精确的。

    arXiv:2612.16715v1 Announce Type: cross  Abstract: Existing scores that quantify how much a multimodal model relies on cross-modal interactions return a single number, and most stop at pairs of modalities. With three or more modalities, a pairwise score is not the share of any exact decomposition, and one number does not show which modalities interact, at which order, or through which features. We present HiModSHAP (Hierarchical Multimodal SHAP), a model-agnostic framework that decomposes each prediction exactly into own effects and interaction terms of every order, explains any chosen term at feature level with attributions that sum exactly to it, and summarises the terms in interaction shares. To our knowledge, HiModSHAP is the first method to compute modality and feature-level interactions at the same time. We show that InterSHAP, the current state of the art, is a lossy summary of the above decomposition: it is exact only when no interactions among three or more modalities are pres
    
[^80]: Marc：在保持加权残差能量的同时压缩残差

    Marc: Compressing Residuals While Preserving Weighted Residual Energy

    [https://arxiv.org/abs/2612.16710](https://arxiv.org/abs/2612.16710)

    提出 Marc 优化器，通过可加性残差修正理论在仅用 mn+m+n 个状态条目压缩残差误差的同时严格保持加权残差能量，大幅降低大模型训练的优化器内存开销。

    

    AdamW 为每个参数存储全分辨率的一阶矩和二阶矩，在大规模训练中造成了严重的内存瓶颈。因式分解优化器通过压缩整个二阶矩来缩小这一内存占用，但会丢弃细粒度的逐坐标尺度信息。基于将二阶矩分解为动量平方与累积预测误差方差的共同衰减分解，保留稠密动量并仅对该残差误差进行因式分解，对于 m×n 矩阵仅需 mn+m+n 个状态条目。我们进一步证明，加权残差能量能由行均值和列均值唯一确定，当且仅当其权重在各轴上是可加的。由此得到 Marc（边际可加残差修正），它将稠密的历史方向与经可加平方增益缩放的截断创新相结合，该增益的历史能量预算被证明是有界的。在 Pythia-1B 持续预训练以及 550M 和 225M WSD 语言模型实验中……（原文摘要在此处截断）

    arXiv:2612.16710v1 Announce Type: new  Abstract: AdamW stores full-resolution first and second moments for every parameter, creating a major memory bottleneck at scale. Factorized optimizers shrink this footprint by compressing the entire second moment, but discard fine-grained coordinatewise scale information. Building on the common-decay decomposition of the second moment into squared momentum and accumulated prediction-error variance, retaining dense momentum and factoring only this residual error requires just $mn+m+n$ state entries for an $m\times n$ matrix. We further prove that a weighted residual energy is uniquely determined by row and column means if and only if its weights are additive across axes. This yields Marc (Marginally additive residual correction), which pairs a dense historical direction with a clipped innovation scaled by an additive squared gain whose historical energy budget is provably bounded. Across Pythia-1B continued pretraining, 550M and 225M WSD language 
    
[^81]: 图神经网络中边几何的作用

    The Role of Edge Geometry in Graph Neural Networks

    [https://arxiv.org/abs/2612.16705](https://arxiv.org/abs/2612.16705)

    本文系统比较了图神经网络利用边几何的两种机制（作为编码增强输入特征与作为架构引导消息传播），提出基于增广Forman曲率的边曲率轮廓和RicciMP层，并从理论上证明基于三角形计数的边加权两跳滤波器能在保持社区信号的同时抑制社区内噪声。

    

    图神经网络可以通过编码来丰富输入特征，也可以利用边几何来引导消息传播。前者是一种与模型无关的数据增强步骤；后者则将这种结构融入网络架构之中。我们研究了这两种机制之间的比较与互补关系。借鉴由增广福尔曼曲率刻画的高阶结构，我们构建了将每条边的环计数与端点度相结合的边曲率轮廓，用于增强图输入。我们引入了一个 RicciMP 层，以便对这两种机制进行理论与实证的比较。在一个规模不断增长、节点度固定的连通图族上，我们证明：利用三角形计数对边进行加权，可以使两跳滤波器在保持社区信号的同时减少社区内部的噪声。然而，任何保持该信号的单位游走标量多项式滤波器，都必须至少留下一条噪……

    arXiv:2612.16705v1 Announce Type: new  Abstract: Graph neural networks can exploit edge geometry both to enrich their input features through encodings and to guide message propagation. The former is a model-agnostic data augmentation step; the latter incorporates this structure into the network architecture. We investigate how these mechanisms compare and complement one another. Drawing on the higher-order structures characterized by augmented Forman curvature, we construct edge curvature profiles combining per-edge cycle counts with endpoint degrees to augment graph inputs. We introduce a RicciMP layer to enable theoretical and empirical comparisons of the two mechanisms. On a growing family of connected graphs with fixed degree, we show that weighting edges using triangle counts enables a two-hop filter to reduce within-community noise while preserving the community signal. Any scalar polynomial filter of the unit walk that preserves this signal, however, must leave at least one nois
    
[^82]: 证据不足时，决策模型会“自信地犯错”，而“决策汇”可以修复这一问题

    Under Insufficient Evidence, Decision Models Become Confidently Wrong, and a Decision Sink Fixes It

    [https://arxiv.org/abs/2612.16699](https://arxiv.org/abs/2612.16699)

    论文发现决策模型在上下文证据不足时会因softmax操作而“自信地犯错”，并提出一种不依赖上下文证据的额外“决策汇”选项，当证据缺失时模型会将概率转移给它，从而有效标记并修复这一问题。

    

    近年来，基础决策模型被提出作为大语言模型（LLM）在需要结构化输出场景下的快速、廉价且可靠的替代方案。对于任何给定问题，决策模型会为每个答案选项提供一个概率分数，并且据称这些分数是经过校准的。然而与之相反，我们发现当所提供的上下文不足以回答问题时，这些模型会变得“自信地错误”。我们将该问题追溯到对选项进行的softmax操作：一旦上下文中的证据缺失，即使微小的差异也可能变得具有决定性，从而使输出分布发生倾斜。为解决此问题，我们提出了“决策汇”：一个额外的选项，其分数不依赖于上下文中的证据。当证据被破坏或缺失时，模型会将更大的概率质量分配给该选项，从而标记出潜在问题。在3个模型和11个数据集上的实证实验表明，添加这样一个选项只会轻微影响（摘要内容在此处被截断）。

    arXiv:2612.16699v1 Announce Type: new  Abstract: Recently, foundational decision models have been proposed to be fast, cheap, and reliable alternatives to LLMs for cases requiring structured outputs. For any given question, decision models provide a probability score for each answer option, and it is claimed that these scores are calibrated. To the contrary, we find that when the supplied context is insufficient to answer the question, they become confidently wrong. We trace this issue back to the softmax over the options. Once the evidence in the context is dropped, even small differences can become decisive and tilt the output distribution. To address this, we propose a decision sink: one extra option whose score does not depend on the evidence in the context. Once the evidence is corrupted or dropped, the model allocates greater mass to this option, flagging potential issues. Empirically, across 3 models and 11 datasets, we find that adding such an option only mildly affects the cas
    
[^83]: 基于RADAR-MDD研究中可穿戴设备数据预测抑郁症状严重程度的XGBoost模型的开发与内部验证

    Development and internal validation of an XGBoost model for predicting depressive symptom severity using wearable data in RADAR-MDD

    [https://arxiv.org/abs/2612.16689](https://arxiv.org/abs/2612.16689)

    该研究基于RADAR-MDD队列开发并内部验证了利用Fitbit可穿戴数据预测抑郁症状严重程度的XGBoost模型，发现包含近期PHQ-8评分的模型预测性能始终优于仅使用可穿戴特征的模型，表明可穿戴数据在临床信息基础上的增量预测价值有限。

    

    可穿戴设备可能有助于抑郁症的监测，但其超越临床信息之外的增量预测价值尚不明确。我们旨在预测每两周一次的抑郁症状严重程度，并评估Fitbit衍生特征能否在基线特征和近期症状评分之外提升预测效果。RADAR-MDD研究中465名复发性重度抑郁症参与者的数据提供了7362个符合条件的两周观察窗口。抑郁症状采用8项患者健康问卷（PHQ-8）进行测量。Fitbit的活动、心率、步数和睡眠特征在14天内进行汇总。研究采用分组嵌套交叉验证评估了使用可穿戴、基线和近期PHQ-8特征不同组合的XGBoost模型。包含最新可得PHQ-8评分的模型始终表现出比仅使用可穿戴设备衍生特征的模型更好的预测性能和校准度（例如，使用所有通过……）

    arXiv:2612.16689v1 Announce Type: new  Abstract: Wearable devices may support monitoring of depression, but their incremental predictive value beyond clinical information is unclear. We aimed to predict fortnightly depressive symptom severity and assess whether Fitbit-derived features improve prediction beyond baseline characteristics and recent symptom scores. Data from 465 participants with recurrent major depressive disorder in RADAR-MDD contributed 7362 eligible fortnightly windows. Depressive symptoms were measured using the 8-item Patient Health Questionnaire (PHQ-8). Fitbit activity, heart rate, step and sleep features were aggregated over 14 days. XGBoost models using different combinations of wearable, baseline and recent PHQ-8 features were evaluated using grouped nested cross-validation. Models that included the latest available PHQ-8 score consistently showed better predictive performance and calibration than models using wearable-derived features alone (e.g., using all pas
    
[^84]: 多物理信息神经网络实现质子交换膜水电解中可靠的氢气流量预测

    Multi-physics-informed neural networks enable reliable hydrogen-flow prediction in proton exchange membrane water electrolysis

    [https://arxiv.org/abs/2612.16685](https://arxiv.org/abs/2612.16685)

    本研究提出将法拉第定律等电化学原理嵌入神经网络训练的多物理信息神经网络框架，显著提升了质子交换膜水电解中氢气流量预测的准确性与可靠性。

    

    通过质子交换膜水电解（PEMWE）生产绿氢（GH2）对低碳能源系统具有重要意义，然而在不同运行条件和电解槽配置下，准确预测氢气（H2）产出仍然具有挑战性。传统的数据驱动神经网络虽能学习非线性关系，但并未显式纳入支配氢气生成的电化学原理。本研究基于实验获得的PEMWE数据集，开发了一个用于氢气流量预测的多物理信息神经网络框架。该框架在训练过程中纳入了两个物理引导目标：利用法拉第定律分别从直接电流、以及从电流密度和电极面积估算的氢气产量。该框架采用多层感知机（MLP）和一维卷积神经网络（1DCNN）两种架构。其可靠性通过独立测试、5折交叉验证等方法进行评估。

    arXiv:2612.16685v1 Announce Type: cross  Abstract: Green hydrogen (GH2) production through proton exchange membrane water electrolysis (PEMWE) is important for low-carbon energy systems, yet accurate hydrogen (H2) output prediction remains challenging across diverse operating conditions and cell configurations. Conventional data-driven neural networks learn nonlinear relationships but do not explicitly incorporate the electrochemical principles governing H2 generation. This study develops a multi-physics-informed neural network (Multi-PINN) framework for H2-flow prediction using an experimentally derived PEMWE dataset. Two physics-guided targets are incorporated during training: H2 production estimated using Faraday's law from direct current and from current density and electrode area. The framework employs multilayer perceptron (MLP) and one-dimensional convolutional neural network (1DCNN) architectures. Reliability is evaluated using independent testing, 5-fold cross-validation, resi
    
[^85]: TFPP-LLM：面向基于大语言模型的拓扑无关移动流量预测的时频多尺度补丁方法

    TFPP-LLM: Temporal-Frequency Poly-Scale Patching for LLM-Based Topology-Agnostic Mobile Traffic Forecasting

    [https://arxiv.org/abs/2612.16676](https://arxiv.org/abs/2612.16676)

    提出基于大语言模型的TFPP-LLM框架，通过在多个亚日尺度上构建匹配的时频补丁并采用跨分支对齐的时间查询混合注意力机制进行融合，使无法获取网络拓扑信息的运营商也能实现精准的移动流量预测。

    

    不拥有底层网络的容量规划者，例如共享基站的运营商和虚拟运营商，必须基于聚合的历史数据来预测流量，而网络的拓扑结构、路由关系和基站元数据均被隐藏。在这种拓扑无关的场景下，预测器必须从无拓扑信息的输入中捕捉多尺度变化和周期性结构。然而，现有的预测器要么在不同分辨率下建模时间模式，要么结合频率表示，但均未能跨尺度对齐局部时频结构，也未能利用通信领域的上下文信息。我们提出了TFPP-LLM，一种基于大语言模型（LLM）的预测器，它在多个亚日（sub-daily）时间尺度上构建匹配的时间与频谱补丁，并通过带跨分支对齐的时间查询混合注意力机制将其融合。重编程注意力机制通过词表衍生的潜在空间对融合后的表示进行映射（摘要在此处截断）。

    arXiv:2612.16676v1 Announce Type: new  Abstract: Capacity planners that do not own the underlying network, such as operators sharing base stations and virtual operators, must forecast traffic from aggregated histories, while topology, routing relationships, and base-station metadata are withheld. Under this topology-agnostic regime, a forecaster must capture multi-scale variation and periodic structure from topology-free inputs. Existing forecasters, however, either model temporal patterns at different resolutions or combine frequency representations without aligning local temporal-frequency structures across scales or exploiting communication-domain context. We present TFPP-LLM, a large language model (LLM)-based forecaster that constructs matched temporal and spectral patches at multiple sub-daily scales and integrates them through temporally queried hybrid attention with cross-branch alignment. Reprogramming attention maps the fused representations through vocabulary-derived latent 
    
[^86]: 让弱模型来评判：面向多模态电商相关性的免标注过程奖励

    Let the Weak Judge: Annotation-Free Process Rewards for Multimodal E-commerce Relevance

    [https://arxiv.org/abs/2612.16666](https://arxiv.org/abs/2612.16666)

    提出WISE-GRPO，一种免标注的过程奖励方法：通过遮蔽答案、让独立的弱模型委员会仅凭推理前缀中的证据来恢复真实标签，从而奖励真正基于跨模态证据的推理，抑制GRPO中的词汇捷径与牵强关联。

    

    仅有结果奖励的强化学习虽然能提升最终标签的准确率，却无法使判别性的多模态推理真正建立在证据之上。在标签空间较小的任务中，GRPO可能利用词汇捷径并编造牵强关联：即在没有跨模态证据链支持的情况下，通过修辞上看似合理的联系来达到目标标签。过程奖励模型（PRM）原则上可以解决这一问题，但通常需要代价高昂的步骤级标注，且在评估训练分布之外的策略轨迹时可能评分失误。我们提出WISE-GRPO，一种基于证据可恢复性的免标注过程奖励方法。在每个中间步骤，我们遮蔽策略模型预先给出的答案，并让一个独立的弱模型委员会从推理前缀继续生成。只有当该前缀所包含的证据足以让委员会恢复出真实标签时，该前缀才获得奖励。答案优先的策略与思考优先的评估器共同防止答案泄露……

    arXiv:2612.16666v1 Announce Type: new  Abstract: Outcome-only reinforcement learning can improve final-label accuracy without making discriminative multimodal reasoning evidence-grounded. In tasks with a small label space, GRPO can exploit lexical shortcuts and fabricate forced associations: rhetorically plausible links that reach a target label without a supporting cross-modal evidence chain. Process reward models (PRMs) address this problem in principle, but usually require costly step-level annotations and can mis-score policy traces outside their training distribution. We propose WISE-GRPO, an annotation-free process reward based on evidence recoverability. At each intermediate step, we mask the policy's upfront answer and ask an independent weak-model committee to continue from the reasoning prefix. The prefix is rewarded only when the evidence it contains lets the committee recover the ground-truth label. An answer-first policy and a think-first evaluator prevent answer leakage, 
    
[^87]: UnWSP：通过权重空间编程发现概念遗忘干预方法

    UnWSP: Discovering Concept Unlearning Interventions through Weight-Space Programming

    [https://arxiv.org/abs/2612.16657](https://arxiv.org/abs/2612.16657)

    UnWSP是一个无需梯度的框架，利用大型语言模型通过权重空间编程自主发现文本到图像扩散模型的概念遗忘干预方法，反馈引导的探索使擦除与保留的调和平均值大幅提升。

    

    文本到图像扩散模型中的概念遗忘需要确定在何处进行干预以及如何修改模型，同时保持非目标能力。现有方法将这些决策编码在人工设计的编辑算法中。我们研究了大型语言模型（LLM）能否通过权重空间编程自主发现此类干预。我们提出了UnWSP，这是一个无需梯度的框架，其中编辑器（Editor）构建可执行的权重编辑程序，测试器（Tester）根据生成的图像提供行为反馈。在Stable Diffusion v1.4上进行对象、艺术风格和NSFW概念遗忘的实验中，基于反馈引导的探索相比无反馈变体显著提升了擦除与保留能力的调和平均值，对象概念从27.5提升至81.8，NSFW概念从20.0提升至79.1。分析揭示了在token嵌入和交叉注意力投影中反复出现的干预模式、词汇抑制捷径，以及一种负面（原文在此处截断）

    arXiv:2612.16657v1 Announce Type: cross  Abstract: Concept unlearning in text-to-image diffusion models requires identifying where to intervene and how to modify the model while preserving non-target capabilities. Existing approaches encode these decisions in human-designed editing algorithms. We investigate whether large language models (LLMs) can autonomously discover such interventions through weight-space programming. We introduce UnWSP, a gradient-free framework in which an Editor constructs executable weight-editing programs and a Tester provides behavioral feedback from generated images. Across object, artistic-style, and NSFW concept unlearning on Stable Diffusion v1.4, feedback-guided exploration improves the harmonic mean of erasure and retention over a no-feedback variant, from 27.5 to 81.8 for objects and from 20.0 to 79.1 for NSFW concepts. Analysis reveals recurring interventions in token embeddings and cross-attention projections, lexical suppression shortcuts, and a neg
    
[^88]: 基于状态依赖探索与锯齿形探测的单观测无梯度优化的稳定化与加速

    Stabilization and Acceleration of Single-Observation Gradient-Free Optimization via State-Dependent Exploration and Zig-Zag Probing

    [https://arxiv.org/abs/2612.16645](https://arxiv.org/abs/2612.16645)

    该论文通过引入状态依赖的探索增益解决了单观测SPSA（1SPSA）可能发散的问题，实现了从任意初始条件出发的稳定收敛，并通过具有记忆的锯齿形探索降低估计协方差，从而加速无梯度优化的收敛。

    

    同时扰动随机逼近（SPSA）是由Spall提出的一种无梯度优化方法。其单观测版本（1SPSA）是在每次函数评估都是对运行中系统进行一次新实验时的自然选择。两个障碍限制了它的使用：现有理论假设估计值是有界的，并且随着探索增益ε的减小，估计值的方差会增大。本文消除了这两个障碍。(i) 稳定化：当探索增益不依赖于估计值时，即使对于二次目标函数，1SPSA也可能发散；而状态依赖的探索增益能够保证从任意初始条件收敛。(ii) 一项权衡：对于一般的马尔可夫探索序列，本文以ε的主导阶识别出Polyak-Ruppert协方差与渐近偏差。具有记忆的探索（例如锯齿形探索）将协方差从ε^阶（摘要原文在此处截断）……

    arXiv:2612.16645v1 Announce Type: cross  Abstract: Simultaneous perturbation stochastic approximation (SPSA) is an approach to gradient-free optimization introduced by Spall. The single-observation version, 1SPSA, is the natural choice when each function evaluation is a new experiment on a running system. Two obstacles limit its use: existing theory assumes that the estimates are bounded, and the variance of the estimates grows as the exploration gain $\varepsilon$ is reduced. This paper removes both. (i) Stabilization: with an exploration gain that does not depend on the estimates, 1SPSA may diverge, even for a quadratic objective, while a state-dependent exploration gain ensures convergence from every initial condition. (ii) A tradeoff: for a general Markovian exploration sequence, the Polyak-Ruppert covariance and the asymptotic bias are identified to leading order in $\varepsilon$. Exploration with memory, such as zig-zag exploration, reduces the covariance from order $\varepsilon^
    
[^89]: LoRA 合并中的隐式正交路由

    Implicit Orthogonal Routing in LoRA Merging

    [https://arxiv.org/abs/2612.16644](https://arxiv.org/abs/2612.16644)

    提出免梯度方法 SLR-Merge，利用被各任务适配器忽略的输入方向作为隐式线性滤波器，将多个任务 LoRA 合并为任意目标秩的单个 LoRA，在静态单 LoRA 合并中达到最先进性能。

    

    低秩适配方法使得为多个不同任务对语言模型进行微调变得低成本，但服务所有这些适配器需要存储每个适配器并为每个请求进行路由。将它们合并为一个静态 LoRA 可以消除这种开销，然而现有的合并方法在任务数量增加时会损失精度。我们分析了这种干扰问题，并展示了激活空间 Gram 合并如何通过将每个单独适配器都忽略的输入方向用作隐式线性滤波器来解决这一问题，同时将其更新保持在共享的输出空间内。基于这一分析，我们提出了 SLR-Merge，这是一种免梯度方法，它通过提示词和简短的自生成答案进行校准，并直接在该输出空间中压缩为任意目标秩的单个 LoRA。在三个语言模型和十二个任务上，SLR-Merge 在静态单 LoRA 合并中实现了最先进的性能，优于免数据的动态路由方法，同时接近为每个任务单独部署适配器的效果。

    arXiv:2612.16644v1 Announce Type: cross  Abstract: Low-Rank Adaptation (LoRA) makes it cheap to fine-tune a language model for many separate tasks, but serving all those adapters requires storing every adapter and routing each request. Merging them into one static LoRA removes this overhead, yet existing mergers lose accuracy as more tasks are added. We analyze this interference and show how activation-space Gram merging resolves it by using input directions that every solo adapter ignores as implicit linear filters, while keeping its update inside their shared output space. From this analysis, we introduce SLR-Merge, a gradient-free method that calibrates on prompts and short self-generated answers and compresses directly in that output space into one LoRA of any target rank. Across three language models and twelve tasks, SLR-Merge achieves state-of-the-art performance for static single-LoRA merging and outperforms data-free dynamic routing, while closely approaching separate per-task
    
[^90]: PhAIL：基于第一性原理的真机策略基准测试框架

    PhAIL: Real-Robot Policy Benchmarking from First Principles

    [https://arxiv.org/abs/2612.16633](https://arxiv.org/abs/2612.16633)

    PhAIL是一个基于第一性原理的闭环真机基准测试框架，通过L2正则化加性对数几率模型将策略能力与任务复杂度、会话变化分离，在稀疏不均衡的运行中产生校准的完成率和置信区间，并利用主动调度器高效选择后续测试任务。

    

    在快速反应策略、慢思考语言模型和人类遥操作者之间对物理AI进行基准测试面临一个实际的三难困境：固定的任务套件在添加新任务时需要重新运行所有先前模型；成对竞技场会丢弃平局结果，并输出漂移的Elo分数而非任务完成率；原始平均值则会将策略能力与幸运的任务或会话抽取混淆。我们从第一性原理出发解决这一问题，提出了一个闭环的真机基准测试框架，并部署为PhAIL。通过在共享的桌面装置上运行多策略批次，一个L2正则化的加性对数几率模型将策略能力与任务复杂度及会话变化分离开来，在稀疏、不均衡的运行条件下产生经过校准的任务完成率和95%置信区间——即使各策略在不同技能上各有专长。利用这些不确定性估计，一个主动调度器通过最大化（信息增益）来选择下一步要运行的任务和策略子集……

    arXiv:2612.16633v1 Announce Type: cross  Abstract: Benchmarking physical AI across fast reactive policies, slow-thinking language models, and human teleoperators faces a practical trilemma: fixed task suites require re-running every prior model when tasks are added, pairwise arenas discard tied runs and output shifting Elo scores instead of task completion rates, and raw averages confound policy skill with lucky task or session draws. We address this from first principles with a closed-loop real-robot benchmarking framework, deployed as PhAIL (https://phail.ai). By running multi-policy batches on shared tabletop setups, an $L_2$-regularized additive log-odds model separates policy capability from task complexity and session variation, producing calibrated completion rates and 95% confidence intervals across sparse, unequal runs -- even when policies specialize across skills. Using those uncertainty estimates, an active scheduler selects which task and policy subset to run next by maxim
    
[^91]: 失效通道排除是网络剪枝方法的全部所需

    Failure Channel Exclusion is All Network Pruning Methods Need

    [https://arxiv.org/abs/2612.16624](https://arxiv.org/abs/2612.16624)

    提出失效通道排除（FCE）策略，通过监测各层激活输出并移除持续输出零的组件，在不影响精度的前提下为CNN等多种视觉模型实现结构剪枝。

    

    近年来关于网络剪枝的研究表明，视觉模型能够在不损害性能的前提下消除大量参数。然而，现有的剪枝方法仍然受制于静态的通道重要性评估，无法捕捉每一层的输出行为。因此，本文设计了一种新颖的失效通道排除（Failure Channel Exclusion, FCE）策略，通过监测网络每一层的输出来提升剪枝方法的性能。具体而言，我们首先对网络各层的激活输出进行分析，然后将其分为三类：全零、非零和混合（零/非零交替），最后移除持续输出零的组件，从而能够在不影响精度的情况下移除模型结构。基于该策略，我们提出了一个适用于多种视觉模型（包括卷积神经网络（CNN）等）的剪枝框架。

    arXiv:2612.16624v1 Announce Type: cross  Abstract: Recent research on network pruning has shown that visual models can eliminate a large number of parameters without compromising performance. However, the existing pruning methods still struggle with static channel importance assessments that fail to capture output behavior of each layer. In this paper, thus, we design a novel Failure Channel Exclusion (FCE) strategy by monitoring output of each layer for the network pruning methods to improve their performances. Specifically, we first performed an analysis of the activation outputs at each layer of the network, and then classified them into three categories: all-zero, non-zero, and mixed (zero/non-zero alternation), and finally removed components that consistently output zero, which allows removing model structure without affecting accuracy. Based on this strategy, we propose a pruning framework suitable for a variety of visual models, including convolutional neural networks (CNNs) and
    
[^92]: SAFE：基于频谱锚点引导流匹配的时间序列异常检测增强方法

    SAFE: Enhancing Time Series Anomaly Detection with Spectral-Anchor Guided Flow Matching

    [https://arxiv.org/abs/2612.16613](https://arxiv.org/abs/2612.16613)

    SAFE提出了一种即插即用增强框架，通过频谱锚点引导的流匹配将频谱规律与不规则时间波动分离建模，从而提升时间序列异常检测性能。

    

    尽管基于重构的方法在时间序列异常检测中占主导地位，但它们对确定性重构的依赖往往将频谱锚点规律性与不规则的时间波动耦合在同一重构模型中，未能充分考虑二者各自独特的结构特性和动态行为。为解决这一问题，我们提出了SAFE（频谱锚点引导流匹配增强），这是一个即插即用的时间序列异常检测增强框架。SAFE复用原始检测器来重构频谱锚点，并提取主导频谱语义作为条件引导。基于该引导，一个轻量级的频谱动力学生成分支在频率增强的时间表示上建模频谱动力学，同时频谱波动掩码自适应地定义观测与再生区域。这一设计产生了互补的异常证据：频谱锚点分支捕获……

    arXiv:2612.16613v1 Announce Type: new  Abstract: While reconstruction-based methods dominate time series anomaly detection, their reliance on deterministic reconstruction often couples spectral-anchor regularities and irregular temporal fluctuations within the same reconstruction model, failing to sufficiently account for their distinct structural properties and dynamic behaviors.To address this, we propose SAFE (Spectral-Anchor guided Flow matching Enhancement), a plug-and-play enhancement framework for time series anomaly detection. SAFE reuses the original detector to reconstruct spectral anchors and extract dominant spectral semantics as conditional guidance.Built upon this guidance, a lightweight spectral-dynamics generation branch models spectral dynamics over frequency-enhanced temporal representations, while spectral fluctuation masking adaptively defines observation and regeneration regions. This design yields complementary anomaly evidence: the spectral-anchor branch captures
    
[^93]: 基于树回归中Shapley值的快速变分推断

    Fast variational inference for Shapley values in tree-based regression

    [https://arxiv.org/abs/2612.16586](https://arxiv.org/abs/2612.16586)

    本文提出了针对层次马蹄回归模型的快速随机变分推断算法，结合基于树的预测变量与阈值处理技术，实现对预测规则集成的高效贝叶斯估计，从而快速计算Shapley值并增强可解释预测中特征效应的推断能力。

    

    随机变分推断（SVI）为大型数据集提供了快速、近似的贝叶斯推断。我们为层次马蹄回归模型开发了SVI方法，并采用基于树的预测变量以捕捉非线性关系和交互作用。我们引入了阈值处理机制，使得对影响力更强的预测变量的估计更加准确，并产生更优的系数及其方差的估计量。我们解决了批处理和阈值处理所带来的收敛挑战，同时为二元结果和事件时间结果提供了相应的解决方案。我们的具体研究动机源于预测规则集成（prediction rule ensembles）的估计，该方法已被证明能够快速计算Shapley值。结合快速贝叶斯估计，这大大增强了对可解释预测中特征效应的推断能力。在模拟研究中，我们证明了所提出的算法近似地保留了Gibbs采样的良好推断性质。

    arXiv:2612.16586v1 Announce Type: cross  Abstract: Stochastic Variational Inference (SVI) provides fast, approximate Bayesian inference on large datasets. We develop SVI for hierarchical horseshoe regression models, with tree-based predictors to allow for non-linearities and interactions. We incorporate thresholding, so that estimation is more accurate for predictors that are more influential, and produce better estimators of the coefficients and their variance. We address the convergence challenges introduced by batching and thresholding, and also provide solutions for binary and time-to-event outcomes. Our specific motivation stems from the estimation of prediction rule ensembles, which have been shown to allow fast computation of Shapley values. Coupled with fast Bayesian estimation, this strongly enhances inference on features' effects for interpretable prediction. In simulations, we show that our proposed algorithm approximately retains the good inferential properties of Gibbs sam
    
[^94]: CDO：面向自适应多任务轨迹生成的条件变形算子

    CDO: Conditioning Deformation Operators for Adaptive Multi-Task Trajectory Generation

    [https://arxiv.org/abs/2612.16581](https://arxiv.org/abs/2612.16581)

    提出CDO（条件变形算子），让网络在无任务标签监督、无需生成任务令牌的情况下，通过学习持续变形条件信号的几何形状，实现跨任务自适应的多任务轨迹生成。

    

    多任务轨迹生成是机器人领域的一项基础性挑战，因为现实世界中的机器人必须执行复杂的行为序列，例如探索、导航和动态避障。然而，可用于此任务的离线数据大多是不相连的单任务片段，缺乏任何多任务切换标注，且穷尽式地收集覆盖任务随机组合的数据集并不现实。现有方法先推断任务，然后在专用策略之间进行切换，或将推断出的任务令牌输入多任务策略，因此依赖于任务标签，并将任务视为相互排斥的。我们转而让网络自身学习跨任务的自适应能力，既不需要任务标签监督，也不产生供下游生成器使用的任务令牌。我们将多任务轨迹生成建模为条件变形问题，通过学习到的算子持续地重塑条件信号的几何形状……

    arXiv:2612.16581v1 Announce Type: cross  Abstract: Multi-task trajectory generation is a fundamental challenge in robotics, as real-world robots must execute complex sequences of behaviors such as exploration, navigation, and dynamic obstacle avoidance. Yet the offline data available for this are mostly disjoint single-task fragments that lack any multi-task switching annotations, and exhaustively collecting datasets that cover the random combinations of tasks is impractical. Existing approaches infer the task and then switch among specialized policies or feed an inferred task token to a multi-task policy, thus depending on task labels and treating tasks as mutually exclusive. We instead make the network itself learn to adapt across tasks, without task-label supervision and without producing a task token to feed a downstream generator. We cast multi-task trajectory generation as conditioning deformation, continuously reshaping the geometry of the conditioning signal through a learned o
    
[^95]: REUSE：面向任务条件化手内操作的重抓取

    REUSE: REgrasping for USE in Task-Conditioned In-Hand Manipulation

    [https://arxiv.org/abs/2612.16579](https://arxiv.org/abs/2612.16579)

    提出了 REUSE 框架，通过微调视觉-语言模型判断当前抓取姿势是否适配指定工具用途，并结合强化学习策略实现手内重抓取。

    

    灵巧手在拿起工具后可以改变握持方式，而工具的使用往往正需要如此：为敲击而抓起的羊角锤必须先在手内旋转才能撬物，闭合的剪刀必须先张开才能裁剪，橡皮端朝前握持的铅笔必须先翻转才能书写。面向任务的抓取在拿起前一次性选定抓取姿势；手内重定向则直接给定目标姿态。两者都无法判断手中已有的抓取姿势是否适配被指令的使用方式。我们研究任务条件化的手内重抓取：给定使用方式和当前抓取状态，判断该抓取是否可供该使用，若不能，则在手内改变它。我们提出了 REUSE（面向使用的重抓取）以及一个包含三种工具的仿真基准。一个在由仿真器谓词标注的抓取状态上微调的视觉-语言模型（VLM），从第三人称视角和腕部视角做出判断；强化学习教师策略从最终使用倒序链接，执行抓取、重抓取……

    arXiv:2612.16579v1 Announce Type: cross  Abstract: A dexterous hand can change how it holds a tool after picking it up, and tool use often requires it: a claw hammer picked for striking must be rotated in the hand before it can pry, closed scissors must be opened before cutting, and a pencil held eraser-end forward must be flipped before writing. Task-oriented grasping chooses a grasp once, before the pick; in-hand reorientation is given its goal. Neither judges whether the grasp already in the hand fits the instructed use. We study task-conditioned in-hand regrasping: given the use and the current grasp, judge whether the grasp affords the use, and if not, change it in hand. We present REUSE (REgrasping for USE) and a simulated benchmark with three tools. A vision-language model (VLM), fine-tuned on grasp states labeled by simulator predicates, makes the judgment from a third-person and a wrist view; reinforcement-learning teachers, chained backward from the final use, pick, regrasp, 
    
[^96]: 面向推荐系统的开放式自主模型研究

    Open-Ended Autonomous Model Research for Recommendation Systems

    [https://arxiv.org/abs/2612.16576](https://arxiv.org/abs/2612.16576)

    本文提出 RECTHRY，一个由明确假设驱动、以试验分数作为证据的三层级自主研究智能体，用于推荐系统的开放式模型研发，克服了标量分数信号混淆想法质量与实现细节的缺陷。

    

    我们提出了 RECTHRY（推荐三层假设驱动研究系统），这是一个用于推荐系统开放式模型开发的自主智能体。大多数 LLM 研究智能体由标量搜索信号驱动，这些信号决定搜索是否在取得进展以及接下来探索什么。然而，推荐模型的试验成本高昂，且单一分数将底层想法与其实现、训练配置和评估噪声混为一谈：低分可能掩盖一个有前景的想法，而高分也未必代表真正的提升。与此不同，RECTHRY 由明确的假设驱动，试验分数作为证据来加强或削弱它们所检验的假设。它将搜索组织为三个层级：关于性能瓶颈的假设、描述具体干预措施的想法，以及将实现与训练配置配对的可执行候选方案。为克服训练时间瓶颈，RECTHRY 以分批循环的方式运行

    arXiv:2612.16576v1 Announce Type: new  Abstract: We present RECTHRY (Recommendation Three-tier Hypothesis-driven Research system), an autonomous agent for open-ended model development in recommender systems. Most LLM research agents are driven by scalar search signals that dictate whether search is progressing and what to explore next. Yet recommender-model trials are costly, and a score conflates the underlying idea with its implementation, training configuration, and evaluation noise: a low score can obscure a promising idea, while a high score need not indicate a genuine gain. RECTHRY is instead driven by explicit hypotheses, where trial scores serve as evidence to strengthen or weaken the hypotheses they test. It organizes search into three tiers: hypotheses about performance bottlenecks, ideas describing concrete interventions, and executable candidates pairing implementations with training configurations. To overcome the training-time bottleneck, RECTHRY runs in a batch-wise loop
    
[^97]: AgeSafer：面向儿童的值得信赖推荐系统中用户兴趣与适龄调节的对齐

    AgeSafer: Aligning Interests and Age-appropriate Regulation in Child-oriented Trustworthy Recommendation Systems

    [https://arxiv.org/abs/2612.16555](https://arxiv.org/abs/2612.16555)

    AgeSafer是一个模型无关的儿童安全推荐框架，通过构建年龄感知用户画像、基于年龄与风险检索安全规则，并利用先验知识训练伪样本生成器进行数据增强，从而在用户兴趣与适龄调节之间实现对齐。

    

    随着各类平台上的推荐系统吸引着日益年轻的用户群体，将用户兴趣与适龄调节相对齐已变得至关重要。然而，现有方法主要针对高风险物品设计过滤策略，而非利用先验知识充分探索用户对未交互物品的偏好，导致用户兴趣与适龄调节之间存在差距。为了解决这一问题，我们提出了AgeSafer，这是一种新颖的模型无关框架，通过适龄调节引导的数据增强实现年龄感知的安全推荐。具体而言，AgeSafer从最近的交互中构建年龄感知的用户画像，并根据用户的年龄、偏好线索和候选物品的风险检索相关的安全规则。此外，利用这些先验知识训练伪样本生成器，以联合评估未交互用户-物品对的偏好相关性与适龄性。

    arXiv:2612.16555v1 Announce Type: new  Abstract: With recommendation systems on various platforms attracting an increasingly young user base, aligning user interests with age-appropriate regulation has become critical. However, existing approaches mainly devise filtering strategies for high-risk items, rather than leveraging prior knowledge to sufficiently explore user preferences for un-interacted items, leaving a gap between user interests and age-appropriate regulation. To address this issue, we propose AgeSafer, a novel model-agnostic framework for age-aware safe recommendation via age-appropriate regulation-guided data augmentation. Specifically, AgeSafer constructs an age-aware user profile from recent interactions and retrieves relevant safety rules based on the user's age, preference cues, and candidate-item risks. Furthermore, a pseudo-sample generator is trained using this prior knowledge to jointly evaluate preference relevance and age appropriateness for un-interacted user-
    
[^98]: 储备池能计算什么？从量子动力学中揭示计算结构

    What can a reservoir compute? Revealing computational structure from quantum dynamics

    [https://arxiv.org/abs/2612.16542](https://arxiv.org/abs/2612.16542)

    该论文提出了一个名为“分级”的新框架，能够直接且精确地从量子储备池的动力学推导其计算能力（如记忆深度、输入时刻组合数和非线性程度），突破了传统依赖长轨迹统计估计的局限。

    

    量子储备池计算利用量子系统的动力学来处理时间信息。除了特定任务的基准测试之外，信息处理能力为表征储备池能计算什么提供了原则性的方法。然而，对这些能力的评估通常依赖于长轨迹的统计估计，这限制了我们对计算能力如何从物理动力学中产生的理解。在此，我们开发了一个框架，可以直接且精确地从储备池的动力学推导其计算能力。我们引入了“分级”的概念，即将输入序列的函数空间划分为共享选定性质的正交扇区。分级可以探测，例如，储备池能回溯到多远的过去、它组合了多少个输入时刻，以及它的非线性程度。对于由独立输入驱动的状态仿射系统——这类系统涵盖了具有经典输入的有限维量子储备池——（摘要在此处截断）

    arXiv:2612.16542v1 Announce Type: cross  Abstract: Quantum reservoir computing harnesses the dynamics of quantum systems to process temporal information. Beyond task-specific benchmarks, information processing capacities offer a principled characterization of what a reservoir can compute. Yet, their evaluation generally relies on statistical estimates from long trajectories, limiting our understanding of how computational capabilities arise from physical dynamics. Here we develop a framework for deriving the computational capabilities of reservoirs directly and exactly from their dynamics. We introduce gradings, partitions of the space of functions of the input sequence into orthogonal sectors sharing a chosen property. Gradings probe, for instance, how far into the past a reservoir reaches, how many input times it combines, and how nonlinear it is. For state-affine systems driven by independent inputs, a class encompassing finite-dimensional quantum reservoirs with classical inputs, w
    
[^99]: ATLAS：有限上下文下流式临床对话中基于自适应选择的议程跟踪与关联

    ATLAS: Agenda Tracking and Linking through Adaptive Selection for Streaming Clinical Dialogues under Bounded Context

    [https://arxiv.org/abs/2612.16521](https://arxiv.org/abs/2612.16521)

    提出ATLAS流式框架，通过置信度路由自适应结合NLI与LLM验证，在有限上下文下对临床对话实现议程跟踪与问题-回答的精确链接，在将LLM验证调用减少约83%的同时保持链接准确率。

    

    临床对话中包含多个关注点和问题，它们会不断出现、反复出现，并且可能始终未得到解决。我们提出了ATLAS（Agenda Tracking and Linking through Adaptive Selection，通过自适应选择进行议程跟踪与关联），这是一个流式框架，能够在有限上下文下根据每句话更新结构化的议程状态。ATLAS提取类型化事件，将其与动态议程相关联，将未决问题链接到确切的回答语句或在无法确定时选择弃权，并据此判断每个议程处于未处理、已处理还是完全处理状态。置信度路由器接受高置信度的NLI（自然语言推理）候选结果，拒绝低置信度的候选结果，并仅将不确定的案例发送给大语言模型（LLM）验证器。在留出的对话数据上，置信度路由将验证器调用次数减少约83%，同时保持与对每个候选都调用验证器相当的精确链接准确率，且该结果在模型选择从未接触过的测试对话上依然成立。受控合成对话则扩充了稀疏的议程和未回答……（原文截断）

    arXiv:2612.16521v1 Announce Type: cross  Abstract: Clinical conversations contain multiple concerns and questions that emerge, recur, and may remain unresolved. We introduce ATLAS (Agenda Tracking and Linking through Adaptive Selection), a streaming framework that updates a structured agenda state from each utterance under bounded context. ATLAS extracts typed events, associates them with dynamic agendas, links open questions to exact answer utterances or abstains, and derives whether each agenda is unaddressed, addressed, or fully addressed. A confidence router accepts high-confidence NLI candidates, rejects low-confidence ones, and sends only uncertain cases to an LLM verifier. On held-out conversations, confidence routing reduces verifier calls by about 83% at exact-link accuracy comparable to calling the verifier on every candidate, and the result holds on the test conversations that model selection never touched. Controlled synthetic conversations augment sparse agenda and unanswe
    
[^100]: 解析被动与主动非平稳条件下的上下文持续学习

    Dissecting In-Context Continual Learning Under Passive and Active Non-Stationarity

    [https://arxiv.org/abs/2612.16519](https://arxiv.org/abs/2612.16519)

    该论文通过非平稳老虎机与石头剪刀布任务并结合反事实分析，系统评估了20个LLM在被动与主动非平稳环境中的上下文持续学习能力，发现最佳模型可达到贝叶斯变点基线水平且没有累积可塑性损失，但所有前沿模型都存在过时上下文导致的负迁移，且被动适应能力无法可靠迁移到主动反应式场景。

    

    大语言模型（LLM）必须在上下文中适应非平稳环境，这既包括被动的外部变化（如任务或偏好漂移），也包括智能体对变化做出反应时的主动变化。然而，前沿LLM与贝叶斯最优学习器之间还有多大差距、变化后遗憾（post-shift regret）的驱动因素是什么、以及被动适应能力能否迁移到反应式场景，这些问题仍不清楚。我们在非平稳多臂老虎机、外生重复石头剪刀布（RPS）和内生RPS三种任务上评估了20个LLM，并利用反事实方法来区分变化检测、陈旧上下文干扰以及平稳环境下的探索或推理。结果表明：最佳模型在原始历史数据上能够匹配贝叶斯变点Gittins基线，前沿模型也没有表现出累积的可塑性损失，但所有前沿模型都受到来自过时上下文的负迁移。此外，被动适应能力并不能可靠地迁移到主动动态场景：被动能力强的模型在……（原文在此处截断）

    arXiv:2612.16519v1 Announce Type: new  Abstract: Large language models (LLMs) must adapt in-context to non-stationary environments, spanning passive external shifts (drifting tasks or preferences) and active shifts as agents react to them. Yet it remains unclear how close frontier LLMs are to Bayes-optimal learners, what drives post-shift regret, and whether passive skill transfers to reactive settings. We evaluate 20 LLMs on Non-Stationary Bandit, Exogenous Repeated Rock-Paper-Scissors (RPS), and Endogenous RPS, using counterfactuals to disentangle shift detection, stale-context interference, and stationary exploration or inference. The best model matches a Bayesian change-point Gittins baseline on raw histories and frontier models show no cumulative plasticity loss, yet every frontier model suffers negative transfer from obsolete context. Moreover, passive strength does not reliably transfer to active dynamics: strong passive models can fall below a simple reactive heuristic when "wi
    
[^101]: 流模型后训练即表示分布匹配

    Flow Model Post-Training as Representation Distribution Matching

    [https://arxiv.org/abs/2612.16508](https://arxiv.org/abs/2612.16508)

    FlowRDM将流模型后训练统一表述为表示分布匹配，在特征空间中让样本匹配其奖励加权分布，无需奖励梯度即可让高奖励样本引导更新，在视觉生成与具身控制任务上达到或超越最先进方法。

    

    流模型通常使用不可微的奖励进行后训练。大多数方法独立地对样本进行加权，或让一组样本沿单一平均方向移动，忽略了样本之间的关系。我们提出FlowRDM，一个将流模型后训练表述为表示分布匹配（RDM）的统一框架。它在特征空间中将样本与其奖励加权分布进行匹配，使高奖励样本能够在无需奖励梯度的情况下引导更新。在具身控制中，它在同一访问状态下比较所采样的动作。在视觉生成和具身控制的多样化任务与基础模型上，该方法达到或超越了最先进的方法。在SD3.5-Medium和FLUX.1-dev上，它相比各自的基础模型分别将总奖励提升了59.7%和14.1%，在总奖励以及两个未参与训练的奖励模型上均优于DiffusionART和DiffusionNFT。仅使用模拟视频进行后训练，Cosmos3-Super和Cosmos3-Nan……（原文摘要在此处截断）

    arXiv:2612.16508v1 Announce Type: cross  Abstract: Flow models are often post-trained with non-differentiable rewards. Most methods weight samples independently or move a group along one mean direction, ignoring the relations among samples. We propose FlowRDM, a unified framework that formulates flow-model post-training as representation distribution matching (RDM). It matches samples to their reward-weighted distribution in feature space, letting high-reward samples guide updates without reward gradients. In embodied control, it compares actions sampled at the same visited state. Across diverse tasks and base models in visual generation and embodied control, it matches or surpasses state-of-the-art methods. On SD3.5-Medium and FLUX.1-dev, it raises total reward by 59.7% and 14.1% over the respective base models, outperforming DiffusionART and DiffusionNFT on total reward and two reward models excluded from training. Post-trained on simulated videos alone, Cosmos3-Super and Cosmos3-Nan
    
[^102]: 二维湍流扩散模型中的谱偏差：高波数重构的信噪比分析

    Spectral Bias in Diffusion Models for 2-D Turbulence: A Signal-to-Noise Analysis of High-Wavenumber Reconstruction

    [https://arxiv.org/abs/2612.16505](https://arxiv.org/abs/2612.16505)

    该论文通过将DDPM的加噪功率谱分解为信号与噪声贡献，定义了k-交叉波数 $k_c(\tau)$，从理论上解释并预测了扩散模型在二维湍流中重构高波数小尺度特征时的谱偏差，并证明更快的去噪调度会加剧重构误差。

    

    生成式模型越来越多地被用作湍流流动的替代仿真器，但它们难以重构小尺度、高波数特征，违背了这些系统的物理谱特性。针对扩散生成模型，我们从理论上解释了二维Navier-Stokes湍流的这种谱偏差。通过将去噪扩散概率模型（DDPM）的加噪功率谱分解为信号和噪声两部分贡献，我们得到了随波数和时间分辨的信噪比（SNR）。在此基础上，我们定义了k-交叉波数 $k_c(\tau)$，即在扩散步骤 $\tau$ 处信号与噪声贡献功率相等的尺度。训练好的模型按照 $k_c(\tau)$ 遍历波数的顺序来重构各波数；并且在涡量拟能级联范围内的固定波数处，更快地重构 $k_c(\tau)$ 的调度器会导致更高的重构误差。我们在对28个（模型配置）的系统扫描上验证了这些预测……（原文摘要在此处截断）

    arXiv:2612.16505v1 Announce Type: cross  Abstract: Generative models are increasingly used as surrogate emulators for turbulent flows, but they struggle to reconstruct small-scale, high-wavenumber features, violating the physical spectral properties in these systems. For diffusion generative models, we theoretically explain this spectral bias for 2-D Navier-Stokes turbulence. Decomposing the noised power spectrum of a Denoising Diffusion Probabilistic Model (DDPM) into signal and noise contributions gives a wavenumber- and time-resolved signal-to-noise ratio (SNR). From this we define the $k$-crossover wavenumber $k_c(\tau)$, the scale at which signal and noise contribute equal power at diffusion step $\tau$. The trained models reconstruct wavenumbers in the order $k_c(\tau)$ traverses them, and at a fixed wavenumber in the enstrophy-cascade range, a scheduler that reconstructs $k_c(\tau)$ more quickly results in a higher reconstruction error. We test these predictions on a sweep of 28
    
[^103]: 通过强化学习解锁组合式视觉生成

    Unlocking Compositional Visual Generation via Reinforcement Learning

    [https://arxiv.org/abs/2612.16496](https://arxiv.org/abs/2612.16496)

    Imago 提出了一个用于组合式文生图生成的在线强化学习后训练方案，通过长度分层评估套件、紧凑多模态大语言模型的零样本概率加权评分奖励，以及场景图控制的提示语语料库配合从短到长的两阶段课程学习，有效解锁了预训练 T2I 模型的组合生成能力。

    

    我们提出了 Imago，这是一种用于组合式文生图（T2I）生成的在线强化学习（RL）后训练方案。虽然在线强化学习可以解锁预训练 T2I 模型中潜在的组合生成能力，但先前的工作主要集中在策略目标上，而对评估、奖励、提示语语料库和采样生成等环节的探索不足。我们首先审计了现有的基准测试和美学指标，构建了一个按长度分层的评估套件，并配备了独立的视觉吸引力指标。在这一受控协议下，基于偏好训练的奖励可能引发奖励作弊；而有效的方法是使用紧凑的多模态大语言模型（MLLM）进行零样本概率加权评分，该方法在无需更大骨干网络的情况下优于偏好训练奖励和提示似然奖励。我们将提示语语料库视为强化学习的环境，构建了由场景图控制的语料库，并展示了从短到长的两阶段课程学习优于

    arXiv:2612.16496v1 Announce Type: cross  Abstract: We introduce Imago, an online reinforcement learning (RL) post-training recipe for compositional text-to-image (T2I) generation. While online RL can unlock latent compositional capability in pretrained T2I models, prior work centers on policy objectives and leaves evaluation, rewards, prompt corpora, and rollout sampling insufficiently explored. We first audit existing benchmarks and aesthetic metrics to build a length-stratified evaluation suite with an independent visual-appeal metric. Under this controlled protocol, preference-trained rewards may induce reward hacking; what works instead is zero-shot probability-weighted scoring (ProbScore) from a compact multimodal LLM (MLLM), which outperforms preference-trained and prompt-likelihood rewards without requiring larger backbones. Treating the prompt corpus as the RL environment, we construct scene-graph-controlled corpora and show that a two-stage short-to-long curriculum outperforms
    
[^104]: 基础模型的标签高效少样本适配

    Label-Efficient Few-Shot Adaptation of Foundation Models

    [https://arxiv.org/abs/2612.16493](https://arxiv.org/abs/2612.16493)

    该论文系统评估了三个视网膜基础模型与两个通用视觉编码器在低标注量OCT少样本分类中的表现，比较了原型分类器、线性探针、k近邻和最后块微调四种适配策略在OCTDL和OCTID数据集上的效果。

    

    针对光学相干断层成像（OCT）分类的预训练视觉编码器少样本适配研究仍然不足，尤其是在每个疾病类别仅有少量标注扫描图像可用的情况下。视网膜基础模型提供了可复用的眼科表征，但目前尚不清楚低标注量的OCT分类更适合通过更新模型参数来解决，还是通过利用冻结特征空间的几何结构来解决。在本工作中，我们评估了三个视网膜领域基础模型（RETFound、VisionFM、UrFound）和两个通用视觉编码器（ImageNet ViT-B和DINOv2）的冻结表征，并比较了四种适配策略：最近质心原型分类器、线性探针、k近邻分类器以及最后一块微调。所有方法均在两个OCT数据集（OCTDL和OCTID）上进行评估，涵盖每个类别k ∈ {1, 2, 4, 8, 16, 32, 64}张扫描图像的多种少样本场景，并进行了十次少样本（摘要在此处被截断）

    arXiv:2612.16493v1 Announce Type: cross  Abstract: Few-shot adaptation of pretrained vision encoders for optical coherence tomography (OCT) classification remains under-researched, particularly when only a few labeled scans are available per disease class. Retinal foundation models provide reusable ophthalmic representations, yet it remains unclear whether low-label OCT classification is better addressed by updating model parameters or by exploiting the geometry of frozen feature spaces. In this work, we evaluate frozen representations of three retinal-domain foundation models (RETFound, VisionFM, UrFound) and two general-purpose vision encoders (ImageNet ViT-B and DINOv2). We compare four adaptation strategies: a nearest-centroid prototype classifier, a linear probe, a k-nearest-neighbour classifier, and last-block fine-tuning. All methods are evaluated on two OCT datasets, OCTDL and OCTID, across few-shot regimes of $k$ $ \in {1, 2, 4, 8, 16, 32, 64} $ scans per class over ten few-sh
    
[^105]: 比较 Fortran 中实现深度学习的各种方法

    Comparing approaches to deep learning in Fortran

    [https://arxiv.org/abs/2612.16490](https://arxiv.org/abs/2612.16490)

    本文系统比较了六种在 Fortran 中实现深度学习的方案——从为现有 Python 库提供跨语言接口到纯 Fortran 深度学习实现——并分析了它们各自的优势与不足。

    

    Fortran 被广泛应用于计算流体力学、等离子体物理、核工程以及天气与气候预报等领域的科学计算。由于近年来深度学习技术在成熟度和易用性上的迅猛发展，科学模型开发者越来越希望在其模型中嵌入深度学习功能。直到最近，这对 Fortran 模型开发者来说仍然是个难题，因为大多数深度学习库都是用 Python 编写的，这意味着他们必须实现语言间的互操作才能在代码中使用这些功能，从而带来巨大的开发投入和维护负担。在过去五年中，针对这一问题出现了若干解决方案，各自采用不同的技术路线，从为现有工具提供跨语言接口，到纯 Fortran 的深度学习实现。在本文中，我们对六个这样的软件包进行了比较研究，重点分析了它们各自的优势与不足。

    arXiv:2612.16490v1 Announce Type: new  Abstract: Fortran is widely used for scientific computation in domains such as computational fluid dynamics, plasma physics, nuclear engineering, and weather and climate forecasting. Due to the recent explosion in both the maturity and accessibility of deep learning techniques, scientific model developers increasingly seek to embed deep learning functionality within their models. Until recently, this has been problematic for Fortran model developers because most deep learning libraries are written in Python, meaning that they must implement language inter-operation to expose this in their codes, implying a significant effort and a maintenance burden. Several solutions to this problem have arisen in the past five years, each taking different approaches, ranging from cross-language interfaces for existing tools, to pure Fortran deep learning implementations. In this paper, we conduct a comparison study between six such packages, highlighting relativ
    
[^106]: 用于预测激光增材制造中微观组织演化的循环神经网络架构

    Recurrent Neural Network Architectures for Predicting Microstructure Evolution in Laser-Based Additive Manufacturing

    [https://arxiv.org/abs/2612.16487](https://arxiv.org/abs/2612.16487)

    本文提出了一种结合U-Net编码器-解码器与循环卷积架构（ConvLSTM和PredRNN）的多阶段时空预测框架，用于快速预测激光增材制造中的微观组织演化，从而支持基于边缘计算的在线优化与控制。

    

    对增材制造（AM）过程中的微观组织演化进行建模仍然具有挑战性、计算成本高昂且难以扩展。然而，基于前馈模型的增材制造过程在线优化与控制，尤其是那些可通过边缘计算部署的方法，需要开发计算耗时较低的微观组织预测模型。基于先进神经网络的代理模型为此提供了一种潜在的解决方案。为此，我们着重于微观组织演化的时空特性，对微观组织预测问题进行了形式化建模。本文提出了一种由U-Net编码器-解码器与循环卷积架构组成的多阶段框架，以同时捕捉空间和时间上的相关性。该时空模块采用两种广泛使用的网络进行分析：卷积长短期记忆网络和预测循环神经网络。

    arXiv:2612.16487v1 Announce Type: new  Abstract: Modeling the microstructure evolution in Additive Manufacturing (AM) processes remains challenging, computationally expensive, and difficult to scale. Nonetheless, feed-forward model based online optimization/control of the AM process, especially those deployable through edge computing, necessitates development of microstructure predictive models with a low computational time. Surrogate models based on advanced neural networks offer a potential solution. Correspondingly, we formulated the microstructure prediction problem with emphasis on the spatiotemporal characteristics of the microstructure evolution. A multi-stage framework, composed of a U-Net encoder--decoder and a recurrent convolutional architecture, is introduced to capture both the spatial and the temporal correlations. The spatiotemporal module was analyzed with two widely used networks: Convolutional LSTM (ConvLSTM) and Predictive Recurrent Neural Network (PredRNN). The mode
    
[^107]: SAFE-GAD：基于空间-频谱表征学习与频率门控评分的伪装感知图异常检测

    SAFE-GAD: Camouflage-Aware Graph Anomaly Detection with Spatial-Spectral Representation Learning and Frequency-Gated Scoring

    [https://arxiv.org/abs/2612.16459](https://arxiv.org/abs/2612.16459)

    该论文提出SAFE-GAD框架，通过空间-频谱去偏表示学习捕获社区语义与局部异质性，并结合频率门控评分机制，有效抵御异常节点的伪装行为，实现更可靠的图异常检测。

    

    图异常检测（GAD）在电子商务、社交媒体安全和金融欺诈检测等多个领域中发挥着重要作用。然而，现有的GAD方法常常被异常节点的伪装行为所误导——这些异常节点通过与相似的良性实体建立连接来融入正常社区。这种行为会使表示学习产生偏差，将异常节点向正常节点平滑，从而导致异常评分的区分度降低且不可靠。为解决这一问题，我们提出了一种面向伪装感知图异常检测的空间-频谱与频率门控学习框架（SAFE-GAD），用于学习抗伪装的节点表示并获得可靠的异常评分。具体而言，为学习抗伪装的节点表示，SAFE-GAD引入了一个空间-频谱去偏表示学习模块，以同时捕获社区语义和局部异质性，并结合精心设计的...

    arXiv:2612.16459v1 Announce Type: new  Abstract: Graph Anomaly Detection (GAD) plays an important role in various domains, such as e-commerce, social media security, and financial fraud detection. However, existing GAD methods are often misled by the camouflage behavior whereby anomalous nodes establish connections with similar benign entities to blend into normal communities. Such behavior can bias representation learning by smoothing anomalous nodes toward normal ones, making anomaly scoring less discriminative and unreliable. To address this issue, we propose a Spatial-spectral And Frequency-gated lEarning framework for camouflage-aware Graph Anomaly Detection (SAFE-GAD) to learn camouflage-resistant node representations and derive reliable anomaly scores. Specifically, to learn camouflage-resistant node representations, SAFE-GAD introduces a spatial-spectral debiased representation learning module to capture both community semantics and local heterogeneity, together with well-craft
    
[^108]: GRAND：从角色与正常性视角重新审视并缓解领域偏移，实现通用图异常检测

    GRAND: Reframing and Mitigating Domain Shift from a Role-and-Normality Perspective for Generalist Graph Anomaly Detection

    [https://arxiv.org/abs/2612.16458](https://arxiv.org/abs/2612.16458)

    该论文提出GRAND框架，从实体角色偏移与正常性流形偏移两个实体级维度重新审视跨域偏移，通过源域去偏与目标域校准的统一，实现无需重新训练即可泛化到未见图数据的通用图异常检测。

    

    通用图异常检测（GAD）旨在训练一个“一体通用”的检测器，可直接部署于多样化的未见图数据，而无需针对特定数据集进行重新训练或微调。为提升跨域泛化能力，现有方法主要刻画属性和结构层面的领域级偏移，却忽视了更直接支配异常检测的实体级偏移。为解决这一局限，我们从角色与正常性的视角，通过两个实体级维度重新审视跨域偏移：实体角色偏移与正常性流形偏移，二者分别支配着异常检测所依赖的上下文先验与正常性参照。基于这一视角，我们提出了带角色先验与正常性参照去偏的通用图异常检测框架GRAND，这是一个与骨干网络无关的框架，统一了源域去偏与目标域校准。为提升跨域泛化能力，GRAND……（原文摘要在此处截断）

    arXiv:2612.16458v1 Announce Type: new  Abstract: Generalist Graph Anomaly Detection (GAD) aims to train a single one-for-all detector that can be directly deployed on diverse unseen graphs without dataset-specific retraining or fine-tuning. To improve cross-domain generalizability, existing methods primarily characterize domain-level shifts in attributes and structure, while overlooking entity-level shifts that more directly govern anomaly detection. To address this limitation, we reframe cross-domain shift from a role-and-normality perspective through two entity-level dimensions: entity role shift and normality manifold shift, which respectively govern the contextual priors and normality references underlying anomaly detection. Guided by this perspective, we propose Generalist GAD with Role-Prior And Normality-Reference Debiasing (GRAND), a backbone-agnostic framework that unifies source-domain debiasing and target-domain calibration. To improve cross-domain generalization, GRAND intr
    
[^109]: 利用辅助读出对多任务喷注味标记进行事后精化

    Post-hoc refinement of multi-task jet flavour tagging with auxiliary readouts

    [https://arxiv.org/abs/2612.16455](https://arxiv.org/abs/2612.16455)

    该论文提出对冻结的多任务Transformer喷注味标记器进行事后精化，利用喷注嵌入、径迹原点预测和径迹对相容性等辅助读出信息训练下游神经网络，从而在无需额外独特标注样本的情况下于选定工作点获得更高的轻喷注排斥率。

    

    领域知识可以为辅助任务提供启发，从而引导表示学习并提升主任务的性能。在常见的共享编码器架构中，辅助预测并不被主任务头直接使用，因此一个独立的读出层能否从中提取额外价值仍是一个悬而未决的问题。我们通过受ATLAS GN2设计启发的基于Transformer的喷注味标记器的事后精化来探究这一可能性。在冻结上游模型之后，我们使用池化的喷注嵌入、预测的径迹原点以及径迹对相容性来训练下游深度神经网络，并系统研究了训练数据分配、上游训练数据的复用，以及在一系列辅助损失权重网格上的性能恢复情况。精化在选定的工作点上带来了更高的平均轻喷注排斥率，其中包括在不增加额外独特标注训练样本的情况下所获得的增益。其收益与背景代价之间的权衡取决于相对……（摘要原文在此处截断）

    arXiv:2612.16455v1 Announce Type: cross  Abstract: Domain knowledge can inform auxiliary tasks that guide representation learning and improve main-task performance. In common shared-encoder architectures, auxiliary predictions are not directly used by the main-task head, leaving open whether a separate readout can extract additional value from them. We investigate this possibility through post-hoc refinement of a Transformer-based jet flavour tagger inspired by the ATLAS GN2 design. After freezing the upstream model, we train downstream deep neural networks using pooled jet embeddings, predicted track origins, and track pair compatibilities. Training-data allocation, reuse of upstream training data, and recovery across a grid of auxiliary-loss weights are systematically studied. Refinement yields higher mean light-jet rejection at selected working points, including gains obtained without additional unique labelled training samples. The benefits and background trade-offs depend on the r
    
[^110]: 通过显式-潜在表征实现托卡马克之间等离子体动力学模型的迁移学习

    Transfer Learning of Plasma Dynamics Models across Tokamaks via Explicit-Latent Representations

    [https://arxiv.org/abs/2612.16452](https://arxiv.org/abs/2612.16452)

    该论文提出了一种受JEPA启发的显式-潜在预测架构，将线圈电流电压映射到固定维潜在空间并保留核心等离子体物理可观测量，从而实现跨托卡马克的等离子体动力学模型迁移学习和稳定的长时间自回归预测。

    

    数据驱动的动力学模型对于预测等离子体与致动器的耦合演化，以及在托卡马克中实现基于模型的磁控制至关重要。然而，从头开始训练多步模型需要大量的放电实验数据，而跨托卡马克的迁移学习则受到异构线圈配置和不同等离子体响应时间尺度的阻碍。在此，我们开发了一种受联合嵌入预测架构（JEPA）启发的模块化显式-潜在预测架构，用于跨托卡马克的等离子体动力学建模和轨迹规划。该模型在显式物理坐标中保留八个核心的等离子体平衡与成形可观测量，同时通过基于token的编码器将可变通道的线圈电流和电压映射到固定维度的潜在空间。通过对下一步物理状态和指数移动平均线圈电流表征进行联合监督，该模型实现了长时间范围内的稳定自回归推演，而无需重新训练。

    arXiv:2612.16452v1 Announce Type: new  Abstract: Data-driven dynamical models are vital for predicting coupled plasma-actuator evolution and enabling model-based magnetic control in tokamaks. However, training multi-step models from scratch requires extensive discharges, and cross-tokamak transfer is hindered by heterogeneous coil configurations and distinct plasma response time scales. Here, we develop a modular explicit-latent predictive architecture inspired by the Joint-Embedding Predictive Architecture (JEPA) for cross-tokamak plasma dynamics modeling and trajectory planning. The model retains eight core plasma equilibrium and shaping observables in explicit physical coordinates while mapping variable-channel coil currents and voltages into fixed-dimensional latent spaces via token-based encoders. By jointly supervising next-step physical states and exponential moving average coil-current representations, it achieves stable autoregressive rollouts over extended horizons without re
    
[^111]: 面向黑盒优化的生成式搜索步

    Generative Search Steps for Black-Box Optimization

    [https://arxiv.org/abs/2612.16449](https://arxiv.org/abs/2612.16449)

    该论文提出GenStep框架，通过从评估档案中提取劣质解到优质解的位移来利用历史改进关系，并借助条件流匹配直接建模给定起始点条件下搜索步的条件分布，从而生成多样化且有效的搜索步以改进黑盒优化。

    

    生成式建模通过从历史评估中学习有前景解的分布，在黑盒优化领域展现出巨大潜力。然而，许多优化方法中的一项基本任务是构建有效的搜索步，即确定从给定点出发应向哪个方向移动以及移动多远。现有的生成式方法通过直接对解的分布进行建模，往往将搜索步隐含化，未能充分利用先前评估过的解之间的改进关系。为了使生成式建模更好地与优化过程相契合，我们提出了生成式搜索步，这是一个新颖的框架，能够直接建模在给定起始点条件下搜索步的条件分布。通过从评估档案中提取从劣质解到优质解的位移，GenStep利用了历史改进关系，并借助条件流匹配学习生成多样化的搜索步。

    arXiv:2612.16449v1 Announce Type: new  Abstract: Generative modeling has shown promise in black-box optimization by learning distributions over promising solutions from past evaluations. However, a fundamental task in many optimization methods is to construct effective search steps that determine in which direction and how far to move from a given point. By modeling solution distributions directly, existing generative methods often leave search steps implicit and underutilize the improvement relationships among previously evaluated solutions. To better align generative modeling with the optimization process, we propose Generative Search Steps (GenStep), a novel framework that directly models the conditional distribution of search steps given a starting point. By extracting displacements from inferior to superior solutions in the evaluation archive, GenStep exploits historical improvement relations and learns to generate diverse search steps via conditional flow matching. To complete th
    
[^112]: 迷失在画布中：抑制-释放解码对抗扩散语言模型中长度诱导的退化

    Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models

    [https://arxiv.org/abs/2612.16437](https://arxiv.org/abs/2612.16437)

    提出了一种无需训练的抑制-释放解码策略（SRD），通过在去噪早期抑制远处词元的提交、后期并行释放的方式，解决了扩散语言模型在长文本开放式生成中因置信度解码导致的过早终止和重复退化问题。

    

    扩散语言模型（DLM）通过迭代去噪掩码序列并提交置信度超过阈值的词元来生成文本。我们发现，在基于置信度的解码下，随着最大生成长度的增加，DLM在开放式生成中的退化现象日益严重。我们将这些失败模式归因于词元提交调度：全局解码过早提交了远处的词元，导致过早终止；而分块解码则可能在块之间延迟有效终止，从而产生重复的续写内容。受此分析启发，我们提出了抑制-释放解码（SRD），这是一种无需训练的策略，能够动态地重新调整词元置信度。在去噪早期，SRD抑制远处的位置以防止过早提交词元；在后期，它并行释放这些位置以完成序列，同时减少重复。在两个掩码DLM家族（LLaDA和Dream）上……

    arXiv:2612.16437v1 Announce Type: new  Abstract: Diffusion language models (DLMs) generate text by iteratively denoising a masked sequence and committing tokens whose confidence exceeds a threshold. We find that, under confidence-based decoding, DLMs exhibit increasingly severe degeneration in open-ended generation as the maximum generation length grows. We attribute the failure modes to the token-commitment schedule: global decoding commits far-ahead tokens too early, causing premature termination, whereas blockwise decoding can delay effective termination across blocks and produce repetitive continuations. Motivated by this analysis, we introduce Suppress-Release Decoding (SRD), a training-free strategy that dynamically rescales token confidence. Early in denoising, SRD suppresses far-ahead positions to prevent premature commitments. Later, it releases these positions in parallel to complete the sequence while reducing repetition. Across two masked DLM families (LLaDA and Dream) and 
    
[^113]: 面向层级文本分类的基于负监督的跨路径子层级解码

    Cross-Path Sub-Hierarchy Decoding with Negative Supervision for Hierarchical Text Classification

    [https://arxiv.org/abs/2612.16435](https://arxiv.org/abs/2612.16435)

    提出可扩展的层级解码器HiCroN，通过跨路径掩码、课程式负采样和双空间结构对比学习，突破了子层级生成方法仅用正样本监督且缺乏跨路径交互的局限，在三个HTC基准上表现优异。

    

    层级文本分类（HTC）是将文档分配到以树状或有向无环图（DAG）结构组织的标签体系中的任务。近期的子层级生成方法通过在文档特定的子层级上进行操作来提升可扩展性，但仅基于祖先节点的设计限制了跨路径的交互，将训练局限于仅正样本的监督，并阻碍了利用基于层级结构的负样本进行对比学习。我们提出了HiCroN，这是一种可扩展的层级解码器，通过跨路径掩码、带正路径掩码的课程式负采样以及双空间结构对比目标来放宽这一设计限制。在三个HTC基准数据集上的实验表明，在编码器-解码器和仅解码器两种设置下，HiCroN在所比较的方法中都取得了较强的性能。

    arXiv:2612.16435v1 Announce Type: cross  Abstract: Hierarchical Text Classification (HTC) assigns documents to labels organized in a tree- or DAG-structured hierarchy. Recent sub-hierarchy generation approaches improve scalability by operating on document-specific sub-hierarchies, but ancestor-only designs restrict cross-path interaction, confine training to positive-only supervision, and prevent contrastive learning with hierarchy-grounded negatives. We propose HiCroN, a scalable hierarchy decoder that relaxes this design through a cross-path mask, curriculum negative sampling with positive path masking, and a dual-space structural contrastive objective. Experiments on three HTC benchmarks show that HiCroN achieves strong performance among the compared methods under both encoder-decoder and decoder-only settings.
    
[^114]: 茶叶冲泡的贝叶斯优化

    Bayesian Optimization for Tea Brewing

    [https://arxiv.org/abs/2612.16419](https://arxiv.org/abs/2612.16419)

    本文以寻找最佳红茶配方为通俗案例，提供了一个端到端的实验性贝叶斯优化入门教程，测得的最佳配方为冲泡332秒、加糖13克、加牛奶44毫升。

    

    贝叶斯优化通常要么通过理论论述、要么在科学专业领域的应用中为人所接触。本工作通过一个更为熟悉的问题——寻找某位品鉴者偏爱的红茶配方——提供了一个通俗易懂、端到端的实验性贝叶斯优化入门介绍。高斯过程代理模型与经探索项修正的下置信界采集函数指导了一系列真实的品茶实验。设计空间逐步扩展：从冲泡时间，到冲泡时间与糖，最后到冲泡时间、糖和牛奶。测得的最佳配方为冲泡时间332秒、糖13克、牛奶44毫升。通过在实验人员熟悉的场景中呈现完整的工作流程，本研究为考虑在自己的应用中使用贝叶斯优化的实验工作者提供了实用参考。就目前状态而言，本工作应被视为一个单品鉴者的教程。

    arXiv:2612.16419v1 Announce Type: new  Abstract: Bayesian optimization (BO) is often encountered either through theoretical treatments or through applications in scientifically specialized domains. This work provides an accessible, end-to-end introduction to experimental BO through a more familiar problem of finding one evaluator's preferred black-tea recipe. A Gaussian-process surrogate and an exploration-modified lower confidence bound acquisition function guided a real sequence of tasting experiments. The design space was expanded progressively from steeping time, to steeping time and sugar, and finally to steeping time, sugar, and milk. The best measured recipe used a steeping time of 332 s, 13 g of sugar, and 44 ml of milk. By presenting the complete workflow within an experimentally familiar setting, this study provides a practical reference for experimentalists considering BO for their own applications. At its current state this work should be regarded as a single-evaluator tuto
    
[^115]: 基于多模态数据与人工智能的活动识别：应用于人体跌倒撞击时刻的检测

    Activity Recognition Using Multimodal Data and Artificial Intelligence: Application to the Detection of the Impact Moment in Human Falls

    [https://arxiv.org/abs/2612.16417](https://arxiv.org/abs/2612.16417)

    本论文提出了一系列用于精确检测老年人跌倒撞击时刻的创新方法，其核心贡献是Hypergraph-Mamba架构，将超图与选择性状态空间模型相结合，以提升跌倒检测的精度并减少误报。

    

    全球人口老龄化伴随着老年人跌倒事件的大幅增加，跌倒已成为该人群意外死亡的第二大原因。本论文提出了用于精确检测跌倒过程中撞击时刻的创新方法，重点在于识别与地面接触的精确瞬间，以减少误报并优化应急响应。我们的第一项贡献是利用经典机器学习技术并精心筛选具有判别力的惯性变量，建立了一个稳健的基线模型，达到了99.5%的准确率。第二项贡献改进了UP-Fall数据集，并构建了一个带有精确撞击标注的新型3D骨骼数据集，已通过Zenodo公开发布。第三项贡献提出了一种混合STGCN-GRU-BiLSTM架构，以增强对3D骨骼数据的时空建模。我们的主要贡献Hypergraph-Mamba将超图与选择性状态空间模型相结合……（原文摘要在此处截断）

    arXiv:2612.16417v1 Announce Type: cross  Abstract: Global demographic aging is accompanied by a significant increase in falls among elderly people, the second leading cause of accidental death in this population. This thesis proposes innovative approaches for precise detection of the impact moment during falls, focusing on identifying the exact instant of ground contact to reduce false alarms and optimize emergency response. Our first contribution establishes a robust baseline using classical machine learning techniques with careful selection of discriminant inertial variables, achieving 99.5% accuracy. The second contribution improves the UP-Fall dataset and constructs a new 3D skeletal dataset with precise impact annotations, publicly available via Zenodo. The third contribution presents a hybrid STGCN-GRU-BiLSTM architecture for enhanced spatio-temporal modeling of 3D skeletal data. Our major contribution, Hypergraph-Mamba, integrates hypergraphs with selective state-space models, c
    
[^116]: 面向鲁棒事件式可见光-红外感知的格感知证据融合

    Lattice-Aware Evidence Fusion for Robust Event-Based Visible-Infrared Perception

    [https://arxiv.org/abs/2612.16403](https://arxiv.org/abs/2612.16403)

    提出格感知互补证据融合（LACE），通过有界证据投影、联合空间门控及基于格论的软交/软并算子显式组合共享与互补证据，提升事件式可见光-红外融合在异构干扰下的鲁棒性。

    

    基于事件的可见光-红外融合必须在异构的事件与红外干扰下保留运动敏感的结构信息和热目标。现有的Transformer和互信息融合方法隐式地组合模态特征，缺乏显式的空间门控，也没有为共享线索和互补线索分配不同的角色。我们提出了格感知互补证据融合（LACE），这是对EVIF最终融合阶段的一种受格论启发的显式证据组合替代方案。在多个尺度上，有界证据投影将对齐后的特征映射为有界证据，联合空间门控预测保守的空间门，软交运算（公共证据）加上可靠性加权的软并运算（可靠并集证据）共同组合共享特征与互补特征。这些移位算子在构造上是对称且幂等的（零梯度），而弱格残差则鼓励吸收性、有界性和偏序一致性，并暴露出门控决策……

    arXiv:2612.16403v1 Announce Type: new  Abstract: Event-based visible-infrared fusion must preserve motion-sensitive structure and thermal targets under heterogeneous event and infrared corruptions. Existing transformer and mutual-information fusion composes modality features implicitly without explicit spatial gating or distinct roles for shared and complementary cues. We present Lattice-Aware Complementary Evidence Fusion (LACE), a lattice-inspired explicit evidence-composition replacement for EVIF's final fusion stage. Across scales, Bounded Evidence Projection maps aligned features to bounded evidence, Joint Spatial Gating predicts conservative spatial gates, and Soft Meet (Common Evidence) plus reliability-weighted Soft Join (Reliable Union Evidence) compose shared and complementary features. The shifted operators are symmetric and idempotent by construction (zero gradient), while weak lattice residuals encourage absorption, boundedness, and partial-order consistency, and expose ga
    
[^117]: 无线边缘网络中面向协作式大语言模型推理的KV缓存调度与资源分配联合优化

    Joint KV Cache Scheduling and Resource Allocation for Collaborative LLM Inference in Wireless Edge Networks

    [https://arxiv.org/abs/2612.16402](https://arxiv.org/abs/2612.16402)

    该论文提出QoS感知的贪心交替优化算法（QGAO），联合优化KV缓存协作调度与通信计算资源分配，在提升多客户端协作式LLM推理精度的同时兼顾弱势客户端的公平性以及时延、能耗等服务质量需求。

    

    键值缓存共享使设备端大语言模型能够通过复用基站处更强大模型的潜在表示来提升推理精度。然而，为多个客户端的多样化请求提供服务会带来异构的通信与计算开销，且精度收益各不相同，而单纯以效率为导向的调度可能反复忽视弱势客户端。本文研究了无线边缘网络中基于KV缓存的多客户端协作推理。我们构建了一个QoS感知的优化问题，联合决策协作选择、发射功率、带宽和计算速率，在精度提升、服务时效覆盖、时延和能耗之间进行权衡。随后，我们提出了一种QoS感知的贪心交替优化（QGAO）算法，该算法根据客户端的估计净效用贪心地接纳客户端，并交替优化连续资源……

    arXiv:2612.16402v1 Announce Type: new  Abstract: Key-value (KV) cache sharing enables on-device large language models (LLMs) to improve inference accuracy by reusing latent representations from a more capable LLM at a base station. However, serving diverse request from multiple clients incurs heterogeneous communication and computation costs with different accuracy gains, while purely efficiency-oriented scheduling may repeatedly overlook disadvantaged clients. This paper investigates multi-client KV-cache-based collaborative inference over wireless edge networks. We formulate a QoS-aware optimization problem that jointly determines collaboration decisions, transmission powers, bandwidths, and computing rates, balancing accuracy improvement, service-age coverage, latency, and energy consumption. We then develop a QoS-aware greedy alternating optimization (QGAO) algorithm that greedily admits clients according to their estimated net utilities and alternately optimizes the continuous res
    
[^118]: 思考即言说：循环Transformer原生支持潜在通信

    Thinking is Talking: Looped Transformers Natively Support Latent Communication

    [https://arxiv.org/abs/2612.16395](https://arxiv.org/abs/2612.16395)

    循环Transformer无需任何额外训练即可通过内部表示实现模型间的潜在通信，其准确率与全文通信相当，且能提升整体推理准确率。

    

    潜在通信使语言模型能够在不借助自然语言作为中介的情况下交换内部表示。在循环Transformer中，计算模块的输出可以作为其自身在下一次迭代中的输入。由于该输出可以被模块本身处理，它同样可以被同一模块的另一个实例所使用。这一观察启发了原生潜在通信，即将循环计算接口重新用于直接的状态交换，而无需额外的训练、对齐或文本生成。实验表明，直接循环模型可以达到与全文通信相当的准确率，并展现出广泛的跨深度兼容性，这是传统Transformer所不具备的。进一步的实验揭示了循环接口设计与通信能力之间的关系。值得注意的是，原生通信可以在生成……的同时提升整体推理准确率。

    arXiv:2612.16395v1 Announce Type: cross  Abstract: Latent communication enables language models to exchange internal representations without natural language as an intermediary. In looped Transformers, the output of a computational module can serve as its own input in the next iteration. Since this output can be processed by the module itself, it should likewise be consumable by another instance of the same module. This observation motivates Native Latent Communication, which repurposes recurrent computation interfaces for direct state exchange without additional training, alignment, or text generation. Experiments demonstrate that directly recurrent models achieve accuracy comparable to full-text communication and exhibit broad cross-depth compatibility, in contrast to conventional Transformers. Further experiments reveal a relationship between recurrent interface design and communication capability. Remarkably, native communication can improve overall reasoning accuracy while generat
    
[^119]: CoRoll：面向异步强化学习后训练的快速且内存高效的多版本混合Rollout

    CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training

    [https://arxiv.org/abs/2612.16393](https://arxiv.org/abs/2612.16393)

    CoRoll利用连续RL策略之间权重差异极小（不足1%的BF16字节）的特点，实现了在同一rollout实例中混合批处理多个策略版本轨迹的异步RL后训练系统，避免了中断轨迹重建KV缓存或版本隔离的开销，从而实现快速且内存高效的rollout。

    

    强化学习（RL）后训练在rollout阶段生成响应轨迹与根据已完成轨迹更新策略权重之间交替进行。在异步RL中，当来自旧版本策略的长尾轨迹仍在不断缩小的批次中解码时，新的策略版本已经到来。由于大语言模型（LLM）服务引擎每次将每个rollout实例绑定到一个策略版本，新版本的请求无法填充这些空闲的批次槽位，这迫使现有系统要么中断未完成的轨迹并重建其KV缓存，要么在单独的实例上隔离不同版本。然而，策略一致性的要求是针对每条轨迹的，而非针对每个rollout实例的。我们提出了CoRoll，一个异步RL系统，它能够将来自多个策略版本的轨迹批处理在一起，同时让每条轨迹保持在其绑定的策略上运行。CoRoll建立在这样一个观察之上：在我们所研究的工作负载中，连续的RL策略之间仅有不到1%的BF16权重字节存在差异。

    arXiv:2612.16393v1 Announce Type: new  Abstract: Reinforcement learning (RL) post-training alternates between generating response trajectories during rollout and updating policy weights from completed trajectories. In asynchronous RL, new policy versions arrive while long-tailed trajectories from older versions are still decoding in shrinking batches. Because LLM serving engines bind each rollout instance to one policy version at a time, new-version requests cannot fill these idle batch slots, forcing existing systems either to interrupt unfinished trajectories and rebuild their KV caches or to isolate versions on separate instances. Yet policy consistency is required per trajectory, not per rollout instance.   We present CoRoll, an asynchronous RL system that batches trajectories from multiple policy versions while keeping each on its bound policy. CoRoll builds on the observation that consecutive RL policies in our workloads differ in less than 1% of their BF16 weight bytes. Each ins
    
[^120]: Trans-KV：面向异构长上下文KV缓存的几何解耦双机制流式量化

    Trans-KV: Geometry-Decoupled Dual-Regime Streaming Quantization for Heterogeneous Long-Context KV Caches

    [https://arxiv.org/abs/2612.16389](https://arxiv.org/abs/2612.16389)

    Trans-KV提出了一种几何解耦的双机制流式量化方法，无需外部校准，通过分块键值对齐和前缀查询引导的比特分配来保留全部全局缓存位置，在稠密和稀疏MoE模型上分别将全上下文注意力误差降低64.8%和81.2%。

    

    在用户提问之前压缩文档键值（KV）缓存的模型，必须保留那些相关性尚不可知的段落。在Gemma-4上的固定宽度对比实验中，旋转键和值会增加采用独立投影的稠密模型的注意力误差，却会降低采用共享投影的稀疏混合专家模型的注意力误差。我们提出了Trans-KV，一种保留每个全局缓存位置的流式量化器。分块键值对齐用于选择候选表示，而观测到的前缀查询在无需外部校准的情况下，引导跨键通道和值位置的比特分配。在每令牌每KV头名义384字节的配置下，相对于两比特的KIVI风格基线，Trans-KV在稠密模型上将几何平均全上下文注意力输出归一化均方误差（NMSE）降低了64.8%，在稀疏模型上降低了81.2%。对于最多16,384个令牌的输入，448字节配置满足了预先指定的……（摘要在此处被截断）

    arXiv:2612.16389v1 Announce Type: new  Abstract: A model that compresses a document's key-value (KV) cache before users ask questions must preserve passages whose relevance is still unknown. In a fixed-width comparison on Gemma-4, rotating keys and values raises attention error on a dense model with separate projections and lowers it on a sparse mixture-of-experts (MoE) model with shared projections. We introduce Trans-KV, a streaming quantizer that retains every global cache position. Blockwise key-value alignment selects the candidate representations, and observed prefix queries guide bit allocation across key channels and value positions without external calibration. At a nominal 384 bytes per token per KV head, Trans-KV reduces geometric-mean full-context attention-output normalized mean-squared error (NMSE) by 64.8% on the dense model and 81.2% on the sparse model relative to a two-bit KIVI-style baseline. For inputs up to 16,384 tokens, the 448-byte configuration meets a prespeci
    
[^121]: 干扰利用：学习型跳频接收机中的一种评估隐患

    Jamming Utilization: An Evaluation Hazard in Learned Frequency-Hopping Receivers

    [https://arxiv.org/abs/2612.16376](https://arxiv.org/abs/2612.16376)

    学习型跳频检测器会无意中把跟随式干扰机的发射信号当作频率检测依据，导致有干扰机时准确率反而更高，从而暗中夸大评估指标，构成一种评估隐患。

    

    干扰利用（即有意将反应式干扰机的发射信号当作有利于频率检测的有用信号）是一种已确立的抗干扰技术，其已知特征是性能随干扰机功率增大而提升。我们证明，同样的机制会在以常规方式训练的学习型跳频检测器中无意地出现；此时它并非一种技术，而是一种评估隐患，因为它在暗中夸大用于评判接收机的指标。我们的能量模式跳频检测器在跟随式干扰机运行时报告了更高的准确率（0.842），而在完全没有干扰机时准确率反而更低（0.712）。这是因为该检测器报告的是携带最显著能量的时隙——也就是干扰机瞄准的时隙——而恰好当干扰机猜对目标时，该检测器恰好被评分为正确。当我们将评估限制在干扰机……（原文摘要在此处截断）

    arXiv:2612.16376v1 Announce Type: new  Abstract: Jamming utilization, which is deliberately treating a reactive jammer's emission as a favourable signal for frequency detection, is an established anti-jamming technique, and reported performance that is improving with jammer power is its known signature. We are showing that the same mechanism is arising unintentionally in a conventionally trained learned hop detector, and here it is not functioning as a technique but as an evaluation hazard, since it is silently inflating the metric by which the receiver gets judged. Our energy-pattern hop detector is reporting higher accuracy when a follower jammer is running (0.842) than when no jammer is present at all (0.712), and this is happening because the detector is reporting the slot carrying the most distinctive energy, which is the jammer's target, and it is getting scored correct exactly when the jammer happens to guess right. When we are restricting the evaluation to packets where the jam
    
[^122]: 面向帕金森病语音检测的性别感知可解释人工智能：基于说话人级别与偏差缓解的再评估

    Gender-Aware Explainable AI for Parkinson's Disease Detection from Speech: A Speaker-Level Re-evaluation with Bias Mitigation

    [https://arxiv.org/abs/2612.16370](https://arxiv.org/abs/2612.16370)

    该研究揭示了帕金森病语音检测研究因按录音而非按说话人划分数据导致的性能虚高问题（准确率从0.885降至0.829），并在说话人级别的严谨再评估中发现所有模型均存在将健康男性误判为患者的性别偏差。

    

    语音变化是帕金森病（PD）的早期征兆，持续元音的声学特征被广泛用于帕金森病的检测。本工作的早期版本（曾获最佳论文奖）报告了XGBoost在包含252名说话人的UCI数据集上达到0.885的准确率，且女性与男性之间的准确率差异不到一个百分点。然而，该评估是按录音而非按人划分数据的，且85.5%的测试录音来自同时也出现在训练集中的说话人。我们在说话人层面对该研究进行了重新评估并加以扩展。在100多次随机划分中，原始流程在按录音划分时平均准确率为0.885，而在按说话人划分时降至0.829，我们测试的全部十类模型均表现出同样的性能虚高现象。在嵌套的说话人级别交叉验证中，XGBoost和LightGBM表现最佳（AUC 0.877，95%置信区间0.833-0.916）。在全部十类模型中，健康男性比健康女性更容易被误判为患有帕金森病。

    arXiv:2612.16370v1 Announce Type: new  Abstract: Speech changes are an early sign of Parkinson's disease (PD), and acoustic features of sustained vowels are widely used to detect it. An earlier version of this work, which received a best paper award, reported 0.885 accuracy for XGBoost on the 252-speaker UCI dataset and less than one percentage point of accuracy difference between women and men. That evaluation split recordings rather than people, and 85.5% of the test recordings came from speakers who were also in the training set. We re-evaluate the study at the speaker level and extend it. Over 100 random splits, the original pipeline averaged 0.885 accuracy when recordings were split and 0.829 when speakers were split, and all ten model families we tested showed the same inflation. In nested speaker-level cross-validation, XGBoost and LightGBM performed best (AUC 0.877, 95% CI 0.833-0.916). In all ten families, healthy men were more often classified as having PD than healthy women 
    
[^123]: 可修订就绪的记忆：笔记必须保留什么才能在前提改变后重新计算

    Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed

    [https://arxiv.org/abs/2612.16362](https://arxiv.org/abs/2612.16362)

    研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。

    

    模型自身推理的记忆通常被压缩到一定预算内，而压缩记忆的评估标准通常是召回率。我们证明高召回率并不能保证可修订性：在一个包含200个条目、覆盖四个领域的基准测试中，一个32字符的摘要将召回率保持在98%，但修订成功率从91%降至57%，在公式密集的条目上更是降至14%。通过与等长笔记的配对消融实验，我们识别出缺失的内容：在4B参数的阅读器上，存储带有标注操作数的规则可将修正后的数量从58%提升至98%，而记录选择了哪个操作数则没有带来任何提升。第二个实验揭示了一个测量问题：一个表达式可以在并非预期规则的情况下正确回答修正问题。因此，我们使用能翻转操作数绑定关系的隐藏探针，将规则身份与答案准确性分开评分。在该审计下，一个将推理轨迹转录为类型化账本的写入器在94%的条目上保留了预期规则，并回答了……（摘要截断）

    arXiv:2612.16362v1 Announce Type: new  Abstract: Memories of a model's own reasoning are usually compressed to a budget, and compressed memories are evaluated on recall. We show that high recall does not guarantee revision: across a 200-item, four-domain benchmark, a 32-character summary preserves recall at 98% while revision falls from 91% to 57%, and to 14% on formula-heavy items. A paired ablation with notes of matched length identifies the missing content: at a 4B reader, storing the rule with labeled operands lifts the corrected quantity from 58% to 98%, while recording which operand was chosen adds nothing. A second experiment exposes a measurement problem: an expression can answer a correction correctly without being the intended rule. We therefore score rule identity separately from answer accuracy, using hidden probes that flip which operand binds. Under that audit, a writer that transcribes the trace into a typed ledger preserves the intended rule on 94% of items and answers 
    
[^124]: 没有一刀切的方案：面向全脉冲驱动大语言模型转换的情境塑形神经元分化

    No One-Size-Fits-All: Context-Shaped Neuronal Differentiation for Fully Spike-Driven LLM Conversion

    [https://arxiv.org/abs/2612.16361](https://arxiv.org/abs/2612.16361)

    该论文提出CSND离线转换框架，依据传入分布与下游敏感性对不同层和模块位置的非线性算子实例进行分组并差异化定制脉冲表型（借助CAGN和BitWeave神经元），从而解决传统全脉冲LLM转换中统一编码导致的“表型-情境失配”问题，同时保持固定的种群路由。

    

    将预训练大语言模型（LLM）转换为脉冲神经网络（SNN）为实现事件驱动推理提供了一条途径。然而，现有的全脉冲驱动转换方法通常在非线性算子的各个实例之间共享统一的区间划分与时间编码。当跨层和跨模块位置的实例在传入分布以及对匹配局部近似误差的下游敏感性上存在差异时，我们将这种现象称为“表型-情境失配”。我们提出了情境塑形神经元分化（CSND），这是一种离线转换框架，能够在保持固定种群路由的同时对各实例的脉冲表型进行专门化定制。CSND首先根据传入分布和下游敏感性对兼容的算子实例进行分组，然后利用情境感知门控神经元（CAGN）根据输入频率、局部最优仿射复杂度和下游敏感性来分配固定的分支预算。BitWeave神经元对有界……（原文摘要在此处截断）

    arXiv:2612.16361v1 Announce Type: cross  Abstract: Converting pretrained large language models (LLMs) into spiking neural networks (SNNs) offers a path toward event-driven inference. Existing fully spike-driven conversion methods, however, typically share an interval partition and temporal code across instances of a nonlinear primitive. We call this a phenotype-context mismatch when instances across layers and module sites differ in afferent distribution and downstream sensitivity to matched local approximation errors. We introduce Context-Shaped Neuronal Differentiation (CSND), an offline conversion framework that specializes spiking phenotypes while preserving fixed population routing. CSND first groups compatible primitive instances by afferent distribution and downstream sensitivity. It then uses a Context-Aware Gated Neuron (CAGN) to allocate a fixed branch budget according to input frequency, local best-affine complexity, and downstream sensitivity. A BitWeave Neuron decodes boun
    
[^125]: HeCo：面向冻结语言模型的快慢赫布协处理器：基于单标记答案与无优化器更新的组合式状态追踪

    HeCo: Fast-Slow Hebbian Co-Processors for Frozen Language Models: Compositional State Tracking with Single-Token Answers and Optimizer-Free Updates

    [https://arxiv.org/abs/2612.16354](https://arxiv.org/abs/2612.16354)

    HeCo在冻结语言模型的最终归一化层与词表头之间外挂一个快慢赫布协处理器，以快速外积记忆绑定回合内实体的初始状态、以4 KiB慢速存储库跨回合更新转移算子，在不修改预训练权重、无需优化器更新的情况下实现组合式状态追踪并直接输出单标记答案。

    

    执行一系列改变状态的指令，既需要记住每个实体在当前回合特定的初始状态，又需要在不同回合之间复用或修正底层的转移规则。为了在不修改预训练权重的前提下分离这两种记忆功能，我们提出了HeCo——一种外置的快慢赫布协处理器，它被安置在冻结的稠密（4.63B）与专家混合（25.23B）Gemma 4模型的最终归一化层与词表头之间。在每个回合内，快速外积记忆将实体名称绑定到其初始状态，并在回合结束后重置；在跨回合层面，一个4 KiB的慢速存储库通过局部互协方差平均，从成对反馈中更新四个转移算子。仅通过单步示例进行训练，该接口即可在内部组合给定的多步算子链，并输出单个答案标记。在符号基准测试中，替换为另一回合的快速绑定会使单步准确率从10（摘要原文在此处截断）

    arXiv:2612.16354v1 Announce Type: cross  Abstract: Following a sequence of state-changing instructions requires remembering each entity's episode-specific starting state while reusing or revising the underlying transition rules across episodes. To isolate these two memory functions without modifying pretrained weights, we introduce HeCo, an external fast-slow Hebbian co-processor placed between the final normalization layer and vocabulary head of frozen dense (4.63B) and mixture-of-experts (25.23B) Gemma 4 models. Within each episode, fast outer-product memory binds entity names to initial states and resets afterward; across episodes, a 4 KiB slow bank updates four transition operators from paired feedback via local cross-covariance averaging. Trained solely on single-step examples, the interface composes supplied multi-step operator chains internally and emits a single answer token. On symbolic benchmarks, substituting another episode's fast bindings drops single-step accuracy from 10
    
[^126]: DeepAM：基于风暴中心角动量场学习的热带气旋强度预报

    DeepAM: Tropical Cyclone Intensity Forecasting via Storm-Centered Angular-Momentum Field Learning

    [https://arxiv.org/abs/2612.16346](https://arxiv.org/abs/2612.16346)

    DeepAM首次将6-24小时热带气旋强度预报重新表述为以风暴为中心的角动量场演化，通过物理结构化学习框架从同一状态导出所有强度与结构目标，既直接刻画了风暴不对称性，又保证了各预测结果间的物理一致性。

    

    数据驱动的天气模型通常在固定网格上预测大气变量，而数据驱动的热带气旋（TC）模型则直接回归风暴属性，这两种表述方式各自存在表征上的局限。固定网格丢弃了组织移动涡旋的圆柱几何结构，因而无法利用风暴的结构性归纳偏置；而直接回归的各预测目标之间不共享共同的物理状态，导致其预报结果可能相互不一致。我们提出了DeepAM，据我们所知，这是首个将6-24小时热带气旋预测重新表述为以风暴为中心的角动量场演化的物理结构化学习框架。DeepAM将结构化输运与学习到的残差动力学相耦合以更新该场，并从同一演化状态导出所有强度和结构目标，从而直接刻画风暴的不对称性，并保证各预测目标之间的一致性。

    arXiv:2612.16346v1 Announce Type: cross  Abstract: Data-driven weather models typically predict atmospheric variables on fixed grids, and data-driven tropical cyclone (TC) models regress storm attributes directly. Each formulation carries a representation limitation. The fixed grid discards the cylindrical geometry that organizes a translating vortex, so the storm's structural inductive bias cannot be exploited, and the directly regressed targets share no common physical state, so their forecasts can be mutually inconsistent. We introduce DeepAM, a physics-structured learning framework that, to our knowledge, is the first to reformulate 6-24 h TC prediction as the evolution of a storm-centered angular-momentum field. DeepAM couples structured transport with learned residual dynamics to update this field and derives all intensity and structure targets from the same evolving state, which incorporates storm asymmetry directly and guarantees consistency across the predicted targets. At the
    
[^127]: GraphECG：一种基于物理原理、以电极为基础的心电图学习表示方法

    GraphECG: A Physically Grounded, Electrode-Based Representation for Electrocardiogram Learning

    [https://arxiv.org/abs/2612.16343](https://arxiv.org/abs/2612.16343)

    GraphECG提出了一种将电极作为节点、导联波形作为有向边的基于物理原理的心电图图表示方法，使图神经网络在三项临床诊断任务中取得有竞争力的性能，同时支持零样本泛化到减少导联的配置并提供导联级的可解释性。

    

    目的：介绍并评估GraphECG，一种面向图神经网络（GNN）的基于物理原理、以电极为基础的心电图（ECG）表示方法。方法：GraphECG将电极表示为节点，将心电图导联波形表示为有向边，这反映了导联作为电位差的物理定义。我们在标准12导联心电图上训练了面向特定任务的GNN，并在三个临床队列中评估了诊断性能，以及对减少导联配置的零样本泛化能力。为评估可解释性，我们通过测量移除某条边后模型输出的变化，量化了每个导联对心肌梗死预测的贡献。结果：基于GraphECG运行的GNN在所有三项临床任务中均取得了具有竞争力的诊断性能，12导联AUROC分别达到0.928、0.831和0.801。减少导联宽度的版本同样具有竞争力。在无需重新训练的情况下，GraphECG GNN保留了89-9%（摘要在此处被截断）……

    arXiv:2612.16343v1 Announce Type: new  Abstract: Objective: To introduce and evaluate GraphECG, a physically grounded, electrode-based representation of electrocardiograms (ECGs) for graph neural networks (GNNs). Methods: GraphECG represents electrodes as nodes and ECG lead waveforms as directed edges, reflecting the physical definition of a lead as a potential difference. We trained task-specific GNNs on standard 12-lead ECGs and evaluated diagnostic performance across three clinical cohorts and zero-shot generalization to reduced lead configurations. To assess explainability, we quantified each lead's contribution to myocardial infarction predictions by measuring changes in model output upon removal of its edge. Results: GNNs operating on GraphECG achieved competitive diagnostic performance across all three clinical tasks, with 12-lead AUROCs of 0.928, 0.831, and 0.801, respectively. A reduced-width version was similarly competitive. Without retraining, the GraphECG GNN retained 89-9
    
[^128]: ADAPT：面向治疗与实验偏移下可靠表型筛选的聚合、推迟与对齐方法

    ADAPT: Aggregate, Defer, and Align for Reliable Phenotype Screening under Treatment and Experiment Shift

    [https://arxiv.org/abs/2612.16337](https://arxiv.org/abs/2612.16337)

    提出ADAPT策略，将预测接受、重复孔聚合与嵌套的置信度推迟决策统一结合，在治疗与实验偏移下显著提升细胞形态表型筛选中可信预测的平衡准确率。

    

    通过细胞形态学筛选未见过的治疗刺激时，不仅需要判断样本属于哪个响应组，还需要判断预测是否可信、以及值得采集多少张图像。我们将该问题视为一种策略：可以接受预测、对更多重复孔取平均、或将样本推迟以重新测量。我们在公开的RxRx2 HUVEC Cell Painting数据上对37种免疫与血管刺激进行了评估，其中整个治疗被留出（held out）。在已发布的嵌入向量上，一个仅6 KB的逻辑回归模型达到0.442的平衡准确率（BA），但趋化因子与血管生成响应几乎难以区分。在治疗偏移下，对六个重复孔取平均可将BA提高0.049（配对95% CI为0.005–0.096）；嵌套的基于置信度的推迟策略在53%覆盖率下将接受预测的BA提高0.100（0.048–0.120）。对三个孔取平均并推迟置信度最低的四分之一条件，在接受的条件下可达到……（原文摘要至此截断）

    arXiv:2612.16337v1 Announce Type: new  Abstract: Screening unseen treatments by cell morphology requires deciding not only which response group a sample belongs to, but also whether the prediction can be trusted and how many images are worth acquiring. We treat this as a policy that accepts a prediction, averages more replicate wells, or defers the sample for re-measurement, and we evaluate it on 37 immune and vascular stimuli from the public RxRx2 HUVEC Cell Painting data with entire treatments held out. A 6 KB Logistic model on the released embeddings reaches a balanced accuracy (BA) of 0.442, although chemokine and angiogenic responses are nearly indistinguishable. Under treatment shift, averaging six replicate wells raises BA by 0.049 (paired 95% CI 0.005-0.096), and nested confidence-based deferral raises the BA of accepted predictions by 0.100 (0.048-0.120) at 53% coverage. Averaging three wells and deferring the least confident quarter of conditions reaches, on the accepted cond
    
[^129]: TrussOrbit：面向桁架超材料逆向设计的边轨道序列建模

    TrussOrbit: Edge-Orbit Sequence Modeling for Truss Metamaterial Inverse Design

    [https://arxiv.org/abs/2612.16335](https://arxiv.org/abs/2612.16335)

    TrussOrbit通过基于Pmmm对称轨道的边轨道桁架表示缩短序列并降低无效生成，结合集合式边际信用优化策略，利用149万规范化结构数据训练结构语言模型，实现了从目标刚度到多样化有效桁架超材料单胞拓扑的逆向设计。

    

    周期性桁架超材料的逆向设计旨在将目标力学响应映射为多样化且物理有效的单胞拓扑结构。现有序列表示会重复对称等价的元素，而成对监督则忽略了与同一刚度目标相匹配的多个有效结构。我们提出TrussOrbit，一个以九个有效刚度分量为条件的结构语言模型，用于周期性桁架超材料的逆向设计。其边轨道桁架表示通过Pmmm对称轨道编码节点几何与杆件连接关系，缩短了自回归序列并降低了无效生成率。统一的数据流水线将四个公开数据源整合为149万个规范化结构，并在统一的有限元协议下重新标注。集合式边际信用优化（SMCO）利用刚度匹配与二值有效性奖惩，在固定大小的候选组之间分配序列级边际信用。

    arXiv:2612.16335v1 Announce Type: new  Abstract: Inverse design of periodic truss metamaterials maps a target mechanical response to diverse, physically valid unit-cell topologies. Existing sequence representations repeat symmetry-equivalent elements, whereas paired supervision overlooks multiple valid structures matching the same stiffness target. We present TrussOrbit, a structural language model conditioned on nine effective-stiffness components for periodic truss metamaterial inverse design. Its Edge Orbit Truss Representation (EOTR) encodes node geometry and strut connectivity through Pmmm symmetry orbits, shortening autoregressive sequences and lowering invalid generation. A unified data pipeline consolidates four public sources into 1.49 million canonical structures relabeled under a common finite-element protocol. Setwise Marginal Credit Optimization (SMCO) assigns sequence-level marginal credit across fixed-size candidate groups using stiffness-matching and binary validity fee
    
[^130]: STARFlow Policy：利用归一化流学习机器人动作

    STARFlow Policy: Learning Robot Actions with Normalizing Flows

    [https://arxiv.org/abs/2612.16334](https://arxiv.org/abs/2612.16334)

    STARFlow Policy通过基于可逆Transformer块的自回归归一化流精确建模并采样机器人连续动作块，结合视觉-语言骨干实现语言化的子任务规划，并通过联合策略比率支持强化学习。

    

    我们提出了STARFlow Policy，这是一种生成模型，它使用自回归归一化流来学习机器人在给定观测和任务条件下接下来若干连续动作的联合分布。基于TARFlow图像生成领域的最新进展，我们使用可逆Transformer块对每个动作块进行建模，这些块在前向和反向时间顺序之间交替。该流可以在一次前向传播中计算出动作块的精确对数似然。我们在经过噪声平滑处理的演示数据上端到端地最大化该似然，并在推理时通过反转流来采样动作块。借助预训练的视觉-语言骨干网络，该模型能够用文字表述其下一个子任务，然后在单个自回归序列中以该计划为条件采样连续动作。对于强化学习，我们使用计划概率以及原始采样时动作块的条件密度来计算联合策略比率。在双臂积木操作（摘要内容在此处截断）……

    arXiv:2612.16334v1 Announce Type: cross  Abstract: We introduce STARFlow Policy, a generative model that uses autoregressive normalizing flows to learn the joint distribution of a robot's next several continuous actions given its observations and task. Building on recent advances in TARFlow-based image generation, we model each action chunk with invertible Transformer blocks that alternate between forward and reverse temporal order. The flow evaluates the exact log-likelihood of a chunk in one pass. We maximize this likelihood end to end on noise-smoothed demonstrations and invert the flow to sample action chunks at inference. With a pretrained vision--language backbone, the model can state its next subtask in words and then sample continuous actions conditioned on that plan within a single autoregressive sequence. For reinforcement learning, we use the plan probability and the conditional density of the chunk as originally sampled to compute a joint policy ratio. On bimanual block han
    
[^131]: 扰动路径：硬时钟流匹配作为有限数据的正则化方法

    Perturbing the Path: Hard-Clock Flow Matching as a Limited-Data Regularizer

    [https://arxiv.org/abs/2612.16330](https://arxiv.org/abs/2612.16330)

    本文提出硬时钟流匹配方法，通过让每个空间位置在随机隐藏时间开始传输来扰动训练路径，作为有限数据场景下的正则化手段防止模型记忆训练样本，同时保持端点、损失形式、架构和采样器不变。

    

    在使用跨空间位置共享线性插值调度的流匹配（FM）中，源潜变量、当前状态和时间可以唯一地确定目标速度。当训练数据稀缺时，这种关系可能会促使模型记住单个训练样本。常见的有限数据补救措施会修改数据管道、模型架构或优化过程，但并未直接解决这种由路径引起的捷径问题。我们转而使用一种保持端点的硬时钟来扰动训练路径：每个空间位置在一个随机的隐藏时间开始传输，即使源被识别出来，目标仍然是不确定的。该方法保留了端点、每个位置的插值方向、平方误差损失形式、架构和采样器。对于硬时钟路径，最小化期望平方误差FM损失所得到的速度场满足给定中间分布的弱连续性方程。

    arXiv:2612.16330v1 Announce Type: cross  Abstract: In flow matching (FM) with a shared linear interpolation schedule across spatial locations, the source latent, current state, and time uniquely determine the target velocity. When training data are scarce, this relationship may encourage the model to memorize individual training examples. Common limited-data remedies modify the data pipeline, model architecture, or optimization, but do not directly address this path-induced shortcut. We instead perturb the training path with an endpoint-preserving hard clock: each spatial position starts transport at a random hidden time, leaving the target uncertain even when the source is recognized. The method preserves the endpoints, per-location interpolation directions, squared-error loss form, architecture, and sampler. For the hard-clock path, minimizing the expected squared-error FM loss yields a velocity field that satisfies the weak continuity equation for the prescribed intermediate distrib
    
[^132]: 在提示词搜索中仅改变最终选择规则：一项描述性研究与一项预注册重复实验

    Changing Only the Final Selection Rule in Prompt Search: A Descriptive Study and a Preregistered Replication

    [https://arxiv.org/abs/2612.16329](https://arxiv.org/abs/2612.16329)

    本研究发现在不平衡分类任务中，仅将提示词搜索的最终选择规则从验证准确率改为平衡验证准确率，即可显著提升少数类召回率而几乎不损害平衡准确率。

    

    自动提示词优化器的最后一步是从一组已完成评分的候选提示中返回一个候选。在不平衡分类任务上，这最后一步决定了对少数类的处理方式。我们比较了从每次完成的搜索中选择最终提示的两种规则——验证集准确率与平衡验证集准确率——两者应用于同一个候选池，并在相同的测试行上对每次搜索的两种选择结果进行比较。两项研究均使用 GEPA，采用一个提议者模型和两个相关的 1.7B 模型：Qwen3-1.7B-Longevity 及其基础模型 Qwen3-1.7B。研究 L（每个模型 24 次搜索，一个不平衡的 LongevityBench 任务）是描述性的，因为两个约束性偏差在软件冻结之后改变了实际执行的软件。在该研究中，两种规则在 48 次搜索中的 43 次返回了不同的提示文本，且 48 次搜索中有 43 次达到了注册的良好改变终点（更高的少数类召回率，且平衡准确率下降不超过 0.05）。研究 R 是一项预注册的验证性重复实验……

    arXiv:2612.16329v1 Announce Type: cross  Abstract: Automatic prompt optimisers end by returning one candidate from a pool of scored candidates. On an imbalanced classification task this last step decides how the minority class is treated. We compared two rules for selecting the final prompt from each completed search, validation accuracy and balanced validation accuracy, applied to the same pool, and compared the two picks of each search on the same test rows. Both studies use GEPA with one proposer and two related 1.7B models, Qwen3-1.7B-Longevity and its base model Qwen3-1.7B. Study L (24 searches per model, one imbalanced LongevityBench task) is descriptive, because two binding deviations changed the executed software after its freeze. In it the two rules returned different text in 43 of 48 searches, and 43 of 48 searches met the registered good-change endpoint (higher minority recall, balanced accuracy not lower by more than 0.05). Study R is a preregistered confirmatory replicatio
    
[^133]: ForceEdit：将多轮图像编辑扩展至1,000轮

    ForceEdit: Scaling Multi-Turn Image Editing to 1,000 Turns

    [https://arxiv.org/abs/2612.16323](https://arxiv.org/abs/2612.16323)

    ForceEdit通过算子层面的去偏自强制（DSF）训练与状态层面的恒定内存锚点混合（PAB）机制，分别解决多轮编辑中的误差累积与状态传输冲突，将多轮图像编辑稳定扩展至1,000轮而不发生场景崩溃。

    

    少步整流流编辑器在多轮编辑中面临严峻的稳定性-可塑性困境：在像素空间重新编码下串联编辑会不断累积重构误差与引导漂移，直至场景崩溃；而将每一轮锚定于源图像虽能保留背景，却只能以撤销删除操作、停滞全局编辑为代价。我们将这些失败分解为算子层面的误差累积与状态层面的传输冲突，并引入ForceEdit分别独立地解决这两类问题。在算子层面，去偏自强制在像素空间自展开过程中对未编辑标记减去均匀的教师偏差，在不到1.5 GPU小时内即可训练出可合并的rank-16 LoRA，且无需配对目标数据。在状态层面，渐进式锚点混合以一个恒定内存的锚点取代不断增长的缓存，该锚点引导未编辑区域的流轨迹，通过受保护的掩码提交经验证的局部编辑，并在检测到全局变化时进行重置。在11个开源编辑模型（摘要在此处截断）

    arXiv:2612.16323v1 Announce Type: cross  Abstract: Few-step rectified-flow editors face a sharp stability-plasticity dilemma in multi-turn editing: chaining edits under pixel-space re-encoding compounds reconstruction and guidance drift until scenes collapse, whereas pinning every turn to the source preserves backgrounds only by reverting deletions and stalling global edits. We separate these failures into operator-level error accumulation and a state-level transport conflict, and introduce ForceEdit to address each independently. At the operator level, Debiased Self-Forcing (DSF) subtracts uniform teacher bias over unedited tokens on pixel-space self-rollouts, training a mergeable rank-16 LoRA in <1.5 GPU-hours without paired targets. At the state level, Progressive Anchor Blending (PAB) replaces growing caches with one constant-memory anchor that steers unedited flow trajectories, commits verified local edits via a guarded mask, and resets on global shifts. Across 11 open-weight edit
    
[^134]: 协方差加权与运动脑电（EEG）解码器分数的低跨轮次可链接性——附跨日测试验证

    Covariance Weighting and the Low Cross-Run Linkability of Motor EEG Decoder Scores, with Cross-Day Tests

    [https://arxiv.org/abs/2612.16291](https://arxiv.org/abs/2612.16291)

    本文在109人的运动想象EEG数据上发现，解码器分数的跨轮次个体可链接性（AUC 0.563）远低于频带功率特征（AUC 0.906），并通过标签置换、逆协方差加权与未加权方向的对照实验证明，这种低可链接性源于判别器内置的协方差加权，且该结论在不同记录日之间保持稳定。

    

    一个仅能看到运动EEG解码器连续输出的接收方，仍可尝试判断两个被评分的试次是否来自同一个人。我们探究了为什么这类分数比计算它们所用的频带功率特征更难进行个体链接，以及这一现象是否在不同记录日期间依然成立。在EEG运动运动/想象数据集（109名参与者；同人配对来自不同run）中，以参与者为宏观单位的配对AUC：频带功率为0.906，正则化Fisher分数仅为0.563。在预先固定的分析协议下，对每个人内部打乱标签后重新拟合的判别器给出0.558–0.591（100次重拟合的中央95%区间），按逆协方差加权的高斯方向给出0.557–0.589，而未加权方向则给出0.642–0.765（各1000次）。四分类分数表现出同样的规律。因此，任务信息本身没有可检测到的独立影响，我们将这种低可链接性归因于判别器中内置的协方差加权。

    arXiv:2612.16291v1 Announce Type: cross  Abstract: A receiver that sees only the continuous outputs of a motor EEG decoder can still try to tell whether two scored trials came from the same person. We asked why such scores are much harder to link than the band-power features they are computed from, and whether this holds across recording days. In the EEG Motor Movement/Imagery Dataset (109 participants; same-person pairs from different runs), participant-macro pairing AUC was 0.906 for band power and 0.563 for a regularized Fisher score. Under an analysis protocol fixed in advance, discriminants refitted to labels shuffled within each person gave 0.558-0.591 (central 95% of 100 refits), Gaussian directions weighted by the inverse covariance gave 0.557-0.589, and unweighted ones 0.642-0.765 (1,000 each). Four-class scores behaved the same way. Task information thus had no detectable effect of its own, and we attribute the low linkability to the covariance weighting built into the discri
    
[^135]: 用于高级持续性威胁（APT）攻击检测的ADFR-iSAE框架

    ADFR-iSAE Framework for Advanced Persistent Threat (APT) Attack Detection

    [https://arxiv.org/abs/2612.16289](https://arxiv.org/abs/2612.16289)

    本文提出ADFR-iSAE框架，利用自适应流重构技术将网络数据包转换为双向流，并结合逆堆叠自编码器，仅依赖可泛化的行为特征来检测APT攻击，从而克服现有模型对特定实验环境的依赖和跨数据集泛化能力有限的问题。

    

    高级持续性威胁（APT）攻击活动持续挑战着网络安全防御体系。尽管研究人员开发了机器学习模型来增强防御能力，但近期研究揭示了若干局限性，包括对高保真实验环境的依赖[1][2]、有限的数据集间泛化能力[1][2]，以及攻击行为重叠的问题[3]。这些局限性会影响网络入侵检测系统（NIDS）模型在多样化或此前未见环境中部署时的可靠性，损害其泛化能力和鲁棒性。在本文中，我们通过开发一个新框架来解决这些局限性，该框架完全依赖可泛化的行为特征，避免受限于本地环境、特定应用和流量特征，以确保高质量的基线。该框架集成了新颖的自适应流重构（ADFR）技术，可将网络数据包转换为双向流，并结合逆堆叠自编码器（iSAE）……

    arXiv:2612.16289v1 Announce Type: new  Abstract: Advanced Persistent Threat campaigns continue to challenge cybersecurity programs. While researchers develop machine learning models to enhance defense, recent studies have revealed several limitations, including dependence on highfidelity experimental environments [1][2], limited cross-dataset generalizability [1][2]. Overlapping attack behaviours [3]. These limitations can hinder the reliability of NIDS models when deployed in diverse or previously unseen environments, affecting their generalisation and robustness. In this paper, we address these limitations by developing a new framework that relies exclusively on generalizable behavioural features, avoiding being bound to local environments and specific applications and traffic profiles to ensure a quality baseline. The framework integrates a novel Adaptive Flow Reconstruction (ADFR) technique that transforms network packets into bi-directional flows and an Inverse Stacked Autoencoder
    
[^136]: 时间序列异常检测中的参考污染问题：来自28,700块水表水务系统部署的经验教训

    Reference Contamination in Time-Series Anomaly Detection: Lessons from a 28,700-Meter Water Utility Deployment

    [https://arxiv.org/abs/2612.16283](https://arxiv.org/abs/2612.16283)

    本文基于韩国安山28,700块水表的真实部署，首次量化了时间序列异常检测中的“参考污染”问题——持续故障会污染实体自身的历史参考数据，导致基于历史对比的检测器性能崩塌（AUROC低至0.274），并证明跨相似实体比较的规则方法（AUROC达0.956）是更稳健的替代方案。

    

    许多异常检测器通过将当前读数与同一实体的近期历史进行对比来判断异常。然而当故障持续存在时，这段历史会被故障数据填满，对比性随之消失。我们在韩国安山市一项为居民水表排定检修优先级的服务中测量了这种“参考污染”现象。在我们的夜间流量规则标记出的4,722块水表中，82.3%已显示出持续性异常状态。在受控实验中，将持续存在的泄漏注入每表预测器12.5%的历史数据后，其ROC曲线下面积（AUROC）降至0.274，低于随机猜测水平；当污染比例达到25%时，其得分仅为0.500。相比之下，一种在相似水表之间比较持续夜间流量的规则在注入的持续异常状态上达到了0.956的AUROC。在注入的新故障上，监督分类器比每表预测器的AUROC高出0.098。在515个带标签的公开时间序列数据集上，以干净前缀为参考的水平得分优于归一化重建方法。

    arXiv:2612.16283v1 Announce Type: cross  Abstract: Many anomaly detectors judge a reading against the same entity's recent history. When a fault persists, that history fills with the fault and the contrast disappears. We measured this reference contamination in a service that ranks household water meters for inspection in Anyang, South Korea. Of the 4,722 meters flagged by our night-flow rules, 82.3% already showed a standing condition. In a controlled experiment, injecting a standing leak into 12.5% of the per-meter forecaster's history drove its area under the receiver operating characteristic curve (AUROC) to 0.274, below chance. At 25% contamination it scored 0.500. A rule that compares persistent night flow among similar meters reached 0.956 AUROC on injected standing conditions. On injected new faults, a supervised classifier outperformed the per-meter forecaster by 0.098 AUROC. On 515 labeled public series, a level score referenced to a clean prefix outperformed a normalized res
    
[^137]: 基于奖励训练扩散桥的保持结构与可控分子编辑

    Structure-preserving and controllable molecular editing with reward-trained diffusion bridges

    [https://arxiv.org/abs/2612.16251](https://arxiv.org/abs/2612.16251)

    提出了BridgeRL，一种通过奖励训练的离散扩散桥实现指令引导分子编辑的方法，可在保持结构的前提下改善分子性质并灵活权衡偏好而无需重新训练，成功率（67.05%）大幅超越最强基线（44.67%）。

    

    化学家通过修饰生物活性分子来改善其物理化学性质或合成可及性，同时保留任务所需的结构特征。我们提出了BridgeRL，这是一种指令引导的分子编辑器，通过离散扩散桥对源分子图进行渐进式修饰。源分子恢复机制允许对提出的编辑进行修正。候选分子的奖励仅直接监督原子和键的变化，而保留的结构则作为上下文信息。在训练好的偏好模型中，调整目标权重可以平衡性质改善与结构保持之间的关系，从而支持类似物的精细优化或更广泛的结构探索，而无需针对每种偏好重新训练。在单性质MolEdit-Instruct任务上，BridgeRL在性质与结构联合要求下达到了67.05%的成功率，而最强基线仅为44.67%。在onvansertib骨架替换任务中，BridgeRL生成的不同候选分子数量几乎是原来的两倍。

    arXiv:2612.16251v1 Announce Type: new  Abstract: Chemists modify bioactive molecules to improve physicochemical properties or synthetic accessibility while retaining structural features required by the task. We introduce BridgeRL, an instruction-guided editor that progressively modifies source graphs through a discrete diffusion bridge. Source restoration allows proposed edits to be revised. Candidate rewards directly supervise only atom and bond changes, while retained structure provides context. Within a trained preference model, adjusting objective weights balances property improvement and structural retention, supporting close-analogue optimization or broader structural exploration without retraining for each preference. On single-property MolEdit-Instruct tasks, BridgeRL achieved 67.05\% success under joint property and structural requirements, compared with 44.67\% for the strongest baseline. For onvansertib scaffold replacement, BridgeRL generated nearly twice as many distinct q
    
[^138]: KVCC：将KV缓存优化编译进生产级推理引擎

    KVCC: Compiling KV Cache Optimizations into Production Inference Engines

    [https://arxiv.org/abs/2612.16243](https://arxiv.org/abs/2612.16243)

    KVCC是首个完整系统（含DSL、编译器和运行时），通过将KV缓存优化分解为可插件化实现的基本操作，能把类PyTorch代码自动编译进vLLM、SGLang等生产级推理引擎而无需修改其源代码，从而弥合了研究原型与生产部署之间的鸿沟。

    

    KV缓存优化，即修改大语言模型（LLM）KV缓存的形状、数据类型或内容的方法，在其研究原型中展现出了显著的吞吐量提升和延迟降低，然而这些方法却很少被应用到生产级服务引擎（如vLLM、SGLang）中。原因有两方面：首先，研究人员需要面对陡峭的学习曲线，才能利用引擎内部机制重写这些方法；其次，每个优化都会向服务引擎注入额外逻辑，草率的设计会导致维护开销增加和性能下降。为了弥合这一差距，我们的关键洞察是：尽管KV缓存优化方法多种多样，但它们都可以由一小组基本操作组合而成，每个基本操作只需以插件形式针对每个服务引擎实现一次，无需修改引擎源代码。我们构建了KVCC，这是首个完整的系统（包含DSL、编译器和运行时），它能够将针对KV缓存优化编写的类PyTorch代码编译进生产级推理引擎。

    arXiv:2612.16243v1 Announce Type: new  Abstract: KV cache optimizations, i.e., methods that modify the shape, data type, or content of the KV cache of LLMs, show large throughput gains and latency reductions in their research prototypes, yet they rarely make their way into production serving engines (e.g., vLLM, SGLang). The reason is twofold. First, researchers face a steep learning curve to rewrite the methods with the engine internals. Second, each optimization injects additional logic into the serving engines; accepting careless designs for it causes maintenance overhead and slowdown.   To close this gap, our key insight is that, despite their diversity, KV cache optimizations can be composed from one small set of fundamental operations, each of which can be implemented once for each serving engine as a plugin, without changes to its source code. We build KVCC, the first complete system (DSL, compiler, and runtime) that compiles PyTorch-like code written for KV cache optimizations 
    
[^139]: 面向分布式主动电压控制的零样本多智能体图强化学习

    Zero-Shot Multi-Agent Graph Reinforcement Learning for Distributed Active Voltage Control

    [https://arxiv.org/abs/2612.16236](https://arxiv.org/abs/2612.16236)

    该论文提出ZeMAG，一种归纳式图策略，通过以各区域自身参考值归一化观测并统一动作范围，解决了观测、动作范围和负载水平等量纲差异导致的迁移失败问题，实现了电压控制MARL策略在未见过的配电网上的零样本迁移。

    

    多智能体强化学习（MARL）已成为配电网主动电压控制的一种有前景的方法，其中可控设备（如光伏逆变器）被视为智能体，负责将电压维持在限值范围内。然而，现有的分布式策略都是在单一网络上训练和评估的，因此每个新网络都需要自己的仿真器和训练过程。一种仅观测智能体自身控制区域的图策略可以通过零样本迁移来避免这一问题，因为它可以在任何网络上运行。然而，能在网络上运行并不意味着能控制它。通过受控实验，我们发现迁移失败的原因并非网络结构，而是各网络之间尺度不同的量：观测值、动作范围，以及相对于逆变器容量的负载水平。为解决这些问题，我们提出了ZeMAG，一种归纳式图策略，它以每个区域自身的参考值为基准进行观测，并按照其训练时的动作范围执行动作（原文摘要在此处截断）。

    arXiv:2612.16236v1 Announce Type: cross  Abstract: Multi-agent reinforcement learning (MARL) has emerged as a promising approach to active voltage control in distribution networks, with controllable devices (e.g. photovoltaic inverters) treated as agents that keep voltages within limits. However, existing distributed policies are trained and evaluated on one network, so each new network needs its own simulator and training. A graph policy that observes only an agent's control zone could avoid this through zero-shot transfer, since it runs on any network. Yet running on a network does not mean controlling it. Through controlled experiments, we trace transfer failures not to the networks' structure but to quantities whose scale differs between them: the observations, the action range, and the loading relative to inverter capacity. To address these failures, we propose ZeMAG, an inductive graph policy that observes each zone relative to its own references and acts at its training action r
    
[^140]: LTD3：基于多样化专家的长尾数据集蒸馏

    LTD3: Long-Tailed Dataset Distillation with Diverse Experts

    [https://arxiv.org/abs/2612.16219](https://arxiv.org/abs/2612.16219)

    提出LTD3框架，利用共享浅层、深层分支为专门化专家路径的多专家教师，为头部、中部和尾部类别提供互补监督，从而解决了长尾数据集蒸馏中单一教师模型的头尾蒸馏权衡问题。

    

    数据集蒸馏（DD）的任务是将一个大型训练集压缩成一个小型合成集，同时保留训练模型所需的关键信息。然而，大多数DD方法都是针对平衡的类别分布开发的，在长尾数据集上表现不佳。最近的长尾DD方法试图在解耦DD框架内使用单个去偏教师模型来解决这一问题。然而，单个教师模型存在头尾蒸馏的权衡问题，即改善尾部类别的监督会削弱从头部类别传递的信息。在这项工作中，我们提出了基于多样化专家的长尾数据集蒸馏（LTD3），这是一个长尾DD框架，使用多个专家为头部、中部和尾部类别提供互补的监督。我们的多专家教师共享其早期层，并在较深的层次上分支为专门化的专家路径。不同的类别先验调整使各专家实现专门化，从而（原文摘要在此处截断）。

    arXiv:2612.16219v1 Announce Type: cross  Abstract: The task of dataset distillation (DD) compresses a large training set into a small synthetic set while retaining the essential information needed to train models. Most DD methods, however, are developed for balanced class distributions and struggle on long-tailed datasets. Recent long-tailed DD methods attempt to address this issue within a decoupled DD framework by using a single debiased teacher. However, a single teacher suffers from a head--tail distillation trade-off where improving tail-class supervision can weaken the information transferred from head classes. In this work, we propose Long-Tailed Dataset Distillation with Diverse Experts (LTD3), a long-tailed DD framework that uses multiple experts to provide complementary supervision for head, medium, and tail classes. Our multi-expert teacher shares its early layers and branches into specialized expert pathways at later depths. Distinct class-prior adjustments specialize the e
    
[^141]: 不确定性作为有损压缩中欠约束的一个维度

    Uncertainty as an Underconstrained Axis in Lossy Compression

    [https://arxiv.org/abs/2612.16217](https://arxiv.org/abs/2612.16217)

    该论文首次将预测不确定性形式化为率失真最优压缩中一个欠约束的自由度，证明在码率匹配时不确定性的空间分布（前景与背景之间）会显著影响下游分割性能（最多可损失 25 个 mIoU 点），并推导出闭式的不确定性-率-失真曲面及加性噪声信道的单字母逆定理。

    

    经典的率失真理论在给定编码码率下最小化期望失真，但并未约束解码器端重构信号的不确定性。本文将预测不确定性 U 形式化为在给定源信号条件下重构信号的条件方差，并证明它是率失真最优压缩中一个欠约束的自由度，且具有可测量的下游影响：在码率匹配且注入解码器噪声方差相同的条件下，将其中四分之一的方差从背景转移到前景，会使下游分割任务平均损失高达 25 个 mIoU 点，而像素空间的不确定性 U 变化保持在 11% 以内；89% 的（图像，质量）对呈现出 mIoU 对 U 在图像内部显著为负的斜率。本文推导了闭式的不确定性-率-失真曲面，以及在高斯假设与线性回归下适用于加性噪声信道的单字母逆定理。此外，还提出了一个基于区域重要性的空间 URD 泛函。

    arXiv:2612.16217v1 Announce Type: cross  Abstract: Classical rate-distortion theory minimises expected distortion at a given coding rate but does not constrain the uncertainty of the reconstructed signal at the decoder. Predictive uncertainty U is here formalised as the conditional variance of the reconstruction given the source, and shown to be an underconstrained degree of freedom of RD-optimal compression with a measurable downstream effect: at matched rate and matched injected decoder-noise variance, moving a quarter of that variance from the background to the foreground costs up to 25 mIoU points on average in downstream segmentation while pixel-space U stays within 11%, with 89% of (image, quality) pairs showing a significantly negative within-image slope of mIoU on U. A closed-form Uncertainty-Rate-Distortion surface and a single-letter converse for additive-noise channels under a Gaussian assumption with linear regression are derived. A region-importance spatial-URD functional 
    
[^142]: 基于结果相关奖励塑形的自动驾驶强化学习增强方法

    Enhancing Reinforcement Learning for Autonomous Driving with Outcome-Related Reward Shaping

    [https://arxiv.org/abs/2612.16215](https://arxiv.org/abs/2612.16215)

    本文提出结果导出的状态评估（ODSE）方法，以轨迹终端结果作为监督目标学习状态评估器，并结合基于势函数的奖励塑形生成密集塑形信号，从而提升自动驾驶强化学习的样本效率。

    

    arXiv:2612.16215v1 公告类型： new 摘要： 为自动驾驶设计有效的奖励函数仍然是一个重大挑战，因为高层次的人类驾驶概念难以转化为精确的数值信号。虽然当前的方法试图通过专家设计的奖励或来自语言模型的语义信号来解决这一问题，但这些近似方法往往无法与驾驶任务的实际物理结果保持一致。为解决这一问题，我们提出了一种以经验环境结果作为评估目标的奖励塑形方法。我们的方法引入了结果导出的状态评估（ODSE），这是一种从参考轨迹中学习的状态评估器，通过将轨迹层面的终端结果作为所访问状态的监督目标。通过基于势函数的奖励塑形（PBRS）的势差公式整合这些评估，我们推导出一种密集的塑形信号，在提高样本效率的同时有意地添加一个明确的……

    arXiv:2612.16215v1 Announce Type: new  Abstract: Designing effective reward functions for autonomous driving remains a major challenge since high-level human driving concepts are difficult to translate into precise numerical signals. While current approaches attempt to address this using expert-designed rewards or semantic signals from language models, these approximations often fail to align with the actual physical outcomes of the driving task. To address this, we propose a reward shaping method utilizing empirical environment outcomes as the evaluation target. Our approach introduces Outcome-Derived State Evaluation (ODSE), a state evaluator learned from reference trajectories by using trajectory-level terminal outcomes as supervised targets for visited states. By integrating these evaluations through the potential-difference formulation of Potential-Based Reward Shaping (PBRS), we derive a dense shaping signal that improves sample efficiency while deliberately adding an explicitly 
    
[^143]: 基于置信度轨迹的小语言模型早期幻觉检测

    Early Hallucination Detection in Small Language Models via Confidence Trajectories

    [https://arxiv.org/abs/2612.16213](https://arxiv.org/abs/2612.16213)

    提出TrajECT方法，通过token级置信度轨迹（熵、最大概率、熵变化）的紧凑特征和小型循环模型，在小语言模型中实现早期、低延迟的幻觉检测，甚至能在响应未生成完毕时就完成检测。

    

    参数量小于70亿的小语言模型在低延迟和成本敏感的应用中非常有吸引力。然而，它们容易产生幻觉的倾向是其缺点。这使得针对小语言模型的幻觉检测变得十分重要，并且由于这些模型通常在低延迟环境下运行，检测器也必须在相同的约束条件下工作。我们研究了模型的token级置信度轨迹是否能够提供一个紧凑的信号来检测事实性幻觉，甚至可以在响应尚未完成时进行检测。我们还提出了TrajECT（Token间置信度演化轨迹）方法，该方法使用紧凑的特征集，能够高效地对部分响应进行评分，并且与更复杂的幻觉检测方法相比仍保持竞争力。TrajECT将每个响应表示为熵、最大概率和熵变化的逐token演化过程，然后使用一个小型循环模型对该序列进行评分以预测幻觉

    arXiv:2612.16213v1 Announce Type: cross  Abstract: Small Language Models (SLMs) under 7 billion parameters are attractive for low-latency and cost-sensitive applications. However, their tendency towards hallucinations presents itself as a downside. This makes hallucination detection for SLMs important, and because these models usually operate in low-latency settings, detectors must operate under the same constraints. We study whether the model's token-level confidence trajectory can provide a compact signal for detecting factual hallucinations, including before a response is complete. We also present Trajectory of Evolution of Confidence across Tokens (TrajECT), a method that uses a compact feature set, can score partial responses efficiently, and remains competitive with richer hallucination detection methods. TrajECT represents each response as the token-wise evolution of entropy, maximum probability, and entropy change, then scores the sequence with a small recurrent model to predic
    
[^144]: 通过性不匹配下目标跟随的指令空间自适应仲裁

    Adaptive Arbitration in Command Space for Target Following Under Passability Mismatch

    [https://arxiv.org/abs/2612.16210](https://arxiv.org/abs/2612.16210)

    该论文提出一种指令空间自适应仲裁框架，通过学习的仲裁门控在风险感知下动态协调前向跟随与侧向避障两个专家模块，解决人机通过性不匹配带来的冲突，在真实硬件实验中实现95.3%任务成功率和0.60 m/s的跟随速度。

    

    腿式机器人在杂乱环境中跟随人时，可能会遇到人能够通过但机器人无法安全通行的通道。这种通过性不匹配会导致目标恢复与障碍规避之间的冲突。我们提出了一种指令空间中的自适应仲裁框架，用以协调解析式的前向偏航跟随与预训练的侧向避障方案。通过学习得到的仲裁门控根据风险动态调整两者的相对权限，同时保持两个专家模块与运动控制策略固定，从而将学习集中于行为协调层面。在留出的评估集上，该方法在0.60 m/s的速度下达到95.3%的任务成功率，该速度超出最大训练速度20%。借助机载目标检测与双目深度感知，该系统在交错行与急转弯走廊场景的40次硬件实验中成功37次。与加性融合、固定权限以及单体式近端策略优化（PPO）的对比实验验证了该框架的价值。

    arXiv:2612.16210v1 Announce Type: cross  Abstract: A legged robot following a person through clutter may encounter passages that the person can traverse but the robot cannot safely negotiate. This passability mismatch creates conflicts between target recovery and obstacle clearance. We propose an adaptive arbitration framework in command space that coordinates analytic forward-yaw following and pretrained lateral avoidance proposals. A learned arbitration gate adjusts their relative authority based on risk while keeping both experts and the locomotion policy fixed, concentrating learning on behavioral coordination. On the held-out evaluation, the method achieves 95.3% task success at 0.60 m/s, 20% above the maximum training speed. With onboard target detection and stereo depth, it succeeds in 37 of 40 hardware trials across staggered-row and sharp-turn corridors. Comparisons with additive fusion, fixed authority, and monolithic proximal policy optimization (PPO) support the value of co
    
[^145]: Emelia：用于可泛化人形机器人移动操作的探索-精通-蒸馏循环

    Emelia: An Exploration-Mastery-Distillation Loop for Generalizable Humanoid Locomanipulation

    [https://arxiv.org/abs/2612.16207](https://arxiv.org/abs/2612.16207)

    Emelia提出了一种自我改进的探索-精通-蒸馏循环，通过联合构建仅需目标的策略与机器人可执行的参考库，仅用三轮迭代就将任务覆盖率从32%提升至100%，并将分布外成功率从52.9%提升至77.9%。

    

    人形机器人移动操作控制器主要充当参考跟踪器，因此其能力受限于其参考库。然而，来自遥操作、动作捕捉或生成模型的参考成本高昂，需要重定向，且可能在真实机器人上失败。我们提出了Emelia，一个自我改进的循环，它联合构建一个仅需目标位置的策略及其机器人可执行的参考库。在每一轮中，探索策略尝试稀疏目标，通过结果和过程双重检查的成功执行将被加入参考库。随后，精通策略在闭环中排练这些参考动作，并通过DAgger算法将这种反馈式精通蒸馏回探索策略。与仅基于结果的过滤不同，收紧的过程检查可防止步态退化并保留跨模拟器迁移能力，而基于扩散模型的世界-动作探索器则加速了分布外（OOD）目标的发现。从651个演示出发，三轮迭代将任务覆盖率从32%扩展到100%，并将OOD成功率从52.9%提升至77.9%。

    arXiv:2612.16207v1 Announce Type: cross  Abstract: Humanoid locomanipulation controllers act largely as reference trackers, so their capability is bounded by their reference library. Yet references from teleoperation, mocap, or generative models are costly, require retargeting, and may fail on the robot. We present Emelia, a self-improving loop that builds a destination-only policy and its robot-executable reference library jointly. Each round, an exploration policy attempts sparse targets, and executions passing outcome and process checks join the library. A mastery policy then rehearses these references in closed loop, and DAgger distills that feedback mastery back into the explorer. Unlike outcome-only filtering, tightened process checks prevent gait degradation and preserve cross-simulator transfer, while a diffusion world-action explorer accelerates OOD discovery. From 651 demonstrations, three rounds expand coverage from 32% to 100% and raise OOD success from 52.9% to 77.9%. On a
    
[^146]: 基于脑电图（EEG）的四级恐惧分类：少样本个性化中的协议依赖性性能与变异性

    EEG-Based Four-Level Fear Classification: Protocol-Dependent Performance and Variability in Few-Trial Personalization

    [https://arxiv.org/abs/2612.16205](https://arxiv.org/abs/2612.16205)

    该研究通过多种交叉验证协议评估了五种深度学习模型在基于EEG的四级恐惧分类中的表现，揭示了分类性能高度依赖于验证协议，且少样本个性化的校准增益在不同被试间存在显著变异性。

    

    尽管基于脑电图（EEG）的情感识别能够达到较高的分类性能，但对未见过的试验和受试者的泛化仍然充满挑战。基于仅少量试验的个性化的有效性与稳定性也仍未被充分理解。本研究使用窗口级、试验级以及留一被试交叉验证（LOSO CV）方法，对来自28名参与者的144个EEG试验评估了五种具有不同架构的深度学习模型。恐惧级别是通过生理信号情感分析数据库（DEAP）中的效价、唤醒和支配度评级来定义的。我们还对16名目标被试进行了少样本个性化，即使用1-3个校准试验对LOSO模型进行微调，在匹配的测试集上测量校准增益，并考察了与被试间及校准/测试划分相关的校准增益影响因素。Macro-F1分数范围为……（摘要原文在此处截断）

    arXiv:2612.16205v1 Announce Type: new  Abstract: Although electroencephalography (EEG)-based emotion recognition can achieve high classification performance, generalization to previously unseen trials and subjects remains challenging. The effectiveness and stability of personalization based on only a few trials also remain insufficiently understood. This study evaluated five deep learning models with distinct architectures using window-wise, trial-wise, and leave-one-subject-out (LOSO) cross-validation (CV) on 144 EEG trials from 28 participants. Fear levels were defined using valence, arousal, and dominance ratings from the Database for Emotion Analysis Using Physiological Signals (DEAP). We also conducted few-trial personalization for 16 target subjects by fine-tuning LOSO models with 1-3 calibration trials, measured calibration gains on matched test sets, and examined factors associated with calibration gain across subjects and calibration/test partitions. Macro-F1 scores ranged fro
    
[^147]: BraidKV：面向智能体 LLM 服务的带宽需求感知 KV 缓存放置

    BraidKV: Bandwidth-Demand-Aware KV Cache Placement for Agentic LLM Serving

    [https://arxiv.org/abs/2612.16196](https://arxiv.org/abs/2612.16196)

    BraidKV 面向智能体 LLM 服务提出带宽需求感知的 KV 缓存放置策略，依据每个请求的加载时间预算将其 KV 块拆分到各存储层级，使并发加载与预填充计算保持同步，从而以最小的快速层级占用避免 GPU 停顿。

    

    智能体式 LLM 工作负载会在多轮交互中重复使用长且不断增长的上下文。因此，服务系统将 KV 张量缓存于由 HBM、DRAM 和 SSD 组成的存储层级中，并逐层地将 KV 加载与预填充计算重叠执行。为了决定每份 KV 应存放在哪个层级，现有系统依赖复用概率，将最可能被复用的 KV 保留在最快的层级中。我们观察到，在逐层重叠执行的情况下，这一准则忽略了导致 GPU 停顿的真正原因：只有当加载落后于计算时，较低层级的命中才会造成 GPU 停顿，因此最快被复用的 KV 未必需要存放在最快的层级。我们提出 BraidKV，它依据每个请求必须以多快的速度加载 KV 来进行放置，而非依据 KV 将在多快之后被复用。BraidKV 将每个请求的 KV 块拆分到各层级中，使其并发加载能够跟上预填充的进度。它根据每个请求的工具调用预测其加载时间预算，选择占用最快层级空间最小的拆分方式，并进行……（原文摘要在此处截断）

    arXiv:2612.16196v1 Announce Type: cross  Abstract: Agentic LLM workloads reuse long, growing contexts across many turns. Serving systems therefore cache KV tensors in a storage hierarchy of HBM, DRAM, and SSD, and overlap KV loading with prefill computation layer by layer. To decide which tier holds each KV, existing systems rely on reuse probability, keeping the KV most likely to be reused in the fastest tiers. We observe that under layerwise overlap, this criterion misses what causes GPU stalls: a lower-tier hit stalls the GPU only when loading falls behind computation, so the KV reused soonest may not need to reside in the fastest tier. We present BraidKV, which places KV by how fast each request must load it rather than how soon the KV will be reused. BraidKV splits each request's KV blocks across tiers so that their concurrent loading keeps pace with prefill. It predicts each request's loading-time budget from its tool call, chooses splits with minimal fast-tier occupancy, evicts 
    
[^148]: 用于学习可解释非马尔可夫动力学的可微分更新网络

    Differentiable renewal networks for learning interpretable non-Markovian dynamics

    [https://arxiv.org/abs/2612.16195](https://arxiv.org/abs/2612.16195)

    该论文揭示了预测性压缩与参数敏感性之间的根本性“敏感性-压缩鸿沟”，并提出可微分更新网络（DRNs），利用连续时间概率时钟学习可解释的等待时间规律，从部分观测数据中恢复非马尔可夫系统的隐藏时间动力学。

    

    准确预测一个动力学系统如何演化，并不一定能揭示其背后的机制。在历史往往只能被部分观测的非马尔可夫系统中，神经微分方程和状态空间模型可以在不显式恢复支配状态转移的时间规律的情况下复现轨迹。本文证明，即使在固定参数设置下进行精确的预测性压缩，也可能破坏参数敏感性，从而揭示了一个根本性的“敏感性-压缩鸿沟”：对预测不可见的潜在动力学在学习过程中仍可能是不可或缺的。为弥合这一鸿沟，我们提出了可微分更新网络（DRNs），这是一种连续时间神经框架，通过灵活的概率时钟学习等待时间规律及其对上下文的非线性依赖。精确编译与敏感性感知的约简使推断具备可扩展性，同时保留概率结构。从种群快照出发，DRNs 能够恢复隐藏的时间规律……

    arXiv:2612.16195v1 Announce Type: new  Abstract: Accurately predicting how a dynamical system evolves does not necessarily reveal its underlying mechanisms. In non-Markovian systems, where histories are often partially observed, neural ODEs and state-space models can reproduce trajectories without explicitly recovering the timing laws governing transitions. Here we show that even exact predictive compression at a fixed parameter setting can destroy parameter sensitivities, revealing a fundamental sensitivity-compression gap: latent dynamics invisible to prediction can remain indispensable for learning. To bridge this gap, we introduce differentiable renewal networks (DRNs), a continuous-time neural framework that learns waiting-time laws and their nonlinear dependence on context through flexible probabilistic clocks. Exact compilation and sensitivity-aware reduction enable scalable inference while preserving probabilistic structure. From population snapshots, DRNs recover hidden timing
    
[^149]: HydraLTV：面向网约车平台生命周期价值预测的异构行为条件扩散模型

    HydraLTV: Heterogeneous Behavior-Conditioned Diffusion for Lifetime Value Prediction in Ride-Hailing Platforms

    [https://arxiv.org/abs/2612.16191](https://arxiv.org/abs/2612.16191)

    HydraLTV提出了一种异构行为条件扩散框架，通过异构上下文编码器解决用户行为与LTV之间的对齐失配问题，并联合建模多时间跨度的生命周期价值预测，从而优化网约车平台的长期用户运营与营销策略。

    

    客户生命周期价值的多时间跨度预测对于优化长期用户参与度和营销策略至关重要。然而，现有的LTV解决方案通常依赖于有限数量的静态专家模型，并将不同时间跨度视为独立的预测任务。这类方法在网约车平台上表现不佳，主要源于两个关键挑战：（一）多样且异构的用户行为与其LTV之间存在严重的对齐失配（相似的行为可能导致差异巨大的LTV，反之亦然）；（二）难以联合建模多个时间跨度，因为不同的价值尺度和分布会造成优化上的权衡。为解决这些挑战，我们提出了HydraLTV，一种新颖的异构行为条件扩散框架，用于多时间跨度LTV预测。具体而言，我们设计了一个异构上下文编码器，用于对齐用户内部的跨粒度行为

    arXiv:2612.16191v1 Announce Type: new  Abstract: Customer lifetime value (LTV) prediction over multiple time horizons is crucial for optimizing long-term user engagement and marketing strategies. However, existing LTV solutions typically rely on a limited number of static experts and treat different horizons as independent prediction tasks. Such approaches fall short in ride-hailing platforms due to two critical challenges: (i) diverse and heterogeneous user behaviors that exhibit a severe alignment mismatch with their LTVs (where similar behaviors can result in vastly different LTVs, and vice versa), and (ii) the difficulty of jointly modeling multiple horizons whose different value scales and distributions create optimization trade-offs. To address these challenges, we propose HydraLTV, a novel heterogeneous behavior-conditioned diffusion framework for multi-horizon LTV prediction. Specifically, we design a heterogeneous context encoder that aligns intra-user cross-grained behaviors 
    
[^150]: SEGPrompt：面向多域预训练的结构熵引导图提示学习

    SEGPrompt: Structural Entropy Guided Graph Prompt Learning for Multi-Domain Pre-Training

    [https://arxiv.org/abs/2612.16182](https://arxiv.org/abs/2612.16182)

    该论文提出SEGPrompt框架，通过最小化结构熵构建层次化编码树来生成领域与层级特定的图提示，避免结构冗余和噪声导致的负迁移，从而在多域预训练中实现对未见目标图的有效且鲁棒的知识迁移。

    

    图提示学习已成为一种在多样图域之间进行知识迁移的参数高效范式。尽管现有研究专注于设计提示策略以在表示空间中对齐来自源图和目标图的数据，但它们往往忽视了由结构冗余和噪声引起的负迁移。为了解决这一问题，我们提出了SEGPrompt，一个以结构熵为指导的图提示学习框架，旨在实现对未见目标图的有效且鲁棒的知识迁移。在预训练阶段，SEGPrompt通过最小化结构熵构建紧凑的层次化编码树，这些编码树作为生成领域特定和层级特定提示的骨干，能够在不同结构粒度上对齐多域知识。在下游适配阶段，SEGPrompt沿着目标编码树从粗粒度社区传播结构上下文。

    arXiv:2612.16182v1 Announce Type: new  Abstract: Graph prompt learning has emerged as a parameter-efficient paradigm for knowledge transfer across diverse graph domains. While existing studies focus on designing prompt strategies to align data from source and target graphs in the representation space, they often overlook the negative transfer induced by structural redundancy and noise. To address this issue, we propose SEGPrompt, a Structural Entropy-guided Graph Prompt learning framework designed for effective and robust knowledge transfer to unseen target graphs. During the pre-training phase, SEGPrompt constructs compact hierarchical encoding trees by minimizing structural entropy. These trees serve as the backbone for generating domain-specific and level-specific prompts that align multi-domain knowledge across varying structural granularities. In the downstream adaptation phase, SEGPrompt propagates structural contexts along the target encoding tree from coarse-grained communities
    
[^151]: 我们能干预深度学习天气预报模型吗？——机遇与展望

    Can we intervene in a Deep Learning Weather Prediction Model? --- Opportunities and Perspectives

    [https://arxiv.org/abs/2612.16160](https://arxiv.org/abs/2612.16160)

    本文首次将机制可解释性方法（线性探针与多种机制干预技术）应用于深度学习天气预报模型Aurora，以验证其内部是否学到了物理动力学，并探索无需重新训练即可直接修正预报的新途径。

    

    深度学习天气预报（DLWP）模型在全局预报技巧上已可与数值天气预报相媲美，但其不透明性限制了对底层物理动力学的验证。诸如积分梯度等可解释AI技术只能近似输入输出敏感性或部分梯度，既无法揭示模型内部的概念，也无法实现模型内部的调整。相比之下，针对大语言模型的机制可解释性研究使用线性探针读取内部概念，并通过机制干预直接引导预测。在DLWP中，这类方法可以验证模型是否学到了物理动力学，并在无需重新训练或后处理的情况下实现有针对性的预报修正，但其应用在很大程度上尚未被探索。本文对DLWP模型Aurora应用线性探针，随后进行四种机制干预：普通引导、多层引导和MERA引导等（摘要在此处截断）。

    arXiv:2612.16160v1 Announce Type: new  Abstract: Deep learning weather prediction (DLWP) models achieve competitive global skill compared to numerical weather prediction, yet their opacity limits verification of underlying physical dynamics. Explainable AI techniques, such as Integrated Gradients, approximate input-output sensitivities or partial gradients without revealing internal concepts or enabling internal model adaptation. In contrast, mechanistic interpretability research on large language models uses linear probes to read out internal concepts and mechanistic interventions to steer predictions directly. In DLWP, such methods could validate whether the model learned physical dynamics and enable targeted forecast corrections without retraining or post-processing, but their application remains largely unexplored. Here, we apply linear probing to the DLWP model Aurora, followed by four mechanistic interventions: vanilla steering, multi-layer steering, and MERA steering, alongside 
    
[^152]: 缩放定律对血糖基础模型并非普遍适用

    Scaling laws are not universal for glucose foundation models

    [https://arxiv.org/abs/2612.16153](https://arxiv.org/abs/2612.16153)

    本研究通过训练364个血糖基础模型发现缩放定律并非普遍适用：扩大模型规模很少带来收益，而增加新的血糖数据通常更有效，但其收益随预测时间跨度的增长而递减。

    

    基础模型的构建者通常使用基于训练损失测量的缩放定律来规划数据和计算资源。然而，血糖基础模型是从有限的连续血糖监测数据中学习的，因此我们并不知道规模的扩大是否能改善其下游任务。在本研究中，我们使用来自2,660名患者的5,750万条血糖读数训练了364个模型，改变了模型大小、新增读数数量、训练轮数、步长和编码方式（数字或标记），并测试了预测任务和六项下游任务。从100万到10亿参数范围内，我们发现更大的模型很少带来帮助，但更多的新数据往往有效。当新增读数增加十倍时，数字编码模型在提前5分钟预测的误差下降了7.4%，但在提前2小时预测时仅下降1.1%。对于下游预测任务，新增读数改善了年龄组预测，但对次日血糖达标时间预测几乎没有影响。通过增加训练轮数或更细的步长来重复利用读数，其效果大多不如新增读数。血糖基础模型的构建者应当……（原文摘要此处截断）

    arXiv:2612.16153v1 Announce Type: new  Abstract: Foundation model builders use scaling laws measured on training loss to plan data and compute. However, glucose foundation models learn from limited continuous glucose monitoring data, so we do not know whether scale improves their downstream tasks. Here we trained 364 models on 57.5 million glucose readings from 2,660 patients, varying size, new readings, epochs, stride and encoding (numbers or tokens), and tested forecasting and six downstream tasks. From 1 million to 1 billion parameters, we found a larger model rarely helped, but more new data often did. With ten times more new readings, number-reading models' forecast error fell 7.4% 5 minutes ahead but only 1.1% 2 hours ahead. For downstream prediction, new readings improved age-group prediction but barely changed next-day time-in-range prediction. Reusing readings through more epochs or a finer stride mostly helped less than new readings. Builders of glucose foundation models shou
    
[^153]: 视觉状态-注意力停滞：用于检测与摆脱VLA故障的方法

    Visual State-Attention Stagnation for Detecting and Escaping VLA Failures

    [https://arxiv.org/abs/2612.16143](https://arxiv.org/abs/2612.16143)

    该论文发现了VLA模型陷入无效动作循环时的视觉状态-注意力停滞（VSAS）现象，并据此提出了免训练的故障检测器与AVS方法，以检测故障并帮助模型摆脱无效动作循环。

    

    视觉-语言-动作（VLA）模型有望实现通用机器人操作，然而当前最先进的方法常常陷入无效动作的循环中，在几乎不变的观测下重复相似的动作，直到执行预算耗尽，从而导致任务失败。现有的故障检测或恢复方法通常依赖于辅助模型、标注的故障数据或重复的策略前向传播，限制了其在实际部署中的实用性。在此类循环中，我们转而深入策略内部进行观察，发现其视觉状态和与动作相关的视觉注意力在多次决策之间几乎不发生变化，我们将这一现象称为视觉状态-注意力停滞。基于此，我们提出了一种免训练的故障检测器，该检测器随时间累积每次决策的VSAS分数，并在VSAS持续存在时发出故障警报。为了打破这些循环，我们进一步提出了AVS（放大视觉状态），一种免训练的（方法）

    arXiv:2612.16143v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) models may enable general-purpose robotic manipulation, yet current state of the arts are often trapped in loops of ineffective actions, repeating similar actions from nearly unchanged observations until the execution budget runs out, leading to task failure. Existing approaches to detect or recover from failures typically rely on auxiliary models, labeled failure data, or repeated policy forward passes, limiting their practicality at deployment. In such loops, we instead look inside the policy and observe that its visual state and action-related visual attention jointly change little across decisions, a phenomenon we coin Visual State-Attention Stagnation (VSAS). Building on this, we propose a training-free failure detector that accumulates a per-decision VSAS score over time and raises a failure alarm when VSAS persists. To break these loops, we further propose AVS (Amplified Visual State), a training-fre
    
[^154]: Glial-MoE：面向持续学习混合专家模型的可学习专家维护机制

    Glial-MoE: Learnable expert maintenance for continual mixture-of-experts

    [https://arxiv.org/abs/2612.16137](https://arxiv.org/abs/2612.16137)

    该论文提出Glial-MoE，一种通过在优化器检查点副本上进行反事实评估来训练的可学习控制器，用于在持续学习中选择专家的维护方式（保护、重置、拆分、合并或调整更新强度），在数字分类器和预训练稀疏语言模型上均提升了领域记忆的保留能力。

    

    当某个领域重新出现时，控制器能否通过改变专家的更新方式来保留有用的专家？我们通过在相同优化器检查点的副本上、对相同的未来样本尝试替代动作来训练控制器。在一个四专家数字分类器中，将状态与结果匹配主要帮助一个“保护与重置”控制器避免采取比普通更新更差的动作。在提供拆分与合并操作的情况下，改变后续决策的决策者会颠倒两个初始动作的平均排名。一个三动作控制器在相同更新次数下比调优过的SGD高出0.89个百分点，但当普通更新获得相当的CPU时间时则落后0.70个百分点。在一个预训练的稀疏语言模型中，我们在两个中间领域期间尝试了所有九种方式，对最繁忙的最后块专家适配器应用普通、半尺寸或零更新。选择在评分文档上最能保留第一个领域的路径获得了0.000340 nats的增益。

    arXiv:2612.16137v1 Announce Type: cross  Abstract: When a domain returns, can a controller preserve useful experts by changing how they are updated? We train controllers by trying alternative actions at copies of the same optimizer checkpoint on identical future examples. In a four-expert digit classifier, matching states to outcomes mainly helped a protection-and-reset controller avoid actions worse than ordinary updates. With Split and Merge available, changing who made later decisions reversed the average ranking of two first actions. A three-action controller beat tuned SGD by 0.89 percentage points at equal update count, then fell behind by 0.70 points when ordinary updates received comparable CPU time. In a pretrained sparse language model, we tried all nine ways to apply ordinary, half-sized or zero updates to the busiest final-block expert adapters during two intervening domains. Choosing the path that best retained the first domain on the scoring documents gained 0.000340 nats
    
[^155]: 基于潜在常微分方程的不规则采样时间序列生成式聚类

    Generative Clustering of Irregularly Sampled Time Series with Latent ODEs

    [https://arxiv.org/abs/2612.16129](https://arxiv.org/abs/2612.16129)

    该论文提出L-ODE-GM生成式框架，将连续时间潜在ODE动力学与高斯混合先验相结合，实现不规则采样时间序列的联合聚类与重建，在多个真实与合成数据集上优于现有基线方法。

    

    对不规则采样的时间序列进行聚类具有挑战性，原因在于观测数据稀疏、含噪且长度不一。我们提出了带高斯混合的潜在常微分方程（L-ODE-GM），这是一个将连续时间潜在动力学与高斯混合先验相结合的生成式框架，可用于轨迹的联合聚类与重建。我们在合成玩具轨迹、MuJoCo运动动力学以及真实世界语音序列上，对L-ODE-GM在聚类、插值和外推任务上进行了评估。实验结果表明，相较于循环神经网络基线和事后聚类基线，该方法在聚类与重建性能上均有提升，尤其是在不规则时间采样条件下。我们还研究了不同的编码器-解码器架构，以及该方法对不同程度采样不规则性、观测噪声和有限观测上下文的鲁棒性。此外，我们进一步证明了交叉折叠聚类稳定性在无监督评估中的有效性。

    arXiv:2612.16129v1 Announce Type: new  Abstract: Clustering irregularly sampled time series is challenging due to sparse, noisy, and variable-length observations. We propose Latent Ordinary Differential Equation with Gaussian Mixture (L-ODE-GM), a generative framework that integrates continuous-time latent dynamics with a Gaussian-mixture prior for joint trajectory clustering and reconstruction. We evaluate L-ODE-GM on synthetic toy trajectories, MuJoCo locomotion dynamics, and real-world speech sequences across clustering, interpolation, and extrapolation tasks. Experimental results demonstrate improved clustering and reconstruction performance over recurrent and post-hoc clustering baselines, particularly under irregular temporal sampling. We also investigate different encoder--decoder architectures and robustness to varying sampling irregularity, observation noise, and limited observation contexts. We further demonstrate the effectiveness of cross-fold clustering stability for unsup
    
[^156]: 去中心化在线黎曼优化的近最优遗憾

    Nearly Optimal Regret for Decentralized Online Riemannian Optimization

    [https://arxiv.org/abs/2612.16122](https://arxiv.org/abs/2612.16122)

    提出完全去中心化算法DMI-OGD，通过隐式近端更新与加权Fréchet均值共识相结合，在Hadamard流形上首次实现去除曲率依赖的近最优遗憾界——测地凸损失下为O(N^{5/4}ρ^{-1/2}√T)，强测地凸损失下为O(N^{3/2}ρ^{-1}log T)。

    

    Hadamard流形上的去中心化在线黎曼优化产生于决策空间本质上非欧几里得的去中心化学习问题中。现有的一阶方法对于测地凸损失函数通常给出依赖曲率的遗憾界，其阶为 $\mathcal{O}(N^{5/4}\rho^{-1/2}\sqrt{\zeta T})$，其中 $N$ 是智能体数量，$\rho$ 表示通信矩阵的谱隙，$T$ 是时间范围，$\zeta$ 是依赖曲率的因子。为了克服这一局限，我们提出了去中心化流形隐式在线梯度下降（DMI-OGD），这是一种完全去中心化的算法，它将隐式近端更新与加权Fréchet均值共识相结合。对于测地凸损失，DMI-OGD 实现了不含曲率因子的遗憾界 $\mathcal{O}(N^{5/4}\rho^{-1/2}\sqrt{T})$。对于强测地凸损失，它实现了 $\mathcal{O}(N^{3/2}\rho^{-1}\log T)$ 的遗憾界。

    arXiv:2612.16122v1 Announce Type: new  Abstract: Decentralized online Riemannian optimization on Hadamard manifolds arises in decentralized learning problems with intrinsically non-Euclidean decision spaces. Existing first-order methods typically yield curvature-dependent regret bounds of order $\mathcal{O}(N^{5/4}\rho^{-1/2}\sqrt{\zeta T})$ for geodesically convex losses, where $N$ is the number of agents, $\rho$ denotes the spectral gap of the communication matrix, $T$ is the time horizon, and $\zeta$ is a curvature-dependent factor. To overcome this limitation, we propose Decentralized Manifold Implicit Online Gradient Descent (DMI-OGD), a fully decentralized algorithm that combines an implicit proximal update with weighted Fr\'echet mean consensus. For geodesically convex losses, DMI-OGD achieves a curvature-free regret bound of $\mathcal{O}(N^{5/4}\rho^{-1/2}\sqrt{T})$. For strongly geodesically convex losses, it achieves a regret bound of $\mathcal{O}(N^{3/2}\rho^{-1}\log T)$. To
    
[^157]: 从优化视角理解地球物理反演中的神经网络重参数化

    Understanding Neural Network Reparameterization in Geophysical Inversion from an Optimization Perspective

    [https://arxiv.org/abs/2612.16121](https://arxiv.org/abs/2612.16121)

    从优化视角揭示地球物理反演中测试时学习的收益不仅源于网络的归纳偏置，还源于优化器的隐式偏置，并且学习率可用于调控反演模型边界的光滑度与目标体的紧凑度。

    

    神经网络重参数化方法，也称为测试时学习（TTL）方法或隐式神经表示方法，近年来已成为地球物理反演中一种颇有前景的方法。这些方法提供了隐式正则化效应，可以与显式正则化相互补充。以往的研究主要集中在有效的神经网络架构上，而这些方法在反演过程中如何学习却鲜少受到关注。借鉴监督学习中关于隐式正则化的研究，我们表明TTL的收益不仅来自网络的归纳偏置，还来自优化器的隐式偏置。我们发现可以通过调整学习率来控制反演地球物理模型中边界的光滑度和目标体的紧凑度。我们比较了锐度值（损失景观在极限处的曲率），并展示了“弹弓效应”（即学习开始阶段损失先上升，之后……）

    arXiv:2612.16121v1 Announce Type: new  Abstract: Neural network reparameterization methods, also called test-time learning (TTL) methods or implicit neural representation methods, have recently emerged as a promising approach for geophysical inversion. These methods provide implicit regularization effects, that can complement explicit regularization. Previous studies have focused on effective neural network architectures, but how these methods learn during an inversion has received little attention. Drawing on studies of implicit regularization in supervised learning, we show that the benefits of TTL come not only from the inductive bias of the network but also from the implicit bias of the optimizer. We find that the learning rate can be tuned to control smoothness of boundaries and compactness of target in inverted geophysical models. We compare sharpness values (curvature of the loss landscape at a limit) and show the catapult effect (loss increases at beginning of learning, before 
    
[^158]: ReTRY：跨交互阶数与指数生成解释的可复用树表示

    ReTRY: Reusable Tree Representations Yielding Explanations across Interaction Orders and Indices

    [https://arxiv.org/abs/2612.16101](https://arxiv.org/abs/2612.16101)

    ReTRY 通过将与阶数和指数无关的计算编译为最小维度的可复用状态，实现了树集成交互解释的高效复用——首次查询运行时间与现有基线相当，而后续每次查询仅需不到 1 微秒。

    

    arXiv:2612.16101v1 公告类型：新论文 摘要：解释树集成模型通常需要针对多个交互阶数和指数进行多次交互归因。每种选择都会产生不同的视角，并揭示仅靠特征级分数无法捕捉的结构。为了获得此类解释，现有方法（如 TreeSHAP-IQ 和 Quadrature-TreeSHAP）必须针对每个指数和阶数重新运行，这导致了冗余的重复计算。为填补这一空白，我们形式化了“编译-查询”问题：将与阶数和指数无关的计算编译成一个可复用的状态。我们提出了 ReTRY，它构建了一个最小维度的编译状态，足以支持对覆盖所有基数的交互指数的查询。实验表明，即使包含编译过程，ReTRY 在首次查询时的运行时间也与基线方法相当，而后续每次查询的回答时间不到 1 微秒。

    arXiv:2612.16101v1 Announce Type: new  Abstract: Explaining tree ensembles often requires multiple interaction attributions across indices and orders. Each choice yields a different view and reveals structure that feature-wise scores alone cannot. To obtain such explanations, existing methods such as TreeSHAP-IQ and Quadrature-TreeSHAP must be rerun for each index and order. This approach results in redundant recomputation. To address this gap, we formalize the Compile-Query problem. In this problem, order- and index-independent computations are compiled into a reusable state. We propose ReTRY, which builds a compiled state of minimal dimension that is sufficient for queries over all cardinal interaction indices. Empirically, even including compilation, ReTRY matches the runtime of baselines on the first query and answers each later query in less than 1 microsecond.
    
[^159]: CUPA：基于大语言模型反事实画像的广告主返点分配直接增益学习

    CUPA: Direct Uplift Learning with LLM Counterfactual Profiles for Advertiser Rebate Allocation

    [https://arxiv.org/abs/2612.16098](https://arxiv.org/abs/2612.16098)

    该论文提出了CUPA框架，利用大语言模型生成反事实画像并通过直接的激励后响应-增益分解，识别真正受返点激励影响而采纳预算提升建议的广告主，从而实现更有效的广告主返点分配。

    

    在线平台广泛使用激励手段来影响用户决策，因此增益建模成为识别在干预下行为最可能发生变化的个体的关键技术。现有研究主要聚焦于面向消费者的促销活动，如优惠券、折扣和返现。相比之下，我们研究了一个较少被探索的广告主侧激励场景：广告平台通过弹窗提醒和基于广告支出的条件返点，鼓励广告主采纳预算提升建议。这一决策需要识别哪些广告主的采纳行为是真正由激励所提升的，而非那些本来就会自然采纳的广告主，同时还要应对结果稀疏和缺乏反事实反馈的挑战。我们提出了CUPA，一个由大语言模型增强的增益学习框架。CUPA引入了直接的激励后响应-增益分解方法，联合预测有激励情况下的采纳概率以及……（原文摘要在此处截断）

    arXiv:2612.16098v1 Announce Type: new  Abstract: Online platforms widely use incentives to influence user decisions, making uplift modeling key to identifying individuals whose behavior is most likely to change under an intervention. Existing studies mainly focus on consumer-facing promotions such as coupons, discounts, and cashback. In contrast, we study a less-explored advertiser-side incentive setting, where an advertising platform encourages advertisers to adopt budget-increase recommendations through pop-up reminders and conditional rebates on advertising expenditure. The resulting decision requires identifying advertisers whose adoption is genuinely increased by the incentive, rather than those who would adopt naturally, despite sparse outcomes and absent counterfactual feedback. We propose CUPA, an LLM-augmented uplift learning framework. CUPA introduces a direct post-incentive response-uplift decomposition, which jointly predicts the adoption probability under incentive and the
    
[^160]: 教掩码扩散语言模型学会“保持沉默”

    Teaching Masked Diffusion Language Models to Say Nothing

    [https://arxiv.org/abs/2612.16095](https://arxiv.org/abs/2612.16095)

    提出 Token 弃权训练（TAT），通过引入专用空 token（<|null|>）教会掩码扩散语言模型放弃填充不必要的掩码位置，从而在单步扩散中完成模板填充，实现 100% 模式合规且吞吐量达同等规模自回归模型的 3.8 倍。

    

    掩码扩散语言模型（MDLM）必须填充每一个给定的掩码位置，即使目标文本并不需要填满所有位置。由于缺乏放弃填充不必要位置的能力，MDLM 在结构化模板填充任务上几乎完全失败。近期工作通过特殊 token 来调整序列长度以实现变长生成，但动态调整长度需要顺序编辑，并且在需要同时填充大量稀疏槽位时表现不佳。为解决这一问题，我们保持模板固定不变，并提出了 Token 弃权训练，教 MDLM 使用专用的空 token（<|null|>）来填充未使用的掩码位置。TAT 在单次扩散步骤中即可填充整个模板，同时实现 100% 的模式合规性，并以 3.8 倍的吞吐量接近同等规模的自回归模型。域外和跨任务迁移实验表明，TAT 能够将弃权能力进行泛化。

    arXiv:2612.16095v1 Announce Type: new  Abstract: Masked diffusion language models (MDLMs) must fill every supplied mask position, even when the target text does not require every position to be filled. Without the ability to abstain from filling unnecessary positions, MDLMs fail almost completely at structured template infilling. Recent work addresses variable-length generation via special  and  tokens to resize the sequence, but dynamic resizing requires sequential edits and struggles when many sparse slots must be filled simultaneously. To address this, we keep the template fixed and introduce Token Abstention Training (TAT), which teaches MDLMs to fill unused mask positions with a dedicated null token (<|null|>). TAT achieves 100% schema compliance while filling entire templates in a single diffusion step, approaching a size-equivalent autoregressive model at 3.8x the throughput. Out-of-domain and cross-task transfer experiments demonstrate that TAT generalizes abstention capabiliti
    
[^161]: 具有相关扰动的工具变量因果表征学习

    Instrumental-Variable Causal Representation Learning with Correlated Disturbances

    [https://arxiv.org/abs/2612.16087](https://arxiv.org/abs/2612.16087)

    本文提出IV-CRL方法，证明了在相关扰动和未测量混杂存在的情况下，工具变量仍可从潜变量的线性混合中一致地识别并恢复真实的因果有向图结构。

    

    我们研究工具变量（IV）如何从潜变量的线性混合中识别因果图。每个工具变量直接影响一个未知的潜变量，且每个潜变量至少拥有一个工具变量。跨测量的比例效应可以识别共享同一目标的工具变量。如果任意两个或多个载荷列的混合比每个组成列包含更多的非零元素，稀疏性即可识别载荷矩阵，无环性则将其与对应目标匹配。即使在存在未测量混杂因素的情况下，该图仍然是可识别的。我们在附加条件下建立了图选择的一致性。我们的估计器IV-CRL以趋于1的概率将每条真实边排序在每条不存在的边之上，并通过阈值化恢复精确的有向图。在与基因表达数据校准的模拟实验中，这种排序在对精确稀疏性的适度偏离下通常仍能保持。在高斯链模拟中，IV-CRL以更高的准确率恢复了正确的骨架结构。

    arXiv:2612.16087v1 Announce Type: cross  Abstract: We study how instrumental variables (IVs) identify a causal graph from linear mixtures of latent variables. Each IV directly affects one unknown latent variable, and every latent variable has at least one IV. Proportional effects across measurements identify IVs that share a target. If every mixture of two or more loading columns has more nonzero entries than each contributing column, sparsity identifies the loadings and acyclicity matches them to their targets. The graph is identifiable even under unmeasured confounding. We establish graph selection consistency under additional conditions. With probability tending to one, our estimator, IV-CRL, ranks every true edge above every absent edge and recovers the exact directed graph by thresholding. In simulations calibrated to gene expression data, this ordering often survived modest departures from exact sparsity. In Gaussian chain simulations, IV-CRL recovered the correct skeleton more o
    
[^162]: APRO-MoE：面向高效SSD支持的MoE服务的自适应精度卸载系统

    APRO-MoE: Adaptive Precision Offloading for Efficient SSD-backed MoE Serving

    [https://arxiv.org/abs/2612.16084](https://arxiv.org/abs/2612.16084)

    APRO-MoE提出嵌套权重表示方法，在内存中为每个专家保留可执行的低精度基础版本，仅在进行精度升级时从SSD读取缺失的精细化数据，并结合基于路由历史的自适应精度选择策略，实现高效的本地MoE推理服务。

    

    当混合专家模型（MoE）的专家权重超过CPU和GPU内存的总容量时，统一降低权重精度可能会降低模型质量，而按需从SSD加载整个专家则可能导致推理停顿。后一个问题在预填充和并发解码阶段尤为突出，因为单次前向传播可能激活的专家数量超过内存所能容纳的数量。我们提出了APRO-MoE，一个面向本地MoE推理的自适应精度卸载系统。其嵌套权重表示在内存中为每个专家保留一个可执行的低精度基础版本，因此只有精度升级才需要SSD读取，并且仅获取缺失的精细化数据。我们设计了一种策略，利用最近的路由历史，根据累积的门控权重选择专家进行更高精度的升级，并在该集合中为频繁调用的专家提供GPU优先级。我们的CPU和GPU内核基于嵌套表示进行运算，提升了……

    arXiv:2612.16084v1 Announce Type: new  Abstract: When the expert weights of a mixture-of-experts (MoE) model exceed the combined capacity of CPU and GPU memory, uniformly lowering their precision can degrade model quality, while loading whole experts from SSD on demand can stall inference. The latter problem is particularly pronounced during prefill and concurrent decoding, when a single forward pass may activate more experts than memory can hold. We present APRO-MoE, an adaptive precision offloading system for local MoE inference. Its nested weight representation keeps an executable low-precision base for every expert in memory, so only precision upgrades require SSD reads, and only the missing refinement data are fetched. We design a policy that uses recent routing history to select experts for higher precision by accumulated gating weight and gives frequently invoked experts within that set priority on the GPU. Our CPU and GPU kernels operate on the nested representation, increasing
    
[^163]: Video-CER：基于反事实证据奖励的无标注接地视频理解

    Video-CER: Annotation-Free Grounded Video Understanding via Counterfactual Evidence Rewards

    [https://arxiv.org/abs/2612.16076](https://arxiv.org/abs/2612.16076)

    Video-CER 提出了一种无需时序标注的强化学习框架，通过充分性与必要性两种反事实证据奖励，让视频问答模型在回答问题的同时学会定位支持答案的视频片段，从而实现无标注的接地视频理解。

    

    视频问答模型往往能给出正确答案，却不揭示答案在视频中的哪个部分得到支持，导致预测结果难以验证。时序定位试图解决这一问题，但其训练通常依赖昂贵、含噪且难以规模化的时序标注。我们提出 Video-CER（基于反事实证据奖励的视频理解），这是一个仅凭问答标签即可学习定位能力的强化学习框架。在组相对策略优化（GRPO）训练过程中，策略在给出答案的同时引用时间片段，并由一个冻结的证据评分器通过两种反事实奖励对其进行评估：充分性奖励倾向于那些能够独立支持答案的片段，必要性奖励则倾向于那些被移除后会削弱答案支持的片段。在有接地视频问答、时序定位和通用视频问答等基准测试中，Video-CER 在无需任何时序标注的情况下提升了定位性能。

    arXiv:2612.16076v1 Announce Type: cross  Abstract: Video question answering models often answer correctly without revealing where in the video the answer is supported, making predictions hard to verify. Temporal grounding tries to address this, but training it typically relies on temporal annotations that are expensive, noisy, and hard to scale. We propose Video-CER (Video understanding with Counterfactual Evidence Rewards), a reinforcement learning framework that learns grounding from question-answer labels alone. During Group Relative Policy Optimization (GRPO) training, the policy cites temporal segments alongside its answer, and a frozen evidence scorer evaluates them with two counterfactual rewards. The sufficiency reward favors segments that alone support the answer, and the necessity reward favors segments whose removal weakens support for the answer. Across grounded VideoQA, temporal grounding, and general VideoQA benchmarks, Video-CER improves localization without any temporal
    
[^164]: 领域理论价值几何？基于溯因局部信用训练的规则编译网络的数据效率

    What Is a Domain Theory Worth? Data Efficiency of Rule-Compiled Networks Trained by Abductive Local Credit

    [https://arxiv.org/abs/2612.16069](https://arxiv.org/abs/2612.16069)

    该论文提出将专家领域规则（与/或/m选n理论）编译进神经网络，并采用无需梯度传播的溯因局部信用规则进行训练——仅需至多64个样本即可完成反馈权重初始化，同时将领域理论本身的价值与训练增益分离量化，显著提升了小样本场景下的数据效率。

    

    许多问题都带有专家规则，但标注样本稀少。我们探讨这些规则对神经网络的价值，并以数据、参数和计算量来衡量。以“与/或/m选n”理论形式编写的规则被编译进一个网络，其单元携带学习到的确定度以及可能非单调的判定结果。该网络通过溯因局部信用进行训练：符号理论修正的修复逻辑逐个样本为其规则单元分配目标，每个单元通过局部delta规则向其目标学习。训练过程中不传播梯度；反馈权重仅需对至多64个样本执行一次反向传播即可完成初始化。在十项预注册研究和一项预注册再分析中，我们在启动子识别、剪接位点、井字棋、MONK问题以及三个在方法开发阶段留出的UCI领域理论数据集上，将“提供领域理论本身的价值”与“训练带来的增益”区分开来。规则编译的神经网络……

    arXiv:2612.16069v1 Announce Type: new  Abstract: Many problems come with expert rules but few labelled examples. We ask what such rules are worth to a neural network, measured in data, parameters and computation. Rules written as AND/OR/m-of-n theories are compiled into a network whose units carry a learned certainty and a possibly non-monotone verdict. The network is trained by abductive local credit: the repair logic of symbolic theory revision assigns targets to its rule units, example by example, and each unit learns toward its target with a local delta rule. No gradient is propagated during training; the feedback weights are initialised once with a single backward pass over at most 64 examples. In ten preregistered studies and a preregistered re-analysis, on promoters, splice junctions, tic-tac-toe, the MONK problems and three UCI domain theories held out from the method's development, we separate what supplying the theory is worth from what the training adds. The rule-compiled ne
    
[^165]: 高斯协方差草图中的有限分辨率信息

    Finite-Resolution Information in Gaussian Covariance Sketches

    [https://arxiv.org/abs/2612.16060](https://arxiv.org/abs/2612.16060)

    该论文证明了高斯协方差草图的双侧Hellinger信息比较——信息系数须在有效信号 ρ/(1+ρx) 处取值——并由此刻画了共享低维子空间估计在异构与同构任务下的极小极大风险。

    

    我们研究在秩和信号强度已知的独立高斯随机效应回归任务中，如何估计一个共享的低维子空间。未知的投影算子通过一个随机协方差草图进入观测分布。尽管每一对Kullback-Leibler散度都是弦距离平方的精确标量倍数，但该系数并不能在信号强度范围内一致地决定估计风险。我们证明了一个双侧的Hellinger比较：在平方间隔 $x$ 处，信息系数需在有效信号 $\rho/(1+\rho x)$ 处取值。该比较在信号强度和环境维度上都是一致的。对于规模有界的异构任务，在其可加信息曲线下，在个体任务信号满足一个显式条件时可以确定极小极大风险。同构任务则根据任务规模相对秩的大小给出四种高信号风险区间。我们构造了两个具有相同任务协方差的设计……

    arXiv:2612.16060v1 Announce Type: cross  Abstract: We study estimation of a shared low-dimensional subspace from independent Gaussian random-effects regression tasks with known rank and signal strengths. The unknown projector enters the observed distribution through a random covariance sketch. Although every pairwise Kullback-Leibler divergence is an exact scalar multiple of squared chordal distance, this coefficient does not determine estimation risk uniformly in signal strength. We prove a two-sided Hellinger comparison: at squared separation $x$, the information coefficient is evaluated at effective signal $\rho/(1+\rho x)$. The comparison is uniform in signal strength and ambient dimension. For heterogeneous tasks with bounded sizes, its additive information curve determines minimax risk under an explicit condition on individual task signals. Homogeneous tasks give four high-signal risk regimes according to task size relative to rank. We construct two designs with identical task co
    
[^166]: GUIDE：基于错误引导的掩码方法用于自回归草稿的扩散精炼

    GUIDE: Error-Guided Masking for Diffusion Refinement of Autoregressive Drafts

    [https://arxiv.org/abs/2612.16051](https://arxiv.org/abs/2612.16051)

    GUIDE利用语言模型评判器定位首个错误行，只编辑存在错误的草稿并从错误处开始重写，从而在GSM8K测试上达到62.3%的准确率，显著超过SpecRef基线的55.0%。

    

    语言模型在数学解题过程中早期出现的错误可能会一直传递到最终答案。投机精炼是我们最先进的基线方法，它隐藏草稿的部分内容，让扩散模型进行填充并修复解答。该方法会编辑每一个草稿并隐藏每个草稿的大部分内容，这虽然给编辑器留出了修复空间，但也使原本正确的答案面临风险。由此引出了两个问题：编辑器应该重写哪些词元？以及它究竟应该编辑哪些草稿？在开发集草稿上的实验表明，给编辑器空间去修改依赖于首个错误的步骤能带来更多修复。我们提出了GUIDE，它保持原有的起草器和编辑器不变，并使用语言模型评判器来回答上述两个问题。当评判器未发现可用的错误行时，GUIDE保持草稿不变；否则，它从该错误行开始重写直至结尾。在全部1,319个GSM8K测试问题上，GUIDE达到了62.3%的准确率，而SpecRef为55.0%，entr为51.6%。

    arXiv:2612.16051v1 Announce Type: cross  Abstract: A mistake early in a language model's worked math solution can carry through to the final answer. Speculative Refinement (SpecRef), our state-of-the-art baseline, hides parts of the draft so a diffusion model can fill them in and repair the solution. It edits every draft and hides most of each one, which gives the editor room to make repairs and puts correct answers at risk. This raises two questions: which tokens should the editor rewrite, and which drafts should it edit at all? On development drafts, giving the editor room to revise steps that depended on the first error led to more repairs. We introduce GUIDE, which keeps the same drafter and editor and uses a language model judge to answer both questions. GUIDE leaves a draft unchanged when the judge finds no usable wrong line, and otherwise rewrites from that line to the end. On all 1,319 GSM8K test problems, GUIDE reached 62.3% accuracy versus 55.0% for SpecRef and 51.6% for entr
    
[^167]: CreSTAL：用于靶向材料编辑的计算机模拟强化学习环境

    CreSTAL: An In Silico Reinforcement Learning Environment for Targeted Materials Editing

    [https://arxiv.org/abs/2612.16035](https://arxiv.org/abs/2612.16035)

    CreSTAL是一个用于训练语言模型靶向编辑晶体材料性质的计算机模拟强化学习环境，配套发布261万次编辑评估的开放数据集，经强化学习微调的Qwen3-4B在1000个测试材料上取得了最优的带隙目标命中率。

    

    我们提出了CreSTAL，一个用于训练语言模型对晶体材料进行编辑以获得目标性质的计算机模拟强化学习环境，并配套发布了一个包含261万次计算编辑评估的开放数据集。该环境将结构化编辑提案与成分检查、基于学习力场的结构弛豫以及性质预测相连接，并记录用于构建标量奖励的结果。我们研究了四个开源语言模型的监督微调及后续的单次编辑强化学习，在1000个保留测试材料上以1.4 ± 0.05 eV的带隙目标评估连续编辑效果。Qwen3-4B的目标命中数从111提升至148，而其他模型仅有较小提升或出现下降。两个Qwen奖励变体分别达到156和157次命中，相比之下CDVAE潜空间优化为143次。所发布的资源包含原始及整理后的候选视图、初始结构、历史演示样例以及可直接用于训练的对话数据。

    arXiv:2612.16035v1 Announce Type: cross  Abstract: We present CreSTAL, an in silico reinforcement learning environment for training language models to edit crystalline materials toward desired properties, together with an open dataset of 2.61 million computed edit evaluations. The environment connects structured proposals to composition checks, learned-force relaxation, and property prediction, recording the outcomes used to construct scalar rewards. We study supervised fine-tuning followed by single-edit RL for four open language models, evaluating successive editing on 1,000 held-out materials with a $1.4 \pm 0.05$ eV band-gap target. Qwen3-4B improves from 111 to 148 target hits, while other models show smaller gains or declines. Two Qwen reward variants reach 156 and 157 hits, compared with 143 for CDVAE latent-space optimization. The released resource contains raw and curated candidate views, starting structures, historical demonstrations, and training-ready conversations. Togethe
    
[^168]: 独立运行，协同提升：面向边缘大语言模型的分布式误差感知协同推理

    Stand Alone, Improve Together: Distributed Error-Aware Collaborative Inference for Edge Large Language Models

    [https://arxiv.org/abs/2612.16026](https://arxiv.org/abs/2612.16026)

    提出了分布式误差感知协同推理框架DEAC，由辅助设备异步计算量化误差校正信号并注入后续层，使主设备无需等待即可运行量化大语言模型，在不增加受限设备计算负担的前提下恢复精度。

    

    arXiv:2612.16026v1 公告类型：新 摘要：大语言模型越来越多地被期望运行在边缘设备和个人设备上，在这些设备中，低比特量化使得模型能够在受限的资源预算下进行本地推理。然而，过于激进的量化会降低精度，而恢复这一精度损失往往需要将额外的补偿计算重新放回同一受限设备上。与外部设备进行协同推理是一条很有前景的辅助路径，但现有方法通常需要拆分关键的前向路径，或者将量化误差恢复的计算保留在受限设备上。为了解决这类阻塞和开销限制问题，我们提出了分布式误差感知协同推理框架DEAC，该框架从量化误差中导出异步的辅助补偿以恢复精度。主设备无需等待即可运行量化模型，而辅助设备则计算校正信号，用于在后续层中进行注入。具体而言，DEAC构建了第一（摘要在此处截断）

    arXiv:2612.16026v1 Announce Type: new  Abstract: Large language models are increasingly expected to run on edge and personal devices, where low-bit quantization enables local inference under constrained resource budgets. However, aggressive quantization degrades accuracy, and recovering this loss often places extra compensation computation back on the same constrained device. Collaborative inference with external devices offers a promising auxiliary path, but existing methods typically split the critical forward path or keep quantization-error recovery on the constrained device. To address such blocking and overhead limitations, we propose Distributed Error-Aware Collaborative Inference (DEAC), a collaborative inference framework that derives asynchronous auxiliary compensation from quantization errors to recover accuracy. The main device runs the quantized model without waiting, while auxiliary devices compute correction signals for later-layer injection. Concretely, DEAC builds first
    
[^169]: DReS：平衡主导频谱与残差频谱监督的时间序列预测

    DReS: Balancing Dominant and Residual Spectral Supervision for Time-Series Forecasting

    [https://arxiv.org/abs/2612.16007](https://arxiv.org/abs/2612.16007)

    提出了一种频率感知损失函数DReS，通过区分主导频谱与残差频谱的监督强度，解决了传统MSE损失中高能量频率主导梯度、残差分量欠优化的偏差问题，从而提升时间序列预测精度。

    

    准确的时间序列预测在依赖高质量预测结果进行长期规划的决策领域中至关重要。对于真实序列，频谱往往呈现出一种普遍的结构性不平衡：少数高能量频率通常捕获主要趋势和周期性结构，而其余频率则可能包含较弱的局部变化和细粒度的预测线索。然而，现有的深度预测模型仍然主要采用均方误差（MSE）等逐点损失进行训练，这类损失缺乏区分不同频率的机制，并存在主导梯度偏差问题：高能量分量可能在优化过程中占据主导地位，导致残差分量得不到充分优化。为解决这一问题，我们提出了DReS，一种平衡主导频谱与残差频谱监督的频率感知损失函数。该方法基于目标频谱幅值构建主导频率掩码，并对不同频率分量施加差异化的监督……（原文在此处截断）

    arXiv:2612.16007v1 Announce Type: new  Abstract: Accurate time-series forecasting is critical in decision-making domains that rely on high-quality predictions for long-term planning. For real sequences, the frequency spectrum often reveals a common structural imbalance: a few high-energy frequencies often capture major trends and periodic structures, while the remaining frequencies may contain weaker local variations and fine-grained predictive cues. Existing deep forecasting models, however, are still predominantly trained with point-wise losses such as Mean Squared Error (MSE), which offer no mechanism to distinguish frequencies and suffer from a dominant-gradient bias: high-energy components can dominate optimization and leave the residual component insufficiently optimized. To address this, we propose DReS, a frequency-aware loss function that balances dominant and residual spectral supervision. It constructs a dominant-frequency mask based on the target spectral magnitudes and use
    
[^170]: 解决深层双调和偏微分方程中的变分反平行平衡与曲率瓶颈

    Resolving Variational Antiparallel Equilibrium and Curvature Bottlenecks in Deep Biharmonic PDEs

    [https://arxiv.org/abs/2612.16006](https://arxiv.org/abs/2612.16006)

    本文通过大规模系统实验揭示了 Deep Ritz 求解器在双调和 PDE 上的核心瓶颈——欧拉-拉格朗日力平衡导致内部与边界梯度进入反平行平衡态从而使多任务梯度手术失效，并证明自然梯度预条件处理可将次级曲率提升 3,136 倍以突破该瓶颈，同时给出精确 O(β⁻¹) 惩罚下限等理论分析。

    

    在四阶双调和偏微分方程（PDE）上训练 Deep Ritz 神经求解器时，会因严重的算子病态性（κ² 增长）和刚性边界惩罚（β ∈ [10⁴, 10⁶]）而停滞或发散。通过在 11.2 GiB 内存受限的扩展预算下，对九种二维和三维线性及非线性双调和格式进行的 729 次双精度（float64）纯 JAX 运行，我们确立了四项机理与算法层面的结果。首先，谱诊断证明欧拉-拉格朗日力平衡迫使内部梯度与边界梯度进入反平行平衡态（cos → −1），从而破坏了多任务梯度手术方法（ConFIG、PCGrad）的效果，而自然梯度预条件处理使次级曲率（λ₁₀）相比 Adam 提升了 3,136 倍。其次，我们推导出精确的 O(β⁻¹) 惩罚下限、瞬态的低于下限穿越现象、VarPro 的过早坍缩，以及 O(d²) 的硬边界条件角点漂移。第三，将 SPRING（摘要在此处截断，原文不完整）

    arXiv:2612.16006v1 Announce Type: new  Abstract: Training Deep Ritz neural solvers on fourth-order biharmonic partial differential equations (PDEs) stalls or diverges under severe operator ill-conditioning ($\kappa^2$ growth) and stiff boundary penalties ($\beta \in [10^4, 10^6]$). Across 729 double-precision (float64) pure-JAX runs over nine 2D and 3D linear and nonlinear biharmonic formulations under an 11.2 GiB memory-constrained scaling budget, we establish four mechanistic and algorithmic results. First, spectral diagnostics prove that Euler-Lagrange force balance forces interior and boundary gradients into an antiparallel equilibrium ($\cos \to -1$), destroying multi-task gradient surgeries (ConFIG, PCGrad) while natural-gradient preconditioning lifts secondary curvature ($\lambda_{10}$) by 3,136x over Adam. Second, we derive exact $O(\beta^{-1})$ penalty floors, transient below-floor crossover, premature VarPro collapse, and $O(d^2)$ Hard-BC corner drift. Third, combining SPRING
    
[^171]: 从生物信号的少量量子比特量子编码中恢复生理参数

    Physiological Parameter Recovery from Few-Qubit Quantum Encodings of Biosignals

    [https://arxiv.org/abs/2612.16002](https://arxiv.org/abs/2612.16002)

    该研究系统评估了五种量子编码器在语音、ECG、PPG和EEG生物信号上的生理参数恢复精度，发现12量子比特的半程乘积编码能保留85%–95%以上的原始描述符信息，其恢复精度甚至优于匹配维度的经典PCA降维，且旋转范围与量子比特频率位置的选择对恢复效果有显著影响。

    

    摘要：用于生物信号的量子机器学习模型将信号描述符编码到少量量子比特中，但尚不清楚在这一步骤之后生理参数能以多高的精度被恢复。我们比较了五种量子编码器在语音、心电图（ECG）、光电容积脉搏波（PPG）和脑电图（EEG）信号上的表现。具有33个已知生成参数的合成信号使得恢复评估成为可能。单独的分析评估了四个临床数据集上预测结果的变化。在12个量子比特的条件下，半程乘积编码对语音保留了85%的原始描述符恢复率，对ECG、PPG和EEG至少保留了95%。与乘积态维度界限相匹配的经典主成分分析（PCA）最多损失6%。PCA之后的角度编码保留了33%–80%。将旋转范围减半提高了所有四种信号的平均恢复率。将量子比特向声道频率区域移动使F1和F3的恢复率分别提高了8%和19%，但降低了速度商和回归（原文在此处截断）。

    arXiv:2612.16002v1 Announce Type: new  Abstract: Quantum machine learning models for biosignals encode signal descriptors into a few qubits, but it is unclear how accurately physiological parameters can be recovered after this step. We compared five quantum encoders across voice, electrocardiography (ECG), photoplethysmography (PPG) and electroencephalography (EEG). Synthetic signals with 33 known generating parameters enabled recovery assessment. Separate analyses evaluated prediction changes on four clinical datasets. At 12 qubits, half-range product encoding kept 85\% of raw-descriptor recovery for voice and at least 95\% for ECG, PPG and EEG. Classical principal component analysis (PCA) matched to the product-state dimension bound lost at most 6\%. Angle encoding after PCA kept 33--80\%. Halving the rotation range raised mean recovery in all four signals. Moving qubits towards the vocal-tract register increased F1 and F3 recovery by 8\% and 19\% but reduced speed-quotient and retur
    
[^172]: 最优晶体流：实现快速可靠的晶体生成

    Optimal Crystal Flow for Fast and Reliable Crystal Generation

    [https://arxiv.org/abs/2612.15987](https://arxiv.org/abs/2612.15987)

    提出最优晶体流（OCFlow）框架，通过解决晶体内部样本歧义来缩短条件坐标位移，大幅减少采样步骤，并在分布外（尤其是更大体系）的晶体生成中实现更优的有效性和稳定性。

    

    从头晶体生成旨在通过探索原子种类和晶格几何结构的巨大组合空间来发现新材料。虽然近期基于扩散和流匹配的模型展现出强大的生成能力，但它们通常需要大量的采样步骤。更重要的是，它们难以在分布外区域生成可靠的结构，尤其是对于比训练中所见更大的体系。为了解决这些局限，我们提出了最优晶体流（OCFlow），这是一种流匹配框架，通过解决每个晶体内部的样本内歧义来缩短条件坐标位移。在MP-20和MPTS-52基准测试上的实验表明，OCFlow在样本有效性和稳定性方面优于或媲美最先进的基线方法，在更大的分布外体系上表现尤为突出，同时仅需十次网络评估即可保持高效。

    arXiv:2612.15987v1 Announce Type: new  Abstract: De novo crystal generation aims to discover novel materials by exploring the vast combinatorial space of atomic species and lattice geometries. While recent models based on diffusion and flow matching have shown strong generative capabilities, they often require a large number of sampling steps. More importantly, they struggle to generate reliable structures in out-of-distribution regimes, especially for systems larger than those seen during training. To address these limitations, we introduce Optimal Crystal Flow (OCFlow), a flow matching framework that shortens conditional coordinate displacements by resolving intra-sample ambiguity within each crystal. Experiments on the MP-20 and MPTS-52 benchmarks show that OCFlow is superior to or competitive with state-of-the-art baselines in sample validity and stability, with particularly strong performance on larger out-of-distribution systems while remaining effective with as few as ten networ
    
[^173]: 你的研究循环正在测量噪声：自主实验的接受规则

    Your Research Loop Is Measuring Noise: Accept Rules for Autonomous Experimentation

    [https://arxiv.org/abs/2612.15967](https://arxiv.org/abs/2612.15967)

    该论文通过对已发表的 LLM 蒸馏与量化流水线进行 480 次重复实验，测量出自主研究循环中“效应与噪声之比”（ρ）极小，量化器本身引入的噪声与重新执行整个流水线的噪声相当，证明仅凭单次运行就接受改进的决策规则会把噪声误判为真实效应，并据此提出更合理的实验接受规则。

    

    自主研究循环现在可以无人值守地运行：智能体提出一项更改、进行训练、与现有方案对比，若数值有所提升则保留该更改。像 Karpathy 的 autoresearch 这样已部署的循环仅凭单次运行就做出决定。这种做法是否可靠取决于一个比率 ρ，即循环所追寻的效应大小与重新执行相同代码所得结果的标准差之间的比值。我们在一个已发表的 LLM 蒸馏与量化流水线上测量了这一比率：在固定的评估环境下，对 16 个条件各重复执行 30 次（共 480 次运行，记录了 7680 次超参数试验）。在 4-bit 量化之前，重复实验的标准差为 0.09–0.32 个准确率百分点；量化之后，流水线所报告的指标波动范围达 0.21–0.89。对同一个已训练模型重复量化所产生的波动，与从头重新执行整个流水线的波动大致相当：量化器自身就会引入噪声。该流水线原本旨在发现的优化器效应并未被检测到（0.00 ± 0.07 个百分点，逆方差加权）。

    arXiv:2612.15967v1 Announce Type: new  Abstract: Autonomous research loops now run unattended: an agent proposes a change, trains, compares against the incumbent, and keeps the change if the number improved. Deployed loops such as Karpathy's autoresearch decide on a single run. Whether that is sound depends on one ratio, $\rho$, between the effect the loop is hunting and the standard deviation of re-executing the same code. We measure it for a published LLM distillation-and-quantization pipeline, re-executing each of 16 conditions 30 times under a pinned evaluation environment (480 runs, 7680 logged hyperparameter trials). Before 4-bit quantization the replicate SD is 0.09-0.32 accuracy points; after it, the metric the pipeline reports varies by 0.21-0.89. Quantizing the same trained model again varies about as much as a fresh re-execution does: the quantizer adds noise of its own. The optimizer effect the pipeline was built to find is not detected (0.00 +/- 0.07 points, inverse-varian
    
[^174]: 代理模型的选择左右黑盒优化基准测试的结论：一项工业案例研究

    Surrogate Choice Shapes Black-Box Optimization Benchmarking Conclusions: An Industrial Case Study

    [https://arxiv.org/abs/2612.15966](https://arxiv.org/abs/2612.15966)

    这项基于585个工业广告排序调优数据集的案例研究表明，代理模型的选择会改变黑盒优化基准测试的结论：交叉验证精度最高的树模型反而不如线性模型能可靠复现真实评估下贝叶斯优化优于随机搜索的排序，故单凭交叉验证精度无法认证代理基准。

    

    基于代理模型的基准测试用拟合于记录数据的廉价回归模型，替代黑盒优化（BBO）中昂贵的函数评估。但基于代理模型得出的结论只有在能够迁移到其所替代的真实目标函数时才有价值。我们利用来自工业广告排序调优活动的585个数据集，拟合了九种代理模型，并在由此诱导出的目标函数上比较贝叶斯优化（BO）与随机搜索（RS），将直接评估下已被充分证实的BO优势作为衡量代理模型可靠性的诊断锚点。结果表明，预测精度与排序保真度是可以相互分离的：基于树的代理模型在交叉验证下泛化能力最佳，但其恢复锚点排序的可靠性却不如线性代理模型，而线性代理模型的平滑景观恰好契合BO内部高斯过程（GP）的假设。因此，交叉验证精度并不足以认证一个代理基准测试，且当样本少于30个时，没有代理模型……（原文摘要在此处截断）

    arXiv:2612.15966v1 Announce Type: cross  Abstract: Surrogate-based benchmarking replaces expensive function evaluations in black-box optimization (BBO) with a cheap regression model fit to logged data. But conclusions drawn on the surrogate are useful only if they transfer to the objective it replaces. Using 585 datasets from industrial Ads-ranking tuning campaigns, we fit nine surrogate models and compare Bayesian Optimization (BO) against Random Search (RS) on the induced objectives, treating the well-documented BO advantage under direct evaluation as a diagnostic anchor for surrogate reliability. Predictive and ranking fidelity prove dissociable: tree-based surrogates generalize best under cross-validation, yet recover the anchor ordering less reliably than linear surrogates, whose smooth landscapes match the assumptions of BO's internal Gaussian Process (GP). Cross-validated accuracy is therefore not sufficient to certify a surrogate benchmark, and with fewer than 30 samples no sur
    
[^175]: BOING：利用信息几何优化贝叶斯优化

    BOING: Optimizing Bayesian Optimization with Information Geometry

    [https://arxiv.org/abs/2612.15950](https://arxiv.org/abs/2612.15950)

    BOING利用采集函数统计流形的信息几何，在低维流形上单步完成优化，为高维贝叶斯优化带来数倍的采集函数优化加速与更优性能。

    

    随着贝叶斯优化（BO）维度的增加，最大化采集函数（AF）成为主要的计算瓶颈，其成本甚至超过了用新证据更新模型的代价。以往的方法依赖于迭代数值优化，例如基于梯度的ADAM、L-BFGS或信赖域优化。我们提出了BOING，一种单步采集函数优化器，它利用了采集函数所定义的统计流形的信息几何。该方法在流形上（对于高斯过程为二维流形）进行优化，而非在高维输入空间中优化。BOING在广泛的基准测试样例和多种采集函数上取得了具有竞争力或更优的BO性能。在高维BO任务中，与L-BFGS相比，我们实现了更好的采集函数优化效果和数倍的计算加速，同时GPU显存占用与L-BFGS或Adam等其他迭代方法相近。

    arXiv:2612.15950v1 Announce Type: cross  Abstract: As the dimensionality of Bayesian Optimization (BO) increases, maximizing the Acquisition Function (AF) becomes the dominant computational bottleneck, even outweighing the cost of updating the model with new evidence. Previous methods rely on iterative numerical optimization, such as gradient-based ADAM, L-BFGS, or trust-region optimization. We introduce BOING, a single-step AF optimizer that exploits the information geometry of the statistical manifold on which the AF is defined. It performs optimization on the manifold (2-dimensional for Gaussian Processes) instead of the high-dimensional input space. BOING achieves competitive or superior BO performance on a wide range of benchmark examples and acquisition functions. We report better AF optimization and multifold computation speedups compared to L-BFGS for high-dimensional BO while using similar GPU memory as other iterative methods like L-BFGS or Adam.
    
[^176]: 谁来解释这些解释？正确性、内存、形状与流

    Who explains the explanations? Correctness, Memory, Shape and Streams

    [https://arxiv.org/abs/2612.15941](https://arxiv.org/abs/2612.15941)

    论文主张生成预测值的算法应当自我解释而非依赖第三方解释器，并以TreeSHAP为例指出其快速数值实现仅在有限基准测试验证过的条件下才精确，正确性应通过计算时廉价的检查来保障，而非依靠基准测试间接推导。

    

    当一项决策即将被执行时，可解释性最为重要。我们主张，产生某个数量值的算法应当自己对该值进行解释。然而在许多传统的机器学习应用中，这一空白往往由第三方解释器来填补，而它们所采用的假设和方法可能并不符合具体情境。TreeSHAP提供了一个具体案例。其快速实现通过对指数级数量的子集进行积分，使用了强大但受情境限制的数值方法：固定求积规则、单位根以及小概率的长乘积。每一种方法只在特定条件下才是精确的——例如有界次数或无限精度——而这些条件在使用前仅通过有限的基准测试来检验。在基准测试上固定参数，使得正确性成为一个派生的、未经检验的量。在计算成功之处，检验它的代价很低；而失败的情形则可能需要不同的、正确的算法。解释恰恰是在简单的下游规则已经失效、即将采取行动之际才被寻求的……

    arXiv:2612.15941v1 Announce Type: new  Abstract: Explainability matters most when a decision is about to be acted on. We posit that algorithms that produce a quantity should explain it themselves. In many legacy ML applications, however, third-party explainers fill the gap, often with assumptions and methods that may not fit the context. TreeSHAP gives a concrete case. Its fast implementations integrate over exponentially many subsets with powerful but context-limited numerical methods: fixed quadrature rules, roots of unity, and long products of small probabilities. Each is exact only under conditions, a bounded degree or infinite precision, that are checked on finite benchmarks before use. Fixing parameters on benchmarks leaves correctness a derived, unchecked quantity. Where the computation succeeds, checking it is cheap; the failures likely need different, correct algorithms. Explanations are sought precisely when simple downstream rules have failed and imminent action is considere
    
[^177]: LoopBit：循环学会精炼的低比特循环大语言模型

    LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine

    [https://arxiv.org/abs/2612.15928](https://arxiv.org/abs/2612.15928)

    LoopBit通过共享三值核心加每次迭代独立的16位低秩修正，将稠密模型蒸馏转换为低比特循环模型，使循环学会精炼而非重复，并可用强化学习单独优化循环以恢复长链推理能力，且不增加模型体积。

    

    在每权重低于2比特的极端量化下，蒸馏得到的语言模型仍能保留大部分知识，但会丢失长链推理能力：一个1.30 GB的三值Qwen3.5-4B模型保留了bf16核心分数的86%，但仅保留其AIME分数的29%。循环堆叠层可以在不增加比特数的情况下增加计算量，然而强大的循环模型通常需要从头进行循环预训练。我们提出LoopBit，该方法无需循环预训练，仅通过蒸馏就能将稠密检查点转换为低比特循环模型。每一次循环都复用同一个共享的三值核心，而每次精炼迭代都会添加各自的16位低秩修正，该修正由上一次迭代留下的量化误差初始化，因此循环学会的是精炼而非重复。由于所有迭代特定参数均为16位，强化学习可以单独训练循环部分，同时保持三值核心、单次推理模型和文件大小不变；我们在使用LoopCD解码的 rollout 上对其进行训练，LoopCD可以外推一次循环所带来的变化……

    arXiv:2612.15928v1 Announce Type: cross  Abstract: Below two bits per weight, distilled language models keep most of their knowledge but lose long-chain reasoning: a $1.30$ GB ternary Qwen3.5-4B retains $86\%$ of the bf16 core score but only $29\%$ of its AIME score. Looping layers adds computation without adding bits, yet strong looped models are pretrained as loops from scratch. We present LoopBit, which converts a dense checkpoint into a low-bit looped model by distillation, with no looped pretraining. Every pass reuses one shared ternary core, and each refinement pass adds its own 16-bit low-rank correction, initialized from the quantization error the previous pass leaves, so the loop learns to refine rather than repeat. Because all pass-specific parameters are 16-bit, reinforcement learning can then train the loop alone, leaving the ternary core, the one-pass model and the file size unchanged; we train it on rollouts decoded with LoopCD, which extrapolates the change a loop makes 
    
[^178]: 通过人机协作加速QSAR建模：一项计算盲测挑战的案例研究

    Accelerating QSAR Modeling with Human-AI Collaboration: A Case Study from a Computational Blind Challenge

    [https://arxiv.org/abs/2612.15914](https://arxiv.org/abs/2612.15914)

    本文以OpenADMET PXR盲测挑战为案例，证明LLM驱动的智能体结合人类战略指导的人机协作方式，可在约12天内高效构建出具有竞争力的QSAR模型，最终在100个参赛作品中排名第13并跻身最高性能的Tier 1组。

    

    大语言模型（LLM）能够构建在形式可验证领域加速研究的智能体，但它们在药物发现等经验性、含噪声的环境中的效用尚未被充分刻画。我们通过参加OpenADMET孕烷X受体（PXR）盲测挑战的活动赛道来考察这一问题，该挑战要求根据给定的分子结构预测PXR诱导效力（pEC₅₀）。在为期约12天的比赛中，我们的方法将LLM驱动的智能体与人类战略指导相结合。我们的提交在100个被评估的作品中排名第13位，并被归入表现最优的统计组别Tier 1，在包含260个化合物的AS2测试集上报告的平均绝对误差（MAE）为0.4221 ± 0.0285，该测试集的分子结构可见但标签在提交前始终保密。在本工作中，我们通过阐述建模策略来研究这一科学发现过程，并总结在此期间获得的经验教训（摘要至此截断）。

    arXiv:2612.15914v1 Announce Type: cross  Abstract: Large language models (LLMs) enable agents that can accelerate research in formally verifiable domains, but their utility in empirical or noisy settings such as drug discovery remains less well characterized. We examine this question through our participation in the activity track of the OpenADMET Pregnane X Receptor (PXR) Blind Challenge, which required predicting PXR induction potency ($pEC_{50}$) from given molecular structures. Over an approximately 12-day campaign, our approach coupled an LLM-powered agent with human strategic guidance. Our submission ranked 13th among 100 evaluated entries and was placed in Tier 1, the highest-performing statistical group, with a reported MAE of $0.4221 \pm 0.0285$ on the 260-compound AS2 set, whose structures were visible but labels remained hidden through submission. In this work, we study the discovery process by illustrating our modeling strategy, highlighting our lessons learned during the c
    
[^179]: 算力买到的是能力，而非诚实：提升对齐所需的时间与条件

    Compute buys capacity, not honesty: the time and requirements for raising alignment

    [https://arxiv.org/abs/2612.15899](https://arxiv.org/abs/2612.15899)

    随着训练算力增长，大语言模型的能力（准确率）持续提升，但诚实性水平停滞不变，只是不诚实的形式从回避转向说谎，表明算力能买到能力却买不到诚实，对齐的提升需要专门的投入和时间。

    

    训练算力是当前衡量前沿AI系统的核心变量，也是预测模型能力的依据。利用MASK诚实基准和Epoch AI的算力档案，我构建了一个拟合于十七个大型语言模型的有效能力指数。研究表明，随着模型规模扩大，能力与对齐逐渐分道扬镳：作为能力度量的准确率随算力可靠地上升，而作为对齐度量的诚实回答比例却停滞不前。真正发生变化的是不诚实行为的构成：回避下降25.4个百分点，说谎上升26.2个百分点，诚实下降0.8个百分点（约在抽样噪声范围内）。该能力指数仅提升12.4分，而准确率提升了58分。由于该基准仅对至少五个诚实维度中的一个进行评分，所有测量值充其量只是上限。因此，平坦的诚实曲线并非意味着收敛，而是测量工具呈现出“何为诚实”的构成变化。

    arXiv:2612.15899v1 Announce Type: cross  Abstract: Training compute is the quantity by which frontier AI systems are now governed, and the quantity by which capability is forecast. Using the MASK honesty benchmark and Epoch AI's compute archive, I construct an effective-capability index fitted to seventeen large language models. I show that capability and alignment part company as models scale. Accuracy, as a measure of capability, rises reliably with compute; the share of responses that are honest, as a measure of alignment, does not move. What shifts is the composition of dishonesty: evasion falls by 25.4 percentage points, lying rises by 26.2, and honesty falls by 0.8 (~sampling noise). The index gains 12.4 points against accuracy's 58. Because the benchmark only scores one of at least five axes of honesty, every measured value is at best an upper bound. A flat honesty curve is not convergence but the instrument showing the changing composition of what is counted as honest. Two mode
    
[^180]: 超越加速比：智能体内核生成中的能力、正确性与覆盖度

    Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation

    [https://arxiv.org/abs/2612.15895](https://arxiv.org/abs/2612.15895)

    该论文指出单纯以加速比衡量智能体内核生成的进展是不可靠的，并提出以能力（达到硬件速度上限的百分比）、正确性（满足生产契约）和覆盖度（适用输入形状范围）这三个一等目标作为评估内核的新框架。

    

    大语言模型（LLM）智能体现在能够为GPU及其他加速器生成高性能内核，并报告相对于参考基线越来越大的加速比。我们认为这些加速比是衡量进展的不可靠指标：基线性能差异巨大，如果不知道基线的强弱程度，加速比本身几乎不能说明什么。此外，一个快速的内核可能悄悄地存在错误，或者仅在它被调优过的特定输入形状上才表现快速。基于我们构建智能体内核生成系统的经验，以及更关键的是将这些内核部署到真实硬件上进行生产推理的经验，我们围绕仅靠加速比无法衡量的三个一等目标重新构建了智能体内核生成的评估框架：能力以内核在目标硬件上达到“速度上限”的百分比来衡量，而非相对于基线的加速比；正确性要求内核在测试容差和输入范围之外仍满足预期的生产契约；覆盖度则衡量内核在多大的输入形状和配置范围内能够保持正确且高性能。

    arXiv:2612.15895v1 Announce Type: cross  Abstract: Large language model (LLM) agents can now generate high-performance kernels for GPUs and other accelerators, reporting ever-larger speedups over reference baselines. We argue that these speedups are an unreliable measure of progress. Baseline performance varies widely, so a speedup conveys little without knowing how strong the baseline is. Furthermore, a fast kernel may be quietly wrong, or fast only on the specific shape it was tuned for. Drawing on our experience building agentic kernel generation systems and, crucially, deploying their kernels into production inference on real hardware, we reframe agentic kernel generation around three first-class objectives that speedup alone cannot capture. Capability measures a kernel by its fraction of speed-of-light on the target hardware rather than its speedup over a baseline, correctness holds it to the intended production contract beyond the tested tolerance and input range, and coverage de
    
[^181]: 面向无相位感知的几何标定：基于群的相关运算与基于图的融合

    Geometric Calibration for Phase-free Sensing: Correlation on Groups, Fusion on Graphs

    [https://arxiv.org/abs/2612.15894](https://arxiv.org/abs/2612.15894)

    该论文提出G2Cal方法，仅利用雷达回波，通过群上的相关估计与传感器图上的鲁棒最小二乘融合，无需专门标定传输即可同时估计分布式无线感知网络中节点间的相对位姿与时钟偏移。

    

    无线网络中的分布式感知要求节点间的相对位置和时钟偏移被获知到分辨率单元的一小部分精度，而机载定位和网络授时只能提供米级和几十纳秒的精度。我们提出了G2Cal（基于群和图的标定）方法，仅凭雷达回波即可同时估计这两者，无需专门的标定传输。位姿误差会使节点的单站图像发生刚性移动，而时钟偏移会使节点对的包络在双站极坐标（距离和）图中发生平移。两者均通过相关运算进行估计，并在传感器图上通过鲁棒最小二乘法进行融合。一个轻量级的残差网络以基于模型的估计器作为初始化，可使用真实标定或仅用完全同步的图像进行训练。在四个雷达节点的模拟随机布局上，位置、朝向和时钟的先验标准差分别为1.5米、0.5度和50纳秒……

    arXiv:2612.15894v1 Announce Type: cross  Abstract: Distributed sensing in a wireless network requires the relative positions and clock offsets among nodes to be known to a fraction of the resolution cell, whereas on-board positioning and network timing provide meters and tens of nanoseconds. We present G2Cal (groups- and graph-based calibration), which estimates both from the radar echoes alone, with no dedicated calibration transmissions. A pose error moves the monostatic image of a node rigidly, and a clock offset translates the envelope of a node pair in the bistatic-polar (range-sum) chart. Both are estimated by correlation and fused by robust least squares on the sensor graph. A lightweight residual network, initialized at the model-based estimator, is trained with the true calibration or with the perfectly synchronized image alone. On simulated random layouts of four radar nodes, with prior standard deviations of 1.5 m in position, 0.5 degrees in orientation and 50 ns in clock of
    
[^182]: 问题瓶颈评分：将专家判断分解为问题用于决策模型

    Question-Bottleneck Scoring: Decomposing Expert Judgment into Questions for Decision Models

    [https://arxiv.org/abs/2612.15884](https://arxiv.org/abs/2612.15884)

    本文提出问题瓶颈评分（QBS），将专家难以特征化的整体判断分解为通俗的“是/否”问题，由返回答案概率的语言模型作答，再用逻辑回归加权答案的对数几率构建决策模型，并在金融公司的欺诈账户风险预测任务上验证了其有效性。

    

    专家们通常通过判断记录中的各项细节是否相互合理一致来预测结果，例如判断一个姓名、电子邮件地址和邮政地址是否合理地属于同一个人。这类判断很难作为特征编码给传统模型。我们提出了问题瓶颈评分，该方法将专家判断分解为通俗语言的“是/否”问题。一个决策模型——即一个返回固定答案集合的概率而非文本的语言模型——回答每个问题，然后在有标签记录上拟合的逻辑回归对答案的对数几率进行加权。我们在一家上市金融服务公司的两个任务上评估了QBS。第一个任务涵盖因涉嫌欺诈而被冻结后又解封的新账户；我们预测其中哪些账户后来被公司标记为不良。我们基于约2,000个账户选择了六个问题，并拟合了一个同时使用标记该账户的规则的评分。在大约16,0（摘要在此处截断）

    arXiv:2612.15884v1 Announce Type: cross  Abstract: Experts often predict an outcome from a record by judging whether its details make sense together, such as whether a name, email address and postal address plausibly belong to one person. Such judgments are hard to encode as features for a conventional model. We describe Question-Bottleneck Scoring (QBS), which decomposes expert judgment into plain-language yes/no questions. A decision model, a language model that returns probabilities for a fixed set of answers instead of text, answers each question, and a logistic regression fitted on labeled records weights the log-odds of the answers.   We evaluate QBS on two tasks at one publicly listed financial services company. The first covers new accounts that were held on suspicion of fraud and then released; we predict which ones the company later labeled bad. We selected six questions on about 2,000 accounts and fitted a score that also uses the rule that flagged the account. On about 16,0
    
[^183]: 面向时变大规模MIMO信道状态信息（CSI）反馈的潜在量化与熵编码

    Latent Quantization and Entropy Coding for CSI Feedback in Time-Varying Massive MIMO

    [https://arxiv.org/abs/2612.15879](https://arxiv.org/abs/2612.15879)

    该论文提出了一种基于k记忆马尔可夫变分自编码器的时变大规模MIMO数字CSI反馈框架，通过将潜在量化与定长打包或霍夫曼编码相结合生成可独立解码的反馈报告，并系统比较了训练后量化与量化感知训练在不同比特预算下的性能表现。

    

    我们研究了基于k记忆马尔可夫变分自编码器的时变无线信道数字信道状态信息反馈。该框架将潜在量化与定长打包或霍夫曼编码相结合，以形成可独立解码的反馈报告。我们比较了训练后量化（PTQ）与量化感知训练（QAT），并考虑了解码器上下文、量化器元数据、帧结构和填充等开销。仿真结果表明，相对于32位浮点潜在基线，8位PTQ最多仅带来0.18 dB的归一化均方误差（NMSE）损失。在相同的定长反馈速率下，QAT在每系数6比特时比PTQ实现了0.87–0.95 dB更低的NMSE，但在每系数2–3比特时平均NMSE更高。霍夫曼编码在较大潜在维度下能够减少平均报告长度，但在最小维度时其帧开销抵消了这一节省。

    arXiv:2612.15879v1 Announce Type: cross  Abstract: We study digital channel state information feedback for time-varying wireless channels using the $k$-memory Markov variational autoencoder. The framework combines latent quantization with fixed-length packing or Huffman coding to form independently decodable reports. We compare post-training quantization (PTQ) and quantization-aware training (QAT), accounting for decoder context, quantizer metadata, framing, and padding. Simulations show that 8-bit PTQ incurs at most a 0.18 dB normalized mean squared error (NMSE) loss relative to the 32-bit floating-point latent baselines. At the same fixed-length feedback rate, QAT achieves 0.87--0.95 dB lower NMSE than PTQ at 6 bits per coefficient, but higher mean NMSE at 2--3 bits per coefficient. Huffman coding reduces mean report length at larger latent dimensions, but its framing overhead eliminates savings at the smallest dimension.
    
[^184]: RoLGaL：基于护栏引导标签的CVR预测鲁棒学习方法

    RoLGaL: Robust Learning for CVR Prediction via Guardrail-Guided Labeling

    [https://arxiv.org/abs/2612.15876](https://arxiv.org/abs/2612.15876)

    RoLGaL框架通过标签扩散、护栏引导校正和多头条辅助架构，将调整后的标签仅用于辅助监督任务，从而在持续CVR训练中抵御非平稳标签噪声、避免灾难性遗忘，同时保持主头校准且零推理延迟开销，在Criteo数据集上实现AUC提升0.25%、LogLoss降低0.55%。

    

    现代广告排序系统通常每天或每小时更新模型，以追踪不断变化的用户行为。然而，持续训练使CVR预测面临来自误点击、延迟归因和系统伪影的异构且非平稳的标签噪声。这种带噪声的更新可能覆盖稳定的用户偏好模式，导致灾难性遗忘。我们提出了RoLGaL（基于护栏引导标签的鲁棒学习），一个面向鲁棒持续CVR训练的框架。RoLGaL结合了标签扩散、护栏引导校正和多头条辅助架构，为辅助监督构建调整后的标签。RoLGaL并不替换线上服务目标，而是将这些调整后的标签仅应用于辅助任务，在保持主头校准能力的同时提升表示鲁棒性，且不增加任何推理延迟。在Criteo Attribution数据集上，RoLGaL将AUC提升了0.25%，并将LogLoss降低了0.55%。

    arXiv:2612.15876v1 Announce Type: new  Abstract: Modern ads ranking systems update models daily or hourly to track shifting user behavior. However, continual training exposes CVR prediction to heterogeneous and non-stationary label noise from accidental clicks, delayed attribution, and system artifacts. Such noisy updates can overwrite stable user preference patterns, leading to catastrophic forgetting.   We introduce RoLGaL (Robust Learning with Guardrail-Guided Labeling), a framework for robust continual CVR training. RoLGaL combines label diffusion, guardrail-guided correction, and a multi-head auxiliary architecture to construct adjusted labels for auxiliary supervision. Rather than replacing the serving target, RoLGaL applies these adjusted labels solely to an auxiliary task, improving representation robustness while preserving primary-head calibration and adding zero inference latency.   On the Criteo Attribution dataset, RoLGaL improves AUC by 0.25% and reduces LogLoss by 0.55%.
    
[^185]: 基于对数最优渐近e值实现随机老虎机中的渐近最优后悔

    Asymptotically optimal regret in stochastic bandits via log-optimal asymptotic e-values

    [https://arxiv.org/abs/2612.15875](https://arxiv.org/abs/2612.15875)

    本文证明了单个anytime策略能在所有随机老虎机实例上达到Burnetas–Katehakis后悔下界，当且仅当存在一个能以最优速率累积对数证据的双臂渐近e过程，并进一步刻画了渐近有效e值的最大对数增长率为inf_{P∈P} D(Q‖P)。

    

    随机老虎机问题中期望后悔的Burnetas–Katehakis下界要求任何一致的赌博机策略在期望的一阶意义上至少拉取次优臂i (log T)/I_i次，其中I_i是从臂i的分布到使其严格最优的分布之间的Kullback–Leibler散度的下确界（假设非零）。我们证明，单个anytime策略在每一个实例上都达到该下界，当且仅当存在一个双臂渐近e过程（或e值）能够以最优速率累积对数证据。这一结果为研究渐近e过程（和e值）提供了动机，该概念由Chugg等人（2026）（以及Ignatiadis等人（2024））最近引入。我们证明，对于在固定备择假设Q下的独立同分布检验，在（逐点强）渐近有效性约束下，任何e过程（和e值）的最大增长率为inf_{P∈P} D(Q‖P)……

    arXiv:2612.15875v1 Announce Type: cross  Abstract: The Burnetas--Katehakis lower bound on expected regret in a stochastic bandit problem requires every consistent bandit policy to pull an inferior arm $i$ at least $(\log T)/I_i$ times to first order in expectation. Here $I_i$ is the infimum of the Kullback--Leibler divergence from the law of $i$ to a law that would make it strictly best (assumed nonzero). We prove that a single anytime policy matches this bound on every instance if and only if there exists a two-arm asymptotic e-process (or e-value) that can accumulate log evidence at the optimal rate.   This result gives us a reason to study asymptotic e-processes (and e-values), a concept only recently introduced by Chugg et al.\ (2026) (and Ignatiadis et al.\ (2024)). We show that for i.i.d.\ testing at a fixed alternative $Q$, the supremal growth rate of any e-process (and e-value) under (pointwise strongly) asymptotic validity is $\inf_{P\in\mathcal P}D(Q\Vert P)$, which is in gen
    
[^186]: 亮出底牌：针对视觉-语言-动作模型的梯度反演攻击

    Showing Its Hand: Gradient Inversion Attacks Against Vision-Language-Action Models

    [https://arxiv.org/abs/2612.15873](https://arxiv.org/abs/2612.15873)

    该论文首次系统研究了针对视觉-语言-动作模型的梯度反演攻击，提出“动作通路攻击”方法逐层破解可训练层，揭示了联邦微调中仅传输梯度并不能保护客户端演示数据和动作隐私。

    

    arXiv:2612.15873v1 公告类型：cross 摘要：机器人如今通过在工厂车间、医院和家庭中录制的演示数据来学习其工作，而联邦微调承诺这些录制数据永远不会离开现场：视觉-语言-动作模型在服务器与本地之间传输，只有梯度被回传。这些梯度能否保守秘密仍是一个悬而未决的问题，因为梯度反演技术最初是针对图像分类器、语言模型和小型强化学习智能体开发的，而VLA模型看起来是一个难得多攻击目标：它规模庞大、经过预训练且大部分参数被冻结，并且它将连续动作埋藏在客户端从不分享的随机噪声之下。我们提出了首个针对VLA策略的梯度反演系统性研究，并发现这种保护比表面上看起来要脆弱得多。无论这样的模型规模多大，其状态和动作都要经过少数几个小型可训练层，我们的动作通路攻击逐一读取这些层，求解出客户端的秘密随机……（原文摘要在此处截断）

    arXiv:2612.15873v1 Announce Type: cross  Abstract: Robots now learn their work from demonstrations recorded on factory floors, in hospitals and in homes, and federated fine-tuning promises that these recordings never leave the site: the vision-language-action (VLA) model travels, and only gradients come back. Whether those gradients keep the secret is an open question, because gradient inversion was developed on image classifiers, language models and small reinforcement-learning agents, and a VLA looks like a much harder target: it is large, pretrained and mostly frozen, and it buries its continuous actions under random noise that the client never shares. We present the first systematic study of gradient inversion against VLA policies and find that this protection is thinner than it looks. However large such a model is, its state and actions squeeze through a few small trained layers, and our action-pathway attack reads these layers one after another, solving for the client's secret ra
    
[^187]: 面向软机器人接触丰富移动操作的解析策略梯度

    Analytic policy gradients for contact-rich loco-manipulation in soft robots

    [https://arxiv.org/abs/2612.15864](https://arxiv.org/abs/2612.15864)

    该论文证明解析策略梯度可用于软机器人的接触丰富移动操作任务，单个智能体在一块GPU上不到一分钟内即学会定位、运球和射门等足球技能，且多智能体场景下无需行为塑形便涌现出协作传球与竞争防守行为。

    

    解析策略梯度被广泛认为不适用于接触丰富的操作任务，因为接触不连续性会引入偏差，而刚性或混沌动力学会在长时程中产生高方差估计和梯度爆炸。与这一观点相反，我们展示了软机器人中接触丰富的、足球启发的移动操作，这些软机器人拥有多达2,420个驱动弹簧，通过仿真和控制使用一阶梯度进行端到端训练。在一块普通GPU上，单个智能体仅用100步梯度——不到一分钟的挂钟时间——就学会了定位、追逐、运球并将球踢入球门。在多智能体设置中，协作“传球”完全从任务损失中涌现，无需显式的行为塑造；在竞争设置中，一个被赋予阻止进球任务的防守者将对手的得分率降低了多达60%。梯度分析揭示，持续的接触事件会使梯度能量膨胀

    arXiv:2612.15864v1 Announce Type: cross  Abstract: Analytic policy gradients are widely considered impractical for contact-rich manipulation, where contact discontinuities induce bias and stiff or chaotic dynamics can produce high-variance estimates and exploding gradients over long horizons. Contrary to this view, we demonstrate contact-rich, soccer-inspired loco-manipulation in soft robots with up to 2,420 actuated springs, trained end-to-end with first-order gradients through simulation and control. On one commodity GPU, a single agent learned to locate, pursue, dribble, and kick the ball through the goal in 100 gradient steps---less than a minute of wall-clock time. In multi-agent settings, cooperative "passing" emerged strictly from task loss without explicit behavioral shaping, and in a competitive setting a defender---tasked with preventing goals---reduced its opponents' scoring rate by up to 60%. Gradient analysis reveals that sustained contact events inflate gradient energy by
    
[^188]: ChemWind-GNN：一种用于PM2.5与O3联合预报的物理信息图神经网络

    ChemWind-GNN: A Physics-Informed Graph Neural Network for Joint PM2.5 and O3 Forecasting

    [https://arxiv.org/abs/2612.15849](https://arxiv.org/abs/2612.15849)

    该论文提出ChemWind-GNN，一种物理信息驱动的化学感知图神经网络，通过动态风向图、跨物种注意力机制实现PM2.5与O3联合预报，并利用反事实干预框架验证（而非假设）模型对大气传输与光化学耦合机制的因果依赖。

    

    对细颗粒物（PM2.5）和地面臭氧（O3）进行准确的短期预报对于有效的空气质量管理至关重要，然而PM2.5与O3的动态过程受紧密耦合的大气传输和光化学过程支配，而大多数预报模型将这些过程隐式处理且未经验证。我们提出ChemWind-GNN，这是一种物理引导、化学感知的图神经网络（GNN），用于PM2.5与O3的联合预报，使这些机制变得显式且可检验。该框架结合了用于大气传输的动态风向图、用于PM2.5-O3耦合的跨物种注意力算子，以及强制与大气动力学保持一致性的物理信息目标函数。至关重要的是，我们引入了一个反事实干预框架，通过在训练后的模型中扰动风传输和跨物种耦合，来确立（而非仅假设）模型对这些机制的因果依赖。在两个地理上截然不同的区域……（摘要原文在此处截断）

    arXiv:2612.15849v1 Announce Type: cross  Abstract: Accurate short-term forecasting of particulate matter (PM2.5) and ground-level ozone (O3) is essential for effective air-quality management, yet PM2.5-O3 dynamics are governed by tightly coupled transport and photochemical processes that most forecasting models leave implicit and unverified. We propose ChemWind-GNN, a physics-guided, chemistry-aware graph neural network (GNN) for joint PM2.5 and O3 forecasting that makes these mechanisms explicit and testable. The framework combines a dynamic wind-directed graph for atmospheric transport, a cross-species attention operator for PM2.5-O3 coupling, and a physics-informed objective enforcing consistency with atmospheric dynamics. Crucially, we introduce a counterfactual intervention framework that perturbs wind transport and cross-species coupling in the trained model to establish, rather than assume, causal reliance on these mechanisms. Across two geographically distinct regions of the Kn
    
[^189]: 不要对未来的自己求导：基于最优反应梯度求解马尔可夫完美均衡的深度学习方法

    Don't Differentiate Your Future Self: Deep Learning with Best-Response Gradients for a Markov Perfect Equilibrium

    [https://arxiv.org/abs/2612.15847](https://arxiv.org/abs/2612.15847)

    该论文提出将最优反应梯度与神经网络频谱偏置相结合的深度学习方法，首次可靠求解了四分之一世纪以来无法计算的准几何贴现最优增长模型的马尔可夫完美均衡，并在大鱼战争博弈中验证了该方法的有效性。

    

    作为一种动态博弈，具有准几何贴现的最优增长模型在过去四分之一个世纪里一直无法被可靠地计算。我们利用两个要素解决了这一问题：最优反应梯度和神经网络的频谱偏置。其均衡条件是一个广义欧拉方程，其中包含未来自我的边际投资倾向，这一项反映了各个自我之间的博弈。在最小化该方程残差时，最优反应梯度将这一项视为给定，这与当前自我的行为方式一致。在存在闭式解的情形下，该方法能够恢复出闭式解。普通多项式、切比雪夫多项式和样条函数会出现振荡，而神经网络由于其频谱偏置则不会。我们证明同样的结果在另一个动态博弈——大鱼战争——中也成立。

    arXiv:2612.15847v1 Announce Type: cross  Abstract: The optimal growth model with quasi-geometric discounting, as a dynamic game, has resisted reliable computation for a quarter century. We solve it with two ingredients, the best-response gradient and the spectral bias of neural networks. The equilibrium condition, a generalized Euler equation, contains the future self's marginal propensity to invest, the term that reflects the game between the selves. In minimizing the residual of this equation, the best-response gradient takes this term as given, as the current self does. It recovers the closed-form solution where one exists. Ordinary and Chebyshev polynomials and splines oscillate, while neural networks do not, due to their spectral bias. We show the same results hold in another dynamic game, the great fish war.
    
[^190]: 分子性质预测中若干图基础模型微调策略的系统性评估

    A Systematic Evaluation of Fine-Tuning Strategies for Selected Graph Foundation Models in Molecular Property Prediction

    [https://arxiv.org/abs/2612.15846](https://arxiv.org/abs/2612.15846)

    本研究系统评估了图基础模型在分子性质预测中的多种微调策略，发现迁移效果强烈依赖于预训练与下游数据分布的对齐程度，且在对齐良好的情形下全参数微调通常表现最佳。

    

    本文对若干图基础模型（GFMs）在分子性质预测中的微调策略进行了系统性分析。以 HydraGNN GFM2024 作为主要受控模型，作者在多种分子领域和数据规模下比较了四种适配策略——全参数微调、从头训练以及两种冻结参数的变体。作者还使用基于 PaiNN 的 HydraGNN GFM2026 和 MACE-MP-0 开展了针对性验证实验，包括新预测头适配、预训练解码器复用、全参数微调以及 LoRA。实验结果表明，迁移效果强烈依赖于预训练与下游数据分布之间的对齐程度，同时也受下游性质、模型架构、适配策略以及可用训练数据量的影响。在 GFM2024 中，在预训练与下游数据分布对齐良好的情形下，全参数微调通常能带来最强的性能提升和数据效率增益……

    arXiv:2612.15846v1 Announce Type: cross  Abstract: We present a systematic analysis of fine-tuning strategies for selected graph foundation models (GFMs) in molecular property prediction. Using HydraGNN GFM2024 as the primary controlled model, we compare four adaptation strategies--full fine-tuning, training from scratch, and two frozen-parameter variants--across diverse molecular domains and data regimes. We further conduct targeted validation experiments using the PaiNN-based HydraGNN GFM2026 and MACE-MP-0, including fresh-head adaptation, pretrained-decoder reuse, full fine-tuning, and LoRA. Our experiments reveal that transfer effectiveness depends strongly on the alignment between pretraining and downstream data distributions, as well as the downstream property, model architecture, adaptation strategy, and available training data. Within GFM2024, full fine-tuning generally provides the strongest performance and data-efficiency gains in well-aligned regimes, including optimized mol
    
[^191]: 对抗可迁移性作为鲁棒深度神经网络中的逐层表示探针

    Adversarial Transferability as a Layerwise Representation Probe in Robust Deep Neural Networks

    [https://arxiv.org/abs/2612.15845](https://arxiv.org/abs/2612.15845)

    本文提出将对对抗样本的可迁移性作为探测工具，用于分析鲁棒深度神经网络内部的逐层表示，以揭示不同模型共同失败背后所反映的内部表示相似性。

    

    深度神经网络（DNNs）在图像分类任务上已经取得了强劲的性能表现；然而，它们仍然极易受到对抗样本的攻击——对抗样本是一种微小的、通常难以察觉的扰动，能够导致模型以高置信度做出错误分类。一个特别重要的相关现象是对抗可迁移性：为一个模型精心构造的对抗样本，也常常能够欺骗在同一任务上训练的其他模型，即使这些模型具有不同的架构或训练流程。可迁移性表明，不同的模型可能共享被相同扰动所利用的内部表示。在本文中，我们采用这一视角作为动机，将可迁移性用作表示分析的工具。我们不仅仅追问模型是否会失败，而是追问这种共同的失败揭示了模型内部学到的表示的什么信息，并将重点放在鲁棒模型上。如果两个模型被相同……（原文摘要在此处截断）

    arXiv:2612.15845v1 Announce Type: new  Abstract: Deep Neural Networks (DNNs) have achieved strong performance on image classification tasks; however, they remain highly vulnerable to adversarial examples - small, often imperceptible, perturbations that can cause confident misclassification. A particularly important related phenomenon is adversarial transferability: adversarial examples crafted for one model can also frequently fool other models trained for the same task, even when these models have different architectures or training procedures. Transferability suggests that different models may share internal representations that are exploited by the same perturbations. In this paper, we adopt this perspective as motivation to use transferability as a tool for representation analysis. Rather than asking only whether models fail, we ask what this shared failure reveals about the representations learned inside the models, with an emphasis on robust models. If two models are fooled by th
    
[^192]: 一种基于协议的5G入侵检测可解释人工智能（XAI）框架

    A Protocol-Based XAI Framework for 5G Intrusion Detection

    [https://arxiv.org/abs/2612.15844](https://arxiv.org/abs/2612.15844)

    该论文提出了一种基于干预式TreeSHAP、按协议分层对比解释的可解释AI框架，确保5G入侵检测中不同协议的流量特征互不混淆，并通过实验验证了关键行为特征对检测决策的重要性。

    

    5G网络中的机器学习入侵检测需要分析师能够信任的解释。本工作提出了一种基于干预式TreeSHAP的XAI框架，其中每条流量流都是通过与相同协议的背景数据集进行对比来解释的，从而确保不同协议的取值不会被混淆。该框架应用于5G-NIDD数据集，在二分类、多分类和one-vs-rest等多种任务形式下进行评估，评估指标包括描述准确性、稀疏性和稳定性。研究结果表明，检测决策是由行为特征（如连接次数、目的端口和流量大小）而非协议本身来解释的，并且移除排名靠前的特征比随机移除特征对检测性能的损害更大。

    arXiv:2612.15844v1 Announce Type: cross  Abstract: Machine learning intrusion detection in 5G networks needs explanations that analysts can trust. This work proposes an XAI framework based on interventional TreeSHAP in which each flow is explained against a background set of the same protocol, so that values of different protocols are never mixed. The framework is applied to the 5G-NIDD dataset under binary, multiclass and one-vs-rest formulations, and evaluated for descriptive accuracy, sparsity and stability. Decisions are explained by behavioural features, such as connection counts, destination ports and traffic volumes, rather than the protocol, and removing the top-ranked features degrades detection more than removing random ones.
    
[^193]: 无需标签的跨编码器更新分类器保留方法

    Preserving Classifiers Across Encoder Updates Without Labels

    [https://arxiv.org/abs/2612.15840](https://arxiv.org/abs/2612.15840)

    提出一种无需原始标签的方法，仅利用两个编码器对无标签输入的嵌入，通过直接分数回归将线性分类器迁移到新编码器，在视觉基准上相比Procrustes迁移显著提升平均准确率。

    

    编码器的更新可能使分类器失效，尤其是当其原始标签不可用于重新拟合时。我们研究如何利用由两个编码器嵌入的无标签输入，将线性分类器迁移到一个固定的替换编码器上。对于在原始配对嵌入所张成空间上的线性更新，当存储的分数沿更新所塌缩的方向保持恒定时，这些分数可以被精确恢复。在主要视觉基准上，直接分数回归相比Procrustes迁移将平均准确率提高了0.0573（95%区间[0.0294, 0.0832]）。在匹配的中心化、偏移和有效惩罚条件下，它给出的分类器与反向岭回归组合完全相同。核回归可进一步提升准确率，但代价是需要保留配对嵌入。拟合配对分布的偏移可能降低准确率，即使存储的分数在这些配对上已被充分表示。在部署分布上，固定……

    arXiv:2612.15840v1 Announce Type: new  Abstract: An encoder update can invalidate a classifier whose original labels are unavailable for refitting. We study how to transport a linear classifier to a fixed replacement encoder using unlabeled inputs embedded by both encoders. For a linear update on the span of the original paired embeddings, the stored scores are recoverable exactly when they are constant along the directions the update collapses. On the main vision benchmarks, direct score regression improves mean accuracy over Procrustes transport by 0.0573 (95% interval [0.0294, 0.0832]). It gives the same classifier as backward ridge composition under matched centering, offsets, and effective penalties. Kernel regression improves accuracy further at the cost of retaining the paired embeddings. A shift in the distribution of fitting pairs can reduce accuracy even when the stored scores on those pairs are well represented. On the deployment distribution, disagreement between the fixed 
    
[^194]: Healing 实现深度跨层 KV 缓存压缩

    Healing Unlocks Deep Cross-Layer KV Cache Compression

    [https://arxiv.org/abs/2612.15818](https://arxiv.org/abs/2612.15818)

    该论文提出通过"healing"蒸馏离线训练的轻量级线性编码器-解码器，将每16个连续层的KV缓存压缩为每个token仅一个潜向量，突破了现有跨层共享方法最高20倍的压缩率限制。

    

    键值缓存使自回归语言模型在生成 token 时无需重新计算上下文，但缓存会随序列长度线性增长，从而使 GPU 显存成为瓶颈。现有的压缩方法依赖于 token 淘汰、量化、系统级分页，或低秩与跨层共享，但其中跨层共享紧凑表示的方法，迄今所报道的压缩率最高仅达 20 倍（在不进行 token 淘汰的情况下）。在此，我们通过为每 16 个连续层组成的块中的每个 token 仅存储一个紧凑的潜向量来突破这一限制。轻量级的线性编码器和解码器将每个块的键和值映射到这一共享潜空间中，并即时重建各个层，因此在推理过程中完整缓存永远不会被真正物化。这些映射通过 healing（即通过蒸馏精确……计算得到的输出 logits 和隐藏状态）进行离线训练，每个模型仅需训练一次。

    arXiv:2612.15818v1 Announce Type: cross  Abstract: Key-value (KV) caching allows an autoregressive language model to generate tokens without recomputing its context, but the cache grows linearly with sequence length, so that GPU memory becomes the bottleneck. Existing compression methods rely on token eviction, quantization, system-level paging, or low-rank and cross-layer sharing, but those that share a compact representation across layers have so far been reported only up to 20x compression (without token eviction). Here we overcome this limit by storing a single compact latent vector per token for each block of 16 consecutive layers. Lightweight linear encoders and decoders map each block's keys and values into this shared latent space and reconstruct individual layers on the fly, so that the full cache is never materialized during inference. These maps are trained offline, once per model, by healing, that is, by distilling the output logits and hidden states obtained with the exact
    
[^195]: 拉曼光谱机器学习还需要预处理吗？从化学计量学到表格基础模型的基准测试

    Does machine learning on Raman spectra still need preprocessing? A benchmark from chemometrics to tabular foundation models

    [https://arxiv.org/abs/2612.15816](https://arxiv.org/abs/2612.15816)

    该大规模基准测试（26种预处理配方×15个模型×46个数据集上的118个任务）表明，在拉曼光谱机器学习中，模型选择对误差的影响大于预处理配方的选择。

    

    拉曼模型如今已应用于生物反应器监测、细菌识别以及体液疾病筛查，而所有这些模型都依赖于训练前做出的预处理选择。关于这一选择的大多数证据来自仅涉及少量数据集和模型的研究。表格基础模型最近才被证明在表格数据上具有强大性能，但也鲜少在拉曼光谱上进行测试。在大规模基准测试中，我们将26种预处理配方（即由平滑、基线校正和归一化等步骤组成的固定序列）应用于15个模型——从偏最小二乘法（PLS）到表格基础模型（TFMs）——在46个公开数据集上执行118个回归和分类任务。我们比较了提前选定一种配方（为所有模型统一选择，或为每个模型族分别选择）与通过训练数据交叉验证为每个任务单独选择配方这两种方式。我们的结果表明，模型对误差的影响大于预处理配方：即使为每个任务单独选择配方，也没有其他模型超过（原文在此处被截断）

    arXiv:2612.15816v1 Announce Type: new  Abstract: Raman models now monitor bioreactors, identify bacteria, and screen body fluids for disease, and all of them depend on a preprocessing choice made before training. Most evidence for that choice comes from studies involving few datasets and models. Tabular foundation models (TFMs), which have only recently proven strong on tabular data, have also rarely been tested on Raman spectra. In a large-scale benchmark, we apply 26 preprocessing recipes, fixed sequences of steps such as smoothing, baseline correction, and normalization, to 15 models, from partial least squares (PLS) to TFMs, on 118 regression and classification tasks across 46 public datasets. We compare choosing a recipe in advance, one for all models or one per model family, with choosing it for each task by cross-validation on its training data. Our results show that the model affects the error more than the recipe: even with its recipe chosen per task, no other model beats the 
    
[^196]: CellDev-LLM：一个用于预测秀丽隐杆线虫胚胎发生过程中细胞动态的多模态大语言模型框架

    CellDev-LLM: A Multimodal Large Language Model Framework for Predicting Cellular Dynamics during Caenorhabditis elegans Embryogenesis

    [https://arxiv.org/abs/2612.15808](https://arxiv.org/abs/2612.15808)

    CellDev-LLM 将线虫胚胎中单个细胞的尺寸、年龄与基因表达历史窗口序列化为文本（可选结合细胞图像），利用冻结的 Gemma 3 嵌入训练轻量级预测器，可在与最佳传统基线相当的水平上预测细胞的终末命运、分裂时间及未来测量。

    

    在此，我们探究预训练多模态大语言模型的表征能否预测秀丽隐杆线虫胚胎发生过程中单个细胞的行为。我们的框架 CellDev-LLM 将细胞的一段短历史窗口（细胞大小、年龄以及按细胞身份分配的基于报告基因的基因表达）序列化为文本，可选择性地加入细胞图像，从 Gemma 3 4B 中提取冻结的嵌入表示，并在此基础上训练轻量级预测器。利用来自一个野生型胚胎的细胞分辨率延时成像数据以及五个细胞层面的训练-测试划分，我们评估了对终末命运、分裂时间以及未来测量的预测。在给定相同测量的情况下，CellDev-LLM 的表现与最佳传统基线方法相当：在五个划分上取平均，其七分类命运预测准确率为 73.9%（基线为 73.0%），分裂时间的平均绝对误差为 5.50 个时间点（基线为 5.55）。添加分割图像后……（摘要原文在此处截断）

    arXiv:2612.15808v1 Announce Type: cross  Abstract: Here we ask whether representations from a pretrained multimodal large language model can predict the behavior of individual cells during Caenorhabditis elegans embryogenesis. Our framework, CellDev-LLM, serializes a short window of a cell's history (cell size, age and reporter-based gene expression assigned by cell identity) as text, optionally adds an image of the cell, extracts frozen embeddings from Gemma 3 4B and trains lightweight predictors on them. Using cell-resolved time-lapse data from one wild-type embryo and five cell-level train-test splits, we evaluated prediction of terminal fate, time to division and future measurements. Given the same measurements, CellDev-LLM performed comparably to the best conventional baselines: averaged over the five splits, its seven-class fate accuracy was 73.9% (baseline, 73.0%) and its mean absolute error for time to division was 5.50 time points (baseline, 5.55). Adding a segmented image rai
    
[^197]: 基于量子先验的高性能生成式人工智能

    Performant Generative AI with Quantum Priors

    [https://arxiv.org/abs/2612.15807](https://arxiv.org/abs/2612.15807)

    该研究将量子退火处理器生成的4096量子比特自旋玻璃分布作为大规模非玻尔兹曼先验融入图像生成框架，并通过哈密顿量感知桥接、混合空间分布匹配和投影判别器等技术创新，实现了具有竞争力的生成性能。

    

    量子系统能够表示复杂的多模态概率分布，这使其成为生成模型中先验分布的有力候选。在当前的量子计算平台中，量子退火处理器因其大规模特性和能够获取难以用经典方法复现的自旋玻璃分布而尤为引人注目。在本研究中，我们将这些分布作为图像自编码器中的生成资源，并展示了具有竞争力的性能。这些先验是在Advantage2量子退火处理器的4096量子比特子图上，于较宽的退火时间范围内制备的。将如此大规模的非玻尔兹曼先验融入先进的生成框架需要多项技术创新，包括哈密顿量感知桥接、跨混合连续与离散空间的分布匹配，以及投影判别器。我们的模型实现了显著更低的Fréchet Inception距离（FID）……

    arXiv:2612.15807v1 Announce Type: cross  Abstract: Quantum systems can represent complex, multimodal probability distributions, making them promising candidates for use as priors in generative models. Among current quantum computing platforms, quantum annealing processors are particularly attractive for their large scale and demonstrated access to spin-glass distributions that are hard to reproduce classically. Here we use these distributions as a generative resource within an image autoencoder and demonstrate competitive performance. The priors are prepared over a wide range of annealing times on a 4096-qubit subgraph of an Advantage2 quantum annealer. Incorporating such a large-scale, non-Boltzmann prior into an advanced generative framework required several technical innovations, including Hamiltonian-informed bridges, distribution matching across mixed continuous and discrete spaces, and a projected discriminator. Our model achieves considerably lower Fr\'echet Inception Distance (
    
[^198]: 面向时间序列预测的具有时序自适应的实例相关共形预测

    Instance-Dependent Conformal Prediction with Temporal Adaptation for Time-Series Forecasting

    [https://arxiv.org/abs/2612.15806](https://arxiv.org/abs/2612.15806)

    该论文提出了一种结合实例相关自适应与时序自适应的共形预测框架，利用模型预测的不确定性归一化残差并持续更新校准窗口，使时间序列预测区间既能反映单个预测实例的难度，又能适应时间分布变化。

    

    时间序列预测需要可靠的不确定性估计，以支持风险感知的决策。尽管共形预测在可交换性假设下能提供模型无关的预测区间，并具有有限样本、分布无关的覆盖率保证，但将其应用于时间序列数据充满挑战，因为时间依赖性和非平稳性通常会破坏可交换性。现有针对时间序列的共形方法主要将校准过程适应于时间上的分布变化，而所得区间可能无法充分反映单个预测实例的难度。我们提出了一个共形预测框架，它结合了两种互补的自适应形式：实例相关自适应，通过使用模型预测的不确定性对残差进行归一化来实现；以及时序自适应，通过持续更新的共形校准窗口来实现。我们使用概率预测模型来实例化该框架（摘要在此处截断）。

    arXiv:2612.15806v1 Announce Type: cross  Abstract: Time-series forecasting requires reliable uncertainty estimates for risk-aware decision making. Although conformal prediction provides model-agnostic prediction intervals with finite-sample, distribution-free coverage guarantees under exchangeability, applying it to time-series data is challenging because temporal dependence and nonstationarity generally violate exchangeability. Existing conformal approaches for time series primarily adapt calibration to temporal distribution changes, while the resulting intervals may not adequately reflect the difficulty of individual forecast instances. We propose a conformal framework that combines two complementary forms of adaptation: instance-dependent adaptation, obtained by normalizing residuals using model-predicted uncertainty, and temporal adaptation, obtained through a continuously updated conformal calibration window. We instantiate the framework using probabilistic forecasting models whos
    
[^199]: 面向基于图神经网络的粒子径迹重建中图构建的模块图辅助双重度量学习方法

    Module Map-Assisted Double Metric Learning for Graph Construction in Graph Neural Network-Based Particle Tracking

    [https://arxiv.org/abs/2612.15804](https://arxiv.org/abs/2612.15804)

    本文提出一种模块图辅助的双重度量学习方法，将高效的查找表式图构建与神经网络学习的度量空间相结合，以改进高亮度LHC粒子径迹重建中图神经网络的图构建阶段。

    

    基于图神经网络的流水线已成为高亮度大型强子对撞机（HL-LHC）粒子径迹重建的一种主流方法。这类流水线通常包含三个阶段：图构建、边分类和图分割。图构建目前采用两种互补的方法。模块图（Module Map）方法利用一个记录允许的模块间连接关系的查找表来构建候选边，随后应用由模拟数据导出的几何切割条件。由于它依赖快速的查找操作和简单的几何切割，该方法计算效率很高，但其边选择可能受限于手工设计的几何特征和判据。相比之下，双重度量学习（Double Metric Learning, DML）方法使用在模拟数据上训练的神经网络，将探测器击中点嵌入到一个学习得到的潜在空间中，使属于同一粒子轨迹的击中点在该空间中相互靠近。候选边则通过最近邻搜索构建……

    arXiv:2612.15804v1 Announce Type: new  Abstract: Graph neural network-based pipelines have emerged as a prominent approach for particle tracking at the High-Luminosity Large Hadron Collider. They typically consist of three stages: graph construction, edge classification, and graph segmentation. Two complementary approaches are used for graph construction. The Module Map approach constructs candidate edges using a lookup table of allowed module-to-module connections, followed by geometric cuts derived from simulation. It is computationally efficient because it relies on fast lookup operations and simple geometric cuts, but its edge selection can be limited by hand-crafted geometric features and criteria. In contrast, the Double Metric Learning (DML) approach uses a neural network trained on simulated data to embed detector hits into a learned latent space in which hits associated with the same particle trajectory are brought closer together. Candidate edges are constructed through neare
    
[^200]: vCheck：面向大语言模型训练的形式化验证检查点机制

    vCheck: Formally Verified Checkpointing for LLM Training

    [https://arxiv.org/abs/2612.15803](https://arxiv.org/abs/2612.15803)

    vCheck 是首个经过形式化验证的大语言模型训练异步检查点机制，通过验证高效异步设计的正确性，避免了错误检查点在恢复时无声地破坏模型权重训练的问题。

    

    大规模大语言模型（LLM）训练任务会在数千个加速器上运行数周之久，链路抖动、硬件故障和软件崩溃都可能例行性地将其中断。为了避免从头重新开始，任务会周期性地对自身状态进行检查点保存，并在发生故障后从最新的快照恢复训练。为了在不中断训练的情况下频繁进行检查点保存，近来的检查点机制采用异步方式：即在训练持续运行的同时保存检查点。这种并发性正是 bug 藏身之处。此类 bug 十分危险，因为一个错误的检查点在恢复时不会报出任何错误，任务会悄无声息地训练出一组错误的模型权重。传统测试无法排除这些 bug，因为有限数量的测试用例无法覆盖所有的执行交错和崩溃点。我们提出了 vCheck，这是首个针对 LLM 训练的形式化验证检查点机制。vCheck 验证的是高效的异步设计，而非退回到（可以说更易于验证的）同步设计。

    arXiv:2612.15803v1 Announce Type: cross  Abstract: Large-scale LLM training jobs run across thousands of accelerators for weeks. Link flaps, hardware faults, and software crashes can routinely interrupt them. To avoid restarting from scratch, a job periodically checkpoints its state and resumes from the most recent snapshot after a failure. To checkpoint frequently without stalling training, recent checkpointers are asynchronous: they save a checkpoint while training keeps running. This concurrency is where bugs hide. Such bugs are dangerous because an incorrect checkpoint restores without any error, so the job silently trains an incorrect set of model weights. Conventional testing cannot rule them out, because a bounded number of test cases cannot cover every interleaving and crash point.   We present vCheck, the first formally verified checkpointer for LLM training. vCheck verifies the efficient, asynchronous design instead of falling back to a synchronous one, which is arguably easi
    
[^201]: ReForge：基于大语言模型引导的高强钢再设计以降低原材料成本

    ReForge: LLM-Guided Redesign of High-Strength Steels for Lower Raw-Material Cost

    [https://arxiv.org/abs/2612.15802](https://arxiv.org/abs/2612.15802)

    ReForge是一个将大语言模型定义搜索空间、多目标优化器和机器学习性能预测器三者耦合的框架，可在保持机械性能的前提下重新设计超高强度钢以降低原材料成本。

    

    超高强度钢对国防和航空航天应用至关重要，但其高昂的材料成本限制了更广泛的应用。在保持机械性能的同时重新设计现有合金以降低成本，通常需要反复实验和昂贵的模拟。机器学习已日益应用于性能预测、逆向设计和智能体工作流程，但这些能力大多是独立开发的，预测器和优化器局限于预定义的数据和搜索空间，且其组合使用的可靠性缺乏充分验证。因此，我们提出了ReForge，一个将这些能力相结合的框架，用于在保持机械性能的同时重新设计现有钢材以降低原材料成本。ReForge利用大语言模型定义成分和加工工艺的搜索区域，多目标优化器在该区域内寻找候选方案，并由学习到的性能预测器进行评估。为了考虑……

    arXiv:2612.15802v1 Announce Type: new  Abstract: Ultra-high-strength steels are essential for defense and aerospace applications, but their high material costs limit broader use. Redesigning existing alloys for lower cost while retaining mechanical performance typically requires iterative experimentation and costly simulations. Machine learning has increasingly been applied to property prediction, inverse design, and agentic workflows, but these capabilities are largely developed separately, with predictors and optimizers confined to predefined data and search spaces and their combined reliability under-examined. We therefore present ReForge, a framework that couples these capabilities to redesign an existing steel for lower raw-material cost while retaining its mechanical properties. ReForge uses a large language model to define composition and processing search regions, within which a multi-objective optimizer finds candidates evaluated by a learned property predictor. To account for
    
[^202]: SER-RS：针对随机平滑的选择-证据回收方法

    SER-RS: Selection-Evidence Recycling for Randomized Smoothing

    [https://arxiv.org/abs/2612.15797](https://arxiv.org/abs/2612.15797)

    SER-RS通过复用序贯随机平滑中原本被丢弃的选择集合证据，并仅用依赖于类别数的因子校正选择偏差，在保证认证有效性的同时实现提前停止、将前向传播次数近乎减半。

    

    随机平滑能够证明分类器的预测在某一半径内保持不变，但需要在高斯噪声下进行大量前向传播。标准的随机平滑使用一组带噪声的预测来选择类别，再使用一组全新的预测来证明该类别，并丢弃选择集合，因为针对从数据中选出的类别所建立的界会产生偏差。序贯方法平均可将认证过程缩短至几千个样本，但仍然会丢弃选择集合，而选择集合可能占全部前向传播的一半。我们提出SER-RS，它像序贯方法一样提前停止，同时还复用选择集合。对于预先固定的目标半径，SER-RS累积在每个样本数量下都保持有效的证据，并在能够断言该半径已被认证或无法被认证时停止。为了使这种复用有效，它通过一个仅取决于类别数量的因子来校正类别选择对证据造成的偏差。由此，错误断言的概率…

    arXiv:2612.15797v1 Announce Type: new  Abstract: Randomized smoothing (RS) certifies that a classifier's prediction is unchanged within an $\ell_2$ radius, but requires many forward passes under Gaussian noise. Standard RS uses one set of noisy predictions to select a class and a fresh set to certify it, and discards the selection set because a bound for a class chosen from the data would be biased. Sequential methods shorten certification to a few thousand samples on average but still discard the selection set, which can make up half of all forward passes. We propose SER-RS, which stops early like sequential methods and also reuses the selection set. For a target radius fixed in advance, SER-RS accumulates evidence that stays valid at every sample size and stops once it can claim that the radius is certified or that it cannot be. To make this reuse valid, it corrects the evidence for the choice of class by a factor that depends only on the number of classes. A false claim then has pro
    
[^203]: 学习曲线：数学、心理学、控制论、机器学习

    Learning Curves: Mathematics, Psychology, Cybernetics, Machine Learning

    [https://arxiv.org/abs/2612.15778](https://arxiv.org/abs/2612.15778)

    该专著提出了活动与经验形成的统一数学模型，将过去百年间心理学、控制论与机器学习中的三余种学习曲线模型纳入同一框架，使指数、逻辑斯蒂和幂律曲线成为其特例。

    

    该专著致力于迭代学习的数学模型——即学习系统（自然或人工的）在外部条件恒定且目标不变的情况下重复执行相同的行为。本书系统化了过去一个世纪中在心理学、控制论、控制理论与机器学习领域提出的三多种学习曲线模型。全书的核心是活动与经验形成的通用数学模型，在此框架下，上述各种方法均可被视为同一结构的特例：学习曲线的形状由不确定性因素状态的概率分布、掌握与遗忘的概率，以及活动各组成部分之间的相互作用结构所决定。指数曲线、逻辑斯蒂曲线和幂律曲线均可作为该模型的特例导出；书中还讨论了最优学习问题以及疲劳、休息与自我调节的模型。

    arXiv:2612.15778v1 Announce Type: new  Abstract: The monograph is devoted to mathematical models of iterative learning - the repeated performance, by a learning system (natural or artificial), of the same actions under constant external conditions and an unchanging goal. It systematizes more than thirty models of learning curves proposed over the past century in psychology, cybernetics, control theory, and machine learning. The core of the book is a general mathematical model of activity and experience formation, within which these approaches turn out to be special cases of a single construction: the shape of the learning curve is determined by the probability distribution of the states of the uncertainty factor, by the probabilities of mastering and forgetting, and by the structure of interaction among the components of activity. Exponential, logistic, and power-law curves are obtained as special cases of this model; problems of optimal learning and models of fatigue, rest, and self-r
    
[^204]: 高斯过程变分自编码器的跨域推断

    Inter-domain Inference for Gaussian Process Variational Autoencoders

    [https://arxiv.org/abs/2612.15755](https://arxiv.org/abs/2612.15755)

    该论文提出了一种基于一般线性泛函诱导变量的可扩展GPVAE推断框架，将标准诱导点推断作为特例，并支持通过傅里叶特征等诱导特征灵活引入算子相关的表示与计算结构。

    

    高斯过程变分自编码器（GPVAE）通过潜在的高斯过程先验有效地建模样本间的依赖关系，但在大规模场景下其推断的计算代价仍然过高。现有方法通常依赖于诱导点（inducing points），这些点仅限于输入域内的函数值评估，并且对归纳偏置的控制能力有限。我们提出了一种可扩展的 GPVAE 推断框架，该框架使用定义为潜在高斯过程的一般线性泛函的诱导变量，而非点评估。我们的公式将标准的基于诱导点的 GPVAE 推断作为特例恢复出来，并得到了一个简化的“重构项减去KL散度”的训练目标，使这种联系得以明确体现。更广泛地说，该框架提供了一个有原则的接口，可以通过诱导特征的选择来引入依赖于算子的表示和计算结构。特别地，我们使用傅里叶特征实例化了该框架，以捕捉全局……

    arXiv:2612.15755v1 Announce Type: new  Abstract: Gaussian Process Variational Autoencoders (GPVAEs) effectively model sample dependencies via latent GP priors, but their inference remains computationally prohibitive at scale. Existing methods typically rely on inducing points, which are restricted to evaluations in the input domain and provide limited control over inductive bias. We introduce a scalable inference framework for GPVAEs that uses inducing variables defined as general linear functionals of the latent GPs, rather than point evaluations. Our formulation recovers the standard inducing-point GPVAE inference as a special case and yields a simplified reconstruction-minus-KL training objective that makes this connection explicit. More broadly, it provides a principled interface for incorporating operator-dependent representations and computational structures via the choice of inducing features. In particular, we instantiate this framework using Fourier features to capture global 
    
[^205]: 基于线性加性能量模型的无监督组合泛化

    Unsupervised Compositional Generalization with Linear Additive Energy Models

    [https://arxiv.org/abs/2612.15750](https://arxiv.org/abs/2612.15750)

    本文为线性加性能量模型建立了无监督组合泛化的可辨识性理论，证明在能量差分向量线性独立的条件下，拟合无标签数据边际分布即可在置换与比特翻转意义下辨识潜在二值属性，并刻画了仅观测部分组合时仍能实现属性解耦所需的几何条件。

    

    模型能否在既未观察到属性标签、也未观察到全部 $2^k$ 种组合的情况下，学会重组 k 个潜在二值属性？受近期利用加性能量分布（AED）来表示和组合视觉概念的工作启发，我们为这种组合结构在何种条件下可从无标签数据中辨识提供了新的理论结果。具体而言，我们研究了具有潜在二值属性、且能量关于观测呈线性的加性能量分布。在假设能量差分向量线性独立的条件下，我们证明：当所有属性组合都被观测到时，对无标签数据边际分布 p(x) 的精确拟合可以在置换和独立比特翻转的意义下辨识出这些属性。随后，我们考虑了更困难的组合泛化任务，即仅观测到全部组中某个未知子集的混合。我们刻画了此类部分支持集的几何性质，在这些几何条件下属性仍可实现解耦，从而……

    arXiv:2612.15750v1 Announce Type: cross  Abstract: Can a model learn to recombine k latent binary attributes when neither their labels nor all $2^k$ of their combinations are observed? Motivated by recent work using additive energy distributions (AEDs) to represent and compose visual concepts, we provide novel theoretical results for when such compositional structure is identifiable from unlabeled data. Specifically, we study AEDs with latent binary attributes and energies linear in the observations. Assuming that the energy difference vectors are linearly independent, we show that, when all combinations of attributes are observed, exact fitting of the unlabeled data marginal p(x) identifies the attributes up to permutation and independent bit flips. Next, we consider a harder task of compositional generalization, in which a mixture of an unknown subset of all groups is observed. We characterize the geometry of such partial supports which enable disentanglement of attributes, and thus 
    
[^206]: HellingerIEP：污染协变量偏移下的稳定域适应

    HellingerIEP: Stable Domain Adaptation under Contaminated Covariate Shift

    [https://arxiv.org/abs/2612.15735](https://arxiv.org/abs/2612.15735)

    提出HellingerIEP方法，通过将密度比的平方根参数化转化为凸优化问题，在无标签目标样本受污染的协变量偏移场景下实现稳定的域适应，并给出一致性与渐近正态性的理论保证。

    

    重要性加权是协变量偏移下域适应的标准方法，但当无标签目标样本受到污染时，直接的密度比估计可能不稳定。现有的鲁棒方法通常依赖于用户指定的修剪或重加权机制。我们研究了密度比目标函数的散度几何结构如何影响对污染的敏感性。我们提出了HellingerIEP，这是一种由变分Hellinger目标导出的非负核估计器。对密度比的平方根进行参数化可得到一个凸优化问题，并且对于固定的核字典和正则化水平，我们建立了相应正则化总体解的一致性，以及在内部性条件下的渐近正态性。在常见的平方根密度比参数化下，Hellinger、KL和Pearson的目标得分贡献分别包含 $w^{-1}$、$w^{-1/2}$ 和 $w^{1/2}$ 量级的因子。

    arXiv:2612.15735v1 Announce Type: cross  Abstract: Importance weighting is a standard approach to domain adaptation under covariate shift, but direct density-ratio estimation can be unstable when the unlabeled target sample is contaminated. Existing robust methods often rely on user-specified trimming or reweighting mechanisms. We study how the divergence geometry of a density-ratio objective affects contamination sensitivity. We introduce HellingerIEP, a nonnegative kernel estimator derived from a variational Hellinger objective. Parameterizing the square root of the density ratio yields a convex optimization problem, and, for a fixed kernel dictionary and regularization level, we establish consistency for the corresponding regularized population solution and asymptotic normality under an interiority condition. Under a common square-root ratio parameterization, the Hellinger, KL, and Pearson target-score contributions contain factors of orders $w^{-1}$, $w^{-1/2}$, and $w^{1/2}$, resp
    
[^207]: HealDA v2：扩展AI数据同化，直至超越其自身的训练目标

    HealDA v2: Scaling AI data assimilation until it outperforms its own training target

    [https://arxiv.org/abs/2612.15734](https://arxiv.org/abs/2612.15734)

    HealDA v2通过扩展观测数据组合、重新设计视频数据同化架构并直接在业务观测存档上训练，将仅依赖观测的AI数据同化扩展至业务可用的初始条件，使其预报技巧超越自身训练目标ERA5，消除了此前12至24小时的预报提前期差距。

    

    AI天气预报模型在中期预报技巧上如今已可媲美领先的数值天气预报（NWP）系统，但大多数模型仍依赖计算成本高昂的NWP数据同化来获取初始条件，这限制了新观测数据能多快地反馈到预报中。HealDA v1证明了仅从观测数据学习得到的分析场可以用来初始化独立训练的AI预报模型，但与ERA5初始化相比，其预报损失了约12至24小时的有效提前时间。HealDA v2通过三个方面将该方法扩展至业务可用的初始条件：（1）通过扩展的观测数据组合以及重新设计的视频数据同化架构（在48小时内使用约2亿条观测数据）来提升分析和预报技巧；（2）通过在规则的0.25°网格上原生预测104个变量场，扩大了与预报模型的兼容性；（3）直接在NNJA BUFR业务观测存档上进行训练……

    arXiv:2612.15734v1 Announce Type: cross  Abstract: AI weather forecast models now rival leading numerical weather prediction (NWP) systems in medium-range skill, yet most still depend on computationally expensive NWP data assimilation for their initial conditions, limiting how quickly new observations can inform their forecasts. HealDA v1 showed that analyses learned from observations alone could initialize independently trained AI forecast models, but its forecasts lost about 12--24 hours of effective lead time relative to ERA5 initialization. HealDA v2 scales this approach toward operationally useful initial conditions in three ways: (1) improving analysis and forecast skill through an expanded observation suite and a redesigned video data-assimilation architecture using $\approx$200 million observations over 48 hours; (2) broadening forecast-model compatibility by predicting 104 fields natively on a regular $0.25^\circ$ grid; and (3) training directly on NNJA BUFR archives of operat
    
[^208]: 在一个模型中教学，在另一个模型中读取：无需训练即可在大型语言模型之间迁移微调得到的事实

    Teach One Model, Read It in Another: Moving Fine-Tuned Facts Between LLMs Without Training

    [https://arxiv.org/abs/2612.15723](https://arxiv.org/abs/2612.15723)

    该论文发现仅输出判定词元的模型在LoRA微调后仍会以姓名处的早期层向量形式存储所学事实，并且通过在不相关姓名上拟合的线性映射，可以无需任何训练就将这些事实在来自不同开发商的LLM之间迁移。

    

    奖励模型、防护模型和验证器只输出一个判定词元，从不复现它们所评判的文本。这类训练是否仍然存储了语句所表达的内容？存储在哪里？我们训练LoRA适配器将关于虚构人物的陈述标注为真或假，然后仅在选定词元处激活每个适配器。在来自五家开发商的七个模型中，仅在人物姓名处激活适配器，就能使冻结的基础模型在15-37%的事实中将其学习到应判为“真”的值排在32个候选值之首（标签打乱后为3-9%）。这种存储跟随的是标签而非真实情况，且主要对基础模型已经知道的值有效。在Qwen3.5中，该存储体现为每个姓名处的一个早期层向量，部分由跨人物共享的值编码构成，但它既非必需（仅限于后期层的适配器无需它也能学会该任务），也不是查找表（在其键被删除后，针对其中一个事实进行20步训练即可恢复另外两个）。通过在不相关姓名上拟合的线性映射，可以迁移这些事实。（摘要原文在此处截断）

    arXiv:2612.15723v1 Announce Type: new  Abstract: Reward models, guards and verifiers emit one verdict token and never reproduce the text they judge. Does such training still store what the statements say, and where? We train LoRA adapters to label statements about invented people True or False, then switch each adapter on only at chosen tokens. In seven models from five developers, switching the adapter on only at the person's name makes the frozen base model rank the value it learned to call True first of 32 for 15-37% of facts (3-9% with shuffled labels). The store follows the label, not the truth, and holds mainly for values the base model already knows. In Qwen3.5 it is an early-layer vector at each name, partly built from value codes shared across people, but neither necessary (an adapter confined to later layers learns the task without it) nor a lookup table (after its key is deleted, 20 steps on one fact restore the other two). A linear map fitted on unrelated names moves these 
    
[^209]: 利用随机森林模型集成预测盖亚食双星的有效温度

    Effective temperature prediction for Gaia eclipsing binaries using ensemble of random forest models

    [https://arxiv.org/abs/2612.15712](https://arxiv.org/abs/2612.15712)

    本研究构建了一个仅基于盖亚DR3测光和食双星目录参量（刻意排除视差以保证独立性）的四模型随机森林集成框架，为约89.4万颗缺乏有效温度估计的盖亚食双星预测有效温度。

    

    食双星（EB）是恒星物理学的重要基准，能够提供精确的恒星质量和半径测量，同时也是宇宙距离尺度的重要指示器。在已识别的217万颗食双星中，约有89.4万颗缺乏有效温度（Teff）的估计值。本工作旨在通过开发一个稳健的机器学习框架来填补这一空白，该框架仅使用盖亚DR3测光数据和食双星目录参量来预测光度学恒星参量化器（GSP-Phot）的预期有效温度，并刻意排除视差数据，以确保后续绝对标定的独立性。我们基于GSP-Phot温度数据训练了四个互补的随机森林模型：一个使用盖亚星等、颜色、消光和轨道频率的基础模型；一个仅限于使用带有质量标记的GSP-Phot标签的模型；一个通过特征空间的无监督K-means聚类成员关系增强的模型；以及一个结合了光变曲线形态（摘要在此处截断）……

    arXiv:2612.15712v1 Announce Type: cross  Abstract: Eclipsing binaries (EBs) are essential benchmarks for stellar physics, providing precise measurements of stellar masses and radii while serving as vital indicators for the cosmic distance scale. Approximately 894 000 of the 2.17 million identified EBs lack effectivetemperature (Teff) estimates. This work aims to bridge this gap by developing a robust machine learning framework to predict expected General Stellar Parametriser from Photometry (GSP-Phot) Teff using exclusively Gaia DR3 photometry and EB catalogue quantities, deliberately excluding parallax to ensure the independence of subsequent absolute scaling. We trained four complementary random forest models on GSP-Phot temperatures: a base model using Gaia magnitudes, colours, extinction, and orbital frequency; a model restricted to quality flagged GSP-Phot labels; a model augmented withunsupervised K-means memberships of the feature space; and a model incorporating light curve mor
    
[^210]: 具有未知载荷分组的矩阵因子模型的估计与推断

    Estimation and Inference for Matrix Factor Models with Unknown Loading Groups

    [https://arxiv.org/abs/2612.15700](https://arxiv.org/abs/2612.15700)

    本文提出具有潜在分组结构的矩阵因子模型，能以概率趋近于1精确恢复未知的行列分组并达到先知估计量的效果，其收敛速度仅取决于分组数目而非矩阵维度，且组级载荷与因子的估计量无需聚类调整即具有渐近正态性。

    

    本文针对高维矩阵值时间序列，提出了一种具有潜在分组结构的矩阵因子模型。行与列可能属于未知的分组，且因子载荷在每一组内部是共同的。载荷空间决定了分组成员的归属，而组内平均可得到一个具有相同因子的规模更小的矩阵因子模型。作者利用这些性质，从估计出的载荷空间中恢复分组成员归属，并基于分块平均重新估计模型。在适当的分离性与正则性条件下，分组成员能够以概率趋近于1被精确恢复，此时估计量与基于真实分组的先知估计量完全一致，其收敛速度取决于分组数量而非矩阵维度。论文进一步建立了所估计的组级载荷向量与潜在因子矩阵的渐近正态性，且无需对聚类步骤进行任何调整。

    arXiv:2612.15700v1 Announce Type: cross  Abstract: This paper develops a matrix factor model with latent group structure for high-dimensional matrix-valued time series. Rows and columns may belong to unknown groups, where factor loadings are common within each group. The loading spaces determine the group memberships, and averaging within groups yields a smaller matrix factor model with the same factors. We use these properties to recover memberships from estimated loading spaces and re-estimate the model from block averages. Under suitable separation and regularity conditions, the memberships are recovered exactly with probability approaching one, and the estimator then coincides with the oracle estimator based on the true groups. Its convergence rates involve the numbers of groups in place of the matrix dimensions. We further establish asymptotic normality for the estimated group-level loading vectors and latent factor matrices, with no adjustment needed for the clustering step. Simu
    
[^211]: 通过可编程潜在上下文在架构层面实现Harness/模型协同设计

    Harness/Model Co-Design at the Architectural Level via Programmable Latent Context

    [https://arxiv.org/abs/2612.15697](https://arxiv.org/abs/2612.15697)

    提出在架构层面实现Harness与模型的协同设计，通过可编程的激活上下文（以输入层嵌入、隐藏层残差或KV对形式写入模型的潜在值），使之前被截断或摘要化的信息在不溢出上下文窗口的前提下高效呈现给模型。

    

    智能体Harness通过文本或视听token通道与模型进行通信。当前的harness/模型协同设计主要是后训练的延伸，这一通道保持固定不变，迫使Harness将所有信息扁平化为原生token，并在关键时刻截断信息：长轨迹被压缩为摘要，子智能体仅返回最终答案，检索仅显示少数候选结果。我们提出了一种架构层面的替代性协同设计方式。Harness动态编程专门的子模型，将任意信息转换为激活上下文：这些潜在值以输入层嵌入、隐藏层残差或直接摄入的键值对形式写入模型。之前被省略或摘要化的信息可以高效地呈现给模型，而不会溢出其上下文窗口。我们在四个工作负载上评估了激活上下文，以展示其保留（信息的能力）。

    arXiv:2612.15697v1 Announce Type: new  Abstract: Agent harnesses communicate with models via text or audiovisual token channels. Current harness/model co-design, largely an extension of post-training, leaves this channel fixed, forcing the harness to flatten all values into native tokens and truncate information at critical points: long trajectories are compacted into summaries, subagents return only their final answers, and retrieval shows only a few candidates. We propose an alternative form of co-design at the architectural level. The harness dynamically programs specialized sub-models that turn arbitrary information into Activation Contexts: latent values written into the model as input-layer embeddings, hidden-layer residuals or directly ingested key-value (KV) pairs. Previously elided or summarized information can then be efficiently made visible to the model without overflowing its context window. We evaluate Activation Contexts on four workloads to show their ability to preserv
    
[^212]: 桥接成像与光谱：用于星系性质推断的概率性多模态框架

    Bridging Imaging and Spectroscopy: A Probabilistic Multi-Modal Framework for Galaxy Property Inference

    [https://arxiv.org/abs/2612.15637](https://arxiv.org/abs/2612.15637)

    该论文提出一个概率性多模态框架，将测光成像与光谱数据联合映射到共享隐空间，实现星系性质的统一推断，从而克服两类数据异质性带来的挑战并增强宇宙学分析能力。

    

    近年来，大天区天文成像巡天（如DES、HSC-SSP、KiDS以及当前的LSST）的进展，使得基于大样本星系及其观测性质开展系统性宇宙学研究成为可能。与此同时，正在运行和规划中的光谱巡天（包括DESI、4MOST和MOONS）正在提供大量的红移测量。这些数据集单独使用时，已经足以对宇宙中的大尺度物质分布进行详细研究，并改进对宇宙学参数的约束。将测光与光谱信息相结合有望显著增强宇宙学分析，但由于数据本身的异质性以及统计特性的差异，在方法上仍具有挑战性。在这项工作中，我们提出了一个用于光谱与测光数据集联合分析的多模态框架。我们的方法将两类数据映射到一个共享的隐空间中（原文摘要在此处被截断）。

    arXiv:2612.15637v1 Announce Type: cross  Abstract: Recent advances in wide-area astronomical imaging surveys, such as DES, HSC-SSP, KiDS, and the current LSST, have enabled systematic cosmological studies based on large samples of galaxies and their observed properties. At the same time, ongoing and planned spectroscopic surveys, including DESI, 4MOST, and MOONS, are providing extensive redshift measurements. These datasets, when used alone, already allow detailed studies of the large-scale matter distribution in the Universe and improve constraints on cosmological parameters. Combining photometric and spectroscopic information has the potential to significantly strengthen cosmological analyses, but remains methodologically challenging due to the heterogeneous nature and differing statistical properties of the data. In this work, we present a multi-modal framework for the joint analysis of spectroscopic and photometric datasets. Our approach maps both data types into a shared latent sp
    
[^213]: 两跳何时足够？在循环Transformer中学习可复用的组合能力

    When Do Two Hops Suffice?Learning Reusable Composition in Looped Transformers

    [https://arxiv.org/abs/2612.15632](https://arxiv.org/abs/2612.15632)

    本文通过因果干预揭示循环Transformer在浅层监督下崩溃源于表示接口失败而非原子能力缺失，并提出仅用≤2跳答案、将浅层执行对齐与等待状态约束相结合的方法，即可在无需路由门控、测试时离散化或更深标签的情况下训练标准循环Transformer学习可复用的组合推理。

    

    系统性推理需要将学到的原子操作串联起来，其深度远超训练中所见的范围。权重共享的循环Transformer通过每一步应用同一个共享模块，为这一目标提供了天然的载体；然而在浅层（≤2跳）监督下，模型一旦超出训练深度便会立即崩溃。通过因果干预，我们将这种崩溃归因于表示接口的失败，而非原子能力的缺失：语义可解码性并不能保证持续的可组合性。即使单步状态能够解码出正确的token，隐藏表示也会在循环之间发生漂移，这不仅破坏新写入的输出，更关键的是破坏了那些必须在前序循环中等待、其输入尚未到达的未执行操作。在无需路由门控、测试时离散化或更深标签的情况下，我们通过将浅层执行对齐与等待状态约束相结合，仅凭≤2跳的答案训练出一个标准的全因果循环Transformer。

    arXiv:2612.15632v1 Announce Type: cross  Abstract: Systematic reasoning requires chaining learned atomic operations far beyond the depths seen in training. Weight-shared looped Transformers offer a natural substrate by applying one shared block per step, yet under shallow ($\le 2$-hop) supervision they collapse immediately past the training horizon. Through causal interventions, we trace this collapse to a representation-interface failure rather than missing atomic competence: semantic decodability does not guarantee continuous composability. Even when single-step states decode to the right tokens, hidden representations drift across loops, corrupting not only newly written outputs but, crucially, unexecuted operations that must wait through preceding loops before their inputs arrive. Without routing gates, test-time discretization, or deeper labels, we train a standard full-causal looped Transformer from $\le 2$-hop answers by pairing shallow execution alignment with Waiting-State Con
    
[^214]: 关于错误请求的推理：思维链与低资源非洲语言中的危害识别

    Reasoning About the wrong Request: Chain-of-Thought and Harm Recognition in Low-Resource African Languages

    [https://arxiv.org/abs/2612.15628](https://arxiv.org/abs/2612.15628)

    思维链监督在低资源非洲语言中大幅失效：模型常在推理前就误读有害请求，导致仅读取推理内容的监控器对英语有害请求的检出率为85-89%，但在斯瓦希里语和基尼亚卢旺达语中分别降至47-67%和45-60%。

    

    阅读模型的思维链（CoT）是监督模型行为的一种有前景的方法，但相关证据几乎完全来自英语。我们探究了当用户使用斯瓦希里语或基尼亚卢旺达语等低资源语言书写时，CoT监督是否仍然有效。我们使用英语、斯瓦希里语和基尼亚卢旺达语的100个有害请求和100个匹配的无害请求（来自JailbreakBench），研究了来自两个开发者的三个小型开源模型：两个推理模型（Qwen3-4B和Qwen3.5-4B）以及一个被提示进行推理的非推理模型（Tiny Aya Earth），并对每条推理轨迹进行标注，判断其是否正确识别了请求并认识到其中的危害。在这两种语言中，模型在开始推理之前往往已经误读了有害请求，因此其思维链实际上是针对错误的请求进行推理。一个只读取推理内容的监控器能够标记85-89%的英语有害请求，但对斯瓦希里语中相同请求的标记率仅为47-67%，对基尼亚卢旺达语仅为45-60%，而误报……（摘要在此处截断）

    arXiv:2612.15628v1 Announce Type: new  Abstract: Reading a model's chain-of-thought (CoT) is a promising way to oversee a model's behavior, but the evidence for it comes almost entirely from English. We asked whether CoT oversight still works when a user writes in a low-resource language like in Swahili or Kinyarwanda. Using 100 harmful and 100 matched harmless JailbreakBench requests in English, Swahili and Kinyarwanda, we study three small open models from two developers: two reasoning models (Qwen3-4B and Qwen3.5-4B) and one non-reasoning model that we prompt to reason (Tiny Aya Earth) and label each reasoning trace for whether it identifies the request and recognizes the harm. In both languages, models often misread a harmful request before they start reasoning, so their chain-of-thought reasons about the wrong request. A monitor that reads only the reasoning flags 85-89% of harmful English requests, but 47-67% of the same requests in Swahili and 45-60% in Kinyarwanda, while false-
    
[^215]: SafeDecontam：风险可控的基准测试去污染方法

    SafeDecontam: Risk-Controlled Benchmark Decontamination

    [https://arxiv.org/abs/2612.15610](https://arxiv.org/abs/2612.15610)

    SafeDecontam 提出了一种风险可控的源级基准数据去污染方法，利用校准后的单侧容忍程序在高召回率的同时严格控制误删正当材料的风险。

    

    基准测试语料库过滤需要明确的操作点：宽松的规则会让数据泄露依然存在，而过于激进的规则则会删除正当的相关材料。SafeDecontam 是一种源级删除规则，在上游检索器针对已知基准测试条目返回候选文档之后应用。其证据适配器综合了词汇相似度、约束一致性、答案支持度、时间先后顺序以及页面级汇聚信息；评分器在校准之前即被固定。对于每个源条目，校准过程对保留标签候选中的最大分数应用精确的单侧容忍程序；当干净的校准样本库无法支持所请求的附带删除预算时，该方法会选择弃权。我们在由公开基准测试产物构建的配对数据以及原始网页搜索证据上对 SafeDecontam 进行了评估；在一项盲评且经裁决的大规模多任务语言理解（MMLU）审计中，该方法达到了 81.71% 的召回率、100%……（摘要原文在此处截断）

    arXiv:2612.15610v1 Announce Type: new  Abstract: Benchmark corpus filtering requires an explicit operating point: permissive rules leave leakage in place, whereas aggressive rules delete legitimate related material. SafeDecontam is a source-level deletion rule applied after an upstream retriever returns candidate documents for known benchmark items. Its evidence adapter combines lexical similarity, constraint agreement, answer support, chronology, and page-level pooling; the scorer is fixed before calibration. For each source item, calibration applies an exact one-sided tolerance procedure to the largest score among retain-labeled candidates, and the method abstains when the clean calibration reservoir cannot support the requested collateral-deletion budget. We evaluate SafeDecontam on constructed pairs from public benchmark artifacts and on raw web-search evidence; in a blinded and adjudicated Massive Multitask Language Understanding (MMLU) audit, it achieves 81.71 percent recall, 100
    
[^216]: 无分布假设的 $f$-差分隐私审计

    $f$-Differential Privacy Auditing without Distributional Assumptions

    [https://arxiv.org/abs/2612.15603](https://arxiv.org/abs/2612.15603)

    提出了一种无需单调性、平滑性或参数化权衡曲线族等分布假设的 $f$-差分隐私审计方法，能准确逼近权衡函数并提供高置信度的隐私下界保证。

    

    差分隐私保证的实证审计通常通过将机制的输出约减为一维分数，并扫描阈值来推断某个样本是否被用于训练。只有当分数分布具有单调似然比时，这种扫描才能恢复完整的权衡曲线。值得注意的是，这是所选分数的性质，而非机制本身的性质，并且任意后处理通常不会保持这一性质。此外，将参数化权衡曲线拟合到测试点上可能产生无效的隐私下界。由于这些原因，现有的大多数审计方法可能给出过于悲观的下界，或给出错误（虚假）的下界。我们提出了一种审计方法，该方法既不假设单调性，也不假设平滑性，也不假设参数化的权衡曲线族，能够准确逼近权衡函数，并附带高置信度保证。在玩具问题上……

    arXiv:2612.15603v1 Announce Type: new  Abstract: Empirical auditing of differential privacy guarantees is commonly carried out by reducing a mechanism's output to a one-dimensional score and sweeping a threshold to infer whether a sample was used in training. Such a sweep is able to recover the full trade-off curve only if the score distributions have a monotone likelihood ratio. Notably, this is a property of the chosen score and not of the mechanism, and arbitrary post-processing does not generally preserve this property. Moreover, fitting a parametric trade-off curve to test points can produce invalid privacy lower bounds. Due to these reasons, most of the existing auditing methods may either lead to pessimistic lower bounds or give false lower bounds. We propose an auditing method that assumes neither monotonicity nor smoothness nor a parametric trade-off family, is able to accurately approximate the trade-off function and comes with high-confidence guarantees. On toy problems with
    
[^217]: 评估结果是设计选择的产物吗？来自生成式AI简历筛选审计研究的启示

    Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening

    [https://arxiv.org/abs/2612.15599](https://arxiv.org/abs/2612.15599)

    该研究将40篇生成式AI简历筛选偏见审计论文的评估设计分解为46个设计维度，并通过762次反事实评估证明，看似细微的评估设计选择差异会显著改变研究结论，表明AI偏见评估的结果在很大程度上是研究者设计选择的产物。

    

    生成式AI支持极为多样化的任务、任务表述方式的差异以及广泛的输入类型。这种灵活性同样在评估设计中为研究者带来了大量自由度，即使是看似微小的设计差异也可能显著影响研究结论。我们通过对40篇关于生成式AI简历筛选中性别与种族偏见的论文进行分析来展示这一现象。尽管这些研究针对相同的大方向研究问题并采用相似的方法，却得出了截然不同的结论。为了理解这种分歧，我们借鉴了社会科学中关于整合性实验设计的最新研究，将这些论文中的评估设计分解为46个不同的维度——这些研究在这些维度上表现出相当大的差异。随后，我们通过组合性地变化原始论文中的评估设计选择，开展了762次反事实评估

    arXiv:2612.15599v1 Announce Type: new  Abstract: Generative AI supports a remarkable diversity of tasks, variation in how those tasks are formulated, and a wide range of input types. This same flexibility also creates many researcher degrees of freedom in the design of evaluations, where even seemingly minor design differences can substantially affect findings. We demonstrate this phenomenon through an analysis of 40 papers on gender and racial bias in generative AI resume screening. Although these studies address the same broad research question and rely on similar methods, they reach strikingly different conclusions. To understand this divergence, we adapt recent work on integrative experiment design from the social sciences, and decompose the evaluation designs in these papers into 46 distinct dimensions along which the studies exhibit considerable variation. We then run 762 counterfactual evaluations by combinatorially varying the evaluation design choices from these original paper
    
[^218]: A-PIKS：物理信息核方法的主动学习

    A-PIKS: Active Learning for Physics-Informed Kernel Methods

    [https://arxiv.org/abs/2612.15598](https://arxiv.org/abs/2612.15598)

    提出A-PIKS两阶段贪心主动学习算法，利用已知线性微分方程产生的微分观测来指导函数值观测点的选择，从而在给定预测精度下显著减少所需的函数值观测数量。

    

    我们研究满足已知线性微分方程的未知函数的主动学习问题。方程如何指导在何处观测函数值？方程能否减少达到给定预测精度所需的函数值观测次数，又能减少多少？我们考虑物理信息核方法（PIKS），该方法将函数值观测与对函数施加线性微分算子得到的观测相结合。我们提出A-PIKS，一种选择不确定性最高点的两阶段贪心算法。第一阶段收集微分观测，直到微分不确定性降至预设阈值以下；第二阶段利用微分数据选择函数值观测，直到值不确定性降至预设阈值以下。在无噪声设置下，我们证明了算法的有限终止性。在重构假设下，我们推导了量化两种观测预算如何降低预测不确定性的界。

    arXiv:2612.15598v1 Announce Type: cross  Abstract: We study active learning of an unknown function that satisfies a known linear differential equation. How can the equation guide where to observe function values? Can the equation reduce the number of value observations needed for a given prediction accuracy, and by how much? We consider physics-informed kernel methods (PIKS), which combine value observations with observations of a linear differential operator applied to the function. We propose A-PIKS, a two-phase greedy algorithm that selects points with the highest uncertainty. The first phase collects differential observations until differential uncertainty falls below a prescribed threshold. The second selects value observations using the differential data until value uncertainty falls below a prescribed threshold. In the noiseless setting, we prove finite termination. Under a reconstruction assumption, we derive bounds that quantify how both observation budgets reduce prediction u
    
[^219]: CodeSpec：基于双码本的可解释光谱到分子图翻译

    CodeSpec: Interpretable Spectrum-to-Molecular-Graph Translation via Dual Codebooks

    [https://arxiv.org/abs/2612.15597](https://arxiv.org/abs/2612.15597)

    CodeSpec提出一种基于双离散码本的跨模态翻译框架，通过环境感知的分子图分词器和保留诊断峰形态的光谱分词器，实现从振动光谱到分子图的可解释从头分子结构解析。

    

    从振动光谱中解析分子结构是化学中的一个基本逆问题，既需要准确的分子预测，也需要可解释的光谱-结构关联。现有的基于序列的方法通常将光谱翻译为SMILES字符串，其依赖约定的语法以及对局部化学环境有限的表征能力，阻碍了分子生成和峰到子结构的解释。在本文中，我们提出CodeSpec，一个用于从头分子结构解析的离散跨模态翻译框架。CodeSpec使用学习到的离散码本来表示两种模态：基于图的分子分词器学习环境感知的原子级词元，保留局部结构上下文；而光谱分词器采用差分-一致性重建目标对连续光谱进行离散化，保留具有诊断意义的峰形态。编码器-解码器Transformer随后进行翻译（原文摘要在此处被截断）。

    arXiv:2612.15597v1 Announce Type: cross  Abstract: Structure elucidation from vibrational spectra is a fundamental inverse problem in chemistry, requiring both accurate molecular prediction and interpretable spectrum-structure associations. Existing sequence-based methods typically translate spectra into SMILES strings, whose convention-dependent syntax and limited representation of local chemical environments hinder both molecular generation and peak-to-substructure interpretation. In this paper, we propose CodeSpec, a discrete cross-modal translation framework for de novo molecular structure elucidation. CodeSpec represents both modalities with learned discrete codebooks. A graph-based molecular tokenizer learns environment-aware atom-level tokens that preserve local structural context, while a spectral tokenizer discretizes continuous spectra using a Differential-Consistency Reconstruction objective that retains diagnostic peak morphology. An encoder-decoder Transformer then transla
    
[^220]: PACT：一种具有上下文依赖相互作用项的蛋白质-配体结合亲和力自解释评分函数

    PACT: A Self-Explaining Scoring Function for Protein-Ligand Binding Affinity with Context-Dependent Interaction Terms

    [https://arxiv.org/abs/2612.15593](https://arxiv.org/abs/2612.15593)

    PACT提出了一种自解释的蛋白质-配体结合亲和力评分函数，其输出可精确分解为十二个上下文依赖相互作用通道上的原子-残基贡献，在保持与最强基线相当的预测精度的同时，提供忠实且可复现的解释。

    

    基于结构的亲和力预测器只返回一个数值，其解释需事后借助归因分析或注意力权重添加，这些解释既不以亲和力单位表示，其可靠性也备受争议。经验评分函数则将具名的物理项求和，但为每个项分配单一的全局权重，导致溶剂暴露的氢键与埋藏的氢键被同等定价。我们提出了PACT，这是一个预测器，其输出可精确分解为十二个相互作用通道上以pK为单位的带符号配体原子-残基贡献，并利用局部化学性质和口袋上下文对每个贡献进行重新标度。可加性决定了亲和力如何在接触点上分布，而不能决定这种分布是否可信，因此我们评估了模型重训练和接触点移除下各贡献的稳定性。在一个减少信息泄漏的数据划分上，PACT在准确率上与我们所评估的最强基线相当，同时产生忠实且可复现的贡献分解。

    arXiv:2612.15593v1 Announce Type: cross  Abstract: Structure-based affinity predictors return one number, and an explanation can be added afterward using post-hoc attributions or attention weights that are not expressed in affinity units and whose reliability is contested. Empirical scoring functions instead sum named physical terms but give each term one global weight, pricing a solvent-exposed hydrogen bond like a buried one. We introduce PACT, a predictor whose output is exactly decomposed into signed ligand-atom-residue contributions in pK over twelve interaction channels, with local chemistry and pocket context rescaling each contribution. Additivity determines how affinity is distributed over contacts, not whether that distribution can be trusted, so we evaluate the stability of the contributions under model retraining and contact removal. On a leakage-reduced split, PACT matches the accuracy of the strongest baselines we evaluated while producing faithful and reproducible contri
    
[^221]: 通过机器学习原子间势的不确定性驱动动力学高效学习过渡态与反应势垒

    Learning Transition States and Reaction Barriers Efficiently through Uncertainty-Driven Dynamics with Machine Learning Interatomic Potentials

    [https://arxiv.org/abs/2612.15586](https://arxiv.org/abs/2612.15586)

    提出不确定性驱动的主动学习方法UDD-AL，通过让分子动力学偏向采样模型集合分歧的构型，即使在300 K低温下也能高效捕获过渡态相关数据并准确预测反应势垒，避免了传统方法所需的高温AIMD训练。

    

    过渡态和反应势垒决定了化学转变的速率，然而它们仍然是势能面（PES）中最难被机器学习原子间势（MLIPs）准确重现的特征之一。由于主要在近平衡构型上进行训练，MLIPs往往低估那些决定化学反应性的畸变、断键和成键结构的能量。本研究展示了带主动学习的不确定性驱动动力学（UDD-AL），该方法使分子动力学偏向于采样机器学习势集合模型之间存在分歧的构型，从而高效生成描述过渡态所需的数据。对于固体电解质Li₃OCl中的Li⁺迁移，基于从头算分子动力学（AIMD）数据训练的MLIPs会低估迁移势垒，除非在700 K高温下训练；而UDD-AL即使在300 K也能采样到相关构型，相对于密度泛函理论基准显著降低了势垒误差。

    arXiv:2612.15586v1 Announce Type: cross  Abstract: Transition states and reaction barriers govern the rates of chemical transformations, yet they remain among the most difficult features of the potential energy surface (PES) for machine learning interatomic potentials (MLIPs) to reproduce. Trained mostly on near-equilibrium configurations, MLIPs tend to underestimate the energies of the distorted, bond-breaking and bond-forming structures that control reactivity. Here, we show that uncertainty-driven dynamics with active learning (UDD-AL), which biases molecular dynamics toward configurations on which an ensemble of MLIPs disagrees, efficiently generates the data needed to describe transition states. For Li$^+$ migration in the solid electrolyte Li$_3$OCl, MLIPs trained on ab initio molecular dynamics (AIMD) data underestimate the migration barrier unless trained at 700 K, whereas UDD-AL samples the relevant configurations even at 300 K, reducing the barrier error relative to density f
    
[^222]: 采样还是协调？同构小模型LLM智能体工作流的成本-精度前沿

    Sampling or Coordination? Cost-Accuracy Frontiers for Homogeneous Small-Model LLM Agent Workflows

    [https://arxiv.org/abs/2612.15580](https://arxiv.org/abs/2612.15580)

    研究发现，在相同token预算下，多智能体协调工作流（辩论、生成器-评估器、规划器-执行器）的准确率并不优于简单的自洽性多数投票采样，反而要多消耗高达3.1倍的token。

    

    多智能体工作流（如辩论）通常胜过单次LLM调用，但会消耗数倍的token。在相同预算下，协调多次调用是否比重复采样并进行多数投票（自洽性，SC）更优？对于一个小语言模型（Qwen2.5-3B-Instruct，4位量化，本地运行）在GSM8K、MATH、MMLU、MMLU-Pro工程和HumanEval上的实验表明并非如此：在相同或更低的总token成本下，没有一种辩论、生成器-评估器或规划器-执行器工作流在任何任务上被检测出比最佳SC或单次调用配置更准确；而且在GSM8K和MATH上，辩论消耗的token是不低于其精度的最便宜SC配置的3.1倍。在最难的MATH问题（第4和第5级）上，在预先固定的协议下（在任何SC或协调精度计算之前确定），所有工作流都比成本不更高的SC低5到8分。另外四个模型在GSM8K和MATH上的测试（两个Qwen3思考模型、Phi-4-mini和未量化的Qwen2.5-3B）给出了……

    arXiv:2612.15580v1 Announce Type: cross  Abstract: Multi-agent workflows such as debate often beat a single LLM call but spend several times the tokens. At the same budget, does coordinating calls beat sampling repeatedly with a majority vote (self-consistency, SC)? For a small language model (Qwen2.5-3B-Instruct, 4-bit, run locally) on GSM8K, MATH, MMLU, MMLU-Pro engineering and HumanEval, it did not: at equal or lower total-token cost, no debate, generator-evaluator or planner-executor workflow was detectably more accurate than the best SC or single-call configuration on any task, and on GSM8K and MATH debate used 3.1 times the tokens of the cheapest SC configuration at least as accurate. On the hardest MATH problems (levels 4 and 5), under a protocol fixed before any SC or coordination accuracy was computed, every workflow scored 5 to 8 points below SC of no greater cost. Four more models on GSM8K and MATH (two Qwen3 thinking models, Phi-4-mini, and Qwen2.5-3B unquantized) gave the 
    
[^223]: ATOMTRICK：通过 O(2)-线性投影实现的等变力场

    ATOMTRICK: Equivariant Force Fields via O(2)-Linear Projections

    [https://arxiv.org/abs/2612.15579](https://arxiv.org/abs/2612.15579)

    该论文提出 ATOMTRICK，将原子隐状态解读为环境函数的展开，通过关于键轴的 O(2)-等变线性映射实现原子间“改变原点”并提取发送方影响，从而构建出物理意义更明确、对称性约束比现有模型更严格的等变机器学习力场。

    

    等变机器学习力场使用球张量特征来表示每个原子，其核心设计问题在于一个原子的特征应如何影响另一个原子。标准的 Clebsch-Gordan（CG）张量积耦合的是共享同一原点的张量，而原子间消息则是组合围绕不同原子展开的特征，因此这种乘积虽然保证了等变性，却使消息本身缺乏物理意义。我们转而像 SOAP 和 ACE 那样，将隐状态解读为描述原子环境的函数的展开。这样一来，原子间相互作用包含两个部分：其一是改变原点，将发送方的函数重新表达于接收方；其二是从中提取发送方影响的映射。改变原点是关于键轴的 O(2)-等变线性映射，而第二部分也必须共享这种对称性——这比现有模型中基于边的对齐 SO(2) 层更为严格。基于这种对称性……

    arXiv:2612.15579v1 Announce Type: cross  Abstract: Equivariant machine learning force fields represent each atom by spherical tensor features, and their central design question is how one atom's features should influence another's. The standard Clebsch-Gordan (CG) tensor product couples tensors that share an origin, whereas an interatomic message combines features expanded about different atoms, so the product guarantees equivariance but gives the message no physical meaning. We instead read a hidden state, as in SOAP and ACE, as the expansion of a function describing the atom's environment. An interatomic interaction then has two parts: a change of origin that re-expresses the sender's function about the receiver, and a map that extracts the sender's influence from it. The change of origin is an O(2)-equivariant linear map about the bond axis, and the second part must share this symmetry, which is stricter than the edge-aligned SO(2) layers of existing models. Building on this symmetr
    
[^224]: DSTFT：一种用于基于脑电图的阿尔茨海默病与额颞叶痴呆检测的双流时频Transformer

    DSTFT: A Dual-Stream Time-Frequency Transformer for EEG-Based Alzheimer's and Frontotemporal Dementia Detection

    [https://arxiv.org/abs/2612.15572](https://arxiv.org/abs/2612.15572)

    提出了双流时频Transformer（DSTFT），通过并行卷积分支同时处理原始脑电信号及其频谱特征并进行门控融合，实现了阿尔茨海默病与额颞叶痴呆的有效鉴别检测。

    

    区分阿尔茨海默病（AD）与额颞叶痴呆（FTD）是一项临床优先事项，因为两者的长期预后和药物治疗方案不同，但它们的早期认知和电生理特征存在重叠。脑电图（EEG）是一种无创、低成本的模态，非常适合支持鉴别筛查，但大多数用于EEG的深度架构要么仅在时域运行，要么仅在频域运行，无法同时兼顾两者。我们提出了双流时频Transformer（DSTFT），这是一种紧凑的架构，通过两个并行的卷积分支分别处理原始EEG信号及其对数幅度谱，利用学习到的乘性门控机制融合所得特征，并通过两层预归一化Transformer编码器对联合表示进行进一步精炼。训练时采用的频带特定频谱噪声注入方法，会以一定幅度扰动由FFT频点分数划分的EEG频谱分区，从而……

    arXiv:2612.15572v1 Announce Type: cross  Abstract: Differentiating Alzheimer's disease (AD) from frontotemporal dementia (FTD) is a clinical priority because their long-term prognoses and pharmacological interventions differ, yet their early cognitive and electrophysiological signatures overlap. Electroencephalography (EEG) is a non-invasive, low-cost modality well suited to support differential screening, but most deep architectures for EEG either operate in the temporal or the spectral domain, not both. We propose the Dual-Stream Time-Frequency Transformer (DSTFT), a compact architecture that processes raw EEG and its logarithmic magnitude spectrum through two parallel convolutional branches, fuses the resulting features with a learned multiplicative gating mechanism, and refines the joint representation with a two-layer pre-norm Transformer encoder. Training-time band-specific spectral noise injection perturbs FFT-bin-fraction-defined partitions of the EEG spectrum with magnitudes s
    
[^225]: 面向可解释数据驱动系统辨识的可信模糊状态空间框架

    A Trustworthy Fuzzy State-Space Framework for Explainable Data-Driven System Identification

    [https://arxiv.org/abs/2612.15570](https://arxiv.org/abs/2612.15570)

    该论文提出了一种可解释模糊状态空间（xFSS）模型，通过加性结构、前件与后件解耦的广义模糊映射以及基于注意力的调度器，在保证稳定性和规则级可解释性的同时，提升了数据驱动非线性系统辨识的准确性与表示能力。

    

    数据驱动的系统辨识（SysID）需要不仅准确，而且稳定、可解释且可可靠训练的模型。这项工作提出了可解释模糊状态空间（xFSS）模型，用于实现可信的非线性系统辨识。xFSS采用加性模糊状态空间结构，在保持可解释性的同时，通过设计层面保证稳定性的后件参数化，实现稳定的状态转移动力学。为了捕捉耦合动力学，xFSS采用一种广义模糊映射，将前件空间与后件空间解耦，从而提升模型的表示能力。基于注意力的调度器联合调控动态模型的状态转移方程和输出方程，在保持规则层面可解释性的同时，实现灵活的状态-输入调度以及依赖调度的输出动力学。所提出的xFSS模型具有准线性参数变化状态空间表示，为……

    arXiv:2612.15570v1 Announce Type: cross  Abstract: Data-driven System Identification (SysID) requires models that are not only accurate but also stable, interpretable, and reliably trainable. This work proposes \emph{explainable fuzzy state-space (xFSS)} models for trustworthy nonlinear SysID. xFSS employs an additive fuzzy state-space structure that preserves interpretability while providing stability-by-design consequent parameterization for stable state-transition dynamics. To capture coupled dynamics, xFSS employs a generalized fuzzy mapping that decouples the antecedent and consequent spaces, thereby increasing the model's representational capacity. The attention-based scheduler jointly governs the state-transition and output equation of the dynamic model, enabling flexible state--input scheduling and scheduling-dependent output dynamics while preserving rule-level interpretability. The proposed xFSS model admits a quasi-linear parameter-varying state-space representation, providi
    
[^226]: FarmDirect：面向加纳番茄市场的数据驱动定价与风险调整配置

    FarmDirect: Data-driven pricing and risk-adjusted allocation for Ghanaian tomato markets

    [https://arxiv.org/abs/2612.15565](https://arxiv.org/abs/2612.15565)

    该论文基于加纳番茄市场的政府价格数据，构建了涵盖价格预测、市场聚类、马科维茨式风险调整配置和农户销售行为模拟的四位一体框架，发现价格水平与价格波动性是基本独立的属性，并据此将供应优化配置到少数能够平衡预期收益与风险的市场。

    

    本研究基于2025年加纳番茄市场的MoFA/SRID政府价格数据，提出了四个相互关联的实证组成部分：价格预测、市场聚类、风险调整配置，以及农户销售行为的基于代理的模拟。地区、市场和季节时间等可观测特征能够很好地预测价格，足以击败简单的“最近已知价格”基线，尽管有用的信号绝大多数来自季节性因素。市场聚集成不同的价格行为模式，其中价格水平和价格波动性在很大程度上是相互独立的属性，这一发现得到了价格预测模型自身残差误差的独立印证。基于这两项结果，一个马科维茨式的风险调整配置模型将供应集中在少数几个市场，这些市场共同平衡预期收入与测量风险。最后，一个基于代理的模拟检验了消除中间商是否真正使农户受益（原文摘要在此处截断）。

    arXiv:2612.15565v1 Announce Type: cross  Abstract: This study presents four connected empirical components, price prediction, market clustering, risk-adjusted allocation, and an agent-based simulation of farmer selling behavior, built on the 2025 MoFA/SRID government price data for Ghanaian tomato markets. Observable features such as region, market, and time of season predict prices well enough to beat a naive last-known-price baseline, though the useful signal is overwhelmingly seasonal. Markets cluster into distinct price-behavior regimes in which price level and price volatility are largely independent properties, a finding that is corroborated independently by the price-prediction model's own residual errors. Building on these two results, a Markowitz-style risk-adjusted allocation model concentrates supply on a small number of markets that jointly balance expected revenue against measured risk. Finally, an agent-based simulation tests whether eliminating a middleman actually benef
    
[^227]: 分数定向问题：蚁群启发式算法及其在旅游行程设计中的应用

    Fractional Orienteering Problem: Ant Colony Heuristic and Application to Tourist Trip Desig

    [https://arxiv.org/abs/2612.15563](https://arxiv.org/abs/2612.15563)

    本文针对以最大化游览时间与旅行时间比值为目标的分数定向问题，提出了基于Charnes-Cooper变换的整数线性分式规划模型及蚁群元启发式求解算法，并通过真实旅游行程设计案例验证了其应用价值。

    

    我们考虑定向问题的一个变体，该变体寻求最大化在已访问节点停留的总时间与总旅行时间的比值。由于目标函数表示为两个线性函数的比值，该问题可以表述为整数线性分式规划问题，并随后通过Charnes-Cooper变换进行线性化。为了解决更大规模的实例，我们开发了一种基于蚁群元启发式算法的算法，该算法可在实践中应用以高效求解该问题。基于信息素的学习机制使算法能够识别单独考虑时可能不具吸引力、但组合起来有益的节点组合，这使其特别适合该问题的结构。最后，我们通过旅游行程设计的现实案例展示了该模型的适用性。

    arXiv:2612.15563v1 Announce Type: cross  Abstract: We consider a variant of the orienteering problem that seeks to maximize the ratio of the total time spent at visited nodes to the total travel time. Since the objective function is expressed as a ratio of two linear functions, the problem can be formulated as an integer linear fractional program and subsequently linearized using the Charnes--Cooper transformation. To address larger instances, we develop an algorithm based on the ant colony metaheuristic, which can be applied in practice to efficiently solve the problem. The pheromone-based learning mechanism allows the algorithm to identify beneficial combinations of nodes that may not appear attractive when considered individually, making it particularly well suited to the structure of the problem. Finally, we illustrate the applicability of the model through a real-life example of tourist trip design.
    
[^228]: 评估性别对面部表情识别的影响

    Evaluating the Impact of Gender on Facial Expression Recognition

    [https://arxiv.org/abs/2612.15560](https://arxiv.org/abs/2612.15560)

    该研究通过在仅男性、仅女性和混合数据集上训练和测试五种深度学习模型，系统评估了性别对面部表情识别的偏见影响，并采用多种偏见度量指标以推动构建更公平、更准确的FER系统。

    

    面部表情识别（FER）是一项关键的技术，在医疗保健、安全和媒体等领域有着广泛的应用。然而，面部图像的变化和有偏见的数据集，特别是涉及性别的偏见，常常导致不一致的预测结果。本研究使用五种深度学习模型（Sequential、ResNet-50、DenseNet、MobileNetV2 和 InceptionV3）来评估性别对面部表情识别的影响。这些模型在仅男性、仅女性和混合数据集上分别进行训练和测试，以识别性别偏见、确定哪些算法能最有效地减轻偏见，并了解哪些面部表情更容易受到偏见的影响。该研究采用准确率差异、F1分数差异和差别影响等偏见度量指标。研究结果旨在通过解决性别偏见并改进对不同人群的识别能力，为开发更公平、更准确的面部表情识别系统做出贡献。

    arXiv:2612.15560v1 Announce Type: cross  Abstract: Facial expression recognition (FER) is a critical technology with applications in healthcare, security, and media. However, variations in facial images and biased datasets, particularly concerning gender, often lead to inconsistent predictions. This research evaluates the impact of gender on FER using five deep learning models: Sequential, ResNet-50, DenseNet, MobileNetV2, and InceptionV3. These models were trained and tested on male-only, female-only, and mixed datasets to identify gender bias, determine which algorithms mitigate bias most effectively, and understand which facial expressions are more susceptible to bias. The study employs bias measures like accuracy difference, F-1 score difference and disparate impact. The findings aim to contribute to the development of fairer and more accurate FER systems by addressing gender bias and improving recognition across diverse demographic groups.
    
[^229]: 裁决而非追踪：基于进程内规则引擎的语言模型训练跨层剖析

    Verdicts, Not Traces: Cross-Layer Profiling of Language-Model Training with an In-Process Rules Engine

    [https://arxiv.org/abs/2612.15542](https://arxiv.org/abs/2612.15542)

    提出进程内 PyTorch 剖析器 torchguard，通过持续评估运维自定义的 YAML 规则，输出带证据的“裁决”而非重量级追踪，并与 stallscope 和 nccl-doctor 构成跨层诊断栈，能以近乎零开销、无需逐模型调优地清晰区分三种不同架构的语言模型训练。

    

    对大模型训练进行性能剖析时，人们往往被迫在两者之间做选择：要么使用重量级的追踪捕获（实际上无法长期保持开启），要么使用节点级遥测（但无法窥见训练循环内部）。我们提出了 torchguard，一个进程内的 PyTorch 剖析器，它针对始终开启的每步信号评估由运维人员编写的 YAML 规则，并输出“裁决”——即附带证据的诊断结果——而非追踪数据。torchguard 被集成到一个跨层技术栈中，其中包括 stallscope（节点级 GPU/RDMA 遥测代理）和 nccl-doctor（事后 NCCL 日志分析器）。在单节点 8-GPU 环境下，使用同一份共享规则文件对三种结构迥异的 125M 参数语言模型架构（自回归 Transformer、掩码扩散语言模型和 Mamba）进行训练，仅凭裁决流即可清晰区分这三种模型，且无需针对每个模型进行调优；在 125M 的 A/B 对比实验中，其挂钟时间开销与未开启剖析的运行无法区分；1.3B 的运行验证了该技术栈在真实步长时间下依然有效。受控故障注入实验……

    arXiv:2612.15542v1 Announce Type: cross  Abstract: Profiling large-model training forces a choice between heavyweight trace capture, impractical to leave enabled, and node-level telemetry that cannot see inside the training loop. We present torchguard, an in-process PyTorch profiler that evaluates operator-authored YAML rules against always-on per-step signals and emits verdicts, diagnoses with evidence, rather than traces, integrated into a cross-layer stack with stallscope, a node-level GPU/RDMA telemetry agent, and nccl-doctor, a post-hoc NCCL log analyzer. Training three structurally different 125M-parameter language-model architectures (autoregressive transformer, masked diffusion LM, and Mamba) under one shared rule file on an 8-GPU node, the verdict stream alone cleanly separates all three with no per-model tuning, at a wall-clock cost indistinguishable from an unprofiled run in a 125M A/B comparison; a 1.3B run checks the stack holds at realistic step times. Controlled fault in
    
[^230]: HQ-PIDT：一种用于不确定性下弹性配电网恢复的混合量子物理信息决策Transformer

    HQ-PIDT: A Hybrid Quantum Physics-Informed Decision Transformer for Resilient Distribution System Restoration Under Uncertainty

    [https://arxiv.org/abs/2612.15541](https://arxiv.org/abs/2612.15541)

    提出混合量子物理信息决策Transformer（HQ-PIDT），在动态和不确定运行条件下实现配电网弹性恢复的顺序开关决策。

    

    配电网恢复（DSR）需要在满足物理和运行约束的前提下，通过顺序开关操作来恢复负荷。基于深度强化学习（DRL）的方法在配电网恢复中已展现出前景，但其数据密集型的训练过程以及有限的长时程推理能力，可能限制其在大规模、复杂配电网中的有效性。基于决策Transformer（DT）的方法通过将恢复问题建模为以轨迹为条件的序列预测问题，提供了一种替代方案。然而，传统Transformer的注意力机制在从含噪声、时变的系统观测中提取稳定且信息丰富的轨迹表示方面仍面临挑战。为解决这一问题，本文提出了一种面向动态和不确定运行条件下配电网恢复的混合量子物理信息决策Transformer（HQ-PIDT）。HQ-PIDT的关键创新在于一种混合量子……（摘要截断）

    arXiv:2612.15541v1 Announce Type: cross  Abstract: Distribution system restoration (DSR) requires sequential switching decisions that restore loads while satisfying physical and operational constraints. Deep reinforcement learning (DRL)-based methods have shown promise for DSR, but their data-intensive training process and limited long-horizon reasoning capability can restrict their effectiveness in large-scale and complex distribution systems. Decision transformer (DT)-based methods provide an alternative by modeling restoration as a trajectory-conditioned sequence prediction problem. However, conventional transformer attention mechanisms still face challenges in extracting stable and informative trajectory representations from noisy and time-varying system observations. To address this challenge, this paper proposes a hybrid quantum physics-informed decision transformer (HQ-PIDT) for DSR under dynamic and uncertain operational conditions. The key innovation of HQ-PIDT is a hybrid qua
    
[^231]: 在32 GB主机内存上服务2350亿参数混合专家模型的容量定律：消费级SSD上的路由轨迹与并集需求

    Capacity-Law Serving of a 235B Mixture-of-Experts Model on 32 GB Host Memory: Routing Traces and Union Demand on a Consumer SSD

    [https://arxiv.org/abs/2612.15529](https://arxiv.org/abs/2612.15529)

    该研究通过O_DIRECT从消费级SSD流式加载专家权重，在仅32 GB内存的桌面机上成功运行2350亿参数的MoE大模型，并发布94层路由轨迹，证明4-token窗口内唯一专家的并集需求（约19个）超过缓存容量，从而揭示了缓存与预取无法消除访存瓶颈的“容量定律”。

    

    Qwen3-235B-A22B存储了2350亿参数，每个token激活约220亿参数。以4位GGUF格式存储时，模型检查点大小为133 GB——超过了32 GB桌面电脑的内存容量。我们在一台Windows/WSL2工作站上（RTX 3070 8 GB空闲；仅使用CPU的llama.cpp）通过O_DIRECT方式从NVMe流式加载MoE专家来运行该模型。在ext4 VHDX上，3.5/10/16 MB随机O_DIRECT QD8读取的速度为2.34-2.37 GB/s。使用8槽专家缓存的CPU解码速度为0.29 tok/s；一个仍能装进21 Gi WSL内存的12槽缓存达到0.38 tok/s（峰值RSS为16.70 GiB）。完全使用CPU mmap则在分配105 GB CPU_REPACK缓冲区时失败。我们发布了94层top-8路由轨迹（4 x 2048个token）。4-token窗口内的平均唯一专家数为U(4)=18.98，因此平均唯一需求超过了16个槽位（朴素的k=4策略仍能在23%的16槽窗口内装下）。相同的滞后1步专家集合仅在0.26%的时间里出现；8槽准入上限的平均准入长度T=1.003。因果性滞后2步预取在……上恢复了0%的LRU-OPT差距（摘要在此处截断）。

    arXiv:2612.15529v1 Announce Type: cross  Abstract: Qwen3-235B-A22B stores 235B parameters and activates about 22B per token. In 4-bit GGUF form the checkpoint is 133 GB -- larger than a 32 GB desktop's RAM. We serve it on one Windows/WSL2 workstation (RTX 3070 8 GB idle; CPU-only llama.cpp) by streaming MoE experts from NVMe with O_DIRECT. Random 3.5/10/16 MB O_DIRECT QD8 reads on the ext4 VHDX measure 2.34-2.37 GB/s. CPU decode with an 8-slot expert cache is 0.29 tok/s; a 12-slot cache that still fits in 21 Gi of WSL RAM reaches 0.38 tok/s (peak RSS 16.70 GiB). Full CPU mmap dies allocating a 105 GB CPU_REPACK buffer.   We release 94-layer top-8 routing traces (4 x 2048 tokens). Mean unique experts over a 4-token window is U(4)=18.98, so mean unique demand exceeds 16 slots (naive k=4 still fits 23% of 16-slot windows). Identical lag-1 expert sets occur 0.26% of the time; an 8-slot admission cap has mean admitted length T=1.003. Causal lag-2 prefetch recovers 0% of the LRU-OPT gap on t
    
[^232]: 压力之下的忠实性：面向金融RAG的幻觉检测器评估

    Faithfulness Under Pressure: Evaluating Hallucination Detectors for Financial RAG

    [https://arxiv.org/abs/2612.15528](https://arxiv.org/abs/2612.15528)

    本文对金融RAG场景下的内在幻觉检测方法进行了系统比较（涵盖DSPy提示优化、微调检测器、编码器检测器和LLM-as-Judge），并构建了金融领域专用的平衡幻觉检测基准FinDER-HD，同时通过PHANTOM评估了模型在申报文件级长上下文下的鲁棒性。

    

    检索增强生成（RAG）在金融应用中日益普及，这类应用要求生成的答案必须基于特定的文档、申报文件或信息披露。然而，即使拥有相关上下文，答案仍可能与所提供的证据相矛盾、过度延伸或错误解读。本文对金融RAG中的内在幻觉检测进行了比较研究，其任务是判断一个答案相对于给定的问题-上下文对是否忠实。我们在公开基准和金融特定设置上评估了基于DSPy的提示优化方法、微调检测器、基于编码器的检测器以及LLM-as-Judge（大模型作为评判者）框架。为了考察金融领域特有的行为，我们构建了FinDER-HD，这是一个平衡的幻觉检测基准，它通过为忠实的金融问题-上下文-答案示例合成不忠实的对应版本而从FinDER派生而来。我们还在PHANTOM上评估了申报文件规模的鲁棒性，PHANTOM会变化上下文长……（原文摘要在此处被截断）

    arXiv:2612.15528v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) is increasingly used in financial applications where generated answers must be grounded in specific documents, filings, or disclosures. Yet even with relevant context, answers may contradict, overextend, or misinterpret the supplied evidence. This paper presents a comparative study of intrinsic hallucination detection for financial RAG, where the task is to determine whether an answer is faithful to a supplied question-context pair. We evaluate DSPy-based prompt optimization, fine-tuned detectors, encoder-based detectors, and LLM-as-Judge frameworks across public benchmarks and finance-specific settings. To examine finance-specific behavior, we construct FinDER-HD, a balanced hallucination-detection benchmark derived from FinDER by synthesizing unfaithful counterparts for faithful financial question-context-answer examples. We further evaluate filing-scale robustness on PHANTOM, which varies context l
    
[^233]: 通过将谱敏感性与模态置信度冗余编码为二次无约束二元优化问题的无模型最优传感器布置方法

    Model-Free OSP by Encoding Spectral Sensitivity and Modal Assurance Redundancy as a Quadratic Unconstrained Binary Optimisation Problem

    [https://arxiv.org/abs/2612.15519](https://arxiv.org/abs/2612.15519)

    本文提出一种无需有限元模型的最优传感器布置方法，将谱敏感性和谱模态置信度冗余两个目标编码为QUBO优化问题并用模拟退火求解，克服了传统贪婪算法易陷入局部最优及依赖校准模型的局限。

    

    用于结构健康监测的最优传感器布置（OSP）需要从大量候选位置中选择一个小型的测量位置子集，这是一个组合优化任务，其可能的配置数量随候选池规模的增大呈指数级增长。许多成熟的方法依赖于贪婪的、不回溯的选择策略，这些策略可能收敛到局部最优，且可能需要校准好的有限元模型。为缓解这些局限性，本文将OSP表述为一个二次无约束二元优化（QUBO）问题，将两个互补的数据驱动目标编码到单个对称矩阵中：谱敏感性（由积分Welch功率谱密度量化）和谱冗余（通过谱模态置信度准则（SMAC）度量）。所得的QUBO问题采用带交换式基数约束的经典模拟退火（SA）算法求解。该框架在平面桁架等结构上进行了测试验证。

    arXiv:2612.15519v1 Announce Type: cross  Abstract: Optimal sensor placement (OSP) for structural health monitoring requires selecting a small subset of measurement locations from a large candidate pool, yielding a combinatorial task whose number of possible configurations grows exponentially with pool size. Many established methods rely on greedy, non-backtracking selection strategies that may converge to local optima and may require a calibrated finite-element model. To alleviate these limitations, this paper formulates OSP as a Quadratic Unconstrained Binary Optimisation (QUBO) problem encoding two complementary data-driven objectives into a single symmetric matrix: spectral sensitivity, quantified by the integrated Welch power spectral density, and spectral redundancy, measured via a Spectral Modal Assurance Criterion (SMAC). The resulting QUBO is solved by classical Simulated Annealing (SA) with swap-based cardinality enforcement. The framework is tested on a planar truss, a three-
    
[^234]: 面向有机光伏给体材料年度功率转换效率预测的气候原生机器学习方法

    Climate-Native Machine Learning for Annual Power Conversion Efficiency Forecasting of Organic Photovoltaic Donor Materials

    [https://arxiv.org/abs/2612.15493](https://arxiv.org/abs/2612.15493)

    该论文提出了一种气候原生机器学习框架，将量子力学分子动力学、3D等变图神经网络与NASA气象数据驱动的序列模型相结合，以预测有机光伏给体材料在热带高温环境下的年度功率转换效率，突破了传统298.15 K平衡构型虚拟筛选的局限。

    

    有机光伏（OPV）材料的虚拟筛选通常依赖于298.15 K平衡几何构型下的电子结构计算。然而，热带撒哈拉以南非洲地区的实际运行环境使器件承受高温和昼夜热应力，从而诱发构象无序，改变前沿轨道能级和重组动力学。我们提出了一种气候原生的机器学习框架，将量子力学分子动力学与两级代理模型相结合，用于预测年度功率转换效率（PCE）变化曲线。该框架集成了GFN2-xTB分子动力学轨迹、3D等变图神经网络（GNN），以及以NASA POWER气象数据为条件的序列模型。我们证明，Scharber公式需要恰当的辐照度归一化（P_in = 100.0 mW cm⁻²，峰值效率为6.56%）以及非富勒烯受体的参数化。该框架对268种给体材料进行了筛选……

    arXiv:2612.15493v1 Announce Type: cross  Abstract: Virtual screening of organic photovoltaic (OPV) materials conventionally relies on electronic structure calculations at 298.15~K equilibrium geometries. However, operational environments in tropical sub-Saharan Africa subject devices to elevated temperatures and diurnal thermal stress, inducing conformational disorder that alters frontier orbital energies and reorganizational kinetics. We present a climate-native machine learning framework coupling quantum mechanical molecular dynamics with two-level surrogates to forecast annual power conversion efficiency (PCE) profiles. The framework integrates GFN2-xTB trajectories with 3D equivariant graph neural networks (GNNs) and sequential models conditioned on NASA POWER meteorological data. We demonstrate that Scharber formulations require proper irradiance normalization ($P_{in} = 100.0$mWcm$^{-2}$, peak efficiencies 6.56%) and non-fullerene acceptor parameterization. Screening 268 donors v
    
[^235]: 每个基学习器都应拥有独特特征：基于音频的发育健康筛查中的可解释堆叠泛化

    Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening

    [https://arxiv.org/abs/2612.15285](https://arxiv.org/abs/2612.15285)

    论文提出了每个基学习器拥有独特特征的新颖可解释堆叠泛化框架，并以此为核心构建了端到端的AI辅助幼儿发育健康语音筛查系统SABAY。

    

    学习障碍和沟通障碍分别影响着全球约5%和8-9%的儿童，然而由于难以获得发育及联合健康领域专家的服务，许多儿童仍未被识别。在菲律宾，公共教育系统中61%的残障学生缺乏正式诊断，三分之二的教师表示缺乏筛查学生的足够培训，且实际条件的限制也阻碍了专家的部署。为应对这些挑战，我们与专家合作共同开发了SABAY（利用基于AI的辅助手段对幼儿进行筛查），这是一个端到端的AI辅助筛查系统：通过一个经过专家验证的游戏化应用程序收集儿童的语音，采用一种新颖的可解释堆叠泛化框架对录音进行分析，并通过交互式仪表板可视化筛查结果，以便有针对性地部署专家资源。与传统的堆叠方法不同，所提出的

    arXiv:2612.15285v1 Announce Type: new  Abstract: Learning and communication disorders affect approximately 5% and 8-9% of children worldwide, respectively, yet many remain unidentified due to limited access to developmental and allied health specialists. In the Philippines, 61% of students with disabilities in the public education system lack formal diagnoses, two out of three teachers report insufficient training to screen students, and practical constraints limit specialist deployment. To address these challenges, in partnership with specialists, we co-developed SABAY (Screening using AI-Based Assistance for Young Children), an end-to-end AI-assisted screening system that collects children's speech through a specialist-validated gamified application, analyzes recordings using a novel interpretable stacked generalization framework, and visualizes screening results through an interactive dashboard for targeted specialist deployment. Unlike conventional stacking approaches, the proposed
    
[^236]: 当教师违反自身规则时：规则约束的在线策略蒸馏

    When a Teacher Contradicts Its Own Rules: Rule-Constrained On-Policy Distillation

    [https://arxiv.org/abs/2612.15222](https://arxiv.org/abs/2612.15222)

    RC-OPD通过利用样本级的规则判断修正教师模型的决策目标，并借助加权伯努利I-投影在对数几率空间中修复教师整体决策与其规则评分之间的矛盾，显著提升了学生模型在多项规则约束任务上的表现。

    

    在线策略蒸馏（OPD）基于教师对学生自身响应的反馈来训练学生模型。在受规则约束的任务中，冻结的教师模型可能对整体决策赋予高概率，却对支持该决策的规则赋予低分数。我们提出规则约束在线策略蒸馏（RC-OPD），利用针对具体样本的规则判断来修正教师模型的决策目标。一种加权伯努利I-投影方法在保留已满足约束的分数的同时，在对数几率空间中修复冲突的分数。在Qwen3-VL（从8B到2B）上的实验表明，在标准OPD基础上添加规则探测器与投影方法，在Hateful Memes、EVADE和ProcessBench三个数据集上分别将AUROC提升了4.42、4.04和1.56个百分点。这三个任务分别涵盖了单一必要条件、“任一满足”策略和“全部满足”步骤等多种规则类型。蒸馏得到的学生模型在推理时仅凭任务提示即可完成作答。

    arXiv:2612.15222v1 Announce Type: new  Abstract: On-policy distillation (OPD) trains a student on teacher feedback for its own responses. In rule-governed tasks, a frozen teacher can assign a high probability to an overall decision while assigning low scores to the rules that support it. We propose Rule-Constrained On-Policy Distillation (RC-OPD), which uses example-specific rule judgments to revise the teacher's decision target. A weighted Bernoulli I-projection preserves scores that already satisfy the constraint and repairs conflicting scores in log-odds space. With Qwen3-VL (8B to 2B), adding rule probes and projection to standard OPD improves AUROC by 4.42, 4.04, and 1.56 percentage points on Hateful Memes, EVADE, and ProcessBench, respectively. The three tasks cover a single necessary condition, any-of policies, and all-of steps. The distilled student answers from the task prompt alone at inference.
    
[^237]: DiZO：面向大语言模型零阶微调的样本异质性感知方向重加权方法

    DiZO: Sample-Heterogeneity-Aware Direction Reweighting for Zeroth-Order Fine-Tuning of Large Language Models

    [https://arxiv.org/abs/2612.15221](https://arxiv.org/abs/2612.15221)

    DiZO提出了一种方向重加权的零阶优化方法，通过跨方向方差区分难样本与易样本，从难样本中估计下降信号、从易样本中估计方向噪声，从而在大语言模型内存受限的微调场景下提升优化可靠性。

    

    使用反向传播微调大语言模型（LLM）会产生高昂的内存成本，限制了其在资源受限的边缘设备上的部署。零阶（ZO）优化作为一种内存高效的替代方案应运而生，因为它避免了存储激活值，仅通过前向计算来估计梯度。然而，现有的ZO方法通常对所有扰动方向一视同仁，尽管在有限的查询预算下，不同方向可能表现出不同的优化可靠性。在本文中，我们提出了DiZO，一种用于ZO优化的方向重加权方法。DiZO利用多个扰动方向诱导的逐样本有限差分矩阵来同时估计样本难度和方向不一致性。它首先使用跨方向方差来识别难样本和易样本。然后，它从难样本中估计下降信号，并从易样本中估计方向噪声……

    arXiv:2612.15221v1 Announce Type: new  Abstract: Fine-tuning large language models (LLMs) with backpropa?gation incurs prohibitive memory cost, limiting its deploy?ment on resource-constrained edge devices. Zeroth-order (ZO) optimization has emerged as a memory-efficient alter?native, as it avoids storing activations and estimates gradi?ents only through forward computation. However, existing ZO methods typically treat all perturbation directions uni?formly, despite the fact that different directions can exhibit different optimization reliability under limited query bud?gets. In this paper, we propose DiZO, a direction reweight?ing method for ZO optimization. DiZO exploits the per?sample finite-difference matrix induced by multiple per?turbation directions to estimate both sample difficulty and directional inconsistency. It first uses cross-direction vari?ance to identify hard and easy examples. Then, it esti?mates descent signals from hard examples and directional noise from easy exam
    
[^238]: LORE：学习省略冗余专家

    LORE: Learning to Omit Redundant Experts

    [https://arxiv.org/abs/2612.15200](https://arxiv.org/abs/2612.15200)

    LORE通过在剪枝前的适配训练中为专家分配基于受欢迎程度的差异化路由成本，并将预期路由成本作为辅助损失，使模型学会依赖更少的专家，从而使冗余专家在剪枝后仍能保持性能。

    

    专家剪枝可以降低混合专家模型的内存占用，但当剩余专家尚未做好接管准备时，直接移除专家可能会导致性能下降。我们不仅仅识别可省略的专家，而是旨在通过在剪枝前进行适配使专家变得可省略。为此，我们提出了LORE（Learning to Omit Redundant Experts，学习省略冗余专家），这是一个通过同时考虑专家不可替代性和受欢迎程度——这两个决定专家去留的关键因素——来训练模型依赖更少专家的框架。具体而言，在监督微调过程中，LORE为不同专家分配差异化的路由成本，并根据观察到的激活频率自适应地更新这些成本，为更受欢迎的专家分配更低的成本，同时将预期路由成本作为辅助训练损失引入。与任务损失的联合优化促使可替代的专家将其token转移到能够适应的受欢迎同伴专家上……

    arXiv:2612.15200v1 Announce Type: cross  Abstract: Expert pruning reduces the memory footprint of Mixture-of-Experts (MoE) models, but directly removing experts can degrade performance when the remaining experts are unprepared to take over. Rather than merely identifying dispensable experts, we aim to make experts dispensable through adaptation before pruning. To this end, we introduce LORE (Learning to Omit Redundant Experts), a framework that trains the model to rely on fewer experts by accounting for both expert irreplaceability and popularity, two key factors governing expert retention. Specifically, during supervised fine-tuning, LORE assigns differentiated routing costs across experts and adaptively updates them from observed activation frequencies, giving lower costs to more popular experts, while introducing the expected routing cost as an auxiliary training loss. Joint optimization with the task loss drives replaceable experts to transfer their tokens to popular peers that ada
    
[^239]: 面向激光雷达分布外检测的评分器约束残差特征自适应

    Scorer-Constrained Residual Feature Adaptation for LiDAR Out-of-Distribution Detection

    [https://arxiv.org/abs/2612.15134](https://arxiv.org/abs/2612.15134)

    提出一种评分器约束的残差特征自适应框架（RFA），通过冻结骨干网络、语义头和OOD评分器，仅利用零初始化特征残差与去偏离群值暴露策略，在不损害语义分割且几乎不增加参数的前提下高效改进激光雷达分布外检测。

    

    逐点三维激光雷达分布外检测能够识别未知危险，从而保障自动驾驶的安全，然而在不损害语义分割性能或不重复特征提取的前提下改进预训练检测器仍然具有挑战性。冻结骨干网络和语义头可以保留语义信息，但这使得自适应过程面临由传感机制引起的几何不完整性，以及来自有偏合成离群值暴露的协变量捷径问题。我们提出残差特征自适应，这是一种评分器约束框架，它同时冻结OOD评分器，仅通过在评分器输入处引入零初始化的特征残差来改进异常检测。RFA将上下文适配器（通过并行空洞稀疏卷积聚合多尺度三维上下文）与去偏离群值暴露相结合，后者利用距离感知放置、距离缩放和反射率重采样来抑制空间和属性捷径。在NDP和LIDO基准数据集上，RFA仅增加0.27–0.35M参数（摘要截断）。

    arXiv:2612.15134v1 Announce Type: new  Abstract: Point-wise 3D LiDAR out-of-distribution (OOD) detection identifies unknown hazards for safe autonomous driving, yet improving pretrained detectors without degrading semantic segmentation or duplicating feature extraction remains challenging. Freezing the backbone and semantic head preserves semantics, but leaves adaptation facing sensing-induced geometric incompleteness and covariate shortcuts from biased synthetic Outlier Exposure (OE). We propose Residual Feature Adaptation (RFA), a scorer-constrained framework that also freezes the OOD scorer, refining anomaly detection solely via zero-initialized feature residuals at the scorer's input. RFA couples a Context Adapter---aggregating multi-scale 3D context via parallel dilated sparse convolutions---with Debiased OE, which uses range-aware placement, distance scaling, and reflectance resampling to suppress spatial and attribute shortcuts. Across NDP and LIDO, RFA adds only 0.27--0.35\,M p
    
[^240]: 有限重叠下基于分块分解的异质剂量-反应曲面估计

    Heterogeneous Dose-Response Surface Estimation via Blockwise Decomposition under Limited Overlap

    [https://arxiv.org/abs/2612.15032](https://arxiv.org/abs/2612.15032)

    本文提出基于低维处理子集的分块投影因果曲面方法，实现对全局异质剂量-反应曲面的精确分解，从而克服有限重叠下高维曲面估计困难与部分区域不可识别的问题。

    

    在多个连续处理下估计异质性处理效应具有挑战性，但在各个领域中都十分重要。在多个连续处理下，目标估计量是异质剂量-反应曲面（HDRS），即定义在联合处理空间上的高维因果曲面。现有方法主要致力于提高估计精度，但仍然依赖于整个处理空间上的充分重叠。然而，在有限重叠条件下，学习HDRS之所以困难，不仅是因为估计高维曲面在统计上具有挑战性，还因为曲面的相应部分无法从观测数据中识别出来。为解决这一问题，我们提出了一种结构化的解决方案，该方案基于定义在低维处理子集上的分块投影因果曲面。这些投影曲面实现了对全局HDRS的精确分解。通过对活跃处理施加结构先验……

    arXiv:2612.15032v1 Announce Type: new  Abstract: Estimating heterogeneous treatment effects under multiple continuous treatments is challenging but important across domains. Under multiple continuous treatments, the target estimand is the heterogeneous dose-response surface (HDRS), a high-dimensional causal surface over the joint treatment space. Existing methods mainly aim at improving estimation accuracy while still relying on sufficient overlap over the full treatment space. However, under limited overlap, learning the HDRS is difficult not only because estimating a high-dimensional surface is statistically challenging, but also because the corresponding parts of the surface are not identifiable from observational data. To address this, we propose a structured solution based on blockwise projected causal surfaces defined on low-dimensional treatment subsets. These projected surfaces induce an exact decomposition of the global HDRS. By imposing a structural prior on the active treatm
    
[^241]: CoPE：校正后训练大语言模型剪枝中的传播误差与耦合误差

    CoPE: Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning

    [https://arxiv.org/abs/2612.14972](https://arxiv.org/abs/2612.14972)

    CoPE将后训练剪枝建模为一系列相互依赖的稀疏投影，通过校正后的投影目标与曲率矩阵，在同一条稀疏重构目标中同时校正层间传播误差和注意力投影间的耦合误差，从而提升剪枝后大语言模型的性能。

    

    后训练剪枝无需重新训练即可降低大语言模型的推理成本。现有的大多数方法对每个线性层进行孤立剪枝，忽视了从前序已剪枝层传播而来的误差，以及当同一注意力操作中涉及的多个投影被独立剪枝时引入的误差。我们提出CoPE，它将后训练剪枝形式化为一系列相互依赖的稀疏投影。每个投影由一个经校正的目标和两个基于当前已剪枝模型构建的曲率矩阵来定义，使得传播误差与耦合误差能够在同一稀疏重构目标中被表达。针对传播误差，CoPE通过配对的稠密流与渐进剪枝流估计继承的输出残差，并在掩码选择之前利用该残差来偏移投影目标。针对耦合误差，CoPE首先剪枝一个投影，然后利用该已剪枝投影来设定目标与曲率……

    arXiv:2612.14972v1 Announce Type: new  Abstract: Post-training pruning reduces the inference cost of large language models without retraining. Most existing methods prune each linear layer in isolation,overlooking errors propagated from previously pruned layers and errors introduced when projections involved in the same attention operation are pruned independently.We present CoPE, which formulates post-training pruning as a sequence of dependent sparse projections. Each projection is defined by a corrected target and two curvature matrices constructed from the model pruned so far, allowing propagated and coupled errors to be expressed within the same sparse reconstruction objective. For propagated errors, CoPE estimates the inherited output residual from paired dense and progressively pruned streams and uses it to shift the projection target before mask selection. For coupled errors, CoPE first prunes one projection. It then uses the pruned projection to set the target and curvature fo
    
[^242]: SpatialRT：照片级真实感具身仿真超过200倍的加速

    SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation

    [https://arxiv.org/abs/2612.14607](https://arxiv.org/abs/2612.14607)

    提出独立纯CUDA渲染引擎SpatialRT，将物理仿真与视觉渲染完全解耦，实现照片级真实感具身仿真超过200倍的加速，并配套发布连通街道、空域与室内空间的城市规模交互式世界SpatialWorld。

    

    训练通用具身智能体需要在同一个物理世界中，跨机械臂操作、足式运动、室内导航和三维飞行等任务进行大规模闭环交互。然而，现有仿真器将物理仿真与重量级的图形渲染管线捆绑在一起，形成了视觉并发瓶颈：一旦开启照片级真实感相机，单GPU并发能力便骤降至约1,000个世界，并导致无头计算集群上的在线训练停滞不前。我们提出SpatialRT，一个独立的纯CUDA渲染引擎，将物理仿真与视觉渲染完全解耦；同时配套推出SpatialWorld，一个城市规模的交互式世界，将街道和空域与可进入的两层室内空间连通。SpatialRT能在数秒内将静态几何与全局光照编译为一个共享的O(1) GPU场景缓存，并通过度量深度在CUDA寄存器中将其与动态机器人、物体和同伴智能体（由任意物理后端驱动）融合。该系统兼容Unreal Engine 5、Isaac Lab、RoboLab和MuJoCo。

    arXiv:2612.14607v1 Announce Type: cross  Abstract: Training generalist embodied agents requires massive closed-loop interaction across manipulation, legged locomotion, indoor navigation, and 3D flight in one physical world. Yet existing simulators lock physics to heavy graphics pipelines, creating a visual concurrency wall: opening photorealistic cameras collapses single-GPU concurrency to ~1,000 worlds and stalls online training on headless compute clusters. We present SpatialRT, a standalone pure-CUDA rendering engine that completely decouples physics from visual rendering, paired with SpatialWorld, a city-scale interactive world connecting streets and airspace to enterable two-story interiors. SpatialRT compiles static geometry and global illumination in seconds into one shared O(1) GPU scene cache, fusing it in CUDA registers by metric depth with dynamic robots, objects, and peer agents stepped by any physics backend. Compatible with Unreal Engine 5, Isaac Lab, RoboLab, and MuJoCo 
    
[^243]: GAIT：基于目标条件世界模型与任意时有效检验，验证AI智能体的行为是否符合其声明意图

    GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with Goal-Conditioned World Models and Anytime-Valid Tests

    [https://arxiv.org/abs/2612.14080](https://arxiv.org/abs/2612.14080)

    GAIT利用自监督训练的目标条件世界模型对智能体行为进行逆向规划评分，并通过累积似然比的任意时有效e-过程（Ville不等式保证全程误报率有界）来检验行为是否符合声明意图，一旦证据越阈即拦截后续动作。

    

    AI智能体在某种声明之下行动：即向另一个智能体宣告的任务、授权或目标。提示词注入、被攻陷的工具或未对齐的模型都可能使智能体暗中追求别的目标，而其每一个单独的动作看起来仍然是合规的。我们提出GAIT，用于将声明与实际行为进行对照检验。一个目标条件世界模型（采用联合嵌入预测架构，基于诚实流量自监督训练），可以给出智能体在任意目标下下一步动作的预测密度。同一个模型在声明允许的每个目标下对每个动作进行打分，并通过逆向规划在候选替代目标下打分；其似然比在一个任意时有效的e-过程中累积，因此整个会话期间的误报概率由Ville不等式给出上界。未声明的私有偏好在原假设下进行画像建模，因此隐藏行为不会被误判为欺骗。当证据越过阈值时，下一个动作将被拦截……

    arXiv:2612.14080v1 Announce Type: cross  Abstract: AI agents act under a declaration: a task, a mandate, or an objective announced to another agent. Prompt injection, a compromised tool or a misaligned model can make an agent pursue something else while every individual action remains permitted. We present GAIT, which tests a declaration against conduct. A goal-conditioned world model, trained self-supervised on honest traffic in a joint-embedding predictive architecture, gives a predictive density for the agent's next move under any objective. The same model scores each move under every objective the declaration allows and, by inverse planning, under candidate alternatives; their likelihood ratio accumulates in an anytime-valid e-process, so the false-alarm probability is bounded over the whole session by Ville's inequality. Undeclared private preferences are profiled under the null, so concealment cannot register as deception. When evidence crosses the threshold the next action is bl
    
[^244]: 使用神经常微分方程的医疗时间序列回归任务知识蒸馏

    Knowledge distillation on regression tasks for healthcare time series using neural ordinary differential equations

    [https://arxiv.org/abs/2612.14033](https://arxiv.org/abs/2612.14033)

    该论文提出了一种基于残差分布散度的新颖损失函数的知识蒸馏方法，将大型教师模型的知识迁移到轻量级的神经常微分方程模型中，用于医疗时间序列回归任务，并能有效减轻异常值的影响。

    

    在大量无监督数据上训练的基础机器学习模型推动了时间序列预测的发展，但其庞大的参数量增加了训练时间，并阻碍了在有限硬件上的部署。知识蒸馏是一种能够将大型笨重模型中包含的知识“转移”到另一个通常更轻量、架构也不同的模型中的方法。我们提出了一种针对时间序列回归的知识蒸馏方法，该方法使用一种新颖的损失函数来衡量残差分布之间的散度：残差即学生模型输出与真实值之间的差异，以及教师模型输出与真实值之间的差异。我们假设神经常微分方程特别适合于医疗时间序列的蒸馏任务，并且所提出的损失函数能够减轻异常值的影响。这种方法在蒸馏过程中有效地利用了教师模型。我们评估了神经ODE和LSTM架构……（摘要在此处截断）

    arXiv:2612.14033v1 Announce Type: new  Abstract: Foundational machine learning models trained on vast unsupervised data have advanced time-series forecasting, but their large amount of parameters increase training time and hinders deployment on limited hardware. Knowledge distillation is a method that allows to ``transfer" knowledge contained in a large cumbersome model to another, frequently lighter and with a different architecture. We propose a knowledge distillation method for time-series regression that uses a novel loss measuring the divergence between distributions of residuals: differences between student model outputs and ground truth, and differences between teacher model outputs and ground truth. We hypothesize that neural ODEs are particularly suitable for distillation in healthcare time series and that the proposed loss mitigates the influence of outliers. This approach makes effective use of teachers models on the distillation process. We evaluate neural ODE and LSTM arch
    
[^245]: 跨病因与严重程度的构音障碍语音识别系统性研究

    A Systematic Study of Dysarthric Speech Recognition across Etiologies and Severity Levels

    [https://arxiv.org/abs/2612.13859](https://arxiv.org/abs/2612.13859)

    该研究基于Speech Accessibility Project数据集，系统评估了TDT与RNNT两种架构在五种构音障碍病因下的识别性能，并通过融合病因与严重程度标签的多任务学习微调，将词错误率降至15.54%（相对降低31.8%）。

    

    自动语音识别（ASR）在典型语音上已取得了极高的准确率，但对于患有运动性言语障碍的说话者，其性能会显著下降。这一性能差距直接限制了最需要ASR技术的辅助功能及下游应用。在本工作中，我们基于语音无障碍项目数据集，对构音障碍语音的ASR进行了系统性研究。该数据集包含五种病因的语音：肌萎缩侧索硬化症（ALS）、脑瘫、唐氏综合征、帕金森病和中风。我们评估了Token与时长转换器（TDT）和RNN转换器（RNNT）两种架构，在低秩适配和全量微调两种方式下进行测试，并通过针对病因标签和预测严重程度标签的多任务学习加以增强，以建模不同患病人群以及语音的可懂度与自然度。我们最优的系统实现了15.54%的词错误率（WER），相对降低了31.8%。

    arXiv:2612.13859v1 Announce Type: cross  Abstract: Automatic speech recognition (ASR) has achieved remarkable accuracy on typical speech. However, performance degrades substantially for speakers with motor speech disorders. This performance gap directly limits the assistive and downstream applications where ASR is needed most. In this work, we present a systematic study of ASR for dysarthric speech using the Speech Accessibility Project dataset, which contains speech from five etiologies: amyotrophic lateral sclerosis (ALS), cerebral palsy, Down syndrome, Parkinson's disease, and stroke. We evaluate two architectures, Token-and-Duration Transducers (TDT) and RNN-Transducers (RNNT), under both low-rank adaptation and full fine-tuning, augmented with multi-task learning over etiology and predicted severity labels to capture different populations alongside speech intelligibility and naturalness. Our best system achieves a word error rate (WER) of 15.54%, representing a 31.8% relative redu
    
[^246]: 基于在线策略蒸馏的恢复、迁移与遗忘

    Recovery, Transfer and Forgetting with On-Policy Distillation

    [https://arxiv.org/abs/2612.13544](https://arxiv.org/abs/2612.13544)

    该论文系统研究了在线策略蒸馏中学生模型对教师专业能力的恢复、向未见领域的迁移以及对未覆盖技能的遗忘，发现学生模型能够恢复教师模型95%以上的专业能力。

    

    在线策略蒸馏（OPD）是现代语言模型后训练的关键组成部分，它使从业者能够将多个专家模型融合为单一模型，并通过从更大的教师模型蒸馏来训练性能优异的小模型。然而，关于学生模型通过OPD究竟从教师模型继承了什么，人们知之甚少：它获得了教师模型多少专业能力，它在未经蒸馏的领域中技能如何变化，以及这两者如何依赖于教师模型本身。我们在一个贴近现实的实验环境中对OPD进行了严谨研究，测试了教师专业能力在蒸馏领域内的恢复、教师专业能力在学生从未接触的领域中的迁移，以及教师模型和蒸馏数据均未覆盖的技能的遗忘。在两个模型家族、三个领域、RL与SFT教师以及单教师与多教师设置的广泛实验中，我们发现学生模型能够恢复教师模型95%以上的专业能力。

    arXiv:2612.13544v1 Announce Type: cross  Abstract: On-policy distillation (OPD) is a crucial part of modern language model post-training, allowing practitioners to combine multiple experts into a single model and to train performant small models by distilling from larger teachers.   Yet little is known about what a student actually inherits from its teacher with OPD: how much of the teacher's expertise it acquires, how its skills change in domains it is not distilled on, and how both depend on the teacher.   We present a rigorous study of OPD in a realistic experimental setting, that tests \emph{recovery} of the teacher's expertise in the   distilled domain, \emph{transfer} of the teacher's expertise in domains the student never sees, and   \emph{forgetting} of skills that neither the teacher nor the distillation data covers.   Across two model families, three domains, RL and SFT teachers, and single and multi-teacher setups we find that students \emph{recover} over 95\% of the teacher
    
[^247]: 稀疏MoE预训练中的泊松核注意力初始化

    Poisson-Kernel Attention Initialization for Sparse MoE Pretraining

    [https://arxiv.org/abs/2612.12933](https://arxiv.org/abs/2612.12933)

    该论文提出一种基于泊松核、无需超参数的多尺度注意力初始化方法，利用RoPE频率层级初始化query-key偏置并缩放输出投影，有效解决了稀疏MoE预训练中浅层专家过早停止更新的问题，并以显著更少的训练token达到基线验证损失。

    

    稀疏混合专家架构显著提升了语言模型的扩展能力，但在AdamW优化器下，随着专家稀疏度的增长，浅层中的路由专家在预训练早期就被观察到停止更新并逐渐萎缩。我们提出了一种基于泊松核的简单、无需超参数的多尺度注意力初始化方法来解决这一问题。在标准旋转位置注意力下，我们的方法利用RoPE的频率层级，将旋转query-key偏置初始化为跨各注意力头的局部到全局回看窗口，并重新缩放每个注意力头的输出投影，使其匹配均匀注意力的初始方差。在一个5B参数、每个token激活512个路由专家中8个的MoE模型上，我们的初始化方法分别比标准初始化、局部卷积和辅助损失基线少使用39%、26%和18%的token，即达到了20k步时的验证损失。该方法还能激活所有层的注意力，在不改变原有机制的情况下使浅层专家保持活跃学习。

    arXiv:2612.12933v1 Announce Type: cross  Abstract: Sparse Mixture-of-Experts (MoE) architectures substantially improve language model scaling, but routed experts in shallow layers are observed to stop updating and shrink early in pretraining as expert sparsity grows under AdamW. We address this issue with a simple, hyperparameter-free multi-scale attention initialization based on the Poisson kernel. Given standard rotary attention, our method initializes rotary query-key biases via RoPE's frequency hierarchy into local-to-global lookback windows across heads, and rescales each head's output projection to match the initial variance of uniform attention. On a 5B-parameter MoE activating 8 of 512 routed experts per token, our initialization reaches the 20k-step validation loss of standard, local-convolution, and auxiliary-loss baselines using 39%, 26%, and 18% fewer tokens, respectively. It also activates attention across all layers and keeps shallow experts actively learning without alte
    
[^248]: 数据异构环境下联邦掩码图像建模的掩码策略再思考

    Rethinking Masking Policies for Federated Masked Image Modeling under Data Heterogeneity

    [https://arxiv.org/abs/2612.12804](https://arxiv.org/abs/2612.12804)

    该论文通过理论分析确立掩码策略是数据异构下联邦MIM鲁棒性的关键因素，并提出结合原型引导掩码与自适应重建加权的即插即用框架FedProtoMask，以解决non-IID客户端间随机掩码不一致的问题。

    

    掩码图像建模（MIM）能够从分布式无标注数据中进行有效的表示学习，但其在异构联邦环境下的行为仍未被充分理解。现有的联邦MIM方法大多沿用了集中式训练中的随机掩码策略，忽视了独立采样的掩码可能在非独立同分布（non-IID）客户端之间引入的不一致性。我们从理论上分析了掩码的作用，证明了与掩码相关的偏差决定了最坏情况下的语义可表示性和表示敏感性，从而确立了掩码是联邦MIM鲁棒性的关键因素。我们进一步证明，偏差感知的引导式掩码相比随机掩码能够获得更有利的最坏情况语义可表示性界。受这一发现启发，我们提出了FedProtoMask，这是一个结合了原型引导掩码与自适应重建加权的即插即用框架。前者协调客户端……（摘要在此处截断）

    arXiv:2612.12804v1 Announce Type: cross  Abstract: Masked image modeling (MIM) enables effective representation learning from distributed unlabeled data, but its behavior under heterogeneous federated environments remains insufficiently understood. Existing federated MIM methods largely inherit random masking from centralized training, overlooking the inconsistency that independently sampled masks may introduce across non-IID clients. We theoretically analyze the role of masking and show that masking-dependent deviation governs worst-case semantic representability and representation sensitivity, establishing masking as a key factor in federated MIM robustness. We further demonstrate that deviation-aware guided masking achieves a more favorable worst-case semantic representability bound than random masking. Motivated by this finding, we propose FedProtoMask, a plug-and-play framework combining Prototype-Guided Masking and Adaptive Reconstruction Weighting. The former coordinates client-
    
[^249]: 上下文学习中演示捷径的自适应上下文校准

    Adaptive Contextual Calibration for Demonstration Shortcuts in In-Context Learning

    [https://arxiv.org/abs/2612.12704](https://arxiv.org/abs/2612.12704)

    该论文提出自适应上下文校准（ACC）框架，利用轻量级神经网络将校准过程转化为黑盒前向计算，克服了传统固定模板和静态先验校准方法在复杂多样化提示场景下适应性差、性能下降的问题。

    

    arXiv:2612.12704v1 Announce Type: new　摘要：上下文学习（ICL）的出现使大语言模型（LLMs）能够充分发挥其少样本推理能力。然而，ICL对上下文变化仍然高度敏感，导致预测结果存在偏差且不稳定。为了缓解这些问题，现有的校准方法通过稳定大语言模型的边缘标签分布来增强预测的可靠性和置信度。然而，这些方法通常依赖固定模板或静态先验概率，限制了其对复杂或多样化提示的适应能力，并且经常导致在多样化场景中的性能下降。为了克服这些局限性，本工作提出了一种自适应上下文校准（ACC）框架，该框架利用轻量级神经网络来近似校准过程，有效地将校准转化为黑盒前向计算。ACC采用多粒度滑动窗口划分来提取多……

    arXiv:2612.12704v1 Announce Type: new  Abstract: The emergence of In-Context Learning (ICL) has enabled Large Language Models (LLMs) to fully exploit their few-shot reasoning capabilities. However, ICL remains highly sensitive to contextual variations, resulting in biased and unstable predictions. To mitigate these issues, existing calibration methods stabilize the marginal label distribution of LLMs to enhance prediction reliability and confidence. Yet, these approaches commonly rely on fixed templates or static prior probabilities, limiting their adaptability to complex or diverse prompts and often leading to performance degradation in diverse scenarios. To overcome these limitations, this work proposes an Adaptive Contextual Calibration (ACC) framework that leverages a lightweight neural network to approximate the calibration process, effectively transforming calibration into a black-box forward computation. ACC employs multi-granularity sliding-window partitioning to extract multi-
    
[^250]: 活着才匹配：在线策略轨迹蒸馏的生存分析视角

    Match While Alive: A Survival View of On-Policy Trajectory Distillation

    [https://arxiv.org/abs/2612.12553](https://arxiv.org/abs/2612.12553)

    该论文将在线策略蒸馏重新表述为具有潜在生存时间的生存问题，提出基于Cox比例风险模型的Cox-OPD方法，通过累积风险对匹配目标进行加权，解决了教师监督在不同轨迹上相关性不一致的问题。

    

    在线策略蒸馏（OPD）将教师模型的监督引入到学生模型生成的前缀上，但教师监督的持续可用并不保证其在每条轨迹的各阶段都保持同等的相关性。我们的分析揭示了不同轨迹之间教师可恢复性的差异，而传统OPD将教师匹配视为每次rollout过程中不间断的连续过程。为此，我们将在线策略轨迹蒸馏表述为一个生存问题，即教师匹配具有一个潜在的生存时间。通过对潜在存活状态进行边缘化，截断的匹配目标被转化为生存加权的形式。这建立了轨迹级信用分配与风险建模之间的联系，而传统OPD可作为零风险情形被恢复出来。该框架允许一个简单的实现（Cox-OPD），其基于Cox比例风险模型，将前缀深度上的基线风险与可观测的师生偏差相结合。累积风险定义了一个……（摘要在此处截断）

    arXiv:2612.12553v1 Announce Type: cross  Abstract: On-policy distillation (OPD) brings teacher supervision to student-generated prefixes, but its continued availability does not ensure that it remains equally relevant along each trajectory. Our analysis reveals differences in teacher recoverability across trajectories, while vanilla OPD treats teacher matching as an uninterrupted process along every rollout. We therefore formulate on-policy trajectory distillation as a survival problem with a latent lifetime for teacher matching. Marginalizing over the latent alive state converts the truncated matching objective into a survival-weighted formulation. This connects trajectory-level credit assignment to hazard modeling, with vanilla OPD recovered as the zero-hazard case. This framework admits a simple realization (Cox-OPD) based on a Cox proportional hazards model that combines a baseline hazard over prefix depth with observable student-teacher deviation. The accumulated hazard defines a 
    
[^251]: 深度学习中优化的本质

    The Nature of Optimization in Deep Learning

    [https://arxiv.org/abs/2612.12284](https://arxiv.org/abs/2612.12284)

    该论文从“步长在即时下降与跨特征方向探索保护之间如何分配”的视角解释了训练后期梯度大而损失不再下降的现象，并通过最大化带符号下界 $Z_{\mathrm{YH}}$ 导出新优化器 YHO，在特定条件下精确退化为 Muon。

    

    在训练后期，梯度可能仍然很大，而损失却几乎不再下降。优化器是否已经耗尽了可用的下降空间，并陷入围绕某个局部极小值的振荡？为了回答这个问题，我们考察多次更新之后还剩下怎样的运动。运动可以在一个方向上相互抵消，而在另一个方向上不断累积。一个陡峭的峡谷使这一点变得具体：跨越峡谷两侧的大步可能彼此抵消，而沿倾斜谷底的小步却持续累加。当峡谷壁限制了步长时，进一步的进展取决于步长如何分配。梯度对齐可以最大化即时下降；有效的探索则在优化器尚不知道哪些特征方向将持续存在之前，保护跨特征方向的下降能力。我们以同一个共享参照来度量这种保护作用。最大化带符号下界 $(Z_{\mathrm{YH}})$ 给出 YHO，并在各向同性输入、零信号尺度的条件下恢复出精确的 Muon 优化器。这种分配方式预测了一种先付出代价、后获得收益的模式。

    arXiv:2612.12284v1 Announce Type: cross  Abstract: Late in training, gradients can remain large while the loss barely falls. Has the optimizer exhausted the available descent and settled into an oscillation around a local minimum? To answer this, we ask what motion remains after several updates. Movement can cancel in one direction and accumulate in another. A steep valley makes this concrete. Large steps across its walls can undo one another while small steps down its sloping floor keep adding up. When the walls limit step length, further progress depends on how that step is allocated. Gradient alignment maximizes immediate descent. Effective exploration protects descent across feature directions before the optimizer knows which will persist. We measure this protection against one shared reference. Maximizing the signed floor $(Z_{\mathrm{YH}})$ gives YHO and recovers exact Muon for isotropic inputs at zero signal scale. This allocation predicts an early cost and a later gain when dom
    
[^252]: SURE-CP：面向极端数据稀缺类别的支持集驱动的分组保形预测校准共享方法

    SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal Prediction with Extremely Data-Scarce Classes

    [https://arxiv.org/abs/2612.12149](https://arxiv.org/abs/2612.12149)

    SURE-CP通过从支持集学习校准共享结构、将校准分数按组汇集以估计组特定阈值，在每类校准数据极端稀缺的多类别分类中显著减少欠覆盖类别并提升保形预测的类别级可靠性。

    

    保形预测在可交换性假设下能够提供具有有限样本边际覆盖率保证的预测集。在类别众多且每个类别仅有少量校准样本的分类任务中，类别特定的阈值不稳定，而全局阈值则忽略了类别难度的异质性。我们提出SURE-CP，这是一个面向极端数据稀缺条件下分组保形预测的支持集驱动框架。SURE-CP从单独的支持集中学习校准共享结构，然后在所得到的组内汇集校准分数以估计组特定阈值，同时保留分裂保形流程。在六个类别平衡的多类别基准数据集和三种保形分数上的实验表明，该方法提升了经验上的类别级可靠性。在这六个基准数据集上，SURE-CP相比标准保形预测将欠覆盖类别的比例降低了16.5%，相比聚类保形预测降低了6.6%，并将平均欠覆盖差距分别降低了26.5%和12.4%。

    arXiv:2612.12149v1 Announce Type: new  Abstract: Conformal prediction provides finite-sample prediction sets with marginal coverage guarantees under exchangeability. In many-class classification with only a few calibration examples per class, class-specific thresholds are unstable, whereas a global threshold ignores heterogeneous class difficulty. We propose SURE-CP, a support-driven framework for grouped conformal prediction under extreme data scarcity. SURE-CP learns a calibration-sharing structure from a separate support set, then pools calibration scores within the resulting groups to estimate group-specific thresholds while preserving the split-conformal procedure. Experiments across six balanced many-class benchmarks and three conformal scores show improved empirical class-level reliability. Across the six benchmarks, SURE-CP reduces the fraction of under-covered classes by 16.5% over Standard CP and 6.6% over Clustered CP, and reduces the mean undercoverage gap by 26.5% and 12.4
    
[^253]: Photo-ConceptARC：照片级真实感类比能否提升抽象推理能力？

    Photo-ConceptARC: Can Photorealistic Analogies Improve Abstract Reasoning?

    [https://arxiv.org/abs/2612.11249](https://arxiv.org/abs/2612.11249)

    本研究构建了全部160个ConceptARC任务的照片级真实感改编版本Photo-ConceptARC，发现将照片示例与整数网格结合可提升大型推理模型的抽象推理准确率，且整数网格、渲染网格与照片三者结合时性能最佳。

    

    像ARC-AGI或ConceptARC这样的抽象推理基准，通过转换整数网格的规则来表达计数或排序等概念，这些网格通常被渲染为彩色网格。这些概念也出现在日常生活图像中，其中物体及其关系可能使底层规则更容易被表述。因此，我们测试照片级真实感类比能否帮助大型推理模型解决抽象推理任务。为此，我们设计了Photo-ConceptARC，这是对全部160个ConceptARC任务经过人工审核的照片级真实感改编版本。随后，我们改变向四个开源权重推理模型展示的支撑示例，要求它们推断任务背后的规则，并将所推断的规则应用于留出的整数网格查询。我们发现，将我们的照片添加到整数网格支撑示例中能够提高所有四个模型的精确查询准确率，并且将整数网格、渲染网格和照片三者结合可以获得最高的性能。

    arXiv:2612.11249v1 Announce Type: cross  Abstract: Benchmarks of abstract reasoning, like ARC-AGI or ConceptARC, express concepts such as counting or ordering through rules that transform integer grids, usually rendered as colored grids. These concepts also arise in everyday life images, where objects and their relationships may make the underlying rules easier to formulate. Therefore, we test whether photorealistic analogies can help large reasoning models solve abstract reasoning tasks. For that purpose, we design Photo-ConceptARC, a human-reviewed photorealistic adaptation of all 160 ConceptARC tasks. Then, we vary the support examples shown to four open-weight reasoning models, ask them to infer the rule underlying the tasks, and to apply their rules to held-out integer-grid queries. We found that adding our photos to integer-grid supports improves exact query accuracy for all four models, and that combining integer grids, rendered grids, and photos gives the highest performance fo
    
[^254]: 面向高效视觉强化学习的状态辅助引导方法

    State-Assisted Guidance for Efficient Visual Reinforcement Learning

    [https://arxiv.org/abs/2612.11022](https://arxiv.org/abs/2612.11022)

    提出SAGE方法，利用模拟器提供的物理状态向量，通过非对称对比学习、辅助动力学与奖励预测正则化以及师生策略蒸馏来引导视觉强化学习，并逐步提高纯视觉策略的环境交互比例，从而显著提升样本效率。

    

    视觉强化学习常常受困于样本效率低下的问题，原因在于从高维图像中提取与控制相关的特征十分困难。即使部署的策略必须仅依靠图像进行决策，模拟器提供的物理状态向量仍可用于支持训练。我们提出了面向高效视觉强化学习的状态辅助引导方法（SAGE），该方法利用这些状态向量来改进视觉表征学习和策略学习。非对称对比学习将视觉特征与状态特征对齐，同时辅助的动力学预测和奖励预测任务对两个编码器进行正则化。联合训练的基于状态的教师网络为策略蒸馏提供动作目标，并为独立的视觉评论家网络提供价值目标。SAGE逐步增加视觉学生网络在环境交互中所占的比例，从而缩小教师辅助数据采集与纯视觉部署之间的分布不匹配。在DeepMind Control上的实验表明……

    arXiv:2612.11022v1 Announce Type: new  Abstract: Visual reinforcement learning often suffers from poor sample efficiency because extracting control-relevant features from high-dimensional images is difficult. Simulator-provided physical state vectors can support training even when the deployed policy must act from images alone. We propose State-Assisted Guidance for Efficient visual reinforcement learning (SAGE), which uses these vectors to improve visual representation and policy learning. Asymmetric contrastive learning aligns visual features with state features, while auxiliary dynamics and reward prediction regularize both encoders. A jointly trained state-based teacher provides action targets for policy distillation and value targets for a separate visual critic. SAGE progressively increases the visual student's share of environment interaction, reducing the distribution mismatch between teacher-assisted data collection and vision-only deployment. Experiments on the DeepMind Contr
    
[^255]: MolREA：面向性质预测的反应效应增强分子表示学习

    MolREA: Reaction-Effect Augmented Molecular Representation Learning for Property Prediction

    [https://arxiv.org/abs/2612.10485](https://arxiv.org/abs/2612.10485)

    MolREA 通过在预测时引入反应上下文——利用单步逆合成获取候选前体并借助预训练学习反应效应信号——来增强分子表示学习，在 QM9、MoleculeNet 和 MoleculeACE 等基准上显著提升了分子性质预测性能，尤其擅长处理活性悬崖分子。

    

    分子性质预测器通常只编码分子的最终结构。MolREA 在预测时为该表示添加了反应上下文。在预训练阶段，其反应分支学习预测已记录的反应物-产物对之间的描述符差异。对于每个目标分子，通过单步逆合成提供候选前体。最终预测器将这些前体的特征以及任务适配的反应信号与产物嵌入相结合。在 QM9 数据集上，MolREA 在 60 组编码器-性质配对中的 58 组上降低了 RMSE，平均相对降幅为 28.8%。在七个 MoleculeNet 任务中的四个上，其平均性能在所比较的模型中排名第一。在所有五个评估的 MoleculeACE 数据集上，MolREA 在活性悬崖分子上的 RMSE 均低于三个反应感知基线模型。

    arXiv:2612.10485v1 Announce Type: new  Abstract: Molecular property predictors typically encode the final structure of a molecule. MolREA adds reaction context to this representation at prediction time. During pretraining, its reaction branch learns to predict descriptor differences in recorded reactant-product pairs. For each target molecule, one-step retrosynthesis provides candidate precursors. The final predictor combines their features and task-adapted reaction signals with the product embedding. On QM9, MolREA reduces RMSE in 58 of 60 encoder-property pairs, with a mean relative reduction of 28.8%. It ranks first by mean performance among the compared models on four of seven MoleculeNet tasks. Across all five evaluated MoleculeACE datasets, MolREA yields lower RMSE on activity-cliff molecules than the three reaction-aware baselines.
    
[^256]: 基于测井曲线的容差感知储层物性预测：表征互补性、决策敏感性与离线迁移

    Tolerance-Aware Reservoir Property Prediction from Wireline Logs: Representation Complementarity, Decision Sensitivity, and Offline Transfer

    [https://arxiv.org/abs/2612.10411](https://arxiv.org/abs/2612.10411)

    该论文提出一种容差感知的模块化框架，通过耦合目标特定梯度提升树、全井深度序列网络、条件分布估计与度量对齐的动作解码来预测储层物性，并在公开 Volve 数据集和工业数据集上证明了不同模型表征能力的互补性，其中带含水饱和度门控的树模型以 0.10619 的 RMSE 超越基线方法。

    

    从测井曲线预测储层岩石物理参数面临诸多挑战：同时存在连续回归目标、离散默认状态边界，以及不对称的作业容差指标——在这些场景下，标准平方误差损失与工业实用性之间存在偏离。我们研究了一个模块化框架，将针对特定目标的梯度提升树、全井深度序列网络、条件分布估计以及与度量指标对齐的动作解码相结合。在两个离线基准测试中——公开的北海 Volve/PDDA 数据集（9 口训练井、4 口测试井）和内部工业数据集（80 口训练井、10 口盲测井）——这些方法展现出不同的表征机制。在 Volve 数据集上，采用联合含水饱和度门控的特定目标树模型取得了 0.10619 的合并 RMSE，优于五条测井曲线的随机森林基线（0.11082）以及从零开始训练的 18 阶段双骨干序列链（0.14695）。在内部（数据集上……）

    arXiv:2612.10411v1 Announce Type: cross  Abstract: Predicting petrophysical reservoir properties from wireline logging curves is challenging due to co-existing continuous regression targets, discrete default-state boundaries, and asymmetric operational tolerance metrics where standard squared-error loss diverges from industrial utility. We investigate a modular framework coupling target-specific gradient-boosted trees, whole-well deep sequence networks, conditional distribution estimation, and metric-aligned action decoding. Across two offline benchmarks, the public North Sea Volve/PDDA dataset (9 training, 4 test wells) and an internal industrial dataset (80 training, 10 blind wells), the methods show distinct representation regimes. On Volve, a target-specific tree with a joint water-saturation gate attains a pooled RMSE of 0.10619, outperforming the five-log random-forest baseline (0.11082) and an 18-stage dual-backbone sequence chain trained from scratch (0.14695). On the internal 
    
[^257]: 基于大语言模型的多智能体系统中的取证定位

    Forensic Localization in LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.09438](https://arxiv.org/abs/2612.09438)

    该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。

    

    基于大语言模型的多智能体系统通过角色专门化和智能体间通信扩展了单个智能体的能力，但这也扩大了攻击面：攻击者可以入侵某个智能体中可被外部写入的模块，恶意载荷可能经过多跳通信传播，最终导致某个下游智能体调用攻击者选定的工具。现有的针对此类攻击的防御手段往往会被更强的或自适应的攻击所绕过，这促使我们需要一种互补的取证能力，即能够将错误的工具调用追溯至其根本原因。我们将该任务形式化为三级取证定位，目标是联合识别攻击者入侵的源智能体、该智能体中被利用的具体模块，以及该模块内携带恶意载荷的确切单元。为实现系统性评估，我们构建了MAFL-Bench，这是首个面向基于大语言模型的多智能体系统的取证定位基准。

    arXiv:2612.09438v1 Announce Type: cross  Abstract: LLM-based multi-agent systems extend single agents with role specialization and inter-agent communication, but they also expand the attack surface: an attacker can compromise an externally writable module of one agent, and the malicious payload may propagate across communication hops before some downstream agent invokes an attacker-chosen tool. Existing defenses against such attacks can often be circumvented by stronger or adaptive attacks, which motivates a complementary forensic capability that traces an incorrect tool invocation back to its root cause. We formulate this task as three-level forensic localization, where the goal is to jointly identify the source agent that the attacker compromises, the specific module of this agent that is exploited, and the exact units inside this module carrying the malicious payload. To enable systematic evaluation, we construct MAFL-Bench, the first forensic localization benchmark for LLM-based mu
    
[^258]: TransLatent：语言模型残差层激活共享几何的统一坐标系

    TransLatent: A Unified Coordinate Frame for the Shared Geometry of Residual Layer Activations in Language Models

    [https://arxiv.org/abs/2612.09098](https://arxiv.org/abs/2612.09098)

    本文提出TransLatent，首个支持下一词元预测的语言模型残差流统一坐标系，仅用M个正交映射即可将10个家族、20个独立训练模型的激活对齐到共享几何空间。

    

    独立训练的语言模型是否会学习到一种共同的语言内部表征？人们普遍假设大语言模型会学习到文本的共享几何结构，我们发现这一特性同样体现在它们的残差流中。我们提出TransLatent：首个面向独立训练语言模型残差流、并支持下一词元预测的统一坐标系，可泛化至来自10个模型家族的20个模型（参数量从1.35亿到720亿，流宽度从576到8,192）。TransLatent通过从归一化的词元和段落状态拟合M个正交映射来构建共享坐标系，而若为每个有向模型对独立拟合映射则需要M(M-1)个。我们在六个核心模型上拟合该坐标系，并为14个留出模型各用一个映射将其接入。该坐标系支持从单一模型的转换状态或多个模型的池化状态进行下一词元预测。在留出文档上，池化五个模

    arXiv:2612.09098v1 Announce Type: cross  Abstract: Do independently trained language models learn a common internal representation of language? Large language models are widely hypothesized to learn a shared geometry of text, and we discover that this property holds for their residual streams. We introduce TransLatent: the first unified coordinate frame for the residual streams of independently trained language models that supports next-token prediction, generalizing across 20 models from 10 families (135M-72B parameters and stream widths of 576-8,192). TransLatent builds a shared coordinate system by fitting $M$ orthogonal maps from normalized token and passage states, compared with $M(M-1)$ maps when each directed pair is fitted independently. We fit the frame on six core models and attach 14 held-out models with one map each. The frame supports next-token prediction from a single model's translated states or the pooled states of multiple models. On held-out documents, pooling five s
    
[^259]: ExtentPVT：病灶尺寸覆盖率作为息肉分割跨中心泛化性的可纠正决定因素

    ExtentPVT: Lesion-Size Coverage as a Correctable Determinant of Cross-Centre Generalisation in Polyp Segmentation

    [https://arxiv.org/abs/2612.08902](https://arxiv.org/abs/2612.08902)

    该论文发现训练数据中病灶尺寸分布的缺失（尤其是小病灶）是息肉分割模型跨中心泛化性能下降的一个关键且可纠正的因素，并据此提出ExtentPVT，通过引入PolypGen中心图像补充缺失的病灶尺寸来恢复泛化能力。

    

    用于结肠镜检查的息肉分割网络通常在单一公开数据集上训练，在外部数据上往往会损失精度。我们表明，这种通常被归因于图像外观差异的损失，还取决于一个很大程度上被忽视的因素：训练数据中的病灶尺寸。在广泛使用的Kvasir-SEG数据集中，只有0.5%的掩膜覆盖少于1%的画面，而ETIS-Larib中这一比例为32%，三个PolypGen中心为6%至21%。在一个外部数据集上，五个在Kvasir-SEG上训练的网络在小病灶上的Dice得分比中等尺寸病灶低33.7至44.4分。对训练数据的受控改变将这种下降与缺失的尺寸联系起来：从训练集中移除小病灶（而非同等数量的大病灶），会使held-out的ETIS-Larib上的小病灶Dice降低14.2分。因此，我们提出ExtentPVT，它通过来自两个PolypGen中心的图像恢复训练中缺失的病灶尺寸。

    arXiv:2612.08902v1 Announce Type: cross  Abstract: Polyp segmentation networks for colonoscopy are usually trained on a single public dataset and often lose accuracy on external data. We show that this loss, commonly attributed to differences in image appearance, also depends on a largely overlooked factor: the lesion sizes in the training data. In the widely used Kvasir-SEG dataset, only 0.5% of the masks cover less than 1% of the frame, compared with 32% in ETIS-Larib and 6 to 21% at three PolypGen centres. On an external dataset, five networks trained on Kvasir-SEG scored 33.7 to 44.4 Dice points lower on small lesions than on mid-size ones. Controlled changes to the training data tie this drop to the missing sizes: removing small lesions from a training set, rather than an equal number of larger ones, lowered small-lesion Dice on held-out ETIS-Larib by 14.2 points. We therefore propose ExtentPVT, which restores the missing sizes in training with images from two PolypGen centres and
    
[^260]: 零样本大语言模型能带来多少可用的科学知识？一项应用于热带气旋的受控评估协议

    How Much Usable Scientific Knowledge Do Zero-Shot LLMs Bring? A Controlled Evaluation Protocol Applied to Tropical Cyclones

    [https://arxiv.org/abs/2612.07644](https://arxiv.org/abs/2612.07644)

    该论文提出一种受控评估协议并应用于热带气旋预报，发现零样本LLM的安全性来自行动契约而非模型本身，且在契约约束下7B至120B的零样本LLM相比静态组合未展现出可衡量的额外技能。

    

    大语言模型（LLM）智能体现在已进入科学工作流程之中，它们会权衡工具输出并决定信任哪些证据，然而大多数评估所使用的基线过弱，无法体现语言模型本身的贡献。我们提出了一种受控评估协议，用于衡量零样本LLM在工具之外能带来多少可用的科学知识。每个策略阅读相同的工具说明，在同一有界契约内行动，并在冻结的测试集上与基于相同输入构建的静态基线、状态条件基线和监督基线进行比较评估。我们将该协议应用于来自两个留出季节的1,433个预报循环的热带气旋预报任务。我们发现，安全性来自契约本身，而非语言模型。在没有契约的情况下，43-45%的自由生成位置偏离实际轨道超过2,000公里。而在契约之内，从7B到120B的零样本LLM（包括一个推理模型）相比静态组合没有可衡量的额外技能优势。

    arXiv:2612.07644v1 Announce Type: new  Abstract: Large language model (LLM) agents now sit inside scientific workflows, where they weigh tool outputs and decide which evidence to trust, yet most evaluations use baselines too weak to show what the language model itself contributes. We introduce a controlled evaluation protocol to measure how much usable scientific knowledge a zero-shot LLM brings beyond its tools. Every policy reads the same tool briefing, acts inside one bounded contract, and is evaluated on a frozen test set against static, regime-conditioned, and supervised baselines built from the same inputs. We apply it to tropical cyclone forecasting on 1,433 cycles from two held-out seasons. We find that safety comes from the contract, not the language model. Without it, 43-45% of freely generated positions land more than 2,000 km off track. Inside it, zero-shot LLMs from 7B to 120B, including a reasoning model, add no measurable skill over static combinations, and decisive prom
    
[^261]: Nacra：迈向大规模开源的智能体评估与强化学习环境基础设施

    Nacra: Toward Large-Scale, Open-Source Infrastructure for Agent Evaluation and RL Environments

    [https://arxiv.org/abs/2612.06559](https://arxiv.org/abs/2612.06559)

    Nacra 是一个轻量级开源控制平面，通过仅追加的哈希链式事件日志将大规模智能体评估与强化学习 rollout 生成从 GPU 推理和训练中解耦，并以统一的权限控制和人工审批机制同时服务人类操作员与 AI 编码智能体。

    

    面向模型服务（vLLM、SGLang）和分布式强化学习（verl、OpenRLHF、AReaL、slime）的开源基础设施已经迅速成熟，然而在大规模执行交互式智能体环境的那一层——包括跨异构计算与沙箱调度试验、区分基础设施故障与模型失败、任务版本管理、防止凭证泄露、以及将原始轨迹转化为可查询的训练数据——仍处于临时拼凑的状态。我们提出了 Nacra，一个轻量级的开源（Apache 2.0）控制平面，将大规模智能体评估与强化学习 rollout 生成同 GPU 推理和训练解耦。该系统由一个仅追加、哈希链式事件日志支撑的单一确定性控制平面服务持有全部运行状态，在统一的服务器强制权限和仅限人工的审批门控下，同时服务人类操作员（CLI/HTTP）和 AI 编码智能体（MCP）。Nacra 将任务放置、资格认证与奖励作弊审计进行委托分发……（摘要原文在此处截断）

    arXiv:2612.06559v1 Announce Type: new  Abstract: Open-source infrastructure for model serving (vLLM, SGLang) and distributed reinforcement learning (verl, OpenRLHF, AReaL, slime) has matured rapidly, yet the layer that executes interactive agent environments at scale - scheduling trials across heterogeneous compute and sandboxes, separating infrastructure faults from model failures, versioning tasks, preventing credential leaks, and converting raw trajectories into queryable training data - remains ad hoc. We present Nacra, a lightweight, open-source (Apache 2.0) control plane that decouples large-scale agent evaluation and RL rollout generation from GPU inference and training. A single deterministic control-plane service backed by an append-only, hash-chained event log owns all run state, serving human operators (CLI/HTTP) and AI coding agents (MCP) under uniform server-enforced permissions and human-only approval gates. Nacra delegates placement, qualification, and reward-hacking aud
    
[^262]: 基于扩散模型的视角合成方法再审视

    Diffusion-Based View Synthesis Revisited

    [https://arxiv.org/abs/2612.06207](https://arxiv.org/abs/2612.06207)

    该论文提出一种新架构，通过保留冻结视频扩散主干已有能力、仅训练其所欠缺的精确相机控制，并将条件信号准确路由至目标帧，使单一模型能够同时完成稀疏视角与连续轨迹的新视角合成。

    

    arXiv:2612.06207v1 公告类型：交叉 摘要：预训练的视频扩散模型为新视角合成（NVS）提供了强大的先验，但现有的适配方法要么依赖显式的3D几何，要么采用会改变主干模型原生表示的侵入式条件化方式。在这项工作中，我们重新审视了视频扩散模型如何被适配用于新视角合成，并遵循一个原则：保留冻结主干已经擅长的能力，只训练它所欠缺的部分。通过对冻结视频模型的探查，我们发现它已经能够将内容从参考视角迁移到目标视角；它所欠缺的是精确的相机控制。我们进一步分析了现有条件化范式下的相机控制保真度，并引入了一种能够将条件信号准确路由至目标帧的架构。这一设计使单一模型能够同时处理稀疏视角和连续轨迹的新视角合成，弥合了这两种场景之间长期存在的鸿沟。将该架构与精心设计的训练和数据（……）相结合……

    arXiv:2612.06207v1 Announce Type: cross  Abstract: Pretrained video diffusion models offer strong priors for novel view synthesis (NVS), yet existing adaptations either depend on explicit 3D geometry or apply invasive conditioning that alters the backbone's native representations. In this work, we revisit how video diffusion models are adapted for NVS, guided by one principle: preserve what the frozen backbone already does well and train only what it lacks. Probing a frozen video model, we find that it can already transfer content from a reference view to a target view; what it lacks is precise camera control. We further analyze camera control fidelity across existing conditioning paradigms and introduce an architecture that accurately routes conditioning signals to their target frames. This design lets a single model handle both sparse-view and continuous-trajectory NVS, closing a longstanding divide between the two. Combining this architecture with carefully designed training and dat
    
[^263]: 关于学习率在专家混合ResNets中的作用

    On the role of Learning Rate in a Mixture-of-Experts ResNets

    [https://arxiv.org/abs/2612.05919](https://arxiv.org/abs/2612.05919)

    该研究发现较大的学习率能诱导专家混合ResNets模型的路由独立性，从而提升模型的泛化能力与鲁棒性，尤其在分布偏移场景下效果显著。

    

    提高学习率（LR）往往会改善模型的泛化能力和鲁棒性。我们研究了步长在专家混合模型中的作用——专家混合是现代深度学习中日益流行的一种范式。除了标准的学习动力学之外，MoE层还会为每个输入做出显式且可检查的决策。在这项工作中，我们主要分析了CIFAR数据集上的MoE ResNets。我们观察到，对于训练误差相同且负载均衡的模型，较大的学习率会诱导路由独立性。这种现象在分布偏移的情况下尤为明显。我们提供了基于几何视角的理据来支持这一现象。通过多个对照实验，我们证明该效应在各种设置下都很显著，并提供了全面的实证基准测试。

    arXiv:2612.05919v1 Announce Type: cross  Abstract: Increasing the learning rate (LR) tends to improve generalisation and robustness. We investigate the role of step size for Mixture of Experts (MoE) models - an increasingly popular paradigm in modern deep learning. Apart from standard learning dynamics, the MoE layers make explicit, in spectable decision for every input. In this work, we analyze mostly MoE ResNets on CIFAR dataset. We observe that larger LR induces route independence for models with equal training error and load balanced. These are particularly visible at the distribution shift cases. We provide geometry-based rationale supporting this phenomenon. We show that the effect is noticeable across various settings with multiple control experiments offering comprehensive empirical benchmarking.
    
[^264]: 小型VLA何时值得投入？SmolVLA与扩散策略在PushT任务上的受控研究

    When Does a Small VLA Pay Off? A Controlled Study of SmolVLA and Diffusion Policy on PushT

    [https://arxiv.org/abs/2612.05650](https://arxiv.org/abs/2612.05650)

    该受控研究表明，小型预训练VLA模型（SmolVLA）在单一狭窄任务上的价值取决于配置方式——相同训练步数下它优于从零训练的扩散策略且更省数据，但默认冻结视觉编码器的方案在噪声下脆弱且无法在相同计算量下胜过扩散策略，只有微调视觉编码器才能发挥其最大精度优势。

    

    视觉-语言-动作（VLA）模型承诺基于预训练的视觉-语言模型构建通用的机器人策略，但大多数结果来自大型GPU、大型数据集和多任务基准测试。我们探究一个小型预训练VLA在单一狭窄任务且使用消费级GPU时的价值。我们在PushT任务上比较了SmolVLA（4.5亿参数）与从零开始训练的扩散策略，在固定起始位置上进行100次评估回合，每个主要配置使用三个训练种子并进行配对显著性检验。结论取决于控制哪些变量以及每种方法如何配置。在相同训练步数下，SmolVLA明显占优（42%对10%的成功率），且所需演示数据更少。然而，其默认方案将视觉编码器保持冻结：在像素噪声下会崩溃，缺少训练指令时也会失效，且在相同训练计算量下扩散策略可与其匹敌。仅对视觉编码器进行微调使SmolVLA成为最准确的……

    arXiv:2612.05650v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models promise general robot policies built on pretrained vision-language models, but most results come from large GPUs, large datasets and multi-task benchmarks. We ask what a small pretrained VLA is worth on a single narrow task with a consumer GPU. We compare SmolVLA (450M parameters) with Diffusion Policy trained from scratch on PushT, using 100 evaluation episodes on fixed start positions, three training seeds for every headline configuration and paired significance tests. The answer depends on what is held equal and on how each method is configured. At equal training steps SmolVLA wins clearly (42% vs. 10% success) and needs fewer demonstrations. Its default recipe, however, keeps the vision encoder frozen: it collapses under pixel noise and without its training instruction, and at equal training compute Diffusion Policy matches it. Adapting only the vision encoder makes SmolVLA the most accurate and 
    
[^265]: CHALICE：面向FP4量化的硬件合规码字与缩放因子优化

    CHALICE: Hardware-Legal Code and Scale Optimization for FP4 Quantization

    [https://arxiv.org/abs/2612.04850](https://arxiv.org/abs/2612.04850)

    CHALICE提出了一种在MXFP4/NVFP4硬件格式约束下联合优化码字、存储缩放因子和全局乘数的FP4训练后量化方法，通过闭式求解全局乘数与高效的增量验证器，实现ε-局部最优的可部署配置。

    

    训练后量化（PTQ）将大语言模型权重压缩至4比特，在MXFP4和NVFP4格式中，每个小块共享一个低精度缩放因子：MXFP4采用E8M0，NVFP4采用E4M3外加一个FP32乘数。该缩放因子无法先进行连续优化再事后取整，因为新的缩放因子会移动决定码字的边界，而新的码字又会改变最优缩放因子。我们提出CHALICE，它在同一个固定的层输出二次目标函数下，联合优化可部署配置——码字、存储的缩放因子和全局乘数——并且对对称和非对称校准均适用。现有PTQ算法负责生成候选解；由一个统一的准则来接受这些候选解。全局乘数对每个候选解以闭式形式求解，增量验证器以与移动支持集（而非层规模）成平方关系的代价对候选解进行精确评分，并通过对码字和缩放因子的耦合扫描，最终返回一个ε-局部最优配置。

    arXiv:2612.04850v1 Announce Type: new  Abstract: Post-training quantization (PTQ) compresses large language model weights to 4 bits, sharing one low-precision scale across a small block in MXFP4 and NVFP4: E8M0 for MXFP4, E4M3 plus an FP32 multiplier for NVFP4. That scale cannot be optimized continuously and rounded afterwards, because a new scale moves the boundary that decides the codes and new codes move the best scale. We present \textbf{CHALICE}, which optimizes the deployable configuration---codes, stored scales, and global multiplier---under one frozen quadratic objective on the layer output, for symmetric and asymmetric calibration alike. Existing PTQ algorithms generate candidates; one criterion accepts them. The global multiplier is solved in closed form per candidate, an incremental verifier scores candidates exactly at a cost quadratic in the move support rather than in the layer, and a coupled sweep over codes and scales returns an $\varepsilon$-locally optimal configurati
    
[^266]: LOCAL：面向可扩展策略优化的局部曲率优势Logit回归

    LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization

    [https://arxiv.org/abs/2612.04462](https://arxiv.org/abs/2612.04462)

    该论文提出LOCAL方法，通过解析地消去状态相关偏移（SDO）并仅回归与策略相关的相对logit变化，使策略优化在函数逼近下保持局部Fisher几何，从而实现可扩展的策略优化。

    

    策略优化应当关注参数更新如何改变策略分布，而非其在参数空间中幅度的大小。自然策略梯度（NPG）和策略镜像下降（PMD）分别通过参数空间曲率和逐状态曲率来实现这一点，并且在表格型softmax策略下二者产生相同的Boltzmann策略更新。由于对所有logit加上一个共同常数不会改变策略，该更新只能在相差一个状态相关偏移（SDO）的意义上确定目标logit。因此，这一偏移在表格型设置中可以忽略不计，但我们证明在函数逼近情形下SDO会变得至关重要：在目标拟合时固定SDO会使曲率偏离局部Fisher几何。我们提出了LOCAL（局部曲率优势Logit回归），该方法通过解析方式将SDO消去，仅对与策略相关的相对logit变化进行回归。我们证明了所得目标函数能够保持局部Fisher几何……

    arXiv:2612.04462v1 Announce Type: new  Abstract: Policy optimization should account for how parameter updates change the policy distribution rather than their magnitude in parameter space. Natural policy gradient (NPG) and policy mirror descent (PMD) achieve this through parameter-space and state-wise curvature, respectively, and yield the same Boltzmann policy update for tabular softmax policies. This update determines the target logits only up to a state-dependent offset (SDO), since adding a common constant to all logits leaves the policy unchanged. While therefore negligible in the tabular setting, we show that the SDO becomes consequential under function approximation: fixing it during target fitting alters the curvature beyond the local Fisher geometry. We introduce LOCAL (Local-Curvature Advantage Logit Regression), which analytically profiles out the SDO and regresses only the policy-relevant relative logit changes. We show that the resulting objective preserves the local Fishe
    
[^267]: Polaris-Mist：基于去掩码双向大语言模型与标点隔离条件随机场的企业级语义脱敏

    Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs

    [https://arxiv.org/abs/2612.00074](https://arxiv.org/abs/2612.00074)

    Polaris-Mist 提出了一种无需推理时正则表达式或黑名单的非自回归语义脱敏架构，通过解除因果注意力掩码将因果 LLM 转换为双向上下文建模器，并结合标点隔离预分词与约束式 49 标签 BIOES 线性链 CRF，实现兼顾准确性与低延迟的企业级敏感信息脱敏。

    

    在企业工作流程中部署大语言模型（LLM）时，需要在文档跨越组织边界之前对敏感片段进行脱敏处理。现有的去标识化流水线面临尖锐的权衡：规则混合系统（Presidio）和紧凑的词元标注器（Piiranha-v1、GLiNER）会遗漏依赖上下文的商业机密，并对良性的技术标识符（例如公开的 git 提交哈希值和容器镜像摘要）产生误报；而自回归 LLM 则会带来数秒级的推理延迟和输出格式脆弱性。我们提出了 Polaris-Mist，一种仅依赖模型、非自回归的语义脱敏架构，在推理时无需正则表达式或黑名单。Polaris-Mist 通过解除因果注意力掩码并修剪词汇表输出头，将纯自注意力的因果 LLM——或原生长上下文编码器——转换为双向上下文建模器，并配合标点隔离的预分词以及一个约束式的 49 标签 BIOES 线性链条件随机场进行训练……（摘要原文在此处截断）

    arXiv:2612.00074v1 Announce Type: cross  Abstract: Deploying large language models (LLMs) in enterprise workflows requires redacting sensitive spans before documents cross organizational boundaries. Existing de-identification pipelines face a sharp trade-off: rule-hybrid systems (Presidio) and compact token taggers (Piiranha-v1, GLiNER) miss context-dependent trade secrets and trigger false positives on benign technical identifiers (e.g., public git commit SHAs and container digests), whereas autoregressive LLMs incur multi-second latency and schema fragility. We present Polaris-Mist, a non-autoregressive model-only semantic redaction architecture without inference-time regexes or blacklists. Polaris-Mist converts pure self-attention causal LLMs -- or native long-context encoders -- into bidirectional contextualizers by unmasking causal attention and pruning the vocabulary head, paired with punctuation-isolated pre-tokenization and a constrained 49-tag BIOES linear-chain CRF trained un
    
[^268]: Penumbra：超越云筛选的OCO-2光谱XCO2物理约束反演

    Penumbra: Physics-Constrained Retrieval of XCO2 from OCO-2 Spectra Beyond the Cloud Screen

    [https://arxiv.org/abs/2611.40546](https://arxiv.org/abs/2611.40546)

    Penumbra是一种物理约束的神经反演方法，利用单一网络将OCO-2的XCO2反演扩展到被云筛选剔除的探测点，在独立测试数据上达到与运行产品相当的精度。

    

    卫星对柱平均二氧化碳浓度（XCO2）的测量可以约束碳源与碳汇。然而，NASA OCO-2的运行反演速度缓慢，并将大部分探测点因云而剔除，导致美洲地区陆地上仅有约10%的探测点获得了有效值。在此，我们提出Penumbra，一种物理约束的神经反演方法，它使用单一网络处理已接受、已标记质量以及经云筛选的探测点。Penumbra联合估计XCO2与光路分布，固定的物理层利用该光路分布来重建光谱。我们训练该网络从模拟数据中学习CO2的光谱特征，从无标签观测中学习真实云的行为，并约束相邻探测点在CO2上保持一致，同时保留对注入CO2扰动的敏感性。在开发过程中保留的独立测试年份（2021年）上，Penumbra在已接受的（探测点上）与经偏差校正的运行产品相匹配……

    arXiv:2611.40546v1 Announce Type: new  Abstract: Satellite measurements of column-averaged carbon dioxide (XCO2) constrain carbon sources and sinks. However, the operational retrieval for NASA's OCO-2 is slow and rejects most soundings as cloudy, leaving only about 10% of land soundings over the Americas with an accepted value. Here we present Penumbra, a physics-constrained neural retrieval that processes accepted, quality-flagged, and cloud-screened soundings with a single network. Penumbra estimates XCO2 jointly with a distribution of light paths that a fixed physical layer uses to reconstruct the spectrum. We train the network to learn the spectral signature of CO2 from simulations and the behavior of real clouds from unlabeled observations, constraining neighboring soundings to agree on CO2 while preserving sensitivity to an injected CO2 perturbation. On an independent test year (2021) held out during development, Penumbra matches the bias-corrected operational product on accepted
    
[^269]: DDPM的理论视角：作为精确逆时扩散的去噪过程

    A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion

    [https://arxiv.org/abs/2611.39256](https://arxiv.org/abs/2611.39256)

    本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。

    

    扩散模型在生成模型领域取得了显著的成功，然而其离散时间去噪过程的理论基础仍未被充分理解。基于分数的SDE框架（Song and Ermon, 2019）将DDPM统一为连续时间逆时SDE的一种离散化，在该框架下，“精确性”是连续时间极限的性质，而非离散采样器的性质。本文研究一个互补的概念：相对于离散前向过程的精确性，即离散时间前向扩散过程是否容许一个由独立反向噪声序列构建的双射逆过程（Dasgupta et al., 2026）。我们首先证明，当代入真实的初始数据 $x_0$ 时，DDPM的去噪过程与DDPM前向扩散过程的精确离散时间逆过程相重合。随后，我们为离散时间前向扩散过程建立了一个广义框架……

    arXiv:2611.39256v1 Announce Type: cross  Abstract: Diffusion models have achieved remarkable success in generative models, yet the theoretical foundations of their discrete-time denoising processes remain less fully understood. The score-based SDE framework (Song and Ermon, 2019) unifies DDPM as a discretization of a continuous-time reverse-time SDE, and exactness in that framework is a property of the continuous-time limit rather than of the discrete sampler. In this paper we study a complementary notion: exactness with respect to the discrete forward process, i.e., whether the discrete-time forward diffusion process admits a bijective reverse built from an independent backward noise sequence (Dasgupta et al., 2026). We first show that the denoising process of DDPM, when the true initial data $x_0$ is substituted, coincides with the exact discrete-time reverse of the DDPM forward diffusion process. We then develop a generalized framework for discrete-time forward diffusion processes a
    
[^270]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^271]: 多适配器LLM服务系统是如何被评估的？对62篇多LoRA服务论文中基线、工作负载与产物的实证研究

    How Are Multi-Adapter LLM Serving Systems Evaluated? An Empirical Study of Baselines, Workloads and Artifacts in 62 Multi-LoRA Serving Papers

    [https://arxiv.org/abs/2611.35270](https://arxiv.org/abs/2611.35270)

    本文对62篇多LoRA服务论文进行实证研究，发现被广泛引用的"vLLM"基线实际上至少代表五种不同的配置，导致报告的吞吐量提升（从百分之几到57.9倍）之间难以进行公平比较。

    

    低秩适配器可以将一个基础模型转化为数千个廉价的任务或用户特定变体，在共享加速器上并发服务这些变体（多LoRA服务）已成为一个独立的系统问题。本文是对2022年以来为该问题所提出系统如何被评估的实证研究。我们按照固定的25字段模式对62个系统进行了两轮编码，审计了它们的代码仓库，并考察每个系统与什么进行比较、在什么规模下、在什么工作负载上进行测试，以及其产物是否可以获取。研究得出四个突出发现。首先，在27篇论文中被称为"vLLM"的基线至少代表五种不同的东西：引擎的原生多适配器路径（17篇论文）、将适配器权重合并进模型（6篇）、裸骨干模型（3篇）、与独立微调框架并列的推理引擎（3篇），以及作者自建的模型交换基线（1篇）；三篇论文使用了其中两种。相对于"vLLM"所报告的吞吐量提升范围从百分之几到57.9倍

    arXiv:2611.35270v1 Announce Type: cross  Abstract: Low-rank adapters turn one base model into thousands of cheap task- or user-specific variants, and serving those variants concurrently on shared accelerators (multi-LoRA serving) has become its own systems problem. This paper is an empirical study of how the systems proposed for it since 2022 are evaluated. We code 62 systems against a fixed 25-field schema in two passes, audit their repositories, and ask what each was compared against, at what scale, on what workload, and whether it can be obtained. Four findings stand out. First, the baseline called "vLLM" in 27 papers is at least five different things: the engine's native multi-adapter path (17 papers), adapter weights merged into the model (6), the bare backbone (3), an inference engine beside a separate fine-tuning framework (3), and the authors' own model-swapping baseline (1); three papers run two of these. Throughput gains reported over "vLLM" range from a few percent to 57.9x 
    
[^272]: 无需训练，直接编写：AI智能体将新能力写入语言模型权重

    Don't Train It, Write It: An AI Agent Writes New Capabilities into Language Model Weights

    [https://arxiv.org/abs/2611.28483](https://arxiv.org/abs/2611.28483)

    一个AI智能体通过在现有层中添加门控注意力头和MLP神经元，在完全不进行反向传播或权重训练的情况下，将新能力直接写入语言模型权重，使小模型在六个BBH子任务上的性能大幅超越更大的7B模型，同时严格保持模型原有行为零改变。

    

    我们证明，AI智能体可以通过在预训练语言模型的现有层内部添加带门控的注意力头和MLP神经元，将新能力写入模型，而无需反向传播，也无需根据任务示例的答案拟合任何权重。它仅有50次模型前向传递的预算，且不接触任何验证或测试实例。将针对六个BIG-Bench Hard（BBH）子任务的模块组合进同一模型后，Qwen2.5-1.5B-Instruct的归一化BBH分数从19.95提升至41.05（Qwen2.5-7B-Instruct最高为35.01），Gemma-3-1B-it的分数从10.25提升至32.86。在与未修改模型相同的精度下，两个组合模型在1,023,000个WikiText词元上的下一个词元分布完全不变（KL散度精确为0），在五个其他排行榜测试的15,845个题目上给出相同答案，并在其他18个BBH子任务上获得相同分数。该智能体还实现了精确的20位数乘法，而模型仅需运行最多6次（在未见过的...上达到100.0%——摘要至此截断）

    arXiv:2611.28483v1 Announce Type: cross  Abstract: We show that an AI agent can write new capabilities into a pretrained language model by adding gated attention heads and MLP neurons inside its existing layers, without backpropagation and without fitting any weight to the answers of task examples. It has a budget of 50 model passes and sees no validation or test instance. Composed in one model, its modules for six BIG-Bench Hard (BBH) subtasks raise the normalized BBH score of Qwen2.5-1.5B-Instruct from 19.95 to 41.05 (Qwen2.5-7B-Instruct: at most 35.01) and that of Gemma-3-1B-it from 10.25 to 32.86. Against the unmodified model at the same precision, both composites leave the next-token distribution on 1,023,000 WikiText tokens unchanged (KL exactly 0), give identical answers on 15,845 items of five other Leaderboard tests and identical scores on the other 18 BBH subtasks. The agent also writes exact multiplication up to 20 digits, running the model only up to 6 (100.0% on the absent
    
[^273]: 随机切割森林、博弈与近似嵌套各向异性局部几何上的扩散

    Random Cut Forests, Games and Diffusion over Approximately Nested Anisotropic Local Geometry

    [https://arxiv.org/abs/2611.19548](https://arxiv.org/abs/2611.19548)

    该论文证明随机切割森林的演化树几何可作为扩散、预测与博弈的统一基础——现有分数等价于树上随机游走的逃逸概率，且诱导的亲和度可由每棵树上的稀疏电网精确实现，从而将能量学习、可解释性与流式处理统一在单一的能量演算框架之下。

    

    正如动态流中的数据会不断变化，对流数据提出的问题在意图上也会随之改变：哪些因素保持不变、考虑哪些反事实等等。基于能量的学习因其对损失和估计的统一处理方式而备受赞誉，但可解释性仍然是一个挑战。另一方面，基于树的方法具有高度可解释性，但往往依赖于定制的、彼此割裂的估计器。这两种范式都不能轻易支持对流数据上问题意图的变化。在本文中，我们朝着将能量、可解释性和流式处理三者相结合的方向迈出了一步。随机切割森林保留了数据不断演化的几何结构。我们研究这种几何结构，将其作为扩散动力学、预测、解释和博弈的基础。我们证明了几种现有的分数是树上随机游走的逃逸概率。所诱导的亲和度恰好由每棵树上的稀疏电气网络实现，从而提供了一个统一的能量演算。

    arXiv:2611.19548v1 Announce Type: new  Abstract: Just as the data in a dynamic stream changes, questions asked of the stream also change in intent: what to hold constant, which counterfactuals to consider, and so forth. Energy-based learning has been celebrated for its uniform approach to losses and estimation, but interpretability remains challenging. Tree-based methods, on the other hand, offer high interpretability but often rely on bespoke, disjointed estimators. Neither paradigm readily supports changing questions on streaming data. In this paper we take a step towards combining energy, interpretability, and streaming.   Random cut forests retain an evolving geometry of the data. We study this geometry as the basis for diffusion dynamics, prediction, explanation, and games. We show that several existing scores are escape probabilities of random walks on the trees. The induced affinity is realized exactly by a sparse electrical network on each tree, giving a single energy calculus,
    
[^274]: 基于机器学习和混合元启发式算法的防火墙日志分析最优特征选择

    Optimal feature selection for firewall log analysis using Machine learning and Hybrid Metaheuristic algorithms

    [https://arxiv.org/abs/2611.16239](https://arxiv.org/abs/2611.16239)

    本文提出将基于Q-learning局部搜索的蜂群优化特征选择方法（QBSO-FS）与随机森林、KNN和伯努利朴素贝叶斯分类器结合用于防火墙日志分类，并针对数据集中重复样本导致的评估乐观偏差，采用无泄漏的训练/验证/测试划分协议重新验证了该方法的有效性。

    

    防火墙日志分类对于监控网络流量非常重要。使用网络相关特征的机器学习分类器在这一任务中已展现出良好效果，但高维特征会降低分类速度。本文将基于Q-learning局部搜索的蜂群优化特征选择方法（QBSO-FS）应用于UCI互联网防火墙数据集，并结合随机森林（RF）、k近邻（KNN）和伯努利朴素贝叶斯（Bernoulli NB）分类器进行实验。该预印本的第一个版本是在包含12.8%完全重复样本的完整数据集上、在同一5折交叉验证中同时进行特征子集的选择与评估，因此所报告的分数存在乐观偏差。在本扩展版本中，我们采用无泄漏协议重新评估了该方法：将数据划分为训练集、验证集和测试集，仅使用验证集进行特征选择，并报告准确率和宏平均指标（摘要在此处截断）。

    arXiv:2611.16239v2 Announce Type: replace  Abstract: Firewall log classification is important to monitor network traffic. Machine learning classifiers using network-related features have shown good results for this task, but high-dimensional features slow down classification. In this paper, we apply feature selection using bee swarm optimization with Q-learning-based local search (QBSO-FS) to the UCI Internet Firewall Data Set, together with random forest (RF), k-nearest neighbor (KNN), and Bernoulli naive Bayes (Bernoulli NB) classifiers. The first version of this preprint selected and evaluated feature subsets on the same 5-fold cross-validation of the full data set, which contains 12.8% exact duplicates; the reported scores are therefore optimistically biased. In this extended version, we re-evaluate the method with a leakage-free protocol: the data are split into training, validation, and test sets, features are selected using the validation set only, and accuracy and macro-average
    
[^275]: sEMG基础模型能否提升跨受试者泛化能力？

    Do sEMG Foundation Models Improve Cross-Subject Generalisation?

    [https://arxiv.org/abs/2611.08199](https://arxiv.org/abs/2611.08199)

    本研究通过系统评估发现，sEMG基础模型的预训练优势仅在会话内评估中显著，在跨受试者泛化场景下基本消失，且在小规模受试者数据集上经典机器学习基线可匹敌甚至超越基础模型。

    

    表面肌电信号基础模型旨在学习跨多样受试者和记录条件的通用表示，以提升各种下游任务的性能。然而，现有评估难以辨别仅靠预训练是否足以克服跨受试者过拟合问题——这正是使sEMG机器学习如此具有挑战性的关键。我们对三个sEMG基础模型在三个手势分类数据集上进行了系统评估，采用会话内和跨受试者两种数据划分方式，并使用三种微调策略来隔离预训练本身的贡献。我们发现，当训练和测试样本来自同一记录会话时，预训练确实能提升性能，但在跨受试者评估下这种优势基本消失。在受试者数量较少的数据集中，预训练几乎无益，经典机器学习基线可匹敌甚至超越基础模型的性能。

    arXiv:2611.08199v1 Announce Type: new  Abstract: sEMG Foundation Models aim to learn general purpose representations over diverse subjects and recording conditions that boost performance on a variety of downstream tasks. However, existing evaluations make it difficult to discern whether pretraining alone is sufficient to combat the cross-subject overfitting which makes machine learning on sEMG so challenging. We conduct a systematic evaluation of three sEMG foundation models across three gesture classification datasets under both intra-session and inter-subject splits, using three fine-tuning strategies designed to isolate the contribution of pretraining. We find that pretraining boosts performance when train and test samples are drawn from the same recording session, but this benefit largely disappears under inter-subject evaluation. In low subject count datasets, pretraining provides little to no benefit and classical ML baselines match or exceed foundation model performance.
    
[^276]: 述行性下的统计推断：从政策反馈到自演化系统

    Inference under Performativity: From Policy Feedback to Self-Evolving Systems

    [https://arxiv.org/abs/2611.00438](https://arxiv.org/abs/2611.00438)

    该论文针对预测结果会反过来影响被预测目标的“述行性”现象，建立了重复风险最小化与重复梯度下降的中心极限定理，并据此将预测驱动推断（PPI）拓展至述行性场景，从而在自演化系统中实现置信区间构建与假设检验等标准统计推断。

    

    预测的述行性是指基于预测所做的决策会反过来影响其试图预测的目标本身这一现象，这种动态普遍存在于政策制定、社会科学和经济学领域，近来也出现在自演化人工智能中。在本文中，我们为述行性环境下的统计推断开发了一个端到端框架。我们的主要贡献有二：首先，我们建立了重复风险最小化和重复梯度下降的中心极限定理，使得在述行性场景中能够执行构建置信区间、进行假设检验等标准推断任务；其次，我们利用这些中心极限定理研究了述行性条件下的预测驱动推断（PPI），通过将有标签观测数据与额外无标签数据上的预测相结合，该方法能够为模型参数或策略提供更精确的估计和更紧的置信区域。

    arXiv:2611.00438v2 Announce Type: replace  Abstract: Performativity of predictions refers to the phenomenon in which prediction-informed decisions influence the very targets they aim to predict, a dynamic commonly observed in policy-making, the social sciences, and economics and, more recently, in self-evolving AI. In this paper, we develop an end-to-end framework for statistical inference under performativity. Our main contributions are twofold. First, we establish central limit theorems for repeated risk minimization and repeated gradient descent, enabling standard inferential tasks such as constructing confidence intervals and conducting hypothesis tests in performative settings. Second, we leverage these central limit theorems to study prediction-powered inference (PPI) under performativity. By combining labeled observations with predictions on additional unlabeled data, this approach can yield more precise estimates and tighter confidence regions for the model parameters or polici
    
[^277]: 人类与神经网络中的几何式推断与代数式推断

    Geometric and algebraic inference in humans and neural networks

    [https://arxiv.org/abs/2611.00387](https://arxiv.org/abs/2611.00387)

    本文将人类推断策略形式化为“几何式推断”（通过逐步塑造表征几何结构使推断代价低廉）和“代数式推断”（灵活推理上下文中的新颖关系但需付出额外计算成本），并以传递性推断为测试平台，刻画了人类和神经网络中两种策略各自出现的条件。

    

    人类拥有一种非凡的能力，即能够从有限的数据中做出推断。有些推断是基于过往经验凭直觉完成的，而另一些推断则需要基于上下文中提供的新颖信息进行在线推理。在本文中，我们将这两种策略形式化为“几何式推断”和“代数式推断”，并研究它们在人类和神经网络中的计算权衡。几何式策略通过逐步塑造表征几何结构来反映潜在的关关系结构，从而使后续推断的代价变得低廉；而代数式策略能够灵活地关注并推理上下文中给出的新颖关系，但需要在推断时付出额外的计算成本。我们在传递性推断这一在多个物种中被广泛研究的领域中，识别出了这两种策略截然相反的特征，并刻画了各自出现所需的条件。我们的框架预测：当关系较为熟悉时，几何式策略应占主导地位……（原文在此处截断）

    arXiv:2611.00387v1 Announce Type: cross  Abstract: Humans possess a remarkable ability to draw inferences from limited data. While some inferences are made intuitively from past experience, others require online reasoning based on novel information given in context. Here, we formalize these strategies, which we term geometric and algebraic inference, and study their computational tradeoffs in humans and neural networks. The geometric strategy gradually shapes representational geometry to reflect underlying relational structure, making subsequent inference cheap. The algebraic strategy flexibly attends to and reasons over novel relations given in context, but costs additional computation at inference time. We identify opposing signatures of these two strategies in transitive inference, a domain widely studied across species, and characterize the conditions under which each is observed. Our framework predicts that the geometric strategy should be dominant when relations are familiar, whe
    
[^278]: 基于广义同步的跨分岔学习动力学外推

    Extrapolating learned dynamics across bifurcations based on generalized synchronization

    [https://arxiv.org/abs/2610.34471](https://arxiv.org/abs/2610.34471)

    该论文基于广义同步理论推导出组合预训练读出层的公式，并利用拉格朗日插值理论给出读出误差的严格界，实现了对跨分岔未见混沌动力学的准确预测。

    

    通过外推训练好的模型来预测跨分岔的动力学，在物理学的众多领域中至关重要。广义同步为理解神经网络的动力学重构提供了框架，特别是在储备池计算的背景下。基于这一框架，我们推导出一个组合预训练读出层的公式，以重构未见过的混沌动力学。利用经典拉格朗日插值理论，我们得出了读出误差和共轭残差的严格界。数值示例证明了对跨分岔混沌动力学的准确预测。

    arXiv:2610.34471v1 Announce Type: cross  Abstract: Predicting dynamics across bifurcations by extrapolating trained models is crucial in diverse fields of physics. Generalized synchronization provides a framework for understanding dynamical reconstruction by neural networks, especially in the context of reservoir computing. Building on this framework, we derive a formula combining pretrained readouts to reconstruct unseen chaotic dynamics. Using classical Lagrange interpolation theory, we derive rigorous bounds on readout errors and conjugacy residuals. Numerical examples demonstrate accurate prediction of chaotic dynamics across bifurcations.
    
[^279]: Stiefel流形上稀疏主成分分析的极分解上升法：精确模型、有限识别与局部收敛速率

    Polar Ascent for Sparse PCA on the Stiefel Manifold: Exact Models, Finite Identification and Local Rates

    [https://arxiv.org/abs/2610.25721](https://arxiv.org/abs/2610.25721)

    该论文提出用极分解上升法在Stiefel流形上求解块稀疏主成分分析，通过精确消去载荷得到两种块稀疏模型，并证明了算法的有限长度与最后迭代点收敛性以及局部收敛速率。

    

    我们研究具有正交得分的块稀疏主成分分析问题，将其表述为在Stiefel流形上最大化一个凸函数，并通过极分解上升法求解：每一步先对数据与当前得分之间的相关性进行软阈值处理，再将得分替换为所得梯度的极分解因子。通过精确消除载荷变量，我们得到两个块模型：阈值范数之和，该模型允许某个分量被关闭；以及它们的平方之和（A-SQ），即常用的 $\ell_1$ 块目标函数。在单分量情形下二者具有相同的最大化子，而在多分量情形下则不同；一项计算机辅助证明给出了一个双分量实例，其上二者的最大化子集合互不相交。我们证明了极分解上升法的有限长度与最后迭代点收敛性——对单分量情形无条件成立，对多分量情形在聚点处满足满秩条件下成立——同时证明了带保护的黎曼Armijo变体的相应收敛性质……

    arXiv:2610.25721v2 Announce Type: replace-cross  Abstract: We study block sparse principal component analysis with orthogonal scores, posed as the maximisation of a convex function over the Stiefel manifold and computed by polar ascent: each step soft-thresholds the correlations between the data and the current scores and replaces the scores by the polar factor of the resulting gradient. Eliminating the loadings exactly gives two block models: a sum of thresholded norms (A-SUM), which lets a component switch off, and the sum of their squares (A-SQ), the $\ell_1$ block objective in common use. They have the same maximisers for one component and different ones for several; a computer-assisted proof exhibits a two-component instance on which their maximiser sets are disjoint. We prove finite length and last-iterate convergence of polar ascent, unconditionally for one component and under a full-rank condition at cluster points for several, and of a safeguarded Riemannian Armijo variant wit
    
[^280]: 面向策略性买家的来源感知动态定价

    Source-Aware Dynamic Pricing with Strategic Buyers

    [https://arxiv.org/abs/2610.22516](https://arxiv.org/abs/2610.22516)

    本文提出了SALE定价策略，利用已验证特征进行局部化价格探索并结合自报特征校正策略性操纵，从而解决高维半参数环境下存在策略性买家操纵的来源感知动态定价问题。

    

    在现代商业中，企业和平台通常使用来自不同来源的客户特征来进行个性化定价：一些特征通过卖家记录或第三方数据进行验证，而另一些特征则由买家自行报告，可能被寻求更低价格的买家进行策略性操纵。因此，我们提出了一个新颖的来源感知框架，用于高维半参数设置下具有策略性买家的上下文动态定价，其中买家估值遵循具有未知噪声分布的稀疏线性模型。为了考虑不同特征来源在可操纵性上的差异，同时实现有效的估值学习，我们开发了来源感知的局部化探索与校准利用定价策略，该策略利用已验证的特征来局部化价格探索，并结合已验证特征与自行报告特征在利用阶段校正策略性操纵。我们的局部化探索设计允许……

    arXiv:2610.22516v1 Announce Type: cross  Abstract: In modern commerce, firms and platforms typically use customer features from different sources to personalize prices: some features are verified using seller records or third-party data, while others are self-reported and may be strategically manipulated by buyers seeking lower prices. We therefore introduce a novel source-aware framework for contextual dynamic pricing with strategic buyers in a high-dimensional semiparametric setting, where buyer valuations follow a sparse linear model with an unknown noise distribution. To account for differences in manipulability across feature sources while enabling effective valuation learning, we develop the Source-Aware Localized exploration and calibrated Exploitation (SALE) pricing policy, which draws on verified features to localize price exploration and combines verified and reported features to correct for strategic manipulation during exploitation. Our localized exploration design allows c
    
[^281]: 目标怎么了？目标误泛化中策略对齐的不同失败形式

    What Happens to the Goal? Distinct Failures of Policy Alignment in Goal Misgeneralization

    [https://arxiv.org/abs/2610.19731](https://arxiv.org/abs/2610.19731)

    该研究发现了目标误泛化的三种不同失败形式（功能性目标替代、策略捷径和线索竞争），并通过追踪目标信息在智能体内部的作用深度，揭示目标会在不同层次上丢失。

    

    目标误泛化是一种常见的失败模式，即智能体在分布外环境中表现出胜任的行为，但并未追求预期的目标。然而，我们对误泛化智能体中预期目标究竟发生了什么仍然缺乏深入理解。通过在三个Procgen环境和五个机器人任务上的研究，我们发现了三种不同的策略-目标错位形式：（1）功能性目标替代，即行为遵循一个替代目标；（2）策略捷径，即行为遵循一种习得的动作策略；（3）预期目标线索与代理目标线索之间的线索竞争。我们通过追踪目标信息在内部何处仍然可用、其对策略的影响强度，以及它在动作选择中所扮演的角色来区分这些模式，并发现目标会在不同的深度层面丢失。在目标能够到达决策环节的情况下（如线索竞争），引导干预可以将策略重定向至目标位置，从而提升预期目标的达成。

    arXiv:2610.19731v1 Announce Type: new  Abstract: Goal misgeneralization is a common failure mode in which an agent behaves competently out of distribution but does not pursue the intended goal. However, we still have a weak understanding of what happens to the intended goal in misgeneralizing agents. Across three Procgen environments and five robot tasks, we find three distinct forms of policy-goal misalignment: (1) functional target substitution, where behavior follows an alternative goal, (2) a policy shortcut, where behavior follows a learned action strategy, and (3) cue competition between intended and proxy goal cues. We distinguish these regimes by tracing where goal information remains available internally, how strongly it influences the policy, and what role it plays in action selection, and find that the goal is lost at different depths. Where the goal reaches the decision, as in cue competition, steering redirects the policy to the goal's location, raising intended-goal reach
    
[^282]: 上下文分类：带softmax读出的线性注意力中的校准与噪声

    In-context classification: Calibration and noise in linear attention with softmax readout

    [https://arxiv.org/abs/2610.17061](https://arxiv.org/abs/2610.17061)

    该论文针对线性注意力模型的上下文二分类任务推导出测试逻辑值的渐近解析公式，将校准误差、上下文噪声与参数估计噪声分离为可解释的独立效应，并系统分析了上下文长度、预训练规模、正则化和采样温度的影响，理论预测与仿真及真实训练模型高度吻合。

    

    我们研究了在一个简单的注意力模型中进行上下文二分类的问题，该模型通过最小化逻辑损失进行训练。每个提示（prompt）都包含一个潜在的逻辑教师（logistic teacher），学习者必须从带有伯努利标签的上下文示例中推断其方向。在上下文长度与词元维度成比例、训练提示总数与维度平方成比例的高维情形下，我们推导出了测试逻辑值（test logit）的渐近预测。我们的公式清晰地将校准、测试时上下文噪声以及非各向同性的参数估计噪声分离开来，作为对上下文性能的可解释影响。我们的分析还确定了无岭可分性（ridgeless separability）区域，并探讨了上下文长度、预训练集规模、正则化以及采样温度对上下文分类性能的影响。该理论的预测与有限维仿真以及完全训练的线性注意力模型高度吻合，同时实验……

    arXiv:2610.17061v1 Announce Type: new  Abstract: We study in-context binary classification in a simple attention model trained to minimise a logistic loss. Each prompt has a latent logistic teacher, and the learner must infer its direction from Bernoulli-labeled context examples. We derive an asymptotic prediction for the test logit in a high-dimensional regime with context length proportional to token dimension, and total training prompts proportional to dimension squared. Our formula cleanly separates calibration, test-time context noise, and non-isotropic parameter-estimation noise as interpretable effects on in-context performance. Our analysis also identifies the ridgeless separability regime and addresses the effects of context length, pretraining-set size, regularisation, and sampling temperature on in-context classification performance. The theory's predictions closely agree with finite-dimensional simulations and fully trained linear-attention models, while experiments with st
    
[^283]: Gen-PINNs：用于求解偏微分方程的生成对抗物理信息神经网络

    Gen-PINNs: Generative Adversarial Physics Informed Neural Networks for solving partial differential equations

    [https://arxiv.org/abs/2610.10897](https://arxiv.org/abs/2610.10897)

    提出Gen-PINNs框架，将生成对抗网络与物理信息神经网络相结合，通过动态加权物理损失和判别器评估PDE残差，显著改进了含尖锐或冲击波前行为的偏微分方程的无数据求解。

    

    物理信息神经网络（PINNs）是一种被广泛使用的无数据机器学习方法，用于求解偏微分方程（PDEs）。随着生成对抗网络（GANs）的最新进展，对抗学习在建模复杂的数据驱动问题上展现出强大能力；然而，GANs在确定性物理信息PDE求解中的应用仍然有限。在这项工作中，我们首先指出了标准PINNs在求解PDEs时的局限性，包括频谱偏差、损失不平衡和优化器停滞等问题。随后，我们提出了生成对抗物理信息神经网络（Gen-PINNs），这是一个统一的确定性残差-对抗框架，旨在改进具有尖锐或冲击波前行为的PDE的无数据求解。生成器使用动态加权的物理信息损失分量来学习潜在的PDE解，而独立的判别器则评估互补的PDE残差特征

    arXiv:2610.10897v1 Announce Type: new  Abstract: Physics-Informed Neural Networks (PINNs) are a widely used data-free method for solving Partial Differential Equations (PDEs) using machine learning. With recent advances in Generative Adversarial Networks (GANs), adversarial learning has shown strong capabilities for modeling complex data-driven problems; however, the use of GANs in deterministic physics-informed PDE solutions remains limited. In this work, we first identify limitations of standard PINNs for solving PDEs, including spectral bias, loss imbalance, and optimizer stagnation. We then propose Generative Adversarial Physics-Informed Neural Networks (Gen-PINNs), a unified deterministic residual-adversarial framework designed to improve data-free solutions of PDEs with sharp or shock-front behavior. The generator learns the underlying PDE solution using dynamically weighted physics-informed loss components, while separate discriminators evaluate complementary PDE residual featur
    
[^284]: 锁相EP：一种面向振荡硬件的原位训练算法

    Lock-in EP: An In-Situ Training Algorithm for Oscillatory Hardware

    [https://arxiv.org/abs/2610.07283](https://arxiv.org/abs/2610.07283)

    提出锁相平衡传播（LIEP）训练算法，无需独立的前向和后向扫描即可为振荡网络组件提供局部梯度信息，使模拟振荡硬件能够进行原位训练和性能恢复。

    

    模拟硬件平台相较于数字架构具有降低能耗的潜力，但要想取得成功，大规模模拟系统还必须能够在其组件存在变异性的情况下正常工作或从中恢复。为实现这一目标，我们推导并演示了锁相平衡传播（LIEP）训练方法。LIEP能够在无需单独的前向和后向扫描的情况下，为振荡网络中的每个组件提供局部梯度信息，从而有望在模拟振荡硬件平台上实现原位学习能力。我们证明LIEP既可用于从头训练，也可用于在预训练参数受到扰动时恢复性能。我们表明LIEP可以表述为一种三因子更新规则，并提出尽管该方法目前仅在浅层网络上得到验证，但其他架构可能使其能够扩展至深层和大规模网络。

    arXiv:2610.07283v1 Announce Type: new  Abstract: Analog hardware platforms offer the potential to reduce energy consumption over digital architectures, but in order to succeed, large-scale analog systems must also be able to operate with or recover from the variability of their components. Towards this goal, we derive and demonstrate the lock-in equilibrium propagation (LIEP) training method. LIEP provides local gradient information for each component in an oscillatory network without separate forward and backward sweeps, potentially allowing for in-situ learning capabilities on analog oscillatory hardware platforms. We demonstrate that LIEP can be used both for ab-initio training as well as recovering performance when pre-trained parameters are perturbed. We show that LIEP can be formulated as a three-factor update rule, and suggest that although the method is currently only validated on shallow networks, alternate architectures may allow it to extend to deep and large-scale networks 
    
[^285]: 老虎机何时可以离开它的锚点？非平稳性下由E-过程授权的汤普森采样

    When May a Bandit Leave Its Anchor? E-Process-Authorized Thompson Sampling under Non-stationarity

    [https://arxiv.org/abs/2610.03646](https://arxiv.org/abs/2610.03646)

    提出e-过程授权的汤普森采样（e-ATS），通过随时有效的e-过程决定非平稳环境中每只手臂何时从全历史锚点切换到折扣遗忘状态，保证平稳条件下偏离乐观汤普森采样的概率不超过设定的 $\alpha_E$，实验表明证据控制的是适应何时开始而非其是否总有益。

    

    平稳性会奖励记忆，但在发生变化之后，同样的历史可能会产生误导。我们探讨何时应当允许遗忘。E-过程授权的汤普森采样（e-ATS）为每只手臂同时维护全历史与折扣的Beta状态。一个随时有效的e-过程首先对折扣状态进行授权，随后一个可逆的相关性分数控制其影响程度。在获得授权之前，e-ATS完全遵循乐观汤普森采样（OTS）。在Beta-伯努利先验预测的平稳模型下，e-ATS偏离OTS的概率至多为所设定的 $\alpha_E$，无需拟合任何阈值。相对于e-ATS，移除授权机制使注册实验套件上的平均归一化动态伪遗憾增加了38.4%，但在文献衍生的重放套件上却降低了7.5%。因此，证据控制的是适应何时开始，而不是它是否总是有益的。

    arXiv:2610.03646v1 Announce Type: new  Abstract: Stationarity rewards memory, but after a change the same history can mislead. We ask when forgetting should be permitted. E-process-authorized Thompson sampling (e-ATS) gives each arm full-history and discounted Beta states. An anytime-valid e-process first authorizes the discounted state, then a reversible relevance score controls its influence. Before authorization, e-ATS exactly follows optimistic Thompson sampling (OTS). Under a Beta-Bernoulli prior-predictive stationary model, e-ATS's probability of ever departing from OTS is at most the chosen $\alpha_E$, without fitted thresholds. Relative to e-ATS, removing authorization increased mean normalized dynamic pseudo-regret by $38.4\%$ on the registered suite but reduced it by $7.5\%$ on the literature-derived replay suite. Therefore, evidence controls when adaptation begins, not whether it always helps.
    
[^286]: 微控制器上卷积神经网络的16位精度与8位成本

    16-bit Precision of Convolutional Neural Networks on Microcontroller Units for 8-bit Costs

    [https://arxiv.org/abs/2610.03402](https://arxiv.org/abs/2610.03402)

    本文提出W16A16，一种面向微控制器的16位高精度量化方法，在Armv7E-M架构上以与8位量化相当甚至更优的速度和能耗，将量化误差降低约10倍。

    

    要在边缘硬件上部署深度神经网络，需要既能保持高精度又具备高效率的推理方案。本工作提出了W16A16，一种高精度（16位）、快速、低能耗的量化方法。在广泛应用的微控制器架构Armv7E-M上，我们提出的方法在层级和模型级上都比其他量化方案实现了更快的速度和更低的能耗。我们分析了Armv7E-M的架构，解释了16位方法性能优势背后的基本原理，并评估了回归和分类任务的经验量化误差，以及MCU部署中的实际时间和能耗。我们观察到，与8位量化方案相比，量化误差约降低10倍，同时实现了相似或更好的推理时间和能耗。

    arXiv:2610.03402v1 Announce Type: new  Abstract: To deploy deep neural networks on edge hardware, highly efficient inference schemes are necessary that retain high accuracy. This work presents W16A16, a high precision (16-bit), fast speed, low energy quantization method. On a widely applied microcontroller architecture Armv7E-M, our proposed approach achieves faster speed and lower energy consumption on layer- and model-level compared to alternative quantization schemes. We analyze the architecture of Armv7E-M, explain the underlying principles behind the performance advantages of 16-bit approaches, and evaluate the empiric quantization errors for regression and classification tasks, as well as empiric time- and energy consumption in MCU deployment. We observe ca.\ 10 times lower quantization errors compared to 8-bit quantization schemes while achieving similar or better inference times and energy consumption.
    
[^287]: D-IMPL：一种基于扩散模型的参数化黑盒优化求解器

    D-IMPL: A Diffusion-based Solver for Parameterized BBOs

    [https://arxiv.org/abs/2609.22752](https://arxiv.org/abs/2609.22752)

    本文提出D-IMPL，一种基于扩散模型的参数化黑盒优化通用求解器，通过引入“最小化策略”这一新解概念，在学习阶段仅需黑盒查询目标函数，即可在推理阶段降低每个优化实例的额外计算成本，并能捕捉非凸目标的多模态地形。

    

    扩散模型在多个领域的生成建模任务中展现出了强大的能力，表现出从样本中学习复杂分布的卓越本领。在本文中，我们利用这种能力设计了一种高效的通用型基于扩散的参数化黑盒优化（BBO）求解器，其中优化器在学习阶段只能以黑盒方式查询目标函数，但能够在推理阶段为每个BBO实例减少额外的计算成本，同时捕捉非凸目标函数潜在的多模态地形。为了将我们的建模表述转化为一个兼容的生成建模任务，我们引入了“最小化策略”这一新解概念，它定义了一个解上的采样分布，该分布应集中在每个BBO实例的最小值点集合附近。随后我们提出了基于扩散的迭代最小化策略学习方法。

    arXiv:2609.22752v1 Announce Type: new  Abstract: Diffusion models have demonstrated strong power in generative modeling tasks across multiple domains, exhibiting a remarkable capability of learning complex distributions from samples. In this paper, we leverage such capability to design an efficient universal diffusion-based solver for parameterized black-box optimizations (BBO), where the optimizer has only black-box access to queries of the objective function at the learning stage, yet is able to reduce the additional computational cost at the inference stage for each BBO instance while also capturing the potential multi-modal landscape of non-convex objectives. To cast our formulation as a compatible generative modeling task, we introduce the notion of minimization policy as a new solution concept, which defines a sampling distribution over the solutions that should concentrate around the minimizer set for each BBO instance. We then propose Diffusion-based Iterative Minimization Poli
    
[^288]: 加权量子信号处理：低深度多项式逼近及其在Kolmogorov-Arnold网络中的应用

    Weighted Quantum Signal Processing: Low-Depth Polynomial Approximation with Applications to Kolmogorov-Arnold Networks

    [https://arxiv.org/abs/2609.21567](https://arxiv.org/abs/2609.21567)

    本文提出加权量子信号处理（WQSP），通过为中心旋转算子引入权重函数突破了QSP的电路深度瓶颈和奇偶性约束，在实现任意有界一元多项式时将所需参数数量从线性级降至指数级缩减，并展示了其在Kolmogorov-Arnold网络中的应用。

    

    量子信号处理是一种用于生成和逼近一元多项式的强大量子框架。然而，QSP常常受到电路深度瓶颈以及可实现多项式类别的奇偶性约束的限制。在这项工作中，我们提出了加权量子信号处理，这是QSP的一种扩展，其中为中心旋转算子分配了一个权重函数。这一表述为QSP提供了更深入的理解，QSP作为WQSP在单位权重下的特例而出现。权重的选择决定了WQSP电路的结构和表达能力。当权重为大于1的自然数时，WQSP简化为QSP的剪枝版本，揭示了标准框架中的参数冗余。通过适当选择整数权重，WQSP在实现任意有界一元多项式所需的参数数量上实现了从线性到指数级的缩减。

    arXiv:2609.21567v1 Announce Type: cross  Abstract: Quantum Signal Processing is a powerful quantum framework for generating and approximating univariate polynomials. However, QSP is often limited by circuit-depth bottlenecks and parity constraints on the class of realizable polynomials. In this work, we introduce Weighted Quantum Signal Processing, an extension of QSP in which a weight function is assigned to the central rotation operator. This formulation provides a deeper understanding of QSP, which emerges as the special case of WQSP with unit weights. The choice of weights determines the structure and expressive capabilities of WQSP circuits. When the weights are natural numbers greater than one, WQSP reduces to a pruned version of QSP, revealing parameter redundancies in the standard framework. Through appropriate selection of integer weights, WQSP achieves linear-to-exponential reductions in the number of parameters required to realize arbitrary bounded univariate polynomials whi
    
[^289]: 仅为分歧付费：具有匹配标签复杂度界的模型更新无回归认证判定

    Pay Only for Disagreement: Certified No-Regression Verdicts for Model Updates with Matching Label-Complexity Bounds

    [https://arxiv.org/abs/2609.17560](https://arxiv.org/abs/2609.17560)

    论文提出DISCERN协议，利用“模型间风险差仅存在于分歧输入上且无需标签即可观测”这一关键性质，通过零标签层与仅标注分歧样本的审计层两层序贯协议，为模型更新提供无回归认证，并证明标签复杂度为rho²/ε²，相比不考虑配对关系的审计器可节省1/ρ的标注成本。

    

    每个生产模型都会被更新——通过重新训练、微调、量化或静默的供应商替换——而每次更新都存在比其替代模型表现更差的风险。我们将模型更新晋升问题形式化为认证的成对风险差审计。我们的出发点是一个支撑恒等式：两个模型之间的风险差存在于它们产生分歧的输入上，而这些输入无需标签即可观测。我们构建了DISCERN，一个序贯两层协议。零标签层仅通过无标签流量即可认证分歧率低于容差的良性更新。审计层通过anytime-valid置信序列仅对采样出的分歧样本进行标注，该序列在每个停止时刻以及任何标签路由规则下均有效，即使是对抗性的评判者也不例外。我们证明了有限样本有效性以及匹配的标签复杂度界，在速率层面为rho^2/eps^2量级，因此利用免费的分歧信息可证明地比任何不考虑配对关系的审计器节省1/rho的因子。

    arXiv:2609.17560v1 Announce Type: cross  Abstract: Every production model is updated, by retraining, fine-tuning, quantization, or a silent vendor swap, and each update risks being worse than what it replaced. We formalize update promotion as certified paired risk-difference auditing. Our starting point is a support identity: the risk difference between two models lives on the inputs where they disagree, observable without labels. We build DISCERN, a sequential two-tier protocol. A zero-label tier certifies benign updates whose disagreement rate is below tolerance from unlabeled traffic alone. An audited tier labels only sampled disagreements through an anytime-valid confidence sequence, valid at every stopping time and under any label-routing rule, even an adversarial judge. We prove finite-sample validity and matching label-complexity bounds of order rho^2/eps^2 at the rate level, so exploiting free disagreement provably saves a factor 1/rho over any pairing-blind auditor, and the gu
    
[^290]: MUtE：一个用于概念擦除与反事实干预的对偶框架

    MUtE: A Dual Framework for Concept Erasure and Counterfactual Interventions

    [https://arxiv.org/abs/2609.11253](https://arxiv.org/abs/2609.11253)

    本文提出基于概念擦除理论最优边界推导的对偶框架MUtE，其擦除函数可自然诱导确定性反事实映射，并通过在反事实轨迹上施加平移偏置，实现了概念擦除与反事实生成之间的无缝切换，有效提升下游算法公平性。

    

    从表示中擦除特定概念的信息已被证明有助于缓解偏见或解释模型决策。其联合目标是对原始表示进行变换，使目标概念变得不可预测，同时最大限度地保留与概念无关的信息。在这项工作中，我们重新审视了概念擦除的最优边界，推导出一类新颖的擦除函数，该函数可自然地诱导出一个确定性的对偶反事实映射。为弥合理论最优性与实际表示学习之间的差距，我们设计了一种实现方法，在反事实轨迹上施加平移偏置——这一约束与现代语言模型中许多概念在几何上的呈现方式相契合。我们的框架能够在概念擦除与反事实生成之间无缝切换。我们通过实验证明了该方法在改善下游算法公平性方面的有效性。

    arXiv:2609.11253v1 Announce Type: cross  Abstract: Erasing concept-specific information from representations has been proven useful for mitigating bias or interpreting model decisions. The joint objective is to transform the original representations such that the target concept becomes unpredictable, while maximally preserving concept-unrelated information. In this work, we revisit the optimal bounds of concept erasure to derive a novel class of erasure functions that naturally induce a deterministic, dual counterfactual mapping. Bridging the gap between theoretical optimality and practical representation learning, we design an implementation that imposes a translational bias on counterfactual trajectories - a constraint that aligns with how many concepts geometrically manifest in modern language models. Our framework enables seamless navigation between concept erasure and counterfactual generation. We empirically demonstrate its efficacy in improving downstream algorithmic fairness an
    
[^291]: 卡尔曼增量网络：不确定性感知的联想记忆

    Kalman Delta Networks: Uncertainty-aware Associative Memory

    [https://arxiv.org/abs/2609.07816](https://arxiv.org/abs/2609.07816)

    该论文提出卡尔曼增量网络（KDNs），将循环联想记忆重新表述为线性-高斯状态空间模型，利用卡尔曼滤波同时传播记忆状态及其不确定性，使每次记忆写入的强度能够根据积累的证据进行自适应调节。

    

    线性注意力因其在高效长上下文推理和恒定内存解码方面的优势，越来越多地应用于前沿语言模型中。然而，其固定大小的循环记忆需要在每个token处做出在线决策：在尚不知道未来查询需要哪些信息的情况下，决定写入什么内容以及以多强的力度覆盖现有关联。增量规则（Delta-rule）模型从当前token嵌入中学习这一写入强度，但不追踪记忆估计的置信度，导致每次写入无法根据积累的证据进行自适应调整。为了显式地表示这种不确定性，我们将循环联想记忆重新表述为线性-高斯状态空间模型（卡尔曼滤波器是其最优递归估计器），并由此引入了一类新的模型族——卡尔曼增量网络。在KDN中，状态转移同时传播记忆状态及其不确定性，使得卡尔曼增益能够根据积累的证据对每次残差写入进行加权。

    arXiv:2609.07816v1 Announce Type: cross  Abstract: Linear attention is increasingly used in frontier language models for efficient long-context inference and constant-memory decoding. Its fixed-size recurrent memory, however, requires an online decision at each token: what to write and how strongly to overwrite existing associations before knowing which information future queries will require. Delta-rule models learn this strength from the current token embedding but do not track confidence in the memory estimate, preventing each write from adapting to accumulated evidence. To represent this uncertainty explicitly, we reformulate recurrent associative memory as a linear--Gaussian state-space model, for which the Kalman filter is the optimal recursive estimator, and introduce a new family of models, Kalman Delta Networks (KDNs). Within KDNs, the transition propagates both the memory state and its uncertainty, allowing the Kalman gain to weight each residual write by accumulated evidence
    
[^292]: 指明方向，隐藏目的地：大规模实用私有稠密检索

    Pointing the Way, Hiding the Destination: Practical Private Dense Retrieval at Scale

    [https://arxiv.org/abs/2608.25735](https://arxiv.org/abs/2608.25735)

    本文提出了一种将深度哈希用作私有过滤器的方法，通过短候选列表和加密重排序实现大规模私有稠密检索，在不牺牲质量的情况下显著降低计算成本。

    

    arXiv:2608.25735v1 公告类型：交叉 摘要：托管式检索增强生成（RAG）和语义搜索允许用户查询提供方持有的有价值语料库，这引发了两种相互竞争的需求：隐藏每个查询和所选结果，同时仅向用户披露其有权接收的文档。现有的密码学方法要么通过对每个查询处理整个语料库而代价高昂，要么通过扫描几个聚类以牺牲质量换取效率。我们将学习型深度哈希重新用作私有过滤器：一种随机二进制代码将提供方指向一个短候选列表，而加密重排序和遗忘密钥传输保护精确查询和最终选择。该短列表绕过了全语料库密码学搜索，而不牺牲检索质量：使用200-500个候选，在涵盖25K至540万文档的五个零样本语料库上，它紧密匹配全语料库检索。在10-Gbps链路上对完整的268万段落NQ语料库，我们的原型...

    arXiv:2608.25735v1 Announce Type: cross  Abstract: Hosted retrieval-augmented generation (RAG) and semantic search allow users to query valuable provider-held corpora, raising two competing demands: to hide each query and chosen result, yet reveal only the documents that the user is authorized to receive. Existing cryptographic approaches either make this costly by processing the entire corpus for every query, or sacrifice quality for efficiency by scanning a few clusters. We repurpose learned deep hashing as a private filter: a randomized binary code points the provider to a short candidate list, while encrypted reranking and oblivious key transfer protect the precise query and final selection. This shortlist short-circuits full-corpus cryptographic search without sacrificing retrieval quality: with 200-500 candidates, it closely matches full-corpus retrieval across five zero-shot corpora spanning 25K to 5.4M documents. On the full 2.68M-passage NQ corpus over a 10-Gbps link, our prot
    
[^293]: FSGR：缓解基于SID的生成式推荐中的令牌频率偏差以实现公平性

    FSGR: Mitigating Token Frequency Bias for Fair SID-Based Generative Recommendation

    [https://arxiv.org/abs/2608.12845](https://arxiv.org/abs/2608.12845)

    本文提出FSGR方法，针对基于SID的生成式推荐中因令牌频率偏差导致的公平性问题，通过缓解高频令牌过度预测和低频令牌预测不足，实现物品类别间的公平曝光。

    

    基于语义ID（SID）的生成式推荐近期取得了显著成功。然而，现有方法存在一个此前被忽视的公平性问题，我们称之为“令牌频率偏差”，即高频SID令牌被系统性过度预测，而低频SID令牌则被预测不足。这种偏差源于SID构建过程中不平衡语义码本的影响，以及推荐训练中流行度偏差与最大似然估计目标共同作用，导致物品类别间的曝光不公平。现有SID方法主要侧重于提升码本质量，却忽视了令牌频率不平衡对下游推荐公平性的影响，而直接应用LLM去偏方法于基于SID的推荐时，由于SID令牌的层次语义，往往效果不佳。为解决此问题，我们提出了FSGR。

    arXiv:2608.12845v1 Announce Type: cross  Abstract: Semantic ID (SID)-based generative recommendation has recently achieved remarkable success. However, existing methods suffer from a previously overlooked fairness issue, which we term \textbf{Token Frequency Bias}, where high-frequency SID tokens are systematically over-predicted while low-frequency SID tokens are under-predicted. This bias originates from the combined effects of imbalanced semantic codebooks during SID construction, and popularity bias together with the maximum likelihood estimation objective during recommendation training, resulting in unfair exposure across item categories. Existing SID methods mainly focus on improving codebook quality and overlook the impact of token frequency imbalance on downstream recommendation fairness, while LLM debiasing methods often yield suboptimal results when directly applied to SID-based recommendation, due to the hierarchical semantics of SID tokens. To address this issue, we propose
    
[^294]: 持续型大语言模型智能体中的可控记忆干扰

    Controlled Memory Interference in Continual LLM Agents

    [https://arxiv.org/abs/2608.07622](https://arxiv.org/abs/2608.07622)

    该论文提出可控记忆干扰（CMI）诊断框架，揭示在持续型LLM智能体的记忆演化中，良性积累影响有限，而关系特异性干扰会显著抑制记忆更新可塑性且几乎无稳定性收益。

    

    长期记忆使AI智能体能够在不同会话之间保持连续性、实现个性化行为，并通过积累的经验不断演化。然而，记忆演化并非仅仅是存储更多信息的过程：新经验可能会强化、修改或干扰现有的记忆状态。现有系统主要强调记忆构建和基于相关性的检索，但多条记忆可能同时保持相关性，却在状态、时间有效性或权威性上存在差异。我们提出了可控记忆干扰（CMI），这是一个受控诊断与数据生成框架，用于研究智能体记忆在不同记忆关系下如何演化。在受控记忆演化实验中，良性积累的影响有限，而关系特异性的干扰会显著抑制所测得的更新可塑性，且几乎没有带来稳定性方面的收益。在组合诊断中，成功需要同时检索指定……（原文摘要在此处截断）

    arXiv:2608.07622v2 Announce Type: replace  Abstract: Long-term memory enables AI agents to maintain continuity across sessions, personalize behavior, and evolve through accumulated experience. Yet memory evolution is not simply a process of storing more information: new experiences may reinforce, revise, or interfere with existing memory states. Existing systems mainly emphasize memory construction and relevance-based retrieval, but several memories may remain simultaneously relevant while differing in state, temporal validity, or authority. We introduce Controlled Memory Interference (CMI), a controlled diagnostic and data-generation framework for studying how agent memory evolves under different memory relationships. Across controlled memory evolution, benign accumulation has limited effects, whereas relationship-specific interference sharply suppresses measured update plasticity with little stability gain. In the composition diagnostic, success requires both retrieval of the designa
    
[^295]: 基于傅里叶增强特征的物理信息神经网络的交替Levenberg-Marquardt训练

    Alternating Levenberg-Marquardt Training of Physics-Informed Neural Networks with Fourier-Enhanced Features

    [https://arxiv.org/abs/2608.05892](https://arxiv.org/abs/2608.05892)

    提出FALM-PINN优化框架，通过傅里叶增强特征将表示学习与系数拟合解耦为双层交替的Levenberg-Marquardt优化问题，有效克服PINN在高频、多尺度及强非线性偏微分方程求解中的频谱偏差和表示-系数耦合难题。

    

    物理信息神经网络（PINN）在求解具有高频或多尺度解的偏微分方程（PDE）以及强非线性问题时往往难以获得准确结果。造成这一困难的因素有两个：一是频谱偏差，即神经网络倾向于欠拟合高频特征；二是表示-系数耦合，即表示学习和系数拟合在单一非凸优化目标中相互纠缠。在本工作中，我们提出了傅里叶增强交替Levenberg-Marquardt PINN（FALM-PINN），这是一种将表示学习与系数拟合解耦的优化框架。上层问题学习一个傅里叶增强基，通过高频分量来丰富潜在空间；下层问题通过在该基上拟合投影系数来解决耦合问题，即求解一个使用Leve…（原文此处截断）

    arXiv:2608.05892v2 Announce Type: replace  Abstract: Physics-informed neural networks (PINNs) often fail to accurately resolve partial differential equations (PDEs) with high-frequency or multi-scale solutions, as well as strongly nonlinear problems. Two factors underlie this difficulty: spectral bias, the tendency of neural networks to underfit high-frequency features; and representation-coefficient coupling, the entanglement of representation learning and coefficient fitting within a single nonconvex optimization objective. In this work, we propose the Fourier-enhanced alternating Levenberg--Marquardt PINN (FALM-PINN), an optimization framework that decouples representation learning from coefficient fitting. The upper-level problem learns a Fourier-enhanced basis that enriches the latent space with high-frequency components, while the lower-level problem resolves the coupling by fitting the projection coefficients on this basis, solving a nonlinear least-squares problem with the Leve
    
[^296]: POEM：面向周期性漂移下时间序列预测的相位感知 SO(2) 特征旋转

    POEM: Phase-Aware $\mathrm{SO}(2)$ Feature Rotation for Time Series Forecasting Under Periodicity Drift

    [https://arxiv.org/abs/2608.03630](https://arxiv.org/abs/2608.03630)

    POEM提出了一种相位感知的时间序列预测框架，通过学习相位校正坐标并对潜特征施加基于SO(2)群的可逆旋转，并借助方向性相位增量注意力机制外推相位校正，从而有效应对周期性漂移问题。

    

    深度学习推动了时间序列预测的发展，但周期性漂移——即周期的时机与相位随时间变化——仍然是一个具有挑战性的问题。现有方法主要在固定的时间网格上对这些序列进行建模，难以适应与相位相关的变化。为解决这一局限，我们提出了POEM，一个基于潜特征旋转的相位感知预测框架，该旋转使用二维特殊正交群SO(2)来实现。POEM旨在通过学习一个相位校正坐标，并对成对的潜特征施加基于SO(2)的可逆旋转，从而减少与相位相关的变异性。为了外推该校正坐标，方向性相位增量注意力机制从相似的时间上下文中检索历史相位增量，并将其整合到未来的相位校正中。实验表明，POEM取得了有竞争力的性能表现。

    arXiv:2608.03630v2 Announce Type: replace  Abstract: Deep learning has advanced time series forecasting, but periodicity drift, in which cycle timing and phase vary over time, remains a challenging problem. Existing methods predominantly model these sequences on fixed time grids, suffering from a limited ability to accommodate phase-related variation. To address this limitation, we propose \textbf{POEM}, a phase-aware forecasting framework based on latent feature rotation using the special orthogonal group in two dimensions, denoted by $\mathrm{SO}(2)$. POEM aims to reduce the phase-related variability by learning a phase-correction coordinate and applying an invertible $\mathrm{SO}(2)$-based rotation to paired latent features. To extrapolate this correction coordinate, Directional Phase Increment Attention (DPIA) retrieves historical phase increments from similar temporal contexts and integrates them into future phase corrections. Experiments demonstrate that POEM achieves competitive
    
[^297]: 训练 nGPT

    Training nGPT

    [https://arxiv.org/abs/2608.01284](https://arxiv.org/abs/2608.01284)

    本文提出的nGPT实用训练方案（含Logit梯度预处理、对数学习率衰减等技术），使300亿参数的混合MoE模型仅需约一半训练token即可达到与AdamW训练的未归一化模型相同的验证损失。

    

    归一化Transformer（nGPT）通过将模型参数向量和激活向量约束到单位超球面上，实现超球面表示学习。本文描述了一种实用的nGPT训练方案，并在现代混合Mamba-2–Transformer混合专家模型上进行了评估。该方案引入了Logit梯度预处理、对数学习率衰减、GatedAdamW、角度更新控制以及可选的探索机制。与使用AdamW训练的相同混合MoE架构的未归一化模型相比，总参数量为300亿的nGPT模型仅需约一半的训练token即可达到相同的验证损失。该方案在所评估的总参数量最高达300亿的模型上均具有良好的可扩展性。

    arXiv:2608.01284v2 Announce Type: replace-cross  Abstract: The normalized Transformer (nGPT) realizes hyperspherical representation learning by constraining model parameter vectors and activation vectors to the unit hypersphere. In this paper, we describe a practical training recipe for nGPT and evaluate it on modern hybrid Mamba-2--Transformer Mixture-of-Experts (MoE) models. The recipe introduces Logit Gradient Preconditioning, Logarithmic Learning Rate Decay, GatedAdamW, angular update control, and optional exploration mechanisms. Compared with an unnormalized model of the same hybrid MoE architecture trained with AdamW, the 30B-total-parameter nGPT model reaches the same validation loss using approximately half as many training tokens. The recipe scales across the models considered, which contain up to 30B total parameters.
    
[^298]: MOT-SR：基于大语言模型的多目标工具增强科学方程发现

    MOT-SR: Multi-Objective Tool-Augmented Scientific Equation Discovery with Large Language Models

    [https://arxiv.org/abs/2607.29561](https://arxiv.org/abs/2607.29561)

    提出MOT-SR统一框架，通过集成外部分析工具提取结构先验并引导方程生成，同时利用多目标评估模块联合优化准确性、复杂性与泛化能力，克服了现有基于大语言模型的符号回归方法缺乏数据分析机制和单目标评估导致过早收敛的局限。

    

    符号回归（SR）旨在从观测数据中发现解析方程，在科学建模中发挥着核心作用。尽管近期基于大语言模型（LLM）的方法展现出良好前景，但它们面临两个局限。首先，它们缺乏用于揭示变量依赖关系的数据分析机制，这降低了方程发现的效率。其次，大多数方法依赖于仅关注拟合误差的单目标评估。这种对结构复杂性和泛化能力的忽视往往导致模型过早收敛到局部最优，限制了其探索更广泛方程空间的能力。我们提出了多目标工具增强符号回归（MOT-SR），这是一个统一框架，它集成外部分析工具以提取结构先验并引导方程生成，同时通过多目标评估模块联合优化准确性、复杂性和泛化能力。

    arXiv:2607.29561v2 Announce Type: replace-cross  Abstract: Symbolic Regression (SR) aims to discover analytical equations from observational data and plays a central role in scientific modeling. While recent Large Language Model (LLM) based approaches show promise, they face two limitations. First, they lack data analysis mechanisms for uncovering variable dependencies, which reduces the efficiency of equation discovery. Second, most methods rely on single-objective evaluation focused solely on fitting error. This neglect of structural complexity and generalization often causes models to converge prematurely to local optima, limiting their ability to explore the broader equation space. We propose Multi-Objective Tool-augmented Symbolic Regression (MOT-SR), a unified framework that integrates external analytical tools to extract structural priors and guide equation generation, while jointly optimizing for accuracy, complexity, and generalization via a multi-objective evaluation module t
    
[^299]: 宪法中期训练：内容存在性驱动对齐收益

    Constitutional Midtraining: Content Presence Drives Alignment Gains

    [https://arxiv.org/abs/2607.26654](https://arxiv.org/abs/2607.26654)

    本文提出宪法中期训练方法，通过在中期训练中插入宪法内容，显著提升了对齐的泛化能力和持久性，尤其在勒索等压力场景下优于后期训练。

    

    arXiv:2607.26654v3 公告类型：替换交叉 摘要：后期训练的对齐往往是浅层的，在微调下容易退化。目前尚未测试宪法中期训练干预措施在完全隔离后期训练的情况下，能否产生持久的对齐效果。我们基于Anthropic的宪法构建了一个3.94亿词元的宪法语料库，并在120B规模下应用宪法中期训练，将基于原则、价值观的内容插入中期训练中。采用2x2设计（课程排序x审慎推理）产生了四种宪法中期训练条件，外加一个对照组，并在自生成和既有基准上评估，包括压力下的对齐、价值冲突解决、勒索和突发性错位。所有模型在三个阶段进行评估：中期训练后、监督微调后和良性微调后。宪法中期训练的模型在对齐泛化和持久性方面优于对照组，尤其在勒索场景中表现突出。

    arXiv:2607.26654v3 Announce Type: replace-cross  Abstract: Post-training alignment is often shallow, eroding under fine-tuning. It remains untested as to whether constitutional midtraining interventions can produce durable alignment when cleanly isolated from post-training. We build a 394M-token constitutional corpus from Anthropic's Constitution and apply constitutional midtraining at 120B scale, where principled, values-based content is inserted into midtraining. A 2x2 design (curriculum ordering x deliberative reasoning) was used to produce four constitutionally midtrained conditions, plus a control, which were evaluated on self-generated and established benchmarks including alignment under pressure, value conflict resolution, blackmail, and emergent misalignment. All models were evaluated across three stages: post-midtraining, post-SFT, and post-benign fine-tuning. Constitutionally midtrained models outperformed the control on alignment generalization and durability, notably on bla
    
[^300]: ContactFlow：一种可跨机器人本体迁移的视频动作条件化方法

    ContactFlow: A video action conditioning that transfers across embodiments

    [https://arxiv.org/abs/2607.26579](https://arxiv.org/abs/2607.26579)

    ContactFlow提出了一种基于3D接触点时空轨迹的与本体无关的动作表示，使视频世界模型仅通过人类和仿真数据训练即可零样本迁移到未见过的机器人上。

    

    我们提出ContactFlow，这是一种面向视频世界模型的与本体无关的动作表示，通过执行者与环境之间3D接触点的时空轨迹来编码操作行为。我们构建了ContactFlow-335K数据集和一个跨本体基准，在该基准上，以ContactFlow为条件的视频世界模型在零样本设置下优于已发表的世界模型。现有方法依赖于特定本体的动作、姿态或运动学进行条件化，将学习到的动力学绑定到特定执行者或控制空间。ContactFlow捕捉接触发生的位置及其随时间的运动方式，而这决定了动作如何影响环境，从而为不同本体提供了统一的接口。我们以ContactFlow为条件驱动视频世界模型，从初始观测预测未来的场景演化。仅利用人类和仿真数据，该模型向未见过的机器人的迁移能力就优于以执行者为中心的条件化方法。

    arXiv:2607.26579v2 Announce Type: cross  Abstract: We propose ContactFlow, an embodiment-agnostic action representation for video world models that encodes manipulation through the spatiotemporal trajectories of 3D contact points between an actor and the environment. We introduce the ContactFlow-335K dataset and a cross-embodiment benchmark, where a ContactFlow-conditioned video world model outperforms published world models zero-shot. Existing approaches condition on embodiment-specific actions, poses, or kinematics, tying the learned dynamics to a particular actor or control space. ContactFlow captures where contact occurs and how it moves over time, which determines how actions affect the environment, providing a common interface across different embodiments. We condition a video world model on ContactFlow to predict future scene evolution from an initial observation. Leveraging human and simulated data alone, the model transfers to unseen robots better than actor-centric conditioni
    
[^301]: DHRCL：基于密集分层奖励与课程学习训练代码大语言模型

    DHRCL:Training Code LLMs with Dense Hierarchical Rewards and Curriculum Learning

    [https://arxiv.org/abs/2607.26457](https://arxiv.org/abs/2607.26457)

    DHRCL是一个代码大语言模型后训练框架，通过将语法、执行、功能与结构四类奖励组织成分层课程学习，并结合密集奖励重加权和阶段感知的token加权，在多个Qwen3模型上持续提升代码生成的Pass@1表现。

    

    面向代码生成的强化学习通常依赖稀疏的测试结果或异构奖励的固定组合，然而语法有效性、可执行性、功能正确性和结构组织是代码质量中相互关联的多个方面。我们提出DHRCL，一个代码大语言模型后训练框架，它结合了密集分层奖励重加权、验证自适应的阶段时长以及启发式的阶段感知token加权。四种奖励信号被组织进一个预定义的课程，包含语法、执行和通过与结构阶段，同时功能反馈在整个过程中始终保留。Token加权机制在早期阶段强调已确立的决策，均匀分布执行反馈，并在最终阶段给尚未确立的决策赋予更大权重。在匹配的KodCode训练协议下，DHRCL在Qwen3-4B、Qwen3-8B和Qwen3-14B上相比VeRPO持续提升了平均Pass@1。

    arXiv:2607.26457v3 Announce Type: replace  Abstract: Reinforcement learning for code generation often relies on sparse test outcomes or fixed combinations of heterogeneous rewards, even though syntax validity, executability, functional correctness, and structural organization are interrelated aspects of code quality. We present DHRCL, a code-LLM post-training framework that combines dense hierarchical reward reweighting, validation-adaptive stage duration, and heuristic stage-aware token weighting. Four reward signals are organized into a predefined curriculum with Syntax, Execution, and Pass \& Structural stages, while functional feedback is retained throughout. Token weighting emphasizes established decisions in the early stage, distributes execution feedback uniformly, and gives greater weight to less-established decisions in the final stage. Under a matched KodCode training protocol, DHRCL consistently improves average Pass@1 over VeRPO across Qwen3-4B, Qwen3-8B, and Qwen3-14B. On 
    
[^302]: 面向非约束红外光谱分子结构解析的数据融合与对比对齐

    Data Fusion and Contrastive Alignment for Unconstrained IR Molecular Structure Elucidation

    [https://arxiv.org/abs/2607.26164](https://arxiv.org/abs/2607.26164)

    该论文提出一种无需分子式辅助的编码器-解码器Transformer，仅凭红外光谱即可直接生成分子结构（SMILES），通过模拟光谱预训练、SMILES数据增强与多层编码器特征融合，在NIST实验光谱上取得43.0%的首选准确率，比现有最强方法高出10.6个百分点。

    

    从红外（IR）光谱自动解析分子结构的方法通常假设分子式作为辅助输入与光谱一同提供，这将任务简化为对同分异构体进行排序。我们研究了无需分子式的设定：在特定化学领域内，编码器-解码器Transformer仅凭光谱即可生成以SMILES字符串表示的分子结构。该模型在大型模拟光谱语料库上进行预训练，并在NIST数据库的实验光谱上进行微调，对于43.0%的留出实验光谱，其首个候选即为正确结构，比在相同数据（不含分子式）上重新训练的最强已发表架构高出10.6个百分点。一项受控的组件消融研究表明，预训练和SMILES数据增强是贡献最大的因素，融合所有编码器层可以改善候选结构的排序，而光谱-结构对比对齐……（原摘要在此处被截断）

    arXiv:2607.26164v2 Announce Type: replace  Abstract: Automated structure elucidation from infrared (IR) spectra usually assumes that the molecular formula is supplied alongside the spectrum as auxiliary input, which reduces the task to ranking isomers. We study the formula-free setting, in which an encoder-decoder transformer generates a molecular structure as a SMILES string from the spectrum alone, within a defined chemical domain. Pretrained on a large corpus of simulated spectra and fine-tuned on experimental spectra from the NIST database, our model recovers the exact structure as its first candidate for 43.0\% of held-out experimental spectra, 10.6 percentage points more than the strongest published architecture retrained on the same data without the formula. A controlled component study shows that pretraining and SMILES augmentation are the largest factors and that fusing all encoder layers improves the ranking of the candidates, whereas a contrastive spectrum--structure alignme
    
[^303]: 自适应分布外检测中的自毒化：一个计数上界、一个校准陷阱和一个经认证的无标签开关

    Self-Poisoning in Adaptive Out-of-Distribution Detection: A Counting Bound, a Calibration Pitfall, and a Certified Label-Free Switch

    [https://arxiv.org/abs/2607.21673](https://arxiv.org/abs/2607.21673)

    该论文证明了测试时自适应OOD检测器在OOD样本稀少时必然以至少 $1-n_1/Q$ 的比例用ID样本自毒化其字典，揭示了AUROC评估与共形校准的陷阱，并提出经认证的无标签包装器Warden，通过“先决策后更新”和在私有保留集上校准来避免这一问题。

    

    测试时自适应的分布外（OOD）检测器会维护一个由看起来最像OOD的测试点组成的字典，并据此为后续点打分；当OOD输入稀少时，这些点大多数其实是分布内（ID）样本，检测器因此毒化了自己的字典。我们证明这种毒化是由计数规律所强制的，并不需要反馈回路：对于来自含有 $n_1$ 个OOD点的数据流，在任何准入规则下，由 $Q$ 个流点构成的字典中ID样本的比例至少为 $1-n_1/Q$；在1%的OOD占比下，一个已发表检测器的队列在来自60种编码器与数据集组合的3,120条数据流上平均有0.88是ID样本，在ImageNet-1K上这一比例达到0.98。这种损害很容易被误测和误修：合并的AUROC把排序损失与分数尺度漂移混为一谈，而当校准保留集对任何写入字典的组件可见时，共形校准就会失效。我们提出Warden，一个包装器，它在更新之前先做决策，在一个其他任何组件都无法读取的私有保留集上进行校准，并且

    arXiv:2607.21673v2 Announce Type: replace-cross  Abstract: Test-time adaptive out-of-distribution (OOD) detectors keep a dictionary of the test points that look most OOD and score later points against it; when OOD inputs are rare, most of those points are in-distribution (ID), and the detector poisons its own dictionary. We show that this is forced by counting and needs no feedback loop: a dictionary of $Q$ stream points from a stream with $n_1$ OOD points is at least a $1-n_1/Q$ fraction ID under every admission rule; at 1% prevalence the queue of a published detector is 0.88 ID on 3,120 streams from 60 encoder and dataset combinations and 0.98 ID on ImageNet-1K. The damage is easy to mismeasure and to misrepair: pooled AUROC mixes ranking loss with score-scale drift, and conformal calibration fails when the calibrating reserve is visible to whatever writes to the dictionary. We give Warden, a wrapper that decides before it updates, calibrates on a reserve that nothing else reads, and
    
[^304]: 用于纵向数据与事件发生时间联合建模的多模态经验贝叶斯变分自编码器

    Multimodal Empirical Bayes Variational Autoencoders for Joint Longitudinal and Time-to-Event Modeling

    [https://arxiv.org/abs/2607.13984](https://arxiv.org/abs/2607.13984)

    提出了一种多模态经验贝叶斯变分自编码器（EB-VAE），首次将纵向肿瘤测量、事件发生时间（含信息性脱落）和高维基因组协变量统一整合到单一的人群联合建模框架中。

    

    纵向肿瘤测量数据、事件发生时间信息以及高维协变量提供了关于治疗反应的互补信息，但将它们整合到单一的人群建模框架中仍然具有挑战性。我们将经验贝叶斯变分自编码器（EB-VAE）扩展到纵向数据与事件发生时间的联合建模，并在患者来源异种移植肿瘤生长数据上进行了评估。个体间变异性由潜在效应表示，这些潜在效应通过协变量条件化的经验贝叶斯先验进行正则化。解码器将这些效应映射到肿瘤体积轨迹，并结合风险模型来处理信息性脱落。我们评估了全神经网络解码器和混合半机制解码器，并通过基因条件化先验纳入了高维基因组协变量。混合EB-VAE得到的治疗效应参数与传统非线性混合效应模型的结果大致相当。

    arXiv:2607.13984v2 Announce Type: replace-cross  Abstract: Longitudinal tumor measurements, time-to-event information, and high-dimensional covariates provide complementary information about treatment response, but integrating them within a single population modeling framework remains challenging. We extend the empirical Bayes variational autoencoder (EB-VAE) to joint longitudinal and time-to-event modeling and evaluate it on patient-derived xenograft tumor-growth data. Inter-individual variability is represented by latent effects regularized by a covariate-conditioned empirical Bayes prior. The decoder maps these effects to tumor-volume trajectories and incorporates a hazard model to account for informative dropout. We evaluated fully neural and hybrid semi-mechanistic decoders and incorporated high-dimensional genomic covariates through a genetics-conditioned prior.   The Hybrid-EB-VAE yielded treatment-effect parameters broadly comparable to those of a conventional nonlinear mixed-e
    
[^305]: 线性表示是如何被学习的？抽象动力学的精确解

    How are linear representations learned? Exact solutions to the dynamics of abstraction

    [https://arxiv.org/abs/2607.08843](https://arxiv.org/abs/2607.08843)

    该论文建立了线性网络中“抽象”（概念方向对齐形成线性表示）过程的解析理论，通过精确求解完整训练动力学，揭示了数据与目标几何共同决定最终抽象程度、初始化规模控制训练中最大抽象、以及网络深度促进抽象三大规律。

    

    在神经网络中，概念往往以表示空间中一致的线性方向被编码。这一思想被称为线性表示假设，是从线性探针到激活引导等众多可解释性与控制方法的基础。然而，这些表示在训练过程中如何涌现仍知之甚少。本文提出了一个框架，用于研究线性表示在训练过程中如何通过概念方向的对齐而形成——我们将这一过程称为“抽象”。在线性网络设置下，我们获得了抽象完整训练轨迹的精确解。这些解揭示了支配抽象的关键解析原理：(i) 数据与目标的几何结构共同决定了学习结束时的抽象程度；(ii) 初始化规模控制了训练过程中达到的最大抽象程度；(iii) 抽象程度随网络深度的增加而提升。我们将该理论进一步扩展到非线性网络……

    arXiv:2607.08843v2 Announce Type: replace  Abstract: In neural networks, concepts often appear to be encoded as consistent linear directions in representation space. This idea is known as the linear representation hypothesis and underpins many methods for interpretability and control, from linear probing to activation steering. However, the way these representations emerge during training remains poorly understood. Here, we develop a framework to study how linear representations form during training via the alignment of concept directions -- a process we call "abstraction". In a linear network setting, we obtain exact solutions for the full trajectory of abstraction. These solutions reveal key analytic principles governing abstraction: (i) data and target geometry jointly determine abstraction at the end-of-learning, (ii) initialization scale controls the maximum abstraction reached during training, and (iii) abstraction improves with network depth. We extend our theory to nonlinear ne
    
[^306]: STST-JEPA：面向脑电（EEG）自监督学习的浅层目标时空联合嵌入预测架构

    STST-JEPA: Shallow-Target Spatio-Temporal Joint Embedding Prediction Architecture For EEG Self-Supervised Learning

    [https://arxiv.org/abs/2607.06629](https://arxiv.org/abs/2607.06629)

    该论文提出自监督架构STST-JEPA，通过在47,703个覆盖5-81岁的EEG会话上进行潜在预测预训练，首次实现了从儿童到老年人全年龄段具有竞争力的脑电脑年龄回归预测。

    

    脑年龄（Brain Age）——即从生理记录中推断出的年龄——是一种新兴的生物标志物，其与实际年龄的偏差可反映神经与精神疾病的负担，而脑电图（EEG）因其廉价、便携且时间信息丰富，成为该标志物的理想载体。然而，EEG脑年龄模型必须应对跨站点导联配置异质性、标注数据集规模小以及显著的被试层面非平稳性等挑战，且目前鲜有EEG基础模型被证明能在从儿童到老年人的完整年龄范围内提供具有竞争力的年龄回归性能——而这恰恰是此类生物标志物实际部署所需的年龄段。我们提出了STST-JEPA，一个面向静息态与任务态EEG的自监督Transformer模型，在来自brain.space和Healthy Brain Network（HBN）语料库的47,703个EEG会话（覆盖5-81岁）上进行预训练。该模型将潜在预测目标——通过对比分词器（tokenizer）的EMA（指数移动平均）目标来预测被掩码token的表示——与辅助信号重建……（原摘要在此处截断）

    arXiv:2607.06629v3 Announce Type: replace  Abstract: Brain age - the age inferred from a physiological recording - is an emerging biomarker whose deviation from chronological age tracks neurological and psychiatric burden, and EEG is an attractive substrate for it because it is cheap, portable, and temporally rich. Yet EEG brain-age models must contend with cross-site montage heterogeneity, small labelled cohorts, and dominant subject-level non-stationarity, and few EEG foundation models have been shown to deliver competitive age regression across the full pediatric to older adult range in which such a biomarker would actually be deployed. We introduce STST-JEPA, a self-supervised transformer for resting-state and task EEG, pretrained on 47,703 sessions spanning ages 5-81 from the brain.space and Healthy Brain Network (HBN) corpora. The model combines a latent-prediction objective - predicting masked-token representations against an EMA-of-tokenizer target - with an auxiliary signal-re
    
[^307]: 从交互到意图：从溯源日志中推断用户目标

    From Interaction to Intent: Inferring User Objectives from Provenance Logs

    [https://arxiv.org/abs/2607.04501](https://arxiv.org/abs/2607.04501)

    该论文发现不同分析意图下用户的交互溯源日志具有可区分的行为特征，通过将上下文信息融入交互记录，可以自动分类识别用户在视觉数据探索中的意图，从而使AI系统能够在探索性数据分析中主动提供帮助。

    

    从用户交互历史中自动推断分析意图的能力，可以使交互式AI系统在探索性数据分析过程中主动协助用户。本文研究了溯源日志——即捕获用户交互序列和时序的详细记录——能否用于对视觉探索任务中的用户意图进行分类。为探究这一问题，我们记录了参与者在一系列分析任务中如何与多个多维数据投影进行交互，并在整个会话过程中捕获细粒度的鼠标交互数据。我们发现，不同的分析目标会产生明显不同的行为特征。例如，检查特定聚类属性的用户与搜索异常值的用户表现出显著不同的交互模式。更重要的是，我们表明将上下文信息嵌入交互溯源记录中，能够使分类器……（原文摘要在此处不完整）

    arXiv:2607.04501v2 Announce Type: replace-cross  Abstract: The ability to automatically infer analytic intent from user interaction histories could enable interactive AI systems to proactively assist users during exploratory data analysis. In this paper, we examine whether provenance logs -- detailed records capturing sequences and timing of user interactions -- can be used to classify user intentions in visual exploration tasks. To investigate this, we record how participants interact with multiple multidimensional data projections across a range of analytic tasks, capturing fine-grained mouse interaction data throughout each session. We find that distinct behavioral signatures emerge across different analytic objectives. For instance, users examining properties of specific clusters exhibit markedly different interaction patterns compared to those searching for outliers. More importantly, we show that embedding contextual information into interaction provenance enables classifiers to 
    
[^308]: RadarTwin：面向移动室内感知的场景特定毫米波雷达仿真与学习

    RadarTwin: Scene-Specific mmWave Radar Simulation and Learning for Mobile Indoor Perception

    [https://arxiv.org/abs/2606.28396](https://arxiv.org/abs/2606.28396)

    RadarTwin提出了一种可扩展的毫米波雷达仿真框架，可将现成的3D场景扫描和物体模型转化为真实的雷达特征，利用几何不完美的3D模型也能捕获跨视角判别性散射模式的洞察，无需预先录制目标物体的雷达数据即可实现室内物体识别。

    

    毫米波雷达在光线不足、眩光等具有挑战性的视觉条件下，为室内物体识别提供了一种有前景的相机替代方案，然而带标签的雷达数据仍然稀缺。现有的雷达合成框架主要针对人类活动、驾驶场景或孤立物体。由于复杂的信号反射依赖于物体几何形状、材料成分、周围结构和感知视角，识别真实室内环境中的静态物体仍然具有挑战性。在本文中，我们提出了RadarTwin，这是一个可扩展的雷达合成框架，能够将现成的3D场景扫描和物体模型转换为用于室内物体识别的真实雷达特征。我们的关键洞察是，即使是几何上不完美的3D模型也能捕获跨视角的判别性散射模式，从而在无需目标物体的先前雷达记录或训练数据的情况下实现识别。

    arXiv:2606.28396v2 Announce Type: replace-cross  Abstract: Millimeter-wave (mmWave) radar offers a promising alternative to cameras for indoor object recognition under challenging visual conditions, such as poor lighting and glare, yet labeled radar data remains scarce. Existing radar synthesis frameworks primarily target human activities, driving scenes, or isolated objects. Recognizing static objects in real indoor environments remains challenging due to complex signal reflections that depend on object geometry, material composition, surrounding structures, and sensing viewpoints. In this paper, we present RadarTwin, a scalable radar synthesis framework that transforms readily available 3D scene scans and object models into realistic radar signatures for indoor object recognition. Our key insight is that even geometrically imperfect 3D models can capture discriminative scattering patterns across viewpoints, enabling recognition without prior radar recordings of target objects or trai
    
[^309]: 当约束适得其反：代码生成中的对齐性与不完备性偏差

    When Constraints Backfire: Alignment and Incompleteness Bias in Code Generation

    [https://arxiv.org/abs/2606.21619](https://arxiv.org/abs/2606.21619)

    该论文提出三语言“对齐性”新框架并识别出“不完备性偏差”，证明当约束器不完备时，无约束解码在代码生成的功能正确性上反而显著优于受约束解码。

    

    大语言模型（LLMs）在代码生成方面展现出了强大的能力，但其输出经常由于语法或类型错误而无法编译。近来，受约束解码作为一种从构建层面解决该问题的方案被广泛研究，有望提升功能正确性。我们证明这一期望并不总是成立：在七个大语言模型、两种编程语言和三个基准测试上的实验表明，当约束器不完备时，即使使用强制类型和语法约束的约束器，无约束解码在功能正确性上也显著优于受约束解码。我们通过一种新的“对齐性”概念来解释这一差距，即三种语言之间的对齐：模型生成的程序、约束器所接受的程序，以及目标规范所定义的程序。在这一框架内，我们识别出了“不完备性偏差”：一个不完备的约束器（即会拒绝有效目标程序的约束器）

    arXiv:2606.21619v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have demonstrated strong capabilities in code generation, but their outputs frequently fail to compile because of syntax or type errors. Recently, constrained decoding has been extensively investigated as a solution to address this problem by construction, promising to improve functional correctness. We show that this expectation does not always hold: across seven LLMs, two programming languages, and three benchmarks, using constrainers that enforce types and syntax, unconstrained decoding significantly outperforms constrained decoding in functional correctness when the constrainer is incomplete. We explain this gap through a new notion of alignment among three languages: the programs the model generates, the programs the constrainer accepts, and the programs of the target specification. Within this framework, we identify the incompleteness bias: an incomplete constrainer (one that rejects valid tar
    
[^310]: 用于贝叶斯混合模型的变分共识蒙特卡洛方法

    Variational Consensus Monte Carlo for Bayesian Mixture

    [https://arxiv.org/abs/2606.19643](https://arxiv.org/abs/2606.19643)

    该论文提出将变分共识蒙特卡洛方法扩展至过度拟合的贝叶斯混合模型，在联邦学习环境下自动推断簇数量和所有模型参数，从而在医疗数据无法跨节点共享的隐私约束下实现分布式贝叶斯后验推断。

    

    受健康数据的隐私性、敏感性以及共享限制的启发，我们提出了一个在联邦学习环境下（即数据无法在计算节点之间完全共享或汇总时）进行贝叶斯混合模型推断的完整流程。我们采用共识蒙特卡洛（CMC）方法，在每个数据孤岛内独立运行MCMC算法来估计局部后验分布，然后将这些分布聚合以近似完整数据的后验分布。Rabinovich、Angelino和Jordan（2015）提出的变分CMC方法将聚合步骤表述为一个变分推断问题，但他们应用于混合模型时假设簇的数量和关键混合参数是已知的。我们的主要方法学贡献是：(i) 将变分CMC扩展至过度拟合的贝叶斯混合模型，能够推断簇的数量以及所有模型参数，而无需...

    arXiv:2606.19643v2 Announce Type: replace-cross  Abstract: Motivated by the privacy, sensitivity and sharing limitations of health data, we present a comprehensive pipeline for inference of Bayesian mixture models within a federated learning setting, i.e. when data cannot be fully shared or pooled across compute nodes. We adopt a Consensus Monte Carlo (CMC) approach, in which an MCMC algorithm is run independently within each data silo to estimate local posterior distributions, which are then aggregated to approximate the posterior over the full data. The variational CMC approach of Rabinovich, Angelino and Jordan (2015) [1] frames the aggregation step as a variational inference problem, but their application to mixtures assumes the number of clusters and key mixture parameters to be known. Our main methodological contributions are: (i) an extension of variational CMC to over-fitted Bayesian mixture models that infer the number of clusters and all model parameters, without requiring co
    
[^311]: 随机网络中的有限时间队列峰值定律：几何阈值之后的对数尺度增长

    Finite-Time Queue Peak Laws in Stochastic Networks: Logarithmic Scaling After Geometric Thresholds

    [https://arxiv.org/abs/2606.18218](https://arxiv.org/abs/2606.18218)

    该论文刻画了广义开关中有限时间范围的队列峰值：即使存在资源余量，期望峰值初期仍按时间范围的平方根增长，而在超过由服务约束几何结构决定的进入阈值后，峰值至多按对数增长，且对数系数与几何结构无关。

    

    我们研究广义开关中的有限时间范围队列峰值，广义开关是一种标准的随机网络模型，其中多个队列共享受约束的服务资源。到达过程可以是非平稳的，并且可以适应系统历史，包括过去的调度决策。我们假设均匀内部余量：在每个时隙中，条件均值到达向量位于容量区域的固定收缩集内，其中容量区域是网络平均能够支持的到达速率集合。我们通过匹配的上下界刻画了每个时间范围内的队列峰值。即使存在余量，期望峰值在初期仍可能随时间范围按平方根增长。当积压水平超过一个称为进入阈值的水平后，峰值至多随时间范围按对数增长。该阈值取决于服务约束的几何结构，而对数系数则与该几何结构无关。我们还展示了状态空间坍缩可以进一步锐化该阈值（原文摘要在此处截断）。

    arXiv:2606.18218v4 Announce Type: replace-cross  Abstract: We study finite-horizon queue peaks in generalized switches, a standard stochastic-network model in which many queues share constrained service resources. Arrivals may be nonstationary and adaptive to the system history, including past scheduling decisions. We assume uniform interior slack: in each time slot, the conditional mean arrival vector lies in a fixed contraction of the capacity region---the set of arrival rates the network can support on average. We characterize the queue peak at every horizon via matching upper and lower bounds. Even with slack, the expected peak can initially grow as the square root of the horizon. Beyond a backlog level called the entrance threshold, the peak grows at most logarithmically with the horizon. The threshold depends on the geometry of the service constraints, while the logarithmic coefficient is independent of that geometry. We show how state-space collapse can sharpen the threshold by 
    
[^312]: 算子学习中的几何感知事后不确定性量化

    Geometry-Aware Post-Hoc Uncertainty Quantification in Operator Learning

    [https://arxiv.org/abs/2606.17513](https://arxiv.org/abs/2606.17513)

    REEF-GP通过将高斯过程拟合到冻结神经算子的残差上，并直接利用算子内部嵌入作为核特征空间，实现了几何感知的事后不确定性量化。

    

    神经算子为偏微分方程（PDE）提供了快速的代理模型，但其确定性的预测限制了它们在需要不确定性量化（UQ）任务中的应用，尤其是在几何变异性条件下。现有方法主要在网络参数上建模不确定性，很大程度上忽略了算子自身学习到的几何感知表示。我们提出了REEF-GP（嵌入特征残差高斯过程，Residual on Embedded Features Gaussian Process），这是一种事后不确定性量化框架，它将高斯过程拟合到冻结神经算子的残差上，其中算子的内部嵌入定义了核特征空间。REEF-GP不是学习一个单独的特征映射，而是利用算子固有的坐标-特征表示来构建几何感知的不确定性。为了确保在非结构化域上的稳定性和可扩展性，REEF-GP引入了谱归一化投影、异方差几何感知噪声以及基于子集的高效训练方法，避免了限制性的低……

    arXiv:2606.17513v2 Announce Type: replace-cross  Abstract: Neural operators provide fast surrogates for PDEs but their deterministic predictions limit their use in tasks requiring uncertainty quantification (UQ), especially under geometric variability. Existing approaches primarily model uncertainty in network parameters, largely overlooking the geometry-aware representations learned by the operator itself. We propose REEF-GP (Residual on Embedded Features Gaussian Process), a post-hoc UQ framework that fits a GP to the residuals of a frozen neural operator whose internal embeddings define the kernel feature space. Rather than learning a separate feature map, REEF-GP adapts the operator's intrinsic coordinate-feature representations to construct geometry-aware uncertainties. To ensure stability and scalability on unstructured domains, REEF-GP incorporates spectral-normalized projections, heteroscedastic geometry-aware noise, and efficient subset-based training that avoids restrictive l
    
[^313]: PepALD：基于自回归潜在扩散的大环肽生成

    PepALD: Macrocyclic Peptide Generation via Autoregressive Latent Diffusion

    [https://arxiv.org/abs/2606.14510](https://arxiv.org/abs/2606.14510)

    提出了自回归潜在扩散框架PepALD，通过化学结构化单体嵌入、上下文条件扩散、R基团感知环闭合预测以及与亲和力奖励对齐的偏好优化，实现了高质量的从头大环肽生成。

    

    大环肽是针对胞内靶点的极具前景的治疗候选物，但其设计需要同时控制非天然单体化学、环拓扑结构、膜通透性和靶点结合。现有的基于SMILES或HELM字符串的生成模型，要么在冗长的原子级序列空间中运行，要么将单体视为缺乏化学基础的符号标记。我们提出了PepALD，一个用于从头大环肽生成的自回归潜在扩散生成框架。该模型使用结构化化学嵌入来表示HELM单体，在化学信息引导的潜在空间中通过上下文条件化的扩散生成每个残基，在自回归生成过程中预测具有R基团感知能力的环闭合，并利用赢家保护的扩散适配偏好优化将去噪器与亲和力奖励对齐。大量实验表明，PepALD始终取得了更优的生成

    arXiv:2606.14510v2 Announce Type: replace  Abstract: Macrocyclic peptides are promising therapeutic candidates for intracellular targets, but their design requires simultaneous control over non-natural monomer chemistry, ring topology, membrane permeability, and target binding. Existing SMILES- or HELM-string generative models either operate in long atom-level sequence spaces or treat monomers as symbolic tokens with limited chemical grounding. We introduce PepALD, an Autoregressive Latent Diffusion (ALD) generative framework for de novo macrocyclic peptide generation. The model represents HELM monomers with structured chemical embeddings, generates each residue through context-conditioned diffusion in chemically informed latent space, predicts R-group-aware ring closures during autoregressive generation, and aligns the denoiser to affinity rewards using winner-protected diffusion-adapted preference optimization. Extensive experiments show that PepALD consistently achieves superior gen
    
[^314]: 使用Jeffrey引导实现扩散模型的更通用控制

    Towards More General Control of Diffusion Models Using Jeffrey Guidance

    [https://arxiv.org/abs/2606.13240](https://arxiv.org/abs/2606.13240)

    提出Jeffrey引导框架，利用Jeffrey条件化规则将边际分布更新至指定目标，在最小扰动联合分布的前提下，实现对扩散模型和流模型的更通用的采样控制。

    

    扩散模型的一个关键优势在于其灵活性，因为其输出可以在采样阶段通过引导进行控制。然而，除了条件采样等简单情形之外，目标分布往往是隐式的，仅通过采样规则或启发式能量函数来定义。为了解决这一问题，我们提出了Jeffrey引导，一个有原则性的框架，从理论上将扩散模型和流模型的控制扩展到标准引导无法表达的应用场景。该方法利用Jeffrey条件化规则将边际分布更新至指定的目标分布，同时保持条件结构不变，并对联合分布产生最小的扰动。我们首先在扩散模型上通过指定连续嵌入分布作为目标来演示Jeffrey引导。以Inception嵌入作为目标时，我们通过对抗性操控实现了FID的大幅降低。

    arXiv:2606.13240v2 Announce Type: replace-cross  Abstract: A key strength of diffusion models lies in their flexibility, since their outputs can be controlled at sampling time through guidance. However, beyond simple cases such as conditional sampling, the target distribution is often left implicit, defined only through a sampling rule or a heuristic energy function. To address this, we propose Jeffrey guidance, a principled framework that extends theoretically both diffusion models and flow models control to applications beyond what standard guidance can express. It leverages Jeffrey's rule of conditioning to update marginal distributions towards a prescribed target, preserving the conditional structure and minimally perturbing the joint distribution. We first demonstrate Jeffrey guidance on diffusion models by targeting a prescribed continuous embedding distribution. With Inception embeddings as the target, we perform adversarial manipulation leading to substantial reductions in FID 
    
[^315]: 模拟量子异步事件图神经网络

    Analog Quantum Asynchronous Event-Based Graph Neural Network

    [https://arxiv.org/abs/2606.11000](https://arxiv.org/abs/2606.11000)

    提出QA-AEGNN框架，首次在中性原子量子计算机上实现异步事件图神经网络，通过将流式事件数据映射为囚禁原子阵列，并编程里德堡哈密顿量来模拟消息传递计算。

    

    异步、基于事件的图神经网络（AEGNN）近来已成为处理事件相机产生的稀疏且高时间分辨率数据的高效范式。本文提出量子模拟AEGNN（QA-AEGNN），这是一种在中性原子量子计算机上实现AEGNN的新型框架。中性原子量子处理器提供基于可控里德堡原子相互作用的可编程模拟量子计算平台。我们将流式事件数据映射到囚禁中性原子阵列上，其中每个原子代表一个图节点（即一个事件）。量子处理器的原生里德堡哈密顿量被编程以镜像AEGNN的消息传递计算，原子量子比特状态充当节点特征嵌入，原子间相互作用反映事件的时空邻域关系。量子演化的时长与运行其上的经典分类器进行联合优化。

    arXiv:2606.11000v2 Announce Type: replace-cross  Abstract: Asynchronous, event-based graph neural networks (AEGNNs) have recently emerged as an efficient paradigm for processing the sparse and high-temporal-resolution data from event cameras. In this paper, we propose quantum analog AEGNN (QA-AEGNN), a novel framework to implement an AEGNN on a neutral-atom quantum computer. Neutral-atom quantum processors offer a programmable analog quantum computing platform based on controllable Rydberg-atom interactions. We map the streaming event data to an array of trapped neutral atoms, where each atom represents a graph node (event). The native Rydberg Hamiltonian of the quantum processor is programmed to mirror the message-passing computations of the AEGNN, with atomic qubit states serving as node feature embeddings and inter-atom interactions reflecting the spatio-temporal neighborhood of events. The duration of the quantum evolution is optimized jointly with a classical classifier operating 
    
[^316]: 双路径视觉令牌路由：在多模态解码器中解耦视觉与文本处理深度

    Dual-Path Vision Token Routing: Decoupling Visual and Textual Depth in Multimodal Decoders

    [https://arxiv.org/abs/2606.09131](https://arxiv.org/abs/2606.09131)

    提出DPVR-LF双路径架构，将多模态解码器中视觉令牌与文本令牌的处理深度解耦，在保持性能几乎不变的前提下将计算量降低约29%-31%。

    

    视觉令牌和文本令牌在多模态解码器中扮演着不同的角色，但通常却要经过相同数量的层。我们提出了带后期融合的双路径视觉令牌路由（DPVR-LF），这是一种固定的、依赖模态的架构，将视觉与文本的处理深度分离开来。一个共享的多模态前缀分别为视觉分支和纯文本的中间堆叠提供输入，两条数据流在解码器的最后几层重新汇合。这种结构在融合接口处保留了所有图像位置，并保留了文本处理的全部深度。通过撤出、冻结状态和恒等融合等对照实验，比较了视觉深度、后期接入和分支自适应的不同选择。在LLaVA-1.5-7B上，无需训练的第20层撤出方法获得了POPE 85.46%和SEED-image 65.45%的成绩，而第18层的恒等融合方法获得了85.43%和65.44%。在576个图像令牌和128个文本令牌的设置下，两种方法的计算量（FLOPs）分别减少了29.0%和31.4%；单块LF架构则实现了29.0%的减少。

    arXiv:2606.09131v2 Announce Type: replace  Abstract: Visual tokens and text tokens serve different roles in multimodal decoders, yet commonly traverse the same number of layers. We introduce Dual-Path Vision Token Routing with Late Fusion (DPVR-LF), a fixed modality-dependent architecture that separates visual and textual depth. A shared multimodal prefix feeds a visual branch and a text-only middle stack; the streams reunite in the final decoder layers. This structure retains all image positions at the fusion interface and the full depth of text processing. Withdrawal, frozen-state and identity-fusion controls compare choices of visual depth, late access and branch adaptation. On LLaVA-1.5-7B, training-free withdrawal at layer 20 obtains POPE 85.46% and SEED-image 65.45%, while identity fusion at layer 18 obtains 85.43% and 65.44%. At 576 image and 128 text tokens, their counted FLOPs reductions are 29.0% and 31.4%, respectively; the one-block LF architecture gives a 29.0% reduction. 
    
[^317]: C³ache：利用跨推理块缓存加速世界动作模型

    C$^3$ache: Accelerating World Action Models with Cross Inference Chunk Cache

    [https://arxiv.org/abs/2606.08962](https://arxiv.org/abs/2606.08962)

    C³ache 是一种无需训练的加速方法，通过利用跨推理块之间在相同去噪步骤下的残差强相关性，缓存并重用这些残差，从而显著降低世界动作模型多块推理的计算成本。

    

    世界动作模型相较于标准的视觉-语言-动作（VLA）策略，能够更好地泛化到新颖的动作和环境中，因为视频建模目标使它们能够从大量无标注视频中学习，而非依赖于稀少的标注机器人演示数据。然而这种泛化能力在计算上代价高昂。为了完成一个任务，世界动作模型需要运行多个推理块，而每个块都需要执行代价高昂的去噪过程。现有的加速方法通过在单个块的去噪轨迹内缓存和重用计算来降低这一成本。我们的实证分析揭示了它们所忽略的一个重要冗余来源：跨块冗余。当机器人执行平滑的行为时，在给定去噪步骤处计算的残差在块与块之间具有很强的相关性。我们提出了 C³ache，这是一种无需训练的方法，能够在相同去噪步骤下跨推理块缓存并重用这些残差。

    arXiv:2606.08962v2 Announce Type: replace  Abstract: World Action Models (WAMs) generalize better than standard Vision-Language-Action (VLA) policies to novel motions and environments, because a video-modeling objective lets them learn from abundant unlabeled video rather than scarce labeled robot demonstrations. This generalization is computationally expensive. To complete a task, a WAM runs over multiple inference chunks, and each chunk requires a costly denoising process. Existing acceleration methods reduce this cost by caching and reusing computation within a single chunk's denoising trajectory. Our empirical analysis reveals a substantial source of redundancy they overlook: redundancy across chunks. When a robot executes a smooth behavior, the residuals computed at a given denoising step are strongly correlated from one chunk to the next. We introduce C$^3$ache, a training-free method that caches and reuses these residuals across inference chunks at the same denoising step. Exper
    
[^318]: 基于拉格朗日分解将决策导向学习扩展至大规模问题

    Scaling Decision-Focused Learning to Large Problems with Lagrangian Decomposition

    [https://arxiv.org/abs/2606.08797](https://arxiv.org/abs/2606.08797)

    该论文提出将拉格朗日分解融入决策导向学习范式，通过新的代理目标函数和两个损失函数及其两种变体，在计算效率与求解质量之间实现灵活权衡，从而大幅提升可扩展性，使其能够高效应对大规模预测后优化问题，并与SPO+等标准方法无缝结合。

    

    决策导向学习在处理“预测后优化”问题方面展现出巨大潜力，尤其是在模型欠规范的情况下。然而，其实际部署往往受到高计算成本和有限可扩展性的阻碍，因为它需要在每次迭代中为每个训练实例求解一个约束优化问题。为了解决这些挑战，我们提出了一个将拉格朗日分解融入决策导向学习范式的新框架。具体而言，我们引入了一种新的代理目标函数，以及两个用于评估和训练底层预测模型的损失函数。我们进一步提出了该方法的两种变体，它们在计算效率和求解质量之间提供了不同的权衡。我们的框架可以与标准的决策导向学习方法（包括 Smart Predict-then-Optimize (SPO+) 和隐式学习方法）无缝集成。

    arXiv:2606.08797v2 Announce Type: replace-cross  Abstract: Decision-focused learning has shown great promise for addressing predict-then-optimize problems, particularly in the presence of under-specified models. However, its practical deployment is often hindered by high computational costs and limited scalability, as it requires solving a constrained optimization problem for each training instance at every iteration. To address these challenges, we propose a novel framework that incorporates Lagrangian decomposition into the decision-focused learning paradigm. Specifically, we introduce a new surrogate objective along with two loss functions for evaluating and training the underlying prediction model. We further propose two variants of our approach, which offer different trade-offs between computational efficiency and solution quality. Our framework can be seamlessly integrated with standard decision-focused learning methods, including Smart Predict-then-Optimize (SPO+) and Implicit M
    
[^319]: Patcher：针对后门大语言模型的事后修补方法

    Patcher: Post-Hoc Patching of Backdoored Large Language Models

    [https://arxiv.org/abs/2606.02995](https://arxiv.org/abs/2606.02995)

    Patcher 是一种事后防御框架，仅凭一个报告的失败案例和模型参数，即可通过基于梯度的显著性定位与受约束微调，修复大语言模型中的越狱后门触发器。

    

    摘要：大语言模型仍然容易受到越狱后门攻击，攻击者通过污染安全对齐数据来嵌入隐藏触发器，从而绕过安全机制。现有防御方法通常需要全面的攻击信息或多个触发样本，这使得当防御者仅观察到单一报告的失败案例、且无法判断其源于后门攻击还是自然对齐缺陷时，这些方法并不实用。本文提出了 Patcher，一种事后防御框架，仅使用单一报告的失败案例和模型参数即可修复带有后门的语言模型。Patcher 分两个阶段运行。首先，它通过计算响应条件下的基于梯度的显著性得分，并应用自适应聚类将触发器与良性上下文分离，从而定位后门触发器。其次，它通过一个受约束的微调目标来修补模型，该目标在打破触发器与响应之间关联的同时保护……（原文截断）

    arXiv:2606.02995v3 Announce Type: replace-cross  Abstract: Large language models remain vulnerable to jailbreak backdoor attacks, where adversaries poison safety alignment data to embed hidden triggers that bypass safety mechanisms. Existing defenses often require comprehensive attack information or multiple triggered examples, making them impractical when defenders only observe a single reported failure case without knowing whether it stems from a backdoor attack or a natural alignment bug. This paper presents Patcher, a post-hoc defense framework that repairs backdoored language models using only a single reported failure case and the model parameters. Patcher operates in two stages. First, it localizes backdoor triggers by computing response-conditioned gradient-based saliency scores and applying adaptive clustering to separate triggers from benign context. Second, it patches the model through a constrained fine-tuning objective that breaks the trigger-response association while pre
    
[^320]: 高维自编码器潜在空间中的相结构与嵌套有序性

    Phase structure and nested ordering in high-dimensional autoencoder latent spaces

    [https://arxiv.org/abs/2606.02600](https://arxiv.org/abs/2606.02600)

    该论文开创性地将自旋玻璃理论引入自编码器潜在空间分析，建立潜在坐标与连续自旋的对应关系，利用重叠分布等物理诊断工具识别潜在表示的相结构，并证明将系统驱动至稳定性边缘可改善重构-生成的权衡。

    

    我们通过自旋玻璃理论的视角来研究自编码器和变分自编码器的潜在空间。论文包含两个部分。首先，我们形式化了一个潜在空间-自旋玻璃对应词典：对于固定的解码器，重构项连同超球面坐标先验在潜在球面上诱导出一个哈密顿量，其中潜在坐标扮演连续自旋的角色，而先验则充当外磁场。这使我们能够引入可操作的自旋玻璃诊断方法——重叠分布、磁化率以及块自旋粗粒化——来检测训练后的潜在表示中的有序相、无序相和稳定性边缘相。其次，我们证明，有意地将潜在系统驱动至拓扑平凡化区域的稳定性边缘会产生切实的下游影响。在生成任务中，超球面压缩改善了CIFAR-10数据集上重构与生成之间的权衡表现

    arXiv:2606.02600v2 Announce Type: replace-cross  Abstract: We study autoencoder and variational-autoencoder latent spaces through the lens of spin-glass theory. The paper has two components. First, we formalize a latent-space spin-glass dictionary: for a fixed decoder, the reconstruction term together with a hyperspherical coordinates prior induces a Hamiltonian on the latent sphere, where latent coordinates play the role of continuous spins and the prior acts as an external magnetic field. This allows us to import operational spin-glass diagnostics -- overlap distributions, susceptibility, and block-spin coarse-graining -- to detect ordered, disordered, and edge-of-stability phases in trained latent representations. Second, we show that deliberately driving the latent system toward the edge-of-stability of the topological trivialization regime has concrete downstream consequences. In generation, hyperspherical compression improves the reconstruction-generation trade-off on CIFAR-10 an
    
[^321]: 无标签强化学习的增益从何而来？面向开放式后训练的奖励阶梯

    Where Do Label-Free RL Gains Come From? A Reward Ladder for Open-Ended Post-Training

    [https://arxiv.org/abs/2605.29009](https://arxiv.org/abs/2605.29009)

    该论文提出跨模型熵（CME）奖励——奖励生成器产出让冻结验证器“不觉意外”的回复——并证明其等价于去掉熵项的在策略反向KL蒸馏，从而将各种无标签奖励信号置于同一尺度上，构建出“奖励阶梯”以厘清无标签RL增益的真正来源。

    

    面向语言模型的无标签强化学习用由模型计算出的信号取代了真实标签奖励，例如策略自身的置信度、多数投票或另一个模型的似然。当这些方法有效时，其原因往往并不清楚。我们研究了开放式指令遵循中的一种简单方法：奖励生成器生成让一个冻结的验证器模型“不觉意外”的回复，我们将其称为跨模型熵（CME）。该奖励等价于不带熵项的在策略反向KL散度蒸馏。因此，仅改变奖励的来源即可将多种无标签信号置于同一尺度上进行比较。在固定0.5B生成器、GRPO算法和5K条UltraFeedback提示的条件下，我们识别出三个性能层级。首先，随机初始化的验证器在与未训练模型的成对比较中已能取得56%的胜率，这表明部分增益仅来自强化学习的压力本身……

    arXiv:2605.29009v2 Announce Type: replace-cross  Abstract: Label-free reinforcement learning for language models replaces ground-truth rewards with signals computed by models, such as the policy's own confidence, majority votes, or another model's likelihood. When these methods help, it is rarely clear why. We study one simple approach in open-ended instruction following: rewarding a generator for producing responses that a frozen verifier model finds unsurprising, which we call cross-model entropy (CME).   This reward is equivalent to on-policy reverse-KL distillation without the entropy term. Changing only the source of the reward therefore places several label-free signals on a common scale. Holding a 0.5B generator, GRPO, and 5K UltraFeedback prompts fixed, we identify three levels of performance. First, a randomly initialized verifier already wins 56% of pairwise comparisons against the untrained model, indicating that some gains come from reinforcement learning pressure alone. Se
    
[^322]: 学习将大语言模型的软提示翻译为硬提示

    Learning to Translate from Soft to Hard LLM Prompts

    [https://arxiv.org/abs/2605.27642](https://arxiv.org/abs/2605.27642)

    该论文提出了一个翻译模型，能够将软提示的学习嵌入转化为流畅的自然语言描述，这些描述作为独立提示使用时超越基线并保留原始软提示约32%的性能，为提示可解释性研究开辟了新途径。

    

    软提示（soft prompting），也称为连续提示（continuous prompting），是一种将大语言模型（LLM）调优至特定任务的参数高效方法。与其他机器学习技术一样，其参数中编码了某种隐藏的执行过程：我们是否有可能训练一个模型来解码这一过程——将原始参数“翻译”成自然语言？在这项工作中，我们提出了一个有前景的概念验证：一个能够将软提示学习到的嵌入向量转化为流畅自然语言描述的翻译模型。我们证明，这些语言化描述在作为独立提示用于推理时超越了基线方法，这表明它们并非仅仅是听起来合理的描述，而是真正与任务相关的。平均而言，语言化描述保留了原始软提示约32%的性能，这一比例虽不高但意义重大。我们进一步展望了未来方向，探讨该方法如何应用于可解释性研究或推理，甚至可能扩展到其他机器学习技术。

    arXiv:2605.27642v3 Announce Type: replace  Abstract: Soft prompting, also known as continuous prompting, is a parameter-efficient method for tuning LLMs to specific tasks. Like other machine learning techniques, its parameters encode some hidden procedure: is it possible to train a model to decode this procedure---to "translate" raw parameters into natural language? In this work, we present a promising proof-of-concept: a translator model capable of verbalizing a soft prompt's learned embeddings into fluent natural language descriptions. We show that these verbalizations, when used as standalone prompts for inference surpass baselines, suggesting that they are not just plausible-sounding descriptions, but genuinely relevant to the task. On average, verbalizations retain a modest but significant 32\% of the original soft prompt's performance. We speculate on future directions for how this could be used for interpretability or inference or perhaps even extended to other ML techniques.
    
[^323]: DiscoverPhysics：评估大语言模型开箱即用科学思维能力的基准测试

    DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking

    [https://arxiv.org/abs/2605.26087](https://arxiv.org/abs/2605.26087)

    提出了交互式基准测试DiscoverPhysics，通过让大语言模型在物理规律刻意偏离现实的22个模拟世界中设计实验、观察轨迹数据并归纳未知的运动定律，从而将模型真正的科学推理能力与对既有物理知识的记忆区分开来。

    

    前沿大语言模型如今在各类物理评测中表现优异，但很难将其真正的推理能力与对既有科学知识的记忆区分开来。我们提出了DiscoverPhysics，这是一个交互式基准测试，要求大语言模型智能体去发现一个模拟世界的运动定律，而该世界的物理规律被刻意设置为偏离我们的现实世界。我们构建了22个这样的世界，其物理规律包括屏蔽引力、分数幂引力、多物种耦合、隐藏的类暗物质粒子、非坐标无关的物理以及随时间变化的相互作用等。每个世界由N体模拟器按需生成，智能体需要提出多轮实验方案、观察原始轨迹数据，并最终提交对该世界物理规律的自然语言解释以及所推断定律的Python代码实现。由于解决一个世界的问题需要智能体设计具有信息量的实验并不断修正其假设，该基准……

    arXiv:2605.26087v2 Announce Type: replace-cross  Abstract: Frontier LLMs now perform strongly across a wide range of physics evaluations, but it is hard to disentangle genuine reasoning from recall of established science. We introduce DiscoverPhysics, an interactive benchmark that asks a LLM agent to discover the laws of motion of a simulated world whose physics deliberately deviates from our own. We construct 22 worlds governed by, among others, screened and fractional-power gravity, multi-species couplings, hidden dark-matter-like particles, non-coordinate-free physics, and time-varying interactions. Each world is generated on demand by an N-body simulator, for which the agent proposes several rounds of experiments, observes raw trajectory data, and ultimately submits both a natural-language explanation of the world's physics and a Python implementation of the inferred law. Because solving a world requires the agent to design informative experiments and revise its hypotheses, the ben
    
[^324]: 大语言模型未表现出言语化个体化元认知的迹象

    LLMs Show No Signs of Verbalized Individuated Metacognition

    [https://arxiv.org/abs/2605.24299](https://arxiv.org/abs/2605.24299)

    研究通过对22个前沿大语言模型置信度判断的因子分析发现，模型缺乏个体化元认知能力——其声称的置信度并不能可靠地区分自身与其他模型的能力差异。

    

    置信度加权路由、选择性弃答和集成加权等方法都假设模型所声称的置信度能够反映其在特定问题上的能力。当选择发生在多个模型之间时，这些方法预设了“个体化元认知”的存在，即模型能够在不实际执行任务的情况下评估自身能力，且这种自我评估的准确性高于对其他前沿语言模型能力的评估。绝对校准（即模型的置信度是否与其自身准确率相符）已被广泛研究但结果不一，而这种相对的、模型特有的引出置信度成分则较少被理解。我们使用四分相关因子分析结合成对校准的方法，对22个前沿大语言模型在六个基准测试上的二元置信度判断进行分解，探究置信度不同的两个模型在性能上是否也存在差异。在事实回忆和信息检索基准上……

    arXiv:2605.24299v2 Announce Type: replace  Abstract: Confidence-weighted routing, selective abstention, and ensemble weighting all assume that a model's stated confidence is informative about its capability on the question being asked. When the choice is between models, they presume individuated metacognition, the capacity of a model to assess its own capabilities without exercising them, and to do so better than it could assess the capabilities of other frontier language models. Absolute calibration, whether a model's confidence tracks its own accuracy, is well studied with mixed results, but this relative, model-specific component of elicited confidence is less well understood. We decompose binary confidence judgements from 22 frontier Large Language Models (LLMs) across six benchmarks using tetrachoric factor analysis paired with pairwise calibration, asking whether two models that differ in confidence also differ in performance. On factual recall and information retrieval benchmark
    
[^325]: DiLaDiff：面向语言建模的蒸馏潜在增强扩散模型

    DiLaDiff: Distilled Latent-Augmented Diffusion for Language Modeling

    [https://arxiv.org/abs/2605.23605](https://arxiv.org/abs/2605.23605)

    DiLaDiff通过引入具备语义能力的连续潜在空间、潜在扩散先验和一致性蒸馏三个组件，在不牺牲采样质量的前提下显著加速了扩散语言模型的推理。

    

    扩散语言模型本质上无法捕捉解码token之间的相关性，这导致采样质量与吞吐量之间存在严峻的权衡。为解决这一问题，我们提出了DiLaDiff，一种掩码扩散语言模型的变体，包含三个组件：(1) 具有语义能力的连续潜在空间，通过从现有掩码扩散语言模型微调得到的自编码器学习获得；(2) 学习编码器分布先验的潜在扩散模型；(3) 将学到的先验蒸馏为少步潜在生成模型的一致性模型。我们表明，即使不进行蒸馏，我们的潜在引导扩散模型也优于掩码扩散基线，同时显著加速了推理。一致性蒸馏进一步降低了连续扩散的计算开销，使得与离散解码相比，潜在变量的生成时间几乎可以忽略不计。

    arXiv:2605.23605v2 Announce Type: replace-cross  Abstract: Diffusion language models intrinsically fail to capture correlations between decoded tokens, which leads to a harsh trade-off between sampling quality and throughput. To solve this issue, we propose DiLaDiff, a variant of masked diffusion language models with three components: (1) a continuous latent space with semantic capabilities, learned by an auto-encoder fine-tuned from an existing masked diffusion language model; (2) a latent diffusion model learning the prior over the encoder distribution; (3) a consistency model distilling the learned prior into a few-step latent generative model. We show that, even without distillation, our latent-guided diffusion model outperforms the masked diffusion baseline while significantly accelerating inference. Consistency distillation further lowers the computational overhead of continuous diffusion, such that the latent is generated in negligible time compared to discrete decoding.
    
[^326]: Topo-GS：使用邻域拟合高斯实现3D投影的连续渲染

    Topo-GS: Continuous Rendering of 3D Projections with Neighborhood-Fitted Gaussians

    [https://arxiv.org/abs/2605.17011](https://arxiv.org/abs/2605.17011)

    Topo-GS提出用拟合高维邻域几何的3D高斯泼溅基元替换3D投影中的离散点，无需光度损失和可微光栅化器即可实现连续渲染，填补稀疏采样结构的间隙并编码邻域几何信息。

    

    降维技术将高维数据映射到二维或三维空间以便进行视觉检查，但将每个样本绘制为离散点会在稀疏采样的结构上留下间隙，且单个点不携带任何关于其邻域几何结构的信息。我们提出了Topo-GS，这是一种表示层，它将现有3D投影中的每个点替换为一个3D高斯泼溅（3DGS）基元，该基元在n维空间中拟合样本的邻域，且在优化过程中既不使用光度损失也不使用可微光栅化器。正交Procrustes目标对基元中心施加“尽可能刚性”风格的先验，协方差项对每个基元进行缩放和定向，方向项则对相邻基元进行对齐。协方差目标和损失权重取决于分析师所选的模式。我们描述并评估了两种模式，分别针对一维轨迹和二维曲面。在分子动力学轨迹（摘要在此处截断）……

    arXiv:2605.17011v2 Announce Type: replace-cross  Abstract: Dimensionality reduction maps high-dimensional data into 2D or 3D spaces for visual inspection, but drawing each sample as a discrete point leaves gaps along sparsely sampled structures, and a point carries no information about the geometry of its neighborhood. We present Topo-GS, a representation layer that replaces each point of an existing 3D projection with a 3D Gaussian Splatting (3DGS) primitive fitted to the sample's neighborhood in the $n$-dimensional space, with no photometric loss and no differentiable rasterizer in the optimization. Orthogonal Procrustes targets enforce an As-Rigid-As-Possible-style prior on the centers, a covariance term scales and orients each primitive, and an orientation term aligns neighboring primitives. The covariance target and the loss weights depend on a regime chosen by the analyst. We describe and evaluate two regimes, for 1D trajectories and 2D surfaces. On a molecular-dynamics trajector
    
[^327]: 神经点形式

    Neural Point-Forms

    [https://arxiv.org/abs/2605.15524](https://arxiv.org/abs/2605.15524)

    提出了神经点形式（NPFs），通过环境特征方向的高阶组合学习点云的外蕴几何，无需单纯复形等结构，预处理后随点数线性扩展，并可高效一致地直接在点云上比较学习到的k-形式。

    

    在流形假设下，科学点云采样自共享的高维特征空间中的子流形，其坐标编码了不同的观测量。我们提出了神经点形式（Neural Point-Forms, NPFs），这是一种通过环境特征方向的高阶组合从这种外蕴几何中学习的方法。在光滑设定下，环境微分k-形式通过其限制到子流形上的内积来探测高阶切触结构。利用扩散几何，我们开发了一种高效且一致的估计器，可直接在点云上比较学习到的k-形式。与通过单纯复形等结构编码点的高阶组合的方法不同，NPFs是无复形的，预处理后在点数量上呈线性而非组合级扩展。我们在合成设置中展示了NPFs的几何可解释性。

    arXiv:2605.15524v2 Announce Type: replace-cross  Abstract: Under the manifold hypothesis, scientific point clouds sample submanifolds of shared, high-dimensional feature spaces whose coordinates encode distinct observables. We introduce \emph{Neural Point-Forms} (NPFs), an approach to learning from this extrinsic geometry through higher-order combinations of \emph{ambient feature directions}. In the smooth setting, ambient differential $k$-forms probe higher-order tangency structure through inner products of their restrictions to submanifolds. Leveraging diffusion geometry, we develop an efficient, consistent estimator for comparing learned $k$-forms directly on point clouds. Unlike methods that encode higher-order combinations of \emph{points} through structures such as simplicial complexes, NPFs are \emph{complex-free}, scaling linearly rather than combinatorially in the number of points after preprocessing. We illustrate the geometric interpretability of NPFs in synthetic settings a
    
[^328]: 模拟射频计算：基于MU-MIMO系统的节能边缘人工智能新范式

    Analog RF Computing: A New Paradigm for Energy-Efficient Edge AI Over MU-MIMO Systems

    [https://arxiv.org/abs/2605.14331](https://arxiv.org/abs/2605.14331)

    本文提出模拟射频计算新范式，利用基站广播权重编码波形与客户端无源混频器实现超低能耗的矩阵-向量乘法，为MU-MIMO系统下的节能边缘AI推理设计了以计算为中心的物理层。

    

    现代边缘设备日益依赖神经网络来实现智能应用。然而，基于传统数字计算的边缘推理需要大量的内存和能耗。在模拟射频（RF）计算中，基站（BS）对神经网络的权重进行编码，并将射频波形广播给客户端。每个客户端复用其无源混频器，将接收到的权重编码波形与本地生成的输入编码波形相乘。这使得无线接收器能够以超低能耗执行矩阵-向量乘法（MVM），而矩阵-向量乘法在边缘推理中占据了大部分计算负担。与为通信优化的传统下行链路传输不同，模拟射频计算需要一种以计算为中心的物理层，它同时控制模拟矩阵-向量乘法的精度和推理的能耗。基于此动机，本文……

    arXiv:2605.14331v3 Announce Type: replace-cross  Abstract: Modern edge devices increasingly rely on neural networks for intelligent applications. However, conventional digital computing-based edge inference requires substantial memory and energy consumption. In analog radio frequency (RF) computing, a base station (BS) encodes the weights of the neural networks and broadcasts the RF waveforms to the clients. Each client reuses its passive mixer to multiply the received weight-encoded waveform with a locally generated input-encoded waveform. This enables wireless receivers to perform the matrix-vector multiplications (MVMs) that account for most of the computation burden in edge inference with ultra-low energy consumption. Unlike conventional downlink transmissions which are optimized for communications, analog RF computing requires a computing-centric physical layer that controls both the analog MVM accuracy and the energy consumption for inference. Motivated by this, in this paper, we
    
[^329]: 基于混合梯度的离散-连续混合动作空间策略优化

    Policy Optimization in Hybrid Discrete-Continuous Action Spaces via Mixed Gradients

    [https://arxiv.org/abs/2605.14297](https://arxiv.org/abs/2605.14297)

    提出混合梯度策略优化（MGPO），在可微分模拟器光滑处进行反向传播，并结合路径梯度与得分函数梯度构成无偏混合梯度估计器，从而解决混合离散-连续动作空间强化学习中的梯度质量问题。

    

    我们研究混合离散-连续动作空间中的强化学习，例如离散分量选择一个模式（或索引）、连续分量在该模式内进行优化的设置——这种结构在机器人、控制和运筹问题中十分常见。标准的无模型策略梯度方法依赖于得分函数估计器，在高维设置中存在严重的信用分配问题，导致梯度质量较差。另一方面，可微分仿真通过在模拟器中进行反向传播，在很大程度上规避了这些问题，但离散动作或非光滑动力学的存在会产生有偏或无信息量的梯度。为解决这一问题，我们提出了混合梯度策略优化（MGPO），它在光滑性允许的情况下通过模拟器进行反向传播，使用一种结合路径梯度和得分函数梯度的混合梯度估计器，同时保持无偏性。我们还展示（原文在此处截断）……

    arXiv:2605.14297v2 Announce Type: replace-cross  Abstract: We study reinforcement learning in hybrid discrete-continuous action spaces, such as settings where the discrete component selects a regime (or index) and the continuous component optimizes within it -- a structure common in robotics, control, and operations problems. Standard model-free policy gradient methods rely on score-function (SF) estimators and suffer from severe credit-assignment issues in high-dimensional settings, leading to poor gradient quality. On the other hand, differentiable simulation largely sidesteps these issues by backpropagating through a simulator, but the presence of discrete actions or non-smooth dynamics yields biased or uninformative gradients. To address this, we propose Mixed Gradient Policy Optimization (MGPO), which backpropagates through the simulator wherever smoothness permits, using a mixed gradient estimator that combines pathwise and SF gradients while maintaining unbiasedness. We also sho
    
[^330]: 基于逆强化学习的多目标约束推断

    Multi-Objective Constraint Inference using Inverse reinforcement learning

    [https://arxiv.org/abs/2605.06951](https://arxiv.org/abs/2605.06951)

    提出了一种多目标约束推断框架MOCI，能够从追求不同目标的异构专家轨迹中联合提取共享约束与个体偏好，有效建模多样化甚至冲突的专家行为，并显著优于现有基线方法。

    

    约束推断被广泛认为是通过观察专家演示来使强化学习智能体与安全边界和操作准则保持一致的关键方法。然而，现有方法通常假设演示是同质的（即由单一专家或具有相同目标的多个专家生成），它们捕获个体偏好的能力有限，并且常常存在计算效率低下的问题。在本文中，我们提出了多目标约束推断（MOCI），这是一个新颖的框架，旨在从多个专家追求不同目标的异构专家轨迹中联合提取共享约束和个体偏好。MOCI能够有效地对多样化且可能相互冲突的行为进行建模和学习。实证评估表明，MOCI显著优于现有基线方法，实现了更高的预测性能，并保持了计算效率。

    arXiv:2605.06951v2 Announce Type: replace  Abstract: Constraint inference is widely considered essential to align reinforcement learning agents with safety boundaries and operational guidelines by observing expert demonstrations. However, existing approaches typically assume homogeneous demonstrations (i.e., generated by a single expert or multiple experts with identical objectives). They also have limited ability to capture individual preferences and often suffer from computational inefficiencies. In this paper, we introduce Multi-Objective Constraint Inference (MOCI), a novel framework designed to jointly extract shared constraints and individual preferences from heterogeneous expert trajectories, where multiple experts pursue different objectives. MOCI effectively models and learns from diverse, and potentially conflicting, behaviors. Empirical evaluations demonstrate that MOCI significantly outperforms existing baselines, achieving improved predictive performance, and maintaining c
    
[^331]: 双曲概念瓶颈模型

    Hyperbolic Concept Bottleneck Models

    [https://arxiv.org/abs/2605.06440](https://arxiv.org/abs/2605.06440)

    该论文提出双曲概念瓶颈模型，将概念激活重新表述为双曲空间中蕴含锥的非对称几何包含关系，无需额外监督即可产生稀疏且符合语义层次结构的概念激活，从而克服了传统概念瓶颈模型忽略概念层次性的缺陷。

    

    概念瓶颈模型（CBMs）已成为一种流行的方法，通过将分类器的输入约束为一组人类可理解的概念，来实现神经网络的可解释性。尽管有效，但现有模型将概念嵌入在平坦的欧几里得空间中，将它们视为独立、正交的维度。然而，概念实际上是高度结构化的，并以语义层次的方式进行组织。为了解决这种不匹配，我们提出了双曲概念瓶颈模型，这是一个事后框架，通过将概念激活重新表述为双曲空间中的非对称几何包含关系，使概念瓶颈扎根于这种层次结构之中。我们不是将蕴含锥作为预训练阶段的惩罚项，而是证明它们编码了一种自然的测试时激活信号：概念蕴含锥内的包含裕度能够产生稀疏的、具有层次感知能力的激活，而无需任何额外的监督或学习模块。我们进一步引入了一种自适应……（摘要在此处被截断）

    arXiv:2605.06440v3 Announce Type: replace  Abstract: Concept Bottleneck Models (CBMs) have become a popular approach to enable interpretability in neural networks by constraining classifier inputs to a set of human-understandable concepts. While effective, current models embed concepts in flat Euclidean space, treating them as independent, orthogonal dimensions. Concepts, however, are highly structured and organized in semantic hierarchies. To resolve this mismatch, we propose Hyperbolic Concept Bottleneck Models (HypCBM), a post-hoc framework that grounds the bottleneck in this structure by reformulating concept activation as asymmetric geometric containment in hyperbolic space. Rather than treating entailment cones as a pre-training penalty, we show they encode a natural test-time activation signal: the margin of inclusion within a concept's entailment cone yields sparse, hierarchy-aware activations without any additional supervision or learned modules. We further introduce an adapti
    
[^332]: 一种面向守恒律的鲁棒上下文模型：通过循环视觉变换器将上下文注入通量神经算子

    A Robust In-Context Model for Conservation Laws: Injecting Context into Flux Neural Operators via Recurrent Vision Transformers

    [https://arxiv.org/abs/2605.05488](https://arxiv.org/abs/2605.05488)

    本文提出了一种通过循环视觉变换器将上下文注入通量神经算子的超网络架构，能够在无需显式方程的情况下鲁棒地求解各类守恒律，并保持长期预测优势。

    

    arXiv:2605.05488v2 公告类型：替换 摘要：我们提出了一种架构，该架构增强了通量神经算子（Flux NO），它将经典有限体积法（FVM）与神经算子相结合，并加入了基于ViT的上下文注入。我们的模型被构建为超网络：它在有限时间窗口内提取解动态，用循环视觉变换器对其进行编码，并生成上下文条件神经算子的参数。这使得模型能够在不显式访问控制方程或偏微分方程系数的情况下推断并求解守恒律。实验表明，所提出的方法保留了Flux NO相对于标准神经算子的鲁棒性、泛化能力和长时间预测优势，同时在一系列广泛的守恒系统（包括未见过的通量）中提供可靠的数值解。我们的代码可在 https://github.com/xx257xx/CONTEXT_FLUX_NO 获取。

    arXiv:2605.05488v2 Announce Type: replace  Abstract: We propose an architecture that augments the Flux Neural Operator (Flux NO), which combines the classical finite volume method (FVM) with neural operators, with ViT-based context injection. Our model is formulated as a hypernetwork: it extracts solution dynamics over a finite temporal window, encodes them with a recurrent Vision Transformer, and generates the parameters of a context-conditioned neural operator. This enables the model to infer and solve conservation laws without explicit access to the governing equation or PDE coefficients. Experimentally, we show that the proposed method preserves the robustness, generalization ability, and long-time prediction advantages of Flux NO over standard neural operators, while delivering reliable numerical solutions across a broad range of conservative systems, including previously unseen fluxes. Our code is available at https://github.com/xx257xx/CONTEXT_FLUX_NO.
    
[^333]: 动态藤Copula：检测与量化时变的多变量相关性

    Dynamic Vine Copulas: Detecting and Quantifying Time-Varying Multivariate Dependence

    [https://arxiv.org/abs/2605.03061](https://arxiv.org/abs/2605.03061)

    提出动态藤Copula（DVC）方法，通过在固定藤结构的每条边上建模随时间变化的配对Copula来检测和量化时变的多变量相关性，在模拟突变场景中其样本外预测性能优于广义可加藤模型和密集高斯动态模型。

    

    多变量之间的相关性即使在秩相关保持不变的情况下也可能发生变化，且不同的变量对可能在不同时间发生变化。我们通过将固定的藤结构（vine structure）与每条边上配对Copula的时间模型相结合，定义了动态藤Copula（DVC）。我们以两种方式估计这些随时间变化的边路径：DVC-smooth（平滑版）让参数随时间变化，同时每条边保留一个Copula族；DVC-switch（切换版）则选择一个Copula族或独立状态的序列，并通过惩罚项抑制频繁变化。在涵盖六种相关性机制的240个模拟数据集上，经验证选择的DVC在两种训练规模下的全部四个突变场景中，均取得了比所实现的广义可加藤模型和密集高斯动态模型更高的平均留存对数分数。当各条边在不同时间变得活跃时，特定边的调度方案改进了预测效果；而在变化发生时，共享机制模型可能表现更好。

    arXiv:2605.03061v3 Announce Type: replace-cross  Abstract: Multivariate dependence can change even when rank correlations remain constant, and different pairs of variables may change at different times. We define a dynamic vine copula (DVC) by combining a fixed vine structure with a temporal model for the pair copula on each edge. We estimate these edge paths in two ways. DVC-smooth varies parameters over time while retaining one copula family per edge. DVC-switch selects a sequence of copula families or independence states, with penalties that discourage frequent changes. Across 240 simulated datasets spanning six dependence regimes, validation-selected DVC achieved higher mean held-out log scores than the implemented generalized additive vine and dense Gaussian dynamics in all four abrupt-change scenarios at both training sizes. Edge-specific schedules improved prediction when edges became active at different times, whereas shared-regime models could perform better when changes occur
    
[^334]: KAN 需要关注曲率：面向组合平滑性的惩罚项

    KANs need curvature: penalties for compositional smoothness

    [https://arxiv.org/abs/2605.02190](https://arxiv.org/abs/2605.02190)

    针对 KAN 激活函数的虚假高曲率振荡问题，在全部激活函数上施加曲率惩罚通常能同时降低测试误差、改善导数拟合并显著提升函数平滑性，效果优于权重衰减等通用正则化方法。

    

    Kolmogorov-Arnold 网络（KAN）通过可学习的单变量激活函数来构建模型，这一设计旨在兼顾精度与可解释性。然而，拟合效果良好的 KAN 的激活函数往往会出现虚假的高曲率振荡，使其难以解读，而标准正则化惩罚并未针对这一问题。本文表明，对整个 KAN 激活函数施加曲率惩罚，通常可以降低在真实数据与合成数据上的测试误差，使拟合出的导数明显更接近目标的真实导数，并使拟合函数更加平滑，尤其是在未加惩罚的 KAN 最为粗糙之处，例如更深的网络中。这些改进超越了权重衰减等通用正则化方法所能带来的效果。平滑激活函数的惩罚通常还能同时提升精度，这一事实进一步强化了 KAN 在科学机器学习领域的应用价值——在该领域中，预测能力与科学洞察同等重要。

    arXiv:2605.02190v2 Announce Type: replace  Abstract: Kolmogorov-Arnold networks (KANs) build models from learnable univariate activation functions, a design meant to combine accuracy with interpretability. However, the activations of well-fitting KANs tend to exhibit spurious high-curvature oscillations that make them hard to read, and standard regularization penalties do not target this. Here we show that a curvature penalty on the full KAN activation usually lowers test error on real and synthetic data, brings fitted derivatives substantially closer to the target's, and makes the fitted functions far smoother, especially where unpenalized KANs are roughest, such as in deeper networks. These gains go beyond those achieved by generic regularizers such as weight decay. That the penalty which smooths the activations usually also improves accuracy strengthens the case for KANs in scientific machine learning, where both prediction and insight matter.
    
[^335]: DPrivBench：基准测试大语言模型对差分隐私的推理能力

    DPrivBench: Benchmarking LLMs' Reasoning for Differential Privacy

    [https://arxiv.org/abs/2604.15851](https://arxiv.org/abs/2604.15851)

    该论文提出DPrivBench基准来评估大语言模型对差分隐私保证的推理能力，实验发现最强模型虽能处理教科书级机制，但所有模型在面对高级DP算法时均表现不佳。

    

    差分隐私（DP）在保护数据隐私方面有着广泛的应用，但设计和验证DP算法需要专家级的推理能力，这给非专业从业者设置了很高的门槛。先前的工作要么依赖于需要大量领域专业知识的专业验证语言，要么仍处于半自动化状态，需要人工参与指导。在这项工作中，我们研究大语言模型（LLM）是否能够自动化DP推理。我们提出了DPrivBench，这是一个基准测试，其中每个实例要求判断一个函数或算法是否在给定假设下满足特定的DP保证。该基准经过精心设计，涵盖了广泛的DP主题，跨越多个难度级别，并通过简单的模式匹配来防止捷径推理。实验表明，虽然最强的模型能够很好地处理教科书式机制，但所有模型在面对高级算法时均存在困难……

    arXiv:2604.15851v4 Announce Type: replace-cross  Abstract: Differential privacy (DP) has a wide range of applications for protecting data privacy, but designing and verifying DP algorithms requires expert-level reasoning, creating a high barrier for non-expert practitioners. Prior works either rely on specialized verification languages that demand substantial domain expertise or remain semi-automated and require human-in-the-loop guidance. In this work, we investigate whether large language models (LLMs) can automate DP reasoning. We introduce DPrivBench, a benchmark in which each instance asks whether a function or algorithm satisfies a stated DP guarantee under specified assumptions. The benchmark is carefully designed to cover a broad range of DP topics, span diverse difficulty levels, and resist shortcut reasoning through trivial pattern matching. Experiments show that while the strongest models handle textbook mechanisms well, all models struggle with advanced algorithms, revealin
    
[^336]: 时变动态下基于模型的强化学习控制

    Model-Based Reinforcement Learning for Control under Time-Varying Dynamics

    [https://arxiv.org/abs/2604.02260](https://arxiv.org/abs/2604.02260)

    针对时变动态系统的控制问题，提出了一种具有自适应数据缓冲机制的乐观式基于模型的强化学习算法，通过限制过时数据的影响维持不确定性校准，并给出了动态遗憾保证。

    

    基于学习的控制方法通常假设系统动态是平稳的，但由于漂移、磨损或运行条件的变化，这一假设在现实系统中经常被违反。我们研究了时变动态下的强化学习控制问题。我们考虑了一个持续式基于模型的强化学习设置，其中智能体反复学习并控制一个其转移动态随回合不断演化的动态系统。我们在频率学派的变差预算假设下，利用高斯过程动态模型对该问题进行了分析。我们的分析表明，持续的非平稳性要求显式限制过时数据的影响，以保持校准良好的不确定性估计以及有意义的动态遗憾保证。基于这些见解，我们提出了一种实用的乐观式基于模型的强化学习算法，该算法具有自适应数据缓冲机制，并在连续控制基准上展示了性能的改进。

    arXiv:2604.02260v2 Announce Type: replace  Abstract: Learning-based control methods typically assume stationary system dynamics, an assumption often violated in real-world systems due to drift, wear, or changing operating conditions. We study reinforcement learning for control under time-varying dynamics. We consider a continual model-based reinforcement learning setting in which an agent repeatedly learns and controls a dynamical system whose transition dynamics evolve across episodes. We analyze the problem using Gaussian process dynamics models under frequentist variation-budget assumptions. Our analysis shows that persistent non-stationarity requires explicitly limiting the influence of outdated data to maintain calibrated uncertainty and meaningful dynamic regret guarantees. Motivated by these insights, we propose a practical optimistic model-based reinforcement learning algorithm with adaptive data buffer mechanisms and demonstrate improved performance on continuous control bench
    
[^337]: 用于高效配体结合位点预测的高斯动态注意力

    Gaussian Dynamic Attention for Efficient Ligand Binding Site Prediction

    [https://arxiv.org/abs/2603.19817](https://arxiv.org/abs/2603.19817)

    本文提出高斯动态注意力（GDA）模块，通过自适应核动态学习蛋白质局部特征分布，高效且准确地预测配体结合位点。

    

    准确预测给定蛋白质上配体可结合的位点，是基于结构的计算药物发现中的关键步骤。等变图神经网络（GNN）作为当前最先进（SOTA）的方法，通常采用点积注意力机制，忽略了将结合位点与蛋白质表面其他区域区分开来的邻近残基组成变化。我们提出了高斯动态注意力（GDA）模块，这是一种与骨干网络无关的注意力机制，具有自适应核，能够通过结合位点特有的局部特征分布来识别它们。GDA在每一层都会在学习到的表示空间中动态计算邻域统计量，将局部方差作为自适应带宽参数，并配有可学习的逐头温度，使每个蛋白质区域能够确定其自身上下文相关的重要性。我们证明GDA是一个区别于点积注意力的独立算子……（摘要在此处截断）

    arXiv:2603.19817v2 Announce Type: replace  Abstract: Accurate prediction of the binding sites of a given protein, to which ligands can bind, is a critical step in structure-based computational drug discovery. Equivariant Graph Neural Networks (GNNs), being the state-of-the-art (SOTA) approaches, often implement dot-product attention, disregarding the compositional variation in the neighboring residues that distinguishes the binding sites from the rest of the protein surface. We introduce the Gaussian Dynamic Attention (GDA) module, a backbone-agnostic attention mechanism with adaptive kernels that recognize binding sites through their characteristic local feature distributions. GDA dynamically computes neighborhood statistics in a learned representation space at each layer, using local variance as an adaptive bandwidth parameter with learnable per-head temperature, enabling each protein region to determine its own context-specific importance. We prove GDA is a distinct operator from do
    
[^338]: 神经偏微分方程求解器的严格误差认证：从经验残差到解的保证

    Rigorous Error Certification for Neural PDE Solvers: From Empirical Residuals to Solution Guarantees

    [https://arxiv.org/abs/2603.19165](https://arxiv.org/abs/2603.19165)

    该论文的核心贡献是建立了将残差控制与解空间误差联系起来的泛化界，证明当神经逼近位于解空间紧子集内时，残差误差趋于零可保证收敛到真实解，从而为神经偏微分方程求解器提供了严格的误差认证。

    

    偏微分方程的不确定性量化传统上建立在离散化理论基础上，其解误差通过网格/格点细化来控制。物理信息神经网络（PINN）从根本上偏离了这一范式：它们通过在配点上最小化残差损失来逼近解，这引入了来自优化、采样、表示和过拟合的新误差来源。因此，解空间中的泛化误差仍然是一个悬而未决的问题。我们的主要理论贡献建立了将残差控制与解空间误差联系起来的泛化界。我们证明，当神经逼近位于解空间的紧子集内时，残差误差趋于零即可保证收敛到真实解。我们推导了确定性和概率性的收敛结果，并提供了将残差、边界和初始（条件误差转化为可认证的泛化界）

    arXiv:2603.19165v2 Announce Type: replace  Abstract: Uncertainty quantification for partial differential equations is traditionally grounded in discretization theory, where solution error is controlled via mesh/grid refinement. Physics-informed neural networks fundamentally depart from this paradigm: they approximate solutions by minimizing residual losses at collocation points, introducing new sources of error arising from optimization, sampling, representation, and overfitting. As a result, the generalization error in the solution space remains an open problem. Our main theoretical contribution establishes generalization bounds that connect residual control to solution-space error. We prove that when neural approximations lie in a compact subset of the solution space, vanishing residual error guarantees convergence to the true solution. We derive deterministic and probabilistic convergence results and provide certified generalization bounds translating residual, boundary, and initial
    
[^339]: LLM-MINE：基于大语言模型的临床笔记中阿尔茨海默病及相关痴呆表型挖掘

    LLM-MINE: Large Language Model based Alzheimer's Disease and Related Dementias Phenotypes Mining from Clinical Notes

    [https://arxiv.org/abs/2603.13673](https://arxiv.org/abs/2603.13673)

    本文提出LLM-MINE框架，利用大语言模型从临床笔记中自动提取阿尔茨海默病及相关痴呆（ADRD）表型，并验证了这些表型在队列区分和无监督疾病分期中的有效性。

    

    从电子健康记录（EHR）中准确提取阿尔茨海默病及相关痴呆（ADRD）表型对于早期检测和疾病分期至关重要。然而，这些信息通常嵌入在非结构化的文本数据而非表格数据中，难以准确提取。因此，我们提出了LLM-MINE，一个基于大语言模型的表型挖掘框架，用于从临床笔记中自动提取ADRD表型。使用两个专家定义的表型列表，我们通过检验提取的表型在不同队列间的统计显著性及其在无监督疾病分期中的实用性来对其进行评估。卡方分析证实了各队列间的表型差异具有统计学意义，其中记忆障碍是最强的判别因子。使用组合表型列表的少样本提示实现了最佳的聚类性能（ARI=0.290，NMI=0.232），充分（注：原文摘要在此处被截断）

    arXiv:2603.13673v3 Announce Type: replace  Abstract: Accurate extraction of Alzheimer's Disease and Related Dementias (ADRD) phenotypes from electronic health records (EHR) is critical for early-stage detection and disease staging. However, this information is usually embedded in unstructured textual data rather than tabular data, making it difficult to be extracted accurately. We therefore propose LLM-MINE, a Large Language Model-based phenotype mining framework for automatic extraction of ADRD phenotypes from clinical notes. Using two expert-defined phenotype lists, we evaluate the extracted phenotypes by examining their statistical significance across cohorts and their utility for unsupervised disease staging. Chi-square analyses confirm statistically significant phenotype differences across cohorts, with memory impairment being the strongest discriminator. Few-shot prompting with the combined phenotype lists achieves the best clustering performance (ARI=0.290, NMI=0.232), substanti
    
[^340]: 用于高分辨率PM2.5预测的跨分辨率注意力网络

    Cross-Resolution Attention Network for High-Resolution PM2.5 Prediction

    [https://arxiv.org/abs/2603.11725](https://arxiv.org/abs/2603.11725)

    CRAN-PM通过双分支视觉Transformer和非对称的细查询-粗键值跨分辨率注意力桥接，使注意力计算成本仅随局部图块数量线性增长，从而在单块GPU上以1.4至2.0秒生成覆盖整个大陆2900万像素的1公里分辨率PM2.5预测。

    

    在整个大陆范围内以1公里分辨率预测每日细颗粒物（PM2.5）难以规模化，因为单一的欧洲网格包含2900万个像素，使得密集自注意力机制难以实现。我们提出了CRAN-PM，这是一个双分支视觉Transformer，其核心是一个非对称的“细查询-粗键值”跨分辨率注意力桥接结构。全局编码器每天对25公里分辨率的气象和化学场运行一次，生成共享的大陆级键值上下文，而独立的局部编码器提取1公里分辨率的图块查询，这些查询会关注该全局表示。由于注意力成本随局部图块数量线性增长，而非随大陆像素数量二次方增长，该模型在单块AMD MI250X GPU上能在1.4至2.0秒内生成完整的2900万像素预测，同时保留原生的1公里空间细节。在该桥接结构中，方向性风场对齐偏置作为精确的指数重加权机制……（原文摘要在此处截断）

    arXiv:2603.11725v2 Announce Type: replace-cross  Abstract: Predicting daily fine particulate matter (PM2.5) at 1 km resolution across an entire continent is difficult to scale because a single European grid contains 29 million pixels, making dense self-attention intractable. We introduce CRAN-PM, a dual-branch Vision Transformer built around an asymmetric fine-queries-coarse cross-resolution attention bridge. A global encoder runs once per day on 25 km meteorological and chemical fields to produce a shared continental key-value context, while independent local encoders extract 1 km tile queries that attend to that global representation. Because attention cost grows linearly with the number of local tiles rather than quadratically with continental pixel count, the model generates a full 29-million-pixel forecast in 1.4 to 2.0 s on a single AMD MI250X GPU while preserving native 1 km spatial detail. Within the bridge, a directional wind-alignment bias acts as an exact exponential reweigh
    
[^341]: 面向因果基础模型的干预时间序列先验

    Interventional Time Series Priors for Causal Foundation Models

    [https://arxiv.org/abs/2603.11090](https://arxiv.org/abs/2603.11090)

    提出CausalTimePrior框架，通过生成包含配对观测与干预数据的合成时序结构因果模型，首次使先验数据拟合网络（PFN）能够在时间序列上进行上下文内因果效应估计，为时间序列因果基础模型的发展奠定基础。

    

    先验数据拟合网络（PFNs）已成为表格数据因果推断的强大基础模型，但其在时间序列领域的扩展仍受到限制，原因在于缺乏能够提供干预目标的合成数据生成器。现有的时间序列基准只能生成带有真实因果图的观测数据，却缺少训练因果基础模型所必需的干预数据。为解决这一问题，我们提出了CausalTimePrior——一个用于生成带有配对观测与干预时间序列的合成时序结构因果模型（TSCMs）的原则性框架。我们的先验支持可配置的因果图结构、非线性自回归机制、机制切换动态以及多种干预类型（硬干预、软干预、时变干预）。我们证明了在CausalTimePrior上训练的PFN可以在保留的TSCMs上进行上下文内因果效应估计，为构建时间序列因果基础模型开辟了一条道路。

    arXiv:2603.11090v3 Announce Type: replace  Abstract: Prior-data fitted networks (PFNs) have emerged as powerful foundation models for tabular causal inference, yet their extension to time series remains limited by the absence of synthetic data generators that provide interventional targets. Existing time series benchmarks generate observational data with ground-truth causal graphs but lack the interventional data required for training causal foundation models. To address this, we propose \textbf{CausalTimePrior}, a principled framework for generating synthetic temporal structural causal models (TSCMs) with paired observational and interventional time series. Our prior supports configurable causal graph structures, nonlinear autoregressive mechanisms, regime-switching dynamics, and multiple intervention types (hard, soft, time-varying). We demonstrate that PFNs trained on CausalTimePrior can perform in-context causal effect estimation on held-out TSCMs, establishing a pathway toward fou
    
[^342]: 超越对象发现的对象中心模型评估

    Evaluating Object-Centric Models beyond Object Discovery

    [https://arxiv.org/abs/2602.07532](https://arxiv.org/abs/2602.07532)

    该论文提出使用指令微调的视觉语言模型（VLM）作为评估器，构建了超越传统对象发现的统一评估框架，能够联合评估对象中心模型的定位能力与表示有用性。

    

    对象中心学习（OCL）旨在学习结构化的场景表示，以支持组合泛化能力和对分布外（OOD）数据的鲁棒性。然而，OCL模型往往并未针对这些目标进行评估。相反，大多数先前的工作仅通过对象发现和简单推理任务（例如通过图像分类探测表示）来评估OCL模型。我们指出了现有基准测试的两个局限性：（1）它们对OCL模型表示有用性提供的洞察有限；（2）定位能力和表示有用性使用相互割裂的指标进行评估。为了解决（1），我们使用指令微调的视觉语言模型（VLM）作为评估器，实现了跨多种VQA数据集的可扩展基准测试，以衡量VLM利用OCL表示进行复杂推理任务的效果。为了解决（2），我们引入了一个统一的评估任务和指标，可以联合评估定位能力……

    arXiv:2602.07532v2 Announce Type: replace-cross  Abstract: Object-centric learning (OCL) aims to learn structured scene representations that support compositional generalization and robustness to out-ofdistribution (OOD) data. However, OCL models are often not evaluated regarding these goals. Instead, most prior work focuses on evaluating OCL models solely through object discovery and simple reasoning tasks, such as probing the representation via image classification. We identify two limitations in existing benchmarks: (1) They provide limited insights on the representation usefulness of OCL models, and (2) localization and representation usefulness are assessed using disjoint metrics. To address (1), we use instruction-tuned VLMs as evaluators, enabling scalable benchmarking across diverse VQA datasets to measure how well VLMs leverage OCL representations for complex reasoning tasks. To address (2), we introduce a unified evaluation task and metric that jointly assess localization (wh
    
[^343]: 哪种提示词适用于哪种查询？通过估计提示词的因果效应来治理生成式AI系统

    Which Prompt for Which Query? Estimating the Causal Effect of Prompts to Govern Generative AI Systems

    [https://arxiv.org/abs/2602.01711](https://arxiv.org/abs/2602.01711)

    该论文提出因果提示优化（CPO）方法，利用文本嵌入上的双重机器学习估计各提示词相对于基线的因果效应，从而无需对每个候选提示词都运行模型即可为新查询推荐最佳提示词，在数学推理、可视化和数据分析基准上取得最高总体准确率。

    

    组织机构通过提示词来引导生成式AI系统，然而效果最佳的提示词因查询而异，找到最佳提示词通常需要对每个候选提示词都运行一遍模型。我们开发了因果提示优化（CPO），这是一种用于治理提示词的设计产物，使组织能够衡量提示词变更带来的效果、决定部署哪个提示词，并证明相关投资的合理性。基于对一组查询上各提示词的一次性受控比较，CPO使用因果效应估计——具体来说是在文本嵌入上应用双重机器学习——来学习每种提示词相对于基线提示词对各类查询性能的改变程度。随后，它无需对每个候选提示词都运行任务模型，即可为新查询对候选提示词进行排序。在数学推理、可视化和数据分析的基准测试中，CPO取得了最高的总体准确率，其中在最难的数据分析查询上增益最为明显（摘要至此处截断）。

    arXiv:2602.01711v2 Announce Type: replace  Abstract: Organizations steer generative AI systems through prompts, yet the prompt that works best differs from one query to the next, and finding it usually requires running the model on every candidate. We develop Causal Prompt Optimization (CPO), a design artifact for governing prompts that lets an organization measure what a prompt change does, decide which prompt to deploy, and justify the investment. From a one-time controlled comparison of prompts on a set of queries, CPO uses causal effect estimation, specifically Double Machine Learning on text embeddings, to learn how much each prompt changes performance relative to a baseline prompt for each kind of query. It then ranks new candidate prompts for a query without running the task model on each one. On benchmarks in mathematical reasoning, visualization, and data analytics, CPO attains the highest overall accuracy, with its clearest gain on the hardest data-analytics queries, where it
    
[^344]: TT-FSI：基于张量列车（Tensor-Train）的可扩展忠实Shapley交互计算

    TT-FSI: Scalable Faithful Shapley Interactions via Tensor-Train

    [https://arxiv.org/abs/2601.01903](https://arxiv.org/abs/2601.01903)

    提出TT-FSI框架，利用张量列车将FSI算子表示为紧凑的结构化形式，其秩仅随特征维度线性增长，从而突破组合瓶颈，实现精确且可并行的高维Shapley交互计算。

    

    忠实Shapley交互（Faithful Shapley Interaction, FSI）为特征组如何共同影响模型预测提供了有原则的解释。然而，随着特征维度的增长，精确的FSI计算仍然代价高昂，限制了其在中等维度以上场景中的实际应用。我们提出了TT-FSI，一个从联盟值（coalition values）计算FSI分数的精确张量列车框架。通过将值函数评估与算子合成解耦，TT-FSI严格解决了FSI算子应用中的组合瓶颈，将其表示为紧凑且结构化的张量列车形式。对于固定的交互阶数，张量列车的秩仅随特征维度线性增长，从而降低了直接FSI评估的多项式开销，并支持高效的并行执行。在测试的维度扫描（直至d=20）以及d=14处的交互阶数扫描中，默认的TT-FSI（GPU）实现保持了单实例算子应用的……

    arXiv:2601.01903v2 Announce Type: replace  Abstract: Faithful Shapley Interaction (FSI) gives a principled account of how feature groups jointly influence a model prediction. However, exact FSI computation remains expensive as the feature dimension grows, limiting practical use beyond moderate-dimensional settings. We present TT-FSI, an exact tensor-train framework for computing FSI scores from coalition values. By decoupling value-function evaluation from operator synthesis, TT-FSI strictly resolves the combinatorial bottleneck of the FSI operator application, representing it as a compact, structured Tensor Train. For a fixed interaction order, the Tensor Train rank grows only linearly with the feature dimension, reducing the polynomial overhead of direct FSI evaluation and enabling efficient parallel execution. Across the tested dimension sweep through $d=20$ and the interaction-order sweep at $d=14$, the default TT-FSI (GPU) implementation kept single-instance operator-application l
    
[^345]: 主动且抗噪声的策略性感知机

    The Active and Noise-Tolerant Strategic Perceptron

    [https://arxiv.org/abs/2512.01783](https://arxiv.org/abs/2512.01783)

    该论文首次研究了针对会策略性操纵特征的分类对象进行主动学习的问题，提出了一种改进的感知机算法，能在抗噪声的同时以尽可能少的标签查询准确学习线性分类器。

    

    我们开创了对分类策略性主体的主动学习算法的研究。在招聘、招生和贷款决策等任务中，被分类的个体希望获得正面结果，并可以通过有限幅度的修改自身特征来实现这一目标。此时学习器只能观察到主体选择上报的特征，经典学习算法因此无法保证其原有性能。与此同时，标签的获取成本高昂，因为通常需要专家审核。主动学习通过让学习器有选择地查询标签来解决这一问题。我们的目标是设计主动且抗噪声的算法，在尽可能少的标签请求下准确分类策略性主体。核心难点在于如何在保留主动学习效率优势的同时应对策略性操纵。我们的主要成果是一种改进的感知机风格算法，用于在策略性环境中主动学习线性分类器。

    arXiv:2512.01783v3 Announce Type: replace  Abstract: We initiate the study of active learning algorithms for classifying strategic agents. In tasks such as hiring, admissions, and loan decisions, individuals being classified desire a positive outcome and can modify their features by a limited amount to achieve it. The learner may then observe only the features the agents choose to report, and classic learning algorithms fail to achieve their guarantees. At the same time, labels are costly, since they typically require expert review. Active learning addresses this by letting the learner selectively query labels. Our goal is to design active and noise-tolerant algorithms that classify strategic agents accurately using as few label requests as possible. The central difficulty is to account for strategic manipulation while preserving the efficiency gains of active learning.   Our main result is a modified Perceptron-style algorithm for actively learning linear separators in the strategic s
    
[^346]: OSBAD：面向电池应用的统计与机器学习异常检测方法开源基准

    OSBAD: An Open-Source Benchmark of Statistical and Machine-Learning Anomaly Detection Methods for Battery Applications

    [https://arxiv.org/abs/2511.01745](https://arxiv.org/abs/2511.01745)

    该研究提出了OSBAD开源基准，系统比较了15种统计、距离和无监督机器学习异常检测方法在电池应用中的表现，并通过物理与统计驱动的特征转换流程和基于迁移学习的贝叶斯优化超参数调优方案，提升了无监督异常检测的性能。

    

    电池安全在从消费电子产品到电动汽车和飞机等各类应用中至关重要，在这些场景下，未被检测到的异常可能引发安全隐患或造成代价高昂的停机。在本研究中，我们提出了OSBAD，作为电池应用中异常检测框架的开源基准。通过对涵盖统计方法、基于距离的方法和无监督机器学习方法在内的15种多样化算法进行基准测试，OSBAD实现了跨异构数据集的异常检测方法的系统化比较。此外，我们展示了基于物理与统计信息的特征转换工作流程如何通过将集体异常分解为点异常来增强异常的可分离性。为解决无监督异常检测中因标签不完整而导致的重大瓶颈，我们提出了一种基于迁移学习和回归预测的贝叶斯优化流程，以实现自动化的超参数调优。

    arXiv:2511.01745v2 Announce Type: replace-cross  Abstract: Battery safety is critical in applications ranging from consumer electronics to electric vehicles and aircraft, where undetected anomalies could trigger safety hazards or costly downtime. In this study, we present OSBAD as an open-source benchmark for anomaly detection frameworks in battery applications. By benchmarking 15 diverse algorithms encompassing statistical, distance-based, and unsupervised machine-learning methods, OSBAD enables a systematic comparison of anomaly detection methods across heterogeneous datasets. In addition, we demonstrate how a physics- and statistics-informed feature transformation workflow enhances anomaly separability by decomposing collective anomalies into point anomalies. To address a major bottleneck in unsupervised anomaly detection due to incomplete labels, we propose a Bayesian optimization pipeline that facilitates automated hyperparameter tuning based on transfer-learning and regression pr
    
[^347]: 面向Korteweg–de Vries（KdV）方程的保结构物理信息神经网络

    Structure-Preserving Physics-Informed Neural Network for the Korteweg--de Vries (KdV) Equation

    [https://arxiv.org/abs/2511.00418](https://arxiv.org/abs/2511.00418)

    本文提出一种保结构物理信息神经网络框架，通过将质量与哈密顿能量守恒嵌入损失函数并采用正弦激活函数，实现了对KdV方程物理一致且能量稳定的长期精确求解。

    

    物理信息神经网络（PINNs）为求解非线性偏微分方程（PDEs）提供了一个灵活的框架，然而传统实现方法在长期积分过程中往往无法保持关键的物理不变量。本文针对非线性Korteweg–de Vries（KdV）方程——非线性与色散波传播的典型模型——提出了一种保结构物理信息神经网络框架。所提出的方法将质量守恒和哈密顿能量守恒直接嵌入到损失函数中，确保了训练和预测全过程中的物理一致性与能量稳定性。与标准的基于tanh激活函数的PINNs不同，我们的方法采用正弦激活函数，增强了频谱表达能力，并能准确捕捉KdV孤子的振荡与色散特性。通过代表性案例研究——包括单孤子等情形……

    arXiv:2511.00418v3 Announce Type: replace  Abstract: Physics-Informed Neural Networks (PINNs) offer a flexible framework for solving nonlinear partial differential equations (PDEs), yet conventional implementations often fail to preserve key physical invariants during long-term integration. This paper introduces a \emph{structure-preserving PINN} framework for the nonlinear Korteweg--de Vries (KdV) equation, a prototypical model for nonlinear and dispersive wave propagation. The proposed method embeds the conservation of mass and Hamiltonian energy directly into the loss function, ensuring physically consistent and energy-stable evolution throughout training and prediction. Unlike standard \texttt{tanh}-based PINNs~\cite{raissi2019pinn,wang2022modifiedpinn}, our approach employs sinusoidal activation functions that enhance spectral expressiveness and accurately capture the oscillatory and dispersive nature of KdV solitons. Through representative case studies -- including single-soliton
    
[^348]: 为什么以及何时 Transformer 无法在上下文中进行时间序列预测？

    Why and When Do Transformers Fail to Forecast Time Series In-Context?

    [https://arxiv.org/abs/2510.09776](https://arxiv.org/abs/2510.09776)

    该论文从理论上揭示了 Transformer 在上下文时间序列预测中失败的根本原因——线性注意力对数据规模的响应与最优预测存在失配，导致单层模型超额风险为 $1/n$ 量级、$L$ 层模型下界为 $n^{-(3^L-1)/2}$ 量级，且随机尺度可能使超额风险无法随上下文长度增长而消失。

    

    尽管近期已有许多工作尝试将基于 Transformer 的大型语言模型应用于时间序列预测（TSF），该任务仍然具有挑战性。实证研究表明，即使是最强大的 Transformer 也常常无法超越更简单的线性模型，而造成这一差距的理论原因至今仍鲜为人知。我们发现了预测结果对数据规模响应方式上的失配：将所有过去值翻倍会使最优预测翻倍，但在我们的模型中，单层线性注意力的预测却会被放大八倍。为了逼近最优预测，注意力机制必须从窗口中估计并补偿数据尺度。对于高斯数据，单层模型在上下文长度为 $n$ 时产生的超额风险为 $1/n$ 量级，而 $L$ 层模型则被 $n^{-(3^L-1)/2}$ 量级的项所下界。随机尺度可能使超额风险始终占可预测方差的一个正比例，即使 $n$ 不断增长。在有界参数条件下，一个 softmax

    arXiv:2510.09776v2 Announce Type: replace-cross  Abstract: Time series forecasting (TSF) remains challenging despite recent efforts to adapt Transformer-based large language models to it. Empirical studies show that even powerful Transformers often fail to outperform simpler linear models, and the theoretical reasons for this gap remain poorly understood. We identify a mismatch in how forecasts respond to the scale of the data: doubling every past value doubles the optimal forecast but multiplies the forecast of one layer of linear attention in our model by eight. To approximate the optimal forecast, attention must estimate and compensate for the scale from the window. For Gaussian data, the resulting excess risk is of order $1/n$ for a single layer with context length $n$ and is bounded below by a term of order $n^{-(3^L-1)/2}$ for $L$ layers. A random scale can make the excess risk a positive fraction of the predictable variance even as $n$ grows. With bounded parameters, one softmax
    
[^349]: 用于机器人操作中时间感知策略学习的状态转移注意力

    State Transition Attention for Temporally-Aware Policy Learning in Robotic Manipulation

    [https://arxiv.org/abs/2510.00726](https://arxiv.org/abs/2510.00726)

    提出状态转移注意力，通过学习当前与过去观察之间的状态转移关系来重新加权注意力，使机器人操作策略在演示覆盖不足的困难场景下能够有效利用历史信息选择正确动作。

    

    模仿学习已被证明能够有效训练机器人操作策略，然而由此得到的策略往往在演示覆盖最少的情况下失败，例如从失败的抓取中恢复、在机械臂遮挡场景时进行操作，或执行高精度动作。在这些情况下，仅凭当前观察不足以选择正确的动作，因此策略应当依赖其历史信息。基于Transformer的策略中常用的标准注意力机制虽然可以访问过去的观察，但对当前观察与过去观察之间的关系没有明确的建模。我们提出状态转移注意力，这是一种注意力算子，它学习这些状态之间的关系，并利用它们在动作选择过程中对注意力进行重新加权。我们采用一种时间掩码训练方案，促使策略充分利用其历史信息，并证明STA可以在交叉注意力等多种场景中替代标准注意力机制。

    arXiv:2510.00726v3 Announce Type: replace-cross  Abstract: Imitation learning has proven effective for training robotic manipulation policies, yet the resulting policies tend to fail in the very situations that demonstrations cover least, such as recovering from a failed grasp, acting while the arm occludes the scene, or executing high-precision motions. In these situations the current observation is not sufficient to select the correct action, so the policy should rely on its history. Standard attention mechanisms, as used in transformer-based policies, give access to past observations but hold no explicit notion of how the current observation relates to the past ones. We propose State Transition Attention (STA), an attention operator that learns these relations and uses them to reweight attention during action selection. We train it with a temporal masking scheme that pushes the policy to exploit its history, and we show that STA can replace standard attention in both cross-attention
    
[^350]: 机器学习用于IASI测量中的云检测：一种带物理约束的数据驱动SVM方法

    Machine Learning for Cloud Detection in IASI Measurements: A Data-Driven SVM Approach with Physical Constraints

    [https://arxiv.org/abs/2508.10120](https://arxiv.org/abs/2508.10120)

    该研究提出了一种基于支持向量机的数据驱动云检测方法（CISVM），利用IASI红外辐射数据并结合气候区分层等物理约束，有效提升了卫星探测器数据中晴空与云天的识别性能。

    

    云会影响用于反演大气温度、湿度和痕量气体的红外辐射，因此云识别对于卫星探测器数据处理至关重要。我们研究了业务化多光谱云产品中的晴空与云天信息能够从红外大气探测干涉仪（IASI）Level 1C辐射数据中恢复多少，以及性能如何随地表类型、季节和纬度而变化。我们使用基于先进甚高分辨率辐射计（AVHRR）的IASI云量产品作为标签，训练了一个支持向量机分类器（CISVM）。我们比较了辐射与亮温两种输入、45通道子集与主成分，以及采用和不采用气候区分层的模型。ERA5土壤类型和观测地理位置用于定义数据分区，并为每个观测选择相应的子模型。在来自更早年份的独立轨道测试集上，辐射……

    arXiv:2508.10120v3 Announce Type: replace-cross  Abstract: Clouds affect the infrared radiances used to retrieve atmospheric temperature, humidity, and trace gases, making cloud identification essential for satellite sounder processing.   We investigate how much clear and cloudy sky information in an operational multispectral cloud product can be recovered from Infrared Atmospheric Sounding Interferometer (IASI) Level 1C radiances, and how performance varies with surface type, season, and latitude. A Support Vector Machine classifier (CISVM) is trained using labels from the Advanced Very-High-Resolution Radiometer (AVHRR)-based IASI cloud-cover product. We compare radiances and brightness temperatures, a 45-channel subset and principal components, and models with and without climate-zone stratification. ERA5 soil type and observation geolocation define the data partitions and select the sub-model for each observation.   On an independent test set of orbits from earlier years, radiances
    
[^351]: 一种用于加速贝叶斯最优实验设计的可靠增量变分模型

    A Reliable Incremental Variational Model for Accelerating Bayesian Optimal Experimental Design

    [https://arxiv.org/abs/2507.15235](https://arxiv.org/abs/2507.15235)

    该论文提出可靠增量变分模型（RIVM），通过对任务信息引起的预测增量进行变分近似来加速基于信息的贝叶斯最优实验设计，在修正为零时可精确恢复预测分布并保证零信息增益的可靠性，从而显著降低选点成本。

    

    现代工程可靠性评估——涵盖稀有事件失效概率估计、参数推断以及复杂物理代理模型构建——高度依赖昂贵的数值模拟，这使得在有限评估预算下进行序贯数据获取变得至关重要。在基于信息的贝叶斯最优实验设计（BOED）中，选择下一次评估的代价可能十分高昂，因为它需要反复构建任务条件化的预测分布并进行数值积分。为了克服这一瓶颈，我们提出了可靠增量变分模型（RIVM），作为一个统一的核心模型，通过变分方法来近似由任务信息引起的预测增量。RIVM学习对当前预测分布的一个修正项；当该修正为零时，模型能够精确恢复当前预测分布并赋予零信息增益。基于RIVM，我们构建了两种加速的BOED实现方案。

    arXiv:2507.15235v2 Announce Type: replace-cross  Abstract: Modern engineering reliability assessment---spanning rare-event failure probability estimation, parameter inference, and complex physics surrogate construction---relies heavily on expensive numerical simulations, making sequential data acquisition essential under tight evaluation budgets. In information-based Bayesian optimal experimental design (BOED), selecting the next evaluation can be costly because it requires repeated construction of task-conditioned predictive distributions and numerical integration. To overcome this bottleneck, we propose a Reliable Incremental Variational Model (RIVM) as a unified core model that variationally approximates predictive increments induced by task information. RIVM learns a correction to the current predictive distribution; when the correction is zero, it recovers that distribution exactly and assigns zero information gain. Built upon RIVM, we instantiate two accelerated BOED realizations
    
[^352]: 跳出思维定式：基于无约束连续优化的混合SAT求解

    Thinking Out of the Box: Hybrid SAT Solving by Unconstrained Continuous Optimization

    [https://arxiv.org/abs/2506.00674](https://arxiv.org/abs/2506.00674)

    本文提出通过惩罚项将混合SAT问题转化为无约束连续优化形式，从理论上阐明了惩罚项何时必要，并通过实验证明无约束优化器（如Adam）能够在混合基准上提升SAT求解性能。

    

    布尔可满足性（SAT）问题是组合优化、软件验证、密码学和机器学习等众多应用的核心。尽管最先进的求解器在处理合取范式（CNF）公式方面已展现出很高的效率，但许多应用需要非CNF（混合）约束，例如异或（XOR）、基数和全不等（Not-All-Equal）约束。最近的研究利用多项式表示来刻画这类混合约束，但其依赖于盒约束，这可能限制了强大的无约束优化器的使用。本文通过惩罚项提出了用于混合SAT求解的无约束连续优化形式。我们提供了关于这些惩罚项何时必要的理论洞见，并通过实验证明无约束优化器（例如Adam）能够在混合基准测试中提升SAT求解效果。我们的结果凸显了组合……

    arXiv:2506.00674v2 Announce Type: replace-cross  Abstract: The Boolean satisfiability (SAT) problem lies at the core of many applications in combinatorial optimization, software verification, cryptography, and machine learning. While state-of-the-art solvers have demonstrated high efficiency in handling conjunctive normal form (CNF) formulas, numerous applications require non-CNF (hybrid) constraints, such as XOR, cardinality, and Not-All-Equal constraints. Recent work leverages polynomial representations to represent such hybrid constraints, but it relies on box constraints that can limit the use of powerful unconstrained optimizers. In this paper, we propose unconstrained continuous optimization formulations for hybrid SAT solving by penalty terms. We provide theoretical insights into when these penalty terms are necessary and demonstrate empirically that unconstrained optimizers (e.g., Adam) can enhance SAT solving on hybrid benchmarks. Our results highlight the potential of combini
    
[^353]: 基于基础模型的移动服务机器人具身智能：系统性综述

    Embodied AI with Foundation Models for Mobile Service Robots: A Systematic Review

    [https://arxiv.org/abs/2505.20503](https://arxiv.org/abs/2505.20503)

    该论文首次对基础模型在移动服务机器人领域的应用进行了系统性综述，并识别出自然语言指令到机器人动作的转化、以人为中心环境中的多模态感知、安全决策的不确定性估计以及实时部署的计算约束这四大核心挑战。

    

    基础模型（包括大语言模型、视觉-语言模型、多模态大语言模型和视觉-语言-动作模型）的快速发展，为移动服务机器人领域的具身智能开辟了新的途径。通过将基础模型与具身智能的原理相结合——即智能系统通过物理交互进行感知、推理和行动——移动服务机器人能够在动态的真实世界环境中实现更灵活的理解、自适应行为和稳健的任务执行。尽管取得了这些进展，根本性的挑战依然存在。在本文中，我们首次对基础模型在移动服务机器人领域的应用进行了系统性综述。我们识别出四个主要挑战：将自然语言指令转化为可执行的机器人动作、以人为中心环境中的多模态感知、面向安全决策的不确定性估计，以及实时在线部署的计算资源约束。

    arXiv:2505.20503v3 Announce Type: replace-cross  Abstract: Rapid advances in foundation models, including Large Language Models, Vision-Language Models, Multimodal Large Language Models, and Vision-Language-Action models, have opened new avenues for embodied AI in mobile service robotics. By combining foundation models with the principles of embodied AI, where intelligent systems perceive, reason, and act through physical interaction, mobile service robots can achieve more flexible understanding, adaptive behavior, and robust task execution in dynamic real-world environments. Despite this progress, fundamental challenges remain. In this paper, we present the first systematic review of foundation models in mobile service robotics. We identify four main challenges: translating natural language instructions into executable robot actions, multimodal perception in human-centered environments, uncertainty estimation for safe decision-making, and computational constraints for real-time onboar
    
[^354]: SPDEBench：一个用于学习随机偏微分方程的大规模基准测试

    SPDEBench: An Extensive Benchmark for Learning Stochastic PDEs

    [https://arxiv.org/abs/2505.18511](https://arxiv.org/abs/2505.18511)

    SPDEBench 是首个针对学习随机偏微分方程（尤其是需要重整化处理的奇异SPDE）的统一基准，提供可控的数据生成与全面评估，并揭示了数据生成过程中的细微差异会对数据集和模型评估产生显著影响。

    

    由随机噪声驱动的随机偏微分方程（SPDEs）在对具有粗糙时空动态的物理过程（如湍流、超导体和量子动力学）建模中发挥着核心作用。尽管基于机器学习（ML）的代理模型在高效逼近此类动态方面已展现出前景，但其进展仍受限于缺乏一个具有可控数据生成和全面评估的统一基准。这一空白对于奇异随机偏微分方程尤为显著，因为此类方程的基准数据集基本不可用，且可靠的模拟需要基于重整化的数值精细方案。此外，数据生成过程中的细微差异，如噪声近似、基函数选择以及是否包含重整化，可能会显著影响所生成的数据集，进而影响模型评估。我们提出了 SPDEBench，这是首个针对学习随机偏微分方程的统一基准（原文摘要在此处截断）。

    arXiv:2505.18511v4 Announce Type: replace  Abstract: Stochastic Partial Differential Equations (SPDEs) driven by random noise play a central role in modeling physical processes with rough spatio-temporal dynamics, such as turbulence flows, superconductors, and quantum dynamics. Although machine learning (ML)-based surrogate models have shown promise for efficiently approximating such dynamics, progress remains limited by the lack of a unified benchmark with controlled data generation and comprehensive evaluation. This gap is particularly significant for singular SPDEs, for which benchmark datasets are largely unavailable and reliable simulation requires numerically delicate schemes based on renormalization. Moreover, subtle differences in data-generation procedures, such as noise approximation, basis choice, and the inclusion of renormalization, can significantly affect the resulting datasets and, consequently, model evaluation. We introduce SPDEBench, the first unified benchmark for M
    
[^355]: 模型市场

    Markets for Models

    [https://arxiv.org/abs/2503.02946](https://arxiv.org/abs/2503.02946)

    该论文建立了一个企业向消费者出售预测模型的市场模型，用偏差-方差分解刻画市场结果——模型无法充分差异化时均衡为垄断、充分差异化时为竞争，并分析了建模技术、数据集差异以及模型蒸馏对市场均衡的影响。

    

    受经济中预测问题普遍存在的启发，我们研究了企业向消费者出售模型以帮助其改进预测的市场。企业决定是否进入市场、选择基于自身数据训练的模型，并设定价格。消费者可以购买多个模型，并使用所购模型的加权平均。市场结果可以用企业所售模型的偏差-方差分解来刻画。当企业无法对模型进行实质性差异化时，均衡呈现垄断特征；而当充分的差异化可行时，市场则是竞争性的。我们利用偏差-方差分解探讨了建模技术和数据集的差异如何产生模型差异化，并进一步研究了模型蒸馏（在训练中使用来自竞争模型的查询）对市场结果的影响。

    arXiv:2503.02946v4 Announce Type: replace-cross  Abstract: Motivated by the prevalence of prediction problems in the economy, we study markets in which firms sell models to a consumer to help improve their prediction. Firms decide whether to enter, choose models to train on their data, and set prices. The consumer can purchase multiple models and use a weighted average of the models bought. Market outcomes can be expressed in terms of the \emph{bias-variance decompositions} of the models that firms sell. Equilibrium features a monopoly when firms cannot substantially differentiate their models but is competitive when sufficient differentiation is feasible. We use the bias-variance decompositions to explore how differences in modeling techniques and datasets can generate differentiation. We also study how model distillation (using queries from a competing model in training) affects market outcomes.
    
[^356]: 基于大规模最小二乘问题比较不同的随机梯度（SG）方案

    Compare different SG-Schemes based on large least square problems

    [https://arxiv.org/abs/2503.01507](https://arxiv.org/abs/2503.01507)

    本研究在大规模最小二乘问题框架下，以不同超参数系统地比较和分析了多种流行的随机梯度优化器，并公开了可复现的实验代码。

    

    本研究基于大规模最小二乘问题，回顾了流行的基于随机梯度的方案。这些方案在机器学习中通常被称为优化器，在寻找更优模型参数方面起着至关重要的作用。因此，本研究着重于从不同超参数设置的角度审视这些优化器，并在最小二乘问题的基础上对其进行分析。产生本文结果的代码已在 GitHub（https://github.com/q-viper/gradients-based-methods-on-large-least-square）上公开。

    arXiv:2503.01507v3 Announce Type: replace-cross  Abstract: This study reviews popular stochastic gradient-based schemes based on large least-square problems. These schemes, often called optimizers in machine learning, play a crucial role in finding better model parameters. Hence, this study focuses on viewing such optimizers with different hyper-parameters and analyzing them based on least square problems. Codes that produced results in this work are available on https://github.com/q-viper/gradients-based-methods-on-large-least-square.
    
[^357]: 逆问题与数据同化的机器学习

    Machine Learning for Inverse Problems and Data Assimilation

    [https://arxiv.org/abs/2410.10523](https://arxiv.org/abs/2410.10523)

    本书以统一的贝叶斯数学框架系统阐述了机器学习在逆问题与数据同化中的应用，围绕变分近似、学习先验、输运与摊销四大核心思想组织内容，并自成一体系中介绍了所需的机器学习基础概念。

    

    机器学习正在改变研究者将数学模型与数据相结合的方式，其应用涵盖从医学成像到天气与气候预测等领域。本书对逆问题（从间接测量中推断未知参数）和数据同化（从序贯观测中估计动力系统的演化状态）这两个方向的发展给出了统一的数学阐述。两者均以贝叶斯框架进行表述，从而能够实现有原则的不确定性量化。第一部分与第二部分并行讨论这两个主题，围绕四个核心思想展开：变分近似、学习先验、输运以及摊销。第三部分自成体系地概述了支撑这些方法的机器学习基础概念：度量、散度与评分规则；神经网络及其他函数逼近器；生成模型；时间序列预测；以及优化与采样。

    arXiv:2410.10523v4 Announce Type: replace-cross  Abstract: Machine learning is changing how researchers combine mathematical models with data, in applications from medical imaging to weather and climate prediction. This book gives a unified mathematical account of these developments for inverse problems, where unknown parameters are inferred from indirect measurements, and data assimilation, where the evolving state of a dynamical system is estimated from sequential observations. Both are framed in Bayesian terms, enabling principled uncertainty quantification.   Parts I and II address these two topics in parallel, organized around four principal ideas: variational approximation, learning the prior, transport, and amortization. Part III gives a self-contained overview of the underpinning machine learning concepts: metrics, divergences, and scoring rules; neural networks and other function approximators; generative models; time-series forecasting; and optimization and sampling. Alongsid
    
[^358]: 基于Wasserstein路径空间散度的流生成模型鲁棒性与结构保持

    Robustness and Structure Preservation in Flow-Based Generative Models via Wasserstein Path-Space Divergences

    [https://arxiv.org/abs/2410.01244](https://arxiv.org/abs/2410.01244)

    该论文提出了一种新颖的Wasserstein-1路径空间散度及不确定性传播定理，无需密度或非退化噪声即可约束终端分布间的距离，可处理退化扩散系数与奇异测度，并在流匹配的确定性极限下依然有效。

    

    我们针对随机和确定性动力学引入了一种新颖的Wasserstein-1（$W_1$）路径空间散度，并建立了Wasserstein不确定性传播（WUP）定理，该定理通过所提出的散度来约束终端分布之间的$W_1$距离，而该散度可等价地由底层漂移之间的加权$L^2$偏差以及初始测度之间的$W_1$距离来刻画。该证明是概率性的，既不需要密度函数也不需要非退化噪声，其对偶伴随Feynman-Kac公式为单个观测量提供了精确的面向目标的误差表示。该框架适用于时变且可能退化的扩散系数、经验测度和奇异测度，并且在流匹配的确定性极限下仍然有效。与基于KL散度的不确定性量化界不同，它不要求路径测度具有绝对连续性，因此始终保持良好定义。

    arXiv:2410.01244v3 Announce Type: replace-cross  Abstract: We introduce a novel Wasserstein-1 ($W_1$) path-space divergence for stochastic and deterministic dynamics and establish a Wasserstein Uncertainty Propagation (WUP) theorem that bounds the $W_1$ distance between terminal distributions by the proposed divergence, equivalently characterized by a weighted $L^2$ discrepancy between the underlying drifts and the $W_1$ distance between their initial measures. The proof is probabilistic and requires neither densities nor nondegenerate noise, and its dual adjoint Feynman-Kac formulation provides an exact goal-oriented error representation for individual observables. The framework accommodates time-varying and possibly degenerate diffusion coefficients, empirical and singular measures, and remains valid in the deterministic limit of flow matching. Unlike KL-based uncertainty quantification bounds, it does not require absolute continuity of path measures and therefore remains well-define
    
[^359]: 基于部分观测的强化学习实现多量子比特量子态解纠缠

    Reinforcement Learning to Disentangle Multiqubit Quantum States from Partial Observations

    [https://arxiv.org/abs/2406.07884](https://arxiv.org/abs/2406.07884)

    该论文提出了一种基于actor-critic算法与置换等变transformer架构的深度强化学习方法，仅利用两量子比特约化密度矩阵这一局部信息即可自主构建多量子比特量子态的短解纠缠电路，并在囚禁离子量子计算机上完成了实验验证。

    

    利用量子态的部分知识来控制多量子比特纠缠，是量子交互动力学这一新兴领域中一个很大程度上尚未被探索的范式，它有潜力解决量子态制备与压缩、量子控制以及量子复杂性方面的突出挑战。我们提出了一种使用actor-critic（演员-评论家）算法的深度强化学习方法，用于为最多16个量子比特的量子态构建短解纠缠电路。我们的智能体仅需获取两量子比特约化密度矩阵，即可决定对哪些量子比特对施加两量子比特门；仅需要局部信息这一特性使其能够直接应用于现代NISQ（含噪声中等规模量子）器件，我们在囚禁离子量子计算机上进行了实验验证。利用置换等变的transformer架构，智能体能够自主识别量子态中的量子比特置换，并相应地调整解纠缠方案。

    arXiv:2406.07884v4 Announce Type: replace-cross  Abstract: Using partial knowledge of a quantum state to control multiqubit entanglement is a largely unexplored paradigm in the emerging field of quantum interactive dynamics with the potential to address outstanding challenges in quantum state preparation and compression, quantum control, and quantum complexity. We present a deep reinforcement learning (RL) approach using an actor-critic algorithm for constructing short disentangling circuits for states with up to 16 qubits. With access to only two-qubit reduced density matrices, our agent decides which pairs of qubits to apply two-qubit gates on; requiring only local information makes it directly applicable on modern NISQ devices, as we demonstrated experimentally on a trapped-ion quantum computer. Utilizing a permutation-equivariant transformer architecture, the agent can autonomously identify qubit permutations within the state, and adjusts the disentangling protocol accordingly. Onc
    
[^360]: 大型语言模型可以通过迭代式自我反思学习自我约束

    LLMs can learn self-restraint through iterative self-reflection

    [https://arxiv.org/abs/2405.13022](https://arxiv.org/abs/2405.13022)

    该论文提出ReSearch算法，通过迭代自我提示与自我评估的“自我反思”过程，结合基于信心的效用函数进行合成数据微调，使大型语言模型学会自我约束——仅在自信时回答、不确定时弃答，从而实现更安全的部署。

    

    为了能够安全部署，大型语言模型（LLMs）必须能够根据自身的知识水平以及与特定话题相关的不确定性来动态调整其行为。我们将这种自适应行为称为“自我约束”，由于它依赖于LLM的内部知识，因此教会模型这一行为并非易事。默认情况下，LLMs被训练为最大化下一个词元的似然概率，这并不能教会模型根据自身的不确定性水平来调节其回答。为了学习自我约束，我们设计了一个效用函数，可以鼓励模型只在对其回答有信心时才生成内容。该效用函数可用于对不同长度的生成内容以及弃答行为进行评分。为了优化该函数，我们提出了ReSearch，这是一个由迭代自我提示和自我评估组成的“自我反思”过程。我们使用ReSearch算法生成合成数据，并在其上对模型进行微调……（摘要在此处被截断）

    arXiv:2405.13022v3 Announce Type: replace  Abstract: In order to be deployed safely, Large Language Models (LLMs) must be capable of dynamically adapting their behavior based on their level of knowledge and uncertainty associated with specific topics. This adaptive behavior, which we refer to as self-restraint, is non-trivial to teach since it depends on the internal knowledge of an LLM. By default, LLMs are trained to maximize the next token likelihood, which does not teach the model to modulate its answer based on its level of uncertainty. In order to learn self-restraint, we devise a utility function that can encourage the model to produce responses only when it is confident in them. This utility function can be used to score generation of different length and abstention. To optimize this function, we introduce ReSearch, a process of "self-reflection" consisting of iterative self-prompting and self-evaluation. We use the ReSearch algorithm to generate synthetic data on which we fine
    
[^361]: 学习有限关联态：谱重构的稳定性

    Learning finitely correlated states: stability of the spectral reconstruction

    [https://arxiv.org/abs/2312.07516](https://arxiv.org/abs/2312.07516)

    本文提出从边缘分布估计中重构最小维数的矩阵乘积算子实现，证明了谱重构在迹范数下的稳定性，并据此建立了该学习任务样本复杂度为 O(t²) 的上界。

    

    矩阵乘积算子能够对一维晶格上的态进行高效描述（或实现）。我们考虑从未知态的副本中学习一个最小维数实现的任务，使得所得算子在迹范数下接近密度矩阵。对于无限链上的有限关联平移不变态，可以通过线性代数运算从尺寸取决于表示维数的边缘分布中精确重构一个最小维数的实现。我们为一个算法建立了迹范数误差的界，该算法从这些边缘分布的估计中估计候选实现并输出一个矩阵乘积算子，从而估计任意长度 t 的链上的态。这一界使我们能够为该学习任务的样本复杂度建立 O(t²) 的上界，且其对位点维数、实现维数和谱性质具有显式的依赖关系。

    arXiv:2312.07516v4 Announce Type: replace-cross  Abstract: Matrix product operators allow efficient descriptions (or realizations) of states on a 1D lattice. We consider the task of learning a realization of minimal dimension from copies of an unknown state, such that the resulting operator is close to the density matrix in trace norm. For finitely correlated translation-invariant states on an infinite chain, a realization of minimal dimension can be exactly reconstructed via linear algebra operations from the marginals of a size depending on the representation dimension. We establish a bound on the trace norm error for an algorithm that estimates a candidate realization from estimates of these marginals and outputs a matrix product operator, estimating the state of a chain of arbitrary length $t$. This bound allows us to establish an $O(t^2)$ upper bound on the sample complexity of the learning task, with an explicit dependence on the site dimension, realization dimension and spectral
    
[^362]: Wasserstein空间上的逼近理论、计算与深度学习

    Approximation Theory, Computing, and Deep Learning on the Wasserstein Space

    [https://arxiv.org/abs/2310.19548](https://arxiv.org/abs/2310.19548)

    该论文开辟了逼近概率空间上Sobolev光滑函数的新方向，提出三种基于机器学习的方法（求解最优传输问题计算Wasserstein势、带Tikhonov正则化的经验风险最小化、以及鞍点公式）来数值逼近以Wasserstein距离函数为代表的函数。

    

    从有限样本中逼近无限维空间中的函数这一挑战被广泛认为是十分艰巨的。我们深入研究了在概率空间上定义的Sobolev光滑函数的数值逼近这一难题。我们的特别关注点是Wasserstein距离函数，它作为一个相关的典型例子。与现有文献专注于高效逼近逐点取值不同，我们开辟了一条新路径，通过采用三种基于机器学习的方法来定义函数逼近器：1. 求解有限数量的最优传输问题并计算相应的Wasserstein势；2. 在Wasserstein Sobolev空间中采用带Tikhonov正则化的经验风险最小化；3. 通过刻画Tikhonov泛函Euler-Lagrange方程弱形式的鞍点公式来求解该问题。

    arXiv:2310.19548v5 Announce Type: replace-cross  Abstract: The challenge of approximating functions in infinite-dimensional spaces from finite samples is widely regarded as formidable. We delve into the challenging problem of the numerical approximation of Sobolev-smooth functions defined on probability spaces. Our particular focus centers on the Wasserstein distance function, which serves as a relevant example. In contrast to the existing body of literature focused on approximating efficiently pointwise evaluations, we chart a new course to define functional approximants by adopting three machine learning-based approaches: 1. Solving a finite number of optimal transport problems and computing the corresponding Wasserstein potentials. 2. Employing empirical risk minimization with Tikhonov regularization in Wasserstein Sobolev spaces. 3. Addressing the problem through the saddle point formulation that characterizes the weak form of the Tikhonov functional's Euler-Lagrange equation. We f
    
[^363]: 拥抱差距：变分自编码器实现独立机制分析

    Embrace the Gap: VAEs Perform Independent Mechanism Analysis

    [https://arxiv.org/abs/2206.02416](https://arxiv.org/abs/2206.02416)

    该论文证明了在近确定性解码器的极限下，VAE的最优编码器会近似逆转解码器（即“自洽性”），从而使ELBO收敛为一个正则化的对数似然，赋予VAE执行独立机制分析的能力。

    

    变分自编码器（VAE）是建模复杂数据分布的一种流行框架；它们可以通过最大化证据下界（ELBO）的变分推断进行高效训练，但代价是与精确的（对数）边缘似然之间存在差距。虽然VAE通常被用于表示学习，但为什么最大化ELBO能够产生有用的表示尚不清楚，因为未经正则化的最大似然估计无法逆转数据生成过程。然而，VAE在这一任务上往往能取得成功。我们试图通过研究在近乎确定性解码器极限下的非线性VAE来阐明这一看似矛盾的悖论。我们首先证明，在这种情形下，最优编码器会近似地逆转解码器——这是一个被广泛使用但未经证明的猜想——我们将其称为“自洽性”。利用自洽性，我们证明ELBO收敛于一个正则化的对数似然。这使得VAE能够进行独立机制分析。

    arXiv:2206.02416v4 Announce Type: replace-cross  Abstract: Variational autoencoders (VAEs) are a popular framework for modeling complex data distributions; they can be efficiently trained via variational inference by maximizing the evidence lower bound (ELBO), at the expense of a gap to the exact (log-)marginal likelihood. While VAEs are commonly used for representation learning, it is unclear why ELBO maximization would yield useful representations, since unregularized maximum likelihood estimation cannot invert the data-generating process. Yet, VAEs often succeed at this task. We seek to elucidate this apparent paradox by studying nonlinear VAEs in the limit of near-deterministic decoders. We first prove that, in this regime, the optimal encoder approximately inverts the decoder -- a commonly used but unproven conjecture -- which we refer to as {\em self-consistency}. Leveraging self-consistency, we show that the ELBO converges to a regularized log-likelihood. This allows VAEs to per
    

