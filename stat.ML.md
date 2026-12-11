# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [A reliable AI-powered Kaplan-Meier estimator](https://arxiv.org/abs/2612.17321) | 该论文提出了一种AI驱动的Kaplan-Meier估计器，通过结合临床试验数据、未入组人群的协变量以及机器学习事件时间预测器来估计总体生存函数，同时继承了经典Kaplan-Meier估计器的一致性和渐近正态性等优良统计性质。 |
| [^2] | [Gaussian Process Regression with Ordinal Mixed Inputs](https://arxiv.org/abs/2612.17297) | 提出变量误差高斯过程（EIV-GP），将有序测量与连续输入关联并利用精确测量子集进行校准，可在填补缺失连续输入的同时估计混合输入响应函数及物理输入尺度上的响应面，从而揭示有序等级内隐藏的连续变化规律。 |
| [^3] | [Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth](https://arxiv.org/abs/2612.17256) | 该论文提出一种基于成本感知自适应生成深度的任意时刻有效LLM评估框架，利用带界的任务级aGRAPA e-过程处理广度与深度的权衡，其数据驱动策略的性能接近验证最优的固定深度。 |
| [^4] | [Which SDE Does Bridge Matching Learn from Time Series?](https://arxiv.org/abs/2612.17252) | 本文揭示了桥匹配方法中的桥噪声超参数决定了所学习到的SDE——只有当桥噪声等于真实波动率时漂移和扩散才正确，并提出通过连续三次观测的最大似然估计来学习桥噪声。 |
| [^5] | [End-to-End Minimax Limits for Calibrated Cold-Start Prediction from Sparse Low-Rank Histories](https://arxiv.org/abs/2612.17167) | 该论文建立了校准冷启动干预预测的端到端极小极大统计极限，证明预测风险仅取决于任务相关的状态方向，并由状态可辨识性（Ψ）和响应估计（Γ）两个不可约瓶颈共同刻画，通过匹配的上下界证明其渐近归一化风险正比于 min{1, 1/Ψ + 1/Γ}。 |
| [^6] | [Softmax Transformers Adaptively Learn Heterogeneous Functions in In-Context Nonparametric Regression](https://arxiv.org/abs/2612.17155) | 本文证明 softmax Transformer 能够在上下文非参数回归中自适应处理空间异质的光滑度，在 Besov 类上达到仅相差对数因子的极小极大最优泛化速率。 |
| [^7] | [When can entmax be sampled by additive score noise?](https://arxiv.org/abs/2612.17151) | 该论文刻画了稀疏 entmax 概率何时能表示为“分数加上某个与分数无关的联合噪声后取 argmax”的结果，证明了备选项不超过三个的 entmax 映射均存在这种加性噪声表示，而备选项达到 ⌊r⌋+3 或更多时则不存在。 |
| [^8] | [Cost-Aware Distributionally Robust Optimization](https://arxiv.org/abs/2612.17093) | 该论文将成本感知分布鲁棒优化（CADRO）从有限支撑分布推广到更一般的分布，提出基于一阶随机占优的改进模糊集，并给出免分布假设的校准程序，在有限样本置信度下保证样本外性能。 |
| [^9] | [Energy-Guided Functional Flow Matching for Soliton Generation](https://arxiv.org/abs/2612.17043) | 该论文提出能量引导的函数流匹配方法，利用傅里叶神经算子生成KdV方程的孤子解，通过初始条件引导在轨迹误差和PDE残差上优于扩散模型基线，并借助守恒不变量引导减少动量和能量漂移。 |
| [^10] | [Likelinesses over generative underlying sets: pushforward and Fisher-volume measures](https://arxiv.org/abs/2612.16932) | 本文将Lovegrove似然度推广到由神经生成器从数据中学习的分布集合上，并通过面积公式证明内在的费舍尔体积测度仅依赖于生成器的像而非其参数化方式，因此具有相同像的单射生成器会产生完全相同的似然度。 |
| [^11] | [Stepwise Semantic Uncertainty in Long-Form Language Generation](https://arxiv.org/abs/2612.16743) | 该论文提出逐步量化语义不确定性的方法，通过引入“属性”概念在每步生成中联合表示备选词元的含义与主题，无需事后响应分解或访问模型内部状态，即可区分长文本生成中可靠与不可靠的意义单元。 |
| [^12] | [Length Generalisation Failure in Differentiable Stacks](https://arxiv.org/abs/2612.16736) | 本文揭示了可微循环网络的长度泛化失败部分源于可微栈自身累积的方差或不确定性，并基于其与随机化离散栈的等价性，证明了检索 $n$ 步前压入标记的概率上界 $2 C_{\mathrm{KR}}/\sqrt{\mathcal{V}_n}$。 |
| [^13] | [Stabilization and Acceleration of Single-Observation Gradient-Free Optimization via State-Dependent Exploration and Zig-Zag Probing](https://arxiv.org/abs/2612.16645) | 该论文通过引入状态依赖的探索增益解决了单观测SPSA（1SPSA）可能发散的问题，实现了从任意初始条件出发的稳定收敛，并通过具有记忆的锯齿形探索降低估计协方差，从而加速无梯度优化的收敛。 |
| [^14] | [Fast variational inference for Shapley values in tree-based regression](https://arxiv.org/abs/2612.16586) | 本文提出了针对层次马蹄回归模型的快速随机变分推断算法，结合基于树的预测变量与阈值处理技术，实现对预测规则集成的高效贝叶斯估计，从而快速计算Shapley值并增强可解释预测中特征效应的推断能力。 |
| [^15] | [Spectral Bias in Diffusion Models for 2-D Turbulence: A Signal-to-Noise Analysis of High-Wavenumber Reconstruction](https://arxiv.org/abs/2612.16505) | 该论文通过将DDPM的加噪功率谱分解为信号与噪声贡献，定义了k-交叉波数 $k_c(\tau)$，从理论上解释并预测了扩散模型在二维湍流中重构高波数小尺度特征时的谱偏差，并证明更快的去噪调度会加剧重构误差。 |
| [^16] | [Bayesian Optimization for Tea Brewing](https://arxiv.org/abs/2612.16419) | 本文以寻找最佳红茶配方为通俗案例，提供了一个端到端的实验性贝叶斯优化入门教程，测得的最佳配方为冲泡332秒、加糖13克、加牛奶44毫升。 |
| [^17] | [Adaptive Transfer Learning for Generalized Latent Factor Models](https://arxiv.org/abs/2612.16136) | 该论文提出了一个面向广义潜因子模型的自适应迁移学习框架，通过行级融合惩罚生成正则化路径，并利用经自助法校准的 Goldenshluger-Lepski 方法自动选择最优合并强度，在利用辅助信息降低方差与避免迁移偏差之间实现平衡。 |
| [^18] | [Affine invariant convergence of Fisher--Rao gradient flows and their discretizations for Gaussian variational inference](https://arxiv.org/abs/2612.16109) | 本文揭示了高斯变分推断中Fisher–Rao（自然）梯度流的仿射不变性，证明其全局收敛速率仅取决于最优线性坐标下的条件数，并提出了两种具有全局收敛保证的仿射不变离散化方法。 |
| [^19] | [Instrumental-Variable Causal Representation Learning with Correlated Disturbances](https://arxiv.org/abs/2612.16087) | 本文提出IV-CRL方法，证明了在相关扰动和未测量混杂存在的情况下，工具变量仍可从潜变量的线性混合中一致地识别并恢复真实的因果有向图结构。 |
| [^20] | [Finite-Resolution Information in Gaussian Covariance Sketches](https://arxiv.org/abs/2612.16060) | 该论文证明了高斯协方差草图的双侧Hellinger信息比较——信息系数须在有效信号 ρ/(1+ρx) 处取值——并由此刻画了共享低维子空间估计在异构与同构任务下的极小极大风险。 |
| [^21] | [Your Research Loop Is Measuring Noise: Accept Rules for Autonomous Experimentation](https://arxiv.org/abs/2612.15967) | 该论文通过对已发表的 LLM 蒸馏与量化流水线进行 480 次重复实验，测量出自主研究循环中“效应与噪声之比”（ρ）极小，量化器本身引入的噪声与重新执行整个流水线的噪声相当，证明仅凭单次运行就接受改进的决策规则会把噪声误判为真实效应，并据此提出更合理的实验接受规则。 |
| [^22] | [Agentic Skill Attribution via Causal Graph Discovery](https://arxiv.org/abs/2612.15898) | 本文提出SACD框架，将智能体与环境的交互建模为异构因果图，并通过收集技能级和行为级的干预数据来消除混杂偏差，从而揭示技能片段如何因果地影响智能体行为与任务成功的归因路径。 |
| [^23] | [RoLGaL: Robust Learning for CVR Prediction via Guardrail-Guided Labeling](https://arxiv.org/abs/2612.15876) | RoLGaL框架通过标签扩散、护栏引导校正和多头条辅助架构，将调整后的标签仅用于辅助监督任务，从而在持续CVR训练中抵御非平稳标签噪声、避免灾难性遗忘，同时保持主头校准且零推理延迟开销，在Criteo数据集上实现AUC提升0.25%、LogLoss降低0.55%。 |
| [^24] | [Asymptotically optimal regret in stochastic bandits via log-optimal asymptotic e-values](https://arxiv.org/abs/2612.15875) | 本文证明了单个anytime策略能在所有随机老虎机实例上达到Burnetas–Katehakis后悔下界，当且仅当存在一个能以最优速率累积对数证据的双臂渐近e过程，并进一步刻画了渐近有效e值的最大对数增长率为inf_{P∈P} D(Q‖P)。 |
| [^25] | [Instance-Dependent Conformal Prediction with Temporal Adaptation for Time-Series Forecasting](https://arxiv.org/abs/2612.15806) | 该论文提出了一种结合实例相关自适应与时序自适应的共形预测框架，利用模型预测的不确定性归一化残差并持续更新校准窗口，使时间序列预测区间既能反映单个预测实例的难度，又能适应时间分布变化。 |
| [^26] | [Longitudinal Prediction-Powered Inference](https://arxiv.org/abs/2612.15781) | 该论文提出一种纵向预测驱动推断框架，在顺序随机缺失下利用Z估计的访视集可加性对数据进行加权，将传统的“以访视为单元”与“以受试者为单元”两种方法统一为一个连续谱，从而在不完整轨迹上灵活利用机器学习预测的同时保证推断的有效性。 |
| [^27] | [Spatial Transport Error Models for Addressing Structural Biases in Aerosol Climate Simulations](https://arxiv.org/abs/2612.15752) | 该论文提出用空间输运误差模型来刻画气溶胶气候模拟中因误设定导致的结构性偏差（如特征在空间上的位移或形变），从而改进基于卫星观测的参数推断并更有效地约束有效辐射强迫的不确定性。 |
| [^28] | [HellingerIEP: Stable Domain Adaptation under Contaminated Covariate Shift](https://arxiv.org/abs/2612.15735) | 提出HellingerIEP方法，通过将密度比的平方根参数化转化为凸优化问题，在无标签目标样本受污染的协变量偏移场景下实现稳定的域适应，并给出一致性与渐近正态性的理论保证。 |
| [^29] | [Estimation and Inference for Matrix Factor Models with Unknown Loading Groups](https://arxiv.org/abs/2612.15700) | 本文提出具有潜在分组结构的矩阵因子模型，能以概率趋近于1精确恢复未知的行列分组并达到先知估计量的效果，其收敛速度仅取决于分组数目而非矩阵维度，且组级载荷与因子的估计量无需聚类调整即具有渐近正态性。 |
| [^30] | [A-PIKS: Active Learning for Physics-Informed Kernel Methods](https://arxiv.org/abs/2612.15598) | 提出A-PIKS两阶段贪心主动学习算法，利用已知线性微分方程产生的微分观测来指导函数值观测点的选择，从而在给定预测精度下显著减少所需的函数值观测数量。 |
| [^31] | [Unknown-scale sharp mean estimation under finite covariance](https://arxiv.org/abs/2612.09049) | 该论文提出了在协方差有限且尺度未知情形下的均值估计器，在仅假设二阶矩有限的条件下达到了尖锐的高斯主导常数，其置信半径为 σ√(2L/N) 加上低阶余项。 |
| [^32] | [On the role of Learning Rate in a Mixture-of-Experts ResNets](https://arxiv.org/abs/2612.05919) | 该研究发现较大的学习率能诱导专家混合ResNets模型的路由独立性，从而提升模型的泛化能力与鲁棒性，尤其在分布偏移场景下效果显著。 |
| [^33] | [LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization](https://arxiv.org/abs/2612.04462) | 该论文提出LOCAL方法，通过解析地消去状态相关偏移（SDO）并仅回归与策略相关的相对logit变化，使策略优化在函数逼近下保持局部Fisher几何，从而实现可扩展的策略优化。 |
| [^34] | [A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion](https://arxiv.org/abs/2611.39256) | 本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。 |
| [^35] | [Inference under Performativity: From Policy Feedback to Self-Evolving Systems](https://arxiv.org/abs/2611.00438) | 该论文针对预测结果会反过来影响被预测目标的“述行性”现象，建立了重复风险最小化与重复梯度下降的中心极限定理，并据此将预测驱动推断（PPI）拓展至述行性场景，从而在自演化系统中实现置信区间构建与假设检验等标准统计推断。 |
| [^36] | [Polar Ascent for Sparse PCA on the Stiefel Manifold: Exact Models, Finite Identification and Local Rates](https://arxiv.org/abs/2610.25721) | 该论文提出用极分解上升法在Stiefel流形上求解块稀疏主成分分析，通过精确消去载荷得到两种块稀疏模型，并证明了算法的有限长度与最后迭代点收敛性以及局部收敛速率。 |
| [^37] | [Source-Aware Dynamic Pricing with Strategic Buyers](https://arxiv.org/abs/2610.22516) | 本文提出了SALE定价策略，利用已验证特征进行局部化价格探索并结合自报特征校正策略性操纵，从而解决高维半参数环境下存在策略性买家操纵的来源感知动态定价问题。 |
| [^38] | [In-context classification: Calibration and noise in linear attention with softmax readout](https://arxiv.org/abs/2610.17061) | 该论文针对线性注意力模型的上下文二分类任务推导出测试逻辑值的渐近解析公式，将校准误差、上下文噪声与参数估计噪声分离为可解释的独立效应，并系统分析了上下文长度、预训练规模、正则化和采样温度的影响，理论预测与仿真及真实训练模型高度吻合。 |
| [^39] | [When May a Bandit Leave Its Anchor? E-Process-Authorized Thompson Sampling under Non-stationarity](https://arxiv.org/abs/2610.03646) | 提出e-过程授权的汤普森采样（e-ATS），通过随时有效的e-过程决定非平稳环境中每只手臂何时从全历史锚点切换到折扣遗忘状态，保证平稳条件下偏离乐观汤普森采样的概率不超过设定的 $\alpha_E$，实验表明证据控制的是适应何时开始而非其是否总有益。 |
| [^40] | [Pay Only for Disagreement: Certified No-Regression Verdicts for Model Updates with Matching Label-Complexity Bounds](https://arxiv.org/abs/2609.17560) | 论文提出DISCERN协议，利用“模型间风险差仅存在于分歧输入上且无需标签即可观测”这一关键性质，通过零标签层与仅标注分歧样本的审计层两层序贯协议，为模型更新提供无回归认证，并证明标签复杂度为rho²/ε²，相比不考虑配对关系的审计器可节省1/ρ的标注成本。 |
| [^41] | [Schr\"odinger Bridges over Kinetic Swarming Models](https://arxiv.org/abs/2608.25281) | 本文提出了针对受随机扰动的惯性集群的有限时间最小能量转向方法，利用状态反馈控制实现预定端点分布间的薛定谔桥，并涵盖Cucker-Smale和Morse交互模型。 |
| [^42] | [Self-Poisoning in Adaptive Out-of-Distribution Detection: A Counting Bound, a Calibration Pitfall, and a Certified Label-Free Switch](https://arxiv.org/abs/2607.21673) | 该论文证明了测试时自适应OOD检测器在OOD样本稀少时必然以至少 $1-n_1/Q$ 的比例用ID样本自毒化其字典，揭示了AUROC评估与共形校准的陷阱，并提出经认证的无标签包装器Warden，通过“先决策后更新”和在私有保留集上校准来避免这一问题。 |
| [^43] | [Multimodal Empirical Bayes Variational Autoencoders for Joint Longitudinal and Time-to-Event Modeling](https://arxiv.org/abs/2607.13984) | 提出了一种多模态经验贝叶斯变分自编码器（EB-VAE），首次将纵向肿瘤测量、事件发生时间（含信息性脱落）和高维基因组协变量统一整合到单一的人群联合建模框架中。 |
| [^44] | [Variational Consensus Monte Carlo for Bayesian Mixture](https://arxiv.org/abs/2606.19643) | 该论文提出将变分共识蒙特卡洛方法扩展至过度拟合的贝叶斯混合模型，在联邦学习环境下自动推断簇数量和所有模型参数，从而在医疗数据无法跨节点共享的隐私约束下实现分布式贝叶斯后验推断。 |
| [^45] | [Finite-Time Queue Peak Laws in Stochastic Networks: Logarithmic Scaling After Geometric Thresholds](https://arxiv.org/abs/2606.18218) | 该论文刻画了广义开关中有限时间范围的队列峰值：即使存在资源余量，期望峰值初期仍按时间范围的平方根增长，而在超过由服务约束几何结构决定的进入阈值后，峰值至多按对数增长，且对数系数与几何结构无关。 |
| [^46] | [Towards More General Control of Diffusion Models Using Jeffrey Guidance](https://arxiv.org/abs/2606.13240) | 提出Jeffrey引导框架，利用Jeffrey条件化规则将边际分布更新至指定目标，在最小扰动联合分布的前提下，实现对扩散模型和流模型的更通用的采样控制。 |
| [^47] | [DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking](https://arxiv.org/abs/2605.26087) | 提出了交互式基准测试DiscoverPhysics，通过让大语言模型在物理规律刻意偏离现实的22个模拟世界中设计实验、观察轨迹数据并归纳未知的运动定律，从而将模型真正的科学推理能力与对既有物理知识的记忆区分开来。 |
| [^48] | [Policy Optimization in Hybrid Discrete-Continuous Action Spaces via Mixed Gradients](https://arxiv.org/abs/2605.14297) | 提出混合梯度策略优化（MGPO），在可微分模拟器光滑处进行反向传播，并结合路径梯度与得分函数梯度构成无偏混合梯度估计器，从而解决混合离散-连续动作空间强化学习中的梯度质量问题。 |
| [^49] | [Dynamic Vine Copulas: Detecting and Quantifying Time-Varying Multivariate Dependence](https://arxiv.org/abs/2605.03061) | 提出动态藤Copula（DVC）方法，通过在固定藤结构的每条边上建模随时间变化的配对Copula来检测和量化时变的多变量相关性，在模拟突变场景中其样本外预测性能优于广义可加藤模型和密集高斯动态模型。 |
| [^50] | [KANs need curvature: penalties for compositional smoothness](https://arxiv.org/abs/2605.02190) | 针对 KAN 激活函数的虚假高曲率振荡问题，在全部激活函数上施加曲率惩罚通常能同时降低测试误差、改善导数拟合并显著提升函数平滑性，效果优于权重衰减等通用正则化方法。 |
| [^51] | [The optimal betting wealth growth rate](https://arxiv.org/abs/2604.25280) | 本文刻画了凯利下注博弈中财富增长的最优速率，证明其等于原假设集合双极集上的最小KL散度极限，该值一般小于文献常用的 KLinf，且当 KLinf 弱下半连续（如原假设集弱紧）时两者相等，并与假设检验中的最优 Stein 指数和 Bahadur 斜率建立了联系。 |
| [^52] | [Hierarchical Clustering With Confidence](https://arxiv.org/abs/2512.06522) | 本文提出一种随机化层次聚类方法，通过在树状图每个节点构建有效p值并结合自适应α消耗程序来估计聚类数量，为聚类结果的可靠性提供了统计置信度保证。 |
| [^53] | [Robust Inference Methods for Latent Group Panel Models Under Possible Group Non-Separation](https://arxiv.org/abs/2511.18550) | 该论文提出了基于选择性条件推断的潜在分组面板模型假设检验方法，即使组间系数不存在分离时也能实现有效且水平正确的统计推断。 |
| [^54] | [Shrinkage to Infinity: Reducing Test Error by Inflating the Minimum Norm Interpolator in Linear Models](https://arxiv.org/abs/2510.19206) | 该研究发现，在协变量高度各向异性且维度发散的高维线性回归中，用一个大于1的常数膨胀（而非收缩）最小ℓ₂范数插值器反而能改善泛化误差，颠覆了传统正则化收缩的理念。 |
| [^55] | [Why and When Do Transformers Fail to Forecast Time Series In-Context?](https://arxiv.org/abs/2510.09776) | 该论文从理论上揭示了 Transformer 在上下文时间序列预测中失败的根本原因——线性注意力对数据规模的响应与最优预测存在失配，导致单层模型超额风险为 $1/n$ 量级、$L$ 层模型下界为 $n^{-(3^L-1)/2}$ 量级，且随机尺度可能使超额风险无法随上下文长度增长而消失。 |
| [^56] | [A Reliable Incremental Variational Model for Accelerating Bayesian Optimal Experimental Design](https://arxiv.org/abs/2507.15235) | 该论文提出可靠增量变分模型（RIVM），通过对任务信息引起的预测增量进行变分近似来加速基于信息的贝叶斯最优实验设计，在修正为零时可精确恢复预测分布并保证零信息增益的可靠性，从而显著降低选点成本。 |
| [^57] | [Machine Learning for Inverse Problems and Data Assimilation](https://arxiv.org/abs/2410.10523) | 本书以统一的贝叶斯数学框架系统阐述了机器学习在逆问题与数据同化中的应用，围绕变分近似、学习先验、输运与摊销四大核心思想组织内容，并自成一体系中介绍了所需的机器学习基础概念。 |
| [^58] | [Robustness and Structure Preservation in Flow-Based Generative Models via Wasserstein Path-Space Divergences](https://arxiv.org/abs/2410.01244) | 该论文提出了一种新颖的Wasserstein-1路径空间散度及不确定性传播定理，无需密度或非退化噪声即可约束终端分布间的距离，可处理退化扩散系数与奇异测度，并在流匹配的确定性极限下依然有效。 |
| [^59] | [Embrace the Gap: VAEs Perform Independent Mechanism Analysis](https://arxiv.org/abs/2206.02416) | 该论文证明了在近确定性解码器的极限下，VAE的最优编码器会近似逆转解码器（即“自洽性”），从而使ELBO收敛为一个正则化的对数似然，赋予VAE执行独立机制分析的能力。 |

# 详细

[^1]: 一种可靠的AI驱动Kaplan-Meier估计器

    A reliable AI-powered Kaplan-Meier estimator

    [https://arxiv.org/abs/2612.17321](https://arxiv.org/abs/2612.17321)

    该论文提出了一种AI驱动的Kaplan-Meier估计器，通过结合临床试验数据、未入组人群的协变量以及机器学习事件时间预测器来估计总体生存函数，同时继承了经典Kaplan-Meier估计器的一致性和渐近正态性等优良统计性质。

    

    临床试验的一个主要失败模式是入组患者数量过少，从而无法得出有意义的结论，尤其是当所关心的结局是事件时间时——即直到某个不良事件（如心脏事件或癌症进展）发生所经历的时间——而我们可能无法观察到每位患者的该结局。假设我们还能获得来自同一人群的更多个体的协变量信息，这些个体并未参与试验，其结局也是未知的。我们提出了一种针对总体生存函数的非参数估计器，即AI驱动的Kaplan-Meier估计器，它将试验数据、这些仅有协变量信息的个体的协变量，以及任意机器学习事件时间预测器相结合。该估计器建立在著名的Kaplan-Meier估计器之上，并继承了其优良的统计性质：无论事件时间分布如何，它都是总体生存函数的一致且渐近正态的估计器。

    arXiv:2612.17321v1 Announce Type: cross  Abstract: A major failure mode for clinical trials is enrolling too few patients to draw meaningful conclusions, particularly when the outcome of interest is an event time---the duration of time until some adverse event, such as a cardiac event or cancer progression---which we may not observe for every patient. Suppose one also has access to the covariates of many more individuals from the same population, who are not in the trial and whose outcomes are unknown. We describe a nonparametric estimator for the population survival function, the AI-powered Kaplan-Meier estimator, that combines the trial data, the covariates of these covariate-only individuals, and any machine-learning predictor of event times. The estimator builds upon the celebrated Kaplan-Meier estimator and inherits its favorable statistical properties: it is a uniformly consistent and asymptotically normal estimator of the population survival function, regardless of the event-tim
    
[^2]: 序数混合输入的高斯过程回归

    Gaussian Process Regression with Ordinal Mixed Inputs

    [https://arxiv.org/abs/2612.17297](https://arxiv.org/abs/2612.17297)

    提出变量误差高斯过程（EIV-GP），将有序测量与连续输入关联并利用精确测量子集进行校准，可在填补缺失连续输入的同时估计混合输入响应函数及物理输入尺度上的响应面，从而揭示有序等级内隐藏的连续变化规律。

    

    科学与工程中的回归问题通常同时涉及定量预测变量和分类预测变量。即使在定量协变量固定的情况下，一个有序等级也可能掩盖响应如何依赖于在该等级内变化的连续输入。我们提出的变量误差高斯过程（EIV-GP）将有序测量与个体的连续输入联系起来，并将平均响应建模为这些输入和定量协变量的函数。来自个体子集的精确测量可将各等级校准到潜在输入的物理尺度上。EIV-GP 在从有序测量和训练响应中填补缺失连续输入的同时，估计混合输入响应函数以及物理输入尺度上的响应面。在具有相同等级均值的模拟实验中，当响应在等级内部和等级之间平滑变化时，EIV-GP 对这些均值的估计最为准确。在我们将……

    arXiv:2612.17297v1 Announce Type: cross  Abstract: Regression in science and engineering often involves both quantitative and categorical predictors. Even at fixed quantitative covariates, an ordinal level can conceal how the response depends on a continuous input that varies within that level. Our errors-in-variables Gaussian process (EIV--GP) links the ordinal measurements to individual continuous inputs and models the mean response as a function of those inputs and the quantitative covariates. Exact measurements from a subset of individuals calibrate the levels to the physical scale of the underlying inputs. EIV--GP estimates both the mixed-input response function and the response surface on the physical input scale while imputing missing continuous inputs from the ordinal measurements and training responses. In simulations with identical grade means, EIV--GP estimated those means most accurately when the response varied smoothly within and across grades. Applications in which we wi
    
[^3]: 基于成本感知的自适应生成深度的任意时刻有效LLM评估

    Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth

    [https://arxiv.org/abs/2612.17256](https://arxiv.org/abs/2612.17256)

    该论文提出一种基于成本感知自适应生成深度的任意时刻有效LLM评估框架，利用带界的任务级aGRAPA e-过程处理广度与深度的权衡，其数据驱动策略的性能接近验证最优的固定深度。

    

    评估一个大语言模型通常需要对同一任务采样多个响应。由于来自同一任务的生成结果往往彼此相近，不应将它们视为独立的实验单元。更多的生成次数可以降低任务内部的不确定性，而更多的任务则提供跨任务的信息。我们在顺序配对模型比较中研究了这种“广度—深度”权衡，使用一种带界的任务级 aGRAPA e-过程，其生成深度根据已完成的任务以可预测的方式选定。我们将经典的成本最优分配规则与局部 e 值增长联系起来，并在二次 aGRAPA 近似下推导出效应感知的深度。在各成本情景中，基于数据的策略在六个由发现阶段选定的 HumanEval 比较上取平均后，与验证最优的固定深度相比，拒绝概率差异最多为 1.1 个百分点，受限决策成本的预算差异最多为 1.5 个百分点。

    arXiv:2612.17256v1 Announce Type: cross  Abstract: Evaluating an LLM often involves sampling multiple responses to the same task. Because generations from the same task tend to be clustered, they should not be treated as independent experimental units. More generations reduce uncertainty within tasks, while more tasks provide information across tasks. We study this breadth--depth trade-off in sequential paired model comparison using a bounded task-level aGRAPA e-process with generation depth selected predictably from completed tasks. We relate the classical cost-optimal allocation rule to local e-value growth and derive an effect-aware depth under the quadratic aGRAPA approximation. Across the cost scenarios, the data-driven policies averaged over the six discovery-selected HumanEval comparisons differed from the validation-best fixed depths by at most 1.1 percentage points in rejection probability and 1.5 percentage points of budget in restricted decision cost.
    
[^4]: 桥匹配从时间序列中学习到的是哪个随机微分方程？

    Which SDE Does Bridge Matching Learn from Time Series?

    [https://arxiv.org/abs/2612.17252](https://arxiv.org/abs/2612.17252)

    本文揭示了桥匹配方法中的桥噪声超参数决定了所学习到的SDE——只有当桥噪声等于真实波动率时漂移和扩散才正确，并提出通过连续三次观测的最大似然估计来学习桥噪声。

    

    桥匹配方法（如轨迹流匹配）无需模拟动力学过程，即可在不规则采样的时间序列上训练神经随机微分方程（SDE）。这类方法回归到相邻观测之间高斯桥的漂移项，而该高斯桥的噪声水平是一个超参数。我们证明，这一超参数决定了最终学习到的是哪个SDE。对于局部高斯动力学，理想训练的模型在任意噪声水平下都能重现观测时刻之间的转移规律，但其漂移和扩散系数正确当且仅当桥噪声等于真实波动率。否则，随着观测变得越来越密集，漂移误差会不断增大，且生成路径在观测时刻之间的分布规律是错误的。训练损失无法用于选择噪声水平，因为噪声趋近于零时损失会被最小化。作为补救，我们提出通过相邻三次连续观测的最大似然方法来学习桥噪声，这不需要对……（原文在此处截断）

    arXiv:2612.17252v1 Announce Type: cross  Abstract: Bridge-matching methods such as trajectory flow matching train neural stochastic differential equations (SDEs) on irregularly sampled time series without simulating the dynamics. They regress onto the drifts of Gaussian bridges between consecutive observations, whose noise level is a hyperparameter. We show that this hyperparameter determines which SDE is learned. For locally Gaussian dynamics, an ideally trained model reproduces the transition laws between observation times for every noise level, but its drift and diffusion are correct if and only if the bridge noise equals the true volatility. Otherwise, the drift error grows as observations become denser, and generated paths have the wrong law between observations. The training loss cannot select the noise, since it is minimized by vanishing noise. As a remedy, we learn the bridge noise by maximum likelihood from triples of consecutive observations, which requires no estimate of the
    
[^5]: 基于稀疏低秩历史的校准冷启动预测的端到端极小极大极限

    End-to-End Minimax Limits for Calibrated Cold-Start Prediction from Sparse Low-Rank Histories

    [https://arxiv.org/abs/2612.17167](https://arxiv.org/abs/2612.17167)

    该论文建立了校准冷启动干预预测的端到端极小极大统计极限，证明预测风险仅取决于任务相关的状态方向，并由状态可辨识性（Ψ）和响应估计（Γ）两个不可约瓶颈共同刻画，通过匹配的上下界证明其渐近归一化风险正比于 min{1, 1/Ψ + 1/Γ}。

    

    我们研究冷启动干预预测的统计极限：在观测到参考群体中受试者与干预的带噪声结果之后，需要预测一个新干预的结果，该干预的参数没有参考系统历史且仅有部分校准覆盖，且预测是在没有目标臂结果的留出受试者上进行的。数据是低秩的，即 D=ZΘ^T，核心问题在于这一预测目标与完整的潜在状态重构有何不同。预测仅对状态中与任务相关的方向敏感。在本研究所研究的模型类中，其极小极大归一化风险由两个不可约瓶颈决定：Ψ=p λ_K²/[σ²(N+A)]（状态可辨识性）和 Γ=C*_eff ||θ*||²/(K σ²)（响应估计）。我们证明了匹配的期望极小极大上下界，得出 E* 渐近正比于 min{1, 1/Ψ + 1/Γ}，超过一个趋于零的技术项……

    arXiv:2612.17167v1 Announce Type: cross  Abstract: We study the statistical limits of cold-start intervention prediction: after observing noisy outcomes on a reference population of subjects and interventions, one must predict the outcome of a new intervention whose parameter has no reference-system history and only partial calibration coverage, on held-out subjects with no target-arm outcomes. The data is low-rank, D=Z Theta^T, and the central question is how this prediction objective differs from full latent-state reconstruction. Prediction is sensitive only to the task-relevant direction of the state. Its minimax normalized risk is governed by two irreducible bottlenecks in the model class studied here: Psi=p lambda_K^2/[sigma^2(N+A)], state identifiability, and Gamma=C_star^eff ||theta_star||^2/(K sigma^2), response estimation. We prove matching expected-minimax upper and lower bounds, yielding E_star asymptotically proportional to min{1, 1/Psi+1/Gamma} above a vanishing technical 
    
[^6]: Softmax Transformer 在上下文非参数回归中自适应学习异质函数

    Softmax Transformers Adaptively Learn Heterogeneous Functions in In-Context Nonparametric Regression

    [https://arxiv.org/abs/2612.17155](https://arxiv.org/abs/2612.17155)

    本文证明 softmax Transformer 能够在上下文非参数回归中自适应处理空间异质的光滑度，在 Besov 类上达到仅相差对数因子的极小极大最优泛化速率。

    

    我们研究了 Transformer 在上下文非参数回归设定中的泛化性能。虽然已有研究表明 Transformer 能够在上下文中学习一般类别的光滑函数，但 Transformer 能否学习光滑度在输入域上变化的函数仍不清楚。在本研究中，我们证明了 softmax Transformer 能够在 Besov 类上的上下文非参数回归中适应空间异质的光滑度，其中包括可积性指标较小的 Besov 类。具体而言，我们证明了 Transformer 通过适应输入域上光滑度的局部变化，可以达到仅相差一个对数因子的极小极大最优速率。我们证明的一个关键方面是，softmax 注意力机制使 Transformer 能够近似一种在固定阶核的不同带宽之间进行选择的多尺度估计过程。

    arXiv:2612.17155v1 Announce Type: cross  Abstract: We investigate the generalization performance of Transformers in an in-context nonparametric regression setting. While Transformers have been shown to learn general classes of smooth functions in-context, it remains unclear whether Transformers can learn functions whose smoothness varies across the input domain. In this study, we show that softmax Transformers can adapt to spatially heterogeneous smoothness in in-context nonparametric regression over Besov classes, including those with a small integrability index. Specifically, we prove that Transformers can achieve a minimax optimal rate up to a logarithmic factor by adapting to local variations in smoothness across the input domain. A key aspect of our proof is that softmax attention enables Transformers to approximate a multiscale estimation procedure that selects among bandwidths of a fixed-order kernel.
    
[^7]: 何时可以通过加性分数噪声对 entmax 进行采样？

    When can entmax be sampled by additive score noise?

    [https://arxiv.org/abs/2612.17151](https://arxiv.org/abs/2612.17151)

    该论文刻画了稀疏 entmax 概率何时能表示为“分数加上某个与分数无关的联合噪声后取 argmax”的结果，证明了备选项不超过三个的 entmax 映射均存在这种加性噪声表示，而备选项达到 ⌊r⌋+3 或更多时则不存在。

    

    Softmax 概率是经过独立 Gumbel 扰动之后取 argmax 的分布规律。我们探讨的问题是：稀疏的 entmax 概率何时可以通过 argmax 使用某一个与分数无关的联合噪声规律来采样，并允许噪声之间存在依赖性和奇异性。Sparsemax 可以通过三个备选项实现这样的规律，而 1.5-entmax 则需要四个。更一般地，对于剩余幂 $r\geq 1$，每个备选项不超过三个的 entmax 映射都存在这种表示，而备选项达到 $\lfloor r\rfloor+3$ 或更多的映射则不存在。四个备选项情形的证明建立了活动支持集发生变化时概率增量的非负性。这一障碍来自支持集进入时刻的一个有限盒子，并且对任何固定的加性规律都给出严格为正的一致误差。对于 sparsemax，我们给出了一个在单纯形边上的采样器，排除了二元情形下使用独立同分布噪声以及三元情形下使用成对独立噪声的可能性，并展示了一个四选择情形的一致误差下界

    arXiv:2612.17151v1 Announce Type: cross  Abstract: Softmax probabilities are the law of an argmax after independent Gumbel perturbations. We ask when sparse entmax probabilities can be sampled by an argmax using one score-independent joint noise law, allowing dependence and singularity. Sparsemax admits such a law through three alternatives, and $1.5$-entmax through four. More generally, for residual power $r\geq 1$, every entmax map with at most three alternatives has a representation, and none with $\lfloor r\rfloor+3$ or more does. The four-alternative proof establishes nonnegative probability increments across changes of active support. The obstruction comes from a finite box at support entry and gives a strictly positive uniform error for any fixed additive law. For sparsemax we give a sampler on the edges of a simplex, rule out independent identically distributed noise in the binary case and pairwise independence in the ternary case, and exhibit a four-choice uniform error lower 
    
[^8]: 成本感知的分布鲁棒优化

    Cost-Aware Distributionally Robust Optimization

    [https://arxiv.org/abs/2612.17093](https://arxiv.org/abs/2612.17093)

    该论文将成本感知分布鲁棒优化（CADRO）从有限支撑分布推广到更一般的分布，提出基于一阶随机占优的改进模糊集，并给出免分布假设的校准程序，在有限样本置信度下保证样本外性能。

    

    分布鲁棒优化是一个强大的框架，能够为数据驱动的决策提供样本外保证。然而，使用传统的模糊集时，它在实践中往往过于保守。这迫使从业者手动调整模糊集，从而使统计保证失效。成本感知分布鲁棒优化（CADRO）旨在通过基于成本函数而非底层（可能为高维的）随机变量来校准模糊集，从而解决这一问题。在本工作中，我们将原始的CADRO公式扩展到有限支撑分布之外，并提出了基于一阶随机占优的改进模糊集。我们提供了免于分布假设的校准程序，确保优化后的鲁棒目标在给定的有限样本置信度下是样本外期望损失的上界。我们证明了最坏情况期望恰好可以简化为加权求和的形式……

    arXiv:2612.17093v1 Announce Type: cross  Abstract: Distributionally robust optimization is a powerful framework to provide out-of-sample guarantees for data-driven decision making. However, using traditional ambiguity sets, it is overly conservative in practice. This forces practitioners to hand-tune the ambiguity set, voiding the statistical guarantees. Cost-aware distributionally robust optimization (CADRO) aims to address this by calibrating its ambiguity sets based on the cost function rather than the underlying (potentially high-dimensional) random variable. In this work, we extend the original CADRO formulation beyond finitely supported distributions and propose an improved ambiguity set based on first-order stochastic dominance. We provide distribution-free calibration procedures that ensure the optimized robust objective upper-bounds the out-of-sample expected loss with prescribed finite-sample confidence. We show that the worst-case expectation reduces exactly to a weighted su
    
[^9]: 能量引导的函数流匹配用于孤子生成

    Energy-Guided Functional Flow Matching for Soliton Generation

    [https://arxiv.org/abs/2612.17043](https://arxiv.org/abs/2612.17043)

    该论文提出能量引导的函数流匹配方法，利用傅里叶神经算子生成KdV方程的孤子解，通过初始条件引导在轨迹误差和PDE残差上优于扩散模型基线，并借助守恒不变量引导减少动量和能量漂移。

    

    我们研究了用于生成Korteweg–de Vries方程解的能量引导函数流匹配方法。一个傅里叶神经算子参数化了一个速度场，该速度场将高斯参考测度传输至孤子解的分布。我们同时考虑了完整的时空轨迹以及初始状态与最终状态的联合表示。在明确的测度论假设下，我们推导出了函数空间中的精确引导恒等式，以及一个可计算的、基于协方差的采样近似。在报告的双孤子和三孤子预测基准上，带初始条件引导的函数流匹配（FFM）比我们的DiffusionPDE和FunDPS实现取得了更低的中位轨迹误差和PDE残差。额外的守恒不变量引导减少了动量和能量漂移，而其对预测误差的影响则取决于孤子所在的区域。这些结果区分了守恒性与动力学精确性，并支持引导式函数流匹配的应用。

    arXiv:2612.17043v1 Announce Type: cross  Abstract: We study energy-guided Functional Flow Matching for generating solutions of the Korteweg--de Vries equation. A Fourier Neural Operator parameterizes a velocity field that transports a Gaussian reference measure toward a distribution of soliton solutions. We consider both complete space--time trajectories and joint initial--final state representations. Under explicit measure-theoretic assumptions, we derive an exact guidance identity in function space and a tractable covariance-based approximation for sampling. On the reported two- and three-soliton forecasting benchmarks, FFM with initial-condition guidance achieves lower median trajectory errors and PDE residuals than our DiffusionPDE and FunDPS implementations. Additional invariant guidance reduces momentum and energy drift, while its effect on prediction error depends on the soliton regime. These results distinguish conservation from dynamical accuracy and support guided functional 
    
[^10]: 生成式底层集合上的似然度：推前测度与费舍尔体积测度

    Likelinesses over generative underlying sets: pushforward and Fisher-volume measures

    [https://arxiv.org/abs/2612.16932](https://arxiv.org/abs/2612.16932)

    本文将Lovegrove似然度推广到由神经生成器从数据中学习的分布集合上，并通过面积公式证明内在的费舍尔体积测度仅依赖于生成器的像而非其参数化方式，因此具有相同像的单射生成器会产生完全相同的似然度。

    

    Lovegrove的似然度在分布集合下评估计数模式。它们需要一个由可容许分布构成的底层集合以及其上的一个测度；从数学上讲，它们是一个贝叶斯模型的预测量，其中该测度充当该集合上的先验。我们研究以神经生成器的像形式给出的底层集合，这样该集合可以从历史数据中学习得到，并且我们比较了同一集合上的两种测度。高斯潜噪声的推前测度易于采样且可以拟合数据，但它依赖于集合的参数化方式。费舍尔体积——由费舍尔度量在集合上诱导的、按重数计数的体积测度——则是内在的。我们通过面积公式证明，费舍尔体积仅取决于生成器的像及其重数，因此具有相同像且总费舍尔体积有限为正的单射生成器会给出相同的似然度。

    arXiv:2612.16932v1 Announce Type: cross  Abstract: Lovegrove's likelinesses evaluates count patterns under a set of distributions. They require an underlying set of admissible distributions together with a measure on it; mathematically, they are the predictive quantities of a Bayesian model in which that measure plays the role of a prior on the set. We study underlying sets given as the image of a neural generator, so that the set can be learned from past data, and we compare two measures on the same set. The pushforward of Gaussian latent noise is easy to sample and can be fitted to data, but it depends on how the set is parameterised. The Fisher volume, the volume measure induced on the set by the Fisher metric and counted with multiplicity, is intrinsic. We show through the area formula that the Fisher volume depends only on the image of the generator and its multiplicity, so injective generators with the same image and finite positive total Fisher volume yield identical likelinesse
    
[^11]: 长文本语言生成中的逐步语义不确定性

    Stepwise Semantic Uncertainty in Long-Form Language Generation

    [https://arxiv.org/abs/2612.16743](https://arxiv.org/abs/2612.16743)

    该论文提出逐步量化语义不确定性的方法，通过引入“属性”概念在每步生成中联合表示备选词元的含义与主题，无需事后响应分解或访问模型内部状态，即可区分长文本生成中可靠与不可靠的意义单元。

    

    大型语言模型（LLM）的语义不确定性，即模型对生成输出含义缺乏置信度，是衡量短回复可靠性的成熟指标。然而，在长文本生成中，单一的响应级别估计无法区分可靠与不可靠的意义单元。因此，我们提出逐步表示和量化语义不确定性，即在生成过程中由每一步的下一个词元分布所引发的语义不确定性，而无需现有方法所依赖的事后响应分解或访问模型内部状态。我们引入了“属性”这一概念，即意义单元所指的主题，该主题一旦出现即可被识别。通过在每个步骤中同时以含义和属性联合表示备选词元，我们可以将属性间差异引起的不确定性与属性内矛盾含义引起的不确定性分离开来。

    arXiv:2612.16743v1 Announce Type: new  Abstract: Semantic uncertainty of large language models (LLMs), i.e., their lack of confidence in the meaning of the generated output, is a well-established indicator of the reliability of short responses. However, in long-form generation, a single response-level estimate cannot distinguish reliable from unreliable units of meaning. Thus, we propose to represent and quantify the semantic uncertainty stepwise, i.e., induced by the next-token distribution at each step during generation, without additional post hoc response decomposition or access to internal model states that existing approaches rely on. We introduce the concept of an attribute as the topic a unit of meaning refers to, which can be identified as soon as it emerges. By representing the alternative tokens at each step jointly by both their meaning and attribute, we can separate uncertainty due to variation across attributes from uncertainty due to contradictory meanings within attribu
    
[^12]: 可微栈中的长度泛化失败

    Length Generalisation Failure in Differentiable Stacks

    [https://arxiv.org/abs/2612.16736](https://arxiv.org/abs/2612.16736)

    本文揭示了可微循环网络的长度泛化失败部分源于可微栈自身累积的方差或不确定性，并基于其与随机化离散栈的等价性，证明了检索 $n$ 步前压入标记的概率上界 $2 C_{\mathrm{KR}}/\sqrt{\mathcal{V}_n}$。

    

    配备可微栈的循环网络旨在学习使用栈的算法。已有观察表明，这类网络在处理比训练时更长的输入时准确率会下降，本文证明这种失败的一部分原因来自可微栈本身累积的方差或不确定性。可微栈存储的是随机化离散栈的期望状态，其中每一步都从控制器的动作分布中采样一个动作。利用这种等价关系，我们证明了检索 $n$ 步之前压入的标记的概率至多为 $2 C_{\mathrm{KR}}/\sqrt{\mathcal{V}_n}$，其中 $\mathcal{V}_n$ 是这 $n$ 步内栈动作的总方差，$C_{\mathrm{KR}}$ 是 Kolmogorov-Rogozin 不等式的常数。对于具有有界动作 logits 的控制器——这包括所有权重有限且控制器……

    arXiv:2612.16736v1 Announce Type: cross  Abstract: Recurrent networks equipped with a differentiable stack are designed to learn algorithms that use a stack. It has been observed that the accuracy of these networks degrades on inputs longer than those seen in training and here we show that part of this failure comes from accumulated variance or uncertainty in the differentiable stack itself. Differentiable stacks store the expected state of a randomised discrete stack, in which one action is sampled at each step from the action distribution of the controller. Using this equivalence, we show that the probability of retrieving a token pushed $n$ steps prior is at most $2 C_{\mathrm{KR}}/\sqrt{\mathcal{V}_n}$, where $\mathcal{V}_n$ is the total variance of the stack actions over these $n$ steps and $C_{\mathrm{KR}}$ is the constant of the Kolmogorov-Rogozin inequality. For a controller with bounded action logits, which includes every such network with finite weights and bounded controller
    
[^13]: 基于状态依赖探索与锯齿形探测的单观测无梯度优化的稳定化与加速

    Stabilization and Acceleration of Single-Observation Gradient-Free Optimization via State-Dependent Exploration and Zig-Zag Probing

    [https://arxiv.org/abs/2612.16645](https://arxiv.org/abs/2612.16645)

    该论文通过引入状态依赖的探索增益解决了单观测SPSA（1SPSA）可能发散的问题，实现了从任意初始条件出发的稳定收敛，并通过具有记忆的锯齿形探索降低估计协方差，从而加速无梯度优化的收敛。

    

    同时扰动随机逼近（SPSA）是由Spall提出的一种无梯度优化方法。其单观测版本（1SPSA）是在每次函数评估都是对运行中系统进行一次新实验时的自然选择。两个障碍限制了它的使用：现有理论假设估计值是有界的，并且随着探索增益ε的减小，估计值的方差会增大。本文消除了这两个障碍。(i) 稳定化：当探索增益不依赖于估计值时，即使对于二次目标函数，1SPSA也可能发散；而状态依赖的探索增益能够保证从任意初始条件收敛。(ii) 一项权衡：对于一般的马尔可夫探索序列，本文以ε的主导阶识别出Polyak-Ruppert协方差与渐近偏差。具有记忆的探索（例如锯齿形探索）将协方差从ε^阶（摘要原文在此处截断）……

    arXiv:2612.16645v1 Announce Type: cross  Abstract: Simultaneous perturbation stochastic approximation (SPSA) is an approach to gradient-free optimization introduced by Spall. The single-observation version, 1SPSA, is the natural choice when each function evaluation is a new experiment on a running system. Two obstacles limit its use: existing theory assumes that the estimates are bounded, and the variance of the estimates grows as the exploration gain $\varepsilon$ is reduced. This paper removes both. (i) Stabilization: with an exploration gain that does not depend on the estimates, 1SPSA may diverge, even for a quadratic objective, while a state-dependent exploration gain ensures convergence from every initial condition. (ii) A tradeoff: for a general Markovian exploration sequence, the Polyak-Ruppert covariance and the asymptotic bias are identified to leading order in $\varepsilon$. Exploration with memory, such as zig-zag exploration, reduces the covariance from order $\varepsilon^
    
[^14]: 基于树回归中Shapley值的快速变分推断

    Fast variational inference for Shapley values in tree-based regression

    [https://arxiv.org/abs/2612.16586](https://arxiv.org/abs/2612.16586)

    本文提出了针对层次马蹄回归模型的快速随机变分推断算法，结合基于树的预测变量与阈值处理技术，实现对预测规则集成的高效贝叶斯估计，从而快速计算Shapley值并增强可解释预测中特征效应的推断能力。

    

    随机变分推断（SVI）为大型数据集提供了快速、近似的贝叶斯推断。我们为层次马蹄回归模型开发了SVI方法，并采用基于树的预测变量以捕捉非线性关系和交互作用。我们引入了阈值处理机制，使得对影响力更强的预测变量的估计更加准确，并产生更优的系数及其方差的估计量。我们解决了批处理和阈值处理所带来的收敛挑战，同时为二元结果和事件时间结果提供了相应的解决方案。我们的具体研究动机源于预测规则集成（prediction rule ensembles）的估计，该方法已被证明能够快速计算Shapley值。结合快速贝叶斯估计，这大大增强了对可解释预测中特征效应的推断能力。在模拟研究中，我们证明了所提出的算法近似地保留了Gibbs采样的良好推断性质。

    arXiv:2612.16586v1 Announce Type: cross  Abstract: Stochastic Variational Inference (SVI) provides fast, approximate Bayesian inference on large datasets. We develop SVI for hierarchical horseshoe regression models, with tree-based predictors to allow for non-linearities and interactions. We incorporate thresholding, so that estimation is more accurate for predictors that are more influential, and produce better estimators of the coefficients and their variance. We address the convergence challenges introduced by batching and thresholding, and also provide solutions for binary and time-to-event outcomes. Our specific motivation stems from the estimation of prediction rule ensembles, which have been shown to allow fast computation of Shapley values. Coupled with fast Bayesian estimation, this strongly enhances inference on features' effects for interpretable prediction. In simulations, we show that our proposed algorithm approximately retains the good inferential properties of Gibbs sam
    
[^15]: 二维湍流扩散模型中的谱偏差：高波数重构的信噪比分析

    Spectral Bias in Diffusion Models for 2-D Turbulence: A Signal-to-Noise Analysis of High-Wavenumber Reconstruction

    [https://arxiv.org/abs/2612.16505](https://arxiv.org/abs/2612.16505)

    该论文通过将DDPM的加噪功率谱分解为信号与噪声贡献，定义了k-交叉波数 $k_c(\tau)$，从理论上解释并预测了扩散模型在二维湍流中重构高波数小尺度特征时的谱偏差，并证明更快的去噪调度会加剧重构误差。

    

    生成式模型越来越多地被用作湍流流动的替代仿真器，但它们难以重构小尺度、高波数特征，违背了这些系统的物理谱特性。针对扩散生成模型，我们从理论上解释了二维Navier-Stokes湍流的这种谱偏差。通过将去噪扩散概率模型（DDPM）的加噪功率谱分解为信号和噪声两部分贡献，我们得到了随波数和时间分辨的信噪比（SNR）。在此基础上，我们定义了k-交叉波数 $k_c(\tau)$，即在扩散步骤 $\tau$ 处信号与噪声贡献功率相等的尺度。训练好的模型按照 $k_c(\tau)$ 遍历波数的顺序来重构各波数；并且在涡量拟能级联范围内的固定波数处，更快地重构 $k_c(\tau)$ 的调度器会导致更高的重构误差。我们在对28个（模型配置）的系统扫描上验证了这些预测……（原文摘要在此处截断）

    arXiv:2612.16505v1 Announce Type: cross  Abstract: Generative models are increasingly used as surrogate emulators for turbulent flows, but they struggle to reconstruct small-scale, high-wavenumber features, violating the physical spectral properties in these systems. For diffusion generative models, we theoretically explain this spectral bias for 2-D Navier-Stokes turbulence. Decomposing the noised power spectrum of a Denoising Diffusion Probabilistic Model (DDPM) into signal and noise contributions gives a wavenumber- and time-resolved signal-to-noise ratio (SNR). From this we define the $k$-crossover wavenumber $k_c(\tau)$, the scale at which signal and noise contribute equal power at diffusion step $\tau$. The trained models reconstruct wavenumbers in the order $k_c(\tau)$ traverses them, and at a fixed wavenumber in the enstrophy-cascade range, a scheduler that reconstructs $k_c(\tau)$ more quickly results in a higher reconstruction error. We test these predictions on a sweep of 28
    
[^16]: 茶叶冲泡的贝叶斯优化

    Bayesian Optimization for Tea Brewing

    [https://arxiv.org/abs/2612.16419](https://arxiv.org/abs/2612.16419)

    本文以寻找最佳红茶配方为通俗案例，提供了一个端到端的实验性贝叶斯优化入门教程，测得的最佳配方为冲泡332秒、加糖13克、加牛奶44毫升。

    

    贝叶斯优化通常要么通过理论论述、要么在科学专业领域的应用中为人所接触。本工作通过一个更为熟悉的问题——寻找某位品鉴者偏爱的红茶配方——提供了一个通俗易懂、端到端的实验性贝叶斯优化入门介绍。高斯过程代理模型与经探索项修正的下置信界采集函数指导了一系列真实的品茶实验。设计空间逐步扩展：从冲泡时间，到冲泡时间与糖，最后到冲泡时间、糖和牛奶。测得的最佳配方为冲泡时间332秒、糖13克、牛奶44毫升。通过在实验人员熟悉的场景中呈现完整的工作流程，本研究为考虑在自己的应用中使用贝叶斯优化的实验工作者提供了实用参考。就目前状态而言，本工作应被视为一个单品鉴者的教程。

    arXiv:2612.16419v1 Announce Type: new  Abstract: Bayesian optimization (BO) is often encountered either through theoretical treatments or through applications in scientifically specialized domains. This work provides an accessible, end-to-end introduction to experimental BO through a more familiar problem of finding one evaluator's preferred black-tea recipe. A Gaussian-process surrogate and an exploration-modified lower confidence bound acquisition function guided a real sequence of tasting experiments. The design space was expanded progressively from steeping time, to steeping time and sugar, and finally to steeping time, sugar, and milk. The best measured recipe used a steeping time of 332 s, 13 g of sugar, and 44 ml of milk. By presenting the complete workflow within an experimentally familiar setting, this study provides a practical reference for experimentalists considering BO for their own applications. At its current state this work should be regarded as a single-evaluator tuto
    
[^17]: 广义潜因子模型的自适应迁移学习

    Adaptive Transfer Learning for Generalized Latent Factor Models

    [https://arxiv.org/abs/2612.16136](https://arxiv.org/abs/2612.16136)

    该论文提出了一个面向广义潜因子模型的自适应迁移学习框架，通过行级融合惩罚生成正则化路径，并利用经自助法校准的 Goldenshluger-Lepski 方法自动选择最优合并强度，在利用辅助信息降低方差与避免迁移偏差之间实现平衡。

    

    对同一观测单元的辅助测量能够显著改善潜因子的估计效果，但其有用性取决于潜在结构之间未知的相似程度。当潜因子存在差异时，完全合并（complete pooling）可能引入显著偏差，而分别估计则可能牺牲有价值的信息。我们为广义潜因子模型开发了一个自适应迁移学习框架，允许目标视图和源视图在观测维度、载荷结构、分布族以及信号强度上存在差异。通过对配对潜因子施加行级融合惩罚（row-wise fusion penalty），诱导出一条从仅用目标数据估计到完全合并的正则化路径。我们开发了一种经自助法（bootstrap）校准的 Goldenshluger-Lepski 方法来选择合并强度，通过权衡迁移偏差与方差缩减来做出决策，其中包括一种基于局部二次近似的得分自助法（score bootstrap），以处理非高斯似然的情形。

    arXiv:2612.16136v1 Announce Type: cross  Abstract: Auxiliary measurements on the same units can substantially improve latent factor estimation, but their usefulness depends on the unknown degree of similarity between the underlying latent structures. Complete pooling can introduce substantial bias when the latent factors differ, whereas separate estimation may sacrifice valuable information. We develop an adaptive transfer learning framework for generalized latent factor models, allowing the target and source views to differ in observation dimensions, loading structures, distribution families, and signal strengths. A row-wise fusion penalty on paired latent factors induces a regularization path from target-only estimation to complete pooling. We develop a bootstrap-calibrated Goldenshluger-Lepski procedure to select the pooling strength by balancing transfer bias against variance reduction, including a score bootstrap based on local quadratic approximations for non-Gaussian likelihoods
    
[^18]: 用于高斯变分推断的Fisher–Rao梯度流及其离散化方法的仿射不变收敛性

    Affine invariant convergence of Fisher--Rao gradient flows and their discretizations for Gaussian variational inference

    [https://arxiv.org/abs/2612.16109](https://arxiv.org/abs/2612.16109)

    本文揭示了高斯变分推断中Fisher–Rao（自然）梯度流的仿射不变性，证明其全局收敛速率仅取决于最优线性坐标下的条件数，并提出了两种具有全局收敛保证的仿射不变离散化方法。

    

    梯度流为采样和变分推断提供了一种常见的几何方法。我们研究了用于高斯变分推断的Fisher–Rao梯度流，也称为自然梯度流。除了常被引用的变分族在重参数化下的不变性之外，该流还具有仿射不变性：对目标分布和初始高斯分布施加可逆仿射变换会使整个轨迹相应地变换，这一点与最优传输几何中的标准Wasserstein梯度流不同。对于光滑且强对数凹的目标分布，我们首先证明了该流的全局收敛性，其收敛速率仅取决于最佳线性坐标下的条件数。我们利用黎曼梯度下降和Bregman近端方法推导出两种自然的仿射不变离散化方法。这两种方法在采用精确或采样的高斯期望时均具有全局收敛保证，且方差缩减技术可以改善采样效果。

    arXiv:2612.16109v1 Announce Type: cross  Abstract: Gradient flows provide a common geometric approach to sampling and variational inference. We study the Fisher--Rao gradient flow, also known as the natural-gradient flow, for Gaussian variational inference. In addition to the often-quoted invariance under reparameterization of the variational family, the flow is \emph{affine invariant}: applying an invertible affine map to the target and the initial Gaussian transforms the whole trajectory accordingly, unlike standard Wasserstein gradient flows in optimal transport geometry. For smooth, strongly log-concave targets, we first prove global convergence of the flow at a rate that depends only on the condition number in the best linear coordinates. We derive two natural affine-invariant discretizations using Riemannian gradient descent and Bregman proximal methods. Both have global convergence guarantees with exact or sampled Gaussian expectations, and variance reduction improves the sampli
    
[^19]: 具有相关扰动的工具变量因果表征学习

    Instrumental-Variable Causal Representation Learning with Correlated Disturbances

    [https://arxiv.org/abs/2612.16087](https://arxiv.org/abs/2612.16087)

    本文提出IV-CRL方法，证明了在相关扰动和未测量混杂存在的情况下，工具变量仍可从潜变量的线性混合中一致地识别并恢复真实的因果有向图结构。

    

    我们研究工具变量（IV）如何从潜变量的线性混合中识别因果图。每个工具变量直接影响一个未知的潜变量，且每个潜变量至少拥有一个工具变量。跨测量的比例效应可以识别共享同一目标的工具变量。如果任意两个或多个载荷列的混合比每个组成列包含更多的非零元素，稀疏性即可识别载荷矩阵，无环性则将其与对应目标匹配。即使在存在未测量混杂因素的情况下，该图仍然是可识别的。我们在附加条件下建立了图选择的一致性。我们的估计器IV-CRL以趋于1的概率将每条真实边排序在每条不存在的边之上，并通过阈值化恢复精确的有向图。在与基因表达数据校准的模拟实验中，这种排序在对精确稀疏性的适度偏离下通常仍能保持。在高斯链模拟中，IV-CRL以更高的准确率恢复了正确的骨架结构。

    arXiv:2612.16087v1 Announce Type: cross  Abstract: We study how instrumental variables (IVs) identify a causal graph from linear mixtures of latent variables. Each IV directly affects one unknown latent variable, and every latent variable has at least one IV. Proportional effects across measurements identify IVs that share a target. If every mixture of two or more loading columns has more nonzero entries than each contributing column, sparsity identifies the loadings and acyclicity matches them to their targets. The graph is identifiable even under unmeasured confounding. We establish graph selection consistency under additional conditions. With probability tending to one, our estimator, IV-CRL, ranks every true edge above every absent edge and recovers the exact directed graph by thresholding. In simulations calibrated to gene expression data, this ordering often survived modest departures from exact sparsity. In Gaussian chain simulations, IV-CRL recovered the correct skeleton more o
    
[^20]: 高斯协方差草图中的有限分辨率信息

    Finite-Resolution Information in Gaussian Covariance Sketches

    [https://arxiv.org/abs/2612.16060](https://arxiv.org/abs/2612.16060)

    该论文证明了高斯协方差草图的双侧Hellinger信息比较——信息系数须在有效信号 ρ/(1+ρx) 处取值——并由此刻画了共享低维子空间估计在异构与同构任务下的极小极大风险。

    

    我们研究在秩和信号强度已知的独立高斯随机效应回归任务中，如何估计一个共享的低维子空间。未知的投影算子通过一个随机协方差草图进入观测分布。尽管每一对Kullback-Leibler散度都是弦距离平方的精确标量倍数，但该系数并不能在信号强度范围内一致地决定估计风险。我们证明了一个双侧的Hellinger比较：在平方间隔 $x$ 处，信息系数需在有效信号 $\rho/(1+\rho x)$ 处取值。该比较在信号强度和环境维度上都是一致的。对于规模有界的异构任务，在其可加信息曲线下，在个体任务信号满足一个显式条件时可以确定极小极大风险。同构任务则根据任务规模相对秩的大小给出四种高信号风险区间。我们构造了两个具有相同任务协方差的设计……

    arXiv:2612.16060v1 Announce Type: cross  Abstract: We study estimation of a shared low-dimensional subspace from independent Gaussian random-effects regression tasks with known rank and signal strengths. The unknown projector enters the observed distribution through a random covariance sketch. Although every pairwise Kullback-Leibler divergence is an exact scalar multiple of squared chordal distance, this coefficient does not determine estimation risk uniformly in signal strength. We prove a two-sided Hellinger comparison: at squared separation $x$, the information coefficient is evaluated at effective signal $\rho/(1+\rho x)$. The comparison is uniform in signal strength and ambient dimension. For heterogeneous tasks with bounded sizes, its additive information curve determines minimax risk under an explicit condition on individual task signals. Homogeneous tasks give four high-signal risk regimes according to task size relative to rank. We construct two designs with identical task co
    
[^21]: 你的研究循环正在测量噪声：自主实验的接受规则

    Your Research Loop Is Measuring Noise: Accept Rules for Autonomous Experimentation

    [https://arxiv.org/abs/2612.15967](https://arxiv.org/abs/2612.15967)

    该论文通过对已发表的 LLM 蒸馏与量化流水线进行 480 次重复实验，测量出自主研究循环中“效应与噪声之比”（ρ）极小，量化器本身引入的噪声与重新执行整个流水线的噪声相当，证明仅凭单次运行就接受改进的决策规则会把噪声误判为真实效应，并据此提出更合理的实验接受规则。

    

    自主研究循环现在可以无人值守地运行：智能体提出一项更改、进行训练、与现有方案对比，若数值有所提升则保留该更改。像 Karpathy 的 autoresearch 这样已部署的循环仅凭单次运行就做出决定。这种做法是否可靠取决于一个比率 ρ，即循环所追寻的效应大小与重新执行相同代码所得结果的标准差之间的比值。我们在一个已发表的 LLM 蒸馏与量化流水线上测量了这一比率：在固定的评估环境下，对 16 个条件各重复执行 30 次（共 480 次运行，记录了 7680 次超参数试验）。在 4-bit 量化之前，重复实验的标准差为 0.09–0.32 个准确率百分点；量化之后，流水线所报告的指标波动范围达 0.21–0.89。对同一个已训练模型重复量化所产生的波动，与从头重新执行整个流水线的波动大致相当：量化器自身就会引入噪声。该流水线原本旨在发现的优化器效应并未被检测到（0.00 ± 0.07 个百分点，逆方差加权）。

    arXiv:2612.15967v1 Announce Type: new  Abstract: Autonomous research loops now run unattended: an agent proposes a change, trains, compares against the incumbent, and keeps the change if the number improved. Deployed loops such as Karpathy's autoresearch decide on a single run. Whether that is sound depends on one ratio, $\rho$, between the effect the loop is hunting and the standard deviation of re-executing the same code. We measure it for a published LLM distillation-and-quantization pipeline, re-executing each of 16 conditions 30 times under a pinned evaluation environment (480 runs, 7680 logged hyperparameter trials). Before 4-bit quantization the replicate SD is 0.09-0.32 accuracy points; after it, the metric the pipeline reports varies by 0.21-0.89. Quantizing the same trained model again varies about as much as a fresh re-execution does: the quantizer adds noise of its own. The optimizer effect the pipeline was built to find is not detected (0.00 +/- 0.07 points, inverse-varian
    
[^22]: 基于因果图发现的智能体技能归因

    Agentic Skill Attribution via Causal Graph Discovery

    [https://arxiv.org/abs/2612.15898](https://arxiv.org/abs/2612.15898)

    本文提出SACD框架，将智能体与环境的交互建模为异构因果图，并通过收集技能级和行为级的干预数据来消除混杂偏差，从而揭示技能片段如何因果地影响智能体行为与任务成功的归因路径。

    

    随着大语言模型（LLM）智能体被部署在日益复杂的交互环境中，可复用的技能文档已成为存储程序性知识的一种模块化方式，这些文档可以根据需要纳入智能体的输入上下文中。然而，最近的基准测试表明，即使是精心制作的技能文档也可能包含冗余或有害的片段，从而降低任务性能。这引出了智能体技能归因问题，即研究单个技能片段如何影响任务成功。为了解决这一问题，本文提出了基于因果发现的技能归因框架SACD，该框架通过将智能体与环境的交互建模为包含任务上下文、技能片段、智能体行为和任务成功的异构图，来恢复技能-行为-结果的归因路径。SACD同时收集技能级和行为级的干预数据，以减轻观察性rollout中的混杂因素影响。（注：原摘要在此处被截断）

    arXiv:2612.15898v1 Announce Type: new  Abstract: As large language model (LLM) agents are deployed in increasingly complex interactive environments, reusable skill documents have emerged as a modular way to store procedural knowledge. These documents can be incorporated into the agent's input context as needed. However, recent benchmarks reveal that even carefully crafted skill documents can contain redundant or harmful chunks that degrade task performance. This motivates the problem of agentic skill attribution, which asks how individual skill chunks influence task success. To address this problem, this paper proposes Skill Attribution via Causal Discovery (SACD), a framework that recovers the skill-behavior-outcome attribution pathway by modeling agent-environment interactions as a heterogeneous graph over task contexts, skill chunks, agent behaviors, and task success. SACD collects both skill-level and behavior-level interventional data to mitigate confounding in observational rollo
    
[^23]: RoLGaL：基于护栏引导标签的CVR预测鲁棒学习方法

    RoLGaL: Robust Learning for CVR Prediction via Guardrail-Guided Labeling

    [https://arxiv.org/abs/2612.15876](https://arxiv.org/abs/2612.15876)

    RoLGaL框架通过标签扩散、护栏引导校正和多头条辅助架构，将调整后的标签仅用于辅助监督任务，从而在持续CVR训练中抵御非平稳标签噪声、避免灾难性遗忘，同时保持主头校准且零推理延迟开销，在Criteo数据集上实现AUC提升0.25%、LogLoss降低0.55%。

    

    现代广告排序系统通常每天或每小时更新模型，以追踪不断变化的用户行为。然而，持续训练使CVR预测面临来自误点击、延迟归因和系统伪影的异构且非平稳的标签噪声。这种带噪声的更新可能覆盖稳定的用户偏好模式，导致灾难性遗忘。我们提出了RoLGaL（基于护栏引导标签的鲁棒学习），一个面向鲁棒持续CVR训练的框架。RoLGaL结合了标签扩散、护栏引导校正和多头条辅助架构，为辅助监督构建调整后的标签。RoLGaL并不替换线上服务目标，而是将这些调整后的标签仅应用于辅助任务，在保持主头校准能力的同时提升表示鲁棒性，且不增加任何推理延迟。在Criteo Attribution数据集上，RoLGaL将AUC提升了0.25%，并将LogLoss降低了0.55%。

    arXiv:2612.15876v1 Announce Type: new  Abstract: Modern ads ranking systems update models daily or hourly to track shifting user behavior. However, continual training exposes CVR prediction to heterogeneous and non-stationary label noise from accidental clicks, delayed attribution, and system artifacts. Such noisy updates can overwrite stable user preference patterns, leading to catastrophic forgetting.   We introduce RoLGaL (Robust Learning with Guardrail-Guided Labeling), a framework for robust continual CVR training. RoLGaL combines label diffusion, guardrail-guided correction, and a multi-head auxiliary architecture to construct adjusted labels for auxiliary supervision. Rather than replacing the serving target, RoLGaL applies these adjusted labels solely to an auxiliary task, improving representation robustness while preserving primary-head calibration and adding zero inference latency.   On the Criteo Attribution dataset, RoLGaL improves AUC by 0.25% and reduces LogLoss by 0.55%.
    
[^24]: 基于对数最优渐近e值实现随机老虎机中的渐近最优后悔

    Asymptotically optimal regret in stochastic bandits via log-optimal asymptotic e-values

    [https://arxiv.org/abs/2612.15875](https://arxiv.org/abs/2612.15875)

    本文证明了单个anytime策略能在所有随机老虎机实例上达到Burnetas–Katehakis后悔下界，当且仅当存在一个能以最优速率累积对数证据的双臂渐近e过程，并进一步刻画了渐近有效e值的最大对数增长率为inf_{P∈P} D(Q‖P)。

    

    随机老虎机问题中期望后悔的Burnetas–Katehakis下界要求任何一致的赌博机策略在期望的一阶意义上至少拉取次优臂i (log T)/I_i次，其中I_i是从臂i的分布到使其严格最优的分布之间的Kullback–Leibler散度的下确界（假设非零）。我们证明，单个anytime策略在每一个实例上都达到该下界，当且仅当存在一个双臂渐近e过程（或e值）能够以最优速率累积对数证据。这一结果为研究渐近e过程（和e值）提供了动机，该概念由Chugg等人（2026）（以及Ignatiadis等人（2024））最近引入。我们证明，对于在固定备择假设Q下的独立同分布检验，在（逐点强）渐近有效性约束下，任何e过程（和e值）的最大增长率为inf_{P∈P} D(Q‖P)……

    arXiv:2612.15875v1 Announce Type: cross  Abstract: The Burnetas--Katehakis lower bound on expected regret in a stochastic bandit problem requires every consistent bandit policy to pull an inferior arm $i$ at least $(\log T)/I_i$ times to first order in expectation. Here $I_i$ is the infimum of the Kullback--Leibler divergence from the law of $i$ to a law that would make it strictly best (assumed nonzero). We prove that a single anytime policy matches this bound on every instance if and only if there exists a two-arm asymptotic e-process (or e-value) that can accumulate log evidence at the optimal rate.   This result gives us a reason to study asymptotic e-processes (and e-values), a concept only recently introduced by Chugg et al.\ (2026) (and Ignatiadis et al.\ (2024)). We show that for i.i.d.\ testing at a fixed alternative $Q$, the supremal growth rate of any e-process (and e-value) under (pointwise strongly) asymptotic validity is $\inf_{P\in\mathcal P}D(Q\Vert P)$, which is in gen
    
[^25]: 面向时间序列预测的具有时序自适应的实例相关共形预测

    Instance-Dependent Conformal Prediction with Temporal Adaptation for Time-Series Forecasting

    [https://arxiv.org/abs/2612.15806](https://arxiv.org/abs/2612.15806)

    该论文提出了一种结合实例相关自适应与时序自适应的共形预测框架，利用模型预测的不确定性归一化残差并持续更新校准窗口，使时间序列预测区间既能反映单个预测实例的难度，又能适应时间分布变化。

    

    时间序列预测需要可靠的不确定性估计，以支持风险感知的决策。尽管共形预测在可交换性假设下能提供模型无关的预测区间，并具有有限样本、分布无关的覆盖率保证，但将其应用于时间序列数据充满挑战，因为时间依赖性和非平稳性通常会破坏可交换性。现有针对时间序列的共形方法主要将校准过程适应于时间上的分布变化，而所得区间可能无法充分反映单个预测实例的难度。我们提出了一个共形预测框架，它结合了两种互补的自适应形式：实例相关自适应，通过使用模型预测的不确定性对残差进行归一化来实现；以及时序自适应，通过持续更新的共形校准窗口来实现。我们使用概率预测模型来实例化该框架（摘要在此处截断）。

    arXiv:2612.15806v1 Announce Type: cross  Abstract: Time-series forecasting requires reliable uncertainty estimates for risk-aware decision making. Although conformal prediction provides model-agnostic prediction intervals with finite-sample, distribution-free coverage guarantees under exchangeability, applying it to time-series data is challenging because temporal dependence and nonstationarity generally violate exchangeability. Existing conformal approaches for time series primarily adapt calibration to temporal distribution changes, while the resulting intervals may not adequately reflect the difficulty of individual forecast instances. We propose a conformal framework that combines two complementary forms of adaptation: instance-dependent adaptation, obtained by normalizing residuals using model-predicted uncertainty, and temporal adaptation, obtained through a continuously updated conformal calibration window. We instantiate the framework using probabilistic forecasting models whos
    
[^26]: 纵向预测驱动推断

    Longitudinal Prediction-Powered Inference

    [https://arxiv.org/abs/2612.15781](https://arxiv.org/abs/2612.15781)

    该论文提出一种纵向预测驱动推断框架，在顺序随机缺失下利用Z估计的访视集可加性对数据进行加权，将传统的“以访视为单元”与“以受试者为单元”两种方法统一为一个连续谱，从而在不完整轨迹上灵活利用机器学习预测的同时保证推断的有效性。

    

    在外部数据上训练的机器学习模型正被越来越多地用于填补纵向研究中间歇性缺失的结果。若将质量未知的预测直接当作观测结果，可能会使统计推断失效。现有的基于预测的方法旨在从预测中获得精度提升同时保持推断的有效性，但它们要么以访视为分析单元，要么以受试者为分析单元：前者忽略了受试者内部的相依性以及依赖于历史的缺失机制；后者则依赖于完整的轨迹。我们将这种二分法转化为一个连续谱。在顺序随机缺失的假设下，我们利用一般Z估计中访视集的可加性，保持受试者作为独立的分析单元，同时对数据加权并在访视集上使用预测。在谱的一端，当条件允许时，单次访视分析可以利用每一个观测到的结果；在谱的另一端，全轨迹分析则可以恢复现有的受试者层面的方法。我们证明，由每次访视观测概率的乘积所构成的权重……

    arXiv:2612.15781v1 Announce Type: cross  Abstract: Machine learning models trained on external data increasingly impute intermittently missing longitudinal outcomes. Treating predictions of unknown quality as observed outcomes can invalidate inference. Existing prediction-based methods, designed to gain precision from predictions while preserving validity, treat visits or subjects as units of analysis: the first ignores within-subject dependence and history-dependent missingness; the second relies on complete trajectories. We turn this dichotomy into a spectrum. Under sequential missingness at random, we exploit visit-set additivity in general Z-estimation, keeping subjects as independent units but weighting data and using predictions on visit sets. At one end, single-visit analysis, when feasible, uses every observed outcome; at the other, whole-trajectory analysis recovers existing subject-level methods. We show that weights formed from products of per-visit observation probabilities
    
[^27]: 用于解决气溶胶气候模拟中结构性偏差的空间输运误差模型

    Spatial Transport Error Models for Addressing Structural Biases in Aerosol Climate Simulations

    [https://arxiv.org/abs/2612.15752](https://arxiv.org/abs/2612.15752)

    该论文提出用空间输运误差模型来刻画气溶胶气候模拟中因误设定导致的结构性偏差（如特征在空间上的位移或形变），从而改进基于卫星观测的参数推断并更有效地约束有效辐射强迫的不确定性。

    

    大气气溶胶通过其对辐射传输和云形成的影响，是全球气候的重要驱动因素。衡量其贡献的一个指标是有效辐射强迫，这是气候预估中一个高度不确定的核心量。降低这种不确定性的一种途径是，通过将气候模拟器的输出与卫星气溶胶观测进行比较，来约束控制气溶胶辐射效应的物理参数。然而，这些模拟器存在系统性的误设定，在推断模型参数时必须对此加以考虑。现有方法采用加性模型差异项，但这并不一定能捕捉到我们预期的许多模拟器误设定的方式。大气动力学或气象学中的误设定可能导致空间输运误差，即所模拟的特征结构总体上是正确的，但在空间上发生了位移或形状上出现了扭曲。我们提出了一种时空……（原文摘要在此处截断）

    arXiv:2612.15752v1 Announce Type: cross  Abstract: Atmospheric aerosols are an important driver of global climate through their effects on radiation transfer and cloud formation. One measure of their contribution is Effective Radiative Forcing, a highly uncertain quantity central to climate projections. One approach to reducing this uncertainty is to constrain the physical parameters governing the radiative effect of aerosols by comparing climate simulator outputs to satellite aerosol observations. However, these simulators are systematically misspecified, which must be accounted for when inferring model parameters. Existing approaches use an additive model discrepancy term, but this does not necessarily capture how we expect many simulators to be misspecified. Misspecification in atmospheric dynamics or meteorology could lead to spatial transport errors, where the simulated structure of a feature is correct overall but displaced in space or distorted in shape. We propose a spatiotempo
    
[^28]: HellingerIEP：污染协变量偏移下的稳定域适应

    HellingerIEP: Stable Domain Adaptation under Contaminated Covariate Shift

    [https://arxiv.org/abs/2612.15735](https://arxiv.org/abs/2612.15735)

    提出HellingerIEP方法，通过将密度比的平方根参数化转化为凸优化问题，在无标签目标样本受污染的协变量偏移场景下实现稳定的域适应，并给出一致性与渐近正态性的理论保证。

    

    重要性加权是协变量偏移下域适应的标准方法，但当无标签目标样本受到污染时，直接的密度比估计可能不稳定。现有的鲁棒方法通常依赖于用户指定的修剪或重加权机制。我们研究了密度比目标函数的散度几何结构如何影响对污染的敏感性。我们提出了HellingerIEP，这是一种由变分Hellinger目标导出的非负核估计器。对密度比的平方根进行参数化可得到一个凸优化问题，并且对于固定的核字典和正则化水平，我们建立了相应正则化总体解的一致性，以及在内部性条件下的渐近正态性。在常见的平方根密度比参数化下，Hellinger、KL和Pearson的目标得分贡献分别包含 $w^{-1}$、$w^{-1/2}$ 和 $w^{1/2}$ 量级的因子。

    arXiv:2612.15735v1 Announce Type: cross  Abstract: Importance weighting is a standard approach to domain adaptation under covariate shift, but direct density-ratio estimation can be unstable when the unlabeled target sample is contaminated. Existing robust methods often rely on user-specified trimming or reweighting mechanisms. We study how the divergence geometry of a density-ratio objective affects contamination sensitivity. We introduce HellingerIEP, a nonnegative kernel estimator derived from a variational Hellinger objective. Parameterizing the square root of the density ratio yields a convex optimization problem, and, for a fixed kernel dictionary and regularization level, we establish consistency for the corresponding regularized population solution and asymptotic normality under an interiority condition. Under a common square-root ratio parameterization, the Hellinger, KL, and Pearson target-score contributions contain factors of orders $w^{-1}$, $w^{-1/2}$, and $w^{1/2}$, resp
    
[^29]: 具有未知载荷分组的矩阵因子模型的估计与推断

    Estimation and Inference for Matrix Factor Models with Unknown Loading Groups

    [https://arxiv.org/abs/2612.15700](https://arxiv.org/abs/2612.15700)

    本文提出具有潜在分组结构的矩阵因子模型，能以概率趋近于1精确恢复未知的行列分组并达到先知估计量的效果，其收敛速度仅取决于分组数目而非矩阵维度，且组级载荷与因子的估计量无需聚类调整即具有渐近正态性。

    

    本文针对高维矩阵值时间序列，提出了一种具有潜在分组结构的矩阵因子模型。行与列可能属于未知的分组，且因子载荷在每一组内部是共同的。载荷空间决定了分组成员的归属，而组内平均可得到一个具有相同因子的规模更小的矩阵因子模型。作者利用这些性质，从估计出的载荷空间中恢复分组成员归属，并基于分块平均重新估计模型。在适当的分离性与正则性条件下，分组成员能够以概率趋近于1被精确恢复，此时估计量与基于真实分组的先知估计量完全一致，其收敛速度取决于分组数量而非矩阵维度。论文进一步建立了所估计的组级载荷向量与潜在因子矩阵的渐近正态性，且无需对聚类步骤进行任何调整。

    arXiv:2612.15700v1 Announce Type: cross  Abstract: This paper develops a matrix factor model with latent group structure for high-dimensional matrix-valued time series. Rows and columns may belong to unknown groups, where factor loadings are common within each group. The loading spaces determine the group memberships, and averaging within groups yields a smaller matrix factor model with the same factors. We use these properties to recover memberships from estimated loading spaces and re-estimate the model from block averages. Under suitable separation and regularity conditions, the memberships are recovered exactly with probability approaching one, and the estimator then coincides with the oracle estimator based on the true groups. Its convergence rates involve the numbers of groups in place of the matrix dimensions. We further establish asymptotic normality for the estimated group-level loading vectors and latent factor matrices, with no adjustment needed for the clustering step. Simu
    
[^30]: A-PIKS：物理信息核方法的主动学习

    A-PIKS: Active Learning for Physics-Informed Kernel Methods

    [https://arxiv.org/abs/2612.15598](https://arxiv.org/abs/2612.15598)

    提出A-PIKS两阶段贪心主动学习算法，利用已知线性微分方程产生的微分观测来指导函数值观测点的选择，从而在给定预测精度下显著减少所需的函数值观测数量。

    

    我们研究满足已知线性微分方程的未知函数的主动学习问题。方程如何指导在何处观测函数值？方程能否减少达到给定预测精度所需的函数值观测次数，又能减少多少？我们考虑物理信息核方法（PIKS），该方法将函数值观测与对函数施加线性微分算子得到的观测相结合。我们提出A-PIKS，一种选择不确定性最高点的两阶段贪心算法。第一阶段收集微分观测，直到微分不确定性降至预设阈值以下；第二阶段利用微分数据选择函数值观测，直到值不确定性降至预设阈值以下。在无噪声设置下，我们证明了算法的有限终止性。在重构假设下，我们推导了量化两种观测预算如何降低预测不确定性的界。

    arXiv:2612.15598v1 Announce Type: cross  Abstract: We study active learning of an unknown function that satisfies a known linear differential equation. How can the equation guide where to observe function values? Can the equation reduce the number of value observations needed for a given prediction accuracy, and by how much? We consider physics-informed kernel methods (PIKS), which combine value observations with observations of a linear differential operator applied to the function. We propose A-PIKS, a two-phase greedy algorithm that selects points with the highest uncertainty. The first phase collects differential observations until differential uncertainty falls below a prescribed threshold. The second selects value observations using the differential data until value uncertainty falls below a prescribed threshold. In the noiseless setting, we prove finite termination. Under a reconstruction assumption, we derive bounds that quantify how both observation budgets reduce prediction u
    
[^31]: 有限协方差下未知尺度的精确均值估计

    Unknown-scale sharp mean estimation under finite covariance

    [https://arxiv.org/abs/2612.09049](https://arxiv.org/abs/2612.09049)

    该论文提出了在协方差有限且尺度未知情形下的均值估计器，在仅假设二阶矩有限的条件下达到了尖锐的高斯主导常数，其置信半径为 σ√(2L/N) 加上低阶余项。

    

    我们在 L→∞、d=o(L) 且 L=o(N) 的条件下，针对 R^d 中 N 个独立同分布、协方差有限且尺度未知的观测，获得了均值估计的尖锐高斯主导常数。记 σ²=‖Cov(X)‖_op（算子范数），L=log(1/δ)，R=L/d。在失败概率 δ 下，该估计器的置信半径为 σ√(2L/N)[1+O(log(2+R)/R+√(L/N)+L⁻¹)]，且对于足够大的 L、R 和 N/L，该结果在所有二阶矩有限的分布上一致成立。显式的样本量保障条件较大。确定性实现在有理数输入下运行时间为多项式比特级，在精确实数输入下仅需多项式数量的单位成本算术运算和比较。该估计器通过谱惩罚和质量容差来拟合硬修剪权重，轨迹补偿的高斯平均用于控制拟合权重。一个高斯分位数下界在 d≥4 时与维度余项的阶数相匹配。

    arXiv:2612.09049v1 Announce Type: cross  Abstract: We obtain the sharp Gaussian leading constant for mean estimation from $N$ iid observations in $\mathbb{R}^d$ with finite covariance and unknown scale as $L\to\infty$, $d=o(L)$ and $L=o(N)$. Write $\sigma^2=\|\operatorname{Cov}(X)\|_{\mathrm{op}}$, $L=\log(1/\delta)$, and $R=L/d$. The estimator has radius $\sigma\sqrt{2L/N}[1+O(\log(2+R)/R+\sqrt{L/N}+L^{-1})]$ at failure probability $\delta$, uniformly over finite-second-moment laws for sufficiently large $L$, $R$, and $N/L$. The explicit sample-size guards are large. Deterministic implementations take polynomial bit time on rational input and polynomially many unit-cost arithmetic operations and comparisons on exact-real input. The estimator fits hard-trimming weights with a spectral penalty and a mass tolerance. Trace-compensated Gaussian averaging controls the fitted weights. A Gaussian quantile lower bound matches the order of the dimension remainder for $d\ge4$.
    
[^32]: 关于学习率在专家混合ResNets中的作用

    On the role of Learning Rate in a Mixture-of-Experts ResNets

    [https://arxiv.org/abs/2612.05919](https://arxiv.org/abs/2612.05919)

    该研究发现较大的学习率能诱导专家混合ResNets模型的路由独立性，从而提升模型的泛化能力与鲁棒性，尤其在分布偏移场景下效果显著。

    

    提高学习率（LR）往往会改善模型的泛化能力和鲁棒性。我们研究了步长在专家混合模型中的作用——专家混合是现代深度学习中日益流行的一种范式。除了标准的学习动力学之外，MoE层还会为每个输入做出显式且可检查的决策。在这项工作中，我们主要分析了CIFAR数据集上的MoE ResNets。我们观察到，对于训练误差相同且负载均衡的模型，较大的学习率会诱导路由独立性。这种现象在分布偏移的情况下尤为明显。我们提供了基于几何视角的理据来支持这一现象。通过多个对照实验，我们证明该效应在各种设置下都很显著，并提供了全面的实证基准测试。

    arXiv:2612.05919v1 Announce Type: cross  Abstract: Increasing the learning rate (LR) tends to improve generalisation and robustness. We investigate the role of step size for Mixture of Experts (MoE) models - an increasingly popular paradigm in modern deep learning. Apart from standard learning dynamics, the MoE layers make explicit, in spectable decision for every input. In this work, we analyze mostly MoE ResNets on CIFAR dataset. We observe that larger LR induces route independence for models with equal training error and load balanced. These are particularly visible at the distribution shift cases. We provide geometry-based rationale supporting this phenomenon. We show that the effect is noticeable across various settings with multiple control experiments offering comprehensive empirical benchmarking.
    
[^33]: LOCAL：面向可扩展策略优化的局部曲率优势Logit回归

    LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization

    [https://arxiv.org/abs/2612.04462](https://arxiv.org/abs/2612.04462)

    该论文提出LOCAL方法，通过解析地消去状态相关偏移（SDO）并仅回归与策略相关的相对logit变化，使策略优化在函数逼近下保持局部Fisher几何，从而实现可扩展的策略优化。

    

    策略优化应当关注参数更新如何改变策略分布，而非其在参数空间中幅度的大小。自然策略梯度（NPG）和策略镜像下降（PMD）分别通过参数空间曲率和逐状态曲率来实现这一点，并且在表格型softmax策略下二者产生相同的Boltzmann策略更新。由于对所有logit加上一个共同常数不会改变策略，该更新只能在相差一个状态相关偏移（SDO）的意义上确定目标logit。因此，这一偏移在表格型设置中可以忽略不计，但我们证明在函数逼近情形下SDO会变得至关重要：在目标拟合时固定SDO会使曲率偏离局部Fisher几何。我们提出了LOCAL（局部曲率优势Logit回归），该方法通过解析方式将SDO消去，仅对与策略相关的相对logit变化进行回归。我们证明了所得目标函数能够保持局部Fisher几何……

    arXiv:2612.04462v1 Announce Type: new  Abstract: Policy optimization should account for how parameter updates change the policy distribution rather than their magnitude in parameter space. Natural policy gradient (NPG) and policy mirror descent (PMD) achieve this through parameter-space and state-wise curvature, respectively, and yield the same Boltzmann policy update for tabular softmax policies. This update determines the target logits only up to a state-dependent offset (SDO), since adding a common constant to all logits leaves the policy unchanged. While therefore negligible in the tabular setting, we show that the SDO becomes consequential under function approximation: fixing it during target fitting alters the curvature beyond the local Fisher geometry. We introduce LOCAL (Local-Curvature Advantage Logit Regression), which analytically profiles out the SDO and regresses only the policy-relevant relative logit changes. We show that the resulting objective preserves the local Fishe
    
[^34]: DDPM的理论视角：作为精确逆时扩散的去噪过程

    A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion

    [https://arxiv.org/abs/2611.39256](https://arxiv.org/abs/2611.39256)

    本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。

    

    扩散模型在生成模型领域取得了显著的成功，然而其离散时间去噪过程的理论基础仍未被充分理解。基于分数的SDE框架（Song and Ermon, 2019）将DDPM统一为连续时间逆时SDE的一种离散化，在该框架下，“精确性”是连续时间极限的性质，而非离散采样器的性质。本文研究一个互补的概念：相对于离散前向过程的精确性，即离散时间前向扩散过程是否容许一个由独立反向噪声序列构建的双射逆过程（Dasgupta et al., 2026）。我们首先证明，当代入真实的初始数据 $x_0$ 时，DDPM的去噪过程与DDPM前向扩散过程的精确离散时间逆过程相重合。随后，我们为离散时间前向扩散过程建立了一个广义框架……

    arXiv:2611.39256v1 Announce Type: cross  Abstract: Diffusion models have achieved remarkable success in generative models, yet the theoretical foundations of their discrete-time denoising processes remain less fully understood. The score-based SDE framework (Song and Ermon, 2019) unifies DDPM as a discretization of a continuous-time reverse-time SDE, and exactness in that framework is a property of the continuous-time limit rather than of the discrete sampler. In this paper we study a complementary notion: exactness with respect to the discrete forward process, i.e., whether the discrete-time forward diffusion process admits a bijective reverse built from an independent backward noise sequence (Dasgupta et al., 2026). We first show that the denoising process of DDPM, when the true initial data $x_0$ is substituted, coincides with the exact discrete-time reverse of the DDPM forward diffusion process. We then develop a generalized framework for discrete-time forward diffusion processes a
    
[^35]: 述行性下的统计推断：从政策反馈到自演化系统

    Inference under Performativity: From Policy Feedback to Self-Evolving Systems

    [https://arxiv.org/abs/2611.00438](https://arxiv.org/abs/2611.00438)

    该论文针对预测结果会反过来影响被预测目标的“述行性”现象，建立了重复风险最小化与重复梯度下降的中心极限定理，并据此将预测驱动推断（PPI）拓展至述行性场景，从而在自演化系统中实现置信区间构建与假设检验等标准统计推断。

    

    预测的述行性是指基于预测所做的决策会反过来影响其试图预测的目标本身这一现象，这种动态普遍存在于政策制定、社会科学和经济学领域，近来也出现在自演化人工智能中。在本文中，我们为述行性环境下的统计推断开发了一个端到端框架。我们的主要贡献有二：首先，我们建立了重复风险最小化和重复梯度下降的中心极限定理，使得在述行性场景中能够执行构建置信区间、进行假设检验等标准推断任务；其次，我们利用这些中心极限定理研究了述行性条件下的预测驱动推断（PPI），通过将有标签观测数据与额外无标签数据上的预测相结合，该方法能够为模型参数或策略提供更精确的估计和更紧的置信区域。

    arXiv:2611.00438v2 Announce Type: replace  Abstract: Performativity of predictions refers to the phenomenon in which prediction-informed decisions influence the very targets they aim to predict, a dynamic commonly observed in policy-making, the social sciences, and economics and, more recently, in self-evolving AI. In this paper, we develop an end-to-end framework for statistical inference under performativity. Our main contributions are twofold. First, we establish central limit theorems for repeated risk minimization and repeated gradient descent, enabling standard inferential tasks such as constructing confidence intervals and conducting hypothesis tests in performative settings. Second, we leverage these central limit theorems to study prediction-powered inference (PPI) under performativity. By combining labeled observations with predictions on additional unlabeled data, this approach can yield more precise estimates and tighter confidence regions for the model parameters or polici
    
[^36]: Stiefel流形上稀疏主成分分析的极分解上升法：精确模型、有限识别与局部收敛速率

    Polar Ascent for Sparse PCA on the Stiefel Manifold: Exact Models, Finite Identification and Local Rates

    [https://arxiv.org/abs/2610.25721](https://arxiv.org/abs/2610.25721)

    该论文提出用极分解上升法在Stiefel流形上求解块稀疏主成分分析，通过精确消去载荷得到两种块稀疏模型，并证明了算法的有限长度与最后迭代点收敛性以及局部收敛速率。

    

    我们研究具有正交得分的块稀疏主成分分析问题，将其表述为在Stiefel流形上最大化一个凸函数，并通过极分解上升法求解：每一步先对数据与当前得分之间的相关性进行软阈值处理，再将得分替换为所得梯度的极分解因子。通过精确消除载荷变量，我们得到两个块模型：阈值范数之和，该模型允许某个分量被关闭；以及它们的平方之和（A-SQ），即常用的 $\ell_1$ 块目标函数。在单分量情形下二者具有相同的最大化子，而在多分量情形下则不同；一项计算机辅助证明给出了一个双分量实例，其上二者的最大化子集合互不相交。我们证明了极分解上升法的有限长度与最后迭代点收敛性——对单分量情形无条件成立，对多分量情形在聚点处满足满秩条件下成立——同时证明了带保护的黎曼Armijo变体的相应收敛性质……

    arXiv:2610.25721v2 Announce Type: replace-cross  Abstract: We study block sparse principal component analysis with orthogonal scores, posed as the maximisation of a convex function over the Stiefel manifold and computed by polar ascent: each step soft-thresholds the correlations between the data and the current scores and replaces the scores by the polar factor of the resulting gradient. Eliminating the loadings exactly gives two block models: a sum of thresholded norms (A-SUM), which lets a component switch off, and the sum of their squares (A-SQ), the $\ell_1$ block objective in common use. They have the same maximisers for one component and different ones for several; a computer-assisted proof exhibits a two-component instance on which their maximiser sets are disjoint. We prove finite length and last-iterate convergence of polar ascent, unconditionally for one component and under a full-rank condition at cluster points for several, and of a safeguarded Riemannian Armijo variant wit
    
[^37]: 面向策略性买家的来源感知动态定价

    Source-Aware Dynamic Pricing with Strategic Buyers

    [https://arxiv.org/abs/2610.22516](https://arxiv.org/abs/2610.22516)

    本文提出了SALE定价策略，利用已验证特征进行局部化价格探索并结合自报特征校正策略性操纵，从而解决高维半参数环境下存在策略性买家操纵的来源感知动态定价问题。

    

    在现代商业中，企业和平台通常使用来自不同来源的客户特征来进行个性化定价：一些特征通过卖家记录或第三方数据进行验证，而另一些特征则由买家自行报告，可能被寻求更低价格的买家进行策略性操纵。因此，我们提出了一个新颖的来源感知框架，用于高维半参数设置下具有策略性买家的上下文动态定价，其中买家估值遵循具有未知噪声分布的稀疏线性模型。为了考虑不同特征来源在可操纵性上的差异，同时实现有效的估值学习，我们开发了来源感知的局部化探索与校准利用定价策略，该策略利用已验证的特征来局部化价格探索，并结合已验证特征与自行报告特征在利用阶段校正策略性操纵。我们的局部化探索设计允许……

    arXiv:2610.22516v1 Announce Type: cross  Abstract: In modern commerce, firms and platforms typically use customer features from different sources to personalize prices: some features are verified using seller records or third-party data, while others are self-reported and may be strategically manipulated by buyers seeking lower prices. We therefore introduce a novel source-aware framework for contextual dynamic pricing with strategic buyers in a high-dimensional semiparametric setting, where buyer valuations follow a sparse linear model with an unknown noise distribution. To account for differences in manipulability across feature sources while enabling effective valuation learning, we develop the Source-Aware Localized exploration and calibrated Exploitation (SALE) pricing policy, which draws on verified features to localize price exploration and combines verified and reported features to correct for strategic manipulation during exploitation. Our localized exploration design allows c
    
[^38]: 上下文分类：带softmax读出的线性注意力中的校准与噪声

    In-context classification: Calibration and noise in linear attention with softmax readout

    [https://arxiv.org/abs/2610.17061](https://arxiv.org/abs/2610.17061)

    该论文针对线性注意力模型的上下文二分类任务推导出测试逻辑值的渐近解析公式，将校准误差、上下文噪声与参数估计噪声分离为可解释的独立效应，并系统分析了上下文长度、预训练规模、正则化和采样温度的影响，理论预测与仿真及真实训练模型高度吻合。

    

    我们研究了在一个简单的注意力模型中进行上下文二分类的问题，该模型通过最小化逻辑损失进行训练。每个提示（prompt）都包含一个潜在的逻辑教师（logistic teacher），学习者必须从带有伯努利标签的上下文示例中推断其方向。在上下文长度与词元维度成比例、训练提示总数与维度平方成比例的高维情形下，我们推导出了测试逻辑值（test logit）的渐近预测。我们的公式清晰地将校准、测试时上下文噪声以及非各向同性的参数估计噪声分离开来，作为对上下文性能的可解释影响。我们的分析还确定了无岭可分性（ridgeless separability）区域，并探讨了上下文长度、预训练集规模、正则化以及采样温度对上下文分类性能的影响。该理论的预测与有限维仿真以及完全训练的线性注意力模型高度吻合，同时实验……

    arXiv:2610.17061v1 Announce Type: new  Abstract: We study in-context binary classification in a simple attention model trained to minimise a logistic loss. Each prompt has a latent logistic teacher, and the learner must infer its direction from Bernoulli-labeled context examples. We derive an asymptotic prediction for the test logit in a high-dimensional regime with context length proportional to token dimension, and total training prompts proportional to dimension squared. Our formula cleanly separates calibration, test-time context noise, and non-isotropic parameter-estimation noise as interpretable effects on in-context performance. Our analysis also identifies the ridgeless separability regime and addresses the effects of context length, pretraining-set size, regularisation, and sampling temperature on in-context classification performance. The theory's predictions closely agree with finite-dimensional simulations and fully trained linear-attention models, while experiments with st
    
[^39]: 老虎机何时可以离开它的锚点？非平稳性下由E-过程授权的汤普森采样

    When May a Bandit Leave Its Anchor? E-Process-Authorized Thompson Sampling under Non-stationarity

    [https://arxiv.org/abs/2610.03646](https://arxiv.org/abs/2610.03646)

    提出e-过程授权的汤普森采样（e-ATS），通过随时有效的e-过程决定非平稳环境中每只手臂何时从全历史锚点切换到折扣遗忘状态，保证平稳条件下偏离乐观汤普森采样的概率不超过设定的 $\alpha_E$，实验表明证据控制的是适应何时开始而非其是否总有益。

    

    平稳性会奖励记忆，但在发生变化之后，同样的历史可能会产生误导。我们探讨何时应当允许遗忘。E-过程授权的汤普森采样（e-ATS）为每只手臂同时维护全历史与折扣的Beta状态。一个随时有效的e-过程首先对折扣状态进行授权，随后一个可逆的相关性分数控制其影响程度。在获得授权之前，e-ATS完全遵循乐观汤普森采样（OTS）。在Beta-伯努利先验预测的平稳模型下，e-ATS偏离OTS的概率至多为所设定的 $\alpha_E$，无需拟合任何阈值。相对于e-ATS，移除授权机制使注册实验套件上的平均归一化动态伪遗憾增加了38.4%，但在文献衍生的重放套件上却降低了7.5%。因此，证据控制的是适应何时开始，而不是它是否总是有益的。

    arXiv:2610.03646v1 Announce Type: new  Abstract: Stationarity rewards memory, but after a change the same history can mislead. We ask when forgetting should be permitted. E-process-authorized Thompson sampling (e-ATS) gives each arm full-history and discounted Beta states. An anytime-valid e-process first authorizes the discounted state, then a reversible relevance score controls its influence. Before authorization, e-ATS exactly follows optimistic Thompson sampling (OTS). Under a Beta-Bernoulli prior-predictive stationary model, e-ATS's probability of ever departing from OTS is at most the chosen $\alpha_E$, without fitted thresholds. Relative to e-ATS, removing authorization increased mean normalized dynamic pseudo-regret by $38.4\%$ on the registered suite but reduced it by $7.5\%$ on the literature-derived replay suite. Therefore, evidence controls when adaptation begins, not whether it always helps.
    
[^40]: 仅为分歧付费：具有匹配标签复杂度界的模型更新无回归认证判定

    Pay Only for Disagreement: Certified No-Regression Verdicts for Model Updates with Matching Label-Complexity Bounds

    [https://arxiv.org/abs/2609.17560](https://arxiv.org/abs/2609.17560)

    论文提出DISCERN协议，利用“模型间风险差仅存在于分歧输入上且无需标签即可观测”这一关键性质，通过零标签层与仅标注分歧样本的审计层两层序贯协议，为模型更新提供无回归认证，并证明标签复杂度为rho²/ε²，相比不考虑配对关系的审计器可节省1/ρ的标注成本。

    

    每个生产模型都会被更新——通过重新训练、微调、量化或静默的供应商替换——而每次更新都存在比其替代模型表现更差的风险。我们将模型更新晋升问题形式化为认证的成对风险差审计。我们的出发点是一个支撑恒等式：两个模型之间的风险差存在于它们产生分歧的输入上，而这些输入无需标签即可观测。我们构建了DISCERN，一个序贯两层协议。零标签层仅通过无标签流量即可认证分歧率低于容差的良性更新。审计层通过anytime-valid置信序列仅对采样出的分歧样本进行标注，该序列在每个停止时刻以及任何标签路由规则下均有效，即使是对抗性的评判者也不例外。我们证明了有限样本有效性以及匹配的标签复杂度界，在速率层面为rho^2/eps^2量级，因此利用免费的分歧信息可证明地比任何不考虑配对关系的审计器节省1/rho的因子。

    arXiv:2609.17560v1 Announce Type: cross  Abstract: Every production model is updated, by retraining, fine-tuning, quantization, or a silent vendor swap, and each update risks being worse than what it replaced. We formalize update promotion as certified paired risk-difference auditing. Our starting point is a support identity: the risk difference between two models lives on the inputs where they disagree, observable without labels. We build DISCERN, a sequential two-tier protocol. A zero-label tier certifies benign updates whose disagreement rate is below tolerance from unlabeled traffic alone. An audited tier labels only sampled disagreements through an anytime-valid confidence sequence, valid at every stopping time and under any label-routing rule, even an adversarial judge. We prove finite-sample validity and matching label-complexity bounds of order rho^2/eps^2 at the rate level, so exploiting free disagreement provably saves a factor 1/rho over any pairing-blind auditor, and the gu
    
[^41]: 动力学集群模型上的薛定谔桥

    Schr\"odinger Bridges over Kinetic Swarming Models

    [https://arxiv.org/abs/2608.25281](https://arxiv.org/abs/2608.25281)

    本文提出了针对受随机扰动的惯性集群的有限时间最小能量转向方法，利用状态反馈控制实现预定端点分布间的薛定谔桥，并涵盖Cucker-Smale和Morse交互模型。

    

    arXiv:2608.25281v1 公告类型：交叉 摘要：典型的交互模型解释了复杂系统中集体行为如何从组成个体之间的相互作用中涌现。然而，在仿生集群中，仅靠相互作用可能不足以在预定时间范围内将群体引导至期望的聚合构型，而这在从靶向治疗到集体运输和紧急疏散等应用中至关重要。在本研究中，我们考虑了受随机扰动影响的惯性集群的有限时间最小能量集体转向问题。我们关注由Cucker--Smale对齐或Morse吸引-排斥相互作用驱动的多智能体系统的平均场表示。我们的目标是使用状态反馈控制，在规定的端点分布（可以是完整的相空间分布（位置和速度）或仅位置边际分布）之间引导集群。

    arXiv:2608.25281v1 Announce Type: cross  Abstract: Paradigmatic interaction models explain how collective behaviors can emerge in complex systems from interactions among the constituent agents. In bio-inspired swarms, however, interactions alone may not suffice to bring the population to a desired aggregate configuration within a prescribed time horizon, as needed in applications ranging from targeted therapy to collective transport and emergency evacuation. In the present work, we consider finite-horizon minimum-energy collective steering for inertial swarms that are subject to stochastic disturbances. We focus on the mean-field representations of these multi-agent systems driven by Cucker--Smale alignment or Morse attraction--repulsion interactions. Our objective is to steer the swarm between prescribed endpoint distributions using a state-feedback control, where the endpoint specifications can be full phase-space distributions (positions and velocities) or position marginals alone. 
    
[^42]: 自适应分布外检测中的自毒化：一个计数上界、一个校准陷阱和一个经认证的无标签开关

    Self-Poisoning in Adaptive Out-of-Distribution Detection: A Counting Bound, a Calibration Pitfall, and a Certified Label-Free Switch

    [https://arxiv.org/abs/2607.21673](https://arxiv.org/abs/2607.21673)

    该论文证明了测试时自适应OOD检测器在OOD样本稀少时必然以至少 $1-n_1/Q$ 的比例用ID样本自毒化其字典，揭示了AUROC评估与共形校准的陷阱，并提出经认证的无标签包装器Warden，通过“先决策后更新”和在私有保留集上校准来避免这一问题。

    

    测试时自适应的分布外（OOD）检测器会维护一个由看起来最像OOD的测试点组成的字典，并据此为后续点打分；当OOD输入稀少时，这些点大多数其实是分布内（ID）样本，检测器因此毒化了自己的字典。我们证明这种毒化是由计数规律所强制的，并不需要反馈回路：对于来自含有 $n_1$ 个OOD点的数据流，在任何准入规则下，由 $Q$ 个流点构成的字典中ID样本的比例至少为 $1-n_1/Q$；在1%的OOD占比下，一个已发表检测器的队列在来自60种编码器与数据集组合的3,120条数据流上平均有0.88是ID样本，在ImageNet-1K上这一比例达到0.98。这种损害很容易被误测和误修：合并的AUROC把排序损失与分数尺度漂移混为一谈，而当校准保留集对任何写入字典的组件可见时，共形校准就会失效。我们提出Warden，一个包装器，它在更新之前先做决策，在一个其他任何组件都无法读取的私有保留集上进行校准，并且

    arXiv:2607.21673v2 Announce Type: replace-cross  Abstract: Test-time adaptive out-of-distribution (OOD) detectors keep a dictionary of the test points that look most OOD and score later points against it; when OOD inputs are rare, most of those points are in-distribution (ID), and the detector poisons its own dictionary. We show that this is forced by counting and needs no feedback loop: a dictionary of $Q$ stream points from a stream with $n_1$ OOD points is at least a $1-n_1/Q$ fraction ID under every admission rule; at 1% prevalence the queue of a published detector is 0.88 ID on 3,120 streams from 60 encoder and dataset combinations and 0.98 ID on ImageNet-1K. The damage is easy to mismeasure and to misrepair: pooled AUROC mixes ranking loss with score-scale drift, and conformal calibration fails when the calibrating reserve is visible to whatever writes to the dictionary. We give Warden, a wrapper that decides before it updates, calibrates on a reserve that nothing else reads, and
    
[^43]: 用于纵向数据与事件发生时间联合建模的多模态经验贝叶斯变分自编码器

    Multimodal Empirical Bayes Variational Autoencoders for Joint Longitudinal and Time-to-Event Modeling

    [https://arxiv.org/abs/2607.13984](https://arxiv.org/abs/2607.13984)

    提出了一种多模态经验贝叶斯变分自编码器（EB-VAE），首次将纵向肿瘤测量、事件发生时间（含信息性脱落）和高维基因组协变量统一整合到单一的人群联合建模框架中。

    

    纵向肿瘤测量数据、事件发生时间信息以及高维协变量提供了关于治疗反应的互补信息，但将它们整合到单一的人群建模框架中仍然具有挑战性。我们将经验贝叶斯变分自编码器（EB-VAE）扩展到纵向数据与事件发生时间的联合建模，并在患者来源异种移植肿瘤生长数据上进行了评估。个体间变异性由潜在效应表示，这些潜在效应通过协变量条件化的经验贝叶斯先验进行正则化。解码器将这些效应映射到肿瘤体积轨迹，并结合风险模型来处理信息性脱落。我们评估了全神经网络解码器和混合半机制解码器，并通过基因条件化先验纳入了高维基因组协变量。混合EB-VAE得到的治疗效应参数与传统非线性混合效应模型的结果大致相当。

    arXiv:2607.13984v2 Announce Type: replace-cross  Abstract: Longitudinal tumor measurements, time-to-event information, and high-dimensional covariates provide complementary information about treatment response, but integrating them within a single population modeling framework remains challenging. We extend the empirical Bayes variational autoencoder (EB-VAE) to joint longitudinal and time-to-event modeling and evaluate it on patient-derived xenograft tumor-growth data. Inter-individual variability is represented by latent effects regularized by a covariate-conditioned empirical Bayes prior. The decoder maps these effects to tumor-volume trajectories and incorporates a hazard model to account for informative dropout. We evaluated fully neural and hybrid semi-mechanistic decoders and incorporated high-dimensional genomic covariates through a genetics-conditioned prior.   The Hybrid-EB-VAE yielded treatment-effect parameters broadly comparable to those of a conventional nonlinear mixed-e
    
[^44]: 用于贝叶斯混合模型的变分共识蒙特卡洛方法

    Variational Consensus Monte Carlo for Bayesian Mixture

    [https://arxiv.org/abs/2606.19643](https://arxiv.org/abs/2606.19643)

    该论文提出将变分共识蒙特卡洛方法扩展至过度拟合的贝叶斯混合模型，在联邦学习环境下自动推断簇数量和所有模型参数，从而在医疗数据无法跨节点共享的隐私约束下实现分布式贝叶斯后验推断。

    

    受健康数据的隐私性、敏感性以及共享限制的启发，我们提出了一个在联邦学习环境下（即数据无法在计算节点之间完全共享或汇总时）进行贝叶斯混合模型推断的完整流程。我们采用共识蒙特卡洛（CMC）方法，在每个数据孤岛内独立运行MCMC算法来估计局部后验分布，然后将这些分布聚合以近似完整数据的后验分布。Rabinovich、Angelino和Jordan（2015）提出的变分CMC方法将聚合步骤表述为一个变分推断问题，但他们应用于混合模型时假设簇的数量和关键混合参数是已知的。我们的主要方法学贡献是：(i) 将变分CMC扩展至过度拟合的贝叶斯混合模型，能够推断簇的数量以及所有模型参数，而无需...

    arXiv:2606.19643v2 Announce Type: replace-cross  Abstract: Motivated by the privacy, sensitivity and sharing limitations of health data, we present a comprehensive pipeline for inference of Bayesian mixture models within a federated learning setting, i.e. when data cannot be fully shared or pooled across compute nodes. We adopt a Consensus Monte Carlo (CMC) approach, in which an MCMC algorithm is run independently within each data silo to estimate local posterior distributions, which are then aggregated to approximate the posterior over the full data. The variational CMC approach of Rabinovich, Angelino and Jordan (2015) [1] frames the aggregation step as a variational inference problem, but their application to mixtures assumes the number of clusters and key mixture parameters to be known. Our main methodological contributions are: (i) an extension of variational CMC to over-fitted Bayesian mixture models that infer the number of clusters and all model parameters, without requiring co
    
[^45]: 随机网络中的有限时间队列峰值定律：几何阈值之后的对数尺度增长

    Finite-Time Queue Peak Laws in Stochastic Networks: Logarithmic Scaling After Geometric Thresholds

    [https://arxiv.org/abs/2606.18218](https://arxiv.org/abs/2606.18218)

    该论文刻画了广义开关中有限时间范围的队列峰值：即使存在资源余量，期望峰值初期仍按时间范围的平方根增长，而在超过由服务约束几何结构决定的进入阈值后，峰值至多按对数增长，且对数系数与几何结构无关。

    

    我们研究广义开关中的有限时间范围队列峰值，广义开关是一种标准的随机网络模型，其中多个队列共享受约束的服务资源。到达过程可以是非平稳的，并且可以适应系统历史，包括过去的调度决策。我们假设均匀内部余量：在每个时隙中，条件均值到达向量位于容量区域的固定收缩集内，其中容量区域是网络平均能够支持的到达速率集合。我们通过匹配的上下界刻画了每个时间范围内的队列峰值。即使存在余量，期望峰值在初期仍可能随时间范围按平方根增长。当积压水平超过一个称为进入阈值的水平后，峰值至多随时间范围按对数增长。该阈值取决于服务约束的几何结构，而对数系数则与该几何结构无关。我们还展示了状态空间坍缩可以进一步锐化该阈值（原文摘要在此处截断）。

    arXiv:2606.18218v4 Announce Type: replace-cross  Abstract: We study finite-horizon queue peaks in generalized switches, a standard stochastic-network model in which many queues share constrained service resources. Arrivals may be nonstationary and adaptive to the system history, including past scheduling decisions. We assume uniform interior slack: in each time slot, the conditional mean arrival vector lies in a fixed contraction of the capacity region---the set of arrival rates the network can support on average. We characterize the queue peak at every horizon via matching upper and lower bounds. Even with slack, the expected peak can initially grow as the square root of the horizon. Beyond a backlog level called the entrance threshold, the peak grows at most logarithmically with the horizon. The threshold depends on the geometry of the service constraints, while the logarithmic coefficient is independent of that geometry. We show how state-space collapse can sharpen the threshold by 
    
[^46]: 使用Jeffrey引导实现扩散模型的更通用控制

    Towards More General Control of Diffusion Models Using Jeffrey Guidance

    [https://arxiv.org/abs/2606.13240](https://arxiv.org/abs/2606.13240)

    提出Jeffrey引导框架，利用Jeffrey条件化规则将边际分布更新至指定目标，在最小扰动联合分布的前提下，实现对扩散模型和流模型的更通用的采样控制。

    

    扩散模型的一个关键优势在于其灵活性，因为其输出可以在采样阶段通过引导进行控制。然而，除了条件采样等简单情形之外，目标分布往往是隐式的，仅通过采样规则或启发式能量函数来定义。为了解决这一问题，我们提出了Jeffrey引导，一个有原则性的框架，从理论上将扩散模型和流模型的控制扩展到标准引导无法表达的应用场景。该方法利用Jeffrey条件化规则将边际分布更新至指定的目标分布，同时保持条件结构不变，并对联合分布产生最小的扰动。我们首先在扩散模型上通过指定连续嵌入分布作为目标来演示Jeffrey引导。以Inception嵌入作为目标时，我们通过对抗性操控实现了FID的大幅降低。

    arXiv:2606.13240v2 Announce Type: replace-cross  Abstract: A key strength of diffusion models lies in their flexibility, since their outputs can be controlled at sampling time through guidance. However, beyond simple cases such as conditional sampling, the target distribution is often left implicit, defined only through a sampling rule or a heuristic energy function. To address this, we propose Jeffrey guidance, a principled framework that extends theoretically both diffusion models and flow models control to applications beyond what standard guidance can express. It leverages Jeffrey's rule of conditioning to update marginal distributions towards a prescribed target, preserving the conditional structure and minimally perturbing the joint distribution. We first demonstrate Jeffrey guidance on diffusion models by targeting a prescribed continuous embedding distribution. With Inception embeddings as the target, we perform adversarial manipulation leading to substantial reductions in FID 
    
[^47]: DiscoverPhysics：评估大语言模型开箱即用科学思维能力的基准测试

    DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking

    [https://arxiv.org/abs/2605.26087](https://arxiv.org/abs/2605.26087)

    提出了交互式基准测试DiscoverPhysics，通过让大语言模型在物理规律刻意偏离现实的22个模拟世界中设计实验、观察轨迹数据并归纳未知的运动定律，从而将模型真正的科学推理能力与对既有物理知识的记忆区分开来。

    

    前沿大语言模型如今在各类物理评测中表现优异，但很难将其真正的推理能力与对既有科学知识的记忆区分开来。我们提出了DiscoverPhysics，这是一个交互式基准测试，要求大语言模型智能体去发现一个模拟世界的运动定律，而该世界的物理规律被刻意设置为偏离我们的现实世界。我们构建了22个这样的世界，其物理规律包括屏蔽引力、分数幂引力、多物种耦合、隐藏的类暗物质粒子、非坐标无关的物理以及随时间变化的相互作用等。每个世界由N体模拟器按需生成，智能体需要提出多轮实验方案、观察原始轨迹数据，并最终提交对该世界物理规律的自然语言解释以及所推断定律的Python代码实现。由于解决一个世界的问题需要智能体设计具有信息量的实验并不断修正其假设，该基准……

    arXiv:2605.26087v2 Announce Type: replace-cross  Abstract: Frontier LLMs now perform strongly across a wide range of physics evaluations, but it is hard to disentangle genuine reasoning from recall of established science. We introduce DiscoverPhysics, an interactive benchmark that asks a LLM agent to discover the laws of motion of a simulated world whose physics deliberately deviates from our own. We construct 22 worlds governed by, among others, screened and fractional-power gravity, multi-species couplings, hidden dark-matter-like particles, non-coordinate-free physics, and time-varying interactions. Each world is generated on demand by an N-body simulator, for which the agent proposes several rounds of experiments, observes raw trajectory data, and ultimately submits both a natural-language explanation of the world's physics and a Python implementation of the inferred law. Because solving a world requires the agent to design informative experiments and revise its hypotheses, the ben
    
[^48]: 基于混合梯度的离散-连续混合动作空间策略优化

    Policy Optimization in Hybrid Discrete-Continuous Action Spaces via Mixed Gradients

    [https://arxiv.org/abs/2605.14297](https://arxiv.org/abs/2605.14297)

    提出混合梯度策略优化（MGPO），在可微分模拟器光滑处进行反向传播，并结合路径梯度与得分函数梯度构成无偏混合梯度估计器，从而解决混合离散-连续动作空间强化学习中的梯度质量问题。

    

    我们研究混合离散-连续动作空间中的强化学习，例如离散分量选择一个模式（或索引）、连续分量在该模式内进行优化的设置——这种结构在机器人、控制和运筹问题中十分常见。标准的无模型策略梯度方法依赖于得分函数估计器，在高维设置中存在严重的信用分配问题，导致梯度质量较差。另一方面，可微分仿真通过在模拟器中进行反向传播，在很大程度上规避了这些问题，但离散动作或非光滑动力学的存在会产生有偏或无信息量的梯度。为解决这一问题，我们提出了混合梯度策略优化（MGPO），它在光滑性允许的情况下通过模拟器进行反向传播，使用一种结合路径梯度和得分函数梯度的混合梯度估计器，同时保持无偏性。我们还展示（原文在此处截断）……

    arXiv:2605.14297v2 Announce Type: replace-cross  Abstract: We study reinforcement learning in hybrid discrete-continuous action spaces, such as settings where the discrete component selects a regime (or index) and the continuous component optimizes within it -- a structure common in robotics, control, and operations problems. Standard model-free policy gradient methods rely on score-function (SF) estimators and suffer from severe credit-assignment issues in high-dimensional settings, leading to poor gradient quality. On the other hand, differentiable simulation largely sidesteps these issues by backpropagating through a simulator, but the presence of discrete actions or non-smooth dynamics yields biased or uninformative gradients. To address this, we propose Mixed Gradient Policy Optimization (MGPO), which backpropagates through the simulator wherever smoothness permits, using a mixed gradient estimator that combines pathwise and SF gradients while maintaining unbiasedness. We also sho
    
[^49]: 动态藤Copula：检测与量化时变的多变量相关性

    Dynamic Vine Copulas: Detecting and Quantifying Time-Varying Multivariate Dependence

    [https://arxiv.org/abs/2605.03061](https://arxiv.org/abs/2605.03061)

    提出动态藤Copula（DVC）方法，通过在固定藤结构的每条边上建模随时间变化的配对Copula来检测和量化时变的多变量相关性，在模拟突变场景中其样本外预测性能优于广义可加藤模型和密集高斯动态模型。

    

    多变量之间的相关性即使在秩相关保持不变的情况下也可能发生变化，且不同的变量对可能在不同时间发生变化。我们通过将固定的藤结构（vine structure）与每条边上配对Copula的时间模型相结合，定义了动态藤Copula（DVC）。我们以两种方式估计这些随时间变化的边路径：DVC-smooth（平滑版）让参数随时间变化，同时每条边保留一个Copula族；DVC-switch（切换版）则选择一个Copula族或独立状态的序列，并通过惩罚项抑制频繁变化。在涵盖六种相关性机制的240个模拟数据集上，经验证选择的DVC在两种训练规模下的全部四个突变场景中，均取得了比所实现的广义可加藤模型和密集高斯动态模型更高的平均留存对数分数。当各条边在不同时间变得活跃时，特定边的调度方案改进了预测效果；而在变化发生时，共享机制模型可能表现更好。

    arXiv:2605.03061v3 Announce Type: replace-cross  Abstract: Multivariate dependence can change even when rank correlations remain constant, and different pairs of variables may change at different times. We define a dynamic vine copula (DVC) by combining a fixed vine structure with a temporal model for the pair copula on each edge. We estimate these edge paths in two ways. DVC-smooth varies parameters over time while retaining one copula family per edge. DVC-switch selects a sequence of copula families or independence states, with penalties that discourage frequent changes. Across 240 simulated datasets spanning six dependence regimes, validation-selected DVC achieved higher mean held-out log scores than the implemented generalized additive vine and dense Gaussian dynamics in all four abrupt-change scenarios at both training sizes. Edge-specific schedules improved prediction when edges became active at different times, whereas shared-regime models could perform better when changes occur
    
[^50]: KAN 需要关注曲率：面向组合平滑性的惩罚项

    KANs need curvature: penalties for compositional smoothness

    [https://arxiv.org/abs/2605.02190](https://arxiv.org/abs/2605.02190)

    针对 KAN 激活函数的虚假高曲率振荡问题，在全部激活函数上施加曲率惩罚通常能同时降低测试误差、改善导数拟合并显著提升函数平滑性，效果优于权重衰减等通用正则化方法。

    

    Kolmogorov-Arnold 网络（KAN）通过可学习的单变量激活函数来构建模型，这一设计旨在兼顾精度与可解释性。然而，拟合效果良好的 KAN 的激活函数往往会出现虚假的高曲率振荡，使其难以解读，而标准正则化惩罚并未针对这一问题。本文表明，对整个 KAN 激活函数施加曲率惩罚，通常可以降低在真实数据与合成数据上的测试误差，使拟合出的导数明显更接近目标的真实导数，并使拟合函数更加平滑，尤其是在未加惩罚的 KAN 最为粗糙之处，例如更深的网络中。这些改进超越了权重衰减等通用正则化方法所能带来的效果。平滑激活函数的惩罚通常还能同时提升精度，这一事实进一步强化了 KAN 在科学机器学习领域的应用价值——在该领域中，预测能力与科学洞察同等重要。

    arXiv:2605.02190v2 Announce Type: replace  Abstract: Kolmogorov-Arnold networks (KANs) build models from learnable univariate activation functions, a design meant to combine accuracy with interpretability. However, the activations of well-fitting KANs tend to exhibit spurious high-curvature oscillations that make them hard to read, and standard regularization penalties do not target this. Here we show that a curvature penalty on the full KAN activation usually lowers test error on real and synthetic data, brings fitted derivatives substantially closer to the target's, and makes the fitted functions far smoother, especially where unpenalized KANs are roughest, such as in deeper networks. These gains go beyond those achieved by generic regularizers such as weight decay. That the penalty which smooths the activations usually also improves accuracy strengthens the case for KANs in scientific machine learning, where both prediction and insight matter.
    
[^51]: 最优下注财富增长率

    The optimal betting wealth growth rate

    [https://arxiv.org/abs/2604.25280](https://arxiv.org/abs/2604.25280)

    本文刻画了凯利下注博弈中财富增长的最优速率，证明其等于原假设集合双极集上的最小KL散度极限，该值一般小于文献常用的 KLinf，且当 KLinf 弱下半连续（如原假设集弱紧）时两者相等，并与假设检验中的最优 Stein 指数和 Bahadur 斜率建立了联系。

    

    本文刻画了凯利下注博弈中财富增长的最优可能速率，其场景为：针对一般的独立同分布原假设 $\Pcal$ 反复下注，而数据实际上是从任意备择分布 $Q$ 独立同分布抽取的。我们证明该速率等于 $\lim_{n \to \infty}n^{-1}\inf_{P \in (\Pcal^n)^{\circ\circ}} \KL(Q^n,P)$，其中 $\Pcal^n = \{P^n: P \in \Pcal\}$，$(\Pcal^n)^{\circ\circ}$ 是其双极集（bipolar），即该速率是可以达到的且无法被超越。这一数量一般小于文献中更常用的数量 $\KLinf(Q,\Pcal) := \inf_{P \in \Pcal}\KL(Q,P)$。我们证明，若 $\KLinf(\cdot,\Pcal)$ 在 $Q$ 处弱下半连续（w.l.s.c.），则这两个数量相等；特别地，当 $\Pcal$ 为弱紧集时即出现这种情况。对于点备择假设，同样的速率是固定第二类错误水平下的最优 Stein 指数，也是最优精确 Bahadur 斜率的一半。我们还推导了最优……（摘要在此处截断）

    arXiv:2604.25280v2 Announce Type: replace-cross  Abstract: This paper characterizes the best possible rate of growth of wealth in a Kelly betting game when repeatedly betting against a general i.i.d.\ null hypothesis $\Pcal$, but the data are drawn i.i.d.\ from an arbitrary alternative $Q$. We prove that it equals $\lim_{n \to \infty}n^{-1}\inf_{P \in (\Pcal^n)^{\circ\circ}} \KL(Q^n,P)$, where $\Pcal^n = \{P^n: P \in \Pcal\}$ and $(\Pcal^n)^{\circ\circ}$ is its bipolar, i.e.\ this rate is achievable and one cannot do better. This quantity is in general smaller than a more popular quantity in the literature, $\KLinf(Q,\Pcal) := \inf_{P \in \Pcal}\KL(Q,P)$. If $\KLinf(\cdot,\Pcal)$ is weakly lowersemicontinuous (w.l.s.c.) at $Q$, we show that the two quantities are equal; in particular, this happens when $\Pcal$ is weakly compact. For a point alternative, the same rate is the optimal Stein exponent at fixed type-II error and half the optimal exact Bahadur slope. We also derive the optima
    
[^52]: 具有置信度的层次聚类

    Hierarchical Clustering With Confidence

    [https://arxiv.org/abs/2512.06522](https://arxiv.org/abs/2512.06522)

    本文提出一种随机化层次聚类方法，通过在树状图每个节点构建有效p值并结合自适应α消耗程序来估计聚类数量，为聚类结果的可靠性提供了统计置信度保证。

    

    凝聚层次聚类是探索数据集中观测值之间相互关系的最广泛使用的方法之一。然而，其贪婪的本性使得它对数据中的微小扰动高度敏感，常常产生不同的聚类结果，使得难以区分真实的结构和虚假的模式。在本文中，我们展示了如何通过对层次聚类进行随机化来实现基于所得聚类结构的有效假设检验，进而用于估计数据中的稳定聚类。我们提出了一种简单的随机化方案，以及一种在层次聚类树状图每个节点上构建有效p值的方法，该p值量化了反对执行该次合并的证据强度。利用这些p值，我们开发了一种自适应的α消耗程序来估计聚类的数量，并对聚类数量的高估提供了概率保证。在模拟实验中的结果表明……

    arXiv:2512.06522v3 Announce Type: replace-cross  Abstract: Agglomerative hierarchical clustering is one of the most widely used approaches for exploring how observations in a dataset relate to each other. However, its greedy nature makes it highly sensitive to small perturbations in the data, often producing different clustering results and making it difficult to separate genuine structure from spurious patterns. In this paper, we show how randomizing hierarchical clustering enables valid hypothesis testing based on the resulting structure, which can then be used to estimate stable clusters in the data.   We propose a simple randomization scheme together with a method for constructing a valid p-value at each node of the hierarchical clustering dendrogram that quantifies evidence against performing the merge. Using these p-values, we develop an adaptive $\alpha$-spending procedure to estimate the number of clusters, with a probabilistic guarantee on overestimation. Experiments on simula
    
[^53]: 在可能不存在组间分离情形下的潜在分组面板模型稳健推断方法

    Robust Inference Methods for Latent Group Panel Models Under Possible Group Non-Separation

    [https://arxiv.org/abs/2511.18550](https://arxiv.org/abs/2511.18550)

    该论文提出了基于选择性条件推断的潜在分组面板模型假设检验方法，即使组间系数不存在分离时也能实现有效且水平正确的统计推断。

    

    我们针对系数具有潜在分组结构的线性面板模型中的一般线性假设，发展了稳健推断方法。由于分组和系数是从同一数据中估计得到的，有效的推断必须考虑分组估计带来的不确定性。我们采用基于Wald统计量在给定估计分组条件下分布的选择性条件推断方法。该条件分布是一个截断的χ²分布，我们对两种估计量分别给出了解析刻画。即使在不存在组间分离（即各组的特定系数之间未被分离）的情况下，所提出的检验程序仍然有效。当组间分离成立时，这些检验保持正确的检验水平，且功效损失很小。在误差服从高斯分布且协方差已知的情形下，我们的检验是精确的，允许序列相关和截面相关；在一般误差且协方差经过估计的情形下，检验渐近有效。与多数聚类后推断文献不同……

    arXiv:2511.18550v3 Announce Type: replace  Abstract: We develop robust inference for general linear hypotheses in linear panel models with latent group structure in the coefficients. Because groups and coefficients are estimated from the same data, valid inference must account for group-estimation uncertainty. We use selective conditional inference based on the Wald statistic's distribution given the estimated groups. This conditional distribution is a truncated $\chi^2$ distribution and is characterized analytically for each of two estimators. The procedures remain valid even without group separation, that is, when group-specific coefficients are not separated. When separation holds, they remain correctly sized and lose little power. Our tests are exact under Gaussian errors with known covariance, allowing serial correlation and cross-sectional dependence, and asymptotically valid under general errors with estimated covariance. Unlike much of the post-clustering inference literature f
    
[^54]: 收缩至无穷：通过膨胀线性模型中的最小范数插值器降低测试误差

    Shrinkage to Infinity: Reducing Test Error by Inflating the Minimum Norm Interpolator in Linear Models

    [https://arxiv.org/abs/2510.19206](https://arxiv.org/abs/2510.19206)

    该研究发现，在协变量高度各向异性且维度发散的高维线性回归中，用一个大于1的常数膨胀（而非收缩）最小ℓ₂范数插值器反而能改善泛化误差，颠覆了传统正则化收缩的理念。

    

    Hastie等人（2022）发现在具有各向同性协变量 $x\in \mathbb{R}^d$、$n$ 个样本且 $d/n$ 固定的高维线性回归 $y=\beta^Tx + \epsilon$ 中，岭正则化至关重要。然而，Hastie等人（2022）也指出，当协变量是各向异性的且 $\beta$ 与总体协方差的最大特征值对齐时，“情况在性质上有所不同”。在本文中，我们针对具有高度各向异性协方差且 $d/n$ 发散的线性回归，对这一观察进行了精确刻画。我们从理论和实证上都发现，简单地用一个大于1的常数放大（或膨胀）最小 $\ell_2$ 范数插值器可以改善泛化误差。这与传统的正则化/收缩方法形成鲜明对比。此外，我们使用数据分割技术来构建一致估计器，其泛化误差可与……相媲美。

    arXiv:2510.19206v3 Announce Type: replace-cross  Abstract: Hastie et al. (2022) found that ridge regularization is essential in high dimensional linear regression $y=\beta^Tx + \epsilon$ with isotropic co-variates $x\in \mathbb{R}^d$ and $n$ samples at fixed $d/n$. However, Hastie et al. (2022) also notes that when the co-variates are anisotropic and $\beta$ is aligned with the top eigenvalues of population covariance, the "situation is qualitatively different." In the present article, we make precise this observation for linear regression with highly anisotropic covariances and diverging $d/n$. We find (both theoretically and empirically) that simply scaling up (or inflating) the minimum $\ell_2$ norm interpolator by a constant greater than one can improve the generalization error. This is in sharp contrast to traditional regularization/shrinkage prescriptions. Moreover, we use a data-splitting technique to produce consistent estimators that achieve generalization error comparable to 
    
[^55]: 为什么以及何时 Transformer 无法在上下文中进行时间序列预测？

    Why and When Do Transformers Fail to Forecast Time Series In-Context?

    [https://arxiv.org/abs/2510.09776](https://arxiv.org/abs/2510.09776)

    该论文从理论上揭示了 Transformer 在上下文时间序列预测中失败的根本原因——线性注意力对数据规模的响应与最优预测存在失配，导致单层模型超额风险为 $1/n$ 量级、$L$ 层模型下界为 $n^{-(3^L-1)/2}$ 量级，且随机尺度可能使超额风险无法随上下文长度增长而消失。

    

    尽管近期已有许多工作尝试将基于 Transformer 的大型语言模型应用于时间序列预测（TSF），该任务仍然具有挑战性。实证研究表明，即使是最强大的 Transformer 也常常无法超越更简单的线性模型，而造成这一差距的理论原因至今仍鲜为人知。我们发现了预测结果对数据规模响应方式上的失配：将所有过去值翻倍会使最优预测翻倍，但在我们的模型中，单层线性注意力的预测却会被放大八倍。为了逼近最优预测，注意力机制必须从窗口中估计并补偿数据尺度。对于高斯数据，单层模型在上下文长度为 $n$ 时产生的超额风险为 $1/n$ 量级，而 $L$ 层模型则被 $n^{-(3^L-1)/2}$ 量级的项所下界。随机尺度可能使超额风险始终占可预测方差的一个正比例，即使 $n$ 不断增长。在有界参数条件下，一个 softmax

    arXiv:2510.09776v2 Announce Type: replace-cross  Abstract: Time series forecasting (TSF) remains challenging despite recent efforts to adapt Transformer-based large language models to it. Empirical studies show that even powerful Transformers often fail to outperform simpler linear models, and the theoretical reasons for this gap remain poorly understood. We identify a mismatch in how forecasts respond to the scale of the data: doubling every past value doubles the optimal forecast but multiplies the forecast of one layer of linear attention in our model by eight. To approximate the optimal forecast, attention must estimate and compensate for the scale from the window. For Gaussian data, the resulting excess risk is of order $1/n$ for a single layer with context length $n$ and is bounded below by a term of order $n^{-(3^L-1)/2}$ for $L$ layers. A random scale can make the excess risk a positive fraction of the predictable variance even as $n$ grows. With bounded parameters, one softmax
    
[^56]: 一种用于加速贝叶斯最优实验设计的可靠增量变分模型

    A Reliable Incremental Variational Model for Accelerating Bayesian Optimal Experimental Design

    [https://arxiv.org/abs/2507.15235](https://arxiv.org/abs/2507.15235)

    该论文提出可靠增量变分模型（RIVM），通过对任务信息引起的预测增量进行变分近似来加速基于信息的贝叶斯最优实验设计，在修正为零时可精确恢复预测分布并保证零信息增益的可靠性，从而显著降低选点成本。

    

    现代工程可靠性评估——涵盖稀有事件失效概率估计、参数推断以及复杂物理代理模型构建——高度依赖昂贵的数值模拟，这使得在有限评估预算下进行序贯数据获取变得至关重要。在基于信息的贝叶斯最优实验设计（BOED）中，选择下一次评估的代价可能十分高昂，因为它需要反复构建任务条件化的预测分布并进行数值积分。为了克服这一瓶颈，我们提出了可靠增量变分模型（RIVM），作为一个统一的核心模型，通过变分方法来近似由任务信息引起的预测增量。RIVM学习对当前预测分布的一个修正项；当该修正为零时，模型能够精确恢复当前预测分布并赋予零信息增益。基于RIVM，我们构建了两种加速的BOED实现方案。

    arXiv:2507.15235v2 Announce Type: replace-cross  Abstract: Modern engineering reliability assessment---spanning rare-event failure probability estimation, parameter inference, and complex physics surrogate construction---relies heavily on expensive numerical simulations, making sequential data acquisition essential under tight evaluation budgets. In information-based Bayesian optimal experimental design (BOED), selecting the next evaluation can be costly because it requires repeated construction of task-conditioned predictive distributions and numerical integration. To overcome this bottleneck, we propose a Reliable Incremental Variational Model (RIVM) as a unified core model that variationally approximates predictive increments induced by task information. RIVM learns a correction to the current predictive distribution; when the correction is zero, it recovers that distribution exactly and assigns zero information gain. Built upon RIVM, we instantiate two accelerated BOED realizations
    
[^57]: 逆问题与数据同化的机器学习

    Machine Learning for Inverse Problems and Data Assimilation

    [https://arxiv.org/abs/2410.10523](https://arxiv.org/abs/2410.10523)

    本书以统一的贝叶斯数学框架系统阐述了机器学习在逆问题与数据同化中的应用，围绕变分近似、学习先验、输运与摊销四大核心思想组织内容，并自成一体系中介绍了所需的机器学习基础概念。

    

    机器学习正在改变研究者将数学模型与数据相结合的方式，其应用涵盖从医学成像到天气与气候预测等领域。本书对逆问题（从间接测量中推断未知参数）和数据同化（从序贯观测中估计动力系统的演化状态）这两个方向的发展给出了统一的数学阐述。两者均以贝叶斯框架进行表述，从而能够实现有原则的不确定性量化。第一部分与第二部分并行讨论这两个主题，围绕四个核心思想展开：变分近似、学习先验、输运以及摊销。第三部分自成体系地概述了支撑这些方法的机器学习基础概念：度量、散度与评分规则；神经网络及其他函数逼近器；生成模型；时间序列预测；以及优化与采样。

    arXiv:2410.10523v4 Announce Type: replace-cross  Abstract: Machine learning is changing how researchers combine mathematical models with data, in applications from medical imaging to weather and climate prediction. This book gives a unified mathematical account of these developments for inverse problems, where unknown parameters are inferred from indirect measurements, and data assimilation, where the evolving state of a dynamical system is estimated from sequential observations. Both are framed in Bayesian terms, enabling principled uncertainty quantification.   Parts I and II address these two topics in parallel, organized around four principal ideas: variational approximation, learning the prior, transport, and amortization. Part III gives a self-contained overview of the underpinning machine learning concepts: metrics, divergences, and scoring rules; neural networks and other function approximators; generative models; time-series forecasting; and optimization and sampling. Alongsid
    
[^58]: 基于Wasserstein路径空间散度的流生成模型鲁棒性与结构保持

    Robustness and Structure Preservation in Flow-Based Generative Models via Wasserstein Path-Space Divergences

    [https://arxiv.org/abs/2410.01244](https://arxiv.org/abs/2410.01244)

    该论文提出了一种新颖的Wasserstein-1路径空间散度及不确定性传播定理，无需密度或非退化噪声即可约束终端分布间的距离，可处理退化扩散系数与奇异测度，并在流匹配的确定性极限下依然有效。

    

    我们针对随机和确定性动力学引入了一种新颖的Wasserstein-1（$W_1$）路径空间散度，并建立了Wasserstein不确定性传播（WUP）定理，该定理通过所提出的散度来约束终端分布之间的$W_1$距离，而该散度可等价地由底层漂移之间的加权$L^2$偏差以及初始测度之间的$W_1$距离来刻画。该证明是概率性的，既不需要密度函数也不需要非退化噪声，其对偶伴随Feynman-Kac公式为单个观测量提供了精确的面向目标的误差表示。该框架适用于时变且可能退化的扩散系数、经验测度和奇异测度，并且在流匹配的确定性极限下仍然有效。与基于KL散度的不确定性量化界不同，它不要求路径测度具有绝对连续性，因此始终保持良好定义。

    arXiv:2410.01244v3 Announce Type: replace-cross  Abstract: We introduce a novel Wasserstein-1 ($W_1$) path-space divergence for stochastic and deterministic dynamics and establish a Wasserstein Uncertainty Propagation (WUP) theorem that bounds the $W_1$ distance between terminal distributions by the proposed divergence, equivalently characterized by a weighted $L^2$ discrepancy between the underlying drifts and the $W_1$ distance between their initial measures. The proof is probabilistic and requires neither densities nor nondegenerate noise, and its dual adjoint Feynman-Kac formulation provides an exact goal-oriented error representation for individual observables. The framework accommodates time-varying and possibly degenerate diffusion coefficients, empirical and singular measures, and remains valid in the deterministic limit of flow matching. Unlike KL-based uncertainty quantification bounds, it does not require absolute continuity of path measures and therefore remains well-define
    
[^59]: 拥抱差距：变分自编码器实现独立机制分析

    Embrace the Gap: VAEs Perform Independent Mechanism Analysis

    [https://arxiv.org/abs/2206.02416](https://arxiv.org/abs/2206.02416)

    该论文证明了在近确定性解码器的极限下，VAE的最优编码器会近似逆转解码器（即“自洽性”），从而使ELBO收敛为一个正则化的对数似然，赋予VAE执行独立机制分析的能力。

    

    变分自编码器（VAE）是建模复杂数据分布的一种流行框架；它们可以通过最大化证据下界（ELBO）的变分推断进行高效训练，但代价是与精确的（对数）边缘似然之间存在差距。虽然VAE通常被用于表示学习，但为什么最大化ELBO能够产生有用的表示尚不清楚，因为未经正则化的最大似然估计无法逆转数据生成过程。然而，VAE在这一任务上往往能取得成功。我们试图通过研究在近乎确定性解码器极限下的非线性VAE来阐明这一看似矛盾的悖论。我们首先证明，在这种情形下，最优编码器会近似地逆转解码器——这是一个被广泛使用但未经证明的猜想——我们将其称为“自洽性”。利用自洽性，我们证明ELBO收敛于一个正则化的对数似然。这使得VAE能够进行独立机制分析。

    arXiv:2206.02416v4 Announce Type: replace-cross  Abstract: Variational autoencoders (VAEs) are a popular framework for modeling complex data distributions; they can be efficiently trained via variational inference by maximizing the evidence lower bound (ELBO), at the expense of a gap to the exact (log-)marginal likelihood. While VAEs are commonly used for representation learning, it is unclear why ELBO maximization would yield useful representations, since unregularized maximum likelihood estimation cannot invert the data-generating process. Yet, VAEs often succeed at this task. We seek to elucidate this apparent paradox by studying nonlinear VAEs in the limit of near-deterministic decoders. We first prove that, in this regime, the optimal encoder approximately inverts the decoder -- a commonly used but unproven conjecture -- which we refer to as {\em self-consistency}. Leveraging self-consistency, we show that the ELBO converges to a regularized log-likelihood. This allows VAEs to per
    

