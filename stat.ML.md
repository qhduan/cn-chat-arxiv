# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [HIVE: Graph-Valued Probabilistic Latent Memory for Cooperative Multi-Agent Language Models](https://arxiv.org/abs/2612.11675) | 该论文提出HIVE架构，以持久的概率潜在图作为学习到的潜在通信介质，整合多智能体的分布式经验并直接调节各智能体的观测与策略网络，从而通过学习到的组织与协调来扩展集体智能，突破了传统“解码为语言再重新编码”的多智能体通信范式。 |
| [^2] | [Beyond Terminal Objectives: Bayesian Experimental Design with Multistep Actions & Losses](https://arxiv.org/abs/2612.11654) | 本文提出MA-BED方法，将损失驱动的贝叶斯实验设计扩展为在采集轨迹全程纳入中间动作与损失，从而支持需要中途动作及实验终点未知或随机的场景，并通过缩短信用分配来稳定长时程优化。 |
| [^3] | [Interpretable Multimodal Data Fusion via Optimal Transport Alignment and Feature Graph Embedding](https://arxiv.org/abs/2612.11624) | 提出了可解释的多模态融合框架OT-FGNet，通过特征级最优传输对齐异构模态、利用XGBoost构建联合特征图并获得图嵌入表示，再以残差深度前馈网络完成预测，同时为对齐过程提供了理论保证。 |
| [^4] | [Inference-Time Self-Aligned Drift for Few-Step Flow Matching](https://arxiv.org/abs/2612.11580) | 提出推理时自对齐漂移（SADrift）框架，通过速度历史漂移校正与基于精确局部OU转移、噪声尺度经模型响应校准的局部随机细化相结合，有效恢复少步流匹配采样中丢失的分布多样性。 |
| [^5] | [Optimal-Value Estimation in Linear Bandits: Geometry, Randomization, and Adaptivity](https://arxiv.org/abs/2612.11476) | 该论文证明线性老虎机中仅估计最优值（而非识别最优动作）所需的样本复杂度依赖于动作集的几何形状：在欧几里得球上可比动作识别节省 $d$ 倍样本，但在超立方体（包括 $\{0,1\}^d$ 及其满维仿射像）上极小极大样本复杂度为 $\Theta(d^2/(\varepsilon^2\log d))$，仅节省 $\log d$ 倍。 |
| [^6] | [Syntheto: Optimizing the Utility of Differentially Private Synthetic Text with Pipeline Search](https://arxiv.org/abs/2612.11466) | 提出了Syntheto框架，将现有差分隐私文本合成方法组合成流水线，通过端到端隐私核算校准隐私预算并私密搜索最优流水线，从而自动最大化差分隐私合成文本的效用。 |
| [^7] | [Posterior-Width UCB: Nearly Tight Bayesian Cumulative Regret Bound via Sharp Exploration Coefficients](https://arxiv.org/abs/2612.11358) | 该论文提出无需调参的后验宽度UCB（PW-UCB）算法，证明了SE核下后验宽度的最坏情况阶为√(log log n)，从而获得近乎紧凑的贝叶斯累积遗憾界。 |
| [^8] | [Settling Pure Differentially Private Covariance Estimation](https://arxiv.org/abs/2612.11336) | 本文彻底解决了纯差分隐私下的协方差矩阵估计问题——证明大样本情形下K-范数机制对所有Schatten范数均为最优，并在中等样本情形下基于扰动-投影框架提出了更优的高效算法，同时给出了匹配的信息论下界。 |
| [^9] | [Projected Stochastic Gradient Langevin Dynamics for Constrained Sampling on Non-convex Domains](https://arxiv.org/abs/2612.11298) | 该论文为约束域和势函数均为非凸情形下的投影随机梯度朗之万动力学（P-SGLD）建立了首个定量收敛保证，证明在无偏随机梯度条件下算法的最后迭代可按规定的采样精度收敛到目标分布。 |
| [^10] | [Information-Exploration Duality Under Identification: Sharp Regret Constants, Probe-Variance Caps, and the Alignment Price of Confounding](https://arxiv.org/abs/2612.11287) | 该论文揭示了混杂环境下因果效应辨识中“信息获取即控制误差”的对偶关系，推导出 √T 局部极小极大遗憾的紧致常数并证明单次固定幅度探测后坚定执行即可达到最优，同时给出每轮探测方差上限下逐时间跨度精确贝叶斯最优的探测策略，其核心论证经 Rocq 机器验证。 |
| [^11] | [Support Vector Machines as Degenerate Fermi and Bose Systems: Exclusion, Residual Entropy and Condensation in Margin Classifiers](https://arxiv.org/abs/2612.11257) | 本文揭示了软间隔SVM在统计物理上等价于零温极限下自洽费米气体的最大熵支持分配（硬间隔SVM则对应玻色系统），并证明了一条残余熵定律：当最优解不唯一时，零温极限会选取最大熵解。 |
| [^12] | [miniREM: a few-pass EM algorithm for Gaussian mixtures](https://arxiv.org/abs/2612.11252) | miniREM是一种仅需设置遍历次数的小批量EM算法，它沿用e-means的批大小与步长公式，并通过比较分裂的对数似然增益与移除成本来智能地移除并分裂混合成分，从而在少数几次数据遍历中完成高斯混合模型的拟合。 |
| [^13] | [Proving Nonidentifiability in Causal Inference and Missing Data Problems by Extending Elementary Constructions](https://arxiv.org/abs/2612.11242) | 本文提出了从已有构造扩展生成新的不可识别性构造的工具，证明了对响应指标和代理变量之外的变量施加忠实性约束无法使不可识别量变为可识别，并据此证明了数据融合问题中的不可识别性、推导出缺失数据问题中目标律不可识别的新图判据。 |
| [^14] | [Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths](https://arxiv.org/abs/2612.11172) | 该论文提出Q-过滤解码（QFD）方法，在解码的每一步移除导致成功生成概率低于阈值的候选token，从而在提高大语言模型响应成功率的同时控制不必要的干预、保留模型原有的优势能力。 |
| [^15] | [Generative Modeling via Nonparametric Kernel Score Matching](https://arxiv.org/abs/2612.11087) | 提出了一种基于非参数核得分匹配估计器的单步生成模型，通过直接最小化未平滑的KL散度并利用闭式得分估计进行训练，无需辅助网络即可实现噪声到数据的单步高效映射。 |
| [^16] | [Robust Experimental Design Should Target Actions, Not Uncertainty](https://arxiv.org/abs/2612.11038) | 该论文提出ARED框架，将实验设计的目标从降低不确定性转向行动的稳健性，通过对候选模型集合构建正则化极小极大优化并闭式求解，使数据采集策略在模型错误设定下依然可靠。 |
| [^17] | [When Does SGD Learn a Single Neuron beyond Gaussian Inputs?](https://arxiv.org/abs/2612.11027) | 该论文将SGD学习单个神经元的高斯样本复杂度保证推广到了非高斯但独立的输入情形——当目标方向分散于坐标上时，或在分布对称且目标 $\ell_4$ 范数较小时，SGD仍以高斯速率学习，同时指出稀疏目标（如Rademacher输入下的单坐标目标）会使该保证失效。 |
| [^18] | [Population Robustness and Uncertainty Quantification under Local Tilts](https://arxiv.org/abs/2612.10912) | 该论文提出基于影响泛函的局部倾斜分析框架，用于量化总体分布倾斜下的统计稳健性、识别最具影响力的倾斜方向并构建参数置信集。 |
| [^19] | [Best-of-N Selection with Discrete Judges: Exact Analysis and Rubric Design](https://arxiv.org/abs/2612.10757) | 本文首次针对离散评分裁判的Best-of-N测试时选择推导出期望选择质量的精确解析表达式，揭示性能上限由最高分候选质量决定、收敛速度由最高分频率控制，并证明通过精心设计评分标准（如调整最高分阈值）可在不增加裁判调用的情况下将选择质量提升0.93个标准差。 |
| [^20] | [Small Steps or Many Trees? An Exact Theory of Boosting in High Dimensions](https://arxiv.org/abs/2612.10720) | 该论文用随机矩阵理论推导出高维梯度提升的精确测试准确率公式，证明学习率并非正则化器而只是缩放随机基学习器的噪声，并揭示每轮平均 M 棵随机树等价于将学习率除以 M，从而可将训练轮数减少 M 倍以加速分布式训练。 |
| [^21] | [On Identifying Optimal Units with Partially Specified Causal Models](https://arxiv.org/abs/2612.10612) | 该论文针对参数部分未知的结构因果模型形式化了“最优单元可识别性”问题，证明即使无法计算因果目标函数的具体取值，最优单元有时仍可被唯一确定，从而放宽了单元选择问题对模型参数完全已知的依赖。 |
| [^22] | [AccentGrad: Diffusion-Based Accent Conversion with Density Ratio Guidance and Phonetic Embedding Conversion](https://arxiv.org/abs/2612.10594) | 提出AccentGrad，一种无需目标重音参考语音的扩散模型重音转换框架，通过密度比引导和语音嵌入转换在分布与表示两个层面实现非平行训练下的重音控制。 |
| [^23] | [Optimal Transfer Learning for Human Preference Scores from Heterogeneous Machine Judges with Application to LLM Rankings](https://arxiv.org/abs/2612.10590) | 提出基于Bradley–Terry模型的自适应偏好迁移估计器APTE，通过挖掘异构机器评判者共享的低维偏好空间并将迁移估计与仅人类数据估计自适应聚合，实现了最优的人类偏好分数估计，可用于改进大语言模型排序。 |
| [^24] | [HERA: High Effective Rank Adaptation via Kronecker-Structured Bases for Parameter-Efficient Fine-Tuning](https://arxiv.org/abs/2612.10249) | 该论文提出HERA方法，通过SVD将增量权重解耦为输入基、谱缩放和输出基，并利用Kronecker结构参数化这些基，在参数高效微调中以低参数量实现高有效秩更新，突破LoRA低秩约束对复杂推理任务的限制。 |
| [^25] | [Scalable joint learning of shared and state-specific directed networks from multi-state count data](https://arxiv.org/abs/2612.10244) | 提出了一种基于负二项似然与可微无环性约束的可扩展联合学习方法，可同时从多状态计数数据中学习共享骨干网络与各状态特异的有向无环图。 |
| [^26] | [The Sharp Damping Threshold for Point Convergence of Nesterov Flow](https://arxiv.org/abs/2612.10225) | 本文确定了 Nesterov 流点收敛的精确阻尼阈值为 $\alpha=3$，并证明当 $0<\alpha<3$ 时存在光滑凸函数使 Nesterov 轨迹发散至无穷（尽管目标函数值仍收敛），从而完整解决了该长期开放问题。 |
| [^27] | [Local Analyticity and Optimal Statistical Rates for Diffusion Models](https://arxiv.org/abs/2612.10145) | 该论文通过证明高斯去噪函数在噪声观测与噪声尺度上的联合局部解析性，并利用规模可控的深度ReLU网络逼近去噪函数，证明了扩散模型对亚高斯分布的估计可达到最优总变差误差速率 $\widetilde{O}(n^{-\beta/(2\beta+d)})$。 |
| [^28] | [lightRF: Accelerating Random Forests with Continuous Optimization](https://arxiv.org/abs/2612.10101) | 该论文提出 lightRF 算法，利用 CART 分裂准则在大规模数据上的局部光滑性，用快速梯度下降优化替代穷举搜索，从而有效加速具有高基数和连续特征的随机森林训练。 |
| [^29] | [Regret-Me-Not: Certifying Training Order via Subset-Bellman Inequalities](https://arxiv.org/abs/2612.10093) | 本文提出利用子集贝尔曼不等式高效认证训练更新顺序带来的“终端遗憾”，仅需枚举极小部分顺序即可获得近乎精确的最优性差距证书。 |
| [^30] | [Local Manifold Identification with Latent Linear Models and OT Flows](https://arxiv.org/abs/2612.10081) | 该论文证明最优传输映射能够保持流形结构，并提出通过预训练最优传输流映射潜在线性模型的方法，显著降低线性近似误差，从而从噪声观测中更好地恢复查询点附近的局部流形。 |
| [^31] | [Trigger-Blind Collision Identification from Routine Vehicle Telematics Using Kinematic and Post-Trip Evidence](https://arxiv.org/abs/2612.10073) | 提出一种不依赖触发记录的回顾性框架，仅用车队车辆的常规GPS远程信息数据，通过提升多示例学习与逻辑回归识别遗漏的碰撞事件并估计碰撞时刻。 |
| [^32] | [Generative Couplings via Majorization-Minimization](https://arxiv.org/abs/2612.10032) | 该论文将深度生成建模统一表述为耦合分布空间上的泛函最小化问题，并通过主化-最小化框架进行迭代求解，从而将漂移模型、WGAN、流匹配和整流流等多种生成方法的学习更新纳入同一理论框架。 |
| [^33] | [Transfer Learning for Robust Functional Linear Regression](https://arxiv.org/abs/2612.09977) | 本文提出将自适应Huber回归与迁移学习相结合的稳健函数线性回归框架，通过基于一维密度估计的重要性加权规避维数灾难，有效应对异常值、重尾噪声和小样本量带来的挑战。 |
| [^34] | [Adaptive Residual Transport for Counterfactual World Models](https://arxiv.org/abs/2612.09871) | 提出自适应残差迁移（ART）方法，通过分离协方差尺度与形状来自动选择扰动几何结构，将观测到的事实残差准确迁移到替代动作下，同时分别处理共享预测误差与读出噪声，从而提升反事实世界模型的预测精度。 |
| [^35] | [Linear Contextual Bandits with Quasi-Optimism](https://arxiv.org/abs/2612.09742) | 该论文提出准乐观原则及EQOL算法框架，用封顶二次奖励替代传统UCB置信半径奖励，使指标无需严格乐观，仍能恢复 $\tilde{O}(d\sqrt{T})$ 的极小极大遗憾界。 |
| [^36] | [Making Self-Play Generalize for LLM Recursive Self-Improvement](https://arxiv.org/abs/2612.09570) | 本文提出泛化奖励自我博弈（GRSP）范式，直接以出题任务在未见困难探测任务上引发的跨任务泛化增益（R_gen）作为奖励，克服了传统仅以通过率为目标的自我博弈的“方向性盲区”，使大语言模型的递归自我改进能够真正泛化。 |
| [^37] | [SKIP-BO: Structural knowledge-informed priors with a kernel ensemble for constrained Bayesian optimization](https://arxiv.org/abs/2612.09521) | SKIP-BO框架通过集成多个Matérn核的采集函数，并结合由大型语言模型从结构力学知识中提取的设计变量特定长度尺度先验进行最大后验估计，显著提升了昂贵结构设计中约束贝叶斯优化的早期搜索效率。 |
| [^38] | [Shapley Density: A Population Approach to Data Valuation](https://arxiv.org/abs/2612.09480) | 该论文提出“Shapley密度”这一总体极限概念，证明了适当缩放的数据Shapley值以 $n^{-1/2}$ 的速率收敛到该总体量，并通过与非原子博弈的Aumann-Shapley值建立联系，为总体层面的数据估值提供了公理化基础和更便于解释与统计推断的框架。 |
| [^39] | [Minimax Optimality of the Moderated MMD and Empirical Moderated MMD Based Two-Sample Test](https://arxiv.org/abs/2612.09468) | 本文通过引入“最大边际自由度”这一刻画再生核希尔伯特空间复杂度的新量，证明了基于缓和MMD及其经验版本的双样本检验在适当条件下具有极小极大最优性。 |
| [^40] | [Sup-norm convergence rates of nonparametric least squares estimators via local perturbations](https://arxiv.org/abs/2612.09358) | 本文通过局部扰动分析提出了一个统一的收敛理论，为缺乏封闭形式解的非参数最小二乘估计量（如神经网络类）建立了上确界范数收敛速率，回应了协变量偏移和对抗攻击下鲁棒性分析的需求。 |
| [^41] | [Minimax-Optimal Transformer Classification for Functional Data with a Dense-Sparse Phase Transition](https://arxiv.org/abs/2612.09337) | 该论文首次为基于Transformer的函数型数据分类器建立了严格的统计理论框架，证明了其在不依赖降维的情况下可达到极小化极大最优的分类风险率，并揭示了采样频率相对于样本量存在一个决定稠密与稀疏收敛率之间相变的临界阈值。 |
| [^42] | [TriBet: Relative E-values for Online Machine-generated Text Detection](https://arxiv.org/abs/2612.09335) | 提出三样本投注框架TriBet，通过同时对照人类与机器参考进行相对E值检验，解决了两样本E值方法在跨域和代理模型过时场景下假阳性率失控与检验功效骤降的在线校准难题。 |
| [^43] | [Global Identifiability of Shallow Kolmogorov-Arnold Networks](https://arxiv.org/abs/2612.09318) | 该论文证明了单隐层Kolmogorov-Arnold网络的全局可辨识性定理：在秩条件与非低次多项式外层函数的假设下，同一函数的任何解析单隐层表示在节点置换、仿射坐标变换和加性常数的意义下唯一，且隐藏节点数恰好为 $m$。 |
| [^44] | [Sinkhorn Distributionally Robust Optimization via Schr\"odinger bridge matching](https://arxiv.org/abs/2612.09308) | 本文提出用薛定谔桥匹配求解Sinkhorn分布鲁棒优化，通过单次无模拟的桥状态总体回归即可同时恢复最优漂移、最优耦合和最不利分布，完全无需传输计划、Sinkhorn迭代或迭代马尔可夫拟合。 |
| [^45] | [Covariance Maximum Likelihood Estimation for Matrix-Variate $t$-Distributions: A Unified Treatment Across Sample Regimes](https://arxiv.org/abs/2612.09275) | 本文提出了一个统一的样本条件，证明了对任意维数 n 和 p，矩阵变量t分布的协方差极大似然估计量均存在且唯一，并在此基础上建立了其强一致性与渐近正态性，统一并推广了此前已知的特殊情形结果。 |
| [^46] | [When Geometry Is Not Enough: Expressivity Limits of Fisher-Metric Gaussian Approximations](https://arxiv.org/abs/2612.09160) | 本文证明即使在正则化费希尔度量下自由选择测地线起点和高斯的均值与协方差，黎曼拉普拉斯近似在斜率分布上仍存在无法消除的正 Wasserstein 间隙，从而揭示了此类基于几何的高斯逼近的表达能力极限。 |
| [^47] | [Verifiability by Typing for Tree Ensembles](https://arxiv.org/abs/2612.09148) | 该论文提出了一种基于类型系统的语义方法，通过证明针对良类型树集成的攻击可分解为对单棵树的攻击并可反向组合，实现了超越以往语法限制的高效鲁棒性验证。 |
| [^48] | [Minimax-Optimal Quantile Rank-Score Test Across Multiple Quantiles](https://arxiv.org/abs/2612.09067) | 该论文提出了极小化极大最优的分位数秩得分检验方法，通过在局部备择假设工作族上最小化最坏情况下的渐近功效损失，在常见位移与尾部对比之间取得平衡，从而实现对跨多个分位数遗传效应的稳健检验。 |
| [^49] | [Unknown-scale sharp mean estimation under finite covariance](https://arxiv.org/abs/2612.09049) | 该论文提出了在协方差有限且尺度未知情形下的均值估计器，在仅假设二阶矩有限的条件下达到了尖锐的高斯主导常数，其置信半径为 σ√(2L/N) 加上低阶余项。 |
| [^50] | [When query order changes the cost of ranking from rounded summaries](https://arxiv.org/abs/2612.09019) | 研究表明查询顺序的改变能够在舍入校准下降低排序成本，自适应策略相比自主跳过策略最多节省0.245次验证，但在不同数据集和先验条件下节省幅度存在差异。 |
| [^51] | [Intrinsic-Dimension-Dependent Wasserstein Bounds for Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2612.08948) | 该论文针对DDPM提出了首个以数据内在维度 $k$（而非环境维度）表征的2-Wasserstein距离非渐近收敛界，在覆盖数和Lipschitz条件下，时间离散化误差以 $\sqrt{k\log k}$ 的形式依赖于内在维度。 |
| [^52] | [A Sample Complexity Bound for Deep Neural Networks with Frobenius and Operator Norm Constraints](https://arxiv.org/abs/2612.08890) | 该论文提出了一个适用于具有Lipschitz激活函数和有界范数权重矩阵的深度神经网络的新型规模无关Rademacher复杂度界，其同时独立于网络宽度、随网络深度优雅缩放，并适用于一般的Lipschitz逐元素激活函数。 |
| [^53] | [A General Approach to Polynomial-Time Truncated Learning via Low-Degree Moments](https://arxiv.org/abs/2612.08812) | 该论文引入了一种新的集合复杂度度量，通过低阶矩方法实现了比以往更广泛截断集合类别（如常数个半空间的任意函数）的多项式时间高斯截断分布参数估计，克服了以高斯表面积为度量时对精度参数的固有指数依赖。 |
| [^54] | [A Probabilistic Framework for Multimodal Open-Set Test-Time Adaptation](https://arxiv.org/abs/2612.08759) | 提出PANDA框架，利用广义贝叶斯方法通过源后验近似作为锚点来约束多模态开放集测试时自适应，在无源条件下实现分布偏移适应与未知类别检测。 |
| [^55] | [Federated Kernel-Based Two-Sample Testing under Sparse and Dense Alternatives](https://arxiv.org/abs/2612.08745) | 该论文首次将联邦设定下的双样本检验问题基于核均值嵌入与最大均值差异（MMD）进行形式化，推导出刻画数据孤岛数量、稀疏程度和各孤岛样本量联合影响的非渐近极小极大检验速率，并提出了一种无需共享原始数据、在对数因子内达到该速率的自适应检验方法。 |
| [^56] | [Model Soups for the Real World: Merging Specialists Across Data Partitions](https://arxiv.org/abs/2612.08664) | 本文针对真实世界中数据被隔离、目标数据与训练预算各异的场景，设计跨领域分布式数据任务，研究了将各分区微调的专家模型通过“模型汤”方式进行参数融合以构建定制化模型的有效性。 |
| [^57] | [Latent Recovery in High-Dimensional Gaussian Mixtures: Sparsity and Separation](https://arxiv.org/abs/2612.08610) | 该论文首次系统建立了过参数化设定下 $\ell_1$ 稀疏惩罚高斯混合模型的潜变量恢复理论，证明该惩罚可将估计混合密度与潜在混合测度的统计代价从环境维度降至稀疏水平（仅差对数因子）。 |
| [^58] | [Tropical Boundary Complexity of Deep ReLU Binary Classifiers](https://arxiv.org/abs/2612.08594) | 该论文推导了控制深度ReLU二分类器决策边界的zonotope生成矩阵Frobenius范数平方的深度递推公式，证明其期望在有限宽度下具有闭式解且在单个网络中集中，从而可借助Rice公式估计输入球面大圆穿越决策边界的频率。 |
| [^59] | [Optimal subsampling with variable selection for single-index models](https://arxiv.org/abs/2612.08552) | 本文提出了一种结合变量选择技术的单指数模型最优子抽样方法，在降低计算负担、有效处理高维非线性数据的同时保持估计精度。 |
| [^60] | [Moment-Preserving Score-Smoothed Sequential Tempering for Asymptotically Exact Training-Free Conditional Generation](https://arxiv.org/abs/2612.08542) | 提出MP-SST——一种免训练采样器，通过序贯退火在有限步内将训练点高斯混合重加权为矩保持的分数平滑显式密度，并支持重放单次运行为多个独立样本及分类器或文本提示条件化，实现渐近精确的免训练条件生成。 |
| [^61] | [Information density of multimodal evidence across transportation tasks](https://arxiv.org/abs/2612.08499) | 论文提出以判别增益与证据编码长度之比定义的“模型相对有效信息密度”来衡量多模态证据质量，发现密度差异主要源于表示成本而非信息增益，该指标可刻画性能上界、区分证据使用模式，并引导注意力提升交通任务表现。 |
| [^62] | [The Price of Local Stopping in Distributed Mean Estimation](https://arxiv.org/abs/2612.08471) | 该论文证明了在无反馈的分布式均值估计中，本地停止策略必然付出由所有权划分熵决定的样本代价（对同等规模工作者数量呈对数依赖），而仅需一次通过/失败比特的交换即可消除该代价并达到完全协调的样本复杂度。 |
| [^63] | [When Do Balancing Weights Help CATE Estimation?](https://arxiv.org/abs/2612.08393) | 本文在RD-learner框架下揭示了平衡权重对CATE估计的价值机制：它能消除与局部加权处理不平衡和主效应误差乘积成正比的偏差分量，并同时决定拟合处理效应函数时各协变量区域的重视程度。 |
| [^64] | [PRISM Knockoff Importance Measures for Heterogeneous Data](https://arxiv.org/abs/2612.08374) | 该论文提出了适用于混合连续与类别型输入的PRISM重要性得分方法，结合knockoff过滤器，可在神经网络和XGBoost等模型中同时控制错误发现率并提升变量选择功效。 |
| [^65] | [Cost-Aware Benchmarking of Local, Global, and Foundation Models for Time Series Forecasting](https://arxiv.org/abs/2612.08361) | 在完全未见过的零售数据上的成本感知基准测试表明，Chronos-2、TimesFM-2.5、AutoARIMA 和 N-HiTS 四个模型的四周预测精度在统计上不相上下，但其计算成本相差达三个数量级。 |
| [^66] | [SiNDAE: A Python package for simultaneous training of neural differential-algebraic systems of equations](https://arxiv.org/abs/2612.08296) | SiNDAE是一个Python软件包，它将神经网络嵌入ODE/DAE控制方程中并作为单一非线性规划进行同步训练，在以机理方程为硬约束保证物理一致性的前提下，直接从数据中学习系统中的未知非线性项。 |
| [^67] | [Warped Wavelets Kolmogorov-Arnold Networks](https://arxiv.org/abs/2612.08267) | 提出用扭曲小波替代样条函数的WWKAN网络以更好地处理多尺度函数，并证明了其在MISE意义下达到（除对数因子外）极小极大最优的非渐近收敛速率。 |
| [^68] | [Gaussian processes with general linear observations at noisy inputs: analysis and physics-informed applications](https://arxiv.org/abs/2612.08183) | 本文将带噪声输入高斯过程（NIGP）扩展到带噪声位置处的任意线性观测（如导数、平均值或线性微分算子），建立了其存在性、唯一性和几何收敛性的严格理论框架，并展示了其在物理信息机器学习和概率数值求解器中的应用。 |
| [^69] | [Wireless Reservoir Computing: The Multipath Channel as a Physical Reservoir Programmed by Channel State Information](https://arxiv.org/abs/2612.08096) | 该论文提出将未经修改的无线多径信道本身用作储备池计算的物理储备池，利用信道状态信息以闭式解确定读出层，使仅训练一次的模型无需标签即可通过空中接口服务于未见过的信道，实现低成本的边缘推理。 |
| [^70] | [Formalizing and Evaluating Rank Preservation in Empirical Monte Carlo Studies of Causal Estimators](https://arxiv.org/abs/2612.08084) | 本文将经验蒙特卡洛研究中的基准形式化为数据集分布与参考估计值的配对，并利用因果推断文献中的数据生成设计评估不同结局模拟器能否保持估计量的排序。 |
| [^71] | [Universal Differential Equations for aquatic sciences: application to forecasting lake thermal stratification](https://arxiv.org/abs/2612.08069) | 该论文提出利用通用微分方程（UDE）这一混合建模方法，以极简物理结合神经网络，在法国克雷泰伊湖实现了比物理模型和数据驱动模型更准确或相当的水温与热分层预测，且参数量减少约90倍。 |
| [^72] | [Response-Guided Screening and Sketching for Regression on CP-Structured Tensor Covariates](https://arxiv.org/abs/2612.08028) | 针对以CP分解形式给出的高维张量协变量回归问题，提出了一种仅基于CP因子进行响应引导筛选、TensorSketch压缩并拟合岭回归的流水线，全程无需构建P维张量，且所提出的互协方差能量统计量能有效检测边缘距离相关性无法捕捉的乘性信号。 |
| [^73] | [Robust Interpretable Learning via a Single Optimal Classification Tree Trained Across Bagged Samples](https://arxiv.org/abs/2612.07988) | 本文提出OCT-B方法，将自助聚合直接融入单个可解释决策树的混合整数优化训练目标中，从而提升最优分类树在样本外数据上的鲁棒泛化能力。 |
| [^74] | [Learning Individualized Dose Rules from Delayed Outcomes with Auxiliary Guidance](https://arxiv.org/abs/2612.07443) | 该论文提出一个以窗口奖励、辅助奖励或评论者引导加权的统一局部化连续剂量损失框架，用于从延迟主要结局中学习个体化剂量规则，并给出立方根级遗憾界和保持贪婪策略的整形理论。 |
| [^75] | [A general Bayesian two-stage rating system for inferring teams and individuals from paired comparisons](https://arxiv.org/abs/2612.04891) | 该论文提出了一种通用贝叶斯两阶段评分框架，第一阶段利用 Elo、Glicko、TrueSkill 等评分方法估计团队技能，第二阶段通过简单的团队-个人关系推断个人技能，从而将评分系统有效扩展到多队伍游戏场景。 |
| [^76] | [STORK: STeps Or Reduced-precision Kernels?](https://arxiv.org/abs/2612.02199) | 该论文证明扩散采样器的精确ELBO可跨步分离，并推导出定量规律表明重用全精度采样时间表会按因子 $1+CV^2(\sqrt{\tilde r})$ 放大误差界，从而为近似去噪器是否需要专属采样时间表、以及在固定计算预算下应选择更多低精度步数还是更少全精度步数提供了理论依据。 |
| [^77] | [Fold Design for Cross-Fitting on Networks and Panels](https://arxiv.org/abs/2612.01764) | 该论文证明交叉拟合中最小化代入方差的最优折分割等价于图上的平衡最大割而非最小割，并在延迟网络干扰的环结构上借助de Bruijn图与多项式时间动态规划给出精确最优折设计的刻画与求解。 |
| [^78] | [Sharp Sample Complexity for Lyapunov-Based Control of Unknown Systems](https://arxiv.org/abs/2612.00518) | 该论文针对未知控制仿射系统，首次建立了通过联合学习Lyapunov证书与漂移预测器来认证所学控制器所需的离线专家演示样本复杂度，并证明在零有效警告松弛下置信界以1/(ν_enc·N)的速率缩放。 |
| [^79] | [Hardness of Learning Juntas and Decision Trees from Subexponential LWE](https://arxiv.org/abs/2611.41514) | 该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。 |
| [^80] | [The $t$-spacing test for a spiked tensor](https://arxiv.org/abs/2611.37188) | 本文研究了无需已知噪声水平的 $t$-间距检验在尖峰张量信号检测中的功效，证明其漏检概率可被非中心 Student 分布精确界定并按 $\lambda^2$ 指数衰减，且当维度 $d$ 增大时功效趋近于已知方差检验的最优速率下界。 |
| [^81] | [Revive What Pays: Evidence-Weighted Net-Gain Revival for Mini-Batch k-Means](https://arxiv.org/abs/2611.36708) | 该论文将小批量k均值中的中心“复活”决策视为不确定性下的决策问题，通过对估计值按证据强度向总体收缩（Gamma-Poisson速率、经验贝叶斯成本比、精度加权Paule-Mandel先验对数收益），并采用后验中位数作为判据，仅当分裂的预测收益很可能超过移除的预测成本时才移动中心，从而克服了现有基于成本规则对小型或年轻聚类估计不可靠的问题。 |
| [^82] | [On the loss landscape of the linear neural network: beyond critical points](https://arxiv.org/abs/2611.26671) | 本文提出了一种包含线性神经网络损失景观中所有临界点的中间几何结构——“临界谷线”，它提供了可二维可视化的损失景观全局描述，并表明梯度下降会被该结构吸引从而沿其持续降低损失至全局最小值。 |
| [^83] | [Small Is Not Dead: Distance-Aware Cluster Revival for e-means](https://arxiv.org/abs/2611.18238) | 针对 e-means 仅依据聚类规模判定死聚类、会误删覆盖稀疏孤立点群的小聚类的问题，本文提出增加基于中心间距离的第二条件——只有当小聚类的中心靠近其他中心时才将其移除复活，从而在含稀疏孤立点群的数据上显著降低聚类误差。 |
| [^84] | [Continuous Horizon Forecasting](https://arxiv.org/abs/2611.13228) | 本文提出连续视界（CH）预测策略，将预测重新定义为连续算子、把预测视界作为查询变量而非索引，在理论上证明了其相对于离散策略的估计方差优势，并通过大规模实验验证了其具有竞争力的精度，同时独特地支持并行推理和对未见视界的插值与外推。 |
| [^85] | [Adaptive Budgeted Sampling for Off-Policy Evaluation from Multiple Loggers](https://arxiv.org/abs/2611.10095) | 该论文提出了一种贪心自适应预算采样算法，通过按每单位成本风险降低最大化的原则从多个日志记录者顺序采样，证明了算法收敛到最优分配、估计量具有渐近正态性，且其渐近方差在最优分配下达到半参数效率界。 |
| [^86] | [Separation Is a Riesz Energy: How Many Environments Does ICA Need?](https://arxiv.org/abs/2611.06228) | 本文证明在高斯 ICA 中分离某个成分的代价由其在各环境方差签名所对应的 Riesz 2-能量刻画，并据此给出样本复杂度的维度定律：环境数 K=2、3 及 K≥4 时分别需要 d²/n、d·log d/n 与 d/n 量级的样本。 |
| [^87] | [CausalGrade: Evidence-Guided Causal Graph Scoring with Jev](https://arxiv.org/abs/2610.40692) | 提出基于概率判断模型Jev的因果图评分方法CausalGrade，通过融合观测数据证据与因果发现基础模型CDFM的边概率对候选因果图进行评分，评分与结构误差呈强负相关，可在真实因果结构未知时评估因果图质量。 |
| [^88] | [On the Generalization Gap of Streaming Federated Learning with Markovian Data](https://arxiv.org/abs/2610.38686) | 本文利用信息论与率失真技术，为客户端数据具有异构马尔可夫时间依赖性的流式联邦学习建立了聚合模型的期望泛化差距理论界，并在下一个词预测任务上给出了对词表大小呈对数依赖、通过混合时间刻画时间依赖性的显式泛化界。 |
| [^89] | [An Input Skip Can Reparameterize a VAE Without Improving the Generator](https://arxiv.org/abs/2610.37456) | 输入跳跃连接虽能降低VAE的重建误差，但本质上只是对模型的重参数化，并不改进生成器，甚至可能使生成质量指标恶化。 |
| [^90] | [Minimax estimation of the pseudo-spectral gap of continuous Markov chains, with applications to empirical concentration bounds](https://arxiv.org/abs/2610.20007) | 本文提出了紧致连续状态空间马尔可夫链伪谱隙的首个极小极大最优估计器，结合 Bernstein 不等式推导出经验集中不等式，并据此在无需伪谱隙先验知识的情况下，为马尔可夫奖励老虎机问题给出了具有接近独立同分布情形遗憾界的 UCB 算法。 |
| [^91] | [Function-Space Temporal Self-Distillation for Policy Optimization](https://arxiv.org/abs/2610.19687) | 本文提出单策略的函数空间策略优化框架FSPO，以稀疏的历史下一词元分布作为固定时间目标进行自蒸馏，无需维护持久教师模型即可提供稳定密集的词元级监督，并通过特权分歧校正与可靠性自适应锚定提升策略优化效果。 |
| [^92] | [Learning structured linear dynamical systems from missing observations](https://arxiv.org/abs/2610.11869) | 本文提出一种基于偏差校正目标函数的估计器，用于在观测严重缺失的情况下学习凸集约束下的结构化线性动力系统，给出了依赖集合局部复杂度、轨迹长度和采样概率的非渐近误差界，并证明即使轨迹远短于无约束情形且采样概率趋于零时仍能有意义地恢复转移矩阵。 |
| [^93] | [Kinetic Langevin Meets Split Gibbs: Accelerated Posterior Sampling for Imaging Inverse Problems with Diffusion Priors](https://arxiv.org/abs/2610.10187) | 该论文提出RED-KLwSGS方法，将欠阻尼（动力学）朗之万扩散与分裂吉布斯采样框架结合，利用单次去噪得分驱动辅助变量更新，在与Langevin-within-SGS相同的每次迭代成本下实现成像逆问题后验采样的加速，并给出了强对数凹先验下连续和离散时间的非渐近Wasserstein-2收敛保证。 |
| [^94] | [Latent Similarity Gaussian Processes: A Theory-Grounded Approach to Personalized Suicide-Risk Forecasting for Clinical Decision-Support](https://arxiv.org/abs/2610.06355) | 提出潜在相似性高斯过程（LSGPs），将患者嵌入连续潜在空间并从相似患者中借鉴信息以实现个性化自杀风险预测，同时从理论上揭示了平均场变分推断对个性化的惩罚机制（耦合间隙）及其修复方案。 |
| [^95] | [When Is Enough Enough in Self-Evolving LLM Systems?](https://arxiv.org/abs/2610.04756) | 该论文将自进化LLM系统的停止问题形式化为在线序贯检验问题，构建了基于逐项配对评估结果的随时有效重启检测器，用以判断系统何时停止进化并决定最终输出，从而避免不必要的计算和过拟合风险。 |
| [^96] | [FAER: Auditable Utility-Aligned Trajectory Replay for Language Model Post-Training](https://arxiv.org/abs/2610.00385) | FAER提出了一种可审计的全轨迹重放框架，通过学习器感知的效用对齐选择器弥合了重放选择与下游学习效果之间的差距，在GSM8K上显著优于均匀采样和格式反馈基线。 |
| [^97] | [Schr\"odinger Bridges over Kinetic Swarming Models](https://arxiv.org/abs/2608.25281) | 本文提出了针对受随机扰动的惯性集群的有限时间最小能量转向方法，利用状态反馈控制实现预定端点分布间的薛定谔桥，并涵盖Cucker-Smale和Morse交互模型。 |
| [^98] | [Common-Center Geometry and Certified Radial Reconstruction for Energy-Form Full Conformal Regions](https://arxiv.org/abs/2608.24964) | 本文证明了在对称性和凸性条件下，能量形式全共形预测区域呈星形，且对于幂距离在β≥1时具有确定性几何性质，同时指出候选评分凸性不足以保证连通性。 |
| [^99] | [Barycentric Fused Gromov-Wasserstein Balancing for Causal Inference under Multiple Treatments](https://arxiv.org/abs/2608.22024) | 提出CIHSI-Net框架，利用重心融合Gromov-Wasserstein平衡目标实现全局对齐，降低计算复杂度，提升多重处理下因果推断的准确性和效率。 |
| [^100] | [Drift and Dependence: Layer-wise Information-Theoretic Bounds for Replay-Based Continual Learning](https://arxiv.org/abs/2608.11690) | 我们提出一个逐层信息论框架，首次将回放式持续学习中的记忆漂移和优化依赖分离，并给出可操作的泛化界分解。 |
| [^101] | [Fine-Tuning Generative Models for Extreme Events via CVaR-Penalized Wasserstein Gradient Flows](https://arxiv.org/abs/2608.11544) | 提出了一种基于CVaR惩罚的Wasserstein梯度流方法，无需先验知识即可微调生成模型以捕捉重尾分布和极端事件，克服了标准生成器在尾部欠采样时速度消失的局限。 |
| [^102] | [Iterative Erasure Counts Depend on the Choice of Coordinates](https://arxiv.org/abs/2608.10566) | 本文证明迭代零空间投影所“擦除”的方向数量（即概念维度计数）并非表示的内在属性，而是依赖于计算投影所选的坐标系；只有将投影度量与探针随坐标系一同变换时，该计数才具有不变性。 |
| [^103] | [Neural network realization of binary refinement iterates via a two-chart atlas selector](https://arxiv.org/abs/2608.02624) | 该论文提出了一种新的 ReLU 网络构造方法，利用双坐标图册选择器和伴随递归精确实现二进制细分算子的迭代，使得网络宽度固定且所有权重和偏置的界与细分深度无关。 |
| [^104] | [Analytical and Bootstrap Confidence Intervals of Double Machine Learning: Simulation studies and an application to rural-urban difference in obesity prevalence](https://arxiv.org/abs/2607.29456) | 本研究通过模拟比较了双机器学习中不同机器学习算法对解析法和自助法置信区间覆盖概率的影响，发现算法选择显著影响方差估计的准确性。 |
| [^105] | [Bayesian fusion forests for heterogeneous treatment effects on right- and interval-censored survival from randomized and real-world data](https://arxiv.org/abs/2607.29295) | 本文提出贝叶斯融合森林，一种结合随机对照试验与真实世界数据的非参数框架，用于估计右删失和区间删失生存结局的异质性处理效应，并通过混杂函数吸收真实世界数据中的混杂偏倚，从而放宽无混杂假设。 |
| [^106] | [On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems](https://arxiv.org/abs/2607.28080) | 该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。 |
| [^107] | [Robust Conformalized Selection with Noisy Responses](https://arxiv.org/abs/2607.22985) | 提出鲁棒共形化选择（RCS）框架，通过将标签噪声化归为局部协变量偏移问题，在校准响应受污染的情况下仍能实现严格FDR控制的候选筛选，而现有方法在此情形下要么失去FDR控制要么过度保守。 |
| [^108] | [When Does Recurrence Become an Algorithm? Convergence Selection in Weight-Tied Looped Transformers](https://arxiv.org/abs/2607.20594) | 该论文发现权重绑定循环Transformer在训练中会形成一条随循环不断推进的线性“计算前沿”，其求解速度与名义训练需求$n/T$近似成比例，且收紧循环预算并继续训练能加速模型的计算进程，从而揭示了循环预算如何将递归转化为算法。 |
| [^109] | [Causal Graphs, Markov Properties and Do-calculus for Stochastic Differential Equations](https://arxiv.org/abs/2607.12140) | 本文为具有明确因果语义的随机微分方程建立了因果图框架，证明了样本路径层面上的σ-分离马尔可夫性质与do-演算，并为加性噪声SDE（包括循环系统）证明了更强的d-分离马尔可夫性质。 |
| [^110] | [Prediction-Powered Active Testing](https://arxiv.org/abs/2607.08347) | 该论文提出PPAT框架，将无偏LURE估计器与预测驱动的控制变量相结合，利用黑盒模型预测对损失进行残差化以在保持无偏性的同时降低方差，并推导出相应的采集规则，实现更高效的主动风险估计。 |
| [^111] | [Causal ASCEND: Scalable Two-tier Causal Discovery on High Dimensional Multi-omics Data](https://arxiv.org/abs/2607.04527) | ASCEND框架利用已知的两层生物层级结构，通过分治策略和动态更新的祖先条件集，将高维多组学数据的因果发现复杂度从指数级降至多项式时间，实现了基因组规模的因果发现。 |
| [^112] | [Calibration without labels in multiple testing](https://arxiv.org/abs/2606.19737) | 该论文提出利用有序 p 值间距构建伪标签作为隐藏零假设标签的可观测替代品，从而在真实标签不可见的多重检验中实现事后校准的评估与执行，并揭示传统 p 值和 q 值可能严重失准。 |
| [^113] | [Stop the Sampler! Classifier-Based Adaptive Stopping for Sampling Kernels](https://arxiv.org/abs/2606.16073) | 本文提出将MCMC的轨迹终止作为可学习组件，在非循环GFlowNets理论框架下训练状态依赖的神经分类器来自适应地决定采样轨迹何时停止，并通过细致平衡条件建立了最优分类器与目标密度之间的理论联系，从而缓解了传统MCMC混合缓慢和计算成本高的问题。 |
| [^114] | [Conformal Language Modeling via Posterior Sampling](https://arxiv.org/abs/2606.03731) | 该论文提出了一种基于后验采样的保形语言建模方法，通过针对条件序列生成设计的校准程序识别高得分区域，并直接从大语言模型后验的近似分布中采样，从而在生成阶段而非事后过滤阶段控制幻觉，产生更连贯、更有帮助的回复。 |
| [^115] | [Scalable Derivative Gaussian Processes via Exact Gradient Reduction](https://arxiv.org/abs/2606.02909) | 该论文提出TERA方法，证明与目标-条件点连线方向正交的梯度分量条件独立于目标函数值，从而将每个点的完整梯度精确约减为至多 $m^2$ 个方向导数，并结合Vecchia近似，实现了可扩展且精确的导数高斯过程推断，突破了 $\mathcal{O}(n^3 d^3)$ 的计算瓶颈。 |
| [^116] | [Prediction-Powered Inference Across Many Tasks for AI Evaluation & Social Science Research](https://arxiv.org/abs/2605.29249) | 该论文提出多任务预测驱动推断框架，通过利用相关任务间的共享标注数据提升统计效力，解决了传统方法独立处理任务、无法利用跨任务结构的局限。 |
| [^117] | [Asymmetric Scaling Laws from Sparse Features](https://arxiv.org/abs/2605.23591) | 该论文提出稀疏激活下的缩放定律模型，发现测试损失由训练中从未出现的稀有特征主导，导致损失曲线在插值阈值附近出现双下降并由两个不同的缩放指数控制，且在固定计算预算下扩大数据集规模比增加模型容量更优。 |
| [^118] | [Generative Modeling by Value-Driven Transport](https://arxiv.org/abs/2605.22507) | 该论文提出了一种基于测度传输离散时间随机控制表述的生成建模新框架，通过线性规划对偶理论开发出高效的无仿真原始-对偶算法来计算价值驱动传输策略，该策略能产生可快速稳健采样的平直传输路径，性能优于基于流、扩散或薛定谔桥的最先进方法。 |
| [^119] | [The Score Kalman Filter](https://arxiv.org/abs/2605.16644) | 该论文提出分数卡尔曼滤波器，通过将分数匹配与 Stein 恒等式相结合，完全避免了配分函数的计算，将非线性贝叶斯滤波中的密度重构与矩封闭简化为一次线性方程组求解，大幅降低了高维状态下的计算成本。 |
| [^120] | [Optimal Regret for Single Index Bandits](https://arxiv.org/abs/2605.09454) | 本文提出简单的两阶段算法 ZoomSIB-UCB（先用归一化 Stein 估计器估计投影方向），首次为一般非单调奖励函数下的单指标赌博机问题建立了最优遗憾保证，填补了此前最优界为 $\tilde{\mathcal{O}}(T^{3/4})$ 的理论空白。 |
| [^121] | [Asymptotic length of conformal prediction intervals under different tail allocations](https://arxiv.org/abs/2604.25202) | 该论文证明了对于重尾响应数据，在覆盖率趋近于1时，通过最小化拟合区间宽度来重新分配两尾误差，可在无需估计尾部参数的情况下获得一阶最优的校准区间长度，但在固定校准秩下归一化长度具有随机极限。 |
| [^122] | [One-Step Generative Flows from Unpaired Data: Existence and Obstructions](https://arxiv.org/abs/2604.15439) | 本文刻画了从非配对数据构造可单步精确积分的直线生成流的条件：对任意高斯端点给出显式可计算构造，同时揭示了其存在性的根本障碍，形成高斯与非高斯情形之间的尖锐二分。 |
| [^123] | [Generative Modeling under Non-Monotone MAR Missingness via Approximate Wasserstein Gradient Flows](https://arxiv.org/abs/2604.04567) | 本文提出FLOWGEM方法，通过近似Wasserstein梯度流最小化期望KL散度，为非单调MAR缺失数据提供了一种有原则的完整数据集生成方法。 |
| [^124] | [CRPS-Optimal Binning for Univariate Conformal Regression](https://arxiv.org/abs/2603.22000) | 提出了一种基于LOO-CRPS最优分箱的非参数、免模型条件分布估计方法，通过动态规划求全局最优分割，并结合CRPS保形预测实现具有有限样本边际覆盖保证的回归预测。 |
| [^125] | [Shuffle and Joint Differential Privacy for Generalized Linear Contextual Bandits](https://arxiv.org/abs/2602.00417) | 本文首次提出了在洗牌差分隐私和联合差分隐私下的广义线性上下文老虎机算法，通过隐私凸优化和隐私化分布式最优设计等技术，解决了非线性奖励模型在隐私保护方面的新挑战。 |
| [^126] | [Spectral Diffusion Models on the Sphere](https://arxiv.org/abs/2601.20498) | 该论文提出了一种直接定义在带限超插值函数球面调和系数上的谱扩散建模框架，并证明球面离散傅里叶变换可将空间布朗运动映射为具有显式非对角协方差的约束高斯过程，从而在谱域中建立前向与反向时间的随机微分方程。 |
| [^127] | [CM-JIVNet: Attention-Based Variational Joint-Individual Learning for Multilayer Brain Networks](https://arxiv.org/abs/2601.17073) | 提出CM-JIVNet生成模型，将配对的脑结构连接与功能连接数据分解为联合成分和各模态个体成分，并借助注意力机制与门控融合实现多层脑网络的表示学习。 |
| [^128] | [Inference-time alignment for diffusion models via variationally stable Doob's matching](https://arxiv.org/abs/2601.06514) | 该论文提出了基于Doob's h-变换的变分稳定Doob匹配框架，通过梯度正则化回归同时估计h函数及其梯度，实现了扩散模型推理时引导的一致估计，并提供了非渐近收敛速率的理论保证。 |
| [^129] | [Double Machine Learning of Continuous Treatment Effects with Additive Instrumental Variables](https://arxiv.org/abs/2601.01471) | 本文提出了一种利用工具变量和去偏机器学习的新框架，通过局部覆盖治疗空间来识别连续治疗的平均剂量反应函数，从而有效缓解未观测混杂带来的偏差。 |
| [^130] | [Le Cam Deficiency for Learned Representations: Certificates, Invariance under Precision Shift, and Likelihood Inference](https://arxiv.org/abs/2512.22638) | 本文为学习表征的 Le Cam 亏缺提供了可计算证书：证明连续数据上确定性编码器的条件散度必为无穷，给出期望保守的混合散度蒙特卡洛估计量以及高斯实验协方差差异下线性映射不变性的精确等价刻画，并据此得到状态预测瓶颈 0.29 的上界与重构最优瓶颈 0.50 的下界。 |
| [^131] | [xtdml: Double Machine Learning Estimation to Static Panel Data Models with Fixed Effects in R](https://arxiv.org/abs/2512.15965) | 本文介绍了R软件包xtdml，为具有低维固定效应和高维混淆变量的部分线性面板回归模型实现了双机器学习估计方法。 |
| [^132] | [Soft Geometric Inductive Bias for Object Centric Dynamics](https://arxiv.org/abs/2512.15493) | 该论文提出了一种以 Clifford 多重向量和几何积为核心的软几何归纳偏置 Transformer 架构，在保持对近似对称性动力学灵活建模的同时，实现了比无结构和等变基线更低的预测误差与更高的样本效率。 |
| [^133] | [Eigenfunction Extraction for Ordered Representation Learning](https://arxiv.org/abs/2510.24672) | 该论文提出了一个提取有序且可辨识特征函数作为表示坐标的通用框架，统一了瑞利商优化与低秩近似（分别对应非对比学习和对比学习），解决了简洁表示中应保留哪些坐标的问题。 |
| [^134] | [Toward More Robust Quantile Conformal Hyperparameter Optimization](https://arxiv.org/abs/2509.17051) | 本研究通过建立更清晰的保形保证、将代理架构扩展至线性和集成估计器、提出期望改进（EI）的离散化近似并进行广泛的敏感性分析，系统提升了保形化分位数超参数优化（CQHPO）的鲁棒性，并发现保形化的收益高度依赖于采集函数的选择。 |
| [^135] | [Adaptive Off-Policy Inference for M-Estimators Under Model Misspecification](https://arxiv.org/abs/2509.14218) | 该论文提出了一种新的离策略统计推断方法，通过在平稳评估策略上定义投影解，实现了对自适应收集的老虎机数据中可能误设定模型下M-估计量的有效推断。 |
| [^136] | [Cross-World Assumption and Refining Prediction Intervals for Individual Treatment Effects](https://arxiv.org/abs/2507.12581) | 本文通过引入描述潜在结果间依赖关系的跨世界相关参数ρ(x)，在ITE根本不可识别的限制下，为个体处理效应构建更精细、可靠且能反映个体异质性不确定性的预测区间。 |
| [^137] | [Assumption-free stability for ranking problems](https://arxiv.org/abs/2506.02257) | 本文针对排名问题提出了一个无需任何分离假设的新型算法稳定性框架，解决了评分相近项目导致排名估计不稳定的难题。 |
| [^138] | [On the convergence of CAVI for Bayesian PCA](https://arxiv.org/abs/2505.16145) | 本文针对贝叶斯主成分分析这一复杂、高维且不可辨识的模型，首次为坐标上升变分推断（CAVI）算法提供了收敛性的理论分析，填补了该流行降维工具理论性质研究的空白。 |
| [^139] | [On Stopping Times of Power-one Sequential Tests: Tight Lower and Upper Bounds](https://arxiv.org/abs/2504.19952) | 本文提出了两个适用于任意复合假设检验的通用停止时间下界，覆盖Wald和Farrell两种设定，无需主导测度，显著推广了现有理论。 |
| [^140] | [Nearly Optimal Robust Covariance and Scatter Matrix Estimation Beyond Gaussians](https://arxiv.org/abs/2502.06564) | 该论文提出了首个在强污染模型下适用于椭圆分布（超越高斯分布）的可高效计算的近乎最优鲁棒协方差与散布矩阵估计算法，在温和假设下仅用 Õ(d²/ε²) 个样本即在多项式时间内达到 O(ε log(1/ε)) 的误差。 |
| [^141] | [Networks with Finite VC Dimension: Pro and Contra](https://arxiv.org/abs/2502.02679) | 该论文证明有限的VC维虽有利于经验误差的一致收敛，却可能不利于函数逼近，并基于高维几何的测度集中性质证明，此类网络在处理大规模数据集时逼近误差与经验误差均几乎呈确定性行为。 |
| [^142] | [The Cost of Simultaneous Controllability and Regularized Learning in Deep ReLU Networks](https://arxiv.org/abs/2409.06555) | 本文将带权重衰减的深度ReLU网络训练建模为惩罚最优控制问题，证明当正则化参数趋于零时正则化训练代价收敛到精确同时控制的代价，并通过显式几何构造与Lipschitz常数分别给出了该代价的多项式上界和下界。 |
| [^143] | [Dynamic Structural Causal Models](https://arxiv.org/abs/2406.01161) | 本文提出了动态结构因果模型（DSCM），可用于表示随机微分方程系统、分析局部独立性和子采样时间序列，并识别时间依赖性干预的因果效应。 |
| [^144] | [Relational Reasoning via Set Transformers: Provable Efficiency and Applications to MARL](https://arxiv.org/abs/2209.09845) | 本文提出基于Transformer的离线多智能体强化学习算法，证明其能实现复杂关系推理，且次优性差距与智能体数量无关或仅呈对数增长，有效缓解了多智能体诅咒问题。 |
| [^145] | [Semiparametric Nonlinear Bipartite Graph Representation Learning with Provable Guarantees](https://arxiv.org/abs/2003.01013) | 本文将二部图表示学习形式化为半参数指数族分布的参数统计估计问题，其中参数分量由两个单层神经网络输出的接近度刻画，并克服了激活函数非线性与非参数干扰分量带来的估计挑战，提供了具有可证明理论保证的表示学习方法。 |
| [^146] | [Sample Elicitation](https://arxiv.org/abs/1910.03155) | 该论文提出了“样本引出”问题，通过深度学习辅助的方法，利用对某一 f-散度函数的准确估计来激励自利且理性的主体贡献真实可信的训练样本，从而实现近似激励相容。 |
| [^147] | [High-dimensional Varying Index Coefficient Models via Stein's Identity](https://arxiv.org/abs/1810.07128) | 本文基于广义Stein恒等式提出了高维变指数系数模型的高效参数估计方法，无需估计链接函数即可达到最优收敛速率，且对协变量仅要求比高斯或椭圆对称假设更弱的矩条件。 |
| [^148] | [What do we need to build explainable AI systems for the medical domain?](https://arxiv.org/abs/1712.09923) | 本文回顾并反思了自2017年以来医学领域可解释AI的发展历程，指出尽管XAI已成为拥有评估体系的成熟学科、基础模型与大语言模型已广泛进入医疗领域、欧盟AI法案使透明度成为法定义务，但许多事后解释仍然脆弱且可能加剧临床医生对自动化的过度依赖。 |
| [^149] | [Learning Regularized Graphon Mean-Field Games with Unknown Graphons.](http://arxiv.org/abs/2310.17531) | 我们设计了用于学习图核均值场博弈的强化学习算法，通过近端策略优化算法GMFG-PPO以及核嵌入的方法来估计未知图核。我们的算法在收敛速度和效率方面取得了改进，并提供了相关的理论分析。 |
| [^150] | [Learning Regularized Monotone Graphon Mean-Field Games.](http://arxiv.org/abs/2310.08089) | 本文研究了正则化图匹配场博弈的存在性和学习算法问题，在弱单调条件下提出了一种离散时间算法，并开发了动作值函数估计过程作为优化过程的子模块。 |
| [^151] | [Causal inference for the expected number of recurrent events in the presence of a terminal event.](http://arxiv.org/abs/2306.16571) | 在存在终结事件的情况下，研究经常性事件的因果推断和高效估计，提出了一种基于乘法鲁棒估计的方法，不依赖于分布假设，并指出了一些有趣的因果生命周期中的不一致性。 |

# 详细

[^1]: HIVE：面向协作式多智能体语言模型的图值概率潜在记忆

    HIVE: Graph-Valued Probabilistic Latent Memory for Cooperative Multi-Agent Language Models

    [https://arxiv.org/abs/2612.11675](https://arxiv.org/abs/2612.11675)

    该论文提出HIVE架构，以持久的概率潜在图作为学习到的潜在通信介质，整合多智能体的分布式经验并直接调节各智能体的观测与策略网络，从而通过学习到的组织与协调来扩展集体智能，突破了传统“解码为语言再重新编码”的多智能体通信范式。

    

    超越单纯扩展单个模型容量的思路，我们研究通过学习到的组织方式、协调机制与集体适应来扩展智能。多智能体语言模型系统通常通过将内部表示解码为语言，再对所得消息重新编码来进行通信。我们假设，一种学习得到的潜在通信介质可以通过在持久表示中整合分布式证据并直接调节智能体的计算，来改善这种信息-计算权衡。我们提出了 HIVE（Hierarchical Intelligence via Emergence，经由涌现实现分层智能），这是一种面向集体自适应语言模型的架构，其中持久的概率潜在图吸收分布式经验，并为各个智能体的观测网络与策略网络生成不同的 SALM 式适配。该图将潜在节点数量与智能体数量解耦，允许异构骨干网络、有向通信……

    arXiv:2612.11675v1 Announce Type: cross  Abstract: Beyond scaling individual model capacity, we investigate scaling intelligence through learned organization, coordination, and collective adaptation. Multi-agent language model systems typically communicate by decoding internal representations into language and re-encoding the resulting messages. We hypothesize that a learned latent communication medium can improve this information-computation trade-off by integrating distributed evidence in a persistent representation and directly modulating agent computation. We introduce HIVE (Hierarchical Intelligence via Emergence), an architecture for collectively adaptive language models in which a persistent probabilistic latent graph assimilates distributed experience and generates distinct SALM-style adaptations of individual observation and policy networks. The graph decouples the number of latent nodes from the number of agents and permits heterogeneous backbones, directed communication and 
    
[^2]: 超越终端目标：具有多步动作与损失的贝叶斯实验设计

    Beyond Terminal Objectives: Bayesian Experimental Design with Multistep Actions & Losses

    [https://arxiv.org/abs/2612.11654](https://arxiv.org/abs/2612.11654)

    本文提出MA-BED方法，将损失驱动的贝叶斯实验设计扩展为在采集轨迹全程纳入中间动作与损失，从而支持需要中途动作及实验终点未知或随机的场景，并通过缩短信用分配来稳定长时程优化。

    

    现有的损失驱动贝叶斯实验设计（BED）方法学习的策略仅针对在固定终点处评估的终端损失。我们认为这种终端式的表述不适合那些可以采取中间动作、或实验终点未知的情况。为解决这一问题，我们提出了MA-BED（多步动作-BED），它将损失驱动的BED表述扩展为在整个采集轨迹中包含中间动作和损失。这种对不完整轨迹赋予价值的方式，使我们能够在实验的每个阶段都鼓励数据尽可能具有信息量，从而激励模型快速学习。这进而使我们能够支持那些需要在采集过程中采取独立动作的问题，以及具有未知、随机或自适应选择实验终点的问题。此外，中间信号还缩短了信用分配的路径，稳定了长时间跨度下的优化过程。

    arXiv:2612.11654v1 Announce Type: cross  Abstract: Existing loss-driven Bayesian experimental design (BED) methods learn policies that target a terminal loss evaluated at a fixed end point. We argue that this terminal formulation is ill-suited to cases where we can take intermediary actions or our experiment endpoint is unknown. To address this, we introduce MA-BED (Multistep Action-BED), which extends the loss-driven BED formulation to include intermediary actions and losses throughout the acquisition trajectory. This assignment of value to incomplete trajectories allows us to encourage the data to be as informative as possible at every stage of the experiment, such that we are encouraged to learn quickly. In turn, this allows us to support problems where separate actions must be taken during acquisition, and problems with unknown, stochastic, or adaptively chosen experiment endpoints. The intermediate signal additionally shortens credit assignment, stabilizing optimization over long 
    
[^3]: 基于最优传输对齐与特征图嵌入的可解释多模态数据融合

    Interpretable Multimodal Data Fusion via Optimal Transport Alignment and Feature Graph Embedding

    [https://arxiv.org/abs/2612.11624](https://arxiv.org/abs/2612.11624)

    提出了可解释的多模态融合框架OT-FGNet，通过特征级最优传输对齐异构模态、利用XGBoost构建联合特征图并获得图嵌入表示，再以残差深度前馈网络完成预测，同时为对齐过程提供了理论保证。

    

    集成异构模态可以通过组合互补信息来提升预测性能，但不相等的特征维度和复杂的依赖关系使得构建信息丰富且可解释的表示变得困难。我们提出了最优传输特征图网络（OT-FGNet），这是一个可解释的多模态数据融合框架，用于基于匹配受试者上测量的异构模态进行预测。该框架使用归一化的特征级最优传输将非参考模态对齐到共同参考模态，利用XGBoost构建联合有向加权特征图，并学习图嵌入的特征表示，随后通过残差深度前馈网络进行预测。我们建立了该对齐方法的凸组合与值域保持性质，并在均匀特征质量条件下证明了逐样本均值保持性以及凸函数下的收缩性，包括跨模态的方差收缩……

    arXiv:2612.11624v1 Announce Type: new  Abstract: Integrating heterogeneous modalities can improve prediction by combining complementary information, but unequal feature dimensions and complex dependencies complicate the construction of informative and interpretable representations. We propose the Optimal Transport Feature Graph Network (OT-FGNet), an interpretable multimodal data fusion framework for prediction from heterogeneous modalities measured on matched subjects. The framework uses normalized feature-level optimal transport to align non-reference modalities to a common reference, constructs a joint directed weighted feature graph using XGBoost, and learns a graph-embedded feature representation, followed by a residual deep feedforward network for prediction. We establish convex combination and range preservation properties of the alignment and, under uniform feature masses, sample-wise mean preservation and contraction under convex functions, including variance contraction acros
    
[^4]: 面向少步流匹配的推理时自对齐漂移方法

    Inference-Time Self-Aligned Drift for Few-Step Flow Matching

    [https://arxiv.org/abs/2612.11580](https://arxiv.org/abs/2612.11580)

    提出推理时自对齐漂移（SADrift）框架，通过速度历史漂移校正与基于精确局部OU转移、噪声尺度经模型响应校准的局部随机细化相结合，有效恢复少步流匹配采样中丢失的分布多样性。

    

    流匹配通过确定性传输为连续时间生成建模提供了一种高效的表述方式。然而，当采样被压缩至仅几步时，粗糙的常微分方程（ODE）推理会抑制生成分布中的多样性。随机微分方程（SDE）采样提供了随机波动的来源，但简单地向粗糙的更新中添加各向同性噪声通常无法恢复丢失的协方差。为了改进少步生成，我们提出了自对齐漂移，这是一种推理时框架，它将速度历史漂移校正与局部随机细化相结合。具体而言，SADrift 由当前速度与过去预测的移动平均之间的差异来构建漂移项，并通过精确的局部 Ornstein–Uhlenbeck 转移将其与高斯波动相融合，其噪声尺度根据模型对……（原文在此处截断）的响应进行校准。

    arXiv:2612.11580v1 Announce Type: new  Abstract: Flow Matching (FM) provides an efficient formulation for continuous-time generative modeling through deterministic transport. However, coarse ordinary differential equation (ODE) inference can suppress variation in the generated distribution when sampling is reduced to only a few steps. Stochastic differential equation (SDE) sampling offers a source of random fluctuations, but simply adding isotropic noise to a coarse update cannot generally restore the lost covariance. To improve few-step generation, we propose Self-Aligned Drift (SADrift), an inference-time framework that combines a velocity-history drift correction with local stochastic refinement. Specifically, SADrift forms the drift from the difference between the current velocity and a moving average of past predictions, and integrates it with Gaussian fluctuations through an exact local Ornstein--Uhlenbeck transition whose noise scale is calibrated from the model's response to pr
    
[^5]: 线性老虎机中的最优值估计：几何、随机化与自适应性

    Optimal-Value Estimation in Linear Bandits: Geometry, Randomization, and Adaptivity

    [https://arxiv.org/abs/2612.11476](https://arxiv.org/abs/2612.11476)

    该论文证明线性老虎机中仅估计最优值（而非识别最优动作）所需的样本复杂度依赖于动作集的几何形状：在欧几里得球上可比动作识别节省 $d$ 倍样本，但在超立方体（包括 $\{0,1\}^d$ 及其满维仿射像）上极小极大样本复杂度为 $\Theta(d^2/(\varepsilon^2\log d))$，仅节省 $\log d$ 倍。

    

    在一个动作集 $X\subset\mathbb{R}^d$ 已知且噪声为高斯噪声的线性老虎机问题中，在不找出最优动作的前提下，需要多少样本才能把最优值 $\max_{x\in X}\langle x,\theta\rangle$ 估计到精度 $\varepsilon$？Maiti、Xu 和 Jamieson（2026）证明了在欧几里得球上 $O(d\log(1/\delta)/\varepsilon^2)$ 个样本即可足够，这比识别一个 $\varepsilon$-最优动作少一个 $d$ 的因子，并提出了一个问题：这一结论是否对任意动作集都成立？答案是否定的。在超立方体 $\{\pm1/\sqrt d\}^d$ 上，固定置信度下的极小极大样本复杂度为 $\Theta(d^2/(\varepsilon^2\log d))$，且该结论同样适用于立方体的每一个满维仿射像，包括 $\{0,1\}^d$；相对于识别最优动作的样本节省在球上为 $d$ 倍，在立方体上为 $\log d$ 倍，而在交叉多面体上仅为常数倍。由于立方体的每个顶点在每个坐标上都分配了 $1/\sqrt d$ 的权重，自适应学习者在任何……（摘要在此处被截断）

    arXiv:2612.11476v1 Announce Type: new  Abstract: In a linear bandit with a known action set $X\subset\mathbb{R}^d$ and Gaussian noise, how many samples are needed to estimate the optimal value $\max_{x\in X}\langle x,\theta\rangle$ to accuracy $\varepsilon$, without finding an optimal action? Maiti, Xu and Jamieson (2026) showed that $O(d\log(1/\delta)/\varepsilon^2)$ samples suffice on the Euclidean ball, a factor of $d$ fewer than identifying an $\varepsilon$-optimal action, and asked whether this holds for every action set. It does not. On the hypercube $\{\pm1/\sqrt d\}^d$ the minimax sample complexity at fixed confidence is $\Theta(d^2/(\varepsilon^2\log d))$, and so is that of every full-dimensional affine image of the cube, including $\{0,1\}^d$; the saving over identification is a factor of $d$ on the ball, $\log d$ on the cube and a constant on the cross-polytope. Because every vertex of the cube puts weight $1/\sqrt d$ on every coordinate, an adaptive learner learns about any
    
[^6]: Syntheto：通过流水线搜索优化差分隐私合成文本的效用

    Syntheto: Optimizing the Utility of Differentially Private Synthetic Text with Pipeline Search

    [https://arxiv.org/abs/2612.11466](https://arxiv.org/abs/2612.11466)

    提出了Syntheto框架，将现有差分隐私文本合成方法组合成流水线，通过端到端隐私核算校准隐私预算并私密搜索最优流水线，从而自动最大化差分隐私合成文本的效用。

    

    差分隐私（DP）合成文本能够在私有数据上进行数据共享和大语言模型（LLM）开发，同时为数据所有者提供正式的隐私保证。已有大量研究工作开发了用于DP计算和数据合成的算法，从业者会精心构建数据合成流水线，以便在满足“隐私预算”的前提下最大化合成数据的效用。可以预见，没有任何单一的合成方法能够为从业者所面向的多样化应用和领域产出最佳数据。对数据合成流水线进行精心设计和定制化改进的需求，限制了既能优化效用又能确保隐私的DP合成数据的实际应用。为解决这一问题，我们提出了Syntheto，这是一个将现有DP文本合成方法组合成数据合成流水线的框架，它通过紧凑的端到端核算将每个流水线校准到从业者的隐私预算，并私密地搜索最优流水线。

    arXiv:2612.11466v1 Announce Type: cross  Abstract: Differentially private (DP) synthetic text enables data sharing and LLM development on private data while providing a formal privacy guarantee to data owners. A rich line of work has developed algorithms for DP computations and data synthesis, and practitioners carefully construct data synthesis pipelines to maximize the utility of synthesized data while satisfying a "privacy budget". Expectedly, no single synthesis method results in the best data for the diverse applications and domains practitioners target. The need for careful design and bespoke improvement of data synthesis pipelines limits the uptake of DP synthetic data that optimizes utility while ensuring privacy. We tackle this by introducing Syntheto, a framework that composes existing DP text-synthesis methods into data synthesis pipelines, calibrates every pipeline to the practitioner's privacy budget with tight end-to-end accounting, and privately searches for the pipeline
    
[^7]: 后验宽度UCB：通过精确探索系数实现近乎紧凑的贝叶斯累积遗憾界

    Posterior-Width UCB: Nearly Tight Bayesian Cumulative Regret Bound via Sharp Exploration Coefficients

    [https://arxiv.org/abs/2612.11358](https://arxiv.org/abs/2612.11358)

    该论文提出无需调参的后验宽度UCB（PW-UCB）算法，证明了SE核下后验宽度的最坏情况阶为√(log log n)，从而获得近乎紧凑的贝叶斯累积遗憾界。

    

    在贝叶斯优化中，高斯过程上置信界（GP-UCB）采集函数通过其探索系数进行探索，该系数是加到后验均值上的后验标准差的倍数。现有的遗憾分析通过联合界来校准这一系数，使得在连续定义域上其平方随轮数呈对数增长。我们提出这样的问题：该系数究竟需要多大？我们将能够使上置信界在整个定义域上覆盖目标函数的最小非负系数称为“后验宽度”，并证明对于平方指数（SE）核，在所有具有n个含噪观测的实验设计中，后验宽度的最坏情况阶为√(log log n)。随后我们提出后验宽度UCB（PW-UCB）算法，其系数从当前历史条件下后验宽度的条件分布中抽取，且无需调节任何参数。通过期望意义下的局部化论证，我们……

    arXiv:2612.11358v1 Announce Type: cross  Abstract: In Bayesian optimization, the Gaussian process upper confidence bound (GP-UCB) acquisition function explores through its exploration coefficient, the multiple of the posterior standard deviation that it adds to the posterior mean. Existing regret analyses calibrate this coefficient by union bounds, so that its square grows logarithmically in the number of rounds on continuous domains. We ask how large the coefficient has to be. We call the smallest nonnegative coefficient with which the upper confidence bound covers the objective over the whole domain the \emph{posterior width}, and show that its worst-case order over all designs with $n$ noisy observations is $\sqrt{\log\log n}$ for the squared exponential (SE) kernel. We then propose posterior-width UCB (PW-UCB), which draws its coefficient from the conditional law of the posterior width at the current history and has no tuning parameter. Via a localization argument in expectation, w
    
[^8]: 解决纯差分隐私下的协方差矩阵估计问题

    Settling Pure Differentially Private Covariance Estimation

    [https://arxiv.org/abs/2612.11336](https://arxiv.org/abs/2612.11336)

    本文彻底解决了纯差分隐私下的协方差矩阵估计问题——证明大样本情形下K-范数机制对所有Schatten范数均为最优，并在中等样本情形下基于扰动-投影框架提出了更优的高效算法，同时给出了匹配的信息论下界。

    

    我们研究了在纯差分隐私下发布d维协方差矩阵的问题，误差以Schatten-p范数度量，其中p∈[1,∞]。我们识别出两个具有定性不同行为的有意义的样本量区间，并给出了一个单一的高效算法以及在整个范围内与之匹配的信息论下界。在大样本区间n≳d²/ε中，我们证明了由d'Orsi和Novikov (ALT 2026)分析的简单K-范数机制对所有Schatten范数p∈[1,∞]同时是最优的，给出了从核范数到谱范数的精确速率。在中等样本区间d/ε≲n≲d²/ε中，该问题仍然可以非平凡地求解，但K-范数机制变得次优。随后，我们基于扰动-投影（perturb-and-project）框架设计了一个改进的、高效的ε-差分隐私估计器……

    arXiv:2612.11336v1 Announce Type: new  Abstract: We study the problem of d-dimensional covariance matrix release under \textit{pure} differential privacy with error measured in Schatten-p norms, where $p\in[1,\infty]$. We identify two meaningful sample-size regimes with qualitatively different behavior, and give a single efficient algorithm together with matching information-theoretic lower bounds throughout. In the \emph{large-sample} regime $n\gtrsim d^2/\varepsilon$, we show that the simple K-norm mechanism analyzed by d'Orsi and Novikov (ALT 2026) is simultaneously optimal for all Schatten norms $p\in[1,\infty]$, yielding sharp rates from nuclear to spectral norm. In the \emph{moderate-sample} regime $d/\varepsilon\lesssim n\lesssim d^2/\varepsilon$, the problem remains non-trivially solvable, but the K-norm mechanism becomes suboptimal. We then design a single improved, efficient, $\varepsilon$-differentially private estimator based on the perturb-and-project framework; this estim
    
[^9]: 面向非凸域上约束采样的投影随机梯度朗之万动力学

    Projected Stochastic Gradient Langevin Dynamics for Constrained Sampling on Non-convex Domains

    [https://arxiv.org/abs/2612.11298](https://arxiv.org/abs/2612.11298)

    该论文为约束域和势函数均为非凸情形下的投影随机梯度朗之万动力学（P-SGLD）建立了首个定量收敛保证，证明在无偏随机梯度条件下算法的最后迭代可按规定的采样精度收敛到目标分布。

    

    我们研究了投影随机梯度朗之万动力学（P-SGLD）在有界、连通光滑域上从目标分布进行约束采样的理论收敛保证，其中约束域和势函数均允许为非凸。我们为反射朗之万动力学建立了指数收缩估计。这些估计为投影算法在使用无偏随机梯度和有界梯度误差情况下的最后一步迭代提供了定量收敛保证。我们的分析将投影误差的几何控制与反射朗之万动力学的正则化和混合性质相结合。我们还证明了投影算法具有唯一的不变分布，并量化了其与目标分布之间的偏差。最后，我们给出了达到规定采样精度所需的迭代次数和梯度评估次数的上界。在附加条件下，我们详细阐述了

    arXiv:2612.11298v1 Announce Type: cross  Abstract: We study theoretical convergence guarantees for projected stochastic gradient Langevin dynamics (P-SGLD) for constrained sampling from target distributions on bounded, connected smooth domains, allowing both the constraint domain and the potential function to be non-convex. We establish exponential contraction estimates for the reflected Langevin dynamics. These estimates yield quantitative convergence guarantees for the last iterate of the projected algorithm with unbiased stochastic gradients and bounded gradient errors. Our analysis combines geometric control of projection errors with the regularization and mixing properties of the reflected Langevin dynamics. We also prove that the projected algorithm has a unique invariant distribution and quantify its discrepancy from the target. Finally, we provide iteration and gradient evaluation bounds for achieving a prescribed sampling accuracy. Under additional conditions, we spell out the
    
[^10]: 可辨识性下的信息—探索对偶性：紧致遗憾常数、探测方差上限与混杂的对齐代价

    Information-Exploration Duality Under Identification: Sharp Regret Constants, Probe-Variance Caps, and the Alignment Price of Confounding

    [https://arxiv.org/abs/2612.11287](https://arxiv.org/abs/2612.11287)

    该论文揭示了混杂环境下因果效应辨识中“信息获取即控制误差”的对偶关系，推导出 √T 局部极小极大遗憾的紧致常数并证明单次固定幅度探测后坚定执行即可达到最优，同时给出每轮探测方差上限下逐时间跨度精确贝叶斯最优的探测策略，其核心论证经 Rocq 机器验证。

    

    当可预测的动作与过去混杂在一起时，一个在学习未知因果效应的同时又依据该效应采取行动的控制器，只能通过注入随机探测信号来识别该效应，因此每一次探测本身就构成一个控制误差。在一个具有二次代价的标量重复决策模型中，我们推导了在所有自适应策略下 √T 局部极小极大遗憾的紧致常数，并证明单次固定幅度的探测加上随后的坚定执行即可达到该常数。在每轮探测方差受限的约束下，在高斯仿射模型中，“尽早以上限幅度探测然后停止”的策略在任意时间跨度上都是精确的贝叶斯最优；其核心排序论证已在 Rocq 中通过机器验证，并且常数上限只会给贝叶斯遗憾增加一个对数项。1/√t 的方差递减策略会带来渐近因子 √2 的损失，高斯扰动的表现劣于固定幅度探测，而在多维情形下，混杂的代价取决于……（原文摘要在此处截断）

    arXiv:2612.11287v1 Announce Type: cross  Abstract: When predictable actions are confounded with the past, a controller that learns an unknown causal effect while acting on it can identify the effect only through injected random probes, so every probe is itself a control error. In a scalar repeated-decision model with quadratic cost, we derive the sharp constant in the $\sqrt{T}$ local-minimax regret over all adaptive policies and show that a single fixed-magnitude probe followed by commitment attains it. Under per-round caps on the probe variance, probing at the cap as early as possible and then stopping is exactly Bayes optimal at every horizon in the affine Gaussian model; its core ordering argument is machine-checked in Rocq, and a constant cap adds only a logarithmic term to the Bayes regret. A $1/\sqrt{t}$ variance taper costs an asymptotic factor $\sqrt{2}$, Gaussian dither does worse than a fixed-magnitude probe, and in several dimensions the price of confounding depends on how 
    
[^11]: 支持向量机作为简并费米与玻色子系统：间隔分类器中的不相容、残余熵与凝聚

    Support Vector Machines as Degenerate Fermi and Bose Systems: Exclusion, Residual Entropy and Condensation in Margin Classifiers

    [https://arxiv.org/abs/2612.11257](https://arxiv.org/abs/2612.11257)

    本文揭示了软间隔SVM在统计物理上等价于零温极限下自洽费米气体的最大熵支持分配（硬间隔SVM则对应玻色系统），并证明了一条残余熵定律：当最优解不唯一时，零温极限会选取最大熵解。

    

    我们证明软间隔支持向量机（SVM）正是训练点之间支持（support）的最大熵分配在零温极限下的结果，构成一个自洽的费米子气体。在某个温度下对合页损失进行平滑，会使SVM的对偶问题成为一个巨势：对偶变量对应占据数，箱约束对应泡利不相容原理，间隔目标对应化学势，而Karush-Kuhn-Tucker条件则对应零温的费米-狄拉克分布；逻辑回归正是同一系统在有限温度下的形式。我们证明了一条残余熵定律：当温度趋于零时，平滑后的目标函数以等于自由支持向量熵的斜率逼近SVM最优值；当最优解不唯一时，该极限会选取最大熵解，而在Fisher鸢尾花数据上，这一解与标准求解器返回的结果并不相同。玻色-爱因斯坦统计则给出硬间隔SVM，其……

    arXiv:2612.11257v1 Announce Type: new  Abstract: We show that the soft-margin support vector machine (SVM) is exactly the zero-temperature limit of a maximum-entropy allocation of support among training points, a self-consistent gas of fermions. Smoothing the hinge loss at a temperature makes the SVM dual a grand potential: dual variables are occupation numbers, the box constraint is Pauli exclusion, the margin target is the chemical potential, and the Karush-Kuhn-Tucker conditions are the zero-temperature Fermi-Dirac distribution; logistic regression is the same system at finite temperature. We prove a residual-entropy law: as the temperature goes to zero, the smoothed objective approaches the SVM optimum with slope equal to the entropy of the free support vectors, and when the optimum is not unique, the limit selects the maximum-entropy solution, which on Fisher's Iris data differs from the one returned by a standard solver. Bose-Einstein statistics yields the hard-margin SVM, whose 
    
[^12]: miniREM：一种用于高斯混合模型的少遍历EM算法

    miniREM: a few-pass EM algorithm for Gaussian mixtures

    [https://arxiv.org/abs/2612.11252](https://arxiv.org/abs/2612.11252)

    miniREM是一种仅需设置遍历次数的小批量EM算法，它沿用e-means的批大小与步长公式，并通过比较分裂的对数似然增益与移除成本来智能地移除并分裂混合成分，从而在少数几次数据遍历中完成高斯混合模型的拟合。

    

    用于高斯混合模型的期望最大化（EM）算法在每次迭代时都需要读取整个数据集，而标准做法需要数十到数百次这样的遍历。GPU实现虽使每次遍历更快，但并未减少遍历次数。然而，在线EM（即小批量替代方案）在四分之一个世纪之后仍未出现在任何广泛使用的库中，原因在于其批大小和步长必须针对每个问题单独调整。我们提出miniREM（小批量复兴EM），它可以在少数几次遍历中拟合对角高斯混合模型，且遍历次数是其唯一的设置参数。miniREM的批大小和步长直接取自e-means（k-means的少遍历替代方案）的公式且保持不变。e-means移除小簇并复用它们来分裂大簇，而miniREM仅当分裂带来的估计对数似然增益超过移除的估计成本时，才移除一个成分并复用它来分裂另一个成分。这两者均可从响应度计算得出，无需额外遍历。我们展示了

    arXiv:2612.11252v1 Announce Type: new  Abstract: Expectation-maximization (EM) for Gaussian mixtures reads the whole dataset at every iteration, and standard practice needs tens to hundreds of such passes. GPU implementations make each pass faster without reducing their number. However, online EM, the mini-batch alternative, is in no widely used library after a quarter of a century, because its batch and step sizes must be tuned per problem. We propose miniREM (mini-batch revival EM), which fits a diagonal Gaussian mixture in a few passes, whose number is its only setting. miniREM takes its batch and step sizes, unchanged, from the formulas of e-means, a few-pass replacement for k-means. Where e-means removes small clusters and reuses them to split large ones, miniREM removes a component and reuses it to split another only if the estimated gain in log-likelihood of the split exceeds the estimated cost of the removal. Both are computed from the responsibilities at no extra pass. We show
    
[^13]: 通过扩展基本构造来证明因果推断与缺失数据问题中的不可识别性

    Proving Nonidentifiability in Causal Inference and Missing Data Problems by Extending Elementary Constructions

    [https://arxiv.org/abs/2612.11242](https://arxiv.org/abs/2612.11242)

    本文提出了从已有构造扩展生成新的不可识别性构造的工具，证明了对响应指标和代理变量之外的变量施加忠实性约束无法使不可识别量变为可识别，并据此证明了数据融合问题中的不可识别性、推导出缺失数据问题中目标律不可识别的新图判据。

    

    可识别性是因果推断和缺失数据问题中的一个关键概念。在非参数设定下，证明某个因果量或统计量的不可识别性可能是一项艰巨的任务，因为在一般情况下，证明需要构造两个在所有可观测内容上一致、但在所关注的量上不一致的模型。这些构造可能还需要满足忠实性和正性要求。我们提出了一套工具，可以从现有的不可识别性构造出发，创建扩展的不可识别性构造，且无论是否需要满足忠实性要求均适用。我们还证明，仅对响应指标和代理变量之外的所有变量施加忠实性要求，永远不会使原本不可识别的量变为可识别。为说明所提工具的用途，我们证明了若干数据融合问题中的不可识别性，并推导出缺失数据问题中目标律不可识别性的新的充分图判据。

    arXiv:2612.11242v1 Announce Type: cross  Abstract: Identifiability is a key concept in causal inference and missing data problems. Proving the nonidentifiability of a causal or statistical quantity in a nonparametric setting can be a demanding task because, in the general case, the proof requires constructing two models that agree on everything observable but disagree on the quantity of interest. The constructions may also need to satisfy faithfulness and positivity requirements. We present tools for creating extended nonidentifiability constructions from existing ones both with and without the faithfulness requirement. We also show that requiring faithfulness for all variables other than the response indicators and proxy variables never makes a nonidentifiable quantity identifiable. To illustrate the proposed tools, we prove nonidentifiability in some data fusion problems and derive new sufficient graphical criteria for the nonidentifiability of the target law in missing data problems
    
[^14]: Q-过滤解码：在调整大语言模型的同时保留其优势

    Q-Filtered Decoding: Tuning LLMs While Retaining Their Strengths

    [https://arxiv.org/abs/2612.11172](https://arxiv.org/abs/2612.11172)

    该论文提出Q-过滤解码（QFD）方法，在解码的每一步移除导致成功生成概率低于阈值的候选token，从而在提高大语言模型响应成功率的同时控制不必要的干预、保留模型原有的优势能力。

    

    大语言模型（LLM）能力强大，但在诸如安全性、上下文忠实性或推理能力等多种成功标准方面仍可能表现不够完美。给定这样一个标准，我们希望对一个能力强大、已训练好的大语言模型进行调整，以提高其成功响应的比率。提高这一比率需要改变那些原本会失败的响应；相比之下，改变原本会成功的响应则是一种不必要的干预：它无法提高成功率，还可能损害该标准未能衡量的特性。我们将这一权衡形式化为在控制不必要干预率的同时提高成功概率，并由此推导出Q-过滤解码（QFD）。在每一步中，QFD会移除那些导致成功生成的概率低于某一阈值的候选token。当这些概率被精确已知时，QFD的阈值决定了其保留（原有成功响应）的概率下界……（摘要在此处截断）

    arXiv:2612.11172v1 Announce Type: cross  Abstract: LLMs are highly capable, yet they may still be imperfect with respect to a variety of success criteria, such as safety, contextual faithfulness, or reasoning. Given such a criterion, we seek to take a capable, trained LLM and tune it to increase its rate of successful responses. Raising this rate requires changing the responses that would fail. Changing a response that would succeed is, in contrast, an unnecessary intervention: it cannot raise the success rate, and it risks properties that the criterion does not measure. We formalize this tradeoff as raising the success probability while controlling the rate of unnecessary interventions, and derive Q-Filtered Decoding (QFD) from this formulation. At each step, QFD removes the candidate tokens whose probability of leading to a successful generation falls below a threshold. With these probabilities known exactly, QFD's threshold determines a lower bound on the probability that it leaves 
    
[^15]: 基于非参数核得分匹配的生成建模

    Generative Modeling via Nonparametric Kernel Score Matching

    [https://arxiv.org/abs/2612.11087](https://arxiv.org/abs/2612.11087)

    提出了一种基于非参数核得分匹配估计器的单步生成模型，通过直接最小化未平滑的KL散度并利用闭式得分估计进行训练，无需辅助网络即可实现噪声到数据的单步高效映射。

    

    单步生成模型通过单次网络评估即可将噪声映射为数据，从而避免了扩散模型等多步模型所需的迭代采样。在本文中，我们提出了一种基于非参数核得分匹配估计器的新型单步生成模型。该生成器从零开始训练，通过直接最小化生成分布与目标分布之间的库尔巴克-莱布勒散度（KL散度），该目标函数相对于每个生成样本的梯度即为二者得分之差。为了估计该梯度，我们利用了NKSME——一种通过在再生核希尔伯特空间中进行正则化得分匹配所得到的闭式得分估计器。因此，每次训练步骤仅需在小批量数据上进行两次得分估计，无需任何辅助网络。我们基于NKSME的模型能够直接下降未平滑的KL散度，这与近期的漂移模型及其变体不同，后者依赖于核平滑的得分估计。

    arXiv:2612.11087v1 Announce Type: new  Abstract: One-step generative models map noise to data with a single network evaluation, avoiding the iterative sampling of multi-step models such as diffusion models. In this paper, we present a novel one-step generative model based on the nonparametric kernel score matching estimator (NKSME). The generator is trained from scratch by directly minimizing the Kullback--Leibler (KL) divergence between the generated and target distributions, where the gradient of this objective with respect to each generated sample is the difference between their scores. To estimate the gradient, we exploit NKSME, a closed-form score estimator obtained by regularized score matching in a reproducing kernel Hilbert space. Each training step thus reduces to two score estimates on a mini-batch, without auxiliary networks. Our NKSME-based model descends the unsmoothed KL divergence, unlike the recent drifting model and its variants, which rely on kernel-smoothed score est
    
[^16]: 稳健实验设计应以行动为目标，而非不确定性

    Robust Experimental Design Should Target Actions, Not Uncertainty

    [https://arxiv.org/abs/2612.11038](https://arxiv.org/abs/2612.11038)

    该论文提出ARED框架，将实验设计的目标从降低不确定性转向行动的稳健性，通过对候选模型集合构建正则化极小极大优化并闭式求解，使数据采集策略在模型错误设定下依然可靠。

    

    基于模型的实验设计为自适应数据采集提供了有原则的基础，但当所假设的模型存在错误设定时，由此产生的设计可能表现不佳，甚至产生主动的误导。为解决这一问题，我们采用决策理论方法来学习稳健的设计策略。与其以降低不确定性为目标（当模型错误时这一目标可能失去意义），我们针对一个从候选模型集合中进行选择的对抗者来优化数据采集与行动策略，使得这些策略在每一个候选模型下都能同时表现良好。通过对相应的极小极大准则进行正则化，我们能够以闭式解求解内层最大化问题，从而得到一种实用的方法，我们称之为ARED（行动稳健实验设计，Action Robust Experimental Design）。我们的方法对对抗者类别不设限制，并提出基于RKHS（再生核希尔伯特空间）的对抗者来建模现实中常见的模型错误设定形式。在多个具有挑战性的基准任务上……

    arXiv:2612.11038v1 Announce Type: cross  Abstract: Model-based experimental design provides a principled foundation for adaptive data acquisition, but when the assumed model is misspecified, the resulting designs can be poor or even actively misleading. To address this, we take a decision-theoretic approach to learning robust design policies. Rather than targeting reductions in uncertainty, which can lose their meaning when the model is wrong, we optimise data-acquisition and action policies against an adversary that selects from a set of candidate models, so that the policies simultaneously perform well under every candidate model. Regularising the corresponding minimax criterion allows us to solve the inner maximisation problem in closed-form, yielding a practical methodology we call ARED (Action Robust Experimental Design). Our approach is agnostic to the adversary class, and we propose RKHS-based adversaries to model realistic forms of misspecification. Across several challenging b
    
[^17]: 当输入超越高斯分布时，SGD何时能学习单个神经元？

    When Does SGD Learn a Single Neuron beyond Gaussian Inputs?

    [https://arxiv.org/abs/2612.11027](https://arxiv.org/abs/2612.11027)

    该论文将SGD学习单个神经元的高斯样本复杂度保证推广到了非高斯但独立的输入情形——当目标方向分散于坐标上时，或在分布对称且目标 $\ell_4$ 范数较小时，SGD仍以高斯速率学习，同时指出稀疏目标（如Rademacher输入下的单坐标目标）会使该保证失效。

    

    关于随机梯度下降（SGD）如何学习特征的大部分理论都假设输入服从高斯分布，在此假设下，在线SGD可以从数量接近维度线性的样本中学习单个神经元。当输入坐标相互独立但并非高斯分布时，这一保证是否仍然成立？我们证明，当目标方向分散在各个坐标上时，SGD仍能以高斯速率进行学习；并且在输入分布对称的条件下，对于每一个具有较小 $\ell_4$ 范数的目标都能成立。该分析结合了一个逐分量的Stein恒等式——它消去了正交投影之间的主要非高斯依赖性——以及一个界，该界表明SGD迭代在学习所需的时间尺度上保持分散状态，这一性质在先前的工作中曾被猜测。对于稀疏目标，该保证可能失效，例如在Rademacher输入下，一个光滑且严格单调递增的激活函数会使球面SGD偏离单坐标目标。

    arXiv:2612.11027v1 Announce Type: cross  Abstract: Much of the theory of how stochastic gradient descent (SGD) learns features assumes Gaussian inputs, under which online SGD learns a single neuron from a number of samples near-linear in the dimension. Does this guarantee survive when the input coordinates are independent but not Gaussian? We show that SGD still learns at the Gaussian rate when the target direction is spread across coordinates, and under symmetric distributions for every target with small $\ell_4$ norm. The analysis combines a componentwise Stein identity, which cancels the leading non-Gaussian dependence between orthogonal projections, with a bound showing that SGD iterates stay spread out over the time scale learning requires, a property conjectured in prior work. For sparse targets the guarantee can fail, for example with Rademacher inputs, where a smooth, strictly increasing activation pushes spherical SGD away from a one-coordinate target.
    
[^18]: 局部倾斜下的总体稳健性与不确定性量化

    Population Robustness and Uncertainty Quantification under Local Tilts

    [https://arxiv.org/abs/2612.10912](https://arxiv.org/abs/2612.10912)

    该论文提出基于影响泛函的局部倾斜分析框架，用于量化总体分布倾斜下的统计稳健性、识别最具影响力的倾斜方向并构建参数置信集。

    

    我们研究在统计估计中由于异常值、缺失数据或样本受到对抗性污染而偏离传统抽样误差时的稳健性与稳定性问题。以往的工作主要研究删除部分样本所导致的后果，而我们关注在存在潜在总体倾斜时统计推断问题中的稳健性量化。我们提供了通用的方法来识别倾斜带来的后果、估计影响最大的倾斜方向、推断与具体问题相关的参数，并为这些参数构建置信集。我们的方法本质上是借助影响泛函来研究局部倾斜——不同于通常衡量删除某个样本所引起的参数变化的影响函数，影响泛函将任意的分布倾斜映射为参数的偏移。现有方法往往只能提供保守的最坏情况保证，无法为总体倾斜问题提供足够的推断能力。

    arXiv:2612.10912v1 Announce Type: cross  Abstract: We study robustness and stability in statistical estimation that deviates from conventional sampling error due to outliers, missing data or adversarial corruption of the samples. Previous works primarily study the consequences of removing portions of the samples, while we focus on robustness quantification in statistical inferential questions when there is a potential population tilt. We provide generic approaches to identify consequences of the tilts, estimate the most influential tilt direction, infer problem-specific parameters and build confidence sets for them.   Our methodology amounts to studying local tilts through the influence functional, which---unlike usual influence functions that measure the variation in the parameter due to removal of a sample---maps arbitrary distributional tilts to parameter shifts. Existing approaches often provide conservative worst-case guarantees and fall short of providing inferential power to pop
    
[^19]: 基于离散评分裁判的Best-of-N选择：精确分析与评分标准设计

    Best-of-N Selection with Discrete Judges: Exact Analysis and Rubric Design

    [https://arxiv.org/abs/2612.10757](https://arxiv.org/abs/2612.10757)

    本文首次针对离散评分裁判的Best-of-N测试时选择推导出期望选择质量的精确解析表达式，揭示性能上限由最高分候选质量决定、收敛速度由最高分频率控制，并证明通过精心设计评分标准（如调整最高分阈值）可在不增加裁判调用的情况下将选择质量提升0.93个标准差。

    

    测试时选择方法会生成多个候选回答，并使用裁判从中选出得分最高的回答。现有分析大多假设分数是连续的，然而实际部署的裁判通常产生离散的评分，这会造成并列情况并限制选择效果。我们在离散评分条件下推导出了期望选择质量的精确表达式，并证明性能会趋近于一个由最高分候选质量所决定的上限，其收敛速度由最高分出现频率控制。逼近这一上限所需的候选池规模大约与最高分频率的倒数成正比，而增加评分标准的等级主要在最高分难以达到时才会起作用。这些结果使评分标准设计成为测试时扩展问题的一部分。在受控实验中，调整最高分阈值可以在不增加额外裁判调用的情况下将选择质量提高0.93个标准差。使用真实LLM裁判的实验进一步验证了这些发现。

    arXiv:2612.10757v1 Announce Type: cross  Abstract: Test-time selection generates multiple candidates and uses a judge to choose the highest-scoring response. Existing analyses largely assume continuous scores, although deployed judges often produce discrete ratings that create ties and limit selection. We derive an exact expression for expected selection quality under discrete scoring and show that performance approaches a ceiling determined by the quality of top-scoring candidates, with convergence controlled by top-score frequency. The candidate pool required to approach this ceiling scales approximately with the inverse top-score frequency, and additional rubric levels matter primarily when the highest score is difficult to reach. These results make rubric design part of the test-time scaling problem. In controlled experiments, adjusting the top-score threshold improves selected quality by $0.93$ standard deviations without additional judge calls. Experiments with real LLM judges fu
    
[^20]: 小步长还是多棵树？高维梯度提升的精确理论

    Small Steps or Many Trees? An Exact Theory of Boosting in High Dimensions

    [https://arxiv.org/abs/2612.10720](https://arxiv.org/abs/2612.10720)

    该论文用随机矩阵理论推导出高维梯度提升的精确测试准确率公式，证明学习率并非正则化器而只是缩放随机基学习器的噪声，并揭示每轮平均 M 棵随机树等价于将学习率除以 M，从而可将训练轮数减少 M 倍以加速分布式训练。

    

    梯度提升通常依靠反复试错得到的经验法则进行调优：使用较小的学习率、在数据的随机子样本上拟合每棵树，以及提前停止。当特征数量与样本数量成比例增长时，我们对这些规则给出了解释。对于线性基学习器，boosting 仅通过样本协方差矩阵的特征值和特征向量作用于数据，我们利用随机矩阵理论推导出了其精确的测试准确率。该公式表明，学习率并不是正则化器：它只是缩放随机基学习器所引入的噪声。因此，子采样在小学习率时有帮助，在大学习率时有害，并且每轮平均 M 棵随机树等价于将学习率除以 M。我们在 13 个数据集上验证了 XGBoost、LightGBM 和 CatBoost 的这一等价性。每轮平均 M 棵树所需的训练轮数减少 M 倍，这能加速分布式训练，因为每一轮……

    arXiv:2612.10720v1 Announce Type: cross  Abstract: Gradient boosting is tuned with rules of thumb found by trial and error: use a small learning rate, fit each tree on a random subsample of the data, and stop early. We explain these rules when the number of features grows in proportion to the number of samples. With linear base learners, boosting acts on the data only through the eigenvalues and eigenvectors of the sample covariance matrix, and we derive its exact test accuracy with random matrix theory. The formula shows that the learning rate is not a regularizer: it only scales the noise added by a randomized base learner. Hence subsampling helps at small learning rates and hurts at large ones, and averaging $M$ randomized trees per round is equivalent to dividing the learning rate by $M$. We confirm this equivalence for XGBoost, LightGBM and CatBoost on 13 datasets. Averaging $M$ trees per round needs $M$ times fewer rounds, which speeds up distributed training, where every round r
    
[^21]: 论部分指定因果模型中的最优单元识别

    On Identifying Optimal Units with Partially Specified Causal Models

    [https://arxiv.org/abs/2612.10612](https://arxiv.org/abs/2612.10612)

    该论文针对参数部分未知的结构因果模型形式化了“最优单元可识别性”问题，证明即使无法计算因果目标函数的具体取值，最优单元有时仍可被唯一确定，从而放宽了单元选择问题对模型参数完全已知的依赖。

    

    我们研究了在因果结构已知但部分模型参数未知情况下的因果单元选择问题。单元选择问题旨在识别最有可能表现出由因果目标函数所描述的期望行为模式的对象（称为“单元”）。我们的工作基于两点观察。第一，近期的工作（Huang and Darwiche, 2023, 2024）提供了一种归约方法，在假设因果模型参数完全指定的前提下，通过在辅助模型上计算经典的条件概率来评估一大类因果目标函数。第二，评估目标函数所需的参数对于优化该函数而言可能是非必要的：有时即使无法确定目标函数的取值，最优单元也能被唯一地确定。我们针对部分指定的结构因果模型（SCM）形式化了最优单元可识别性问题，并区分了影响目标函数取值的参数……（摘要原文在此处被截断）

    arXiv:2612.10612v1 Announce Type: cross  Abstract: We study causal unit selection when the causal structure is available but some model parameters are unknown. The unit selection problem aims to identify objects, called units, that are most likely to exhibit a desired mode of behavior described by a causal objective function. Our work is based on two observations. First, recent work (Huang and Darwiche, 2023, 2024) provides a reduction that evaluates a broad class of causal objective functions by evaluating a classical conditional probability on an auxiliary model, assuming the causal model parameters are fully specified. Second, parameters needed to evaluate the objective function may be unnecessary for optimizing it: sometimes the optimal unit can be uniquely determined even when the values of the objective function cannot be. We formalize optimal-unit identifiability for partially specified structural causal models (SCMs) and distinguish parameters that affect objective function val
    
[^22]: AccentGrad：基于扩散模型的重音转换方法，结合密度比引导与语音嵌入转换

    AccentGrad: Diffusion-Based Accent Conversion with Density Ratio Guidance and Phonetic Embedding Conversion

    [https://arxiv.org/abs/2612.10594](https://arxiv.org/abs/2612.10594)

    提出AccentGrad，一种无需目标重音参考语音的扩散模型重音转换框架，通过密度比引导和语音嵌入转换在分布与表示两个层面实现非平行训练下的重音控制。

    

    本文研究免参考重音转换（AC），其目标是在保持输入语音的语言内容和说话人身份的同时，将输入语音的重音修改为指定的目标重音，且在推理时不需要目标重音的参考语音。我们关注非平行训练设置，即不需要成对源重音和目标重音的语音数据。为了在这一设置下实现免参考的重音转换，我们提出了AccentGrad，一个基于扩散模型的重音转换框架，它可以在分布和表示两个层面显式控制重音特征。第一个关键思想是密度比引导，即将具有目标重音的语音样本视为正例，将具有非目标重音的语音样本视为负例。逆向扩散过程被引导向一个通过正负分布之间的密度比对整体数据分布加权所得到的分布。（摘要原文在此处截断）

    arXiv:2612.10594v1 Announce Type: cross  Abstract: This paper addresses reference-free accent conversion (AC), which aims to modify the accent of an input utterance toward a specified target accent while preserving its linguistic content and speaker identity, without requiring target-accent reference speech at inference time. We focus on a non-parallel training setting, where no paired source- and target-accent utterances are required. To achieve reference-free AC in this setting, we propose AccentGrad, a diffusion-based AC framework that explicitly controls accent characteristics at both the distribution and representation levels. The first key idea is density ratio guidance, in which speech samples with the target accent are treated as positive examples and those with non-target accents as negative examples. The reverse diffusion process is guided toward a distribution obtained by weighting the overall data distribution by the density ratio between the positive and negative distribut
    
[^23]: 来自异构机器评判者的人类偏好分数最优迁移学习及其在大语言模型排序中的应用

    Optimal Transfer Learning for Human Preference Scores from Heterogeneous Machine Judges with Application to LLM Rankings

    [https://arxiv.org/abs/2612.10590](https://arxiv.org/abs/2612.10590)

    提出基于Bradley–Terry模型的自适应偏好迁移估计器APTE，通过挖掘异构机器评判者共享的低维偏好空间并将迁移估计与仅人类数据估计自适应聚合，实现了最优的人类偏好分数估计，可用于改进大语言模型排序。

    

    人类成对比较是对大语言模型（LLM）等候选系统进行可靠评估与排序的核心手段，但大规模收集成本高昂。机器评判者（包括LLM评估器和奖励模型）可以提供大量辅助比较，然而它们的偏好往往与人类偏好以及彼此之间存在差异。我们在Bradley–Terry模型下提出了一种自适应偏好迁移估计器（APTE）。APTE利用异构机器评判者之间共享的公共低维偏好空间来改进人类偏好估计。具体而言，我们首先构建机器偏好矩阵的低秩初步估计器，并应用一步Fisher校正来改进公共偏好空间的估计；随后在所学空间内估计人类偏好分数，并通过指数聚合方式将所得估计器与仅使用人类数据的估计器自适应结合。

    arXiv:2612.10590v1 Announce Type: cross  Abstract: Human pairwise comparisons are central to the reliable evaluation and ranking of candidate systems, such as large language models (LLMs), but are costly to collect at scale. Machine judges, including LLM evaluators and reward models, provide abundant auxiliary comparisons. However, their preferences often differ from human preferences and from one another. We propose an adaptive preference transfer estimator (APTE) under the Bradley--Terry model. APTE exploits a common low-dimensional preference space shared across heterogeneous machine judges to improve human preference estimation. Specifically, we first construct a low-rank pilot estimator of the machine preference matrix and apply a one-step Fisher correction to improve the estimation of the common preference space. We then estimate human preference scores within the learned space and adaptively combine the resulting estimator with a human-only estimator through exponential aggregat
    
[^24]: HERA：基于Kronecker结构基的高有效秩自适应参数高效微调方法

    HERA: High Effective Rank Adaptation via Kronecker-Structured Bases for Parameter-Efficient Fine-Tuning

    [https://arxiv.org/abs/2612.10249](https://arxiv.org/abs/2612.10249)

    该论文提出HERA方法，通过SVD将增量权重解耦为输入基、谱缩放和输出基，并利用Kronecker结构参数化这些基，在参数高效微调中以低参数量实现高有效秩更新，突破LoRA低秩约束对复杂推理任务的限制。

    

    参数高效微调（PEFT）方法通过仅更新少量参数来使大型语言模型适应下游任务。尽管LoRA因其简单高效而被广泛采用，但其低秩约束可能限制更新的表达能力，尤其是在复杂推理任务中。现有的高秩变体虽然能缓解这一瓶颈，但往往依赖于受限的更新结构、对更新方向的自适应性有限，或会增加内存开销。本文提出了HERA，一种新颖的自适应方法，能够在保持低参数量的同时实现高有效秩更新。通过奇异值分解（SVD）的视角审视更新权重，我们将增量权重解耦为输入基、谱缩放和输出基。为了减少参数数量并将计算开销维持在适度水平，我们使用Kronecker结构对输入和输出基进行参数化……

    arXiv:2612.10249v1 Announce Type: new  Abstract: Parameter-Efficient Fine-Tuning (PEFT) methods adapt large language models to downstream tasks by updating only a small number of parameters. Although LoRA is widely adopted for its simplicity and efficiency, its low-rank constraint may limit the expressive capacity of updates, particularly for complex reasoning tasks. Existing high-rank variants alleviate this bottleneck, but often rely on restricted update structures, offer limited adaptability of update directions, or incur increased memory overhead. In this paper, we propose HERA, a novel adaptation method that enables high effective rank updates while maintaining a low parameter count. Viewing the update weight through the lens of Singular Value Decomposition (SVD), we decouple the delta weight into an input basis, spectral scaling, and an output basis. To reduce parameter counts and keep the computational overhead moderate, we parameterize the input and output basis with Kronecker 
    
[^25]: 从多状态计数数据中可扩展地联合学习共享与状态特异的有向网络

    Scalable joint learning of shared and state-specific directed networks from multi-state count data

    [https://arxiv.org/abs/2612.10244](https://arxiv.org/abs/2612.10244)

    提出了一种基于负二项似然与可微无环性约束的可扩展联合学习方法，可同时从多状态计数数据中学习共享骨干网络与各状态特异的有向无环图。

    

    从相关的计数数据集中学习有向图，需要在共享信息的同时允许各图结构存在差异。我们提出了一种方法，利用负二项似然、稀疏性惩罚和可微的无环性函数，联合估计各状态特有的有向无环图。其中，参考锚定式方法从指定的参考图出发估计系数差异，而潜在骨干式方法则无需选择参考图即可估计共享成分。我们刻画了共享惩罚与偏差惩罚如何在两个成分之间分配固定的状态系数。仿真实验在不同规模的网络下评估了参考图、状态特异边和差异边的恢复效果，并与因果结构学习及多图学习基线方法比较了精度与运行时间的权衡。结果表明，结构化的联合估计能够在保留状态特异结构的同时恢复异质的有向网络。

    arXiv:2612.10244v1 Announce Type: cross  Abstract: Learning directed graphs from related count datasets requires sharing information while allowing their structures to differ. We propose a method that jointly estimates state-specific directed acyclic graphs using a negative-binomial likelihood, sparsity penalties, and a differentiable acyclicity function. A reference-anchored formulation estimates coefficient differences from a designated reference graph, whereas a latent-backbone formulation estimates a shared component without choosing a reference. We characterize how the shared and deviation penalties allocate fixed state coefficients between these components. Simulations evaluate reference, state-specific, and differential-edge recovery across variable network sizes and compare accuracy--runtime trade-offs with causal-structure and multi-graph learning baselines. The results suggest that structured joint estimation can recover heterogeneous directed networks while retaining state-s
    
[^26]: Nesterov 流点收敛的锐利阻尼阈值

    The Sharp Damping Threshold for Point Convergence of Nesterov Flow

    [https://arxiv.org/abs/2612.10225](https://arxiv.org/abs/2612.10225)

    本文确定了 Nesterov 流点收敛的精确阻尼阈值为 $\alpha=3$，并证明当 $0<\alpha<3$ 时存在光滑凸函数使 Nesterov 轨迹发散至无穷（尽管目标函数值仍收敛），从而完整解决了该长期开放问题。

    

    Nesterov 流在阻尼参数 $\alpha>3$ 时的点收敛性此前已在文献 [Attouch2018] 中得到确立，临界情形 $\alpha=3$ 最近在文献 [JangRyu2026] 中得到解决。本文对每一个 $0<\alpha<3$，构造了一个连续可微、全局 Lipschitz 的凸目标函数，其极小值点集非空，但 Nesterov 轨迹却逃逸至无穷远处，同时其目标函数值仍收敛于极小值。这解决了这一长期悬而未决的问题中最后剩余的开放区间 $1\leq\alpha<3$。

    arXiv:2612.10225v1 Announce Type: cross  Abstract: Point convergence of the Nesterov flow for $\alpha>3$ was previously established in \cite{Attouch2018}. The critical case $\alpha=3$ was recently settled in \cite{JangRyu2026}. For every $0<\alpha<3$, we construct a continuously differentiable, globally Lipschitz convex objective with a nonempty set of minimizers for which the Nesterov trajectory escapes to infinity while its objective value converges to the minimum. This resolves the remaining open regime $1\leq\alpha<3$ of this longstanding question.
    
[^27]: 局部解析性与扩散模型的最优统计速率

    Local Analyticity and Optimal Statistical Rates for Diffusion Models

    [https://arxiv.org/abs/2612.10145](https://arxiv.org/abs/2612.10145)

    该论文通过证明高斯去噪函数在噪声观测与噪声尺度上的联合局部解析性，并利用规模可控的深度ReLU网络逼近去噪函数，证明了扩散模型对亚高斯分布的估计可达到最优总变差误差速率 $\widetilde{O}(n^{-\beta/(2\beta+d)})$。

    

    我们研究高斯去噪函数的局部解析性，以推导扩散模型分布估计的收敛速率。对于任意目标分布，条件噪声均值在含噪观测和正噪声尺度上是联合解析的。在每个尺度上，我们给出了在含噪分布下以高概率成立的解析半径的显式下界，且其常数与目标分布无关。在亚高斯尾部条件下，我们利用这些界通过一个规模可控的深度ReLU网络在不同尺度上逼近去噪函数。我们分析了扩散模型中采用采样噪声尺度的经验去噪风险最小化方法。对于 $\mathbb{R}^d$ 上在总变差意义下具有高斯平滑偏差 $O(\sigma^\beta)$ 的亚高斯分布（$\beta\in(0,2]$），基于 $n$ 个观测，Euler-Maruyama 扩散采样器可达到期望总变差误差 $\widetilde{O}(n^{-\beta/(2\beta+d)})$。对于密度分布……（摘要在此处截断）

    arXiv:2612.10145v1 Announce Type: cross  Abstract: We study local analyticity of the Gaussian denoising function to derive rates for distribution estimation with diffusion models. For any target distribution, the conditional noise mean is jointly analytic in the noisy observation and the positive noise scale. At each scale, we give explicit lower bounds on the radii of analyticity that hold with high probability under the noisy law, with constants independent of the target. Under sub-Gaussian tails, we use these bounds to approximate the denoising function across scales by a deep ReLU network of controlled size. We analyze empirical denoising risk minimization with sampled noise scale for diffusion models. For sub-Gaussian distributions on $\mathbb{R}^d$ with Gaussian smoothing bias $O(\sigma^\beta)$ in total variation, $\beta\in(0,2]$, the Euler-Maruyama diffusion sampler attains expected total variation error $\widetilde{O}(n^{-\beta/(2\beta+d)})$ from $n$ observations. For densities
    
[^28]: lightRF：利用连续优化加速随机森林

    lightRF: Accelerating Random Forests with Continuous Optimization

    [https://arxiv.org/abs/2612.10101](https://arxiv.org/abs/2612.10101)

    该论文提出 lightRF 算法，利用 CART 分裂准则在大规模数据上的局部光滑性，用快速梯度下降优化替代穷举搜索，从而有效加速具有高基数和连续特征的随机森林训练。

    

    随机森林（RF）是最流行的表格数据现成机器学习算法之一，在神经科学和金融等领域有着广泛的应用。然而，对于大规模数据集，它们的计算开销可能非常高。诸如 ranger 之类的现有工作通过紧凑地表示数据来提升随机森林的速度，但其优势在一定程度上仅限于特征基数较低的情形。对于具有高基数和连续特征的随机森林，计算瓶颈仍然是一个悬而未决的问题。基于分类与回归树（CART）的分裂准则在超大数据集上可以被光滑函数很好地近似这一前提，我们提出了 lightRF，该算法用快速的梯度下降优化替代穷举搜索来处理大节点。我们关于 CART 分裂准则在海量数据中具有局部光滑性的核心前提，使得能够整合来自优化领域的思想，从而显著加速大规模数据集上随机森林的训练。

    arXiv:2612.10101v1 Announce Type: cross  Abstract: Random forests (RF) are among the most popular off-the-shelf machine learning algorithms for tabular data, with wide applications in fields such as neuroscience and finance. However, they can be computationally expensive for massive datasets. Existing works such as ranger have improved the speed of RF by compactly representing the data, but its advantage remains somewhat limited to cases where the features have low cardinality. For RF with high cardinality and continuous features, the computational bottleneck remains an open problem. Building on a premise that the split criterion for classification and regression trees (CART) can be approximated well by a smooth function for very large data sets, we propose lightRF, an algorithm that replaces the exhaustive search by a fast gradient descent optimization for large nodes. Our core premise of local smoothness of CART split criterion in massive data enables integrating ideas from optimizat
    
[^29]: 莫叹悔：基于子集贝尔曼不等式的训练顺序认证

    Regret-Me-Not: Certifying Training Order via Subset-Bellman Inequalities

    [https://arxiv.org/abs/2612.10093](https://arxiv.org/abs/2612.10093)

    本文提出利用子集贝尔曼不等式高效认证训练更新顺序带来的“终端遗憾”，仅需枚举极小部分顺序即可获得近乎精确的最优性差距证书。

    

    应用 n 次训练更新的顺序会显著改变模型的最终损失。我们高效地认证“终端训练顺序遗憾”，即所选顺序的最终损失与所有 n! 种顺序中最佳损失之间的差异。利用贝尔曼不等式，我们的证书为每个训练历史所能达到的最佳终端损失提供了下界。这些历史由迄今为止已应用的更新所定义，仅当相同更新的不同序列出现分歧时才对它们的顺序加以区分。对于仿射更新，我们证明了在严格一阶裕度下多项式证书是精确的，但在平局情形下会留下差距。在蛋白质稳定性和基因调控序列活性数据上使用仿射更新，其中遗憾分别达到最终损失的 3.2% 和 32.8%，在 n=8 时仅枚举 11% 和 1.8% 的顺序后，我们便获得了低于 0.0001% 的认证最优性差距。对于神经网络，每个……

    arXiv:2612.10093v1 Announce Type: new  Abstract: The order in which n training updates are applied can substantially change the final loss of a model. We efficiently certify terminal training-order regret, the difference between the final loss of a chosen order and the best of all n! orders. Using Bellman inequalities, our certificates provide a lower bound on the best terminal loss achievable from each training history. These histories are defined by the updates applied thus far, distinguishing their order only when different sequences of the same updates diverge. For affine updates, we prove that polynomial certificates are exact under strict first-order margins, but leave a gap under ties. Using affine updates on protein-stability and gene-regulatory sequence activity data, where regret reaches 3.2% and 32.8% of the final loss, respectively, we obtain certified optimality gaps below 0.0001% after enumerating only 11% and 1.8% of the orders at n=8. For neural networks, bounds for eac
    
[^30]: 基于潜在线性模型与最优传输流的局部流形识别

    Local Manifold Identification with Latent Linear Models and OT Flows

    [https://arxiv.org/abs/2612.10081](https://arxiv.org/abs/2612.10081)

    该论文证明最优传输映射能够保持流形结构，并提出通过预训练最优传输流映射潜在线性模型的方法，显著降低线性近似误差，从而从噪声观测中更好地恢复查询点附近的局部流形。

    

    流形假设指出，高维数据通常集中在低维结构附近。识别这些局部流形结构使我们能够将信号与噪声分离。在本文中，我们研究利用预训练的最优传输流，从带噪声的局部观测中恢复查询点 $y_0$ 附近的局部流形的问题。首先，我们证明 Brenier 最优传输映射保持流形结构：$m$ 维数据流形的原像本身是参考空间中的一个 $m$ 维流形。其次，受这一结果的启发，我们提出了一个潜在变量模型，该模型将线性模型通过传输流进行映射。我们证明线性近似误差被最优传输映射显著降低，从而对非线性数据流形实现更好的逼近。第三，注意到所得似然函数的难以处理性，我们采用了 Fisher 得分估计——一种最近……

    arXiv:2612.10081v1 Announce Type: cross  Abstract: The manifold hypothesis states that high-dimensional data often concentrate near low-dimensional structures. Identifying these local manifold structures allows us to separate signal from noise. In this paper, we study the problem of local manifold recovery around a query point $y_0$ from noisy local observations, using a pretrained optimal transport flow. First, we prove that the Brenier optimal transport map preserves manifold structure: the preimage of an $m$-dimensional data manifold is itself an $m$-dimensional manifold in the reference space. Second, motivated by this result, we propose a latent variable model that maps a linear model through the transport flow. We prove that the linear approximation error is significantly reduced by the optimal transport map, leading to a better approximation of the non-linear data manifold. Third, noting the intractability of the resulting likelihood, we deploy Fisher score estimation --- a rece
    
[^31]: 基于运动学与行程后证据的常规车辆远程信息处理触盲式碰撞识别

    Trigger-Blind Collision Identification from Routine Vehicle Telematics Using Kinematic and Post-Trip Evidence

    [https://arxiv.org/abs/2612.10073](https://arxiv.org/abs/2612.10073)

    提出一种不依赖触发记录的回顾性框架，仅用车队车辆的常规GPS远程信息数据，通过提升多示例学习与逻辑回归识别遗漏的碰撞事件并估计碰撞时刻。

    

    本文研究的车队车辆在行程中保留常规的全球定位系统（GPS）记录。另外，车载加速度计信号中的阈值越限（称为触发）会促使设备保存一段短时高频记录用于碰撞评估。仅限于这些记录的审查会遗漏没有记录触发的行程中发生的碰撞，即使这些行程记录仍然可用。因此，我们提出一种回顾性、触发无关（trigger-blind）的框架，利用从这些记录中提取的速度和加速度扫描每一次行程。提升多示例学习（boosted multiple-instance learning）在仅有行程级标签、没有碰撞时刻标注的情况下生成局部运动学证据分数。最大池化汇总行程级证据并估计碰撞时刻。岭-逻辑回归分类器将运动学证据与相对于此前90天的后续车辆活动相结合。在4400次触发筛选行程的30次训练-留出划分中，……

    arXiv:2612.10073v1 Announce Type: cross  Abstract: The fleet vehicles studied here retain routine Global Positioning System records across trips. Separately, a threshold crossing in the onboard accelerometer signal, called a trigger, prompts the device to save a short high-frequency recording for collision assessment. A review limited to these recordings misses collisions on trips with no recorded trigger, even though their trip records remain available. We therefore propose a retrospective, trigger-blind framework that scans each trip using speed and acceleration derived from those records. Boosted multiple-instance learning produces local kinematic evidence scores from trip-level labels without collision-time annotations. Maximum pooling summarizes trip-level evidence and estimates the collision time. A ridge-logistic classifier combines kinematic evidence with subsequent vehicle activity relative to the preceding 90 days. In 30 train-holdout splits of 4,400 trigger-selected trips, t
    
[^32]: 基于主化-最小化的生成式耦合

    Generative Couplings via Majorization-Minimization

    [https://arxiv.org/abs/2612.10032](https://arxiv.org/abs/2612.10032)

    该论文将深度生成建模统一表述为耦合分布空间上的泛函最小化问题，并通过主化-最小化框架进行迭代求解，从而将漂移模型、WGAN、流匹配和整流流等多种生成方法的学习更新纳入同一理论框架。

    

    我们将深度生成建模转化为一个泛函最小化问题，即在耦合分布空间中寻找将易于处理的源分布 μ₀ 与目标数据分布 μ₁ 配对的耦合分布。我们的一般性泛函目标由两部分之和构成：一个是凹泛函 F，用于衡量对于给定的耦合 π，某类近似模型所能达到的最优回归代价；另一个是凸项 G，用于约束耦合，通常通过其目标边际分布来实现。我们通过迭代构造以当前近似耦合为锚点的 -F 的 Bregman 散度来最小化该目标（主化），从而通过求解一个易于处理的凸问题来降低泛函代价（最小化）。这一统一的表述形式将 *drifting models*（漂移模型）或 *WGANs* 中提出的学习更新关联起来，并为 *flow matching*（流匹配）和 *rectified flow*（整流流）的耦合更新提供了理论动机。对于硬边际约束的情形，精确更新是一个最优传输问题……

    arXiv:2612.10032v1 Announce Type: new  Abstract: We cast deep generative modeling as a functional minimization problem in the space of coupling distributions pairing a tractable source $\mu_0$ to a targeted data distribution $\mu_1$. Our generic functional objective is the sum of a concave functional $F$ measuring, for a given coupling $\pi$, the best regression cost achievable by a selected class of approximation models, and a convex term $G$ constraining the coupling, typically through its target marginal. We minimize this objective by iteratively constructing a Bregman divergence of $-F$ anchored at the current approximated coupling (Majorization), allowing to decrease the functional cost by solving a tractable convex problem (Minimization). The same formulation relates learning update proposed in \textit{drifting models} or \textit{WGANs} and motivates coupling updates for \textit{flow matching} and \textit{rectified flow}. For a hard marginal constraint, the exact update is an opt
    
[^33]: 稳健函数线性回归的迁移学习

    Transfer Learning for Robust Functional Linear Regression

    [https://arxiv.org/abs/2612.09977](https://arxiv.org/abs/2612.09977)

    本文提出将自适应Huber回归与迁移学习相结合的稳健函数线性回归框架，通过基于一维密度估计的重要性加权规避维数灾难，有效应对异常值、重尾噪声和小样本量带来的挑战。

    

    本文提出了一种新颖的面向稳健函数线性回归（FLR）的迁移学习框架，以应对函数数据分析（FDA）中由异常值、重尾噪声和小样本量带来的挑战。传统的函数线性回归方法依赖最小二乘估计，当模型假设被违背时，往往会产生有偏或低效的估计结果。为了增强稳健性，我们将自适应Huber回归与迁移学习相结合，利用相关的源数据集来改进目标模型的估计。我们的方法通过聚焦于一维密度估计来进行重要性加权，从而规避了维数灾难。理论与实证分析表明，该方法在对称、非对称及重尾误差分布下，在预测精度和稳健性方面均表现出良好的性能。

    arXiv:2612.09977v1 Announce Type: new  Abstract: This paper introduces a novel transfer learning framework for robust functional linear regression (FLR) to address challenges posed by outliers, heavy-tailed noise, and small sample sizes in functional data analysis (FDA). Traditional FLR methods, which rely on least-squares estimation, often yield biased or inefficient estimates when model assumptions are violated. To enhance robustness, we integrate adaptive Huber regression with transfer learning, leveraging related source datasets to improve target model estimation. Our approach circumvents the curse of dimensionality by focusing on one-dimensional density estimation for importance weighting. Theoretical and empirical analyses demonstrate the favorable performance of our method in prediction accuracy and robustness across symmetric, asymmetric, and heavy-tailed error distributions.
    
[^34]: 反事实世界模型的自适应残差迁移

    Adaptive Residual Transport for Counterfactual World Models

    [https://arxiv.org/abs/2612.09871](https://arxiv.org/abs/2612.09871)

    提出自适应残差迁移（ART）方法，通过分离协方差尺度与形状来自动选择扰动几何结构，将观测到的事实残差准确迁移到替代动作下，同时分别处理共享预测误差与读出噪声，从而提升反事实世界模型的预测精度。

    

    反事实世界模型（CWMs）将世界模型从预测所选动作下的结果，扩展到在保持底层扰动实现不变的情况下，推断在相同观测事件中若采取替代动作将会发生什么。当动作改变扰动效应的幅度或方向时，准确的反事实预测需要将观测到的事实残差适配到替代动作上。我们提出了自适应残差迁移（ART）方法，该方法将协方差的尺度与形状分离，从事实数据中选择常数、增益、旋转或组合的扰动几何结构，然后校准残差修正。ART在迁移物理扰动的同时，分别考虑共享预测误差和读出噪声，使修正与动作相关的动力学保持一致，并根据观测残差的可靠性对其进行加权。在明确的共享误差假设下，我们推导了总体（摘要截断）

    arXiv:2612.09871v1 Announce Type: cross  Abstract: Counterfactual World Models (CWMs) extend world models from predicting outcomes under chosen actions to inferring what would have happened under an alternative action in the same observed event, holding the underlying disturbance realization fixed. When actions change the magnitude or orientation of that disturbance's effect, accurate counterfactual prediction requires adapting the observed factual residual to the alternative action. We introduce Adaptive Residual Transport (ART), which separates covariance scale and shape to select constant, gain, rotation, or combined disturbance geometry from factual data, then calibrates the residual correction. ART transports the physical disturbance while accounting separately for shared prediction error and readout noise, aligning the correction with action-dependent dynamics and weighting the observed residual by its reliability. Under explicit shared-error assumptions, we derive the population
    
[^35]: 基于准乐观原则的线性上下文老虎机

    Linear Contextual Bandits with Quasi-Optimism

    [https://arxiv.org/abs/2612.09742](https://arxiv.org/abs/2612.09742)

    该论文提出准乐观原则及EQOL算法框架，用封顶二次奖励替代传统UCB置信半径奖励，使指标无需严格乐观，仍能恢复 $\tilde{O}(d\sqrt{T})$ 的极小极大遗憾界。

    

    许多线性上下文老虎机算法都建立在逐点乐观原则之上：其探索奖励经过精心校准，使得所产生的指标能够以高概率同时上界所有可用动作的期望奖励。我们研究了另一种原则——准乐观原则，即允许指标小于一个有效的置信界。我们提出并分析了EQOL，一个用封顶二次奖励 $\min\{c_{1,t}\|x\|_{V_t^{-1}}^2, c_{2,t}\|x\|_{V_t^{-1}}\}$ 取代通常置信半径奖励的算法框架。其二次分支在逐点上可以小于UCB奖励，因此所产生的指标无需是乐观的。我们针对任意系数 $(c_{1,t}, c_{2,t})$ 证明了通用的遗憾界，将探索成本与准乐观残差分离开来。通过单一的与差距无关的系数调度，EQOL恢复了高概率极小极大 $\tilde{O}(d\sqrt{T})$ 遗憾界。

    arXiv:2612.09742v1 Announce Type: new  Abstract: Many linear contextual bandit algorithms are built around pointwise optimism: their exploration bonuses are calibrated so that the resulting indices simultaneously upper-bound the expected rewards of all available actions with high probability. We study an alternative principle of quasi-optimism, in which the index is allowed to be smaller than a valid confidence bound. We propose and analyze EQOL, an algorithmic framework that replaces the usual confidence-radius bonus with the capped quadratic bonus $\min\{c_{1,t}\|x\|_{V_t^{-1}}^2, c_{2,t}\|x\|_{V_t^{-1}}\}$. Its quadratic branch can be pointwise smaller than the UCB bonus, so the resulting index need not be optimistic. We prove a general regret bound for arbitrary coefficients $(c_{1,t}, c_{2,t})$, separating the exploration cost from the quasi-optimistic residual. With a single gap-agnostic coefficient schedule, EQOL recovers the high-probability minimax $\tilde{O}(d\sqrt{T})$ regre
    
[^36]: 让自我博弈泛化以实现大语言模型的递归自我改进

    Making Self-Play Generalize for LLM Recursive Self-Improvement

    [https://arxiv.org/abs/2612.09570](https://arxiv.org/abs/2612.09570)

    本文提出泛化奖励自我博弈（GRSP）范式，直接以出题任务在未见困难探测任务上引发的跨任务泛化增益（R_gen）作为奖励，克服了传统仅以通过率为目标的自我博弈的“方向性盲区”，使大语言模型的递归自我改进能够真正泛化。

    

    自主自我博弈为大语言模型递归自我改进（RSI）提供了一条超越人工策划数据的可扩展路径，然而现有方法仅以匹配中间求解器通过率（约50%）来奖励出题者。我们证明这种仅基于难度的目标存在“方向性盲区”：在二元策略梯度更新下，通过率仅控制奖励方差的前置因子 √(p(1-p))（该因子在GRPO优势归一化下会被抵消），而对与分布外（OOD）目标梯度的对齐没有施加任何约束。我们提出了泛化奖励自我博弈（GRSP），这是一种领域无关的RSI范式，它奖励直接的跨任务泛化信号 R_gen：即通过共享前缀KV缓存，在未见过的困难前沿探测任务上诱导出的Top-k尾部对数概率增益。理论上，R_gen 充当前向元梯度代理（通过与跨越深度的注意力快权重梯度进行对比验证……）

    arXiv:2612.09570v1 Announce Type: cross  Abstract: Autonomous self-play offers a scalable path beyond human-curated data for LLM recursive self-improvement (RSI), yet existing methods reward proposers solely for matching an intermediate solver pass rate (~50%). We show that this difficulty-only objective suffers from directional blindness: under binary policy-gradient updates, pass rate controls only the reward-variance prefactor $\sqrt{p(1-p)}$ (which cancels under GRPO advantage normalization) while imposing zero constraint on alignment with out-of-distribution (OOD) target gradients. We introduce Generalization-Rewarded Self-Play (GRSP), a domain-agnostic RSI paradigm that rewards a direct cross-task generalization signal $R_{\mathrm{gen}}$: the Top-$k$ tail log-probability gain induced on unseen hard frontier probes via a shared-prefix KV-cache. Theoretically, $R_{\mathrm{gen}}$ acts as a forward meta-gradient proxy (validated against depth-spanning attention fast-weight gradients 
    
[^37]: SKIP-BO：基于结构知识先验与核集成的约束贝叶斯优化

    SKIP-BO: Structural knowledge-informed priors with a kernel ensemble for constrained Bayesian optimization

    [https://arxiv.org/abs/2612.09521](https://arxiv.org/abs/2612.09521)

    SKIP-BO框架通过集成多个Matérn核的采集函数，并结合由大型语言模型从结构力学知识中提取的设计变量特定长度尺度先验进行最大后验估计，显著提升了昂贵结构设计中约束贝叶斯优化的早期搜索效率。

    

    贝叶斯优化（BO）对于高成本的结构设计极具吸引力，因为在这类设计中只能承受数十次分析，而最初的几次迭代在很大程度上决定了实际成本。然而，在这种数据稀缺的阶段，难以预先选择合适的高斯过程（GP）核，且最大似然长度尺度估计不稳定。通用的长度尺度先验不携带任何结构信息，而人工获取先验则需要耗费时间和统计专业知识。本研究旨在利用分析前即可获得的结构知识来提高早期搜索效率。我们提出了SKIP-BO，这是一个约束贝叶斯优化框架，它将三个Matérn核的采集函数平均集成（TRIO）与最大后验估计相结合，其中使用由大型语言模型（LLM）从结构力学知识中提取的、针对各设计变量的长度尺度先验，并在优化开始前将其冻结。SKIP-BO在25个基准问题上进行了评估……

    arXiv:2612.09521v1 Announce Type: cross  Abstract: Bayesian optimization (BO) is attractive for costly structural design, where only tens of analyses are affordable and the first iterations largely determine the practical cost. However, at this data-scarce stage, a suitable Gaussian process (GP) kernel is difficult to select in advance, and maximum likelihood length-scale estimates are unstable. Generic length-scale priors carry no structural information, whereas manual prior elicitation demands time and statistical expertise. This study aims to improve early search efficiency using structural knowledge available before analysis. We propose SKIP-BO, a constrained BO framework combining an ensemble (TRIO) averaging acquisition functions of three Mat\'ern kernels with maximum a posteriori estimation using design-variable-specific length-scale priors elicited by a large language model (LLM) from structural-mechanics knowledge and frozen before optimization. SKIP-BO was evaluated on a 25-b
    
[^38]: Shapley密度：一种基于总体的数据估值方法

    Shapley Density: A Population Approach to Data Valuation

    [https://arxiv.org/abs/2612.09480](https://arxiv.org/abs/2612.09480)

    该论文提出“Shapley密度”这一总体极限概念，证明了适当缩放的数据Shapley值以 $n^{-1/2}$ 的速率收敛到该总体量，并通过与非原子博弈的Aumann-Shapley值建立联系，为总体层面的数据估值提供了公理化基础和更便于解释与统计推断的框架。

    

    数据Shapley值量化了训练数据对学习模型的贡献，但其精确计算需要指数级多次效用评估，且其对数据具体实现的依赖使得解释和统计推断变得复杂。我们提出了数据Shapley的总体（population）视角，将训练数据视为从潜在总体中随机抽取的样本，并研究数据Shapley值的总体极限。对于一大类学习程序（包括惩罚风险最小化和梯度流），我们证明了经过适当缩放的Shapley值以 $n^{-1/2}$ 的速率收敛到一个非退化的总体量，我们将其称为Shapley密度。我们进一步将Shapley密度与非原子博弈中的Aumann-Shapley值联系起来，为总体数据估值提供了公理化基础，并沿缩放总体测度的路径推导出了显式的积分表示……

    arXiv:2612.09480v1 Announce Type: cross  Abstract: Data Shapley values quantify the contributions of training data to a learned model, but their exact computation requires exponentially many utility evaluations, and their dependence on the specific realizations of the data complicates interpretation and statistical inference. We develop a population perspective on Data Shapley, where we view training data as random draws from an underlying population and study the population limit of Data Shapley values. For a broad class of learning procedures, including penalized risk minimization and gradient flow, we establish that properly rescaled Shapley values converge at rate $n^{-1/2}$ to a non-degenerate population quantity, which we call the Shapley density. We further connect the Shapley density to the Aumann-Shapley value for nonatomic games, providing an axiomatic foundation for population data valuation, and derive an explicit integral representation along a path of scaled population me
    
[^39]: 缓和MMD及基于经验缓和MMD的双样本检验的极小极大最优性

    Minimax Optimality of the Moderated MMD and Empirical Moderated MMD Based Two-Sample Test

    [https://arxiv.org/abs/2612.09468](https://arxiv.org/abs/2612.09468)

    本文通过引入“最大边际自由度”这一刻画再生核希尔伯特空间复杂度的新量，证明了基于缓和MMD及其经验版本的双样本检验在适当条件下具有极小极大最优性。

    

    本文研究了基于缓和MMD（Moderated MMD）的双样本检验。我们引入了一个称为“最大边际自由度”的重要量。与有效自由度的思想类似，最大边际自由度也能够刻画再生核希尔伯特空间的复杂度。在本工作中，它在以下两个方面发挥着重要作用：首先，它控制基于缓和MMD的检验统计量的方差，从而决定了能否达到极小极大最优性；其次，它决定了需要多少样本才能使经验缓和核充分接近缓和核。我们证明，在对最大边际自由度施加适当假设的条件下，基于缓和MMD的双样本检验是极小极大最优的，并且给出了经验缓和核规模的一个条件，使得相应的检验同样是极小极大最优的。（摘要原文在此处截断）

    arXiv:2612.09468v1 Announce Type: cross  Abstract: In this paper, we consider the moderated MMD-based two-sample test. An important quantity called maximal marginal degrees of freedom is introduced. Similar in spirit to the effective degrees of freedom, the maximal marginal degrees of freedom can also represent the complexity of the reproducing kernel Hilbert space. In this work, it plays an important role in the following two aspects. First, it controls the variance of the moderated MMD-based test statistic and therefore determines whether the minimax optimality can be attained. Second, it determines how many samples are required to make the empirical moderated kernel sufficiently close to the moderated kernel. We show that under proper assumption of the maximal marginal degrees of freedom, the moderated MMD-based two-sample test is minimax optimal, and present a condition on the size of the empirical moderated kernel so that the associated test is minimax optimal as well. Adaptive te
    
[^40]: 基于局部扰动的非参数最小二乘估计量的上确界范数收敛速率

    Sup-norm convergence rates of nonparametric least squares estimators via local perturbations

    [https://arxiv.org/abs/2612.09358](https://arxiv.org/abs/2612.09358)

    本文通过局部扰动分析提出了一个统一的收敛理论，为缺乏封闭形式解的非参数最小二乘估计量（如神经网络类）建立了上确界范数收敛速率，回应了协变量偏移和对抗攻击下鲁棒性分析的需求。

    

    最小二乘估计量（LSE）及其正则化版本在统计学和机器学习中有着悠久的历史。LSE的L2收敛理论已经发展得相当完善。近年来，在统计学和机器学习的若干安全关键应用领域中，人们迫切需要在常规L2损失之外评估LSE的性能。特别是，上确界范数收敛近来重新受到关注，因为已有研究表明它与协变量偏移和对抗攻击下的鲁棒性密切相关。然而，现有的上确界范数收敛结果主要集中于几种需要显式表达式的特定LSE。驱动LSE上确界范数收敛的共同机制是什么，尤其是在神经网络类等非参数设置中（此时LSE通常不具有封闭形式），目前仍不得而知。在本文中，我们为非参数（最小二乘估计量）建立了一个统一的收敛理论……（原文摘要至此被截断）

    arXiv:2612.09358v1 Announce Type: cross  Abstract: The least squares estimator (LSE) and its regularized version have a long history in statistics and machine learning. The $L_2$ convergence theory of LSEs has been well developed. Recently, in several safety-critical application areas of statistics and machine learning, there has been an urgent need to assess the performance of LSEs beyond the usual $L_2$ loss. In particular, sup-norm convergence has recently seen a resurgence of interest, as it has been shown to be closely related to robustness under covariate shift and adversarial attacks. However, existing sup-norm convergence results mainly focus on several specific LSEs for which an explicit expression is required. It remains unknown what common mechanism drives the sup-norm convergence of LSEs, especially in nonparametric settings such as neural network classes, where the LSEs typically do not have a closed form.   In this paper, we develop a unified convergence theory for nonpar
    
[^41]: 具有稠密-稀疏相变的函数型数据极小化极大最优Transformer分类

    Minimax-Optimal Transformer Classification for Functional Data with a Dense-Sparse Phase Transition

    [https://arxiv.org/abs/2612.09337](https://arxiv.org/abs/2612.09337)

    该论文首次为基于Transformer的函数型数据分类器建立了严格的统计理论框架，证明了其在不依赖降维的情况下可达到极小化极大最优的分类风险率，并揭示了采样频率相对于样本量存在一个决定稠密与稀疏收敛率之间相变的临界阈值。

    

    尽管Transformer模型在自然语言处理中取得了显著的实证成功，但其在函数型数据分类方面的理论基础在很大程度上仍未被探索。本文通过为基于Transformer的函数型分类器建立一个严格的统计框架，迈出了弥合这一差距的第一步。我们证明了一种在潜在表示中具有扩展注意力窗口的Transformer架构，在不依赖传统降维方法的情况下，在无穷维函数分类中可达到极小化极大最优的过剩风险率（在对数因子意义下）。我们的分析进一步揭示了一种从稠密到稀疏的相变现象：当采样频率相对于样本量超过一个临界阈值时，所提出的分类器能够达到最优的稠密观测率；否则，我们精确刻画了稀疏采样下收敛速度的退化。大量的模拟实验（摘要在此处被截断）

    arXiv:2612.09337v1 Announce Type: cross  Abstract: Despite the remarkable empirical success of transformer models in natural language processing, their theoretical foundations for functional data classification remain largely unexplored. This paper takes a first step toward closing this gap by developing a rigorous statistical framework for transformer-based functional classifiers. We show that a transformer architecture with an expanding attention window in the latent representation attains minimax-optimal excess-risk rates up to logarithmic factors in infinite-dimensional functional classification, without relying on conventional dimension-reduction procedures. Our analysis further reveals a dense-to-sparse phase transition: when the sampling frequency exceeds a critical threshold relative to the sample size, the proposed classifier achieves the optimal dense-observation rate. Otherwise, we precisely characterize the degradation in convergence under sparse sampling. Extensive simulat
    
[^42]: TriBet：用于在线机器生成文本检测的相对E值方法

    TriBet: Relative E-values for Online Machine-generated Text Detection

    [https://arxiv.org/abs/2612.09335](https://arxiv.org/abs/2612.09335)

    提出三样本投注框架TriBet，通过同时对照人类与机器参考进行相对E值检验，解决了两样本E值方法在跨域和代理模型过时场景下假阳性率失控与检验功效骤降的在线校准难题。

    

    为了对完全由人类撰写的文本流不会被错误判定为机器生成文本（MGT）提供形式化保证，在线投注框架（E值）已被成功应用于多种现有检测器。然而，当前的两样本E值方法在两个真实应用场景中会失效：当（1）参考域与测试域相似但不完全相同（即跨域场景），或（2）检测器的代理模型相比现代源模型已经过时时，假阳性率（FPR）往往失控，检验功效也急剧下降。我们将根本原因归结为一个在线校准困境：两样本优化与投注依赖于一个零假设校准偏移量，而在分布偏移下，该偏移量无法从无标签的测试流中被识别出来。我们通过三样本投注框架（TriBet）解决了这一问题，该框架将在线MGT检测构建为同时对照人类参考和机器参考的相对检验，并使用一个……

    arXiv:2612.09335v1 Announce Type: cross  Abstract: To ensure a formal guarantee that fully human-written text streams are not falsely accused as machine-generated text (MGT), the online betting framework (e-values) has been successfully applied on various existing detectors. However, current two-sample e-value methods fail in two real-world application scenarios: the false positive rate (FPR) is often out of control and the test power drops drastically when (1) the reference domain is similar but not exactly same as test domain (cross-domain), or (2) proxy model of detector is outdated compared to the modern source model. We identify the root cause as an online calibration dilemma: two-sample optimization and betting relies on a null-calibrating offset that is unidentifiable from unlabeled test streams under shift. We resolve this with a triple-sample betting framework (TriBet) that conduct online MGT detection as relative testing against both human and machine references using a witne
    
[^43]: 浅层Kolmogorov-Arnold网络的全局可辨识性

    Global Identifiability of Shallow Kolmogorov-Arnold Networks

    [https://arxiv.org/abs/2612.09318](https://arxiv.org/abs/2612.09318)

    该论文证明了单隐层Kolmogorov-Arnold网络的全局可辨识性定理：在秩条件与非低次多项式外层函数的假设下，同一函数的任何解析单隐层表示在节点置换、仿射坐标变换和加性常数的意义下唯一，且隐藏节点数恰好为 $m$。

    

    我们为标量输出、实解析的单隐层Kolmogorov-Arnold网络证明了一个全局可辨识性定理。假设一个具有 $m\ge 2$ 个隐藏节点和 $n\ge 2m+2$ 个输入的表示在三个不相交的输入块上满足秩条件，且没有任何外层函数是次数不超过二的多项式，那么在同一输入盒上表示同一函数、且隐藏节点数不超过 $m$ 的任何解析单隐层表示必然恰好具有 $m$ 个节点。这两种表示在隐藏节点置换、隐藏坐标的仿射变换以及补偿性加性常数（的意义下）相一致。外层函数在可达的隐藏范围内被唯一识别。混合三阶导数通过张量分解识别隐藏节点的轮廓；混合二阶导数协调各输入块之间的缩放。具有仿射和二次外层函数的例子表明，在假设条件之外会存在额外的对称性。主要定理（摘要在此处截断）……

    arXiv:2612.09318v1 Announce Type: new  Abstract: We prove a global identifiability theorem for scalar-output, real-analytic Kolmogorov-Arnold networks with one hidden layer. Suppose a representation with $m\ge 2$ hidden nodes and $n\ge 2m+2$ inputs satisfies a rank condition on three disjoint input blocks, and no outer function is a polynomial of degree at most two. Any analytic one-hidden-layer representation of the same function on the same input box with at most $m$ hidden nodes then has exactly $m$ nodes. The two representations agree up to hidden-node permutations, affine changes of hidden coordinates, and compensating additive constants. The outer functions are identified on the attained hidden ranges. Mixed third derivatives identify the hidden-node profiles through a tensor decomposition; mixed second derivatives reconcile the scalings across the input blocks. Examples with affine and quadratic outer functions exhibit additional symmetries outside the hypotheses. The main theor
    
[^44]: 基于薛定谔桥匹配的Sinkhorn分布鲁棒优化

    Sinkhorn Distributionally Robust Optimization via Schr\"odinger bridge matching

    [https://arxiv.org/abs/2612.09308](https://arxiv.org/abs/2612.09308)

    本文提出用薛定谔桥匹配求解Sinkhorn分布鲁棒优化，通过单次无模拟的桥状态总体回归即可同时恢复最优漂移、最优耦合和最不利分布，完全无需传输计划、Sinkhorn迭代或迭代马尔可夫拟合。

    

    熵正则化的Wasserstein分布鲁棒优化（DRO），也称为Sinkhorn DRO，其目标是在参考分布的传输邻域内的分布上最小化最坏情况下的期望损失。我们提出使用薛定谔桥匹配来学习一个扩散过程的漂移，该扩散过程用于从最不利分布（LFD）生成样本。对于固定的损失函数和二次型传输代价，最不利分布是薛定谔桥的终端边缘分布。由于终端边缘分布是自由的，最优耦合具有显式的条件端点密度，且其布朗桥提升已经是马尔可夫的。因此，只需对从该提升中采样的桥状态进行一次总体回归，即可同时恢复最优漂移、最优耦合和最坏情况的边缘分布。该回归是无模拟的，且不需要传输计划、Sinkhorn迭代或迭代马尔可夫拟合。精确的时间-温度重缩放表示……

    arXiv:2612.09308v1 Announce Type: cross  Abstract: Entropy-regularized Wasserstein distributionally robust optimization (DRO), also known as Sinkhorn DRO, minimizes the worst-case expected loss over distributions in a transport neighborhood of a reference law. We propose to use Schr\"odinger bridge matching to learn the drift of a diffusion that generates samples from the least favorable distribution (LFD). For a fixed loss and quadratic transport cost, the LFD is the terminal marginal of a Schr\"odinger bridge. Because the terminal marginal is free, the optimal coupling has an explicit conditional endpoint density, and its Brownian-bridge lift is already Markov. As a result, a single population regression on bridge states sampled from this lift recovers the optimal drift, the optimal coupling, and the worst-case marginal. This regression is simulation-free and requires no transport plan, Sinkhorn iterations, or iterative Markovian fitting. An exact time-temperature rescaling represent
    
[^45]: 矩阵变量t分布的协方差极大似然估计：跨样本情形的统一处理

    Covariance Maximum Likelihood Estimation for Matrix-Variate $t$-Distributions: A Unified Treatment Across Sample Regimes

    [https://arxiv.org/abs/2612.09275](https://arxiv.org/abs/2612.09275)

    本文提出了一个统一的样本条件，证明了对任意维数 n 和 p，矩阵变量t分布的协方差极大似然估计量均存在且唯一，并在此基础上建立了其强一致性与渐近正态性，统一并推广了此前已知的特殊情形结果。

    

    矩阵变量中心化t分布是定义在实数 p×n 矩阵上的重尾椭圆模型，被广泛用于描述非高斯多通道信号。通过极大似然方法估计其协方差矩阵等价于求解一个不动点方程，而该方程解的存在性与唯一性此前仅在多元向量情形（n=1）以及 n≥p 的情形下被证明。本短文填补了这一空白。我们引入了一个单一的样本条件，它推广了此前在这两种情形中所使用的条件，并证明在该条件下，对任意整数 n 和 p，协方差极大似然估计量均存在且唯一。我们进一步在该一般情形下证明了该估计量的强一致性与渐近正态性，作为特例恢复了此前已知的 n=1 和 n≥p 情形的渐近结果。数值实验说明了其统计性质。

    arXiv:2612.09275v1 Announce Type: cross  Abstract: The matrix-variate centered $t$-distribution is a heavy-tailed elliptical model over real $p\times n$ matrices, widely used to describe non-Gaussian multichannel signals. Estimating its covariance matrix by maximum likelihood amounts to solving a fixed-point equation, and the existence and uniqueness of its solution have so far been established only in the multivariate vector case ($n=1$) and in the regime $n\geq p$. This letter closes the remaining gap. We introduce a single sample condition that generalizes the conditions previously used in these two regimes, and we prove that, under it, the covariance maximum likelihood estimator exists and is unique for arbitrary integers $n$ and $p$. We further establish that the estimator is strongly consistent and asymptotically normal in this general setting, recovering as special cases the asymptotic results previously known for $n=1$ and $n\geq p$. Numerical experiments illustrate its statist
    
[^46]: 当几何不够用时：费希尔度量高斯逼近的表达能力极限

    When Geometry Is Not Enough: Expressivity Limits of Fisher-Metric Gaussian Approximations

    [https://arxiv.org/abs/2612.09160](https://arxiv.org/abs/2612.09160)

    本文证明即使在正则化费希尔度量下自由选择测地线起点和高斯的均值与协方差，黎曼拉普拉斯近似在斜率分布上仍存在无法消除的正 Wasserstein 间隙，从而揭示了此类基于几何的高斯逼近的表达能力极限。

    

    黎曼拉普拉斯近似能够沿着后验脊线行进，却可能对其不同部分赋予错误的概率。我们探究在给定的正则化费希尔度量下，能否通过自由选择测地线的起点以及切空间高斯分布的均值和协方差来消除这种不匹配。对于非平凡的标量参数化和一个弯曲的多变量模型，我们证明了当观测响应为零且正则化与先验匹配时，斜率分布中存在正的 Wasserstein 间隙。当观测噪声和观测输入处的误差趋于消失时，这些间隙给出了锐利的预测下界。弯曲模型的间隙在所有远离零的精度上一致成立，即使起点趋于无穷远也是如此；对于标量抛物线模型，我们证明了一个介于 0.02660 与 0.02664 之间的极限斜率间隙。在管状几何保持固定的情况下，共面积加权考虑了横向似然体积并消除了极限误……（原文摘要在此处截断）

    arXiv:2612.09160v1 Announce Type: cross  Abstract: Riemannian Laplace approximations can follow a posterior ridge while assigning incorrect probabilities to different parts of it. We ask whether this mismatch can be removed by freely choosing the geodesics' starting point and the tangent Gaussian's mean and covariance under a prescribed regularized Fisher metric. For nontrivial scalar parameterizations and a curved multivariate model, we prove positive Wasserstein gaps in the slope distribution when the observed response is zero and regularization matches the prior. These gaps give sharp predictive lower bounds as observation noise and error at the observed input vanish. The curved gap is uniform over precisions bounded away from zero, even for starting points escaping to infinity; for the scalar parabola, we certify a limiting slope gap between $0.02660$ and $0.02664$. With tube geometry held fixed, coarea weighting accounts for transverse likelihood volume and removes the limiting er
    
[^47]: 基于类型化的树集成可验证性

    Verifiability by Typing for Tree Ensembles

    [https://arxiv.org/abs/2612.09148](https://arxiv.org/abs/2612.09148)

    该论文提出了一种基于类型系统的语义方法，通过证明针对良类型树集成的攻击可分解为对单棵树的攻击并可反向组合，实现了超越以往语法限制的高效鲁棒性验证。

    

    树集成的鲁棒性验证在计算上是困难的，这限制了精确验证技术的可扩展性。近期的研究通过在训练阶段施加限制以产生便于高效验证的模型来解决这一问题，但其所依赖的语法条件可能存在不必要的限制性。我们提出了一种基于树集成类型系统的语义方法来实现高效的鲁棒性验证。类型同时追踪单棵树所测试的阈值以及到达这些测试时所满足的路径条件，使得能够对违反先前语法限制的集成模型进行认证，同时仍可进行高效的鲁棒性验证。我们证明了一个类型安全定理，表明针对良类型集成的攻击可以分解为针对单棵树的攻击，反之也可以由这些攻击组合而成。这使得原本为大规模分布集成设计的高效验证算法得以复用……

    arXiv:2612.09148v1 Announce Type: new  Abstract: Robustness verification of tree ensembles is computationally hard, limiting the scalability of exact verification techniques. Recent research addresses this issue by restricting training to produce models that admit efficient verification, but relies on syntactic conditions that may be unnecessarily restrictive. We propose a semantic approach to efficient robustness verification based on a type system for tree ensembles. Types track both the thresholds tested by individual trees and the path conditions under which they are reached, enabling the certification of ensembles that violate previous syntactic restrictions, while still admitting efficient robustness verification. We prove a type safety theorem showing that attacks against well-typed ensembles can be decomposed into attacks against individual trees, and conversely composed from them. This enables the reuse of efficient verification algorithms originally designed for large-spread 
    
[^48]: 跨多个分位数的极小化极大最优分位数秩得分检验

    Minimax-Optimal Quantile Rank-Score Test Across Multiple Quantiles

    [https://arxiv.org/abs/2612.09067](https://arxiv.org/abs/2612.09067)

    该论文提出了极小化极大最优的分位数秩得分检验方法，通过在局部备择假设工作族上最小化最坏情况下的渐近功效损失，在常见位移与尾部对比之间取得平衡，从而实现对跨多个分位数遗传效应的稳健检验。

    

    arXiv:2612.09067v1 公告类型：交叉  摘要：大型生物样本库使得在整个表型分布上研究遗传效应成为可能，包括那些在均值处微弱或不存在的关联。然而，当效应模式未知时，跨分位数合并证据需要在常见位移的敏感性与尾部对比之间取得平衡。我们提出了极小化极大最优分位数秩得分检验，通过在局部备择假设的工作族上最小化最坏情况下的渐近功效损失来实现这种平衡。该工作族涵盖不同的信号强度和效应同质性，每种备择假设的功效损失相对于具有最优加权平均功效的预言机检验来衡量。在总体正交性条件下，极小化极大问题可简化为单参数形式。工作族上的极小化极大功效损失随后由对应于常见位移和尾部对比的两种纯效应模式确定。平衡这两种情况可得到闭式的极小化极大……

    arXiv:2612.09067v1 Announce Type: cross  Abstract: Large biobanks enable studies of genetic effects across the phenotype distribution, including associations that are weak or absent at the mean. However, combining evidence across quantiles requires balancing sensitivity to common shifts and tail contrasts when the effect pattern is unknown. We propose the minimax-optimal quantile rank-score test, which achieves this balance by minimising worst-case asymptotic power loss over a working family of local alternatives. This family spans varying signal strength and effect homogeneity, with power loss for each alternative measured relative to an oracle test with optimal weighted-average power. Under a population orthogonality condition, the minimax problem reduces to a one-parameter formulation. The minimax power loss over the working family is then determined by the two pure effect patterns corresponding to a common shift and a tail contrast. Balancing these two cases yields a closed-form mi
    
[^49]: 有限协方差下未知尺度的精确均值估计

    Unknown-scale sharp mean estimation under finite covariance

    [https://arxiv.org/abs/2612.09049](https://arxiv.org/abs/2612.09049)

    该论文提出了在协方差有限且尺度未知情形下的均值估计器，在仅假设二阶矩有限的条件下达到了尖锐的高斯主导常数，其置信半径为 σ√(2L/N) 加上低阶余项。

    

    我们在 L→∞、d=o(L) 且 L=o(N) 的条件下，针对 R^d 中 N 个独立同分布、协方差有限且尺度未知的观测，获得了均值估计的尖锐高斯主导常数。记 σ²=‖Cov(X)‖_op（算子范数），L=log(1/δ)，R=L/d。在失败概率 δ 下，该估计器的置信半径为 σ√(2L/N)[1+O(log(2+R)/R+√(L/N)+L⁻¹)]，且对于足够大的 L、R 和 N/L，该结果在所有二阶矩有限的分布上一致成立。显式的样本量保障条件较大。确定性实现在有理数输入下运行时间为多项式比特级，在精确实数输入下仅需多项式数量的单位成本算术运算和比较。该估计器通过谱惩罚和质量容差来拟合硬修剪权重，轨迹补偿的高斯平均用于控制拟合权重。一个高斯分位数下界在 d≥4 时与维度余项的阶数相匹配。

    arXiv:2612.09049v1 Announce Type: cross  Abstract: We obtain the sharp Gaussian leading constant for mean estimation from $N$ iid observations in $\mathbb{R}^d$ with finite covariance and unknown scale as $L\to\infty$, $d=o(L)$ and $L=o(N)$. Write $\sigma^2=\|\operatorname{Cov}(X)\|_{\mathrm{op}}$, $L=\log(1/\delta)$, and $R=L/d$. The estimator has radius $\sigma\sqrt{2L/N}[1+O(\log(2+R)/R+\sqrt{L/N}+L^{-1})]$ at failure probability $\delta$, uniformly over finite-second-moment laws for sufficiently large $L$, $R$, and $N/L$. The explicit sample-size guards are large. Deterministic implementations take polynomial bit time on rational input and polynomially many unit-cost arithmetic operations and comparisons on exact-real input. The estimator fits hard-trimming weights with a spectral penalty and a mass tolerance. Trace-compensated Gaussian averaging controls the fitted weights. A Gaussian quantile lower bound matches the order of the dimension remainder for $d\ge4$.
    
[^50]: 当查询顺序改变基于舍入摘要的排序成本时

    When query order changes the cost of ranking from rounded summaries

    [https://arxiv.org/abs/2612.09019](https://arxiv.org/abs/2612.09019)

    研究表明查询顺序的改变能够在舍入校准下降低排序成本，自适应策略相比自主跳过策略最多节省0.245次验证，但在不同数据集和先验条件下节省幅度存在差异。

    

    arXiv:2612.09019v1 公告类型：交叉 摘要：在舍入校准条件下，改变查询顺序可以降低排序成本。采用逻辑跳过的自适应策略与预排序策略在多达五个查询响应配置上取得一致结果。在包含六个配置且每个掩码保留一个位置的情况下，当AUC为0.80时，相对于自主跳过策略，自适应策略节省了0.245次验证。在该上限以下同样存在严格的差距。最初的ICAR16分析并无定论。一项在校准之后、评估之前锁定的补充预测将稳健的节省幅度限定在0.05个问题以下。对416名保留测试者的重新优化得到了相等的成本。冻结混合模型的结果也一致，使用1.36054个问题并达到AUC 0.73617，而目标值为0.73691。在11个刺激码本中，在参考先验下自主跳过策略与自适应最优结果相匹配。在人口普查数据中，使用相同的评分规则和AUC 0.76792，八标签认证从128个学习块中的124个增加到了128个。

    arXiv:2612.09019v1 Announce Type: cross  Abstract: Changing query order can reduce ranking cost under rounded calibration. Adaptive and preordered policies with logical skips agree on up to five query response profiles. With six profiles and one reserved position per mask, adaptivity saves 0.245 verifications at AUC 0.80 against discretionary skipping. A strict gap also occurs below that ceiling. The original ICAR16 analysis was inconclusive. A supplementary prediction locked after calibration and before evaluation bounded the robust saving below 0.05 questions. Reoptimization on 416 held-out examinees gave equal costs. Frozen mixtures also agreed, using 1.36054 questions and attaining AUC 0.73617 against a target of 0.73691. Discretionary skips matched the adaptive optimum at the reference prior in 11 stimulus codebooks. In Census, eight-label certification increased from 124 to 128 of 128 learning blocks with the same scoring rule and AUC 0.76792.
    
[^51]: 去噪扩散概率模型中依赖内在维度的Wasserstein界

    Intrinsic-Dimension-Dependent Wasserstein Bounds for Denoising Diffusion Probabilistic Models

    [https://arxiv.org/abs/2612.08948](https://arxiv.org/abs/2612.08948)

    该论文针对DDPM提出了首个以数据内在维度 $k$（而非环境维度）表征的2-Wasserstein距离非渐近收敛界，在覆盖数和Lipschitz条件下，时间离散化误差以 $\sqrt{k\log k}$ 的形式依赖于内在维度。

    

    去噪扩散概率模型（DDPM）的许多收敛界依赖于环境维度（ambient dimension）。对于具有低内在维度的数据（例如Pope等人（2021）研究的图像数据集），这种依赖性可能使这些界过于悲观。Huang等人（2026）得到了DDPM的Kullback–Leibler散度界，其在至多对数因子的意义下具有最优的内在维度依赖性。我们证明了原始DDPM采样器的输出与早期停止时刻 $\delta$ 处的前向边缘分布之间2-Wasserstein距离的非渐近界。我们对有界数据支撑集施加了内在维度为 $k$ 的覆盖数条件，并对学习到的后验均值施加了Lipschitz条件。对于合适的时间网格和停止时间，时间离散化项至多为 $C\exp\left(\frac{R^2}{e^{2\delta}-1}\right)\kappa\sqrt{k\log k}$，其中 $C$ 为常数，$R$ 是支撑半径，$\kappa$ 控制得分估计误差（原文摘要在此处截断）。

    arXiv:2612.08948v1 Announce Type: cross  Abstract: Many convergence bounds for denoising diffusion probabilistic models (DDPMs) depend on the ambient dimension. This dependence can make the bounds pessimistic for data with low intrinsic dimension, such as the image datasets studied by Pope et al. (2021). Huang et al. (2026) obtained Kullback--Leibler bounds for DDPMs with optimal dependence on the intrinsic dimension up to logarithmic factors. We prove a nonasymptotic bound on the 2-Wasserstein distance between the output of the original DDPM sampler and the forward marginal at an early stopping time $\delta$. We impose a covering-number condition with intrinsic dimension $k$ on the bounded data support and a Lipschitz condition on the learned posterior mean. For suitable time grids and stopping times, the time-discretization term is at most $C\exp\left(\frac{R^2}{e^{2\delta}-1}\right)\kappa\sqrt{k\log k}$ for a constant $C$, where $R$ is the support radius and $\kappa$ controls the st
    
[^52]: 具有Frobenius范数和算子范数约束的深度神经网络的样本复杂度界

    A Sample Complexity Bound for Deep Neural Networks with Frobenius and Operator Norm Constraints

    [https://arxiv.org/abs/2612.08890](https://arxiv.org/abs/2612.08890)

    该论文提出了一个适用于具有Lipschitz激活函数和有界范数权重矩阵的深度神经网络的新型规模无关Rademacher复杂度界，其同时独立于网络宽度、随网络深度优雅缩放，并适用于一般的Lipschitz逐元素激活函数。

    

    我们为前馈神经网络类证明了一个新的与网络规模无关的Rademacher复杂度界（该界隐含样本复杂度界），其中网络的激活函数满足Lipschitz条件，且权重矩阵的算子范数和Frobenius范数均有界。在算子范数固定的情况下，该界对Frobenius范数的依赖以 $\sum_{j}(b_jb_{j+1})^2$ 的形式缩放，其中 $b_j$ 是第 $j$ 层矩阵的Frobenius范数上界。与现有的界不同，该界同时独立于网络宽度，其对Frobenius范数的依赖随网络深度优雅地缩放，并且适用于一般的Lipschitz逐元素激活函数。

    arXiv:2612.08890v1 Announce Type: new  Abstract: We prove a new size-independent Rademacher complexity bound (which implies sample complexity bounds) on the class of feedforward neural networks with Lipschitz activations, and weight matrices with bounded operator and Frobenius norms. For fixed operator norms, its dependence on the Frobenius norms scales as $\sum_{j}(b_jb_{j+1})^2$, where $b_j$ is a bound on the Frobenius norm of the matrix at layer $j$. Unlike existing bounds, it is simultaneously independent of the network width, has Frobenius-norm dependence that scales gracefully with the network depth, and applies to general Lipschitz coordinate-wise activations.
    
[^53]: 基于低阶矩的多项式时间截断学习的通用方法

    A General Approach to Polynomial-Time Truncated Learning via Low-Degree Moments

    [https://arxiv.org/abs/2612.08812](https://arxiv.org/abs/2612.08812)

    该论文引入了一种新的集合复杂度度量，通过低阶矩方法实现了比以往更广泛截断集合类别（如常数个半空间的任意函数）的多项式时间高斯截断分布参数估计，克服了以高斯表面积为度量时对精度参数的固有指数依赖。

    

    我们研究高维高斯分布的参数估计问题，其中样本来自被某个未知集合截断的高斯分布。除了非常简单的截断集合（半空间和轴对齐矩形）之外，目前已知的最优通用算法由 Lee、Mehrotra 和 Zampetidis（FOCS'24）提出，对于具有常数高斯表面积的集合，其运行时间为 $d^{\mathrm{poly}(1/\varepsilon)}$，其中 $d$ 是维度，$\varepsilon$ 是精度。Diakonikolas、Kane、Pittas 和 Zarifis（COLT'24）给出的下界表明，这种对误差参数的指数依赖性是以高斯表面积作为集合复杂度度量时固有的。我们引入了一种新的复杂度度量，使我们能够为比之前已知的大得多的截断集合类别给出多项式时间算法。特别地，我们证明，如果截断集合是常数个半空间的任意函数，

    arXiv:2612.08812v1 Announce Type: cross  Abstract: We study parameter estimation of a high-dimensional Gaussian given samples from the Gaussian truncated to some unknown set. Beyond very simple truncation sets (halfspaces and axis-aligned rectangles), the best known general algorithm to solve this problem due to Lee, Mehrotra and Zampetakis (FOCS'24) runs in time $d^{\mathrm{poly}(1/\varepsilon)}$ for sets with constant Gaussian surface area, where $d$ is the dimension and $\varepsilon$ is the accuracy. A lower bound due to Diakonikolas, Kane, Pittas and Zarifis (COLT'24) shows that this exponential dependence on the error parameter is inherent to the choice of Gaussian surface area as a complexity measure of the set.   We introduce a new complexity measure that allows us to give polynomial-time algorithms for a much broader class of truncation sets than what was previously known. In particular, we show that if the truncation set is any arbitrary function of constantly many halfspaces,
    
[^54]: 多模态开放集测试时自适应的概率框架

    A Probabilistic Framework for Multimodal Open-Set Test-Time Adaptation

    [https://arxiv.org/abs/2612.08759](https://arxiv.org/abs/2612.08759)

    提出PANDA框架，利用广义贝叶斯方法通过源后验近似作为锚点来约束多模态开放集测试时自适应，在无源条件下实现分布偏移适应与未知类别检测。

    

    多模态开放集测试时自适应需要在适应分布偏移的同时检测未知类别。我们提出了PANDA（概率多模态开放集测试时自适应），这是一种广义贝叶斯方法，通过源后验的近似来约束自适应过程。PANDA在源侧预热阶段估计对角拉普拉斯近似，并在源数据规模下保留其逐坐标精度。我们假设这些统计量与预训练模型一同提供，从而实现无源测试时自适应（TTA）。由此得到的源后验锚点补充了多模态自适应目标，并可扩展到其他测试时自适应方法。当源精度估计不可用时，各向同性变体仅使用预训练检查点即可实现带源锚点的自适应。在多模态动作识别任务上的实验表明，源后验尤其有用。

    arXiv:2612.08759v1 Announce Type: cross  Abstract: Multimodal open-set test-time adaptation must adapt to distribution shifts while detecting unknown classes. We propose PANDA (Probabilistic multimodAl opeN-set test-time aDaptAtion), a generalized-Bayes method that constrains adaptation through an approximation to the source posterior. PANDA estimates a diagonal Laplace approximation during a source-side warm-up phase and retains its coordinate-wise precision at the source-data scale. We assume that these statistics are available alongside the pretrained model, enabling source-free test-time adaptation (TTA). The resulting source-posterior anchor complements the multimodal adaptation objective and extends to other test-time adaptation methods. When source precision estimates are unavailable, an isotropic variant enables adaptation with a source anchor using only the pretrained checkpoint. Experiments on multimodal action recognition show that the source posterior is particularly useful
    
[^55]: 稀疏与稠密备择假设下的联邦核方法双样本检验

    Federated Kernel-Based Two-Sample Testing under Sparse and Dense Alternatives

    [https://arxiv.org/abs/2612.08745](https://arxiv.org/abs/2612.08745)

    该论文首次将联邦设定下的双样本检验问题基于核均值嵌入与最大均值差异（MMD）进行形式化，推导出刻画数据孤岛数量、稀疏程度和各孤岛样本量联合影响的非渐近极小极大检验速率，并提出了一种无需共享原始数据、在对数因子内达到该速率的自适应检验方法。

    

    在本文中，我们研究了联邦设定下的双样本检验问题，其中每个数据孤岛 $v \in \{1,\dots,N\}$ 都可以获取来自一对概率测度 $P_v,Q_v$ 的观测数据。检验目标是全局原假设（即在每个孤岛处均有 $P_v=Q_v$），备择假设为这些概率测度在其中一至 $k$ 个孤岛处存在差异。作为第一个贡献，我们基于核均值嵌入和最大均值差异（MMD）对该检验问题进行了形式化。随后，我们推导出了非渐近的极小极大检验速率，用以量化数据孤岛数量 $N$、稀疏程度 $k$ 以及每个孤岛观测数量的联合影响。最后，我们提出了一种无需共享原始数据的自适应检验方法，该方法在对数因子的范围内达到了极小极大速率。

    arXiv:2612.08745v1 Announce Type: cross  Abstract: In this paper, we study a two-sample testing problem in a federated setting, where each silo $v \in \{1,\dots,N\}$ has access to observations coming from a pair of probability measures $P_v,Q_v$. The goal is to test the global null hypothesis $P_v=Q_v$ at every silo against the alternative under which they differ at one to $k$ of them. As a first contribution, we formalize this testing problem in terms of kernel mean embeddings and the maximum mean discrepancy (MMD). We then derive nonasymptotic minimax rates of testing that quantify the joint effects of the number of silos $N$, the sparsity level $k$, and the number of observations per silo. Finally, we propose an adaptive test that avoids raw-data sharing and achieves minimax rates up to logarithmic factors.
    
[^56]: 面向真实世界的模型汤：跨数据分区融合专家模型

    Model Soups for the Real World: Merging Specialists Across Data Partitions

    [https://arxiv.org/abs/2612.08664](https://arxiv.org/abs/2612.08664)

    本文针对真实世界中数据被隔离、目标数据与训练预算各异的场景，设计跨领域分布式数据任务，研究了将各分区微调的专家模型通过“模型汤”方式进行参数融合以构建定制化模型的有效性。

    

    在许多真实世界的应用中，基础模型会被微调以创建针对特定“分区”（例如某个地区、位置或站点）定制的模型。然而，这些专家模型很少能泛化到其他分区。使用来自不同分区的数据进行训练可能会有所帮助，但由于隐私、安全或所有权限制，数据通常是被隔离存储的。因此，寻求自己专属专家模型的用户可能只能获取其他专家模型，以及数量不定的目标数据和训练预算。在类似的多任务学习设置中，模型汤（model soups）——即多个微调模型在参数空间中的组合——已被证明是成功的，但现有的评估并未考虑真实世界应用所面临的约束条件。为此，我们设计了跨不同领域的分布式数据任务，并研究了在允许不同数量的数据和训练预算的情况下，模型汤的有效性。以最少的目标数据……（原文摘要在此处被截断）

    arXiv:2612.08664v1 Announce Type: new  Abstract: For many real-world applications, foundation models are finetuned to create models that are tailored to a particular ``partition'' (\eg a region, location, or site). However, these specialists rarely generalize to other partitions. Training on data from different partitions can help, but data is often siloed due to privacy, security or ownership restrictions. Therefore, users seeking their own specialist models may only have access to other specialists, along with varying amounts of target data and training budgets. In analogous multi-task learning settings, model soups -- parameter space combinations of multiple finetuned models -- have proven successful, but existing evaluations do not consider the constraints that real-world applications pose. To this end, we design distributed-data tasks across different domains and study the usefulness of model soups when allowing for different amounts of data and training budgets. With minimal targ
    
[^57]: 高维高斯混合模型中的潜变量恢复：稀疏性与可分性

    Latent Recovery in High-Dimensional Gaussian Mixtures: Sparsity and Separation

    [https://arxiv.org/abs/2612.08610](https://arxiv.org/abs/2612.08610)

    该论文首次系统建立了过参数化设定下 $\ell_1$ 稀疏惩罚高斯混合模型的潜变量恢复理论，证明该惩罚可将估计混合密度与潜在混合测度的统计代价从环境维度降至稀疏水平（仅差对数因子）。

    

    具有稀疏分量均值的高斯混合模型为高维数据提供了一个简约的模型，其中只有一小部分坐标能够区分各个分量，而无关变量可能会掩盖潜在的混合结构。尽管 $\ell_1$ 惩罚似然被广泛用于稀疏估计，但其潜变量恢复的统计性质尚未得到系统建立。这一空白在实践中尤为重要，因为真实的分量数 $k_*$ 是未知的，而拟合模型允许最多 $k$ 个分量（$k>k_*$）。在本文中，我们通过证明在这种过参数化设定下，对均值的逐分量 $\ell_1$ 惩罚能够将估计混合密度和潜在混合测度的统计代价从环境维度降低到稀疏水平（仅相差对数因子），从而解决了这一问题。具体而言，我们的分析展示了该惩罚如何……

    arXiv:2612.08610v1 Announce Type: cross  Abstract: Gaussian mixtures with sparse component means provide a parsimonious model for high-dimensional data, where only a small subset of coordinates distinguishes the components and irrelevant variables can obscure the underlying mixture structure. Although $\ell_1$-penalized likelihood is widely used for sparse estimation, its statistical properties of latent recovery have not been systematically established. This gap is particularly relevant in practice, where the true number of components $k_*$ is unknown and the fitted model allows up to $k$ components, with $k>k_*$. In this paper, we resolve this problem by showing that, under such an over-specified setting, a componentwise $\ell_1$ penalty on the means reduces the statistical cost of estimating both the mixture density and the latent mixing measure from the ambient dimension to the sparsity level, up to logarithmic factors. Specifically, our analysis demonstrates how the penalty inhere
    
[^58]: 深度ReLU二分类器的热带边界复杂度

    Tropical Boundary Complexity of Deep ReLU Binary Classifiers

    [https://arxiv.org/abs/2612.08594](https://arxiv.org/abs/2612.08594)

    该论文推导了控制深度ReLU二分类器决策边界的zonotope生成矩阵Frobenius范数平方的深度递推公式，证明其期望在有限宽度下具有闭式解且在单个网络中集中，从而可借助Rice公式估计输入球面大圆穿越决策边界的频率。

    

    我们针对控制随机高斯深度ReLU二分类器决策边界的zonotope（超多面体）生成矩阵的Frobenius范数平方分布，推导出一个随深度变化的递推关系。对于深度为 $L$ 的网络，令 $\Gamma_L=\mathbb{E}[Z_L]$ 表示平方范数 $Z_L$ 在网络参数分布上的期望。我们证明：对于各层权重方差 $(\sigma_l^2)_{l=1}^{L}$，有 $\Gamma_L = 8(1+1/\pi)\prod_{l=1}^{L} \sigma_l^2/2$，该公式在有限宽度下成立，且对任意偏置方差均适用。我们对 $\mathrm{Var}(Z_L)$ 的计算表明，当隐藏层宽度相对于深度足够大时，单个网络的 $Z_L$ 会集中在 $\Gamma_L$ 附近。借助Rice公式，$\Gamma_L$ 与网络输出的方差可以给出输入球面上大圆穿越决策边界频率的估计。该估计逼近精确穿越率，其相对差距为……之和的量级（原文摘要在此处截断）。

    arXiv:2612.08594v1 Announce Type: new  Abstract: We derive a recursion in depth for the distribution of the squared Frobenius norm of the zonotope generator matrices that govern the decision boundary of a random Gaussian deep ReLU binary classifier. For a network of depth $L$, let $\Gamma_L=\mathbb{E}[Z_L]$ be the expectation of the squared norm $Z_L$ over the distribution of the network parameters. We show that for weight variances $(\sigma_l^2)_{l=1}^{L}$, $\Gamma_L = 8(1+1/\pi)\prod_{l=1}^{L} \sigma_l^2/2$, which holds at finite width and for any bias variance. Our computation of $\mathrm{Var}(Z_L)$ shows that $Z_L$ of a single network concentrates around $\Gamma_L$ when the hidden widths are large compared with the depth. Via Rice's formula, $\Gamma_L$ and the variance of the network output give an estimate of how often a great circle on the input sphere crosses the decision boundary. The estimate approaches the exact crossing rate, with a relative gap of the order of the sum of th
    
[^59]: 单指数模型中结合变量选择的最优子抽样方法

    Optimal subsampling with variable selection for single-index models

    [https://arxiv.org/abs/2612.08552](https://arxiv.org/abs/2612.08552)

    本文提出了一种结合变量选择技术的单指数模型最优子抽样方法，在降低计算负担、有效处理高维非线性数据的同时保持估计精度。

    

    在大数据时代，海量数据集的快速激增极大地推动了生成式人工智能的发展。然而，训练大规模模型需要巨大的计算成本和资源消耗。因此，如何在保持模型精度的同时降低计算负担已成为一个关键的研究课题。最优子抽样提供了一种有前景的解决方案，它基于从模型中推导出的统计准则来选择信息量最大的数据子集，从而在不牺牲估计精度的前提下降低训练数据量和计算需求。此外，随着数据量的增长和应用场景的日益复杂，高维和非线性关系频繁出现。为了有效处理此类数据，本文提出了一种建立在单指数模型基础上并结合变量选择技术的最优子抽样方法。我们建立了严格的（摘要在此处截断）

    arXiv:2612.08552v1 Announce Type: cross  Abstract: In the era of big data, the rapid proliferation of massive datasets has significantly propelled the advancement of generative artificial intelligence. However, training large-scale models entails substantial computational costs and resource consumption. Thus, reducing the computational burden while maintaining model accuracy has emerged as a critical research topic. Optimal subsampling provides a promising solution by selecting the most informative data subsets based on statistical criteria derived from the model, thereby lowering the training data volume and computational demand without compromising estimation precision. Moreover, as data volume grows and application scenarios become more complex, high-dimensional and nonlinear relationships frequently arise. To effectively handle such data, this paper proposes an optimal subsampling method built upon a single-index model combined with variable selection techniques. We establish rigor
    
[^60]: 面向渐近精确免训练条件生成的矩保持分数平滑序贯退火

    Moment-Preserving Score-Smoothed Sequential Tempering for Asymptotically Exact Training-Free Conditional Generation

    [https://arxiv.org/abs/2612.08542](https://arxiv.org/abs/2612.08542)

    提出MP-SST——一种免训练采样器，通过序贯退火在有限步内将训练点高斯混合重加权为矩保持的分数平滑显式密度，并支持重放单次运行为多个独立样本及分类器或文本提示条件化，实现渐近精确的免训练条件生成。

    

    扩散模型的训练成本高昂，并且在有限训练集上，使用其目标函数精确极小值点进行采样只能重现训练点本身。扩散模型的泛化能力部分归因于对经验分数的平滑处理。在固定噪声水平下显式执行这种平滑，可以将概率沿数据流形扩散，而通过指数倾斜恢复均值和协方差，则能得到一个无需训练即可泛化的显式密度。现有的朗之万采样器只有在无限长的运行之后才是精确的，且无法对后验分布进行采样。我们提出了矩保持分数平滑序贯退火（MP-SST），这是一种免训练的采样器，能够在有限步数内将粒子从训练点的高斯混合分布重加权至该显式密度。通过一种最大耦合选择机制，可以将一次记录的运行重放为任意数量的独立样本，而基于分类器或文本提示的条件化则继续（摘要在此处被截断）。

    arXiv:2612.08542v1 Announce Type: cross  Abstract: Diffusion models are costly to train, and on a finite training set, sampling with the exact minimiser of their objective only reproduces the training points. Their ability to generalise is partly attributed to a smoothing of this empirical score. Performed explicitly at a fixed noise level, the smoothing spreads probability along the data manifold, and an exponential tilt that restores the mean and covariance yields an explicit density that generalises without training. Existing Langevin samplers for it are exact only after infinitely long runs and do not sample posteriors. We introduce Moment-Preserving Score-Smoothed Sequential Tempering (MP-SST), a training-free sampler that reweights particles from the Gaussian mixture of the training points to this density in finitely many steps. A maximal-coupling selection replays one recorded run into any number of independent samples, and conditioning on a classifier or a text prompt continues
    
[^61]: 跨交通任务的多模态证据信息密度

    Information density of multimodal evidence across transportation tasks

    [https://arxiv.org/abs/2612.08499](https://arxiv.org/abs/2612.08499)

    论文提出以判别增益与证据编码长度之比定义的“模型相对有效信息密度”来衡量多模态证据质量，发现密度差异主要源于表示成本而非信息增益，该指标可刻画性能上界、区分证据使用模式，并引导注意力提升交通任务表现。

    

    更多的感觉证据并不一定能改善多模态系统的决策。因此，衡量证据质量必须权衡证据所能带来的改变与其表示成本。本文将这一区别形式化为“模型相对有效信息密度”，即判别增益与证据编码长度之比。在涵盖13个交通任务、五种模态和三个开源权重模型的实验中，密度差异主要源于表示成本，而非信息增益。密度并不能预测单个输出；相反，它标记了可达性能的上包络线，由任务间差异驱动，并在不同遮挡比例下保持强秩相关性。密度图区分了四种证据使用模式，解释了为什么相似的输入会产生不同的结果。此外，区域级密度还能引导交叉注意力关注证据高效的区域，在图像分类任务上带来显著提升。

    arXiv:2612.08499v1 Announce Type: new  Abstract: More sensory evidence does not necessarily improve the decisions of multimodal systems. Measuring evidence quality must therefore weigh what evidence changes against what it costs to represent. Here we formalize this distinction as model-relative effective information density, the ratio of discriminative gain to evidence code length. Across 13 transportation tasks, five modalities and three open-weight models, density differences arose primarily from representation cost, not information gain. Density did not predict individual outputs; instead, it marked an upper envelope of attainable performance, driven by between-task variation, and remained strongly rank-correlated across occlusion ratios. The density map distinguished four regimes of evidence use, explaining why similar inputs yield different outcomes. Region-level density also guided cross-attention towards evidence-efficient regions, yielding significant improvements in image-clas
    
[^62]: 分布式均值估计中本地停止的代价

    The Price of Local Stopping in Distributed Mean Estimation

    [https://arxiv.org/abs/2612.08471](https://arxiv.org/abs/2612.08471)

    该论文证明了在无反馈的分布式均值估计中，本地停止策略必然付出由所有权划分熵决定的样本代价（对同等规模工作者数量呈对数依赖），而仅需一次通过/失败比特的交换即可消除该代价并达到完全协调的样本复杂度。

    

    LLM评估使用重复试验来比较检查点、检测性能回退，并衡量跨任务和数据切片的可靠性。我们研究反馈如何改变有界均值的同时固定宽度置信区间的样本成本。工作者估计固定的均值集合，在没有反馈的情况下，仅依据本地观测结果决定停止。对于所有在有界分布上均有效的此类程序，我们证明了由所有权划分的熵所决定的逐点样本下界。该下界在共享随机性、自适应采样以及对所有记录进行无限制联合分析的情形下依然成立。在未知窄支撑集上，该下界产生对同等规模工作者数量的对数依赖。仅需一次交换通过/失败比特及其合取，即可消除所有权成本，并达到完全协调（集中式协调）的样本复杂度。我们还刻画了该结果对边际方差以及具备反馈资格的固定工作者集合的依赖关系。对于混合工作负载……（原文摘要截断）

    arXiv:2612.08471v1 Announce Type: new  Abstract: LLM evaluations use repeated trials to compare checkpoints, check regressions, and measure reliability across tasks and slices. We study how feedback changes the sample cost of simultaneous fixed-width intervals for bounded means. Workers estimate fixed sets of means and, without feedback, stop using only local observations. For every such procedure valid over all bounded laws, we prove a pointwise sample lower bound determined by the entropy of the ownership partition. The bound holds with shared randomness, adaptive sampling, and unrestricted joint analysis of all records. On unknown narrow supports, this yields a logarithmic dependence on the number of equally sized workers. One exchange of pass/fail bits and their conjunction removes the ownership cost and attains the fully coordinated sample complexity. We characterize the dependence on marginal variance and on the fixed set of workers eligible for feedback. For mixed workloads, a p
    
[^63]: 平衡权重何时有助于CATE估计？

    When Do Balancing Weights Help CATE Estimation?

    [https://arxiv.org/abs/2612.08393](https://arxiv.org/abs/2612.08393)

    本文在RD-learner框架下揭示了平衡权重对CATE估计的价值机制：它能消除与局部加权处理不平衡和主效应误差乘积成正比的偏差分量，并同时决定拟合处理效应函数时各协变量区域的重视程度。

    

    平衡权重在观察性研究中被广泛用于估计平均处理效应，但其对条件平均处理效应（CATE）估计在结果调整之外的价值仍不明确。我们在RD-learner框架内比较不同权重的作用，该框架从带符号的结果残差中估计CATE。每次比较都保持主效应预测和处理效应回归程序固定不变。我们的总体分析识别出一个偏差分量，其大小与局部加权处理不平衡乘以主效应误差成正比。在局部平衡或主效应正确的情况下，该分量会消失。权重还决定了在拟合处理效应函数时哪些协变量区域受到更多重视。我们在改变处理重叠程度的模拟实验以及半合成基准（包括IHDP和选定的ACIC 2016设置）中评估了这些机制。在一个处理跟随预后且重叠有限的设定中，

    arXiv:2612.08393v1 Announce Type: cross  Abstract: Balancing weights are widely used to estimate average treatment effects in observational studies, but their value for conditional average treatment effect (CATE) estimation beyond outcome adjustment remains unclear. We compare weights within the RD-learner, which estimates CATE from signed outcome residuals. Each comparison holds the main-effect predictions and treatment-effect regression procedure fixed. Our population analysis identifies a bias component proportional to local weighted treatment imbalance times main-effect error. This component vanishes under local balance or a correct main effect. Weights also determine which covariate regions receive greater emphasis when fitting the treatment-effect function. We evaluate these mechanisms in simulations that vary treatment overlap and in semi-synthetic benchmarks, including IHDP and selected ACIC 2016 settings. In one setting where treatment follows prognosis under limited overlap, 
    
[^64]: 面向异构数据的PRISM Knockoff重要性度量

    PRISM Knockoff Importance Measures for Heterogeneous Data

    [https://arxiv.org/abs/2612.08374](https://arxiv.org/abs/2612.08374)

    该论文提出了适用于混合连续与类别型输入的PRISM重要性得分方法，结合knockoff过滤器，可在神经网络和XGBoost等模型中同时控制错误发现率并提升变量选择功效。

    

    Knockoff过滤器通过比较原始预测变量与其knockoff副本的重要性得分来进行变量选择。我们提出了PRISM（Persistent Regularized Integrated Sensitivity Measure，持久正则化综合敏感性度量），这是一种适用于混合连续型和类别型输入的预测变量级重要性得分。对于连续型预测变量，其得分采用导数或有限差分计算；对于类别型预测变量，其得分采用拟合预测值在各水平之间按频率加权的标准差，该得分对于等价拟合函数的参照编码方式具有不变性。我们还提出了针对神经网络的PRISM得分，该得分沿正则化训练路径进行平均。在加性线性模型中，PRISM得分可以量化每个预测变量（无论是连续型还是类别型输入）的拟合贡献。我们通过大量数值实验，在使用神经网络和XGBoost处理连续型、计数型和类别型响应的情形下对PRISM进行了评估，从检验功效和错误发现率（FDR）两方面展示了所提方法的优势。

    arXiv:2612.08374v1 Announce Type: cross  Abstract: Knockoff filters compare importance scores for original predictors and their knockoff copies. We propose PRISM (Persistent Regularized Integrated Sensitivity Measure), a predictor-level importance score for mixed continuous and categorical inputs. Continuous-predictor scores use derivatives or finite differences; categorical-predictor scores use frequency-weighted standard deviations of fitted predictions across levels, which is invariant to reference coding for an equivalent fitted function. We propose PRISM scores for neural-networks that are averaged along a regularized training path. In additive linear models, PRISM scores quantify each predictor's fitted contribution for both continuous and categorical inputs. We evaluate PRISM with neural networks and XGBoost for continuous, count, and categorical responses through extensive numerical experiments. Both power and FDR are evaluated to illustrate the advantages of our proposed metho
    
[^65]: 时间序列预测中局部模型、全局模型与基础模型的成本感知基准测试

    Cost-Aware Benchmarking of Local, Global, and Foundation Models for Time Series Forecasting

    [https://arxiv.org/abs/2612.08361](https://arxiv.org/abs/2612.08361)

    在完全未见过的零售数据上的成本感知基准测试表明，Chronos-2、TimesFM-2.5、AutoARIMA 和 N-HiTS 四个模型的四周预测精度在统计上不相上下，但其计算成本相差达三个数量级。

    

    鉴于局部模型、全局模型和基础模型家族的不断涌现，选择最优的预测模型正变得日益复杂。虽然不同模型会带来不同水平的预测精度，但从业者必须在性能与计算成本之间进行权衡，才能为其特定数据选出最优模型；然而，目前鲜有已发表的对比研究在训练期间完全未见过的数据集上同时评估这两项指标。为填补这一空白，我们在一个包含数千条每周零售序列的授权数据面板上对十七个此类模型进行了基准测试，这些序列均未出现在任何预训练语料库中。评估采用了滚动起点协议、相等的外部调优预算、配对显著性检验、污染审计，以及在单个专用节点上测量的计算量。在四周预测窗口下，有四个模型的精度在统计上无法区分：Chronos-2、TimesFM-2.5、AutoARIMA 和 N-HiTS。然而，它们的计算成本却跨越了三个数量级，从 2.3（原文摘要在此处截断）

    arXiv:2612.08361v1 Announce Type: new  Abstract: Selecting the optimal forecasting model is increasingly complex given the proliferation of local, global, and foundation families. Although different models yield varying levels of accuracy, practitioners must balance this performance against computational cost to select the optimal model for their specific data; yet, few published comparisons evaluate both metrics on datasets entirely unseen during training. We address this gap by benchmarking seventeen such models on a licensed panel of thousands of weekly retail series absent from every pretraining corpus. The evaluation employed a rolling-origin protocol with equal external tuning budgets, paired significance tests, a contamination audit, and compute measured on a single dedicated node. At the four-week horizon, four models were statistically indistinguishable in accuracy: Chronos-2, TimesFM-2.5, AutoARIMA, and N-HiTS. Their costs, however, spanned three orders of magnitude, from 2.3
    
[^66]: SiNDAE：一个用于神经微分代数方程组同步训练的Python软件包

    SiNDAE: A Python package for simultaneous training of neural differential-algebraic systems of equations

    [https://arxiv.org/abs/2612.08296](https://arxiv.org/abs/2612.08296)

    SiNDAE是一个Python软件包，它将神经网络嵌入ODE/DAE控制方程中并作为单一非线性规划进行同步训练，在以机理方程为硬约束保证物理一致性的前提下，直接从数据中学习系统中的未知非线性项。

    

    本文介绍了SiNDAE：一个用于神经微分代数方程组同步训练的Python软件包。SiNDAE（发音为"sin-d-a-e"）是一个用于动力系统混合建模的Python软件包。它通过在控制方程中嵌入神经网络并将其作为单个非线性规划（NLP）进行训练，直接从数据中学习ODE和DAE系统中的未知非线性项。由于机理方程被保留为硬约束，学习到的模型始终保持物理一致性，包括在预测训练期间从未见过的新运行条件时也是如此。请访问 https://github.com/Alves-research-group/SiNDAE 获取开源代码、文档和示例。

    arXiv:2612.08296v1 Announce Type: new  Abstract: This paper describes SiNDAE: A Python package for simultaneous training of neural differential-algebraic systems of equations. SiNDAE (pronounced "sin-d-a-e") is a Python package for hybrid modeling of dynamical systems. It learns unknown nonlinear terms in ODE and DAE systems directly from data by embedding a neural network inside the governing equations and training it as a single nonlinear program (NLP). Because the mechanistic equations are kept as hard constraints, the learned model stays physically consistent, including when predicting new operating conditions never seen during training. Please see: https://github.com/Alves-research-group/SiNDAE for open-source code, documentation and examples.
    
[^67]: 扭曲小波Kolmogorov-Arnold网络

    Warped Wavelets Kolmogorov-Arnold Networks

    [https://arxiv.org/abs/2612.08267](https://arxiv.org/abs/2612.08267)

    提出用扭曲小波替代样条函数的WWKAN网络以更好地处理多尺度函数，并证明了其在MISE意义下达到（除对数因子外）极小极大最优的非渐近收敛速率。

    

    Kolmogorov-Arnold网络（KAN）是一种多元连续函数的可解释表示。它适用于定义域有界的情况，将函数表示为单变量函数的组合，并依靠样条函数来逼近每个单变量函数。我们用扭曲小波取代样条函数以处理多尺度函数，并由此提出了扭曲小波KAN（WWKAN）。随后，我们在适当条件下证明了其在平均积分平方误差（MISE）意义下的非渐近收敛速率定理。事实上，除对数因子的幂次外，这些收敛速率达到了极小极大最优。作为推论，当误差为次指数分布时，通过采用两种类型的阈值处理方法，我们为函数的扭曲小波估计器获得了类似的结果。在仿真研究中，我们将WWKAN和KAN的逼近误差表现与WWKAN的理论收敛速率进行了比较，结果表明当误差方差较大或函数具有多尺度特性时，WWKAN表现更优。

    arXiv:2612.08267v1 Announce Type: cross  Abstract: Kolmogorov-Arnold Networks (KAN) is an interpretable representation of a multivariate continuous function. It is used when the domain is bounded and represents the function as a combination of univariate functions, relying on splines to approximate each univariate function. We replace splines by warped wavelets to handle multiscale functions and introduce the warped wavelets KAN (WWKAN). Then, we prove theorems about its nonasymptotic rate of convergence in mean integrated squared error (MISE) under suitable conditions. In fact, the rates are minimax except for a power of a logarithmic factor. As a corollary, we obtain similar results for the warped wavelet estimator of a function when the errors are subexponential using two types of thresholding. We compared the behavior of WWKAN and KAN approximation errors to the theoretical rates of WWKAN in a simulation study and WWKAN was better when the error had greater variance or the function
    
[^68]: 带噪声输入处一般线性观测的高斯过程：分析与物理信息应用

    Gaussian processes with general linear observations at noisy inputs: analysis and physics-informed applications

    [https://arxiv.org/abs/2612.08183](https://arxiv.org/abs/2612.08183)

    本文将带噪声输入高斯过程（NIGP）扩展到带噪声位置处的任意线性观测（如导数、平均值或线性微分算子），建立了其存在性、唯一性和几何收敛性的严格理论框架，并展示了其在物理信息机器学习和概率数值求解器中的应用。

    

    当高斯过程（GP）先验 $\tilde Z$ 以带噪声输入位置处的点观测为条件时，其后验 $\mathring{Z}$ 是非高斯的且在计算上难以处理。McHutchon 和 Rasmussen 提出了带噪声输入高斯过程（NIGPs）作为 $\mathring Z$ 的可计算近似。本文将 NIGPs 扩展到带噪声位置处的任意线性可观测量，包括对导数、平均值或线性微分算子的观测。我们为扩展的 NIGP 引入了一个严格的理论框架：我们在一般情况下证明了其存在性，并在一个显式的收缩条件下建立了唯一性和几何收敛性，该条件在输入噪声不太大时即可满足。扩展的 NIGP 能够自然地对带噪声位置处的观测进行建模。我们展示了扩展 NIGPs 在物理信息机器学习（PIML）和概率数值求解器中的应用。

    arXiv:2612.08183v1 Announce Type: cross  Abstract: When a Gaussian process (GP) prior $\tilde Z$ is conditioned on point observations at noisy input locations, the posterior $\mathring{Z}$ is non-Gaussian and computationally intractable. Noisy input GPs (NIGPs) have been proposed as a computable approximation to $\mathring Z$ by McHutchon and Rasmussen. This article extends NIGPs to arbitrary linear observables at noisy locations, including observations of derivatives, averages, or linear differential operators. We introduce a rigorous framework for the extended NIGP: we prove existence generally and establish uniqueness and geometric convergence under an explicit contraction condition that is fulfilled when the input noise is not too large. Extended NIGPs naturally model observations at noisy locations. We demonstrate applications of extended NIGPs in physics-informed machine learning (PIML) and probabilistic numerical solvers.
    
[^69]: 无线储备池计算：以信道状态信息编程的多径信道作为物理储备池

    Wireless Reservoir Computing: The Multipath Channel as a Physical Reservoir Programmed by Channel State Information

    [https://arxiv.org/abs/2612.08096](https://arxiv.org/abs/2612.08096)

    该论文提出将未经修改的无线多径信道本身用作储备池计算的物理储备池，利用信道状态信息以闭式解确定读出层，使仅训练一次的模型无需标签即可通过空中接口服务于未见过的信道，实现低成本的边缘推理。

    

    无线接收机通常试图抵消信道的影响，相干空中计算反转信道，可重构表面重塑信道。而我们反其道而行之，将未经修改的多径信道用作储备池计算机中的储备池，以实现边缘推理。电波传播本身是一个固定的、随机的、具有衰减记忆的线性递归网络。平方律能量检测器提供二次读出：其能量是发射信号二阶滞后统计特性的精确随机投影。该储备池随每一次移动而变化，因此信道状态信息（CSI）以闭式解的方式确定读出层：只需一个编码器和输出头，在提升模型孪生体上训练一次，即可在无需标签的情况下通过空中接口服务于未见过的信道。仅基于能量的导频无需相干接收链即可识别储备池，而信道演化虽然会使已编程的读出层“老化”，却也带来了计算多样性。我们推导了储备池的计算容量，该容量随接收分支数、信噪比（摘要在此处截断）……

    arXiv:2612.08096v1 Announce Type: cross  Abstract: Wireless receivers undo the channel, coherent over-the-air computation inverts it, and programmable surfaces reshape it. We instead use the unmodified multipath channel as the reservoir of a reservoir computer for edge inference. Propagation is a fixed, random, fading-memory linear recurrent network. Square-law energy detectors supply the quadratic readout: their energies are exact random projections of the second-order lag statistics of the transmitted signal. This reservoir changes with every movement, so channel state information (CSI) fixes the readout in closed form: one encoder and head, trained once on a lifted-model twin, serve unseen channels without labels over the air. Energy-only pilots identify the reservoir without a coherent receive chain, and channel evolution, which ages the programmed readout, also supplies computing diversity. We derive the reservoir's computing capacity, which grows with receive branches, signal-to-
    
[^70]: 在因果估计量的经验蒙特卡洛研究中形式化与评估排序保持性

    Formalizing and Evaluating Rank Preservation in Empirical Monte Carlo Studies of Causal Estimators

    [https://arxiv.org/abs/2612.08084](https://arxiv.org/abs/2612.08084)

    本文将经验蒙特卡洛研究中的基准形式化为数据集分布与参考估计值的配对，并利用因果推断文献中的数据生成设计评估不同结局模拟器能否保持估计量的排序。

    

    蒙特卡洛模拟被广泛用于评估因果估计量并指导应用研究中的估计量选择。在经验蒙特卡洛研究中，模拟模型通常拟合于观测数据，并用于生成具有特定因果估计对象目标值的基准数据集。然而，由此得到的基准是否能够复现在原始数据生成过程下本应获得的结论，可能并不明确。本文将经验蒙特卡洛研究中的基准形式化为由数据集分布和参考估计对象值构成的数对，其目的是在未知的数据生成过程下逼近一个不可获得的目标基准。为阐释我们的框架并获得经验证据，我们采用因果推断文献中两组既有的数据生成设计集合，来比较各种结局模拟器在保持估计量排序方面的能力。

    arXiv:2612.08084v1 Announce Type: cross  Abstract: Monte Carlo simulations are widely used to evaluate causal estimators and guide estimator selection in applied research. In empirical Monte Carlo studies, simulation models are often fitted to observed data and used to generate benchmark datasets with a specified target value for the causal estimand. However, it may be unclear whether the resulting benchmarks reproduce the conclusions that would have been obtained under the original data-generating process. In this paper, we formalize benchmarks in empirical Monte Carlo studies as pairs consisting of a dataset law and a reference estimand value, which are designed to approximate an unavailable target benchmark under the unknown data-generating process. To illustrate our framework and gain empirical evidence, we employ two established collections of data-generating designs from the causal-inference literature to compare outcome simulators in their ability to preserve estimator rankings 
    
[^71]: 通用微分方程在水生科学中的应用：湖泊热分层预测

    Universal Differential Equations for aquatic sciences: application to forecasting lake thermal stratification

    [https://arxiv.org/abs/2612.08069](https://arxiv.org/abs/2612.08069)

    该论文提出利用通用微分方程（UDE）这一混合建模方法，以极简物理结合神经网络，在法国克雷泰伊湖实现了比物理模型和数据驱动模型更准确或相当的水温与热分层预测，且参数量减少约90倍。

    

    预测湖泊热动态对于湖泊管理至关重要，尤其是在人为压力和气候变化日益加剧的背景下。现有方法要么依赖于基于物理的模型，这类模型往往复杂且难以校准；要么依赖于纯数据驱动的方法，这类方法可能缺乏可解释性和物理一致性，且只能提供短期预测。我们展示了通用微分方程——一种在现有的（甚至是近似的）物理方程基础上添加神经网络构建的混合模型——如何提升预测能力。在位于法国巴黎大区的克雷泰伊湖上，我们基于极简物理构建了一个UDE来预测五个深度的水温，并将其与基于物理的模型和数据驱动的模型进行基准比较。在7天预报任务中，UDE的精度最高；在长期预测中，它与基于物理的模型相当，同时对分层现象的再现效果最佳——而这一切仅需物理模型约1/90的参数量。

    arXiv:2612.08069v1 Announce Type: new  Abstract: Predicting lake thermal dynamics is crucial for lake management, particularly under increasing anthropogenic pressures and climate change. Current methods rely either on physics-based models, which are often complex and difficult to calibrate, or on purely data-driven approaches, which may lack interpretability and physical consistency while offering only short-term predictions. We show how Universal Differential Equations (UDEs), hybrid models that add neural networks to existing, even approximate, physics-based equations, can enhance forecasting. On Lake Cr{\'e}teil (Paris region, France), we build a UDE from minimal physics to predict water temperature at five depths and benchmark it against physics-based and data-driven models. For 7-day forecasting, the UDE is the most accurate, and for long-term prediction it is on par with the physics-based model while best reproducing stratification---all with $\sim 90\times$ fewer parameters tha
    
[^72]: 面向CP结构张量协变量回归的响应引导筛选与草图压缩方法

    Response-Guided Screening and Sketching for Regression on CP-Structured Tensor Covariates

    [https://arxiv.org/abs/2612.08028](https://arxiv.org/abs/2612.08028)

    针对以CP分解形式给出的高维张量协变量回归问题，提出了一种仅基于CP因子进行响应引导筛选、TensorSketch压缩并拟合岭回归的流水线，全程无需构建P维张量，且所提出的互协方差能量统计量能有效检测边缘距离相关性无法捕捉的乘性信号。

    

    我们研究标量响应在高维张量协变量（环境维度 $P=\prod_k p_k$）上的回归问题，该张量以秩为 $R$ 的 CP 分解形式给出，常见于多模态融合和多项式特征展开等场景。我们开发了一种响应引导的流水线，仅在 CP 因子上进行操作：它对模态、CP 成分和坐标进行筛选，利用 TensorSketch 压缩保留的结构，并在随机化重复上取平均后拟合岭回归，整个过程无需构建任何 $P$ 维对象。我们比较了两种筛选统计量：多元距离相关性，以及一种将互协方差张量 $\mathbb{E}[y\mathcal{X}]$ 扩展到模态子集的互协方差能量统计量。在具有独立零均值因子的多线性模型中，总体能量恰好在活跃模态子集上为正，包括乘性信号——而边缘距离相关性对这类信号的检验效力较低。经过置换校准的成分筛……（摘要在此处截断）

    arXiv:2612.08028v1 Announce Type: cross  Abstract: We study regression of a scalar response on a tensor covariate of ambient dimension $P=\prod_k p_k$ that is supplied as a rank-$R$ CP decomposition, as in multimodal fusion and polynomial feature expansion. We develop a response-guided pipeline that works only on the CP factors: it screens modes, CP components and coordinates, compresses the retained structure with TensorSketch, and fits ridge regression averaged over randomized repetitions, without forming any $P$-dimensional object. We compare two screening statistics: multivariate distance correlation, and a cross-covariance energy statistic that extends the cross-covariance tensor $\mathbb{E}[y\mathcal{X}]$ to subsets of modes. In a multilinear model with independent mean-zero factors, the population energy is positive precisely on the active mode subsets, including multiplicative signals, for which marginal distance correlation has low power. A permutation-calibrated component scr
    
[^73]: 通过在多个Bagged样本上训练单一最优分类树实现鲁棒可解释学习

    Robust Interpretable Learning via a Single Optimal Classification Tree Trained Across Bagged Samples

    [https://arxiv.org/abs/2612.07988](https://arxiv.org/abs/2612.07988)

    本文提出OCT-B方法，将自助聚合直接融入单个可解释决策树的混合整数优化训练目标中，从而提升最优分类树在样本外数据上的鲁棒泛化能力。

    

    决策树是最具可解释性的分类器之一，能够提供从业者可以解释的透明推理过程。诸如CART等经典方法通过在每个节点上贪心地逐一选择分裂点来构建树，而不考虑每个分裂如何影响树中更深层的分裂。最优分类树（OCT）通过将树的构建表述为一个混合整数优化（MIO）问题来解决这一缺陷，从而同时联合优化所有分裂点。尽管OCT在训练样本上达到了全局最优，但它是在数据的单一实现上训练的，仅最小化该样本上的损失，这可能无法反映模型在样本外数据上的损失。本文提出了带Bagging的最优分类树（OCT-B），这是一种将自助聚合（bootstrap aggregation）直接融入单个可解释决策树训练目标的混合整数优化公式。该方法不再仅仅在单一训练样本上最小化误分类……

    arXiv:2612.07988v1 Announce Type: new  Abstract: Decision trees are among the most interpretable classifiers, offering transparent reasoning that practitioners can explain. Classical methods such as CART construct trees by greedily selecting splits one node at a time without considering how each split affects further splits down the tree. Optimal Classification Trees (OCT) address this by formulating tree construction as a mixed-integer optimization (MIO) problem that jointly optimizes all splits simultaneously. Despite achieving global optimality over the training sample, OCT is trained on a single realization of the data and minimizes loss on that sample alone, which may not reflect the loss on out-of-sample data. This paper introduces the Optimal Classification Tree with Bagging (OCT-B), a MIO formulation that incorporates bootstrap aggregation directly into the training objective of a single, interpretable decision tree. Rather than minimizing misclassification on one training samp
    
[^74]: 从延迟结局中结合辅助引导学习个体化剂量规则

    Learning Individualized Dose Rules from Delayed Outcomes with Auxiliary Guidance

    [https://arxiv.org/abs/2612.07443](https://arxiv.org/abs/2612.07443)

    该论文提出一个以窗口奖励、辅助奖励或评论者引导加权的统一局部化连续剂量损失框架，用于从延迟主要结局中学习个体化剂量规则，并给出立方根级遗憾界和保持贪婪策略的整形理论。

    

    当主要结局需要经过多次决策之后才会显现时，学习个体化剂量十分困难。频繁的辅助测量能够提供额外信息，但可能导致所推荐剂量对主要结局而言并非最优。我们探究辅助测量何时有益、何时有害，以及拟合主要结局的评论者能带来什么帮助。各学习器共享一个局部化的连续剂量损失，分别采用窗口奖励、辅助奖励或评论者引导的权重。优化目标是在观测历史之上的主要工作值，而非已部署策略的回报。在固定权重下，对固定维度内部连续剂量规则类进行精确的无惩罚硬损失最小化，可以获得至多相差对数因子的立方根级工作准则遗憾。在仿射校准条件下，整形后的遗憾能够界定主要工作值遗憾，并允许一定程度的错位。在折扣马尔可夫决策过程中，对于最优辅助动作值和参考评论者，整形均能保持每个状态下的贪婪策略。在仿真中……

    arXiv:2612.07443v1 Announce Type: cross  Abstract: Learning individualized doses is difficult when the primary outcome appears after several decisions. Frequent auxiliary measurements add information but can favor doses suboptimal for the primary outcome. We ask when they help or hurt and what a primary-fitted critic adds. The learners share a localized continuous-dose loss with window-reward, auxiliary-reward, or critic-guided weights. The target is a primary working value over observed histories, not a deployed policy's return. With fixed weights, exact unpenalized hard-loss minimization over a fixed-dimensional interior continuous-dose rule class attains cube-root working-criterion regret up to logarithms. Under affine calibration, shaped regret bounds primary working-value regret, allowing for misalignment. In a discounted Markov decision process, shaping preserves a policy greedy at every state for both the optimal auxiliary action values and the reference critic. In simulations, 
    
[^75]: 一种用于从成对比较中推断团队与个人水平的通用贝叶斯两阶段评分系统

    A general Bayesian two-stage rating system for inferring teams and individuals from paired comparisons

    [https://arxiv.org/abs/2612.04891](https://arxiv.org/abs/2612.04891)

    该论文提出了一种通用贝叶斯两阶段评分框架，第一阶段利用 Elo、Glicko、TrueSkill 等评分方法估计团队技能，第二阶段通过简单的团队-个人关系推断个人技能，从而将评分系统有效扩展到多队伍游戏场景。

    

    学习如何进行排名一直是机器学习界重新引起关注的领域。对于基于成对比较的排名问题，两种流行的评分系统是 Elo 和 Glicko。这两种系统及其变体已被围绕双人游戏组织的各类联赛成功应用，其中 Elo 因其优雅性和可解释性而备受青睐。因此，尽管已经有诸如 TrueSkill 和 TrueSkill2 等针对多队伍/多玩家游戏的评分系统被提出，但将 Elo 扩展到此类场景的问题依然备受关注。在本文中，我们提出了一个通用的贝叶斯两阶段评分框架：第一阶段通过采用 Elo、Glicko、TrueSkill 等评分方法来估计团队技能，第二阶段通过一个简单的团队-个人关系来估计个人技能。论文使用在线游戏和体育数据来展示该方法的估计与预测性能。

    arXiv:2612.04891v1 Announce Type: cross  Abstract: Learning how to rank has been the area of a renewed interest in the machine learning community. For ranking from paired comparisons, two popular rating systems are Elo and Glicko. These two systems and their variants have been successfully used by a variety of leagues organized around two-player games, and Elo is particular beloved because of its elegancy and interpretability. Therefore, though rating systems such as TrueSkill and TrueSkill2 have been proposed for multiple teams/players games, the problem of extending Elo to such scenarios remains of interest. In this paper, we propose a general Bayesian two-stage rating framework, where the first stage estimates team skills by employing a rating method such as Elo, Glicko, TrueSkill, and many others, and the second stage estimates individual skills through a simple team-individual relationship. Online games and sports data are used to illustrate the estimation and prediction of the pr
    
[^76]: STORK：更多采样步数还是低精度计算内核？

    STORK: STeps Or Reduced-precision Kernels?

    [https://arxiv.org/abs/2612.02199](https://arxiv.org/abs/2612.02199)

    该论文证明扩散采样器的精确ELBO可跨步分离，并推导出定量规律表明重用全精度采样时间表会按因子 $1+CV^2(\sqrt{\tilde r})$ 放大误差界，从而为近似去噪器是否需要专属采样时间表、以及在固定计算预算下应选择更多低精度步数还是更少全精度步数提供了理论依据。

    

    实际部署的扩散模型很少与训练时的模型完全相同：量化、剪枝或蒸馏使其成为一个近似去噪器，但它仍然使用为全精度（FP）模型调优的采样时间表。我们探讨这样的去噪器是否需要自己的采样时间表，以及固定的计算预算是用于更多的低精度步数还是更少的全精度步数更为划算。我们证明扩散采样器的精确跨步证据下界（ELBO）在各步之间是可分离的，推导出去噪器扰动所引起的精确变化，并证明在步数的首阶近似下，重用全精度时间表会使该界中依赖时间表的部分乘以 $1+\mathrm{CV}^2(\sqrt{\tilde r})$，其中 CV 是变异系数，$\tilde r$ 是扰动误差与全精度误差沿噪声轴的斜率校正比值。同样的规律也适用于掩码扩散语言模型。这对界的影响是二阶的……（摘要截断）

    arXiv:2612.02199v1 Announce Type: new  Abstract: A deployed diffusion model is rarely the model that was trained: quantization, pruning or distillation make it an approximate denoiser, yet it still samples on the schedule tuned for the full-precision (FP) model. We ask whether such a denoiser needs its own schedule, and whether a fixed compute budget is better spent on more reduced-precision steps or on fewer FP steps. We show that the exact strided evidence lower bound (ELBO) of a diffusion sampler is separable across steps, derive the exact change a perturbation of the denoiser causes, and prove that, to leading order in the number of steps, reusing the FP schedule multiplies the schedule-dependent part of the bound by $1+\mathrm{CV}^2(\sqrt{\tilde r})$, where CV is the coefficient of variation and $\tilde r$ is the slope-corrected ratio of the perturbed to the FP error along the noise axis. The same law holds for masked diffusion language models. The effect on the bound is second or
    
[^77]: 面向网络与面板数据交叉拟合的折设计

    Fold Design for Cross-Fitting on Networks and Panels

    [https://arxiv.org/abs/2612.01764](https://arxiv.org/abs/2612.01764)

    该论文证明交叉拟合中最小化代入方差的最优折分割等价于图上的平衡最大割而非最小割，并在延迟网络干扰的环结构上借助de Bruijn图与多项式时间动态规划给出精确最优折设计的刻画与求解。

    

    在适当的依赖条件下，交叉拟合使得双机器学习在单元被当作相互独立进行分割时依然保持有效。那么哪种有效分割能够最小化代入方差？当干扰项采用折均值形式且回归变量在单元间独立同分布时，方差泛函恰好关于一个划分统计量——即收缩后的结果噪声协方差的同折质量——是精确仿射的，且对每个折数斜率均为正；对于具有无分割核的线性平滑器，该结论在一阶近似下以核重加权协方差的形式成立。最小化此泛函的折设计是任意图上的平衡最大割问题，而非保持邻居关系的最小割。在具有延迟网络干扰的环结构上，我们证明了一个精确的阈值法则，通过de Bruijn图的最小平均环搜索找到最优模式，并在固定带宽下以关于环长为多项式复杂度的动态规划计算最优解。一个精确恒等式将折均值设计效应约束为O（后文截断）。

    arXiv:2612.01764v1 Announce Type: cross  Abstract: Under suitable dependence conditions, cross-fitting keeps double machine learning valid with units split as if independent. Which valid split minimises the plug-in variance? With fold-mean nuisances and a regressor i.i.d. across units the variance functional is exactly affine in one partition statistic, the same-fold mass of the contracted outcome-noise covariance, with a positive slope for every fold count; for a linear smoother with a split-free kernel this holds to first order with a kernel-reweighted covariance. The fold design minimising this functional is a balanced maximum cut on any graph, not a neighbour-keeping minimum cut. On cycles under delayed network interference we prove an exact threshold law, find the optimal patterns through minimum-mean cycles of a de Bruijn graph, and compute the optimum by a dynamic program polynomial in the cycle length at fixed bandwidth. An exact identity bounds the fold-mean design effect by O
    
[^78]: 未知系统基于Lyapunov控制的精确样本复杂度

    Sharp Sample Complexity for Lyapunov-Based Control of Unknown Systems

    [https://arxiv.org/abs/2612.00518](https://arxiv.org/abs/2612.00518)

    该论文针对未知控制仿射系统，首次建立了通过联合学习Lyapunov证书与漂移预测器来认证所学控制器所需的离线专家演示样本复杂度，并证明在零有效警告松弛下置信界以1/(ν_enc·N)的速率缩放。

    

    我们研究了需要多少离线专家演示才能在所学控制器自身的轨迹上对其进行认证。对于具有未知漂移项和已知输入映射的控制仿射系统，我们从一批固定的包含精确状态、动作和导数记录的N条独立专家轨迹数据中，联合学习Lyapunov证书和漂移预测器。通过软控制Lyapunov二次规划来合成受限反馈。单侧警告机制用于度量专家减少量的亏缺以及有害的方向性模型误差。在给定遭遇覆盖率下界ν_enc>0的条件下，我们在固定时间范围内建立了部署系统在所学反馈下违反规定减少条件的概率的有限样本置信界。对于固定的证书库和固定的仿射预测器类，在零有效警告松弛下，该置信界以1/(ν_enc·N)的速率缩放。在一个构建的实现上……

    arXiv:2612.00518v1 Announce Type: cross  Abstract: We study how many offline expert demonstrations are needed to certify a learned controller along its own trajectories. For control-affine systems with unknown drift and known input map, we jointly learn a Lyapunov certificate and drift predictor from one fixed batch of $N$ independent expert episodes containing exact state, action and derivative records. A soft control-Lyapunov quadratic program synthesizes constrained feedback. A one-sided warning measures expert decrease deficits and harmful directional model errors. Given a supplied encounter-coverage lower bound $\nu_{\mathrm{enc}}>0$, we establish finite-sample confidence bounds on the probability that the deployed system under the learned feedback violates the prescribed decrease condition over a fixed horizon. For a fixed certificate library and a fixed affine predictor class, the bound scales as $1/(\nu_{\mathrm{enc}}N)$ at zero effective warning slack. On a constructed realiza
    
[^79]: 基于亚指数LWE的Junta与决策树学习的困难性

    Hardness of Learning Juntas and Decision Trees from Subexponential LWE

    [https://arxiv.org/abs/2611.41514](https://arxiv.org/abs/2611.41514)

    该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。

    

    我们在对带误差学习（LWE）的定量困难性假设下，证明了学习junta函数与决策树的时间下界。这些下界在分布无关的可实现PAC模型中成立，即使对非正规学习器也适用。假设对某个固定常数β∈(1/2,1)，维度为n的LWE不存在具有常数优势的2^{O(n^β)}时间区分器，我们证明：对于κ(N)=Ω((log N)^{1/β−1}(log log N)^2)，N个变量上的κ(N)-junta函数以及至多含2^{κ(N)}个叶节点的决策树均不能在多项式时间内被学习。这给出了亚对数junta与亚多项式规模决策树的困难性。若将LWE假设加强为排除2^{o(n)}时间区分器，则阈值可降至κ(N)=ω(log log N · log log log N)。此外，我们在两种假设下均得到了定量的下界。特别地，在更强的假设下，我们排除了N^{o(log N/…}（注：原文摘要在此处截断）

    arXiv:2611.41514v1 Announce Type: new  Abstract: We prove time lower bounds for learning juntas and decision trees under quantitative hardness assumptions on learning with errors (LWE). Our bounds hold in the distribution-free realizable PAC model, even for improper learners. Assuming that, for some fixed $\beta\in(1/2,1)$, LWE in dimension $n$ has no $2^{O(n^\beta)}$-time distinguisher with constant advantage, we prove that for $\kappa(N)=\Omega((\log N)^{1/\beta-1}\,(\log\log N)^2)$, neither $\kappa(N)$-juntas on $N$ variables nor decision trees with at most $2^{\kappa(N)}$ leaves are polynomial-time learnable. This gives hardness for sublogarithmic juntas and subpolynomial-size decision trees. Strengthening the LWE assumption to exclude $2^{o(n)}$-time distinguishers lowers the threshold to $\kappa(N)=\omega(\log\log N\,\log\log\log N)$.   Moreover, we obtain quantitative lower bounds under both assumptions. In particular, under our stronger assumption, we rule out $N^{o(\log N/(\lo
    
[^80]: 尖峰张量的 $t$-间距检验

    The $t$-spacing test for a spiked tensor

    [https://arxiv.org/abs/2611.37188](https://arxiv.org/abs/2611.37188)

    本文研究了无需已知噪声水平的 $t$-间距检验在尖峰张量信号检测中的功效，证明其漏检概率可被非中心 Student 分布精确界定并按 $\lambda^2$ 指数衰减，且当维度 $d$ 增大时功效趋近于已知方差检验的最优速率下界。

    

    我们在 $\mathbb R^{d}$ 上观测到一个奇数阶 $k$ 的对称张量 $Y=\lambda\,e^{\otimes k}+\sigma W$，其中 $W$ 为高斯噪声，并检验 $\lambda=0$。观测本身无法确定噪声水平 $\sigma$，因此使用 $\sigma$ 的检验需要外部信息。Azaïs、Dalmao 和 De Castro 提出的 $t$-间距检验不需要 $\sigma$，并且在任意 $\sigma$、$k$ 和 $d$ 下都是精确的，具有封闭形式。我们研究了该检验的功效。在任意 $\lambda$ 处，我们将检验漏检幅度为 $\lambda$ 的信号的概率用非中心 Student 分布函数加以界定。在固定 $(k,d)$ 的条件下，该概率随 $\lambda$ 增大而以 $\lambda^{2}$ 的指数速度衰减，我们识别出了这一衰减速率。该速率低于我们为已知方差情形的间距检验速率证明的下界，并随着 $d$ 的增长趋于该下界。当 $k$ 固定而 $d$ 增大时，若 $\lambda/\sigma$ 是 $\sqrt d$ 的足够大的倍数，则检验功效趋于一。该检验还给出一个估计量。

    arXiv:2611.37188v1 Announce Type: cross  Abstract: We observe one symmetric tensor $Y=\lambda\,e^{\otimes k}+\sigma W$ of odd order $k$ on $\mathbb R^{d}$, with Gaussian noise $W$, and test $\lambda=0$. The observation does not determine the noise level $\sigma$, so a test that uses it needs external information. The $t$-spacing test of Aza\"is, Dalmao, and De Castro needs none and is exact at every $\sigma$, $k$ and $d$, in closed form. We study its power. At every $\lambda$ we bound the probability that the test misses a signal of amplitude $\lambda$ by a noncentral Student distribution function. At fixed $(k,d)$ this probability decays exponentially in~$\lambda^{2}$ as $\lambda$ grows, and we identify the rate. The rate is below the lower bound we prove for the rate of the known-variance spacing test. It tends to this bound as~$d$ grows. As $d$ grows at fixed $k$, the power tends to one when $\lambda/\sigma$ is a large enough multiple of $\sqrt d$. The test also returns an estimator
    
[^81]: 复活有价值的中心：面向小批量k均值的证据加权净收益复活方法

    Revive What Pays: Evidence-Weighted Net-Gain Revival for Mini-Batch k-Means

    [https://arxiv.org/abs/2611.36708](https://arxiv.org/abs/2611.36708)

    该论文将小批量k均值中的中心“复活”决策视为不确定性下的决策问题，通过对估计值按证据强度向总体收缩（Gamma-Poisson速率、经验贝叶斯成本比、精度加权Paule-Mandel先验对数收益），并采用后验中位数作为判据，仅当分裂的预测收益很可能超过移除的预测成本时才移动中心，从而克服了现有基于成本规则对小型或年轻聚类估计不可靠的问题。

    

    诸如e-means等小批量k均值算法会周期性地将很少使用的中心移动到能更多降低误差的位置，这一步骤称为“复活”。迄今为止最强的规则是为FAISS库提出的基于成本的复活方法，它比较移除一个中心的运行成本估计与分裂另一个中心的收益估计。这些估计对于大型、长期存在的聚类是精确的，但对于小型或年轻的聚类则大多只是噪声，而该规则对它们一视同仁地信任。我们将每次移动视为不确定性下的决策：只有当其资助的分裂的预测收益很可能超过其移除的预测成本时，才移动该中心。每个估计都根据其证据向中心总体收缩（Gamma-Poisson速率、经验贝叶斯成本比，以及采用精度加权Paule-Mandel先验的对数收益），且决策使用后验中位数——与后验均值不同，后验中位数不会给那些（摘要在此处截断）……

    arXiv:2611.36708v1 Announce Type: new  Abstract: Mini-batch k-means algorithms such as e-means periodically move rarely used centers to where they reduce the error more, a step called revival. The strongest rule so far, the cost-based revival proposed for the FAISS library, compares running estimates of the cost of removing a center and of the gain of splitting another. These estimates are precise for large, long-lived clusters and mostly noise for small or young ones, and the rule trusts them alike. We treat each move as a decision under uncertainty: a center is moved only if the predicted gain of the split it funds is more likely than not to exceed the predicted cost of its removal. Each estimate is shrunk toward the population of centers according to its evidence (Gamma-Poisson rates, empirical-Bayes cost ratios, and log-gains with a precision-weighted Paule-Mandel prior), and the decision uses posterior medians, which, unlike posterior means, give no credit to centers about which n
    
[^82]: 关于线性神经网络的损失景观：超越临界点

    On the loss landscape of the linear neural network: beyond critical points

    [https://arxiv.org/abs/2611.26671](https://arxiv.org/abs/2611.26671)

    本文提出了一种包含线性神经网络损失景观中所有临界点的中间几何结构——“临界谷线”，它提供了可二维可视化的损失景观全局描述，并表明梯度下降会被该结构吸引从而沿其持续降低损失至全局最小值。

    

    自Baldi和Hornik在20世纪80年代末的开创性工作以来，线性神经网络损失景观中的临界点已被广泛研究，但在中间尺度或全局尺度上对这一景观的描述仍然缺失。这种表征至关重要，尤其是因为大量文献表明梯度下降会绕过临界点。本文引入了一种中间结构，称为临界谷线，它包含所有临界点并展现出关键的几何性质。除了在比现有文献更简单的假设下为Baldi和Hornik的结果提供了几何证明之外，该框架还提供了损失景观的全局视角，并且可以在二维平面上轻松可视化。经验观察表明，梯度下降会被吸引向临界谷线，沿着该谷线，损失持续下降直至其全局最小值。

    arXiv:2611.26671v1 Announce Type: cross  Abstract: While the critical points of the loss landscape in linear neural networks have been extensively studied since the seminal work of Baldi \& Hornik in the late 1980s, a description of this landscape at an intermediate or global scale is still lacking. Such a characterization is crucial, particularly as a substantial body of literature indicates that gradient descent circumvents critical points. The present article introduces an intermediate structure, termed the critical thalweg, which encompasses all critical points and exhibits key geometric properties. Beyond providing a geometric proof of Baldi \& Hornik's results using simpler assumptions than the existing literature, this framework offers a global view of the loss landscape that can be easily visualized in a two-dimensional plane. Empirical observations suggest that gradient descent is attracted toward the critical thalweg, along which the loss continues to decrease to its global m
    
[^83]: 小并非消亡：面向 e-means 的距离感知聚类复活机制

    Small Is Not Dead: Distance-Aware Cluster Revival for e-means

    [https://arxiv.org/abs/2611.18238](https://arxiv.org/abs/2611.18238)

    针对 e-means 仅依据聚类规模判定死聚类、会误删覆盖稀疏孤立点群的小聚类的问题，本文提出增加基于中心间距离的第二条件——只有当小聚类的中心靠近其他中心时才将其移除复活，从而在含稀疏孤立点群的数据上显著降低聚类误差。

    

    e-means（Bessa 等人，2026）是一种新近提出的小批量 k-means 算法，现已并入 FAISS 库，在大规模嵌入数据集上能比 Lloyd 算法快约一个数量级地达到相同的误差水平。每处理五个小批量，该算法会移除所有运行中点数低于平均值十分之一的聚类，并将其中心重新用于分裂一个大聚类。在作者的消融实验中，移除这一被称为“死聚类复活”的机制所导致的误差上升，比移除滑动平均更新中加入的其他任何组件都要大。然而，该规则仅考虑聚类规模：它无法区分因冗余而变小，还是因覆盖稀疏、孤立的点群而变小，因此在包含此类点群的数据上，它会反复移除那些移除代价很高的中心。我们增加了一个基于中心间距离的第二条件：仅当小聚类的中心相对于彼此靠近另一个中心时，小聚类才会被移除。

    arXiv:2611.18238v1 Announce Type: new  Abstract: e-means (Bessa et al., 2026) is a recent mini-batch k-means algorithm, now part of the FAISS library, that reaches the error of Lloyd's algorithm about an order of magnitude faster on large embedding datasets. Every five mini-batches, it removes every cluster whose running point count falls below a tenth of the average and reuses its centre to split a large cluster. In the authors' ablation, removing this mechanism, called dead-cluster revival, raises the error more than removing any other component added to the moving-average update. The rule, however, considers only cluster size: it cannot distinguish a cluster that is small because it is redundant from one that covers a rare, isolated group of points, and on data with such groups it repeatedly removes centres whose removal is costly. We add a second condition, based on the distance between centres: a small cluster is removed only if its centre is close to another centre, relative to a
    
[^84]: 连续视界预测

    Continuous Horizon Forecasting

    [https://arxiv.org/abs/2611.13228](https://arxiv.org/abs/2611.13228)

    本文提出连续视界（CH）预测策略，将预测重新定义为连续算子、把预测视界作为查询变量而非索引，在理论上证明了其相对于离散策略的估计方差优势，并通过大规模实验验证了其具有竞争力的精度，同时独特地支持并行推理和对未见视界的插值与外推。

    

    多视界预测一直由离散预测策略主导，这些策略将模型输出视为固定向量或通过循环方式生成。在本文中，我们引入了连续视界（Continuous Horizon, CH）策略，它通过将预测重新定义为连续算子，并将预测视界定义为查询变量而非索引，从而对递归、直接和多步策略进行了泛化。我们为CH策略提供了理论基础，包括一个通用算子逼近定理，以及连续视界的偏差-方差分解，该分解从形式上证明了CH相对于离散策略在估计方差上的改进。我们通过仿真研究以及在M系列基准的16个大规模数据集上对CH策略进行了实证验证，结果表明CH实现了有竞争力的RMSE精度，同时独特地支持并行推理、针对性视界查询，以及对未见视界的插值和外推。

    arXiv:2611.13228v1 Announce Type: cross  Abstract: Multi-horizon forecasting has been dominated by discrete forecast strategies that treat model outputs as fixed-vectors or recurrently create them. In this paper, we introduce the Continuous Horizon (CH) strategy that generalizes upon recursive, direct, and multi-step strategies by redefining forecasts as a continuous operator and the forecast horizon as a query variable rather than an index. We present the theoretical foundations for the CH strategy, a Universal Operator Approximation Theorem, and a continuous-horizon bias-variance decomposition that formally proves the estimation variance improvements of CH over the discrete strategies. We validate the CH strategy empirically through a simulation study, and on 16 large-scale datasets from the M-series benchmark, showing how CH achieves competitive RMSE accuracy, while uniquely enabling parallel inference, targeted horizon querying, and interpolation and extrapolation across unseen hor
    
[^85]: 面向多日志记录者离线策略评估的自适应预算采样

    Adaptive Budgeted Sampling for Off-Policy Evaluation from Multiple Loggers

    [https://arxiv.org/abs/2611.10095](https://arxiv.org/abs/2611.10095)

    该论文提出了一种贪心自适应预算采样算法，通过按每单位成本风险降低最大化的原则从多个日志记录者顺序采样，证明了算法收敛到最优分配、估计量具有渐近正态性，且其渐近方差在最优分配下达到半参数效率界。

    

    我们考虑一种离线策略评估场景，即可以从多个现有的日志记录策略（即记录者）处以异构成本购买额外数据。现有的多记录者研究工作假设来自每个记录者的样本数量是固定的，而本文研究如何在有限预算下，通过最小化最坏情况风险，在这些记录者之间顺序分配预算，以评估有限类的目标策略。我们提出了一种新的贪心算法，该算法从每单位成本风险降低最大的记录者处顺序采样观测数据。我们证明了该算法收敛到最优分配，并在附加假设下推导出其收敛速率。我们还建立了估计量的渐近正态性，并证明在最优分配下其渐近方差等于半参数效率界。大量仿真实验以及在艾滋病临床试验组研究175（AIDS Clinical Trials Group Study 175）数据集上的实际应用表明，我们的算法……

    arXiv:2611.10095v2 Announce Type: replace-cross  Abstract: We consider off-policy evaluation when additional data can be purchased from several existing logging policies (or loggers) with heterogeneous costs. While existing work on multiple loggers assumes a fixed number of samples from each logger, we study how to allocate a limited budget across them sequentially to evaluate a finite class of target policies, by minimizing the worst-case risk. We propose a new greedy algorithm that samples observations sequentially from the logger that has the largest risk reduction per unit cost. We prove that our algorithm converges to the optimal allocation and derive its rate of convergence under additional assumptions. We also establish the asymptotic normality of the estimator and show that its asymptotic variance equals the semiparametric efficiency bound at the optimal allocation. Extensive simulations and application to the AIDS Clinical Trials Group Study 175 dataset show that our algorithm
    
[^86]: 分离即是一种 Riesz 能量：ICA 需要多少个环境？

    Separation Is a Riesz Energy: How Many Environments Does ICA Need?

    [https://arxiv.org/abs/2611.06228](https://arxiv.org/abs/2611.06228)

    本文证明在高斯 ICA 中分离某个成分的代价由其在各环境方差签名所对应的 Riesz 2-能量刻画，并据此给出样本复杂度的维度定律：环境数 K=2、3 及 K≥4 时分别需要 d²/n、d·log d/n 与 d/n 量级的样本。

    

    当所有独立成分都是高斯分布时，独立成分还能被恢复吗？答案是肯定的，只要它们的方差在不同环境之间发生变化；但随着成分数量 $d$ 的增长，需要多少个环境，以及多少个样本？本文针对 $K$ 个协方差矩阵的联合对角化问题回答了这两个问题。每个成分都有一个“特征签名”，即它在各环境中的方差。分离第 $j$ 个成分的代价等于该签名的 Riesz 2-能量 $E_j$，即在其余成分上成对费希尔信息倒数之和。对于高斯源，在任何 $n$ 和 $d$ 下，$O(d)$ 复杂度内没有任何估计器能超越 $cE_j/(n+E_j)$；而在超过某个明确的样本量阈值之后，谱估计器在常数因子内即可达到 $E_j/n$ 的速率，且该结论适用于任意混合方式、无需预知特征签名（仅需给出成对信息的下界）。由于特征签名生活在 $K-1$ 维空间中，其速率遵循一个维度定律：$K=2$ 时为 $d^2/n$，$K=3$ 时为 $d\log d/n$，而 $K\ge4$（环境分布良好）时为 $d/n$。起决定作用的是维度……（原文摘要至此截断）

    arXiv:2611.06228v1 Announce Type: new  Abstract: Can independent components be recovered when all of them are Gaussian? Yes, if their variances change across environments; but how many environments, and how many samples as the number of components $d$ grows? We answer both for the joint diagonalization of $K$ covariances. Each component has a signature, its variances across the environments. Separating component $j$ costs the Riesz 2-energy $E_j$ of this signature, a sum, over the other components, of inverse pairwise Fisher informations. For Gaussian sources no estimator in $O(d)$ beats $cE_j/(n+E_j)$ at any $n$ and $d$, and above an explicit sample size a spectral estimator attains $E_j/n$ up to a constant, for every mixing and without the signatures (given a lower bound on the pairwise information). Since signatures live in $K-1$ dimensions, the rate obeys a dimension law: $d^2/n$, $d\log d/n$ and $d/n$ for $K=2$, $3$ and $K\ge4$ well-spread environments. What counts is the dimensio
    
[^87]: CausalGrade：基于Jev的证据引导因果图评分方法

    CausalGrade: Evidence-Guided Causal Graph Scoring with Jev

    [https://arxiv.org/abs/2610.40692](https://arxiv.org/abs/2610.40692)

    提出基于概率判断模型Jev的因果图评分方法CausalGrade，通过融合观测数据证据与因果发现基础模型CDFM的边概率对候选因果图进行评分，评分与结构误差呈强负相关，可在真实因果结构未知时评估因果图质量。

    

    在真实因果结构未知的情况下，评估候选因果图的结构质量是应用因果发现结果时的一个重要问题。本文提出了CausalGrade，一种基于概率判断模型Jev的因果图评分方法。该方法将观测数据中提供的关联性、条件依赖性和方向性证据，以及由因果发现基础模型CDFM产生的边概率共同提供给Jev。Jev对直接因果边给出概率性判断，并通过衡量被评估图的邻接结构与这些边级判断之间的一致性，得到图层面的评分。在300个合成数据集上的实验表明，该评分在四种因果发现算法与五种变量数量的全部20种组合中均与结构误差呈现较强的负相关，说明分数越高通常对应着结构误差越小、因果图越准确。

    arXiv:2610.40692v1 Announce Type: cross  Abstract: Evaluating the structural quality of candidate causal graphs when the true causal structure is unknown is an important problem in applying causal discovery results. This paper proposes CausalGrade, a causal graph scoring method based on the probabilistic judgment model Jev. The method jointly provides Jev with evidence of association, conditional dependence, and directionality from observational data and edge probabilities produced by the causal discovery foundation model CDFM. Jev produces probabilistic judgments about direct causal edges, and a graph-level score is obtained by measuring the agreement between the adjacency structure of the graph under evaluation and these edge-level judgments. Across 300 synthetic datasets, the score exhibits a relatively strong negative correlation with structural error in all 20 combinations of four causal discovery algorithms and five variable counts, indicating that higher scores generally corresp
    
[^88]: 关于马尔可夫数据下流式联邦学习泛化差距的研究

    On the Generalization Gap of Streaming Federated Learning with Markovian Data

    [https://arxiv.org/abs/2610.38686](https://arxiv.org/abs/2610.38686)

    本文利用信息论与率失真技术，为客户端数据具有异构马尔可夫时间依赖性的流式联邦学习建立了聚合模型的期望泛化差距理论界，并在下一个词预测任务上给出了对词表大小呈对数依赖、通过混合时间刻画时间依赖性的显式泛化界。

    

    流式联邦学习（SFL）允许客户端从持续到达的数据中训练一个共享模型，而无需保留庞大的本地数据集。这类数据流通常表现出时间依赖性，但其对泛化性能的影响仍鲜为人知。本文研究了当客户端数据遵循动态特性可能在客户端之间各不相同的马尔可夫过程时，聚合模型的期望泛化差距。利用信息论与率失真技术，我们在交叉熵损失下建立了一般性的泛化界，并将其具体化到线性下一个词预测（LNTP）和自注意力下一个词预测（SANTP）两种情形。所得到的界在固定上下文长度下对词表大小呈对数依赖，并通过每个客户端的历史-状态链的混合时间来刻画时间依赖性。在固定每客户端数据预算的条件下，非扩张的本地更新使得所得界至多以平方根的速率增长。

    arXiv:2610.38686v2 Announce Type: replace  Abstract: Streaming federated learning (SFL) allows clients to train a shared model from continuously arriving data without retaining large local datasets. Such streams often exhibit temporal dependence, yet its effect on generalization remains poorly understood. In this paper, we study the expected generalization gap of the aggregated model when client data follow Markov processes whose dynamics may differ across clients. Using information-theoretic and rate-distortion techniques, we establish general bounds under cross-entropy loss and specialize them to linear next-token prediction (LNTP) and self-attention next-token prediction (SANTP). The resulting bounds depend logarithmically on vocabulary size at fixed context length and account for temporal dependence through the mixing time of each client's history-state chain. At a fixed per-client data budget, nonexpansive local updates yield bounds that grow at most as the square root of the numb
    
[^89]: 输入跳跃连接可在不改进生成器的情况下对VAE进行重参数化

    An Input Skip Can Reparameterize a VAE Without Improving the Generator

    [https://arxiv.org/abs/2610.37456](https://arxiv.org/abs/2610.37456)

    输入跳跃连接虽能降低VAE的重建误差，但本质上只是对模型的重参数化，并不改进生成器，甚至可能使生成质量指标恶化。

    

    输入跳跃连接可以在不改变模型新样本分布的情况下降低重建误差。对于具有常数输入跳跃 0≤α<1 的高斯变分自编码器（VAE），通过将其解码器输出乘以 b=1-α、噪声方差乘以 b²，可以把无跳跃连接的模型写成跳跃连接的形式。此时观测变量与潜变量的分布以及精确的生成分数保持不变，而重建均方误差（MSE）则被乘以 b²。由于优化过程依赖于参数坐标，分开训练可能产生不同的生成器。在一个密度已知的高斯实验中，同时改变跳跃与观测方差会降低MSE，但会使能量分数恶化，并使通过重要性采样得到的负对数密度估计变差。在七条年度深海海啸评估与报告浮标（DART）记录上，在相同观测方差下的能量分数差异……（摘要在此处被截断）

    arXiv:2610.37456v1 Announce Type: cross  Abstract: An input skip can reduce reconstruction error while leaving a model's distribution of new samples unchanged. For a Gaussian variational autoencoder (VAE) with constant input skip $0\leq\alpha<1$, a model without a skip can be written in skip form by multiplying its decoder output by $b=1-\alpha$ and its noise variance by $b^2$. The distribution of observations and latent variables and its exact generative scores stay the same, while reconstruction mean squared error (MSE) is multiplied by $b^2$. Separate training can produce different generators because optimization depends on the parameter coordinates. In a Gaussian experiment with known density, changing skip and observation variance together reduces MSE but worsens energy score and the estimate of negative log density from importance sampling. On seven annual Deep-ocean Assessment and Reporting of Tsunamis (DART) records, energy score differences at the same observation variance hav
    
[^90]: 连续马尔可夫链伪谱隙的极小极大估计及其在经验集中界中的应用

    Minimax estimation of the pseudo-spectral gap of continuous Markov chains, with applications to empirical concentration bounds

    [https://arxiv.org/abs/2610.20007](https://arxiv.org/abs/2610.20007)

    本文提出了紧致连续状态空间马尔可夫链伪谱隙的首个极小极大最优估计器，结合 Bernstein 不等式推导出经验集中不等式，并据此在无需伪谱隙先验知识的情况下，为马尔可夫奖励老虎机问题给出了具有接近独立同分布情形遗憾界的 UCB 算法。

    

    我们研究了基于单条轨迹观测来对马尔可夫链伪谱隙 $\gamma_{ps}$ 进行极小极大估计的问题。通过扩展 Wolfer 和 Kontorovich (2024) 关于有限状态空间链的早期工作，我们针对紧致连续状态空间的情形提出了一个估计器。在转移算子具有 Lipschitz 密度的链类上，我们的估计器在相差对数因子的意义下似乎是极小极大最优的。将该估计器与 Paulin 版本的 Bernstein 不等式相结合，可以为马尔可夫链推导出经验集中不等式。这开启了许多应用，包括置信区间、主动学习和泛化界。特别地，对于具有马尔可夫奖励的静止老虎机问题，我们提出了一个 UCB 算法版本，其遗憾界与独立同分布情形类似，且无需对链的伪谱隙有任何先验知识。

    arXiv:2610.20007v1 Announce Type: cross  Abstract: We study the minimax estimation of the pseudo-spectral gap $\gamma_{ps}$ of a Markov chain from the observation of a single trajectory. Extending earlier works on finite-state space chains by Wolfer and Kontorovich (2024), we provide an estimator in the case of a compact, continuous state-space. Our estimator appears to be minimax-optimal on the class of chains with a transition operator with Lipschitz density, up to logarithmic terms. Our estimator, combined with Paulin's version of Bernstein inequality, allows to derive empirical concentration inequalities for Markov chains. This unlocks many applications, from confidence intervals, to active learning and generalization bounds. In particular, for rested bandits with Markov rewards, we provide a version of UCB with a regret bound similar to the one in the iid case, without assuming any knowledge on the pseudo-spectral gap of the chains.
    
[^91]: 面向策略优化的函数空间时间自蒸馏

    Function-Space Temporal Self-Distillation for Policy Optimization

    [https://arxiv.org/abs/2610.19687](https://arxiv.org/abs/2610.19687)

    本文提出单策略的函数空间策略优化框架FSPO，以稀疏的历史下一词元分布作为固定时间目标进行自蒸馏，无需维护持久教师模型即可提供稳定密集的词元级监督，并通过特权分歧校正与可靠性自适应锚定提升策略优化效果。

    

    可验证奖励强化学习（RLVR）提升了语言模型的推理能力，但标量结果只能为响应轨迹提供粗略的监督信号。自蒸馏通过将无辅助的策略与基于反馈信息的自教师进行比较，能够提供更密集的词元级指导；然而教师会随学生一同演化，导致监督目标不稳定，因而需要额外的正则化。我们提出了函数空间策略优化（FSPO），这是一个单策略框架，将当前的特权适应与函数空间时间整合相结合。FSPO将稀疏的历史下一词元分布存储为固定的时间目标，在无需维护持久教师模型的情况下实现时间上的分离。该框架进一步引入特权分歧校正以显式抑制局部被高估的动作，并引入可靠性自适应锚定，在自生成证据重复时强化参考监督（摘要原文在此处截断）。

    arXiv:2610.19687v1 Announce Type: cross  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) improves reasoning in language models, but scalar outcomes provide coarse supervision over response trajectories. Self-distillation offers denser token-level guidance by comparing an unassisted policy with a feedback-informed self-teacher, yet the teacher evolves with the student, creating unstable targets and motivating additional regularization. We introduce Function-Space Policy Optimization (FSPO), a single-policy framework that combines current privileged adaptation with function-space temporal consolidation. FSPO stores sparse historical next-token distributions as fixed temporal targets, providing temporal separation without maintaining a persistent teacher model. It further introduces privileged disagreement correction to explicitly suppress locally overvalued actions, reliability-adaptive grounding that strengthens reference supervision when self-generated evidence repeated
    
[^92]: 从缺失观测中学习结构化线性动力系统

    Learning structured linear dynamical systems from missing observations

    [https://arxiv.org/abs/2610.11869](https://arxiv.org/abs/2610.11869)

    本文提出一种基于偏差校正目标函数的估计器，用于在观测严重缺失的情况下学习凸集约束下的结构化线性动力系统，给出了依赖集合局部复杂度、轨迹长度和采样概率的非渐近误差界，并证明即使轨迹远短于无约束情形且采样概率趋于零时仍能有意义地恢复转移矩阵。

    

    我们研究在凸集 $\mathcal{K}$ 上学习结构化线性动力系统的问题，其中每个时间点只有一小部分观测是可用的。我们提出了一种估计器，该估计器最小化一个经过偏差校正的、可能是非凸的目标函数。我们获得了统计误差的非渐近界，该界取决于 $\mathcal{K}$ 的局部复杂度、轨迹长度 $T$ 以及子采样概率 $p$。此外，我们还建立了投影梯度下降算法的收敛性。该一般理论被应用于以下三种情形：(i) $\mathcal{K}$ 是一个子空间；(ii) $\mathcal{K}$ 是双等张（bi-isotonic）矩阵集合；(iii) $\mathcal{K}$ 是行由采样 Lipschitz 函数构成的矩阵集合。我们证明，即使轨迹长度 $T$ 远小于无约束情形下所需的值，且子采样概率 $p = o(1)$，仍然能够对转移矩阵实现有意义的恢复。

    arXiv:2610.11869v1 Announce Type: cross  Abstract: We consider the problem of learning structured linear dynamical systems over convex sets $\mathcal{K}$, where only a small subset of the observations are available at each time point. An estimator which minimizes a bias-corrected, potentially non-convex objective function is proposed. Non-asymptotic bounds are obtained for the statistical error, which depend on the local complexity of $\mathcal{K}$, the trajectory length $T$, and the sub-sampling probability $p$. Convergence of the projected gradient descent algorithm is also established. The general theory is applied to settings where (i) $\mathcal{K}$ is a subspace, (ii) $\mathcal{K}$ is the set of bi-isotonic matrices, and (iii) $\mathcal{K}$ is the set of matrices whose rows are formed by sampling Lipschitz functions. We show meaningful recovery of the transition matrix is possible for values of $T$ much smaller than what is required in the unconstrained case, and for $p = o(1)$.
    
[^93]: 动力学朗之万遇见分裂吉布斯：基于扩散先验的成像逆问题加速后验采样

    Kinetic Langevin Meets Split Gibbs: Accelerated Posterior Sampling for Imaging Inverse Problems with Diffusion Priors

    [https://arxiv.org/abs/2610.10187](https://arxiv.org/abs/2610.10187)

    该论文提出RED-KLwSGS方法，将欠阻尼（动力学）朗之万扩散与分裂吉布斯采样框架结合，利用单次去噪得分驱动辅助变量更新，在与Langevin-within-SGS相同的每次迭代成本下实现成像逆问题后验采样的加速，并给出了强对数凹先验下连续和离散时间的非渐近Wasserstein-2收敛保证。

    

    分裂吉布斯采样（SGS）是贝叶斯成像逆问题中后验采样的一种流行框架。它通过引入辅助变量将高斯数据保真项与复杂先验解耦，使得数据变量可以精确更新，只有先验侧的条件分布难以采样。现有采样器以两种方式之一处理该条件分布：即插即用SGS在每次迭代中运行多步扩散去噪器，代价高昂且缺乏非渐近保证；Langevin-within-SGS采用廉价的过阻尼朗之万步，但需要大量迭代。我们提出RED-KLwSGS，该方法对数据变量保持精确的高斯更新，并使用由单次去噪得分驱动的欠阻尼（动力学）朗之万扩散来更新辅助变量，其每次迭代成本与Langevin-within-SGS相同。我们证明了对于强对数凹先验，该方法在连续和离散时间下均具有非渐近Wasserstein-2收敛性保证。

    arXiv:2610.10187v1 Announce Type: cross  Abstract: Split Gibbs sampling (SGS) is a popular framework for posterior sampling in Bayesian imaging inverse problems. It decouples a Gaussian data-fidelity term from a complex prior through an auxiliary variable, so the data variable is updated exactly and only the prior-side conditional is hard to sample. Existing samplers treat this conditional in one of two ways. Plug-and-play SGS runs a multi-step diffusion denoiser at every iteration, which is expensive and lacks non-asymptotic guarantees. Langevin-within-SGS takes cheap overdamped Langevin steps but needs many iterations. We propose RED-KLwSGS, which keeps the exact Gaussian update for the data variable and updates the auxiliary variable with underdamped (kinetic) Langevin diffusions driven by a one-shot denoising score, at the same per-iteration cost as Langevin-within-SGS. We prove non-asymptotic Wasserstein-2 convergence in continuous and discrete time for strongly log-concave priors
    
[^94]: 潜在相似性高斯过程：一种基于理论的临床决策支持个性化自杀风险预测方法

    Latent Similarity Gaussian Processes: A Theory-Grounded Approach to Personalized Suicide-Risk Forecasting for Clinical Decision-Support

    [https://arxiv.org/abs/2610.06355](https://arxiv.org/abs/2610.06355)

    提出潜在相似性高斯过程（LSGPs），将患者嵌入连续潜在空间并从相似患者中借鉴信息以实现个性化自杀风险预测，同时从理论上揭示了平均场变分推断对个性化的惩罚机制（耦合间隙）及其修复方案。

    

    预测自杀未遂具有挑战性，原因在于基础发生率低以及通往风险路径的异质性。我们提出了潜在相似性高斯过程（LSGPs），它将患者嵌入连续潜在空间中，以联合建模患者间相似性并预测风险。通过有选择地从潜在邻居中借鉴信息，LSGPs能更好地捕捉个体化的风险轨迹，将规范（聚合）与特异（逐患者）框架统一泛化，作为一个模型类别，还可泛化分层（混合效应）模型。我们的贡献包括：（1）一个可辨识的双通道相似性核；（2）证明在给定条件下，因式分解（平均场）变分推断会通过一个耦合间隙惩罚个性化，该间隙仅在规范模型处消失，并提出了相应的修复方法；（3）在关于情感与自杀意念及行为的密集纵向数据上的实验结果，表明LSGPs优于规范、特异（等基线模型）。

    arXiv:2610.06355v2 Announce Type: replace-cross  Abstract: Forecasting suicide attempts is challenging due to low base rates and the heterogeneity of pathways to risk. We present Latent Similarity Gaussian Processes (LSGPs), which embed patients in a continuous latent space to jointly model inter-patient similarity and forecast risk. By selectively drawing information from latent neighbors, LSGPs better capture individualized risk trajectories, generalizing nomothetic (pooled) and idiographic (per-patient) frameworks and, as a model class, hierarchical (mixed-effects) models. Our contributions are: (1) an identifiable two-channel Similarity Kernel; (2) proof that, under stated conditions, factorized (mean-field) variational inference penalizes personalization by a coupling gap that vanishes only at the nomothetic model, along with a fix; and (3) results on intensive longitudinal data of affect and suicidal thoughts and behaviors, demonstrating that LSGPs outperform nomothetic, idiograp
    
[^95]: 自进化大语言模型系统中何时才算足够？

    When Is Enough Enough in Self-Evolving LLM Systems?

    [https://arxiv.org/abs/2610.04756](https://arxiv.org/abs/2610.04756)

    该论文将自进化LLM系统的停止问题形式化为在线序贯检验问题，构建了基于逐项配对评估结果的随时有效重启检测器，用以判断系统何时停止进化并决定最终输出，从而避免不必要的计算和过拟合风险。

    

    自进化大语言模型（LLM）系统反复地提出、评估并整合对提示、技能或其他持久化产物的更新。尽管这些系统日益有效，但它们通常在预先设定的迭代次数或计算预算下运行，缺乏一个有原则的准则来判断进一步的进化何时不再值得。这可能导致两种不良后果：性能饱和后的不必要计算，以及返回过拟合或利用评估信号的后期更新所带来的风险。这些问题促使我们研究两个基本问题：自进化系统应该何时停止，以及停止后应该输出什么？针对第一个问题，我们将其形式化为一个在线序贯检验问题，并利用自进化LLM系统已经产生的逐项配对评估结果构建了一个随时有效的重启检测器。针对第二个问题，我们通过公式化（摘要在此处被截断）

    arXiv:2610.04756v2 Announce Type: replace  Abstract: Self-evolving large language model (LLM) systems repeatedly propose, evaluate, and incorporate updates to prompts, skills, or other persistent artifacts. Despite their growing effectiveness, these systems typically operate under a predetermined iteration or compute budget, without a principled criterion to determine when further evolution is no longer worthwhile. This can lead to two undesirable consequences: unnecessary computation after performance has saturated and the risk of returning late updates that overfit or exploit the evaluation signal. These issues motivate us to study two fundamental questions: when should a self-evolving system stop, and what should it output once it stops? We address the first by formulating an online sequential testing problem and constructing an anytime-valid restart detector using the per-item paired evaluation outcomes already produced by self-evolving LLM systems. We address the second by formula
    
[^96]: FAER：面向语言模型后训练的可审计、效用对齐的轨迹重放

    FAER: Auditable Utility-Aligned Trajectory Replay for Language Model Post-Training

    [https://arxiv.org/abs/2610.00385](https://arxiv.org/abs/2610.00385)

    FAER提出了一种可审计的全轨迹重放框架，通过学习器感知的效用对齐选择器弥合了重放选择与下游学习效果之间的差距，在GSM8K上显著优于均匀采样和格式反馈基线。

    

    重放选择器通常依据格式反馈、置信度、新鲜度或响应长度对缓存轨迹进行排序，然而缓存层面的正确性与下游学习器的效用是两个不同的目标。我们形式化了这种“选择到学习”的差距，并提出FAER作为一个可审计的全轨迹重放框架。其中免训练的固定选择器作为协议基线；FAER-UTILITY则是在互不相交的校准块上拟合的学习器感知选择器。归一化梯度对齐被报告为基线方法，而一次性的优化器感知虚拟更新提供了幅度感知的效用面。审计契约会在评估标签加入之前冻结观测字段和重放轨迹。在GSM8K数据集上使用Qwen2.5-1.5B-Instruct模型，匹配学习器的研究显示固定选择器在128次更新下质量达到0.6329，相比之下均匀采样为0.5482，格式反馈为0.6037。仅使用元数据的交叉拟合校准达到0.6...

    arXiv:2610.00385v1 Announce Type: cross  Abstract: Replay selectors often rank cached trajectories by format feedback, confidence, freshness, or response length, although cache-level correctness and downstream learner utility are distinct objectives. We formalize this selection-to-learning gap and introduce FAER as an auditable full-trajectory replay framework. Its training-free fixed selector is a protocol baseline; FAER-UTILITY is the learner-aware selector fitted on disjoint calibration blocks. The normalized gradient alignment is reported as a baseline, while a disposable optimizer-aware virtual update supplies a magnitude-aware utility surface. The audit contract freezes observed fields and replay traces before evaluation labels are joined. On GSM8K with Qwen2.5-1.5B-Instruct, the matched learner study reports quality 0.6329 for the fixed selector, compared with 0.5482 for uniform and 0.6037 for format-feedback under 128 updates. Metadata-only cross-fitted calibration reaches $0.6
    
[^97]: 动力学集群模型上的薛定谔桥

    Schr\"odinger Bridges over Kinetic Swarming Models

    [https://arxiv.org/abs/2608.25281](https://arxiv.org/abs/2608.25281)

    本文提出了针对受随机扰动的惯性集群的有限时间最小能量转向方法，利用状态反馈控制实现预定端点分布间的薛定谔桥，并涵盖Cucker-Smale和Morse交互模型。

    

    arXiv:2608.25281v1 公告类型：交叉 摘要：典型的交互模型解释了复杂系统中集体行为如何从组成个体之间的相互作用中涌现。然而，在仿生集群中，仅靠相互作用可能不足以在预定时间范围内将群体引导至期望的聚合构型，而这在从靶向治疗到集体运输和紧急疏散等应用中至关重要。在本研究中，我们考虑了受随机扰动影响的惯性集群的有限时间最小能量集体转向问题。我们关注由Cucker--Smale对齐或Morse吸引-排斥相互作用驱动的多智能体系统的平均场表示。我们的目标是使用状态反馈控制，在规定的端点分布（可以是完整的相空间分布（位置和速度）或仅位置边际分布）之间引导集群。

    arXiv:2608.25281v1 Announce Type: cross  Abstract: Paradigmatic interaction models explain how collective behaviors can emerge in complex systems from interactions among the constituent agents. In bio-inspired swarms, however, interactions alone may not suffice to bring the population to a desired aggregate configuration within a prescribed time horizon, as needed in applications ranging from targeted therapy to collective transport and emergency evacuation. In the present work, we consider finite-horizon minimum-energy collective steering for inertial swarms that are subject to stochastic disturbances. We focus on the mean-field representations of these multi-agent systems driven by Cucker--Smale alignment or Morse attraction--repulsion interactions. Our objective is to steer the swarm between prescribed endpoint distributions using a state-feedback control, where the endpoint specifications can be full phase-space distributions (positions and velocities) or position marginals alone. 
    
[^98]: 公共中心几何与能量形式全共形区域的认证径向重建

    Common-Center Geometry and Certified Radial Reconstruction for Energy-Form Full Conformal Regions

    [https://arxiv.org/abs/2608.24964](https://arxiv.org/abs/2608.24964)

    本文证明了在对称性和凸性条件下，能量形式全共形预测区域呈星形，且对于幂距离在β≥1时具有确定性几何性质，同时指出候选评分凸性不足以保证连通性。

    

    本文研究了由经验能量形式成对评分生成的全共形预测（FullCP）区域的几何性质。仅凭候选评分的凸性并不能保证FullCP区域的连通性，即使候选评分是损失函数在其第一个参数上凸的经验平均值。通过直接展开留一评分，发现能量形式评分的每个训练点比较恰好是一个成对不相似性子水平条件。在对称性、常数对角线、对角线下界以及相关Fr\'echet型目标达到的条件下，每个比较区域都包含一个公共最小化器；当比较区域为凸时，非平凡精确共形区域因此关于该点呈星形。对于幂距离$\rho_\beta(x,y)=\|x-y\|^\beta$，当$\beta\ge1$时，这种确定性几何成立，而传统能量评分在$0<\beta<2$时是严格适当的。

    arXiv:2608.24964v1 Announce Type: cross  Abstract: This note studies the geometry of full conformal prediction (FullCP) regions generated by an empirical energy-form pairwise score. Candidate-score convexity alone does not guarantee connected FullCP regions, even when the candidate score is an empirical average of a loss convex in its first argument. Direct expansion of the leave-one-out scores shows that each training-point comparison for the energy-form score is exactly a pairwise-dissimilarity sublevel condition. Under symmetry, a constant diagonal, a diagonal lower bound, and attainment of the associated Fr\'echet-type objective, every comparison region contains a common minimizer; when the comparison regions are convex, the nontrivial exact conformal region is therefore star-shaped about that same point. For power distances $\rho_\beta(x,y)=\|x-y\|^\beta$, this deterministic geometry holds for $\beta\ge1$, while the conventional energy score is strictly proper for $0<\beta<2$. In 
    
[^99]: 重心融合Gromov-Wasserstein平衡用于多重处理下的因果推断

    Barycentric Fused Gromov-Wasserstein Balancing for Causal Inference under Multiple Treatments

    [https://arxiv.org/abs/2608.22024](https://arxiv.org/abs/2608.22024)

    提出CIHSI-Net框架，利用重心融合Gromov-Wasserstein平衡目标实现全局对齐，降低计算复杂度，提升多重处理下因果推断的准确性和效率。

    

    arXiv:2608.22024v1 公告类型：交叉 摘要：在多重同时处理下，从观测数据中估计异质性单一和交互处理效应对于决策至关重要。为减少估计方差，以往研究在每对处理模式之间平衡表示分布。然而，这种成对平衡随处理模式数量呈二次方扩展，并且无法跨模式保持一致的局部邻近结构，从而降低了反事实估计的质量。为解决这些挑战，我们提出了用于异质性单一和交互处理效应因果推断网络（CIHSI-Net），这是一个基于新型重心融合Gromov-Wasserstein平衡（BFG-WB）目标的深度学习框架。BFG-WB将每个处理模式的表示分布与共享的Wasserstein重心对齐，实现全局对齐，同时将计算复杂度从二次方降低。

    arXiv:2608.22024v1 Announce Type: cross  Abstract: Estimating heterogeneous single and interaction treatment effects from observational data under multiple simultaneous treatments is crucial for decision-making. To mitigate estimation variance, previous studies balance representation distributions between every pair of treatment patterns. However, such pairwise balancing scales quadratically with the number of treatment patterns and fails to preserve consistent local proximity structures across patterns, which degrades counterfactual estimation. To address these challenges, we propose the Causal Inference for Heterogeneous Single and Interaction Treatment Effects Network (CIHSI-Net), a deep learning framework built on a novel Barycentric Fused Gromov-Wasserstein Balancing (BFG-WB) objective. BFG-WB aligns the representation distribution of each treatment pattern with a shared Wasserstein barycenter, achieving global alignment while reducing the computational complexity from quadratic t
    
[^100]: 漂移与依赖：基于回放的持续学习中逐层信息论界

    Drift and Dependence: Layer-wise Information-Theoretic Bounds for Replay-Based Continual Learning

    [https://arxiv.org/abs/2608.11690](https://arxiv.org/abs/2608.11690)

    我们提出一个逐层信息论框架，首次将回放式持续学习中的记忆漂移和优化依赖分离，并给出可操作的泛化界分解。

    

    持续学习必须在不遗忘旧任务的情况下吸收新任务，而回放——将一小部分过去样本的缓冲区混入当前训练——是对抗灾难性遗忘最有效的补救措施之一。然而，其泛化行为受到两种耦合效应的影响，现有分析将这些效应折叠为单一假设层面的量：有限记忆将每个过去分布替换为经验代理，而重复重用通过共享优化轨迹将缓冲区、当前数据和最终假设耦合在一起。我们开发了一个逐层信息论框架，在每个深度上分离这些效应。我们的主要结果将期望泛化差距分解为回放引起的表示漂移和优化依赖项，后者进一步解析为稳定性、可塑性、交互和残差耦合组件。两个改进使该框架可操作。一个Wasserstein松弛[...]

    arXiv:2608.11690v1 Announce Type: new  Abstract: Continual learning must absorb new tasks without erasing old ones, and replay---mixing a small buffer of past examples into current training---is among the most effective remedies for catastrophic forgetting. Yet its generalization behavior is shaped by two coupled effects that existing analyses fold into a single hypothesis-level quantity: finite memory replaces each past distribution with an empirical proxy, and repeated reuse couples the buffer, the current data, and the final hypothesis through a shared optimization trajectory. We develop a layer-wise information-theoretic framework that separates these effects at every depth. Our main result decomposes the expected generalization gap into a replay-induced representation drift and an optimization-dependence term, the latter further resolved into stability, plasticity, interaction, and residual-coupling components. Two refinements make the framework operational. A Wasserstein relaxati
    
[^101]: 针对极端事件的生成模型微调：基于CVaR惩罚的Wasserstein梯度流

    Fine-Tuning Generative Models for Extreme Events via CVaR-Penalized Wasserstein Gradient Flows

    [https://arxiv.org/abs/2608.11544](https://arxiv.org/abs/2608.11544)

    提出了一种基于CVaR惩罚的Wasserstein梯度流方法，无需先验知识即可微调生成模型以捕捉重尾分布和极端事件，克服了标准生成器在尾部欠采样时速度消失的局限。

    

    arXiv:2608.11544v1 公告类型：交叉 摘要：我们提出了CVaR惩罚生成粒子算法（CVaR-GPA），这是一种鲁棒、尾部无关的算法，用于微调生成模型以学习重尾分布并捕捉极端事件，无需对目标的尾部特征有任何先验知识或估计。该方法是将Lipschitz正则化的Kullback-Leibler（KL）散度与条件风险价值（CVaR）差异项惩罚相结合的Wasserstein梯度流：Lipschitz正则化的KL散度在目标分布的最小假设下实现鲁棒学习，而CVaR惩罚恢复了在欠采样尾部中过早消失的速度。该惩罚流具有有界但非Lipschitz的速度场，这不同于标准生成器的Lipschitz传输映射（后者保留轻尾源的尾部行为），从而能够向更重尾的目标传输。为了定义这一f...

    arXiv:2608.11544v1 Announce Type: cross  Abstract: We propose CVaR-penalized Generative Particle Algorithm (CVaR-GPA), a robust, tail-agnostic algorithm for fine-tuning generative models to learn heavy-tailed distributions and capture extreme events, requiring no prior knowledge or estimation of the target's tail characteristics. The method is the Wasserstein gradient flow of the Lipschitz-regularized Kullback-Leibler (KL) divergence penalized by a Conditional Value-at-Risk (CVaR) discrepancy term: the Lipschitz-regularized KL divergence enables robust learning under minimal assumptions on the target distribution, while the CVaR penalty restores the velocity that otherwise vanishes prematurely in the under-sampled tails. The penalized flow admits a bounded but non-Lipschitz velocity field. This departs from the Lipschitz transport maps of standard generators, which preserve the tail behavior of a light-tailed source, and enables transport toward heavier-tailed targets. To define this f
    
[^102]: 迭代擦除计数取决于坐标系的选择

    Iterative Erasure Counts Depend on the Choice of Coordinates

    [https://arxiv.org/abs/2608.10566](https://arxiv.org/abs/2608.10566)

    本文证明迭代零空间投影所“擦除”的方向数量（即概念维度计数）并非表示的内在属性，而是依赖于计算投影所选的坐标系；只有将投影度量与探针随坐标系一同变换时，该计数才具有不变性。

    

    迭代零空间投影方法先训练一个线性探针，将探针的方向从表示中移除，然后重复此过程，直到没有任何探针能够成功。被移除方向的数量一直被解读为表示为编码某个概念所使用的维度数量。我们证明这一数量取决于计算投影时所采用的坐标系。一个可逆线性映射能够完整保留表示及所有线性探针中的信息，却可以改变这一计数。对于二维空间中的一维概念，该计数在一个坐标系中为1，在另一个坐标系中则为2。对于权重矩阵通过QR分解被移除的双输出探针，被移除的秩从2变为4；在一个包含二维概念的八维示例中，该计数从2变为8。若将投影度量与探针随坐标系一同变换（例如特征协方差与最小二乘探针），这种对坐标系的依赖性便会消失。

    arXiv:2608.10566v2 Announce Type: replace-cross  Abstract: Iterative nullspace projection trains a linear probe, removes the probe's direction from a representation, and repeats until no probe succeeds. The number of removed directions has been read as the number of dimensions a representation uses for a concept. We show that this number depends on the coordinate system in which the projections are computed. An invertible linear map keeps all the information in a representation and every linear probe, yet it can change the count. For a one-dimensional concept in two dimensions the count is 1 in one coordinate system and 2 in another. For a two-output probe whose weight matrix is removed by QR decomposition, the removed rank goes from 2 to 4, and in an eight-dimensional example with a two-dimensional concept the count goes from 2 to 8. The dependence disappears if both the projection metric and the probe are carried along with the coordinates, as with the feature covariance and a least-
    
[^103]: 基于双图册选择器的二进制细分迭代的神经网络实现

    Neural network realization of binary refinement iterates via a two-chart atlas selector

    [https://arxiv.org/abs/2608.02624](https://arxiv.org/abs/2608.02624)

    该论文提出了一种新的 ReLU 网络构造方法，利用双坐标图册选择器和伴随递归精确实现二进制细分算子的迭代，使得网络宽度固定且所有权重和偏置的界与细分深度无关。

    

    我们考虑具有有限支撑掩码的标量二进制细分算子的迭代。对于每个紧支撑的连续分段线性函数，已知其细分迭代可以由精确的 ReLU 网络实现，该网络具有固定宽度，且深度随细分步数线性增长。我们给出了一种不同的构造，其中所有权重和偏置还可以独立于细分深度而保持有界。细分的通常矩阵表示涉及由输入的二进制数字所决定的不连续选择。我们通过多边形环上的分段线性映射来表示模一倍增，并使用两个重叠的坐标图册，通过伴随递归来计算矩阵乘积。该网络同时存储两个图册中的坐标表示，每个表示仅要求在远离其图册间断点的闭子弧上保持正确。这两个闭子弧覆盖了整个圆。在它们的重叠区域……

    arXiv:2608.02624v2 Announce Type: replace-cross  Abstract: We consider the iterates of scalar binary refinement operators with finitely supported masks. For every compactly supported continuous piecewise linear function, its refinement iterates are known to admit exact ReLU network realizations of fixed width and depth growing linearly with the number of refinement steps. We give a different construction in which all weights and biases can also be bounded independently of the refinement depth.   The usual matrix representation of refinement involves discontinuous choices determined by the binary digits of the input. We represent doubling modulo one by a piecewise linear map on a polygonal loop and use two overlapping coordinate charts to evaluate the product of matrices by an adjoint recursion. The network stores coordinate representations in both charts, each required to be correct on a closed subarc away from its chart discontinuity. The two subarcs cover the circle. On their overlap
    
[^104]: 双机器学习解析法与自助法置信区间：模拟研究及其在城乡肥胖率差异中的应用

    Analytical and Bootstrap Confidence Intervals of Double Machine Learning: Simulation studies and an application to rural-urban difference in obesity prevalence

    [https://arxiv.org/abs/2607.29456](https://arxiv.org/abs/2607.29456)

    本研究通过模拟比较了双机器学习中不同机器学习算法对解析法和自助法置信区间覆盖概率的影响，发现算法选择显著影响方差估计的准确性。

    

    arXiv:2607.29456v2 公告类型：替换交叉 摘要：双机器学习（DML）是一种在各种情境下估计处理效应的流行方法，它允许在保持有效推断的同时，使用广泛的灵活机器学习方法进行干扰参数估计。然而，在实际应用中，研究人员必须在众多机器学习算法中选择干扰模型，而这种选择对DML方差估计的影响尚未得到充分刻画。我们进行了一项全面的模拟研究，比较不同机器学习算法下DML置信区间的覆盖概率。在本研究中，我们比较了（1）由DML理论推导的解析置信区间与（2）自助法置信区间。我们使用了一组学习器，包括普通最小二乘法、LASSO、随机森林、LightGBM和神经网络，在不同数据生成设置下进行测试。我们评估了不同设置下的性能表现。

    arXiv:2607.29456v2 Announce Type: replace-cross  Abstract: Double Machine Learning (DML) is a popular approach for treatment effect estimation in various settings, which allows a wide range of flexible machine learning methods to be used for nuisance parameter estimation while preserving valid inference. In practice, however, applied researchers must choose among many machine learning algorithms for nuisance models, and the impact of this choice on the variance estimation of DML is not well characterized. We conduct a comprehensive simulation study to compare the coverage probability of DML confidence intervals across different machine learning algorithms. In this study, we compare (1) analytical confidence intervals derived by DML theory versus (2) bootstrap confidence interval. We use a set of learners including ordinary least squares, LASSO, Random Forest, LightGBM, and Neural Networks under different data generation settings. We evaluate the performance across difference settings b
    
[^105]: 贝叶斯融合森林：利用随机试验与真实世界数据估计右删失和区间删失生存结局的异质性处理效应

    Bayesian fusion forests for heterogeneous treatment effects on right- and interval-censored survival from randomized and real-world data

    [https://arxiv.org/abs/2607.29295](https://arxiv.org/abs/2607.29295)

    本文提出贝叶斯融合森林，一种结合随机对照试验与真实世界数据的非参数框架，用于估计右删失和区间删失生存结局的异质性处理效应，并通过混杂函数吸收真实世界数据中的混杂偏倚，从而放宽无混杂假设。

    

    我们提出了贝叶斯融合森林，这是一个非参数框架，通过结合随机对照试验与真实世界数据来估计生存结局上的异质性处理效应。该框架能够处理右删失和区间删失的结局。通过假设处理效应在两个数据源之间可迁移，该框架放宽了对真实世界数据的无混杂性假设。我们采用加速失效时间分解对生存时间进行建模，将其分解为共享的基线预后、数据源特定的偏差、处理效应以及混杂函数。混杂函数用于吸收真实世界数据中的混杂偏倚。每个组件均赋予贝叶斯树集成先验。共享的基线预后在数据源之间借力，而偏差则捕捉数据源之间的异质性。分层狄利克雷过程混合以非参数方式对误差分布进行建模。

    arXiv:2607.29295v2 Announce Type: replace-cross  Abstract: We develop the Bayesian fusion forest, a nonparametric framework to estimate heterogeneous treatment effects on survival outcomes by combining a randomized controlled trial and real-world data. We accommodate right- and interval-censored outcomes. The framework relaxes the unconfoundedness assumption on the real-world data by assuming instead that the treatment effect transports across the two sources. We model the survival time with an accelerated failure time decomposition into a shared baseline prognosis, a source-specific deviation, a treatment effect, and a confounding function. The confounding function absorbs the confounding bias in the real-world data. Each component receives a Bayesian tree ensemble prior. The shared baseline prognosis borrows strength across sources, while the deviation captures between-source heterogeneity. A hierarchical Dirichlet process mixture models the error distribution nonparametrically. A si
    
[^106]: 关于回归类问题中相关特征子集与子空间的联合同步学习

    On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems

    [https://arxiv.org/abs/2607.28080](https://arxiv.org/abs/2607.28080)

    该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。

    

    计算或内存中的二次成本限制了高维回归与降维的发展。我们提出熵最优流形回归（EOMR），它联合学习一个共享的特征子集和特定于局部状态的回归子空间。熵正则化的softmax权重平滑地融合局部仿射回归，以建模非线性与非平稳关系。在连续响应推断下，局部秩一足以在紧集上一致逼近任何连续标量响应。对于任意特征子集，EOMR能够逼近最坏情况下的误差下界，即在该特征上取值一致的输入之间的最大响应差的一半。我们证明了K个局部仿射状态能以一致误差O(K^{-2/s})逼近训练期间所选s个特征的平滑函数。在这些坐标下尺度与曲率固定时，该误差界与完整特征空间维度D无关，即使在完整的……（摘要截断）

    arXiv:2607.28080v3 Announce Type: replace-cross  Abstract: Quadratic costs in computation or memory limit high-dimensional regression and dimension reduction. We introduce entropy-optimal manifold regression (EOMR), which jointly learns a shared feature subset and regime-specific regression subspaces. Entropy-regularized softmax weights smoothly blend local affine regressions to model nonlinear and nonstationary relationships. With continuous-response inference, local rank one suffices to approximate any continuous scalar response uniformly on a compact domain. For any feature subset, EOMR can approach the worst-case error floor of half the largest response difference between inputs agreeing on those features. We prove that $K$ local affine regimes approximate smooth functions of the $s$ features selected during training with uniform error $O(K^{-2/s})$. At fixed scale and curvature in those coordinates, the bound is independent of the full feature space dimension $D$, even on the full
    
[^107]: 带噪声响应的鲁棒共形化选择

    Robust Conformalized Selection with Noisy Responses

    [https://arxiv.org/abs/2607.22985](https://arxiv.org/abs/2607.22985)

    提出鲁棒共形化选择（RCS）框架，通过将标签噪声化归为局部协变量偏移问题，在校准响应受污染的情况下仍能实现严格FDR控制的候选筛选，而现有方法在此情形下要么失去FDR控制要么过度保守。

    

    将共形推断与多重检验相结合，能够在严格的错误发现率（FDR）控制下对候选池进行与模型无关的筛选。然而，现有方法通常依赖于干净的校准响应，而这一假设在实践中很少成立。本文研究了校准数据受到污染时的两个代表性问题：识别被正确分类的候选对象，或识别响应值超过特定阈值的候选对象。我们证明了现有方法可能会失去FDR控制，或变得严重保守。为此，我们首先提出了鲁棒共形化选择，这是一个在一般标签污染下实现具有FDR控制的选择性分类的统一框架。RCS的关键洞察在于一种新颖的化归方法：通过对预测类别进行条件化，我们将难以处理的标签噪声转化为局部化的协变量偏移问题，从而实现类分层的协变量……（摘要在此处截断）

    arXiv:2607.22985v2 Announce Type: replace-cross  Abstract: Combining conformal inference with multiple testing enables model-agnostic screening of candidate pools with rigorous false discovery rate (FDR) control. Existing methods, however, typically rely on clean calibration responses, an assumption that rarely holds in practice. In this paper, we study two representative problems under contaminated calibration data: identifying candidates that are correctly classified or have responses exceeding certain values. We demonstrate that existing methods may either lose FDR control or become severely conservative. To this end, we first propose Robust Conformalized Selection (RCS), a unified framework for selective classification with FDR control under general label contamination. The key insight of RCS lies in a novel reduction: by conditioning on predicted classes, we translate the intractable label noise into a localized covariate shift problem, thereby enabling a class-stratified, covaria
    
[^108]: 递归何时成为算法？权重绑定循环Transformer中的收敛选择

    When Does Recurrence Become an Algorithm? Convergence Selection in Weight-Tied Looped Transformers

    [https://arxiv.org/abs/2607.20594](https://arxiv.org/abs/2607.20594)

    该论文发现权重绑定循环Transformer在训练中会形成一条随循环不断推进的线性“计算前沿”，其求解速度与名义训练需求$n/T$近似成比例，且收紧循环预算并继续训练能加速模型的计算进程，从而揭示了循环预算如何将递归转化为算法。

    

    权重共享使Transformer能够在深度上复用计算，但这并未解释训练如何将重复的更新转变为一种迭代过程。我们研究了训练期间的循环预算如何塑造在每位都有闭式目标的序列任务上的计算进程，这些任务涵盖了交换群（$\mathbb{Z}_{60}$）、可解群（$S_4$）和非可解群（$A_5$、$S_5$）的群前缀乘积，以及奇偶性和十进制递增任务。通过模型自身的读出层解码每个中间隐藏状态，揭示出一个连续的已解决前缀，其前沿随循环推进，表现为一条线性计算前沿。在$S_4$上对循环预算进行的八倍范围扫描中，可测量的前沿速度与名义训练需求$n/T$近似成比例，且从相同检查点开始的等权重延续训练使每个收紧循环预算的模型相对于其未改变的孪生模型都获得了加速。状态替换干预表明……（原文摘要在此处截断）

    arXiv:2607.20594v2 Announce Type: replace-cross  Abstract: Weight sharing lets a transformer reuse computation across depth, yet it does not explain how training turns repeated updates into an iterative procedure. We investigate how the loop budget during training shapes computational progress on sequence tasks with closed-form targets at every position, spanning commutative ($\mathbb{Z}_{60}$), solvable ($S_4$), and non-solvable ($A_5, S_5$) group prefix products alongside parity and decimal increment. Decoding each intermediate hidden state through the model's own readout reveals a contiguous solved prefix whose leading edge advances across loops as a linear computation frontier. Across an eightfold sweep of loop budgets on $S_4$, measurable frontier speed scales nearly proportionally with nominal training demand $n/T$, and matched-weight continuation from identical checkpoints accelerates every tightened model relative to its unchanged twin. State-replacement interventions show that
    
[^109]: 随机微分方程的因果图、马尔可夫性质与Do-演算

    Causal Graphs, Markov Properties and Do-calculus for Stochastic Differential Equations

    [https://arxiv.org/abs/2607.12140](https://arxiv.org/abs/2607.12140)

    本文为具有明确因果语义的随机微分方程建立了因果图框架，证明了样本路径层面上的σ-分离马尔可夫性质与do-演算，并为加性噪声SDE（包括循环系统）证明了更强的d-分离马尔可夫性质。

    

    随机微分方程（SDEs）被广泛用于建模连续时间动力系统，但其因果解释尚未得到充分理解。我们考虑配备明确因果语义的因果SDE系统。我们提出了因果SDE系统的可解性条件，使得这些系统具有明确定义的观测分布和干预分布，并且可以被边缘化；同时我们提供了一类满足这些条件的利普希茨半鞅SDE的一般类别。作为核心结果，我们在系统因果图的基础上建立了σ-分离马尔可夫性质和do-演算，其中（条件）独立性和干预是在样本路径层面进行考虑的。对于一类加性噪声SDE，即使系统是循环的，我们也证明了更强的d-分离马尔可夫性质。作为do-演算的推论，我们获得了图的显式因果解释。

    arXiv:2607.12140v3 Announce Type: replace-cross  Abstract: Stochastic differential equations (SDEs) are widely used to model continuous-time dynamical systems, but their causal interpretation is not yet well-understood. We consider systems of causal SDEs that are equipped with an explicit causal semantics. We pose solvability conditions for systems of causal SDEs such that they have well-defined observational and interventional distributions and can be marginalised, and we provide a general class of Lipschitz semimartingale SDEs that satisfies these conditions. As core results we establish the $\sigma$-separation Markov property and the do-calculus in terms of the system's causal graph, where (conditional) independence and interventions are considered on the level of sample paths. For a class of additive-noise SDEs we prove a stronger $d$-separation Markov property, even if the system is cyclic. As a corollary of the do-calculus, we obtain an explicit causal interpretation of the graph
    
[^110]: 预测驱动的主动测试

    Prediction-Powered Active Testing

    [https://arxiv.org/abs/2607.08347](https://arxiv.org/abs/2607.08347)

    该论文提出PPAT框架，将无偏LURE估计器与预测驱动的控制变量相结合，利用黑盒模型预测对损失进行残差化以在保持无偏性的同时降低方差，并推导出相应的采集规则，实现更高效的主动风险估计。

    

    主动测试通过自适应地选择需要标注的测试点，提供了一种标签高效的风险估计方法。然而，现有的估计器未能利用强大黑盒模型所提供的信息丰富的预测，尽管此类预测在标签获取成本高昂的场景中日益普及。为解决这一问题，我们提出了预测驱动的主动测试（PPAT），这是一个新颖的标签高效风险估计框架，它将无偏的LURE估计器与预测驱动的控制变量相结合。PPAT并非将代理预测用作有偏的伪标签，而是利用它们对损失进行残差化处理，在保持无偏性的同时降低方差。除了估计器本身之外，PPAT还改变了应采集哪些点的策略：我们推导了专为降低估计器方差而设计的oracle采集规则和实用的基于代理的采集规则。

    arXiv:2607.08347v2 Announce Type: replace-cross  Abstract: Active testing provides a label-efficient approach to risk estimation by adaptively selecting which test points should be labelled. However, existing estimators fail to exploit the informative predictions of powerful black-box models, even though such predictions are increasingly available in settings where labels remain expensive. To address this, we propose \textbf{Prediction-Powered Active Testing (PPAT)}, a novel label-efficient risk estimation framework that combines the unbiased LURE estimator \citep{farquhar2021statistical} with a prediction-powered control variate. Rather than using proxy predictions as biased pseudo-labels, PPAT uses them to residualise the loss, preserving unbiasedness while reducing variance. Beyond the estimator itself, PPAT also changes which points should be acquired: we derive oracle and practical surrogate-based acquisition rules tailored to reducing the variance of our estimator. Moreover, we e
    
[^111]: 因果ASCEND：高维多组学数据上可扩展的两层因果发现

    Causal ASCEND: Scalable Two-tier Causal Discovery on High Dimensional Multi-omics Data

    [https://arxiv.org/abs/2607.04527](https://arxiv.org/abs/2607.04527)

    ASCEND框架利用已知的两层生物层级结构，通过分治策略和动态更新的祖先条件集，将高维多组学数据的因果发现复杂度从指数级降至多项式时间，实现了基因组规模的因果发现。

    

    生物系统呈现出一种层级结构，其特征是从上游调控因子到下游效应的有向流动。尽管这种排序为因果推断提供了自然的框架，但大多数因果发现和基因调控网络（GRN）方法要么忽略这种分层组织，要么以所有上游变量为条件，这对于高维组学数据来说是不可行的。我们提出了ASCEND（Ancestral Scalable Causal discovEry via iNherited Descent，通过继承式下降的祖先可扩展因果发现），这是一个基于约束的框架，利用已知的两层结构来实现基因组规模的因果发现。ASCEND引入了一种分治策略，为每个下游变量维护动态更新的祖先条件集，大幅减少了所需的条件独立性检验数量，并在传统方法面临指数级爆炸的情况下实现了多项式时间复杂度。通过大量的模拟和真实生物数据验证，我们……

    arXiv:2607.04527v3 Announce Type: replace-cross  Abstract: Biological systems exhibit a hierarchical structure, characterised by directed flow from upstream regulators to downstream effects. Although this ordering provides a natural scaffold for causal inference, most causal discovery and GRN methods either ignore the tiered organisation or condition on all upstream variables, which becomes infeasible for high-dimensional omics data. We present ASCEND (Ancestral Scalable Causal discovEry via iNherited Descent), a constraint-based framework that leverages known two-tiered structure to enable genome-scale causal discovery. ASCEND introduces a divide-and-conquer strategy that maintains dynamically updated ancestral conditioning sets for each downstream variable, dramatically reducing the number of conditional independence tests required, and achieves polynomial-time complexity where traditional approaches face exponential blow-up. Through extensive simulations and real biological data, we
    
[^112]: 多重检验中无需标签的校准

    Calibration without labels in multiple testing

    [https://arxiv.org/abs/2606.19737](https://arxiv.org/abs/2606.19737)

    该论文提出利用有序 p 值间距构建伪标签作为隐藏零假设标签的可观测替代品，从而在真实标签不可见的多重检验中实现事后校准的评估与执行，并揭示传统 p 值和 q 值可能严重失准。

    

    大规模假设检验为对单个假设做出概率性论断提供了基础，例如用于估计局部错误发现率的经验贝叶斯方法。我们研究将校准作为评估此类论断的标准：在被赋予给定零假设概率的假设集合中，零假设为真的比例应当与该概率相符。然而，与传统预测问题不同，在多重检验中真实的零假设标签从未被观测到，这使得校准难以评估或强制执行。为应对这一挑战，我们构建了一组伪标签，其由有序 p 值的间距推导得出，可作为隐藏零假设标签的可观测替代品。这一构造解锁了现有工具，可用于在多重检验中评估和执行事后校准。模拟研究和真实数据分析表明，传统的 p 值和 q 值可能存在严重的校准失准问题。

    arXiv:2606.19737v2 Announce Type: replace-cross  Abstract: Large-scale hypothesis testing provides a basis for making probability claims about individual hypotheses, as in empirical Bayes methods for estimating local false discovery rates. We study calibration as a criterion for evaluating such claims: among hypotheses assigned a given null probability, the null should be true at that rate. Unlike conventional forecasting, however, in multiple testing the true null labels are never observed, making calibration difficult to assess or enforce. We address this challenge by constructing a set of pseudo-labels, derived from the spacings of ordered $p$-values, that serve as observable surrogates for the hidden null labels. Our construction unlocks existing tools for assessing and performing post-hoc calibration in multiple testing. Simulation studies and real-data analyses demonstrate that conventional $p$- and $q$-values can be severely miscalibrated.
    
[^113]: 停止采样器！基于分类器的采样核自适应停止方法

    Stop the Sampler! Classifier-Based Adaptive Stopping for Sampling Kernels

    [https://arxiv.org/abs/2606.16073](https://arxiv.org/abs/2606.16073)

    本文提出将MCMC的轨迹终止作为可学习组件，在非循环GFlowNets理论框架下训练状态依赖的神经分类器来自适应地决定采样轨迹何时停止，并通过细致平衡条件建立了最优分类器与目标密度之间的理论联系，从而缓解了传统MCMC混合缓慢和计算成本高的问题。

    

    从复杂的非归一化概率密度中采样是贝叶斯推断和概率建模中的一项根本性挑战。虽然马尔可夫链蒙特卡罗（MCMC）方法提供了渐近保证，但由于采用固定或手动调节的轨迹长度，它们往往存在混合缓慢和计算成本高昂的问题。在这项工作中，我们提出了一个新颖的框架，将轨迹终止视为采样动态中的一个可学习组件。通过将MCMC纳入非循环生成流网络（GFlowNets）的理论框架，我们训练状态依赖的神经分类器来决定轨迹何时已到达高密度区域并应当终止。我们从理论上通过细致平衡条件建立了最优分类器与目标密度之间的联系，并引入了一种多层次训练方案以促进复杂几何结构中的探索。在各种基准密度上的实验结果表明……（原文摘要在此处截断）

    arXiv:2606.16073v3 Announce Type: replace  Abstract: Sampling from complex, unnormalized probability densities is a fundamental challenge in Bayesian inference and probabilistic modeling. While Markov chain Monte Carlo (MCMC) methods provide asymptotic guarantees, they often suffer from slow mixing and high computational costs due to fixed or manually tuned trajectory lengths. In this work, we propose a novel framework that treats trajectory termination as a learnable component of the sampling dynamics. By framing MCMC within the theory of non-acyclic generative flow networks (GFlowNets), we train state-dependent neural classifiers to decide when a trajectory has reached a high-density region and should terminate. We theoretically establish the connection between optimal classifiers and the target density via detailed balance conditions and introduce a multilevel training scheme to facilitate exploration in complex geometries. Experimental results across various benchmark densities dem
    
[^114]: 基于后验采样的保形语言建模

    Conformal Language Modeling via Posterior Sampling

    [https://arxiv.org/abs/2606.03731](https://arxiv.org/abs/2606.03731)

    该论文提出了一种基于后验采样的保形语言建模方法，通过针对条件序列生成设计的校准程序识别高得分区域，并直接从大语言模型后验的近似分布中采样，从而在生成阶段而非事后过滤阶段控制幻觉，产生更连贯、更有帮助的回复。

    

    大语言模型仍然深受幻觉问题的困扰。近期的工作试图利用基于保形预测的统计技术来抑制幻觉的出现频率，并在理论和实证上均取得了成功。然而，这些方法采用事后处理的方式，将采样过程本身视为不可分割的原子操作，然后再通过“外科手术式”的修改来移除样本中的幻觉内容。这种过滤与生成之间的脱节可能导致生成的样本不连贯、不一致，甚至在模型本身看来也不太可能出现。此外，事后修改无法将概率质量转移到更有用、更有帮助的回复上。为了解决这些问题，我们提出改为从大语言模型后验的近似分布中进行采样，其中条件事件对应于一个经过校准的高得分区域。我们开发了一种针对条件序列生成场景量身定制的校准程序，能够有效地识别该区域……

    arXiv:2606.03731v2 Announce Type: replace  Abstract: Large Language Models remain plagued by hallucinations. Recent work has sought to tame their prevalence using statistical techniques based on conformal prediction, with both theoretical and empirical success. However, these methods operate in a post-hoc fashion, treating the sampling procedure itself as atomic and then surgically altering samples to remove hallucinated claims. This disconnect between filtering and generation can result in samples that are incoherent, inconsistent, or simply unlikely under the model itself. Moreover, post-hoc surgery is unable to shift probability mass towards more useful and helpful responses. To address these issues, we propose to instead sample from approximations to an LLM posterior, where the conditioning event corresponds to a calibrated, high-scoring region. We develop a calibration procedure tailored to the setting of conditional sequential generation that effectively identifies this region an
    
[^115]: 通过精确梯度约减实现可扩展的导数高斯过程

    Scalable Derivative Gaussian Processes via Exact Gradient Reduction

    [https://arxiv.org/abs/2606.02909](https://arxiv.org/abs/2606.02909)

    该论文提出TERA方法，证明与目标-条件点连线方向正交的梯度分量条件独立于目标函数值，从而将每个点的完整梯度精确约减为至多 $m^2$ 个方向导数，并结合Vecchia近似，实现了可扩展且精确的导数高斯过程推断，突破了 $\mathcal{O}(n^3 d^3)$ 的计算瓶颈。

    

    梯度观测可以显著改善高斯过程（GP）代理模型，特别是在函数评估代价高昂的高维场景中。然而，对 $n$ 个函数值以及 $d$ 维空间中 $n$ 个完整梯度进行精确推断时，计算复杂度随联合状态规模呈三次方增长，形成难以处理的 $\mathcal{O}(n^3 d^3)$ 计算瓶颈。我们提出了 TERA，这是一种高度可扩展的导数高斯过程方法，它将针对特定目标的精确梯度约减与 Vecchia 近似相结合。我们证明：对于平稳核，在精确梯度或度量匹配的噪声梯度条件下，与连接目标点和条件点的方向正交的梯度分量在条件上独立于目标函数值；因此，一旦指定大小为 $m$ 的条件集，精确的条件密度便完全由至多 $m^2$ 个方向导数刻画。通过使用这些约减后的量，该方法大幅降低了导数高斯过程的计算成本，同时保持了推断的精确性。

    arXiv:2606.02909v2 Announce Type: replace-cross  Abstract: Gradient observations can substantially improve Gaussian process (GP) surrogates, particularly in high-dimensional settings where function evaluations are expensive. However, exact inference with $n$ function values and $n$ full gradients in $d$ dimensions scales cubically in the joint state size, imposing an intractable $\mathcal{O}(n^3 d^3)$ computational bottleneck. We introduce TERA, a highly scalable derivative GP method that combines target-specific exact gradient reduction with a Vecchia approximation. We prove that for stationary kernels under exact or metric-matched noisy gradients, the gradient components orthogonal to the directions connecting the target and conditioning points are conditionally independent of the target function value; consequently, the exact conditional density is fully characterized by at most $m^2$ directional derivatives once a conditioning set of size $m$ is specified. By using these reduced, d
    
[^116]: 面向多任务的预测驱动推断：应用于AI评估与社会科学研究

    Prediction-Powered Inference Across Many Tasks for AI Evaluation & Social Science Research

    [https://arxiv.org/abs/2605.29249](https://arxiv.org/abs/2605.29249)

    该论文提出多任务预测驱动推断框架，通过利用相关任务间的共享标注数据提升统计效力，解决了传统方法独立处理任务、无法利用跨任务结构的局限。

    

    许多应用场景需要在多个相关任务上进行统计有效的推断，同时每个假设只能使用少量高质量标签。在AI评估中，这些任务可能对应于不同提示词、子群体或假设下的模型行为；在社会科学调查中，它们可能对应于相关问题、不同人群或测量条件。预测驱动推断利用大量但廉价的代理测量来改进基于有限真实标签的推断，但现有常用方法将各任务独立处理，因此无法利用相关任务之间的共享结构。这一局限性在每项任务仅有少量标签可用的情况下尤为突出。为解决这一问题，我们提出了一个多任务预测驱动推断框架，该框架利用来自相关任务的标注数据来提升统计效力，同时保留任务特定的推断能力。

    arXiv:2605.29249v2 Announce Type: replace-cross  Abstract: Many applications require statistically valid inference across many related tasks, while using only a handful of high-quality labels per hypothesis. In AI evaluation, these tasks may correspond to model behaviors across prompts, subgroups, or hypotheses; in social science surveys, they may correspond to related questions, populations, or measurement conditions. Prediction-powered inference (PPI) uses abundant but inexpensive proxy measurements to improve inference from limited, ground-truth labels, but commonly used methods treat tasks independently and therefore fail to exploit shared structure across related tasks. This limitation is especially important in settings where only a small number of labels are available per task. To address this issue, we introduce a multi-task prediction-powered inference framework that uses labeled data from related tasks to improve power while preserving task-specific inference. Our methods exp
    
[^117]: 稀疏特征导致的不对称缩放定律

    Asymmetric Scaling Laws from Sparse Features

    [https://arxiv.org/abs/2605.23591](https://arxiv.org/abs/2605.23591)

    该论文提出稀疏激活下的缩放定律模型，发现测试损失由训练中从未出现的稀有特征主导，导致损失曲线在插值阈值附近出现双下降并由两个不同的缩放指数控制，且在固定计算预算下扩大数据集规模比增加模型容量更优。

    

    我们提出了一个稀疏激活条件下神经缩放定律的模型。在该模型中，测试损失往往由训练输入中从未被观测到的稀有坐标所主导。这一机制引入了稠密模型中不存在的新型瓶颈。我们推导了欠参数化与过参数化两种情形下的渐近总体损失，并证明损失在插值阈值附近（即参数数量恰好足以拟合训练数据之处）呈现出双下降峰，使得损失曲线由两个不同的缩放指数（每种情形各对应一个）所支配，二者之间的差距由稀疏程度决定。此外，我们推导出计算最优前沿，表明在固定计算预算下，增大训练数据集规模优于增加模型容量。我们还分析了梯度下降的动力学行为，并给出了固定步长梯度下降变得不稳定的概率所服从的缩放定律。

    arXiv:2605.23591v2 Announce Type: replace-cross  Abstract: We introduce a model for neural scaling laws under sparse activations. In the model, test loss is often dominated by rare coordinates that are never observed in the training input. This mechanism induces a novel bottleneck absent from dense models. We derive the asymptotic population loss in both the underparameterized and overparameterized regimes, and show that the loss exhibits a double-descent peak near the interpolation threshold---where the number of parameters is just sufficient to fit the training data---resulting in a loss curve governed by two distinct scaling exponents---one for each regime---with a gap determined by the degree of sparsity. Additionally, we derive a compute-optimal frontier that favors increasing dataset size over model capacity under fixed compute budgets. We also analyze gradient-descent dynamics and identify a scaling law for the probability that fixed-step gradient descent becomes unstable. We fu
    
[^118]: 基于价值驱动传输的生成建模

    Generative Modeling by Value-Driven Transport

    [https://arxiv.org/abs/2605.22507](https://arxiv.org/abs/2605.22507)

    该论文提出了一种基于测度传输离散时间随机控制表述的生成建模新框架，通过线性规划对偶理论开发出高效的无仿真原始-对偶算法来计算价值驱动传输策略，该策略能产生可快速稳健采样的平直传输路径，性能优于基于流、扩散或薛定谔桥的最先进方法。

    

    我们提出了一个新的生成建模框架，该框架基于测度传输的离散时间随机控制表述。通过借鉴控制理论中的经典结果，我们将该问题表述为一个线性规划问题，其对偶变量对应于控制问题的最优价值函数，而该价值函数直接编码了最优控制策略。利用这一线性规划表述，我们开发了一种高效的无仿真原始-对偶算法，用于计算近似最优的价值函数以及相应的价值驱动传输策略，这些策略是对真正最优策略的近似。我们证明，训练良好的VDT策略与其他基于流、扩散或薛定谔桥的最先进方法相比具有诸多优越性质：它们能产生平直的传输路径，可以快速且稳健地进行仿真采样，并且可以像基于扩散和流的方法一样以各种相同的方式进行增强。

    arXiv:2605.22507v2 Announce Type: replace  Abstract: We propose a new framework for generative modeling based on a discrete-time stochastic control formulation of measure transport. Adapting classic results from control theory, we formulate our problem as a linear program whose dual variables correspond to the \emph{optimal value function} of the control problem, which directly encodes the optimal control policy. Exploiting this LP formulation, we develop an efficient simulation-free primal-dual algorithm for computing approximately optimal value functions and the associated \emph{value-driven transport} (VDT) policies which approximate the true optimal policy. We show that well-trained VDT policies enjoy numerous favorable properties in comparison with other state-of-the-art methods based on flows, diffusions, or Schr\"odinger bridges: they lead to straight transport paths which can be simulated quickly and robustly, and can be enhanced in all the same ways as diffusion and flow-based
    
[^119]: 分数卡尔曼滤波器

    The Score Kalman Filter

    [https://arxiv.org/abs/2605.16644](https://arxiv.org/abs/2605.16644)

    该论文提出分数卡尔曼滤波器，通过将分数匹配与 Stein 恒等式相结合，完全避免了配分函数的计算，将非线性贝叶斯滤波中的密度重构与矩封闭简化为一次线性方程组求解，大幅降低了高维状态下的计算成本。

    

    非线性贝叶斯滤波的一个核心障碍是如何表示信念分布。基于矩的滤波器通过传播多项式矩并据此重构概率密度来解决这一问题。近期的工作利用最大熵原理来完成预测-更新循环，但每一步都需要计算配分函数及其梯度——二者均为 n 维积分，随着状态维度的增长，其计算代价急剧上升。我们通过将分数匹配与 Stein 恒等式相结合，完全规避了配分函数的计算。在我们的方法中，分数匹配将密度拟合问题归结为一次线性方程组求解，其系数可直接由传播后的矩组装而成。随后，同一组参数驱动 Stein 恒等式在预测阶段封闭矩的层级结构，并在每次贝叶斯更新后恢复后验矩，使得整个预测-更新循环无需任何配分函数的计算。

    arXiv:2605.16644v2 Announce Type: replace-cross  Abstract: A central obstacle in nonlinear Bayesian filtering is representing the belief distribution. Moment-based filters address this by propagating polynomial moments and reconstructing a density from them. Recent work completes the predict-update loop via the maximum-entropy (MaxEnt) principle, but each step requires the partition function and its gradient, both $n$-dimensional integrals that become costly to evaluate as the state dimension grows. We avoid the partition function entirely by combining score matching with Stein's identity. In our setting, score matching reduces the density fit to a single linear solve whose coefficients are assembled directly from the propagated moments. The same parameters then drive Stein's identity to close the moment hierarchy during prediction and to recover posterior moments after each Bayesian update, keeping the full predict-update loop free of partition function evaluation. The resulting Score
    
[^120]: 单指标赌博机的最优遗憾

    Optimal Regret for Single Index Bandits

    [https://arxiv.org/abs/2605.09454](https://arxiv.org/abs/2605.09454)

    本文提出简单的两阶段算法 ZoomSIB-UCB（先用归一化 Stein 估计器估计投影方向），首次为一般非单调奖励函数下的单指标赌博机问题建立了最优遗憾保证，填补了此前最优界为 $\tilde{\mathcal{O}}(T^{3/4})$ 的理论空白。

    

    我们研究了单指标赌博机问题，其中奖励通过一个未知的奖励函数依赖于高维上下文的一个未知一维投影。该模型将线性赌博机和广义线性赌博机扩展到了非参数化设定，在奖励函数事先未知的情况下尤其具有现实意义。尽管对于单调奖励函数已存在最优遗憾保证，但一般的非单调情形仍然知之甚少，目前已知最好的界为 $\tilde{\mathcal{O}}(T^{3/4})$（在奖励函数的标准有界性和 Lipschitz 假设下 [Kang et al., 2025]）。我们通过建立一般单指标赌博机的最优遗憾来填补这一空白。我们提出了一个简单的两阶段算法，即带置信上界的缩放单指标赌博机算法（ZoomSIB-UCB），该算法首先通过归一化的 Stein 估计器来估计投影方向……

    arXiv:2605.09454v4 Announce Type: replace-cross  Abstract: We study the $\textit{single-index bandit}$ problem, where rewards depend on an unknown one-dimensional projection of high-dimensional contexts through an unknown reward function. This model extends linear and generalized linear bandits to a nonparametric setting, and is particularly relevant when the reward function is not known in advance. While optimal regret guarantees are known for monotone reward functions, the general non-monotone case remains poorly understood, with the best known bound being $\tilde{\mathcal{O}}(T^{3/4})$ (under standard boundedness and Lipschitz assumptions on the reward function [Kang et al., 2025]).   We close this gap by establishing the optimal regret for general single-index bandits. We propose a simple two-phase algorithm, namely, Zoomed Single Index Bandit with Upper Confidence Bound ($\texttt{ZoomSIB-UCB}$), that first estimates the projection direction via a normalized Stein estimator, and th
    
[^121]: 不同尾部错误分配下共形预测区间的渐近长度

    Asymptotic length of conformal prediction intervals under different tail allocations

    [https://arxiv.org/abs/2604.25202](https://arxiv.org/abs/2604.25202)

    该论文证明了对于重尾响应数据，在覆盖率趋近于1时，通过最小化拟合区间宽度来重新分配两尾误差，可在无需估计尾部参数的情况下获得一阶最优的校准区间长度，但在固定校准秩下归一化长度具有随机极限。

    

    共形预测能保证覆盖率，但过宽的区间提供的信息有限。针对有界响应的研究通常使用总体分位数来评估区间长度。然而，对于重尾响应（如保险损失和野火规模），极端观测值之间可能相距甚远，因此改变校准秩可能导致区间端点发生显著移动。我们研究在覆盖率趋近于1的过程中，通过在两个尾部之间重新分配误差以缩窄拟合区间，能否在分别校准端点之后真正缩短区间长度。我们考虑上尾正则变化、下尾相当或更轻的分布。当拟合样本和校准样本不断积累尾部观测时，我们证明了在不用校准数据选择的可行分配中，最小化拟合宽度能得到一阶最优的校准区间长度，且无需估计尾部参数。然而，在固定的正校准秩下，即使……（摘要截断），归一化长度仍存在随机极限。

    arXiv:2604.25202v3 Announce Type: replace-cross  Abstract: Conformal prediction guarantees coverage, but wide intervals offer little guidance. Studies of bounded responses assess length using population quantiles. For heavy-tailed responses such as insurance losses and wildfire sizes, however, extreme observations can be far apart, so changing calibration ranks can shift an endpoint substantially. We study whether reallocating error between tails to narrow fitted intervals shortens them after separate endpoint calibration as coverage approaches one. We consider distributions with a regularly varying upper tail and a comparable or lighter lower tail. When fitting and calibration samples accumulate tail observations, we prove that minimizing fitted width gives first-order optimal calibrated length among feasible allocations chosen without calibration data. No tail-parameter estimates are needed. At fixed positive calibration ranks, however, normalized length has a random limit even with 
    
[^122]: 从非配对数据出发的单步生成流：存在性与障碍

    One-Step Generative Flows from Unpaired Data: Existence and Obstructions

    [https://arxiv.org/abs/2604.15439](https://arxiv.org/abs/2604.15439)

    本文刻画了从非配对数据构造可单步精确积分的直线生成流的条件：对任意高斯端点给出显式可计算构造，同时揭示了其存在性的根本障碍，形成高斯与非高斯情形之间的尖锐二分。

    

    我们研究面向生成建模的动态测度输运问题，重点关注通过积分速度场 $v_t(x) = \mathbb{E}[\dot X_t \mid X_t = x]$ 将源测度 $P_0$ 输运到目标测度 $P_1$ 的映射，其中 $X_\bullet = (X_t)_t$ 是满足 $(X_0,X_1)\sim{P_0}\otimes{P_1}$ 的随机过程，$\dot X_t$ 为其时间导数。我们研究 $X_\bullet$ 何时能诱导出“直线流”，即逐点加速度为零、因而可被任何一阶方法精确积分的流。首先，我们通过涉及该过程条件统计量的偏微分方程，给出了直线流的多种刻画。随后，我们证明了在端点独立条件下，直线流呈现一个鲜明的二分性：一方面，我们为任意高斯端点构造了显式且可计算的直线过程；另一方面，我们证明直线过程……（原文摘要在此处截断）

    arXiv:2604.15439v4 Announce Type: replace-cross  Abstract: We study dynamic measure transport for generative modeling, focusing on transport maps that connect a source measure $P_0$ to a target measure $P_1$ by integrating a velocity field of the form $v_t(x) = \mathbb{E}[\dot X_t \mid X_t = x]$, where $X_\bullet = (X_t)_t$ is a stochastic process satisfying $(X_0,X_1)\sim{P_0}\otimes{P_1}$ and $\dot X_t$ is its time derivative. We investigate when $X_\bullet$ induces a \emph{straight-line flow}: a flow whose pointwise acceleration vanishes and is therefore exactly integrable by any first-order method. First, we develop multiple characterizations of straight-line flows in terms of PDEs involving the conditional statistics of the process. Then, we prove that straight-line flows under endpoint independence exhibit a sharp dichotomy. On the one hand, we construct explicit, computable straight-line processes for arbitrary Gaussian endpoints. On the other hand, we show that straight-line pr
    
[^123]: 基于近似Wasserstein梯度流的非单调MAR缺失数据生成建模

    Generative Modeling under Non-Monotone MAR Missingness via Approximate Wasserstein Gradient Flows

    [https://arxiv.org/abs/2604.04567](https://arxiv.org/abs/2604.04567)

    本文提出FLOWGEM方法，通过近似Wasserstein梯度流最小化期望KL散度，为非单调MAR缺失数据提供了一种有原则的完整数据集生成方法。

    

    数据科学中缺失值的普遍存在对任何进一步的分析都构成了重大风险。尽管相关研究众多，但处理一般非单调缺失问题的有原则的非参数方法仍然稀缺。相反，人们常常使用临时的插补方法，而这些方法能否恢复正确的分布仍不清楚。在本文中，我们提出了FLOWGEM，这是一种有原则的迭代方法，用于从随机缺失（MAR）的数据集中生成完整数据集。受忽略最大似然估计量收敛结果的启发，我们的方法在不同缺失模式下最小化观测数据分布与生成样本分布之间的期望Kullback-Leibler（KL）散度。为了最小化KL散度，我们采用相应Wasserstein梯度流的离散化粒子演化，其中速度场被近似…

    arXiv:2604.04567v3 Announce Type: replace-cross  Abstract: The prevalence of missing values in data science poses a substantial risk to any further analyses. Despite a wealth of research, principled nonparametric methods to deal with general non-monotone missingness are still scarce. Instead, ad-hoc imputation methods are often used, for which it remains unclear whether the correct distribution can be recovered. In this paper, we propose FLOWGEM, a principled iterative method for generating a complete dataset from a dataset with values Missing at Random (MAR). Motivated by convergence results of the ignoring maximum likelihood estimator, our approach minimizes the expected Kullback-Leibler (KL) divergence between the observed data distribution and the distribution of the generated sample over different missingness patterns. To minimize the KL divergence, we employ a discretized particle evolution of the corresponding Wasserstein Gradient Flow, where the velocity field is approximated u
    
[^124]: 面向单变量保形回归的CRPS最优分箱方法

    CRPS-Optimal Binning for Univariate Conformal Regression

    [https://arxiv.org/abs/2603.22000](https://arxiv.org/abs/2603.22000)

    提出了一种基于LOO-CRPS最优分箱的非参数、免模型条件分布估计方法，通过动态规划求全局最优分割，并结合CRPS保形预测实现具有有限样本边际覆盖保证的回归预测。

    

    我们提出了一种非参数、无需模型假设的条件分布估计方法，该方法将按协变量排序的观测值划分为若干连续区间（箱），并以箱内经验累积分布函数（CDF）作为预测分布。箱边界的选择以最小化总的留一连续排序概率得分（LOO-CRPS）为目标，该目标具有闭式代价函数，预计算复杂度为 O(n² log n)，存储开销为 O(n²)；全局最优的 K 分割可通过动态规划在 O(n²K) 时间内求得。我们通过对测试CRPS进行 K 折交叉验证来选择 K，得到一个具有明确最小值的U型准则。在选定 K* 并基于全量数据拟合分割后，我们以CRPS作为非一致性得分构建保形预测集，该预测集在任何给定水平 ε 下均具有有限样本边际覆盖保证。该保形预测方法是直推式的且数据高效的，因为（摘要在此处截断）

    arXiv:2603.22000v4 Announce Type: replace  Abstract: We propose a non-parametric, model-free method for conditional distribution estimation based on partitioning covariate-sorted observations into contiguous bins and using the within-bin empirical CDF as the predictive distribution. Bin boundaries are chosen to minimise the total leave-one-out Continuous Ranked Probability Score (LOO-CRPS), which admits a closed-form cost function with $O(n^2 \log n)$ precomputation and $O(n^2)$ storage; the globally optimal $K$-partition is recovered by a dynamic programme in $O(n^2 K)$ time. We select $K$ by $K$-fold cross-validation of test CRPS, which yields a U-shaped criterion with a well-defined minimum. Having selected $K^*$ and fitted the full-data partition, we form a conformal prediction set based on CRPS as the nonconformity score, which carries a finite-sample marginal coverage guarantee at any prescribed level $\varepsilon$. The conformal prediction is transductive and data-efficient, as 
    
[^125]: 广义线性上下文老虎机的洗牌与联合差分隐私

    Shuffle and Joint Differential Privacy for Generalized Linear Contextual Bandits

    [https://arxiv.org/abs/2602.00417](https://arxiv.org/abs/2602.00417)

    本文首次提出了在洗牌差分隐私和联合差分隐私下的广义线性上下文老虎机算法，通过隐私凸优化和隐私化分布式最优设计等技术，解决了非线性奖励模型在隐私保护方面的新挑战。

    

    我们提出了在洗牌差分隐私和联合差分隐私下用于广义线性上下文老虎机的首个算法。尽管先前关于隐私上下文老虎机的工作仅限于线性奖励模型（该类模型存在闭式估计器），但广义线性模型（GLMs）带来了根本性的新挑战：不存在闭式估计器，需要隐私凸优化；隐私必须在多个不断演进的设计矩阵上进行追踪；分布式最优设计需要被隐私化处理，且优化误差必须显式地纳入遗憾分析中。我们在两种隐私模型和上下文设置下应对这些挑战。对于随机上下文，我们设计了一个使用隐私学习的分布式设计的洗牌差分隐私算法，其主要遗憾项为 $\widetilde O\bigl(d\sqrt{T\log T/\kappa^\ast}+\sqrt{T/(\kappa^\ast\varepsilon)}\,\bigr(d\sqrt{\log T}+d^{3/4}(\log T)^{3/4}...

    arXiv:2602.00417v3 Announce Type: replace-cross  Abstract: We present the first algorithms for generalized linear contextual bandits under shuffle differential privacy and joint differential privacy. While prior work on private contextual bandits has been restricted to linear reward models---which admit closed-form estimators---generalized linear models (GLMs) pose fundamental new challenges: no closed-form estimator exists, requiring private convex optimization; privacy must be tracked across multiple evolving design matrices; distributional optimal design needs to be privatized and optimization error must be explicitly incorporated into regret analysis.   We address these challenges under two privacy models and context settings. For stochastic contexts, we design a shuffle-DP algorithm using a privately learned distributional design. Its leading regret term is $\widetilde O\bigl(d\sqrt{T\log T/\kappa^\ast}+\sqrt{T/(\kappa^\ast\varepsilon)}\,\bigl(d\sqrt{\log T}+d^{3/4}(\log T)^{3/4}\
    
[^126]: 球面上的谱扩散模型

    Spectral Diffusion Models on the Sphere

    [https://arxiv.org/abs/2601.20498](https://arxiv.org/abs/2601.20498)

    该论文提出了一种直接定义在带限超插值函数球面调和系数上的谱扩散建模框架，并证明球面离散傅里叶变换可将空间布朗运动映射为具有显式非对角协方差的约束高斯过程，从而在谱域中建立前向与反向时间的随机微分方程。

    

    扩散模型通过随机微分方程和时间反演动力学为生成建模提供了一个有原则的框架。然而，将谱扩散方法扩展到球面数据会引发与采样的调和表示及其诱导协方差相关的非平凡的几何与随机问题。在这项工作中，我们将球面数据建模为具有Sobolev正则性的随机函数，并通过求积网格上的有限个样本进行观测，进而开发了一个直接定义在其带限超插值函数的球面调和系数上的扩散建模框架。我们证明了球面离散傅里叶变换将空间布朗运动映射为频域中一个具有显式的、通常为非对角协方差的约束高斯过程，由此在谱域中诱导出相应的前向和反向时间随机微分方程。随后我们展示了如何……

    arXiv:2601.20498v3 Announce Type: replace-cross  Abstract: Diffusion models provide a principled framework for generative modeling via stochastic differential equations and time-reversed dynamics. However, extending spectral diffusion approaches to spherical data raises nontrivial geometric and stochastic issues associated with the sampled harmonic representation and its induced covariance. In this work, we model spherical data as random functions with Sobolev regularity, observed through finitely many samples on a quadrature grid, and develop a diffusion modeling framework defined directly on the spherical harmonic coefficients of their band-limited hyperinterpolant. We show that the spherical discrete Fourier transform maps spatial Brownian motion to a constrained Gaussian process in the frequency domain with an explicit, generally non-diagonal covariance, which induces corresponding forward- and reverse-time stochastic differential equations in the spectral domain. We then show how 
    
[^127]: CM-JIVNet：基于注意力的多层脑网络变分联合-个体学习

    CM-JIVNet: Attention-Based Variational Joint-Individual Learning for Multilayer Brain Networks

    [https://arxiv.org/abs/2601.17073](https://arxiv.org/abs/2601.17073)

    提出CM-JIVNet生成模型，将配对的脑结构连接与功能连接数据分解为联合成分和各模态个体成分，并借助注意力机制与门控融合实现多层脑网络的表示学习。

    

    具有共享节点集但边类型不同的多层网络在许多领域都很常见。一个关键挑战是学习能够将层间共享的变化与各层特有的变化分离开来的表示，这对于模型可解释性以及预测缺失层等任务非常重要。在脑连接组学中，结构连接（SC）和功能连接（FC）构成了一个具有非线性和异质耦合的对齐双层网络。我们提出了跨模态联合-个体变分网络（CM-JIVNet），这是一种生成模型，可将配对的SC-FC数据分解为三个潜在成分：（i）联合成分，（ii）SC个体成分，以及（iii）FC个体成分。CM-JIVNet对模态特定的潜在变量应用注意力机制，并使用门控融合来形成融合表示。解码器路由和后验正则化强制实现联合-个体分离，同时注意力……（摘要此处截断）

    arXiv:2601.17073v2 Announce Type: replace  Abstract: Multilayer networks with a shared node set but different edge types are common in many domains. A key challenge is to learn representations that separate variation shared across layers from variation specific to each layer, which is important for interpretation and for tasks such as predicting a missing layer. In brain connectomics, structural connectivity (SC) and functional connectivity (FC) form an aligned two-layer network with nonlinear and heterogeneous coupling. We propose the Cross-Modal Joint-Individual Variational Network (CM-JIVNet), a generative model that decomposes paired SC-FC data into three latent components: (i) a joint component, (ii) an SC-individual component, and (iii) an FC-individual component. CM-JIVNet applies attention to modality-specific latent variables and uses gated fusion to form a fused representation. Decoder routing and posterior regularization impose the joint-individual separation, while attentio
    
[^128]: 基于变分稳定的Doob匹配实现扩散模型的推理时对齐

    Inference-time alignment for diffusion models via variationally stable Doob's matching

    [https://arxiv.org/abs/2601.06514](https://arxiv.org/abs/2601.06514)

    该论文提出了基于Doob's h-变换的变分稳定Doob匹配框架，通过梯度正则化回归同时估计h函数及其梯度，实现了扩散模型推理时引导的一致估计，并提供了非渐近收敛速率的理论保证。

    

    扩散模型的推理时对齐旨在将预训练的参考扩散模型调整至目标分布，而无需重新训练参考得分网络，从而在推理阶段保持参考模型的生成能力，同时施加期望的性质。实现这种对齐的核心机制是引导，其通过额外的漂移项来修改采样动力学。在这项工作中，我们提出了变分稳定Doob匹配，这是一个基于Doob's h-变换的可证明引导估计的新框架。我们的方法将引导表述为底层Doob's h函数对数的梯度，并采用梯度正则化回归同时估计h函数及其梯度，从而得到引导的一致估计器。在理论方面，我们为估计的引导建立了非渐近收敛速率。此外……

    arXiv:2601.06514v4 Announce Type: replace-cross  Abstract: Inference-time alignment for diffusion models aims to adapt a pre-trained reference diffusion model toward a target distribution without retraining the reference score network, thereby preserving the generative capacity of the reference model while enforcing desired properties at inference time. A central mechanism for achieving such alignment is guidance, which modifies the sampling dynamics through an additional drift term. In this work, we introduce Variationally Stable Doob's Matching, a novel framework for provable guidance estimation grounded in Doob's $h$-transform. Our approach formulates guidance as the gradient of the logarithm of an underlying Doob's $h$-function and employs gradient-regularized regression to simultaneously estimate both the $h$-function and its gradient, resulting in a consistent estimator of the guidance. Theoretically, we establish non-asymptotic convergence rates for the estimated guidance. Moreo
    
[^129]: 连续治疗效应与加性工具变量的双重机器学习估计

    Double Machine Learning of Continuous Treatment Effects with Additive Instrumental Variables

    [https://arxiv.org/abs/2601.01471](https://arxiv.org/abs/2601.01471)

    本文提出了一种利用工具变量和去偏机器学习的新框架，通过局部覆盖治疗空间来识别连续治疗的平均剂量反应函数，从而有效缓解未观测混杂带来的偏差。

    

    arXiv:2601.01471v3 公告类型：替换-交叉 摘要：估计连续治疗变量的因果效应是实践中的常见问题，例如研究平均剂量反应函数。经典分析通常假设所有混杂因素都被完全观测到，而在实际应用中，未观测混杂因素往往持续存在。在本文中，我们提出了一种新颖的框架，利用工具变量来识别平均剂量反应函数，从而减轻由未观测混杂因素引起的偏差。我们引入了均匀正则加权函数的概念，并考虑用有限个开集覆盖治疗空间。在每个开集上，这样的加权函数存在，使我们能够在相应区域内局部识别平均剂量反应函数。在估计方面，我们提出了一种增强的逆概率加权得分，用于带有工具变量的连续治疗，并基于去偏机器学习方法。

    arXiv:2601.01471v3 Announce Type: replace-cross  Abstract: Estimating causal effects of continuous treatments is a common problem in practice, for example, in studying average dose-response functions. Classical analyses typically assume that all confounders are fully observed, whereas in real-world applications, unmeasured confounding often persists. In this article, we propose a novel framework for the identification of average dose-response functions using instrumental variables, thereby mitigating bias induced by unobserved confounders. We introduce the concept of a uniform regular weighting function and consider covering the treatment space with a finite collection of open sets. On each of these sets, such a weighting function exists, allowing us to identify the average dose-response function locally within the corresponding region. For estimation, we propose an augmented inverse probability weighted score for continuous treatments with instrumental variables under a debiased machi
    
[^130]: 学习表征的 Le Cam 亏缺：证书、精度偏移下的不变性与似然推断

    Le Cam Deficiency for Learned Representations: Certificates, Invariance under Precision Shift, and Likelihood Inference

    [https://arxiv.org/abs/2512.22638](https://arxiv.org/abs/2512.22638)

    本文为学习表征的 Le Cam 亏缺提供了可计算证书：证明连续数据上确定性编码器的条件散度必为无穷，给出期望保守的混合散度蒙特卡洛估计量以及高斯实验协方差差异下线性映射不变性的精确等价刻画，并据此得到状态预测瓶颈 0.29 的上界与重构最优瓶颈 0.50 的下界。

    

    我们研究了学习表征的三种目标对 Le Cam 亏缺意味着什么，Le Cam 亏缺是指用参数无关的核从表征模拟原始数据实验时的最坏情况总变差误差。首先，我们区分了重构损失与能够认证固定解码器误差的散度。对于连续数据上的确定性编码器，条件散度是无穷大的，即使对充分统计量也是如此。我们给出了混合散度的一个在期望意义上保守的蒙特卡洛估计量。在拟合编码器的仿真实验中，所得程序为状态预测瓶颈给出了 0.29 的上界，而单独的下界则为重构最优瓶颈给出了 0.50。其次，对于协方差不同的高斯实验，线性映射 A 的精确逐参数不变性等价于 A(Σ_T−Σ_S)A^T=0。一个确定的协方差差……

    arXiv:2512.22638v2 Announce Type: replace-cross  Abstract: We study what three objectives for learned representations imply about Le Cam deficiency, the worst-case total-variation error of simulating the raw-data experiment from the representation with a parameter-independent kernel. First, we distinguish reconstruction loss from the divergences that certify the error of a fixed decoder. The conditional divergence is infinite for deterministic encoders on continuous data, even for sufficient statistics. We give a Monte Carlo estimator of the mixture divergence that is conservative in expectation. In a simulation with fitted encoders, the resulting procedure gives an upper bound of 0.29 for a state-predictive bottleneck, while a separate lower bound gives 0.50 for the reconstruction-optimal bottleneck.   Second, for Gaussian experiments that differ in covariance, exact parameter-wise invariance of a linear map $A$ is equivalent to $A(\Sigma_T-\Sigma_S)A^\top=0$. A definite covariance di
    
[^131]: xtdml：R语言中用于含固定效应的静态面板数据模型的双机器学习估计

    xtdml: Double Machine Learning Estimation to Static Panel Data Models with Fixed Effects in R

    [https://arxiv.org/abs/2512.15965](https://arxiv.org/abs/2512.15965)

    本文介绍了R软件包xtdml，为具有低维固定效应和高维混淆变量的部分线性面板回归模型实现了双机器学习估计方法。

    

    双机器学习方法将机器学习的预测能力与统计估计相结合，以对感兴趣的结构参数进行推断。本文介绍了R软件包`xtdml`，该软件包实现了由Clarke和Polselli（2025）提出的、针对具有低维固定效应和高维混淆变量的部分线性面板回归模型的DML方法。该软件包提供以下功能：(a) 使用来自`mlr3`生态系统的机器学习算法学习干扰函数，(b) 通过一阶差分变换、组内变换或相关随机效应来处理不可观测的个体异质性，(c) 通过最小-最大归一化和多项式展开对协变量进行变换以提升学习性能。我们通过模拟数据和真实纵向数据展示了`xtdml`的使用。

    arXiv:2512.15965v2 Announce Type: replace  Abstract: The double machine learning (DML) method combines the predictive power of machine learning with statistical estimation to conduct inference about the structural parameter of interest. This paper presents the R package `xtdml`, which implements DML methods for partially linear panel regression models with low-dimensional fixed effects, high-dimensional confounding variables, proposed by Clarke and Polselli (2025). The package provides functionalities to: (a) learn nuisance functions with machine learning algorithms from the `mlr3` ecosystem, (b) handle unobserved individual heterogeneity choosing among first-difference transformation, within-group transformation, and correlated random effects, (c) transform the covariates with min-max normalization and polynomial expansion to improve learning performance. We showcase the use of `xtdml` with both simulated and real longitudinal data.
    
[^132]: 面向以对象为中心动力学的软几何归纳偏置

    Soft Geometric Inductive Bias for Object Centric Dynamics

    [https://arxiv.org/abs/2512.15493](https://arxiv.org/abs/2512.15493)

    该论文提出了一种以 Clifford 多重向量和几何积为核心的软几何归纳偏置 Transformer 架构，在保持对近似对称性动力学灵活建模的同时，实现了比无结构和等变基线更低的预测误差与更高的样本效率。

    

    我们提出了一种具有软几何归纳偏置的、用于以对象为中心世界模型的 Transformer 架构。对象状态被表示为 Clifford 多重向量，该架构利用几何积来学习交互作用，同时保留了对具有近似对称性的动力学进行建模的灵活性。我们在二维刚体动力学、三维带电粒子系统以及真实世界驾驶轨迹上评估了我们的模型。与无结构基线和等变基线相比，我们的软 Clifford Transformer 在对称性被破坏时实现了更低的 rollout 误差。我们还证明，即使在对称性未被破坏的情况下，该架构也比基线方法更具样本效率。在 Waymo Open Motion Dataset 上，当训练数据有限时，该模型比参数量相当的标准 Transformer 实现了更低的位移误差。

    arXiv:2512.15493v3 Announce Type: replace-cross  Abstract: We introduce a transformer architecture for object-centric world models with a soft geometric inductive bias. Object states are represented as Clifford multivectors and the architecture uses the geometric product to learn interactions, retaining the flexibility to model dynamics with approximate symmetry. We evaluate our models on 2D rigid-body dynamics, 3D charged-particle systems, and real-world driving trajectories. Compared with unstructured and equivariant baselines, our soft Clifford transformer achieves lower rollout error when symmetry is broken. We also show that the architecture can be more sample-efficient than baselines, even with unbroken symmetry. On the Waymo Open Motion Dataset, the model achieves lower displacement error than a parameter-matched standard transformer when training data are limited.
    
[^133]: 面向有序表示学习的特征函数提取

    Eigenfunction Extraction for Ordered Representation Learning

    [https://arxiv.org/abs/2510.24672](https://arxiv.org/abs/2510.24672)

    该论文提出了一个提取有序且可辨识特征函数作为表示坐标的通用框架，统一了瑞利商优化与低秩近似（分别对应非对比学习和对比学习），解决了简洁表示中应保留哪些坐标的问题。

    

    表示学习的最新进展表明，广泛使用的目标函数隐式地恢复了由输入与其上下文之间的关系所诱导的上下文核的主特征空间。这使得单个特征函数及其顺序无法确定，从而不清楚在简洁表示中应保留哪些坐标。我们提出了一个通用框架，用于提取有序且可辨识的特征函数作为表示坐标。该框架涵盖了标准的瑞利商优化和低秩近似，它们分别与非对比学习和对比学习相关联。无论采用哪种目标函数，有序特征函数都可以在训练过程中通过嵌套方式恢复，或在训练之后通过对预训练编码器的特征应用瑞利-里茨（Rayleigh–Ritz）方法来恢复。我们的主要理论结果表明，带有修正正交性约束的单一联合瑞利商目标可以指导……（原文摘要在此处截断）

    arXiv:2510.24672v2 Announce Type: replace  Abstract: Recent advances in representation learning reveal that widely used objectives implicitly recover the leading eigenspaces of a contextual kernel induced by the relationship between inputs and their contexts. This leaves the individual eigenfunctions and their order undetermined, making it unclear which coordinates to retain in a parsimonious representation. We propose a general framework to extract ordered and identifiable eigenfunctions as representation coordinates. The framework encompasses standard Rayleigh quotient optimization and low-rank approximation, which connect to non-contrastive and contrastive learning, respectively. With either objective, ordered eigenfunctions can be recovered by nesting during training or afterward by applying Rayleigh--Ritz procedure to a pretrained encoder's features. Our main theoretical result shows that a single joint Rayleigh quotient objective with modified orthogonality constraints can direct
    
[^134]: 迈向更鲁棒的分位数保形超参数优化

    Toward More Robust Quantile Conformal Hyperparameter Optimization

    [https://arxiv.org/abs/2509.17051](https://arxiv.org/abs/2509.17051)

    本研究通过建立更清晰的保形保证、将代理架构扩展至线性和集成估计器、提出期望改进（EI）的离散化近似并进行广泛的敏感性分析，系统提升了保形化分位数超参数优化（CQHPO）的鲁棒性，并发现保形化的收益高度依赖于采集函数的选择。

    

    现有关于保形化分位数回归（CQR）在超参数优化（以下简称CQHPO）中的研究，对于顺序采样下保形校准的益处或有效性所提供的证据有限，且仅探索了较窄范围的代理模型架构、采集函数和实现参数。本研究更清晰地建立了保形保证，稳健地基准测试了自适应与非自适应保形区间对校准和搜索性能的影响，将CQHPO架构扩展至线性和集成估计器，提出了期望改进的离散化近似以拓宽采集函数的选择范围，并对CQHPO的设计参数与失效模式进行了广泛的敏感性分析。我们发现保形化的收益高度依赖于采集函数的选择，并识别出了优于现有方法的架构与采集函数组合。

    arXiv:2509.17051v2 Announce Type: replace  Abstract: Existing work on Conformalized Quantile Regression (CQR) in hyperparameter optimization (hereafter referred to as CQHPO) provides limited evidence for the benefits or validity of conformal calibration under sequential sampling and explores only a narrow range of surrogate architectures, acquisition functions, and implementation parameters. This study more clearly establishes conformal guarantees, robustly benchmarks the impact of adaptive and non-adaptive conformal intervals on calibration and search performance, expands CQHPO architectures to include linear and ensemble estimators, proposes a discretized approximation of Expected Improvement (EI) to broaden acquisition options and performs extensive sensitivity analyses on CQHPO design parameters and failure modes. We find conformalization benefit is highly dependent on choice of acquisition function, identify combinations of architectures and acquisition functions that outperform e
    
[^135]: 模型误设定下M-估计量的自适应离策略推断

    Adaptive Off-Policy Inference for M-Estimators Under Model Misspecification

    [https://arxiv.org/abs/2509.14218](https://arxiv.org/abs/2509.14218)

    该论文提出了一种新的离策略统计推断方法，通过在平稳评估策略上定义投影解，实现了对自适应收集的老虎机数据中可能误设定模型下M-估计量的有效推断。

    

    当数据以自适应方式收集时（例如在老虎机算法中），经典统计方法（如普通最小二乘法和M-估计）往往无法实现渐近正态性。尽管近期的系列研究对经典方法进行了改进，以确保对自适应收集的数据进行有效推断，但其中大多数工作都假设模型是正确设定的。模型误设定的情形带来了独特的挑战，因为感兴趣的参数本身在非平稳的奖励分布上可能无法被良好定义。因此，我们研究了自适应环境下的离策略推断问题，并在平稳的评估策略上独特地定义了一个投影解。我们的方法为使用自适应收集的老虎机数据且工作模型可能存在误设定的M-估计量提供了有效的统计推断。我们方法的一个关键要素是使用灵活的方法来稳定……

    arXiv:2509.14218v3 Announce Type: replace-cross  Abstract: When data are collected adaptively, such as in bandit algorithms, classical statistical approaches such as ordinary least squares and $M$-estimation will often fail to achieve asymptotic normality. Although recent lines of work have modified the classical approaches to ensure valid inference on adaptively collected data, most of these works assume that the model is correctly specified. The misspecified setting poses unique challenges because the parameter of interest itself may not be well-defined over a non-stationary distribution of rewards. We therefore tackle the problem of \emph{off-policy} inference in adaptive settings, where we uniquely define a projected solution over a stationary evaluation policy. Our method provides valid inference for $M$-estimators that use adaptively collected bandit data with a possibly misspecified working model. A key ingredient in our approach is the use of flexible approaches to stabilize th
    
[^136]: 跨世界假设与个体处理效应预测区间的精细化

    Cross-World Assumption and Refining Prediction Intervals for Individual Treatment Effects

    [https://arxiv.org/abs/2507.12581](https://arxiv.org/abs/2507.12581)

    本文通过引入描述潜在结果间依赖关系的跨世界相关参数ρ(x)，在ITE根本不可识别的限制下，为个体处理效应构建更精细、可靠且能反映个体异质性不确定性的预测区间。

    

    尽管平均处理效应（ATE）和条件平均处理效应（CATE）能够提供有价值的总体和子群体层面的摘要信息，但它们无法刻画个体层面的不确定性。对于高风险决策而言，个体处理效应（ITE）的估计必须伴随有效的预测区间，以反映异质性和特定单元的不确定性。然而，ITE在根本上的不可识别性限制了获得精确可靠个体层面不确定性估计的能力。为应对这一挑战，我们研究了跨世界相关参数 ρ(x) = cor(Y(1), Y(0) | X = x) 的作用，该参数描述了在具有独立同分布单元的Neyman-Rubin超总体模型中，给定协变量后潜在结果之间的依赖关系。尽管 ρ 在根本上不可识别，但在许多现实应用中，它仍然可以被界定或近似估计……

    arXiv:2507.12581v3 Announce Type: replace-cross  Abstract: While average treatment effects (ATE) and conditional average treatment effects (CATE) provide valuable population- and subgroup-level summaries, they fail to capture uncertainty at the individual level. For high-stakes decision-making, individual treatment effect (ITE) estimates must be accompanied by valid prediction intervals that reflect heterogeneity and unit-specific uncertainty. However, the fundamental unidentifiability of ITEs limits the ability to derive precise and reliable individual-level uncertainty estimates. To address this challenge, we investigate the role of a cross-world correlation parameter, $ \rho(x) = \text{cor}\big(Y(1), Y(0) \mid X = x\big) $, which describes the dependence between potential outcomes, given covariates, in the Neyman-Rubin super-population model with i.i.d. units. Although $ \rho $ is fundamentally unidentifiable, in many real-world applications it can still be bounded or approximately 
    
[^137]: 排名问题的无假设稳定性

    Assumption-free stability for ranking problems

    [https://arxiv.org/abs/2506.02257](https://arxiv.org/abs/2506.02257)

    本文针对排名问题提出了一个无需任何分离假设的新型算法稳定性框架，解决了评分相近项目导致排名估计不稳定的难题。

    

    在本工作中，我们考虑有限候选集中的排名问题：例如，从较大的候选列表中选出前 $k$ 个项目，或者获得集合中所有项目的完整排名。这类问题往往是不稳定的，也就是说，从含噪数据中估计排名可能会对微小扰动表现出高度敏感性。具体而言，如果我们利用数据为每个项目提供评分（例如，通过汇总用户样本的偏好数据），那么对于评分相近的两个项目，数据的微小波动就可能改变它们之间的相对排名。许多现有的排名问题理论结果都假设了一个分离条件来规避这一挑战，但现实世界的数据通常包含评分近似持平的项目，这限制了现有理论的适用性。为解决这一空白，我们为排名问题开发了一种新的算法稳定性框架，并提出了两种新颖的方法……

    arXiv:2506.02257v2 Announce Type: replace-cross  Abstract: In this work, we consider ranking problems among a finite set of candidates: for instance, selecting the top-$k$ items among a larger list of candidates or obtaining the full ranking of all items in the set. These problems are often unstable, in the sense that estimating a ranking from noisy data can exhibit high sensitivity to small perturbations. Concretely, if we use data to provide a score for each item (say, by aggregating preference data over a sample of users), then for two items with similar scores, small fluctuations in the data can alter the relative ranking of those items. Many existing theoretical results for ranking problems assume a separation condition to avoid this challenge, but real-world data often contains items whose scores are approximately tied, limiting the applicability of existing theory. To address this gap, we develop a new algorithmic stability framework for ranking problems, and propose two novel r
    
[^138]: 关于贝叶斯主成分分析中坐标上升变分推断（CAVI）的收敛性研究

    On the convergence of CAVI for Bayesian PCA

    [https://arxiv.org/abs/2505.16145](https://arxiv.org/abs/2505.16145)

    本文针对贝叶斯主成分分析这一复杂、高维且不可辨识的模型，首次为坐标上升变分推断（CAVI）算法提供了收敛性的理论分析，填补了该流行降维工具理论性质研究的空白。

    

    坐标上升变分推断（CAVI）是可扩展近似贝叶斯推断的标准工具，然而其理论性质尚未得到充分理解。近来，一系列在特定情形下刻画其理论性质的研究开始出现。我们通过为贝叶斯主成分分析（一种流行的概率降维工具）的CAVI提供理论分析，为这一研究方向做出了贡献。该分析具有挑战性，因为该模型复杂、高维且不可辨识，其后验密度呈现多峰且非对数凹的特性。

    arXiv:2505.16145v2 Announce Type: replace-cross  Abstract: Coordinate ascent variational inference (CAVI) is a standard tool for scalable approximate Bayesian inference, yet its theoretical properties are not well understood. Recently, a line of research characterizing its theoretical properties in specific cases has emerged. We contribute to this line of research by providing a theoretical analysis of CAVI for Bayesian principal component analysis, a popular probabilistic dimension reduction tool. The analysis is challenging as the model is complex, high-dimensional and non-identifiable, with a multimodal and non-log-concave posterior density.
    
[^139]: 关于幂一次序贯检验停止时间的紧致下界与上界

    On Stopping Times of Power-one Sequential Tests: Tight Lower and Upper Bounds

    [https://arxiv.org/abs/2504.19952](https://arxiv.org/abs/2504.19952)

    本文提出了两个适用于任意复合假设检验的通用停止时间下界，覆盖Wald和Farrell两种设定，无需主导测度，显著推广了现有理论。

    

    arXiv:2504.19952v2 公告类型：替换-交叉 摘要：我们提出了两个关于任意复合零假设$\mathcal P$与备择假设$\mathcal Q$之间序贯检验停止时间的通用下界。第一个下界适用于“Wald设定”，即当固定备择假设$Q \in \mathcal Q$时，第一类错误水平$\alpha$趋近于零，该下界等于$\log(1/\alpha)$除以$\mathcal P$与$Q$之间的某个特定infimum KL散度，记为$\operatorname{KL_{inf}}$。第二个下界适用于“Farrell设定”，即当$\alpha$固定且$\operatorname{KL_{inf}}$沿着一系列备择假设趋近于零时，该序列所需的期望样本量至少为$\operatorname{KL^{-1}_{inf}} \log \log \operatorname{KL^{-1}_{inf}}$量级。我们的主要贡献在于这些下界的通用性，它们适用于非参数、复合设定，无需主导参考测度，从而显著推广了现有结果。

    arXiv:2504.19952v2 Announce Type: replace-cross  Abstract: We present two general lower bounds for stopping times of sequential tests between arbitrary composite nulls $\mathcal P$ and alternatives $\mathcal Q$. The first lower bound is for the ``Wald setting'' where the type-1 error level $\alpha$ approaches zero for a fixed alternative $Q \in \mathcal Q$, and equals $\log(1/\alpha)$ divided by a certain infimum KL divergence between $\mathcal P$ and $Q$, termed $\operatorname{KL_{inf}}$. The second lower bound applies to the ``Farrell setting'', where $\alpha$ is fixed and $\operatorname{KL_{inf}}$ approaches $0$ along a sequence of alternatives such that the required expected sample size along that sequence is of order at least $\operatorname{KL^{-1}_{inf}} \log \log \operatorname{KL^{-1}_{inf}}$. Our main contribution is the generality of these bounds, which hold in non-parametric, composite settings, without requiring a dominating reference measure, substantially generalizing the 
    
[^140]: 超越高斯分布的近乎最优鲁棒协方差与散布矩阵估计

    Nearly Optimal Robust Covariance and Scatter Matrix Estimation Beyond Gaussians

    [https://arxiv.org/abs/2502.06564](https://arxiv.org/abs/2502.06564)

    该论文提出了首个在强污染模型下适用于椭圆分布（超越高斯分布）的可高效计算的近乎最优鲁棒协方差与散布矩阵估计算法，在温和假设下仅用 Õ(d²/ε²) 个样本即在多项式时间内达到 O(ε log(1/ε)) 的误差。

    

    我们研究在强污染模型下、高维情形 d ≳ 1/ε²（其中 d 为维度，ε 为对抗性污染比例）中，椭圆分布——即球对称分布经过仿射变换得到的分布——的协方差/散布矩阵的计算高效鲁棒估计问题。我们提出了一种算法，在散布矩阵 Σ 的一个非常温和的假设下，给定近乎最优的样本数 n = Õ(d²/ε²)，能够在多项式时间内计算出一个估计量 Σ̂，使得以高概率满足 ‖Σ^(-1/2) Σ̂ Σ^(-1/2) - Id‖_F ≤ O(ε log(1/ε))。作为我们结果的一个应用，我们获得了首个可高效计算的、近乎最优的鲁棒协方差估计器，其适用范围超越了高斯分布的情形。

    arXiv:2502.06564v3 Announce Type: replace-cross  Abstract: We study the problem of computationally efficient robust estimation of the covariance/scatter matrix of elliptical distributions -- that is, affine transformations of spherically symmetric distributions -- under the strong contamination model in the high-dimensional regime $d \gtrsim 1/\varepsilon^2$, where $d$ is the dimension and $\varepsilon$ is the fraction of adversarial corruptions. We propose an algorithm that, under a very mild assumption on the scatter matrix $\Sigma$, and given a nearly optimal number of samples $n = \tilde{O}(d^2/\varepsilon^2)$, computes in polynomial time an estimator $\hat{\Sigma}$ such that, with high probability, \[ \left\| \Sigma^{-1/2} \hat{\Sigma} \Sigma^{-1/2} - Id \right\|_{\text F} \le O(\varepsilon \log(1/\varepsilon))\,. \] As an application of our result, we obtain the first efficiently computable, nearly optimal robust covariance estimators that extend beyond the Gaussian case. Specifi
    
[^141]: 具有有限VC维的网络：利与弊

    Networks with Finite VC Dimension: Pro and Contra

    [https://arxiv.org/abs/2502.02679](https://arxiv.org/abs/2502.02679)

    该论文证明有限的VC维虽有利于经验误差的一致收敛，却可能不利于函数逼近，并基于高维几何的测度集中性质证明，此类网络在处理大规模数据集时逼近误差与经验误差均几乎呈确定性行为。

    

    本文从高维几何与统计学习理论的角度，研究了利用神经网络对大规模数据集的分类器进行逼近与学习的问题。文章比较了网络输入-输出函数集合的VC维对逼近能力的影响，与其对基于数据样本学习的一致性的影响。结果表明，尽管有限的VC维对于经验误差的一致收敛是有利的，但对于逼近从某个概率分布（该分布建模了函数在特定应用中出现的可能性）中抽取的函数而言，却可能并不理想。基于高维几何的测度集中性质，论文证明：对于实现具有有限VC维的输入-输出函数集合的网络，在处理大规模数据集时，其逼近误差和经验误差均表现出近乎确定性的行为。

    arXiv:2502.02679v3 Announce Type: replace-cross  Abstract: Approximation and learning of classifiers of large data sets by neural networks in terms of high-dimensional geometry and statistical learning theory are investigated. The influence of the VC dimension of sets of input-output functions of networks on approximation capabilities is compared with its influence on consistency in learning from samples of data. It is shown that, whereas finite VC dimension is desirable for uniform convergence of empirical errors, it may not be desirable for approximation of functions drawn from a probability distribution modeling the likelihood that they occur in a given type of application. Based on the concentration-of-measure properties of high dimensional geometry, it is proven that both errors in approximation and empirical errors behave almost deterministically for networks implementing sets of input-output functions with finite VC dimensions in processing large data sets. Practical limitations
    
[^142]: 深度ReLU网络中同时可控性与正则化学习的代价

    The Cost of Simultaneous Controllability and Regularized Learning in Deep ReLU Networks

    [https://arxiv.org/abs/2409.06555](https://arxiv.org/abs/2409.06555)

    本文将带权重衰减的深度ReLU网络训练建模为惩罚最优控制问题，证明当正则化参数趋于零时正则化训练代价收敛到精确同时控制的代价，并通过显式几何构造与Lipschitz常数分别给出了该代价的多项式上界和下界。

    

    我们研究了将带有权重衰减的深度ReLU网络训练视为有限集合上的惩罚型最优控制问题。对于任意固定架构，我们证明：当正则化参数 $\lambda$ 趋于零时，最优训练值除以 $\lambda$ 收敛到精确同时控制的代价；当该代价有限时，全局极小解（在取子序列的意义下）收敛到最小代价的控制。随后，我们利用宽度为 $m+1$、深度为 $2N$ 的 ReLU 网络，针对 $N$ 个不同输入及 $\mathbb{R}^m_+$ 中的任意目标量化了这一精确控制代价。通过一个显式的几何构造，我们得到了关于 $N$、输入最大范数以及输入间最小分离距离的倒数的多项式上界，而下界则以数据的 Lipschitz 常数来表示。这些估计为任意 $\lambda>0$ 下的正则化训练给出了显式界。最后，我们建立了稳定性……

    arXiv:2409.06555v3 Announce Type: replace-cross  Abstract: We study the training of deep ReLU networks with weight decay as a penalized optimal control problem for a finite ensemble. For any fixed architecture, we show that, as the regularization parameter $\lambda$ vanishes, the optimal training value divided by $\lambda$ converges to the cost of exact simultaneous control; when this cost is finite, global minimizers converge, up to subsequences, to controls of minimal cost. We then quantify this exact-control cost for $N$ distinct inputs and arbitrary targets in $\mathbb{R}^m_+$ using ReLU networks of width $m+1$ and depth $2N$. An explicit geometric construction gives an upper bound that is polynomial in $N$, in the maximal norm of the inputs and in the inverse of their minimal separation, while a lower bound is expressed in terms of the Lipschitz constant of the data. These estimates yield explicit bounds on regularized training for every $\lambda>0$. Finally, we establish stabilit
    
[^143]: 动态结构因果模型

    Dynamic Structural Causal Models

    [https://arxiv.org/abs/2406.01161](https://arxiv.org/abs/2406.01161)

    本文提出了动态结构因果模型（DSCM），可用于表示随机微分方程系统、分析局部独立性和子采样时间序列，并识别时间依赖性干预的因果效应。

    

    我们研究了一种特定类型的结构因果模型（SCM），称为动态结构因果模型（DSCM），其内生变量表示时间的函数，该模型可以是循环的，并允许存在潜在混杂因素。作为一个激励性的应用案例，我们展示了某些随机微分方程（SDE）系统可以用DSCM进行恰当的表示。这一构建的直接结果是得到了SDE系统的图形马尔可夫性质。我们定义了一种时间分割操作，使我们能够分析局部独立性这一概念（即连续时间Granger（非）因果性的概念）。我们还定义了一种子采样操作，它返回一个离散时间的DSCM，可用于对子采样时间序列进行数学分析。我们给出了如何利用DSCM识别时间依赖性干预的因果效应的建议，以及如何将现有的基于约束的因果发现算法应用于时间序列数据。

    arXiv:2406.01161v4 Announce Type: replace-cross  Abstract: We study a specific type of SCM, called a Dynamic Structural Causal Model (DSCM), whose endogenous variables represent functions of time, which is possibly cyclic and allows for latent confounding. As a motivating use-case, we show that certain systems of Stochastic Differential Equations (SDEs) can be appropriately represented with DSCMs. An immediate consequence of this construction is a graphical Markov property for systems of SDEs. We define a time-splitting operation, allowing us to analyse the concept of local independence (a notion of continuous-time Granger (non-)causality). We also define a subsampling operation, which returns a discrete-time DSCM, and which can be used for mathematical analysis of subsampled time-series. We give suggestions how DSCMs can be used for identification of the causal effect of time-dependent interventions, and how existing constraint-based causal discovery algorithms can be applied to time-
    
[^144]: 基于集合Transformer的关系推理：可证明的高效性及其在多智能体强化学习中的应用

    Relational Reasoning via Set Transformers: Provable Efficiency and Applications to MARL

    [https://arxiv.org/abs/2209.09845](https://arxiv.org/abs/2209.09845)

    本文提出基于Transformer的离线多智能体强化学习算法，证明其能实现复杂关系推理，且次优性差距与智能体数量无关或仅呈对数增长，有效缓解了多智能体诅咒问题。

    

    具有置换不变智能体的协作式多智能体强化学习（MARL）框架在现实世界的应用中取得了巨大的实证成功。遗憾的是，由于智能体数量众多带来的“多智能体诅咒”以及现有工作对关系推理的探索有限，对这一MARL问题的理论理解仍然缺乏。在本文中，我们验证了Transformer能够实现复杂的关系推理，并提出并分析了使用Transformer近似器的无模型和基于模型的离线MARL算法。我们证明了无模型和基于模型算法的次优性差距分别与智能体数量无关和呈对数关系，从而缓解了多智能体诅咒。这些结果得益于Transformer的新型泛化误差界，以及基于Transformer对系统动力学最大似然估计（MLE）的新型分析。

    arXiv:2209.09845v4 Announce Type: replace  Abstract: The cooperative Multi-A gent R einforcement Learning (MARL) with permutation invariant agents framework has achieved tremendous empirical successes in real-world applications. Unfortunately, the theoretical understanding of this MARL problem is lacking due to the curse of many agents and the limited exploration of the relational reasoning in existing works. In this paper, we verify that the transformer implements complex relational reasoning, and we propose and analyze model-free and model-based offline MARL algorithms with the transformer approximators. We prove that the suboptimality gaps of the model-free and model-based algorithms are independent of and logarithmic in the number of agents respectively, which mitigates the curse of many agents. These results are consequences of a novel generalization error bound of the transformer and a novel analysis of the Maximum Likelihood Estimate (MLE) of the system dynamics with the transfo
    
[^145]: 具有可证明理论保证的半参数非线性二部图表示学习

    Semiparametric Nonlinear Bipartite Graph Representation Learning with Provable Guarantees

    [https://arxiv.org/abs/2003.01013](https://arxiv.org/abs/2003.01013)

    本文将二部图表示学习形式化为半参数指数族分布的参数统计估计问题，其中参数分量由两个单层神经网络输出的接近度刻画，并克服了激活函数非线性与非参数干扰分量带来的估计挑战，提供了具有可证明理论保证的表示学习方法。

    

    图表示学习是机器学习中一项普遍存在的任务，其目标是将每个顶点嵌入到低维向量空间中。我们考虑二部图，并将其表示学习问题形式化为半参数指数族分布中参数的统计估计问题。假设二部图由半参数指数族分布生成，其参数分量由两个单层神经网络输出的接近程度给出，而非参数（干扰）分量则是基础测度。神经网络以高维特征作为输入并输出嵌入向量。在此设定下，表示学习问题等价于恢复权重矩阵。估计的主要挑战来自于激活函数的非线性以及分布的非参数干扰分量。

    arXiv:2003.01013v2 Announce Type: replace-cross  Abstract: Graph representation learning is a ubiquitous task in machine learning where the goal is to embed each vertex into a low-dimensional vector space. We consider the bipartite graph and formalize its representation learning problem as a statistical estimation problem of parameters in a semiparametric exponential family distribution. The bipartite graph is assumed to be generated by a semiparametric exponential family distribution, whose parametric component is given by the proximity of outputs of two one-layer neural networks, while nonparametric (nuisance) component is the base measure. Neural networks take high-dimensional features as inputs and output embedding vectors. In this setting, the representation learning problem is equivalent to recovering the weight matrices. The main challenges of estimation arise from the nonlinearity of activation functions and the nonparametric nuisance component of the distribution. To overcome 
    
[^146]: 样本引出

    Sample Elicitation

    [https://arxiv.org/abs/1910.03155](https://arxiv.org/abs/1910.03155)

    该论文提出了“样本引出”问题，通过深度学习辅助的方法，利用对某一 f-散度函数的准确估计来激励自利且理性的主体贡献真实可信的训练样本，从而实现近似激励相容。

    

    收集可信的训练样本 $(x,y)$ 对于构建数据密集型学习系统（例如深度学习系统）至关重要。让人们报告复杂的分布 $p(x)$，虽然在理论上是可行的，但在实践中却充满挑战，这主要是因为人类主体在形成这种高度复杂信息的报告时需要承担较大的认知负担。尽管经典的引出机制适用于引出复杂的、生成式的（且连续的）分布 $p(x)$，我们感兴趣的是直接从主体处引出样本 $x_i \sim p(x)$。我们将上述问题命名为“样本引出”。本文提出了一种借助深度学习的方法，以激励自利且理性的主体可信地贡献样本。我们证明，通过对某一 $f$-散度函数的准确估计，可以在引出真实样本时实现近似激励相容。随后我们提出了一种高效的……

    arXiv:1910.03155v4 Announce Type: replace  Abstract: It is important to collect credible training samples $(x,y)$ for building data-intensive learning systems (e.g., a deep learning system). Asking people to report complex distribution $p(x)$, though theoretically viable, is challenging in practice. This is primarily due to the cognitive loads required for human agents to form the report of this highly complicated information. While classical elicitation mechanisms apply to eliciting a complex and generative (and continuous) distribution $p(x)$, we are interested in eliciting samples $x_i \sim p(x)$ from agents directly. We coin the above problem "sample elicitation". This paper introduces a deep learning aided method to incentivize credible sample contributions from self-interested and rational agents. We show that with an accurate estimation of a certain $f$-divergence function we can achieve approximate incentive compatibility in eliciting truthful samples. We then present an effici
    
[^147]: 基于Stein恒等式的高维变指数系数模型

    High-dimensional Varying Index Coefficient Models via Stein's Identity

    [https://arxiv.org/abs/1810.07128](https://arxiv.org/abs/1810.07128)

    本文基于广义Stein恒等式提出了高维变指数系数模型的高效参数估计方法，无需估计链接函数即可达到最优收敛速率，且对协变量仅要求比高斯或椭圆对称假设更弱的矩条件。

    

    我们研究高维变指数系数模型中的参数估计问题。与大多数现有工作通过迭代方式同时估计参数和链接函数不同，本文基于广义Stein恒等式，提出了计算高效的高维参数估计方法，无需估计链接函数。我们考虑了两种不同的设置：一是单独估计每个稀疏参数向量，二是将参数作为一个稀疏矩阵或低秩矩阵同时进行估计。在所有这些情况下，我们的估计器均被证明达到了最优的统计收敛速率（在低秩设置下仅相差对数因子）。此外，在我们的整个分析中，仅要求协变量满足一定的矩条件，这比现有文献中通常采用的高斯分布或椭圆对称分布假设要弱得多。最后，我们进行了（实验验证）。

    arXiv:1810.07128v5 Announce Type: replace-cross  Abstract: We study the parameter estimation problem for a varying index coefficient model in high dimensions. Unlike the most existing works that iteratively estimate the parameters and link functions, based on the generalized Stein's identity, we propose computationally efficient estimators for the high-dimensional parameters without estimating the link functions. We consider two different setups where we either estimate each sparse parameter vector individually or estimate the parameters simultaneously as a sparse or low-rank matrix. For all these cases, our estimators are shown to achieve optimal statistical rates of convergence (up to logarithmic terms in the low-rank setting). Moreover, throughout our analysis, we only require the covariate to satisfy certain moment conditions, which is significantly weaker than the Gaussian or elliptically symmetric assumptions that are commonly made in the existing literature. Finally, we conduct 
    
[^148]: 我们需要什么来构建面向医学领域的可解释人工智能系统？

    What do we need to build explainable AI systems for the medical domain?

    [https://arxiv.org/abs/1712.09923](https://arxiv.org/abs/1712.09923)

    本文回顾并反思了自2017年以来医学领域可解释AI的发展历程，指出尽管XAI已成为拥有评估体系的成熟学科、基础模型与大语言模型已广泛进入医疗领域、欧盟AI法案使透明度成为法定义务，但许多事后解释仍然脆弱且可能加剧临床医生对自动化的过度依赖。

    

    arXiv:1712.09923v2 通告类型：替换 摘要：2017年，我们曾探讨构建面向医学领域的可解释人工智能（AI）系统需要哪些条件，并指出答案在于构成临床证据的三种数据模态的交汇处：图像、*组学数据和文本。自那时以来，可解释人工智能（XAI）已发展成熟为一门学科，形成了分类体系、基准测试以及关于解释评估的文献体系；基础模型和大语言模型已进入放射学、病理学、基因组学和临床文档领域；欧盟《人工智能法案》将受第三方合格评定约束的医疗设备AI系统归类为高风险系统，使透明度和人类监督成为可强制执行的法定义务。与此同时，一批批判性文献表明，许多事后解释是脆弱的、可以被欺骗、彼此之间相互矛盾，并且可能增加而非减少临床医生对自动化（系统）的过度依赖。

    arXiv:1712.09923v2 Announce Type: replace  Abstract: In 2017 we asked what would be needed to build explainable artificial intelligence (AI) systems for the medical domain, and argued that the answer lies at the intersection of the three data modalities that constitute clinical evidence: images, *omics data and text. Since then, explainable AI (XAI) has matured into a discipline with taxonomies, benchmarks and a literature on the evaluation of explanations; foundation models and large language models have entered radiology, pathology, genomics and clinical documentation; and the European Artificial Intelligence Act classifies AI systems that are medical devices subject to third-party conformity assessment as high-risk, making transparency and human oversight enforceable obligations. At the same time, a critical literature has shown that many post-hoc explanations are fragile, can be fooled, disagree with one another, and may increase rather than reduce clinicians' over-reliance on auto
    
[^149]: 学习带未知图核的规范化图均场博弈

    Learning Regularized Graphon Mean-Field Games with Unknown Graphons. (arXiv:2310.17531v1 [cs.GT])

    [http://arxiv.org/abs/2310.17531](http://arxiv.org/abs/2310.17531)

    我们设计了用于学习图核均值场博弈的强化学习算法，通过近端策略优化算法GMFG-PPO以及核嵌入的方法来估计未知图核。我们的算法在收敛速度和效率方面取得了改进，并提供了相关的理论分析。

    

    我们设计并分析了用于图均场博弈的强化学习算法。与之前需要精确图核值的工作不同，我们旨在学习当图核未知时的规范化图均场博弈的纳什均衡。我们的贡献有三个：首先，我们提出了用于图均场博弈的近端策略优化算法（GMFG-PPO），并通过一个估计预言机证明了其在T次迭代后以$O(T^{-1/3})$的速率收敛，改进了Xie等人（ICML，2021）的前期工作。其次，利用分布的核嵌入，我们设计了高效的算法来估计采样代理的转移核、奖励函数和图核。当代理的位置已知或未知时，推导了收敛速率。然后提供了运用GMFG-PPO优化算法和估计算法的结果。这些算法是首次专门设计用于学习图核的算法。

    We design and analyze reinforcement learning algorithms for Graphon Mean-Field Games (GMFGs). In contrast to previous works that require the precise values of the graphons, we aim to learn the Nash Equilibrium (NE) of the regularized GMFGs when the graphons are unknown. Our contributions are threefold. First, we propose the Proximal Policy Optimization for GMFG (GMFG-PPO) algorithm and show that it converges at a rate of $O(T^{-1/3})$ after $T$ iterations with an estimation oracle, improving on a previous work by Xie et al. (ICML, 2021). Second, using kernel embedding of distributions, we design efficient algorithms to estimate the transition kernels, reward functions, and graphons from sampled agents. Convergence rates are then derived when the positions of the agents are either known or unknown. Results for the combination of the optimization algorithm GMFG-PPO and the estimation algorithm are then provided. These algorithms are the first specifically designed for learning graphons f
    
[^150]: 学习正则化的单调图匹配场博弈

    Learning Regularized Monotone Graphon Mean-Field Games. (arXiv:2310.08089v1 [cs.GT])

    [http://arxiv.org/abs/2310.08089](http://arxiv.org/abs/2310.08089)

    本文研究了正则化图匹配场博弈的存在性和学习算法问题，在弱单调条件下提出了一种离散时间算法，并开发了动作值函数估计过程作为优化过程的子模块。

    

    本文研究了正则化图匹配场博弈（GMFG）中的两个基本问题。首先，我们建立了任意λ正则化GMFG（对于λ≥0）的纳什均衡存在性。这个结果所依赖的条件比以前研究非正则化GMFG（λ=0）和λ-正则化MFG的条件要弱。第二，我们提出了一种证明有效的算法来学习弱单调GMFG的纳什均衡，受到Lasry和Lions [2007]的启发。以前的文献要么只分析连续时间算法，要么需要额外的条件来分析离散时间算法。相反，我们设计了一种离散时间算法，并在弱单调条件下推导了其收敛速度。此外，我们在在线学习过程中开发和分析了动作值函数估计过程，这在单调GMFG的算法中是缺失的。这在我们的优化过程中起到了子模块的作用。

    This paper studies two fundamental problems in regularized Graphon Mean-Field Games (GMFGs). First, we establish the existence of a Nash Equilibrium (NE) of any $\lambda$-regularized GMFG (for $\lambda\geq 0$). This result relies on weaker conditions than those in previous works for analyzing both unregularized GMFGs ($\lambda=0$) and $\lambda$-regularized MFGs, which are special cases of GMFGs. Second, we propose provably efficient algorithms to learn the NE in weakly monotone GMFGs, motivated by Lasry and Lions [2007]. Previous literature either only analyzed continuous-time algorithms or required extra conditions to analyze discrete-time algorithms. In contrast, we design a discrete-time algorithm and derive its convergence rate solely under weakly monotone conditions. Furthermore, we develop and analyze the action-value function estimation procedure during the online learning process, which is absent from algorithms for monotone GMFGs. This serves as a sub-module in our optimizatio
    
[^151]: 在存在终结事件的情况下，关于经常性事件的因果推断

    Causal inference for the expected number of recurrent events in the presence of a terminal event. (arXiv:2306.16571v1 [stat.ME])

    [http://arxiv.org/abs/2306.16571](http://arxiv.org/abs/2306.16571)

    在存在终结事件的情况下，研究经常性事件的因果推断和高效估计，提出了一种基于乘法鲁棒估计的方法，不依赖于分布假设，并指出了一些有趣的因果生命周期中的不一致性。

    

    我们研究了在存在终结事件的情况下，关于经常性事件的因果推断和高效估计。我们将估计目标定义为包括经常性事件的预期数量以及在一系列里程碑时间点处评估的失败生存函数的向量。我们在右截尾和因果选择的情况下确定了估计目标，作为观察数据的功能性，推导了非参数效率界限，并提出了一种多重鲁棒估计器，该估计器达到了界限，并允许非参数估计辅助参数。在整个过程中，我们对失败、截尾或观察数据的概率分布没有做绝对连续性的假设。此外，当分割分布已知时，我们导出了影响函数的类别，并回顾了已发表估计器如何属于该类别。在此过程中，我们强调了因果生命周期中一些有趣的不一致性。

    We study causal inference and efficient estimation for the expected number of recurrent events in the presence of a terminal event. We define our estimand as the vector comprising both the expected number of recurrent events and the failure survival function evaluated along a sequence of landmark times. We identify the estimand in the presence of right-censoring and causal selection as an observed data functional under coarsening at random, derive the nonparametric efficiency bound, and propose a multiply-robust estimator that achieves the bound and permits nonparametric estimation of nuisance parameters. Throughout, no absolute continuity assumption is made on the underlying probability distributions of failure, censoring, or the observed data. Additionally, we derive the class of influence functions when the coarsening distribution is known and review how published estimators may belong to the class. Along the way, we highlight some interesting inconsistencies in the causal lifetime 
    

