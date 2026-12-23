# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [DReg: Distributional Registration for Dynamic Risk Prediction with an Unknown Time Origin](https://arxiv.org/abs/2612.37718) | 该论文提出了分布配准（DReg）方法，通过将个体生物标志物历史与年龄索引的群体模板对齐来校准未知的时间起点，从而提升动态风险预测的准确性。 |
| [^2] | [Non-parametric diffusion models for proteins](https://arxiv.org/abs/2612.37480) | OracleDiff是一种无需训练的蛋白质扩散模型，通过从已知蛋白质中检索并平均片段来构建近似去噪器，能够生成可设计、新颖且多样的蛋白质主链，并无需重新训练即可扩展到基序支架、新拓扑生成和全原子设计等任务。 |
| [^3] | [Distance Profile Distance Hierarchy for Gromov--Wasserstein](https://arxiv.org/abs/2612.37398) | 本文提出k阶距离剖面距离（DPD）层级，随阶数递增收敛于GW的双线性松弛并在条件负定度量下等于GW，其中2阶DPD本身即是度量且能给出GW的双向（上下）界。 |
| [^4] | [Shattering, Stars, and Thresholds](https://arxiv.org/abs/2612.37345) | 本文证明了任何 VC 维为 $d$、星形数为 $\mathfrak{s}$、阈值维为 $\mathfrak{t}$ 的有限二值概念类至多包含 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ 个概念，且该界的指数依赖无法改进，由此将 Sauer-Shelah-Perles 引理推广到无限域，等价于单侧有界 VC 维二部图的 Ramsey 定理，并确定 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$。 |
| [^5] | [Error analysis of PINNs for HJB equations via forward-backward splitting](https://arxiv.org/abs/2612.37292) | 该论文为结合前向-后向分裂求解随机最优控制HJB方程的PINNs方法建立了完整的误差分析理论，推导出涵盖网络逼近、优化、梯度偏差和泛化的总误差界，并将相容性和稳定性扩展至粘性解。 |
| [^6] | [When Does Physical Information Help Learning? Minimax Rates for Regression under an Approximate Physical Law](https://arxiv.org/abs/2612.37278) | 本文提出物理信息核岭回归（PI-KRR）方法，并证明当核函数与物理算子共享配对多项式谱的特征基时，适当调参的PI-KRR在近似物理定律约束下的回归问题中可达到极小极大最优速率。 |
| [^7] | [Quantitative limits of tensor programs for backward passes and gradient descent](https://arxiv.org/abs/2612.37191) | 本文将张量程序形式化下宽神经网络高斯极限的定量理论扩展到反向传播和NTK参数化的梯度下降，证明了前向与反向变量联合分布的Wasserstein距离以最优的“宽度平方根倒数”速率收敛，并由此给出神经切向核与梯度下降训练动力学的定量收敛界。 |
| [^8] | [Kernel Divergence-Maximizing Linear Projection for Supervised Dimensionality Reduction](https://arxiv.org/abs/2612.37145) | 本文提出核散度最大化线性投影（KDMLP），将DMLP扩展到再生核希尔伯特空间，通过岭正则化解决高维空间协方差算子奇异问题，并引入部分合并协方差估计来平衡偏差与方差，从而实现同时保留类均值和类协方差差异判别信息的监督降维。 |
| [^9] | [Nonconvergent Nesterov Trajectories for Smooth Convex Objectives](https://arxiv.org/abs/2612.36924) | 本文通过构造光滑凸函数的反例证明，当阻尼参数 $\alpha<3$ 时Nesterov轨迹可以不收敛到单一点（聚点集可为整条线段甚至逃逸至无穷），从而确立了 $\alpha=3$ 是保证Nesterov流普遍点收敛的精确阈值。 |
| [^10] | [A Modular Law of Robustness: Heterogeneous Mixtures, Vector-Valued Predictors, and Dependent Data](https://arxiv.org/abs/2612.36590) | 本文将 Bubeck-Sellke 鲁棒性定律模块化推广至异构混合、向量值预测器与相依数据（平稳马尔可夫及 β-混合序列）情形，在保持原有 ε√(nd/Q) 速率的同时，将六条定律统一为一个主定理框架。 |
| [^11] | [When Does Looping Help? Adaptive Depth and Risk Reversal in Neural Networks](https://arxiv.org/abs/2612.36453) | 该论文量化了循环（权重共享）网络的“降低最坏情况风险但更易拟合噪声”这一权衡，证明适当深度的循环可在光滑度大于一的 Hölder 类上达到极小极大速率，并揭示了循环与非共享网络之间由交互强度决定的急剧风险反转现象。 |
| [^12] | [High-Order Perturbation and Inference for Low-Rank Models: A Unified and Deterministic Framework](https://arxiv.org/abs/2612.36419) | 该论文提出了一个统一且确定性的框架，通过在总体最优解处执行单步黎曼牛顿步（使用总体 Hessian）来刻画低秩估计量的分布，从而将高阶扰动分析推广至统计推断与不确定性量化。 |
| [^13] | [Non-Stationary Quantum Bandits under a Variation Budget](https://arxiv.org/abs/2612.36392) | 该论文提出了针对变化预算下非平稳量子多臂老虎机的周期性重启算法，实现了 $\widetilde{O}(K+\sqrt{K V_T T})$ 的动态遗憾，并在中等漂移情形下将经典的 $T^{2/3}$ 依赖性优化为 $\sqrt{T}$，证明了量子优势在非平稳环境中仍可通过重启策略得以保持。 |
| [^14] | [Pareto Variational Autoencoder](https://arxiv.org/abs/2612.36387) | 本文提出了一类新的对称帕累托分布以及基于γ-幂散度最小化的ParetoVAE模型，能够捕捉生成建模中的重尾目标分布，并提升图像去噪等下游任务对噪声的鲁棒性。 |
| [^15] | [Measure First: The Noise Floor of an Autonomous Research Loop Dominates Its Accept Rule](https://arxiv.org/abs/2612.36359) | 该论文通过480次重跑生产级流水线、分析26个系统的源代码以及重放11种决策规则，首次系统测量了自主研究回路评分信号的噪声水平，证明运行间噪声极大并主导了改动的接受判断，使真实改进无法与噪声区分。 |
| [^16] | [How Much of Agent-Benchmark Progress Is Certifiable?](https://arxiv.org/abs/2612.36344) | 该论文提出以比特为单位量化智能体基准测试中的选择代价，推导出可认证最小提升的精确公式（乘积 e 值可达到该极限），并应用于 SWE-bench Verified：新任务提升的符号可在 369 比特选择下得到认证，但新环境提升的认证代价要高得多。 |
| [^17] | [Local Attraction to Every Effective Width in Shallow ReLU Regression](https://arxiv.org/abs/2612.36301) | 本文构造了一个强凸多项式目标函数，证明在浅层ReLU回归中从1到m的每个有效宽度都能被梯度流和梯度下降局部吸引，从而形成至少 $2^{m-1}$ 个连通分量的一致次优极小值，揭示了训练可能停留在任意有效宽度的现象。 |
| [^18] | [Structural Reinforcement Learning for Continuous-Time Mean-Variance Portfolio Selection with Latent Volatility](https://arxiv.org/abs/2612.36300) | 本文针对具有潜在波动率的连续时间均值-方差投资组合选择提出结构性强化学习方法，通过固定窗口的工具变量平滑消除策略评估中的渐近偏差，并建立了估计量的渐近正态性以及策略迭代与actor-critic学习的收敛界。 |
| [^19] | [Scalable Multi-object Tracking with STARS: A Structured Trans-dimensional Rao-Blackwellised Gibbs Sampler](https://arxiv.org/abs/2612.36289) | 本文提出STARS——一种结构化跨维Rao-Blackwellised吉布斯采样器，通过将RJMCMC嵌入序贯分块吉布斯采样并在降维条件空间中解耦目标数量变化与状态估计的强依赖，实现了无需预设最大目标数的可扩展多目标检测与跟踪。 |
| [^20] | [Rate-Optimal All-Time Wasserstein Generation by Fixed ReLU Recurrences](https://arxiv.org/abs/2612.36284) | 该论文证明仅凭一个由单个实数偏置编程、宽度为$4k+29$的固定ReLU层递归，即可在所有时刻以率最优的$O((1+t)^{-1/k})$ Wasserstein误差逼近$[0,1]^k$上的任意Borel分布，并给出了即使对手可自适应选参也成立的匹配下界。 |
| [^21] | [Augmented Projection Pursuit for Debiased High-Dimensional Causal Inference](https://arxiv.org/abs/2612.36245) | 提出APPDRE框架，通过联合利用密度比和结果信息来学习投影方向和基函数，避免了传统密度比估计误差向下游因果推断目标传播一阶偏差的问题，并实现了精确的经验平衡和非渐近收敛保证。 |
| [^22] | [Local Constraint-Based Causal Discovery in the Presence of Cycles and Latent Variables](https://arxiv.org/abs/2612.36205) | 本文提出了一种在同时存在循环和潜在变量的情况下仍然可靠且完备的局部约束式因果发现算法，能够恢复与全局因果发现一致的目标变量周边因果结构。 |
| [^23] | [Matching Subsequence Counts Does Not Determine Whether a Network Learns](https://arxiv.org/abs/2612.36159) | 该论文证明：即使两次训练在源标签的所有固定长度子序列计数上完全匹配，其最终极限预测风险仍可能不同，表明子序列计数匹配不足以决定网络的长期学习结果。 |
| [^24] | [Bayesian Active Ranking from Pairwise Comparisons: A Unified Framework for LLM Leaderboards](https://arxiv.org/abs/2612.36136) | 本文提出了一个贝叶斯主动排序框架，通过模型质量的联合后验分布来报告LLM排名、量化不确定性并优化比较预算，利用最小化后验期望Kemeny距离和Softmax成对风险采样策略，为Chatbot Arena等LLM排行榜提供了统一的统计方法论。 |
| [^25] | [Gram Matrix Acceleration of Boosting-Based Temporal Response Function Estimation in Eelbrain](https://arxiv.org/abs/2612.36135) | 本文提出了一种基于Gram矩阵的L2 boosting加速方法，将时间响应函数估计中每次迭代的计算复杂度从O(TP)降至O(P)，并成功适配到Eelbrain的分段卷积、交叉验证和停止程序中。 |
| [^26] | [Multiscale Local Extended Nearest Neighbors via Bidirectional Evidence](https://arxiv.org/abs/2612.36087) | 提出多尺度局部扩展最近邻（ML-ENN），通过在多个邻域尺度上融合正向与反向的局部类别证据，构建了尺度不变、具备理论保证且在16个公开数据集上超越调参后KNN和ENN的分类方法。 |
| [^27] | [Statistical Obstructions and Algorithms in Learning with Partial Missingness](https://arxiv.org/abs/2612.36050) | 该论文首次系统研究了部分缺失（坐标级缺失）下的可实现污染模型学习问题，揭示了与全有或全无缺失情形截然不同的统计与计算现象，并在高斯均值估计中确定了 $\alpha = \Theta(\varepsilon)$ 处的信息论转变。 |
| [^28] | [Minimax estimation in entropic optimal transport](https://arxiv.org/abs/2612.36049) | 本文首次建立了熵正则最优传输代价及其最优耦合密度估计的极小极大最优速率，揭示了在正则化参数与样本量的联合标度下于 ε ≍ n^{-s/d} 处发生的相变现象，并给出了耦合密度一致相合估计可行的充要条件。 |
| [^29] | [A Bayesian Framework for Evaluating Large Language Models as Synthetic Participants](https://arxiv.org/abs/2612.35815) | 该论文提出了一个结合生成式认知模型、摊销贝叶斯推断和自适应实验设计的贝叶斯测量框架，用于评估大语言模型作为合成参与者的可靠性、人类相似性与跨任务一致性，发现LLM响应虽更可预测但缺乏人类偏好的多样性，且自适应查询可减少50-75%的试验次数。 |
| [^30] | [A reliable AI-powered Kaplan-Meier estimator](https://arxiv.org/abs/2612.17321) | 该论文提出了一种AI驱动的Kaplan-Meier估计器，通过结合临床试验数据、未入组人群的协变量以及机器学习事件时间预测器来估计总体生存函数，同时继承了经典Kaplan-Meier估计器的一致性和渐近正态性等优良统计性质。 |
| [^31] | [Manifold-Based Alignment and Integration of Multi-Batch High-Dimensional Noisy Data: A Diffusion Perspective](https://arxiv.org/abs/2612.12142) | 提出了一种基于扩散的流形对齐算法MAMBA，通过仅构建跨批次亲和度、批次大小加权和自适应带宽选择，实现多批次高维噪声数据的对齐与整合。 |
| [^32] | [Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation](https://arxiv.org/abs/2612.04210) | 该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。 |
| [^33] | [Orthogonal Inference for Conditional Z-Estimation without Cross-Fitting: A Distributional Nearest-Neighbor Approach](https://arxiv.org/abs/2610.38965) | 该论文提出了一种无需交叉拟合的条件Z估计正交推断方法，利用基于U统计量的分布最近邻（DNN）程序在报告点附近局部化估计方程，在全样本干扰预测下实现了具有渐近正态性的逐点推断，并可应用于异质性处理效应等条件参数的估计。 |
| [^34] | [Causal Path Analysis from Perturbational and Population-Scale Single-Cell Data with Multiscale Confounding and Measurement Error](https://arxiv.org/abs/2609.16510) | 该论文提出了一个整合单细胞扰动实验与群体规模单细胞数据的因果通路分析框架，利用多尺度替代变量方法和变量误差校正来处理混杂因素与测量误差，并为高维估计提供了理论保证。 |
| [^35] | [Emergence of cooperation: A reputation-modulated reinforcement learning](https://arxiv.org/abs/2608.20016) | 本文提出一种基于声誉调制的Q学习空间囚徒困境模型，发现声誉作为信息能显著促进合作涌现，并导致合作到背叛的不连续相变。 |
| [^36] | [Gaussian Process Latent Factor Regression for High-Dimensional Outputs](https://arxiv.org/abs/2606.06576) | 该论文提出一种联合学习压缩与预测的高斯过程潜在因子回归方法：将每个输出建模为低维潜在状态的线性-高斯解码，并解析边缘化解码器权重，从而在单一目标中耦合压缩与预测，且可扩展至高维输出，克服了 PCA-GP 等先压缩后预测方法依赖重构型基而非预测型基的局限。 |
| [^37] | [Period spacings and global seismic parameters for K2 red giants using deep learning](https://arxiv.org/abs/2605.08051) | 本文首次利用深度学习从K2短基线数据中自动测量红巨星的引力模周期间距，无需背景拟合，显著扩展了恒星核心探测的样本范围。 |
| [^38] | [A Self-Contained Proof of the Portmanteau Theorem](https://arxiv.org/abs/2604.00848) | 本文提出了 Portmanteau 定理的一个自包含的循环证明，通过借助 Skorokhod 表示定理与标准收敛定理替代零散的 ε-δ 逼近，使整个论证保持严格的概率性。 |
| [^39] | [On the Cumulative Regret of Efficient Global Optimization](https://arxiv.org/abs/2603.25311) | 本文首次揭示了经典EGO算法在RKHS设定下可产生线性累积遗憾（非无遗憾算法），而实践中常用的带正块参数的EGO则具有次线性累积遗憾，是无遗憾算法。 |
| [^40] | [Sequential Regression Learning with Randomized Algorithms](https://arxiv.org/abs/2507.03759) | 本文提出名为“随机化SINDy”的序列机器学习算法，以概率方法处理具有时间依赖结构的动态数据，其PAC学习性质经泛函分析严格证明，并借助特征增强与Tikhonov正则化在真实数据的回归和二分类任务中验证了有效性。 |
| [^41] | [Is magnitude 'generically continuous' for finite metric spaces?](https://arxiv.org/abs/2501.08745) | 本文证明了有限度量空间的幅度在Gromov-Hausdorff空间上处处不连续，但提供了其可能是“泛型连续的”证据，并论证了泛型稳定性才是拓扑数据分析应用中真正重要的性质。 |
| [^42] | [Quasi-Bayesian sequential deconvolution](https://arxiv.org/abs/2408.14402) | 提出一种基于牛顿递归算法的拟贝叶斯非参数方法，实现流式数据下计算成本恒定、可扩展至海量数据的序贯密度反卷积，同时支持不确定性量化并具有 $L^1$ 一致性。 |
| [^43] | [Is Algorithmic Stability Testable? A Unified Framework under Computational Constraints](https://arxiv.org/abs/2405.15107) | 该论文提出了一个计算约束下量化算法稳定性检验难度的统一框架，将稳定性可检验性的研究从不可数无限空间的不可能结果扩展到任意数据空间。 |
| [^44] | [Spatio-temporal point processes with deep non-stationary kernels](https://arxiv.org/abs/2211.11179) | 本文提出一种基于深度神经网络的非平稳影响核，通过新颖的低秩分解高效建模非平稳时空点过程，兼顾计算效率与建模性能。 |
| [^45] | [Proof of the Contiguity Conjecture and Lognormal Limit for the Symmetric Perceptron](https://arxiv.org/abs/2102.13069) | 本文通过证明对称二元感知机模型配分函数（按期望归一化）沿奇数维度收敛到对数正态分布，一举证明了邻近性猜想、锐阈值猜想以及冻结 1-RSB 猜想等多个重要猜想。 |
| [^46] | [Introduction to Online Convex Optimization.](http://arxiv.org/abs/1909.05207) | 本文将优化描述为一个过程，在实际应用中，采用在线学习的优化方法对复杂环境进行优化建模，并取得了引人注目的成就。 |

# 详细

[^1]: DReg：面向未知时间起点的动态风险预测的分布配准方法

    DReg: Distributional Registration for Dynamic Risk Prediction with an Unknown Time Origin

    [https://arxiv.org/abs/2612.37718](https://arxiv.org/abs/2612.37718)

    该论文提出了分布配准（DReg）方法，通过将个体生物标志物历史与年龄索引的群体模板对齐来校准未知的时间起点，从而提升动态风险预测的准确性。

    

    纵向研究中的动态预测通常以年龄或疾病病程为条件，而这些时间量是从估计而非实际观测到的时间起点开始测量的，从而产生系统性的时间误差。我们提出分布配准（DReg）这一模块化方法，在建模剩余事件风险之前，先利用地标时间点之前的生物标志物历史构造一个经过校准的年龄。该方法通过核均值嵌入之间的加权最大均值差异准则，将个体生物标志物历史与以年龄为索引的群体模板进行对齐，使得时间信息可以来源于生物标志物分布的变化，而不仅仅来自均值轨迹。我们建立了可识别性与一致性结果，刻画了未知时间起点所导致的预测信息差距，并推导出有限历史条件下的界，展示了生物标志物的时间信息、模板精度、个体内相关性以及优化误差如何影响起点恢复与预测。

    arXiv:2612.37718v1 Announce Type: cross  Abstract: Dynamic prediction in longitudinal studies often conditions on age or disease duration measured from an estimated rather than observed origin, leading to systematic timing errors. We propose distributional registration (DReg), a modular approach that constructs a calibrated age from pre-landmark biomarker histories before modeling residual event risk. The method aligns individual biomarker histories with age-indexed population templates through a weighted maximum mean discrepancy criterion between kernel mean embeddings, allowing timing information to arise from changes in the biomarker distribution rather than only from mean trajectories. We establish identification and consistency results, characterize the prediction information gap created by an unknown origin, and derive finite-history bounds showing how biomarker timing information, template accuracy, within-subject dependence, and optimization error affect origin recovery and pre
    
[^2]: 面向蛋白质的非参数扩散模型

    Non-parametric diffusion models for proteins

    [https://arxiv.org/abs/2612.37480](https://arxiv.org/abs/2612.37480)

    OracleDiff是一种无需训练的蛋白质扩散模型，通过从已知蛋白质中检索并平均片段来构建近似去噪器，能够生成可设计、新颖且多样的蛋白质主链，并无需重新训练即可扩展到基序支架、新拓扑生成和全原子设计等任务。

    

    大多数现代生成式蛋白质设计方法都依赖于神经网络。那么，新的蛋白质能否直接从数据中生成呢？扩散模型为非参数生成提供了一个天然的框架：蛋白质中反复出现的局部几何结构可以在不复制训练结构的情况下，跨尺度地引导去噪过程。我们提出了OracleDiff，这是一族蛋白质扩散模型，它从已知结构出发构建一个近似去噪器。在每一步中，OracleDiff从互不相关的蛋白质中检索片段并将其平均，以组装出新的结构。无需任何训练，OracleDiff即可生成可设计、新颖且多样的主链，其性能可与经过训练的模型相媲美，同时在CPU上采样一条蛋白质链只需几秒钟。同一框架无需重新训练即可扩展到基序支架设计、从草图生成未见过的拓扑结构，以及全原子的序列与侧链设计。显式检索还能产生近似的似然值和能量，用于对结构与序列进行排序。

    arXiv:2612.37480v1 Announce Type: new  Abstract: Most modern generative protein design methods rely on neural networks. Can new proteins instead be generated directly from data? Diffusion models offer a natural setting for non-parametric generation: recurring local geometry in proteins can guide denoising across scales without copying training structures. We introduce OracleDiff, a family of protein diffusion models that constructs an approximate denoiser from known structures. At each step, OracleDiff retrieves and averages fragments across unrelated proteins to assemble new structures. Without training, OracleDiff generates designable, novel, and diverse backbones competitive with trained models, while sampling a chain takes seconds on a CPU. The same framework extends without retraining to motif scaffolding, unseen topologies from sketches, and all-atom sequence and side-chain design. Explicit retrieval also yields approximate likelihoods and energies for ranking structures and sequ
    
[^3]: 面向Gromov–Wasserstein距离的距离剖面距离层级

    Distance Profile Distance Hierarchy for Gromov--Wasserstein

    [https://arxiv.org/abs/2612.37398](https://arxiv.org/abs/2612.37398)

    本文提出k阶距离剖面距离（DPD）层级，随阶数递增收敛于GW的双线性松弛并在条件负定度量下等于GW，其中2阶DPD本身即是度量且能给出GW的双向（上下）界。

    

    距离剖面距离（DPD）是Gromov–Wasserstein（GW）距离的一种可计算下界，但它在非同构的测度度量空间之间可能退化为零。本文引入了由高阶DPD构成的层级结构，其中k阶DPD比较的是从一个随机点到k个参考点的距离的联合分布律。对于紧致测度度量空间，该层级随k单调不减并收敛到GW的双线性松弛；当两个度量均为条件负定（如欧氏距离）时，该极限等于GW。2阶DPD在模去保测度等距的意义下已经是紧致测度度量空间上的一个度量，并且在质量增长条件下它还能给出GW的上界，从而实现对GW的双向比较。这些结果可推广到一般的核剖面，包括图上的热核。我们进一步比较了2阶DPD与GW的优化景观。

    arXiv:2612.37398v1 Announce Type: cross  Abstract: The distance profile distance (DPD) is a computable lower bound on the Gromov--Wasserstein (GW) distance, but it can vanish between non-isomorphic metric measure spaces. In this paper, we introduce a hierarchy of \emph{higher-order} DPDs, in which the order-$k$ DPD compares the joint law of the distances from a random point to $k$ reference points. For compact metric measure spaces, the hierarchy is nondecreasing in $k$ and converges to the bilinear relaxation of GW; the limit equals GW whenever both metrics are conditionally negative definite, as is the case for Euclidean distances. The order-2 DPD is already a metric on compact metric measure spaces modulo measure-preserving isometry, and under a mass growth condition it also bounds GW from above, yielding a two-sided comparison. These results extend to general kernel profiles, including heat kernels on graphs. We further compare the optimization landscapes of the order-2 DPD and GW 
    
[^4]: 打散、星形与阈值

    Shattering, Stars, and Thresholds

    [https://arxiv.org/abs/2612.37345](https://arxiv.org/abs/2612.37345)

    本文证明了任何 VC 维为 $d$、星形数为 $\mathfrak{s}$、阈值维为 $\mathfrak{t}$ 的有限二值概念类至多包含 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ 个概念，且该界的指数依赖无法改进，由此将 Sauer-Shelah-Perles 引理推广到无限域，等价于单侧有界 VC 维二部图的 Ramsey 定理，并确定 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$。

    

    我们证明，任何具有 VC 维 $d$、星形数 $\mathfrak{s}$ 和阈值维 $\mathfrak{t}$ 的有限二值概念类，其概念数量至多为 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$，且指数中对 $d$ 的线性依赖无法改进。这三个参数分别与 PAC 学习、主动学习和在线学习相关联。在包含 $m$ 个点的域上，$\mathfrak{s}$ 和 $\mathfrak{t}$ 都至多为 $m$，因此我们恢复了 Sauer-Shelah-Perles 引理中的多项式增长。然而，我们的界更进一步：将该引理推广到无限域，并为具有更多结构的概念类给出了更好的界。我们的界等价于单侧具有有界 VC 维的二部图的一个 Ramsey 定理，从而改进了 Hons (2026) 的多项式界。此外，通过调整我们的证明技术，我们确定了 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$，改进了此前……（摘要原文在此处截断）

    arXiv:2612.37345v1 Announce Type: new  Abstract: We prove that every finite binary concept class of VC dimension $d$, star number $\mathfrak{s}$, and threshold dimension $\mathfrak{t}$ has at most $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ concepts, and that the linear dependence on $d$ in the exponent cannot be improved. These three parameters are tied to PAC, active, and online learning, respectively. On a domain of $m$ points, both $\mathfrak{s}$ and $\mathfrak{t}$ are at most $m$, so we recover the polynomial growth in the Sauer-Shelah-Perles Lemma. However, our bound goes further by extending the lemma to infinite domains and giving improved bounds for classes with more structure.   Our bound is equivalent to a Ramsey theorem for bipartite graphs of bounded VC dimension on one side, which sharpens the polynomial bound of Hons (2026). Moreover, by adapting our proof technique, we determine the Erd\H{o}s-Hajnal exponent of graphs of VC dimension $d$ to be $\Theta(1/d)$, improving the lo
    
[^5]: 通过前向-后向分裂的PINNs求解HJB方程的误差分析

    Error analysis of PINNs for HJB equations via forward-backward splitting

    [https://arxiv.org/abs/2612.37292](https://arxiv.org/abs/2612.37292)

    该论文为结合前向-后向分裂求解随机最优控制HJB方程的PINNs方法建立了完整的误差分析理论，推导出涵盖网络逼近、优化、梯度偏差和泛化的总误差界，并将相容性和稳定性扩展至粘性解。

    

    我们将物理信息神经网络（PINNs）与前向-后向（FB）分裂相结合，以求解随机最优控制中的Hamilton-Jacobi-Bellman（HJB）方程。我们利用加权Sobolev空间中的万能逼近性质建立了相容性，并在谱Barron正则性假设下推导出定量收敛速率。在适当的椭圆性和正则性条件下，我们获得了L²稳定性估计，将近似误差由PDE残差、终端失配和哈密顿量最小化误差来界定。我们通过合适的恢复序列将相容性和稳定性扩展到粘性解。通过分析带有不精确哈密顿量最小化的随机梯度下降，我们推导出涵盖网络逼近、优化、梯度偏差和泛化的总误差界。数值实验在三个随机控制问题上展示了该方法的精度。

    arXiv:2612.37292v1 Announce Type: cross  Abstract: We combine physics-informed neural networks (PINNs) with forward-backward (FB) splitting to solve Hamilton--Jacobi--Bellman (HJB) equations in stochastic optimal control. We establish consistency using universal approximation in weighted Sobolev spaces and derive quantitative rates assuming spectral Barron regularity. Under suitable ellipticity and regularity conditions, we obtain $L^2$-stability estimates bounding the approximation error by the PDE residual, terminal mismatch, and Hamiltonian minimization error. We extend consistency and stability to viscosity solutions via suitable recovery sequences. By analyzing stochastic gradient descent with inexact Hamiltonian minimization, we derive a total error bound accounting for network approximation, optimization, gradient bias, and generalization. Numerical experiments illustrate the accuracy of the method on three stochastic control problems.
    
[^6]: 物理信息何时有助于学习？近似物理定律下回归的极小极大速率

    When Does Physical Information Help Learning? Minimax Rates for Regression under an Approximate Physical Law

    [https://arxiv.org/abs/2612.37278](https://arxiv.org/abs/2612.37278)

    本文提出物理信息核岭回归（PI-KRR）方法，并证明当核函数与物理算子共享配对多项式谱的特征基时，适当调参的PI-KRR在近似物理定律约束下的回归问题中可达到极小极大最优速率。

    

    我们研究在函数仅近似满足已知线性物理定律的情况下，如何从被随机噪声污染的观测数据中估计回归函数的问题。我们的估计器基于物理信息核岭回归（PI-KRR），即将物理定律的残差平方项加入到核岭回归的目标函数中。我们推导了该估计器期望平方预测误差的非渐近上界。当核函数与物理算子共享具有配对多项式谱的特征基时，相匹配的下界表明经过适当调参的PI-KRR能够达到极小极大速率。

    arXiv:2612.37278v1 Announce Type: cross  Abstract: We consider the problem of estimating a regression function from the observations contaminated by random noise when the function satisfies a known linear physical law only approximately. Our estimator is based on physics-informed kernel ridge regression (PI-KRR), where the squared residual of the law is added to the objective of kernel ridge regression. We derive non-asymptotic upper bounds for the expected squared prediction error of this estimator. When the kernel and the physical operator share an eigenbasis with paired polynomial spectra, matching lower bounds show that suitably tuned PI-KRR attains the minimax rate.
    
[^7]: 张量程序在反向传播与梯度下降中的定量极限

    Quantitative limits of tensor programs for backward passes and gradient descent

    [https://arxiv.org/abs/2612.37191](https://arxiv.org/abs/2612.37191)

    本文将张量程序形式化下宽神经网络高斯极限的定量理论扩展到反向传播和NTK参数化的梯度下降，证明了前向与反向变量联合分布的Wasserstein距离以最优的“宽度平方根倒数”速率收敛，并由此给出神经切向核与梯度下降训练动力学的定量收敛界。

    

    我们将具有任意架构的宽随机神经网络的高斯过程极限定量理论扩展到反向传播过程，即计算网络隐藏状态梯度的过程。利用张量程序的形式化方法，我们对有限宽度网络的前向与反向变量的联合分布与其高斯极限之间的Wasserstein距离给出了上界。在非退化条件下，该界的阶为宽度平方根的倒数，且这一速率在一般情况下是最优的。作为推论，我们对初始化时的神经切向核得到了相同的收敛速率，并在相差一个对数因子的意义下，对NTK参数化下的有限步梯度下降也得到了相同的速率。在概率意义下，后者的界在固定的训练时间内一致成立；而在 $L^p$ 意义下则不然，经过对数级别的步数之后误差可能达到一阶量级。

    arXiv:2612.37191v1 Announce Type: cross  Abstract: We extend the quantitative theory of Gaussian-process limits of wide random neural network with arbitrary architectures to backward passes, which compute gradients of the hidden states of the network. Using the tensor programs formalism, we bound the Wasserstein distance between the joint law of the forward and backward variables of a finite-width network and its Gaussian limit. Under a non-degeneracy condition, the bound is of order inverse square-root of the widths, which is optimal in general. As consequences, we obtain the same rate for the neural tangent kernel at initialization and, up to a logarithmic factor, for finitely many steps of gradient descent in the NTK parametrization. In probability, the latter bound holds uniformly over a fixed training time. In $L^p$ it does not, and the error can become of order one after logarithmically many steps.
    
[^8]: 面向监督降维的核散度最大化线性投影

    Kernel Divergence-Maximizing Linear Projection for Supervised Dimensionality Reduction

    [https://arxiv.org/abs/2612.37145](https://arxiv.org/abs/2612.37145)

    本文提出核散度最大化线性投影（KDMLP），将DMLP扩展到再生核希尔伯特空间，通过岭正则化解决高维空间协方差算子奇异问题，并引入部分合并协方差估计来平衡偏差与方差，从而实现同时保留类均值和类协方差差异判别信息的监督降维。

    

    本文提出了用于二分类监督降维的核散度最大化线性投影（KDMLP）。KDMLP将散度最大化线性投影（DMLP）扩展到再生核希尔伯特空间，寻求能够保留由类均值差异和类协方差差异所产生的判别信息的低维表示。由于有限样本的经验协方差算子在高维或无穷维特征空间中通常是奇异的，我们引入了岭正则化，并针对广义特征值问题、均值相关量以及样本外投影推导了基于格拉姆矩阵的表示形式。我们进一步发展了部分合并的DMLP和KDMLP，将各类特定的协方差估计向共同的合并估计收缩，以控制有限样本协方差估计所引起的偏差-方差权衡。在不进行合并时，该框架退化为正则化KDMLP；在完全合并时……（摘要原文在此处截断）

    arXiv:2612.37145v1 Announce Type: cross  Abstract: This paper develops kernel divergence-maximizing linear projection (KDMLP) for binary supervised dimensionality reduction. KDMLP extends divergence-maximizing linear projection (DMLP) to a reproducing kernel Hilbert space, seeking low-dimensional representations that retain discriminative information arising from both class-mean and class-covariance differences. Because finite-sample empirical covariance operators are generally singular in high- or infinite-dimensional feature spaces, we introduce ridge regularization and derive Gram-matrix formulations for the generalized eigenvalue problem, mean-dependent quantities, and out-of-sample projections. We further develop partially pooled DMLP and KDMLP, which shrink class-specific covariance estimates toward a common pooled estimate to control the bias-variance tradeoff induced by finite-sample covariance estimation. With no pooling, the framework reduces to regularized KDMLP; with comple
    
[^9]: 光滑凸目标函数的非收敛Nesterov轨迹

    Nonconvergent Nesterov Trajectories for Smooth Convex Objectives

    [https://arxiv.org/abs/2612.36924](https://arxiv.org/abs/2612.36924)

    本文通过构造光滑凸函数的反例证明，当阻尼参数 $\alpha<3$ 时Nesterov轨迹可以不收敛到单一点（聚点集可为整条线段甚至逃逸至无穷），从而确立了 $\alpha=3$ 是保证Nesterov流普遍点收敛的精确阈值。

    

    对于每个 $0<\alpha<3$，我们构造了一个光滑凸函数 $f:\R^2\to\R$，使得 $f$ 及其梯度均为全局Lipschitz的。$f$ 的极小值点集合构成一条线段，一条有界的Nesterov轨迹的聚点集合恰好是这整条线段，而其速度和目标函数值则收敛于零。我们还构造了一个具有相同Lipschitz性质的光滑凸目标函数，其极小值点集合构成一条射线，且轨迹逃逸至无穷远处。我们的结果表明，即使对于具有全局Lipschitz梯度和紧极小值点集的光滑凸目标函数，$\alpha=3$ 也是Nesterov流普遍点收敛性的精确阈值。

    arXiv:2612.36924v1 Announce Type: cross  Abstract: For every $0<\alpha<3$, we construct a smooth, convex function $f:\R^2\to\R$ such that both $f$ and its gradient are globally Lipschitz. The minimizers of $f$ form a line segment, and a bounded Nesterov trajectory has this entire segment as its set of accumulation points, while its velocity and objective values converge to zero. We also construct a smooth convex objective with the same Lipschitz properties for which the minimizers form a ray and the trajectory escapes to infinity. Our results show that $\alpha=3$ is the sharp threshold for universal point convergence of Nesterov flow even for smooth convex objectives with globally Lipschitz gradients and compact minimizer sets.
    
[^10]: 模块化的鲁棒性定律：异构混合、向量值预测器与相依数据

    A Modular Law of Robustness: Heterogeneous Mixtures, Vector-Valued Predictors, and Dependent Data

    [https://arxiv.org/abs/2612.36590](https://arxiv.org/abs/2612.36590)

    本文将 Bubeck-Sellke 鲁棒性定律模块化推广至异构混合、向量值预测器与相依数据（平稳马尔可夫及 β-混合序列）情形，在保持原有 ε√(nd/Q) 速率的同时，将六条定律统一为一个主定理框架。

    

    Bubeck 与 Sellke 的鲁棒性定律指出：用具有 p 个参数的函数类在低于条件噪声水平 ε 处拟合 n 个含噪样本时，会迫使 Lipschitz 规模为 ε√(nd/Q)，其中 Q 是对数参数复杂度。本文在保持该速率不变的同时，依次放宽了以下三项限制：所有混合分量共享同一等周常数、输出仅为标量、样本相互独立。对于异构混合，所需常数取决于各分量常数的加权平均，并需满足复合典型性条件。对于向量值预测器，得到了与 K 无关的 Frobenius 界以及按欧氏范数的 K^{-1/2} 界，且在噪声与协变量独立时不产生额外损失。对于平稳马尔可夫协变量，阈值仍与 i.i.d. 情形相同，伪谱间隙仅出现在样本条件之中；借助 Berbee 耦合，该结果可进一步推广到平稳 β-混合序列，此时以块长度替代伪谱间隙。所有这六条定律均是伴随论文中一个主定理的实例……

    arXiv:2612.36590v1 Announce Type: new  Abstract: Bubeck and Sellke's law of robustness says that fitting $n$ noisy samples $\varepsilon$ below the conditional-noise level with a $p$-parameter class forces Lipschitz scale $\varepsilon\sqrt{nd/Q}$, where $Q$ is the logarithmic parameter complexity. We retain this rate while relaxing, in turn, a common isoperimetric constant for all mixture components, scalar output, and sample independence. Heterogeneous mixtures depend on the weighted average of their component constants, subject to composition typicality. Vector predictors have a $K$-free Frobenius bound and a Euclidean $K^{-1/2}$ bound, with no loss under covariate-independent noise. For stationary Markov covariates, the threshold remains i.i.d.-like and the pseudo-spectral gap enters only the sample conditions; Berbee coupling extends this to stationary $\beta$-mixing sequences, with a block length in place of the gap. All six laws are instances of the master theorem of a companion p
    
[^11]: 循环何时有益？神经网络中的自适应深度与风险反转

    When Does Looping Help? Adaptive Depth and Risk Reversal in Neural Networks

    [https://arxiv.org/abs/2612.36453](https://arxiv.org/abs/2612.36453)

    该论文量化了循环（权重共享）网络的“降低最坏情况风险但更易拟合噪声”这一权衡，证明适当深度的循环可在光滑度大于一的 Hölder 类上达到极小极大速率，并揭示了循环与非共享网络之间由交互强度决定的急剧风险反转现象。

    

    循环结构可以降低最坏情况下的预测风险，但代价是使噪声更容易被拟合。我们在高斯回归下，对通过最小二乘训练的循环（权重共享）与非共享残差 ReLU 网络量化了这一权衡。在相同的不同参数预算约束下，若宽度和精度充分，适当深度的循环网络可以在光滑度大于一的 Hölder 球上达到极小极大（minimax）速率。然而在此深度下，即使真实目标函数是仿射的，训练目标的每个近似极小化点也会承受同阶的风险。对于由固定形状的光滑交互项扰动的仿射趋势，极小极大风险决定了一个急剧的区间反转：当平方交互强度远高于该阈值时，循环网络优于非共享网络；而当其远低于该阈值时，非共享网络更优。在一系列弱交互情形下，通过独立验证集选择循环深度可以恢复……（摘要原文在此处被截断）

    arXiv:2612.36453v1 Announce Type: cross  Abstract: Looping can reduce worst-case prediction risk at the expense of making noise easier to fit. We quantify this tradeoff for looped and untied residual ReLU networks trained by least squares under Gaussian regression. Subject to a shared budget on distinct parameters, and given sufficient width and precision, a loop of appropriate depth achieves the minimax rate over a Holder ball of smoothness greater than one. Yet at this depth, every near-minimizer of the training objective suffers risk of the same order even when the true target is affine. For an affine trend perturbed by a fixed-shape smooth interaction, the minimax risk governs a sharp regime reversal: the looped network outperforms its untied counterpart when the squared interaction strength lies well above this threshold, whereas the untied network wins when it lies well below. Across a range of weak interactions, choosing the loop depth via independent validation recovers the loo
    
[^12]: 低秩模型的高阶扰动分析与统计推断：一个统一且确定性的框架

    High-Order Perturbation and Inference for Low-Rank Models: A Unified and Deterministic Framework

    [https://arxiv.org/abs/2612.36419](https://arxiv.org/abs/2612.36419)

    该论文提出了一个统一且确定性的框架，通过在总体最优解处执行单步黎曼牛顿步（使用总体 Hessian）来刻画低秩估计量的分布，从而将高阶扰动分析推广至统计推断与不确定性量化。

    

    低秩模型出现在广泛的问题中，包括主成分分析、Procrustes 问题和低秩矩阵恢复。许多此类问题可以被表述为在矩阵流形上最小化一个非凸经验目标函数，其中该目标函数可分解为总体（population）部分与扰动部分。经典的扰动理论主要研究估计误差，即经验全局最优解与其总体对应物之间的接近程度。在许多科学应用中，需要对估计量进行更精细的刻画，特别是其分布——它对应于精确的领先扰动项——这对于统计推断和不确定性量化至关重要。我们开发了一个统一的框架，通过在总体最优解处利用总体 Hessian 矩阵执行单步黎曼牛顿步，来刻画低秩估计量的分布。其核心结果是确定……

    arXiv:2612.36419v1 Announce Type: new  Abstract: Low-rank models arise in a wide range of problems, including principal component analysis, the Procrustes problem, and low-rank matrix recovery. Many such problems can be formulated as the minimization of a nonconvex empirical objective over a matrix manifold, where the objective admits a decomposition into population and perturbation components. Classical perturbation theory primarily studies the estimation error, namely, how close an empirical global minimizer is to its population counterpart. In many scientific applications, a finer characterization of the estimator, particularly its distribution which corresponds to the exact leading perturbation term, is essential for statistical inference and uncertainty quantification.   We develop a unified framework for characterizing the distributions of low-rank estimators through a single Riemannian Newton step at the population minimizer, using the population Hessian. The core result is dete
    
[^13]: 变化预算下的非平稳量子老虎机

    Non-Stationary Quantum Bandits under a Variation Budget

    [https://arxiv.org/abs/2612.36392](https://arxiv.org/abs/2612.36392)

    该论文提出了针对变化预算下非平稳量子多臂老虎机的周期性重启算法，实现了 $\widetilde{O}(K+\sqrt{K V_T T})$ 的动态遗憾，并在中等漂移情形下将经典的 $T^{2/3}$ 依赖性优化为 $\sqrt{T}$，证明了量子优势在非平稳环境中仍可通过重启策略得以保持。

    

    我们研究均值奖励随时间变化的随机多臂老虎机问题。量子均值估计相比经典采样可以使用更少的查询次数，它通过对同一臂的多次查询产生一个估计值。如果均值在计算过程中发生变化，学习者无法像处理单个样本那样给较早的查询赋予较低的权重。我们证明，周期性地重启学习者可以保持量子优势。对于具有有界奖励和已知变化预算 $V_T$ 的 $K$ 个臂，我们的算法在 $T$ 轮内实现了动态遗憾 $\widetilde{O}(K+\sqrt{K V_T T})$。我们假设每个奖励预言机关于臂的均值满足利普希茨连续性。在中等漂移情形下，我们的界将经典的 $T^{2/3}$ 依赖性改进为 $\sqrt{T}$，这对于每次仅查询一个臂的学习者而言，在对数因子范围内是最优的。我们还针对未知的 $V_T$ 学习重启间隔，给出了量子线性老虎机的条件性归约，并测试了预测的性能。（注：原文摘要在末尾被截断）

    arXiv:2612.36392v1 Announce Type: cross  Abstract: We study stochastic multi-armed bandits whose mean rewards change over time. Quantum mean estimation can use fewer queries than classical sampling. It produces one estimate from many queries to the same arm. If the mean changes during the computation, the learner cannot give earlier queries less weight as it could with individual samples. We show that periodically restarting the learner preserves a quantum advantage. For $K$ arms with bounded rewards and known variation budget $V_T$, our algorithm achieves dynamic regret $\widetilde{O}(K+\sqrt{K V_T T})$ over $T$ rounds. We assume each reward oracle is Lipschitz in the arm's mean. In the moderate-drift regime, our bound improves the classical $T^{2/3}$ dependence to $\sqrt{T}$, optimal up to logarithmic factors for learners that query one arm at a time. We also learn the restart interval for unknown $V_T$, give a conditional reduction for quantum linear bandits, and test the predicted 
    
[^14]: 帕累托变分自编码器

    Pareto Variational Autoencoder

    [https://arxiv.org/abs/2612.36387](https://arxiv.org/abs/2612.36387)

    本文提出了一类新的对称帕累托分布以及基于γ-幂散度最小化的ParetoVAE模型，能够捕捉生成建模中的重尾目标分布，并提升图像去噪等下游任务对噪声的鲁棒性。

    

    本文引入了一类新的多元幂律分布——对称帕累托分布，它可以被视为多元t分布在基于ℓ1范数意义下的对应物，其动机在于捕捉生成建模中目标分布的重尾特性，并为其在诸如图像去噪等下游任务中带来对噪声的鲁棒性。symPareto分布在γ-幂散度方面具有许多吸引人的信息几何性质，而γ-幂散度是传统变分自编码器（VAE）模型的核心——Kullback-Leibler散度——在幂族分布下的一种自然替代。利用变分推断的联合最小化视角，本文提出了ParetoVAE，这是一种最小化两个统计流形之间γ-幂散度的概率自编码器。ParetoVAE在先验与（后验中）均采用symPareto分布……（原文摘要在此处被截断）

    arXiv:2612.36387v1 Announce Type: cross  Abstract: This paper introduces a new class of multivariate power-law distributions---the symmetric Pareto (symPareto) distribution---which can be viewed as an $\ell_1$-norm-based counterpart of the multivariate $t$ distribution, with the motivation of capturing the heavy tail of the target distribution in generative modeling and bringing robustness to noise in downstream tasks such as image denoising. The symPareto distribution possesses many attractive information-geometric properties with respect to the $\gamma$-power divergence that is a natural alternative to the Kullback-Leibler divergence, the core of the conventional variational autoencoder (VAE) models, for power families. Leveraging the joint minimization view of variational inference, this paper proposes the ParetoVAE, a probabilistic autoencoder that minimizes the $\gamma$-power divergence between two statistical manifolds. ParetoVAE employs the symPareto distribution for both prior 
    
[^15]: 先测量：自主研究回路的噪声底限主导其接受规则

    Measure First: The Noise Floor of an Autonomous Research Loop Dominates Its Accept Rule

    [https://arxiv.org/abs/2612.36359](https://arxiv.org/abs/2612.36359)

    该论文通过480次重跑生产级流水线、分析26个系统的源代码以及重放11种决策规则，首次系统测量了自主研究回路评分信号的噪声水平，证明运行间噪声极大并主导了改动的接受判断，使真实改进无法与噪声区分。

    

    自主研究智能体会修改自己的代码、重新训练、评估，并在分数提高时保留该改动。近期工作为这种“保留或丢弃”的决策提出了更好的统计检验方法。我们认为首要问题在于没有人测量分数本身有多大的噪声，而我们以四种方式对其进行了测量。首先，我们将一条生产级 LLM 蒸馏与量化流水线原封不动地在十六种设置下各重跑三十次（共480次运行）：不同设置之间的运行间波动相差3.7倍，且该流水线作者所追求的改进无法与这种噪声区分开来。其次，我们阅读了26个系统的源代码：18个已部署的智能体回路中有16个在单次运行后即保留改动，且没有一个在代码中强制执行噪声估计。第三，我们在测得的运行数据上重放了11种决策规则。五次运行的 Welch t 检验在半个标准差的效应量下达到0.180的检验功效，而我们尝试过的最有效 e-过程仅达到0.099……

    arXiv:2612.36359v1 Announce Type: new  Abstract: Autonomous research agents change their code, retrain, evaluate, and keep the change if the score went up. Recent work proposes better statistical tests for this keep-or-discard decision. We argue that the first problem is that nobody measures how noisy the score is, and we measure it in four ways. First, we re-run one production LLM distillation-and-quantization pipeline, unchanged, thirty times in each of sixteen settings (480 runs): run-to-run spread varies 3.7-fold across settings, and the improvement the pipeline's own authors were chasing cannot be distinguished from this noise. Second, we read the source code of 26 systems: sixteen of eighteen deployed agent loops keep a change after a single run, and none enforces a noise estimate in code. Third, we replay eleven decision rules on the measured runs. A five-run Welch t-test reaches 0.180 power at half a standard deviation where the best valid e-process we tried reaches 0.099, and 
    
[^16]: 智能体基准测试的进展中有多少是可认证的？

    How Much of Agent-Benchmark Progress Is Certifiable?

    [https://arxiv.org/abs/2612.36344](https://arxiv.org/abs/2612.36344)

    该论文提出以比特为单位量化智能体基准测试中的选择代价，推导出可认证最小提升的精确公式（乘积 e 值可达到该极限），并应用于 SWE-bench Verified：新任务提升的符号可在 369 比特选择下得到认证，但新环境提升的认证代价要高得多。

    

    智能体基准测试既被用于构建系统，也被用于报告系统，因此所报告的提升是经过选择之后的提升。我们以比特为单位对选择进行计价，并追问哪些结论能够成立。基准测试分数可以支持两种论断：一是系统在来自基准测试自身环境的新任务上表现更好，二是系统在全新环境中表现更好。对于第二种论断，选择所需付出的代价要大得多。在 n 个环境和 b 比特选择的条件下，当每个环境都显现出提升时，可被认证的最小提升恰好为 c(2^((b+log₂(1/δ))/n)−1)，其中 c 是单个环境可能承受的最大损失。乘积 e 值可以达到这一极限，而任何有效的认证器在某些实例上都必须支付同样的 b/n 项。在 SWE-bench Verified 上，最佳分数上升了 74.8 分。对于新任务，这一提升得到了认证：在不假设任务难度的条件下，其符号经受住了 369 比特的选择；在支付任何比较所需的 15.0 比特之后，仍有 61.9 分得以保留。

    arXiv:2612.36344v1 Announce Type: new  Abstract: Agent benchmarks are used both to build systems and to report them, so a reported gain is a gain after selection. We charge selection in bits and ask which claims survive. A benchmark score can support two claims: that a system does better on new tasks from the benchmark's own environments, and that it does better in new environments. For the second claim, selection costs far more. With $n$ environments and $b$ bits of selection, the smallest gain that can be certified when every environment shows it is exactly $c(2^{(b+\log_2(1/\delta))/n}-1)$, where $c$ is the largest loss an environment may suffer. A product e-value attains this limit, and every valid certifier pays the same $b/n$ term on some instance. On SWE-bench Verified the best score rose by 74.8 points. For new tasks the rise is certified: its sign survives 369 bits of selection with no assumption on task difficulty, 61.9 points survive the 15.0 bits that pay for any comparison
    
[^17]: 浅层ReLU回归中每一个有效宽度的局部吸引性

    Local Attraction to Every Effective Width in Shallow ReLU Regression

    [https://arxiv.org/abs/2612.36301](https://arxiv.org/abs/2612.36301)

    本文构造了一个强凸多项式目标函数，证明在浅层ReLU回归中从1到m的每个有效宽度都能被梯度流和梯度下降局部吸引，从而形成至少 $2^{m-1}$ 个连通分量的一致次优极小值，揭示了训练可能停留在任意有效宽度的现象。

    

    如果每个ReLU单元都保持活跃，训练能够选择多少个不同的断折平面？我们在一个三维盒子上构造了单一的强凸多项式目标函数，使得在宽度为 $m$ 的浅层网络中，从 $1$ 到 $m$ 的每一个有效宽度都是局部吸引的。在均匀输入、可训练偏置和带符号输出权重的条件下，总体梯度流与全批量梯度下降可以从一个由方向各异的初始参数构成的开集出发，到达将单元分配到各平面的每一个预设配置。即使在去除置换和正缩放之后，这些一致次优的极小值仍占据至少 $2^{m-1}$ 个连通分量；然而，在固定有效宽度下的平稳路径可以在不改变预测函数的情况下连通不同的分配方式。关键在于：将一个单元分离为两个副本时，若两者的权重均为正，损失可以降低；但对于我们的带符号分裂，损失则会升高。在该函数族中，最佳条件数……（原文摘要在此处截断）

    arXiv:2612.36301v1 Announce Type: cross  Abstract: How many distinct break planes can training select if every ReLU unit stays active? We construct a single strongly convex polynomial target on a three-dimensional box for which every effective width from $1$ to $m$ is locally attracting in a shallow network of width $m$. With uniform inputs, trainable biases and signed output weights, population gradient flow and full-batch gradient descent can reach each prescribed allocation of units to planes from an open set of initial parameters with distinct directions. These uniformly suboptimal minima occupy at least $2^{m-1}$ connected components even after removing permutations and positive rescalings, yet stationary paths at fixed effective width join different allocations without changing the predictor. The key is that separating two copies of a unit can lower the loss when both weights are positive but raises it for our signed splits. Within this family, the best condition number on the po
    
[^18]: 具有潜在波动率的连续时间均值-方差投资组合选择的结构性强化学习

    Structural Reinforcement Learning for Continuous-Time Mean-Variance Portfolio Selection with Latent Volatility

    [https://arxiv.org/abs/2612.36300](https://arxiv.org/abs/2612.36300)

    本文针对具有潜在波动率的连续时间均值-方差投资组合选择提出结构性强化学习方法，通过固定窗口的工具变量平滑消除策略评估中的渐近偏差，并建立了估计量的渐近正态性以及策略迭代与actor-critic学习的收敛界。

    

    在连续时间均值-方差投资组合选择中，用基于已实现波动的相合估计替代即期方差可能会改变策略评估中鞅方程的极限根。我们推导了该偏差，并展示了财富与波动率的共同冲击如何产生这一偏差。在保留一步价值增量的同时，对工具变量在固定窗口上取平均可以消除渐近偏差。我们针对同一窗口，给出了可行矩与全状态矩之间差异的界。对于价值函数被正确设定的固定策略，我们建立了参数估计量的渐近正态性。对于策略迭代和杠杆校正的actor-critic学习，我们建立了策略与均值约束乘子联合收敛的局部界。仿真结果表明，对工具变量进行平滑处理可以减少策略评估中的偏差。在七种资产的滚动样本外测试中，该结构性方法（原文在此处截断）

    arXiv:2612.36300v1 Announce Type: new  Abstract: In continuous-time mean-variance portfolio selection, replacing spot variance with a consistent estimate based on realized variation can shift the limiting root of the martingale equation for policy evaluation. We derive the bias and show how common shocks to wealth and volatility can generate it. Averaging the instruments over a fixed window while retaining one-step value increments removes the asymptotic bias. We bound the difference between feasible and full-state moments for the same window. For a fixed policy with a correctly specified value function, we establish asymptotic normality of the parameter estimator. For policy iteration and leverage-corrected actor-critic learning, we establish local bounds on the joint convergence of the policy and the multiplier for the mean constraint. Simulations show that smoothing the instruments reduces bias in policy evaluation. In rolling out-of-sample tests on seven assets, the structural meth
    
[^19]: 基于STARS的可扩展多目标跟踪：一种结构化跨维Rao-Blackwellised吉布斯采样器

    Scalable Multi-object Tracking with STARS: A Structured Trans-dimensional Rao-Blackwellised Gibbs Sampler

    [https://arxiv.org/abs/2612.36289](https://arxiv.org/abs/2612.36289)

    本文提出STARS——一种结构化跨维Rao-Blackwellised吉布斯采样器，通过将RJMCMC嵌入序贯分块吉布斯采样并在降维条件空间中解耦目标数量变化与状态估计的强依赖，实现了无需预设最大目标数的可扩展多目标检测与跟踪。

    

    本文提出了STARS，一种结构化跨维Rao-Blackwellised吉布斯采样器，用于在非齐次泊松过程量测模型下对杂波环境中的多目标进行联合检测与跟踪。我们直接在可变维度的状态空间中表述多目标跟踪问题，并对目标数量、运动学状态、空间范围以及数据关联进行贝叶斯推断，而无需预先指定最大目标数。STARS将可逆跳马尔可夫链蒙特卡洛（RJMCMC）移动嵌入到序贯分块吉布斯采样器中，并将RJMCMC限制在降维后的条件空间内，以实现更有效的跨维探索。特别是，它有别于标准RJMCMC，通过将目标基数变化与状态估计之间的强依赖关系解耦为更易于处理的条件更新。此外，通过基于问题信息的提议分布以及对被拒绝RJMCMC移动的提前终止，计算效率得到了进一步提升……

    arXiv:2612.36289v1 Announce Type: cross  Abstract: This paper proposes STARS, a structured trans-dimensional Rao-Blackwellised Gibbs sampler for joint multi-object detection and tracking in clutter under a non-homogeneous Poisson process measurement model. We formulate multi-object tracking directly in a variable-dimensional state space and perform Bayesian inference over object number, kinematic states, extents, and data associations without pre-specifying a maximum object count. STARS embeds reversible jump Markov chain Monte Carlo (RJMCMC) moves within a sequential blocked Gibbs sampler that restricts RJMCMC to a reduced conditional space for more effective trans-dimensional exploration. In particular, it departs from standard RJMCMC by decoupling the strong dependencies between cardinality changes and state estimation into more tractable conditional updates. Computational efficiency is further enhanced by problem-informed proposals and early termination of rejected RJMCMC moves, an
    
[^20]: 基于固定ReLU递归的全程率最优Wasserstein生成

    Rate-Optimal All-Time Wasserstein Generation by Fixed ReLU Recurrences

    [https://arxiv.org/abs/2612.36284](https://arxiv.org/abs/2612.36284)

    该论文证明仅凭一个由单个实数偏置编程、宽度为$4k+29$的固定ReLU层递归，即可在所有时刻以率最优的$O((1+t)^{-1/k})$ Wasserstein误差逼近$[0,1]^k$上的任意Borel分布，并给出了即使对手可自适应选参也成立的匹配下界。

    

    我们确定了这样一种生成器的最坏情况Wasserstein误差：该生成器将一个固定的ReLU层反复应用于由标量均匀输入初始化的状态。对于$[0,1]^k$上的任意Borel分布，单个实数偏置即可编程一个宽度为$4k+29$的有理层，使其在每一个整数时刻$t\geq 0$、对所有有限的$p\geq 1$都达到$W_p$误差$O_{k,p}((1+t)^{-1/k})$。即使固定宽度的竞争者可以为每个目标分布和误差预算重新选择全部参数及统一的停止时间，所生成的分布仍存在与之匹配的下界。在给定阶数$p$时，输入Lipschitz常数的最优最坏情况增长指数为$\max\{p,k-1\}/k$。对于服务所有有限阶数的单一程序，所规定的最终界恰好在其超越一切多项式增长时才可实现。经过$T$次更新，该构造每个寄存器使用$O_k(T+1)$比特，并使用$O_k(\log^2(2+T))$个公平比特。

    arXiv:2612.36284v1 Announce Type: new  Abstract: We determine the worst-case Wasserstein error for a generator that repeatedly applies one fixed ReLU layer to a state initialized from a scalar uniform input. For any Borel law on $[0,1]^k$, a single real bias programs a rational layer of width $4k+29$ to attain $W_p$ error $O_{k,p}((1+t)^{-1/k})$ at every integer time $t\geq 0$ for all finite $p\geq 1$. A matching lower bound holds for the generated laws even if a fixed-width competitor chooses all parameters and a common stopping time anew for each target and budget. At a prescribed order $p$, the optimal worst-case growth exponent of the input Lipschitz constant is $\max\{p,k-1\}/k$. For one program serving all finite orders, a prescribed eventual bound is attainable precisely when it outgrows every polynomial. Through $T$ updates, the construction uses $O_k(T+1)$ bits per register and $O_k(\log^2(2+T))$ fair bits.
    
[^21]: 用于去偏高维因果推断的增强投影寻踪方法

    Augmented Projection Pursuit for Debiased High-Dimensional Causal Inference

    [https://arxiv.org/abs/2612.36245](https://arxiv.org/abs/2612.36245)

    提出APPDRE框架，通过联合利用密度比和结果信息来学习投影方向和基函数，避免了传统密度比估计误差向下游因果推断目标传播一阶偏差的问题，并实现了精确的经验平衡和非渐近收敛保证。

    

    高维因果推断常常因干扰参数估计误差而变得复杂，这些误差会传播到目标估计器中形成一阶偏差。密度比估计是许多基于加权的因果推断和半参数化方法的核心，但通常只是独立地进行优化，而没有考虑其估计误差如何影响下游的推断目标。我们提出了增强投影寻踪密度比估计（APPDRE），这是一个专门为因果推断量身定制的结果增强型密度比学习框架。APPDRE采用加性投影寻踪表示，联合利用密度比和结果信息来选择与下游因果估计相关的投影方向和基函数。其正交贪婪学习策略结合全局密度比重拟合，在所学习的基函数空间上实现了精确的经验平衡。我们为密度比估计建立了非渐近收敛保证……

    arXiv:2612.36245v1 Announce Type: cross  Abstract: High-dimensional causal inference is often complicated by nuisance estimation errors that propagate into first-order bias in the target estimator. Density ratio estimation is central to many weighting-based causal and semiparametric procedures, but is typically optimized on its own, without accounting for how its estimation error affects the downstream inferential target.   We propose Augmented Projection Pursuit Density Ratio Estimation (APPDRE), an outcome-augmented density-ratio learning framework tailored to causal inference. APPDRE adopts an additive projection-pursuit representation and jointly uses density-ratio and outcome information to select projection directions and basis functions relevant to downstream causal estimation. Its orthogonal greedy learning strategy with global density-ratio refitting yields exact empirical balancing over the learned basis space.   We establish non-asymptotic convergence guarantees for density 
    
[^22]: 循环与潜在变量存在情形下基于局部约束的因果发现

    Local Constraint-Based Causal Discovery in the Presence of Cycles and Latent Variables

    [https://arxiv.org/abs/2612.36205](https://arxiv.org/abs/2612.36205)

    本文提出了一种在同时存在循环和潜在变量的情况下仍然可靠且完备的局部约束式因果发现算法，能够恢复与全局因果发现一致的目标变量周边因果结构。

    

    局部因果发现具有重要的实际意义，因为许多实际需求只需要识别围绕单个目标变量的因果结构，而无需恢复整个全局结构。然而，现有的局部方法通常假设因果图是无环的或不存在潜在变量。我们研究了循环和潜在变量同时存在时的局部因果发现问题。我们首先刻画了一个足以完成目标特定结构学习的局部区域，并建立了局部学习到的因果信息与全局发现所获得的信息之间的一致性关系。基于这些结果，我们提出了一种局部的基于约束的算法，并证明在标准假设下，该算法是可靠且完备的，能够恢复与全局因果发现相同的目标变量周围可识别结构。在随机结构和真实世界结构上的大量实验证明了我们方法的有效性和高效性。

    arXiv:2612.36205v1 Announce Type: new  Abstract: Local causal discovery is of practical importance because many practical needs call only for identifying the causal structure surrounding a single target variable, making recovery of the entire global structure unnecessary. However, existing local methods typically assume acyclicity or the absence of latent variables. We study local causal discovery when cycles and latent variables are both present. We first characterize a local region sufficient for target-specific structure learning and establish which locally learned causal information is consistent with that obtained from global discovery. Building on these results, we propose a local constraint-based algorithm and prove that, under standard assumptions, it is sound and complete, recovering the same identifiable structure around the target as global causal discovery. Extensive experiments on random and real-world structures demonstrate the effectiveness and efficiency of our method.
    
[^23]: 子序列计数匹配并不能决定网络是否学习

    Matching Subsequence Counts Does Not Determine Whether a Network Learns

    [https://arxiv.org/abs/2612.36159](https://arxiv.org/abs/2612.36159)

    该论文证明：即使两次训练在源标签的所有固定长度子序列计数上完全匹配，其最终极限预测风险仍可能不同，表明子序列计数匹配不足以决定网络的长期学习结果。

    

    当模型在多个数据源上训练时，在某个检查点处预测风险（期望平方误差）较低的训练顺序，之后可能会失去领先优势。当两次训练切换到相同的数据混合并永远继续下去时，它们早期训练顺序的多少信息决定了最终的极限风险？我们统计源标签的所有不超过固定长度的子序列（无论是否相邻）。我们证明，对于任何这样的长度，计数可以完全一致，而极限风险却可以不同。两个高斯数据源和一个隐藏单元就足以构造出这样的例子，且该结果可推广到任意固定宽度的网络。在总体梯度流下，两次训练都遵循周期性顺序，并从相同的任意小权重出发。小权重以指数方式增长或收缩，其速率取决于训练顺序。两个顺序的速率之差至多为一个常数乘以每次访问某数据源所用时间的幂。该幂指数是匹配长度向上取整到最近的偶整数，而我们的例子恰好达到了这一指数。（原文在此处截断）

    arXiv:2612.36159v1 Announce Type: new  Abstract: When a model trains on several data sources, an order with lower prediction risk (expected squared error) at a checkpoint can lose its lead later. Once two runs switch to the same data mixture and continue forever, how much of their earlier order determines the limiting risk? We count all subsequences of source labels up to a fixed length, adjacent or not. We prove that for any such length the counts can agree while the limiting risks differ. Two Gaussian sources and one hidden unit suffice, and the result extends to any fixed width. Both runs follow periodic orders under population gradient flow, starting from the same arbitrarily small weights. Small weights grow or shrink exponentially, at a rate that depends on the order. The rates of the two orders differ by at most a constant times a power of the time per visit to a source. The exponent is the matched length rounded up to an even integer, and our examples attain it. We set weight d
    
[^24]: 基于成对比较的贝叶斯主动排序：LLM排行榜的统一框架

    Bayesian Active Ranking from Pairwise Comparisons: A Unified Framework for LLM Leaderboards

    [https://arxiv.org/abs/2612.36136](https://arxiv.org/abs/2612.36136)

    本文提出了一个贝叶斯主动排序框架，通过模型质量的联合后验分布来报告LLM排名、量化不确定性并优化比较预算，利用最小化后验期望Kemeny距离和Softmax成对风险采样策略，为Chatbot Arena等LLM排行榜提供了统一的统计方法论。

    

    Chatbot Arena是一个通过人类对成对回复的评判来对大型语言模型（LLM）进行排名的实时平台。由于人类评判成本高昂且带有噪声，该平台必须高效利用这些评判，并随着投票的到来不断重新评估其排行榜的可靠性。我们的贝叶斯框架使用模型质量的联合后验分布来报告排名、量化不确定性并规划比较预算。在每一步，我们报告使后验期望Kemeny距离最小化的排名。我们将排名可信度定义为报告满足指定准确性目标的后验概率。我们提出了Softmax成对风险（SPR），这是一种一致的采样策略，优先选择对当前排名风险贡献更大的配对。后验预测模拟可预测达到可信度目标所需的额外比较次数。在精确推断下，我们给出了报告排名的后验预测概率的下界。

    arXiv:2612.36136v1 Announce Type: cross  Abstract: Chatbot Arena is a live platform that ranks large language models (LLMs) using human judgments of paired responses. Human judgments are costly and noisy, so the platform must use them efficiently and reassess the reliability of its leaderboard as votes arrive. Our Bayesian framework uses a joint posterior over model qualities to report rankings, quantify uncertainty, and plan comparison budgets. At each step, we report the ranking that minimizes the posterior expected Kemeny distance. We define ranking credibility as the posterior probability that the report meets a specified accuracy target. We propose Softmax Pairwise Risk (SPR), a consistent sampling policy that favors pairs contributing more to the current ranking risk. Posterior predictive simulation forecasts the additional comparisons needed to reach a credibility target. Under exact inference, we give a lower bound on the posterior predictive probability of reporting a ranking 
    
[^25]: Eelbrain中基于Boosting的时间响应函数估计的Gram矩阵加速

    Gram Matrix Acceleration of Boosting-Based Temporal Response Function Estimation in Eelbrain

    [https://arxiv.org/abs/2612.36135](https://arxiv.org/abs/2612.36135)

    本文提出了一种基于Gram矩阵的L2 boosting加速方法，将时间响应函数估计中每次迭代的计算复杂度从O(TP)降至O(P)，并成功适配到Eelbrain的分段卷积、交叉验证和停止程序中。

    

    时间响应函数（TRF）用于建模随时间变化的预测变量与神经响应在不同时间延迟上的关系。在Eelbrain中，TRF可以通过boosting方法进行估计，该方法反复评估单个系数的微小变化。当分析长时间记录和大量神经响应位置时，这一过程的计算成本会变得非常高昂。我们提出了L2 boosting的一种Gram矩阵公式，将每次迭代的计算成本从O(TP)降低到O(P)，其中T为时间样本数，P=DL为TRF系数的数量（D为预测变量通道数，L为每个通道的滞后数）。该方法预先计算滞后预测变量之间的内积，并增量更新它们与残差的内积。这些依赖于预测变量的矩阵可以在不同神经目标之间共享。我们还将该公式适配到Eelbrain的分段特定卷积、交叉验证和停止程序中。

    arXiv:2612.36135v1 Announce Type: new  Abstract: Temporal response functions (TRFs) model the relationship between time-varying predictors and neural responses across different time delays. In Eelbrain, TRFs can be estimated using boosting, which repeatedly evaluates small changes to individual coefficients. This process becomes computationally expensive when long recordings and many neural response locations are analyzed. We present a Gram matrix formulation of L2 boosting that reduces the computational cost of each iteration from $O(TP)$ to $O(P)$, where $T$ is the number of time samples and $P=DL$ is the number of TRF coefficients for $D$ predictor channels with $L$ lags each. The method precomputes inner products between lagged predictors and incrementally updates their inner products with the residual. These predictor-dependent matrices can be shared across neural targets. We adapt the formulation to Eelbrain's segment-specific convolution, cross-validation and stopping procedures
    
[^26]: 基于双向证据的多尺度局部扩展最近邻

    Multiscale Local Extended Nearest Neighbors via Bidirectional Evidence

    [https://arxiv.org/abs/2612.36087](https://arxiv.org/abs/2612.36087)

    提出多尺度局部扩展最近邻（ML-ENN），通过在多个邻域尺度上融合正向与反向的局部类别证据，构建了尺度不变、具备理论保证且在16个公开数据集上超越调参后KNN和ENN的分类方法。

    

    扩展最近邻（ENN）分类通过同时考虑查询样本的邻居以及将该查询视为邻居的训练样本，对普通 k 近邻（KNN）分类进行了改进。然而，其全局一致性目标仅使用单一的邻域尺度，并且可能受到图中与查询无关区域的影响。我们提出了多尺度局部扩展最近邻（ML-ENN），它在多个邻域尺度上融合局部半径归一化的正向与反向类别证据。所得的评分对全局距离缩放具有不变性，将加权 KNN 以及带正向回退的反向分类作为其极限情形，并具有显式的标签扰动界。在 16 个公开数据集上的重复评估表明，ML-ENN 获得了最佳的平均排名。与调参后的 KNN 相比，它在平衡准确率和宏 F1 上均有显著提升；与调参后的 ENN 相比，其宏 F1 也有所改进。组件消融实验显示其优势……

    arXiv:2612.36087v1 Announce Type: cross  Abstract: Extended nearest neighbor (ENN) classification improves on ordinary k-nearest neighbors (KNN) by considering both the neighbors of a query and training samples for which the query becomes a neighbor. Its global coherence objective, however, uses one neighborhood scale and can be influenced by graph regions unaffected by a query. We introduce Multiscale Local Extended Nearest Neighbors (ML-ENN), which fuses locally radius-normalized forward and reverse class evidence over several neighborhood sizes. The resulting score is invariant to global distance scaling, contains weighted KNN and reverse-directed classification with a forward fallback as limiting cases, and admits an explicit label-perturbation bound. Repeated evaluation on 16 public datasets gives ML-ENN the best mean rank. It significantly improves balanced accuracy and macro-F1 over tuned KNN, and also improves macro-F1 over tuned ENN. Component ablations show that the advantage
    
[^27]: 部分缺失学习中的统计障碍与算法

    Statistical Obstructions and Algorithms in Learning with Partial Missingness

    [https://arxiv.org/abs/2612.36050](https://arxiv.org/abs/2612.36050)

    该论文首次系统研究了部分缺失（坐标级缺失）下的可实现污染模型学习问题，揭示了与全有或全无缺失情形截然不同的统计与计算现象，并在高斯均值估计中确定了 $\alpha = \Theta(\varepsilon)$ 处的信息论转变。

    

    我们考虑高维观测数据存在缺失坐标时的参数估计任务。我们关注可实现污染模型，其中 $\varepsilon$ 比例的观测数据受到任意的（且未知的）非随机缺失机制影响，而其余数据则完全随机缺失。以往工作集中在重要的全有或全无缺失模式情形（即每个数据点要么完全缺失、要么完全被观测），而部分缺失模式在很大程度上尚未被探索。我们研究了部分可实现污染下的学习问题，即样本的每个坐标都可能被单独缺失，并展示了与全有或全无情形形成鲜明对比的新颖统计与计算现象。对于以精度 $\alpha$ 进行的 $L_2$ 范数下高斯均值估计，我们识别出在 $\alpha = \Theta(\varepsilon)$ 处的信息论转变。当 $\alpha < c\varepsilon$……

    arXiv:2612.36050v1 Announce Type: cross  Abstract: We consider parameter estimation tasks when high-dimensional observations have missing coordinates. We focus on the realizable contamination model, where an $\varepsilon$-fraction of the observations are subject to an arbitrary (and unknown) missing not at random mechanism, while the rest are missing completely at random. Prior work has focused on the important case where the missing patterns are all-or-nothing (i.e., each datapoint is either entirely missing or completely observed), leaving partial missing patterns largely unexplored. We study learning under partial realizable contamination, where each coordinate of a sample may be missing individually, showing novel statistical and computational phenomena that stand in stark contrast to the all-or-nothing case.   For Gaussian mean estimation in $L_2$ norm with accuracy $\alpha$, we identify an information-theoretic transition at $\alpha = \Theta(\varepsilon)$. When $\alpha < c \varep
    
[^28]: 熵正则最优传输中的极小极大估计

    Minimax estimation in entropic optimal transport

    [https://arxiv.org/abs/2612.36049](https://arxiv.org/abs/2612.36049)

    本文首次建立了熵正则最优传输代价及其最优耦合密度估计的极小极大最优速率，揭示了在正则化参数与样本量的联合标度下于 ε ≍ n^{-s/d} 处发生的相变现象，并给出了耦合密度一致相合估计可行的充要条件。

    

    我们研究了在样本量 n 和正则化参数 ε 下联合估计熵正则最优传输代价及其最优耦合密度的极小极大风险。对于 [0,1]^d 上代价为 ‖x−y‖^p 的情形（其中 p>0，s=p∧2，且 d>2s），我们分别在绝对损失下估计代价、在平方 Hellinger 损失下估计耦合密度时，建立了极小极大速率 n^{-s/d}∧n^{-1/2}ε^{1-d/(2s)} 和 1∧n^{-1/2}ε^{-d/(2s)}（下界在对数因子范围内成立）。前一速率对 0<ε≤1 成立，后一速率对 0<ε≤c_{d,p}/log n 成立，其中 c_{d,p}>0 是足够小的常数。因此，这两个估计问题均在 ε ≍ n^{-s/d} 处呈现相变现象。特别地，耦合密度的一致相合估计当且仅当 n ε^{d/s}→∞ 时才可能实现。通过关联 Bregman 散度的增长行为（摘要在此处被截断）……

    arXiv:2612.36049v1 Announce Type: cross  Abstract: We study the minimax risk of estimating the entropic optimal transport cost and the density of its optimal coupling jointly in the sample size $n$ and the regularization parameter $\varepsilon$. For the cost $\|x-y\|^p$ on $[0,1]^d$ with $p>0$, $s=p\wedge2$, and $d>2s$, we establish the minimax rates $n^{-s/d}\wedge n^{-1/2}\varepsilon^{1-d/(2s)}$ and $1\wedge n^{-1/2}\varepsilon^{-d/(2s)}$ for estimating the cost under absolute loss and the coupling density under squared Hellinger loss, respectively, up to logarithmic factors in the lower bounds. The former holds for $0<\varepsilon\leq1$ and the latter for $0<\varepsilon\leq c_{d,p}/\log n$ where $c_{d,p} >0$ is a sufficiently small constant. Thus, both problems exhibit a phase transition at $\varepsilon\asymp n^{-s/d}$. In particular, uniformly consistent estimation of the coupling density is possible if and only if $n\varepsilon^{d/s}\to\infty$. By relating the growth of the Bregman
    
[^29]: 用于评估大语言模型作为合成参与者的贝叶斯框架

    A Bayesian Framework for Evaluating Large Language Models as Synthetic Participants

    [https://arxiv.org/abs/2612.35815](https://arxiv.org/abs/2612.35815)

    该论文提出了一个结合生成式认知模型、摊销贝叶斯推断和自适应实验设计的贝叶斯测量框架，用于评估大语言模型作为合成参与者的可靠性、人类相似性与跨任务一致性，发现LLM响应虽更可预测但缺乏人类偏好的多样性，且自适应查询可减少50-75%的试验次数。

    

    使用大语言模型（LLM）作为合成参与者的一个核心挑战是确定其响应能够支持哪些推断。我们引入了一个通用的测量框架，该框架结合了生成式认知模型、摊销贝叶斯推断和自适应实验设计，能够高效评估可靠性、推断偏好的人类相似性以及跨任务一致性。通过比较924名人类和五个大语言模型对风险性奖励和延迟奖励的估值，我们发现合成响应更具可预测性，但在风险态度上表现出明显更低的方差，且时间折扣要浅得多。角色设定提示能够改变典型偏好，但几乎无法恢复在人类中观察到的多样性。提供跨任务响应历史对于恢复人类中风险容忍度与耐心之间的关联也几乎没有帮助。最后，自适应查询能够以减少50-75%的试验次数实现较低的估计误差。

    arXiv:2612.35815v1 Announce Type: cross  Abstract: A central challenge in using large language models (LLMs) as synthetic participants is determining which inferences their responses can support. We introduce a general measurement framework that combines generative cognitive models, amortized Bayesian inference, and adaptive experimental design. It enables efficient assessment of reliability, human-likeness of inferred preferences, and cross-task consistency. Comparing valuations of risky and delayed rewards in 924 humans and five LLMs, we find that synthetic responses are more predictable, but exhibit markedly lower variance in risk attitudes and much shallower temporal discounting. Profile prompting shifts typical preferences but recovers little of the diversity observed in humans. Providing cross-task response histories does little to recover the human association between risk tolerance and patience. Finally, adaptive querying achieves low estimation error with 50-75% fewer trials. 
    
[^30]: 一种可靠的AI驱动Kaplan-Meier估计器

    A reliable AI-powered Kaplan-Meier estimator

    [https://arxiv.org/abs/2612.17321](https://arxiv.org/abs/2612.17321)

    该论文提出了一种AI驱动的Kaplan-Meier估计器，通过结合临床试验数据、未入组人群的协变量以及机器学习事件时间预测器来估计总体生存函数，同时继承了经典Kaplan-Meier估计器的一致性和渐近正态性等优良统计性质。

    

    临床试验的一个主要失败模式是入组患者数量过少，从而无法得出有意义的结论，尤其是当所关心的结局是事件时间时——即直到某个不良事件（如心脏事件或癌症进展）发生所经历的时间——而我们可能无法观察到每位患者的该结局。假设我们还能获得来自同一人群的更多个体的协变量信息，这些个体并未参与试验，其结局也是未知的。我们提出了一种针对总体生存函数的非参数估计器，即AI驱动的Kaplan-Meier估计器，它将试验数据、这些仅有协变量信息的个体的协变量，以及任意机器学习事件时间预测器相结合。该估计器建立在著名的Kaplan-Meier估计器之上，并继承了其优良的统计性质：无论事件时间分布如何，它都是总体生存函数的一致且渐近正态的估计器。

    arXiv:2612.17321v1 Announce Type: cross  Abstract: A major failure mode for clinical trials is enrolling too few patients to draw meaningful conclusions, particularly when the outcome of interest is an event time---the duration of time until some adverse event, such as a cardiac event or cancer progression---which we may not observe for every patient. Suppose one also has access to the covariates of many more individuals from the same population, who are not in the trial and whose outcomes are unknown. We describe a nonparametric estimator for the population survival function, the AI-powered Kaplan-Meier estimator, that combines the trial data, the covariates of these covariate-only individuals, and any machine-learning predictor of event times. The estimator builds upon the celebrated Kaplan-Meier estimator and inherits its favorable statistical properties: it is a uniformly consistent and asymptotically normal estimator of the population survival function, regardless of the event-tim
    
[^31]: 基于流形的多批次高维噪声数据对齐与整合：扩散视角

    Manifold-Based Alignment and Integration of Multi-Batch High-Dimensional Noisy Data: A Diffusion Perspective

    [https://arxiv.org/abs/2612.12142](https://arxiv.org/abs/2612.12142)

    提出了一种基于扩散的流形对齐算法MAMBA，通过仅构建跨批次亲和度、批次大小加权和自适应带宽选择，实现多批次高维噪声数据的对齐与整合。

    

    我们研究了多个独立采样、共享共同潜在流形结构但受批次特定几何畸变、采样变异和噪声影响的高维数据集的对齐与整合问题。我们提出了一种基于扩散的多批次对齐算法，命名为基于流形的对齐与多批次生物数据分析（MAMBA），该算法仅在不同批次之间构建亲和度，将所有批次内的亲和度块设为零，应用批次大小加权，并将所得矩阵归一化为马尔可夫转移矩阵。该跨批次转移矩阵的谱嵌入为整合提供了统一的低维表示，并为对齐提供了批次特定的嵌入。我们还引入了一种自适应带宽选择程序，将特定配对的跨批次距离分位数与全局谱稳定性准则相结合。在理论方面，我们……（摘要原文在此处截断）

    arXiv:2612.12142v1 Announce Type: cross  Abstract: We study the problem of aligning and integrating multiple independently sampled high-dimensional datasets that share a common latent manifold structure but are affected by batch-specific geometric distortions, sampling variation, and noise. We propose a diffusion-based multibatch alignment algorithm, {coined {\em Manifold-based Alignment and Multi-batch Biological data Analysis} (MAMBA)}, that constructs affinities only across different batches, sets all within-batch affinity blocks to zero, applies batch-size weighting, and normalizes the resulting matrix into a Markov transition matrix. The spectral embedding of this cross-batch transition matrix provides a unified low-dimensional representation for integration and batch-specific embeddings for alignment. We also introduce an adaptive bandwidth-selection procedure that combines pair-specific cross-batch distance quantiles with a global spectral-stability criterion. Theoretically, we 
    
[^32]: 基于锚定张量表示的神经网络非参数函数回归

    Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation

    [https://arxiv.org/abs/2612.04210](https://arxiv.org/abs/2612.04210)

    该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。

    

    我们基于锚定张量表示，为基于神经网络的非参数函数回归开发了一种新颖的误差分析框架。锚定张量表示通过基函数得分之间的交互作用来表达回归泛函，并允许任意高阶的交互作用。涉及尾部得分的交互作用集体强度的衰减控制着截断误差，而限制每个乘积中快速变化因子的数量则控制着逼近所保留项的代价。在这些条件下，我们构建了具有有界系数的ReLU网络，该网络能够为那些逼近误差对输出影响更大的因子分配更多的分辨率。对于无界的次高斯函数型输入，超额风险随样本量呈多项式速度下降。超额风险的上界与下界在仅相差样本量的对数因子范围内相匹配。一种数据驱动的复杂度惩罚最小二乘方法（摘要在此处截断）

    arXiv:2612.04210v1 Announce Type: cross  Abstract: We develop a novel error analysis framework for neural network-based nonparametric functional regression based on an anchored tensor representation. The anchored tensor representation expresses the regression functional through interactions among basis scores and allows interactions of arbitrarily high order. Decay in the collective strength of interactions involving tail scores controls truncation error. Limiting the number of rapidly varying factors within each product controls the cost of approximating the retained terms. Under these conditions, we construct ReLU networks with bounded coefficients that allocate more resolution to factors whose approximation errors have greater effects on the output. The excess risk decreases polynomially with sample size for unbounded sub-Gaussian functional inputs. The excess risk upper and lower bounds match up to logarithmic factors in the sample size. A data-driven complexity-penalized least-squ
    
[^33]: 无需交叉拟合的条件Z估计正交推断：一种分布最近邻方法

    Orthogonal Inference for Conditional Z-Estimation without Cross-Fitting: A Distributional Nearest-Neighbor Approach

    [https://arxiv.org/abs/2610.38965](https://arxiv.org/abs/2610.38965)

    该论文提出了一种无需交叉拟合的条件Z估计正交推断方法，利用基于U统计量的分布最近邻（DNN）程序在报告点附近局部化估计方程，在全样本干扰预测下实现了具有渐近正态性的逐点推断，并可应用于异质性处理效应等条件参数的估计。

    

    估计条件参数（如异质性处理效应）通常需要丰富的协变量调整，即使这些参数仅在少数几个维度上报告。在全样本上拟合干扰函数使得所有观测值都可用于调整，但这会在拟合得分与被评估的观测值之间产生依赖性，这种依赖性通常通过交叉拟合来避免。我们为恰好识别的条件仿射矩方程开发了基于全样本干扰预测的逐点推断方法，并将条件平均处理效应作为其特例加以涵盖。我们利用分布最近邻（DNN）——一种基于U统计量的平均程序——将估计方程在报告点附近进行局部化。在局部设计、正交性、预测精度以及定量删除稳定性等充分条件下，经过缩放的估计量收敛于正态分布。（注：原文摘要在此处被截断）

    arXiv:2610.38965v2 Announce Type: replace  Abstract: Estimating conditional parameters, such as heterogeneous treatment effects, often requires rich covariate adjustment, even when the parameters are reported along only a few dimensions. Fitting nuisance functions on the full sample makes all observations available for adjustment, but creates dependence between fitted scores and the observations at which they are evaluated, which is typically avoided by cross-fitting. We develop pointwise inference with full-sample nuisance predictions for exactly identified conditional affine moment equations, recovering conditional average treatment effects as a special case. We localize the estimating equations around the reporting point using distributional nearest neighbors (DNN), a U-statistic-based averaging procedure. Under sufficient conditions on the local design, orthogonality, prediction accuracy and quantitative deletion stability, the scaled estimator converges to a normal distribution wh
    
[^34]: 基于扰动实验与群体规模单细胞数据的多尺度混杂与测量误差下的因果通路分析

    Causal Path Analysis from Perturbational and Population-Scale Single-Cell Data with Multiscale Confounding and Measurement Error

    [https://arxiv.org/abs/2609.16510](https://arxiv.org/abs/2609.16510)

    该论文提出了一个整合单细胞扰动实验与群体规模单细胞数据的因果通路分析框架，利用多尺度替代变量方法和变量误差校正来处理混杂因素与测量误差，并为高维估计提供了理论保证。

    

    单细胞扰动实验提供了基因调控的因果信息，而群体规模的单细胞研究则刻画了人类群体中的基因表达与表型。我们开发了一个整合这两种互补数据源进行因果通路分析的框架。我们并不假设扰动实验得到的基因网络可以直接迁移到目标群体，而是利用外部学习到的祖先关系来约束网络拓扑结构，并从群体数据中重新估计网络的直接边及其效应。为解决多尺度单细胞测量中的潜在异质性和测量误差问题，我们开发了一种在细胞和受试者两个层面运行的替代变量方法，并结合变量误差校正用于网络回归和结局回归。我们为混杂因素的恢复以及网络和基因-结局效应的高维估计建立了理论保证。模拟实验

    arXiv:2609.16510v1 Announce Type: cross  Abstract: Single-cell perturbation experiments provide causal information on gene regulation, whereas population-scale single-cell studies characterize gene expression and phenotypes in human populations. We develop a framework that integrates these complementary data sources for causal path analysis. Rather than assuming that a perturbational gene network transfers directly to the target population, we use externally learned ancestral relationships to constrain the network topology and re-estimate its direct edges and effects from population data. To address latent heterogeneity and measurement error in multiscale single-cell measurements, we develop a surrogate-variable procedure operating at both the cell and subject levels, combined with errors-in-variables correction for network and outcome regressions. We establish theoretical guarantees for confounder recovery and high-dimensional estimation of network and gene-outcome effects. Simulation
    
[^35]: 合作的涌现：一种声誉调制的强化学习

    Emergence of cooperation: A reputation-modulated reinforcement learning

    [https://arxiv.org/abs/2608.20016](https://arxiv.org/abs/2608.20016)

    本文提出一种基于声誉调制的Q学习空间囚徒困境模型，发现声誉作为信息能显著促进合作涌现，并导致合作到背叛的不连续相变。

    

    声誉被广泛认为是维持合作的关键机制。然而，大多数现有的博弈论模型主要将声誉视为一种外部因素，用于调节收益、交互结构或策略更新规则。在许多社会情境中，声誉主要作为信息运作——它塑造个体如何解读自身经验并评估他人行为。为弥合这一差距，我们提出了一种基于强化学习范式的空间囚徒困境博弈，其中配备Q学习的智能体通过局部定义的声誉指标整合个体和社会信息以指导其决策。我们的结果表明，声誉调制的学习显著促进了合作行为的涌现，并且随着诱惑增加，我们观察到从完全合作到完全背叛的不连续相变。合作通过声誉机制在空间中传播。

    arXiv:2608.20016v1 Announce Type: cross  Abstract: Reputation is widely recognized as a key mechanism for sustaining cooperation. However, most existing game-theoretic models treat reputation primarily as an external factor that modulates payoffs, interaction structures, or strategy update rules. In many social contexts, though, reputation operates primarily as information -- it shapes how individuals interpret their own experiences and assess the behavior of others. To bridge this gap, we propose a spatial prisoner's dilemma game grounded in the reinforcement learning paradigm, in which agents equipped with Q-learning integrate both individual and social information via a locally defined reputation metric to guide their decisions. Our results reveal that reputation-modulated learning significantly promotes the emergence of cooperative behavior, and we observe a discontinuous phase transition from full cooperation to full defection as the temptation increases. Cooperation spreads throu
    
[^36]: 面向高维输出的高斯过程潜在因子回归

    Gaussian Process Latent Factor Regression for High-Dimensional Outputs

    [https://arxiv.org/abs/2606.06576](https://arxiv.org/abs/2606.06576)

    该论文提出一种联合学习压缩与预测的高斯过程潜在因子回归方法：将每个输出建模为低维潜在状态的线性-高斯解码，并解析边缘化解码器权重，从而在单一目标中耦合压缩与预测，且可扩展至高维输出，克服了 PCA-GP 等先压缩后预测方法依赖重构型基而非预测型基的局限。

    

    在科学研究领域，回归任务通常需要从少量训练样本中预测高维输出。多输出高斯过程在低数据量情形下表现出色，但当输出维度很高时，灵活的输出耦合关系难以从少量样本中可靠估计。诸如 PCA-GP（主成分分析加高斯过程回归）之类的“先压缩后预测”流程虽能处理高输出维度，但其依赖的是为重构而非预测优化的基。本文研究了一种简单的替代方法，可联合学习压缩与预测。具体而言，我们将每个输出表示为对一个低维潜在状态的线性-高斯解码，该潜在状态服从输入上的高斯过程先验。随后，通过解析地边缘化解码器权重，我们将压缩与预测耦合在一个可扩展至高维输出的单一目标函数中。我们利用该方法构建了一个空间分辨……（摘要在此处截断）

    arXiv:2606.06576v3 Announce Type: replace  Abstract: In the sciences, regression tasks often require predicting high-dimensional outputs from few training examples. Multi-output Gaussian processes excel in low-data regimes, but flexible output coupling can be difficult to estimate reliably from few examples when outputs are high-dimensional. Compress-then-predict pipelines such as PCA-GP (principal component analysis plus Gaussian process regression) handle high output dimensionality, but rely on bases optimized for reconstruction rather than prediction. Here we study a simple alternative that learns compression and prediction jointly. Concretely, we represent each output as a linear-Gaussian decoding of a low-dimensional latent state drawn from a Gaussian process prior over the inputs. Then, by analytically marginalizing the decoder weights, we couple compression and prediction in a single objective that scales to high-dimensional outputs. We use this approach to build a spatially res
    
[^37]: 利用深度学习测量K2红巨星的周期间距与全球地震学参数

    Period spacings and global seismic parameters for K2 red giants using deep learning

    [https://arxiv.org/abs/2605.08051](https://arxiv.org/abs/2605.08051)

    本文首次利用深度学习从K2短基线数据中自动测量红巨星的引力模周期间距，无需背景拟合，显著扩展了恒星核心探测的样本范围。

    

    arXiv:2605.08051v2 公告类型：替换-交叉 摘要：红巨星的引力模周期间距（DPi_1）直接探测恒星核心，约束其结构、质量和演化状态。其测量需要解析狭窄且密集分布的混合模，迄今依赖于开普勒四年的基线数据。从K2典型的约80天短基线中恢复DPi_1，在群体尺度上尚未充分探索。我们开发了一种自动化机器学习技术，用于从单次K2巡天光度测量中测量红巨星的全球地震学参数和引力模周期间距。两个深度残差神经网络以约80天光变曲线的全分辨率功率谱作为输入，无需背景拟合或模式识别，直接输出每个参数的概率分布，从而提供点估计和不对称不确定性。它们基于约800万个合成光谱进行训练，并在保留的合成数据及开普勒数据上进行评估。

    arXiv:2605.08051v2 Announce Type: replace-cross  Abstract: Gravity-mode period spacings (DPi_1) of red giants probe the stellar core directly, constraining its structure, mass and evolutionary state. Their measurement requires resolving narrow, densely spaced mixed modes and has so far relied on the four-year baseline of Kepler. Recovering DPi_1 from the much shorter (~80-day) baselines typical of K2 remains largely unexplored at the ensemble scale. We develop an automated machine-learning technique to measure global asteroseismic parameters and gravity-mode period spacings for red giants from single-campaign K2 photometry. Two deep residual neural networks take the full-resolution power spectrum of an ~80-day light curve as input, without background fitting or mode identification, and return a probability distribution for each parameter, yielding a point estimate and asymmetric uncertainties. They are trained on ~8 million synthetic spectra and evaluated on held-out synthetics, on Kep
    
[^38]: Portmanteau 定理的一个自包含证明

    A Self-Contained Proof of the Portmanteau Theorem

    [https://arxiv.org/abs/2604.00848](https://arxiv.org/abs/2604.00848)

    本文提出了 Portmanteau 定理的一个自包含的循环证明，通过借助 Skorokhod 表示定理与标准收敛定理替代零散的 ε-δ 逼近，使整个论证保持严格的概率性。

    

    弱收敛，也称为依分布收敛，形式化了随机变量序列逐渐稳定于某个固定极限分布这一思想。虽然弱收敛对于一维随机变量在几何上是直观的，但对于高维随机向量，验证弱收敛变得十分繁琐。Portmanteau 定理通过提供弱收敛的七种等价刻画来解决这一复杂性。本文给出了 Portmanteau 定理的一个自包含的循环证明，并在证明之前对其发展历程进行了简要的历史回顾以及必要的预备知识介绍。本文的证明不依赖于零散的 ε-δ 逼近，而是利用 Skorokhod 表示定理和标准收敛定理，使论证始终保持严格的概率性。

    arXiv:2604.00848v3 Announce Type: replace-cross  Abstract: Weak convergence, also known as convergence in distribution, formalizes the idea of a sequence of random variables gradually stabilizing toward a fixed limiting distribution. While weak convergence is geometrically intuitive for one-dimensional random variables, verifying it becomes cumbersome for random vectors in higher dimensions. The Portmanteau Theorem addresses this complexity by providing seven equivalent characterizations of weak convergence. This paper presents a self-contained cyclic proof of the Portmanteau Theorem, preceded by a brief historical overview of its development and necessary preliminaries. Rather than relying on disjointed $\varepsilon$-$\delta$ approximations, the proof presented leverages Skorokhod's Representation Theorem and standard convergence theorems to keep the argument strictly probabilistic.
    
[^39]: 关于高效全局优化算法累积遗憾的研究

    On the Cumulative Regret of Efficient Global Optimization

    [https://arxiv.org/abs/2603.25311](https://arxiv.org/abs/2603.25311)

    本文首次揭示了经典EGO算法在RKHS设定下可产生线性累积遗憾（非无遗憾算法），而实践中常用的带正块参数的EGO则具有次线性累积遗憾，是无遗憾算法。

    

    高效全局优化（EGO）是目前应用最广泛的无噪声贝叶斯优化算法之一，它将高斯过程（GP）代理模型与期望改进（EI）采集函数相结合。尽管EGO广受欢迎，其累积遗憾行为尚未被完全理解。在实践中，EGO通常会在高斯过程协方差矩阵中添加一个小的正块参数（或抖动项）以提高数值稳定性。本文为EGO建立了两个累积遗憾结果。第一，我们证明在标准的频率学派RKHS设定下，经典EGO可能产生线性累积遗憾，因此并非无遗憾算法。为证明这一结果，我们构建了一个以Matérn（ν = 2.5）RKHS函数为目标的一维反例，并用全局最小值点初始化经典EGO。第二，我们证明带正块参数的EGO具有次线性累积遗憾，因此在广泛的……（摘要截断）

    arXiv:2603.25311v2 Announce Type: replace-cross  Abstract: Efficient global optimization (EGO) is one of the most widely used noise-free Bayesian optimization algorithms, combining a Gaussian process (GP) surrogate with the expected improvement (EI) acquisition function. Despite its popularity, the cumulative regret behavior of EGO has not been fully understood. In practice, EGO is commonly implemented with a small positive nugget (or jitter) added to the GP covariance matrix to improve its numerical stability. We establish two cumulative regret results for EGO. First, we show that under a standard frequentist RKHS setting, classic EGO can incur linear cumulative regret and thus is not a no-regret algorithm. To prove this result, we construct a one-dimensional counterexample with a Mat\'ern ({\nu} = 2.5) RKHS objective and initialize classic EGO with the global minimizer. Second, we show that EGO with a positive nugget has sublinear cumulative regret and is therefore no-regret for wide
    
[^40]: 基于随机化算法的序列回归学习

    Sequential Regression Learning with Randomized Algorithms

    [https://arxiv.org/abs/2507.03759](https://arxiv.org/abs/2507.03759)

    本文提出名为“随机化SINDy”的序列机器学习算法，以概率方法处理具有时间依赖结构的动态数据，其PAC学习性质经泛函分析严格证明，并借助特征增强与Tikhonov正则化在真实数据的回归和二分类任务中验证了有效性。

    

    本文提出了“随机化SINDy”，这是一种专为具有时间依赖结构的动态数据设计的序列机器学习算法。该算法采用概率方法，其PAC（可能近似正确）学习性质通过泛函分析的数学理论得到严格证明。该算法利用学习到的预测器概率分布进行动态预测，通过梯度下降和近端算法更新权重以维持有效的概率密度。该算法受SINDy（Brunton等人，2016）启发，融合了特征增强和Tikhonov正则化。对于多元正态分布的权重，省略了近端算法步骤以专注于参数估计。通过使用真实世界数据进行回归和二分类的实验结果，证明了该算法的有效性。

    arXiv:2507.03759v3 Announce Type: replace-cross  Abstract: This paper presents ``randomized SINDy", a sequential machine learning algorithm designed for dynamic data that has a time-dependent structure. It employs a probabilistic approach, with its PAC learning property rigorously proven through the mathematical theory of functional analysis. The algorithm dynamically predicts using a learned probability distribution of predictors, updating weights via gradient descent and a proximal algorithm to maintain a valid probability density. Inspired by SINDy (Brunton et al. 2016), it incorporates feature augmentation and Tikhonov regularization. For multivariate normal weights, the proximal step is omitted to focus on parameter estimation. The algorithm's effectiveness is demonstrated through experimental results in regression and binary classification using real-world data.
    
[^41]: 有限度量空间上的幅度是否是“泛型连续的”？

    Is magnitude 'generically continuous' for finite metric spaces?

    [https://arxiv.org/abs/2501.08745](https://arxiv.org/abs/2501.08745)

    本文证明了有限度量空间的幅度在Gromov-Hausdorff空间上处处不连续，但提供了其可能是“泛型连续的”证据，并论证了泛型稳定性才是拓扑数据分析应用中真正重要的性质。

    

    幅度是度量空间的一个实值不变量，在有限情形下，它可以被理解为记录当度量尺度变化时空间中“有效点的数量”。受拓扑数据分析中应用的启发，本文研究了幅度的稳定性，即其关于Gromov-Hausdorff拓扑的连续性质。我们证明了幅度在有限度量空间的Gromov-Hausdorff空间上处处不连续。然而，我们找到了证据表明幅度可能是“泛型连续的”，也就是说，泛型Gromov-Hausdorff极限会被幅度所保持。我们进一步论证，事实上，“泛型稳定性”才是决定其实际适用性的关键所在。

    arXiv:2501.08745v3 Announce Type: replace-cross  Abstract: Magnitude is a real-valued invariant of metric spaces which, in the finite setting, can be understood as recording the 'effective number of points' in a space as the scale of the metric varies. Motivated by applications in topological data analysis, this paper investigates the stability of magnitude: its continuity properties with respect to the Gromov-Hausdorff topology. We show that magnitude is nowhere continuous on the Gromov-Hausdorff space of finite metric spaces. Yet, we find evidence to suggest that it may be 'generically continuous', in the sense that generic Gromov-Hausdorff limits are preserved by magnitude. We make the case that, in fact, 'generic stability' is what matters for applicability.
    
[^42]: 拟贝叶斯序贯反卷积

    Quasi-Bayesian sequential deconvolution

    [https://arxiv.org/abs/2408.14402](https://arxiv.org/abs/2408.14402)

    提出一种基于牛顿递归算法的拟贝叶斯非参数方法，实现流式数据下计算成本恒定、可扩展至海量数据的序贯密度反卷积，同时支持不确定性量化并具有 $L^1$ 一致性。

    

    密度反卷积是一类逆问题，即从被加性噪声污染的观测中估计概率密度。该问题传统上在静态或批处理环境下被研究，但随着流式数据的日益普及，现有的频率学派与贝叶斯方法在此类场景下面临严重的计算瓶颈。我们基于牛顿递归算法开发了一种用于序贯密度反卷积的拟贝叶斯非参数方法。所得估计易于计算，且可扩展至海量数据集，因为随着新数据的到来，每个观测的计算成本保持恒定。拟贝叶斯解释使得不确定性量化成为可能：局部和一致中心极限定理分别给出了渐近可信区间和可信带。在频率学派的数据生成模型下，我们为所提出的估计建立了 $L^1$ 一致性，并证明其渐近地与该估计相吻合。

    arXiv:2408.14402v4 Announce Type: replace-cross  Abstract: Density deconvolution is the inverse problem of estimating a probability density from observations contaminated by additive noise. Traditionally studied in static or batch settings, it increasingly arises with streaming data, where existing frequentist and Bayesian procedures face substantial computational bottlenecks. We develop a quasi-Bayesian nonparametric method for sequential density deconvolution based on Newton's recursive algorithm. The resulting estimate is straightforward to evaluate and scalable to massive datasets, as its per-observation computational cost remains constant as new data arrive. The quasi-Bayesian interpretation enables uncertainty quantification: local and uniform central limit theorems yield asymptotic credible intervals and bands, respectively. Under a frequentist data-generating model, we establish $L^1$-consistency for the proposed estimate and show that it asymptotically agrees with the estimate
    
[^43]: 算法稳定性是否可检验？计算约束下的统一框架

    Is Algorithmic Stability Testable? A Unified Framework under Computational Constraints

    [https://arxiv.org/abs/2405.15107](https://arxiv.org/abs/2405.15107)

    该论文提出了一个计算约束下量化算法稳定性检验难度的统一框架，将稳定性可检验性的研究从不可数无限空间的不可能结果扩展到任意数据空间。

    

    算法稳定性是学习理论中的一个核心概念，它量化了算法对训练数据微小变化的敏感程度。如果一个学习算法满足某些稳定性性质，这将带来许多重要的下游影响，例如泛化能力、鲁棒性和可靠的预测推断。因此，验证特定算法是否满足稳定性是一个重要且具有实际意义的问题。然而，近期的研究结果表明，在数据位于不可数无限空间（如实值数据）的设定下，仅凭来自未知分布的有限数据，对黑盒算法的稳定性进行检验是不可能的。在这项工作中，我们将这一问题扩展到更广泛的设定范围，其中数据可以位于任何空间——例如类别型数据。我们开发了一个统一的框架来量化检验算法稳定性的难度……

    arXiv:2405.15107v3 Announce Type: replace-cross  Abstract: Algorithmic stability is a central notion in learning theory that quantifies the sensitivity of an algorithm to small changes in the training data. If a learning algorithm satisfies certain stability properties, this leads to many important downstream implications, such as generalization, robustness, and reliable predictive inference. Verifying that stability holds for a particular algorithm is therefore an important and practical question. However, recent results establish that testing the stability of a black-box algorithm is impossible, given limited data from an unknown distribution, in settings where the data lies in an uncountably infinite space (such as real-valued data). In this work, we extend this question to examine a far broader range of settings, where the data may lie in any space---for example, categorical data. We develop a unified framework for quantifying the hardness of testing algorithmic stability, which es
    
[^44]: 基于深度非平稳核的时空点过程

    Spatio-temporal point processes with deep non-stationary kernels

    [https://arxiv.org/abs/2211.11179](https://arxiv.org/abs/2211.11179)

    本文提出一种基于深度神经网络的非平稳影响核，通过新颖的低秩分解高效建模非平稳时空点过程，兼顾计算效率与建模性能。

    

    点过程数据在现代应用中日益普遍，例如社交网络、医疗保健和金融等领域。尽管流行的循环神经网络（RNN）模型对点过程数据具有强大的表达能力，但由于其循环结构，它们可能无法成功捕捉数据中复杂的非平稳依赖关系。另一类流行的点过程数据深度模型基于用神经网络表示影响核（而非强度函数）。我们采用后一种方法，开发了一种新的深度非平稳影响核，可用于建模非平稳时空点过程。其主要思想是利用一种新颖且通用的低秩分解来近似影响核，从而通过深度神经网络实现高效表示、计算效率和更优的性能。我们还采用了一种新方法来保持非负性约束……

    arXiv:2211.11179v2 Announce Type: replace  Abstract: Point process data are becoming ubiquitous in modern applications, such as social networks, health care, and finance. Despite the powerful expressiveness of the popular recurrent neural network (RNN) models for point process data, they may not successfully capture sophisticated non-stationary dependencies in the data due to their recurrent structures. Another popular type of deep model for point process data is based on representing the influence kernel (rather than the intensity function) by neural networks. We take the latter approach and develop a new deep non-stationary influence kernel that can model non-stationary spatio-temporal point processes. The main idea is to approximate the influence kernel with a novel and general low-rank decomposition, enabling efficient representation through deep neural networks and computational efficiency and better performance. We also take a new approach to maintain the non-negativity constrain
    
[^45]: 对称感知机的邻近性猜想证明与对数正态极限

    Proof of the Contiguity Conjecture and Lognormal Limit for the Symmetric Perceptron

    [https://arxiv.org/abs/2102.13069](https://arxiv.org/abs/2102.13069)

    本文通过证明对称二元感知机模型配分函数（按期望归一化）沿奇数维度收敛到对数正态分布，一举证明了邻近性猜想、锐阈值猜想以及冻结 1-RSB 猜想等多个重要猜想。

    

    我们考虑对称二元感知机模型，这是一个简单的神经网络模型，在统计物理、信息论和概率论学界引起了广泛关注，并且最近在 Baldassi 等人（2015）的工作中与学习算法的性能建立了联系。我们证明了该模型的配分函数在按其期望值归一化后，沿着奇数 $n$ 收敛到一个对数正态分布。基于这一结果，我们得以证明该模型的若干猜想：（i）证明了 Aubin 等人（2019）提出的可满足区域内种植模型与非种植模型之间的邻近性猜想；（ii）建立了锐阈值猜想；（iii）证明了对称情形下的冻结 1-RSB 猜想，该猜想最初由 Krauth-Mézard（1989）在非对称情形下提出。在 Perkins 和 Xu（2021）的近期工作中，后两个猜想也已被证明……

    arXiv:2102.13069v3 Announce Type: replace-cross  Abstract: We consider the symmetric binary perceptron model, a simple model of neural networks that has gathered significant attention in the statistical physics, information theory and probability theory communities, with recent connections made to the performance of learning algorithms in Baldassi et al. '15.   We establish that the partition function of this model, normalized by its expected value, converges to a lognormal distribution along odd $n$. As a consequence, this allows us to establish several conjectures for this model: (i) it proves the contiguity conjecture of Aubin et al. '19 between the planted and unplanted models in the satisfiable regime; (ii) it establishes the sharp threshold conjecture; (iii) it proves the frozen 1-RSB conjecture in the symmetric case, conjectured first by Krauth-M\'ezard '89 in the asymmetric case.   In a recent work of Perkins-Xu '21, the last two conjectures were also established by proving tha
    
[^46]: 在线凸优化导论

    Introduction to Online Convex Optimization. (arXiv:1909.05207v3 [cs.LG] UPDATED)

    [http://arxiv.org/abs/1909.05207](http://arxiv.org/abs/1909.05207)

    本文将优化描述为一个过程，在实际应用中，采用在线学习的优化方法对复杂环境进行优化建模，并取得了引人注目的成就。

    

    本文将优化描述为一个过程。在许多实际应用中，环境太复杂，无法建立全面的理论模型并使用经典算法和数学优化。因此，采用一种学习的优化方法，在观察到问题的更多方面时通过经验进行学习是必要且有益的。将优化视为一个过程的观点在各个领域变得突出，并在建模和成为我们日常生活一部分的系统中取得了一些引人注目的成就。

    This manuscript portrays optimization as a process. In many practical applications the environment is so complex that it is infeasible to lay out a comprehensive theoretical model and use classical algorithmic theory and mathematical optimization. It is necessary as well as beneficial to take a robust approach, by applying an optimization method that learns as one goes along, learning from experience as more aspects of the problem are observed. This view of optimization as a process has become prominent in varied fields and has led to some spectacular success in modeling and systems that are now part of our daily lives.
    

