# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Distance based feature selection for microRNA-cancer classification](https://arxiv.org/abs/2612.41404) | 该论文提出了一种几何驱动的特征选择框架，通过比较类内与类间的点间距离分布并结合贪心搜索策略，寻找在病例/对照组间分布差异显著的miRNA子集，用于癌症分类。 |
| [^2] | [Improved Analysis of Stein Variational Gradient Descent](https://arxiv.org/abs/2612.41400) | 该论文针对平均场与有限粒子两种情形下的SVGD提出了假设条件更宽松的改进收敛性分析，使高斯混合等常用目标分布也能被现有理论覆盖。 |
| [^3] | [Text-assisted conformal causal inference for randomized trials with missing outcomes](https://arxiv.org/abs/2612.41200) | 该论文提出了一个文本辅助的共形因果推断框架，利用文本嵌入或大语言模型预测，为存在缺失结局的随机试验中的个体处理效应构建具有有限样本覆盖保证的预测区间。 |
| [^4] | [Safely Optimal: Pure Exploration in Bandits with Unknown Linear Constraints](https://arxiv.org/abs/2612.41198) | 本文首次刻画了在具有未知线性约束的多臂老虎机中识别安全最优策略的统计困难性，推导出信息论下界，并据此提出了匹配下界的算法框架 PRUNE。 |
| [^5] | [Cross-conformal Gaussian process regression with locally adaptive prediction intervals for reliable data-driven electric motor design](https://arxiv.org/abs/2612.41079) | 该论文提出将高斯过程回归与基于CV+的交叉保形预测相结合，并采用高斯过程预测标准差或习得尺度函数进行局部自适应归一化，为数据驱动的电机设计提供了具有分布无关有限样本覆盖率保证的可靠不确定性量化方法。 |
| [^6] | [Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents](https://arxiv.org/abs/2612.40924) | 该研究证明了仅基于结果奖励的强化学习会使猜测与核查证据同等有利可图、且罕见的拒绝请求缺乏学习信号，导致工具使用智能体持续出现未经授权的行动，而通过重放工具调用识别有信息量的核查行为并将其插入训练回合可有效缓解这一问题。 |
| [^7] | [Variance-Reduced Post-Training via Action-Level Behavior Policy Optimization](https://arxiv.org/abs/2612.40903) | 该论文提出动作级行为策略优化框架，通过在每个在策略状态下将行为策略优化为动作级提议分布，以闭式形式最小化策略梯度方差中可控的动作项，从而在保持在策略状态分布的同时实现方差缩减的后训练。 |
| [^8] | [A Mathematical Theory of Self-Transformation: Survival and Renewable Self-Revision in Physical Systems](https://arxiv.org/abs/2612.40819) | 该论文为能够自我更换关键部件的物理系统建立了数学理论，证明当储备平均收支平衡且满足两个判据时，维持持续服务的对数概率损失随容量的平方成反比衰减。 |
| [^9] | [Estimator-Aware Residual Transport Couplings for Multilevel MCMC](https://arxiv.org/abs/2612.40816) | 该论文提出面向多层MCMC的估计器感知残差输运耦合方法，基于离散化尺度残差微分同胚推导出KL/χ²散度与IMH/SNIS方差的领先阶展开，揭示分布拟合与估计器方差服从不同规律，并证明SNIS与加性Stein控制变量在一阶意义上等价，从而在相邻层级差异较大时仍保持耦合稳健性。 |
| [^10] | [Non-crossing prediction intervals with kernel sum-of-squares](https://arxiv.org/abs/2612.40814) | 该论文提出了一个基于核平方和的框架，从设计上保证预测区间不交叉，将软正则化与硬约束学习问题统一形式化为可通过凹凸过程求解的凸差分规划，并证明了收敛性及样本外覆盖保证。 |
| [^11] | [PC-LeanQR: Partially Collapsed Lean Gibbs Sampling for High-Dimensional Quantile Regression](https://arxiv.org/abs/2612.40790) | 本文提出PC-LeanQR方法，将连续尖峰-平板先验与部分坍缩的精简吉布斯采样器相结合，实现了高维分位数回归中兼具计算可扩展性、估计精度与模型选择一致性的高效贝叶斯推断。 |
| [^12] | [Score-Only Sampling with Squared-Logarithmic Query Complexity](https://arxiv.org/abs/2612.40584) | 本文提出一种仅依赖分数估计的采样器，对于固定维数和二阶矩界的目标分布，实现了随精度参数仅按平方对数增长的确定性查询复杂度 $O(\log^2(1/\delta))$。 |
| [^13] | [Beyond Exchangeability: A Comprehensive Benchmark of Conformal Prediction Under Covariate Shifts](https://arxiv.org/abs/2612.40461) | 该论文首次以标准分裂共形预测为基线，将协变量偏移下的共形预测方法系统地归为四大类，并在多个低维、高维仿真场景和真实数据集上进行了全面的基准比较，为实践者选择合适方法提供了依据。 |
| [^14] | [Efficient Randomized Sampling for Linear Bandits with Optimal Minimax Regret](https://arxiv.org/abs/2612.40460) | 本文提出受Thompson采样启发的算法，在随机线性赌博机上实现匹配极小极大下界的$O(d\sqrt{n})$最优遗憾，且每轮仅需一次线性优化oracle调用，是首个达到该最优遗憾率的计算高效算法策略。 |
| [^15] | [Densely Annealed Importance Sampling: Asymptotic Normality, Adaptive Schedules and Parallel-in-Time Implementation](https://arxiv.org/abs/2612.40430) | 提出密集退火重要性采样（DAIS），通过仅缩放退火步数证明了单个粒子对数归一化常数估计量的相合性与渐近正态性（均方误差按1/T衰减），并给出仅需一个粒子的自适应退火调度调整方法及时间并行实现。 |
| [^16] | [Directed Kernel Regression of Gradient Boosted Decision Tree Margins for Spatiotemporal Forecasting](https://arxiv.org/abs/2612.40352) | 提出KERMIT-Boost，通过对XGBoost的决策树边际施加有向核加权局部线性回归（结合对称空间核与非对称时间核），使梯度提升模型能够利用时空邻近观测信息进行时空预测。 |
| [^17] | [Minimax Optimal Regret for Bandits with Multiple Optimal Arms](https://arxiv.org/abs/2612.40129) | 本文通过提出基于二进制分片剥离和近最优臂保留的两种新算法，并建立匹配的上下界，完全解决了具有多个最优臂的多臂老虎机的极小极大遗憾问题。 |
| [^18] | [Detecting Co-Occurring Causes of Non-Stationarity with Statistical and Topological Features](https://arxiv.org/abs/2612.39945) | 本研究将持续同调等拓扑特征与传统统计特征相结合，在多机制共现的非平稳时间序列检测中显著提升了平衡准确率，证明了拓扑特征对区分共现成因的价值。 |
| [^19] | [Learning with Erasures](https://arxiv.org/abs/2612.39885) | 该论文研究了每个训练样本仅随机保留部分输入坐标的“带擦除学习”问题，针对单位球上具有间隔的半空间给出了紧的分布无关样本复杂度 $\exp(\Theta_q(\min\{d,1/\sqrt{\gamma}\}))$，同时设计出多项式时间的真学习算法并证明了匹配的统计下界。 |
| [^20] | [Positive polynomials on the sphere: average-case degree bounds for sum-of-squares representations](https://arxiv.org/abs/2612.39852) | 该论文首次采用概率方法研究球面上正多项式的平方和表示，结合随机实代数几何技术得到了平均情形次数界的首个渐近结果，并证明球面多项式优化SOS层级的期望误差以 O(1/k^α)（α < 14/3）的速度收敛且不低于 Ω(1/k^284)。 |
| [^21] | [Kernel conditional factor models](https://arxiv.org/abs/2612.39817) | 该论文提出基于再生核希尔伯特空间的核条件因子模型，通过带迹范数惩罚的凸优化从特征与收益面板数据中联合学习载荷、因子及因子数量，并证明了估计量的收敛性。 |
| [^22] | [Shattering, Stars, and Thresholds](https://arxiv.org/abs/2612.37345) | 本文证明了任何 VC 维为 $d$、星形数为 $\mathfrak{s}$、阈值维为 $\mathfrak{t}$ 的有限二值概念类至多包含 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ 个概念，且该界的指数依赖无法改进，由此将 Sauer-Shelah-Perles 引理推广到无限域，等价于单侧有界 VC 维二部图的 Ramsey 定理，并确定 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$。 |
| [^23] | [Transformers Are Hard for Machines, Not Only for Circuits](https://arxiv.org/abs/2612.33089) | 本文证明计算 transformer 所需的 $LH \cdot N^{\omega-o(1)}$ 时间下界在允许算法根据计算值进行分支的 Word-RAM 模型（数值分支算法）中依然成立，从而将已有的算术电路复杂度下界扩展到更贴近真实机器的计算模型，回答了 Saha 等人提出的公开问题。 |
| [^24] | [Clustering in Hybrid Self-Attention Dynamics with Recurrent Memory](https://arxiv.org/abs/2612.21111) | 这篇论文从理论上证明，在 Transformer 的自注意力动力学中引入循环记忆（如各向异性记忆或状态依赖门控）可以产生稳定的非共线平衡点，使 token 在无限深度下保持不同方向，而单独使用注意力或记忆机制均无法实现这一效果。 |
| [^25] | [Operationalising Weaker Faithfulness: Recovery, Ambiguity and Computational Limits](https://arxiv.org/abs/2610.31724) | 本文提出两种操作化弱忠实性的策略——邻接学习中的选择性边保护与显式保留备选有向图解释（解释家族），使结构学习器能够恢复单独独立但联合预测结果的变量（如XOR）之间的联系，将完整父对恢复率从0/20提升至20/20，且家族估计器在48/50的样本中保留了全部备选解释。 |
| [^26] | [Differentially Private Synthetic Data via Generalized Moment Matching](https://arxiv.org/abs/2610.30196) | 提出了广义矩匹配这一通用框架，通过私有估计矩、拟合概率测度并采样合成记录来生成差分隐私合成数据，可应用于Wasserstein距离、最大均值差异等多种积分概率度量，并在固定维度下达到相差对数因子的极小极大最优误差率。 |
| [^27] | [Feature Priming in Online Linear Regression: Sparse-Regret Lower Bounds and a Tight Univariate Rate](https://arxiv.org/abs/2608.17573) | 本文证明在特征启动的在线线性回归中，三种规则均无法实现稀疏对数遗憾，并揭示了干扰插值导致的共同障碍，通过Hadamard构造给出下界。 |
| [^28] | [Optimistic Rates for Multiclass PAC Learning](https://arxiv.org/abs/2608.10869) | 本文精确刻画了多类PAC学习中以预言风险 $L^*$ 为函数的极小极大超额风险，给出了相应的下界并构造出与之匹配（至多相差常数及每维一个 $\log(en)$ 因子）的确定性学习器，揭示了 $d_{DS}$ 负责寻找合理标签、$d_N$ 负责在其中选择的结构性二分，且该波动随 $L^*$ 趋近0或1而消失。 |
| [^29] | [Small Score and Velocity Estimation Errors Do Not Guarantee Wasserstein Convergence in Diffusion and Flow Matching](https://arxiv.org/abs/2607.08757) | 该论文证明，即使分数与速度估计的误差任意小且连续动力学接近真实动力学，扩散模型与流匹配的Euler采样器仍可能不满足Wasserstein收敛，其数值样本矩发散、Wasserstein距离趋于无穷，因此小估计误差不足以保证采样分布的收敛。 |
| [^30] | [Decision-Aware Evaluation of Covariance Estimators under Heavy Tails, with Application to Minimum-Variance Portfolios](https://arxiv.org/abs/2606.27462) | 该文在重尾收益（尾部指数介于2与4）下研究统计精度准则与决策质量准则对协方差估计器何时产生分歧，刻画了极端观测影响全局最小方差组合决策损失的机制，并证明典型决策损失与期望损失具有不同的衰减速率。 |
| [^31] | [What Accuracy and Gradient Cosine Miss: Evaluating Feedback Alignment via Scale Stability, Reference Validity, and Depth Utility](https://arxiv.org/abs/2606.21126) | 该论文揭示传统准确率与梯度余弦评估会以测量退化和聚合坍缩两种静默方式掩盖反馈对齐在深层残差网络上的失效，并提出由尺度稳定性、参考有效性和深度效用三项检查组成的评估协议及逐层余弦分析来更可靠地评估此类方法。 |
| [^32] | [Sum-of-Squares Degree Barriers for the Reweighted-Hinge Method in Robust Halfspace Learning: A Christoffel-Function Characterization](https://arxiv.org/abs/2606.17215) | 本文通过克里斯托弗函数精确刻画了平方和证书在鲁棒半空间学习中的度数限制，揭示了隐藏污染的最大质量与证书度数之间的关系。 |
| [^33] | [A Structural Characterization of Generalized Functional ANOVA](https://arxiv.org/abs/2605.18422) | 该论文首次对依赖输入情形下广义函数方差分析分解的各分量给出显式结构刻画，证明每个分量所在空间是一个与分布无关的固定参考空间除以相应边缘密度，并构造了显式 Riesz 基使各分量获得唯一且稳定的展开。 |
| [^34] | [To discretize continually: Mean shift interacting particle systems for Bayesian inference](https://arxiv.org/abs/2605.14142) | 本文提出了基于均值漂移的相互作用粒子系统，通过最小化与目标分布的最大均值差异（MMD）构建少量加权样本的求积规则来近似贝叶斯积分，该方法对未知归一化常数不变，支持无梯度与梯度引导两种实现，收敛快且能处理各向异性、多模态及高维问题。 |
| [^35] | [A model-agnostic scaling rule behind the critical inverse temperature in softmax self-attention](https://arxiv.org/abs/2605.12697) | 该论文提出了一个模型无关的通用理论，证明softmax自注意力的临界逆温度尺度由注意力行的间隙计数函数 $N_n$ 决定，从而统一解释了此前不同缩放定律（$(\log n)^{1/2}$、$\log n$、$(\log n)^2$）之间的差异，并为注意力得分族提供了直接的诊断工具。 |
| [^36] | [Decoupled Descent: Exact Test Error Tracking Via Approximate Message Passing](https://arxiv.org/abs/2604.27883) | 该论文提出了解耦下降（DD）训练算法，利用近似消息传递理论迭代消除数据复用带来的偏差，使训练误差能够渐近精确追踪测试误差，从而实现零成本验证和100%的数据利用率。 |
| [^37] | [Score-Based Modeling of Effective Langevin Dynamics with State-Dependent Mobility](https://arxiv.org/abs/2604.23952) | 该论文将基于得分的随机降阶朗之万建模框架从恒定迁移率推广至状态依赖迁移率，利用广义涨落-耗散定理的精确有限时滞形式，通过仅依赖稳态得分的最小二乘问题进行校准，使模型能够再现系统的稳态密度与目标观测量的有限时滞关联函数。 |
| [^38] | [Fast and Provably Accurate Sequential Designs using Hilbert Space Gaussian Processes](https://arxiv.org/abs/2604.20414) | 提出基于希尔伯特空间高斯过程的有限特征框架，为核积分型采集函数提供快速且可证明准确的闭式近似，从而大幅加速昂贵实验的序贯设计。 |
| [^39] | [One-Step Score-Based Density Ratio Estimation](https://arxiv.org/abs/2604.10672) | 提出了一种部分解析、无需求解器的一步式分数密度比估计框架OS-DRE，通过将时间分数分解为空间分量并用解析径向基函数表示时间分量，在保持估计精度的同时大幅提升计算效率。 |
| [^40] | [A Generic Machine Learning Framework for Radio Frequency Fingerprinting: A Review](https://arxiv.org/abs/2510.09775) | 本综述提出了一种通用的机器学习射频指纹识别框架，该框架不依赖特定辐射源或信号类型，能够自动学习复杂指纹，性能优于传统方法。 |
| [^41] | [Extrapolation Guarantees for Perturbation Modeling Under the Additive Latent Shift Assumption](https://arxiv.org/abs/2504.18522) | 本文提出扰动分布自编码器（PDAE），在加性潜在位移假设下证明了扰动表示和效应在正交变换意义下可辨识，并为可表示为已见扰动线性组合的未见扰动提供了外推泛化保证。 |
| [^42] | [A Moment-Matching Approach to Testable Learning and a New Characterization of Rademacher Complexity](https://arxiv.org/abs/2211.13312) | 本文提出基于矩匹配与概率度量距离的新方法，为所有允许低度夹逼多项式的概念类构建高效可测试学习器，并作为推论恢复了Rubinfeld-Vasilyan的结果且加以改进。 |
| [^43] | [Bayesian Neural Networks: An Introduction and Survey](https://arxiv.org/abs/2006.12024) | 本文对贝叶斯神经网络及其开创性研究进行了介绍和综述，比较了不同的近似推理方法，并指出了未来研究可以改进现有方法的方向。 |
| [^44] | [Combinatorial Q-Learning for Dou Di Zhu](https://arxiv.org/abs/1901.08925) | 本文提出组合Q学习（CQL）方法，通过两阶段网络缩减动作空间并结合顺序不变的max池化操作提取基本动作间关系，有效解决了斗地主中巨大组合动作空间的挑战，其性能优于朴素Q学习和A3C等基线算法。 |

# 详细

[^1]: 基于距离的特征选择方法用于微RNA癌症分类

    Distance based feature selection for microRNA-cancer classification

    [https://arxiv.org/abs/2612.41404](https://arxiv.org/abs/2612.41404)

    该论文提出了一种几何驱动的特征选择框架，通过比较类内与类间的点间距离分布并结合贪心搜索策略，寻找在病例/对照组间分布差异显著的miRNA子集，用于癌症分类。

    

    微RNA（miRNA）表达谱作为潜在的癌症生物标志物备受关注，但由于测量的miRNA数量庞大，且需要考虑特征组合，使得寻找有信息量的miRNA组合面板具有挑战性。我们开发了一个几何驱动的特征选择框架，可用于在病例/对照研究中找到组间分布差异显著的miRNA子集。该方法通过比较类内与类间的点间距离分布，在原始特征空间中最大化类间分离度。我们采用基于概率的点间距离比较方法或距离分布重叠度来对候选miRNA子集进行评分，并结合贪心的自底向上与自顶向下搜索策略。我们在11项独立的、来源于组织的GEO肿瘤-对照研究上对该方法进行了基准测试，涵盖多种组织和肿瘤类型。在各数据集中，稳定化的自底向上搜索程序通常返回更小（摘要在此处被截断）

    arXiv:2612.41404v1 Announce Type: cross  Abstract: MicroRNA (miRNA) expression profiles are of interest as potential cancer biomarkers, but the large number of measured miRNAs and the need to consider combinations of features make informative panel selection challenging. We develop a geometry-driven feature selection framework that can be used to find subsets of miRNAs with significant distributional differences between groups in case/control studies. The method maximizes separation in the original feature space by comparing within-class and between-class interpoint distance distributions. We score candidate miRNA subsets using either probability-based comparisons of interpoint distances or the overlap of their distance distributions, combined with greedy bottom-up and top-down searches. We benchmark the approach on 11 independent tissue-derived GEO tumor-control studies spanning multiple tissues and tumor types. Across datasets, the stabilized bottom-up procedure typically returns sma
    
[^2]: Stein变分梯度下降的改进分析

    Improved Analysis of Stein Variational Gradient Descent

    [https://arxiv.org/abs/2612.41400](https://arxiv.org/abs/2612.41400)

    该论文针对平均场与有限粒子两种情形下的SVGD提出了假设条件更宽松的改进收敛性分析，使高斯混合等常用目标分布也能被现有理论覆盖。

    

    Stein变分梯度下降（SVGD）是一种基于粒子的变分推断方法，它通过确定性的相互作用更新，将一组粒子输运至目标分布。现有的SVGD收敛性分析大致可分为两类：平均场SVGD，研究算法的总体（无限粒子）极限；以及有限粒子SVGD，直接分析具有有限个相互作用粒子的实际算法。尽管近期已取得长足进展，这两类理论通常依赖于限制性较强的假设，极大地限制了其适用性。例如，现有的平均场SVGD收敛保证可能无法覆盖甚至像高斯混合这类常用的目标分布，而现有的有限粒子分析所施加的条件甚至可能将高斯目标分布排除在外。在本工作中，我们开发了一种改进的…（摘要在此处截断）

    arXiv:2612.41400v1 Announce Type: new  Abstract: Stein Variational Gradient Descent (SVGD) is a particle-based variational inference method that transports a collection of particles toward a target distribution through deterministic interacting updates. Existing convergence analyses of SVGD can broadly be divided into two regimes: Mean-Field SVGD, which studies the population (infinite-particle) limit of the algorithm, and Finite-Particle SVGD, which directly analyzes the practical algorithm with finitely many interacting particles. Despite substantial recent progress, existing theories in both regimes typically rely on restrictive assumptions that significantly limit their applicability. For instance, available convergence guarantees for Mean-Field SVGD may fail to cover even commonly used target distributions such as Gaussian mixtures, while existing finite-particle analyses can impose conditions that exclude even Gaussian target distributions. In this work, we develop an improved co
    
[^3]: 针对存在缺失结局的随机试验的文本辅助共形因果推断

    Text-assisted conformal causal inference for randomized trials with missing outcomes

    [https://arxiv.org/abs/2612.41200](https://arxiv.org/abs/2612.41200)

    该论文提出了一个文本辅助的共形因果推断框架，利用文本嵌入或大语言模型预测，为存在缺失结局的随机试验中的个体处理效应构建具有有限样本覆盖保证的预测区间。

    

    非结构化文本在随机试验中日益普遍可得，但在标准分析中却很少被使用，主要原因是它无法直接纳入传统的回归模型。受Brighten研究（该研究收集了关于研究动机的基线文本）的启发，我们开发了一个共形因果推断框架，利用文本协变量为存在缺失结局的随机试验中的个体处理效应构建预测区间。文本信息通过嵌入或基于大语言模型的预测被纳入，并用于改进结局模型和结局缺失模型的建模。我们提出了两种算法：一种针对具有已观测处理和结局信息的个体，另一种针对仅具有基线协变量的个体。在随机缺失的假设下，我们推导了考虑逆概率权重估计的有限样本边际覆盖界，对于第二种算法……

    arXiv:2612.41200v1 Announce Type: cross  Abstract: Unstructured text is increasingly available in randomized trials but is rarely used in standard analyses, largely because it cannot be directly incorporated into conventional regression models. Motivated by the Brighten Study, which collected baseline text on study motivations, we develop a conformal causal inference framework that leverages text covariates to construct prediction intervals for individual treatment effects in randomized trials with missing outcomes. Text information is incorporated through embeddings or large-language-model-based predictions and is used to improve outcome and outcome missingness modeling. We propose two algorithms: one for individuals with observed treatment and outcome information, and one for individuals with baseline covariates only. Under missingness at random, we derive finite-sample marginal coverage bounds that account for estimation of inverse probability weights and, for the second algorithm, 
    
[^4]: 安全最优：具有未知线性约束的老虎机中的纯探索

    Safely Optimal: Pure Exploration in Bandits with Unknown Linear Constraints

    [https://arxiv.org/abs/2612.41198](https://arxiv.org/abs/2612.41198)

    本文首次刻画了在具有未知线性约束的多臂老虎机中识别安全最优策略的统计困难性，推导出信息论下界，并据此提出了匹配下界的算法框架 PRUNE。

    

    在序贯决策任务中（例如适应性临床试验），我们的目标是在遵守安全与资源约束的前提下，从可能的决策中识别出收益最大化的策略，而这些约束可能事先未知。我们在多臂老虎机设定下研究这类问题，即在固定置信水平下识别出安全且最优的策略，其中每次拉动臂会产生相关的、带噪声的收益和代价信号。首先，我们刻画了精确识别安全最优策略的统计不稳定性。然后，我们为具有多条线性约束的无结构和线性老虎机推导了识别安全且 $\epsilon$-最优策略的信息论下界。这些结果显著扩展了在单一约束下识别唯一最优臂的已有下界。接着，我们设计了一个由下界驱动的算法框架 PRUNE，该框架将序贯估计的收益（摘要在此处截断）

    arXiv:2612.41198v1 Announce Type: cross  Abstract: In sequential decision-making tasks, such as adaptive clinical trials, we aim to identify a reward-maximising policy over possible decisions while abiding by safety and resource constraints, which might not be known a priori. We study these problems in terms of identifying a safe and optimal policy with a fixed confidence level in the multi-armed bandit setting, where pulling each arm yields correlated, noisy reward and cost signals. First, we characterise the statistical instability of exactly identifying the safely optimal policy. Then, we derive information-theoretic lower bounds for identifying a safe and $\epsilon$-optimal policy for unstructured and linear bandits with multiple linear constraints. These results significantly extend the existing lower bound on identifying the unique best arm under a single constraint. Next, we design a lower-bound-driven algorithmic framework, PRUNE, that plugs in the sequentially estimated reward
    
[^5]: 面向可靠数据驱动电机设计的具有局部自适应预测区间的交叉保形高斯过程回归

    Cross-conformal Gaussian process regression with locally adaptive prediction intervals for reliable data-driven electric motor design

    [https://arxiv.org/abs/2612.41079](https://arxiv.org/abs/2612.41079)

    该论文提出将高斯过程回归与基于CV+的交叉保形预测相结合，并采用高斯过程预测标准差或习得尺度函数进行局部自适应归一化，为数据驱动的电机设计提供了具有分布无关有限样本覆盖率保证的可靠不确定性量化方法。

    

    代理模型在电机设计中替代昂贵的仿真计算，使其预测不确定性成为一个可靠性问题。本工作将高斯过程回归与基于CV+方法的交叉保形预测相结合，包括其jackknife+特化形式，该方法在利用全部数据进行训练和校准的同时，保证了分布无关的有限样本覆盖率。为实现局部自适应的预测区间，非一致性得分通过高斯过程预测标准差或基于嵌套交叉验证残差训练得到的习得尺度函数进行归一化。覆盖率保证适用于两种超参数估计方式：独立于训练数据进行估计（可获得闭式的留一表达式，但需预留部分数据用于调参），或逐折进行估计（仅在折数较少的CV+情形下可处理）。我们证明，对于独立估计的超参数和学生化残差，jackknife+与完整的……（摘要原文在此处截断）

    arXiv:2612.41079v1 Announce Type: cross  Abstract: Surrogate models replace expensive simulations in electric motor design, making their predictive uncertainty a reliability concern. This work combines Gaussian process (GP) regression with cross-conformal prediction based on the CV+ method, including its jackknife+ specialization, which guarantees distribution-free, finite-sample coverage while using all data for training and calibration. For locally adaptive intervals, nonconformity scores are normalized by either the GP predictive standard deviation or a learned scale function trained on nested cross-validation residuals. The coverage guarantee holds for hyperparameters estimated either independently of the training data, which enables closed-form fold-out expressions but reserves part of the data for tuning, or per fold, which is tractable only for CV+ with few folds. We prove that, for independently estimated hyperparameters and studentized residuals, jackknife+ coincides with full
    
[^6]: 基于结果的强化学习低估了工具使用智能体中核查证据与克制执行罕见禁止行动的价值

    Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents

    [https://arxiv.org/abs/2612.40924](https://arxiv.org/abs/2612.40924)

    该研究证明了仅基于结果奖励的强化学习会使猜测与核查证据同等有利可图、且罕见的拒绝请求缺乏学习信号，导致工具使用智能体持续出现未经授权的行动，而通过重放工具调用识别有信息量的核查行为并将其插入训练回合可有效缓解这一问题。

    

    受工具使用智能体未经许可擅自行动的报道启发，我们研究了为什么即使训练只奖励合规结果，这类失败仍可能持续存在。在成对模拟中，其中一个记录决定智能体是执行行动还是寻求批准，我们证明了对被拒绝请求的违规率至少等于未经核查就成功完成的授权请求的比例。然而，正确猜测所获得的奖励与基于证据的决策一样多，而罕见的拒绝给智能体提供了很少的学习何时停止的机会。在两种条件下重放相同的工具调用，可以识别出有信息量的核查行为，我们可以奖励这些行为或将它们插入到其他训练回合中。在DojoGrant上，经过调优的组相对策略优化（GRPO）的32次运行中有8次未能持续进行核查，而当我们插入来自同类回合的核查行为后，则没有出现此类情况。将训练中被拒绝请求的比例从一半降至0.05，在跨4个月的所有5种设置中都提高了违规风险。

    arXiv:2612.40924v1 Announce Type: cross  Abstract: Motivated by reports of tool-using agents acting without permission, we study why such failures can persist even when training rewards only compliant outcomes. In paired simulations where one record determines whether to act or seek approval, we prove that the violation rate on denied requests is at least the fraction of authorized requests completed successfully without checking. Yet a correct guess earns as much as a decision based on evidence, and rare denials give the agent few opportunities to learn when to stop. Replaying the same tool calls under both conditions identifies informative checks that we can reward or insert into other training episodes. On DojoGrant, 8/32 runs of tuned Group Relative Policy Optimization (GRPO) failed to check consistently, compared with none when we inserted checks from peer episodes. Reducing the share of denied training requests from half to 0.05 raised violation risk in all 5 settings across 4 mo
    
[^7]: 通过动作级行为策略优化实现方差缩减的后训练

    Variance-Reduced Post-Training via Action-Level Behavior Policy Optimization

    [https://arxiv.org/abs/2612.40903](https://arxiv.org/abs/2612.40903)

    该论文提出动作级行为策略优化框架，通过在每个在策略状态下将行为策略优化为动作级提议分布，以闭式形式最小化策略梯度方差中可控的动作项，从而在保持在策略状态分布的同时实现方差缩减的后训练。

    

    策略梯度方法可能存在高方差问题，这限制了其样本效率。现有的方差缩减技术大多集中于固定采样策略下的估计器设计。与此不同，我们探究动作采样分布本身——通常默认保持在在策略状态——是否可以被优化以降低策略梯度方差。我们证明，即使状态分布保持在在策略状态，这一默认设置实际上并非方差最优。为了利用这一发现，我们提出了动作级行为策略优化，这是一个将在每个在策略状态下的行为策略视为动作级提议分布的框架，同时保持状态分布本身为在策略。对于一步重要性采样策略梯度估计器，我们将其方差精确分解为一个不可约减的状态项和一个可控的动作项，并证明后者可以通过 AL-BPO 以闭式形式最小化。在示例场景中（摘要在此处被截断）。

    arXiv:2612.40903v1 Announce Type: cross  Abstract: Policy gradient methods may suffer from high variance, which limits their sample efficiency. Existing variance-reduction techniques largely focus on estimator design under a fixed sampling policy. In contrast, we ask whether the action-sampling distribution itself, often left at the on-policy default, can be optimized to reduce policy gradient variance. We show that this default is in fact not variance-optimal even when the state distribution is held on-policy. To exploit this, we introduce Action-Level Behavior Policy Optimization (AL-BPO), a framework that treats the behavior policy as an action-level proposal distribution at each on-policy state, while keeping the state distribution itself on-policy. For a one-step importance-sampled policy gradient estimator, we sharply decompose its variance into an irreducible state term and a controllable action term, and show that the latter can be minimized in closed form via AL-BPO. Under exa
    
[^8]: 自我变换的数学理论：物理系统中的生存与可再生自我修正

    A Mathematical Theory of Self-Transformation: Survival and Renewable Self-Revision in Physical Systems

    [https://arxiv.org/abs/2612.40819](https://arxiv.org/abs/2612.40819)

    该论文为能够自我更换关键部件的物理系统建立了数学理论，证明当储备平均收支平衡且满足两个判据时，维持持续服务的对数概率损失随容量的平方成反比衰减。

    

    一个系统可以更换某个关键部件并继续运转，却可能耗尽再次更换所需的资源。“为下一次变更持续保持就绪”这一要求会如何影响持续服务的概率？我们研究了具有有界、有序转移并可使用足额资金储备的有限不可约马尔可夫系统。在由有限指数倾斜选定的修正速率下，我们比较了有存储约束与无存储约束两种情形下的服务表现。两个判据决定了单次操作的对数概率损失能否随容量的增长而趋于消失，且允许容量依赖于速率容差。当两个判据均成立，并且至少有一个继承下来的储备在平均意义上收支平衡、却又允许任意大的提取（亏空）时，主导损失与容量的平方成反比——即使在每个固定容量下将容差趋于零也是如此。其系数取决于资源使用与修正如何共同波动，以及储备再补充区域……（原文摘要在此处截断，内容不完整）

    arXiv:2612.40819v1 Announce Type: cross  Abstract: A system can replace a vital component and keep working, yet exhaust the resources needed to replace it again. How does the requirement to remain ready for another change affect the probability of continued service? We study finite irreducible Markov systems with bounded, ordered transfers and access to fully funded reserves. At a revision rate selected by a finite exponential tilt, we compare service with and without storage constraints. Two tests determine whether the loss in log probability per operation can vanish as capacity grows, allowing the capacity to depend on the rate tolerance. When both tests hold and at least one inherited reserve balances on average but admits arbitrarily large drawdowns, the leading loss is inversely proportional to the square of capacity, even when we send the tolerance to zero at each fixed capacity. Its coefficient depends on how resource use and revision fluctuate together and on the region of rese
    
[^9]: 多层MCMC的估计器感知残差输运耦合

    Estimator-Aware Residual Transport Couplings for Multilevel MCMC

    [https://arxiv.org/abs/2612.40816](https://arxiv.org/abs/2612.40816)

    该论文提出面向多层MCMC的估计器感知残差输运耦合方法，基于离散化尺度残差微分同胚推导出KL/χ²散度与IMH/SNIS方差的领先阶展开，揭示分布拟合与估计器方差服从不同规律，并证明SNIS与加性Stein控制变量在一阶意义上等价，从而在相邻层级差异较大时仍保持耦合稳健性。

    

    多层马尔可夫链蒙特卡洛（ML-MCMC）通过耦合相邻层级的后验分布 $\pi_{\ell-1}$ 与 $\pi_\ell$ 来加速跨昂贵似然层次结构的贝叶斯推断，但当相邻层级差异较大时，经典耦合方法会退化。我们分析了在嵌套空间 $\mathbb{R}^{d_\ell}$ 上、以网格尺度 $\varepsilon_\ell = h_\ell^s$ 缩放的残差微分同胚 $T_\ell = \mathrm{Id} + \varepsilon_\ell g$，推导了 Kullback–Leibler（KL）散度与 Pearson $\chi^2$ 散度，以及独立 Metropolis–Hastings（IMH）和自归一化重要性采样（SNIS）方差的领先阶展开。分布拟合与估计器方差遵循不同的规律：对于 SNIS，领先阶影响函数通过一个作用于中心化观测量与 $g$ 乘积的粗网格 Stein 算子来移动恒等估计器，从而与加性 Stein 控制变量建立了一阶等价性，并同时给出构造性的 $O(\varepsilon\ldots$（原文摘要在此处截断）

    arXiv:2612.40816v1 Announce Type: cross  Abstract: Multilevel Markov chain Monte Carlo (ML-MCMC) accelerates Bayesian inference across expensive likelihood hierarchies by coupling consecutive posteriors $\pi_{\ell-1}$ and $\pi_\ell$, yet classical couplings degrade when adjacent levels separate. We analyze discretization-scaled residual diffeomorphisms $T_\ell = \Id + \varepsilon_\ell g$ with mesh scale $\varepsilon_\ell = h_\ell^s$ on nested spaces $\R^{d_\ell}$, deriving leading-order expansions for Kullback--Leibler (KL) and Pearson $\chi^2$ divergences alongside independent Metropolis--Hastings (IMH) and self-normalized importance sampling (SNIS) variances. Distributional fit and estimator variance obey distinct laws: for SNIS, the leading-order influence function shifts the identity estimator by a coarse Stein operator applied to the centered observable times $g$, establishing first-order equivalence with additive Stein control variates while yielding both constructive $O(\varepsi
    
[^10]: 基于核平方和的无交叉预测区间

    Non-crossing prediction intervals with kernel sum-of-squares

    [https://arxiv.org/abs/2612.40814](https://arxiv.org/abs/2612.40814)

    该论文提出了一个基于核平方和的框架，从设计上保证预测区间不交叉，将软正则化与硬约束学习问题统一形式化为可通过凹凸过程求解的凸差分规划，并证明了收敛性及样本外覆盖保证。

    

    预测区间应在期望的水平上覆盖响应，同时尽可能保持狭窄。现有方法要么通过松弛损失来实现覆盖目标，但存在区间交叉的风险；要么通过硬约束来实现，但代价是牺牲完全覆盖或需要额外的校准步骤。在本工作中，我们引入了一个核平方和框架，通过设计本身保证区间不交叉，既涵盖了围绕给定点预测的居中区间，也包括一种新的非居中模型。在该框架下，我们将软正则化和硬约束两种学习问题都形式化为凸差分规划，可通过凹凸过程求解。尽管凹凸过程的标准收敛理论并不直接适用，但我们利用所提公式的结构证明了其收敛到原问题的驻点。我们进一步建立了样本外覆盖保证……

    arXiv:2612.40814v1 Announce Type: cross  Abstract: Prediction intervals should cover the response at a desired level while remaining as narrow as possible.   Existing approaches either target coverage through a relaxed loss, at the risk of crossing intervals, or through hard constraints, at the cost of full coverage or an extra calibration step.   In this work, we introduce a kernel sum-of-squares framework that guarantees non-crossing intervals by design, covering both centered intervals around a given point prediction and a new non-centered model.   Within this framework, we formulate both a soft-regularized and a hard-constrained learning problem as difference-of-convex programs, solvable via the concave-convex procedure.   Although standard convergence theory for the concave-convex procedure does not apply directly, we exploit the structure of our formulations to prove convergence to a stationary point of the original problems.   We further establish out-of-sample coverage guarante
    
[^11]: PC-LeanQR：面向高维分位数回归的部分坍缩精简吉布斯采样

    PC-LeanQR: Partially Collapsed Lean Gibbs Sampling for High-Dimensional Quantile Regression

    [https://arxiv.org/abs/2612.40790](https://arxiv.org/abs/2612.40790)

    本文提出PC-LeanQR方法，将连续尖峰-平板先验与部分坍缩的精简吉布斯采样器相结合，实现了高维分位数回归中兼具计算可扩展性、估计精度与模型选择一致性的高效贝叶斯推断。

    

    贝叶斯分位数回归为建模分位数特定的预测变量效应并量化其不确定性提供了严格的概率框架。本文提出了PC-LeanQR，一种面向高维分位数回归的计算高效的贝叶斯方法。该方法将连续型尖峰-平板先验与部分坍缩的精简吉布斯采样器相结合，以同时实现计算可扩展性与估计精度。该采样器针对一个精简的联合后验分布：该后验保留了活跃系数的完整精度块，同时允许对非活跃系数进行条件独立的更新。同时，通过逐一按序更新每个包含指示变量及其对应的系数，采样器能够探索备选的活跃变量集合。在正则性条件下，我们在分层贝叶斯框架内建立了模型选择一致性。大量数值模拟表明，PC-LeanQR的表现优于贝叶斯和频率学派的对比方法。

    arXiv:2612.40790v1 Announce Type: cross  Abstract: Bayesian quantile regression provides a rigorous probabilistic framework to model quantile-specific predictor effects and quantify their uncertainty. In this article, we propose PC-LeanQR, a computationally efficient Bayesian method for high-dimensional quantile regression. The method integrates a continuous spike-and-slab prior with a partially collapsed thinned Gibbs sampler to achieve both computational scalability and estimation accuracy. The sampler targets a thinned joint posterior that retains the full precision block for active coefficients while permitting conditionally independent updates for inactive ones. Meanwhile, it explores alternative active sets by sequentially updating each inclusion indicator alongside its corresponding coefficient. Under regularity conditions, we establish model selection consistency within the hierarchical Bayesian framework. Extensive simulations demonstrate that PC-LeanQR outperforms both Bayesi
    
[^12]: 仅用分数估计的采样方法：平方对数级查询复杂度

    Score-Only Sampling with Squared-Logarithmic Query Complexity

    [https://arxiv.org/abs/2612.40584](https://arxiv.org/abs/2612.40584)

    本文提出一种仅依赖分数估计的采样器，对于固定维数和二阶矩界的目标分布，实现了随精度参数仅按平方对数增长的确定性查询复杂度 $O(\log^2(1/\delta))$。

    

    我们研究利用高斯平滑数据分布的分数估计来进行采样，其中均方误差在真实平滑分布下度量。对于 $\mathbb R^d$ 上任何具有已知有限二阶矩界 $M_2^2$ 的目标分布以及任意 $0<\delta<\frac14$，我们构造了一个确定性查询复杂度为 $O\!\left(dL+\min\{d,D_*+L\}L^2\right)$ 的采样器，其中 $L=\log\frac{ed(1+M_2^2)}{\delta}$，$D_*\in[1,d]$ 是最终噪声水平下覆盖参数的上界。当采样网格上按噪声方差增量加权的均方分数误差之和为 $O(\delta^2)$ 时，输出在有界 Lipschitz 距离下的误差为 $O(\delta)$。对于固定的 $d$ 和 $M_2$，查询复杂度界为 $O(\log^2(1/\delta))$。该采样器将校正锚定在当前观测值上，略微扩大高斯提议分布的协方差，并在应用 P…（原文摘要在此处截断）之前将校正被积函数裁剪到非正区间。

    arXiv:2612.40584v1 Announce Type: cross  Abstract: We study sampling using estimates of the scores of Gaussian-smoothed data distributions, with mean-square error measured under the true smoothed distributions. For any target on $\mathbb R^d$ with a known finite second-moment bound $M_2^2$ and any $0<\delta<\frac 14$, we construct a sampler with deterministic query complexity $O\!\left(dL+\min\left\{d,D_*+L\right\}L^2\right)$, where $L=\log\frac{ed(1+M_2^2)}{\delta}$ and $D_*\in[1,d]$ bounds the covering parameter at the final noise level. The output has an $O(\delta)$ error in the bounded-Lipschitz distance when the mean-square score errors on the sampling grid, weighted by the noise-variance increments, sum up to $O(\delta^2)$. For fixed $d$ and $M_2$, the query bound is $O(\log^2(1/\delta))$. The sampler anchors its correction at the current observation, slightly enlarges the Gaussian proposal covariance, and clips the correction integrand to a nonpositive interval before applying P
    
[^13]: 超越可交换性：协变量偏移下共形预测的综合基准测试

    Beyond Exchangeability: A Comprehensive Benchmark of Conformal Prediction Under Covariate Shifts

    [https://arxiv.org/abs/2612.40461](https://arxiv.org/abs/2612.40461)

    该论文首次以标准分裂共形预测为基线，将协变量偏移下的共形预测方法系统地归为四大类，并在多个低维、高维仿真场景和真实数据集上进行了全面的基准比较，为实践者选择合适方法提供了依据。

    

    共形预测在可交换性条件下提供无分布假设的不确定性量化，但要适应协变量偏移则会引入额外的假设和估计挑战。现有方法通常是在孤立且有利的场景下进行评估，并依赖于各自不同的理论保证，这使得实践者在缺乏系统比较的情况下难以确定合适的策略。为此，我们以标准分裂共形预测（SCP）作为基线，对协变量偏移下的多种共形预测方法进行了基准测试。这些方法大致可分为四大类：基于权重的方法（WCP 和熵平衡）、估计方程校准（DRP）、条件保证与偏移类保证方法（CPCG），以及分布鲁棒方法（DRO-CP、iso-DRL 和 WRCP）。我们在四个低维和三个高维的仿真设置以及一个真实数据集上对这些方法进行了比较（摘要在此处截断）。

    arXiv:2612.40461v1 Announce Type: cross  Abstract: Conformal prediction provides distribution-free uncertainty quantification under exchangeability, but adapting to covariate shift introduces additional assumptions and estimation challenges. Existing methods are typically evaluated in isolated, favorable regimes and rely on distinct theoretical guarantees, making it difficult for practitioners to identify appropriate strategies without a systematic comparison. Accordingly, we benchmark several methods for conformal prediction under covariate shift against standard split conformal prediction (SCP) as a baseline. The methods generally fall into four major classes: weight-based methods (WCP and entropy balancing), estimating-equation calibration (DRP), conditional and shift-class guarantee methods (CPCG), and distributionally robust methods (DRO-CP, iso-DRL, and WRCP). We compare these methods across four low-dimensional and three high-dimensional simulation settings and one real-world da
    
[^14]: 具有最优极小极大遗憾的线性赌博机高效随机采样方法

    Efficient Randomized Sampling for Linear Bandits with Optimal Minimax Regret

    [https://arxiv.org/abs/2612.40460](https://arxiv.org/abs/2612.40460)

    本文提出受Thompson采样启发的算法，在随机线性赌博机上实现匹配极小极大下界的$O(d\sqrt{n})$最优遗憾，且每轮仅需一次线性优化oracle调用，是首个达到该最优遗憾率的计算高效算法策略。

    

    我们提出了受Thompson采样启发的算法，对于$\mathbb{R}^d$中具有任意紧致动作集的随机线性赌博机问题，在$n$轮内实现了$O(d\sqrt{n})$的遗憾。这一结果匹配了极小极大下界，并弥合了长期以来采用膨胀扰动的线性Thompson采样最佳已知频率学派期望遗憾保证（$\widetilde{O}(d^{3/2}\sqrt{n})$阶）与极小极大速率之间的差距。我们的算法保持了Thompson采样的计算简单性，每轮仅需调用一次线性优化oracle。据我们所知，这给出了首个在具有线性优化oracle访问权限的条件下，针对一般线性赌博机达到极小极大遗憾率的计算高效算法策略。

    arXiv:2612.40460v1 Announce Type: new  Abstract: We give algorithms inspired by Thompson sampling that achieve $O(d\sqrt{n})$ regret over $n$ rounds for stochastic linear bandits with arbitrary compact action sets in $\mathbb{R}^d$. This matches the minimax lower bound and closes a longstanding gap between the best known frequentist expected regret guarantees for linear Thompson sampling with inflated perturbations, of order $\widetilde{O}(d^{3/2}\sqrt{n})$, and the minimax rate. Our algorithms retain the computational simplicity of Thompson sampling, requiring just one call to a linear optimization oracle per round. To our knowledge, this gives the first computationally efficient algorithmic strategy attaining the minimax regret rate for general linear bandits given access to a linear optimization oracle.
    
[^15]: 密集退火重要性采样：渐近正态性、自适应调度与时间并行实现

    Densely Annealed Importance Sampling: Asymptotic Normality, Adaptive Schedules and Parallel-in-Time Implementation

    [https://arxiv.org/abs/2612.40430](https://arxiv.org/abs/2612.40430)

    提出密集退火重要性采样（DAIS），通过仅缩放退火步数证明了单个粒子对数归一化常数估计量的相合性与渐近正态性（均方误差按1/T衰减），并给出仅需一个粒子的自适应退火调度调整方法及时间并行实现。

    

    退火在归一化常数估计中带来的指数级效率提升，取决于退火步数T随问题难度的缩放。然而，退火重要性采样（AIS）的实际实现和收敛保证却主要关注粒子数量。我们引入了密集退火重要性采样（DAIS），这是AIS的一种变体，它系统地仅对T进行缩放，并对其收敛性进行了严格研究。在不假设完美转移的情况下，我们证明了单个粒子的对数归一化常数估计量在密集退火极限下（即T趋于无穷时）是相合的且渐近正态的，并且对数归一化常数估计量的均方误差以1/T的速度衰减。我们进一步提出了一种仅需一个粒子即可调整退火调度的方法，同时考虑了核的不完美混合特性。我们证明了所提出的算法优于现有的方法，并展示了一种在时间维度上并行执行密集退火的高效实现方式。

    arXiv:2612.40430v1 Announce Type: cross  Abstract: The exponential efficiency gains of annealing for normalizing constant estimation depend on scaling of the number of annealing steps, T, with problem difficulty. However, practical implementations and convergence guarantees for annealed importance sampling (AIS) focus on the number of particles instead. We introduce densely annealed importance sampling (DAIS), a variant of AIS that systematically scales only T, and rigorously study its convergence. Without assuming perfect transitions, we prove that a single particle's log-normalizing constant estimator is consistent and asymptotically normal in the densely annealed limit, i.e., as T goes to infinity, and that the log-normalizing constant estimator's mean squared error decays as 1/T. We further propose a method to tune the annealing schedule using as few as one particle, while accounting for the imperfect mixing of kernels. We demonstrate that our proposed algorithm outperforms existin
    
[^16]: 面向时空预测的梯度提升决策树边际的有向核回归

    Directed Kernel Regression of Gradient Boosted Decision Tree Margins for Spatiotemporal Forecasting

    [https://arxiv.org/abs/2612.40352](https://arxiv.org/abs/2612.40352)

    提出KERMIT-Boost，通过对XGBoost的决策树边际施加有向核加权局部线性回归（结合对称空间核与非对称时间核），使梯度提升模型能够利用时空邻近观测信息进行时空预测。

    

    arXiv:2612.40352v1 公告类型： new 摘要： 梯度提升决策树（GBDT）在表格数据上表现优异，但通常假设观测值相互独立，且数据中的任何潜在结构都会被特征所捕获。然而，这种假设在时空情境中往往是不充分的，因为它忽略了空间和时间上邻近观测值所包含的预测信息。我们提出了核边际信息树（KERMIT-Boost），这是极端梯度提升（XGBoost）的一种时空适配版本。KERMIT-Boost 对早期邻近观测值的边际应用核加权局部线性回归，以生成具有时空信息的边际估计。该方法将对称的空间核与非对称的时间核相结合，使得只有过去的观测值才会对每次预测产生贡献。在实际应用中，核函数可以根据具体情境进行互换。过去邻域的贡献通过基于有效样本量的可信度比率进行调整。

    arXiv:2612.40352v1 Announce Type: new  Abstract: Gradient Boosted Decision Trees (GBDTs) perform strongly on tabular data but typically assume that observations are independent and any latent structure in the data will be captured by the features. However, this is often inadequate in spatiotemporal contexts since it overlooks predictive information contained in nearby observations in space and time. We propose KERnel Margin Informed Trees (KERMIT-Boost), a spatiotemporal adaptation of Extreme Gradient Boosting (XGBoost). KERMIT-Boost applies kernel weighted local linear regression to the margins of earlier neighbouring observations to produce spatiotemporally informed margin estimates. A symmetric spatial kernel is combined with an asymmetric temporal kernel so that only past observations contribute to each prediction. In practice, the kernels can be interchanged depending on the context. The contribution of the past neighbourhood is adjusted by a credibility ratio based on effective k
    
[^17]: 具有多个最优臂的老虎机的极小极大最优遗憾

    Minimax Optimal Regret for Bandits with Multiple Optimal Arms

    [https://arxiv.org/abs/2612.40129](https://arxiv.org/abs/2612.40129)

    本文通过提出基于二进制分片剥离和近最优臂保留的两种新算法，并建立匹配的上下界，完全解决了具有多个最优臂的多臂老虎机的极小极大遗憾问题。

    

    我们研究具有多个最优臂的多臂老虎机问题，这一设定源于许多候选者表现同样出色的实际决策应用。对于在时间范围 T 内具有 A 个最优臂的 K 臂老虎机，其极小极大遗憾已知为 $\widetilde{\Theta}\Big(\frac{K-A}{\sqrt{KA}}\sqrt{T}\Big)$，但现有上下界之间的差距可能高达 $\log^{3/2} T \log^{1/2} K$ 因子。在本文中，我们弥合了这一差距。我们首先针对 A ≤ K/2 和 A ≥ K/2 两种情形分别提出两种新算法，其核心思想是对时间范围进行二进制分片剥离以及在各轮迭代中保留一个近最优臂。我们证明当 A ≤ K/2 时它们达到遗憾 $O\big(\sqrt{KT/A}\big)$，当 A ≥ K/2 时达到 $O\Big(\frac{K-A}{K}\sqrt{T}\Big)$。我们进一步为这两种情形建立了匹配的下界。综上，我们的上界和下界共同确定了具有多个最优臂的老虎机的极小极大遗憾。

    arXiv:2612.40129v1 Announce Type: new  Abstract: We study multi-armed bandits with multiple optimal arms, a setting motivated by practical decision-making applications in which many candidates perform equally well. For $K$-armed bandits with $A$ optimal arms over horizon $T$, the minimax regret is known to be $\widetilde{\Theta}\Big(\frac{K-A}{\sqrt{KA}}\sqrt{T}\Big)$, but the gap between the existing upper and lower bounds can be as large as a $\log^{3/2} T \log^{1/2} K$ factor. In this paper, we close this gap. We first propose two novel algorithms, for the regimes $A \leq K/2$ and $A \geq K/2$ respectively, based on dyadic peeling of the horizon and the retention of a near-optimal arm across iterations. We show that they achieve regret $O\big(\sqrt{KT/A}\big)$ when $A \leq K/2$ and $O\Big(\frac{K-A}{K}\sqrt{T}\Big)$ when $A \geq K/2$. We further establish matching lower bounds for both regimes. Together, our upper and lower bounds settle the minimax regret of bandits with multiple o
    
[^18]: 利用统计与拓扑特征检测非平稳性的共现成因

    Detecting Co-Occurring Causes of Non-Stationarity with Statistical and Topological Features

    [https://arxiv.org/abs/2612.39945](https://arxiv.org/abs/2612.39945)

    本研究将持续同调等拓扑特征与传统统计特征相结合，在多机制共现的非平稳时间序列检测中显著提升了平衡准确率，证明了拓扑特征对区分共现成因的价值。

    

    在本研究中，我们考察拓扑特征是否有助于区分时间序列中同时出现的趋势、结构性突变、波动性变化和异常。我们将该问题构建为多标签分类任务，并为八种机制分别训练了一个二元检测器。使用涵盖72个类别的36,000条模拟序列，我们评估了检测准确率如何随共现机制数量的变化而变化。我们比较了仅基于TSFresh特征训练的模型与同时使用持续同调摘要特征的模型，比较过程控制了特征数量以及在相同窗口中测量的局部变异性。在独立生成的样本中，我们聚焦于包含四个共现机制的序列。添加拓扑特征使八个检测器的平均平衡准确率在逻辑回归下提高了2.6个百分点，在梯度提升下提高了1.1个百分点。

    arXiv:2612.39945v1 Announce Type: cross  Abstract: In this study, we examine whether topological features help distinguish trends, structural breaks, changes in volatility, and anomalies when they occur together in a time series. We formulated the problem as a multi-label classification task and trained a binary detector for each of eight mechanisms. Using 36,000 simulated series in 72 classes, we assessed how detection accuracy varied with the number of co-occurring mechanisms. We compared models trained on TSFresh features alone with models that also use summaries of persistent homology. The comparisons controlled for the number of features and for local variability measured in the same windows. In an independently generated sample, we focused on series with four co-occurring mechanisms. Adding topological features increased mean balanced accuracy across the eight detectors by 2.6 percentage points with logistic regression and 1.1 points with gradient boosting. After adjustment for m
    
[^19]: 带擦除的学习

    Learning with Erasures

    [https://arxiv.org/abs/2612.39885](https://arxiv.org/abs/2612.39885)

    该论文研究了每个训练样本仅随机保留部分输入坐标的“带擦除学习”问题，针对单位球上具有间隔的半空间给出了紧的分布无关样本复杂度 $\exp(\Theta_q(\min\{d,1/\sqrt{\gamma}\}))$，同时设计出多项式时间的真学习算法并证明了匹配的统计下界。

    

    我们研究带擦除的学习问题，其中每个训练样本会揭示其标签以及其输入坐标的一个随机子集。每个坐标以概率 $q$ 独立地被保留，而目标是在完全观测的输入上进行预测。哪些概念类可以从多项式数量的此类样本中被学习，哪些概念类存在多项式时间算法？我们针对 $\mathbb{R}^d$ 中单位球上具有间隔 $\gamma$ 的半空间回答了这些问题。对于固定的 $q\in(0,1)$ 以及常数精度和置信度，我们证明了分布无关的样本复杂度为 $\exp(\Theta_q(\min\{d,1/\sqrt{\gamma}\}))$。我们给出了一个运行时间关于维度和样本规模均为多项式的真学习器，并针对计算上不受限制的、可能是非真学习器证明了一个相匹配的统计下界。该算法使用低次凸多项式损失，并从被擦除的样本中获得无偏梯度估计。该下界结合了

    arXiv:2612.39885v1 Announce Type: new  Abstract: We study learning with erasures, where each training sample reveals its label and a random subset of its input coordinates. Each coordinate is retained independently with probability $q$, and the goal is to predict on fully observed inputs. Which concept classes can be learned from polynomially many such samples, and which admit polynomial-time algorithms? We answer these questions for halfspaces with margin $\gamma$ on the unit ball in $\mathbb{R}^d$. For fixed $q\in(0,1)$ and constant accuracy and confidence, we show that the distribution-free sample complexity is $\exp(\Theta_q(\min\{d,1/\sqrt{\gamma}\}))$. We give a proper learner with running time polynomial in the dimension and sample size, and prove a matching statistical lower bound against computationally unrestricted, possibly improper learners. The algorithm uses a low-degree convex polynomial loss with unbiased gradient estimates from erased samples. The lower bound combines 
    
[^20]: 球面上的正多项式：平方和表示的平均情形次数界

    Positive polynomials on the sphere: average-case degree bounds for sum-of-squares representations

    [https://arxiv.org/abs/2612.39852](https://arxiv.org/abs/2612.39852)

    该论文首次采用概率方法研究球面上正多项式的平方和表示，结合随机实代数几何技术得到了平均情形次数界的首个渐近结果，并证明球面多项式优化SOS层级的期望误差以 O(1/k^α)（α < 14/3）的速度收敛且不低于 Ω(1/k^284)。

    

    我们提出了一种新的概率方法，用于研究单位球面上正多项式的平方和（SOS）表示。我们将随机实代数几何的技术与现有的最坏情形及一般情形下SOS表示的次数界相结合，首次得到了固定维数高斯模型下SOS表示平均情形复杂度的渐近结果。我们结果的应用对应部分，是对球面上多项式优化的SOS层级收敛速度的平均情形分析。特别地，我们证明了对任意 α < 14/3 ≈ 4.67，该层级在第 k 层的期望误差至多为 O(1/k^α)，而对于标准化形式，其最坏情形误差已知为 Θ(1/k^4)。此外，我们证明该层级的期望误差至少为 Ω(1/k^284)，从而排除了超多项式收敛的可能性。

    arXiv:2612.39852v1 Announce Type: cross  Abstract: We propose a new probabilistic approach for studying sum-of-squares (SOS) representations of positive polynomials on the unit sphere. We combine techniques from random real algebraic geometry with existing degree bounds for SOS representations in the worst-case and generic regimes to obtain the first asymptotic results on the average-case complexity of SOS representations under a fixed-dimensional Gaussian model. The applied counterpart of our results is an average-case analysis of the convergence rate of the SOS hierarchy for polynomial optimization on the sphere. In particular, we prove that for any $\alpha < 14/3 \approx 4.67$, the \emph{expected} error of the hierarchy at level $k \in \N$ is at most $O(1/k^{\alpha})$, while its \emph{worst-case} error is known to be in~$\Theta(1/k^4)$ for normalized forms. Furthermore, we show that the expected error of the hierarchy is at least $\Omega(1/k^{284})$, ruling out superpolynomial conve
    
[^21]: 核条件因子模型

    Kernel conditional factor models

    [https://arxiv.org/abs/2612.39817](https://arxiv.org/abs/2612.39817)

    该论文提出基于再生核希尔伯特空间的核条件因子模型，通过带迹范数惩罚的凸优化从特征与收益面板数据中联合学习载荷、因子及因子数量，并证明了估计量的收敛性。

    

    在条件因子模型中，资产收益对因子的载荷是资产特征的函数。工具化主成分分析（IPCA）采用线性载荷和固定数量的因子。我们从一个特征与收益的面板数据中联合学习载荷、因子以及因子的数量。载荷被设定为再生核希尔伯特空间中的函数，估计量通过求解带迹范数惩罚的凸优化问题得到。表示定理将该问题简化为一个矩阵问题。该估计量给出了任意资产在给定其特征条件下无噪声收益的条件分布的估计。我们证明，若该凸问题存在唯一最小化子，则随着时期数量的增加，该估计收敛到一个依赖于正则化参数的极限。我们还表明，对于合适的正则化参数，拟合收益与无噪声收益之间的均方距离……

    arXiv:2612.39817v1 Announce Type: cross  Abstract: In a conditional factor model, the loadings of asset returns on the factors are functions of asset characteristics. Instrumented principal component analysis (IPCA) takes linear loadings and a fixed number of factors. We learn the loadings, the factors and their number jointly from a panel of characteristics and returns. The loadings are functions in a reproducing kernel Hilbert space, and the estimator solves a convex problem with a trace norm penalty. A representer theorem reduces this problem to a matrix problem. The estimator yields an estimate of the conditional distribution of the noise-free returns of any assets, given their characteristics. We prove that, if the convex problem has a unique minimizer, this estimate converges as the number of periods grows, to a limit that depends on the regularization parameter. We show that, for a suitable regularization parameter, the mean squared distance between the fitted returns and the no
    
[^22]: 打散、星形与阈值

    Shattering, Stars, and Thresholds

    [https://arxiv.org/abs/2612.37345](https://arxiv.org/abs/2612.37345)

    本文证明了任何 VC 维为 $d$、星形数为 $\mathfrak{s}$、阈值维为 $\mathfrak{t}$ 的有限二值概念类至多包含 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ 个概念，且该界的指数依赖无法改进，由此将 Sauer-Shelah-Perles 引理推广到无限域，等价于单侧有界 VC 维二部图的 Ramsey 定理，并确定 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$。

    

    我们证明，任何具有 VC 维 $d$、星形数 $\mathfrak{s}$ 和阈值维 $\mathfrak{t}$ 的有限二值概念类，其概念数量至多为 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$，且指数中对 $d$ 的线性依赖无法改进。这三个参数分别与 PAC 学习、主动学习和在线学习相关联。在包含 $m$ 个点的域上，$\mathfrak{s}$ 和 $\mathfrak{t}$ 都至多为 $m$，因此我们恢复了 Sauer-Shelah-Perles 引理中的多项式增长。然而，我们的界更进一步：将该引理推广到无限域，并为具有更多结构的概念类给出了更好的界。我们的界等价于单侧具有有界 VC 维的二部图的一个 Ramsey 定理，从而改进了 Hons (2026) 的多项式界。此外，通过调整我们的证明技术，我们确定了 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$，改进了此前……（摘要原文在此处截断）

    arXiv:2612.37345v1 Announce Type: new  Abstract: We prove that every finite binary concept class of VC dimension $d$, star number $\mathfrak{s}$, and threshold dimension $\mathfrak{t}$ has at most $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ concepts, and that the linear dependence on $d$ in the exponent cannot be improved. These three parameters are tied to PAC, active, and online learning, respectively. On a domain of $m$ points, both $\mathfrak{s}$ and $\mathfrak{t}$ are at most $m$, so we recover the polynomial growth in the Sauer-Shelah-Perles Lemma. However, our bound goes further by extending the lemma to infinite domains and giving improved bounds for classes with more structure.   Our bound is equivalent to a Ramsey theorem for bipartite graphs of bounded VC dimension on one side, which sharpens the polynomial bound of Hons (2026). Moreover, by adapting our proof technique, we determine the Erd\H{o}s-Hajnal exponent of graphs of VC dimension $d$ to be $\Theta(1/d)$, improving the lo
    
[^23]: Transformer 不仅对电路难算，对机器同样难算

    Transformers Are Hard for Machines, Not Only for Circuits

    [https://arxiv.org/abs/2612.33089](https://arxiv.org/abs/2612.33089)

    本文证明计算 transformer 所需的 $LH \cdot N^{\omega-o(1)}$ 时间下界在允许算法根据计算值进行分支的 Word-RAM 模型（数值分支算法）中依然成立，从而将已有的算术电路复杂度下界扩展到更贴近真实机器的计算模型，回答了 Saha 等人提出的公开问题。

    

    arXiv:2612.33089v1 公告类型：cross（跨列表发布）。摘要：Saha、Xu、Ye 和 Yu 构造了一个 transformer，证明当 $\omega > 2$ 时，任何扩展算术电路都无法用少于 $LH \cdot N^{\omega - o(1)} - O(LH \cdot N^2)$ 个门来计算它，并提出了一个问题：该下界在 Word-RAM（字随机存取机）模型中是否仍然成立——该模型中的算法可以根据其计算出的值进行分支。我们证明了一个定理，其推论对接下来定义的“数值分支”算法类回答了他们的问题，对所有 $\omega \geq 2$ 给出了时间下界 $LH \cdot N^{\omega-o(1)}$。如果一个 Word-RAM 算法对实数单元的操作仅来自 $\{+, -, \times, /, \exp, \ln\}$，且实数值只能通过两种方式进入字存储器——其一是比较操作，其二是被一个水平集为区间可数并集的函数读取其比特位——我们便称该算法为“数值分支”算法。修正线性激活、argmax、阈值掩码和 top-k 检索都可以由数值分支算法计算。定理内容为：如果每个扩展算术电路 agr……（摘要在此处被截断）

    arXiv:2612.33089v1 Announce Type: cross  Abstract: Saha, Xu, Ye, and Yu construct a transformer that no extended arithmetic circuit computes in fewer than $LH \cdot N^{\omega - o(1)} - O(LH \cdot N^2)$ gates when $\omega > 2$, and ask whether the bound survives in the Word-RAM model, whose algorithms branch on the values they compute. We prove one theorem, and a corollary answers their question for the numerically-branched algorithms defined next, with time lower bound $LH\cdot N^{\omega-o(1)}$ for all $\omega\ge2$.   Call a Word-RAM algorithm numerically-branched if its operations on real cells come from $\{+, -, \times, /, \exp, \ln\}$ and a real value reaches word memory only in two ways. One is a comparison; the other is a read of its bits by a function whose level sets are countable unions of intervals. Rectified activations, argmax, threshold masking, and top-$k$ retrieval are all computed by numerically-branched algorithms.   The theorem: if every extended arithmetic circuit agr
    
[^24]: 具有循环记忆的混合自注意力动力学中的聚类现象

    Clustering in Hybrid Self-Attention Dynamics with Recurrent Memory

    [https://arxiv.org/abs/2612.21111](https://arxiv.org/abs/2612.21111)

    这篇论文从理论上证明，在 Transformer 的自注意力动力学中引入循环记忆（如各向异性记忆或状态依赖门控）可以产生稳定的非共线平衡点，使 token 在无限深度下保持不同方向，而单独使用注意力或记忆机制均无法实现这一效果。

    

    本文研究了循环记忆如何改变 Transformer 中混合自注意力动力学的聚类现象。已有研究表明，当每个 token 仅关注自身及其之前的 token 时，纯 softmax 注意力会将几乎所有初始配置驱向一个共同方向。我们证明，加入循环记忆可以产生局部吸引的秩二非共线平衡点族，使 token 在无限深度下仍能保持各自不同的方向。我们研究了几种受实际架构启发的记忆规则，包括常数矩阵记忆、状态依赖的标量遗忘以及门控 delta 规则。对于这些规则，无论是单独的 softmax 注意力还是单独的循环记忆，都无法容许稳定的非共线平衡点。我们推导出了明确的条件，说明当两种机制结合时，记忆更新中的各向异性或状态依赖门控如何产生这种吸引性。数值实验对上述理论进行了验证。

    arXiv:2612.21111v1 Announce Type: cross  Abstract: In this paper, we study how recurrent memory changes clustering in hybrid self-attention dynamics for transformers. It is known that when each token attends only to itself and preceding tokens, pure softmax attention drives almost every initial configuration toward a common direction. We show that adding recurrent memory can produce locally attracting families of rank-two noncollinear equilibria, allowing tokens to retain distinct directions at infinite depth. We studied several memory rules motivated by practical architectures, including constant matrix memory, state-dependent scalar forgetting, and gated delta rules. For these rules, neither softmax attention nor recurrent memory alone admits a stable noncollinear equilibrium. We derive explicit conditions under which anisotropy or state-dependent gating in the memory update gives rise to this attraction when the two mechanisms are combined. Numerical experiments illustrate the theor
    
[^25]: 操作化较弱忠实性：恢复、歧义与计算极限

    Operationalising Weaker Faithfulness: Recovery, Ambiguity and Computational Limits

    [https://arxiv.org/abs/2610.31724](https://arxiv.org/abs/2610.31724)

    本文提出两种操作化弱忠实性的策略——邻接学习中的选择性边保护与显式保留备选有向图解释（解释家族），使结构学习器能够恢复单独独立但联合预测结果的变量（如XOR）之间的联系，将完整父对恢复率从0/20提升至20/20，且家族估计器在48/50的样本中保留了全部备选解释。

    

    变量可以联合预测某个结果，而每个变量单独却与该结果相互独立，这会导致结构学习器丢弃含有信息量的关联。我们研究如何通过两种途径来操作化较弱忠实性：一是在邻接学习器中进行选择性保护，二是显式保留备选的有向图解释。匹配实验表明，早期候选移除阶段与后期剪枝阶段两处的改动都可能是必要的。在带后代节点的噪声XOR实验中（N=10,000，20个匹配样本），将重新激活与保护相结合，使完整父节点对的恢复率从单独采用任一改动时的0/20提升至20/20，但同时会引入假边。一项验证性研究显示，家族估计器能够保留因对受保护学习器所选骨架进行定向而丢失的解释：在一个较弱信号的XOR条件下（N=10,000），它在48/50个样本中保留了完整的参考解释家族，而骨架自适应[估计器]仅为0/50。

    arXiv:2610.31724v1 Announce Type: cross  Abstract: Variables can predict an outcome jointly while each is individually independent of it, causing structure learners to discard informative links. We investigate how to operationalise weaker faithfulness through two approaches: selective protection in an adjacency learner and explicit retention of alternative directed graph explanations. Matched experiments show that changes at both an early candidate-removal stage and later pruning can be necessary. In noisy XOR with a descendant (N = 10,000, 20 matched samples), combining reactivation and protection raises complete parent-pair recovery from 0/20 for either change alone to 20/20, while adding false edges. A confirmation study shows that the family estimator can preserve explanations lost by orienting the protected learner's selected skeleton: in one weaker signal XOR condition (N = 10,000) it retains the entire reference family in 48/50 samples, compared with 0/50 for the skeleton adapte
    
[^26]: 基于广义矩匹配的差分隐私合成数据

    Differentially Private Synthetic Data via Generalized Moment Matching

    [https://arxiv.org/abs/2610.30196](https://arxiv.org/abs/2610.30196)

    提出了广义矩匹配这一通用框架，通过私有估计矩、拟合概率测度并采样合成记录来生成差分隐私合成数据，可应用于Wasserstein距离、最大均值差异等多种积分概率度量，并在固定维度下达到相差对数因子的极小极大最优误差率。

    

    我们研究了在指定的积分概率度量（IPM）下，针对[-1,1]^d中包含n条记录的任意数据库的(ε,δ)-差分隐私合成数据生成问题。我们提出了广义矩匹配方法，该方法私有地估计矩、拟合概率测度并采样合成记录。当矩误差能够控制目标IPM时，可应用一个一般性误差定理。该框架扩展了针对1-Wasserstein距离和光滑查询的切比雪夫矩匹配方法。我们将该框架应用于采用Matern核、Laplace核以及两层ReLU神经正切核的最大均值差异（MMD），还获得了切片Wasserstein-1以及由范数受限ReLU网络诱导的IPM的保证。在合成记录数量足够多的情况下，对于固定维度，这些误差率在相差对数因子的意义下是极小极大最优的。

    arXiv:2610.30196v1 Announce Type: cross  Abstract: We study $(\varepsilon,\delta)$-differentially private synthetic data for arbitrary databases of $n$ records in $[-1,1]^d$ under a specified integral probability metric (IPM). We introduce generalized moment matching, which estimates moments privately, fits a probability measure, and samples synthetic records. A general error theorem applies when moment error controls the target IPM. This framework extends Chebyshev moment matching for $1$-Wasserstein distance and smooth queries. We apply the framework to maximum mean discrepancy with Matern and Laplace kernels and a two-layer ReLU neural tangent kernel.We also obtain guarantees for sliced Wasserstein-$1$ and the IPM induced by norm-bounded ReLU networks. With sufficiently many synthetic records,these rates are minimax optimal up to logarithmic factors for fixed dimension.
    
[^27]: 在线线性回归中的特征启动：稀疏遗憾下界与紧致单变量速率

    Feature Priming in Online Linear Regression: Sparse-Regret Lower Bounds and a Tight Univariate Rate

    [https://arxiv.org/abs/2608.17573](https://arxiv.org/abs/2608.17573)

    本文证明在特征启动的在线线性回归中，三种规则均无法实现稀疏对数遗憾，并揭示了干扰插值导致的共同障碍，通过Hadamard构造给出下界。

    

    在高维在线预测中，最佳预测器可能仅依赖于少数几个特征，因此遗憾应随稀疏性而非环境维度扩展。特征启动通过从过去数据估计特征权重，并在重新缩放的设计上重新拟合最小范数预测器来实现这一目标。Warmuth和Amid在COLT 2023上询问，这三种规则中是否有任何一种能提供竞争性的在线遗憾保证。基于仅使用过去数据的自然Moore-Penrose协议，我们对这一COLT开放问题的稀疏对数形式给出了否定答案。我们的分析识别出一个共同障碍：廉价的干扰插值导致重新拟合低估了真正预测性坐标的权重。一个精确的目标质量恒等式和双符号论证将此效应转化为裁剪预测损失。Hadamard构造迫使所有三种规则对零损失单稀疏比较器产生$\Omega(\min\{T,\sqrt{d}\})$的遗憾，并附带扩展结果。

    arXiv:2608.17573v1 Announce Type: cross  Abstract: In high-dimensional online prediction, the best predictor may depend on only a few features, so regret should scale with sparsity rather than the ambient dimension. Feature priming pursues this goal by estimating feature weights from past data and refitting a minimum-norm predictor on the rescaled design. Warmuth and Amid asked at COLT 2023 whether any of three such rules admits a competitive online regret guarantee. Using the natural Moore--Penrose protocol based only on past data, we give a negative answer to the sparse-logarithmic form of this COLT open problem. Our analysis identifies a common obstruction: cheap nuisance interpolation causes the refit to underweight the truly predictive coordinate. An exact target-mass identity and a two-sign argument turn this effect into clipped prediction loss. Hadamard constructions force $\Omega(\min\{T,\sqrt{d}\})$ regret for all three rules against a zero-loss one-sparse comparator, with ext
    
[^28]: 多类PAC学习的乐观风险率

    Optimistic Rates for Multiclass PAC Learning

    [https://arxiv.org/abs/2608.10869](https://arxiv.org/abs/2608.10869)

    本文精确刻画了多类PAC学习中以预言风险 $L^*$ 为函数的极小极大超额风险，给出了相应的下界并构造出与之匹配（至多相差常数及每维一个 $\log(en)$ 因子）的确定性学习器，揭示了 $d_{DS}$ 负责寻找合理标签、$d_N$ 负责在其中选择的结构性二分，且该波动随 $L^*$ 趋近0或1而消失。

    

    我们确定了多类PAC学习的极小极大超额风险作为预言风险 $L^* = \inf_{h \in \mathcal{H}} L(h)$ 的函数。在足够大的有限字母表上，对于Natarajan维数 $d_N$ 与Daniely--Shalev-Shwartz维数 $d_{DS}$ 满足 $1 \le d_N \le d_{DS} < \infty$ 的函数类，对每个 $n \ge 1$、$L^* \in [0,1)$ 以及 $\delta \in (0,1/32]$，在置信度 $1-\delta$ 下的极小极大超额风险至少是一个普适常数的倍数：$\min\{1-L^*,\, \sqrt{\min(L^*,1-L^*)(d_N+\log(1/\delta))/n} + (d_{DS}+\log(1/\delta))/n\}$；同时，一个既不知道 $L^*$ 也不知道 $\delta$ 的确定性学习器在所有有限字母表上都能匹配该下界，仅相差常数因子以及每个维度上的一对 $\log(en)$ 因子。其中 $d_{DS}$ 决定寻找合理标签的能力，而 $d_N$ 决定在这些标签之间做出选择的能力——这一波动在 $L^* \to 0$ 和 $L^* \to 1$ 时会消失，因为只有当一个分类器判断正确而另一个判断错误时，两个分类器才会产生不同的0-1损失。

    arXiv:2608.10869v2 Announce Type: replace  Abstract: We determine the minimax excess risk of multiclass PAC learning as a function of oracle risk $L^* = \inf_{h \in \mathcal{H}} L(h)$. Over classes of Natarajan and Daniely--Shalev-Shwartz dimensions $1 \le d_N \le d_{DS} < \infty$ on large enough finite alphabets, for every $n \ge 1$, $L^* \in [0,1)$, and $\delta \in (0,1/32]$, the minimax excess risk at confidence $1-\delta$ is at least a universal constant times $$\min\left\{1-L^*,\, \sqrt{\frac{\min(L^*,1-L^*)(d_N+\log(1/\delta))}{n}} + \frac{d_{DS}+\log(1/\delta)}{n}\right\},$$ and a deterministic learner knowing neither $L^*$ nor $\delta$ matches this bound up to constants and one $\log(en)$ factor per dimension on all finite alphabets. Here $d_{DS}$ governs finding plausible labels, while $d_N$ governs choosing among them---a fluctuation vanishing as $L^* \to 0$ and $L^* \to 1$ since two classifiers incur different zero--one losses only when one is right and the other is wrong.  
    
[^29]: 小的分数与速度估计误差并不保证扩散模型和流匹配中的Wasserstein收敛性

    Small Score and Velocity Estimation Errors Do Not Guarantee Wasserstein Convergence in Diffusion and Flow Matching

    [https://arxiv.org/abs/2607.08757](https://arxiv.org/abs/2607.08757)

    该论文证明，即使分数与速度估计的误差任意小且连续动力学接近真实动力学，扩散模型与流匹配的Euler采样器仍可能不满足Wasserstein收敛，其数值样本矩发散、Wasserstein距离趋于无穷，因此小估计误差不足以保证采样分布的收敛。

    

    扩散模型和流匹配通过求解学习到的微分方程来生成样本。我们证明，即使学习到的连续动力学接近精确动力学，小的估计误差也不能保证Euler采样器的Wasserstein收敛性。我们构造了具有任意小均方误差的固定光滑分数（score）与速度估计。随着步长减小，数值样本依概率收敛到学习到的端点，但其所有正阶绝对矩均发散。因此，它们到任何具有相应有限矩的固定分布的Wasserstein距离都趋于无穷。我们还构造了固定架构下有界且全局Lipschitz的网络。尽管对每个固定网络Euler采样都收敛，但小的估计误差与连续路径误差并不能对采样步数给出一致的保证。对于扩散模型，我们展示了如何通过投影来恢复Wasserstein收敛性（原文摘要在此处被截断）。

    arXiv:2607.08757v2 Announce Type: replace-cross  Abstract: Diffusion and flow matching generate samples by solving learned differential equations. We show that small estimation errors do not guarantee Wasserstein convergence of Euler samplers, even when the learned continuous dynamics are close to the exact ones. We construct fixed smooth score and velocity estimates with arbitrarily small mean squared errors. As the step size decreases, the numerical samples converge in probability to the learned endpoints, but all positive-order absolute moments diverge. Their Wasserstein distances to any fixed distribution with the corresponding finite moment therefore tend to infinity. We also construct bounded, globally Lipschitz networks in fixed architectures. Although Euler sampling converges for each fixed network, small estimation and continuous path errors give no uniform guarantee on the number of sampling steps. For diffusion models, we show how to recover Wasserstein convergence by projec
    
[^30]: 重尾情形下协方差估计器的决策感知评估及其在最小方差投资组合中的应用

    Decision-Aware Evaluation of Covariance Estimators under Heavy Tails, with Application to Minimum-Variance Portfolios

    [https://arxiv.org/abs/2606.27462](https://arxiv.org/abs/2606.27462)

    该文在重尾收益（尾部指数介于2与4）下研究统计精度准则与决策质量准则对协方差估计器何时产生分歧，刻画了极端观测影响全局最小方差组合决策损失的机制，并证明典型决策损失与期望损失具有不同的衰减速率。

    

    决策系统中的预测模型通常依据统计精度准则来选择，而非依据其产生的决策质量。我们研究了在日收益率尾部指数 κ 介于 2 与 4 之间时，针对用于构建全局最小方差（GMV）投资组合的协方差估计器，这两种准则何时会产生分歧，以及应如何比较决策损失。GMV 决策对余维数为 p−1 的线性子空间中的估计误差不敏感；单个极端观测的代价取决于其大小以及其白化方向与市场方向之间的夹角——当该观测使所有资产发生相同幅度的变动，或当 GMV 组合在该观测处收益为零时，其代价为零。在固定维度下，样本协方差的典型决策损失以 n^{-2(κ-2)/κ} 的速率衰减，并具有一个无均值的极限分布，而其期望损失则以 n^{-(κ-2)/2} 的速率衰减。

    arXiv:2606.27462v2 Announce Type: replace-cross  Abstract: A predictive model inside a decision system is usually selected by a statistical accuracy criterion, not by the quality of the decisions it produces. We study when the two criteria disagree, and how decision losses should be compared, for a covariance estimator that feeds the global minimum-variance (GMV) portfolio when daily returns have tail index $\kappa$ between two and four. The GMV decision does not respond to estimation errors in a linear subspace of codimension $p-1$, and the cost of one extreme observation depends on its size and on the angle between its whitened direction and the market direction; the cost is zero when the observation moves all assets by the same amount or when the GMV portfolio has zero return at it. At fixed dimension, the typical decision loss of the sample covariance decays as $n^{-2(\kappa-2)/\kappa}$ and has a limit law with no mean, whereas the expected loss decays as $n^{-(\kappa-2)/2}$, also 
    
[^31]: 准确率与梯度余弦相似度遗漏了什么：通过尺度稳定性、参考有效性与深度效用评估反馈对齐

    What Accuracy and Gradient Cosine Miss: Evaluating Feedback Alignment via Scale Stability, Reference Validity, and Depth Utility

    [https://arxiv.org/abs/2606.21126](https://arxiv.org/abs/2606.21126)

    该论文揭示传统准确率与梯度余弦评估会以测量退化和聚合坍缩两种静默方式掩盖反馈对齐在深层残差网络上的失效，并提出由尺度稳定性、参考有效性和深度效用三项检查组成的评估协议及逐层余弦分析来更可靠地评估此类方法。

    

    反馈对齐（FA）方法用固定的随机矩阵替换反向传播（BP）中前向权重的转置，从而放宽了权重传输约束，并且在直接反馈对齐（DFA）中还放宽了反向锁定。标准评估依赖于任务准确率以及信用信号与BP梯度之间的余弦相似度。我们证明这一对指标会通过两种“静默”模式遗漏深层残差网络上的失效：（1）测量退化，即在末端LayerNorm架构中残差尺度的增长使BP参考梯度低于余弦分母的下限截断，导致所报告的数值由该截断决定；（2）聚合坍缩，即全局平均余弦会隐藏集中在网络某一端的对齐现象。我们引入一个包含三项检查的评估协议——尺度稳定性、参考有效性，以及相对于与方法匹配的随机特征对照的深度效用——并配合逐层余弦相似度与置信区间进行分析。

    arXiv:2606.21126v2 Announce Type: replace  Abstract: Feedback alignment (FA) methods replace the transposed forward weights of backpropagation (BP) with fixed random matrices. They relax weight transport and, in direct feedback alignment (DFA), backward locking. Standard evaluation relies on task accuracy and cosine similarity between the credit signal and the BP gradient. We show that this pair misses failures on deep residual networks through two silent modes: (1) measurement degeneracy, where residual-scale growth in terminal-LayerNorm architectures drives the BP reference gradient below the cosine denominator clamp so the clamp sets the reported value; and (2) aggregation collapse, where a global mean cosine hides alignment concentrated at one end of the network. We introduce a three-check evaluation protocol -- scale stability, reference validity, and depth utility against a method-matched random-features control -- paired with per-layer cosines and confidence intervals. On the au
    
[^32]: 鲁棒半空间学习中重加权铰链方法的平方和度数障碍：克里斯托弗函数刻画

    Sum-of-Squares Degree Barriers for the Reweighted-Hinge Method in Robust Halfspace Learning: A Christoffel-Function Characterization

    [https://arxiv.org/abs/2606.17215](https://arxiv.org/abs/2606.17215)

    本文通过克里斯托弗函数精确刻画了平方和证书在鲁棒半空间学习中的度数限制，揭示了隐藏污染的最大质量与证书度数之间的关系。

    

    arXiv:2606.17215v2 公告类型：替换  摘要：一个去除异常值的证书仅通过其低阶矩观察数据，而对手恰好利用这一点，将污染隐藏在干净数据看起来已经典型的地方，即任何有界度数测试都无法解决的盲区。该盲区具有精确大小：干净边际分布的克里斯托弗函数，这是数据分析用于检测异常值的阈值量，这里从对手的角度解读为证书无法去除的污染量。我们将这种反转转化为重加权铰链方法在恶意噪声下鲁棒学习γ-间隔半空间（Shen 2025; Zeng-Shen 2025）的组织原则：主导资源是证书的平方和度数，分辨率原则指出，在中心c处，可从度数-2t证书中隐藏的最大污染质量恰好是克里斯托弗函数λ_{t+1}(c)。三个推论随之而来，均针对中心...

    arXiv:2606.17215v2 Announce Type: replace  Abstract: A certificate that removes outliers sees the data only through its low-degree moments, and an adversary exploits exactly this, hiding corruption where the clean data already looks typical, in the blind spot no bounded-degree test resolves. That blind spot has an exact size: the Christoffel function of the clean marginal, the quantity data analysis thresholds to detect outliers, here read from the adversary's side as the corruption a certificate cannot remove. We turn this inversion into the organizing principle of the reweighted-hinge approach to robustly learning $\gamma$-margin halfspaces under malicious noise (Shen 2025; Zeng-Shen 2025): the governing resource is the Sum-of-Squares degree of the certificate, and the resolution principle states that the maximal corruption mass hideable at a center $c$ from a degree-$2t$ certificate is exactly the Christoffel function $\lambda_{t+1}(c)$. Three consequences follow, all against the ce
    
[^33]: 广义函数方差分析的结构刻画

    A Structural Characterization of Generalized Functional ANOVA

    [https://arxiv.org/abs/2605.18422](https://arxiv.org/abs/2605.18422)

    该论文首次对依赖输入情形下广义函数方差分析分解的各分量给出显式结构刻画，证明每个分量所在空间是一个与分布无关的固定参考空间除以相应边缘密度，并构造了显式 Riesz 基使各分量获得唯一且稳定的展开。

    

    函数方差分析是非参数统计与可解释机器学习中的一种基本工具：它将任意平方可积函数分解为阶数递增的效应。对于独立输入，这种分解几十年来已被充分理解。而对于实际中最常见的依赖输入情形，其各分量仅通过正交性约束来定义，现有方法只能通过约束优化、截断或离散化来近似它们。在这项工作中，我们对比于 $[0,1]^d$ 上且密度上方有界并远离零的输入，对这些分量进行了显式刻画。我们证明，包含每个分量的空间是一个固定的“参考”空间，该空间与分布无关，仅需除以相应的边缘密度，并且该权重在相差一个尺度因子的意义下是唯一的。随后，我们构造了一个显式的 Riesz 基，使得每个分量在其中具有唯一且稳定的展开……

    arXiv:2605.18422v3 Announce Type: replace-cross  Abstract: Functional ANOVA is a fundamental tool in nonparametric statistics and interpretable machine learning: it decomposes any square-integrable function into effects of increasing order. For independent inputs, this decomposition has been well understood for decades. For dependent inputs, the most common situation in practice, the components are defined only through orthogonality constraints, and existing methods can only approximate them by constrained optimization, truncation or discretization. In this work, we characterize these components explicitly for inputs supported on $[0,1]^d$ whose density is bounded above and away from zero. We prove that the space containing each component is a fixed \emph{reference} space, independent of the distribution, divided by the corresponding marginal density, and that this weight is unique up to scale. We then construct an explicit Riesz basis in which every component has a unique and stable e
    
[^34]: 持续离散化：用于贝叶斯推断的均值漂移相互作用粒子系统

    To discretize continually: Mean shift interacting particle systems for Bayesian inference

    [https://arxiv.org/abs/2605.14142](https://arxiv.org/abs/2605.14142)

    本文提出了基于均值漂移的相互作用粒子系统，通过最小化与目标分布的最大均值差异（MMD）构建少量加权样本的求积规则来近似贝叶斯积分，该方法对未知归一化常数不变，支持无梯度与梯度引导两种实现，收敛快且能处理各向异性、多模态及高维问题。

    

    在给定未归一化密度的情况下，关于概率分布进行积分是贝叶斯推断及其他领域的核心任务。我们提出了通过少量加权样本（即求积规则）来近似此类期望的新方法，该方法由一个相互作用粒子系统构建，该系统最小化与目标分布之间的最大均值差异（MMD）。这些方法将经典的均值漂移算法以及近期针对经验分布的最优量化算法扩展到了连续分布的情形。关键的是，我们的方法所创建的MMD最小化动力学对未知的归一化常数具有不变性，同时还支持无梯度和梯度引导两种实现方式。由此得到的均值漂移相互作用粒子系统收敛迅速，能够捕获各向异性和多模态特性，避免模式坍塌，并且可扩展到高维情形。我们展示了它们的……

    arXiv:2605.14142v2 Announce Type: replace-cross  Abstract: Integration against a probability distribution given its unnormalized density is a central task in Bayesian inference and other fields. We introduce new methods for approximating such expectations with a small set of weighted samples---i.e., a quadrature rule---constructed via an interacting particle system that minimizes maximum mean discrepancy (MMD) to the target distribution. These methods extend the classical mean shift algorithm, as well as recent algorithms for optimal quantization of empirical distributions, to the case of continuous distributions. Crucially, our approach creates dynamics for MMD minimization that are invariant to the unknown normalizing constant; they also admit both gradient-free and gradient-informed implementations. The resulting mean shift interacting particle systems converge quickly, capture anisotropy and multi-modality, avoid mode collapse, and scale to high dimensions. We demonstrate their per
    
[^35]: softmax自注意力中临界逆温度背后的模型无关缩放规则

    A model-agnostic scaling rule behind the critical inverse temperature in softmax self-attention

    [https://arxiv.org/abs/2605.12697](https://arxiv.org/abs/2605.12697)

    该论文提出了一个模型无关的通用理论，证明softmax自注意力的临界逆温度尺度由注意力行的间隙计数函数 $N_n$ 决定，从而统一解释了此前不同缩放定律（$(\log n)^{1/2}$、$\log n$、$(\log n)^2$）之间的差异，并为注意力得分族提供了直接的诊断工具。

    

    基于长度的logit重新缩放被广泛用于稳定长上下文自注意力，但现有分析和方法针对上下文长度 $n$ 提出了不同的逆温度定律，范围从 $(\log n)^{1/2}$ 到 $\log n$ 再到 $(\log n)^2$。我们提供了一个通用理论，表明临界尺度由每个注意力行的间隙计数函数 $N_n$ 决定，而无需指定模型结构的具体细节。通过计算从最大值开始的每个间隙内有多少竞争者，我们定义了一个上尾累积尺度，并证明它给出了softmax集中现象的临界逆温度尺度：低于该尺度时，顶级竞争者仍未被分离；高于该尺度时，注意力熵发生坍缩。该框架为缩放定律如何随 $N_n$ 变化提供了一个模型无关的更高层次解释，并为注意力得分族提供了直接的诊断工具，涵盖从理想化的理论……（原文摘要在此处截断）

    arXiv:2605.12697v2 Announce Type: replace-cross  Abstract: Length-dependent logit rescaling is widely used to stabilize long-context self-attention, but existing analyses and methods suggest different inverse-temperature laws for the context length $n$, ranging from $(\log n)^{1/2}$ to $\log n$ and $(\log n)^2$. We provide a general theory showing that the critical scale is determined by the gap-counting function $N_n$ of each attention row, without specifying the details of the model structure. Counting how many competitors lie within each gap from the maximum, we define an upper-tail accumulation scale and prove that it gives the critical inverse-temperature scale for softmax concentration: below this scale, the top competitors remain unseparated, whereas above it, the attention entropy collapses. This framework provides a model-agnostic, higher-level explanation of how scaling laws vary with $N_n$, and yields a direct diagnostic for attention-score families, from idealized theoretic
    
[^36]: 解耦下降：通过近似消息传递实现测试误差的精确追踪

    Decoupled Descent: Exact Test Error Tracking Via Approximate Message Passing

    [https://arxiv.org/abs/2604.27883](https://arxiv.org/abs/2604.27883)

    该论文提出了解耦下降（DD）训练算法，利用近似消息传递理论迭代消除数据复用带来的偏差，使训练误差能够渐近精确追踪测试误差，从而实现零成本验证和100%的数据利用率。

    

    在高维模型训练中，全批量梯度下降（及其变体）由于对训练数据精确实现的偏向逐渐增强而受到影响；这引发了系统性的“泛化鸿沟”，使得训练误差成为测试误差的不可靠代理指标。现有方法要么通过复杂的分析论证这一鸿沟是无害的，要么牺牲部分数据用作验证集。与之相反，我们提出了“解耦下降”（DD），一种新颖的基于理论的训练算法，它满足一个训练-测试恒等式——即使底层损失函数是非凸的，DD也能强制训练误差渐近地追踪测试误差（针对风格化的高斯混合模型）。在这一特定情形下，DD利用近似消息传递理论，迭代地消除因数据复用而产生的偏差，严格证明了零成本验证和100%数据利用率的可行性。此外，DD由一个低维状态演化方程所支配（摘要在此处被截断，后续内容不完整）。

    arXiv:2604.27883v2 Announce Type: replace-cross  Abstract: In high dimensional model training, full-batch gradient descent (and its variants) suffers due to progressively stronger biasing towards the exact realization of training data; this drives the systematic "generalization gap", where the train error becomes an unreliable proxy for test error. Existing approaches either argue this gap is benign through complex analysis or sacrifice data to a validation set. In contrast, we introduce decoupled descent (DD), a novel theory-based training algorithm that satisfies a train-test identity--enforcing the train error to asymptotically track the test error for stylized Gaussian mixture models, even when the underlying loss is non-convex. Within this specific regime, leveraging approximate message passing theory, DD iteratively cancels the biases due to data reuse, rigorously demonstrating the feasibility of zero-cost validation and 100% data utilization. Moreover, DD is governed by a low-di
    
[^37]: 基于得分函数的状态依赖迁移率有效朗之万动力学建模

    Score-Based Modeling of Effective Langevin Dynamics with State-Dependent Mobility

    [https://arxiv.org/abs/2604.23952](https://arxiv.org/abs/2604.23952)

    该论文将基于得分的随机降阶朗之万建模框架从恒定迁移率推广至状态依赖迁移率，利用广义涨落-耗散定理的精确有限时滞形式，通过仅依赖稳态得分的最小二乘问题进行校准，使模型能够再现系统的稳态密度与目标观测量的有限时滞关联函数。

    

    在先前的工作 [L. T. Giorgini, Phys. Rev. E 114, L012102 (2026)] 中，我们引入了一类随机降阶模型，该模型通过构造方式再现观测变量的稳态密度与短时关联，其采用的是恒定迁移率矩阵以及得分（score），即该密度的对数梯度。本文将该框架推广至状态依赖的迁移率情形，并对其进行校准，使模型还能再现所选目标观测量的有限时滞关联函数。校准利用了广义涨落-耗散定理的精确有限时滞形式，该形式将滞后关联的时间导数表示为对观测态对的平均值，且关于迁移率是线性的。当迁移率在已知场构成的基上展开时，其系数可通过仅涉及稳态得分的最小二乘问题求得，而观测量与基函数则通过数据驱动的诊断方法加以选择。

    arXiv:2604.23952v4 Announce Type: replace-cross  Abstract: In a previous work [L. T. Giorgini, Phys. Rev. E 114, L012102 (2026)], we introduced stochastic reduced-order models that reproduce by construction the stationary density and short-time correlations of the observed variables, using a constant mobility matrix and the score, the gradient of the logarithm of this density. Here we generalize the framework to state-dependent mobilities, calibrated so that the model also reproduces the finite-lag correlation functions of chosen target observables. The calibration uses exact finite-lag forms of the generalized fluctuation-dissipation theorem, which express time derivatives of lagged correlations as averages over observed pairs of states and are linear in the mobility. When the mobility is expanded on a basis of known fields, its coefficients follow from a least-squares problem involving only the stationary score, and the observables and basis are selected by data-driven diagnostics. O
    
[^38]: 基于希尔伯特空间高斯过程的快速且可证明准确的序贯设计

    Fast and Provably Accurate Sequential Designs using Hilbert Space Gaussian Processes

    [https://arxiv.org/abs/2604.20414](https://arxiv.org/abs/2604.20414)

    提出基于希尔伯特空间高斯过程的有限特征框架，为核积分型采集函数提供快速且可证明准确的闭式近似，从而大幅加速昂贵实验的序贯设计。

    

    高斯过程被广泛应用于昂贵实验的序贯设计中，用于对未知曲面进行精确仿真。许多具有统计动机的采集函数，包括积分均方预测误差、贝叶斯求积后验方差以及区域级主动搜索准则，都需要在有界域上对核积分进行重复评估。现有方法要么仅适用于有限类别的核-测度对，要么依赖蒙特卡洛和数值求积方法，这些方法在序贯设计循环中会带来巨大的计算成本。我们提出了一个有限特征框架，用于构建此类核积分采集函数的计算高效的闭式近似。该方法通过具有解析可积性的截断特征展开来表示核函数。我们利用希尔伯特空间高斯过程实现了该框架，该方法适用……

    arXiv:2604.20414v2 Announce Type: replace-cross  Abstract: Gaussian processes are widely used for accurate emulation of unknown surfaces in the sequential design of expensive experiments. Many statistically motivated acquisition functions, including integrated mean squared prediction error, Bayesian quadrature posterior variance, and region-level active search criteria, require repeated evaluation of kernel integrals over bounded domains. Existing approaches either apply only to a limited class of kernel--measure pairs or rely on Monte Carlo and numerical quadrature methods that incur substantial computational cost within the sequential design loop. We propose a finite-feature framework for constructing computationally efficient closed-form approximations to such kernel-integral acquisition functions. The method represents kernels through a truncated feature expansion with analytically tractable integrals. We implement the framework using the Hilbert space Gaussian process, which appli
    
[^39]: 一步式基于分数的密度比估计

    One-Step Score-Based Density Ratio Estimation

    [https://arxiv.org/abs/2604.10672](https://arxiv.org/abs/2604.10672)

    提出了一种部分解析、无需求解器的一步式分数密度比估计框架OS-DRE，通过将时间分数分解为空间分量并用解析径向基函数表示时间分量，在保持估计精度的同时大幅提升计算效率。

    

    密度比估计（DRE）是量化概率分布之间差异的一种有用工具，但现有方法通常需要在估计质量与计算效率之间进行权衡。经典的直接DRE方法在推理阶段通常效率较高，但当分布之间的差异较大时，其性能可能会严重下降。相比之下，基于分数（score-based）的DRE方法在这类场景中往往能给出更准确的估计，但它们通常需要大量重复的函数求值和数值积分。我们提出了一步式基于分数的密度比估计（OS-DRE），这是一个部分解析且无需求解器的框架，旨在结合这两类方法的互补优势。OS-DRE将时间分数分解为空间分量与时间分量，并用解析的径向基函数（RBF）框架来表示后者。这一形式将原本难以处理的（摘要在此处被截断）

    arXiv:2604.10672v3 Announce Type: replace-cross  Abstract: Density ratio estimation (DRE) is a useful tool for quantifying discrepancies between probability distributions, but existing approaches often involve a trade-off between estimation quality and computational efficiency. Classical direct DRE methods are usually efficient at inference time, yet their performance can seriously deteriorate when the discrepancy between distributions is large. In contrast, score-based DRE methods often yield more accurate estimates in such settings, but they typically require considerable repeated function evaluations and numerical integration. We propose One-step Score-based Density Ratio Estimation (OS-DRE), a partly analytic and solver-free framework designed to combine these complementary advantages. OS-DRE decomposes the time score into spatial and temporal components, representing the latter with an analytic radial basis function (RBF) frame. This formulation converts the otherwise intractable 
    
[^40]: 射频指纹识别的通用机器学习框架：综述

    A Generic Machine Learning Framework for Radio Frequency Fingerprinting: A Review

    [https://arxiv.org/abs/2510.09775](https://arxiv.org/abs/2510.09775)

    本综述提出了一种通用的机器学习射频指纹识别框架，该框架不依赖特定辐射源或信号类型，能够自动学习复杂指纹，性能优于传统方法。

    

    射频（RF）发射器的指纹识别通常涉及从其接收信号中提取独特的特征。对射频指纹识别（RFF）精细度要求最高的下游任务被称为特定辐射源识别（SEI），其目标是识别每一个单独的发射机。RFF和SEI拥有悠久的历史，在民用和国防领域有着众多应用，例如无线设备的物理层认证、射频取证、电子支援、电磁战等。近年来，机器学习（ML）RFF技术因其能够自动学习复杂指纹而日益流行。这类方法通常与辐射源或信号类型无关，与往往劳动密集、缺乏灵活性、且仅适用于特定辐射源类型或传输方案的传统RFF方法相比，具有更优越的性能。在本文中，我们……

    arXiv:2510.09775v4 Announce Type: replace  Abstract: Fingerprinting radio frequency (RF) emitters typically involves finding unique characteristics that are featured in their received signal. The downstream task that requires the most meticulous RF fingerprinting (RFF) is known as specific emitter identification (SEI), which entails recognising each \textit{individual} transmitter. RFF and SEI have a long history with numerous civilian and defence applications such as physical-layer authentication of wireless devices, RF forensics, electronic support, electromagnetic warfare, to name a few. In recent years, Machine Learning (ML) RFF techniques have become popular due to their ability to automatically learn intricate fingerprints. They are generally emitter or signal-type agnostic and deliver superior performance when compared to traditional RFF methods that are often labour-intensive, inflexible, and only applicable to a particular emitter type or transmission scheme. In this paper, we
    
[^41]: 加性潜在位移假设下扰动建模的外推保证

    Extrapolation Guarantees for Perturbation Modeling Under the Additive Latent Shift Assumption

    [https://arxiv.org/abs/2504.18522](https://arxiv.org/abs/2504.18522)

    本文提出扰动分布自编码器（PDAE），在加性潜在位移假设下证明了扰动表示和效应在正交变换意义下可辨识，并为可表示为已见扰动线性组合的未见扰动提供了外推泛化保证。

    

    我们研究对基因敲除等扰动在单细胞RNA计数等测量数据上所产生影响进行建模的问题。给定某些扰动的数据，我们的目标是预测新扰动组合下测量数据的分布。为了解决这一具有挑战性的外推任务，我们假设扰动在一个合适的未知嵌入空间中以加性方式发挥作用。我们将数据生成过程形式化为一个潜变量模型，其中扰动等价于潜空间中的均值平移，并且可以加性地组合。随后我们证明，在训练扰动足够多样化的条件下，表示和扰动效应在正交变换意义下是可辨识的，并利用这一点为那些可以表示为已见扰动线性组合的未见扰动推导出外推保证。为了从数据中估计该模型，我们提出了扰动分布自编码器（PDAE）。

    arXiv:2504.18522v4 Announce Type: replace-cross  Abstract: We consider the problem of modeling the effects of perturbations like gene knockouts on measurements such as single-cell RNA counts. Given data for some perturbations, we aim to predict the distribution of measurements for new combinations of perturbations. To address this challenging extrapolation task, we posit that perturbations act additively in a suitable, unknown embedding space. We formulate the data-generating process as a latent variable model, in which perturbations amount to mean shifts in latent space and can be combined additively. We then prove that, given sufficiently diverse training perturbations, the representation and perturbation effects are identifiable up to orthogonal transformation and use this to derive extrapolation guarantees for unseen perturbations that can be expressed as linear combinations of seen ones. To estimate the model from data, we propose the perturbation distribution autoencoder (PDAE), 
    
[^42]: 一种基于矩匹配的可测试学习方法及Rademacher复杂度的新刻画

    A Moment-Matching Approach to Testable Learning and a New Characterization of Rademacher Complexity

    [https://arxiv.org/abs/2211.13312](https://arxiv.org/abs/2211.13312)

    本文提出基于矩匹配与概率度量距离的新方法，为所有允许低度夹逼多项式的概念类构建高效可测试学习器，并作为推论恢复了Rubinfeld-Vasilyan的结果且加以改进。

    

    arXiv:2211.13312v2 公告类型：替换 摘要：Rubinfeld和Vasilyan（STOC 2023）近期的一篇杰出论文开创了“可测试学习”（testable learning）的研究方向，其目标是用可高效验证的假设来替代难以验证的分布假设（如高斯性），并要求学习器在未知分布通过相应测试时能够保证成功。在该模型下，他们给出了在可被高斯分布证明满足的可测试假设下学习半空间的高效算法。本文提出了一种开发可测试学习算法的强大新方法，利用了矩匹配以及概率空间中度量距离的工具。我们为任何允许低度“夹逼多项式”（sandwiching polynomials）的概念类获得了高效的可测试学习器，这涵盖了我们所拥有普通不可知学习器的大多数重要例子。作为我们技术的推论，我们恢复了Rubinfeld和Vasilyan的结果，同时取得了改进（摘要在此处截断）。

    arXiv:2211.13312v2 Announce Type: replace  Abstract: A remarkable recent paper by Rubinfeld and Vasilyan (STOC 2023) initiated the study of \emph{testable learning}, where the goal is to replace hard-to-verify distributional assumptions (such as Gaussianity) with efficiently testable ones and to require that the learner succeed whenever the unknown distribution passes the corresponding test. In this model, they gave an efficient algorithm for learning halfspaces under testable assumptions that are provably satisfied by Gaussians.   In this paper we give a powerful new approach for developing algorithms for testable learning using tools from moment matching and metric distances in probability. We obtain efficient testable learners for any concept class that admits low-degree \emph{sandwiching polynomials}, capturing most important examples for which we have ordinary agnostic learners. We recover the results of Rubinfeld and Vasilyan as a corollary of our techniques while achieving impro
    
[^43]: 贝叶斯神经网络：导论与综述

    Bayesian Neural Networks: An Introduction and Survey

    [https://arxiv.org/abs/2006.12024](https://arxiv.org/abs/2006.12024)

    本文对贝叶斯神经网络及其开创性研究进行了介绍和综述，比较了不同的近似推理方法，并指出了未来研究可以改进现有方法的方向。

    

    神经网络（NNs）在许多具有挑战性的机器学习任务中提供了最先进的结果，例如计算机视觉、语音识别和自然语言处理领域的检测、回归和分类。尽管取得了成功，但神经网络通常以频率学派的方式实现，这意味着它们无法对其预测中的不确定性进行推理。本文介绍了贝叶斯神经网络（BNNs）及其实现方面的开创性研究，比较了不同的近似推理方法，并以此来突出未来研究可以在哪些方面改进现有方法。

    arXiv:2006.12024v4 Announce Type: replace-cross  Abstract: Neural Networks (NNs) have provided state-of-the-art results for many challenging machine learning tasks such as detection, regression and classification across the domains of computer vision, speech recognition and natural language processing. Despite their success, they are often implemented in a frequentist scheme, meaning they are unable to reason about uncertainty in their predictions. This article introduces Bayesian Neural Networks (BNNs) and the seminal research regarding their implementation. Different approximate inference methods are compared, and used to highlight where future research can improve on current methods.
    
[^44]: 面向斗地主的组合Q学习

    Combinatorial Q-Learning for Dou Di Zhu

    [https://arxiv.org/abs/1901.08925](https://arxiv.org/abs/1901.08925)

    本文提出组合Q学习（CQL）方法，通过两阶段网络缩减动作空间并结合顺序不变的max池化操作提取基本动作间关系，有效解决了斗地主中巨大组合动作空间的挑战，其性能优于朴素Q学习和A3C等基线算法。

    

    近年来，深度强化学习（DRL）受到了广泛关注，并已被证明能够在Atari游戏和围棋中达到甚至超越人类水平。然而，这些游戏通常被假设具有少量固定的动作数量，并且可以用简单的CNN网络进行训练。在本文中，我们研究了一类在亚洲流行的特殊纸牌游戏——斗地主，在该游戏中，两个对抗性的智能体组在每个时间步都必须考虑大量的出牌组合，从而导致动作数量巨大。我们提出了一种处理组合动作的新颖方法，称之为组合Q学习（CQL）。我们采用两阶段网络来缩减动作空间，并利用顺序不变的max池化操作来提取基本动作之间的关系。实验结果表明，我们的方法优于其他基线学习算法，如朴素Q学习和A3C。我们还开发了一个易于使用的纸牌游戏环境……

    arXiv:1901.08925v3 Announce Type: replace-cross  Abstract: Deep reinforcement learning (DRL) has gained a lot of attention in recent years, and has been proven to be able to play Atari games and Go at or above human levels. However, those games are assumed to have a small fixed number of actions and could be trained with a simple CNN network. In this paper, we study a special class of Asian popular card games called Dou Di Zhu, in which two adversarial groups of agents must consider numerous card combinations at each time step, leading to huge number of actions. We propose a novel method to handle combinatorial actions, which we call combinatorial Q-learning (CQL). We employ a two-stage network to reduce action space and also leverage order-invariant max-pooling operations to extract relationships between primitive actions. Results show that our method prevails over other baseline learning algorithms like naive Q-learning and A3C. We develop an easy-to-use card game environments and tr
    

