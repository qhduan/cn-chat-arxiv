# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Individualized predictive uncertainty via distributional random forests](https://arxiv.org/abs/2612.19021) | 提出DRF-PI方法，无需参数分布假设和额外数据分割，利用分布随机森林为任意基础模型构建并局部校准个体化预测区间，克服传统共形方法在异质性条件下的覆盖不足与区间过宽问题。 |
| [^2] | [A Base-Anchored Representation of Fitted Loss Models](https://arxiv.org/abs/2612.18974) | 该论文提出将拟合损失模型与选定的基准水平结合后进行锚定函数分解，从而得到精确、唯一且无需参考组合的费率相对值，为跨模型族的精算解释与模型比较提供了统一的工具。 |
| [^3] | [Stochastic Subspace Descent Algorithms for Non-Convex Black-Box Optimization](https://arxiv.org/abs/2612.18971) | 提出了SSD-STORM和SSD-AdaSTORM两种随机子空间下降算法，通过在随机子空间中局部学习代理模型并结合递归方差缩减与动量更新，显著降低评估次数，高效求解梯度不可得且评估昂贵的非凸黑箱优化问题。 |
| [^4] | [Forgetting in Continual Kernel Ridge Regression with a Fixed Coreset](https://arxiv.org/abs/2612.18964) | 该论文将正交投影分析框架从过参数化线性回归扩展到核岭回归，证明朴素的持续学习者会几何收敛到所有数据的最小范数插值解从而使遗忘消失，并进一步研究了仅用m个数据点（固定核心集）表示函数的核心集学习者的遗忘行为。 |
| [^5] | [Stein-Bregman Transport: A Unified Theory of Diffusion, Inductive Moment Matching and Drifting](https://arxiv.org/abs/2612.18959) | 该论文提出了斯坦因-布雷格曼传输统一框架，通过归纳视界、密度幂指数和场评估定律三个坐标将扩散模型、归纳矩匹配与漂移模型统一起来，并证明噪声注入可得到精确的 Wasserstein 梯度流，而权重坍缩定律则揭示了跨越不同设置的一致局部信噪比障碍。 |
| [^6] | [Best Arm Identification with Biased Contexts](https://arxiv.org/abs/2612.18944) | 该论文研究在奖励观测因源分布与目标分布不匹配而产生选择偏差时，如何利用目标分布的已知矩信息进行主动去偏，从而实现序贯的最优臂识别。 |
| [^7] | [CRYSTAL: Cluster-geometry-inspired Spectral Algorithm for Binary Latent Feature Models](https://arxiv.org/abs/2612.18930) | 该论文提出 CRYSTAL 谱算法，利用指数级潜在画像的奇异子空间嵌入所形成的平行多面体“晶体”几何结构，将二元潜在特征模型中的潜在画像恢复转化为可高效求解的问题，实现了可扩展且具理论保证的方法。 |
| [^8] | [Toward Distributionally Robust Decision-Focused Learning](https://arxiv.org/abs/2612.18873) | 该论文提出了一种分布鲁棒的决策导向学习框架，利用经验Sinkhorn散度作为非一致性分数对学习到的条件分布进行共形校准以构造Wasserstein模糊集，在有限样本下提供边际覆盖率保证并实现端到端任务感知训练，从而增强下游决策对模型误差的鲁棒性。 |
| [^9] | [Causal Fairness under Distribution Shifts: Invariance Classes](https://arxiv.org/abs/2612.18836) | 该论文提出因果不变类框架，刻画了在分布偏移下因果公平的线性预测器何时仍保持公平：当敏感属性对中介变量的平均效应被保持时可采纳性得以维持，否则以线性方式失效。 |
| [^10] | [Failure of Correlation Filters in Selecting Contributing Features](https://arxiv.org/abs/2612.18768) | 本文揭示了基于相关性阈值筛选特征的缺陷——合并数据的相关性可能与每个分区的相关性符号相反，从而误删真正有效的特征，并推导出该现象发生的理论条件，在17个真实数据集上得到验证。 |
| [^11] | [Corrector-Based Diffusion Posterior Sampling](https://arxiv.org/abs/2612.18747) | 提出了一种无需粒子系统的基于校正器的扩散后验采样框架，通过端点一致的退火路径和参数化不变的朗之万能量几何，克服了传统DPS方法在多峰逆问题上出现的分支平均、死区和脱离流形跳变等失效模式。 |
| [^12] | [Discovering Hidden Dynamics and Reconstructing Continuous-time Evolution of Black-box Systems from Endpoint-only Observations](https://arxiv.org/abs/2612.18727) | 提出一种连续时间代理建模方法，仅利用黑箱系统的初始-终端状态对，通过稀疏回归识别稀疏常微分方程并联合估计方程系数与代理参数，从而重构系统未被观测的隐藏连续时间动力学。 |
| [^13] | [Bayesian Learning of Graph-Based Interaction Potentials with Applications to Studying Animal Behavior](https://arxiv.org/abs/2612.18719) | 该论文将相互作用智能体系统的动力学辨识问题转化为贝叶斯逆问题，联合推断图结构与消息函数形式，提出了基于图信号处理（GSP）的新视角，并将其应用于动物行为研究。 |
| [^14] | [Learning Nonlinear Dynamics with Unknown Spatially Heterogeneous Parameters from Sparse Trajectories](https://arxiv.org/abs/2612.18711) | 该论文提出一种物理信息方法，通过联合估计观测间的连续状态路径和由独立神经子网络表示的共享参数场，从稀疏且不均匀分布的轨迹数据中重构非线性动力系统中随状态变化的未知空间非均匀系数。 |
| [^15] | [Privacy and Release Size in Synthetic Data: Optimal Disclosure Power](https://arxiv.org/abs/2612.18601) | 该论文提出了以“最优披露力”上限为核心的新型合成数据隐私准则，并估计出满足该准则的最大安全发布规模（发布容量），表明控制发布数量可以在不牺牲数据质量的前提下实现隐私保护。 |
| [^16] | [PoSE: Complementary Predictive and Structural Energies for Time Series Anomaly Detection](https://arxiv.org/abs/2612.18552) | PoSE 将预测能量与多尺度窗口统计量偏差相结合，即使在预测器适应持续性异常、预测误差被削弱的情况下也能保留检测信号，从而在多个冻结预测基础模型上显著提升时间序列异常检测性能。 |
| [^17] | [Beyond Optimal Scaling: Adaptive High-dimensional Sub-Cauchy Sampling via Geometry Matching](https://arxiv.org/abs/2612.18524) | 该论文证明最优缩放理论无法唯一确定次柯西投影采样器的投影参数，进而提出“几何匹配”理论，给出两个判别准则以实现投影参数的几何自适应调参。 |
| [^18] | [Last-Iterate Central Limit Theorems for Stochastic Extragradient with Variable Stepsize Scaling in Bilinear Saddle-Point Optimization](https://arxiv.org/abs/2612.18494) | 本文首次为双线性鞍点优化中使用可变步长缩放的随机外梯度方法建立了末次迭代中心极限定理，从而在分布层面深化了对末次迭代收敛行为的理解。 |
| [^19] | [Active Preference Learning Under Deployment Shift and Ties](https://arxiv.org/abs/2612.18466) | 该论文针对反馈来源分布存在部署偏移且评分可能出现平局的现实场景，通过局部偏差-方差分析推导出使方差最小化的数据来源分配方案，并扩展至来源与回答对的联合选择，同时刻画了固定平局参数下Rao-Kupper模型的转变行为。 |
| [^20] | [Kernel Dispersing Diffusion Sampling](https://arxiv.org/abs/2612.18414) | 该论文提出 KDDS 方法，通过时间相关的 Wasserstein 梯度流将基于粒子的密度近似融入扩散采样，利用核化的分散粒子提升有限采样预算下对目标分布各模式的覆盖能力。 |
| [^21] | [Domain Adaptation and Uncertainty-Aware Damage Localization and Severity Estimation of Structures](https://arxiv.org/abs/2612.18381) | 本文提出部分域分离网络，通过仅对齐健康样本的多核最大均值差异方法，将有限元仿真数据的知识迁移到仅有基准测量数据的真实结构上，实现损伤的检测、定位与严重程度评估及不确定性量化。 |
| [^22] | [Direct and Indirect Effects of Stochastic Interventions under Unmeasured Confounding](https://arxiv.org/abs/2612.18353) | 该论文提出了近端识别框架，在存在未测量混杂的情况下，通过观测到的混杂代理变量识别依赖自然处理与基线协变量的随机干预策略的总体、直接和间接效应，并给出结局回归、加权及双重稳健的识别表示。 |
| [^23] | [Distributional Reinforcement Learning via Bellman-Closed Statistics](https://arxiv.org/abs/2612.18265) | 该论文提出基于贝尔曼封闭矩的分布式强化学习框架，无需中间投影步骤即可传播回报分布近似，将W₁误差界相比现有方法改进了1/(1-γ)倍，并证明结合最大熵重构后仅需少量矩即可恢复精确的回报分布。 |
| [^24] | [Budget-Constrained Pruning through a Bilevel Continuous Relaxation](https://arxiv.org/abs/2612.18138) | 该论文提出用双层连续松弛方法将FLOP预算约束下的结构化剪枝组合问题转化为预算多面体上的连续优化问题，并证明随着耦合参数增大，连续下界趋于紧致且最优解收敛到对应离散剪枝方案的多面体顶点。 |
| [^25] | [Trajectory-Level Physics-Informed Uncertainty Quantification](https://arxiv.org/abs/2612.18045) | 该论文提出了一种轨迹层面的物理信息不确定性量化方法，通过利用物理残差学习误差尺度并校准预测阈值，在轨迹可交换性假设下对新轨迹实现了有限样本的误覆盖率控制。 |
| [^26] | [Anchor-Based Factor Alignment for Transfer Learning with Heterogeneous Covariates](https://arxiv.org/abs/2612.17949) | 该论文提出AFA-TL方法，利用载荷近似共享的锚点特征对齐多源异构数据集中主成分分析估计的因子，并结合深度ReLU网络学习共享非线性表示，从而在目标标签稀缺时实现有效的迁移学习。 |
| [^27] | [When Does Row Normalization Help Spectral Gradient Descent? A Statistical Perspective](https://arxiv.org/abs/2612.17944) | 本文在含各向异性噪声与标签损坏的矩阵输入二分类模型中，刻画了梯度下降与谱梯度下降（含或不含行归一化）四种算法的隐式偏差，通过有效信噪比给出了良性过拟合与灾难性过拟合的充分条件，并揭示了行归一化何时能改善泛化性能。 |
| [^28] | [SPIFFY-MCMC: Speed-Partitioned InFerence with Fidelity laYers for MCMC](https://arxiv.org/abs/2612.17898) | SPIFFY-MCMC将多保真度近似与快-慢参数分区相结合，同时利用两种资源优势加速MCMC推断，在高斯过程回归、宇宙学和地震学任务中均优于单一方法。 |
| [^29] | [Deep Learning and Causal Inference in Preclinical Drug Discovery: From Prediction to Causal Evidence](https://arxiv.org/abs/2612.17861) | 本综述将因果推断概念引入临床前药物发现中的深度学习应用，提出“估计量优先”框架，强调预测性能不等于因果证据，为从预测走向因果证据提供了系统的方法论指导。 |
| [^30] | [Dual Convergence Analysis of Wasserstein Variational Schemes via Hypercontractivity](https://arxiv.org/abs/2612.17706) | 该论文利用时变参考测度的一般超压缩性结果，为JKO格式和近端采样器这两种Wasserstein变分格式建立了对偶表述，并从对偶角度独立推导出相对熵收缩速率，无需依赖原始（primal）分析。 |
| [^31] | [Local Beats Global: Exploiting Low-Fidelity Structure in High-Dimensional Multi-Fidelity Bayesian Optimisation](https://arxiv.org/abs/2612.17688) | 该论文发现在高维稀疏预算下低保真评估的价值在于为局部优化提供可靠搜索方向而非改进全局代理模型，并据此提出SA-MFBO方法，通过自适应低保真方向搜索与目标保真贝叶斯优化相结合，解决了经典多保真方法在高维场景下失效的问题。 |
| [^32] | [Population Gradient Equilibrium under Distribution Drift](https://arxiv.org/abs/2612.17612) | 该论文研究在分布漂移情形下如何在部署时实现总体梯度均衡，提出 GD 检查点采样与滚动批优化两种方法，并给出将期望部署梯度精确分解为端点项和失配项的有限时间恒等式。 |
| [^33] | [Proof-carrying hypothesis testing: certified statistical inference by AI](https://arxiv.org/abs/2612.17446) | 本文提出“证据携带假设检验”协议：在科学家保密数据的条件下，AI 生成针对特定原假设的检验方法并附上形式化有效性证明，从而实现对 AI 统计推断的可认证，并直面 Bahadur–Savage 定理与 Lindley 悖论等相关统计悖论。 |
| [^34] | [Modelling Systemic Effects of Detecting and Reclassifying Under-Triaged Patients in a Pediatric Emergency Department](https://arxiv.org/abs/2612.17400) | 该研究利用梯度提升树模型预测儿科急诊科中最初被分诊为非紧急患者的危及生命恶化风险，并创新性地提出离散事件建模框架来模拟重新分类患者对急诊科整体医疗资源竞争与救治延误的系统性权衡影响。 |
| [^35] | [Information-Exploration Duality Under Identification: Sharp Regret Constants, Probe-Variance Caps, and the Alignment Price of Confounding](https://arxiv.org/abs/2612.11287) | 该论文揭示了混杂环境下因果效应辨识中“信息获取即控制误差”的对偶关系，推导出 √T 局部极小极大遗憾的紧致常数并证明单次固定幅度探测后坚定执行即可达到最优，同时给出每轮探测方差上限下逐时间跨度精确贝叶斯最优的探测策略，其核心论证经 Rocq 机器验证。 |
| [^36] | [Unknown-scale sharp mean estimation under finite covariance](https://arxiv.org/abs/2612.09049) | 该论文提出了在协方差有限且尺度未知情形下的均值估计器，在仅假设二阶矩有限的条件下达到了尖锐的高斯主导常数，其置信半径为 σ√(2L/N) 加上低阶余项。 |
| [^37] | [Fold Design for Cross-Fitting on Networks and Panels](https://arxiv.org/abs/2612.01764) | 该论文证明交叉拟合中最小化代入方差的最优折分割等价于图上的平衡最大割而非最小割，并在延迟网络干扰的环结构上借助de Bruijn图与多项式时间动态规划给出精确最优折设计的刻画与求解。 |
| [^38] | [A Spectral Boundary for Independence Learnability](https://arxiv.org/abs/2610.38999) | 该论文刻画了时间序列独立性可学习性的理论边界——在由共同特征频率确定的联合平稳遍历类中，独立性可学习当且仅当每个规律仅以零作为其唯一的共同特征频率，并提出了一种达到该边界且具有极小化最优误差率的检验方法。 |
| [^39] | [One-Layer Transformers Provably Learn In-Context K-Nearest Neighbor Prediction with Chain-of-Thought](https://arxiv.org/abs/2610.16798) | 本文从理论上证明单层Transformer可通过思维链训练可证明地学会上下文中的K近邻预测，突破了softmax注意力难以直接关注多个近邻的固有局限。 |
| [^40] | [Regularized Small Area Estimation with Graph Laplacian Benchmarking priors](https://arxiv.org/abs/2610.11266) | 提出了一类新的贝叶斯基准化先验族（含基于图拉普拉斯的正则化版本），可在小区域估计中同时实现跨区域信息借用与对可靠总体数据的基准化校准，并针对退化先验设计了基于降参数化的定制MCMC算法。 |
| [^41] | [Sharper Regret Bounds for Time-Varying Gaussian Process Bandits with Constant Exploration](https://arxiv.org/abs/2608.18863) | 本文提出在时变高斯过程强盗问题中，通过每轮局部置信事件，使用恒定探索参数的GP-UCB算法即可获得更紧的遗憾界，无需随时间增长探索参数。 |
| [^42] | [An adaptive split-combine Gaussian mixture filter for nonlinear and multimodal state estimation](https://arxiv.org/abs/2608.04430) | 本文提出了一种无需在线数值优化的自适应分裂-合并高斯混合滤波器（AMF），能够准确跟踪非线性系统中不对称、多峰概率密度函数的时间演化。 |
| [^43] | [On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems](https://arxiv.org/abs/2607.28080) | 该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。 |
| [^44] | [Variational Consensus Monte Carlo for Bayesian Mixture](https://arxiv.org/abs/2606.19643) | 该论文提出将变分共识蒙特卡洛方法扩展至过度拟合的贝叶斯混合模型，在联邦学习环境下自动推断簇数量和所有模型参数，从而在医疗数据无法跨节点共享的隐私约束下实现分布式贝叶斯后验推断。 |
| [^45] | [Smoothness-Based Derandomization of PAC-Bayes Bounds](https://arxiv.org/abs/2606.19105) | 该论文提出了针对平滑损失函数的PAC-Bayes去随机化框架，通过Jensen间隙类的Rademacher复杂度精确量化了从Gibbs预测器到后验均值确定性预测器的泛化代价，得到了以参数雅可比和海森矩阵刻画平坦性的确定性预测器泛化界，并据此设计了实用的正则化器。 |
| [^46] | [Scalable and Interpretable Representation Alignment with Ordinal Similarity](https://arxiv.org/abs/2606.16379) | 该论文提出基于序数一致性的三元组（TSI）和四元组（QSI）相似度指数，构建了一个本质可解释、对异常值鲁棒且计算高效可扩展的表征对齐评估框架，并证明了TSI与互最近邻局部邻域对齐之间的形式等价关系。 |
| [^47] | [Looped Transformers with Layer Normalization Provably Learn the Power Method](https://arxiv.org/abs/2606.00605) | 本文证明带层归一化的循环线性Transformer在仅通过主成分预测任务训练后，经梯度下降会收敛到实现幂法的解，每个自注意力层对应一次幂迭代，揭示了此类模型的“算法隐式偏差”。 |
| [^48] | [Do Deep Networks Forget Initialization? A Forgetting-Time View of Practical Inductive Bias](https://arxiv.org/abs/2605.29152) | 该论文提出“初始化记忆”概念，通过实验揭示低学习率SGD在训练后仍保留初始化偏置（测试准确率可相差26.5个百分点），而Adam系列优化器以及配合大学习率和显式L2范数控制的SGD则能基本消除这种对初始化的依赖。 |
| [^49] | [CurveRL: Principled Distribution-Aware Context Reweighting for LLM Reasoning](https://arxiv.org/abs/2605.24331) | 该论文将RLVR中的提示重加权形式化为效用泛函的泛函导数，建立了涵盖REINFORCE和GRPO的统一最优性框架，并提出基于分位数坐标变换的CurveRL方法，根据通过率的秩和密度而非绝对值进行分布感知重加权，从而提升大语言模型的推理能力。 |
| [^50] | [Symmetrization of Loss Functions for Robust Training of Neural Networks in the Presence of Noisy Labels](https://arxiv.org/abs/2605.20347) | 该论文提出了一种将任意多类损失函数唯一分解为对称损失函数与类别不敏感项之和的对称化方法，证明了对称化交叉熵所得到的多类无铰链损失是唯一的多类凸对称损失函数，从而为噪声标签下的鲁棒训练提供了理论保证。 |
| [^51] | [Benchmarking noisy label detection methods](https://arxiv.org/abs/2510.16211) | 本文通过将噪声标签检测方法分解为三个核心组件，提出统一基准任务和新指标，系统比较了多种方法在视觉和表格数据上的性能。 |
| [^52] | [Blade: A Derivative-free Bayesian Inversion Method using Diffusion Priors](https://arxiv.org/abs/2510.10968) | Blade是一种结合扩散模型先验、仅通过前向评估即可在非线性高维问题上产生准确且校准良好的后验分布的无导数贝叶斯反演方法。 |
| [^53] | [Higher-arity PAC learning, VC dimension and packing lemma](https://arxiv.org/abs/2510.02420) | 本文综述了高元数VC理论（VC$_n$维）的发展，包括Haussler填充引理的推广及驯顺超图正则性引理，并证明该理论恰好刻画了乘积空间上高元数PAC学习的一种局部强化。 |
| [^54] | [The Personality Illusion: Revealing Dissociation Between Self-Reports & Behavior in LLMs](https://arxiv.org/abs/2509.03730) | 本研究系统考察了大语言模型人格特质的出现、演变及其对行为的预测效度，揭示了自我报告的人格特质与实际行为之间的分离现象，表明仅凭自我报告评估LLM人格可能产生“人格错觉”。 |
| [^55] | [Beyond Backpropagation: Unraveling Neural Networks via Dynamic Extremum Mapping](https://arxiv.org/abs/2507.03885) | 该论文提出齐次极值求解器（HES），通过求解齐次线性方程组以解析方式确定网络参数，从根本上超越迭代反向传播，并揭示了神经网络泛化源于将数据动态映射到模型函数极值上的机制。 |
| [^56] | [MCMC for Bayesian estimation of Differential Privacy from Membership Inference Attacks](https://arxiv.org/abs/2504.16683) | 该论文提出了MCMC-DP-Est框架，通过融合多个成员推理攻击的证据对差分隐私进行贝叶斯估计，无需假设在最坏情况数据对上使用最强攻击，可联合估计攻击强度与算法隐私并给出隐私参数的完整后验分布。 |
| [^57] | [GPDFlow: Generative Multivariate Threshold Exceedance Modeling via Normalizing Flows](https://arxiv.org/abs/2503.11822) | GPDFlow是一种将极值理论作为归纳偏置融入标准化流的生成框架，通过参数化多元广义帕累托分布的谱分布，实现灵活的多元尾部相依性建模与显式边际尾部参数估计，并可外推至观测数据之外。 |
| [^58] | [Inference and estimation with unidentifiable latent treatment effects](https://arxiv.org/abs/2502.08776) | 该论文提出因果两组（C2G）模型及其半参数与非参数两种经验贝叶斯方法，用于在处理、潜在效应状态和效应大小相互混杂且部分不可识别的情况下，对处理效应进行推断与估计。 |
| [^59] | [Optimizing Blockchain Analysis: Tackling Temporality and Scalability with an Incremental Approach with Metropolis-Hastings Random Walks](https://arxiv.org/abs/2501.12491) | 该论文提出了一种结合Metropolis-Hastings随机游走的增量式节点表示学习方法，以应对区块链交易网络分析中时序演化与大规模可扩展性的双重挑战。 |
| [^60] | [The Bounds of Algorithmic Collusion; $Q$-learning, Gradient Learning, and the Folk Theorem](https://arxiv.org/abs/2411.12725) | 该论文证明，在一般重复博弈中，Q学习与q-复制子族等广泛类别的独立强化学习动力学所能达到的长期均衡结果集合包含无名氏定理式的收益集合，从而揭示了算法共谋出现的广泛可能性。 |
| [^61] | [Enhancing the Robustness of Deep Neural Networks by Boundary Conditional GAN](https://arxiv.org/abs/1902.11029) | 提出边界条件生成对抗网络，通过在预训练分类器决策边界附近生成带真实标签的边界样本进行数据增强，从而有效提升深度神经网络对抗各类对抗样本攻击的鲁棒性。 |
| [^62] | [Towards Understanding Adversarial Examples Systematically: Exploring Data Size, Task and Model Factors](https://arxiv.org/abs/1902.11019) | 本文从数据规模、任务和模型因素三个维度系统研究对抗样本，发现对抗泛化比标准泛化需要更多训练数据，且标准泛化与鲁棒性在小数据情形下存在权衡、在数据充足时趋于一致。 |
| [^63] | [Eliciting Risk Aversion with Inverse Reinforcement Learning via Interactive Questioning.](http://arxiv.org/abs/2308.08427) | 本文提出了一个新的方法，通过交互式问答来识别代理人的风险规避。在一期情景和无限期情景下，我们通过要求代理人展示她的最优策略来回答问题，使用随机设计的问题来识别代理人的风险规避。这个方法可以通过一个有限的候选集有效地识别出代理人的风险规避。 |

# 详细

[^1]: 基于分布随机森林的个体化预测不确定性

    Individualized predictive uncertainty via distributional random forests

    [https://arxiv.org/abs/2612.19021](https://arxiv.org/abs/2612.19021)

    提出DRF-PI方法，无需参数分布假设和额外数据分割，利用分布随机森林为任意基础模型构建并局部校准个体化预测区间，克服传统共形方法在异质性条件下的覆盖不足与区间过宽问题。

    

    可靠的预测不仅需要知道预测什么，还需要知道每个预测的可信程度。然而，在潜在异质性条件下，以边际覆盖率为目标的共形方法可能在预测最不可靠之处出现覆盖不足，在预测准确之处产生不必要的宽区间，或者两者兼而有之。预训练基础模型虽然能提供分布预测，但缺乏校准保证，且属于黑盒模型，用户无法检查、评估或调整其不确定性估计。我们提出分布随机森林预测区间（DRF-PI），这是一种无需参数化分布假设、可围绕任意基础模型构建预测区间的方法。DRF-PI通过拟合单个森林来构建并局部重新校准区间，无需额外的数据分割或模型拟合。我们的构建使用标量值森林权重来捕捉测试点与训练点之间条件残差分布的相似性。

    arXiv:2612.19021v1 Announce Type: cross  Abstract: Reliable prediction requires knowing not only what to predict but how much to trust each prediction. Yet, under latent heterogeneity, conformal methods targeting marginal coverage can undercover where predictions are least reliable, yield unnecessarily wide intervals where predictions are accurate, or both. Pretrained foundation models offer distributional predictions but lack calibration guarantees and are black boxes, preventing users from inspecting, assessing, or tuning uncertainty estimates.   We propose distributional random forest prediction intervals (DRF-PI), a method for constructing prediction intervals around any base model without parametric distributional assumptions. DRF-PI fits a single forest to construct and locally recalibrate intervals, requiring no additional data splitting or model fitting. Our construction uses scalar-valued forest weights that capture similarity in conditional residual distributions between test
    
[^2]: 拟合损失模型的基准锚定表示

    A Base-Anchored Representation of Fitted Loss Models

    [https://arxiv.org/abs/2612.18974](https://arxiv.org/abs/2612.18974)

    该论文提出将拟合损失模型与选定的基准水平结合后进行锚定函数分解，从而得到精确、唯一且无需参考组合的费率相对值，为跨模型族的精算解释与模型比较提供了统一的工具。

    

    现代损失模型通过日益多样化的拟合方法和内部表示来产生预测，但有用的精算解释需要对基准风险、个体评级效应和交互作用的一致定义。一般来说，模型自身的各项并不能提供这些定义，因为在主效应和交互作用之间的不同分配方式（即不同的编码方案）可能给出完全相同的预测。我们证明，当模型与选定的基准水平相结合时，锚定函数分解提供了一组精确且唯一的费率相对值，其中每个相对值仅取决于其自身的变量，只要任一变量处于基准水平时该相对值即为中性，并且不需要参考组合。我们提出，由此得到的相对值函数为跨模型族检查和比较拟合模型提供了共同的对象。相对值可以直接从GLM系数中读取，此时拟合模型已经满足（原文在此处截断）。

    arXiv:2612.18974v1 Announce Type: cross  Abstract: Modern loss models produce predictions through increasingly diverse fitting methods and internal representations. But a useful actuarial interpretation requires consistent definitions of baseline risk, individual rating effects, and interactions. A model's own terms do not, in general, supply these, because different allocations among main effects and interactions (i.e. different coding schemes) can give identical predictions. We show that when a model is combined with a chosen base level, the anchored functional decomposition provides an exact and unique set of rate relativities, each of which depends only on its own variables, is neutral whenever any of them is at base, and requires no reference portfolio. We suggest that the resulting relativity functions provide common objects for inspecting and comparing fitted models across model families. Relativities read directly from GLM coefficients in which the fitted model already satisfie
    
[^3]: 面向非凸黑箱优化的随机子空间下降算法

    Stochastic Subspace Descent Algorithms for Non-Convex Black-Box Optimization

    [https://arxiv.org/abs/2612.18971](https://arxiv.org/abs/2612.18971)

    提出了SSD-STORM和SSD-AdaSTORM两种随机子空间下降算法，通过在随机子空间中局部学习代理模型并结合递归方差缩减与动量更新，显著降低评估次数，高效求解梯度不可得且评估昂贵的非凸黑箱优化问题。

    

    我们考虑一类光滑的随机非凸优化问题，其目标函数是与黑箱系统输出相关的期望损失。这类问题常见于机器学习、基于仿真的设计以及参数估计中，其特点是梯度不可获取且系统评估代价高昂。局部生成式代理模型能够提供近似梯度，但在完整参数空间中学习代理模型往往需要大量评估。为解决这一问题，我们提出了两种基于代理模型的随机子空间下降算法 SSD-STORM 和 SSD-AdaSTORM，它们将随机子空间中的局部学习与递归方差缩减相结合。其中一个关键要素是围绕两个连续迭代点构建共同代理模型，从而为动量更新提供所需的耦合梯度估计。在光滑性和代理梯度假设下，我们建立了 $\tilde{\mathcal{O}}(\alpha...)$（原文此处截断）的迭代复杂度。

    arXiv:2612.18971v1 Announce Type: cross  Abstract: We consider smooth stochastic non-convex optimization problems in which the objective is the expected loss associated with the output of a black-box system. Such problems arise in machine learning, simulation-based design and parameter estimation, where gradients are unavailable and system evaluations are expensive. Local generative surrogates provide approximate gradients, but learning them in the full parameter space can require many evaluations. To address this issue, we put forth two surrogate-based stochastic subspace descent algorithms, SSD-STORM and SSD-AdaSTORM, that combine local learning in random subspaces with recursive variance reduction. A key ingredient is the construction of a common surrogate around two successive iterates, which provides the coupled gradient estimates required by the momentum update. Under smoothness and surrogate-gradient assumptions, we establish iteration complexities of $\tilde{\mathcal{O}}(\alpha
    
[^4]: 具有固定核心集的持续核岭回归中的遗忘

    Forgetting in Continual Kernel Ridge Regression with a Fixed Coreset

    [https://arxiv.org/abs/2612.18964](https://arxiv.org/abs/2612.18964)

    该论文将正交投影分析框架从过参数化线性回归扩展到核岭回归，证明朴素的持续学习者会几何收敛到所有数据的最小范数插值解从而使遗忘消失，并进一步研究了仅用m个数据点（固定核心集）表示函数的核心集学习者的遗忘行为。

    

    在持续学习中，模型在一系列任务上依次训练，目标是在适应新任务的同时保持对先前任务的良好性能。当在后续任务上训练之后，模型在先前任务上的性能出现下降时，这被称为灾难性遗忘——持续学习的核心挑战之一。近期的工作通过正交投影的视角分析了过参数化线性回归中的遗忘现象。我们将这一图景扩展到核岭回归，在这种设置下，朴素的持续学习者必须保留它遇到的每一个数据点。我们证明核学习者的每一步都是一个阻尼投影，并且当任务被循环重访时，学习者会几何收敛到所有数据的最小范数插值解，从而其遗忘消失。随后，我们研究了一个在m个数据点上表示其函数的核心集学习者。对核心集的限制改变了几何……（摘要在此处截断）

    arXiv:2612.18964v1 Announce Type: new  Abstract: In continual learning, a model is trained on a sequence of tasks with the goal of adapting to new tasks while retaining performance on previous ones. When performance on a previous task deteriorates after training on subsequent tasks, this is called catastrophic forgetting --- one of the central challenges in continual learning. Recent work has analyzed forgetting in the context of overparameterized linear regression through the lens of orthogonal projections. We extend this picture to kernel ridge regression, where a na\"ive continual learner must retain every data point it encounters. We show that each step of the kernel learner is a damped projection and that, when tasks are revisited cyclically, the learner converges geometrically to the minimum-norm interpolant of all the data, so that its forgetting vanishes. We then study a coreset learner that represents its function on $m$ data points. Restricting to the coreset changes the geom
    
[^5]: 斯坦因-布雷格曼传输：扩散、归纳矩匹配与漂移的统一理论

    Stein-Bregman Transport: A Unified Theory of Diffusion, Inductive Moment Matching and Drifting

    [https://arxiv.org/abs/2612.18959](https://arxiv.org/abs/2612.18959)

    该论文提出了斯坦因-布雷格曼传输统一框架，通过归纳视界、密度幂指数和场评估定律三个坐标将扩散模型、归纳矩匹配与漂移模型统一起来，并证明噪声注入可得到精确的 Wasserstein 梯度流，而权重坍缩定律则揭示了跨越不同设置的一致局部信噪比障碍。

    

    扩散模型、归纳矩匹配（IMM）和漂移模型分别训练需要多步、少步或单步推理的生成器。我们构建了一个具有三个坐标的斯坦因-布雷格曼传输族：归纳视界 γ、密度幂指数 α∈[0,1]（覆盖从最大均值差异（α=0）到平滑库尔贝克-莱布勒散度（α=1）的区间），以及场评估定律。前向与反向斯坦因恒等式表明，原始样本评估会将阶数为 k* 的隐藏失配折叠进一个大小为 σ^(-2⌊k*/2⌋) 的至多一次的场中，而噪声注入则对每个 α 都能产生精确的 Wasserstein 梯度流。精确的高斯情形与渐近拉普拉斯情形下的权重坍缩定律，在指数、视界、子空间和多步平均之间施加了 d^(-⌊k*/2⌋) 的固定状态局部信噪比障碍，而对齐编码器可以通过埃尔米特投影降低该阶数。

    arXiv:2612.18959v1 Announce Type: new  Abstract: Diffusion models, inductive moment matching (IMM), and drifting models train generators that take many steps, a few steps, or one step. We formulate a Stein-Bregman transport family with three coordinates: the inductive horizon $\gamma$, the density-power exponent $\alpha\in[0,1]$ spanning maximum mean discrepancy ($\alpha=0$) to smoothed Kullback-Leibler divergence ($\alpha=1$), and the field evaluation law. Forward and reverse Stein identities show that raw-sample evaluation folds an order-$k^\ast$ hidden mismatch into a degree-at-most-one field of size $\sigma^{-2\lfloor k^\ast/2\rfloor}$, whereas noise injection yields exact Wasserstein gradient flows for every $\alpha$. Exact Gaussian and asymptotic Laplacian weight-collapse laws impose a $d^{-\lfloor k^\ast/2\rfloor}$ fixed-state local-SNR barrier across exponents, horizons, subspaces, and multi-step averages, while aligned encoders can reduce this order via Hermite projection. The
    
[^6]: 有偏上下文下的最优臂识别

    Best Arm Identification with Biased Contexts

    [https://arxiv.org/abs/2612.18944](https://arxiv.org/abs/2612.18944)

    该论文研究在奖励观测因源分布与目标分布不匹配而产生选择偏差时，如何利用目标分布的已知矩信息进行主动去偏，从而实现序贯的最优臂识别。

    

    我们研究统计学习中选择偏差的主动缓解问题。即在一个集合 $\mathcal{A}$ 上对奖励函数 $R(a,X)$ 关于随机变量 $X$ 的期望进行序贯最大化，其中 $X$ 服从目标分布 $P_T$，该分布可能不同于（据推测占主导地位的）源分布 $P_S$，而奖励正是在源分布下被观测到的。由于在实践中，理想情况下应用于对序贯观测到的有偏奖励进行加权的重要性函数 $dP_T/dP_S(x)$ 是未知的，因此假设可以获取以目标分布 $P_T$ 已知矩形式存在的辅助信息，用于去偏。在批量设定下，该问题已被研究，并且在一定条件下可通过两个相继步骤求解：1) 识别一个权重函数以逼近这些矩；2) 最大化由此得到的（经验版本的）加权奖励。在主动设定下，若该问题可归结为识别……（摘要至此截断）

    arXiv:2612.18944v1 Announce Type: cross  Abstract: We study active mitigation of selection bias in statistical learning. That is sequential maximization over a set $\mathcal{A}$ of the expectation of a reward function $R(a,X)$ w.r.t. a r.v. $X$ drawn from a target distribution $P_T$ possibly different from the (supposedly dominating) source distribution $P_S$ under which rewards are observed. The importance function $dP_T/dP_S(x)$ with which the sequentially observed biased rewards should be ideally weighted being unknown in practice, auxiliary information is assumed to be available in the form of known moments of the target distribution $P_T$ for debiasing purposes. In the batch setting, this problem has already been studied and can be solved under certain conditions in two successive steps: 1) identify a weight function so as to approximate the moments 2) maximize the resulting (empirical version of the) weighted reward. In the active setting, if the problem boils down to identifying
    
[^7]: CRYSTAL：面向二元潜在特征模型的聚类几何启发谱算法

    CRYSTAL: Cluster-geometry-inspired Spectral Algorithm for Binary Latent Feature Models

    [https://arxiv.org/abs/2612.18930](https://arxiv.org/abs/2612.18930)

    该论文提出 CRYSTAL 谱算法，利用指数级潜在画像的奇异子空间嵌入所形成的平行多面体“晶体”几何结构，将二元潜在特征模型中的潜在画像恢复转化为可高效求解的问题，实现了可扩展且具理论保证的方法。

    

    二元潜在特征模型广泛出现在许多统计场景中，包括教育认知诊断、推荐系统、生态学以及重叠社区检测。每个观测单元可能同时拥有多个潜在特征，在给定 K 个二元特征的情况下，会产生多达 $2^K$ 种不同的潜在画像。这种组合结构带来了极高的计算与统计挑战，现有的基于似然或贝叶斯的方法即使在中等潜在维度下也难以应对。我们提出 CRYSTAL（聚类几何启发的谱算法），这是一种可扩展且具有理论保证的谱方法，它利用了一个有趣的几何性质：指数级数量的潜在画像的总体奇异子空间嵌入形成一个高度结构化的“晶体”形状——平行多面体（即平行四边形的高维推广）。利用这一几何结构，我们将潜在画像的恢复问题转化为识别一个小规模的……

    arXiv:2612.18930v1 Announce Type: cross  Abstract: Binary latent feature models arise in many statistical settings, including educational cognitive diagnosis, recommendation systems, ecology, and overlapping community detection. Each observational unit may simultaneously possess multiple latent features, leading to up to $2^K$ distinct latent profiles given $K$ binary features. This combinatorial structure creates prohibitive computational and statistical challenges, and existing likelihood-based or Bayesian methods struggle with even moderate latent dimensions. We propose CRYSTAL (Cluster-geometry-inspired Spectral Algorithm), a scalable and provable spectral method that exploits an interesting geometry: the population singular subspace embeddings of the exponentially many latent profiles form a highly structured "crystal" shape of a parallelotope, a higher-dimensional analogue of a parallelogram. Exploiting this geometry, we reduce the recovery of latent profiles to identifying a sma
    
[^8]: 迈向分布鲁棒的决策导向学习

    Toward Distributionally Robust Decision-Focused Learning

    [https://arxiv.org/abs/2612.18873](https://arxiv.org/abs/2612.18873)

    该论文提出了一种分布鲁棒的决策导向学习框架，利用经验Sinkhorn散度作为非一致性分数对学习到的条件分布进行共形校准以构造Wasserstein模糊集，在有限样本下提供边际覆盖率保证并实现端到端任务感知训练，从而增强下游决策对模型误差的鲁棒性。

    

    决策导向学习通常依赖于点预测或在单一学习到的分布下进行决策，这使得下游决策容易受到模型误差的影响。我们提出了一个面向决策导向学习的分布鲁棒框架，该框架学习一个条件分布，并通过共形校准在其周围构造Wasserstein模糊集。我们采用经验Sinkhorn散度作为非一致性分数，并对熵正则化和有限样本估计误差进行了修正。在可交换性和适当的集中性假设下，所得到的Wasserstein-1和平方Wasserstein-2模糊集以有限样本边际覆盖率包含真实的条件分布。在覆盖事件发生时，鲁棒目标函数给出真实条件期望任务损失的上界。我们在正则性条件下推导了穿越校准和下游优化的梯度，从而实现端到端的任务感知训练。投资组合...（摘要在此处被截断）

    arXiv:2612.18873v1 Announce Type: cross  Abstract: Decision-focused learning often relies on point predictions or decides under a single learned distribution, leaving downstream decisions vulnerable to model error. We propose a distributionally robust framework for decision-focused learning that learns a conditional distribution and conformally calibrates a Wasserstein ambiguity set around it. We use empirical Sinkhorn divergences as nonconformity scores, with corrections for entropic regularization and finite-sample estimation error. Under exchangeability and suitable concentration assumptions, the resulting Wasserstein-1 and squared Wasserstein-2 ambiguity sets contain the true conditional distribution with finite-sample marginal coverage. On the coverage event, the robust objective upper-bounds the true conditional expected task loss. We derive gradients through calibration and downstream optimization under regularity conditions, enabling end-to-end task-aware training. Portfolio al
    
[^9]: 分布偏移下的因果公平性：不变类

    Causal Fairness under Distribution Shifts: Invariance Classes

    [https://arxiv.org/abs/2612.18836](https://arxiv.org/abs/2612.18836)

    该论文提出因果不变类框架，刻画了在分布偏移下因果公平的线性预测器何时仍保持公平：当敏感属性对中介变量的平均效应被保持时可采纳性得以维持，否则以线性方式失效。

    

    机器学习中的公平性保证通常是在固定的数据生成环境中建立的。然而，模型会被部署于不同的组织、地区和时期，其数据生成机制可能发生变化。我们探讨的问题是：在源环境中因果公平的预测器在何种条件下能在分布偏移下保持公平。在标准公平模型中，我们在业务必要性考量的框架下，将无差别待遇和无差别影响的缺失形式化为敏感属性对预测的直接与间接因果效应的消失。我们证明，每个可采纳的线性预测器要么舍弃中介变量，要么消除敏感属性对中介变量的平均效应，并引入因果不变类来刻画哪些分布偏移能够保持可采纳性。前者在任何偏移下均保持可采纳，后者恰好在该平均效应被保持时保持可采纳，否则以线性方式失效。由于该平均…（摘要原文在此处截断）

    arXiv:2612.18836v1 Announce Type: new  Abstract: Fairness guarantees in machine learning are typically established in a fixed data-generating environment. Yet models are deployed across organizations, regions and time with possibly changing data-generating mechanisms. We ask when a predictor that is causally fair in a source environment remains fair under distribution shift. In the standard fairness model, we formalize the absence of disparate treatment and disparate impact, under business necessity considerations, as vanishing direct and indirect causal effects of a sensitive attribute on the prediction. We show that every admissible linear predictor either discards the mediator or removes the average effect of the sensitive attribute on it, and introduce causal invariance classes to characterize which shifts preserve admissibility. The former remain admissible under every shift, the latter exactly when this average effect is preserved, failing linearly otherwise. Since this average d
    
[^10]: 相关性滤波器在筛选有效特征时的失效

    Failure of Correlation Filters in Selecting Contributing Features

    [https://arxiv.org/abs/2612.18768](https://arxiv.org/abs/2612.18768)

    本文揭示了基于相关性阈值筛选特征的缺陷——合并数据的相关性可能与每个分区的相关性符号相反，从而误删真正有效的特征，并推导出该现象发生的理论条件，在17个真实数据集上得到验证。

    

    许多从业者在进行特征选择时，会通过与目标变量的相关性设定阈值来筛选特征。然而，有时一个特征即使在被划分成多个分区（组）后，每个分区的相关性都高于阈值，其合并后的相关性却可能无法通过阈值。这可能使我们忽略一个对估计目标变量有实际作用的特征。合并后的相关性甚至可能与每个分区的相关性符号相反。本文推导了这种现象发生时的条件，并在17个真实数据集上进行了实验：在测试的所有阈值下，有8个特征在分区合并后符号发生改变，且将分区标签加入线性模型后，测试误差降低了1.2至3.4倍。

    arXiv:2612.18768v1 Announce Type: new  Abstract: Many practitioners select features by thresholding their correlation with the target. However, a feature may sometimes not cross the threshold even when, after the data is split into partitions (groups), each partition has a correlation above the threshold. This could make us ignore a feature that plays a role in estimating the target. The pooled correlation can even take the opposite sign of every partition. This paper derives a condition for when this happens and experiments with 17 real datasets: 8 features change sign when the partitions are pooled, at every threshold tested, and adding the partition label to a linear model lowers the test error by 1.2 to 3.4 times.
    
[^11]: 基于校正器的扩散后验采样

    Corrector-Based Diffusion Posterior Sampling

    [https://arxiv.org/abs/2612.18747](https://arxiv.org/abs/2612.18747)

    提出了一种无需粒子系统的基于校正器的扩散后验采样框架，通过端点一致的退火路径和参数化不变的朗之万能量几何，克服了传统DPS方法在多峰逆问题上出现的分支平均、死区和脱离流形跳变等失效模式。

    

    我们提出了一种基于校正器的扩散先验后验采样框架，该框架无需交互式或加权粒子系统。与将即插即用的 $x_0$ 引导视为近似的后验传输不同，我们利用该替代模型构建端点一致的退火路径，并依靠稳定的朗之万校正器来实现平衡分布。关键对象是替代路径上的条件朗之万几何：校正动力学的无穷小扰动定义了一个与参数化无关的长度，其关联的能量给出了在固定路径和朗之万步长尺度下渐近能量最优的退火离散化方案。在多峰和刚性逆问题上，基于DPS分数的反向SDE和概率流ODE预测器会出现分支平均、死区和脱离流形的跳变，且这些问题在更精细的离散化下依然存在。相比之下，当分辨率不足时，我们的采样器能够优雅地退化，并且随离散化加……

    arXiv:2612.18747v1 Announce Type: cross  Abstract: We propose a corrector-based framework for posterior sampling with diffusion priors that requires no interacting or weighted particle system. Rather than treating plug-in $x_0$ guidance as an approximate posterior transport, we use the plug-in surrogate to form an endpoint-consistent annealing path and rely on stabilised Langevin correctors for equilibration. The key object is a conditional Langevin geometry on the surrogate path: infinitesimal perturbations of the corrected dynamics define a parametrisation-invariant length, whose associated energy yields the asymptotically energy-minimising annealing discretisation for a fixed path and Langevin step scale. On multimodal and stiff inverse problems, DPS-score backward-SDE and probability-flow-ODE predictors exhibit branch averaging, dead zones, and off-manifold jumps that persist under finer discretisation. In contrast, our sampler degrades gracefully when under-resolved and increasing
    
[^12]: 仅从端点观测中发现黑箱系统的隐藏动力学并重构其连续时间演化

    Discovering Hidden Dynamics and Reconstructing Continuous-time Evolution of Black-box Systems from Endpoint-only Observations

    [https://arxiv.org/abs/2612.18727](https://arxiv.org/abs/2612.18727)

    提出一种连续时间代理建模方法，仅利用黑箱系统的初始-终端状态对，通过稀疏回归识别稀疏常微分方程并联合估计方程系数与代理参数，从而重构系统未被观测的隐藏连续时间动力学。

    

    当对黑箱系统的观测仅包含在不同初始条件下、于固定时间区间内采集的初始状态与终端状态对时，仅拟合这些端点通常无法唯一确定中间的连续时间动力学。我们提出了一种利用这些状态对的连续时间代理建模方法。给定初始状态和查询时间，该代理模型可直接预测对应的系统状态。为约束未被观测到的演化过程，我们将数值积分与稀疏回归相结合，利用预设的候选函数库识别出一个稀疏常微分方程模型。在选定的方程结构固定后，我们利用端点数据和方程残差联合估计方程系数与代理模型参数。随后，我们将识别出的方程及其系数固定，并在扩展的附加无标签配点上使用方程残差（摘要至此处截断）……

    arXiv:2612.18727v1 Announce Type: cross  Abstract: When observations of a black-box system consist only of initial and terminal state pairs collected under different initial conditions over a fixed interval, fitting the endpoints generally does not uniquely determine the intervening continuous-time dynamics. We propose a continuous-time surrogate modeling method using these pairs. Given an initial state and a query time, the surrogate directly predicts the corresponding system state. To constrain the unobserved evolution, we combine numerical integration with sparse regression to identify a sparse ordinary differential equation model using a prescribed library of candidate functions. With the selected equation structure fixed, we jointly estimate the equation coefficients and surrogate parameters using endpoint data and equation residuals. We then hold the identified equations and their coefficients fixed and use equation residuals at additional unlabeled collocation points in extended
    
[^13]: 基于图的相互作用势的贝叶斯学习及其在动物行为研究中的应用

    Bayesian Learning of Graph-Based Interaction Potentials with Applications to Studying Animal Behavior

    [https://arxiv.org/abs/2612.18719](https://arxiv.org/abs/2612.18719)

    该论文将相互作用智能体系统的动力学辨识问题转化为贝叶斯逆问题，联合推断图结构与消息函数形式，提出了基于图信号处理（GSP）的新视角，并将其应用于动物行为研究。

    

    相互作用的智能体系统——例如动物种群——构成了一类在数学上很有趣的动力系统，具有复杂的涌现行为。我们考虑“辨识”问题，即需要从数据中恢复潜在的动力学。我们采用图方法来处理这一问题，将相互作用视为在图上传递的消息；此外，我们将该问题视为贝叶斯逆问题，对图结构和消息的函数形式进行联合推断。这为相互作用智能体问题带来了新的图信号处理（GSP）视角。我们探索了如何恢复文献中已有的模型，介绍了由GSP框架自然衍生出的新模型，并在合成数据集与真实世界数据集的混合数据上对这些模型进行了训练和评估。

    arXiv:2612.18719v1 Announce Type: cross  Abstract: Systems of interacting agents --- for example, populations of animals --- form a mathematically interesting class of dynamical systems with complex emergent behaviors. We consider the "identification" problem, where the underlying dynamics must be recovered from data. We take a graphical approach to this problem, viewing interactions as messages passed over a graph; furthermore, we treat this problem as a Bayesian inverse problem, where the graph structure and the functional form of the messages are jointly inferred. This results in a new graph signal processing (GSP) perspective on the interacting agents problem. We explore how to recover models present in the literature, introduce new models that arise naturally from the GSP framing, and train and evaluate these models on a mix of synthetic and real-world datasets.
    
[^14]: 从稀疏轨迹中学习具有未知空间非均匀参数的非线性动力学

    Learning Nonlinear Dynamics with Unknown Spatially Heterogeneous Parameters from Sparse Trajectories

    [https://arxiv.org/abs/2612.18711](https://arxiv.org/abs/2612.18711)

    该论文提出一种物理信息方法，通过联合估计观测间的连续状态路径和由独立神经子网络表示的共享参数场，从稀疏且不均匀分布的轨迹数据中重构非线性动力系统中随状态变化的未知空间非均匀系数。

    

    从轨迹数据中恢复非线性动力系统的状态相关系数，当轨迹稀疏且不均匀地覆盖重构域时，这一任务十分困难。在时间上更密集的采样可以更细致地解析沿这些轨迹的运动，而轨迹未曾经过的区域仍然受到数据的弱约束。本工作开发了一种物理信息方法，联合估计相邻观测之间的连续路径和一组共享的参数场，其中每个参数分量对应一个独立的神经子网络。每条路径都精确通过其观测到的端点。沿路径的控制方程残差将观测到的状态增量与共享场联系起来，使不同的轨迹段能够约束相同的系数函数。外边界上的已知参数值提供了互补的约束。在Van der Pol、Lotka-Volterra、Lorenz等系统上的实验验证了该方法的有效性。

    arXiv:2612.18711v1 Announce Type: cross  Abstract: Recovering state-dependent coefficients of a nonlinear dynamical system from trajectory data is difficult when the trajectories cover the reconstruction domain sparsely and unevenly. Denser sampling in time resolves the motion along those trajectories in greater detail, while regions they do not visit remain weakly constrained by the data. This work develops a physics-informed method that jointly estimates continuous paths between successive observations and a common set of parameter fields, with a separate neural subnetwork for each parameter component. Each path passes exactly through its observed endpoints. The residual of the governing equations along the path links the observed state increment to the shared fields, allowing different trajectory segments to constrain the same coefficient functions. Known parameter values on the outer boundary provide complementary constraints. Experiments on the Van der Pol, Lotka-Volterra, Lorenz,
    
[^15]: 合成数据中的隐私与发布规模：最优披露力

    Privacy and Release Size in Synthetic Data: Optimal Disclosure Power

    [https://arxiv.org/abs/2612.18601](https://arxiv.org/abs/2612.18601)

    该论文提出了以“最优披露力”上限为核心的新型合成数据隐私准则，并估计出满足该准则的最大安全发布规模（发布容量），表明控制发布数量可以在不牺牲数据质量的前提下实现隐私保护。

    

    现代AI生成器可以在不暴露真实记录的情况下共享敏感数据集的合成版本。然而，发布更多的合成数据会让攻击者更容易判断某条特定记录是否在训练集中。现有的防御方法（如差分隐私）通常通过在训练过程中注入更多噪声来应对，这会降低数据质量，却没有揭示一个更小、更干净的发布是否已经足够安全。我们为合成数据发布引入了一种新的隐私准则，并估计满足该准则的最大发布规模。该准则为“最优披露力”设定上限，即在固定假阳性限值下，仅凭发布内容检测成员资格的最高概率。对于带噪随机梯度下降，我们估计了“发布容量”，即在指定的替换次数下满足该上限的最大规模。在正则性和缩放条件下，该规模（视为固定）下的披露力被上限加上一个趋近于零的误差项所界定。

    arXiv:2612.18601v1 Announce Type: new  Abstract: Modern AI generators can share synthetic versions of sensitive datasets without exposing real records. Yet, publishing more synthetic data makes it easier for attackers to tell whether a specific record was in the training set. Existing defenses like differential privacy typically respond by injecting more noise during training, degrading data quality without revealing whether a smaller, cleaner release would already be safe. We introduce a new privacy criterion for synthetic data releases and estimate the largest release that satisfies it. The criterion caps optimal disclosure power, the highest probability of detecting membership from the release alone at a fixed false-positive limit. For noisy stochastic gradient descent, we estimate release capacity, the largest size meeting this cap across specified replacements. Under regularity and scaling conditions, power at that size, treated as fixed, is bounded by the cap plus a vanishing err
    
[^16]: PoSE：用于时间序列异常检测的互补预测能量与结构能量

    PoSE: Complementary Predictive and Structural Energies for Time Series Anomaly Detection

    [https://arxiv.org/abs/2612.18552](https://arxiv.org/abs/2612.18552)

    PoSE 将预测能量与多尺度窗口统计量偏差相结合，即使在预测器适应持续性异常、预测误差被削弱的情况下也能保留检测信号，从而在多个冻结预测基础模型上显著提升时间序列异常检测性能。

    

    当持续性异常进入预测器的输入上下文时，预测结果可能开始跟随该异常，从而降低用于检测异常的预测误差。我们提出了点与形状证据，这是一种源适配的检测器，它将预测能量与多尺度窗口统计量的偏差相结合。我们刻画了在有限的预测适应下预测能量能够保留多少，并识别出预测变化无法抵消的成分。在三个冻结的预测基础模型上，相对于单纯使用预测误差，PoSE 在 TSB-AD-U 上将 PR 曲面下体积从 0.29–0.30 提升至 0.38–0.39，在 EasyTSAD 上将平均精度从 0.18–0.20 提升至约 0.34。在 EasyTSAD 上，使用 Chronos-2 的 PoSE 相比无预测器的结构基线还将平均精度提高了 0.062。多变量场景下的结果好坏参半，且 PoSE 需要干净的目标历史数据用于归一化。

    arXiv:2612.18552v1 Announce Type: cross  Abstract: When a persistent anomaly enters a forecaster's input context, the forecast can begin to follow it, reducing the prediction error used to detect it. We introduce Point and Shape Evidence (PoSE), a source-fitted detector that combines predictive energy with deviations in multiscale window statistics. We characterize how much predictive energy can remain under bounded forecast adaptation and identify a component that forecast changes cannot cancel. Across three frozen forecasting foundation models, PoSE improves the precision--recall volume under the surface from 0.29--0.30 to 0.38--0.39 on TSB-AD-U and average precision from 0.18--0.20 to approximately 0.34 on EasyTSAD, relative to plain forecast error. On EasyTSAD, PoSE with Chronos-2 also improves average precision by 0.062 over a forecaster-free structural baseline. Multivariate results are mixed, and PoSE requires a clean target history for normalization.
    
[^17]: 超越最优缩放：通过几何匹配实现自适应高维次柯西采样

    Beyond Optimal Scaling: Adaptive High-dimensional Sub-Cauchy Sampling via Geometry Matching

    [https://arxiv.org/abs/2612.18524](https://arxiv.org/abs/2612.18524)

    该论文证明最优缩放理论无法唯一确定次柯西投影采样器的投影参数，进而提出“几何匹配”理论，给出两个判别准则以实现投影参数的几何自适应调参。

    

    次柯西投影采样器是一种马尔可夫链蒙特卡洛（MCMC）方法，它基于球极投影的推广，将欧几里得空间映射到超球面的球冠上。投影参数使采样器能够匹配目标分布的高维几何结构，从而适应重尾和偏斜性。然而，如何以有原则的方式调整这些参数仍然是一个关键的开放问题。我们证明仅靠最优缩放理论无法解决这一问题；它给出的最优性条件是达到最优调参的必要条件，但并不能唯一确定投影参数。因此，我们超越最优缩放，将其理论扩展为我们所称的几何匹配。这产生了两个判别准则，能够区分最优缩放理论无法区分的参数，并为自适应调参提供具体指导。基于这一理论，我们提出了两种几何自适应版本

    arXiv:2612.18524v1 Announce Type: cross  Abstract: The sub-Cauchy projection sampler is a Markov chain Monte Carlo (MCMC) method based on a generalization of stereographic projection that maps Euclidean space onto a spherical cap of a hypersphere. The projection parameters allow the sampler to match the high-dimensional geometry of the target distribution, accommodating heavy tails and skewness. How to tune these parameters in a principled way, however, remains a key open problem. We show that optimal scaling theory alone cannot resolve this problem; the optimality condition it yields is necessary for optimal tuning but does not determine the projection parameters uniquely. We therefore go beyond optimal scaling and extend its theory to what we call geometry matching. This yields two criteria that discriminate between parameters that optimal scaling cannot tell apart and give concrete guidance for adaptive tuning. Building on this theory, we propose two geometrically adaptive versions 
    
[^18]: 双线性鞍点优化中具有可变步长缩放的随机外梯度法的末次迭代中心极限定理

    Last-Iterate Central Limit Theorems for Stochastic Extragradient with Variable Stepsize Scaling in Bilinear Saddle-Point Optimization

    [https://arxiv.org/abs/2612.18494](https://arxiv.org/abs/2612.18494)

    本文首次为双线性鞍点优化中使用可变步长缩放的随机外梯度方法建立了末次迭代中心极限定理，从而在分布层面深化了对末次迭代收敛行为的理解。

    

    极小极大优化为涉及两组具有相反目标变量的变量问题提供了一般性框架。即使这些变量之间仅存在双线性相互作用，也可能产生旋转动力学。这可能阻碍标准随机算法在末次迭代意义下收敛。对于探索步和更新步采用不同步长尺度的随机外梯度方法可以解决这一问题并实现末次迭代收敛。然而，现有结果主要提供均方误差界，并未刻画末次迭代的分布。作为对末次迭代分布理解的第一步，我们聚焦于无约束双线性相互作用这一最基础的设定。在无约束的情况下，该问题更适合被表述为鞍点问题而非嵌套的极小极大问题。我们建立了针对该随机外梯度方法的末次迭代中心极限定理。

    arXiv:2612.18494v1 Announce Type: cross  Abstract: Minimax optimization provides a general framework for problems involving two groups of variables with opposing objectives. Even bilinear interaction between these variables can generate rotational dynamics. This can prevent standard stochastic algorithms from converging in the last-iterate sense. Stochastic extragradient with different stepsize scales for the exploration and update steps can address this issue and achieve last-iterate convergence. Existing results, however, mainly provide mean-squared error bounds and do not characterize the distribution of the last iterate.   As a first step toward a distributional understanding of the last iterate, we focus on the most basic setting of unconstrained bilinear interaction. In the absence of constraints, this problem is more naturally formulated as a saddle-point problem than as a nested minimax problem. We establish last-iterate central limit theorems for stochastic extragradient with 
    
[^19]: 部署偏移与平局情形下的主动偏好学习

    Active Preference Learning Under Deployment Shift and Ties

    [https://arxiv.org/abs/2612.18466](https://arxiv.org/abs/2612.18466)

    该论文针对反馈来源分布存在部署偏移且评分可能出现平局的现实场景，通过局部偏差-方差分析推导出使方差最小化的数据来源分配方案，并扩展至来源与回答对的联合选择，同时刻画了固定平局参数下Rao-Kupper模型的转变行为。

    

    在大语言模型后训练中，偏好标注成本高昂，这促使人们研究能够选取最具信息量的比较样本的主动学习方法。许多此类方法都假设存在一个单一且设定良好的二元偏好模型。然而在实践中，反馈来源（如任务领域或评分者群体）之间可能存在分歧，其在数据收集阶段与部署阶段的占比可能不同，且评分者可能会报告“平局”。当单个奖励模型无法表示所有来源的偏好时，改变标注数据的来源就会改变学习到的奖励模型，即使数据量无限也是如此。我们利用局部偏差-方差分析将这种持续性效应与估计误差区分开来。我们在使用精确重要性权重以保持部署目标的设计中，推导出使方差最小化的来源分配方案，并将该方法扩展到联合选择来源与回答对的情形。对于平局反馈，我们刻画了固定平局参数下Rao-Kupper模型中的一个转变：当平局出现……（摘要在此处被截断）

    arXiv:2612.18466v1 Announce Type: cross  Abstract: Preference labels are expensive in LLM post-training, motivating active methods that select the most informative comparisons. Many such methods assume a single, well-specified binary preference model. In practice, feedback sources, such as task domains or rater groups, may disagree, their proportions may differ between collection and deployment, and raters may report ties. When one reward model cannot represent all source preferences, changing where labels come from can change the learned reward model, even with unlimited data. We use a local bias-variance analysis to separate this persistent effect from estimation error. We derive the variance-minimizing source allocation among designs that use exact importance weights to preserve the deployment objective, and extend the approach to jointly select sources and response pairs. For tied feedback, we characterize a transition in the Rao-Kupper model with a fixed tie parameter: when ties a
    
[^20]: 核散布扩散采样

    Kernel Dispersing Diffusion Sampling

    [https://arxiv.org/abs/2612.18414](https://arxiv.org/abs/2612.18414)

    该论文提出 KDDS 方法，通过时间相关的 Wasserstein 梯度流将基于粒子的密度近似融入扩散采样，利用核化的分散粒子提升有限采样预算下对目标分布各模式的覆盖能力。

    

    深度生成模型在样本生成方面取得了显著成功。尤其是扩散模型，它通过去噪分数匹配学习每个噪声水平下受扰动数据分布的 Stein 分数，并利用学到的分数生成高质量样本。尽管扩散模型以生成多样化样本的能力著称，但在有限的采样预算下，独立采样可能无法完整覆盖目标分布的各个模式。这一局限促使研究者采用基于粒子的密度估计方法，即用一组在核化概率流近似下演化的分散粒子来逼近目标密度。我们提出了核散布扩散采样，通过时间相关的 Wasserstein 梯度流形式，将基于粒子的密度近似融入扩散采样之中，并在再生核希尔伯特空间中近似概率流方向……（原文摘要在此处截断）

    arXiv:2612.18414v1 Announce Type: cross  Abstract: Deep generative models have achieved significant success in sample generation. In particular, diffusion models learn the Stein score of the perturbed data distribution at each noise level through denoising score matching and use the learned scores to generate high-quality samples. While diffusion models are known for their ability to generate diverse samples, independent sampling may yield incomplete coverage of the target modes under a limited sampling budget. This limitation motivates the use of particle-based density estimation, which aims to approximate the target density with a finite set of dispersed particles that evolve under a kernelized approximation of a probability flow. We propose Kernel Dispersing Diffusion Sampling (KDDS), which integrates particle-based density approximation into diffusion sampling through a time-dependent Wasserstein gradient flow formulation. By approximating the probability flow direction in a reprod
    
[^21]: 基于域适应与不确定性感知的结构损伤定位与严重程度评估

    Domain Adaptation and Uncertainty-Aware Damage Localization and Severity Estimation of Structures

    [https://arxiv.org/abs/2612.18381](https://arxiv.org/abs/2612.18381)

    本文提出部分域分离网络，通过仅对齐健康样本的多核最大均值差异方法，将有限元仿真数据的知识迁移到仅有基准测量数据的真实结构上，实现损伤的检测、定位与严重程度评估及不确定性量化。

    

    结构健康监测面临标记损伤数据有限的难题，因为真实结构通常只能提供基准（健康）状态下的测量数据。有限元（FE）模型可以生成带标记的损伤数据，但建模误差以及环境与运营条件的变化会在数值模型与真实结构之间造成分布不匹配。传统域适应方法可能会不加区分地对齐源域与目标域的特征，从而损害对损伤敏感的表征。本文提出了一种部分域分离网络，用于损伤检测、定位和严重程度评估。该方法将知识从带标记的有限元源域迁移到训练阶段仅包含基准样本的目标域。该网络学习共享表征与域特定表征，并使用多核最大均值差异仅对健康的源域与目标域样本进行对齐。共享表征被用于损伤定位和严重程度评估。

    arXiv:2612.18381v1 Announce Type: cross  Abstract: Structural health monitoring suffers from limited labeled damage data because real structures typically provide only baseline (healthy) measurements. Finite element (FE) models can generate labeled damage data, but modeling errors and environmental and operational variations create a distribution mismatch between numerical and real structures. Conventional domain adaptation may indiscriminately align source and target features, degrading damage-sensitive representations. This paper proposes a Partial Domain Separation Network for damage detection, localization, and severity estimation. It transfers knowledge from a labeled FE source domain to a target domain containing only baseline samples during training. The network learns shared and domain-specific representations and aligns only healthy source and target samples using multiple-kernel maximum mean discrepancy. Shared representations are used for damage localization and severity est
    
[^22]: 未测量混杂下随机干预的直接效应与间接效应

    Direct and Indirect Effects of Stochastic Interventions under Unmeasured Confounding

    [https://arxiv.org/abs/2612.18353](https://arxiv.org/abs/2612.18353)

    该论文提出了近端识别框架，在存在未测量混杂的情况下，通过观测到的混杂代理变量识别依赖自然处理与基线协变量的随机干预策略的总体、直接和间接效应，并给出结局回归、加权及双重稳健的识别表示。

    

    随机干预为评估连续处理分配的变化提供了一个灵活的框架，但未测量的混杂使得识别其总效应、直接效应和间接效应变得复杂。我们开发了近端框架，用于在可能依赖于自然处理和基线协变量的随机处理策略下，对总体干预效应及其中介分解进行识别。该策略类别包括确定性的修正处理策略、随机化的修正方式，以及针对剂量-反应曲线在预定区间上平均值的均匀剂量分配。我们的框架通过观测到的混杂代理变量，来处理处理-结局、处理-中介变量以及中介变量-结局关系中存在的未测量混杂。在适当的识别假设下，我们在桥存在性条件下建立了结局回归、加权和双重稳健的识别表示。

    arXiv:2612.18353v1 Announce Type: cross  Abstract: Stochastic interventions offer a flexible framework for evaluating changes in continuous treatment assignment, but unmeasured confounding complicates identifying their total, direct, and indirect effects. We develop proximal frameworks for population intervention effects and their mediation decompositions under stochastic treatment policies that may depend on the natural treatment and baseline covariates. This policy class includes deterministic modified treatment policies, randomized modifications, and uniform dose assignment targeting the average of the dose-response curve over a prespecified interval. Our frameworks accommodate unmeasured confounding of the treatment-outcome, treatment-mediator, and mediator-outcome relationships through observed confounding proxies. Under suitable identifying assumptions, we establish outcome regression, weighting, and doubly robust identification representations under bridge-existence conditions, 
    
[^23]: 基于贝尔曼封闭统计量的分布式强化学习

    Distributional Reinforcement Learning via Bellman-Closed Statistics

    [https://arxiv.org/abs/2612.18265](https://arxiv.org/abs/2612.18265)

    该论文提出基于贝尔曼封闭矩的分布式强化学习框架，无需中间投影步骤即可传播回报分布近似，将W₁误差界相比现有方法改进了1/(1-γ)倍，并证明结合最大熵重构后仅需少量矩即可恢复精确的回报分布。

    

    我们提出了一种基于贝尔曼封闭矩的分布式强化学习（DistRL）框架，该框架无需任何中间投影步骤即可传播回报分布的近似。对于策略评估和规划，任何与该方法计算得到的矩相匹配的分布都满足一个Wasserstein-1（W₁）误差界，相比现有DistRL方法该误差界改进了1/(1-γ)倍。我们进一步证明，通过最大熵重构，少量矩就足以恢复精确的回报分布，并在Kullback-Leibler散度上提供保证。对于可以访问模拟器的分布式策略评估，我们通过控制估计切比雪夫矩与真实切比雪夫矩之间的加权差异，推导出了极小极大有限样本W₁保证。最后，我们将矩表示与最大熵重构相结合，提出了一种新的深度强化学习算法。在六个DeepMind Control环境上的实验（摘要截断）……

    arXiv:2612.18265v1 Announce Type: cross  Abstract: We present a distributional reinforcement learning (DistRL) framework based on Bellman-closed moments, which propagates return distribution approximations without any intermediate projection step. For policy evaluation and planning, any distribution matching the moments computed by this approach satisfies a Wasserstein-1 ($W\_1$) error bound that improves by a factor $1/(1-\gamma)$ over existing DistRL methods. We further show that, with Maximum-Entropy reconstruction, a small number of moments already suffices to recover accurate return distributions, with guarantees in Kullback--Leibler divergence. For distributional policy evaluation with access to a simulator, we derive a minimax finite-sample $W\_1$ guarantee by controlling a weighted discrepancy between estimated and true Chebyshev moments. Finally, we combine the moment representation and Maximum-Entropy reconstruction in a new deep RL algorithm. Experiments on six DeepMind Cont
    
[^24]: 基于双层连续松弛的预算约束剪枝

    Budget-Constrained Pruning through a Bilevel Continuous Relaxation

    [https://arxiv.org/abs/2612.18138](https://arxiv.org/abs/2612.18138)

    该论文提出用双层连续松弛方法将FLOP预算约束下的结构化剪枝组合问题转化为预算多面体上的连续优化问题，并证明随着耦合参数增大，连续下界趋于紧致且最优解收敛到对应离散剪枝方案的多面体顶点。

    

    结构化剪枝通过移除整个结构（如神经元、卷积滤波器、通道或注意力头）来降低神经网络的推理成本。在FLOP预算约束下选择移除哪些结构是一个组合问题：符合预算的子网络数量随网络规模呈指数级增长。我们研究了该问题的双层连续松弛形式。每个结构带有一个位于[0,1]区间内的分数，分数在预算多面体（即可行二值掩码的凸包）上取值。一个单一参数将分数与权重耦合起来：当某结构的分数为1时，该参数使其保持不变；当分数趋近于0时，该参数将其权重驱动至零。对权重进行最小化后，会在多面体上留下一个连续目标函数，该函数在参数的每个取值下都是组合问题的下界。随着耦合的增强，该下界变得紧致，极小值点集中于顶点上，因此其极限……

    arXiv:2612.18138v1 Announce Type: cross  Abstract: Structured pruning cuts the inference cost of a neural network by removing entire structures, such as neurons, convolutional filters, channels or attention heads. Choosing which structures to remove under a FLOP budget is a combinatorial problem: the number of subnetworks that fit the budget grows exponentially with network size. We study a bilevel continuous relaxation of this problem. Each structure carries a score in $[0,1]$, and the scores range over the budget polytope, the convex hull of the feasible binary masks. A single parameter couples the scores to the weights: it leaves a structure untouched when its score is one, and drives its weights to zero as the score approaches zero. Minimizing over the weights leaves a continuous objective on the polytope that lower-bounds the combinatorial problem at every value of the parameter. As the coupling grows the bound becomes tight and the minimizers concentrate on vertices, so the limit
    
[^25]: 轨迹层面的物理信息引导不确定性量化

    Trajectory-Level Physics-Informed Uncertainty Quantification

    [https://arxiv.org/abs/2612.18045](https://arxiv.org/abs/2612.18045)

    该论文提出了一种轨迹层面的物理信息不确定性量化方法，通过利用物理残差学习误差尺度并校准预测阈值，在轨迹可交换性假设下对新轨迹实现了有限样本的误覆盖率控制。

    

    神经算子能够为新的物理输入预测解场，但其本身并不能量化预测的不确定性。我们考虑这样的场景：每个输入在有限个、随输入而变化的查询位置上进行观测，且各位置的响应之间可能存在相关性。我们的目标是构建预测区间，以控制新轨迹在所有查询位置上的期望轨迹级平均误覆盖率。我们利用查询位置和物理残差从训练轨迹中学习一个正的误差尺度，并通过校准共享阈值或依赖输入的阈值来构造预测区间。物理信息残差提供了位置之外的输入特定信息，有助于刻画局部覆盖率的变化。在轨迹可交换性假设下，我们针对共享阈值建立了期望轨迹级误覆盖率的有限样本控制，并针对依赖输入的阈值建立了加权风险界。

    arXiv:2612.18045v1 Announce Type: cross  Abstract: Neural operators predict solution fields for new physical inputs but do not by themselves quantify predictive uncertainty. We consider settings in which each input is observed at a finite, input-dependent set of queried locations, with possibly dependent responses. Our goal is to construct prediction intervals that control the expected trajectory-level average miscoverage rate over the queried locations of a new trajectory. We learn a positive error scale from training trajectories using queried locations and physics residuals, and calibrate either a shared or input-dependent threshold to formulate the prediction intervals. The physics-informed residuals provide input-specific information beyond location and help capture local coverage variation. Under trajectory exchangeability, we establish finite-sample control of expected trajectory-level miscoverage for a shared threshold and weighted risk bounds for input-dependent thresholds. We
    
[^26]: 面向异构协变量迁移学习的基于锚点的因子对齐方法

    Anchor-Based Factor Alignment for Transfer Learning with Heterogeneous Covariates

    [https://arxiv.org/abs/2612.17949](https://arxiv.org/abs/2612.17949)

    该论文提出AFA-TL方法，利用载荷近似共享的锚点特征对齐多源异构数据集中主成分分析估计的因子，并结合深度ReLU网络学习共享非线性表示，从而在目标标签稀缺时实现有效的迁移学习。

    

    我们研究了多源因子模型下的迁移学习问题，其中高维协变量在不同数据集之间的维度和含义都可能存在差异。尽管潜在因子可能共享一个共同的坐标系，但它们分别估计得到的因子通常并不共享，这可能阻碍共享非线性表示的学习。我们提出了用于迁移学习的基于锚点的因子对齐方法。利用载荷在各数据集间近似共享的锚点特征，我们对主成分分析估计得到的因子进行对齐，同时纠正稀疏的载荷偏差。随后，我们使用深度ReLU网络从对齐后的源因子中学习共享的非线性表示，并将其与对齐后的目标因子相结合，以在目标标签稀缺的情况下预测响应变量。我们建立了相对于一个共同可逆变换的对齐误差的一致界

    arXiv:2612.17949v1 Announce Type: cross  Abstract: We study transfer learning under multi-source factor models in which high-dimensional covariates may differ in both dimension and meaning across datasets. Although the underlying factors may share a common coordinate system, their separately estimated counterparts generally do not, which can hinder the learning of a shared nonlinear representation. We propose \textbf{A}nchor-based \textbf{F}actor \textbf{A}lignment for \textbf{T}ransfer \textbf{L}earning (AFA-TL). Using anchor features whose loadings are approximately shared across datasets, we align factors estimated by principal component analysis while correcting sparse loading deviations. We then use deep ReLU networks to learn a shared nonlinear representation from the aligned source factors and combine it with the aligned target factors to predict responses when target labels are scarce. We establish uniform bounds on alignment error relative to a common invertible transformation
    
[^27]: 行归一化何时能帮助谱梯度下降？——一个统计学视角

    When Does Row Normalization Help Spectral Gradient Descent? A Statistical Perspective

    [https://arxiv.org/abs/2612.17944](https://arxiv.org/abs/2612.17944)

    本文在含各向异性噪声与标签损坏的矩阵输入二分类模型中，刻画了梯度下降与谱梯度下降（含或不含行归一化）四种算法的隐式偏差，通过有效信噪比给出了良性过拟合与灾难性过拟合的充分条件，并揭示了行归一化何时能改善泛化性能。

    

    谱梯度下降（SpecGD）是Muon优化器的一种理想化版本，它能够促进谱平衡的参数更新。然而，其更新矩阵的行范数可能仍然高度不均，导致少数神经元主导整个更新过程。这促使研究者在极分解之后加入行归一化操作，但其统计后果尚不清楚。我们在一个包含矩阵值输入、各向异性噪声和标签损坏的二分类模型中，研究了行归一化对谱梯度下降的影响。通过对比梯度下降与谱梯度下降（分别带行归一化与不带行归一化），我们刻画了这四种算法的隐式偏差，并推导出有效信噪比，由此给出了良性过拟合与灾难性过拟合的充分条件。我们的结果表明，当信号与低方差列对齐时，谱归一化可以改善泛化性能，而行归一化则可能在某些情况下是有益的。

    arXiv:2612.17944v1 Announce Type: cross  Abstract: Spectral gradient descent (SpecGD), an idealized version of the Muon optimizer, promotes spectrally balanced updates. However, their row norms can remain highly unequal, allowing a few neurons to dominate the update. This has motivated the addition of row normalization after polar decomposition, whose statistical consequences remain poorly understood. We investigate the effect of row normalization on SpecGD in a binary classification model with matrix-valued inputs, anisotropic noise, and corrupted labels. Comparing gradient descent and spectral gradient descent, with and without row normalization, we characterize the implicit biases of all four algorithms and derive effective signal-to-noise ratios that yield sufficient conditions for benign and catastrophic overfitting. Our results show that spectral normalization can improve generalization when the signal aligns with low-variance columns, whereas row normalization can be beneficial 
    
[^28]: SPIFFY-MCMC：基于保真度层与速度分区的马尔可夫链蒙特卡洛快速推断方法

    SPIFFY-MCMC: Speed-Partitioned InFerence with Fidelity laYers for MCMC

    [https://arxiv.org/abs/2612.17898](https://arxiv.org/abs/2612.17898)

    SPIFFY-MCMC将多保真度近似与快-慢参数分区相结合，同时利用两种资源优势加速MCMC推断，在高斯过程回归、宇宙学和地震学任务中均优于单一方法。

    

    马尔可夫链蒙特卡洛（MCMC）方法被广泛用于在直接解析求解不可行时从复杂概率分布中抽取样本。多保真度MCMC方法通过利用廉价的低保真度近似更快地探索样本空间，从而加速推断。快-慢方法则通过将变量划分为慢集合和快集合来加速推断，利用了快参数更新计算成本更低这一特性。我们将保真度层级和快-慢参数同时视为可利用的资源，提出了SPIFFY-MCMC，从而兼得两者之长：它既继承了多保真度近似带来的混合增益，又利用了无需正向模型的冗余参数所具有的低边际成本。实验结果表明，在高斯过程回归以及宇宙学和地震学这两个不同的科学领域中，SPIFFY-MCMC均优于上述两种方法。

    arXiv:2612.17898v1 Announce Type: new  Abstract: Markov chain Monte Carlo (MCMC) methods are widely used to draw samples from complex probability distributions when direct analytical solutions are infeasible. Multi-fidelity MCMC methods accelerate inference by exploiting cheap, low fidelity approximations to more quickly explore the sample space. Fast-slow methods accelerate inference by partitioning variables into slow and fast sets, exploiting the fact that updates to the fast parameters are computationally faster. Treating both fidelity levels and fast-slow parameters as exploitable resources, we introduce SPIFFY-MCMC, which gets the best of both worlds: It inherits the mixing gains of multi-fidelity approximation while also exploiting the low marginal cost of forward-model-free nuisance parameters. Experimental results show that SPIFFY-MCMC outperforms both of these approaches across Gaussian process regression and two different scientific domains: cosmology and seismology. We also
    
[^29]: 临床前药物发现中的深度学习与因果推断：从预测到因果证据

    Deep Learning and Causal Inference in Preclinical Drug Discovery: From Prediction to Causal Evidence

    [https://arxiv.org/abs/2612.17861](https://arxiv.org/abs/2612.17861)

    本综述将因果推断概念引入临床前药物发现中的深度学习应用，提出“估计量优先”框架，强调预测性能不等于因果证据，为从预测走向因果证据提供了系统的方法论指导。

    

    引言：深度学习在临床前研究中的应用日益增多，然而预测表型、预测扰动响应、估计干预效应以及识别生物机制是各不相同的科学任务。涵盖领域：本批判性叙述性综述介绍了因果推断的概念，并考察了深度学习、因果表征、单细胞扰动实验、剂量-反应建模以及生物知识图谱。通过对八项研究的说明性目的性评估以及方法学基准，本文提出了一种“估计量优先”框架，将科学问题、实验设计、识别假设、模型比较与验证联系起来。该证据样本并非系统性文献检索，也不是经过验证的评分工具。专家意见：深度学习可以支持跨生物背景的非线性建模与预测，但预测性能并不能确立因果证据（原文摘要至此截断）。

    arXiv:2612.17861v1 Announce Type: cross  Abstract: Introduction: Deep learning is increasingly used in preclinical research, yet predicting a phenotype, forecasting a perturbation response, estimating an intervention effect, and identifying a biological mechanism are distinct scientific tasks.   Areas covered: This critical narrative review introduces causal inference concepts and examines deep learning, causal representations, single-cell perturbation experiments, dose-response modeling, and biological knowledge graphs. An illustrative purposive assessment of eight studies and methodological benchmarks informs an estimand-first framework linking scientific questions, experimental design, identification assumptions, model comparisons, and validation. The evidence sample is not a systematic literature search or a validated scoring instrument.   Expert opinion: Deep learning can support nonlinear modeling and prediction across biological contexts, but predictive performance does not esta
    
[^30]: 基于超压缩性的Wasserstein变分格式的对偶收敛性分析

    Dual Convergence Analysis of Wasserstein Variational Schemes via Hypercontractivity

    [https://arxiv.org/abs/2612.17706](https://arxiv.org/abs/2612.17706)

    该论文利用时变参考测度的一般超压缩性结果，为JKO格式和近端采样器这两种Wasserstein变分格式建立了对偶表述，并从对偶角度独立推导出相对熵收缩速率，无需依赖原始（primal）分析。

    

    我们为Wasserstein空间上的两种变分格式建立了对偶表述和收敛性分析：相对熵的Jordan-Kinderlehrer-Otto（JKO）格式和近端采样器（proximal sampler）。对于JKO格式，我们推导了一个涉及Hopf-Lax半群的对偶最大化问题，并用Kantorovich势刻画其最优解。对于近端采样器，我们首先建立了其作为交替反向Kullback-Leibler投影的变分解释，然后推导了基于交替对数条件期望的相应对偶格式。我们的对偶收敛性分析依赖于一个关于时变参考测度的一般超压缩性结果，并将其具体应用于Hopf-Lax半群以及前向和后向热半群。在对数Sobolev不等式条件下，我们直接从对偶表述中恢复出已知的相对熵收缩速率，而不依赖于其原始分析。

    arXiv:2612.17706v1 Announce Type: cross  Abstract: We develop dual formulations and convergence analyses for two variational schemes on Wasserstein space: the Jordan-Kinderlehrer-Otto (JKO) scheme for relative entropy and the proximal sampler. For the JKO scheme, we derive a dual maximization problem involving the Hopf-Lax semigroup and characterize its optimizer in terms of Kantorovich potentials. For the proximal sampler, we first establish a variational interpretation as alternating reverse Kullback-Leibler projections and then derive a corresponding dual scheme based on alternating log-conditional expectations. Our dual convergence analyses rely on a general hypercontractivity result for time-dependent reference measures, which we specialize to the Hopf-Lax and forward and backward heat semigroups. Under a logarithmic Sobolev inequality, we recover the known relative entropy contraction rates directly from the dual formulations, independently of their primal analyses.
    
[^31]: 局部胜过全局：在高维多保真贝叶斯优化中利用低保真结构

    Local Beats Global: Exploiting Low-Fidelity Structure in High-Dimensional Multi-Fidelity Bayesian Optimisation

    [https://arxiv.org/abs/2612.17688](https://arxiv.org/abs/2612.17688)

    该论文发现在高维稀疏预算下低保真评估的价值在于为局部优化提供可靠搜索方向而非改进全局代理模型，并据此提出SA-MFBO方法，通过自适应低保真方向搜索与目标保真贝叶斯优化相结合，解决了经典多保真方法在高维场景下失效的问题。

    

    多保真贝叶斯优化（MFBO）通过利用廉价的低保真评估来降低昂贵的黑盒优化成本。现有方法主要将这些评估用于改进全局代理精化模型，然而在高维空间和稀疏评估预算下，这一策略往往失效，导致经典MFBO方法的表现甚至不如其单保真对应方法。这引发了一个根本性问题：在稀疏的高维预算下，低保真评估的价值究竟在哪里？我们假设其价值在于通过可靠的搜索方向引导局部优化结构，而非改进全局代理精化模型。为验证这一假设，我们提出了结构感知多保真贝叶斯优化（SA-MFBO），该方法将自适应低保真方向搜索与目标保真贝叶斯优化相结合。我们的分析……

    arXiv:2612.17688v1 Announce Type: new  Abstract: Multi-fidelity Bayesian optimisation (MFBO) reduces the cost of expensive black-box optimisation by exploiting inexpensive lower-fidelity evaluations. Existing methods primarily use these evaluations to improve global surrogate refinement models, yet under sparse evaluation budgets in high-dimensional spaces, this strategy often becomes ineffective, causing canonical MFBO methods to underperform their single-fidelity counterparts. This raises a fundamental question: where does the value of lower-fidelity evaluations lie under sparse high-dimensional budgets? We hypothesise that their value lies in guiding local optimisation structure through reliable search directions rather than in improving global surrogate refinement models. To test this hypothesis, we propose Structure-Aware Multi-Fidelity Bayesian Optimisation (SA-MFBO), which integrates adaptive low-fidelity directional search with target-fidelity Bayesian optimisation. Our analysi
    
[^32]: 分布漂移下的总体梯度均衡

    Population Gradient Equilibrium under Distribution Drift

    [https://arxiv.org/abs/2612.17612](https://arxiv.org/abs/2612.17612)

    该论文研究在分布漂移情形下如何在部署时实现总体梯度均衡，提出 GD 检查点采样与滚动批优化两种方法，并给出将期望部署梯度精确分解为端点项和失配项的有限时间恒等式。

    

    梯度均衡是指沿着一个在线序列的平均损失梯度收敛于零，从而给出关于偏差和校准的可解释性保证。然而，过去观测值上的平衡并不一定意味着在下一时间步能做出准确预测。分布漂移可能使预测器在部署时产生系统性偏差或校准失准。我们研究了实现部署时总体梯度均衡的两条途径。一条途径是从恒定步长的在线梯度下降（GD）轨迹中抽取一次迭代，我们称之为 GD 检查点采样。另一种是滚动批优化，即在最近一段观测窗口上拟合模型。我们在下一个观测值（它可能依赖于训练历史）上评估这两种方法。对于检查点采样，一个精确的有限时间恒等式将期望部署梯度分解为一个端点项——衡量在线迭代的净移动量——以及一个失配项……

    arXiv:2612.17612v1 Announce Type: cross  Abstract: Gradient equilibrium means that the average loss gradient along an online sequence converges to zero, yielding interpretable guarantees on bias and calibration. However, balance over past observations need not translate into accurate predictions at the next time step. Distribution drift can leave a predictor systematically biased or miscalibrated when it is deployed. We study two routes to deployment-time population gradient equilibrium. One route draws an iterate from a trajectory of constant-step online gradient descent (GD), a procedure we call GD checkpoint sampling. The other, rolling batch optimization, fits a model on a recent window of observations. We evaluate both methods on the next observation, which may depend on the training history. For checkpoint sampling, an exact finite-time identity separates the expected deployment gradient into an endpoint term, measuring net movement of the online iterates, and a mismatch term, co
    
[^33]: 证据携带假设检验：由人工智能认证的统计推断

    Proof-carrying hypothesis testing: certified statistical inference by AI

    [https://arxiv.org/abs/2612.17446](https://arxiv.org/abs/2612.17446)

    本文提出“证据携带假设检验”协议：在科学家保密数据的条件下，AI 生成针对特定原假设的检验方法并附上形式化有效性证明，从而实现对 AI 统计推断的可认证，并直面 Bahadur–Savage 定理与 Lindley 悖论等相关统计悖论。

    

    形式化技术（如 Lean）的进步使得高级数学证明能够由计算机进行机械化验证。这项技术不仅能为现有的、由人类完成的数学证明提供更强的保障，其一项应用便是验证由 AI 生成的数学证明。在本文中，我们考虑与之对应的、由 AI 进行统计推断认证的问题。我们聚焦于线性模型下对某个参数（或回归对比）的检验。我们提出了一种统计协议——证据携带假设检验，其中 AI 针对科学家设定的特定原假设、设计矩阵和假设类，生成一个检验方法并附有形式化的有效性证明，而科学家则掌握并保留数据。该协议设计的一个重要方面，是直面与这一假设检验问题相关的主要张力与统计悖论，即 Bahadur–Savage 定理、Lindley 悖论，以及 n（原文摘要在此处截断）

    arXiv:2612.17446v1 Announce Type: new  Abstract: Progress in formalisation technology, such as Lean, has allowed advanced mathematical proofs to be confirmed mechanically by computers. As well as providing greater assurance around existing, human, mathematical proofs, an application of this technology is to validate mathematical proofs by AI. In this paper, we consider the corresponding problem of certifying statistical inference by AI. We focus on testing a parameter (or regression contrast) under the linear model. We propose a statistical protocol, proof-carrying hypothesis testing, in which an AI produces a test with a formal proof of validity against the specific null hypothesis, design matrix, and assumption class set by the scientist, who withholds the data. An important aspect of the design of the protocol is to confront major tensions and statistical paradoxes which are pertinent to this hypothesis testing problem, namely the Bahadur-Savage theorem, Lindley's paradox, and the n
    
[^34]: 建模儿科急诊科中检测与重新分类分诊不足患者的系统性影响

    Modelling Systemic Effects of Detecting and Reclassifying Under-Triaged Patients in a Pediatric Emergency Department

    [https://arxiv.org/abs/2612.17400](https://arxiv.org/abs/2612.17400)

    该研究利用梯度提升树模型预测儿科急诊科中最初被分诊为非紧急患者的危及生命恶化风险，并创新性地提出离散事件建模框架来模拟重新分类患者对急诊科整体医疗资源竞争与救治延误的系统性权衡影响。

    

    急诊科（ED）的分诊方法并不完美，可能将危重患者错误地分类为“非紧急”。基于机器学习的分诊不足患者识别可以防止延误挽救生命的救治。本研究分析了一家大型城市儿科急诊科四年内超过20万次就诊的队列数据。我们使用梯度提升树方法来预测最初被分诊为非紧急的患者出现危及生命恶化的情况（AUROC 0.80 [95% CI 0.78-0.81]）。这样的模型可以在真实的急诊科中用于将被标记的非紧急患者重新分类为紧急。然而在实际部署中，这种重新分类是有代价的：如果过多患者被升级分诊，将会增加对临床医生有限注意力的竞争，并可能导致整体救治延误的风险。为了评估这些权衡，我们提出了一个新颖的离散事件建模框架，用于模拟该模型在分诊环节对两年回顾性数据的前瞻性部署。

    arXiv:2612.17400v1 Announce Type: cross  Abstract: Emergency department [ED] triage methods are imperfect and may mistakenly classify critically ill patients as `non-urgent'. ML-driven identification of under-triaged patients may prevent delays in life-saving care. Here we analyze a cohort of more than 200k visits to a large urban pediatric emergency department over four years. We use gradient-boosted tree methods to predict life-threatening deterioration in patients initially triaged as non-urgent (AUROC 0.80 [95% CI 0.78-0.81]). Such a model could be used in real-world EDs to reclassify flagged non-urgent patients as urgent. In deployment, however, this reclassification comes at a cost: if too many patients are up-triaged, this will increase competition for finite clinician attention and risk overall delays in care. To assess these tradeoffs, we present a novel discrete event modelling framework to simulate prospective deployment of our model at triage across two years of retrospecti
    
[^35]: 可辨识性下的信息—探索对偶性：紧致遗憾常数、探测方差上限与混杂的对齐代价

    Information-Exploration Duality Under Identification: Sharp Regret Constants, Probe-Variance Caps, and the Alignment Price of Confounding

    [https://arxiv.org/abs/2612.11287](https://arxiv.org/abs/2612.11287)

    该论文揭示了混杂环境下因果效应辨识中“信息获取即控制误差”的对偶关系，推导出 √T 局部极小极大遗憾的紧致常数并证明单次固定幅度探测后坚定执行即可达到最优，同时给出每轮探测方差上限下逐时间跨度精确贝叶斯最优的探测策略，其核心论证经 Rocq 机器验证。

    

    当可预测的动作与过去混杂在一起时，一个在学习未知因果效应的同时又依据该效应采取行动的控制器，只能通过注入随机探测信号来识别该效应，因此每一次探测本身就构成一个控制误差。在一个具有二次代价的标量重复决策模型中，我们推导了在所有自适应策略下 √T 局部极小极大遗憾的紧致常数，并证明单次固定幅度的探测加上随后的坚定执行即可达到该常数。在每轮探测方差受限的约束下，在高斯仿射模型中，“尽早以上限幅度探测然后停止”的策略在任意时间跨度上都是精确的贝叶斯最优；其核心排序论证已在 Rocq 中通过机器验证，并且常数上限只会给贝叶斯遗憾增加一个对数项。1/√t 的方差递减策略会带来渐近因子 √2 的损失，高斯扰动的表现劣于固定幅度探测，而在多维情形下，混杂的代价取决于……（原文摘要在此处截断）

    arXiv:2612.11287v1 Announce Type: cross  Abstract: When predictable actions are confounded with the past, a controller that learns an unknown causal effect while acting on it can identify the effect only through injected random probes, so every probe is itself a control error. In a scalar repeated-decision model with quadratic cost, we derive the sharp constant in the $\sqrt{T}$ local-minimax regret over all adaptive policies and show that a single fixed-magnitude probe followed by commitment attains it. Under per-round caps on the probe variance, probing at the cap as early as possible and then stopping is exactly Bayes optimal at every horizon in the affine Gaussian model; its core ordering argument is machine-checked in Rocq, and a constant cap adds only a logarithmic term to the Bayes regret. A $1/\sqrt{t}$ variance taper costs an asymptotic factor $\sqrt{2}$, Gaussian dither does worse than a fixed-magnitude probe, and in several dimensions the price of confounding depends on how 
    
[^36]: 有限协方差下未知尺度的精确均值估计

    Unknown-scale sharp mean estimation under finite covariance

    [https://arxiv.org/abs/2612.09049](https://arxiv.org/abs/2612.09049)

    该论文提出了在协方差有限且尺度未知情形下的均值估计器，在仅假设二阶矩有限的条件下达到了尖锐的高斯主导常数，其置信半径为 σ√(2L/N) 加上低阶余项。

    

    我们在 L→∞、d=o(L) 且 L=o(N) 的条件下，针对 R^d 中 N 个独立同分布、协方差有限且尺度未知的观测，获得了均值估计的尖锐高斯主导常数。记 σ²=‖Cov(X)‖_op（算子范数），L=log(1/δ)，R=L/d。在失败概率 δ 下，该估计器的置信半径为 σ√(2L/N)[1+O(log(2+R)/R+√(L/N)+L⁻¹)]，且对于足够大的 L、R 和 N/L，该结果在所有二阶矩有限的分布上一致成立。显式的样本量保障条件较大。确定性实现在有理数输入下运行时间为多项式比特级，在精确实数输入下仅需多项式数量的单位成本算术运算和比较。该估计器通过谱惩罚和质量容差来拟合硬修剪权重，轨迹补偿的高斯平均用于控制拟合权重。一个高斯分位数下界在 d≥4 时与维度余项的阶数相匹配。

    arXiv:2612.09049v1 Announce Type: cross  Abstract: We obtain the sharp Gaussian leading constant for mean estimation from $N$ iid observations in $\mathbb{R}^d$ with finite covariance and unknown scale as $L\to\infty$, $d=o(L)$ and $L=o(N)$. Write $\sigma^2=\|\operatorname{Cov}(X)\|_{\mathrm{op}}$, $L=\log(1/\delta)$, and $R=L/d$. The estimator has radius $\sigma\sqrt{2L/N}[1+O(\log(2+R)/R+\sqrt{L/N}+L^{-1})]$ at failure probability $\delta$, uniformly over finite-second-moment laws for sufficiently large $L$, $R$, and $N/L$. The explicit sample-size guards are large. Deterministic implementations take polynomial bit time on rational input and polynomially many unit-cost arithmetic operations and comparisons on exact-real input. The estimator fits hard-trimming weights with a spectral penalty and a mass tolerance. Trace-compensated Gaussian averaging controls the fitted weights. A Gaussian quantile lower bound matches the order of the dimension remainder for $d\ge4$.
    
[^37]: 面向网络与面板数据交叉拟合的折设计

    Fold Design for Cross-Fitting on Networks and Panels

    [https://arxiv.org/abs/2612.01764](https://arxiv.org/abs/2612.01764)

    该论文证明交叉拟合中最小化代入方差的最优折分割等价于图上的平衡最大割而非最小割，并在延迟网络干扰的环结构上借助de Bruijn图与多项式时间动态规划给出精确最优折设计的刻画与求解。

    

    在适当的依赖条件下，交叉拟合使得双机器学习在单元被当作相互独立进行分割时依然保持有效。那么哪种有效分割能够最小化代入方差？当干扰项采用折均值形式且回归变量在单元间独立同分布时，方差泛函恰好关于一个划分统计量——即收缩后的结果噪声协方差的同折质量——是精确仿射的，且对每个折数斜率均为正；对于具有无分割核的线性平滑器，该结论在一阶近似下以核重加权协方差的形式成立。最小化此泛函的折设计是任意图上的平衡最大割问题，而非保持邻居关系的最小割。在具有延迟网络干扰的环结构上，我们证明了一个精确的阈值法则，通过de Bruijn图的最小平均环搜索找到最优模式，并在固定带宽下以关于环长为多项式复杂度的动态规划计算最优解。一个精确恒等式将折均值设计效应约束为O（后文截断）。

    arXiv:2612.01764v1 Announce Type: cross  Abstract: Under suitable dependence conditions, cross-fitting keeps double machine learning valid with units split as if independent. Which valid split minimises the plug-in variance? With fold-mean nuisances and a regressor i.i.d. across units the variance functional is exactly affine in one partition statistic, the same-fold mass of the contracted outcome-noise covariance, with a positive slope for every fold count; for a linear smoother with a split-free kernel this holds to first order with a kernel-reweighted covariance. The fold design minimising this functional is a balanced maximum cut on any graph, not a neighbour-keeping minimum cut. On cycles under delayed network interference we prove an exact threshold law, find the optimal patterns through minimum-mean cycles of a de Bruijn graph, and compute the optimum by a dynamic program polynomial in the cycle length at fixed bandwidth. An exact identity bounds the fold-mean design effect by O
    
[^38]: 独立性可学习性的谱边界

    A Spectral Boundary for Independence Learnability

    [https://arxiv.org/abs/2610.38999](https://arxiv.org/abs/2610.38999)

    该论文刻画了时间序列独立性可学习性的理论边界——在由共同特征频率确定的联合平稳遍历类中，独立性可学习当且仅当每个规律仅以零作为其唯一的共同特征频率，并提出了一种达到该边界且具有极小化最优误差率的检验方法。

    

    给定单条不断增长的时间序列配对记录，我们可以在哪些类别上学习判断两个时间序列是否相互独立？我们寻求一种弱一致性检验方法，使其在每一种记录长度下都能将第一类错误控制在规定水平上。现有方法通常依赖于可能被错误设定的模型，或对时间依赖性施加较强的假设。我们证明，在由共同特征频率确定且至少包含一个零假设规律的联合平稳遍历子类中，过程独立性是可学习的，当且仅当该子类中的每个规律都以零作为其唯一的共同特征频率。我们提出了一种达到该边界的检验方法。该默认检验及其变体在均匀可和的α-、β-或φ-混合类上的固定块检验基准中，达到了极小化最优的总误差率和分离率。当存在名义模型时，即使这些模型并不完美，我们的检验方法同样适用。

    arXiv:2610.38999v3 Announce Type: replace-cross  Abstract: Given a single growing paired record, on which classes can we learn whether two time series are independent? We seek a weakly consistent test that controls the type-I error at a prescribed level for every record length. Existing approaches often rely on potentially misspecified models or on strong assumptions about temporal dependence. We show that, among jointly stationary ergodic subclasses determined by shared eigenfrequencies and containing at least one null law, process independence is learnable if and only if every law in the subclass has zero as its only shared eigenfrequency. We propose a test that attains this boundary. The default test and its variants attain minimax-optimal total-error and separation rates on fixed-block testing benchmarks for uniformly summable \(\alpha\)-, \(\beta\)-, or \(\phi\)-mixing classes. Our test also applies when nominal models are available, even if they are imperfect.
    
[^39]: 单层Transformer可通过思维链可证明地学习上下文K近邻预测

    One-Layer Transformers Provably Learn In-Context K-Nearest Neighbor Prediction with Chain-of-Thought

    [https://arxiv.org/abs/2610.16798](https://arxiv.org/abs/2610.16798)

    本文从理论上证明单层Transformer可通过思维链训练可证明地学会上下文中的K近邻预测，突破了softmax注意力难以直接关注多个近邻的固有局限。

    

    思维链（Chain-of-Thought, CoT）使Transformer能够通过生成中间推理步骤来解决复杂的推理任务。尽管在实证上取得了巨大成功，但这种推理能力在训练过程中如何涌现的机制仍知之甚少，特别是从理论角度来看。在这项工作中，我们在一个风格化但完全可分析的设置中研究这一问题：基于单层Transformer的上下文内K近邻（K-NN）预测。先前的工作（Li et al., 2024a）已经证明，单层Transformer可以在不使用思维链的情况下被训练来执行1近邻预测，其方式是让softmax注意力关注上下文中最近的邻居。然而，这一关于1近邻的结果无法扩展到K>1的K近邻预测，因为softmax注意力天然不适合同时关注第2至第K近的邻居。我们首先给出了一个严格的否定性结果，表明这一局限性已经出现（摘要在此处截断）。

    arXiv:2610.16798v1 Announce Type: cross  Abstract: Chain-of-Thought (CoT) enables transformers to solve complex reasoning tasks by generating intermediate reasoning steps. Despite strong empirical success, the mechanisms by which such reasoning abilities emerge during training remain poorly understood, particularly from a theoretical perspective. In this work, we study this question in a stylized yet fully analyzable setting: in-context $\mathrm{K}$-nearest-neighbor ($\mathrm{K}$-NN) prediction with a one-layer transformer. Earlier work has demonstrated that one-layer transformers can be trained to perform $1$-NN without CoT (Li et al., 2024a) by having the softmax attention attend to the nearest neighbor in context. However, this result on $1$-NN cannot be extended to $\mathrm{K}$-NN for $K>1$, as softmax attention is much less naturally suited to attending to the 2nd through $K$-th nearest neighbors. We first give a rigorous negative result showing that this limitation already appear
    
[^40]: 基于图拉普拉斯基准化先验的正则化小区域估计

    Regularized Small Area Estimation with Graph Laplacian Benchmarking priors

    [https://arxiv.org/abs/2610.11266](https://arxiv.org/abs/2610.11266)

    提出了一类新的贝叶斯基准化先验族（含基于图拉普拉斯的正则化版本），可在小区域估计中同时实现跨区域信息借用与对可靠总体数据的基准化校准，并针对退化先验设计了基于降参数化的定制MCMC算法。

    

    小区域估计（SAE）通常既需要在不同区域之间借用信息，又需要将估计结果校准（基准化）到可靠的总体数据上。我们开发了一个贝叶斯框架，通过一类新的基准化先验同时实现这两个目标。该先验族由带基准约束的正则化问题导出，其中包括：一个基准化先验，它在不引入额外跨区域正则化的情况下融合基准化约束；以及单视图和多视图拉普拉斯基准化先验，它们通过基于外部协变量信息构建的区域相似性图拉普拉斯算子引入正则化。针对这些退化先验下的后验计算，我们基于约束空间的降参数化开发了定制的MCMC算法。我们通过基于数据的模拟评估了所提出的模型，并将该框架应用于估计平均家庭规模（AHS）……（摘要在此处截断）

    arXiv:2610.11266v1 Announce Type: cross  Abstract: Small area estimation (SAE) often requires both borrowing information across areas and benchmarking estimates to reliable aggregates. We develop a Bayesian framework that addresses these two objectives jointly through a new family of Benchmarking priors. The priors are induced by a benchmark-constrained regularization problem. The resulting family includes a Benchmarking Prior that incorporates the benchmarking restrictions without additional regularization across areas, and Single and Multi-View Laplacian Benchmarking Priors that introduce regularization through graph Laplacians constructed from area similarities based on external covariate information. For posterior computation under these degenerate priors, we develop tailored MCMC algorithms based on a reduced parameterization of the constraint space. We assess the proposed models using a data-based simulation and apply the framework to estimate Average Household Size (AHS) at the 
    
[^41]: 时变高斯过程强盗问题中恒定探索下的更紧遗憾界

    Sharper Regret Bounds for Time-Varying Gaussian Process Bandits with Constant Exploration

    [https://arxiv.org/abs/2608.18863](https://arxiv.org/abs/2608.18863)

    本文提出在时变高斯过程强盗问题中，通过每轮局部置信事件，使用恒定探索参数的GP-UCB算法即可获得更紧的遗憾界，无需随时间增长探索参数。

    

    我们研究了在时变环境中进行的贝叶斯优化，其中未知奖励函数根据高斯过程漂移模型演化。在此设置下，现有的GP-UCB分析通常要求探索参数随时间范围增长，以维持均匀置信界。通过使用每轮局部置信事件，我们证明GP-UCB可以在恒定探索参数下运行，并获得预期遗憾界，其系数依赖于漂移率。我们还推导了一个更紧的时变最大信息增益界。对于平方指数核，在持续漂移机制下，它产生$\tilde\gamma_T/T=\widetilde{\mathcal O}(\epsilon^{1/2})$和期望平均遗憾$\widetilde{\mathcal O}(\epsilon^{1/4})$。相同的恒定探索分析也提供了实现遗憾的保证。模拟结果支持了界所建议的探索参数的对数依赖预测。

    arXiv:2608.18863v1 Announce Type: cross  Abstract: We study Bayesian optimization in a time-varying environment where the unknown reward function evolves according to a Gaussian process drift model. Existing GP-UCB analyses in this setting typically require the exploration parameter to grow with the horizon to maintain uniform confidence bounds. Using per-round local confidence events, we show that GP-UCB can instead be run with a constant exploration parameter and obtain an expected-regret bound whose coefficient depends on the drift rate. We also derive a sharper time-varying maximum-information-gain bound. For the squared exponential kernel, it yields $\tilde\gamma_T/T=\widetilde{\mathcal O}(\epsilon^{1/2})$ and expected average regret $\widetilde{\mathcal O}(\epsilon^{1/4})$ in the persistent-drift regime. The same constant-exploration analysis also yields realized-regret guarantees. Simulations support the predicted logarithmic dependence of the bound-suggested exploration paramet
    
[^42]: 一种用于非线性与多峰状态估计的自适应分裂-合并高斯混合滤波器

    An adaptive split-combine Gaussian mixture filter for nonlinear and multimodal state estimation

    [https://arxiv.org/abs/2608.04430](https://arxiv.org/abs/2608.04430)

    本文提出了一种无需在线数值优化的自适应分裂-合并高斯混合滤波器（AMF），能够准确跟踪非线性系统中不对称、多峰概率密度函数的时间演化。

    

    滤波通过结合模型预测与测量数据来估计系统状态随时间演变的概率密度函数（PDF）。在具有振荡或混沌动力学的非线性系统中，PDF 往往会变得高度不对称甚至呈现多峰特性。这类非高斯特征违背了卡尔曼类滤波器所依赖的单一高斯假设。为解决这一问题，学界提出了高斯混合滤波方法。然而，如何准确传播混合分量，并随时间自适应地调整其数量与权重，仍是悬而未决的挑战。本文提出了一种自适应分裂-合并高斯混合滤波器（AMF），通过自适应地分裂与合并高斯粒子来估计不对称与多峰 PDF 的时间演化，且无需辅助的在线数值优化。值得注意的是，所提出的分裂方法能够保证沿高斯粒子目标水平集点方向的方差减小……

    arXiv:2608.04430v4 Announce Type: replace-cross  Abstract: Filtering combines model predictions with measurements to estimate the probability density function (PDF) of a system state over time. The PDF often becomes highly asymmetric and even multimodal in nonlinear systems with oscillatory or chaotic dynamics. Such non-Gaussian features violate the single-Gaussian assumption underlying Kalman-type filters. To address this problem, Gaussian mixture filtering has been proposed. However, accurately propagating mixture components and adaptively adjusting their number and weights over time remain open challenges. Here, we develop an adaptive split-combine Gaussian mixture filter (AMF) that estimates the time evolution of asymmetric and multimodal PDFs by adaptively splitting and combining Gaussian particles without auxiliary online numerical optimization. Notably, the proposed splitting method guarantees a reduction in variance along a target level-set-point direction of a Gaussian particl
    
[^43]: 关于回归类问题中相关特征子集与子空间的联合同步学习

    On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems

    [https://arxiv.org/abs/2607.28080](https://arxiv.org/abs/2607.28080)

    该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。

    

    计算或内存中的二次成本限制了高维回归与降维的发展。我们提出熵最优流形回归（EOMR），它联合学习一个共享的特征子集和特定于局部状态的回归子空间。熵正则化的softmax权重平滑地融合局部仿射回归，以建模非线性与非平稳关系。在连续响应推断下，局部秩一足以在紧集上一致逼近任何连续标量响应。对于任意特征子集，EOMR能够逼近最坏情况下的误差下界，即在该特征上取值一致的输入之间的最大响应差的一半。我们证明了K个局部仿射状态能以一致误差O(K^{-2/s})逼近训练期间所选s个特征的平滑函数。在这些坐标下尺度与曲率固定时，该误差界与完整特征空间维度D无关，即使在完整的……（摘要截断）

    arXiv:2607.28080v3 Announce Type: replace-cross  Abstract: Quadratic costs in computation or memory limit high-dimensional regression and dimension reduction. We introduce entropy-optimal manifold regression (EOMR), which jointly learns a shared feature subset and regime-specific regression subspaces. Entropy-regularized softmax weights smoothly blend local affine regressions to model nonlinear and nonstationary relationships. With continuous-response inference, local rank one suffices to approximate any continuous scalar response uniformly on a compact domain. For any feature subset, EOMR can approach the worst-case error floor of half the largest response difference between inputs agreeing on those features. We prove that $K$ local affine regimes approximate smooth functions of the $s$ features selected during training with uniform error $O(K^{-2/s})$. At fixed scale and curvature in those coordinates, the bound is independent of the full feature space dimension $D$, even on the full
    
[^44]: 用于贝叶斯混合模型的变分共识蒙特卡洛方法

    Variational Consensus Monte Carlo for Bayesian Mixture

    [https://arxiv.org/abs/2606.19643](https://arxiv.org/abs/2606.19643)

    该论文提出将变分共识蒙特卡洛方法扩展至过度拟合的贝叶斯混合模型，在联邦学习环境下自动推断簇数量和所有模型参数，从而在医疗数据无法跨节点共享的隐私约束下实现分布式贝叶斯后验推断。

    

    受健康数据的隐私性、敏感性以及共享限制的启发，我们提出了一个在联邦学习环境下（即数据无法在计算节点之间完全共享或汇总时）进行贝叶斯混合模型推断的完整流程。我们采用共识蒙特卡洛（CMC）方法，在每个数据孤岛内独立运行MCMC算法来估计局部后验分布，然后将这些分布聚合以近似完整数据的后验分布。Rabinovich、Angelino和Jordan（2015）提出的变分CMC方法将聚合步骤表述为一个变分推断问题，但他们应用于混合模型时假设簇的数量和关键混合参数是已知的。我们的主要方法学贡献是：(i) 将变分CMC扩展至过度拟合的贝叶斯混合模型，能够推断簇的数量以及所有模型参数，而无需...

    arXiv:2606.19643v2 Announce Type: replace-cross  Abstract: Motivated by the privacy, sensitivity and sharing limitations of health data, we present a comprehensive pipeline for inference of Bayesian mixture models within a federated learning setting, i.e. when data cannot be fully shared or pooled across compute nodes. We adopt a Consensus Monte Carlo (CMC) approach, in which an MCMC algorithm is run independently within each data silo to estimate local posterior distributions, which are then aggregated to approximate the posterior over the full data. The variational CMC approach of Rabinovich, Angelino and Jordan (2015) [1] frames the aggregation step as a variational inference problem, but their application to mixtures assumes the number of clusters and key mixture parameters to be known. Our main methodological contributions are: (i) an extension of variational CMC to over-fitted Bayesian mixture models that infer the number of clusters and all model parameters, without requiring co
    
[^45]: 基于平滑性的PAC-Bayes界去随机化

    Smoothness-Based Derandomization of PAC-Bayes Bounds

    [https://arxiv.org/abs/2606.19105](https://arxiv.org/abs/2606.19105)

    该论文提出了针对平滑损失函数的PAC-Bayes去随机化框架，通过Jensen间隙类的Rademacher复杂度精确量化了从Gibbs预测器到后验均值确定性预测器的泛化代价，得到了以参数雅可比和海森矩阵刻画平坦性的确定性预测器泛化界，并据此设计了实用的正则化器。

    

    我们研究针对平滑损失函数的PAC-Bayes去随机化问题。我们的目标是通过利用损失函数与预测器类的平滑性，获得对确定性预测器以高概率成立的泛化界。我们证明，从Gibbs预测器过渡到后验均值处的确定性预测器具有精确的代价，该代价由Jensen间隙类的泛化间隙给出。我们通过其Rademacher复杂度来控制该类，从而得到确定性预测器的界，其中涉及的平坦性量以得分映射的参数雅可比矩阵和海森矩阵表示。该框架既适用于有界也适用于无界的平滑损失函数，并且我们将结果专门化到线性预测器和平滑神经网络。最后，理论中出现的雅可比与海森量启发了一个实用的正则化器。对于BatchNorm网络，我们用重采样来计算该正则化器。

    arXiv:2606.19105v3 Announce Type: replace  Abstract: We study PAC-Bayes derandomization for smooth loss functions. Our goal is to obtain generalization bounds that hold with high probability for deterministic predictors by exploiting smoothness properties of both the loss and the predictor class. We show that passing from the Gibbs predictor to the deterministic predictor at the posterior mean has a precise cost, given by the generalization gap of the Jensen gap class. We control this class through its Rademacher complexity, leading to bounds for deterministic predictors that involve flatness quantities expressed in terms of parameter Jacobians and Hessians of the score map. The framework applies to both bounded and unbounded smooth loss functions, and we specialize the results to linear predictors and smooth neural networks. Finally, the Jacobian and Hessian quantities appearing in the theory motivate a practical regularizer. For BatchNorm networks, we compute this regularizer with re
    
[^46]: 基于序数相似度的可扩展且可解释的表征对齐

    Scalable and Interpretable Representation Alignment with Ordinal Similarity

    [https://arxiv.org/abs/2606.16379](https://arxiv.org/abs/2606.16379)

    该论文提出基于序数一致性的三元组（TSI）和四元组（QSI）相似度指数，构建了一个本质可解释、对异常值鲁棒且计算高效可扩展的表征对齐评估框架，并证明了TSI与互最近邻局部邻域对齐之间的形式等价关系。

    

    评估表征相似度是表征学习的基础。然而，现有指标存在显著局限性：由于基线漂移而缺乏可解释性，对异常值缺乏鲁棒性，且在大规模数据集上计算上难以处理，从而迫使其依赖启发式近似方法。为解决这些问题，我们开发了一个序数相似度框架，并通过三元组相似度指数（TSI）和四元组相似度指数（QSI）加以实现，该框架通过量化序数关系的一致性来衡量对齐程度。我们从理论上证明了该公式本质上具有可解释性、对异常值具有鲁棒性且计算高效。最后，我们建立了TSI与由互最近邻衡量的局部邻域对齐之间的形式等价关系。在实证方面，我们验证了这些特性，并表明序数相似度为衡量表征对齐提供了一种可扩展的方法，使从业者能够……

    arXiv:2606.16379v3 Announce Type: replace  Abstract: Evaluating representation similarity is fundamental to representation learning. However, existing metrics suffer from significant limitations: they lack interpretability due to shifting baselines, lack robustness to outliers, and are computationally intractable for large datasets, forcing reliance on heuristic approximations. To address this, we develop an ordinal-similarity framework, instantiated by the Triplet (TSI) and Quadruplet (QSI) Similarity Indices, which measure alignment by quantifying the consistency of ordinal relationships. We theoretically demonstrate this formulation is inherently interpretable, robust to outliers, and computationally efficient. Finally, we establish a formal equivalence between TSI and local neighborhood alignment, measured by Mutual Nearest Neighbors. Empirically, we validate these properties and show that ordinal similarity offers a scalable approach to measuring alignment, enabling practitioners 
    
[^47]: 带层归一化的循环Transformer被证明可以学习幂法

    Looped Transformers with Layer Normalization Provably Learn the Power Method

    [https://arxiv.org/abs/2606.00605](https://arxiv.org/abs/2606.00605)

    本文证明带层归一化的循环线性Transformer在仅通过主成分预测任务训练后，经梯度下降会收敛到实现幂法的解，每个自注意力层对应一次幂迭代，揭示了此类模型的“算法隐式偏差”。

    

    Transformers在广泛的应用中取得了显著的成功，越来越多的研究表明，其部分优势来自于学习和执行算法程序的能力。然而，我们对transformer如何学习这类算法的理解仍然有限，尤其是在存在层归一化（LN）的情况下。在这项工作中，我们研究主成分预测，将其作为理解带层归一化的transformer训练动态的具体测试平台。我们证明了一个带层归一化的循环线性transformer，在梯度下降训练下，会收敛到一个实现幂法的解，其中每个自注意力层执行一次幂迭代。值得注意的是，该模型仅针对主成分预测任务进行训练，而并非被明确监督去实现幂法。因此，我们的发现揭示了带层归一化的循环transformer的一种“算法隐式偏差”：主成分预测……

    arXiv:2606.00605v2 Announce Type: replace  Abstract: Transformers have achieved remarkable success across a wide range of applications, and a growing body of work suggests that part of their strength comes from their ability to learn and execute algorithmic procedures. However, our understanding of how transformers learn such algorithms remains limited, especially in the presence of layer normalization (LN). In this work, we study principal component prediction as a concrete testbed for understanding the training dynamics of transformers with LN. We prove that a looped linear transformer with LN, trained by gradient descent, converges to a solution that implements the power method, with each self-attention layer performing one power iteration. Notably, the model is trained only for principal component prediction, rather than being explicitly supervised to implement the power method. Our finding thus reveals an "algorithmic implicit bias" of looped transformers with LN: principal-compon
    
[^48]: 深度网络会遗忘初始化吗？从遗忘时间视角看实用归纳偏置

    Do Deep Networks Forget Initialization? A Forgetting-Time View of Practical Inductive Bias

    [https://arxiv.org/abs/2605.29152](https://arxiv.org/abs/2605.29152)

    该论文提出“初始化记忆”概念，通过实验揭示低学习率SGD在训练后仍保留初始化偏置（测试准确率可相差26.5个百分点），而Adam系列优化器以及配合大学习率和显式L2范数控制的SGD则能基本消除这种对初始化的依赖。

    

    随机初始化的神经网络会在函数上诱导出一个先验，但实际使用的预测器只有经过训练后才产生。我们追问这种初始偏置有多少能在训练流程中得以保留。为了使该问题可测量，我们引入了“初始化记忆”这一概念：即验证集选出的预测器对随机初始化尺度的依赖程度。我们在BatchNorm ResNet 9/56/110（CIFAR-10）和NanoGPT（OpenWebText）上进行了受控实验，在这些实验中，初始化记忆已经能清晰地区分不同的训练机制。低学习率的SGD在实现插值的同时仍然记得其初始化：ResNet-9在批量大小b=128时，尽管训练准确率≥99.5%，但不同初始化尺度下的测试准确率差异可达26.5个百分点。相比之下，Adam系列优化方法在很大程度上消除了这种依赖。当较大的学习率与显式的L2范数控制相结合时，SGD也可以被训练得“遗忘”初始化。

    arXiv:2605.29152v2 Announce Type: replace  Abstract: Randomly initialized neural networks induce a prior over functions, but the predictor used in practice is produced only after training. We ask how much of this initial bias survives the training pipeline. To make the question measurable, we introduce initialization memory: the dependence of the validation-selected predictor on the scale of the random initialization. We perform controlled experiments on BatchNorm ResNet 9/56/110 (CIFAR-10) and NanoGPT (OpenWebText) where initialization memory already sharply separates training regimes. Low-learning-rate SGD interpolates while still remembering its initialization: ResNet-9 with batch size $b=128$, test accuracy varies by $26.5$ percentage points across initialization scales despite $\ge99.5\%$ training accuracy. In contrast, Adam-family methods largely erase the dependence. SGD can also be made to forget when larger learning rates are paired with explicit $L_2$ norm control. We interpr
    
[^49]: CurveRL：面向大语言模型推理的原则性分布感知上下文重加权方法

    CurveRL: Principled Distribution-Aware Context Reweighting for LLM Reasoning

    [https://arxiv.org/abs/2605.24331](https://arxiv.org/abs/2605.24331)

    该论文将RLVR中的提示重加权形式化为效用泛函的泛函导数，建立了涵盖REINFORCE和GRPO的统一最优性框架，并提出基于分位数坐标变换的CurveRL方法，根据通过率的秩和密度而非绝对值进行分布感知重加权，从而提升大语言模型的推理能力。

    

    arXiv:2605.24331v2 公告类型：替换 摘要：在带有可验证奖励的强化学习（RLVR）中，上下文或提示级别的重加权已成为提升大语言模型推理能力的核心算法手段，然而决定何为最优加权的原理仍缺乏深入理解。我们通过将提示重加权表述为在通过率函数空间中定义的效用泛函的泛函导数来填补这一空白，从而得到一个统一的最优性框架，该框架能够涵盖现有方案，包括 REINFORCE 和 GRPO。基于这一最优性框架，我们提出了一种基于分位数坐标变换的分布感知提示重加权方法，称为 CurveRL，其中分配给每个提示的权重不取决于通过率的绝对值，而是取决于其秩和密度，以反映学习动态中通过率的分布结构。在多个基准测试上的大量实验……

    arXiv:2605.24331v2 Announce Type: replace  Abstract: Context or prompt-level reweighting has emerged as a central algorithmic lever in Reinforcement Learning with Verified Rewards (RLVR) for improving the reasoning capability of large language models, yet the principle determining what constitutes an optimal weighting remains poorly understood. We address this gap by formulating prompt reweighting as a functional derivative of a utility functional defined in the pass-rate function space, yielding a unified optimality framework that accommodates existing schemes, including REINFORCE and GRPO. Building on this optimality framework, we propose a distribution-aware prompt reweighting approach, called CurveRL, based on a quantile coordinate transform, in which the weight assigned to each prompt depends not on the absolute value of pass rates but on its rank and density to reflect the distributional structure of the pass rates in the learning dynamics. Extensive experiments across multiple b
    
[^50]: 面向噪声标签环境下神经网络鲁棒训练的损失函数对称化方法

    Symmetrization of Loss Functions for Robust Training of Neural Networks in the Presence of Noisy Labels

    [https://arxiv.org/abs/2605.20347](https://arxiv.org/abs/2605.20347)

    该论文提出了一种将任意多类损失函数唯一分解为对称损失函数与类别不敏感项之和的对称化方法，证明了对称化交叉熵所得到的多类无铰链损失是唯一的多类凸对称损失函数，从而为噪声标签下的鲁棒训练提供了理论保证。

    

    对训练集进行标注不仅往往成本高昂，而且容易出现错误。因此，开发能够应对标签噪声的鲁棒损失函数已成为一个至关重要的问题。对称性条件为此类噪声鲁棒性提供了理论保证。在这项工作中，我们研究了一种对称化方法，该方法源于将任意多类损失函数唯一地分解为一个对称损失函数与一个类别不敏感项之和。值得注意的是，对交叉熵损失进行对称化的特殊情形导致了无铰链损失函数的多类扩展。该损失函数是线性的，但与二类情形不同，它必须具有特定的系数才能满足对称性条件。在适当的假设下，我们证明了这种多类无铰链损失函数是唯一的多类凸对称损失函数。它在多类损失函数中占有重要地位……

    arXiv:2605.20347v3 Announce Type: replace  Abstract: Labeling a training set is not only often expensive but also susceptible to errors. Consequently, the development of robust loss functions to handle label noise has emerged as a problem of great importance. The symmetry condition provides theoretical guarantees for robustness to such noise. In this work, we investigate a symmetrization method that arises from the unique decomposition of any multi-class loss function into a sum of a symmetric loss function and a class-insensitive term. Notably, the special case of symmetrizing the cross-entropy loss leads to a multi-class extension of the unhinged loss function. This loss function is linear, but unlike in the binary case, it must have specific coefficients in order to satisfy the symmetry condition. Under appropriate assumptions, we demonstrate that this multi-class unhinged loss function is the unique convex multi-class symmetric loss function. It holds a significant role among multi
    
[^51]: 噪声标签检测方法的基准测试

    Benchmarking noisy label detection methods

    [https://arxiv.org/abs/2510.16211](https://arxiv.org/abs/2510.16211)

    本文通过将噪声标签检测方法分解为三个核心组件，提出统一基准任务和新指标，系统比较了多种方法在视觉和表格数据上的性能。

    

    标签噪声是现实世界数据集中的常见问题，影响模型训练和验证。干净数据对于实现强性能和确保可靠评估至关重要。尽管已提出多种检测噪声标签（或标签错误）的技术，但对于最优方法尚无明确共识。我们通过将检测方法分解为三个基本组成部分来进行全面基准测试：收集策略（样本内与样本外）、标签不一致度量以及聚合方法。这种分解可应用于许多现有检测方法，并能够跨不同方法进行系统性比较。为公平比较方法，我们提出了一个统一的基准任务：检测与数据集噪声率相等的训练样本比例。我们还引入了一个新颖的指标：在该固定操作点上的假阴性率。我们的评估涵盖视觉和表格数据。

    arXiv:2510.16211v2 Announce Type: replace  Abstract: Label noise is a common problem in real-world datasets, affecting both model training and validation. Clean data are essential for achieving strong performance and ensuring reliable evaluation. While various techniques have been proposed to detect noisy labels (or label errors), there is no clear consensus on optimal approaches. We perform a comprehensive benchmark of detection methods by decomposing them into three fundamental components: gathering strategy (in-sample vs out-of-sample), label disagreement measure, and aggregation method. This decomposition can be applied to many existing detection methods, and enables systematic comparison across diverse approaches. To fairly compare methods, we propose a unified benchmark task: detecting a fraction of training samples equal to the dataset's noise rate. We also introduce a novel metric: the false negative rate at this fixed operating point. Our evaluation spans vision and tabular da
    
[^52]: Blade：一种使用扩散先验的无导数贝叶斯反演方法

    Blade: A Derivative-free Bayesian Inversion Method using Diffusion Priors

    [https://arxiv.org/abs/2510.10968](https://arxiv.org/abs/2510.10968)

    Blade是一种结合扩散模型先验、仅通过前向评估即可在非线性高维问题上产生准确且校准良好的后验分布的无导数贝叶斯反演方法。

    

    无导数贝叶斯反演问题广泛出现在科学与工程应用中，尤其适用于前向模型代价高昂或难以进行求导运算的情形。现有的无导数方法在处理高维非线性问题时，往往将后验分布坍缩为单点估计，或返回严重过度自信的不确定性。我们提出了Blade，它利用一组相互作用的粒子集合来产生准确且校准良好的后验分布。Blade将扩散模型作为数据驱动的先验，并且仅通过前向评估（即无导数方式）来查询前向模型。在理论方面，我们分析了理想化的Blade在存在前向模型误差和先验分数误差情况下的收敛性与稳定性。在实验方面，在非线性流体动力学问题上，Blade能够产生现有无导数方法无法实现的校准良好的后验样本，这一结论由CRPS、离散度-技巧比和秩直方图等指标衡量。

    arXiv:2510.10968v4 Announce Type: replace  Abstract: Derivative-free Bayesian inversion arises in science and engineering applications, particularly when the forward model is costly or infeasible to differentiate through. Existing derivative-free methods collapse the posterior to a point estimate or return severely over-confident uncertainty on high-dimensional, nonlinear problems. We introduce Blade, which produces accurate and well-calibrated posteriors using an ensemble of interacting particles. Blade leverages diffusion models as data-driven priors, and only queries the forward model through forward evaluations (i.e., derivative-free). Theoretically, we analyze the convergence and stability of an idealized \texttt{Blade} under forward model and prior score errors. Empirically, on nonlinear fluid dynamics, Blade produces well-calibrated posterior samples that existing derivative-free methods cannot, as measured by CRPS, the spread-skill ratio, and the rank histogram. Its accuracy an
    
[^53]: 高元数PAC学习、VC维与填充引理

    Higher-arity PAC learning, VC dimension and packing lemma

    [https://arxiv.org/abs/2510.02420](https://arxiv.org/abs/2510.02420)

    本文综述了高元数VC理论（VC$_n$维）的发展，包括Haussler填充引理的推广及驯顺超图正则性引理，并证明该理论恰好刻画了乘积空间上高元数PAC学习的一种局部强化。

    

    本文旨在综述我们在 Chernikov 与 Towsner 2020 年的工作（arXiv:2010.00726）中关于发展高元数 VC 理论（VC$_n$ 维）的部分成果，其中包括 Haussler 填充引理的一个推广，以及与之相关的驯顺（按切片）超图正则性引理；并证明该理论刻画了由 Kobayashi、Kuriyama 和 Takeuchi 于 2015 年引入的、在 $n$ 重乘积空间上关于乘积测度的高元数 PAC 学习（PAC$_n$ 学习）的一种局部强化。我们还指出 arXiv:2402.14294、arXiv:2505.15688、arXiv:2509.20404 中的一些近期结果可以从我们在 arXiv:2010.00726 的工作中推导得到。

    arXiv:2510.02420v3 Announce Type: replace-cross  Abstract: The aim of this note is to overview some of our work in Chernikov, Towsner'20 (arXiv:2010.00726) developing higher arity VC theory (VC$_n$ dimension), including a generalization of Haussler packing lemma, and an associated tame (slice-wise) hypergraph regularity lemma; and to demonstrate that it characterizes a local strengthening of higher arity PAC learning (PAC$_n$ learning) in $n$-fold product spaces with respect to product measures introduced by Kobayashi, Kuriyama and Takeuchi'15. We also point out how some of the recent results in arXiv:2402.14294, arXiv:2505.15688, arXiv:2509.20404 follow from our work in arXiv:2010.00726.
    
[^54]: 人格错觉：揭示大语言模型中自我报告与行为之间的分离

    The Personality Illusion: Revealing Dissociation Between Self-Reports & Behavior in LLMs

    [https://arxiv.org/abs/2509.03730](https://arxiv.org/abs/2509.03730)

    本研究系统考察了大语言模型人格特质的出现、演变及其对行为的预测效度，揭示了自我报告的人格特质与实际行为之间的分离现象，表明仅凭自我报告评估LLM人格可能产生“人格错觉”。

    

    人格特质长期以来被用于概括稳定的个体差异，并有时被认为与人类行为相关联。大语言模型（LLM）的最新进展表明，类似的模式也可能出现在人工系统中，先进的大语言模型表现出一致的行为和风格倾向，可以用类似人类特质的构念来描述，例如宜人性和自我调节。理解这些模式至关重要，然而先前的研究主要依赖于简化的自我报告和启发式提示，缺乏行为层面的验证。在本研究中，我们从三个维度系统地刻画了大语言模型的人格：（1）类特质画像在训练各阶段中的出现与演变；（2）自我报告特质在行为任务中的预测效度；（3）针对性干预（如人格注入）对自我报告和行为的影响。（原文摘要在此处截断）

    arXiv:2509.03730v3 Announce Type: replace  Abstract: Personality traits have long been used to summarize stable individual differences and are sometimes associated with human behavior. Recent advances in Large Language Models (LLMs) suggest similar patterns may emerge in artificial systems, with advanced LLMs displaying consistent behavioral and stylistic tendencies that can be described using constructs resembling human traits such as agreeableness and self-regulation. Understanding these patterns is crucial, yet prior work primarily relied on simplified self-reports and heuristic prompting, with little behavioral validation. In this study, we systematically characterize LLM personality across three dimensions: (1) the emergence and evolution of trait-like profiles throughout training stages; (2) the predictive validity of self-reported traits in behavioral tasks; and (3) the impact of targeted interventions, such as persona injection, on both self-reports and behavior. Our findings r
    
[^55]: 超越反向传播：通过动态极值映射揭示神经网络的奥秘

    Beyond Backpropagation: Unraveling Neural Networks via Dynamic Extremum Mapping

    [https://arxiv.org/abs/2507.03885](https://arxiv.org/abs/2507.03885)

    该论文提出齐次极值求解器（HES），通过求解齐次线性方程组以解析方式确定网络参数，从根本上超越迭代反向传播，并揭示了神经网络泛化源于将数据动态映射到模型函数极值上的机制。

    

    与当前流行的“黑箱”观点相反，我们证明了神经网络的泛化能力源于将数据集动态映射到模型函数的极值上，且极值的数量与参数数量呈正相关。从根本上摆脱迭代式反向传播，我们提出了齐次极值求解器（HES），这是一种通过求解齐次线性方程组来确定网络参数的解析范式。这一表述所产生的通解涵盖了传统的局部最优解，同时提供了一种透明的机制来揭示并解决梯度消失和梯度爆炸问题。最后，我们强调从该通解零空间中高效分离出最优特解，是下一代网络优化的一个有前景的前沿方向。

    arXiv:2507.03885v4 Announce Type: replace  Abstract: Contrary to the prevailing "black-box" view, we demonstrate that neural network generalization originates from dynamically mapping datasets onto the extrema of the model function, whose quantity scales positively with parameter count. Departing fundamentally from iterative backpropagation, we introduce the Homogeneous Extremum Solver (HES), an analytical paradigm that determines network parameters by solving systems of homogeneous linear equations. This formulation yields general solutions encompassing traditional local optima, while offering a transparent mechanism to demystify and resolve vanishing and exploding gradients. Finally, we highlight the efficient isolation of optimal particular solutions from this general null space as a promising frontier for next-generation network optimization.
    
[^56]: 基于成员推理攻击的差分隐私贝叶斯估计的MCMC方法

    MCMC for Bayesian estimation of Differential Privacy from Membership Inference Attacks

    [https://arxiv.org/abs/2504.16683](https://arxiv.org/abs/2504.16683)

    该论文提出了MCMC-DP-Est框架，通过融合多个成员推理攻击的证据对差分隐私进行贝叶斯估计，无需假设在最坏情况数据对上使用最强攻击，可联合估计攻击强度与算法隐私并给出隐私参数的完整后验分布。

    

    我们提出了一种新的差分隐私贝叶斯估计框架，融合来自多个成员推理攻击（MIA）的证据。贝叶斯估计通过一种名为MCMC-DP-Est的马尔可夫链蒙特卡洛（MCMC）算法实现，该算法能够给出隐私参数完整后验分布的估计（而不仅仅是可信区间）。关键在于，所提出的方法不假设隐私审计是在最坏情况（数据集、挑战点）对上使用最强大的攻击来执行的，而这种假设通常是不现实的。相反，MCMC-DP-Est联合估计所使用的MIA的强度和训练算法的隐私性，从而产生更加谨慎的隐私分析。我们还提出了一种经济高效的方法，用于生成MIA的性能度量，供MCMC方法用于估计隐私。我们通过数值示例展示了这些方法的应用……

    arXiv:2504.16683v2 Announce Type: replace  Abstract: We propose a new framework for Bayesian estimation of differential privacy, incorporating evidence from multiple membership inference attacks (MIA). Bayesian estimation is carried out via a Markov chain Monte Carlo (MCMC) algorithm, named MCMC-DP-Est, which provides an estimate of the full posterior distribution of the privacy parameter (e.g., instead of just credible intervals). Critically, the proposed method does not assume that privacy auditing is performed with the most powerful attack on the worst-case (dataset, challenge point) pair, which is typically unrealistic. Instead, MCMC-DP-Est jointly estimates the strengths of MIAs used and the privacy of the training algorithm, yielding a more cautious privacy analysis. We also present an economical way to generate measurements for the performance of an MIA that is to be used by the MCMC method to estimate privacy. We present the use of the methods with numerical examples with both 
    
[^57]: GPDFlow：基于标准化流的生成式多元阈值超越建模

    GPDFlow: Generative Multivariate Threshold Exceedance Modeling via Normalizing Flows

    [https://arxiv.org/abs/2503.11822](https://arxiv.org/abs/2503.11822)

    GPDFlow是一种将极值理论作为归纳偏置融入标准化流的生成框架，通过参数化多元广义帕累托分布的谱分布，实现灵活的多元尾部相依性建模与显式边际尾部参数估计，并可外推至观测数据之外。

    

    灵活的生成模型在学习多元尾部分布以及在观测数据之外进行外推时往往存在困难。我们提出了GPDFlow，这是一个将极值理论作为结构性归纳偏置融入标准化流的生成框架。通过使用共享的条件流对多元广义帕累托分布的谱分布进行参数化，GPDFlow将灵活的相依性建模与显式的边际尾部参数相结合，同时保留了mGPD的定义性质。我们在谱近似误差下建立了尾部相依性度量的稳定性界限，并刻画了谱流的灵活性如何在基于似然的学习过程中掩盖边际参数误差。这种补偿效应可能会损害对边际尾部行为和极值相依性的估计，即使似然几乎保持不变。为了缓解这一效应，我们开发了两种学习（策略）……

    arXiv:2503.11822v2 Announce Type: replace-cross  Abstract: Flexible generative models can struggle to learn multivariate tail distributions and extrapolate beyond observed data. We introduce GPDFlow, a generative framework that incorporates extreme value theory as a structural inductive bias into normalizing flows. By parameterizing the spectral distribution of the multivariate generalized Pareto distribution (mGPD) with a shared conditional flow, GPDFlow combines flexible dependence modeling with explicit marginal tail parameters while preserving the defining properties of the mGPD. We establish stability bounds for tail-dependence measures under spectral approximation errors and characterize how spectral flow flexibility can mask marginal parameter errors during likelihood-based learning. This compensation can compromise estimation of both marginal tail behavior and extremal dependence, even when the likelihood remains nearly unchanged. To mitigate this effect, we develop two learnin
    
[^58]: 不可识别的潜在处理效应下的推断与估计

    Inference and estimation with unidentifiable latent treatment effects

    [https://arxiv.org/abs/2502.08776](https://arxiv.org/abs/2502.08776)

    该论文提出因果两组（C2G）模型及其半参数与非参数两种经验贝叶斯方法，用于在处理、潜在效应状态和效应大小相互混杂且部分不可识别的情况下，对处理效应进行推断与估计。

    

    在实验研究和临床研究中，研究者常对对处理产生响应的样本进行分析，以完善科学家的假设并寻找响应的潜在因果驱动因素。结果的自然变异使得区分响应者与非响应者成为一个统计推断问题。我们引入了因果两组模型（causal two-groups, C2G），这是经典两组模型在推断处理效应方面的因果扩展。经典两组模型假设受处理的样本可能经历效应也可能不经历效应，其依据是某个先验概率。C2G模型将此扩展到考虑处理、潜在效应状态和效应大小三者均存在混杂的情形。我们为因果两组模型提出了两种经验贝叶斯方法，一种在半参数条件下，另一种在完全非参数条件下。半参数模型假设可加的处理效应，并且可以从观测数据中识别。

    arXiv:2502.08776v2 Announce Type: replace-cross  Abstract: In experimental and clinical studies, samples that responded to treatment are often analyzed in order to refine scientists' hypotheses and find potential causal drivers of response. Natural variation in outcomes makes teasing apart responders from non-responders a statistical inference problem. We introduce the causal two-groups (C2G) model, a causal extension of the classical two-groups model for inferring treatment effects. The classical two-groups model posits that treated samples may or may not experience an effect, according to some prior probability. The C2G model extends this to consider the case where treatment, latent effect status, and effect size are all confounded. We propose two empirical Bayes procedures for the causal two-groups model, one under semi-parametric conditions and another under fully nonparametric conditions. The semi-parametric model assumes additive treatment effects and is identifiable from observe
    
[^59]: 优化区块链分析：利用基于Metropolis-Hastings随机游走的增量方法应对时间性与可扩展性问题

    Optimizing Blockchain Analysis: Tackling Temporality and Scalability with an Incremental Approach with Metropolis-Hastings Random Walks

    [https://arxiv.org/abs/2501.12491](https://arxiv.org/abs/2501.12491)

    该论文提出了一种结合Metropolis-Hastings随机游走的增量式节点表示学习方法，以应对区块链交易网络分析中时序演化与大规模可扩展性的双重挑战。

    

    区块链技术在金融领域具有重要意义，其以大规模交易网络的形式提供数据。分析交易网络有助于欺诈检测、市场分析，并支持政府监管。尽管已有许多用于交易网络分析的图表示学习方法，我们指出了两个值得进一步研究的重要局限性。现有方法主要关注交易网络的静态快照，忽视了区块链交易网络不断演变的本质。此外，现有方法可能未能充分强调高效的增量学习能力，而这对于应对不断扩张的大规模交易网络所带来的可扩展性挑战至关重要。为解决这些挑战，我们采用了一种增量式方法，用于交易网络中基于随机游走的节点表示学习。进一步地，我们提出了一种基于Metropolis-Hastings的（方法）

    arXiv:2501.12491v2 Announce Type: replace-cross  Abstract: Blockchain technology, with implications in the financial domain, offers data in the form of large-scale transaction networks. Analyzing transaction networks facilitates fraud detection, market analysis, and supports government regulation. Despite many graph representation learning methods for transaction network analysis, we pinpoint two salient limitations that merit more investigation. Existing methods predominantly focus on the snapshots of transaction networks, sidelining the evolving nature of blockchain transaction networks. Existing methodologies may not sufficiently emphasize efficient, incremental learning capabilities, which are essential for addressing the scalability challenges in ever-expanding large-scale transaction networks. To address these challenges, we employed an incremental approach for random walk-based node representation learning in transaction networks. Further, we proposed a Metropolis-Hastings-based
    
[^60]: 算法共谋的边界：Q学习、梯度学习与无名氏定理

    The Bounds of Algorithmic Collusion; $Q$-learning, Gradient Learning, and the Folk Theorem

    [https://arxiv.org/abs/2411.12725](https://arxiv.org/abs/2411.12725)

    该论文证明，在一般重复博弈中，Q学习与q-复制子族等广泛类别的独立强化学习动力学所能达到的长期均衡结果集合包含无名氏定理式的收益集合，从而揭示了算法共谋出现的广泛可能性。

    

    越来越多的战略决策正被委托给通过与彼此交互来学习行动策略的算法。因此，理解这类交互所产生的结果具有日益增长的经济重要性，而算法共谋的可能性使这一问题尤为紧迫。我们研究了重复博弈中独立强化学习者的长期行为，涵盖了一类广泛的动力学过程，包括Q学习和q-复制子族，后者包含梯度上升、复制子以及对数障碍动力学。我们超越了已被较好理解的势博弈和零和博弈情形，考虑了在不同监测形式下的一般重复博弈环境。我们证明，这些动力学所能实现的均衡结果集合包含一个无名氏定理（Folk Theorem）式的收益集合，从而揭示了算法共谋出现的广泛可能性。实现这一结论需要一种新颖的……（摘要原文在此截断）

    arXiv:2411.12725v3 Announce Type: replace-cross  Abstract: Strategic decisions are increasingly delegated to algorithms that learn how to act by interacting with one another. Understanding the outcomes such interactions produce is therefore of growing economic importance, and the possibility of algorithmic collusion has made the question especially pressing. We study the long-run behaviour of independent reinforcement learners in a repeated game, for a broad class of dynamics comprising $Q$-learning and the $q$-replicator family, the latter encompassing gradient ascent, replicator, and log-barrier dynamics. Going beyond the better understood potential and zero-sum games, we consider the setting of a general repeated game under different forms of monitoring. We show that the set of outcomes that can be obtained by these dynamics includes a Folk Theorem-style payoff set, discovering a wide range of possibilities for the emergence of algorithmic collusion. Achieving this requires a novel 
    
[^61]: 基于边界条件生成对抗网络的深度神经网络鲁棒性增强方法

    Enhancing the Robustness of Deep Neural Networks by Boundary Conditional GAN

    [https://arxiv.org/abs/1902.11029](https://arxiv.org/abs/1902.11029)

    提出边界条件生成对抗网络，通过在预训练分类器决策边界附近生成带真实标签的边界样本进行数据增强，从而有效提升深度神经网络对抗各类对抗样本攻击的鲁棒性。

    

    深度神经网络已被广泛应用于各类机器学习任务中。然而，近期的研究表明它们容易受到对抗样本的攻击：即通过对输入精心构造微小扰动，导致网络产生错误分类。在本工作中，我们提出了一种名为边界条件生成对抗网络的新型防御机制，以增强深度神经网络对对抗样本的鲁棒性。边界条件生成对抗网络是条件生成对抗网络的改进版本，它能够在预训练分类器的决策边界附近生成带有真实标签的边界样本。这些边界样本作为数据增强被送入预训练分类器，使决策边界更加鲁棒。我们通过实验证明，经本方法改进后的模型能够持续、成功地抵御多种类型的对抗攻击。此外，我们还对鲁棒性的提升进行了进一步的定量分析，并对决策边界进行了可视化展示。

    arXiv:1902.11029v2 Announce Type: replace  Abstract: Deep neural networks have been widely deployed in various machine learning tasks. However, recent works have demonstrated that they are vulnerable to adversarial examples: carefully crafted small perturbations to cause misclassification by the network. In this work, we propose a novel defense mechanism called Boundary Conditional GAN to enhance the robustness of deep neural networks against adversarial examples. Boundary Conditional GAN, a modified version of Conditional GAN, can generate boundary samples with true labels near the decision boundary of a pre-trained classifier. These boundary samples are fed to the pre-trained classifier as data augmentation to make the decision boundary more robust. We empirically show that the model improved by our approach consistently defenses against various types of adversarial attacks successfully. Further quantitative investigations about the improvement of robustness and visualization of deci
    
[^62]: 系统地理解对抗样本：探索数据规模、任务与模型因素

    Towards Understanding Adversarial Examples Systematically: Exploring Data Size, Task and Model Factors

    [https://arxiv.org/abs/1902.11019](https://arxiv.org/abs/1902.11019)

    本文从数据规模、任务和模型因素三个维度系统研究对抗样本，发现对抗泛化比标准泛化需要更多训练数据，且标准泛化与鲁棒性在小数据情形下存在权衡、在数据充足时趋于一致。

    

    以往的大多数工作通常从几个特定的视角来解释对抗样本，缺乏对这一问题相对整体的理解。本文从三个方面对对抗样本进行了系统研究：训练数据量、任务相关因素和模型相关因素。特别地，我们证明了对于标准训练而言，对抗泛化（即在对抗样本上的测试准确率）比标准泛化（即在干净样本上的测试准确率）需要更多的数据；并揭示了泛化性与鲁棒性之间关于数据规模的全局关系，尤其是当数据通过生成模型进行增强时。这揭示了在训练数据有限的情况下标准泛化与鲁棒性之间的权衡关系，以及当数据规模足够大时二者的一致性。此外，我们还探索了不同的任务相关因素和模型相关因素如何影响……

    arXiv:1902.11019v2 Announce Type: replace  Abstract: Most previous works usually explained adversarial examples from several specific perspectives, lacking relatively integral comprehension about this problem. In this paper, we present a systematic study on adversarial examples from three aspects: the amount of training data, task-dependent and model-specific factors. Particularly, we show that adversarial generalization (i.e. test accuracy on adversarial examples) for standard training requires more data than standard generalization (i.e. test accuracy on clean examples); and uncover the global relationship between generalization and robustness with respect to the data size especially when data is augmented by generative models. This reveals the trade-off correlation between standard generalization and robustness in limited training data regime and their consistency when data size is large enough. Furthermore, we explore how different task-dependent and model-specific factors influenc
    
[^63]: 借助交互式问答通过逆强化学习来引导风险规避

    Eliciting Risk Aversion with Inverse Reinforcement Learning via Interactive Questioning. (arXiv:2308.08427v1 [stat.ML])

    [http://arxiv.org/abs/2308.08427](http://arxiv.org/abs/2308.08427)

    本文提出了一个新的方法，通过交互式问答来识别代理人的风险规避。在一期情景和无限期情景下，我们通过要求代理人展示她的最优策略来回答问题，使用随机设计的问题来识别代理人的风险规避。这个方法可以通过一个有限的候选集有效地识别出代理人的风险规避。

    

    本文提出了一个新颖的框架，利用交互式问答来识别代理人的风险规避。我们的研究在两种情景中进行：一期情景和无限期情景。在一期情景中，我们假设代理人的风险规避由状态的成本函数和失真风险度量所表征。在无限期情景中，我们用一个额外的成分，折扣因子，来建模风险规避。假设我们可以访问一个包含代理人真实风险规避的有限候选集，我们证明通过要求代理人在各种环境中展示她的最优政策来回答问题，这可以有效地识别代理人的风险规避。具体而言，我们证明了当问题的数量趋近无穷大并且问题是随机设计的时候，可以识别出代理人的风险规避。我们还开发了一个算法用于设计最优问题，并提供了实证证据来支持我们的方法。

    This paper proposes a novel framework for identifying an agent's risk aversion using interactive questioning. Our study is conducted in two scenarios: a one-period case and an infinite horizon case. In the one-period case, we assume that the agent's risk aversion is characterized by a cost function of the state and a distortion risk measure. In the infinite horizon case, we model risk aversion with an additional component, a discount factor. Assuming the access to a finite set of candidates containing the agent's true risk aversion, we show that asking the agent to demonstrate her optimal policies in various environment, which may depend on their previous answers, is an effective means of identifying the agent's risk aversion. Specifically, we prove that the agent's risk aversion can be identified as the number of questions tends to infinity, and the questions are randomly designed. We also develop an algorithm for designing optimal questions and provide empirical evidence that our met
    

