# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Free energy of single-layer neural networks: General bounds beyond convexity and an exact Gaussian-mixture formula](https://arxiv.org/abs/2612.04281) | 该论文推导出了超越凸性限制的单层神经网络自由能的一般变分上界，在高斯混合分类问题上与已有下界相匹配，从而给出了极限自由能的精确公式及训练与测试误差。 |
| [^2] | [Preserving Regularity in Finite-Precision Transformer Approximation](https://arxiv.org/abs/2612.04218) | 本文构造了一种有限精度Transformer，其隐藏权重仅取 $\{0,\pm1,\pm1/2\}$ 且与目标无关，在实现精确逼近与可控存储复杂度的同时，保持了给定的 Hölder 正则性界。 |
| [^3] | [Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation](https://arxiv.org/abs/2612.04210) | 该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。 |
| [^4] | [Competing Event World Models: Autoregressive Generation Under Interventions on When and What to Do](https://arxiv.org/abs/2612.04199) | 提出了竞争事件模型（CEM）——一种面向不规则时间事件的自回归世界模型，通过为每种事件类型建模独立的潜在时间分布，使得训练后的模型能够在任意可实际执行的干预策略（决定做什么及何时做）下高效地模拟事件轨迹。 |
| [^5] | [Information Borrowing for Multi-Group Fair Classification with Sparse Intersectional Groups](https://arxiv.org/abs/2612.04195) | 该论文提出MIB-Fair方法，通过利用敏感属性间的低阶交互在各群体之间借用信息，解决了多敏感属性公平分类中交叉群体样本稀疏和分类阈值协调困难这两大挑战。 |
| [^6] | [Nonlinear Data Assimilation with Small Ensembles via a Non-Bayesian Variational Objective](https://arxiv.org/abs/2612.04120) | 该论文提出用平方能量距离替代KL散度构建非贝叶斯变分目标，使小集合条件下的高维非线性数据同化无需重建预报密度或分数即可获得适定且对扰动稳定的分析算子。 |
| [^7] | [Low-Variance Importance Sampling for Discretely Observed Stochastic Differential Equations](https://arxiv.org/abs/2612.04057) | 该论文在指数弧族框架中系统比较了训练Doob h-变换的各类变分目标，揭示了提议端目标易漏掉分布众数、后验端目标方差偏高的失败模式，并提出加权对数方差目标来实现低方差的重要性采样。 |
| [^8] | [Sequential Stopping Rules for LLM Reasoning](https://arxiv.org/abs/2612.04034) | 该论文将LLM推理中“何时停止计算”的问题形式化为经典序贯分析中的检验问题，提出了基于Beta混合e-过程和Robbins拼接投注e-过程的停止规则框架，能在任意数据依赖的停止时间下精确控制第一类错误，其中后者达到速率最优的迭代对数定律边界O(√(n log log n))。 |
| [^9] | [A probabilistic operator framework for epistemological control in large language models](https://arxiv.org/abs/2612.03993) | 该论文提出了一种基于概率算子的认识论控制框架，通过引入随机知识模型（SKM）来定义可容许的条件概率测度，并设计了认识概率神经网络（EPNN），以解决大语言模型即使经过概率校准仍可能违反物理、结构或领域特定约束的问题。 |
| [^10] | [Generalized Dirichlet Flow Matching. A Generative Model for Discrete Data Applied to Biology and Chemistry](https://arxiv.org/abs/2612.03943) | 该论文证明狄利克雷流匹配的精确条件流可简化为贝塔分位数映射，并提出了对任意步长均能保持逐位置路径边缘分布的免训练采样器和误差收缩校正采样器，从而改进了DNA序列设计与分子图生成等离散数据生成任务。 |
| [^11] | [Teacher Forcing Variants as Implicit Regularizers: A Perturbation Analysis with Application to Opportunistic Teacher Forcing](https://arxiv.org/abs/2612.03785) | 该论文通过微扰分析证明，各类教师强制变体（如计划采样、稀疏教师强制等）都可统一理解为纯教师强制损失加上一个惩罚局部预测误差的数据依赖二次正则化器，并据此应用于机会性教师强制方法。 |
| [^12] | [Naive and honest critical values for simulation-based tests with nuisance parameters](https://arxiv.org/abs/2612.03703) | 本文证明在有限模拟预算下，通过局部估计分位数并在冗余参数空间上取最大值得到的朴素临界值，其水平误差收敛于带抛物漂移的高斯场的最大值，均方误差阶的带宽会以不可忽略的概率违反名义水平，并据此给出使该朴素临界值“诚实”（大概率有效）所需的近邻数条件 $k=o(B^{2/(d+2)})$。 |
| [^13] | [Certified Inverse Feature Attribution](https://arxiv.org/abs/2612.03657) | 本文提出认证逆特征归因（CIFA）方法，首次对与观测行为一致的所有奖励函数进行可认证的特征归因，利用同时置信区间保证归因符号的正确性。 |
| [^14] | [Dynamic Subsidy Allocation with Budget-Feasible Stochastic Policies and Reliable Reinforcement Learning](https://arxiv.org/abs/2612.03654) | 提出了SAC-SA框架——通过储备门控Beta-Dirichlet演员将补贴决策分解为“花多少”与“分配到哪”两部分，在共享预算约束下从构造上保证动作可行，实现了可靠强化学习驱动的动态补贴分配。 |
| [^15] | [Learning the Myopic Policy in Restless Bandits with Unknown Markovian Dynamics](https://arxiv.org/abs/2612.03635) | 本文针对臂的马尔可夫动力学未知的Restless多臂老虎机问题，突破了传统弱遗憾基准，首次建立了以动态且依赖信念的短视策略为核心的学习框架。 |
| [^16] | [KPG: Kalman Policy Gradient](https://arxiv.org/abs/2612.03626) | 提出卡尔曼策略梯度（KPG）算法，通过卡尔曼滤波递推将策略更新转化为递归状态估计问题，在无需显式矩阵求逆的情况下实现与自然策略梯度（NPG）数学等价的更新方向，并证明了其达到NPG水平的收敛速率与样本复杂度保证，比原始PG提升一个数量级。 |
| [^17] | [Diffusion on a Continuous Latent Space for Contextual Combinatorial Optimization](https://arxiv.org/abs/2612.03562) | 该论文提出在MILP成本向量的连续潜空间上学习条件吉布斯分布，并通过条件去噪扩散概率模型摊销随机定位蒙特卡洛采样过程，从而高效生成上下文随机组合优化问题的多样化高质量可行解。 |
| [^18] | [Universal Approximation by 1-Lipschitz Networks: The Vector-Valued Case](https://arxiv.org/abs/2612.03560) | 该论文提出了一个通用构造性框架，基于显式Kirszbraun延拓定理推导出四个充分条件，证明向量值1-Lipschitz网络在显式可实施的欧几里得Lipschitz约束下能够对向量值1-Lipschitz函数类实现万能逼近。 |
| [^19] | [The Hidden Adapter: Transductive Standardisation in Time Series Domain Adaptation](https://arxiv.org/abs/2612.03549) | 该研究揭示了 AdaTime 等时间序列领域自适应基准中隐藏的“直推式标准化”预处理惯例——用无标签测试集自身的均值和标准差来标准化测试数据——这一被忽视的细节本身就带来4.8-15.0分的宏F1提升，是当前领域自适应方法评测结果的重要组成部分。 |
| [^20] | [Structure Preserving Neural Networks for Nambu-Poisson Dynamics](https://arxiv.org/abs/2612.03527) | 该论文提出了一个从状态-速度数据中学习正则Nambu-Poisson结构的神经网络框架，通过利用正则Nambu张量的局部典范形式，将结构保持神经网络从二元泊松括号与单哈密顿量推广到多哈密顿量生成的n元Nambu括号动力学。 |
| [^21] | [TaskKernel-GNN: Adaptive Task-Kernel Graph Neural Networks for Scientific Dynamics](https://arxiv.org/abs/2612.03404) | 提出TaskKernel-GNN，将已知的物理机制表示为参数化任务核并辅以神经核补偿未知动力学，通过独立的混合权重分离节点间交互与局部响应，在反应–扩散PDE、心脏电生理和分子能量力预测等科学计算任务上优于最强基线。 |
| [^22] | [Backtracking Effects for Same Population Individual Replacement](https://arxiv.org/abs/2612.03328) | 该论文通过混合系数 $s$ 刻画同一种群中个体替换的回溯效应，证明总效应和直接效应是关联性量而间接效应额外涉及反事实中介变量，并将分析扩展至回溯种群效应以及将 $s$ 作为敏感性参数两个方向。 |
| [^23] | [Merging RLVR-Trained Experts via Policy-Shift-Guided Spectral Alignment](https://arxiv.org/abs/2612.03299) | 该论文提出了PSA框架，通过策略偏移加权的谱对齐方法，将多个经可验证奖励强化学习（RLVR）独立训练的专家模型在无需联合重训的情况下合并为单一模型，同时有效保留RLVR获得的推理能力。 |
| [^24] | [The Geometry of Latent Recovery in Gaussian Admixture Models](https://arxiv.org/abs/2612.03267) | 本文推导了确定性反向不等式，将文档分布差异与主题位置和Dirichlet参数的估计误差联系起来，并证明分离指数取决于最大趋近主题聚类的大小而非主题总数。 |
| [^25] | [Interpolation and Separability Thresholds of Bradley-Terry Regression on Comparison Graphs](https://arxiv.org/abs/2612.03258) | 该论文将成对比较数据表示为图，并证明Bradley-Terry回归的插值与可分性阈值由比较图的秩（即独立分数差值的数量）决定，而非传统的样本数量。 |
| [^26] | [A Good Way to Find Good Hypotheses](https://arxiv.org/abs/2612.03066) | 本文研究假设选择问题，系统梳理了本真学习（近似因子3）、混合假设（因子3-2/n）与非本真学习（因子2）三种设置下的最优近似因子及其样本复杂度 $\tilde{\Theta}(\varepsilon^{-2}\log(n/\delta))$。 |
| [^27] | [Augmenting Fisher's decision tree](https://arxiv.org/abs/2612.02905) | 通过最小二乘方向及其残差改进费希尔决策树以显式处理奇异矩阵，取得了统计学显著的效果提升，并将该方法扩展至多类别问题。 |
| [^28] | [Optimal Model-Free Learning in Average-Reward MDPs via Bellman Sharpness](https://arxiv.org/abs/2612.02786) | 本文提出基于Bellman锐度条件的无模型算法，以最优的样本复杂度（由最优Bellman解跨度与条件数κ刻画）和仅O(SA)的空间解决平均奖励MDP的策略学习问题，并为均匀混合时间有界的MDP类首次实现了极小极大最优的无模型算法。 |
| [^29] | [Structural Approximations for Multivariate Locally Stationary Time Series with Applications to Seizure Detection in Multichannel EEG](https://arxiv.org/abs/2612.02763) | 本文证明了一般的多元局部平稳过程可由系数平滑变化的时变VAR模型逼近，并据此构造判别性分类特征，用于解决标签稀缺、类别不均衡条件下的多通道脑电癫痫检测问题。 |
| [^30] | [Statistical Limits in Learning Multi-Head Attention Interactions](https://arxiv.org/abs/2612.02751) | 该论文通过相互作用粒子系统框架研究从多头注意力中恢复潜在token交互的统计极限，揭示了头稀疏性与激活函数平滑性如何决定恢复精度，并给出了依赖样本量的、可远小于总头数 H 的最优头数量选择。 |
| [^31] | [Attention to Quantiles: Statistical Theory for Regularized SGD](https://arxiv.org/abs/2612.02713) | 该论文为非线性softmax注意力模型下基于非光滑分位数损失的条件分位数估计建立了正则化投影SGD的完整统计理论，证明了强岭正则化可克服非凸性，并给出最后一次迭代的有限样本L^p误差界、相合性与渐近正态性。 |
| [^32] | [A Comprehensive Analysis of Learning-Based Control Policies for Stochastic Continuous-Time Systems](https://arxiv.org/abs/2612.02657) | 本文提出了一种针对完全未知随机连续时间系统的统一学习控制算法，整合自适应镇定、不稳定性监测与高效调节三大组件，并给出了镇定失败概率指数衰减、仅凭状态观测即可高置信度判断系统稳定性以及有限时间遗憾分析等完整的理论性能保证。 |
| [^33] | [Multiscale Learning Can Reduce Sample Complexity](https://arxiv.org/abs/2612.02641) | 本文通过对环上Ising分布的理论分析，比较了多分辨率学习与离散扩散等多尺度学习路径，证明了沿着中间表示路径进行多尺度学习能够降低生成建模的样本复杂度。 |
| [^34] | [Enabling Denoising Score Matching Type Training for Manifold Diffusion Model via Momentum and Splitting](https://arxiv.org/abs/2612.02640) | 该论文提出“分裂扩散”框架，通过在切空间中交替执行具有闭式转移核的Ornstein-Uhlenbeck速度更新与确定性测地线流动两步，使一般黎曼流形上的扩散模型恢复DSM类训练，避免了以往方法的高昂计算成本或近似误差。 |
| [^35] | [Exact Evaluation and Optimization of the G-Criterion for Categorical Experimental Design: An Integer Programming Approach](https://arxiv.org/abs/2612.02634) | 本文提出一种紧凑的整数规划方法，可直接精确评估并优化定性因子计算机实验设计中计算代价高昂的G准则（最大后验预测方差），其模型规模与输入空间大小无关，并能给出在量化和求解器时间限制下仍然有效的最优性证书。 |
| [^36] | [Queueing-Aware Learning for Multi-Price Dynamic Pricing](https://arxiv.org/abs/2612.02534) | 该论文提出一种利用排队模型生灭结构的在线学习方法，通过跨定价策略汇集观测数据来学习共享到达率，并将估计精度聚焦于影响平稳性能的关键状态，从而将内生观测等挑战转化为统计优势。 |
| [^37] | [The Gelfand Width of the ReLU Atomic Norm Ball in $L^2$](https://arxiv.org/abs/2612.02485) | 本文证明了 $L^2$ 空间中 ReLU 原子范数球 Gelfand 宽度的最优上界 $m^{-\left(\frac{1}{2}+\frac{3}{2d}\right)}$，从而解决了神经网络逼近理论中一个重要的公开问题。 |
| [^38] | [Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning](https://arxiv.org/abs/2612.02345) | 本文提出测地张量扩散（GTD）算法，通过在 k 近邻图上沿测地最短路径模拟随机游走并结合密度归一化校正，以简单且可扩展的方式估计数据集每一点处的局部黎曼度量张量，从而在弯曲流形数据上提供更可靠的距离度量。 |
| [^39] | [Robust Binary-Compressed Communication in Distributed Learning and the Optimality of SignSGD](https://arxiv.org/abs/2612.02170) | 本文证明了SignSGD基于梯度符号的多数投票聚合规则在无任何输入假设的情况下，即可容忍控制少于半数工作节点的全知共谋拜占庭攻击者，从而确立了该方法的拜占庭容错最优性。 |
| [^40] | [Suppressed or Absent? A Statistical Test for Language Model Unlearning](https://arxiv.org/abs/2611.40372) | 该论文提出了一种统计检验方法——审计者用少量被遗忘的知识对模型微调并测量其余被遗忘知识上的准确率——以严格区分语言模型中被遗忘的知识究竟是真正“消除”还是仅被“抑制”，并证明当知识真正消除时误报率可控制在设定阈值以下。 |
| [^41] | [Improved Leverage Score Sampling for Constrained Active Linear Regression](https://arxiv.org/abs/2611.23801) | 提出椭球正则化杠杆值分数采样，通过外接椭球的形状矩阵刻画约束集几何并将采样偏向重要方向，使约束主动线性回归的查询复杂度由各向异性有效维度决定，从而改进各向异性约束下的查询效率。 |
| [^42] | [COSI: A Framework for Robustly Valid Inference](https://arxiv.org/abs/2611.22096) | COSI框架利用估计量的尺度不变性，通过分批估计构建置信集，在较弱的假设下即可实现渐近有效推断，且小样本覆盖率更接近名义水平。 |
| [^43] | [Finite-Cadence Refresh Equilibria for Streaming Prior-Anchored Ridge: A Closed-Form Forgetting Window and Spectral Correction](https://arxiv.org/abs/2611.14586) | 该论文为流式先验锚定岭回归建立了闭式理论：证明周期性刷新锚点收敛到有限节律均衡，给出显式的遗忘窗口与谱校正，并推导出最优刷新节律 $\omega^*$ 和最优先验强度 $\rho^*$ 的闭式规律，且通过随机矩阵确定性等价推广到有限维情形。 |
| [^44] | [Confidence Is Not a Promise: A Reference Audit of Typed Decision Models](https://arxiv.org/abs/2610.36311) | 该审计研究表明，类型化决策模型输出的概率只许可群体层面的统计保证而非单次决策的承诺——点估计阈值在190次评估中有147次失守，Beta下界规则虽无保证却比Learn then Test裁决更多项目，而跨语言与输入噪声会轻易打破在干净英语文本上校准的准确率承诺。 |
| [^45] | [Domain Adaptation with Target Information via Doubly-Anchored Distributionally Robust Optimization](https://arxiv.org/abs/2609.32730) | 本文提出一种双锚定分布鲁棒优化框架，通过以源域分布与源域补全的目标参考为中心的两个φ-散度球的交集来利用目标域信息，为域适应提供最坏情况保证，并推导出多种对抗桥几何结构。 |
| [^46] | [Stochastic Gradient Descent over P2](https://arxiv.org/abs/2609.13343) | 该论文将经典欧氏空间中SGD的扩散（高斯）近似理论首次推广到Wasserstein空间P2上的优化问题，通过Lions可微性将问题提升至线性希尔伯特空间，并构造了与随机梯度矩信息相匹配的高斯随机场近似。 |
| [^47] | [Asymptotically-informed neural networks for Black-Scholes implied volatility computation](https://arxiv.org/abs/2609.05491) | 本文提出一类渐近信息驱动的神经网络架构，通过门控函数系统对价格域进行可训练划分并结合专门化的局部近似，实现了Black-Scholes隐含波动的稳健高效计算，尤其适用于极端价格、行权价或期限的渐近区域。 |
| [^48] | [Subjective Risk Decomposition: A New View for Uncertainty Quantification](https://arxiv.org/abs/2607.15196) | 该论文提出将不确定性度量视为主观风险分解的产物而非基本原语，证明了基于严格恰当损失对主观风险进行分解即可推导出认知不确定性与偶然不确定性，从而为不确定性量化提供了统一的理论框架和新范式。 |
| [^49] | [Policy Optimization Achieves Data-Dependent Regret Bounds in MDPs with Unknown Transitions](https://arxiv.org/abs/2606.31769) | 该论文首次解决了策略优化在未知转移核下能否实现数据依赖遗憾界的开放问题，提出基于乐观正则化跟随领导者（OFTRL）的新算法，通过新型乐观 Q 函数估计器与数据依赖的转移奖励，在未知转移的表格马氏决策过程中实现了一阶、二阶和路径长度遗憾界，并同时具备对抗性与随机性损失的“两全其美”保证。 |
| [^50] | [Conditional Predictive Inference for General Structured Data with Group Symmetries](https://arxiv.org/abs/2605.17934) | 提出了C-SymmPI统一框架，通过控制用户指定函数类上的函数加权覆盖误差，为具有群对称性的结构化数据提供条件预测推断，在分布不变性和分布偏移下均具有理论保证，并能适应局部异质性。 |
| [^51] | [Scenario theory for multi-criteria data-driven decision making](https://arxiv.org/abs/2604.00553) | 本文为多准则数据驱动决策建立了通用场景理论，其核心创新在于对各准则违反风险进行集体化处理，从而获得了显著更精确的稳健性证书。 |
| [^52] | [Beyond Validity: Statistical Power Limits in the Joint Discovery Process of Conformal Anomaly Detection](https://arxiv.org/abs/2603.23205) | 该论文将保形异常检测中评分、校准与选择三个阶段对统计功效的削弱作用纳入统一分析框架，提出“有效发现区域”概念，揭示了即使满足错误控制目标，多种因素叠加仍可能使发现功效受限。 |
| [^53] | [Decoupling Distance and Networks: Hybrid Graph Attention-Geostatistical Methods for Spatio-temporal Risk Mapping](https://arxiv.org/abs/2603.08393) | 该研究提出一种将动态图注意力网络（GATv2）与基于模型的地统计学潜在高斯空间过程相结合的混合建模框架，可同时捕捉图结构中的关系依赖性与物理距离驱动的空间依赖性，从而在时空风险制图中实现更优的预测精度和不确定性量化。 |
| [^54] | [Approximate Reverse-KL Transports for Reversible Jump MCMC](https://arxiv.org/abs/2512.12742) | 该论文提出用反向KL变分推断与条件归一化流为可逆跳MCMC构建传输提议，将模型参数嵌入饱和空间并跨维度联合学习传输映射，从而在变分传输不完美时仍能保证采样器精确瞄准跨维度后验分布。 |
| [^55] | [Simulation-based inference via telescoping ratio estimation for trawl processes](https://arxiv.org/abs/2510.04042) | 该论文提出了一种基于伸缩比率估计的快速、准确且样本高效的仿真推断框架，能够对拖网过程等难以处理的随机过程进行摊销式后验推断，并提供可靠的置信区域。 |
| [^56] | [Understanding Outer Optimizers in Local SGD: Learning Rates, Momentum, and Acceleration](https://arxiv.org/abs/2509.10439) | 本文系统研究了局部SGD中外层优化器的角色，证明了新的收敛性保证，揭示了外层学习率、动量与加速机制的选择对算法性能的关键影响。 |
| [^57] | [COBRA: Contextual Bandit Algorithm for Ensuring Truthful Strategic Agents](https://arxiv.org/abs/2505.23720) | 该论文提出了无需金钱激励即可抑制策略性智能体虚假上报行为的上下文老虎机算法 COBRA，其在真实上报情形下具有次线性遗憾且不会淘汰真实智能体。 |
| [^58] | [Model Sorting: Complexity Management Using the Principle of Nested Models](https://arxiv.org/abs/2409.09674) | 本文提出基于嵌套模型独特性质的NER和S-NER模型选择方法，证明了相继嵌套模型最小经验风险之差的PAC界，能以高概率选出包含风险最小化预测器的最简约模型。 |
| [^59] | [On the Rashomon ratio of infinite hypothesis sets](https://arxiv.org/abs/2404.17746) | 本文将Rashomon比率的研究从有限分类器族推广到无限分类器族，证明较大的Rashomon比率能够在不显著增加经验损失的前提下通过随机子集选取来提升泛化能力，并通过正态分布类别分类等两个例子量化了这一比率。 |

# 详细

[^1]: 单层神经网络的自由能：超越凸性的一般界与精确的高斯混合公式

    Free energy of single-layer neural networks: General bounds beyond convexity and an exact Gaussian-mixture formula

    [https://arxiv.org/abs/2612.04281](https://arxiv.org/abs/2612.04281)

    该论文推导出了超越凸性限制的单层神经网络自由能的一般变分上界，在高斯混合分类问题上与已有下界相匹配，从而给出了极限自由能的精确公式及训练与测试误差。

    

    我们针对在高斯输入上训练的单层神经网络，在样本数与权重数按固定比例增长的情况下，推导出其自由熵的变分上界。这些界覆盖了有界Lipschitz损失函数（包括非凸损失），并且对一切支撑在球面上的确定性权重先验一致成立。通过将权重空间划分为薄壳层，我们将这些界推广到了乘积先验，并在尾部条件下去除了半径截断。对于采用凸损失且权重为受约束的对数凹乘积先验的高斯混合分类问题，新的上界与我们2026年8月预印本中给出的下界相匹配。由此我们得到了极限自由能的精确公式，并在关于变分优化器的所述假设条件下给出了训练误差与测试误差。

    arXiv:2612.04281v1 Announce Type: new  Abstract: We derive variational upper bounds on the free entropy of single-layer neural networks trained on Gaussian inputs, as the number of examples and weights grow in fixed proportion. The bounds cover bounded Lipschitz losses, including nonconvex losses, and hold uniformly over all deterministic weight priors supported on a sphere. By dividing weight space into thin shells, we extend the bounds to product priors and remove the radius cutoff under a tail condition. For Gaussian-mixture classification with convex losses and confined log-concave product priors, the new upper bound matches the lower bound from our August 2026 preprint. This gives an exact formula for the limiting free energy and yields training and test errors under the stated assumptions on the variational optimizers.
    
[^2]: 有限精度Transformer逼近中的正则性保持

    Preserving Regularity in Finite-Precision Transformer Approximation

    [https://arxiv.org/abs/2612.04218](https://arxiv.org/abs/2612.04218)

    本文构造了一种有限精度Transformer，其隐藏权重仅取 $\{0,\pm1,\pm1/2\}$ 且与目标无关，在实现精确逼近与可控存储复杂度的同时，保持了给定的 Hölder 正则性界。

    

    定量的Transformer逼近理论大多将权重视为不受约束的实数，这在理论保证与低比特部署中所使用的有限精度表示之间留下了空白。即使逼近误差保持很小，量化也可能增加模型对微小输入扰动的敏感性。我们研究有限精度Transformer能否同时实现精确逼近、可控的存储复杂度以及保持给定的正则性界。对于 $0<\lambda\le 1$，我们为 $[0,1]^{d\times n}$ 上的矩阵值目标构造了一个有限精度Transformer，其各分量满足 $\|f_{pq}\|_{C^{0,\lambda}}\le L$，同时保持给定的分量级 $\ell^1$-Hölder 界 $L$。其底层特征网络的隐藏权重取值于 $\{0,\pm1,\pm1/2\}$ 且与目标无关，而与目标相关的部分仅限于输出系数。

    arXiv:2612.04218v1 Announce Type: new  Abstract: Quantitative Transformer approximation theory predominantly treats weights as unconstrained real numbers, leaving a gap between theoretical guarantees and the finite-precision representations used in low-bit deployment. Quantization can also increase a model's sensitivity to small input perturbations even when the approximation error remains small. We study whether finite-precision Transformers can simultaneously achieve accurate approximation, controlled storage complexity, and preservation of a prescribed regularity bound. For $0<\lambda\le 1$, we construct a finite-precision Transformer for matrix-valued targets on $[0,1]^{d\times n}$ whose components satisfy $\|f_{pq}\|_{C^{0,\lambda}}\le L$, while preserving the prescribed componentwise $\ell^1$-H\"older bound $L$. The hidden weights of its underlying feature network take values in $\{0,\pm1,\pm1/2\}$ and are target-independent, while target dependence is confined to the output coef
    
[^3]: 基于锚定张量表示的神经网络非参数函数回归

    Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation

    [https://arxiv.org/abs/2612.04210](https://arxiv.org/abs/2612.04210)

    该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。

    

    我们基于锚定张量表示，为基于神经网络的非参数函数回归开发了一种新颖的误差分析框架。锚定张量表示通过基函数得分之间的交互作用来表达回归泛函，并允许任意高阶的交互作用。涉及尾部得分的交互作用集体强度的衰减控制着截断误差，而限制每个乘积中快速变化因子的数量则控制着逼近所保留项的代价。在这些条件下，我们构建了具有有界系数的ReLU网络，该网络能够为那些逼近误差对输出影响更大的因子分配更多的分辨率。对于无界的次高斯函数型输入，超额风险随样本量呈多项式速度下降。超额风险的上界与下界在仅相差样本量的对数因子范围内相匹配。一种数据驱动的复杂度惩罚最小二乘方法（摘要在此处截断）

    arXiv:2612.04210v1 Announce Type: cross  Abstract: We develop a novel error analysis framework for neural network-based nonparametric functional regression based on an anchored tensor representation. The anchored tensor representation expresses the regression functional through interactions among basis scores and allows interactions of arbitrarily high order. Decay in the collective strength of interactions involving tail scores controls truncation error. Limiting the number of rapidly varying factors within each product controls the cost of approximating the retained terms. Under these conditions, we construct ReLU networks with bounded coefficients that allocate more resolution to factors whose approximation errors have greater effects on the output. The excess risk decreases polynomially with sample size for unbounded sub-Gaussian functional inputs. The excess risk upper and lower bounds match up to logarithmic factors in the sample size. A data-driven complexity-penalized least-squ
    
[^4]: 竞争事件世界模型：在“何时做”与“做什么”干预下的自回归生成

    Competing Event World Models: Autoregressive Generation Under Interventions on When and What to Do

    [https://arxiv.org/abs/2612.04199](https://arxiv.org/abs/2612.04199)

    提出了竞争事件模型（CEM）——一种面向不规则时间事件的自回归世界模型，通过为每种事件类型建模独立的潜在时间分布，使得训练后的模型能够在任意可实际执行的干预策略（决定做什么及何时做）下高效地模拟事件轨迹。

    

    在许多领域中，对包含时间因素的干预进行建模十分重要，例如医疗保健中的治疗和金融中的交易。然而，标准的下一个词元预测器（通常由Transformer实现）并不能自然地支持改变特定未来事件的发生时间。我们提出了竞争事件模型（Competing Event Models, CEMs），这是一类针对不规则时间中事件的自回归世界模型：在观测数据上训练完成后，CEM可以在任何实际可执行的干预下模拟轨迹，即任何基于观测历史来决定“做什么”和“何时做”的策略。借鉴竞争风险（competing risks）文献的思想，CEM为每种事件类型的潜在发生时间建模独立的分布，其中最早被采样到的时间决定下一个发生的事件。这使得对时间进行干预变得简单直接且采样高效，并且通过适当的设计选择，CEM还可以对并发事件进行建模。我们在……

    arXiv:2612.04199v1 Announce Type: new  Abstract: Modeling interventions that include timing is important in many domains, such as treatments in healthcare and transactions in finance. However, standard next-token predictors, typically implemented using transformers, do not naturally support altering the timing of specific future events. We develop Competing Event Models (CEMs), autoregressive world models for events in irregular time: once trained on observational data, a CEM can simulate trajectories under any intervention that can be carried out in practice, i.e. any policy that decides what to do and when based on the observed history. Drawing from the competing risks literature, CEMs model independent distributions for latent times of each event type, where the earliest sampled time determines the next event. This makes interventions on timing straightforward and sampling efficient, and through appropriate design choices, CEMs also model concurrent events. We evaluate CEMs on a can
    
[^5]: 面向稀疏交叉群体的多群体公平分类的信息借用方法

    Information Borrowing for Multi-Group Fair Classification with Sparse Intersectional Groups

    [https://arxiv.org/abs/2612.04195](https://arxiv.org/abs/2612.04195)

    该论文提出MIB-Fair方法，通过利用敏感属性间的低阶交互在各群体之间借用信息，解决了多敏感属性公平分类中交叉群体样本稀疏和分类阈值协调困难这两大挑战。

    

    具有多个敏感属性的公平分类面临两个挑战：交叉群体可能包含过少的观测样本而无法进行可靠估计，同时在所有群体上实施公平性需要协调数量日益增多的分类阈值。我们在机会公平范围（Range Equity of Opportunity）下研究这些问题，该约束限制了各交叉群体之间真正阳性率（TPR）的最大差异。我们提出了面向公平分类的多群体信息借用方法（MIB-Fair），该方法利用敏感属性之间的低阶交互在各群体之间借用信息。我们开发了条件类概率的联合估计器，以及一个利用来自其他群体的正校准观测数据的合成TPR估计器。在供体群体满足秩条件下，该估计器甚至可以应用于没有正校准观测数据的群体。我们进一步建立了一个等价的共同区间形式（摘要在此处截断）

    arXiv:2612.04195v1 Announce Type: cross  Abstract: Fair classification with multiple sensitive attributes faces two challenges: intersectional groups may contain too few observations for reliable estimation, while enforcing fairness across all groups requires coordinating an increasing number of classification thresholds. We study these problems under Range Equity of Opportunity, which constrains the maximum difference in true positive rates (TPRs) across intersectional groups. We propose Multi-Group Information Borrowing for Fair Classification (MIB-Fair), which exploits low-order interactions among sensitive attributes to borrow information across groups. We develop a joint estimator of conditional class probabilities and a synthetic TPR estimator that uses positive calibration observations from other groups. Under a rank condition on the donor groups, the latter applies even to groups with no positive calibration observations. We further establish an equivalent common-interval formu
    
[^6]: 基于非贝叶斯变分目标的小集合非线性数据同化

    Nonlinear Data Assimilation with Small Ensembles via a Non-Bayesian Variational Objective

    [https://arxiv.org/abs/2612.04120](https://arxiv.org/abs/2612.04120)

    该论文提出用平方能量距离替代KL散度构建非贝叶斯变分目标，使小集合条件下的高维非线性数据同化无需重建预报密度或分数即可获得适定且对扰动稳定的分析算子。

    

    序列数据同化通过结合模型预报与部分、含噪声的观测来估计不断演化的动力学状态。在基于集合的方法中，标准贝叶斯滤波可以被表述为最小化期望观测负对数似然，并以到预报先验的KL散度作为正则化项。然而，在高维且小集合的情形下，预报信息只能通过有限数量的样本获得，这些样本通常不足以可靠地重建预报密度或分数。我们通过用直接针对经验预报测度度量的平方能量距离（ED）替换KL散度来解决这一问题。所得的非贝叶斯变分目标无需先验密度或分数重建，是适定的，允许分析质量分布超出预报支撑范围，并且所产生的分析算子在预报扰动下是非扩张的。

    arXiv:2612.04120v1 Announce Type: cross  Abstract: Sequential data assimilation estimates evolving dynamical states by combining model forecasts with partial, noisy observations. In ensemble-based methods, standard Bayesian filtering can be cast as minimizing the expected observational negative log-likelihood regularized by the Kullback--Leibler (KL) divergence to the forecast prior. However, in high-dimensional regimes with small ensembles, forecast information is available only through a limited number of samples, which are often insufficient to reliably reconstruct a forecast density or score. We resolve this issue by replacing the KL divergence with the squared energy distance (ED) measured directly against the empirical forecast measure. Requiring no prior density or score reconstruction, the resulting non-Bayesian variational objective is well-posed, permits analysis mass beyond the forecast support, and yields an analysis operator that is non-expansive under forecast perturbatio
    
[^7]: 离散观测随机微分方程的低方差重要性采样

    Low-Variance Importance Sampling for Discretely Observed Stochastic Differential Equations

    [https://arxiv.org/abs/2612.04057](https://arxiv.org/abs/2612.04057)

    该论文在指数弧族框架中系统比较了训练Doob h-变换的各类变分目标，揭示了提议端目标易漏掉分布众数、后验端目标方差偏高的失败模式，并提出加权对数方差目标来实现低方差的重要性采样。

    

    我们研究了如何训练Doob h-变换的神经网络逼近器，将其作为连续-离散状态空间模型（CD-SSMs）中重要性采样的提议分布。文献中已存在若干理想化的变分训练目标，它们以后验作为最优解，用于刻画Doob漂移。然而，这些目标的可实施版本在提议分布质量方面的表现尚不明确。为此，我们将代表性的目标组织在一个指数弧族中，并对其性能进行基准测试。比较结果显示出不同的失败模式：提议端目标存在遗漏分布众数的风险，而后验端目标则往往产生方差较高的估计量。受这一权衡的启发，我们引入了加权对数方差目标，它同时惩罚提议分布和后验测度下的对数权重变异性，并在指数弧框架内自然产生。该方法能产生低方差的估计量。

    arXiv:2612.04057v1 Announce Type: cross  Abstract: We study how to train neural approximators of Doob's $h$-transform as proposals for importance sampling in continuous-discrete state-space models (CD-SSMs). Several idealized variational training objectives that admit the posterior as an optimum exist in the literature for characterizing Doob's drift. However, it is less clear how their implementable versions perform in terms of proposal quality. We address this by organizing representative objectives within an exponential-arc family and benchmarking their performance. The comparison reveals distinct failure modes: proposal-side objectives risk missing distribution modes, while posterior-side objectives tend to give higher variance estimators. Motivated by this trade-off, we introduce the weighted log-variance objective, which penalizes log-weight variability under both proposal and posterior measures and arises naturally within the exponential-arc framework. It produces low-variance e
    
[^8]: 大语言模型推理的序贯停止规则

    Sequential Stopping Rules for LLM Reasoning

    [https://arxiv.org/abs/2612.04034](https://arxiv.org/abs/2612.04034)

    该论文将LLM推理中“何时停止计算”的问题形式化为经典序贯分析中的检验问题，提出了基于Beta混合e-过程和Robbins拼接投注e-过程的停止规则框架，能在任意数据依赖的停止时间下精确控制第一类错误，其中后者达到速率最优的迭代对数定律边界O(√(n log log n))。

    

    大语言模型（LLM）的长上下文推理本质上是序贯证据累积过程：每增加一个样本、词元或推理步骤都会贡献信息，而当计算成本高昂时，决定何时停止便成为一个统计问题。现有的启发式方法（固定预算、置信度阈值、基于熵的提前退出）缺乏形式化保证。我们开发了一个基于经典序贯分析的框架，用于检验累积证据是否具有正向漂移，并通过Ville不等式确保在任意数据依赖的停止时间下第一类错误得到控制。我们研究了两个检验上鞅：一个是具有O(√(n log n))边界的Beta混合e-过程，另一个是达到迭代对数定律速率O(√(n log log n))的Robbins拼接投注e-过程。两者均提供精确的有限样本控制；后者在速率上是最优的（非常数意义上最优），其下界来自Wald（1945）、Farrell（1964）和Lai（1976）的经典工作。我们进一步将该框架实例化……

    arXiv:2612.04034v1 Announce Type: cross  Abstract: Long-context reasoning in large language models (LLMs) is sequential evidence accumulation: each added sample, token, or step contributes information, and when computation is costly, deciding when to stop is a statistical problem. Existing heuristics (fixed budgets, confidence thresholds, entropy-based early exit) lack formal guarantees. We develop a framework grounded in classical sequential analysis, testing whether accumulated evidence has positive drift, with Type I error controlled at any data-dependent stopping time via Ville's inequality. We study two test supermartingales: a Beta-mixture e-process, with an $O(\sqrt{n \log n})$ boundary, and a Robbins-stitched betting e-process, attaining the law-of-the-iterated-logarithm rate $O(\sqrt{n \log \log n})$. Both give exact finite-sample control; the latter is rate-optimal (not constant-optimal), the lower bound imported from Wald (1945), Farrell (1964), and Lai (1976). We instantiat
    
[^9]: 大语言模型中认识论控制的概率算子框架

    A probabilistic operator framework for epistemological control in large language models

    [https://arxiv.org/abs/2612.03993](https://arxiv.org/abs/2612.03993)

    该论文提出了一种基于概率算子的认识论控制框架，通过引入随机知识模型（SKM）来定义可容许的条件概率测度，并设计了认识概率神经网络（EPNN），以解决大语言模型即使经过概率校准仍可能违反物理、结构或领域特定约束的问题。

    

    大语言模型基于其输入条件生成语言表征。然而，其设计本身并不能确保所得的条件概率测度在认识论上是可容许的。概率校准解决的是预测不确定性问题，但即使是经过校准的分布也可能无法满足物理、结构或特定领域的约束。我们提出了一个基于概率算子的框架，用于生成系统内的认识论控制，其中我们引入了一个随机知识模型（SKM），利用选定的信息源来定义可容许的条件概率测度。我们提出了一种本质上随机的神经架构，称为认识概率神经网络（EPNN），并采用将观测目标的负对数似然与SKM交叉熵项相结合的准则进行训练。在总体层面，该准则拟合EPNN预测（原文在此处截断）

    arXiv:2612.03993v1 Announce Type: cross  Abstract: Large language models generate linguistic representations conditional on their input. Their design, however, does not by itself ensure that the resulting conditional probability measures are epistemologically admissible. Probabilistic calibration addresses predictive uncertainty, but even a calibrated distribution may fail to meet a physical, structural, or domain-specific constraint. We propose a framework based on probabilistic operators for epistemological control within generative systems, in which we introduce a stochastic knowledge model (SKM) that leverages selected sources to define admissible conditional probability measures. An intrinsically stochastic neural architecture, termed an Epistemic Probabilistic Neural Network (EPNN), is trained with a criterion that combines the negative log-likelihood of observed targets with an SKM cross-entropy term. At the population level, this criterion fits the EPNN family of predictive con
    
[^10]: 广义狄利克雷流匹配：一种应用于生物学与化学的离散数据生成模型

    Generalized Dirichlet Flow Matching. A Generative Model for Discrete Data Applied to Biology and Chemistry

    [https://arxiv.org/abs/2612.03943](https://arxiv.org/abs/2612.03943)

    该论文证明狄利克雷流匹配的精确条件流可简化为贝塔分位数映射，并提出了对任意步长均能保持逐位置路径边缘分布的免训练采样器和误差收缩校正采样器，从而改进了DNA序列设计与分子图生成等离散数据生成任务。

    

    狄利克雷流匹配通过在概率单纯形上积分向量场来生成离散数据。在有限步长下，这一过程会引入两种近似：条件流的欧拉离散化，以及对条件向量场在后验上的平均。本文证明这两种近似都不是必需的。精确的条件流可以简化为一个贝塔分位数映射，其求值速度比向量场更快，并且在向量场失效坍缩的情况下依然保持稳定。从后验中采样一个终点并向其传输，可以得到一个在真实后验下对任意步长都能保持逐位置路径边缘分布的采样器。该采样器属于一个无需训练的采样器双参数设计空间，该空间中还包含确定性传输映射和独立重采样，同时也包括一个可以在单纯形上收缩逐位置误差的校正采样器。在DNA序列设计与分子图生成任务上，（原文摘要至此中断）

    arXiv:2612.03943v1 Announce Type: new  Abstract: Dirichlet Flow Matching generates discrete data through integrating a vector field on the probability simplex. At finite step size, this incurs two approximations: an Euler discretization of the conditional flow and averaging conditional vector fields over the posterior. We show that neither is necessary. The exact conditional flow reduces to a Beta quantile map, which is faster to evaluate than the vector field and remains stable where the vector field collapses. Sampling an endpoint from the posterior and transporting toward it yields a sampler that preserves the per-position path marginals for any step size under the true posterior. This sampler belongs to a two-parameter design space of training-free samplers that also contains the deterministic transport map and the independent resampling. It also includes a corrector sampler on the simplex that contracts per-position errors. On DNA sequence design and molecular graph generation, a 
    
[^11]: 教师强制变体作为隐式正则化器：微扰分析及其在机会性教师强制中的应用

    Teacher Forcing Variants as Implicit Regularizers: A Perturbation Analysis with Application to Opportunistic Teacher Forcing

    [https://arxiv.org/abs/2612.03785](https://arxiv.org/abs/2612.03785)

    该论文通过微扰分析证明，各类教师强制变体（如计划采样、稀疏教师强制等）都可统一理解为纯教师强制损失加上一个惩罚局部预测误差的数据依赖二次正则化器，并据此应用于机会性教师强制方法。

    

    用于序列建模与动力系统重建的循环神经网络（RNN）最常采用教师强制进行训练，该方法易于优化，但存在暴露偏差问题：在推理时，模型必须基于自身预测自主运行，而这种运行模式在训练期间从未经历过。许多方法将教师强制与自主训练相结合，包括输入噪声训练、计划采样、真值与预测之间的插值、广义教师强制以及稀疏教师强制，但此前尚未有人以统一的形式比较这些方法所隐式优化的目标。我们提出了围绕教师强制轨迹的微扰分析，在传播误差的一阶线性化下保持平方损失精确，结果表明，在明确的假设条件下，这些变体均可被解读为纯教师强制损失加上一个惩罚局部预测误差的、依赖数据的二次正则化器。

    arXiv:2612.03785v1 Announce Type: new  Abstract: Recurrent neural networks (RNNs) for sequence modeling and dynamical system reconstruction are most commonly trained with teacher forcing (TF), which is easy to optimize but suffers from exposure bias: at inference time the model must run autonomously on its own predictions, a regime it never experienced during training. Many methods mix teacher-forced and autonomous training, including input-noise training, scheduled sampling, interpolation between ground truth and prediction, generalized teacher forcing, and sparse teacher forcing. What these methods implicitly optimize has not been compared in a common form. We present a perturbation analysis around the teacher-forced trajectory, linearized to first order in the propagated errors with the squared loss kept exact, showing that, under explicit assumptions, these variants can all be read as the pure TF loss plus a data-dependent quadratic regularizer that penalizes local prediction error
    
[^12]: 含冗余参数的基于模拟检验的朴素而诚实的临界值

    Naive and honest critical values for simulation-based tests with nuisance parameters

    [https://arxiv.org/abs/2612.03703](https://arxiv.org/abs/2612.03703)

    本文证明在有限模拟预算下，通过局部估计分位数并在冗余参数空间上取最大值得到的朴素临界值，其水平误差收敛于带抛物漂移的高斯场的最大值，均方误差阶的带宽会以不可忽略的概率违反名义水平，并据此给出使该朴素临界值“诚实”（大概率有效）所需的近邻数条件 $k=o(B^{2/(d+2)})$。

    

    含冗余参数的基于模拟的检验通常通过从一个模拟库中局部估计统计量在原假设下的分位数、并在冗余参数空间上取其最大值来进行校准。我们在有限模拟预算 $B$ 下研究这一校准步骤，并考察其在大概率意义下（对校准而言）的有效性。对于在间距与带宽成比例的评估格点上取核加权分位数和最近邻分位数的情形，该朴素临界值的重标定水平误差在设计给定的条件下收敛到带抛物漂移的高斯场的最大值，且任何均方误差阶的带宽都以有界远离零的概率违反名义水平。在最不利的边界点上，内点阶的带宽以趋于 1 的概率违反水平；在本文所处理的内点、顶点与面点类型处，只有 $k=o(B^{2/(d+2)})$ 个近邻才是安全的。在每个预算下，概……（摘要原文在此截断）

    arXiv:2612.03703v1 Announce Type: cross  Abstract: Simulation-based tests with nuisance parameters are often calibrated by estimating the null quantile of a statistic locally from a library of simulations and maximizing it over the nuisance space. We study this step at a finite simulation budget $B$ and ask for validity with high probability over calibrations. For kernel-weighted and nearest-neighbour quantiles on evaluation lattices whose spacing is proportional to the bandwidth, the rescaled size error of this naive critical value converges, conditionally on the design, to the maximum of a Gaussian field with parabolic drift, and every bandwidth of the mean-squared-error order violates the level with probability bounded away from zero. At a least favourable point on the boundary, a bandwidth of the interior order violates it with probability tending to one; only $k=o(B^{2/(d+2)})$ neighbours are safe at interior, vertex and face points of the types we treat. At every budget, the prob
    
[^13]: 认证逆特征归因

    Certified Inverse Feature Attribution

    [https://arxiv.org/abs/2612.03657](https://arxiv.org/abs/2612.03657)

    本文提出认证逆特征归因（CIFA）方法，首次对与观测行为一致的所有奖励函数进行可认证的特征归因，利用同时置信区间保证归因符号的正确性。

    

    逆强化学习（IRL）从演示数据中恢复奖励函数，而特征归因方法则识别驱动专家行为的特征。由于拟合同样演示数据的奖励函数可能产生相互矛盾的特征归因，解释其中某一个奖励函数实际上解释的是求解器的选择而非专家本身。我们提出了认证逆特征归因（CIFA），它能够解释所有与观察到的行为相一致的奖励函数。基于逆动作价值迭代（IAVI），CIFA确定哪些归因能够被数据所识别，并通过同时置信区间对其符号进行认证。这些保证在已知动力学、平稳的Boltzmann理性专家以及仅依赖状态的奖励函数的条件下成立。在240个表格环境中，CIFA认证了225,600个归因符号中的41,272个，且无一错误，而一个不进行弃权的似然基线方法最多会将13%的符号判断错误。在来自迷宫中真实小鼠的数据上，CIFA……

    arXiv:2612.03657v1 Announce Type: new  Abstract: Inverse Reinforcement Learning (IRL) recovers a reward function from demonstrations, and feature attribution approaches identify the features driving expert behaviour. As reward functions that fit the same demonstrations can have contradictory attributions, explaining one of them explains a solver choice rather than the expert. We introduce Certified Inverse Feature Attribution (CIFA), which explains all reward functions consistent with observed behaviour. Building on Inverse Action-Value Iteration (IAVI), it determines which attributions the data identify and certifies their signs with simultaneous confidence intervals. Guarantees hold under known dynamics and a stationary Boltzmann-rational expert with state-only reward. In 240 tabular environments, CIFA certified 41,272 of 225,600 attribution signs with none wrong, whereas a likelihood baseline without abstention gets up to 13% of signs wrong. On real data from mice in a labyrinth, CI
    
[^14]: 基于预算可行随机策略与可靠强化学习的动态补贴分配

    Dynamic Subsidy Allocation with Budget-Feasible Stochastic Policies and Reliable Reinforcement Learning

    [https://arxiv.org/abs/2612.03654](https://arxiv.org/abs/2612.03654)

    提出了SAC-SA框架——通过储备门控Beta-Dirichlet演员将补贴决策分解为“花多少”与“分配到哪”两部分，在共享预算约束下从构造上保证动作可行，实现了可靠强化学习驱动的动态补贴分配。

    

    在线市场平台日益依赖补贴分配作为调节市场动态、激励参与和提升服务效率的关键机制。在网约车平台中，将共享的补贴预算分配到异构的城市和时间段需要序贯决策，当前的激励措施既影响即时的市场结果，也影响未来的资源可用性。这类决策极具挑战性，因为大规模在线实验成本高昂，且现有的强化学习方法可能需要额外的约束处理，或依赖不准确的模拟器预测。我们提出了SAC-SA，一个在共享预算约束下进行动态补贴分配的可靠强化学习框架。SAC-SA引入了一种储备门控的Beta-Dirichlet演员，将每个补贴决策分解为“花多少预算”和“在哪里分配”两部分，通过构造直接生成可行动作而无需额外……（原文摘要在此处截断）

    arXiv:2612.03654v1 Announce Type: new  Abstract: Online marketplaces increasingly rely on subsidy allocation as a key mechanism to regulate marketplace dynamics, stimulate participation, and improve service efficiency. In ride-hailing platforms, allocating a shared subsidy budget across heterogeneous cities and time periods requires sequential decisions, where current incentives affect both immediate marketplace outcomes and future resource availability. Such decisions are challenging because large-scale online experimentation is costly and existing reinforcement learning methods may require additional constraint handling or exploit inaccurate simulator predictions. We propose SAC-SA, a reliable reinforcement learning framework for dynamic subsidy allocation under shared budget constraints. SAC-SA introduces a reserve-gated Beta-Dirichlet actor that decomposes each subsidy decision into how much budget to spend and where to allocate it, generating feasible actions by construction witho
    
[^15]: 具有未知马尔可夫动力学的Restless多臂老虎机中的短视策略学习

    Learning the Myopic Policy in Restless Bandits with Unknown Markovian Dynamics

    [https://arxiv.org/abs/2612.03635](https://arxiv.org/abs/2612.03635)

    本文针对臂的马尔可夫动力学未知的Restless多臂老虎机问题，突破了传统弱遗憾基准，首次建立了以动态且依赖信念的短视策略为核心的学习框架。

    

    我们研究restless多臂老虎机（RMAB）问题，其中玩家在每个时刻从K个臂中选择一个，观察其状态并获得奖励，而所有臂都按照未知的马尔可夫动力学进行演化。这类问题已被应用于多种场景，包括具有时变信道的频谱接入、不可靠链路上客户端选择的联邦学习，以及用户偏好不断变化的推荐系统。即使在臂的动力学已知的情况下，求解RMAB问题在数学上也是难以处理的，这使得未知动力学设定下的问题更具挑战性。现有的针对未知动力学的方法通常采用较弱的遗憾基准，即将性能与事后选出的最优固定臂进行比较。在本工作中，我们超越了传统的弱遗憾框架，建立了一个以短视策略为核心的学习框架——短视策略是一种动态的、依赖信念的策略。我们…

    arXiv:2612.03635v1 Announce Type: new  Abstract: We study the restless multi-armed bandit (RMAB) problem, where at each time a player chooses one of K arms, observes its state, and receives a reward, while all arms evolve according to unknown Markovian dynamics. This problem class has been applied to a variety of problems, including spectrum access with time-varying channels, federated learning with client selection over unreliable links, and recommendation systems with evolving user preferences. Solving the RMAB problem is mathematically intractable even when the arm dynamics are known, making it particularly challenging in the unknown dynamics setting. Existing approaches for unknown dynamics typically employ weak regret benchmarks, comparing performance against the best fixed arm selected in hindsight.   In this work, we move beyond the conventional weak regret framework by establishing a learning framework centered on the myopic policy, a dynamic, belief-dependent strategy. We intr
    
[^16]: KPG：卡尔曼策略梯度

    KPG: Kalman Policy Gradient

    [https://arxiv.org/abs/2612.03626](https://arxiv.org/abs/2612.03626)

    提出卡尔曼策略梯度（KPG）算法，通过卡尔曼滤波递推将策略更新转化为递归状态估计问题，在无需显式矩阵求逆的情况下实现与自然策略梯度（NPG）数学等价的更新方向，并证明了其达到NPG水平的收敛速率与样本复杂度保证，比原始PG提升一个数量级。

    

    我们提出了卡尔曼策略梯度（Kalman Policy Gradient, KPG），这是一种新颖的策略优化算法，它将策略更新表述为一个递归状态估计问题。通过利用卡尔曼滤波递推，KPG无需显式矩阵求逆即可持续维护逆预条件子矩阵的运行估计。我们严格证明了由此得到的更新在数学上等价于自然策略梯度（Natural Policy Gradient, NPG）方向。在理论方面，我们建立了平稳收敛保证，达到ε-平稳点的样本复杂度为 $\mathcal{O}(\varepsilon^{-2})$，这与PG和NPG方法的标准速率相匹配。此外，在标准正则性假设下，我们提供了全局收敛保证，样本复杂度为 $\mathcal{O}(\varepsilon^{-3})$，与NPG相当，并且比原始PG提高了一个数量级。在实证方面，我们在多样化的（一组任务上）对KPG进行了评估。

    arXiv:2612.03626v1 Announce Type: cross  Abstract: We introduce \textbf{Kalman Policy Gradient (KPG)}, a novel policy optimization algorithm that formulates policy updates as a recursive state estimation problem. By leveraging the Kalman filtering recursion, KPG maintains a running estimate of the inverse preconditioner matrix without explicit matrix inversion. We prove rigorously that the resulting updates are mathematically equivalent to the Natural Policy Gradient (NPG) direction. On the theoretical side, we establish stationary convergence guarantees with a sample complexity of $\mathcal{O}(\varepsilon^{-2})$ to reach an $\varepsilon$-stationary point, which matches standard rates for both PG and NPG methods. Furthermore, under standard regularity assumptions, we provide global convergence guarantees with a sample complexity of $\mathcal{O}(\varepsilon^{-3})$, which matches NPG and improves over vanilla PG by one order of magnitude. Empirically, we evaluate KPG on a diverse set of 
    
[^17]: 面向上下文组合优化的连续潜空间扩散模型

    Diffusion on a Continuous Latent Space for Contextual Combinatorial Optimization

    [https://arxiv.org/abs/2612.03562](https://arxiv.org/abs/2612.03562)

    该论文提出在MILP成本向量的连续潜空间上学习条件吉布斯分布，并通过条件去噪扩散概率模型摊销随机定位蒙特卡洛采样过程，从而高效生成上下文随机组合优化问题的多样化高质量可行解。

    

    我们研究为上下文随机组合优化（CO）问题生成多样化、高质量解的问题。与决策聚焦学习（DFL）和组合优化增强机器学习（COAML）类似，我们在标准混合整数线性规划（MILP）形式的成本向量所构成的连续潜空间中工作，并将可行性保证委托给精确的组合优化求解器（oracle）。这些方法预测单一成本向量，因此只能承诺单一决策；而我们学习成本向量上的条件分布（此处为吉布斯分布），其每次采样都可被解码为一个可行的组合优化解。我们通过随机定位蒙特卡洛方案从该目标分布获取训练样本，并使用条件去噪扩散概率模型（DDPM）对该采样过程进行摊销，从而将推理成本降低到仅需几次前向传播和单次求解器调用。虽然单一……

    arXiv:2612.03562v1 Announce Type: cross  Abstract: We study the problem of generating diverse, high-quality solutions for contextual stochastic combinatorial optimization (CO) problems. Like decision-focused learning (DFL) and combinatorial optimization augmented machine learning (COAML), we work in the continuous latent space of cost vectors of a canonical Mixed Integer Linear Programming (MILP) formulation, and delegate feasibility to an exact CO oracle. Where these approaches predict a single cost vector, and therefore commit to a single decision, we learn a conditional distribution over cost vectors, here a Gibbs distribution, each draw of which is decoded into a feasible combinatorial solution. We obtain training samples from this target via a stochastic-localization Monte Carlo scheme, whose sampling process we amortize with a conditional Denoising Diffusion Probabilistic Model (DDPM), reducing inference cost to a handful of forward passes and a single oracle call. While a single
    
[^18]: 基于1-Lipschitz网络的万能逼近：向量值情形

    Universal Approximation by 1-Lipschitz Networks: The Vector-Valued Case

    [https://arxiv.org/abs/2612.03560](https://arxiv.org/abs/2612.03560)

    该论文提出了一个通用构造性框架，基于显式Kirszbraun延拓定理推导出四个充分条件，证明向量值1-Lipschitz网络在显式可实施的欧几里得Lipschitz约束下能够对向量值1-Lipschitz函数类实现万能逼近。

    

    Lipschitz约束控制着神经网络对输入扰动的敏感性，在鲁棒学习和逆问题中起着重要作用。一个自然的问题是：这些网络在保持Lipschitz界的同时能够逼近哪些函数。虽然万能逼近性已在若干标量值的1-Lipschitz架构中得到建立，但向量值情形仍然具有挑战性。事实上，分别逼近各个输出分量通常无法保持欧几里得1-Lipschitz约束。在本工作中，我们开发了一个通用的构造性框架，用于在可显式实施的欧几里得Lipschitz约束下对向量值1-Lipschitz函数进行万能逼近。我们推导出四个充分条件，在这些条件下，一族1-Lipschitz映射在向量值1-Lipschitz函数类中是稠密的。我们的证明建立在显式的Kirszbraun延拓定理之上，这使我们能够……

    arXiv:2612.03560v1 Announce Type: new  Abstract: Lipschitz constraints control the sensitivity of neural networks to input perturbations and play an important role in robust learning and inverse problems. A natural question is which functions these networks can approximate while preserving the Lipschitz bound. While universal approximation has been established for several scalar-valued $1$-Lipschitz architectures, the vector-valued case remains challenging. Indeed, approximating the output components separately generally fails to preserve the Euclidean $1$-Lipschitz constraint. In this work, we develop a general constructive framework for universal approximation of vector-valued $1$-Lipschitz functions under explicitly enforceable Euclidean Lipschitz constraints. We derive four sufficient conditions under which a family of $1$-Lipschitz maps is dense in the class of vector-valued $1$-Lipschitz functions. Our proof builds on an explicit Kirszbraun extension theorem, which allows us to r
    
[^19]: 隐形适配器：时间序列领域自适应中的直推式标准化

    The Hidden Adapter: Transductive Standardisation in Time Series Domain Adaptation

    [https://arxiv.org/abs/2612.03549](https://arxiv.org/abs/2612.03549)

    该研究揭示了 AdaTime 等时间序列领域自适应基准中隐藏的“直推式标准化”预处理惯例——用无标签测试集自身的均值和标准差来标准化测试数据——这一被忽视的细节本身就带来4.8-15.0分的宏F1提升，是当前领域自适应方法评测结果的重要组成部分。

    

    arXiv:2612.03549v1 公告类型：新论文 摘要：在某人、某设备或某运行条件下训练的时间序列分类器，在另一个人、设备或条件下往往表现更差。领域自适应可以解决这个问题，但其实测收益取决于输入数据的准备方式。本研究考察了已发布的 AdaTime 基准及相关实现中的一种预处理惯例：每个测试文件都使用其自身的均值和标准差进行标准化。这些统计量利用了整个无标签测试集，即使模型仅在源数据上训练也是如此。仅改变输入统计量，就能在四个数据集上将平均宏F1（类别平均F1分数）提升4.8-15.0个点。相反，用源数据训练集的统计量替换测试统计量，则会使分数下降6.1-14.8个点（每个数据集对四种自适应方法取平均）。在一个单独的无标签目标数据划分上进行校准，所得的平均分数接近使用完整测试集时的结果。随机偏移增强……（摘要截断）

    arXiv:2612.03549v1 Announce Type: new  Abstract: A classifier trained on time series from one person, device or operating condition often performs worse on another. Domain adaptation addresses this problem, but its measured benefit depends on how the input data are prepared. This study examines a preprocessing convention in the released AdaTime benchmark and related implementations: each test file is standardised using its own mean and standard deviation. These statistics use the entire unlabelled test set, even when the model is trained only on source data. Changing only the input statistics raises mean macro-F1 (the class-averaged F1 score) by 4.8-15.0 points across four datasets. Conversely, replacing test statistics with source training statistics reduces scores by 6.1-14.8 points, averaged over four adaptation methods per dataset. Calibration on a separate unlabelled target split produces mean scores close to those obtained with the complete test set. Random offset augmentation du
    
[^20]: 面向Nambu-Poisson动力学的结构保持神经网络

    Structure Preserving Neural Networks for Nambu-Poisson Dynamics

    [https://arxiv.org/abs/2612.03527](https://arxiv.org/abs/2612.03527)

    该论文提出了一个从状态-速度数据中学习正则Nambu-Poisson结构的神经网络框架，通过利用正则Nambu张量的局部典范形式，将结构保持神经网络从二元泊松括号与单哈密顿量推广到多哈密顿量生成的n元Nambu括号动力学。

    

    Nambu力学是哈密顿动力学的一种推广，其中二元泊松括号被一个由 n-1 个哈密顿量同时生成的 n 元反对称括号所取代。这为具有多个首次积分的保守系统（包括刚体运动以及约束在不变水平集上的动力学）提供了一种自然的几何语言。近年来已有大量研究工作为哈密顿系统和泊松系统构建了几何结构保持的神经架构，然而这些方法仍然局限于二元括号结构和单个哈密顿量。在本工作中，我们引入了一个神经框架，用于从一般坐标系下的状态-速度数据中学习正则Nambu-Poisson结构。直接在架构层面强制满足Nambu括号的定义恒等式十分困难；我们通过利用正则Nambu张量容许一个可约化为……的局部典范形式这一事实来规避该难题。（注：原文摘要在此处被截断）

    arXiv:2612.03527v1 Announce Type: new  Abstract: Nambu mechanics is a generalisation of Hamiltonian dynamics in which the binary Poisson bracket is replaced by an $n$-ary antisymmetric bracket generated by $n-1$ Hamiltonians simultaneously. This provides a natural geometric language for conservative systems with multiple first integrals, including rigid-body motion, and dynamics constrained to invariant level sets. Substantial recent work has produced geometric-structure-preserving neural architectures for Hamiltonian and Poisson systems. These methods, however, remain confined to binary bracket structures and single Hamiltonians. In this work, we introduce a neural framework for learning regular Nambu-Poisson structures from state-velocity data in general coordinate systems. Enforcing the defining identities of a Nambu bracket directly at the architecture level is difficult; we sidestep this by exploiting the fact that regular Nambu tensors admit a local canonical form reducible to a 
    
[^21]: TaskKernel-GNN：面向科学动力学的自适应任务核图神经网络

    TaskKernel-GNN: Adaptive Task-Kernel Graph Neural Networks for Scientific Dynamics

    [https://arxiv.org/abs/2612.03404](https://arxiv.org/abs/2612.03404)

    提出TaskKernel-GNN，将已知的物理机制表示为参数化任务核并辅以神经核补偿未知动力学，通过独立的混合权重分离节点间交互与局部响应，在反应–扩散PDE、心脏电生理和分子能量力预测等科学计算任务上优于最强基线。

    

    科学动力系统通常包含部分已知的机制，例如扩散、局部反应和粒子相互作用，而它们的相对贡献以及未被建模的成分必须从数据中学习。我们提出TaskKernel-GNN，它将已知的局部机制表示为参数化的候选任务核，并引入神经核来补偿先验库之外的动力学。模型为消息生成和节点更新分别学习独立的混合权重，从而将节点间的相互作用与局部响应分离。候选解析核使用从训练数据估计的固定均方根尺度进行校准。我们在二维反应–扩散动力学、三维心脏电生理学以及分子能量与力预测任务上评估了该模型。在同分布的PDEBench测试中，相对于每个结构指标下最强的基线，TaskKernel-GNN降低了偏差（原文在此处截断）

    arXiv:2612.03404v1 Announce Type: new  Abstract: Scientific dynamical systems often contain mechanisms that are partly known, such as diffusion, local reactions, and particle interactions, while their relative contributions and unmodeled components must be learned from data. We propose TaskKernel-GNN, which represents known local mechanisms as parameterized candidate task kernels and adds neural kernels to compensate for dynamics outside the prior library. Independent mixture weights are learned for message generation and node update, separating inter-node interactions from local responses. Candidate analytical kernels are calibrated using fixed root-mean-square scales estimated from training data. We evaluate the model on two-dimensional reaction--diffusion dynamics, three-dimensional cardiac electrophysiology, and molecular energy and force prediction. In the in-distribution PDEBench test, relative to the strongest baseline for each structural metric, TaskKernel-GNN reduces the devia
    
[^22]: 同一种群个体替换的回溯效应

    Backtracking Effects for Same Population Individual Replacement

    [https://arxiv.org/abs/2612.03328](https://arxiv.org/abs/2612.03328)

    该论文通过混合系数 $s$ 刻画同一种群中个体替换的回溯效应，证明总效应和直接效应是关联性量而间接效应额外涉及反事实中介变量，并将分析扩展至回溯种群效应以及将 $s$ 作为敏感性参数两个方向。

    

    回溯直接效应、间接效应和总效应依赖于一个回溯条件分布，该分布规定了个体的外生状态如何变化。我们研究了恒等映射与从种群中新鲜独立抽取的混合，其中混合系数为 $s$。我们研究了 $s$ 如何进入每种效应，并证明总效应和直接效应是关联性量，而间接效应还额外涉及反事实中介变量。随后，我们将分析扩展到两个方向：回溯种群效应，以及将 $s$ 作为敏感性参数的处理。

    arXiv:2612.03328v1 Announce Type: cross  Abstract: Backtracking direct, indirect and total effects depend on a backtracking conditional distribution that specifies how the exogenous state of an individual changes. We study the mixture of the identity and of a fresh independent draw from the population, with mixing coefficient $s$. We study how $s$ enters each effect, and show that the total and direct effects are associational quantities, whereas the indirect effect additionally involves the counterfactual mediator. We then extend the analysis in two directions: the backtracking population effects, and the treatment of $s$ as a sensitivity parameter.
    
[^23]: 通过策略偏移引导的谱对齐合并RLVR训练的专家模型

    Merging RLVR-Trained Experts via Policy-Shift-Guided Spectral Alignment

    [https://arxiv.org/abs/2612.03299](https://arxiv.org/abs/2612.03299)

    该论文提出了PSA框架，通过策略偏移加权的谱对齐方法，将多个经可验证奖励强化学习（RLVR）独立训练的专家模型在无需联合重训的情况下合并为单一模型，同时有效保留RLVR获得的推理能力。

    

    我们提出了策略偏移引导的谱对齐（PSA），这是一种新颖的模型合并框架，用于合并通过可验证奖励的强化学习（RLVR）独立进行后训练的专家模型。该方法能够在无需联合重新训练的情况下，将这些专家模型整合为单一模型。我们首先证明了现有的合并方法无法保留RLVR所获得的行为，因为它们会在专家与基础模型产生分歧的词元位置上衰减专家与基础模型之间的对数概率偏移。为解决这一局限，PSA制定了一个低秩投影目标，沿推理展开轨迹保留层输出，从而识别在推理关键词元处活跃的专家子空间。具体而言，PSA利用词元级别的对数概率差异构建策略偏移加权的Gram矩阵，并使用该矩阵指导每个专家更新的低秩截断。此外，PSA还对跨专家的截断基进行极化正交化处理，以减少专家之间的冲突。

    arXiv:2612.03299v1 Announce Type: new  Abstract: We propose Policy-Shift-Guided Spectral Alignment (PSA), a novel model-merging framework for experts independently post-trained using reinforcement learning with verifiable rewards (RLVR). It consolidates these experts into a single model without joint retraining. We first show that existing merging methods fail to preserve RLVR-acquired behaviors by attenuating expert-base log-probability shifts at token positions where an expert diverges from the base model. To address this limitation, PSA formulates a low-rank projection objective that preserves layer outputs along rollout trajectories, identifying expert subspaces active at reasoning-pivotal tokens. Specifically, it constructs a policy-shift-weighted Gram matrix using token-level log-probability differences and uses this matrix to guide the low-rank truncation of each expert update. PSA also polar-orthogonalizes the truncated bases across experts to reduce cross-expert conflict and r
    
[^24]: 高斯混合模型中潜在恢复的几何学

    The Geometry of Latent Recovery in Gaussian Admixture Models

    [https://arxiv.org/abs/2612.03267](https://arxiv.org/abs/2612.03267)

    本文推导了确定性反向不等式，将文档分布差异与主题位置和Dirichlet参数的估计误差联系起来，并证明分离指数取决于最大趋近主题聚类的大小而非主题总数。

    

    高斯混合模型提供了一个灵活的框架，通过共享的潜在主题和文档特定的混合比例来表示分组观测数据。然而，当高斯主题几乎重合时，对文档分布的准确估计并不一定能保证对底层潜在参数的准确恢复。这促使我们研究文档长度、独立文档数量和主题分离度如何共同决定潜在参数的恢复。我们的主要贡献是推导出确定性的反向不等式，将文档分布之间的差异与主题位置和Dirichlet参数的估计误差联系起来。对于具有单位协方差矩阵的多变量高斯混合模型，我们证明分离指数取决于相互趋近主题的最大聚类大小，而非主题的总数。结合匹配的极小极大下界，

    arXiv:2612.03267v1 Announce Type: cross  Abstract: Gaussian admixture models provide a flexible framework for representing grouped observations through shared latent topics and document-specific mixing proportions. However, when Gaussian topics nearly coincide, accurate estimation of document distributions does not necessarily guarantee accurate recovery of the underlying latent parameters. This motivates us to investigate how document length, the number of independent documents, and topic separation jointly govern latent parameter recovery. Our main contribution is to derive deterministic inverse inequalities that relate discrepancies between document distributions to estimation errors in topic locations and Dirichlet parameters. For multivariate Gaussian admixtures with an identity covariance matrix, we show that the separation exponents depend on the size of the largest cluster of approaching topics rather than the total number of topics. Together with matching minimax lower bounds,
    
[^25]: 比较图上Bradley-Terry回归的插值与可分性阈值

    Interpolation and Separability Thresholds of Bradley-Terry Regression on Comparison Graphs

    [https://arxiv.org/abs/2612.03258](https://arxiv.org/abs/2612.03258)

    该论文将成对比较数据表示为图，并证明Bradley-Terry回归的插值与可分性阈值由比较图的秩（即独立分数差值的数量）决定，而非传统的样本数量。

    

    固定特征上的Bradley-Terry头部被拟合于排名和奖励建模中的成对比较数据。对于线性模型，经典理论预测了两个阈值：当参数数量达到样本数量时，未正则化拟合的测试误差达到峰值；当参数与样本之比超过某个临界比率时，逻辑回归的最大似然估计不再存在。而对于比较数据，样本数量并不明确。我们将比较数据集表示为一个图：项目作为节点，比较作为边。由于一次比较只揭示两个分数之间的差值，而差值沿路径可以累加，因此真正起作用的是独立差值的数量，即该图的秩。对于高斯特征和随机投影特征，我们证明：使用软标签时，未正则化头部的期望测试损失恰好在其参数数量等于该秩时发散；使用单次投票时，该阈值同样如此。

    arXiv:2612.03258v1 Announce Type: new  Abstract: Bradley-Terry heads on fixed features are fitted to pairwise comparisons in ranking and in reward modeling. For linear models, classical theory predicts two thresholds: the test error of the unregularized fit peaks when the number of parameters reaches the number of samples, and the logistic maximum-likelihood estimate ceases to exist beyond a critical ratio of parameters to samples. For comparison data, the number of samples is unclear. We represent a comparison dataset as a graph, with the items as nodes and the comparisons as edges. A comparison reveals only the difference of two scores, and differences add along paths, so what counts is the number of independent differences, which is the rank of this graph. For Gaussian and randomly projected features, we prove that with soft labels the expected test loss of the unregularized head diverges exactly when its number of parameters equals this rank. With single votes, the threshold also d
    
[^26]: 一种寻找优质假设的好方法

    A Good Way to Find Good Hypotheses

    [https://arxiv.org/abs/2612.03066](https://arxiv.org/abs/2612.03066)

    本文研究假设选择问题，系统梳理了本真学习（近似因子3）、混合假设（因子3-2/n）与非本真学习（因子2）三种设置下的最优近似因子及其样本复杂度 $\tilde{\Theta}(\varepsilon^{-2}\log(n/\delta))$。

    

    在假设选择问题中，我们给定对一个有限已知假设集合 $\mathcal{H}=\{h_1,\ldots,h_n\}$ 的采样和密度访问权限，以及来自未知分布 $p$ 的样本，所有这些都定义在一个可能无限的定义域 $\mathcal{X}$ 上。目标是输出一个分布 $q$，使其与 $p$ 的全变差距离可与 $\mathcal{H}$ 中最优假设的距离相媲美，同时最小化从 $p$ 中使用的样本数量：令 $\mathsf{OPT}=\min_i\mathrm{TV}(p, h_i)$，我们寻求以至少 $1-\delta$ 的概率满足保证 $\mathrm{TV}(p,q)\le C\cdot\mathsf{OPT}+\varepsilon$。已知最优近似因子为：当 $q \in \mathcal{H}$（本真学习）时为 $3$，当 $q$ 是假设的混合分布时为 $3-2/n$，当 $q$ 不受约束（非本真学习）时为 $2$，且所有情形都需要 $\tilde{\Theta}(\varepsilon^{-2}\log(n/\delta))$ 个来自 $p$ 的样本。算法的计算效率……

    arXiv:2612.03066v1 Announce Type: cross  Abstract: In the hypothesis selection problem, we are given sample and density access to a finite set of known hypotheses $\mathcal{H}=\{h_1,\ldots,h_n\}$, and samples from an unknown distribution $p$, all over a possibly infinite domain $\mathcal{X}$. The goal is to output a distribution $q$ whose total variation distance to $p$ is comparable to that of the best hypothesis in $\mathcal{H}$, while minimizing the number of samples used from $p$: letting $\mathsf{OPT}=\min_i\mathrm{TV}(p, h_i)$, we seek a guarantee of $\mathrm{TV}(p,q)\le C\cdot\mathsf{OPT}+\varepsilon$ with probability at least $1-\delta$.   It is known that the optimal approximation factors are $3$ when $q \in \mathcal{H}$ (proper), $3-2/n$ when $q$ is a mixture of the hypotheses, and $2$ when $q$ is unconstrained (improper) \cite{BousquetKS19, aamand26a}, all with $\tilde{\Theta}(\varepsilon^{-2}\log(n/\delta))$ samples required from $p$. The computational efficiency of algorit
    
[^27]: 增强费希尔决策树

    Augmenting Fisher's decision tree

    [https://arxiv.org/abs/2612.02905](https://arxiv.org/abs/2612.02905)

    通过最小二乘方向及其残差改进费希尔决策树以显式处理奇异矩阵，取得了统计学显著的效果提升，并将该方法扩展至多类别问题。

    

    通过使用最小二乘方向及其残差，对费希尔决策树进行了改进，使其能够显式地处理奇异矩阵。数值测试表明该改进具有统计学显著的效果提升。此外，论文还提出了向多类别问题的扩展方法，并证明了其有效性。

    arXiv:2612.02905v1 Announce Type: cross  Abstract: Fisher's decision tree is altered to explicitly handle singular matrices by using a least squares direction and its residual. Numerical testing shows a statistically significant improvement. An extension to multiple classes is proposed and shown   to be effective.
    
[^28]: 基于Bellman锐度条件的平均奖励MDP最优无模型学习

    Optimal Model-Free Learning in Average-Reward MDPs via Bellman Sharpness

    [https://arxiv.org/abs/2612.02786](https://arxiv.org/abs/2612.02786)

    本文提出基于Bellman锐度条件的无模型算法，以最优的样本复杂度（由最优Bellman解跨度与条件数κ刻画）和仅O(SA)的空间解决平均奖励MDP的策略学习问题，并为均匀混合时间有界的MDP类首次实现了极小极大最优的无模型算法。

    

    我们研究了在具有生成模型的平均奖励马尔可夫决策过程（MDP）中的无模型策略学习问题。我们的算法使用 $\tilde{O} \big(SA\big[(\|h^{\star}\|_{\mathrm{span}}+1)\varepsilon^{-2} + \kappa^{2}\varepsilon^{-1}\big]\big)$ 个样本和 $O(SA)$ 的空间找到 $\varepsilon$-最优策略，其中 $\|{h^\star}\|_{\mathrm{span}}$ 是最优Bellman解的跨度，$S$ 和 $A$ 分别是状态空间和动作空间的大小。这里的 $\kappa$ 是出现在Bellman锐度条件中的条件数，该条件利用Bellman残差来界定到Bellman解集的距离。我们证明了Bellman锐度与许多常见的MDP复杂度度量相关联。对于均匀混合时间以 $t_{\mathrm{unif}}$ 为界的MDP，我们有 $\kappa \leq O(t_{\mathrm{unif}})$，当 $\varepsilon \leq t_{\mathrm{unif}}^{-1}$ 时，这为这一被广泛研究的MDP类别提供了首个极小极大最优的无模型算法。我们进一步证明 $\kappa$ 被一个统一……

    arXiv:2612.02786v1 Announce Type: new  Abstract: We study model-free policy learning in average-reward MDPs with a generative model. Our algorithm finds an $\varepsilon$-optimal policy using $\tilde{O} \big(SA\big[(\|h^{\star}\|_{\mathrm{span}}+1)\varepsilon^{-2} + \kappa^{2}\varepsilon^{-1}\big]\big)$ samples and $O(SA)$ space, where $\|{h^\star}\|_{\mathrm{span}}$ is the span of an optimal Bellman solution and $S,A$ are the state and action space sizes. Here $\kappa$ is the condition number appearing in a Bellman sharpness condition that bounds distance from the Bellman solution set in terms of the Bellman residual. We show that Bellman sharpness is related to many common MDP complexity measures. For MDPs with uniform mixing times bounded by $t_{\mathrm{unif}}$, we have $\kappa \leq O(t_{\mathrm{unif}})$, yielding the first minimax-optimal model-free algorithm for this well-studied class when $\varepsilon \leq t_{\mathrm{unif}}^{-1}$. We further show that $\kappa$ is bounded by a uni
    
[^29]: 多元局部平稳时间序列的结构逼近及其在多通道脑电癫痫检测中的应用

    Structural Approximations for Multivariate Locally Stationary Time Series with Applications to Seizure Detection in Multichannel EEG

    [https://arxiv.org/abs/2612.02763](https://arxiv.org/abs/2612.02763)

    本文证明了一般的多元局部平稳过程可由系数平滑变化的时变VAR模型逼近，并据此构造判别性分类特征，用于解决标签稀缺、类别不均衡条件下的多通道脑电癫痫检测问题。

    

    在多通道头皮脑电图（EEG）中区分癫痫发作与非发作事件，需要能够捕捉通道内部及通道之间关系演变的方法。这些关系可能在很短的时间区间内发生变化，同时有标签事件数量有限且类别样本不均衡，这进一步增加了分类的难度。受该问题的启发，我们开发了一个将多元时间序列逼近、系数估计和基于特征的分类联系起来的框架。我们首先证明了一类一般的多元局部平稳过程可以被具有平滑变化系数矩阵的时变向量自回归（VAR）模型所逼近，且其滞后阶数随序列长度呈对数增长。随后，我们为VAR系数矩阵开发了基于筛的估计量，并证明了其一致性。基于这些结果，我们构建了能够概括时间变化的判别性分类特征……

    arXiv:2612.02763v1 Announce Type: cross  Abstract: Distinguishing seizure from non-seizure events in multichannel scalp electroencephalography (EEG) requires methods that capture evolving relationships within and across channels. These relationships can change over short intervals, while limited labeled events and unequal class sizes complicate classification. Motivated by this problem, we develop a framework that connects multivariate time series approximation, coefficient estimation, and feature-based classification. We first establish that a general class of multivariate locally stationary processes admits a time-varying vector autoregressive (VAR) approximation with smoothly varying coefficient matrices and a lag order that grows logarithmically with the series length. We then develop sieve-based estimators for the VAR coefficient matrices and establish their consistency. Building on these results, we construct discriminative classification features that summarize temporal changes 
    
[^30]: 学习多头注意力交互中的统计极限

    Statistical Limits in Learning Multi-Head Attention Interactions

    [https://arxiv.org/abs/2612.02751](https://arxiv.org/abs/2612.02751)

    该论文通过相互作用粒子系统框架研究从多头注意力中恢复潜在token交互的统计极限，揭示了头稀疏性与激活函数平滑性如何决定恢复精度，并给出了依赖样本量的、可远小于总头数 H 的最优头数量选择。

    

    多头注意力聚合了成对的token交互，使得恢复潜在的token交互成为一个统计逆问题。我们通过相互作用粒子系统的表述来研究这一问题，探究平滑性和头稀疏性如何决定恢复精度以及估计所需的头数量。每个头具有未知的查询-键矩阵和值矩阵，以及一个 β-Hölder 激活函数，头的强度受 ℓ^q 预算约束，0 < q < q_c。上界表现出相同的相变，并且对于固定的序列长度，一旦两个界都处于稠密区域且矩阵估计项不占主导地位，上界与下界在对数因子范围内相匹配。通过平衡上界中的逼近误差与估计误差，可以得到一个依赖于样本量的头数量选择，该数量可以远小于 H。

    arXiv:2612.02751v1 Announce Type: cross  Abstract: Multi-head attention aggregates pairwise token interactions, making recovery of the underlying token interaction a statistical inverse problem. We study this problem through an interacting particle system formulation, asking how smoothness and head sparsity determine recovery accuracy and the number of heads needed for estimation. Each head has unknown query-key and value matrices and a $\beta$-H\"{o}lder activation, with head strengths constrained by an $\ell^q$ budget, $0 q_c$. The upper bound exhibits the same transition and, for fixed sequence length, matches the lower bound up to logarithmic factors once both bounds are in the dense regime and the matrix-estimation term does not dominate. Balancing approximation and estimation errors in the upper bound yields a sample-dependent choice of the number of heads, which can be substantially smaller than $H$.
    
[^31]: 关注分位数：正则化SGD的统计理论

    Attention to Quantiles: Statistical Theory for Regularized SGD

    [https://arxiv.org/abs/2612.02713](https://arxiv.org/abs/2612.02713)

    该论文为非线性softmax注意力模型下基于非光滑分位数损失的条件分位数估计建立了正则化投影SGD的完整统计理论，证明了强岭正则化可克服非凸性，并给出最后一次迭代的有限样本L^p误差界、相合性与渐近正态性。

    

    Transformer通常使用基于随机梯度下降（SGD）的算法进行训练，然而由此得到的估计量的统计性质仍然知之甚少。我们研究了非线性softmax注意力模型下用于条件分位数估计的投影SGD，其中每个提示包含上下文中的协变量-响应对以及一个响应被掩码的查询标记。尽管损失函数非光滑且注意力架构非凸，足够强的ℓ2岭惩罚使得密度平滑后的总体目标函数在有界区域上具有强凸性。我们建立了最后一次迭代的有限样本L^p误差界、相合性以及渐近正态性。对于步长γ_t = γ_0 t^{-a}，当a ∈ (0,1)时，最后一次迭代围绕正则化目标的平方L^p误差为O(γ_t)；当a ∈ (1/2,1)时，最后一次迭代以√γ_t的尺度渐近正态，其协方差由……（摘要截断）

    arXiv:2612.02713v1 Announce Type: cross  Abstract: Transformers are commonly trained using stochastic gradient descent (SGD)-based algorithms, yet the statistical properties of the resulting estimators remain poorly understood. We study projected SGD for conditional quantile estimation with a nonlinear softmax-attention model, where each prompt contains in-context covariate-response pairs and a query token with a masked response. Despite the nonsmooth loss function and nonconvex attention architecture, sufficiently strong $\ell_2$ ridge penalties make the density-smoothed population objective strongly convex on a bounded region. We establish finite-sample $L^p$ error bounds, consistency, and asymptotic normality of the last iterate. For step sizes $\gamma_t = \gamma_0 t^{-a}$, the last iterate has squared $L^p$ error $O(\gamma_t)$ around the regularized target for $a \in (0,1)$ and, for $a \in (1/2,1)$, is asymptotically normal at scale $\sqrt{\gamma_t}$ with covariance given by a cont
    
[^32]: 随机连续时间系统中基于学习的控制策略的综合分析

    A Comprehensive Analysis of Learning-Based Control Policies for Stochastic Continuous-Time Systems

    [https://arxiv.org/abs/2612.02657](https://arxiv.org/abs/2612.02657)

    本文提出了一种针对完全未知随机连续时间系统的统一学习控制算法，整合自适应镇定、不稳定性监测与高效调节三大组件，并给出了镇定失败概率指数衰减、仅凭状态观测即可高置信度判断系统稳定性以及有限时间遗憾分析等完整的理论性能保证。

    

    尽管近年来文献中对线性控制系统的基于学习的策略给予了大量关注，但目前尚缺乏具有完整分析的统一策略设计。本文整合了自适应镇定、不稳定性监测和高效调节等设计组件，并分析了包括维度、轨迹数量和长度、可控性、稳定裕度以及折扣率在内的所有不同参数的影响。我们提出了一种算法，用于镇定一个完全未知的连续时间系统并最小化成本函数。随后，我们建立了理论性能保证：(i) 镇定失败的概率随所有轨迹的总长度呈指数衰减；(ii) 通过我们提出的四种不同方法，仅通过观测状态向量即可高置信度地判断系统的（不）稳定性；(iii) 对两种情况均进行了有限时间遗憾分析。

    arXiv:2612.02657v1 Announce Type: cross  Abstract: While learning-based policies for linear control systems received a lot of attentions in recent literature, a unified policy-design with a full analysis is not currently available. This paper integrates the design components of adaptive stabilization, instability monitoring, and efficient regulation, and analyzes effects of all different quantities including dimension, number and lengths of trajectories, controllability, stability margin, and discount rate. We present an algorithm to stabilize a completely unknown continuous-time system and to minimize the cost function. Then, we establish theoretical performance guarantees: (i) the chance of failed stabilization decays exponentially with the total length of all trajectories, (ii) system (in)stability can be judged with a high confidence by only observing the state vector, via four different methods that we propose, and (iii) the finite-time regret analysis is performed for both cases 
    
[^33]: 多尺度学习可以降低样本复杂度

    Multiscale Learning Can Reduce Sample Complexity

    [https://arxiv.org/abs/2612.02641](https://arxiv.org/abs/2612.02641)

    本文通过对环上Ising分布的理论分析，比较了多分辨率学习与离散扩散等多尺度学习路径，证明了沿着中间表示路径进行多尺度学习能够降低生成建模的样本复杂度。

    

    多尺度生成模型沿着一条中间表示的路径（例如扩散模型中不同的噪声水平，或多分辨率模型中的空间分辨率）从训练数据的变换版本中进行学习。沿着这样的路径学习能否降低生成建模的样本复杂度？我们在保持原始训练样本和局部学习算法不变的情况下研究这个问题。对于排列在环上且服从Ising分布的二值坐标，学习器使用相邻三元组来估计相互作用参数 $\kappa$，该参数控制相邻坐标之间依赖关系的强度。我们比较了三种方法：仅从原始样本学习并在平稳态进行吉布斯采样、通过反复保留每隔一个坐标的多分辨率学习，以及通过独立坐标翻转实现的离散扩散。对于固定维度 $N$ 和有限的 $\kappa$，我们推导了主要的

    arXiv:2612.02641v1 Announce Type: cross  Abstract: Multiscale generative models learn from transformed versions of the training data along a path of intermediate representations, such as different noise levels in diffusion models or spatial resolutions in multiresolution models. Can learning along such paths reduce the sample complexity of generative modeling? We investigate this question while holding the original training samples and a local learning algorithm fixed. For binary coordinates arranged on a cycle with an Ising distribution, the learner uses neighboring triples to estimate an interaction parameter $\kappa$, which controls the strength of dependence between neighboring coordinates. We compare learning only from the original samples followed by Gibbs sampling at stationarity, multiresolution learning by repeatedly retaining every other coordinate, and discrete diffusion through independent coordinate flips. For fixed dimension $N$ and finite $\kappa$, we derive the leading 
    
[^34]: 通过动量与分裂方法使流形扩散模型能够进行去噪分数匹配类训练

    Enabling Denoising Score Matching Type Training for Manifold Diffusion Model via Momentum and Splitting

    [https://arxiv.org/abs/2612.02640](https://arxiv.org/abs/2612.02640)

    该论文提出“分裂扩散”框架，通过在切空间中交替执行具有闭式转移核的Ornstein-Uhlenbeck速度更新与确定性测地线流动两步，使一般黎曼流形上的扩散模型恢复DSM类训练，避免了以往方法的高昂计算成本或近似误差。

    

    去噪分数匹配（DSM）是可扩展扩散模型训练的基石。然而，DSM在弯曲流形上不再适用：弯曲的几何结构使得前向扩散过程变为非线性，转移核也不再可解析处理。因此，现有方法要么退回到需要昂贵布朗运动模拟的隐式分数匹配（ISM），要么对不可解析处理的热核进行近似，要么借助对数映射的流匹配完全绕过转移核——这些方法在一般流形上都会带来巨大的计算成本或近似误差。我们提出了“分裂扩散”，这是一个新框架，通过用分裂方案替换不可解析处理的布朗前向过程，在一般黎曼流形上恢复了类似DSM的训练方式。该分裂方案交替执行两个步骤：（1）在切空间中进行Ornstein-Uhlenbeck速度更新，其转移核具有闭式解；（2）确定性的测地线……（摘要在此处被截断）

    arXiv:2612.02640v1 Announce Type: new  Abstract: Denoising score matching (DSM) is the cornerstone of scalable diffusion model training. However, DSM becomes inapplicable on curved manifolds: the curved geometry makes the forward diffusion process nonlinear and the transition kernel is no longer tractable. Existing approaches therefore revert to implicit score matching (ISM) with expensive Brownian simulation, approximate the intractable heat kernel, or bypass the transition kernel altogether via flow matching with the logarithm map, each incurring significant computational cost or approximation error on general manifolds. We propose \emph{splitting diffusion}, a new framework that restores DSM-like training on general Riemannian manifolds by replacing the intractable Brownian forward process with a splitting scheme that alternates two steps: (1) an Ornstein-Uhlenbeck velocity update in the tangent space, whose transition kernel has a closed-form solution; (2) a deterministic geodesic 
    
[^35]: 分类实验设计中G准则的精确评估与优化：一种整数规划方法

    Exact Evaluation and Optimization of the G-Criterion for Categorical Experimental Design: An Integer Programming Approach

    [https://arxiv.org/abs/2612.02634](https://arxiv.org/abs/2612.02634)

    本文提出一种紧凑的整数规划方法，可直接精确评估并优化定性因子计算机实验设计中计算代价高昂的G准则（最大后验预测方差），其模型规模与输入空间大小无关，并能给出在量化和求解器时间限制下仍然有效的最优性证书。

    

    含多个定性因子的计算机实验通常采用几何准则进行设计，例如各次运行之间的最小成对汉明距离，这是因为这些几何准则所替代的统计准则一直被认为计算代价过于高昂。本文直接研究这一统计准则。对于采用可交换分类核的高斯过程代理模型，一个设计的G准则是其在整个输入空间上的最大后验预测方差，而G最优设计则是一个极小—极大整数规划问题，其内部最大化需要遍历空间中的每一个点。我们给出了内部最大化的紧凑整数规划表述，其规模随运行次数和因子数量增长，而不随输入空间大小增长，并提供了在系数量化和求解器时间限制下仍然有效的最优性证书。借助混合整数编码，该方法可以精确认证十次运行设计在给定空间上的G准则值。

    arXiv:2612.02634v1 Announce Type: cross  Abstract: Computer experiments with many qualitative factors are usually designed with geometric criteria, such as the smallest pairwise Hamming distance between runs, because the statistical criterion these criteria stand in for has been regarded as too expensive to compute. We study that statistical criterion directly. For a Gaussian process surrogate with the exchangeable categorical kernel, the $G$-criterion of a design is the largest posterior predictive variance over the whole input space, and $G$-optimal design is a min--max integer program whose inner maximization ranges over every point of the space. We give a compact integer programming formulation of the inner maximization whose size grows with the number of runs and factors but not with the size of the space, and a certificate that remains valid under coefficient quantization and solver time limits. With a mixed-integer encoding, it certifies the criterion of ten-run designs on space
    
[^36]: 多价格动态定价的排队感知学习

    Queueing-Aware Learning for Multi-Price Dynamic Pricing

    [https://arxiv.org/abs/2612.02534](https://arxiv.org/abs/2612.02534)

    该论文提出一种利用排队模型生灭结构的在线学习方法，通过跨定价策略汇集观测数据来学习共享到达率，并将估计精度聚焦于影响平稳性能的关键状态，从而将内生观测等挑战转化为统计优势。

    

    许多随机系统中的数据驱动控制问题涉及庞大的策略类、状态依赖的转移动力学，以及由过往控制内生产生的观测数据。我们展示了如何利用底层模型的结构知识将这些困难转化为统计优势。我们研究了在服务系统中对拥塞依赖定价策略进行在线学习的问题，其中顾客对价格和延迟均以非参数方式作出响应。我们的方法并非分别学习每个定价策略，也不是均匀地对每个到达率进行精确估计，而是从跨策略汇集的观测数据中学习共享的到达率，并将估计精度引导至对平稳性能至关重要的状态。关键在于排队模型的生灭结构所诱导的一种对齐关系：由此产生的目标估计误差与每个状态的预期访问频率均与同一统计量相关联。

    arXiv:2612.02534v1 Announce Type: cross  Abstract: Many data-driven control problems in stochastic systems involve large policy classes, state-dependent transition dynamics, and observations generated endogenously by past controls. We show how structural knowledge of the underlying model can convert these difficulties into statistical advantages. We study online learning of congestion-dependent pricing policies in a service system where customers respond nonparametrically to both price and delay. Rather than learning each pricing policy separately or estimating every arrival rate uniformly well, our approach learns the shared arrival rates from observations pooled across policies and directs estimation accuracy toward the states that matter for stationary performance. The key point is an alignment induced by the birth-death structure of the queueing model: the resulting error in the estimated objective and the expected visitation frequencies of each state are both tied to the same stat
    
[^37]: $L^2$ 空间中 ReLU 原子范数球的 Gelfand 宽度

    The Gelfand Width of the ReLU Atomic Norm Ball in $L^2$

    [https://arxiv.org/abs/2612.02485](https://arxiv.org/abs/2612.02485)

    本文证明了 $L^2$ 空间中 ReLU 原子范数球 Gelfand 宽度的最优上界 $m^{-\left(\frac{1}{2}+\frac{3}{2d}\right)}$，从而解决了神经网络逼近理论中一个重要的公开问题。

    

    我们证明了标题中所述的 Gelfand 宽度满足 $d^m \lesssim_d m^{-\left(\frac 12 + \frac{3}{2d}\right)}$。此前的上界为 $d^m \lesssim_d \min\!\big\{ m^{ -\left(\frac 14 + \frac{3}{8d+12}\right) } \mathrm{polylog}_d(m) ,\, m^{-\frac{3}{2d}} \big\}$，而下界为 $d^m \gtrsim_d m^{-\left(\frac 12 + \frac{3}{2d}\right)}$。因此，本文所证明的上界是最优的，回答了神经网络逼近理论中一个重要的公开问题。

    arXiv:2612.02485v1 Announce Type: cross  Abstract: We show that the Gelfand width from the title satisfies $d^m \lesssim_d m^{-\left(\frac 12 + \frac{3}{2d}\right)} $. The previous upper bound was $d^m \lesssim_d \min\!\big\{ m^{ -\left(\frac 14 + \frac{3}{8d+12}\right) } \mathrm{polylog}_d(m) ,\, m^{-\frac{3}{2d}} \big\}\! $ and the lower bound was $d^m \gtrsim_d m^{-\left(\frac 12 + \frac{3}{2d}\right)} $. Thus, the upper bound proven in this note is optimal, answering a significant open question in the approximation theory of neural networks.
    
[^38]: 测地张量扩散：用于机器学习中局部黎曼度量的估计

    Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning

    [https://arxiv.org/abs/2612.02345](https://arxiv.org/abs/2612.02345)

    本文提出测地张量扩散（GTD）算法，通过在 k 近邻图上沿测地最短路径模拟随机游走并结合密度归一化校正，以简单且可扩展的方式估计数据集每一点处的局部黎曼度量张量，从而在弯曲流形数据上提供更可靠的距离度量。

    

    距离是最近邻搜索、聚类、核方法以及基于图的学习的基础原材料，然而当数据位于弯曲、折叠或非均匀采样的流形上时，两个数据点之间的欧几里得距离可能会产生严重的误导。能够在每个样本处局部地告诉我们如何测量长度和角度的对象，正是黎曼度量张量。我们提出了测地张量扩散（GTD），这是一种简单且可扩展的算法，用于估计数据集每个点处的该张量。GTD 设想一个随机游走者从每个样本出发走一小步，并记录该步的二阶矩。三个设计选择使这一想法能够在真实数据上生效：步长沿着 k 近邻图的最短路径（测地线）进行测量，从而跟随数据本身而不是横切流形的折叠处；步的概率经过 α=1 的密度归一化校正，使得密集采样区域不会使估计产生偏差。

    arXiv:2612.02345v1 Announce Type: cross  Abstract: Distances are the raw material of nearest-neighbour search, clustering, kernel methods and graph-based learning, yet the Euclidean distance between two data points can be badly misleading when the data lie on a curved, folded or non-uniformly sampled manifold. The object that tells us how to measure lengths and angles \emph{locally}, at each sample, is the Riemannian metric tensor. We present Geodesic Tensor Diffusion (GTD), a simple and scalable algorithm that estimates this tensor at every point of a dataset. GTD imagines a random walker that takes one short step from each sample and records the second moment of the step. Three design choices make this idea work on real data: steps are measured along shortest paths of a $k$-nearest-neighbour graph, so that they follow the data instead of cutting across folds; step probabilities are corrected by an $\alpha=1$ density normalization, so that densely sampled regions do not bias the estim
    
[^39]: 分布式学习中的鲁棒二值压缩通信与SignSGD的最优性

    Robust Binary-Compressed Communication in Distributed Learning and the Optimality of SignSGD

    [https://arxiv.org/abs/2612.02170](https://arxiv.org/abs/2612.02170)

    本文证明了SignSGD基于梯度符号的多数投票聚合规则在无任何输入假设的情况下，即可容忍控制少于半数工作节点的全知共谋拜占庭攻击者，从而确立了该方法的拜占庭容错最优性。

    

    大规模机器学习模型通常以分布式方式训练，这带来了网络带宽和容错性等经典分布式计算问题。压缩与鲁棒性在分布式学习中的结合仍未得到充分探索。二值压缩是极端情形，即每个工作节点在每个坐标上仅发送1比特。在机器学习中，SignSGD实现了这一策略：每个工作节点发送其梯度的符号，服务器返回这些符号的逐坐标聚合结果，通常是多数投票。众所周知，SignSGD具有某种形式的容错能力，但其拜占庭容错的准确程度迄今仅通过附加假设得到部分回答。我们证明，对符号向量的多数投票是：(i) 一种鲁棒的聚合规则，能够在对输入不作任何假设的情况下，对抗全知且共谋的、控制n个工作节点中f个（对所有 f < n/2 均成立）的对手；(ii) 一种……（摘要原文在此处截断）

    arXiv:2612.02170v1 Announce Type: cross  Abstract: Large-scale machine learning (ML) models are often trained in a distributed fashion, bringing in classic distributed computing problems such as network bandwidth and fault tolerance. Bridging compression and robustness in distributed learning remains underexplored. Binary compression is the extreme case where each worker sends 1 bit per coordinate. In ML, SignSGD implements this strategy: each worker sends the signs of its gradient, and the server returns a coordinate-wise aggregate of these signs, usually their majority vote. It is well known that SignSGD offers some form of fault tolerance, but the extent to which it is Byzantine fault tolerant has so far been only partially answered through additional assumptions. We prove that majority vote over sign vectors is (i) a robust aggregation rule against omniscient, colluding adversaries controlling $f$ of the $n$ workers for every $f < n/2$, with no assumption on the inputs, and (ii) an
    
[^40]: 被抑制还是已消除？语言模型遗忘的统计检验

    Suppressed or Absent? A Statistical Test for Language Model Unlearning

    [https://arxiv.org/abs/2611.40372](https://arxiv.org/abs/2611.40372)

    该论文提出了一种统计检验方法——审计者用少量被遗忘的知识对模型微调并测量其余被遗忘知识上的准确率——以严格区分语言模型中被遗忘的知识究竟是真正“消除”还是仅被“抑制”，并证明当知识真正消除时误报率可控制在设定阈值以下。

    

    遗忘方法试图让语言模型忘掉选定的知识，但少量的微调往往能使这些知识重新出现。我们探讨的问题是：当一个模型不再给出被遗忘的答案时，它是否仍然持有这些答案。我们将“已消除”定义为：模型不再携带关于被遗忘答案的任何信息——除剩余训练数据所蕴含的内容之外。基于这一定义，我们推导出一个简单的检验方法：由审计者在少量被遗忘的知识上对模型进行微调，并测量模型在其他被遗忘知识上的准确率。我们证明，当知识确已消除时，任何审计者平均而言都无法超越一个由剩余数据及其所见知识计算出的随机水平，因此误报率可以保持在选定的阈值以下。该检验能够检测出仅被“抑制”（即对模型稍作修改即可恢复）的知识，前提是存在足够多剩余数据无法蕴含的被遗忘答案。对输出、内部表示和权重的审计构成一个严格的层级结构（原文摘要在此处截断）。

    arXiv:2611.40372v1 Announce Type: new  Abstract: Unlearning methods try to make a language model forget chosen facts, yet a little fine-tuning often brings the facts back. We ask when a model that no longer gives the forgotten answers still holds them. We call knowledge absent when the model carries no information about the forgotten answers beyond what the remaining training data implies. From this definition we derive a simple test, in which an auditor fine-tunes the model on a few forgotten facts and measures its accuracy on the others. We prove that when the knowledge is absent, no auditor beats on average a chance level computed from the remaining data and the facts it is shown, so false alarms stay below a chosen rate. The test detects suppression that a short change to the model undoes, given enough forgotten answers that the remaining data does not imply. Audits of outputs, internal representations and weights form a strict hierarchy, and gradient unlearning in a model of factu
    
[^41]: 面向约束主动线性回归的改进杠杆值分数采样方法

    Improved Leverage Score Sampling for Constrained Active Linear Regression

    [https://arxiv.org/abs/2611.23801](https://arxiv.org/abs/2611.23801)

    提出椭球正则化杠杆值分数采样，通过外接椭球的形状矩阵刻画约束集几何并将采样偏向重要方向，使约束主动线性回归的查询复杂度由各向异性有效维度决定，从而改进各向异性约束下的查询效率。

    

    本文研究约束线性回归的主动学习问题。给定设计矩阵 A∈R^{n×d}、约束集 C⊆R^d 以及对 b∈R^n 的查询访问，我们寻求在尽可能少的查询次数下得到 min_{x∈C}‖Ax−b‖₂² 的近似解。该问题出现在众多科学与工程应用中，随机化杠杆值分数采样为求解该问题提供了一种强大方法。然而，现有的杠杆值分数方法要么忽略约束，要么通过岭正则化来编码约束，导致在各向异性约束集上的查询复杂度不够理想。我们提出椭球正则化杠杆值分数：用约束集的一个外接椭球来近似该约束集，并利用其形状矩阵将采样偏向于约束几何下更重要的方向。我们证明查询复杂度由一个各向异性有效维度 d_eff(C) 决定。

    arXiv:2611.23801v1 Announce Type: cross  Abstract: In this paper we study active learning for constrained linear regression. Given a design matrix $A\in\mathbb{R}^{n\times d}$, a constraint set $C\subseteq\mathbb{R}^d$, and query access to $b\in\mathbb{R}^n$, we seek an approximate solution to $\min_{x\in C}\|Ax-b\|_2^2$ using as few queries as possible. This problem arises in many scientific and engineering applications, and randomized leverage score sampling provides a powerful method to solve it. However, existing leverage score methods ignore the constraint or encode it through ridge regularization, suffering unfavorable query complexity for anisotropic constraint sets. We propose ellipsoid-regularized leverage scores, where we approximate the constraint set by an outer ellipsoid and use its shape matrix to bias sampling toward directions that matter under the constraint geometry. We prove that the query complexity is governed by an anisotropic effective dimension $d_{\text{eff}}(C
    
[^42]: COSI：一个稳健有效推断的框架

    COSI: A Framework for Robustly Valid Inference

    [https://arxiv.org/abs/2611.22096](https://arxiv.org/abs/2611.22096)

    COSI框架利用估计量的尺度不变性，通过分批估计构建置信集，在较弱的假设下即可实现渐近有效推断，且小样本覆盖率更接近名义水平。

    

    我们提出了COSI（基于尺度不变性的置信方法，COnfidence from Scale Invariance），这是一个用于构建统计泛函置信集的框架。COSI建立在HulC（基于包络的置信方法，Hull-based Confidence）之上，后者利用中位数无偏性从分批估计中构建置信集。COSI利用了许多常见估计量所共有的尺度不变性。我们将数据划分为若干批次，在每个批次中计算估计值，并保留那些批次估计通过尺度不变性检验的候选参数值。所得的置信集在比经典Wald方法和bootstrap方法更弱的假设下具有渐近有效性，且在小样本情况下其覆盖率可以更接近名义水平。应用包括对均值的稳健推断、误设线性模型中的回归系数、张量范数以及Fréchet均值的推断。

    arXiv:2611.22096v1 Announce Type: cross  Abstract: We introduce COSI (COnfidence from Scale Invariance), a framework for constructing confidence sets for statistical functionals. COSI builds on the HulC (Hull-based Confidence), which uses median unbiasedness to construct confidence sets from batch estimates. COSI uses scale-invariance properties shared by many common estimators. We divide the data into batches, compute an estimate in each batch, and retain each candidate parameter value for which the batch estimates pass a test of scale invariance. The resulting confidence sets are asymptotically valid under weaker assumptions than classical Wald and bootstrap procedures require, and their coverage can be closer to the nominal level in small samples. Applications include robust inference for the mean, regression coefficients in misspecified linear models, tensor norms, and Fr\'echet means.
    
[^43]: 漂移流上先验锚定岭回归的有限节律刷新均衡：闭式遗忘窗口与谱校正

    Finite-Cadence Refresh Equilibria for Streaming Prior-Anchored Ridge: A Closed-Form Forgetting Window and Spectral Correction

    [https://arxiv.org/abs/2611.14586](https://arxiv.org/abs/2611.14586)

    该论文为流式先验锚定岭回归建立了闭式理论：证明周期性刷新锚点收敛到有限节律均衡，给出显式的遗忘窗口与谱校正，并推导出最优刷新节律 $\omega^*$ 和最优先验强度 $\rho^*$ 的闭式规律，且通过随机矩阵确定性等价推广到有限维情形。

    

    漂移数据流上的递归估计器必须足够快地遗忘陈旧数据以跟踪目标，同时又必须足够慢地遗忘以平均掉噪声。在先验锚定的岭回归中，这一权衡存在闭式谱分解，其中每个特征方向以拉动权重 $s_i = \rho / (\mu_i + \rho)$ 在数据解与先验之间进行插值。当锚点每 $k$ 步刷新一次时，我们证明动框架偏移收敛于一个有限节律均衡，该均衡以显式的 $\Delta_k(s)$ 滞后于纯泄漏路径，同时以因子 $\Psi(s, r_k)$ 降低估计方差。最小化周期平均风险给出 $\omega^* = (4\nu^2 \Sigma / c')^{1/3}$，其中 $c' = \sigma^2 d_{\mathrm{eff}}(\rho)$，以及插入式先验强度 $\rho^* = \sigma^2 / (n\delta^2)$。随机矩阵确定性等价方法将上述两条规律推广到有限维情形，并把锚点重归一化为 $\rho_{\mathrm{eff}} = \rho (e^{\zeta q} - 1) / ($……

    arXiv:2611.14586v1 Announce Type: cross  Abstract: Recursive estimators on drifting streams must forget stale data fast enough to track the target, yet slowly enough to average out noise. In prior-anchored ridge regression, this trade-off admits a closed-form spectral decomposition in which each eigen-direction interpolates between the data solution and the prior with pull weight $s_i = \rho / (\mu_i + \rho)$. When the anchor is refreshed every $k$ steps, we show that the moving-frame offset converges to a finite-cadence equilibrium that lags the pure-leaky path by an explicit $\Delta_k(s)$ while reducing estimation variance by a factor $\Psi(s, r_k)$. Minimizing the cycle-averaged risk gives $\omega^* = (4\nu^2 \Sigma / c')^{1/3}$, $c' = \sigma^2 d_{\mathrm{eff}}(\rho)$, and the plug-in strength $\rho^* = \sigma^2 / (n\delta^2)$. A random-matrix deterministic equivalent extends both laws to finite dimension, renormalizing the anchor to $\rho_{\mathrm{eff}} = \rho (e^{\zeta q} - 1) / (
    
[^44]: 置信度并非承诺：对类型化决策模型的参考审计

    Confidence Is Not a Promise: A Reference Audit of Typed Decision Models

    [https://arxiv.org/abs/2610.36311](https://arxiv.org/abs/2610.36311)

    该审计研究表明，类型化决策模型输出的概率只许可群体层面的统计保证而非单次决策的承诺——点估计阈值在190次评估中有147次失守，Beta下界规则虽无保证却比Learn then Test裁决更多项目，而跨语言与输入噪声会轻易打破在干净英语文本上校准的准确率承诺。

    

    类型化决策模型返回的是调用方所提供选项之上的概率分布，而软件往往将这个数字当作一种保证来对待。我们测量了这一概率究竟许可了什么，将开放权重的 Laya（五个检查点）与仅能通过 API 访问的 Jev 1.13 进行了比较。一个概率所许可的是关于决策群体层面的陈述，而非关于单个决策的陈述；一个在其独立裁决的案例上承诺某准确率的门槛，只有在其流量相似的数据上检验过下界之后，才能守住这一承诺。在 190 次可交换评估中，由点估计选出的阈值在 147 次中打破了承诺，Learn then Test 在全部评估中都守住了承诺，而 Beta 下界规则在 128 次评估中平均裁决的项目多于 Learn then Test，且没有任何一次更少，但它并不具备相应的保证。在英语上校准的 Jev，在 51 个语言区域中仅有 8 个守住了 95% 的承诺。普通的输入噪声即可打破基于干净文本校准的承诺，而在探索性运行中……（原文此处截断）

    arXiv:2610.36311v1 Announce Type: cross  Abstract: Typed decision models return a probability distribution over options supplied by the caller, and software tends to act on that number as if it were a guarantee. We measure what it licenses, comparing the open-weight Laya, in five checkpoints, with Jev 1.13, available only through an API. A probability licenses a statement about groups of decisions, not about one decision, and a gate that promises an accuracy among the cases it decides alone keeps that promise only with a lower bound checked on data like its traffic. Across 190 exchangeable evaluations, a threshold chosen by point estimate breaks the promise in 147, Learn then Test keeps it in all of them, and a Beta lower-bound rule decides more items on average than Learn then Test in 128 and fewer in none, without its guarantee. Calibrated in English, Jev keeps a promise of 95% in 8 of 51 locales. Ordinary typing noise breaks a promise calibrated on clean text, and, in exploratory ru
    
[^45]: 基于双锚定分布鲁棒优化的利用目标信息的域适应方法

    Domain Adaptation with Target Information via Doubly-Anchored Distributionally Robust Optimization

    [https://arxiv.org/abs/2609.32730](https://arxiv.org/abs/2609.32730)

    本文提出一种双锚定分布鲁棒优化框架，通过以源域分布与源域补全的目标参考为中心的两个φ-散度球的交集来利用目标域信息，为域适应提供最坏情况保证，并推导出多种对抗桥几何结构。

    

    域适应通常缺乏最坏情况下的保证，而以源域为中心的分布鲁棒优化则忽略了可用的目标域结构。我们提出了一个双锚定的分布鲁棒优化框架，该框架将两个φ-散度球相交：一个以源域分布为中心，另一个以源域补全的目标参考为中心——该参考结合了目标协变量分布与源域条件分布。通过一般性的对偶表示，我们为KL/KL、平方Hellinger/平方Hellinger（HD/HD）以及非对称KL/HD配对给出了对抗桥的几何结构。对于对称配对，经典的重心恒等式给出了等价的单球问题，其中心可对源域分布进行重加权。当总乘子为正时，相对的目标侧乘子决定最小化球的调节坐标。而KL/HD配对则产生一个Lambert-W桥，将指数损失倾斜与Hellinger衰减耦合起来。在不假设协变量偏移的前提下，……

    arXiv:2609.32730v2 Announce Type: replace-cross  Abstract: Domain Adaptation (DA) often lacks worst-case guarantees, whereas source-centered Distributionally Robust Optimization (DRO) ignores available target structure. We introduce a doubly-anchored DRO framework that intersects two $\phi$-divergence balls centered at the source law and a source-completed target reference combining the target covariate law with the source conditional law. A general dual representation yields adversarial bridge geometries for KL/KL, squared-Hellinger/squared-Hellinger (HD/HD), and asymmetric KL/HD pairings. For symmetric pairings, classical barycentric identities give effective single-ball problems whose centers reweight the source law. When the total multiplier is positive, the relative target-side multiplier selects the tempering coordinate of a minimizing ball. KL/HD instead produces a Lambert-$W$ bridge coupling exponential loss tilting with Hellinger attenuation. Without assuming covariate shift, 
    
[^46]: P2空间（Wasserstein空间）上的随机梯度下降

    Stochastic Gradient Descent over P2

    [https://arxiv.org/abs/2609.13343](https://arxiv.org/abs/2609.13343)

    该论文将经典欧氏空间中SGD的扩散（高斯）近似理论首次推广到Wasserstein空间P2上的优化问题，通过Lions可微性将问题提升至线性希尔伯特空间，并构造了与随机梯度矩信息相匹配的高斯随机场近似。

    

    随机梯度下降（SGD）存在扩散近似方法，即用高斯噪声替代随机梯度中复杂的随机性，这为理解其动力学和长时间行为提供了强有力的工具。我们研究了类似的近似原理是否适用于概率测度空间上的优化问题，其目标函数是定义在Wasserstein空间P2上的泛函。P2的非线性几何结构和无穷维特性阻碍了经典欧几里得理论的直接推广。利用Lions可微性，我们将该问题提升到一个线性希尔伯特空间，从而可以进行高阶微分演算。随后，我们构造了一个高斯随机场近似，其速度场与原始随机梯度的均值和协方差相匹配。通过在高阶泰勒展开中利用这种矩匹配，我们证明了高斯近似能够捕捉原始动力学……（摘要原文在此处截断）

    arXiv:2609.13343v1 Announce Type: cross  Abstract: Stochastic gradient descent (SGD) admits diffusion approximations that replace the complicated randomness of stochastic gradients by Gaussian noise, providing a powerful tool for understanding its dynamics and long-time behavior. We investigate whether an analogous approximation principle holds for optimization over probability measures, where the objective is a functional defined on the Wasserstein space P2. The nonlinear geometry and infinite-dimensional nature of P2 prevent a direct extension of the classical Euclidean theory. Using Lions differentiability, we lift the problem to a linear Hilbert space, where higher-order differential calculus becomes available. We then construct a Gaussian random-field approximation whose velocity field matches the mean and covariance of the original stochastic gradient. By exploiting this moment matching through higher-order Taylor expansions, we show that the Gaussian approximation captures the S
    
[^47]: 面向Black-Scholes隐含波动率计算的渐近信息驱动神经网络

    Asymptotically-informed neural networks for Black-Scholes implied volatility computation

    [https://arxiv.org/abs/2609.05491](https://arxiv.org/abs/2609.05491)

    本文提出一类渐近信息驱动的神经网络架构，通过门控函数系统对价格域进行可训练划分并结合专门化的局部近似，实现了Black-Scholes隐含波动的稳健高效计算，尤其适用于极端价格、行权价或期限的渐近区域。

    

    Black-Scholes隐含波动率的计算是量化金融中的一项基础任务，支撑着期权估值、模型校准和风险管理。尽管隐含波动率在实践中被常规使用，但Black-Scholes定价公式的反演仍然是一个具有挑战性的数值问题，特别是在对应于极端期权价格、行权价或期限的渐近区域中，此时逆映射对价格的扰动变得高度敏感。在本文中，我们引入了一类新的渐近信息驱动的神经网络架构用于隐含波动率计算。利用Black-Scholes定价函数在不同波动率区域中的不同行为，我们提出了一族架构，它们通过门控函数系统学习价格-对数货币性域的可训练划分，并结合隐含波动率函数的专门化局部近似……

    arXiv:2609.05491v1 Announce Type: cross  Abstract: The computation of Black-Scholes implied volatility is a fundamental task in quantitative finance, underpinning option valuation, model calibration and risk management. Although implied volatility is routinely used in practice, the inversion of the Black-Scholes pricing formula remains a challenging numerical problem, particularly in asymptotic regimes corresponding to extreme option prices, strikes or maturities, where the inverse map becomes highly sensitive to perturbations of the price. In this paper, we introduce a new family of asymptotically-informed neural-network architectures for implied-volatility computation. Exploiting the distinct behaviours of the Black-Scholes pricing function in different volatility regimes, we propose a family of architectures that learn a trainable partition of the price-log-moneyness domain through a system of gating functions and combines specialised local approximations of the implied-volatility f
    
[^48]: 主观风险分解：不确定性量化的新视角

    Subjective Risk Decomposition: A New View for Uncertainty Quantification

    [https://arxiv.org/abs/2607.15196](https://arxiv.org/abs/2607.15196)

    该论文提出将不确定性度量视为主观风险分解的产物而非基本原语，证明了基于严格恰当损失对主观风险进行分解即可推导出认知不确定性与偶然不确定性，从而为不确定性量化提供了统一的理论框架和新范式。

    

    我们提出了一种关于不确定性量化的新颖观点。不确定性度量并非需要公理和论证的基本原语，而是更高层次建模决策所产生的结果。我们展示了如何通过基于严格恰当损失的主观风险分解来推导认知不确定性和偶然不确定性度量。反向交叉熵提供了一个突出的例子，其分解能够恢复经典的信息论不确定性项。同样的方法还恢复了不确定性量化文献中此前提出的众多度量，为它们提供了一个共同的理论基础。这启示了一种新的不确定性量化方法：给定建模场景和严格恰当损失，相应的认知与偶然不确定性项便可由主观风险分解诱导产生。随后我们将这一观点扩展至学习理论：我们引入并分析了超额风险、近似误差和（认知）估计误差等概念的主观风险类似物

    arXiv:2607.15196v3 Announce Type: replace-cross  Abstract: We present a novel viewpoint for uncertainty quantification. Uncertainty measures are not primitives, in need of axioms and argumentation, but instead consequences, of higher-level modelling decisions. We show how epistemic and aleatoric uncertainty measures can be derived via decomposition of a subjective risk, based on a strictly proper loss. Reverse cross entropy provides a prominent example, where decomposition recovers the classic information-theoretic uncertainty terms. The same approach recovers numerous measures previously proposed across the UQ literature, providing them a common theoretical foundation. This suggests a new approach to UQ: given a modelling scenario and strictly proper loss, the corresponding epistemic and aleatoric terms are induced by the subjective-risk decomposition. We then extend our view to learning theory: we introduce and analyse subjective risk analogues of excess risk, approximation error and
    
[^49]: 策略优化在未知转移的马氏决策过程中实现数据依赖的遗憾界

    Policy Optimization Achieves Data-Dependent Regret Bounds in MDPs with Unknown Transitions

    [https://arxiv.org/abs/2606.31769](https://arxiv.org/abs/2606.31769)

    该论文首次解决了策略优化在未知转移核下能否实现数据依赖遗憾界的开放问题，提出基于乐观正则化跟随领导者（OFTRL）的新算法，通过新型乐观 Q 函数估计器与数据依赖的转移奖励，在未知转移的表格马氏决策过程中实现了一阶、二阶和路径长度遗憾界，并同时具备对抗性与随机性损失的“两全其美”保证。

    

    我们研究具有未知转移核的在线情节式表格马氏决策过程（MDP）的策略优化问题，旨在同时获得“两全其美”的保证以及数据依赖的遗憾界。近期工作（Dann 等，2023；Li 等，2026）表明，策略优化能够以一阶、二阶和路径长度界自适应地应对对抗性与随机性损失，但这仅在转移已知的情况下成立，从而留下一个悬而未决的问题：当转移核未知时，策略优化能否实现此类数据依赖的保证。我们通过开发一种基于乐观正则化跟随领导者（OFTRL）的新算法来解决这一问题，该算法在未知转移下取得了上述保证。其关键要素是乐观 Q 函数估计器的新设计，以及一种数据依赖的转移奖励，它通过损失预测误差来控制估计器的偏差。我们的分析进一步指出了一种不可避免的转移（摘要原文在此处截断）。

    arXiv:2606.31769v2 Announce Type: replace  Abstract: We study policy optimization for online episodic tabular Markov decision processes with unknown transition kernels, aiming for best-of-both-worlds guarantees together with data-dependent regret bounds. Recent work (Dann et al., 2023; Li et al., 2026) has shown that policy optimization can adapt to both adversarial and stochastic losses with first-order, second-order, and path-length bounds, but only under known transitions, leaving open whether such data-dependent guarantees are achievable by policy optimization when the transition kernel is unknown. We resolve this by developing a new algorithm based on optimistic follow-the-regularized-leader that attains these guarantees under unknown transitions. The key ingredient is a new design of optimistic $Q$-function estimators together with a data-dependent transition bonus that controls estimator bias through the loss-prediction error. Our analysis further identifies an unavoidable trans
    
[^50]: 具有群对称性的一般结构化数据的条件预测推断

    Conditional Predictive Inference for General Structured Data with Group Symmetries

    [https://arxiv.org/abs/2605.17934](https://arxiv.org/abs/2605.17934)

    提出了C-SymmPI统一框架，通过控制用户指定函数类上的函数加权覆盖误差，为具有群对称性的结构化数据提供条件预测推断，在分布不变性和分布偏移下均具有理论保证，并能适应局部异质性。

    

    我们研究了针对具有群对称性的结构化数据的无分布预测推断，旨在提供超越观测层面可交换性的近似条件覆盖。现有的结构化数据方法主要提供边际覆盖，这可能掩盖观测之间显著的异质性。我们提出了C-SymmPI，这是一个统一框架，能够在用户指定的函数类上控制函数加权覆盖误差，并具有以观测数据的任意选定表示为条件进行推断的灵活性。我们在分布不变性和分布偏移两种情形下建立了理论保证，并推导了线性函数类和再生核希尔伯特空间（RKHS）函数类的收敛速率。在两层层次结构数据和网络结构数据上的实验表明，该方法实现了更好的条件覆盖，并能适应局部异质性。

    arXiv:2605.17934v2 Announce Type: replace-cross  Abstract: We study distribution-free predictive inference for structured data with group symmetries, aiming to provide near-conditional coverage beyond observation-level exchangeability. Existing methods for structured data largely provide marginal coverage, which can mask substantial heterogeneity across observations. We introduce C-SymmPI, a unified framework that controls function-weighted coverage errors over a user-specified function class, with the flexibility to condition on any chosen representation of the observed data. We establish theoretical guarantees under both distributional invariance and distribution shift, and we derive convergence rates for linear and RKHS function classes. Experiments on two-layer hierarchical and network-structured data demonstrate improved conditional coverage and adaptation to local heterogeneity.
    
[^51]: 多准则数据驱动决策的场景理论

    Scenario theory for multi-criteria data-driven decision making

    [https://arxiv.org/abs/2604.00553](https://arxiv.org/abs/2604.00553)

    本文为多准则数据驱动决策建立了通用场景理论，其核心创新在于对各准则违反风险进行集体化处理，从而获得了显著更精确的稳健性证书。

    

    场景方法为在不确定性条件下设计解决方案提供了一个强大的数据驱动框架，并具有严格的概率稳健性保证。然而，现有理论主要针对基于单个数据集、针对解决方案的单一适用性准则来评估稳健性，而许多实际应用——包括多智能体决策问题——需要同时考虑多个准则，并基于多个数据集（每个准则对应一个数据集）来评估其稳健性。本文为多准则数据驱动决策建立了一个通用的场景理论。其核心创新在于对与违反各个准则相关的风险进行集体化处理，由此得到的稳健性证书比朴素地套用标准结果所得出的证书在精度上有显著提升。进而，这一方法能够实现对不确定性水平的更精确量化。

    arXiv:2604.00553v2 Announce Type: replace-cross  Abstract: The scenario approach provides a powerful data-driven framework for designing solutions under uncertainty with rigorous probabilistic robustness guarantees. Existing theory, however, primarily addresses assessing robustness with respect to a single appropriateness criterion for the solution based on a dataset, whereas many practical applications - including multi-agent decision problems - require the simultaneous consideration of multiple criteria and the assessment of their robustness based on multiple datasets, one per criterion. This paper develops a general scenario theory for multi-criteria data-driven decision making. A central innovation lies in the collective treatment of the risks associated with violations of individual criteria, which yields substantially more accurate robustness certificates than those derived from a naive application of standard results. In turn, this approach enables a sharper quantification of th
    
[^52]: 超越有效性：保形异常检测联合发现过程中的统计功效极限

    Beyond Validity: Statistical Power Limits in the Joint Discovery Process of Conformal Anomaly Detection

    [https://arxiv.org/abs/2603.23205](https://arxiv.org/abs/2603.23205)

    该论文将保形异常检测中评分、校准与选择三个阶段对统计功效的削弱作用纳入统一分析框架，提出“有效发现区域”概念，揭示了即使满足错误控制目标，多种因素叠加仍可能使发现功效受限。

    

    有限样本有效性是保形异常检测中错误控制的核心，但仅有有效性并不能保证具有实用价值的统计功效。我们研究了将异常评分、保形校准（转换为p值）以及在错误发现率（FDR）控制下的假设检验耦合在一起的联合发现过程，并同时研究了其校准条件化和加权扩展。贯穿这些阶段，较差的分数区分度、有限的校准数据、更强的有效性保证、协变量偏移适应以及严格的错误控制等因素会相互叠加，即使名义上的错误控制目标得以满足，统计功效仍可能降低。在先前工作的基础上，我们将理论、模拟研究与实证评估相结合，对评分、校准和选择如何塑造“有效发现区域”（即同时满足错误控制标准并达到指定功效目标的配置集合）进行了统一分析。特别地，我们证明了……（原文摘要在此处截断）

    arXiv:2603.23205v2 Announce Type: replace-cross  Abstract: Finite-sample validity is central to error control in conformal anomaly detection, but validity alone does not guarantee useful statistical power. We study the joint discovery process that couples anomaly scoring, conformal calibration into p-values, and hypothesis testing under false discovery rate control, together with its calibration-conditional and weighted extensions. Across these stages, poor score separation, limited calibration data, stronger validity guarantees, covariate-shift adaptation, and stringent error control can compound to reduce statistical power even when the nominal error-control target is met. Building on prior work, we combine theory, simulation studies, and empirical evaluation into a unified analysis of how scoring, calibration, and selection shape the valid-discovery region, the set of configurations that meet the error-control criterion while attaining a specified power target. In particular, we sho
    
[^53]: 解耦距离与网络：用于时空风险制图的图注意力-地统计学混合方法

    Decoupling Distance and Networks: Hybrid Graph Attention-Geostatistical Methods for Spatio-temporal Risk Mapping

    [https://arxiv.org/abs/2603.08393](https://arxiv.org/abs/2603.08393)

    该研究提出一种将动态图注意力网络（GATv2）与基于模型的地统计学潜在高斯空间过程相结合的混合建模框架，可同时捕捉图结构中的关系依赖性与物理距离驱动的空间依赖性，从而在时空风险制图中实现更优的预测精度和不确定性量化。

    

    精确的空间预测与严格的不确定性量化是现代空间流行病学和环境风险分析的核心。我们提出了一种具有统计学原理依据的混合建模框架，将动态图注意力网络（GATv2）基于注意力的非线性表示学习能力，与基于模型的地统计学（MBG）中的潜在高斯空间过程相融合。该框架能够联合捕捉图结构中编码的关系依赖性，以及由物理邻近性支配的连续空间依赖性。我们通过受控模拟研究和疟疾流行数据的实际分析对该模型进行评估，并将其预测精度、校准性能和不确定性量化与经典地统计学模型及独立的GATv2架构进行比较。我们的分析表明，GATv2能够捕捉复杂的非线性交互作用，但无法充分刻画残余空间依赖性，而所提出的混合框架则有效弥补了这一缺陷。

    arXiv:2603.08393v3 Announce Type: replace-cross  Abstract: Accurate spatial prediction and rigorous uncertainty quantification are central to modern spatial epidemiology and environmental risk analysis. We introduce a statistically principled hybrid modelling framework that integrates the nonlinear, attention-based representation learning capabilities of a dynamic Graph Attention Network (GATv2) with a latent Gaussian spatial process from model-based geostatistics (MBG). This framework jointly captures relational dependence encoded in graph structures and continuous spatial dependence governed by physical proximity. We evaluate the proposed model via a controlled simulation study and an applied analysis of malaria prevalence data, comparing its predictive accuracy, calibration, and uncertainty quantification against classical geostatistical models and standalone GATv2 architectures. Our analyses show that GATv2 captures complex nonlinear interactions but fails to account for residual s
    
[^54]: 可逆跳MCMC的近似反向KL传输映射

    Approximate Reverse-KL Transports for Reversible Jump MCMC

    [https://arxiv.org/abs/2512.12742](https://arxiv.org/abs/2512.12742)

    该论文提出用反向KL变分推断与条件归一化流为可逆跳MCMC构建传输提议，将模型参数嵌入饱和空间并跨维度联合学习传输映射，从而在变分传输不完美时仍能保证采样器精确瞄准跨维度后验分布。

    

    我们利用反向库尔贝克-莱布勒（反向KL）变分推断与归一化流，为可逆跳马尔可夫链蒙特卡罗（RJMCMC）开发了传输提议分布。与基于样本训练的传输式可逆跳提议不同，我们的映射拟合目标使用未归一化的模型特定后验密度的评估值以及来自易于处理的参考分布的抽样，而非先导后验样本。拟合得到的流仅用于构建Metropolis-Hastings提议；因此，即使变分传输并不完美，所得的采样器仍然瞄准精确的跨维度后验分布。我们为条件传输提议引入了一种跨维度变分推断构造：将模型特定的参数嵌入到一个饱和空间中，并通过条件归一化流在各模型维度上联合学习相应的传输映射。我们采用RealNVP耦合流，而非自回归流……

    arXiv:2512.12742v3 Announce Type: replace-cross  Abstract: We develop transport proposals for reversible jump Markov chain Monte Carlo (RJMCMC) using reverse-Kullback-Leibler variational inference with normalizing flows. Unlike sample-trained transport reversible-jump proposals, our map-fitting objectives use evaluations of unnormalized model-specific posterior densities and draws from tractable reference distributions, rather than pilot posterior samples. The fitted flows are used only to construct Metropolis-Hastings proposals; consequently, the resulting sampler targets the exact trans-dimensional posterior even when the variational transports are imperfect. We introduce a trans-dimensional variational-inference construction for conditional transport proposals. Model-specific parameters are embedded in a saturated space, and a conditional normalizing flow learns the corresponding transport maps jointly across model dimensions. We use RealNVP coupling flows, unlike autoregressive flo
    
[^55]: 基于伸缩比率估计的拖网过程仿真推断方法

    Simulation-based inference via telescoping ratio estimation for trawl processes

    [https://arxiv.org/abs/2510.04042](https://arxiv.org/abs/2510.04042)

    该论文提出了一种基于伸缩比率估计的快速、准确且样本高效的仿真推断框架，能够对拖网过程等难以处理的随机过程进行摊销式后验推断，并提供可靠的置信区域。

    

    大型复杂数据集的日益丰富，引发了人们对能够刻画边际偏度、非高斯尾部、长记忆乃至非马尔可夫动力学等典型统计特征的时间随机过程的浓厚兴趣。尽管此类模型通常易于模拟，但参数估计仍然充满挑战。基于仿真的推断为解决这一问题提供了有前景的途径，但现有方法通常需要大量训练数据或复杂的模型架构，且其给出的置信（可信）区域往往无法达到名义水平，这使得人们对这些模型所针对的核心特征的估计可靠性产生质疑。为应对这些挑战，我们提出了一种快速、准确且样本高效的仿真推断框架，用于对难以处理的随机过程进行摊销式后验推断。所提出的方法主要依赖两个步骤：首先，我们学习后验密度……

    arXiv:2510.04042v3 Announce Type: replace-cross  Abstract: The growing availability of large and complex datasets has increased interest in temporal stochastic processes that can capture stylized facts such as marginal skewness, non-Gaussian tails, long memory, and even non-Markovian dynamics. While such models are often easy to simulate from, parameter estimation remains challenging. Simulation-based inference (SBI) offers a promising way forward, but existing methods typically require large training datasets or complex architectures and frequently yield confidence (credible) regions that fail to attain their nominal values, raising doubts on the reliability of estimates for the very features that motivate the use of these models. To address these challenges, we propose a fast and accurate, sample-efficient SBI framework for amortized posterior inference applicable to intractable stochastic processes. The proposed approach relies on two main steps: first, we learn the posterior densit
    
[^56]: 理解局部SGD中的外层优化器：学习率、动量与加速

    Understanding Outer Optimizers in Local SGD: Learning Rates, Momentum, and Acceleration

    [https://arxiv.org/abs/2509.10439](https://arxiv.org/abs/2509.10439)

    本文系统研究了局部SGD中外层优化器的角色，证明了新的收敛性保证，揭示了外层学习率、动量与加速机制的选择对算法性能的关键影响。

    

    现代机器学习通常需要在大批量、分布式数据和大规模并行计算硬件（如移动设备及其他边缘设备或分布式数据中心）上进行训练。在这种场景下，通信成为主要瓶颈，而局部随机梯度下降（Local SGD）等方法在减少这种额外通信开销方面展现出巨大潜力。局部SGD由三个部分组成：局部优化过程、聚合机制，以及利用节点聚合更新来生成新模型的外层优化器。尽管已有大量文献研究局部优化过程中超参数的影响，但外层优化器及其超参数的选择仍不明确。我们研究了外层优化器在局部SGD中的作用，并为该算法证明了新的收敛性保证。特别地，我们证明调整外层学习率可以……

    arXiv:2509.10439v3 Announce Type: replace  Abstract: Modern machine learning often requires training with large batch size, distributed data, and massively parallel compute hardware (like mobile and other edge devices or distributed data centers). Communication becomes a major bottleneck in such settings but methods like Local Stochastic Gradient Descent (Local SGD) show great promise in reducing this additional communication overhead. Local SGD consists of three parts: a local optimization process, an aggregation mechanism, and an outer optimizer that uses the aggregated updates from the nodes to produce a new model. While there exists an extensive literature on understanding the impact of hyperparameters in the local optimization process, the choice of outer optimizer and its hyperparameters is less clear. We study the role of the outer optimizer in Local SGD, and prove new convergence guarantees for the algorithm. In particular, we show that tuning the outer learning rate allows us 
    
[^57]: COBRA：确保策略性智能体真实上报的上下文老虎机算法

    COBRA: Contextual Bandit Algorithm for Ensuring Truthful Strategic Agents

    [https://arxiv.org/abs/2505.23720](https://arxiv.org/abs/2505.23720)

    该论文提出了无需金钱激励即可抑制策略性智能体虚假上报行为的上下文老虎机算法 COBRA，其在真实上报情形下具有次线性遗憾且不会淘汰真实智能体。

    

    本文研究了涉及多个智能体的上下文老虎机问题，其中学习器依次观察上下文以及各智能体上报的臂，然后选择能够最大化系统整体奖励的臂。现有的大多数上下文老虎机研究假设智能体总是真实地上报其臂，这在许多现实应用中并不符合实际。例如，考虑一个拥有多个卖家的在线平台，一些卖家可能会歪曲产品特征以最大化自身收益，例如让平台优先向用户推荐他们的产品。为了应对这一挑战，我们提出了一种名为 COBRA 的算法，用于处理涉及策略性智能体的上下文老虎机场景，该算法无需任何金钱激励即可抑制智能体的策略性行为。在真实上报的情况下，COBRA 具有次线性遗憾，并且以高概率永远不会淘汰真实上报的智能体。在过度上报的情况下，COBRA 的……（原文摘要至此截断）

    arXiv:2505.23720v2 Announce Type: replace-cross  Abstract: This paper considers a contextual bandit problem involving multiple agents, where a learner sequentially observes the contexts and the agents' reported arms, and then selects the arm that maximizes the system's overall reward. Most existing work in contextual bandits assumes that agents always truthfully report their arms, which is unrealistic in many real-life applications. For instance, consider an online platform with multiple sellers; some sellers may misrepresent product features to maximize reward, such as having the platform preferentially recommend their products to its users. To address this challenge, we propose an algorithm, COBRA, for contextual bandit settings involving strategic agents that disincentivizes their strategic behavior without using any monetary incentives. Under truthful reporting, COBRA has sub-linear regret and, with high probability, never eliminates a truthful agent. Under over-reporting, COBRA's 
    
[^58]: 模型排序：基于嵌套模型原理的复杂度管理

    Model Sorting: Complexity Management Using the Principle of Nested Models

    [https://arxiv.org/abs/2409.09674](https://arxiv.org/abs/2409.09674)

    本文提出基于嵌套模型独特性质的NER和S-NER模型选择方法，证明了相继嵌套模型最小经验风险之差的PAC界，能以高概率选出包含风险最小化预测器的最简约模型。

    

    我们提出了一种为数据选择最佳模型的新方法。基于嵌套模型的独特性质，我们找到了包含风险最小化预测器的最简约模型。我们证明了两个相继嵌套模型的最小经验风险之差（称为相继经验超额风险）存在概率近似正确（PAC）界。基于这些界，我们提出了一种称为嵌套经验风险（NER）的模型阶数选择方法。使用排序NER（S-NER）方法对模型进行智能排序，可以降低最小风险。我们建立了一种检验方法，用于判断模型的进一步扩展是否可能降低最小可实现风险，为模型增长提供了有原则的准则。NER和S-NER分别能以高概率选出真实的模型阶数以及包含风险最小化预测器的最简约模型。我们将S-NER应用于线性回归。

    arXiv:2409.09674v2 Announce Type: replace  Abstract: We propose a novel approach to select the best model for the data. Based on the exclusive properties of nested models, we find the most parsimonious model containing the risk-minimizing predictor. We prove the existence of probable approximately correct (PAC) bounds on the difference of the minimum empirical risk of two successive nested models, termed successive empirical excess risk. Based on these bounds, we propose a model order selection method called nested empirical risk (NER). Using the sorted NER (S-NER) method to sort models intelligently, the minimum risk decreases. We establish a test for deciding whether further expansion of the model is likely to decrease the minimum achievable risk, providing a principled criterion for model growth. With high probability, NER and S-NER choose the true model order and the most parsimonious model containing the risk-minimizing predictor, respectively. We apply S-NER to linear regression 
    
[^59]: 关于无限假设集的Rashomon比率

    On the Rashomon ratio of infinite hypothesis sets

    [https://arxiv.org/abs/2404.17746](https://arxiv.org/abs/2404.17746)

    本文将Rashomon比率的研究从有限分类器族推广到无限分类器族，证明较大的Rashomon比率能够在不显著增加经验损失的前提下通过随机子集选取来提升泛化能力，并通过正态分布类别分类等两个例子量化了这一比率。

    

    给定一个分类问题和一组分类器，Rashomon比率衡量的是损失低于给定阈值的分类器所占的比例。以往的工作已经探讨了在有限分类器族情形下较大Rashomon比率所带来的优势。本文考虑了更一般的情况，即无限分类器族的情形。我们证明，较大的Rashomon比率可以保证：从该分类器族的随机子集中选取经验准确率最高的分类器——这一做法很可能提升泛化能力——不会使经验损失增加过多。我们通过两个涉及无限分类器族的例子对Rashomon比率进行了量化，以说明该比率较大的情形。在第一个例子中，我们估计了使用仿射分类器对正态分布类别进行分类时的Rashomon比率。在第二个例子中，我们针对一个经过修改的分类问题得到了其Rashomon比率的下界（原文摘要在此处被截断）。

    arXiv:2404.17746v2 Announce Type: replace  Abstract: Given a classification problem and a family of classifiers, the Rashomon ratio measures the proportion of classifiers that yield less than a given loss. Previous work has explored the advantage of a large Rashomon ratio in the case of a finite family of classifiers. Here we consider the more general case of an infinite family. We show that a large Rashomon ratio guarantees that choosing the classifier with the best empirical accuracy among a random subset of the family, which is likely to improve generalizability, will not increase the empirical loss too much. We quantify the Rashomon ratio in two examples involving infinite classifier families in order to illustrate situations in which it is large. In the first example, we estimate the Rashomon ratio of the classification of normally distributed classes using an affine classifier. In the second, we obtain a lower bound for the Rashomon ratio of a classification problem with a modifi
    

