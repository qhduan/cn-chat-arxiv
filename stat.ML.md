# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [LARVAE: Lightweight Aligned Residual Variational Autoencoders](https://arxiv.org/abs/2612.31244) | 提出LARVAE框架，在冻结LLM上通过轻量级LoRA适配器构建变分自编码器，并对齐适配模型的残差（而非完整隐藏状态）到外部参考分布，从而有效分离和控制文档的主题与语言等可解释属性。 |
| [^2] | [Topology of spatiotemporal trajectories](https://arxiv.org/abs/2612.31211) | 本文提出了一种基于三参数持续同调扩展的时空数据集综合指纹方法，利用最小表示和Gröbner基构建稀疏的时空持久景观表示，能够捕捉静态方法无法察觉的微妙时间行为。 |
| [^3] | [CLASP: Elastic Shape Clustering of Closed Curves](https://arxiv.org/abs/2612.31135) | CLASP是一个面向闭合曲线弹性形状聚类的统一框架，通过条件数良好的高斯-牛顿回缩、基于FFT的最优种子搜索和不变的振幅-相位分解提供可证明的理论保证，并结合无标签多特征共识融合完成聚类分析。 |
| [^4] | [A scalable architecture for learning economic world models](https://arxiv.org/abs/2612.31123) | 本文提出了一种可随算力扩展的经济世界模型构建架构，旨在突破宏观经济预测五十年来的停滞，推动机器学习在经济领域的应用。 |
| [^5] | [Score Learning for Riemannian Diffusion Models via Malliavin Calculus](https://arxiv.org/abs/2612.30829) | 本文利用Malliavin微积分在黎曼流形上建立了Bismut型得分表示，解决了流形上转移密度缺乏闭式解导致去噪得分匹配训练目标难以计算的问题，并给出了基于自动微分计算测地随机游走训练目标的通用算法。 |
| [^6] | [A Single Label is All You Need: Density-based Label Propagation on Vision Transformer Embeddings](https://arxiv.org/abs/2612.30763) | 该论文将基于图的半监督学习（稀疏图标签传播与因子分析器混合模型）与DINOv3自监督视觉Transformer嵌入相结合，仅需极少标签甚至单个标签即可完成图像分类，且由于参数冻结和次线性变分优化，训练极为高效（ImageNet-1k仅需不到十小时GPU时间）。 |
| [^7] | [Bayesian Inference for Block-Regularized Cross-Validation: Model Evaluation and Selection in Text Learning](https://arxiv.org/abs/2612.30736) | 本文提出块正则化交叉验证（m×2 BCV）方法，并建立统一的贝叶斯推断框架，利用Dirichlet-多项模型和KL散度量化文本数据切分中类别标签分布的一致性并刻画最小样本量，从而为文本学习的模型评估与选择提供定量统计推断。 |
| [^8] | [A Bias-Variance Perspective on Diffusion Models and Flow Matching](https://arxiv.org/abs/2612.30701) | 该论文通过对估计速度场进行偏差-方差分解，分离出结构偏差、估计方差及其交互作用，并给出了流匹配（FM）在小样本量下风险更低、去噪分数匹配（VP-DSM）在大样本量下风险更低的充分条件。 |
| [^9] | [The information cost of depth in random ReLU networks](https://arxiv.org/abs/2612.30696) | 本文量化了随机ReLU网络中深度的信息代价，证明在无限宽度模型下从带噪声激活向量恢复输入的最优最坏情况误差为 $\min\{R,\eta/a_L\}$，其中特征尺度 $a_L\sim3\pi/(2L)$ 随深度增加而减小，表明更深的网络能以更高精度保留输入信息。 |
| [^10] | [Learning a Shared Beam-Pair Subset with Beamforming Gain Guarantees](https://arxiv.org/abs/2612.30613) | 该论文提出一种离线学习跨用户共享波束对子集的方法，通过保形校准保证新用户以至少 $1-\delta$ 的概率找到与全码本最优增益相差不超过 $\epsilon$ dB 的波束对，部署后无需用户特定辅助信息或在线模型推断。 |
| [^11] | [FNUG: Factor-Neutral Update Gating for Anchored Option Hedging](https://arxiv.org/abs/2612.30542) | 提出因子中性更新门控（FNUG），通过有界调整、delta-vega零空间投影和信任门控，使神经网络策略围绕经典delta-vega对冲锚点进行受控更新，在不偏离经典控制的前提下利用更丰富的期权链信息来控制尾部损失。 |
| [^12] | [Generalized Tensor Factor Networks](https://arxiv.org/abs/2612.30540) | 本文提出了广义张量因子网络（GTFNs），一类具有跨模态可学习、可分离噪声的概率 CP 分解模型，通过变分 EM 更新和沿似然对称轨道最大化证据下界的对称性步骤，实现对张量与矩阵数据中多维簇（多聚类）的自动发现，无需手动阈值。 |
| [^13] | [Learning Quantum Boltzmann Machines from Certified Phase-Estimation Gibbs Samplers](https://arxiv.org/abs/2612.30513) | 该论文将窗口化量子相位估计采样器的接受态建模为能量相关畸变加权的吉布斯态，用其对数散布刻画并控制梯度偏差，给出了带分项误差保证的投影梯度学习框架，并通过凸优化与区间算术认证了接近理论最优的采样窗口设计。 |
| [^14] | [BRAID: Weaving Multiple Solution Branches in Multi-Modal PDEs](https://arxiv.org/abs/2612.30443) | 提出BRAID——首个纯物理驱动、无需数据的变分框架，通过类别分支后验、稀疏高斯过程潜变量与扩散桥的耦合，将离散分支不确定性与分支内连续不确定性解耦，解决多模态偏微分方程求解中的模式坍缩问题。 |
| [^15] | [Consistent Hub Community Detection in Ultra-sparse Preferential-Attachment Networks](https://arxiv.org/abs/2612.30402) | 针对具有社区结构的分块优先连接网络，本文证明了恢复所有顶点的社区标签几乎不可能，但提出了一种基于邻居经验度分布的出奇简单却高效的算法，可同时精确恢复所有枢纽顶点的社区标签。 |
| [^16] | [Post-Processing Guarantees for Classification under Linear-Fractional Performance Metrics](https://arxiv.org/abs/2612.30340) | 本文针对F分数、Jaccard指数等线性分数度量下的二分类问题，证明最优分类器具有基于回归函数的阈值结构，将不可分解优化问题化简为单一标量阈值的估计，且该阈值可通过仅依赖边际分布的不动点方程利用无标签数据估计并给出有限样本保证。 |
| [^17] | [When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation](https://arxiv.org/abs/2612.30107) | 本文证明，在共同输入上对候选模型与参考模型进行同步评估，可借助两者损失之差的轻尾性显著提升基于期望短缺（ES）的模型选择速率，达到独立评估在重尾边际损失下无法实现的最优极小极大遗憾。 |
| [^18] | [Online Graph Classification with One-Bit Feedback: A Graph Convolutional Bandit Approach](https://arxiv.org/abs/2612.30104) | 该论文提出矩传输（MT）方法，解决图编码器更新导致的分类头不确定性与当前特征不一致的问题，实现了可逆特征变换下的预测与决策不变性，并显著提升了在线图分类的决策质量。 |
| [^19] | [Reflected Fenchel-Young Conformal Calibration for Decision-Aware Contextual Robust Optimization](https://arxiv.org/abs/2612.30058) | 提出反射Fenchel-Young保形分数用于决策感知的上下文鲁棒优化，该分数可精确分解决策性能，同时克服了基于残差校准的过度保守性以及基于遗憾校准无法改变决策的局限。 |
| [^20] | [Agent-Agnostic Inference](https://arxiv.org/abs/2612.30056) | 提出了“智能体无关推断”框架，通过智能体随机化检验为AI智能体驱动的科学研究提供对智能体和预指定提示词统一成立的有限样本统计保证。 |
| [^21] | [Optimal All-Time Approximation and Width Separation in Fixed ReLU Recurrences](https://arxiv.org/abs/2612.30035) | 该文证明了一个固定宽度的单层ReLU递归（带仿射读出）在仅接收一次输入的情况下，能在每个时间步以最优速率(1+t)^{-s/d}逼近Hölder、Sobolev及Besov球上的目标函数，并给出定点量化下的速率退化结果与宽度分离结论。 |
| [^22] | [ChronoSync: Recovering Long-Horizon Coupled Dynamics via Cross-Field Synchronization of Decoupled Diffusion Models](https://arxiv.org/abs/2612.30031) | ChronoSync 是一种推理算法，通过在每个去噪步骤中用算子分裂同步多个独立训练的解耦滚动扩散模型，仅凭单场条件轨迹即可恢复耦合多物理场 PDE 的长时程联合动力学，并借助李括号分析给出了扰动跨滚动传播的递归误差界。 |
| [^23] | [Trust-Region Interior-Point Stochastic Sequential Quadratic Programming for Expectation Constrained Optimization with Heavy-Tailed Noise](https://arxiv.org/abs/2612.29905) | 该论文提出了信赖域内点随机序列二次规划方法（TR-IP-SSQP），通过结合基于动量的随机估计与定制归一化技术，在仅要求噪声具有有界p阶矩（p∈(1,2]）的重尾噪声条件下，实现了对含等式和不等式期望约束的随机非线性优化问题的有效求解。 |
| [^24] | [From Lyapunov Analysis to Algorithm Design in two-sided PL Minimax Optimization](https://arxiv.org/abs/2612.29762) | 该论文的核心创新是将李雅普诺夫函数从收敛性验证工具转变为算法设计工具，通过可计算的替代李雅普诺夫函数推导出单循环算法TALDA，在双侧PL条件下实现线性收敛，且速率显式依赖交叉平滑常数，在弱耦合极小极大问题上获得更优的收敛保证。 |
| [^25] | [QC PRISM Atlas: Budgeted Active Mapping of Dynamical Regimes and Transition Boundaries](https://arxiv.org/abs/2612.29736) | 该论文提出QC PRISM Atlas与Budgeted Evidence Atlas算法，证明了状态区域族发现、内部区域预测与转变边界定位是相互独立的目标（无法用单一评分评判），从而在有限计算预算下实现对非线性动力系统完整相图的主动绘制。 |
| [^26] | [Optimizers through the Lens of Fixed-Point Iterations](https://arxiv.org/abs/2612.29715) | 本文提出基于惯性不动点迭代（iKM）的统一框架来理解各种动量方法，并据此推导出新型“动量的动量”（M2）优化器，在大语言模型训练中始终优于专门的动量方法，且配合迭代相关超参数调度可获得进一步提升。 |
| [^27] | [L1-Regularized Logistic Regression and Conditional Mutual Information for Candidate Parent Selection in the K2 Algorithm](https://arxiv.org/abs/2612.29687) | 该论文提出用L1正则化逻辑回归估计马尔可夫毯并结合条件互信息准则为K2算法筛选候选父节点，显著缩小搜索空间、减少虚假边，从而提升贝叶斯网络结构学习的准确性和效率。 |
| [^28] | [Selecting Weight Decay Parameters in a Single Pass](https://arxiv.org/abs/2612.29615) | 提出了一种在单次梯度下降中交替更新模型和正则化参数、从而自动选择权重衰减参数的算法，可替代昂贵的网格搜索并无调参加速grokking。 |
| [^29] | [Action-coordinate world models for precise control from offline data](https://arxiv.org/abs/2612.29612) | 该论文提出“动作坐标”潜在表示，让动作在其中线性作用且目标位于原点，从而把结构从规划器转移到表示中，使世界模型能够仅凭离线数据实现精确控制。 |
| [^30] | [The Discrete-Continuous Choice Neural Network (DCC-NN): A Neural Network-Assisted Kuhn-Tucker Demand Model](https://arxiv.org/abs/2612.29377) | 本文提出离散-连续选择神经网络（DCC-NN），在MDCEV模型的基准效用中引入跨商品共享的神经网络，以缓解基准效用先验误设问题，同时保留模型的似然、预算约束、角点概率与福利度量，实验表明它能显著恢复因误设而损失的模型拟合度。 |
| [^31] | [Operator representations of maximal-update limits for neural networks and pathwise continuous couplings with uniform error bounds on compacta](https://arxiv.org/abs/2612.28452) | 该论文通过为隐藏边每个方向构造独立高斯映射与传输算子，建立了μP参数化下神经网络无限宽度激活场的算子表示，并证明了在整个输入域上具有C^1/连续路径且在紧集上误差一致有界的有限宽度耦合。 |
| [^32] | [How Deep Should We Retest? A Precision Phase Transition in Learning from Repeated Feedback](https://arxiv.org/abs/2612.27957) | 该论文揭示了“再试还是采用已知备选方案”这一学习问题中的精度相变：只有当允许的额外重测深度达到 Ω(n) 量级时，达到精度 ε 的极小极大代价才是 Θ(ε^{-2})，且全部十六项结果均经 Lean 4 形式化验证。 |
| [^33] | [Multi-Step Data Forging and Sequential Auditing for Machine Unlearning](https://arxiv.org/abs/2612.23851) | 本文研究机器遗忘中的 $k$ 步数据伪造攻击——替换样本先偏离原始参数轨迹制造“已遗忘”假象再返回原轨迹——并借助二阶变分矩阵 $\mathbf{M}_k$ 界定可伪造数据序列集合的体积，从而为遗忘真实性的顺序审计提供理论基础。 |
| [^34] | [Pypomp: Inference for partially observed Markov process models in Python with JAX](https://arxiv.org/abs/2612.07757) | Pypomp是一个基于JAX的Python库，用于非线性非高斯部分可观测马尔可夫过程模型的统计推断，其单GPU性能相当于16,000个CPU核心，并提供具有可调偏差-方差权衡的可微分粒子滤波器。 |
| [^35] | [Interpolation and Separability Thresholds of Bradley-Terry Regression on Comparison Graphs](https://arxiv.org/abs/2612.03258) | 该论文将成对比较数据表示为图，并证明Bradley-Terry回归的插值与可分性阈值由比较图的秩（即独立分数差值的数量）决定，而非传统的样本数量。 |
| [^36] | [Sharp recovery thresholds for planted cliques and dense subgraphs in random geometric graphs](https://arxiv.org/abs/2612.01032) | 本文在固定维度环面上的随机几何图中，针对植入 $k$-团与植入稠密子图模型建立了精确与近似精确恢复的尖锐信息论阈值，证明几何结构相比经典 Erdős–Rényi 设定显著放宽了恢复条件，且所有阈值均可由多项式时间算法达到。 |
| [^37] | [When Does Subspace Direction Matter for LoRA? Regime Analysis of the Magnitude Principle in Few-Shot Adaptation](https://arxiv.org/abs/2611.23428) | 本文证明LoRA初始子空间方向的重要性取决于情境：在少样本且初始化子空间能捕捉任务结构时方向对齐至关重要，并提出对齐系数ρ来预测增益、以及PivotLoRA进行任务对齐初始化。 |
| [^38] | [Close and Sort: Exact Maximum-Likelihood Aggregation of Cyclic Rank-Two Preferences](https://arxiv.org/abs/2611.10538) | 该论文提出CloseSort算法，通过将秩二对数几率矩阵解释为闭合多边形的边向量并进行极角排序，在O(n log n)时间内精确求解含循环偏好的最大似然排名聚合问题。 |
| [^39] | [A Law of Robustness for Log-Concave Covariates](https://arxiv.org/abs/2611.03653) | 本文将鲁棒性定律对协变量分布的要求从高斯集中性放宽至指数集中性，证明对数凹协变量在参数网络复杂度 Q ≤ 61n 时同样满足 √(nd/p) 的 Lipschitz 下界，并刻画了 Q ≥ n 时出现的 √(n/Q) 额外损失因子。 |
| [^40] | [Estimating Implicit Expected Log Density Ratios](https://arxiv.org/abs/2610.38151) | 本文提出期望对数密度比（ELDR）这一新概念，揭示了许多天真使用密度比估计（DRE）的问题实为ELDR估计任务，证明了有限样本ELDR估计的根本性限制，并指出基于DRE的典型方法不适用于此任务，从而为定制化ELDR估计器奠定理论基础。 |
| [^41] | [Nash Social Welfare for Multi Armed Bandits: Trajectory-wise Expected and High Probability Regret](https://arxiv.org/abs/2610.07737) | 该论文提出了一种新的“轨迹级纳什遗憾”度量，通过先对完整奖励样本路径取几何平均再求期望，弥补了现有度量忽略各轮奖励联合分布的缺陷，并借助詹森不等式证明其严格强于原有度量，从而更忠实地体现纳什社会福利的公平性目标。 |
| [^42] | [Your Model Already Knows Don't Teach It, Learn to Ask It: Soft Prompting for Few-Shot Adaptation of Vision-Language Models](https://arxiv.org/abs/2609.11310) | 该论文发现，将少量可学习的软提示词元放置在视觉与文本词元的跨模态边界处并以空格词元初始化，仅需约七千个可训练参数即可在域外少样本目标检测中匹敌最佳LoRA微调配置，同时将训练参数减少超过两万倍。 |
| [^43] | [Learning reshapes power-law anisotropy in internal representations](https://arxiv.org/abs/2608.15239) | 该论文通过精确求解两层线性网络的学习动态，揭示了幂律各向异性在内部表示中的形成机制，并发现特征学习机制下指数呈现非单调且多阶段演化，而惰性机制下行为不同。 |
| [^44] | [Leveraging generative models to assist Monte Carlo sampling](https://arxiv.org/abs/2608.07648) | 本教程综述探讨了将归一化流和扩散模型等生成模型作为采样工具来辅助蒙特卡洛采样的新范式，以应对高维及多模态分布采样中的挑战。 |
| [^45] | [When Does Trajectory-Level Supervision Permit Efficient Offline Reinforcement Learning?](https://arxiv.org/abs/2606.18531) | 该论文提出了 OPAC 悲观 actor-critic 算法，证明在仅有轨迹级结果标签（如任务成败或人类偏好）的弱监督下，通过联合学习潜在每步奖励，可在单策略覆盖下以 Õ(H⁴C_sa/ε²) 条轨迹的样本复杂度找到 ε-最优策略，并给出了匹配的下界。 |
| [^46] | [Stable and Scalable Probabilistic Numerical Solvers for Stiff and High-Dimensional ODEs](https://arxiv.org/abs/2606.08203) | 本文提出无矩阵更新步骤与迭代重线性化两种互补策略，开发出既稳定又能线性扩展的概率ODE求解器，解决了刚性与高维常微分方程求解中稳定性与可扩展性不可兼得的难题。 |
| [^47] | [Your SaaS Is an Insurance Product: An Actuarial Framework and Empirical Evidence from AI Subscriptions](https://arxiv.org/abs/2605.16699) | 该论文提出将SaaS（尤其是AI订阅服务）视为保险产品的精算框架，并通过对数十亿次API调用的实证分析证明：使用量上限会逆转客户池汇聚的经济逻辑，使服务现有客户比扩大客户规模更有价值，同时给出了准备金规模的计算方法。 |
| [^48] | [Differentially Private Model Merging](https://arxiv.org/abs/2604.20985) | 该论文提出两种无需额外训练的后处理方法（随机选择与线性组合），可将一组具有不同隐私权衡的已有模型合并，生成满足任意目标差分隐私要求的新模型，并通过 Rényi 差分隐私核算精确刻画了隐私/效用权衡。 |
| [^49] | [A Self-Contained Proof of the Portmanteau Theorem](https://arxiv.org/abs/2604.00848) | 本文提出了 Portmanteau 定理的一个自包含的循环证明，通过借助 Skorokhod 表示定理与标准收敛定理替代零散的 ε-δ 逼近，使整个论证保持严格的概率性。 |
| [^50] | [Constrained and Composite Sampling via Proximal Sampler](https://arxiv.org/abs/2602.14478) | 该论文提出基于近端采样器的框架，通过上图提升、割平面方法与拒绝采样，实现了凸集上约束采样及复合密度 $e^{-f-h}$ 的采样，且仅需分离、求值和次梯度预言机，摆脱了对投影和障碍函数的依赖。 |
| [^51] | [Spectral Bayesian Regression on the Sphere](https://arxiv.org/abs/2601.20528) | 该论文首次对球面上采用截断各向同性高斯先验的贝叶斯回归中精确的非对角高斯后验给出了有限样本的极小极大最优收缩率分析，并证明通过边际似然自动选择截断水平、谱衰减和先验尺度等超参数，可在整个Sobolev球类上一致地实现相差至多一个对数因子的极小极大后验收缩率。 |
| [^52] | [An Accelerated Fixed-Point-Based Framework with Stale-Memory Oracles for Asynchronous Algorithms](https://arxiv.org/abs/2512.13547) | 该论文提出了一种结合Nesterov加速技术与KM不动点迭代、并支持陈旧异步预言机的新框架，将收敛率从经典的O(1/k)提升至O(1/k²)。 |
| [^53] | [Enhancing Signal Proportion Estimation Through Leveraging Arbitrary Covariance Structures](https://arxiv.org/abs/2507.11922) | 本文提出了一种新型的信号比例估计方法，通过引入主因子近似技术来利用变量间任意的协方差依赖结构，使得估计器在各种稀疏性水平和依赖条件下都能取得更好的性能。 |
| [^54] | [Pointwise confidence estimation in the non-linear $\ell^2$-regularized least squares](https://arxiv.org/abs/2506.07088) | 本文针对非线性 $\ell^2$ 正则化最小二乘的局部极小值点提出了高概率、非渐近的逐点置信界，通过逆 Hessian 加权范数刻画测试点与训练数据的相似度，是经典线性置信区间 $x^{\top}\text{Cov}^{-1}x$ 的非渐近推广。 |
| [^55] | [Uncovering Bias Mechanisms in Observational Studies](https://arxiv.org/abs/2506.01191) | 本研究提出利用偏差大小与干扰函数估计器预测性能之间的关系来区分常见因果偏差来源（如隐藏混杂或参与者选择），为揭示观察性研究中偏差背后的潜在机制提供了新方法。 |
| [^56] | [Progression: an extrapolation principle for regression](https://arxiv.org/abs/2410.23246) | 该论文基于尾部依赖性理论提出了一种名为 progression 的新颖半参数外推原理，通过数据自适应的边际变换，在训练数据范围之外为回归预测的近似误差提供理论保证。 |
| [^57] | [Agnostic Membership Query Learning with Nontrivial Savings: New Results, Techniques](https://arxiv.org/abs/2311.06690) | 本文针对不可知学习前沿的试金石类提出了多个带成员查询的高效学习算法，其中核心成果是为由至多 n^0.99 个次对数度 k 多项式阈值函数门组成的电路给出了运行时间 2^(n-s(n))（节省量 s(n) 约为 n/(k+1)）的不可知学习算法，实现了相对平凡 2^n 运行时间的非平凡计算节省。 |
| [^58] | [Designing Decision Support Systems Using Counterfactual Prediction Sets.](http://arxiv.org/abs/2306.03928) | 本文提出了一种基于反事实预测集的决策支持系统设计方法，不同于传统的单一标签预测，它使用符合预测器构建预测集，并引导人类专家从中选择标签值。 |

# 详细

[^1]: LARVAE：轻量级对齐残差变分自编码器

    LARVAE: Lightweight Aligned Residual Variational Autoencoders

    [https://arxiv.org/abs/2612.31244](https://arxiv.org/abs/2612.31244)

    提出LARVAE框架，在冻结LLM上通过轻量级LoRA适配器构建变分自编码器，并对齐适配模型的残差（而非完整隐藏状态）到外部参考分布，从而有效分离和控制文档的主题与语言等可解释属性。

    

    大语言模型（LLM）的隐藏状态编码了丰富的语义和风格属性，但这些因素在单一激活空间中深度纠缠。我们提出一个简单而有效的框架，通过适配冻结的预训练LLM来分离和控制文档的可解释属性（如主题和语言）。我们的方法使用附着在冻结Qwen2.5主干上的轻量级LoRA适配器构建变分自编码器（VAE），该主干充当编码器和前缀条件解码器。为了解耦特定属性，我们将潜变量对齐到外部参考分布。然而，我们没有使用完整的适配后隐藏状态 h_LoRA，而是对齐适配模型相对于冻结基础模型的残差 Δh = h_LoRA - h_base。作为案例研究，我们展示了所提出的LARVAE架构如何将主题信息与语言信息分离……

    arXiv:2612.31244v1 Announce Type: new  Abstract: The hidden states of large language models (LLMs) encode rich semantic and stylistic attributes, yet these factors are deeply entangled within a single activation space. We introduce a simple and effective framework for isolating and controlling interpretable attributes of documents such as topic and language by adapting a frozen, pretrained LLM. Our approach builds a variational autoencoder (VAE) using lightweight LoRA adapters attached to a frozen Qwen2.5 backbone, which serves as an encoder and a prefix-conditioned decoder. To disentangle specific attributes, we align the latents to external reference distributions. However, instead of using the full adapted hidden state $h_{\text{LoRA}}$, we align the residual $\Delta h = h_{\text{LoRA}} - h_{\text{base}}$ of the adapted model relative to the frozen base model. As a case study, we show how the proposed LARVAE architecture separates topical information from language information when t
    
[^2]: 时空轨迹的拓扑学

    Topology of spatiotemporal trajectories

    [https://arxiv.org/abs/2612.31211](https://arxiv.org/abs/2612.31211)

    本文提出了一种基于三参数持续同调扩展的时空数据集综合指纹方法，利用最小表示和Gröbner基构建稀疏的时空持久景观表示，能够捕捉静态方法无法察觉的微妙时间行为。

    

    持续同调（PH）是拓扑数据分析中的一种工具，用于在多个尺度上描述数据集的形状。尽管持续同调取得了巨大成功，但其应用通常集中在自然系统的静态空间行为上。对于现实世界的适用性而言，数据分析工具能够同时捕获动态和空间行为往往是至关重要的。在这里，我们利用计算代数和拓扑学领域的最新理论进展，实现了持续同调的三参数扩展，为时空数据集提供了全面的指纹。我们基于最小表示和Gröbner基开发了时空持久景观的稀疏表示，并将该框架扩展到森林云以适应分支轨迹。我们在一系列合成示例上展示了这种指纹，表明它能够区分静态方法无法察觉的微妙时间行为。

    arXiv:2612.31211v1 Announce Type: cross  Abstract: Persistent homology (PH) is a tool in topological data analysis which describes the shape of data sets at multiple scales. While PH has been hugely successful, its applications have typically focused on static spatial behavior of natural systems. For real world applicability, it is often essential for data analytic tools to capture, simultaneously, dynamic and spatial behavior. Here we leverage recent theoretical developments in computational algebra and topology to implement a 3-parameter extension to PH that provides a comprehensive fingerprint of spatiotemporal data sets. We develop a sparse representation of spatiotemporal persistence landscapes based on minimal presentations and Gr\"obner bases, and extend the framework to forest clouds to accommodate branching trajectories. We illustrate this fingerprint on a range of synthetic examples, showing that it distinguishes subtle temporal behaviors that remain invisible to static metho
    
[^3]: CLASP：闭合曲线的弹性形状聚类

    CLASP: Elastic Shape Clustering of Closed Curves

    [https://arxiv.org/abs/2612.31135](https://arxiv.org/abs/2612.31135)

    CLASP是一个面向闭合曲线弹性形状聚类的统一框架，通过条件数良好的高斯-牛顿回缩、基于FFT的最优种子搜索和不变的振幅-相位分解提供可证明的理论保证，并结合无标签多特征共识融合完成聚类分析。

    

    我们提出了CLASP，一个用于闭合曲线聚类分析的新型统一框架。闭合曲线是指描绘环路并回到起点的函数数据，常见于心向量图、心脏成像和肺活量测定等应用中。我们的框架特色包括：作用于闭合流形的环境高斯-牛顿回缩方法，我们证明其格拉姆矩阵具有一致良好的条件数；基于FFT的种子搜索，当候选集宽度足以约束弹性增益时，可证明其候选集包含最优起始点，且计算成本仅为穷举搜索的一小部分；以及一种可证明保持不变的振幅-相位分解，将曲线的几何形状与其时间信息分离开来。此外，我们还引入了一个组合聚类层，它结合九个标准特征通道，通过两条互补的加权共识路径进行无标签融合，并在全程使用固定默认超参数的情况下将其仲裁为单一划分。

    arXiv:2612.31135v1 Announce Type: new  Abstract: We introduce CLASP, a novel unified framework for cluster analysis of closed curves, functional data that trace a loop and return to their starting point, arising in applications such as vectorcardiography, cardiac imaging, and spirometry. Our framework features an ambient Gauss-Newton retraction onto the closure manifold, whose Gram matrix we show to be uniformly well conditioned; an FFT-based seed search whose candidate set provably contains the optimal starting point whenever its width bounds the elastic gain, at a fraction of the cost of exhaustive search; and a provably invariant amplitude-phase decomposition that separates the geometry of a curve from its timing. Additionally, we incorporate a compositional clustering layer that combines nine standard feature channels and fuses them without labels through two complementary weighted consensus paths, arbitrated into a single partition using fixed default hyperparameters throughout. W
    
[^4]: 一种用于学习经济世界模型的可扩展架构

    A scalable architecture for learning economic world models

    [https://arxiv.org/abs/2612.31123](https://arxiv.org/abs/2612.31123)

    本文提出了一种可随算力扩展的经济世界模型构建架构，旨在突破宏观经济预测五十年来的停滞，推动机器学习在经济领域的应用。

    

    经济是一个不断演化的自组织复杂适应系统，在预测和控制方面的改进将有助于制定更好的公共政策、商业和金融决策。尽管如此，宏观经济预测的准确性在过去五十年中几乎没有提高。虽然人工智能革命在许多其他领域带来了突破，但这一变革尚未在经济领域发生。本文讨论了将机器学习和推理应用于经济现象所面临的挑战，然后提出了一种构建经济世界模型的方法论，该方法有可能使学习和模型开发随计算能力的提升而可扩展。我们的架构包含五个要素：（1）一个以共享语言表达经济实体及其相互作用先验知识的本体；（2）一个将该本体与现实世界测量相连接的感知层；（3）一个包含市场出清算法等构建模块的机制库……

    arXiv:2612.31123v1 Announce Type: new  Abstract: The economy is an evolving self-organized complex adaptive system for which improvements in prediction and control would enable better public policy, business, and financial decisions. Despite this, the accuracy of macroeconomic forecasts has hardly improved in the last fifty years. While the AI revolution has led to breakthroughs in many other domains, this has not yet happened in economics. This paper discusses the challenges in applying machine learning and inference to economic phenomena and then proposes a methodology for constructing economic world models that can potentially make learning and model development scalable with computation. Our architecture has five elements: (1) an ontology expressing prior knowledge in a shared language for economic entities and interactions; (2) a perception layer connecting the ontology to real-world measurements; (3) a mechanism library with building blocks such as market clearing algorithms and 
    
[^5]: 基于Malliavin微积分的黎曼扩散模型得分函数学习

    Score Learning for Riemannian Diffusion Models via Malliavin Calculus

    [https://arxiv.org/abs/2612.30829](https://arxiv.org/abs/2612.30829)

    本文利用Malliavin微积分在黎曼流形上建立了Bismut型得分表示，解决了流形上转移密度缺乏闭式解导致去噪得分匹配训练目标难以计算的问题，并给出了基于自动微分计算测地随机游走训练目标的通用算法。

    

    黎曼扩散模型将欧几里得扩散模型扩展到流形上，使我们能够生成符合数据几何结构与对称性的样本。这类模型学习得分函数，即前向过程边缘密度的对数梯度。去噪得分匹配通常以转移密度的对数梯度作为训练目标，然而流形上的转移密度一般没有闭式表达式，导致这些目标难以计算。我们利用Malliavin微积分在黎曼流形上构造了一种Bismut型得分表示，并用它来构建训练目标。我们给出了一个通用算法，借助自动微分计算测地随机游走的训练目标。在适当假设下，我们证明了这些目标的条件期望等于测地随机游走分布的得分函数。最后，我们在球面上对该方法进行了数值评估。

    arXiv:2612.30829v1 Announce Type: cross  Abstract: Riemannian diffusion models extend Euclidean diffusion models to manifolds. This allows us to generate samples that respect the geometry and symmetries of the data. These models learn the score, defined as the logarithmic gradient of the marginal density of the forward process. Denoising score matching uses the logarithmic gradient of the transition density as a training target. However, transition densities on manifolds are generally unavailable in closed form, so these targets are difficult to compute. We formulate a Bismut-type score representation on Riemannian manifolds using Malliavin calculus and use it to construct training targets. We give a general algorithm for computing targets for a geodesic random walk (GRW) using automatic differentiation (AutoDiff). Under suitable assumptions, we show that their conditional expectation equals the score of the GRW distribution. Finally, we evaluate the method numerically on the sphere $S
    
[^6]: 单个标签足矣：基于视觉Transformer嵌入的密度标签传播

    A Single Label is All You Need: Density-based Label Propagation on Vision Transformer Embeddings

    [https://arxiv.org/abs/2612.30763](https://arxiv.org/abs/2612.30763)

    该论文将基于图的半监督学习（稀疏图标签传播与因子分析器混合模型）与DINOv3自监督视觉Transformer嵌入相结合，仅需极少标签甚至单个标签即可完成图像分类，且由于参数冻结和次线性变分优化，训练极为高效（ImageNet-1k仅需不到十小时GPU时间）。

    

    我们通过将最先进的基于图的半监督学习（GSSL）与最先进的自监督图像嵌入相结合，来解决极少标签条件下的图像分类任务。具体而言，我们采用了一种基于GSSL方法的集成方法，该方法在灵活的因子分析器混合模型上构建稀疏图以进行标签传播。为了获得高质量的嵌入，我们利用了近期提出的自监督视觉Transformer，特别是DINOv3。我们的方法结合了由两种不同模型架构学习到的大规模表示，其中DINOv3的参数量高达8.4亿，GSSL模型集成的参数量高达7.17亿。尽管如此，学习过程仍然非常高效，因为DINOv3以冻结参数的方式应用，而GSSL集成通过次线性变分优化进行训练。例如，在ImageNet-1k上的训练仅需不到十小时的GPU时间。我们在四个标准基准上对该方法进行了评估……

    arXiv:2612.30763v1 Announce Type: cross  Abstract: We address the task of image classification with extremely few labels by combining state-of-the-art graph-based semi-supervised learning (GSSL) with state-of-the-art self-supervised image embeddings. Concretely, we employ an ensemble approach based on a GSSL method that constructs sparse graphs for label propagation on flexible mixtures of factor analyzers. To obtain high-quality embeddings, we leverage recent self-supervised vision transformers, particularly DINOv3. Our approach combines large-scale representations learned by two different model architectures, comprising up to 840 M parameters for DINOv3 and up to 717 M parameters for an ensemble of GSSL models. Nevertheless, learning remains highly efficient, as DINOv3 is applied with frozen parameters and the GSSL ensemble is trained via sublinear variational optimization. For instance, training on ImageNet-1k requires fewer than ten GPU hours. We evaluate our approach on four stand
    
[^7]: 块正则化交叉验证的贝叶斯推断：文本学习中的模型评估与选择

    Bayesian Inference for Block-Regularized Cross-Validation: Model Evaluation and Selection in Text Learning

    [https://arxiv.org/abs/2612.30736](https://arxiv.org/abs/2612.30736)

    本文提出块正则化交叉验证（m×2 BCV）方法，并建立统一的贝叶斯推断框架，利用Dirichlet-多项模型和KL散度量化文本数据切分中类别标签分布的一致性并刻画最小样本量，从而为文本学习的模型评估与选择提供定量统计推断。

    

    文本数据上监督学习的模型评估与选择通常采用留出法或K折交叉验证来完成。由于标注单元依附于句子或文档，最小的切分单元是句子或段落；随机切分容易导致训练集与测试集之间类别标签分布不一致，结论依赖于单一划分，可重复性低，且整个建模过程缺乏定量的统计推断。本文将数据切分视为一个实验设计与数据分析问题，提出了一种块正则化交叉验证（m×2 BCV）方法，并为整个建模过程构建了统一的贝叶斯推断框架。其中，Dirichlet-多项分布模型给出类别标签频率的后验分布，KL散度用于衡量两个集合之间的一致性，并刻画了每种切分比例下所需的最小样本量n。

    arXiv:2612.30736v1 Announce Type: new  Abstract: Model evaluation and selection in supervised learning on text data are usually carried out by hold-out (HO) or $K$-fold cross-validation. Since annotated units attach to sentences or documents, the smallest split unit is a sentence or paragraph; random splitting readily yields inconsistent class-label distributions between the two sets, conclusions depend on a single split, reproducibility is low, and the modeling process lacks quantitative statistical inference.   This paper treats data splitting as a problem of experimental design and data analysis, proposes a block-regularized cross-validation ($m{\times}2$ BCV) approach, and builds a unified Bayesian inferential framework for the whole modeling process. A Dirichlet--multinomial model gives the posterior of the class-label frequencies, the KL divergence measures the consistency between the two sets, and the minimum sample size $n$ under each splitting proportion is characterized. Unde
    
[^8]: 扩散模型与流匹配的偏差-方差视角

    A Bias-Variance Perspective on Diffusion Models and Flow Matching

    [https://arxiv.org/abs/2612.30701](https://arxiv.org/abs/2612.30701)

    该论文通过对估计速度场进行偏差-方差分解，分离出结构偏差、估计方差及其交互作用，并给出了流匹配（FM）在小样本量下风险更低、去噪分数匹配（VP-DSM）在大样本量下风险更低的充分条件。

    

    扩散模型与流匹配既可能在它们所针对的速度场上存在差异，也可能在从有限数据估计这些速度场的准确性上存在差异。我们通过对估计速度场进行偏差-方差分析来研究这些差异。对于保持方差的去噪分数匹配（VP-DSM）估计器和独立直线路径流匹配（FM）估计器，我们在将每个速度场按其自身的边际路径弧长对齐后，测量其相对于共同概率流参考的平方误差，从而消除了仅由时间参数化差异所造成的偏差。为了分离有限训练数据的影响，我们分析了理想化的经验估计器，并推导出一个风险展开式，将结构偏差、估计方差以及总体差异与平均估计误差之间的交互作用分离开来。我们给出了充分条件：在这些条件下，FM 在较小样本量下具有更低的风险，而 VP-DSM 在足够（大的样本量下）具有更低的风险。

    arXiv:2612.30701v1 Announce Type: cross  Abstract: Diffusion models and flow matching can differ both in the velocity fields they target and in how accurately these fields are estimated from finite data. We study these differences through a bias-variance analysis of estimated velocity fields. For variance-preserving denoising score matching (VP-DSM) and independent straight-line flow matching (FM) estimators, we measure squared error relative to a common probability-flow reference after aligning each field by its own marginal path arc length, which removes discrepancies caused solely by differences in time parameterization.   To isolate the effect of finite training data, we analyze idealized empirical estimators and derive a risk expansion separating structural bias, estimation variance, and the interaction between population discrepancy and mean estimation error. We give sufficient conditions under which FM has lower risk at smaller sample sizes, while VP-DSM has lower risk at suffic
    
[^9]: 随机ReLU网络中深度的信息代价

    The information cost of depth in random ReLU networks

    [https://arxiv.org/abs/2612.30696](https://arxiv.org/abs/2612.30696)

    本文量化了随机ReLU网络中深度的信息代价，证明在无限宽度模型下从带噪声激活向量恢复输入的最优最坏情况误差为 $\min\{R,\eta/a_L\}$，其中特征尺度 $a_L\sim3\pi/(2L)$ 随深度增加而减小，表明更深的网络能以更高精度保留输入信息。

    

    我们研究随机ReLU网络，并探讨其深度如何影响从最终激活向量的带噪声观测中恢复输入的精度。我们假设偏置为零且高斯权重已知。在无限宽度模型中，在欧几里得半径为 $R$ 的有界对称星形集合上的最优最坏情况误差为 $\min\{R,\eta/a_L\}$，其中 $\eta$ 是噪声水平，且当深度 $L$ 趋于无穷时 $a_L\sim3\pi/(2L)$。特别地，在噪声水平 $a_L/2$ 下，$\R^d$（$d\ge2$）中欧几里得单位球上及其任意一条直径上的误差为 $1/2$，而在单位球面上误差渐近于 $3\pi/(2L)$。对于宽度为 $m$ 且满足 $L=o(m)$ 的网络，在固定直径上，公式 $\min\{1,\eta/a_L\}$ 在概率意义下对所有 $\eta>0$ 一致地渐近精确。$\ell_p^d$ 单位球边界上的情形则取决于其各点之间的角度。

    arXiv:2612.30696v1 Announce Type: cross  Abstract: We study random ReLU networks and investigate how their depth affects the accuracy with which one can recover an input from a noisy observation of the final activation vector. We assume that the biases vanish and that the Gaussian weights are known. In the infinite-width model the optimal worst-case error on a bounded symmetric star-shaped set of Euclidean radius $R$ is $\min\{R,\eta/a_L\}$, where $\eta$ is the noise level and $a_L\sim3\pi/(2L)$ as the depth $L$ tends to infinity. In particular, at noise level $a_L/2$ the error on the Euclidean unit ball in $\R^d$, $d\ge2$, and on any one of its diameters is $1/2$, whereas on the unit sphere it is asymptotic to $3\pi/(2L)$. On a fixed diameter the formula $\min\{1,\eta/a_L\}$ is asymptotically exact in probability, uniformly in $\eta>0$, for networks of common width $m$ with $L=o(m)$. The situation on the boundary of the unit ball of $\ell_p^d$ depends on the angles between its points 
    
[^10]: 学习具有波束赋形增益保证的共享波束对子集

    Learning a Shared Beam-Pair Subset with Beamforming Gain Guarantees

    [https://arxiv.org/abs/2612.30613](https://arxiv.org/abs/2612.30613)

    该论文提出一种离线学习跨用户共享波束对子集的方法，通过保形校准保证新用户以至少 $1-\delta$ 的概率找到与全码本最优增益相差不超过 $\epsilon$ dB 的波束对，部署后无需用户特定辅助信息或在线模型推断。

    

    我们研究如何离线学习一个可跨用户共享的发射-接收波束对小集合。我们的方法源于这样一个观察：即使最优波束对因用户而异，同一波束对对许多用户而言也可能是接近最优的。我们的目标是最小化子集的大小，同时确保对于新用户，该子集以至少 $1-\delta$ 的概率包含一个增益与全码本最优值相差不超过 $\epsilon$ dB 的波束对。我们利用历史信道数据离线对波束对进行排序，并采用保形校准来确定子集大小。我们建立了有限样本覆盖保证，并推导出所学子集大小的界限。部署之后，每个用户只需探测同一子集，既不需要用户特定的辅助信息，也不需要在线模型推断。在一项 28 GHz DeepMIMO 研究中，使用无噪声导频探测一个包含 58 个波束对的共享子集，即可识别出与最优值相差 1 dB 以内的近优波束。

    arXiv:2612.30613v1 Announce Type: cross  Abstract: We study how to learn offline a small subset of transmit--receive beam pairs that can be shared across users. Our approach is motivated by the observation that, even when the optimal beam pair varies across users, the same pair can be near-optimal for many of them. Our goal is to minimize the subset size while ensuring that, for a new user, the subset contains a beam pair whose gain is within $\epsilon$ dB of the full codebook optimum with probability at least $1-\delta$. We rank beam pairs offline using historical channel data and use conformal calibration to determine the subset size. We establish finite-sample coverage guarantees and derive bounds on the learned subset size. Once deployed, the same subset is probed for every user, requiring neither user-specific side information nor online model inference.   In a 28-GHz DeepMIMO study, probing a shared subset of 58 beam pairs with noiseless pilots identified a 1 dB-near-optimal beam
    
[^11]: FNUG：面向锚定期权对冲的因子中性更新门控

    FNUG: Factor-Neutral Update Gating for Anchored Option Hedging

    [https://arxiv.org/abs/2612.30542](https://arxiv.org/abs/2612.30542)

    提出因子中性更新门控（FNUG），通过有界调整、delta-vega零空间投影和信任门控，使神经网络策略围绕经典delta-vega对冲锚点进行受控更新，在不偏离经典控制的前提下利用更丰富的期权链信息来控制尾部损失。

    

    每日期权链蕴含丰富的横截面信息，但经典的delta-vega对冲仅通过少数几个局部敏感度来概括市场。神经网络策略能够利用更广泛的报价集合，然而无约束的策略可能过度交易并偏离经典的delta-vega控制。我们提出因子中性更新门控（FNUG），从不规则的期权链观测报价集合中学习围绕最小二乘delta-vega对冲（LSDeltaVega）的受控对冲集更新。学习到的报价集状态仅通过一个有界调整进入模型，该调整被投影至delta-vega零空间并由信任门控进行缩放。目标函数同时惩罚尾部损失与相对锚点的欠佳表现，使学习到的更新对经典对冲保持可问责性。我们在2018-2025年的每日标普500指数（SPX）期权数据上评估FNUG，使用观测到的标记价格、价差和交易成本，涵盖三种负债族、成本水平以及……

    arXiv:2612.30542v1 Announce Type: new  Abstract: Daily option chains contain rich cross-sectional information, but classical delta-vega hedges summarize the market through only a few local sensitivities. Neural policies can exploit the broader quote set, but unconstrained policies may overtrade and depart from classical delta-vega controls. We propose Factor-Neutral Update Gating (FNUG), which learns controlled hedge-set updates around a least-squares delta-vega hedge (LSDeltaVega) from irregular sets of observed option-chain quotes. The learned quote-set state enters only through a bounded adjustment, projected toward the delta-vega null space and scaled by a trust gate. The objective penalizes both tail loss and anchor-relative underperformance, keeping the learned update accountable to the classical hedge.   We evaluate FNUG on daily S&P 500 Index (SPX) option data from 2018-2025, using observed marks, spreads, and transaction costs across three liability families, cost levels, and 
    
[^12]: 广义张量因子网络

    Generalized Tensor Factor Networks

    [https://arxiv.org/abs/2612.30540](https://arxiv.org/abs/2612.30540)

    本文提出了广义张量因子网络（GTFNs），一类具有跨模态可学习、可分离噪声的概率 CP 分解模型，通过变分 EM 更新和沿似然对称轨道最大化证据下界的对称性步骤，实现对张量与矩阵数据中多维簇（多聚类）的自动发现，无需手动阈值。

    

    因子模型通过潜在分量的乘积来解释数据，而在使用稀疏因子时，每个分量会选择出一组条目的簇。对于阶数 $D \ge 3$ 的张量，多维簇（多聚类，polyclusters）由 CANDECOMP/PARAFAC（CP）分解的稀疏秩一项产生。现有的稀疏 CP 方法在固定噪声模型下拟合点估计，并且需要手动设置阈值才能读出簇成员。我们提出了广义张量因子网络（GTFNs），这是一类具有跨模态可学习且可分离噪声的概率 CP 模型，其中每个模态都拥有自己的先验、后验约束，并以变分方式进行处理。在矩阵情形下，GTFNs 可以恢复诸如双聚类获取因子分析（Factor Analysis for Bicluster Acquisition）和整流因子网络（Rectified Factor Networks）等双线性模型。我们推导了变分 EM 更新以及一个对称性步骤，该步骤沿着似然对称性的轨道最大化证据下界（ELBO）。对于矩阵情形，这一步骤……

    arXiv:2612.30540v1 Announce Type: new  Abstract: Factor models explain data through a product of latent components, and with sparse factors each component selects a cluster of entries. For tensors of order $D \ge 3$, multi-dimensional clusters (polyclusters) arise from the sparse rank-one terms of a CANDECOMP/PARAFAC (CP) decomposition. Existing sparse CP methods fit point estimates under a fixed noise model and need hand-set thresholds to read out cluster members. We introduce Generalized Tensor Factor Networks (GTFNs), a class of probabilistic CP models with learnable and separable noise across modes, in which every mode has its own prior, posterior constraints, and is treated variationally. In the matrix case, GTFNs recover bilinear models such as Factor Analysis for Bicluster Acquisition and Rectified Factor Networks. We derive variational EM updates and a symmetry step that maximizes the evidence lower bound along the orbits of the likelihood symmetries. For matrices, this step is
    
[^13]: 从经过认证的相位估计吉布斯采样器学习量子玻尔兹曼机

    Learning Quantum Boltzmann Machines from Certified Phase-Estimation Gibbs Samplers

    [https://arxiv.org/abs/2612.30513](https://arxiv.org/abs/2612.30513)

    该论文将窗口化量子相位估计采样器的接受态建模为能量相关畸变加权的吉布斯态，用其对数散布刻画并控制梯度偏差，给出了带分项误差保证的投影梯度学习框架，并通过凸优化与区间算术认证了接近理论最优的采样窗口设计。

    

    训练哈密顿量对其参数呈线性的全可见量子玻尔兹曼机（QBM），需要在每个梯度步获取吉布斯态的期望值。有限分辨率的量子相位估计（QPE）会使这些值产生偏差，因此采样器的设计同时影响学习精度与资源成本。我们将窗口化QPE采样器的接受态表示为一个被能量相关畸变重新加权的吉布斯态。其对数散布控制着迹距离与梯度偏差，从而给出将优化误差、采样器偏差和散粒噪声分项处理的投影梯度保证。基于自相关的表述形式使得在吞吐量与远端泄漏约束下的窗口设计成为一个凸优化问题。利用对偶界与区间算术，我们在连续谱区间上验证了18个窗口，并认证其中14个窗口处于约束最小对数散布的25%以内。在明确的核条件下，标准解码存在由边界引起的畸变……

    arXiv:2612.30513v1 Announce Type: cross  Abstract: Training a fully visible quantum Boltzmann machine (QBM) whose Hamiltonian is linear in its parameters requires Gibbs-state expectation values at each gradient step. Finite-resolution quantum phase estimation (QPE) can bias these values, so sampler design affects both learning accuracy and resource cost. We express the accepted state of a windowed QPE sampler as a Gibbs state reweighted by an energy-dependent distortion. Its logarithmic spread controls trace distance and gradient bias, yielding projected-gradient guarantees with separate optimisation, sampler-bias and shot-noise terms. An autocorrelation formulation enables convex window design under throughput and far-leakage constraints. Dual bounds and interval arithmetic verify $18$ windows over a continuous spectral interval and certify $14$ within $25\%$ of the constrained minimum log spread. Under explicit kernel conditions, standard decoding has a boundary-induced distortion fl
    
[^14]: BRAID：在多模态偏微分方程中编织多个解分支

    BRAID: Weaving Multiple Solution Branches in Multi-Modal PDEs

    [https://arxiv.org/abs/2612.30443](https://arxiv.org/abs/2612.30443)

    提出BRAID——首个纯物理驱动、无需数据的变分框架，通过类别分支后验、稀疏高斯过程潜变量与扩散桥的耦合，将离散分支不确定性与分支内连续不确定性解耦，解决多模态偏微分方程求解中的模式坍缩问题。

    

    多模态偏微分方程会在解上诱导出类似混合分布的形态，因为在相同物理参数下，多个孤立的解分支可以同时满足同一控制方程。标准的物理信息神经求解器、神经算子以及单分支变分后验在这种情形下往往失效，会坍缩到单一分支并低估不确定性。我们提出了BRAID（分支感知摊销诱导扩散，Branch-aware Amortized Inducing Diffusion），据我们所知，这是首个针对多模态偏微分方程的纯物理信息、无数据的变分框架。BRAID通过将类别型分支后验与参数-分支空间上的稀疏高斯过程潜变量以及白化诱导变量上的扩散桥相耦合，将离散的分支不确定性与连续的分支内不确定性分离开来。一个谱场解码器将潜变量样本映射为连续的偏微分方程解，训练仅使用由残差能量和边界能量构建的物理吉布斯势能。

    arXiv:2612.30443v1 Announce Type: cross  Abstract: Multi-modal PDEs induce a mixture-like distribution over solutions, because several isolated solution branches can satisfy the same governing equations under the same physical parameters. Standard physics-informed neural solvers, neural operators, and single-branch variational posteriors often fail in this setting, collapsing to one branch and underestimating uncertainty. We introduce BRAID (Branch-aware Amortized Inducing Diffusion), to our knowledge the first purely physics-informed, data-free variational framework for multi-modal PDEs. BRAID separates discrete branch uncertainty from continuous within-branch uncertainty by coupling a categorical branch posterior with a sparse GP latent over parameter--branch space and a diffusion bridge over whitened inducing variables. A spectral field decoder maps latent samples to continuous PDE solutions, and training uses only a physics Gibbs potential built from residual and boundary energies,
    
[^15]: 超稀疏优先连接网络中一致的枢纽社区检测

    Consistent Hub Community Detection in Ultra-sparse Preferential-Attachment Networks

    [https://arxiv.org/abs/2612.30402](https://arxiv.org/abs/2612.30402)

    针对具有社区结构的分块优先连接网络，本文证明了恢复所有顶点的社区标签几乎不可能，但提出了一种基于邻居经验度分布的出奇简单却高效的算法，可同时精确恢复所有枢纽顶点的社区标签。

    

    优先连接（PA）网络在实践中十分常见，其中新顶点会优先连接到已经拥有大量连接的枢纽顶点，从而产生幂律度分布。这类网络还表现出显著的度异质性，既有突出的枢纽顶点，又有大量低度顶点，同时在平均度有界的意义下保持超稀疏特性。本文考虑了融入社区结构的分块优先连接网络，该网络生成的幂律度分布在不同社区中可能具有不同的幂指数。我们首先证明了在这种网络中恢复所有顶点的社区标签几乎是不可能的，随后我们提出了一个出奇简单却高效的算法，基于枢纽顶点邻居的经验度分布来恢复所有枢纽顶点的社区标签。该算法能够对所有度数超过某一充分（高阈值）的枢纽顶点实现同时精确恢复。

    arXiv:2612.30402v1 Announce Type: cross  Abstract: Preferential-attachment (PA) networks are prevalent in practice where new vertices preferentially link to already well-connected hub vertices, creating power-law degree distributions. They also exhibit substantial degree heterogeneity, with both prominent hub vertices and a large number of low-degree vertices, while remaining ultra-sparse with a bounded average degree. In this paper, we consider block PA networks that incorporate community structure and generate power-law degree distributions with potentially different exponents across communities. We first show that it is almost impossible to recover community labels for all vertices in such a network, and then we propose a surprisingly simple yet efficient algorithm to recover community labels of all the hub vertices based on the empirical degree distributions of their neighbors. The algorithm achieves simultaneous exact recovery of all the hub vertices with degrees beyond a sufficie
    
[^16]: 线性分数性能度量下分类的后处理保证

    Post-Processing Guarantees for Classification under Linear-Fractional Performance Metrics

    [https://arxiv.org/abs/2612.30340](https://arxiv.org/abs/2612.30340)

    本文针对F分数、Jaccard指数等线性分数度量下的二分类问题，证明最优分类器具有基于回归函数的阈值结构，将不可分解优化问题化简为单一标量阈值的估计，且该阈值可通过仅依赖边际分布的不动点方程利用无标签数据估计并给出有限样本保证。

    

    本文研究广义性能度量下的二分类问题，超越了标准的误分类误差。我们聚焦于线性分数度量，包括在类别不平衡场景中被广泛使用的F分数和Jaccard指数。我们首先给出了最优分类器的统一刻画，证明其在回归函数上具有阈值化结构。这将原本无限维、不可分解的优化问题简化为对单一标量参数的估计。基于这一结果，我们分析了将回归估计器与最优阈值的数据驱动估计相结合的插件式分类器。我们证明该阈值可刻画为一个仅依赖于边际分布的不动点方程的解，从而能够利用无标签数据进行估计，避免了标准的基于验证集的方法。我们的主要贡献是一个有限的……（原文摘要在此截断）

    arXiv:2612.30340v1 Announce Type: cross  Abstract: This paper studies binary classification under generalized performance metrics, going beyond standard misclassification error. We focus on linear-fractional measures, including the F-score and Jaccard index, which are widely used in class-imbalanced settings. We first provide a unified characterization of the optimal classifier, showing that it admits a thresholding structure on the regression function. This reduces the original infinite-dimensional, non-decomposable optimization problem to the estimation of a single scalar parameter. Building on this result, we analyze plug-in classifiers that combine a regression estimator with a data-driven estimate of the optimal threshold. We show that this threshold is characterized as the solution of a fixed-point equation depending only on the marginal distribution, enabling its estimation using unlabeled data and avoiding standard validation-based procedures. Our main contribution is a finite-
    
[^17]: 共享输入如何防止重尾拖慢模型选择：一项极小极大分离分析

    When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation

    [https://arxiv.org/abs/2612.30107](https://arxiv.org/abs/2612.30107)

    本文证明，在共同输入上对候选模型与参考模型进行同步评估，可借助两者损失之差的轻尾性显著提升基于期望短缺（ES）的模型选择速率，达到独立评估在重尾边际损失下无法实现的最优极小极大遗憾。

    

    在性能相近的模型之间进行选择可能需要大量评估，尤其是当罕见的大额损失会影响它们的排名时。我们研究在共同输入上评估模型如何改变通过期望短缺（Expected Shortfall, ES，即固定上尾比例内的平均损失）进行选择的最优速率，以及在独立评估下仍能达到什么水平。针对 $K$ 个候选模型和一个参考模型，在使用相同的边际损失分布且每个模型有 $n$ 个观测值的条件下，我们刻画了在共同输入上同步评估与独立评估两种情形下的模型选择问题。参考损失具有有界的 $p$ 阶矩（$1<p\le 2$），而候选模型损失与参考模型损失在同一输入上的差值具有一致有界的 $L^r$ 范数（$2\le r\le\infty$）。在这一矩界固定的模型类上，我们建立了期望简单遗憾的匹配极小极大速率，其中期望简单遗憾定义为被选候选模型与最佳模型之间的期望 ES 差距……（原文摘要至此截断）

    arXiv:2612.30107v1 Announce Type: cross  Abstract: Selecting among models with similar performance can require many evaluations, especially when rare large losses affect their ranking. We study how evaluating models on common inputs changes the optimal rate of selection by Expected Shortfall (ES), the average loss over a fixed upper-tail fraction, and what remains achievable from independent evaluations. For $K$ candidates and one reference, we characterize model selection under synchronized evaluation on common inputs and independent evaluation, using the same marginal loss distributions and $n$ observations per model. The reference loss has a bounded $p$th moment, with $1<2$, while differences between candidate and reference losses on the same input have uniformly bounded $L^r$ norms, with $2\le r\le\infty$. Over this class with fixed moment bounds, we establish matching minimax rates for expected simple regret, defined as the expected ES gap between the selected candidate and the be
    
[^18]: 单比特反馈下的在线图分类：一种图卷积老虎机方法

    Online Graph Classification with One-Bit Feedback: A Graph Convolutional Bandit Approach

    [https://arxiv.org/abs/2612.30104](https://arxiv.org/abs/2612.30104)

    该论文提出矩传输（MT）方法，解决图编码器更新导致的分类头不确定性与当前特征不一致的问题，实现了可逆特征变换下的预测与决策不变性，并显著提升了在线图分类的决策质量。

    

    我们研究具有单比特反馈的在线图分类问题，其中学习者仅能观察到其预测类别是否正确。我们使用所选类别的伯努利似然训练图卷积分类器，并通过置信上界（UCB）或汤普森采样（TS）进行探索。随着图编码器发生变化，分类头的累积不确定性可能与当前特征不一致。矩传输（MT）通过更新联合分类头的均值和协方差来考虑这种变化。我们建立了可逆特征变换下的预测与决策不变性，给出了陈旧不确定性的反例，并在近似传输条件下给出了决策扰动的界。实验验证了精确不变性，并表明在学习型GCN更新过程中，相比陈旧协方差，决策质量得到提升。在四个真实数据集上，UCB-MT在十九种方法的平均在线错误率中排名前四。

    arXiv:2612.30104v1 Announce Type: new  Abstract: We study online graph classification with one-bit feedback, where the learner observes only whether its predicted class is correct. We train a graph convolutional classifier using the selected-class Bernoulli likelihood and explore through upper confidence bound (UCB) or Thompson sampling (TS). As the graph encoder changes, the head's accumulated uncertainty can become inconsistent with the current features. Moment transport (MT) updates the joint head mean and covariance to account for this change. We establish prediction and decision invariance under invertible feature transformations, give a counterexample for stale uncertainty, and bound decision perturbations under approximate transport. Experiments verify exact invariance and show improved decision quality over stale covariance during learned GCN updates. On four real datasets, \texttt{UCB-MT} ranks among the top four of nineteen methods in mean online mistake rate. Comparisons wit
    
[^19]: 面向决策感知上下文鲁棒优化的反射Fenchel-Young保形校准

    Reflected Fenchel-Young Conformal Calibration for Decision-Aware Contextual Robust Optimization

    [https://arxiv.org/abs/2612.30058](https://arxiv.org/abs/2612.30058)

    提出反射Fenchel-Young保形分数用于决策感知的上下文鲁棒优化，该分数可精确分解决策性能，同时克服了基于残差校准的过度保守性以及基于遗憾校准无法改变决策的局限。

    

    保形预测常被用于为上下文鲁棒优化构建不确定性集合。然而，基于残差的校准会因那些并不影响最优决策的预测误差而扩大这些不确定性集合，从而导致不必要的保守性。这促使人们直接对名义决策的遗憾进行校准。然而，我们证明，在正则性条件下，在所得的遗憾集合上最小化最坏情况遗憾会唯一地恢复名义决策，因此鲁棒优化不会改变决策本身。我们通过引入反射Fenchel-Young（FY）保形分数来解决这一局限，该方法适用于目标函数具有线性不确定性的凸优化问题。该分数对决策性能提供了更丰富的刻画，并可精确分解为名义遗憾、后见最优解在预测下的次优性，以及一个反射稳定性间隙。分裂保形校准可给出有限的……（摘要截断）

    arXiv:2612.30058v1 Announce Type: cross  Abstract: Conformal prediction is commonly used to construct uncertainty sets for contextual robust optimization. However, residual-based calibration can enlarge these sets in response to prediction errors that do not affect the optimal decision, inducing unnecessary conservatism. This motivates calibrating the regret of the nominal decision directly. However, we show that, under regularity conditions, minimizing worst-case regret over the resulting regret set uniquely recovers the nominal decision, so robust optimization leaves the decision unchanged. We address this limitation using reflected Fenchel-Young (FY) conformal scores for convex optimization with linear objective uncertainty. The score provides a richer characterization of decision performance, admitting an exact decomposition into nominal regret, the suboptimality of the hindsight optimizer under the prediction, and a reflected stability gap. Split conformal calibration gives finite
    
[^20]: 智能体无关推断

    Agent-Agnostic Inference

    [https://arxiv.org/abs/2612.30056](https://arxiv.org/abs/2612.30056)

    提出了“智能体无关推断”框架，通过智能体随机化检验为AI智能体驱动的科学研究提供对智能体和预指定提示词统一成立的有限样本统计保证。

    

    AI智能体，尤其是由大语言模型（LLM）驱动的智能体，在科学研究中的数据分析应用日益广泛。将科学研究委托给AI智能体带来了两个根本性挑战：一是智能体在开展和报告分析时存在系统性偏差，二是难以量化由数据变异和智能体分析决策变异共同产生的不确定性。我们提出了智能体无关推断（agent-agnostic inference），这是一个能够获得对各类智能体及预指定提示词统一成立的统计保证的框架。针对随机化实验，我们开发了一种智能体随机化检验：该方法在从实验设计中独立抽取的处理分配下重复整个智能体研究过程，并使用预指定的评分规则对所得报告进行排序。即使智能体在每次分析中追求不同的假设，我们也能为研究者的目标原假设建立有限样本的第一类错误控制……

    arXiv:2612.30056v1 Announce Type: cross  Abstract: AI agents, particularly those powered by large language models (LLMs), are increasingly used to analyze data in scientific research. Delegating scientific investigations to AI agents introduces two fundamental challenges: systematic bias in how agents conduct and report analyses, and the difficulty of quantifying uncertainty arising from both data variation and variation in agents' analytical decisions. We introduce agent-agnostic inference, a framework for obtaining statistical guarantees that hold uniformly over agents and prespecified prompts. For randomized experiments, we develop an agentic randomization test that repeats the entire agentic investigation under treatment assignments independently drawn from the experimental design and ranks the resulting reports using a prespecified scoring rule. We establish finite-sample Type I error control for the researcher's target null, even if the agent pursues a different hypothesis in eve
    
[^21]: 固定ReLU递归中的全时刻最优逼近与宽度分离

    Optimal All-Time Approximation and Width Separation in Fixed ReLU Recurrences

    [https://arxiv.org/abs/2612.30035](https://arxiv.org/abs/2612.30035)

    该文证明了一个固定宽度的单层ReLU递归（带仿射读出）在仅接收一次输入的情况下，能在每个时间步以最优速率(1+t)^{-s/d}逼近Hölder、Sobolev及Besov球上的目标函数，并给出定点量化下的速率退化结果与宽度分离结论。

    

    给定d维立方体上的输入仅一次，在没有任何容差或时间预算约束的情况下，一个带有仿射读出的固定ReLU递归层可以在每一个整数步t逼近目标函数，其中包括用于计算下一次估计的中间步骤。在足够的固定宽度下，该递归在Hölder球上一致地、以及在严格嵌入的Sobolev和Besov球上以L^p范数达到尖锐的光滑度s速率(1+t)^{-s/d}；在每种情形中，单个初始化偏置即可编码目标函数。在严格嵌入的B^s_{q,∞}球（q<∞）上，我们确定了达到最优速率所需的状态增长，并且我们还构造了在所有足够大的预算下依然保持困难性的单个目标。当全程采用带B个二进制小数位的逐行定点舍入时，尖锐速率变为(1+min{t,B})^{-s/d}；对于0（摘要在此处截断）

    arXiv:2612.30035v1 Announce Type: new  Abstract: Given an input on the $d$-dimensional cube once, with no tolerance or time budget, one fixed recurrent ReLU layer with an affine readout can approximate a function at every integer step $t$, including intervening steps spent computing the next estimate. At sufficient fixed width, this recurrence attains the sharp smoothness-$s$ rate $(1+t)^{-s/d}$ uniformly on H\"older balls and in $L^p$ on strictly embedded Sobolev and Besov balls; within each regime, a single initialization bias encodes the target. On strictly embedded $B^s_{q,\infty}$ balls with $q<\infty$, we identify the state growth required at the optimal rate, and we also construct individual targets that remain hard across all sufficiently large budgets. Under rowwise fixed-point rounding with $B$ fractional bits throughout, the sharp rate becomes $(1+\min\{t,B\})^{-s/d}$; for $0
    
[^22]: ChronoSync：通过解耦扩散模型的跨场同步恢复长时程耦合动力学

    ChronoSync: Recovering Long-Horizon Coupled Dynamics via Cross-Field Synchronization of Decoupled Diffusion Models

    [https://arxiv.org/abs/2612.30031](https://arxiv.org/abs/2612.30031)

    ChronoSync 是一种推理算法，通过在每个去噪步骤中用算子分裂同步多个独立训练的解耦滚动扩散模型，仅凭单场条件轨迹即可恢复耦合多物理场 PDE 的长时程联合动力学，并借助李括号分析给出了扰动跨滚动传播的递归误差界。

    

    即使在训练时可以使用完全耦合的轨迹，耦合多物理场偏微分方程（PDE）的长时程预测仍然充满挑战。我们研究了一个更困难的设定：训练期间目标联合动力学不可用，只能观察到各个物理场单独的解耦条件轨迹。我们提出了 ChronoSync，这是一种推理算法，通过同步独立训练的条件化明释滚动扩散模型来恢复耦合动力学。ChronoSync 在每个去噪步骤内利用算子分裂法依次组合各物理场的概率流，同时借助滚动时间窗口将同步后的状态传播到较长的 PDE 时间跨度上。我们通过李括号刻画了局部组合扰动，并推导出该扰动在多次滚动过程中传播的递归界。在一种允许扰动具有不同程度局部滚动稳定性的混合机制下，我们证明……

    arXiv:2612.30031v1 Announce Type: cross  Abstract: Long-horizon prediction of coupled multiphysics PDEs is challenging even when fully coupled trajectories are available for training. We study a harder setting in which the target joint dynamics are unavailable during training and only decoupled conditional trajectories for individual physical fields are observed. We introduce ChronoSync, an inference algorithm that recovers coupled dynamics by synchronizing independently trained conditional Elucidated Rolling Diffusion Models. ChronoSync sequentially composes field-wise probability flows within each denoising step using operator splitting, while a rolling temporal window propagates the synchronized state over long PDE time horizons. We characterize the local composition perturbation through Lie brackets and derive a recursive bound for its propagation across rollouts. Under a mixed regime which allows for varying degrees of local rollout stability in the perturbations, we show that the
    
[^23]: 面向重尾噪声期望约束优化的信赖域内点随机序列二次规划方法

    Trust-Region Interior-Point Stochastic Sequential Quadratic Programming for Expectation Constrained Optimization with Heavy-Tailed Noise

    [https://arxiv.org/abs/2612.29905](https://arxiv.org/abs/2612.29905)

    该论文提出了信赖域内点随机序列二次规划方法（TR-IP-SSQP），通过结合基于动量的随机估计与定制归一化技术，在仅要求噪声具有有界p阶矩（p∈(1,2]）的重尾噪声条件下，实现了对含等式和不等式期望约束的随机非线性优化问题的有效求解。

    

    我们提出了一种信赖域内点随机序列二次规划（TR-IP-SSQP）方法，用于求解同时包含等式和不等式期望约束的随机非线性优化问题，其中目标函数、约束函数及其导数无法精确获得，只能通过带噪声的随机样本进行访问。信赖域框架使得Hessian信息能够被直接（非正则化）使用，而不等式约束则通过基于对数障碍函数的内点策略处理，并采用预先设定的递减障碍参数序列。我们的算法允许随机估计中存在重尾噪声，仅要求噪声具有某个 $p\in(1,2]$ 的有界 $p$ 阶矩。为应对这一具有挑战性的噪声环境，我们将基于动量的随机估计与针对信赖域SSQP设置定制的归一化技术相结合。在标准假设下，该算法可保证收敛性质。

    arXiv:2612.29905v1 Announce Type: cross  Abstract: We propose a trust-region interior-point stochastic sequential quadratic programming (TR-IP-SSQP) method for solving stochastic nonlinear optimization problems with both equality and inequality expectation constraints, where the objective and constraint functions and their derivatives are not available exactly and can be accessed only through noisy stochastic samples. The trust-region framework enables the direct (unregularized) use of Hessian information, while inequality constraints are handled via an interior-point strategy based on a logarithmic barrier function with a prescribed decaying barrier parameter sequence. Our algorithm allows heavy-tailed noise in the stochastic estimates, requiring only bounded $p$-th moments for some $p\in (1,2]$. To address this challenging noise regime, we combine momentum-based stochastic estimates with a normalization technique tailored to the trust-region SSQP setting. Under standard assumptions, 
    
[^24]: 双侧PL极小极大优化中从李雅普诺夫分析到算法设计

    From Lyapunov Analysis to Algorithm Design in two-sided PL Minimax Optimization

    [https://arxiv.org/abs/2612.29762](https://arxiv.org/abs/2612.29762)

    该论文的核心创新是将李雅普诺夫函数从收敛性验证工具转变为算法设计工具，通过可计算的替代李雅普诺夫函数推导出单循环算法TALDA，在双侧PL条件下实现线性收敛，且速率显式依赖交叉平滑常数，在弱耦合极小极大问题上获得更优的收敛保证。

    

    我们为光滑非凸非凹极小极大优化问题推导了算法，并为满足双侧Polyak-Łojasiewicz (PL)不等式的问题建立了线性收敛速率。我们方法的核心在于观察到李雅普诺夫函数不仅可以用于事后验证收敛性，还可以用于设计算法。通过用一个基于梯度信息的可计算替代函数来替换理想化但难以处理的李雅普诺夫函数，我们推导出TALDA（三动作李雅普诺夫下降上升，Tri-Action Lyapunov Descent Ascent），这是一种通过构造方式强制实现李雅普诺夫下降的单循环算法。TALDA在双侧PL条件下保证线性收敛，其收敛速率显式依赖于交叉平滑常数。该算法在恢复现有最坏情况保证的同时，在弱耦合的极小极大问题上获得了更优的收敛速率。

    arXiv:2612.29762v1 Announce Type: cross  Abstract: We derive algorithms for smooth nonconvex nonconcave minimax optimization and establish linear convergence rates for problems that satisfy the two-sided Polyak-Lojasiewicz (PL) inequality. At the core of our approach is the observation that Lyapunov functions can be used not only to certify convergence a posteriori, but also to design algorithms. By replacing an idealized, intractable Lyapunov function with a computable surrogate based on gradient information, we derive TALDA (Tri-Action Lyapunov Descent Ascent), a single-loop algorithm that enforces Lyapunov descent by construction. TALDA guarantees linear convergence under the two-sided PL condition, with a rate that depends explicitly on the cross-smoothness constant. This recovers existing worst-case guarantees while yielding sharper convergence rates in weakly coupled min-max problems.
    
[^25]: QC PRISM Atlas：动力学状态区域与转变边界的预算约束主动映射

    QC PRISM Atlas: Budgeted Active Mapping of Dynamical Regimes and Transition Boundaries

    [https://arxiv.org/abs/2612.29736](https://arxiv.org/abs/2612.29736)

    该论文提出QC PRISM Atlas与Budgeted Evidence Atlas算法，证明了状态区域族发现、内部区域预测与转变边界定位是相互独立的目标（无法用单一评分评判），从而在有限计算预算下实现对非线性动力系统完整相图的主动绘制。

    

    绘制非线性动力系统的相图，意味着在控制参数范围内找到系统的长时间行为，并定位这些行为之间尖锐的边界。与我们的姊妹论文（QC PRISM Search）在验证一次命中后即停止不同，映射整个参数域必须认证宽广的内部区域、狭窄的转变带，并为尚未解析的区域提供界限。当每个黑盒轨迹只能通过部分或带噪声的传感器观测时，在紧凑的计算预算下完成这一任务非常困难：短时间运行会错误分类分岔附近的缓慢瞬态，更长时间的确认则代价高昂，而分割自适应网格会把相反区域的点分隔到不同的盒子中。在此我们提出 QC PRISM Atlas 以及经典的 Budgeted Evidence Atlas（预算证据图谱）算法。我们证明，发现状态区域族、预测内部区域以及定位边界是相互独立的目标，因此没有任何单一评分能够可靠地评判一张地图。每一步为每个测量的（原文在此处截断）

    arXiv:2612.29736v1 Announce Type: new  Abstract: Charting the phase map of a nonlinear dynamical system means finding its long-time behaviors across control parameters and locating the sharp boundaries between them. Unlike our companion paper (QC PRISM Search), which stops after one verified hit, mapping the full domain must certify broad interiors, narrow thin transitions, and bound unresolved regions. Doing so under a tight compute budget is difficult when each black-box trajectory is seen only through partial or noisy sensors. Short runs misclassify slow transients near bifurcations, longer confirmations are expensive, and splitting an adaptive grid separates opposite-regime points into different boxes. Here we introduce QC PRISM Atlas and the classical Budgeted Evidence Atlas algorithm. We prove that finding regime families, predicting interiors, and localizing boundaries are independent goals, so no single score can judge a map reliably. Each step prices three actions per measured
    
[^26]: 透过不动点迭代的视角看优化器

    Optimizers through the Lens of Fixed-Point Iterations

    [https://arxiv.org/abs/2612.29715](https://arxiv.org/abs/2612.29715)

    本文提出基于惯性不动点迭代（iKM）的统一框架来理解各种动量方法，并据此推导出新型“动量的动量”（M2）优化器，在大语言模型训练中始终优于专门的动量方法，且配合迭代相关超参数调度可获得进一步提升。

    

    深度学习优化器中动量形式的多样性需要一个通用框架来理解它们的有效性并开发更强大的方案。我们提出了一个不动点迭代框架——具体而言，即惯性 Krasnosel'skiï–Mann（iKM）迭代——并证明它将许多动量形式作为特例涵盖其中，包括这些动量与不同内部优化器在单循环和双循环算法中的各种组合。此外，我们基于通用的 iKM 迭代推导出了一种“动量的动量”优化器。我们在训练大语言模型上进行了大量实验，结果表明 M2 优化器始终优于专门的动量方法。我们还通过采用接近最优的 iKM 参数调度，研究了 M2 优化器的迭代相关超参数调度。该自适应调度进一步超越了经过最佳调优的常数参数。

    arXiv:2612.29715v1 Announce Type: new  Abstract: The variety of momentum used in deep learning optimizers requires a general framework to understand their effectiveness and develop more powerful schemes. We present a framework of fixed-point iterations---specifically, the inertial Krasnosel'ski\u{\i}--Mann (iKM) iteration---and show that it subsumes many forms of momentum as special cases, including their combinations with different inner optimizers in both single- and double-loop algorithms. In addition, we derive a momentum-of-momentum (M2) optimizer based on the general iKM iteration. We conduct extensive experiments on training large language models and show that the M2 optimizer consistently outperforms specialized momentum methods. We also investigate iteration-dependent hyperparameter scheduling for the M2 optimizer by adapting a near-optimal iKM parameter schedule. The adapted schedule further improves upon the best-tuned constant parameters.
    
[^27]: 基于L1正则化逻辑回归与条件互信息的K2算法候选父节点选择方法

    L1-Regularized Logistic Regression and Conditional Mutual Information for Candidate Parent Selection in the K2 Algorithm

    [https://arxiv.org/abs/2612.29687](https://arxiv.org/abs/2612.29687)

    该论文提出用L1正则化逻辑回归估计马尔可夫毯并结合条件互信息准则为K2算法筛选候选父节点，显著缩小搜索空间、减少虚假边，从而提升贝叶斯网络结构学习的准确性和效率。

    

    从数据中学习贝叶斯网络结构是机器学习和统计学中的一个基本问题。K2算法是最广泛使用的结构学习方法之一，但其性能强烈依赖于输入的节点顺序。本文提出了一种通过为每个节点识别候选父节点来增强K2算法的新方法。首先，我们使用带LASSO惩罚的L1正则化逻辑回归来估计每个变量的马尔可夫毯；接着，基于条件互信息（CMI）准则选择候选父节点，该准则在考虑混杂因素的同时量化变量之间的依赖关系。与现有方法相比，这一策略显著缩小了搜索空间，并降低了引入虚假边的风险。在六个基准数据集上的实验表明，所提出的基于CMI的方法在准确性与效率方面始终优于基于依赖性的替代方法。

    arXiv:2612.29687v1 Announce Type: cross  Abstract: Learning the structure of Bayesian networks from data is a fundamental problem in machine learning and statistics. The K2 algorithm is among the most widely used structure-learning methods, but its performance strongly depends on the input node ordering. In this paper, we propose a novel approach to enhance the K2 algorithm by identifying candidate parents for each node. First, we estimate the Markov Blanket of each variable using L1-regularized logistic regression with a LASSO penalty. Next, we select candidate parents based on the Conditional Mutual Information (CMI) criterion, which quantifies the dependency between variables while accounting for confounding factors. This strategy substantially reduces the search space and mitigates the risk of spurious edge inclusion compared to existing methods. Experiments on six benchmark datasets show that the proposed CMI-based method consistently outperforms dependency-based alternatives in b
    
[^28]: 单次遍历中选择权重衰减参数

    Selecting Weight Decay Parameters in a Single Pass

    [https://arxiv.org/abs/2612.29615](https://arxiv.org/abs/2612.29615)

    提出了一种在单次梯度下降中交替更新模型和正则化参数、从而自动选择权重衰减参数的算法，可替代昂贵的网格搜索并无调参加速grokking。

    

    我们提出了一种算法，可以在单次梯度下降过程中选择Tikhonov正则化（即权重衰减）的参数，而无需针对多个取值反复求解正则化问题。受Morozov偏差原理的启发，我们为损失的次优性设定一个阈值，并寻找满足该阈值的最大正则化参数，交替更新模型参数和正则化参数。我们证明了对于最小二乘问题，该方法能够线性收敛到最优参数，并通过实验表明该方法可推广到一般损失函数和小批量近似。在机器学习中，该方法能够高效地匹配昂贵的网格搜索所得的权重衰减值，并且无需调参即可加速grokking（顿悟）现象的出现。

    arXiv:2612.29615v1 Announce Type: new  Abstract: We propose an algorithm that selects the parameter of Tikhonov regularization, or weight decay, in a single pass of gradient descent, instead of solving the regularized problem for many values. Taking inspiration from Morozov's discrepancy principle, we fix a threshold on the sub-optimality of the loss and look for the largest regularization parameter that satisfies it, alternately updating the model and the regularization parameters. We prove linear convergence to the optimal parameter for least squares, and show empirically that the method extends to general losses and mini-batch approximations. In machine learning, it efficiently matches a costly grid-searched weight decay and accelerates grokking without tuning.
    
[^29]: 基于离线数据实现精确控制的动作坐标世界模型

    Action-coordinate world models for precise control from offline data

    [https://arxiv.org/abs/2612.29612](https://arxiv.org/abs/2612.29612)

    该论文提出“动作坐标”潜在表示，让动作在其中线性作用且目标位于原点，从而把结构从规划器转移到表示中，使世界模型能够仅凭离线数据实现精确控制。

    

    世界模型先被训练用于预测，然后被用于规划。当任务要求精确性时，这两个目标就会分离开来：一个能够拟合其观测的模型，仍然可能让规划器找不到通往目标的路径。我们研究这样一类任务：物体必须被精确放置以最大化某个信号，尽管它们的位置从未被直接观测到，并且环境上下文既会使物体发生位移，又会使每一个运动产生畸变。针对这些任务，我们引入了“动作坐标”（action-coordinates）——一种潜在表示，其中动作以线性方式作用，而目标位于原点——并在此基础上构建了一种世界模型架构，将结构从规划器转移到表示本身之中。我们的理论给出了动作坐标存在的条件、它们所施加的结构，以及何时能够从高维观测中学习它们，同时给出了一个闭式策略及其最优性成立的条件。在高保真、视觉……（摘要在此处被截断）

    arXiv:2612.29612v1 Announce Type: new  Abstract: World models are trained to predict and then used to plan. Where the task demands precision, the two objectives come apart: a model that fits its observations can still leave the planner without a route to the target. We study tasks in which objects have to be placed precisely to maximize a signal, although their positions are never observed directly and a context both displaces them and distorts every movement. For them, we introduce action-coordinates, latent representations in which actions act linearly and the target sits at the origin, and build a world model architecture on top of them that moves structure from the planner into the representation. Our theory gives conditions under which action-coordinates exist, the structure they impose, and when they can be learned from high-dimensional observations, together with a closed-form policy and conditions under which it is optimal. On challenging benchmarks of high-fidelity, visually o
    
[^30]: 离散-连续选择神经网络：一种神经网络辅助的库恩-塔克需求模型

    The Discrete-Continuous Choice Neural Network (DCC-NN): A Neural Network-Assisted Kuhn-Tucker Demand Model

    [https://arxiv.org/abs/2612.29377](https://arxiv.org/abs/2612.29377)

    本文提出离散-连续选择神经网络（DCC-NN），在MDCEV模型的基准效用中引入跨商品共享的神经网络，以缓解基准效用先验误设问题，同时保留模型的似然、预算约束、角点概率与福利度量，实验表明它能显著恢复因误设而损失的模型拟合度。

    

    库恩-塔克需求模型（如多重离散-连续极值模型MDCEV）要求分析者先验地固定基准效用，而基准效用的误设会传递到预测需求、角点解、弹性和福利测算之中。本文提出离散-连续选择神经网络（DCC-NN），它在MDCEV模型的基准效用中加入一个跨商品共享的神经网络，同时保留其似然函数、误差项和预算约束，从而保留其角点概率和补偿变差，使新模型嵌套MDCEV。本文在八个合成数据集和三个观测数据集（英国时间利用、加拿大休闲娱乐和智利食品支出）上将DCC-NN与MDCEV进行比较，每个数据集均配有对应的伪合成数据。在仅MDCEV基准效用被误设的情形下，DCC-NN在合成与伪合成数据上恢复了MDCEV相对于真实模型所损失的77%至91%的对数似然，并……

    arXiv:2612.29377v1 Announce Type: new  Abstract: Kuhn-Tucker demand models, such as the multiple discrete-continuous extreme value (MDCEV) model, require the analyst to fix the baseline utility a priori, and a misspecification carries over to predicted demand, corners, elasticities and welfare. This paper proposes the discrete-continuous choice neural network (DCC-NN), which adds a neural network shared across goods to the baseline utility of the MDCEV and keeps its likelihood, error term and budget constraint, hence its corner probabilities and compensating variation, so that it nests the MDCEV. It is compared with the MDCEV on eight synthetic datasets and three observed datasets (UK time use, Canadian recreation and Chilean food expenditure), each with a pseudo-synthetic twin. Where only the baseline utility of the MDCEV is misspecified, the DCC-NN recovers 77% to 91% of the log-likelihood that the MDCEV loses against the true model on the synthetic and pseudo-synthetic data, and est
    
[^31]: 神经网络最大更新极限的算子表示与紧集上具有一致误差界的逐路径连续耦合

    Operator representations of maximal-update limits for neural networks and pathwise continuous couplings with uniform error bounds on compacta

    [https://arxiv.org/abs/2612.28452](https://arxiv.org/abs/2612.28452)

    该论文通过为隐藏边每个方向构造独立高斯映射与传输算子，建立了μP参数化下神经网络无限宽度激活场的算子表示，并证明了在整个输入域上具有C^1/连续路径且在紧集上误差一致有界的有限宽度耦合。

    

    我们构建了在最大更新参数化（μP）下训练的神经网络在整个输入域上的无限宽度激活场，并证明了在紧输入集上具有一致误差的有限宽度耦合。所考虑的网络采用高斯初始化和固定的有限有向无环架构。极限激活在所有输入和训练步骤上的联合律可按隐藏顶点进行因子分解。前向场存在一个在输入上具有 C^1 路径的版本，后向场则存在一个在输入上连续且对后向信号为线性的版本。该构造为隐藏边的每个方向分配一个独立的等距正规高斯映射；在每个方向上，初始传输算子是其高斯映射与反方向映射的缩放伴随算子之和，其中伴随算子用于解释在后向传播过程中复用同一权重矩阵所引起的依赖性。

    arXiv:2612.28452v1 Announce Type: new  Abstract: We construct the infinite-width activation fields of neural networks trained under the maximal-update parametrization ($\mu P$) on the entire input domain, and prove a finite-width coupling that is uniform on compact input sets. The considered networks have Gaussian initialization and a fixed finite directed acyclic architecture. The joint law of the limiting activations across all inputs and training steps factors over the hidden vertices. The forward fields admit a version with $C^1$ paths in the input. The backward fields admit a version that is continuous in the input and linear in the backward signal.   The construction assigns an independent isonormal Gaussian map to each orientation of a hidden edge. In each direction, the initial transport operator is the sum of its Gaussian map and the scaled adjoint of the reverse-direction map. The adjoint accounts for the dependence caused by reusing the same weight matrix in the backward pro
    
[^32]: 我们该重测多深？从重复反馈中学习的精度相变

    How Deep Should We Retest? A Precision Phase Transition in Learning from Repeated Feedback

    [https://arxiv.org/abs/2612.27957](https://arxiv.org/abs/2612.27957)

    该论文揭示了“再试还是采用已知备选方案”这一学习问题中的精度相变：只有当允许的额外重测深度达到 Ω(n) 量级时，达到精度 ε 的极小极大代价才是 Θ(ε^{-2})，且全部十六项结果均经 Lean 4 形式化验证。

    

    在对新任务尝试 n 次之后，我们是应该再试一次，还是转而采用已知成功概率为 p 的备选方案？每个任务的成功率独立地从未知的总体分布中抽取，并以该成功率产生条件独立的伯努利试验。n+1 个结果的规律可以确定 n 次试验后的最优决策，然而高效学习可能需要每项任务额外进行 n 量级的试验。对长度为 n 的记录进行分割可以实现相对于总体先知后悔值 ε = a/√n，对于每个固定的 a > 0，其代价为 O_a(ε^{-2})。当 ε√n → 0 时，关于总体和公共备选方案的极小极大代价恰好为 Θ(ε^{-2})，当且仅当允许的额外重测深度为 Ω(n) 时——即使采用自适应采样也是如此。在此机制下，两个未知臂会使代价上升到 Θ(√n/ε²)，这是我们在 Lean 4 中验证的十六个编号结果之一。

    arXiv:2612.27957v1 Announce Type: new  Abstract: After $n$ trials on a new task, should we try again or take a fallback with known success probability $p$? Each task has a success rate drawn independently from an unknown population and produces conditionally independent Bernoulli trials at that rate. The law of $n+1$ outcomes identifies the optimal decision after $n$ trials, yet efficient learning can require order $n$ extra trials per task. Splitting length-$n$ records achieves regret $\varepsilon=a/\sqrt n$ relative to the population oracle at cost $O_a(\varepsilon^{-2})$ for every fixed $a>0$. When $\varepsilon\sqrt n\to0$, minimax cost over populations and public fallbacks is $\Theta(\varepsilon^{-2})$ exactly when the extra depth allowance is $\Omega(n)$, even with adaptive sampling. In this regime, two unknown arms raise the cost to $\Theta(\sqrt n/\varepsilon^2)$, one of sixteen numbered results we verify in Lean 4.
    
[^33]: 面向机器遗忘的多步数据伪造与顺序审计

    Multi-Step Data Forging and Sequential Auditing for Machine Unlearning

    [https://arxiv.org/abs/2612.23851](https://arxiv.org/abs/2612.23851)

    本文研究机器遗忘中的 $k$ 步数据伪造攻击——替换样本先偏离原始参数轨迹制造“已遗忘”假象再返回原轨迹——并借助二阶变分矩阵 $\mathbf{M}_k$ 界定可伪造数据序列集合的体积，从而为遗忘真实性的顺序审计提供理论基础。

    

    机器遗忘旨在从已训练好的模型中移除指定训练数据的影响。由于重新训练可能代价高昂且会改变模型，服务提供者可能受到不正当的激励，在保留原始模型的同时出示虚假的遗忘证据。数据伪造使得这种欺骗成为可能：其做法是在所报告的训练轨迹中，用其他能产生几乎相同模型的样本替换指定数据。我们研究了 $k$ 步伪造，其中替换样本生成 $k$ 次随机梯度下降更新，这些更新可以偏离原始参数轨迹，制造出数据点已被移除的假象，然后再返回到原始轨迹。我们利用与“从数据序列到 $k$ 次更新后所得参数”这一映射相关联的二阶变分矩阵 $\mathbf{M}_k$，对能够实现这种返回的数据序列集合的体积进行了界定。在平滑性假设和均匀（摘要在此处被截断）

    arXiv:2612.23851v1 Announce Type: cross  Abstract: Machine unlearning seeks to remove the influence of designated training data from an already trained model. Since retraining can be costly and may change the model, a provider may be perversely incentivized to retain the original model while presenting false evidence of unlearning. Data forging enables such deception by replacing the designated data in a reported training trajectory with other samples that produce nearly the same model. We study $k$-step forging, where replacement samples generate $k$ stochastic gradient descent updates that may depart from the original parameter trajectory, creating the appearance of removing the data point, before returning to the original trajectory.   We bound the volume of the set of data sequences that achieve this return using a second variation matrix $\mathbf{M}_k$ associated with the map from data sequences to the parameter obtained after $k$ updates. Under smoothness assumptions and a unifor
    
[^34]: Pypomp：使用JAX在Python中对部分可观测马尔可夫过程模型进行推断

    Pypomp: Inference for partially observed Markov process models in Python with JAX

    [https://arxiv.org/abs/2612.07757](https://arxiv.org/abs/2612.07757)

    Pypomp是一个基于JAX的Python库，用于非线性非高斯部分可观测马尔可夫过程模型的统计推断，其单GPU性能相当于16,000个CPU核心，并提供具有可调偏差-方差权衡的可微分粒子滤波器。

    

    非线性、非高斯的部分可观测马尔可夫过程（POMP）模型出现在包括流行病学、生态学和机器人学在内的多个领域。基于模型的推断通常涉及计算密集型的蒙特卡洛方法。我们介绍了Pypomp，一个通过POMP模型进行数据分析的Python库，它利用JAX来发挥GPU硬件、自动微分和即时编译的优势。Pypomp遵循广泛使用的pomp R包的方法，为模型开发和统计推断提供了一个框架。Pypomp专为高性能而设计：在我们的基准测试任务中，Pypomp在单个GPU上运行时每秒可过滤的粒子数量相当于16,000个CPU核心运行编译后的pomp。在这些任务上，Pypomp也比其他兼容GPU的粒子滤波库更快。Pypomp提供了一个可微分的粒子滤波器，其对数似然梯度具有可调节的偏差-方差权衡，使得…（摘要原文在此处截断）

    arXiv:2612.07757v1 Announce Type: cross  Abstract: Nonlinear, non-Gaussian partially observed Markov process (POMP) models arise in various areas including epidemiology, ecology, and robotics. Model-based inferences typically involve computationally intensive Monte Carlo methods. We introduce Pypomp, a Python library for data analysis via POMP models that uses JAX to take advantage of GPU hardware, automatic differentiation, and just-in-time compilation. Pypomp provides a framework for model development and statistical inference, following the approach of the extensively used pomp R package. Pypomp is designed to have high performance: on our benchmark tasks, Pypomp running on one GPU can filter as many particles per second as 16,000 CPU cores running compiled pomp. Pypomp was also faster on these tasks than other GPU-compatible particle filter libraries. Pypomp provides a differentiable particle filter, with a tunable bias-variance tradeoff for the log-likelihood gradient, enabling su
    
[^35]: 比较图上Bradley-Terry回归的插值与可分性阈值

    Interpolation and Separability Thresholds of Bradley-Terry Regression on Comparison Graphs

    [https://arxiv.org/abs/2612.03258](https://arxiv.org/abs/2612.03258)

    该论文将成对比较数据表示为图，并证明Bradley-Terry回归的插值与可分性阈值由比较图的秩（即独立分数差值的数量）决定，而非传统的样本数量。

    

    固定特征上的Bradley-Terry头部被拟合于排名和奖励建模中的成对比较数据。对于线性模型，经典理论预测了两个阈值：当参数数量达到样本数量时，未正则化拟合的测试误差达到峰值；当参数与样本之比超过某个临界比率时，逻辑回归的最大似然估计不再存在。而对于比较数据，样本数量并不明确。我们将比较数据集表示为一个图：项目作为节点，比较作为边。由于一次比较只揭示两个分数之间的差值，而差值沿路径可以累加，因此真正起作用的是独立差值的数量，即该图的秩。对于高斯特征和随机投影特征，我们证明：使用软标签时，未正则化头部的期望测试损失恰好在其参数数量等于该秩时发散；使用单次投票时，该阈值同样如此。

    arXiv:2612.03258v1 Announce Type: new  Abstract: Bradley-Terry heads on fixed features are fitted to pairwise comparisons in ranking and in reward modeling. For linear models, classical theory predicts two thresholds: the test error of the unregularized fit peaks when the number of parameters reaches the number of samples, and the logistic maximum-likelihood estimate ceases to exist beyond a critical ratio of parameters to samples. For comparison data, the number of samples is unclear. We represent a comparison dataset as a graph, with the items as nodes and the comparisons as edges. A comparison reveals only the difference of two scores, and differences add along paths, so what counts is the number of independent differences, which is the rank of this graph. For Gaussian and randomly projected features, we prove that with soft labels the expected test loss of the unregularized head diverges exactly when its number of parameters equals this rank. With single votes, the threshold also d
    
[^36]: 随机几何图中植入团与稠密子图的尖锐恢复阈值

    Sharp recovery thresholds for planted cliques and dense subgraphs in random geometric graphs

    [https://arxiv.org/abs/2612.01032](https://arxiv.org/abs/2612.01032)

    本文在固定维度环面上的随机几何图中，针对植入 $k$-团与植入稠密子图模型建立了精确与近似精确恢复的尖锐信息论阈值，证明几何结构相比经典 Erdős–Rényi 设定显著放宽了恢复条件，且所有阈值均可由多项式时间算法达到。

    

    我们研究了固定维度环面上随机几何图中植入的 $k$-团 $S$ 或大小为 $k$ 的植入稠密子图 $S$ 的精确恢复与近似精确恢复问题。$n$ 个顶点独立且均匀地分布在环面上。若一对不全包含于 $S$ 的顶点之间的距离不超过 $r_n$，则它们之间连一条边。而 $S$ 内部的顶点对要么总是相连（植入 $k$-团模型），要么当它们之间的距离不超过膨胀半径 $\lambda r_n$（其中 $\lambda>1$ 为常数）时相连（植入稠密子图模型）。对于这两种模型，我们建立了 $S$ 的精确恢复与近似精确恢复的尖锐信息论阈值。我们的结果表明，与经典的 Erdős–Rényi 设定相比，几何结构显著放宽了恢复的要求。此外，所有这些阈值均可由多项式时间算法达到……

    arXiv:2612.01032v1 Announce Type: cross  Abstract: We study exact and almost-exact recovery of a planted $k$-clique $S$ or a planted dense subgraph $S$ of size $k$ in a random geometric graph on a fixed-dimensional torus. The $n$ vertices are independently and uniformly distributed on the torus. A pair of vertices not both contained in $S$ is joined by an edge if the distance between them is at most $r_n$. A pair of vertices within $S$ is either always joined (the planted $k$-clique model) or joined whenever the distance between them is at most the dilated radius $\lambda r_n$ for some constant $\lambda>1$ (the planted dense subgraph model). For both models, we establish sharp information-theoretic thresholds for the exact and almost-exact recovery of $S$. Our results show that the geometric structure significantly relaxes the recovery requirements compared to the classical Erd\H{o}s--R\'enyi setting. Moreover, all of these thresholds are attained by polynomial-time algorithms, even wh
    
[^37]: 子空间方向何时对LoRA重要？少样本自适应中幅值原则的情境分析

    When Does Subspace Direction Matter for LoRA? Regime Analysis of the Magnitude Principle in Few-Shot Adaptation

    [https://arxiv.org/abs/2611.23428](https://arxiv.org/abs/2611.23428)

    本文证明LoRA初始子空间方向的重要性取决于情境：在少样本且初始化子空间能捕捉任务结构时方向对齐至关重要，并提出对齐系数ρ来预测增益、以及PivotLoRA进行任务对齐初始化。

    

    我们证明LoRA适配器的初始输入子空间方向的重要性是依赖于情境的，并通过理论与实验刻画了这种依赖关系。这一结论修正了近期认为谱初始化仅通过更新幅值起作用的观点。当有标签数据相对于表示维度较为稀缺，且用于初始化的激活子空间能够捕捉有监督任务结构时，方向的影响最为显著。在这一情境下，适配器的行空间对其初始点保持敏感，使得任务对齐的初始化尤为有用。基于尖峰协方差的扰动分析刻画了所估计子空间的有限样本稳定性。对LoRA训练第一步的分析解释了子空间与任务对齐为何重要，并由此引出一个对齐系数ρ，该系数能够紧密追踪各分类任务上的性能提升。我们通过PivotLoRA验证了这一解释，该方法从……初始化适配器（原文摘要在此处截断）。

    arXiv:2611.23428v1 Announce Type: new  Abstract: We show that the importance of a LoRA adapter's initial input-subspace direction is regime-dependent, and we characterize this dependence in theory and experiment. This refines the recent view that spectral initializers help through update magnitude alone. Direction matters most when labeled data are scarce relative to the representation dimension and the activation subspace used for initialization captures supervised task structure. In this regime, the adapter's row span remains sensitive to its starting point, making task-aligned initialization especially useful. A spiked-covariance perturbation analysis characterizes the finite-sample stability of the estimated subspace. A first-step analysis of LoRA training explains why the subspace's alignment with the task matters and motivates an alignment coefficient $\rho$ that closely tracks gains across classification tasks. We test this account with PivotLoRA, which initializes adapters from
    
[^38]: 闭合与排序：循环秩二偏好的精确最大似然聚合

    Close and Sort: Exact Maximum-Likelihood Aggregation of Cyclic Rank-Two Preferences

    [https://arxiv.org/abs/2611.10538](https://arxiv.org/abs/2611.10538)

    该论文提出CloseSort算法，通过将秩二对数几率矩阵解释为闭合多边形的边向量并进行极角排序，在O(n log n)时间内精确求解含循环偏好的最大似然排名聚合问题。

    

    成对概率广泛出现在排名聚合、推荐系统以及人类或大语言模型评估中，然而将它们转换为最大似然排序列表是一个加权Kemeny问题，一般情况下是NP难的。目前已知的针对秩二锦标赛的精确算法仅使用比较符号，并不优化该似然目标。我们证明，当反对称对数几率矩阵 $W_{ij}=\log(p_{ij}/p_{ji})$ 的秩为二时（包括诱导偏好包含循环的情况），该加权问题可以精确求解。将 $W_{ij}$ 写为 $\det(h_i,h_j)$，并添加闭合向量 $h_0=-\sum_i h_i$，可将目标函数转化为闭合多边形有向面积的两倍。这一几何结构催生了CloseSort算法：它对 $n+1$ 条边向量进行极角排序，在 $h_0$ 之后切分，并从因子出发以 $O(n\log n)$ 的时间返回全局最大似然排序。同样的几何结构能够识别次优解，并在超出精确秩二的情况下给出稳定性证书。当较小的……（摘要在此处截断）

    arXiv:2611.10538v2 Announce Type: replace-cross  Abstract: Pairwise probabilities arise in rank aggregation, recommendation, and human or LLM evaluation, yet converting them into a maximum-likelihood list is a weighted Kemeny problem and is NP-hard in general. Known exact algorithms for rank-two tournaments use only comparison signs and do not optimize this likelihood. We show that the weighted problem is exactly solvable when the skew-symmetric log-odds matrix $W_{ij}=\log(p_{ij}/p_{ji})$ has rank two, including when the induced preferences contain cycles. Writing $W_{ij}=\det(h_i,h_j)$ and adding the closing vector $h_0=-\sum_i h_i$ turns the objective into twice the signed area of a closed polygon. This geometry yields CloseSort, which polar-sorts the $n+1$ edge vectors, cuts after $h_0$, and returns a global maximum-likelihood order in $O(n\log n)$ time from the factors. The same geometry identifies the runner-up and gives a stability certificate beyond exact rank two. When the sma
    
[^39]: 对数凹协变量的鲁棒性定律

    A Law of Robustness for Log-Concave Covariates

    [https://arxiv.org/abs/2611.03653](https://arxiv.org/abs/2611.03653)

    本文将鲁棒性定律对协变量分布的要求从高斯集中性放宽至指数集中性，证明对数凹协变量在参数网络复杂度 Q ≤ 61n 时同样满足 √(nd/p) 的 Lipschitz 下界，并刻画了 Q ≥ n 时出现的 √(n/Q) 额外损失因子。

    

    Bubeck 与 Sellke 的普适鲁棒性定律指出：用具有 p 个实参数的函数类在噪声水平以下拟合 n 个带噪样本，会迫使 Lipschitz 常数达到 √(nd/p) 量级，即平滑插值需要付出 d 倍过参数化的代价。该定律的原证明假设协变量满足高斯型（等周）集中性。本文证明指数集中性便已足够：当 Q ≤ 61n 时，同样的阈值在相同的绝对常数下依然成立，其中 Q 度量参数网络的复杂度并包含一个置信度项。在不满足该条件的情况下，该定律仍然成立，但当 Q ≥ n 时会额外出现 √(n/Q) 量级的损失因子；当 Q ≫ n 时，对某些归一化对数凹协变量而言，这种损失确实会发生。对于这些协变量，利用 Klartag 对 KLS 常数的界，可以在 Lipschitz 下界中带 √(log d) 损失得到该结果，而最近公布的 KLS 猜想证明将消除这一损失。该论证覆盖 ψ_α……（原摘要在此处截断）

    arXiv:2611.03653v2 Announce Type: replace  Abstract: Bubeck and Sellke's universal law of robustness says that fitting $n$ noisy samples below the noise level with a class of $p$ real parameters forces a Lipschitz constant of order $\sqrt{nd/p}$: smooth interpolation costs a factor $d$ of overparametrization. Its proof assumes Gaussian-type (isoperimetric) concentration of the covariates. We show that exponential concentration suffices: the same threshold, with the same absolute constant, holds when $Q\le61\,n$, where $Q$ measures parameter-net complexity and includes a confidence term. Without this condition the law still holds, with an extra factor of order $\sqrt{n/Q}$ when $Q\ge n$; for $Q\gg n$ this loss occurs for some normalized log-concave covariates. For these covariates, Klartag's bound on the KLS constant yields the result with a $\sqrt{\log d}$ loss in the Lipschitz lower bound, which a recently announced proof of the KLS conjecture removes. The argument covers $\psi_\alpha
    
[^40]: 估计隐式期望对数密度比

    Estimating Implicit Expected Log Density Ratios

    [https://arxiv.org/abs/2610.38151](https://arxiv.org/abs/2610.38151)

    本文提出期望对数密度比（ELDR）这一新概念，揭示了许多天真使用密度比估计（DRE）的问题实为ELDR估计任务，证明了有限样本ELDR估计的根本性限制，并指出基于DRE的典型方法不适用于此任务，从而为定制化ELDR估计器奠定理论基础。

    

    当无法计算精确概率时，密度比估计（DRE）是在密度比广泛出现的应用领域（从实验设计到生成建模和强化学习）中的关键子程序。在本文中，我们引入了期望对数密度比（ELDR）的概念：即在某个第三种（可能不同的）测度下进行积分的对数密度比。我们证明了许多在隐式密度下天真地使用DRE的问题实际上是ELDR估计任务，并证明了有限样本ELDR估计存在根本性的限制。基于这些结果，我们认为典型的基于DRE的方法不适用于ELDR估计，并为定制化的ELDR估计器提供了一些基础性的理论依据。为了进行演示，我们对一些DRE方法提出了一个简单的修改，使得收敛到积分分布的样本能够出现在训练数据中。我们通过……（摘要此处截断）

    arXiv:2610.38151v1 Announce Type: cross  Abstract: When exact probabilities cannot be computed, \emph{density ratio estimation (DRE)} is a key subroutine in the wide range of applications where density ratios appear, from experimental design to generative modelling and reinforcement learning. In this paper, we introduce the concept of an \emph{expected log density ratio (ELDR)}: log density ratios that are integrated under some third, possibly distinct measure. We show many problems with implicit densities where DRE is na\"ively used are actually ELDR estimation tasks, and prove fundamental limitations on finite-sample ELDR estimation. Based on these results, we argue that the typical DRE-based approaches are unsuitable for ELDR estimation, and provide some foundational motivation towards bespoke ELDR estimators. To demonstrate, we propose a simple modification to some DRE methods that allows samples convergent to the integral distribution to appear in training data. We show through be
    
[^41]: 多臂老虎机的纳什社会福利：轨迹级期望与高概率遗憾

    Nash Social Welfare for Multi Armed Bandits: Trajectory-wise Expected and High Probability Regret

    [https://arxiv.org/abs/2610.07737](https://arxiv.org/abs/2610.07737)

    该论文提出了一种新的“轨迹级纳什遗憾”度量，通过先对完整奖励样本路径取几何平均再求期望，弥补了现有度量忽略各轮奖励联合分布的缺陷，并借助詹森不等式证明其严格强于原有度量，从而更忠实地体现纳什社会福利的公平性目标。

    

    我们研究在纳什社会福利（NSW）目标下的公平多臂老虎机问题，该目标通过累积奖励的几何平均来衡量性能。现有工作将纳什遗憾定义为 $\mathrm{NR}_T = \mu^\star - (\prod_{t=1}^T \mathbb{E}\mu_{I_t})^{1/T}$，其中 $\mu_{I_t}$ 是推荐臂 $I_t$ 的平均奖励，$T$ 是时间范围。由于该定义将几何平均应用于每轮的边际期望，忽略了各轮奖励之间的联合分布，未能在轨迹层面体现NSW的公平性动机。我们提出轨迹级纳什遗憾 $\widetilde{\mathrm{NR}}_T = \mu^\star - \mathbb{E}[(\prod_{t=1}^T \mu_{I_t})^{1/T}]$，它在取期望之前先对完整样本路径计算几何平均，从而更忠实地刻画NSW的公平性。根据詹森不等式，$\widetilde{\mathrm{NR}}_T \geq \mathrm{NR}_T$，这使其成为一个严格更强的度量指标。我们还引入了（摘要在此处截断）

    arXiv:2610.07737v1 Announce Type: cross  Abstract: We study fair multi-armed bandits under the Nash Social Welfare (NSW) objective, which measures performance via the geometric mean of accumulated rewards. Existing work defines Nash regret as $\mathrm{NR}_T = \mu^\star - (\prod_{t=1}^T \mathbb{E}\mu_{I_t})^{1/T}$, where $\mu_{I_t}$ is the mean reward of the recommended arm $I_t$ and $T$ is the horizon. Since it applies the geometric mean to per-round marginal expectations, it ignores the joint distribution of rewards across rounds, leaving the NSW fairness motivation unaddressed at the trajectory level. We propose \emph{trajectory-wise Nash regret} $\widetilde{\mathrm{NR}}_T = \mu^\star - \mathbb{E}[(\prod_{t=1}^T \mu_{I_t})^{1/T}]$, which computes the geometric mean over complete sample paths before taking expectations, capturing NSW fairness more faithfully. By Jensen's inequality, $\widetilde{\mathrm{NR}}_T \geq \mathrm{NR}_T$, making it a strictly stronger metric. We also introduce
    
[^42]: 你的模型已经知道——不要教它，学会问它：软提示用于视觉语言模型的少样本适配

    Your Model Already Knows Don't Teach It, Learn to Ask It: Soft Prompting for Few-Shot Adaptation of Vision-Language Models

    [https://arxiv.org/abs/2609.11310](https://arxiv.org/abs/2609.11310)

    该论文发现，将少量可学习的软提示词元放置在视觉与文本词元的跨模态边界处并以空格词元初始化，仅需约七千个可训练参数即可在域外少样本目标检测中匹敌最佳LoRA微调配置，同时将训练参数减少超过两万倍。

    

    我们研究在航空、工业和医学影像等域外设置下，使用视觉语言模型（VLM）进行少样本目标检测，仅用十张标注图像作为监督。现有的适配方法包括离散提示优化和LoRA微调。我们重新审视了第三种选择：软提示（soft prompting），即只优化少量连续的提示词元，同时保持预训练骨干网络完全冻结。我们确定了两个关键设计选择：第一，将提示词元放置在视觉词元与文本词元之间的跨模态边界处，其效果优于其他放置方式（10.0 对比 8.4 mAP）；第二，使用空格词元来初始化提示，其效果优于语义初始化和随机初始化。借助这些设计选择，仅一到三个可学习的词元（平均7,168个参数）在Roboflow20-VL数据集上（14.2 mAP，10-shot）即可达到最佳LoRA配置的性能，而训练参数减少了超过20,000倍。软提示仍然更难优化……

    arXiv:2609.11310v1 Announce Type: cross  Abstract: We address few-shot object detection with vision-language models (VLMs) in out-of-domain settings such as aerial, industrial, and medical imagery, using only ten annotated images for supervision. Existing adaptation methods are discrete prompt optimization and LoRA fine-tuning. We revisit a third option: soft prompting, where a small number of continuous prompt tokens are optimized while the pretrained backbone remains frozen.   We identify two key design choices. First, placing prompt tokens at the cross-modal boundary between visual and text tokens outperforms other placements (10.0 vs. 8.4 mAP). Second, initializing prompts from the empty space token outperforms semantic and random initialization.   With these choices, one to three learned tokens (7,168 parameters on average) match the best LoRA configuration on Roboflow20-VL (14.2 mAP, 10-shot) while training over 20,000x fewer parameters. Soft prompting remains harder to optimize,
    
[^43]: 学习重塑内部表示中的幂律各向异性

    Learning reshapes power-law anisotropy in internal representations

    [https://arxiv.org/abs/2608.15239](https://arxiv.org/abs/2608.15239)

    该论文通过精确求解两层线性网络的学习动态，揭示了幂律各向异性在内部表示中的形成机制，并发现特征学习机制下指数呈现非单调且多阶段演化，而惰性机制下行为不同。

    

    摘要：在从最先进的语言模型到小鼠大脑皮层等广泛的生物和人工神经系统中，内部表示中的幂律各向异性已被观察到。这种各向异性是高维信息处理的关键几何特性，并支撑着多种理论分析。然而，其从输入结构和任务驱动学习中涌现的机制仍不清楚。在此，我们通过精确求解一个宽两层线性神经网络在教师-学生设置下，具有幂律输入和教师结构的学习动态，来刻画这一形成过程。我们表明，在特征学习机制中，内部表示谱的局部幂律指数在训练过程中非单调演化，并在模式和训练时间上表现出多达四个不同的渐近区域。相比之下，在惰性机制中，该指数重新...

    arXiv:2608.15239v1 Announce Type: new  Abstract: Power-law anisotropy in internal representations has been observed across a wide range of biological and artificial neural systems, from state-of-the-art language models to the mouse cerebral cortex. This anisotropy is a key geometric property of high-dimensional information processing and underlies a variety of theoretical analyses. However, the mechanism by which it emerges from input structure and task-driven learning has remained unclear. Here, we characterize this formation process by exactly solving the learning dynamics of a wide two-layer linear neural network in a teacher--student setting with power-law input and teacher structures. We show that, in the feature-learning regime, the local power-law exponent of the internal-representation spectrum evolves nonmonotonically over the course of training and exhibits up to four distinct asymptotic regimes across modes and training times. By contrast, in the lazy regime, the exponent re
    
[^44]: 利用生成模型辅助蒙特卡洛采样

    Leveraging generative models to assist Monte Carlo sampling

    [https://arxiv.org/abs/2608.07648](https://arxiv.org/abs/2608.07648)

    本教程综述探讨了将归一化流和扩散模型等生成模型作为采样工具来辅助蒙特卡洛采样的新范式，以应对高维及多模态分布采样中的挑战。

    

    采样高维概率分布是科学计算中的一项核心任务，其应用涵盖贝叶斯推断、统计物理和分子模拟等诸多领域。尽管经过数十年的方法学发展，两大挑战依然存在：在高维空间中的可扩展性，以及高效探索以亚稳态为特征的多模态分布。马尔可夫链蒙特卡洛、回火方法或基于集体变量的增强采样等经典方法取得了重大成功，但它们也面临内在的局限性。本教程综述探讨了近期在机器学习与计算统计物理交叉领域兴起的一种新范式：将生成模型用作采样工具。在这一背景下，归一化流和扩散模型等模型不再用于其传统的数据驱动场景，而是作为灵活的概率……（原文摘要在此处截断）

    arXiv:2608.07648v2 Announce Type: replace-cross  Abstract: Sampling high-dimensional probability distributions is a central task in scientific computing, with applications ranging from Bayesian inference to statistical physics and molecular simulation. Despite decades of methodological developments, two major challenges remain: scaling to high dimensions and efficiently exploring multimodal distributions characterized by metastable states. Classical approaches such as Markov chain Monte Carlo, tempering methods, or enhanced sampling based on collective variables have achieved major successes, but they also face intrinsic limitations. This tutorial review explores a new paradigm that has recently emerged at the interface of machine learning and computational statistical physics: the use of generative models as tools for sampling. In this context, models such as normalizing flows and diffusion models are not used in their traditional data-driven setting, but rather as flexible probabilis
    
[^45]: 何时轨迹级监督能够支持高效的离线强化学习？

    When Does Trajectory-Level Supervision Permit Efficient Offline Reinforcement Learning?

    [https://arxiv.org/abs/2606.18531](https://arxiv.org/abs/2606.18531)

    该论文提出了 OPAC 悲观 actor-critic 算法，证明在仅有轨迹级结果标签（如任务成败或人类偏好）的弱监督下，通过联合学习潜在每步奖励，可在单策略覆盖下以 Õ(H⁴C_sa/ε²) 条轨迹的样本复杂度找到 ε-最优策略，并给出了匹配的下界。

    

    离线强化学习通常是在过程级奖励监督的假设下进行分析的，然而许多序列决策数据集仅记录轨迹级的结果，例如任务是否成功、最终得分，或两条轨迹之间的人类偏好。我们针对这类反馈下的离线策略优化建立了统计理论。对于每条轨迹仅带一个标量结果标签的累积奖励目标，我们提出了 OPAC——一种悲观的 actor-critic 算法，它在学习 critic 的同时联合学习一个潜在的每步奖励。在有界且条件无偏的结果标签下，在单策略覆盖及所述函数类假设下，OPAC 仅需 Õ(H⁴C_sa/ε²) 条轨迹即可找到 ε-最优策略。相应的最坏情况下的下界与显式的 H、C_sa、ε 因子相匹配，其中对数阶的函数类项被单独分离。该方法还可扩展至成对轨迹偏好反馈。

    arXiv:2606.18531v2 Announce Type: replace-cross  Abstract: Offline reinforcement learning is typically analyzed under process-level reward supervision, yet many sequential decision datasets record only trajectory-level outcomes, such as task success, a final score, or a human preference between two trajectories. We develop a statistical theory of offline policy optimization from such feedback. For the cumulative-reward objective with one scalar outcome label per trajectory, we propose OPAC, a pessimistic actor-critic algorithm that learns a latent per-step reward together with the critic. Under bounded, conditionally unbiased outcome labels, OPAC finds an $\varepsilon$-optimal policy from $\widetilde O(H^4C_{sa}/\varepsilon^2)$ trajectories under single-policy coverage and the stated function-class assumptions. A worst-case lower bound matches the explicit $H,C_{sa},\varepsilon$ factors, with logarithmic function-class terms kept separate. The approach extends to pairwise trajectory pr
    
[^46]: 面向刚性与高维常微分方程的稳定且可扩展的概率数值求解器

    Stable and Scalable Probabilistic Numerical Solvers for Stiff and High-Dimensional ODEs

    [https://arxiv.org/abs/2606.08203](https://arxiv.org/abs/2606.08203)

    本文提出无矩阵更新步骤与迭代重线性化两种互补策略，开发出既稳定又能线性扩展的概率ODE求解器，解决了刚性与高维常微分方程求解中稳定性与可扩展性不可兼得的难题。

    

    基于滤波的常微分方程（ODE）概率数值求解器已被确立为一种灵活高效的仿真框架，并具备内建的数值不确定性量化能力。然而，既刚性又高维的问题仍然是一个挑战，因为现有方法要么稳定但在ODE维度上具有立方级的计算成本，要么以牺牲稳定性为代价来实现线性扩展。本文弥补了这一空白，开发了既稳定又可扩展的概率ODE求解器。我们提出了两种互补的策略：首先，我们开发了一种无矩阵更新步骤，利用雅可比向量积、迭代线性求解器和随机协方差估计来实现线性扩展，同时保持稳定性；其次，我们提出迭代重线性化，在不牺牲可扩展性的前提下进一步提高稳定性，使概率ODE求解器成为完全隐式方法。

    arXiv:2606.08203v2 Announce Type: replace-cross  Abstract: Filtering-based probabilistic numerical solvers for ordinary differential equations (ODEs) have been established as a flexible and efficient simulation framework with built-in numerical uncertainty quantification. However, problems that are both stiff and high-dimensional remain a challenge, as current methods are either stable and have cubic cost in the ODE dimension, or scale linearly at the expense of stability. In this paper, we close this gap and develop probabilistic ODE solvers that are both stable and scalable. We propose two complementary strategies. First, we develop a matrix-free update step that uses Jacobian-vector products, iterative linear solvers, and stochastic covariance estimation to enable linear scaling, all while retaining stability. Second, we propose iterative re-linearization to further improve stability without sacrificing scalability, turning probabilistic ODE solvers into fully implicit methods. We e
    
[^47]: 你的SaaS是一种保险产品：来自AI订阅的精算框架与实证证据

    Your SaaS Is an Insurance Product: An Actuarial Framework and Empirical Evidence from AI Subscriptions

    [https://arxiv.org/abs/2605.16699](https://arxiv.org/abs/2605.16699)

    该论文提出将SaaS（尤其是AI订阅服务）视为保险产品的精算框架，并通过对数十亿次API调用的实证分析证明：使用量上限会逆转客户池汇聚的经济逻辑，使服务现有客户比扩大客户规模更有价值，同时给出了准备金规模的计算方法。

    

    使用量上限可以使汇聚现有客户更具价值，同时降低扩大客户池所带来的收益。我们推导出了这种价值逆转的条件，并在两个AI工作负载中进行了实测。在对Chutes平台55.1亿次调用记录的重放分析中，每日配额在41周中的35周内提高了通过汇聚节省的独立安全边际比例，并在全部41周中都降低了扩大客户池的收益。将账户范围从随机一半扩展到全部客户，在上限引入前使每个账户的波动中位数降低了22.3%，而在上限引入后仅降低1.2%；在FreeInference上的相应降幅分别为23.9%和21.4%。匹配组合规模后，两个服务之间的排序发生了逆转。在受控模拟中，共享成本冲击使组合成本的99百分位数上升9.6%，同时保持每个账户的成本分布不变。我们还展示了在确定准备金规模时如何计入预期贡献。这些调用轨迹衡量的是工作负载，而金融示例……（摘要原文在此处截断）

    arXiv:2605.16699v2 Announce Type: replace  Abstract: A usage cap can make pooling current customers more valuable while reducing the benefit of expanding the pool. We derive the condition for this reversal and measure it in two AI workloads. In a replay of 5.51 billion calls on Chutes, a daily allowance increased the fraction of separate safety margins saved by pooling in 35 of 41 weeks. It reduced the benefit of expanding the pool in all 41. Moving from a random half of the accounts to the full roster reduced fluctuation per account by a median 22.3% before the cap and 1.2% after it. The corresponding reductions on FreeInference were 23.9% and 21.4%. Matching portfolio size reversed the ordering across services. In a controlled simulation, a shared cost shock raises the 99th percentile of portfolio cost by 9.6% while preserving every account's cost distribution. We show how to credit expected contribution when sizing a reserve. The traces measure workload, while the financial examples
    
[^48]: 差分隐私模型合并

    Differentially Private Model Merging

    [https://arxiv.org/abs/2604.20985](https://arxiv.org/abs/2604.20985)

    该论文提出两种无需额外训练的后处理方法（随机选择与线性组合），可将一组具有不同隐私权衡的已有模型合并，生成满足任意目标差分隐私要求的新模型，并通过 Rényi 差分隐私核算精确刻画了隐私/效用权衡。

    

    在机器学习中，推理或部署阶段的隐私需求常常因政策、法规或用户偏好的变化而不断演变。在本工作中，我们旨在给定一组在同一数据集上以不同隐私/效用权衡训练得到的现有模型，无需额外训练即可构建一系列模型以满足任意目标差分隐私（DP）要求。我们提出了两种后处理技术，即随机选择和线性组合，以生成满足任意目标隐私参数的最终隐私模型。我们从 Rényi 差分隐私和隐私损失分布的视角，对一般问题以及私有均值估计问题提供了这些方法的隐私核算，其中在私有均值估计中我们精确刻画了隐私/效用权衡并比较了这两种机制。在实验方面，我们在多个模型以及合成……（摘要在此处截断）

    arXiv:2604.20985v3 Announce Type: replace-cross  Abstract: In machine learning, privacy requirements at inference or deployment time often evolve due to changing policies, regulations, or user preferences. In this work, we aim to construct a magnitude of models to satisfy any target differential privacy (DP) requirement without additional training, given a set of existing models trained on the same dataset with different privacy/utility tradeoffs. We propose two post-processing techniques, namely random selection and linear combination, to generate final private models satisfying any target privacy parameter. We provide privacy accounting of these approaches from the lens of R'enyi DP and privacy loss distributions on general problems, as well as on private mean estimation, where we precisely characterize the privacy/utility tradeoffs and compare the two mechanisms. Empirically, we demonstrate the effectiveness of our approaches and validate our analyses on several models and both synt
    
[^49]: Portmanteau 定理的一个自包含证明

    A Self-Contained Proof of the Portmanteau Theorem

    [https://arxiv.org/abs/2604.00848](https://arxiv.org/abs/2604.00848)

    本文提出了 Portmanteau 定理的一个自包含的循环证明，通过借助 Skorokhod 表示定理与标准收敛定理替代零散的 ε-δ 逼近，使整个论证保持严格的概率性。

    

    弱收敛，也称为依分布收敛，形式化了随机变量序列逐渐稳定于某个固定极限分布这一思想。虽然弱收敛对于一维随机变量在几何上是直观的，但对于高维随机向量，验证弱收敛变得十分繁琐。Portmanteau 定理通过提供弱收敛的七种等价刻画来解决这一复杂性。本文给出了 Portmanteau 定理的一个自包含的循环证明，并在证明之前对其发展历程进行了简要的历史回顾以及必要的预备知识介绍。本文的证明不依赖于零散的 ε-δ 逼近，而是利用 Skorokhod 表示定理和标准收敛定理，使论证始终保持严格的概率性。

    arXiv:2604.00848v3 Announce Type: replace-cross  Abstract: Weak convergence, also known as convergence in distribution, formalizes the idea of a sequence of random variables gradually stabilizing toward a fixed limiting distribution. While weak convergence is geometrically intuitive for one-dimensional random variables, verifying it becomes cumbersome for random vectors in higher dimensions. The Portmanteau Theorem addresses this complexity by providing seven equivalent characterizations of weak convergence. This paper presents a self-contained cyclic proof of the Portmanteau Theorem, preceded by a brief historical overview of its development and necessary preliminaries. Rather than relying on disjointed $\varepsilon$-$\delta$ approximations, the proof presented leverages Skorokhod's Representation Theorem and standard convergence theorems to keep the argument strictly probabilistic.
    
[^50]: 通过近端采样器实现约束采样与复合采样

    Constrained and Composite Sampling via Proximal Sampler

    [https://arxiv.org/abs/2602.14478](https://arxiv.org/abs/2602.14478)

    该论文提出基于近端采样器的框架，通过上图提升、割平面方法与拒绝采样，实现了凸集上约束采样及复合密度 $e^{-f-h}$ 的采样，且仅需分离、求值和次梯度预言机，摆脱了对投影和障碍函数的依赖。

    

    我们研究两类对数凹采样问题：约束采样和复合采样。首先，我们考虑在凸集 $K\subset\mathbb R^d$ 上从正比于 $e^{-f}$ 的分布中采样，其中 $f$ 是凸函数。通过上图提升技术，我们将该问题归约为在 $\mathbb R^{d+1}$ 中的凸集上带一维指数倾斜的均匀采样问题。随后，我们将近端采样器应用于提升后的分布。我们利用割平面方法和拒绝采样，开发了其受限高斯预言机的无偏实现，该实现仅需 $K$ 的分离预言机以及 $f$ 的求值和次梯度预言机，而无需依赖投影或障碍函数。其次，我们研究从 $e^{-f-h}$ 中进行复合采样，其中 $f$ 和 $h$ 是闭凸函数。这种结构在贝叶斯推断中自然出现，其中 $f$ 表示数据保真度，$h$ 编码先验信息。通过应用……（摘要原文在此处截断）

    arXiv:2602.14478v2 Announce Type: replace-cross  Abstract: We study two log-concave sampling problems: constrained sampling and composite sampling. First, we consider sampling from a distribution proportional to $e^{-f}$ on a convex set $K\subset\mathbb R^d$, where $f$ is convex. Using an epigraph lifting, we reduce this problem to uniform sampling up to a one-dimensional exponential tilt over a convex set in $\mathbb R^{d+1}$. We then apply the proximal sampler to the lifted distribution. We develop an unbiased implementation of its restricted Gaussian oracle by using the cutting-plane method and rejection sampling, requiring only a separation oracle for $K$ and evaluation and subgradient oracles for $f$, without relying on projections or barrier functions.   Second, we study composite sampling from $e^{-f-h}$, where $f$ and $h$ are closed and convex. This structure arises naturally in Bayesian inference, where $f$ represents data fidelity and $h$ encodes prior information. By applyin
    
[^51]: 球面上的谱贝叶斯回归

    Spectral Bayesian Regression on the Sphere

    [https://arxiv.org/abs/2601.20528](https://arxiv.org/abs/2601.20528)

    该论文首次对球面上采用截断各向同性高斯先验的贝叶斯回归中精确的非对角高斯后验给出了有限样本的极小极大最优收缩率分析，并证明通过边际似然自动选择截断水平、谱衰减和先验尺度等超参数，可在整个Sobolev球类上一致地实现相差至多一个对数因子的极小极大后验收缩率。

    

    我们研究单位球面上的贝叶斯回归问题，在密度上下均有界的随机设计下采用截断各向同性高斯先验。针对球谐函数经验格拉姆（Gram）矩阵的集中不等式，使我们能够对精确的非对角高斯后验进行有限样本分析，包括在高概率设计事件上的非渐近二阶矩界。在合适的截断水平下，收敛速度达到极小极大最优；当先验比真实函数更光滑时，我们给出了显式的较慢收敛速度。当截断水平、谱衰减和先验尺度在有限网格上通过边际似然选择且噪声方差已知时，后验在整个Sobolev球类上一致地以极小极大速度收缩（至多相差一个对数因子）。我们还给出了固定截断水平下可信球覆盖性的二分性结论，以及后验均值的平滑样条表示。文中通过二维……（原文摘要至此截断）

    arXiv:2601.20528v2 Announce Type: replace-cross  Abstract: We study Bayesian regression on the unit sphere with truncated isotropic Gaussian priors under random design with density bounded above and below. A concentration inequality for the empirical Gram matrix of the spherical harmonics gives a finite-sample analysis of the exact, non-diagonal Gaussian posterior, including a non-asymptotic second-moment bound on a high-probability design event. The rates are minimax for a suitable truncation level, with explicit slower rates when the prior is smoother than the truth. When truncation level, spectral decay and prior scale are chosen by marginal likelihood over finite grids, with known noise variance, the posterior contracts at the minimax rate up to a logarithmic factor, uniformly over Sobolev balls. We also give a coverage dichotomy for credible balls at a fixed truncation level and a smoothing-spline representation of the posterior mean. Numerical illustrations on the two-dimensional
    
[^52]: 一种带陈旧记忆预言机的异步算法加速不动点框架

    An Accelerated Fixed-Point-Based Framework with Stale-Memory Oracles for Asynchronous Algorithms

    [https://arxiv.org/abs/2512.13547](https://arxiv.org/abs/2512.13547)

    该论文提出了一种结合Nesterov加速技术与KM不动点迭代、并支持陈旧异步预言机的新框架，将收敛率从经典的O(1/k)提升至O(1/k²)。

    

    我们开发了一种新颖的加速不动点框架，配备了陈旧和异步预言机，用于逼近非扩张算子的不动点（或等价地，共强制算子的根），这是科学计算中的一个核心问题。我们的方法同时利用了Nesterov加速技术和Krasnosel'skiĭ-Mann（KM）不动点迭代，同时考虑了广泛的一类陈旧和异步预言机。我们方法的关键在于引入了一类通用的陈旧记忆预言机，它涵盖了各种异步计算机制。在适当的参数更新规则下，我们为残差的平方范数建立了O(1/k²)非渐近和o(1/k²)渐近的期望收敛率。我们的收敛率显著优于经典不动点类方法中的O(1/k)收敛率，包括其最先进的异步变体。

    arXiv:2512.13547v2 Announce Type: replace-cross  Abstract: We develop a novel accelerated fixed-point-based framework equipped with stale and asynchronous oracles to approximate a fixed point of a nonexpansive operator (or equivalently, a root of a co-coercive operator), a central problem in scientific computing. Our approach leverages both Nesterov's acceleration technique and the Krasnosel'ski\v{i}-Mann (KM) fixed-point iteration, while accounting for a wide class of stale and asynchronous oracles. Key to our approach is the introduction of a generic class of stale-memory oracles, which covers various asynchronous computational mechanisms. Under appropriate parameter update rules, we establish both $\mathcal{O}(1/k^2)$ non-asymptotic and $o(1/k^2)$ asymptotic convergence rates in expectation for the squared norm of the residual. Our rate significantly improves the $\mathcal{O}(1/k)$ rates in classical fixed-point-type methods, including their state-of-the-art asynchronous variants. W
    
[^53]: 通过利用任意协方差结构增强信号比例估计

    Enhancing Signal Proportion Estimation Through Leveraging Arbitrary Covariance Structures

    [https://arxiv.org/abs/2507.11922](https://arxiv.org/abs/2507.11922)

    本文提出了一种新型的信号比例估计方法，通过引入主因子近似技术来利用变量间任意的协方差依赖结构，使得估计器在各种稀疏性水平和依赖条件下都能取得更好的性能。

    

    准确估计大量变量中真实信号的比例，对于提高科学研究的精度和可靠性至关重要。传统的信号比例估计方法通常假设变量之间相互独立，并要求满足特定的信号稀疏性条件，这限制了它们在现实场景（这些假设可能不成立的情况）中的适用性。本文提出了一种新颖的信号比例估计方法，该方法能够利用变量之间任意的协方差依赖信息，从而在广泛的稀疏性水平和依赖结构下提升估计性能。基于先前为信号比例提供置信下界的研究工作，我们通过引入主因子近似方法来考虑变量间的依赖性，从而对这一方法进行了扩展。我们的理论结果为理解信号稀疏性、信号强度和协方差依赖性之间的相互作用提供了更深入的见解。

    arXiv:2507.11922v3 Announce Type: replace-cross  Abstract: Accurately estimating the proportion of true signals among a large number of variables is crucial for enhancing the precision and reliability of scientific research. Traditional signal proportion estimators often assume independence among variables and specific signal sparsity conditions, limiting their applicability in real-world scenarios where such assumptions may not hold. This paper introduces a novel signal proportion estimator that leverages arbitrary covariance dependence information among variables, thereby improving performance across a wide range of sparsity levels and dependence structures. Building on previous work that provides lower confidence bounds for signal proportions, we extend this approach by incorporating the principal factor approximation procedure to account for variable dependence. Our theoretical insights offer a deeper understanding of how signal sparsity, signal intensity, and covariance dependence
    
[^54]: 非线性 $\ell^2$ 正则化最小二乘中的逐点置信度估计

    Pointwise confidence estimation in the non-linear $\ell^2$-regularized least squares

    [https://arxiv.org/abs/2506.07088](https://arxiv.org/abs/2506.07088)

    本文针对非线性 $\ell^2$ 正则化最小二乘的局部极小值点提出了高概率、非渐近的逐点置信界，通过逆 Hessian 加权范数刻画测试点与训练数据的相似度，是经典线性置信区间 $x^{\top}\text{Cov}^{-1}x$ 的非渐近推广。

    

    我们考虑在固定设计的 $\ell^2$ 正则化非线性最小二乘设置下，具有高概率保证的非渐近置信度估计问题。特别地，我们研究了正则化训练损失局部极小值点的置信度估计。我们给出了一个逐点置信界，即该界对于任意给定固定测试输入 $x$ 上的预测均成立。重要的是，所提出的置信界随测试输入在预测器隐式特征空间中与训练数据的相似度而变化（例如，当测试输入远离训练数据分布时，该界会变得很大）。这一理想的特性由包含目标函数逆 Hessian 矩阵的加权范数来刻画，它是线性设置中对应量 $x^{\top} \text{Cov}^{-1} x$ 的推广形式。我们的广义结果可被视为经典置信区间的非渐近对应版本。

    arXiv:2506.07088v3 Announce Type: replace  Abstract: We consider a high-probability non-asymptotic confidence estimation in the $\ell^2$-regularized non-linear least-squares setting with fixed design. In particular, we study confidence estimation for local minimizers of the regularized training loss. We show a pointwise confidence bound, meaning that it holds for the prediction on any given fixed test input $x$. Importantly, the proposed confidence bound scales with similarity of the test input to the training data in the implicit feature space of the predictor (for instance, becoming very large when the test input lies far outside of the training data). This desirable last feature is captured by the weighted norm involving the inverse-Hessian matrix of the objective function, which is a generalized version of its counterpart in the linear setting, $x^{\top} \text{Cov}^{-1} x$. Our generalized result can be regarded as a non-asymptotic counterpart of the classical confidence interval b
    
[^55]: 揭示观察性研究中的偏差机制

    Uncovering Bias Mechanisms in Observational Studies

    [https://arxiv.org/abs/2506.01191](https://arxiv.org/abs/2506.01191)

    本研究提出利用偏差大小与干扰函数估计器预测性能之间的关系来区分常见因果偏差来源（如隐藏混杂或参与者选择），为揭示观察性研究中偏差背后的潜在机制提供了新方法。

    

    观察性研究是因果推断的重要资源，但常常受到系统性偏差的影响。以往的研究主要集中在通过敏感性分析和与随机对照试验的比较来检测这些偏差，或通过去偏差技术来减轻它们。然而，目前仍缺乏揭示这些偏差背后潜在机制的方法，例如判断偏差是由隐藏的混杂因素还是参与者选择所导致。在这项工作中，我们展示了偏差大小与干扰函数估计器（在观察性研究中）的预测性能之间的关系，可以帮助区分常见的因果偏差来源。我们通过大量的合成实验和一个真实世界案例研究验证了我们的方法论，证明了其在揭示观察到的偏差背后机制方面的有效性。我们的框架为理解和表征观察性研究中的偏差提供了一个新的视角。

    arXiv:2506.01191v2 Announce Type: replace-cross  Abstract: Observational studies are a key resource for causal inference but are often affected by systematic biases. Prior work has focused mainly on detecting these biases, via sensitivity analyses and comparisons with randomized controlled trials, or mitigating them through debiasing techniques. However, there remains a lack of methodology for uncovering the underlying mechanisms driving these biases, e.g., whether due to hidden confounding or selection of participants. In this work, we show that the relationship between bias magnitude and the predictive performance of nuisance function estimators (in the observational study) can help distinguish among common sources of causal bias. We validate our methodology through extensive synthetic experiments and a real-world case study, demonstrating its effectiveness in revealing the mechanisms behind observed biases. Our framework offers a new lens for understanding and characterizing bias in
    
[^56]: Progression：一种用于回归的外推原理

    Progression: an extrapolation principle for regression

    [https://arxiv.org/abs/2410.23246](https://arxiv.org/abs/2410.23246)

    该论文基于尾部依赖性理论提出了一种名为 progression 的新颖半参数外推原理，通过数据自适应的边际变换，在训练数据范围之外为回归预测的近似误差提供理论保证。

    

    当需要在训练数据范围之外的测试点上进行预测时，就会产生回归外推问题，即分布外泛化问题。在这种情况下，统计学和机器学习领域中针对回归方法的非参数保证通常会失效。基于尾部依赖性理论，我们提出了一种新颖的统计外推原理。在经过适当的、数据自适应的边际变换之后，该原理假设预测变量与响应变量在训练预测样本的边界处存在简单的关系。这一假设适用于广泛的模型，包括带加性噪声的非参数回归函数。我们的半参数方法 progression 利用了这一外推原理，并在超出训练数据范围的情况下对近似误差提供了保证。我们展示了如何将该原理有效地与现有方法相结合。

    arXiv:2410.23246v2 Announce Type: replace-cross  Abstract: The problem of regression extrapolation, or out-of-distribution generalization, arises when predictions are required at test points outside the range of the training data. In such cases, the non-parametric guarantees for regression methods from both statistics and machine learning typically fail. Based on the theory of tail dependence, we propose a novel statistical extrapolation principle. After a suitable, data-adaptive marginal transformation, it assumes a simple relationship between predictors and the response at the boundary of the training predictor samples. This assumption holds for a wide range of models, including non-parametric regression functions with additive noise. Our semi-parametric method, \texttt{progression}, leverages this extrapolation principle and offers guarantees on the approximation error beyond the training data range. We demonstrate how this principle can be effectively integrated with existing appro
    
[^57]: 非平凡节省的不可知成员查询学习：新结果与新技术

    Agnostic Membership Query Learning with Nontrivial Savings: New Results, Techniques

    [https://arxiv.org/abs/2311.06690](https://arxiv.org/abs/2311.06690)

    本文针对不可知学习前沿的试金石类提出了多个带成员查询的高效学习算法，其中核心成果是为由至多 n^0.99 个次对数度 k 多项式阈值函数门组成的电路给出了运行时间 2^(n-s(n))（节省量 s(n) 约为 n/(k+1)）的不可知学习算法，实现了相对平凡 2^n 运行时间的非平凡计算节省。

    

    在不可知学习模型中设计计算高效的算法是出了名的困难。在本工作中，我们考虑对处于不可知学习前沿的试金石类进行带成员查询的不可知学习，重点关注相对于平凡运行时间 2^n 能够节省多少计算量。这一方法受到“非平凡节省学习”（Servedio 和 Tan，2017）研究的启发并延续了该研究。为此，我们建立了多个不可知学习算法，其亮点包括：1. 一个针对由至多 n^0.99 个门组成的电路的不可知学习算法，其中每个门可以是任何可由次对数度 k 多项式阈值函数计算的函数（电路深度仅受规模约束）。该算法运行时间为 2^(n-s(n))，其中 s(n) 约为 n/(k+1)，并在 {0,1}^n 上未标记示例的均匀分布下进行学习。2. 一个针对……（摘要在此处截断）

    arXiv:2311.06690v2 Announce Type: replace  Abstract: Designing computationally efficient algorithms in the agnostic learning model (Haussler, 1992; Kearns et al., 1994) is notoriously difficult. In this work, we consider agnostic learning with membership queries for touchstone classes at the frontier of agnostic learning, with a focus on how much computation can be saved over the trivial runtime of 2^n. This approach is inspired by and continues the study of "learning with nontrivial savings" (Servedio and Tan, 2017). To this end, we establish multiple agnostic learning algorithms, highlighted by:   1. An agnostic learning algorithm for circuits consisting of at most n^0.99 gates, which can each be any function computable by a sublogarithmic degree k polynomial threshold function (the depth of the circuit is bounded only by size). This algorithm runs in time 2^(n-s(n)) for s(n) approximately n/(k+1), and learns over the uniform distribution over unlabelled examples on {0,1}^n. 2. An ag
    
[^58]: 使用反事实预测集设计决策支持系统

    Designing Decision Support Systems Using Counterfactual Prediction Sets. (arXiv:2306.03928v1 [cs.LG])

    [http://arxiv.org/abs/2306.03928](http://arxiv.org/abs/2306.03928)

    本文提出了一种基于反事实预测集的决策支持系统设计方法，不同于传统的单一标签预测，它使用符合预测器构建预测集，并引导人类专家从中选择标签值。

    

    分类任务的决策支持系统通常被设计用于预测地面实况标签的值。然而，由于它们的预测并不完美，这些系统还需要让人类专家了解何时以及如何使用这些预测来更新自己的预测。不幸的是，这被证明是具有挑战性的。最近有人认为，另一种类型的决策支持系统可能会避开这个挑战。这些系统不是提供单个标签预测，而是使用符合预测器构建一组标签预测值，即预测集，并强制要求专家从预测集中预测一个标签值。然而，这些系统的设计和评估迄今仍依赖于样式化的专家模型，这引发了人们对它们的承诺的质疑。本文从在线学习的角度重新审视了这种系统的设计，并开发了一种不需要。

    Decision support systems for classification tasks are predominantly designed to predict the value of the ground truth labels. However, since their predictions are not perfect, these systems also need to make human experts understand when and how to use these predictions to update their own predictions. Unfortunately, this has been proven challenging. In this context, it has been recently argued that an alternative type of decision support systems may circumvent this challenge. Rather than providing a single label prediction, these systems provide a set of label prediction values constructed using a conformal predictor, namely a prediction set, and forcefully ask experts to predict a label value from the prediction set. However, the design and evaluation of these systems have so far relied on stylized expert models, questioning their promise. In this paper, we revisit the design of this type of systems from the perspective of online learning and develop a methodology that does not requi
    

