# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Likelihood-based estimation of logistic random dot product graphs under partial observation](https://arxiv.org/abs/2612.24911) | 本文针对逻辑链接随机点积图在部分观测下的潜在位置估计难题，提出了基于一阶线性化的中心化邻接谱嵌入并给出偏差—方差分解，进而开发了以cASE初始化的基于似然的改进估计方法。 |
| [^2] | [Latent Activity in Partial Membership Models for Multivariate Counts](https://arxiv.org/abs/2612.24889) | 该论文通过在缩放Dirichlet部分隶属模型中引入跨特征共享的潜在活性乘子，解决了多元计数数据中整体活性差异与特征隶属度差异相互混淆的问题，并提出了三种活性建模扩展方案以适应不同形式的计数变异。 |
| [^3] | [The Shape of Sample Complexity in Bayesian Best-Arm Identification](https://arxiv.org/abs/2612.24843) | 该论文刻画了贝叶斯固定置信度最优臂识别的样本复杂度，证明其由最优臂切换点附近的先验质量决定，并随密度指数 α 呈现三个相变阶段（α<2 时为 δ^(1-2/α)，α=2 时为 log²(1/δ)，α>2 时为 log(1/δ)）。 |
| [^4] | [A Semi-stochastic Sinkhorn Algorithm for Entropic Optimal Transport in the Imbalanced Support-size Regime](https://arxiv.org/abs/2612.24791) | 本文提出半随机Sinkhorn（SSS）算法，在不平衡支撑规模的熵正则最优传输问题中，将每次迭代成本降至O(min(m,n)·b)，同时保持与经典Sinkhorn算法相同的总体计算复杂度保证。 |
| [^5] | [Hogwild Hartigan k-means Clustering](https://arxiv.org/abs/2612.24756) | 提出Hogwild Hartigan算法，将Hartigan的重新分配准则应用于小批量数据，既避免了全样本批量应用导致的失败问题，又利用小批量实现了GPU并行加速的k均值聚类。 |
| [^6] | [Merging RL Experts: Skills Add, Drifts Compound](https://arxiv.org/abs/2612.24751) | 合并强化学习专家权重时，各专家技能基本能够相加保留，但模型漂移会超加性地复合（达各专家漂移之和的1.21至1.97倍），而将少数高敏感且共享的参数坐标恢复为基础值可有效缓解该问题。 |
| [^7] | [Learning Output Partitions for Interpretable and Efficient Multivariate Conformal Prediction](https://arxiv.org/abs/2612.24683) | 提出了因子化多变量共形预测（FMCP）这一模块化框架，通过学习输出坐标分区并将预测集构造为低维区域的笛卡尔积，在保证有限样本联合覆盖率的同时兼顾了预测区域的可解释性与体积效率。 |
| [^8] | [Multivariate Functional Approximation Neural Networks](https://arxiv.org/abs/2612.24439) | 本文提出多元函数逼近神经网络（MFANN），将基于 B 样条的多元函数逼近与神经网络的随机小批量优化相结合，在保持模型稀疏性和有限支撑的同时，能够有效拟合复杂解析函数和真实科学数据。 |
| [^9] | [Spectral and Directional Approximation in Sparse Variational Gaussian Processes](https://arxiv.org/abs/2612.24419) | 该论文为稀疏变分高斯过程的后验近似误差给出了紧致刻画：最优反向KL散度由子空间遗漏的谱质量 $L$ 与后验均值的方向距离 $d^2$ 共同决定（严格介于 $L+d^2$ 与 $2L+d^2$ 之间），并证明若允许在观测数据后选取任意线性泛函作为诱导变量，只需在协方差预算之外额外一维标量即可充分近似后验均值。 |
| [^10] | [Critical Batch Size and the Single-Sample Rule for Zeroth-Order SGD under Interpolation](https://arxiv.org/abs/2612.24408) | 该论文证明了插值条件下迷你批零阶SGD的收敛速率与一阶方法相当（仅相差维度因子d），并确定了一个临界批大小，低于该值时采用单样本规则即可最小化函数评估成本。 |
| [^11] | [Where to Learn the Flow: Adaptive Collocation for Flow Matching](https://arxiv.org/abs/2612.24314) | 提出样本对条件化的自适应配点方法，让每个源-目标对从集中于自身路径困难区域（以路径方向的局部不一致度等信号衡量）的自有分布中抽取训练时刻，并借助重要性加权在保持流匹配原始目标不变的前提下提升学习效率。 |
| [^12] | [Optimal Rates for Distribution Learning with Flow Matching on Compact Domains](https://arxiv.org/abs/2612.24225) | 该论文针对紧集上具有非零下界且直到边界均 Hölder 光滑的目标密度，为基于深度 ReLU 网络的流匹配估计（包括估计速度场的精确流及其 Runge-Kutta 离散化）建立了最优 Wasserstein-2 收敛速率。 |
| [^13] | [Eventual Samplewise Monotonicity of Optimal Ridge Regression](https://arxiv.org/abs/2612.24121) | 本文证明了在固定线性模型中，最优调参岭回归最终具有逐样本单调性，给出了样本量从 n 增加到 n+1 时风险的显式下降量 σ²d/n² + o(n⁻²)，并提供了一个保证严格下降的显式阈值 N。 |
| [^14] | [Regularized mean-field optimization problems: A conditional gradient approach in the flat geometry](https://arxiv.org/abs/2612.24108) | 本文提出了一种基于概率测度空间平坦几何的广义条件梯度算法，用于求解带熵、Fisher信息和Lp范数正则化的（可能非凸的）平均场优化问题，并在不同凸性假设下建立了从次线性到O(1/n)乃至线性的收敛速率。 |
| [^15] | [From Label Smoothing to Label Relaxation](https://arxiv.org/abs/2612.24085) | 论文提出“标签松弛”这一广义正则化技术，以由上概率分布表示的一组概率作为训练目标，实现对标签的真正松弛而非扭曲，从理论上改进了标签平滑方法。 |
| [^16] | [The Cost of Solving a Discounted Bellman Equation at One State](https://arxiv.org/abs/2612.24076) | 该论文证明了从单一状态估计最优折扣回报所需的模拟器调用次数在极小极大意义下为 $\min\{d, H\}\log(H/\varepsilon)$ 量级，该下界即使在确定性动力学下也成立，并给出了在随机转移下仍能达到该上界的算法。 |
| [^17] | [Bootstrap Localized Conformal Prediction: Decoupling Response Noise from Sample-Induced Uncertainty](https://arxiv.org/abs/2612.23997) | 该论文提出自助法局部化保形预测（BLCP），并通过理论和实验证明准确估计训练离散度并非关键瓶颈——用重复训练标准差替换MAD几乎不改变尾部覆盖率，而放宽宽度限制或改变区间选择目标才能带来实质性改进。 |
| [^18] | [Weighted confidence set via randomized allocation and honest weighting](https://arxiv.org/abs/2612.23955) | 提出RAhW框架，利用诚实的数据驱动权重与辅助随机化，在候选集统计相关的情况下仍能保证至少名义水平的覆盖率，并将聚合置信集的期望规模控制在最小候选集加上一个对数惩罚之内。 |
| [^19] | [From LLM Simulations to Targeting Decisions:Cross-Group Calibration](https://arxiv.org/abs/2612.23922) | 该论文提出跨组校准（CGC）方法，通过汇集观测结果与LLM预测之间的差异来修正各客户群体的处理效应估计，从而在每组实验数据稀缺的情况下显著提升定向营销决策的总收益，理论上证明了其优于传统组内校准，并在Expedia搜索数据的实证评估中捕获了约11%的最优收益。 |
| [^20] | [Multi-Step Data Forging and Sequential Auditing for Machine Unlearning](https://arxiv.org/abs/2612.23851) | 本文研究机器遗忘中的 $k$ 步数据伪造攻击——替换样本先偏离原始参数轨迹制造“已遗忘”假象再返回原轨迹——并借助二阶变分矩阵 $\mathbf{M}_k$ 界定可伪造数据序列集合的体积，从而为遗忘真实性的顺序审计提供理论基础。 |
| [^21] | [Semiparametric Regression with Synthetic Data: When Does Distributional Accuracy Suffice?](https://arxiv.org/abs/2612.23804) | 本文揭示了在半参数回归中，合成数据的分布即使在与真实分布常用度量下任意接近时，下游估计仍可能不一致，并给出了避免该失败所需的额外结构条件以及分布误差与下游估计误差之间的精确速率关系。 |
| [^22] | [Non-Uniform Language Identification in the Limit](https://arxiv.org/abs/2612.23785) | 本文通过 Angluin 极限识别条件的一个变体，刻画了哪些可数语言集合允许非均匀极限识别（即所需正例数量与呈现顺序无关但可依赖于目标），并进一步刻画了更强的均匀识别要求及多种放宽输出的变体能否克服非均匀识别的障碍。 |
| [^23] | [Last-iterate convergence of non-convex online SGD with dependent data](https://arxiv.org/abs/2612.23764) | 该论文针对数据服从φ-混合相关过程的非凸优化问题，建立了在线SGD的末次迭代收敛理论，揭示了采样策略、混合速率与优化动态如何共同决定收敛性，并分析了子采样和小批量采样缓解数据依赖影响的有效性。 |
| [^24] | [Identifying non-autonomous dynamics via hierarchical Koopman representations: Dynamical reorganization during sleep-state transitions](https://arxiv.org/abs/2612.23696) | 该论文提出KIND方法，将Koopman理论与分层表示学习结合，通过在状态、Koopman和潜空间中先线性化再自治化动力学，从有限稀疏观测中辨识非自治动力学并重建连续轨迹，成功应用于睡眠状态转换过程中的动力学重组分析。 |
| [^25] | [StrWAEs to Invariant Representations](https://arxiv.org/abs/2612.23671) | 本文提出StrWAEs，证明Wasserstein自编码器能够以有原则的方式自然融入条件独立性等结构约束，从而学习对干扰信息不变的潜在表示。 |
| [^26] | [ConformalEDA: Coverage-Guaranteed ML Predictors and Risk-Controlled Decisions in the Physical Design Flow](https://arxiv.org/abs/2612.23665) | 该论文提出ConformalEDA，针对物理设计数据违反可交换性假设的三大问题——样本完全重复聚类、设计系列稀少、标签实为分布——给出了具有覆盖保证的机器学习预测器和风险受控决策方法，使共形预测能可靠地应用于物理设计流程。 |
| [^27] | [Nonparametric Graphical Models for Distributional Random Objects](https://arxiv.org/abs/2612.23604) | 本文提出分布加性半图模型，将图模型中的节点建模为函数空间上的随机概率分布而非仅仅均值轨迹，借助两层核构造与均值加性精度算子（MAPO）实现了分布层面条件依赖的非参数图建模，尤其适用于静息态fMRI脑网络分析。 |
| [^28] | [Non-asymptotic dynamical mean field theory of Langevin algorithms in the spiked matrix model](https://arxiv.org/abs/2612.23526) | 该论文提出了基于谱表示的非渐近动力学平均场理论，克服了经典DMFT无法描述随机初始化下信号恢复的缺陷，并证明了在临界逆温度之上朗之万算法能以高概率在O(log N)次迭代内实现弱恢复。 |
| [^29] | [When to use emulation and adaptive sampling for Sobol' sensitivity analysis](https://arxiv.org/abs/2612.23482) | 本文通过比较计算成本与准确性，为Sobol'敏感性分析中如何选择代理模型及是否采用自适应采样提供了实用的决策指导方针。 |
| [^30] | [Refuting the RTD, NCTD, and Stable Sample Compression Conjectures](https://arxiv.org/abs/2612.23478) | 本文构造了一个VC维为 $d$ 的概念类，其递归教学维度和非冲突教学维度均达到 $\Omega(d^2)$，从而反驳了这些教学维度被VC维线性界定的长期猜想，并证明稳定样本压缩必须保留 $\Omega(d^2)$ 个样本。 |
| [^31] | [Arm Elimination is Optimal for Linear Bandits](https://arxiv.org/abs/2612.23457) | 该论文证明经典的“分阶段消除+G-最优探索”算法在任意紧致动作集的随机线性老虎机问题上，通过让后期阶段以更大概率失败，实现了无对数因子的 $O(d\sqrt{T})$ 最优遗憾，匹配极小极大下界。 |
| [^32] | [Amortised Multifidelity Neural Posterior Estimation via Stochastic Residual Correction](https://arxiv.org/abs/2612.23451) | 提出SRC-MF-NPE，一种两阶段随机残差校正方法，通过从耦合仿真中学习低到高保真度残差来生成合成高保真度训练数据，从而以更低成本实现摊销式多保真度神经后验估计。 |
| [^33] | [Attention: Demystifying the Foundations of Transformers for Statisticians and Data Scientists](https://arxiv.org/abs/2612.23450) | 本文用通俗的数学语言向统计学家和数据科学家讲解Transformer的核心基础，将其分解为输入嵌入、嵌入变换和输出生成三个映射，并系统回顾了注意力机制及各类Transformer架构。 |
| [^34] | [Aligning Human and Machine Skills for Continual Learning](https://arxiv.org/abs/2612.23431) | 提出梯度技能分解（GSD）框架，将人类定义的技能与语言模型参数空间中的方向对齐，从而在持续学习中识别并保留模型所使用的技能。 |
| [^35] | [Nonparametric estimation of the bivariate survival function under right censoring](https://arxiv.org/abs/2612.23427) | 该论文提出了一种右删失下二元生存函数的新型非参数估计方法，通过外部估计半直线条件生存函数并结合目标极大似然更新，解决了传统非参数极大似然估计量不相合的问题。 |
| [^36] | [A Unified Taxonomy and Systematic Analysis of Drift Detection Tools](https://arxiv.org/abs/2612.23108) | 本文提出了漂移检测方法的统一多维分类法，并系统分析了七个开源工具中的105个检测器，揭示了同名方法在实现细节上的差异可能导致漂移判定结果不一致。 |
| [^37] | [A lag-variance criterion for target network shaping: From linear critic-target dynamics to deep reinforcement learning](https://arxiv.org/abs/2612.23064) | 该论文提出了一种滞后-方差准则及滤波超前-滞后（FLL）目标网络更新方法，通过解析增益定律在跟踪滞后与扰动传递之间实现最优权衡，从而改进深度强化学习中目标网络的塑形。 |
| [^38] | [Completed Price Tapes Reduce Decision Complexity in AMM Execution](https://arxiv.org/abs/2612.23034) | 该论文证明，同时覆盖执行与恢复阶段的完备价格磁带相比仅使用实现成本具有严格的Fisher信息优势，从而减少在AMM交易中选择精确有界速率执行计划所需的校准复杂度。 |
| [^39] | [Pareto Frontier of LLM Test-Time Compute: Adaptive Rollouts and Voting Under Token Budgets](https://arxiv.org/abs/2612.23018) | 该论文发现在固定令牌预算下，测试时计算的最优策略不仅是自适应调整每个查询的采样次数，投票规则本身也应随查询自适应选择——常用投票规则可统一为玻尔兹曼加权投票族的特例，从而在成本与准确率的权衡中逼近帕累托前沿。 |
| [^40] | [Mean-Field Variational Training of Bayesian Convolutional Neural Networks](https://arxiv.org/abs/2612.19337) | 本文将基于平均场分析、只保留期望损失梯度主导阶贡献的Minimal-VI训练方案扩展到卷积神经网络，在单目深度估计任务中大幅降低了贝叶斯卷积神经网络变分训练的计算开销。 |
| [^41] | [PipeTempo: Stagewise Accumulation for Asynchronous Pipeline-Parallel Training](https://arxiv.org/abs/2612.17260) | PipeTempo根据每个流水线阶段的本地延迟设置不同的梯度累积间隔，使靠后阶段以更小的批次更频繁地更新参数，在将陈旧性限制为一次更新、每阶段最多保留两个权重版本的前提下，实现了比PipeDream-2BW更多的优化器更新次数，从而在相同token预算下提升模型质量。 |
| [^42] | [Finite-particle bias correction for entropy-regularised mean-field optimisation](https://arxiv.org/abs/2612.13331) | 本文显式刻画了熵正则化平均场优化中有限粒子近似的首阶系统性偏差，并据此构造出两种可实现的偏差修正方法，可证明地消除首阶偏差，从而更精确地逼近平均场极小值点。 |
| [^43] | [Hardness of Learning Juntas and Decision Trees from Subexponential LWE](https://arxiv.org/abs/2611.41514) | 该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。 |
| [^44] | [Introducing Feedback Delays to Non-Delayed Adversarial MDPs: Optimal $\sqrt S$ and $\sqrt K$ Dependencies in Tabular and Linear AMDPs](https://arxiv.org/abs/2611.17214) | 本文提出一种称为“引入反馈延迟”的通用技术，通过延迟使用过去策略的数据来估计不断变化的策略的Q函数，从而在表格型AMDP中实现了匹配下界的最优 $\sqrt S$ 依赖，并在线性AMDP中实现了最优的 $\sqrt K$ 遗憾依赖，解决了这两个长期悬而未决的差距问题。 |
| [^45] | [Embedding Geometry Shapes LLM Routing: Tracing Failure Modes and Improving Generalization](https://arxiv.org/abs/2610.19198) | 该论文揭示了语义嵌入的几何结构是LLM路由在未见任务上失效的根源，并提出用Qwen2.5-7B-Instruct深层最后token的隐藏状态替代语义嵌入作为表示，从而显著提升路由方法对未见任务的泛化能力。 |
| [^46] | [ArborEnum: Decision Tree Rashomon Sets over Continuous Features](https://arxiv.org/abs/2608.04310) | 该论文提出了首个利用连续特征有序结构来精确枚举决策树Rashomon集合的算法，并进一步提供了用于近似枚举的松弛方法和可逐步细化结果的随时算法。 |
| [^47] | [Pseudorandom Streams within Diffusion Models Act as Learnable Inputs That Affect Generation Quality](https://arxiv.org/abs/2608.02575) | 本文发现扩散模型中的伪随机流若包含可学习结构，会被模型利用以降低损失，从而显著影响生成质量，且这种效应主要源于扩散噪声角色的可预测性。 |
| [^48] | [The Label Defines the Timescale: Trait-State Limits of Temporal-Aggregate Learning](https://arxiv.org/abs/2608.01587) | 该论文提出了高斯特质-状态框架，精确推导了从短观测窗口预测长时程标签的最小预测误差，揭示出稳定特质使个体间差异始终可预测，而个体内部的时间变异至多只能以与标签时间跨度成反比的比例被解释。 |
| [^49] | [The Spectral Structure of Latent Treatment Effects](https://arxiv.org/abs/2607.10926) | 本文证明SPO矩序列可由单个可观测算子生成，两个处理组矩阵商之差相似于潜在处理效应的对角矩阵，从而通过谱分解直接读出异质性处理效应（特征值）与目标-代理特征（左特征向量），实现了未观测混杂下的处理效应识别。 |
| [^50] | [Multistage Defer Trees for Hybrid Interpretability: If at First You Can't Succeed, Tree Again](https://arxiv.org/abs/2606.30995) | 提出多阶段延迟树，通过一列稀疏决策树对大多数样本进行可解释预测，仅将少数困难样本延迟给后续树或黑盒模型，从而在匹配复杂树集成准确率的同时实现混合可解释性。 |
| [^51] | [When Surveys Become Conversations: Adaptive Matrix Validation for AI-Assisted Interviews](https://arxiv.org/abs/2606.24244) | 本文提出自适应矩阵验证（AMV）方法，通过让每位受访者额外回答少量随机的结构化验证问题来校准AI访谈编码中的误差及其子群体差异，从而对项目均值、子群体估计和回归系数给出更准确的调查估计。 |
| [^52] | [Dynamic Treatment on Networks](https://arxiv.org/abs/2605.06564) | 提出Q-Ising三阶段方法，将贝叶斯动态伊辛模型与离线强化学习相结合，在网络干扰下实现同时考虑干预对象与干预时机、并可量化不确定性和溢出效应的动态治疗分配策略。 |
| [^53] | [The Metagame of Interpretability and Meta-Attributions](https://arxiv.org/abs/2605.06295) | 提出“元博弈”框架，将特征的归因值视为特征间的合作博弈并计算其Shapley值，从而得到方向性元归因，使任意基于梯度或注意力的归因方法都能泛化到二阶交互效应，并证明了元归因之和恰好等于其所解释的一阶归因。 |
| [^54] | [Tight Convergence Rates for Online Distributed Linear Estimation with Adversarial Measurements](https://arxiv.org/abs/2604.06282) | 本文在类零空间性质条件下，为存在对抗性测量与异步激活的在线分布式线性估计建立了紧致的非渐近收敛速率，并给出了精确恢复失败时仍可恢复 $\mathbb{E}[X]$ 投影分量的宽松条件。 |
| [^55] | [How Well Do LLMs Predict Human Behavior? A Measure of their Pretrained Knowledge](https://arxiv.org/abs/2601.12343) | 该论文提出“等效样本量”这一新度量，通过固定训练样本量情形下的渐近推断理论，量化预训练大语言模型在预测人类行为时所蕴含的知识量，并将其应用于收入动态面板调查数据和经典实验经济学场景。 |
| [^56] | [Likelihood-guided Regularization in Attention Based Models](https://arxiv.org/abs/2511.13221) | 本文提出了一种用于视觉Transformer的似然引导变分伊辛正则化框架，利用贝叶斯稀疏化技术对权重施加结构化稀疏性并动态剪枝冗余参数，实现了任务自适应的正则化，同时提升模型的泛化能力、效率和可解释性。 |
| [^57] | [A fast neural model for Bayesian mixed-effects regression](https://arxiv.org/abs/2510.07473) | 该论文提出了metabeta——一个用于贝叶斯混合效应回归的神经网络模型，通过神经后验估计将计算转移至预训练阶段，以远低于MCMC的时间成本实现了稳定且可比的参数估计性能。 |
| [^58] | [Neural Measures for learning distributions of Random PDEs](https://arxiv.org/abs/2507.01687) | 该论文将生成式建模技术与物理信息神经网络（PINNs）相结合，提出了一种能够在保持预测精度的同时系统性控制和表示不确定性的方法，并在随机微分方程和随机偏微分方程上验证了其有效性。 |
| [^59] | [LocalKMeans: Convergence of Lloyd's Algorithm with Distributed Local Iterations](https://arxiv.org/abs/2505.18420) | 提出了LocalKMeans算法，在多台机器上并行运行带本地迭代的Lloyd算法（仅每L次本地步骤同步一次）以处理分布式高斯混合聚类，并证明本地步骤的代价是需要更高的信噪比。 |
| [^60] | [Randomised Splitting Methods and Stochastic Gradient Descent](https://arxiv.org/abs/2504.04274) | 本文建立了随机梯度下降与常微分方程随机分裂方法之间的联系，提出了一种新的“对称小批量分裂”策略，结合动量优化器可将随机梯度偏差从 O(h²) 降至 O(h⁴)，并利用李雅普诺夫技术给出了更强的收敛保证。 |
| [^61] | [A Bias-Correction Decentralized Stochastic Gradient Algorithm with Momentum Acceleration](https://arxiv.org/abs/2501.19082) | 本文提出了一种带动量加速的去中心化随机梯度算法EDM，通过校正数据异构性引起的偏差并结合动量技术，消除了数据异构性的影响并显著提升了收敛性能。 |
| [^62] | [Estimating and Incentivizing Imperfect-Knowledge Agents with Hidden Rewards.](http://arxiv.org/abs/2308.06717) | 本文研究了一个自私学习代理和学习委托人之间的重复对自选游戏，探索如何估计和激励具有隐藏奖励的不完全知识代理。 |

# 详细

[^1]: 部分观测下基于似然的逻辑随机点积图估计

    Likelihood-based estimation of logistic random dot product graphs under partial observation

    [https://arxiv.org/abs/2612.24911](https://arxiv.org/abs/2612.24911)

    本文针对逻辑链接随机点积图在部分观测下的潜在位置估计难题，提出了基于一阶线性化的中心化邻接谱嵌入并给出偏差—方差分解，进而开发了以cASE初始化的基于似然的改进估计方法。

    

    随机点积图中的潜在位置估计通常采用邻接谱嵌入方法，该方法利用了边概率矩阵的低秩结构。然而，在逻辑链接函数下，这种结构通常会丢失，而部分网络观测也给估计带来了额外的挑战。我们考虑了一个包含控制网络稀疏性的截距项以及捕捉网络结构的中心化潜在位置的逻辑随机点积图。我们提出了中心化邻接谱嵌入，这是一种基于逻辑链接函数一阶线性化的谱估计器，并在完全观测条件下推导出其oracle缩放版本的偏差—方差分解。我们证明，cASE在固定信号强度下存在不可消失的渐近误差，但在信号收缩的情形下具有一致性。受这一局限性的启发，我们开发了一种由cASE初始化的基于似然的改进估计方法。

    arXiv:2612.24911v1 Announce Type: cross  Abstract: Latent position estimation in random dot product graphs (RDPGs) is commonly performed using adjacency spectral embedding (ASE), which exploits the low-rank structure of the edge-probability matrix. However, this structure is generally lost under a logistic link, and partial network observation introduces additional challenges for estimation. We consider a logistic RDPG with an intercept controlling network sparsity and centered latent positions capturing network structure. We propose centered adjacency spectral embedding (cASE), a spectral estimator based on a first-order linearization of the logistic link, and derive a bias--variance decomposition for its oracle-scaled version under full observation. We show that cASE exhibits a non-vanishing asymptotic error under fixed signal strength, but is consistent under a shrinking-signal regime. Motivated by this limitation, we develop a likelihood-based refinement procedure initialized by cA
    
[^2]: 多元计数部分隶属模型中的潜在活性

    Latent Activity in Partial Membership Models for Multivariate Counts

    [https://arxiv.org/abs/2612.24889](https://arxiv.org/abs/2612.24889)

    该论文通过在缩放Dirichlet部分隶属模型中引入跨特征共享的潜在活性乘子，解决了多元计数数据中整体活性差异与特征隶属度差异相互混淆的问题，并提出了三种活性建模扩展方案以适应不同形式的计数变异。

    

    部分隶属模型通过潜在特征（profiles）的组合来描述观测数据。然而，对于多元计数数据，整体活性的差异可能被误认为是特征隶属度的差异，即使已经考虑了已知的暴露量。我们通过在一个缩放Dirichlet部分隶属模型中引入跨特征共享的潜在活性乘子，扩展了泊松部分隶属框架。该乘子允许期望计数的整体水平发生变化，同时保持其相对模式不变。论文提出了三种扩展：三状态（three-state）、共享Gamma（shared Gamma）以及参考加Gamma（reference-plus-Gamma）活性。其中最后一种方法能够将额外活性变异的普遍程度与其幅度区分开来，从而同时容纳集中式和广泛性的变异。对于每种扩展，我们推导了联合似然函数，并展示了在贝叶斯估计之后如何解释个体活性水平。在全部十个模拟场景中……（原文在此处截断）

    arXiv:2612.24889v1 Announce Type: cross  Abstract: Partial membership models describe observations through combinations of latent profiles. For multivariate count data, however, differences in overall activity may be mistaken for differences in profile membership, even after accounting for known exposure. We extend the Poisson partial membership framework by introducing a latent activity multiplier shared across features within a scaled Dirichlet partial membership model. The multiplier allows the overall level of expected counts to vary while preserving their relative pattern. Three extensions are proposed: three-state, shared Gamma, and reference-plus-Gamma activity. The latter distinguishes the prevalence of additional activity variation from its magnitude, accommodating both concentrated and widespread variation. For each extension, we derive the joint likelihood and show how individual activity levels can be interpreted following Bayesian estimation. Across all ten simulation scen
    
[^3]: 贝叶斯最优臂识别中样本复杂度的形态

    The Shape of Sample Complexity in Bayesian Best-Arm Identification

    [https://arxiv.org/abs/2612.24843](https://arxiv.org/abs/2612.24843)

    该论文刻画了贝叶斯固定置信度最优臂识别的样本复杂度，证明其由最优臂切换点附近的先验质量决定，并随密度指数 α 呈现三个相变阶段（α<2 时为 δ^(1-2/α)，α=2 时为 log²(1/δ)，α>2 时为 log(1/δ)）。

    

    本工作研究贝叶斯固定置信度最优臂识别问题：老虎机模型从一个已知先验中抽取，学习者希望以较少的样本找到其最优臂，同时保证在先验上平均的误差低于 δ。我们证明所需样本量取决于有多少先验质量集中在最优臂发生改变的边界附近。例如，假设该处的先验密度在两侧均为 Δ^(α-1) 的量级，其中 Δ 是前两个臂均值之间的差距（当 α=1 时，这涵盖了所有在该处连续且为正的密度）。那么，一个要求在每个实例上误差都不超过 δ 的学习者，在 α≤2 时平均需要无穷多的样本。然而，贝叶斯学习者可以在差距较小的稀有实例上进行猜测，其代价随 α 呈现三个阶段：α<2 时为 δ^(1-2/α) 量级，α=2 时为 log²(1/δ)，α>2 时为 log(1/δ)……

    arXiv:2612.24843v1 Announce Type: cross  Abstract: In this work we study Bayesian fixed-confidence best-arm identification. A bandit model is drawn from a known prior, and the learner wants to find its best arm with few samples, while keeping the error averaged over the prior below $\delta$. We show that the number of samples depends on how much prior mass lies close to where the best arm changes. For example, suppose that the prior density there is of order $\Delta^{\alpha-1}$ on both sides, where $\Delta$ is the gap between the means of the top two arms (for $\alpha=1$, this includes every density that is continuous and positive there). Then a learner whose error must be at most $\delta$ on every instance needs infinitely many samples on average when $\alpha\leq2$. However, a Bayesian learner can guess on the rare instances with a small gap, and its cost goes through three phases: it is of order $\delta^{1-2/\alpha}$ for $\alpha<2$, $\log^2(1/\delta)$ for $\alpha=2$, and $\log(1/\del
    
[^4]: 不平衡支撑规模下熵正则最优传输的半随机Sinkhorn算法

    A Semi-stochastic Sinkhorn Algorithm for Entropic Optimal Transport in the Imbalanced Support-size Regime

    [https://arxiv.org/abs/2612.24791](https://arxiv.org/abs/2612.24791)

    本文提出半随机Sinkhorn（SSS）算法，在不平衡支撑规模的熵正则最优传输问题中，将每次迭代成本降至O(min(m,n)·b)，同时保持与经典Sinkhorn算法相同的总体计算复杂度保证。

    

    在过去十年中，熵正则最优传输（EOT）已被证明是众多机器学习应用中的一种多功能工具。其成功的很大一部分归功于存在一种高效的EOT计算方法：Sinkhorn算法。尽管Sinkhorn仍然是求解离散EOT问题的标准算法，但在不平衡支撑规模的情况下——即源分布的支撑规模（m）与目标分布的支撑规模（n）高度不相等时——其每次迭代的成本可能过于高昂。本文提出并分析了一种Sinkhorn的随机变体，称为半随机Sinkhorn（SSS），其灵感来源于Karimi等人（2024）提出的Sinkhorn流框架。我们证明SSS实现了O(min(m,n)·b)的每次迭代成本（其中b为小批量大小），同时享有与Sinkhorn相同的总体计算复杂度保证。此外，我们表明局……

    arXiv:2612.24791v1 Announce Type: cross  Abstract: Over the past decade, entropic optimal transport (EOT) has proven to be a versatile tool in a wide range of machine learning applications. Much of its success can be attributed to the availability of an efficient method for EOT computation: the Sinkhorn algorithm. While Sinkhorn continues to serve as the canonical algorithm for solving discrete EOT problems, its per-iteration cost can be prohibitive in the imbalanced support-size regime, where the support sizes of the source ($m$) and target ($n$) marginals are highly unequal. In this paper, we propose and analyze a stochastic variant of Sinkhorn, termed semi-stochastic Sinkhorn (SSS), which is inspired by the Sinkhorn flow framework introduced in Karimi et al. (2024). We establish that SSS achieves $O(\min(m,n) \cdot b)$ per-iteration cost, $b$ being the minibatch size, while benefitting from the same total computational complexity guarantees as Sinkhorn. Moreover, we show that locall
    
[^5]: Hogwild Hartigan k均值聚类

    Hogwild Hartigan k-means Clustering

    [https://arxiv.org/abs/2612.24756](https://arxiv.org/abs/2612.24756)

    提出Hogwild Hartigan算法，将Hartigan的重新分配准则应用于小批量数据，既避免了全样本批量应用导致的失败问题，又利用小批量实现了GPU并行加速的k均值聚类。

    

    聚类是统计学和数据科学中的一项基础操作。最近的研究表明，在高维、高噪声的情况下，广泛使用的Lloyd算法很可能无法对其初始划分做出任何改进。Hartigan算法是一种不会出现相同问题的贪心替代方法，但与Lloyd算法不同，它必须逐个样本进行迭代。为了利用Lloyd式批量更新的并行性，我们研究了Hartigan的重新分配准则是否可以同时应用于多个样本。这种迭代方式并不继承Lloyd算法和Hartigan算法的单调性；从经验上看，将Hartigan的重新分配准则同时应用于所有样本容易导致多种类型的失败。我们提出了Hogwild Hartigan，它将Hartigan的重新分配准则应用于小批量数据。在我们的合成实验中，GPU并行化的Hogwild Hartigan达到了归一化互信息（摘要在此处被截断）

    arXiv:2612.24756v1 Announce Type: new  Abstract: Clustering is a fundamental operation in statistics and data science. It has recently been shown that in high-dimensional, high-noise regimes, Lloyd's widely used algorithm cannot improve on its initial partition with high probability. Hartigan's algorithm is a greedy alternative that does not suffer from the same pathology but, unlike Lloyd's algorithm, has to iterate sample-by-sample. To exploit the parallelism of Lloyd-style batch updates, we investigate whether Hartigan's reassignment criterion can be applied to multiple samples at once. Such iterations do not inherit the monotonicity of Lloyd's and Hartigan's algorithms; empirically, applying Hartigan's reassignment criterion to all samples at once is prone to several types of failures.   We propose Hogwild Hartigan, which applies Hartigan's reassignment criterion to mini-batches. In our synthetic experiments, a GPU-parallelized Hogwild Hartigan achieves normalized mutual informatio
    
[^6]: 合并强化学习专家：技能相加，漂移复合

    Merging RL Experts: Skills Add, Drifts Compound

    [https://arxiv.org/abs/2612.24751](https://arxiv.org/abs/2612.24751)

    合并强化学习专家权重时，各专家技能基本能够相加保留，但模型漂移会超加性地复合（达各专家漂移之和的1.21至1.97倍），而将少数高敏感且共享的参数坐标恢复为基础值可有效缓解该问题。

    

    合并独立训练的强化学习（RL）专家的模型权重，为联合多域训练提供了一种经济高效的替代方案，但其对最终模型的影响仍知之甚少。我们研究了模型合并的两个不同属性：一是合并后能在多大程度上保留各专家的专门能力，二是合并会在多大程度上改变基础模型在通用领域输入上的预测，我们将后者称为“漂移”。我们发现，直接叠加专家的更新在很大程度上保留了各专家的技能，但会产生超加性的漂移：合并后的模型表现出的与基础模型的KL散度达到各个专家单独与基础模型KL散度之和的1.21到1.97倍。我们进一步表明，这种漂移集中在少数参数坐标上，这些坐标在基础模型下高度敏感，并且在各专家之间基本共享。这一发现启发了一种简单的干预方法：将这些坐标恢复为其基础值，同时保留……

    arXiv:2612.24751v1 Announce Type: cross  Abstract: Merging the weights of independently trained reinforcement-learning (RL) experts offers a cost-effective alternative to joint multi-domain training, but its effects on the resulting model remain poorly understood. We investigate two distinct properties of a merge: how well it retains the specialized capabilities of each expert and how much it changes the predictions of the base model on general-domain inputs, which we call drift. We find that directly adding expert updates largely preserves their skills but produces superadditive drift: the merged model exhibits 1.21 to 1.97 times the sum of the individual experts' KL divergences from the base model. We further show that this drift is concentrated in a small set of parameter coordinates that are highly sensitive under the base model and largely shared across experts. This observation motivates a simple intervention: reverting these coordinates to their base values while retaining the r
    
[^7]: 面向可解释且高效的多变量共形预测的输出分区学习

    Learning Output Partitions for Interpretable and Efficient Multivariate Conformal Prediction

    [https://arxiv.org/abs/2612.24683](https://arxiv.org/abs/2612.24683)

    提出了因子化多变量共形预测（FMCP）这一模块化框架，通过学习输出坐标分区并将预测集构造为低维区域的笛卡尔积，在保证有限样本联合覆盖率的同时兼顾了预测区域的可解释性与体积效率。

    

    多变量共形预测面临着一个权衡：一方面是灵活且体积紧凑高效的预测区域，另一方面是可直接检视的几何形状简单的区域。我们提出了因子化多变量共形预测，这是一个模块化框架，它将预测集构造为低维区域的笛卡尔积。FMCP包含三个步骤：对输出坐标进行分区、为各组选择非一致性分数、以及联合校准各区域以实现有限样本下的联合覆盖率。我们研究了这些组件之间的相互作用，包括它们对组间平衡的影响，并展示了FMCP如何统一现有的多输出共形预测方法。我们特别关注输出分区这一框架中最主要的新型组件。在椭圆分布假设下，我们证明了体积最小化的成对输出分区能够最大化条件互信息之和……

    arXiv:2612.24683v1 Announce Type: cross  Abstract: Multivariate conformal prediction faces a trade-off between flexible, volume-efficient prediction regions and geometrically simple regions that can be inspected directly. We introduce Factorized Multivariate Conformal Prediction (FMCP), a modular framework constructing prediction sets as Cartesian products of lower-dimensional regions. FMCP involves three steps: partitioning output coordinates, choosing groupwise nonconformity scores, and jointly calibrating the regions to achieve finite-sample joint coverage. We study the interplay between these components, including their impact on groupwise balance, and show how FMCP unifies existing multi-output conformal prediction methods. Particular attention is devoted to the output-partition, the main novel component of our framework. Under an elliptical distributional assumption, we establish that the volume-minimizing pairwise output-partition maximizes the sum of conditional mutual informat
    
[^8]: 多元函数逼近神经网络

    Multivariate Functional Approximation Neural Networks

    [https://arxiv.org/abs/2612.24439](https://arxiv.org/abs/2612.24439)

    本文提出多元函数逼近神经网络（MFANN），将基于 B 样条的多元函数逼近与神经网络的随机小批量优化相结合，在保持模型稀疏性和有限支撑的同时，能够有效拟合复杂解析函数和真实科学数据。

    

    我们提出了多元函数逼近神经网络，这是一种将多元函数逼近（MFA）原理与神经网络文献中的迭代优化技术相结合的架构。MFA 是一种数据建模、压缩和可视化工具，它使用 B 样条函数的张量积来构建输入数据的连续且可微的表示。我们将 MFA 扩展到随机小批量优化场景中，定期更新基于样条的模型，而不是通过数值求解来获得表示。MFANN 在保持 MFA 稀疏性和有限支撑特性的同时，实现了神经网络所使用的随机小批量训练。我们的分析表明，MFANN 模型能够以有竞争力的方式拟合复杂的解析函数和真实世界的科学数据，同时展现出由底层样条所诱导的独特频谱偏差和局部性。我们进一步表明……

    arXiv:2612.24439v1 Announce Type: new  Abstract: We present the Multivariate Functional Approximation Neural Network (MFANN), an architecture that combines the principles of multivariate functional approximation (MFA) with iterative optimization techniques from the neural network literature. MFA is a data modeling, compression, and visualization tool that uses the tensor product of B-spline functions to build continuous and differentiable representations of input data. We extend MFA to a stochastic, mini-batch optimization setting, periodically updating spline-based models rather than numerically solving for the representation. MFANN maintains the sparsity and finite support of MFA while enabling the stochastic mini-batch training used for neural networks. Our analyses show that MFANN models can competitively fit complex analytical functions and real-world scientific data, while exhibiting a distinctive spectral bias and locality induced by the underlying splines. We further show that 
    
[^9]: 稀疏变分高斯过程中的谱逼近与方向逼近

    Spectral and Directional Approximation in Sparse Variational Gaussian Processes

    [https://arxiv.org/abs/2612.24419](https://arxiv.org/abs/2612.24419)

    该论文为稀疏变分高斯过程的后验近似误差给出了紧致刻画：最优反向KL散度由子空间遗漏的谱质量 $L$ 与后验均值的方向距离 $d^2$ 共同决定（严格介于 $L+d^2$ 与 $2L+d^2$ 之间），并证明若允许在观测数据后选取任意线性泛函作为诱导变量，只需在协方差预算之外额外一维标量即可充分近似后验均值。

    

    在数据已知之后，需要多少个诱导变量才能逼近高斯过程后验？在高斯噪声条件下，单个诱导子空间必须捕获一个谱并逼近一个向量。设 $L$ 为该子空间遗漏的谱质量，其中噪声缩放协方差的每个特征值 $\lambda$ 以 $\lambda-\log(1+\lambda)$ 加权；设 $d$ 为后验均值在后验精度范数下到该子空间的距离。我们证明，最优反向 Kullback–Leibler 散度的两倍介于 $L+d^2$ 与 $2L+d^2$ 之间，且两个常数都是紧的（不可改进的）。对于无噪声的诱导变量，$d$ 是在所有具有单位精确后验方差的线性查询中，预测均值所能达到的最大误差。如果诱导变量可以是观察数据之后再选取的任意线性泛函，那么在协方差预算之外仅用一维实标量总是足够的。而当使用点评估时，即使是张量秩为一的均值也可能需要……（摘要原文在此处被截断）

    arXiv:2612.24419v1 Announce Type: new  Abstract: How many inducing variables does it take to approximate a Gaussian process posterior once the data are known? Under Gaussian noise, a single inducing subspace must capture a spectrum and approximate a vector. Let $L$ be the spectral mass missed by this subspace when each eigenvalue $\lambda$ of the noise-scaled covariance is weighted by $\lambda-\log(1+\lambda)$. Let $d$ be the distance of the posterior mean to the subspace in the posterior precision norm. We show that twice the optimal reverse Kullback--Leibler divergence lies between $L+d^2$ and $2L+d^2$, with both constants sharp. For noiseless inducing variables, $d$ is the largest error in a predictive mean over all linear queries of unit exact posterior variance. If the inducing variables can be arbitrary linear functionals chosen after observing the data, one real scalar beyond the covariance budget always suffices. With point evaluations, even a mean of tensor rank one can requir
    
[^10]: 插值条件下零阶SGD的临界批大小与单样本规则

    Critical Batch Size and the Single-Sample Rule for Zeroth-Order SGD under Interpolation

    [https://arxiv.org/abs/2612.24408](https://arxiv.org/abs/2612.24408)

    该论文证明了插值条件下迷你批零阶SGD的收敛速率与一阶方法相当（仅相差维度因子d），并确定了一个临界批大小，低于该值时采用单样本规则即可最小化函数评估成本。

    

    现代过参数化模型会插值其训练数据，这一情形已被证明能加速一阶SGD。我们研究了插值条件下的迷你批零阶SGD（ZO-SGD），采用两点估计器为每个采样分量赋予其自身的随机方向，并以函数评估次数（NFE）来度量成本。在恒定步长下，ZO-SGD对光滑凸目标以 $\mathcal{O}(d/k)$ 的速率收敛，对强凸和Polyak-Lojasiewicz（PL）目标则线性收敛，其速率与一阶插值速率相差最多一个 $d$ 因子。对于强凸和PL目标，我们的NFE保证对批大小 $m$ 的依赖（在常数因子内）仅通过 $DL_{\mathrm{ES}} + (m-1)B$ 体现，其中 $D = \Theta(d)$，$L_{\mathrm{ES}}$ 是期望光滑性常数。当 $L_{\mathrm{ES}} \le nL$ 时（对凸分量成立），这给出了一个临界批大小 $m_{\mathrm{crit}} = DL_{\mathrm{ES}}/B$，低于该批大小时该保证……

    arXiv:2612.24408v1 Announce Type: cross  Abstract: Modern overparameterized models interpolate their training data, a regime known to accelerate first-order SGD. We study mini-batch zeroth-order SGD (ZO-SGD) under interpolation, with two-point estimators that give each sampled component its own random direction, and measure cost in function evaluations (NFE). With constant step sizes, ZO-SGD converges at an $\mathcal{O}(d/k)$ rate for smooth convex objectives and linearly for strongly convex and Polyak-Lojasiewicz (PL) objectives, matching first-order interpolation rates up to a factor $d$. For strongly convex and PL objectives, our NFE guarantees depend on the batch size $m$, up to a constant factor, only through $DL_{\mathrm{ES}} + (m-1)B$, where $D = \Theta(d)$ and $L_{\mathrm{ES}}$ is an expected-smoothness constant. When $L_{\mathrm{ES}} \le nL$, which holds for convex components, this yields a critical batch size $m_{\mathrm{crit}} = DL_{\mathrm{ES}}/B$, below which the guarantee
    
[^11]: 在何处学习流动：面向流匹配的自适应配点方法

    Where to Learn the Flow: Adaptive Collocation for Flow Matching

    [https://arxiv.org/abs/2612.24314](https://arxiv.org/abs/2612.24314)

    提出样本对条件化的自适应配点方法，让每个源-目标对从集中于自身路径困难区域（以路径方向的局部不一致度等信号衡量）的自有分布中抽取训练时刻，并借助重要性加权在保持流匹配原始目标不变的前提下提升学习效率。

    

    流匹配（FM）通过回归到连接源样本与目标样本的路径速度来训练神经速度场，其训练时刻通常从所有样本对共享的单一时间表中抽取。然而，路径并非在所有地方都同样难以学习：有些路径穿过众多路径以相互冲突的方向交叉的区域，而另一些路径则只穿过流动简单的区域。我们提出“样本对条件化的自适应配点”（pair-conditioned adaptive collocation），其中每个源-目标对 $(x_0,x_1)$ 从其自身的分布 $q_\phi(t\mid x_0,x_1)$ 中抽取训练时刻，该分布集中于其路径困难的区域，同时通过重要性加权保持原始 FM 目标及其目标速度场完全不变。我们的主要难度信号是路径方向之间的局部不一致性，通过围绕平均速度 $v^\star$ 的条件协方差 $\Sigma_U$ 来度量；其他信号还包括加速度、曲率、敏感度等。（注：原文摘要在此处截断）

    arXiv:2612.24314v1 Announce Type: cross  Abstract: Flow matching (FM) trains a neural velocity field by regression onto the velocities of paths joining source and target samples, at training times typically drawn from a single schedule shared by all pairs. Yet paths are not equally hard to learn everywhere: some pass through regions where many paths cross in conflicting directions, while others pass only through regions where flow is simple. We propose \emph{pair-conditioned adaptive collocation}, in which each source-target pair $(x_0,x_1)$ draws its training times from its own distribution $q_\phi(t\mid x_0,x_1)$, concentrated where its path is difficult, while importance weighting keeps the original FM objective, and the velocity field it targets, unchanged. Our main signal of difficulty is the local disagreement between path directions, measured by the conditional covariance $\Sigma_U$ around the mean velocity $v^\star$; other signals include acceleration, curvature, sensitivity, s
    
[^12]: 紧集上基于流匹配的分布学习的最优速率

    Optimal Rates for Distribution Learning with Flow Matching on Compact Domains

    [https://arxiv.org/abs/2612.24225](https://arxiv.org/abs/2612.24225)

    该论文针对紧集上具有非零下界且直到边界均 Hölder 光滑的目标密度，为基于深度 ReLU 网络的流匹配估计（包括估计速度场的精确流及其 Runge-Kutta 离散化）建立了最优 Wasserstein-2 收敛速率。

    

    我们研究针对定义在 $[0,1]^d$（$d\ge3$）上、采用线性高斯插值的流匹配方法，其目标密度具有非零下界，且直到边界处均具有 $s\ge1$ 阶 Hölder 光滑性。当 $t\uparrow1$ 时，总体速度场可能产生任意强的边界收缩，而其扩张仍保持一致有界。为适应这种边界行为，我们在二进制（dyadic）时间区间上使用独立的深度 ReLU 网络，并采用共同的单侧 Lipschitz 系数，其时间积分一致有界。我们对 $n$ 个独立观测进行 $m$ 轮遍历，每次访问时从 $[0,1]$ 中独立均匀地抽取一个时间点，并抽取一个标准高斯向量。对于经验流匹配风险的任意可测全局最小化器，我们为估计速度场的精确流及其在随机化时间网格上的显式 Runge-Kutta 离散化建立了 Wasserstein-$2$ 收敛速率。当 $N=nm$ 至多以多项式速度增长时……

    arXiv:2612.24225v1 Announce Type: cross  Abstract: We study flow matching with linear Gaussian interpolation for target densities on $[0,1]^d$, $d\ge3$, that are bounded away from zero and H\"older smooth of order $s\ge1$ up to the boundary. As $t\uparrow1$, the population velocity can induce arbitrarily strong boundary contraction while its expansion remains uniformly bounded. To accommodate this boundary behavior, we use separate deep ReLU networks on dyadic time intervals with a common one-sided Lipschitz coefficient whose time integral is uniformly bounded. We make $m$ passes over $n$ independent observations. At each visit, we independently draw a time uniformly from $[0,1]$ and a standard Gaussian vector. For any measurable global minimizer of the empirical flow matching risk, we establish Wasserstein-$2$ convergence rates for both the exact flow of the estimated velocity field and its explicit Runge-Kutta discretization on a randomized time grid. When $N=nm$ grows at most polyno
    
[^13]: 最优岭回归的最终逐样本单调性

    Eventual Samplewise Monotonicity of Optimal Ridge Regression

    [https://arxiv.org/abs/2612.24121](https://arxiv.org/abs/2612.24121)

    本文证明了在固定线性模型中，最优调参岭回归最终具有逐样本单调性，给出了样本量从 n 增加到 n+1 时风险的显式下降量 σ²d/n² + o(n⁻²)，并提供了一个保证严格下降的显式阈值 N。

    

    我们研究最优调参岭回归的逐样本单调性，即最优期望预测风险是否随训练样本量的增加而单调不增。对于各向同性高斯协变量，逐样本单调性在每个样本量处都成立；对于更一般的设计，当维度 d 与样本量 n 成比例增长时，已知极限最优风险关于纵横比 γ = lim d/n 是非降的。我们证明了在每个协方差为正定矩阵 Σ、回归向量为 β ≠ 0、噪声方差为 σ² > 0 的高斯协变量固定线性模型中，最终单调性成立。从 n 个观测增加到 n+1 个观测时，最优风险的下降量为 σ²d/n² + o(n⁻²)，并且我们给出了一个由模型参数表示的显式阈值 N，使得对于每个 n ≥ N，风险下降都是严格成立的。证明采用了一致的二阶风险展开，并确定了极限最优惩罚项。

    arXiv:2612.24121v1 Announce Type: cross  Abstract: We study samplewise monotonicity for optimally tuned ridge regression, i.e., whether the optimal expected prediction risk is nonincreasing in the training sample size. For isotropic Gaussian covariates, samplewise monotonicity holds at every sample size; for more general designs, the limiting optimal risk is known to be nondecreasing in the aspect ratio $\gamma = \lim d/n$ when the dimension $d$ and sample size $n$ grow proportionally. We prove eventual monotonicity in each fixed linear model with Gaussian covariates of positive definite covariance $\Sigma$, regression vector $\beta \neq 0$, and noise variance $\sigma^2 > 0$. The decrease in optimal risk from $n$ to $n+1$ observations is $\sigma^2 d/n^2 + o(n^{-2})$, and we give an explicit threshold $N$ in terms of the model parameters such that the decrease is strict for every $n \geq N$. The proof uses a uniform second-order risk expansion and identifies the limiting optimal penalty
    
[^14]: 正则化平均场优化问题：平坦几何中的条件梯度方法

    Regularized mean-field optimization problems: A conditional gradient approach in the flat geometry

    [https://arxiv.org/abs/2612.24108](https://arxiv.org/abs/2612.24108)

    本文提出了一种基于概率测度空间平坦几何的广义条件梯度算法，用于求解带熵、Fisher信息和Lp范数正则化的（可能非凸的）平均场优化问题，并在不同凸性假设下建立了从次线性到O(1/n)乃至线性的收敛速率。

    

    我们研究了概率测度空间上的正则化平均场优化问题，其能量泛函可以是非凸的，并考虑了三类正则化：熵正则化、Fisher信息正则化和Lp范数正则化。我们提出了一种基于测度空间平坦几何的广义条件梯度算法，该算法在保持正则化项的同时对能量泛函进行线性化。我们建立了解的存在性、一阶最优性结果，并给出了收敛速率。在一般非凸情形下，我们推导了最小可利用度的次线性收敛估计。在凸性条件下，我们得到了原始间隙的O(1/n)收敛速率，而在相对强凸性和相对光滑性条件下则可得到线性收敛速率。我们还识别出了满足这些假设的广泛能量泛函类别。最后，我们发展了若干扩展，包括多测度……

    arXiv:2612.24108v1 Announce Type: cross  Abstract: We study regularized mean-field optimization problems over the space of probability measures, with possibly non-convex energy functionals and three classes of regularization: entropy, Fisher information, and Lp-norm regularization. We propose a generalized conditional gradient algorithm based on the flat geometry of the space of measures, which linearizes the energy functional while preserving the regularization term. We establish existence of solutions and first-order optimality results and establish convergence rates. In the general non-convex setting, we derive sublinear convergence estimates for the minimum exploitability. Under convexity, we obtain an O(1/n) convergence rate for the primal gap, while relative strong convexity and relative smoothness yield linear convergence rates. We also identify broad classes of energy functionals satisfying these assumptions. Finally, we develop several extensions, including a multi-measure for
    
[^15]: 从标签平滑到标签松弛

    From Label Smoothing to Label Relaxation

    [https://arxiv.org/abs/2612.24085](https://arxiv.org/abs/2612.24085)

    论文提出“标签松弛”这一广义正则化技术，以由上概率分布表示的一组概率作为训练目标，实现对标签的真正松弛而非扭曲，从理论上改进了标签平滑方法。

    

    （深度）学习模型的正则化可以在模型、损失或数据层面实现。作为一种介于损失和数据之间的技术，标签平滑将确定性的类别标签转换为概率分布，例如通过将一定比例的概率质量均匀分布在所有类别上。然后以这些分布作为目标，使用交叉熵作为损失函数来训练预测模型。虽然该方法相比未平滑的交叉熵表现出性能提升，但我们认为从理论角度来看，使用平滑但仍然精确的概率分布作为目标是值得质疑的。作为替代方案，我们提出了一种称为标签松弛的广义技术，其中目标是由上概率分布表示的一组概率。这实现了对目标的真正松弛而非扭曲，从而降低了不一致性的风险。

    arXiv:2612.24085v1 Announce Type: new  Abstract: Regularization of (deep) learning models can be realized at the model, loss, or data level. As a technique somewhere in-between loss and data, label smoothing turns deterministic class labels into probability distributions, for example by uniformly distributing a certain part of the probability mass over all classes. A predictive model is then trained on these distributions as targets, using cross-entropy as loss function. While this method has shown improved performance compared to non-smoothed cross-entropy, we argue that the use of a smoothed though still precise probability distribution as a target can be questioned from a theoretical perspective. As an alternative, we propose a generalized technique called label relaxation, in which the target is a set of probabilities represented in terms of an upper probability distribution. This leads to a genuine relaxation of the target instead of a distortion, thereby reducing the risk of inco
    
[^16]: 在单个状态处求解折扣贝尔曼方程的代价

    The Cost of Solving a Discounted Bellman Equation at One State

    [https://arxiv.org/abs/2612.24076](https://arxiv.org/abs/2612.24076)

    该论文证明了从单一状态估计最优折扣回报所需的模拟器调用次数在极小极大意义下为 $\min\{d, H\}\log(H/\varepsilon)$ 量级，该下界即使在确定性动力学下也成立，并给出了在随机转移下仍能达到该上界的算法。

    

    从一个给定状态出发估计最优折扣回报需要多少次模拟器调用？我们研究在 $d$ 维单位立方体上具有两个动作的马尔可夫决策过程。奖励是已知的，取值于区间 $[0, 1]$ 内，并且关于最大范数是 1-Lipschitz 连续的。对于两个动作，后继状态分布之间的 Wasserstein 距离至多等于初始距离。设有效视界为 $H=1/(1-\gamma)$，其中折扣因子满足 $1/2 \le \gamma < 1$。对于较小的绝对误差 $\varepsilon$，设 $N$ 为极小极大意义下模拟器调用的期望次数。我们证明 $\log(1+N)$ 的量级为 $\min\{d, H\} \log(H/\varepsilon)$。该下界即使在确定性动力学下也成立，甚至当查询可以在立方体内任意点进行时依然成立。我们的算法即使在存在随机转移的情况下也能达到该上界。

    arXiv:2612.24076v1 Announce Type: cross  Abstract: How many simulator calls are required to estimate the optimal discounted return starting from a given state? We examine a Markov decision process with two actions on the $d$-dimensional unit cube. The rewards are known, lie within the interval $[0, 1]$, and are 1-Lipschitz continuous with respect to the maximum norm. For both actions, the Wasserstein distance between the distributions of the successor states is at most equal to the initial distance. Let $H=1/(1-\gamma)$ be the effective horizon, given a discount factor $1/2 \le \gamma < 1$. For a small absolute error $\varepsilon$, let $N$ be the expected number of simulator calls in the minimax sense. We prove that $\log(1+N)$ is of the order $\min\{d, H\} \log(H/\varepsilon)$. This lower bound holds even for deterministic dynamics, and even when queries can be made at arbitrary points within the cube. Our algorithm achieves the upper bound even in the presence of stochastic transitio
    
[^17]: 自助法局部化保形预测：解耦响应噪声与样本诱导的不确定性

    Bootstrap Localized Conformal Prediction: Decoupling Response Noise from Sample-Induced Uncertainty

    [https://arxiv.org/abs/2612.23997](https://arxiv.org/abs/2612.23997)

    该论文提出自助法局部化保形预测（BLCP），并通过理论和实验证明准确估计训练离散度并非关键瓶颈——用重复训练标准差替换MAD几乎不改变尾部覆盖率，而放宽宽度限制或改变区间选择目标才能带来实质性改进。

    

    arXiv:2612.23997v1 公告类型：cross 摘要：准确估计训练变异性是否足以在保形回归中实现局部宽度分配？我们使用自助法局部化保形预测（BLCP）来研究这一问题，该方法将一个全局偏移量与经过校准的自助法预测中位数绝对偏差（MAD）的倍数相结合。我们将问题分离为三个层面：训练离散度的估计、通过该来源的变换来表示宽度，以及区间选择目标。我们在条件正态近似下确定了MAD目标，推导出固定尺度映射所能实现的局部覆盖率的充要条件，并刻画了偏移量引起的覆盖率重新分配。在核心实验中，将MAD替换为独立的重复训练标准差（SD）参考几乎不会改变尾部覆盖率；而放宽宽度限制或改变选择目标则能带来大得多的改进。神经、多变量和有限自助……（摘要截断）

    arXiv:2612.23997v1 Announce Type: cross  Abstract: Does accurately estimating training variation suffice to allocate local width in conformal regression? We study this question using Bootstrap Localized Conformal Prediction (BLCP), which combines a global offset with a calibrated multiple of bootstrap prediction median absolute deviation (MAD). We separate three layers: estimation of training dispersion, representation of widths through transformations of that source, and the interval-selection objective. We identify the MAD target under a conditional normal approximation, derive a necessary-and-sufficient criterion for local coverage attainable from a fixed scale map, and characterize offset-induced coverage redistribution. In the focal experiment, replacing MAD with an independent repeated-training standard deviation (SD) reference barely changes tail coverage; relaxing width restrictions or changing selection yields much larger improvements. Neural, multivariate and finite-bootstrap
    
[^18]: 通过随机分配与诚实加权构建加权置信集

    Weighted confidence set via randomized allocation and honest weighting

    [https://arxiv.org/abs/2612.23955](https://arxiv.org/abs/2612.23955)

    提出RAhW框架，利用诚实的数据驱动权重与辅助随机化，在候选集统计相关的情况下仍能保证至少名义水平的覆盖率，并将聚合置信集的期望规模控制在最小候选集加上一个对数惩罚之内。

    

    当候选置信集在统计上相互依赖时，合并多个置信集十分困难。现有方法往往只能保证低于名义水平的覆盖率下界、事先固定权重，或仅选择单一候选集。我们提出了随机分配与诚实加权和聚合置信集的期望规模至多超过最小候选集一个对数惩罚加上两倍的规模估计误差，且权重对这类误差是稳定的。对所有候选……（原文在此截断）

    arXiv:2612.23955v1 Announce Type: cross  Abstract: Combining several confidence sets is difficult when the candidate sets are statistically dependent. Existing methods often guarantee only a lower coverage level below the nominal one, fix the weights in advance, or select a single candidate. We introduce randomized allocation and honest weighting (RAhW), a framework that adopts honest data-dependent weights and has coverage at least the nominal level. It uses auxiliary randomization to include each point with probability equal to its vote, the accumulative weight of the candidate sets containing it. We study what randomizing the inclusion of points makes possible, how the inclusion decisions should be coupled, and what the optimal coupling costs. With honest Gibbs weights, the expected size of the RAhW-aggregated set exceeds that of the smallest candidate by at most a logarithmic penalty plus twice the size-estimation error, and the weights are stable to such errors. Thresholding all v
    
[^19]: 从大语言模型模拟到定向营销决策：跨组校准

    From LLM Simulations to Targeting Decisions:Cross-Group Calibration

    [https://arxiv.org/abs/2612.23922](https://arxiv.org/abs/2612.23922)

    该论文提出跨组校准（CGC）方法，通过汇集观测结果与LLM预测之间的差异来修正各客户群体的处理效应估计，从而在每组实验数据稀缺的情况下显著提升定向营销决策的总收益，理论上证明了其优于传统组内校准，并在Expedia搜索数据的实证评估中捕获了约11%的最优收益。

    

    在每个客户群体的实验观测数据很少的情况下，企业可能会忽视有利可图的定向营销机会。我们提出了跨组校准，该方法汇集观测结果与大语言模型（LLM）预测之间的差异，用以修正特定群体的处理效应估计。在线性校准条件下，我们证明了随着群体数量的增长，CGC在总定向收益上以趋近于1的概率优于组内校准。当具有相同可观测特征的群体需要足够相似的修正，且每个群体拥有足够多的配对LLM预测时，该结果在每组固定样本量的条件下依然成立。我们还推导出了固定群体数量下预期收益增益的下界。我们使用两个大语言模型，在18个群体中各采用30条已标注的Expedia搜索数据对CGC进行了评估。无论使用哪个模型，线性CGC都能捕获基于完整公开样本所估计的最优收益的约11%……

    arXiv:2612.23922v1 Announce Type: cross  Abstract: With few experimental observations per customer group, firms may overlook profitable targeting opportunities. We develop Cross-Group Calibration (CGC), which pools differences between observed outcomes and large language model (LLM) predictions to correct group-specific treatment effect estimates. Under linear calibration, we show that CGC outperforms within-group calibration in total targeting reward with probability approaching one as the number of groups grows. This result holds at a fixed sample size per group when groups with the same observed characteristics need sufficiently similar corrections and each group has enough paired LLM predictions. We also derive a lower bound on the expected reward gain for a fixed number of groups. We evaluate CGC with two LLMs using 30 labeled Expedia searches in each of 18 groups. With either model, linear CGC captures about 11% of the optimal reward estimated from the full public sample. Within-
    
[^20]: 面向机器遗忘的多步数据伪造与顺序审计

    Multi-Step Data Forging and Sequential Auditing for Machine Unlearning

    [https://arxiv.org/abs/2612.23851](https://arxiv.org/abs/2612.23851)

    本文研究机器遗忘中的 $k$ 步数据伪造攻击——替换样本先偏离原始参数轨迹制造“已遗忘”假象再返回原轨迹——并借助二阶变分矩阵 $\mathbf{M}_k$ 界定可伪造数据序列集合的体积，从而为遗忘真实性的顺序审计提供理论基础。

    

    机器遗忘旨在从已训练好的模型中移除指定训练数据的影响。由于重新训练可能代价高昂且会改变模型，服务提供者可能受到不正当的激励，在保留原始模型的同时出示虚假的遗忘证据。数据伪造使得这种欺骗成为可能：其做法是在所报告的训练轨迹中，用其他能产生几乎相同模型的样本替换指定数据。我们研究了 $k$ 步伪造，其中替换样本生成 $k$ 次随机梯度下降更新，这些更新可以偏离原始参数轨迹，制造出数据点已被移除的假象，然后再返回到原始轨迹。我们利用与“从数据序列到 $k$ 次更新后所得参数”这一映射相关联的二阶变分矩阵 $\mathbf{M}_k$，对能够实现这种返回的数据序列集合的体积进行了界定。在平滑性假设和均匀（摘要在此处被截断）

    arXiv:2612.23851v1 Announce Type: cross  Abstract: Machine unlearning seeks to remove the influence of designated training data from an already trained model. Since retraining can be costly and may change the model, a provider may be perversely incentivized to retain the original model while presenting false evidence of unlearning. Data forging enables such deception by replacing the designated data in a reported training trajectory with other samples that produce nearly the same model. We study $k$-step forging, where replacement samples generate $k$ stochastic gradient descent updates that may depart from the original parameter trajectory, creating the appearance of removing the data point, before returning to the original trajectory.   We bound the volume of the set of data sequences that achieve this return using a second variation matrix $\mathbf{M}_k$ associated with the map from data sequences to the parameter obtained after $k$ updates. Under smoothness assumptions and a unifor
    
[^21]: 基于合成数据的半参数回归：分布精度何时足够？

    Semiparametric Regression with Synthetic Data: When Does Distributional Accuracy Suffice?

    [https://arxiv.org/abs/2612.23804](https://arxiv.org/abs/2612.23804)

    本文揭示了在半参数回归中，合成数据的分布即使在与真实分布常用度量下任意接近时，下游估计仍可能不一致，并给出了避免该失败所需的额外结构条件以及分布误差与下游估计误差之间的精确速率关系。

    

    生成式模型正被越来越多地用于生成与真实数据高度相似的合成数据，这为数据共享和科学分析拓展了机会。其中一个突出的应用是数字孪生：即个人或数据集的合成版本，旨在保留原始数据的重要特征，同时降低数据获取的门槛。尽管在理解生成式模型对底层数据分布的逼近程度方面已有理论进展，但这种分布精度是否能延续到下游统计分析中仍不清楚。我们在一个常见的半参数设定中研究这一问题。我们证明，学习到的分布可以在常用度量下任意接近真实分布，而下游估计量却仍然是不一致的。我们指出了避免这种失败所需的额外结构，并推导出了将分布误差与下游估计误差联系起来的精确速率。我们提供了

    arXiv:2612.23804v1 Announce Type: cross  Abstract: Generative models are increasingly used to produce synthetic data that closely resemble real data, expanding opportunities for data sharing and scientific analysis. One prominent application is digital twins: synthetic versions of individuals or datasets designed to preserve important features of the original data while reducing barriers to access. Despite theoretical advances in understanding how well generative models approximate the underlying data distribution, it remains unclear whether this accuracy carries over to downstream statistical analyses. We study this question in a common semiparametric setting. We show that a learned distribution can become arbitrarily close to the true distribution under commonly used metrics while the downstream estimate remains inconsistent. We identify the additional structure needed to avoid this failure and derive sharp rates linking distributional error to downstream estimation error. We provide
    
[^22]: 极限下的非均匀语言识别

    Non-Uniform Language Identification in the Limit

    [https://arxiv.org/abs/2612.23785](https://arxiv.org/abs/2612.23785)

    本文通过 Angluin 极限识别条件的一个变体，刻画了哪些可数语言集合允许非均匀极限识别（即所需正例数量与呈现顺序无关但可依赖于目标），并进一步刻画了更强的均匀识别要求及多种放宽输出的变体能否克服非均匀识别的障碍。

    

    我们研究极限意义下的语言识别问题，并探讨在何种情况下识别所需的示例数量可以独立于其呈现顺序而有界。学习者必须在极限意义下识别每个目标语言，并且只要观察到与目标相关的特定数量的不同正例，就必须给出正确结果。在学习理论中，允许该界限依赖于目标的做法被称为非均匀保证。我们通过 Angluin 极限识别条件的一个变体，刻画了哪些可数语言集合允许非均匀识别，并类似地刻画了更强的均匀识别要求，即每个目标所需的示例数量相同。我们将这些刻画扩展到经典与近期工作中研究的若干变体，探究它们能否克服非均匀识别所面临的障碍。其中两种变体放宽了何为有效输出的标准：(1) 接受一种语言，该语言 d……

    arXiv:2612.23785v1 Announce Type: cross  Abstract: We study language identification in the limit and ask when the number of examples needed for identification can be bounded independently of their order of presentation. The learner must identify every target in the limit and be correct whenever it has observed a target-dependent number of distinct positive examples. In learning theory, allowing the bound to depend on the target is known as a non-uniform guarantee. We characterize which countable collections admit non-uniform identification through a variant of Angluin's condition for identification in the limit, and similarly characterize the stronger requirement of uniform identification, where the number of examples is the same for each target. We extend these characterizations to variants studied in classical and recent work, asking whether they can overcome the obstacles to non-uniform identification. Two variants relax what counts as a valid output: (1) accepting a language that d
    
[^23]: 依赖数据下非凸在线SGD的末次迭代收敛性

    Last-iterate convergence of non-convex online SGD with dependent data

    [https://arxiv.org/abs/2612.23764](https://arxiv.org/abs/2612.23764)

    该论文针对数据服从φ-混合相关过程的非凸优化问题，建立了在线SGD的末次迭代收敛理论，揭示了采样策略、混合速率与优化动态如何共同决定收敛性，并分析了子采样和小批量采样缓解数据依赖影响的有效性。

    

    随机梯度下降（SGD）通常是在数据样本独立同分布的假设下进行分析的。然而在实践中，随时间收集的样本往往是相关的，这会使随机梯度产生偏差并减慢训练过程。我们研究了当数据服从时间相关的φ-混合过程时，非凸优化问题的在线SGD。我们的分析解释了采样策略、数据相关性衰减的速率以及优化动态如何共同决定末次迭代收敛性。特别地，我们研究了子采样和小批量采样方法如何缓解数据依赖的影响，以及它们的有效性如何依赖于混合速率。

    arXiv:2612.23764v1 Announce Type: new  Abstract: Stochastic gradient descent (SGD) is usually analyzed under the assumption that data samples are independent and identically distributed. In practice, however, samples collected over time are often correlated, which can bias stochastic gradients and slow down the training process. We study online SGD for non-convex optimization problems when the data follow a temporally dependent $\phi$-mixing process. Our analysis explains how the sampling strategy, the rate at which data correlations decay, and the optimization dynamics together determine last-iterate convergence. In particular, we investigate how subsampling and mini-batch sampling methods mitigate the effects of data dependence and how their effectiveness depends on the mixing rate.
    
[^24]: 基于分层Koopman表示的非自治动力学辨识：睡眠状态转换过程中的动力学重组

    Identifying non-autonomous dynamics via hierarchical Koopman representations: Dynamical reorganization during sleep-state transitions

    [https://arxiv.org/abs/2612.23696](https://arxiv.org/abs/2612.23696)

    该论文提出KIND方法，将Koopman理论与分层表示学习结合，通过在状态、Koopman和潜空间中先线性化再自治化动力学，从有限稀疏观测中辨识非自治动力学并重建连续轨迹，成功应用于睡眠状态转换过程中的动力学重组分析。

    

    生物物理系统常常在未知的时变影响下演化。从有限的稀疏采样观测中学习这类非自治动力学尤其具有挑战性，因为这不仅需要重建非线性状态动力学，还需要解析动力学本身如何随时间变化。为应对这一挑战，我们将Koopman理论（将非线性动力学表示为函数空间中的线性演化）与分层表示学习相结合。所提出的方法——非自治动力学的Koopman辨识——在状态空间、Koopman空间和潜空间中先对动力学进行线性化，再将其自治化。这种分层结构产生了非自治动力学的可解释低维表示，并能从单个初始条件重建连续轨迹。这种连续重建即使在超出训练窗口的时间范围内也能有效工作，因为KIND学习了底层的（控制规律……摘要原文在此处截断）

    arXiv:2612.23696v1 Announce Type: cross  Abstract: Biophysical systems often evolve under unknown time-varying influences. Learning such non-autonomous dynamics from limited and sparsely sampled observations is particularly challenging, as it requires not only reconstructing nonlinear state dynamics but also resolving how the dynamics themselves change over time. To address this challenge, we combine Koopman theory, which represents nonlinear dynamics as linear evolution in a function space, with hierarchical representation learning. The proposed method, Koopman Identification of Non-autonomous Dynamics (KIND), linearizes and then autonomizes the dynamics across state, Koopman, and latent spaces. This hierarchy yields interpretable low-dimensional representations of non-autonomous dynamics and reconstructs continuous trajectories from a single initial condition. This continuous reconstruction works even over time horizons beyond the training window, as KIND learns the underlying govern
    
[^25]: StrWAEs：通往不变表示之路

    StrWAEs to Invariant Representations

    [https://arxiv.org/abs/2612.23671](https://arxiv.org/abs/2612.23671)

    本文提出StrWAEs，证明Wasserstein自编码器能够以有原则的方式自然融入条件独立性等结构约束，从而学习对干扰信息不变的潜在表示。

    

    自编码器已成为高维生成建模与表示学习中不可或缺的工具。为了捕捉潜在变量对干扰信息的不变性，以往的做法主要在变分自编码器（VAE）的框架下，通过在损失函数中添加临时性的惩罚项来施加条件独立性等结构约束，且往往基于启发式方法。本文证明，Wasserstein自编码器（WAEs）在接纳此类结构约束方面具有高度灵活性。为此目的而提出的知名VAE扩展均可在WAE框架内得到优雅的处理。特别地，给定生成模型（解码器）的条件独立结构，相应的编码器结构与惩罚项可以从定义WAE的函数约束中推导得出。WAEs的这类结构性用法被称为StrWAEs（“stairways”），为自编码器的惩罚机制开辟了一条有原则的途径。

    arXiv:2612.23671v1 Announce Type: cross  Abstract: Autoencoders have become an indispensable tool for generative modeling and representation learning in high dimensions. Imposing structural constraints such as conditional independence in order to capture invariance of latent variables to nuisance information has been attempted through adding ad hoc penalties to the loss function mostly in the variational autoencoder (VAE) context, often based on heuristics. This paper demonstrates that Wasserstein autoencoders (WAEs) are highly flexible in embracing such structural constraints. Well-known extensions of VAEs for this purpose are gracefully handled within the framework of WAEs. In particular, given a conditional independence structure of the generative model (decoder), corresponding encoder structure and penalties are derived from the functional constraints that define the WAE. These structural uses of WAEs, termed StrWAEs ("stairways"), open up a principled way of penalizing autoencoder
    
[^26]: ConformalEDA：物理设计流程中具有覆盖保证的机器学习预测器与风险受控的决策

    ConformalEDA: Coverage-Guaranteed ML Predictors and Risk-Controlled Decisions in the Physical Design Flow

    [https://arxiv.org/abs/2612.23665](https://arxiv.org/abs/2612.23665)

    该论文提出ConformalEDA，针对物理设计数据违反可交换性假设的三大问题——样本完全重复聚类、设计系列稀少、标签实为分布——给出了具有覆盖保证的机器学习预测器和风险受控决策方法，使共形预测能可靠地应用于物理设计流程。

    

    学习型物理设计预测器通常以准确率来评估，但流程实际是通过需要预算错误率的决策来使用它们的。共形预测与风险控制能够在有限样本中为这类错误率提供上界，但前提是可交换单元的存在，而在物理设计数据中，可交换单元既不是样本也不是工具运行。样本会形成完全重复的聚类：在CircuitNet-N14上，对一个高容量回归器进行样本级校准，对新布局的覆盖率仅为0.505而非0.90，已接近数据泄漏下界（0.480）。设计系列数量稀少：针对K个训练中未见过的可交换设计系列，系列最大值规则对认证一个新系列最多只能提供K/(K+1)的置信度；在留出设计上，只有设计内重新校准才能恢复已训练预测器的区间覆盖率。标签本身是一个分布：在十四个OpenROAD设计的±0.5%时钟周期扰动下，最差负裕量的标准差是时钟周期标准差的1.1至9.2倍。我们定义（τ……

    arXiv:2612.23665v1 Announce Type: cross  Abstract: Learned physical-design predictors are scored by accuracy, but flows act on them through decisions with error rates to budget. Conformal prediction and risk control bound such rates in finite samples, but only over exchangeable units, which in physical-design data are neither samples nor tool runs. Samples form exact-duplicate clusters: on CircuitNet-N14, sample-level calibration of a high-capacity regressor covers new placements at 0.505 instead of 0.90, near the leakage lower bound (0.480). Design families are few: a family-max rule over K exchangeable families unseen in training certifies a new family with confidence at most K/(K+1), and on held-out designs only in-design recalibration restored the interval coverage of trained predictors. A label is a distribution: under +/-0.5% clock-period perturbations of fourteen OpenROAD designs, the standard deviation of worst negative slack is 1.1-9.2 times that of the period. We define (tau,
    
[^27]: 分布随机对象的非参数图模型

    Nonparametric Graphical Models for Distributional Random Objects

    [https://arxiv.org/abs/2612.23604](https://arxiv.org/abs/2612.23604)

    本文提出分布加性半图模型，将图模型中的节点建模为函数空间上的随机概率分布而非仅仅均值轨迹，借助两层核构造与均值加性精度算子（MAPO）实现了分布层面条件依赖的非参数图建模，尤其适用于静息态fMRI脑网络分析。

    

    我们提出了分布加性半图模型，这是一个针对函数空间上随机分布进行图建模的非参数框架，其研究动机来自静息态功能磁共振成像。在该应用场景中，现有的函数图模型通常仅用每个感兴趣区域的平均信号轨迹来概括该节点，从而丢弃了区域内部的变异性以及均值之外的分布特征。我们的方法则将每个节点视为函数空间上的随机概率测度，并采用两层核构造：第一层通过核均值嵌入在再生核希尔伯特空间中表示每个分布；第二层则利用嵌入分布的非线性特征来建模加性条件依赖关系。我们引入了均值加性精度算子（MAPO），并在适当条件下建立了其……（原文摘要在此处截断）

    arXiv:2612.23604v1 Announce Type: cross  Abstract: We propose the distributional additive semigraphoid model (DASG), a nonparametric framework for graphical modeling of random distributions on function spaces, motivated by resting-state functional magnetic resonance imaging (rsfMRI). In this setting, existing functional graphical models often summarize each region of interest by its mean signal trajectory, thereby discarding within-region variability and distributional features beyond the mean. Our approach instead treats each node as a random probability measure on a function space and employs a two-layer kernel construction. The first layer represents each distribution through its kernel mean embedding in a reproducing kernel Hilbert space, while the second layer enables the modeling of additive conditional dependence through nonlinear features of the embedded distributions. We introduce the mean additive precision operator (MAPO) and establish that, under suitable conditions, its va
    
[^28]: 尖峰矩阵模型中朗之万算法的非渐近动力学平均场理论

    Non-asymptotic dynamical mean field theory of Langevin algorithms in the spiked matrix model

    [https://arxiv.org/abs/2612.23526](https://arxiv.org/abs/2612.23526)

    该论文提出了基于谱表示的非渐近动力学平均场理论，克服了经典DMFT无法描述随机初始化下信号恢复的缺陷，并证明了在临界逆温度之上朗之万算法能以高概率在O(log N)次迭代内实现弱恢复。

    

    我们研究了带有软球形约束的离散时间朗之万动力学在秩一尖峰Wigner模型中的表现，初始状态为随机初始化。经典的动力学平均场理论（DMFT）在每一固定时刻取大N极限，无法捕捉这种随机初始化下的信号恢复过程，因为量级为N^{-1/2}的初始重叠在极限中消失，且极限重叠在每个有限时刻都保持为零。为克服这一局限，我们基于动力学的谱表示发展了一种非渐近的DMFT理论。对于每个固定的信号强度λ>1和足够小的步长γ，我们确定了一个临界逆温度β_c(γ,λ)，当温度高于该临界值时，动力学能以高概率在O(log N)次迭代内实现弱恢复。此外，与尖峰的绝对相关性以指数速度逼近√((1-λ⁻²)(1-β_c(γ,λ)/β))。

    arXiv:2612.23526v1 Announce Type: cross  Abstract: We study discrete-time Langevin dynamics with a soft spherical constraint in the rank-one spiked Wigner model, starting from a random initialization. Classical dynamical mean field theory (DMFT), which takes the large-$N$ limit at each fixed time, fails to capture signal recovery from such an initialization, as the initial overlap of order $N^{-1/2}$ vanishes in the limit, and the limiting overlap remains zero at every finite time. To overcome this limitation, we develop a non-asymptotic theory of DMFT based on a spectral representation of the dynamics. For every fixed signal strength $\lambda>1$ and sufficiently small step size $\gamma$, we identify a critical inverse temperature $\beta_c(\gamma,\lambda)$ above which the dynamics achieve weak recovery within $O(\log N)$ iterations with high probability. Moreover, the absolute correlation with the spike approaches $\sqrt{(1-\lambda^{-2})(1-\beta_c(\gamma,\lambda)/\beta)}$ at an exponen
    
[^29]: 何时在Sobol'敏感性分析中使用代理模型与自适应采样

    When to use emulation and adaptive sampling for Sobol' sensitivity analysis

    [https://arxiv.org/abs/2612.23482](https://arxiv.org/abs/2612.23482)

    本文通过比较计算成本与准确性，为Sobol'敏感性分析中如何选择代理模型及是否采用自适应采样提供了实用的决策指导方针。

    

    涉及多个不确定输入参数的模型常常为决策提供依据。理解特定参数不确定性的相对重要性有助于改进这些模型。Sobol'敏感性分析是一种流行的参数重要性排序工具，但对于运行缓慢的模型，尤其是当模型参数数量增加时，其计算需求可能高得令人望而却步。代理模型和自适应采样可以减轻这一计算负担。代理模型通过基于较少次数的模型模拟训练出的快速机器学习模型（代理器）来替代原始计算机模型，而自适应采样则可以减少训练所需的模拟次数。为Sobol'敏感性分析选择方法时，需要决定使用哪种（如果使用的话）代理器，以及是否进行自适应采样。本文制定了相关指导方针来为这些决策提供依据。我们的指导方针比较了几种流行的基于代理模型方法的计算成本和准确性……

    arXiv:2612.23482v1 Announce Type: cross  Abstract: Models involving multiple uncertain input parameters often inform decisions. Understanding the relative importance of the uncertainty surrounding specific parameters can help to improve these models. Sobol' sensitivity analysis, a popular tool for parameter ranking, can impose prohibitive computational demands for slow models, especially as the number of model parameters increases. Emulation and adaptive sampling can reduce the computational burden. Emulation replaces the computer model with a fast machine-learning model (emulator) trained on a smaller number of model simulations. Adaptive sampling can reduce the number of simulations needed for training. Selecting an approach for Sobol' sensitivity analysis requires deciding which (if any) emulator to use and whether to sample adaptively. Here we develop guidelines to inform these decisions. Our guidelines compare the computational cost and accuracy of several popular emulation-based 
    
[^30]: 反驳递归教学维度（RTD）、非冲突教学维度（NCTD）与稳定样本压缩猜想

    Refuting the RTD, NCTD, and Stable Sample Compression Conjectures

    [https://arxiv.org/abs/2612.23478](https://arxiv.org/abs/2612.23478)

    本文构造了一个VC维为 $d$ 的概念类，其递归教学维度和非冲突教学维度均达到 $\Omega(d^2)$，从而反驳了这些教学维度被VC维线性界定的长期猜想，并证明稳定样本压缩必须保留 $\Omega(d^2)$ 个样本。

    

    对于每个足够大的整数 $d$，我们构造了一个VC维为 $d$ 的有限二元概念类 $\mathcal{H}$，其递归教学维度和非冲突教学维度均为 $\Omega(d^2)$；实际上，$\mathcal{H}$ 中每个概念的教学维度都是 $\Omega(d^2)$。此外，$\mathcal{H}$ 的任何稳定样本压缩方案（即使是非法的）都必须保留 $\Omega(d^2)$ 个样本，而 $\mathcal{H}$ 却存在总大小为 $O(d)$ 的合法标记样本压缩方案和大小为 $O(d)$ 的非法无标记样本压缩方案。这些结果反驳了Simon和Zilles（2015）提出并由Compton等人（2025）重新审视的猜想，以及Kirkpatrick等人（2019）和Simon（2023）提出的猜想，即递归教学维度和非冲突教学维度分别被VC维线性界定。特别地，结果表明Hu等人（2017）和Kirkpatrick等人给出的二次上界是紧的。

    arXiv:2612.23478v1 Announce Type: cross  Abstract: For every sufficiently large integer $d$, we construct a finite binary concept class $\mathcal{H}$ of VC dimension $d$ whose recursive teaching dimension and non-clashing teaching dimension are both $\Omega(d^2)$; in fact, every concept in $\mathcal{H}$ has teaching dimension $\Omega(d^2)$. Moreover, every stable sample compression scheme for $\mathcal{H}$, even an improper one, must retain $\Omega(d^2)$ examples, whereas $\mathcal{H}$ admits a proper labeled sample compression scheme of total size $O(d)$ and an improper unlabeled sample compression scheme of size $O(d)$.   These results refute the conjectures of Simon and Zilles (2015), revisited by Compton et al. (2025), and of Kirkpatrick et al. (2019) and Simon (2023) that recursive teaching dimension and non-clashing teaching dimension, respectively, are bounded linearly by the VC dimension. In particular, they show that the quadratic upper bounds of Hu et al. (2017) and Kirkpatri
    
[^31]: 臂消除算法在线性老虎机中是最优的

    Arm Elimination is Optimal for Linear Bandits

    [https://arxiv.org/abs/2612.23457](https://arxiv.org/abs/2612.23457)

    该论文证明经典的“分阶段消除+G-最优探索”算法在任意紧致动作集的随机线性老虎机问题上，通过让后期阶段以更大概率失败，实现了无对数因子的 $O(d\sqrt{T})$ 最优遗憾，匹配极小极大下界。

    

    我们研究具有已知、固定且在 $\mathbb{R}^d$ 中任意的紧致动作集的随机线性老虎机问题。我们证明教科书式算法——结合 G-最优探索的分阶段消除算法——能够实现 $O(d\sqrt{T})$ 的期望遗憾，且不含关于 $d$ 或 $T$ 的对数因子，与极小极大下界相匹配。无对数因子的遗憾此前仅由 Zhang 等人（2025）针对椭球动作集建立；我们的结果表明，一个标准算法能够在每一个紧致动作集上都达到最优率。关键的修改在于分配给每个阶段的失败概率：我们不再对整个时间范围使用统一的置信水平，而是让后期的阶段以更大的概率失败。由于活跃集是嵌套的，在首次估计失败之后所采取的每个动作仍然位于一个间隙已经很小的集合中。因此，该失败可以按这些间隙的尺度来计量，而不是按最坏情况的每轮遗憾来计量。

    arXiv:2612.23457v1 Announce Type: cross  Abstract: We study stochastic linear bandits with a known, fixed, and otherwise arbitrary compact action set in $\mathbb{R}^d$. We show that the textbook algorithm, phased elimination with $G$-optimal exploration, achieves $O(d\sqrt{T})$ expected regret with no logarithmic factor in $d$ or $T$, matching the minimax lower bound. Log-free regret was previously established for ellipsoidal action sets by Zhang et al. (2025); our result shows that a standard algorithm attains the optimal rate on every compact action set. The key modification is the failure probability assigned to each phase: instead of using one confidence level for the whole horizon, we let later phases fail with larger probability. Because active sets are nested, every action played after the first estimation failure still lies in a set whose gaps are already small. That failure can therefore be charged at the scale of those gaps rather than at the worst-case per-round regret. Geom
    
[^32]: 基于随机残差校正的摊销式多保真度神经后验估计

    Amortised Multifidelity Neural Posterior Estimation via Stochastic Residual Correction

    [https://arxiv.org/abs/2612.23451](https://arxiv.org/abs/2612.23451)

    提出SRC-MF-NPE，一种两阶段随机残差校正方法，通过从耦合仿真中学习低到高保真度残差来生成合成高保真度训练数据，从而以更低成本实现摊销式多保真度神经后验估计。

    

    神经后验估计（NPE）能够为仅可通过仿真获得的模型实现摊销式贝叶斯推断，但其实际适用性可能受到高保真度仿真器计算成本的限制。近期关于多保真度NPE（MF-NPE）的研究表明，廉价的低保真度仿真可以与有限的高保真度仿真相结合，从而降低基于仿真的推断的计算成本。我们考虑耦合随机仿真器的场景，其中低保真度和高保真度仿真共享共同的随机变化，并提出SRC-MF-NPE——一种两阶段随机残差校正方法：首先从耦合仿真中学习低保真度到高保真度的残差，然后利用学习到的校正生成用于摊销式NPE的合成高保真度训练数据。我们证明其后验误差（以总变差距离衡量）由合成数据上的NPE误差控制……

    arXiv:2612.23451v1 Announce Type: cross  Abstract: Neural posterior estimation (NPE) enables amortised Bayesian inference for models that are only available through simulation, but its practical applicability can be limited by the computational cost of high-fidelity simulators. Recent work in multifidelity NPE (MF-NPE) has shown that inexpensive low-fidelity simulations can be combined with limited high-fidelity simulations to reduce the computational cost of simulation-based inference. We consider the setting of coupled stochastic simulators, where low- and high-fidelity simulations share common stochastic variation, and propose SRC-MF-NPE, a two-stage stochastic residual correction approach that first learns the low-to-high-fidelity residual from coupled simulations and then uses the learned correction to generate synthetic high-fidelity training data for amortised NPE. We show that its posterior error, in total variation distance, is controlled by the NPE error on synthetic data and
    
[^33]: 注意力机制：为统计学家和数据科学家揭秘Transformer的基础

    Attention: Demystifying the Foundations of Transformers for Statisticians and Data Scientists

    [https://arxiv.org/abs/2612.23450](https://arxiv.org/abs/2612.23450)

    本文用通俗的数学语言向统计学家和数据科学家讲解Transformer的核心基础，将其分解为输入嵌入、嵌入变换和输出生成三个映射，并系统回顾了注意力机制及各类Transformer架构。

    

    在统计学和数据科学中，我们经常需要对观测值之间的复杂依赖关系进行建模。当有大量数据可用时，来自人工智能文献的注意力机制和Transformer架构提供了灵活且可扩展的方式来捕捉这些依赖关系。Transformer架构在文献和软件代码库中持续快速演变，衍生出众多变体，这使得它们不易被理解和掌握。我们用通俗易懂的数学语言回顾并阐明了一个基础的Transformer，重点聚焦于其核心的定义性运算。在我们的阐述中，我们将Transformer分解为三个映射：输入嵌入、嵌入变换和输出生成。这使得将基础Transformer适配到不同的数据模态和应用场景变得简单直接。我们回顾了单头和多头注意力机制，并描述了仅编码器、仅解码器以及编码器-解码器三种Transformer架构。

    arXiv:2612.23450v1 Announce Type: cross  Abstract: In statistics and data science, we often need to model complex dependencies among observations. When large quantities of data are available, the attention mechanism and transformers from the artificial intelligence literature provide flexible and scalable ways to capture these dependencies. Transformer architectures continue to evolve rapidly across numerous variants in the literature and software codebases, which can make them less accessible. We review and specify a basic transformer in plain mathematical language that focus on its core, defining operations. We separate the transformer into three maps in our exposition: an input embedding, an embedding transformation, and an output emission. This makes it straightforward to adapt the basic transformer to different data modalities and application settings. We review single- and multi-head attention and describe encoder-only, decoder-only, and encoder-decoder transformer architectures.
    
[^34]: 面向持续学习的人类与机器技能对齐

    Aligning Human and Machine Skills for Continual Learning

    [https://arxiv.org/abs/2612.23431](https://arxiv.org/abs/2612.23431)

    提出梯度技能分解（GSD）框架，将人类定义的技能与语言模型参数空间中的方向对齐，从而在持续学习中识别并保留模型所使用的技能。

    

    人类用可以组合使用的具名技能来描述学习过程，而语言模型则通过高维参数更新进行学习。一个解的损失梯度能否揭示它使用了哪些技能，并在后续训练中帮助保留这些技能？我们提出了梯度技能分解（Gradient Skill Decomposition, GSD），这是一个将人类定义的技能与模型参数空间中的方向对齐的框架。在固定的检查点处，GSD逐层压缩每个样本的梯度，将得到的因子与技能标注对齐，并把学到的技能方向映射回用于微调的参数。在留出的数学解题数据上，预测技能集与标注技能集之间的平均Jaccard重叠度在SmolLM3-3B、Qwen3.5-2B和MiniCPM5-1B上为64.2%至87.1%。使用面向编程的技能词汇表，相同流程在MiniCPM5-1B上达到了92.3%的平均重叠度。在持续学习过程中，GSD将微调更新约束在……（摘要在此处截断）

    arXiv:2612.23431v1 Announce Type: cross  Abstract: Humans describe learning in terms of named skills that can be used in combination, while language models learn through high-dimensional parameter updates. Can a solution's loss gradient reveal which skills it uses and help preserve them during later training? We introduce Gradient Skill Decomposition (GSD), a framework for aligning human-defined skills with directions in model parameter space. At a fixed checkpoint, GSD compresses per-example gradients layer by layer, aligns the resulting factors with skill annotations, and maps the learned skill directions back to the parameters used for fine-tuning. On held-out math solutions, mean Jaccard overlap between predicted and annotated skill sets ranges from 64.2% to 87.1% across SmolLM3-3B, Qwen3.5-2B, and MiniCPM5-1B. With a coding-specific skill vocabulary, the same procedure achieves 92.3% mean overlap on MiniCPM5-1B. During continual learning, GSD constrains fine-tuning updates along s
    
[^35]: 右删失下二元生存函数的非参数估计

    Nonparametric estimation of the bivariate survival function under right censoring

    [https://arxiv.org/abs/2612.23427](https://arxiv.org/abs/2612.23427)

    该论文提出了一种右删失下二元生存函数的新型非参数估计方法，通过外部估计半直线条件生存函数并结合目标极大似然更新，解决了传统非参数极大似然估计量不相合的问题。

    

    当在同一个观测单元上观察到两个可能被删失的事件时间时，就会产生二元右删失数据，例如在成对器官研究中。在这种情形下，联合生存函数的非参数极大似然估计量通常是不相合的，因为自洽性方程要求将单个删失观测的质量沿着一条完整观测出现概率为零的半直线重新分配。我们通过外部方式估计这两个半直线条件生存函数，用高度自适应lasso拟合的条件风险率来表示它们，并将我们的估计量定义为由此得到的修改后自洽性方程的根。沿着多元通用最不利子模型进行的一步目标极大似然更新消除了交叉验证初始拟合的正则化偏差。我们推导了两个代入项的规范梯度，并通过隐函数（定理）……

    arXiv:2612.23427v1 Announce Type: cross  Abstract: Bivariate right-censored data arise when two potentially censored event times are observed on the same unit, as in paired-organ studies. The nonparametric maximum likelihood estimator of the joint survival function is generally inconsistent in this setting, because the self-consistency equation asks that the mass of a singly censored observation be redistributed along a half-line on which complete observations occur with probability zero. We estimate the two half-line conditional survival functions externally, represent them through conditional hazards fitted by the highly adaptive lasso, and define our estimator as the root of the resulting modified self-consistency equation. A one-step targeted maximum likelihood update along a multivariate universal least favourable submodel removes the regularization bias of the cross-validated initial fit. We derive the canonical gradients of the two plug-in terms and, through an implicit function
    
[^36]: 漂移检测工具的统一分类法与系统性分析

    A Unified Taxonomy and Systematic Analysis of Drift Detection Tools

    [https://arxiv.org/abs/2612.23108](https://arxiv.org/abs/2612.23108)

    本文提出了漂移检测方法的统一多维分类法，并系统分析了七个开源工具中的105个检测器，揭示了同名方法在实现细节上的差异可能导致漂移判定结果不一致。

    

    当生产环境中传入的数据与训练数据不一致时，机器学习模型可能会失去准确性。尽管已有许多开源工具可以检测此类漂移，但它们往往使用不一致的术语并实现不同的方法。本文提出了一个多维度的漂移检测方法分类法，涵盖检测目标（协变量漂移 $P(X)$、先验漂移 $P(y)$ 以及概念漂移 $P(y \mid X)$）、监控要求、算法族、数据兼容性和执行特性。我们将该分类法应用于七个开源工具：River、Frouros、Alibi Detect、Evidently、NannyML、Deepchecks 和 popmon，将 105 个检测器映射到 59 种不同的方法上。我们还考察了这些工具的接口、集成选项、许可证和维护情况。我们的分析表明，名称相同的方法在维度、归一化和决策规则上可能存在差异，使得漂移判定结果依赖于被监控的信号和配置。

    arXiv:2612.23108v1 Announce Type: cross  Abstract: Machine learning models can lose accuracy in production when incoming data differs from training data. Although many open-source tools detect such drift, they often use inconsistent terminology and implement different methods. This paper proposes a multidimensional taxonomy of drift detection methods covering detection targets (covariate drift $P(X)$, prior drift $P(y)$, and concept drift $P(y \mid X)$), monitoring requirements, algorithmic families, data compatibility, and execution characteristics.   We apply the taxonomy to seven open-source tools: River, Frouros, Alibi Detect, Evidently, NannyML, Deepchecks, and popmon, mapping 105 detectors across 59 distinct methods. We also examine their interfaces, integration options, licensing, and maintenance. Our analysis reveals that methods sharing the same name may differ in dimensionality, normalisation, and decision rules, making drift verdicts dependent on the monitored signal, config
    
[^37]: 用于目标网络塑形的滞后-方差准则：从线性评论家-目标动力学到深度强化学习

    A lag-variance criterion for target network shaping: From linear critic-target dynamics to deep reinforcement learning

    [https://arxiv.org/abs/2612.23064](https://arxiv.org/abs/2612.23064)

    该论文提出了一种滞后-方差准则及滤波超前-滞后（FLL）目标网络更新方法，通过解析增益定律在跟踪滞后与扰动传递之间实现最优权衡，从而改进深度强化学习中目标网络的塑形。

    

    目标网络用于稳定自举（bootstrapped）强化学习，但标准的指数移动平均（EMA）更新仅使用单一速率来同时控制跟踪滞后和扰动传递。我们研究了具有显式超前增益的滤波超前-滞后（FLL）族，并提出了一个结合漂移跟踪误差与扰动传递的滞后-方差准则。对于正弦漂移，该目标函数在非退化条件下是严格凸的。对于具有非直流（DC）功率的固定频谱形状，我们推导出一个包含三种状态的分析增益定律：弱扰动下的最大可容许超前、中等扰动水平下的内部增益，以及扰动占主导时的基础EMA。我们还推导了白噪声扰动下的显式系数。随后，我们通过耦合线性分析、无学习反馈的分离回放以及校准的双延迟深度确定性策略梯度（TD3）干预来评估这些预测。

    arXiv:2612.23064v1 Announce Type: cross  Abstract: Target networks stabilize bootstrapped reinforcement learning, but standard exponential moving average (EMA) updates use a single rate to control both tracking lag and disturbance transmission. We study a filtered lead-lag (FLL) family with an explicit lead gain and formulate a lag-variance criterion combining drift tracking error with disturbance transmission. For sinusoidal drift, the objective is strictly convex under nondegenerate conditions. For fixed spectral shapes with power away from DC, we derive an analytical gain law with three regimes: maximum admissible lead under weak disturbance, an interior gain at intermediate levels, and the base EMA when disturbance dominates. We also derive explicit coefficients for white disturbances. Then we evaluate these predictions using coupled linear analysis, detached replay without learning feedback, and calibrated twin delayed deep deterministic policy gradient (TD3) interventions. An ora
    
[^38]: 完备价格磁带降低自动做市商（AMM）执行中的决策复杂度

    Completed Price Tapes Reduce Decision Complexity in AMM Execution

    [https://arxiv.org/abs/2612.23034](https://arxiv.org/abs/2612.23034)

    该论文证明，同时覆盖执行与恢复阶段的完备价格磁带相比仅使用实现成本具有严格的Fisher信息优势，从而减少在AMM交易中选择精确有界速率执行计划所需的校准复杂度。

    

    通过自动做市商（AMM）执行交易会使资金池价格发生偏移，而价格的恢复过程会影响后续交易的成本。我们研究完备的价格磁带如何减少为选择精确的有界速率执行计划所需的校准工作量。价格恢复规律属于一个已知的单参数正指数混合分布族。在相同的积分高斯价格噪声下，每次校准过程都会生成一条覆盖执行与恢复阶段的价格磁带及其实现成本。价格对实现成本的贡献是轨迹的加权汇总。对于每个可采纳的校准方案，恢复响应都携带额外的信息，因此在每个观测模型选定其自身最优校准方案之后，该价格磁带仍保持严格的Fisher信息优势。即使实现成本没有额外的独立扰动，这一比较仍然成立。对于正则恢复模型，我们将优化的信息……（原文在此处截断）

    arXiv:2612.23034v1 Announce Type: cross  Abstract: Execution through an automated market maker displaces the pool price, and its recovery affects the cost of later trades. We study how a completed price tape reduces the calibration required to choose an accurate bounded rate execution schedule. The recovery law belongs to a known one parameter family of positive exponential mixtures. Each calibration episode produces a price tape covering execution and recovery, together with its realized cost, under the same integrated Gaussian price noise. The price contribution to realized cost is a weighted summary of the trajectory. The recovery response carries additional information for every admissible calibration schedule, so the tape retains a strict Fisher information advantage after each observation model chooses its own optimal calibration schedule. This comparison holds even when realized cost has no additional independent disturbance. For regular recovery models, we connect optimized inf
    
[^39]: 大语言模型测试时计算的帕累托前沿：令牌预算下的自适应采样与投票

    Pareto Frontier of LLM Test-Time Compute: Adaptive Rollouts and Voting Under Token Budgets

    [https://arxiv.org/abs/2612.23018](https://arxiv.org/abs/2612.23018)

    该论文发现在固定令牌预算下，测试时计算的最优策略不仅是自适应调整每个查询的采样次数，投票规则本身也应随查询自适应选择——常用投票规则可统一为玻尔兹曼加权投票族的特例，从而在成本与准确率的权衡中逼近帕累托前沿。

    

    大语言模型通过生成多次采样并对这些答案进行聚合来提升测试时的准确率。由于生成额外的采样会消耗更多令牌，测试时计算面临根本性的成本-准确率权衡，这自然引出了一个核心问题：在固定的令牌预算下，应如何分配预算以最大化准确率？现有方法通常只针对每个查询自适应地调整采样数量，而保持投票规则固定，即用于将生成的采样聚合为最终答案的规则保持不变。然而，不同的投票规则可能有利于不同的查询，并导致不同的准确率上限，因此我们证明投票规则本身也应当在不同查询之间进行自适应调整。特别地，常用的固定投票规则（如自洽性方法和best-of-$n$）实际上是统一的玻尔兹曼加权投票族的特例，该投票族由标量 $\tau \geq 0$ 参数化。因此，我们构建了一个依赖查询的自适应联合选择方法……（摘要在此处截断）

    arXiv:2612.23018v1 Announce Type: cross  Abstract: Large language models improve test-time accuracy by generating multiple rollouts and aggregating these answers. As generating additional rollouts consumes more tokens, test-time compute faces a fundamental cost-accuracy trade-off, naturally raising the question: given a fixed token budget, how to allocate the budget to maximize accuracy? Existing approaches typically adapt the number of rollouts for each query while keeping the voting rule fixed, i.e., the rule used to aggregate the generated rollouts into a final answer. As different voting rules can favor different queries and induce different accuracy ceilings, we show that the voting rule itself should also adapt across queries. In particular, commonly used fixed voting rules such as self-consistency and best-of-$n$ are special cases of a unified Boltzmann-weighted vote family, parameterized by a scalar $\tau \geq 0$. We therefore formulate an adaptive query-dependent choice of joi
    
[^40]: 贝叶斯卷积神经网络的平均场变分训练

    Mean-Field Variational Training of Bayesian Convolutional Neural Networks

    [https://arxiv.org/abs/2612.19337](https://arxiv.org/abs/2612.19337)

    本文将基于平均场分析、只保留期望损失梯度主导阶贡献的Minimal-VI训练方案扩展到卷积神经网络，在单目深度估计任务中大幅降低了贝叶斯卷积神经网络变分训练的计算开销。

    

    变分推断被广泛用于近似贝叶斯神经网络中难以求解的后验分布。然而，对变分目标函数梯度进行蒙特卡洛估计会使训练在计算上非常昂贵。受贝叶斯神经网络平均场分析最新进展的启发，我们将文献中提出的Minimal-VI训练方案适配到卷积架构中。其核心思想是在大宽度极限下保留期望损失梯度的主导阶贡献，从而降低变分训练的计算成本。特别地，我们研究了一个用于单目深度估计的浅层贝叶斯卷积神经网络，并将标准的蒙特卡洛变分训练与Minimal-VI进行比较。在NYU Depth v2数据集上的数值实验表明，Minimal-VI在以适度的增加为代价的前提下，大幅缩短了训练时间。

    arXiv:2612.19337v1 Announce Type: cross  Abstract: Variational inference is widely used to approximate intractable posterior distributions in Bayesian neural networks. However, the Monte Carlo estimation of gradients of the variational objective can make training computationally expensive. Motivated by recent developments in the mean-field analysis of Bayesian neural networks, we adapt the Minimal-VI training scheme introduced in \cite{Descours2023LawOL} to convolutional architectures. The underlying idea is to retain the leading-order contributions of the expected-loss gradient in the large-width regime, thereby reducing the computational cost of variational training. In particular, we consider a shallow Bayesian convolutional neural network for monocular depth estimation and compare standard Monte Carlo variational training with Minimal-VI. Numerical experiments on the NYU Depth v2 dataset show that Minimal-VI substantially reduces training time at the expense of a moderate increase 
    
[^41]: PipeTempo：面向异步流水线并行训练的分阶段梯度累积方法

    PipeTempo: Stagewise Accumulation for Asynchronous Pipeline-Parallel Training

    [https://arxiv.org/abs/2612.17260](https://arxiv.org/abs/2612.17260)

    PipeTempo根据每个流水线阶段的本地延迟设置不同的梯度累积间隔，使靠后阶段以更小的批次更频繁地更新参数，在将陈旧性限制为一次更新、每阶段最多保留两个权重版本的前提下，实现了比PipeDream-2BW更多的优化器更新次数，从而在相同token预算下提升模型质量。

    

    在GPU资源丰富的语言模型预训练中，较大的并发批次可以提高硬件利用率，但同步训练会将它们合并为每次优化器更新所用的一个大批次，从而在固定的token预算内减少了优化器的更新次数。我们证明，即使存在梯度陈旧性，异步训练在相同的并发批次大小和token预算下，仍可以通过更小的更新批次来提升模型质量。我们提出了PipeTempo，该方法根据每个流水线阶段的本地延迟来设定该阶段的梯度累积间隔。靠后的阶段使用更小的批次并更频繁地进行更新，从而实现比PipeDream-2BW更频繁的参数更新，同时将本地陈旧性限制为一次更新，并且每个阶段最多只保留两个权重版本。我们将带动量的随机条件梯度更新的收敛分析推广到具有任意固定累积间隔的耦合流水线阶段。在期望μ-Kurdyka-Łojasiewicz条件下，我们证明了收敛性。

    arXiv:2612.17260v1 Announce Type: new  Abstract: In GPU-rich language-model pretraining, large concurrent batches can improve hardware utilization, but synchronous training combines them into large batches per optimizer update, leaving fewer optimizer updates within a fixed token budget. We show that asynchronous training can improve model quality with smaller update batches at the same concurrent batch size and token budget, despite stale gradients. We introduce PipeTempo, which sets each pipeline stage's accumulation interval from its local delay. Later stages use smaller batches and update more often, enabling more frequent updates than PipeDream-2BW while limiting local staleness to one update and retaining at most two weight versions per stage. We generalize the convergence analysis of stochastic conditional-gradient updates with momentum to coupled pipeline stages with arbitrary fixed accumulation intervals. Under an expected $\mu$-Kurdyka-{\L}ojasiewicz condition, we prove conve
    
[^42]: 熵正则化平均场优化的有限粒子偏差修正

    Finite-particle bias correction for entropy-regularised mean-field optimisation

    [https://arxiv.org/abs/2612.13331](https://arxiv.org/abs/2612.13331)

    本文显式刻画了熵正则化平均场优化中有限粒子近似的首阶系统性偏差，并据此构造出两种可实现的偏差修正方法，可证明地消除首阶偏差，从而更精确地逼近平均场极小值点。

    

    熵正则化的平均场优化问题广泛出现在计算统计学和机器学习中，包括面向预测的不确定性量化以及平均场神经网络的训练。遗憾的是，求解这类问题具有挑战性：极小值点通常只能通过不动点方程隐式刻画，而无法通过可逐点计算的非归一化密度来表示。为克服这一挑战，一种方法是构造极小值点的适当有限粒子近似。虽然这种方法在计算上很方便，但对于任何有限数量的粒子，它都会引入系统性偏差。在本文中，我们显式刻画了该偏差的首项，并利用所得的展开式构造了两种可实现的偏差修正方法。这两种方法均可证明消除首阶偏差，从而得到对平均场极小值点更精确的近似。

    arXiv:2612.13331v1 Announce Type: cross  Abstract: Entropy-regularised mean-field optimisation problems arise across computational statistics and machine learning, including in predictively oriented uncertainty quantification and the training of mean-field neural networks. Unfortunately, solving such problems is challenging: the minimiser is generally only characterised implicitly via a fixed-point equation, rather than through an unnormalised density that can be evaluated pointwise. To overcome this challenge, one approach is to construct a suitable finite-particle approximation to the minimiser. Whilst computationally convenient, this approach introduces a systematic bias for any finite number of particles. In this paper, we explicitly characterise the leading term in this bias, and use the resulting expansion to construct two implementable bias corrections. Both provably eliminate the leading-order bias, thus yielding more accurate approximations to the mean-field minimiser.
    
[^43]: 基于亚指数LWE的Junta与决策树学习的困难性

    Hardness of Learning Juntas and Decision Trees from Subexponential LWE

    [https://arxiv.org/abs/2611.41514](https://arxiv.org/abs/2611.41514)

    该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。

    

    我们在对带误差学习（LWE）的定量困难性假设下，证明了学习junta函数与决策树的时间下界。这些下界在分布无关的可实现PAC模型中成立，即使对非正规学习器也适用。假设对某个固定常数β∈(1/2,1)，维度为n的LWE不存在具有常数优势的2^{O(n^β)}时间区分器，我们证明：对于κ(N)=Ω((log N)^{1/β−1}(log log N)^2)，N个变量上的κ(N)-junta函数以及至多含2^{κ(N)}个叶节点的决策树均不能在多项式时间内被学习。这给出了亚对数junta与亚多项式规模决策树的困难性。若将LWE假设加强为排除2^{o(n)}时间区分器，则阈值可降至κ(N)=ω(log log N · log log log N)。此外，我们在两种假设下均得到了定量的下界。特别地，在更强的假设下，我们排除了N^{o(log N/…}（注：原文摘要在此处截断）

    arXiv:2611.41514v1 Announce Type: new  Abstract: We prove time lower bounds for learning juntas and decision trees under quantitative hardness assumptions on learning with errors (LWE). Our bounds hold in the distribution-free realizable PAC model, even for improper learners. Assuming that, for some fixed $\beta\in(1/2,1)$, LWE in dimension $n$ has no $2^{O(n^\beta)}$-time distinguisher with constant advantage, we prove that for $\kappa(N)=\Omega((\log N)^{1/\beta-1}\,(\log\log N)^2)$, neither $\kappa(N)$-juntas on $N$ variables nor decision trees with at most $2^{\kappa(N)}$ leaves are polynomial-time learnable. This gives hardness for sublogarithmic juntas and subpolynomial-size decision trees. Strengthening the LWE assumption to exclude $2^{o(n)}$-time distinguishers lowers the threshold to $\kappa(N)=\omega(\log\log N\,\log\log\log N)$.   Moreover, we obtain quantitative lower bounds under both assumptions. In particular, under our stronger assumption, we rule out $N^{o(\log N/(\lo
    
[^44]: 向非延迟对抗性马尔可夫决策过程引入反馈延迟：表格型与线性AMDP中的最优 $\sqrt S$ 与 $\sqrt K$ 依赖性

    Introducing Feedback Delays to Non-Delayed Adversarial MDPs: Optimal $\sqrt S$ and $\sqrt K$ Dependencies in Tabular and Linear AMDPs

    [https://arxiv.org/abs/2611.17214](https://arxiv.org/abs/2611.17214)

    本文提出一种称为“引入反馈延迟”的通用技术，通过延迟使用过去策略的数据来估计不断变化的策略的Q函数，从而在表格型AMDP中实现了匹配下界的最优 $\sqrt S$ 依赖，并在线性AMDP中实现了最优的 $\sqrt K$ 遗憾依赖，解决了这两个长期悬而未决的差距问题。

    

    我们研究了具有未知转移和bandit反馈的情景式对抗性马尔可夫决策过程（AMDP）中的遗憾最小化问题。在具有 $S$ 个状态、$A$ 个动作和视野 $H$ 的表格型AMDP中，已知最好的 $K$ 轮遗憾为 $\tilde O(HS\sqrt{AK})$，其与 $\Omega(H\sqrt{SAK})$ 下界之间的 $\sqrt S$ 差距长期以来悬而未决。在具有 $d$ 维特征的线性AMDP中，从 $K^{14/15}$ 开始，经过五年的持续改进，在不依赖模拟器或探索性假设的情况下，计算高效的算法仍然只能达到 $\tilde O(K^{3/4})$ 的遗憾。这两种设置面临的一个共同挑战是如何估计一个不断变化的策略的Q函数：过去的数据来自与当前策略不同（且与之相关）的早期策略，而将策略冻结以供未来回合使用则会恶化对 $K$ 的依赖性。我们转而提出一种称为“引入反馈延迟”的通用技术：我们估计Q函数……

    arXiv:2611.17214v1 Announce Type: cross  Abstract: We study regret minimization in episodic Adversarial Markov Decision Processes (AMDPs) with unknown transitions and bandit feedback. In tabular AMDPs with $S$ states, $A$ actions, and horizon $H$, the best known $K$-episode regret is $\tilde O(HS\sqrt{AK})$, whose $\sqrt S$ gap to the $\Omega(H\sqrt{SAK})$ lower bound has long remained open. In linear AMDPs with $d$-dimensional features, after a five-year line of improvements starting from $K^{14/15}$, computationally efficient algorithms without a simulator or exploratory assumptions still only attain $\tilde O(K^{3/4})$ regret.   A common challenge in both settings is to estimate the Q-function of a changing policy: past data comes from earlier policies that differ from (and are correlated with) the current one, while freezing the policy for future episodes worsens the dependency on $K$. We instead propose a general technique called introduced feedback delays: we estimate the Q-funct
    
[^45]: 嵌入几何形态决定大语言模型路由：追踪失效模式并提升泛化能力

    Embedding Geometry Shapes LLM Routing: Tracing Failure Modes and Improving Generalization

    [https://arxiv.org/abs/2610.19198](https://arxiv.org/abs/2610.19198)

    该论文揭示了语义嵌入的几何结构是LLM路由在未见任务上失效的根源，并提出用Qwen2.5-7B-Instruct深层最后token的隐藏状态替代语义嵌入作为表示，从而显著提升路由方法对未见任务的泛化能力。

    

    随着可用的大语言模型（LLM）数量不断增长，如何为给定提示选择合适的模型已成为一个关键问题。路由领域的许多研究依赖于将提示语义嵌入到向量空间中，然后对嵌入表示应用轻量级分类器。这些方法在分布内表现稳健，但难以泛化到未见过的任务。通过研究语义嵌入的几何结构，我们追踪到一个明确的失效模式：决定未见提示邻居的特征是LLM选择的不可靠代理。因此，我们用以下映射替换语义嵌入：对提示运行Qwen2.5-7B-Instruct的部分前向传播，并使用其在深层的最后一个token的隐藏状态作为表示。当对这种新表示应用kNN和其他简单分类器时，我们在泛化方面获得了明确的结果：在平均各种成本惩罚下，它们的性能……

    arXiv:2610.19198v1 Announce Type: cross  Abstract: With the growing number of LLMs available, selecting which one to use for a prompt has become a key question. A large part of the routing literature relies on semantically embedding prompts into a vector space and then applying a lightweight classifier to the embedded representations. These methods perform robustly in-distribution but they struggle to generalize to unseen tasks. By studying the geometry of semantic embeddings, we trace a clear failure mode: features that determine the neighbors of unseen prompts are an unreliable proxy for LLM selection. We therefore replace the semantic embedding with the following map: we run a partial forward pass of Qwen2.5-7B-Instruct on the prompt and use the hidden state of its last token at a deep layer as the representation. When applying kNN and other simple classifiers to this new representation, we obtain a clear result in generalization: on average across cost penalties, their performance 
    
[^46]: ArborEnum：基于连续特征的决策树Rashomon集合枚举

    ArborEnum: Decision Tree Rashomon Sets over Continuous Features

    [https://arxiv.org/abs/2608.04310](https://arxiv.org/abs/2608.04310)

    该论文提出了首个利用连续特征有序结构来精确枚举决策树Rashomon集合的算法，并进一步提供了用于近似枚举的松弛方法和可逐步细化结果的随时算法。

    

    Rashomon效应描述了许多模型在同一学习任务上能够取得几乎同等性能的现象，这对模型的鲁棒性、特征重要性和可定制性具有重要意义。这些应用场景促使人们计算Rashomon集合：即所有正则化损失接近最优的模型的集合。决策树是为数不多的可以完全枚举Rashomon集合的模型类别之一，但此类计算一直依赖于对原始数据的二值化处理，要么限制每棵树允许进行的分裂方式，要么大幅增加原本已经十分困难的组合问题的复杂性。我们提出了首个能够在利用连续特征有序结构的同时精确枚举决策树Rashomon集合的算法。我们还进一步开发了用于近似枚举的松弛方法以及一种随时算法，该算法可以逐步细化模型集合……

    arXiv:2608.04310v3 Announce Type: replace  Abstract: The Rashomon effect describes the phenomenon that many models can achieve nearly equivalent performance on the same learning task, with significant ramifications for robustness, feature importance, and customizability. These use cases motivate the computation of Rashomon sets: the set of all models whose regularized loss is near-optimal. Decision trees are one of the few model classes for which Rashomon sets can be fully enumerated, but this computation has always been conditional on a binarization of the original data, either restricting which splits each tree is allowed to make or substantially increasing the complexity of an already difficult combinatorial problem. We introduce the first algorithm that exactly enumerates decision-tree Rashomon sets while exploiting the ordered structure of continuous features. We further develop a relaxation for approximate enumeration and an anytime algorithm that progressively refines the set of
    
[^47]: 扩散模型中的伪随机流作为可学习输入影响生成质量

    Pseudorandom Streams within Diffusion Models Act as Learnable Inputs That Affect Generation Quality

    [https://arxiv.org/abs/2608.02575](https://arxiv.org/abs/2608.02575)

    本文发现扩散模型中的伪随机流若包含可学习结构，会被模型利用以降低损失，从而显著影响生成质量，且这种效应主要源于扩散噪声角色的可预测性。

    

    数字学习系统消耗的是具体的伪随机值，而非抽象的随机变量。这些值在训练期间进入实际损失及其梯度。如果伪随机流包含模型可访问的结构，那么这种结构就可能成为学习系统所学内容的一部分。我们证明，这种效应足以改变扩散模型的生成质量。对于扩散噪声预测，存在两条相关途径可减少损失：模型可以学习干净数据的规律性并利用它们推断添加的噪声，也可以利用噪声源本身的规律性从噪声输入中恢复实际噪声。随机角色消融实验表明，在我们实验中主要的源相关效应与扩散噪声角色相关。一种去除可重用真实图像结构的扩散探针仍显示出明显的源依赖性。

    arXiv:2608.02575v2 Announce Type: replace  Abstract: Digital learning systems consume concrete pseudorandom values rather than abstract random variables. These values enter the realized loss and its gradient during training. If a pseudorandom stream contains structure that is accessible to the model, this structure can therefore become part of what the learning system learns. We show that this effect can be strong enough to change generation quality in diffusion models. For diffusion noise prediction, there are two related routes by which the loss can be reduced. The model can learn regularities of the clean data and use them to infer the added noise. It can also exploit regularities of the noise source itself to recover the realized noise from the noisy input. Random-role ablation shows that the dominant source-dependent effect in our experiments is associated with the diffusion-noise roles. A diffusion probe that removes reusable real-image structure still shows clear source-dependen
    
[^48]: 标签决定时间尺度：时序聚合学习的特质-状态极限

    The Label Defines the Timescale: Trait-State Limits of Temporal-Aggregate Learning

    [https://arxiv.org/abs/2608.01587](https://arxiv.org/abs/2608.01587)

    该论文提出了高斯特质-状态框架，精确推导了从短观测窗口预测长时程标签的最小预测误差，揭示出稳定特质使个体间差异始终可预测，而个体内部的时间变异至多只能以与标签时间跨度成反比的比例被解释。

    

    机器学习基准任务常常从短时间的观测窗口预测概括了长时期的标签。这种时间上的错配即使在最优预测器下也会限制预测精度。我们提出了一个高斯特质-状态框架，将稳定的个体间差异与个体内部的时间变异分离开来。对于线性高斯观测，我们推导了每种协议下精确的最小均方预测误差，从而区分了观测协议本身固有的误差与可归因于学习算法的误差。对于具有非负、可积相关性的平稳状态，即使标签时间跨度不断增长，稳定特质仍使短时观测能够预测个体之间的差异。然而，由固定内部窗口平均所能解释的个体内部标签变异比例，会渐近地按与时间跨度成反比的方式递减。该系数定义了一个会变化的有效时间跨度。

    arXiv:2608.01587v2 Announce Type: replace-cross  Abstract: Machine-learning benchmarks often predict labels summarizing long periods from short observation windows. This temporal mismatch can limit accuracy even with an optimal predictor. We develop a Gaussian trait-state framework separating stable individual differences from within-individual temporal variation. For linear Gaussian observations, we derive the exact minimum mean squared prediction error under each protocol, distinguishing errors inherent in the observation protocol from those attributable to the learning algorithm. For stationary states with nonnegative, integrable correlations, stable traits allow short observations to predict differences between individuals even as the label horizon grows. However, the fraction of within-individual label variation explained by a fixed interior window average decreases asymptotically in inverse proportion to the horizon. The coefficient defines an effective temporal span that varies 
    
[^49]: 潜在处理效应的谱结构

    The Spectral Structure of Latent Treatment Effects

    [https://arxiv.org/abs/2607.10926](https://arxiv.org/abs/2607.10926)

    本文证明SPO矩序列可由单个可观测算子生成，两个处理组矩阵商之差相似于潜在处理效应的对角矩阵，从而通过谱分解直接读出异质性处理效应（特征值）与目标-代理特征（左特征向量），实现了未观测混杂下的处理效应识别。

    

    在存在未观测混杂因素的情况下识别异质性处理效应是观察性因果推断中的核心问题。在具有离散潜在混杂因素的代理模型中，合成潜在结果（SPO）方法 [Mazaheri-Squires-Uhler '25] 通过递归构造一个标量矩序列来恢复处理效应的混合。在本工作中，我们证明整个序列由单个可观测算子生成。在相同的总体分解条件下，我们将代理矩投影到一个共享的信号子空间，并为每个处理组构造矩阵商。两个矩阵商之差相似于潜在处理效应的对角矩阵：其特征值即为处理效应，并且当这些效应互不相同时，其左特征向量在经过提升和归一化后可以恢复目标-代理特征。混合比例则可由代理均值得到。每个标量SPO矩都是一个双线性……（原文在此处截断）

    arXiv:2607.10926v2 Announce Type: replace  Abstract: Identifying heterogeneous treatment effects under unobserved confounding is a central problem in observational causal inference. In proxy models with a discrete latent confounder, the method of Synthetic Potential Outcomes (SPO) [Mazaheri-Squires-Uhler '25] recovers the mixture of treatment effects by recursively constructing a sequence of scalar moments. In this work we show that the entire sequence is generated by a single observable operator. Under the same population factorizations, we project the proxy moments onto a shared signal subspace and form a matrix quotient for each treatment arm. The difference of the two quotients is similar to the diagonal matrix of latent treatment effects. Its eigenvalues are the effects and, when these are distinct, its left eigenvectors recover the target-proxy features after lifting and normalization. The mixture proportions then follow from the proxy mean. Every scalar SPO moment is a bilinear 
    
[^50]: 用于混合可解释性的多阶段延迟树：若首次未能成功，那就再“树”一次

    Multistage Defer Trees for Hybrid Interpretability: If at First You Can't Succeed, Tree Again

    [https://arxiv.org/abs/2606.30995](https://arxiv.org/abs/2606.30995)

    提出多阶段延迟树，通过一列稀疏决策树对大多数样本进行可解释预测，仅将少数困难样本延迟给后续树或黑盒模型，从而在匹配复杂树集成准确率的同时实现混合可解释性。

    

    近期研究表明，经过良好优化的单个决策树在某些场景下（主要是在噪声较大的领域）可以匹敌复杂的黑盒模型。然而，对于其余场景，复杂的树集成组合通常以牺牲可解释性为代价来获得更高的准确率，使从业者在准确率与可解释性之间的权衡上面临艰难的建模决策。理想情况下，我们希望用一棵或少量树尽可能多地对数据进行分类，在保持最先进准确率的同时，为大多数样本实现可解释性。我们提出了多阶段延迟树：由稀疏决策树组成的序列，其中每棵树对大多数样本进行预测，同时将一小部分样本延迟交给序列中的下一棵树，或最终交给黑盒模型。我们证明可以训练这一模型类别，使其匹配复杂树集成的性能，同时将大多数样本仅通过……（摘要原文不完整）

    arXiv:2606.30995v2 Announce Type: replace  Abstract: Recent work has shown that well-optimized individual decision trees can match complex black box models in some settings, primarily in noisy domains. For the remaining settings, however, complex ensembled compositions of trees often achieve higher accuracy at the cost of interpretability, leaving practitioners with difficult modeling decisions along an accuracy-interpretability tradeoff. Ideally, we would like to classify as much of the data as possible with one or a small number of trees, achieving interpretability for most samples while maintaining state-of-the-art accuracy. We introduce Multistage Defer Trees: a sequence of sparse decision trees that each make predictions for most samples, while deferring a small proportion to the next tree in the sequence or, ultimately, to a black box. We demonstrate that we can train this model class to match the performance of complex tree-based ensembles while routing most samples through only
    
[^51]: 当调查成为对话：AI辅助访谈的自适应矩阵验证

    When Surveys Become Conversations: Adaptive Matrix Validation for AI-Assisted Interviews

    [https://arxiv.org/abs/2606.24244](https://arxiv.org/abs/2606.24244)

    本文提出自适应矩阵验证（AMV）方法，通过让每位受访者额外回答少量随机的结构化验证问题来校准AI访谈编码中的误差及其子群体差异，从而对项目均值、子群体估计和回归系数给出更准确的调查估计。

    

    AI辅助访谈允许受访者用自己的语言描述经历，AI随后将这些叙述映射为结构化调查本应收集的分类选项或数值。这种编码过程可能引入误差，且这些误差在不同子群体之间可能存在差异。本文提出自适应矩阵验证（AMV）方法：每位受访者完成一次AI辅助访谈，并回答少量随机分配的结构化问题。估计量利用其他受访者的验证答案对每个AI编码的响应进行校准，进而利用观察到的验证答案及其概率来调整调查估计值。本文针对项目均值、子群体估计值以及回归系数（当结果变量、预测变量或两者均由访谈编码得出时）开发了相应的估计量，并给出了所需验证问题数量和样本量的规划公式。一项关于验证抽样的模拟研究、一项美国……（摘要在此处被截断）

    arXiv:2606.24244v2 Announce Type: replace-cross  Abstract: AI-assisted interviews let respondents describe experiences in their own words. AI maps those accounts to the categorical responses or numeric values that a structured survey would collect. This coding can introduce errors, and those errors can vary across subgroups. This paper proposes Adaptive Matrix Validation (AMV), in which each respondent completes an AI-assisted interview and answers a small, randomized set of structured questions. The estimator calibrates each AI-coded response using validation answers from other respondents. It then uses the observed validation answers and their probabilities to adjust the survey estimate. The paper develops estimators for item means, subgroup estimates, and regression coefficients when outcomes, predictors, or both are coded from interviews. It also gives planning formulas for the number of validation questions required and the sample size. A simulation of validation sampling, an Amer
    
[^52]: 网络上的动态治疗分配

    Dynamic Treatment on Networks

    [https://arxiv.org/abs/2605.06564](https://arxiv.org/abs/2605.06564)

    提出Q-Ising三阶段方法，将贝叶斯动态伊辛模型与离线强化学习相结合，在网络干扰下实现同时考虑干预对象与干预时机、并可量化不确定性和溢出效应的动态治疗分配策略。

    

    在网络中，有效的动态治疗分配需要同时决定治疗谁以及何时治疗，以便通过溢出效应放大政策影响。对连接紧密节点的早期干预可以触发级联效应，从而改变下一个时期值得干预的节点。现有网络干扰下的治疗策略大多是静态的，而动态治疗框架通常完全忽略网络结构。我们整合了这两个视角，提出了Q-Ising，一个三阶段的流水线：(i) 通过贝叶斯动态伊辛模型从单一观测面板数据估计网络采用动态，(ii) 用连续的后验潜在状态增强治疗采用历史，(iii) 通过离线强化学习学习动态策略。贝叶斯机制能够对动态决策进行不确定性量化，产生具有可解释溢出估计的后验集成策略。

    arXiv:2605.06564v2 Announce Type: replace-cross  Abstract: In networks, effective dynamic treatment allocation requires deciding both whom to treat and also when, so as to amplify policy impact through spillovers. An early intervention at a well-connected node can trigger cascades that change which nodes are worth targeting in the next period. Existing treatment strategies under network interference are largely static while dynamic treatment frameworks typically ignore network structure altogether. We integrate these perspectives and propose Q-Ising, a three-stage pipeline that (i) estimates network adoption dynamics via a Bayesian dynamic Ising model from a single observed panel, (ii) augments treatment adoption histories with continuous posterior latent states, and (iii) learns a dynamic policy via offline reinforcement learning. The Bayesian mechanism enables uncertainty quantification over dynamic decisions, yielding posterior ensemble policies with interpretable spillover estimate
    
[^53]: 可解释性的元博弈与元归因

    The Metagame of Interpretability and Meta-Attributions

    [https://arxiv.org/abs/2605.06295](https://arxiv.org/abs/2605.06295)

    提出“元博弈”框架，将特征的归因值视为特征间的合作博弈并计算其Shapley值，从而得到方向性元归因，使任意基于梯度或注意力的归因方法都能泛化到二阶交互效应，并证明了元归因之和恰好等于其所解释的一阶归因。

    

    如何将任意的归因方法从第一性原理出发进行泛化，以捕获特征间的交互效应？我们用“元博弈”这一概念框架来回答这个问题，该框架用于量化模型解释中的二阶交互效应。我们将特征 i 的归因值 φ_i 视为其他特征之间的合作博弈，并计算其 Shapley 值，该值衡量特征 j 对特征 i 归因的影响程度，从而得到方向性元归因 φ_{j→i}。通过分解归因本身而非直接分解模型，元归因能够将任何基于梯度或注意力的方法扩展到交互效应，将基于移除的扰动方法与模型内部机制统一起来。在理论方面，我们证明了元归因之和等于其所解释的一阶归因，这是一种层级分解，而 Shapley 交互和积分 Hessian 方法实际上是隐式地执行了这种分解。在实证方面，我们展示了元（注：原文摘要在此处截断）

    arXiv:2605.06295v2 Announce Type: replace  Abstract: How can an arbitrary attribution method be generalized from first principles to capture interactions? We answer this with the metagame, a conceptual framework for quantifying second-order interaction effects of model explanations. We cast the attribution value $\phi_i$ of feature $i$ as a cooperative game among the other features and compute its Shapley value, which measures how much feature $j$ influences the attribution of $i$, yielding the directional meta-attribution $\varphi_{j \to i}$. By decomposing attribution itself rather than the model directly, meta-attributions extend any gradient- or attention-based method to interactions, uniting removal-based perturbations with model internals. Theoretically, we prove that meta-attributions sum to the first-order attribution they explain, a hierarchical decomposition that Shapley interactions and integrated Hessians turn out to perform implicitly. Empirically, we demonstrate that meta
    
[^54]: 对抗性测量下在线分布式线性估计的紧致收敛速率

    Tight Convergence Rates for Online Distributed Linear Estimation with Adversarial Measurements

    [https://arxiv.org/abs/2604.06282](https://arxiv.org/abs/2604.06282)

    本文在类零空间性质条件下，为存在对抗性测量与异步激活的在线分布式线性估计建立了紧致的非渐近收敛速率，并给出了精确恢复失败时仍可恢复 $\mathbb{E}[X]$ 投影分量的宽松条件。

    

    我们研究了在分布式参数服务器-工作者架构中对随机向量 $X$ 的均值估计问题。工作者 $i$ 观测到 $a_i^\top X$ 的样本，其中 $a_i^\top$ 是已知感知矩阵 $A$ 的第 $i$ 行。核心挑战在于对抗性测量与异步性：固定的一部分工作者可能发送被篡改的测量值，且工作者以异步方式被激活——任意时刻仅有一个工作者处于活跃状态。在我们之前的工作中，我们提出了一种双时间尺度的 $\ell_1$ 最小化算法，并在 $A$ 满足类似零空间性质（null-space-property-like）的条件下建立了渐近恢复结果。在本工作中，我们在相同的类零空间性质条件下建立了紧致的非渐近收敛速率。我们还识别了 $A$ 上更宽松的条件：在这些条件下精确恢复可能失败，但对 $\mathbb{E}[X]$ 的某个投影分量的恢复仍然可行。总体而言，我们的结果为鲁棒性与可辨识性提供了统一的有限时间刻画（摘要至此截断）。

    arXiv:2604.06282v2 Announce Type: replace-cross  Abstract: We study mean estimation of a random vector $X$ in a distributed parameter-server-worker setup. Worker $i$ observes samples of $a_i^\top X$, where $a_i^\top$ is the $i$th row of a known sensing matrix $A$. The key challenges are adversarial measurements and asynchrony: a fixed subset of workers may transmit corrupted measurements, and workers are activated asynchronously--only one is active at any time. In our previous work, we proposed a two-timescale $\ell_1$-minimization algorithm and established asymptotic recovery under a null-space-property-like condition on $A$. In this work, we establish tight non-asymptotic convergence rates under the same null-space-property-like condition. We also identify relaxed conditions on $A$ under which exact recovery may fail but recovery of a projected component of $\mathbb{E}[X]$ remains possible. Overall, our results provide a unified finite-time characterization of robustness, identifiabi
    
[^55]: 大语言模型能多好地预测人类行为？对其预训练知识的一种度量

    How Well Do LLMs Predict Human Behavior? A Measure of their Pretrained Knowledge

    [https://arxiv.org/abs/2601.12343](https://arxiv.org/abs/2601.12343)

    该论文提出“等效样本量”这一新度量，通过固定训练样本量情形下的渐近推断理论，量化预训练大语言模型在预测人类行为时所蕴含的知识量，并将其应用于收入动态面板调查数据和经典实验经济学场景。

    

    大语言模型（LLM）被越来越多地用于预测人类行为。我们提出了一种度量方法，用于评估预训练的LLM为此类预测带来了多少知识：其等效样本量，即达到与LLM相同预测精度所需的任务特定数据量。我们通过比较固定LLM在给定领域中的预测误差与在不断增加的领域特定数据样本上训练的机器学习或经济学模型的预测误差来估计这一度量。对该度量进行统计推断需要一种不同的渐近机制——即训练样本量保持固定的情形——我们为此建立了交叉验证预测误差的相应渐近理论。最后，我们将该方法应用于收入动态面板研究（Panel Study of Income Dynamics）的调查数据以及两个经典的实验经济学场景——预测各国之间的风险偏好和矩阵博弈中的初始行动。

    arXiv:2601.12343v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly used to predict human behavior. We propose a measure for evaluating how much knowledge a pretrained LLM brings to such a prediction: its equivalent sample size, defined as the amount of task-specific data needed to match the predictive accuracy of the LLM. We estimate this measure by comparing the prediction error of a fixed LLM in a given domain to that of machine learning or economic models trained on increasing samples of domain-specific data. Conducting statistical inference for this measure requires a different asymptotic regime---one in which the training sample size is held fixed---and we develop the corresponding asymptotic theory for cross-validated prediction error. Finally, we apply this method to survey data from the Panel Study of Income Dynamics and to two classic experimental economics settings---predicting risk preferences across countries and initial play in matrix 
    
[^56]: 基于注意力模型中的似然引导正则化

    Likelihood-guided Regularization in Attention Based Models

    [https://arxiv.org/abs/2511.13221](https://arxiv.org/abs/2511.13221)

    本文提出了一种用于视觉Transformer的似然引导变分伊辛正则化框架，利用贝叶斯稀疏化技术对权重施加结构化稀疏性并动态剪枝冗余参数，实现了任务自适应的正则化，同时提升模型的泛化能力、效率和可解释性。

    

    Transformer架构在涉及结构化和高维数据的分类任务中表现出强大的性能。然而，其成功往往依赖于大规模训练数据和精细的正则化来防止过拟合。在本文中，我们为视觉Transformer（ViTs）引入了一种新颖的似然引导的基于变分伊辛（Ising）的正则化框架，该框架能够同时增强模型的泛化能力并动态剪枝冗余参数。所提出的基于变分伊辛的正则化方法利用贝叶斯稀疏化技术对模型权重施加结构化稀疏性，从而在训练过程中实现自适应架构搜索。与传统的dropout方法强制固定稀疏模式不同，基于变分伊辛的正则化方法能够学习任务自适应的正则化，同时提升了效率和可解释性。我们在……

    arXiv:2511.13221v2 Announce Type: replace-cross  Abstract: The transformer architecture has demonstrated strong performance in classification tasks involving structured and high-dimensional data. However, its success often hinges on large- scale training data and careful regularization to prevent overfitting. In this paper, we intro- duce a novel likelihood-guided variational Ising-based regularization framework for Vision Transformers (ViTs), which simultaneously enhances model generalization and dynamically prunes redundant parameters. The proposed variational Ising-based regularization approach leverages Bayesian sparsification techniques to impose structured sparsity on model weights, allowing for adaptive architecture search during training. Unlike traditional dropout-based methods, which enforce fixed sparsity patterns, the variational Ising-based regularization method learns task-adaptive regularization, improving both efficiency and interpretability. We evaluate our approach on
    
[^57]: 一个用于贝叶斯混合效应回归的快速神经模型

    A fast neural model for Bayesian mixed-effects regression

    [https://arxiv.org/abs/2510.07473](https://arxiv.org/abs/2510.07473)

    该论文提出了metabeta——一个用于贝叶斯混合效应回归的神经网络模型，通过神经后验估计将计算转移至预训练阶段，以远低于MCMC的时间成本实现了稳定且可比的参数估计性能。

    

    arXiv:2510.07473v3 公告类型：替换 摘要：已被arXiv:2609.24422取代（面向广义线性混合效应模型的先验摊销上下文贝叶斯推断）。在实证科学中，每组包含多次观测的层次数据无处不在，通常使用混合效应回归进行分析。在这类模型中，贝叶斯推断能够提供不确定性的估计，但在解析上难以处理，需要使用马尔可夫链蒙特卡罗（MCMC）方法进行代价高昂的近似。神经后验估计将大部分计算从推断阶段转移到预训练阶段，通过在具有已知真实目标值的模拟数据集上进行摊销。我们提出了metabeta，一个用于贝叶斯混合效应回归的神经网络模型。通过模拟数据和真实数据的实验，我们展示了它以通常所需时间的一小部分，达到了与基于MCMC的参数估计稳定且相当的性能，为贝叶斯混合效应建模开辟了新的应用场景。

    arXiv:2510.07473v3 Announce Type: replace  Abstract: Superseded by arXiv:2609.24422 (Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models). Hierarchical data with multiple observations per group is ubiquitous in empirical sciences and is often analyzed using mixed-effects regression. In such models, Bayesian inference gives an estimate of uncertainty but is analytically intractable and requires costly approximation using Markov Chain Monte Carlo (MCMC) methods. Neural posterior estimation shifts the bulk of computation from inference time to pre-training time, amortizing over simulated datasets with known ground truth targets. We propose metabeta, a neural network model for Bayesian mixed-effects regression. Using simulated and real data, we show that it reaches stable and comparable performance to MCMC-based parameter estimation at a fraction of the usually required time, enabling new use cases for Bayesian mixed-effects modeling.
    
[^58]: 用于学习随机偏微分方程分布的神经测度方法

    Neural Measures for learning distributions of Random PDEs

    [https://arxiv.org/abs/2507.01687](https://arxiv.org/abs/2507.01687)

    该论文将生成式建模技术与物理信息神经网络（PINNs）相结合，提出了一种能够在保持预测精度的同时系统性控制和表示不确定性的方法，并在随机微分方程和随机偏微分方程上验证了其有效性。

    

    科学机器学习技术与不确定性量化的结合代表了计算科学中一个快速发展的前沿领域。本工作通过引入概率框架来有效建模复杂系统中的不确定性，从而推进了物理信息神经网络（PINNs）的发展。我们的方法通过将生成式建模技术与PINNs相结合，增强了正向问题中不确定性的表示能力。这种结合实现了系统性的不确定性控制，同时保持了模型的预测精度。我们通过对随机微分方程和随机偏微分方程的应用展示了该方法的有效性。

    arXiv:2507.01687v3 Announce Type: replace-cross  Abstract: The integration of Scientific Machine Learning (SciML) techniques with uncertainty quantification (UQ) represents a rapidly evolving frontier in computational science. This work advances Physics-Informed Neural Networks (PINNs) by incorporating probabilistic frameworks to effectively model uncertainty in complex systems. Our approach enhances the representation of uncertainty in forward problems by combining generative modeling techniques with PINNs. This integration enables systematic uncertainty control while maintaining the predictive accuracy of the model. We demonstrate the utility of this method through applications to random differential equations and random partial differential equations (PDEs).
    
[^59]: LocalKMeans：具有分布式本地迭代的Lloyd算法的收敛性

    LocalKMeans: Convergence of Lloyd's Algorithm with Distributed Local Iterations

    [https://arxiv.org/abs/2505.18420](https://arxiv.org/abs/2505.18420)

    提出了LocalKMeans算法，在多台机器上并行运行带本地迭代的Lloyd算法（仅每L次本地步骤同步一次）以处理分布式高斯混合聚类，并证明本地步骤的代价是需要更高的信噪比。

    

    本文分析了经典的K均值交替最小化算法，也称为Lloyd算法（Lloyd, 1956），用于在包含本地步骤的数据分布式设置下处理高斯混合模型。假设未标记的数据分布在多台机器上，我们提出了一种算法LocalKMeans，该算法在各机器上通过在本地数据上运行迭代来并行执行Lloyd算法，并且仅在每L次这样的本地步骤之后进行同步。我们刻画了这些本地迭代相对于非分布式设置的成本，并表明本地步骤所付出的代价是需要更高的信噪比。虽然过去已有针对基于梯度的学习方法的本地迭代的理论研究，但由于存在潜在变量（例如聚类归属），无监督学习方法的分析比迭代式梯度算法的分析更为复杂。

    arXiv:2505.18420v2 Announce Type: replace-cross  Abstract: In this paper, we analyze the classical $K$-means alternating-minimization algorithm, also known as Lloyd's algorithm (Lloyd, 1956), for a mixture of Gaussians in a data-distributed setting that incorporates local steps. Assuming unlabeled data distributed across multiple machines, we propose an algorithm, LocalKMeans, that performs Lloyd's algorithm in parallel in the machines by running its iterations on local data, synchronizing only every $L$ of such local steps. We characterize the cost of these local iterations against the non-distributed setting, and show that the price paid for the local steps is a higher required signal-to-noise ratio. While local iterations were theoretically studied in the past for gradient-based learning methods, the analysis of unsupervised learning methods is more involved, owing to the presence of latent variables, e.g. cluster identities, than that of an iterative gradient-based algorithm. To ob
    
[^60]: 随机分裂方法与随机梯度下降

    Randomised Splitting Methods and Stochastic Gradient Descent

    [https://arxiv.org/abs/2504.04274](https://arxiv.org/abs/2504.04274)

    本文建立了随机梯度下降与常微分方程随机分裂方法之间的联系，提出了一种新的“对称小批量分裂”策略，结合动量优化器可将随机梯度偏差从 O(h²) 降至 O(h⁴)，并利用李雅普诺夫技术给出了更强的收敛保证。

    

    我们探索了使用常见批处理策略的随机梯度下降与常微分方程分裂方法之间的明确联系。从这个视角出发，我们为随机梯度优化引入了一种新的小批量策略（称为对称小批量分裂，Symmetric Minibatch Splitting），当与基于动量的优化器结合使用时，该方法显著降低了随机梯度偏差（在优化器步长 h 下从 O(h²) 降低至 O(h⁴)）。我们利用分裂积分器的后向分析理论解释了为什么需要动量才能获得这一改进的性能，并在一个简单例子上给出了随机梯度偏差的详细解析计算。此外，我们利用李雅普诺夫技术为这种新的小批量策略提供了改进的收敛保证，表明在固定步长（或学习率）下，该策略在强凸与光滑函数类上降低了随机梯度偏差。

    arXiv:2504.04274v2 Announce Type: replace-cross  Abstract: We explore an explicit link between stochastic gradient descent using common batching strategies and splitting methods for ordinary differential equations. From this perspective, we introduce a new minibatching strategy (called Symmetric Minibatch Splitting) for stochastic gradient optimisation which shows greatly reduced stochastic gradient bias (from $\mathcal{O}(h^2)$ to $\mathcal{O}(h^4)$ in the optimiser stepsize $h$), when combined with momentum-based optimisers. We justify why momentum is needed to obtain the improved performance using the theory of backward analysis for splitting integrators and provide a detailed analytic computation of the stochastic gradient bias on a simple example.   Further, we provide improved convergence guarantees for this new minibatching strategy using Lyapunov techniques that show reduced stochastic gradient bias for a fixed stepsize (or learning rate) over the class of strongly-convex and s
    
[^61]: 一种带动量加速的偏差校正去中心化随机梯度算法

    A Bias-Correction Decentralized Stochastic Gradient Algorithm with Momentum Acceleration

    [https://arxiv.org/abs/2501.19082](https://arxiv.org/abs/2501.19082)

    本文提出了一种带动量加速的去中心化随机梯度算法EDM，通过校正数据异构性引起的偏差并结合动量技术，消除了数据异构性的影响并显著提升了收敛性能。

    

    去中心化随机优化算法能够并行处理大规模数据集。与集中式随机梯度下降（CSGD）不同，去中心化算法的收敛行为会受到网络稀疏性的影响，网络稀疏性会放大随机噪声和数据异构性的影响，导致实现线性加速所需的瞬态时间更长。本文提出了一种动量加速的去中心化随机梯度算法，称为带动量的精确扩散算法（EDM），该算法减轻了数据异构性引起的偏差，并结合动量技术来提升收敛性能。我们在一般非凸目标函数以及满足Polyak-Lojasiewicz（PL）条件的目标函数下分析了该算法的收敛特性。我们的理论结果表明，所提出的方法能够消除数据异构性的影响，并减少额外的随机方差。

    arXiv:2501.19082v3 Announce Type: replace  Abstract: Decentralized stochastic optimization algorithms can process large-scale data sets in parallel. Unlike centralized stochastic gradient descent (CSGD), the convergence behavior of decentralized algorithms is influenced by the network sparsity, which amplifies the impact of stochastic noise and data heterogeneity, leading to a longer transient time required to achieve linear speedup. In this paper, we propose a momentum-accelerated decentralized stochastic gradient algorithm, termed Exact-Diffusion with Momentum (EDM), which mitigates the bias induced by data heterogeneity and incorporates momentum techniques to enhance convergence performance. We analyze the convergence properties of the algorithm under both general nonconvex objectives and those satisfying the Polyak-Lojasiewicz (PL) condition. Our theoretical results show that the proposed method can eliminate the effects of data heterogeneity and reduce the additional stochastic va
    
[^62]: 估计和激励具有隐藏奖励的不完全知识代理

    Estimating and Incentivizing Imperfect-Knowledge Agents with Hidden Rewards. (arXiv:2308.06717v1 [cs.LG])

    [http://arxiv.org/abs/2308.06717](http://arxiv.org/abs/2308.06717)

    本文研究了一个自私学习代理和学习委托人之间的重复对自选游戏，探索如何估计和激励具有隐藏奖励的不完全知识代理。

    

    在实践中，激励提供者（即委托人）通常无法观察受到激励的代理的奖励实现情况，这与许多先前研究过的委托人-代理模型形成了对比。这种信息不对称性使委托人仅通过观察代理的决策就要始终估计代理的未知奖励变得更加困难，当代理需要学习自己的奖励时，这个挑战变得更加困难。这种复杂情况在各种现实场景中被观察到，从可再生能源储存合同到个性化医疗保健激励。因此，它不仅提供了有趣的理论问题，而且具有广泛的实际相关性。本文探讨了一个自私学习代理和学习委托人之间的重复对自选游戏。代理解决多臂老虎机（MAB）问题，以最大化他们预期的奖励和激励。除代理的学习外，委托人还训练了一个并行算法，并面临一个折中情况

    In practice, incentive providers (i.e., principals) often cannot observe the reward realizations of incentivized agents, which is in contrast to many principal-agent models that have been previously studied. This information asymmetry challenges the principal to consistently estimate the agent's unknown rewards by solely watching the agent's decisions, which becomes even more challenging when the agent has to learn its own rewards. This complex setting is observed in various real-life scenarios ranging from renewable energy storage contracts to personalized healthcare incentives. Hence, it offers not only interesting theoretical questions but also wide practical relevance. This paper explores a repeated adverse selection game between a self-interested learning agent and a learning principal. The agent tackles a multi-armed bandit (MAB) problem to maximize their expected reward plus incentive. On top of the agent's learning, the principal trains a parallel algorithm and faces a trade-of
    

