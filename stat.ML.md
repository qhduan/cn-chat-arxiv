# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Prediction-Powered Corpus Mining: Coverage-Valid Statistics from Scarce Labels](https://arxiv.org/abs/2612.27149) | 该论文提出首个结合样本外校准LLM伪标签与预测驱动推断的病例报告挖掘流程，仅需约100份专家标注即可消除LLM偏差，并给出覆盖率有保证的语料库级统计量置信区间。 |
| [^2] | [Prior Beliefs about Causal Structure: On the Consequences of Assuming Exchangeability](https://arxiv.org/abs/2612.27143) | 本文证明，在贝叶斯非参数推断中，仅对有向无环图采用可交换性假设（即便先验分布具有完全支持性），就会对决策者能够赋予正概率的因果结构施加实质性限制。 |
| [^3] | [Feature Selection for Trajectory Inference](https://arxiv.org/abs/2612.27113) | 提出了TRACE方法，通过教师-学生耦合网络架构与协方差加权损失，实现了针对相关轨迹的既可证明又具备缺失数据感知能力的特征组选择。 |
| [^4] | [Robust Cross-Validation for Regression under Covariate Perturbations](https://arxiv.org/abs/2612.26949) | 该论文提出了一个统一的鲁棒交叉验证框架，用以解决协变量在随机扰动和对抗扰动下的回归模型选择问题，其中随机鲁棒交叉验证（SRCV）实现了选择一致性和预言机不等式。 |
| [^5] | [Classical multidimensional scaling with noisy data](https://arxiv.org/abs/2612.26802) | 本文从优化角度综述了经典多维标度（CMDS）在噪声数据下的方法体系，涵盖其一般表述与扩展、噪声与维度对嵌入及下游聚类的影响，以及高维去偏等缓解技术和未来研究方向。 |
| [^6] | [N-of-1 Surrogacy: Evaluating and Learning Surrogate Maps for Individual-level Treatment Decisions](https://arxiv.org/abs/2612.26783) | 该论文以替代映射所诱导治疗策略的个体层面遗憾度为核心来形式化N-of-1替代性，并提出基于结局插补的评估框架，从而实现对个体化治疗决策的替代映射进行评估与学习。 |
| [^7] | [An explicit multiscale metric for probability measures](https://arxiv.org/abs/2612.26728) | 提出了一种无需优化、由显式积分公式定义的单参数多尺度度量 $d^{\alpha}_{RG}$ 来比较概率测度，在实数轴上等价于累积势的 Besov 半范数与 Zolotarev 度量，并证明了与 Wasserstein 距离之间的指数尖锐的 Hölder 上界。 |
| [^8] | [Exact Learning of Time Series Graphs via Integer Programming](https://arxiv.org/abs/2612.26653) | 本文提出了一种μ-分离的整数规划编码方法，通过联合拟合所有条件格兰杰非因果性检验来精确学习时间序列的有向混合图，并保证全局最优性。 |
| [^9] | [Fundamentals of Topological Deep Learning: Domains, Operators, and Architectures](https://arxiv.org/abs/2612.26624) | 本书将拓扑深度学习的基础确立为一个由三个耦合数学组件——编码实体及其多层次关系的计算域、胞元上的信号（上链）以及沿结构关联变换与传播信号的算子——所构成的学习模型框架。 |
| [^10] | [Alignment Modulo Prompt Baselines: Learning Best-of-$k$ Selection from One Reward Bit](https://arxiv.org/abs/2612.26595) | 该论文证明，只要二值奖励类的对齐维度有限且冻结的参考策略可用于无标签采样，通过将每个单响应二值奖励与参考策略的一个采样配对并随机化顺序来构造隐式比较，即可仅凭一个奖励比特学习Best-of-k选择器，而无需估计提示基线或通过阈值。 |
| [^11] | [Real-Time Adaptive Deep WiFi Receiver: Rapid Online Learning on SDRs](https://arxiv.org/abs/2612.26500) | 该论文提出了一种部署在软件定义无线电上的实时持续自适应深度学习WiFi接收机，通过将接收机自适应建模为参数空间中的跟踪问题，并采用基于单步流式更新的轻量级贝叶斯在线学习方法，解决了传统基于梯度迭代优化的方法无法满足实时部署需求的问题。 |
| [^12] | [Two-Time-Scale Weight Adaptation and Evolutionary Genome Search for Pareto Front Coverage](https://arxiv.org/abs/2612.26415) | 提出了一种基于梯度的多目标优化方法TWARD，通过双时间尺度机制（权重缓慢移动、决策变量快速跟踪）将双层权重放置问题简化为单循环，并结合进化基因组搜索实现帕累托前沿的均匀覆盖。 |
| [^13] | [Looking One Row Ahead: Posterior Uncertainty within Tabular Foundation Models](https://arxiv.org/abs/2612.26375) | 该论文提出只需“前瞻一行”即可从表格基础模型中直接、精确且快速地获得后验协方差（不确定性），无需逐行预测重采样，也无需额外训练。 |
| [^14] | [Online Maximization of Non-Decomposable Test and Population Utilities](https://arxiv.org/abs/2612.26310) | 该论文提出一个统一协议，将优化不可分解分类度量（如 Jaccard 指数和 F 度量）的期望测试效用（ETU）与总体效用（PU）两个框架连接起来，并证明对于光滑凹效用，ETU 基准在期望上受 PU 比较器控制，且具有小在线悔值的算法可通过在线到批转换获得 PU 保证。 |
| [^15] | [SP-LoRA: Functional Subspace Decomposition for Stable-Plastic LoRA-based Continual Learning](https://arxiv.org/abs/2612.26269) | 论文提出SP-LoRA，通过功能子空间分解区分共享可迁移知识与任务特定适应方向，将基于LoRA持续学习的稳定性-可塑性困境重新界定为一个子空间分配问题。 |
| [^16] | [The Geometric Origin of Grokking: Accelerating Generalization via Active Structural Reorganization](https://arxiv.org/abs/2612.26251) | 本文通过机制分析揭示grokking现象源于词元表示向明确几何结构的角度重组，并提出R2G损失通过结构性排斥主动重塑表示流形，从而在算法和语言任务中有效加速模型泛化。 |
| [^17] | [Noise Control in Conditional Diffusion Models: Theoretical Optimal Structure, Smoothed Schedules, and Experimental Validation](https://arxiv.org/abs/2612.26144) | 该论文基于庞特里亚金最大值原理推导出条件扩散模型噪声调度的最优bang-bang结构，并将其平滑化为可实际实现的连续调度方案，从而有效控制近似条件引导误差的传播。 |
| [^18] | [Sequential Admission and Predictive Participation of Symbolic Rules in Self-Evolving Agents under Delayed Feedback](https://arxiv.org/abs/2612.26143) | 提出Martingale-CEGAR框架，在收益标签延迟结算的约束下，将可逆试用期权重与正式准入解耦，并通过严格的FDR控制实现自演化智能体中符号规则的序贯准入与参与度管理。 |
| [^19] | [Multi-Dimensional Graph Fourier Transform on the Cartesian Product of Directed Graphs](https://arxiv.org/abs/2612.26069) | 本文提出了针对有向图笛卡尔积上信号的多维图傅里叶变换，利用厄米特拉普拉斯矩阵与笛卡尔积图的代数结构，实现了能够捕捉各因子图方向频率特征的多维谱表示，并支持高效的谱分析与滤波。 |
| [^20] | [Beyond Stability: Attention-to-MLP Interaction in Infinite-Depth Transformers](https://arxiv.org/abs/2612.26055) | 该论文揭示了用于稳定残差的深度缩放会使Transformer中注意力到MLP的交互随深度消失，并通过联合控制表示矩与权重复用响应，提出了使交互系数在无限深度下保持一阶量的充分稳定性条件。 |
| [^21] | [Best Arm Identification via Winner Probability](https://arxiv.org/abs/2612.25988) | 本文针对多臂老虎机中基于获胜概率定义的固定置信度最优臂识别问题，提出了Track-and-Stop-P算法，通过局部Fisher近似分配样本并利用KL投影认证下界实现停止，其样本量上界首项达到了信息论下界所对应的精确信息率。 |
| [^22] | [Noise Warm-up and Confidence Calibration in Residual Networks](https://arxiv.org/abs/2612.25978) | 该论文通过理论分析证明，噪声预热虽能改善监督训练后的校准，但直接重缩放初始输出头可带来更大的校准增益，且在匹配均值和协方差时，高斯、均匀和 Rademacher 三种噪声分布会诱导出相同的首阶收缩效应。 |
| [^23] | [Neyman-Orthogonal Kernel Tests for Equality of Regression Functions with Implications for Causal Inference](https://arxiv.org/abs/2612.25940) | 提出一种基于Neyman正交伪残差的再生核希尔伯特空间检验方法，可在无需样本分割的情况下检验两个不同协变量分布总体间回归函数的相等性，并保证有限样本校准有效性，对因果推断具有重要意义。 |
| [^24] | [Near-Optimal Regret in U-Calibration for Every Proper Loss](https://arxiv.org/abs/2612.25866) | 本文提出了一个能在U-校准中对每种恰当损失都实现近最优遗憾的单一算法，为“是否存在对所有恰当损失均达到极小极大最优遗憾的算法”这一核心问题取得了重大进展。 |
| [^25] | [Shared Representation Learning for Contrastive and Ranking Objectives: Population Targets and Minimax-Optimal Transfer](https://arxiv.org/abs/2612.25860) | 本文刻画了对比学习与排序学习目标所诱导的总体排序可能不一致，因此单纯增加无排序标注的对比数据无法消除C指数差距，但其仍可通过共享表示以极小极大最优的方式迁移，用于学习排序所需的特征。 |
| [^26] | [Avoiding Repeated Optimization in Conformal Inventory Planning](https://arxiv.org/abs/2612.25839) | 本文形式化了共形库存规划中因有限校准池而产生的计算冗余，提出 Endpoint 与 Rank-first 两种分组复用方法，并通过标签特定权重、数值排除界限和逐位相等检查等认证机制，在保证决策与成本完全不变的前提下避免重复优化。 |
| [^27] | [Learning Robust Allocations from Incomplete Payoff Matrices](https://arxiv.org/abs/2612.25824) | 提出了一种从不完整且含噪的行动-情景收益矩阵中学习鲁棒资源分配的方法，通过学习共同行动子空间汇集跨行动的评估信息，并给出了匹配未投影估计的有限样本遗憾界以及在低秩分配问题上的极小极大最优性。 |
| [^28] | [A stable algorithm for smoothness-regularized non-parametric regression](https://arxiv.org/abs/2612.25804) | 本文对基于卡尔曼滤波的平滑样条求解方法进行了现代化扩展，使其能处理更广泛的数据结构、损失函数和稀疏性惩罚，并证明标准线性系统求解器在此类问题上数值不稳定，而所提算法则保持稳定。 |
| [^29] | [Reinforcement Learning for Spatial Decision Making: Methodological Gaps in GIScience and a Research Agenda](https://arxiv.org/abs/2612.25789) | 该综述在统一的马尔可夫决策过程框架下梳理了多学科的空间强化学习研究，识别出空间状态表示、奖励设定、地理分布偏移评估、安全部署、跨区域泛化与仿真到现实迁移六大方法论差距，并通过可复现模拟加以说明，为地理信息科学提出研究议程。 |
| [^30] | [Robust Transfer Learning in Likelihood Agnostic Bayesian Regression Models](https://arxiv.org/abs/2612.25706) | 该论文提出了SSTL框架，一种似然无关的贝叶斯迁移学习方法，通过离散尖峰-厚板先验与通用蒙特卡洛算法，在高维回归（包括删失结果情形）中实现比单研究方法更快的收缩速率和更小的信号检测能力，同时统一了不同结果模型下的计算流程。 |
| [^31] | [Property-Aware Molecular Representation Learning for Inverse Molecular Design via Conditional Diffusion Prior VAEs](https://arxiv.org/abs/2612.25694) | 提出条件扩散先验变分自编码器（CDP-VAE），用属性条件化扩散先验替代高斯先验并联合优化编码器、解码器与条件先验，使分子潜在表示学习具备属性感知能力，从而提升逆向分子设计的效果。 |
| [^32] | [Learning a Hidden Index Beyond Input-Aware Feature Spans](https://arxiv.org/abs/2612.25634) | 该论文为含有与秩一尖峰正交隐藏目标分量的单指标模型精确计算了有限维目标-协方差谱，据此为核岭回归等标签无关函数跨度给出尖锐的总体逼近界，并证明了PCA初始化监督矩学习器的有限样本保证。 |
| [^33] | [Residual-Space Programming: Bringing LLMs into Statistical Model Revision](https://arxiv.org/abs/2612.25608) | 提出残差空间编程框架，利用一次反向扫描得到的得分残差来指导统计模型的结构修订，让大语言模型仅通过受限的“盲”调用提出新特征，同时保持显式概率建模与严格的族错误率控制。 |
| [^34] | [Beyond Gaussian and Dirichlet $\beta$-VAEs: Critical Thresholds for the Local Stability of Posterior Collapse](https://arxiv.org/abs/2612.25602) | 该研究推导出一个可在训练前通过谱表达式计算的通用临界阈值β_c，用于判定仿射解码器VAE中后验坍缩解是鞍点还是局部极小值，并将该理论从高斯和狄利克雷模型推广到一般的f-散度正则化情形。 |
| [^35] | [Certifying and Correcting Silent MCMC Failures: From Variable Selection to Protein Alignment](https://arxiv.org/abs/2612.25593) | 该论文提出利用单个可行配置（“见证”）作为边缘似然的下界来认证MCMC的静默失败（即多条链一致却共同遗漏高概率区域导致的低估），并通过见证划分状态空间、分区运行热力学积分来修正这种低估，成功应用于变量选择和蛋白质接触网络比对问题。 |
| [^36] | [Interpretable Models for Reinforcement Learning in Constrained Control](https://arxiv.org/abs/2612.25553) | 该论文提出将具有非光滑内部相互作用和凸状态约束的微分形式随机变分不等式（SVI）作为可解释动力学框架，并开发了Joint和Split两种规划器，用于构建约束控制系统中基于模型的强化学习反馈策略。 |
| [^37] | [A Closed-Form Per-Frequency Variance Term for the Ancestral Sampler of Blurring Diffusion](https://arxiv.org/abs/2612.25401) | 该论文为模糊扩散模型的祖先采样器提出了一种逐频率的闭式方差修正项，无需额外训练或网络评估即可使每一步反向采样精确匹配模型的反向转移分布。 |
| [^38] | [Non-nested least-squares model averaging: oracle improvement and adaptive candidate model construction](https://arxiv.org/abs/2611.40981) | 本文提出残差化模型平均重要性（RMAI）与逐步纳入候选的预言机路径分析，精确刻画了非嵌套最小二乘模型平均相对于模型选择的三种渐近改进情形，并证明在相关设计下少量候选模型即可保留全子集平均预言机增益中非消失的比例。 |
| [^39] | [Infinity-Wasserstein Distributionally Robust Principal Component Analysis: Exact Reformulation, Finite-Sample Guarantee, and Efficient Algorithm](https://arxiv.org/abs/2611.23877) | 该论文提出基于无穷范数-Wasserstein 距离的分布鲁棒 PCA 模型，实现了精确的有限维重构、最坏情况分布的显式刻画、有限样本理论保证与高效算法，并揭示其目标函数通过保留经验协方差之外的逐样本残差信息，使分布鲁棒性能够重塑所学的主子空间。 |
| [^40] | [Training Calibrated Conditional Generative Models with a Sample-Only Coverage Loss](https://arxiv.org/abs/2611.15829) | 本文提出了一种仅由样本估计的可微期望覆盖率损失函数，用于训练校准良好的条件生成模型，解决了科学逆问题中不确定性量化的过度自信问题，且无需模型密度可处理或修改架构。 |
| [^41] | [Continuous Horizon Forecasting](https://arxiv.org/abs/2611.13228) | 本文提出连续视界（CH）预测策略，将预测重新定义为连续算子、把预测视界作为查询变量而非索引，在理论上证明了其相对于离散策略的估计方差优势，并通过大规模实验验证了其具有竞争力的精度，同时独特地支持并行推理和对未见视界的插值与外推。 |
| [^42] | [Trajectory Density Ratios under Weak Support: A Survey across the Sciences](https://arxiv.org/abs/2611.11985) | 本文是一篇跨学科综述，系统梳理了轨迹密度比这一统一量在强化学习、分子模拟、气候归因和语言模型后训练等领域的核心作用，并分析了其在支撑薄弱（弱支持）情形下的存在性条件、方差爆炸与无定义等根本性失效问题。 |
| [^43] | [MEDALLION: Manifold Embedding Distillation and Attributions for Low-dimensional Latent InterpretatiON](https://arxiv.org/abs/2611.08767) | MEDALLION提出了一种结合知识蒸馏与神经特征归因的新框架，能够解释任意降维方法（如t-SNE、UMAP）生成的低维嵌入中哪些原始特征起关键作用。 |
| [^44] | [Separation Is a Riesz Energy: How Many Environments Does ICA Need?](https://arxiv.org/abs/2611.06228) | 本文证明在高斯 ICA 中分离某个成分的代价由其在各环境方差签名所对应的 Riesz 2-能量刻画，并据此给出样本复杂度的维度定律：环境数 K=2、3 及 K≥4 时分别需要 d²/n、d·log d/n 与 d/n 量级的样本。 |
| [^45] | [Beyond Imputation: Mask-Adaptive Conformal Prediction via Tree Embeddings on General Missing Data Mechanisms](https://arxiv.org/abs/2611.01724) | 该论文提出了一种无需插补的共形预测新框架，通过树嵌入结合原始缺失掩码来表示含缺失值的数据，并学习正则化分位数评分函数，从而自适应不同缺失模式，避免插补掩盖缺失信息并带来额外开销。 |
| [^46] | [How Inefficient Is Natural Gradient Descent? From Exact Optimality to \Theta ( \sqrt{ \log d } ) Divergence](https://arxiv.org/abs/2610.07228) | 本文提出“低效比”来量化自然梯度下降偏离最短 Fisher–Rao 路径的程度，并证明该比值在三类情形中变化：二次势或一维族精确最优（R=1）、有界偏度族具有与维度无关的界、而尺度族乘积（如高斯协方差和 Gamma 率）的低效比随维度以 Θ(√log d) 增长。 |
| [^47] | [Mutual Information Constrained Chernoff Bottleneck](https://arxiv.org/abs/2609.37994) | 本文提出互信息约束下的Chernoff瓶颈问题，刻画了最优误差指数 $C(R)$ 随速率 $R$ 的变化规律（严格递增至 $H(V)$ 后保持不变、且不必为凹函数），证明 $k+1$ 个输出足以达到最优值，并给出了交替优化算法。 |
| [^48] | [A convolutional framework for detecting event-driven dynamics in energy price series](https://arxiv.org/abs/2609.00402) | 本文提出了一个通用卷积神经网络框架，可精确表示并逼近多种事件检测统计量（如极差、最大回撤、波动率等），并在能源价格序列中有效识别出以地缘政治为主的事件驱动动态。 |
| [^49] | [Native Multi-Dimensional Subquadratic Operators via Input Dependent Long Convolutions](https://arxiv.org/abs/2607.19378) | 该论文提出HyenaND算子，通过隐式参数化的输入依赖多维长卷积直接作用于多维数据的原生几何结构，无需将数据展平为一维序列，在实现次二次𝒪(L log L)复杂度及实际运行时间加速的同时，在基因组学、计算机视觉、医学成像和PDE建模等任务上达到与注意力机制相当的准确率。 |
| [^50] | [Deep Neural Variation Spaces: A Unifying Perspective on Depth and Complexity](https://arxiv.org/abs/2607.05546) | 该论文建立了深度全连接神经网络的统一函数空间理论，并证明深度并不会带来本质的函数复杂度提升（如一元 ReLU 情形下的“深度饱和”结果），从而将神经网络表达力研究与稀疏逼近、统计学习理论的经典思想统一起来。 |
| [^51] | [Continual Learning in Modern Hopfield Networks with an Application to Diffusion Models](https://arxiv.org/abs/2605.27975) | 该论文提出以现代霍普菲尔德能量的增加来定义“内在遗忘”，证明了位于尖锐孤立盆地中的离群型样本在任务切换后更容易被遗忘，并借助MHN与扩散模型的联系将这一分析框架迁移到生成模型的持续学习中。 |
| [^52] | [Near-Optimal Regret for KL-Regularized Multi-Armed Bandits](https://arxiv.org/abs/2603.02155) | 该论文通过新颖的分层论证对KL-UCB算法进行精细分析，首次给出了对臂数 $K$ 呈线性依赖的高概率后悔上界 $\tilde{O}(\eta K\log^2T)$，并以首个非常数下界 $\Omega(\eta K\log T)$ 证明了其近紧性。 |
| [^53] | [Empirical Cumulative Distribution Function Clustering for LLM-based Agent System Analysis](https://arxiv.org/abs/2602.16131) | 本文提出了一种基于生成响应与参考答案余弦相似度经验累积分布函数（ECDF）的评估框架，并结合k-medoids聚类算法对ECDF进行聚类，实现了对LLM智能体响应质量的细致评估以及不同智能体配置下响应分布特征的对比分析。 |
| [^54] | [Universal Coefficients and Mayer-Vietoris Sequence for Groupoid Homology](https://arxiv.org/abs/2602.08998) | 本文基于神经的紧支撑Moore复形为ample群胚建立了带系数的同调理论，证明了自然的泛系数短正合列，在链层面刻画了Matui型长正合列的相对项，并证明该同调在Kakutani等价下不变。 |
| [^55] | [Error Bounds and Optimal Schedules for Masked Diffusions with Factorized Approximations](https://arxiv.org/abs/2510.25544) | 该论文为掩码扩散模型建立了与序列长度无关、仅取决于每步平均生成 token 数的相对熵误差界，并基于数据分布的信息轮廓推导出最优的非恒定调度策略，从而为计算成本与采样精度之间的权衡提供了理论保证。 |
| [^56] | [Adversarial Robustness in One-Stage Learning-to-Defer](https://arxiv.org/abs/2510.10988) | 本文提出了首个面向一阶段学习推迟（L2D）的对抗鲁棒性框架，通过代价敏感的对抗代理损失与一致性理论保证，在分类和回归任务中有效抵御无目标与有目标对抗攻击并保持干净数据性能。 |
| [^57] | [Bayesian Active Learning of (small) Quantile Sets through Expected Estimator Modification](https://arxiv.org/abs/2506.13211) | 提出了一种基于期望估计量修改（EEM）采样准则并结合序贯蒙特卡罗框架的贝叶斯主动学习方法，能够准确估计体积比确定性输入域小几个数量级的分位数集合。 |
| [^58] | [Generalization Dynamics of Linear Diffusion Models](https://arxiv.org/abs/2505.24769) | 本文基于线性神经网络构建理论框架，从数据协方差谱（幂律衰减）的角度量化了数据和正则化对有限数据下扩散模型泛化的影响，并识别出两种不同的泛化区间。 |
| [^59] | [A stochastic gradient method for trilevel optimization](https://arxiv.org/abs/2505.06805) | 本文提出了首个针对光滑三层优化问题的通用随机梯度方法，该方法允许中层与下层问题的不精确求解、伴随公式的不精确计算以及各类导数的噪声估计，填补了三层优化领域实用随机算法的空白。 |
| [^60] | [Slicing the Gaussian Mixture Wasserstein Distance](https://arxiv.org/abs/2504.08544) | 本文提出多种基于切片的高斯混合Wasserstein距离近似方法，在保持关键最优传输性质的同时大幅降低了计算复杂度，使其可扩展至高维大规模问题。 |
| [^61] | [Optimal and computationally tractable lower bounds for logistic log-likelihoods](https://arxiv.org/abs/2410.10309) | 该论文提出了一种新颖的分段二次下界，能够一致改进任何切线二次次要化函数，为逻辑斯蒂对数似然提供了最优且计算可行的下界，并可与经典的广义lasso问题直接对应，从而加速MM方案和变分贝叶斯近似。 |
| [^62] | [Optimal Categorical Instrumental Variables](https://arxiv.org/abs/2311.17021) | 提出分类工具变量估计量（CIV），借助潜在有限支撑的正则化假设，即使在每类别观测数很少时也能实现 root-n 渐近正态、达到神谕IV估计量的渐近方差并在同方差条件下半参数有效。 |
| [^63] | [Sparsity-promoting algorithms for the discovery of informative Koopman invariant subspaces](https://arxiv.org/abs/2002.10637) | 该论文提出了一种基于多任务特征学习的稀疏性促进框架，通过剪枝去除冗余和虚假的Koopman三元组，从大量特征模态中提取最具信息量的Koopman不变子空间，从而使非线性DMD变体能够应用于大规模问题。 |

# 详细

[^1]: 预测驱动的语料库挖掘：从稀缺标签中获得覆盖率有效的统计量

    Prediction-Powered Corpus Mining: Coverage-Valid Statistics from Scarce Labels

    [https://arxiv.org/abs/2612.27149](https://arxiv.org/abs/2612.27149)

    该论文提出首个结合样本外校准LLM伪标签与预测驱动推断的病例报告挖掘流程，仅需约100份专家标注即可消除LLM偏差，并给出覆盖率有保证的语料库级统计量置信区间。

    

    医学研究者严重依赖病例报告来追踪罕见疾病。这些文档是诸如发现早期药物副作用等应用的最丰富资源，然而对自由文本报告进行人工标注对于大规模统计分析而言成本过于昂贵。虽然大语言模型（LLM）可以扩展这一过程，但它们的不完善分类会使最终的统计结果产生偏差。在这项工作中，我们将LLM标注视为有偏的伪标签，并应用预测驱动推断（PPI）来纠正这一偏差。由此得到的标签高效估计器仅使用少量专家标签（约100份报告）来量化和消除LLM偏差，返回一个带有置信区间的语料库级统计量，其覆盖率在代表性假设下得到保证。据我们所知，这是首个将样本外校准的LLM伪标签与预测驱动的语料库比率估计相结合的已发表病例报告挖掘流程。在两个（原文在此处截断）……

    arXiv:2612.27149v1 Announce Type: cross  Abstract: Medical researchers rely heavily on case reports for tracking rare diseases. These documents are the richest resources for applications such as finding early drug side effects, yet manual annotation of free-text reports is too expensive for large-scale statistical analysis. While LLMs can scale this process up, they make imperfect classifications that bias the final count. In this work, we treat LLM annotations as biased pseudo-labels and apply prediction-powered inference (PPI) to correct the bias. The resulting label-efficient estimator uses a small set of expert labels ($\sim$100 reports) to quantify and remove the LLM bias, returning a corpus-level statistic with a confidence interval whose coverage is guaranteed under a representativeness assumption. To our knowledge, this is the first published-case-report mining pipeline to combine out-of-sample calibrated LLM pseudo-labels with prediction-powered corpus-rate estimation. On two 
    
[^2]: 关于因果结构的先验信念：论可交换性假设的后果

    Prior Beliefs about Causal Structure: On the Consequences of Assuming Exchangeability

    [https://arxiv.org/abs/2612.27143](https://arxiv.org/abs/2612.27143)

    本文证明，在贝叶斯非参数推断中，仅对有向无环图采用可交换性假设（即便先验分布具有完全支持性），就会对决策者能够赋予正概率的因果结构施加实质性限制。

    

    在贝叶斯非参数推断中，决策者可能基于对称性和完全支持性来选择因果图上的先验分布，而无需事先考虑自己希望对特定因果命题赋予怎样的概率。那么这些概率在多大程度上已经由这类要求所决定？在本工作中，我们考虑一个能够从可数无限的潜在变量集合中自主决定测量哪些变量的决策者。该决策者通过有向无环图（DAG）上的可交换概率分布来表达她对环境因果结构的不确定性。我们证明，可交换性假设对该决策者能够赋予正概率的因果结构施加了限制，即使她的先验分布在受约束条件下具有完全支持性。特别地，以概率一，通过添加有限数量的额外变量来扩大任何有限的已测变量集合，都会……（原文摘要在此处截断）

    arXiv:2612.27143v1 Announce Type: cross  Abstract: In Bayesian nonparametric inference, an agent may choose a prior over causal graphs on the grounds of symmetry and full support without having considered what probabilities she wishes to assign to particular causal claims. To what extent are these probabilities already determined by such requirements? In this work we consider an agent who is able to decide which variables to measure from a countably infinite collection of potential variables. The agent represents her uncertainty about the causal structure of her environment by means of an exchangeable probability distribution over directed acyclic graphs (DAGs). We show that the exchangeability assumption imposes restrictions on the causal structures to which the agent can assign positive probability, even when her prior has full support under restriction. In particular, with probability one, enlarging any finite set of measured variables by a finite number of additional variables leav
    
[^3]: 面向轨迹推断的特征选择

    Feature Selection for Trajectory Inference

    [https://arxiv.org/abs/2612.27113](https://arxiv.org/abs/2612.27113)

    提出了TRACE方法，通过教师-学生耦合网络架构与协方差加权损失，实现了针对相关轨迹的既可证明又具备缺失数据感知能力的特征组选择。

    

    许多高风险预测问题的输出并非单个数字，而是一条轨迹，例如患者的康复曲线、股票市场的走势或太阳周期的进程。测量到的特征成组出现、含有噪声，且其中只有少数信号真正驱动轨迹。为此，我们提出了TRACE（轨迹对齐耦合编码器），它能够选择出可重建整个相关响应的判别性特征组。我们的流程由编码轨迹的教师网络、选择并编码特征组的组稀疏学生网络，以及重建完整曲线的共享解码器组成。为了捕捉跨访视间的依赖关系，我们使用了协方差加权损失，并结合针对缺失数据的交叉拟合AIPW目标。据我们所知，这是首个针对相关轨迹实现既具备理论可证明性又具备缺失数据感知能力的特征组选择方法。

    arXiv:2612.27113v1 Announce Type: new  Abstract: Many high-stakes prediction problems produce an output that is not a single number but a trajectory, such as the recovery curve of a patient, the movement of the stock market, or the progression of the solar cycle. The measured features arrive in groups, are noisy, and contain only a few signals that actually drive the trajectory. To this end, we propose TRACE (TRajectory-Aligned Coupled Encoder), which selects the discriminative feature groups that recover the entire correlated response. Our pipeline consists of a teacher network that encodes the trajectory, a group-sparse student network that selects and encodes feature groups, and a shared decoder that recovers the full curve. To capture cross-visit dependence we use a covariance-weighted loss, together with a cross-fitted AIPW target for missing data. To our knowledge, this is the first method to make group selection against a correlated trajectory both provable and missingness-aware
    
[^4]: 协变量扰动下回归的鲁棒交叉验证

    Robust Cross-Validation for Regression under Covariate Perturbations

    [https://arxiv.org/abs/2612.26949](https://arxiv.org/abs/2612.26949)

    该论文提出了一个统一的鲁棒交叉验证框架，用以解决协变量在随机扰动和对抗扰动下的回归模型选择问题，其中随机鲁棒交叉验证（SRCV）实现了选择一致性和预言机不等式。

    

    在传感器监测、网络安全和人工智能领域，由测量噪声或蓄意操纵引起的协变量扰动可能严重降低回归预测的性能。普通交叉验证仅在干净数据上评估模型，可能选出在扰动下风险急剧恶化的方法。尽管在鲁棒估计和加权交叉验证方面已有大量研究，但协变量扰动下的模型选择问题在很大程度上仍未被探索，其原因在于扰动会改变目标风险，并且在对抗性场景中，验证噪声与最坏情况评估相互纠缠。我们建立了一个统一的、涵盖随机扰动和对抗扰动的交叉验证框架。在随机扰动情形下，对验证协变量进行扰动的方法产生了随机鲁棒交叉验证（SRCV），实现了选择一致性以及针对不断增长的候选模型族的预言机不等式。在对抗扰动情形下，两种直接的误差律方

    arXiv:2612.26949v1 Announce Type: cross  Abstract: In sensor monitoring, cybersecurity, and artificial intelligence, covariate perturbations from measurement noise or deliberate manipulation can severely degrade regression predictions. Ordinary cross-validation evaluates models only on clean data and can select procedures whose risk deteriorates sharply under perturbation. Yet despite extensive work on robust estimation and weighted cross-validation, model selection under covariate perturbations remains largely unexplored, because perturbations alter the target risk and, in adversarial settings, entangle validation noise with worst-case evaluation. We establish a unified cross-validation framework for stochastic and adversarial perturbations. In the stochastic regime, perturbing validation covariates yields stochastic robust cross-validation (SRCV), achieving selection consistency and oracle inequalities for growing candidate families. In the adversarial regime, two direct error-law-fr
    
[^5]: 带噪声数据的经典多维标度

    Classical multidimensional scaling with noisy data

    [https://arxiv.org/abs/2612.26802](https://arxiv.org/abs/2612.26802)

    本文从优化角度综述了经典多维标度（CMDS）在噪声数据下的方法体系，涵盖其一般表述与扩展、噪声与维度对嵌入及下游聚类的影响，以及高维去偏等缓解技术和未来研究方向。

    

    多维标度（MDS）是一种将数据点嵌入到低维空间同时保留成对距离模式的技术。这种方法使高维数据关系在视觉上易于呈现，便于更轻松地理解和解释。本文综述了处理噪声数据的MDS方法。首先，我们从优化的角度回顾了经典多维标度（CMDS）的一般表述，以及处理噪声或受污染相异性的若干主要扩展和统计框架。然后，我们在信号加噪声模型下研究噪声水平和维度如何影响CMDS嵌入，以及这种性能退化如何传播到下游聚类任务。我们进一步综述了缓解这些影响的高维去偏方法。最后，我们讨论了几个潜在的研究方向。

    arXiv:2612.26802v1 Announce Type: cross  Abstract: Multidimensional scaling (MDS) is a technique that embeds data points into a lower-dimensional space while preserving pairwise distance patterns. This approach renders high-dimensional data relationships visually accessible, facilitating easier understanding and interpretation. This paper provides an overview of MDS methods for noisy data. First, we review the general formulation of classical MDS (CMDS) from an optimization perspective, together with several major extensions and statistical frameworks for handling noisy or contaminated dissimilarities. We then examine how noise levels and dimensionality affect CMDS embeddings under signal-plus-noise models and how this degradation propagates to downstream clustering. We further review high-dimensional debiasing methods for mitigating these effects. Finally, we discuss several potential research directions.
    
[^6]: N-of-1替代性：面向个体层面治疗决策的替代映射评估与学习

    N-of-1 Surrogacy: Evaluating and Learning Surrogate Maps for Individual-level Treatment Decisions

    [https://arxiv.org/abs/2612.26783](https://arxiv.org/abs/2612.26783)

    该论文以替代映射所诱导治疗策略的个体层面遗憾度为核心来形式化N-of-1替代性，并提出基于结局插补的评估框架，从而实现对个体化治疗决策的替代映射进行评估与学习。

    

    N-of-1研究设计，即对单个个体进行实验，是实现完全个性化治疗决策的黄金标准。然而在实践中，所关注的主要结局可能测量延迟过长或成本过高，且往往只能观测一次，导致个体在不同治疗下的反事实结局无法获得。因此，治疗决策必须依赖于被称为替代结局的中间测量指标。现有的替代性框架是围绕人群平均治疗效应来建立有效性的，然而人群层面的替代性并不必然意味着正确的个体层面决策。我们通过由替代映射（即中间测量的一个函数）所诱导的治疗策略的遗憾度来形式化个体层面的替代性。由于个体层面的遗憾度依赖于不可观测的受试者层面反事实结局，我们提出了一个基于结局插补的评估框架。

    arXiv:2612.26783v1 Announce Type: cross  Abstract: The N-of-1 study design, i.e., experimentation on a single individual, is the gold standard for fully personalized treatment decisions. In practice, however, the primary outcome of interest can be too delayed or costly to measure, and is often observed only once, making an individual's counterfactual outcomes under different treatments unavailable. Treatment decisions must therefore rely on intermediate measurements, known as surrogate outcomes. Existing surrogate frameworks establish validity with respect to population-average treatment effects. However, population-level surrogacy need not imply correct individual-level decisions. We formalize individual-level surrogacy through the regret of the treatment policy induced by a surrogate map, a function of intermediate measurements. Because individual-level regret depends on unobservable subject-level counterfactual outcomes, we propose an evaluation framework based on outcome imputation
    
[^7]: 一种概率测度的显式多尺度度量

    An explicit multiscale metric for probability measures

    [https://arxiv.org/abs/2612.26728](https://arxiv.org/abs/2612.26728)

    提出了一种无需优化、由显式积分公式定义的单参数多尺度度量 $d^{\alpha}_{RG}$ 来比较概率测度，在实数轴上等价于累积势的 Besov 半范数与 Zolotarev 度量，并证明了与 Wasserstein 距离之间的指数尖锐的 Hölder 上界。

    

    传输距离可能将两个在细尺度振荡上存在差异的概率测度评为几乎相同。我们引入了一族单参数的概率测度间度量 $d^{\alpha}_{RG}$，$\alpha\in(0,1)$，它逐尺度地读取差异 $\eta=\mu-\nu$，并由显式积分公式给出，无需对耦合或测试函数进行任何优化。在 $\mathbb{R}$ 上，该度量等价于累积势 $F_\eta$（即 $\eta$ 的在 $-\infty$ 处为零的原函数）的 Besov $\dot{B}^{1-\alpha}_{1,1}$ 半范数，也等价于 Zolotarev 度量 $\zeta_\alpha$；我们的贡献在于通过势函数给出的这一表示以及它所带来的可计算性。较小的 $\alpha$ 强调振荡成分，而当 $\alpha\to1$ 时传输效应占主导。Hölder 上界 $d^{\alpha}_{RG}\lesssim W_1^{\alpha}$ 对任意一对概率测度都成立，其指数是尖锐的，且常数可在某对测度上取到。

    arXiv:2612.26728v1 Announce Type: cross  Abstract: Transport distances can rank as nearly identical two probability measures that differ in fine-scale oscillation. We introduce a one-parameter family of metrics $d^{\alpha}_{RG}$, $\alpha\in(0,1)$, between probability measures, that reads the discrepancy $\eta=\mu-\nu$ scale by scale and is given by an explicit integral formula, requiring no optimization over couplings or over test functions. On $\mathbb{R}$ it is equivalent to the Besov $\dot{B}^{1-\alpha}_{1,1}$ seminorm of the cumulative potential $F_\eta$, the primitive of $\eta$ vanishing at $-\infty$, and to the Zolotarev metric $\zeta_\alpha$; our contribution is the representation through the potential and what it makes computable. Small $\alpha$ emphasizes oscillations, while as $\alpha\to1$ transport dominates. The H\"older upper bound $d^{\alpha}_{RG}\lesssim W_1^{\alpha}$ holds for every pair of probability measures, with sharp exponent and with its constant attained on pair
    
[^8]: 基于整数规划的时间序列图的精确学习

    Exact Learning of Time Series Graphs via Integer Programming

    [https://arxiv.org/abs/2612.26653](https://arxiv.org/abs/2612.26653)

    本文提出了一种μ-分离的整数规划编码方法，通过联合拟合所有条件格兰杰非因果性检验来精确学习时间序列的有向混合图，并保证全局最优性。

    

    其节点为多变量时间序列各分量、其边编码条件格兰杰因果关系的图，能够总结动力系统的依赖结构，其节点数量与过程数量相同，而与滞后阶数无关。此类图是有向混合图（DMG），其中的双向边表示潜在过程，其条件格兰杰非因果性由μ-分离来刻画。现有的基于约束的学习算法通过逐个检验来决定边，因此单个检验的错误可能会传播。我们通过μ-分离的整数规划编码，学习其μ-分离模型与所有条件格兰杰非因果性检验联合最吻合的图，该编码扩展了GLIP的最短长度编码，并证明了全局最优性。第二个基于可达性与割平面的编码解决了同一问题。附加约束使最优图成为最大的（摘要在此处被截断）

    arXiv:2612.26653v1 Announce Type: cross  Abstract: Graphs whose nodes are the components of a multivariate time series and whose edges encode conditional Granger causality summarize the dependence structure of a dynamical system on as many nodes as there are processes, regardless of the number of lags. Such graphs are directed mixed graphs (DMGs), whose bidirected edges represent latent processes, and their conditional Granger noncausalities are characterized by $\mu$-separation. Existing constraint-based learning algorithms decide edges by individual tests, so a single test error can propagate. We learn the graph whose $\mu$-separation model agrees best with all tests of conditional Granger noncausality jointly, by an integer-programming encoding of $\mu$-separation that extends the min-length encoding of GLIP and certifies global optimality. A second encoding based on reachability and cutting planes solves the same problem. Additional constraints make the optimal graph the greatest e
    
[^9]: 拓扑深度学习基础：域、算子与架构

    Fundamentals of Topological Deep Learning: Domains, Operators, and Architectures

    [https://arxiv.org/abs/2612.26624](https://arxiv.org/abs/2612.26624)

    本书将拓扑深度学习的基础确立为一个由三个耦合数学组件——编码实体及其多层次关系的计算域、胞元上的信号（上链）以及沿结构关联变换与传播信号的算子——所构成的学习模型框架。

    

    拓扑深度学习是研究在具有高阶关系和拓扑结构的域上进行表示学习的数学与计算框架。在本书中，我们将其基础确立为一个由三个相互耦合的数学组件所规定的学习模型：编码实体及其多层次关系的计算域、定义为该域胞元上函数的信号（或上链），以及沿域的结构关联关系变换和传播这些信号的算子或计算。

    arXiv:2612.26624v1 Announce Type: new  Abstract: Topological deep learning (TDL) is the mathematical and computational framework that studies representation learning on domains equipped with higher-order relational and topological structure. In this book, we establish its foundations as a learning model specified by three coupled mathematical components: the computational domain that encodes the entities and their multi-level relations, the signals (or cochains) defined as functions on the cells of that domain, and the operators or computation that transform and propagate those signals along the domain's structural incidences.
    
[^10]: 模提示基线的对齐：从单个奖励比特学习Best-of-k选择

    Alignment Modulo Prompt Baselines: Learning Best-of-$k$ Selection from One Reward Bit

    [https://arxiv.org/abs/2612.26595](https://arxiv.org/abs/2612.26595)

    该论文证明，只要二值奖励类的对齐维度有限且冻结的参考策略可用于无标签采样，通过将每个单响应二值奖励与参考策略的一个采样配对并随机化顺序来构造隐式比较，即可仅凭一个奖励比特学习Best-of-k选择器，而无需估计提示基线或通过阈值。

    

    Best-of-k推理时选择仅取决于对同一提示的不同响应的相对质量，因此对任意依赖于提示的加性分数偏移保持不变。然而，实际的后训练日志通常每个提示只包含一个响应和一个二值奖励比特。这样的单响应反馈是否足以学习一个选择器，而无需估计提示基线或通过阈值？我们证明，只要二值奖励类 𝓡 的对齐维度 d = d_ALN(𝓡) 是有限的，并且冻结的参考策略 π_ref 仍可查询用于无标签采样，那么这就足够了。将每个带标签的响应与从 π_ref 采样的一个无标签样本配对，并随机化二者的呈现顺序，可以得到一种比较：当两个奖励不同时能够识别出更好的响应，当两者打平时则表现得像一个无偏的公平硬币（随机选择），同时不提供任何打平指示。（原文摘要在此处截断）

    arXiv:2612.26595v1 Announce Type: new  Abstract: Best-of-$k$ inference-time selection depends only on the relative quality of responses to the same prompt, making it invariant to arbitrary prompt-dependent additive score offsets. Yet practical post-training logs often contain just one response and one binary reward bit per prompt. Can such single-response feedback suffice to learn a selector without estimating prompt baselines or pass thresholds?   We show that it does whenever the alignment dimension $d = d_{\mathrm{ALN}}(\mathcal{R})$ of the binary reward class $\mathcal{R}$ is finite, provided the frozen reference policy $\pi_{\mathrm{ref}}$ remains queryable for unlabeled sampling. Pairing each labeled response with one unlabeled draw from $\pi_{\mathrm{ref}}$ and randomizing presentation order yields a comparison that identifies the better response whenever the two rewards differ and behaves as an unbiased fair coin whenever they tie, while supplying no tie indicator. Under our jo
    
[^11]: 实时自适应深度WiFi接收机：基于软件定义无线电的快速在线学习

    Real-Time Adaptive Deep WiFi Receiver: Rapid Online Learning on SDRs

    [https://arxiv.org/abs/2612.26500](https://arxiv.org/abs/2612.26500)

    该论文提出了一种部署在软件定义无线电上的实时持续自适应深度学习WiFi接收机，通过将接收机自适应建模为参数空间中的跟踪问题，并采用基于单步流式更新的轻量级贝叶斯在线学习方法，解决了传统基于梯度迭代优化的方法无法满足实时部署需求的问题。

    

    基于深度学习的接收机已成为应对无线通信系统日益增长复杂性的有前景的方法。然而，由于无线信道的动态特性以及通信硬件在延迟、计算和能耗方面的严格限制，其实际部署仍然面临挑战。尽管近期研究提出了在线学习机制以使神经接收机适应变化的信道条件，但大多数方法依赖于迭代式的基于梯度的优化，这对于实际部署和实时运行而言并不现实。在这项工作中，我们展示了一个实时持续自适应的基于深度学习的无线接收机的嵌入式演示。基于贝叶斯在线学习的最新进展，我们将接收机自适应问题转化为参数空间中的跟踪问题，并通过单步流式更新设计了轻量级的在线学习方法。我们实现了该方法（原文在此处截断）

    arXiv:2612.26500v1 Announce Type: cross  Abstract: Deep-learning-based receivers have emerged as a promising approach for coping with the increasing complexity of wireless communication systems. However, their practical deployment remains challenging due to the dynamic nature of wireless channels and the tight latency, computational, and energy constraints of communication hardware. While recent studies have proposed online learning mechanisms for adapting neural receivers to changing channel conditions, most approaches rely on iterative gradient-based optimization that are unrealistic for deployment and real-time operation. In this work, we present an embedded demonstration of a real-time continuously adaptive deep-learning-based wireless receiver. Building on recent advances in Bayesian online learning, we cast receiver adaptation as a tracking problem in parameter space and design lightweight online learning via single-step streaming updates. We implement the resulting methodology o
    
[^12]: 用于帕累托前沿覆盖的双时间尺度权重自适应与进化基因组搜索

    Two-Time-Scale Weight Adaptation and Evolutionary Genome Search for Pareto Front Coverage

    [https://arxiv.org/abs/2612.26415](https://arxiv.org/abs/2612.26415)

    提出了一种基于梯度的多目标优化方法TWARD，通过双时间尺度机制（权重缓慢移动、决策变量快速跟踪）将双层权重放置问题简化为单循环，并结合进化基因组搜索实现帕累托前沿的均匀覆盖。

    

    科学与工程中的许多问题需要同时最小化多个相互冲突的目标。在梯度可用的场景中，如多任务学习、偏好对齐和基于伴随方法的设计，标量化将向量问题转化为一系列加权子问题，这些子问题可以用梯度方法求解。困难随后转移到权重上：使解均匀分布在帕累托前沿上的权重分布由一个非单射且常常不连续的解映射所诱导。我们提出了TWARD（双时间尺度权重自适应与排斥下降），一种基于梯度的多目标优化方法。放置权重使其解覆盖前沿是一个双层问题，双时间尺度机制用单循环取代了该问题，其中权重移动得足够慢，以便决策变量能够跟踪它们。在快尺度上，决策变量对熵参考点标量化进行下降：一种平滑的切比雪夫……（摘要被截断）

    arXiv:2612.26415v1 Announce Type: cross  Abstract: Many problems in science and engineering require minimising several conflicting objectives at once. Where gradients are available, as in multi-task learning, preference alignment and adjoint-based design, scalarisation reduces the vector problem to a family of weighted sub-problems that gradient methods can solve. The difficulty then moves to the weights: the distribution that spreads solutions evenly over the Pareto front is induced by a solution map that is non-injective and often discontinuous. We propose TWARD (Two-time-scale Weight Adaptation and Repulsion Descent), a gradient-based method for multi-objective optimisation. Placing the weights so that their solutions cover the front is a bilevel problem. Two time scales replace it with one loop, in which the weights move slowly enough for the decision variables to track them. On the fast scale, the decision variables descend an entropic reference-point scalarisation: a smoothed Tch
    
[^13]: 前瞻一行：表格基础模型中的后验不确定性

    Looking One Row Ahead: Posterior Uncertainty within Tabular Foundation Models

    [https://arxiv.org/abs/2612.26375](https://arxiv.org/abs/2612.26375)

    该论文提出只需“前瞻一行”即可从表格基础模型中直接、精确且快速地获得后验协方差（不确定性），无需逐行预测重采样，也无需额外训练。

    

    鞅后验用一种对总体未观测部分进行插补的预测规则取代了贝叶斯推断中的先验和似然，而表格基础模型（TFM）正是针对小型表格的强大预测规则。然而，使用 TFM 进行预测重采样时，每插补一行都需要一次网络调用，每次后验计算需要数分钟。实际上，TFM 自身已经“知道”其不确定性有多大，只需以正确的方式向它提问。我们证明，仅需前瞻一行即可获得回归函数的前两阶矩，而回归系数正是通过这些矩依赖于总体。对于一致的预测规则，前瞻方法能精确给出后验协方差，并且对 TFM 的漂移具有鲁棒性。我们的方法无需额外训练，适用于任何非复制型 TFM，且速度极快。此外，一种额外的回看机制通过观察省略某些行时后验中心的移动幅度来校正后验的宽度。

    arXiv:2612.26375v1 Announce Type: cross  Abstract: Martingale posteriors replace the prior and likelihood of Bayesian inference by a predictive rule that imputes the unobserved part of the population, and tabular foundation models (TFMs) are strong predictive rules for small tables. Predictive resampling with a TFM, however, needs one network call per imputed row and takes minutes per posterior. Yet the TFM already knows how uncertain it is. One only has to ask it the right way. We show that looking one row ahead suffices for the first two moments of the regression function, through which regression coefficients depend on the population. For a coherent predictive rule, the look-ahead yields the posterior covariance exactly. Against a TFM's drift, it is robust. Our method needs no extra training, applies to any non-copying TFM, and is fast. An additional look-back corrects the width of the posterior by observing how far the center moves when rows are left out, and the covariance is wide
    
[^14]: 不可分解测试效用与总体效用的在线最大化

    Online Maximization of Non-Decomposable Test and Population Utilities

    [https://arxiv.org/abs/2612.26310](https://arxiv.org/abs/2612.26310)

    该论文提出一个统一协议，将优化不可分解分类度量（如 Jaccard 指数和 F 度量）的期望测试效用（ETU）与总体效用（PU）两个框架连接起来，并证明对于光滑凹效用，ETU 基准在期望上受 PU 比较器控制，且具有小在线悔值的算法可通过在线到批转换获得 PU 保证。

    

    我们研究针对分类度量的序列学习问题，这些度量在样本之间不可分解，且是混淆矩阵的一般函数，例如 Jaccard 指数和 $F$ 度量。学习者依次观察样本、做出不可撤销的预测，并由最终的经验性能指标进行评估，从而形成一个在线悔值目标。在观察完整个序列之后，学习者还需返回一个供未来总体使用的分类器，从而形成一个总体悔值目标。这一统一协议连接了优化不可分解度量的两个核心框架：期望测试效用与总体效用。对于混淆矩阵的光滑凹效用函数，我们证明在期望意义上 ETU 基准可由总体的 PU 比较器所控制，并且具有较小在线悔值的算法通过在线到批的转换也能获得 PU 保证。随后我们转向非凹线性……（摘要在此处截断）

    arXiv:2612.26310v1 Announce Type: new  Abstract: We study sequential learning for classification metrics that are non-decomposable across instances and are general functions of the confusion matrix, such as the Jaccard index and the $F$-measure. The learner observes instances sequentially, makes irrevocable predictions, and is evaluated by the final empirical performance metric, leading to an online-regret objective. After observing the sequence, the learner also returns a classifier for future population use, leading to a population-regret objective. This single protocol connects two central frameworks for optimizing non-decomposable metrics: Expected Test Utility (ETU) and Population Utility (PU). For smooth concave utilities of the confusion matrix, we show that the ETU benchmark is controlled, in expectation, by the population PU comparator, and that an algorithm with small online regret also yields PU guarantees by an online-to-batch conversion. We then turn to non-concave linear-
    
[^15]: SP-LoRA：面向稳定-可塑性的基于LoRA持续学习的功能子空间分解

    SP-LoRA: Functional Subspace Decomposition for Stable-Plastic LoRA-based Continual Learning

    [https://arxiv.org/abs/2612.26269](https://arxiv.org/abs/2612.26269)

    论文提出SP-LoRA，通过功能子空间分解区分共享可迁移知识与任务特定适应方向，将基于LoRA持续学习的稳定性-可塑性困境重新界定为一个子空间分配问题。

    

    持续学习（CL）旨在使模型适应不断演变的任务，同时保留先前获得的知识。随着参数高效微调（PEFT）的兴起，低秩适应（LoRA）已成为对大型预训练模型进行持续适应的一种有前景的方法。然而，现有的基于LoRA的持续学习方法主要遵循隔离范式，即将任务更新相互分离以减少干扰。在这项工作中，我们证明这种隔离策略忽视了LoRA更新方向的功能性角色：共享子空间可以编码对未来任务有益的可迁移知识，而隔离的方向可能提供不足的适应能力。因此，基于LoRA的持续学习中的稳定性-可塑性困境不仅仅是一个优化问题，而本质上是一个子空间分配问题。受这一观察的启发，我们从特征子空间投影的角度重新审视LoRA，并提出了

    arXiv:2612.26269v1 Announce Type: cross  Abstract: Continual learning (CL) aims to adapt models to evolving tasks while preserving previously acquired knowledge. With the emergence of parameter-efficient fine-tuning (PEFT), Low-Rank Adaptation (LoRA) has become a promising approach for continual adaptation of large pretrained models. However, existing LoRA-based CL methods predominantly follow an isolation paradigm, where task updates are separated to reduce interference. In this work, we show that such an isolation strategy overlooks the functional roles of LoRA update directions: shared subspaces can encode transferable knowledge beneficial for future tasks, while isolated directions may provide insufficient adaptation capacity. Therefore, the stability--plasticity dilemma in LoRA-based CL is not merely an optimization issue, but fundamentally a subspace allocation problem. Motivated by this observation, we revisit LoRA from the perspective of feature-subspace projection and propose 
    
[^16]: Grokking（顿悟）现象的几何起源：通过主动结构重组加速泛化

    The Geometric Origin of Grokking: Accelerating Generalization via Active Structural Reorganization

    [https://arxiv.org/abs/2612.26251](https://arxiv.org/abs/2612.26251)

    本文通过机制分析揭示grokking现象源于词元表示向明确几何结构的角度重组，并提出R2G损失通过结构性排斥主动重塑表示流形，从而在算法和语言任务中有效加速模型泛化。

    

    Grokking（顿悟）现象——即模型在过拟合训练数据很久之后突然获得泛化能力的现象——仍然是神经网络动力学中一个令人困惑的挑战。通过机制分析，我们发现这一转变从根本上是由词元表示的结构性重组驱动的，grokking的发生意味着表示向一种明确定义的几何结构转变，并揭示了模型对数据双重特性的独特理解。基于这些几何洞察，我们提出了R2G（Repel-to-Grokking）损失函数，这是一种通过施加结构性排斥来主动重塑表示流形的干预方法。R2G的多功能性在算法任务和语言任务中均得到了实证验证，同时我们的理论分析和消融研究共同证明，角度重组是grokking的主要驱动力。我们的工作为grokking的演化提供了一个新颖的机制视角，并提供了一个有用的……

    arXiv:2612.26251v1 Announce Type: new  Abstract: Grokking, the phenomenon where models suddenly generalize long after overfitting training data, remains a puzzling challenge in neural network dynamics. Through mechanistic analysis, we find that this transition is fundamentally driven by a structural reorganization of token representations, with the onset of grokking entailing a shift toward a well-defined geometry, and reveal the model's distinct understanding of data's dual characteristics. Building on these geometric insights, we propose R2G (Repel-to-Grokking) Loss, an active intervention that reshapes the representation manifold by enforcing structural repulsion. The versatility of R2G is empirically validated in both algorithmic and linguistic tasks, while our theoretical analysis and ablation studies jointly demonstrate that angular reorganization is the primary driver of grokking. Our work offers a novel mechanistic perspective on the evolution of grokking and provides a useful 
    
[^17]: 条件扩散模型中的噪声控制：理论最优结构、平滑调度与实验验证

    Noise Control in Conditional Diffusion Models: Theoretical Optimal Structure, Smoothed Schedules, and Experimental Validation

    [https://arxiv.org/abs/2612.26144](https://arxiv.org/abs/2612.26144)

    该论文基于庞特里亚金最大值原理推导出条件扩散模型噪声调度的最优bang-bang结构，并将其平滑化为可实际实现的连续调度方案，从而有效控制近似条件引导误差的传播。

    

    本文研究了条件扩散模型中由近似条件引导所引起的误差在噪声调度下的传播方式。假设无条件分数是精确的，我们通过一个可优化的终端值常微分方程（ODE）对相对熵误差进行上界估计。随后，庞特里亚金最大值原理（PMP）表明，在总噪声预算和幅度约束下，简化问题的正则极小值点在切换函数非零处均呈bang-bang（开关式）结构；要使bang-bang结论几乎处处成立，则要求切换函数的零点集测度为零。我们进一步归纳了由常见引导方法启发的六类似然代理族，在线性高斯模型中显式计算了评估系数和切换函数，并将硬性的bang-bang规则平滑化为可在实践中实现的连续噪声调度。数值实验表明，固定脉冲规则生成的……（原文摘要在此处截断）

    arXiv:2612.26144v1 Announce Type: cross  Abstract: This paper studies how the error induced by approximate conditional guidance propagates under noise scheduling in conditional diffusion models. Assuming an exact unconditional score, we upper-bound the relative-entropy error by a terminal-value ordinary differential equation (ODE) whose solution can be optimized. Pontryagin's maximum principle (PMP) then shows that, under a total noise budget and an amplitude constraint, normal minimizers of the simplified problem are bang-bang wherever the switching function is nonzero; a bang-bang conclusion almost everywhere requires its zero set to have measure zero. We further organize six likelihood-proxy families motivated by common guidance methods, compute the evaluation coefficients and switching functions explicitly in linear-Gaussian models, and smooth the hard bang-bang rule into continuous schedules that can be implemented in practice. Numerical experiments show that fixed pulse rules gen
    
[^18]: 延迟反馈下自演化智能体中符号规则的序贯准入与预测性参与

    Sequential Admission and Predictive Participation of Symbolic Rules in Self-Evolving Agents under Delayed Feedback

    [https://arxiv.org/abs/2612.26143](https://arxiv.org/abs/2612.26143)

    提出Martingale-CEGAR框架，在收益标签延迟结算的约束下，将可逆试用期权重与正式准入解耦，并通过严格的FDR控制实现自演化智能体中符号规则的序贯准入与参与度管理。

    

    当一个自演化预测智能体提出一条新的符号规则时，用于验证该规则的持有期收益标签尚未结算。那么该规则应何时被正式准入？在考察期内它又允许多大程度的预测参与？我们提出Martingale-CEGAR方法，将可逆的试用期权重与正式的结构性承诺解耦。候选规则在与最小因果结算滞后相匹配的交错子流上累积证据，每日锁定，并在五日决策边界处正式提交。绝对准入检验（CalAbs）测试横截面排序能力；同流联合准入检验（CalIUT）进一步要求在同一子流和同一步骤上相对于父规则取得配对排序增益。在对手动有效得分的显式条件零假设下，我们在任意预先指定的时间和资产上，为在线正式晋升的FDR（以及时间一致的上确界SupFDR）和真零假设影子权重比的期望提供了上界。在基于CSI（中证指数）的历史回放中（摘要在此处截断）……

    arXiv:2612.26143v1 Announce Type: cross  Abstract: When a self-evolving forecasting agent proposes a new symbolic rule, the holding-period return labels required to validate it have not yet settled. When should the rule be formally admitted, and how much may it participate during probation? We propose Martingale-CEGAR, decoupling reversible probationary weight from formal structural commitment. Candidates accumulate evidence across interleaved substreams matching the minimum causal settlement lag, latch daily, and commit at five-day decision boundaries. Absolute admission (CalAbs) tests cross-sectional ranking skill; same-stream joint admission (CalIUT) further requires paired rank gain over the parent on the same substream and step. Under explicit conditional-null assumptions on realized effective scores, we bound both online formal-promotion FDR (and time-uniform SupFDR) and the expected true-null shadow weight ratio at any pre-specified time and asset.   In historical replays on CSI
    
[^19]: 有向图笛卡尔积上的多维图傅里叶变换

    Multi-Dimensional Graph Fourier Transform on the Cartesian Product of Directed Graphs

    [https://arxiv.org/abs/2612.26069](https://arxiv.org/abs/2612.26069)

    本文提出了针对有向图笛卡尔积上信号的多维图傅里叶变换，利用厄米特拉普拉斯矩阵与笛卡尔积图的代数结构，实现了能够捕捉各因子图方向频率特征的多维谱表示，并支持高效的谱分析与滤波。

    

    本文针对定义在有向图笛卡尔积上的信号发展了多维图傅里叶变换（GFT）。这类信号出现在众多实际应用中，包括视频数据、传感器时间序列、交通网络、推荐系统和气候数据等。与传统的仅提供一维（有时为多值）谱表示的图傅里叶变换不同，所提出的变换能够产生多维频率表示，捕捉沿每个因子图方向上的频率特征。通过采用厄米特拉普拉斯矩阵、厄米特随机游走拉普拉斯矩阵以及笛卡尔积图的代数结构，所提出的框架有助于实现高效的谱分析、滤波，以及基于SVD的图傅里叶变换与基于厄米特拉普拉斯的图傅里叶变换之间的对比研究。

    arXiv:2612.26069v1 Announce Type: new  Abstract: This paper develops multidimensional Graph Fourier Transforms (GFTs) for signals defined on the cartesian product of directed graphs. Such signals arise in numerous real-world applications, including video data, sensor time series, traffic networks, recommendation systems, and climate data. Unlike conventional GFTs, which provide one-dimensional and sometimes multivalued spectral representations, the proposed transforms yield multidimensional frequency representations that capture directional frequency characteristics along each factor graph. By employing the Hermitian Laplacian, Hermitian random walk Laplacian, and the algebraic structure of Cartesian product graphs, the proposed framework facilitates efficient spectral analysis, filtering, and comparative studies between SVD-based GFTs and Hermitian Laplacian-based GFTs for graph signals.
    
[^20]: 超越稳定性：无限深度Transformer中注意力到MLP的交互作用

    Beyond Stability: Attention-to-MLP Interaction in Infinite-Depth Transformers

    [https://arxiv.org/abs/2612.26055](https://arxiv.org/abs/2612.26055)

    该论文揭示了用于稳定残差的深度缩放会使Transformer中注意力到MLP的交互随深度消失，并通过联合控制表示矩与权重复用响应，提出了使交互系数在无限深度下保持一阶量的充分稳定性条件。

    

    标准的Transformer块会将注意力输出传递给MLP。然而，我们发现用于稳定残差累积的深度缩放会使这种交互作用随深度增加而消失，即使架构在计算上仍保持顺序性。我们在Depth-μP和CompleteP残差缩放方案下，从初始化和训练过程（一次梯度下降更新）两方面研究了这一效应。通过联合控制表示矩和权重复用响应，我们识别出充分的稳定性条件，在这些条件下交互系数可以保持为一阶量（order one）且独立于残差缩放。因此，随着深度增加，累积的交互作用可以保持为一阶量。相比之下，在标准的绑定选择下，累积交互作用会以Depth-μP的 $O(L^{-1/2})$ 和CompleteP的 $O(L^{-1})$ 速率衰减，其中 $L$ 为模型深度。与分析一致，实验结果支持所预测的深度变化趋势。

    arXiv:2612.26055v1 Announce Type: new  Abstract: Standard Transformer blocks pass the attention output to the MLP. However, we find that the depth scaling used to stabilize residual accumulation can make this interaction vanish as depth increases, even though the architecture remains computationally sequential. We study this effect under Depth-$\mu$P and CompleteP residual scalings at initialization and during training (one gradient-descent update). By jointly controlling representation moments and weight-reuse responses, we identify sufficient stability conditions under which the interaction coefficient can remain order one independently of residual scaling. As a result, the accumulated interaction can remain order one as depth increases. By contrast, under the standard tied choice, the accumulated interaction decays as $O(L^{-1/2})$ for Depth-$\mu$P and $O(L^{-1})$ for CompleteP, where $L$ is the model depth. Consistent with this analysis, experiments support the predicted depth tren
    
[^21]: 基于获胜概率的最优臂识别

    Best Arm Identification via Winner Probability

    [https://arxiv.org/abs/2612.25988](https://arxiv.org/abs/2612.25988)

    本文针对多臂老虎机中基于获胜概率定义的固定置信度最优臂识别问题，提出了Track-and-Stop-P算法，通过局部Fisher近似分配样本并利用KL投影认证下界实现停止，其样本量上界首项达到了信息论下界所对应的精确信息率。

    

    我们研究多臂老虎机中的固定置信度最优臂识别（BAI）问题，其中最优臂是指在每次比较中每臂各抽取一次时最有可能产生最大奖励的臂。改变一个很少获胜的臂的分布可能会颠倒领先臂之间的排名。我们为该任务推导了期望样本量的下界，并利用相关的信息率设计了适用于紧参数集正则指数族奖励分布的Track-and-Stop-P算法。该算法使用局部Fisher近似来分配样本，并使用完全Kullback–Leibler投影的认证下界来决定停止。在正则性条件下，该算法几乎必然停止，并以至少 $1-\delta$ 的概率识别出最优臂。当 $\delta$ 趋于零时，其几乎必然的样本量上界的首项为 $\log(1/\delta)$ 除以局部Fisher分配所达到的精确信息率。

    arXiv:2612.25988v1 Announce Type: new  Abstract: We study fixed-confidence best-arm identification (BAI) in multi-armed bandits, where the best arm is the one most likely to yield the largest reward in a comparison with one draw per arm. Changing the distribution of an arm that rarely wins can reverse the ranking of the leading arms. We derive a lower bound on the expected sample size for this task and use the associated information rate to design Track-and-Stop-P for reward distributions in regular exponential families with compact parameter sets. The algorithm allocates samples using a local Fisher approximation and stops using a certified lower bound on the full Kullback--Leibler projection. Under regularity conditions, it stops almost surely and identifies the best arm with probability at least $1-\delta$. As $\delta$ tends to zero, its almost-sure sample-size upper bound has leading term $\log(1/\delta)$ divided by the exact information rate attained by the local Fisher allocation
    
[^22]: 残差网络中的噪声预热与置信度校准

    Noise Warm-up and Confidence Calibration in Residual Networks

    [https://arxiv.org/abs/2612.25978](https://arxiv.org/abs/2612.25978)

    该论文通过理论分析证明，噪声预热虽能改善监督训练后的校准，但直接重缩放初始输出头可带来更大的校准增益，且在匹配均值和协方差时，高斯、均匀和 Rademacher 三种噪声分布会诱导出相同的首阶收缩效应。

    

    噪声预热可以改善监督训练后的模型校准，但直接对初始输出头进行重缩放则可能带来更大的增益。我们研究了由总体梯度流训练的有限残差网络，首先在具有均匀类别目标的噪声上进行训练，然后再进行任务训练。在局部平滑性条件下，我们在一个有界、中心化、行可交换且具有各向同性二阶矩的随机输出头的尺度上，对期望校准误差进行了展开。在二阶项中，输出头收缩与表示位移的贡献是相互分离的。在一个以零分支输出矩阵和缩放恒等内层映射初始化的 tanh 网络中，具有匹配均值和协方差的高斯分布、均匀分布以及 Rademacher 乘积律会诱导出相同的首阶收缩。在假设任务支撑集紧凑、分数与后验边际均匀以及存在正特征信号的条件下，对于较小的激活尺度、较短的监督时间以及足够小的输出头，这三种预热方法都能降低期望误

    arXiv:2612.25978v1 Announce Type: new  Abstract: Noise warm-up can improve calibration after supervised training, yet directly rescaling the initial output head can yield a larger gain. We study finite residual networks trained by population gradient flow, first on noise with uniform class targets and then on the task. Under local smoothness, we expand the expected calibration error in the scale of a bounded, centered, row-exchangeable random head with isotropic second moment. At second order, head contraction and representation displacement contribute separately. In a tanh network initialized with zero branch output matrices and scaled identity inner maps, Gaussian, uniform and Rademacher product laws with matching means and covariances induce the same leading contraction. Assume compact task support, uniform score and posterior margins and a positive feature signal. For a small activation scale, short supervised time and sufficiently small head, all three warm-ups reduce expected err
    
[^23]: 用于回归函数相等性检验的Neyman正交核检验及其对因果推断的启示

    Neyman-Orthogonal Kernel Tests for Equality of Regression Functions with Implications for Causal Inference

    [https://arxiv.org/abs/2612.25940](https://arxiv.org/abs/2612.25940)

    提出一种基于Neyman正交伪残差的再生核希尔伯特空间检验方法，可在无需样本分割的情况下检验两个不同协变量分布总体间回归函数的相等性，并保证有限样本校准有效性，对因果推断具有重要意义。

    

    我们研究在两个具有不同协变量分布的总体之间检验回归函数相等性的问题，其中回归函数由灵活的机器学习方法估计。我们通过将混合结果回归和总体指示变量回归得到的残差相乘来构造伪残差。在严格重叠条件下，伪残差的条件均值可以识别回归差异，而Neyman正交性消除了干扰参数估计带来的第一类总体偏差。我们将该条件均值嵌入再生核希尔伯特空间中以定义Neyman正交的回归差异度量，并使用高斯乘子自助法对检验进行校准。我们建立了有限样本校准界，将高斯近似误差、干扰参数估计误差和协方差估计误差分离开来。我们的结果给出了无需样本分割即可进行有效且具有统计功效的推断的条件。在固定的高斯回归模型中，我们的检验达到了（原文在此处截断）。

    arXiv:2612.25940v1 Announce Type: cross  Abstract: We study testing equality of regression functions across two populations with different covariate distributions, where the regression functions are estimated by flexible machine learning. We construct pseudo-residuals by multiplying residuals from the pooled outcome and population-indicator regressions. Under strict overlap, their conditional mean identifies the regression contrast, while Neyman orthogonality removes first-order population bias from nuisance estimation. We embed this conditional mean in a reproducing kernel Hilbert space to define the Neyman-orthogonal regression discrepancy, and calibrate the test using a Gaussian multiplier bootstrap. We establish a finite-sample calibration bound separating oracle Gaussian approximation, nuisance estimation and covariance estimation errors. Our result gives conditions for valid and powerful inference without sample splitting. In a fixed Gaussian regression model, our test attains th
    
[^24]: 每种恰当损失下U-校准的近最优遗憾

    Near-Optimal Regret in U-Calibration for Every Proper Loss

    [https://arxiv.org/abs/2612.25866](https://arxiv.org/abs/2612.25866)

    本文提出了一个能在U-校准中对每种恰当损失都实现近最优遗憾的单一算法，为“是否存在对所有恰当损失均达到极小极大最优遗憾的算法”这一核心问题取得了重大进展。

    

    U-校准研究这样一类在线预测算法：其预测可被任何未知的下游智能体所消费，并能同时对所有恰当损失函数保证次线性遗憾。尽管最初的U-校准算法对每个有界恰当损失都能实现 O(√T) 的遗憾（在 T 轮之后），且这对该损失类别而言已是最坏情形最优，但近期工作开发了新的算法，能够同时适应“简单”损失，对诸如平方损失等平滑损失给出最优的 O(log T) 遗憾。然而，一个核心问题仍然存在：是否存在单一算法能够对每个恰当损失 ℓ 都达到极小极大最优遗憾？在思考这个问题时，人们很快会遭遇一个主要障碍：文献中甚至尚未知晓任意损失的极小极大遗憾率！在这项工作中，我们在回答该问题上取得了重大进展。具体而言，我们提出了一个单一算法，它模拟……（摘要原文在此处截断）

    arXiv:2612.25866v1 Announce Type: cross  Abstract: U-calibration studies online forecasting algorithms whose predictions can be consumed by any unknown downstream agent, guaranteeing sublinear regret simultaneously for all proper loss functions. While initial U-calibration algorithms achieve $O(\sqrt T)$ regret (after $T$ rounds) for every bounded proper loss, which is worst-case optimal for the class, recent work developed new algorithms which also simultaneously adapt to easy losses, giving the optimal $O(\log T)$ regret for smooth losses such as squared loss. A central question remains, however: is it possible for a single algorithm to achieve the minimax optimal regret for every proper loss $\ell$? Upon contemplating this question, one quickly encounters a major hurdle: the minimax regret rate for an arbitrary loss is not even known in the literature!   In this work, we make significant progress towards answering this question. Specifically, we propose a single algorithm which simu
    
[^25]: 面向对比与排序目标的共享表示学习：总体目标与极小极大最优迁移

    Shared Representation Learning for Contrastive and Ranking Objectives: Population Targets and Minimax-Optimal Transfer

    [https://arxiv.org/abs/2612.25860](https://arxiv.org/abs/2612.25860)

    本文刻画了对比学习与排序学习目标所诱导的总体排序可能不一致，因此单纯增加无排序标注的对比数据无法消除C指数差距，但其仍可通过共享表示以极小极大最优的方式迁移，用于学习排序所需的特征。

    

    对比学习通过比较正样本与负样本学习表示，已取得巨大成功。在许多应用中，正样本之间还存在相关性的排序关系，这促使了融合排序信息的对比学习方法的出现。然而，排序信息可能仅对训练数据中一小部分可用，这就引出了一个互补性问题：对剩余数据进行对比学习能否以及如何改善排序性能。在本文中，我们首先刻画了由这两个目标诱导的总体排序，并证明即使两个总体得分共享相同的底层特征，二者也未必一致。因此，仅增加对比训练数据的数量并不一定能消除C指数差距。另一方面，我们证明此类数据对于学习排序所需的特征仍然有用。基于这一见解，我们提出……（摘要在此处截断）

    arXiv:2612.25860v1 Announce Type: cross  Abstract: Contrastive learning has been successful in learning representations by comparing positive and negative samples. In many applications, positive samples also exhibit an order of relevance, which motivates contrastive learning methods that incorporate ranking information. However, ranking information may be available for only a small fraction of the training data, raising the complementary question of whether and how contrastive learning on the remaining data can improve ranking performance. In this paper, we first characterize the population orderings induced by the two objectives and show that they need not agree, even when the two population scores share the same underlying features. Consequently, increasing the amount of contrastive training data alone cannot necessarily eliminate the C-index gap. On the other hand, we show that such data can still be useful for learning the features needed for ranking. Based on this insight, we prop
    
[^26]: 避免共形库存规划中的重复优化

    Avoiding Repeated Optimization in Conformal Inventory Planning

    [https://arxiv.org/abs/2612.25839](https://arxiv.org/abs/2612.25839)

    本文形式化了共形库存规划中因有限校准池而产生的计算冗余，提出 Endpoint 与 Rank-first 两种分组复用方法，并通过标签特定权重、数值排除界限和逐位相等检查等认证机制，在保证决策与成本完全不变的前提下避免重复优化。

    

    为库存规划选择非对称共形区间在计算上可能是冗余的：有限的校准池会将许多名义尾部分配映射到相同的残差秩、区间路径，并最终映射到相同的控制器输入。我们形式化了何时可以在不改变原始有限网格选择的情况下复用这种冗余。Endpoint 方法在区间路径构造完成之后对候选进行分组，而 Rank-first 方法则在构造代表性端点之前先对完整的残差秩路径进行分组。两种方法都不把仅区间匹配视为充分条件；只有在完整的控制器输入全部一致之后才会共享 rollout（推演），从而在确定性控制下保持决策与成本不变。我们进一步通过标签特定权重、数值排除界限以及逐位相等检查来认证广义区间得分（GIS）选择，从而保留最小值、每一个最小化标签以及规定的平局决胜获胜者。

    arXiv:2612.25839v1 Announce Type: new  Abstract: Selecting an asymmetric conformal interval for inventory planning can be computationally redundant: a finite calibration pool maps many nominal tail allocations to the same residual ranks, interval paths, and ultimately controller inputs. We formalize when that redundancy can be reused without changing the original finite-grid selection. Endpoint groups candidates after their interval paths are constructed, whereas Rank-first groups complete residual-rank paths before constructing representative endpoints. Neither method treats matching intervals alone as sufficient; a rollout is shared only after the complete controller inputs agree, which preserves decisions and costs under deterministic control. We further certify generalized interval score (GIS) selection with label-specific weights, numerical exclusion bounds, and bitwise equality checks, thereby retaining the minimum, every minimizing label, and the prescribed tie-breaking winner u
    
[^27]: 从不完整收益矩阵中学习鲁棒分配

    Learning Robust Allocations from Incomplete Payoff Matrices

    [https://arxiv.org/abs/2612.25824](https://arxiv.org/abs/2612.25824)

    提出了一种从不完整且含噪的行动-情景收益矩阵中学习鲁棒资源分配的方法，通过学习共同行动子空间汇集跨行动的评估信息，并给出了匹配未投影估计的有限样本遗憾界以及在低秩分配问题上的极小极大最优性。

    

    组织在尚未知晓决定收益的情景之前，就需要在各行动之间分配资源。鲁棒分配旨在情景分布的模糊集合上最大化最坏情况下的期望收益。我们研究如何从行动-情景收益矩阵的不完整且含噪的观测中学习这样的分配。我们的方法学习一个共同的行动子空间，以便在多个行动之间汇集评估信息。为了选择投影秩，我们使用通过重采样校准的阈值来比较不同投影秩下的收益估计，包括未投影的估计。我们的有限样本遗憾界在相差一个普适常数的情况下与未投影的界相匹配，并且在能够准确估计低维行动子空间时可以得到改进。模糊集合通过两个复杂度度量进入分析，我们针对常见类别给出了这两个度量的上界。对于一类低秩分配问题，该过程在对数因子意义下是极小极大最优的。

    arXiv:2612.25824v1 Announce Type: cross  Abstract: Organizations allocate resources among actions before knowing the scenario that determines their payoffs. A robust allocation maximizes the worst-case expected payoff over an ambiguity set of scenario distributions. We study how to learn such an allocation from incomplete and noisy observations of the action-scenario payoff matrix. Our procedure learns a common action subspace to pool evaluations across actions. To select the projection rank, we compare payoff estimates across different projection ranks, including the unprojected estimate, using thresholds calibrated by resampling. Our finite-sample regret bound matches the unprojected bound up to a universal constant and can improve when a low-dimensional action subspace can be estimated accurately. The ambiguity set enters through two complexity measures, which we bound for common classes. The procedure is minimax optimal up to logarithmic factors for a class of low-rank allocation p
    
[^28]: 一种用于平滑度正则化非参数回归的稳定算法

    A stable algorithm for smoothness-regularized non-parametric regression

    [https://arxiv.org/abs/2612.25804](https://arxiv.org/abs/2612.25804)

    本文对基于卡尔曼滤波的平滑样条求解方法进行了现代化扩展，使其能处理更广泛的数据结构、损失函数和稀疏性惩罚，并证明标准线性系统求解器在此类问题上数值不稳定，而所提算法则保持稳定。

    

    平滑样条是非参数回归中一种自然而便捷的方法。利用表示定理，以积分平方导数对平滑度进行惩罚的无穷维优化问题可以简化为有限维问题。此外，该解可通过求解线性系统以闭式形式计算得到。先前的工作提出使用卡尔曼滤波类型的算法作为直接求解线性系统的替代方案。在这项工作中，我们从几个方向对这一方法进行了现代化改进。首先，我们拓宽了可以用该方法求解的问题类别，涵盖了简单路径之外的其他数据结构、平方误差之外的其他损失函数，以及诱导稀疏性的惩罚项而不再局限于平方L2范数。其次，我们证明了标准线性系统求解器在这类问题上可能极不稳定，而我们的卡尔曼滤波实现……（摘要截断）

    arXiv:2612.25804v1 Announce Type: cross  Abstract: Smoothing splines are a natural and convenient method for nonparametric regression. Using the representer theorem, the infinite-dimensional optimization problem that penalizes smoothness with respect to integrated squared derivatives, can be reduced to a finite-dimensional problem. Furthermore, the solution is then computable in closed form by solving a linear system. Previous work has suggested using a Kalman-filter-type algorithm as an alternative to the direct solution of the linear system. In this work, we modernize this approach in a few directions. First, we broaden the class of problems that can be solved in this way, encompassing additional data structures beyond simple paths, alternative loss functions beyond squared error, and sparsity-inducing penalties rather than only squared $L^2$. Second, we demonstrate that the standard linear system solvers can be highly unstable on these problems, and that our Kalman filter implementa
    
[^29]: 面向空间决策的强化学习：地理信息科学中的方法论差距与研究议程

    Reinforcement Learning for Spatial Decision Making: Methodological Gaps in GIScience and a Research Agenda

    [https://arxiv.org/abs/2612.25789](https://arxiv.org/abs/2612.25789)

    该综述在统一的马尔可夫决策过程框架下梳理了多学科的空间强化学习研究，识别出空间状态表示、奖励设定、地理分布偏移评估、安全部署、跨区域泛化与仿真到现实迁移六大方法论差距，并通过可复现模拟加以说明，为地理信息科学提出研究议程。

    

    强化学习（RL）越来越多地被应用于空间决策，包括导航、协调、传感器布置和资源分配，但其评估实践仍不完善。本范围综述在统一的马尔可夫决策过程框架内，综合了计算机科学、机器人学、生态学、保护生物学、水资源管理、林业、交通运输以及地理信息科学等领域的空间强化学习研究。我们识别出六个方法论差距：空间状态表示、奖励规范设定、地理分布偏移下的评估、面向安全的部署、跨地理区域的泛化能力，以及从仿真到现实的迁移。四个小型且可复现的模拟实验（每个包含30个独立随机种子）对这些差距进行了说明；这些实验仅具教学性质，并非用于对方法进行排名。在其中一项实验中，在学习算法保持不变的情况下，将另一个智能体的位置加入状态表示后，单车道走廊场景中双智能体的任务成功率从0%提升至97%；在另一项实验中……

    arXiv:2612.25789v1 Announce Type: new  Abstract: Reinforcement learning (RL) is increasingly used for spatial decision-making, including navigation, coordination, sensor placement, and resource allocation, but evaluation practices remain underdeveloped. This scoping review synthesises spatial RL research across computer science, robotics, ecology, conservation, water management, forestry, transportation, and GIScience within a common Markov decision process framework. We identify six methodological gaps: spatial state representation, reward specification, evaluation under geographic distribution shift, safety-aware deployment, cross-geography generalisation, and simulation-to-reality transfer. Four small, reproducible simulations (30 independent seeds each) illustrate these gaps; they are didactic and do not rank methods. In one, with the learning algorithm fixed, adding the other agent's position to the state increased two-agent success in a one-lane corridor from 0% to 97%; in anothe
    
[^30]: 似然无关贝叶斯回归模型中的稳健迁移学习

    Robust Transfer Learning in Likelihood Agnostic Bayesian Regression Models

    [https://arxiv.org/abs/2612.25706](https://arxiv.org/abs/2612.25706)

    该论文提出了SSTL框架，一种似然无关的贝叶斯迁移学习方法，通过离散尖峰-厚板先验与通用蒙特卡洛算法，在高维回归（包括删失结果情形）中实现比单研究方法更快的收缩速率和更小的信号检测能力，同时统一了不同结果模型下的计算流程。

    

    迁移学习（TL）是一种流行的技术，用于利用辅助源研究中的信息来改进目标总体的推断。然而，估计精度的提升并不一定会转化为不确定性量化的改善。此外，现有的高维迁移学习回归方法通常需要针对不同的结果模型采用不同的计算程序。我们提出了尖峰-厚板迁移学习（SSTL），这是一个面向高维回归的似然无关贝叶斯迁移学习框架。利用潜在高斯表示，我们构建了灵活的离散尖峰-厚板先验，并开发了一种通用的蒙特卡洛后验推断算法，该算法对广泛的结果分布类型都能实现指数级快速收敛。在理论方面，我们证明了在可能存在删失结果的情况下，当存在至少（一个信息性源研究时），SSTL相比单研究方法能够实现更快的收缩速率，并能检测到更小的信号。

    arXiv:2612.25706v1 Announce Type: cross  Abstract: Transfer learning (TL) is a popular technique for leveraging information from auxiliary source studies to improve inference in a target population. However, gains in estimation accuracy do not necessarily translate to improved uncertainty quantification. Moreover, existing high-dimensional TL regression methods typically require separate computational procedures for different outcome models. We propose Spike-and-Slab Transfer Learning (SSTL), a likelihood-agnostic Bayesian TL framework for high-dimensional regression. Using a latent Gaussian representation, we construct flexible discrete spike-and-slab priors and develop a general-purpose Monte Carlo algorithm for posterior inference that converges exponentially fast for a broad range of outcome distributions. Theoretically, we show that under potentially censored outcomes, SSTL achieves faster contraction rates and detects smaller signals than single-study methods when there is at lea
    
[^31]: 基于条件扩散先验变分自编码器的属性感知分子表示学习用于逆向分子设计

    Property-Aware Molecular Representation Learning for Inverse Molecular Design via Conditional Diffusion Prior VAEs

    [https://arxiv.org/abs/2612.25694](https://arxiv.org/abs/2612.25694)

    提出条件扩散先验变分自编码器（CDP-VAE），用属性条件化扩散先验替代高斯先验并联合优化编码器、解码器与条件先验，使分子潜在表示学习具备属性感知能力，从而提升逆向分子设计的效果。

    

    使用分子生成模型的逆向分子设计旨在生成具有期望分子性质的分子结构。尽管现有的基于潜在表示的分子生成模型将目标性质信息纳入条件生成过程中，但将目标性质纳入潜在表示学习本身的有效性仍在很大程度上未被探索。本文通过引入条件扩散先验变分自编码器（CDP-VAE），研究了属性感知的分子潜在表示学习在逆向分子设计中的有效性。CDP-VAE 用属性条件化的扩散先验替代传统的高斯先验，并联合优化编码器、解码器和条件先验，从而促使潜在表示捕捉分子结构中与性质相关的信息。通过与传统的条件生成模型以及……

    arXiv:2612.25694v1 Announce Type: new  Abstract: Inverse molecular design using molecular generative models aims to generate molecular structures with desired molecular properties. Although existing molecular generative models through latent representation incorporate target property information into conditional generation, the effectiveness of incorporating the target property into latent representation learning remains largely unexplored. Here, we investigate the effectiveness of property-aware molecular latent representation learning for inverse molecular design by introducing a Conditional Diffusion Prior Variational Autoencoder (CDP-VAE). CDP-VAE replaces the conventional Gaussian prior with a property-conditioned diffusion prior and jointly optimizes the encoder, decoder, and conditional prior, thereby encouraging the latent representations to capture property-relevant information about molecular structures. Through comparisons with conventional conditional generative models and 
    
[^32]: 在输入感知特征跨度之外学习隐藏索引

    Learning a Hidden Index Beyond Input-Aware Feature Spans

    [https://arxiv.org/abs/2612.25634](https://arxiv.org/abs/2612.25634)

    该论文为含有与秩一尖峰正交隐藏目标分量的单指标模型精确计算了有限维目标-协方差谱，据此为核岭回归等标签无关函数跨度给出尖锐的总体逼近界，并证明了PCA初始化监督矩学习器的有限样本保证。

    

    无标签协变量几何可以提供有信息量的初始化，同时使监督目标的一部分保持未被识别。我们研究了具有秩一尖峰高斯协变量以及与尖峰正交的隐藏目标分量的单指标模型。对于归一化的k次Hermite目标和一般的L²链接函数 g = Σ_{m≥0} c_m h_m，我们计算了精确的有限维目标-协方差谱，包括径向模式和低阶谐波模式。这为秩为M的标签无关函数跨度（包括具有精确输入分布知识的核岭回归和池化多核选择器）提供了尖锐的总体逼近界。我们分析了一种PCA初始化的监督矩学习器，该学习器采用经验型或结构化的秩一协方差校正以及块medoid或普通均值聚合。有限样本保证包括高斯噪声下普通均值的多对数置信度依赖性，以及一个κ……（原文摘要在此处被截断）

    arXiv:2612.25634v1 Announce Type: new  Abstract: Unlabeled covariate geometry can provide an informative initialization while leaving part of the supervised target unidentified. We study single-index models with rank-one spiked Gaussian covariates and a hidden target component orthogonal to the spike. For normalized degree-$k$ Hermite targets and general $L^2$ links $g = \sum_{m \geq 0} c_m h_m$, we compute the exact finite-dimensional target-covariance spectrum, including radial and lower-harmonic modes. It gives sharp population approximation bounds for label-independent function spans of rank $M$, including kernel ridge regression and pooled multi-kernel selectors with exact input-distribution knowledge. We analyze a PCA-initialized supervised moment learner with empirical or structured rank-one covariance correction and block-medoid or plain-mean aggregation. The finite-sample guarantees include polylogarithmic confidence dependence for the plain mean under Gaussian noise and a $\k
    
[^33]: 残差空间编程：将大语言模型引入统计模型修订

    Residual-Space Programming: Bringing LLMs into Statistical Model Revision

    [https://arxiv.org/abs/2612.25608](https://arxiv.org/abs/2612.25608)

    提出残差空间编程框架，利用一次反向扫描得到的得分残差来指导统计模型的结构修订，让大语言模型仅通过受限的“盲”调用提出新特征，同时保持显式概率建模与严格的族错误率控制。

    

    大型语言模型如何在不充当黑盒预测器、也不放弃形式化误差控制的前提下，增强白盒统计建模？我们提出了残差空间编程，它将每个分布模型保持为显式的概率表达式图。一次反向模式扫描即可返回所有节点的得分残差。我们利用这些残差在联合重新拟合之前对结构性修改进行排序并定位潜在效应。确定性搜索版本不涉及任何语言模型调用。RSP-LLM 通过两次“盲”调用提出新特征，从而扩大模型类，同时估计与检验过程保持不变。RSP-Rules 则通过领域约束限制同一模型类。我们使用节点得分来估计放宽某个约束所带来的增益。一种图形化检验在模型选择中控制族错误率。为了评估哪些修改对最终拟合有贡献，RSP-Certify 会撤销选定的重写并重新拟合简化后的模型。

    arXiv:2612.25608v1 Announce Type: cross  Abstract: How can a large language model strengthen white-box statistical modeling without acting as a black-box predictor or surrendering formal error control? We introduce residual-space programming (RSP), which keeps every distributional model as an explicit probabilistic expression graph. One reverse-mode sweep returns the score residuals at all nodes. We use them to rank structural edits and locate latent effects before joint refitting. The deterministic search (RSP-Base) requires no language-model calls. Two blind calls in RSP-LLM enlarge the model class by proposing new features, leaving estimation and testing unchanged. Domain constraints in RSP-Rules restrict the same class. We use the node scores to estimate the gain from relaxing a constraint. A graphical test controls familywise error in model selection. To assess which edits contribute to the final fit, RSP-Certify undoes selected rewrites and refits the reduced models. Over the res
    
[^34]: 超越高斯与狄利克雷β-VAE：后验坍缩局部稳定性的临界阈值

    Beyond Gaussian and Dirichlet $\beta$-VAEs: Critical Thresholds for the Local Stability of Posterior Collapse

    [https://arxiv.org/abs/2612.25602](https://arxiv.org/abs/2612.25602)

    该研究推导出一个可在训练前通过谱表达式计算的通用临界阈值β_c，用于判定仿射解码器VAE中后验坍缩解是鞍点还是局部极小值，并将该理论从高斯和狄利克雷模型推广到一般的f-散度正则化情形。

    

    后验坍缩阻碍了变分自编码器学习有效的潜在表示。尽管先前的工作已建立了后验坍缩与正则化强度β之间的联系，但现有的刻画大多局限于高斯模型，最近才扩展到狄利克雷潜变量。我们推导出一个通用的临界阈值β_c，用于区分具有仿射解码器的VAE中联合稳定的坍缩构型所处的鞍点区域与局部极小值区域。该阈值的谱表达式将潜在分布、似然函数和数据分布的贡献分离开来，使得阈值可以在训练之前计算得出，并能恢复先前已建立的阈值。我们进一步证明，用满足f''(1)>0的充分正则的f-散度替代KL正则化项，只会重新缩放该阈值，而不会消除局部极小值区域。在现有VAE上的实验验证了该理论的预测能力。

    arXiv:2612.25602v1 Announce Type: new  Abstract: Posterior collapse hinders the ability of variational autoencoders (VAEs) to learn informative latent representations. Although previous works have established its link to the regularization strength $\beta$, existing characterizations remain largely confined to Gaussian models, with a recent extension to Dirichlet latents. We derive a general critical threshold $\beta_c$ separating saddle-point and local-minimum regimes of jointly stationary collapsed configurations in VAEs with affine decoders. Its spectral expression separates the contributions of the latent distribution, likelihood, and data distribution, allowing the threshold to be computed before training and recovering previously established thresholds. We further show that replacing the KL regularizer with a sufficiently regular $f$-divergence with $f''(1)>0$ rescales the threshold without eliminating the local-minimum regime. Experiments on existing VAEs demonstrate the predict
    
[^35]: 认证与修正MCMC的静默失败：从变量选择到蛋白质比对

    Certifying and Correcting Silent MCMC Failures: From Variable Selection to Protein Alignment

    [https://arxiv.org/abs/2612.25593](https://arxiv.org/abs/2612.25593)

    该论文提出利用单个可行配置（“见证”）作为边缘似然的下界来认证MCMC的静默失败（即多条链一致却共同遗漏高概率区域导致的低估），并通过见证划分状态空间、分区运行热力学积分来修正这种低估，成功应用于变量选择和蛋白质接触网络比对问题。

    

    多次马尔可夫链蒙特卡洛（MCMC）运行之所以能达成一致，可能是因为它们都错过了离散后验分布中的同一区域。如果该区域携带有实质性的概率质量，那么即使收敛诊断没有发出任何警报，热力学积分（TI）也可能低估边缘似然。一个单独的可行配置就能暴露这种误差，因为它对边缘似然的贡献本身就已经给出了整个求和的下界。我们将这一配置称为“见证”。同样的论证还为单条链提供了一个检验方法，该检验允许链内抽样之间存在任意相关性。为了估计缺失的概率质量，我们利用见证将状态空间划分为两个区域，在每个区域内分别运行TI，然后合并两者的贡献。该下界在24个强信号变量选择问题中的23个上认证了低估的存在，并且在两个随机种子下，在22个蛋白质接触网络对中的12个上也认证了低估。区域估计依赖于每个区域内部的混合质量（摘要在此处截断）。

    arXiv:2612.25593v1 Announce Type: cross  Abstract: Several Markov chain Monte Carlo (MCMC) runs can agree because they have all missed the same region of a discrete posterior. If that region carries substantial mass, thermodynamic integration (TI) can underestimate the marginal likelihood even when convergence diagnostics raise no alarm. A single feasible configuration can expose the error because its contribution to the marginal likelihood already gives a lower bound on the whole sum. We call this configuration a witness. The same argument gives a test for an individual chain that permits arbitrary dependence among its draws. To estimate the missing mass, we use the witness to divide the state space into two regions, run TI within each, and combine their contributions. The lower bound certifies underestimation on 23 of 24 strong-signal variable-selection problems and, for both random seeds, on 12 of 22 protein contact-network pairs. The regional estimates depend on mixing within each 
    
[^36]: 约束控制中强化学习的可解释模型

    Interpretable Models for Reinforcement Learning in Constrained Control

    [https://arxiv.org/abs/2612.25553](https://arxiv.org/abs/2612.25553)

    该论文提出将具有非光滑内部相互作用和凸状态约束的微分形式随机变分不等式（SVI）作为可解释动力学框架，并开发了Joint和Split两种规划器，用于构建约束控制系统中基于模型的强化学习反馈策略。

    

    用于约束控制的基于模型的强化学习，需要对动作和物理机制如何决定状态演化建立可解释的模型。我们研究了具有已知凸状态约束、非光滑耗散相互作用以及在观测之间保持不变动作的系统的基于模型的强化学习。我们将结构可解释性作为首要的建模要求：动力学能够区分施加的外部作用力、随机扰动、内部阻力以及边界反作用。我们引入了具有非光滑内部相互作用和凸状态约束的微分形式随机变分不等式（SVIs），作为基于模型的强化学习的可解释动力学框架。反馈策略用于选择动作。我们开发了联合邻近SVI（Joint）规划器和分裂SVI（Split）规划器，将这种结构转化为保持动作的转移模型和累积成本，用于反馈策略的构建。

    arXiv:2612.25553v1 Announce Type: new  Abstract: Model-based reinforcement learning for constrained control requires interpretable models of how actions and physical mechanisms determine state evolution. We study model-based reinforcement learning for systems with known convex state constraints, nonsmooth dissipative interactions, and actions held between observations. We make structural interpretability a primary modeling requirement: the dynamics distinguish applied forcing, stochastic disturbances, interior resistance, and boundary reactions. We introduce differential-form stochastic variational inequalities (SVIs) with nonsmooth interior interactions and convex state constraints as an interpretable dynamics framework for model-based reinforcement learning. A feedback policy selects the actions. We develop joint proximal SVI (Joint) and splitting SVI (Split) planners that turn this structure into held-action transition models and accumulated costs for feedback policy construction at
    
[^37]: 模糊扩散模型祖先采样器的闭式逐频率方差项

    A Closed-Form Per-Frequency Variance Term for the Ancestral Sampler of Blurring Diffusion

    [https://arxiv.org/abs/2612.25401](https://arxiv.org/abs/2612.25401)

    该论文为模糊扩散模型的祖先采样器提出了一种逐频率的闭式方差修正项，无需额外训练或网络评估即可使每一步反向采样精确匹配模型的反向转移分布。

    

    扩散模型的祖先采样器从正向过程的后验分布中抽取每一个反向步骤，并用网络对干净图像的估计替代干净图像本身。即使使用精确的去噪器，这一步的均值是正确的，但方差过小：根据全方差定律，它丢掉了关于干净图像仍然残留的不确定性，而当事步数较少时这种损失会不断累积。现有的修正方法需要额外的训练或额外的评估来从网络中获取该不确定性，且并不适用于模糊扩散——因为模糊扩散的正向过程对不同频率的处理方式各不相同。我们证明，当把数据建模为具有实测频谱的独立高斯频率时，模糊扩散所丢失的方差在每个频率上都具有闭式解。加入这一项后，在使用精确去噪器的情况下，每一步都能从该模型的精确反向转移中采样；从正向边缘分布出发的采样链由此可在任意步数下保持这一性质。

    arXiv:2612.25401v1 Announce Type: new  Abstract: The ancestral sampler of a diffusion model draws each reverse step from the posterior of the forward process, with the network's estimate in the place of the clean image. Even with the exact denoiser, this step has the right mean and too little variance. By the law of total variance it drops the uncertainty that remains about the clean image, and the loss adds up when the steps are few. Existing corrections obtain that uncertainty from the network with extra training or extra evaluations. They do not cover blurring diffusion, whose forward process treats each frequency differently. We show that for blurring diffusion the dropped variance has a closed form per frequency when the data are modelled as independent Gaussian frequencies with the measured spectrum. Adding this term makes every step draw from the exact reverse transition of that model with the exact denoiser. A chain that starts from the forward marginal then keeps it for any nu
    
[^38]: 非嵌套最小二乘模型平均：预言机改进与自适应候选模型构建

    Non-nested least-squares model averaging: oracle improvement and adaptive candidate model construction

    [https://arxiv.org/abs/2611.40981](https://arxiv.org/abs/2611.40981)

    本文提出残差化模型平均重要性（RMAI）与逐步纳入候选的预言机路径分析，精确刻画了非嵌套最小二乘模型平均相对于模型选择的三种渐近改进情形，并证明在相关设计下少量候选模型即可保留全子集平均预言机增益中非消失的比例。

    

    我们研究非嵌套最小二乘模型平均（MA）何时能优于模型选择（MS），以及候选模型的构建如何保持这些改进。给定一种模型平均方法，一个模型对平均的贡献取决于与之组合的其他模型。我们引入残差化模型平均重要性（RMAI）来量化这种依赖关系，并分析了一条逐步纳入候选模型并重新优化平均权重的预言机路径。通过对预言机增益的精确分解，并结合模型几何结构上的条件，我们刻画了三种渐近情形：渐近等价、非消失的比例改进，以及风险阶数上的改进。我们进一步在正交性条件下建立了全子集平均预言机的有限路径逼近，并证明在相关设计下，即使是较小的候选模型集合也能保留其增益中非消失的比例。

    arXiv:2611.40981v1 Announce Type: cross  Abstract: We study when non-nested least-squares model averaging (MA) improves upon model selection (MS) and how candidate construction may preserve these improvements. Given an MA method, a model's contribution to the average depends on the other models with which it is combined. We introduce residualized model-averaging importance (RMAI) to quantify this dependence and analyze an oracle path that successively admits candidates and reoptimizes the averaging weights. Through an exact decomposition of the oracle gain, together with conditions on the model's geometric structure, we characterize three asymptotic regimes: asymptotic equivalence, nonvanishing proportional improvement, and improvement of the risk order. We further establish finite-path approximation for the all-subset averaging oracle under orthogonality and show that, under a correlated design, even small candidate collections can retain a nonvanishing fraction of its gain. These res
    
[^39]: 无穷范数-Wasserstein 分布鲁棒主成分分析：精确重构、有限样本保证与高效算法

    Infinity-Wasserstein Distributionally Robust Principal Component Analysis: Exact Reformulation, Finite-Sample Guarantee, and Efficient Algorithm

    [https://arxiv.org/abs/2611.23877](https://arxiv.org/abs/2611.23877)

    该论文提出基于无穷范数-Wasserstein 距离的分布鲁棒 PCA 模型，实现了精确的有限维重构、最坏情况分布的显式刻画、有限样本理论保证与高效算法，并揭示其目标函数通过保留经验协方差之外的逐样本残差信息，使分布鲁棒性能够重塑所学的主子空间。

    

    主成分分析（PCA）是一种基础且广泛使用的降维与表示学习技术，然而其经验公式仍然容易受到分布不确定性的影响。尽管分布鲁棒优化（DRO）提供了一种自然的补救途径，但现有的基于二阶 Wasserstein 距离的 PCA 鲁棒模型要么保留了名义 PCA 子空间，要么缺乏精确的重构形式。本文展示了无穷范数-Wasserstein 距离如何能够同时兼顾这两个理想的性质。对于由此得到的 PCA 分布鲁棒优化模型，我们推导出了精确的有限维重构形式，并显式地识别出达到内层最大值的最坏情况分布。至关重要的是，重构后的目标函数在经验协方差矩阵之外还保留了逐样本的残差信息，揭示了一种分布鲁棒性借此重塑所学主子空间的机制。在真实分布满足温和假设的条件下……（原文摘要在此处被截断）

    arXiv:2611.23877v1 Announce Type: cross  Abstract: Principal component analysis (PCA) is a fundamental and ubiquitous technique for dimension reduction and representation learning, yet its empirical formulation remains vulnerable to distributional uncertainty. While distributionally robust optimization (DRO) offers a natural remedy, existing order-2 Wasserstein models of PCA either preserve the nominal PCA subspace or lack an exact reformulation. This paper demonstrates how the infinity-Wasserstein distance can reconcile these two desirable properties. For the resulting DRO model of PCA, we derive an exact finite-dimensional reformulation and explicitly identify a worst-case distribution attaining the inner maximum. Crucially, the reformulated objective retains samplewise residual information beyond the empirical covariance matrix, revealing a mechanism through which distributional robustness can reshape the learned principal subspace. Under the mild assumption that the true distributi
    
[^40]: 基于仅样本覆盖损失训练校准的条件生成模型

    Training Calibrated Conditional Generative Models with a Sample-Only Coverage Loss

    [https://arxiv.org/abs/2611.15829](https://arxiv.org/abs/2611.15829)

    本文提出了一种仅由样本估计的可微期望覆盖率损失函数，用于训练校准良好的条件生成模型，解决了科学逆问题中不确定性量化的过度自信问题，且无需模型密度可处理或修改架构。

    

    条件生成模型已成为科学逆问题中进行后验采样的首选工具，在这类问题中，我们寻求基于一组间接且有噪声的测量值来采样图像或信号。然而，这些模型往往过度自信，这在科学应用中是一个关键的失败点，因为准确的不确定性量化至关重要。现有的正则化方法在不同方面存在不足：可微的覆盖率目标需要模型的密度且无法识别后验分布，而严格适当的评分规则（如能量评分）虽然只需要样本，但不能直接强制覆盖率。我们通过引入一种基于期望覆盖概率的可微损失函数来弥补这一空白，该函数仅从样本估计。它适用于任何条件生成模型，无需可处理的密度函数或架构更改。我们证明它是一个严格的散度，当且仅当……时消失。

    arXiv:2611.15829v2 Announce Type: replace  Abstract: Conditional generative models have become the tool of choice for sampling posteriors in scientific inverse problems, where we seek to sample images or signals conditioned on a set of indirect and noisy measurements. Yet they are often overconfident, which is a critical failure in scientific applications where accurate uncertainty quantification is essential. Existing regularizers fall short in complementary ways: differentiable coverage objectives require the model's density and do not identify the posterior, while strictly proper scoring rules such as the energy score need only samples but do not directly enforce coverage. We close this gap by introducing a differentiable loss function based on the expected coverage probability, estimated from samples alone. It applies to any conditional generative model, with no need for tractable densities or architectural changes. We prove that it is a strict divergence, vanishing if and only if 
    
[^41]: 连续视界预测

    Continuous Horizon Forecasting

    [https://arxiv.org/abs/2611.13228](https://arxiv.org/abs/2611.13228)

    本文提出连续视界（CH）预测策略，将预测重新定义为连续算子、把预测视界作为查询变量而非索引，在理论上证明了其相对于离散策略的估计方差优势，并通过大规模实验验证了其具有竞争力的精度，同时独特地支持并行推理和对未见视界的插值与外推。

    

    多视界预测一直由离散预测策略主导，这些策略将模型输出视为固定向量或通过循环方式生成。在本文中，我们引入了连续视界（Continuous Horizon, CH）策略，它通过将预测重新定义为连续算子，并将预测视界定义为查询变量而非索引，从而对递归、直接和多步策略进行了泛化。我们为CH策略提供了理论基础，包括一个通用算子逼近定理，以及连续视界的偏差-方差分解，该分解从形式上证明了CH相对于离散策略在估计方差上的改进。我们通过仿真研究以及在M系列基准的16个大规模数据集上对CH策略进行了实证验证，结果表明CH实现了有竞争力的RMSE精度，同时独特地支持并行推理、针对性视界查询，以及对未见视界的插值和外推。

    arXiv:2611.13228v1 Announce Type: cross  Abstract: Multi-horizon forecasting has been dominated by discrete forecast strategies that treat model outputs as fixed-vectors or recurrently create them. In this paper, we introduce the Continuous Horizon (CH) strategy that generalizes upon recursive, direct, and multi-step strategies by redefining forecasts as a continuous operator and the forecast horizon as a query variable rather than an index. We present the theoretical foundations for the CH strategy, a Universal Operator Approximation Theorem, and a continuous-horizon bias-variance decomposition that formally proves the estimation variance improvements of CH over the discrete strategies. We validate the CH strategy empirically through a simulation study, and on 16 large-scale datasets from the M-series benchmark, showing how CH achieves competitive RMSE accuracy, while uniquely enabling parallel inference, targeted horizon querying, and interpolation and extrapolation across unseen hor
    
[^42]: 弱支持下的轨迹密度比：跨科学的综述

    Trajectory Density Ratios under Weak Support: A Survey across the Sciences

    [https://arxiv.org/abs/2611.11985](https://arxiv.org/abs/2611.11985)

    本文是一篇跨学科综述，系统梳理了轨迹密度比这一统一量在强化学习、分子模拟、气候归因和语言模型后训练等领域的核心作用，并分析了其在支撑薄弱（弱支持）情形下的存在性条件、方差爆炸与无定义等根本性失效问题。

    

    arXiv:2611.11985v2 公告类型：replace-cross。摘要：科学领域的许多问题需要通过两个随机过程生成的序列来对它们进行比较。强化学习问的是：从旧策略的轨迹出发，一个新策略会带来怎样的回报；分子模拟问的是：从未结合态的样本出发，配体的结合能力提高了多少；气候归因问的是：在变暖背景下，一场热浪发生了怎样的偏移；语言模型后训练问的是：从记录下来的交互数据出发，部署后的智能体会做出什么行为。在所有这些情形中，有一个量可以同时回答上述所有问题：两个概率规律在其生成序列上的比值，即轨迹密度比。这个比值只在很强的条件下才存在。当一个过程到达了另一个过程无法到达的状态时，该比值不存在；当两者的重叠区域很薄时，其方差会随序列长度不受控制地增长；而当两者集中于不同的低维集合上时，该比值则完全无定义。弱支持（原文摘要在此处截断）

    arXiv:2611.11985v2 Announce Type: replace-cross  Abstract: Many problems across the sciences compare two stochastic processes through the sequences they generate. Reinforcement learning asks what a new policy would return from the trajectories of an old one; molecular simulation asks how much more a ligand binds from samples of the unbound state; climate attribution asks how a heat wave shifted under warming; and language-model post-training asks what a deployed agent will do from logged interactions. In every case, one quantity would answer all these questions at once: the ratio of the two probability laws over their generated sequences, the trajectory density ratio. This ratio exists only under strong conditions. When one process reaches states the other cannot, the ratio does not exist; when their overlap is thin, its variance grows without control with the sequence length; and when they concentrate on different lower-dimensional sets, the ratio is undefined altogether. Weak support
    
[^43]: MEDALLION：用于低维潜在解释的流形嵌入蒸馏与归因

    MEDALLION: Manifold Embedding Distillation and Attributions for Low-dimensional Latent InterpretatiON

    [https://arxiv.org/abs/2611.08767](https://arxiv.org/abs/2611.08767)

    MEDALLION提出了一种结合知识蒸馏与神经特征归因的新框架，能够解释任意降维方法（如t-SNE、UMAP）生成的低维嵌入中哪些原始特征起关键作用。

    

    降维被广泛用于高维数据可视化和科学发现指导，然而解释哪些原始特征对低维表征有贡献仍然具有挑战性，尤其是对于t-SNE和UMAP等黑盒方法。我们提出了MEDALLION（Manifold Embedding Distillation and Attributions for Low-dimensional Latent InterpretatiON），这是一个通过知识蒸馏和神经特征归因来解释低维嵌入的新型框架。MEDALLION使用神经编码器对任意给定的嵌入进行蒸馏，随后通过多种现有的神经特征归因方法对该编码器进行解释。通过在MNIST上的实验以及单细胞转录组学中的应用，我们展示了MEDALLION能够提供信息丰富的特征归因，为底层嵌入带来额外的见解，并将其性能与现有的可解释性方法进行了比较。

    arXiv:2611.08767v1 Announce Type: cross  Abstract: Dimensionality reduction is widely used to visualize high-dimensional data and guide scientific discovery, yet interpreting which original features contribute to low-dimensional representations remains challenging, particularly for black-box methods such as t-SNE and UMAP. We introduce \textbf{MEDALLION} (Manifold Embedding Distillation and Attributions for Low-dimensional Latent InterpretatiON), a novel framework for interpreting low-dimensional embeddings through knowledge distillation and neural feature attribution. MEDALLION distills any given embedding with a neural encoder which we explain via a broad range of existing neural feature attribution methods. Through experiments on MNIST and applications in single-cell transcriptomics, we show MEDALLION provides informative feature attributions that cast additional insights into the underlying embedding and compare its performance with existing interpretability approaches.
    
[^44]: 分离即是一种 Riesz 能量：ICA 需要多少个环境？

    Separation Is a Riesz Energy: How Many Environments Does ICA Need?

    [https://arxiv.org/abs/2611.06228](https://arxiv.org/abs/2611.06228)

    本文证明在高斯 ICA 中分离某个成分的代价由其在各环境方差签名所对应的 Riesz 2-能量刻画，并据此给出样本复杂度的维度定律：环境数 K=2、3 及 K≥4 时分别需要 d²/n、d·log d/n 与 d/n 量级的样本。

    

    当所有独立成分都是高斯分布时，独立成分还能被恢复吗？答案是肯定的，只要它们的方差在不同环境之间发生变化；但随着成分数量 $d$ 的增长，需要多少个环境，以及多少个样本？本文针对 $K$ 个协方差矩阵的联合对角化问题回答了这两个问题。每个成分都有一个“特征签名”，即它在各环境中的方差。分离第 $j$ 个成分的代价等于该签名的 Riesz 2-能量 $E_j$，即在其余成分上成对费希尔信息倒数之和。对于高斯源，在任何 $n$ 和 $d$ 下，$O(d)$ 复杂度内没有任何估计器能超越 $cE_j/(n+E_j)$；而在超过某个明确的样本量阈值之后，谱估计器在常数因子内即可达到 $E_j/n$ 的速率，且该结论适用于任意混合方式、无需预知特征签名（仅需给出成对信息的下界）。由于特征签名生活在 $K-1$ 维空间中，其速率遵循一个维度定律：$K=2$ 时为 $d^2/n$，$K=3$ 时为 $d\log d/n$，而 $K\ge4$（环境分布良好）时为 $d/n$。起决定作用的是维度……（原文摘要至此截断）

    arXiv:2611.06228v1 Announce Type: new  Abstract: Can independent components be recovered when all of them are Gaussian? Yes, if their variances change across environments; but how many environments, and how many samples as the number of components $d$ grows? We answer both for the joint diagonalization of $K$ covariances. Each component has a signature, its variances across the environments. Separating component $j$ costs the Riesz 2-energy $E_j$ of this signature, a sum, over the other components, of inverse pairwise Fisher informations. For Gaussian sources no estimator in $O(d)$ beats $cE_j/(n+E_j)$ at any $n$ and $d$, and above an explicit sample size a spectral estimator attains $E_j/n$ up to a constant, for every mixing and without the signatures (given a lower bound on the pairwise information). Since signatures live in $K-1$ dimensions, the rate obeys a dimension law: $d^2/n$, $d\log d/n$ and $d/n$ for $K=2$, $3$ and $K\ge4$ well-spread environments. What counts is the dimensio
    
[^45]: 超越插补：通过树嵌入在一般缺失数据机制下实现掩码自适应的共形预测

    Beyond Imputation: Mask-Adaptive Conformal Prediction via Tree Embeddings on General Missing Data Mechanisms

    [https://arxiv.org/abs/2611.01724](https://arxiv.org/abs/2611.01724)

    该论文提出了一种无需插补的共形预测新框架，通过树嵌入结合原始缺失掩码来表示含缺失值的数据，并学习正则化分位数评分函数，从而自适应不同缺失模式，避免插补掩盖缺失信息并带来额外开销。

    

    共形预测（CP）提供了一个免分布的不确定性量化框架，并具有有限样本的边际覆盖率保证。然而，缺失值会引入分布异质性，此时边际覆盖率可能掩盖某些缺失模式下系统性的覆盖率不足。与此同时，现有基于距离或平滑性的方法要求对部分观测到的协变量进行连续表示。虽然插补可以恢复连续性，但它会掩盖缺失模式并引入与任务相关的额外开销。我们开发了一种新的共形预测框架，该框架能够自适应缺失模式，而无需对协变量进行插补。我们依靠考虑缺失信息的特征嵌入来进行数据增强。我们的框架通过树嵌入结合原始缺失掩码来表示每个含缺失值的输入，然后学习一个正则化的分位数评分函数。通过改变……（摘要在此处截断）

    arXiv:2611.01724v2 Announce Type: replace-cross  Abstract: Conformal prediction (CP) provides a distribution-free framework for uncertainty quantification with finite-sample marginal coverage guarantees. Yet, missing values introduce distributional heterogeneity, where marginal coverage can hide systematic undercoverage for certain missingness patterns. At the same time, existing methods based on distances or smoothness require a continuous representation of partially observed covariates. Although imputation restores continuity, it obscures the missingness patterns and introduces task-dependent overhead. We develop a new CP framework that is \emph{adaptive to missingness patterns}, without imputing covariates. We rely on data augmentation by feature embedding that accounts for missingness. Our framework represents each input with missing values by a tree embedding together with its raw missingness mask, and then learns a regularized quantile score function. Varying the choices for the 
    
[^46]: 自然梯度下降有多低效？从精确最优到 Θ(√log d) 的偏差

    How Inefficient Is Natural Gradient Descent? From Exact Optimality to \Theta ( \sqrt{ \log d } ) Divergence

    [https://arxiv.org/abs/2610.07228](https://arxiv.org/abs/2610.07228)

    本文提出“低效比”来量化自然梯度下降偏离最短 Fisher–Rao 路径的程度，并证明该比值在三类情形中变化：二次势或一维族精确最优（R=1）、有界偏度族具有与维度无关的界、而尺度族乘积（如高斯协方差和 Gamma 率）的低效比随维度以 Θ(√log d) 增长。

    

    自然梯度下降（NGD）是机器学习中众多常用方法的基础。对于对偶平坦（dually flat）分布族，在正向 Kullback–Leibler 目标上的理想化 NGD 沿混合测地线行进，而该测地线往往比最短的 Fisher–Rao 路径更长。我们用“低效比” \(R \ge 1\) 来量化这一额外开销，即混合测地线的 Fisher 长度与 Fisher–Rao 距离之比，并给出该比值在所有端点对上的上确界随参数维度 \(d\) 变化的界。我们提出一个张量判据来刻画情形（I）的分布族，其处处满足 \(R=1\)：恰好是具有二次势函数或维度为一的族，例如固定协方差的高斯分布。对于非二次族，我们证明了另外两种情形：（II）有界的三阶偏度加上有限的 Fisher–Rao 直径可得到与维度无关的界；（III）对于尺度族的乘积——包括高斯协方差和 Gamma 率——\(R\) 以 \(\Theta(\sqrt{\log d})\) 增长，即随维度无界增长。

    arXiv:2610.07228v1 Announce Type: cross  Abstract: Natural gradient descent (NGD) underlies common methods in ML. For dually flat families, idealized NGD on the forward Kullback--Leibler objective follows the mixture geodesic which is often longer than the shortest Fisher--Rao path. We quantify this overhead by the inefficiency ratio \(R \ge 1\), the Fisher length of the mixture geodesic divided by the Fisher--Rao distance, and bound its supremum over endpoint pairs as a function of the parameter dimension \(d\). A tensor criterion identifies the regime (I) families, with \(R=1\) everywhere: exactly those with quadratic potential or dimension one, such as fixed-covariance Gaussians. For non-quadratic families, we prove two further regimes: (II) bounded third-order skewness plus finite Fisher--Rao diameter yields a dimension-independent bound; and (III) for products of scale families---including Gaussian covariances and Gamma rates---\(R\) grows as \(\Theta(\sqrt{\log d})\), unbounded i
    
[^47]: 互信息约束下的切尔诺夫瓶颈

    Mutual Information Constrained Chernoff Bottleneck

    [https://arxiv.org/abs/2609.37994](https://arxiv.org/abs/2609.37994)

    本文提出互信息约束下的Chernoff瓶颈问题，刻画了最优误差指数 $C(R)$ 随速率 $R$ 的变化规律（严格递增至 $H(V)$ 后保持不变、且不必为凹函数），证明 $k+1$ 个输出足以达到最优值，并给出了交替优化算法。

    

    经典的信息瓶颈（IB）通过 $I(U;Y)$ 来衡量 $X$ 的表示 $U$ 与目标 $Y$ 之间的相关性，但这并不能直接刻画下游决策的误差。对于一个由多路分别编码的观测所推断的二元假设 $Y$，其最优误差指数是给定 $Y$ 时 $U$ 的两个条件分布之间的 Chernoff 信息。我们研究了互信息约束下的 Chernoff 瓶颈问题，即在速率约束 $I(U;X) \leq R$ 下寻找使该 Chernoff 信息最大化的编码器。我们证明其最优值 $C(R)$ 在 $R = H(V)$ 之前严格递增，其中 $V$ 是将 $X$ 中具有相同似然比的符号合并后得到的变量；超过该点后，$C(R)$ 保持在未压缩时的误差指数水平；而且与 IB 曲线不同，$C(R)$ 不一定是凹的。我们进一步证明 $k+1$ 个输出足以达到 $C(R)$，其中 $k$ 是 $V$ 的基数。我们提出了一种交替算法来更新……

    arXiv:2609.37994v1 Announce Type: cross  Abstract: The classical information bottleneck (IB) measures the relevance of a representation $U$ of $X$ to a target $Y$ by $I(U;Y)$, which does not directly characterize the error of downstream decisions. For a binary hypothesis $Y$ inferred from many separately encoded observations, the optimal error exponent is the Chernoff information between the two conditional distributions of $U$ given $Y$. We study the mutual information constrained Chernoff bottleneck, which seeks an encoder that maximizes this Chernoff information subject to a rate constraint $I(U;X) \leq R$. We show that its optimal value $C(R)$ increases strictly up to $R = H(V)$, where $V$ merges the symbols of $X$ with equal likelihood ratio, remains at the uncompressed exponent beyond, and, unlike the IB curve, need not be concave. We further show that $k+1$ outputs suffice to attain $C(R)$, where $k$ is the cardinality of $V$. We propose an alternating algorithm that updates the
    
[^48]: 一种用于检测能源价格序列中事件驱动动态的卷积框架

    A convolutional framework for detecting event-driven dynamics in energy price series

    [https://arxiv.org/abs/2609.00402](https://arxiv.org/abs/2609.00402)

    本文提出了一个通用卷积神经网络框架，可精确表示并逼近多种事件检测统计量（如极差、最大回撤、波动率等），并在能源价格序列中有效识别出以地缘政治为主的事件驱动动态。

    

    本文开发了一个通用的卷积神经网络（CNN）框架，用于检测单变量时间序列窗口中异质的事件驱动动态。我们证明该CNN类能够精确表示基于极差、最大上涨、最大回撤和斜率变化的分类器，并在紧集上一致逼近已实现波动率和自回归爆炸性。我们进一步为有限样本中的代表性规则建立了误差界，并为跨规则学习建立了预言机不等式。模拟结果表明，随着训练样本的增长，所提出的模型能够匹配或超越基于单一统计量的分类器。在应用于六个日度能源价格序列时，层次化CNN能够区分事件窗口和事件族。在无需重新训练的情况下，将该模型应用于2026年2月20日之后保留的观测数据，其成功在多种石油和成品油价格中识别出以地缘政治为主的事件驱动动态。

    arXiv:2609.00402v1 Announce Type: new  Abstract: This paper develops a general convolutional neural network (CNN) framework for detecting heterogeneous event-driven dynamics in univariate time series windows. We show that the induced CNN class exactly represents classifiers based on range, maximum drawup, maximum drawdown and slope change, and uniformly approximates realised volatility and autoregressive explosiveness on compact domains. We further establish error bounds for representative rules in finite samples and an oracle inequality for learning across them. Simulations show that the proposed model can match or outperform classifiers based on individual statistics as the training sample grows. In an application to six daily energy price series, a hierarchical CNN distinguishes event windows and event families. Applied without retraining to observations withheld after 20 February 2026, the fitted model identifies predominantly geopolitical dynamics in several oil and refined produc
    
[^49]: 基于输入依赖长卷积的原生多维次二次算子

    Native Multi-Dimensional Subquadratic Operators via Input Dependent Long Convolutions

    [https://arxiv.org/abs/2607.19378](https://arxiv.org/abs/2607.19378)

    该论文提出HyenaND算子，通过隐式参数化的输入依赖多维长卷积直接作用于多维数据的原生几何结构，无需将数据展平为一维序列，在实现次二次𝒪(L log L)复杂度及实际运行时间加速的同时，在基因组学、计算机视觉、医学成像和PDE建模等任务上达到与注意力机制相当的准确率。

    

    次二次（subquadratic）的注意力机制替代方案在应用于多维数据时需要做出妥协：标准卷积缺乏全局感受野和输入依赖性，而循环模型则需要将图像、体积数据和偏微分方程（PDE）等数据光栅化为临时的一维（1D）扫描顺序，这破坏了数据本身的空间结构。我们提出了HyenaND，这是一种次二次、全局、输入依赖的算子，它通过隐式参数化的全局、输入依赖的多维卷积核，直接作用于多维数据的原生几何结构。我们的CUDA实现nvSubquadratic-ops融合了FFT-卷积计算路径，将HyenaND的𝒪(L log L)扩展性转化为实际运行时间上的加速。在长上下文基因组学、计算机视觉、医学成像和PDE建模等任务上，纯HyenaND堆叠模型达到了强注意力基线的准确率，而混合配置（原文摘要在此处截断）……

    arXiv:2607.19378v4 Announce Type: replace  Abstract: Subquadratic alternatives to attention require compromises when applied to multi-dimensional data: standard convolutions lack global receptive fields and input dependency, while recurrent models require rasterizing data such as images, volumes, and partial differential equation (PDE) into an ad-hoc $1\rm D$ scan order that violates their spatial structure. We introduce HyenaND, a subquadratic, global, input-dependent operator that acts directly on the native geometry of multidimensional data through convolutions with implicitly parametrized global, input-dependent multi-dimensional convolutional kernels. Our CUDA implementation, nvSubquadratic-ops, fuses the FFT-convolution path to turn HyenaND's $\mathcal{O}(L \log L)$ scaling into wall-clock speedups. Across long-context genomics, computer vision, medical imaging, and PDE modeling, pure HyenaND stacks match the accuracy of strong attention baselines, while hybrid configurations tha
    
[^50]: 深度神经变分空间：关于深度与复杂性的统一视角

    Deep Neural Variation Spaces: A Unifying Perspective on Depth and Complexity

    [https://arxiv.org/abs/2607.05546](https://arxiv.org/abs/2607.05546)

    该论文建立了深度全连接神经网络的统一函数空间理论，并证明深度并不会带来本质的函数复杂度提升（如一元 ReLU 情形下的“深度饱和”结果），从而将神经网络表达力研究与稀疏逼近、统计学习理论的经典思想统一起来。

    

    我们为深度全连接神经网络建立了一个统一的函数空间理论。在我们的空间中，函数被递归地定义为前序各层归一化激活函数的 $\ell^1$ 有界线性组合，其中第一层由仿射函数字典构成。该框架为具有多种常见激活函数的网络提供了一个有意义的函数复杂度概念，并将神经网络文献中若干看似彼此独立的研究线索与稀疏逼近和统计学习理论中的经典思想联系起来。我们为这些空间证明了一个新颖的表示定理（representer theorem），并建立了函数空间复杂度界，表明相应的函数类在任意深度下在本质上仍保持较小。在一元 ReLU 情形下，我们证明了一个“深度饱和”结果：在该设定下，深度只会使浅层函数类产生一个很小的常数缩放，而不会带来额外的函数表达能力。

    arXiv:2607.05546v2 Announce Type: replace-cross  Abstract: We develop a unified function space theory of deep fully connected neural networks. Functions in our spaces are defined recursively as $\ell^1$-bounded linear combinations of normalized activated functions from preceding layers, with a dictionary of affine functions at the first layer. This framework provides a meaningful notion of functional complexity for networks with many common activation functions and connects several seemingly disparate strands of the neural network literature with classical ideas from sparse approximation and statistical learning theory. We prove a novel representer theorem for our spaces and establish function-space complexity bounds showing that the associated function classes remain qualitatively small at arbitrary depth. In the univariate ReLU case, we prove a ''depth saturation'' result: depth in this setting yields only a small constant rescaling of the shallow function class, with no added functi
    
[^51]: 现代霍普菲尔德网络中的持续学习及其在扩散模型中的应用

    Continual Learning in Modern Hopfield Networks with an Application to Diffusion Models

    [https://arxiv.org/abs/2605.27975](https://arxiv.org/abs/2605.27975)

    该论文提出以现代霍普菲尔德能量的增加来定义“内在遗忘”，证明了位于尖锐孤立盆地中的离群型样本在任务切换后更容易被遗忘，并借助MHN与扩散模型的联系将这一分析框架迁移到生成模型的持续学习中。

    

    生成模型（包括扩散模型）正越来越多地被用作基础模型，并通过顺序微调进行适配，这使得持续学习成为一个至关重要的研究问题。然而，此类生成模型中的持续学习仍缺乏深入理解：任务切换后，所学分布的哪些方面最容易被遗忘？哪些回放样本应该被优先考虑？我们通过现代霍普菲尔德能量来解答这些问题。现代霍普菲尔德网络（MHN）与扩散模型之间近期建立的联系，使得在MHN中的分析可以迁移到扩散模型上。我们引入了“内在遗忘”这一概念，即任务切换后霍普菲尔德能量的增加。在MHN的可解析设定中，我们证明了高能量的、类似离群点的样本比聚簇状样本经历更大的能量增加，这意味着位于尖锐、孤立盆地中的样本更容易被遗忘。我们进一步分析了记忆回放……

    arXiv:2605.27975v3 Announce Type: replace  Abstract: Generative models, including diffusion models, are increasingly used as foundation models and adapted through sequential fine-tuning, making continual learning an essential problem setting. However, continual learning in such generative models remains poorly understood: after a task change, what aspects of the learned distribution are most easily lost, and what replay samples should be prioritized? We address these questions through the modern Hopfield energy. Recent links between modern Hopfield networks (MHNs) and diffusion models allow analyses in MHNs to be transferred to diffusion models. We introduce intrinsic forgetting as an increase in Hopfield energy after the task change. In tractable settings in an MHN, we prove that high-energy, outlier-like samples undergo a larger energy increase than cluster-like samples, implying that samples located in sharp, isolated basins are more forgettable. We further analyze memory replay and
    
[^52]: KL正则化多臂老虎机的近最优后悔界

    Near-Optimal Regret for KL-Regularized Multi-Armed Bandits

    [https://arxiv.org/abs/2603.02155](https://arxiv.org/abs/2603.02155)

    该论文通过新颖的分层论证对KL-UCB算法进行精细分析，首次给出了对臂数 $K$ 呈线性依赖的高概率后悔上界 $\tilde{O}(\eta K\log^2T)$，并以首个非常数下界 $\Omega(\eta K\log T)$ 证明了其近紧性。

    

    近年来的研究表明，带有KL正则化目标的强化学习能够获得更快的收敛速度或对数级后悔，这与未正则化设定下经典的 $\sqrt{T}$ 型后悔形成鲜明对比。然而，即使是针对多臂老虎机（MAB）这一特殊情形，关于KL正则化目标的在线学习的统计效率仍然远未被完全刻画。我们通过对KL-UCB算法进行精细分析，并采用一种新颖的分层论证方法，解决了多臂老虎机中的这一问题，得到了 $\tilde{O}(\eta K\log^2T)$ 的上界：这是首个对臂数 $K$ 呈线性依赖的高概率后悔界。其中，$T$ 表示时间范围，$K$ 表示臂数，$\eta^{-1}$ 表示正则化强度，$\tilde{O}$ 隐藏了除涉及 $\log T$ 之外的所有对数因子。我们分析的近紧性由首个非常数下界 $\Omega(\eta K \log T)$ 所证实……

    arXiv:2603.02155v2 Announce Type: replace  Abstract: Recent studies have shown that reinforcement learning with KL-regularized objectives can enjoy faster rates of convergence or logarithmic regret, in contrast to the classical $\sqrt{T}$-type regret in the unregularized setting. However, the statistical efficiency of online learning with respect to KL-regularized objectives remains far from completely characterized, even when specialized to multi-armed bandits (MABs). We address this problem for MABs via a sharp analysis of KL-UCB using a novel peeling argument, which yields a $\tilde{O}(\eta K\log^2T)$ upper bound: the first high-probability regret bound with linear dependence on $K$. Here, $T$ is the time horizon, $K$ is the number of arms, $\eta^{-1}$ is the regularization intensity, and $\tilde{O}$ hides all logarithmic factors except those involving $\log T$. The near-tightness of our analysis is certified by the first non-constant lower bound $\Omega(\eta K \log T)$, which follo
    
[^53]: 基于经验累积分布函数聚类的LLM智能体系统分析

    Empirical Cumulative Distribution Function Clustering for LLM-based Agent System Analysis

    [https://arxiv.org/abs/2602.16131](https://arxiv.org/abs/2602.16131)

    本文提出了一种基于生成响应与参考答案余弦相似度经验累积分布函数（ECDF）的评估框架，并结合k-medoids聚类算法对ECDF进行聚类，实现了对LLM智能体响应质量的细致评估以及不同智能体配置下响应分布特征的对比分析。

    

    大语言模型（LLM）正越来越多地被用作智能体来解决复杂任务，例如问答（QA）、科学辩论和软件开发。标准的评估流程会将基于LLM的智能体产生的多个响应聚合为单个最终答案（通常通过多数投票实现），并将其与参考答案进行比较。然而，这一过程可能会掩盖原始响应的质量和分布特征。在本文中，我们提出了一种新颖的评估框架，该框架基于生成响应与参考答案之间余弦相似度的经验累积分布函数（ECDF），从而能够超越精确匹配指标，对响应质量进行更细致的评估。为了分析不同智能体配置下的响应分布，我们进一步引入了一种利用ECDF之间距离和k-medoids（k中心点）算法的ECDF聚类方法。我们在问答数据集上进行的实验

    arXiv:2602.16131v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly used as agents to solve complex tasks such as question answering (QA), scientific debate, and software development. A standard evaluation procedure aggregates multiple responses from LLM-based agents into a single final answer, often via majority voting, and compares it against reference answers. However, this process can obscure the quality and distributional characteristics of the original responses. In this paper, we propose a novel evaluation framework based on the empirical cumulative distribution function (ECDF) of cosine similarities between generated responses and reference answers. This enables a more nuanced assessment of response quality beyond exact match metrics. To analyze the response distributions across different agent configurations, we further introduce a clustering method for ECDFs using their distances and the $k$-medoids algorithm. Our experiments on QA dataset
    
[^54]: 群胚同调的泛系数定理与Mayer-Vietoris序列

    Universal Coefficients and Mayer-Vietoris Sequence for Groupoid Homology

    [https://arxiv.org/abs/2602.08998](https://arxiv.org/abs/2602.08998)

    本文基于神经的紧支撑Moore复形为ample群胚建立了带系数的同调理论，证明了自然的泛系数短正合列，在链层面刻画了Matui型长正合列的相对项，并证明该同调在Kakutani等价下不变。

    

    我们通过群胚神经的紧支撑Moore复形来研究ample群胚的同调。设 $A$ 为一个Hausdorff拓扑阿贝尔群。对于 $n\ge 0$，令 $C_n(\mathcal G;A) := C_c(\mathcal G_n,A)$；对于 $n\ge 1$，定义 $\partial_n^A=\sum_{i=0}^n(-1)^i(d_i)_*$。由此定义了 $H_n(\mathcal G;A)$。该理论对于连续étale同态具有函子性，并且与标准约化相容，包括限制到饱和的既开又闭子集的情形。在ample情形下，该同调在Kakutani等价下保持不变。对于离散的 $A$，我们重新证明了Matui型长正合列，在链层面刻画了其中的相对项，并证明了一个自然的泛系数短正合列 $$0\to H_n(\mathcal G)\otimes_{\mathbb Z}A\xrightarrow{\ \iota_n^{\mathcal G}\ }H_n(\mathcal G;A)\xrightarrow{\ \kappa_n^{\mathcal G}\ }\operatorname{Tor}_1^{\mathbb Z}\bigl(H_{n-1}(\mathcal G),A\bigr)\to 0.$$ 关键的输入是链层面的同构

    arXiv:2602.08998v5 Announce Type: replace-cross  Abstract: We study homology of ample groupoids via the compactly supported Moore complex of the nerve. Let $A$ be a Hausdorff topological abelian group. For $n\ge 0$ set $C_n(\mathcal G;A) := C_c(\mathcal G_n,A)$ and for $n\ge 1$ define $\partial_n^A=\sum_{i=0}^n(-1)^i(d_i)_*$. This defines $H_n(\mathcal G;A)$. The theory is functorial for continuous \'etale homomorphisms. It is compatible with standard reductions, including restriction to saturated clopen subsets. In the ample setting it is invariant under Kakutani equivalence. For discrete $A$ we reprove Matui type long exact sequences, identify their relative terms at chain level, and prove a natural universal coefficient short exact sequence $$0\to H_n(\mathcal G)\otimes_{\mathbb Z}A\xrightarrow{\ \iota_n^{\mathcal G}\ }H_n(\mathcal G;A)\xrightarrow{\ \kappa_n^{\mathcal G}\ }\operatorname{Tor}_1^{\mathbb Z}\bigl(H_{n-1}(\mathcal G),A\bigr)\to 0.$$ The key input is the chain level iso
    
[^55]: 基于因子化近似的掩码扩散模型的误差界与最优调度策略

    Error Bounds and Optimal Schedules for Masked Diffusions with Factorized Approximations

    [https://arxiv.org/abs/2510.25544](https://arxiv.org/abs/2510.25544)

    该论文为掩码扩散模型建立了与序列长度无关、仅取决于每步平均生成 token 数的相对熵误差界，并基于数据分布的信息轮廓推导出最优的非恒定调度策略，从而为计算成本与采样精度之间的权衡提供了理论保证。

    

    最近提出的面向离散数据的生成模型，如掩码扩散模型，利用条件独立性近似来降低流行的自回归模型（ARMs）的计算成本，但代价是在采样分布中引入了一定的偏差。我们研究了由此产生的计算与精度之间的权衡，给出了以相对熵衡量的一般性误差界，该误差界仅依赖于每次迭代平均生成的 token 数量，而与数据维度（即序列长度）无关，从而为掩码扩散模型在实践中的成功提供了理论支撑。随后，我们研究了使用非恒定调度规模（即在生成过程中改变未掩码 token 的数量）所带来的收益，并将最优调度确定为数据分布所谓“信息轮廓”的函数，从而能够对调度规模进行有原则的优化。我们直接将这些方法定义为采样算法……

    arXiv:2510.25544v3 Announce Type: replace-cross  Abstract: Recently proposed generative models for discrete data, such as Masked Diffusion Models (MDMs), exploit conditional independence approximations to reduce the computational cost of popular Auto-Regressive Models (ARMs), at the price of some bias in the sampling distribution. We study the resulting computation-vs-accuracy trade-off, providing general error bounds (in relative entropy) that depend only on the average number of tokens generated per iteration and are independent of the data dimensionality (i.e. sequence length), thus supporting the empirical success of MDMs. We then investigate the gain obtained by using non-constant schedule sizes (i.e. varying the number of unmasked tokens during the generation process) and identify the optimal schedule as a function of a so-called information profile of the data distribution, thus allowing for a principled optimization of schedule sizes. We define methods directly as sampling algo
    
[^56]: 一阶段学习推迟中的对抗鲁棒性

    Adversarial Robustness in One-Stage Learning-to-Defer

    [https://arxiv.org/abs/2510.10988](https://arxiv.org/abs/2510.10988)

    本文提出了首个面向一阶段学习推迟（L2D）的对抗鲁棒性框架，通过代价敏感的对抗代理损失与一致性理论保证，在分类和回归任务中有效抵御无目标与有目标对抗攻击并保持干净数据性能。

    

    学习推迟（Learning-to-Defer, L2D）通过将输入路由至预测器或外部专家来实现混合决策。尽管前景广阔，L2D 极易受到对抗性扰动的攻击，这些扰动不仅能够翻转预测结果，还能操纵推迟决策。先前的鲁棒性分析仅关注两阶段设置，而预测器与分配机制联合训练的端到端（一阶段）情形仍是未解问题。我们提出了首个针对一阶段 L2D 的对抗鲁棒性框架，涵盖分类与回归两类任务。我们的方法对攻击进行了形式化，提出了代价敏感的对抗代理损失，并建立了包括 $\mathcal{H}$ 一致性、$(\mathcal{R}, \mathcal{F})$ 一致性和贝叶斯一致性在内的理论保证。在基准数据集上的实验证实，我们的方法在保持干净数据性能的同时，提升了对无目标攻击和有目标攻击的鲁棒性。

    arXiv:2510.10988v5 Announce Type: replace-cross  Abstract: Learning-to-Defer (L2D) enables hybrid decision-making by routing inputs either to a predictor or to external experts. While promising, L2D is highly vulnerable to adversarial perturbations, which can not only flip predictions but also manipulate deferral decisions. Prior robustness analyses focus solely on two-stage settings, leaving open the end-to-end (one-stage) case where predictor and allocation are trained jointly. We introduce the first framework for adversarial robustness in one-stage L2D, covering both classification and regression. Our approach formalizes attacks, proposes cost-sensitive adversarial surrogate losses, and establishes theoretical guarantees including $\mathcal{H}$, $(\mathcal{R }, \mathcal{F})$, and Bayes consistency. Experiments on benchmark datasets confirm that our methods improve robustness against untargeted and targeted attacks while preserving clean performance.
    
[^57]: 基于期望估计量修改的（小）分位数集合贝叶斯主动学习

    Bayesian Active Learning of (small) Quantile Sets through Expected Estimator Modification

    [https://arxiv.org/abs/2506.13211](https://arxiv.org/abs/2506.13211)

    提出了一种基于期望估计量修改（EEM）采样准则并结合序贯蒙特卡罗框架的贝叶斯主动学习方法，能够准确估计体积比确定性输入域小几个数量级的分位数集合。

    

    给定一个同时接受确定性输入和不确定性输入的多元函数，我们考虑估计分位数集合的问题：分位数集合是指一组确定性输入，使得输出属于特定区域的概率不超过给定阈值。为了在评估代价高昂的黑箱函数背景下解决这一问题，我们提出了一种基于高斯过程建模的贝叶斯主动学习策略。其采样准则遵循我们称为期望估计量修改（Expected Estimator Modification, EEM）的方法：候选评估点按照其对当前目标集合估计量所引起的期望变化进行评分。将该准则与序贯蒙特卡罗框架相结合，得到的算法能够准确估计体积比确定性输入域小若干个数量级的分位数集合。我们在多个合成示例上展示了所提出方法的性能。

    arXiv:2506.13211v3 Announce Type: replace-cross  Abstract: Given a multivariate function taking deterministic and uncertain inputs, we consider the problem of estimating a quantile set: a set of deterministic inputs for which the probability that the output belongs to a specific region does not exceed a given threshold. To solve this problem in the context of expensive-to-evaluate black-box functions, we propose a Bayesian active learning strategy based on Gaussian process modeling. Its sampling criterion follows an approach that we call Expected Estimator Modification (EEM): candidate evaluations are scored by the expected change they induce in the current estimator of the target set. Coupling this criterion with a sequential Monte Carlo framework yields an algorithm that accurately estimates quantile sets whose volume is several orders of magnitude smaller than that of the deterministic input domain. The performance of the proposed method is illustrated on several synthetic examples 
    
[^58]: 线性扩散模型的泛化动力学

    Generalization Dynamics of Linear Diffusion Models

    [https://arxiv.org/abs/2505.24769](https://arxiv.org/abs/2505.24769)

    本文基于线性神经网络构建理论框架，从数据协方差谱（幂律衰减）的角度量化了数据和正则化对有限数据下扩散模型泛化的影响，并识别出两种不同的泛化区间。

    

    扩散模型是强大的生成模型，能够从复杂数据中生成高质量样本。虽然其在无限数据情形下的行为已被充分理解，但其在有限数据下的泛化能力仍不清晰。经典学习理论预测，泛化所需的样本复杂度随维度呈指数级增长，远超实际需求。我们通过数据协方差谱的视角来分析扩散模型，以弥合这一差距——真实数据的协方差谱通常遵循幂律衰减，反映了真实数据的结构。为了理解这种幂律结构是否有助于扩散模型的学习，我们建立了一个基于线性神经网络的理论框架，该框架与数据的高斯假设相一致。我们量化了数据和正则化的协方差谱如何影响泛化。我们发现了两种区间：当 $N……

    arXiv:2505.24769v3 Announce Type: replace-cross  Abstract: Diffusion models are powerful generative models that produce high-quality samples from complex data. While their infinite-data behavior is well understood, their generalization with finite data remains less clear. Classical learning theory predicts that generalization occurs at a sample complexity that is exponential in the dimension, far exceeding practical needs. We address this gap by analyzing diffusion models through the lens of data covariance spectra, which often follow power-law decays, reflecting the structure of real data. To understand whether such a power-law structure can benefit learning in diffusion models, we develop a theoretical framework based on linear neural networks, congruent with a Gaussian hypothesis on the data. We quantify how the covariance spectra of data and regularization impact generalization. We find two regimes: When $N
    
[^59]: 三层优化的随机梯度方法

    A stochastic gradient method for trilevel optimization

    [https://arxiv.org/abs/2505.06805](https://arxiv.org/abs/2505.06805)

    本文提出了首个针对光滑三层优化问题的通用随机梯度方法，该方法允许中层与下层问题的不精确求解、伴随公式的不精确计算以及各类导数的噪声估计，填补了三层优化领域实用随机算法的空白。

    

    近年来，随着双层优化领域取得的成功，类似的方法论开始被应用于解决三层优化中出现的更为困难的应用问题。这些应用的核心是在三层背景下提出的新型机器学习建模方法，它们产生了无约束的三层问题，其中每一层的目标函数可能依赖于来自所有三层变量的组合。然而，用于求解此类问题的实用随机方法仍然十分有限。在这项工作中，我们提出了首个针对光滑三层问题的通用随机梯度方法，该方法允许中层和下层问题的不精确求解、三层伴随公式的不精确计算，以及对所涉及的梯度、Hessian矩阵、Jacobian矩阵和三阶导数张量的噪声估计。此外，我们开发了两种实用的实现方式，避免了……

    arXiv:2505.06805v2 Announce Type: replace-cross  Abstract: With the success that the field of bilevel optimization has seen in recent years, similar methodologies have started being applied to solving more difficult applications that arise in trilevel optimization. At the helm of these applications are new machine learning formulations that have been proposed in the trilevel context, which give rise to unconstrained trilevel problems in which the objective at each level may depend on variables from all three levels. However, practical stochastic methods for solving such problems remain limited. In this work, we propose the first general stochastic gradient method for smooth trilevel problems that allows for inexact solutions of the middle-level and lower-level problems, inexact computation of the trilevel adjoint formula, and noisy estimates of the gradients, Hessians, Jacobians, and tensors of third-order derivatives involved. Further, we develop two practical implementations that avo
    
[^60]: 对高斯混合Wasserstein距离进行切片近似

    Slicing the Gaussian Mixture Wasserstein Distance

    [https://arxiv.org/abs/2504.08544](https://arxiv.org/abs/2504.08544)

    本文提出多种基于切片的高斯混合Wasserstein距离近似方法，在保持关键最优传输性质的同时大幅降低了计算复杂度，使其可扩展至高维大规模问题。

    

    高斯混合模型（GMM）在机器学习中被广泛应用于聚类、分类、图像重建和生成建模等任务。使用GMM的一个关键挑战是定义一种计算高效且具有几何意义的度量。混合Wasserstein（MW）距离将Wasserstein度量适配到GMM上，并已被应用于域适应、数据集比较和强化学习等多个领域。然而，其高昂的计算成本——源于涉及矩阵平方根估计和昂贵线性规划的重复Wasserstein距离计算——限制了其在高维和大规模问题上的可扩展性。为解决这一问题，我们提出了多种新颖的基于切片的MW距离近似方法，在保持关键最优传输性质的同时显著降低了计算复杂度。从理论角度来看，我们建立了……

    arXiv:2504.08544v3 Announce Type: replace  Abstract: Gaussian mixture models (GMMs) are widely used in machine learning for tasks such as clustering, classification, image reconstruction, and generative modeling. A key challenge in working with GMMs is defining a computationally efficient and geometrically meaningful metric. The mixture Wasserstein (MW) distance adapts the Wasserstein metric to GMMs and has been applied in various domains, including domain adaptation, dataset comparison, and reinforcement learning. However, its high computational cost -- arising from repeated Wasserstein distance computations involving matrix square root estimations and an expensive linear program -- limits its scalability to high-dimensional and large-scale problems. To address this, we propose multiple novel slicing-based approximations to the MW distance that significantly reduce computational complexity while preserving key optimal transport properties. From a theoretical viewpoint, we establish se
    
[^61]: 逻辑斯蒂对数似然的最优且计算可行的下界

    Optimal and computationally tractable lower bounds for logistic log-likelihoods

    [https://arxiv.org/abs/2410.10309](https://arxiv.org/abs/2410.10309)

    该论文提出了一种新颖的分段二次下界，能够一致改进任何切线二次次要化函数，为逻辑斯蒂对数似然提供了最优且计算可行的下界，并可与经典的广义lasso问题直接对应，从而加速MM方案和变分贝叶斯近似。

    

    logit变换可以说是线性设置之外最流行的链接函数。它的常规使用，加上涉及该变换的优化问题缺乏解析解，持续推动着计算统计学的研究。在探索的诸多方向中，一个核心方向专注于为逻辑斯蒂对数似然设计可处理的切线下界，从而促进次要化-最大化（MM）方案和变分贝叶斯（VB）近似的推导。然而，流行的方法依赖于二次次要化函数，目前尚不清楚是否能在不牺牲可处理性的前提下获得比二次下界更尖锐的切线下界。我们通过引入一种新颖的分段二次下界来填补这一空白，该下界一致地改进任何切线二次次要化函数，并且可以用经典的广义lasso问题进行直接解释。正如实证所示，该下界可以加速（MM方案和VB近似的收敛）……

    arXiv:2410.10309v3 Announce Type: replace  Abstract: The logit transform is arguably the most popular link function beyond linear settings. Its routine use, combined with the lack of analytical solutions for optimization problems involving this transform, continues to motivate research in computational statistics. Among the directions explored, a central one has focused on the design of tractable tangent lower bounds for logistic log-likelihoods, facilitating the derivation of minorize-maximize (MM) schemes and variational Bayes (VB) approximations. However, popular approaches rely on quadratic minorizers, and it remains unclear whether tangent lower bounds sharper than quadratic ones can be obtained without sacrificing tractability. We cover this gap by introducing a novel piecewise quadratic lower bound that uniformly improves any tangent quadratic minorizer and has direct interpretation in terms of the classical generalized lasso problem. As shown empirically, this bound can acceler
    
[^62]: 最优分类工具变量

    Optimal Categorical Instrumental Variables

    [https://arxiv.org/abs/2311.17021](https://arxiv.org/abs/2311.17021)

    提出分类工具变量估计量（CIV），借助潜在有限支撑的正则化假设，即使在每类别观测数很少时也能实现 root-n 渐近正态、达到神谕IV估计量的渐近方差并在同方差条件下半参数有效。

    

    本文讨论了在每类别观测数可能较少的设定下，使用分类工具变量进行估计的问题。所提出的分类工具变量估计量（CIV）利用了一个正则化假设，该假设意味着存在一个具有固定有限支撑的潜在分类变量，能够达到与观测工具变量相同的第一阶段拟合效果。在允许每类别观测数以任意小的多项式速率随样本量增长的渐近机制下，我证明了当最优工具变量的支撑点基数已知时，CIV 具有 root-n 渐近正态性，达到与假定了最优工具变量知识的“神谕”IV 估计量相同的渐近方差，并在同方差性条件下是半参数有效的。低估支撑点数量会降低效率但保持渐近正态性。在一项应用中……

    arXiv:2311.17021v3 Announce Type: replace  Abstract: This paper discusses estimation with a categorical instrumental variable in settings with potentially few observations per category. The proposed categorical instrumental variable estimator (CIV) leverages a regularization assumption that implies existence of a latent categorical variable with fixed finite support achieving the same first stage fit as the observed instrument. In asymptotic regimes that allow the number of observations per category to grow at arbitrarily small polynomial rate with the sample size, I show that when the cardinality of the support of the optimal instrument is known, CIV is root-n asymptotically normal, achieves the same asymptotic variance as the oracle IV estimator that presumes knowledge of the optimal instrument, and is semiparametrically efficient under homoskedasticity. Under-specifying the number of support points reduces efficiency but maintains asymptotic normality. In an application that leverag
    
[^63]: 促进稀疏性的算法用于发现信息丰富的Koopman不变子空间

    Sparsity-promoting algorithms for the discovery of informative Koopman invariant subspaces

    [https://arxiv.org/abs/2002.10637](https://arxiv.org/abs/2002.10637)

    该论文提出了一种基于多任务特征学习的稀疏性促进框架，通过剪枝去除冗余和虚假的Koopman三元组，从大量特征模态中提取最具信息量的Koopman不变子空间，从而使非线性DMD变体能够应用于大规模问题。

    

    Koopman分解是特征分解的非线性推广，正越来越多地被应用于时空动力学分析。众所周知的技术，如动态模态分解（DMD）及其线性变体，为Koopman算子提供了近似，并已被广泛应用于许多流体动力学问题中。尽管DMD的非线性变体（如扩展/核动态模态分解EDMD/KDMD）拥有更丰富的非线性观测量字典，但由于难以从数千个由此产生的Koopman特征模态中辨别出Koopman不变子空间，它们很少被应用于大规模问题。为解决这一问题，我们提出了一个基于多任务特征学习的框架，通过去除冗余和虚假的Koopman三元组来提取最具信息量的Koopman不变子空间。特别是，我们开发了一种剪枝程序……

    arXiv:2002.10637v5 Announce Type: replace-cross  Abstract: Koopman decomposition is a non-linear generalization of eigen-decomposition, and is being increasingly utilized in the analysis of spatio-temporal dynamics. Well-known techniques such as the dynamic mode decomposition (DMD) and its linear variants provide approximations to the Koopman operator, and have been applied extensively in many fluid dynamic problems. Despite being endowed with a richer dictionary of nonlinear observables, nonlinear variants of the DMD, such as extended/kernel dynamic mode decomposition (EDMD/KDMD) are seldom applied to large-scale problems primarily due to the difficulty of discerning the Koopman invariant subspace from thousands of resulting Koopman eigenmodes. To address this issue, we propose a framework based on multi-task feature learning to extract the most informative Koopman invariant subspace by removing redundant and spurious Koopman triplets. In particular, we develop a pruning procedure tha
    

