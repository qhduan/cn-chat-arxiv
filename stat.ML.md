# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Synthetic Outcome-Augmented Recursive Learning as a Checkpoint Ensemble: Optimal Weight Selection and Oracle Prediction](https://arxiv.org/abs/2612.22799) | 该论文首次将合成结果增强的递归学习精确表示为训练路径上不同时刻预测的带符号检查点集成，并据此提出自适应加权方法，通过最优权重选择实现抵消预测误差、达到Oracle级别的预测性能。 |
| [^2] | [Closing the Horizon Gaps in Sample-Efficient Offline Reinforcement Learning with Function Approximation](https://arxiv.org/abs/2612.22753) | 本文揭示了离线强化学习样本复杂度中视界差距的来源，证明其中一个 H 因子是函数逼近下离线数据的信息论固有代价，另外两个 H 因子则源于使用非收敛 FQI 迭代的最后迭代策略，从而部分弥合了已知的 H 到 H^4 之间的理论差距。 |
| [^3] | [Learning Deep Sufficient Representation with Privacy Guarantee](https://arxiv.org/abs/2612.22609) | 该论文提出了PREL-UDE框架，通过U统计量目标函数、双重梯度裁剪和加噪动量聚合技术，在深度充分表示学习过程中为个体记录提供了记录级高斯差分隐私保证，并同时给出了超额风险的理论界。 |
| [^4] | [Preference Alignment for Probabilistic Forecasts: The Decision Rule Matters More Than the Objective](https://arxiv.org/abs/2612.22554) | 研究发现偏好对齐对概率预测的价值取决于下游决策规则而非对齐目标——在成本最优分位数处消费预测时只需校准的分位数回归，而固定读取中位数造成的损失（可达51%，可在部署前以Bregman散度计算）几乎能被临界比率训练、单参数混合或自适应共形重校准等简单生产者侧修正完全挽回。 |
| [^5] | [Latent Ring Inference Across Small-World Network Models](https://arxiv.org/abs/2612.22517) | 该论文针对小世界网络中的潜在环模型给出了密度、衰减和距离无关底限可一致估计的条件，并证明MCMC在估计距离衰减轮廓上（误差6.3%）显著优于谱排序（13.5%）和似然精化（26.7%）方法。 |
| [^6] | [Beyond Least Squares: Uniform Approximation and the Hidden Cost of Misspecification](https://arxiv.org/abs/2612.22499) | 该论文以总体投影的勒贝格常数刻画误设线性回归中最坏情形的误差放大，给出最小二乘的有限样本界与标量岭回归的极小极大限制，并提出通过最小化经验勒贝格常数的加权估计器来降低放大效应，同时给出包含正交基估计显式代价的预言不等式。 |
| [^7] | [Locally Private Multi-Sampling](https://arxiv.org/abs/2612.22436) | 该论文提出了近似LDP和Rényi-LDP下局部隐私多重采样的原则性框架，通过推导闭式极小极大最优单样本采样器并进行紧密组合，实现了隐私曲线的精确刻画，获得了更优的隐私-效用权衡。 |
| [^8] | [Wasserstein Error Bounds for Gaussian Moment Closure in Finite Stochastic Neural Networks](https://arxiv.org/abs/2612.22212) | 该论文为有限随机神经网络中的高斯矩闭合方法建立了 Wasserstein 误差界，通过正交激活投影分离非线性与随机权重误差贡献，并证明了有界曲率激活函数及带确定性门控裕度的 ReLU 网络具有二阶小噪声精度。 |
| [^9] | [A Stability Theory of Cross-Validation: Bias and Variance in High Dimensions](https://arxiv.org/abs/2612.22189) | 本文提出了一个通用的非渐近稳定性框架，通过预测风险稳定性和中心化预测损失稳定性两种概念刻画高维比例机制下 $k$ 折交叉验证的偏差与方差，并证明对于一大类光滑强凸的正则化经验风险最小化器，其偏差和估计误差方差分别为 $\tilde{O}(k^{-1})$ 和 $\tilde{O}(n^{-1})$。 |
| [^10] | [Invariant Distributional Prediction: A Generative Approach under Exogenous Shifts](https://arxiv.org/abs/2612.22164) | 本文提出InvDIV，一种分布工具变量（DIV）方法的生成式不变扩展，在外生变量引起分布偏移且存在隐藏混杂的情况下学习跨偏移稳定的预测分布，并通过正则化程序在总体最优解中选择最具预测性的模型。 |
| [^11] | [Flow-based Nonparametric Instrumental Variables Regression: Estimation, Inference, and Structural Gradient Recovery](https://arxiv.org/abs/2612.22091) | 该论文提出一种基于条件流匹配的非参数工具变量回归方法，通过流模型学习内生协变量与结果变量的条件分布，从而高效估计结构函数并通过对拟合网络求导实现结构梯度的恢复。 |
| [^12] | [Predict and Intervene: What Interventional Training Adds to a Tabular Foundation Model](https://arxiv.org/abs/2612.22012) | 该研究在表格基础模型 TabPFN-3.5 上仅新增 120 万个参数，并基于结构因果模型先验进行配对事实/干预数据的干预训练，得到的 IPFN 在因果效应估计上显著超越其原始起点和 14 个基线方法，尤其在协变量重叠不足时优势最为突出。 |
| [^13] | [Explainability-Guided Diversity for Unsupervised Anomaly Detection Ensembles](https://arxiv.org/abs/2612.21927) | 本文提出将无监督异常检测集成的多样性评估从传统的一维异常分数转向基于可解释性方法的特征归因与边际效应，并通过大规模基准实验（80个数据集、14个UAD模型、8种多样性指标）系统分析了基于解释的多样性与集成性能之间的关系。 |
| [^14] | [Can a model pretrained on synthetic data accurately estimate statistics for places that surveys barely reach?](https://arxiv.org/abs/2612.21724) | 研究表明，基于合成数据预训练的表格基础模型TabPFN无需针对具体应用进行定制，就能在小样本区域（中位数样本量仅3到30人）的均值估计上达到与定制线性混合模型同等的精度。 |
| [^15] | [Functional Minimax Adaptation for Robust Augmentation of Randomized Trials with External Controls](https://arxiv.org/abs/2612.21641) | 提出了一种泛函自适应极小极大估计量，通过利用协变量加权差异测量而非估计整个差异函数，实现随机试验与外部对照结合时的稳健增强。 |
| [^16] | [MARL-CD: Cooperative Multi-Agent Reinforcement Learning for Causal Discovery](https://arxiv.org/abs/2612.21466) | MARL-CD 提出将因果发现中的DAG学习建模为严格DAG流形上的变量级马尔可夫博弈，为每个变量分配一个参数共享的智能体并配备完整的单步图编辑操作符，从而在每一步保证100%无环性，同时克服了现有单智能体强化学习方法在信用分配、解码复杂度和数据条件化方面的权衡缺陷。 |
| [^17] | [How Many Bits Do Activation Crossings Reveal in ReLU Training?](https://arxiv.org/abs/2612.21363) | 本文从信息论角度证明，预测有限宽度ReLU网络的训练动态时，除初始函数和NTK之外所需的额外比特数由“激活穿越”单元（训练中在训练输入处激活状态发生切换的单元）决定。 |
| [^18] | [Notes to self: Dissecting self-written memory in language model planning](https://arxiv.org/abs/2612.21278) | 该研究通过三组对照实验首次将语言模型自写记忆的收益分解开来，证明在推箱子规划中保留笔记相比写后丢弃可稳定提升10-14个百分点的解决率。 |
| [^19] | [A Bayesian-Neural Small Area Estimation Framework for Food Crisis Forecasting with High-Frequency Household Surveys](https://arxiv.org/abs/2612.21233) | 该论文提出BYM-N贝叶斯-神经小区域估计模型，结合BYM2空间先验、领域信息神经编码器、小区域锚定机制和危机加权欠预测惩罚，利用稀疏的高频家庭电话调查提前三个月预测二级行政区粮食危机，相比历史基线平均每月可减少约930万粮食不安全人口的漏检。 |
| [^20] | [Learning rate selection for generalized Bayesian posteriors by covariance matching](https://arxiv.org/abs/2612.21191) | 本文提出通过协方差匹配来选择广义贝叶斯后验的学习率，最优学习率具有闭式解，能在计算成本远低于广义后验校准的情况下实现接近名义水平的可信区间覆盖率。 |
| [^21] | [Statistical Views on Average Precision: Confidence Intervals and Test-Set Sizes](https://arxiv.org/abs/2612.21154) | 该论文将平均精度视为评分与标签联合分布泛函的插件估计量，由此推导出具有渐近覆盖保证的置信区间、基于期望阳性样本数的测试集规模公式，以及比 bootstrap 快 250-800 倍的高效标准误计算方法。 |
| [^22] | [Neural Estimation with Deep Sets: Sample-Size Transfer and Statistical Efficiency](https://arxiv.org/abs/2612.21119) | 该论文通过建立Deep Sets神经估计与广义矩方法之间的理论联系，从理论上解释了“样本量迁移”现象，即用较小训练样本量训练的Deep Sets神经估计器无需重训即可直接应用于更大推断样本量的数据且保持统计精度。 |
| [^23] | [Clustering in Hybrid Self-Attention Dynamics with Recurrent Memory](https://arxiv.org/abs/2612.21111) | 这篇论文从理论上证明，在 Transformer 的自注意力动力学中引入循环记忆（如各向异性记忆或状态依赖门控）可以产生稳定的非共线平衡点，使 token 在无限深度下保持不同方向，而单独使用注意力或记忆机制均无法实现这一效果。 |
| [^24] | [Nearly Optimal Online PCA with Linear Memory](https://arxiv.org/abs/2612.21107) | 本文证明在初始化时从重尾分布中抽取单个随机步长的 Oja 算法，首次在仅需线性内存（存储单个向量）且无额外计算开销的条件下，实现了在线 PCA 的几乎最优 $O(\sqrt{T\log n\log T})$ 遗憾保证。 |
| [^25] | [Learning Sparse Covariate Adjustments for Fast and Interpretable Multiple Testing](https://arxiv.org/abs/2612.21098) | 提出 SERA 方法，将假设证据表示为 p 值参考函数加上稀疏协变量调整，一次学习后用 Selective SeqStep+ 校准固定排序，实现了快速、可解释且在有限样本下严格控制错误发现率的多重检验。 |
| [^26] | [Sparsity-Promoting Polynomial Transport Maps for Bayesian Model Updating](https://arxiv.org/abs/2612.21087) | 本研究系统比较了多项式传输映射中的多种稀疏化促进策略（包括不同基函数截断方式、自适应基函数扩展和 ℓ1-ℓ2 正则化），以在精度与计算成本之间寻求最优权衡。 |
| [^27] | [When Does Data Mixing Superscale?](https://arxiv.org/abs/2612.21025) | 该论文通过高斯线性回归刻画了数据混合“超缩放”（即用更少的混合数据获得优于单一数据源的学习极限）的收益与限制，揭示了混合增益取决于数据源间任务相关信息的重叠方式、糟糕的数据源组合在随机获取下会拖慢平均学习、以及互补性中的零密度间隙会阻碍最优极小极大缩放，并将结论扩展至自监督学习。 |
| [^28] | [Normal Is Relative: Time-Series Anomaly Detection as In-Context Comparison](https://arxiv.org/abs/2612.20787) | 该论文提出ICAD——一个仅需0.37 GPU小时训练一次的270万参数transformer，通过将待测时间序列窗口与同一序列中的正常参考窗口进行上下文内比较来检测异常，无需为每个系统单独拟合或标注正常数据，在三个公开基准的五个赛道中的四个上取得最高VUS-PR分数。 |
| [^29] | [Uncovering Incentives in Large Populations: Statistical Foundations of Inverse Mean-Field Games](https://arxiv.org/abs/2612.20665) | 本文为熵正则化均值场博弈中的离线逆强化学习建立了系统的统计理论：给出可识别奖励集合的精确线性刻画与唯一识别的秩条件，并构建适用于点识别与部分识别的统一估计框架，实现 $\widetilde{\mathcal O}(N^{-1/2})$ 的最优收敛速率及有效置信集合。 |
| [^30] | [Depth Separation for Norm-Constrained ReLU Networks and a Conjecture of Yang and Zhou](https://arxiv.org/abs/2612.20642) | 本文推翻了Yang和Zhou关于范数约束ReLU网络在固定深度下逼近Hölder球的界是最优的猜想，证明了当宽度可增长时，双隐层网络在相同范数预算下能获得严格优于单隐层网络的逼近速率。 |
| [^31] | [A Lower Bound of Order $H^2 S\sqrt{K}/\varepsilon$ on Minimax Regret in Locally Private Tabular Reinforcement Learning: A Negative Answer to Richard's Main Open Question](https://arxiv.org/abs/2612.20637) | 本文在局部隐私表格强化学习中证明了阶为 $H^2 S\sqrt{K}/\varepsilon$ 的极小极大遗憾下界（比上下文老虎机归约的界改进 $H$ 倍），从而否定了Richard关于其推论1下界紧致性的开放问题。 |
| [^32] | [Narrowing the Sequential Calibration Gap from Both Sides](https://arxiv.org/abs/2612.20611) | 本文通过让预测者追踪观测残差而非期望残差的新归约方法，将序贯校准最优期望误差的上下界差距从 Ω(T^0.54389)–O(T^0.66295) 收窄至 Ω(T^0.5548)–O(T^0.65574)，并揭示了进一步缩小该差距的内在障碍。 |
| [^33] | [Inferring the Winner among Dependent Binomials](https://arxiv.org/abs/2612.20565) | 本文提出了一个基于成对方差与成对复杂度自适应的新框架，通过构建成对经验Bernstein置信集合，为相依二项变量间的优胜者推断提供包含真正最优程序的统计有效置信保证。 |
| [^34] | [Value Before Disclosure: Data Valuation under Local Differential Privacy](https://arxiv.org/abs/2612.20504) | 提出了局部差分隐私估值框架PIVOTS，使数据提供者无需披露原始记录即可在本地估计自身数据对买方任务的价值，并给出了均方误差上界、匹配的极小极大下界以及部分特征公开情形下的理论保证。 |
| [^35] | [Transformers Learn to Optimize In-Context Harnesses](https://arxiv.org/abs/2612.20328) | 本文证明单层线性注意力 Transformer 可通过闭环逐轮训练学会优化上下文内辅助程序，使冻结的线性注意力执行器无需谱信息即可达到加速的切比雪夫收敛速率。 |
| [^36] | [Smooth and Sparse Principal Components for Hybrid Functional and Vector Data](https://arxiv.org/abs/2612.20306) | 该论文提出了一种针对函数型与向量型混合数据的主成分分析新框架，利用数据算子奇异值分解中得分与载荷相互分离的结构，将函数载荷的粗糙度惩罚与各载荷及得分的稀疏性惩罚统一结合，从而同时获得平滑的曲线模式、精简的标量特征列表和稀疏的样本得分。 |
| [^37] | [A Matrix Gordon Inequality for Non-Convex Min-Max Problems via Nested Gibbs Measures](https://arxiv.org/abs/2612.20278) | 该论文提出基于两层嵌套吉布斯测度的插值方法，首次在无任何凸性假设下，将Gordon极小极大比较原理推广到通过完整k×k Gram矩阵耦合的非凸矩阵极小极大问题。 |
| [^38] | [A Frozen Gaussian Comparison for High-Dimensional Training Dynamics](https://arxiv.org/abs/2612.20275) | 本文提出一种应用于整条训练轨迹的“冻结”高斯比较技术，严格证明了高维比例极限下梯度训练动力学的动力学平均场理论（DMFT）并给出收敛速率。 |
| [^39] | [Sharp minimax rates for estimating Gaussian mixture scores under tail constraints](https://arxiv.org/abs/2612.20249) | 该论文在混合变量满足尾部约束的条件下，给出了高斯混合得分估计的极小极大最优速率 $\min\{1,B^{1+d/2}/\Phi(r)\}$，构造了基于加权多项式拟合截断对数梯度的显式最优估计量，并证明了匹配的下界。 |
| [^40] | [Mean-Field Control for Generative Modeling: Sinkhorn Penalization and Convergence Analysis](https://arxiv.org/abs/2612.20238) | 本文提出了一种以 Sinkhorn 散度惩罚强制终端分布匹配的平均场控制生成建模框架，证明了对任意惩罚参数解的存在唯一性，以及当惩罚参数趋于无穷时软约束泛函 Γ-收敛于硬约束问题且终端分布律随之收敛。 |
| [^41] | [The Harder-Narasimhan Filtration of Training Dynamics](https://arxiv.org/abs/2612.20162) | 该论文将代数几何中的Harder-Narasimhan滤过引入训练动力学分析，证明在Fenchel-Young损失与镜像流下训练残差服从线性规律，谱模式按由权重与衰减率决定的稳定性顺序被依次学习，并在惰性区域的小型全连接与卷积网络上对这一顺序给出了事后认证的实验验证。 |
| [^42] | [From Bounded Priors to First-Hitting-Time SDEs: Aligning Survival Foundation Models to Real-World Cohorts](https://arxiv.org/abs/2612.20135) | 提出一种首达时间SDE先验，通过连续漂移相变统一常规衰减、重尾、交叉曲线、多模态风险与治愈平台等真实世界生存模式，使生存基础模型无需离散化误差即可适配真实世界队列。 |
| [^43] | [The Hierarchical Data Hypothesis: Testing Coarse-to-Fine Organization in Data Distributions](https://arxiv.org/abs/2612.20107) | 该论文首次正式提出“层级数据假设”，并在不拟合模型的情况下用能量距离验证了图像、文本、语音等多模态数据分布中广泛存在由粗到细的层级组织结构。 |
| [^44] | [Tight Bounds for Vertically Distributed Differentially Private Covariance Estimation via a Quasi-Gaussian Exponential Mechanism](https://arxiv.org/abs/2612.20070) | 本文提出准高斯指数机制（Q-GEM），通过裁剪个体对齐得分在保持纯差分隐私的同时统计模拟高斯机制，并据此为垂直分布式差分隐私协方差估计建立了紧致的极小极大样本复杂度界。 |
| [^45] | [Optimal Model-Free Sample Complexity for Time-Homogeneous MDPs](https://arxiv.org/abs/2612.20059) | 本文提出了基于二分调度值迭代的无模型算法，使折扣型和平均奖励型时齐MDP的样本复杂度首次达到与基于模型算法相匹配的最优界（仅差对数因子），且具有更低的内存开销。 |
| [^46] | [Amortized Generalized Degrees of Freedom for Total Variation Denoising](https://arxiv.org/abs/2612.20031) | 本文提出用神经代理模型直接从观测数据和正则化参数预测二维全变分去噪的广义自由度，将昂贵的蒙特卡洛扰动估计成本摊销到离线训练中，在不改变TV求解器的前提下实现了与蒙特卡洛参考值高度一致（R²=0.996）的基于风险的参数选择。 |
| [^47] | [Unbiased Estimation of the Fr\'echet Inception Distance Between Gaussian Feature Distributions](https://arxiv.org/abs/2612.19971) | 本文首次构建了多元高斯分布间平方Wasserstein-2距离的精确无偏估计量，将FID估计的偏差降低超过99.8%，运行速度比旧有偏差修正方法快7.7倍。 |
| [^48] | [Bayes Prior Selection by Alpha Divergence](https://arxiv.org/abs/2612.19966) | 本文利用alpha散度定义风险函数，证明了在统计决策理论框架下贝叶斯规则族在预测规则族中是本质完备的，从而为贝叶斯先验选择提供了理论依据。 |
| [^49] | [GRAB: Risk-Aware Online Decision Making with High-Dimensional Covariates](https://arxiv.org/abs/2612.19912) | 本文提出基于高维分位数回归的GRAB算法，无需探索和噪声矩假设即可实现风险感知的上下文老虎机决策，并取得与理论下界匹配的Õ(√(Ts₀))分位数遗憾。 |
| [^50] | [Finite-Sample Correspondences between Variational Gradient Estimators and Interacting Particle Flows](https://arxiv.org/abs/2612.19854) | 该论文揭示了变分梯度估计器的选择如何决定经验粒子流的具体形式（STL诱导分数形式SVGD、重参数化诱导散度形式矩阵SVGD），并将此对应关系推广至IWAE，同时给出了有限样本下的自相互作用偏差界与收缩性分析。 |
| [^51] | [Gaussian Process Regression with Fairness Objectives](https://arxiv.org/abs/2612.19818) | 本文提出了一个原创的高斯过程回归框架，通过条件化高斯过程施加统计均等约束、借助核函数实现无差别对待，从而以可解释的方式同时兼顾准确性、统计均等和无差别对待三个公平性目标，并提出了考虑公平性约束矫正性质的超参数调优方法。 |
| [^52] | [Annealed Adaptive R\'enyi Divergence for High-dimensional Variational Inference](https://arxiv.org/abs/2612.19714) | 本文提出退火自适应Rényi散度方法，通过分析路径梯度估计器在高维下的信噪比，并结合退火与动态散度调整，同时稳定梯度估计并缓解变分推断中的模式坍塌问题。 |
| [^53] | [Robust Tensor Autoregression with Heavy-Tailed Losses](https://arxiv.org/abs/2612.19659) | 该论文提出了一种鲁棒张量自回归（TAR）框架，将低秩Tucker分解与可在凸Huber损失和非凸log-Huber损失之间插值的平滑鲁棒损失族相结合，并通过IRLS交替最小化和热启动共轭梯度法高效求解，同时解决了高维时间序列建模中的过参数化和对重尾噪声敏感的问题。 |
| [^54] | [Exponentially Sharp Mixing Bounds for Non-Convex Projected Langevin Monte Carlo](https://arxiv.org/abs/2612.19641) | 本文为紧致凸域上平滑非凸势能的投影朗之万蒙特卡洛建立了 O(√Λ e^(Λ/8) log Λ) 的混合时间上界，并通过一维凹二次势能的下界构造证明其指数依赖性在忽略对数因子时是最优的。 |
| [^55] | [Information Geometry of Neyman Orthogonality: Finite Displacements and Higher-Order Structure in Double/Debiased Machine Learning](https://arxiv.org/abs/2612.19627) | 该论文利用信息几何为双重/去偏机器学习中的尼曼正交化建立了几何基础，通过得分输运与有限位移恒等式揭示Amari-Chentsov张量对高阶冗余敏感性的控制作用，并刻画了偏离真值处的精确尼曼正交性及其实现方法。 |
| [^56] | [When Are Lifted Schr\"odinger Bridges between Gaussian Mixtures Optimal? Sharp Asymptotics and Two-Sided Bounds](https://arxiv.org/abs/2612.19588) | 本文给出了提升构造在高斯混合间薛定谔桥中的最优性判据与精确误差刻画：低噪声极限下相对误差收敛到显式常数（仅当单一仿射映射连接等权分量时为零），而固定噪声下误差随分离度呈现 e^{-cs²} 或线性增长的两种渐近率及双侧界。 |
| [^57] | [Tree-based transformed gradient boosting](https://arxiv.org/abs/2612.19355) | 该论文提出变换梯度提升（TGB）统一框架，通过下降方向的选择将GBM、NgBoost和XGBoost纳入同一体系，给出了使用树作为基学习器时收敛的充要条件，并证明加入适当权重的NgBoost（WNGB）实质上等价于XGBoost的一种形式。 |
| [^58] | [Mean-Field Variational Training of Bayesian Convolutional Neural Networks](https://arxiv.org/abs/2612.19337) | 本文将基于平均场分析、只保留期望损失梯度主导阶贡献的Minimal-VI训练方案扩展到卷积神经网络，在单目深度估计任务中大幅降低了贝叶斯卷积神经网络变分训练的计算开销。 |
| [^59] | [Adaptive banding and tapering estimation for high-dimensional covariance matrices under operator norm](https://arxiv.org/abs/2612.19313) | 本文提出一种用于带宽选择的双指标信息准则，使带状化与锥形化估计器在算子范数下对一般可带状协方差矩阵以及Toeplitz协方差矩阵（含其逆矩阵）均能自适应地达到极小化最优估计速率。 |
| [^60] | [Separating Batch Drift from User Awareness: Identification Limits and Interleaved Designs for LLM Audits](https://arxiv.org/abs/2612.19213) | 本文指出利用顺序API批次与小规模匿名对照来审计大模型“用户感知”行为存在统计陷阱，并在复现2026年Transluce基准确认AI研究员偏移主要结论成立的同时，揭示了三个识别极限，主张采用交错设计以分离批次漂移与用户感知效应。 |
| [^61] | [Predicting Brain Functional Connectivity beyond Population Mean from SNP Profile](https://arxiv.org/abs/2612.19108) | 该论文识别了从SNP预测脑功能连接时模型“向均值坍缩”这一在常规评估中难以察觉的失效模式，并通过条件稀疏恢复分析、可控合成基准以及因子重构头辅助损失来量化、审计和缓解该问题，从而实现超越群体均值的个体化功能连接预测。 |
| [^62] | [Superposition and Dilution of Language-Model Watermarks under Multi-Teacher Distillation](https://arxiv.org/abs/2612.19098) | 该论文为多教师蒸馏场景下的语言模型水印建立了理论模型，证明持有独立密钥的多个教师水印互不干扰、均可保持可检测性，唯一代价是信号稀释——对于红绿水印，检测所需令牌量随等权重教师数量 K 呈二次增长。 |
| [^63] | [Implementing Equivariant Neural Networks: A Survey of Representations, Operators, and Readouts](https://arxiv.org/abs/2612.19084) | 本文是一篇从数学角度系统梳理等变神经网络的综述，以特征表示、等变算子和读出映射三大模块为组织框架，统一关联了从张量网络、群卷积到几何代数等多种实现方式，并厘清了等价实现与受限算子族之间的关键区别。 |
| [^64] | [Causal Fairness under Distribution Shifts: Invariance Classes](https://arxiv.org/abs/2612.18836) | 该论文提出因果不变类框架，刻画了在分布偏移下因果公平的线性预测器何时仍保持公平：当敏感属性对中介变量的平均效应被保持时可采纳性得以维持，否则以线性方式失效。 |
| [^65] | [Which Way Does the Bias Go? The Implied Objectives of Reward-Dependent Sampling in RLVR](https://arxiv.org/abs/2612.14065) | 本文提出“隐含目标演算”框架，证明DAPO的动态补充策略并不改变相对prompt权重、固定规模估计器只能实现多项式prompt权重，并据此提出可实现更灵活目标的自适应stopped-sum估计器。 |
| [^66] | [Impact of the shape parameter on the maximum likelihood estimator of the covariance matrix for the $t$- distributions](https://arxiv.org/abs/2612.13076) | 针对形状参数未知的矩阵变量t分布协方差矩阵MLE问题，提出代入策略，用Fisher信息度量距离显式刻画形状参数误设导致的渐近估计误差并给出上界，同时设计了三种估计形状参数的高效方法。 |
| [^67] | [Small Steps or Many Trees? An Exact Theory of Boosting in High Dimensions](https://arxiv.org/abs/2612.10720) | 该论文用随机矩阵理论推导出高维梯度提升的精确测试准确率公式，证明学习率并非正则化器而只是缩放随机基学习器的噪声，并揭示每轮平均 M 棵随机树等价于将学习率除以 M，从而可将训练轮数减少 M 倍以加速分布式训练。 |
| [^68] | [Covariance Maximum Likelihood Estimation for Matrix-Variate $t$-Distributions: A Unified Treatment Across Sample Regimes](https://arxiv.org/abs/2612.09275) | 本文提出了一个统一的样本条件，证明了对任意维数 n 和 p，矩阵变量t分布的协方差极大似然估计量均存在且唯一，并在此基础上建立了其强一致性与渐近正态性，统一并推广了此前已知的特殊情形结果。 |
| [^69] | [Portfolio Optimisation with Causal Networks](https://arxiv.org/abs/2611.39911) | 该论文提出了一类利用因果图边方向信息的新型层次化投资组合配置器，并将因果图相比相关矩阵带来的性能提升分解为骨架结构与边方向两个组成部分进行评估。 |
| [^70] | [Neural Network Operators, Shape Properties, Iteration and Associated Markov Chains](https://arxiv.org/abs/2611.36527) | 该论文通过递归平均构造保持对称性、单调性和单位分解性质的紧支撑核来生成神经网络算子，证明其导数可用有限差分表示从而保持单调性与高阶凸性，并利用不可约、非周期、可逆的有限马尔可夫链的平稳分布，对归一化算子迭代的极限及唯一不变概率测度给出了显式刻画和概率解释。 |
| [^71] | [Budgeted Subset Selection with a Transferable Learned Value Model](https://arxiv.org/abs/2611.27751) | 提出SALVES框架，将预算约束下的子集选择分解为可跨任务迁移的学习价值模型与基于模拟退火的子集搜索两个组件，摆脱了现有方法对特定应用场景的依赖。 |
| [^72] | [Dynamic bigraphical Mat\'ern--Whittle processes: learning dependence graphs among spatial-temporal fields](https://arxiv.org/abs/2611.18454) | 该论文提出动态双图Matérn–Whittle（DBMW）过程，能够学习多变量时空场之间随时间变化（连边出现、消失甚至改变符号）的依赖图结构，同时支持高斯、计数和二项等多种响应类型，且联合分布可借助图拉普拉斯特征模态高效分解计算。 |
| [^73] | [Temporal Regularized Learning: Self-Supervised Learning Local in Space and Time](https://arxiv.org/abs/2611.17019) | 提出TeReL方法，通过逐样本的纯局部更新（Hebbian前馈与反Hebbian侧向连接）实现空间和时间上均局部化的VICReg式自监督学习，本质上是一种软化的慢特征分析。 |
| [^74] | [Improved Elastic Weight Consolidation as an Optimization Constraint for Continual Learning](https://arxiv.org/abs/2611.16039) | 本文将持续学习重新表述为一种优化约束（CLOC），证明EWC的经验Fisher惩罚是该约束的一阶形式，由此揭示EWC对已拟合良好的样本权重过低的缺陷，并提出改进的EWC方法。 |
| [^75] | [Non-normal Limits and Joint Calibration of Cross-fitted Heterogeneity Tests](https://arxiv.org/abs/2611.15333) | 该文推导了交叉拟合异质性检验统计量在原假设下的非正态极限分布（其方差随折数严格递增），并提出无需重新拟合学习器的联合校准方法来模拟拟合排序与折间比较之间的依赖关系，从而修正检验的过度拒绝或拒绝不足问题。 |
| [^76] | [TorchCurves: Differentiable Parametric Curves](https://arxiv.org/abs/2611.14516) | TorchCurves是一个将B样条和勒让德多项式参数曲线作为可学习基元的可微分PyTorch库，支持端到端优化，可广泛应用于连续特征嵌入、KAN网络和函数回归等任务。 |
| [^77] | [Ambiguous Fits: The Rashomon Effect and Challenges in Scaling Law Estimation](https://arxiv.org/abs/2610.34514) | 本文揭示了神经缩放定律拟合中存在“罗生门效应”——多个本质不同的参数选择都能几乎同样好地拟合数据，但其外推结果在大尺度上差异巨大，并提出确定性分支定界算法来解决这一模糊性问题。 |
| [^78] | [Kernelized Parameter Sensitivity Atlases for Amortized Conditional Interpretability](https://arxiv.org/abs/2610.12737) | 该论文提出 KPSA，通过经验神经正切核的分块分解构建参数组敏感性的核化图谱，用轻量级核函数摊销式地为任意新输入估计敏感性，从而以远低于逐样本反向传播的成本实现输入条件化的模型可解释性。 |
| [^79] | [When Does Action Credit Need Updating?](https://arxiv.org/abs/2609.29007) | 该论文提出成对分支敏感度来判断策略更新引起的漂移是否会推翻原有动作排序，从而仅在必要时利用一阶锚定信用迁移估计器基于旧干预轨迹更新历史动作信用，大幅降低工具使用智能体反复更新的成本。 |
| [^80] | [Change detection with conformal martingales: new optimal constructions, and suboptimality of existing methods](https://arxiv.org/abs/2609.27179) | 本文建立了非可交换数据下共形p值行为的系统理论，证明现有共形鞅变点检测方法在PFA和ARL控制下是次优的（检测延迟可达$\Omega(T)$和$\Omega(\sqrt{\text{ARL}})$），并提出了可证明极小化极大最优的新型共形e-过程和e-检测器。 |
| [^81] | [Sharp spectral norm concentration of sparse random tensors](https://arxiv.org/abs/2609.20520) | 本文证明了稀疏伯努利随机张量谱范数的锐利集中不等式，即当 $np\ge c\log n$ 时谱范数以高概率被 $C\sqrt{np}$ 控制，消除了以往结果中的对数因子，并将结果推广至非齐次采样情形及随机超图模型的无对数第二特征值界。 |
| [^82] | [Flow Duality and Source Geometry for Categorical Generation](https://arxiv.org/abs/2609.10863) | 本文揭示了连续与离散流匹配之间的对偶性——通过逐位置argmax投影可将连续凸插值路径转化为离散凸插值路径，并证明连续源分布的几何设计（高斯、有界均匀、中心负指数等）会显著影响分类生成中的转移时机和词表规模依赖性。 |
| [^83] | [Verdict Instability of OOD Scores under Reference Resampling](https://arxiv.org/abs/2609.00691) | 本文提出“判定不稳定性”这一新概念，通过重采样参考集并用其闭式解（无需拟合参数）来度量OOD检测分数对参考集选择的敏感程度，并揭示远分布外查询的分数恰好落在最可复现的判定上。 |
| [^84] | [Iterative Erasure Counts Depend on the Choice of Coordinates](https://arxiv.org/abs/2608.10566) | 本文证明迭代零空间投影所“擦除”的方向数量（即概念维度计数）并非表示的内在属性，而是依赖于计算投影所选的坐标系；只有将投影度量与探针随坐标系一同变换时，该计数才具有不变性。 |
| [^85] | [Estimating and Testing Kinks in Panel Data Models](https://arxiv.org/abs/2608.07162) | 该论文首次在固定效应面板数据模型中提出一种惩罚最小二乘方法，能够自适应估计未知数量的共同断点日期，并给出断点位置和斜率收敛速率的理论保证。 |
| [^86] | [Wasserstein Mahalanobis Distances for Recovering Latent Geometry](https://arxiv.org/abs/2608.06560) | 本文提出Wasserstein马氏距离，利用最优传输位移场和Wasserstein切空间上的协方差算子，将马氏距离从向量数据推广到概率测度，并能从非线性观测中恢复潜在参数的马氏几何。 |
| [^87] | [A Unified Kullback--Leibler Divergence Analysis of Generative Diffusion Models via Entropy Production Rate](https://arxiv.org/abs/2608.02406) | 本文提出基于熵产生率的统一误差分析框架，将生成扩散模型的终端KL散度分解为初始化、分数近似和时间离散三类误差，为Euler–Maruyama采样器证明了O(n h²)的更优收敛速率并将迭代复杂度降至O(√n)，同时统一了分数SDE、概率流ODE、流匹配和随机插值等多种生成模型方法。 |
| [^88] | [Conformalized Rate-Adaptive Sensing](https://arxiv.org/abs/2607.26887) | 该论文提出共形化速率自适应感知（CoRAS）方法，通过图像重建路径预测并共形校准目标停止时间，为每张图像自适应确定满足重建精度所需的采样或压缩速率，并提供了具有覆盖保证与采样率上界的理论保证。 |
| [^89] | [Projective Maximum Entropy: Universality and Acceptance-Region Calibration](https://arxiv.org/abs/2607.16547) | 该论文在非负测度的射影空间上重新表述最大熵原理，证明了同一归一化幂泛函的所有可容许单调变换在线性矩约束下具有相同最优解的普适性定理，从而统一了 Tsallis 熵、Rényi 熵等多种散度构造，并通过规定的接受区域来校准有界支撑参考分布的变形参数。 |
| [^90] | [Linear Independent Component Analysis via Optimal Transport](https://arxiv.org/abs/2607.14081) | 本文提出以数据线性投影到标准高斯分布的平方 Wasserstein 距离作为 ICA 对比函数，并证明该距离在投影恰好恢复出独立成分时达到最大、且与任何真实混合信号之间都存在显式间隔，从而为线性独立成分分析建立了一种基于最优传输的新方法。 |
| [^91] | [Long-Memory Reservoir Computing for Data-Scarce Dengue Forecasting](https://arxiv.org/abs/2607.11272) | 该论文针对数据稀缺的登革热预测问题，提出长记忆储备池计算方法，克服了标准闭环回声状态网络在稳定条件下仅具统计短记忆的局限，将长程时间依赖性与非线性动态建模相结合，适用于短、噪声大、非平稳的发病时间序列。 |
| [^92] | [CuBAS: Curvature-Based Adaptive Sampling](https://arxiv.org/abs/2607.03145) | 该论文提出CuBAS，一种基于曲率的自适应采样方法，利用k近邻图上Potts场的节点级Rao得分统计量在低标注预算下筛选最有价值的训练样本，并从理论上证明了其标签纠错滤波与类分层分配的方差优势，在60个OpenML数据集上优于八种对比方法。 |
| [^93] | [Optimized Sequential Testing for Binary Ensemble Classifiers](https://arxiv.org/abs/2606.15237) | 本文提出基于序贯检验的集成分类器加速方法，通过顺序评估基模型并在出现明显多数时提前停止，在控制与完整集成分歧率的前提下最小化执行的基模型数量，并证明最优策略可通过线性规划高效求解。 |
| [^94] | [Out-of-Distribution generalization of quantile regression with heavy tailed inputs: an SVM approach](https://arxiv.org/abs/2606.00265) | 该论文提出了一种基于支持向量机（SVM）与再生核希尔伯特空间的极端分位数回归新框架，通过聚焦极端观测的角度分量，实现了重尾协变量输入下分位数回归的分布外泛化，可处理高维非线性情形及无界响应变量，并给出了有限样本学习理论保证。 |
| [^95] | [Pessimistic Offline Policy Learning under General Risk Functionals: A Distributional Approach](https://arxiv.org/abs/2605.15620) | 该论文提出了一个统一的分布框架，通过估计整个奖励分布来优化一般Lipschitz连续风险泛函，建立了可容纳无界重要性权重的集中不等式，并由此得到悲观风险敏感学习算法，其次优性界仅依赖于最优策略的重叠度且达到极小极大最优速率。 |
| [^96] | [How to Scale Mixture-of-Experts: From muP to the Maximally Scale-Stable Parameterization](https://arxiv.org/abs/2605.14200) | 该论文针对专家混合架构的三种共同缩放情形，推导出满足μP要求的SGD、Adam和Muon参数化并通过动力学平均场理论刻画其极限梯度流动力学，同时揭示标准μP方法无法可靠地实现随规模的单调改进和稳健的学习率迁移。 |
| [^97] | [Divide-and-Conquer Causal Structure Learning in the Possible Presence of Latent Variables](https://arxiv.org/abs/2605.10651) | 提出DiCoLa分治因果发现框架，将分治策略首次扩展到存在潜在变量的场景，通过递归分解子问题并重构全局结构，同时具备理论上的可靠性与完备性保证，显著提升高维因果发现的效率。 |
| [^98] | [Core-Halo Decomposition: Decentralizing Large-Scale Fixed-Point Problems](https://arxiv.org/abs/2605.08681) | 提出“核心-晕轮”分解方法，通过将写所有权与只读评估上下文分离来消除严格分解截断块间依赖所导致的结构性偏差，从而在去中心化多智能体系统中忠实实现大规模不动点问题的求解。 |
| [^99] | [Sharper Guarantees for Misspecified Kernelized Bandit Optimization](https://arxiv.org/abs/2605.05967) | 本文证明对于一大类核函数，误设核化老虎机优化中的误设放大可从核复杂度增长降低为对数或多对数增长，从而给出更精细的离线与在线性能保证。 |
| [^100] | [Application of Deep Reinforcement Learning to Event-Triggered Control for Networked Artificial Pancreas Systems](https://arxiv.org/abs/2604.26126) | 本文针对观测受限的网络化人工胰腺系统，提出了一种事件触发的深度强化学习控制器设计，以在保证控制性能的同时提升通信效率。 |
| [^101] | [A Self-Contained Proof of the Portmanteau Theorem](https://arxiv.org/abs/2604.00848) | 本文提出了 Portmanteau 定理的一个自包含的循环证明，通过借助 Skorokhod 表示定理与标准收敛定理替代零散的 ε-δ 逼近，使整个论证保持严格的概率性。 |
| [^102] | [Kernel Single-Index Bandits: Estimation, Inference, and Learning](https://arxiv.org/abs/2603.18938) | 提出K-SIEGE算法，将基于Stein方法的指标估计与逆倾向得分加权的核岭回归相结合，首次在单指标模型的上下文老虎机中实现了对指标方向和条件均值奖励的渐近正态推断与置信区域构造。 |
| [^103] | [Trustworthy Predictive Distributions for Tail Events with Semiparametric Diagnostic Transport Maps](https://arxiv.org/abs/2603.11229) | 本文提出半参数化的LADaR框架，通过在输入上进行非参数回归的协变量依赖诊断传输映射，在训练样本有限时为尾部事件提供可解释的诊断和稳健的预测分布校正。 |
| [^104] | [Prediction-Powered Conditional Inference](https://arxiv.org/abs/2603.05575) | 该论文提出一种将RKHS局部化与机器学习预测校正相结合的预测驱动条件推断框架，在标注数据稀缺、未标注数据充足的场景下，对条件均值等条件泛函构造出方差更低且始终有效的估计量与置信区间。 |
| [^105] | [Randomized Kriging Believer for Parallel Bayesian Optimization with Regret Bounds](https://arxiv.org/abs/2603.01470) | 本文提出了一种基于经典克里金信徒启发式的随机化并行贝叶斯优化方法，在保留原始KB低计算复杂度、实现简单、通用性强且支持异步并行等优点的同时，还提供了贝叶斯期望遗憾的理论保证。 |
| [^106] | [Fast and Large-Scale Unbalanced Optimal Transport via its Semi-Dual and Adaptive Gradient Methods](https://arxiv.org/abs/2602.10697) | 该论文证明熵正则非平衡最优传输的半对偶形式的局部条件数仅为O(1/ε)而非最坏情况下的n/ε，消除了对问题规模的病态依赖，从而使其非常适合自适应梯度方法并实现了快速的大规模UOT求解。 |
| [^107] | [Plug-In Classification of Drift Functions in Diffusion Processes Using Neural Networks](https://arxiv.org/abs/2602.02791) | 该论文提出一种用神经网络估计扩散过程中各类别漂移函数的插件式多类分类器，并建立了超额误分类风险的收敛速率，证明利用扩散结构能获得优于直接基于轨迹分类的保证。 |
| [^108] | [Autotune: fast, accurate, and automatic tuning parameter selection for Lasso](https://arxiv.org/abs/2512.11139) | 该论文提出autotune方法，通过在回归系数与噪声标准差之间交替优化带惩罚的高斯对数似然，实现Lasso调优参数的全自动选择，在低信噪比情形下比现有方法更快且具有更优的泛化性能和模型选择效果。 |
| [^109] | [Matching correlated VAR time series](https://arxiv.org/abs/2511.18553) | 本文提出匹配相关VAR时间序列的概率框架，通过最大似然估计将其转化为置换上的二次优化问题，将经典的独立点云匹配问题推广到了时间序列领域。 |
| [^110] | [Gradient Prediction with Control Variates in the Cheap-Forward Regime](https://arxiv.org/abs/2511.05187) | 该论文提出用降精度、推理风格的程序预测梯度，并通过控制变量将大量预测与少量精确梯度结合，使近似误差转化为方差而非偏差，从而在集群推理资源足够廉价时降低语言模型训练的成本。 |
| [^111] | [Fisher-Information Tracking for Adaptive Sequential Estimation](https://arxiv.org/abs/2510.07862) | 本文刻画了自适应序贯估计在固定预算与固定置信度两种设定下的基本性能极限，证明两者均由预言机实验的费舍尔信息决定，并表明经典的费舍尔信息跟踪插件策略在固定预算下能达到最优误差指数。 |
| [^112] | [Interpretable Self-Supervised Learning via Representer Landmarks and Nystr\"om Approximation](https://arxiv.org/abs/2509.24467) | 该论文提出了KREPES统一框架，通过将神经切线核近似与核表示定理相结合，用“表示定理地标”解析解释SimCLR、BYOL、VICReg等自监督学习方法学到的潜在空间，并引入新指标量化表示透明度，从而在无监督下直接审计潜在空间并揭示算法偏差。 |
| [^113] | [Deterministic Policy Gradient for Reinforcement Learning with Continuous Time and Space](https://arxiv.org/abs/2509.23711) | 该论文为连续时间强化学习提出确定性策略梯度方法，推导出以优势速率函数期望梯度表达的策略梯度公式，并通过鞅刻画构建了可计算的梯度估计器，从而避免了随机策略方法所需的高频采样和高方差问题。 |
| [^114] | [Dimension Agnostic Credibility Testing and Repair of Survey Data through the Lens of Regression](https://arxiv.org/abs/2508.20616) | 该论文提出了一种基于任务的调查数据可信性评估方法，通过引入模型特定的距离度量并设计面向回归模型的验证算法，实现了样本复杂度与数据维度无关的可信性检验。 |
| [^115] | [Quantum Geometry of Data](https://arxiv.org/abs/2507.21135) | 本文首次完整建立了量子认知机器学习（QCML）的矩阵几何框架及其数学基础，将数据编码为希尔伯特空间中的量子几何，直接从数据导出内蕴维度、量子度规与贝里曲率等几何拓扑结构，并提出矩阵拉普拉斯算子作为避免维度灾难、保持几何性质的图嵌入替代方法。 |
| [^116] | [Covariance Projected Spectral Clustering for High-Dimensional Anisotropic Mixtures: Practical Algorithm and Optimal Rates](https://arxiv.org/abs/2502.02580) | 提出了协方差投影谱聚类（COPO）算法，通过谱嵌入结合协方差感知的伪似然重分配步骤，在高维各向异性混合聚类中实现计算高效并达到最优统计速率。 |
| [^117] | [Deep Transfer Learning: Model Framework and Error Analysis](https://arxiv.org/abs/2410.09383) | 本文提出了一种新的深度迁移学习框架，能够分离并利用多领域数据中的共享特征与领域特定特征，明确刻画上游特征对下游任务的贡献以增强可解释性，并给出了下游任务的误差收敛速率分析。 |
| [^118] | [Towards Complete Causal Explanation with Expert Knowledge](https://arxiv.org/abs/2407.07338) | 该论文提出了利用专家方向知识限制极大祖先图马尔可夫等价类的方法，通过证明等价类性质（包括Ali等人2009年的猜想）、提出新的可靠图形方向规则、并给出相应算法，实现了以受限本质祖先图唯一表示包含专家知识的因果结构。 |
| [^119] | [From Linear to Linearizable Optimization: A Novel Framework with Applications to Stationary and Non-stationary DR-submodular Optimization](https://arxiv.org/abs/2405.00065) | 本文提出上可线性化/可二次化函数的新框架及通用元算法，将线性/二次最大化算法统一转换为凹优化和DR-次模优化算法，并在多种反馈设置下获得了动态和自适应遗憾保证，改进了现有最优结果。 |
| [^120] | [Taming Nonconvexity in Kernel Feature Selection -- Favorable Properties of the Laplace Kernel](https://arxiv.org/abs/2106.09387) | 本文通过研究核特征选择优化问题的完整景观，证明使用拉普拉斯核（及其他ℓ1核）的特征选择目标函数具有高斯核等ℓ2核所不具备的统计保证，从而解决了非凸优化只能收敛到局部极小值所带来的理论错配问题。 |

# 详细

[^1]: 作为检查点集成的合成结果增强递归学习：最优权重选择与Oracle预测

    Synthetic Outcome-Augmented Recursive Learning as a Checkpoint Ensemble: Optimal Weight Selection and Oracle Prediction

    [https://arxiv.org/abs/2612.22799](https://arxiv.org/abs/2612.22799)

    该论文首次将合成结果增强的递归学习精确表示为训练路径上不同时刻预测的带符号检查点集成，并据此提出自适应加权方法，通过最优权重选择实现抵消预测误差、达到Oracle级别的预测性能。

    

    递归学习是指利用模型自身生成的合成数据来训练模型，它是机器学习中一种重要的训练范式。理解这种自我反馈为何以及何时能提升模型性能，仍然是一个引人入胜的挑战。为了深入理解这一现象，我们在高维线性模型下研究基于最小二乘梯度流的递归学习。我们证明，尽管模型自身生成的合成结果并未增加任何新的观测数据，但它们可以通过隐式集成来改善预测。具体而言，我们推导出递归预测器的精确表示：它等价于沿原始训练路径在不同训练时刻的各预测值所构成的一个带符号集成。组合这些预测能够抵消预测误差，并且比选择单一的停止时刻提供了更大的灵活性。基于这一表示，我们提出了自适应加权的合成结果增强递归学习（Adaptively Weighted synthetic outcome-Augmented Recursive learning）方法……

    arXiv:2612.22799v1 Announce Type: cross  Abstract: Recursive learning, which trains a model on synthetic data generated by the model itself, is an important training paradigm in machine learning. Understanding why and when such self-feedback improves model performance remains an intriguing challenge. To provide insights into this phenomenon, we consider recursive learning with least-squares gradient flow under a high-dimensional linear model. We show that, although synthetic outcomes generated by the model itself add no new measurements, they can improve prediction through implicit ensembling. Specifically, we derive an exact representation of the recursive predictor as a signed ensemble of predictions at different training times along the original training path. Combining these predictions can offset prediction errors and provide greater flexibility than selecting a single stopping time. Building on this representation, we propose Adaptively Weighted synthetic outcome-Augmented Recurs
    
[^2]: 弥合基于函数逼近的样本高效离线强化学习中的视界差距

    Closing the Horizon Gaps in Sample-Efficient Offline Reinforcement Learning with Function Approximation

    [https://arxiv.org/abs/2612.22753](https://arxiv.org/abs/2612.22753)

    本文揭示了离线强化学习样本复杂度中视界差距的来源，证明其中一个 H 因子是函数逼近下离线数据的信息论固有代价，另外两个 H 因子则源于使用非收敛 FQI 迭代的最后迭代策略，从而部分弥合了已知的 H 到 H^4 之间的理论差距。

    

    基于函数逼近的样本高效离线强化学习正受到越来越多的关注。然而，其样本复杂度如何依赖于视界仍未有定论。对于一个有效视界为 H=1/(1-γ) 的 γ-折扣马尔可夫决策过程，在允许多项式样本复杂度的假设下，针对 εV_max-最优策略的已知界范围从 H 到 H^4，其中 V_max := R_max·H。两个基准保证分别是 MSBO 的 H^2 和 FQI 的 H^4，而最紧的下界是继承自表格情形的关于 H 的线性界。这些差距引出了一个重要问题：是什么造成了如此巨大的视界差异。我们证明，其中一个 H 因子是信息论层面的，来源于函数逼近下的离线数据；另外两个 H 因子则源于使用非收敛 FQI 迭代的最后迭代策略。具体而言，在可实现且贝尔曼完备的函数类条件下，

    arXiv:2612.22753v1 Announce Type: cross  Abstract: Sample-efficient offline reinforcement learning with function approximation has attracted growing interest. However, how its sample complexity depends on the horizon remains unsettled. For a $\gamma$-discounted Markov decision process with effective horizon $H=1/(1-\gamma)$, under assumptions that allow polynomial sample complexity, the known bounds range from $H$ to $H^4$ for an $\varepsilon V_{\max}$-optimal policy, where $V_{\max} := R_{\max} H$. The two benchmark guarantees are $H^2$ for MSBO and $H^4$ for FQI, while the tightest lower bound is linear in $H$, inherited from the tabular setting. These gaps raise the question of what underlies such horizon differences. We show that one factor of $H$ is information-theoretic and is from offline data under function approximation, and two more arise from using the last iterate policy of non-convergent FQI iterates. Concretely, under a realizable and Bellman complete function class, and 
    
[^3]: 基于隐私保障的深度充分表示学习

    Learning Deep Sufficient Representation with Privacy Guarantee

    [https://arxiv.org/abs/2612.22609](https://arxiv.org/abs/2612.22609)

    该论文提出了PREL-UDE框架，通过U统计量目标函数、双重梯度裁剪和加噪动量聚合技术，在深度充分表示学习过程中为个体记录提供了记录级高斯差分隐私保证，并同时给出了超额风险的理论界。

    

    学习能够保留与响应相关信息的低维表示是充分降维的核心目标。这类表示通常会在下游任务中被共享和复用。然而，共享的表示可能会泄露用于学习它的个体记录的信息。为了保护这些记录，我们提出了PREL-UDE框架，即基于U统计量和双重裁剪估计的隐私深度充分表示学习方法。为了限制每条记录在U统计量类型目标函数中的影响，我们对元组级别的梯度及其按记录的平均值进行了双重裁剪。随后，我们通过动量机制聚合裁剪后的梯度，并在释放动量时添加高斯噪声。我们为整个训练轨迹建立了有限步、记录级的高斯差分隐私保证。在Bernstein条件、近似条件和算法条件下，基于PAC-贝叶斯分析给出了超额风险界。

    arXiv:2612.22609v1 Announce Type: cross  Abstract: Learning low-dimensional representations that preserve response-relevant information is a central goal of sufficient dimension reduction. Such representations are often shared and reused in downstream tasks. However, a shared representation may disclose information about the individual records used to learn it. To protect these records, we propose PREL-UDE, a framework for Private deep sufficient REpresentation Learning with U statistics and Doubly clipping Estimation. To bound the influence of each record in the U-statistic type objective, we clip both the tuple-level gradients and their record-wise averages. We then aggregate the clipped gradients through momentum and release the momentum with Gaussian noise. We establish a finite-step, record-level Gaussian differential privacy guarantee for the entire training trajectory. Under Bernstein, approximation, and algorithmic conditions, a PAC-Bayesian analysis yields an excess risk bound
    
[^4]: 概率预测的偏好对齐：决策规则比对齐目标更重要

    Preference Alignment for Probabilistic Forecasts: The Decision Rule Matters More Than the Objective

    [https://arxiv.org/abs/2612.22554](https://arxiv.org/abs/2612.22554)

    研究发现偏好对齐对概率预测的价值取决于下游决策规则而非对齐目标——在成本最优分位数处消费预测时只需校准的分位数回归，而固定读取中位数造成的损失（可达51%，可在部署前以Bregman散度计算）几乎能被临界比率训练、单参数混合或自适应共形重校准等简单生产者侧修正完全挽回。

    

    偏好对齐与决策聚焦训练正被越来越多地用于让概率预测服务于下游决策。我们探究这种做法何时有效，以及对齐目标本身是否重要。在五个公开基准上的受控研究中（所有选择均在验证集上完成，并使用相同的训练预算），答案取决于预测是如何被消费（使用）的。对于在成本最优分位数处读取预测的消费者，经过校准的分位数回归器已能提供最佳服务。而总是读取中位数的消费者则要付出高达51%的成本代价——我们证明这一代价等于分位数函数的Bregman散度，并且可以在部署前计算出来。三种简单的生产者侧修正几乎可以挽回全部损失：按临界比率训练被消费的标签、单参数混合，或自适应共形重校准（其中只有最后一种对分布漂移具有鲁棒性）。DPO风格的微调则表现为带有制动的直接成本最小化……（摘要原文在此处截断）

    arXiv:2612.22554v1 Announce Type: cross  Abstract: Preference alignment and decision-focused training are increasingly used to make probabilistic forecasts serve downstream decisions. We ask when this can help, and whether the alignment objective matters. In a controlled study on five public benchmarks, with every choice made on validation and a shared training budget, the answer depends on how the forecast is consumed. A consumer that reads the forecast at the cost-optimal quantile is served best by a calibrated quantile regressor. A consumer that always reads the median pays up to 51% of its cost, a price we show is a Bregman divergence of the quantile function and can be computed before deployment. Three simple producer-side fixes recover essentially all of it: training the consumed label at the critical ratio, a one-parameter blend, or adaptive conformal recalibration, the only one that is robust to drift. A DPO-style fine-tune behaves as direct cost minimization with a brake and c
    
[^5]: 小世界网络模型中的潜在环推断

    Latent Ring Inference Across Small-World Network Models

    [https://arxiv.org/abs/2612.22517](https://arxiv.org/abs/2612.22517)

    该论文针对小世界网络中的潜在环模型给出了密度、衰减和距离无关底限可一致估计的条件，并证明MCMC在估计距离衰减轮廓上（误差6.3%）显著优于谱排序（13.5%）和似然精化（26.7%）方法。

    

    即使原始邻居关系仍然不确定，一个不断增长的小世界图也能揭示边概率如何随距离衰减。对于平滑的潜在环，我们给出了密度、衰减以及与距离无关的底限可一致估计的条件，然而每个估计出的环在期望上只能恢复极小比例的原始邻居对。我们推导了四种机制下观测图的似然，并比较了小图上马尔可夫链蒙特卡罗（MCMC）、变分推断和期望最大化算法各自能恢复的内容。基于邻接谱和三角形计数的检验使所报告的平滑环参数估计在相同的分离与增长条件下保持一致。在200个新生成的平滑环上，使用相同的先验和后验均值，MCMC估计的距离轮廓误差为平均边概率的6.3%，而谱排序方法为13.5%，似然精化后为26.7%。

    arXiv:2612.22517v1 Announce Type: cross  Abstract: One growing small-world graph can reveal how edge probability falls with distance even when the original neighbors remain uncertain. For a smooth latent ring we give conditions under which density, decay, and the distance-independent floor are consistently estimable, yet every estimated ring recovers a vanishing fraction of original neighbor pairs in expectation. We derive observed-graph likelihoods for four mechanisms and compare what Markov chain Monte Carlo (MCMC), variational inference, and expectation--maximization on small graphs recover. A check based on the adjacency spectrum and triangle count makes the reported smooth-ring parameter estimates consistent under the same separation and growth conditions. Across 200 fresh smooth rings, MCMC estimated the distance profile with error 6.3% of mean edge probability, versus 13.5% for a spectral order and 26.7% after likelihood refinement, using identical priors and posterior means. A 
    
[^6]: 超越最小二乘：一致逼近与模型误设的隐藏代价

    Beyond Least Squares: Uniform Approximation and the Hidden Cost of Misspecification

    [https://arxiv.org/abs/2612.22499](https://arxiv.org/abs/2612.22499)

    该论文以总体投影的勒贝格常数刻画误设线性回归中最坏情形的误差放大，给出最小二乘的有限样本界与标量岭回归的极小极大限制，并提出通过最小化经验勒贝格常数的加权估计器来降低放大效应，同时给出包含正交基估计显式代价的预言不等式。

    

    我们研究随机设计下误设线性回归的一致预测误差。总体投影的勒贝格常数刻画了最佳一致逼近误差的最坏情形放大。我们给出普通最小二乘的有限样本界，并展示设计分布的变化如何影响放大效应。当比例因子较小时，相对大小与勒贝格常数成反比的扰动可在常数因子内保持稳定性；而更大的变化可能导致随维度指数增长。我们在正交归一坐标下建立了标量岭回归的极小极大限制，并提出一种加权估计器，它在保持原始特征张成空间的同时，利用额外特征来减少放大效应。最小化经验勒贝格常数可得到一个预言不等式，其中包含估计正交归一基的显式代价。对于均匀采样下的多项式回归……（摘要原文在此处截断）

    arXiv:2612.22499v1 Announce Type: cross  Abstract: We study uniform prediction error in misspecified linear regression with random design. The Lebesgue constant of the population projection quantifies the worst-case amplification of the best uniform approximation error. We give finite-sample bounds for ordinary least squares and show how changes in the design distribution affect amplification. A perturbation of relative size inversely proportional to the Lebesgue constant preserves stability up to constants when the proportionality factor is small. Larger changes can cause exponential growth in dimension. We establish a minimax limitation for scalar ridge in orthonormal coordinates and propose a weighted estimator that preserves the original feature span while using additional features to reduce amplification. Minimizing the empirical Lebesgue constant yields an oracle inequality with an explicit cost for estimating the orthonormal basis. For polynomial regression under uniform samplin
    
[^7]: 局部隐私多重采样

    Locally Private Multi-Sampling

    [https://arxiv.org/abs/2612.22436](https://arxiv.org/abs/2612.22436)

    该论文提出了近似LDP和Rényi-LDP下局部隐私多重采样的原则性框架，通过推导闭式极小极大最优单样本采样器并进行紧密组合，实现了隐私曲线的精确刻画，获得了更优的隐私-效用权衡。

    

    arXiv:2612.22436v1 公告类型： cross

    arXiv:2612.22436v1 Announce Type: cross  Abstract: Locally private sampling enables synthetic data generation under local differential privacy (LDP) and has shown promise for tasks such as unit testing and generative modeling. However, existing approaches are limited to single-sample release under pure LDP. Extending them to multiple samples via basic composition leads to severe utility degradation and suboptimal privacy-utility tradeoffs. We develop a principled framework for locally private multi-sampling under approximate and R\'enyi-LDP. First, we solve the single-sample problem by deriving closed-form expressions for exactly minimax-optimal samplers. Second, we construct multi-samplers via tight composition of these optimal single-samplers. Leveraging the notion of privacy loss random variables, we obtain an exact characterization of the privacy curve of our multi-samplers, avoiding the numerical approximations required by state-of-the-art composition methods. Experiments on synth
    
[^8]: 有限随机神经网络中高斯矩闭合的 Wasserstein 误差界

    Wasserstein Error Bounds for Gaussian Moment Closure in Finite Stochastic Neural Networks

    [https://arxiv.org/abs/2612.22212](https://arxiv.org/abs/2612.22212)

    该论文为有限随机神经网络中的高斯矩闭合方法建立了 Wasserstein 误差界，通过正交激活投影分离非线性与随机权重误差贡献，并证明了有界曲率激活函数及带确定性门控裕度的 ReLU 网络具有二阶小噪声精度。

    

    高斯矩闭合（GMC）通过逐层的均值和完整协方差，为有限随机神经网络中的不确定性提供了紧凑的表示。我们针对独立的高斯参数块建立了有限网络的 Wasserstein 误差界，允许层内相关性和奇异协方差的存在。一种正交激活投影方法识别了闭合误差中非线性和随机权重的贡献，而高斯协方差传输技术在不改变逼近结果的前提下锐化了该误差界。该分析贯穿网络深度传播，并处理了数值矩偏差问题。在固定架构下，我们证明了对于具有有界曲率的激活函数以及具有非零确定性门控裕度的 ReLU 网络，该方法具有二阶小噪声精度。通过标量构造证明了误差界的紧致性（锐利性），而一个补充的条件协方差界则刻画了恒等层中的宽度平均效应。受控研究和回归任务展示了该方法的价值。

    arXiv:2612.22212v1 Announce Type: cross  Abstract: Gaussian moment closure (GMC) provides a compact representation of uncertainty in finite stochastic neural networks through layerwise means and full covariances. We establish finite-network Wasserstein error bounds for independent Gaussian parameter blocks, allowing within-layer correlation and singular covariance. An orthogonal activation projection identifies the nonlinear and random-weight contributions to closure error, while Gaussian covariance transport sharpens the bound without changing the approximation. The analysis propagates through depth and numerical moment discrepancies. At fixed architecture, we prove second-order small-noise accuracy for bounded-curvature activations and ReLU networks with nonzero deterministic gate margins. Scalar constructions establish sharpness, and a complementary conditional covariance bound captures width averaging in identity layers. Controlled studies and regression tasks demonstrate the value
    
[^9]: 交叉验证的稳定性理论：高维中的偏差与方差

    A Stability Theory of Cross-Validation: Bias and Variance in High Dimensions

    [https://arxiv.org/abs/2612.22189](https://arxiv.org/abs/2612.22189)

    本文提出了一个通用的非渐近稳定性框架，通过预测风险稳定性和中心化预测损失稳定性两种概念刻画高维比例机制下 $k$ 折交叉验证的偏差与方差，并证明对于一大类光滑强凸的正则化经验风险最小化器，其偏差和估计误差方差分别为 $\tilde{O}(k^{-1})$ 和 $\tilde{O}(n^{-1})$。

    

    交叉验证通过在可用观测数据的子集上训练模型来估计预测风险。在比例高维机制下，即观测数量 $n$ 和参数维度 $p$ 同时趋于无穷且 $\gamma_n=n/p\to\gamma\in(0,\infty)$ 时，由此产生的训练样本量差异会显著影响其作为全数据拟合预测风险估计量的准确性。我们开发了一个通用的非渐近稳定性框架，通过两种不同的观测删除稳定性概念——预测风险稳定性和中心化预测损失稳定性——来刻画 $k$ 折交叉验证的偏差和方差。在比例高维机制下，对于一大类光滑、强凸的正则化经验风险最小化器，我们证明了 $k$ 折交叉验证的偏差和估计误差方差分别为 $\tilde{O}(k^{-1})$ 和 $\tilde{O}(n^{-1})$。

    arXiv:2612.22189v1 Announce Type: cross  Abstract: Cross-validation estimates prediction risk using models trained on subsets of the available observations. In the proportional high dimensional regime, where both the number of observations $n$ and dimension of parameter $p$ grow to infinity with $\gamma_n=n/p\to\gamma\in(0,\infty)$, the resulting discrepancy in training sample size can substantially affect its accuracy as an estimator of the prediction risk of the full-data fit. We develop a general, non-asymptotic stability framework that characterizes the bias and variance of $k$-fold cross-validation through two distinct notions of observation-deletion stability: prediction-risk stability and centered prediction-loss stability. In the proportional high dimensional regime, for a broad class of smooth, strongly convex regularized empirical risk minimizers, we show that the bias and estimation error variance of $k$-fold cross-validation is $\tilde{O}(k^{-1})$ and $\tilde{O}(n^{-1})$ re
    
[^10]: 不变分布预测：外生偏移下的生成式方法

    Invariant Distributional Prediction: A Generative Approach under Exogenous Shifts

    [https://arxiv.org/abs/2612.22164](https://arxiv.org/abs/2612.22164)

    本文提出InvDIV，一种分布工具变量（DIV）方法的生成式不变扩展，在外生变量引起分布偏移且存在隐藏混杂的情况下学习跨偏移稳定的预测分布，并通过正则化程序在总体最优解中选择最具预测性的模型。

    

    我们研究由外生变量引起的分布偏移下的预测问题，该外生变量在训练阶段可以观测到，但在测试阶段不可用。在存在隐藏混杂因素的情况下，这种偏移既改变了协变量的边缘分布，也改变了给定协变量时目标变量的条件分布，导致为训练分布优化的预测器泛化性能较差。在这一设定下，我们的目标是在结果结构函数不可识别的情况下，仍然学习到一个稳定的预测器。我们提出了InvDIV，它是分布工具变量（DIV）方法的不变性扩展。InvDIV是一种生成式算法，它学习目标变量的预测分布，该分布在允许的偏移范围内保持稳定。我们进一步引入了一种正则化程序，在适当条件下，可以从总体最优解中选出最具预测性的模型。这种分布化的视角使我们能够计算不同……（摘要截断）

    arXiv:2612.22164v1 Announce Type: cross  Abstract: We study prediction under distribution shifts induced by an exogenous variable, which is observed during training time but unavailable at test time. Under hidden confounding, such shifts change both the marginal distribution of the covariates and the conditional distribution of the target given the covariates, causing predictors optimized for the training distribution to generalize poorly. In this setting, our aim is to learn a stable predictor even when the structural outcome function is not identifiable. We propose InvDIV, an invariant extension of the distributional instrumental variable (DIV) method. InvDIV is a generative algorithm that learns a predictive distribution of the target that is stable across admissible shifts. We further introduce a regularisation procedure that, under suitable conditions, selects the most predictive model among population-optimal solutions. This distributional perspective allows us to compute differe
    
[^11]: 基于流的非参数工具变量回归：估计、推断与结构梯度恢复

    Flow-based Nonparametric Instrumental Variables Regression: Estimation, Inference, and Structural Gradient Recovery

    [https://arxiv.org/abs/2612.22091](https://arxiv.org/abs/2612.22091)

    该论文提出一种基于条件流匹配的非参数工具变量回归方法，通过流模型学习内生协变量与结果变量的条件分布，从而高效估计结构函数并通过对拟合网络求导实现结构梯度的恢复。

    

    非参数工具变量回归寻求满足 $\mathbb{E}[f_0(\mathbf{x})\mid\mathbf{z}]=\mathbb{E}[y\mid\mathbf{z}]$ 的结构函数 $f_0$。等式左边涉及一个未知的条件期望算子，当候选函数发生变化时需要重新计算。条件流匹配学习给定工具变量 $\mathbf{z}$ 时内生协变量 $\mathbf{x}$ 的条件分布，因此在每个 $\mathbf{z}$ 处只需一批采样即可对所有候选函数进行积分。第二个流针对条件结果分布建模，其 Wasserstein 误差控制了等式右边均值的误差。两个流均通过最小二乘法训练，并通过有限欧拉格式进行采样。我们在整流幂单元网络上，通过最小化带 Sobolev 正则化的条件矩准则来估计目标函数 $f_0$，并通过求导拟合后的网络获得其梯度。在光滑性、逼近与联结条件下，平方……（摘要在此处被截断）

    arXiv:2612.22091v1 Announce Type: cross  Abstract: Nonparametric instrumental variables regression seeks a structural function $f_0$ satisfying $\mathbb{E}[f_0(\mathbf{x})\mid\mathbf{z}]=\mathbb{E}[y\mid\mathbf{z}]$. The left side involves an unknown conditional expectation operator that must be evaluated as the candidate function changes. Conditional flow matching learns the law of the endogenous covariates $\mathbf{x}$ given the instruments $\mathbf{z}$, so a single batch of draws at each $\mathbf{z}$ serves to integrate every candidate. A second flow targets the conditional outcome law. Its Wasserstein error controls the error in the mean on the right. Both flows are trained by least squares and sampled by finite Euler schemes. We estimate the target $f_0$ by minimizing a Sobolev-regularized conditional-moment criterion over rectified power unit networks and obtain its gradient by differentiating the fitted network. Under the smoothness, approximation and link conditions, the square
    
[^12]: 预测与干预：干预训练为表格基础模型带来了什么

    Predict and Intervene: What Interventional Training Adds to a Tabular Foundation Model

    [https://arxiv.org/abs/2612.22012](https://arxiv.org/abs/2612.22012)

    该研究在表格基础模型 TabPFN-3.5 上仅新增 120 万个参数，并基于结构因果模型先验进行配对事实/干预数据的干预训练，得到的 IPFN 在因果效应估计上显著超越其原始起点和 14 个基线方法，尤其在协变量重叠不足时优势最为突出。

    

    表格基础模型用于预测 p(y|x)，但关于表格的问题往往带有干预性质。我们探究干预训练能为这类模型带来什么提升。我们在 TabPFN-3.5 上添加了 120 万个零初始化参数，用于表示干预状态、实验行标志和列标签，并在一个基于结构因果模型（包含配对的事实单元与干预单元）的先验分布上对所有权重进行了 100 万步的训练。由此，同一组权重可以与其确切的初始点进行比较，可以用作普通的 S-learner，也可以通过 do(.) 进行查询；仅做预测的对照组则用于探究先验的作用。我们在合成、半合成和物理基准上与 14 个基线模型以及给定相同辅助信息的简单估计器进行了比较，其中两个基准是在模型最终定稿之后才构建的。训练后的模型（IPFN）在八个 Do-PFN 基准系列中的六个上，效应估计显著优于其初始点，在协变量重叠失效的情况下优势更加明显，并且优于经典的……（原文摘要到此截断）

    arXiv:2612.22012v1 Announce Type: new  Abstract: Tabular foundation models predict p(y|x), but questions about tables are often interventional. We ask what interventional training adds to such a model. We add 1.2M zero-initialised parameters for intervention state, experimental-row flags and column labels to TabPFN-3.5, and train all weights for one million steps on a prior over structural causal models with paired factual and intervened units. The same weights can thus be compared with their exact starting point, used as a plain S-learner, or queried with do(.); prediction-only controls probe the role of the prior. We compare with fourteen baselines and with simple estimators given the same side information, on synthetic, semi-synthetic and physical benchmarks, two built after the model was final. The trained model (IPFN) estimates effects markedly better than its starting point on six of eight Do-PFN benchmark families, more so where covariate overlap fails, and better than classical
    
[^13]: 基于可解释性引导的无监督异常检测集成多样性

    Explainability-Guided Diversity for Unsupervised Anomaly Detection Ensembles

    [https://arxiv.org/abs/2612.21927](https://arxiv.org/abs/2612.21927)

    本文提出将无监督异常检测集成的多样性评估从传统的一维异常分数转向基于可解释性方法的特征归因与边际效应，并通过大规模基准实验（80个数据集、14个UAD模型、8种多样性指标）系统分析了基于解释的多样性与集成性能之间的关系。

    

    无监督异常检测（UAD）集成中的多样性由于缺乏真实标签而始终具有挑战性。虽然结合互补的检测器可以提升集成性能，但当存在弱检测器时，盲目地最大化多样性会失效。在这项工作中，我们对UAD中基于解释的集成多样性进行了分析研究，将多样性评估从一维异常分数转移至内部特征归因和边际效应。在一个包含80个选定数据集（23个真实数据集和57个合成变体，涵盖4种异常类型，维度介于3至166之间）的基准测试和14个不同的UAD模型上，我们评估了由局部（KernelSHAP、LIME）和全局（ALE、PD）解释器导出的8个多样性指标，并将其与传统的基于输出的基线进行比较。通过将纯无监督的原始相关性与性能控制的偏相关性进行对比，得出了三个核心发现。首先，当个体性能（摘要在此处截断）

    arXiv:2612.21927v1 Announce Type: cross  Abstract: Diversity in ensembles of Unsupervised Anomaly Detection (UAD) remains challenging due to the absence of ground-truth labels. While combining complementary detectors improves ensemble performance, maximizing diversity blindly fails when weak detectors are present. In this work, we conduct an analytical study of explanation-based ensemble diversity in UAD, shifting diversity evaluation from 1-dimensional anomaly scores to internal feature attributions and marginal effects. Across a benchmark of 80 selected datasets (23 real-world and 57 synthetic variants spanning 4 anomaly types, between 3 and 166 dimensions) and 14 diverse UAD models, we evaluate 8 diversity metrics derived from local (KernelSHAP, LIME) and global (ALE, PD) explainers against conventional output-based baselines. Comparing purely unsupervised raw correlations with performance-controlled partial correlations yields three core findings. First, when individual performance
    
[^14]: 基于合成数据预训练的模型能否准确估计调查难以覆盖地区的统计数据？

    Can a model pretrained on synthetic data accurately estimate statistics for places that surveys barely reach?

    [https://arxiv.org/abs/2612.21724](https://arxiv.org/abs/2612.21724)

    研究表明，基于合成数据预训练的表格基础模型TabPFN无需针对具体应用进行定制，就能在小样本区域（中位数样本量仅3到30人）的均值估计上达到与定制线性混合模型同等的精度。

    

    按地区和人口群体细分的指标需求日益增长，然而细分程度越高，每个群体所包含的调查受访者就越少。小区域估计通过为每个应用量身定制的混合模型来应对这一挑战，借助区域特定的随机效应在各群体间汇集信息。表格基础模型（如TabPFN）提供了另一条路径：它们的假设是从数百万合成数据集中一次性学习获得的，可直接应用于新数据而无需拟合模型。这类模型已在包含数百到数千个观测值的数据集上证明了其准确性；而为仅有少数几位受访者的群体估计统计数据则是一项更严峻的考验。我们证明了TabPFN在估计区域均值方面与量身定制的模型同样准确，尽管它本身并未经过定制。在一项涵盖四大洲16个基于调查的总体的模拟研究中，各区域样本量中位数介于3到30之间，我们将其与标准线性混合模型进行了比较。

    arXiv:2612.21724v1 Announce Type: cross  Abstract: Demand for indicators broken down by region and population group is growing, yet the finer the breakdown, the fewer survey respondents each group contains. Small area estimation responds with mixed models that are tailored to each application and pool information across groups through area-specific random effects. Tabular foundation models, such as TabPFN, offer a different route: their assumptions are learned once from millions of synthetic datasets and applied to new data without fitting a model. They have proven accurate on datasets with hundreds to thousands of observations; estimating statistics for groups of only a handful of respondents is a harder test. We show that TabPFN estimates area means as accurately as tailored models, without being tailored itself. In a simulation study on 16 survey-based populations from four continents, with median area sample sizes between 3 and 30, we compare it with the standard linear mixed model
    
[^15]: 面向外部对照随机试验稳健增强的泛函极小极大自适应方法

    Functional Minimax Adaptation for Robust Augmentation of Randomized Trials with External Controls

    [https://arxiv.org/abs/2612.21641](https://arxiv.org/abs/2612.21641)

    提出了一种泛函自适应极小极大估计量，通过利用协变量加权差异测量而非估计整个差异函数，实现随机试验与外部对照结合时的稳健增强。

    

    外部对照可以提高随机临床试验中治疗效果估计的精度，但当不同数据来源的条件对照结果均值存在差异时，也可能引入偏差。现有方法通常在低复杂度结构假设下估计这些差异。然而，当来源差异与抽样噪声处于同一数量级时，其函数形式可能难以可靠估计，同时仍会影响一阶估计风险。基于oracle相对自适应理论和线性泛函的自适应估计，我们提出了一种新颖的泛函自适应极小极大估计量，该估计量利用有信息量的协变量加权差异测量，而无需估计整个差异函数。我们的模型允许在指定的有限维空间中存在结构性差异，同时允许可能为无限维的局部误设。我们使用校准来消除结构性（摘要至此截断）

    arXiv:2612.21641v1 Announce Type: cross  Abstract: External controls can improve the precision of treatment-effect estimation in randomized clinical trials but may introduce bias when conditional control-outcome means differ between sources. Existing approaches often estimate these differences under low-complexity structural assumptions. However, when source differences are of the same order as sampling noise, their functional form may be difficult to estimate reliably while still affecting first-order estimation risk. Building on the theory of oracle-relative adaptation and adaptive estimation of linear functionals, we propose a novel functional adaptive minimax estimator that exploits informative covariate-weighted discrepancy measurements without estimating the entire discrepancy function. Our model allows a structural discrepancy in a specified finite-dimensional space together with possibly infinite-dimensional local misspecification. We use calibration to remove the structural co
    
[^16]: MARL-CD：用于因果发现的合作式多智能体强化学习

    MARL-CD: Cooperative Multi-Agent Reinforcement Learning for Causal Discovery

    [https://arxiv.org/abs/2612.21466](https://arxiv.org/abs/2612.21466)

    MARL-CD 提出将因果发现中的DAG学习建模为严格DAG流形上的变量级马尔可夫博弈，为每个变量分配一个参数共享的智能体并配备完整的单步图编辑操作符，从而在每一步保证100%无环性，同时克服了现有单智能体强化学习方法在信用分配、解码复杂度和数据条件化方面的权衡缺陷。

    

    基于评分的因果发现方法旨在从观测数据中寻找一个有向无环图（DAG），以在超指数级搜索空间中最小化正则化的拟合优度评分。现有的单智能体强化学习（RL）方法面临严峻的权衡：一次性图解码器（RL-BIC）存在 O(d²) 的信用分配问题以及浪费在环结构上的无效评估；基于排序的策略（CORL）需要在完整超DAG上进行 O(d³) 的自回归解码；而无状态连续策略梯度方法（ALIAS）则牺牲了数据条件化、节点级信用分配以及同等预算下的效率。我们提出了 MARL-CD，这是一个合作式多智能体强化学习框架，将DAG发现问题转化为严格DAG流形 𝔻_d 上的变量级马尔可夫博弈。通过为每个变量分配一个参数共享的智能体，并配备完整的单步操作符（添加、删除、反转、无操作），MARL-CD 借助两阶段冲突消解DAG机制在每一步都保证100%的无环性……

    arXiv:2612.21466v1 Announce Type: new  Abstract: Score-based causal discovery from observational data seeks a directed acyclic graph (DAG) minimizing a regularized goodness-of-fit score over a super-exponential search space. Existing single-agent reinforcement learning (RL) methods face sharp trade-offs: one-shot graph decoders (RL-BIC) suffer from $O(d^2)$ credit assignment and wasted cyclic evaluations; ordering-based policies (CORL) incur $O(d^3)$ autoregressive decoding over complete super-DAGs; and stateless continuous policy gradients (ALIAS) sacrifice data conditioning, node-level credit assignment, and matched-budget efficiency. We introduce MARL-CD, a cooperative multi-agent RL framework casting DAG discovery as a variable-level Markov game on the strict DAG manifold $\mathbb{D}_d$. Assigning one parameter-shared agent per variable with complete 1-step operators (Add, Delete, Reverse, No-Op), MARL-CD guarantees 100% acyclicity at every step via Two-Phase Conflict-Resolved DAG 
    
[^17]: ReLU训练中激活穿越能揭示多少比特信息？

    How Many Bits Do Activation Crossings Reveal in ReLU Training?

    [https://arxiv.org/abs/2612.21363](https://arxiv.org/abs/2612.21363)

    本文从信息论角度证明，预测有限宽度ReLU网络的训练动态时，除初始函数和NTK之外所需的额外比特数由“激活穿越”单元（训练中在训练输入处激活状态发生切换的单元）决定。

    

    arXiv:2612.21363v1，公告类型：new。微调的核模型用网络的初始函数和神经切向核（NTK）来概括网络。这两个量决定了在无限宽度、连续时间的核极限下训练如何响应标签，但在均值场缩放下的有限宽度ReLU网络中未必如此。我们提出这样一个问题：在初始函数和NTK之外，一个预测器还需要多少关于初始权重的比特信息？假设一个知道宽度为 m 的两层ReLU网络初始权重的发送者发送一条消息，接收者必须据此预测在固定训练集上、经过两个给定任务的每个允许序列之后的训练结果。每个任务是在其标签上执行一次大小为 hm 的梯度步，其中 h>0 固定。发送者可以先将每个权重移动至多 ζ，接收者则预测移动后的网络。所需比特数取决于“穿越单元”（crossing units）：即训练过程中在某个训练输入处由激活变为非激活（或相反）的单元。固定输入维度和训练……（摘要在此处截断）

    arXiv:2612.21363v1 Announce Type: new  Abstract: Kernel models of fine-tuning summarize a network by its initial function and neural tangent kernel (NTK). The two determine how training responds to labels in the infinite-width, continuous-time kernel limit, but not necessarily in finite-width ReLU networks under mean-field scaling. We ask how many bits about the initial weights a predictor needs beyond the initial function and NTK. A sender who knows the initial weights of a width-$m$ two-layer ReLU network sends one message, from which a receiver must predict training on a fixed training set after every allowed sequence of two given tasks. Each task is one gradient step of size $hm$ on its labels, for fixed $h>0$. The sender may first move each weight by at most $\zeta$, and the receiver predicts the moved network. The number of bits depends on crossing units: units that become active or inactive at a training input during training. Fix the input dimension and the number of training i
    
[^18]: 写给自己的笔记：剖析语言模型规划中的自写记忆

    Notes to self: Dissecting self-written memory in language model planning

    [https://arxiv.org/abs/2612.21278](https://arxiv.org/abs/2612.21278)

    该研究通过三组对照实验首次将语言模型自写记忆的收益分解开来，证明在推箱子规划中保留笔记相比写后丢弃可稳定提升10-14个百分点的解决率。

    

    已部署的语言模型权重保持固定，而在序列任务上改进它们的实际做法通常依赖于手工设计的记忆框架或用户编辑的笔记。一个更简单的愿景是让模型在调用之间自由地维护自己的笔记，从而检验模型自身改进的能力，而非框架设计者的巧思。然而，仅仅证明自写笔记优于空记忆，会把多种效应混为一谈：撰写笔记的提示、跨任务携带状态，以及从问题尝试中获益（超出模型仅凭规则就能预先写出的建议）。我们通过三个对照条件在单次推箱子（Sokoban）规划任务（GPT-5.6-sol、低推理档、全新对话、无正确性反馈）中分离这些效应：写后丢弃、以冻结方式评估的复现纯规则指南，以及从同一共享指南出发的匹配式持续更新。首先，保留笔记相比写后丢弃始终将解决率提升10-14个百分点……

    arXiv:2612.21278v1 Announce Type: cross  Abstract: Deployed language models keep their weights fixed, and practical efforts to improve them across sequential tasks usually rely on hand-crafted memory harnesses or user-edited notes. A simpler aspiration is to let the model maintain its own notes freely between calls, testing the model's own capacity to improve rather than the harness designer's cleverness. Showing that self-written notes beat empty memory, however, conflates the prompt to write notes, carrying state across tasks, and benefiting from problem attempts beyond advice the model could write upfront from the rules alone. We separate these effects in one-shot Sokoban planning (GPT-5.6-sol, low reasoning, fresh conversations, no correctness feedback) via three controls: write-and-discard, replicated rules-only guides evaluated frozen, and matched continued updating from a shared guide. First, keeping notes consistently lifts solve rates by 10-14 percentage points over write-and-
    
[^19]: 基于高频家庭调查的粮食危机预测贝叶斯-神经小区域估计框架

    A Bayesian-Neural Small Area Estimation Framework for Food Crisis Forecasting with High-Frequency Household Surveys

    [https://arxiv.org/abs/2612.21233](https://arxiv.org/abs/2612.21233)

    该论文提出BYM-N贝叶斯-神经小区域估计模型，结合BYM2空间先验、领域信息神经编码器、小区域锚定机制和危机加权欠预测惩罚，利用稀疏的高频家庭电话调查提前三个月预测二级行政区粮食危机，相比历史基线平均每月可减少约930万粮食不安全人口的漏检。

    

    高频家庭电话调查有望为粮食危机提供及时的早期预警，但在地区（二级行政区）层面，这些数据稀疏且缺乏代表性。与世界粮食计划署（WFP）合作，我们采用Beta-二项似然预测二级行政区三个月后的危机发生率，并在预测变化超过操作阈值时标记恶化情况。我们提出BYM-N，这是一个贝叶斯-神经模型，结合了BYM2空间先验、领域信息驱动的神经编码器、借用已调查邻区当前危机水平的小区域锚定机制，以及危机加权的欠预测惩罚。在喀麦隆、尼日利亚和也门的957个二级行政区上，BYM-N取得了最高的中位数触发F1分数（43.3%），且漏检人口低于任何非BYM对比方法。相对于历史基线，在平均保留测试月中，它漏检的粮食不安全人口减少了约930万（95%置信区间为830万至1050万，这是回顾性代理指标而非实际触达人数）……

    arXiv:2612.21233v1 Announce Type: new  Abstract: High-frequency household phone surveys promise timely early warning of food crises, but at the district (Admin-2) level they are sparse and unrepresentative. With the World Food Programme (WFP), we forecast Admin-2 crisis prevalence three months ahead with a Beta-Binomial likelihood and flag deteriorations whose projected change exceeds an operational threshold. We propose BYM-N, a Bayesian-neural model combining BYM2 spatial priors, a domain-informed neural encoder, a small-area anchor that borrows surveyed neighbors' current crisis levels, and a crisis-weighted under-prediction penalty. Across 957 Admin-2 locations in Cameroon, Nigeria, and Yemen, BYM-N achieves the highest median-trigger F1 (43.3%) and a lower missed population than any non-BYM comparator. Relative to a historical baseline, it misses about 9.3M fewer food-insecure people per average holdout month (95% CI 8.3-10.5M, a retrospective proxy rather than people reached), at
    
[^20]: 基于协方差匹配的广义贝叶斯后验学习率选择

    Learning rate selection for generalized Bayesian posteriors by covariance matching

    [https://arxiv.org/abs/2612.21191](https://arxiv.org/abs/2612.21191)

    本文提出通过协方差匹配来选择广义贝叶斯后验的学习率，最优学习率具有闭式解，能在计算成本远低于广义后验校准的情况下实现接近名义水平的可信区间覆盖率。

    

    广义贝叶斯后验用直接针对感兴趣量的损失函数（如条件分位数）替代似然函数，但其可信区间的宽度依赖于一个必须选择的学习率。在本工作中，我们通过将后验协方差与参考协方差相匹配来选择学习率，并使用对称正定矩阵之间的距离来度量失配程度。由于学习率仅对渐近后验协方差进行缩放，最优学习率具有闭式解，且在对数欧氏距离和仿射不变距离下是相同的。在仿真例子中，所提出的方法给出的可信区间覆盖率接近名义水平，且计算成本远低于广义后验校准。

    arXiv:2612.21191v1 Announce Type: cross  Abstract: Generalized Bayesian posteriors replace the likelihood with a loss function that targets a quantity of interest directly, such as a conditional quantile, but the width of their credible regions depends on a learning rate that must be chosen. In this work, we select the learning rate by matching the posterior covariance to a reference covariance, measuring the mismatch with distances between symmetric positive definite matrices. Because the learning rate only rescales the asymptotic posterior covariance, the optimal learning rate has a closed form and is the same under the log-Euclidean and affine-invariant distances. In simulation examples, the proposed methods give credible intervals with coverage close to the nominal level, at a much lower computational cost than generalized posterior calibration.
    
[^21]: 平均精度的统计视角：置信区间与测试集规模

    Statistical Views on Average Precision: Confidence Intervals and Test-Set Sizes

    [https://arxiv.org/abs/2612.21154](https://arxiv.org/abs/2612.21154)

    该论文将平均精度视为评分与标签联合分布泛函的插件估计量，由此推导出具有渐近覆盖保证的置信区间、基于期望阳性样本数的测试集规模公式，以及比 bootstrap 快 250-800 倍的高效标准误计算方法。

    

    平均精度，即精确率-召回率曲线下的面积，常被报告用于评分型分类器，但通常不附带不确定性度量。我们将由 scikit-learn 等软件计算出的数值视为评分与标签联合分布的某个泛函的插件估计量。这一视角提供了三种工具。置信区间：在评分连续且阳性率严格介于 0 和 1 之间的条件下，该估计量渐近正态并具有显式的影响函数，插件区间具有 1-α 的渐近覆盖率。测试集规模：对于独立同分布的测试集，0.4{Φ^{-1}(1-α/2)/ε}² 个期望阳性样本即可保证对任意分布的半宽至多为 1.19ε；仅凭样本量 n 不存在这样的规则，因为当阳性率 π→0 时方差按 1/π 增长。计算：标准误的计算成本为 O(n log n) 次运算，比 bootstrap 快 250-800 倍。

    arXiv:2612.21154v1 Announce Type: cross  Abstract: Average precision, the area under the precision-recall curve, is routinely reported for scoring classifiers, usually without a measure of uncertainty. We view the value computed by software such as scikit-learn as the plug-in estimator of a functional of the joint distribution of score and label. This view gives three tools. Confidence intervals: under continuity of the score and a prevalence strictly between 0 and 1, the estimator is asymptotically normal with an explicit influence function, and the plug-in interval has asymptotic coverage $1-\alpha$. Test-set sizes: for an i.i.d. test set, $0.4\{\Phi^{-1}(1-\alpha/2)/\varepsilon\}^2$ expected positives give half-width at most $1.19\varepsilon$ for every distribution; no such rule exists in the sample size $n$ alone, because the variance grows like $1/\pi$ as the prevalence $\pi\to0$. Computation: the standard error costs $O(n\log n)$ operations, 250-800 times faster than a bootstrap 
    
[^22]: 基于Deep Sets的神经估计：样本量迁移与统计效率

    Neural Estimation with Deep Sets: Sample-Size Transfer and Statistical Efficiency

    [https://arxiv.org/abs/2612.21119](https://arxiv.org/abs/2612.21119)

    该论文通过建立Deep Sets神经估计与广义矩方法之间的理论联系，从理论上解释了“样本量迁移”现象，即用较小训练样本量训练的Deep Sets神经估计器无需重训即可直接应用于更大推断样本量的数据且保持统计精度。

    

    基于仿真的神经估计利用神经网络，根据模拟生成的参数-数据对来学习从数据集到未知参数的映射。对于可交换观测，一种常用的架构是Deep Sets（深度集合），其做法是将一个共享编码器应用于每个观测值，再将得到的特征取平均以形成汇总统计量，然后传递给解码器。文献中已经验性地观察到一个有趣的现象，称为“样本量迁移”：基于Deep Sets架构的神经估计器可以用相对较小的训练样本量 m 进行训练，然后直接应用于具有大得多的推断样本量 n 的数据集，无需重新训练即可保持统计精度。我们开发了一个理论框架来解释这一现象，揭示了基于Deep Sets的神经估计与广义矩方法之间的联系。对于固定的编码器，我们证明……（原文摘要在此处截断）

    arXiv:2612.21119v1 Announce Type: cross  Abstract: Simulation-based neural estimation uses neural networks to learn mappings from datasets to unknown parameters based on simulated parameter--data pairs. A commonly used architecture for exchangeable observations is Deep Sets, where a shared encoder is applied to each observation and the resulting features are averaged to form a summary statistic before being passed to a decoder. An interesting phenomenon known as sample-size transfer has been empirically observed in the literature, where neural estimators based on the Deep Sets architecture can be trained with a relatively small training sample size $m$ and directly applied to datasets with a much larger inference sample size $n$ without retraining while retaining statistical accuracy. We develop a theoretical framework to explain this phenomenon by revealing a connection between neural estimation with Deep Sets and the generalized method of moments (GMM). For a fixed encoder, we show t
    
[^23]: 具有循环记忆的混合自注意力动力学中的聚类现象

    Clustering in Hybrid Self-Attention Dynamics with Recurrent Memory

    [https://arxiv.org/abs/2612.21111](https://arxiv.org/abs/2612.21111)

    这篇论文从理论上证明，在 Transformer 的自注意力动力学中引入循环记忆（如各向异性记忆或状态依赖门控）可以产生稳定的非共线平衡点，使 token 在无限深度下保持不同方向，而单独使用注意力或记忆机制均无法实现这一效果。

    

    本文研究了循环记忆如何改变 Transformer 中混合自注意力动力学的聚类现象。已有研究表明，当每个 token 仅关注自身及其之前的 token 时，纯 softmax 注意力会将几乎所有初始配置驱向一个共同方向。我们证明，加入循环记忆可以产生局部吸引的秩二非共线平衡点族，使 token 在无限深度下仍能保持各自不同的方向。我们研究了几种受实际架构启发的记忆规则，包括常数矩阵记忆、状态依赖的标量遗忘以及门控 delta 规则。对于这些规则，无论是单独的 softmax 注意力还是单独的循环记忆，都无法容许稳定的非共线平衡点。我们推导出了明确的条件，说明当两种机制结合时，记忆更新中的各向异性或状态依赖门控如何产生这种吸引性。数值实验对上述理论进行了验证。

    arXiv:2612.21111v1 Announce Type: cross  Abstract: In this paper, we study how recurrent memory changes clustering in hybrid self-attention dynamics for transformers. It is known that when each token attends only to itself and preceding tokens, pure softmax attention drives almost every initial configuration toward a common direction. We show that adding recurrent memory can produce locally attracting families of rank-two noncollinear equilibria, allowing tokens to retain distinct directions at infinite depth. We studied several memory rules motivated by practical architectures, including constant matrix memory, state-dependent scalar forgetting, and gated delta rules. For these rules, neither softmax attention nor recurrent memory alone admits a stable noncollinear equilibrium. We derive explicit conditions under which anisotropy or state-dependent gating in the memory update gives rise to this attraction when the two mechanisms are combined. Numerical experiments illustrate the theor
    
[^24]: 线性内存下几乎最优的在线主成分分析

    Nearly Optimal Online PCA with Linear Memory

    [https://arxiv.org/abs/2612.21107](https://arxiv.org/abs/2612.21107)

    本文证明在初始化时从重尾分布中抽取单个随机步长的 Oja 算法，首次在仅需线性内存（存储单个向量）且无额外计算开销的条件下，实现了在线 PCA 的几乎最优 $O(\sqrt{T\log n\log T})$ 遗憾保证。

    

    我们研究了在非自适应对手存在的情况下、使用与维度呈线性关系的内存的在线主成分分析问题。迄今为止，达到最优的 $O(\sqrt{T\log n})$ 遗憾需要存储一个 $n\times n$ 的矩阵。相比之下，Oja 算法只需存储单个向量，但已知其在固定步长下会失效。我们证明，Oja 算法在初始化时从重尾分布中抽取一次单个随机步长，即可达到 $O(\sqrt{T\log n\log T})$ 的期望遗憾，并将该结果推广到高概率保证以及在线 $k$-PCA。这是首个在线性内存条件下、无额外计算开销的在线 PCA 几乎最优遗憾保证。该分析将遗憾势函数扩展到复数步长，并应用了 Jensen 公式。

    arXiv:2612.21107v1 Announce Type: new  Abstract: We study online principal component analysis against an oblivious adversary, with memory linear in the dimension. Optimal $O(\sqrt{T\log n})$ regret has so far required storing an $n\times n$ matrix. In contrast, Oja's algorithm requires storing only a single vector, but is known to fail with a fixed step size. We show that Oja's algorithm with a single random step size, drawn once at initialization from a heavy-tailed distribution, achieves $O(\sqrt{T\log n\log T})$ expected regret, and we extend this result to high probability and to online $k$-PCA. This is the first nearly optimal regret guarantee for online PCA with linear memory, at no extra computational cost. The analysis extends the regret potential to complex step sizes and applies Jensen's formula.
    
[^25]: 学习稀疏协变量调整以实现快速且可解释的多重检验

    Learning Sparse Covariate Adjustments for Fast and Interpretable Multiple Testing

    [https://arxiv.org/abs/2612.21098](https://arxiv.org/abs/2612.21098)

    提出 SERA 方法，将假设证据表示为 p 值参考函数加上稀疏协变量调整，一次学习后用 Selective SeqStep+ 校准固定排序，实现了快速、可解释且在有限样本下严格控制错误发现率的多重检验。

    

    基因组注释或分子描述符等协变量可以改进多重检验的效果，但当候选协变量众多时，往往难以确定哪些协变量真正影响了拒绝规则，而且迭代阈值学习方法的计算代价高昂。我们提出了 SERA（稀疏证据排序与调整，Sparse Evidence Ranking and Adjustment），该方法将每个假设的证据表示为其 p 值的参考函数加上一个稀疏的协变量调整。SERA 通过折叠 p 值一次性学习该调整项，并使用 Selective SeqStep+ 对由此得到的固定排序进行校准，从而在有限样本中控制错误发现率（FDR），且无需重新拟合或样本拆分。被选中的协变量直接进入最终检验规则，其系数描述了相对于仅使用 p 值而言，每个协变量如何改变证据强度。在包含 100 个候选协变量的模拟实验中，SERA 能够准确识别出信息丰富的协变量，并取得与现有方法相当或更高的检验功效。

    arXiv:2612.21098v1 Announce Type: cross  Abstract: Covariates such as genomic annotations or molecular descriptors can improve multiple testing, but with many candidates it is often unclear which covariates shape the rejection rule, and iterative threshold learning is computationally demanding. We introduce SERA (Sparse Evidence Ranking and Adjustment), which writes the evidence for each hypothesis as a reference function of its $p$-value plus a sparse covariate adjustment. SERA learns this adjustment once from folded $p$-values and calibrates the resulting fixed ordering with Selective SeqStep+, which controls the false discovery rate in finite samples without refitting or sample splitting. The selected covariates enter the final rule directly, and their coefficients describe how each covariate changes the evidence relative to the $p$-value alone. In simulations with 100 candidate covariates, SERA recovers the informative covariates and attains power comparable to or higher than exist
    
[^26]: 面向贝叶斯模型更新的稀疏化促进多项式传输映射

    Sparsity-Promoting Polynomial Transport Maps for Bayesian Model Updating

    [https://arxiv.org/abs/2612.21087](https://arxiv.org/abs/2612.21087)

    本研究系统比较了多项式传输映射中的多种稀疏化促进策略（包括不同基函数截断方式、自适应基函数扩展和 ℓ1-ℓ2 正则化），以在精度与计算成本之间寻求最优权衡。

    

    贝叶斯模型更新在计算上往往代价高昂，因为对后验分布的评估可能需要对工程模型进行多次昂贵的模拟。传输映射提供了一种变分替代方案，通过将一个简单的参考分布变换为后验分布的近似，从而把采样问题转化为确定性的优化问题。对于多项式传输映射而言，基函数的选择和数量会强烈影响精度与计算成本。本研究比较了多项式传输映射中的多种稀疏化促进策略，包括全阶、双曲线、无混合和对角截断、自适应基函数扩展，以及受回归启发而引入的 ℓ1-ℓ2 正则化方法。我们采用 Bhattacharyya 距离和总目标评估次数来比较这些方法。所涉及的六个解析与工程目标问题的维度从 5 到 26 不等，其中包括一个热传导逆问题。

    arXiv:2612.21087v1 Announce Type: cross  Abstract: Bayesian model updating is often computationally demanding because evaluating the posterior may require many expensive simulations of the engineering model. Transport maps provide a variational alternative by transforming a simple reference distribution into an approximation of the posterior, turning the sampling problem into a deterministic optimization problem. For polynomial transport maps, the choice and number of basis functions strongly influence both accuracy and computational cost. This study compares sparsity-promoting strategies for polynomial transport maps, including total-order, hyperbolic, no-mixed, and diagonal truncations, adaptive basis enrichment, and regression-inspired $\ell_1$-$\ell_2$ regularization. We compare the methods using the Bhattacharyya distance and total target evaluations. The six analytical and engineering targets range in dimension from 5 to 26 and include a thermal conductivity inverse problem. We f
    
[^27]: 数据混合何时能实现超缩放？

    When Does Data Mixing Superscale?

    [https://arxiv.org/abs/2612.21025](https://arxiv.org/abs/2612.21025)

    该论文通过高斯线性回归刻画了数据混合“超缩放”（即用更少的混合数据获得优于单一数据源的学习极限）的收益与限制，揭示了混合增益取决于数据源间任务相关信息的重叠方式、糟糕的数据源组合在随机获取下会拖慢平均学习、以及互补性中的零密度间隙会阻碍最优极小极大缩放，并将结论扩展至自监督学习。

    

    我们研究数据混合何时以及如何节省数据预算，即“超缩放”——混合数据用更少的数据量可以获得比单一数据源更好的学习极限。我们通过高斯线性回归刻画了超缩放的收益与限制。(i) 我们证明，独立学习曲线完全相同的数据源，当其任务相关信息的重叠方式不同时，会产生不同的混合增益。(ii) 我们证明，在随机获取条件下，糟糕的数据源组合会拖慢平均学习速度，尽管对几乎所有固定的数据集组合学习都更快；添加独立数据源可以消除这种减速，而即使对现有数据源进行最优的重新分配也无法做到。(iii) 我们证明，互补性中即使存在密度为零的间隙也会阻止最优混合达到极小极大缩放，并建立了实现该缩放的精确条件。我们将所有这些结果扩展到了自监督学习。数值实验验证了我们的理论。

    arXiv:2612.21025v1 Announce Type: cross  Abstract: We study when and how data mixing saves data budget, i.e., \textit{superscaling} - less mixed data gives a better learning limit than single-source data. We characterize the gains and limits of superscaling through Gaussian linear regression. (i) We show sources with identical standalone learning curves give different mixing gains when their task-relevant information overlaps differently. (ii) We show poor source combinations slow averaged learning under random acquisition, despite faster learning for almost every fixed set. Adding independent sources removes this slowdown, while even optimal reallocation of existing sources does not. (iii) We show even zero-density gaps in complementarity prevent the optimal mixed minimax scaling, and establish sharp conditions for attaining it. We extend all these results to self-supervised learning. Numerical experiments corroborate our theory.
    
[^28]: 正常是相对的：将时间序列异常检测视为上下文内比较

    Normal Is Relative: Time-Series Anomaly Detection as In-Context Comparison

    [https://arxiv.org/abs/2612.20787](https://arxiv.org/abs/2612.20787)

    该论文提出ICAD——一个仅需0.37 GPU小时训练一次的270万参数transformer，通过将待测时间序列窗口与同一序列中的正常参考窗口进行上下文内比较来检测异常，无需为每个系统单独拟合或标注正常数据，在三个公开基准的五个赛道中的四个上取得最高VUS-PR分数。

    

    arXiv:2612.20787v1 公告类型：新 摘要：一段时间序列是否异常，取决于产生它的系统的“正常”标准是什么。现有检测器要么需要拟合系统的正常数据（这必须对每个系统重复进行），要么经过预训练后对没有任何正常数据标注的序列进行评分。我们提出将检测视为一种比较任务。ICAD（In-Context Anomaly Detector，上下文内异常检测器）是一个270万参数的transformer，它读取一个待测窗口以及来自同一序列的正常数据参考窗口，并对每个点返回其会被标记为异常的概率。它只需训练一次，耗时0.37 GPU小时，训练数据来自一个先验分布生成的合成序列，该先验同时建模了异常本身以及基准数据集对异常的标注方式。在评估前冻结单一配置的情况下，ICAD在三个公开基准的五个赛道中的四个上取得了最高的平均VUS-PR（在TAB-U上为0.718对比0.571，在mTSBench上为0.508对比0.423）。在第五个赛道上，其中正常数据来自单独的录制且测试……（摘要至此截断）

    arXiv:2612.20787v1 Announce Type: new  Abstract: Whether a stretch of a time series is anomalous depends on what is normal for the system that produced it. Detectors either fit to a system's normal data, which must be repeated for every system, or are pretrained and score a series with nothing marked as normal. We pose detection as a comparison instead. ICAD (In-Context Anomaly Detector) is a 2.7M-parameter transformer that reads a window next to a reference window of normal data from the same series and returns, for each point, the probability that it would be labelled anomalous. It is trained once, in 0.37 GPU-hours, on synthetic series from a prior that models both anomalies and how benchmarks label them. With one configuration frozen before evaluation, ICAD has the highest mean VUS-PR on four of five tracks of three public benchmarks (0.718 against 0.571 on TAB-U, 0.508 against 0.423 on mTSBench). On the fifth, where the normal data come from a separate recording and the tests are 
    
[^29]: 揭示大规模群体中的激励机制：逆均值场博弈的统计基础

    Uncovering Incentives in Large Populations: Statistical Foundations of Inverse Mean-Field Games

    [https://arxiv.org/abs/2612.20665](https://arxiv.org/abs/2612.20665)

    本文为熵正则化均值场博弈中的离线逆强化学习建立了系统的统计理论：给出可识别奖励集合的精确线性刻画与唯一识别的秩条件，并构建适用于点识别与部分识别的统一估计框架，实现 $\widetilde{\mathcal O}(N^{-1/2})$ 的最优收敛速率及有效置信集合。

    

    我们研究了熵正则化均值场博弈（MFGs）中的离线逆强化学习（IRL），其目标是从均衡演示中恢复未知的奖励函数。对于具有线性参数化奖励的平稳与非平稳均值场博弈，我们建立了可识别奖励集合的精确线性刻画，并推导出唯一识别的秩条件。基于这一刻画，我们开发了一个统一的估计框架，能够在转移动力学未知的情况下同时处理点识别与部分识别两种情形。我们随后为点估计建立了非渐近误差界，并在部分识别情形下构造了具有同步覆盖性与 Hausdorff 收敛保证的置信集合。在适当的正则性条件下，我们的估计器在样本量 $N$ 下达到 $\widetilde{\mathcal O}(N^{-1/2})$ 的收敛速率，并辅以互补的极小极大下界作为印证。

    arXiv:2612.20665v1 Announce Type: new  Abstract: We study offline inverse reinforcement learning (IRL) in entropy-regularized mean-field games (MFGs), where the objective is to recover unknown reward functions from equilibrium demonstrations. For stationary and non-stationary MFGs with linearly parameterized rewards, we establish an exact linear characterization of the identified reward set and derive rank conditions for unique identification. Building on this characterization, we develop a unified estimation framework that accommodates both point and partial identification with unknown transition dynamics. We then establish non-asymptotic error bounds for point estimation and construct confidence sets with simultaneous coverage and Hausdorff convergence guarantees under partial identification. Under suitable regularity conditions, our estimators achieve $\widetilde{\mathcal O}(N^{-1/2})$ convergence rates in the sample size $N$, with complementary minimax lower bounds establishing the
    
[^30]: 范数约束ReLU网络的深度分离与Yang和Zhou的一个猜想

    Depth Separation for Norm-Constrained ReLU Networks and a Conjecture of Yang and Zhou

    [https://arxiv.org/abs/2612.20642](https://arxiv.org/abs/2612.20642)

    本文推翻了Yang和Zhou关于范数约束ReLU网络在固定深度下逼近Hölder球的界是最优的猜想，证明了当宽度可增长时，双隐层网络在相同范数预算下能获得严格优于单隐层网络的逼近速率。

    

    Yang和Zhou猜想，他们提出的用ReLU网络一致逼近Hölder球的界在每个固定深度下的范数预算方面是最优的。当网络宽度允许增长时，我们推翻了这一猜想。其中的成本定义为最大绝对行和的乘积（包含偏置），每个隐层因子至少取为一。在每个维度 d ≥ 2 中，对于相应范围内的每一平滑度，两个隐层都能改进浅层网络的逼近速率。在平面Lipschitz球上，预算为 K 时的误差在单隐层下为 K^{-2/3} 阶，在双隐层下为 O(K^{-5/7}) 阶。第二隐层使得幅值可以沿每条脊变化，而对脊方向取平均降低了表示这些幅值的成本。对于一个非空的平滑度区间，一个固定预算即可实现任意精度，此时网络宽度为多项式级别，且在每一精度下第一层对整个球是共用的。对于所述范围内的每组 d、r，我们构造了一个目标函数，其一致逼近误差（原文在此处截断）。

    arXiv:2612.20642v1 Announce Type: cross  Abstract: Yang and Zhou conjectured that their bound for uniform approximation of H\"older balls by ReLU networks is optimal in the norm budget at each fixed depth. We disprove this conjecture when the width may grow. The cost is a product of maximum absolute row sums, including biases, with each hidden factor taken to be at least one. In every dimension $d\ge 2$, two hidden layers improve the shallow rate for every smoothness $0<(d+3)/2$. On the planar Lipschitz ball, the error at budget $K$ is of order $K^{-2/3}$ for one hidden layer and $O(K^{-5/7})$ for two. The second layer lets the amplitude vary along each ridge. Averaging over ridge directions reduces the cost of representing these amplitudes. For a nonempty interval of smoothness, one fixed budget suffices for arbitrary accuracy, with polynomial width and a first layer common to the entire ball at each accuracy. For each $d,r$ in the stated range, we construct one target whose uniform e
    
[^31]: 局部隐私表格强化学习中极小极大遗憾的 $H^2 S\sqrt{K}/\varepsilon$ 阶下界：对Richard主要开放问题的否定回答

    A Lower Bound of Order $H^2 S\sqrt{K}/\varepsilon$ on Minimax Regret in Locally Private Tabular Reinforcement Learning: A Negative Answer to Richard's Main Open Question

    [https://arxiv.org/abs/2612.20637](https://arxiv.org/abs/2612.20637)

    本文在局部隐私表格强化学习中证明了阶为 $H^2 S\sqrt{K}/\varepsilon$ 的极小极大遗憾下界（比上下文老虎机归约的界改进 $H$ 倍），从而否定了Richard关于其推论1下界紧致性的开放问题。

    

    Richard (2026, 第6节) 提出了一个问题：对于局部隐私表格强化学习，其推论1中的下界是否紧致。我们给出了否定的答案。在两个动作的情形下，我们证明了阶为 $H^2 S\sqrt{K}/\varepsilon$ 的极小极大遗憾下界，比通过上下文老虎机归约得到的界改进了 $H$ 倍。其中 $H$ 是时域长度，$S$ 是状态数，$K$ 是回合数。该结果在以下条件下成立：$0<\varepsilon\le1$，$H\ge256$，$S\ge CH^4$，$K\ge CS^2H^{10}/\varepsilon^2$，且所有用户通过在交互开始前固定的同一局部隐私信道上报其轨迹。在我们的构造中，一个提前 $i$ 个阶段到达决策状态的用户，在离开该状态后会多等待 $i$ 个阶段。由此产生的时移使得不同的到达时间能够甄别同一时间齐次转移律的不同分量。

    arXiv:2612.20637v1 Announce Type: cross  Abstract: Richard (2026, Section 6) asks whether the lower bound in his Corollary 1 is tight for locally private tabular reinforcement learning. We give a negative answer. With two actions, we prove a minimax regret lower bound of order $H^2 S\sqrt{K}/\varepsilon$, improving the bound from the contextual bandit reduction by a factor of $H$. Here $H$ is the horizon, $S$ the number of states and $K$ the number of episodes. The result holds for $0<\varepsilon\le1$, $H\ge256$, $S\ge CH^4$ and $K\ge CS^2H^{10}/\varepsilon^2$ when all users report their trajectories through the same locally private channel fixed before play. In our construction, a user who reaches a decision state $i$ stages earlier waits $i$ stages longer after leaving it. The resulting shift allows different arrival times to single out different components of the same time-homogeneous transition law.
    
[^32]: 从两侧缩小序贯校准差距

    Narrowing the Sequential Calibration Gap from Both Sides

    [https://arxiv.org/abs/2612.20611](https://arxiv.org/abs/2612.20611)

    本文通过让预测者追踪观测残差而非期望残差的新归约方法，将序贯校准最优期望误差的上下界差距从 Ω(T^0.54389)–O(T^0.66295) 收窄至 Ω(T^0.5548)–O(T^0.65574)，并揭示了进一步缩小该差距的内在障碍。

    

    在序贯校准问题中，预测者需要为一个对抗性二进制序列的每一位宣布一个概率，其在 $T$ 轮之后的 $\ell_1$ 校准误差应当很小。已知最优期望误差介于 $\Omega(T^{0.54389})$ 和 $O(T^{0.66295})$ 之间，这两个界都是通过“带重用的符号保持博弈”（sign preservation game with reuse）证明的，该博弈在 $n$ 个格子、$m$ 个请求情形下的值记为 $S(n,m)$。我们从两侧缩小了这一差距，分别改进为 $\Omega(T^{0.5548})$ 和 $O(T^{0.65574})$，并且我们发现了进一步缩小差距的一个障碍。对于上界，一种新的归约方法使预测者能够追踪观测到的残差而非期望残差；此时噪声对每个计数器只需付出一次对数级别的余量，而早期的归约则需要付出全局平方根项的代价。任何形如 $S(n,m)\le C(nm)^{d/2}$（$m\le n$，$d<1$）的博弈界都能由此产生误差 $O(T^{2/(4-d)}\log^2 T)$，而此前最好的归约仅能从对角情形得到 $T^{(3-d)/(5-2d)}$……

    arXiv:2612.20611v1 Announce Type: new  Abstract: In sequential calibration a forecaster announces a probability for each bit of an adversarial binary sequence, and its $\ell_1$ calibration error after $T$ rounds should be small. The optimal expected error has been known to lie between $\Omega(T^{0.54389})$ and $O(T^{0.66295})$, with both bounds proved through the sign preservation game with reuse, whose value on $n$ cells with $m$ requests we write $S(n,m)$. We narrow this gap from both sides, to $\Omega(T^{0.5548})$ and $O(T^{0.65574})$, and we find a barrier to closing it. For the upper bound, a new reduction lets the forecaster track observed rather than expected residuals; the noise then costs one logarithmic allowance per counter, where earlier reductions paid a global square-root term. Any game bound $S(n,m)\le C(nm)^{d/2}$ for $m\le n$, with $d<1$, then yields error $O(T^{2/(4-d)}\log^2T)$, where the best previous reduction gave $T^{(3-d)/(5-2d)}$ from the diagonal case of the s
    
[^33]: 推断相依二项变量中的优胜者

    Inferring the Winner among Dependent Binomials

    [https://arxiv.org/abs/2612.20565](https://arxiv.org/abs/2612.20565)

    本文提出了一个基于成对方差与成对复杂度自适应的新框架，通过构建成对经验Bernstein置信集合，为相依二项变量间的优胜者推断提供包含真正最优程序的统计有效置信保证。

    

    现代比较研究通常需要在共同的数据集上评估大量相互竞争的模型、算法或决策程序。在许多应用中，所得的性能表现为相依的二项变量，即每个程序在共享的观测上累积成功与失败的次数。在此类设定下，主要的推断问题不仅仅是识别经验上表现最优的程序，而是构建统计上有效的置信集合，以保证其包含真正最优的竞争者。在本工作中，我们基于成对方差与成对复杂度自适应，为相依二项变量之间的优胜者推断开发了一个新框架。对于有限的候选类，我们推导了成对经验Bernstein置信集合，其半径直接依赖于相互竞争的程序之间的经验成对方差和分歧概率。随后，我们将这一视角进一步扩展……

    arXiv:2612.20565v1 Announce Type: cross  Abstract: Modern comparative studies typically evaluate large collections of competing models, algorithms, or decision procedures on a common dataset. In many applications, the resulting performances are represented as dependent binomial variables, where each procedure accumulates successes and failures over shared observations. In such settings, the main inferential problem is not merely identifying the empirically best-performing procedure, but rather constructing statistically valid confidence sets guaranteed to contain a truly optimal competitor. In this work, we develop a new framework for winner inference among dependent binomial variables based on pairwise variance and pairwise complexity adaptation. For finite candidate classes, we derive pairwise empirical Bernstein confidence sets whose radii directly depend on empirical pairwise variances and disagreement probabilities between competing procedures. We then extend this perspective thro
    
[^34]: 估值先于披露：局部差分隐私下的数据估值

    Value Before Disclosure: Data Valuation under Local Differential Privacy

    [https://arxiv.org/abs/2612.20504](https://arxiv.org/abs/2612.20504)

    提出了局部差分隐私估值框架PIVOTS，使数据提供者无需披露原始记录即可在本地估计自身数据对买方任务的价值，并给出了均方误差上界、匹配的极小极大下界以及部分特征公开情形下的理论保证。

    

    数据隐私是数据估值中的一个关键问题。在购买前评估一条记录对特定任务的价值往往需要访问潜在的敏感信息。我们提出了PIVOTS，一个局部差分隐私（LDP）框架，使数据提供者能够在不先披露其原始记录的情况下估计自身的贡献。买方使用来自每个提供者的一份本地随机化报告以及验证数据，构建一个广播式的估值函数，每个提供者在其保留的记录上评估该函数以估计自身数据的价值。在理论方面，当验证数据足够充足时，我们建立了均方误差上界以及与之匹配的极小极大下界。我们还考虑了部分非敏感特征保持公开的设定，开发了相应的估值方法，并提供了理论保证来量化部分特征披露所带来的估值精度提升。在合成（数据集上的实验……）

    arXiv:2612.20504v1 Announce Type: cross  Abstract: Data privacy is a critical concern in data valuation. Assessing a record's task-dependent value before purchase often requires access to potentially sensitive information. We propose PIVOTS, a local differential privacy (LDP) framework that lets providers estimate their contributions without first disclosing their raw records. The buyer uses one locally randomized report from each provider and validation data to construct a broadcast valuation function that each provider evaluates on its retained record to estimate its value. Theoretically, we establish mean-squared-error upper bounds and matching minimax lower bounds when validation data are sufficiently abundant. We also consider settings in which some non-sensitive features remain public, developing a corresponding valuation method and providing theoretical guarantees that quantify the resulting gain in valuation accuracy brought by partial feature disclosure. Experiments on synthet
    
[^35]: Transformers 学会优化上下文内辅助程序

    Transformers Learn to Optimize In-Context Harnesses

    [https://arxiv.org/abs/2612.20328](https://arxiv.org/abs/2612.20328)

    本文证明单层线性注意力 Transformer 可通过闭环逐轮训练学会优化上下文内辅助程序，使冻结的线性注意力执行器无需谱信息即可达到加速的切比雪夫收敛速率。

    

    自动化辅助程序优化通过根据执行反馈修改模型周围的程序来改进冻结的语言模型。Transformer 能学会这样的修改规则吗？我们研究了上下文内辅助程序：辅助程序是放置在冻结的上下文内学习器（即执行器）每次查询之前的一组演示示例。一个 Transformer 提议器根据先前的上下文及其执行轨迹编写每个新的上下文，它所提出的上下文随后被执行，其执行轨迹又反馈到下一轮。对于一个用于线性回归的预训练线性注意力执行器，我们证明了两个结果。第一，一个单层线性注意力提议器可以在这个闭环中逐轮进行训练：其查询与键权重上的梯度流在每一轮中都全局且指数级收敛，且仅使用记录的轨迹；训练后的闭环在评估次数上达到了加速的切比雪夫速率，而无需被告知谱信息。（摘要在此处被截断）

    arXiv:2612.20328v1 Announce Type: new  Abstract: Automated harness optimization improves frozen language models by revising the program around the model from execution feedback. Can a Transformer learn such a revision rule? We study in-context harnesses (ICHs): the harness is the set of demonstrations placed before each query of a frozen in-context learner, the executor. A Transformer proposer writes each new context from the previous contexts and their execution traces, and the context it proposes is executed next, so its trace feeds the following round. For a pretrained linear-attention executor for linear regression, we prove two results. First, a one-layer linear-attention proposer can be trained in this closed loop one round at a time: gradient flow on its query and key weights converges globally and exponentially in every round, using only recorded traces, and the trained loop attains the accelerated Chebyshev rate in the number of evaluations without being told the spectrum. Sec
    
[^36]: 面向函数型与向量型混合数据的平滑稀疏主成分分析

    Smooth and Sparse Principal Components for Hybrid Functional and Vector Data

    [https://arxiv.org/abs/2612.20306](https://arxiv.org/abs/2612.20306)

    该论文提出了一种针对函数型与向量型混合数据的主成分分析新框架，利用数据算子奇异值分解中得分与载荷相互分离的结构，将函数载荷的粗糙度惩罚与各载荷及得分的稀疏性惩罚统一结合，从而同时获得平滑的曲线模式、精简的标量特征列表和稀疏的样本得分。

    

    生物医学研究越来越多地在同一观察单元上测量两类变量：曲线数据（如细胞周期过程中的基因表达）和标量特征向量（如转录因子结合评分）。我们研究针对此类函数型与向量型混合数据的主成分分析，目标是产生易于解读的成分：平滑的曲线模式、简短的标量特征列表，以及仅对携带该模式的单元才非零的得分。每个观测被置于欧氏空间与多元函数希尔伯特空间的乘积空间中，样本由一个数据算子来表示，该算子的奇异值分解可再现样本混合协方差算子的特征元素。由于得分和载荷在该分解中以独立因子的形式出现，因此可以将施加于函数载荷的粗糙度惩罚与施加于函数载荷、向量载荷（及得分）的稀疏性惩罚相结合。

    arXiv:2612.20306v1 Announce Type: cross  Abstract: Biomedical studies increasingly measure two kinds of variables on the same units: curves, such as gene expression over the cell cycle, and vectors of scalar features, such as transcription factor binding scores. We study principal component analysis for such hybrid functional and vector data, with the aim of producing components that are easy to read: smooth curve patterns, a short list of scalar features, and scores that are nonzero only for the units that carry a pattern. Each observation is placed in the product of a Euclidean space and a multivariate functional Hilbert space, and the sample is represented by a data operator whose singular value decomposition reproduces the eigen-elements of the sample hybrid covariance operator. Because scores and loadings enter this decomposition as separate factors, a roughness penalty on the functional loadings can be combined with sparsity penalties on the functional loadings, the vector loadin
    
[^37]: 基于嵌套吉布斯测度的非凸极小极大问题的矩阵Gordon不等式

    A Matrix Gordon Inequality for Non-Convex Min-Max Problems via Nested Gibbs Measures

    [https://arxiv.org/abs/2612.20278](https://arxiv.org/abs/2612.20278)

    该论文提出基于两层嵌套吉布斯测度的插值方法，首次在无任何凸性假设下，将Gordon极小极大比较原理推广到通过完整k×k Gram矩阵耦合的非凸矩阵极小极大问题。

    

    Gordon高斯极小极大定理将 min_R max_L [tr(L^⊤XR) + f(L,R)]（其中X为高斯矩阵）与一个由独立高斯向量驱动的辅助问题进行比较。其中一个方向的不等式在任意紧集上都成立，而另一个方向（CGMT）则需要凸性假设。我们研究其矩阵版本，其中 L∈R^{n×k} 与 R∈R^{p×k} 通过完整的 k×k Gram矩阵相耦合，这种情形出现在多指标模型和时间离散化的训练轨迹中。我们既不假设凸性，也不对最优解作任何假设。我们的主要工具是一个两层嵌套的吉布斯测度——在关于R的软极小化内部对L进行软极大化，即极小极大形式的Ruelle级联。在Gram壳层上，插值导数恰好等于 (βnm/2)E⟨Π⟩，其中Π将具有不同外层副本的解进行配对，并以两者位移的乘积加权。当k=1时，该结果重新证明了在任意紧集上成立的Gordon不等式。

    arXiv:2612.20278v1 Announce Type: cross  Abstract: Gordon's Gaussian min-max theorem compares $\min_R\max_L[\operatorname{tr}(L^\top XR)+f(L,R)]$, with $X$ a Gaussian matrix, to an auxiliary problem driven by independent Gaussian vectors. One direction holds on arbitrary compact sets; the other (CGMT) needs convexity. We study the matrix version, in which $L\in\mathbb{R}^{n\times k}$ and $R\in\mathbb{R}^{p\times k}$ are coupled through a full $k\times k$ Gram matrix, as in multi-index models and time-discretised training trajectories. We assume neither convexity nor anything about the optimisers.   Our main tool is a two-level nested Gibbs measure, a soft-max over $L$ inside a soft-min over $R$, a Ruelle cascade in min-max form. On Gram shells the interpolation derivative is exactly $\frac{\beta nm}{2}\mathbb{E}\langle\Pi\rangle$, where $\Pi$ pairs solutions with different outer replicas, weighted by the product of their displacements. For $k=1$ this reproves Gordon's inequality on arb
    
[^38]: 高维训练动力学的冻结高斯比较方法

    A Frozen Gaussian Comparison for High-Dimensional Training Dynamics

    [https://arxiv.org/abs/2612.20275](https://arxiv.org/abs/2612.20275)

    本文提出一种应用于整条训练轨迹的“冻结”高斯比较技术，严格证明了高维比例极限下梯度训练动力学的动力学平均场理论（DMFT）并给出收敛速率。

    

    基于梯度的训练在高斯设计数据上于比例极限下由动力学平均场理论（DMFT）所刻画。我们通过对整条训练轨迹应用单一的高斯比较，证明了带收敛速率的DMFT。梯度流或梯度下降是某个时间上变分问题的鞍点，Ω(L,R)=tr(LᵀXR)+f(L,R)，其中数据X仅以双线性形式进入，而f是行可分的。对于凸损失函数，这正是Brezis-Ekeland-Nayroles原理；对于光滑损失函数，它则是因果的Martin-Siggia-Rose作用量。我们沿一条“冻结路径”在该问题与一个解耦问题之间进行插值：辅助高斯过程的协方差固定为DMFT关联函数，响应则以二次Onsager项的形式进入。在一个最小/最大配对条件下，对于X的任意实现，该问题沿此路径都是强凸-凹的。精确的分部积分恒等式与Grönwall论证使得比较（误差）得以被控制……

    arXiv:2612.20275v1 Announce Type: cross  Abstract: Gradient-based training on a Gaussian design is described, in the proportional limit, by dynamical mean-field theory (DMFT). We prove DMFT, with rates, by a single Gaussian comparison applied to the whole trajectory. Gradient flow or descent is the saddle point of one variational problem in time, $\Omega(L,R)=\operatorname{tr}(L^\top XR)+f(L,R)$, where the data $X$ enters only bilinearly and $f$ is row-separable. For convex losses this is the Brezis-Ekeland-Nayroles principle; for smooth losses it is the causal Martin-Siggia-Rose action.   We interpolate between this problem and a decoupled one along a frozen path: the auxiliary Gaussian process has covariance fixed at the DMFT correlations, and the responses enter as a quadratic Onsager term. Along this path the problem is strongly convex-concave for every realisation of $X$, under a min/max pairing condition. Exact integration-by-parts identities and a Gr\"onwall argument keep the co
    
[^39]: 尾部约束下高斯混合得分估计的极小极大最优速率

    Sharp minimax rates for estimating Gaussian mixture scores under tail constraints

    [https://arxiv.org/abs/2612.20249](https://arxiv.org/abs/2612.20249)

    该论文在混合变量满足尾部约束的条件下，给出了高斯混合得分估计的极小极大最优速率 $\min\{1,B^{1+d/2}/\Phi(r)\}$，构造了基于加权多项式拟合截断对数梯度的显式最优估计量，并证明了匹配的下界。

    

    考虑从 $n$ 个带标准高斯噪声的独立观测中估计 $d$ 维高斯位置混合的得分，其中混合变量 $U$ 满足 $\mathbb{E}\Phi(\|U\|/\sigma)\le2$，或在每个单位方向上满足同样的界。这里 $\Phi$ 是连续、非降且无界的函数，满足 $\Phi(0)=1$，$\log\Phi$ 在对数尺度上是凸的，且增长至多为二次。令 $h := n/\sigma^d$，令 $r$ 满足 $r^d\Phi(r)=h$，并设 $B := 1+\log(\Phi(r)/\Phi(r/2))$。一致地对所有 $n\ge1$ 和 $\sigma\ge1$，极小极大积分平方得分误差——根据 Tweedie 公式，它等于经验贝叶斯去噪的极小极大个体遗憾——的阶为 $\min\{1,B^{1+d/2}/\Phi(r)\}$。一个显式估计量通过在立方体网格上进行加权多项式拟合所得的截断对数梯度达到该速率，并由投影插值不等式加以控制。下界则将贝叶斯得分（摘要内容在此处被截断）

    arXiv:2612.20249v1 Announce Type: cross  Abstract: Consider estimating the score of a $d$-dimensional Gaussian location mixture from $n$ independent observations with standard Gaussian noise, when the mixing variable $U$ satisfies $\mathbb{E}\Phi(\|U\|/\sigma)\le2$ or the same bound in every unit direction. Here $\Phi$ is continuous, nondecreasing and unbounded, with $\Phi(0)=1$, and $\log\Phi$ is convex on the logarithmic scale and grows at most quadratically. Let $h := n/\sigma^d$, let $r$ solve $r^d\Phi(r)=h$, and set $B := 1+\log(\Phi(r)/\Phi(r/2))$. Uniformly over $n\ge1$ and $\sigma\ge1$, the minimax integrated squared score error, which by Tweedie's formula equals the minimax individual regret of empirical Bayes denoising, is of order $\min\{1,B^{1+d/2}/\Phi(r)\}$. An explicit estimator attains this rate using clipped logarithmic gradients of weighted polynomial fits on a grid of cubes, controlled by a projected interpolation inequality. The lower bound relates the Bayes score r
    
[^40]: 面向生成建模的平均场控制：Sinkhorn 惩罚与收敛性分析

    Mean-Field Control for Generative Modeling: Sinkhorn Penalization and Convergence Analysis

    [https://arxiv.org/abs/2612.20238](https://arxiv.org/abs/2612.20238)

    本文提出了一种以 Sinkhorn 散度惩罚强制终端分布匹配的平均场控制生成建模框架，证明了对任意惩罚参数解的存在唯一性，以及当惩罚参数趋于无穷时软约束泛函 Γ-收敛于硬约束问题且终端分布律随之收敛。

    

    本文提出了一种基于随机动力学的生成框架，该框架将初始概率分布输运至给定的目标分布。该问题被表述为一个平均场控制问题，其中通过 Sinkhorn 散度惩罚来强制终端分布与目标分布相匹配。除了控制量的动能之外，运行代价还包含边际分布的非局部相互作用能量。最优性条件由耦合的 Hamilton-Jacobi-Bellman 方程与 Fokker-Planck 方程组刻画，其终端条件涉及 Sinkhorn 散度的一阶变分。我们针对每个惩罚参数建立了解的存在性与唯一性，并证明当惩罚参数趋于无穷时，带惩罚的软约束泛函在 Γ-收敛意义下收敛于硬约束问题。我们还建立了终端分布律的收敛性。

    arXiv:2612.20238v1 Announce Type: cross  Abstract: In this paper, we introduce a generative framework based on stochastic dynamics that transports an initial probability distribution toward a prescribed target distribution. The problem is formulated as a mean-field control problem where the terminal distribution is enforced to match the target through Sinkhorn divergence penalty. In addition to the kinetic energy of the control, the running cost contains a nonlocal interaction energy of the marginal laws. The optimality conditions are characterized by a coupled Hamilton-Jacobi-Bellman and Fokker-Planck system whose terminal condition involves the first variation of the Sinkhorn divergence. We establish the existence and uniqueness of solution for every penalization parameter, and show that, as the penalization parameter tends to infinity, the penalized soft constrained functionals $\Gamma$-converge to the hard constrained problem. We also establish the convergence of the terminal laws 
    
[^41]: 训练动力学的Harder–Narasimhan滤过

    The Harder-Narasimhan Filtration of Training Dynamics

    [https://arxiv.org/abs/2612.20162](https://arxiv.org/abs/2612.20162)

    该论文将代数几何中的Harder-Narasimhan滤过引入训练动力学分析，证明在Fenchel-Young损失与镜像流下训练残差服从线性规律，谱模式按由权重与衰减率决定的稳定性顺序被依次学习，并在惰性区域的小型全连接与卷积网络上对这一顺序给出了事后认证的实验验证。

    

    arXiv:2612.20162v1 公告类型：新论文。摘要：一次训练运行会按一定顺序学习其目标的各个谱模式。我们关注由Harder-Narasimhan滤过所定义的顺序，该滤过基于由各模式的权重与衰减率构建的稳定性函数：衰减率较大的模式先被学习，而衰减率相等的模式则作为一个整体被同时学习。我们还发现了另一种顺序，即较轻（权重较小）的模式先被学习，具体取决于所使用的优化器。对于可微架构、具有有限条件数的Fenchel-Young损失以及镜像流，残差服从一条线性规律，其在初始化时的生成子给出了这些模式与衰减率。该顺序可以事后加以认证，同时实测的缺陷总量保持在显式预算之内，该预算标明了我们理论中的模型在实践中的适用范围，我们通过实验对此进行了展示。实验在惰性机制下的小型全连接网络和卷积网络上认证了该顺序的前几个组。在其他情形下，认证……（原文摘要在此处被截断）

    arXiv:2612.20162v1 Announce Type: new  Abstract: A training run learns the spectral modes of its target in order. We focus on the order defined by the Harder-Narasimhan filtration of a stability function built from the modes' weights and decay rates, where modes with larger rates are learned first, and modes with equal rates are learned as one group. We also find an alternative order in which lighter modes are learned first, depending on the optimizer. For differentiable architectures, Fenchel-Young losses of finite condition number and mirror flows, the residual obeys a linear law whose generator at initialization supplies the modes and rates. The order is certified a posteriori, while a measured defect total stays within an explicit budget that marks where the model in our theory can be used in practice, and we demonstrate this through experiments. They certify the first groups of the order on small fully connected and convolutional networks in the lazy regime. Elsewhere, the certifi
    
[^42]: 从有界先验到首达时间SDE：将生存基础模型对齐至真实世界队列

    From Bounded Priors to First-Hitting-Time SDEs: Aligning Survival Foundation Models to Real-World Cohorts

    [https://arxiv.org/abs/2612.20135](https://arxiv.org/abs/2612.20135)

    提出一种首达时间SDE先验，通过连续漂移相变统一常规衰减、重尾、交叉曲线、多模态风险与治愈平台等真实世界生存模式，使生存基础模型无需离散化误差即可适配真实世界队列。

    

    先验数据拟合网络（PFNs）通过离线仿真摊销贝叶斯生存估计，然而现有生存PFN从有界支撑（P(T* ≤ b)=1）或严格正则（P(T* < ∞)=1）的分布族中采样，对长期生存者平台期赋予零概率质量，并在稀疏的后期尾部发散。我们不再直接规定生存曲线，而是通过连续时间首达时间SDE（FHT SDE）先验，将一个潜在的健康储备过程投影到吸收失效边界上，在多模态操作时间中将有界先验与漂移维纳扩散过程的精确首达时间相融合。通过向 (0, ∞] 的连续漂移相变，该方法统一了常规衰减、重尾、交叉曲线、多模态风险以及非正则治愈平台（P(T*=∞ | x)>0），且无离散化误差，并通过在开放式终端区间上采用兼容治愈的潜在时间有界网格CRPS进行训练。

    arXiv:2612.20135v1 Announce Type: cross  Abstract: Prior-data fitted networks (PFNs) amortize Bayesian survival estimation via offline simulation, yet current survival PFNs sample from bounded-support ($P(T^* \le b)=1$) or strictly proper ($P(T^* < \infty)=1$) families, assigning zero mass to long-term survivor plateaus and diverging in sparse late tails. Rather than prescribing survival curves directly, we project a latent health-reserve process onto an absorbing failure boundary via a continuous-time first-hitting-time SDE (FHT SDE) prior, blending bounded priors with exact hitting times of a drifted Wiener diffusion in multimodal operational time. Via a continuous drift phase transition onto $(0, \infty]$, it unifies conventional decay, heavy tails, crossing curves, multimodal hazards, and improper cure plateaus ($P(T^*=\infty \mid x)>0$) without discretization error, trained via cure-compatible latent-time bounded-grid CRPS on an open-ended terminal bin. Controlled $\mathrm{Bias}^2
    
[^43]: 层级数据假设：检验数据分布中的由粗到细组织结构

    The Hierarchical Data Hypothesis: Testing Coarse-to-Fine Organization in Data Distributions

    [https://arxiv.org/abs/2612.20107](https://arxiv.org/abs/2612.20107)

    该论文首次正式提出“层级数据假设”，并在不拟合模型的情况下用能量距离验证了图像、文本、语音等多模态数据分布中广泛存在由粗到细的层级组织结构。

    

    从层级输出层、树结构先验到双曲嵌入和层级自监督学习，许多方法都假设数据具有由粗到细的组织结构，然而这一假设从未在数据分布本身上得到检验。我们将其正式表述为层级数据假设：宽泛的大类别能够刻画其子类别所共有的特征，每一次更细的划分都会引入新的变化，同一类别下的子类别彼此之间比不同类别的子类别更为相似，并且这种模式在各个尺度上重复出现。我们逐个父-子关系对其进行检验：在不拟合任何模型的情况下，我们使用能量距离比较子类别的分布，并探究父类别对其子类别的分组是否优于相同规模下的随机重组。结果表明，该假设在图像、文本、语音和腕部加速度计数据中广泛成立（在22个关系-表示配对中有18个成立），且无论在原始输入还是预训练表示中均适用。

    arXiv:2612.20107v1 Announce Type: new  Abstract: Coarse-to-fine organization of data is assumed by many methods, from hierarchical output layers and tree-structured priors to hyperbolic embeddings and hierarchical self-supervised learning, yet it has not been tested on the data distributions themselves. We state it as the hierarchical data hypothesis: broad categories capture what their subcategories share, each finer subdivision adds new variation while subcategories of one category remain more alike than those of different categories, and this pattern repeats across scales. We test it one parent-child relation at a time: without fitting a model, we compare the distributions of child categories with the energy distance and ask whether the parents group their children better than random regroupings of the same sizes. The hypothesis holds broadly in images, text, speech, and wrist accelerometry (18 of 22 relation-representation pairs), in raw inputs and pretrained representations, often
    
[^44]: 基于准高斯指数机制的垂直分布式差分隐私协方差估计的紧致界

    Tight Bounds for Vertically Distributed Differentially Private Covariance Estimation via a Quasi-Gaussian Exponential Mechanism

    [https://arxiv.org/abs/2612.20070](https://arxiv.org/abs/2612.20070)

    本文提出准高斯指数机制（Q-GEM），通过裁剪个体对齐得分在保持纯差分隐私的同时统计模拟高斯机制，并据此为垂直分布式差分隐私协方差估计建立了紧致的极小极大样本复杂度界。

    

    标准高斯机制不满足纯差分隐私（DP），而拉普拉斯机制在高维情形下可能产生较大误差。我们提出了准高斯指数机制（Q-GEM），通过裁剪个体对齐得分，使其对任意输入都满足纯差分隐私。Q-GEM在统计意义上模拟了高斯机制：对于独立的中心化亚高斯观测，其对数据的平均条件输出分布在全变差距离下接近高斯机制的输出分布。这表明Q-GEM在保持纯差分隐私的同时，继承了高斯机制的统计优势。我们将Q-GEM应用于两个协方差估计问题。对于特征维度为 $p$ 和 $q$、隐私预算为 $\varepsilon_X$ 和 $\varepsilon_Y$ 的垂直分区亚高斯数据，我们建立了极小极大样本复杂度 $\widetilde\Theta\left(\frac{d}{\alpha^2} (\frac{p}{\varepsilon_X^2}+\cdots)\right)$ 的紧致界。

    arXiv:2612.20070v1 Announce Type: cross  Abstract: The standard Gaussian mechanism does not satisfy pure differential privacy (DP), while Laplace mechanisms can incur substantial error in high dimensions. We introduce the Quasi-Gaussian Exponential Mechanism (Q-GEM), which satisfies pure DP for every input by clipping individual alignment scores. Q-GEM statistically simulates the Gaussian mechanism in the sense that, for independent centered sub-Gaussian observations, its conditional output law is close in total variation to that of the Gaussian mechanism, on average over the data. This shows that Q-GEM inherits the statistical benefits of the Gaussian mechanism while preserving pure DP.   We apply Q-GEM to two covariance estimation problems. For vertically partitioned sub-Gaussian data with feature dimensions $p$ and $q$ and privacy budgets $\varepsilon_X$ and $\varepsilon_Y$, we establish the minimax sample complexity $\widetilde\Theta\left(\frac{d}{\alpha^2} (\frac{p}{\varepsilon_X^
    
[^45]: 时齐马尔可夫决策过程的无模型最优样本复杂度

    Optimal Model-Free Sample Complexity for Time-Homogeneous MDPs

    [https://arxiv.org/abs/2612.20059](https://arxiv.org/abs/2612.20059)

    本文提出了基于二分调度值迭代的无模型算法，使折扣型和平均奖励型时齐MDP的样本复杂度首次达到与基于模型算法相匹配的最优界（仅差对数因子），且具有更低的内存开销。

    

    我们研究了在生成模型下，针对时齐马尔可夫决策过程（MDPs）的无模型算法的样本复杂度。具体而言，我们考虑具有 $S$ 个状态和 $A$ 个动作的表格型MDP。对于 $\gamma$ 折扣MDP，我们设计了一种算法，能够以高概率返回一个 $\varepsilon$ 最优的平稳策略，使用的样本量为 $\widetilde{O}(SAH^3/\varepsilon^2)$，内存开销为 $O(SA\log(2H))$，其中 $H=(1-\gamma)^{-1}$。对于弱通信的平均奖励MDP，我们使用 $\widetilde{O}(SA\operatorname{span}(h^*)/\varepsilon^2)$ 的样本量和 $O(SA\log(2\operatorname{span}(h^*)/\varepsilon))$ 的空间获得了相同的保证，其中 $h^*$ 是满足 $\operatorname{span}(h^*)\ge1$ 的最优偏差。这两个样本复杂度界均在对数因子范围内与基于模型的算法相匹配。我们的方法基于在回合之间和回合内部均采用二分调度的值迭代方法。在回合之间，我们逐步精细化近似……

    arXiv:2612.20059v1 Announce Type: new  Abstract: We study the sample complexity of model-free algorithms for time-homogeneous Markov decision processes (MDPs) with a generative model. Specifically, we consider tabular MDPs with $S$ states and $A$ actions. For $\gamma$-discounted MDPs, we design an algorithm that returns an $\varepsilon$-optimal stationary policy with high probability using $\widetilde{O}(SAH^3/\varepsilon^2)$ samples and $O(SA\log(2H))$ memory cost, where $H=(1-\gamma)^{-1}$. For weakly communicating average-reward MDPs, we obtain the same guarantee using $\widetilde{O}(SA\operatorname{span}(h^*)/\varepsilon^2)$ samples and $O(SA\log(2\operatorname{span}(h^*)/\varepsilon))$ space, where $h^*$ is an optimal bias with $\operatorname{span}(h^*)\ge1$. Both sample complexity bounds match those of model-based algorithms up to logarithmic factors.   Our method is based on value iteration with dyadic scheduling both across and within epochs. Across epochs, we refine the approx
    
[^46]: 用于全变分去噪的摊销式广义自由度

    Amortized Generalized Degrees of Freedom for Total Variation Denoising

    [https://arxiv.org/abs/2612.20031](https://arxiv.org/abs/2612.20031)

    本文提出用神经代理模型直接从观测数据和正则化参数预测二维全变分去噪的广义自由度，将昂贵的蒙特卡洛扰动估计成本摊销到离线训练中，在不改变TV求解器的前提下实现了与蒙特卡洛参考值高度一致（R²=0.996）的基于风险的参数选择。

    

    广义自由度（GDF）衡量估计器对观测数据扰动的响应强度，基于风险的参数选择规则依赖于它。对于二维全变分（TV）去噪，GDF通常通过蒙特卡洛扰动来估计，其代价是每个候选参数都需要多次额外的求解。我们训练了一个神经代理模型，从观测数据和正则化参数预测GDF，从而将这一成本转移到离线阶段，同时保持TV求解器不变。在来自四种临床成像模态的留出图像上，预测的GDF与蒙特卡洛参考值高度一致（R² = 0.996）。在SURE和改进的偏差原则下，该代理模型在大多数参数扫描中选择相同的参数，即使对于未见过的图像分辨率也是如此，且剩余差异处于参考值统计误差的量级。这一概念验证表明，学习得到的GDF预测器可以替代蒙特卡洛估计。

    arXiv:2612.20031v1 Announce Type: new  Abstract: Generalized degrees of freedom (GDF) measure how strongly an estimator responds to perturbations of the observed data, and risk-based parameter selection rules depend on them. For two-dimensional total variation (TV) denoising, GDF is typically estimated by Monte Carlo perturbation at the cost of many extra solves per candidate parameter. We train a neural surrogate that predicts GDF from the observation and the regularization parameter, which moves this cost offline and leaves the TV solver unchanged. On held-out images from four clinical imaging modalities, the predicted GDF agrees with the Monte Carlo reference ($R^2 = 0.996$). Under both SURE and a modified discrepancy principle, the surrogate selects the same parameter in most sweeps, also at unseen image resolutions, and the remaining differences are of the order of the statistical error of the reference. This proof of concept shows that a learned GDF predictor can replace Monte Ca
    
[^47]: 高斯特征分布之间Fréchet Inception距离的无偏估计

    Unbiased Estimation of the Fr\'echet Inception Distance Between Gaussian Feature Distributions

    [https://arxiv.org/abs/2612.19971](https://arxiv.org/abs/2612.19971)

    本文首次构建了多元高斯分布间平方Wasserstein-2距离的精确无偏估计量，将FID估计的偏差降低超过99.8%，运行速度比旧有偏差修正方法快7.7倍。

    

    Fréchet Inception距离（FID）被广泛用于评估生成模型，其基础是将特征表示建模为多元高斯分布。通常，FID通过插件估计量进行计算，但该估计量存在有限样本偏差。尽管已有减少偏差的方法被提出，但精确的解析修正一直未能实现。我们通过构建一个精确无偏且方差有限的估计量来填补这一空白，该估计量可在样本量可以不相等且满足 $n, m \geq 2d+1$ 的有限样本条件下，估计维度为 $d$ 的多元高斯分布之间的平方Wasserstein-2距离。在Inception嵌入维度 $d=2048$ 下，我们的数值实验显示，与插件估计量和旧有的偏差修正方法相比，偏差中位数降低了99.8%以上，且与后者的运行时间中位数相比快了7.7倍。

    arXiv:2612.19971v1 Announce Type: cross  Abstract: The Fr\'echet Inception Distance (FID) is widely used to evaluate generative models and is based on modeling feature representations as multivariate Gaussian distributions. Typically, it is evaluated using a plug-in estimator that suffers from finite-sample bias. While bias-reduction methods have been proposed, an exact analytical correction remained unavailable. We address this gap by constructing an exactly unbiased, finite-variance estimator of the squared Wasserstein-2 distance between multivariate Gaussian distributions in dimension $d$ from finite samples of potentially unequal sizes $n, m >= 2d+1$. At the Inception embedding dimension $d=2048$, our numerical experiments show a median bias reduction of more than 99.8% compared to both the plug-in estimator and the older bias-correction method, and a median run time improvement of 7.7 times compared to the latter.
    
[^48]: 基于Alpha散度的贝叶斯先验选择

    Bayes Prior Selection by Alpha Divergence

    [https://arxiv.org/abs/2612.19966](https://arxiv.org/abs/2612.19966)

    本文利用alpha散度定义风险函数，证明了在统计决策理论框架下贝叶斯规则族在预测规则族中是本质完备的，从而为贝叶斯先验选择提供了理论依据。

    

    在本文中，我们考虑贝叶斯先验选择问题。为了确定贝叶斯预测密度，我们利用从真实密度到预测密度的alpha散度定义了一个风险函数。我们证明，在统计决策理论的框架下，在该风险函数下，贝叶斯规则族在预测规则族中是本质完备的。

    arXiv:2612.19966v1 Announce Type: cross  Abstract: In this paper, we consider the Bayes prior selection problem. To determine the Bayesian predictive density, we define a risk function by using the alpha divergence from a true density to a predictive density. We prove that, in the context of statistical decision theory, the family of Bayes rules is essentially complete in the family of predictive rules under the risk function.
    
[^49]: GRAB：基于高维协变量的风险感知在线决策

    GRAB: Risk-Aware Online Decision Making with High-Dimensional Covariates

    [https://arxiv.org/abs/2612.19912](https://arxiv.org/abs/2612.19912)

    本文提出基于高维分位数回归的GRAB算法，无需探索和噪声矩假设即可实现风险感知的上下文老虎机决策，并取得与理论下界匹配的Õ(√(Ts₀))分位数遗憾。

    

    虽然大多数上下文老虎机研究以最大化期望奖励为目标，但实际的个性化决策往往涉及多样化的风险偏好、高维协变量和重尾噪声。本文通过建模奖励的目标条件分位数，研究了高维稀疏线性上下文老虎机中的风险感知在线决策问题。我们首先建立了 Ω(√(Ts₀)) 的极小极大遗憾下界，其中 T 为时间跨度，s₀ 为稀疏度。随后我们提出了贪婪风险感知老虎机（GRAB）算法，这是一种基于高维分位数回归的、无需探索且与稀疏度无关的方法。在温和的正则性条件下，且无需对噪声做矩假设，我们为 GRAB 推导出了有限时间范围内的 Õ(√(Ts₀)) 期望累积分位数遗憾上界，且该上界仅对特征维度 d 和臂数 K 依赖为多对数级别。

    arXiv:2612.19912v1 Announce Type: cross  Abstract: While most contextual bandit studies maximize expected rewards, practical personalized decision making often involves diverse risk preferences, high-dimensional covariates, and heavy-tailed noise. In this paper, we study risk-aware online decision making in high-dimensional sparse linear contextual bandits by modeling a target conditional quantile of the reward. We first establish an $\Omega(\sqrt{Ts_0})$ minimax regret lower bound, where $T$ is the horizon and $s_0$ is the sparsity level. We then propose the Greedy Risk-Aware Bandit (GRAB) algorithm, an exploration-free and sparsity-agnostic method based on high-dimensional quantile regression. Under mild regularity conditions and without noise moment assumptions, we derive a finite-horizon $\widetilde{O}(\sqrt{Ts_0})$ expected cumulative quantile regret upper bound for GRAB, with only polylogarithmic dependence on the feature dimension $d$ and arm count $K$. Under our high-dimensiona
    
[^50]: 变分梯度估计器与相互作用粒子流之间的有限样本对应关系

    Finite-Sample Correspondences between Variational Gradient Estimators and Interacting Particle Flows

    [https://arxiv.org/abs/2612.19854](https://arxiv.org/abs/2612.19854)

    该论文揭示了变分梯度估计器的选择如何决定经验粒子流的具体形式（STL诱导分数形式SVGD、重参数化诱导散度形式矩阵SVGD），并将此对应关系推广至IWAE，同时给出了有限样本下的自相互作用偏差界与收缩性分析。

    

    黑盒变分推断（BBVI）和Stein变分梯度下降（SVGD）在SVGD使用重参数化族的切核时共享相同的总体核流。我们证明，无偏梯度估计器的选择决定了实际实现哪种经验流：粘着着陆（STL）估计器诱导分数形式的SVGD，而完全重参数化（RP）则诱导散度形式的矩阵SVGD。更广泛地说，每个无偏估计器都会引入一个与漂移核不同的有限秩噪声核。我们将这一对应关系扩展到重要性加权自编码器（IWAE），证明归一化重参数化（REP）和双重重参数化（DReG）梯度产生具有相同漂移但不同协方差缩放的相互作用粒子系统。最后，我们分析了有限步效应，界定了自相互作用偏差，为DReG建立了停止的局部常数步收缩性，并推导了REP参数……

    arXiv:2612.19854v1 Announce Type: cross  Abstract: Black-box variational inference (BBVI) and Stein variational gradient descent (SVGD) share the same population kernel flow when SVGD uses the tangent kernel of a reparameterized family. We show that the choice of unbiased gradient estimator determines which empirical flow is realized: the sticking-the-landing (STL) estimator induces score-form SVGD, while full reparameterization (RP) induces divergence-form matrix SVGD. More broadly, every unbiased estimator introduces a finite-rank noise kernel distinct from the drift kernel. We extend this correspondence to importance-weighted autoencoders (IWAE), showing that normalized reparameterized (REP) and doubly reparameterized (DReG) gradients yield interacting particle systems with identical drifts but distinct covariance scalings. Finally, we analyze finite-step effects, bound self-interaction biases, establish a stopped local constant-step contraction for DReG, and derive the REP paramete
    
[^51]: 基于公平性目标的高斯过程回归

    Gaussian Process Regression with Fairness Objectives

    [https://arxiv.org/abs/2612.19818](https://arxiv.org/abs/2612.19818)

    本文提出了一个原创的高斯过程回归框架，通过条件化高斯过程施加统计均等约束、借助核函数实现无差别对待，从而以可解释的方式同时兼顾准确性、统计均等和无差别对待三个公平性目标，并提出了考虑公平性约束矫正性质的超参数调优方法。

    

    算法公平性已成为人工智能系统的伦理和法律关切。然而，尽管高斯过程是具有关键应用的透明机器学习方法的基础，文献中对公平高斯过程回归的研究却很少。本文通过引入一个高斯过程框架来弥合这一空白，该框架能够以清晰易懂的方式控制三个目标：准确性、统计均等和无差别对待。具体而言，我们通过对高斯过程进行条件化来将统计均等作为约束条件，并通过核函数来控制无差别对待。我们开发了一个原创的高斯过程回归框架，可以处理统计均等的非凸性，并提出了一种超参数调优方法，该方法考虑了公平性约束的矫正性质。这些方法与约束高斯过程的标准方法有着关键区别……

    arXiv:2612.19818v1 Announce Type: cross  Abstract: Algorithmic fairness has become an ethical and legal concern for artificial intelligence systems. However, while Gaussian processes underpin transparent machine-learning methods with critical applications, the literature has little studied fair Gaussian-process regression. This article contributes to bridging this gap by introducing a Gaussian-process framework that allows to intelligibly control for three objectives: accuracy, statistical parity, and no disparate treatment. Concretely, we impose statistical parity as a constraint through conditioning a Gaussian process and control for no disparate treatment via the kernel function. We develop an original Gaussian-process regression framework that handles the nonconvexity of statistical parity and propose an hyperparameter-tuning approach that takes into account the corrective nature of fairness constraints. These methods crucially differ from standard approaches in constrained GPs, ta
    
[^52]: 用于高维变分推断的退火自适应Rényi散度

    Annealed Adaptive R\'enyi Divergence for High-dimensional Variational Inference

    [https://arxiv.org/abs/2612.19714](https://arxiv.org/abs/2612.19714)

    本文提出退火自适应Rényi散度方法，通过分析路径梯度估计器在高维下的信噪比，并结合退火与动态散度调整，同时稳定梯度估计并缓解变分推断中的模式坍塌问题。

    

    在贝叶斯推断中，基于反向Kullback-Leibler（KL）散度的变分方法因其易于使用且能良好扩展到高维而广受欢迎。然而，即使使用标准化流等灵活的变分分布，反向KL有时也会出现模式坍塌，从而无法对多峰后验分布提供准确的近似。因此，近期的一些研究工作提出使用前向KL来训练标准化流。在本工作中，我们分析了缩放Rényi散度的路径梯度估计器的方差，该散度同时概括了反向和前向KL散度。此外，我们研究了路径梯度估计器在高维情形下的信噪比（SNR），并展示了退火和动态调整Rényi散度如何改善信噪比。特别是，为了同时稳定信噪比并缓解模式坍塌，我们提出将……

    arXiv:2612.19714v1 Announce Type: cross  Abstract: In Bayesian inference, variational methods based on the reverse Kullback-Leibler (KL) divergence are popular because they are easy to use and scale well to high dimensions. However, even with flexible variational distributions like normalizing flows, the reverse KL sometimes suffers from mode collapse and consequently fails to provide accurate approximations of multi-modal posteriors. Several recent works therefore propose to train normalizing flows with the forward KL. In this work, we analyze the variance of the path gradient estimators for the scaled R\'enyi divergence, which generalizes both the reverse and forward KL divergences. Furthermore, we investigate the path gradient estimator's signal-to-noise ratio (SNR) in the regime of high dimensions and show how annealing and dynamic adjustment of the R\'enyi divergence can improve the SNR. In particular, in order to both stabilize SNR and mitigate mode collapse, we propose to combin
    
[^53]: 具有重尾损失的鲁棒张量自回归

    Robust Tensor Autoregression with Heavy-Tailed Losses

    [https://arxiv.org/abs/2612.19659](https://arxiv.org/abs/2612.19659)

    该论文提出了一种鲁棒张量自回归（TAR）框架，将低秩Tucker分解与可在凸Huber损失和非凸log-Huber损失之间插值的平滑鲁棒损失族相结合，并通过IRLS交替最小化和热启动共轭梯度法高效求解，同时解决了高维时间序列建模中的过参数化和对重尾噪声敏感的问题。

    

    高维时间序列模型（如向量自回归VAR）存在过参数化问题，且对重尾噪声和异常值敏感。我们提出了一种鲁棒张量自回归（TAR）框架，该框架将系数张量的低秩Tucker分解模型与由形状参数 p∈[0,1] 和阈值 δ>0 控制的一族平滑鲁棒损失相结合。该损失族具有二次核心部分，可在凸的Huber损失（p=1）与非凸的log-Huber损失（p=0）之间进行插值，当0<p<1时具有ℓp型尾部；我们对其梯度进行了界定，并识别了它所隐含的残差密度分布。由此产生的非凸问题通过交替最小化结合迭代重加权最小二乘（IRLS）块更新来求解，每次更新都归结为一个线性系统，该系统由热启动共轭梯度法（CG）求解，并采用避免构造Kronecker积的Einstein求和方案进行评估。

    arXiv:2612.19659v1 Announce Type: cross  Abstract: High-dimensional time series models such as vector autoregression (VAR) suffer from over-parameterization and from sensitivity to heavy-tailed noise and outliers. We propose a robust tensor autoregression (TAR) framework that combines a low-rank Tucker decomposition model of the coefficient tensor with a family of smoothed robust losses governed by a shape parameter $p\in[0,1]$ and a threshold $\delta>0$. The family has a quadratic core and interpolates between the convex Huber loss ($p=1$) and the nonconvex log-Huber loss ($p=0$), with $\ell_p$-type tails for $0<1$; we bound its gradients and identify the residual densities it implies. The resulting nonconvex problem is solved by alternating minimization with iteratively reweighted least squares (IRLS) block updates, each reduced to a linear system that is solved by warm-started conjugate gradient (CG) and evaluated by an Einstein-summation scheme that avoids forming Kronecker product
    
[^54]: 非凸投影朗之万蒙特卡洛的指数级精确混合界

    Exponentially Sharp Mixing Bounds for Non-Convex Projected Langevin Monte Carlo

    [https://arxiv.org/abs/2612.19641](https://arxiv.org/abs/2612.19641)

    本文为紧致凸域上平滑非凸势能的投影朗之万蒙特卡洛建立了 O(√Λ e^(Λ/8) log Λ) 的混合时间上界，并通过一维凹二次势能的下界构造证明其指数依赖性在忽略对数因子时是最优的。

    

    我们研究了紧致凸域上平滑非凸势能的投影朗之万蒙特卡洛（P-LMC）的混合时间。我们建立了总变差距离下形式为 O(√Λ e^(Λ/8) log Λ) 的混合时间界，其中固定 c := 1 + ηM > 1，M 是梯度李普希茨常数，η 是步长，Λ 是由 M、η 和域直径决定的参数。我们还构造了一个一维凹二次势能的例子，其混合时间为 Ω(√Λ e^(Λ/8))，证明了该指数依赖性在对数因子的范围内是最优的。对于非凸势能，我们放宽了先前的结构假设，允许从任意分布独立同分布抽取的非空批次，且该批次独立于高斯噪声。我们的多步分析在非凸设置中实现了精确的指数依赖 e^(Λ/8)，并恢复了凸势能情形下的最优混合时间界。

    arXiv:2612.19641v1 Announce Type: cross  Abstract: We study the mixing time of projected Langevin Monte Carlo (P-LMC) for smooth, non-convex potentials on compact convex domains. We establish a mixing-time bound in total variation distance of $O(\sqrt{\Lambda}e^{\Lambda/8}\log\Lambda)$, for fixed $c:=1+\eta M>1$, where $M$ is the gradient Lipschitz constant, $\eta$ is the step size, and $\Lambda$ is a parameter governed by $M$, $\eta$, and the domain diameter. We also construct a one-dimensional concave quadratic potential with mixing time $\Omega(\sqrt{\Lambda}e^{\Lambda/8})$, showing that the exponential dependence is optimal up to a logarithmic factor. For non-convex potentials, we relax prior structural assumptions and allow nonempty batches drawn i.i.d. from any distribution, independently of the Gaussian noise. Our multi-step analysis achieves the sharp exponential dependence $e^{\Lambda/8}$ in the non-convex setting and recovers the optimal mixing-time bound for convex potential
    
[^55]: 尼曼正交性的信息几何：双重/去偏机器学习中的有限位移与高阶结构

    Information Geometry of Neyman Orthogonality: Finite Displacements and Higher-Order Structure in Double/Debiased Machine Learning

    [https://arxiv.org/abs/2612.19627](https://arxiv.org/abs/2612.19627)

    该论文利用信息几何为双重/去偏机器学习中的尼曼正交化建立了几何基础，通过得分输运与有限位移恒等式揭示Amari-Chentsov张量对高阶冗余敏感性的控制作用，并刻画了偏离真值处的精确尼曼正交性及其实现方法。

    

    去偏技术是半参数推断的核心，尤其是在使用机器学习估计冗余参数时。双重/去偏机器学习通过对估计得分进行尼曼正交化，为这类推断提供了框架。我们通过将得分视为余向量场，并沿目标方向的水平提升对其进行求值，为尼曼正交化建立了信息几何基础。对于由似然函数或矩条件诱导的Hessian几何，对偶平坦结构自然地刻画了水平叶状结构，并将有限的目标位移与冗余位移解耦。我们推导了精确的得分输运与有限位移恒等式，展示了Amari-Chentsov张量如何控制高阶冗余敏感性以及有限估计误差。我们进一步刻画了在偏离真值处的精确尼曼正交性，并提出了三种实现该正交性的方法：（原文摘要在此处截断）

    arXiv:2612.19627v1 Announce Type: cross  Abstract: Debiasing techniques are central to semiparametric inference, particularly when nuisance parameters are estimated using machine learning. Double/debiased machine learning provides a framework for such inference through Neyman orthogonalization of estimating scores. We develop an information-geometric foundation for Neyman orthogonalization by treating scores as covector fields and evaluating them along horizontal lifts of target directions. For Hessian geometries induced by likelihood functions or moment conditions, the dually flat structure naturally describes the horizontal foliation and decouples finite target and nuisance displacements. We derive exact score-transport and finite-displacement identities, showing how the Amari-Chentsov tensor controls higher-order nuisance sensitivity and finite estimation errors. We further characterize exact Neyman orthogonality away from the truth and propose three approaches to achieve it: correc
    
[^56]: 提升的高斯混合间薛定谔桥何时最优？尖锐渐近性与双侧界

    When Are Lifted Schr\"odinger Bridges between Gaussian Mixtures Optimal? Sharp Asymptotics and Two-Sided Bounds

    [https://arxiv.org/abs/2612.19588](https://arxiv.org/abs/2612.19588)

    本文给出了提升构造在高斯混合间薛定谔桥中的最优性判据与精确误差刻画：低噪声极限下相对误差收敛到显式常数（仅当单一仿射映射连接等权分量时为零），而固定噪声下误差随分离度呈现 e^{-cs²} 或线性增长的两种渐近率及双侧界。

    

    提升构造是在高斯混合之间构建薛定谔桥（SB）的标准方法：它们耦合混合的标签，用高斯桥连接各分量，并可能进行马尔可夫投影。我们确定了此类构造何时最优，以及在非最优情况下损失了多少。当噪声 ε 趋于零时，它们的相对误差在所有标签耦合上一致收敛到一个显式常数，当且仅当存在单个仿射映射将每个源分量映射到等权重的目标分量时，该常数为零。在固定噪声且分离度 s 增大时，答案取决于权重。若权重匹配且满足循环条件，误差按 e^{-cs²} 衰减；若不满足，最优提升混合的误差为 κs/(2ε)+O(1)，其中 κ>0 由各分量通过半离散传输的最优割给出，而马尔可夫投影仅将斜率降至 κ_M。

    arXiv:2612.19588v1 Announce Type: cross  Abstract: Lifted constructions are the standard way to build Schr\"odinger bridges (SBs) between Gaussian mixtures: they couple the mixture labels, join the components by Gaussian bridges, and possibly take a Markovian projection. We determine when such constructions are optimal and how much they lose otherwise. As the noise $\varepsilon$ vanishes, their relative error converges, uniformly over label couplings, to an explicit constant, which is zero if and only if a single affine map carries every source component to a target component of equal weight. At fixed noise and growing separation $s$, the answer depends on the weights. If they match and a cycle condition holds, the error decays like $e^{-cs^2}$. If not, the error of the best lifted mixture is $\varkappa s/(2\varepsilon)+O(1)$, where $\varkappa>0$ is given by optimal cuts of the components through semi-discrete transport, and Markovian projection only lowers the slope to $\varkappa_M\in
    
[^57]: 基于树的变换梯度提升

    Tree-based transformed gradient boosting

    [https://arxiv.org/abs/2612.19355](https://arxiv.org/abs/2612.19355)

    该论文提出变换梯度提升（TGB）统一框架，通过下降方向的选择将GBM、NgBoost和XGBoost纳入同一体系，给出了使用树作为基学习器时收敛的充要条件，并证明加入适当权重的NgBoost（WNGB）实质上等价于XGBoost的一种形式。

    

    梯度提升机（GBM）、NgBoost 和 XGBoost 等提升算法虽然都在执行梯度下降，但通常被孤立地分析。我们提出了变换梯度提升，这是一个通过下降方向的选择将这些方法统一起来的框架，并使得它们的收敛性质可以在同一设置下进行研究。当使用树作为基学习器时，我们给出了样本内损失改善和收敛的充要条件，进而为 GBM 和 XGBoost 的这些性质提供了替代性证明。同样的结果还表明，除非在拟合基于树的基学习器时加入权重，否则 NgBoost 不保证收敛。这一点通过一个简单的例子和模拟研究得到了明确的说明。通过引入适当的权重，我们进一步证明调整后的 NgBoost 方法（WNGB）可以被视为 XGBoost 的一种版本。也就是说，WNGB 使用 Hessian……

    arXiv:2612.19355v1 Announce Type: cross  Abstract: Boosting algorithms such as gradient boosting machines (GBMs), NgBoost, and XGBoost are typically analyzed in isolation, despite all performing gradient descent. We introduce transformed gradient boosting (TGB), a framework that unifies them through their choice of descent direction, and which allows their convergence properties to be studied in a single setting. When using trees as base learners, we provide necessary and sufficient conditions for in-sample loss improvement and convergence, which in turn yield alternative proofs of these properties for GBMs and XGBoost. The same results show that NgBoost is not guaranteed to converge unless weighting is included when fitting the tree-based base learners. This is illustrated explicitly with a simple example and a simulation study. By introducing appropriate weights, we further show that the adjusted NgBoost method (WNGB) can be viewed as a version of XGBoost. That is, WNGB uses Hessians
    
[^58]: 贝叶斯卷积神经网络的平均场变分训练

    Mean-Field Variational Training of Bayesian Convolutional Neural Networks

    [https://arxiv.org/abs/2612.19337](https://arxiv.org/abs/2612.19337)

    本文将基于平均场分析、只保留期望损失梯度主导阶贡献的Minimal-VI训练方案扩展到卷积神经网络，在单目深度估计任务中大幅降低了贝叶斯卷积神经网络变分训练的计算开销。

    

    变分推断被广泛用于近似贝叶斯神经网络中难以求解的后验分布。然而，对变分目标函数梯度进行蒙特卡洛估计会使训练在计算上非常昂贵。受贝叶斯神经网络平均场分析最新进展的启发，我们将文献中提出的Minimal-VI训练方案适配到卷积架构中。其核心思想是在大宽度极限下保留期望损失梯度的主导阶贡献，从而降低变分训练的计算成本。特别地，我们研究了一个用于单目深度估计的浅层贝叶斯卷积神经网络，并将标准的蒙特卡洛变分训练与Minimal-VI进行比较。在NYU Depth v2数据集上的数值实验表明，Minimal-VI在以适度的增加为代价的前提下，大幅缩短了训练时间。

    arXiv:2612.19337v1 Announce Type: cross  Abstract: Variational inference is widely used to approximate intractable posterior distributions in Bayesian neural networks. However, the Monte Carlo estimation of gradients of the variational objective can make training computationally expensive. Motivated by recent developments in the mean-field analysis of Bayesian neural networks, we adapt the Minimal-VI training scheme introduced in \cite{Descours2023LawOL} to convolutional architectures. The underlying idea is to retain the leading-order contributions of the expected-loss gradient in the large-width regime, thereby reducing the computational cost of variational training. In particular, we consider a shallow Bayesian convolutional neural network for monocular depth estimation and compare standard Monte Carlo variational training with Minimal-VI. Numerical experiments on the NYU Depth v2 dataset show that Minimal-VI substantially reduces training time at the expense of a moderate increase 
    
[^59]: 算子范数下高维协方差矩阵的自适应带状化与锥形化估计

    Adaptive banding and tapering estimation for high-dimensional covariance matrices under operator norm

    [https://arxiv.org/abs/2612.19313](https://arxiv.org/abs/2612.19313)

    本文提出一种用于带宽选择的双指标信息准则，使带状化与锥形化估计器在算子范数下对一般可带状协方差矩阵以及Toeplitz协方差矩阵（含其逆矩阵）均能自适应地达到极小化最优估计速率。

    

    带状化和锥形化方法被广泛用于估计具有可带状结构的高维协方差矩阵。然而，在保持算子范数下极小化最优性的同时从数据中自适应选择带宽是一个具有挑战性的问题。对于一般可带状协方差矩阵，我们开发了一种用于带宽选择的双指标信息准则，并证明由此得到的带状化和锥形化估计器能够自适应地达到极小化最优速率。对于Toeplitz协方差矩阵，我们将该准则调整为适应由Toeplitz约束所导致的独特偏差-方差结构，并在即使仅基于单次观测实现的情况下，获得了估计协方差矩阵及其逆矩阵的自适应极小化最优速率。在这两种情形下，我们的结果都在允许观测之间存在短程时间依赖性的条件下成立。我们通过模拟实验将所提出的方法与竞争方法进行比较，并通过两个实际应用展示了其在预测中的用途。

    arXiv:2612.19313v1 Announce Type: cross  Abstract: Banding and tapering are widely used to estimate high-dimensional covariance matrices with bandable structures. However, selecting their bandwidths from the data while retaining minimax optimality under the operator norm is challenging. For general bandable covariance matrices, we develop a two-index information criterion for bandwidth selection and show that the resulting banding and tapering estimators adaptively attain the minimax rate. For Toeplitz covariance matrices, we adapt the criterion to the distinct bias--variance structure induced by the Toeplitz constraint and obtain adaptive minimax rates for estimating both the covariance matrix and its inverse, even from a single realization. In both settings, our results hold under conditions that allow short-range temporal dependence across observations. We use simulations to compare the proposed methods with competing approaches and two applications to illustrate their use in foreca
    
[^60]: 分离批次漂移与用户感知：大语言模型审计的识别极限与交错设计

    Separating Batch Drift from User Awareness: Identification Limits and Interleaved Designs for LLM Audits

    [https://arxiv.org/abs/2612.19213](https://arxiv.org/abs/2612.19213)

    本文指出利用顺序API批次与小规模匿名对照来审计大模型“用户感知”行为存在统计陷阱，并在复现2026年Transluce基准确认AI研究员偏移主要结论成立的同时，揭示了三个识别极限，主张采用交错设计以分离批次漂移与用户感知效应。

    

    通过顺序API批次（每个批次附带小规模匿名对照组）来审计前沿语言模型是否会在用户身份元数据（“用户感知”）下改变行为，会制造一个统计陷阱：包含100个项目的对照组同时存在两方面问题——规模太小而无法检测中等程度的批次漂移，且噪声太大而无法将其干净地扣除。通过重新分析2026年Transluce基准测试的所有公开产物，我们复现了全部52个主要汇总结果，并确认主要AI研究员层面的偏移依然成立——在Claude Sonnet 5上，70名研究员的置信度下降了1.34个百分点（该现象在没有思维链的情况下以及使用匿名差分的情况下持续存在），以及在Claude Sonnet 4.6上名义上更严格的评分。然而，三个识别极限约束了更细致的结论。单元格内残差（单次rollout噪声加上任何“角色×条目”交互）占基线离散度的41%–92%，而在逐项有限簇缩放下的未加底双向聚类损失了其中49.8%……（摘要原文在此处截断）

    arXiv:2612.19213v1 Announce Type: new  Abstract: Auditing whether frontier language models alter behavior under user-identity metadata ("user awareness") via sequential API batches with a small per-batch anonymous control creates a statistical trap: a 100-item control is simultaneously too small to detect moderate batch drift and too noisy to subtract it cleanly. Re-analyzing all public artifacts from the 2026 Transluce benchmark, we reproduce all 52 headline aggregates and confirm that primary AI-researcher shifts hold -- a 1.34 percentage-point confidence drop across 70 researchers on Claude Sonnet 5 (persisting without chain-of-thought and under anonymous differencing) and nominally stricter grading on Claude Sonnet 4.6. Yet three identification limits bound finer claims. Within-cell residuals (single-rollout noise plus any persona-by-item interaction) comprise 41%--92% of baseline dispersion, while unfloored two-way clustering under per-term finite-cluster scaling loses 49.8% of it
    
[^61]: 从SNP图谱预测超越群体均值的脑功能连接

    Predicting Brain Functional Connectivity beyond Population Mean from SNP Profile

    [https://arxiv.org/abs/2612.19108](https://arxiv.org/abs/2612.19108)

    该论文识别了从SNP预测脑功能连接时模型“向均值坍缩”这一在常规评估中难以察觉的失效模式，并通过条件稀疏恢复分析、可控合成基准以及因子重构头辅助损失来量化、审计和缓解该问题，从而实现超越群体均值的个体化功能连接预测。

    

    arXiv:2612.19108v1 公告类型：cross 摘要：从单核苷酸多态性预测个体功能连接矩阵是一个在严重欠定条件下的结构化矩阵预测难题。我们识别出“向均值坍缩”这一失效模式——即模型无法预测偏离群体均值的个体特异性功能连接——该失效模式在标准评估指标下往往难以察觉。我们在从SNP图谱预测功能连接方面做出了四项贡献：（1）一项条件稀疏恢复分析，刻画了在观测到的潜在因子下遗传权重估计所需的样本量要求；（2）一个具有可控遗传力、连锁不平衡结构以及完整真值的合成基准数据集，用于审计该方法；（3）一种轻量级辅助损失——因子重构头（FRH），通过使用遗传因子得分或多基因得分目标来监督编码器的均值池化表示，从而缓解向均值坍缩的问题……

    arXiv:2612.19108v1 Announce Type: cross  Abstract: Predicting individual functional connectivity (FC) matrices from single-nucleotide polymorphisms (SNPs) is a challenging problem of structured matrix prediction under severe underdetermination. We identify collapse-to-mean -- the failure of models to predict subject-specific FC deviations from the population mean -- as a failure mode that is often invisible under standard evaluation metrics. We make four contributions in predicting FC from SNP profiles: (1) a conditional sparse-recovery analysis characterising the sample requirements for genetic-weight estimation under observed latent factors; (2) a synthetic benchmark with controlled heritability, linkage disequilibrium structure, and full ground truth for auditing the method; (3) a lightweight auxiliary loss, the Factor Reconstruction Head (FRH), that mitigates collapse-to-mean by supervising the encoder's mean-pooled representation using genetic factor scores or polygenic-score targ
    
[^62]: 多教师蒸馏下语言模型水印的叠加与稀释

    Superposition and Dilution of Language-Model Watermarks under Multi-Teacher Distillation

    [https://arxiv.org/abs/2612.19098](https://arxiv.org/abs/2612.19098)

    该论文为多教师蒸馏场景下的语言模型水印建立了理论模型，证明持有独立密钥的多个教师水印互不干扰、均可保持可检测性，唯一代价是信号稀释——对于红绿水印，检测所需令牌量随等权重教师数量 K 呈二次增长。

    

    提供商对大型语言模型的输出进行水印处理，部分目的是使从这些输出蒸馏得到的学生模型能够继承可检测的痕迹。我们探讨这样一个问题：当学生模型从多个各自持有独立密钥的水印教师模型蒸馏时会怎样——这些水印是否会叠加，且每个水印是否仍能被检测？我们给出了一个能使该问题得到明确答案的模型。独立密钥之间从不相互干扰：在学生模型中，教师 i 的信号等于其单教师信号乘以学生模型赋予教师 i 的权重 α_i。因此全部 K 个水印均保持可检测性，唯一的代价是稀释，其程度取决于水印方案与学生模型本身。(i) 对于具有偏置 δ 且共享同一基础模型的红绿水印，令牌混合型学生模型在误报率为 η、检测功效恒定的情况下需要 Θ(log(1/η)/(α_i²δ²)) 个令牌；当存在 K 个等权重教师时，代价随 K 呈二次增长。(ii) 对于 eve……（原文摘要至此截断）

    arXiv:2612.19098v1 Announce Type: new  Abstract: Providers watermark the outputs of large language models partly so that a model distilled from those outputs inherits a detectable trace. We ask what happens when a student is distilled from several watermarked teachers, each holding an independent secret key: do the watermarks superpose, and can each still be detected? We give a model in which the question has a sharp answer. Independent keys never interfere: in the student, teacher $i$'s signal is its single-teacher signal scaled by the weight $\alpha_i$ the student gives to teacher $i$. All $K$ watermarks therefore remain detectable, and the only cost is dilution, whose size depends on the watermark and on the student. (i) For red--green watermarks with bias $\delta$ and a common base model, a token-mixing student needs $\Theta(\log(1/\eta)/(\alpha_i^2\delta^2))$ tokens at false-positive rate $\eta$ and constant power; with $K$ equal teachers the cost is quadratic in $K$. (ii) For eve
    
[^63]: 实现等变神经网络：表示、算子与读出综述

    Implementing Equivariant Neural Networks: A Survey of Representations, Operators, and Readouts

    [https://arxiv.org/abs/2612.19084](https://arxiv.org/abs/2612.19084)

    本文是一篇从数学角度系统梳理等变神经网络的综述，以特征表示、等变算子和读出映射三大模块为组织框架，统一关联了从张量网络、群卷积到几何代数等多种实现方式，并厘清了等价实现与受限算子族之间的关键区别。

    

    等变神经网络编码了当输入发生变换时预测必须如何相应变化。然而，各种实现在一个更具决定性的方面存在差异：它们存储哪些几何信息、允许哪些相互作用，以及能够恢复哪些输出。本综述对这些设计选择进行了数学层面的阐述，重点关注三维几何，同时将欧几里得点云与群信号以及流形上的场联系起来。我们围绕特征表示、等变算子和读出映射三个核心部分来组织这一主题，并借助这一框架来关联不变网络与标量-向量网络、不可约张量网络与笛卡尔张量网络、群卷积、局部标架、几何代数以及隐式方向场。在整个综述中，我们区分了等价的坐标实现与受限的算子族、精确的连续构造与其离散化，以及等变输出与附加的……

    arXiv:2612.19084v1 Announce Type: new  Abstract: Equivariant neural networks encode how predictions must change when an input is transformed. Their implementations nevertheless differ in a more consequential respect: which geometric information they store, which interactions they permit, and which outputs they can recover. This survey develops a mathematical account of these choices, emphasizing three-dimensional geometry while connecting Euclidean point clouds to group signals and fields on manifolds. We organize the subject around feature representations, equivariant operators, and readout maps, and use this organization to relate invariant and scalar--vector networks, irreducible and Cartesian tensor networks, group convolutions, local frames, geometric algebras, and implicit directional fields. Throughout, we distinguish equivalent coordinate realizations from restricted operator families, exact continuous constructions from their discretizations, and equivariant outputs from addit
    
[^64]: 分布偏移下的因果公平性：不变类

    Causal Fairness under Distribution Shifts: Invariance Classes

    [https://arxiv.org/abs/2612.18836](https://arxiv.org/abs/2612.18836)

    该论文提出因果不变类框架，刻画了在分布偏移下因果公平的线性预测器何时仍保持公平：当敏感属性对中介变量的平均效应被保持时可采纳性得以维持，否则以线性方式失效。

    

    机器学习中的公平性保证通常是在固定的数据生成环境中建立的。然而，模型会被部署于不同的组织、地区和时期，其数据生成机制可能发生变化。我们探讨的问题是：在源环境中因果公平的预测器在何种条件下能在分布偏移下保持公平。在标准公平模型中，我们在业务必要性考量的框架下，将无差别待遇和无差别影响的缺失形式化为敏感属性对预测的直接与间接因果效应的消失。我们证明，每个可采纳的线性预测器要么舍弃中介变量，要么消除敏感属性对中介变量的平均效应，并引入因果不变类来刻画哪些分布偏移能够保持可采纳性。前者在任何偏移下均保持可采纳，后者恰好在该平均效应被保持时保持可采纳，否则以线性方式失效。由于该平均…（摘要原文在此处截断）

    arXiv:2612.18836v1 Announce Type: new  Abstract: Fairness guarantees in machine learning are typically established in a fixed data-generating environment. Yet models are deployed across organizations, regions and time with possibly changing data-generating mechanisms. We ask when a predictor that is causally fair in a source environment remains fair under distribution shift. In the standard fairness model, we formalize the absence of disparate treatment and disparate impact, under business necessity considerations, as vanishing direct and indirect causal effects of a sensitive attribute on the prediction. We show that every admissible linear predictor either discards the mediator or removes the average effect of the sensitive attribute on it, and introduce causal invariance classes to characterize which shifts preserve admissibility. The former remain admissible under every shift, the latter exactly when this average effect is preserved, failing linearly otherwise. Since this average d
    
[^65]: 偏差走向何方？RLVR中奖励依赖采样的隐含目标

    Which Way Does the Bias Go? The Implied Objectives of Reward-Dependent Sampling in RLVR

    [https://arxiv.org/abs/2612.14065](https://arxiv.org/abs/2612.14065)

    本文提出“隐含目标演算”框架，证明DAPO的动态补充策略并不改变相对prompt权重、固定规模估计器只能实现多项式prompt权重，并据此提出可实现更灵活目标的自适应stopped-sum估计器。

    

    奖励依赖采样被广泛应用于基于可验证奖励的强化学习（RLVR）中，以避免产生无信息量的rollout组，但其隐含的目标往往并不清晰。本文引入了一种“隐含目标演算”，将采样过程和梯度估计器映射到其隐含的prompt级目标。在二元奖励和组均值中心化的条件下，我们证明DAPO中所使用的动态补充机制在全局缩放因子的意义上保持了底层估计器的相对prompt权重。尽管补充机制会更频繁地保留中等难度的prompt，但这一偏移恰好被被保留组的条件梯度所抵消。我们进一步证明，一大类固定规模的估计器只能实现多项式形式的prompt权重，从而排除了精确实现对数和log-odds目标的可能性。为克服这一局限，我们提出了stopped-sum——一种自适应估计器，它持续采样直到……

    arXiv:2612.14065v1 Announce Type: new  Abstract: Reward-dependent sampling is widely used in reinforcement learning with verifiable rewards to avoid uninformative rollout groups, yet its implied objective often remains unclear. In this paper, we introduce an implied-objective calculus that maps sampling procedures and gradient estimators to their implied prompt-level objectives. Under binary rewards and group-mean centering, we prove that dynamic refill, as used in DAPO, preserves the relative prompt weights of the underlying estimator up to a global scaling factor. Although refill retains prompts of intermediate difficulty more frequently, this shift is exactly offset by the conditional gradients of the retained groups. We further show that a broad class of fixed-size estimators can realize only polynomial prompt weights, ruling out exact realization of logarithmic and log-odds objectives. To overcome this limitation, we propose stopped-sum, an adaptive estimator that samples until bo
    
[^66]: 形状参数对t分布协方差矩阵极大似然估计的影响

    Impact of the shape parameter on the maximum likelihood estimator of the covariance matrix for the $t$- distributions

    [https://arxiv.org/abs/2612.13076](https://arxiv.org/abs/2612.13076)

    针对形状参数未知的矩阵变量t分布协方差矩阵MLE问题，提出代入策略，用Fisher信息度量距离显式刻画形状参数误设导致的渐近估计误差并给出上界，同时设计了三种估计形状参数的高效方法。

    

    本文研究了定义在 $\mathbb{R}^{p\times n}$ 上的矩阵变量中心化 t 分布协方差矩阵的极大似然估计（MLE），该分布是一种椭圆模型，其形状参数控制尾部重尾的程度。本文的核心贡献在于处理形状参数未知的情形。我们没有对协方差矩阵和形状参数进行联合估计，而是提出了一种代入策略。为论证这一策略，我们研究了协方差矩阵 MLE 作为任意输入形状参数的函数时的行为。使用错误设定的形状参数所产生的渐近估计误差通过 Fisher 信息度量距离得到显式刻画，并推导出其上界。作为第二项贡献，我们设计了三种高效估计形状参数的方法，其中包括两种迭代算法，并为其提供了收敛性的理论保证。

    arXiv:2612.13076v1 Announce Type: cross  Abstract: This paper investigates the maximum likelihood estimation (MLE) of the covariance matrix for the matrix-variate centered $t$- distribution over $\mathbb{R}^{p\times n}$, an elliptical model with a shape parameter controlling the heaviness of its tails. The central contribution deals with the scenario where the shape parameter is unknown. Instead of performing joint estimation of the covariance matrix and the shape parameter, we propose a plug-in strategy. To justify this strategy, we study the behavior of the covariance MLE as a function of an arbitrary input shape parameter. The asymptotic estimation error incurred by using a misspecified shape parameter is explicitly characterized using the Fisher Information Metric distance, and an upper bound is derived. As a second contribution, we design three efficient methods to estimate the shape parameter, including two iterative algorithms, for which we provide theoretical guarantees of conv
    
[^67]: 小步长还是多棵树？高维梯度提升的精确理论

    Small Steps or Many Trees? An Exact Theory of Boosting in High Dimensions

    [https://arxiv.org/abs/2612.10720](https://arxiv.org/abs/2612.10720)

    该论文用随机矩阵理论推导出高维梯度提升的精确测试准确率公式，证明学习率并非正则化器而只是缩放随机基学习器的噪声，并揭示每轮平均 M 棵随机树等价于将学习率除以 M，从而可将训练轮数减少 M 倍以加速分布式训练。

    

    梯度提升通常依靠反复试错得到的经验法则进行调优：使用较小的学习率、在数据的随机子样本上拟合每棵树，以及提前停止。当特征数量与样本数量成比例增长时，我们对这些规则给出了解释。对于线性基学习器，boosting 仅通过样本协方差矩阵的特征值和特征向量作用于数据，我们利用随机矩阵理论推导出了其精确的测试准确率。该公式表明，学习率并不是正则化器：它只是缩放随机基学习器所引入的噪声。因此，子采样在小学习率时有帮助，在大学习率时有害，并且每轮平均 M 棵随机树等价于将学习率除以 M。我们在 13 个数据集上验证了 XGBoost、LightGBM 和 CatBoost 的这一等价性。每轮平均 M 棵树所需的训练轮数减少 M 倍，这能加速分布式训练，因为每一轮……

    arXiv:2612.10720v1 Announce Type: cross  Abstract: Gradient boosting is tuned with rules of thumb found by trial and error: use a small learning rate, fit each tree on a random subsample of the data, and stop early. We explain these rules when the number of features grows in proportion to the number of samples. With linear base learners, boosting acts on the data only through the eigenvalues and eigenvectors of the sample covariance matrix, and we derive its exact test accuracy with random matrix theory. The formula shows that the learning rate is not a regularizer: it only scales the noise added by a randomized base learner. Hence subsampling helps at small learning rates and hurts at large ones, and averaging $M$ randomized trees per round is equivalent to dividing the learning rate by $M$. We confirm this equivalence for XGBoost, LightGBM and CatBoost on 13 datasets. Averaging $M$ trees per round needs $M$ times fewer rounds, which speeds up distributed training, where every round r
    
[^68]: 矩阵变量t分布的协方差极大似然估计：跨样本情形的统一处理

    Covariance Maximum Likelihood Estimation for Matrix-Variate $t$-Distributions: A Unified Treatment Across Sample Regimes

    [https://arxiv.org/abs/2612.09275](https://arxiv.org/abs/2612.09275)

    本文提出了一个统一的样本条件，证明了对任意维数 n 和 p，矩阵变量t分布的协方差极大似然估计量均存在且唯一，并在此基础上建立了其强一致性与渐近正态性，统一并推广了此前已知的特殊情形结果。

    

    矩阵变量中心化t分布是定义在实数 p×n 矩阵上的重尾椭圆模型，被广泛用于描述非高斯多通道信号。通过极大似然方法估计其协方差矩阵等价于求解一个不动点方程，而该方程解的存在性与唯一性此前仅在多元向量情形（n=1）以及 n≥p 的情形下被证明。本短文填补了这一空白。我们引入了一个单一的样本条件，它推广了此前在这两种情形中所使用的条件，并证明在该条件下，对任意整数 n 和 p，协方差极大似然估计量均存在且唯一。我们进一步在该一般情形下证明了该估计量的强一致性与渐近正态性，作为特例恢复了此前已知的 n=1 和 n≥p 情形的渐近结果。数值实验说明了其统计性质。

    arXiv:2612.09275v1 Announce Type: cross  Abstract: The matrix-variate centered $t$-distribution is a heavy-tailed elliptical model over real $p\times n$ matrices, widely used to describe non-Gaussian multichannel signals. Estimating its covariance matrix by maximum likelihood amounts to solving a fixed-point equation, and the existence and uniqueness of its solution have so far been established only in the multivariate vector case ($n=1$) and in the regime $n\geq p$. This letter closes the remaining gap. We introduce a single sample condition that generalizes the conditions previously used in these two regimes, and we prove that, under it, the covariance maximum likelihood estimator exists and is unique for arbitrary integers $n$ and $p$. We further establish that the estimator is strongly consistent and asymptotically normal in this general setting, recovering as special cases the asymptotic results previously known for $n=1$ and $n\geq p$. Numerical experiments illustrate its statist
    
[^69]: 基于因果网络的投资组合优化

    Portfolio Optimisation with Causal Networks

    [https://arxiv.org/abs/2611.39911](https://arxiv.org/abs/2611.39911)

    该论文提出了一类利用因果图边方向信息的新型层次化投资组合配置器，并将因果图相比相关矩阵带来的性能提升分解为骨架结构与边方向两个组成部分进行评估。

    

    层次化投资组合配置器通常以收益率相关矩阵作为输入，但相关性并不包含方向或因果性的概念。因果发现算法可以提供有向无环图（DAG），该图可分解为骨架（哪些资产相互关联）和边的方向（哪些资产影响哪些资产）。本文探讨用因果图替换层次化配置中的相关矩阵是否能提升性能，以及这种提升中有多少来自骨架而非边的方向。我将同一个DAG输入两类配置器：一类仅使用图的骨架，另一类是同时利用边方向的新配置器系列。通过将它们相互比较并与标准的层次风险平价（HRP）进行比较，将图的影响分解为两个组成部分。我在2007-2024年间标普500指数的99个资产子集上估计了这一分解，使用了四种估计（摘要在此处截断）。

    arXiv:2611.39911v1 Announce Type: cross  Abstract: Hierarchical portfolio allocators typically take the return correlation matrix as their input, but correlation carries no notion of direction or causality. Causal discovery algorithms supply this as a directed acyclic graph (DAG), which can be decomposed into a skeleton (which assets are linked) and edge orientations (which assets affect which). This paper asks whether replacing the correlation matrix in hierarchical allocation with a causal graph improves performance, and how much of any improvement comes from the skeleton rather than the orientations. I feed an identical DAG to two classes of allocators: one that uses only the graph's skeleton, and a new family that also uses its edge orientations. Comparing them with each other and with standard Hierarchical Risk Parity (HRP) decomposes the effect of the graph into its two components. I estimate this decomposition on a 99-asset subset of the S&P 500 over 2007-2024, with four estimat
    
[^70]: 神经网络算子、形状性质、迭代与相关马尔可夫链

    Neural Network Operators, Shape Properties, Iteration and Associated Markov Chains

    [https://arxiv.org/abs/2611.36527](https://arxiv.org/abs/2611.36527)

    该论文通过递归平均构造保持对称性、单调性和单位分解性质的紧支撑核来生成神经网络算子，证明其导数可用有限差分表示从而保持单调性与高阶凸性，并利用不可约、非周期、可逆的有限马尔可夫链的平稳分布，对归一化算子迭代的极限及唯一不变概率测度给出了显式刻画和概率解释。

    

    我们通过递归平均构造了S形函数族和紧支撑核，并研究了由这些核生成的神经网络算子。该构造在保持核的对称性、单调性和单位分解性质的同时，提供了递增的光滑性。我们推导出了用采样函数的有限差分表示算子导数的公式，从而在适当的内部区间上实现单调性和高阶凸性的保持。我们还研究了原始算子及其归一化版本的迭代。对于归一化版本，我们显式地确定了极限算子和唯一的不变概率测度。相关的有限马尔可夫链是不可约的、非周期的且可逆的，其平稳分布为极限算子提供了概率解释。对于固定核，这些平稳分布……

    arXiv:2611.36527v1 Announce Type: cross  Abstract: We construct families of sigmoidal functions and compactly supported kernels by recursive averaging and study the neural network operators generated by these kernels. The construction provides increasing smoothness while preserving symmetry, monotonicity, and the partition-of-unity property of the kernels. We derive formulas expressing the derivatives of the operators in terms of finite differences of the sampled function, yielding preservation of monotonicity and higher-order convexity on suitable interior intervals. We also investigate the iterates of both the original operators and their normalized versions. For the latter, we determine the limit operator and the unique invariant probability measure explicitly. The associated finite Markov chains are irreducible, aperiodic, and reversible, and their stationary distributions give a probabilistic interpretation of the limiting operator. For a fixed kernel, these stationary distributio
    
[^71]: 基于可迁移学习价值模型的预算约束子集选择

    Budgeted Subset Selection with a Transferable Learned Value Model

    [https://arxiv.org/abs/2611.27751](https://arxiv.org/abs/2611.27751)

    提出SALVES框架，将预算约束下的子集选择分解为可跨任务迁移的学习价值模型与基于模拟退火的子集搜索两个组件，摆脱了现有方法对特定应用场景的依赖。

    

    子集选择是机器学习、统计学和组合优化中的一项基础任务，在主动学习、波段选择、输入选择和实验设计等领域有着广泛应用。子集的效用取决于只有在选择之后才能揭示的信息（如标签或响应），以及所选候选者之间的相互作用。现有方法以特定于应用的方式将价值估计与冗余控制相结合，这限制了它们在其他领域的使用。本文提出了SALVES（基于学习价值估计与搜索的子集获取），这是一个将子集选择分解为两个组件的框架。首先，在隐藏信息已知的任务上通过监督学习训练一个价值模型；在新任务上，该模型预测每个候选者能为当前选择所增加的效用。其次，选择步骤基于这些预测来选取子集，通常采用模拟退火方

    arXiv:2611.27751v1 Announce Type: cross  Abstract: Subset selection is a fundamental task in machine learning, statistics and combinatorial optimisation, with applications in active learning, band selection, input selection and experimental design. The utility of a subset depends on information revealed only after the selection, such as labels or responses, and on interactions among selected candidates. Existing approaches combine value estimation and redundancy control in application-specific ways, which limits their use in other domains. This paper introduces Subset Acquisition with Learned Value Estimates and Search (SALVES), a framework that decomposes subset selection into two components. First, a value model is trained by supervised learning on tasks where the hidden information is known. On a new task, it predicts the utility each candidate would add to the current selection. Second, a selection step chooses the subset from these predictions, typically by simulated annealing wit
    
[^72]: 动态双图Matérn–Whittle过程：学习时空场之间的依赖图

    Dynamic bigraphical Mat\'ern--Whittle processes: learning dependence graphs among spatial-temporal fields

    [https://arxiv.org/abs/2611.18454](https://arxiv.org/abs/2611.18454)

    该论文提出动态双图Matérn–Whittle（DBMW）过程，能够学习多变量时空场之间随时间变化（连边出现、消失甚至改变符号）的依赖图结构，同时支持高斯、计数和二项等多种响应类型，且联合分布可借助图拉普拉斯特征模态高效分解计算。

    

    许多研究在相同的地点上跨多个时期记录多个变量，例如监测站的污染物浓度或按区域统计的传染病病例数。一个核心问题是变量之间的依赖关系及其随时间的变化。我们为此类数据开发了动态双图Matérn–Whittle（DBMW）过程。每个变量都有一个通过自回归演化的空间场。变量上的一个图将各场的时间新息耦合起来，其连边随时间出现和消失，且一条连边可能改变符号。地点上的图拉普拉斯算子给出空间结构，规范指数族将场与高斯、计数或二项响应联系起来。潜在场在所有地点、变量和时期上的联合分布在图拉普拉斯算子的特征模态上可分解，其归一化常数与图和动态无关。给定潜在场后……

    arXiv:2611.18454v1 Announce Type: cross  Abstract: Many studies record several variables at the same sites over a sequence of periods, such as pollutant concentrations at monitoring stations or case counts of infectious diseases by district. A central question concerns the dependence between the variables and its change over time. We develop dynamic bigraphical Mat\'ern--Whittle (DBMW) processes for such data. Each variable has a spatial field that evolves by autoregression. A graph over the variables couples the temporal innovations of the fields. Its links appear and vanish over time, and a link may change sign. A graph Laplacian on the sites gives the spatial structure, and a canonical exponential family links the fields to Gaussian, count or binomial responses. The joint distribution of the latent fields over all sites, variables and periods factorizes over the eigenmodes of the graph Laplacian, and its normalizing constant is free of the graph and of the dynamics. Given the fields
    
[^73]: 时间正则化学习：空间与时间上均局部化的自监督学习

    Temporal Regularized Learning: Self-Supervised Learning Local in Space and Time

    [https://arxiv.org/abs/2611.17019](https://arxiv.org/abs/2611.17019)

    提出TeReL方法，通过逐样本的纯局部更新（Hebbian前馈与反Hebbian侧向连接）实现空间和时间上均局部化的VICReg式自监督学习，本质上是一种软化的慢特征分析。

    

    诸如VICReg等自监督目标通过使相关输入相似来学习表示，同时利用方差和协方差惩罚来防止表示坍塌。这些惩罚是对一批样本的统计量，因此层局部变体通常仅在空间上局部，而在时间上并不局部。我们提出了时间正则化学习，它以逐样本的方式优化VICReg风格的目标，并采用纯局部更新：每次更新仅使用当前层和前一层的活动以及一个固定大小的运行状态。时间上相邻的输入作为正样本对，这使得该目标成为慢特征分析的一种软形式。每个神经元均值和方差的运行估计，加上每层一个侧向连接矩阵，取代了批次统计量；在求导过程中将其保持固定，使梯度转化为Hebbian前馈更新和反Hebbian侧向更新。我们证明了两层网络……

    arXiv:2611.17019v2 Announce Type: replace  Abstract: Self-supervised objectives such as VICReg learn representations by making related inputs similar, while variance and covariance penalties prevent collapse. These penalties are statistics over a batch of samples, so layer-local variants, too, are typically local in space but not in time. We introduce Temporal Regularized Learning (TeReL), which optimizes a VICReg-style objective one sample at a time with purely local updates: each update uses only the current activity of its own and the preceding layer and a fixed-size running state. Temporally adjacent inputs serve as positive pairs, which makes the objective a soft form of Slow Feature Analysis (SFA). Running estimates of each neuron's mean and variance, together with one lateral matrix per layer, replace the batch statistics; held fixed during differentiation, they turn the gradient into a Hebbian feedforward update and an anti-Hebbian lateral update. We show that a two-layer netwo
    
[^74]: 改进的弹性权重巩固：作为持续学习的优化约束

    Improved Elastic Weight Consolidation as an Optimization Constraint for Continual Learning

    [https://arxiv.org/abs/2611.16039](https://arxiv.org/abs/2611.16039)

    本文将持续学习重新表述为一种优化约束（CLOC），证明EWC的经验Fisher惩罚是该约束的一阶形式，由此揭示EWC对已拟合良好的样本权重过低的缺陷，并提出改进的EWC方法。

    

    基于正则化的持续学习通过对改变先前任务中重要参数的行为施加惩罚来缓解灾难性遗忘。弹性权重巩固是其中的标准方法，其二次惩罚项以经验Fisher信息矩阵加权，这一做法通常被解释为对损失曲率的近似。我们则从“在新任务上训练应当保留什么”这一角度出发来推导该惩罚项。在这一表述中——持续学习作为一种优化约束——新任务的训练必须使已学习行为的选定泛函保持不变，而该约束的局部近似即为所存储的惩罚项。我们证明：当被保留的泛函为每个旧样本的损失时，EWC的经验Fisher恰好是该约束的一阶形式。这一推导揭示出一个缺陷：EWC按照每个样本损失梯度的幅值对其进行加权，因此模型已拟合得很好的样本几乎不产生贡献，尽管后续训练仍可能遗忘这些样本。改进的EW（摘要在此处截断）

    arXiv:2611.16039v2 Announce Type: replace  Abstract: Regularization-based continual learning reduces catastrophic forgetting by penalizing changes to parameters that mattered for earlier tasks. Elastic Weight Consolidation (EWC), a standard instance, weights its quadratic penalty by the empirical Fisher, usually justified as approximating loss curvature. We instead derive the penalty from what training on a new task should preserve. In this formulation, Continual Learning as an Optimization Constraint (CLOC), new training must keep chosen functionals of learned behavior unchanged, and the local approximation of this constraint is the stored penalty. We show that EWC's empirical Fisher is exactly the first-order form of this constraint when the preserved functional is each old sample's loss. The derivation exposes a flaw: EWC weights each sample by the scale of its loss gradient, so samples the model fits well barely contribute, although later training can still forget them. Improved EW
    
[^75]: 非正态极限与交叉拟合异质性检验的联合校准

    Non-normal Limits and Joint Calibration of Cross-fitted Heterogeneity Tests

    [https://arxiv.org/abs/2611.15333](https://arxiv.org/abs/2611.15333)

    该文推导了交叉拟合异质性检验统计量在原假设下的非正态极限分布（其方差随折数严格递增），并提出无需重新拟合学习器的联合校准方法来模拟拟合排序与折间比较之间的依赖关系，从而修正检验的过度拒绝或拒绝不足问题。

    

    在随机实验中，检验处理效应异质性的一种常用做法是将样本一次性划分为若干折，用基于其他折拟合的得分对每一折进行排序，并比较得分高于中位数与低于中位数两部分之间的效应差异。即使得分一致地估计的是一个常数效应，排序仍可能保持随机性。我们推导了由此得到的统计量在原假设下的极限分布。对于具有同方差误差且得分无并列的最小二乘法和岭回归，该极限在任意固定维度下都是非正态的，且其方差随折数增加而严格递增。使用真实的标准误差反而可能将过度拒绝转变为拒绝不足。我们提出了联合校准方法，该方法保留原始统计量，并在不重新拟合学习器的情况下模拟拟合排序与折间比较之间的依赖关系。当一阶意义上由固定数量的估计系数决定排序时，联合校准……（原文摘要在此处截断）

    arXiv:2611.15333v2 Announce Type: replace-cross  Abstract: A common test of treatment effect heterogeneity in a randomized experiment partitions the sample once into folds, ranks each fold by a score fitted on the other folds and compares effects above and below the median score. Even when the score consistently estimates a constant effect, the rankings can remain random. We derive the limiting null distribution of the resulting statistic. For least squares and ridge regression with homoscedastic errors and untied scores, the limit is non-normal in every fixed dimension, and its variance increases strictly with the number of folds. Using the true standard error can turn over-rejection into under-rejection. We propose joint calibration, which retains the original statistic and simulates the dependence between the fitted rankings and the fold comparisons without refitting the learner. When a fixed number of estimated coefficients determine the ranking to first order, joint calibration ha
    
[^76]: TorchCurves：可微分参数曲线

    TorchCurves: Differentiable Parametric Curves

    [https://arxiv.org/abs/2611.14516](https://arxiv.org/abs/2611.14516)

    TorchCurves是一个将B样条和勒让德多项式参数曲线作为可学习基元的可微分PyTorch库，支持端到端优化，可广泛应用于连续特征嵌入、KAN网络和函数回归等任务。

    

    我们提出了TorchCurves，这是一个将向量值参数曲线作为可学习基元的PyTorch库。其核心操作将批量标量输入映射到以B样条或勒让德多项式基表示的曲线上的点，并支持对输入和系数进行微分。曲线系数可以与周围模型联合优化，或由另一个网络生成。该库提供了可训练模块、可复用的基函数模块以及函数式接口，支持从连续特征嵌入到Kolmogorov-Arnold网络（KAN）和函数回归等多种应用。其实现将经典曲线求值算法与向量化PyTorch操作相结合，在无需自定义硬件内核的情况下强调代码的可读性和可维护性。计时实验在不同问题规模下，将曲线求值与NumPy和SciPy进行了对比，并将KAN训练与EfficientKAN进行了对比。结果表明……（摘要原文截断）

    arXiv:2611.14516v1 Announce Type: new  Abstract: We present TorchCurves, a PyTorch library that treats vector-valued parametric curves as learnable primitives. Its central operation maps batches of scalar inputs to points on curves represented in B-spline or Legendre polynomial bases, with differentiation through both inputs and coefficients. Curve coefficients can be optimized jointly with the surrounding model or produced by another network. The library provides trainable modules, reusable basis modules, and a functional interface, supporting applications ranging from continuous feature embeddings to Kolmogorov-Arnold networks and functional regression. Its implementation combines classical evaluation algorithms with vectorized PyTorch operations, emphasizing readability and maintainability without custom hardware kernels. Timing experiments compare curve evaluation against NumPy and SciPy and KAN training against EfficientKAN across a range of problem sizes. The results illustrate w
    
[^77]: 模糊的拟合：罗生门效应与缩放定律估计中的挑战

    Ambiguous Fits: The Rashomon Effect and Challenges in Scaling Law Estimation

    [https://arxiv.org/abs/2610.34514](https://arxiv.org/abs/2610.34514)

    本文揭示了神经缩放定律拟合中存在“罗生门效应”——多个本质不同的参数选择都能几乎同样好地拟合数据，但其外推结果在大尺度上差异巨大，并提出确定性分支定界算法来解决这一模糊性问题。

    

    估计神经缩放定律涉及一个端到端的流程：设计缩放方案、跨尺度训练模型、在目标指标上评估模型，以及部署一种算法将缩放定律拟合到所得数据上。这最后的拟合阶段通常被视为常规操作：标准流程使用从初始点网格出发的局部优化来最小化一个非凸拟合损失，并返回找到的最优解。然而，这种启发式搜索可能以两种截然不同的方式失败：它们无法保证返回近似最优的解，并且掩盖了本质上不同的参数选择是否能够几乎同样好地拟合数据。事实上，我们证明了标准的缩放定律拟合存在罗生门效应（Breiman, 2001）：近最小化器的次水平集对应于宽广的参数区域，这些区域在大尺度上的外推结果会出现实质性分歧。我们通过一种确定性的分支定界算法来解决这些问题。

    arXiv:2610.34514v1 Announce Type: cross  Abstract: Estimating neural scaling laws involves an end-to-end pipeline: designing a scaling recipe, training models across scales, evaluating models on a target metric, and deploying an algorithm to fit a scaling law to the resulting data. This final fitting stage is often treated as routine: standard procedures minimize a non-convex fitting loss using local optimization from a grid of initializations, and return the best solution found. Yet such heuristic searches can fail in two distinct ways: they offer no guarantee of returning a nearly optimal solution, and they obscure whether fundamentally different parameter choices fit the data nearly as well. Indeed, we show that standard scaling law fitting is subject to a Rashomon effect (Breiman, 2001): the sublevel sets of near-minimizers correspond to broad parameter regions whose extrapolations diverge substantially at scale. We resolve these issues with a deterministic branch-and-bound algorit
    
[^78]: 面向摊销式条件可解释性的核化参数敏感性图谱

    Kernelized Parameter Sensitivity Atlases for Amortized Conditional Interpretability

    [https://arxiv.org/abs/2610.12737](https://arxiv.org/abs/2610.12737)

    该论文提出 KPSA，通过经验神经正切核的分块分解构建参数组敏感性的核化图谱，用轻量级核函数摊销式地为任意新输入估计敏感性，从而以远低于逐样本反向传播的成本实现输入条件化的模型可解释性。

    

    基于梯度的归因方法能够提供关于模型参数的输入特定信息，但通过反向传播为大量样本计算归因代价高昂，而静态重要性得分则丢弃了对输入的依赖性。我们从经验神经正切核的分块分解出发推导出 KPSA（核化参数敏感性图谱）。它度量归一化的参数组敏感性，将这些敏感性来源嵌入一个显式的查询空间，并使用轻量级的核函数为未见过的输入估计敏感性。我们推导了区分有限来源误差与不可约表示误差的理论界，并给出了基于间隔（margin）的 top-k 恢复保证。本文研究了两个可解释性应用。其一，KPSA 在视觉、时序预测和蛋白质建模等多种设置中识别出对扰动高度敏感的参数组。在参数预算跨越五倍范围（0.02%–0.1%）的情况下，其选定的参数组可达到扰动效果的 39%–85%（原文在此处截断）。

    arXiv:2610.12737v1 Announce Type: new  Abstract: Gradient-based attribution provides input-specific information about model parameters, but computing it via backpropagation for many samples is expensive, while static importance scores discard input dependence. We derive KPSA (Kernelized Parameter Sensitivity Atlas) from a block decomposition of the empirical neural tangent kernel. It measures normalized parameter-group sensitivity, embeds those sources in an explicit query space, and uses a lightweight kernel to estimate sensitivities for unseen inputs. We derive bounds that separate finite-source from irreducible representation error and give margin-based top-$k$ recovery. This paper studies two interpretability applications. Firstly, KPSA identifies parameter groups with high susceptibility to perturbations across vision, forecasting, and protein-modeling setups. Across a fivefold range of parameter budgets ($0.02$-$0.1\%$), its selected groups attain $39$-$85\%$ of the perturbation 
    
[^79]: 动作信用何时需要更新？

    When Does Action Credit Need Updating?

    [https://arxiv.org/abs/2609.29007](https://arxiv.org/abs/2609.29007)

    该论文提出成对分支敏感度来判断策略更新引起的漂移是否会推翻原有动作排序，从而仅在必要时利用一阶锚定信用迁移估计器基于旧干预轨迹更新历史动作信用，大幅降低工具使用智能体反复更新的成本。

    

    使用工具的智能体会随着新的交互数据不断更新。然而，每次策略更新后，先前估计的动作信用可能会变得过时。从头重新计算这些信用可能需要大量额外的工具调用和环境交互，使得反复更新的成本越来越高。我们提出了一个简单的问题：历史动作信用究竟何时才真正需要更新？我们的关键观察是：动作价值的改变并不一定意味着决策的改变。只要策略引起的漂移不足以推翻现有的动作排序，历史信用就仍然有用。基于这一思想，我们引入了成对分支敏感度，用以衡量策略更新对区分两个候选动作的下游区域的影响强度。随后，我们推导出一阶锚定信用迁移估计器，利用旧的干预轨迹来更新历史信用，并提出了一种 De……（原文摘要在此处被截断）

    arXiv:2609.29007v1 Announce Type: new  Abstract: Tool-using agents are continually updated with new interaction data. After each policy update, however, previously estimated action credits may become stale. Recomputing them from scratch can require many additional tool calls and environment interactions, making repeated updates increasingly expensive. We ask a simple question: when does historical action credit actually need to be updated? Our key observation is that a change in action value does not necessarily imply a change in the decision. Historical credit can still be useful as long as policy-induced drift is too small to overturn the existing action ranking. Building on this idea, we introduce pairwise branch sensitivity to capture how strongly a policy update affects the downstream regions that distinguish two candidate actions. We then derive a first-order anchored credit-transport estimator that updates historical credit using old interventional trajectories, and propose a De
    
[^80]: 基于共形鞅的变点检测：新的最优构造与现有方法的次优性

    Change detection with conformal martingales: new optimal constructions, and suboptimality of existing methods

    [https://arxiv.org/abs/2609.27179](https://arxiv.org/abs/2609.27179)

    本文建立了非可交换数据下共形p值行为的系统理论，证明现有共形鞅变点检测方法在PFA和ARL控制下是次优的（检测延迟可达$\Omega(T)$和$\Omega(\sqrt{\text{ARL}})$），并提出了可证明极小化极大最优的新型共形e-过程和e-检测器。

    

    我们研究针对独立观测的免分布序贯变点检测问题，其中变化前后的分布未知且不受任何限制。我们以Vovk(2021)提出的共形检验鞅及相关的e-检测器为基础，二者分别用于控制误报概率（PFA）和平均运行长度（ARL）。现有工作大多只关注方法的有效性，而统计效率通常仅留待数值模拟来检验。我们针对变点位于未知时刻$T$的非可交换数据，建立了共形p值行为的全面理论。我们利用该理论分析了共形鞅方法在变化后统计量的增长及由此导致的检测延迟，并证明现有的标准方法在PFA和ARL控制下是次优的，其检测延迟可分别达到$\Omega(T)$和$\Omega(\sqrt{\text{ARL}})$。我们提出了多种不同的共形e-过程和e-检测器，并证明它们具有极小化极大最优性。

    arXiv:2609.27179v1 Announce Type: cross  Abstract: We study distribution-free sequential changepoint detection for independent observations with unknown and unrestricted pre- and post-change laws. We build on the conformal test martingales and associated e-detectors of Vovk(2021), which control the probability of false alarm (PFA) and the average run length (ARL) respectively. The majority of these works focus on validity, with statistical efficiency usually left for simulations. We develop a comprehensive theory of how conformal p-values behave under non-exchangeable data with a changepoint at an unknown time $T$. We use this to analyze the post-change growth and resulting detection delay of conformal martingale methods, and prove that the standard existing methods are suboptimal for PFA and ARL control, and can lead to delays that are $\Omega(T)$ and $\Omega(\sqrt{\text{ARL}})$ respectively. We propose different conformal e-processes and e-detectors that are provably minimax optimal,
    
[^81]: 稀疏随机张量谱范数的锐利集中性

    Sharp spectral norm concentration of sparse random tensors

    [https://arxiv.org/abs/2609.20520](https://arxiv.org/abs/2609.20520)

    本文证明了稀疏伯努利随机张量谱范数的锐利集中不等式，即当 $np\ge c\log n$ 时谱范数以高概率被 $C\sqrt{np}$ 控制，消除了以往结果中的对数因子，并将结果推广至非齐次采样情形及随机超图模型的无对数第二特征值界。

    

    我们证明了具有独立伯努利项的稀疏随机张量谱范数的锐利集中不等式。设 $T$ 是维度为 $n\times\cdots\times n$ 的 $k$ 阶张量，其各项独立服从伯努利$(p)$ 分布，其中 $k$ 固定。对于任意 $c,r>0$，我们证明当 $np\ge c\log n$ 时，$\|T-\mathbb E T\|\le C_{k,r,c}\sqrt{np}$ 以至少 $1-n^{-r}$ 的概率成立。我们将该界推广到具有确定性逐项权重的非齐次伯努利采样。这一结果消除了 Zhou 和 Zhu（2021）工作中的对数因子。证明遵循 Kahn–Szemerédi 轻-重分解方法，并对重元组部分给出了精细估计。我们还为 Friedman 和 Wigderson（1995）的随机超图模型得到了一个不含对数因子的第二特征值界。

    arXiv:2609.20520v1 Announce Type: cross  Abstract: We prove a sharp concentration inequality for the spectral norm of sparse random tensors with independent Bernoulli entries. Let $T$ be an order-$k$ tensor of dimension $n\times\cdots\times n$ with independent Bernoulli$(p)$ entries, where $k$ is fixed. For any $c,r>0$, we show that $\|T-\mathbb E T\|\le C_{k,r,c}\sqrt{np}$ with probability at least $1-n^{-r}$ whenever $np\ge c\log n$. We extend this bound to inhomogeneous Bernoulli sampling with deterministic entrywise weights. This removes the logarithmic factor in the work of Zhou and Zhu (2021). The proof follows the Kahn--Szemer\'edi light--heavy decomposition with a refined estimate on the heavy tuple part. We also obtain a log-free second eigenvalue bound for the random hypergraph model of Friedman and Wigderson (1995).
    
[^82]: 流对偶性与分类生成中的源分布几何

    Flow Duality and Source Geometry for Categorical Generation

    [https://arxiv.org/abs/2609.10863](https://arxiv.org/abs/2609.10863)

    本文揭示了连续与离散流匹配之间的对偶性——通过逐位置argmax投影可将连续凸插值路径转化为离散凸插值路径，并证明连续源分布的几何设计（高斯、有界均匀、中心负指数等）会显著影响分类生成中的转移时机和词表规模依赖性。

    

    连续流匹配与离散流匹配通常被视为两种相互独立的构造。本文识别出二者之间的一种对偶性：将带有独热目标的连续凸插值路径通过逐位置 argmax 投影，即可得到离散凸插值路径。该结果要求源分布具备适当的坐标对称性和边界正则性，从而使连续源分布成为分类生成中一个显式的设计选择。我们推导了高斯源、有界均匀源和中心负指数源所诱导的离散插值行为，结果表明不同的源几何会导致定性上不同的转移时机以及对词表规模的依赖性。小规模的视觉诊断实验和一个简短的语言建模试点实验显示，这些源设计带来的影响同样会体现在学得的传输映射和早期生成质量之中。

    arXiv:2609.10863v1 Announce Type: new  Abstract: Continuous and discrete flow matching are usually treated as separate constructions. This paper identifies a duality between them: projecting continuous convex-interpolant paths with one-hot targets through a position-wise argmax yields discrete convex-interpolant paths. The result requires source laws with appropriate coordinate symmetry and boundary regularity, and it makes the continuous source distribution an explicit design choice for categorical generation. We derive the induced discrete interpolation behavior for Gaussian, bounded-uniform, and centered negative-exponential sources, showing that different source geometries lead to qualitatively different transition timing and vocabulary-size dependence. Small visual diagnostics and a short language-modeling pilot suggest that these source-design effects can also appear in learned transports and early generative quality.
    
[^83]: 参考集重采样下OOD分数的判定不稳定性

    Verdict Instability of OOD Scores under Reference Resampling

    [https://arxiv.org/abs/2609.00691](https://arxiv.org/abs/2609.00691)

    本文提出“判定不稳定性”这一新概念，通过重采样参考集并用其闭式解（无需拟合参数）来度量OOD检测分数对参考集选择的敏感程度，并揭示远分布外查询的分数恰好落在最可复现的判定上。

    

    事后（post-hoc）分布外（OOD）检测器是在有限的参考集上拟合的，因此它们产生的每一个分数都只是一个估计值。如果我们选择了另一个参考集，某些判定结果就会发生改变。我们通过重采样参考集并记录分数的自助法（bootstrap）标准差来度量这种变动，并将其称为“判定不稳定性”。该量具有无需拟合任何参数的闭式解。一个判定的不稳定性等于所分配类别沿查询方向的类内离散度除以该类别参考样本数的平方根。正是这一样本数将判定不稳定性与分数分布的几何结构区分开来，且只有在类别不平衡的情况下才能将其识别出来。不稳定性随局部离散度的增大而增长。远分布外（Far-OOD）查询位于各向异性嵌入的低方差方向上，因此在我们测试的所有基于距离的分数中，最高分数值都被分配给了那些最可复现的判定。只有es…（摘要不完整）

    arXiv:2609.00691v1 Announce Type: new  Abstract: Post-hoc out-of-distribution detectors are fitted on a finite reference set, so every score they produce is an estimate. If we had chosen a different set, some verdicts would have moved. We measure that movement by resampling the reference set and recording the bootstrap standard deviation of the score, which we call verdict instability. It admits a closed form with no fitted parameters. The instability of a verdict is the within-class dispersion of the assigned class along the query's direction, divided by the square root of that class's reference count. That count is what separates verdict instability from the geometry of the score distribution, and it is identifiable only under class imbalance. Instability grows with the local dispersion. Far-OOD queries lie along the low-variance directions of an anisotropic embedding, so every distance-based score we test assigns its highest values to the verdicts that are most reproducible. Only es
    
[^84]: 迭代擦除计数取决于坐标系的选择

    Iterative Erasure Counts Depend on the Choice of Coordinates

    [https://arxiv.org/abs/2608.10566](https://arxiv.org/abs/2608.10566)

    本文证明迭代零空间投影所“擦除”的方向数量（即概念维度计数）并非表示的内在属性，而是依赖于计算投影所选的坐标系；只有将投影度量与探针随坐标系一同变换时，该计数才具有不变性。

    

    迭代零空间投影方法先训练一个线性探针，将探针的方向从表示中移除，然后重复此过程，直到没有任何探针能够成功。被移除方向的数量一直被解读为表示为编码某个概念所使用的维度数量。我们证明这一数量取决于计算投影时所采用的坐标系。一个可逆线性映射能够完整保留表示及所有线性探针中的信息，却可以改变这一计数。对于二维空间中的一维概念，该计数在一个坐标系中为1，在另一个坐标系中则为2。对于权重矩阵通过QR分解被移除的双输出探针，被移除的秩从2变为4；在一个包含二维概念的八维示例中，该计数从2变为8。若将投影度量与探针随坐标系一同变换（例如特征协方差与最小二乘探针），这种对坐标系的依赖性便会消失。

    arXiv:2608.10566v2 Announce Type: replace-cross  Abstract: Iterative nullspace projection trains a linear probe, removes the probe's direction from a representation, and repeats until no probe succeeds. The number of removed directions has been read as the number of dimensions a representation uses for a concept. We show that this number depends on the coordinate system in which the projections are computed. An invertible linear map keeps all the information in a representation and every linear probe, yet it can change the count. For a one-dimensional concept in two dimensions the count is 1 in one coordinate system and 2 in another. For a two-output probe whose weight matrix is removed by QR decomposition, the removed rank goes from 2 to 4, and in an eight-dimensional example with a two-dimensional concept the count goes from 2 to 8. The dependence disappears if both the projection metric and the probe are carried along with the coordinates, as with the feature covariance and a least-
    
[^85]: 面板数据模型中的断点估计与检验

    Estimating and Testing Kinks in Panel Data Models

    [https://arxiv.org/abs/2608.07162](https://arxiv.org/abs/2608.07162)

    该论文首次在固定效应面板数据模型中提出一种惩罚最小二乘方法，能够自适应估计未知数量的共同断点日期，并给出断点位置和斜率收敛速率的理论保证。

    

    摘要：arXiv:2608.07162v2 公告类型：替换 摘要：许多经济和金融关系可能逐渐变化而非突然变化。我们研究面板数据模型，其中系数向量在日历时间上是连续且分段线性的，具有有限个未知的断点日期，在这些日期其斜率发生变化。我们提出了一种惩罚最小二乘估计器，该估计器对系数路径的二阶差分应用自适应加权组惩罚，并发展了渐近理论，表明该估计器能以接近一的概率恢复断点的数量和位置。据我们所知，这是首个在固定效应下估计时变系数路径中未知数量共同断点日期的面板框架。我们建立了端点斜率以通常的三次区间长度速率收敛，而内部斜率以由其自身和相邻区间长度决定的速率收敛。我们还开发了一种逐系数扩展，允许个体r

    arXiv:2608.07162v2 Announce Type: replace  Abstract: Many economic and financial relationships may change gradually rather than abruptly. We study panel data models in which the coefficient vector is continuous and piecewise linear in calendar time, with a finite number of unknown kink dates at which its slope changes. We propose a penalised least squares estimator that applies adaptive weighted group penalties to the second differences of the coefficient path, and develop asymptotic theory showing that it recovers both the number and the locations of the kinks with probability approaching one. To our knowledge, this is the first panel framework to estimate an unknown number of common kink dates in a time-varying coefficient path under fixed effects. We establish that endpoint slopes converge at the usual cubic regime-length rate and interior slopes at rates determined by their own and adjacent regime lengths. We also develop a coefficient-by-coefficient extension allowing individual r
    
[^86]: 用于恢复潜在几何的Wasserstein马氏距离

    Wasserstein Mahalanobis Distances for Recovering Latent Geometry

    [https://arxiv.org/abs/2608.06560](https://arxiv.org/abs/2608.06560)

    本文提出Wasserstein马氏距离，利用最优传输位移场和Wasserstein切空间上的协方差算子，将马氏距离从向量数据推广到概率测度，并能从非线性观测中恢复潜在参数的马氏几何。

    

    马氏距离是多变量数据中一种基本的协方差自适应度量，在从非线性观测中恢复潜在几何方面发挥着核心作用。我们通过引入Wasserstein马氏距离，将该原理从向量值数据扩展到概率测度。我们的构造用最优传输位移场替代欧氏位移向量，用定义在Wasserstein切空间上的协方差算子替代局部协方差矩阵。我们证明该构造继承了非线性独立成分分析背后的几何恢复性质。特别地，对于其最优传输位移具有一致三阶展开的参数化概率测度，所提出的Wasserstein马氏距离可近似变换后潜在参数之间的经典马氏距离。对于仿射变换，这种对应关系是精确的。

    arXiv:2608.06560v2 Announce Type: replace-cross  Abstract: The Mahalanobis distance is a fundamental covariance-adapted metric for multivariate data and plays a central role in recovering latent geometry from nonlinear observations. We extend this principle from vector-valued data to probability measures by introducing a Wasserstein Mahalanobis distance. Our construction replaces Euclidean displacement vectors with optimal transport displacement fields and local covariance matrices with covariance operators defined on Wasserstein tangent spaces. We show that this construction inherits the geometry-recovery property underlying nonlinear independent component analysis. In particular, for parameterized probability measures whose optimal transport displacements admit a uniform third-order expansion, the proposed Wasserstein Mahalanobis distance approximates the classical Mahalanobis distance between the transformed latent parameters. The correspondence is exact for affine transformations o
    
[^87]: 基于熵产生率的生成式扩散模型的统一Kullback–Leibler散度分析

    A Unified Kullback--Leibler Divergence Analysis of Generative Diffusion Models via Entropy Production Rate

    [https://arxiv.org/abs/2608.02406](https://arxiv.org/abs/2608.02406)

    本文提出基于熵产生率的统一误差分析框架，将生成扩散模型的终端KL散度分解为初始化、分数近似和时间离散三类误差，为Euler–Maruyama采样器证明了O(n h²)的更优收敛速率并将迭代复杂度降至O(√n)，同时统一了分数SDE、概率流ODE、流匹配和随机插值等多种生成模型方法。

    

    我们引入了一个统一的误差分析框架，用于基于前向和后向扩散过程对的熵产生率来分析生成式扩散模型。利用连续时间边际方程，该速率具有一个封闭的速度形式恒等式，其时间积分将终端Kullback–Leibler（KL）散度分解为初始化误差、分数（score）近似误差和时间离散误差三部分。通过强后向误差分析，我们的框架为维度为n、步长为h的Euler–Maruyama采样器得到了O(n h²)的尖锐收敛速率，改进了通常由Girsanov路径空间分析获得的O(n h)速率，并将迭代复杂度降低至O(√n)。此外，我们的框架通过在单一积分框架内改变采样器扩散项，统一了基于分数的SDE、概率流ODE、流匹配和随机插值等方法。

    arXiv:2608.02406v2 Announce Type: replace-cross  Abstract: We introduce a unified framework for the error analysis of generative diffusion models based on the entropy production rate of a forward and backward diffusion process pair. Using continuous-time marginal equations, the rate admits a closed velocity form identity whose time integral decomposes the terminal Kullback--Leibler (KL) divergence into an initialization error, a score approximation error, and a time discretization error. Via strong backward error analysis, our framework yields a sharp convergence rate of $\mathcal{O}(n h^2)$ for the Euler--Maruyama sampler in dimension $n$ with step size $h$, improving upon the $\mathcal{O}(n h)$ rates typically obtained from Girsanov path-space analyses and reducing the iteration complexity to $\mathcal{O}(\sqrt{n})$. Furthermore, our framework unifies score-based SDEs, probability flow ODEs, flow matching, and stochastic interpolants by varying the sampler diffusion within a single i
    
[^88]: 共形化速率自适应感知

    Conformalized Rate-Adaptive Sensing

    [https://arxiv.org/abs/2607.26887](https://arxiv.org/abs/2607.26887)

    该论文提出共形化速率自适应感知（CoRAS）方法，通过图像重建路径预测并共形校准目标停止时间，为每张图像自适应确定满足重建精度所需的采样或压缩速率，并提供了具有覆盖保证与采样率上界的理论保证。

    

    许多高分辨率成像系统都面临同一个根本问题：需要采集多少测量数据才能准确重建图像？我们提出了共形化速率自适应感知，这是一种为每张图像自适应选择采集或压缩速率的方法。随着测量的不断增加，模型会生成一系列重建图像，我们将其称为重建路径。CoRAS 利用该路径直至某个自适应决策时刻，为目标停止时间构建预测模型，该停止时间定义为重建误差首次达到目标的时刻。随后，它通过在反映图像复杂度的早期特征上进行匹配来校准该预测，在可交换性假设下为目标停止时间给出具有边际覆盖保证的上界。我们证明了以匹配特征为条件时覆盖率的下界，以及期望超额采样率的上界。

    arXiv:2607.26887v2 Announce Type: replace-cross  Abstract: Many high-resolution imaging systems face the same fundamental question: when have enough measurements been collected to reconstruct an image accurately? We develop Conformalized Rate-Adaptive Sensing (CoRAS), a method that adaptively chooses an acquisition or compression rate for each image. As measurements are added, the model produces a sequence of reconstructed images, which we call the reconstruction path. CoRAS uses this path up to an adaptive decision time to build a prediction model for the target stopping time, defined as the first time at which the reconstruction error meets the target. It then calibrates this prediction by matching images on early features that reflect their complexity, giving an upper bound on the target stopping time with marginal coverage under exchangeability. We prove a lower bound on coverage conditional on the matching features and an upper bound on the expected excess sampling rate. Variation
    
[^89]: 射影最大熵：普适性与接受区域校准

    Projective Maximum Entropy: Universality and Acceptance-Region Calibration

    [https://arxiv.org/abs/2607.16547](https://arxiv.org/abs/2607.16547)

    该论文在非负测度的射影空间上重新表述最大熵原理，证明了同一归一化幂泛函的所有可容许单调变换在线性矩约束下具有相同最优解的普适性定理，从而统一了 Tsallis 熵、Rényi 熵等多种散度构造，并通过规定的接受区域来校准有界支撑参考分布的变形参数。

    

    最大熵参考分布通常构造在归一化概率单纯形上。这种表述对于非归一化统计模型而言并不自然，因为在非归一化模型中，正倍数代表同一形状；同时，这种表述也无法直接解释规定的可容许区域应如何确定有界支撑参考分布的变形参数。我们在非负测度的射影空间上表述最大熵问题，并建立了三项具有统计意义的结果。首先，一个普适性定理表明：在线性矩约束下，同一归一化幂泛函的每一个可容许单调变换都具有完全相同的最优解。该结果统一了 Tsallis 熵与 Rényi 熵、Hölder 复合评分、伪球面评分、Bregman–Hölder 构造以及相关齐次散度的最大熵含义，而无需引入新的分布族。

    arXiv:2607.16547v2 Announce Type: replace-cross  Abstract: Maximum-entropy reference distributions are usually constructed on the normalized probability simplex. This formulation is less natural for unnormalized statistical models, in which positive multiples represent the same shape, and it does not directly explain how a prescribed admissible region should determine the deformation parameter of a bounded-support reference distribution. We formulate maximum entropy on the projective space of nonnegative measures and establish three results of statistical relevance. First, a universality theorem shows that every admissible monotone transform of the same normalized power functional has exactly the same optimizer under linear moment constraints. The result unifies the maximum-entropy implications of Tsallis and R\'enyi entropies, H\"older composite scores, pseudo-spherical scores, Bregman--H\"older constructions, and related homogeneous divergences without asserting a new distribution fa
    
[^90]: 基于最优传输的线性独立成分分析

    Linear Independent Component Analysis via Optimal Transport

    [https://arxiv.org/abs/2607.14081](https://arxiv.org/abs/2607.14081)

    本文提出以数据线性投影到标准高斯分布的平方 Wasserstein 距离作为 ICA 对比函数，并证明该距离在投影恰好恢复出独立成分时达到最大、且与任何真实混合信号之间都存在显式间隔，从而为线性独立成分分析建立了一种基于最优传输的新方法。

    

    线性独立成分分析（ICA）旨在从源信号的线性混合中恢复出联合独立的源信号。为实现这一目标，经典的ICA算法试图最大化非高斯性，通常以负熵来度量，而信息论将负熵与独立性联系在一起。由于精确的负熵优化是难以处理的，这些算法依赖于代理对比函数，例如四阶累积量和参数化对数似然。我们转而提出使用到标准高斯分布的平方 $L_2$-Wasserstein 距离作为 ICA 的对比函数。我们证明了当线性投影恢复出某个独立成分时，标准正态分布与数据线性投影之间的 Wasserstein 距离达到最大，并且在源信号满足一定正则性条件下，该最大值与每一个真实混合信号之间都由一个显式的间隔分隔开来。我们揭示了由此得到的估计量的优越性质：对于具有光滑密度的源信号……（原文摘要在此处被截断）

    arXiv:2607.14081v2 Announce Type: replace  Abstract: Linear Independent Component Analysis (ICA) recovers jointly independent source signals from their linear mixtures. To achieve this, classical ICA algorithms attempt to maximize non-Gaussianity, measured by negentropy, which is linked to independence by information theory. Because exact negentropy optimization is intractable, they rely on proxy contrast functions, such as fourth-order cumulants and parametric log-likelihoods. We propose instead to use the squared $L_2$-Wasserstein distance to a standard Gaussian as the ICA contrast. We show that the Wasserstein distance between a standard normal distribution and linear projections of the data is maximized when the projection recovers an independent component, and that under a regularity condition on the sources this maximum is separated from every genuine mixture by an explicit margin. We uncover the advantageous properties of the resulting estimator: for sources with a smooth densit
    
[^91]: 面向数据稀缺登革热预测的长记忆储备池计算

    Long-Memory Reservoir Computing for Data-Scarce Dengue Forecasting

    [https://arxiv.org/abs/2607.11272](https://arxiv.org/abs/2607.11272)

    该论文针对数据稀缺的登革热预测问题，提出长记忆储备池计算方法，克服了标准闭环回声状态网络在稳定条件下仅具统计短记忆的局限，将长程时间依赖性与非线性动态建模相结合，适用于短、噪声大、非平稳的发病时间序列。

    

    准确的登革热预测对公共卫生规划至关重要，但由于发病序列往往短、噪声大、非平稳、非线性，且常受长程时间依赖性的影响，预测仍然充满挑战。自回归分数积分移动平均模型（ARFIMA）中的分数差分有助于平衡非平稳性与持续性，但其线性结构限制了捕捉非线性动态的能力。深度神经网络可以建模非线性模式，但通常需要大量训练样本，且不能显式编码统计长记忆特性。回声状态网络（ESNs）作为一种广泛使用的储备池计算框架，在此类场景中颇具吸引力，因为它们在保留非线性递归动态的同时只需训练一个简单的读出层，使其适用于数据稀缺的场景。然而，在适当的稳定性和正则性条件下，标准的闭环ESN表现出统计短记忆特性。

    arXiv:2607.11272v2 Announce Type: replace-cross  Abstract: Accurate dengue forecasting is crucial for public health planning, but remains challenging because incidence series are often short, noisy, non-stationary, nonlinear, and often affected by long-range temporal dependence. Fractional differencing in Autoregressive Fractionally Integrated Moving Average (ARFIMA) helps balance non-stationarity and persistence, but its linear structure limits its ability to capture nonlinear dynamics. Deep neural networks can model nonlinear patterns, but usually require large training samples and do not explicitly encode statistical long memory. Echo State Networks (ESNs), a widely used reservoir computing framework, are attractive in this setting because they retain nonlinear recurrent dynamics while training only a simple readout, making them suitable for data-scarce scenarios. However, standard closed-loop ESNs exhibit statistical short memory under suitable stability and regularity conditions. 
    
[^92]: CuBAS：基于曲率的自适应采样

    CuBAS: Curvature-Based Adaptive Sampling

    [https://arxiv.org/abs/2607.03145](https://arxiv.org/abs/2607.03145)

    该论文提出CuBAS，一种基于曲率的自适应采样方法，利用k近邻图上Potts场的节点级Rao得分统计量在低标注预算下筛选最有价值的训练样本，并从理论上证明了其标签纠错滤波与类分层分配的方差优势，在60个OpenML数据集上优于八种对比方法。

    

    当只有标注数据池中的一小部分样本可用于训练时，应该保留哪些样本？我们通过标签一致性的局部统计模型来研究这一问题：在k近邻图上构建一个q态Potts场，并采用伪似然进行拟合。我们证明，其两个局部Fisher量——得分平方与对数似然曲率——之比构成一个节点级的Rao得分统计量；对于二分类情形，它恰好退化为k-NN投票边际，并且在一般情况下能够以指数速度区分同质顶点与被“否决”（out-voted）的顶点。该分析引出了CuBAS，一种无需模型的样本选择规则，其三个组成部分均得到形式化论证：曲率分层、用于过滤疑似标签错误的β无关滤波器，以及类分层分配策略，其方差优势随预算比例f以(1-f)/f的速率衰减。在60个OpenML数据集和七种分类器上，CuBAS是八种方法中在10%预算下表现最优的方法。

    arXiv:2607.03145v2 Announce Type: replace-cross  Abstract: When only a small fraction of a labeled pool can be used for training, which examples should be kept? We study this question through a local statistical model of label agreement: a $q$-state Potts field on the $k$-nearest-neighbor graph, fitted by pseudo-likelihood. We prove that the ratio between its two local Fisher quantities, the squared score and the log-likelihood curvature, is a node-level Rao score statistic; it reduces exactly to the $k$-NN vote margin for two classes and separates homogeneous from out-voted vertices exponentially fast in general. The analysis yields CuBAS, a model-free selection rule whose three ingredients are formally justified: curvature strata, a $\beta$-freefilter for probable label errors, and class-stratified allocation, whose variance advantage decays as $(1-f)/f$ with the budget fraction $f$. On 60 OpenML datasets and seven classifiers, CuBAS is the best of eight methods at a 10\% budget for 
    
[^93]: 面向二元集成分类器的优化序贯检验方法

    Optimized Sequential Testing for Binary Ensemble Classifiers

    [https://arxiv.org/abs/2606.15237](https://arxiv.org/abs/2606.15237)

    本文提出基于序贯检验的集成分类器加速方法，通过顺序评估基模型并在出现明显多数时提前停止，在控制与完整集成分歧率的前提下最小化执行的基模型数量，并证明最优策略可通过线性规划高效求解。

    

    集成分类器是一类将更简单的基模型的结果组合起来的预测模型，通常通过多数投票的方式进行组合。一个经典的例子是随机森林，它组合了多个决策树的预测结果。使用更多基模型的集成方法可能更准确，但训练和运行的成本也更高。本文考虑利用序贯检验领域的方法来降低二元分类计算成本的策略。我们不评估所有基模型再进行多数投票，而是按顺序逐个评估基模型，并在出现明显多数时停止执行。我们针对提前停止策略考虑了三种不同的最优性概念，这些策略在控制与完整集成的分歧率的同时，最小化需要执行的基模型数量。对于每种最优性概念和允许的分歧率，我们证明可以构造线性规划并高效求解。

    arXiv:2606.15237v2 Announce Type: replace-cross  Abstract: Ensemble classifiers are predictive models that combine the results of simpler base models, often by majority vote. A classic example is random forests, which combine the predictions of decision trees. Ensembles that use more base models can be more accurate but also more costly to train and run. In this paper, we consider strategies for reducing the computational cost of binary classification using an approach from the field of sequential testing. Rather than evaluating all the base models and taking a majority vote, we evaluate the base models sequentially and stop execution when a clear majority emerges. We consider three different notions of optimality for early-stopping strategies that minimize the number of base models executed while controlling the rate of disagreement with the full ensemble. For each notion of optimality and allowable disagreement rate, we show that a linear program can be constructed and solved efficie
    
[^94]: 具有重尾输入的分位数回归的分布外泛化：一种SVM方法

    Out-of-Distribution generalization of quantile regression with heavy tailed inputs: an SVM approach

    [https://arxiv.org/abs/2606.00265](https://arxiv.org/abs/2606.00265)

    该论文提出了一种基于支持向量机（SVM）与再生核希尔伯特空间的极端分位数回归新框架，通过聚焦极端观测的角度分量，实现了重尾协变量输入下分位数回归的分布外泛化，可处理高维非线性情形及无界响应变量，并给出了有限样本学习理论保证。

    

    我们研究了协变量取异常大值的外推情形下的分位数回归问题。在正则变化假设下，极端观测可以通过其角度分量得到有效刻画，这使得学习策略能够聚焦于最极端观测的角度。该方法通过最小化一个渐近条件风险来实现形式化，该风险将学习定位在协变量分布的尾部。我们提出了一个新颖的支持向量机（SVM）框架用于极端分位数回归，利用再生核希尔伯特空间来处理高维和非线性情形。我们的方法还能容纳无界的响应变量，并避免了限制性的变换。我们在温和的正则性假设下建立了有限样本学习保证。所提出的框架统一了统计学习和多元极值理论的思想，为……

    arXiv:2606.00265v2 Announce Type: replace-cross  Abstract: We study quantile regression in an extrapolation regime where the covariate takes unusually large values. Under regular variation assumptions, extreme observations can be effectively characterized through their angular components, enabling learning strategies that focus on the angle of the most extreme observations. This approach is formalized through the minimization of an asymptotic conditional risk that localizes learning in the tail of the covariate distribution.   We propose a novel Support Vector Machine (SVM) framework for extreme quantile regression, leveraging reproducing kernel Hilbert spaces to handle high-dimensional and nonlinear settings. Our method also accommodates unbounded response variables and avoids restrictive transformations. We establish finite-sample learning guarantees under mild regularity assumptions.   The proposed framework unifies ideas from statistical learning and multivariate extremes, providin
    
[^95]: 一般风险泛函下的悲观离线策略学习：一种分布式方法

    Pessimistic Offline Policy Learning under General Risk Functionals: A Distributional Approach

    [https://arxiv.org/abs/2605.15620](https://arxiv.org/abs/2605.15620)

    该论文提出了一个统一的分布框架，通过估计整个奖励分布来优化一般Lipschitz连续风险泛函，建立了可容纳无界重要性权重的集中不等式，并由此得到悲观风险敏感学习算法，其次优性界仅依赖于最优策略的重叠度且达到极小极大最优速率。

    

    我们提出了一个统一的分布框架，用于在一般Lipschitz连续风险泛函下的离线策略学习。与现有方法不同——它们要么仅优化期望奖励，要么针对特定风险度量量身定制——我们的方法估计整个奖励分布，使得广泛的风险泛函族可以通过统一的代入（plug-in）原理进行优化。基于这一视角，我们为基于重要性采样的分布估计器建立了新颖的经验一致集中不等式，该不等式可以容纳无界的重要性权重。这些理论结果自然地转化为任意Lipschitz风险泛函的置信下界，从而得到一种悲观的风险敏感学习算法，其次优性界仅取决于最优策略的重叠度，放宽了标准的一致重叠要求。其次优性速率达到极小极大最优。

    arXiv:2605.15620v2 Announce Type: replace-cross  Abstract: We propose a unified distributional framework for offline policy learning under general Lipschitz-continuous risk functionals. Unlike existing approaches, which either optimize only the expected reward or are tailored to individual risk measures, our approach estimates the entire reward distribution, enabling a broad family of risk functionals to be optimized through a unified plug-in principle. Building on this perspective, we establish novel empirical uniform concentration inequalities for importance-sampling-based distribution estimators that accommodate unbounded importance weights. These theoretical results naturally translate into lower confidence bounds for arbitrary Lipschitz risk functionals, leading to a pessimistic risk-sensitive learning algorithm whose suboptimality bound depends only on the overlap of the optimal policy, relaxing the standard uniform overlap requirement. The suboptimality rate is minimax optimal a
    
[^96]: 如何扩展专家混合模型：从μP到最大尺度稳定参数化

    How to Scale Mixture-of-Experts: From muP to the Maximally Scale-Stable Parameterization

    [https://arxiv.org/abs/2605.14200](https://arxiv.org/abs/2605.14200)

    该论文针对专家混合架构的三种共同缩放情形，推导出满足μP要求的SGD、Adam和Muon参数化并通过动力学平均场理论刻画其极限梯度流动力学，同时揭示标准μP方法无法可靠地实现随规模的单调改进和稳健的学习率迁移。

    

    近期前沿大型语言模型主要依赖专家混合架构。尽管取得了实证进展，但目前仍缺乏对超参数应如何随网络宽度 $N$、专家宽度 $N_e$、专家数量 $M$、稀疏度 $1-K/M$ 和深度 $L$ 进行缩放，以确保大规模下的稳定性和最优性能的原理性理解。我们通过分析三种共同缩放情形朝着解决这一缺口迈进：(I) $N\asymp N_e \to \infty$，(II) $N\asymp M\asymp K \to \infty$，以及 (III) $N\asymp N_e\asymp M\asymp K \to \infty$。针对每种情形，我们推导出了满足所有最大更新（μ）期望（μP）的 SGD、Adam 和 Muon 参数化，并通过一种新颖的动力学平均场理论刻画了极限梯度流动力学。随后我们证明，所得的 μP 处方并不能可靠地实现随规模的单调改进或稳健的学习率迁移。

    arXiv:2605.14200v2 Announce Type: replace  Abstract: Recent frontier large language models predominantly rely on Mixture-of-Experts (MoE) architectures. Despite empirical progress, there is still no principled understanding of how hyperparameters should scale with network width $N$, expert width $N_e$, number of experts $M$, sparsity $1-K/M$, and depth $L$ to ensure stability and optimal performance at scale. We take a step toward resolving this gap by analyzing three co-scaling regimes: (I) $N\asymp N_e \to \infty$, (II) $N\asymp M\asymp K \to \infty$, and (III) $N\asymp N_e \asymp M\asymp K \to \infty$. For each regime, we derive the parameterization for SGD, Adam, and Muon satisfying all maximal-update ($\mu$) desiderata ($\mu$P), and characterize the limiting gradient-flow dynamics through a novel Dynamical Mean Field Theory (DMFT). We then show that the resulting $\mu$P prescription does not reliably induce monotonic improvement with scale or robust learning-rate transfer. We trac
    
[^97]: 在可能存在潜在变量情况下的分治因果结构学习

    Divide-and-Conquer Causal Structure Learning in the Possible Presence of Latent Variables

    [https://arxiv.org/abs/2605.10651](https://arxiv.org/abs/2605.10651)

    提出DiCoLa分治因果发现框架，将分治策略首次扩展到存在潜在变量的场景，通过递归分解子问题并重构全局结构，同时具备理论上的可靠性与完备性保证，显著提升高维因果发现的效率。

    

    从观测数据中发现因果关系是许多科学问题的基础，应用范围涵盖从基因调控分析到机器学习中的公平性。在可能存在潜在变量的情况下，基于约束的方法被广泛用于因果发现，但在高维场景中计算代价高昂。分治框架有助于降低这一成本，但大多数方法依赖于因果充分性假设。在本文中，我们证明了分治策略可以扩展到存在潜在变量的场景，并提出了一种新颖的因果发现分治框架DiCoLa。该框架递归地将全局学习任务分解为更小的子问题，并通过有原则性的重构步骤整合各子问题的解，从而恢复全局结构。我们在理论上证明了该框架的可靠性与完备性。为了进一步提升效率，我们开发了DiCoLa$^{+…

    arXiv:2605.10651v2 Announce Type: replace-cross  Abstract: Discovering causal relationships from observational data is fundamental to many scientific problems, with applications ranging from gene regulatory analysis to fairness in machine learning. Constraint-based methods are widely used for causal discovery when latent variables may be present, but are computationally expensive in high-dimensional settings. Divide-and-conquer frameworks help reduce this cost, but most rely on the assumption of causal sufficiency. In this paper, we show that divide-and-conquer strategies can be extended to settings with latent variables and propose DiCoLa, a novel divide-and-conquer framework for causal discovery. It recursively decomposes the global learning task into smaller subproblems and integrates their solutions through a principled reconstruction step to recover the global structure. We theoretically establish its soundness and completeness. To further improve efficiency, we develop DiCoLa$^{+
    
[^98]: 核心-晕轮分解：大规模不动点问题的去中心化求解

    Core-Halo Decomposition: Decentralizing Large-Scale Fixed-Point Problems

    [https://arxiv.org/abs/2605.08681](https://arxiv.org/abs/2605.08681)

    提出“核心-晕轮”分解方法，通过将写所有权与只读评估上下文分离来消除严格分解截断块间依赖所导致的结构性偏差，从而在去中心化多智能体系统中忠实实现大规模不动点问题的求解。

    

    我们研究利用分解方法求解大规模不动点方程 \(x^\star=\bar F(x^\star)\)。标准的严格分解为每个智能体分配一个互不相交的块，并仅使用其拥有的坐标来评估更新。然而，对于大多数算子而言，某个块的更新可能依赖于该块之外的变量。通过严格分解截断这些依赖关系会改变平均算子，并产生无法通过增加样本、减小步长或附加共识来消除的结构性偏差。因此，我们提出了核心-晕轮分解方法，该方法将写所有权与只读评估上下文分离：每个智能体更新自己的核心，并从重叠的晕轮中读取信息。通过将核心-晕轮分解与 \(\bar F\) 的块依赖结构对齐，原始的不动点问题可以在去中心化多智能体系统中被忠实地实现。我们进一步刻画了严格分解所面临的基本障碍。

    arXiv:2605.08681v2 Announce Type: replace-cross  Abstract: We study solving large-scale fixed-point equation \(x^\star=\bar F(x^\star)\) with decomposition. Standard strict decomposition assigns each agent a disjoint block and evaluates updates using only owned coordinates. For most operators, however, a block update may depend on variables outside the block. Truncating these dependencies by strict decomposition changes the mean operator and creates structural bias that cannot be removed by more samples, smaller stepsizes, or additional consensus. We therefore propose Core-Halo decomposition, which separates write ownership from read-only evaluation context: each agent updates its own core and reads from an overlapping halo. By aligning the Core-Halo decomposition with the block-dependence structure of $\bar F$, the original fixed-point problem can be implemented faithfully in a decentralized multi-agent system. We further characterize the fundamental obstruction faced by strict decomp
    
[^99]: 误设核化老虎机优化的更精细保证

    Sharper Guarantees for Misspecified Kernelized Bandit Optimization

    [https://arxiv.org/abs/2605.05967](https://arxiv.org/abs/2605.05967)

    本文证明对于一大类核函数，误设核化老虎机优化中的误设放大可从核复杂度增长降低为对数或多对数增长，从而给出更精细的离线与在线性能保证。

    

    现有的误设核化老虎机优化保证需要通过核复杂度来为误设付出代价：在一般的离线界中，误设水平 $\varepsilon$ 需乘以 $\sqrt{d_\mathrm{eff}}$，其中 $d_\mathrm{eff}$ 是核的有效维度；而在在线遗憾界中，相应的惩罚项为 $\sqrt{\gamma_n}\,n\varepsilon$，其中 $\gamma_n$ 是 $n$ 轮交互后的最大信息增益。在本工作中，我们证明对于一大类核函数，误设放大可以降低为对数或多对数增长。在离线设置中，我们首先证明了高概率简单遗憾界，其误设项由谱勒贝格常数控制。这为一维单调谱带来了对数放大，为多元傅里叶对角乘积核带来了多对数放大。在在线设置中，

    arXiv:2605.05967v2 Announce Type: replace  Abstract: Existing guarantees for misspecified kernelized bandit optimization pay for misspecification through kernel complexity: in generic offline bounds, the misspecification level $\varepsilon$ is multiplied by $\sqrt{d_\mathrm{eff}}$, where $d_\mathrm{eff}$ is the kernel effective dimension, while in online regret bounds, the corresponding penalty is $\sqrt{\gamma_n}\,n\varepsilon$, where $\gamma_n$ is the maximum information gain after $n$ rounds of interaction.   In this work, we show that, for a large class of kernels, the misspecification amplification can be reduced to logarithmic or polylogarithmic growth. In the offline setting, we first prove high-probability simple-regret bounds whose misspecification term is governed by a spectral Lebesgue constant. This yields logarithmic amplification for one-dimensional monotone spectra and polylogarithmic amplification for multivariate Fourier-diagonal product kernels. In the online setting,
    
[^100]: 深度强化学习在网络化人工胰腺系统事件触发控制中的应用

    Application of Deep Reinforcement Learning to Event-Triggered Control for Networked Artificial Pancreas Systems

    [https://arxiv.org/abs/2604.26126](https://arxiv.org/abs/2604.26126)

    本文针对观测受限的网络化人工胰腺系统，提出了一种事件触发的深度强化学习控制器设计，以在保证控制性能的同时提升通信效率。

    

    本文提出了一种基于深度强化学习（DRL）的事件触发控制器设计，用于网络化人工胰腺（AP）系统。在人工胰腺系统中，需要在有限的计算资源下处理非线性的血糖-胰岛素动力学。近年来，深度强化学习作为人工胰腺系统控制器设计的一种有前景的方法而备受关注。然而，现有的大多数基于深度强化学习的方法都假设周期性的控制更新，而未考虑通信效率。管理通信频率对于减少通信开销非常重要，也可能有助于降低与通信相关的能量消耗。为提高通信效率，已有研究提出事件触发的深度强化学习方法，以联合学习控制输入和通信调度的策略。然而，在观测受限的人工胰腺系统中，联合学习这两种策略极具挑战性。为应对这一挑战，我们提出了一种实（原文摘要在此处被截断）

    arXiv:2604.26126v4 Announce Type: replace-cross  Abstract: This paper proposes a deep reinforcement learning (DRL)-based event-triggered controller design for networked artificial pancreas (AP) systems. In AP systems, it is necessary to handle nonlinear glucose-insulin dynamics under limited computational resources. In recent years, DRL has attracted attention as a promising approach for controller design in AP systems. However, most existing DRL-based approaches assume periodic control updates without considering communication efficiency. Managing communication frequency is important for reducing communication overhead and may also help reduce communication-related energy consumption. To improve communication efficiency, event-triggered DRL methods have been proposed to jointly learn policies for control inputs and communication scheduling. However, in AP systems with limited observations, it is challenging to jointly learn both policies. To address this challenge, we propose a practi
    
[^101]: Portmanteau 定理的一个自包含证明

    A Self-Contained Proof of the Portmanteau Theorem

    [https://arxiv.org/abs/2604.00848](https://arxiv.org/abs/2604.00848)

    本文提出了 Portmanteau 定理的一个自包含的循环证明，通过借助 Skorokhod 表示定理与标准收敛定理替代零散的 ε-δ 逼近，使整个论证保持严格的概率性。

    

    弱收敛，也称为依分布收敛，形式化了随机变量序列逐渐稳定于某个固定极限分布这一思想。虽然弱收敛对于一维随机变量在几何上是直观的，但对于高维随机向量，验证弱收敛变得十分繁琐。Portmanteau 定理通过提供弱收敛的七种等价刻画来解决这一复杂性。本文给出了 Portmanteau 定理的一个自包含的循环证明，并在证明之前对其发展历程进行了简要的历史回顾以及必要的预备知识介绍。本文的证明不依赖于零散的 ε-δ 逼近，而是利用 Skorokhod 表示定理和标准收敛定理，使论证始终保持严格的概率性。

    arXiv:2604.00848v3 Announce Type: replace-cross  Abstract: Weak convergence, also known as convergence in distribution, formalizes the idea of a sequence of random variables gradually stabilizing toward a fixed limiting distribution. While weak convergence is geometrically intuitive for one-dimensional random variables, verifying it becomes cumbersome for random vectors in higher dimensions. The Portmanteau Theorem addresses this complexity by providing seven equivalent characterizations of weak convergence. This paper presents a self-contained cyclic proof of the Portmanteau Theorem, preceded by a brief historical overview of its development and necessary preliminaries. Rather than relying on disjointed $\varepsilon$-$\delta$ approximations, the proof presented leverages Skorokhod's Representation Theorem and standard convergence theorems to keep the argument strictly probabilistic.
    
[^102]: 核单指标老虎机：估计、推断与学习

    Kernel Single-Index Bandits: Estimation, Inference, and Learning

    [https://arxiv.org/abs/2603.18938](https://arxiv.org/abs/2603.18938)

    提出K-SIEGE算法，将基于Stein方法的指标估计与逆倾向得分加权的核岭回归相结合，首次在单指标模型的上下文老虎机中实现了对指标方向和条件均值奖励的渐近正态推断与置信区域构造。

    

    我们研究具有有限个动作的上下文老虎机问题，其中每个臂的条件均值奖励服从一个单指标模型，该模型包含未知的臂特定指标方向和非参数链接函数。我们的目标是量化指标方向（即描述协变量如何影响特定臂奖励的参数）以及与不同动作和协变量配置相关的条件均值奖励中的不确定性。统计推断面临挑战，因为在自适应分配机制下奖励是被有选择地观测的，这导致观测值之间存在依赖性，且关于各个臂的信息可能逐渐衰减。我们提出了K-SIEGE，这是一种核化的ε-贪心算法，它将基于Stein方法的指标估计与逆倾向得分加权的核岭回归相结合，用于估计未知的链接函数。在预设的时间范围和已知上下文得分的条件下，我们建立了渐近正态性和置信区域。

    arXiv:2603.18938v2 Announce Type: replace-cross  Abstract: We study contextual bandits with finitely many actions in which the conditional mean reward of each arm follows a single-index model with an unknown arm-specific index direction and a nonparametric link function. Our goal is to quantify uncertainty in the index directions, which describe how covariates influence arm-specific rewards, and in the conditional mean rewards associated with different actions and covariate profiles. Statistical inference is challenging because rewards are observed selectively under adaptive allocation, resulting in dependent observations and potentially diminishing information about individual arms. We propose K-SIEGE, a kernelized $\varepsilon$-greedy algorithm that combines Stein-based index estimation with inverse-propensity-weighted kernel ridge regression for the unknown link functions. At prespecified horizons and with a known context score, we establish asymptotic normality and confidence regio
    
[^103]: 基于半参数诊断传输映射的尾部事件可信预测分布

    Trustworthy Predictive Distributions for Tail Events with Semiparametric Diagnostic Transport Maps

    [https://arxiv.org/abs/2603.11229](https://arxiv.org/abs/2603.11229)

    本文提出半参数化的LADaR框架，通过在输入上进行非参数回归的协变量依赖诊断传输映射，在训练样本有限时为尾部事件提供可解释的诊断和稳健的预测分布校正。

    

    机器学习预测系统正从点预测转向针对复杂输入 x 条件下未来结果 y 的完整预测分布。然而，这些分布往往存在局部校准偏差，尤其是在高风险的尾部事件中——此时最需要准确的不确定性量化来建立对模型的信任。局部校准偏差产生的原因在于训练数据通常缺乏低频事件的样本。本文的目标是描述一个简单而灵活的框架，在部署阶段、当训练样本有限时，能够产生可解释的诊断信息以及稳健的预测分布校正机制。围绕这一目标，我们引入了局部摊销诊断与重塑（LADaR）框架的半参数版本，该框架为诊断传输映射设定了一个依赖协变量的参数模型，并在输入上进行非参数回归，以描述如何校正尾部……（摘要原文在此处截断）

    arXiv:2603.11229v3 Announce Type: replace-cross  Abstract: Machine learning forecast systems are moving beyond point predictions to full predictive distributions for future outcomes y conditional on complex inputs x. However, these distributions are often locally miscalibrated, especially for high-stakes tail events where accurate uncertainty quantification is most needed to establish trust in models. Local miscalibration occurs because training data often lack examples of low-frequency events. The goal of this paper is to describe a simple, yet flexible framework that, at deployment, produces interpretable diagnostics and a robust correction mechanism of predictive distributions when train examples are limited. With this goal in mind, we introduce a semiparametric version of the Local Amortized Diagnostic and Reshaping (LADaR) framework that posits a covariate-dependent parametric model for a diagnostic transport map regressed nonparametrically on inputs to describe how to correct tai
    
[^104]: 基于预测的条件推断

    Prediction-Powered Conditional Inference

    [https://arxiv.org/abs/2603.05575](https://arxiv.org/abs/2603.05575)

    该论文提出一种将RKHS局部化与机器学习预测校正相结合的预测驱动条件推断框架，在标注数据稀缺、未标注数据充足的场景下，对条件均值等条件泛函构造出方差更低且始终有效的估计量与置信区间。

    

    我们研究了预测驱动条件推断问题，其场景为：标注数据稀缺、未标注协变量充足，并且有一个黑箱机器学习预测器可用。目标是对在固定目标点处求值的条件泛函（例如条件均值）进行统计推断，且不对条件关系施加参数模型假设。我们的方法将局部化技术与基于预测的方差缩减相结合。首先，我们提出一种RKHS（再生核希尔伯特空间）局部化方法，从协变量中学习数据自适应的权重，并将目标点处的条件矩问题重新表述为加权后的无条件矩问题。其次，我们通过基于校正的分解将机器学习预测融入该局部化矩，从而得到预测驱动的估计量和置信区间：当预测器具有较强信息量时可以降低方差，同时无论预测器质量如何都能保持推断的有效性。

    arXiv:2603.05575v2 Announce Type: replace-cross  Abstract: We study prediction-powered conditional inference in the setting where labeled data are scarce, unlabeled covariates are abundant, and a black-box machine-learning predictor is available. The goal is to perform statistical inference on conditional functionals evaluated at a fixed target point, such as conditional means, without imposing a parametric model for the conditional relationship. Our approach combines localization with prediction-based variance reduction. First, we introduce an RKHS localization method that learns a data-adaptive weight from covariates and reformulates the target conditional moment at the target point as a weighted unconditional moment. Second, we incorporate machine-learning predictions through a correction-based decomposition of this localized moment, yielding a prediction-powered estimator and confidence interval that reduce variance when the predictor is informative while preserving validity regard
    
[^105]: 具有遗憾界保证的并行贝叶斯优化随机克里金Believer方法

    Randomized Kriging Believer for Parallel Bayesian Optimization with Regret Bounds

    [https://arxiv.org/abs/2603.01470](https://arxiv.org/abs/2603.01470)

    本文提出了一种基于经典克里金信徒启发式的随机化并行贝叶斯优化方法，在保留原始KB低计算复杂度、实现简单、通用性强且支持异步并行等优点的同时，还提供了贝叶斯期望遗憾的理论保证。

    

    我们考虑评估代价高昂的黑箱函数优化问题，在此问题中可以并行地获取带噪声的函数值。针对该问题，并行贝叶斯优化（PBO）是一种很有前景的方法，其目标是通过选择多样化的输入集合进行并行评估，从而以更少的函数评估次数完成优化。然而，现有的PBO方法要么实际性能不佳，要么缺乏理论保证。在本研究中，我们基于著名的克里金信徒启发式方法提出了一种名为随机化克里金信徒的PBO方法，该方法继承了原始KB的优点：计算复杂度低、实现简单、可通用于各种贝叶斯优化方法，并且适用于异步并行化。此外，我们证明了我们的随机化KB方法可以达到贝叶斯期望遗憾保证。我们通过实验（包括基于真实数据的仿真实验）展示了所提方法的有效性。

    arXiv:2603.01470v4 Announce Type: replace  Abstract: We consider the optimization problem of an expensive-to-evaluate black-box function, in which we can obtain noisy function values in parallel. For this problem, parallel Bayesian optimization (PBO) is a promising approach, which aims to optimize with fewer function evaluations by selecting a diverse input set for parallel evaluation. However, existing PBO methods suffer from poor practical performance or lack theoretical guarantees. In this study, we propose a PBO method, called randomized kriging believer (KB), based on a well-known KB heuristic and inheriting the advantages of the original KB: low computational complexity, a simple implementation, versatility across various BO methods, and applicability to asynchronous parallelization. Furthermore, we show that our randomized KB achieves Bayesian expected regret guarantees. We demonstrate the effectiveness of the proposed method through experiments, including those on real-data emu
    
[^106]: 基于半对偶形式与自适应梯度方法的快速大规模非平衡最优传输

    Fast and Large-Scale Unbalanced Optimal Transport via its Semi-Dual and Adaptive Gradient Methods

    [https://arxiv.org/abs/2602.10697](https://arxiv.org/abs/2602.10697)

    该论文证明熵正则非平衡最优传输的半对偶形式的局部条件数仅为O(1/ε)而非最坏情况下的n/ε，消除了对问题规模的病态依赖，从而使其非常适合自适应梯度方法并实现了快速的大规模UOT求解。

    

    非平衡最优传输作为标准最优传输的一种鲁棒松弛形式，在处理离群点和质量变化方面尤为有效。然而，针对UOT的可扩展算法，特别是基于梯度下降的算法，在很大程度上仍未被充分探索。在本工作中，我们通过分析熵正则化UOT的半对偶形式，并证明其适用于自适应梯度方法，从而填补了这一空白。虽然半对偶形式是大规模平衡最优传输的标准工具，但根据标准分析，其在非平衡情形下的几何结构呈现出病态。具体而言，使用χ²散度对边际惩罚进行的最坏情况界分析表明，条件数随n/ε缩放，这意味着可扩展性较差。与之相反，我们证明其局部条件数实际上以O(1/ε)缩放，有效消除了对n的病态依赖。利用这一特性……（摘要截断）

    arXiv:2602.10697v2 Announce Type: replace-cross  Abstract: Unbalanced Optimal Transport (UOT) has emerged as a robust relaxation of standard Optimal Transport, particularly effective for handling outliers and mass variations. However, scalable algorithms for UOT, specifically those based on Gradient Descent (SGD), remain largely underexplored. In this work, we address this gap by analyzing the semi-dual formulation of Entropic UOT and demonstrating its suitability for adaptive gradient methods. While the semi-dual is a standard tool for large-scale balanced OT, its geometry in the unbalanced setting appears ill-conditioned under standard analysis. Specifically, worst-case bounds on the marginal penalties using $\chi^2$ divergence suggest a condition number scaling with $n/\varepsilon$, implying poor scalability. In contrast, we show that the local condition number actually scales as $\mathcal{O}(1/\varepsilon)$, effectively removing the ill-conditioned dependence on $n$. Exploiting thi
    
[^107]: 基于神经网络的扩散过程漂移函数插件式分类

    Plug-In Classification of Drift Functions in Diffusion Processes Using Neural Networks

    [https://arxiv.org/abs/2602.02791](https://arxiv.org/abs/2602.02791)

    该论文提出一种用神经网络估计扩散过程中各类别漂移函数的插件式多类分类器，并建立了超额误分类风险的收敛速率，证明利用扩散结构能获得优于直接基于轨迹分类的保证。

    

    我们研究扩散过程的监督式多类分类问题，其中每个类别由一个不同的漂移函数刻画，且轨迹在离散时间点上被观测。我们首先推导了多维贝叶斯规则，然后通过使用神经网络估计各类别特有的漂移函数来构建插件式分类器。在标准的正则性假设下，我们建立了超额误分类风险的收敛速率，并明确给出了漂移估计、时间离散化以及维度对风险的贡献。我们的分析还凸显了利用扩散结构的好处：漂移函数是从所有观测到的增量中学习的，在所考虑的设定下，这比直接基于轨迹的神经分类器能提供更精确的保证。数值实验支持了理论结果：所提出的方法在一维情形下比 Denis 等人（2024）取得了更好的分类性能，并在更高维度中依然保持有效（摘要原文在此处截断）。

    arXiv:2602.02791v3 Announce Type: replace-cross  Abstract: We study supervised multiclass classification for diffusion processes, where each class is characterized by a distinct drift function and trajectories are observed at discrete times. Wefirst derive a multidimensional Bayes rule and then construct a plug-in classifier by estimating the class-specific drifts with neural networks. Under standard regularity assumptions, we establish convergence rates for the excess misclassification risk, making explicit the contributions of drift estimation, time discretization, and dimension. Our analysis also highlights the benefit of exploiting the diffusion structure: the drift is learned from all observed increments, leading to sharper guarantees than direct trajectory-based neural classifiers in the considered setting. Numerical experiments support the theory: the proposed method achieves better classification performance than Denis et al. (2024) in dimension one, remains effective in higher
    
[^108]: Autotune：面向Lasso的快速、准确且自动化的调优参数选择方法

    Autotune: fast, accurate, and automatic tuning parameter selection for Lasso

    [https://arxiv.org/abs/2512.11139](https://arxiv.org/abs/2512.11139)

    该论文提出autotune方法，通过在回归系数与噪声标准差之间交替优化带惩罚的高斯对数似然，实现Lasso调优参数的全自动选择，在低信噪比情形下比现有方法更快且具有更优的泛化性能和模型选择效果。

    

    最小绝对收缩与选择算子（Lasso）是一种流行的高维回归方法，目前已被广泛用于估计诸如向量自回归（VAR）等高维时间序列模型。尽管已有大量可选方法，如何高效且准确地选择其调优参数仍然是一个挑战。我们提出了 $\mathsf{autotune}$，这是一种让Lasso自动完成调优的策略，它通过在回归系数和噪声标准差之间交替优化带惩罚的高斯对数似然来实现。通过在回归模型和VAR模型上开展的大量模拟实验，我们表明在低信噪比环境下，$\mathsf{autotune}$ 比现有方法更快，并具有更好的泛化能力和模型选择性能。在此过程中，$\mathsf{autotune}$ 还提供了一种可用于高维统计推断的新的噪声标准差估计量，以及一种新的可视化……

    arXiv:2512.11139v3 Announce Type: replace-cross  Abstract: Least absolute shrinkage and selection operator (Lasso), a popular method for high-dimensional regression, is now used widely for estimating high-dimensional time series models such as the vector autoregression (VAR). Selecting its tuning parameter efficiently and accurately remains a challenge, despite the abundance of available methods for doing so. We propose $\mathsf{autotune}$, a strategy for Lasso to automatically tune itself by optimizing a penalized Gaussian log-likelihood alternately over regression coefficients and noise standard deviation. Using extensive simulation experiments on regression and VAR models, we show that $\mathsf{autotune}$ is faster, and provides better generalization and model selection than established alternatives in low signal-to-noise regimes. In the process, $\mathsf{autotune}$ provides a new estimator of noise standard deviation that can be used for high-dimensional inference, and a new visual
    
[^109]: 匹配相关VAR时间序列

    Matching correlated VAR time series

    [https://arxiv.org/abs/2511.18553](https://arxiv.org/abs/2511.18553)

    本文提出匹配相关VAR时间序列的概率框架，通过最大似然估计将其转化为置换上的二次优化问题，将经典的独立点云匹配问题推广到了时间序列领域。

    

    我们研究匹配相关VAR时间序列数据库的问题，其中观察到一个多元时间序列及其经过扰动和置换后的版本，目标是恢复两者之间未知的匹配关系。为了对该问题建模，我们引入了一个概率框架，其中两个时间序列 $(x_t)_{t\in[T]},(x^\#_t)_{t\in[T]}$ 被联合生成，使得 $x^\#_t=x_{\pi^*(t)}+\sigma \tilde{x}_{\pi^*(t)}$，其中 $(x_t)_{t\in[T]},(\tilde{x}_t)_{t\in[T]}$ 是具有高斯增量的独立同分布一阶向量自回归（VAR）时间序列，$\pi^*$ 为隐藏的置换。目标是从 $(x_t)_{t\in[T]},(x^\#_t)_{t\in[T]}$ 的观测中恢复 $\pi^*$。这将经典的独立点云匹配问题推广到了时间序列设定。我们推导了最大似然估计量（MLE），该估计量可归结为置换上的二次优化问题，并给出理论分析。

    arXiv:2511.18553v3 Announce Type: replace-cross  Abstract: We study the problem of matching correlated VAR time series databases, where a multivariate time series is observed along with a perturbed and permuted version, and the goal is to recover the unknown matching between them. To model this, we introduce a probabilistic framework in which two time series $(x_t)_{t\in[T]},(x^\#_t)_{t\in[T]}$ are jointly generated, such that $x^\#_t=x_{\pi^*(t)}+\sigma \tilde{x}_{\pi^*(t)}$, where $(x_t)_{t\in[T]},(\tilde{x}_t)_{t\in[T]}$ are independent and identically distributed vector autoregressive (VAR) time series of order $1$ with Gaussian increments, for a hidden $\pi^*$. The objective is to recover $\pi^*$, from the observation of $(x_t)_{t\in[T]},(x^\#_t)_{t\in[T]}$. This generalizes the classical problem of matching independent point clouds to the time series setting.   We derive the maximum likelihood estimator (MLE), leading to a quadratic optimization over permutations, and theoretical
    
[^110]: 廉价前向计算场景下基于控制变量的梯度预测

    Gradient Prediction with Control Variates in the Cheap-Forward Regime

    [https://arxiv.org/abs/2511.05187](https://arxiv.org/abs/2511.05187)

    该论文提出用降精度、推理风格的程序预测梯度，并通过控制变量将大量预测与少量精确梯度结合，使近似误差转化为方差而非偏差，从而在集群推理资源足够廉价时降低语言模型训练的成本。

    

    我们研究能否利用原本闲置的推理资源来降低训练中稀缺GPU的成本。我们的分析采用一种模拟计算账本，其中集群工作按稀缺GPU单次前向计算的一部分计费；所有实验均在常规GPU上运行。我们的算法通过一个降低精度、推理风格的反向模式程序来预测梯度，并通过控制变量将大量预测梯度与少量精确梯度相结合，使近似误差表现为方差而非偏差。在一个1.24亿参数的语言模型以及选定的短训练窗口上，当集群工作足够便宜时，该方法相对于所测试的基线能够降低模拟账本成本。跨越1000万至7.74亿参数规模的实验既显示了方法的有效迁移，也显示了失败案例。我们并未测试仅推理专用硬件、端到端的分布式延迟，或完整的按批次大小扫描的优化器基线。

    arXiv:2511.05187v2 Announce Type: replace  Abstract: We study whether otherwise-idle inference resources could reduce the scarce-GPU cost of training. Our analysis uses a simulated compute ledger in which fleet work is billed at a fraction of a scarce-GPU forward; all experiments run on a regular GPU. Our algorithm predicts gradients with a reduced-precision, inference-style reverse-mode program and combines many predictions with a few exact gradients through a control variate, so approximation error becomes variance rather than bias. On a 124M-parameter language model and selected short training windows, the method can lower simulated ledger cost relative to the tested baselines when fleet work is sufficiently cheap. Experiments spanning 10M-774M parameters show both transfers and failures. We do not test inference-only hardware, end-to-end distributed latency, or a full optimizer-by-batch-size baseline sweep.
    
[^111]: 自适应序贯估计的费舍尔信息跟踪

    Fisher-Information Tracking for Adaptive Sequential Estimation

    [https://arxiv.org/abs/2510.07862](https://arxiv.org/abs/2510.07862)

    本文刻画了自适应序贯估计在固定预算与固定置信度两种设定下的基本性能极限，证明两者均由预言机实验的费舍尔信息决定，并表明经典的费舍尔信息跟踪插件策略在固定预算下能达到最优误差指数。

    

    我们研究通过序贯选择的实验对未知连续参数进行自适应估计的问题，其中实验产生随机的二元或序数响应。我们关注间隙依赖模型，即响应分布取决于未知参数与所选查询之间的差值。我们考虑两个运营目标：在固定采样预算下最小化估计误差概率，以及在固定置信度要求下最小化期望测量次数。我们刻画了这两个目标的基本性能极限，并证明在局部小误差情形下，这些极限由一个预言机实验的费舍尔信息所决定。尽管估计与查询选择之间存在内生反馈，使用当前估计来跟踪该实验的经典插件策略仍能达到最优的固定预算误差指数。对于固定置信度情形，我们开发了一种（摘要在此处被截断）。

    arXiv:2510.07862v2 Announce Type: replace-cross  Abstract: We study adaptive estimation of an unknown continuous parameter through sequentially selected experiments with stochastic binary or ordinal responses. We focus on gap-dependent models, in which the response distribution depends on the difference between the unknown parameter and the selected query. We consider two operational objectives: minimizing the probability of estimation error under a fixed sampling budget and minimizing the expected number of measurements subject to a fixed-confidence requirement. We characterize the fundamental performance limits for both objectives and show that, in the local small-error regime, they are governed by the Fisher information of an oracle experiment. The classical plug-in policy that tracks this experiment using the current estimate achieves the optimal fixed-budget error exponent, despite the endogenous feedback between estimation and query selection. For fixed confidence, we develop a m
    
[^112]: 基于表示定理地标与Nyström近似的可解释自监督学习

    Interpretable Self-Supervised Learning via Representer Landmarks and Nystr\"om Approximation

    [https://arxiv.org/abs/2509.24467](https://arxiv.org/abs/2509.24467)

    该论文提出了KREPES统一框架，通过将神经切线核近似与核表示定理相结合，用“表示定理地标”解析解释SimCLR、BYOL、VICReg等自监督学习方法学到的潜在空间，并引入新指标量化表示透明度，从而在无监督下直接审计潜在空间并揭示算法偏差。

    

    自监督学习（SSL）从海量无标注数据中学习表示，然而所得模型通常以黑箱方式运行，因而需要领域特定的解释。我们提出了KREPES，这是一个统一框架，用于解析性地解释包括SimCLR、BYOL和VICReg在内的SSL目标所学习到的表示。通过将神经网络的经验神经正切核（NTK）近似与核函数的表示定理相桥接，我们直接通过“表示定理地标”来表达学习到的潜在空间，这些地标即具有影响力的无标注训练样本的表示。我们引入了新的度量指标——“样本特定影响分数”、“概念条件影响分数”和“特征对齐差距”——来量化所学表示的透明度。KREPES能够在无需监督的情况下直接审计潜在空间，例如，揭示了Adult-1M数据集中的算法偏差，其中SSL使用d……（原文摘要在此处截断）

    arXiv:2509.24467v5 Announce Type: replace  Abstract: Self-supervised learning (SSL) learns representations from massive unlabeled data, yet the resulting models typically operate as black boxes, necessitating domain-specific explanations. We introduce KREPES, a unified framework to analytically interpret the learned representations of SSL objectives, including SimCLR, BYOL, and VICReg. By bridging empirical neural tangent kernel approximations of neural networks with the Representer Theorem for kernels, we express the learned latent space directly via "Representer Landmarks", which are the representations of influential unlabeled training examples. We introduce novel metrics, "Sample-Specific Influence Score", "Concept-Conditioned Influence Score" and "Feature Alignment Gap", to quantify the transparency of the learned representations. KREPES enables direct audit of the latent space without supervision, for example, revealing an algorithmic bias in the Adult-1M dataset where SSL uses d
    
[^113]: 连续时间与连续空间下强化学习的确定性策略梯度

    Deterministic Policy Gradient for Reinforcement Learning with Continuous Time and Space

    [https://arxiv.org/abs/2509.23711](https://arxiv.org/abs/2509.23711)

    该论文为连续时间强化学习提出确定性策略梯度方法，推导出以优势速率函数期望梯度表达的策略梯度公式，并通过鞅刻画构建了可计算的梯度估计器，从而避免了随机策略方法所需的高频采样和高方差问题。

    

    近年来，连续时间强化学习（RL）理论发展迅速。尽管强化学习的最终目标通常是学习确定性的控制策略，但现有的大多数连续时间强化学习方法都依赖于随机策略。这类方法往往需要在极高频率下采样动作，并且涉及对连续动作空间进行计算代价高昂的期望计算，导致梯度估计方差大、收敛速度慢。本文为连续时间强化学习引入并发展了确定性策略梯度（DPG）方法。我们推导出一种以优势速率函数期望梯度形式表达的连续时间策略梯度公式，并建立了价值函数和优势速率的鞅刻画。这些理论结果为连续时间强化学习中的确定性策略梯度提供了可计算的估计器。在此基础上……（摘要原文此处被截断）

    arXiv:2509.23711v3 Announce Type: replace-cross  Abstract: The theory of continuous-time reinforcement learning (RL) has progressed rapidly in recent years. While the ultimate objective of RL is typically to learn deterministic control policies, most existing continuous-time RL methods rely on stochastic policies. Such approaches often require sampling actions at very high frequencies, and involve computationally expensive expectations over continuous action spaces, resulting in high-variance gradient estimates and slow convergence.   In this paper, we introduce and develop deterministic policy gradient (DPG) methods for continuous-time RL. We derive a continuous-time policy gradient formula expressed as the expected gradient of an advantage rate function and establish a martingale characterization for both the value function and the advantage rate. These theoretical results provide tractable estimators for deterministic policy gradients in continuous-time RL. Building on this foundati
    
[^114]: 基于回归视角的维度无关调查数据可信性检验与修复

    Dimension Agnostic Credibility Testing and Repair of Survey Data through the Lens of Regression

    [https://arxiv.org/abs/2508.20616](https://arxiv.org/abs/2508.20616)

    该论文提出了一种基于任务的调查数据可信性评估方法，通过引入模型特定的距离度量并设计面向回归模型的验证算法，实现了样本复杂度与数据维度无关的可信性检验。

    

    评估样本调查是否可信地代表总体，是确保下游研究有效性的一个关键问题。一般而言，该问题可归结为估计两个高维分布之间的距离，而这通常需要样本数量随维度呈指数级增长。然而，依据用于数据分析的模型，从数据中得出的结论在不同的底层分布下可能保持一致。在此背景下，我们提出了一种基于任务的方法来评估抽样调查的可信性。具体而言，我们引入了一种模型特定的距离度量来量化这种可信性概念。我们还设计了一种算法，用于在回归模型的背景下验证调查数据的可信性。值得注意的是，该算法的样本复杂度与数据的维度无关。这种高效性源于该算法关注于……（摘要原文在此处截断）

    arXiv:2508.20616v2 Announce Type: replace  Abstract: Assessing whether a sample survey credibly represents the population is a critical question for ensuring the validity of downstream research. Generally, this problem reduces to estimating the distance between two high-dimensional distributions, which typically requires a number of samples that grows exponentially with the dimension. However, depending on the model used for data analysis, the conclusions drawn from the data may remain consistent across different underlying distributions. In this context, we propose a task-based approach to assess the credibility of sampled surveys. Specifically, we introduce a model-specific distance metric to quantify this notion of credibility. We also design an algorithm to verify the credibility of survey data in the context of regression models. Notably, the sample complexity of our algorithm is independent of the data's dimension. This efficiency stems from the fact that the algorithm focuses on
    
[^115]: 数据的量子几何

    Quantum Geometry of Data

    [https://arxiv.org/abs/2507.21135](https://arxiv.org/abs/2507.21135)

    本文首次完整建立了量子认知机器学习（QCML）的矩阵几何框架及其数学基础，将数据编码为希尔伯特空间中的量子几何，直接从数据导出内蕴维度、量子度规与贝里曲率等几何拓扑结构，并提出矩阵拉普拉斯算子作为避免维度灾难、保持几何性质的图嵌入替代方法。

    

    我们展示了量子认知机器学习如何将数据编码为量子几何。在QCML中，数据的特征由学习得到的厄米矩阵表示，数据点被映射为希尔伯特空间中的态。量子几何描述为数据集赋予了丰富的几何与拓扑结构——包括内蕴维度、量子度规和贝里曲率——这些均直接从数据中导出。QCML能够捕捉数据的全局性质，同时避免了局部方法固有的维度灾难。本工作首次完整阐述了QCML作为一个矩阵几何框架，建立了其数学基础，并演示了如何将量子几何中的算符级工具直接应用于数据。我们引入了矩阵拉普拉斯算子及其特征映射，作为保持几何性质的图嵌入替代方案，并展示了如何将切尔类等拓扑不变量应用于数据。

    arXiv:2507.21135v2 Announce Type: replace  Abstract: We demonstrate how Quantum Cognition Machine Learning (QCML) encodes data as quantum geometry. In QCML, features of the data are represented by learned Hermitian matrices, and data points are mapped to states in Hilbert space. The quantum geometry description endows the dataset with rich geometric and topological structure---including intrinsic dimension, quantum metric, and Berry curvature---derived directly from the data. QCML captures global properties of data, while avoiding the curse of dimensionality inherent in local methods. The present work provides the first full exposition of QCML as a framework for \emph{matrix geometry}, establishing its mathematical foundation and demonstrating how operator-level tools from quantum geometry can be directly applied to data. We introduce the matrix Laplacian and its eigenmaps as a geometry-preserving alternative to graph-based embeddings, and we show how topological invariants such as Che
    
[^116]: 面向高维各向异性混合的协方差投影谱聚类：实用算法与最优速率

    Covariance Projected Spectral Clustering for High-Dimensional Anisotropic Mixtures: Practical Algorithm and Optimal Rates

    [https://arxiv.org/abs/2502.02580](https://arxiv.org/abs/2502.02580)

    提出了协方差投影谱聚类（COPO）算法，通过谱嵌入结合协方差感知的伪似然重分配步骤，在高维各向异性混合聚类中实现计算高效并达到最优统计速率。

    

    各向异性的簇内噪声在现实世界数据中普遍存在。我们研究了高维各向异性混合聚类问题的高效计算方法与基本统计极限。我们提出了协方差投影谱聚类（COPO）算法，该方法首先通过删除对角线后的Gram矩阵的特征分解对数据进行嵌入，然后在此嵌入空间中通过一个协方差感知的步骤来提升聚类效果，该步骤通过比较簇特定的高斯伪似然来重新分配每个嵌入后的观测点。通过对弱信号情形下子空间估计的一种新颖的逐行分析（该分析本身具有独立的研究价值），我们在具有灵活协方差的高斯噪声以及具有局部依赖性的一般噪声两种情形下，为COPO建立了性能保证。决定COPO误差的信噪比同时刻画了投影到分量均值张成的子空间上的噪声，以及噪声向量之间的相互作用。

    arXiv:2502.02580v4 Announce Type: replace-cross  Abstract: Anisotropic within-cluster noise is widespread in real-world data. We study both computationally efficient procedures and fundamental statistical limits for clustering in high-dimensional anisotropic mixtures. We propose Covariance Projected Spectral Clustering (COPO), which first embeds the data via eigen-decomposition of a diagonal-deleted Gram matrix and then sharpens clustering in this embedding by a covariance-aware step that reassigns each embedded observation by comparing cluster-specific Gaussian pseudo-likelihoods. Through a novel row-wise analysis of subspace estimation in weak-signal regimes, which is of independent interest, we establish performance guarantees for COPO under both Gaussian noise with flexible covariance and general noise with local dependence. The signal-to-noise ratio governing COPO's error accounts for both noise projected onto the span of the component means and interactions between noise vectors 
    
[^117]: 深度迁移学习：模型框架与误差分析

    Deep Transfer Learning: Model Framework and Error Analysis

    [https://arxiv.org/abs/2410.09383](https://arxiv.org/abs/2410.09383)

    本文提出了一种新的深度迁移学习框架，能够分离并利用多领域数据中的共享特征与领域特定特征，明确刻画上游特征对下游任务的贡献以增强可解释性，并给出了下游任务的误差收敛速率分析。

    

    现有的迁移学习方法通常假设上游表示对下游预测完全充分，从而忽略了需要额外领域特定结构的情况。本文提出了一个深度迁移学习框架，以适应多样化的下游场景，包括领域特定特征不必要或必不可少的情形。我们的框架具有若干引人注目的特点。首先，它允许多领域数据中同时存在共享特征和领域特定特征，并将其分离和加以利用，从而实现信息的有效迁移与利用。其次，该框架明确捕捉对下游任务有贡献的上游特征，建立上游领域与下游任务之间的清晰关系，从而增强了可解释性。对于Lipschitz函数，我们的分析给出了下游收敛速率 $\mathcal{O}(m^{-1/[2(d+...))}$……

    arXiv:2410.09383v4 Announce Type: replace  Abstract: Existing transfer learning approaches typically assume that upstream representations are fully sufficient for downstream prediction, thereby overlooking cases where additional domain-specific structure is required. This paper introduces a framework for deep transfer learning to adapt to diverse downstream scenarios, including settings where domain-specific features are either unnecessary or essential. Our framework offers several intriguing features. First, it allows the existence of both shared and domain-specific features across multi-domain data and separates and leverages them, enabling effective transfer and utilization of information. Second, the framework explicitly captures upstream features that contribute to downstream tasks, establishing clear relationships between upstream domains and downstream tasks, thereby enhancing interpretability. For Lipschitz functions, our analysis gives downstream rates $\mathcal{O}(m^{-1/[2(d+
    
[^118]: 基于专家知识迈向完整的因果解释

    Towards Complete Causal Explanation with Expert Knowledge

    [https://arxiv.org/abs/2407.07338](https://arxiv.org/abs/2407.07338)

    该论文提出了利用专家方向知识限制极大祖先图马尔可夫等价类的方法，通过证明等价类性质（包括Ali等人2009年的猜想）、提出新的可靠图形方向规则、并给出相应算法，实现了以受限本质祖先图唯一表示包含专家知识的因果结构。

    

    我们研究将极大祖先图（MAG）的马尔可夫等价类限制为仅包含某些特定边标记（我们称之为专家知识或方向知识）的MAG的问题。这种对马尔可夫等价类的限制可以由一个受限本质祖先图唯一表示。我们的贡献有多个方面。首先，我们证明了整个马尔可夫等价类的若干性质，其中包括Ali等人（2009）提出的一个猜想。其次，我们提出了几种新的可靠的图形方向规则，用于向本质祖先图中添加方向知识。我们还证明了Zhang（2008b）的某些方向规则在利用方向知识限制马尔可夫等价类时是不必要的。第三，我们提供了一种纳入这些方向知识的算法，并证明在某些设置下，该算法的输出是一个受限本质祖先图。

    arXiv:2407.07338v5 Announce Type: replace-cross  Abstract: We study the problem of restricting a Markov equivalence class of maximal ancestral graphs (MAGs) to only those MAGs that contain certain edge marks, which we refer to as expert or orientation knowledge. Such a restriction of the Markov equivalence class can be uniquely represented by a restricted essential ancestral graph. Our contributions are several-fold. First, we prove certain properties for the entire Markov equivalence class including a conjecture from Ali et al. (2009). Second, we present several new sound graphical orientation rules for adding orientation knowledge to an essential ancestral graph. We also show that some orientation rules of Zhang (2008b) are not needed for restricting the Markov equivalence class with orientation knowledge. Third, we provide an algorithm for including this orientation knowledge and show that in certain settings the output of our algorithm is a restricted essential ancestral graph. Fin
    
[^119]: 从线性到可线性化优化：一个新颖框架及其在平稳与非平稳DR-次模优化中的应用

    From Linear to Linearizable Optimization: A Novel Framework with Applications to Stationary and Non-stationary DR-submodular Optimization

    [https://arxiv.org/abs/2405.00065](https://arxiv.org/abs/2405.00065)

    本文提出上可线性化/可二次化函数的新框架及通用元算法，将线性/二次最大化算法统一转换为凹优化和DR-次模优化算法，并在多种反馈设置下获得了动态和自适应遗憾保证，改进了现有最优结果。

    

    本文提出了上可线性化/可二次化函数的概念，这是一类在包括单调与非单调情形在内的多种设置下扩展了凹性与DR-次模性的函数。文章设计了一种通用的元算法，能够将线性/二次最大化算法转换为优化上可线性化/可二次化函数的算法，从而为解决凹优化和DR-次模优化问题提供了统一的方法。论文进一步将这些结果扩展到多种反馈设置，实现了半强盗/一阶反馈与强盗/零阶反馈之间的转换，以及一阶/零阶反馈与半强盗/强盗反馈之间的相互转换。借助该框架，以现有凸优化算法作为基础算法推导出了新的算法，在多种情形下改进了最先进的结果，并为DR-次模最大化问题获得了动态遗憾和自适应遗憾保证。

    arXiv:2405.00065v4 Announce Type: replace-cross  Abstract: This paper introduces the notion of upper-linearizable/quadratizable functions, a class that extends concavity and DR-submodularity in various settings, including monotone and non-monotone cases. A general meta-algorithm is devised to convert algorithms for linear/quadratic maximization into ones that optimize upper-linearizable/quadratizable functions, offering a unified approach to tackling concave and DR-submodular optimization problems. The paper extends these results to multiple feedback settings, facilitating conversions between semi-bandit/first-order feedback and bandit/zeroth-order feedback, as well as between first/zeroth-order feedback and semi-bandit/bandit feedback. Leveraging this framework, new algorithms are derived using existing results as base algorithms for convex optimization, improving upon state-of-the-art results in various cases. Dynamic and adaptive regret guarantees are obtained for DR-submodular maxi
    
[^120]: 驯服核特征选择中的非凸性——拉普拉斯核的优良性质

    Taming Nonconvexity in Kernel Feature Selection -- Favorable Properties of the Laplace Kernel

    [https://arxiv.org/abs/2106.09387](https://arxiv.org/abs/2106.09387)

    本文通过研究核特征选择优化问题的完整景观，证明使用拉普拉斯核（及其他ℓ1核）的特征选择目标函数具有高斯核等ℓ2核所不具备的统计保证，从而解决了非凸优化只能收敛到局部极小值所带来的理论错配问题。

    

    基于核方法的特征选择是非参数统计学中的重要工具。尽管基于核方法的特征选择有许多实际应用，但支持该方法的统计理论却非常有限。一个核心挑战在于，用于定义基于核方法特征选择的优化问题，其目标函数是非凸的。现有文献仅研究了全局最优解的统计性质，这存在错配问题——因为现有的用于非凸优化的基于梯度的算法只能保证收敛到局部极小值。通过研究核方法相关的完整优化景观，我们证明使用拉普拉斯核（及其他ℓ1核）的特征选择目标函数具有其他核所不具备的统计保证，其中包括无处不在的高斯核（或其他ℓ2核）所不具备的性质。基于对梯度的精确刻画……

    arXiv:2106.09387v4 Announce Type: replace-cross  Abstract: Kernel-based feature selection is an important tool in nonparametric statistics. Despite many practical applications of kernel-based feature selection, there is little statistical theory available to support the method. A core challenge is the objective function of the optimization problems used to define kernel-based feature selection are nonconvex. The literature has only studied the statistical properties of the \emph{global optima}, which is a mismatch, given that the gradient-based algorithms available for nonconvex optimization are only able to guarantee convergence to local minima. Studying the full landscape associated with kernel-based methods, we show that feature selection objectives using the Laplace kernel (and other $\ell_1$ kernels) come with statistical guarantees that other kernels, including the ubiquitous Gaussian kernel (or other $\ell_2$ kernels) do not possess. Based on a sharp characterization of the grad
    

