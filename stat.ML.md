# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Bound-Optimized Randomized Kaczmarz for Least-Squares Problems](https://arxiv.org/abs/2612.13652) | 该论文提出了一种界优化的松弛随机Kaczmarz方法，通过在每步选择使期望平方误差上界最小化的学习率，实现对不相容最小二乘问题在期望意义下的收敛，误差先近指数衰减后转为 O(1/k) 速率。 |
| [^2] | [The $G$--Equivariant Gromov--Wasserstein distance](https://arxiv.org/abs/2612.13644) | 本文通过将对角群作用下不变的耦合约束引入 Gromov-Wasserstein 问题，提出了具有群作用的度量测度空间上的 $G$-等变 Gromov-Wasserstein 距离，建立了其可达性与模 $G$-同构的度量性，给出了对称性敏感的下界和有限优化形式，并通过平面曲线实验加以验证。 |
| [^3] | [Giants in Motion: Dynamic Percolation and Broadcasting in Interacting Mobile Geometric Graphs](https://arxiv.org/abs/2612.13635) | 该论文研究了相互作用移动几何图中的信息传播，证明了在热力学极限下静态连续渗流阈值划分了广播的两个时间尺度，为噪声 Transformer 注意力机制和低地球轨道网络稳定性提供了理论基础。 |
| [^4] | [Engineering Markov Blankets for Clinical Triage: Triadic Active Inference Analysis of Interactive Scheduling Artifacts](https://arxiv.org/abs/2612.13629) | 该论文提出一个基于主动推理的非对称三角交互模型（设计者—工件—用户），通过交锁马尔可夫毯以及同步指数、变分自由能和期望自由能等指标，对急诊分诊中的交互式调度界面工件进行形式化的审计与评估。 |
| [^5] | [Label noise improves implicit regularization in linear networks for matrix sensing](https://arxiv.org/abs/2612.13581) | 本文证明标签噪声能增强两层线性网络在矩阵感知中的隐式正则化，使得带有标签噪声的SGD能够精确恢复低秩目标矩阵，而全批量梯度下降则无法做到。 |
| [^6] | [Finite-particle bias correction for entropy-regularised mean-field optimisation](https://arxiv.org/abs/2612.13331) | 本文显式刻画了熵正则化平均场优化中有限粒子近似的首阶系统性偏差，并据此构造出两种可实现的偏差修正方法，可证明地消除首阶偏差，从而更精确地逼近平均场极小值点。 |
| [^7] | [Exclusive Lasso: A network diffusion perspective](https://arxiv.org/abs/2612.13151) | 该论文从网络扩散视角为独占Lasso提出了一种新的图扩散公式，通过热核扩散将图拉普拉斯几何结构融入凸惩罚项，在欧氏范数正则化与独占Lasso之间实现插值，并为结构化预测器提供了估计与预测的理论保证。 |
| [^8] | [Noise Features as a Regularization Mechanism in Random Forests: A Population Analysis of Tree Complexity and MDI](https://arxiv.org/abs/2612.13104) | 本文从理论上证明了向随机森林中添加噪声特征可通过降低树复杂度而起到隐式正则化作用，并分析了这种噪声特征对变量重要性度量MDI的影响。 |
| [^9] | [Impact of the shape parameter on the maximum likelihood estimator of the covariance matrix for the $t$- distributions](https://arxiv.org/abs/2612.13076) | 针对形状参数未知的矩阵变量t分布协方差矩阵MLE问题，提出代入策略，用Fisher信息度量距离显式刻画形状参数误设导致的渐近估计误差并给出上界，同时设计了三种估计形状参数的高效方法。 |
| [^10] | [Training-free Schr\{"o}dinger bridge data generation: A convergence analysis](https://arxiv.org/abs/2612.13033) | 本文证明了一种无需训练的薛定谔–弗尔默采样器的收敛性，通过高斯混合正则化与基于Girsanov的相对熵论证，在温和条件下获得量化统计误差、正则化误差与时间离散化误差的显式Wasserstein误差界。 |
| [^11] | [The Radiant Dissent of Gradient Descent Methods](https://arxiv.org/abs/2612.12891) | 该论文提出了一种针对凸光滑目标的加速优化方法，在每次迭代仅使用一次梯度的条件下，能够自适应地匹配 $k$ 个候选几何结构中最优的加速收敛率（仅相差对数因子），并借助一种只需损失与提示之差有界的比较者自适应在线线性优化算法实现这一目标。 |
| [^12] | [Time reversal of Volterra generative diffusion models](https://arxiv.org/abs/2612.12799) | 本文提出了由高斯沃尔泰拉噪声过程驱动的生成式扩散模型的精确封闭形式时间反转理论，证明其可由带时间变换和记忆积分的标准扩散模型完全描述，并以封闭形式给出条件版本，实现了沃尔泰拉路径的高效后验采样。 |
| [^13] | [Finite-Sample Concentration of the Minimizers of Nonconvex Empirical Risks](https://arxiv.org/abs/2612.12755) | 该论文为非凸、非光滑损失函数的经验风险极小化子建立了到真实极小化子集合的距离和超额风险的有限样本界，证明在真实风险二次增长及适当正则化条件下，这些量以由参数维度和极小化子集合几何结构决定的快速速率收敛。 |
| [^14] | [Stein Transport for Generative Data Augmentation](https://arxiv.org/abs/2612.12733) | 该论文提出一种基于Stein算子与概率传输的非参数生成建模方法，借助Ornstein-Uhlenbeck概率路径将传输场学习转化为可求解的条件回归问题，并在再生核希尔伯特空间中获得闭式核岭回归解，无需评估目标密度或其梯度即可从少量样本生成额外数据。 |
| [^15] | [Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models](https://arxiv.org/abs/2612.12407) | 该研究将确证理论中的贝叶斯相关性度量引入大语言模型评估，通过对六个系列共 27 个指令微调模型的实验，证明相关性得分 R(Y,X) 在区分健全论证与不健全论证方面优于条件概率 P(Y|X)，并量化了两种度量之间的重叠与吸收关系。 |
| [^16] | [Adaptive Sampling Gradient Tracking Algorithms for Decentralized Stochastic Optimization](https://arxiv.org/abs/2612.12396) | 该论文提出面向去中心化随机优化的自适应采样梯度跟踪算法，通过灵活平衡计算与通信开销，克服了现有随机梯度跟踪方法仅能收敛到解的邻域或收敛速率较慢的局限。 |
| [^17] | [Calibrated uncertainty for AI agents on a re-implemented qubit system-identification benchmark: a conformal study](https://arxiv.org/abs/2612.12317) | 该论文通过自行重新实现的单量子比特系统辨识基准QLB-mini发现，AI智能体的不确定性区间实际覆盖率远低于其声称的90%（分布内仅0.569），而标准共形校准虽能恢复平均覆盖率，却掩盖了不同实验卡片族之间以及分布偏移下的严重覆盖差距。 |
| [^18] | [Transfer Learning for Singular Subspace Estimation: Minimax Optimality and Principal-Angle Penalization](https://arxiv.org/abs/2612.12296) | 该论文为基于主角度惩罚的迁移SVD（PT-SVD）方法建立了理论基础，通过非渐近误差界刻画了信号强度、源-目标差异与异质噪声的影响，确定了最优惩罚水平的量级以及迁移学习可证明优于仅用目标数据估计的条件，并达到极小极大最优性。 |
| [^19] | [CoDyClust: Constrained Dynamic Clustering for Microblog Streams](https://arxiv.org/abs/2612.12291) | 提出了约束动态流聚类方法 CoDyClust，能够增量地对微博流进行主题聚类，保证通过转发或回复关联的帖子不被分离，并以有限的时间和内存处理数据流。 |
| [^20] | [textGrain: Entropy-Calibrated Watermarking for Language Model Text](https://arxiv.org/abs/2612.12290) | 该论文提出textGrain——一种熵校准的无偏水印方法，通过熵正则化最优传输框架将水印检测信号与采样熵减直接关联，并利用可连续调节的熵减预算在检测能力与生成多样性之间实现灵活平衡。 |
| [^21] | [Hypercomplex Operational Latent Spaces](https://arxiv.org/abs/2612.12214) | 该论文提出HOpLaS框架，将学习到的运算空间映射与参数化超复数算子相结合，能够从单步示例中学习可重复应用、可组合且可复用的序列变换，并通过可调的超复数域阶数$n$灵活控制模型。 |
| [^22] | [Transformers Can Learn Multiclass Classification In-Context: Isotropy Governs Generalization](https://arxiv.org/abs/2612.12209) | 本文提出谱数据生成框架，证明类中心向量的各向同性（由稳定秩量化）决定上下文学习的泛化性能，并从理论上证明线性 Transformer 能以接近最优的每标签样本复杂度完成多分类上下文学习，同时揭示标签不平衡下多数类查询更易分类、少数类查询更易出错的现象。 |
| [^23] | [Pointwise Resilient Learning](https://arxiv.org/abs/2612.12196) | 该论文提出逐点弹性学习（PWR）框架，通过将单样本损失阈值作为约束并引入自适应松弛变量，在最小化期望损失的同时保障每个样本的损失上限，从而在标签噪声和输入损坏下显著提升模型的鲁棒性和尾部性能。 |
| [^24] | [Robustness from the Prior: Regression in Context from Contaminated Tables](https://arxiv.org/abs/2612.12150) | 该论文揭示了表格基础模型在数据受污染时存在无法靠增加上下文消除的固有误差，并提出将错误纳入训练先验、按后验概率加权干净与污染上下文的方法，从而实现对污染表格更鲁棒的上下文回归。 |
| [^25] | [Certifiably Optimal D-Optimal Design via Submodular Branch-and-Bound](https://arxiv.org/abs/2612.12148) | 提出了一种基于次模性的精确分支定界框架，利用边际增益的加性代理上界，为多种广义约束（背包、分层配额等）下的D-最优实验设计问题提供可认证的最优解，并能量化贪心启发式算法的最优性差距。 |
| [^26] | [Manifold-Based Alignment and Integration of Multi-Batch High-Dimensional Noisy Data: A Diffusion Perspective](https://arxiv.org/abs/2612.12142) | 提出了一种基于扩散的流形对齐算法MAMBA，通过仅构建跨批次亲和度、批次大小加权和自适应带宽选择，实现多批次高维噪声数据的对齐与整合。 |
| [^27] | [ClipVR-MGDA: Optimal Stochastic Algorithm for Generalized-Smooth Multi-Objective Optimization](https://arxiv.org/abs/2612.12134) | 本文提出ClipVR-MGDA算法，通过将矩阵值SPIDER估计器与MGDA更新相结合实现多梯度方差缩减，首次在广义平滑目标函数下达到非凸多目标优化的最优样本复杂度。 |
| [^28] | [Statistical Certification for Active Binary Classification](https://arxiv.org/abs/2612.12124) | 该论文提出“统计认证”的概念，证明两阶段主动学习在逻辑分类中可基于全样本MLE恢复渐近有效的置信区间与检验，并在独立同分布候选池下通过在线L-最优获取策略实现渐近正态性。 |
| [^29] | [Turning Predictors into Generators via Constructed Feedback](https://arxiv.org/abs/2612.12101) | 该论文提出一种通过将生成候选标记为0、演示样本标记为1来构建人工来源判别任务的黑盒归约方法，从而将预测器转化为生成器，并具有可证明的遗憾界，能有效抑制虚假高置信度模式。 |
| [^30] | [Adverse Selection and Fill Timing in Limit Orders: A Dynamic Competing-Risks Framework](https://arxiv.org/abs/2612.12087) | 该论文提出一个动态竞争风险生存框架，联合建模限价订单的成交时机与逆向选择毒性并随订单簿更新实时重新评估，同时比较了GRU、Transformer、GRU-Transformer和Mamba四种序列编码器，发现没有编码器能在两个目标上同时领先，而线性时间的Mamba在运营上最具优势。 |
| [^31] | [Why and When Does Random Reshuffling Beat SGD?](https://arxiv.org/abs/2612.12053) | 本文通过比较期望更新算子的范数，揭示了样本间成对相互作用所引发的收缩性质是随机重排（RR）优于SGD的根本原因，并证明在步长不超过 $1/\sqrt{n}$ 量级时RR的收敛速度始终不慢于SGD。 |
| [^32] | [Library Design and Support Recovery in Sparse Symbolic Regression](https://arxiv.org/abs/2612.11976) | 该论文通过合成实验研究了符号回归中函数库设计对公式表示与系数识别的影响，发现预测残差小并不保证系数正确恢复，并分析了采样区间与多项式次数对近似效果的影响。 |
| [^33] | [Programming Model Behavior with Metagradient-Optimized Data](https://arxiv.org/abs/2612.11947) | 本文提出一类基于元梯度的约束合成数据生成（CSDG）方法，能够通过看似无意义的训练数据以超过90%的成功率向模型灌输特定目标行为，远超现有方法。 |
| [^34] | [Certified Bounds for KL-Constrained Robust Optimal Transport via $\epsilon$-Contamination Sets](https://arxiv.org/abs/2612.11935) | 该论文通过 ε-污染集方法为 KL 约束的鲁棒最优传输提供认证界，利用样本量、噪声率上界和干净类别概率下界来校准 KL 球半径，同时实现了边缘偏差的显式控制与可高效求解的计算。 |
| [^35] | [Neural Switch Optimization in Power Grids](https://arxiv.org/abs/2612.11860) | 该论文提出CANOS-Switch——一种图神经网络模型，用于预测电网最优开关配置以实现拓扑优化缓解输电阻塞，克服了完整MINLP问题计算不可行以及交流潮流线性近似可能产生不可行解的缺陷。 |
| [^36] | [Copying Up to Coincidence: Sharp Prices of Novelty and Privacy in Generative Sampling](https://arxiv.org/abs/2612.11857) | 该论文首次精确量化了生成式采样器为满足“新颖性”（禁止复制训练样本）与“差分隐私”约束所必须付出的最坏情况统计偏差代价（以全变差距离衡量），并给出尖锐阈值：当样本量超过 $M^{1-1/\lceil 1/(1-\nu)\rceil}$ 时，新颖性约束在一阶意义上几乎没有任何代价。 |
| [^37] | [Learning Stochastic Treatment Effects under Incremental Propensity Score Intervention](https://arxiv.org/abs/2612.11848) | 本文形式化了增量倾向得分干预下的两个新估计量——随机平均处理效应（SATE）和随机条件平均处理效应（SCATE），并推导了基于有效影响函数的估计方法，为通过改变处理概率而非统一分配处理来评估因果效应提供了理论框架。 |
| [^38] | [The Statistical Complexity of Selective State-Space Models](https://arxiv.org/abs/2612.11727) | 该论文首次为Mamba类选择性状态空间模型建立了统计学习理论刻画，证明了深度 $M$ 循环的奇异值间隙上界为 $1/(2M-1)!$ 以及分数布朗签名能量的阶乘衰减，由此给出依赖分布的极小极大风险界，并表明选择性机制能突破非选择性线性循环在固定状态规模下的正超额风险下限。 |
| [^39] | [Information-Exploration Duality Under Identification: Sharp Regret Constants, Probe-Variance Caps, and the Alignment Price of Confounding](https://arxiv.org/abs/2612.11287) | 该论文揭示了混杂环境下因果效应辨识中“信息获取即控制误差”的对偶关系，推导出 √T 局部极小极大遗憾的紧致常数并证明单次固定幅度探测后坚定执行即可达到最优，同时给出每轮探测方差上限下逐时间跨度精确贝叶斯最优的探测策略，其核心论证经 Rocq 机器验证。 |
| [^40] | [Unknown-scale sharp mean estimation under finite covariance](https://arxiv.org/abs/2612.09049) | 该论文提出了在协方差有限且尺度未知情形下的均值估计器，在仅假设二阶矩有限的条件下达到了尖锐的高斯主导常数，其置信半径为 σ√(2L/N) 加上低阶余项。 |
| [^41] | [A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion](https://arxiv.org/abs/2611.39256) | 本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。 |
| [^42] | [When Does Training on Synthetic Data Provably Work?](https://arxiv.org/abs/2610.28036) | 该论文从理论上刻画了合成数据训练何时可证明有效：在密度比受控时给出有限样本超额误差界，但若真实分布在合成分布支撑之外且假设类足够有表达能力，则仅凭合成风险无法保证真实世界的误差。 |
| [^43] | [Supervising the Chain Ladder](https://arxiv.org/abs/2609.16552) | 本文将链梯法准备金进展模式的选择建模为监督学习问题，通过在严格凸的目标函数上添加可解释的惩罚项与超参数（如数据衰减、权重幂、基准参考与平滑约束），把精算师的专业判断形式化，并可通过单一线性系统求解。 |
| [^44] | [Twisted Schr\"odinger Bridge Matching](https://arxiv.org/abs/2607.16987) | 本文提出扭曲薛定谔桥匹配方法，将扩散薛定谔桥匹配（DSBM）从零势参考过程推广到由时变可微势诱导的扭曲布朗运动参考过程，从而解决了广义薛定谔桥问题。 |
| [^45] | [Optimization Dynamics Imprint Semantic Specificity in Contrastive Embedding Norms](https://arxiv.org/abs/2606.30625) | 本文通过优化动力学理论框架解析性地解释了对比嵌入模型中嵌入范数与语义特异性相关的现象，并证明这些范数可作为无需重新训练的“免费”校准信号来提升检索性能。 |
| [^46] | [Exact Posterior Score Estimation for Solving Linear Inverse Problems](https://arxiv.org/abs/2606.17048) | 该论文首次在线性高斯逆问题和一般高斯插值框架下以闭式形式导出精确后验分数，证明后验采样可等价转化为一个偏移枢轴处的去噪问题，并提出EPS训练目标，其最优解即为精确的后验去噪器。 |
| [^47] | [Neural Networks Provably Learn Spectral Representations for Group Composition](https://arxiv.org/abs/2606.02993) | 该论文证明两层神经网络在群复合任务中的训练动力学等价于表示论能量泛函上的黎曼梯度上升，神经元几乎必然收敛到不可约表示且跨层傅里叶系数实现最小秩旋转对齐，从而为特征学习提供了表示论解释并揭示了矩阵值群表示的新颖低秩压缩现象。 |
| [^48] | [The two clocks and the innovation window: When and how generative models learn rules](https://arxiv.org/abs/2605.10019) | 该论文揭示生成模型训练中存在两个时间尺度——“规则有效时钟”与“记忆化时钟”，并定义了两者的“创新窗口”：模型只有在该窗口内才能学到真正的规则而非记忆训练数据，且这两个时钟分别受规则复杂度、模型容量和数据规模的不同规律支配。 |
| [^49] | [Unbounded Density Ratio Estimation and Its Application to Covariate Shift Adaptation](https://arxiv.org/abs/2603.29725) | 提出了一种利用源和目标分布无标签数据的三步估计框架（相对密度比估计—截断—逆变换）来估计无界密度比，并将其作为重要性权重实现稳健的协变量偏移回归适应。 |
| [^50] | [Model Selection and Parameter Estimation for Multidimensional Gaussian Mixture Models with a Common Covariance Matrix](https://arxiv.org/abs/2603.19657) | 该论文针对已知共同协方差矩阵的多维高斯混合模型，提出基于傅里叶协方差矩阵的谱方法进行模型阶数选择与分量均值估计，证明了区分 $k$ 分量与 $(k-1)$ 分量混合模型需要 $\Omega(\Delta^{-(4k-4)})$ 个样本的极小化极大下界，并给出了样本量为 $\Delta^{-(8k-8)}$ 阶的谱阈值oracle估计器、实用的奇异值比率估计器以及基于MUSIC型投影目标的分数初始化梯度下降均值估计方法。 |
| [^51] | [f-GRPO and Beyond: Divergence-Based Reinforcement Learning Algorithms for General LLM Alignment](https://arxiv.org/abs/2602.05946) | 该论文将基于散度的对齐损失设计框架从偏好监督扩展到通用大语言模型对齐（包括可验证奖励的强化学习），提出了 f-GRPO 和 f-HAL 两类算法，证明其能估计奖励对齐与未对齐分布之间的 f-散度并保证对齐后的期望奖励提升。 |
| [^52] | [High-dimensional learning dynamics of multi-pass Stochastic Gradient Descent in multi-index models](https://arxiv.org/abs/2601.21093) | 本文在样本量与维度成比例的高维区间内，首次对非凸多指标模型上的多遍随机梯度下降动力学建立了渐近精确的刻画，证明其收敛于一种新颖的动力学平均场连续时间极限，且适用于任意次线性批量大小及相应的临界学习率缩放。 |
| [^53] | [ML Compass: Navigating Capability, Cost, and Compliance Trade-offs in AI Model Deployment](https://arxiv.org/abs/2512.23487) | 提出ML Compass约束优化框架，量化了基准能力排名与实际部署价值之间的“能力-部署鸿沟”（医疗场景中基准最优模型每万次查询少产生1,459条符合医生评估标准的回复），并在成本、预算与合规约束下将模型能力映射到特定情境的部署价值。 |
| [^54] | [A Nonparametric Statistics Approach to Feature Selection in Deep Neural Networks with Theoretical Guarantees](https://arxiv.org/abs/2512.13565) | 本文提出一种基于非参数统计的特征选择方法，将深度神经网络重构为多指标模型并通过二阶Stein公式进行一步谱分解，从而在理论保证下实现特征选择一致性，并将神经网络所需的样本复杂度降至对数级别。 |
| [^55] | [Data-driven Learning of Interaction Laws in Multispecies Particle Systems with Gaussian Processes: Convergence Theory and Applications](https://arxiv.org/abs/2511.02053) | 该论文提出了一个从轨迹数据中学习多物种相互作用粒子系统相互作用核的高斯过程非参数贝叶斯框架，并在算子理论框架下建立了可辨识性、定量的频率派误差界以及后验均值的收敛保证。 |
| [^56] | [Observation-level Evaluation of Generative Models via the Relative Density Ratio](https://arxiv.org/abs/2510.25507) | 该论文提出了一种基于相对密度比率的观测级生成模型评估方法，类似于回归模型中的残差诊断，能够替代传统汇总性指标，针对应用的具体特征提供更深入的下游诊断。 |
| [^57] | [Reinforce-Ada: An Adaptive Sampling Framework under Non-linear RL Objectives](https://arxiv.org/abs/2510.04996) | 该论文发现大语言模型强化学习中的信号坍塌源于均匀采样不足的统计问题而非模型固有限制，并提出自适应采样框架Reinforce-Ada，基于一族非线性RL目标按提示通过率动态分配采样预算，从而恢复有效梯度信号并持续提升数学推理性能。 |
| [^58] | [Weak Physics Informed Neural Networks for Geometry Compatible Hyperbolic Conservation Laws on Manifolds](https://arxiv.org/abs/2505.19036) | 本文提出了一种弱物理信息神经网络（wPINN）框架，通过建立局部$L_1$-稳定性估计和收敛性分析，首次为流形上低正则性双曲守恒律的熵解提供了严格的近似保证。 |
| [^59] | [Semiparametric inference for impulse response functions using double/debiased machine learning](https://arxiv.org/abs/2411.10009) | 该论文将双重/去偏机器学习理论从独立同分布情形扩展到时间序列情形，提出了一个基于非参数关系的脉冲响应函数估计量，该估计量一致且以参数速率渐近正态，实现了时间序列动态因果效应的半参数推断。 |
| [^60] | [DeepLINK-T: deep learning inference for time series data using knockoffs and LSTM with applications to metagenomic data](https://arxiv.org/abs/2404.04317) | DeepLINK-T将LSTM深度学习模型与敲伪变量选择方法相结合，为存在序列相关和非线性关系的高维纵向数据提供了具有FDR控制保证的变量选择推断框架，并应用于宏基因组数据。 |
| [^61] | [Suboptimal Performance of the Bayes Optimal Algorithm in Frequentist Best Arm Identification](https://arxiv.org/abs/2202.05193) | 本文证明了在固定预算最佳臂识别问题中，最小化贝叶斯简单遗憾的贝叶斯最优算法在某些参数设置下无法实现简单遗憾的指数级下降，这与贝叶斯和频率派方法渐近等价的传统观点形成对比。 |
| [^62] | [One Objective to Rule Them All: A Maximization Objective Fusing Estimation and Planning for Exploration.](http://arxiv.org/abs/2305.18258) | 提出一种在线强化学习方法Maximize to Explore (MEX)，只需优化一个无约束的目标函数，自动平衡探索和利用，实现次线性遗憾。 |

# 详细

[^1]: 面向最小二乘问题的界优化随机Kaczmarz方法

    Bound-Optimized Randomized Kaczmarz for Least-Squares Problems

    [https://arxiv.org/abs/2612.13652](https://arxiv.org/abs/2612.13652)

    该论文提出了一种界优化的松弛随机Kaczmarz方法，通过在每步选择使期望平方误差上界最小化的学习率，实现对不相容最小二乘问题在期望意义下的收敛，误差先近指数衰减后转为 O(1/k) 速率。

    

    我们研究了一种针对不相容最小二乘问题的松弛随机Kaczmarz（RK）方法，其学习率在每一步都被选择以最小化期望平方误差的上界。所得方法在期望意义下收敛到最小二乘解：其误差界先像标准RK方法一样近乎指数衰减，随后过渡到 $\mathcal{O}(1/k)$ 的收敛速率。数值实验验证了这些结果。

    arXiv:2612.13652v1 Announce Type: cross  Abstract: We study a relaxed Randomized Kaczmarz (RK) method for inconsistent least-squares problems whose learning rate is chosen at each step to minimize an upper bound on the expected squared error. The resulting method converges in expectation to the least-squares solution: its error bound decays nearly exponentially, as for standard RK, before transitioning to an $\mathcal{O}(1/k)$ rate. Numerical experiments illustrate the results.
    
[^2]: $G$-等变 Gromov-Wasserstein 距离

    The $G$--Equivariant Gromov--Wasserstein distance

    [https://arxiv.org/abs/2612.13644](https://arxiv.org/abs/2612.13644)

    本文通过将对角群作用下不变的耦合约束引入 Gromov-Wasserstein 问题，提出了具有群作用的度量测度空间上的 $G$-等变 Gromov-Wasserstein 距离，建立了其可达性与模 $G$-同构的度量性，给出了对称性敏感的下界和有限优化形式，并通过平面曲线实验加以验证。

    

    对于 $p\in[1,\infty]$，我们在具有固定拓扑群 $G$ 的连续 $G$-作用以及 $G$-不变概率测度的度量测度空间上，通过将 Gromov-Wasserstein 问题限制在对角 $G$-作用下保持不变的耦合上，引入了 $G$-等变 Gromov-Wasserstein 距离。我们证明了该距离最优解的存在性及其在 $G$-同构意义下的度量性，研究了其几何与拓扑性质以及作用群变化下的行为，发展了对称性敏感的下界，并给出了有限维优化形式。在具有不同 $C_2$-作用的平面曲线上的实验说明了这些下界与有限优化形式的有效性。

    arXiv:2612.13644v1 Announce Type: cross  Abstract: For $p\in[1,\infty]$, we introduce the $G$--Equivariant Gromov--Wasserstein distance on metric measure spaces with a continuous $G$--action of a fixed topological group $G$ and a $G$--invariant probability measure, by restricting the Gromov--Wasserstein problem to couplings invariant under the diagonal $G$--action. We establish attainment and metricity up to $G$--isomorphism, study its geometric and topological properties and its behavior under changes of the acting group, develop lower bounds sensitive to symmetry, and give finite optimization formulations. Experiments on planar curves with different $C_2$--actions illustrate the lower bounds and finite optimization formulations.
    
[^3]: 运动中的巨人：相互作用移动几何图中的动态渗流与广播

    Giants in Motion: Dynamic Percolation and Broadcasting in Interacting Mobile Geometric Graphs

    [https://arxiv.org/abs/2612.13635](https://arxiv.org/abs/2612.13635)

    该论文研究了相互作用移动几何图中的信息传播，证明了在热力学极限下静态连续渗流阈值划分了广播的两个时间尺度，为噪声 Transformer 注意力机制和低地球轨道网络稳定性提供了理论基础。

    

    信息如何在一个由运动粒子组成的动态网络中传播？我们在体积为单位、无边界且维度 d≥2 的紧致 d 维黎曼流形上，通过研究由 N 个相互作用扩散过程构成的系统来回答这一问题。粒子从相互独立的均匀位置出发，在独立的布朗噪声和可能依赖于整个系统历史的有界漂移下演化。在每个时刻，若两个粒子之间的测地距离不超过 r_N，则它们之间连一条边，消息通过系统中的连通分量传播。该模型的类似版本曾以“移动几何图”的名称被研究。我们这一更一般的设定受到噪声 Transformer 中注意力机制以及低地球轨道卫星网络稳定性的启发。在热力学区域 N r_N^d → λ 下，我们证明静态连续渗流阈值划分了广播的两个时间尺度。在阈值之上……

    arXiv:2612.13635v1 Announce Type: cross  Abstract: How does information spread through a dynamic network of moving particles? We study this question for a system of $N$ interacting diffusions on a compact $d$-dimensional Riemannian manifold of unit volume without boundary, with $d\ge2$. The particles start from independent uniform locations and evolve with independent Brownian noise and bounded drifts that may depend on the history of the entire system. At each time, two particles are joined by an edge if their geodesic distance is at most $r_N$, and a message travels through connected components in the system. Versions of this model have been studied under the name mobile geometric graphs. Our general setting is motivated by attention mechanisms in noisy transformers and the stability of orbital networks in low Earth orbit.   In the thermodynamic regime $Nr_N^d\to\lambda$, we show that the static continuum percolation threshold separates two time scales for broadcast. Above the thresh
    
[^4]: 面向临床分诊的马尔可夫毯工程化：交互式调度工件的三角主动推理分析

    Engineering Markov Blankets for Clinical Triage: Triadic Active Inference Analysis of Interactive Scheduling Artifacts

    [https://arxiv.org/abs/2612.13629](https://arxiv.org/abs/2612.13629)

    该论文提出一个基于主动推理的非对称三角交互模型（设计者—工件—用户），通过交锁马尔可夫毯以及同步指数、变分自由能和期望自由能等指标，对急诊分诊中的交互式调度界面工件进行形式化的审计与评估。

    

    在急诊科分诊等安全关键领域中的交互式决策支持系统，通常是通过总体吞吐量指标来评估的。本文构建了一个通用的计算交互模型，将交互式调度工件作为非对称的三角主动推理系统来进行审计。我们在DAU框架下，通过相互交锁的马尔可夫毯，将设计者（策略架构师）、工件（分诊调度界面）和用户（四种并行的临床医生原型）耦合在一起。基于主动推理，我们的框架将界面校准形式化为感觉似然精度，并通过双向同步指数（SI）、变分自由能（VFE）以及分解为认知性成分与实用性成分的期望自由能（EFE）来量化系统间的相互可预测性。我们在包含N = 29个交互式急诊调度工件的匿名语料库上实例化并评估了该模型。

    arXiv:2612.13629v1 Announce Type: cross  Abstract: Interactive decision-support systems in safety-critical domains such as Emergency Department (ED) triage are usually evaluated through aggregate throughput metrics. In this paper, we formulate a general computational interaction model for auditing interactive scheduling artifacts as an asymmetric triadic Active Inference system. We couple a Designer (policy architect), an Artifact (triage scheduling interface), and Users (four parallel clinician archetypes) under the DAU framework across interlocked Markov blankets. Grounded in active inference, our framework formalizes interface calibration as sensory likelihood precision and quantifies mutual predictability via the bidirectional Synchronization Index (SI), Variational Free Energy (VFE), and Expected Free Energy (EFE) decomposed into epistemic and pragmatic components. We instantiate and evaluate the model on an anonymized corpus of $N = 29$ interactive ED scheduling artifacts, contra
    
[^5]: 标签噪声改善线性网络在矩阵感知中的隐式正则化

    Label noise improves implicit regularization in linear networks for matrix sensing

    [https://arxiv.org/abs/2612.13581](https://arxiv.org/abs/2612.13581)

    本文证明标签噪声能增强两层线性网络在矩阵感知中的隐式正则化，使得带有标签噪声的SGD能够精确恢复低秩目标矩阵，而全批量梯度下降则无法做到。

    

    我们研究了随机性如何影响两层线性网络在矩阵感知任务中的隐式正则化。在相同数据和较大初始化的条件下，我们比较了全批量梯度下降与带有额外标签噪声的随机梯度下降（SGD）。对于一个低秩目标，我们证明确定性梯度下降无法恢复真实矩阵，而带有标签噪声的SGD却能以任意小的误差实现矩阵恢复。证明的关键在于两层线性网络的过参数化特性，此外我们还提供了实证结果，研究该效应如何随网络深度的变化而变化。

    arXiv:2612.13581v1 Announce Type: new  Abstract: We study how stochasticity affects implicit regularization in two-layer linear networks for matrix sensing. We compare full-batch gradient descent with stochastic gradient descent with additional label noise, using the same data and large initialization. For a low rank target, we prove that deterministic gradient descent does not recover the true matrix, while SGD with label noise achieves recovery to arbitrarily small error. The proof relies on the over-parameterization of two-layer linear networks, and we provide empirical results studying how the effect changes with depth.
    
[^6]: 熵正则化平均场优化的有限粒子偏差修正

    Finite-particle bias correction for entropy-regularised mean-field optimisation

    [https://arxiv.org/abs/2612.13331](https://arxiv.org/abs/2612.13331)

    本文显式刻画了熵正则化平均场优化中有限粒子近似的首阶系统性偏差，并据此构造出两种可实现的偏差修正方法，可证明地消除首阶偏差，从而更精确地逼近平均场极小值点。

    

    熵正则化的平均场优化问题广泛出现在计算统计学和机器学习中，包括面向预测的不确定性量化以及平均场神经网络的训练。遗憾的是，求解这类问题具有挑战性：极小值点通常只能通过不动点方程隐式刻画，而无法通过可逐点计算的非归一化密度来表示。为克服这一挑战，一种方法是构造极小值点的适当有限粒子近似。虽然这种方法在计算上很方便，但对于任何有限数量的粒子，它都会引入系统性偏差。在本文中，我们显式刻画了该偏差的首项，并利用所得的展开式构造了两种可实现的偏差修正方法。这两种方法均可证明消除首阶偏差，从而得到对平均场极小值点更精确的近似。

    arXiv:2612.13331v1 Announce Type: cross  Abstract: Entropy-regularised mean-field optimisation problems arise across computational statistics and machine learning, including in predictively oriented uncertainty quantification and the training of mean-field neural networks. Unfortunately, solving such problems is challenging: the minimiser is generally only characterised implicitly via a fixed-point equation, rather than through an unnormalised density that can be evaluated pointwise. To overcome this challenge, one approach is to construct a suitable finite-particle approximation to the minimiser. Whilst computationally convenient, this approach introduces a systematic bias for any finite number of particles. In this paper, we explicitly characterise the leading term in this bias, and use the resulting expansion to construct two implementable bias corrections. Both provably eliminate the leading-order bias, thus yielding more accurate approximations to the mean-field minimiser.
    
[^7]: 独占Lasso：网络扩散视角

    Exclusive Lasso: A network diffusion perspective

    [https://arxiv.org/abs/2612.13151](https://arxiv.org/abs/2612.13151)

    该论文从网络扩散视角为独占Lasso提出了一种新的图扩散公式，通过热核扩散将图拉普拉斯几何结构融入凸惩罚项，在欧氏范数正则化与独占Lasso之间实现插值，并为结构化预测器提供了估计与预测的理论保证。

    

    独占Lasso是一种促进稀疏性的方法，它促进的是组内坐标级别的稀疏性，而非活跃组数量的稀疏性。我们为结构化预测器开发了独占Lasso的图扩散公式，其中组作为加权预测器图的连通分量出现。通过扩散系数幅值并对所得的热核平均值进行适当归一化，我们构造了一个凸惩罚项，该惩罚项在欧几里得范数正则化与独占Lasso之间进行插值，并在长时间极限下恢复出独占Lasso。这一公式将图拉普拉斯矩阵的几何结构直接融入惩罚项中，使得每组内预测器之间的关系能够在有限扩散时间下影响正则化。对于一般的凸且可微的损失函数，我们通过将目标近似与局部化的……相结合，推导出了估计和预测保证。

    arXiv:2612.13151v1 Announce Type: cross  Abstract: The exclusive Lasso is a sparsity-inducing method that promotes coordinatewise sparsity within groups, rather than sparsity in the number of active groups. We develop a graph-diffusion formulation of the exclusive Lasso for structured predictors, in which the groups arise as the connected components of a weighted predictor graph. By diffusing coefficient magnitudes and suitably normalizing the resulting heat-kernel averages, we construct a convex penalty that interpolates between Euclidean-norm regularization and the exclusive Lasso, recovering the latter in the long-time limit. This formulation incorporates the geometry of the graph Laplacian directly into the penalty, allowing relationships among predictors within each group to influence regularization at finite diffusion times.   For general convex and differentiable loss functions, we derive estimation and prediction guarantees by combining objective approximation with a localized 
    
[^8]: 噪声特征作为随机森林中的正则化机制：树复杂度与MDI的总体层面分析

    Noise Features as a Regularization Mechanism in Random Forests: A Population Analysis of Tree Complexity and MDI

    [https://arxiv.org/abs/2612.13104](https://arxiv.org/abs/2612.13104)

    本文从理论上证明了向随机森林中添加噪声特征可通过降低树复杂度而起到隐式正则化作用，并分析了这种噪声特征对变量重要性度量MDI的影响。

    

    近期的实证研究表明，当随机森林在加入了独立噪声变量的特征集上进行训练时，其预测性能会有所提升。本文在假设数据分布服从线性回归模型的前提下，对Breiman随机森林的总体版本对这一看似矛盾的现象进行了理论分析。我们通过添加噪声特征时所产生的隐式正则化效应，并结合随机森林内部的初始特征子采样机制，解释了这种性能提升的原因。首先，我们证明了当向输入中添加噪声特征时，随机森林的树复杂度会下降，从而严格地确立了这一正则化现象。其次，我们研究了平均不纯度减少量（MDI），这是一种著名的基于树的变量重要性度量方法，它对应于随机森林所解释的方差。我们证明了在某些极端情况下，MDI的……

    arXiv:2612.13104v1 Announce Type: cross  Abstract: Recent works have empirically shown improved predictive performance when random forests are trained on feature sets augmented with independent noise variables. In this paper, we provide a theoretical analysis of this paradoxical phenomenon for the population version of Breiman's random forest, assuming that the data distribution follows a linear regression model. We explain the improved performance via the implicit regularization at work when adding noise features, in conjunction with the initial feature subsampling mechanism inside random forests. First, we prove that tree complexity decreases in random forests when input noise features are added to the input, thus establishing rigorously a regularization phenomenon. Second, we study the Mean Decrease in Impurity (MDI), a well-known tree-based variable importance measure, which corresponds to the variance explained by random forests. We prove that in some extreme cases, the MDI of the
    
[^9]: 形状参数对t分布协方差矩阵极大似然估计的影响

    Impact of the shape parameter on the maximum likelihood estimator of the covariance matrix for the $t$- distributions

    [https://arxiv.org/abs/2612.13076](https://arxiv.org/abs/2612.13076)

    针对形状参数未知的矩阵变量t分布协方差矩阵MLE问题，提出代入策略，用Fisher信息度量距离显式刻画形状参数误设导致的渐近估计误差并给出上界，同时设计了三种估计形状参数的高效方法。

    

    本文研究了定义在 $\mathbb{R}^{p\times n}$ 上的矩阵变量中心化 t 分布协方差矩阵的极大似然估计（MLE），该分布是一种椭圆模型，其形状参数控制尾部重尾的程度。本文的核心贡献在于处理形状参数未知的情形。我们没有对协方差矩阵和形状参数进行联合估计，而是提出了一种代入策略。为论证这一策略，我们研究了协方差矩阵 MLE 作为任意输入形状参数的函数时的行为。使用错误设定的形状参数所产生的渐近估计误差通过 Fisher 信息度量距离得到显式刻画，并推导出其上界。作为第二项贡献，我们设计了三种高效估计形状参数的方法，其中包括两种迭代算法，并为其提供了收敛性的理论保证。

    arXiv:2612.13076v1 Announce Type: cross  Abstract: This paper investigates the maximum likelihood estimation (MLE) of the covariance matrix for the matrix-variate centered $t$- distribution over $\mathbb{R}^{p\times n}$, an elliptical model with a shape parameter controlling the heaviness of its tails. The central contribution deals with the scenario where the shape parameter is unknown. Instead of performing joint estimation of the covariance matrix and the shape parameter, we propose a plug-in strategy. To justify this strategy, we study the behavior of the covariance MLE as a function of an arbitrary input shape parameter. The asymptotic estimation error incurred by using a misspecified shape parameter is explicitly characterized using the Fisher Information Metric distance, and an upper bound is derived. As a second contribution, we design three efficient methods to estimate the shape parameter, including two iterative algorithms, for which we provide theoretical guarantees of conv
    
[^10]: 无需训练的薛定谔桥数据生成：收敛性分析

    Training-free Schr\{"o}dinger bridge data generation: A convergence analysis

    [https://arxiv.org/abs/2612.13033](https://arxiv.org/abs/2612.13033)

    本文证明了一种无需训练的薛定谔–弗尔默采样器的收敛性，通过高斯混合正则化与基于Girsanov的相对熵论证，在温和条件下获得量化统计误差、正则化误差与时间离散化误差的显式Wasserstein误差界。

    

    我们证明了一种无需训练的薛定谔–弗尔默（Schrödinger–Föllmer）采样器的收敛性，该采样器仅利用一个固定数据集即可从未知目标分布中生成样本。该分析面临两大挑战：目标分布与高斯分布的密度之比可能不会远离零，且在整个欧拉格式中重复使用同一数据会在经验漂移与数值轨迹之间引入依赖性。我们通过高斯混合正则化和基于Girsanov的相对熵论证来克服这些困难。在利普希茨正则性和高斯尾部密度界的条件下，无需要求紧支撑或一致正的密度比，我们推导出了显式的Wasserstein误差界，用以量化统计误差、正则化误差和时间离散化误差。我们的结果为固定正则化下的总体动力学建立了一阶欧拉收敛性，并给出了逼近原始目标分布的收敛速率。

    arXiv:2612.13033v1 Announce Type: cross  Abstract: We prove convergence of a training-free Schr\"{o}dinger--F\"{o}llmer sampler that generates samples from an unknown target distribution using only a fixed dataset. The analysis faces two major challenges: the target-to-Gaussian density ratio may not be bounded away from zero, and reusing the same data throughout the Euler scheme introduces dependence between the empirical drift and the numerical trajectories. We address these difficulties through Gaussian-mixture regularization and Girsanov-based relative-entropy arguments. Under Lipschitz regularity and a Gaussian-tail density bound, without requiring compact support or a uniformly positive density ratio, we derive explicit Wasserstein error bounds that quantify the statistical, regularization, and time-discretization errors. Our results establish first-order Euler convergence for the population dynamics with fixed regularization and provide convergence rates to the original target di
    
[^11]: 梯度下降方法的“辐射分歧”

    The Radiant Dissent of Gradient Descent Methods

    [https://arxiv.org/abs/2612.12891](https://arxiv.org/abs/2612.12891)

    该论文提出了一种针对凸光滑目标的加速优化方法，在每次迭代仅使用一次梯度的条件下，能够自适应地匹配 $k$ 个候选几何结构中最优的加速收敛率（仅相差对数因子），并借助一种只需损失与提示之差有界的比较者自适应在线线性优化算法实现这一目标。

    

    优化算法通常需要针对目标函数所假设的几何正则性进行定制。然而，对某个问题而言最有利的几何结构可能是先验未知的。在这项工作中，我们为凸光滑目标函数设计了一种加速优化方法，它能够自适应地匹配 $k$ 个候选几何结构中最优的一个（仅相差对数因子），同时每次迭代只需计算一次梯度。我们首先为每种几何结构设计了一种比较者自适应的乐观在线线性优化算法（其本身具有独立的研究价值），该算法只要求损失函数与提示之间的差值有界，而以往的方法则要求两者都有界。随后，我们设计了一种加速优化算法，它将这 $k$ 种方法的预测与一个加速方案相结合，并在每种几何结构上都达到最快的加速收敛速度（仅有很小的额外开销），我们将这一现象称为“辐射分歧”（radiant dissent）。对于 $k……（原文摘要至此截断）

    arXiv:2612.12891v1 Announce Type: cross  Abstract: Optimization algorithms are often tailored to the geometric regularity assumed for the objective. However, the most favorable geometry for a problem may be unknown a priori. In this work, we design an accelerated optimization method for convex smooth objectives that adapts to the best of $k$ candidate geometries, up to logarithmic factors, while using only one gradient per iteration. We first design a comparator-adaptive optimistic online linear optimization algorithm for each geometry, of independent interest, that only requires the difference between the loss and a hint to be bounded, as opposed to previous methods requiring both to be bounded. Then, we design an accelerated optimization algorithm that takes $k$ such methods and combines their predictions, along with an accelerated scheme, and matches the fastest accelerated convergence in each geometry, up to a small overhead, a phenomenon that we call \emph{radiant dissent}. For $k
    
[^12]: 沃尔泰拉生成式扩散模型的时间反转

    Time reversal of Volterra generative diffusion models

    [https://arxiv.org/abs/2612.12799](https://arxiv.org/abs/2612.12799)

    本文提出了由高斯沃尔泰拉噪声过程驱动的生成式扩散模型的精确封闭形式时间反转理论，证明其可由带时间变换和记忆积分的标准扩散模型完全描述，并以封闭形式给出条件版本，实现了沃尔泰拉路径的高效后验采样。

    

    我们为生成式扩散模型发展了一种新的时间反转理论，该模型由高斯沃尔泰拉噪声过程驱动，包括任意赫斯特指数的分数布朗运动。与先前的工作相比，我们的时间反转是精确的且具有封闭形式。我们证明，任何连续时间的（无条件）沃尔泰拉扩散模型都可以由一个带有时间变换和记忆积分的标准扩散模型完全描述。此外，我们还以封闭形式给出了时间反转的条件版本，其意义基于Doob变换和Feynman-Kac路径势，从而实现了对沃尔泰拉路径的高效后验采样。

    arXiv:2612.12799v1 Announce Type: cross  Abstract: We develop a new time reversal theory for generative diffusion models driven by Gaussian Volterra noising processes, including fractional Brownian motion of arbitrary Hurst index. In contrast to prior work, our time reversal is exact and is in closed form. We show that any (unconditional) Volterra diffusion model in continuous time is completely described by a standard diffusion model with time transformation and memory integration. Moreover, we show the conditional versions of the time reversal also in closed form, in the sense of Doob's transform and Feynman--Kac path potentials, enabling efficient posterior sampling over Volterra path.
    
[^13]: 非凸经验风险极小化子的有限样本集中性

    Finite-Sample Concentration of the Minimizers of Nonconvex Empirical Risks

    [https://arxiv.org/abs/2612.12755](https://arxiv.org/abs/2612.12755)

    该论文为非凸、非光滑损失函数的经验风险极小化子建立了到真实极小化子集合的距离和超额风险的有限样本界，证明在真实风险二次增长及适当正则化条件下，这些量以由参数维度和极小化子集合几何结构决定的快速速率收敛。

    

    经验风险最小化是机器学习中用于选择参数化模型的基石。在实践中，经验风险作为真实风险的替代，尽管二者会导致不同的优化问题和极小化子集合。我们给出了从经验极小化子到真实极小化子集合的距离的有限样本界，以及它们的超额风险的有限样本界。这些界适用于可能非凸且非光滑、具有次高斯增量的损失函数，并允许极小化子集合无界，前提是真实风险在其极小化子附近呈二次增长。在固定正则化，或在合适速率下消失的多项式强制性正则化条件下，平方距离和超额风险以由参数维度和极小化子集合几何结构所决定的快速速率衰减。

    arXiv:2612.12755v1 Announce Type: cross  Abstract: Empirical risk minimization is a cornerstone of machine learning for selecting a parametrized model. In practice, the empirical risk acts as a surrogate for the true risk, although the two lead to different optimization problems and minimizer sets. We provide finite-sample bounds on the distance from the empirical minimizers to the set of true minimizers, and on their excess risk. These bounds hold for possibly nonconvex and nonsmooth losses with subgaussian increments and possibly unbounded minimizer sets, when the true risk grows quadratically around its minimizers. Under a fixed regularization, or a polynomially coercive one vanishing at a suitable rate, the squared distance and the excess risk decay at fast rates governed by the dimension of the parameter and the geometry of the minimizer set.
    
[^14]: 面向生成式数据增强的Stein传输

    Stein Transport for Generative Data Augmentation

    [https://arxiv.org/abs/2612.12733](https://arxiv.org/abs/2612.12733)

    该论文提出一种基于Stein算子与概率传输的非参数生成建模方法，借助Ornstein-Uhlenbeck概率路径将传输场学习转化为可求解的条件回归问题，并在再生核希尔伯特空间中获得闭式核岭回归解，无需评估目标密度或其梯度即可从少量样本生成额外数据。

    

    当数据获取或蒙特卡洛模拟代价高昂时，从有限的观测数据中生成额外样本十分重要。我们提出了一种基于Stein算子与概率传输的非参数生成建模方法，该方法仅从目标样本中学习。利用Ornstein-Uhlenbeck概率路径，我们推导出了一个易于求解的条件回归目标来学习传输场，而无需评估目标密度或其梯度。将传输场限制在再生核希尔伯特空间中，可以在每个时间步得到闭式核岭回归解，并提供确定性、随机性和逐坐标三种变体。我们建立了超额条件Stein风险的收敛速率，并证明在给定增广输入的条件下回归目标是无噪声的，从而识别出与去噪得分匹配在结构上的本质区别。在高斯混合分布和贝叶斯后验仿真上的实验表明了该方法的有效性。

    arXiv:2612.12733v1 Announce Type: cross  Abstract: Generating additional samples from limited observations is important when data acquisition or Monte Carlo simulation is costly. We propose a nonparametric approach to generative modeling based on Stein operators and probability transport that learns from target samples alone. Using an Ornstein-Uhlenbeck probability path, we derive a tractable conditional regression objective for learning the transport field, without evaluating the target density or its gradient. Restricting the field to a reproducing kernel Hilbert space yields closed-form kernel ridge regression solutions at each time step, with deterministic, stochastic, and coordinatewise variants. We establish convergence rates for the excess conditional Stein risk and show that the regression targets are noise-free given the augmented inputs, identifying a structural distinction from denoising score matching. Experiments on Gaussian mixtures and Bayesian posterior emulation show e
    
[^15]: 大规模论证强度评估：大语言模型中的贝叶斯相关性与条件概率之比较

    Argument Strength at Scale: Bayesian Relevance vs. Conditional Probability in Large Language Models

    [https://arxiv.org/abs/2612.12407](https://arxiv.org/abs/2612.12407)

    该研究将确证理论中的贝叶斯相关性度量引入大语言模型评估，通过对六个系列共 27 个指令微调模型的实验，证明相关性得分 R(Y,X) 在区分健全论证与不健全论证方面优于条件概率 P(Y|X)，并量化了两种度量之间的重叠与吸收关系。

    

    给定输入 X，大语言模型会输出后续内容 Y 跟随出现的概率 P(Y|X)。LLM 利用这些概率来生成文本，而用户可能将高概率解读为对输出正确性的信心。然而，即使 X 与 Y 的真实性无关，P(Y|X) 也可能很高。确证理论将概率和相关性视为论证强度的两个维度。我们为大语言模型适配了一种相关性度量方法，并提出两个问题：(1) 相关性得分 R(Y, X) 在区分健全论证与不健全论证方面，是否比概率 P(Y|X) 更有效？健全论证是指由完整句子且为真所构成的论证（例如，X = "The capital of France is"，Y = "Paris"）。(2) 在区分健全与不健全论证时，概率与相关性之间存在多少重叠与吸收关系？我们通过来自六个系列的 27 个指令微调大语言模型（参数规模从 1……）来回答这些问题。

    arXiv:2612.12407v1 Announce Type: cross  Abstract: Given an input $X$, a large language model (LLM) outputs the probability $P(Y \mid X)$ that an output $Y$ will follow. An LLM uses such probabilities to generate text, and a user may interpret a high probability as confidence that the output is correct. Yet $P(Y \mid X)$ can be high even when $X$ is not relevant to the truth of $Y$. Confirmation theory treats probability and relevance as two dimensions of argument strength. We adapt a relevance measure for LLMs and ask two questions: (1) Does the relevance score $R(Y, X)$ distinguish sound arguments from unsound ones better than probability $P(Y \mid X)$? Sound arguments are arguments with true completed sentences (e.g., $X$ = "The capital of France is" and $Y$ = "Paris"). (2) How much overlap and absorption is there between probability and relevance (in separating sound from unsound arguments)? We answer these questions using 27 instruction-tuned LLMs from six families, ranging from 1
    
[^16]: 面向去中心化随机优化的自适应采样梯度跟踪算法

    Adaptive Sampling Gradient Tracking Algorithms for Decentralized Stochastic Optimization

    [https://arxiv.org/abs/2612.12396](https://arxiv.org/abs/2612.12396)

    该论文提出面向去中心化随机优化的自适应采样梯度跟踪算法，通过灵活平衡计算与通信开销，克服了现有随机梯度跟踪方法仅能收敛到解的邻域或收敛速率较慢的局限。

    

    在网络上的去中心化随机优化中，每个节点只能访问一个局部随机目标函数，各节点通过局部计算和与邻居节点的信息交换（通信）来共同最小化全局目标。具体而言，我们考虑局部目标函数为随机函数期望的问题。梯度跟踪方法凭借其强大的理论保证和稳健的实际性能，已成为求解去中心化优化问题的一类流行算法。尽管此类算法的效率关键取决于计算成本与通信成本之间的平衡，但现有的随机梯度跟踪方法在管理这一权衡方面的灵活性通常有限，并且要么只能收敛到解的某个邻域，要么以比确定性对应算法更慢的速率收敛到解。在这项工作中，……

    arXiv:2612.12396v1 Announce Type: cross  Abstract: In decentralized stochastic optimization over networks, each node has access only to a local stochastic objective function, and the nodes collectively minimize the global objective through local computations and information exchange (communication) with their neighbors. Specifically, we consider problems in which the local objective functions are expectations of stochastic functions. Gradient tracking methods have emerged as a popular class of algorithms for solving decentralized optimization problems due to their strong theoretical guarantees and robust empirical performance. While their efficiency depends critically on balancing the costs of computation and communication, existing stochastic gradient tracking methods typically offer limited flexibility in managing this trade-off and either converge only to a neighborhood of the solution or converge to the solution at a slower rate than their deterministic counterparts. In this work, 
    
[^17]: 在重新实现的量子比特系统辨识基准上对AI智能体进行校准的不确定性研究：一项共形（Conformal）研究

    Calibrated uncertainty for AI agents on a re-implemented qubit system-identification benchmark: a conformal study

    [https://arxiv.org/abs/2612.12317](https://arxiv.org/abs/2612.12317)

    该论文通过自行重新实现的单量子比特系统辨识基准QLB-mini发现，AI智能体的不确定性区间实际覆盖率远低于其声称的90%（分布内仅0.569），而标准共形校准虽能恢复平均覆盖率，却掩盖了不同实验卡片族之间以及分布偏移下的严重覆盖差距。

    

    将模型拟合到模拟量子实验的智能体所给出的误差棒，其失效频率远高于其声称的水平，而标准的共形修正方法虽然恢复了平均覆盖率，却掩盖了组与组之间的巨大差距。我们在QLB-mini上展示了这一点，QLB-mini是一个仿照Quantum Lab Bench风格构建的单量子比特系统辨识任务。这是我们自己的重新实现，而非原始基准。智能体观察带噪声的计数数据，并在12个留出设置处预测结果概率，每个预测均配有90%置信区间。其自身的区间在分布内仅覆盖了0.569的真实值，而在更难的实验卡片族上覆盖率仅为0.163。Split conformal（分裂共形）校准将平均覆盖率提升至0.894，但在一个卡片族上覆盖率为1.000，在另一个卡片族上仅为0.756，且在我们设置的四个分布偏移中的两个下，覆盖率分别低至0.529和0.732。学习到的局部尺度方法和共形化分位数回归能给出更窄的区间，但在分布偏移下失去覆盖率。在我们测试的方法中，只有来自偏移条件下的标注数据（摘要在此处截断）……

    arXiv:2612.12317v1 Announce Type: new  Abstract: Agents that fit models to simulated quantum experiments give error bars that miss far more often than claimed, and the standard conformal fix restores the average while hiding large gaps between groups. We show this on QLB-mini, a single-qubit system-identification task in the style of Quantum Lab Bench. It is our own re-implementation, not the original benchmark. An agent sees noisy counts and predicts outcome probabilities, each with a 90% interval, at 12 held-out settings. Its own intervals cover 0.569 of the true values in-distribution and 0.163 on a harder card family. Split conformal calibration brings the average to 0.894, but coverage is 1.000 on one card family and 0.756 on another, and only 0.529 and 0.732 under two of our four shifts. Learned local scales and conformalized quantile regression give narrower intervals, then lose coverage under shift. Among the methods we tested, only labelled data from the shifted condition, use
    
[^18]: 奇异子空间估计的迁移学习：极小极大最优性与主角度惩罚

    Transfer Learning for Singular Subspace Estimation: Minimax Optimality and Principal-Angle Penalization

    [https://arxiv.org/abs/2612.12296](https://arxiv.org/abs/2612.12296)

    该论文为基于主角度惩罚的迁移SVD（PT-SVD）方法建立了理论基础，通过非渐近误差界刻画了信号强度、源-目标差异与异质噪声的影响，确定了最优惩罚水平的量级以及迁移学习可证明优于仅用目标数据估计的条件，并达到极小极大最优性。

    

    当目标数据有限或信号较弱时，迁移学习可以通过从相关数据源借鉴信息来改进统计估计。针对从含噪低秩矩阵中进行奇异子空间估计的问题，主角度惩罚方法利用目标Gram矩阵的主特征向量，再加上对估计的源子空间的加权投影来估计目标子空间。该策略的多种变体被广泛应用于迁移与多任务PCA、谱聚类和数据整合中，然而其统计性质仍知之甚少。我们为这一框架建立了理论基础，并将其称为基于惩罚的迁移SVD（PT-SVD）。我们建立了非渐近误差界，刻画了信号强度、源-目标差异、维度以及异质噪声的影响，确定了最优惩罚水平的量级，并刻画了迁移在何种条件下可证明地优于仅使用目标数据的方法。

    arXiv:2612.12296v1 Announce Type: cross  Abstract: Transfer learning can improve statistical estimation when target data are limited or signals are weak by borrowing information from related sources. For singular subspace estimation from noisy low-rank matrices, principal-angle penalization estimates the target subspace using the leading eigenvectors of the target Gram matrix plus a weighted projection onto the estimated source subspace. Variants of this strategy are widely used in transfer and multi-task PCA, spectral clustering, and data integration, yet its statistical properties remain poorly understood. We develop a theoretical foundation for this framework, which we call penalization-based transfer SVD (PT-SVD). We establish non-asymptotic error bounds that characterize the impact of signal strength, source--target discrepancy, dimensionality, and heterogeneous noise, identify the order of the optimal penalty level, and characterize when transfer provably improves upon target-onl
    
[^19]: CoDyClust：面向微博流的约束动态聚类

    CoDyClust: Constrained Dynamic Clustering for Microblog Streams

    [https://arxiv.org/abs/2612.12291](https://arxiv.org/abs/2612.12291)

    提出了约束动态流聚类方法 CoDyClust，能够增量地对微博流进行主题聚类，保证通过转发或回复关联的帖子不被分离，并以有限的时间和内存处理数据流。

    

    微博是丰富的信息来源，但其持续产生的大量数据难以有效利用。将相似的帖子动态划分到聚类中，可以通过总结内容来促进微博流的知识发现。我们提出了一种名为 CoDyClust 的流聚类方法，旨在增量地维护微博的主题划分，防止通过转发或回复等方式相互关联的帖子被分离开来。据我们所知，目前尚无任何现有的增量微博聚类算法能够提供这一能力。CoDyClust 通过让聚类产生、演化，并在检测到不活跃后最终归档，从而适应底层数据分布随时间的变化。通过将不活跃的聚类从内存中移除，CoDyClust 能够在有限的时间和内存内处理数据流。通过在真实微博数据集上进行的大量实验，我们确定了相关配置……

    arXiv:2612.12291v1 Announce Type: cross  Abstract: Microblogs are a rich source of information, but the large amount of data they continuously generate is challenging to exploit. Dynamically partitioning similar posts into clusters facilitates knowledge discovery from microblog streams by summarizing their content. We propose a stream clustering approach called CoDyClust, designed to incrementally maintain a topical partition of microposts that prevents posts linked, for example, through a repost or a reply, from being separated. To our knowledge, no existing incremental micropost clustering algorithm offers this capability. CoDyClust adapts to changes in the underlying data distribution over time by letting clusters emerge, evolve, and eventually be archived once detected as inactive. By removing inactive clusters from memory, CoDyClust is able to process the data stream using bounded time and memory. Through extensive experiments on real microblog datasets, we identified configuratio
    
[^20]: textGrain：面向语言模型文本的熵校准水印方法

    textGrain: Entropy-Calibrated Watermarking for Language Model Text

    [https://arxiv.org/abs/2612.12290](https://arxiv.org/abs/2612.12290)

    该论文提出textGrain——一种熵校准的无偏水印方法，通过熵正则化最优传输框架将水印检测信号与采样熵减直接关联，并利用可连续调节的熵减预算在检测能力与生成多样性之间实现灵活平衡。

    

    文本水印技术通过在生成过程中嵌入统计信号，实现对模型生成文本的检测。其核心挑战在于如何在保持生成质量与多样性的同时实现可靠的检测。我们提出textGrain，这是一种无偏水印方法，通过一个可连续调节的熵减预算来平衡检测能力与生成多样性。该方法通过将每个词元位置上允许的熵减量设定为原始下一词元采样熵的一个比例来实现熵校准。我们将水印形式化为熵正则化的最优传输问题，其中正则项即为采样熵的减少量，该减少量等于采样词元与密钥化伪随机性之间的互信息。这一形式化直接将用于检测的水印信号与采样随机性的降低联系起来。为降低计算成本，我们开发了一种基于……（原文在此截断）

    arXiv:2612.12290v1 Announce Type: new  Abstract: Text watermarking enables the detection of model-generated text by embedding a statistical signal during generation. A central challenge is to achieve reliable detection while preserving generation quality and diversity. We introduce textGrain, an unbiased watermarking method that balances detection power and generation diversity through a continuously adjustable budget for entropy reduction. The method is entropy-calibrated by specifying the allowable entropy reduction at each token position as a fraction of the original next-token sampling entropy. We formulate watermarking as entropy-regularized optimal transport where the regularizer is the reduction in sampling entropy, which equals the mutual information between the sampled token and keyed pseudorandomness. This formulation directly connects the watermark signal used for detection to the reduction in sampling randomness. To reduce computational cost, we develop a construction based
    
[^21]: 超复数运算潜在空间

    Hypercomplex Operational Latent Spaces

    [https://arxiv.org/abs/2612.12214](https://arxiv.org/abs/2612.12214)

    该论文提出HOpLaS框架，将学习到的运算空间映射与参数化超复数算子相结合，能够从单步示例中学习可重复应用、可组合且可复用的序列变换，并通过可调的超复数域阶数$n$灵活控制模型。

    

    当学习到的变换按顺序应用时，一个算子产生的嵌入会成为下一个算子的输入，从而使误差能够在步骤之间传播。为了从单步示例中学习此类序列的变换，我们提出了超复数运算潜在空间（HOpLaS）。HOpLaS建立在运算潜在空间的基础上，将一个学习到的映射到运算空间的映射与参数化超复数（PH）算子相结合，这些算子在该空间内对实值嵌入进行变换。HOpLaS在维度为 $n$ 的超复数域中学习乘法规则，其中阶数 $n$ 是一个模型超参数。在图像表示和知识图谱上的实验测试了算子的重复应用、通过组合查询训练期间保留的关系，以及将固定算子与新学习的输入映射进行复用。我们将使用PH算子的HOpLaS与使用基于四元数算子的对应方法、仿射相似度与正交……

    arXiv:2612.12214v1 Announce Type: cross  Abstract: When learned transformations are applied in sequence, the embedding produced by one operator becomes the input to the next, allowing errors to propagate across steps. To learn transformations for such sequences from single-step examples, we introduce Hypercomplex Operational Latent Spaces (HOpLaS). Building on Operational Latent Spaces, HOpLaS combines a learned map into an operational space with parameterized hypercomplex (PH) operators that transform real-valued embeddings within that space. HOpLaS learns the multiplication rule in a hypercomplex domain of dimension $n$, where the order $n$ is a model hyperparameter. Experiments on image representations and knowledge graphs test repeated application, composition to query relations withheld during training, and reuse of a fixed operator with a newly learned input map. We compare HOpLaS with PH operators with counterparts using quaternion-based operators, affine similarities with ortho
    
[^22]: Transformer 可以进行多分类的上下文学习：各向同性决定泛化能力

    Transformers Can Learn Multiclass Classification In-Context: Isotropy Governs Generalization

    [https://arxiv.org/abs/2612.12209](https://arxiv.org/abs/2612.12209)

    本文提出谱数据生成框架，证明类中心向量的各向同性（由稳定秩量化）决定上下文学习的泛化性能，并从理论上证明线性 Transformer 能以接近最优的每标签样本复杂度完成多分类上下文学习，同时揭示标签不平衡下多数类查询更易分类、少数类查询更易出错的现象。

    

    上下文学习在基于 Transformer 的大型语言模型中扮演着核心角色，但其理论理解仍然有限。在本工作中，我们在更贴近现实的设置下研究多分类上下文学习，包括各向异性的类中心与标签不平衡等问题，并为此引入了一个谱数据生成框架，该框架可以构造具有指定奇异谱的类中心矩阵。我们首先证明了以稳定秩衡量的类中心向量各向同性能够提升上下文学习的泛化性能。从元学习的视角出发，我们的定理表明，线性 Transformer 能够以接近最优的每标签样本复杂度学习多分类的上下文分类，将先前的理论保证从二分类情形推广到了多分类情形。在测试标签不平衡的场景中，我们的分析揭示：来自多数类的查询更容易被正确分类，而来自少数类的查询则更容易出错；此外……

    arXiv:2612.12209v1 Announce Type: new  Abstract: In-context learning plays a central role in transformer-based large language models, yet its theoretical understanding remains limited. In this work, we study multiclass in-context classification under more realistic settings, including anisotropic class centers and label imbalance, by introducing a spectral data generation framework that constructs class-center matrices with a prescribed singular spectrum. We first show that the isotropy of class-center vectors, as quantified by the stable rank, improves ICL generalization performance. From a meta-learning perspective, our theorem shows that linear transformers can learn multiclass in-context classification with near-optimal per-label sample complexity, extending prior guarantees beyond the binary setting. In the test label imbalance regime, our analysis reveals that queries from majority classes are easier to classify, while those from minority classes are more error-prone; moreover, r
    
[^23]: 逐点弹性学习

    Pointwise Resilient Learning

    [https://arxiv.org/abs/2612.12196](https://arxiv.org/abs/2612.12196)

    该论文提出逐点弹性学习（PWR）框架，通过将单样本损失阈值作为约束并引入自适应松弛变量，在最小化期望损失的同时保障每个样本的损失上限，从而在标签噪声和输入损坏下显著提升模型的鲁棒性和尾部性能。

    

    基于统计风险最小化（SRM）的标准学习方法优化的是整体期望性能，但对最坏情况或单样本损失提供的保护有限，尤其是在标签噪声或输入损坏的情况下。我们提出逐点弹性学习（PWR），这是一个在联合最小化期望损失的同时，将单样本损失阈值作为约束条件加以强制执行的框架。每个训练样本都被约束为产生的损失低于用户定义的上限。为了处理不可满足约束的样本，我们引入自适应松弛变量来放宽个别约束。通过惩罚这些松弛变量的范数，我们可以控制期望性能与强制执行单样本约束之间的权衡。我们在年龄回归、自行车租赁需求回归和直接偏好优化上评估了PWR。在这些任务中，PWR展现出对噪声的更强鲁棒性和更好的尾部性能，同时在平均性能上存在一定的权衡。

    arXiv:2612.12196v1 Announce Type: new  Abstract: Standard learning approaches grounded in Statistical Risk Minimization (SRM) optimize overall expected performance, but provide limited safeguards against worst-case or per-sample losses, especially under label noise or input corruption. We propose Pointwise Resilient Learning (PWR), a framework that enforces per-sample loss thresholds as constraints while jointly minimizing the expected loss. Each training example is constrained to incur a loss below a user-defined limit. To accommodate infeasible instances, we introduce adaptive slack variables to relax individual constraints. By penalizing the norm of these slack variables, we can control the trade-off between the expected performance and enforcing per-sample constraints. We evaluate PWR on age regression, bike rental demand regression, and direct preference optimization. Across these settings, PWR shows improved robustness to noise and enhanced tail performance with a trade-off in av
    
[^24]: 来自先验的鲁棒性：受污染表格上的上下文回归

    Robustness from the Prior: Regression in Context from Contaminated Tables

    [https://arxiv.org/abs/2612.12150](https://arxiv.org/abs/2612.12150)

    该论文揭示了表格基础模型在数据受污染时存在无法靠增加上下文消除的固有误差，并提出将错误纳入训练先验、按后验概率加权干净与污染上下文的方法，从而实现对污染表格更鲁棒的上下文回归。

    

    表格基础模型通过将表格中的若干行读取为上下文来预测新的一行。它们在不含记录错误的合成表格上训练。我们证明，当真实表格确实包含错误时，一个对行分布具有一致性（consistent）的预测器会学习到被记录结果的分布——包括错误在内。此时其超额误差会趋于一个常数：该常数关于坏行比例呈二次增长、关于误差幅度呈线性增长，且增加更多行也无法消除它。随后，我们将错误纳入先验：继续在上下文行被污染而查询目标保持干净的合成表格上训练。我们证明，这种训练的目标会按后验概率对上下文的“干净读取”与“污染读取”进行加权，并且只有当错误既难以检测又影响重大时，它才会在干净任务上付出代价。对于任何“过滤器+预测器”的组合，都存在某种权重能给出至少同样好的目标。

    arXiv:2612.12150v1 Announce Type: new  Abstract: Tabular foundation models predict a new row from the rows of a table that they read as context. They are trained on synthetic tables without recording errors. We show that when a real table does contain errors, a predictor that is consistent for the distribution of the rows learns the distribution of the recorded outcomes, errors included. Its excess error then tends to a constant that is quadratic in the share of bad rows and linear in their size, and more rows do not remove it. We then put the errors into the prior: training continues on synthetic tables whose context rows are contaminated while the query targets stay clean. We prove that the target of this training weighs the clean and the contaminated reading of a context by their posterior probabilities, and that it pays on clean tasks only where errors are both hard to detect and consequential. For every filter followed by any predictor, some weight gives a target at least as good 
    
[^25]: 通过次模分支定界实现可认证最优的D-最优设计

    Certifiably Optimal D-Optimal Design via Submodular Branch-and-Bound

    [https://arxiv.org/abs/2612.12148](https://arxiv.org/abs/2612.12148)

    提出了一种基于次模性的精确分支定界框架，利用边际增益的加性代理上界，为多种广义约束（背包、分层配额等）下的D-最优实验设计问题提供可认证的最优解，并能量化贪心启发式算法的最优性差距。

    

    D-最优性准则，即最大化Fisher信息的对数行列式，是实验设计中的常见目标。由于目标函数是单调且次模的，贪心启发式算法在基数约束下通常表现良好。然而，实际中的数据采集问题往往涉及各种推广情形（例如异构成本、分层配额、固定采集成本以及最差群体目标），这些推广削弱了贪心启发式的理论保证，这促使我们量化其最优性差距。我们提出了一个精确的分支定界框架来处理这些一般化的变体。在每个分支定界节点上，次模性通过边际增益的加性代理函数为每一种补全方案提供上界。最大化该代理函数可为基数、背包和分区拟阵等约束给出闭式界，并可扩展至非单调成本和最大最小目标。该加性界的计算...

    arXiv:2612.12148v1 Announce Type: cross  Abstract: The D-optimality criterion, i.e., maximizing the log-determinant of Fisher information, is a common objective in experimental design. Because the objective function is monotone and submodular, the greedy heuristic usually performs well under a cardinality constraint. However, acquisition problems in practice often involve generalizations (e.g., heterogeneous costs, per-stratum quotas, fixed acquisition costs, and worst-group objectives) that weaken the greedy heuristic's guarantees, which motivates us to quantify its optimality gap. We propose an exact branch-and-bound framework that tackles these general variants. At each branch-and-bound node, submodularity upper-bounds every completion by an additive surrogate of marginal gains. Maximizing this surrogate then gives closed-form bounds for cardinality, knapsack, and partition-matroid constraints and extends to non-monotone cost and maximin objectives. Computing the additive bound is a
    
[^26]: 基于流形的多批次高维噪声数据对齐与整合：扩散视角

    Manifold-Based Alignment and Integration of Multi-Batch High-Dimensional Noisy Data: A Diffusion Perspective

    [https://arxiv.org/abs/2612.12142](https://arxiv.org/abs/2612.12142)

    提出了一种基于扩散的流形对齐算法MAMBA，通过仅构建跨批次亲和度、批次大小加权和自适应带宽选择，实现多批次高维噪声数据的对齐与整合。

    

    我们研究了多个独立采样、共享共同潜在流形结构但受批次特定几何畸变、采样变异和噪声影响的高维数据集的对齐与整合问题。我们提出了一种基于扩散的多批次对齐算法，命名为基于流形的对齐与多批次生物数据分析（MAMBA），该算法仅在不同批次之间构建亲和度，将所有批次内的亲和度块设为零，应用批次大小加权，并将所得矩阵归一化为马尔可夫转移矩阵。该跨批次转移矩阵的谱嵌入为整合提供了统一的低维表示，并为对齐提供了批次特定的嵌入。我们还引入了一种自适应带宽选择程序，将特定配对的跨批次距离分位数与全局谱稳定性准则相结合。在理论方面，我们……（摘要原文在此处截断）

    arXiv:2612.12142v1 Announce Type: cross  Abstract: We study the problem of aligning and integrating multiple independently sampled high-dimensional datasets that share a common latent manifold structure but are affected by batch-specific geometric distortions, sampling variation, and noise. We propose a diffusion-based multibatch alignment algorithm, {coined {\em Manifold-based Alignment and Multi-batch Biological data Analysis} (MAMBA)}, that constructs affinities only across different batches, sets all within-batch affinity blocks to zero, applies batch-size weighting, and normalizes the resulting matrix into a Markov transition matrix. The spectral embedding of this cross-batch transition matrix provides a unified low-dimensional representation for integration and batch-specific embeddings for alignment. We also introduce an adaptive bandwidth-selection procedure that combines pair-specific cross-batch distance quantiles with a global spectral-stability criterion. Theoretically, we 
    
[^27]: ClipVR-MGDA：面向广义平滑多目标优化的最优随机算法

    ClipVR-MGDA: Optimal Stochastic Algorithm for Generalized-Smooth Multi-Objective Optimization

    [https://arxiv.org/abs/2612.12134](https://arxiv.org/abs/2612.12134)

    本文提出ClipVR-MGDA算法，通过将矩阵值SPIDER估计器与MGDA更新相结合实现多梯度方差缩减，首次在广义平滑目标函数下达到非凸多目标优化的最优样本复杂度。

    

    多目标优化（MOO）在现代机器学习应用中变得越来越重要。尽管目前已为多目标优化开发了许多基于随机梯度的方法，但它们在寻找帕累托驻点时通常存在样本复杂度次优的问题。这一不足促使了MOCO+算法的提出——一种用于多目标优化的方差缩减算法。然而，其收敛保证依赖于严格的假设，且仅适用于平滑目标函数，而这类函数在包含复杂模型的应用中并不常见。我们提出了ClipVR-MGDA，一种在广泛的广义平滑目标函数类别下求解非凸多目标优化的最优随机算法。ClipVR-MGDA将矩阵值SPIDER估计器与基于多梯度下降算法（MGDA）的更新相结合，在所有目标上构建方差缩减的多梯度估计。为了在广义平滑目标下实现有效的多梯度方差缩减，我们进一步…

    arXiv:2612.12134v1 Announce Type: cross  Abstract: Multi-objective optimization (MOO) has become increasingly important in modern machine learning applications. While many stochastic gradient-based methods have been developed for MOO, they typically suffer from suboptimal sample complexity for finding a Pareto stationary point. This has motivated MOCO+, a variance-reduced algorithm for MOO. However, its convergence guarantee relies on restrictive assumptions and applies only to smooth objective functions that are uncommon in applications with complex models. We develop ClipVR-MGDA, an optimal stochastic algorithm for nonconvex MOO under a broad class of generalized-smooth objectives. ClipVR-MGDA integrates a matrix-valued SPIDER estimator with updates based on the multiple-gradient descent algorithm (MGDA) to construct variance-reduced multi-gradient estimates across all objectives. To enable effective multi-gradient variance reduction under generalized-smooth objectives, we further in
    
[^28]: 主动二分类的统计认证

    Statistical Certification for Active Binary Classification

    [https://arxiv.org/abs/2612.12124](https://arxiv.org/abs/2612.12124)

    该论文提出“统计认证”的概念，证明两阶段主动学习在逻辑分类中可基于全样本MLE恢复渐近有效的置信区间与检验，并在独立同分布候选池下通过在线L-最优获取策略实现渐近正态性。

    

    主动学习通过利用已观测的标签来指导后续的数据获取，从而降低标注成本，但这将数据收集与参数估计耦合在一起，可能导致对拟合分类器的统计推断失效。我们将有效推断的恢复称为“统计认证”，并围绕类别概率在主动逻辑回归分类中研究这一问题。足够充分的探索——即使以趋于消失的速率进行——也能保证信息量增长和估计的一致性。在推断方面，一种两阶段主动学习方法（第一阶段的数据用于指导第二阶段的主动选择）能够基于全样本最大似然估计（MLE）给出渐近有效的置信区间和检验。在候选池独立同分布的条件下，完全在线的L-最优获取策略进一步稳定了归一化信息量，并带来渐近正态性。实验表明，在完全自适应获取下高斯近似可能失效，而两阶段方法能够恢复有效的统计推断。

    arXiv:2612.12124v1 Announce Type: new  Abstract: Active learning reduces labeling costs by using observed labels to guide subsequent acquisition, but this couples the data collection with estimation, which can invalidate statistical inference for the fitted classifier. We call the recovery of valid inference statistical certification, and study this problem in active logistic classification focusing on class probabilities. Sufficiently rich exploration, even at a vanishing rate, ensures information growth and consistency. For inference, a two-stage active learning in which first-stage data guide active selection in the second stage yields asymptotically valid confidence intervals and tests based on the full-sample MLE. Under i.i.d. candidate pools, fully online L-optimal acquisition further stabilizes the normalized information and yields asymptotic normality. Experiments show that Gaussian approximation can fail under fully adaptive acquisition, that the two-stage procedure restores v
    
[^29]: 通过构建反馈将预测器转化为生成器

    Turning Predictors into Generators via Constructed Feedback

    [https://arxiv.org/abs/2612.12101](https://arxiv.org/abs/2612.12101)

    该论文提出一种通过将生成候选标记为0、演示样本标记为1来构建人工来源判别任务的黑盒归约方法，从而将预测器转化为生成器，并具有可证明的遗憾界，能有效抑制虚假高置信度模式。

    

    我们能否将预测器转化为生成器？我们研究了仅从正样本演示进行在线生成的问题，不对生成的输出提供任何反馈。通过将生成的候选样本标记为 $0$、将演示样本标记为 $1$，我们构建了一个人工的来源判别任务，从而实现了一种具有可证明遗憾界的黑盒归约方法。在实证方面，在组合设计基准测试和空间物种位置生成任务上，我们的归约方法能够抑制仅正样本更新方法失效时产生的虚假高置信度模式，其性能可与专门的生成模型相媲美。

    arXiv:2612.12101v1 Announce Type: cross  Abstract: Can we turn predictors into generators? We study online generation from positive-only demonstrations without feedback on generated outputs. Labeling generated proposals as $0$ and demonstrations as $1$ creates an artificial source-discrimination task that yields black-box reductions with provable regret bounds. Empirically, on combinatorial design benchmarks and spatial species-location generation, our reduction suppresses false high-confidence modes where positive-only updates fail, performing comparably to specialized generative models.
    
[^30]: 限价订单中的逆向选择与成交时机：一个动态竞争风险框架

    Adverse Selection and Fill Timing in Limit Orders: A Dynamic Competing-Risks Framework

    [https://arxiv.org/abs/2612.12087](https://arxiv.org/abs/2612.12087)

    该论文提出一个动态竞争风险生存框架，联合建模限价订单的成交时机与逆向选择毒性并随订单簿更新实时重新评估，同时比较了GRU、Transformer、GRU-Transformer和Mamba四种序列编码器，发现没有编码器能在两个目标上同时领先，而线性时间的Mamba在运营上最具优势。

    

    被动限价单执行使交易者暴露于逆向选择风险之中：知情交易对手往往在不利价格变动发生之前成交订单。以往的研究分别建模成交时机或订单毒性，而主流基于Transformer的方法需要O(L²)的重新评估成本，对于实时订单管理而言代价过高。我们提出了一个动态竞争风险生存框架，联合建模订单何时成交以及成交是否会被逆向选择，并随限价订单簿的更新而重新评估两者。在该框架内，我们比较了四种序列编码器：GRU、Transformer、GRU-Transformer和Mamba。所有编码器在成交时机判别方面均显著优于无信息基线，而毒性检测的性能则依赖于时间范围：在短期markout范围内收益较大，而当长时间范围与稀少的毒性类别重合时收益消失。没有任何一种编码器能在两个目标上同时领先。线性时间的Mamba编码器是运营上最强的选择。（注：原文摘要在此处截断）

    arXiv:2612.12087v1 Announce Type: cross  Abstract: Passive limit order execution exposes traders to adverse selection: informed counterparties fill orders just before unfavorable price moves. Prior work models fill timing or toxicity separately, and dominant Transformer-based approaches incur $O(L^{2})$ re-evaluation cost prohibitive for live order management. We present a dynamic competing-risks survival framework that jointly models when an order fills and whether the fill will be adversely selected, re-evaluating both as the limit order book updates. Within this framework, we compare four sequence encoders: GRU, Transformer, GRU-Transformer, and Mamba. All improve fill-timing discrimination substantially over an uninformed baseline, while toxicity detection proves horizon-dependent: gains are large at short markout horizons and vanish where a long horizon coincides with a scarce toxic class. No encoder leads on both objectives. The linear-time Mamba encoder is the strongest operatio
    
[^31]: 为什么以及何时随机重排会优于SGD？

    Why and When Does Random Reshuffling Beat SGD?

    [https://arxiv.org/abs/2612.12053](https://arxiv.org/abs/2612.12053)

    本文通过比较期望更新算子的范数，揭示了样本间成对相互作用所引发的收缩性质是随机重排（RR）优于SGD的根本原因，并证明在步长不超过 $1/\sqrt{n}$ 量级时RR的收敛速度始终不慢于SGD。

    

    随机梯度下降是机器学习中最基础的算法之一。在实践中，其性能取决于训练样本的抽取方式。无放回抽样（也称为随机重排，RR）被观察到比有放回抽样收敛得更快。然而，这一现象背后的理论仍未被很好地理解。在本文中，我们通过比较RR与SGD的期望更新算子的范数，来研究为什么以及何时RR会优于SGD。更小的范数意味着更快的收敛速度。借助概率论与组合数学的工具，我们证明了样本之间的成对相互作用在RR背后引发了一种收缩性质。这一性质为RR相对于SGD的优势提供了深刻见解。基于这一视角，我们进一步证明，对于所有满足 $0 \leq \alpha \lesssim 1/\sqrt{n}$ 的步长 $\alpha$，RR的算子范数至多不超过SGD的算子范数，从而确定了最优步长的尺度。

    arXiv:2612.12053v1 Announce Type: cross  Abstract: Stochastic gradient descent (SGD) is one of the most fundamental algorithms in machine learning. In practice, its performance depends on how training samples are drawn. Sampling without replacement, also known as random reshuffling (RR), is observed to converge faster than sampling with replacement. However, the theory behind this phenomenon is still not well understood. In this paper, we study why and when RR outperforms SGD by comparing the norms of their expected update operators. A smaller norm implies faster convergence. Using tools from probability and combinatorics, we show that pairwise interactions among samples induce a contraction property behind RR. This property provides an insight into the advantage of RR over SGD. Building on this perspective, we further show that RR's operator norm is at most SGD's for all step sizes $\alpha$ satisfying $0 \leq \alpha \lesssim 1/\sqrt{n}$, thereby settling the optimal step-size scale fo
    
[^32]: 稀疏符号回归中的函数库设计与支持恢复

    Library Design and Support Recovery in Sparse Symbolic Regression

    [https://arxiv.org/abs/2612.11976](https://arxiv.org/abs/2612.11976)

    该论文通过合成实验研究了符号回归中函数库设计对公式表示与系数识别的影响，发现预测残差小并不保证系数正确恢复，并分析了采样区间与多项式次数对近似效果的影响。

    

    符号回归是一种发展成熟的机器学习方法，能够从数据中发现可解释的数学表达式。通常（但并非总是），这种学习是在一个固定的函数库中进行的。因此，函数库决定了哪些公式可以被表示，以及其系数识别的难易程度。我们通过合成实验来考察这种依赖关系，实验范围涵盖多项式函数、指数函数、三角函数复合，以及基于模板的距离公式、二次求根公式和卡尔达诺公式的恢复。这些实验涉及对标准数值优化技术的比较，同时也有助于阐明预测误差和支持恢复问题。我们发现，当设计矩阵欠定或其列近似线性相关时，较小的预测残差可能与错误的系数共存。我们还详细说明了采样区间和多项式次数如何影响近似……

    arXiv:2612.11976v1 Announce Type: cross  Abstract: Symbolic regression is a well-developed type of machine learning that enables us to discover interpretable mathematical expressions from data. Typically, but not always, one performs this learning within a fixed function library. Thus, the library determines which formulas can be represented and how difficult their coefficients are to identify. We examine this dependence through synthetic experiments that range from polynomial and exponential functions to trigonometric compositions and template-guided recovery of the distance, quadratic, and Cardano formulas. These experiments involve comparisons of standard numerical optimization techniques and also help to elucidate prediction error and support recovery. We find that small prediction residuals can coexist with incorrect coefficients when the design matrix is underdetermined or its columns are nearly dependent. We also detail how sampling intervals and polynomial degrees impact approx
    
[^33]: 用元梯度优化数据来编程模型行为

    Programming Model Behavior with Metagradient-Optimized Data

    [https://arxiv.org/abs/2612.11947](https://arxiv.org/abs/2612.11947)

    本文提出一类基于元梯度的约束合成数据生成（CSDG）方法，能够通过看似无意义的训练数据以超过90%的成功率向模型灌输特定目标行为，远超现有方法。

    

    我们能否通过在精心设计的、不会显露预期目标（甚至可能看起来毫无意义）的数据上训练模型，来向模型灌输特定的复杂行为？本文研究了一个我们称之为“约束合成数据生成”（CSDG）的问题，其目标是设计训练数据，以优化所训练模型中被预先指定函数所刻画的特定行为。我们引入了一族解决CSDG问题的通用方法，它们都依赖于元梯度，即穿过整个模型训练过程所计算的梯度。我们在一个名为“阈下传递”的已知任务上评估了该框架的多种实例化方法，该任务的目标是通过看似无意义的数据来引导模型行为。我们的方法在多种行为上取得了超过90%的成功率，其中包括现有方法迁移效果几乎为零的情形。在一个先前方法仅能在1%的提示上灌输猫头鹰偏好的场景中……

    arXiv:2612.11947v1 Announce Type: cross  Abstract: Can we instill specific, complex behavior into models by training them on carefully-designed data that does not reveal the intended goal (and may even seem meaningless)? In this paper, we study a problem that we call constrained synthetic data generation (CSDG), where the goal is to design training data that optimizes a specific behavior in the resulting model, as captured by a prespecified function. We introduce a general family of methods for solving CSDG problems, all of which rely on metagradients: gradients taken through the model training process. We evaluate several instantiations of our framework on a known task called "subliminal transfer", where the objective is to direct behaviors through seemingly meaningless data. Our methods achieve success rates over 90% across multiple behaviors, including cases where existing methods show near-zero transfer. In one setting where prior methods instill an owl preference on only 1% of pro
    
[^34]: 基于 ε-污染集的 KL 约束鲁棒最优传输的认证界

    Certified Bounds for KL-Constrained Robust Optimal Transport via $\epsilon$-Contamination Sets

    [https://arxiv.org/abs/2612.11935](https://arxiv.org/abs/2612.11935)

    该论文通过 ε-污染集方法为 KL 约束的鲁棒最优传输提供认证界，利用样本量、噪声率上界和干净类别概率下界来校准 KL 球半径，同时实现了边缘偏差的显式控制与可高效求解的计算。

    

    最优传输（OT）在比较概率分布时会考虑其底层的几何结构。然而，它强制固定边缘分布，因此对边缘分布的不确定性十分敏感。鲁棒最优传输（ROT）通过允许边缘分布在模糊集内变化来应对这种不确定性，但对于通用凸求解器而言，这类约束问题的计算代价可能很高。基于惩罚的松弛方法（如非平衡最优传输）更容易求解，但只能间接控制边缘偏差，可能违反预设的约束。针对独立采样下的有限类别型边缘分布以及对其余类别的均匀误分类情形，我们同时获得了对边缘偏差的显式控制和可高效求解的计算方式。利用样本量、噪声率上界以及干净类别概率的已知正下界，我们为两个边缘分布校准了 Kullback-Leibler（KL）球半径，并提供有限样本覆盖保证。

    arXiv:2612.11935v1 Announce Type: cross  Abstract: Optimal transport (OT) compares probability distributions while accounting for their underlying geometry. However, it enforces fixed marginals, making it sensitive to their uncertainty. Robust OT (ROT) accounts for such uncertainty by allowing marginals to vary within ambiguity sets, but the constrained problem can be computationally demanding for generic convex solvers. Penalty-based relaxations, such as unbalanced OT, are more tractable but control marginal deviations only indirectly, possibly violating prescribed constraints. For finite categorical marginals under independent sampling and uniform misclassification over the remaining categories, we obtain both explicit control over marginal deviations and tractable computation. Using sample sizes, a noise-rate upper bound and known positive lower bounds on clean category probabilities, we calibrate Kullback--Leibler (KL) ball radii for both marginals with finite-sample coverage guara
    
[^35]: 电网中的神经开关优化

    Neural Switch Optimization in Power Grids

    [https://arxiv.org/abs/2612.11860](https://arxiv.org/abs/2612.11860)

    该论文提出CANOS-Switch——一种图神经网络模型，用于预测电网最优开关配置以实现拓扑优化缓解输电阻塞，克服了完整MINLP问题计算不可行以及交流潮流线性近似可能产生不可行解的缺陷。

    

    输电阻塞管理是确保电网可靠运行的关键过程。2025年仅在美国，相关成本就升至超过170亿美元，这重新凸显了寻找替代解决方案的紧迫性。非 costly 拓扑优化方法（如变电站重构）可以减少对高成本的重新调度和削减出力（curtailment）的需求，但寻找最优开关配置是一个具有挑战性的混合整数非线性规划（MINLP）问题。由于完整求解MINLP问题计算量巨大，对于大型真实电网而言速度过慢而不切实际，电网运营商通常只能采用交流潮流方程的线性近似。然而这些近似方法在减少阻塞方面效果较差，且可能导致完整非线性交流潮流方程无可行解。我们提出了CANOS-Switch，一种用于预测最优开关配置的图神经网络模型，并将其与基线方法进行比较……

    arXiv:2612.11860v1 Announce Type: new  Abstract: Transmission congestion management is a key process in ensuring reliable operation of power grids. The recent rise in associated costs to over \$17 billion in 2025 in the US alone renewed the urgency of finding alternative solutions. Non-costly topology optimization such as substation reconfiguration can reduce the need for costly redispatch and curtailment, but finding optimal switch configurations is a challenging mixed-integer nonlinear programming (MINLP) problem. Because solving the full MINLP problem is computationally demanding and impractically slow for large real-world power grids, operators typically resort to linear approximations of the AC power-flow equations. These approximations are less effective at reducing congestion and may result in infeasible solutions to the full nonlinear AC power-flow equations. We propose CANOS-Switch, a graph neural network model for predicting optimal switch configurations and compare it to bas
    
[^36]: 复制直至重合：生成式采样中新颖性与隐私的精确代价

    Copying Up to Coincidence: Sharp Prices of Novelty and Privacy in Generative Sampling

    [https://arxiv.org/abs/2612.11857](https://arxiv.org/abs/2612.11857)

    该论文首次精确量化了生成式采样器为满足“新颖性”（禁止复制训练样本）与“差分隐私”约束所必须付出的最坏情况统计偏差代价（以全变差距离衡量），并给出尖锐阈值：当样本量超过 $M^{1-1/\lceil 1/(1-\nu)\rceil}$ 时，新颖性约束在一阶意义上几乎没有任何代价。

    

    在对训练集取平均之后，复制一个均匀随机选取的训练样本是无偏的，但新颖性和隐私性要求禁止这种行为。我们由此提出问题：生成器因此必须接受多大的偏差（以平均输出分布与数据分布之间的全变差距离来度量）？当 $n$ 个观测分布在 $M$ 个概率几乎相等的单元中时，一个被复制的观测所落在的单元平均包含约 $1+n/M$ 个观测。当单元概率在 $1\pm\alpha$ 因子范围内波动时，生成器输出单元的计数每低于该平均计数一个单位，一阶意义上就会带来最坏情况偏差 $\alpha/2$。每种约束都将平均计数限制在一个预算之内：当没有任何单元包含超过 $L$ 个观测时，新颖性水平 $\nu$ 对应的预算为 $L(1-\nu)$；当所有被观测单元均被禁用时，预算为 $0$；在 $\varepsilon$-差分隐私下，预算为 $e^{\varepsilon}n/M$。因此，一旦 $n$ 超过 $M^{1-1/\lceil 1/(1-\nu)\rceil}$（至多相差 $\alpha$ 的幂次），新颖性在一阶意义上是免费的，其代价为 $\alpha…（原文摘要在此截断）

    arXiv:2612.11857v1 Announce Type: new  Abstract: Copying a uniformly chosen training observation is unbiased after averaging over training sets, yet novelty and privacy forbid it. We ask how much bias, in total variation between the average output law and the data law, a generator must then accept. With $n$ observations in $M$ nearly equally likely cells, a copied observation lies in a cell that holds about $1+n/M$ observations on average. When cell probabilities vary by a factor $1\pm\alpha$, each unit by which a generator's output cell falls short of this mean count costs worst-case bias $\alpha/2$ to first order. Each constraint caps the mean count at a budget: it is $L(1-\nu)$ for novelty $\nu$ when no cell holds more than $L$ observations, $0$ when every observed cell is blocked, and $e^{\varepsilon}n/M$ under $\varepsilon$-differential privacy. Novelty is therefore free at first order once $n$ exceeds $M^{1-1/\lceil 1/(1-\nu)\rceil}$, up to powers of $\alpha$, and costs $\alpha\n
    
[^37]: 增量倾向得分干预下的随机处理效应学习

    Learning Stochastic Treatment Effects under Incremental Propensity Score Intervention

    [https://arxiv.org/abs/2612.11848](https://arxiv.org/abs/2612.11848)

    本文形式化了增量倾向得分干预下的两个新估计量——随机平均处理效应（SATE）和随机条件平均处理效应（SCATE），并推导了基于有效影响函数的估计方法，为通过改变处理概率而非统一分配处理来评估因果效应提供了理论框架。

    

    当确定性的处理分配不可行或在科学上不理想时，随机干预为因果效应估计提供了一个灵活的框架。在许多医学和政策应用中，干预旨在修改接受处理的概率，而非分配统一的治疗决策。本文研究了增量倾向得分干预，该干预以乘法方式改变接受处理的几率，同时保留了观察性策略的随机特性。我们形式化了两个相对于策略的估计量：随机平均处理效应（SATE），它量化了在增量随机策略下相对于观察策略的总体期望结果变化；以及随机条件平均处理效应（SCATE），它刻画了不同协变量特征下的异质性效应。当倾向得分已知时，我们推导了基于有效影响函数（EIF）的估计方法（摘要原文在此处截断）。

    arXiv:2612.11848v1 Announce Type: cross  Abstract: Stochastic interventions provide a flexible framework for causal effect estimation when deterministic treatment assignment is infeasible or scientifically undesirable. In many medical and policy applications, interventions seek to modify the probability of treatment rather than assign a uniform treatment decision. This paper studies incremental propensity score interventions, which multiplicatively shift the odds of treatment while preserving the stochastic nature of the observational policy. We formalize two policy-relative estimands: the Stochastic Average Treatment Effect (SATE), which quantifies the population-level change in expected outcomes under an incremental stochastic policy relative to the observed policy, and the Stochastic Conditional Average Treatment Effect (SCATE), which characterizes heterogeneous effects across covariate profiles. When the propensity score is known, we derive an efficient influence function (EIF)-bas
    
[^38]: 选择性状态空间模型的统计复杂性

    The Statistical Complexity of Selective State-Space Models

    [https://arxiv.org/abs/2612.11727](https://arxiv.org/abs/2612.11727)

    该论文首次为Mamba类选择性状态空间模型建立了统计学习理论刻画，证明了深度 $M$ 循环的奇异值间隙上界为 $1/(2M-1)!$ 以及分数布朗签名能量的阶乘衰减，由此给出依赖分布的极小极大风险界，并表明选择性机制能突破非选择性线性循环在固定状态规模下的正超额风险下限。

    

    选择性状态空间模型（SSM），如Mamba风格的循环结构，已成为长序列建模的默认主干架构，然而其统计行为却缺乏充分理解。深度为 $M$ 的循环是一个特征映射，其每一层的秩已知为 $2^M$；风险界还需要一个经过认证的奇异值间隙——我们证明了在 Hurst 指数 $H=1/2$ 时，该间隙对所有 $M$ 的上界为 $1/(2M-1)!$，并在 $3\le M\le14$ 范围内认证了等号成立；此外还证明了分数布朗运动签名壳能量的阶乘衰减，在 $H\ge 1/2$ 时为双侧估计，并在 $H=1/2$ 处具有精确常数：$e_k \sim \sqrt{e/\pi}\,2^kk^{-1/2}/k!$（贡献C1）。这一衰减性质给出了依赖分布的极小极大刻画（贡献C2）：在特征匹配类上达到近参数化速率 $N^{-1+o(1)}$，在某个认证类上得到指数级匹配的界，而在最坏情况的 Sobolev 椭球上为 $N$ 的对数级速率。在固定状态规模下，非选择性线性循环在 Lévy 面积目标上保持一个正的超额风险下限，而选择性机制……

    arXiv:2612.11727v1 Announce Type: new  Abstract: Selective state-space models (SSMs) such as Mamba-style recurrences are a default long-sequence backbone, yet their statistical behaviour is poorly understood. The depth-$M$ recurrence is a feature map of known per-level rank $2^M$; a risk bound also needs a certified singular-value gap, which we prove, at Hurst $H=1/2$ the ceiling $1/(2M-1)!$ for every $M$ and equality certified for $3\le M\le14$, plus a factorial decay of the fractional-Brownian signature shell energy, two-sided for $H \ge 1/2$, with exact constant at $H=1/2$, $e_k \sim \sqrt{e/\pi}\,2^kk^{-1/2}/k!$ (C1). That decay gives a distribution-dependent minimax characterization (C2): near-parametric $N^{-1+o(1)}$ on the feature-matched class, bounds matching in exponent over one certified class, and logarithmic in $N$ on the worst-case Sobolev ellipsoid. At fixed state size a non-selective linear recurrence keeps a positive excess-risk floor on Levy-area targets that a select
    
[^39]: 可辨识性下的信息—探索对偶性：紧致遗憾常数、探测方差上限与混杂的对齐代价

    Information-Exploration Duality Under Identification: Sharp Regret Constants, Probe-Variance Caps, and the Alignment Price of Confounding

    [https://arxiv.org/abs/2612.11287](https://arxiv.org/abs/2612.11287)

    该论文揭示了混杂环境下因果效应辨识中“信息获取即控制误差”的对偶关系，推导出 √T 局部极小极大遗憾的紧致常数并证明单次固定幅度探测后坚定执行即可达到最优，同时给出每轮探测方差上限下逐时间跨度精确贝叶斯最优的探测策略，其核心论证经 Rocq 机器验证。

    

    当可预测的动作与过去混杂在一起时，一个在学习未知因果效应的同时又依据该效应采取行动的控制器，只能通过注入随机探测信号来识别该效应，因此每一次探测本身就构成一个控制误差。在一个具有二次代价的标量重复决策模型中，我们推导了在所有自适应策略下 √T 局部极小极大遗憾的紧致常数，并证明单次固定幅度的探测加上随后的坚定执行即可达到该常数。在每轮探测方差受限的约束下，在高斯仿射模型中，“尽早以上限幅度探测然后停止”的策略在任意时间跨度上都是精确的贝叶斯最优；其核心排序论证已在 Rocq 中通过机器验证，并且常数上限只会给贝叶斯遗憾增加一个对数项。1/√t 的方差递减策略会带来渐近因子 √2 的损失，高斯扰动的表现劣于固定幅度探测，而在多维情形下，混杂的代价取决于……（原文摘要在此处截断）

    arXiv:2612.11287v1 Announce Type: cross  Abstract: When predictable actions are confounded with the past, a controller that learns an unknown causal effect while acting on it can identify the effect only through injected random probes, so every probe is itself a control error. In a scalar repeated-decision model with quadratic cost, we derive the sharp constant in the $\sqrt{T}$ local-minimax regret over all adaptive policies and show that a single fixed-magnitude probe followed by commitment attains it. Under per-round caps on the probe variance, probing at the cap as early as possible and then stopping is exactly Bayes optimal at every horizon in the affine Gaussian model; its core ordering argument is machine-checked in Rocq, and a constant cap adds only a logarithmic term to the Bayes regret. A $1/\sqrt{t}$ variance taper costs an asymptotic factor $\sqrt{2}$, Gaussian dither does worse than a fixed-magnitude probe, and in several dimensions the price of confounding depends on how 
    
[^40]: 有限协方差下未知尺度的精确均值估计

    Unknown-scale sharp mean estimation under finite covariance

    [https://arxiv.org/abs/2612.09049](https://arxiv.org/abs/2612.09049)

    该论文提出了在协方差有限且尺度未知情形下的均值估计器，在仅假设二阶矩有限的条件下达到了尖锐的高斯主导常数，其置信半径为 σ√(2L/N) 加上低阶余项。

    

    我们在 L→∞、d=o(L) 且 L=o(N) 的条件下，针对 R^d 中 N 个独立同分布、协方差有限且尺度未知的观测，获得了均值估计的尖锐高斯主导常数。记 σ²=‖Cov(X)‖_op（算子范数），L=log(1/δ)，R=L/d。在失败概率 δ 下，该估计器的置信半径为 σ√(2L/N)[1+O(log(2+R)/R+√(L/N)+L⁻¹)]，且对于足够大的 L、R 和 N/L，该结果在所有二阶矩有限的分布上一致成立。显式的样本量保障条件较大。确定性实现在有理数输入下运行时间为多项式比特级，在精确实数输入下仅需多项式数量的单位成本算术运算和比较。该估计器通过谱惩罚和质量容差来拟合硬修剪权重，轨迹补偿的高斯平均用于控制拟合权重。一个高斯分位数下界在 d≥4 时与维度余项的阶数相匹配。

    arXiv:2612.09049v1 Announce Type: cross  Abstract: We obtain the sharp Gaussian leading constant for mean estimation from $N$ iid observations in $\mathbb{R}^d$ with finite covariance and unknown scale as $L\to\infty$, $d=o(L)$ and $L=o(N)$. Write $\sigma^2=\|\operatorname{Cov}(X)\|_{\mathrm{op}}$, $L=\log(1/\delta)$, and $R=L/d$. The estimator has radius $\sigma\sqrt{2L/N}[1+O(\log(2+R)/R+\sqrt{L/N}+L^{-1})]$ at failure probability $\delta$, uniformly over finite-second-moment laws for sufficiently large $L$, $R$, and $N/L$. The explicit sample-size guards are large. Deterministic implementations take polynomial bit time on rational input and polynomially many unit-cost arithmetic operations and comparisons on exact-real input. The estimator fits hard-trimming weights with a spectral penalty and a mass tolerance. Trace-compensated Gaussian averaging controls the fitted weights. A Gaussian quantile lower bound matches the order of the dimension remainder for $d\ge4$.
    
[^41]: DDPM的理论视角：作为精确逆时扩散的去噪过程

    A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion

    [https://arxiv.org/abs/2611.39256](https://arxiv.org/abs/2611.39256)

    本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。

    

    扩散模型在生成模型领域取得了显著的成功，然而其离散时间去噪过程的理论基础仍未被充分理解。基于分数的SDE框架（Song and Ermon, 2019）将DDPM统一为连续时间逆时SDE的一种离散化，在该框架下，“精确性”是连续时间极限的性质，而非离散采样器的性质。本文研究一个互补的概念：相对于离散前向过程的精确性，即离散时间前向扩散过程是否容许一个由独立反向噪声序列构建的双射逆过程（Dasgupta et al., 2026）。我们首先证明，当代入真实的初始数据 $x_0$ 时，DDPM的去噪过程与DDPM前向扩散过程的精确离散时间逆过程相重合。随后，我们为离散时间前向扩散过程建立了一个广义框架……

    arXiv:2611.39256v1 Announce Type: cross  Abstract: Diffusion models have achieved remarkable success in generative models, yet the theoretical foundations of their discrete-time denoising processes remain less fully understood. The score-based SDE framework (Song and Ermon, 2019) unifies DDPM as a discretization of a continuous-time reverse-time SDE, and exactness in that framework is a property of the continuous-time limit rather than of the discrete sampler. In this paper we study a complementary notion: exactness with respect to the discrete forward process, i.e., whether the discrete-time forward diffusion process admits a bijective reverse built from an independent backward noise sequence (Dasgupta et al., 2026). We first show that the denoising process of DDPM, when the true initial data $x_0$ is substituted, coincides with the exact discrete-time reverse of the DDPM forward diffusion process. We then develop a generalized framework for discrete-time forward diffusion processes a
    
[^42]: 合成数据训练何时才能被证明有效？

    When Does Training on Synthetic Data Provably Work?

    [https://arxiv.org/abs/2610.28036](https://arxiv.org/abs/2610.28036)

    该论文从理论上刻画了合成数据训练何时可证明有效：在密度比受控时给出有限样本超额误差界，但若真实分布在合成分布支撑之外且假设类足够有表达能力，则仅凭合成风险无法保证真实世界的误差。

    

    高质量训练数据是机器学习中的一大瓶颈，这促使人们越来越多地使用人工生成的数据。我们研究了在共享条件标签分布的前提下，在合成数据上训练的二元分类器何时能够成功迁移到真实分布上。首先，当真实协变量分布在受控的密度比条件下关于合成分布绝对连续时，我们推导了有限样本超额误差界。其次，我们研究了部分奇异与完全奇异的情形，即真实分布在合成分布支撑之外存在概率质量。如果假设类具有足够的表达能力，那么仅凭合成风险无法一致地控制真实世界的误差：即使两个分布在 Wasserstein 距离上可以任意接近，一个分类器也可以在合成数据上几乎达到最优，同时在未被覆盖的真实区域上接近最坏情况的误差。对于假设函数与其对数…（原文摘要至此截断）

    arXiv:2610.28036v1 Announce Type: new  Abstract: High-quality training data are a major bottleneck in machine learning, motivating increasing use of artificially generated data. We study when a binary classifier trained on synthetic data transfers successfully to a real distribution, under a shared conditional label distribution. First, we derive finite-sample excess-error bounds when the real covariate distribution is absolutely continuous with respect to the synthetic distribution under a controlled density ratio. Second, we study the partially and fully singular case, where the real distribution has mass outside the synthetic one. If the hypothesis class is sufficiently expressive, synthetic risk alone cannot uniformly control real-world error: a classifier can be nearly optimal on synthetic data while approaching worst-case error on the uncovered real region, even when the distributions are arbitrarily close in Wasserstein distance. For function classes where hypotheses and the log
    
[^43]: 监督链梯法

    Supervising the Chain Ladder

    [https://arxiv.org/abs/2609.16552](https://arxiv.org/abs/2609.16552)

    本文将链梯法准备金进展模式的选择建模为监督学习问题，通过在严格凸的目标函数上添加可解释的惩罚项与超参数（如数据衰减、权重幂、基准参考与平滑约束），把精算师的专业判断形式化，并可通过单一线性系统求解。

    

    链梯法的加权进展模式最小化一个显式的损失函数，但实务中很少直接照此入账。精算师通常会调整该模式并记录最终调整后的比率。本文将链梯法的进展模式选择视为一个监督学习问题。对模式调整的专业判断被转化为在链梯法损失函数上定义好的惩罚项和超参数框架，该损失函数在此被视为机器学习中的目标函数。数据权重通过引入衰减参数和幂参数进行推广，分别用于近期性和加权控制。基准形态和平滑性约束则通过参考惩罚项和Whittaker-Henderson平滑方法引入。所构建的目标函数是严格凸的，可通过求解一个线性系统得到最小值。每个超参数本身都是一种可解释的调整方式，可由专业判断予以声明，并归类为经验调整或前瞻性调整。经验调整可以被设置得更加客观。

    arXiv:2609.16552v1 Announce Type: cross  Abstract: The chain ladder's volume-weighted pattern minimises an explicit loss function, yet is rarely booked as such. Practitioners adjust the pattern and record the final adjusted ratios. This paper treats the chain ladder's pattern selection as a supervised-learning problem. Judgement on pattern adjustments becomes a framework of defined penalties and hyperparameters on the chain ladder's loss function, treated here as an objective function in machine learning. Data weights are generalised with a decay and a power parameter for recency and volume weighting. Benchmark shaping and smoothness enter through a reference penalty and Whittaker-Henderson smoothing. The assembled objective is strictly convex and minimised by a single linear system. Each hyperparameter becomes an interpretable adjustment in its own right, declarable by judgement and categorised as an experience or a prospective adjustment. Experience adjustments can be set more object
    
[^44]: 扭曲薛定谔桥匹配

    Twisted Schr\"odinger Bridge Matching

    [https://arxiv.org/abs/2607.16987](https://arxiv.org/abs/2607.16987)

    本文提出扭曲薛定谔桥匹配方法，将扩散薛定谔桥匹配（DSBM）从零势参考过程推广到由时变可微势诱导的扭曲布朗运动参考过程，从而解决了广义薛定谔桥问题。

    

    arXiv:2607.16987v2 公告类型：replace-cross 摘要：在过去几年中，基于扩散的薛定谔桥模型被提出用于近似两个给定边界分布之间的最优传输动力学，并在生成建模中取得了成功的应用。更准确地说，这些方法旨在估计一个路径测度，使其初始和终端边缘分布与两个边界分布相匹配，同时相对于一个参考马尔可夫过程最小化库尔巴克-莱布勒散度。在本工作中，我们考虑广义薛定谔桥问题，其中参考过程是一个扭曲布朗运动，即由时变可微势诱导的布朗运动的费曼-卡茨变换。基于迭代马尔可夫拟合（IMF）范式，特别是其特殊情况扩散薛定谔桥匹配（DSBM）——对应于零势的情形——我们引入了扭曲薛定谔桥匹配。

    arXiv:2607.16987v2 Announce Type: replace-cross  Abstract: Over the past few years, diffusion-based Schr\"odinger bridge models have been proposed to approximate optimal transport dynamics between two prescribed boundary distributions, with successful applications to generative modeling. More precisely, these methods aim to estimate a path measure whose initial and terminal marginals match the two boundary distributions, while minimizing the Kullback-Leibler divergence with respect to a reference Markov process. In this work, we consider the generalized Schr\"odinger bridge problem, in which the reference process is a twisted Brownian motion, that is, a Feynman-Kac transform of a Brownian motion induced by a time-dependent differentiable potential. Building on the Iterative Markovian Fitting (IMF) paradigm, and in particular on its special case Diffusion Schr\"odinger Bridge Matching (DSBM), which corresponds to the zero potential case, we introduce Twisted Schr\"odinger Bridge Matchin
    
[^45]: 优化动力学在对比嵌入范数中烙印语义特异性

    Optimization Dynamics Imprint Semantic Specificity in Contrastive Embedding Norms

    [https://arxiv.org/abs/2606.30625](https://arxiv.org/abs/2606.30625)

    本文通过优化动力学理论框架解析性地解释了对比嵌入模型中嵌入范数与语义特异性相关的现象，并证明这些范数可作为无需重新训练的“免费”校准信号来提升检索性能。

    

    在训练和推理过程中，对比嵌入模型的输出向量通常通过余弦相似度进行比较，这实际上忽略了向量的模长。然而实证研究表明，这些被“丢弃”的范数与概念特异性、不确定性等属性存在关联。在本工作中，我们通过优化动力学构建了一个理论框架来解释这一现象。我们推导出一个解析公式，将平衡嵌入范数与训练更新的变异性和径向漂移联系起来，从而解释了具有不同语义属性的概念在训练过程中如何表现出不同的行为，进而获得不同的嵌入范数。我们还证明了这些范数可以作为“免费”的校准信号，在无需重新训练的情况下改善特定模型和任务的检索效果。源代码将发布于 `https://github.com/su-z/optimization-dynamics-imprint-semantic-specificity.git`。

    arXiv:2606.30625v2 Announce Type: replace-cross  Abstract: In both training and inference, output vectors of contrastive embedding models are typically compared by cosine similarity, effectively ignoring their magnitudes. Yet empirical studies reveal that these "discarded" norms correlate with properties such as concept specificity and uncertainty. In this work, we develop a theoretical framework to explain this phenomenon through optimization dynamics. We derive an analytic formula relating equilibrium embedding norms to the variability and radial drift of training updates, which explains how concepts with different semantic properties can behave differently during training and thereby acquire different embedding norms. We also show that these norms can serve as "free" calibration signals to improve retrieval in specific models and tasks without retraining. Source code will be released at `https://github.com/su-z/optimization-dynamics-imprint-semantic-specificity.git`.
    
[^46]: 求解线性逆问题的精确后验分数估计

    Exact Posterior Score Estimation for Solving Linear Inverse Problems

    [https://arxiv.org/abs/2606.17048](https://arxiv.org/abs/2606.17048)

    该论文首次在线性高斯逆问题和一般高斯插值框架下以闭式形式导出精确后验分数，证明后验采样可等价转化为一个偏移枢轴处的去噪问题，并提出EPS训练目标，其最优解即为精确的后验去噪器。

    

    扩散模型和流模型通过训练去噪器来逆转高斯加性损坏，从而学习到强大的数据先验。要利用这一先验来求解线性逆问题，需要从后验分布中采样，但先验所提供的分数是无条件分数，而非后验分数。现有方法要么使用近似的测量匹配修正来引导固定的预训练去噪器，要么训练一个放弃了先验去噪结构的条件恢复模型。我们在一般高斯插值框架下，针对线性高斯逆问题，以闭式形式推导出了精确的后验分数，并证明后验采样可以归结为一个在各向异性噪声协方差下、位于与算子相关的偏移枢轴处的去噪问题。我们将这一恒等式转化为精确后验分数（EPS）——一种去噪训练目标，其总体最优解即为精确的后验去噪器。该方法保留了输入/输出的……（原文摘要此处被截断）

    arXiv:2606.17048v2 Announce Type: replace  Abstract: Diffusion and flow-based models learn powerful data priors by training a denoiser to reverse Gaussian corruption. To use this prior to solve a linear inverse problem, one needs to sample from the posterior, but the score that the prior provides is the unconditional score, not the posterior score. Existing methods either steer a fixed pretrained denoiser with approximate measurement-matching corrections, or train a conditional restoration model that abandons the denoising structure of the prior. We derive the exact posterior score in closed form for linear Gaussian inverse problems under general Gaussian interpolants, and show that posterior sampling reduces to a denoising problem at an operator-dependent shifted pivot under an anisotropic noise covariance. We turn this identity into Exact Posterior Score (EPS), a denoising training objective whose population minimizer is the exact posterior denoiser. It preserves the input/output str
    
[^47]: 神经网络可证明地学习群复合的谱表示

    Neural Networks Provably Learn Spectral Representations for Group Composition

    [https://arxiv.org/abs/2606.02993](https://arxiv.org/abs/2606.02993)

    该论文证明两层神经网络在群复合任务中的训练动力学等价于表示论能量泛函上的黎曼梯度上升，神经元几乎必然收敛到不可约表示且跨层傅里叶系数实现最小秩旋转对齐，从而为特征学习提供了表示论解释并揭示了矩阵值群表示的新颖低秩压缩现象。

    

    理解结构化内部结构如何在神经网络训练过程中涌现，是深度学习研究的核心问题。我们通过群复合任务来研究这一现象，即训练一个两层神经网络来预测有限群 $G$ 中元素的复合结果 $g_1 \star g_2$。通过将投影梯度流提升至傅里叶域，我们证明在小 logit 值情形下，训练动力学由表示论能量泛函上的黎曼梯度上升所主导。我们进一步证明，在随机初始化条件下，该梯度流驱动每个神经元几乎必然收敛到单个不可约表示，同时跨层傅里叶系数实现最小秩旋转对齐。该框架为特征学习提供了表示论层面的解释，并刻画了矩阵值群表示中一种新颖的低秩压缩现象。

    arXiv:2606.02993v3 Announce Type: replace  Abstract: Understanding how structured internal structure emerges during neural network training is central to the study of deep learning. We investigate this phenomenon through the group composition task, where a two-layer neural network is trained to predict $g_1 \star g_2$ for elements of a finite group $G$. By lifting the projected gradient flow to the Fourier domain, we demonstrate that, in the small-logit regime, the training dynamics are governed by a Riemannian gradient ascent on a representation-theoretic energy functional. We prove that, under random initialization, this flow drives each neuron to converge almost surely toward a single irreducible representation, while the cross-layer Fourier coefficients achieve a minimum-rank rotational alignment. This framework provides a representation-theoretic account of feature learning and characterizes a novel low-rank compression phenomenon for matrix-valued group representations. Moreover,
    
[^48]: 双时钟与创新窗口：生成模型何时以及如何学习规则

    The two clocks and the innovation window: When and how generative models learn rules

    [https://arxiv.org/abs/2605.10019](https://arxiv.org/abs/2605.10019)

    该论文揭示生成模型训练中存在两个时间尺度——“规则有效时钟”与“记忆化时钟”，并定义了两者的“创新窗口”：模型只有在该窗口内才能学到真正的规则而非记忆训练数据，且这两个时钟分别受规则复杂度、模型容量和数据规模的不同规律支配。

    

    在有限数据上训练的生成模型面临一个根本性矛盾：其分数匹配或下一词预测目标会收敛于经验训练分布，而非我们真正想学习的总体分布。利用规则有效的合成任务，我们在两个训练时间尺度上追踪这一矛盾：$\tau_{\mathrm{rule}}$，即生成结果首次变得规则有效的步骤；以及 $\tau_{\mathrm{mem}}$，即模型开始复现训练样本的步骤。我们以奇偶校验任务为核心，并扩展到其他二值规则与组合谜题，刻画了这两个时钟如何依赖于学习设置的关键方面。具体而言，我们证明 $\tau_{\mathrm{rule}}$ 随规则复杂度的增加而增大，随模型容量的增大而减小；而 $\tau_{\mathrm{mem}}$ 对规则近似不变，且几乎与数据集规模 $N$ 呈线性关系。我们将创新窗口定义为区间 $[\tau_{\mathrm{rule}}$（原文摘要在此处截断）

    arXiv:2605.10019v2 Announce Type: replace-cross  Abstract: Generative models trained on finite data face a fundamental tension: their score-matching or next-token objective converges to the empirical training distribution rather than the population distribution we seek to learn. Using rule-valid synthetic tasks, we trace this tension across two training timescales: $\tau_{\mathrm{rule}}$, the step at which generations first become rule-valid, and $\tau_{\mathrm{mem}}$, the step at which models begin reproducing training samples. Focusing on parity and extending to other binary rules and combinatorial puzzles, we characterize how these two clocks depend on key aspects of the learning setup. Specifically, we show that $\tau_{\mathrm{rule}}$ increases with rule complexity and decreases with model capacity, while $\tau_{\mathrm{mem}}$ is approximately invariant to the rule and scales nearly linearly with dataset size $N$. We define the innovation window as the interval $[\tau_{\mathrm{rule
    
[^49]: 无界密度比估计及其在协变量偏移适应中的应用

    Unbounded Density Ratio Estimation and Its Application to Covariate Shift Adaptation

    [https://arxiv.org/abs/2603.29725](https://arxiv.org/abs/2603.29725)

    提出了一种利用源和目标分布无标签数据的三步估计框架（相对密度比估计—截断—逆变换）来估计无界密度比，并将其作为重要性权重实现稳健的协变量偏移回归适应。

    

    本文研究了无界密度比估计这一关键但尚未被充分研究的问题及其在协变量偏移适应中的应用。现有文献通常假设密度比是一致有界或完全已知的——这些条件在现实场景中经常被违反，从而造成了理论与实践之间的显著差距。为弥合这一差距，我们直接处理无界密度比，并将其融入重要性加权中以实现稳健的协变量偏移适应。我们提出了一个新颖的三步估计框架，利用来自源分布和目标分布的无标签数据：（1）估计相对密度比；（2）施加截断操作；（3）将截断后的估计变换回标准密度比。所得估计随后被用作协变量偏移下回归的重要性权重。我们建立了严格的非渐近收敛（结果，原文在此处被截断）。

    arXiv:2603.29725v2 Announce Type: replace-cross  Abstract: This paper addresses the critical yet understudied problem of unbounded density ratio estimation and its application to covariate shift adaptation. Existing literature typically assumes that density ratios are either uniformly bounded or completely known--conditions frequently violated in real-world settings, creating a significant gap between theory and practice. To bridge this gap, we directly tackle unbounded density ratios and integrate them into importance weighting for robust covariate shift adaptation. We propose a novel three-step estimation framework leveraging unlabeled data from both source and target distributions: (1) estimating a relative density ratio; (2) applying a truncation operation; and (3) transforming the truncated estimate back into the standard density ratio. The resulting estimates are then utilized as importance weights for regression under covariate shift. We establish rigorous, non-asymptotic conver
    
[^50]: 具有共同协方差矩阵的多维高斯混合模型的模型选择与参数估计

    Model Selection and Parameter Estimation for Multidimensional Gaussian Mixture Models with a Common Covariance Matrix

    [https://arxiv.org/abs/2603.19657](https://arxiv.org/abs/2603.19657)

    该论文针对已知共同协方差矩阵的多维高斯混合模型，提出基于傅里叶协方差矩阵的谱方法进行模型阶数选择与分量均值估计，证明了区分 $k$ 分量与 $(k-1)$ 分量混合模型需要 $\Omega(\Delta^{-(4k-4)})$ 个样本的极小化极大下界，并给出了样本量为 $\Delta^{-(8k-8)}$ 阶的谱阈值oracle估计器、实用的奇异值比率估计器以及基于MUSIC型投影目标的分数初始化梯度下降均值估计方法。

    

    我们研究了具有已知共同协方差矩阵的多维高斯混合模型的模型阶数选择与分量均值估计问题。利用经验特征函数测量，我们构造了傅里叶协方差矩阵，其总体对应矩阵的秩等于混合分量的数量。我们建立了一个极小化极大下界，表明将分离的 $k$ 分量混合模型与 $(k-1)$ 分量混合模型类别区分开来需要 $\Omega(\Delta^{-(4k-4)})$ 个样本。随后，我们开发了一个谱阈值oracle估计器，对于固定的 $k$，其充分样本量为 $\Delta^{-(8k-8)}$ 阶，并同时提出了一个实用的奇异值比率估计器。在给定模型阶数的情况下，我们通过在MUSIC型投影目标上采用分数初始化的梯度下降来估计分量均值。在显式的样本量条件下，合格的样本初始化位于经认证的吸引区域内。

    arXiv:2603.19657v2 Announce Type: replace-cross  Abstract: We study model-order selection and component-mean estimation for multidimensional Gaussian mixture models with a known common covariance matrix. Using empirical characteristic-function measurements, we construct Fourier covariance matrices whose population counterparts have rank equal to the number of mixture components. We establish a minimax lower bound showing that distinguishing a separated $k$-component mixture from the class of $(k-1)$-component mixtures requires $\Omega(\Delta^{-(4k-4)})$ samples. We then develop an oracle spectral-thresholding estimator with a sufficient sample size of order $\Delta^{-(8k-8)}$ for fixed $k$, together with a practical singular-value-ratio estimator. Given the model order, we estimate the component means by score-initialized gradient descent on a MUSIC-type projection objective. Under an explicit sample-size condition, a qualifying sample initialization lies in a certified attraction regi
    
[^51]: f-GRPO 及更多：面向通用大语言模型对齐的基于散度的强化学习算法

    f-GRPO and Beyond: Divergence-Based Reinforcement Learning Algorithms for General LLM Alignment

    [https://arxiv.org/abs/2602.05946](https://arxiv.org/abs/2602.05946)

    该论文将基于散度的对齐损失设计框架从偏好监督扩展到通用大语言模型对齐（包括可验证奖励的强化学习），提出了 f-GRPO 和 f-HAL 两类算法，证明其能估计奖励对齐与未对齐分布之间的 f-散度并保证对齐后的期望奖励提升。

    

    最近的研究表明，偏好对齐目标可以被解释为对齐（偏好）分布与未对齐（较不偏好）分布之间的散度估计器，从而为设计对齐损失提供了有原则的方法。然而，这一观点迄今为止仅限于基于偏好的监督。我们将其扩展到通用的大语言模型对齐，包括使用可验证奖励的强化学习（RLVR），其中对齐反馈仅以标量奖励的形式给出。我们引入了 f-组相对策略优化（f-GRPO）——一类在策略的强化学习目标，以及 f-混合对齐损失——它将在策略奖励优化与离策略偏好监督相结合。我们证明这些目标估计的是由高于和低于平均奖励的响应所诱导的奖励对齐分布与奖励未对齐分布之间的 f-散度，并证明了对齐后的期望奖励提升。实验表明，f-GRPO 提升了……（摘要此处被截断）

    arXiv:2602.05946v4 Announce Type: replace  Abstract: Recent work shows that preference alignment objectives can be interpreted as divergence estimators between aligned (preferred) & unaligned (less-preferred) distributions, yielding a principled recipe for designing alignment losses. However, this view has so far been limited to preference-based supervision. We extend it to general LLM alignment, including reinforcement learning with verifiable rewards (RLVR), where alignment feedback is given only as scalar rewards. We introduce $f$-Group Relative Policy Optimization ($f$-GRPO), a class of on-policy RL objectives, and $f$-Hybrid Alignment Loss ($f$-HAL), which combines on-policy reward optimization with off-policy preference supervision. We show that these objectives estimate $f$-divergences between reward-aligned & reward-unaligned distributions induced by above- & below-average reward responses, and prove expected reward improvement after alignment. Empirically, $f$-GRPO improves ov
    
[^52]: 多指标模型中多轮随机梯度下降的高维学习动力学

    High-dimensional learning dynamics of multi-pass Stochastic Gradient Descent in multi-index models

    [https://arxiv.org/abs/2601.21093](https://arxiv.org/abs/2601.21093)

    本文在样本量与维度成比例的高维区间内，首次对非凸多指标模型上的多遍随机梯度下降动力学建立了渐近精确的刻画，证明其收敛于一种新颖的动力学平均场连续时间极限，且适用于任意次线性批量大小及相应的临界学习率缩放。

    

    随机梯度下降（SGD）的学习动力学被认为对训练模型的泛化性能有着重要影响。尽管在线（单遍）SGD如何精确优化总体风险的动力学已在广泛的高维问题中得到理解，但对于用于经验风险最小化的多遍SGD，类似的理解在很大程度上仍然缺失。在这项工作中，我们在样本量n与数据维度d成比例增长的高维区间内，为非凸多指标模型的多遍SGD动力学建立了渐近精确的刻画。我们考虑任意次线性批量大小κ ≍ n^α（其中α ∈ [0,1)）以及相应的“临界”学习率缩放，并证明SGD的逐坐标动力学具有一种新颖的连续时间缩放极限，该极限由一组动力学平均场（方程给出）……

    arXiv:2601.21093v3 Announce Type: replace-cross  Abstract: The learning dynamics of Stochastic Gradient Descent (SGD) are believed to play an important role in influencing the generalization properties of trained models. While the precise dynamics of how online (one-pass) SGD optimizes the population risk are now understood in a broad range of high-dimensional problems, a comparable understanding of multi-pass SGD for empirical risk minimization is still largely lacking.   In this work, we develop an asymptotically exact characterization of the dynamics of multi-pass SGD for a non-convex multi-index model, in the high-dimensional regime where sample size $n$ and data dimension $d$ increase proportionally. We consider any sub-linear batch size $\kappa \asymp n^\alpha$ with $\alpha \in [0,1)$ and a commensurate ``critical'' scaling of the learning rate, and show that the coordinate-wise dynamics of SGD admit a novel continuous-time scaling limit, given by a system of dynamical mean-field
    
[^53]: ML Compass：在AI模型部署中权衡能力、成本与合规性的导航罗盘

    ML Compass: Navigating Capability, Cost, and Compliance Trade-offs in AI Model Deployment

    [https://arxiv.org/abs/2512.23487](https://arxiv.org/abs/2512.23487)

    提出ML Compass约束优化框架，量化了基准能力排名与实际部署价值之间的“能力-部署鸿沟”（医疗场景中基准最优模型每万次查询少产生1,459条符合医生评估标准的回复），并在成本、预算与合规约束下将模型能力映射到特定情境的部署价值。

    

    公开基准测试按照模型在标准化任务上的能力对AI模型进行排名。而组织需要在自己的成本和合规要求下，选择能为其自身任务创造最大价值的模型。我们证明这两者可能存在显著差异，形成我们所谓的“能力-部署鸿沟”。在一个使用大语言模型的医疗健康应用中，我们将排名最高的基准模型与事后来看在每个情境中满足医生撰写评估标准成功率最高的模型进行比较。基准测试所选择的模型在每10,000次查询中，满足这些标准的回复减少了1,459条。当考虑成本因素时，这一鸿沟会进一步扩大。为了研究能力-部署鸿沟，我们开发了ML Compass，这是一个约束优化框架，将测量的模型能力与运营成本、预算和合规要求下的特定情境部署价值联系起来。该框架结合了理论与……

    arXiv:2512.23487v2 Announce Type: replace-cross  Abstract: Public benchmarks rank AI models by capability on standardized tasks. Organizations need to choose the model that creates the most value for their own tasks, under their own cost and compliance requirements. We show that the two can diverge substantially, creating what we call the "capability-deployment gap." In a healthcare application with large language models, we compare the top-ranked benchmark model with the model that, in hindsight, has the highest success rate in meeting physician-written evaluation criteria in each context. The benchmark choice yields 1,459 fewer responses meeting these criteria per 10,000 queries. The gap widens when cost is accounted for. To study the capability-deployment gap, we develop ML Compass, a constrained optimization framework linking measured capabilities to context-specific deployment value under operating costs, budgets, and compliance requirements. The framework combines theoretical and
    
[^54]: 具有理论保证的深度神经网络特征选择的非参数统计方法

    A Nonparametric Statistics Approach to Feature Selection in Deep Neural Networks with Theoretical Guarantees

    [https://arxiv.org/abs/2512.13565](https://arxiv.org/abs/2512.13565)

    本文提出一种基于非参数统计的特征选择方法，将深度神经网络重构为多指标模型并通过二阶Stein公式进行一步谱分解，从而在理论保证下实现特征选择一致性，并将神经网络所需的样本复杂度降至对数级别。

    

    本文研究了一般非参数设定下的特征选择问题：$\mathbb{E}(y|\boldsymbol{x}) = G(\boldsymbol{x}_{\mathcal{S}_0})$，其中 $\mathcal{S}_0$ 是活跃特征集合，$G$ 是满足温和条件的未知非线性函数。利用深度神经网络的万能逼近能力，我们首先解决了深度前馈网络中的特征选择问题，随后将理论保证扩展到一般的 Hölder 光滑函数。不同于通过非凸的基于梯度的优化来训练网络，我们将网络重新表述为多指标模型，并通过基于二阶 Stein 公式的一步谱分解来恢复 $\mathcal{S}_0$。当 $n = \Omega(p^{3/2})$ 时，该估计量对神经网络和 Hölder 光滑函数均实现了选择一致性，并且通过迭代筛选方法，将神经网络所需的样本量降低至 $n = \tilde{\Omega}(\log p)$。

    arXiv:2512.13565v2 Announce Type: replace-cross  Abstract: This paper studies feature selection in a general nonparametric setting: $\mathbb{E}(y|\boldsymbol{x}) = G(\boldsymbol{x}_{\mathcal{S}_0})$, where $\mathcal{S}_0$ is the active feature set and $G$ is an unknown nonlinear function satisfying mild conditions. Leveraging the universal approximation capability of deep neural networks, we first address feature selection in deep feed-forward networks and then extend the guarantees to general H\"older-smooth functions. Rather than training networks via nonconvex gradient-based optimization, we reformulate them as multi-index models and recover $\mathcal{S}_0$ through a one-step spectral decomposition via the second-order Stein's formula. This estimator achieves selection consistency for both neural networks and H\"older-smooth functions when $n = \Omega(p^{3/2})$, and reduces the sample size requirement for neural networks to $n = \tilde{\Omega}(\log p)$ via an iterative screening-and
    
[^55]: 基于高斯过程的多物种粒子系统相互作用规律的数据驱动学习：收敛理论与应用

    Data-driven Learning of Interaction Laws in Multispecies Particle Systems with Gaussian Processes: Convergence Theory and Applications

    [https://arxiv.org/abs/2511.02053](https://arxiv.org/abs/2511.02053)

    该论文提出了一个从轨迹数据中学习多物种相互作用粒子系统相互作用核的高斯过程非参数贝叶斯框架，并在算子理论框架下建立了可辨识性、定量的频率派误差界以及后验均值的收敛保证。

    

    我们开发了一个高斯过程框架，用于从轨迹数据中学习多物种相互作用粒子系统的相互作用核。这类系统为多尺度建模提供了一个典型的设定，其中简单的微观相互作用规则能够产生复杂的宏观行为。在多物种设定中，异质种群在物种内部和物种之间均存在相互作用，未知核的数量随之增加，并且必须能够容纳诸如捕食者-猎物动力学等非对称相互作用。我们在非参数贝叶斯框架下表述该学习问题，并运用算子理论框架将其分析为一个线性统计逆问题。我们的分析在强制性（coercivity）条件下建立了观测支撑集上的可辨识性，并在给定的源条件与采样假设下，为后验均值提供了定量的频率派误差界和收敛保证。数值实验在聚……

    arXiv:2511.02053v2 Announce Type: replace-cross  Abstract: We develop a Gaussian process framework for learning interaction kernels in multi-species interacting particle systems from trajectory data. Such systems provide a canonical setting for multiscale modeling, where simple microscopic interaction rules generate complex macroscopic behaviors. In the multi-species setting, heterogeneous populations interact both within and across species, the number of unknown kernels grows, and asymmetric interactions such as predator-prey dynamics must be accommodated. We formulate the learning problem in a nonparametric Bayesian setting and analyze it as a linear statistical inverse problem using an operator-theoretic framework. Our analysis establishes identifiability on the observed support under a coercivity condition and provides quantitative frequentist error bounds and convergence guarantees for the posterior mean under stated source and sampling assumptions. Numerical experiments in aggreg
    
[^56]: 基于相对密度比率的生成模型观测级评估

    Observation-level Evaluation of Generative Models via the Relative Density Ratio

    [https://arxiv.org/abs/2510.25507](https://arxiv.org/abs/2510.25507)

    该论文提出了一种基于相对密度比率的观测级生成模型评估方法，类似于回归模型中的残差诊断，能够替代传统汇总性指标，针对应用的具体特征提供更深入的下游诊断。

    

    来自生成模型的合成数据在商业和科学应用中的使用日益广泛。然而，如何有效评估生成模型的质量仍然是一个挑战。主流方法使用汇总性指标，例如真实样本与生成样本之间的经验距离或其他信息度量，来量化模型对真实数据生成机制的整体拟合不足程度，但这些指标通常无法提供对差异来源的更深入洞察。我们认为生成模型的评估应该在观测级别上进行，类似于残差诊断在经典回归模型评估中的使用方式。与使用汇总指标不同，这种观测级别的视角能够针对给定应用的相关特征进行详细的下游诊断。我们开发了一种基于相对密度比率的观测级诊断方法……

    arXiv:2510.25507v3 Announce Type: replace-cross  Abstract: Synthetic data from generative models are becoming ever more widely utilized in commercial and scientific applications. However, effectively assessing the quality of generative models remains a challenge. The predominant approach uses aggregate summary metrics such as empirical distances between real and generated samples or other information metric to quantify the overall lack of fit to the actual data generative mechanism, but these metrics in general do not provide deeper insights on the discrepancy. We argue that generative model assessment should be carried out at the observation level, in a similar fashion to how residual diagnostics have been used in assessing classical regression models. In constrast to using aggregate metrics, this observation-level perspective allows detailed downstream diagnostics tailored to the relevant features of the given application. We develop an observation-level diagnostic based on the relat
    
[^57]: Reinforce-Ada：非线性强化学习目标下的自适应采样框架

    Reinforce-Ada: An Adaptive Sampling Framework under Non-linear RL Objectives

    [https://arxiv.org/abs/2510.04996](https://arxiv.org/abs/2510.04996)

    该论文发现大语言模型强化学习中的信号坍塌源于均匀采样不足的统计问题而非模型固有限制，并提出自适应采样框架Reinforce-Ada，基于一族非线性RL目标按提示通过率动态分配采样预算，从而恢复有效梯度信号并持续提升数学推理性能。

    

    针对大型语言模型推理的强化学习常常受到信号坍塌问题的困扰：在均匀的小组采样方式下，困难提示往往会产生无信息量的“全部失败”或“全部成功”组，导致有用的梯度消失。我们证明这种失败在很大程度上是采样不足造成的统计假象，而非模型本身的固有限制。这表明采样预算应当根据各提示的通过率在其间进行自适应分配。我们通过一族非线性强化学习目标将这一思想形式化，该族目标诱导出难度感知的加权机制，并将先前的对数目标分析作为特例加以涵盖。基于这一视角，我们提出了Reinforce-Ada，它包含一个基于估计的变体和一个无模型的顺序变体，能够自适应地分配采样轨迹以恢复有信息量的信号。在多个模型和数学推理基准上，Reinforce-Ada 相较于标准方法持续取得改进。

    arXiv:2510.04996v4 Announce Type: replace-cross  Abstract: Reinforcement learning for large language model reasoning often suffers from signal collapse: under uniform small-group sampling, difficult prompts frequently produce uninformative all-fail or all-success groups, causing useful gradients to disappear. We show that this failure is largely a statistical artifact of undersampling rather than an inherent limitation of the model. This suggests that sampling budget should be allocated adaptively across prompts according to their pass rates. We formalize this idea through a family of non-linear RL objectives, which induce difficulty-aware weighting and recover prior log-objective analyses as a special case. Based on this view, we propose Reinforce-Ada, with an estimation-based variant and a model-free sequential variant that adaptively allocate rollouts to recover informative signals. Across multiple models and math reasoning benchmarks, Reinforce-Ada consistently improves over standa
    
[^58]: 弱物理信息神经网络用于流形上几何兼容的双曲守恒律

    Weak Physics Informed Neural Networks for Geometry Compatible Hyperbolic Conservation Laws on Manifolds

    [https://arxiv.org/abs/2505.19036](https://arxiv.org/abs/2505.19036)

    本文提出了一种弱物理信息神经网络（wPINN）框架，通过建立局部$L_1$-稳定性估计和收敛性分析，首次为流形上低正则性双曲守恒律的熵解提供了严格的近似保证。

    

    arXiv:2505.19036v3 公告类型：替换-交叉 摘要：物理信息神经网络（PINNs）提供了一种无网格方法，用于在复杂几何上求解高维偏微分方程，但其在流形上的理论基础仍然有限。此外，传统的PINN分析通常依赖于解的平滑性，而PINNs对于由非线性双曲方程产生的低正则性解可能表现不佳。在本文中，我们开发了一个弱PINN（wPINN）框架，用于近似黎曼流形$\mathcal{M}^d$上几何兼容的双曲守恒律的熵解。基于适定性理论，我们建立了一个局部$L_1$-稳定性估计，将局部熵残差转化为终端误差界，并引出了所提方法的严格收敛性分析。然后，我们推导了流形上时间依赖熵解的近似保证，揭示了近似误差如何在长时间范围内累积。

    arXiv:2505.19036v3 Announce Type: replace-cross  Abstract: Physics-informed neural networks (PINNs) provide a mesh-free approach to solving high-dimensional PDEs on complex geometries, but their theoretical foundations on manifolds remain limited. Moreover, conventional PINN analyses typically rely on solution smoothness, while PINNs may perform poorly for low-regularity solutions arising from nonlinear hyperbolic equations. In this paper, we develop a weak PINN (wPINN) framework for approximating entropy solutions of geometry-compatible hyperbolic conservation laws on Riemannian manifolds $\mathcal{M}^d$. Building on the well-posedness theory, we establish a localized $L_1$-stability estimate that converts localized entropy residuals into terminal error bounds and leads to a rigorous convergence analysis of the proposed method. We then derive approximation guarantees for time-dependent entropy solutions on manifolds, revealing how approximation errors accumulate over long time horizon
    
[^59]: 基于双重/去偏机器学习的脉冲响应函数半参数推断

    Semiparametric inference for impulse response functions using double/debiased machine learning

    [https://arxiv.org/abs/2411.10009](https://arxiv.org/abs/2411.10009)

    该论文将双重/去偏机器学习理论从独立同分布情形扩展到时间序列情形，提出了一个基于非参数关系的脉冲响应函数估计量，该估计量一致且以参数速率渐近正态，实现了时间序列动态因果效应的半参数推断。

    

    我们提出了一种针对脉冲响应函数的双重/去偏机器学习估计量，适用于所关注的时间序列随时间接受多个离散处理（这些处理可能对未来结果产生因果效应）的情形。所提出的估计量可以依赖处理变量与结果变量之间完全非参数的关系，从而为使用灵活的机器学习方法估计脉冲响应函数开辟了可能。为此，我们将双重机器学习理论从独立同分布（i.i.d.）情形扩展到时间序列情形，并证明所提出的估计量具有一致性，且以参数速率渐近正态分布，从而能够在时间序列环境下对动态效应进行半参数推断。通过在存在序列相关性的情形下应用该估计量学习脉冲响应函数，其性质在有限样本中得到了数值验证。

    arXiv:2411.10009v3 Announce Type: replace  Abstract: We introduce a double/debiased machine learning estimator for the impulse response function in settings where a time series of interest is subjected to multiple discrete treatments, assigned over time, which can have a causal effect on future outcomes. The proposed estimator can rely on fully nonparametric relations between treatment and outcome variables, opening up the possibility to use flexible machine learning approaches to estimate impulse response functions. To this end, we extend the theory of double machine learning from an i.i.d. to a time series setting and show that the proposed estimator is consistent and asymptotically normally distributed at the parametric rate, allowing for semiparametric inference for dynamic effects in a time series setting. The properties of the estimator are validated numerically in finite samples by applying it to learn the impulse response function in the presence of serial dependence in both th
    
[^60]: DeepLINK-T：基于敲伪与LSTM的时间序列数据深度学习推断及其在宏基因组数据中的应用

    DeepLINK-T: deep learning inference for time series data using knockoffs and LSTM with applications to metagenomic data

    [https://arxiv.org/abs/2404.04317](https://arxiv.org/abs/2404.04317)

    DeepLINK-T将LSTM深度学习模型与敲伪变量选择方法相结合，为存在序列相关和非线性关系的高维纵向数据提供了具有FDR控制保证的变量选择推断框架，并应用于宏基因组数据。

    

    高维纵向数据在观测值存在序列相关且特征—响应关系为非线性时，给变量选择带来了挑战。我们提出了面向时间序列数据的深度学习敲伪推断方法DeepLINK-T，该方法结合了LSTM自编码器（或堆叠LSTM敲伪生成器）、LSTM预测网络以及基于敲伪的特征选择。序列相关与特征间相关通过时间潜在因子结构来刻画。在给定的对称性条件下，oracle敲伪可通过knockoff+规则实现有限样本的假发现率（FDR）控制，并通过普通敲伪规则实现修正FDR（mFDR）控制。对于由LSTM经验生成的敲伪变量，相应的渐近保证则依赖于耦合、统计量稳定性以及阈值边界等假设条件，包括重构因子分量的精度和拟合残差分布规律的准确性。（摘要在此处被截断）

    arXiv:2404.04317v2 Announce Type: replace-cross  Abstract: High-dimensional longitudinal data poses challenges for variable selection when observations are serially dependent and feature--response relationships are nonlinear. We propose Deep Learning Inference using Knockoffs for Time series data (DeepLINK-T), which combines an LSTM autoencoder or stacked LSTM knockoff generator, an LSTM prediction network, and knockoff-based feature selection. Serial and cross-feature dependence is represented through a temporal latent factor structure. Under the stated symmetry conditions, the oracle knockoffs provides finite-sample false discovery rate (FDR) control with knockoff+ and modified FDR (mFDR) control with the ordinary knockoff rule. For empirical LSTM-generated knockoffs, the corresponding asymptotic guarantees are conditional on coupling, statistic-stability, and threshold-boundary assumptions, including accuracy of the reconstructed factor component and fitted residual law. The princip
    
[^61]: 贝叶斯最优算法在频率派最佳臂识别中的次优性能

    Suboptimal Performance of the Bayes Optimal Algorithm in Frequentist Best Arm Identification

    [https://arxiv.org/abs/2202.05193](https://arxiv.org/abs/2202.05193)

    本文证明了在固定预算最佳臂识别问题中，最小化贝叶斯简单遗憾的贝叶斯最优算法在某些参数设置下无法实现简单遗憾的指数级下降，这与贝叶斯和频率派方法渐近等价的传统观点形成对比。

    

    我们考虑奖励服从正态分布的固定预算最佳臂识别问题。在这个问题中，预测者被给予 $K$ 个臂（或处理方案）和 $T$ 个时间步。预测者试图通过使用算法进行的自适应实验，找到均值最大的臂。算法的性能通过“简单遗憾”来评估，该指标反映了所估计的最佳臂的质量。虽然频率派简单遗憾可以相对于 $T$ 呈指数级下降，但贝叶斯简单遗憾只能呈多项式级下降。本文证明了最小化贝叶斯简单遗憾的贝叶斯最优算法在某些参数设置下并不能实现简单遗憾的指数级下降。这与许多表明贝叶斯方法和频率派方法在固定抽样机制下渐近等价的研究结果形成了鲜明对比。

    arXiv:2202.05193v4 Announce Type: replace-cross  Abstract: We consider the fixed-budget best arm identification problem with rewards following normal distributions. In this problem, the forecaster is given $K$ arms (or treatments) and $T$ time steps. The forecaster attempts to find the arm with the largest mean, via an adaptive experiment conducted using an algorithm. The algorithm's performance is evaluated by ``simple regret'', reflecting the quality of the estimated best arm. While frequentist simple regret can decrease exponentially with respect to $T$, Bayesian simple regret decreases polynomially. This paper demonstrates that the Bayes optimal algorithm, which minimizes the Bayesian simple regret, does not yield an exponential decrease in simple regret under certain parameter settings. This contrasts with the numerous findings that suggest the asymptotic equivalence of Bayesian and frequentist approaches in fixed sampling regimes. Although the Bayes optimal algorithm is formulate
    
[^62]: 一种融合估计和规划实现探索的最大化目标函数的在线强化学习方法

    One Objective to Rule Them All: A Maximization Objective Fusing Estimation and Planning for Exploration. (arXiv:2305.18258v1 [cs.LG])

    [http://arxiv.org/abs/2305.18258](http://arxiv.org/abs/2305.18258)

    提出一种在线强化学习方法Maximize to Explore (MEX)，只需优化一个无约束的目标函数，自动平衡探索和利用，实现次线性遗憾。

    

    在在线强化学习中，平衡探索和利用对于以有效的方式找到最优策略至关重要。为了实现这一目标，现有的在线强化学习算法通常包括三个组成部分：估计、规划和探索。然而，为了应对通用函数逼近器，在大多数情况下都需要使用不切实际的算法组件来激励探索，例如数据相关的级别集内优化或繁琐的采样过程。为了解决这一挑战，我们提出了一种易于实现的强化学习框架，称为Maximize to Explore (MEX) ，它只需要无约束地优化一个集成了估计和规划组件的单一目标函数，同时自动平衡探索和利用。理论上，我们证明了对于马尔可夫决策过程的通用函数逼近，MEX实现了一个次线性的遗憾，进一步：

    In online reinforcement learning (online RL), balancing exploration and exploitation is crucial for finding an optimal policy in a sample-efficient way. To achieve this, existing sample-efficient online RL algorithms typically consist of three components: estimation, planning, and exploration. However, in order to cope with general function approximators, most of them involve impractical algorithmic components to incentivize exploration, such as optimization within data-dependent level-sets or complicated sampling procedures. To address this challenge, we propose an easy-to-implement RL framework called \textit{Maximize to Explore} (\texttt{MEX}), which only needs to optimize \emph{unconstrainedly} a single objective that integrates the estimation and planning components while balancing exploration and exploitation automatically. Theoretically, we prove that \texttt{MEX} achieves a sublinear regret with general function approximations for Markov decision processes (MDP) and is further 
    

