# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [DexNDF: Object-Aware Geometric Dexterous Hand Priors](https://arxiv.org/abs/2612.06306) | DexNDF提出了一种跨具身、物体感知的几何神经距离场，通过TorusHand表示旋转关节并借助能量模型将距离场梯度与黎曼分数相联系，同时利用轻量级运动学适配器实现对未见灵巧手的零样本泛化。 |
| [^2] | [Interaction and Minimax Rates in Differentially Private Vertical Federated Linear Regression](https://arxiv.org/abs/2612.06230) | 该论文在记录级差分隐私下为垂直联邦线性回归建立了极小极大风险界，证明了非交互式协议在所有样本量下均在对数因子内达到最优速率，并刻画了交互式协议何时能带来额外收益。 |
| [^3] | [Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning](https://arxiv.org/abs/2612.06223) | 首次系统研究了JEPA预训练的缩放定律，在5.5M至1.01B参数规模和约17万小时视频数据上推导出LeVJEPA的缩放规律，并证明测试损失与图像识别、视频理解、机器人操作等下游任务性能强相关。 |
| [^4] | [TEMPLE: Coarse and Uniform Local Linear Embeddings of Persistence Measures, and Which Windows Detect a Difference](https://arxiv.org/abs/2612.06154) | 该论文提出TEMPLE——持久性度量的一种粗糙且一致的局部线性嵌入方法，可定位两个持久图总体之间的差异出现在哪些尺度的窗口中，并为切片Wasserstein距离给出了精确上界常数 $4\sqrt{2}/\pi$。 |
| [^5] | [MMD-DRO Bridges Distributional and Contamination Robustness](https://arxiv.org/abs/2612.06064) | 该论文证明只需用一个显式的、依赖于具体设置的常数放大半径，单一的 MMD-DRO 公式即可同时应对多种数据污染模型与分布偏移，并给出了理论最优的超额风险界。 |
| [^6] | [A unified pairwise distribution matching framework for graph domain adaptation under structure shift](https://arxiv.org/abs/2612.06033) | 提出了一个统一的成对分布匹配框架来缓解图域自适应中的条件结构偏移问题，该框架将现有方法统一为矩匹配形式，并提出了一种基于相连节点对上校准概率预测器的全新似然方法。 |
| [^7] | [Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs](https://arxiv.org/abs/2612.06029) | 提出GRID，一种无需训练的采样器，利用无参数的有效电阻度量聚合被掩码位置之间的直接和间接路径，突破现有方法仅考虑单跳关系的局限，提升掩码扩散大语言模型的解码质量，并引入Dep-Bench基准来评估采样器在多跳图结构上的性能。 |
| [^8] | [On the role of Learning Rate in a Mixture-of-Experts ResNets](https://arxiv.org/abs/2612.05919) | 该研究发现较大的学习率能诱导专家混合ResNets模型的路由独立性，从而提升模型的泛化能力与鲁棒性，尤其在分布偏移场景下效果显著。 |
| [^9] | [When Does Separable Structure Pay? Restriction Cost and a Predicted Crossing Size in Noise-Weighted Reconstruction](https://arxiv.org/abs/2612.05764) | 该论文在噪声白化多通道脉冲重构中，将可分离（通道×时间乘积）子空间相对于无限制子空间的风险差距精确分解为近似代价与两个估计项，给出可在拟合前计算的代价下界，并推导出预测乘积子空间在小训练规模下更优的交叉规模 N*。 |
| [^10] | [The optimal rates of sequential testing and bandit identification](https://arxiv.org/abs/2612.05673) | 本文证明极小极大常数（尤其是双极速率 $d_\star$）是序贯统计的核心刻画量：它既是任意 e-过程在停止时刻对数期望的上界、复合原假设 Stein 引理的指数，也决定了多臂老虎机最佳臂识别的最优速率。 |
| [^11] | [Unimodal, Calibrated, and Order-Aware: A Deep Architecture for Reliable Ordinal Regression](https://arxiv.org/abs/2612.05653) | 该论文提出 UnicornNet，首次在序数回归中同时实现顺序感知、良好的概率校准与保证输出分布单峰性这三大关键特性。 |
| [^12] | [Tensor Train Importance Sampling for Unbiased Estimation of Rare Event Probabilities for Stochastic Reaction Networks](https://arxiv.org/abs/2612.05598) | 该论文将稀有事件估计的方差缩减转化为随机最优控制问题，借助Kolmogorov后向方程与低秩张量列车近似构建近乎最优的重要性采样倾向速率，在保证估计量无偏的前提下高效估计随机反应网络的稀有事件概率。 |
| [^13] | [Diffusion Representation Learning for Semi-Supervised Nonparametric Estimation and Inference](https://arxiv.org/abs/2612.05571) | 提出一种半监督扩散表示学习框架，将表示学习与条件响应建模分离，并建立了非渐近误差界，支持条件均值、分布与分位数估计以及预测区间构建。 |
| [^14] | [Online Active Testing: Adaptive Importance Sampling for Unbiased Risk Estimation in Data Streams](https://arxiv.org/abs/2612.05567) | 提出在线主动测试（OAT）框架，通过自适应重要性采样在无法存储数据的流式环境中实现无偏的模型风险在线估计，并建立了偏差界与一致性等新理论保证。 |
| [^15] | [Minimax-Optimal Kernel Two-sample Testing in Sub-quadratic Time](https://arxiv.org/abs/2612.05470) | 该论文提出了一种亚二次时间的近似MMD两样本检验方法，借助快速核密度估计与指数收敛梯形法则将全对核求和转化为树状数组前缀和查询，在最少的分布假设下实现极小化极大率最优的检验功效。 |
| [^16] | [Improving Randomized Smoothing Certificates Through Guiding Diffusion-based Denoisers](https://arxiv.org/abs/2612.05402) | 本文提出熵引导的扩散去噪平滑方法，利用分类器信息引导扩散去噪过程，在不指定目标类别的情况下提升随机平滑的认证鲁棒性证书。 |
| [^17] | [Mean-Reverting Neural Controlled Stochastic Differential Equations for Financial Volatility Forecasting](https://arxiv.org/abs/2612.05357) | 提出均值回归神经控制随机微分方程（ReC-SDE），通过将潜在漂移分解为可学习的均值回归项与观测路径控制的神经项，并引入方差增强扩散机制的异方差扩展（HReC-SDE），实现对金融波动率的高精度预测。 |
| [^18] | [LLMDP-U: Compiling LLM Reasoning into Persistent Time-Series Anomaly Detectors](https://arxiv.org/abs/2612.05082) | LLMDP-U创新性地让LLM充当“检测器编译器”，根据时间序列统计画像生成并验证专属的Python异常评分程序，程序脱离LLM即可持久运行，在TSB-AD-U Eval-350上取得排行榜第三的成绩。 |
| [^19] | [A Rate-Adaptive Estimator using External Data](https://arxiv.org/abs/2612.05030) | 本文提出了一种名为RAVE的速率自适应估计器，通过非常规加权方案融合内外部数据构建的估计器，使收敛速度能够根据外部信息的质量自适应调整，在外部信息足够准确时实现更快的收敛速率。 |
| [^20] | [A Survey of Large Language Model Quantization: Representation, Optimization, System, Evaluation, Application and Frontier](https://arxiv.org/abs/2612.04985) | 本综述提出一个统一的面向设计的框架，从表示、优化和系统三个互补视角系统刻画了大语言模型量化的设计空间，以在模型质量与资源效率之间取得平衡。 |
| [^21] | [Agent Memory Scaling Laws for Verified Trainium Kernel Generation](https://arxiv.org/abs/2612.04978) | 该论文以经验证的Trainium内核生成为测试平台，发现智能体的搜索成本随任务相关的上下文课程规模呈近似幂律缩放规律。 |
| [^22] | [Finite-Sample Valid and Asymptotically Efficient Simulation-Based Inference](https://arxiv.org/abs/2612.04938) | 该论文提出投影马氏统计量和惩罚沃尔德统计量，在保持有限样本有效性的同时，使基于模拟的推断的置信区域达到渐近最小规模，尤其适用于差分隐私下似然函数难解的数据分析。 |
| [^23] | [A general Bayesian two-stage rating system for inferring teams and individuals from paired comparisons](https://arxiv.org/abs/2612.04891) | 该论文提出了一种通用贝叶斯两阶段评分框架，第一阶段利用 Elo、Glicko、TrueSkill 等评分方法估计团队技能，第二阶段通过简单的团队-个人关系推断个人技能，从而将评分系统有效扩展到多队伍游戏场景。 |
| [^24] | [Low Frequencies Are the Key: Spectral Graphon Estimation](https://arxiv.org/abs/2612.04772) | 该论文提出谱图元估计方法，利用DFT和DCT变换以及通过优化谱粗糙度和系数相干性推断的节点排序，使不同大小的图无需建立节点对应关系即可通过低频谱表示进行比较和图元估计，并可扩展到图分类任务。 |
| [^25] | [Rationality-Agnostic Reinforcement Learning for Quantal Stackelberg Equilibrium: Minimax Regret and Adaptation](https://arxiv.org/abs/2612.04752) | 该论文提出了一种无需已知跟随者理性程度及其上界的理性无关强化学习算法，在量子Stackelberg马尔可夫博弈中实现了极小极大最优的遗憾速率 Õ(dH^{3/2}√T)，并刻画了理性未知带来的显式额外代价。 |
| [^26] | [Global Design Flood Curves with Uncertainty from a Density Neural Network Trained on Flood Records](https://arxiv.org/abs/2612.04563) | 该论文提出一种直接在原始洪水观测记录上训练的密度神经网络，结合随机效应边际似然训练框架，在全球27,383个观测站的111万年最大洪水数据上学习，可为无观测河流生成带不确定性估计的log-Pearson III型设计洪水曲线。 |
| [^27] | [EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference](https://arxiv.org/abs/2612.04473) | 提出了首个认知型表格基础模型 EpICL，通过扭曲的 Student-t 过程头与隐变量模型对完整后验分布进行建模，从而能够给出可信区间并将认知不确定性与偶然不确定性分离开来。 |
| [^28] | [LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization](https://arxiv.org/abs/2612.04462) | 该论文提出LOCAL方法，通过解析地消去状态相关偏移（SDO）并仅回归与策略相关的相对logit变化，使策略优化在函数逼近下保持局部Fisher几何，从而实现可扩展的策略优化。 |
| [^29] | [A Bayesian Learning-to-Rank Pipeline for Narrative-Based Data Envelopment Analysis](https://arxiv.org/abs/2612.04450) | 本文提出了一个贝叶斯学习排序框架，将非结构化叙述文本转化为具有不确定性感知的量化绩效指标，并通过Wasserstein分布鲁棒的数据包络分析将其整合到效率评估中。 |
| [^30] | [Understanding the Effects of Hyper-Connections on Self-Attention Dynamics: A Bifurcation Analysis](https://arxiv.org/abs/2612.04435) | 本文通过推导带超连接的自注意力的连续深度ODE极限并运用分岔理论，严格揭示了超连接的可学习参数如何通过控制零不动点的双曲性决定词元表示的坍缩、发散或收敛，并给出单流情形下的闭式临界阈值。 |
| [^31] | [MORS: Metric-ORthogonal Sparse Factorization for Loss-Aware LLM Compression](https://arxiv.org/abs/2612.04379) | 提出MORS框架，将二阶Fisher曲率信息融入稀疏字典学习，实现损失感知的大语言模型压缩，在多种模型和压缩比下均优于SVD基线方法。 |
| [^32] | [Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation](https://arxiv.org/abs/2612.04210) | 该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。 |
| [^33] | [A Law of Robustness for Log-Concave Covariates](https://arxiv.org/abs/2611.03653) | 本文将鲁棒性定律对协变量分布的要求从高斯集中性放宽至指数集中性，证明对数凹协变量在参数网络复杂度 Q ≤ 61n 时同样满足 √(nd/p) 的 Lipschitz 下界，并刻画了 Q ≥ n 时出现的 √(n/Q) 额外损失因子。 |
| [^34] | [Approximation Families and the Statistical Efficiency of Denoising Score Matching](https://arxiv.org/abs/2610.36205) | 该论文证明了在 Ornstein-Uhlenbeck 流下对非高斯分布进行多项式得分匹配时，得分估计方差会沿多项式次数的某个子序列指数增长，且通过扩散半群平均损失（OISM）虽能降低每一固定次数的方差，却无法在足够小的时间消除这种指数不稳定性。 |
| [^35] | [MAEM: Mitigating Recency Bias via a Replay-Free, Capacity-Controlled Dynamic Mixture of Experts for Class-Incremental Graph Learning](https://arxiv.org/abs/2610.20238) | 提出MAEM框架，通过为每个新会话训练并冻结专用专家、以无重放且容量受控的动态专家混合方式进行路由，从而在无需任务标识的情况下缓解类增量图学习中的近期偏差与灾难性遗忘。 |
| [^36] | [Principal Component Regression Dominates all Monotone Spectral Filters for Linear Regression](https://arxiv.org/abs/2609.39440) | 本文证明经过最优调参的主成分回归（PCR）在逐实例有限样本风险意义下优于包括梯度下降和岭回归在内的所有单调谱滤波器，从而在单调滤波器类中达到最优且可容许。 |
| [^37] | [Improved Analysis for Hessian-free High-resolution Monte Carlo Sampling](https://arxiv.org/abs/2608.25052) | 本文为无海森矩阵高分辨率动力学提供了改进的显式收缩率和非渐近收敛分析，在非凸势下优于欠阻尼朗之万方法。 |
| [^38] | [A Mean-Field Framework for Inference-Time Distributional Control of Diffusion Models](https://arxiv.org/abs/2608.08770) | 该论文提出了一个平均场框架，为扩散模型在推理阶段依据分布层面奖励进行分布控制提供了有理论保证的方法。 |
| [^39] | [Structured Dimension-Matching Variational Transdimensional Inference](https://arxiv.org/abs/2608.05607) | 该论文提出了SM-VTI方法，通过构建树直接在模型特定空间中定义联合近似，结合可逆映射、条件流与局部归一化概率，实现了比CoSMIC更灵活的跨维贝叶斯变分推断，并支持精确枚举或随机路径采样的反向KL训练。 |
| [^40] | [Calibrated Bayesian Inference for Stochastic Intervention Effects](https://arxiv.org/abs/2608.02924) | 本文提出一种无需改变先验或拟合算法的简单后处理校正方法，使非参数贝叶斯方法对光滑随机干预效应的推断满足半参数Bernstein-von Mises定理，从而获得渐近有效且频率派覆盖率渐近正确的可信区间。 |
| [^41] | [Strategic Feature Selection](https://arxiv.org/abs/2606.18867) | 该论文开创了对“通过特征选择实现策略性分类”及其与岭正则化交互作用的形式化研究，主要发现是仅依据特征的可操纵性来排除单个特征通常是次优的。 |
| [^42] | [Wasserstein random variables: Statistical analysis for optimal transport](https://arxiv.org/abs/2605.21365) | 该论文提出了Wasserstein随机变量的统计框架，通过在随机测度的Wasserstein空间上引入 $L^2$ 结构并将其提升至黎曼几何层面，将最优传输理论扩展至统计不确定性场景，并自然推广了随机梯度流动力学。 |
| [^43] | [MaxSketch: Robust Distinct Counting in Streams via Random Projections](https://arxiv.org/abs/2605.15571) | 提出基于随机高斯投影的最大线性概要 MaxSketch，利用学习型表示中的几何结构，在噪声流数据的鲁棒基数估计问题上大幅改进了内存消耗，突破了此前 Õ(√n/ε) 字内存的理论限制。 |
| [^44] | [Self-Regularized Learning Methods](https://arxiv.org/abs/2603.17160) | 本文提出了“自正则化”这一通用分析框架，无需显式正则化即可刻画梯度下降、镜像下降和邻近点等算法的隐式复杂度控制机制，并证明只需算法满足自正则化性质即可获得极小极大最优的统计收敛速率。 |
| [^45] | [Staircase Mechanisms: Optimal Additive Noise for Differential Privacy in Any Dimension](https://arxiv.org/abs/2601.14597) | 该论文证明了对于任意维度和任何范数单调代价函数，阶梯机制在所有满足相同隐私保证的与查询无关的加性机制中是最优的，并通过凸重排理论与受控理论将高维噪声优化问题几何化归约为极值点恰为阶梯密度的一维径向对称凸密度族问题。 |
| [^46] | [Projection-based filtering in high dimensions via score-based diffusions](https://arxiv.org/abs/2510.23197) | 该论文的核心贡献是提出了一种基于分数匹配扩散模型的方法来估计观测值向低维流形的度量投影，从而在高维空间中实现对潜在信号的去噪与滤波。 |
| [^47] | [Kernel-Based Nonparametric Tests For Shape Constraints](https://arxiv.org/abs/2510.16745) | 本文提出基于核方法的非参数检验，在只能从带噪声且可能间接的收益观测中推断函数的情形下检验单调性与凸性形状约束，并在弱相依条件下给出有限样本界与联合单侧Wald检验。 |
| [^48] | [Interpretable Network-assisted Random Forest+](https://arxiv.org/abs/2509.15611) | 本文提出了一种基于随机森林泛化（RF+）的可解释网络辅助模型族，在实现极具竞争力的预测精度的同时，通过直接从模型参数和结构推导出的内在可解释性度量，弥合了网络辅助预测中预测性能与可解释性之间的差距。 |
| [^49] | [Dependency Network-Based Portfolio Design: A Theoretical and Empirical Assessment of Pairwise GFEVD](https://arxiv.org/abs/2507.20039) | 本研究从理论和实证两方面系统评估了成对GFEVD网络相较于皮尔逊相关网络在股票组合选择中的价值，建立了最小生成树等价性与稳定性条件，并发现尽管网络结构逐周变化，所选股票组合仍具有较高的稳定性。 |
| [^50] | [Generalization Bounds and Stopping Rules for Learning with Adaptively Selected Data](https://arxiv.org/abs/2505.07367) | 本文利用覆盖数和Wasserstein模糊集为自适应选择训练数据的学习方法（如主动学习、半监督学习、老虎机和提升方法）证明了不依赖自适应数据分布假设的通用泛化界，并据此提出了任意时刻有效的停止规则以保证算法的样本外性能。 |
| [^51] | [Energy-based Epistemic Uncertainty for Graph Neural Networks](https://arxiv.org/abs/2406.04043) | 该论文提出GEBM——一种基于能量的后验方法，通过聚合图扩散产生的不同结构层级上的能量来量化图神经网络的认知不确定性，并提供证据性解释以显著提升预测鲁棒性，可适用于任意预训练GNN。 |

# 详细

[^1]: DexNDF：物体感知的几何灵巧手先验

    DexNDF: Object-Aware Geometric Dexterous Hand Priors

    [https://arxiv.org/abs/2612.06306](https://arxiv.org/abs/2612.06306)

    DexNDF提出了一种跨具身、物体感知的几何神经距离场，通过TorusHand表示旋转关节并借助能量模型将距离场梯度与黎曼分数相联系，同时利用轻量级运动学适配器实现对未见灵巧手的零样本泛化。

    

    学习灵巧操作先验需要从稀疏的演示数据中建模依赖于物体的机器人手配置空间。我们提出了DexNDF，一个跨具身、物体感知的几何神经距离场。我们通过TorusHand在圆的乘积上表示旋转关节。通过具身特定的嵌入、物体感知的抓取池化以及负采样，我们学习到一个共享的条件场，该场被表述为一个能量模型，将距离场梯度与黎曼分数联系起来，从而在距离回归之外提供分数方向监督。我们新颖的随机退火测地线投影统一了去噪与采样。为了实现对未见过的手进行零样本泛化，我们仅使用运动学对应关系训练一个轻量级适配器，无需目标手的交互数据。在六个训练具身和一个未见过的手上，我们展示了去噪和操作性能的提升。

    arXiv:2612.06306v1 Announce Type: cross  Abstract: Learning dexterous manipulation priors requires modeling object-dependent robot-hand configuration spaces from sparse demonstrations. We introduce DexNDF, a cross-embodiment, object-aware geometric neural distance field. We represent revolute joints on a product of circles via our TorusHand. Through embodiment-specific embeddings, object-aware grasp pooling, and negative sampling, we learn a shared conditional field, which is formulated as an energy-based model, that connects distance-field gradients to the Riemannian score, yielding a score direction supervision alongside distance regression. Our novel stochastic tempered geodesic projection unifies denoising and sampling. To zero-shot generalize to unseen hands, we train only a lightweight adapter using kinematic correspondences, requiring no target-hand interaction data. Over six training embodiments and one unseen hand, we demonstrate improved denoising and manipulation performance
    
[^2]: 差分隐私垂直联邦线性回归中的交互与极小极大速率

    Interaction and Minimax Rates in Differentially Private Vertical Federated Linear Regression

    [https://arxiv.org/abs/2612.06230](https://arxiv.org/abs/2612.06230)

    该论文在记录级差分隐私下为垂直联邦线性回归建立了极小极大风险界，证明了非交互式协议在所有样本量下均在对数因子内达到最优速率，并刻画了交互式协议何时能带来额外收益。

    

    我们研究垂直联邦线性回归问题：其中一个服务器持有响应变量和一个协变量块，而第二个服务器持有相同个体的互补协变量。我们在记录级差分隐私下开发了估计器并给出极小极大风险界，允许两台服务器拥有不同的块维度和隐私预算。所提出的估计器仅发布梯度更新所需的跨块矩量，从而避免了对完整交叉协方差矩阵的估计。我们比较了非交互式协议与每轮使用新鲜样本块的两消息交互式协议。对于非交互式协议，其上下界在每个样本量下均在对数因子范围内匹配。对于交互式协议，我们给出了在任意样本量下均成立的上界，并指出了这些上界在对数因子范围内达到匹配所需的维度、预算和样本量条件。在维度与预算平衡的情况下，交互……（原文摘要在此处截断）

    arXiv:2612.06230v1 Announce Type: cross  Abstract: We study vertical federated linear regression in which one server holds the response and a covariate block, while a second server holds complementary covariates for the same individuals. We develop estimators and minimax risk bounds under record-level differential privacy, allowing the servers to have different block dimensions and privacy budgets. The estimators release only the cross-block moments needed for gradient updates, avoiding estimation of the full cross-covariance matrix. We compare non-interactive and two-message interactive protocols that use a fresh sample block in each round. For non-interactive protocols, the upper and lower bounds match up to logarithmic factors at every sample size. For interactive protocols, we give upper bounds valid at every sample size and identify the dimensions, budgets, and sample sizes for which the bounds also match up to logarithmic factors. With balanced dimensions and budgets, interaction
    
[^3]: 端到端LeVJEPA预训练的缩放定律：计算与数据高效的表征学习

    Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning

    [https://arxiv.org/abs/2612.06223](https://arxiv.org/abs/2612.06223)

    首次系统研究了JEPA预训练的缩放定律，在5.5M至1.01B参数规模和约17万小时视频数据上推导出LeVJEPA的缩放规律，并证明测试损失与图像识别、视频理解、机器人操作等下游任务性能强相关。

    

    arXiv:2612.06223v1 公告类型： cross 摘要：联合嵌入预测架构（JEPA）是一种新的机器学习范式，它在表征空间而非输入空间中进行学习和预测，因此因其在视觉和机器人领域的应用前景而受到广泛关注。然而，迄今为止，尚无系统性研究探讨JEPA预训练如何随规模扩展。在本工作中，我们研究了一个视频JEPA模型——LeVJEPA，并推导了其在约170,000小时视频数据上预训练的、参数量从5.5M到1.01B的编码器的缩放定律。我们建立了一个训练至收敛的经验缩放定律，以及一套反映当前实践的实验协议——由于可用数据量有限，需要对数据混合进行多轮训练。我们表明，随着规模的变化，测试损失与涵盖图像识别、视频理解和机器人操作等多种下游任务的性能具有很强的相关性，表明测试损失的降低可以预测……（原文摘要在此处截断）

    arXiv:2612.06223v1 Announce Type: cross  Abstract: The Joint-Embedding Predictive Architecture (JEPA) is a new paradigm of machine learning that learns and predicts in representation space rather than input space, and has thus received wide interest due to its promise in vision and robotics. However, until now, there has been no systematic study of how JEPA pretraining scales. In this work, we study a video JEPA model, LeVJEPA, and derive its scaling laws for encoders of 5.5M--1.01B parameters pretrained on approximately 170,000 hours of video data. We establish an empirical scaling law for training to convergence, a protocol that reflects the current practice of training for more than one pass over data mixtures due to the limited amount of available data. We show that the test loss correlates strongly with downstream performance on tasks across image recognition, video understanding, and robotic manipulation as a function of scale, indicating that the reduction in test loss predicted
    
[^4]: TEMPLE：持久性度量的粗糙且一致的局部线性嵌入，以及哪些窗口能检测到差异

    TEMPLE: Coarse and Uniform Local Linear Embeddings of Persistence Measures, and Which Windows Detect a Difference

    [https://arxiv.org/abs/2612.06154](https://arxiv.org/abs/2612.06154)

    该论文提出TEMPLE——持久性度量的一种粗糙且一致的局部线性嵌入方法，可定位两个持久图总体之间的差异出现在哪些尺度的窗口中，并为切片Wasserstein距离给出了精确上界常数 $4\sqrt{2}/\pi$。

    

    arXiv:2612.06154v1 公告类型：cross 摘要：当两个持久图总体存在差异时，它们在哪里不同？在宇宙学晕表中，大部分差异存在于数以千计的短寿命特征的集体行为中。总体是通过其平均度量进行比较的，因此我们需要既线性（从而与平均运算可交换）又局部（每个坐标仅读取出生-死亡平面的有界窗口）的坐标。我们研究通过窗口读取平面的持久性度量的线性嵌入；其上界度规是点质量上的Lipschitz常数，其下界度规是在差异尺度附近由窗口合成最优传输势的代价。全局半平面给出切片Wasserstein距离，我们为其补充了精确的上界常数 $4\sqrt{2}/\pi$。在Whitney型覆盖上取每个二进制半径的局部帽形函数，得到TEMPLE——一种对每个 $p$-Wasserstein 距离而言既粗糙又一致的嵌入：在最多含 $n$ 个点的图上……

    arXiv:2612.06154v1 Announce Type: cross  Abstract: When two populations of persistence diagrams differ, where do they differ? In cosmological halo catalogs much of the difference lies in the collective behavior of thousands of short-lived features. Populations are compared through their mean measures, so we want coordinates that are linear, hence commute with averaging, and local: each reads a bounded window of the birth-death plane. We study linear embeddings of persistence measures that read the plane through windows; their upper gauge is the Lipschitz constant on point masses and their lower gauge the cost of synthesizing optimal transport potentials from windows near the scale of the difference. Global half-planes give the sliced Wasserstein distance, for which we add the sharp upper constant $4\sqrt2/\pi$. Local capped hats of every dyadic radius on a Whitney-type cover give TEMPLE, a coarse and uniform embedding for every $p$-Wasserstein distance: on diagrams with at most $n$ poi
    
[^5]: MMD-DRO 弥合分布鲁棒性与污染鲁棒性

    MMD-DRO Bridges Distributional and Contamination Robustness

    [https://arxiv.org/abs/2612.06064](https://arxiv.org/abs/2612.06064)

    该论文证明只需用一个显式的、依赖于具体设置的常数放大半径，单一的 MMD-DRO 公式即可同时应对多种数据污染模型与分布偏移，并给出了理论最优的超额风险界。

    

    分布鲁棒优化（DRO）能够缓解训练与测试之间的分布偏移，但其对被污染的训练数据可能高度敏感。现有缓解该问题的方法需要针对特定的污染模型与分布偏移的组合来定制 DRO，且往往对半径选择缺乏指导。我们重新审视了最大均值差异（MMD）DRO，并证明只要将半径通过一个显式的、依赖于具体设置的常数进行放大，单一公式即可同时在广泛的污染模型和分布偏移下提供鲁棒性。我们的主要结果是一个超额风险上界，涵盖了 Huber 污染和对抗性污染，以及基于差异的偏移、协变量偏移和密度带偏移。我们还通过极小极大下界证明，在最坏情况下对样本量、污染水平和 MMD 偏移幅度的依赖关系通常无法进一步改进。

    arXiv:2612.06064v1 Announce Type: cross  Abstract: Distributionally Robust Optimisation (DRO) mitigates train-test distribution shift, but can be highly sensitive to corrupted training data. Existing approaches to mitigate this issue require tailoring DRO to a particular pair of contamination model and distribution shift, and often offer little guidance on radius selection. We revisit Maximum Mean Discrepancy (MMD) DRO and show that a single formulation suffices to provide simultaneous robustness across a wide range of contamination models and distribution shifts, provided its radius is inflated by an explicit setting-dependent constant. Our main result is an excess-risk bound covering Huber and adversarial contamination together with discrepancy-based, covariate and density-band shifts. We further show via a minimax lower bound that the worst-case dependence on sample size, contamination level and MMD shift magnitude cannot be improved in general.
    
[^6]: 结构偏移下图域自适应的统一成对分布匹配框架

    A unified pairwise distribution matching framework for graph domain adaptation under structure shift

    [https://arxiv.org/abs/2612.06033](https://arxiv.org/abs/2612.06033)

    提出了一个统一的成对分布匹配框架来缓解图域自适应中的条件结构偏移问题，该框架将现有方法统一为矩匹配形式，并提出了一种基于相连节点对上校准概率预测器的全新似然方法。

    

    当用于训练的源图分布与用于测试的目标图分布不一致时，图域自适应（GDA）已成为图机器学习中的一个重要问题。尽管以往关于GDA的许多工作都聚焦于跨源域和目标域对齐节点表示，但最近的研究表明，在存在图结构偏移（即节点间的底层连接模式跨域发生变化）的情况下，这类方法可能是次优的。在这项工作中，我们开发了一个统一的成对分布匹配框架，用于缓解条件结构偏移——图结构偏移的一种特定形式，即给定节点标签的条件边分布在不同域之间存在差异。该框架将现有的GDA方法统合为矩匹配的实例，并启发了一种新的基于似然的方法，该方法在相连的目标节点对上使用校准的概率预测器。

    arXiv:2612.06033v1 Announce Type: cross  Abstract: Graph domain adaptation (GDA) has emerged as an important problem in graph machine learning when the distribution of the source graph used for training differs from that of the target graph used for testing. While much of the prior work on GDA has focused on aligning node representations across source and target domains, recent studies show that such approaches can be suboptimal in the presence of graph structure shift, where the underlying connection patterns between nodes change across domains. In this work, we develop a unified pairwise distribution matching framework for mitigating conditional structure shift, a specific form of graph structure shift in which the conditional edge distribution given node labels varies across domains. The framework recovers existing GDA methods as instances of moment matching and motivates a new likelihood-based method that uses calibrated probabilistic predictors on connected target node pairs. Theo
    
[^7]: 面向掩码扩散大语言模型的多跳注意力图采样方法

    Multi-Hop Attention Graph Sampling for Masked Diffusion LLMs

    [https://arxiv.org/abs/2612.06029](https://arxiv.org/abs/2612.06029)

    提出GRID，一种无需训练的采样器，利用无参数的有效电阻度量聚合被掩码位置之间的直接和间接路径，突破现有方法仅考虑单跳关系的局限，提升掩码扩散大语言模型的解码质量，并引入Dep-Bench基准来评估采样器在多跳图结构上的性能。

    

    掩码扩散大语言模型可以通过并行解码加速语言生成，但如果解掩码出不兼容的词元组合，可能会降低生成质量。近期基于注意力的依赖感知采样器构建了一个图结构，其中被掩码的位置作为节点，边则对应直接的注意力图权重。尽管这些方法实现了令人瞩目的加速效果，但它们仅考虑图中的直接或单跳关系，而忽略了多跳连接性。我们提出了GRID——基于图电阻的独立解码——这是一种无需训练的采样器，它用有效电阻取代了直接边耦合分数。有效电阻是一种无参数的连接性度量方法，能够聚合被掩码位置之间的直接和间接路径。为了分析采样器在复杂多跳图结构上的表现，我们提出了Dep-Bench，这是一个受控基准测试，包含五个数据集，涵盖四种图结构以及不同深度的已知依赖关系。

    arXiv:2612.06029v1 Announce Type: new  Abstract: Masked Diffusion LLMs can accelerate language generation through parallel decoding, but unmasking incompatible token combinations can degrade quality. Recent attention-based dependency-aware samplers construct a graph where the masked positions are nodes and the edges correspond to direct attention map weights. Though achieving impressive acceleration, these consider only direct or single-hop relations in the graph, disregarding multi-hop connectivity. We introduce GRID -- Graph Resistance Independent Decoding -- a training-free sampler that replaces the direct-edge coupling score with effective resistance, a parameter-free connectivity measure that aggregates both direct and indirect routes between masked positions. To analyze how samplers perform on complex multi-hop graph structures, we introduce Dep-Bench, a controlled benchmark with five datasets spanning four graph structures and known dependencies at varying depths. On Dep-Bench, 
    
[^8]: 关于学习率在专家混合ResNets中的作用

    On the role of Learning Rate in a Mixture-of-Experts ResNets

    [https://arxiv.org/abs/2612.05919](https://arxiv.org/abs/2612.05919)

    该研究发现较大的学习率能诱导专家混合ResNets模型的路由独立性，从而提升模型的泛化能力与鲁棒性，尤其在分布偏移场景下效果显著。

    

    提高学习率（LR）往往会改善模型的泛化能力和鲁棒性。我们研究了步长在专家混合模型中的作用——专家混合是现代深度学习中日益流行的一种范式。除了标准的学习动力学之外，MoE层还会为每个输入做出显式且可检查的决策。在这项工作中，我们主要分析了CIFAR数据集上的MoE ResNets。我们观察到，对于训练误差相同且负载均衡的模型，较大的学习率会诱导路由独立性。这种现象在分布偏移的情况下尤为明显。我们提供了基于几何视角的理据来支持这一现象。通过多个对照实验，我们证明该效应在各种设置下都很显著，并提供了全面的实证基准测试。

    arXiv:2612.05919v1 Announce Type: cross  Abstract: Increasing the learning rate (LR) tends to improve generalisation and robustness. We investigate the role of step size for Mixture of Experts (MoE) models - an increasingly popular paradigm in modern deep learning. Apart from standard learning dynamics, the MoE layers make explicit, in spectable decision for every input. In this work, we analyze mostly MoE ResNets on CIFAR dataset. We observe that larger LR induces route independence for models with equal training error and load balanced. These are particularly visible at the distribution shift cases. We provide geometry-based rationale supporting this phenomenon. We show that the effect is noticeable across various settings with multiple control experiments offering comprehensive empirical benchmarking.
    
[^9]: 可分离结构何时划算？噪声加权重构中的限制代价与可预测的交叉规模

    When Does Separable Structure Pay? Restriction Cost and a Predicted Crossing Size in Noise-Weighted Reconstruction

    [https://arxiv.org/abs/2612.05764](https://arxiv.org/abs/2612.05764)

    该论文在噪声白化多通道脉冲重构中，将可分离（通道×时间乘积）子空间相对于无限制子空间的风险差距精确分解为近似代价与两个估计项，给出可在拟合前计算的代价下界，并推导出预测乘积子空间在小训练规模下更优的交叉规模 N*。

    

    多通道探测器可以通过将噪声白化后的记录投影到一个学习得到的子空间上来重构脉冲。若将该子空间限制为“通道×时间”的乘积形式，即各通道共享时间波形，则可大幅削减参数数量（在我们的脉冲模板示例中为191对2268），但可能无法表达依赖通道的形状。这种限制在训练规模 N 为多大时才划算？在用真实噪声协方差白化的坐标系中，“受限减去非受限”的风险可以精确分解为一个近似代价和两个估计项。该代价存在一个下界，可在任何拟合之前由干净信号的二阶矩计算得出，且当最优解恰好可分离时该下界为零。对于代价为正的情形，一阶展开预测存在一个交叉规模 N*，当训练规模低于 N* 时，乘积子空间应当表现更优。在一个模拟的脉冲模板生成器上，N* 由找到的最优乘积解计算得出，并在确认性拟合之前被固定；在两种几何结构中……（摘要在此处截断）

    arXiv:2612.05764v1 Announce Type: new  Abstract: Multichannel detectors can reconstruct pulses by projecting noise-whitened records onto a learned subspace. Restricting that subspace to a channel-by-time product, so that channels share temporal shapes, cuts parameters (191 versus 2268 in our pulse-template example) but can exclude channel-dependent shapes. When does the restriction pay at training size $N$? In coordinates whitened by the true noise covariance, the restricted-minus-unrestricted risk splits exactly into an approximation cost and two estimation terms. The cost has a lower bound, computable before any fit from the clean-signal second moment, that is zero exactly when the optimum is separable. For a positive cost, a first-order expansion predicts a crossing size $N^\star$ below which the product subspace should win. On a simulated pulse-template generator, $N^\star$ was computed from the best-found product optimum and fixed before the confirmation fits; in two geometries re
    
[^10]: 序贯检验与老虎机识别的最优速率

    The optimal rates of sequential testing and bandit identification

    [https://arxiv.org/abs/2612.05673](https://arxiv.org/abs/2612.05673)

    本文证明极小极大常数（尤其是双极速率 $d_\star$）是序贯统计的核心刻画量：它既是任意 e-过程在停止时刻对数期望的上界、复合原假设 Stein 引理的指数，也决定了多臂老虎机最佳臂识别的最优速率。

    

    在以来自备择分布 $Q$ 与复合原假设 $\mathcal{P}$ 的独立观测进行的序贯检验中，经典常数是最小相对熵 $\mathrm{KL}_{\inf}(Q, \mathcal{P})$，最佳臂识别的常数也由它构造而成。该常数是 e-变量与原假设分布之间博弈的极小极大值。Ram 和 Ramdas (2026) 证明，e-过程的最大增长速率实为双极速率 $d_\star(Q, \mathcal{P})$，即同一博弈归一化极小极大值的极限。我们证明，在该增长速率之外，极小极大常数还在两种情形下支配着序贯统计：对于单一流观测，任何 e-过程在均值有限的停止时刻 $\tau$ 处的对数期望至多为 $d_\star\,\mathbb{E}_Q[\tau]$，且 $d_\star$ 是复合原假设情形下 Stein 引理的指数；当统计学家可以选择观测 $K$ 个数据源中的哪一个时（老虎机识别……摘要此处截断）

    arXiv:2612.05673v1 Announce Type: cross  Abstract: In sequential testing with independent observations from an alternative $Q$ and a composite null $\mathcal{P}$, the classical constant is the smallest relative entropy $\mathrm{KL}_{\inf}(Q, \mathcal{P})$. The constants of best-arm identification are also built from it. That constant is the min-max value of a game between e-variables and null laws. Ram and Ramdas (2026) showed that the best growth rate of e-processes is instead the bipolar rate $d_\star(Q, \mathcal{P})$, which is the limit of the normalized max-min values of the same game. We show that beyond that growth rate, the max-min constants govern sequential statistics in two settings. For one stream of observations, the expected logarithm of any e-process at a stopping time $\tau$ with finite mean is at most $d_\star\,\mathbb{E}_Q[\tau]$, and $d_\star$ is the exponent of Stein's lemma for a composite null. When the statistician chooses which of $K$ sources to observe (bandit i
    
[^11]: 单峰、校准且感知顺序：一种面向可靠序数回归的深度架构

    Unimodal, Calibrated, and Order-Aware: A Deep Architecture for Reliable Ordinal Regression

    [https://arxiv.org/abs/2612.05653](https://arxiv.org/abs/2612.05653)

    该论文提出 UnicornNet，首次在序数回归中同时实现顺序感知、良好的概率校准与保证输出分布单峰性这三大关键特性。

    

    序数回归是一种监督机器学习技术，旨在预测具有有序可能结果集合的离散因变量的取值。该方法常常受限于一个权衡：既要尊重类别固有的顺序，又要产生校准良好的概率估计。基于最大似然的方法在校准方面通常表现良好，但它们忽略了标签的序数性质；相反，最优传输明确地对这种顺序进行建模，但会产生校准不佳的输出。为了解决这一冲突，我们提出了 UnicornNet，这是首个在保证单峰性的同时兼顾所有三个关键属性的方法：它利用最优传输（OT）损失来建模序数结构，采用一种新颖的保持精度的程序来促进良好的概率校准，并通过架构设计强制输出分布的单峰性，这是一个关键的性质。

    arXiv:2612.05653v1 Announce Type: new  Abstract: Ordinal regression is a supervised machine learning technique aimed at predicting the value of a discrete dependent variable with an ordered set of possible outcomes. It is often hindered by a trade-off between respecting the inherent order of classes and producing calibrated probability estimates. While methods based on maximum likelihood generally perform well in terms of calibration, they disregard the ordinal nature of the labels. Conversely, Optimal Transport explicitly models this order but generates poorly calibrated outputs. To resolve this conflict, we propose UnicornNet, the first approach to address all three critical properties while guaranteeing unimodality: it leverages an optimal transport (OT) loss to model the ordinal structure, employs a novel accuracy-preserving procedure that encourages well-calibrated probabilities, and incorporates an architectural design that enforces unimodality of the output distribution, a key i
    
[^12]: 张量列车重要性采样用于随机反应网络稀有事件概率的无偏估计

    Tensor Train Importance Sampling for Unbiased Estimation of Rare Event Probabilities for Stochastic Reaction Networks

    [https://arxiv.org/abs/2612.05598](https://arxiv.org/abs/2612.05598)

    该论文将稀有事件估计的方差缩减转化为随机最优控制问题，借助Kolmogorov后向方程与低秩张量列车近似构建近乎最优的重要性采样倾向速率，在保证估计量无偏的前提下高效估计随机反应网络的稀有事件概率。

    

    我们研究随机反应网络的稀有事件估计问题，在此类问题中，由于底层随机变量具有较高的相对方差，标准蒙特卡洛模拟的效率变得低下。我们将方差缩减问题表述为一个随机最优控制问题，并利用其线性Kolmogorov后向方程表示来构建近乎最优的重要性采样倾向速率。高维值函数在截断状态空间上以低秩张量列车格式进行离线近似，而前向轨迹则在与似然比中使用的相同受控倾向速率下通过随机模拟算法进行模拟。因此，张量列车截断虽然会影响测度变换的效率，但最终的重要性采样估计量仍然保持无偏。我们提供了将后向方程求解精度与由此产生的方差相关联的误差分析。数值结果表明...

    arXiv:2612.05598v1 Announce Type: cross  Abstract: We consider rare-event estimation for stochastic reaction networks, where standard Monte Carlo simulation becomes inefficient due to high relative variance of the underlying random variable. We formulate variance reduction as a stochastic optimal control problem and use its linear Kolmogorov backward equation representation to construct near-optimal importance sampling propensities. The high-dimensional value function is approximated offline in low-rank tensor train format on a truncated state space, while the forward trajectories are simulated with the stochastic simulation algorithm under the same controlled propensities used in the likelihood ratio. Consequently, tensor train truncation affects the efficiency of the change of measure, but the final importance sampling estimator remains unbiased. We provide an error analysis relating the accuracy of the backward equation solution with the resulting variance. Numerical results show su
    
[^13]: 面向半监督非参数估计与推断的扩散表示学习

    Diffusion Representation Learning for Semi-Supervised Nonparametric Estimation and Inference

    [https://arxiv.org/abs/2612.05571](https://arxiv.org/abs/2612.05571)

    提出一种半监督扩散表示学习框架，将表示学习与条件响应建模分离，并建立了非渐近误差界，支持条件均值、分布与分位数估计以及预测区间构建。

    

    在这项工作中，我们研究如何从大量高维协变量中学习低维表示，以在标注数据有限的情况下进行统计估计与推断。我们提出了一种半监督扩散框架，将表示学习与条件响应建模分离开来。该框架首先通过扩散模型从无标注协变量中学习表示，然后在标注数据上拟合条件响应扩散模型。所拟合的模型支持条件均值估计，并且对于标量响应，还支持分布与分位数估计以及预测区间的构建。在所述条件下，我们为期望联合超额损失和正交对齐后的期望平方编码误差建立了非渐近界，两者的阶均为 $\widetilde{\mathcal{O}}(N^{-\beta_I/(d_W+\beta_I)})$。我们进一步将该编码误差传播至所拟合的条件响应分布中，从而得到期望平方误差界。

    arXiv:2612.05571v1 Announce Type: cross  Abstract: In this work, we study low dimensional representation learning from abundant high dimensional covariates for statistical estimation and inference with limited labeled data. We propose a diffusion semi-supervised framework that separates representation learning from conditional response modeling. It learns a representation from unlabeled covariates through a diffusion model, then fits a conditional response diffusion model to labeled data. The fitted model supports conditional mean estimation and, for scalar responses, distribution and quantile estimation and prediction interval construction. Under the stated conditions, we establish nonasymptotic bounds for the expected joint excess loss and the expected squared encoder error after orthogonal alignment, both of order $\widetilde{\mathcal{O}}(N^{-\beta_I/(d_W+\beta_I)})$. We propagate this encoding error through the fitted conditional response law to obtain expected squared error bounds
    
[^14]: 在线主动测试：面向数据流中无偏风险估计的自适应重要性采样方法

    Online Active Testing: Adaptive Importance Sampling for Unbiased Risk Estimation in Data Streams

    [https://arxiv.org/abs/2612.05567](https://arxiv.org/abs/2612.05567)

    提出在线主动测试（OAT）框架，通过自适应重要性采样在无法存储数据的流式环境中实现无偏的模型风险在线估计，并建立了偏差界与一致性等新理论保证。

    

    我们研究在流式环境（数据顺序到达）中，在有限标注预算下评估机器学习模型的问题。这一设置对于嵌入式和持续部署的系统尤为关键，例如自动驾驶或计算机辅助诊断，在这些场景中模型必须在线可靠地评估自身性能。我们关注一个受限的在线设置，其中标注决策必须立即做出，且数据无法存储。我们提出了一种在线主动测试（OAT）框架，该框架基于自适应重要性采样估计器，可为回归和分类任务提供无偏的风险估计。尽管重要性采样在基于池的设置中已被广泛研究，但我们为完全在线设置建立了新的理论基础，包括偏差界和一致性保证。我们推导出一种最优采样策略，以最小化估计器的方差……

    arXiv:2612.05567v1 Announce Type: new  Abstract: We address the problem of evaluating machine learning models under a limited labelling budget in streaming environments, where data arrive sequentially. This setting is particularly critical for embedded and continuously deployed systems, such as autonomous driving or computer-aided diagnosis, where models must reliably assess their own performance online. We focus on a constrained online setting, where labelling decisions must be made immediately, and data cannot be stored. We introduce an online active testing (OAT) framework based on an adaptive importance sampling estimator that provides unbiased risk estimation for both regression and classification tasks. While importance sampling has been extensively studied in pool-based settings, we establish novel theoretical ground for the fully online setting, including deviation bounds and consistency guarantees. We derive an optimal sampling strategy in order to minimise the estimator's var
    
[^15]: 亚二次时间下的极小化极大最优核两样本检验

    Minimax-Optimal Kernel Two-sample Testing in Sub-quadratic Time

    [https://arxiv.org/abs/2612.05470](https://arxiv.org/abs/2612.05470)

    该论文提出了一种亚二次时间的近似MMD两样本检验方法，借助快速核密度估计与指数收敛梯形法则将全对核求和转化为树状数组前缀和查询，在最少的分布假设下实现极小化极大率最优的检验功效。

    

    基于最大均值差异（MMD）的核两样本检验被广泛使用，但标准的二次时间MMD统计量需要评估Θ(N²)个核对，其中N为合并样本量。为缓解这一问题，已有若干亚二次时间的近似MMD检验方法被提出，但现有方法要么牺牲检验功效，要么需要附加额外的分布约束才能达到与二次时间MMD检验相当的功效。受此研究空白的启发，我们提出了一种亚二次时间的计算方法来近似MMD检验，在最小的分布假设下达到极小化极大率最优的检验功效。基于快速核密度估计以及数值分析中指数收敛的梯形法则的思想，我们的近似方法将全对核求和简化为快速的树状数组（Fenwick树）前缀和查询。对于固定维度，这为乘积核……

    arXiv:2612.05470v1 Announce Type: cross  Abstract: Kernel two-sample tests based on Maximum Mean Discrepancy (MMD) are widely used, but the standard quadratic time MMD statistic requires evaluating $\Theta(N^2)$ kernel pairs where $N$ is the pooled sample size. Several subquadratic-time approximated MMD tests have been proposed to alleviate this issue, but the existing methods either compromise the test power or assume additional distributional constraints to achieve power comparable to the quadratic-time MMD test.   Motivated by this gap, we propose a sub-quadratic time computational method to approximate the MMD test, achieving minimax rate-optimal power with minimal distributional assumptions. Building on ideas in fast kernel density estimation and exponentially convergent trapezoidal rule in numerical analysis, our approximation reduces all-pairs kernel summation to fast Fenwick-tree prefix-sum queries.   For fixed dimension, this yields subquadratic-time algorithms for product ker
    
[^16]: 通过引导式扩散去噪器改进随机平滑认证证书

    Improving Randomized Smoothing Certificates Through Guiding Diffusion-based Denoisers

    [https://arxiv.org/abs/2612.05402](https://arxiv.org/abs/2612.05402)

    本文提出熵引导的扩散去噪平滑方法，利用分类器信息引导扩散去噪过程，在不指定目标类别的情况下提升随机平滑的认证鲁棒性证书。

    

    本文研究如何提升图像分类中针对对抗样本的认证鲁棒性。我们聚焦于随机平滑，这是一种可扩展的认证框架，通过在输入的高斯扰动下评估分类器来提供可证明的鲁棒性保证。虽然提高噪声水平可以获得更强的认证证书，但同时也会显著降低分类准确率。近期的扩散去噪平滑方法通过在分类前对扰动输入进行去噪来缓解这一权衡，但其去噪过程通常与下游分类器无关。在这项工作中，我们研究了如何利用基于分类器信息的引导，将扩散去噪引导至更有利于认证的区域。我们提出了一种熵引导的扩散平滑方法，在不指定目标类别的情况下鼓励模型给出置信度更高的预测。我们进一步提出了有原则的理论

    arXiv:2612.05402v1 Announce Type: cross  Abstract: This paper tackles the problem of improving certified robustness to adversarial examples in image classification. We focus on randomized smoothing, a scalable certification framework that provides provable robustness guarantees by evaluating a classifier under Gaussian perturbations of its input. While increasing the noise level can yield stronger certificates, it also substantially degrades classification accuracy. Recent diffusion-denoised smoothing methods mitigate this trade-off by denoising perturbed inputs before classification, but the denoising process is typically agnostic to the downstream classifier. In this work, we investigate how classifier-informed guidance can be used to steer diffusion denoising toward regions that are more favorable to certification. We introduce an entropy-guided diffusion smoothing method that encourages confident predictions without prescribing a target class. We further present principled theoreti
    
[^17]: 用于金融波动率预测的均值回归神经控制随机微分方程

    Mean-Reverting Neural Controlled Stochastic Differential Equations for Financial Volatility Forecasting

    [https://arxiv.org/abs/2612.05357](https://arxiv.org/abs/2612.05357)

    提出均值回归神经控制随机微分方程（ReC-SDE），通过将潜在漂移分解为可学习的均值回归项与观测路径控制的神经项，并引入方差增强扩散机制的异方差扩展（HReC-SDE），实现对金融波动率的高精度预测。

    

    由于波动率的持续性、非平稳性以及市场的剧烈波动，金融波动率预测仍然是一项具有挑战性的任务。现有的结构化神经随机微分方程（SDE）通过学习到的变换来融合观测信息，而非直接利用观测路径的变化来驱动潜在动力学。我们提出了一种均值回归神经控制随机微分方程（ReC-SDE），它将潜在漂移分解为可学习的逐坐标均值回归项和一个由观测路径控制的神经项，同时保留乘性潜在扩散。这种分解使模型能够直接响应观测到的波动，同时抑制潜在状态的过度增长。我们进一步引入了一种异方差扩展模型（HReC-SDE），该模型采用了一种新颖的方差增强扩散机制，将随机变异的整体幅度与其逐坐标调制解耦。该机制……

    arXiv:2612.05357v1 Announce Type: new  Abstract: Financial volatility forecasting remains challenging due to volatility persistence, nonstationarity, and abrupt market fluctuations. Existing structured neural stochastic differential equations (SDEs) incorporate observations through learned transformations rather than directly using changes in the observed path to drive latent dynamics. We propose a mean-reverting neural controlled stochastic differential equation (ReC-SDE) that decomposes the latent drift into learnable coordinate wise mean reversion and an observation path controlled neural term, while retaining multiplicative latent diffusion. This decomposition enables direct responses to observed fluctuations while counteracting excessive latent state growth. We further introduce a heteroskedastic extension (HReC-SDE) with a novel variance augmented diffusion mechanism that decouples the overall magnitude of stochastic variation from its coordinate-wise modulation. The mechanism co
    
[^18]: LLMDP-U：将大语言模型推理编译为持久化的时间序列异常检测器

    LLMDP-U: Compiling LLM Reasoning into Persistent Time-Series Anomaly Detectors

    [https://arxiv.org/abs/2612.05082](https://arxiv.org/abs/2612.05082)

    LLMDP-U创新性地让LLM充当“检测器编译器”，根据时间序列统计画像生成并验证专属的Python异常评分程序，程序脱离LLM即可持久运行，在TSB-AD-U Eval-350上取得排行榜第三的成绩。

    

    大语言模型（LLM）能够将异常检测适配到异构时间序列，但近期基于LLM的检测器让模型始终处于评分循环中，使分数生成与反复的上下文构建和模型推理相互耦合。我们提出LLMDP-U，它将LLM用作检测器编译器：基于参考前缀的统计画像和数值接口，LLM生成并验证一个针对特定序列的Python程序，该程序可输出多个连续的异常分数。所保留的程序随后无需再调用LLM即可执行，并通过固定的无标签排序融合产生最终分数。在TSB-AD-U Eval-350数据集上进行的离线与直推式评估中，由Opus编译的程序达到0.5498的平均VUS-PR，相比无LLM的Canonical Program提升+0.0500，位列排行榜第三。在共享协议下，性能从Haiku到Sonnet再到Opus逐步提升，而同等规模的穷举原语库未能再现这一优势……

    arXiv:2612.05082v1 Announce Type: cross  Abstract: Large language models (LLMs) can adapt anomaly detection to heterogeneous time series, but recent LLM-based detectors keep the model in the scoring loop, coupling score production to repeated context construction and model inference. We introduce LLMDP-U, which uses an LLM as a detector compiler: from a statistical profile of a reference prefix and a numerical interface, it generates and validates a series-specific Python program that emits multiple continuous anomaly scores. The retained program then executes without further LLM calls, and a fixed label-free rank fusion produces the final score. Evaluated offline and transductively on TSB-AD-U Eval-350, Opus-compiled programs achieve 0.5498 Average VUS-PR, a +0.0500 gain over a no-LLM Canonical Program and the third-highest result on the leaderboard. Performance increases from Haiku to Sonnet to Opus under a shared protocol, while a matched-size exhaustive primitive bank does not repr
    
[^19]: 一种利用外部数据的速率自适应估计器

    A Rate-Adaptive Estimator using External Data

    [https://arxiv.org/abs/2612.05030](https://arxiv.org/abs/2612.05030)

    本文提出了一种名为RAVE的速率自适应估计器，通过非常规加权方案融合内外部数据构建的估计器，使收敛速度能够根据外部信息的质量自适应调整，在外部信息足够准确时实现更快的收敛速率。

    

    在许多统计应用中，可用的数据是有限的，但可能从外部来源获得具有相似底层结构的额外数据。包括迁移学习和预测驱动推断在内的多种方法已被开发出来，以利用这种相似性在保持一致性的同时提高估计效率。在本文中，我们追求一个更宏大的目标：不仅提高估计效率，还要提高收敛速度。我们证明这可以通过一种非常规的加权方案，将由内部数据和外部数据构建的估计器相结合来实现。所得的估计器被称为基于外部数据的速率自适应估计器（RAVE），其收敛速度能够适应外部信息的质量，当外部信息足够准确时实现更快的收敛，同时保持一致性。模拟研究支持了我们的理论发现。

    arXiv:2612.05030v1 Announce Type: cross  Abstract: In many statistical applications, the available data are limited, but additional data that share similar underlying structures may be available from external sources. A variety of methods, including transfer learning and prediction-powered inference, have been developed to exploit such similarities to improve estimation efficiency while maintaining consistency. In this paper, we pursue a more ambitious goal: to improve not only estimation efficiency but also the convergence rate. We show that this can be achieved by combining estimators constructed from internal and external data through an unconventional weighting scheme. The resulting estimator, termed the Rate-Adaptive Estimator via External Data (RAVE), adapts its convergence rate to the quality of the external information, achieving faster convergence when the external information is sufficiently accurate while preserving consistency. Simulation studies support our theoretical fin
    
[^20]: 大语言模型量化综述：表示、优化、系统、评估、应用与前沿

    A Survey of Large Language Model Quantization: Representation, Optimization, System, Evaluation, Application and Frontier

    [https://arxiv.org/abs/2612.04985](https://arxiv.org/abs/2612.04985)

    本综述提出一个统一的面向设计的框架，从表示、优化和系统三个互补视角系统刻画了大语言模型量化的设计空间，以在模型质量与资源效率之间取得平衡。

    

    大语言模型展现出日益复杂的推理和智能体能力，拓宽了其在多样化现实世界任务中的适用性。然而，模型规模的不断增大以及推理的计算需求，使得高效部署变得更具挑战性。量化通过以较低的数值精度表示模型权重和激活值来实现高效部署，但可能会降低模型质量。因此，有效的量化需要针对目标硬件和工作负载，在模型质量与资源效率之间取得平衡。在本综述中，我们引入了一个统一的、面向设计的框架，从三个互补的视角刻画大语言模型量化的设计空间：表示、优化和系统。表示视角考察哪些内容被量化，以及张量如何被变换、分割并编码为低比特格式。优化视角则研究量化设计如何…

    arXiv:2612.04985v1 Announce Type: cross  Abstract: Large language models (LLMs) exhibit increasingly complex reasoning and agentic capabilities, broadening their applicability to diverse real-world tasks. Their increasing model sizes and computational demands of inference make efficient deployment more challenging. Quantization enables efficient deployment by representing model weights and activations at lower numerical precision, but may degrade model quality. Effective quantization therefore requires balancing model quality and resource efficiency for the target hardware and workload. In this survey, we introduce a unified, design-oriented framework that characterizes the LLM quantization design space from three complementary perspectives: representation, optimization, and system. The representation perspective examines what is quantized and how tensors are transformed, partitioned, and encoded into low-bit formats. The optimization perspective investigates how quantization designs a
    
[^21]: 面向经验证的Trainium内核生成的智能体记忆缩放定律

    Agent Memory Scaling Laws for Verified Trainium Kernel Generation

    [https://arxiv.org/abs/2612.04978](https://arxiv.org/abs/2612.04978)

    该论文以经验证的Trainium内核生成为测试平台，发现智能体的搜索成本随任务相关的上下文课程规模呈近似幂律缩放规律。

    

    编码智能体虽然功能强大，但往往倾向于生成大量冗长的代码产物，从而缺乏可信度和可靠性。形式化验证方法通过强制智能体的代码满足一组预先确定的“契约”来缓解这一问题，即代码必须通过正确性证明检查才能被接受。在极限情况下，任何具备完整支持的语言模型在无限制的时间内都能产生经过验证的解决方案。因此，在验证设定下，求解时间是区分智能体质量的主要指标。我们研究了这种以输出token数衡量的搜索成本如何随上下文内课程的规模而缩放，以及它如何依赖于课程的组成。我们的测试平台是迭代式的Trainium内核生成，使用基于Rust表示的形式化验证器以及固定的验收检查。在留出的目标上，任务相关的课程在课程规模与相对于度量的对数加速比之间表现出近似幂律关系。

    arXiv:2612.04978v1 Announce Type: new  Abstract: Coding agents, while powerful, exhibit the tendency to produce voluminous code artifacts that lead to a lack of trust and reliability. Formal verification methods mitigate this by enforcing that the agent's code satisfy a set of predetermined "contracts", where the code must pass a proof-of-correctness check to be admissible. In the limit, any language model with full support will produce a verified solution given unbounded time. Thus, time-to-solution is the principal metric that distinguishes the quality of agents in the verified setting. We study how this search cost, measured in output tokens, scales with the size of an in-context curriculum and depends on its composition. Our testbed is iterative Trainium kernel generation, using a formal verifier on Rust representations and fixed acceptance checks. Across held-out targets, task-relevant curricula exhibit an approximate power law between curriculum size and log-speedup over the meas
    
[^22]: 有限样本有效且渐近高效的基于模拟的推断

    Finite-Sample Valid and Asymptotically Efficient Simulation-Based Inference

    [https://arxiv.org/abs/2612.04938](https://arxiv.org/abs/2612.04938)

    该论文提出投影马氏统计量和惩罚沃尔德统计量，在保持有限样本有效性的同时，使基于模拟的推断的置信区域达到渐近最小规模，尤其适用于差分隐私下似然函数难解的数据分析。

    

    Awan 等人提出的基于模拟的推断方法，只要能够从参数模型中模拟生成数据，就可以给出在有限样本下有效的置信集和检验，这使其非常适合处理似然函数难以计算的隐私化数据。只要检验统计量对称地处理观测数据和模拟数据，有效性即可成立，但统计量的选择决定了置信集的大小。在局部椭圆极限条件下，我们证明了投影马氏统计量在自然的方法类别中给出最小的联合置信区域，而从这些区域导出的参数子集区间则比必要的更宽。针对这类参数子集，我们提出了惩罚沃尔德统计量，其置信集在有限样本下有效，并且在类似的类别中渐近地具有最小的一阶规模。我们在三个由差分隐私引出的问题中展示了我们的结果……

    arXiv:2612.04938v1 Announce Type: cross  Abstract: The simulation-based inference method of Awan et al. gives confidence sets and tests that are valid in finite samples whenever data can be simulated from a parametric model, which makes it well suited to privatized data with intractable likelihoods. Validity holds for any test statistic that treats the observed and simulated data symmetrically, but the statistic determines the size of the confidence sets. Under a local elliptical limit, we show that the projected Mahalanobis statistic gives the smallest joint confidence regions within natural classes of procedures, while intervals for subsets of the parameters obtained from these regions are wider than necessary. For such subsets, we propose the Penalized Wald statistic, whose confidence sets are valid in finite samples, and asymptotically have the smallest first-order size within analogous classes. We demonstrate our results in three problems motivated by differential privacy: in priv
    
[^23]: 一种用于从成对比较中推断团队与个人水平的通用贝叶斯两阶段评分系统

    A general Bayesian two-stage rating system for inferring teams and individuals from paired comparisons

    [https://arxiv.org/abs/2612.04891](https://arxiv.org/abs/2612.04891)

    该论文提出了一种通用贝叶斯两阶段评分框架，第一阶段利用 Elo、Glicko、TrueSkill 等评分方法估计团队技能，第二阶段通过简单的团队-个人关系推断个人技能，从而将评分系统有效扩展到多队伍游戏场景。

    

    学习如何进行排名一直是机器学习界重新引起关注的领域。对于基于成对比较的排名问题，两种流行的评分系统是 Elo 和 Glicko。这两种系统及其变体已被围绕双人游戏组织的各类联赛成功应用，其中 Elo 因其优雅性和可解释性而备受青睐。因此，尽管已经有诸如 TrueSkill 和 TrueSkill2 等针对多队伍/多玩家游戏的评分系统被提出，但将 Elo 扩展到此类场景的问题依然备受关注。在本文中，我们提出了一个通用的贝叶斯两阶段评分框架：第一阶段通过采用 Elo、Glicko、TrueSkill 等评分方法来估计团队技能，第二阶段通过一个简单的团队-个人关系来估计个人技能。论文使用在线游戏和体育数据来展示该方法的估计与预测性能。

    arXiv:2612.04891v1 Announce Type: cross  Abstract: Learning how to rank has been the area of a renewed interest in the machine learning community. For ranking from paired comparisons, two popular rating systems are Elo and Glicko. These two systems and their variants have been successfully used by a variety of leagues organized around two-player games, and Elo is particular beloved because of its elegancy and interpretability. Therefore, though rating systems such as TrueSkill and TrueSkill2 have been proposed for multiple teams/players games, the problem of extending Elo to such scenarios remains of interest. In this paper, we propose a general Bayesian two-stage rating framework, where the first stage estimates team skills by employing a rating method such as Elo, Glicko, TrueSkill, and many others, and the second stage estimates individual skills through a simple team-individual relationship. Online games and sports data are used to illustrate the estimation and prediction of the pr
    
[^24]: 低频是关键：谱图元估计

    Low Frequencies Are the Key: Spectral Graphon Estimation

    [https://arxiv.org/abs/2612.04772](https://arxiv.org/abs/2612.04772)

    该论文提出谱图元估计方法，利用DFT和DCT变换以及通过优化谱粗糙度和系数相干性推断的节点排序，使不同大小的图无需建立节点对应关系即可通过低频谱表示进行比较和图元估计，并可扩展到图分类任务。

    

    从多个观测图中估计图元（graphon）具有挑战性，原因在于图的大小各异且缺乏节点对应关系。我们提出了谱图元估计方法，其动机源于一个简单的原理：在合适的节点排序下，低频能够很好地建模观测图。我们使用离散傅里叶变换（DFT）和离散余弦变换（DCT）来获得共同的谱表示，使不同大小的图无需调整尺寸或建立节点对应关系即可进行比较。我们通过优化各图之间的谱粗糙度和系数相干性来推断特定于图的节点排序，从而倾向于得到单独低频且相互对齐的表示。我们进一步将该方法扩展到图分类任务。在单调与非单调图元上的示例实验表明，该方法在估计质量、可扩展性和性能方面均有提升。

    arXiv:2612.04772v1 Announce Type: cross  Abstract: Graphon estimation from multiple observed graphs is challenging due to varying graph sizes and lack of node correspondence. We propose Spectral Graphon Estimation, motivated by a simple principle: under a suitable node ordering, low frequencies model observed graphs well. We use the discrete Fourier transform (DFT) and discrete cosine transform (DCT) to obtain a common spectral representation, enabling graphs of different sizes to be compared without resizing or establishing node correspondence. We infer graph specific node orderings by optimizing spectral roughness and coefficient coherence across graphs, thereby favoring representations that are individually low frequency and mutually aligned. We further extend the strategy to graph classification. Illustrative experiments across monotonic and non-monotonic graphons demonstrate improved estimation, scalability, and performance.
    
[^25]: 面向量子Stackelberg均衡的理性无关强化学习：极小极大遗憾与自适应

    Rationality-Agnostic Reinforcement Learning for Quantal Stackelberg Equilibrium: Minimax Regret and Adaptation

    [https://arxiv.org/abs/2612.04752](https://arxiv.org/abs/2612.04752)

    该论文提出了一种无需已知跟随者理性程度及其上界的理性无关强化学习算法，在量子Stackelberg马尔可夫博弈中实现了极小极大最优的遗憾速率 Õ(dH^{3/2}√T)，并刻画了理性未知带来的显式额外代价。

    

    我们研究了回合制Stackelberg马尔可夫博弈中的在线强化学习问题，其中短视的跟随者以量子化（quantal）方式响应领导者所承诺的策略。领导者仅从轨迹中学习未知环境与跟随者的响应模式，而无法观测跟随者的奖励，且理性程度可能未知并在不同步骤间存在差异。在线性函数逼近下，我们证明了即使理性程度已知，期望遗憾仍存在 Ω(dH^{3/2}√T) 的下界，其中 d、H、T 分别表示特征维度、回合长度与回合数。随后，我们提出了一种理性无关的算法，该算法既不需要将理性程度作为输入，也不需要其有效上界，并能达到高概率遗憾界，其主速率为极小极大最优的 Õ(dH^{3/2}√T)，外加一个显式的附加代价。对于有限状态空间且跟随者动作空间大小固定的情形，该附加代价关于理性程度及其他模型参数是多项式级的。

    arXiv:2612.04752v1 Announce Type: new  Abstract: We study online reinforcement learning in episodic Stackelberg Markov games, where a myopic follower responds quantally to the leader's committed policy. The leader learns an unknown environment and follower response from trajectories without observing follower rewards, and rationality may be unknown and differ across steps. Under linear function approximation, we establish an $\Omega(dH^{3/2}\sqrt T)$ lower bound on expected regret even with known rationality, where $d,H,T$ denote feature dimension, horizon length, and episode count. We then develop a rationality-agnostic algorithm that requires neither rationality nor a valid upper bound as input and achieves a high-probability regret bound with the minimax-optimal leading rate $\widetilde O(dH^{3/2}\sqrt T)$ plus an explicit additive cost. For finite state spaces and fixed follower action-space size, the additive cost is polynomial in rationality and other model parameters, and polylo
    
[^26]: 基于洪水记录训练的密度神经网络生成的全球设计洪水曲线及其不确定性

    Global Design Flood Curves with Uncertainty from a Density Neural Network Trained on Flood Records

    [https://arxiv.org/abs/2612.04563](https://arxiv.org/abs/2612.04563)

    该论文提出一种直接在原始洪水观测记录上训练的密度神经网络，结合随机效应边际似然训练框架，在全球27,383个观测站的111万年最大洪水数据上学习，可为无观测河流生成带不确定性估计的log-Pearson III型设计洪水曲线。

    

    在无观测数据的河流上进行洪水设计是一个区域频率问题：年最大洪水的分布必须通过协变量和短暂且不均匀的观测站记录来预测。机器学习通常对在观测站拟合的分位数进行回归，从而继承了这些分位数的采样噪声，既不能保证洪水曲线的单调性，也无法为新河流提供预测分布。我们转而在原始记录上训练一个密度神经网络。Set-Transformer注意力池化将85个模拟年最大洪水值汇总为一个集合；结合271个流域描述因子，密度输出头给出log-Pearson III型分布的均值、对数尺度和偏度，离散度输出头给出河流之间的离散程度；深度集成模型与提升树模型进行平均融合。训练过程最大化一个随机效应边际似然，该似然将每条河流的偏移量积分掉，从而能够在27,383个观测站的111万个年最大洪水数据上进行训练。对于任何以此方式训练的模型，该似然可简化为广义最小二乘形式……

    arXiv:2612.04563v1 Announce Type: cross  Abstract: Flood design at ungauged rivers is a regional frequency problem: the distribution of annual maxima must be predicted from covariates and short, uneven gauge records. Machine learning usually regresses quantiles fitted at gauges, inheriting their sampling noise, with no guarantee of monotone curves or a predictive distribution for a new river. We train a density neural network on raw records instead. Set-Transformer attention pooling summarizes 85 simulated annual maxima as a set; with 271 catchment descriptors, density heads give the mean, log-scale and skew of a log-Pearson type III distribution and a spread head the between-river spread; a deep ensemble is averaged with boosted trees. Training maximizes a random-effects marginal likelihood that integrates out each river's offset, enabling training on 1.11 million annual maxima at 27,383 gauges. For any learner so trained, the likelihood reduces to generalized least squares in the Gau
    
[^27]: EpICL：面向全贝叶斯推断的认知型表格基础模型

    EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference

    [https://arxiv.org/abs/2612.04473](https://arxiv.org/abs/2612.04473)

    提出了首个认知型表格基础模型 EpICL，通过扭曲的 Student-t 过程头与隐变量模型对完整后验分布进行建模，从而能够给出可信区间并将认知不确定性与偶然不确定性分离开来。

    

    表格基础模型（TFMs）目前正在重新定义表格学习的可能性，它们通过一次前向传播即可根据测试输入和训练集预测测试集标签。这些模型学习近似贝叶斯推断，但只输出条件分布 $P_{Y\mid X}$ 的后验均值，而不是关于该分布的后验。因此，它们无法为 $P_{Y\mid X}$ 的泛函（如 $\mathbb E[Y|x]$）给出可信区间，也无法将不确定性分解为认知不确定性（可通过更多数据消除）和偶然不确定性（无法通过更多数据消除）两个部分。我们提出了 EpICL（Epistemic In-Context Learning，认知型上下文学习），这是首个认知型表格基础模型，它结合了表格基础模型在表格回归方面的优势与神经过程在建模完整后验分布方面的优势。为了获得更准确的后验分布，EpICL 引入了扭曲的 Student-t 过程头，可选择性地与隐变量模型相结合，并且能够无需重新训练就迁移到新的表格基础模型上。

    arXiv:2612.04473v1 Announce Type: cross  Abstract: Tabular foundation models (TFMs) are currently redefining what is possible in tabular learning, by predicting test set labels from test inputs and the training set in one forward pass. They learn to approximate Bayesian inference, but output only the posterior mean of the conditional law $P_{Y\mid X}$, not the posterior over it. They thus give no credible interval for a functional of $P_{Y\mid X}$ such as $\mathbb E[Y|x]$, and cannot split their uncertainty into an epistemic part, which more data would remove, and an aleatoric part, which it would not. We introduce EpICL (Epistemic In-Context Learning), the first example of an epistemic TFM, which combines the advantages of TFMs for tabular regression and neural processes for modeling full posteriors. For more accurate posteriors, EpICL introduces a warped Student-t process head, which is optionally combined with a latent-variable model, and can be transferred to new TFMs without retra
    
[^28]: LOCAL：面向可扩展策略优化的局部曲率优势Logit回归

    LOCAL: Local-Curvature Advantage Logit Regression for Scalable Policy Optimization

    [https://arxiv.org/abs/2612.04462](https://arxiv.org/abs/2612.04462)

    该论文提出LOCAL方法，通过解析地消去状态相关偏移（SDO）并仅回归与策略相关的相对logit变化，使策略优化在函数逼近下保持局部Fisher几何，从而实现可扩展的策略优化。

    

    策略优化应当关注参数更新如何改变策略分布，而非其在参数空间中幅度的大小。自然策略梯度（NPG）和策略镜像下降（PMD）分别通过参数空间曲率和逐状态曲率来实现这一点，并且在表格型softmax策略下二者产生相同的Boltzmann策略更新。由于对所有logit加上一个共同常数不会改变策略，该更新只能在相差一个状态相关偏移（SDO）的意义上确定目标logit。因此，这一偏移在表格型设置中可以忽略不计，但我们证明在函数逼近情形下SDO会变得至关重要：在目标拟合时固定SDO会使曲率偏离局部Fisher几何。我们提出了LOCAL（局部曲率优势Logit回归），该方法通过解析方式将SDO消去，仅对与策略相关的相对logit变化进行回归。我们证明了所得目标函数能够保持局部Fisher几何……

    arXiv:2612.04462v1 Announce Type: new  Abstract: Policy optimization should account for how parameter updates change the policy distribution rather than their magnitude in parameter space. Natural policy gradient (NPG) and policy mirror descent (PMD) achieve this through parameter-space and state-wise curvature, respectively, and yield the same Boltzmann policy update for tabular softmax policies. This update determines the target logits only up to a state-dependent offset (SDO), since adding a common constant to all logits leaves the policy unchanged. While therefore negligible in the tabular setting, we show that the SDO becomes consequential under function approximation: fixing it during target fitting alters the curvature beyond the local Fisher geometry. We introduce LOCAL (Local-Curvature Advantage Logit Regression), which analytically profiles out the SDO and regresses only the policy-relevant relative logit changes. We show that the resulting objective preserves the local Fishe
    
[^29]: 一种用于基于叙述文本的数据包络分析的贝叶斯学习排序流水线

    A Bayesian Learning-to-Rank Pipeline for Narrative-Based Data Envelopment Analysis

    [https://arxiv.org/abs/2612.04450](https://arxiv.org/abs/2612.04450)

    本文提出了一个贝叶斯学习排序框架，将非结构化叙述文本转化为具有不确定性感知的量化绩效指标，并通过Wasserstein分布鲁棒的数据包络分析将其整合到效率评估中。

    

    问题定义：非结构化叙述文本中包含关于运营过程的有价值信息，但其定性且异质的特性限制了它们在绩效评估模型中的应用。方法论：我们开发了一个通用框架，用于将非结构化文本转化为具有不确定性感知的绩效指标，并将其整合到效率分析中。该框架首先使用预训练的嵌入模型对每条叙述文本进行编码，然后通过一种合成的决策建模方法生成成对比较及其对应的置信度分数。这些输出被用于学习排序框架中，以训练一个贝叶斯评分模型，该模型在考虑来自含噪标注和有限训练数据的不确定性的同时，能够产生跨多个绩效维度的定量评分。由于这些由人工智能生成的指标值具有不确定性，我们进一步开发了一种Wasserstein分布鲁棒的数据包络分析方法。

    arXiv:2612.04450v1 Announce Type: cross  Abstract: Problem Definition: Unstructured narratives contain valuable information about operational processes, but their qualitative and heterogeneous nature limits their use in performance evaluation models. Methodology: We develop a general framework for converting unstructured text into uncertainty-aware performance indi- cators and integrating them into efficiency analyses. The framework first encodes each narrative using a pretrained embedding model. Pairwise comparisons and associated confidence scores are then generated using a synthetic decision-modeling approach. These outputs are used within a learning-to-rank framework to train a Bayesian scoring model, which produces quantitative scores across multiple performance dimensions while accounting for uncertainty from noisy annotations and limited training data. Because these AI-generated indicator values are uncertain, we develop a Wasserstein distributionally robust data envelopment ana
    
[^30]: 理解超连接对自注意力动力学的影响：一种分岔分析

    Understanding the Effects of Hyper-Connections on Self-Attention Dynamics: A Bifurcation Analysis

    [https://arxiv.org/abs/2612.04435](https://arxiv.org/abs/2612.04435)

    本文通过推导带超连接的自注意力的连续深度ODE极限并运用分岔理论，严格揭示了超连接的可学习参数如何通过控制零不动点的双曲性决定词元表示的坍缩、发散或收敛，并给出单流情形下的闭式临界阈值。

    

    理解深度序列模型的一个核心挑战是刻画词元表示如何跨层演化：它们是坍缩、发散，还是收敛到非平凡的结构。我们针对带有超连接的Transformer研究这一问题，其可学习的跨层耦合使得表示坍缩的稳定性在解析上可处理。与标准残差连接不同，超连接引入了能够直接控制零不动点双曲性的额外参数，而双曲性使得雅可比矩阵可以决定局部稳定性，从而能够对模型底层的动力系统进行严格而精确的分岔分析。特别地，我们推导了带超连接的自注意力的连续深度ODE极限，并运用分岔理论刻画其词元动力学。对于单流情形，我们得到了闭式形式的临界阈值，并给出了条件……

    arXiv:2612.04435v1 Announce Type: cross  Abstract: A central challenge in understanding deep sequence models is characterizing how token representations evolve across layers: whether they collapse, diverge, or converge to nontrivial structures. We study this question for Transformers with hyper-connections, whose learnable cross-layer coupling makes the stability of representation collapse analytically tractable. In contrast to standard residual connections, hyper-connections introduce additional parameters that directly control the hyperbolicity of the zero fixed point, where hyperbolicity allows the Jacobian to determine local stability, thereby enabling a rigorous and precise bifurcation analysis of the dynamical system underlying the model. In particular, we derive a continuous-depth ODE limit of self-attention with hyper-connections and use bifurcation theory to characterize its token dynamics. For the 1-stream case, we obtain a closed-form critical threshold and give conditions u
    
[^31]: MORS：用于损失感知大语言模型压缩的度量正交稀疏分解

    MORS: Metric-ORthogonal Sparse Factorization for Loss-Aware LLM Compression

    [https://arxiv.org/abs/2612.04379](https://arxiv.org/abs/2612.04379)

    提出MORS框架，将二阶Fisher曲率信息融入稀疏字典学习，实现损失感知的大语言模型压缩，在多种模型和压缩比下均优于SVD基线方法。

    

    稀疏字典学习相比基于SVD的压缩方法具有优势，因为它提供了更灵活的权重表示，但损失感知的公式化方法至今仍主要局限于低秩方法。我们提出了MORS，这是一个损失感知的稀疏字典学习框架，它将来自Kronecker分解的经验Fisher近似的二阶信息同时融入到分解目标和压缩分配中。MORS直接在原始权重域中优化分解，同时约束字典在激活侧曲率度量下保持正交。该通用公式支持完整的输出侧曲率，而对角替代形式解耦了稀疏支撑的选择，并支持高效的闭式更新。在多种模型家族和压缩比下，MORS始终优于强大的基于SVD的基线方法，确立了损失感知稀疏字典压缩的优越性。

    arXiv:2612.04379v1 Announce Type: cross  Abstract: Sparse dictionary learning has shown advantages over SVD-based compression by providing a more flexible weight representation, yet loss-aware formulations have remained largely confined to low-rank methods. We introduce $\mathbf{MORS}$, a loss-aware sparse dictionary learning framework that incorporates second-order information from a Kronecker-factored empirical Fisher approximation into both the factorization objective and compression allocation. MORS optimizes the factorization directly in the original weight domain while constraining the dictionary to be orthogonal under the activation-side curvature metric. The general formulation supports full output-side curvature, while a diagonal surrogate decouples sparse support selection and admits efficient closed-form updates. Across diverse model families and compression ratios, MORS consistently outperforms strong SVD-based baselines, establishing loss-aware sparse dictionary compressio
    
[^32]: 基于锚定张量表示的神经网络非参数函数回归

    Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation

    [https://arxiv.org/abs/2612.04210](https://arxiv.org/abs/2612.04210)

    该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。

    

    我们基于锚定张量表示，为基于神经网络的非参数函数回归开发了一种新颖的误差分析框架。锚定张量表示通过基函数得分之间的交互作用来表达回归泛函，并允许任意高阶的交互作用。涉及尾部得分的交互作用集体强度的衰减控制着截断误差，而限制每个乘积中快速变化因子的数量则控制着逼近所保留项的代价。在这些条件下，我们构建了具有有界系数的ReLU网络，该网络能够为那些逼近误差对输出影响更大的因子分配更多的分辨率。对于无界的次高斯函数型输入，超额风险随样本量呈多项式速度下降。超额风险的上界与下界在仅相差样本量的对数因子范围内相匹配。一种数据驱动的复杂度惩罚最小二乘方法（摘要在此处截断）

    arXiv:2612.04210v1 Announce Type: cross  Abstract: We develop a novel error analysis framework for neural network-based nonparametric functional regression based on an anchored tensor representation. The anchored tensor representation expresses the regression functional through interactions among basis scores and allows interactions of arbitrarily high order. Decay in the collective strength of interactions involving tail scores controls truncation error. Limiting the number of rapidly varying factors within each product controls the cost of approximating the retained terms. Under these conditions, we construct ReLU networks with bounded coefficients that allocate more resolution to factors whose approximation errors have greater effects on the output. The excess risk decreases polynomially with sample size for unbounded sub-Gaussian functional inputs. The excess risk upper and lower bounds match up to logarithmic factors in the sample size. A data-driven complexity-penalized least-squ
    
[^33]: 对数凹协变量的鲁棒性定律

    A Law of Robustness for Log-Concave Covariates

    [https://arxiv.org/abs/2611.03653](https://arxiv.org/abs/2611.03653)

    本文将鲁棒性定律对协变量分布的要求从高斯集中性放宽至指数集中性，证明对数凹协变量在参数网络复杂度 Q ≤ 61n 时同样满足 √(nd/p) 的 Lipschitz 下界，并刻画了 Q ≥ n 时出现的 √(n/Q) 额外损失因子。

    

    Bubeck 与 Sellke 的普适鲁棒性定律指出：用具有 p 个实参数的函数类在噪声水平以下拟合 n 个带噪样本，会迫使 Lipschitz 常数达到 √(nd/p) 量级，即平滑插值需要付出 d 倍过参数化的代价。该定律的原证明假设协变量满足高斯型（等周）集中性。本文证明指数集中性便已足够：当 Q ≤ 61n 时，同样的阈值在相同的绝对常数下依然成立，其中 Q 度量参数网络的复杂度并包含一个置信度项。在不满足该条件的情况下，该定律仍然成立，但当 Q ≥ n 时会额外出现 √(n/Q) 量级的损失因子；当 Q ≫ n 时，对某些归一化对数凹协变量而言，这种损失确实会发生。对于这些协变量，利用 Klartag 对 KLS 常数的界，可以在 Lipschitz 下界中带 √(log d) 损失得到该结果，而最近公布的 KLS 猜想证明将消除这一损失。该论证覆盖 ψ_α……（原摘要在此处截断）

    arXiv:2611.03653v2 Announce Type: replace  Abstract: Bubeck and Sellke's universal law of robustness says that fitting $n$ noisy samples below the noise level with a class of $p$ real parameters forces a Lipschitz constant of order $\sqrt{nd/p}$: smooth interpolation costs a factor $d$ of overparametrization. Its proof assumes Gaussian-type (isoperimetric) concentration of the covariates. We show that exponential concentration suffices: the same threshold, with the same absolute constant, holds when $Q\le61\,n$, where $Q$ measures parameter-net complexity and includes a confidence term. Without this condition the law still holds, with an extra factor of order $\sqrt{n/Q}$ when $Q\ge n$; for $Q\gg n$ this loss occurs for some normalized log-concave covariates. For these covariates, Klartag's bound on the KLS constant yields the result with a $\sqrt{\log d}$ loss in the Lipschitz lower bound, which a recently announced proof of the KLS conjecture removes. The argument covers $\psi_\alpha
    
[^34]: 逼近族与去噪得分匹配的统计效率

    Approximation Families and the Statistical Efficiency of Denoising Score Matching

    [https://arxiv.org/abs/2610.36205](https://arxiv.org/abs/2610.36205)

    该论文证明了在 Ornstein-Uhlenbeck 流下对非高斯分布进行多项式得分匹配时，得分估计方差会沿多项式次数的某个子序列指数增长，且通过扩散半群平均损失（OISM）虽能降低每一固定次数的方差，却无法在足够小的时间消除这种指数不稳定性。

    

    我们研究了在由前向扩散过程的无穷小生成元的特征函数梯度所生成的有限维逼近空间上进行的得分匹配。我们比较了一维 Ornstein-Uhlenbeck 流下的多项式逼近与环面上热流下的三角多项式逼近。在 Ornstein-Uhlenbeck 设定中，我们证明：对于每一个与标准高斯分布一致可比的非高斯初始分布，渐近得分估计方差会沿多项式次数的某个子序列呈指数增长。将得分匹配损失在扩散半群下取平均——我们称之为算子信息得分匹配——可以在每个固定次数下降低方差，但在足够小的时间处并不能消除这种指数不稳定性。一个局部极小极大下界表明，当估计得分的多项式投影而非完整得分时，同样会出现这种对高次数的依赖。

    arXiv:2610.36205v1 Announce Type: new  Abstract: We study score matching over finite-dimensional approximation spaces generated by gradients of eigenfunctions of the infinitesimal generator of a forward diffusion. We compare polynomial approximation under one-dimensional Ornstein-Uhlenbeck flow with trigonometric-polynomial approximation under heat flow on the torus. In the Ornstein-Uhlenbeck setting, we show that for every non-Gaussian initial distribution uniformly comparable to the standard Gaussian, the asymptotic score-estimation variance grows exponentially along a subsequence of polynomial degrees. Averaging the score-matching loss under the diffusion semigroup, which we call operator-informed score matching (OISM), reduces the variance at each fixed degree but does not eliminate this exponential instability at sufficiently small times. A local minimax lower bound shows that the same high-degree dependence arises when estimating the polynomial projection of the score, rather tha
    
[^35]: MAEM：通过无重放、容量控制的动态专家混合来缓解类增量图学习中的近期偏差

    MAEM: Mitigating Recency Bias via a Replay-Free, Capacity-Controlled Dynamic Mixture of Experts for Class-Incremental Graph Learning

    [https://arxiv.org/abs/2610.20238](https://arxiv.org/abs/2610.20238)

    提出MAEM框架，通过为每个新会话训练并冻结专用专家、以无重放且容量受控的动态专家混合方式进行路由，从而在无需任务标识的情况下缓解类增量图学习中的近期偏差与灾难性遗忘。

    

    图神经网络在图结构数据上表现出色，但当类别按顺序依次到达时会遭受灾难性遗忘。在类增量图学习中，预测结果往往由最近学习的类别主导，从而产生严重的近期偏差。动态扩展方法可以将知识在不同会话间隔离，但许多方法假设的是任务增量设置，在测试时需要任务标识来选择分支或输出头——而这一信息在类增量学习中是无法获得的。可学习的路由器提供了一种替代方案，但在新数据上持续微调路由器可能使路由偏向最近添加的组件。我们提出了MAEM，一个面向类增量图学习的无重放、容量控制的动态专家混合框架。MAEM使用简化图卷积（SGC）构建节点表示，并为每个新会话训练一个专用专家，随后将其冻结以保护已有知识。对于无需任务ID的路由机制……（摘要原文在此处截断）

    arXiv:2610.20238v1 Announce Type: new  Abstract: Graph Neural Networks (GNNs) excel on graph-structured data but suffer catastrophic forgetting when classes arrive sequentially. In class-incremental graph learning, predictions are often dominated by recently learned classes, causing severe recency bias. Dynamic expansion can isolate knowledge across sessions, but many methods assume task-incremental settings and require task identities at test time to select branches or heads---information unavailable in class-incremental learning. Learnable routers offer an alternative, yet continual fine-tuning the router on new data can bias routing toward recent components. We propose MAEM, a replay-free, capacity-controlled dynamic mixture-of-experts framework for class-incremental graph learning. MAEM builds representations with Simplified Graph Convolution (SGC) and trains a dedicated expert for each new session, then freezes it to protect prior knowledge. For routing without task IDs or a share
    
[^36]: 主成分回归在线性回归中优于所有单调谱滤波器

    Principal Component Regression Dominates all Monotone Spectral Filters for Linear Regression

    [https://arxiv.org/abs/2609.39440](https://arxiv.org/abs/2609.39440)

    本文证明经过最优调参的主成分回归（PCR）在逐实例有限样本风险意义下优于包括梯度下降和岭回归在内的所有单调谱滤波器，从而在单调滤波器类中达到最优且可容许。

    

    我们比较了线性回归中单调谱滤波器的逐实例有限样本风险，这是一类广泛的估计器，包括主成分回归（PCR）、梯度下降（GD）和岭回归。我们证明PCR优于所有单调谱滤波器：与任何此类滤波器相比，经过最优调参的PCR的风险在所有问题上都不会大过对方一个常数因子。此外，如果该滤波器与阶梯函数分离（例如GD和岭回归），则这种优势是强的：存在某些问题实例，使得PCR的风险在样本量依赖性上比它们小一个多项式因子。我们的比较结果表明PCR在单调滤波器中是最优的，因而是可容许的，这显著扩展了Wu等人（2026）关于GD强优于岭回归的结果。从技术角度来看，我们为一般谱滤波器建立了新的上界和下界，当特化到岭回归等情形时这些界在逐实例意义上是紧的。

    arXiv:2609.39440v1 Announce Type: new  Abstract: We compare the instance-wise, finite-sample risks of monotone spectral filters for linear regression, a broad class of estimators including principal component regression (PCR), gradient descent (GD), and ridge regression. We show that PCR dominates all monotone spectral filters: compared to any such filter, the risk of optimally tuned PCR is no bigger by a constant factor for all problems. Furthermore, the dominance is strong if the filter is separated from step functions (e.g., GD and ridge): there exist problem instances for which the risk of PCR is smaller by a polynomial factor in sample size dependence. Our comparison results show that PCR is optimal and thus admissible among monotone filters, significantly extending Wu et al. (2026)'s result that GD strongly dominates ridge. From a technical perspective, we establish new upper and lower bounds for general spectral filters, which are instance-wise sharp when specialized to ridge or
    
[^37]: 改进的无海森矩阵高分辨率蒙特卡洛采样分析

    Improved Analysis for Hessian-free High-resolution Monte Carlo Sampling

    [https://arxiv.org/abs/2608.25052](https://arxiv.org/abs/2608.25052)

    本文为无海森矩阵高分辨率动力学提供了改进的显式收缩率和非渐近收敛分析，在非凸势下优于欠阻尼朗之万方法。

    

    摘要：arXiv:2608.25052v1 公告类型：交叉 摘要：无海森矩阵高分辨率（HFHR）动力学通过可逆位置扩散增强欠阻尼朗之万动力学（ULD），用于机器学习中出现的采样问题。我们在位置庞加莱不等式、加权海森矩阵和拉普拉斯界以及紧致索博列夫嵌入条件下，建立了HFHR动力学的显式定量收缩率，其中势函数不一定凸。一个适应的时间增广庞加莱不等式产生了显式速率，该速率优于欠阻尼朗之万动力学的收缩率。我们还给出了弱解构造和支撑论证的散度引理的自包含谱证明。对于基于HFHR动力学离散化方案的HFHR蒙特卡洛（HFHRMC）算法，我们使用路径空间Girsanov论证获得了非渐近收敛界和总变差距离下的显式迭代复杂度。

    arXiv:2608.25052v1 Announce Type: cross  Abstract: Hessian-free high-resolution (HFHR) dynamics augments underdamped Langevin dynamics (ULD) with reversible position diffusion for sampling problems that arise in machine learning. We establish an explicit quantitative contraction rate for HFHR dynamics under a position Poincar\'e inequality, weighted Hessian and Laplacian bounds, and a compact Sobolev embedding, where the potential function is not necessarily convex. An adapted time-augmented Poincar\'e inequality yields an explicit rate that improves upon the contraction rate of the underdamped Langevin dynamics. We also give a weak-solution construction and a self-contained spectral proof of the divergence lemma underlying the argument. For HFHR Monte Carlo (HFHRMC) algorithm, which is based on a discretization scheme of HFHR dynamics, we use a path-space Girsanov argument to obtain a non-asymptotic convergence bound and an explicit iteration complexity in total variation distance. Th
    
[^38]: 扩散模型推理时分布控制的平均场框架

    A Mean-Field Framework for Inference-Time Distributional Control of Diffusion Models

    [https://arxiv.org/abs/2608.08770](https://arxiv.org/abs/2608.08770)

    该论文提出了一个平均场框架，为扩散模型在推理阶段依据分布层面奖励进行分布控制提供了有理论保证的方法。

    

    扩散模型越来越多地被用作可控采样器，其生成结果可以在推理阶段根据选定的奖励函数进行引导。虽然此类奖励通常定义在单个样本上，但在许多应用中，人们希望根据分布层面的奖励进行引导，例如利用总体层面的信息进行校准，或促进生成结果的多样性。在这两种情况下，简单地将奖励梯度融入模型动力学虽然往往有效，但对采样所得的分布几乎缺乏理论保证。对于逐点奖励，近期的研究已尝试通过粒子重加权来开发一个有原则的框架，以逼近指定的倾斜分布。然而，针对分布奖励的类似且有理论依据的方法目前仍然缺失。在这项工作中，我们将推理时的分布控制表述为在平均场框架下逼近一个倾斜的测度……

    arXiv:2608.08770v2 Announce Type: replace-cross  Abstract: Diffusion models are increasingly used as controllable samplers, whose generations can be steered at inference time according to a chosen reward function. While such rewards are typically defined on individual samples, for many applications it is desirable to steer according to distribution-level rewards, for example to calibrate with population-level information or to encourage diversity. In both cases, simply incorporating the reward gradient into the dynamics, while often effective, comes with few theoretical guarantees on the sampled distribution. For pointwise rewards, recent work has therefore sought to develop a principled framework for targeting a prescribed tilted distribution using particle reweighting. However, an analogous theoretically-grounded approach for distributional rewards is currently lacking. In this work, we formulate inference-time distributional control as targeting a tilted measure under a mean-field f
    
[^39]: 结构化维度匹配变分跨维推断

    Structured Dimension-Matching Variational Transdimensional Inference

    [https://arxiv.org/abs/2608.05607](https://arxiv.org/abs/2608.05607)

    该论文提出了SM-VTI方法，通过构建树直接在模型特定空间中定义联合近似，结合可逆映射、条件流与局部归一化概率，实现了比CoSMIC更灵活的跨维贝叶斯变分推断，并支持精确枚举或随机路径采样的反向KL训练。

    

    变分跨维推断（VTI）通过CoSMIC归一化流将基于流的变分推断扩展到了跨维贝叶斯推断。CoSMIC通过将所有模型填充至最大维度，从而实现单一的跨维流。我们提出了结构化维度匹配变分跨维推断（SM-VTI），该方法直接在模型特定的空间中定义联合近似。构建树为每个模型提供唯一的路径。每条边首先复制指定的共享坐标，并通过可逆映射构造新坐标，然后应用条件流。局部归一化的停止概率和子节点选择概率定义了模型的质量，而共享的条件流学习其余的几何结构。SM-VTI通过精确枚举或随机路径采样支持反向KL散度训练。在鲁棒变量选择、系统发育模型选择和非线性有向无环图等任务上……

    arXiv:2608.05607v2 Announce Type: replace-cross  Abstract: Variational transdimensional inference (VTI) has extended flow-based variational inference to transdimensional Bayesian inference via CoSMIC normalizing flows. CoSMIC enables a single transdimensional flow by saturating all models to the maximum dimension. We introduce structured dimension-matching variational transdimensional inference (SM-VTI), which defines a joint approximation directly in the model-specific spaces. A construction tree gives each model a unique path. Each edge first copies designated shared coordinates and constructs new coordinates through an invertible map, then applies a conditional flow. Locally normalized stopping and child-selection probabilities define model masses, while a shared conditional flow learns the remaining geometry. SM-VTI supports reverse-KL training by exact enumeration or stochastic path sampling. Across robust variable selection, phylogenetic model selection, and nonlinear directed ac
    
[^40]: 随机干预效应的校准贝叶斯推断

    Calibrated Bayesian Inference for Stochastic Intervention Effects

    [https://arxiv.org/abs/2608.02924](https://arxiv.org/abs/2608.02924)

    本文提出一种无需改变先验或拟合算法的简单后处理校正方法，使非参数贝叶斯方法对光滑随机干预效应的推断满足半参数Bernstein-von Mises定理，从而获得渐近有效且频率派覆盖率渐近正确的可信区间。

    

    因果推断正日益超越由确定性处理分配定义的经典因果效应（如平均处理效应），扩展到随机干预效应，这类效应可以削弱正值性要求并具有更强的政策相关性。非参数贝叶斯模型因其灵活性和内在的不确定性传播特性，对估计这些效应很有吸引力，但其后验不确定性对于感兴趣的因果效应而言未必是良好校准的。我们开发了一种简单的后处理校正方法，可以在不改变先验或拟合算法的情况下直接应用于后验样本。我们证明，对于一大类光滑随机干预，校正后的后验能够产生渐近有效的推断以及具有渐近有效频率派覆盖率的可信区间；形式上，它满足一个半参数Bernstein-von Mises定理。该理论涵盖的干预……

    arXiv:2608.02924v2 Announce Type: replace-cross  Abstract: Causal inference increasingly extends beyond classical causal effects defined by deterministic treatment assignments, such as the average treatment effect, to stochastic intervention effects that can weaken positivity requirements and offer greater policy relevance. Nonparametric Bayesian models are attractive for estimating these effects due to their flexibility and inherent uncertainty propagation, but this posterior uncertainty need not be well calibrated for the causal effect of interest. We develop a simple post-processing correction that can be applied to posterior samples without changing the prior or fitting algorithm. We prove that, for a broad class of smooth stochastic interventions, the corrected posterior yields asymptotically efficient inference and credible intervals with asymptotically valid frequentist coverage; formally, it satisfies a semiparametric Bernstein-von Mises theorem. The theory covers interventions
    
[^41]: 策略性特征选择

    Strategic Feature Selection

    [https://arxiv.org/abs/2606.18867](https://arxiv.org/abs/2606.18867)

    该论文开创了对“通过特征选择实现策略性分类”及其与岭正则化交互作用的形式化研究，主要发现是仅依据特征的可操纵性来排除单个特征通常是次优的。

    

    当算法预测器在医疗保健等高风险领域为资源分配提供依据时，这些预测器必须考虑输入特征被策略性操纵的问题。典型的解决方案是重新设计预测器本身，以显式地应对策略性交互。然而在实践中，决策者往往只能调整现有预测流程中较为粗粒度的控制手段。例如，医疗机构通常根据感知到的可操纵性来决定排除哪些特征，同时使用标准的正则化程序来缩减保留特征的系数。在这项工作中，我们开创了通过特征选择实现策略性分类的形式化研究，并考察了其与岭正则化的交互作用。我们的主要发现是，仅根据特征自身的可操纵性来排除单个特征通常是次优的。我们对特征的

    arXiv:2606.18867v2 Announce Type: replace  Abstract: When algorithmic predictors inform resource allocation in high-stakes domains such as healthcare, these predictors must account for strategic manipulation of input features. The typical solution is to redesign the predictor itself to explicitly account for strategic interactions. In practice, however, decision makers are often constrained to adjusting coarser levers within existing prediction pipelines. For example, healthcare organizations often select which features to exclude based on perceived manipulability, while using standard regularization procedures to shrink the coefficients of retained features. In this work, we initiate a formal study of strategic classification through feature selection and its interaction with ridge regularization. Our main finding is that excluding individual features based on their manipulability alone is generally suboptimal. We provide a fine-grained characterization of the performance of a feature
    
[^42]: Wasserstein随机变量：最优传输的统计分析

    Wasserstein random variables: Statistical analysis for optimal transport

    [https://arxiv.org/abs/2605.21365](https://arxiv.org/abs/2605.21365)

    该论文提出了Wasserstein随机变量的统计框架，通过在随机测度的Wasserstein空间上引入 $L^2$ 结构并将其提升至黎曼几何层面，将最优传输理论扩展至统计不确定性场景，并自然推广了随机梯度流动力学。

    

    最优传输为研究概率测度空间提供了一个本质上几何化且高度结构化的框架，为当代统计学、机器学习和生成建模提供了丰富的理论工具。然而在实际应用中，所关注的测度几乎从不是精确已知的，这就需要一种能够考虑统计不确定性的最优传输理论。我们构建了这样一个框架，将经典理论提升至Wasserstein随机变量的设定中。我们在随机测度的Wasserstein空间上引入了 $L^2$ 空间，通过刻画距离与测地几何，证明了该空间继承了Wasserstein空间的形式黎曼结构。这一结构诱导出以Wasserstein梯度流为样本路径的随机流，使其成为随机梯度流动力学的自然推广。我们汇集了关于最优传输机制的统计一致性结果。

    arXiv:2605.21365v2 Announce Type: replace-cross  Abstract: Optimal transport provides an inherently geometric and highly structured framework for studying spaces of probability measures, supplying a rich theoretical toolkit for contemporary statistics, machine learning, and generative modelling. In applications, however, the measures of interest are almost never known precisely, calling for a theory of optimal transport that accounts for statistical uncertainty. We construct such a framework, lifting the classical theory to the setting of Wasserstein random variables. We introduce the $L^2$ over Wasserstein space of random measures, establishing that it inherits the formal Riemannian structure of the Wasserstein space by characterising distances and geodesic geometry. The structure induces random flows with Wasserstein gradient flow sample paths, making it the natural extension for random gradient flow dynamics. We ensemble statistical consistency results for the optimal transport mach
    
[^43]: MaxSketch：基于随机投影的流数据鲁棒基数估计

    MaxSketch: Robust Distinct Counting in Streams via Random Projections

    [https://arxiv.org/abs/2605.15571](https://arxiv.org/abs/2605.15571)

    提出基于随机高斯投影的最大线性概要 MaxSketch，利用学习型表示中的几何结构，在噪声流数据的鲁棒基数估计问题上大幅改进了内存消耗，突破了此前 Õ(√n/ε) 字内存的理论限制。

    

    arXiv:2605.15571v2 公告类型：replace-cross 摘要：当重复元素完全相同时，估计数据流中不同元素的个数（基数估计）问题已被充分研究。然而在现代应用场景中，观测数据是高维且含噪声的，同一对象的重复实例只是近似相似——例如，同一个人的不同图像在像素层面可能有显著差异。诸如 HyperLogLog 之类的经典概要结构依赖于相同元素具有一致的哈希值，因此在这种场景下会失效。近期关于一般度量空间中鲁棒基数估计的研究给出了使用 Õ(√n/ε) 字内存的算法，并证明了一般噪声数据集的 Ω(√n) 比特内存下界。我们证明，在学习型表示中普遍存在的几何结构下，可以显著改善内存保证。我们提出了 MaxSketch，一种由随机高斯投影构建的简单最大线性概要，并证明它能够……（摘要在此处被截断）

    arXiv:2605.15571v2 Announce Type: replace-cross  Abstract: Estimating the number of distinct elements in a data stream is well understood when repeated elements are identical. In modern settings, however, observations are high-dimensional and noisy, so repeated instances of the same object are only approximately similar -- for example, different images of the same individual may vary significantly at the pixel level. Classical sketches such as HyperLogLog rely on consistent hash values for identical elements and break down in this regime. Recent work on robust distinct counting in general metric spaces gives algorithms that use $\tilde O(\sqrt n/\varepsilon)$ words of memory and proves an $\Omega(\sqrt n)$-bit lower bound for general noisy datasets. We show that substantially improved memory guarantees are possible under geometric structure common in learned representations. We introduce MaxSketch, a simple max-linear sketch built from random Gaussian projections, and prove that it suc
    
[^44]: 自正则化学习方法

    Self-Regularized Learning Methods

    [https://arxiv.org/abs/2603.17160](https://arxiv.org/abs/2603.17160)

    本文提出了“自正则化”这一通用分析框架，无需显式正则化即可刻画梯度下降、镜像下降和邻近点等算法的隐式复杂度控制机制，并证明只需算法满足自正则化性质即可获得极小极大最优的统计收敛速率。

    

    我们提出了一个基于“自正则化”概念的用于分析学习算法的通用框架，该框架刻画了无需显式正则化即可实现的隐式复杂度控制。这一工作的动机来自先前的观察：许多算法（如基于梯度下降的学习）都表现出隐式正则化现象。简而言之，对于一个自正则化算法，其预测器的复杂度本质上由达到相同经验风险的最简单比较函数的复杂度所控制。我们将该框架应用于（近似）正则化经验风险最小化、（预条件化的）Banach空间镜像下降算法（该算法涵盖了经典的Hilbert空间梯度下降）以及邻近点算法。基于自正则化的概念，我们对这类算法进行了全面的统计分析，包括极小极大最优速率，此时只需证明该算法是自正则化的即可——所有其余的要求……

    arXiv:2603.17160v2 Announce Type: replace-cross  Abstract: We introduce a general framework for analyzing learning algorithms based on the notion of self-regularization, which captures implicit complexity control without requiring explicit regularization. This is motivated by previous observations that many algorithms, such as gradient-descent based learning, exhibit implicit regularization. In a nutshell, for a self-regularized algorithm the complexity of the predictor is inherently controlled by that of the simplest comparator achieving the same empirical risk. We apply this framework to (approximate) regularized empirical risk minimization, (pre-conditioned) Banach space mirror descent, which covers classic Hilbert space gradient descent, and proximal point algorithms. Building on self-regularization, we provide a thorough statistical analysis of such algorithms including minmax-optimal rates, where it suffices to show that the algorithm is self-regularized -- all further requiremen
    
[^45]: 阶梯机制：任意维度下差分隐私的最优加性噪声

    Staircase Mechanisms: Optimal Additive Noise for Differential Privacy in Any Dimension

    [https://arxiv.org/abs/2601.14597](https://arxiv.org/abs/2601.14597)

    该论文证明了对于任意维度和任何范数单调代价函数，阶梯机制在所有满足相同隐私保证的与查询无关的加性机制中是最优的，并通过凸重排理论与受控理论将高维噪声优化问题几何化归约为极值点恰为阶梯密度的一维径向对称凸密度族问题。

    

    我们延续了关于差分隐私中阶梯机制最优性的研究工作。对于任意维度 $n$ 和任何范数单调的代价函数，我们证明了阶梯机制在所有满足相同隐私保证的、与查询无关的加性机制中最小化期望代价，这一结果推广并统一了 Geng 和 Viswanath 的工作，以及 Kulesza、Suresh 和 Wang 最近对 Geng、Kairouz、Oh 和 Viswanath 工作的扩展。我们的证明利用了凸重排理论和受控理论，建立了一种几何归约方法，将 $n$ 维噪声密度上的优化问题化归为一维紧致凸的径向对称密度族上的优化问题，而该密度族的极值点恰好就是阶梯密度。

    arXiv:2601.14597v2 Announce Type: replace-cross  Abstract: We continue a line of work on the optimality of the staircase mechanisms in differential privacy. For arbitrary dimension $n$ and any norm-monotone cost function, we prove that a staircase mechanism minimizes expected cost among all query-independent additive mechanisms satisfying the same privacy guarantees, generalizing and unifying Geng and Viswanath and Kulesza, Suresh, and Wang's recent extension of Geng, Kairouz, Oh, and Viswanath. Our proof leverages convex rearrangement theory and majorization to establish a geometric reduction of the optimization over $n$-dimensional noise densities to a one-dimensional compact convex family of radially symmetric densities, whose extreme points are precisely the staircase densities.
    
[^46]: 基于分数扩散模型的高维投影滤波

    Projection-based filtering in high dimensions via score-based diffusions

    [https://arxiv.org/abs/2510.23197](https://arxiv.org/abs/2510.23197)

    该论文的核心贡献是提出了一种基于分数匹配扩散模型的方法来估计观测值向低维流形的度量投影，从而在高维空间中实现对潜在信号的去噪与滤波。

    

    我们研究从含噪观测 $Y$ 中恢复潜在信号 $X$ 的问题。$X$ 的未知分布 $\mathbb{P}^X$，特别是其支撑集 $\mathscr{M}$，只能通过大量独立同分布的观测样本获得。我们进一步假设 $\mathscr{M}$ 是高维欧几里得空间 $\mathbb{R}^d$ 中的低维子流形。作为滤波器或去噪器 $\widehat{X}$，我们提出了 $Y$ 到流形 $\mathscr{M}$ 的度量投影 $\pi_{\mathscr{M}}(Y)$ 的一个估计量。为了计算该估计量，我们研究了一个辅助半参数模型，在该模型中 $Y$ 是通过向 $X$ 添加各向同性拉普拉斯噪声而得到的。通过在相应的扩散模型中使用分数匹配，我们获得了该模型下贝叶斯后验分布 $\mathbb{P}^{X|Y}$ 的估计量。我们的主要理论结果表明，在高维 $d$ 的极限情形下，该后验分布 $\mathbb{P}^{X|Y}$ 集中于……（原文摘要在此处截断）

    arXiv:2510.23197v2 Announce Type: replace-cross  Abstract: We consider the problem of recovering a latent signal $X$ from its noisy observation $Y$. The unknown law $\mathbb{P}^X$ of $X$, and in particular its support $\mathscr{M}$, are accessible only through a large sample of i.i.d.\ observations. We further assume $\mathscr{M}$ to be a low-dimensional submanifold of a high-dimensional Euclidean space $\mathbb{R}^d$. As a filter or denoiser $\widehat X$, we suggest an estimator of the metric projection $\pi_{\mathscr{M}}(Y)$ of $Y$ onto the manifold $\mathscr{M}$. To compute this estimator, we study an auxiliary semiparametric model in which $Y$ is obtained by adding isotropic Laplace noise to $X$. Using score matching within a corresponding diffusion model, we obtain an estimator of the Bayesian posterior $\mathbb{P}^{X \mid Y}$ in this setup. Our main theoretical results show that, in the limit of high dimension $d$, this posterior $\mathbb{P}^{X\mid Y}$ is concentrated near the de
    
[^47]: 基于核方法的形状约束非参数检验

    Kernel-Based Nonparametric Tests For Shape Constraints

    [https://arxiv.org/abs/2510.16745](https://arxiv.org/abs/2510.16745)

    本文提出基于核方法的非参数检验，在只能从带噪声且可能间接的收益观测中推断函数的情形下检验单调性与凸性形状约束，并在弱相依条件下给出有限样本界与联合单侧Wald检验。

    

    经济学和金融学中的许多假设天然地以未知函数的形状来表述。典型的例子包括预期收益相对于市场风险或债券期限的单调性，以及定价核作为市场回报函数的凸性。我们发展了基于核方法的非参数检验，用于在潜在函数只能从带噪声且可能是间接的收益观测中推断的情形下检验单调性与凸性。我们在弱相依条件下推导了收益估计的有限样本界，并基于潜在函数在预先指定点处的导数构造了联合单侧Wald检验。这些检验在序列相关下渐近有效，且对固定形式的违背具有一致性。实证上，我们发现股票市场中若干表面上偏离理论预测的现象在统计上并不显著。对于国库券，期限溢价上升……

    arXiv:2510.16745v4 Announce Type: replace-cross  Abstract: Many hypotheses in economics and finance are naturally expressed in terms of the shape of unknown functions. Prominent examples include the monotonicity of expected returns with respect to market risk or bond maturity and the convexity of the pricing kernel as a function of the market return. We develop kernel-based nonparametric tests of monotonicity and convexity when the underlying functions can be inferred only from noisy and possibly indirect payoff observations. We derive finite-sample bounds for payoff estimation under weak dependence and construct a joint one-sided Wald test based on the derivatives of the underlying function at prespecified points. The tests are asymptotically valid under serial dependence and consistent against fixed violations. Empirically, we find that several apparent departures from theoretical predictions in equity markets are not statistically significant. For Treasury bills, maturity premia ris
    
[^48]: 可解释的网络辅助随机森林+

    Interpretable Network-assisted Random Forest+

    [https://arxiv.org/abs/2509.15611](https://arxiv.org/abs/2509.15611)

    本文提出了一种基于随机森林泛化（RF+）的可解释网络辅助模型族，在实现极具竞争力的预测精度的同时，通过直接从模型参数和结构推导出的内在可解释性度量，弥合了网络辅助预测中预测性能与可解释性之间的差距。

    

    机器学习算法通常假设训练样本是相互独立的。当数据点通过网络相互连接时，样本之间产生的依赖性既是挑战（降低了有效样本量），也是机遇（可以利用网络邻居的信息来改进预测）。目前已有多种利用这一机遇的方法，但其中许多方法（包括图神经网络）不易解释，限制了其在理解模型如何进行预测方面的实用性。其他方法，如网络辅助线性回归，虽然具有可解释性，但预测性能往往较差。我们通过提出一族基于随机森林泛化（RF+）构建的灵活的网络辅助模型来弥合这一差距，该模型实现了极具竞争力的预测精度，并且可以通过直接从模型参数和结构推导出的内在可解释性度量来加以理解。

    arXiv:2509.15611v2 Announce Type: replace-cross  Abstract: Machine learning algorithms often assume that training samples are independent. When data points are connected by a network, the induced dependency between samples is both a challenge, reducing effective sample size, and an opportunity to improve prediction by leveraging information from network neighbors. Multiple methods taking advantage of this opportunity are available, but many, including graph neural networks, are not easily interpretable, limiting their usefulness for understanding how models make predictions. Others, such as network-assisted linear regression, are interpretable but often yield worse prediction performance. We bridge this gap by proposing a family of flexible network-assisted models built upon a generalization of random forests (RF+), which achieves highly-competitive prediction accuracy and can be understood through intrinsic interpretability measures, derived directly from the model parameters and stru
    
[^49]: 基于依赖网络的投资组合设计：成对广义预测误差方差分解（GFEVD）的理论与实证评估

    Dependency Network-Based Portfolio Design: A Theoretical and Empirical Assessment of Pairwise GFEVD

    [https://arxiv.org/abs/2507.20039](https://arxiv.org/abs/2507.20039)

    本研究从理论和实证两方面系统评估了成对GFEVD网络相较于皮尔逊相关网络在股票组合选择中的价值，建立了最小生成树等价性与稳定性条件，并发现尽管网络结构逐周变化，所选股票组合仍具有较高的稳定性。

    

    本研究探讨成对广义预测误差方差分解（GFEVD）能否在同期皮尔逊相关性之外，为股票投资组合选择提供额外信息。我们建立了成对GFEVD与绝对新息相关性产生等价最小生成树（MST）的条件，并推导了在边成本扰动下网络结构和股票选择保持稳定性的充分条件。我们进一步开发了滚动窗口估计误差界限，用以刻画依赖关系中抽样误差与时间变化之间的权衡。基于451只美国股票和293个每周构建日期的数据，我们在相同的投资组合构建规则和交易规则下，将GFEVD网络与绝对值及带符号的皮尔逊相关网络进行比较。尽管估计的MST在全部876组相邻周比较中均发生变化，但在194个案例中所选的五只股票组合保持不变。

    arXiv:2507.20039v2 Announce Type: replace-cross  Abstract: This study examines whether pairwise Generalized Forecast Error Variance Decomposition (GFEVD) provides additional information for equity portfolio selection beyond contemporaneous Pearson correlation. We establish the conditions under which pairwise GFEVD and absolute innovation correlation produce equivalent Minimum Spanning Trees (MSTs), and derive sufficient conditions for network and stock selection stability under perturbations in edge costs. We further develop a rolling-window estimation error bound that characterizes the trade-off between sampling error and time variation in dependence relationships. Using 451 U.S. stocks and 293 weekly formation dates, we compare GFEVD networks with absolute and signed Pearson networks under common portfolio construction and trading rules. Although the estimated MSTs change across all 876 adjacent-week comparisons, the selected five-stock sets remain unchanged in 194 cases. Under the p
    
[^50]: 自适应选择数据学习的泛化界与停止规则

    Generalization Bounds and Stopping Rules for Learning with Adaptively Selected Data

    [https://arxiv.org/abs/2505.07367](https://arxiv.org/abs/2505.07367)

    本文利用覆盖数和Wasserstein模糊集为自适应选择训练数据的学习方法（如主动学习、半监督学习、老虎机和提升方法）证明了不依赖自适应数据分布假设的通用泛化界，并据此提出了任意时刻有效的停止规则以保证算法的样本外性能。

    

    许多学习方法，包括主动学习、半监督学习、多臂老虎机和提升方法，都会根据先前学习到的参数自适应地选择训练数据。本文研究了这些方法从其自适应选择的样本中泛化的能力问题。特别地，我们利用覆盖数和Wasserstein模糊集为这类方法证明了通用的泛化界。我们的结果不依赖于关于自适应选择数据（通常未知）分布的任何假设；它们只要求初始样本满足独立同分布，以及这些方法实现方式上的一些可验证的条件。我们对收敛解和有限迭代解都证明了相关结果。后者具有任意时刻有效性，从而为希望保证其学习算法样本外性能的实践者提供了停止规则。我们通过实例说明了我们的界和停止规则。

    arXiv:2505.07367v2 Announce Type: replace  Abstract: Many learning methods, including active learning, semi-supervised learning, bandits, and boosting, adaptively select training data in light of previously learned parameters. This article addresses the question of how well these methods can generalize from their adaptively selected samples. In particular, we prove universal generalization bounds for this class of methods using covering numbers and Wasserstein ambiguity sets. Our results do not rely on any assumptions about the (often unknown) distribution of adaptively selected data; they only require the initial sample to be i.i.d., along with some verifiable conditions on how these methods are implemented. We prove results for both convergent and finite-iteration solutions. The latter are anytime valid, thereby giving rise to stopping rules for a practitioner seeking to guarantee the out-of-sample performance of their learning algorithm. We illustrate our bounds and stopping rules f
    
[^51]: 面向图神经网络的基于能量的认知不确定性

    Energy-based Epistemic Uncertainty for Graph Neural Networks

    [https://arxiv.org/abs/2406.04043](https://arxiv.org/abs/2406.04043)

    该论文提出GEBM——一种基于能量的后验方法，通过聚合图扩散产生的不同结构层级上的能量来量化图神经网络的认知不确定性，并提供证据性解释以显著提升预测鲁棒性，可适用于任意预训练GNN。

    

    在具有相互依赖数据（如图数据）的领域中，量化图神经网络（GNN）的认知不确定性具有挑战性，因为不确定性可能出现在不同的结构尺度上。现有技术忽略了这一问题，或者仅区分结构感知与结构无关的不确定性，而没有将二者结合为单一的度量。我们提出了GEBM，一种基于能量的模型（EBM），通过聚合由图扩散自然产生的不同结构层级上的能量，提供高质量的不确定性估计。与基于logit的EBM不同，我们通过正则化能量函数，可证明地在模型潜空间中诱导出可积的密度。我们还为该EBM引入了一种证据性解释，显著提升了GNN的预测鲁棒性。我们的框架是一种简单有效的后验方法，可适用于任何预训练的GNN，并且对各种分布偏移都十分敏感。

    arXiv:2406.04043v4 Announce Type: replace  Abstract: In domains with interdependent data, such as graphs, quantifying the epistemic uncertainty of a Graph Neural Network (GNN) is challenging as uncertainty can arise at different structural scales. Existing techniques neglect this issue or only distinguish between structure-aware and structure-agnostic uncertainty without combining them into a single measure. We propose GEBM, an energy-based model (EBM) that provides high-quality uncertainty estimates by aggregating energy at different structural levels that naturally arise from graph diffusion. In contrast to logit-based EBMs, we provably induce an integrable density in the model's latent space by regularizing the energy function. We introduce an evidential interpretation of our EBM that significantly improves the predictive robustness of the GNN. Our framework is a simple and effective post hoc method applicable to any pre-trained GNN that is sensitive to various distribution shifts. 
    

