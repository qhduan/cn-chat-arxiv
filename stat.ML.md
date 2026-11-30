# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Local Matters: Calibration Requirements in Online Conformal Forecasting](https://arxiv.org/abs/2611.37953) | 本文提出局部校准要求（LCR）指出ACI在局部运营窗口和分布突变下预测区间仍会反复失效，并据此提出局部自适应保形推断（LACI）来改进在线保形预测的局部可靠性。 |
| [^2] | [Agnostic Online Learning with Reliable Abstention](https://arxiv.org/abs/2611.37947) | 该论文首次在对抗性注入模型下研究了不可知在线学习，提出了对具有有界括号数的函数类在面对疏忽型和自适应型对手时，能同时保证次线性超额误分类误差与次线性弃权误差的在线算法。 |
| [^3] | [Curvature-Matched Exploration: High-Probability $\widetilde{O}(\sqrt{dT})$ Regret for Adversarial Linear Bandits on the Euclidean Ball](https://arxiv.org/abs/2611.37836) | 本文提出一种曲率匹配探索算法，使欧氏球上的对抗性线性老虎机以高概率实现 $\widetilde{O}(\sqrt{dT})$ 的遗憾界，同时每轮仅需 $O(d)$ 的时间与内存。 |
| [^4] | [Universality of certifiably 1-Lipschitz ReLU networks](https://arxiv.org/abs/2611.37762) | 本文证明在逐层权重矩阵范数不超过1的约束下，普通ReLU网络即可在紧集上一致逼近所有维度的1-Lipschitz向量值映射，无需特殊激活函数或架构，且该证明已在Lean 4中通过形式化验证。 |
| [^5] | [Disagreeing for All the Wrong Reasons](https://arxiv.org/abs/2611.37730) | 该论文证明集成成员间分歧所携带的额外错误信息受与集成规模倒数成正比的量约束，即成员越多虽越易区分状态，但分歧作为错误识别信号的价值反而随之衰减。 |
| [^6] | [Policy Learning via Active Preference Collection with Applications to AI Prompt Routing](https://arxiv.org/abs/2611.37600) | 本文提出了一种基于成对偏好反馈的主动学习框架，通过按不确定性自适应采样比较和构建鲁棒决策策略，在模型可能误设的情况下实现了极小极大最优的遗憾保证，并成功应用于从有限人类偏好反馈中为不同任务选择最佳AI模型的提示路由。 |
| [^7] | [When is simple target encoding optimal? Moment exactness for sparse categorical features, and the limits of estimating their information](https://arxiv.org/abs/2611.37578) | 该论文证明：当类别特征满足可交换性（目标率与类别出现频次无关）时，匹配前两阶矩的 beta 先验使简单目标编码在低频类别上恰为贝叶斯最优，但矩检验表明 23 个真实特征中有 21 个违反该假设，此时最优先验须从多出现一次的类别中估计。 |
| [^8] | [TokAudit: Auditing What Extra Capacity Buys in Time-Series Tokenizers](https://arxiv.org/abs/2611.37477) | 提出TokAudit框架，通过噪声重放将时序分词器额外容量带来的重建误差改善分解为状态分量与噪声相关分量，发现容量增加的增益主要源于噪声相关部分，且输出方差增大甚至可能恶化单次采样的状态误差。 |
| [^9] | [Calibration in Context: A Case Study with Score Decompositions](https://arxiv.org/abs/2611.37445) | 该研究通过分数分解案例表明，仅关注校准误差可能掩盖整体预测性能的大幅下降，并提出基于保序回归及其线性插值的重校准方法，在不损失校准效果的前提下提升预测性能。 |
| [^10] | [Comments on "Surrogate Modeling for Bayesian Optimization Beyond a Single Gaussian Process"](https://arxiv.org/abs/2611.37423) | 本文指出EGP-TS贝叶斯优化方法的核心理论证明存在多个问题而无法成立，原作者的修订版也未能解决这些问题，导致其所有遗憾界限的证明（包括并行设置）均失效。 |
| [^11] | [MD-BED: Coordinating Multiple Designers in Bayesian Experimental Design](https://arxiv.org/abs/2611.37272) | 该论文提出了多设计者贝叶斯实验设计（MD-BED）这一新范式，研究多个设计者在去中心化执行、仅依赖本地历史的条件下如何协调实验选择，并通过信息论协调差距形式化了个体策略可能集体获取冗余信息的问题。 |
| [^12] | [A fairness threshold is not a portable standard: a statistical protocol for auditing algorithmic decisions about people in places](https://arxiv.org/abs/2611.37270) | 本文提出了一个基于贝叶斯差异度量BFair的六步审计协议，用于在结果地理聚集且位置携带受保护身份信息的场景下，对算法决策进行严谨的公平性审计。 |
| [^13] | [B-Fair - A Bayesian spatial individual fairness framework](https://arxiv.org/abs/2611.37218) | 该论文提出了B-Fair框架，将受保护属性建模为潜在的随机空间过程并把不确定性传递到最终估计中，首次在个体层面实现了考虑空间依赖性的贝叶斯算法公平性评估。 |
| [^14] | [Learning Sufficient Extensions of Linear Causal Abstractions](https://arxiv.org/abs/2611.37190) | 该论文提出了最小充分扩展的概念与RSE算法，在仅有低层因果图和部分抽象变量、缺乏高层次数据的条件下，能够学习保证因果充分性且无冗余变量的线性因果抽象。 |
| [^15] | [The $t$-spacing test for a spiked tensor](https://arxiv.org/abs/2611.37188) | 本文研究了无需已知噪声水平的 $t$-间距检验在尖峰张量信号检测中的功效，证明其漏检概率可被非中心 Student 分布精确界定并按 $\lambda^2$ 指数衰减，且当维度 $d$ 增大时功效趋近于已知方差检验的最优速率下界。 |
| [^16] | [Bottleneck strata for bounds on probabilities of causation from combined experimental and observational data](https://arxiv.org/abs/2611.37116) | 提出一种基于信息瓶颈的分层方法，通过组合实验与观察数据，为因果概率提供有效且尽可能窄的边界，并从理论上刻画了边界宽度损失与条件互信息之间的关系。 |
| [^17] | [Anytime-Valid Model Evaluation with Selective Queries: Top-K Identification and Target Qualification](https://arxiv.org/abs/2611.37108) | 本文提出PACE序贯评估框架，通过凸锥投影构造能消除问题效应的检验收益并借助e-process投注进行假设检验，实现了任意时刻统计有效的Top-K模型识别与目标模型资格判定，并通过选择性查询策略大幅降低评估成本。 |
| [^18] | [Symmetry Slippage in Equivariant ML: Creation, Computation, and Corrections](https://arxiv.org/abs/2611.36912) | 本文首次系统研究了等变机器学习中“对称性滑移”现象（即实际实现的对称性与规定对称性不符），通过子架构分解框架识别了三种无意产生滑移的机制，并在九个研究领域中发现该现象，同时探讨了其估计与修正方法。 |
| [^19] | [A Majorization-Minimization Algorithm for Robust Clustering under the L$_2$E Criterion](https://arxiv.org/abs/2611.36817) | 本文提出一种基于极大-极小化（MM）原理的高效优化算法，将L₂E稳健估计准则成功应用于聚类，无需手动修剪数据或调节超参数即可实现稳健的多变量聚类。 |
| [^20] | [svylearn: Design-consistent statistical learning, calibration, and inference for complex surveys](https://arxiv.org/abs/2611.36783) | svylearn是一个R包，通过按初级抽样单元划分数据、在训练折内进行加权学习与超参数调优、以及嵌套折外重新校准，为复杂概率调查样本提供设计一致的统计学习、概率校准与有效的不确定性量化。 |
| [^21] | [Revive What Pays: Evidence-Weighted Net-Gain Revival for Mini-Batch k-Means](https://arxiv.org/abs/2611.36708) | 该论文将小批量k均值中的中心“复活”决策视为不确定性下的决策问题，通过对估计值按证据强度向总体收缩（Gamma-Poisson速率、经验贝叶斯成本比、精度加权Paule-Mandel先验对数收益），并采用后验中位数作为判据，仅当分裂的预测收益很可能超过移除的预测成本时才移动中心，从而克服了现有基于成本规则对小型或年轻聚类估计不可靠的问题。 |
| [^22] | [Unsupervised learning of physical concepts via causal representation learning](https://arxiv.org/abs/2611.36683) | 该论文提出了首个专为物理系统设计的对比式因果表征学习框架，证明了在标准实验设计条件即可满足的前提下物理潜在因果变量的可识别性，并在从经典力学到量子场论的多种系统中验证了其有效性。 |
| [^23] | [How many dimensions do networks need? A minimum description length approach](https://arxiv.org/abs/2611.36674) | 本文提出利用黎曼梯度下降最大化贝叶斯后验来推断双曲空间图嵌入，并借助最小描述长度（MDL）原则自动选择最优维度，在D>2时能准确恢复合成图的真实维度，且计算时间少于现有最先进算法。 |
| [^24] | [On the use of missing data indicators and pattern submodels in prediction problems with partially observed predictors](https://arxiv.org/abs/2611.36653) | 该论文系统比较了缺失数据指示变量法与模式子模型法在预测变量部分缺失的二元结局临床预测中的表现，阐明了其与完整病例建模的理论联系，并通过模拟实验将其与单一及多重插补方法的预测性能进行了对比评估。 |
| [^25] | [Bayesian Neural Factor Copula Model for Spatial Data](https://arxiv.org/abs/2611.36610) | 该论文提出贝叶斯神经因子copula（BNFC）模型，将潜因子建模为由均匀随机变量和空间位置驱动的神经网络，使因子效应能在强度、形状和符号上随空间变化，同时保留一维积分的可计算性并能逼近任意因子分布。 |
| [^26] | [Neural Network Operators, Shape Properties, Iteration and Associated Markov Chains](https://arxiv.org/abs/2611.36527) | 该论文通过递归平均构造保持对称性、单调性和单位分解性质的紧支撑核来生成神经网络算子，证明其导数可用有限差分表示从而保持单调性与高阶凸性，并利用不可约、非周期、可逆的有限马尔可夫链的平稳分布，对归一化算子迭代的极限及唯一不变概率测度给出了显式刻画和概率解释。 |
| [^27] | [Minimax Optimal Regret Bound for Adversarial MDPs with Unknown Transitions](https://arxiv.org/abs/2611.36511) | 该论文提出了首个以高概率达到 $\widetilde O(H\sqrt{SAT})$ 后悔界的算法，解决了在老虎机反馈下具有对抗性损失和未知转移的表格MDP在线学习中长期存在的与下界之间的差距。 |
| [^28] | [Outputs Converge Faster than Hidden States in Trained Deep ResNets](https://arxiv.org/abs/2611.36345) | 该论文证明了在凸损失下，训练后的深度ResNet的输出以 $1/L+1/\sqrt{LM}+D/(LM)$ 的速率收敛到无限宽深极限，解决了Chaintron、Chizat和Maass的上界猜想，并指出基于损失Hessian诱导的几何度量比欧氏距离更适合刻画这种收敛。 |
| [^29] | [Navigating the Boolean Hypercube: Sharpness-Aware Minimization Directly in Discrete Loss Landscapes](https://arxiv.org/abs/2611.36343) | 提出 Hamming-SAM——首个原生运行在布尔超立方体上的锐度感知优化器，用 k 比特汉明球取代欧几里得球并配合贪心上升与位翻转下降，直接在离散损失地形中最小化锐度以提升二值神经网络的泛化能力，并给出由离散交互海森矩阵刻画的近似保证与收敛界。 |
| [^30] | [Proxy-Manifold-Guided Denoising for Training-Free Adaptation of VLMs](https://arxiv.org/abs/2611.36237) | 该论文提出源独立域适应（SIDA）框架，主张将VLM预测优化与下游分类器训练解耦，并通过代理流形引导去噪实现免训练的视觉语言模型适应。 |
| [^31] | [Sharp Dimension-Dependent Rates for Gaussian Mixtures with an Unknown Common Covariance](https://arxiv.org/abs/2611.36146) | 该论文精确刻画了高斯位置混合中未知共同协方差的统计代价，证明混合测度与协方差的极小极大最优估计速率分别为 1∧(d/n)^(1/(4k)) 和 1∧(d/n)^(1/(2k))，且由单一估计量无对数损失地同时实现，无需任何分离条件或最小混合权重假设。 |
| [^32] | [A unified interpretable choice modelling framework with non-linear utility functions](https://arxiv.org/abs/2611.36136) | 本文提出了一个由系数函数、聚合函数、概率函数和损失函数四个组件构成的通用可解释选择建模框架，展示了梯度提升能够建模完全可解释的非线性系数，从而将参数线性模型与混合机器学习-离散选择模型统一起来。 |
| [^33] | [Latent Class Concept Bottleneck Models](https://arxiv.org/abs/2611.36090) | 提出潜类概念瓶颈模型（LC-CBM），将概念建模为依赖输入的乘积伯努利分布混合，从而实现精确的似然和精确的贝叶斯干预，使概念纠正能够有效传播到相关概念，并在多个数据集上达到与基线相当或更优的准确率和最有效的干预效果。 |
| [^34] | [Minimal Confidence Interval for heavy-tailed means](https://arxiv.org/abs/2611.36050) | 该论文通过放松anytime要求并采用组合论证，构造了与样本量无关的重尾均值置信区间，其宽度达到最优阶 $(\log(1/\delta)/n)^{\min\{1/2,\,\epsilon/(1+\epsilon)\}}$ 且渐近匹配理论下界。 |
| [^35] | [EPR-NF: Simulation-Free Learning of Non-Equilibrium Energy Landscapes with Self-Bootstrapping Normalizing Flows](https://arxiv.org/abs/2611.35996) | 提出EPR-NF，一种基于自举归一化流的无模拟方法，可直接从给定漂移场学习高维随机系统的非平衡能量景观，并通过结合自采样EPR损失与HJB残差的增强损失显著提升精度。 |
| [^36] | [EngressionTS: Turning Deep Time Series Models into Probabilistic Forecasters](https://arxiv.org/abs/2611.35695) | 提出EngressionTS通用框架，将engression分布学习方法与深度时间序列架构相结合，使标准深度学习模型无需分布假设、显式分位数估计或额外校准阶段，即可直接输出概率预测区间。 |
| [^37] | [Releasing Low-Carbon Concrete Mixes on Model Predictions: A Case Study of Miscalibration at the Selected Mix and of Release Protocols with a Guaranteed Failure Rate](https://arxiv.org/abs/2611.35497) | 该论文通过案例研究揭示了依据高斯过程预测挑选低碳混凝土配合比会系统性地选中强度被高估的配合比，并提出基于加权共形预测的放行协议，在不假设模型正确的情况下也能在有限样本内保证放行失效率有上界。 |
| [^38] | [Generalization of Sharpness-Aware Minimization with Interpolating Neural Networks](https://arxiv.org/abs/2611.35400) | 本文利用算法稳定性框架，为插值神经网络中的锐度感知最小化（SAM）建立了避免维度依赖因子的泛化误差界，证明当网络宽度足够大时全批次SAM的泛化差距可控。 |
| [^39] | [Selective Inference for Shapley-Based Feature Selection in Nonlinear Regression Models: A Loss-Reduction Approach](https://arxiv.org/abs/2611.35326) | 本文针对非线性回归中基于Shapley值的特征选择提出了选择性推断方法，通过将特征重要性得分表示为响应变量的二次型并利用二次不等式刻画选择事件，推导出精确的条件检验以实现有效的统计推断。 |
| [^40] | [Testing Homogeneity of Conditional Distributions: A $U$-Statistic Based on Flow Matching](https://arxiv.org/abs/2611.35320) | 该论文提出一种基于流匹配向量场的 U 统计量检验方法，将条件分布相等性检验转化为条件矩约束检验，可处理多变量响应与协变量且协变量分布不同的情形，并在原假设下具有渐近标准正态性。 |
| [^41] | [Flat oceans: vast convex invariance at the end of training](https://arxiv.org/abs/2611.35280) | 本文发现并刻画了“平坦海洋”——参数空间中网络输出保持不变的大型高维凸区域，并提出了一种在多项式时间内运行、基于简单线性代数的构造性方法，可精确描述训练末期出现的广阔不变区域。 |
| [^42] | [Conf-Guard: Dynamic Multi-Turn Jailbreak Detection with Conformal Guarantees](https://arxiv.org/abs/2611.35088) | 提出Conf-Guard框架，通过动态追踪对话中演变的标量分数并在超过阈值时终止对话来检测多轮越狱攻击，同时提供无分布假设的保形保证。 |
| [^43] | [The Geometry of Multiclass Classification: From Primal-Dual Probability Coordinates to Euclidean Realization](https://arxiv.org/abs/2611.35070) | 本文揭示了独热—softmax—交叉熵框架的几何结构，证明概率分布与相对logits构成Legendre对偶的耦合描述，其中方向决定类别决策、半径控制预测集中程度，从而将概率坐标与神经网络的欧几里得特征空间统一起来。 |
| [^44] | [The Dynamics of Spectral Bias in Operator Learning](https://arxiv.org/abs/2611.34988) | 该论文的核心发现是：算子学习中的谱偏差本质上由训练更新核的特征基决定而非波数基——误差沿核的小特征值方向收缩，光滑激励下所有线性与非线性模型都呈现高波数方向的谱偏差，而白噪声激励下线性模型可完全学到算子、非线性模型则在与训练样本耦合相关的慢方向上残留误差。 |
| [^45] | [A Kernel Framework for Linear Operator Equations](https://arxiv.org/abs/2611.31626) | 该论文提出了一个统一的再生核希尔伯特空间框架，将带非局部项或异质约束的线性算子方程的求解归结为单个线性系统，并借助Nyström近似降低大规模配置点问题的计算成本。 |
| [^46] | [The Value of Labels in Data Selection for Least Squares](https://arxiv.org/abs/2611.28169) | 该论文量化了最小二乘数据选择中“看到标签”的价值：仅用特征的最优选择者最坏情况超额损失率为 $d\kappa/n$，而利用标签可将主导常数改善至 $d\kappa/2$，即在低维（$d\le4$）情形下标签恰好带来两倍的收益。 |
| [^47] | [Elliptic Sampling: Optimal Interpolant Schedules for Gaussians and Beyond](https://arxiv.org/abs/2611.18542) | 该论文提出了一种基于复化ODE轨迹解析性质的插值调度设计新框架，通过保角映射精确求解得到由雅可比椭圆函数参数化的保方差椭圆调度族，并结合Zolotarev最优有理函数逼近构建了能根据目标分布条件数自适应优化的新采样算法Zoloflow。 |
| [^48] | [A Sensitivity Framework for Assessing External Validity](https://arxiv.org/abs/2611.16242) | 该论文提出了一个基于优化的部分识别敏感性分析框架，使研究者能够在站点数量有限的条件下，借助灵活的仿射参数限制（如效应层级原则）评估实验结果的外部有效性，并针对由此产生的估计量开发了新的去偏方法。 |
| [^49] | [Sharp Covering-Number Bounds for Feedforward ReLU Networks via Parameter Symmetries](https://arxiv.org/abs/2611.15300) | 本文完整刻画了ReLU网络的参数对称性（正通道缩放与通道置换），证明商化这些对称性可得到紧致的覆盖数上界——指数从参数量S降至S-H并再除以置换因子G，且匹配下界证实了该界的最优性。 |
| [^50] | [Poisson Super Learning For Survival And Competing Risks On A Discretized Time Scale](https://arxiv.org/abs/2611.03256) | 该论文提出泊松超级学习器，利用分段常数风险模型与泊松似然的对应关系，通过泊松元学习器几何式组合候选风险学习器，实现右删失数据下可扩展的生存与竞争风险预测。 |
| [^51] | [Learning without relearning physical symmetry: an SO(3)-equivariant convolutional network (CNN) on the sphere](https://arxiv.org/abs/2610.23821) | 本文提出了一种专为HEALPix球面像素化设计的SO(3)等变卷积神经网络，利用可操纵滤波器、平行移动和自旋加权特征实现可证明的精确等变性，使网络无需消耗训练数据来学习物理对称性。 |
| [^52] | [Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data](https://arxiv.org/abs/2610.06297) | 该论文在基于分布匹配的非配对前向算子估计中引入清晰图像一侧的重建比较——要求真实退化图像经可微即插即用算法重建后的分布匹配清晰图像分布——从而约束那些仅靠测量分布匹配几乎无法约束、却被逆问题试图恢复的被抑制成分，使算子估计更可靠地服务于逆问题求解。 |
| [^53] | [PACE: Plug-and-Play Contextual Embedding for Feature Screening with Pretrained Tabular Foundation Models](https://arxiv.org/abs/2609.23574) | PACE通过在特征打分规则前插入冻结的预训练表格基础模型编码器，将特征扩展为高维上下文表示，从而以极小的额外成本显著提升高维表格数据的特征筛选效果和下游预测性能。 |
| [^54] | [TabPFN-3.5: Technical Report](https://arxiv.org/abs/2609.17895) | TabPFN-3.5 是一款新的旗舰表格基础模型，在标准及非独立同分布、多模态、高基数、宽表等实际表格任务上全面超越 TabPFN-3 和现有基线，并提供了速度提升最高 3 倍的 TabPFN-3.5-Fast 和增强多模态能力的 TabPFN-3.5-Plus 变体。 |
| [^55] | [Econometrics with Pre-Trained Embeddings for Unstructured Data](https://arxiv.org/abs/2607.17378) | 本文针对经济学家使用预训练深度学习模型提取嵌入向量作为协变量这一流行做法，提供了理论基础，并提出“可迁移性”等充分条件，以解决预训练模型跨任务适用性不明和嵌入函数识别困难这两大问题。 |
| [^56] | [Accelerated Mixing Time of Randomized Hamiltonian Monte Carlo](https://arxiv.org/abs/2607.12902) | 本文证明了理想化随机化哈密顿蒙特卡洛在均匀、三角、指数等广泛的对数凹积分时间分布下，对满足 Talagrand 不等式的对数凹目标具有加速混合保证，总期望积分时间仅为 $(1/\sqrt{\alpha})\log(1/\varepsilon)$ 量级。 |
| [^57] | [Decision-calibrated prediction sets for robust power system operations](https://arxiv.org/abs/2606.02081) | 该论文提出决策校准的条件多变量预测集作为电力系统鲁棒调度的不确定性集，通过两步框架将集合位置与形状的似然学习同集合大小校准相分离，避免了传统覆盖率校准导致集合过大和运行成本升高的问题。 |
| [^58] | [The Complexity Router: Cost-Aware Foundation Model Deployment for Time Series Forecasting](https://arxiv.org/abs/2605.24381) | 提出一种推理前的“复杂度路由器”，仅依据谱熵、变异系数、季节自相关和趋势强度四个历史特征，将每条时间序列分配给基础模型或轻量级专门模型，在保持甚至提升预测精度的同时大幅降低基础模型的推理成本。 |
| [^59] | [TabPFN-3: Technical Report](https://arxiv.org/abs/2605.13986) | TabPFN-3在合成数据上预训练，将表格基础模型的最先进性能扩展至百万行规模数据集，以单次前向传播在速度和精度上全面超越调优后的梯度提升树等基线模型，并将优势拓展至时间序列、关系型和表格文本数据。 |
| [^60] | [Fit CATE Once: Model-Assisted Randomization Tests Without Sample Splitting](https://arxiv.org/abs/2605.09116) | 该论文提出了一种无需样本分割的模型辅助随机化检验方法，通过从残差化结果的协方差结构中估计无符号CATE，成功结合了随机化检验的有效推断能力与灵活处理效应模型捕捉效应异质性的能力。 |
| [^61] | [Active Multiple-Prediction-Powered Inference](https://arxiv.org/abs/2605.08429) | 提出AM-PPI方法，在统一部署预算下将每个实例分配给成本适宜的多个预测器子集、按残差不确定性采样金标准标签并重新加权预测以最小化方差，从而实现无偏且渐近有效的置信区间。 |
| [^62] | [Random Matrix Theory of Early-Stopped Gradient Flow: A Transient BBP Scenario](https://arxiv.org/abs/2604.18450) | 该论文建立了早停梯度流的随机矩阵理论，将学习过程刻画为一次瞬态的BBP相变——即孤立信号特征值短暂地从噪声体谱中分离、随后在过拟合阶段被重新吞没，从而解释了训练中信号先显现后被淹没的普遍现象。 |
| [^63] | [Amortizing Maximum Inner Product Search with Learned Support Functions](https://arxiv.org/abs/2603.08001) | 本文提出摊销式MIPS方法，利用“MIPS值函数是键集合的支撑函数”这一关键洞察，训练两个互补的神经网络——回归支撑函数的SupportNet和直接回归最优键的KeyNet——来直接预测MIPS的解，从而摊销重复求解的计算成本。 |
| [^64] | [Rich Insights from Cheap Signals: Efficient Evaluations via Tensor Factorization](https://arxiv.org/abs/2603.02029) | 该论文提出一种基于张量分解的统计模型，先用廉价自动评分数据预训练提示与生成模型的潜在表示，再通过少量人工标注进行校准对齐，从而实现样本高效、对自动评分器质量鲁棒的细粒度模型评估。 |
| [^65] | [Efficient Targeted Maximum Likelihood Estimators for Two-Phase Design Problems](https://arxiv.org/abs/2602.24131) | 该论文在随机粗化假设下，基于两阶段设计数据的半参数理论，回顾了广义耙式估计与IPCW-TMLE等现有方法，并提出了一类新的基于TMLE框架的估计量以提升估计效率。 |
| [^66] | [Privacy Amplification Persists under Unlimited Synthetic Data Release](https://arxiv.org/abs/2602.04895) | 本文证明对于线性生成器，即使发布无限数量的合成记录，隐私放大效应依然存在，从而突破了以往放大保证仅在模型维度远超发布记录数的渐近情形下才成立的限制。 |
| [^67] | [Deep classifier kriging for probabilistic spatial prediction of air quality index](https://arxiv.org/abs/2512.23474) | 提出深度分类器克里金（DCK）这一无分布假设的深度学习框架，结合非参数数据融合机制，实现对非高斯AQI场的高精度概率空间预测。 |
| [^68] | [Provably Efficient Sample Complexity for Robust CMDP](https://arxiv.org/abs/2511.07486) | 本文针对鲁棒约束马尔可夫决策过程（RCMDP），通过引入将剩余效用预算纳入状态的增广状态空间并据此提出鲁棒约束价值迭代方法，首次建立了可证明高效的样本复杂度保证。 |
| [^69] | [Conformal Inference for Open-Set and Imbalanced Classification](https://arxiv.org/abs/2510.13037) | 该论文针对开集与高度不平衡分类提出了新的保形预测方法，通过引入检验新标签的保形 p 值以及优先稀有类的选择性样本划分方案，在仅假设可交换性的条件下保证边际覆盖率，并显著提升预测集的有效性。 |
| [^70] | [GyroSwin: 5D Surrogates for Gyrokinetic Plasma Turbulence Simulations](https://arxiv.org/abs/2510.07314) | 本文提出GyroSwin，首个可扩展的5D神经代理模型，通过将层次化视觉Transformer扩展至5维来建模非线性回旋动理学等离子体湍流模拟，捕捉降阶模型忽略的物理现象，并准确估计湍流热输运。 |
| [^71] | [Predictively Oriented Posteriors](https://arxiv.org/abs/2510.01915) | 本文提出了一种新的统计原则——预测导向后验分布，它以预测能力为核心来表达不确定性，能够收敛到预测最优的模型平均，在预测意义上优于经典和广义贝叶斯方法，并能根据模型误设程度自适应调整，在不发生误设时向真实模型集中，在存在误设时稳定为体现不可约减不确定性的非退化分布。 |
| [^72] | [Alternative Graph Neural Networks: Synergizing GEV Models and Deep Learning for Travel Mode Choice Modeling](https://arxiv.org/abs/2509.07123) | 该论文提出备选图神经网络（Alt-GNNs），通过“备选图”结构在神经网络架构中显式编码选择备选方案之间的依赖关系，将GEV模型（多项Logit、嵌套Logit等）与深度学习统一融合，用于出行方式选择建模。 |
| [^73] | [Asymptotically exact variational flows via involutive MCMC kernels](https://arxiv.org/abs/2506.02162) | 本文提出了一种从对合MCMC核构建免调参、渐近精确变分流的通用方法，其核心是把对合MCMC核表示为可逆保测度的迭代随机函数系统，由此得到三个具有可证明全变差收敛性的新变分族，且所需理论假设显著弱于MixFlows等现有方法。 |
| [^74] | [Strategic Classification with Randomised Classifiers](https://arxiv.org/abs/2502.01313) | 该论文提出让学习者承诺并公开一个分类器上的分布、在每次预测时随机采样分类器，证明了最优随机化分类器不劣于最优确定性分类器，给出了其严格更优的充分条件，并将改进归因于混合分类器阻止策略性博弈的三种机制。 |
| [^75] | [Class flipping for uplift modeling and Heterogeneous Treatment Effect estimation on imbalanced RCT data](https://arxiv.org/abs/2412.10009) | 该论文提出了一种通过翻转部分记录类别值来应对不均衡RCT数据的新方法，用于增益建模和异质处理效应估计，该方法既不会扭曲预测效应，也无需额外校准。 |
| [^76] | [The Price of Failure Risk: Clipped Barrier Policy Gradients with Convex Regularization](https://arxiv.org/abs/2411.19193) | 提出截断势垒策略梯度框架，将截断水平 m 解释为失败风险的“价格”，证明训练价值可精确分解为失败前效用、余量成本与价格×风险三部分，并在凸正则化下实现了总体训练流的指数收敛。 |
| [^77] | [Conditional regression for the Nonlinear Single-Variable Model](https://arxiv.org/abs/2411.09686) | 本文提出了一种针对非线性单变量组合模型的条件回归估计方法，通过响应切片和局部主成分分析克服了高维预测变量下的维度灾难。 |
| [^78] | [On the Heavy-Tailed Theory of Stochastic Gradient Descent for Deep Neural Networks](https://arxiv.org/abs/1912.00018) | 本文挑战了SGD梯度噪声服从高斯分布的传统假设，基于广义中心极限定理指出梯度噪声实际收敛于重尾的α稳定分布，并据此提出用Lévy运动驱动的SDE来分析深度神经网络中的SGD这一新理论框架。 |
| [^79] | [Robust Fitted-Q-Evaluation and Iteration under Sequentially Exogenous Unobserved Confounders.](http://arxiv.org/abs/2302.00662) | 提出了一种在顺序外源未观察到的混淆因素下的强健策略评估和优化方法，使用正交化的强健Fitted-Q迭代，并添加了分位数估计的偏差校正。 |

# 详细

[^1]: 局部性至关重要：在线保形预测中的校准要求

    Local Matters: Calibration Requirements in Online Conformal Forecasting

    [https://arxiv.org/abs/2611.37953](https://arxiv.org/abs/2611.37953)

    本文提出局部校准要求（LCR）指出ACI在局部运营窗口和分布突变下预测区间仍会反复失效，并据此提出局部自适应保形推断（LACI）来改进在线保形预测的局部可靠性。

    

    本文强调了局部校准要求（LCR）对于用于实时、风险感知决策支持的概率预测模型的重要意义。我们首先形式化了概率预测模型校准要求的不同粒度层次，并从这些要求的角度分析了现有模型。我们表明，虽然自适应保形推断（ACI）满足全局校准要求，但它仅在有限程度上满足LCR，尤其是在突然的分布偏移情况下。然而，运营决策是在较短的局部运营窗口上做出的，在此期间，即使长期覆盖率达标，预测区间（PI）也可能反复失效。这就要求采用局部评估指标来量化PI在运营窗口内失效的频率和严重程度。受此分析启发，我们提出了局部自适应保形推断（LACI），一种简化……

    arXiv:2611.37953v1 Announce Type: cross  Abstract: This paper emphasizes the significance of the Local Calibration Requirement (LCR) for probabilistic forecasting models used in real-time, risk-aware decision support. We first formalize different granularities of calibration requirements for probabilistic forecasting models and analyze existing models through the lens of these requirements. We show that, while Adaptive Conformal Inference (ACI) meets the global calibration requirement, it satisfies the LCR only to a limited extent, particularly under sudden distribution shifts. However, operational decisions are made over short time local operational windows, during which Prediction Intervals (PIs) may fail repeatedly even when the long-run coverage is on target. It necessitates the adoption of local evaluation metrics that quantify how often, and how severely, PIs fail within operating windows. Motivated by this analysis, we propose Locally Adaptive Conformal Inference (LACI), a simpl
    
[^2]: 具有可靠弃权的不可知在线学习

    Agnostic Online Learning with Reliable Abstention

    [https://arxiv.org/abs/2611.37947](https://arxiv.org/abs/2611.37947)

    该论文首次在对抗性注入模型下研究了不可知在线学习，提出了对具有有界括号数的函数类在面对疏忽型和自适应型对手时，能同时保证次线性超额误分类误差与次线性弃权误差的在线算法。

    

    我们研究了对抗性注入模型（Goel、Hanneke、Moran 和 Shetty，2023）中的在线学习问题，其中每个实例要么是从未知分布中独立同分布抽取的，要么是一次任意的对抗性注入。学习器永远不知道哪些轮次是对抗性的，但可以在对抗性注入上弃权而不受惩罚。学习器的目标是在独立同分布的实例上实现尽量少的总误分类次数和尽量少的弃权次数。该模型介于由 VC 维刻画的经典统计学习与由 Littlestone 维刻画的对抗性在线学习之间。与以往主要关注可实现场景的工作不同，我们考虑了一种允许任意标签的不可知形式。我们提出了一种在线算法，对于具有有界括号数的函数类，在面对疏忽型对手和自适应型对手时，均能保证次线性的超额误分类误差和次线性的弃权误差。

    arXiv:2611.37947v1 Announce Type: cross  Abstract: We study online learning in the adversarial injection model (Goel, Hanneke, Moran, and Shetty, 2023), where each instance is either drawn i.i.d. from an unknown distribution or is an arbitrary adversarial injection. The learner never knows which rounds are adversarial, but may abstain without penalty on adversarial injections. The learner's goal is to make few total misclassifications and few abstentions on i.i.d. instances. This model lies between classical statistical learning, governed by the VC dimension, and adversarial online learning, governed by the Littlestone dimension. Unlike prior work, which has largely focused on the realizable setting, we consider an agnostic formulation that allows arbitrary labels. We present an online algorithm that guarantees sublinear excess misclassification error and sublinear abstention error, against oblivious and adaptive adversaries, for function classes that admit bounded bracketing number wi
    
[^3]: 曲率匹配探索：欧氏球上对抗性线性老虎机的高概率 $\widetilde{O}(\sqrt{dT})$ 遗憾界

    Curvature-Matched Exploration: High-Probability $\widetilde{O}(\sqrt{dT})$ Regret for Adversarial Linear Bandits on the Euclidean Ball

    [https://arxiv.org/abs/2611.37836](https://arxiv.org/abs/2611.37836)

    本文提出一种曲率匹配探索算法，使欧氏球上的对抗性线性老虎机以高概率实现 $\widetilde{O}(\sqrt{dT})$ 的遗憾界，同时每轮仅需 $O(d)$ 的时间与内存。

    

    我们研究 $d$ 维欧氏单位球上具有精确标量反馈的对抗性线性老虎机问题，提出了一个算法，在面对任意不可预知的自适应对手时，以高概率获得 $\widetilde{O}(\sqrt{dT})$ 的任意时刻遗憾界，且每轮仅需 $O(d)$ 的时间与内存。通过将探索分布的二阶矩与球面对数障碍函数的逆 Hessian 矩阵相匹配，每个比较器的估计损失差的方差可以通过其与领先者的平方距离被显式控制。随后，通过偶尔对累积估计量进行收缩，算法可以在遗憾界中获得与该平方距离成比例的“收益”。对整个球的一致控制则通过鞅扩张论证来实现，避免了朴素覆盖方法在控制估计偏差时引入的 $\sqrt{d}$ 因子。一个基于累积局部平方损失的二阶界以及相关项……（摘要在此截断）

    arXiv:2611.37836v1 Announce Type: new  Abstract: We study adversarial linear bandits on the $d$-dimensional Euclidean unit ball with exact scalar feedback, giving an algorithm attaining $\widetilde{O}(\sqrt{dT})$ anytime regret against every nonanticipating adaptive adversary, with high probability, and using $O(d)$ time and memory per round. By matching the second moment of the exploratory distribution to the inverse Hessian of the spherical log-barrier, the variance of each comparator's estimated loss difference can be explicitly controlled through its squared distance from the leader. Then, by occasionally contracting the accumulated estimate, the algorithm can earn credit proportional to that same squared distance in the regret bound. Uniform control over the ball then follows through a martingale dilation argument, avoiding the $\sqrt{d}$ naive covering introduces when controlling estimator deviation. A second-order bound in the cumulative local squared losses and a term associate
    
[^4]: 可证明1-Lipschitz的ReLU网络的普适性

    Universality of certifiably 1-Lipschitz ReLU networks

    [https://arxiv.org/abs/2611.37762](https://arxiv.org/abs/2611.37762)

    本文证明在逐层权重矩阵范数不超过1的约束下，普通ReLU网络即可在紧集上一致逼近所有维度的1-Lipschitz向量值映射，无需特殊激活函数或架构，且该证明已在Lean 4中通过形式化验证。

    

    计算神经网络的Lipschitz常数是NP难问题，在实际网络规模下难以求解。因此，可证明1-Lipschitz的ReLU网络通常在一种可处理的逐层证书下进行训练：每个权重矩阵被约束为范数不超过1。实验和负面的表示结果表明，这一充分条件过于苛刻，促使研究者在同样的逐层范式下探索其他激活函数和架构以提升性能。然而，这些方法中没有一个被证明对于带欧几里得范数的向量值映射具有普适性。我们证明，事实上，在该约束下的普通ReLU网络，对于所有的输入维数d和输出维数m，在紧集上一致稠密于从R^d到R^m的1-Lipschitz映射空间中。我们的证明已在Lean 4和Mathlib中完成了形式化验证。

    arXiv:2611.37762v1 Announce Type: new  Abstract: Computing the Lipschitz constant of a neural network is NP-hard and intractable at practical network sizes. Certifiably 1-Lipschitz ReLU networks are therefore typically trained under a tractable layer-wise certificate: every weight matrix is constrained to have norm at most one. Experiments and negative representation results suggested that this sufficient condition is overly restrictive, motivating other activations and architectures under the same layer-wise paradigm to improve performance. Yet none of these is known to be universal for vector-valued maps with Euclidean norms. We prove that, in fact, plain ReLU networks under this constraint are dense, uniformly on compact sets, in the 1-Lipschitz maps R^d -> R^m, for all d and m. Our proof has been formally verified in Lean 4 with Mathlib.
    
[^5]: 因种种错误理由而产生的分歧

    Disagreeing for All the Wrong Reasons

    [https://arxiv.org/abs/2611.37730](https://arxiv.org/abs/2611.37730)

    该论文证明集成成员间分歧所携带的额外错误信息受与集成规模倒数成正比的量约束，即成员越多虽越易区分状态，但分歧作为错误识别信号的价值反而随之衰减。

    

    审查者只能检查分类器决策中很小的一部分，因此一个有用的不确定性评分必须把分类器的错误决策排到审查队列的最前面。集成模型为此提供了两种信号：平均预测的熵，以及成员之间的分歧。我们在固定分类器标签的前提下对二者进行比较。在一个双状态高斯logit模型中，当成员散布的方差在不同状态之间存在差异时，散布可以帮助识别错误。主要结果将可归因于散布的条件错误概率变化限定在一个与集成规模倒数成正比的量之内。因此，增加更多成员可以使状态更容易区分，但同时也削弱了分歧所提供的额外错误信息。该结果针对基于平均logit进行的分类。此外，基于平均概率的仿真实验涵盖了3至50个成员的集成、五种散布比率以及每种设置下200次重复实验。在10%的审查预算下，分歧……

    arXiv:2611.37730v1 Announce Type: new  Abstract: Reviewers can inspect only a small fraction of a classifier's decisions, so a useful uncertainty score must bring its errors to the front of the queue. An ensemble offers two signals for this task, the entropy of its mean prediction and disagreement among its members. We compare them with the classifier's labels held fixed. In a two-regime Gaussian logit model, member scatter can help identify errors when its variance differs between regimes. The main result bounds the change in conditional error probability attributable to scatter by a quantity proportional to the inverse of ensemble size. More members can therefore make the regime easier to distinguish while reducing the extra error information it provides. This result concerns classification by the mean logit. Separately, simulations using mean probabilities cover ensembles of 3 to 50 members, five scatter ratios and 200 repeated studies per setting. At a 10\% review budget, disagreem
    
[^6]: 通过主动偏好收集的策略学习及其在AI提示路由中的应用

    Policy Learning via Active Preference Collection with Applications to AI Prompt Routing

    [https://arxiv.org/abs/2611.37600](https://arxiv.org/abs/2611.37600)

    本文提出了一种基于成对偏好反馈的主动学习框架，通过按不确定性自适应采样比较和构建鲁棒决策策略，在模型可能误设的情况下实现了极小极大最优的遗憾保证，并成功应用于从有限人类偏好反馈中为不同任务选择最佳AI模型的提示路由。

    

    从有限的人类成对偏好反馈中识别出每个任务的最佳AI模型，是模型评估与路由中的一个关键挑战。在本文中，我们提出了一个利用成对偏好反馈进行上下文最佳臂识别的主动学习框架。我们首先设计了一种自适应的成对比较策略来优化数据获取。具体而言，我们不采用均匀采样候选对的方式，而是根据各比较的相对不确定性迭代地进行采样。在自适应收集的偏好数据基础上，我们随后开发了一种鲁棒的决策策略，该策略在潜在模型误设的情况下仍能保持可靠的性能。在理论方面，我们在仅要求底层奖励估计器具有半参数收敛速度的条件下，建立了极小极大最优的遗憾保证。我们进一步通过大量的模拟研究以及在三个真实世界LLM评估数据集上的实验验证了我们的理论结果。

    arXiv:2611.37600v1 Announce Type: new  Abstract: Identifying the best AI model for each task from limited human pairwise preference feedback is a key challenge in model evaluation and routing. In this paper, we propose an active learning framework for contextual best-arm identification using pairwise preference feedback. We first design an adaptive pairwise comparison strategy that optimizes data acquisition. Specifically, instead of uniformly sampling candidate pairs, we iteratively sample comparisons according to their relative uncertainties. Building upon the adaptively collected preference data, we then develop a robust decision policy that maintains reliable performance under potential model misspecification. Theoretically, we establish minimax-optimal regret guarantees while requiring only semiparametric convergence rates for the underlying reward estimators. We further validate our theoretical results through extensive simulation studies and experiments on three real-world LLM e
    
[^7]: 简单目标编码何时最优？稀疏类别特征的矩精确性及其信息量估计的极限

    When is simple target encoding optimal? Moment exactness for sparse categorical features, and the limits of estimating their information

    [https://arxiv.org/abs/2611.37578](https://arxiv.org/abs/2611.37578)

    该论文证明：当类别特征满足可交换性（目标率与类别出现频次无关）时，匹配前两阶矩的 beta 先验使简单目标编码在低频类别上恰为贝叶斯最优，但矩检验表明 23 个真实特征中有 21 个违反该假设，此时最优先验须从多出现一次的类别中估计。

    

    目标编码用目标率的平滑估计来替换高基数类别特征的每个水平。我们探讨：当大多数测试样本落在仅被见过零次、一次或两次的水平上时，任何编码器能做到多好、简单编码器在真实数据上会遗漏什么，以及该特征所携带的信息量 I(X;Y) 在此情形下能否被估计。在 n 次观测之后，贝叶斯预测仅依赖于先验的前 n+1 个矩。因此，当水平的目标率不依赖于其出现频次（可交换性）时，与两个矩相匹配的 beta 先验在至多见过一次的水平上恰好就是 oracle（贝叶斯最优）；当没有任何水平被见过超过两次时，II 型最大似然可以渐近地恢复它。一个矩检验在 23 个真实特征中的 21 个上拒绝了可交换性。在没有可交换性假设时，对于见过 n 次的水平，oracle 先验是“见过 n+1 次的水平中目标率的分布”；这一偏移产生了一个可以从……读取的修正（原文摘要在此处截断）。

    arXiv:2611.37578v1 Announce Type: cross  Abstract: Target encoding replaces each level of a high-cardinality categorical feature by a smoothed estimate of the target rate. We ask how well any encoder can do when most test rows fall on levels seen zero, one or two times, what a simple encoder misses on real data, and whether the information $I(X;Y)$ the feature carries can be estimated in this regime. The Bayes prediction after $n$ observations depends only on the first $n+1$ moments of the prior. Hence, when a level's target rate does not depend on its popularity (exchangeability), a beta prior matched to two moments is exactly the oracle on levels seen at most once, and type-II maximum likelihood recovers it asymptotically when no level is seen more than twice. A moment test rejects exchangeability on 21 of 23 real features. Without it, the oracle prior for levels seen $n$ times is the law of the target rate among levels seen $n+1$ times; this shift yields a correction read off the si
    
[^8]: TokAudit：审计时序分词器中额外容量所换取的收益

    TokAudit: Auditing What Extra Capacity Buys in Time-Series Tokenizers

    [https://arxiv.org/abs/2611.37477](https://arxiv.org/abs/2611.37477)

    提出TokAudit框架，通过噪声重放将时序分词器额外容量带来的重建误差改善分解为状态分量与噪声相关分量，发现容量增加的增益主要源于噪声相关部分，且输出方差增大甚至可能恶化单次采样的状态误差。

    

    当额外的分词器容量降低了重建误差时，究竟什么得到了改善？我们提出了TokAudit，一个用于衡量已训练时序分词器中额外容量所能带来何种收益的框架。给定一个已知或声明的状态以及条件观测噪声模型，TokAudit通过噪声重放将边际重建增益分离为条件均值状态分量和噪声相关分量，并将该分解结果与实际占用率、占用率匹配的高斯参考以及独立测量的下游效用一并报告。在重建误差与占用率近似匹配的条件下进行训练对比，可以揭示出可复现的组成差异。在不同的容量水平上，即使条件均值响应已逐渐逼近真实状态，输出方差仍可能增大到足以恶化单次采样的状态误差。尽管在所测试的逐点编解码器中，增益主要与噪声相关，但窗口压缩瓶颈会使增益转向以状态为主导。

    arXiv:2611.37477v1 Announce Type: new  Abstract: What improves when additional tokenizer capacity reduces reconstruction error? We introduce TokAudit, a framework for measuring what extra capacity buys in trained time-series tokenizers. Given a known or declared state and a conditional observation-noise model, TokAudit separates marginal reconstruction gains into a conditional-mean state component and a noise-related component through noise replay. It reports this split alongside realized occupancy, an occupancy-matched Gaussian reference and independently measured downstream utility. Training contrasts at approximately matched reconstruction and occupancy reveal reproducible composition differences. Across capacity levels, output variance can increase enough to worsen single-draw state error even as the conditional-mean response approaches the state. While gains are predominantly noise-related in the tested pointwise codecs, a window-compression bottleneck shifts to state-dominated ga
    
[^9]: 上下文中的校准：基于分数分解的案例研究

    Calibration in Context: A Case Study with Score Decompositions

    [https://arxiv.org/abs/2611.37445](https://arxiv.org/abs/2611.37445)

    该研究通过分数分解案例表明，仅关注校准误差可能掩盖整体预测性能的大幅下降，并提出基于保序回归及其线性插值的重校准方法，在不损失校准效果的前提下提升预测性能。

    

    将适当评分分数分解为误校准（可靠性）、判别力（分辨率）和不确定性的度量方法在天气预报领域有着悠久的历史。在机器学习（ML）领域，相关的校准误差指标目前正受到越来越多的关注。在本简报中，我回顾了这些概念之间的紧密联系，并针对文献中的图像分类器进行了小型案例研究。该研究表明，当校准的改进以整体预测性能的大幅下降为代价时，仅关注校准误差可能导致有失偏颇的结论。我批判性地审视了直方图分箱方法，并证明保序回归能产生更好的整体重校准结果。此外，研究表明对保序拟合进行简单的线性插值可以进一步提高预测性能，同时不损失校准效果。

    arXiv:2611.37445v1 Announce Type: cross  Abstract: Decompositions of proper scores into measures of miscalibration (reliability), discrimination (resolution), and uncertainty have a long history in weather forecasting. In machine learning (ML), related calibration error metrics are now seeing a surge of interest. In this note, I review the close connection between these concepts and present a small case study on image classifiers from the literature. The study exemplifies that an exclusive focus on calibration error may lead to questionable conclusions when improvements in calibration come at the expense of a drastic decline in overall predictive performance. I critically examine histogram binning and show that isotonic regression produces better overall recalibration results. A simple linear interpolation of the isotonic fit is shown to further improve predictive performance without loss of calibration.
    
[^10]: 关于《超越单一高斯过程的贝叶斯优化代理建模》的评论

    Comments on "Surrogate Modeling for Bayesian Optimization Beyond a Single Gaussian Process"

    [https://arxiv.org/abs/2611.37423](https://arxiv.org/abs/2611.37423)

    本文指出EGP-TS贝叶斯优化方法的核心理论证明存在多个问题而无法成立，原作者的修订版也未能解决这些问题，导致其所有遗憾界限的证明（包括并行设置）均失效。

    

    Lu等人（2023）提出了用于贝叶斯优化的集成高斯过程汤普森采样方法（EGP-TS），并推导了三种设置下贝叶斯遗憾的界限：标准顺序设置、异步并行设置和同步并行设置。在本文中，我们证明标准顺序设置下的证明由于多个问题而不成立，并且其最新修订版（Lu等人，2026）也未能解决这些问题。因此，并行设置下的证明也随之失效。

    arXiv:2611.37423v1 Announce Type: cross  Abstract: Lu et al. (2023) proposed Ensemble Gaussian Process Thompson Sampling (EGP-TS) for Bayesian Optimization and derived bounds on the Bayesian regret in three settings: a standard sequential setting, an asynchronously parallel setting, and a synchronously parallel setting. In this paper, we show that the proof for the standard sequential setting does not hold due to multiple issues and that a recent revision (Lu et al., 2026) does not resolve these issues. Consequently, the proofs for the parallel settings are also invalidated.
    
[^11]: MD-BED：贝叶斯实验设计中的多设计者协调

    MD-BED: Coordinating Multiple Designers in Bayesian Experimental Design

    [https://arxiv.org/abs/2611.37272](https://arxiv.org/abs/2611.37272)

    该论文提出了多设计者贝叶斯实验设计（MD-BED）这一新范式，研究多个设计者在去中心化执行、仅依赖本地历史的条件下如何协调实验选择，并通过信息论协调差距形式化了个体策略可能集体获取冗余信息的问题。

    

    迄今为止，贝叶斯实验设计（BED）的研究主要关注单个自适应策略应如何选择实验。然而，许多现实世界中的数据采集系统将实验决策分散给多个设计者，例如实验室、实地团队或去中心化的机器人。我们提出了多设计者贝叶斯实验设计（MD-BED）作为BED的一个通用范式，其中实验决策分布于多个设计者，并在该范式内聚焦于具有去中心化执行的完全合作设定。在这种机制下，设计者共享同一推断目标，但仅依据各自的本地历史来选择实验，由此产生一个协调问题：单个具有信息量的策略在集体层面可能获取冗余信息。我们通过信息论意义上的“协调差距”对这种失效进行了形式化，并证明在条件独立采集的情况下，它恰好可由……刻画（原文在此处截断）。

    arXiv:2611.37272v1 Announce Type: cross  Abstract: To date, Bayesian experimental design (BED) has largely studied how a single adaptive policy should choose experiments. Yet many real-world data-acquisitionsystems distribute experimental decisions across multiple designers, such as laboratories, field teams, or decentralised robots. We introduce multi-designer Bayesian experimental design (MD-BED) as a general paradigm for BED in which experimental decisions are distributed across multiple designers, and within this paradigm focus on a fully cooperative setting with decentralised execution. In this regime, designers share an inferential objective but choose experiments using only their local histories, creating a coordination problem: individually informative policies may collectively acquire redundant information. We formalise this failure through an information-theoretic coordination gap and show that, under conditionally independent acquisition, it is exactly characterised by the t
    
[^12]: 公平性阈值并非可移植的标准：一种用于审计针对特定地点人群的算法决策的统计协议

    A fairness threshold is not a portable standard: a statistical protocol for auditing algorithmic decisions about people in places

    [https://arxiv.org/abs/2611.37270](https://arxiv.org/abs/2611.37270)

    本文提出了一个基于贝叶斯差异度量BFair的六步审计协议，用于在结果地理聚集且位置携带受保护身份信息的场景下，对算法决策进行严谨的公平性审计。

    

    监管机构日益要求对自动化决策进行公平性审计，英国皇家统计学会也呼吁提供在分布偏移条件下经过检验的、有统计学依据的证据。据我们所知，目前没有任何审计框架明确规定了当决策对象是身处特定地点的人群时应如何开展审计——在这类地区，结果会因合法或不合法的原因在地理上聚集，而地理位置本身携带着与受保护身份相关的信息。我们为此类审计提出了一个六步协议，该协议建立在BFair之上——这是一种贝叶斯式的差异度量方法，用于衡量在受保护情境下具有可比资质的个体之间的差异。其中两步是在查看结果之前需要做出的声明：谁应被视为可比个体，以及一个公平的系统可以表现出哪些空间变异。三步是计算内容：在不使用结果数据的情况下拟合的空间干扰模型、差异的后验分布，以及针对被审计人群本身对决策进行校准。最后一步是一个代码仓库（摘要在此处被截断）。

    arXiv:2611.37270v1 Announce Type: cross  Abstract: Regulators increasingly require fairness audits of automated decisions, and the Royal Statistical Society asks for statistically grounded evidence tested under distribution shift. To our knowledge, no audit framework specifies how to proceed when decisions are made about people in places where outcomes cluster geographically, whether for legitimate or illegitimate reasons, and where location itself carries information about protected status. We propose a six-step protocol for such audits, built on BFair, a Bayesian measure of disparity among merit-comparable individuals aligned with protected context. Two steps are declarations made before outcomes are examined: who counts as comparable and which spatial variation a fair system may show. Three are computations: nuisance spatial models fitted without outcomes, a posterior distribution of disparity, and calibration of the decision against the audited population itself. The last is a repo
    
[^13]: B-Fair——一个贝叶斯空间个体公平性框架

    B-Fair - A Bayesian spatial individual fairness framework

    [https://arxiv.org/abs/2611.37218](https://arxiv.org/abs/2611.37218)

    该论文提出了B-Fair框架，将受保护属性建模为潜在的随机空间过程并把不确定性传递到最终估计中，首次在个体层面实现了考虑空间依赖性的贝叶斯算法公平性评估。

    

    算法公平性研究常常忽略空间依赖性，尽管地理位置可能与受保护属性以及与才能相关的特征都存在关联。这给标准公平性指标带来了一个根本性问题，因为同行之间的比较可能会被空间结构所扭曲，而非被我们想要研究的实质性关系所扭曲。为了解决这一问题，我们提出了贝叶斯个体空间公平性框架（B-Fair），该框架在个体层面定义公平性，同时将受保护背景显式地建模为一个连续的随机空间表面。在B-Fair中，受保护的人口统计表面被视为一个潜在空间过程，由此产生的不确定性会被传递到最终的公平性估计中。B-Fair泛函将同行相似性、人口统计差异和结果差异耦合为一个后验量，使得公平性不再被简化为单一的点估计，而是以带有不确定性的分布形式来表达。

    arXiv:2611.37218v1 Announce Type: cross  Abstract: Spatial dependence is often ignored in algorithmic fairness, even though location may be tied to both protected attributes and merit-relevant features. This creates a basic problem for standard fairness metrics, because peer comparisons can be distorted by spatial structure rather than by the substantive relationship we want to study. To address this, we introduce Bayesian Individual Spatial Fairness (B-Fair), a framework that defines fairness at the individual level while explicitly modeling protected context as a continuous stochastic spatial surface. In B-Fair, the protected demographic surface is treated as a latent spatial process, and the resulting uncertainty is carried through to the final fairness estimate. The B-Fair functional couples peer similarity, demographic disparity, and outcome differences into a single posterior quantity, so that fairness is not reduced to a point estimate but expressed as a distribution with uncert
    
[^14]: 学习线性因果抽象的充分扩展

    Learning Sufficient Extensions of Linear Causal Abstractions

    [https://arxiv.org/abs/2611.37190](https://arxiv.org/abs/2611.37190)

    该论文提出了最小充分扩展的概念与RSE算法，在仅有低层因果图和部分抽象变量、缺乏高层次数据的条件下，能够学习保证因果充分性且无冗余变量的线性因果抽象。

    

    因果抽象将复杂的低层因果模型总结为更小、更易于解释的抽象模型。从数据中学习抽象通常需要大量的抽象层面知识，例如抽象图、高层次样本或干预性样本，或者从低层变量到抽象变量的完整映射。我们转而考虑在没有高层次数据的情况下对线性加性噪声模型进行抽象，此时仅已知低层因果图和抽象变量的一个子集。由于即使低层模型是因果充分的，一致的抽象模型也可能不是因果充分的，我们引入了初始抽象变量的最小充分扩展这一类概念，它在保证因果充分性的同时不引入冗余变量。随后，我们提出了相关充分性扩展器（RSE）算法，该算法被证明可以精确枚举出所有最小充分扩展。其数据驱动的变体dataRSE则利用低层样本和抽象……

    arXiv:2611.37190v1 Announce Type: cross  Abstract: Causal abstraction summarizes complex low-level causal models into smaller and more interpretable abstract models. Learning abstractions from data usually requires substantial abstract-level knowledge, such as the abstract graph, high-level or interventional samples, or a complete map from low-level to abstract variables. We instead consider abstracting linear Additive Noise Models without high-level data, where only the low-level causal graph and a subset of the abstract variables are known. Since a consistent abstract model might not be causally sufficient even when the low-level model is, we introduce the class of minimal sufficient extensions (MiSE) of the initial abstract variables, which guarantee causal sufficiency without redundant variables. We then propose the Relevant Sufficiency Extender (RSE) algorithm, which provably enumerates exactly the MiSE. Its data-driven variant, dataRSE, uses low-level samples and the abstraction 
    
[^15]: 尖峰张量的 $t$-间距检验

    The $t$-spacing test for a spiked tensor

    [https://arxiv.org/abs/2611.37188](https://arxiv.org/abs/2611.37188)

    本文研究了无需已知噪声水平的 $t$-间距检验在尖峰张量信号检测中的功效，证明其漏检概率可被非中心 Student 分布精确界定并按 $\lambda^2$ 指数衰减，且当维度 $d$ 增大时功效趋近于已知方差检验的最优速率下界。

    

    我们在 $\mathbb R^{d}$ 上观测到一个奇数阶 $k$ 的对称张量 $Y=\lambda\,e^{\otimes k}+\sigma W$，其中 $W$ 为高斯噪声，并检验 $\lambda=0$。观测本身无法确定噪声水平 $\sigma$，因此使用 $\sigma$ 的检验需要外部信息。Azaïs、Dalmao 和 De Castro 提出的 $t$-间距检验不需要 $\sigma$，并且在任意 $\sigma$、$k$ 和 $d$ 下都是精确的，具有封闭形式。我们研究了该检验的功效。在任意 $\lambda$ 处，我们将检验漏检幅度为 $\lambda$ 的信号的概率用非中心 Student 分布函数加以界定。在固定 $(k,d)$ 的条件下，该概率随 $\lambda$ 增大而以 $\lambda^{2}$ 的指数速度衰减，我们识别出了这一衰减速率。该速率低于我们为已知方差情形的间距检验速率证明的下界，并随着 $d$ 的增长趋于该下界。当 $k$ 固定而 $d$ 增大时，若 $\lambda/\sigma$ 是 $\sqrt d$ 的足够大的倍数，则检验功效趋于一。该检验还给出一个估计量。

    arXiv:2611.37188v1 Announce Type: cross  Abstract: We observe one symmetric tensor $Y=\lambda\,e^{\otimes k}+\sigma W$ of odd order $k$ on $\mathbb R^{d}$, with Gaussian noise $W$, and test $\lambda=0$. The observation does not determine the noise level $\sigma$, so a test that uses it needs external information. The $t$-spacing test of Aza\"is, Dalmao, and De Castro needs none and is exact at every $\sigma$, $k$ and $d$, in closed form. We study its power. At every $\lambda$ we bound the probability that the test misses a signal of amplitude $\lambda$ by a noncentral Student distribution function. At fixed $(k,d)$ this probability decays exponentially in~$\lambda^{2}$ as $\lambda$ grows, and we identify the rate. The rate is below the lower bound we prove for the rate of the known-variance spacing test. It tends to this bound as~$d$ grows. As $d$ grows at fixed $k$, the power tends to one when $\lambda/\sigma$ is a large enough multiple of $\sqrt d$. The test also returns an estimator
    
[^16]: 基于实验与观察数据组合的因果概率边界的瓶颈分层方法

    Bottleneck strata for bounds on probabilities of causation from combined experimental and observational data

    [https://arxiv.org/abs/2611.37116](https://arxiv.org/abs/2611.37116)

    提出一种基于信息瓶颈的分层方法，通过组合实验与观察数据，为因果概率提供有效且尽可能窄的边界，并从理论上刻画了边界宽度损失与条件互信息之间的关系。

    

    因果概率，例如某治疗对于某结果而言既是必要的又是充分的概率，在将实验数据与观察数据相结合时只能被部分识别，并且当每个分层中都拥有每个设计组的足够数量的单位时，处理前协变量可以缩小这些边界。该方法利用信息瓶颈学习少量分层，其相关性变量是结果，并在两阶段随机化偏好设计中通过设计组与所接受的处理进行增广。任何依赖于处理前协变量的分层器都能给出有效的边界，而更粗略的分层器所给出的边界至少同样宽。某分层器损失的边界宽度等于约束项之间的期望差距，K个分层的最窄边界可通过对项的成对组合进行有限搜索获得，且损失的宽度至多是一个常数乘以该瓶颈所最小化的条件互信息的平方根。约束项选择……

    arXiv:2611.37116v1 Announce Type: new  Abstract: Probabilities of causation, such as the probability that a treatment was necessary and sufficient for an outcome, are partially identified when experimental and observational data are combined, and pre-treatment covariates narrow the bounds when every stratum holds enough units of every design arm. The method learns a few strata with the information bottleneck, whose relevance variable is the outcome augmented with the design arm and the received treatment in a two-stage randomized preference design. Every stratifier that depends on pre-treatment covariates gives valid bounds, and a coarser stratifier gives bounds at least as wide. The width lost by a stratifier equals an expected gap between binding terms, the narrowest bounds of K strata follow from a finite search over pairs of terms, and the width lost is at most a constant times the square root of the conditional mutual information that the bottleneck minimizes. Binding terms select
    
[^17]: 基于选择性查询的任意时刻有效模型评估：Top-K识别与目标模型资格判定

    Anytime-Valid Model Evaluation with Selective Queries: Top-K Identification and Target Qualification

    [https://arxiv.org/abs/2611.37108](https://arxiv.org/abs/2611.37108)

    本文提出PACE序贯评估框架，通过凸锥投影构造能消除问题效应的检验收益并借助e-process投注进行假设检验，实现了任意时刻统计有效的Top-K模型识别与目标模型资格判定，并通过选择性查询策略大幅降低评估成本。

    

    许多模型评估任务只需要识别出表现最好的Top-K个模型，或者判断某个目标模型是否属于该集合，而无需恢复完整的排名。然而，让每个模型都在每个测试问题上运行的成本十分高昂。本文提出了PACE，一个序贯评估框架，涵盖Top-K识别和目标模型资格判定，并同时支持完全观测和选择性查询两种模式。PACE通过将过去的均值估计投影到凸锥上，构造出同一问题上两个新鲜评分加权平均值之差，以此检验每个候选假设。这种收益结构消除了各模型共享的加性问题效应，并通过“遵循正则化领导者”投注策略更新e-process，从而剔除错误的候选模型。在选择性查询模式下，PACE利用剩余候选模型和当前估计值来决定哪些模型需要回答每个新问题，在不需要时跳过某些模型，当不确定性重新出现时再进行查询。

    arXiv:2611.37108v1 Announce Type: cross  Abstract: Many model evaluations only need to identify the Top-$K$ models or decide whether a target model belongs to that set, rather than recover a complete ranking. Running every model on every test question is costly. We introduce PACE, a sequential evaluation framework covering Top-$K$ identification and target qualification under both full observation and selective querying. PACE tests each candidate hypothesis by projecting past mean estimates onto a convex cone to form a difference between two weighted averages of fresh scores on the same question. This payoff cancels any additive question effect shared by the models and updates an e-process via Follow-the-Regularized-Leader betting to eliminate false candidates. Under selective querying, PACE uses the remaining candidates and current estimates to choose which models answer each new question, skipping models when they are not needed and querying them again if uncertainty returns. Allowin
    
[^18]: 等变机器学习中的对称性滑移：产生、计算与修正

    Symmetry Slippage in Equivariant ML: Creation, Computation, and Corrections

    [https://arxiv.org/abs/2611.36912](https://arxiv.org/abs/2611.36912)

    本文首次系统研究了等变机器学习中“对称性滑移”现象（即实际实现的对称性与规定对称性不符），通过子架构分解框架识别了三种无意产生滑移的机制，并在九个研究领域中发现该现象，同时探讨了其估计与修正方法。

    

    基于对称性的归纳偏置在面向科学的机器学习及更广泛领域中普遍存在。然而，架构所实际实现的对称性往往与其所规定的对称性不一致。这种不匹配可能以两种方式出现：一是规定的对称性未被实现（欠等变性），二是未被规定的对称性被实现；我们将这一现象称为对称性滑移。尽管对称性滑移的著名例子比比皆是，但对其起源、估计与修正的系统性研究尚不存在。本工作旨在开启这样一项研究。我们借助子架构分解的形式化框架来刻画对称性滑移，并利用这一框架识别出现代技术可能无意中产生对称性滑移的三种常见机制。这些产生机制重现了已知的相关例子，为流行的启发式做法提供了理论依据，并在九个活跃的研究领域中识别出对称性滑移现象。虽然我们发现保证不存在对称性滑移（该部分内容在提供的摘要中被截断）

    arXiv:2611.36912v1 Announce Type: new  Abstract: Symmetry-based inductive biases are prevalent throughout machine learning for science and beyond. Often, the symmetries realized by an architecture differ from those prescribed. This mismatch can occur in two ways: when prescribed symmetries are not realized (under-equivariance) and when non-prescribed symmetries are realized; we call this symmetry slippage. Although famous examples of symmetry slippage abound, a systematic study of its origin, estimation, and corrections has yet to exist. This work aims to initiate such a study. We formulate symmetry slippage in terms of subarchitectural decompositions, and use this framing to identify three common mechanisms by which contemporary techniques can unintentionally create it. These creation mechanisms recover the familiar examples, theoretically ground popular heuristics, and identify symmetry slippage across nine active research areas. While we find that guaranteeing an absence of symmetry
    
[^19]: 基于L₂E准则的稳健聚类极大-极小化（MM）算法

    A Majorization-Minimization Algorithm for Robust Clustering under the L$_2$E Criterion

    [https://arxiv.org/abs/2611.36817](https://arxiv.org/abs/2611.36817)

    本文提出一种基于极大-极小化（MM）原理的高效优化算法，将L₂E稳健估计准则成功应用于聚类，无需手动修剪数据或调节超参数即可实现稳健的多变量聚类。

    

    稳健聚类的主流方法依赖于数据修剪。遗憾的是，修剪的性能对如何设定丢弃数据的比例以及如何判定离群点十分敏感。本文转而重新审视了久经考验的用于稳健估计的L₂E准则，该准则以一种有原则的方式自适应地降低观测值的权重。L₂E准则已在许多统计问题中获得成功，但由于其计算需求，在聚类中的应用十分有限。我们提出了一种源于极大-极小化（MM）原理的新优化框架。由此得到一种适用于多变量数据的计算高效算法，该算法建立在Scott等人（2009）关于L₂E的一系列工作之上，而这些工作此前一直缺乏相应的算法。与高斯混合模型相比，我们的方法需要更少的参数假设，并能产生无需手动调节超参数的闭式更新。

    arXiv:2611.36817v1 Announce Type: cross  Abstract: The predominant approach to robust clustering relies on trimming data. Unfortunately, trimming performance is sensitive to how one specifies the proportion of discarded data and how one deems points as outliers. This article instead revisits the well-established $L_2 E$ criterion for robust estimation, which adaptively downweights observations in a principled way. The $L_2 E $ criterion has found success in many statistical problems, but has only found limited use in clustering due to its computational demands. We contribute a new optimization framework derived from the majorization-minimization (MM) principle. This leads to a computationally efficient algorithm suitable for multivariate data that builds on a line of work by \citet{scott2009l2e} that has since lacked an algorithm. Our approach requires fewer parametric assumptions than Gaussian mixture models and yields closed form updates that require no manual tuning of hyperparamete
    
[^20]: svylearn：面向复杂调查的设计一致性统计学习、校准与推断

    svylearn: Design-consistent statistical learning, calibration, and inference for complex surveys

    [https://arxiv.org/abs/2611.36783](https://arxiv.org/abs/2611.36783)

    svylearn是一个R包，通过按初级抽样单元划分数据、在训练折内进行加权学习与超参数调优、以及嵌套折外重新校准，为复杂概率调查样本提供设计一致的统计学习、概率校准与有效的不确定性量化。

    

    标准机器学习工作流程假设观测值是独立同分布的，当应用于复杂概率样本时，会导致过于乐观的风险估计、概率校准失准以及无效的不确定性量化。我们提出了svylearn，这是一个用于横截面和纵向调查中设计一致性统计学习、重新校准和推断的R包。svylearn建立在模型开发与评估的严格分离之上：按整个初级抽样单元划分数据（保留纵向受试者的所有波次），严格在训练折内部学习加权预处理和进行超参数调优，并对罕见结局应用嵌套的折外重新校准及可审计的稳定化规则。统一的评估接口svy_eval()报告基于设计的适当评分、排名指标、校准诊断、临床效用、协变量偏移迁移检验、加权……

    arXiv:2611.36783v1 Announce Type: cross  Abstract: Standard machine-learning workflows assume independent, identically distributed observations, leading to optimistic risk estimates, miscalibrated probabilities, and invalid uncertainty quantification when applied to complex probability samples. We introduce svylearn, an R package for design-consistent statistical learning, recalibration, and inference across cross-sectional and longitudinal surveys. Built on a strict separation between model development and evaluation, svylearn partitions data by whole primary sampling units (preserving all waves of longitudinal subjects), learns weighted preprocessing and hyperparameter tuning strictly inside training folds, and applies nested out-of-fold recalibration with auditable stabilization rules for rare outcomes. A unified evaluation interface (svy_eval()) reports design-based proper scores, rank metrics, calibration diagnostics, clinical utility, covariate-shift transport checks, weighted sp
    
[^21]: 复活有价值的中心：面向小批量k均值的证据加权净收益复活方法

    Revive What Pays: Evidence-Weighted Net-Gain Revival for Mini-Batch k-Means

    [https://arxiv.org/abs/2611.36708](https://arxiv.org/abs/2611.36708)

    该论文将小批量k均值中的中心“复活”决策视为不确定性下的决策问题，通过对估计值按证据强度向总体收缩（Gamma-Poisson速率、经验贝叶斯成本比、精度加权Paule-Mandel先验对数收益），并采用后验中位数作为判据，仅当分裂的预测收益很可能超过移除的预测成本时才移动中心，从而克服了现有基于成本规则对小型或年轻聚类估计不可靠的问题。

    

    诸如e-means等小批量k均值算法会周期性地将很少使用的中心移动到能更多降低误差的位置，这一步骤称为“复活”。迄今为止最强的规则是为FAISS库提出的基于成本的复活方法，它比较移除一个中心的运行成本估计与分裂另一个中心的收益估计。这些估计对于大型、长期存在的聚类是精确的，但对于小型或年轻的聚类则大多只是噪声，而该规则对它们一视同仁地信任。我们将每次移动视为不确定性下的决策：只有当其资助的分裂的预测收益很可能超过其移除的预测成本时，才移动该中心。每个估计都根据其证据向中心总体收缩（Gamma-Poisson速率、经验贝叶斯成本比，以及采用精度加权Paule-Mandel先验的对数收益），且决策使用后验中位数——与后验均值不同，后验中位数不会给那些（摘要在此处截断）……

    arXiv:2611.36708v1 Announce Type: new  Abstract: Mini-batch k-means algorithms such as e-means periodically move rarely used centers to where they reduce the error more, a step called revival. The strongest rule so far, the cost-based revival proposed for the FAISS library, compares running estimates of the cost of removing a center and of the gain of splitting another. These estimates are precise for large, long-lived clusters and mostly noise for small or young ones, and the rule trusts them alike. We treat each move as a decision under uncertainty: a center is moved only if the predicted gain of the split it funds is more likely than not to exceed the predicted cost of its removal. Each estimate is shrunk toward the population of centers according to its evidence (Gamma-Poisson rates, empirical-Bayes cost ratios, and log-gains with a precision-weighted Paule-Mandel prior), and the decision uses posterior medians, which, unlike posterior means, give no credit to centers about which n
    
[^22]: 通过因果表征学习实现物理概念的无监督学习

    Unsupervised learning of physical concepts via causal representation learning

    [https://arxiv.org/abs/2611.36683](https://arxiv.org/abs/2611.36683)

    该论文提出了首个专为物理系统设计的对比式因果表征学习框架，证明了在标准实验设计条件即可满足的前提下物理潜在因果变量的可识别性，并在从经典力学到量子场论的多种系统中验证了其有效性。

    

    从原始观测数据中识别支配物理系统的潜在因果变量是各个科学领域的核心问题。因果表征学习为此任务提供了一个有原则的框架：通过利用多环境结构——即通过对底层物理参数进行干预而相互关联的分布——它可以在形式可识别性保证下恢复潜在变量（最多相差置换、平移和缩放）。然而，尽管存在这种天然的契合性，目前尚无方法以从数据中恢复物理因果变量为明确目标而开发。我们通过引入一个专为物理系统量身定制的对比式因果表征学习框架来填补这一空白，证明了在标准实验设计直接满足的条件下潜在因果变量的可识别性。我们通过在从经典力学、统计力学到量子场论等一系列系统中恢复因果变量来验证该框架。

    arXiv:2611.36683v1 Announce Type: cross  Abstract: Identifying the latent causal variables that govern a physical system from raw observational data is a central problem across the sciences. Causal representation learning (CRL) provides a principled framework for this task: by exploiting multi-environment structure---distributions related by interventions on the underlying physical parameters---it recovers latent variables up to permutation, translation and scaling with formal identifiability guarantees. However, despite this natural alignment, no method has been developed with the explicit aim of recovering physical causal variables from data. We close this gap by introducing a contrastive CRL framework tailored to physical systems, proving identifiability of the latent causal variables under conditions directly satisfied by standard experimental designs. We validate the framework by recovering causes across a range of systems from classical and statistical mechanics to quantum field 
    
[^23]: 网络需要多少个维度？一种基于最小描述长度的方法

    How many dimensions do networks need? A minimum description length approach

    [https://arxiv.org/abs/2611.36674](https://arxiv.org/abs/2611.36674)

    本文提出利用黎曼梯度下降最大化贝叶斯后验来推断双曲空间图嵌入，并借助最小描述长度（MDL）原则自动选择最优维度，在D>2时能准确恢复合成图的真实维度，且计算时间少于现有最先进算法。

    

    双曲空间中的几何随机图能够自然地再现经验复杂网络中观察到的许多特性，例如幂律度分布、社区结构和高聚类等。然而，找到最能刻画给定图结构的双曲空间维数（D）仍然是一个悬而未决的问题。利用黎曼梯度下降，我们提出通过最大化似然以及贝叶斯模型的后验概率来推断双曲空间中的图嵌入。然后，我们基于最小描述长度（MDL）原则，利用贝叶斯后验来选择最优维度。对于D>2的情况，在顶点数量足够的前提下，我们的方法能够忠实地恢复合成图的原始维度，并且以更少的计算时间系统性地优于当前寻找最大似然嵌入的最先进算法。我们表明，似然计算的扩展性问题可以……

    arXiv:2611.36674v1 Announce Type: cross  Abstract: Geometric random graphs in hyperbolic space naturally reproduce many properties observed in empirical complex networks, such as power-law degree distributions, community structures, and high clustering, among others. Yet, finding the number of dimensions of hyperbolic space (D) that best captures the structure of a given graph remains an open problem. Using Riemannian gradient descent, we propose to infer graph embeddings in hyperbolic space by maximizing the likelihood as well as the posterior of Bayesian models. We then use the latter to select the optimal dimension using the minimum description length (MDL) principle. For D>2, our approach faithfully recovers the original dimension of synthetic graphs given a sufficient number of vertices, and systematically outperforms current state-of-the-art algorithms for finding the maximum likelihood embedding with less computing time. We show that scaling issues of likelihood computation can 
    
[^24]: 关于在预测变量部分缺失的预测问题中使用缺失数据指示变量与模式子模型的研究

    On the use of missing data indicators and pattern submodels in prediction problems with partially observed predictors

    [https://arxiv.org/abs/2611.36653](https://arxiv.org/abs/2611.36653)

    该论文系统比较了缺失数据指示变量法与模式子模型法在预测变量部分缺失的二元结局临床预测中的表现，阐明了其与完整病例建模的理论联系，并通过模拟实验将其与单一及多重插补方法的预测性能进行了对比评估。

    

    我们针对指示变量法和模式子模型方法在预测应用中的表现进行了比较评估，这些应用中的校准数据与验证（应用/实施）数据均受到预测变量缺失值的影响。我们的研究重点是在未来样本可能被部分观测（正如过去的校准记录一样）的情形下进行二分类结局预测，并考虑使用逻辑回归模型进行预测，这是应用临床数据分析中的主要应用模板之一。我们在该背景下给出了指示变量法和模式子模型方法的精确定义，并阐明了指示变量法、模式子建模与完整病例建模之间的理论联系。我们通过模拟实验研究了预测性能，并将其与基于单一插补和多重插补的替代方法进行了比较。

    arXiv:2611.36653v1 Announce Type: cross  Abstract: We present a comparative assessment focused on the indicator and pattern submodel approaches in prediction applications where both the calibration and validation (application/implementation) data are affected by missing predictor values. Our focus is on binary outcome prediction when future samples may be partially observed (as for the past calibration records) and consider the logistic regression model for prediction, which is one of the main application templates in applied clinical data analysis. We provide precise definitions of the indicator and pattern submodeling approaches in this context. Theoretical connections between the indicator method, pattern submodelling and complete-cases modeling are explained. We study predictive performance using a simulation exercise and compare with both single, but also multiple imputation-based alternatives.
    
[^25]: 面向空间数据的贝叶斯神经因子Copula模型

    Bayesian Neural Factor Copula Model for Spatial Data

    [https://arxiv.org/abs/2611.36610](https://arxiv.org/abs/2611.36610)

    该论文提出贝叶斯神经因子copula（BNFC）模型，将潜因子建模为由均匀随机变量和空间位置驱动的神经网络，使因子效应能在强度、形状和符号上随空间变化，同时保留一维积分的可计算性并能逼近任意因子分布。

    

    因子copula通过在高斯过程中引入一个共同潜因子，扩展了用于重复观测空间数据的高斯过程模型。由此得到的copula可以是不对称且具有尾部相关性的，其密度只需计算一维积分。然而，其尾部行为由一个必须事先选定的参数化因子族所固定，并且该因子以相同方式作用于每个位置。我们提出贝叶斯神经因子copula（BNFC），其中因子是一个由单个均匀随机变量和位置作为输入的神经网络，因此其影响可以在空间上改变强度、形状和符号；不含位置输入的平稳版本是其特例。该构造保留了一维积分的可计算性，能够逼近任意因子分布，并且在位置依赖形式下，其诱导的因子协方差可以是任意半正定矩阵，从而使长程依赖的强度可以随空间变化。

    arXiv:2611.36610v1 Announce Type: cross  Abstract: Factor copulas extend Gaussian process models for replicated spatial data by adding a common latent factor to a Gaussian process. The resulting copulas can be asymmetric and tail dependent, with densities that require only one-dimensional integrals. Their tail behavior is, however, fixed by a parametric factor family that must be chosen in advance, and the factor affects every location in the same way. We propose the Bayesian neural factor copula (BNFC), in which the factor is a neural network of a single uniform random variable and of the location, so that its effect can change in strength, shape and sign over space; a stationary version without the location input is a special case. The construction keeps the one-dimensional integrals, can approximate any factor distribution and, in its location-dependent form, induces factor covariances that can be any positive semidefinite matrix, so that long-range dependence may change in strength
    
[^26]: 神经网络算子、形状性质、迭代与相关马尔可夫链

    Neural Network Operators, Shape Properties, Iteration and Associated Markov Chains

    [https://arxiv.org/abs/2611.36527](https://arxiv.org/abs/2611.36527)

    该论文通过递归平均构造保持对称性、单调性和单位分解性质的紧支撑核来生成神经网络算子，证明其导数可用有限差分表示从而保持单调性与高阶凸性，并利用不可约、非周期、可逆的有限马尔可夫链的平稳分布，对归一化算子迭代的极限及唯一不变概率测度给出了显式刻画和概率解释。

    

    我们通过递归平均构造了S形函数族和紧支撑核，并研究了由这些核生成的神经网络算子。该构造在保持核的对称性、单调性和单位分解性质的同时，提供了递增的光滑性。我们推导出了用采样函数的有限差分表示算子导数的公式，从而在适当的内部区间上实现单调性和高阶凸性的保持。我们还研究了原始算子及其归一化版本的迭代。对于归一化版本，我们显式地确定了极限算子和唯一的不变概率测度。相关的有限马尔可夫链是不可约的、非周期的且可逆的，其平稳分布为极限算子提供了概率解释。对于固定核，这些平稳分布……

    arXiv:2611.36527v1 Announce Type: cross  Abstract: We construct families of sigmoidal functions and compactly supported kernels by recursive averaging and study the neural network operators generated by these kernels. The construction provides increasing smoothness while preserving symmetry, monotonicity, and the partition-of-unity property of the kernels. We derive formulas expressing the derivatives of the operators in terms of finite differences of the sampled function, yielding preservation of monotonicity and higher-order convexity on suitable interior intervals. We also investigate the iterates of both the original operators and their normalized versions. For the latter, we determine the limit operator and the unique invariant probability measure explicitly. The associated finite Markov chains are irreducible, aperiodic, and reversible, and their stationary distributions give a probabilistic interpretation of the limiting operator. For a fixed kernel, these stationary distributio
    
[^27]: 具有未知转移的对抗性马尔可夫决策过程的最小最大最优后悔界

    Minimax Optimal Regret Bound for Adversarial MDPs with Unknown Transitions

    [https://arxiv.org/abs/2611.36511](https://arxiv.org/abs/2611.36511)

    该论文提出了首个以高概率达到 $\widetilde O(H\sqrt{SAT})$ 后悔界的算法，解决了在老虎机反馈下具有对抗性损失和未知转移的表格MDP在线学习中长期存在的与下界之间的差距。

    

    我们研究了在老虎机反馈下，具有对抗性损失和未知转移的分段表格马尔可夫决策过程（MDP）中的在线学习问题。对于该问题，目前已知最好的后悔界是 $\widetilde O(HS\sqrt{AT})$ 和 $\widetilde O(H^{5/2}\sqrt{SAT})$，其中 $H$ 是时域长度，$S$ 是状态数，$A$ 是动作数，$T$ 是回合数。然而，这些界与下界 $\Omega(H\sqrt{SAT})$ 不匹配，长期以来人们一直不知道这一差距能否被弥补。我们通过给出第一个以高概率达到 $\widetilde O(H\sqrt{SAT})$ 后悔的算法来弥补这一差距，该算法在相差对数因子的意义上匹配下界。我们的算法在占用度量上运行正则化跟随领导者（FTRL），并避免了此类现有算法中额外因子 $\sqrt S$ 的两个来源。首先，我们不再去界定估计占用度量与真实占用度量之间的失配（摘要在此处截断）

    arXiv:2611.36511v1 Announce Type: new  Abstract: We study online learning in episodic tabular Markov decision processes (MDPs) with adversarial losses and unknown transitions under bandit feedback. For this problem, the best known regret bounds are $\widetilde O(HS\sqrt{AT})$ and $\widetilde O(H^{5/2}\sqrt{SAT})$, where $H$ is the horizon, $S$ the number of states, $A$ the number of actions, and $T$ the number of episodes. However, these bounds do not match the lower bound $\Omega(H\sqrt{SAT})$, and it has long been unknown whether this gap can be closed. We close this gap by giving the first algorithm that attains regret $\widetilde O(H\sqrt{SAT})$ with high probability, which matches the lower bound up to logarithmic factors. Our algorithm runs follow-the-regularized-leader (FTRL) over occupancy measures and avoids the two sources of the extra factor $\sqrt S$ in existing algorithms of this type. First, instead of bounding the mismatch between the estimated and true occupancy measure
    
[^28]: 在训练后的深度ResNet中，输出比隐藏状态收敛得更快

    Outputs Converge Faster than Hidden States in Trained Deep ResNets

    [https://arxiv.org/abs/2611.36345](https://arxiv.org/abs/2611.36345)

    该论文证明了在凸损失下，训练后的深度ResNet的输出以 $1/L+1/\sqrt{LM}+D/(LM)$ 的速率收敛到无限宽深极限，解决了Chaintron、Chizat和Maass的上界猜想，并指出基于损失Hessian诱导的几何度量比欧氏距离更适合刻画这种收敛。

    

    我们考虑深度为 $L$ 的ResNet，其残差块是作用在维度为 $D$ 的嵌入上的宽度为 $M$ 的两层感知机，并通过最大局部更新（MLU）参数化下的裁剪梯度下降进行训练，同时将它们的输出与无限宽和无限深极限下的输出进行比较。对于凸损失函数，我们证明了 Chaintron、Chizat 和 Maass 关于固定嵌入维度下深度和宽度方向的锐利定量收敛率的上界猜想。凸性仅用于在由损失函数的 Hessian 矩阵所诱导的几何结构中度量模型输出之间的差异，我们认为对于许多学习任务而言，这种度量方式比欧氏距离更为合适。在高概率下，对于高斯初始化，所得的伪度量距离至多为 $\frac1L+\frac1{\sqrt{LM}}+\frac D{LM}$ 的量级（仅存在依赖于训练步数 $K$ 和失败概率的对数因子）。

    arXiv:2611.36345v1 Announce Type: cross  Abstract: We consider ResNets of depth $L$, whose residual blocks are two-layer perceptrons of width $M$ acting on an embedding of dimension $D$, trained by clipped gradient descent in the Maximal Local Update (MLU) parameterisation, and compare their outputs with those of the infinitely wide and deep limit. For convex losses, we prove the conjectured upper bound of Chaintron, Chizat and Maass on sharp quantitative convergence rates in depth and width at fixed embedding dimension. Convexity is used only to measure the discrepancy between model outputs in the geometry induced by the Hessian of the loss, which we argue is more appropriate than the Euclidean distance for many learning tasks. With high probability, the resulting pseudometric distance is at most of order $\frac1L+\frac1{\sqrt{LM}}+\frac D{LM}$, up to logarithmic factors depending only on the number of training steps $K$ and the failure probability, for Gaussian initialisation. For no
    
[^29]: 遨游布尔超立方体：直接在离散损失地形中进行锐度感知最小化

    Navigating the Boolean Hypercube: Sharpness-Aware Minimization Directly in Discrete Loss Landscapes

    [https://arxiv.org/abs/2611.36343](https://arxiv.org/abs/2611.36343)

    提出 Hamming-SAM——首个原生运行在布尔超立方体上的锐度感知优化器，用 k 比特汉明球取代欧几里得球并配合贪心上升与位翻转下降，直接在离散损失地形中最小化锐度以提升二值神经网络的泛化能力，并给出由离散交互海森矩阵刻画的近似保证与收敛界。

    

    锐度感知最小化（SAM）能够在连续权重设置下提升深度学习的泛化能力。然而，通过潜在权重启发式方法将其应用于二值神经网络时存在几何失配问题：连续扰动无法忠实地探测 {-1,+1}^n 上的离散损失地形。我们提出 Hamming-SAM，这是首个原生运行于布尔超立方体之上的锐度感知优化器。它用 k 比特汉明球取代欧几里得 ℓ_p 球，并通过贪心上升加锐度感知的位翻转下降来求解由此产生的离散极小极大问题。该目标函数从 PAC-贝叶斯、压缩和分布鲁棒优化的角度获得了理论支撑。我们证明了上升步骤的近似保证以及下降过程的有限时间收敛界，二者均由离散交互海森矩阵——伪布尔分析中的经典二阶导数——所支配……（摘要原文在此处截断）

    arXiv:2611.36343v1 Announce Type: new  Abstract: Sharpness-Aware Minimization (SAM) improves generalization in deep learning with continuous weights. However, applying it to binary neural networks through latent-weight heuristics suffers from a geometric mismatch: continuous perturbations do not faithfully probe the discrete loss landscape on $\{-1,+1\}^n$. We introduce Hamming-SAM, the first sharpness-aware optimizer that operates natively on the Boolean hypercube. It replaces the Euclidean $\ell_p$-ball with a $k$-bit Hamming ball and solves the resulting discrete min-max problem by greedy ascent followed by sharpness-aware bit-flip descent. The objective is theoretically justified through the lens of PAC-Bayes, compression, and distributionally robust optimization. We prove an approximation guarantee for the ascent step and a finite-time convergence bound for the descent. Both are governed by the discrete interaction Hessian, the classical second-order derivative of pseudo-Boolean a
    
[^30]: 基于代理流形引导去噪的视觉语言模型免训练适应

    Proxy-Manifold-Guided Denoising for Training-Free Adaptation of VLMs

    [https://arxiv.org/abs/2611.36237](https://arxiv.org/abs/2611.36237)

    该论文提出源独立域适应（SIDA）框架，主张将VLM预测优化与下游分类器训练解耦，并通过代理流形引导去噪实现免训练的视觉语言模型适应。

    

    尽管其名称如此，无源域适应（SFDA）并非完全“无源”。虽然源数据在适应阶段不可访问，但现有方法仍需要一个针对特定任务训练的源模型。最近的SFDA方法越来越多地采用视觉语言模型（VLM）来指导适应过程。尽管VLM引导的方法优于传统方法，但在不同的源域初始化下，其目标域准确率变化有限。这促使研究者改进VLM引导方式，并提出了一个问题：能否将独立于特定任务源模型进行优化的VLM预测，作为视觉分类器适应更有效的监督信号？我们将这一视角表述为源独立域适应（SIDA），这是一个统一的分类体系，主张将基础模型（FM）的直推式预测优化与下游分类器训练解耦。基于此，我们提出了代理流形引导去噪方法……

    arXiv:2611.36237v1 Announce Type: cross  Abstract: In spite of its name, source-free domain adaptation (SFDA) is not entirely source-free. Although source data remains inaccessible during adaptation, existing methods require a task-specific source-trained model. Recent SFDA approaches increasingly employ VLMs to guide adaptation. Despite outperforming conventional approaches, VLM-guided methods exhibit limited variation in target-domain accuracy across various source-domain initializations. This motivates improving the VLM guidance and raises the question: can VLM predictions that are refined independently of a task-specific source model provide more effective supervision for vision classifier adaptation? We frame this perspective as source-independent domain adaptation (SIDA), a unifying taxonomy which advocates decoupling transductive prediction refinement of foundation models (FMs) from downstream classifier training. Building on this, we propose Proxy-Manifold-Guided Denoising (Pro
    
[^31]: 具有未知共同协方差的高斯混合模型的尖锐维度依赖收敛速率

    Sharp Dimension-Dependent Rates for Gaussian Mixtures with an Unknown Common Covariance

    [https://arxiv.org/abs/2611.36146](https://arxiv.org/abs/2611.36146)

    该论文精确刻画了高斯位置混合中未知共同协方差的统计代价，证明混合测度与协方差的极小极大最优估计速率分别为 1∧(d/n)^(1/(4k)) 和 1∧(d/n)^(1/(2k))，且由单一估计量无对数损失地同时实现，无需任何分离条件或最小混合权重假设。

    

    我们确定了有限高斯位置混合中各分量共享的任意未知协方差所带来的统计代价。对于固定的 k≥2，我们考虑在固定欧氏球内至多含有 k 个原子的混合测度，以及特征值位于固定正区间内的噪声协方差。在所有样本量 n 和维度 d 上一致地，混合测度的极小极大期望 Wasserstein 损失的阶为 1∧(d/n)^(1/(4k))，而协方差的极小极大期望算子范数损失的阶为 1∧(d/n)^(1/(2k))。这些常数与 n、d 无关，并且单个联合可行的可测估计量在无对数损失的情况下同时达到这两个速率。无需分离条件或最小混合权重假设。上界的证明利用了已有的标量矩比较和有限支撑投影不等式，并结合稳健的方向矩以及对联合参数类的拟合。对于下界，（摘要在此处被截断）

    arXiv:2611.36146v1 Announce Type: cross  Abstract: We determine the statistical cost of an arbitrary unknown covariance shared by the components of a finite Gaussian location mixture. For fixed $k\ge2$, we consider mixing measures with at most $k$ atoms in a fixed Euclidean ball and noise covariances whose eigenvalues lie in a fixed positive interval. Uniformly over all sample sizes $n$ and dimensions $d$, the minimax expected Wasserstein loss for the mixing measure is of order $1\wedge(d/n)^{1/(4k)}$, and the minimax expected operator-norm loss for the covariance is of order $1\wedge(d/n)^{1/(2k)}$. The constants are independent of $n,d$, and one jointly feasible measurable estimator attains both rates without logarithmic loss. No separation or minimum mixing weight is required. The upper bound uses established scalar moment comparison and finite-support projection inequalities, together with robust directional moments and a fit over the joint parameter class. For the lower bound, Gau
    
[^32]: 一个具有非线性效用函数的统一可解释选择建模框架

    A unified interpretable choice modelling framework with non-linear utility functions

    [https://arxiv.org/abs/2611.36136](https://arxiv.org/abs/2611.36136)

    本文提出了一个由系数函数、聚合函数、概率函数和损失函数四个组件构成的通用可解释选择建模框架，展示了梯度提升能够建模完全可解释的非线性系数，从而将参数线性模型与混合机器学习-离散选择模型统一起来。

    

    将机器学习与随机效用理论相结合的混合模型能够从数据中学习非线性效用函数，同时保持可解释性和行为一致性。然而，文献中的混合建模方法主要依赖于简单的模型结构，据我们所知，目前尚不存在可扩展至任意模型结构的通用可解释混合建模框架。基于先前关于利用梯度提升研究非线性效用函数的工作，我们在此提出了一个通用的选择建模框架。我们用四个组件来描述选择模型：系数函数；聚合函数；概率函数；以及损失函数。随后，我们利用该框架比较了参数线性模型与混合机器学习-离散选择模型，并在此过程中展示了梯度提升如何对完全可解释的非线性系数进行建模。

    arXiv:2611.36136v1 Announce Type: cross  Abstract: Hybrid models that combine machine learning with random utility theory can learn non-linear utility functions from data while maintaining interpretability and behavioural consistency. However, hybrid modelling approaches in the literature predominantly rely on simple model structures and, to the best of our knowledge, no general, interpretable hybrid modelling frameworks exist that can be extended to arbitrary model structures. Building on previous work investigating non-linear utility functions with gradient boosting, we present here a general choice modelling framework. We describe a choice model by four components: the coefficient function; the aggregation function; the probability function; and the loss function. We then use this framework to compare linear-in-parameter models with hybrid Machine Learning (ML)--Discrete Choice Models (DCMs) and, in doing so, show how gradient boosting can model fully interpretable non-linear coeffi
    
[^33]: 潜类概念瓶颈模型

    Latent Class Concept Bottleneck Models

    [https://arxiv.org/abs/2611.36090](https://arxiv.org/abs/2611.36090)

    提出潜类概念瓶颈模型（LC-CBM），将概念建模为依赖输入的乘积伯努利分布混合，从而实现精确的似然和精确的贝叶斯干预，使概念纠正能够有效传播到相关概念，并在多个数据集上达到与基线相当或更优的准确率和最有效的干预效果。

    

    概念瓶颈模型（CBMs）是一类可解释的图像模型，它通过一层人类可理解的概念来预测目标。由于预测仅通过这些概念依赖于输入，用户可以在测试时纠正被误预测的概念，从而改变预测结果。然而，标准CBM将概念视为相互独立的，因此对某个概念的纠正不会传播到其他概念。最近，随机概念瓶颈模型（SCBMs）通过概念logits上的高斯分布来建模概念之间的依赖关系，但其干预依赖于启发式方法而非精确的条件推断。我们提出了潜类概念瓶颈模型（LC-CBMs），将概念建模为依赖于输入的乘积伯努利分布混合。这使得模型拥有精确的似然和精确的贝叶斯干预。在合成数据、CUB、CIFAR-10和CIFAR-100数据集上，LC-CBM在目标准确率和概念准确率上与基线方法相当或更优，并实现了最有效的干预效果。

    arXiv:2611.36090v1 Announce Type: cross  Abstract: Concept bottleneck models (CBMs) are interpretable image models that predict a target through a layer of human-understandable concepts. Because the prediction depends on the input only through these concepts, a user can correct mispredicted concepts at test time and thereby change the prediction. Standard CBMs, however, treat concepts as independent, so a correction never propagates to other concepts. Recently, Stochastic CBMs (SCBMs) have modeled concept dependencies with a Gaussian on the concept logits, but their interventions rely on a heuristic rather than exact conditioning. We propose Latent Class CBMs (LC-CBMs), which model the concepts as an input-dependent mixture of product-Bernoulli distributions. This gives an exact likelihood and exact Bayesian interventions. Across synthetic data, CUB, CIFAR-10 and CIFAR-100, LC-CBM matches or outperforms the baselines in target and concept accuracy, and achieves the most effective inter
    
[^34]: 重尾均值的极小置信区间

    Minimal Confidence Interval for heavy-tailed means

    [https://arxiv.org/abs/2611.36050](https://arxiv.org/abs/2611.36050)

    该论文通过放松anytime要求并采用组合论证，构造了与样本量无关的重尾均值置信区间，其宽度达到最优阶 $(\log(1/\delta)/n)^{\min\{1/2,\,\epsilon/(1+\epsilon)\}}$ 且渐近匹配理论下界。

    

    我们考虑一个经典问题：在重尾矩约束 $\mathbb E_{\eta}|X|^{1+\epsilon}\leq B$ 下，基于未知概率测度 $\eta$ 的独立同分布观测，构造 $(1-\delta)$ 有效的置信区间。此类问题中的自然统计量是矩约束的 Kullback–Leibler 投影 $\mathrm{KL}_{\inf}$，它同时支配着重尾老虎机问题中的遗憾下界、均值检验的错误指数以及经验似然。现有的 anytime（任意时刻）置信区间（如 \cite{thesis}）包含对样本量 $n$ 的 $2\log(n+1)$ 依赖。通过放松 anytime 要求，我们得到了与样本量无关的置信区间，并证明其稳定且最优——即渐近匹配理论下界，且宽度达到最优阶 $(\log(1/\delta)/n)^{\min\{1/2,\,\epsilon/(1+\epsilon)\}}$。我们采用了一种组合论证方法，这与 Robbins 型遗憾最小化的方法形成对比。

    arXiv:2611.36050v1 Announce Type: cross  Abstract: We consider the classical problem of constructing a $(1-\delta)$-valid confidence interval from i.i.d. observations of an unknown probability measure $\eta$ under the heavy-tailed moment constraint $\mathbb E_{\eta}|X|^{1+\epsilon}\leq B$. The natural statistic in this class is the moment-constrained Kullback--Leibler projection $\mathrm{KL}_{\inf}$, which also governs regret lower bounds in heavy-tailed bandits, error exponents of tests for the mean, and empirical likelihood. Existing anytime confidence intervals, such as \cite{thesis} contain a $2\log(n +1)$ dependence on the sample size $n$. Relaxing the anytime requirement, we obtain sample size-free confidence intervals which are provably stable and optimal, in the sense that they match the lower bound asymptotically, and have optimal width $(\log(1/\delta)/n)^{\min\{1/2,\,\epsilon/(1+\epsilon)\}}$. We employ a combinatorial argument, in contrast to Robbins-type regret minimizatio
    
[^35]: EPR-NF：基于自举归一化流的无模拟非平衡能量景观学习

    EPR-NF: Simulation-Free Learning of Non-Equilibrium Energy Landscapes with Self-Bootstrapping Normalizing Flows

    [https://arxiv.org/abs/2611.35996](https://arxiv.org/abs/2611.35996)

    提出EPR-NF，一种基于自举归一化流的无模拟方法，可直接从给定漂移场学习高维随机系统的非平衡能量景观，并通过结合自采样EPR损失与HJB残差的增强损失显著提升精度。

    

    非平衡景观 $U=-D\log p_{\mathrm{ss}}$ 为随机动力系统提供了全局刻画和稳定性度量。然而，对于高维系统而言，景观本身的数值构建极具挑战性。基于先前设计的 EPR-Net 框架——该框架通过熵产生率（EPR）变分原理采用力投影策略学习景观——我们提出了 EPR-NF，这是一种自举归一化流方法，能够直接从给定的漂移场中学习，而无需预先计算的稳态轨迹。在 EPR-NF 中，单一的归一化密度模型既表示景观、生成训练样本，又提供控制方程所需的空间导数。通过采用增强的 EPR——将自采样的 EPR 损失与稳态 Fokker–Planck 方程的粘性 Hamilton–Jacobi–Bellman（HJB）残差相结合——实现了更高的精度。

    arXiv:2611.35996v1 Announce Type: cross  Abstract: The non-equilibrium landscape $U=-D\log p_{\mathrm{ss}}$ provides a global characterization and a stability measure of a stochastic dynamical system. However, numerical construction of the landscape itself is challenging for high dimensional systems. Based on previously designed EPR-Net formulation, which learns the landscape by a force projection strategy through the entropy production rate (EPR) variational principle, we introduce EPR-NF, a self-bootstrapping normalizing-flow method that learns from a prescribed drift without precomputed stationary trajectories. In EPR-NF, a single normalized density model represents the landscape, generates training samples, and provides the spatial derivatives required by the governing equation. Better accuracy is achieved by using the enhanced EPR, which combines a self-sampled EPR loss with the viscous Hamilton--Jacobi--Bellman (HJB) residual of the stationary Fokker--Planck equation evaluated at
    
[^36]: EngressionTS：将深度时间序列模型转变为概率预测器

    EngressionTS: Turning Deep Time Series Models into Probabilistic Forecasters

    [https://arxiv.org/abs/2611.35695](https://arxiv.org/abs/2611.35695)

    提出EngressionTS通用框架，将engression分布学习方法与深度时间序列架构相结合，使标准深度学习模型无需分布假设、显式分位数估计或额外校准阶段，即可直接输出概率预测区间。

    

    深度学习极大地推动了时间序列预测的发展，然而许多最先进的深度时间序列模型并不能自然地量化预测的不确定性。现有的概率预测方法通常通过参数化似然、基于分位数的目标函数或事后共形校准来解决这一局限。然而，参数化方法依赖于可能被错误设定的分布假设，分位数回归需要显式估计所选的条件分位数，而共形方法往往引入额外的校准阶段。我们提出了EngressionTS，这是一个将engression（一种分布学习方法）与深度时间序列架构相结合的通用框架。通过将engression构建为模型内在但与架构无关的框架，EngressionTS使标准的深度学习模型能够直接输出概率区间。我们通过实验评估了engression增强的模型……

    arXiv:2611.35695v1 Announce Type: new  Abstract: Deep learning has substantially advanced time series (TS) forecasting, yet many state-of-the-art deep TS models do not naturally quantify predictive uncertainty. Existing probabilistic forecasting approaches typically address this limitation through parametric likelihoods, quantile-based objectives, or post-hoc conformal calibration. However, parametric methods rely on distributional assumptions that may be misspecified, quantile regression requires explicitly estimating selected conditional quantiles, and conformal approaches often introduce an additional calibration stage. We introduce EngressionTS, a general framework that integrates engression (a distributional learning method) with deep TS architectures. By formulating engression as a model-intrinsic yet architecture-agnostic framework, EngressionTS enables standard deep learning models to directly output probabilistic intervals. We empirically evaluate the engression-augmented mode
    
[^37]: 基于模型预测放行低碳混凝土配合比：所选配合比校准失准的案例研究与具有保证失效率的放行协议

    Releasing Low-Carbon Concrete Mixes on Model Predictions: A Case Study of Miscalibration at the Selected Mix and of Release Protocols with a Guaranteed Failure Rate

    [https://arxiv.org/abs/2611.35497](https://arxiv.org/abs/2611.35497)

    该论文通过案例研究揭示了依据高斯过程预测挑选低碳混凝土配合比会系统性地选中强度被高估的配合比，并提出基于加权共形预测的放行协议，在不假设模型正确的情况下也能在有限样本内保证放行失效率有上界。

    

    预拌混凝土生产商在采用一种新的低碳配合比时，必须在决定其是否合规的28天抗压强度尚无法测得之前就将其放行。我们利用成熟的统计工具，在一项涵盖公开数据集中103个实验室配合比、超过300次重复实验的案例研究中考察了这一质量决策。采用约束贝叶斯优化中常见的那类高斯过程强度模型预测强度，其均方根误差为0.9 MPa；然而，在它评为合格的最便宜配合比处，模型给出的合格概率为0.985，而该配合比在重复实验中实际合格的比例仅为0.727。选择最有利的配合比恰好会选中那些强度被模型高估的配合比。随后，我们应用加权共形预测——其似然比由校准试验的设计所固定——作为一种放行协议，在不假设模型正确的前提下，该协议在有限样本中放行强度不合格配合比的概率是有界的……（原文摘要在此处截断）

    arXiv:2611.35497v1 Announce Type: cross  Abstract: A ready-mixed concrete producer who adopts a new low-carbon mix must release it before its 28-day compressive strength, which decides compliance, can be measured. We present a case study of this quality decision on 103 laboratory mixes from a public data set, over 300 replications, using established statistical tools. A Gaussian process strength model of the kind used in constrained Bayesian optimization predicted strength with a root mean squared error of 0.9 MPa, yet at the cheapest mix it rated compliant it stated a compliance probability of 0.985 while that mix complied in only 0.727 of replications. Choosing the most favorable mix selects the mixes whose strength the model overstates. We then apply weighted conformal prediction, with the likelihood ratio fixed by the design of the calibration tests, as a release protocol whose probability of releasing a strength-failing mix is bounded in finite samples without assuming the model c
    
[^38]: 插值神经网络下锐度感知最小化的泛化研究

    Generalization of Sharpness-Aware Minimization with Interpolating Neural Networks

    [https://arxiv.org/abs/2611.35400](https://arxiv.org/abs/2611.35400)

    本文利用算法稳定性框架，为插值神经网络中的锐度感知最小化（SAM）建立了避免维度依赖因子的泛化误差界，证明当网络宽度足够大时全批次SAM的泛化差距可控。

    

    神经网络即使在高度过参数化并完美插值训练数据的情况下，也往往表现出卓越的泛化能力。锐度感知最小化通过最小-最大化优化来寻找平坦极小值，即最小化损失函数在局部邻域内的值，从而提升泛化性能。尽管已有大量实证结果，但对插值神经网络中SAM的严格理论理解仍然有限。在本工作中，我们在自约束损失和神经网络可实现性假设下，研究了浅层网络二分类问题中的SAM，这些假设刻画了过参数化网络在实现插值的同时保持接近初始化状态的能力。利用算法稳定性框架，我们推导出了泛化误差界，避免了PAC-贝叶斯分析中典型的维度相关因子。对于全批次SAM，我们证明了当网络宽度足够大时，期望泛化差距以（摘要在此处截断）

    arXiv:2611.35400v1 Announce Type: new  Abstract: Neural networks often generalize remarkably well even when highly over-parameterized and perfectly interpolating the training data. Sharpness-Aware Minimization (SAM) improves generalization by seeking flat minima via a min-max optimization that minimizes loss in a local neighborhood. Despite empirical results, a rigorous theoretical understanding of SAM in interpolating neural networks remains limited. In this work, we study SAM for binary classification with shallow networks under a self-bounded loss and a neural network realizability assumption, which capture the ability of over-parameterized networks to interpolate while staying close to initialization.Using an algorithmic stability framework, we derive generalization error bounds that avoid the dimension-dependent factors typical of PAC-Bayesian analyses. For the full-batch SAM, we prove that when the network width is sufficiently large, the expected generalization gap is bounded by
    
[^39]: 非线性回归模型中基于Shapley值的特征选择的选择性推断：一种损失降低方法

    Selective Inference for Shapley-Based Feature Selection in Nonlinear Regression Models: A Loss-Reduction Approach

    [https://arxiv.org/abs/2611.35326](https://arxiv.org/abs/2611.35326)

    本文针对非线性回归中基于Shapley值的特征选择提出了选择性推断方法，通过将特征重要性得分表示为响应变量的二次型并利用二次不等式刻画选择事件，推导出精确的条件检验以实现有效的统计推断。

    

    基于Shapley值的方法通过聚合特征在不同特征子集上的贡献来评估特征重要性，为捕捉非线性关系和特征交互提供了灵活的框架。然而，基于高重要性得分选出的特征并不一定具有统计显著性，有效的推断必须考虑这种数据依赖的选择过程。本文提出了一种针对基于Shapley值的特征选择的选择性推断（SI）方法，重点关注单个特征对降低回归损失的贡献。我们的方法使用非参数基函数回归来量化非线性特征效应，并使用Shapley权重聚合它们在特征子集上的贡献。通过将所得的重要性得分表示为响应变量的二次型，我们通过二次不等式刻画了特征选择事件，并推导出精确的条件检验。

    arXiv:2611.35326v1 Announce Type: cross  Abstract: Shapley-value-based approaches evaluate feature importance by aggregating contributions across different subsets of features, providing a flexible framework for capturing nonlinear relationships and feature interactions. However, features selected based on high importance scores are not necessarily statistically significant, and valid inference must account for the data-dependent selection process. In this paper, we propose a selective inference (SI) method for Shapley-based feature selection, focusing on the contributions of individual features to reducing regression loss. Our approach uses nonparametric basis-function regression to quantify nonlinear feature effects and aggregates their contributions across feature subsets using Shapley weights. By expressing the resulting importance scores as quadratic forms in the response, we characterize the feature-selection event through quadratic inequalities and derive exact conditional tests
    
[^40]: 条件分布同质性检验：一种基于流匹配的 U 统计量

    Testing Homogeneity of Conditional Distributions: A $U$-Statistic Based on Flow Matching

    [https://arxiv.org/abs/2611.35320](https://arxiv.org/abs/2611.35320)

    该论文提出一种基于流匹配向量场的 U 统计量检验方法，将条件分布相等性检验转化为条件矩约束检验，可处理多变量响应与协变量且协变量分布不同的情形，并在原假设下具有渐近标准正态性。

    

    我们提出了一种基于流匹配的方法来检验条件分布的相等性，该方法适用于多变量响应和多变量协变量的情形，并允许两组协变量分布不同。我们的检验建立在一个关键观察之上：在适当条件下，检验两个条件分布的相等性等价于比较它们从同一源分布出发所对应的流匹配向量场。这两个向量场几乎处处相等，当且仅当两个回归残差（一个对应群组成员身份的回归，一个对应混合流匹配的回归）的乘积在给定回归输入的条件下均值为零。为检验这一条件矩约束，我们使用交叉拟合的残差估计构造了一个学生化的交叉 U 统计量，该统计量在原假设下渐近服从标准正态分布。所提出的检验方法在含条件均值（分布）偏移的模拟实验中与现有方法进行了比较。

    arXiv:2611.35320v1 Announce Type: cross  Abstract: We propose a flow-matching-based approach for testing the equality of conditional distributions, accommodating both multivariate responses and covariates and allowing the covariate distributions to differ. Our test builds on the key observation that, under suitable conditions, testing the equality of two conditional distributions is equivalent to comparing their corresponding flow-matching vector fields from a common source. The two vector fields agree almost everywhere if and only if the product of two regression residuals, one for group membership and one for pooled flow matching, has conditional mean zero given the regression inputs. To test this conditional moment restriction, We use cross-fitted estimates of the residuals to construct a studentized cross $U$-statistic that is asymptotically standard normal under the null hypothesis. The proposed test is compared with existing methods in simulations with shifts in the conditional m
    
[^41]: 平坦海洋：训练末期广阔的凸不变性

    Flat oceans: vast convex invariance at the end of training

    [https://arxiv.org/abs/2611.35280](https://arxiv.org/abs/2611.35280)

    本文发现并刻画了“平坦海洋”——参数空间中网络输出保持不变的大型高维凸区域，并提出了一种在多项式时间内运行、基于简单线性代数的构造性方法，可精确描述训练末期出现的广阔不变区域。

    

    平坦性在神经网络优化、贝叶斯推断和泛化中扮演着核心角色，然而常用的平坦性表征方法在数值上十分脆弱，且仅限于局部近似。我们发现并刻画了“平坦海洋”：参数空间中巨大的高维凸区域，在这些区域内，网络在给定数据集上的输出保持完全或近似恒定。我们的分析始于对网络响应中非线性项的精确分解，将其分解为一个捕捉跨层交互的多项式以及一个依赖于激活函数的残差项。与以往工作不同，我们以构造性的方式研究函数不变性问题。我们设计了能够在多项式时间内运行、仅使用简单线性代数的程序，来描述任意参数周围的平坦海洋。我们的构造是精确的，并且适用于多种网络架构和激活函数。实验表明，大型不变空间会出现……

    arXiv:2611.35280v1 Announce Type: cross  Abstract: Flatness plays a central role in neural network optimization, Bayesian inference and generalization, yet commonly used characterizations are numerically delicate and limited to local approximations. We discover and characterize flat oceans: large, high-dimensional convex regions in parameter space within which a network's outputs on a given dataset remain exactly or approximately constant. Our analysis starts from an exact decomposition of the non-linear terms in the network response into a polynomial capturing cross-layer interactions and an activation-dependent residual. Differently from prior work, we approach the question of functional invariance constructively. We design procedures to describe flat oceans around any parameter which run in polynomial-time and use simple linear algebra. Our construction is precise and works across several architectures and activation functions. Experiments show that large invariant spaces emerge and
    
[^42]: Conf-Guard：具有保形保证的动态多轮越狱检测

    Conf-Guard: Dynamic Multi-Turn Jailbreak Detection with Conformal Guarantees

    [https://arxiv.org/abs/2611.35088](https://arxiv.org/abs/2611.35088)

    提出Conf-Guard框架，通过动态追踪对话中演变的标量分数并在超过阈值时终止对话来检测多轮越狱攻击，同时提供无分布假设的保形保证。

    

    随着大型语言模型（LLM）的应用扩展到关键领域，其拒答能力变得日益重要。当前方法大多将拒答视为单轮问题，而非对话性问题。这一问题对于保障LLM免受对抗性威胁尤为重要，因为这些威胁近期已从单轮攻击演变为复杂的多轮对话利用手段，恶意意图会在多轮对话中逐渐显现。传统防御方法难以防范多轮攻击，且无法对其拦截攻击的比例提供正式保证。在此，我们提出了Conf-Guard，这是一个新颖的框架，其运作方式是跟踪一个在整个对话过程中动态演变的标量分数，并在该分数突破阈值时终止对话。我们证明，可以选择适当的阈值以实现无分布假设的保形保证。

    arXiv:2611.35088v1 Announce Type: cross  Abstract: As the applications of large language models (LLMs) expand to critical domains, their capacity for abstention becomes increasingly vital. Current methods treat abstention mostly as a single-turn problem, rather than a conversational one. This issue is of particular importance for securing LLMs against adversarial threats, which have recently shifted from single-turn attacks to sophisticated conversational exploits where malicious intent gradually unfolds across multiple turns. Traditional defences struggle to guard against multi-turn attacks and do not offer formal guarantees on the percentage of attacks they block. Here, we propose Conf-Guard, a novel framework that operates by keeping track of a scalar score which dynamically evolves throughout the conversation, and by terminating the conversation if the score breaches a threshold. We show that the threshold can be selected so as to achieve a distribution-free conformal guarantee, wh
    
[^43]: 多分类的几何学：从原始-对偶概率坐标到欧几里得实现

    The Geometry of Multiclass Classification: From Primal-Dual Probability Coordinates to Euclidean Realization

    [https://arxiv.org/abs/2611.35070](https://arxiv.org/abs/2611.35070)

    本文揭示了独热—softmax—交叉熵框架的几何结构，证明概率分布与相对logits构成Legendre对偶的耦合描述，其中方向决定类别决策、半径控制预测集中程度，从而将概率坐标与神经网络的欧几里得特征空间统一起来。

    

    多分类任务通过交叉熵将类别预测与独热目标进行比较，而神经网络则通过logits（对数几率）和所学习的欧几里得特征来实现这些预测。我们研究了传统的独热—softmax—交叉熵表述的几何结构如何连接这些表示。概率分布与相对logits构成类别模型的耦合描述：负熵与log-sum-exp是Legendre对偶势函数，而独热交叉熵既是KL散度也是Fenchel-Young间隙。中心化操作消除了logits的公共平移冗余。在此空间中，方向决定相对对数几率与类别决策，而半径控制对数几率的大小与预测的集中程度。我们结合两条互补的路径来识别规范的类别方向。概率空间中保持对称性的重心到顶点的线段，在逆softmax映射下映为规范的（类别方向）……

    arXiv:2611.35070v1 Announce Type: cross  Abstract: Multiclass classification compares categorical predictions with one-hot targets through cross-entropy, while neural networks realize these predictions through logits and learned Euclidean features. We investigate how the geometry of the conventional one-hot, softmax, cross-entropy formulation connects these representations. Probability distributions and relative logits form coupled descriptions of the categorical model: negative entropy and log-sum-exp are Legendre-dual potentials, and one-hot cross-entropy is both a KL divergence and a Fenchel--Young gap. Centering removes the common-shift redundancy of logits. In this space, direction determines relative log-odds and class decisions, while radius controls log-odds magnitude and prediction concentration. We combine two complementary paths to identify canonical class directions. A symmetry-preserving barycenter-to-vertex segment in probability space maps under inverse softmax to a cano
    
[^44]: 算子学习中谱偏差的动力学

    The Dynamics of Spectral Bias in Operator Learning

    [https://arxiv.org/abs/2611.34988](https://arxiv.org/abs/2611.34988)

    该论文的核心发现是：算子学习中的谱偏差本质上由训练更新核的特征基决定而非波数基——误差沿核的小特征值方向收缩，光滑激励下所有线性与非线性模型都呈现高波数方向的谱偏差，而白噪声激励下线性模型可完全学到算子、非线性模型则在与训练样本耦合相关的慢方向上残留误差。

    

    谱偏差是指神经网络在学习目标时先学习低波数内容、后学习高波数内容的现象。我们分析了神经算子在离散泊松问题上的训练动力学，发现这种偏差是支配训练更新的核的特征基的性质，而非通常用来报告偏差的波数基的性质。未能学到算子的模型会将误差保留在该核的小特征值对应的特征方向上，这些特征值决定了训练收缩误差的速率。在光滑激励（其高波数方差很小）下，无论线性还是非线性模型，在高波数内容的特征向量方向上都具有小特征值。在白噪声激励下，线性模型能够学到算子，而非线性模型在慢方向上保留误差，这些慢方向依赖于核中训练样本之间的耦合，对于GELU全连接网络而言……（原文摘要在此处截断）

    arXiv:2611.34988v1 Announce Type: cross  Abstract: Spectral bias is the phenomenon where neural networks learn the low-wavenumber content of a target before its high-wavenumber content. We analyze the training dynamics of neural operators on the discrete Poisson problem and find that the bias is a property of the eigenbasis of the kernel that governs the training update, not of the wavenumber basis in which it is usually reported. A model that does not learn the operator retains its error in the eigendirections of this kernel with small eigenvalues, the rates at which training contracts the error. Under smooth forcing, which places little variance at high wavenumbers, every model, linear or nonlinear, has small eigenvalues along eigenvectors with high-wavenumber content. Under white forcing the linear models learn the operator, while the nonlinear models retain error in slow directions that depend on the coupling between training samples in the kernel and, for the GELU dense network, v
    
[^45]: 线性算子方程的核框架

    A Kernel Framework for Linear Operator Equations

    [https://arxiv.org/abs/2611.31626](https://arxiv.org/abs/2611.31626)

    该论文提出了一个统一的再生核希尔伯特空间框架，将带非局部项或异质约束的线性算子方程的求解归结为单个线性系统，并借助Nyström近似降低大规模配置点问题的计算成本。

    

    求解具有非局部项或异质约束的线性算子方程通常需要特定的数值格式。我们开发了一种基于将此类方程嵌入再生核希尔伯特空间（RKHS）的统一方法。微分算子、边界算子和积分算子在RKHS中由其Riesz表示元表示。方程在有限多个配置点上以正则化最小二乘意义求解。所得解是算子诱导表示元的有限线性组合，并通过求解单个线性系统获得。其敏感性（如金融中的希腊字母）可通过直接微分得到。为降低大规模配置点集的计算成本，我们引入了一种基于对算子诱导表示元进行子采样的Nyström近似。在正则化经验范数意义下，该方法在缩减的试探空间内给出该解的最佳逼近。数值算例涵盖常（微分方程等）

    arXiv:2611.31626v1 Announce Type: cross  Abstract: Solving linear operator equations with nonlocal terms or heterogeneous constraints often requires specific numerical schemes. We develop a unified approach based on embedding such equations into a reproducing kernel Hilbert space (RKHS). Differential, boundary, and integral operators are represented by their Riesz representers in the RKHS. The equations are solved in the regularized least-squares sense at finitely many collocation points. The solution is a finite linear combination of operator-induced representers and is obtained from a single linear system. Its sensitivities, such as financial Greeks, follow by direct differentiation. To reduce the computational cost for large collocation sets, we introduce a Nystr\"om approximation based on subsampling the operator-induced representers. It yields the best approximation of this solution within the reduced trial space, in a regularized empirical norm. Numerical examples cover ordinary,
    
[^46]: 最小二乘数据选择中标签的价值

    The Value of Labels in Data Selection for Least Squares

    [https://arxiv.org/abs/2611.28169](https://arxiv.org/abs/2611.28169)

    该论文量化了最小二乘数据选择中“看到标签”的价值：仅用特征的最优选择者最坏情况超额损失率为 $d\kappa/n$，而利用标签可将主导常数改善至 $d\kappa/2$，即在低维（$d\le4$）情形下标签恰好带来两倍的收益。

    

    假设一个选择者面对一个有限的带标签数据集，并从中选取 $n$ 行（允许重复）。随后对被选中的行拟合普通最小二乘（不加权），并以最优损失为单位衡量该拟合在整个数据集上的超额损失。在没有进一步假设的情况下，该比率不会随 $n$ 衰减。我们研究了具有 $d$ 个特征、且各行归一化杠杆值至多为 $\kappa$ 的情形，并确定或界定了其主导常数。必须在看到标签之前就确定其选择规则的选择者，无论怎样利用特征信息，其最优最坏情况比率在一阶意义下均为 $d\kappa/n$。而对于标量标签，能够看到标签的选择者可以取得介于 $d\kappa/(2n)$ 与 $d\kappa\Lambda_d/n$ 之间的值，其中 $\Lambda_d<1$ 是均值选择的舍入常数。当 $d\le4$ 时，该常数为 $d\kappa/2$，因此在这种情形下标签恰好价值两倍；而对于单一特征的情形……（原文截断）

    arXiv:2611.28169v1 Announce Type: cross  Abstract: Suppose a selector sees a finite labelled dataset and chooses $n$ of its rows, with repetition. Ordinary least squares is then fitted to the rows that were chosen, without weights, and the excess loss of the fit on the full dataset is measured in units of the optimal loss. Without further assumptions this ratio does not decay with $n$. We examine the problem for $d$ features and rows of normalized leverage at most $\kappa$, and determine or bound the leading constants. A selector that must establish its rule before seeing the labels has an optimal worst-case ratio of $d\kappa/n$ to leading order, whatever use it makes of the features. With scalar labels, a selector that sees the labels achieves a value between $d\kappa/(2n)$ and $d\kappa\Lambda_d/n$, where $\Lambda_d<1$ is the rounding constant of mean selection. For $d\le4$, the constant is then $d\kappa/2$, so that labels are worth exactly a factor of two there, and for one feature a
    
[^47]: 椭圆采样：面向高斯分布及更广泛情形的最优插值调度

    Elliptic Sampling: Optimal Interpolant Schedules for Gaussians and Beyond

    [https://arxiv.org/abs/2611.18542](https://arxiv.org/abs/2611.18542)

    该论文提出了一种基于复化ODE轨迹解析性质的插值调度设计新框架，通过保角映射精确求解得到由雅可比椭圆函数参数化的保方差椭圆调度族，并结合Zolotarev最优有理函数逼近构建了能根据目标分布条件数自适应优化的新采样算法Zoloflow。

    

    基于随机插值的生成建模需要确定两个关键选择：连接初始分布与目标分布的插值调度，以及由此得到的概率流ODE的高效离散化方法。在这项工作中，我们提出了一个基于（复化后）ODE轨迹解析性质的调度/离散化联合设计新框架，该解析性质进而保证了良好的数值行为。我们的公式可以通过保角映射精确求解，从而得到一个由雅可比椭圆函数参数化的、自然的保方差椭圆调度族。将椭圆调度与量身定制的离散化方法相结合，我们得到了Zoloflow——一种与Zolotarev最优有理函数逼近密切相关的新采样算法。关键之处在于，椭圆调度与Zoloflow都显式地纳入了目标分布的条件数 $\kappa$，并可退化为经典的……（摘要截断）

    arXiv:2611.18542v1 Announce Type: cross  Abstract: Generative modeling based on stochastic interpolants requires specifying two key choices: an interpolant schedule bridging the initial and target distributions, and an efficient discretization of the resulting probability-flow ODE. In this work, we introduce a new framework for joint schedule/discretization design based on the analyticity properties of the (complexified) ODE trajectories, which in turn ensure good numerical behavior. Our formulation can be solved exactly via conformal mapping, yielding a natural family of variance-preserving elliptic schedules, parametrized by Jacobi elliptic functions. Pairing an elliptic schedule with a tailored discretization, we obtain Zoloflow, a new sampling algorithm closely connected to Zolotarev's optimal rational function approximants. Crucially, both the elliptic schedule and Zoloflow explicitly incorporate the condition number $\kappa$ of the target distribution and reduce to the classical 
    
[^48]: 评估外部有效性的敏感性分析框架

    A Sensitivity Framework for Assessing External Validity

    [https://arxiv.org/abs/2611.16242](https://arxiv.org/abs/2611.16242)

    该论文提出了一个基于优化的部分识别敏感性分析框架，使研究者能够在站点数量有限的条件下，借助灵活的仿射参数限制（如效应层级原则）评估实验结果的外部有效性，并针对由此产生的估计量开发了新的去偏方法。

    

    评估实验结果的外部有效性是因果推断中普遍存在的挑战，因为内部有效的发现未必能够推广到实验开展站点之外。由于站点数量通常少于调节因果效应的站点级变量数量，我们开发了一个部分识别框架，使研究者能够在允许跨站点级变量进行外推的广泛假设下评估外部有效性。我们基于优化的方法可以容纳任意仿射族的参数限制，例如交互项受直接效应支配（即“效应层级原则”）。由于标准的估计方程论证不适用于我们的设定——负责部分识别的欠定参数方向会使协方差矩阵奇异——我们针对由此得到的估计量开发了一种新颖的去偏方法。

    arXiv:2611.16242v2 Announce Type: replace-cross  Abstract: Assessing the external validity of experimental results is a pervasive challenge in causal inference as internally valid findings need not generalize beyond sites in which the experiments were conducted. Since the number of sites is often smaller than the number of site-level variables that moderate causal effects, we develop a partial identification framework that lets practitioners assess external validity under a wide range of assumptions that allow extrapolation across site-level variables. Our optimization-driven approach can accommodate any affine family of parameter restrictions, such as interaction terms being dominated by direct effects (the "effect hierarchy principle"). Since standard estimating-equation arguments do not apply in our setting---underspecified parameter directions responsible for partial identification make the covariance matrix singular---we develop a novel debiasing approach for estimands given by co
    
[^49]: 基于参数对称性的前馈ReLU网络的紧致覆盖数界

    Sharp Covering-Number Bounds for Feedforward ReLU Networks via Parameter Symmetries

    [https://arxiv.org/abs/2611.15300](https://arxiv.org/abs/2611.15300)

    本文完整刻画了ReLU网络的参数对称性（正通道缩放与通道置换），证明商化这些对称性可得到紧致的覆盖数上界——指数从参数量S降至S-H并再除以置换因子G，且匹配下界证实了该界的最优性。

    

    在神经网络中，不同的参数配置可以实现相同的输入-输出映射，这表明名义上的参数数量夸大了函数复杂度。我们刻画了ReLU和Leaky ReLU网络在全连接、卷积和残差架构中的参数空间对称性。具体而言，我们证明了每个保持网络函数的全局拟解析参数映射都是正通道缩放与通道置换的复合。对这两种对称性进行商化处理，可以得到有界参数网络的一致覆盖数上界：正缩放将指数从参数数量 $S$ 降低到 $S-H$（其中 $H$ 为可缩放通道数），而置换对称性则将该界除以通道置换的阶乘数 $G$。匹配的下界表明，对于每个固定架构，$S-H$ 都是紧致的。对于单隐层全连接网络，在一般可辨识条件下……（摘要原文在此处截断）

    arXiv:2611.15300v2 Announce Type: replace  Abstract: In neural networks, distinct parameter configurations can realize the same input--output mapping, indicating that nominal parameter counts overstate functional complexity. We characterize the parameter-space symmetries of ReLU and Leaky ReLU networks across fully connected, convolutional, and residual architectures. Specifically, we prove that every global quasianalytic parameter map preserving the network function is a composition of positive channel scaling and channel permutation. Quotienting out both symmetries yields uniform covering-number upper bounds for bounded-parameter networks: positive scaling reduces the exponent from the parameter count $S$ to $S-H$ (for $H$ scalable channels), while permutation symmetry divides the bound by the factorial count $G$ of channel permutations. Matching lower bounds show that $S-H$ is sharp for each fixed architecture. For one-hidden-layer fully connected networks and under generic identifi
    
[^50]: 离散时间尺度上用于生存分析与竞争风险的泊松超级学习

    Poisson Super Learning For Survival And Competing Risks On A Discretized Time Scale

    [https://arxiv.org/abs/2611.03256](https://arxiv.org/abs/2611.03256)

    该论文提出泊松超级学习器，利用分段常数风险模型与泊松似然的对应关系，通过泊松元学习器几何式组合候选风险学习器，实现右删失数据下可扩展的生存与竞争风险预测。

    

    我们提出了泊松超级学习器（Poisson Super Learner），这是一种可扩展的集成学习方法，用于处理带右删失数据的生存分析与竞争风险预测。该方法利用了分段常数风险模型的似然与泊松似然之间的对应关系。在将数据按选定的时间划分进行扩展后，各候选风险学习器在统一的泊松损失下进行训练，并通过泊松元学习器将交叉验证得到的对数风险预测进行组合。最终得到的集成模型是各候选风险函数的几何组合，可用于估计生存概率和特定病因的绝对风险。泊松超级学习框架具有模块化特性，原则上可以纳入任何能够估计区间特定风险的模型，包括参数模型、惩罚模型、加性模型以及其他机器学习风险模型。训练过程直接针对特定病因风险，无需显式建模……

    arXiv:2611.03256v2 Announce Type: replace-cross  Abstract: We introduce the Poisson Super Learner, a scalable ensemble method for survival and competing risks prediction with right-censored data. The approach exploits the correspondence between the likelihood of piecewise-constant hazard models and the Poisson likelihood. After expanding the data over a chosen time partition, candidate hazard learners are trained under a common Poisson loss, and cross-validated log-hazard predictions are combined by a Poisson meta learner. The resulting ensemble is a geometric combination of candidate hazards, and can be used to estimate survival probabilities and cause-specific absolute risks. The Poisson Super Learner framework is modular and can in principle incorporate any learner that can estimate interval-specific hazards, including parametric, penalised, additive, and other machine-learning hazard models. Training targets the cause-specific hazard directly and does not require explicit modelling
    
[^51]: 无需重新学习物理对称性：球面上的SO(3)等变卷积神经网络（CNN）

    Learning without relearning physical symmetry: an SO(3)-equivariant convolutional network (CNN) on the sphere

    [https://arxiv.org/abs/2610.23821](https://arxiv.org/abs/2610.23821)

    本文提出了一种专为HEALPix球面像素化设计的SO(3)等变卷积神经网络，利用可操纵滤波器、平行移动和自旋加权特征实现可证明的精确等变性，使网络无需消耗训练数据来学习物理对称性。

    

    许多物理科学中最重要的数据集天然存在于球面上，且这些数据通常不带有优先的位置或取向。使用不反映这种对称性的方法会导致高得多的模拟需求，这对科学分析而言可能是灾难性的（迫使人们依赖廉价且不完善的模型，从而使结果产生偏差）。我们提出了一种新颖的球面规范等变网格架构实现，该架构专为球面的层次等面积等纬度像素化（HEALPix）而设计。SO(3)等变卷积由可操纵滤波器、平行移动和自旋加权特征构建而成。该架构直接提供了精确的对称性，因此网络无需花费训练数据去学习它。在给定频带限制的条件下，卷积运算被构建为具有可证明的精确等变性。我们的完整CNN可以将SO(3)不变性误差控制在……（原文在此截断）

    arXiv:2610.23821v1 Announce Type: cross  Abstract: Many of the most important datasets in the physical sciences live natively on the sphere, and these data often carry no preferred position or orientation. Using methods that do not reflect this symmetry leads to far higher simulation requirements, which can be catastrophic for scientific analyses (forcing reliance on cheap, imperfect models that bias results). We present a novel spherical implementation of a gauge equivariant mesh architecture that is specifically designed for the Hierarchical Equal Area isoLatitude Pixelization (\healpix{}) of the sphere. The $\mathrm{SO}(3)$-equivariant convolution is built from steerable filters, parallel transport and spin-weighted features. The architecture supplies the exact symmetry, so the network does not spend training data learning it. The convolution operations are constructed to give provably exact equivariance, given a band-limit. Our full CNNs can achieve SO(3)-invariance error at per-ce
    
[^52]: 面向非配对数据逆问题的重建感知分布匹配

    Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data

    [https://arxiv.org/abs/2610.06297](https://arxiv.org/abs/2610.06297)

    该论文在基于分布匹配的非配对前向算子估计中引入清晰图像一侧的重建比较——要求真实退化图像经可微即插即用算法重建后的分布匹配清晰图像分布——从而约束那些仅靠测量分布匹配几乎无法约束、却被逆问题试图恢复的被抑制成分，使算子估计更可靠地服务于逆问题求解。

    

    从非配对数据中恢复成像系统的前向算子，既能省去标定硬件，也无需监督学习所要求的清晰/退化图像对——而对于真实镜头，这样的图像对往往无法获取。现有的通过分布匹配显式估计前向算子的非配对方法，仅通过候选算子所生成的测量结果来评估该算子，即要求其生成测量的分布与真实测量的分布相匹配。被算子抑制的成分在退化图像中几乎不出现，因此在这样的准则下对算子的约束极弱；然而逆问题恰恰是要恢复这些成分。其结果是，作为前向模型几乎难以区分的两个算子，在逆求解时可能表现出巨大差异。我们通过在清晰图像一侧增加比较来解决这一问题：真实退化图像经重建后，其分布应与清晰图像的分布相符。重建由可微分的即插即用算法计算……

    arXiv:2610.06297v2 Announce Type: replace  Abstract: Recovering the forward operator of an imaging system from unpaired data avoids both calibration hardware and the clean/degraded pairs that supervision requires---pairs that, for a real lens, are often impossible to acquire. Existing unpaired approaches that explicitly estimate the forward operator by distribution matching evaluate a candidate only through the measurements it generates, whose distribution should match that of the real ones. Components suppressed by the operator are barely present in the degraded images, and therefore barely constrain the operator under such a criterion. Yet inversion precisely tries to recover them. As a result, two operators that are nearly indistinguishable as forward models can invert very differently. We address this by adding a comparison on the clean side: real degraded images, once restored, should be distributed like clean ones. Restorations are computed by a differentiable plug-and-play algor
    
[^53]: PACE：基于预训练表格基础模型的即插即用上下文嵌入特征筛选方法

    PACE: Plug-and-Play Contextual Embedding for Feature Screening with Pretrained Tabular Foundation Models

    [https://arxiv.org/abs/2609.23574](https://arxiv.org/abs/2609.23574)

    PACE通过在特征打分规则前插入冻结的预训练表格基础模型编码器，将特征扩展为高维上下文表示，从而以极小的额外成本显著提升高维表格数据的特征筛选效果和下游预测性能。

    

    在高维表格学习中，特征筛选提供了一种轻量级、与模型无关的方法，可在模型拟合前去除无关特征。然而，直接对原始值进行打分可能会遗漏非线性或分布结构。我们提出了PACE（即插即用上下文嵌入），它在现有的特征打分规则之前插入一个冻结的表格基础模型（TFM）列编码器，将每个特征扩展为更高维度的上下文表示。在对照研究中，PACE仅以适度的额外编码成本，改进了对复杂非线性依赖关系的原始空间筛选。这些收益进一步转化为TALENT数据集上的下游预测性能提升：PACE-DC将二分类AUC提升了0.077，多分类宏平均AUC提升了0.064，在十个学习器上归一化RMSE的中位数改进为0.063。匹配的随机权重和随机特征对照实验表明，PACE的收益来自预训练结构本身，而非单纯的维度扩展。

    arXiv:2609.23574v1 Announce Type: cross  Abstract: In high-dimensional tabular learning, feature screening provides a lightweight, model-agnostic way to remove irrelevant features before model fitting. However, scoring raw values directly can miss nonlinear or distributional structure. We introduce PACE (Plug-and-Play Contextual Embedding), which inserts a frozen tabular foundation model (TFM) column encoder before an existing feature-scoring rule, expanding each feature into a higher-dimensional contextual representation. Across controlled studies, PACE improves raw-space screening of complex nonlinear dependence with only modest additional encoding cost. These gains translate to downstream prediction on TALENT datasets: PACE-DC improves binary AUC by 0.077 and multiclass macro-AUC by 0.064, with a median normalized RMSE improvement of 0.063 across ten learners. Matched random-weight and random-feature controls show that PACE gains from pretrained structure beyond generic dimensional 
    
[^54]: TabPFN-3.5：技术报告

    TabPFN-3.5: Technical Report

    [https://arxiv.org/abs/2609.17895](https://arxiv.org/abs/2609.17895)

    TabPFN-3.5 是一款新的旗舰表格基础模型，在标准及非独立同分布、多模态、高基数、宽表等实际表格任务上全面超越 TabPFN-3 和现有基线，并提供了速度提升最高 3 倍的 TabPFN-3.5-Fast 和增强多模态能力的 TabPFN-3.5-Plus 变体。

    

    我们推出 TabPFN-3.5，这是我们的全新旗舰表格基础模型。它在广泛的表格任务上显著超越了其前代模型 TabPFN-3 以及所有现有基线。TabPFN-3.5 在 TabArena 的标准表格预测任务上创造了新的最先进水平，并将其扩展到实际从业者会遇到的数据场景：具有时间或分组划分的非独立同分布数据、包含字符串、文本和图像的表格、高基数类别特征，以及具有众多特征的宽表。这些优势延续到我们的任务专用框架中：在关系型数据上达到最先进水平，并具备更强的时间序列预测能力。为了实现更快的推理，我们的变体 TabPFN-3.5-Fast 运行速度最高可达 TabPFN-3 的 3 倍，同时保留了大部分精度提升。此外，我们升级了 TabPFN-3.5-Plus，通过先进的文本和日期处理以及专有推理优化扩展了多模态能力。最后，我们发布了一个新的版本。

    arXiv:2609.17895v1 Announce Type: new  Abstract: We introduce TabPFN-3.5, our new flagship Tabular Foundation Model. It significantly outperforms its predecessor, TabPFN-3, and all existing baselines across a broad range of tabular problems. TabPFN-3.5 sets a new state of the art on standard tabular prediction in TabArena, and extends it to the data practitioners encounter in practice: non-i.i.d. data with temporal or grouped splits, tables with strings, text and images, high-cardinality categorical features, and wide tables with many features. These gains carry over to our task-specific harnesses: state of the art on relational data and stronger time-series forecasting. For faster inference, our variant TabPFN-3.5-Fast runs up to 3x faster than TabPFN-3 while keeping most of the accuracy gains. In addition, we upgrade TabPFN-3.5-Plus, expanding our multimodal capabilities with advanced text and date handling alongside proprietary inference optimizations. Finally, we release a new vers
    
[^55]: 基于预训练嵌入向量的非结构化数据计量经济学

    Econometrics with Pre-Trained Embeddings for Unstructured Data

    [https://arxiv.org/abs/2607.17378](https://arxiv.org/abs/2607.17378)

    本文针对经济学家使用预训练深度学习模型提取嵌入向量作为协变量这一流行做法，提供了理论基础，并提出“可迁移性”等充分条件，以解决预训练模型跨任务适用性不明和嵌入函数识别困难这两大问题。

    

    图像和文本等非结构化数据在实证经济学中的应用日益增多。由于在非结构化数据上训练机器学习模型成本高昂，经济学家通常使用计算机科学家开发的现成预训练深度学习模型来提取嵌入向量，然后将这些嵌入向量作为协变量用于目标经济分析。尽管这种做法很流行，但其理论基础仍然有限，主要存在两个困难：第一，预训练模型通常是在不同的数据集上针对不同的任务训练的，因此尚不清楚何时能够将其可靠地用于目标任务；第二，嵌入函数存在识别问题，这使其估计误差以及该误差对目标任务影响的分析变得复杂。我们提供了克服这些困难的充分条件，其中我们称之为“可迁移性”的关键条件决定了收敛速度（摘要在此处截断）

    arXiv:2607.17378v2 Announce Type: replace  Abstract: Unstructured data, such as images and text, are increasingly used in empirical economics. Since training machine-learning models on unstructured data is costly, economists often use off-the-shelf pre-trained deep learning models developed by computer scientists to extract embeddings, which are then used as covariates in target economic analyses. Despite the popularity of this practice, its theoretical foundations remain limited. There are two main difficulties. First, pre-trained models are typically trained on different datasets and for different tasks, making it unclear when they can be used reliably for the target task. Second, the embedding function is subject to an identification problem, complicating the analysis of its estimation error and the effect of that error on the target task. We provide sufficient conditions to overcome these difficulties. A key condition, which we call transferability, governs the convergence rate we 
    
[^56]: 随机化哈密顿蒙特卡洛的加速混合时间

    Accelerated Mixing Time of Randomized Hamiltonian Monte Carlo

    [https://arxiv.org/abs/2607.12902](https://arxiv.org/abs/2607.12902)

    本文证明了理想化随机化哈密顿蒙特卡洛在均匀、三角、指数等广泛的对数凹积分时间分布下，对满足 Talagrand 不等式的对数凹目标具有加速混合保证，总期望积分时间仅为 $(1/\sqrt{\alpha})\log(1/\varepsilon)$ 量级。

    

    我们证明了理想化的随机化哈密顿蒙特卡洛（RHMC）对于支撑在 $\mathbb{R}^d$ 上、形如 $\nu\propto e^{-f}$ 的对数凹密度具有加速混合保证，其中 $f$ 二次连续可微且梯度满足 Lipschitz 连续。RHMC 交替执行独立随机积分时间下的精确哈密顿流与高斯速度刷新。我们的保证对于 $[0,\infty)$ 上具有非增对数凹密度的任意积分时间分布均成立，包括均匀分布、三角分布和指数分布。我们以规定迭代次数后输出分布的 KL 散度衡量精度，以总期望积分时间衡量计算成本。对于满足常数为 $\alpha$ 的 Talagrand 不等式的对数凹目标，我们采用量级为 $1/\sqrt{\alpha}$ 的常数积分时间尺度，得到了量级为 $(1/\sqrt{\alpha})\log(1/\varepsilon)$ 的总期望积分时间（原文摘要在此处截断）。

    arXiv:2607.12902v2 Announce Type: replace-cross  Abstract: We show that idealized Randomized Hamiltonian Monte Carlo (RHMC) has accelerated mixing guarantees for log-concave densities $\nu\propto e^{-f}$ supported on $\mathbb{R}^d$, where $f$ is twice continuously differentiable with Lipschitz-continuous gradient. RHMC alternates exact Hamiltonian flow for independent random integration times with Gaussian velocity refreshments. Our guarantee holds for every integration-time distribution with non-increasing log-concave density on $[0,\infty)$, including the uniform, triangular, and exponential distributions. We measure accuracy by the KL divergence of the output law after a prescribed number of iterations, and cost by the total expected integration time. For a log-concave target satisfying Talagrand's inequality with constant $\alpha$, we use a constant integration-time scale of order $1/\sqrt{\alpha}$ and obtain a total expected integration time of order $(1/\sqrt{\alpha})\log(1/\vare
    
[^57]: 面向鲁棒电力系统运行的决策校准预测集

    Decision-calibrated prediction sets for robust power system operations

    [https://arxiv.org/abs/2606.02081](https://arxiv.org/abs/2606.02081)

    该论文提出决策校准的条件多变量预测集作为电力系统鲁棒调度的不确定性集，通过两步框架将集合位置与形状的似然学习同集合大小校准相分离，避免了传统覆盖率校准导致集合过大和运行成本升高的问题。

    

    鲁棒优化提供了一种可行的途径，用于在受天气依赖性可再生能源不确定性主导的电力系统中平衡运行成本与可靠性，但其性能关键取决于不确定性集的构建。数据驱动方法从历史观测数据或预测模型构建不确定性集，并通常针对规定的覆盖率进行校准，这足以满足运行可靠性要求。然而，由于运行决策即使对于不确定性集之外的实现场景也能满足所有约束条件，基于覆盖率的校准可能导致不确定性集不必要地过大，从而带来更高的运行成本。我们提出了决策校准的条件多变量预测集，作为鲁棒调度的不确定性集。我们的两步框架将基于似然的集合位置和形状学习与满足运行可靠性目标的集合大小校准分离开来。首先，我们使用基于范数的分数来捕捉……

    arXiv:2606.02081v2 Announce Type: replace-cross  Abstract: Robust optimization offers a tractable approach to balance operating costs and reliability in power systems dominated by weather-dependent renewable uncertainty, but its performance depends critically on the uncertainty set. Data-driven approaches construct uncertainty sets from historical observations or predictive models and often calibrate them for prescribed coverage, which suffices for operational reliability. However, as operating decisions can satisfy all constraints for realizations outside the uncertainty set, coverage-based calibration can lead to unnecessarily large sets and higher operating costs. We propose decision-calibrated conditional multivariate prediction sets that serve as uncertainty sets for robust scheduling. Our two-step framework separates likelihood-based learning of set location and shape from calibration of set size to meet an operational reliability target. First, we use norm-based scores that capt
    
[^58]: 复杂度路由器：面向时间序列预测的成本感知基础模型部署

    The Complexity Router: Cost-Aware Foundation Model Deployment for Time Series Forecasting

    [https://arxiv.org/abs/2605.24381](https://arxiv.org/abs/2605.24381)

    提出一种推理前的“复杂度路由器”，仅依据谱熵、变异系数、季节自相关和趋势强度四个历史特征，将每条时间序列分配给基础模型或轻量级专门模型，在保持甚至提升预测精度的同时大幅降低基础模型的推理成本。

    

    面向时间序列预测的基础模型具备零样本泛化能力，但其推理成本可能显著高于轻量级监督式专门模型，而从业者在何种情况下值得付出这一成本方面缺乏指导。我们提出了“复杂度路由器”，这是一种推理前的路由器，利用序列历史的四个特征——谱熵、变异系数、季节自相关和趋势强度——将每条序列分配给基础模型或专门模型。路由阶段不运行任何模型。基础模型和专门模型在部署前于校准集上选定，我们在100次重复的校准/留出集划分上对留出序列报告结果，每个模型仅训练一次。在M4 Daily数据集上，当基础模型与线性专门模型精度接近时，"4选1投票”规则优于始终使用基础模型的策略（MASE分别为1.179和1.206），同时仅将31.6%的序列发送给基础模型，且该结论在全部100次重复实验中均成立。（原文摘要在此处截断）

    arXiv:2605.24381v2 Announce Type: replace-cross  Abstract: Foundation models (FMs) for time series forecasting offer zero-shot generalization, but their inference cost can be significantly higher than that of lightweight supervised specialists, and practitioners lack guidance on when that cost is justified. We introduce the Complexity Router, a pre-inference router that assigns each series to an FM or to a specialist using four features of its history: spectral entropy, coefficient of variation, seasonal autocorrelation and trend strength. No model is run at routing time. The FM and the specialist are chosen on a calibration split before deployment, and we report results on held-out series over 100 repeated calibration and holdout splits, with each model trained once. On M4 Daily, where the FM and a linear specialist are close in accuracy, a 1-of-4 vote rule improves on always-FM (MASE 1.179 against 1.206) while sending only 31.6% of series to the FM, and does so in all 100 repeated ro
    
[^59]: TabPFN-3：技术报告

    TabPFN-3: Technical Report

    [https://arxiv.org/abs/2605.13986](https://arxiv.org/abs/2605.13986)

    TabPFN-3在合成数据上预训练，将表格基础模型的最先进性能扩展至百万行规模数据集，以单次前向传播在速度和精度上全面超越调优后的梯度提升树等基线模型，并将优势拓展至时间序列、关系型和表格文本数据。

    

    表格数据支撑着科学和工业领域中大多数高价值的预测问题，而TabPFN已经推动了这一模态的基础模型革命。TabPFN-3基于用户反馈设计，在此前版本的基础上，将最先进的性能扩展到拥有100万训练行的数据集，并大幅缩短训练和推理时间。TabPFN-3仅在来自先验分布的合成数据上进行预训练，极大地推进了表格预测的前沿水平，并在时间序列、关系型数据和表格文本数据上带来了显著增益。在标准表格基准TabArena上，TabPFN-3仅需一次前向传播便能以显著优势超越所有其他模型（包括经过调优和集成的基线方法），并在速度/性能权衡上实现帕累托最优。在更加多样化的数据集上，TabPFN-3在多类别数据集上排名第一，并在训练行数多达100万的数据集上击败了经过8小时调优的梯度提升树基线模型。

    arXiv:2605.13986v4 Announce Type: replace  Abstract: Tabular data underpins most high-value prediction problems in science and industry, and TabPFN has driven the foundation model revolution for this modality. Designed with feedback from our users, TabPFN-3 builds on this foundation to scale state-of-the-art performance to datasets with 1M training rows and substantially reduce training and inference time. Pretrained exclusively on synthetic data from our prior, TabPFN-3 dramatically pushes the frontier of tabular prediction and brings substantial gains on time series, relational, and tabular-text data. On the standard tabular benchmark TabArena, a forward pass of TabPFN-3 outperforms all other models, including tuned and ensembled baselines, by a significant margin, and pareto-dominates the speed/performance frontier. On more diverse datasets, TabPFN-3 ranks first on datasets with many classes, and beats 8-hour-tuned gradient-boosted-tree baselines on datasets up to 1M training rows a
    
[^60]: 一次拟合CATE：无需样本分割的模型辅助随机化检验

    Fit CATE Once: Model-Assisted Randomization Tests Without Sample Splitting

    [https://arxiv.org/abs/2605.09116](https://arxiv.org/abs/2605.09116)

    该论文提出了一种无需样本分割的模型辅助随机化检验方法，通过从残差化结果的协方差结构中估计无符号CATE，成功结合了随机化检验的有效推断能力与灵活处理效应模型捕捉效应异质性的能力。

    

    随机化检验和灵活的处理效应模型为分析随机化面板实验数据提供了互补的优势：前者在已知分配机制下提供有效推断，而后者能够捕捉效应异质性的复杂模式。我们开发了无需样本分割即可结合这两种优势的模型辅助随机化检验。其关键思想是从残差化结果变量的协方差结构中估计无符号版本的条件下平均处理效应（CATE），同时将实际实现的分配留给随机化推断。我们为所提出的无符号CATE估计量建立了识别性和一致性，并为CATE辅助随机化检验建立了有效性。在交错采用、平行组和交叉设计下的合成数据实验表明，所提出的CATE辅助随机化检验能够控制第一类错误并实现……

    arXiv:2605.09116v2 Announce Type: replace-cross  Abstract: Randomization tests and flexible treatment-effect models offer complementary strengths for analyzing data from randomized panel experiments: the former provide valid inference under the known assignment mechanism, while the latter can capture complex patterns of effect heterogeneity. We develop model-assisted randomization tests that combine these strengths without sample splitting. The key idea is to estimate an unsigned version of the conditional average treatment effect (CATE) from the covariance structure of residualized outcomes, while leaving the realized assignments for randomization inference. We establish identification and consistency for the proposed unsigned CATE estimators, as well as validity for the CATE-assisted randomization tests. Synthetic data experiments under staggered-adoption, parallel-group, and crossover designs show that the proposed CATE-assisted randomization test controls Type I error and achieves 
    
[^61]: 主动多预测驱动推断

    Active Multiple-Prediction-Powered Inference

    [https://arxiv.org/abs/2605.08429](https://arxiv.org/abs/2605.08429)

    提出AM-PPI方法，在统一部署预算下将每个实例分配给成本适宜的多个预测器子集、按残差不确定性采样金标准标签并重新加权预测以最小化方差，从而实现无偏且渐近有效的置信区间。

    

    人工智能在科学和工业中的日益广泛应用，正在不断增加对人工标注与评估的需求。预测驱动推断（PPI）可以通过引入模型预测来减少标注需求，但不同预测器在准确性和查询成本上存在差异，这带来了标注资源分配的联合挑战。标准的PPI和主动统计推断（ASI）形式仅关注单一预测器。我们提出主动多预测驱动推断（AM-PPI），该方法将每个实例路由到成本适宜的预测器子集，按子集残差不确定性的比例抽样金标准标签，并重新加权预测以最小化估计量方差，而这一切都在单一的部署时预算下完成。我们证明了该估计量的无偏性和渐近正态性，从而得到渐近有效的置信区间（CI）。在合成回归、临床一致性监测等实验中……

    arXiv:2605.08429v2 Announce Type: replace-cross  Abstract: The growing use of artificial intelligence (AI) in science and industry is increasing the need for human labels and evaluation. Prediction-powered inference (PPI) can reduce labeling requirements by incorporating model predictions, but predictors differ in both accuracy and query cost, creating a joint challenge of allocating labeling resources. Standard formulations of PPI and active statistical inference (ASI) focus on a single predictor. We propose Active Multiple-Prediction-Powered Inference (AM-PPI), which routes each instance to a cost-appropriate predictor subset, samples gold-standard labels in proportion to the residual uncertainty of the subset, and reweights predictions to minimize estimator variance, all under a single deployment-time budget. We establish unbiasedness and asymptotic normality, yielding asymptotically valid confidence intervals (CIs). Experiments on synthetic regression, clinical consistency monitori
    
[^62]: 早停梯度流的随机矩阵理论：一个瞬态BBP情景

    Random Matrix Theory of Early-Stopped Gradient Flow: A Transient BBP Scenario

    [https://arxiv.org/abs/2604.18450](https://arxiv.org/abs/2604.18450)

    该论文建立了早停梯度流的随机矩阵理论，将学习过程刻画为一次瞬态的BBP相变——即孤立信号特征值短暂地从噪声体谱中分离、随后在过拟合阶段被重新吞没，从而解释了训练中信号先显现后被淹没的普遍现象。

    

    对训练后模型的实证研究常常报告存在一个瞬态区间：在过拟合占主导之前，信号可在有限的梯度下降时间窗口内被检测到。我们提出了一个解析可处理的随机矩阵模型，在线性教师-学生设定下重现了梯度流中的这一现象。在该框架中，学习发生在一个孤立特征值从含噪的体谱中分离出来之时，随后该特征值在过拟合阶段最终消失。关键要素在于输入协方差的各向异性，它在学习动力学中诱导出快速与慢速方向。在一个两块结构的协方差模型中，我们通过一个 $2\times 2$ 的 Dyson 方程推导出了对称化权重矩阵完整的时变体谱，并通过一个秩二行列式公式得到了秩一教师的显式离群特征值条件。由此产生了一个瞬态的 Baik-Ben Arous-Péché (BBP) 相变：依据信号强度和……

    arXiv:2604.18450v2 Announce Type: replace-cross  Abstract: Empirical studies of trained models often report a transient regime in which signal is detectable in a finite gradient descent time window before overfitting dominates. We provide an analytically tractable random-matrix model that reproduces this phenomenon for gradient flow in a linear teacher--student setting. In this framework, learning occurs when an isolated eigenvalue separates from a noisy bulk, before eventually disappearing in the overfitting regime. The key ingredient is anisotropy in the input covariance, which induces fast and slow directions in the learning dynamics. In a two-block covariance model, we derive the full time-dependent bulk spectrum of the symmetrized weight matrix through a $2\times 2$ Dyson equation, and we obtain an explicit outlier condition for a rank-one teacher via a rank-two determinant formula. This yields a transient Baik-Ben Arous-P\'ech\'e (BBP) transition: depending on signal strength and
    
[^63]: 基于学习支撑函数的最大内积搜索摊销方法

    Amortizing Maximum Inner Product Search with Learned Support Functions

    [https://arxiv.org/abs/2603.08001](https://arxiv.org/abs/2603.08001)

    本文提出摊销式MIPS方法，利用“MIPS值函数是键集合的支撑函数”这一关键洞察，训练两个互补的神经网络——回归支撑函数的SupportNet和直接回归最优键的KeyNet——来直接预测MIPS的解，从而摊销重复求解的计算成本。

    

    最大内积搜索（MIPS）是机器学习中的一个关键子程序，需要在数据库（即键）中识别出与给定查询最匹配的向量。我们提出摊销式MIPS：一种基于回归的方法，训练神经网络直接预测MIPS的解，从而摊销在固定键数据库上对从已知分布中抽取的查询反复求解MIPS的成本。我们的核心洞察是，MIPS的值函数正是键集合的支撑函数——这是一种被广泛研究的凸函数，其梯度能够给出最优键。这一洞察启发了两个互补的摊销模型：SupportNet，一个被训练用于回归支撑函数的输入凸神经网络；以及KeyNet，一个直接回归最优键的向量值神经网络。SupportNet可以作为聚类路由器，将查询引导至相关的数据库分区，而KeyNet则可以用作即插即用的……

    arXiv:2603.08001v4 Announce Type: replace  Abstract: Maximum inner product search (MIPS) is a crucial subroutine in machine learning, requiring the identification of a vector taken within a database (the keys) that best aligns with a given query. We propose amortized MIPS: a regression-based approach that trains neural networks to directly predict MIPS solutions, amortizing the cost of repeatedly solving MIPS for queries drawn from a known distribution over a fixed key database. Our key insight is that the MIPS value function is the \emph{support} function of the set of keys, a well-studied convex function whose gradient yields the optimal key. This motivates two complementary amortized models: SupportNet, an input-convex neural network trained to regress the support function, and KeyNet, a vector-valued network that directly regresses the optimal key. SupportNet can serve as a cluster router, steering queries toward relevant database partitions, while KeyNet can be used as a drop-in r
    
[^64]: 从廉价信号中获取丰富洞察：基于张量分解的高效评估方法

    Rich Insights from Cheap Signals: Efficient Evaluations via Tensor Factorization

    [https://arxiv.org/abs/2603.02029](https://arxiv.org/abs/2603.02029)

    该论文提出一种基于张量分解的统计模型，先用廉价自动评分数据预训练提示与生成模型的潜在表示，再通过少量人工标注进行校准对齐，从而实现样本高效、对自动评分器质量鲁棒的细粒度模型评估。

    

    超越那种将生成模型在不同异构提示上的表现进行笼统汇总的评估方式，转向提示级别或在相对同质子集内的细粒度评估，对于诊断生成模型的优势与不足是必要的。然而，这种细粒度评估面临数据瓶颈：在此规模下，人工黄金标准标注成本过高，而自动评分结果往往与人类判断不一致。为解决这一挑战，我们提出了一种基于张量分解的新型统计模型，将廉价的自动评分器数据与有限的人工黄金标准标签相结合。具体而言，我们的方法利用自动评分器的分数对提示和生成模型的潜在表示进行预训练，然后使用一个小型校准集将这些预训练表示与人类偏好对齐。这种样本高效的方法对自动评分器的质量具有鲁棒性，并能在预（训练等任务中）达到或超越强基线。

    arXiv:2603.02029v3 Announce Type: replace  Abstract: Moving beyond evaluations that collapse performance across heterogeneous prompts toward fine-grained evaluation at the prompt level, or within relatively homogeneous subsets, is necessary to diagnose generative models' strengths and weaknesses. Such fine-grained evaluations, however, suffer from a data bottleneck: human gold-standard labels are too costly at this scale, while automated ratings are often misaligned with human judgment. To resolve this challenge, we propose a novel statistical model based on tensor factorization that merges cheap autorater data with a limited set of human gold-standard labels. Specifically, our approach uses autorater scores to pretrain latent representations of prompts and generative models, and then aligns those pretrained representations to human preferences using a small calibration set. This sample-efficient methodology is robust to autorater quality, matches or improves on strong baselines in pre
    
[^65]: 两阶段设计问题的高效目标最大似然估计量

    Efficient Targeted Maximum Likelihood Estimators for Two-Phase Design Problems

    [https://arxiv.org/abs/2602.24131](https://arxiv.org/abs/2602.24131)

    该论文在随机粗化假设下，基于两阶段设计数据的半参数理论，回顾了广义耙式估计与IPCW-TMLE等现有方法，并提出了一类新的基于TMLE框架的估计量以提升估计效率。

    

    在典型的两阶段设计中，第一阶段从目标总体中抽取一个随机样本，此时仅收集部分变量的数据。在第二阶段，从第一阶段队列中选取一个子样本，并对其测量额外的变量。这种设置使第二阶段的数据呈现粗化数据结构。我们假设粗化是随机的，即第二阶段的抽样机制仅依赖于被完整观测的变量。在两阶段数据与粗化数据已有的半参数理论框架内，我们考虑对全数据目标参数的估计。我们回顾了现有的估计量，包括广义耙式估计量，以及删失逆概率加权目标最大似然估计（IPCW-TMLE）及其针对第二阶段抽样机制进行建模以提升效率的扩展方法。我们进一步引入了在TMLE框架下构建的一类新估计量……

    arXiv:2602.24131v2 Announce Type: replace-cross  Abstract: In a typical two-phase design, a random sample is drawn from the target population in phase 1, during which only a subset of variables is collected. In phase 2, a subsample of the phase-1 cohort is selected, and additional variables are measured. This setting induces a coarsened data structure on the data from the second phase. We assume coarsening at random, that is, the phase-2 sampling mechanism depends only on variables fully observed. Within the established semiparametric theory for two-phase and coarsened data, we consider estimation of full-data parameters of interest. We review existing estimators, including the generalized raking estimator and the inverse probability of censoring weighted targeted maximum likelihood estimation (IPCW-TMLE) along with its extensions that also target the phase-2 sampling mechanism to improve efficiency. We further introduce a new class of estimators constructed within the TMLE framework t
    
[^66]: 无限制合成数据发布下的隐私放大依然持续存在

    Privacy Amplification Persists under Unlimited Synthetic Data Release

    [https://arxiv.org/abs/2602.04895](https://arxiv.org/abs/2602.04895)

    本文证明对于线性生成器，即使发布无限数量的合成记录，隐私放大效应依然存在，从而突破了以往放大保证仅在模型维度远超发布记录数的渐近情形下才成立的限制。

    

    我们研究通过合成数据发布实现的隐私放大，这是一种当仅发布合成数据而非私有生成模型本身时，差分隐私保证得到改善的现象。Pierquin等人（2025年）的近期工作首次为线性生成器建立了形式化的放大保证，但这些保证仅适用于模型维度远超所发布合成记录数量的渐近情形，限制了其实际意义。在本工作中，我们证明这一限制并非根本性的，并得出了一个令人惊讶的结论：对于线性生成器，即使发布数量无上限的合成记录，隐私放大依然可以持续存在。为证明这一结果，我们开发了新的分析工具来刻画合成数据发布所导致的隐私损失。特别地，我们利用充分统计量归约来刻画隐私泄露，并引入了一种新颖的判据。

    arXiv:2602.04895v2 Announce Type: replace-cross  Abstract: We study privacy amplification by synthetic data release, a phenomenon in which differential privacy guarantees improve when releasing only synthetic data rather than the private generative model itself. Recent work by Pierquin et al. (2025) established the first formal amplification guarantees for a linear generator, but they apply only in asymptotic regimes where the model dimension far exceeds the number of released synthetic records, limiting practical relevance. In this work, we show that this restriction is not fundamental and establish that, surprisingly, for linear generators, privacy amplification can persist even when releasing an unbounded number of synthetic records. To prove this result, we develop new analytical tools for characterizing the privacy loss induced by synthetic data release. In particular, we leverage a sufficient-statistics reduction to characterize privacy leakage, and introduce a novel criterion th
    
[^67]: 用于空气质量指数概率空间预测的深度分类器克里金方法

    Deep classifier kriging for probabilistic spatial prediction of air quality index

    [https://arxiv.org/abs/2512.23474](https://arxiv.org/abs/2512.23474)

    提出深度分类器克里金（DCK）这一无分布假设的深度学习框架，结合非参数数据融合机制，实现对非高斯AQI场的高精度概率空间预测。

    

    基于多种空气污染物浓度计算得到的空气质量指数（AQI）的精确空间插值对于监管决策至关重要。AQI场本质上是非高斯的，且常常表现出经典统计建模框架无法充分捕捉的复杂非线性空间结构。此外，从气象站（“金标准”）获取的AQI测量数据较为稀疏，这使得数据密集型的神经网络模型难以有效优化。为解决这些问题，我们首先提出了一种非参数数据融合机制，能够对非同址的双变量过程进行建模，并整合异构的空气污染数据源。其次，我们提出了深度分类器克里金（DCK），这是一个灵活的、无分布假设的深度学习框架，用于估计单变量和双变量空间预测的完整预测分布函数。

    arXiv:2512.23474v2 Announce Type: replace-cross  Abstract: Accurate spatial interpolation of the air quality index (AQI), computed from concentrations of multiple air pollutants, is essential for regulatory decision-making. AQI fields are inherently non-Gaussian and often exhibit complex nonlinear spatial structures that are not adequately captured by classical statistical modeling frameworks. Additionally, AQI measurements obtained from weather stations (`gold standard') are sparsely available, making it difficult for data-intensive neural network-based models to optimize effectively. To address these issues, we first propose a nonparametric data fusion mechanism that enables the modeling of non-collocated bivariate processes and the integration of heterogeneous air pollution data sources. Second, we introduce deep classifier kriging (DCK), a flexible, distribution-free deep learning framework for estimating full predictive distribution functions for univariate and bivariate spatial p
    
[^68]: 鲁棒约束马尔可夫决策过程的可证明高效样本复杂度

    Provably Efficient Sample Complexity for Robust CMDP

    [https://arxiv.org/abs/2511.07486](https://arxiv.org/abs/2511.07486)

    本文针对鲁棒约束马尔可夫决策过程（RCMDP），通过引入将剩余效用预算纳入状态的增广状态空间并据此提出鲁棒约束价值迭代方法，首次建立了可证明高效的样本复杂度保证。

    

    我们研究在真实环境与模拟器或名义模型存在差异的情况下，学习既满足安全约束又最大化累积奖励的策略问题。我们聚焦于鲁棒约束马尔可夫决策过程（RCMDP），其中智能体必须在不确定性集合内最坏情况动态下最大化奖励，同时确保累积效用超过给定阈值。尽管近期工作已通过策略优化为RCMDP建立了有限时间迭代复杂度保证，但其样本复杂度保证在很大程度上仍未被探索。在本文中，我们首先证明，与无约束的鲁棒MDP不同，即使在矩形不确定性集合下，马尔可夫策略也可能不是最优的。为解决这一问题，我们引入了一个增广状态空间，将剩余效用预算纳入状态表示中。基于这一公式化，我们提出了一种新颖的鲁棒约束价值迭代方法……

    arXiv:2511.07486v2 Announce Type: replace  Abstract: We study the problem of learning policies that maximize cumulative reward while satisfying safety constraints, even when the real environment differs from a simulator or nominal model. We focus on robust constrained Markov decision processes (RCMDPs), where the agent must maximize reward while ensuring cumulative utility exceeds a threshold under the worst-case dynamics within an uncertainty set. While recent works have established finite-time iteration complexity guarantees for RCMDPs using policy optimization, their sample complexity guarantees remain largely unexplored. In this paper, we first show that Markovian policies may fail to be optimal even under rectangular uncertainty sets unlike the {\em unconstrained} robust MDP. To address this, we introduce an augmented state space that incorporates the remaining utility budget into the state representation. Building on this formulation, we propose a novel Robust constrained Value i
    
[^69]: 开集与不平衡分类的保形推断

    Conformal Inference for Open-Set and Imbalanced Classification

    [https://arxiv.org/abs/2510.13037](https://arxiv.org/abs/2510.13037)

    该论文针对开集与高度不平衡分类提出了新的保形预测方法，通过引入检验新标签的保形 p 值以及优先稀有类的选择性样本划分方案，在仅假设可交换性的条件下保证边际覆盖率，并显著提升预测集的有效性。

    

    本文研究了高度不平衡且开集情形下的保形预测问题，其中数据满足可交换性，但可能类别众多且并非所有类别都被观测到。我们证明现有保形方法隐含地假设所有标签均已被观测，因此当测试阶段出现新标签时可能无法保证覆盖率；此外，这些方法对不平衡数据的利用效率低下，有时会产生信息量不足的预测集。为解决第一个局限，我们引入了用于检验测试点是否带有新标签的保形 p 值，研究了其最优性，并将其与 Good 和 Turing 的经典工作相联系。在此基础上，我们提出了一种仅在可交换性假设下即可保证边际覆盖率的保形预测方法，并给出渐近有效的调整以降低保守性。为解决第二个局限，我们提出了一种选择性样本划分方案，优先纳入稀有类别的样本……

    arXiv:2510.13037v2 Announce Type: replace-cross  Abstract: This paper studies conformal prediction for highly imbalanced and open-set classification, where the data are exchangeable but there are many possible classes and not all may be observed. We show that existing conformal methods implicitly assume that all labels are observed, so they may undercover when new labels arise at test time; moreover, they make inefficient use of imbalanced data, sometimes producing uninformative prediction sets. To address the first limitation, we introduce conformal $p$-values for testing whether a test point has a new label, study their optimality, and connect them to classical work by Good and Turing. Building on these, we develop a conformal prediction method that guarantees marginal coverage under exchangeability alone, together with an asymptotically valid adjustment that reduces conservativeness. To address the second limitation, we propose a selective sample splitting scheme that prioritizes ra
    
[^70]: GyroSwin：用于回旋动理学等离子体湍流模拟的5D代理模型

    GyroSwin: 5D Surrogates for Gyrokinetic Plasma Turbulence Simulations

    [https://arxiv.org/abs/2510.07314](https://arxiv.org/abs/2510.07314)

    本文提出GyroSwin，首个可扩展的5D神经代理模型，通过将层次化视觉Transformer扩展至5维来建模非线性回旋动理学等离子体湍流模拟，捕捉降阶模型忽略的物理现象，并准确估计湍流热输运。

    

    核聚变在追求可靠且可持续的能源生产中起着关键作用。实现可行聚变发电的一大障碍是理解等离子体湍流，它会显著削弱等离子体约束，并对下一代反应堆设计至关重要。等离子体湍流由非线性回旋动理学方程控制，该方程随时间演化一个5维分布函数。由于其计算成本极高，实践中通常采用降阶模型来近似湍流能量输运。然而，这些模型忽略了完整5维动力学所特有的非线性效应。为解决这一问题，我们提出了GyroSwin，这是首个可扩展的5D神经代理模型，能够对5D非线性回旋动理学模拟进行建模，从而捕捉被降阶模型所忽略的物理现象，同时提供准确的湍流热输运估计。GyroSwin（i）将层次化视觉Transformer扩展到5D，（ii）引入了跨……

    arXiv:2510.07314v4 Announce Type: replace-cross  Abstract: Nuclear fusion plays a pivotal role in the quest for reliable and sustainable energy production. A major roadblock to viable fusion power is understanding plasma turbulence, which significantly impairs plasma confinement, and is vital for next-generation reactor design. Plasma turbulence is governed by the nonlinear gyrokinetic equation, which evolves a 5D distribution function over time. Due to its high computational cost, reduced-order models are often employed in practice to approximate turbulent transport of energy. However, they omit nonlinear effects unique to the full 5D dynamics. To tackle this, we introduce GyroSwin, the first scalable 5D neural surrogate that can model 5D nonlinear gyrokinetic simulations, thereby capturing the physical phenomena neglected by reduced models, while providing accurate estimates of turbulent heat transport. GyroSwin (i) extends hierarchical Vision Transformers to 5D, (ii) introduces cros
    
[^71]: 预测导向的后验分布

    Predictively Oriented Posteriors

    [https://arxiv.org/abs/2510.01915](https://arxiv.org/abs/2510.01915)

    本文提出了一种新的统计原则——预测导向后验分布，它以预测能力为核心来表达不确定性，能够收敛到预测最优的模型平均，在预测意义上优于经典和广义贝叶斯方法，并能根据模型误设程度自适应调整，在不发生误设时向真实模型集中，在存在误设时稳定为体现不可约减不确定性的非退化分布。

    

    我们倡导一种新的统计原则，它结合了参数推断和密度估计各自最理想的特性。由此我们提出了预测导向后验分布，它将不确定性表达为预测能力的结果。我们证明了这些后验分布会收敛到预测最优的模型平均，并在预测意义上优于经典贝叶斯和广义贝叶斯的后验预测分布。此外，PrO后验分布能够自适应于模型误设的程度：当模型能够恢复数据生成分布时，它们会像经典和广义贝叶斯策略一样向真实模型集中；而当存在非平凡形式的模型误设时，它们不会向单一模型集中。相反，它们会稳定于一个非退化的预测最优后验分布，该分布代表了由于模型误设而产生的一种不可约减的不确定性。

    arXiv:2510.01915v4 Announce Type: replace-cross  Abstract: We advocate for a new statistical principle that combines the most desirable aspects of both parameter inference and density estimation. This leads us to the predictively oriented (PrO) posterior, which expresses uncertainty as a consequence of predictive ability. We show that these posteriors converge to the predictively optimal model average and predictively dominate both classical and generalised Bayes posterior predictive distributions. Further, PrO posteriors adapt to the level of model misspecification: while they concentrate around the true model in the same way as classical and generalised Bayesian strategies if the model can recover the data-generating distribution, they do not concentrate around a single model in the presence of non-trivial forms of model misspecification. Instead, they stabilise towards a non-degenerate predictively optimal posterior distribution that represents a form of irreducible uncertainty due 
    
[^72]: 备选图神经网络：协同广义极值（GEV）模型与深度学习进行出行方式选择建模

    Alternative Graph Neural Networks: Synergizing GEV Models and Deep Learning for Travel Mode Choice Modeling

    [https://arxiv.org/abs/2509.07123](https://arxiv.org/abs/2509.07123)

    该论文提出备选图神经网络（Alt-GNNs），通过“备选图”结构在神经网络架构中显式编码选择备选方案之间的依赖关系，将GEV模型（多项Logit、嵌套Logit等）与深度学习统一融合，用于出行方式选择建模。

    

    广义极值（GEV）模型能够捕捉离散选择建模中选择备选方案之间的依赖关系，但要求这种依赖关系必须预先定义、对称，并在所有个体之间统一共享。近年来将离散选择模型与深度神经网络相结合的研究提升了预测性能，但仍无法在神经架构内显式表示备选方案之间的依赖关系。为弥补这些不足，我们引入了“备选图”（alternative graph）——一种以节点表示选择备选方案、以边编码其依赖关系的图——并提出了备选图神经网络（Alt-GNNs），这是一族基于图神经网络（GNN）的离散选择模型，可在统一框架内嵌入备选方案间的依赖关系。从理论上讲，Alt-GNNs 将多项Logit、嵌套Logit 和 ASU-DNN 作为特例纳入其中，并支持创新的模型设计，包括 Nested Alt-GNN、Complete Alt-GNN 和 Attention Alt-GNN。Alt-GNNs 是 c（原文摘要在此处截断）

    arXiv:2509.07123v3 Announce Type: replace-cross  Abstract: Generalized extreme value models capture dependence among choice alternatives in discrete choice modeling, but require this dependence to be predefined, symmetric, and shared uniformly across individuals. Recent efforts to synergize discrete choice models with deep neural networks have improved predictive performance but still cannot explicitly represent alternative dependence within neural architectures. To address these gaps, we introduce the alternative graph -- a graph in which nodes represent choice alternatives and edges encode their dependence -- and propose Alternative Graph Neural Networks (Alt-GNNs), a family of GNN-based discrete choice models that embed alternative dependence within a unified framework. Theoretically, Alt-GNNs incorporate multinomial logit, nested logit, and ASU-DNN as special cases and enable innovative model designs, including Nested Alt-GNN, Complete Alt-GNN, and Attention Alt-GNN. Alt-GNNs are c
    
[^73]: 通过对合MCMC核实现渐近精确的变分流

    Asymptotically exact variational flows via involutive MCMC kernels

    [https://arxiv.org/abs/2506.02162](https://arxiv.org/abs/2506.02162)

    本文提出了一种从对合MCMC核构建免调参、渐近精确变分流的通用方法，其核心是把对合MCMC核表示为可逆保测度的迭代随机函数系统，由此得到三个具有可证明全变差收敛性的新变分族，且所需理论假设显著弱于MixFlows等现有方法。

    

    大多数表达能力强的变分族——例如标准化流——缺乏实用的收敛保证，因为其理论保证通常仅在难以求解的全局最优解处成立。在本工作中，我们提出了一种通用方法，可以从对合MCMC核出发，在任意状态空间上构建免调参、渐近精确的变分流。该方法的核心组成部分是一种新颖的表示方式：将一般的对合MCMC核表示为可逆的、保测度的迭代随机函数系统，这些系统充当了我们变分流的流映射。由此得到了三个具有可证明的全变差收敛性的新变分族。我们的框架解决了具有类似保证的现有变分族（如MixFlows）的关键实践局限，同时所需的理论假设要弱得多。最后，我们在包括多项任务（原文此处截断）中展示了我们的流的竞争性表现。

    arXiv:2506.02162v4 Announce Type: replace-cross  Abstract: Most expressive variational families -- such as normalizing flows -- lack practical convergence guarantees, as their theoretical assurances typically hold only at the intractable global optimum. In this work, we present a general recipe for constructing tuning-free, asymptotically exact variational flows on arbitrary state spaces from involutive MCMC kernels. The core methodological component is a novel representation of general involutive MCMC kernels as invertible, measurepreserving iterated random function systems, which act as the flow maps of our variational flows. This leads to three new variational families with provable total variation convergence. Our framework resolves key practical limitations of existing variational families with similar guarantees (e.g., MixFlows), while requiring substantially weaker theoretical assumptions. Finally, we demonstrate the competitive performance of our flows across tasks including po
    
[^74]: 基于随机化分类器的策略性分类

    Strategic Classification with Randomised Classifiers

    [https://arxiv.org/abs/2502.01313](https://arxiv.org/abs/2502.01313)

    该论文提出让学习者承诺并公开一个分类器上的分布、在每次预测时随机采样分类器，证明了最优随机化分类器不劣于最优确定性分类器，给出了其严格更优的充分条件，并将改进归因于混合分类器阻止策略性博弈的三种机制。

    

    策略性分类通常假设学习者部署单个确定性分类器，从而给智能体一个固定的目标分类器进行博弈。我们转而考虑这样一种设定：学习者承诺一个分类器上的分布，并在每次进行预测时从中采样一个分类器。该分布是公开披露的，因此智能体知道混合分布，但不知道最终会对其应用哪个分类器。我们证明最优随机化分类器永远不会比最优确定性分类器差，并针对任意假设类和特征空间给出了随机化方法严格更优的充分条件。我们将这种改进分解为混合分类器阻止博弈行为的三种机制。我们在三个表格数据集上的实证结果表明，由两个决策树组成的均匀混合模型在中等操纵代价下优于策略最优的确定性分类器。

    arXiv:2502.01313v3 Announce Type: replace  Abstract: Strategic classification typically assumes a Learner deploys a single deterministic classifier, giving Agents a fixed target classifier to game. We instead consider the setting where a Learner commits to a distribution over classifiers, and samples a classifier each time a pre- diction is made. This distribution is disclosed, so the Agents know the mixture but not which classifier will ultimately be applied to them. We show that the optimal randomised classifier can never be worse than the optimal deterministic one, and give sufficient conditions for arbi- trary hypothesis classes and feature spaces under which the randomised approach is strictly better. We decompose this improvement into three mechanisms by which mixing classifiers deters gaming. Our empirical results on three tabular datasets show that two-component uniform mixtures of decision trees outperform the strategically optimal deterministic classi- fier for intermediate c
    
[^75]: 面向不均衡随机对照试验（RCT）数据的增益建模与异质处理效应估计的类别翻转方法

    Class flipping for uplift modeling and Heterogeneous Treatment Effect estimation on imbalanced RCT data

    [https://arxiv.org/abs/2412.10009](https://arxiv.org/abs/2412.10009)

    该论文提出了一种通过翻转部分记录类别值来应对不均衡RCT数据的新方法，用于增益建模和异质处理效应估计，该方法既不会扭曲预测效应，也无需额外校准。

    

    增益建模和异质处理效应（HTE）估计旨在预测某一行动（如医疗治疗或营销活动）对特定个体的因果效应。本文聚焦于来自随机对照实验的数据，这类数据保证了结果因果解释的有效性。类别不平衡是增益建模/HTE中的一个重要问题，因为它普遍存在于该方法应用的许多领域，例如在线广告。遗憾的是，经典的欠采样或过采样方法难以在此情境下应用，因为它们会扭曲预测的效应。过去曾有人提出校准方法，但它们无法保证预测的正确性。在这项工作中，我们提出了一种替代欠采样的方法，其核心是基于翻转所选记录的类别值。我们证明了所提出的方法不会扭曲预测效应，并且不需要校准。

    arXiv:2412.10009v2 Announce Type: replace  Abstract: Uplift modeling and Heterogeneous Treatment Effect (HTE) estimation aim to predict the causal effect of an action, such as a medical treatment or a marketing campaign on a specific individual. In this paper, we focus on data from Randomized Controlled Experiments which guarantee a causal interpretation of the outcomes. Class imbalance is an important problem in uplift modeling/HTE because it occurs in many domains where it is applied, such as online advertising. Unfortunately classical undersampling or oversampling based approaches are difficult to apply in this context because they distort the predicted effect. Calibration methods have been proposed in the past, however, they do not guarantee correct predictions. In this work, we propose an approach alternative to undersampling, based on flipping the class value of selected records. We show that the proposed approach does not distort the predicted effect and does not require calibra
    
[^76]: 失败风险的代价：带凸正则化的截断势垒策略梯度

    The Price of Failure Risk: Clipped Barrier Policy Gradients with Convex Regularization

    [https://arxiv.org/abs/2411.19193](https://arxiv.org/abs/2411.19193)

    提出截断势垒策略梯度框架，将截断水平 m 解释为失败风险的“价格”，证明训练价值可精确分解为失败前效用、余量成本与价格×风险三部分，并在凸正则化下实现了总体训练流的指数收敛。

    

    许多操作运行在必须极少耗尽的预算之上，例如磨损余量。一个包装器将剩余预算保留在状态中，减去一个随预算缩减而增长的势垒，并将组合奖励从下方截断于 -m，随后标准的策略梯度学习器无需改动即可正常训练。截断水平 m 是失败风险的“价格”，因为训练得到的价值恰好分解为失败前的效用、余量的成本以及价格乘以风险之和，因此在其优化误差范围内，策略训练返回的策略是在所有风险不更高的策略中，扣除该成本后获得最多此类效用的策略。当被计入的成本保持有界时，其风险超过对比策略的幅度至多为 1/m 的量级，且可由价值函数或验证数据加以认证。主要理论结果是：在任何沿网络单元运动为凸且对价格足够强的参数正则化下，总体训练流具有指数收敛性。

    arXiv:2411.19193v3 Announce Type: replace-cross  Abstract: Many operations run on a budget that must rarely run out, such as a wear allowance. A wrapper keeps the remaining budget in the state, subtracts a barrier that grows as the budget shrinks and clips the combined reward from below at -m, and a standard policy-gradient learner trains unchanged. The clip level m is a price of failure risk, since the trained value splits exactly into utility before failure, the cost of a margin and the price times the risk, so whatever policy training returns earns the most such utility net of that cost among policies with no greater risk, up to its optimization error. Its risk exceeds a comparison policy's by at most order 1/m when charged costs stay bounded, and value or validation data certify it. The main theoretical result is exponential convergence of the population training flow under any parameter regularizer convex along the motions of the network's units and strong enough against the price
    
[^77]: 非线性单变量模型的条件回归

    Conditional regression for the Nonlinear Single-Variable Model

    [https://arxiv.org/abs/2411.09686](https://arxiv.org/abs/2411.09686)

    本文提出了一种针对非线性单变量组合模型的条件回归估计方法，通过响应切片和局部主成分分析克服了高维预测变量下的维度灾难。

    

    arXiv:2411.09686v4 公告类型：替换 摘要：在不遭受统计和计算维度灾难的情况下对定义在 $\mathbb{R}^d$ 上的函数 $F$ 进行回归，需要可利用的结构。组合模型 $F=f\circ g$ 中，$g$ 具有低维值域，这包括经典的单指数和多指数模型以及某些神经网络；虽然线性 $g$ 的情形已被充分理解，但对于非线性 $g$ 的认知则显著不足。我们研究模型 $F(X)=f(\Pi_\gamma X)$，其中 $\Pi_\gamma$ 是与未知正则曲线 $\gamma$ 相关联的最近点坐标，而 $f$ 是未知的一维链接函数。预测变量 $X$ 不必是内在低维的，其变异性可以在曲线的管状邻域内具有全维度变化。我们构建了一种基于响应切片、局部主成分分析、数据自适应切片分配和一维局部多项式回归的非参数估计器。在粗（coarse）条件下...

    arXiv:2411.09686v4 Announce Type: replace  Abstract: Regressing a function $F$ on $\mathbb{R}^d$ without incurring the statistical and computational curse of dimensionality requires exploitable structure. Compositional models $F=f\circ g$ in which $g$ has a low-dimensional range include classical single- and multi-index models as well as certain neural networks; while the case of linear $g$ is well understood, substantially less is known for nonlinear $g$. We study the model $F(X)=f(\Pi_\gamma X)$, where $\Pi_\gamma$ is the closest-point coordinate associated with an unknown regular curve $\gamma$, and $f$ is an unknown one-dimensional link function. The predictor $X$ need not be intrinsically low-dimensional and may have full-dimensional variation throughout a tubular neighborhood of the curve. We construct a nonparametric estimator based on response slicing, local principal component analysis, data-adaptive slice assignment, and one-dimensional local polynomial regression. Under coar
    
[^78]: 深度神经网络随机梯度下降的重尾理论研究

    On the Heavy-Tailed Theory of Stochastic Gradient Descent for Deep Neural Networks

    [https://arxiv.org/abs/1912.00018](https://arxiv.org/abs/1912.00018)

    本文挑战了SGD梯度噪声服从高斯分布的传统假设，基于广义中心极限定理指出梯度噪声实际收敛于重尾的α稳定分布，并据此提出用Lévy运动驱动的SDE来分析深度神经网络中的SGD这一新理论框架。

    

    在随机梯度下降（SGD）算法中，梯度噪声（GN）在大数据情形下通常被认为服从高斯分布，其依据是假设经典中心极限定理（CLT）会生效。这一假设往往只是为了数学上的便利，因为它使得SGD可以被建模为由布朗运动驱动的随机微分方程（SDE）来进行分析。我们认为高斯性假设在深度学习场景中可能并不成立，从而使基于布朗运动的分析方法不再适用。受非高斯自然现象的启发，我们在更一般的背景下考察梯度噪声，并引入广义中心极限定理，该定理表明梯度噪声收敛于一个重尾的α稳定随机向量，其中尾部指数α决定了分布的重尾程度。据此，我们提出将SGD分析为由Lévy运动驱动的随机微分方程的离散化……

    arXiv:1912.00018v2 Announce Type: replace-cross  Abstract: The gradient noise (GN) in the stochastic gradient descent (SGD) algorithm is often considered to be Gaussian in the large data regime by assuming that the \emph{classical} central limit theorem (CLT) kicks in. This assumption is often made for mathematical convenience, since it enables SGD to be analyzed as a stochastic differential equation (SDE) driven by a Brownian motion. We argue that the Gaussianity assumption might fail to hold in deep learning settings and hence render the Brownian motion-based analyses inappropriate. Inspired by non-Gaussian natural phenomena, we consider the GN in a more general context and invoke the \emph{generalized} CLT, which suggests that the GN converges to a \emph{heavy-tailed} $\alpha$-stable random vector, where \emph{tail-index} $\alpha$ determines the heavy-tailedness of the distribution. Accordingly, we propose to analyze SGD as a discretization of an SDE driven by a L\'{e}vy motion. Suc
    
[^79]: 强健的Fitted-Q评估和迭代在顺序外源未观察到的混淆因素下

    Robust Fitted-Q-Evaluation and Iteration under Sequentially Exogenous Unobserved Confounders. (arXiv:2302.00662v2 [stat.ML] UPDATED)

    [http://arxiv.org/abs/2302.00662](http://arxiv.org/abs/2302.00662)

    提出了一种在顺序外源未观察到的混淆因素下的强健策略评估和优化方法，使用正交化的强健Fitted-Q迭代，并添加了分位数估计的偏差校正。

    

    在医学、经济和电子商务等领域，离线强化学习非常重要，因为在线实验可能成本高昂、危险或不道德，并且真实模型未知。然而，大多数方法假设行为策略的所有协变量都是已观察到的。尽管这个假设"顺序可忽略性"在观察数据中不太可能成立，但大部分考虑进入治疗因素的数据可能是观察到的，这激励了敏感性分析。我们研究了在敏感性模型下顺序外源未观察到的混淆因素下的强健策略评估和策略优化。我们提出并分析了正交化的强健Fitted-Q迭代，该方法使用强健贝尔曼算子的封闭形式解来导出强健Q函数的损失最小化问题，并对分位数估计加入偏差校正。我们的算法兼具Fitted-Q迭代的计算简便性和统计优势。

    Offline reinforcement learning is important in domains such as medicine, economics, and e-commerce where online experimentation is costly, dangerous or unethical, and where the true model is unknown. However, most methods assume all covariates used in the behavior policy's action decisions are observed. Though this assumption, sequential ignorability/unconfoundedness, likely does not hold in observational data, most of the data that accounts for selection into treatment may be observed, motivating sensitivity analysis. We study robust policy evaluation and policy optimization in the presence of sequentially-exogenous unobserved confounders under a sensitivity model. We propose and analyze orthogonalized robust fitted-Q-iteration that uses closed-form solutions of the robust Bellman operator to derive a loss minimization problem for the robust Q function, and adds a bias-correction to quantile estimation. Our algorithm enjoys the computational ease of fitted-Q-iteration and statistical 
    

