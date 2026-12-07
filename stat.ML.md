# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Transporting Causal Effects across Domains under Markov Equivalence](https://arxiv.org/abs/2612.07880) | 该论文在共享因果图仅已知为MPDAG的情形下，研究了如何从多个机制存在差异的源域计算目标域的条件因果效应，提出了通过源域两两比较以更少次数恢复MPDAG的算法，并给出了无需枚举所有候选图即可检验效应可迁移性的充要条件。 |
| [^2] | [A Scenario-Based Comparative Analysis of Forecasting Methods for Multivariate Time Series](https://arxiv.org/abs/2612.07826) | 本研究构建了统一的评估框架，通过五种受控模拟情景与意大利宏观经济指标的实证应用，系统比较了VAR、集成树方法、支持向量回归和LSTM等多变量时间序列预测方法，揭示了不同模型在不同数据环境下稳定一致的优劣层级。 |
| [^3] | [Pypomp: Inference for partially observed Markov process models in Python with JAX](https://arxiv.org/abs/2612.07757) | Pypomp是一个基于JAX的Python库，用于非线性非高斯部分可观测马尔可夫过程模型的统计推断，其单GPU性能相当于16,000个CPU核心，并提供具有可调偏差-方差权衡的可微分粒子滤波器。 |
| [^4] | [Capacity of dreaming Hopfield dynamics -- an RDT view](https://arxiv.org/abs/2612.07754) | 本文提出一个通用的随机对偶理论（RDT）分析框架，利用其第一提升层次严格证明了由单参数控制的梦境化Hopfield动力学可在保持Hebbian联想结构与鲁棒性的同时，将记忆检索容量提升至α=1的理论极限。 |
| [^5] | [Logarithmic Interventions Suffice for Nonlinear Causal Representation Learning](https://arxiv.org/abs/2612.07642) | 该论文证明同单元的事实-干预配对结合最小汉明编码准则与条件叶状剥层方法，能够在隐藏多节点干预和替换律跨环境变化的条件下实现非线性因果表征的完全可识别恢复。 |
| [^6] | [Minimal Sharpness of Linear Networks](https://arxiv.org/abs/2612.07630) | 本文证明了任意深度下线性网络全局极小值的最小锐度恰等于 Mulayoff 与 Michaeli (2020) 猜想的下界，并证明 $2/S_{\min}$ 正是梯度下降能从正测度初始点集合收敛到全局极小值的最大步长。 |
| [^7] | [Robust LSTM Forecasting through Iterative Outlier Cleaning](https://arxiv.org/abs/2612.07475) | 该论文提出robLSTM，通过结合基于中位数的标准化、Huber损失以及利用Hampel函数进行的迭代离群点清洗，显著提升了存在离群点污染时时间序列预测的准确性，同时在干净数据上保持与标准LSTM相当的性能。 |
| [^8] | [Learning Individualized Dose Rules from Delayed Outcomes with Auxiliary Guidance](https://arxiv.org/abs/2612.07443) | 该论文提出一个以窗口奖励、辅助奖励或评论者引导加权的统一局部化连续剂量损失框架，用于从延迟主要结局中学习个体化剂量规则，并给出立方根级遗憾界和保持贪婪策略的整形理论。 |
| [^9] | [Projection Methods for Transport-Based Quantiles in Hilbert Spaces](https://arxiv.org/abs/2612.07374) | 该论文提出了一种在希尔伯特空间中计算函数型观测数据传输分位数的投影方法，通过将数据与参考测度投影到有限维子空间并求解最优分配问题，建立了均方收敛性与误差界理论，并给出了选择投影维度的验证准则。 |
| [^10] | [Kalman Posterior Sampling with Diffusion Priors and Simulation-Based Likelihoods](https://arxiv.org/abs/2612.07328) | 本文提出卡尔曼后验采样（KPS），通过矩信息将扩散先验与基于模拟器的似然统计线性化融合到统一的卡尔曼更新中，仅需模拟（或梯度）即可在科学逆问题上以少至 16 个粒子实现高精度、良好校准且能捕获多模态的后验采样，即使面对黑盒模拟器也有效。 |
| [^11] | [Posterior Connections: A Geometric Framework for Maximum Marginal Likelihood Estimation](https://arxiv.org/abs/2612.07249) | 该论文提出“后验联络”这一几何框架，利用矩阵值场刻画参数变化时潜在状态的移动规律，从而避免粒子滞后于演变的潜在后验并消除参数更新偏差，实现最大边际似然估计中参数学习与后验推断的统一优化。 |
| [^12] | [Quantum Kernel Methods for Functional Data](https://arxiv.org/abs/2612.07237) | 该论文提出了面向函数型数据的量子核回归框架，通过在紧致指标域上逐点应用量子编码并构造积分核，建立了预测风险的概率上界与极小极大下界的理论保证，并为显式块编码族构造了满足假设的非高斯函数型输入分布。 |
| [^13] | [Validating Identifying Functionals Across Causal Diagrams](https://arxiv.org/abs/2612.07232) | 提出了一种基于“推导有向无环图”的验证框架，可判定从某一因果图推导出的识别泛函在其他因果图下是否依然有效。 |
| [^14] | [Automatic uncertainty evaluation for determining the number of components in nested models and the shrinkage regularization parameters](https://arxiv.org/abs/2612.07203) | 该论文提出了两种不依赖似然函数、基于误差曲线几何性质构建区间的方法，用于自动评估模型选择中有效分量数目或正则化收缩参数取值的不确定性。 |
| [^15] | [Memorization Justifies Spatial Cross-Validation: A Minimax Theory of Fold Geometry Under Dependence](https://arxiv.org/abs/2612.07170) | 该论文通过极小极大理论首次证明，空间交叉验证是否应采用分块折取决于学习器的记忆能力——无记忆的学习器用随机折估计风险更准确，而插值型学习器必须使用分块折，因为随机折会带来不随样本量消失的常数级乐观偏差。 |
| [^16] | [Barycentric DeepONet for Regression with Functional Predictors and Metric-Space-Valued Functional Responses](https://arxiv.org/abs/2612.07111) | 提出重心DeepONet（BDON），通过在共享响应轨迹字典上计算加权Fréchet均值，实现从函数型预测变量到度量空间取值函数型响应的回归，并保证预测值天然满足响应空间的几何结构约束。 |
| [^17] | [Optimality Diagnostics for Corrected Diffusion and Flow Models](https://arxiv.org/abs/2612.07068) | 该论文提出了一套基于轨迹的最优性诊断框架，可在高维情形下检验经过引导或投影修正后的扩散模型与流模型是否对其诱导的端点分布达到最优，而无需重构未知的最优桥或最优流。 |
| [^18] | [Assessing conditional average treatment effect estimates via matching](https://arxiv.org/abs/2612.07036) | 该论文提出了首个仅基于单一数据集、适用于任意条件平均处理效应（CATE）估计的拟合优度检验方法，通过匹配处理组与对照组观测并检验匹配结果对比与模型预测之间的差异来评估CATE估计的准确性。 |
| [^19] | [Lie Generation and Optimal-Depth Representation for Unnormalized Linear Attention](https://arxiv.org/abs/2612.06913) | 该论文证明非归一化线性注意力头生成的形式李代数可覆盖所有正次数 Gram 多项式系数（即使生成元矩阵限制为秩一），并给出将径向李分解显式转换为精确多头残差网络的构造，同时确定了精确表示所需的最优注意力深度。 |
| [^20] | [On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives](https://arxiv.org/abs/2612.06845) | 该论文研究了在定点网格上采用随机舍入的梯度下降求解二次目标问题，揭示了与实数域梯度下降的本质差异：到达网格极小值点的命中时间并非由Hessian谱决定——随机特征基的Hessian会导致指数级命中时间，而对角Hessian则仅需对数级时间。 |
| [^21] | [The One-Step Symmetry Defect of Stochastic Gradient Descent: Where Noise-Only Diffusion Misleads](https://arxiv.org/abs/2612.06810) | 该论文提出“单步对称性缺陷”这一精确的逐小批量刻画，证明在SGD与连续参数对称性相互作用时，仅考虑噪声的扩散近似会误导漂移预测，而单步测试可以捕获高阶离散性修正。 |
| [^22] | [Model-Free Validation of Machine Learning Surrogate Models Using Regional Sensitivity Analysis](https://arxiv.org/abs/2612.06612) | 本研究提出一种基于区域敏感性分析（RSA）的无模型验证方法，仅利用同一组固定的输入-输出样本即可比较参考模型与机器学习代理模型的敏感性结构是否一致，无需访问模型内部、无需特殊采样设计，也无需额外拟合解释性模型。 |
| [^23] | [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580) | 该论文提出提升高斯传输（LGT），通过将目标分布与噪声分布提升到再生核希尔伯特空间上的高斯测度，并利用闭式 Bures-Wasserstein 测地线诱导速度场，从而获得一个仅需核评估和线性代数运算、无需神经网络训练的闭式解生成流模型。 |
| [^24] | [Ordinal Pattern Analysis of Dynamic Individualized Effects](https://arxiv.org/abs/2612.06562) | 该论文提出了一种非参数框架，通过融合协变量相似性与时间邻近性的动态参考集来估计时变的个体化回归系数，并利用数据Shapley值筛选邻域，最终以置换熵等序数模式度量刻画系数轨迹的动态特征。 |
| [^25] | [Point-to-set correlations and masked diffusions](https://arxiv.org/abs/2612.06473) | 本文引入点到集合相关性来量化掩码扩散模型中有限窗口近似所忽略的信息量，并证明对于稀疏随机图上的一类图模型，该相关性的衰减刻画了有限窗口过程所能生成的概率分布范围。 |
| [^26] | [Judging chains of thought before they end](https://arxiv.org/abs/2612.06454) | 本文证明了一条过程奖励模型评判定律：经过校准、条件独立且信息量相同的逐步评分，可使正确的思维链平均仅需 $\log((1-\delta)/\delta)/K$ 步即可提前判定最终答案正误（置信度 $1-\delta$），并据此构建了提前停止规则与再校准方法。 |
| [^27] | [TRACE: Benchmarking Agentic Causal Estimation from Text under Covariate and Posterior Shift](https://arxiv.org/abs/2612.06351) | 论文构建了 TRACE-Bench 基准以评估存在协变量与后验偏移时从文本进行因果效应估计的能力，发现通用 LLM 智能体表现不可靠，并据此提出保留可迁移源信息的偏移自适应框架 TRACE。 |
| [^28] | [Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning](https://arxiv.org/abs/2612.06223) | 首次系统研究了JEPA预训练的缩放定律，在5.5M至1.01B参数规模和约17万小时视频数据上推导出LeVJEPA的缩放规律，并证明测试损失与图像识别、视频理解、机器人操作等下游任务性能强相关。 |
| [^29] | [When Does Separable Structure Pay? Restriction Cost and a Predicted Crossing Size in Noise-Weighted Reconstruction](https://arxiv.org/abs/2612.05764) | 该论文在噪声白化多通道脉冲重构中，将可分离（通道×时间乘积）子空间相对于无限制子空间的风险差距精确分解为近似代价与两个估计项，给出可在拟合前计算的代价下界，并推导出预测乘积子空间在小训练规模下更优的交叉规模 N*。 |
| [^30] | [Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation](https://arxiv.org/abs/2612.04210) | 该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。 |
| [^31] | [Long-Term Risks of Risk-Based Allocation](https://arxiv.org/abs/2612.02395) | 本文提出一个理论框架，揭示基于风险预测的支付分配机制会因服务提供方的战略性有利选择而失效，导致私人计划参保扩张和政府支付超出合理水平。 |
| [^32] | [Statistically Optimal and Near Linear Time Hypothesis Selection](https://arxiv.org/abs/2611.30003) | 本文提出了一种假设选择学习器，在期望意义下近线性运行时间、仅需 $O(\log(n/\delta)/\epsilon^2)$ 个样本即可达到统计最优的因子2近似，同时去除了Bousquet等人（FOCS 2021）因子2界中的对数因子。 |
| [^33] | [The Manifold-Index Model: provably and efficiently avoiding the statistical and computational curse of dimensionality](https://arxiv.org/abs/2611.20275) | 提出流形指数模型及MANOR算法，通过对相似响应的预测变量进行多尺度PCA估计切平面，使预测误差达到仅依赖流形内在维度 $m$ 的最优非参数速率 $n^{-4/(m+4)}$，可证明地克服了环境维度带来的维数灾难。 |
| [^34] | [LaMe: a Joint Latent Mediation Framework for High-Dimensional Systems](https://arxiv.org/abs/2611.18180) | 该论文提出LaMe，一个联合线性-高斯潜在中介框架，通过少量潜变量概括高维的暴露-中介-结果系统，在明确假设下识别自然直接与间接效应，克服了现有方法过度参数化、推断有偏和可扩展性受限的问题。 |
| [^35] | [VC-Dimension and Generalization in Geometric Machine Learning with Applications to Active Learning](https://arxiv.org/abs/2611.13337) | 该论文计算了黎曼几何模型空间中度量球分类器的VC维并给出了多种情形下的上下界，进而在数据分布假设下利用覆盖论证证明了泛化界，并将其应用于主动学习中的基于覆盖的算法。 |
| [^36] | [Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models](https://arxiv.org/abs/2610.04017) | 论文提出了WISE因果估计量族和基于梯度的JuntaLearner电路发现方法，能够在考虑组件间上下文依赖交互效应的前提下，以可计算的方式对语言模型组件的因果影响进行排序并发现电路。 |
| [^37] | [Functional dynamic mode decomposition: Learning infinite-dimensional systems from data](https://arxiv.org/abs/2609.29159) | 本文提出了函数型动态模态分解（DMD），将投影DMD和精确DMD从有限维扩展到无限维系统，无需对空间域进行离散化即可直接从数据中学习偏微分方程等无限维动力系统。 |
| [^38] | [Continuous Optimization for p-adic Models](https://arxiv.org/abs/2609.25501) | 该论文首次实现了 p-进参数机器学习模型的原生连续梯度下降，其核心创新是通过 Berkovich 仿射线这一路径连通的度量树扩张，使连续优化、反向传播以及动量和 Adam 等优化器在 p-进设定下成为可能。 |
| [^39] | [LLMs as Implicit Imputers: Uncertainty Should Scale with Missing Information](https://arxiv.org/abs/2605.13188) | 该论文提出将不完整上下文下的LLM视为隐式多重插补器，并用“不确定性应随缺失信息量扩展”这一标准评估发现：响应熵随上下文缺失而增加且能更好地预测准确率，而采样置信度在准确率崩溃时仍保持高位，无法反映信息缺失。 |
| [^40] | [Adaptivity Under Realizability Constraints: Comparing In-Context and Agentic Learning](https://arxiv.org/abs/2605.04995) | 该论文通过四种显式任务族情景证明，表示约束（ReLU可实现性）会与自适应查询的优势相互作用，使其得以保持、新近产生或完全消失。 |
| [^41] | [Heat and Mat\'ern Kernels on Matchings](https://arxiv.org/abs/2604.14331) | 该论文为匹配空间建立了几何核方法框架，完整刻画了平稳核并引入热核与Matérn核族，同时提出了基于带状多项式的次指数级高效核求值算法。 |
| [^42] | [Loop Corrections in Random Feature Models: Training Error and Generalization Gap](https://arxiv.org/abs/2604.12827) | 本文推导了随机特征模型中协方差级循环修正，证明其能消除训练误差的主导逆宽度偏差，但测试误差修正需额外的混合协方差信息。 |
| [^43] | [Double Machine Learning for Static Panel Data with Instrumental Variables: New Method and Applications](https://arxiv.org/abs/2603.20464) | 本文提出了一种针对内生处理变量静态面板模型的双重机器学习估计量（panel IV DML）及弱识别诊断方法，并应用于三项移民研究，展示了灵活的协变量调整可能增强或削弱工具变量的有效性，从而提升因果推断的可靠性。 |
| [^44] | [Sharpness-Aware Hybrid Model Learning for Architecture-Agnostic Parameter Estimation](https://arxiv.org/abs/2602.06837) | 本文提出一种架构无关的混合模型学习方法，通过将锐度感知最小化引入混合建模，利用损失极小值的平坦性实现模型简洁性，从而在训练混合模型的同时正确估计科学模型中的未知参数。 |
| [^45] | [Intermittent time series forecasting: local vs global models](https://arxiv.org/abs/2601.14031) | 该论文开展了首个针对间歇性时间序列的系统研究，在最先进概率局部模型与全局模型（神经网络与梯度提升树）之间进行比较，并首次将障碍偏移负二项分布和Tweedie分布头与神经网络结合用于间歇性需求预测。 |
| [^46] | [Interpretable Multivariate Conformal Prediction with Fast Transductive Standardization](https://arxiv.org/abs/2512.15383) | 该论文提出一种可解释的多元保形预测方法，其核心创新是新颖的逐坐标转导标准化程序，使不同输出维度的残差可直接比较，无需建模输出间依赖或额外样本分割，即可与任意多目标回归模型结合，构建紧凑且保证有限样本覆盖率的同步预测区间。 |
| [^47] | [Interpretable Bayesian Tensor Network Kernel Machines with Automatic Rank Selection](https://arxiv.org/abs/2507.11136) | 提出贝叶斯张量网络核机器（BTN-KM），利用ARD层次先验自动推断张量秩与特征维度，在保持与确定性方法相同计算复杂度的同时实现参数不确定性量化和特征可解释性。 |
| [^48] | [Beyond Backpropagation: Unraveling Neural Networks via Dynamic Extremum Mapping](https://arxiv.org/abs/2507.03885) | 该论文提出齐次极值求解器（HES），通过求解齐次线性方程组以解析方式确定网络参数，从根本上超越迭代反向传播，并揭示了神经网络泛化源于将数据动态映射到模型函数极值上的机制。 |
| [^49] | [Sampling conditioned diffusions via Pathspace Projected Monte Carlo](https://arxiv.org/abs/2506.15743) | 本文提出了一种路径空间投影蒙特卡洛算法，可在积分约束、端点约束和随机积分约束等一般条件下采样条件扩散过程，并推导出易于实现的约束流形局部几何显式公式。 |
| [^50] | [Efficient, Accurate and Stable Gradients for Neural ODEs](https://arxiv.org/abs/2410.11648) | 本文提出了一类代数可逆的ODE求解器，在保证梯度精确、高阶且数值稳定的前提下，将Neural ODEs的训练时间缩短超过2倍、内存占用减少至少10倍，严格优于递归检查点等先前方法。 |
| [^51] | [Foundations of Reinforcement Learning and Interactive Decision Making](https://arxiv.org/abs/2312.16730) | 该专著在统一的统计框架下系统阐述了从多臂老虎机到基于函数逼近的强化学习的交互式决策算法设计与复杂度理论，并展示了如何将监督学习方法转化为决策算法、分析其性能以及判定问题的可解性。 |

# 详细

[^1]: 马尔可夫等价性约束下的跨域因果效应迁移

    Transporting Causal Effects across Domains under Markov Equivalence

    [https://arxiv.org/abs/2612.07880](https://arxiv.org/abs/2612.07880)

    该论文在共享因果图仅已知为MPDAG的情形下，研究了如何从多个机制存在差异的源域计算目标域的条件因果效应，提出了通过源域两两比较以更少次数恢复MPDAG的算法，并给出了无需枚举所有候选图即可检验效应可迁移性的充要条件。

    

    应用场景中常常需要估计某种处理（干预）在没有自身数据的人群（例如新医院或新国家）中的效应，因此必须从相关人群中借用该效应。我们研究了在何种条件下，这类目标域中的条件因果效应可以由多个源域计算得出，其中各域在已知变量的机制上存在差异，且共享的因果图仅已知到由数据与背景知识学习得到的最大定向部分有向无环图（MPDAG）层面。我们首先展示了源域之间两两比较能够揭示哪些边的定向，并给出一种以更少比较次数恢复所得MPDAG的算法。对于任意MPDAG，我们进而给出效应可迁移的充要条件，且无需枚举MPDAG所代表的所有图即可进行检验。当效应不可迁移时，一个程序会精确返回目标域中的……（原摘要在此处截断）

    arXiv:2612.07880v1 Announce Type: cross  Abstract: Applications often need a treatment's effect in a population with no data of its own, such as a new hospital or country, so the effect must be borrowed from related populations. We study when a conditional causal effect in such a target domain can be computed from several source domains, when the domains differ in the mechanisms of known variables and the shared causal graph is known only up to a maximally oriented partially directed acyclic graph (MPDAG), as learned from data and background knowledge. We first show which edge orientations the sources reveal through comparisons between pairs of them, and give an algorithm that recovers the resulting MPDAG with fewer comparisons. For any MPDAG, we then give necessary and sufficient conditions for the effect to be transportable, which can be tested without enumerating all the graphs represented by the MPDAG. When the effect is not transportable, a procedure returns exactly the set of tar
    
[^2]: 基于情景的多变量时间序列预测方法比较分析

    A Scenario-Based Comparative Analysis of Forecasting Methods for Multivariate Time Series

    [https://arxiv.org/abs/2612.07826](https://arxiv.org/abs/2612.07826)

    本研究构建了统一的评估框架，通过五种受控模拟情景与意大利宏观经济指标的实证应用，系统比较了VAR、集成树方法、支持向量回归和LSTM等多变量时间序列预测方法，揭示了不同模型在不同数据环境下稳定一致的优劣层级。

    

    本研究对计量经济学、机器学习和深度学习模型在多变量时间序列预测中的表现进行了全面比较。研究构建了一个统一的评估框架，将五种受控模拟情景（包括平稳动态、季节性成分、异常值污染、高阶依赖性和异方差波动性）与对七项意大利月度宏观经济指标的实证应用相结合。研究将基准向量自回归（VAR）模型与集成树方法（Bagging、随机森林、XGBoost、LightGBM、CatBoost）、采用线性核、多项式核和径向核的支持向量回归，以及长短期记忆（LSTM）网络进行了对比。预测准确性通过均方误差（MSE）和对称平均绝对百分比误差（SMAPE）进行评估。结果显示，在不同环境中存在一致的性能层级关系。VAR在线性和平稳环境中表现强劲，而……（原文摘要至此截断）

    arXiv:2612.07826v1 Announce Type: cross  Abstract: This study presents a comprehensive comparison of econometric, machine learning and deep learning models for multivariate time series forecasting. A unified evaluation framework is developed, combining five controlled simulation scenarios, including stationary dynamics, seasonal components, outlier contamination, higher-order dependence and heteroskedastic volatility, with an empirical application to seven monthly Italian macroeconomic indicators. The benchmark Vector Autoregression (VAR) is compared with ensemble tree methods (Bagging, Random Forest, XGBoost, LightGBM, CatBoost), Support Vector Regression with linear, polynomial and radial kernels, and Long Short-Term Memory (LSTM) networks. Forecast accuracy is assessed using the Mean Squared Error (MSE) and the Symmetric Mean Absolute Percentage Error (SMAPE). The results reveal a consistent hierarchy across environments. VAR performs strongly in linear and stationary settings, whil
    
[^3]: Pypomp：使用JAX在Python中对部分可观测马尔可夫过程模型进行推断

    Pypomp: Inference for partially observed Markov process models in Python with JAX

    [https://arxiv.org/abs/2612.07757](https://arxiv.org/abs/2612.07757)

    Pypomp是一个基于JAX的Python库，用于非线性非高斯部分可观测马尔可夫过程模型的统计推断，其单GPU性能相当于16,000个CPU核心，并提供具有可调偏差-方差权衡的可微分粒子滤波器。

    

    非线性、非高斯的部分可观测马尔可夫过程（POMP）模型出现在包括流行病学、生态学和机器人学在内的多个领域。基于模型的推断通常涉及计算密集型的蒙特卡洛方法。我们介绍了Pypomp，一个通过POMP模型进行数据分析的Python库，它利用JAX来发挥GPU硬件、自动微分和即时编译的优势。Pypomp遵循广泛使用的pomp R包的方法，为模型开发和统计推断提供了一个框架。Pypomp专为高性能而设计：在我们的基准测试任务中，Pypomp在单个GPU上运行时每秒可过滤的粒子数量相当于16,000个CPU核心运行编译后的pomp。在这些任务上，Pypomp也比其他兼容GPU的粒子滤波库更快。Pypomp提供了一个可微分的粒子滤波器，其对数似然梯度具有可调节的偏差-方差权衡，使得…（摘要原文在此处截断）

    arXiv:2612.07757v1 Announce Type: cross  Abstract: Nonlinear, non-Gaussian partially observed Markov process (POMP) models arise in various areas including epidemiology, ecology, and robotics. Model-based inferences typically involve computationally intensive Monte Carlo methods. We introduce Pypomp, a Python library for data analysis via POMP models that uses JAX to take advantage of GPU hardware, automatic differentiation, and just-in-time compilation. Pypomp provides a framework for model development and statistical inference, following the approach of the extensively used pomp R package. Pypomp is designed to have high performance: on our benchmark tasks, Pypomp running on one GPU can filter as many particles per second as 16,000 CPU cores running compiled pomp. Pypomp was also faster on these tasks than other GPU-compatible particle filter libraries. Pypomp provides a differentiable particle filter, with a tunable bias-variance tradeoff for the log-likelihood gradient, enabling su
    
[^4]: 梦境化Hopfield动力学的容量——一个随机对偶理论（RDT）视角

    Capacity of dreaming Hopfield dynamics -- an RDT view

    [https://arxiv.org/abs/2612.07754](https://arxiv.org/abs/2612.07754)

    本文提出一个通用的随机对偶理论（RDT）分析框架，利用其第一提升层次严格证明了由单参数控制的梦境化Hopfield动力学可在保持Hebbian联想结构与鲁棒性的同时，将记忆检索容量提升至α=1的理论极限。

    

    在文献[29]中，Hopfield引入了自联想记忆，并著名地预测了记忆检索容量——即可靠存储的随机二值模式数量m与其长度n之比，α=lim_{n→∞} m/n ≈ 0.14。在本文中，我们考虑由单个参数t控制的梦境化Hopfield动力学[3,20-23]，其设计目标是：(i) 保持/类似Hebbian联想结构；(ii) 在保持优异鲁棒性的同时，将容量提升至α=1的理论极限。为了精确分析这种梦境化动力学，我们引入了一个通用的随机对偶理论框架，并利用其第一提升层次获得了容量估计（对任意t>0），这些估计与文献[3,22,23]中基于副本对称（RS）拟设的结果紧密吻合。我们用数值模拟补充了理论RDT结果，并观察到显著的一致性。

    arXiv:2612.07754v1 Announce Type: cross  Abstract: In [29], Hopfield introduced auto-associative memories and famously predicted that the memory retrieval capacity -- the ratio of the number of reliably stored random binary patterns, $m$, and their length, $n$, $\alpha=\lim_{n\rightarrow\infty}\frac{m}{n}\approx 0.14$. In this paper, we consider dreaming Hopfield dynamics [3,20-23] controlled by a single parameter $t$ and designed to: (i) maintain/resemble Hebbian associative structure; and (ii) allow for an increase in capacity up to the theoretical limit of $\alpha=1$ while preserving excellent robustness properties. To precisely analyze this dreaming dynamics, we introduce a generic Random Duality Theory (RDT) framework and utilize its first lifting level to obtain capacity estimates (for any $t>0$) that closely follow those from [3,22,23] based on the replica symmetric (RS) ansatz.   We supplement our theoretical RDT results with numerical simulations and observe remarkable agreeme
    
[^5]: 对数干预足以实现非线性因果表征学习

    Logarithmic Interventions Suffice for Nonlinear Causal Representation Learning

    [https://arxiv.org/abs/2612.07642](https://arxiv.org/abs/2612.07642)

    该论文证明同单元的事实-干预配对结合最小汉明编码准则与条件叶状剥层方法，能够在隐藏多节点干预和替换律跨环境变化的条件下实现非线性因果表征的完全可识别恢复。

    

    因果表征学习旨在从非线性观测中恢复潜变量及其因果图。然而，现有的可识别性结果在隐藏的多节点干预目标以及随目标和环境变化的替换律情形下，尚未解决完全恢复的问题。在这项工作中，我们证明了同单元的事实-干预配对能够将目标识别与因果排序分离开来。通过对候选残差图册和二进制目标编码采用最小编码准则，选择与配对不变性一致的最小汉明重量编码，可以恢复残差坐标和干预签名（二进制环境-目标模式）。在这一对齐之后，对环境密度比率进行逐坐标归一化，可将因果排序信息从替换分布中分离出来。随后，我们提出了条件叶状剥层方法（CFP），该方法通过比较所得条件累积分布函数的定向叶状结构来实现恢复。

    arXiv:2612.07642v1 Announce Type: cross  Abstract: Causal representation learning aims to recover latent variables and their causal graph from nonlinear observations. However, existing identifiability results leave open full recovery under hidden multi-node intervention targets and replacement laws that vary across targets and environments. In this work, we show that same-unit factual-interventional pairs separate target identification from causal ordering. A minimum-code criterion over candidate residual charts and binary target codes recovers residual coordinates and intervention signatures (binary environment-target patterns) by selecting a minimum Hamming weight code consistent with paired invariances. After this alignment, coordinatewise normalization of environment density ratios isolates causal-order information from replacement distributions. We then introduce Conditional-foliation peeling (CFP), which compares the oriented-foliation structure of the resulting conditional CDFs 
    
[^6]: 线性网络的最小锐度

    Minimal Sharpness of Linear Networks

    [https://arxiv.org/abs/2612.07630](https://arxiv.org/abs/2612.07630)

    本文证明了任意深度下线性网络全局极小值的最小锐度恰等于 Mulayoff 与 Michaeli (2020) 猜想的下界，并证明 $2/S_{\min}$ 正是梯度下降能从正测度初始点集合收敛到全局极小值的最大步长。

    

    当梯度下降步长为 $\eta$ 时，一个极小值点要具有线性稳定性，其锐度（即 Hessian 矩阵的最大特征值）必须不超过 $2/\eta$。对于输入协方差 $\Sigma_x\succ0$、最小二乘解 $M_\star\ne0$ 且隐藏层宽度不小于其秩的线性网络，我们证明了在任意深度 $L$ 下 Mulayoff 和 Michaeli (2020) 提出的猜想：全局极小值中的最小锐度 $S_{\min}$ 等于他们给出的下界，即 $S_{\min}=2L\max_{\|x\|=1}\|\Sigma_x^{1/2}x\|^{2/L}\|M_\star\Sigma_x^{1/2}x\|^{2(L-1)/L}$，并且该值可在某个显式给出的全局极小值处取得。此外，$2/S_{\min}$ 正是梯度下降能够从正测度的初始点集合收敛到全局极小值的步长上确界。每一个最平坦的极小值都会在每一层同等程度地放大某个最大化 $x$ 对应的输入 $\Sigma_x^{1/2}x$，而不相等的层间增益会使全局极小值严格比最平坦的极小值更尖锐。梯度流保持……

    arXiv:2612.07630v1 Announce Type: cross  Abstract: A minimum is linearly stable for gradient descent with step size $\eta$ only if its sharpness, the largest Hessian eigenvalue, is at most $2/\eta$. For linear networks with input covariance $\Sigma_x\succ0$, least-squares solution $M_\star\ne0$ and hidden widths at least its rank, we prove at every depth $L$ the conjecture of Mulayoff and Michaeli (2020) that the least sharpness $S_{\min}$ over the global minima equals their lower bound: $S_{\min}=2L\max_{\|x\|=1}\|\Sigma_x^{1/2}x\|^{2/L}\|M_\star\Sigma_x^{1/2}x\|^{2(L-1)/L}$, attained at an explicit global minimum. Moreover, $2/S_{\min}$ is the supremum of the step sizes at which gradient descent converges to a global minimum from a positive-measure set of initializations. Every flattest minimum amplifies the input $\Sigma_x^{1/2}x$ of a maximizing $x$ equally in each layer, and unequal layer gains make a global minimum strictly sharper than the flattest ones. Gradient flow preserves 
    
[^7]: 通过迭代离群点清洗实现稳健的LSTM预测

    Robust LSTM Forecasting through Iterative Outlier Cleaning

    [https://arxiv.org/abs/2612.07475](https://arxiv.org/abs/2612.07475)

    该论文提出robLSTM，通过结合基于中位数的标准化、Huber损失以及利用Hampel函数进行的迭代离群点清洗，显著提升了存在离群点污染时时间序列预测的准确性，同时在干净数据上保持与标准LSTM相当的性能。

    

    长短期记忆（LSTM）网络被广泛应用于时间序列预测，但离群点会通过扭曲数据标准化、影响参数估计以及在用于预测的输入窗口中传播，严重降低其性能。我们提出了一种稳健的LSTM（robLSTM），它结合了基于中位数的标准化、Huber损失，以及利用一步向前预测对观测序列进行迭代清洗的方法。该清洗过程依赖于一个重下降的Hampel函数，并与模型训练交替进行。对平稳和非平稳序列的大量仿真实验表明，robLSTM在加性污染下显著提高了预测精度，尤其是当离群点出现在预测起点附近时，同时在未受污染的数据上与标准LSTM的表现相当。在电力负荷数据上的实际应用证实了这些发现，并表明同样的稳健化方法也适用于门控循环单元等模型。

    arXiv:2612.07475v1 Announce Type: new  Abstract: Long short-term memory (LSTM) networks are widely used for time series forecasting, but outliers can severely degrade their performance by distorting data standardization, influencing parameter estimation, and propagating through the input windows used for prediction. We propose a robust LSTM (robLSTM) that combines median-based standardization, the Huber loss, and iterative cleaning of the observed series using one-step-ahead predictions. The cleaning relies on a redescending Hampel function and is alternated with model training. Extensive simulations with stationary and nonstationary series show that robLSTM substantially improves forecast accuracy under additive contamination, especially when outliers occur close to the forecast origin, while matching a standard LSTM on uncontaminated data. An application to electricity load data confirms these findings and shows that the same robustification applies to gated recurrent units and tempo
    
[^8]: 从延迟结局中结合辅助引导学习个体化剂量规则

    Learning Individualized Dose Rules from Delayed Outcomes with Auxiliary Guidance

    [https://arxiv.org/abs/2612.07443](https://arxiv.org/abs/2612.07443)

    该论文提出一个以窗口奖励、辅助奖励或评论者引导加权的统一局部化连续剂量损失框架，用于从延迟主要结局中学习个体化剂量规则，并给出立方根级遗憾界和保持贪婪策略的整形理论。

    

    当主要结局需要经过多次决策之后才会显现时，学习个体化剂量十分困难。频繁的辅助测量能够提供额外信息，但可能导致所推荐剂量对主要结局而言并非最优。我们探究辅助测量何时有益、何时有害，以及拟合主要结局的评论者能带来什么帮助。各学习器共享一个局部化的连续剂量损失，分别采用窗口奖励、辅助奖励或评论者引导的权重。优化目标是在观测历史之上的主要工作值，而非已部署策略的回报。在固定权重下，对固定维度内部连续剂量规则类进行精确的无惩罚硬损失最小化，可以获得至多相差对数因子的立方根级工作准则遗憾。在仿射校准条件下，整形后的遗憾能够界定主要工作值遗憾，并允许一定程度的错位。在折扣马尔可夫决策过程中，对于最优辅助动作值和参考评论者，整形均能保持每个状态下的贪婪策略。在仿真中……

    arXiv:2612.07443v1 Announce Type: cross  Abstract: Learning individualized doses is difficult when the primary outcome appears after several decisions. Frequent auxiliary measurements add information but can favor doses suboptimal for the primary outcome. We ask when they help or hurt and what a primary-fitted critic adds. The learners share a localized continuous-dose loss with window-reward, auxiliary-reward, or critic-guided weights. The target is a primary working value over observed histories, not a deployed policy's return. With fixed weights, exact unpenalized hard-loss minimization over a fixed-dimensional interior continuous-dose rule class attains cube-root working-criterion regret up to logarithms. Under affine calibration, shaped regret bounds primary working-value regret, allowing for misalignment. In a discounted Markov decision process, shaping preserves a policy greedy at every state for both the optimal auxiliary action values and the reference critic. In simulations, 
    
[^9]: 希尔伯特空间中基于传输的分位数的投影方法

    Projection Methods for Transport-Based Quantiles in Hilbert Spaces

    [https://arxiv.org/abs/2612.07374](https://arxiv.org/abs/2612.07374)

    该论文提出了一种在希尔伯特空间中计算函数型观测数据传输分位数的投影方法，通过将数据与参考测度投影到有限维子空间并求解最优分配问题，建立了均方收敛性与误差界理论，并给出了选择投影维度的验证准则。

    

    我们开发了一种用于计算函数型观测数据的基于传输的分位数（transport-based quantiles）的投影方法。该方法将数据和固定的希尔伯特空间参考测度投影到相同的有限维子空间上，并求解一个最优分配问题。我们建立了总体分布与分位数映射的均方收敛性，以及经验秩的相合性。在利普希茨（Lipschitz）与强单调性假设下，我们得到了经验秩和经验分位数误差的界。这些界将投影误差、抽样误差和参考网格误差分离开来，并揭示了基的作用。在系数几何衰减的条件下，这些界给出了对任意投影维度都成立的收敛速率，其增长速度至少为 $\sqrt{\log n}$。我们还研究了通过在独立样本上进行函数主成分分析（FPCA）估计得到的基，并提出了一种验证准则，通过将估计的秩与共同参考分布进行比较来选择投影维度。

    arXiv:2612.07374v1 Announce Type: cross  Abstract: We develop a projection method for computing transport-based quantiles of functional observations. The method projects the data and a fixed Hilbert-space reference measure onto the same finite-dimensional subspaces and solves an optimal assignment problem. We establish mean-square convergence of the population distribution and quantile maps and consistency of the empirical ranks. Under Lipschitz and strong monotonicity assumptions, we obtain bounds for the errors of empirical ranks and quantiles. These bounds separate the projection, sampling and reference-grid errors and show the role of the basis. Under geometric decay of the coefficients, they give a rate for every projection dimension that grows at least like $\sqrt{\log n}$. We also study bases estimated by functional principal component analysis on an independent sample. A validation criterion selects the projection dimension by comparing estimated ranks with a common reference d
    
[^10]: 基于扩散先验与模拟似然的卡尔曼后验采样

    Kalman Posterior Sampling with Diffusion Priors and Simulation-Based Likelihoods

    [https://arxiv.org/abs/2612.07328](https://arxiv.org/abs/2612.07328)

    本文提出卡尔曼后验采样（KPS），通过矩信息将扩散先验与基于模拟器的似然统计线性化融合到统一的卡尔曼更新中，仅需模拟（或梯度）即可在科学逆问题上以少至 16 个粒子实现高精度、良好校准且能捕获多模态的后验采样，即使面对黑盒模拟器也有效。

    

    在科学研究中，测量数据通常由随机数值模拟器建模，这些模拟器的随机性是非高斯的，且其似然函数和梯度往往难以获得。扩散后验采样方法通常同时假设这三点，因而将这些模拟器排除在外。我们提出了卡尔曼后验采样，这是一种新的采样器，它将扩散先验与由模拟器定义的似然的统计线性化通过各自的矩信息纳入同一个卡尔曼更新中，既可以仅依靠模拟实现，也可以在模拟器可微时利用梯度。内层的吉布斯循环使迭代结果与扩散过程保持一致，防止误差在多个步骤间累积。在潜空间流体动力学和科学逆问题基准测试中，KPS 仅使用少至 16 个粒子就能在精度上超越最先进的采样器，提供接近校准的不确定性估计，并且即使面对黑盒模拟器也能捕获多模态后验分布。

    arXiv:2612.07328v1 Announce Type: cross  Abstract: In science, measurements are often modeled by stochastic numerical simulators whose randomness is non-Gaussian and whose likelihood and gradients are rarely available. Diffusion posterior sampling usually assumes all three, which rules these simulators out. We introduce Kalman Posterior Sampling (KPS), a sampler in which the diffusion prior and a statistical linearization of the likelihood defined by the simulator enter a common Kalman update through their moments, using simulations alone or gradients when the simulator is differentiable. An inner Gibbs loop keeps the iterates consistent with the diffusion process, preventing errors from accumulating across steps. On latent fluid dynamics and scientific inverse problem benchmarks, KPS outperforms state-of-the-art samplers in accuracy with as few as 16 particles, delivers close-to-calibrated uncertainty, and captures multimodal posteriors even from black-box simulators.
    
[^11]: 后验联络：最大边际似然估计的几何框架

    Posterior Connections: A Geometric Framework for Maximum Marginal Likelihood Estimation

    [https://arxiv.org/abs/2612.07249](https://arxiv.org/abs/2612.07249)

    该论文提出“后验联络”这一几何框架，利用矩阵值场刻画参数变化时潜在状态的移动规律，从而避免粒子滞后于演变的潜在后验并消除参数更新偏差，实现最大边际似然估计中参数学习与后验推断的统一优化。

    

    arXiv:2612.07249v1（公告类型：交叉列表）摘要：在潜在变量模型中，最大边际似然估计的自由能形式将参数学习与后验推断表述为在参数与测度的联合空间上对单一自由能泛函的优化。近期的基于粒子的方法对该目标执行一种梯度下降，同时更新模型参数并逼近随这些参数变化的潜在后验。这带来了一个根本性挑战：模型参数的变化会使潜在后验发生偏移，导致粒子滞后于不断演变的目标，并可能使由此产生的参数更新产生偏差。为解决这一问题，我们提出了一种基于“后验联络”的最大边际似然估计新几何框架，这是一类矩阵值场，描述了当参数变化时潜在状态应如何移动。我们推导了在由此产生的非乘积几何下自由能的梯度流……（原文摘要在此处截断）

    arXiv:2612.07249v1 Announce Type: cross  Abstract: The free-energy formulation of maximum marginal likelihood estimation in latent variable models casts parameter learning and posterior inference as optimisation of a single free energy functional over a joint space of parameters and measures. Recent particle-based methods perform a form of gradient descent on this objective, simultaneously updating the model parameters and approximating a latent posterior that changes with those parameters. This presents a fundamental challenge: changes in model parameters can shift the latent posterior, causing particles to lag behind the evolving target and potentially biasing the resulting parameter updates. To resolve this, we introduce a new geometric framework for maximum marginal likelihood estimation based on posterior connections, matrix-valued fields which describe how latent states should move as parameters change. We derive the gradient flow of the free energy under the resulting non-produc
    
[^12]: 泛函数据的量子核方法

    Quantum Kernel Methods for Functional Data

    [https://arxiv.org/abs/2612.07237](https://arxiv.org/abs/2612.07237)

    该论文提出了面向函数型数据的量子核回归框架，通过在紧致指标域上逐点应用量子编码并构造积分核，建立了预测风险的概率上界与极小极大下界的理论保证，并为显式块编码族构造了满足假设的非高斯函数型输入分布。

    

    我们提出了一种面向函数值经典输入的量子核回归框架。该框架在紧致指标域上逐点应用量子数据编码，并为函数型输入构造积分核。由此导出的核定义了由厄米算子值测量谱所指定模型的再生核希尔伯特空间（RKHS）表示，其正则化预测器可通过有限核展开来表达。我们在具有随机输出噪声的统计回归设定下研究预测问题。在一致的谱条件与四阶矩假设下，我们建立了预测风险的概率上界与极小极大下界，这些界同时考虑了样本量以及依赖编码方式的协方差尺度。对于两个显式的块编码族，我们构造了一类非高斯函数型输入分布，使得上述假设关于量子比特数一致成立。我们区分了原始的固定强度编码与相位缩放的变体。

    arXiv:2612.07237v1 Announce Type: cross  Abstract: We propose a quantum-kernel regression framework for function-valued classical inputs. The framework applies quantum data encodings pointwise over a compact index domain and constructs an integrated kernel for functional inputs. The induced kernel defines an RKHS representation of models specified by Hermitian operator-valued measurement profiles, with regularized predictors expressed through finite kernel expansions. We study prediction in a statistical regression setting with random output noise. Under uniform spectral and fourth-moment assumptions, we establish prediction-risk upper and minimax lower bounds in probability that account for the sample size and an encoding-dependent covariance scale. For two explicit block-encoding families, we construct a non-Gaussian functional input distribution under which these assumptions hold uniformly in the qubit number. We distinguish the original fixed-strength encodings from phase-scaled va
    
[^13]: 跨因果图验证识别泛函的有效性

    Validating Identifying Functionals Across Causal Diagrams

    [https://arxiv.org/abs/2612.07232](https://arxiv.org/abs/2612.07232)

    提出了一种基于“推导有向无环图”的验证框架，可判定从某一因果图推导出的识别泛函在其他因果图下是否依然有效。

    

    因果识别结果通常是相对于某一个因果图给出的，然而因果图在实践中经常被修改、受到质疑并被重复使用。当一个识别公式（即由可用输入分布构成的泛函）已经被推导出来、甚至可能已被估计时，实际面临的问题是：在另一个因果图下，同一泛函是否仍然有效。我们针对离散、连续或混合变量上的任意有限个观测、条件和干预输入分布集合，将这一验证问题形式化，并通过“推导有向无环图”来求解：这类有向无环图显式地编码了该泛函是如何从输入中得到的。推导有向无环图将无图依赖的符号计算（用于构建识别公式）与一个由有限条分离陈述组成的证书分离开来。我们的主要定理表明，若在一个源图中得到的推导的每一步也同样适用于目标图，则……

    arXiv:2612.07232v1 Announce Type: cross  Abstract: Causal identification results are stated relative to one causal diagram, yet diagrams are routinely revised, contested, and reused. When an identifying formula, that is, a functional of the available input distributions, has already been derived and possibly estimated, the practical question is whether the same functional remains valid under another diagram. We formalize this validation problem for arbitrary finite collections of observational, conditional, and interventional input distributions over discrete, continuous, or mixed variables and solve it through derivation DAGs: directed acyclic graphs that explicitly encode how the functional was obtained from the inputs. A derivation DAG separates a graph-free symbolic computation, which builds the identifying formula, from a finite certificate of separation statements. Our main theorem shows that if every step of a derivation obtained in a source diagram also applies in a target diag
    
[^14]: 嵌套模型中确定分量数目与收缩正则化参数的自动不确定性评估

    Automatic uncertainty evaluation for determining the number of components in nested models and the shrinkage regularization parameters

    [https://arxiv.org/abs/2612.07203](https://arxiv.org/abs/2612.07203)

    该论文提出了两种不依赖似然函数、基于误差曲线几何性质构建区间的方法，用于自动评估模型选择中有效分量数目或正则化收缩参数取值的不确定性。

    

    在本研究中，我们提出并考察了两种构建区间的方法，用于捕捉模型选择问题中确定有效分量数目或正则化问题中收缩参数所关联的不确定性。这些方法的输出是一个区间（由两个整数界定义），表示分量数目和/或收缩参数的合理取值范围。值得注意的是，这些方法不依赖于似然函数的可用性，因此可广泛应用于回归、分类、特征和/或阶数选择、聚类以及降维等多个领域。这些技术利用误差曲线的几何性质来构建区间。在合成数据集和真实数据集上的大量实验证明了所提方法的有效性和实用性。此外，还提供了MATLAB代码以方便使用。

    arXiv:2612.07203v1 Announce Type: cross  Abstract: In this study, we propose and examine two procedures for constructing intervals that capture the uncertainty associated with determining the effective number of components in model selection problems or the shrinkage parameters in a regularization problem. The output of these methods is an interval (defined by two integer bounds) representing plausible values for the number of components and/or shrinkage parameters. Notably, these methods do not rely on the availability of a likelihood function, making them broadly applicable across various domains, such as regression, classification, feature and/or order selection, clustering, and dimensionality reduction. These techniques leverage the geometric properties of the error curve to construct intervals. Extensive experiments on both synthetic and real-world datasets demonstrated the effectiveness and practical utility of the proposed procedures. In addition, a MATLAB code is provided to fa
    
[^15]: 记忆化为何支持空间交叉验证：依赖条件下的折划分几何极小极大理论

    Memorization Justifies Spatial Cross-Validation: A Minimax Theory of Fold Geometry Under Dependence

    [https://arxiv.org/abs/2612.07170](https://arxiv.org/abs/2612.07170)

    该论文通过极小极大理论首次证明，空间交叉验证是否应采用分块折取决于学习器的记忆能力——无记忆的学习器用随机折估计风险更准确，而插值型学习器必须使用分块折，因为随机折会带来不随样本量消失的常数级乐观偏差。

    

    空间数据通常采用空间分块的折进行交叉验证，因为随机划分会在相关邻域之间泄露信息。我们证明，分块是否正确取决于学习算法本身，而不仅仅取决于数据的空间依赖性。我们的分析基于一个可求解的模型：$n$ 个站点分布在大小为 $r$ 的相关块中。对于无法记忆的学习器（如多数投票算法），在最坏情况下随机折比分块折更能准确估计风险。而对于能够插值（记忆）其训练数据的学习器，这一排序会发生反转：此时随机折交叉验证会保持一个不随 $n$ 增大而消失的常数级乐观偏差，因此分块折成为更安全的默认选择。更一般地，没有任何验证方案能够可靠地估计所有插值学习器的风险，但对于每一个算法，分块交叉验证的误差由其在未见数据上预测的稳定性所决定，且无需对复杂度作任何假设。

    arXiv:2612.07170v1 Announce Type: cross  Abstract: Spatial data are usually cross-validated with spatially blocked folds, because random splits leak information between correlated neighbors. We show that whether blocking is right depends on the learning algorithm, not on the dependence alone. Our analysis uses a solvable model of $n$ sites in correlated blocks of size $r$. For a learner that cannot memorize, such as the majority algorithm, random folds estimate risk more accurately than blocked folds in the worst case. For a learner that interpolates its training data, the ranking reverses. Random-fold cross-validation then stays optimistic by a constant that does not vanish with $n$, which makes blocked folds the safer default. More generally, no validation scheme can reliably estimate the risk of every interpolating learner, but for every algorithm the error of blocked cross-validation is governed by the stability of its predictions on unseen data, with no assumption on the complexit
    
[^16]: 用于函数型预测变量与度量空间取值函数型响应回归的重心DeepONet

    Barycentric DeepONet for Regression with Functional Predictors and Metric-Space-Valued Functional Responses

    [https://arxiv.org/abs/2612.07111](https://arxiv.org/abs/2612.07111)

    提出重心DeepONet（BDON），通过在共享响应轨迹字典上计算加权Fréchet均值，实现从函数型预测变量到度量空间取值函数型响应的回归，并保证预测值天然满足响应空间的几何结构约束。

    

    结构化的非欧几里得数据广泛存在于科学建模和数据分析中，其观测值通常表现为概率分布、网络或对称正定矩阵等形式。当这些对象随时间或空间变化时，研究目标是在尊重响应空间几何结构的前提下，利用函数型预测变量来预测其轨迹。我们提出了重心DeepONet（Barycentric DeepONet, BDON），用于处理函数型预测变量与度量空间取值函数型响应的回归问题。BDON将来自独立预测编码器和查询编码器的特征相乘，以计算作用于共享完整响应轨迹字典上的权重。在每个查询点处，预测的响应是该位置字典值的加权Fréchet均值，因此预测值天然属于响应空间，无需事后投影。我们可以使用同一架构来预测权重以及用于计算均值的各空间度量。在适当条件下，我们……（摘要在此处被截断）

    arXiv:2612.07111v1 Announce Type: cross  Abstract: Structured, non-Euclidean data arise throughout scientific modeling and data analysis, with observations taking the form of probability distributions, networks, or symmetric positive-definite matrices. When these objects vary over time or space, the aim is to predict their trajectories from functional predictors while respecting the geometry of the response space. We introduce Barycentric DeepONet (BDON) for regression with functional predictors and metric-space-valued functional responses. BDON multiplies features from separate predictor and query encoders to compute weights over a shared dictionary of complete response trajectories. At each query, the predicted response is the weighted Fr\'echet mean of the dictionary values at that location, so it belongs to the response space without post-hoc projection. We can use the same architecture to predict weights and each space's metric to compute the mean. Under suitable conditions, we es
    
[^17]: 校正扩散模型与流模型的最优性诊断

    Optimality Diagnostics for Corrected Diffusion and Flow Models

    [https://arxiv.org/abs/2612.07068](https://arxiv.org/abs/2612.07068)

    该论文提出了一套基于轨迹的最优性诊断框架，可在高维情形下检验经过引导或投影修正后的扩散模型与流模型是否对其诱导的端点分布达到最优，而无需重构未知的最优桥或最优流。

    

    扩散模型与流模型通过随机或确定性传输来生成数据。引导与投影方法会对这种传输进行修改以满足约束条件，但终端上的成功并不能说明修改后的过程对其诱导的端点分布而言是最优的。我们研究如何在高维情形下检验这种自身的端点最优性，而无需重构未知的最优桥或最优流。我们基于轨迹的框架针对受支配的随机律计算 Hellinger 端点分解残差，针对等价转移计算对数比残差，并从确定性速度计算作用对偶间隙。我们证明了 Hellinger 检验的精确性，推导出了等价律对数比检验，并建立了与真实缺陷之间的局部、有界全局以及有限样本高斯比较。我们还证明了随着噪声趋于消失，缩放后的随机缺陷会收敛于确定性作用缺陷。高斯实验恢复了精确缺陷……

    arXiv:2612.07068v1 Announce Type: cross  Abstract: Diffusion and flow models generate data through stochastic or deterministic transport. Guidance and projection modify this transport to satisfy constraints, but terminal success does not show whether the modified process is optimal for its induced endpoint distribution. We address how to test this own endpoint optimality in high dimensions without reconstructing the unknown optimal bridge or flow. Our trajectory based framework computes Hellinger endpoint factorization residuals for dominated stochastic laws, log ratio residuals for equivalent transitions, and action duality gaps from deterministic velocities. We prove exactness of the Hellinger test, derive the equivalent law log ratio test, and establish local, bounded global, and finite sample Gaussian comparisons to the true defect. We also show convergence of scaled stochastic defects to deterministic action defects as noise vanishes. Gaussian experiments recover exact defects thr
    
[^18]: 通过匹配评估条件平均处理效应的估计

    Assessing conditional average treatment effect estimates via matching

    [https://arxiv.org/abs/2612.07036](https://arxiv.org/abs/2612.07036)

    该论文提出了首个仅基于单一数据集、适用于任意条件平均处理效应（CATE）估计的拟合优度检验方法，通过匹配处理组与对照组观测并检验匹配结果对比与模型预测之间的差异来评估CATE估计的准确性。

    

    arXiv:2612.07036v1 公告类型：交叉 摘要：可靠地估计条件平均处理效应（CATE）对于精准医学中个体化治疗决策十分重要。然而，与标准的回归设置不同，评估CATE估计的准确性在根本上是困难的，因为反事实结果是无法观测的。针对这一问题，已有若干方法被提出并得到应用。在最近一项对国际卒中试验中17种因果机器学习方法的评估中，Chen等人（2026）报告了一个完全负面的结果：没有任何方法表现出一致可靠的性能。然而，该评估本身的有效性并不明确。我们提出了首个基于单一数据集、适用于任意CATE估计的拟合优度检验。该方法利用估计的基线结果函数将处理组观测与对照进行匹配，并检验匹配后的结果对比与相应预测之间的分组差异。该检验能够适应……（原文摘要在此处截断）

    arXiv:2612.07036v1 Announce Type: cross  Abstract: Reliable estimation of conditional average treatment effects (CATE) is important for making individualized treatment decisions in precision medicine. However, unlike a standard regression setting, assessing the accuracy of estimates of CATE is fundamentally difficult because counterfactual outcomes are unobserved. Several approaches have been proposed in this regard and applied. In a recent evaluation of 17 causal machine learning methods in the International Stroke Trial, Chen et al. (2026) reported a uniformly negative result: none showed consistently reliable performance. The validity of the evaluation, however, is not clear. We propose the first goodness-of-fit (GoF) test for any CATE estimate based on a single dataset. It matches treated observations to controls using an estimated baseline outcome function and tests grouped discrepancies between matched outcome contrasts and the corresponding predictions. The test accommodates con
    
[^19]: 非归一化线性注意力的李生成与最优深度表示

    Lie Generation and Optimal-Depth Representation for Unnormalized Linear Attention

    [https://arxiv.org/abs/2612.06913](https://arxiv.org/abs/2612.06913)

    该论文证明非归一化线性注意力头生成的形式李代数可覆盖所有正次数 Gram 多项式系数（即使生成元矩阵限制为秩一），并给出将径向李分解显式转换为精确多头残差网络的构造，同时确定了精确表示所需的最优注意力深度。

    

    arXiv:2612.06913v1 通告类型：cross。单个非归一化线性注意力头定义了输入的一个三次多项式映射。这引出了两个问题：通过此类基本更新操作的复合能够生成哪些高阶 Gram 多项式交互，以及精确表示它们所需的最小注意力深度是多少？我们建立了三个结果来回答这些问题。首先，对于维度 $d\geq 2$ 的实或复特征，我们证明由非归一化注意力头生成的形式实李代数由所有正次数的 Gram 多项式系数构成；即使将每个生成元的两侧伴随矩阵都限制为秩一，这一刻画依然成立。其次，我们开发了一种显式构造，可将有限的径向李分解转换为精确的多头残差网络；借助辅助特征块和线性读出层，该构造能够表示每一个映射 $X\mapsto XP(X^\dagger X)$，其中 $X$ 为逐 token-特征的矩阵……（摘要在此处截断，剩余内容未提供）

    arXiv:2612.06913v1 Announce Type: cross  Abstract: A single unnormalized linear-attention head defines a cubic polynomial map of the input. This raises two questions: which higher-order Gram-polynomial interactions can be generated by compositions of such elementary updates, and what is the minimum attention depth required to represent them exactly? We establish three results addressing these questions. First, for real or complex features of dimension $d\geq 2$, we prove that the formal real Lie algebra generated by unnormalized attention heads consists of all positive-degree Gram-polynomial coefficients. This characterization holds even when both flanking matrices of every generator are restricted to rank one. Second, we develop an explicit construction that converts finite radial Lie decompositions into exact multi-head residual networks. Using auxiliary feature blocks and a linear readout, the construction represents every map $X\mapsto XP(X^\dagger X)$, where $X$ is the token-by-fe
    
[^20]: 关于二次目标函数在定点网格上采用随机舍入的梯度下降研究

    On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives

    [https://arxiv.org/abs/2612.06845](https://arxiv.org/abs/2612.06845)

    该论文研究了在定点网格上采用随机舍入的梯度下降求解二次目标问题，揭示了与实数域梯度下降的本质差异：到达网格极小值点的命中时间并非由Hessian谱决定——随机特征基的Hessian会导致指数级命中时间，而对角Hessian则仅需对数级时间。

    

    我们研究二次目标函数上的梯度下降，其迭代点通过随机舍入被约束在间距为 $\Delta$ 的定点网格上，通过分析到达网格极小值点（即网格上的极小值点）的命中时间和优化误差展开研究。我们首先考虑极小值点位于网格上的目标函数，并证明与实数域上的梯度下降不同，命中时间并非由Hessian矩阵的谱决定。具体而言，对于具有固定谱和随机特征基的Hessian矩阵，在维度 $d$ 下命中时间以高概率为 $e^{\Omega(d)}$，且到网格极小值点的汉明距离和优化误差分别保持为 $d$ 和 $\Delta^2 d$ 的量级，例如对于样本数为 $n=\Theta(d)$ 的高斯最小二乘问题。相比之下，具有相同谱的对角Hessian矩阵给出 $O(\log d)$ 的命中时间，我们将其推广为一个由对角……所满足的充分条件。

    arXiv:2612.06845v1 Announce Type: new  Abstract: We study gradient descent on quadratic objectives whose iterates are constrained to a fixed-point grid with spacing $\Delta$ via stochastic rounding, by analyzing the hitting time to reach a grid minimizer, i.e., a minimizer over the grid, and the optimization error. We first consider objectives whose minimizer lies on the grid and show that unlike gradient descent over the reals, the hitting time is not determined by the spectrum of the Hessian. Specifically, for a Hessian with a fixed spectrum and a random eigenbasis, the hitting time is $e^{\Omega(d)}$ in the dimension $d$ with high probability, and the Hamming distance to the grid minimizer and the optimization error remain of order $d$ and $\Delta^2d$, respectively, e.g., for Gaussian least squares with $n=\Theta(d)$ samples. In contrast, a diagonal Hessian with the same spectrum gives an $O(\log d)$ hitting time, which we generalize to a sufficient condition satisfied by diagonally
    
[^21]: 随机梯度下降的单步对称性缺陷：纯噪声扩散近似何时产生误导

    The One-Step Symmetry Defect of Stochastic Gradient Descent: Where Noise-Only Diffusion Misleads

    [https://arxiv.org/abs/2612.06810](https://arxiv.org/abs/2612.06810)

    该论文提出“单步对称性缺陷”这一精确的逐小批量刻画，证明在SGD与连续参数对称性相互作用时，仅考虑噪声的扩散近似会误导漂移预测，而单步测试可以捕获高阶离散性修正。

    

    连续时间与扩散近似是当前解释随机梯度下降（SGD）如何与连续参数对称性相互作用的理论基础，并由此启发了训练过程中的干预措施。我们基于“单步对称性缺陷”推导出一种精确的逐小批量描述，该缺陷衡量的是SGD更新映射未能与对称性流对易的程度。其主导阶展开统一了噪声平衡项与平方梯度项。对于本文所考虑的缩放通道，每个样本梯度都与对称性方向正交。精确的归一化漂移在 $O(\eta^2)$ 精度内与二阶连续近似预测一致，而单步测试解决了 $O(\eta^3)$ 阶的离散性修正。在Fashion-MNIST的对称通道平衡点附近，这两项几乎相互抵消。此时纯噪声预测给出了统计上可分辨的漂移，而观测到的净漂移仍与零保持一致……（摘要在此处截断）

    arXiv:2612.06810v1 Announce Type: cross  Abstract: Continuous-time and diffusion approximations underpin current accounts of how stochastic gradient descent (SGD) interacts with continuous parameter symmetries and motivate training-time interventions. We derive an exact per-mini-batch description in terms of the one-step symmetry defect, which measures the failure of the SGD update map to commute with the symmetry flow. Its leading expansion unifies the noise-balance and squared-gradient terms. For the rescaling channels considered here, each sample gradient is orthogonal to the symmetry direction. The exact normalized drift agrees with the second-order continuum prediction through $O(\eta^2)$, and a one-step test resolves the $O(\eta^3)$ discreteness correction. Near a symmetry-channel balance point on Fashion-MNIST, the two terms nearly cancel. The noise-only prediction then gives a statistically resolved drift. The observed net drift remains consistent with zero, while the paired pe
    
[^22]: 基于区域敏感性分析的机器学习代理模型无模型验证

    Model-Free Validation of Machine Learning Surrogate Models Using Regional Sensitivity Analysis

    [https://arxiv.org/abs/2612.06612](https://arxiv.org/abs/2612.06612)

    本研究提出一种基于区域敏感性分析（RSA）的无模型验证方法，仅利用同一组固定的输入-输出样本即可比较参考模型与机器学习代理模型的敏感性结构是否一致，无需访问模型内部、无需特殊采样设计，也无需额外拟合解释性模型。

    

    机器学习代理模型通常通过在留出数据上的预测精度或交叉验证来评估，采用诸如 $R^2$、RMSE 和 MAE 等指标。然而，这些指标无法反映代理模型是否再现了参考模型的输入-输出关系。敏感性分析可以回答这个问题，但大多数全局敏感性方法需要在专门设计的输入样本上对模型本身进行评估，而当参考模型仅以一组固定的输入-输出对存在时，这是不可能实现的。本研究提出了一种无模型的验证方法：从同一给定的输入-输出样本中估计参考模型和代理模型的敏感性结构，无需访问任一模型的内部结构，无需特殊的采样设计，也无需拟合任何额外的解释性模型。作为敏感性分析方法，我们采用区域敏感性分析（RSA），它可以直接……

    arXiv:2612.06612v1 Announce Type: cross  Abstract: Machine learning surrogate models are commonly evaluated by their predictive accuracy on hold-out data or through cross-validation, using metrics such as $R^2$, RMSE, and MAE. However, these metrics do not show whether a surrogate reproduces the input-output relationships of the reference model. Sensitivity analysis could answer this question, but most global sensitivity methods need to evaluate the model itself at specially designed input samples, which is impossible when the reference exists only as a fixed set of input-output pairs. This study proposes a model-free validation approach: the sensitivity structure of the reference and of the surrogate is estimated from the same given input-output sample, without access to the internals of either model, without a special sampling design, and without fitting any additional explanatory model. As the sensitivity analysis method we use Regional Sensitivity Analysis (RSA), which works direct
    
[^23]: 基于提升高斯传输的生成流

    Generative Flows via Lifted Gaussian Transport

    [https://arxiv.org/abs/2612.06580](https://arxiv.org/abs/2612.06580)

    该论文提出提升高斯传输（LGT），通过将目标分布与噪声分布提升到再生核希尔伯特空间上的高斯测度，并利用闭式 Bures-Wasserstein 测地线诱导速度场，从而获得一个仅需核评估和线性代数运算、无需神经网络训练的闭式解生成流模型。

    

    我们提出了提升高斯传输（LGT），这是一种基于流的生成模型，其速度场具有闭式表达式，且仅需核评估和线性代数运算。给定来自 $\mathbb R^d$ 上目标分布的样本，我们通过核均值和协方差嵌入，将目标分布和参考噪声分布都提升为再生核希尔伯特空间（RKHS）上的高斯测度。这些测度之间的闭式 Bures--Wasserstein 测地线在 RKHS 上诱导出一个仿射速度场，我们通过前向匹配将其带回 $\mathbb R^d$，即让每个粒子沿着其特征映射图像最能逼近规定特征位移的方向移动。我们通过黎曼分析刻画了由此产生的投影误差，并引入了提升率这一概念，用以量化投影所捕获的规定位移的比例。通过在每一步之后重新计算提升，我们的……（摘要在此处截断）

    arXiv:2612.06580v1 Announce Type: cross  Abstract: We propose Lifted Gaussian Transport (LGT), a flow-based generative model whose velocity field is available in closed form and requires only kernel evaluations and linear algebra. Given samples from a target distribution on $\mathbb R^d$, we lift both the target and a reference noise distribution to Gaussian measures on a reproducing kernel Hilbert space (RKHS), through their kernel mean and covariance embeddings. The closed-form Bures--Wasserstein geodesic between these measures induces an affine velocity field on the RKHS, which we bring back to $\mathbb R^d$ by forward matching, moving each particle in the direction whose feature-map image best approximates the prescribed feature displacement. We characterise the resulting projection error through a Riemannian analysis and introduce the lifting ratio, which quantifies the fraction of the prescribed displacement captured by the projection. By recomputing the lift after each step, our
    
[^24]: 动态个体化效应的序数模式分析

    Ordinal Pattern Analysis of Dynamic Individualized Effects

    [https://arxiv.org/abs/2612.06562](https://arxiv.org/abs/2612.06562)

    该论文提出了一种非参数框架，通过融合协变量相似性与时间邻近性的动态参考集来估计时变的个体化回归系数，并利用数据Shapley值筛选邻域，最终以置换熵等序数模式度量刻画系数轨迹的动态特征。

    

    我们提出了一种用于估计和刻画时变个体化回归系数的非参数框架。对于给定的查询点，我们通过结合协变量相似性与时间接近性构建动态参考集，并在评估时间网格上估计一系列局部加权最小二乘系数，还可选择利用从经验邻域分布生成的合成控制组进行增强。一种超相关精细筛选方法通过蒙特卡洛置换采样估计的数据Shapley值以及基于Lasso的选择规则来筛选每个邻域，仅保留具有真正局部预测一致性的观测值；自适应的可识别性下界保证了无论维度如何都能获得适定的局部拟合。随后，所得的系数轨迹通过置换熵、加权熵及相关序数模式度量进行总结，提供了一种尺度不变的特……（摘要在此处截断）

    arXiv:2612.06562v1 Announce Type: cross  Abstract: We propose a nonparametric framework for estimating and characterizing time-varying individualized regression coefficients. For a given query point, we construct dynamic reference sets by combining covariate similarity and temporal proximity, and estimate a sequence of local weighted least-squares coefficients across a grid of evaluation times, optionally augmented with synthetic controls generated from the empirical neighborhood distribution. A super-relevant refinement screens each neighborhood using data Shapley values, estimated via Monte Carlo permutation sampling, and a Lasso-based selection rule that retains only observations with genuine local predictive coherence; an adaptive identifiability floor guarantees a well-posed local fit regardless of dimensionality. The resulting coefficient trajectory is then summarized via permutation entropy, weighted entropy, and related ordinal-pattern measures, providing a scale-invariant char
    
[^25]: 点到集合相关性与掩码扩散

    Point-to-set correlations and masked diffusions

    [https://arxiv.org/abs/2612.06473](https://arxiv.org/abs/2612.06473)

    本文引入点到集合相关性来量化掩码扩散模型中有限窗口近似所忽略的信息量，并证明对于稀疏随机图上的一类图模型，该相关性的衰减刻画了有限窗口过程所能生成的概率分布范围。

    

    掩码扩散模型通过顺序采样过程从目标概率分布中生成向量 $x=(x_1, \dots, x_N)$。在每一步中，基于给定先前已解除掩码坐标的条件下，利用 $x_i$ 的边缘条件分布模型来采样（解除掩码）一个新的坐标 $x_i$。受内存和计算资源的限制，有限窗口模型应运而生：即用 $i$ 的适当定义邻域内未掩码坐标的函数来近似 $x_i$ 的条件边缘分布。那么，这样的有限窗口过程能够生成哪些概率分布？我们考虑了一个点到集合相关函数，它自然地量化了有限窗口模型所忽略的信息量，该函数曾在统计物理学和概率论中被研究过。对于稀疏随机图上的一类图模型，我们证明了这种相关性的衰减刻画了……（注：原文摘要在此处截断）

    arXiv:2612.06473v1 Announce Type: cross  Abstract: Masked diffusions generate a vector $x=(x_1, \dots, x_N)$ from a target probability distribution by a sequential sampling procedure. At each step, a new coordinate $x_{i}$ is sampled (unmasked)using a model of the marginal conditional distribution of $x_i$ given the previously unmasked coordinates. Memory and computational constraints have motivated the development of finite-window models, whereby the conditional marginal of $x_i$ is approximated by a function of the unmasked coordinates within a suitably defined neighborhood of $i$.   Which probability distributions can be generated by such a finite-window process? We consider a point-to-set correlation function that naturally quantifies the amount of information neglected by the finite-window model, and was studied in the past in statistical physics and probability theory. For a class of graphical models on sparse random graphs, we prove that the decay of this correlation characteriz
    
[^26]: 在思维链结束之前进行评判

    Judging chains of thought before they end

    [https://arxiv.org/abs/2612.06454](https://arxiv.org/abs/2612.06454)

    本文证明了一条过程奖励模型评判定律：经过校准、条件独立且信息量相同的逐步评分，可使正确的思维链平均仅需 $\log((1-\delta)/\delta)/K$ 步即可提前判定最终答案正误（置信度 $1-\delta$），并据此构建了提前停止规则与再校准方法。

    

    推理模型在给出答案之前会经历一条思维链，而它写下的每一步都要消耗计算资源。部署或训练这样的模型，意味着要决定一条思维链的答案何时已足够确定、可以停止，如何在多个问题之间分配计算预算，以及如何为各个步骤给予奖励。过程奖励模型是一个对每一步进行评分的第二模型，它将一条思维链转化为一份不断累积的证据账本，用于判断其最终答案是否会正确。当这些评分经过校准，并且在给定思维链是否正确的条件下相互独立、信息量相同时，一条正确的思维链平均只需约 $\log((1-\delta)/\delta)/K$ 步，就能以 $1-\delta$ 的置信度判定其结果，其中 $K$ 是单次评分所增加的证据量。因此，追求更高的置信度只会带来对数级的步数增长，而灵敏度减半的评分器则会使所需步数翻倍。本文证明了这一定律，将其推广至评分灵敏度沿思维链漂移的情形，并据此构建了停止规则以及基于留存数据拟合的再校准方法……

    arXiv:2612.06454v1 Announce Type: new  Abstract: A reasoning model works through a chain of thought before it answers, and every step it writes costs computation. Serving or training one means deciding when a chain's answer is settled enough to stop, how to split a budget across problems, and how to reward steps. A process reward model, a second model that grades each step, turns a chain into a running tally of evidence on whether its final answer will be right. When the grades are calibrated and, given whether the chain is correct, independent and equally informative, a correct chain needs on average about $\log((1-\delta)/\delta)/K$ steps to call its outcome with confidence $1-\delta$, where $K$ is the evidence one grade adds. So more confidence costs only logarithmically more steps, while a scorer half as sharp doubles them. The paper proves this law, extends it to grades whose sharpness drifts along the chain, and uses it to build a stopping rule, a recalibration fitted on held-out
    
[^27]: TRACE：在协变量与后验偏移下基于文本的智能体因果估计基准测试

    TRACE: Benchmarking Agentic Causal Estimation from Text under Covariate and Posterior Shift

    [https://arxiv.org/abs/2612.06351](https://arxiv.org/abs/2612.06351)

    论文构建了 TRACE-Bench 基准以评估存在协变量与后验偏移时从文本进行因果效应估计的能力，发现通用 LLM 智能体表现不可靠，并据此提出保留可迁移源信息的偏移自适应框架 TRACE。

    

    平均处理效应（ATE）估计是因果推断的核心，但将其扩展到包含开放式文本协变量的场景并非易事。估计器必须将个体叙事中的信息与目标总体效应联系起来，即使源总体与目标总体在协变量和因果机制上存在差异。大语言模型（LLM）能够解读文本并进行数学推理，但仅凭这些能力并不能保证获得可靠的效应估计。为了研究这一差距，我们提出了 TRACE-Bench，一个基于社会叙事构建的端到端基准，用于评估源域与目标域发生偏移情况下的 ATE 估计。通用 LLM 智能体（包括直接估计和基于规划的方法）在该基准上表现不可靠，而结构化统计估计器仍具竞争力。因此，我们提出 TRACE，一个偏移自适应框架，它保留可迁移的源信息并对目标域进行自适应调整。

    arXiv:2612.06351v1 Announce Type: new  Abstract: Average treatment effect (ATE) estimation is central to causal inference, but extending it to settings with open-ended text covariates is not straightforward. An estimator must connect information in individual narratives to a target-population effect, even when source and target populations differ in their covariates and causal mechanisms. Large language models (LLMs) can interpret text and perform mathematical reasoning, but those abilities alone do not ensure reliable effect estimates. To study this gap, we introduce TRACE-Bench, an end-to-end benchmark built from social narratives for evaluating ATE estimation across shifted source and target domains. Generic LLM agents, including direct estimation and planning-based approaches, are unreliable on this benchmark, while structured statistical estimators remain competitive. We therefore propose TRACE, a shift-adaptive framework that retains transferable source information and adapts the
    
[^28]: 端到端LeVJEPA预训练的缩放定律：计算与数据高效的表征学习

    Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning

    [https://arxiv.org/abs/2612.06223](https://arxiv.org/abs/2612.06223)

    首次系统研究了JEPA预训练的缩放定律，在5.5M至1.01B参数规模和约17万小时视频数据上推导出LeVJEPA的缩放规律，并证明测试损失与图像识别、视频理解、机器人操作等下游任务性能强相关。

    

    arXiv:2612.06223v1 公告类型： cross 摘要：联合嵌入预测架构（JEPA）是一种新的机器学习范式，它在表征空间而非输入空间中进行学习和预测，因此因其在视觉和机器人领域的应用前景而受到广泛关注。然而，迄今为止，尚无系统性研究探讨JEPA预训练如何随规模扩展。在本工作中，我们研究了一个视频JEPA模型——LeVJEPA，并推导了其在约170,000小时视频数据上预训练的、参数量从5.5M到1.01B的编码器的缩放定律。我们建立了一个训练至收敛的经验缩放定律，以及一套反映当前实践的实验协议——由于可用数据量有限，需要对数据混合进行多轮训练。我们表明，随着规模的变化，测试损失与涵盖图像识别、视频理解和机器人操作等多种下游任务的性能具有很强的相关性，表明测试损失的降低可以预测……（原文摘要在此处截断）

    arXiv:2612.06223v1 Announce Type: cross  Abstract: The Joint-Embedding Predictive Architecture (JEPA) is a new paradigm of machine learning that learns and predicts in representation space rather than input space, and has thus received wide interest due to its promise in vision and robotics. However, until now, there has been no systematic study of how JEPA pretraining scales. In this work, we study a video JEPA model, LeVJEPA, and derive its scaling laws for encoders of 5.5M--1.01B parameters pretrained on approximately 170,000 hours of video data. We establish an empirical scaling law for training to convergence, a protocol that reflects the current practice of training for more than one pass over data mixtures due to the limited amount of available data. We show that the test loss correlates strongly with downstream performance on tasks across image recognition, video understanding, and robotic manipulation as a function of scale, indicating that the reduction in test loss predicted
    
[^29]: 可分离结构何时划算？噪声加权重构中的限制代价与可预测的交叉规模

    When Does Separable Structure Pay? Restriction Cost and a Predicted Crossing Size in Noise-Weighted Reconstruction

    [https://arxiv.org/abs/2612.05764](https://arxiv.org/abs/2612.05764)

    该论文在噪声白化多通道脉冲重构中，将可分离（通道×时间乘积）子空间相对于无限制子空间的风险差距精确分解为近似代价与两个估计项，给出可在拟合前计算的代价下界，并推导出预测乘积子空间在小训练规模下更优的交叉规模 N*。

    

    多通道探测器可以通过将噪声白化后的记录投影到一个学习得到的子空间上来重构脉冲。若将该子空间限制为“通道×时间”的乘积形式，即各通道共享时间波形，则可大幅削减参数数量（在我们的脉冲模板示例中为191对2268），但可能无法表达依赖通道的形状。这种限制在训练规模 N 为多大时才划算？在用真实噪声协方差白化的坐标系中，“受限减去非受限”的风险可以精确分解为一个近似代价和两个估计项。该代价存在一个下界，可在任何拟合之前由干净信号的二阶矩计算得出，且当最优解恰好可分离时该下界为零。对于代价为正的情形，一阶展开预测存在一个交叉规模 N*，当训练规模低于 N* 时，乘积子空间应当表现更优。在一个模拟的脉冲模板生成器上，N* 由找到的最优乘积解计算得出，并在确认性拟合之前被固定；在两种几何结构中……（摘要在此处截断）

    arXiv:2612.05764v1 Announce Type: new  Abstract: Multichannel detectors can reconstruct pulses by projecting noise-whitened records onto a learned subspace. Restricting that subspace to a channel-by-time product, so that channels share temporal shapes, cuts parameters (191 versus 2268 in our pulse-template example) but can exclude channel-dependent shapes. When does the restriction pay at training size $N$? In coordinates whitened by the true noise covariance, the restricted-minus-unrestricted risk splits exactly into an approximation cost and two estimation terms. The cost has a lower bound, computable before any fit from the clean-signal second moment, that is zero exactly when the optimum is separable. For a positive cost, a first-order expansion predicts a crossing size $N^\star$ below which the product subspace should win. On a simulated pulse-template generator, $N^\star$ was computed from the best-found product optimum and fixed before the confirmation fits; in two geometries re
    
[^30]: 基于锚定张量表示的神经网络非参数函数回归

    Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation

    [https://arxiv.org/abs/2612.04210](https://arxiv.org/abs/2612.04210)

    该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。

    

    我们基于锚定张量表示，为基于神经网络的非参数函数回归开发了一种新颖的误差分析框架。锚定张量表示通过基函数得分之间的交互作用来表达回归泛函，并允许任意高阶的交互作用。涉及尾部得分的交互作用集体强度的衰减控制着截断误差，而限制每个乘积中快速变化因子的数量则控制着逼近所保留项的代价。在这些条件下，我们构建了具有有界系数的ReLU网络，该网络能够为那些逼近误差对输出影响更大的因子分配更多的分辨率。对于无界的次高斯函数型输入，超额风险随样本量呈多项式速度下降。超额风险的上界与下界在仅相差样本量的对数因子范围内相匹配。一种数据驱动的复杂度惩罚最小二乘方法（摘要在此处截断）

    arXiv:2612.04210v1 Announce Type: cross  Abstract: We develop a novel error analysis framework for neural network-based nonparametric functional regression based on an anchored tensor representation. The anchored tensor representation expresses the regression functional through interactions among basis scores and allows interactions of arbitrarily high order. Decay in the collective strength of interactions involving tail scores controls truncation error. Limiting the number of rapidly varying factors within each product controls the cost of approximating the retained terms. Under these conditions, we construct ReLU networks with bounded coefficients that allocate more resolution to factors whose approximation errors have greater effects on the output. The excess risk decreases polynomially with sample size for unbounded sub-Gaussian functional inputs. The excess risk upper and lower bounds match up to logarithmic factors in the sample size. A data-driven complexity-penalized least-squ
    
[^31]: 基于风险分配的长期风险

    Long-Term Risks of Risk-Based Allocation

    [https://arxiv.org/abs/2612.02395](https://arxiv.org/abs/2612.02395)

    本文提出一个理论框架，揭示基于风险预测的支付分配机制会因服务提供方的战略性有利选择而失效，导致私人计划参保扩张和政府支付超出合理水平。

    

    算法风险预测器正日益被用于指导医疗保健及其他高风险领域的资源配置。在许多此类场景中，公共决策者将服务提供委托给私人组织，并根据每个个体的预测服务成本对其进行补偿。我们表明，当组织从事有利选择——即战略性地挑选实际成本低于支付模型预测的个体——时，这种常见的分配机制可能会失效。受联邦医疗保险优势计划中健康保险支付机制的启发，我们提供了一个理论框架来研究决策者与进行战略性选择的服务提供商之间的互动。我们的理论框架预测了在联邦医疗保险优势计划中观察到的两种已成为核心关切的实证模式：私人计划的参保规模不断扩大，同时政府支付超过了相应的合理水平。

    arXiv:2612.02395v1 Announce Type: cross  Abstract: Algorithmic risk predictors are increasingly being used to inform resource allocation in healthcare and other high-stakes domains. Common in many such settings, the public decision maker delegates service provision to private organizations and compensates them according to each individual's predicted cost of service. We show that this common allocation mechanism can fail when organizations engage in favorable selection, i.e., strategically choosing individuals whose actual costs are below the payment model predictions. Motivated by health insurance payments in the Medicare Advantage (MA) program, we provide a theoretical framework to study the interaction between a decision maker and a strategically selecting service provider. Our theoretical framework predicts two empirical patterns observed in Medicare Advantage that have become central concerns: enrollment in the private program expands, while government payments rise above the coun
    
[^32]: 统计最优且近线性时间的假设选择

    Statistically Optimal and Near Linear Time Hypothesis Selection

    [https://arxiv.org/abs/2611.30003](https://arxiv.org/abs/2611.30003)

    本文提出了一种假设选择学习器，在期望意义下近线性运行时间、仅需 $O(\log(n/\delta)/\epsilon^2)$ 个样本即可达到统计最优的因子2近似，同时去除了Bousquet等人（FOCS 2021）因子2界中的对数因子。

    

    在假设选择问题中，给定可数域 $\mathcal{X}$ 上的 $n$ 个分布 $q_1,\dots,q_n$，以及来自未知分布 $p$ 的样本。目标是找到一个分布 $q$，使得 $\mathrm{TV}(p,q)\le\alpha\min_i\mathrm{TV}(p,q_i)+\epsilon$。对于使用与 $|\mathcal{X}|$ 无关的来自 $p$ 的样本量的算法而言，因子 $\alpha=2$ 是最优的，且通常只有非真学习器才能达到该因子。我们给出了一个学习器，它以至少 $1-\delta$ 的概率，使用 $O(\log(n/\delta)/\epsilon^2)$ 个来自 $p$ 的样本达到 $\alpha=2$。这与 Yatracos 因子-$3$ 估计器的样本复杂度相匹配，并去除了 Bousquet 等人（FOCS 2021）因子-$2$ 界中的对数因子。该学习器仅通过采样和逐点比较来访问 $q_i$。我们用预言机复杂度（即预言机调用次数）来衡量其运行时间。在期望意义下，它进行 $O((n\epsilon^{-2}+\epsilon^{-4}\log(1/\ldots$ 次预言机调用。

    arXiv:2611.30003v1 Announce Type: cross  Abstract: In hypothesis selection we are given $n$ distributions $q_1,\dots,q_n$ on a countable domain $\mathcal{X}$ and samples from an unknown distribution $p$. The goal is a distribution $q$ with $\mathrm{TV}(p,q)\le\alpha\min_i\mathrm{TV}(p,q_i)+\epsilon$. The factor $\alpha=2$ is optimal for algorithms using a number of samples from $p$ that is independent of $|\mathcal{X}|$, and in general only improper learners achieve it. We give a learner that achieves $\alpha=2$ with $O(\log(n/\delta)/\epsilon^2)$ samples of $p$, with probability at least $1-\delta$. This matches the sample complexity of Yatracos's factor-$3$ estimator, and it removes the logarithmic factors in the factor-$2$ bound of Bousquet et al. (FOCS 2021). The learner accesses the $q_i$ only through sampling and pointwise comparisons. We measure its running time by its oracle complexity, the number of oracle calls. In expectation it makes $O((n\epsilon^{-2}+\epsilon^{-4}\log(1/\
    
[^33]: 流形指数模型：可证明且高效地避免统计与计算上的维数灾难

    The Manifold-Index Model: provably and efficiently avoiding the statistical and computational curse of dimensionality

    [https://arxiv.org/abs/2611.20275](https://arxiv.org/abs/2611.20275)

    提出流形指数模型及MANOR算法，通过对相似响应的预测变量进行多尺度PCA估计切平面，使预测误差达到仅依赖流形内在维度 $m$ 的最优非参数速率 $n^{-4/(m+4)}$，可证明地克服了环境维度带来的维数灾难。

    

    我们研究预测变量分布在 $\mathbb{R}^D$ 中未知 $m$ 维流形 $\mathcal{M}$ 周围管状区域内的向量值回归问题。在流形指数模型中，平均响应为 $F=f\circ\Pi_{\mathcal{M}}$，其中 $\Pi_{\mathcal{M}}$ 是到流形 $\mathcal{M}$ 的最近点投影，$f:\mathcal{M}\to\mathbb{R}^p$ 是一个可能非单射的连接函数。多尺度各向异性局部回归（MANOR）通过对具有相似响应的预测变量进行多尺度主成分分析（PCA）来估计切平面，然后通过汇集局部斜率的外积对其进行精细化，使邻域沿切向收缩的同时保留完整的法向纤维。我们假设连接函数的微分满足 Lipschitz 条件且响应噪声有界。当 $p\ge m$ 时，在我们的几何与采样条件下，$n$ 个独立观测可给出 $n^{-2/(m+4)}$ 阶的平均切空间误差，以及达到 $m$ 维非参数速率 $n^{-4/(m+4)}$ 的积分平方预测误差。

    arXiv:2611.20275v1 Announce Type: cross  Abstract: We study vector-valued regression with predictors filling a tube around an unknown $m$-dimensional manifold $\mathcal{M}$ in $\mathbb{R}^D$. In the Manifold-Index Model, the mean response is $F=f\circ\Pi_{\mathcal{M}}$, where $\Pi_{\mathcal{M}}$ is the nearest-point projection onto $\mathcal{M}$ and $f:\mathcal{M}\to\mathbb{R}^p$ is a possibly non-injective link function. Multiscale ANisotropic lOcal Regression (MANOR) estimates tangent planes by multiscale PCA of predictors with similar responses, then refines them by pooling outer products of local slopes. The neighborhoods narrow tangentially while retaining complete normal fibers. We assume a Lipschitz link differential and bounded response noise. For $p\ge m$, under our geometric and sampling conditions, $n$ independent observations give mean tangent-space error of order $n^{-2/(m+4)}$ and integrated squared prediction error at the $m$-dimensional nonparametric rate $n^{-4/(m+4)}$
    
[^34]: LaMe：面向高维系统的联合潜在中介分析框架

    LaMe: a Joint Latent Mediation Framework for High-Dimensional Systems

    [https://arxiv.org/abs/2611.18180](https://arxiv.org/abs/2611.18180)

    该论文提出LaMe，一个联合线性-高斯潜在中介框架，通过少量潜变量概括高维的暴露-中介-结果系统，在明确假设下识别自然直接与间接效应，克服了现有方法过度参数化、推断有偏和可扩展性受限的问题。

    

    中介分析旨在理解暴露因素如何通过中间变量影响结果。然而，随着日益丰富的数据集的出现，成百上千个潜在中介变量使得这些系统难以建模和解释。潜变量方法为处理这类高维场景提供了一种自然的途径。然而，现有的潜在中介方法存在诸多局限，包括过度参数化、推断有偏或可扩展性受限。我们开发了LaMe，这是一个联合的线性-高斯框架，通过少量潜变量来概括高维的暴露-中介-结果系统。我们在一个明确的假设下（即显性测量完全捕捉潜中介变量）识别出自然直接效应和间接效应，并刻画了潜在表示能够有效约束观测交叉协方差结构的条件。模拟实验...

    arXiv:2611.18180v1 Announce Type: cross  Abstract: Mediation analysis seeks to understand how an exposure influences an outcome through intermediate variables. However, as increasingly rich datasets become available, hundreds to thousands of potential mediators make these systems difficult to model and hard to interpret. Latent-variable approaches offer a natural way to accommodate these high-dimensional settings. However, existing latent mediation methods face limitations, including overparameterization, biased inference, or limited scalability. We develop LaMe, a joint linear-Gaussian framework that summarizes a high-dimensional exposure-mediator-outcome system through a small number of latent variables. We identify natural direct and indirect effects under an explicit assumption that the manifest measurements fully capture the latent mediators, and characterize conditions under which the latent representation effectively restricts the observed cross-covariance structure. Simulations
    
[^35]: 几何机器学习中的VC维与泛化及其在主动学习中的应用

    VC-Dimension and Generalization in Geometric Machine Learning with Applications to Active Learning

    [https://arxiv.org/abs/2611.13337](https://arxiv.org/abs/2611.13337)

    该论文计算了黎曼几何模型空间中度量球分类器的VC维并给出了多种情形下的上下界，进而在数据分布假设下利用覆盖论证证明了泛化界，并将其应用于主动学习中的基于覆盖的算法。

    

    我们计算了黎曼几何模型空间（欧几里得空间、球面、双曲空间）中度量球分类器的VC维，并在多种其他情形下给出了度量球VC维的上界与下界，包括一般的赋范向量空间（VC维可能为无穷大）、具有 $\ell^p$ 范数的向量空间（VC维至少随维度线性增长，当 $p=1$ 时增长速度快于欧几里得情形）、平坦环面，以及一般的黎曼流形（在共形变换后VC维可以任意大）。在VC维很大甚至为无穷的若干情形下，我们利用覆盖论证，在附加的数据分布假设下证明了泛化界。无论是在VC维还是覆盖的设定中，我们都考虑了位于高维欧几里得空间低维子集上的数据。作为应用，我们研究了主动学习中基于覆盖的算法。

    arXiv:2611.13337v1 Announce Type: cross  Abstract: We compute the VC-dimension of metric ball classifiers in the model spaces of Riemannian geometry (Euclidean, spherical, hyperbolic) and present upper and lower bounds on the VC-dimension of metric balls in several other situations, including general normed vector spaces (potentially infinite VC-dimension), vector spaces with $\ell^p$-norms (VC-dimension grows at least linearly in the dimension, faster than Euclidean for $p=1$), flat tori, and general Riemannian manifolds (arbitrarily large VC-dimension after a conformal change). In several situations where the VC-dimension is large or even infinite, we prove generalization bounds under additional assumptions on the data distribution using covering arguments. Both in the VC-dimension and covering setting, we consider data on low-dimensional subsets of high-dimensional Euclidean spaces. As an application, we consider coverage-based algorithms in active learning.
    
[^36]: 斩杀九头蛇：语言模型中的交互感知电路发现

    Slaying the Hydra: Interaction-Aware Circuit Discovery in Language Models

    [https://arxiv.org/abs/2610.04017](https://arxiv.org/abs/2610.04017)

    论文提出了WISE因果估计量族和基于梯度的JuntaLearner电路发现方法，能够在考虑组件间上下文依赖交互效应的前提下，以可计算的方式对语言模型组件的因果影响进行排序并发现电路。

    

    将语言模型的行为定位到其各个组件是机制可解释性研究的核心目标。然而，逐一对组件进行评分会遗漏依赖上下文的效应，从而扭曲排序结果。例如，一个主要组件可能会抑制备用组件的激活。实际因果性通过“见证者”来研究这类交互的结构：见证者是提供上下文信息以解析交互项的变量。然而，基于见证者的估计通常需要进行组合枚举，在实践中不可行。我们提出了见证者集成集合效应，这是一族因果估计量，它建立在见证者机制之上，同时通过对原因集合与见证者集合取期望来保持计算上的可行性。基于这一方法，我们提出了JuntaLearner，一种基于梯度的电路发现方法，它学习根据组件在不同规模集合中的因果影响来对其进行排序。

    arXiv:2610.04017v2 Announce Type: replace-cross  Abstract: Localizing behavior to individual components of a language model is a central goal of mechanistic interpretability. However, scoring components one at a time misses context-dependent effects that distort rankings. For example, a primary component can inhibit the activation of a backup. Actual causality studies the structure of such interactions via witnesses: variables that provide contextual information to resolve interaction terms. However, estimation with witnesses typically requires combinatorial enumeration and is infeasible in practice. We introduce the witness-integrated set effect (WISE), a family of causal estimands that build on the witness mechanism while taking expectations over sets of causes and witnesses to remain computationally feasible. Building on this approach, we introduce JuntaLearner, a gradient-based circuit discovery method that learns to rank components by their causal impact across varying-sized sets 
    
[^37]: 函数型动态模态分解：从数据中学习无限维系统

    Functional dynamic mode decomposition: Learning infinite-dimensional systems from data

    [https://arxiv.org/abs/2609.29159](https://arxiv.org/abs/2609.29159)

    本文提出了函数型动态模态分解（DMD），将投影DMD和精确DMD从有限维扩展到无限维系统，无需对空间域进行离散化即可直接从数据中学习偏微分方程等无限维动力系统。

    

    动态模态分解（DMD）是一种数据驱动方法，它计算底层动力系统的最佳线性逼近，并将动力学分解为特征时空模式的叠加。DMD最初由流体力学领域提出，此后其本身及各种扩展方法已在分子动力学、气候科学、工程、金融和神经科学等众多研究领域得到广泛应用，应用场景包括降维、预测、系统辨识、控制和谱聚类等。为了将DMD应用于偏微分方程，通常需要先使用有限差分或有限元技术对空间域进行离散化，从而隐式地将问题转化为有限维问题。本文将投影DMD和精确DMD扩展到了无限维系统：我们的DMD变体不再从向量值观测中估计矩阵，而是学习有限秩的算子（摘要在此处截断）。

    arXiv:2609.29159v1 Announce Type: cross  Abstract: Dynamic mode decomposition (DMD) is a data-driven method that computes the best linear approximation of the underlying dynamical system and decomposes the dynamics into a superposition of characteristic spatiotemporal patterns. Originally introduced by the fluid dynamics community, DMD and its extensions have found widespread use in many other research areas such as molecular dynamics, climate science, engineering, finance, and neuroscience. Applications include dimensionality reduction, forecasting, system identification, control, and spectral clustering. In order to apply DMD to partial differential equations, the spatial domain is typically first discretized using finite difference or finite element techniques, thus implicitly rendering the problem finite-dimensional. We extend projected and exact DMD to infinite-dimensional systems. Rather than estimating matrices from vector-valued observations, our DMD variants learn finite-rank 
    
[^38]: p-进模型的连续优化

    Continuous Optimization for p-adic Models

    [https://arxiv.org/abs/2609.25501](https://arxiv.org/abs/2609.25501)

    该论文首次实现了 p-进参数机器学习模型的原生连续梯度下降，其核心创新是通过 Berkovich 仿射线这一路径连通的度量树扩张，使连续优化、反向传播以及动量和 Adam 等优化器在 p-进设定下成为可能。

    

    我们提出了首个针对具有 p-进参数的机器学习模型的原生连续梯度下降方法。现有的原生优化器都是离散的，主要是组合搜索，这是因为 p-进数 $\mathbb{Q}_p$ 是完全不连通的，且标准损失函数在远离极小值处是平坦的。为了实现连续优化，我们提出通过 Berkovich 仿射线来处理 $\mathbb{Q}_p$：这是 $\mathbb{Q}_p$ 的一个规范的、路径连通的扩张，它保持了 $\mathbb{Q}_p$ 的等距性，并唯一地延拓其解析映射。这个闭包是一个度量树，具有可解释的点和局部导数，我们证明了这使得有效的优化器和反向传播成为可能。我们形式化了梯度下降，并证明其近似方法能够高效地学习系数在 $\mathbb{Q}_p$ 中的线性模型来执行模运算——这是一种类 XOR 任务，无法用 $\mathbb{R}$ 上的线性模型表达。我们还演示了动量和 Adam 优化器。

    arXiv:2609.25501v1 Announce Type: new  Abstract: We present the first method for native, continuous gradient descent for machine learning models with $p$-adic parameters. Existing native optimizers are discrete, mostly combinatorial searches, as the $p$-adic numbers $\mathbb{Q}_p$ are totally disconnected, with standard losses that are flat away from their minima. To enable continuous optimization, we propose working with $\mathbb{Q}_p$ via its Berkovich affine line: a canonical, path-connected expansion of $\mathbb{Q}_p$ that preserves its isometries and uniquely extends its analytic maps. This hull is a metric tree with interpretable points and local derivatives, which we show enables effective optimizers and backpropagation. We formulate gradient descent and show that its approximations efficiently learn linear models with coefficients in $\mathbb{Q}_p$ to do modular arithmetic, an XOR-like task not expressible by linear models in $\mathbb{R}$. We also demonstrate momentum and Adam 
    
[^39]: 作为隐式插补器的大语言模型：不确定性应随缺失信息量而扩展

    LLMs as Implicit Imputers: Uncertainty Should Scale with Missing Information

    [https://arxiv.org/abs/2605.13188](https://arxiv.org/abs/2605.13188)

    该论文提出将不完整上下文下的LLM视为隐式多重插补器，并用“不确定性应随缺失信息量扩展”这一标准评估发现：响应熵随上下文缺失而增加且能更好地预测准确率，而采样置信度在准确率崩溃时仍保持高位，无法反映信息缺失。

    

    大语言模型（LLM）越来越多地被部署在可用上下文不完整或退化的场景中。我们认为，在不完整上下文下生成答案的LLM可以被视为一种隐式插补器，并可以用多重插补（MI）文献中的一个标准来评估：不确定性应随缺失信息量而扩展。我们在SQuAD上通过一个受控框架评估了该标准，该框架将上下文可用性划分为五个级别。我们评估了两种可以通过重复采样估计的答案级不确定性度量：基于采样的置信度（经验众数频率）和响应熵。结果表明，置信度无法反映不断增加的信息缺失：即使准确率大幅下降，置信度依然保持较高水平。相比之下，熵随上下文的移除而增加，与多重插补的类比一致，并且在所有证据级别上，熵对准确率方差的解释能力都显著优于置信度。

    arXiv:2605.13188v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly deployed in settings where the available context is incomplete or degraded. We argue that an LLM generating answers under incomplete context can be viewed as an implicit imputer, and evaluated against a criterion from the multiple imputation (MI) literature: uncertainty should scale with the amount of missing information. We assess this criterion on SQuAD, using a controlled framework in which context availability is varied across five levels. We evaluate two answer-level uncertainty measures that can be estimated from repeated sampling: sampling-based confidence (empirical mode frequency) and response entropy. Confidence fails to reflect increasing missingness: it remains high even as accuracy collapses. Entropy, by contrast, increases with context removal, consistent with the MI analogy, and explains substantially more variance in accuracy than confidence across all evidence level
    
[^40]: 可实现性约束下的适应性：比较上下文学习与智能体学习

    Adaptivity Under Realizability Constraints: Comparing In-Context and Agentic Learning

    [https://arxiv.org/abs/2605.04995](https://arxiv.org/abs/2605.04995)

    该论文通过四种显式任务族情景证明，表示约束（ReLU可实现性）会与自适应查询的优势相互作用，使其得以保持、新近产生或完全消失。

    

    我们比较了采用固定查询的上下文学习与采用自适应查询的智能体学习在任务族一致逼近中的表现。我们考虑两种设置：无限制情形，其中查询与逼近可以是任意函数；以及可实现情形，其中要求这些操作由ReLU神经网络实现。在这两种设置中，适应性从不损害逼近性能。然而，当从无限制情形过渡到可实现情形时，这种优势可能会发生改变。我们识别出四种不同的逼近情景，每种情景均由一个显式任务族例证：（a）适应性没有优势；（b）无限制情形下的优势在ReLU可实现性下得以保持；（c）优势仅在可实现性下才出现；以及（d）优势在可实现性下消失。这表明表示约束与适应性的效果之间存在相互作用。

    arXiv:2605.04995v2 Announce Type: replace  Abstract: We compare in-context learning with fixed queries and agentic learning with adaptive queries for uniform approximation of task families. We consider two settings: an unrestricted regime, where querying and approximation are arbitrary functions, and a realizable regime, where we require these operations to be implemented by ReLU neural networks. In both settings, adaptivity never hinders approximation performance. However, this advantage can change when one passes from the unrestricted regime to the realizable regime. We identify four distinct approximation scenarios, each witnessed by an explicit task family: (a) no advantage of adaptivity; (b) an advantage in the unrestricted regime that persists under ReLU realizability; (c) an advantage that arises only under realizability; and (d) an advantage that disappears under realizability. This demonstrates that representational constraints interact with the effect of adaptivity. Numerical
    
[^41]: 匹配上的热核与Matérn核

    Heat and Mat\'ern Kernels on Matchings

    [https://arxiv.org/abs/2604.14331](https://arxiv.org/abs/2604.14331)

    该论文为匹配空间建立了几何核方法框架，完整刻画了平稳核并引入热核与Matérn核族，同时提出了基于带状多项式的次指数级高效核求值算法。

    

    将核方法应用于匹配（matchings）由于其离散的、非欧几里得的性质而具有挑战性。在本文中，我们开发了一个有原则的框架，用于构建尊重匹配空间自然几何的几何核。为此，我们首先对平稳核（即尊重该空间固有对称性的核）给出了完整的刻画。由于平稳核这一类别过于宽泛，我们特别聚焦于热核与Matérn核族，在平稳性之外加入了适当的平滑性归纳偏置。虽然这些核族成功地将广受欢迎的欧几里得核扩展到了匹配上，但对其进行朴素的求值会带来高昂得令人望而却步的超指数级计算成本。为了克服这一困难，我们引入并分析了一种新颖的次指数级算法，利用带状多项式（zonal polynomials）实现高效的核求值。最后，受已知的双射对应关系的启发……

    arXiv:2604.14331v2 Announce Type: replace  Abstract: Applying kernel methods to matchings is challenging due to their discrete, non-Euclidean nature. In this paper, we develop a principled framework for constructing geometric kernels that respect the natural geometry of the space of matchings. To this end, we first provide a complete characterization of stationary kernels, i.e. kernels that respect the inherent symmetries of this space. Because the class of stationary kernels is too broad, we specifically focus on the heat and Mat\'{e}rn kernel families, adding an appropriate inductive bias of smoothness to stationarity. While these families successfully extend widely popular Euclidean kernels to matchings, evaluating them naively incurs a prohibitive super-exponential computational cost. To overcome this difficulty, we introduce and analyze a novel, sub-exponential algorithm leveraging zonal polynomials for efficient kernel evaluation. Finally, motivated by the known bijective corresp
    
[^42]: 随机特征模型中的循环修正：训练误差与泛化差距

    Loop Corrections in Random Feature Models: Training Error and Generalization Gap

    [https://arxiv.org/abs/2604.12827](https://arxiv.org/abs/2604.12827)

    本文推导了随机特征模型中协方差级循环修正，证明其能消除训练误差的主导逆宽度偏差，但测试误差修正需额外的混合协方差信息。

    

    arXiv:2604.12827v4 公告类型：替换 摘要：我们研究了超越均值核近似的固定设计随机特征岭回归。期望是在冻结特征系综下，以训练样本为条件进行的。由于预测器是经验核的非线性函数，其平均训练误差、测试误差和条件泛化差距不仅依赖于均值核对象，还依赖于中心化核协方差。我们从有限预解恒等式推导出协方差级或单循环修正。这避免了几乎必然的诺伊曼级数假设，并为训练误差提供了显式的余项界。测试修正额外需要训练-测试混合协方差张量，因此通常无法仅从训练受限的核律中恢复。数值实验表明，在受控正则化机制下，协方差项消除了主导的逆宽度偏差，而消融实验则表明（截断部分未完整呈现）。

    arXiv:2604.12827v4 Announce Type: replace  Abstract: We study fixed-design random feature ridge regression beyond the mean-kernel approximation. The expectation is taken over the frozen-feature ensemble, conditional on the training sample. Because the predictor is a nonlinear function of the empirical kernel, its mean training error, test error, and conditional generalization gap depend on centered kernel covariances as well as on mean kernel objects. We derive the covariance-level, or one-loop, corrections from a finite resolvent identity. This avoids an almost-sure Neumann-series assumption and yields an explicit remainder bound for the training error. The test correction additionally requires mixed train--test covariance tensors and therefore cannot, in general, be recovered from the train-restricted kernel law alone. Numerical experiments show that the covariance term removes the leading inverse-width discrepancy in a controlled regularization regime, while an ablation that discard
    
[^43]: 静态面板数据工具变量双重机器学习：新方法与应用

    Double Machine Learning for Static Panel Data with Instrumental Variables: New Method and Applications

    [https://arxiv.org/abs/2603.20464](https://arxiv.org/abs/2603.20464)

    本文提出了一种针对内生处理变量静态面板模型的双重机器学习估计量（panel IV DML）及弱识别诊断方法，并应用于三项移民研究，展示了灵活的协变量调整可能增强或削弱工具变量的有效性，从而提升因果推断的可靠性。

    

    面板数据方法被广泛用于处理不可观测的异质性，但当处理变量存在内生性、且混杂因素为高维并可能呈非线性时，因果推断仍然充满挑战。当工具变量的有效性需要灵活地对大量协变量进行条件化时，传统的两阶段最小二乘法（2SLS）估计变得不可靠。本文为具有内生处理变量的静态面板模型开发了一种双重机器学习估计量（面板IV DML），并为其引入了弱识别诊断方法。我们重新审视了三项关于移民对政治与经济结果影响的研究，这些研究中的移位-份额工具变量只有在以丰富的协变量集为条件时才有效。在其中一项应用中，面板IV DML的灵活调整增强了工具变量的有效性，并大体上证实了2SLS的结果；而在另外两项应用中，这种调整使工具变量变得脆弱，从而要求比传统方法更加谨慎的因果推断。

    arXiv:2603.20464v2 Announce Type: replace  Abstract: Panel data methods are widely used to address unobserved heterogeneity, but causal inference remains challenging when treatments are endogenous and confounders are high-dimensional and potentially nonlinear. Conventional two-stage least squares (2SLS) estimation becomes unreliable when instrument validity requires flexibly conditioning on many covariates. This paper develops a double machine learning estimator for static panel models with endogenous treatments (panel IV DML) and introduces weak-identification diagnostics for it. We revisit three studies on the effect of immigration on political and economic outcomes, whose shift-share instruments are valid only conditional on a rich set of covariates. In one application, flexible adjustment with panel IV DML strengthens the instrument and broadly confirms the 2SLS results; in the other two, it makes the instruments weak, leading to substantially more cautious causal inference than co
    
[^44]: 面向架构无关参数估计的锐度感知混合模型学习

    Sharpness-Aware Hybrid Model Learning for Architecture-Agnostic Parameter Estimation

    [https://arxiv.org/abs/2602.06837](https://arxiv.org/abs/2602.06837)

    本文提出一种架构无关的混合模型学习方法，通过将锐度感知最小化引入混合建模，利用损失极小值的平坦性实现模型简洁性，从而在训练混合模型的同时正确估计科学模型中的未知参数。

    

    混合建模是机器学习模型与科学数学模型的结合，能够在实现灵活且稳健的数据驱动预测的同时保留部分可解释性。然而，科学模型中的未知参数不一定能得到正确估计，因为机器学习模型的灵活性可能导致科学模型部分在预测中被实际忽略。我们可以通过应用某种正则化来避免这一问题，但此类正则化的构造通常依赖于模型架构和领域知识。在本文中，我们提出了一种与架构无关的方法，在学习混合模型的同时能够正确估计科学参数。其核心思想是基于奥卡姆剃刀原则，利用损失极小值处的平坦性来实现模型的简洁性。我们采用锐度感知最小化的思想，并将其适配到混合建模的设定中。数值实验证明了该方法的有效性。

    arXiv:2602.06837v3 Announce Type: replace  Abstract: Hybrid modeling, the combination of machine learning models and scientific mathematical models, enables flexible and robust data-driven prediction with partial interpretability. However, the unknown parameters of the scientific model cannot necessarily be estimated properly, since the flexibility of the machine learning model might make the scientific model part effectively ignored in prediction. We may avoid it by applying some regularization, but the formulation of such regularizers typically depends on model architectures and domain knowledge. In this paper, we propose an architecture-agnostic method to learn hybrid models while properly estimating the scientific parameters. The idea is to use the flatness of loss minima to achieve model simplicity, based upon the Occam's razor principle. We employ the idea of sharpness-aware minimization and adapt it to the hybrid modeling setting. Numerical experiments demonstrate the effectiven
    
[^45]: 间歇性时间序列预测：局部模型与全局模型

    Intermittent time series forecasting: local vs global models

    [https://arxiv.org/abs/2601.14031](https://arxiv.org/abs/2601.14031)

    该论文开展了首个针对间歇性时间序列的系统研究，在最先进概率局部模型与全局模型（神经网络与梯度提升树）之间进行比较，并首次将障碍偏移负二项分布和Tweedie分布头与神经网络结合用于间歇性需求预测。

    

    预测包含零值的间歇性时间序列是供应链中的一个关键挑战，因为库存策略需要概率预测来建立安全库存水平。间歇性时间序列通常使用局部模型进行预测，即对每个时间序列单独训练。近年来，在大量时间序列集合上训练的全局模型在时间序列预测领域变得流行，全局模型通常基于神经网络或梯度提升树。我们开展了首个在间歇性时间序列上比较最先进的概率局部模型与全局模型的研究。对于全局模型，我们考虑了三种适用于间歇性时间序列的不同分布头：负二项分布、障碍偏移负二项分布和Tweedie分布。据我们所知，这是后两种分布头首次与神经网络结合使用。我们在共包含超过（摘要在此处截断）的五个数据集上进行了实验。

    arXiv:2601.14031v3 Announce Type: replace-cross  Abstract: Forecasting intermittent time series, which contain zeros, is a crucial challenge in supply chains as inventory policies require probabilistic forecasts to establish safety levels. Intermittent time series are commonly forecast using local models, trained individually on each time series. In the last years global models, trained on a large collection of time series, have become popular for time series forecasting. Global models are often based on neural networks or gradient boosted trees. We carry out the first study comparing state-of-the-art probabilistic local and global models on intermittent time series. For global models we consider three different distribution heads suitable for intermittent time series: negative binomial, hurdle-shifted negative binomial and Tweedie. To the best of our knowledge, this is the first use of the latter two with neural networks. We perform experiments on five datasets comprising overall more
    
[^46]: 基于快速转导标准化的可解释多元保形预测

    Interpretable Multivariate Conformal Prediction with Fast Transductive Standardization

    [https://arxiv.org/abs/2512.15383](https://arxiv.org/abs/2512.15383)

    该论文提出一种可解释的多元保形预测方法，其核心创新是新颖的逐坐标转导标准化程序，使不同输出维度的残差可直接比较，无需建模输出间依赖或额外样本分割，即可与任意多目标回归模型结合，构建紧凑且保证有限样本覆盖率的同步预测区间。

    

    我们提出了一种保形预测方法，用于在给定单一输入的情况下，为多个可能相关的数值输出构建紧凑的同步预测区间。该方法可与任何多目标回归模型结合使用，包括点预测器和分位数回归模型，并保证有限样本覆盖率。它计算效率高，即使在数据有限的情况下也能产生信息丰富的预测区间。核心思想是一种新颖的逐坐标标准化程序，使不同输出维度上的残差可以直接比较，并利用校准数据本身来估计合适的缩放参数。这既不需要对输出间依赖性进行建模，也不需要辅助样本分割。实现这一想法需要克服与转导式或完全保形预测相关的技术挑战。在模拟数据和真实数据上的实验表明，该方法可以产生……

    arXiv:2512.15383v2 Announce Type: replace-cross  Abstract: We propose a conformal prediction method for constructing tight simultaneous prediction intervals for multiple, potentially related, numerical outputs given a single input. This method can be combined with any multi-target regression model, including point predictors and quantile regression models, and guarantees finite-sample coverage. It is computationally efficient and yields informative prediction intervals even with limited data. The core idea is a novel coordinatewise standardization procedure that makes residuals across output dimensions directly comparable, estimating suitable scaling parameters using the calibration data themselves. This requires neither modeling cross-output dependence nor auxiliary sample splitting. Implementing this idea requires overcoming technical challenges associated with transductive or full conformal prediction. Experiments on simulated and real data demonstrate that this method can produce t
    
[^47]: 具有自动秩选择功能的可解释贝叶斯张量网络核机器

    Interpretable Bayesian Tensor Network Kernel Machines with Automatic Rank Selection

    [https://arxiv.org/abs/2507.11136](https://arxiv.org/abs/2507.11136)

    提出贝叶斯张量网络核机器（BTN-KM），利用ARD层次先验自动推断张量秩与特征维度，在保持与确定性方法相同计算复杂度的同时实现参数不确定性量化和特征可解释性。

    

    摘要：张量网络核机器通过使用低秩张量网络来降低计算和内存开销，从而加速监督学习。然而，现有的基于张量网络的方法仍然是确定性的，忽略了参数的不确定性，并且需要手动调整模型复杂度超参数。我们提出了贝叶斯张量网络核机器（BTN-KM），这是一个完全概率化的框架，通过对张量网络因子施加ARD类型的层次先验来自动推断模型复杂度，包括张量秩和特征维度。此外，该方法还能识别最相关的特征以提高可解释性。所有模型参数都被视为赋予了先验分布的随机变量，其后验分布通过平均场变分推断进行近似。我们证明了张量网络因子的平均场近似会导出一个贝叶斯交替最小二乘算法，其计算复杂度与确定性算法相同。

    arXiv:2507.11136v2 Announce Type: replace-cross  Abstract: Tensor Network (TN) Kernel Machines accelerate supervised learning by using low-rank TNs to reduce computation and memory. However, existing TN-based methods remain deterministic, ignore parameter uncertainty, and require manual tuning of model-complexity hyperparameters. We propose Bayesian Tensor Network Kernel Machines (BTN-KM), a fully probabilistic framework that uses ARD-type hierarchical priors on TN factors to automatically infer model complexity, including tensor rank and feature dimensions. Furthermore, the method identifies the most relevant features for improved interpretability. All model parameters are treated as random variables with assigned priors, with their posterior distributions being approximated using mean-field variational inference. We show that a mean-field approximation of the TN factors results in a Bayesian alternating least squares algorithm with the same computational complexity as its determinist
    
[^48]: 超越反向传播：通过动态极值映射揭示神经网络的奥秘

    Beyond Backpropagation: Unraveling Neural Networks via Dynamic Extremum Mapping

    [https://arxiv.org/abs/2507.03885](https://arxiv.org/abs/2507.03885)

    该论文提出齐次极值求解器（HES），通过求解齐次线性方程组以解析方式确定网络参数，从根本上超越迭代反向传播，并揭示了神经网络泛化源于将数据动态映射到模型函数极值上的机制。

    

    与当前流行的“黑箱”观点相反，我们证明了神经网络的泛化能力源于将数据集动态映射到模型函数的极值上，且极值的数量与参数数量呈正相关。从根本上摆脱迭代式反向传播，我们提出了齐次极值求解器（HES），这是一种通过求解齐次线性方程组来确定网络参数的解析范式。这一表述所产生的通解涵盖了传统的局部最优解，同时提供了一种透明的机制来揭示并解决梯度消失和梯度爆炸问题。最后，我们强调从该通解零空间中高效分离出最优特解，是下一代网络优化的一个有前景的前沿方向。

    arXiv:2507.03885v4 Announce Type: replace  Abstract: Contrary to the prevailing "black-box" view, we demonstrate that neural network generalization originates from dynamically mapping datasets onto the extrema of the model function, whose quantity scales positively with parameter count. Departing fundamentally from iterative backpropagation, we introduce the Homogeneous Extremum Solver (HES), an analytical paradigm that determines network parameters by solving systems of homogeneous linear equations. This formulation yields general solutions encompassing traditional local optima, while offering a transparent mechanism to demystify and resolve vanishing and exploding gradients. Finally, we highlight the efficient isolation of optimal particular solutions from this general null space as a promising frontier for next-generation network optimization.
    
[^49]: 通过路径空间投影蒙特卡洛采样条件扩散过程

    Sampling conditioned diffusions via Pathspace Projected Monte Carlo

    [https://arxiv.org/abs/2506.15743](https://arxiv.org/abs/2506.15743)

    本文提出了一种路径空间投影蒙特卡洛算法，可在积分约束、端点约束和随机积分约束等一般条件下采样条件扩散过程，并推导出易于实现的约束流形局部几何显式公式。

    

    我们提出了一种在一般约束条件下（包括积分约束、端点约束和随机积分约束）对随机微分方程进行采样的算法。该算法是一种路径空间Metropolis校正流形采样方案，它在满足约束条件的实现子流形上对随机路径进行采样。本文的主要贡献是推导出了条件扩散过程约束流形局部几何的显式公式，这些公式易于实际实现。我们进一步通过一系列实际问题展示了该算法的可行性与效率，包括：对动态凝聚相变进行采样、对具有固定Lévy随机面积的随机游走施加条件、对高振幅波的随机非线性波动方程施加条件，以及对湍流管道流的随机偏微分方程模型在特定条件（原文在此处截断）下进行采样。

    arXiv:2506.15743v2 Announce Type: replace-cross  Abstract: We present an algorithm to sample stochastic differential equations conditioned on general constraints, including integral constraints, endpoint constraints, and stochastic integral constraints. The algorithm is a pathspace Metropolis-adjusted manifold sampling scheme, which samples stochastic paths on the submanifold of realizations that adhere to the conditioning constraint. The main contribution of the paper is to derive explicit formulas for the local geometry of the constraint manifold for a conditioned diffusion that is readily implementable. We further demonstrate the feasability and efficiency of the algorithm for practical problems by sampling a dynamical condensation phase transition, conditioning a random walk on a fixed Levy stochastic area, conditioning a stochastic nonlinear wave equation on high amplitude waves, and sampling a stochastic partial differential equation model of turbulent pipe flow conditioned on re
    
[^50]: 面向神经常微分方程的高效、精确且稳定的梯度

    Efficient, Accurate and Stable Gradients for Neural ODEs

    [https://arxiv.org/abs/2410.11648](https://arxiv.org/abs/2410.11648)

    本文提出了一类代数可逆的ODE求解器，在保证梯度精确、高阶且数值稳定的前提下，将Neural ODEs的训练时间缩短超过2倍、内存占用减少至少10倍，严格优于递归检查点等先前方法。

    

    训练神经常微分方程（Neural ODEs）需要通过ODE求解器进行反向传播。目前最先进的反向传播方法是递归检查点方法，它在重新计算与内存开销之间取得平衡。本文引入了一类代数可逆的ODE求解器，显著改善了递归检查点在时间和内存成本上的表现。所提出的可逆求解器能够计算精确梯度，具有高阶精度且数值稳定——严格优于先前的可逆架构。在科学建模和时间序列分类实验中，可逆求解器将训练时间缩短超过2倍，同时平均内存使用量比递归检查点少至少10倍。

    arXiv:2410.11648v3 Announce Type: replace  Abstract: Training Neural ODEs requires backpropagating through an ODE solve. The state-of-the-art backpropagation method is recursive checkpointing that balances recomputation with memory cost. Here, we introduce a class of algebraically reversible ODE solvers that significantly improve upon both the time and memory cost of recursive checkpointing. The reversible solvers presented calculate exact gradients, are high-order and numerically stable -- strictly improving on previous reversible architectures. On scientific modeling and time series classification experiments, reversible solvers reduce the training time by more than 2x while using at least 10x less memory on average than recursive checkpointing.
    
[^51]: 强化学习与交互式决策的基础

    Foundations of Reinforcement Learning and Interactive Decision Making

    [https://arxiv.org/abs/2312.16730](https://arxiv.org/abs/2312.16730)

    该专著在统一的统计框架下系统阐述了从多臂老虎机到基于函数逼近的强化学习的交互式决策算法设计与复杂度理论，并展示了如何将监督学习方法转化为决策算法、分析其性能以及判定问题的可解性。

    

    交互式决策是指在未知环境中学习采取良好行动的问题，即利用自身行动所产生的数据来持续改进，这一场景广泛存在于在线平台、机器人技术和医疗治疗等领域。本专著从统计学视角探讨交互式决策的算法设计与复杂度问题，在一个统一的框架内，从多臂老虎机逐步延伸至上下文老虎机、结构化老虎机，再到具有函数逼近的强化学习。书中特别关注函数逼近以及神经网络等灵活模型，并着重阐述监督学习与决策之间的联系：读者将学会如何将任意监督学习方法转化为决策算法、如何分析所得结果，以及如何判断给定问题能否通过少量交互求解。一个贯穿全文的统一主题是……

    arXiv:2312.16730v2 Announce Type: replace-cross  Abstract: Interactive decision making is the problem of learning to act well in an unknown environment, using the data that one's own actions generate to continuously improve, and arises in situations ranging from online platforms and robotics to medical treatments. This monograph gives a statistical perspective on algorithm design and complexity for interactive decision making, building from multi-armed bandits through contextual and structured bandits to reinforcement learning with function approximation within a single, unified framework. Special attention is paid to function approximation and flexible models such as neural networks, and to the connection between supervised learning and decision making: the reader will learn how to turn any supervised learning method into a decision making algorithm, how to analyze the result, and how to determine whether a given problem can be solved with few interactions.   A unifying theme is that 
    

