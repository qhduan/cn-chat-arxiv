# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Conformal Uncertainty Calibration for 3D Gaussian Splatting](https://arxiv.org/abs/2612.15426) | 该论文提出将保形预测作为统一框架，在图像空间中校准3D高斯泼溅的不确定性评分，为新视角提供具有分布无关覆盖保证的像素级预测集，并可应用于主动视角选择等下游任务。 |
| [^2] | [One-Step Feature Learning in Two-Layer Networks: Polynomial Features](https://arxiv.org/abs/2612.15423) | 该论文证明了一步梯度训练后的二层网络特征矩阵可精确分解为主体项加低秩多项式修正，并用统一的阈值指数 κ 刻画了多项式阶数、修正秩以及与 μP 参数化的对应边界。 |
| [^3] | [VFA: Variance-Feedback Accelerator](https://arxiv.org/abs/2612.14865) | 本文提出方差反馈加速器（VFA），一种即插即用的轻量级加速方法，利用网络各层权重方差的时间演化作为反馈信号来自适应调整学习率，可与SGD、Adam等现有优化器结合，在不替换优化算法的前提下加速训练并保持甚至提升预测性能。 |
| [^4] | [Model Averaging for Density-Convoluted Support Vector Machines](https://arxiv.org/abs/2612.14809) | 该论文提出了密度卷积支持向量机的模型平均框架（DCSVMMA），通过 l1 惩罚解路径筛选协变量构建嵌套的稀疏候选模型序列，并基于密度卷积合页损失的交叉验证准则选择数据驱动权重来组合模型，从而降低模型选择不确定性、提升预测性能。 |
| [^5] | [Posterior concentration for Poisson BCART models](https://arxiv.org/abs/2612.14787) | 本文研究泊松BCART模型，证明了经验L1半度量可用于构造合适的检验函数，并建立了固定设计与随机设计两种设定下后验集中性的充分条件。 |
| [^6] | [Variogram-based probabilistic forecast with mixed moving average fields](https://arxiv.org/abs/2612.14758) | 本文提出一种基于变差函数加权最小二乘估计的MMAF引导学习方法，利用混合移动平均场建模时空依赖性与因果结构，并通过PAC-Bayesian泛化界训练随机神经网络集成，实现2D和3D栅格数据的概率预测。 |
| [^7] | [Probabilistic Time-aligned Tensor Decomposition for Spike Count Data](https://arxiv.org/abs/2612.14558) | 该论文提出了一种基于概率模型的时间对齐张量分解方法（TTED），能够高效处理存在时间扭曲（如偏移、拉伸、压缩）的多试次神经尖峰计数数据，且无需手动选择变形函数，适用性更广。 |
| [^8] | [A Complete Characterization of Risk Functionals for Conformal Risk Control](https://arxiv.org/abs/2612.14483) | 本文给出了共形风险控制（CRC）有效的风险泛函的完全刻画——当且仅当风险泛函在损失分布混合下具有拟凸性时CRC才有效，该判据可在收集数据前检验，并统一了均值、分位数、熵风险测度和期望分位数等风险泛函的有效性保证。 |
| [^9] | [An Accelerated and Parallelized Algorithm for Generalized Piecewise-Constant Additive Models](https://arxiv.org/abs/2612.14468) | 本文提出了一种基于APPROX框架、利用Nesterov加速的并行算法来训练广义分段常数可加模型，将收敛迭代次数界限从O(1/ε)改进至O(1/√ε)，并支持多分量并行更新。 |
| [^10] | [Network Autoregression with Dynamic Connection Probabilities](https://arxiv.org/abs/2612.14466) | 该论文提出了一种动态网络自回归模型，利用归一化的条件连接概率构建网络响应项，通过潜空间模型刻画边的形成与消失，并采用条件似然加代入最小二乘的两步法进行参数估计，克服了传统模型对邻居等权处理且忽略连接随机波动的缺陷。 |
| [^11] | [Robust Monitoring of Changes in Sequential Bayesian Experimental Design with E-Values](https://arxiv.org/abs/2612.14449) | 提出了一种基于e值的假设检验方法，即使在模型误设和实验序列无界的情形下，也能稳健地检测序贯贝叶斯实验设计中数据生成过程的变化并保证第一类错误控制。 |
| [^12] | [Linear Regret for Oja's Algorithm under Oblivious Rank-One Rewards](https://arxiv.org/abs/2612.14446) | 该论文证明了 Garber 的猜想，即在奖励于初始化前就已固定的遗忘型设定下，Oja 在线主成分分析算法也会产生线性遗憾，并通过二维空间中的确定性奖励构造给出了严格的概率与期望意义下的下界。 |
| [^13] | [Minimax Optimal Coherent Imaging via Preconditioned Gradient Descent](https://arxiv.org/abs/2612.14341) | 本文提出一种预条件子计算代价低廉的预条件（投影）梯度下降算法，在含散斑噪声的相干成像模型中从任意初始化线性收敛，并达到极小极大最优的估计误差率。 |
| [^14] | [Adaptive Bayesian Learning of Linear Operators](https://arxiv.org/abs/2612.14302) | 本文提出一种贝叶斯方法学习Sobolev空间间的有界线性算子，通过多尺度分层先验自适应未知正则性并达到极小化极大最优的后验收缩率，从而将算子学习与贝叶斯非参数统计联系起来。 |
| [^15] | [Autoencoders with Learnable Activation Achieve Optimal Reconstruction on Nonlinear Manifolds](https://arxiv.org/abs/2612.14268) | 本文证明了采用两层神经网络作为可学习激活函数的瓶颈自编码器，通过分层训练可以从样本中学习非线性结构，在多项式曲线和球面等非线性流形数据上达到贝叶斯最优的去噪与重构性能。 |
| [^16] | [Regret, Regularization, and Inference: A Three-Dimensional Trade-off in Online Experimental Design](https://arxiv.org/abs/2612.14199) | 该论文首次刻画了带KL正则化的在线实验设计中遗憾、正则化强度与统计推断之间的三维权衡，通过鲁棒信息容量建立了策略对比估计误差的极小极大下界，并提出两种近乎达到该理论前沿的算法。 |
| [^17] | [Adaptive Ensemble Learning for Short-Panel Policy Evaluation: Evidence from Soda Taxes](https://arxiv.org/abs/2612.14175) | 提出“扰动交叉验证”（PCV）方法，通过对结果施加保持均值不变的扰动并多次重复验证比较来加权组合多个候选估计方法，从而在政策前数据极少的短面板情形下可靠评估政策效应，并据此发现旧金山含糖饮料税对成人肥胖无可检测影响。 |
| [^18] | [A unification of models related to the chain ladder](https://arxiv.org/abs/2612.14162) | 本文构建了一个由三个参数定义的超模型，将链梯法、Bornhuetter-Ferguson和Cape Cod等常用损失准备金模型统一为该超模型在不同参数选择下的衍生形式。 |
| [^19] | [Sanity in Gaussianity: Theoretical minimum for Gaussian process modeling](https://arxiv.org/abs/2612.14140) | 本笔记系统梳理了高斯过程建模的核心数学基础，重点阐明了权重空间与函数空间表述的等价性、核预测器的变分刻画以及后验不确定性与插值误差估计之间的联系。 |
| [^20] | [Which Way Does the Bias Go? The Implied Objectives of Reward-Dependent Sampling in RLVR](https://arxiv.org/abs/2612.14065) | 本文提出“隐含目标演算”框架，证明DAPO的动态补充策略并不改变相对prompt权重、固定规模估计器只能实现多项式prompt权重，并据此提出可实现更灵活目标的自适应stopped-sum估计器。 |
| [^21] | [High-Dimensional Marginal Behavior of Multivariate Laplace Distributions: Application to Independent Vector Analysis](https://arxiv.org/abs/2612.13999) | 本文比较了I型和II型多元拉普拉斯分布的边缘行为，证明I型在任意维度下均保持拉普拉斯边缘分布，而II型的边缘分布随维度增加逐渐趋于高斯分布，为独立向量分析等应用中的模型选择提供了理论依据。 |
| [^22] | [Law of Large Numbers and Central Limit Theorem for Trained Compositional Networks](https://arxiv.org/abs/2612.13817) | 该论文针对梯度流训练的随机初始化深度残差网络建立了适定的连续统训练动力学，并证明了定量大数定律（均方误差 $O(L^{-1})$）与泛函中心极限定理（$L^{-1/2}$ 尺度涨落），其极限涨落由耦合的前向—伴随—参数线性系统描述。 |
| [^23] | [Conditional optimal transport with mean-variance constraints](https://arxiv.org/abs/2612.13787) | 该论文将均值-方差约束引入条件最优传输框架，为无限深宽残差神经网络训练建立了约束 Wasserstein 梯度流理论，证明了非线性 Fokker–Planck 方程的适定性，并借助熵的强测地凸性得到全局 Polyak–Lojasiewicz 不等式，从而保证自由能向唯一极小值点指数收敛。 |
| [^24] | [Uncertain-Input Wiener-Laguerre Models](https://arxiv.org/abs/2612.13740) | 该论文提出了一种针对含噪声输入的非线性系统辨识的不确定性量化方法，通过将高斯过程后验传播至随机特征维纳-拉盖尔模型，获得闭式预测矩，并将不确定性分解为系数、输入、交互和残差四个组成部分。 |
| [^25] | [Certifiably Optimal D-Optimal Design via Submodular Branch-and-Bound](https://arxiv.org/abs/2612.12148) | 提出了一种基于次模性的精确分支定界框架，利用边际增益的加性代理上界，为多种广义约束（背包、分层配额等）下的D-最优实验设计问题提供可认证的最优解，并能量化贪心启发式算法的最优性差距。 |
| [^26] | [Library Design and Support Recovery in Sparse Symbolic Regression](https://arxiv.org/abs/2612.11976) | 该论文通过合成实验研究了符号回归中函数库设计对公式表示与系数识别的影响，发现预测残差小并不保证系数正确恢复，并分析了采样区间与多项式次数对近似效果的影响。 |
| [^27] | [Inference-Time Self-Aligned Drift for Few-Step Flow Matching](https://arxiv.org/abs/2612.11580) | 提出推理时自对齐漂移（SADrift）框架，通过速度历史漂移校正与基于精确局部OU转移、噪声尺度经模型响应校准的局部随机细化相结合，有效恢复少步流匹配采样中丢失的分布多样性。 |
| [^28] | [The Polyak-{\L}ojasiewicz Paper: A 10-Year Retrospective](https://arxiv.org/abs/2611.17745) | 本文是对引入Polyak-Łojasiewicz (PL)条件术语的论文的十年回顾，作者回顾了论文的起源、给出了AI辅助精炼的主定理版本，并讨论了对该工作的批评及相关扩展。 |
| [^29] | [Early Memory Selection for Balanced Adam](https://arxiv.org/abs/2610.08624) | 该论文提出一种通过短暂试点训练自动选择Adam共享记忆参数β的方法，利用三次记忆规则平衡采样波动与梯度平均延迟，在十一个视觉和语言任务上将平均相对验证差距降低40.7%以上。 |
| [^30] | [Adversarially Robust PAC Learning with Optimal VC Rates](https://arxiv.org/abs/2609.24260) | 本文确定了对抗鲁棒PAC学习在可实现与不可知两种设置下的最优样本复杂度，对VC维为 $d$ 的任意概念类分别给出了 $\mathcal{O}(d/\epsilon + \log(1/\delta)/\epsilon)$ 和 $\mathcal{O}(d/\epsilon^2 + \log(1/\delta)/\epsilon^2)$ 的紧致上界。 |
| [^31] | [DCRA: Diffusion-Conditioned Representation Alignment for Robust Time-Series Learning](https://arxiv.org/abs/2609.11997) | 该论文提出DCRA训练框架，将扩散前向过程重新用作结构化损坏调度器，并通过特征级一致性目标在噪声水平间对齐表示且保持类别判别结构，从而在噪声和分布偏移下学习鲁棒的时间序列表示，尤其适用于EEG和ECG等临床信号分析。 |
| [^32] | [Matched Queries for Curvature and Density at Branching Junctions](https://arxiv.org/abs/2609.01319) | 本文提出在两个噪声尺度下进行匹配得分查询并相减的方法，消去切向贡献后线性地暴露出包含分支曲率与对数密度斜率信息的项 G，并证明在已知各射线的切向方向与权重时，交汇点处全部 sD 个分支参数可被唯一识别。 |
| [^33] | [Do AI Forecast Ensembles Sample the Correct Conditional Distribution?](https://arxiv.org/abs/2608.08954) | 该研究首次系统检验了AI集合预报的联合采样正确性，发现扩散模型虽在边缘上技巧为正，但联合空间结构差于气候态抽样，并提出基于打乱置换的分解方法与变差函数分数来诊断能量分数无法察觉的这一结构性缺陷。 |
| [^34] | [On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems](https://arxiv.org/abs/2607.28080) | 该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。 |
| [^35] | [Conformalized Rate-Adaptive Sensing](https://arxiv.org/abs/2607.26887) | 该论文提出共形化速率自适应感知（CoRAS）方法，通过图像重建路径预测并共形校准目标停止时间，为每张图像自适应确定满足重建精度所需的采样或压缩速率，并提供了具有覆盖保证与采样率上界的理论保证。 |
| [^36] | [Temporal Causal Prior-Data Fitted Networks for Panel Data with Learned Reliability Signals](https://arxiv.org/abs/2606.20889) | 该论文提出TCPFN——一个在合成时序因果模型上预训练、可零样本直接应用于新面板数据而无需重新拟合的Transformer因果发现模型，并结合偏相关检验过滤边列表，其性能与Granger因果和PCMCI+等成熟基线方法相当，且运行时间增长更慢。 |
| [^37] | [Does Weight Decay Enhance Training Stability?](https://arxiv.org/abs/2605.16622) | 本文基于稳定边缘分析证明权重衰减能稳健地减缓渐进锐化，并揭示其稳定训练的机制依赖于架构——在CNN中阻尼稳定边缘振荡，而在MLP中引发锐度相变并稳定在远低于理论2/η边界的阈值。 |
| [^38] | [Why $\beta_1 = \beta_2$ Is Dynamically Special in Adam](https://arxiv.org/abs/2601.21739) | 本文揭示了Adam优化器中 $\beta_1 = \beta_2$ 在动力学上特殊的具体机制：连续时间极限下，归一化更新中与两个记忆时间差成正比的幅度滞后项恰好在两参数相等时消失，使得对角线区域成为结构上不存在失配诱发响应的唯一情形。 |
| [^39] | [Projection-based filtering in high dimensions via score-based diffusions](https://arxiv.org/abs/2510.23197) | 该论文的核心贡献是提出了一种基于分数匹配扩散模型的方法来估计观测值向低维流形的度量投影，从而在高维空间中实现对潜在信号的去噪与滤波。 |
| [^40] | [Inference on Variable Importance for Treatment Effect Heterogeneity: Shapley Values and Beyond](https://arxiv.org/abs/2510.18843) | 该论文基于函数值参数的半参数理论，提出了一个利用Shapley值评估异质性处理效应中变量重要性的推断框架，在使用机器学习算法时依然有效，并成功应用于传染病预防策略。 |
| [^41] | [A Collectivist, Economic Vision for AI](https://arxiv.org/abs/2507.06268) | 该论文提出人工智能的发展不应仅以人类个体认知为基准去追求更多数据和算力，而应在算法设计层面将经济与社会概念同计算与推理概念深度融合，正视智能的社会与文化根源。 |
| [^42] | [One-Shot Learning for k-SAT](https://arxiv.org/abs/2502.07135) | 本文研究了能否从单个满足赋值样本中高效学习 k-SAT 公式的温度参数 β 的问题，探讨并改进了单样本学习的可行性阈值条件。 |
| [^43] | [Marginal and Conditional Importance Measures from Machine Learning Models and Their Relationship with Conditional Average Treatment Effect](https://arxiv.org/abs/2501.16988) | 本文提出了基于真实条件期望函数的边际变量重要性度量（MVIM）和条件变量重要性度量（CVIM）两种模型无关的黑箱模型解释方法，通过偏差-方差分解分析了高相关预测变量下MVIM估计偏差的来源，并探讨了这些重要性度量与条件平均处理效应（CATE）之间的关系。 |
| [^44] | [Quantifying the effect of distribution shift on minimum norm interpolation](https://arxiv.org/abs/2406.13944) | 该论文首次刻画了训练阶段包含少量测试分布样本时，合并最小范数插值在协变量偏移和模型偏移下的偏差与方差，并揭示出低信噪比下增加数据总是有害、高信噪比下满足一定条件时迁移学习才有益的现象。 |
| [^45] | [Transfer Operators from Batches of Unpaired Points via Entropic Transport Kernels](https://arxiv.org/abs/2402.08425) | 本文提出了一种通过熵传输核从批次的未配对点估计随机变量$X$和$Y$的联合概率的方法，并在理论上证明了其收敛性质。 |

# 详细

[^1]: 3D高斯泼溅的保形不确定性校准

    Conformal Uncertainty Calibration for 3D Gaussian Splatting

    [https://arxiv.org/abs/2612.15426](https://arxiv.org/abs/2612.15426)

    该论文提出将保形预测作为统一框架，在图像空间中校准3D高斯泼溅的不确定性评分，为新视角提供具有分布无关覆盖保证的像素级预测集，并可应用于主动视角选择等下游任务。

    

    基于图像的三维重建本质上是一项具有歧义性的任务。真实的三维表示很少可用，且重建容易受到来自多种来源的错误和不确定性的影响，包括稀疏视角、遮挡和优化效应等。现有的不确定性方法提供了各种各样的评分，但通常是为特定的错误来源或下游应用而设计的。我们转而提出保形预测作为一种灵活且统一的方法，在预测图像空间（真实视图可用的空间）中校准这些评分。我们的方法适用于广泛的不确定性评分，并能为新视角生成具有有限样本、分布无关覆盖保证的像素级预测集。应用于3D高斯泼溅，我们通过校准的不确定性图以及主动视角选择、自由空间断言和风险控制等下游任务展示了该方法的实用性。

    arXiv:2612.15426v1 Announce Type: cross  Abstract: 3D reconstruction from images is a fundamentally ambiguous task. Ground-truth 3D representations are rarely available, and reconstructions are vulnerable to errors and uncertainties arising from multiple sources, including sparse views, occlusions, and optimization effects. Existing uncertainty methods provide a variety of scores, but are often designed around particular sources of error or downstream applications. We instead propose conformal prediction as a flexible and unifying approach for calibrating such scores in the predictive image space, where ground-truth views are available. Our approach accommodates a wide range of uncertainty scores and yields pixel-wise prediction sets for novel views with finite-sample, distribution-free coverage guarantees. Applied to 3D Gaussian Splatting, we demonstrate its use through calibrated uncertainty maps and downstream tasks such as active view selection, free-space assertion, and risk-contr
    
[^2]: 二层网络中的一步特征学习：多项式特征

    One-Step Feature Learning in Two-Layer Networks: Polynomial Features

    [https://arxiv.org/abs/2612.15423](https://arxiv.org/abs/2612.15423)

    该论文证明了一步梯度训练后的二层网络特征矩阵可精确分解为主体项加低秩多项式修正，并用统一的阈值指数 κ 刻画了多项式阶数、修正秩以及与 μP 参数化的对应边界。

    

    我们分析了二层网络在比例机制下经过一步带权重衰减的梯度更新后的特征矩阵，同时考虑了 NTK 标度和均值场标度两种情形，输入为高斯分布，其协方差具有各向异性的、可能病态的主体部分外加一个秩一尖峰。通过将激活函数替换为固定阶数的广义 Hermite 截断，我们利用 Wick 积将训练后的特征矩阵分解为一个主体项加上一个由低秩项组成的多项式，算子范数误差不超过 $o(\sqrt{n})$。该修正项由输入尖峰和低秩梯度方向的纯幂次与混合乘积构成，并附带一个常数偏移。单一的阈值指数 $\kappa$ 综合了网络标度、尖峰强度和步长，共同约束了多项式的阶数和修正项的秩，而 $\kappa = 0$ 的边界恰好对应于最大更新（$\mu$P）参数化。我们还表明，梯度步会使每个神经元的……（摘要在此处被截断）

    arXiv:2612.15423v1 Announce Type: cross  Abstract: We analyze the feature matrix of a two-layer network in the proportional regime after one gradient step with weight decay, under both NTK and mean-field scaling, for Gaussian inputs whose covariance has an anisotropic, possibly ill-conditioned bulk plus a rank-one spike. Replacing the activation by a fixed-degree generalized Hermite truncation, we use Wick products to decompose the trained feature matrix into a bulk term plus a polynomial of low-rank terms, up to $o(\sqrt{n})$ operator-norm error. This correction consists of pure powers and mixed products of the input spike and the low-rank gradient directions, together with a constant shift. A single threshold exponent $\kappa$ combining network scaling, spike strength, and step size bounds the polynomial degree and the rank of the correction, and the $\kappa = 0$ boundary corresponds to a maximal-update ($\mu$P) parametrization. We also show that the gradient step shifts each neuron'
    
[^3]: VFA：方差反馈加速器

    VFA: Variance-Feedback Accelerator

    [https://arxiv.org/abs/2612.14865](https://arxiv.org/abs/2612.14865)

    本文提出方差反馈加速器（VFA），一种即插即用的轻量级加速方法，利用网络各层权重方差的时间演化作为反馈信号来自适应调整学习率，可与SGD、Adam等现有优化器结合，在不替换优化算法的前提下加速训练并保持甚至提升预测性能。

    

    在保持预测性能的同时高效训练神经网络，仍然是深度学习中的一项根本性挑战。在本工作中，我们提出了方差反馈加速器（VFA），这是一种简单轻量的方法，旨在加速基于梯度的训练，而无需替换底层的优化算法。与修改优化器本身的常规方法不同，VFA 作为一种即插即用的加速器，可以与现有优化器（包括随机梯度下降（SGD）和 Adam）结合使用。所提出的方法利用网络各层权重方差随时间的演化作为反馈信号，在训练过程中自适应地调整学习率。通过将权重动态信息融入优化过程，VFA 旨在提高训练效率，同时保持甚至提升预测性能。我们在不同的回归和分类任务上进行了数值实验。

    arXiv:2612.14865v1 Announce Type: cross  Abstract: Training neural networks efficiently while maintaining predictive performance remains a fundamental challenge in deep learning. In this work, we propose the Variance-Feedback Accelerator (VFA), a simple and lightweight approach designed to accelerate gradient-based training without replacing the underlying optimization algorithm. Unlike conventional methods that modify the optimizer itself, VFA acts as a plug-in accelerator that can be combined with existing optimizers, including stochastic gradient descent (SGD) and Adam. The proposed approach uses the temporal evolution of weight variances across network layers as a feedback signal to adaptively adjust the learning rate during training. By incorporating information from weight dynamics into the optimization process, VFA aims to improve training efficiency while preserving or even enhancing predictive performance. We conduct numerical experiments across different regression and classi
    
[^4]: 密度卷积支持向量机的模型平均

    Model Averaging for Density-Convoluted Support Vector Machines

    [https://arxiv.org/abs/2612.14809](https://arxiv.org/abs/2612.14809)

    该论文提出了密度卷积支持向量机的模型平均框架（DCSVMMA），通过 l1 惩罚解路径筛选协变量构建嵌套的稀疏候选模型序列，并基于密度卷积合页损失的交叉验证准则选择数据驱动权重来组合模型，从而降低模型选择不确定性、提升预测性能。

    

    密度卷积支持向量机（DCSVM）用平滑的核卷积损失替代非平滑的合页损失，在保持强大分类性能的同时实现了高效优化。然而，作为一种单模型方法，其预测性能仍可能受到模型选择不确定性的影响。为解决这一问题，我们提出了密度卷积支持向量机的模型平均框架（DCSVMMA）。该方法利用 l1 惩罚的 DCSVM 的解路径对协变量进行筛选和排序，并据此构建一个嵌套的稀疏候选模型序列，随后通过最小化基于密度卷积合页损失的交叉验证准则来选择数据驱动的权重，对候选模型进行组合。由于该损失函数具有平滑性和二阶可微结构，所得的权重优化问题可以采用标准的平滑优化方法求解。

    arXiv:2612.14809v1 Announce Type: cross  Abstract: The density-convoluted support vector machine (DCSVM) replaces the non-smooth hinge loss with a smooth kernel-convoluted loss, facilitating efficient optimization while retaining strong classification performance. However, as a single-model approach, its predictive performance may still be affected by model selection uncertainty. To address this issue, we propose a model averaging framework for density-convoluted support vector machines (DCSVMMA). The solution path of an l1-penalized DCSVM is used to screen and rank covariates, based on which a nested sequence of sparse candidate models is constructed. The candidate models are then combined using data-driven weights selected by minimizing a cross-validation criterion based on the density-convoluted hinge loss. Due to the smoothness and the twice-differentiable structure of the loss function, the resulting weight optimization can be carried out using standard smooth optimization methods
    
[^5]: 泊松BCART模型的后验集中性

    Posterior concentration for Poisson BCART models

    [https://arxiv.org/abs/2612.14787](https://arxiv.org/abs/2612.14787)

    本文研究泊松BCART模型，证明了经验L1半度量可用于构造合适的检验函数，并建立了固定设计与随机设计两种设定下后验集中性的充分条件。

    

    检验-筛分（testing-and-sieve）方法是建立贝叶斯分类与回归树（BCART）和贝叶斯可加回归树（BART）模型后验集中率的基本工具。对于高斯模型，可以通过构造合适的检验函数来建立经验 $L_2$ 半度量下的后验集中性，这使得该半度量尤为实用。而对于其他模型（包括广义指数族模型），现有结果通常以 Hellinger 型半度量来表述，在不引入较强有界性假设的情况下，这类半度量难以转化为更直观的损失函数。本文研究泊松 BCART 模型，并证明经验 $L_1$ 半度量允许构造合适的检验函数用于后验集中性分析。我们在固定设计和随机设计两种设定下建立了后验集中的充分条件。对于随机设计设定，……

    arXiv:2612.14787v1 Announce Type: cross  Abstract: The testing-and-sieve approach is a fundamental tool for establishing posterior concentration rates in Bayesian classification and regression trees (BCART) and Bayesian additive regression trees (BART) models. For Gaussian models, posterior concentration under the empirical $L_2$ semimetric can be established via suitable test functions, making this semimetric particularly appealing. For other models, including generalized exponential-family models, existing results are typically formulated in terms of Hellinger-type semimetrics, which are difficult to be translated into more intuitive loss functions without strong boundedness assumptions. In this paper, we study Poisson BCART models and show that the empirical $L_1$ semimetric admits suitable test functions for posterior concentration analysis. We establish sufficient conditions for posterior concentration in both fixed-design and random-design settings. For the random-design setting,
    
[^6]: 基于变差函数的混合移动平均场概率预测

    Variogram-based probabilistic forecast with mixed moving average fields

    [https://arxiv.org/abs/2612.14758](https://arxiv.org/abs/2612.14758)

    本文提出一种基于变差函数加权最小二乘估计的MMAF引导学习方法，利用混合移动平均场建模时空依赖性与因果结构，并通过PAC-Bayesian泛化界训练随机神经网络集成，实现2D和3D栅格数据的概率预测。

    

    混合移动平均场（简称MMAF）是一个高度灵活的时空数据建模框架，并支撑了一种称为MMAF引导学习的新型概率预测方法的设计。该方法采用PAC-Bayesian泛化界，在假设MMAF为数据生成过程的前提下，利用从中提取的特定输入-输出对序列来训练随机前馈神经网络集成。这一假设使得学习算法中引入了场的时空依赖性（该依赖性无需指定数据分布即可进行分析）以及基于锥形ambit集的因果结构。由于该方法依赖于对这些量的估计，本文提出了一种新颖的基于变差函数的加权最小二乘估计器，从而使MMAF引导学习能够应用于2D和3D栅格数据集。渐近性质……

    arXiv:2612.14758v1 Announce Type: cross  Abstract: Mixed moving average fields (MMAF, in short) constitute a highly adaptable framework for modelling spatio-temporal data and underlie the design of a novel probabilistic forecast methodology called MMAF-guided learning. The latter employs a PAC-Bayesian generalisation bound to train an ensemble of stochastic feed-forward neural networks using a specific sequence of input-output pairs extracted under the assumption that an MMAF is the data-generating process. Such an assumption has as a consequence the introduction in the learning algorithm of the fields' spatio-temporal dependence, which can be analysed without specifying a data distribution, and of a causal structure based on a cone-shaped ambit set. Since the methodology relies on estimating these latter quantities, a novel variogram-based weighted least squares estimator is proposed to enable the application of MMAF-guided learning to 2D and 3D raster datasets. Asymptotic properties 
    
[^7]: 面向尖峰计数数据的概率性时间对齐张量分解

    Probabilistic Time-aligned Tensor Decomposition for Spike Count Data

    [https://arxiv.org/abs/2612.14558](https://arxiv.org/abs/2612.14558)

    该论文提出了一种基于概率模型的时间对齐张量分解方法（TTED），能够高效处理存在时间扭曲（如偏移、拉伸、压缩）的多试次神经尖峰计数数据，且无需手动选择变形函数，适用性更广。

    

    在神经科学中，实验通常在受控条件下进行多次重复试验，从而产生高维的尖峰计数数据集。一个核心挑战是分离并解释跨试次、时间和神经元的多种变异性来源。张量分解是一种广泛使用的框架，可通过低维表示来揭示这种变异性。然而，多试次神经数据常常表现出时间扭曲现象，如偏移、拉伸和压缩，这违背了标准张量模型的假设。最近的方法引入了参数化时间变形来将各试次对齐到共同的时间轮廓，但这些方法需要选择变形函数并进行复杂的拟合过程，限制了其更广泛的应用。在这项工作中，我们提出了一种高效的、概率性的时间对齐张量分解（TTED）模型，基于平滑高斯……（原文摘要在此处截断）

    arXiv:2612.14558v1 Announce Type: new  Abstract: In neuroscience, experiments are often conducted in repeated trials under controlled conditions, yielding high-dimensional spike count data sets. A central challenge is to disentangle and interpret the multiple sources of variability across trials, time, and neurons. Tensor decomposition is a widely used framework for uncovering such variability via a low-dimensional representation. However, multi-trial neural data often exhibit temporal distortions, such as shifts, stretches, and compressions, that violate the assumptions of standard tensor models. Recent approaches incorporate parametric time-warping to align the trials into a common temporal profile. Yet these methods require the selection of warping functions and a complex fitting procedure, limiting their broader applicability. In this work, we present an efficient, probabilistic \underline{T}ime-aligned \underline{Te}nsor \underline{D}ecomposition (\tted) model based on smooth Gaus
    
[^8]: 共形风险控制中风险泛函的完全刻画

    A Complete Characterization of Risk Functionals for Conformal Risk Control

    [https://arxiv.org/abs/2612.14483](https://arxiv.org/abs/2612.14483)

    本文给出了共形风险控制（CRC）有效的风险泛函的完全刻画——当且仅当风险泛函在损失分布混合下具有拟凸性时CRC才有效，该判据可在收集数据前检验，并统一了均值、分位数、熵风险测度和期望分位数等风险泛函的有效性保证。

    

    我们对使共形风险控制（CRC）有效的风险泛函给出了完全刻画。对于有界损失，采用单调且弱连续的风险泛函进行校准的CRC，对于每个可交换样本以及每个不小于零损失风险的风险上限均有效，当且仅当该风险泛函在损失分布的混合下是拟凸的。否则，无论校准样本多大，它在某些可交换数据上的某个风险上限处都会失效，而且所有在独立同分布数据上渐近不保守的规则也同样会失效。该判据统一了均值和分位数的保证，解决了更广泛一类风险泛函的有效性问题，并且仅取决于风险泛函本身，因此可以在收集数据之前进行检验。充分性仅需下半连续性即可成立，从而为分位数、熵风险测度和期望分位数提供了有效校准。在弱连续的相干风险测度中，精确……（摘要原文在此处截断）

    arXiv:2612.14483v1 Announce Type: cross  Abstract: We give a complete characterization of the risk functionals for which conformal risk control (CRC) is valid. For bounded losses, CRC calibrated with a monotone, weakly continuous risk functional is valid for every exchangeable sample and every risk limit at least the risk of zero loss if and only if the risk functional is quasi-convex under mixtures of loss distributions. Otherwise it fails at some risk limit on some exchangeable data, however large the calibration sample, and so does every rule that is asymptotically nonconservative on i.i.d. data. The criterion unifies the guarantees for the mean and quantiles, settles validity for a broader class of risk functionals and depends only on the risk functional, so it can be checked before collecting data. Sufficiency requires only lower semicontinuity, yielding valid calibration for quantiles, the entropic risk measure and expectiles. Among weakly continuous coherent risk measures, exact
    
[^9]: 广义分段常数可加模型的加速并行算法

    An Accelerated and Parallelized Algorithm for Generalized Piecewise-Constant Additive Models

    [https://arxiv.org/abs/2612.14468](https://arxiv.org/abs/2612.14468)

    本文提出了一种基于APPROX框架、利用Nesterov加速的并行算法来训练广义分段常数可加模型，将收敛迭代次数界限从O(1/ε)改进至O(1/√ε)，并支持多分量并行更新。

    

    广义分段常数可加模型（GPCAMs）将各分量的效应表示为分段常数函数，能够捕捉基于样条的模型难以处理的间断现象，同时适用于回归和分类任务。对于一般的光滑凸损失函数，回拟合（backfitting）每次更新一个分量，每次更新的成本取决于损失函数。在独立均匀块选择下，O(1/ε) 次块更新足以将期望目标函数间隙降至最多 ε。现有的并行替代方法缺乏显式的收敛速率，导致在这一般性设置下达到预定精度所需的时间无法被刻画。我们基于 APPROX（Fercoq 和 Richtárik，2015）开发了一种用于训练 GPCAMs 的并行算法，该算法利用 Nesterov 加速将迭代次数界限改进为 O(1/√ε)，同时并行更新多个分量。对于任何光滑凸损失，该算法……

    arXiv:2612.14468v1 Announce Type: cross  Abstract: Generalized piecewise-constant additive models (GPCAMs) represent component effects as piecewise-constant functions and can capture discontinuities that spline-based models struggle with, in both regression and classification. For general smooth convex losses, backfitting updates one component at a time, with the cost of each update depending on the loss. Under independent uniform block selection, $O(1/\epsilon)$ block updates suffice to reduce the expected objective gap to at most $\epsilon$. Existing parallel alternatives lack explicit convergence rates, leaving the time required to reach a prescribed accuracy uncharacterized in this general setting.   We develop a parallel algorithm for training GPCAMs based on APPROX (Fercoq and Richt\'{a}rik, 2015), which uses Nesterov's acceleration to improve the iteration bound to $O(1/\sqrt{\epsilon})$ while updating multiple components in parallel. For any smooth convex loss, the algorithm ut
    
[^10]: 具有动态连接概率的网络自回归模型

    Network Autoregression with Dynamic Connection Probabilities

    [https://arxiv.org/abs/2612.14466](https://arxiv.org/abs/2612.14466)

    该论文提出了一种动态网络自回归模型，利用归一化的条件连接概率构建网络响应项，通过潜空间模型刻画边的形成与消失，并采用条件似然加代入最小二乘的两步法进行参数估计，克服了传统模型对邻居等权处理且忽略连接随机波动的缺陷。

    

    建模不断演化的网络连接如何影响动态的节点级响应是一个重要的统计问题。网络自回归模型将节点的响应与其自身的历史以及其邻居的历史相关联。然而，对二值邻接矩阵元素进行归一化会给节点观测到的所有邻居赋予相同的权重，而不考虑连接强度的差异，并且该方法本身并不对观测连接中的随机波动进行建模。我们提出了一种动态网络自回归模型，该模型使用归一化的条件连接概率来构建网络响应项。通过一个潜空间模型，以独立的节点效应和潜位置来刻画边的形成与消失。我们提出了一种两步估计方法：先通过条件似然估计网络参数，然后通过代入最小二乘法估计回归参数。在适当条件下，我们建立了网络估计算法的收敛性以及平均和最大范数意义下的（摘要在此处截断）

    arXiv:2612.14466v1 Announce Type: cross  Abstract: Modeling how evolving network connections influence dynamic node-level responses is an important statistical problem. Network autoregressive models relate a node's response to its own past and those of its neighbors. However, normalizing binary adjacency entries assigns equal weights to a node's observed neighbors, regardless of connection strength, and does not itself model the random fluctuations in observed connections. We propose a dynamic network autoregressive model that uses normalized conditional connection probabilities to construct the network-response term. A latent space model specifies edge formation and dissolution through separate node effects and latent positions. A two-step procedure estimates the network parameters by conditional likelihood and then estimates the regression parameters by plug-in least squares. Under suitable conditions, we establish convergence of the network estimation algorithm and average and maxim
    
[^11]: 使用E值对序贯贝叶斯实验设计中数据生成过程变化的稳健监测

    Robust Monitoring of Changes in Sequential Bayesian Experimental Design with E-Values

    [https://arxiv.org/abs/2612.14449](https://arxiv.org/abs/2612.14449)

    提出了一种基于e值的假设检验方法，即使在模型误设和实验序列无界的情形下，也能稳健地检测序贯贝叶斯实验设计中数据生成过程的变化并保证第一类错误控制。

    

    在序贯贝叶斯实验设计（BED）中，实验者自适应地选择设计方案并收集数据，以了解潜在的数据生成过程（DGP）。然而，现有研究通常假设DGP的结构是已知的——例如属于某个已知的参数族——并且该结构在很长（甚至可能是无界的）实验序列中保持不变。我们提出了一种用于检测DGP变化的假设检验方法，其第一类错误控制不受模型误设的影响。通过利用自适应收集数据下随机化检验的最新研究成果，我们构造了一个有效的检验统计量并将其转换为e值。得益于e值的良好性质，即使在无界的实验序列中，我们也能轻松提供第一类错误保证。我们通过一个玩具示例演示了该假设检验方法，并实证研究了模型误设对检验功效的影响。

    arXiv:2612.14449v1 Announce Type: cross  Abstract: In Sequential BED, an experimenter adaptively selects designs and collects data to learn about the underlying data-generating process (DGP). However, it is typically assumed that the DGP structure is known---for instance, a known parametric family---and that it remains fixed over long, possibly unbounded sequences of experiments.   We propose a hypothesis test for detecting changes in the DGP whose type-I error control is not affected by model misspecification. By exploiting recent results in randomized testing for adaptively collected data, we construct a valid test-statistic and convert it into an e-value. Thanks to the properties of e-values, we can easily provide type-I error guarantees even with an unbounded sequence of experiments. We illustrate our hypothesis test with a toy example, also investigating empirically the effect of misspecification on the power of the test.
    
[^12]: 在遗忘型秩一奖励下 Oja 算法的线性遗憾

    Linear Regret for Oja's Algorithm under Oblivious Rank-One Rewards

    [https://arxiv.org/abs/2612.14446](https://arxiv.org/abs/2612.14446)

    该论文证明了 Garber 的猜想，即在奖励于初始化前就已固定的遗忘型设定下，Oja 在线主成分分析算法也会产生线性遗憾，并通过二维空间中的确定性奖励构造给出了严格的概率与期望意义下的下界。

    

    我们证明了 Garber 的猜想：即使奖励在算法初始化之前就已固定，用于在线主成分分析的 Oja 算法仍可能产生线性遗憾。对于每个时间范围 $T\ge4$ 以及为该范围选取的每个非负常数步长，我们在二维空间中构造了一个由有界秩一半正定奖励组成的确定性序列。在均匀初始化下，该序列以至少 $1/2$ 的概率产生至少 $cT$ 的遗憾，且期望遗憾至少为 $cT$，其中 $c>0$ 为普适常数。对于每个固定的正步长，一个周期性的奖励序列使得从任意初始方向出发都会渐近地产生线性遗憾。在小步长情形下，我们使用一个长度与步长成反比的回归循环：Oja 在每个循环中回到其初始直线，而某个固定方向平均每轮获得的收益始终多出一个常数，且该结论对所有小步长一致成立。此外，该构造还表明对于任意步长调度方式，算法同样会产生线性遗憾。

    arXiv:2612.14446v1 Announce Type: cross  Abstract: We prove Garber's conjecture that Oja's algorithm for online principal component analysis can incur linear regret even when the rewards are fixed before initialization. For each horizon $T\ge4$ and each nonnegative constant stepsize chosen for that horizon, we construct a deterministic sequence of bounded rank-one positive semidefinite rewards in dimension two. Under uniform initialization, this sequence gives regret at least $cT$ with probability at least $1/2$ and expected regret at least $cT$, for a universal $c>0$. For each fixed positive stepsize, a periodic sequence forces asymptotically linear regret from every initial direction. At small stepsizes we use a return cycle whose length grows inversely with the stepsize. Oja returns to its initial line on each cycle, while one fixed direction outgains it by a constant per round on average, uniformly over small stepsizes. The construction also yields linear regret for every schedule 
    
[^13]: 基于预条件梯度下降的极小极大最优相干成像

    Minimax Optimal Coherent Imaging via Preconditioned Gradient Descent

    [https://arxiv.org/abs/2612.14341](https://arxiv.org/abs/2612.14341)

    本文提出一种预条件子计算代价低廉的预条件（投影）梯度下降算法，在含散斑噪声的相干成像模型中从任意初始化线性收敛，并达到极小极大最优的估计误差率。

    

    我们研究了具有散斑噪声和（可能存在的）多次观测的相干成像模型中的信号估计问题，其中信号允许位于低维集合中。尽管Xing、Jana和Maleki最近证明约束最大似然估计器在一般情况下是极小极大最优的，但其非凸性留下了一个悬而未决的问题：统计极限能否通过某种实用的计算方法达到。在本文中，我们提出了带有计算代价低廉的预条件子的预条件（投影）梯度下降算法。在纵横比超过某个足够大常数的高瘦高斯感知矩阵，或纵横比低于某个足够小常数的扁平高斯矩阵条件下，我们的算法从任意初始化开始都能线性收敛，并达到极小极大最优的估计误差率。事实上，只要感知矩阵满足某些确定性条件，我们的结果即为有效。

    arXiv:2612.14341v1 Announce Type: cross  Abstract: We study the signal estimation problem in coherent imaging models with speckle noise and (possibly) multiple looks, where the signal is allowed to live in low-dimensional set. While it was recently shown by Xing, Jana, Maleki that the constrained maximum likelihood estimator is minimax optimal in general, its nonconvexity leaves open the question of whether the statistical limits can be attained by some practical computational procedure. In this paper, we propose preconditioned (projected) gradient descent algorithms with computationally cheap preconditioners. Under tall Gaussian sensing matrices with aspect ratios exceeding a large enough constant, or fat Gaussian matrices with aspect ratios below a small enough constant, our algorithms converge linearly from any initialization and attain the minimax optimal estimation error rates. In fact, our results are valid as long as the sensing matrices satisfy some deterministic conditions, pa
    
[^14]: 线性算子的自适应贝叶斯学习

    Adaptive Bayesian Learning of Linear Operators

    [https://arxiv.org/abs/2612.14302](https://arxiv.org/abs/2612.14302)

    本文提出一种贝叶斯方法学习Sobolev空间间的有界线性算子，通过多尺度分层先验自适应未知正则性并达到极小化极大最优的后验收缩率，从而将算子学习与贝叶斯非参数统计联系起来。

    

    本文从贝叶斯视角研究Sobolev空间之间有界线性算子的学习问题。我们首先在算子上的自然高斯先验下建立了后验收缩率，量化了先验与真实正则性不匹配所带来的影响。随后，我们构造了一个多尺度分层先验，其后验能够自适应于未知的正则性参数，并以极小化极大（minimax）最优速率进行收缩。这些速率是非参数回归中相应结果的双边类比，因此我们的成果有助于将算子学习与贝叶斯非参数统计这两个领域联系起来。

    arXiv:2612.14302v1 Announce Type: cross  Abstract: This paper studies the learning of bounded linear operators between Sobolev spaces from a Bayesian perspective. We first establish posterior contraction rates under a natural Gaussian prior on operators, quantifying the effect of prior--truth regularity mismatch. We then construct a multiscale hierarchical prior whose posterior adapts to unknown regularity parameters and contracts at the minimax rate. These rates are two-sided analogues of those in nonparametric regression, and our results therefore contribute to bringing together operator learning and Bayesian nonparametrics.
    
[^15]: 具有可学习激活函数的自编码器在非线性流形上实现最优重构

    Autoencoders with Learnable Activation Achieve Optimal Reconstruction on Nonlinear Manifolds

    [https://arxiv.org/abs/2612.14268](https://arxiv.org/abs/2612.14268)

    本文证明了采用两层神经网络作为可学习激活函数的瓶颈自编码器，通过分层训练可以从样本中学习非线性结构，在多项式曲线和球面等非线性流形数据上达到贝叶斯最优的去噪与重构性能。

    

    自编码器是非线性表示学习的基础框架，然而严格的分析往往表明，采用固定激活函数的浅层架构仍然强烈地表现出类PCA（主成分分析）的特性。我们研究确定性的瓶颈自编码器能否从样本中学习所需的非线性，并在低秩非线性数据上实现贝叶斯最优去噪。我们考虑对由高斯潜变量生成的多项式曲线以及嵌入在低维线性子空间中的球面进行去噪，并分析形如 $f_{B,\theta}(x)=B^\top g_{\theta}(B x)$ 的自编码器，其中潜变量链接函数 $g_{\theta}$ 是一个充当可学习激活函数族的两层神经网络。对于这两种模型，我们建立了相对于环境贝叶斯去噪器的高概率超额风险界。这是通过一种分层训练过程实现的：编码器仅需一次梯度步长即可近似恢复信号子空间，随后进行随机特征……

    arXiv:2612.14268v1 Announce Type: cross  Abstract: Autoencoders serve as a foundational framework for nonlinear representation learning, yet rigorous analyses often show that shallow architectures with fixed activations remain strongly PCA-like. We study whether a deterministic bottleneck autoencoder can instead learn the required nonlinearity from samples and achieve Bayes-optimal denoising on low-rank nonlinear data. We consider denoising on a polynomial curve generated by a Gaussian latent variable and on a sphere, both embedded in low-dimensional linear subspaces, analyzing an autoencoder $f_{B,\theta}(x)=B^\top g_{\theta}(B x)$ whose latent link $g_{\theta}$ is a two-layer neural network acting as a learnable activation family. For both models, we establish high-probability excess-risk bounds relative to the ambient Bayes denoiser. This is achieved via a layer-wise training procedure: a single encoder gradient step approximately recovers the signal subspace, followed by random-fea
    
[^16]: 遗憾、正则化与推断：在线实验设计中的三维权衡

    Regret, Regularization, and Inference: A Three-Dimensional Trade-off in Online Experimental Design

    [https://arxiv.org/abs/2612.14199](https://arxiv.org/abs/2612.14199)

    该论文首次刻画了带KL正则化的在线实验设计中遗憾、正则化强度与统计推断之间的三维权衡，通过鲁棒信息容量建立了策略对比估计误差的极小极大下界，并提出两种近乎达到该理论前沿的算法。

    

    我们研究了带KL正则化的在线实验设计问题，其中序贯决策需要在KL正则化遗憾最小化与策略对比的准确估计之间取得平衡。为了研究由此产生的遗憾、正则化强度与推断之间的三维权衡，我们构建了一个极小极大前沿，刻画了在给定KL正则化遗憾预算下可实现的最小策略对比估计误差。利用一个可计算的鲁棒信息容量，我们建立了该前沿的下界，并提出了两种算法——KL校准UCB（KL-Calibrated UCB）和离线KL校准UCB（Offline KL-Calibrated UCB），这两种算法在足够大的遗憾预算下达到了与下界几乎匹配的上界。

    arXiv:2612.14199v1 Announce Type: cross  Abstract: We study online experimental design with KL regularization, where sequential decisions need to balance KL-regularized regret minimization with accurate estimation of policy contrasts. To study the resulting three-dimensional trade-off among regret, regularization strength, and inference, we formulate a minimax frontier that characterizes the smallest achievable policy-contrast estimation error under a given KL-regularized regret budget. Using a computable robust information capacity, we establish a lower bound on this frontier and develop two algorithms, KL-Calibrated UCB and Offline KL-Calibrated UCB, that achieve nearly matching upper bounds for sufficiently large regret budgets.
    
[^17]: 面向短面板政策评估的自适应集成学习：来自汽水税的证据

    Adaptive Ensemble Learning for Short-Panel Policy Evaluation: Evidence from Soda Taxes

    [https://arxiv.org/abs/2612.14175](https://arxiv.org/abs/2612.14175)

    提出“扰动交叉验证”（PCV）方法，通过对结果施加保持均值不变的扰动并多次重复验证比较来加权组合多个候选估计方法，从而在政策前数据极少的短面板情形下可靠评估政策效应，并据此发现旧金山含糖饮料税对成人肥胖无可检测影响。

    

    评估一项地方政策时，往往需要在若干个合理的对照组估计方法中做出选择，而可用的政策实施前数据仅有几年——数据太少，无法通过交叉验证可靠地在这些方法之间进行取舍。我们提出了扰动交叉验证（PCV），该方法对结果变量施加保持均值不变的扰动，多次重复政策实施前的验证比较，并根据每个候选估计方法表现最优的频率对其加权。当某一个估计方法明显最优时，PCV 的表现与普通交叉验证类似；而当证据存在噪声时，PCV 会将多个估计方法组合起来。我们还给出了组合能够降低预测误差的条件。将 PCV 应用于旧金山 2018 年的含糖饮料税，我们发现该税对成人肥胖没有可检测到的影响：估计的税后差距很小，在统计上与未处理地理单位的差距无法区分，这与此前对同一政策的估计结果一致。

    arXiv:2612.14175v1 Announce Type: cross  Abstract: Evaluating a local policy often requires choosing among several plausible comparison-group estimators using only a few years of pre-treatment data -- too few for cross-validation to choose among them reliably. We propose perturbed cross-validation (PCV), which adds mean-preserving perturbations to the outcomes, repeats the pre-treatment validation comparison many times, and weights the candidate estimators by how often each one performs best. PCV behaves like ordinary cross-validation when a single estimator is clearly best and combines estimators when the evidence is noisy, and we give conditions under which combining lowers prediction error. Applying PCV to San Francisco's 2018 sugar-sweetened beverage tax, we find no detectable effect on adult obesity: the estimated post-tax gap is small and statistically indistinguishable from gaps in untreated geographic units, in line with prior estimates for the same policy.
    
[^18]: 链梯法相关模型的统一

    A unification of models related to the chain ladder

    [https://arxiv.org/abs/2612.14162](https://arxiv.org/abs/2612.14162)

    本文构建了一个由三个参数定义的超模型，将链梯法、Bornhuetter-Ferguson和Cape Cod等常用损失准备金模型统一为该超模型在不同参数选择下的衍生形式。

    

    链梯法是一种广泛使用的损失准备金模型。与它密切相关且同样广泛使用的还有Bornhuetter-Ferguson模型和Cape Cod模型。然而，这些模型之间的理论联系却十分匮乏。本文构建了一个由三个参数定义的超模型，该参数集的每一种选择都会生成一个衍生模型。上述所有模型均以衍生模型的形式出现，文献中的其他一些模型也是如此，此外还产生了一些文献中未曾出现但具有重要意义的模型。

    arXiv:2612.14162v1 Announce Type: cross  Abstract: The Chain Ladder is a widely used loss reserving model. Closely related to it, and also widely used, are the Bornhuetter-Ferguson and Cape Cod models. However, the theoretical linkages between these are scant. The present paper constructs a super-model defined by three parameters, whereby each selection of this parameter set generates a derivative model. The above-mentioned models all emerge as derivatives, as do some other models from the literature, and yet others that do not appear in the literature but are of interest.
    
[^19]: 高斯性中的理性：高斯过程建模的理论最小集

    Sanity in Gaussianity: Theoretical minimum for Gaussian process modeling

    [https://arxiv.org/abs/2612.14140](https://arxiv.org/abs/2612.14140)

    本笔记系统梳理了高斯过程建模的核心数学基础，重点阐明了权重空间与函数空间表述的等价性、核预测器的变分刻画以及后验不确定性与插值误差估计之间的联系。

    

    本笔记对高斯过程建模的数学基础进行了简明扼要的阐述，重点讨论了贝叶斯推断、变分表述、再生核希尔伯特空间与逼近理论之间的联系。文中特别关注权重空间与函数空间两种表述的等价性、基于核的预测器的变分刻画，以及后验不确定性与确定性插值误差估计之间的关系。其目的在于帮助读者形成对高斯过程建模连贯一致的数学理解。

    arXiv:2612.14140v1 Announce Type: cross  Abstract: These notes provide a concise treatment of the mathematical foundations of Gaussian process modeling, with an emphasis on the connections between Bayesian inference, variational formulations, reproducing kernel Hilbert spaces, and approximation theory. Particular attention is devoted to the equivalence of weight-space and function-space formulations, the variational characterization of kernel-based predictors, and the relationship between posterior uncertainty and deterministic interpolation error estimates. The aim is to facilitate a coherent mathematical understanding of Gaussian process modeling.
    
[^20]: 偏差走向何方？RLVR中奖励依赖采样的隐含目标

    Which Way Does the Bias Go? The Implied Objectives of Reward-Dependent Sampling in RLVR

    [https://arxiv.org/abs/2612.14065](https://arxiv.org/abs/2612.14065)

    本文提出“隐含目标演算”框架，证明DAPO的动态补充策略并不改变相对prompt权重、固定规模估计器只能实现多项式prompt权重，并据此提出可实现更灵活目标的自适应stopped-sum估计器。

    

    奖励依赖采样被广泛应用于基于可验证奖励的强化学习（RLVR）中，以避免产生无信息量的rollout组，但其隐含的目标往往并不清晰。本文引入了一种“隐含目标演算”，将采样过程和梯度估计器映射到其隐含的prompt级目标。在二元奖励和组均值中心化的条件下，我们证明DAPO中所使用的动态补充机制在全局缩放因子的意义上保持了底层估计器的相对prompt权重。尽管补充机制会更频繁地保留中等难度的prompt，但这一偏移恰好被被保留组的条件梯度所抵消。我们进一步证明，一大类固定规模的估计器只能实现多项式形式的prompt权重，从而排除了精确实现对数和log-odds目标的可能性。为克服这一局限，我们提出了stopped-sum——一种自适应估计器，它持续采样直到……

    arXiv:2612.14065v1 Announce Type: new  Abstract: Reward-dependent sampling is widely used in reinforcement learning with verifiable rewards to avoid uninformative rollout groups, yet its implied objective often remains unclear. In this paper, we introduce an implied-objective calculus that maps sampling procedures and gradient estimators to their implied prompt-level objectives. Under binary rewards and group-mean centering, we prove that dynamic refill, as used in DAPO, preserves the relative prompt weights of the underlying estimator up to a global scaling factor. Although refill retains prompts of intermediate difficulty more frequently, this shift is exactly offset by the conditional gradients of the retained groups. We further show that a broad class of fixed-size estimators can realize only polynomial prompt weights, ruling out exact realization of logarithmic and log-odds objectives. To overcome this limitation, we propose stopped-sum, an adaptive estimator that samples until bo
    
[^21]: 多元拉普拉斯分布的高维边缘行为：在独立向量分析中的应用

    High-Dimensional Marginal Behavior of Multivariate Laplace Distributions: Application to Independent Vector Analysis

    [https://arxiv.org/abs/2612.13999](https://arxiv.org/abs/2612.13999)

    本文比较了I型和II型多元拉普拉斯分布的边缘行为，证明I型在任意维度下均保持拉普拉斯边缘分布，而II型的边缘分布随维度增加逐渐趋于高斯分布，为独立向量分析等应用中的模型选择提供了理论依据。

    

    多元拉普拉斯分布（MLDs）在统计信号处理中被广泛用于建模相关的、非高斯和重尾的观测数据。在其不同的多元构造中，II型MLD因其简单的指数形式密度而尤为吸引人，这有利于建模和算法开发。然而，不同的被统称为MLD的构造可能表现出根本不同的统计特性，尤其是在高维情况下。在这项工作中，我们比较了两种常用的构造——I型和II型MLD，重点研究它们随维度变化的边缘行为。我们证明I型MLD无论维度如何都保持拉普拉斯边缘分布，而II型的边缘分布则随着维度的增加变得越来越接近高斯分布。我们对这一行为进行了理论刻画，并通过数值模拟进行了验证。

    arXiv:2612.13999v1 Announce Type: cross  Abstract: Multivariate Laplace distributions (MLDs) are widely used in statistical signal processing for modeling dependent, non-Gaussian, and heavy-tailed observations. Among their different multivariate constructions, the Type-II MLD is particularly attractive due to its simple exponential-form density, which facilitates modeling and algorithm development. However, different constructions all referred to as MLDs can exhibit fundamentally different statistical properties, particularly in high dimensions. In this work, we compare two commonly used constructions, referred to as Type-I and Type-II MLDs, with emphasis on their dimension-dependent marginal behavior. We show that the Type-I MLD retains Laplacian marginals independently of dimension, whereas the Type-II marginals become increasingly Gaussian-like and approach Gaussianity as the dimension increases. We theoretically characterize this behavior and validate it through numerical simulatio
    
[^22]: 已训练复合网络的大数定律与中心极限定理

    Law of Large Numbers and Central Limit Theorem for Trained Compositional Networks

    [https://arxiv.org/abs/2612.13817](https://arxiv.org/abs/2612.13817)

    该论文针对梯度流训练的随机初始化深度残差网络建立了适定的连续统训练动力学，并证明了定量大数定律（均方误差 $O(L^{-1})$）与泛函中心极限定理（$L^{-1/2}$ 尺度涨落），其极限涨落由耦合的前向—伴随—参数线性系统描述。

    

    我们研究了通过梯度流训练的随机初始化残差网络在大深度下的行为，其中每个残差块的状态和参数维度保持固定。在逆深度残差缩放以及相应的梯度流重缩放下，我们构造了一个自洽的连续统训练动力学，该动力学能够容纳依赖深度的初始化规律，并建立了其适定性。在适当的正则性假设下，我们证明了已训练的前向态和伴随态的定量大数定律，在任意固定的有限训练时间区间上，均方误差为 $O(L^{-1})$ 阶，其中 $L$ 为网络深度。我们进一步在训练时间与深度上联合建立了相应涨落在 $L^{-1/2}$ 尺度下的泛函中心极限定理。极限涨落由一个以中心化高斯场驱动的耦合线性前向—伴随—参数系统刻画。

    arXiv:2612.13817v1 Announce Type: cross  Abstract: We study the large-depth behavior of randomly initialized residual networks trained by gradient flow, with the state and parameter dimensions of each residual block kept fixed. Under inverse-depth residual scaling and a corresponding rescaling of the gradient flow, we formulate a self-consistent continuum training dynamics that accommodates depth-dependent initialization laws and establish its well-posedness. Under suitable regularity assumptions, we prove a quantitative law of large numbers for the trained forward and adjoint states, with mean-square errors of order $O(L^{-1})$ over any fixed finite training-time interval, where $L$ is the network depth. We further establish a functional central limit theorem for the corresponding fluctuations at the scale $L^{-1/2}$, jointly in training time and depth. The limiting fluctuations are characterized by a coupled linear forward--adjoint--parameter system driven by a centered Gaussian fiel
    
[^23]: 带均值-方差约束的条件最优传输

    Conditional optimal transport with mean-variance constraints

    [https://arxiv.org/abs/2612.13787](https://arxiv.org/abs/2612.13787)

    该论文将均值-方差约束引入条件最优传输框架，为无限深宽残差神经网络训练建立了约束 Wasserstein 梯度流理论，证明了非线性 Fokker–Planck 方程的适定性，并借助熵的强测地凸性得到全局 Polyak–Lojasiewicz 不等式，从而保证自由能向唯一极小值点指数收敛。

    

    我们为训练由平均场神经常微分方程所表示的无限深、无限宽残差神经网络，开发了一个受限的条件 Wasserstein 梯度流框架。受深度学习中参数归一化的启发，我们将 Carlen 和 Gangbo 提出的均值-方差约束纳入条件最优传输框架，并研究所产生的内在几何结构。我们推导出相应的非线性 Fokker–Planck 方程并证明其适定性。我们建立了链式法则，刻画了自由能的下降局部斜率，并将解识别为受约束的 Wasserstein 梯度流。利用熵在矩约束下的强测地凸性，我们得到了一个全局 Polyak–Lojasiewicz 不等式，并在一个定量条件下证明了自由能向其唯一极小值点的指数收敛。最后，我们对三个典型例子验证了我们的假设条件。

    arXiv:2612.13787v1 Announce Type: cross  Abstract: We develop a constrained conditional Wasserstein gradient flow framework for training infinitely deep and wide residual neural networks, represented by mean-field neural ordinary differential equations. Motivated by parameter normalization in deep learning, we incorporate the mean-variance constraints of Carlen and Gangbo into the conditional optimal transport framework and study the resulting intrinsic geometry. We derive the associated nonlinear Fokker--Planck equation and prove its well-posedness. We establish chain rules, characterize the descending local slope of the free energy, and identify the solutions as constrained Wasserstein gradient flows. Exploiting the strong geodesic convexity of entropy under the moment constraints, we obtain a global Polyak--Lojasiewicz inequality and prove exponential convergence to the unique minimizer of the free energy under a quantitative condition. Finally, we verify our assumptions for three n
    
[^24]: 含不确定输入的维纳-拉盖尔模型

    Uncertain-Input Wiener-Laguerre Models

    [https://arxiv.org/abs/2612.13740](https://arxiv.org/abs/2612.13740)

    该论文提出了一种针对含噪声输入的非线性系统辨识的不确定性量化方法，通过将高斯过程后验传播至随机特征维纳-拉盖尔模型，获得闭式预测矩，并将不确定性分解为系数、输入、交互和残差四个组成部分。

    

    我们研究针对含噪声输入的非线性系统辨识中的预测不确定性量化问题。方法上，将潜变量输入的高斯过程后验传播至一个具有随机特征非线性和贝叶斯线性读出层的维纳-拉盖尔模型。由此得到的特征矩提供了闭式（closed-form）的预测矩，并能将不确定性分解为系数项、输入项、交互项和残差项四个部分。在维纳、哈默斯坦以及并联维纳-哈默斯坦系统上的数值实验表明，即使在存在结构性模型失配的情况下，该方法也能对预测均值和方差实现准确估计。

    arXiv:2612.13740v1 Announce Type: cross  Abstract: We study predictive uncertainty quantification for nonlinear system identification with noisy inputs. A Gaussian- process posterior for the latent input is propagated through a Wiener-Laguerre model with a random-feature nonlinearity and Bayesian linear readout. The resulting feature moments provide closed-form predictive moments and a decomposition of uncertainty into coefficient, input, interaction, and residual terms. Numerical experiments on Wiener, Hammerstein, and parallel Wiener-Hammerstein systems show accurate estimation of both predictive mean and variance, including under structural model mismatch.
    
[^25]: 通过次模分支定界实现可认证最优的D-最优设计

    Certifiably Optimal D-Optimal Design via Submodular Branch-and-Bound

    [https://arxiv.org/abs/2612.12148](https://arxiv.org/abs/2612.12148)

    提出了一种基于次模性的精确分支定界框架，利用边际增益的加性代理上界，为多种广义约束（背包、分层配额等）下的D-最优实验设计问题提供可认证的最优解，并能量化贪心启发式算法的最优性差距。

    

    D-最优性准则，即最大化Fisher信息的对数行列式，是实验设计中的常见目标。由于目标函数是单调且次模的，贪心启发式算法在基数约束下通常表现良好。然而，实际中的数据采集问题往往涉及各种推广情形（例如异构成本、分层配额、固定采集成本以及最差群体目标），这些推广削弱了贪心启发式的理论保证，这促使我们量化其最优性差距。我们提出了一个精确的分支定界框架来处理这些一般化的变体。在每个分支定界节点上，次模性通过边际增益的加性代理函数为每一种补全方案提供上界。最大化该代理函数可为基数、背包和分区拟阵等约束给出闭式界，并可扩展至非单调成本和最大最小目标。该加性界的计算...

    arXiv:2612.12148v1 Announce Type: cross  Abstract: The D-optimality criterion, i.e., maximizing the log-determinant of Fisher information, is a common objective in experimental design. Because the objective function is monotone and submodular, the greedy heuristic usually performs well under a cardinality constraint. However, acquisition problems in practice often involve generalizations (e.g., heterogeneous costs, per-stratum quotas, fixed acquisition costs, and worst-group objectives) that weaken the greedy heuristic's guarantees, which motivates us to quantify its optimality gap. We propose an exact branch-and-bound framework that tackles these general variants. At each branch-and-bound node, submodularity upper-bounds every completion by an additive surrogate of marginal gains. Maximizing this surrogate then gives closed-form bounds for cardinality, knapsack, and partition-matroid constraints and extends to non-monotone cost and maximin objectives. Computing the additive bound is a
    
[^26]: 稀疏符号回归中的函数库设计与支持恢复

    Library Design and Support Recovery in Sparse Symbolic Regression

    [https://arxiv.org/abs/2612.11976](https://arxiv.org/abs/2612.11976)

    该论文通过合成实验研究了符号回归中函数库设计对公式表示与系数识别的影响，发现预测残差小并不保证系数正确恢复，并分析了采样区间与多项式次数对近似效果的影响。

    

    符号回归是一种发展成熟的机器学习方法，能够从数据中发现可解释的数学表达式。通常（但并非总是），这种学习是在一个固定的函数库中进行的。因此，函数库决定了哪些公式可以被表示，以及其系数识别的难易程度。我们通过合成实验来考察这种依赖关系，实验范围涵盖多项式函数、指数函数、三角函数复合，以及基于模板的距离公式、二次求根公式和卡尔达诺公式的恢复。这些实验涉及对标准数值优化技术的比较，同时也有助于阐明预测误差和支持恢复问题。我们发现，当设计矩阵欠定或其列近似线性相关时，较小的预测残差可能与错误的系数共存。我们还详细说明了采样区间和多项式次数如何影响近似……

    arXiv:2612.11976v1 Announce Type: cross  Abstract: Symbolic regression is a well-developed type of machine learning that enables us to discover interpretable mathematical expressions from data. Typically, but not always, one performs this learning within a fixed function library. Thus, the library determines which formulas can be represented and how difficult their coefficients are to identify. We examine this dependence through synthetic experiments that range from polynomial and exponential functions to trigonometric compositions and template-guided recovery of the distance, quadratic, and Cardano formulas. These experiments involve comparisons of standard numerical optimization techniques and also help to elucidate prediction error and support recovery. We find that small prediction residuals can coexist with incorrect coefficients when the design matrix is underdetermined or its columns are nearly dependent. We also detail how sampling intervals and polynomial degrees impact approx
    
[^27]: 面向少步流匹配的推理时自对齐漂移方法

    Inference-Time Self-Aligned Drift for Few-Step Flow Matching

    [https://arxiv.org/abs/2612.11580](https://arxiv.org/abs/2612.11580)

    提出推理时自对齐漂移（SADrift）框架，通过速度历史漂移校正与基于精确局部OU转移、噪声尺度经模型响应校准的局部随机细化相结合，有效恢复少步流匹配采样中丢失的分布多样性。

    

    流匹配通过确定性传输为连续时间生成建模提供了一种高效的表述方式。然而，当采样被压缩至仅几步时，粗糙的常微分方程（ODE）推理会抑制生成分布中的多样性。随机微分方程（SDE）采样提供了随机波动的来源，但简单地向粗糙的更新中添加各向同性噪声通常无法恢复丢失的协方差。为了改进少步生成，我们提出了自对齐漂移，这是一种推理时框架，它将速度历史漂移校正与局部随机细化相结合。具体而言，SADrift 由当前速度与过去预测的移动平均之间的差异来构建漂移项，并通过精确的局部 Ornstein–Uhlenbeck 转移将其与高斯波动相融合，其噪声尺度根据模型对……（原文在此处截断）的响应进行校准。

    arXiv:2612.11580v1 Announce Type: new  Abstract: Flow Matching (FM) provides an efficient formulation for continuous-time generative modeling through deterministic transport. However, coarse ordinary differential equation (ODE) inference can suppress variation in the generated distribution when sampling is reduced to only a few steps. Stochastic differential equation (SDE) sampling offers a source of random fluctuations, but simply adding isotropic noise to a coarse update cannot generally restore the lost covariance. To improve few-step generation, we propose Self-Aligned Drift (SADrift), an inference-time framework that combines a velocity-history drift correction with local stochastic refinement. Specifically, SADrift forms the drift from the difference between the current velocity and a moving average of past predictions, and integrates it with Gaussian fluctuations through an exact local Ornstein--Uhlenbeck transition whose noise scale is calibrated from the model's response to pr
    
[^28]: Polyak-Łojasiewicz 论文：十年回顾

    The Polyak-{\L}ojasiewicz Paper: A 10-Year Retrospective

    [https://arxiv.org/abs/2611.17745](https://arxiv.org/abs/2611.17745)

    本文是对引入Polyak-Łojasiewicz (PL)条件术语的论文的十年回顾，作者回顾了论文的起源、给出了AI辅助精炼的主定理版本，并讨论了对该工作的批评及相关扩展。

    

    2016年，我们撰写了一篇论文，为一个古老的想法引入了“Polyak-Łojasiewicz (PL) 条件”这一术语，当时并不确定读者会有何反应。这篇论文最终产生了超出我们预期的影响，我们感到惊讶并十分荣幸能获得2026年PKDD ECML时间检验奖。凭借10年后的后见之明，本文对PL条件进行了一次非正式且坦率的回顾。我们回顾了这篇论文的起源，给出了借助AI辅助精炼的主定理版本，审视了针对该工作的批评，并讨论了各种相关的想法与扩展。

    arXiv:2611.17745v1 Announce Type: cross  Abstract: In 2016, we wrote a paper introducing the phrase "Polyak-Lojasiewicz (PL) condition" for an old idea, unsure of how readers would react. The paper ultimately had a larger impact than we expected, and we are surprised and honoured to receive the 2026 PKDD ECML Test of Time Award. With 10 years of hindsight, this note offers an informal and candid retrospective on the PL condition. We take a look back at the origins of the paper, give an AI-assisted refined version of the main theorem, review criticisms of the work, and discuss a variety of related ideas and extensions.
    
[^29]: 面向平衡Adam的早期记忆选择方法

    Early Memory Selection for Balanced Adam

    [https://arxiv.org/abs/2610.08624](https://arxiv.org/abs/2610.08624)

    该论文提出一种通过短暂试点训练自动选择Adam共享记忆参数β的方法，利用三次记忆规则平衡采样波动与梯度平均延迟，在十一个视觉和语言任务上将平均相对验证差距降低40.7%以上。

    

    我们提出了一种通过短暂的试点训练来选择Adam中共享记忆参数 $\beta_1=\beta_2=\beta$ 的方法。所选的 $\beta$ 在随后的完整训练过程中保持固定。通过对Adam归一化方向的局部建模，我们平衡了采样波动性与平均历史梯度所引入的延迟。这种平衡导出了一个三次记忆规则，其两个系数通过在少数试点检查点处的梯度探测来估计。该估计器联合使用分子和分母，从而保留了两者的协方差。在200步更新的试点训练中，于四个检查点各使用十六个探测梯度，在与随机种子匹配的回溯评估中，该方法在十一个视觉和语言工作负载上相比共享 $\beta=0.95$ 的网格代表值，将平均相对验证差距降低了40.7%，最差四分之一平均差距降低了44.3%。其平均差距还比从全部十一个工作负载中选出的最佳常数 $\beta$ 低32.3%。

    arXiv:2610.08624v1 Announce Type: cross  Abstract: We propose a method for choosing the shared memory parameter $\beta_1=\beta_2=\beta$ in Adam from a short pilot training. The selected $\beta$ remains fixed during the subsequent full training. A local model of Adam's normalized direction balances sampling variability against the delay introduced by averaging past gradients. This balance gives a cubic memory rule, whose two coefficients are estimated from gradient probes at a few pilot checkpoints. The estimator uses the numerator and denominator jointly, preserving their covariance. With a 200-update pilot and sixteen probe gradients at each of four checkpoints, a seed-matched retrospective evaluation on eleven vision and language workloads reduces mean relative validation gap by 40.7% and worst-quarter mean gap by 44.3% against the grid representative of shared $\beta=0.95$. The mean gap is also 32.3% lower than that of the best constant $\beta$ chosen across all eleven workloads.
    
[^30]: 具有最优VC速率的对抗鲁棒PAC学习

    Adversarially Robust PAC Learning with Optimal VC Rates

    [https://arxiv.org/abs/2609.24260](https://arxiv.org/abs/2609.24260)

    本文确定了对抗鲁棒PAC学习在可实现与不可知两种设置下的最优样本复杂度，对VC维为 $d$ 的任意概念类分别给出了 $\mathcal{O}(d/\epsilon + \log(1/\delta)/\epsilon)$ 和 $\mathcal{O}(d/\epsilon^2 + \log(1/\delta)/\epsilon^2)$ 的紧致上界。

    

    我们研究对抗鲁棒PAC学习问题。在该框架中，学习器如同经典PAC学习一样，观测来自未知分布 $\mathcal{X} \times \{0,1\}$ 上的独立样本。然而，在给定一个学习器已知的扰动映射 $\mathcal{U}: \mathcal{X} \to 2^{\mathcal{X}}$ 的情况下，目标是以高概率输出一个预测器，使其能够对来自同一底层分布的大多数未来样本 $(x,y)$ 的每一个扰动 $z \in \mathcal{U}(x)$ 都进行正确分类。我们确定了该问题在可实现和不可知两种设置下的最优的与 $\mathcal{U}$ 无关的样本复杂度。更具体地说，对于每个VC维数为 $d$ 的概念类 $\mathcal{H}$，我们证明了可实现设置下的上界为 $\mathcal{O}(d/\epsilon + \log(1/\delta)/\epsilon)$，不可知设置下的上界为 $\mathcal{O}(d/\epsilon^2 + \log(1/\delta)/\epsilon^2)$（摘要原文在此处截断）。

    arXiv:2609.24260v1 Announce Type: cross  Abstract: We study the problem of \emph{adversarially robust} PAC learning. In this framework, the learner observes independent samples from an unknown distribution over $\mathcal{X} \times \{0,1\}$, as in classical PAC learning. However, given a perturbation map $\mathcal{U} : \mathcal{X} \to 2^{\mathcal{X}}$ known to the learner, the goal is to output, with high probability, a predictor that correctly classifies \emph{every} perturbation $z \in \mathcal{U}(x)$ of most future examples $(x,y)$ drawn from the same underlying distribution.   We determine the \emph{optimal} $\mathcal{U}$-independent sample complexity of this problem in both the realizable and agnostic settings. More specifically, for every concept class $\mathcal{H}$ of $\operatorname{VC}$ dimension $d$, we prove upper bounds of $\mathcal{O} \big( d/\epsilon + \log(1/\delta)/\epsilon \big)$ in the realizable setting and $\mathcal{O} \big( d/\epsilon^2 + \log(1/\delta)/\epsilon^2 \b
    
[^31]: DCRA：面向鲁棒时间序列学习的扩散条件化表示对齐

    DCRA: Diffusion-Conditioned Representation Alignment for Robust Time-Series Learning

    [https://arxiv.org/abs/2609.11997](https://arxiv.org/abs/2609.11997)

    该论文提出DCRA训练框架，将扩散前向过程重新用作结构化损坏调度器，并通过特征级一致性目标在噪声水平间对齐表示且保持类别判别结构，从而在噪声和分布偏移下学习鲁棒的时间序列表示，尤其适用于EEG和ECG等临床信号分析。

    

    arXiv:2609.11997v1 公告类型：新论文 摘要：在噪声和分布偏移条件下学习时间序列信号的鲁棒表示仍然具有挑战性，尤其是在脑电图（EEG）和心电图（ECG）分析等临床应用中。我们提出了扩散条件化表示对齐（DCRA），这是一种训练框架，它将前向扩散过程重新用作表示学习的结构化损坏调度器。与依赖独立采样扰动的传统数据增强和基于一致性的方法不同，DCRA通过扩散前向过程引入了结构化的损坏轨迹，从而实现了跨噪声水平的连续且可控的表示演化。我们引入了一个特征级一致性目标，在保持类别判别结构的同时跨噪声水平对齐表示。这一机制促进了保持结构的一致性，从而实现平滑且具有语义……

    arXiv:2609.11997v1 Announce Type: new  Abstract: Learning robust representations for time-series signals under noise and distribution shifts remains challenging, especially in clinical applications such as electroencephalogram (EEG) and electrocardiogram (ECG) analysis. We propose Diffusion-Conditioned Representation Alignment (DCRA), a training framework that repurposes the forward diffusion process as a structured corruption scheduler for representation learning. Different from conventional augmentation and consistency-based methods that rely on independently sampled perturbations, DCRA introduces a structured corruption trajectory via the diffusion forward process, which enables continuous and controlled representation evolution across noise levels. We introduce a feature-level consistency objective that aligns representations across noise levels while preserving class-discriminative structure. This mechanism promotes structure-preserving consistency, which enables smooth and semant
    
[^32]: 分支交汇点处用于曲率与密度恢复的匹配查询

    Matched Queries for Curvature and Density at Branching Junctions

    [https://arxiv.org/abs/2609.01319](https://arxiv.org/abs/2609.01319)

    本文提出在两个噪声尺度下进行匹配得分查询并相减的方法，消去切向贡献后线性地暴露出包含分支曲率与对数密度斜率信息的项 G，并证明在已知各射线的切向方向与权重时，交汇点处全部 sD 个分支参数可被唯一识别。

    

    在一个交汇点处，得分场可以揭示出带权重的切向射线，然而这些一阶量并不能确定各条分支如何弯曲，也不能确定其密度在远离中心处如何变化。恢复这些缺失信息对于描述超越单点的局部延续是必要的，但有限的观测必须在允许估计中心存在误差的情况下，分离出各分支的二阶效应。我们利用在噪声尺度 σ 和 λσ 下的匹配得分查询来解决这一逆问题。对于 ℝ^D 中由 C^{2,α} 半分支构成的有限并集，归一化得分具有展开式 F_σ = F_0 + σG + O(σ^{1+α})。通过匹配相减可消去切向贡献并暴露出 G，它线性地依赖于各分支的曲率和对数密度斜率。在给定不同射线上的切向方向与权重的前提下，G 能唯一确定全部 sD 个分支参数，并且 sD 个标量分量观测足以实现这一恢复（摘要在此处被截断）。

    arXiv:2609.01319v1 Announce Type: new  Abstract: At a junction, a score field can reveal weighted tangent rays, yet these first-order quantities do not determine how individual branches bend or how their densities change away from the center. Recovering this missing information is necessary for describing local continuation beyond a single point, but finite observations must separate branchwise second-order effects while allowing error in the estimated center. We address this inverse problem using matched score queries at noise scales $\sigma$ and $\lambda\sigma$. For a finite union of $C^{2,\alpha}$ half-branches in $\mathbb{R}^D$, the normalized score has the expansion $F_\sigma=F_0+\sigma G+O(\sigma^{1+\alpha})$. Matched subtraction cancels the tangent contribution and exposes $G$, which depends linearly on branchwise curvature and log-density slope. Given tangent directions and weights on distinct rays, $G$ uniquely identifies all $sD$ branch parameters, and $sD$ scalar component o
    
[^33]: AI预报集合是否采样了正确的条件分布？

    Do AI Forecast Ensembles Sample the Correct Conditional Distribution?

    [https://arxiv.org/abs/2608.08954](https://arxiv.org/abs/2608.08954)

    该研究首次系统检验了AI集合预报的联合采样正确性，发现扩散模型虽在边缘上技巧为正，但联合空间结构差于气候态抽样，并提出基于打乱置换的分解方法与变差函数分数来诊断能量分数无法察觉的这一结构性缺陷。

    

    集合预报旨在对结果的条件分布进行采样；然而AI预报集合在联合意义上是否正确地做到了这一点，很大程度上尚未得到检验。我们训练了一个扩散模型，用于美国东海岸八个验潮站的概率性次季节沿海海平面预报，其中海平面数据来自再分析资料，结果发现边缘预报质量与联合预报质量相互脱节：在边缘意义上，每个站点和每个预报时效均具有正技巧，但其联合空间结构却比气候态抽样更差。基于打乱（shuffle）的置换分解方法揭示，这一失败在能量分数下不可见，但可被变差函数分数检测到。跨越0.7至170等效年的Lorenz-96实验表明，无论训练数据量大小，这一差距始终存在，并且可由线性基线模型复现，这表明所学分布存在结构性缺陷。动力学集合预报未能复现这一失败，而确定性仿真器（摘要在此处截断）

    arXiv:2608.08954v2 Announce Type: replace-cross  Abstract: Ensemble forecasting aims to sample the conditional distribution of outcomes; whether AI forecast ensembles do this correctly in a joint sense remains largely untested. We train a diffusion model for probabilistic subseasonal coastal sea level forecasts at eight US East Coast tide gauge stations, with sea level derived from reanalysis, and find that marginal and joint forecast quality decouple: positive skill at every station and lead time marginally, while joint spatial structure is worse than climatological draws. A shuffle-based permutation decomposition reveals this failure is invisible to the energy score but detected by the variogram score. Lorenz-96 experiments across 0.7-170 equivalent years show the gap persists regardless of training volume and is reproduced by a linear baseline, indicating structural inadequacy of the learned distribution. A dynamical ensemble does not replicate the failure while a deterministic emul
    
[^34]: 关于回归类问题中相关特征子集与子空间的联合同步学习

    On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems

    [https://arxiv.org/abs/2607.28080](https://arxiv.org/abs/2607.28080)

    该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。

    

    计算或内存中的二次成本限制了高维回归与降维的发展。我们提出熵最优流形回归（EOMR），它联合学习一个共享的特征子集和特定于局部状态的回归子空间。熵正则化的softmax权重平滑地融合局部仿射回归，以建模非线性与非平稳关系。在连续响应推断下，局部秩一足以在紧集上一致逼近任何连续标量响应。对于任意特征子集，EOMR能够逼近最坏情况下的误差下界，即在该特征上取值一致的输入之间的最大响应差的一半。我们证明了K个局部仿射状态能以一致误差O(K^{-2/s})逼近训练期间所选s个特征的平滑函数。在这些坐标下尺度与曲率固定时，该误差界与完整特征空间维度D无关，即使在完整的……（摘要截断）

    arXiv:2607.28080v3 Announce Type: replace-cross  Abstract: Quadratic costs in computation or memory limit high-dimensional regression and dimension reduction. We introduce entropy-optimal manifold regression (EOMR), which jointly learns a shared feature subset and regime-specific regression subspaces. Entropy-regularized softmax weights smoothly blend local affine regressions to model nonlinear and nonstationary relationships. With continuous-response inference, local rank one suffices to approximate any continuous scalar response uniformly on a compact domain. For any feature subset, EOMR can approach the worst-case error floor of half the largest response difference between inputs agreeing on those features. We prove that $K$ local affine regimes approximate smooth functions of the $s$ features selected during training with uniform error $O(K^{-2/s})$. At fixed scale and curvature in those coordinates, the bound is independent of the full feature space dimension $D$, even on the full
    
[^35]: 共形化速率自适应感知

    Conformalized Rate-Adaptive Sensing

    [https://arxiv.org/abs/2607.26887](https://arxiv.org/abs/2607.26887)

    该论文提出共形化速率自适应感知（CoRAS）方法，通过图像重建路径预测并共形校准目标停止时间，为每张图像自适应确定满足重建精度所需的采样或压缩速率，并提供了具有覆盖保证与采样率上界的理论保证。

    

    许多高分辨率成像系统都面临同一个根本问题：需要采集多少测量数据才能准确重建图像？我们提出了共形化速率自适应感知，这是一种为每张图像自适应选择采集或压缩速率的方法。随着测量的不断增加，模型会生成一系列重建图像，我们将其称为重建路径。CoRAS 利用该路径直至某个自适应决策时刻，为目标停止时间构建预测模型，该停止时间定义为重建误差首次达到目标的时刻。随后，它通过在反映图像复杂度的早期特征上进行匹配来校准该预测，在可交换性假设下为目标停止时间给出具有边际覆盖保证的上界。我们证明了以匹配特征为条件时覆盖率的下界，以及期望超额采样率的上界。

    arXiv:2607.26887v2 Announce Type: replace-cross  Abstract: Many high-resolution imaging systems face the same fundamental question: when have enough measurements been collected to reconstruct an image accurately? We develop Conformalized Rate-Adaptive Sensing (CoRAS), a method that adaptively chooses an acquisition or compression rate for each image. As measurements are added, the model produces a sequence of reconstructed images, which we call the reconstruction path. CoRAS uses this path up to an adaptive decision time to build a prediction model for the target stopping time, defined as the first time at which the reconstruction error meets the target. It then calibrates this prediction by matching images on early features that reflect their complexity, giving an upper bound on the target stopping time with marginal coverage under exchangeability. We prove a lower bound on coverage conditional on the matching features and an upper bound on the expected excess sampling rate. Variation
    
[^36]: 具有学习可靠性信号的时序因果先验数据拟合网络（用于面板数据）

    Temporal Causal Prior-Data Fitted Networks for Panel Data with Learned Reliability Signals

    [https://arxiv.org/abs/2606.20889](https://arxiv.org/abs/2606.20889)

    该论文提出TCPFN——一个在合成时序因果模型上预训练、可零样本直接应用于新面板数据而无需重新拟合的Transformer因果发现模型，并结合偏相关检验过滤边列表，其性能与Granger因果和PCMCI+等成熟基线方法相当，且运行时间增长更慢。

    

    TCPFN是一个在合成时序因果模型上进行预训练的Transformer，可以零样本方式直接应用于新的观测数据，无需重新拟合。其发布的发现系统是一个混合架构：由网络估计每个变量对其他每个变量的因果效应，再由偏相关检验将未通过检验的变量对置零。我们在五个带参考图的公开数据集以及50个生成数据集上，将该系统（按发布版本）与Granger因果推断和PCMCI+进行了对比评估。在五个公开数据集中的四个上，其AUROC高出随机水平超过约三个近似标准误，且与更强的基线方法相差约一个标准误以内（非配对检验）；在BATADAL数据集上其表现处于随机水平。在生成数据集上，其AUROC与Granger方法无显著差异，比PCMCI+低0.03。该方法输出较短的边列表，在五个公开数据集中的四个上，其边列表中参考边的占比高于Granger方法，且其运行时间随（原文在此处截断）

    arXiv:2606.20889v2 Announce Type: replace  Abstract: TCPFN is a transformer pretrained on synthetic temporal causal models and applied zero-shot, without refitting, to new recordings. Its released discovery system is a hybrid: the network estimates the effect of each variable on each other variable, and a partial-correlation test sets to zero every pair that fails it. We evaluate the system as released against Granger causality and PCMCI+ on five public datasets with reference graphs and on 50 generated datasets. On four of the five public datasets its AUROC is above chance by more than three approximate standard errors and within about one standard error of the better baseline (not a paired test); on BATADAL it is at chance. On the generated datasets its AUROC is not distinguishable from Granger's and is 0.03 below PCMCI+. It reports short edge lists, with a larger share of reference edges than Granger's on four of the five public datasets, and its run time grows far more slowly with 
    
[^37]: 权重衰减能增强训练稳定性吗？

    Does Weight Decay Enhance Training Stability?

    [https://arxiv.org/abs/2605.16622](https://arxiv.org/abs/2605.16622)

    本文基于稳定边缘分析证明权重衰减能稳健地减缓渐进锐化，并揭示其稳定训练的机制依赖于架构——在CNN中阻尼稳定边缘振荡，而在MLP中引发锐度相变并稳定在远低于理论2/η边界的阈值。

    

    在现代深度学习中，权重衰减常被认为能够“稳定”训练动力学，这与其作为静态正则化惩罚的经典作用有所偏离。我们研究了一个基本问题：权重衰减究竟能否稳定训练动力学？如果能，其机制是什么？事实上，文献中对训练稳定性存在不同但相互关联的理解。我们通过在稳定边缘分析权重衰减的影响，考察其如何作用于参数空间动力学和损失锐度。我们证明权重衰减能够稳健地减缓渐进锐化过程。此外，我们发现了一种显著的依赖于网络架构的相变现象：在CNN中，权重衰减会阻尼稳定边缘处的振荡；而在MLP中，增大权重衰减会引发一种相变，使锐度稳定在一个显著低于理论2/η边界的阈值上。我们开发了一个数学框架，能够准确……

    arXiv:2605.16622v2 Announce Type: replace  Abstract: In modern deep learning, weight decay is often credited with "stabilizing" training dynamics, diverging from its classical role as a static regularization penalty. We investigate a fundamental question: does weight decay stabilize training dynamics, and if so, through which mechanism? Indeed, training stability is understood through different but related notions in the literature. We consider how weight decay affects the parameter-space dynamics and loss sharpness by analyzing its effects at the Edge of Stability (EoS). We show that weight decay robustly slows progressive sharpening. Furthermore, we uncover a striking architecture-dependent phase transition. In CNNs, weight decay dampens the oscillations at the EoS, while in MLPs, increasing weight decay causes a phase transition in which the sharpness stabilizes at a threshold significantly below the theoretical $2/\eta$ boundary. We develop a mathematical framework that accurately 
    
[^38]: 为什么在Adam优化器中 $\beta_1 = \beta_2$ 在动力学上是特殊的

    Why $\beta_1 = \beta_2$ Is Dynamically Special in Adam

    [https://arxiv.org/abs/2601.21739](https://arxiv.org/abs/2601.21739)

    本文揭示了Adam优化器中 $\beta_1 = \beta_2$ 在动力学上特殊的具体机制：连续时间极限下，归一化更新中与两个记忆时间差成正比的幅度滞后项恰好在两参数相等时消失，使得对角线区域成为结构上不存在失配诱发响应的唯一情形。

    

    Adam优化器在大规模训练的核心地位已持续近十年，但其两个动量参数的作用仍然知之甚少。近期研究表明，将 $\beta_{1}=\beta_{2}$ 绑定取相同值时，即使把两个记忆尺度合并为一个，Adam依然能保持其强大性能，这引出了一个基本问题：当两个记忆被绑定时，动力学上究竟有什么变得特殊？我们识别出了一个具体的机制。在连续时间极限下，每个归一化更新坐标可以分解为一个符号分量、一个与两个记忆时间之差成正比的显式幅度滞后项，以及额外的过渡项、曲率项和非线性比率项。这一滞后通道恰好在 $\beta_{1}=\beta_{2}$ 时消失，使得对角线（两参数相等）成为这种失配所引起的响应在结构上不存在的唯一区域。在真实训练梯度上进行的全历史离散分解也恢复了这种组成上的变化：绑定后的更新以符……

    arXiv:2601.21739v3 Announce Type: replace-cross  Abstract: Adam has been at the core of large-scale training for almost a decade, yet the role of its two momentum parameters remains poorly understood. Recent work shows that tying $\beta_{1}=\beta_{2}$ can preserve Adam's strong performance despite collapsing two memory scales into one, raising a basic question: what becomes dynamically special when the memories are tied? We identify a concrete mechanism. In the continuous-time limit, each normalized-update coordinate decomposes into a sign component, an explicit magnitude-lag term proportional to the difference between the two memory times, and additional transition, curvature, and nonlinear ratio terms. This lag channel vanishes exactly when $\beta_{1}=\beta_{2}$, making the diagonal the unique regime in which this mismatch-induced response is structurally absent. A full-history discrete decomposition on real training gradients recovers this change in composition: tied updates are sig
    
[^39]: 基于分数扩散模型的高维投影滤波

    Projection-based filtering in high dimensions via score-based diffusions

    [https://arxiv.org/abs/2510.23197](https://arxiv.org/abs/2510.23197)

    该论文的核心贡献是提出了一种基于分数匹配扩散模型的方法来估计观测值向低维流形的度量投影，从而在高维空间中实现对潜在信号的去噪与滤波。

    

    我们研究从含噪观测 $Y$ 中恢复潜在信号 $X$ 的问题。$X$ 的未知分布 $\mathbb{P}^X$，特别是其支撑集 $\mathscr{M}$，只能通过大量独立同分布的观测样本获得。我们进一步假设 $\mathscr{M}$ 是高维欧几里得空间 $\mathbb{R}^d$ 中的低维子流形。作为滤波器或去噪器 $\widehat{X}$，我们提出了 $Y$ 到流形 $\mathscr{M}$ 的度量投影 $\pi_{\mathscr{M}}(Y)$ 的一个估计量。为了计算该估计量，我们研究了一个辅助半参数模型，在该模型中 $Y$ 是通过向 $X$ 添加各向同性拉普拉斯噪声而得到的。通过在相应的扩散模型中使用分数匹配，我们获得了该模型下贝叶斯后验分布 $\mathbb{P}^{X|Y}$ 的估计量。我们的主要理论结果表明，在高维 $d$ 的极限情形下，该后验分布 $\mathbb{P}^{X|Y}$ 集中于……（原文摘要在此处截断）

    arXiv:2510.23197v2 Announce Type: replace-cross  Abstract: We consider the problem of recovering a latent signal $X$ from its noisy observation $Y$. The unknown law $\mathbb{P}^X$ of $X$, and in particular its support $\mathscr{M}$, are accessible only through a large sample of i.i.d.\ observations. We further assume $\mathscr{M}$ to be a low-dimensional submanifold of a high-dimensional Euclidean space $\mathbb{R}^d$. As a filter or denoiser $\widehat X$, we suggest an estimator of the metric projection $\pi_{\mathscr{M}}(Y)$ of $Y$ onto the manifold $\mathscr{M}$. To compute this estimator, we study an auxiliary semiparametric model in which $Y$ is obtained by adding isotropic Laplace noise to $X$. Using score matching within a corresponding diffusion model, we obtain an estimator of the Bayesian posterior $\mathbb{P}^{X \mid Y}$ in this setup. Our main theoretical results show that, in the limit of high dimension $d$, this posterior $\mathbb{P}^{X\mid Y}$ is concentrated near the de
    
[^40]: 关于处理效应异质性变量重要性的推断：Shapley值及其他方法

    Inference on Variable Importance for Treatment Effect Heterogeneity: Shapley Values and Beyond

    [https://arxiv.org/abs/2510.18843](https://arxiv.org/abs/2510.18843)

    该论文基于函数值参数的半参数理论，提出了一个利用Shapley值评估异质性处理效应中变量重要性的推断框架，在使用机器学习算法时依然有效，并成功应用于传染病预防策略。

    

    我们提供了一个推断框架，用于评估异质性处理效应中的变量重要性。这种评估在医学等高风险领域尤为有用，因为在这些领域中，决策者往往不愿依赖黑箱式的治疗推荐算法。我们所考虑的变量重要性度量是局部性的，即它们可能因个体而异，而推断则是全局性的，即检验某一给定变量是否对任何个体都重要。我们的方法建立在函数值参数半参数理论的最新进展之上，即使采用统计机器学习算法来量化处理效应异质性时也依然有效。我们展示了该方法在传染病预防策略中的适用性。

    arXiv:2510.18843v3 Announce Type: replace-cross  Abstract: We provide an inferential framework to assess variable importance for heterogeneous treatment effects. This assessment is especially useful in high-risk domains such as medicine, where decision makers hesitate to rely on black-box treatment recommendation algorithms. The variable importance measures we consider are local in that they may differ across individuals, while the inference is global in that it tests whether a given variable is important for any individual. Our approach builds on recent developments in semiparametric theory for function-valued parameters, and is valid even when statistical machine learning algorithms are employed to quantify treatment effect heterogeneity. We demonstrate the applicability of our method to infectious disease prevention strategies.
    
[^41]: 一种集体主义的、经济视角的人工智能愿景

    A Collectivist, Economic Vision for AI

    [https://arxiv.org/abs/2507.06268](https://arxiv.org/abs/2507.06268)

    该论文提出人工智能的发展不应仅以人类个体认知为基准去追求更多数据和算力，而应在算法设计层面将经济与社会概念同计算与推理概念深度融合，正视智能的社会与文化根源。

    

    信息技术正处于一场革命之中，无处不在的数据收集和机器学习正以前所未有的方式影响着人类世界。“智能”一词被用作这项技术发展的指路明灯，而人类认知则被视为基准。这种观点忽视了一个事实：人类是社会性动物，我们的智能在很大程度上源于社会和文化。此外，未能将智能的各个方面恰当地置于社会层面的考量，导致技术带来的社会影响往往被当作事后才思考的问题。前进的道路不仅仅是更多的数据和算力，也不仅仅是更多关注认知或符号表示，而是在算法设计层面将经济和社会概念与计算和推理概念进行彻底的融合。

    arXiv:2507.06268v4 Announce Type: replace-cross  Abstract: Information technology is in the midst of a revolution in which omnipresent data collection and machine learning are impacting the human world as never before. The word ``intelligence'' is being used as a North Star for the development of this technology, with human cognition viewed as a baseline. This view neglects the fact that humans are social animals and that much of our intelligence is social and cultural in origin. Moreover, failing to properly situate aspects of intelligence at the social level contributes to the treatment of the societal consequences of technology as an afterthought. The path forward is not merely more data and compute, and not merely more attention paid to cognitive or symbolic representations, but a thorough blending of economic and social concepts with computational and inferential concepts at the level of algorithm design.
    
[^42]: k-SAT 的单样本学习

    One-Shot Learning for k-SAT

    [https://arxiv.org/abs/2502.07135](https://arxiv.org/abs/2502.07135)

    本文研究了能否从单个满足赋值样本中高效学习 k-SAT 公式的温度参数 β 的问题，探讨并改进了单样本学习的可行性阈值条件。

    

    考虑一个 k-SAT 公式 Φ，其中每个变量最多出现 d 次，并设 σ 是 Φ 的一个满足赋值，该赋值按与 e^(βm(σ)) 成正比的概率采样得到，其中 m(σ) 是被设为真的变量个数，β 是一个实参数。给定 Φ 和 σ，我们能否高效地学习 β 的值？这一问题属于近期关于马尔可夫随机场单样本学习的研究方向。本文所考虑的 k-SAT 设定最近由 Galanis、Kalavasis 和 Kandiros（SODA'24）研究过，他们证明了当大致满足 d ≤ 2^(k/6.45)（当 β→0 时）时单样本学习是可行的，而当 d ≥ (k+1)2^(k-1) 时则不可行。关键在于，他们的不可行性结果依赖于不可满足实例的存在性，因此除了 d 上的差距之外，还留下了一个悬而未决的问题：单样本学习的可行性阈值究竟是由什么决定的。

    arXiv:2502.07135v4 Announce Type: replace-cross  Abstract: Consider a $k$-SAT formula $\Phi$ where every variable appears at most $d$ times, and let $\sigma$ be a satisfying assignment of $\Phi$ sampled proportionally to $e^{\beta m(\sigma)}$ where $m(\sigma)$ is the number of variables set to true and $\beta$ is a real parameter. Given $\Phi$ and $\sigma$, can we learn the value of $\beta$ efficiently?   This problem falls into a recent line of work about single-sample (``one-shot'') learning of Markov random fields. The $k$-SAT setting we consider here was recently studied by Galanis, Kalavasis, and Kandiros (SODA'24), who showed that single-sample learning is possible when roughly $d\leq 2^{k/6.45}$ (as $\beta\to0$) and impossible when $d\geq (k+1) 2^{k-1}$. Crucially, for their impossibility results they used the existence of unsatisfiable instances which, aside from the gap in $d$, left open the question of whether the feasibility threshold for one-shot learning is dictated by the
    
[^43]: 基于机器学习模型的边际与条件重要性度量及其与条件平均处理效应的关系

    Marginal and Conditional Importance Measures from Machine Learning Models and Their Relationship with Conditional Average Treatment Effect

    [https://arxiv.org/abs/2501.16988](https://arxiv.org/abs/2501.16988)

    本文提出了基于真实条件期望函数的边际变量重要性度量（MVIM）和条件变量重要性度量（CVIM）两种模型无关的黑箱模型解释方法，通过偏差-方差分解分析了高相关预测变量下MVIM估计偏差的来源，并探讨了这些重要性度量与条件平均处理效应（CATE）之间的关系。

    

    由于黑箱机器学习模型对数据的强依赖性及其固有的非参数性质，解释此类模型具有很大挑战性。本文通过“边际变量重要性度量”（MVIM）重新引入重要性的概念，这是一种基于真实条件期望函数的、与模型无关的预测变量重要性度量方法。MVIM可以评估预测变量对连续或离散结果的影响。受Breiman（2001）和Fisher等人（2019）的启发，本文提出了一种基于置换的估计方法来估计MVIM。当预测变量高度相关时，MVIM估计量会产生偏差，因为黑箱模型难以在低概率区域进行外推。为解决这一问题，我们研究了MVIM的偏差-方差分解，以理解高相关性条件下偏差的来源与模式。此外，本文还基于Strobl等人（2008）的方法提出了条件变量重要性度量（CVIM）……

    arXiv:2501.16988v3 Announce Type: replace-cross  Abstract: Interpreting black-box machine learning models is challenging due to their strong dependence on data and their inherently non-parametric nature. This paper reintroduces the concept of importance through the ``Marginal Variable Importance Metric" (MVIM), a model-agnostic measure of predictor importance based on the true conditional expectation function. The MVIM evaluates predictors' influence on continuous or discrete outcomes. A permutation-based estimation approach, inspired by \citet{breiman2001random} and \citet{fisher2019all}, is proposed to estimate MVIM. The MVIM estimator is biased when predictors are highly correlated, as black-box models struggle to extrapolate in low-probability regions. To address this, we investigate the bias-variance decomposition of MVIM to understand the source and pattern of the bias under high correlation. A Conditional Variable Importance Metric (CVIM), adapted from \citet{strobl2008condition
    
[^44]: 量化分布偏移对最小范数插值的影响

    Quantifying the effect of distribution shift on minimum norm interpolation

    [https://arxiv.org/abs/2406.13944](https://arxiv.org/abs/2406.13944)

    该论文首次刻画了训练阶段包含少量测试分布样本时，合并最小范数插值在协变量偏移和模型偏移下的偏差与方差，并揭示出低信噪比下增加数据总是有害、高信噪比下满足一定条件时迁移学习才有益的现象。

    

    本文建立了在迁移学习中使用来自不同分布数据时，合并最小范数插值的泛化误差。最小范数插值器作为现代机器学习算法的隐式正则化极限自然产生，先前的工作已经刻画了当训练期间无法获得来自测试分布的样本时它们的分布外风险。然而在许多应用中，训练期间可能可以获得有限数量的测试样本，但最小范数插值在这种情形下的行为仍然知之甚少。我们通过刻画合并最小范数插值在协变量偏移和模型偏移下的偏差与方差来填补这一空白。我们的结果适用于一般的协变量分布。对于模型偏移下的各向同性设计，我们证明当信噪比较低时，添加数据总是有害的。在更高的信噪比下，只要满足一定条件，迁移学习就是有益的。

    arXiv:2406.13944v3 Announce Type: replace-cross  Abstract: This paper establishes the generalization error of pooled min-norm interpolation in transfer learning with data from diverse distributions. Min-norm interpolators arise naturally as implicitly regularized limits of modern machine learning algorithms, and prior work has characterized their out-of-distribution risk when samples from the test distribution are unavailable during training. In many applications, however, a limited number of test samples may be available during training, yet the behavior of min-norm interpolation in this regime remains poorly understood. We address this gap by characterizing the bias and variance of pooled min-norm interpolation under both covariate shift and model shift. Our results hold for general covariate distributions. For isotropic designs under model shift, we show that adding data always hurts when the signal-to-noise ratio (SNR) is low. At higher SNR, transfer learning is beneficial provided
    
[^45]: 通过熵传输核将未配对点的批次转移算子进行估计

    Transfer Operators from Batches of Unpaired Points via Entropic Transport Kernels

    [https://arxiv.org/abs/2402.08425](https://arxiv.org/abs/2402.08425)

    本文提出了一种通过熵传输核从批次的未配对点估计随机变量$X$和$Y$的联合概率的方法，并在理论上证明了其收敛性质。

    

    本文关注于通过$N$个独立观测块$(\boldsymbol{x}^i,\boldsymbol{y}^i)$（$i=1,\ldots,N$）来估计随机变量$X$和$Y$的联合概率，每个观测块包含$M$个样本$(\boldsymbol{x}^i,\boldsymbol{y}^i) = \bigl((x^i_j, y^i_{\sigma^i(j)}) \bigr)_{j=1}^M$，其中$\sigma^i$表示一个未知的排列，用于对$i.i.d.$采样的对$(x^i_j,y_j^i)$进行重新排序，$j=1,\ldots,M$。这意味着观测块内部样本的顺序是未知的。我们推导了一个最大似然推断函数，并提出了一个可计算的近似方法，并分析了它们的性质。特别是，我们证明了一个$\Gamma$-收敛结果，说明我们可以在块数$N$趋向于无穷大时，从经验近似中恢复出真实的密度。使用熵最优传输核，我们对一类假设空间建模，该空间的密度函数可以最小化推断函数。

    In this paper, we are concerned with estimating the joint probability of random variables $X$ and $Y$, given $N$ independent observation blocks $(\boldsymbol{x}^i,\boldsymbol{y}^i)$, $i=1,\ldots,N$, each of $M$ samples $(\boldsymbol{x}^i,\boldsymbol{y}^i) = \bigl((x^i_j, y^i_{\sigma^i(j)}) \bigr)_{j=1}^M$, where $\sigma^i$ denotes an unknown permutation of i.i.d. sampled pairs $(x^i_j,y_j^i)$, $j=1,\ldots,M$. This means that the internal ordering of the $M$ samples within an observation block is not known. We derive a maximum-likelihood inference functional, propose a computationally tractable approximation and analyze their properties. In particular, we prove a $\Gamma$-convergence result showing that we can recover the true density from empirical approximations as the number $N$ of blocks goes to infinity. Using entropic optimal transport kernels, we model a class of hypothesis spaces of density functions over which the inference functional can be minimized. This hypothesis class is 
    

