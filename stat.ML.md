# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [When and Why Muon Wins: A Complexity-Theoretic Separation from SGD](https://arxiv.org/abs/2611.41906) | 本文证明了 Muon 的优势来源于优化框架与神经网络参数矩阵结构的对齐：在算子范数光滑性与核范数驻点性框架下，Muon 能达到不含维度因子的最优复杂度，从而与 SGD 形成严格的复杂性理论分离。 |
| [^2] | [Security Fix Dynamics: the Case of the Linux Kernel](https://arxiv.org/abs/2611.41856) | 本文通过对 Linux 内核完整历史的大规模实证分析，首次量化了漏洞发现与修复的动态规律——2018 至 2025 年间该过程高度稳定（修复规模小、后续修复数按提交规模的约 0.7 次幂增长并随时间对数累积、各年龄代码的修复率近乎恒定），而随着 2026 年 AI 工具的广泛应用，超过六个月历史代码的修复率在九个月内上升了约三倍，表明 AI 正在显著加速漏洞的发现过程。 |
| [^3] | [Debiasing Sketched Ridge Regression: A Functional Estimation Perspective](https://arxiv.org/abs/2611.41765) | 该论文从函数估计视角出发，利用迭代自助法和线性聚合两种重采样技术对草图岭回归进行去偏，在不增加计算复杂度的前提下实现了偏差随草图尺寸的高阶衰减。 |
| [^4] | [Are AI Watermarks Valid?](https://arxiv.org/abs/2611.41706) | 该论文揭示了现有AI水印方案的两大有效性缺陷：有效性保证仅对随机密钥平均成立而非对实际部署的固定密钥成立，且基于共形的方法依赖的可交换性假设在分布偏移下会失效，导致实际部署的AI水印无法达到宣称的误报率控制水平。 |
| [^5] | [Ninety-Six Percent Correct: What an Evaluator's Agreement with Reality Guarantees About Decision Regret](https://arxiv.org/abs/2611.41627) | 论文证明评估器与真实结果之间的单一相关系数对基于它做出的策略路由和部署决策几乎不提供任何有效保证（K 个策略时仅当 1−r²<2.92/K 才有意义），且现有机器人评估文献中 51 个相关系数无一能保证决策遗憾控制在最佳选择五个百分点以内。 |
| [^6] | [A Partial Correlation Spike-and-Slab Estimator for Sparse Gaussian Graphical Models](https://arxiv.org/abs/2611.41577) | 该论文提出偏相关尖峰-厚板（PCSS）估计器，通过在偏相关系数上施加尖峰-厚板先验来估计稀疏高斯图模型，仅含一个由样本量和变量个数决定的超参数，具有尺度不变性，并可在弱耦合条件下恢复真实图结构。 |
| [^7] | [Hardness of Learning Juntas and Decision Trees from Subexponential LWE](https://arxiv.org/abs/2611.41514) | 该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。 |
| [^8] | [Nonlinear Representation Learning in Deep Generative Models for Out-of-distribution Generation](https://arxiv.org/abs/2611.41411) | 该论文证明了采用ReLU架构的常用深度生成模型在多环境多样化数据上训练后，无需任何测试分布样本即可实现零样本分布外生成，其关键在于学习能够解耦训练环境差异的结构化非线性表征。 |
| [^9] | [Riemannian Sample-Average Approximation under Markov Dependence: Finite-Sample Guarantees, One-Step Refinement, and Inference](https://arxiv.org/abs/2611.41390) | 该论文研究了基于单条平稳马尔可夫轨迹在紧黎曼流形上的样本平均近似，证明了有限样本误差界与极小化极大最优性，提出一步内蕴牛顿精化放宽数值精度要求，并通过批均值构造渐近有效的测地线置信区域。 |
| [^10] | [puma$\cdot$ai: Poomsae Uncertainty-Aware Movement Alignment](https://arxiv.org/abs/2611.41375) | 该论文提出了puma·ai，一种不确定性感知的跆拳道品势视频分析方法，通过动作级编辑对齐、近最优路径集合以及精确的前向-后向支持度测试，来判断视频是否足以可靠地支撑动作级评估。 |
| [^11] | [Non-nested least-squares model averaging: oracle improvement and adaptive candidate model construction](https://arxiv.org/abs/2611.40981) | 本文提出残差化模型平均重要性（RMAI）与逐步纳入候选的预言机路径分析，精确刻画了非嵌套最小二乘模型平均相对于模型选择的三种渐近改进情形，并证明在相关设计下少量候选模型即可保留全子集平均预言机增益中非消失的比例。 |
| [^12] | [Escort Entropic Optimal Transport for Controllable Tail Decay](https://arxiv.org/abs/2611.40803) | 本文提出一种无需截断函数的伴随熵正则化新变体，可灵活实现次指数与超指数的尾部衰减调控，兼具噪声鲁棒性，并通过一阶扰动分析揭示其机制、给出统一算法以稳定重心投影等下游应用。 |
| [^13] | [Exact theory of next-token prediction](https://arxiv.org/abs/2611.40496) | 本文利用统计力学和随机矩阵理论，为自注意力transformer的下一词预测构建了精确的自由能、状态方程和测试误差标度理论，并揭示了数据负载与上下文长度相互耦合的双下降现象。 |
| [^14] | [Suppressed or Absent? A Statistical Test for Language Model Unlearning](https://arxiv.org/abs/2611.40372) | 该论文提出了一种统计检验方法——审计者用少量被遗忘的知识对模型微调并测量其余被遗忘知识上的准确率——以严格区分语言模型中被遗忘的知识究竟是真正“消除”还是仅被“抑制”，并证明当知识真正消除时误报率可控制在设定阈值以下。 |
| [^15] | [Momentum Smooths the Path to Gradient Equilibrium](https://arxiv.org/abs/2611.40286) | 本文证明了一类动量方法能够在与普通梯度下降基本相同的速率和假设下保持梯度均衡性质，同时有效平滑梯度下降产生的崎岖迭代路径、减弱波动性。 |
| [^16] | [Black-Box Test-Time Personalization: Optimality and Collaboration](https://arxiv.org/abs/2611.40278) | 该论文将无奖励模型情况下的黑盒语言模型测试时个性化建模为非参数上下文老虎机问题，提出自适应最近邻上置信界策略$\mathtt{(BTN)}^2$，在理论上达到匹配的遗憾上下界并揭示候选集大小的相变现象，进一步通过协作老虎机框架在相似用户间共享信息以加速个性化学习。 |
| [^17] | [Elementwise Error, Risk, and Level-Set Geometry for Two-Dimensional Total Variation Denoising](https://arxiv.org/abs/2611.40270) | 该论文为二维全变差去噪建立了由正则化偏差、边界效应和角点效应构成的逐元素误差界，证明了逐元素风险界在最坏情形下（对数因子内）紧致，刻画了大误差顶点形成的角单调阶梯区域几何，并给出了均方误差阶为 σ²(k/N)^(3/4) 的界及匹配下界。 |
| [^18] | [Certify Before Recalibrating: Exact Support Tests for Label-Shift EM in Rare Web Streams](https://arxiv.org/abs/2611.40223) | 本文提出在重校准之前对标签偏移EM进行精确支持度检验，通过一次性遍历分数即可判断拟合事件率是否超过设定下限，并从理论上证明当平均分数几率不超过源几率时EM恰好收敛于零。 |
| [^19] | [Variational Orthogonal Random Features for Online Gaussian Processes](https://arxiv.org/abs/2611.40135) | 本文提出层次行列式点过程先验，通过概率性排斥实现频率矩阵的软正交约束以促进频谱多样性，并证明常用的弗罗贝尼乌斯范数正交惩罚项是该先验证据下界的二阶近似，从而赋予其贝叶斯解释。 |
| [^20] | [Decision-Observable Reinforcement Learning: Priced Audits, Verified Outcomes, and Certified Memory](https://arxiv.org/abs/2611.40092) | 该论文形式化了决策可观测强化学习（DORL）框架——学习者可付费购买揭示隐藏事件的审计与验证结果的验证器并得到遗憾证书，理论上证明监督记忆的审计成本仅为 γ^{-2} 阶、远低于从验证结果学习的 γ^{-2k} 阶，并据此提出了带双重稳健经验证回报的循环策略梯度算法 DORL-PPO。 |
| [^21] | [Identifying and estimating sparsest representations of linear Gaussian causal models with hidden confounding](https://arxiv.org/abs/2611.39959) | 该论文证明，在隐藏混杂稀疏且有向结构与误差协方差均未知的线性高斯结构方程模型中，最小化有向边与双向边的联合计数通常可识别出包含真实参数的最稀疏正则表示，并且一大类连续饱和惩罚可在总体层面精确实现这一最稀疏解，而 $\ell_1$ 惩罚则可能失效。 |
| [^22] | [Spreading a Shortcut Can Reverse AdamW's Advantage over L2](https://arxiv.org/abs/2611.39920) | 本文发现将相同的虚假捷径信号从4个坐标分散到196个坐标上会逆转AdamW与SGD+L2的相对优势——在匹配训练损失下，AdamW的准确率优势（高出29.9个百分点）会翻转为劣势（低22.9个百分点），揭示了优化器的几何偏好取决于捷径信号的空间分布而非其内容本身。 |
| [^23] | [Portfolio Optimisation with Causal Networks](https://arxiv.org/abs/2611.39911) | 该论文提出了一类利用因果图边方向信息的新型层次化投资组合配置器，并将因果图相比相关矩阵带来的性能提升分解为骨架结构与边方向两个组成部分进行评估。 |
| [^24] | [Algorithmic Stability I: Concentration in Hilbert Space](https://arxiv.org/abs/2611.39677) | 该论文建立了希尔伯特空间取值的相依随机变量和的集中不等式（L_p 范数被 15p 倍坐标敏感度矩阵的 Frobenius 范数控制，且下界匹配），并据此为确定性与随机稳定算法推导出去除 log n 因子、以方差替代二阶矩的更优泛化界。 |
| [^25] | [When Time Series Foundation Models Fail Under Cross-Channel Dependence](https://arxiv.org/abs/2611.39397) | 该研究通过受控实验与真实任务发现，多元时间序列基础模型无法可靠地利用跨通道依赖信息进行预测，冗余或条件无关的输入反而会影响预测，而简单的统计基线却能恢复这些被模型忽视的关系，说明问题源于模型对可用信息的利用有限而非信息缺失。 |
| [^26] | [A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion](https://arxiv.org/abs/2611.39256) | 本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。 |
| [^27] | [Supervised Laplacian embedding: bridging dimensionality reduction and sufficient dimension reduction](https://arxiv.org/abs/2611.39253) | 本文提出一种新的监督拉普拉斯嵌入方法并为其建立统计理论，首次揭示了机器学习降维与统计学充分降维之间的内在联系，架起了两个研究领域之间的桥梁。 |
| [^28] | [Constructing Multiscale Pattern Dictionaries for Financial Time Series with a Regularized Procrustes -- DTW Divergence](https://arxiv.org/abs/2611.39245) | 本文提出结合幅度归一化、动态时间规整、垂直翻转与正则化Procrustes叠加的normProDTW散度，无监督构建跨时间尺度的金融时间序列模式字典，以更少的元素实现更准确且更多样化的价格路径重建，并提供可检查的离散化描述。 |
| [^29] | [On forest-type tree ensemble approaches to density learning under a generalized Bayesian framework](https://arxiv.org/abs/2611.39208) | 该论文在广义贝叶斯框架下提出了贝叶斯密度森林（BDF）和吉布斯密度森林（GDF）两种方法，分别通过聚合不同深度的森林和基于风险函数的吉布斯后验推断来学习森林拓扑结构，从而显著增强了树集成方法在多变量密度学习中的数据自适应性。 |
| [^30] | [Differential Privacy Over Lie Groups](https://arxiv.org/abs/2611.38992) | 该论文将差分隐私的概念扩展到李群，为尊重群所有对称性的双不变均值建立了差分隐私机制，并证明其敏感性与李括号密切相关。 |
| [^31] | [Trajectory Replay in Sequential Flow Matching: Concentration & Coverage](https://arxiv.org/abs/2611.38694) | 本文刻画了序贯流匹配中经验速度场退化为最近邻轨迹重演的条件及其集中与覆盖行为，并证明在恒定流时间协方差下经验场受限于存储速度目标的凸包，形成无法通过重新加权克服的表示下限。 |
| [^32] | [Minimax Optimality for Factored Optimal-Transport Distributionally-Robust Policy Learning in Contextual Bandits](https://arxiv.org/abs/2611.38654) | 该论文提出了一种基于最优传输模糊集的悲观因式分布鲁棒策略学习器，在上下文分布与奖励规律同时偏移且无需知晓行为策略和上下文分布的情况下，取得了极小极大最优的遗憾保证。 |
| [^33] | [When Does Geometry Emerge from Memorization in Transformers?](https://arxiv.org/abs/2611.38644) | 该研究通过受控实验发现，即使 Transformer 完美记忆了关系结构，其内部嵌入也不会自发形成几何表示，而是依赖非几何的、基于索引的表示方式。 |
| [^34] | [Fully Node-Private Gradient Descent](https://arxiv.org/abs/2611.38585) | 本文针对每个样本同时涉及多个个体的数据场景（如邮件往来、社交互动），提出了首个满足完全节点级差分隐私的实用梯度下降训练算法，克服了标准样本级差分隐私可能泄露个体信息的问题。 |
| [^35] | [Fitting Bayesian stable isotope mixing models in under a second with prior-data fitted networks](https://arxiv.org/abs/2611.38583) | 本文提出MixSIARPFN，用在MixSIAR自身模型模拟数据上预训练的先验数据拟合网络替代MCMC采样，将贝叶斯稳定同位素混合模型的后验推断从几分钟至几小时缩短到一秒以内，且准确率损失仅约3%–4%。 |
| [^36] | [Minimax Optimal Adversarial Reinforcement Learning](https://arxiv.org/abs/2611.38536) | 该论文首次证明在转移核完全对抗的MDP中可以实现次线性遗憾，通过提出依赖历史策略的AD-FTRL算法，其遗憾界达到极小极大最优。 |
| [^37] | [Residual Penalties Versus Algebraic Completion In Conditional Diffusion](https://arxiv.org/abs/2611.38528) | 该研究在NASA OMNI太阳风数据上比较了条件扩散模型中矩一致性的残差惩罚与代数补全两种方案，发现当按验证分数选取检查点时惩罚几乎不带来收益，而联合分数最优的代数补全模型其方差预测区间校准严重不足，需通过矩截断加以改善。 |
| [^38] | [Estimation History and Retransformation in Machine-Learning Range-Variance Forecasting](https://arxiv.org/abs/2611.38494) | 该研究通过线性回归与XGBoost的匹配比较发现，采用扩展窗口估计可将XGBoost相对于OLS的QLIKE差距减少85.45%，但线性回归仍保持更低损失，表明更长的训练历史能改善机器学习预测却不一定使其超越线性方法。 |
| [^39] | [Representation-Augmented Diffusions](https://arxiv.org/abs/2611.38485) | 提出表示增强扩散模型（RAD），通过将语义表示作为潜变量并将对齐表示反馈进去噪器，使达到同等样本质量所需的训练迭代和采样步数减少数量级，并提升数据效率。 |
| [^40] | [Long-Time Error Bounds for the Sinkhorn Wasserstein Gradient Flow](https://arxiv.org/abs/2611.38478) | 本文首次为Sinkhorn散度的Wasserstein梯度流建立了长时间误差界，证明该流在时间平均与渐近意义下均能以 $O(\varepsilon d)$ 的误差逼近目标分布，并给出了用Sinkhorn散度界定Wasserstein距离的一般性不等式。 |
| [^41] | [B$^2$OMD: Near-Optimal Regret Guarantee for Adversarial MDPs with Unknown Transitions and Bandit Feedback](https://arxiv.org/abs/2611.38473) | 本文提出B$^2$OMD算法，在未知转移和赌博机反馈的对抗性MDP中实现了 $\widetilde{\mathcal{O}}(L\sqrt{XAT})$ 遗憾，是首个在忽略对数因子意义下匹配理论下界的高效算法。 |
| [^42] | [Model Order Selection for Overparameterized Hidden Markov Models](https://arxiv.org/abs/2611.38469) | 本文提出行为复杂度模型阶数选择方法（BCMOS），通过结合后验状态占据率与融合发射和转移行为的相似性度量，从过参数化的HMM中区分名义状态与真实潜在结构，从而确定最优隐藏状态数。 |
| [^43] | [Private Confidence Regions for M-Estimation via Exponential Mechanism Asymptotics](https://arxiv.org/abs/2611.38389) | 本文建立了GDP指数机制下M估计的一般渐近框架，证明隐私引入的随机性渐近可忽略且在强凸损失下达到极小极大下界，并揭示了统计不确定性与机制随机性的渐近独立性。 |
| [^44] | [Data-derived extrapolation priors for post-hoc Pareto reranking in symbolic regression](https://arxiv.org/abs/2611.38355) | 提出DDEP方法，通过比较候选方程边界导数与训练数据的局部多项式估计对符号回归的帕累托候选解进行事后重排序，并形式化了“帕累托冒名者”现象，实验显示其总体性能与PySR相当，同时揭示冒名者在SRBench中更为普遍。 |
| [^45] | [Extrapolation across Phase Transitions with Polynomial and Kernel Regression: Error Bounds and Power-Law Scaling](https://arxiv.org/abs/2611.38278) | 该论文发现多项式回归与核回归能够跨相变外推恢复未观测相的物理结构（而神经网络失败），并基于广义特征值问题（GEVP）推导出无需外推区域标签的最坏情况转移系数上界，从而在不需标注的情况下量化外推可靠性。 |
| [^46] | [Online Conformal Prediction Methods for Sequential Loss Minimization](https://arxiv.org/abs/2611.38217) | 该论文提出了决策感知在线共形预测（DCP）方法，通过为结果构建预测集并基于预测集稳健地选择行动，从而在概率预测器校准不良的情况下依然实现序贯损失最小化。 |
| [^47] | [Beyond Nested Sampling: Amortized Bayesian Model Comparison for Exoplanet Atmospheres](https://arxiv.org/abs/2611.38159) | 该论文提出了一种基于神经比率估计（NRE）的Savage-Dickey密度比（SDDR）方法，作为嵌套采样的可扩展机器学习替代方案，单个网络即可同时输出分子的边缘化后验和其存在与否的贝叶斯因子，从而实现系外行星大气反演中高效的摊销式贝叶斯模型比较。 |
| [^48] | [Beyond Group Size: The Spectral Geometry of Plackett-Luce Supervision](https://arxiv.org/abs/2611.38105) | 该论文的核心贡献是证明Plackett-Luce完整排序下的Fisher信息具有精确的图表示，它由经典的成对可辨别性与依赖其他候选者的“列表级暴露”两部分构成，并推导出该暴露的普适界。 |
| [^49] | [Select-then-Knock: Multi-Split Feature Selection for Compact Biomarker Nomination](https://arxiv.org/abs/2611.37993) | 提出Select-then-Knock（STK）方法，通过将弹性网络稳定性选择与近似Model-X knockoff过滤结合的多重分割策略，生成紧凑且错误发现少的生物标志物候选集，并从理论上刻画了其频率聚合机制何时抑制错误、何时强化错误。 |
| [^50] | [Minimal Confidence Interval for heavy-tailed means](https://arxiv.org/abs/2611.36050) | 该论文通过放松anytime要求并采用组合论证，构造了与样本量无关的重尾均值置信区间，其宽度达到最优阶 $(\log(1/\delta)/n)^{\min\{1/2,\,\epsilon/(1+\epsilon)\}}$ 且渐近匹配理论下界。 |
| [^51] | [Generalization of Sharpness-Aware Minimization with Interpolating Neural Networks](https://arxiv.org/abs/2611.35400) | 本文利用算法稳定性框架，为插值神经网络中的锐度感知最小化（SAM）建立了避免维度依赖因子的泛化误差界，证明当网络宽度足够大时全批次SAM的泛化差距可控。 |
| [^52] | [AlphaDefect: Expert-Level AI for Slay the Spire 2](https://arxiv.org/abs/2611.31076) | AlphaDefect通过PPO训练单一神经网络控制全部对局决策，在《杀戮尖塔2》最高难度下取得62-80%的胜率，远超人类玩家11-20%的水平。 |
| [^53] | [Conformal Selection for Hierarchical Streaming Data](https://arxiv.org/abs/2611.26328) | 该论文提出了面向分层数据流的无分布在线保形选择方法OHS及其带反馈变体OHSF，通过构建组间和组内的基于秩的e值并结合在线e-BH程序，将在线保形选择框架扩展到超越独立同分布/可交换数据假设的分层结构场景。 |
| [^54] | [FedE2E: One-Shot Federated Learning for End-to-End Autonomous Driving with Closed-Loop Evaluation](https://arxiv.org/abs/2611.24254) | 提出首个面向端到端自动驾驶的一次性联邦学习方法FedE2E，通过多客户端校准、锚点特征对齐和词元级共识蒸馏从异构模型中蒸馏知识，在Bench2Drive闭环评估中一次性驾驶分数达55.85，超过先前工作4.07分。 |
| [^55] | [The Price of Choosing Examples: Context Overfitting in Adaptive In-Context Learning](https://arxiv.org/abs/2611.21251) | 该论文首次将提示构建形式化为自适应数据分析，提出“上下文容量”概念，证明自适应选择示例的上下文学习存在 √(κ/k) 阶的泛化过拟合代价，并给出匹配下界和 PAC-贝叶斯检索规则。 |
| [^56] | [Anytime-Valid PAC-Bayes Certificates for Adaptive Test-Time Scaling](https://arxiv.org/abs/2611.21241) | 本文证明了适用于自适应选择的任意时刻有效PAC-Bayes证书，使测试时扩展系统在自适应确定采样量、提示词和验证器之后仍能获得统计有效的泛化保证，且同一保证覆盖部署前的全部方案搜索过程。 |
| [^57] | [Density-Guided Bootstrap Boundaries for Latent World-Model Reinforcement Learning](https://arxiv.org/abs/2610.41022) | 该论文提出密度引导自举边界机制，根据轨迹可靠性自适应调整想象回报的展开深度，从而在潜在世界模型强化学习中平衡模型误差累积与对评论家近似的过度依赖。 |
| [^58] | [Agentic Distributional Regression: Conditional Density Estimation through Agent-Written Programs](https://arxiv.org/abs/2610.37611) | 提出智能体分布式回归（ADR）方法，让语言模型智能体编写基于概率分布库的简短程序来估计条件密度，得到的可检验公式不仅透明可评估，还具备有限样本误差界保证。 |
| [^59] | [Boundary Geometry Determines Optimal Shallow ReLU Approximation under Weighted Coefficient Constraints](https://arxiv.org/abs/2610.36854) | 本文通过加权变差空间将区域几何纳入输出系数约束，证明边界几何决定了浅层ReLU网络的最优逼近率：最优指数由与小边界帽相关的单一几何增长指数刻画，并为任意凸体、平面凸体、$C^2$ 凸体等给出了精确的最优多项式逼近指数。 |
| [^60] | [Learning smooth dynamics via Kinematic Interpolants](https://arxiv.org/abs/2610.22519) | 该论文提出运动学插值子（KI）框架，将随机插值方法扩展至包含位置与速度测量的相空间多快照数据，从而无需模拟即可可扩展地高保真重建潜在的非线性动力学。 |
| [^61] | [Convergence Rates of Gaussian Process Thompson Sampling for Efficient Global Optimization](https://arxiv.org/abs/2610.19925) | 本文首次在无噪声RKHS设定下为高斯过程汤普森采样建立了最坏情况简单遗憾上界 $O(N^{-\nu/d}\sqrt{\log N})$ 及匹配的下界，证明对数惩罚项是该算法的固有代价。 |
| [^62] | [A Generalized McDiarmid Inequality: Sample Reuse and Non-Uniform Unbounded Differences](https://arxiv.org/abs/2610.17159) | 本文提出了McDiarmid不等式的一种新颖广义形式，能够同时刻画训练样本复用的收益并处理无界且非均匀依赖的差分函数，并将其应用于基于分数的生成模型以获得更紧的误差界。 |
| [^63] | [Byzantine-Robust Federated RAG via Aligned Calibration and Fixed-Membership Conformal Prediction](https://arxiv.org/abs/2609.33037) | 该论文提出一种对拜占庭节点鲁棒的联邦检索增强生成方法，利用“校准与查询两个阶段中诚实节点相同”这一关键观察，通过对齐校准与固定成员保形预测，在部分节点于两个阶段均可能虚假上报评分的情况下，仍能以预设概率保证返回的答案集合包含正确答案。 |
| [^64] | [Connecting Score Matching, Maximum Likelihood, and Expectation-Maximization in Mixed Linear Regression](https://arxiv.org/abs/2609.05688) | 该论文在混合线性回归中建立了得分匹配损失与最大似然估计及期望最大化（EM）算子之间的理论联系，证明了基于扩散的估计器能收敛到真实参数并达到最大似然估计的高斯极限。 |
| [^65] | [Common-Center Geometry and Certified Radial Reconstruction for Energy-Form Full Conformal Regions](https://arxiv.org/abs/2608.24964) | 本文证明了在对称性和凸性条件下，能量形式全共形预测区域呈星形，且对于幂距离在β≥1时具有确定性几何性质，同时指出候选评分凸性不足以保证连通性。 |
| [^66] | [Fair Multi-View Determinantal Coresets via Adaptive NEPv](https://arxiv.org/abs/2608.18181) | 本文提出了一种公平多视角行列式选择方法，通过平滑目标函数并松弛到Stiefel流形，解决了多视角多样性平衡问题，并推导出自适应非线性特征值求解算法。 |
| [^67] | [Trajectory inference via Acceleration Matching](https://arxiv.org/abs/2608.03916) | 提出了一种名为加速度匹配（AM）的新算法，通过将插值问题提升到相空间并回归到显式条件加速度场，仅使用位置数据即可高效生成符合给定边缘分布的随机平滑轨迹，避免了昂贵的预处理步骤和训练过程中的轨迹仿真。 |
| [^68] | [Reflected Schr\"odinger Bridge Matching](https://arxiv.org/abs/2607.03626) | 本文提出了一种部分免模拟的训练框架，使反射薛定谔桥能够像流匹配一样高效训练，在保证生成样本不越出数据域的同时几乎不增加额外计算开销。 |
| [^69] | [Efficient Adaptive Data Acquisition via Pretrained Belief Representations](https://arxiv.org/abs/2606.25197) | POLAR 利用预训练预测基础模型作为信念状态编码器，将表示学习与策略学习解耦，为贝叶斯实验设计、贝叶斯优化和主动学习提供了统一的摊销式策略学习框架。 |
| [^70] | [Generalized nonparametric regression in reproducing kernel Hilbert spaces: Consistency and rates of convergence](https://arxiv.org/abs/2606.22993) | 该论文建立了再生核希尔伯特空间中正则化M-估计的全面理论，证明了凸与非凸损失下估计量的存在性及凸损失下的精确收敛速度，并在张量积Sobolev空间中解释了此类估计量规避维数灾难的机制。 |
| [^71] | [Operator Calculus for Population-Based Optimization: Modular Convergence and Finite-Population Guarantees](https://arxiv.org/abs/2606.14289) | 本文提出一种面向基于种群优化的算子微积分框架，使经过独立验证的更新规则效应可以模块化地组合，为收敛性分析提供可复用的构建模块，并给出有限评估预算下的收敛保证。 |
| [^72] | [Data assimilation for subsurface flow using latent diffusion model parameterization: performance of ensemble-Kalman and Monte Carlo techniques](https://arxiv.org/abs/2606.11140) | 该论文系统比较了基于潜在扩散模型参数化的地下水流数据同化中模型空间与潜在空间的ESMDA方法，揭示了关键权衡：模型空间更新虽能显著降低不确定性但产生地质上不真实的后验模型，而潜在空间更新则能保持地质合理性。 |
| [^73] | [Kernel Renormalization in Bayesian Deep Neural Networks: the Equivalent Wishart Ansatz in the Proportional Regime](https://arxiv.org/abs/2605.29684) | 本文提出等价Wishart拟设来刻画贝叶斯深度神经网络中分层经验核的主导随机涨落，从而在比例宽度机制下通过重整化NNGP核与大偏差分析来预测其泛化性能。 |
| [^74] | [Matching Rates and Optimal Allocation for Federated Probe-Logit Distillation under Heterogeneous Bandwidth Budgets](https://arxiv.org/abs/2605.29642) | 本文为比特预算约束下的联邦探测-Logit蒸馏提供了首个统计保证，证明量化-平均协议的通信误差具有精确阶 K⁻¹·2⁻²ᴮ/ᵛ 且上下界匹配，并给出了异构带宽预算下的最优分配方案。 |
| [^75] | [Certified Adaptive Refresh: Anytime-Valid Monitoring for Federated Conformal RAG](https://arxiv.org/abs/2605.29139) | 提出Anytime-FC-RAG框架，通过三条可审计规则，使联邦保形RAG系统在持续检查与反复模型升级的情况下仍能实现任意时刻有效、经过认证的漏报率监控。 |
| [^76] | [Enhancing a Risk Model by Adding Transient Statistical Factors](https://arxiv.org/abs/2605.12977) | 提出了一种基于极大似然估计的系统化方法，通过改进现有因子模型并添加新的统计因子来增强第三方风险模型，从而捕捉变化的市场状态和瞬时因子等重要信息。 |
| [^77] | [Uncovering Symmetry Transfer in Large Language Models via Layer-Peeled Optimization](https://arxiv.org/abs/2605.12756) | 本文通过分析层剥离规划这一数学可解的大语言模型替代模型，首次以严格的群论框架证明：目标下一词元分布中的对称性（如循环移位不变性）会精确传递到最优模型权重与嵌入的几何结构中（如最优logit矩阵和Gram矩阵呈循环结构）。 |
| [^78] | [End-to-End Identifiable Recurrent Switching Dynamical Systems](https://arxiv.org/abs/2605.06315) | 该论文提出了基于流的ΩSDS估计器，在灵活假设下建立了广泛一类递归非线性切换动力系统的可辨识性理论，并借助期望最大化实现精确似然优化，突破了以往基于VAE的方法在理论与实践上的局限。 |
| [^79] | [Tempered Guided Diffusion](https://arxiv.org/abs/2605.03712) | 提出了温度调节引导扩散（TGD），一种基于退火序贯蒙特卡洛的免训练条件扩散采样框架，通过对粒子进行重加权、重采样和跨噪声水平传播，将计算集中于先验与观测下均合理的轨迹，从而提升采样质量与计算效率。 |
| [^80] | [Off-Policy Evaluation and Learning for Survival Outcomes Under Censoring](https://arxiv.org/abs/2603.22900) | 该论文提出了面向删失生存结果的离策略评估与学习新框架，通过引入基于删失逆概率加权的IPCW-IPS和IPCW-DR估计器来纠正删失偏差导致的系统性低估，并从理论上证明了估计器的无偏性。 |
| [^81] | [A Theoretical Comparison of No-U-Turn Sampler Variants: Necessary and Sufficient Convergence Conditions and Mixing Time Analysis under Gaussian Targets](https://arxiv.org/abs/2603.18640) | 本文首次为 NUTS 的两个主要变体 NUTS-mul 和 NUTS-BPS 推导了几何遍历性的必要与充分条件，并给出 NUTS-BPS 在标准高斯分布上的首个混合时间结果，证明两个变体具有几乎一致的定性行为。 |
| [^82] | [Learning with the Nash-Sutcliffe loss](https://arxiv.org/abs/2603.00968) | 本文从统计决策论角度刻画了Nash-Sutcliffe损失，证明在一般条件下该损失对一个与序列内离散度成反比加权的多维期望（即Nash-Sutcliffe泛函）严格一致，且该泛函通常不同于平方误差损失所诱导的期望。 |
| [^83] | [Black-Box Reliability Certification for AI Agents via Self-Consistency Sampling and Conformal Calibration](https://arxiv.org/abs/2602.21368) | 该论文提出一种仅需API访问权限的黑盒AI智能体可靠性认证方法，通过对同一查询进行K次自洽性采样并对答案频率排名应用分割共形校准，在有限样本和无分布假设条件下提供统计保证，并以单一数字量化系统-任务对的可靠性水平。 |
| [^84] | [M-estimation under Two-Phase Multiwave Sampling with Applications to Prediction-Powered Inference](https://arxiv.org/abs/2602.16933) | 提出了自适应两阶段多波抽样下的有效M估计方法，其核心创新是多波“预测-去偏”估计器，将机器学习模型的代理预测与昂贵的高质量测量数据结合，在保证统计推断无偏的同时显著提升估计效率。 |
| [^85] | [Finite-Sample Inference for Sparsely Permuted Linear Regression](https://arxiv.org/abs/2601.14872) | 该论文提出了针对置换线性回归的通用统计推断框架，通过基于重现样本方法的定位步骤将阶乘规模的置换空间缩减为小候选集，进而给出具有有限样本第一类错误控制的置换结构条件蒙特卡洛检验以及保持有效的系数推断方法。 |
| [^86] | [Robustness Quantification of Tail-trimming Effects for Interval CVaR Based Nonlinear Regression](https://arxiv.org/abs/2601.11420) | 本文从区间条件风险价值视角量化了尾截断在鲁棒非线性回归中的作用，证明该估计量当且仅当截断最大比例损失时才具备定性鲁棒性，并给出了样本污染下的PAC泛化界。 |
| [^87] | [Bayesian Multiple Multivariate Distribution-Distribution Regression](https://arxiv.org/abs/2601.02640) | 该论文提出了首个贝叶斯多多元分布-分布回归（MDDR）方法，利用切片Wasserstein重心和广义贝叶斯框架实现多元分布响应变量对多个多元分布预测变量的回归，同时提供不确定性量化与理论保证。 |
| [^88] | [LLmFPCA-detect: Calibrated Anomaly Detection with Local Evidence in Sparse Longitudinal Texts](https://arxiv.org/abs/2512.14604) | 提出LLmFPCA-detect方法，借助大语言模型将稀疏纵向文本映射为数值向量，结合稀疏多元函数型主成分分析在局部窗口内评分并校准，同时实现个体异常检测与证据时段定位，避免了全局重构导致的证据错位问题。 |
| [^89] | [Supervised Learning with In-Context Prediction](https://arxiv.org/abs/2512.09912) | 本文受上下文学习启发提出了一个监督学习框架，其核心创新是“注意力lasso”——利用监督式相似性度量为每个预测点加权训练样本，从而拟合个性化lasso模型，并通过交叉验证参数将局部模型与全局模型融合以控制复杂度。 |
| [^90] | [Text Rationalization for Robust Causal Effect Estimation](https://arxiv.org/abs/2512.05373) | 提出混杂感知的标记合理化框架CATR，利用残差独立性诊断学习稀疏的文本调整表示，缓解高维文本特征导致的正性假设违反问题，实现更鲁棒的因果效应估计。 |
| [^91] | [Statistical-computational gap in multiple Gaussian graph alignment](https://arxiv.org/abs/2512.00610) | 该论文证明了多重高斯图对齐问题存在统计-计算差距：一方面将信息论恢复阈值推广到图数量随节点数增长的更一般情形，并揭示了部分恢复与精确恢复阈值在高图数情形下发生分离；另一方面首次在低度多项式框架下给出了该问题的计算下界。 |
| [^92] | [Dual Riemannian Newton Method on Statistical Manifolds](https://arxiv.org/abs/2511.11318) | 该论文提出了对偶黎曼牛顿方法，利用信息几何中对偶仿射联络的结构实现流形上的二阶优化，克服了自然梯度等一阶方法收敛缓慢以及传统二阶算法忽视对偶联络结构的局限。 |
| [^93] | [A unifying Bayesian framework for adversarial robustness](https://arxiv.org/abs/2510.09288) | 该论文提出了一个统一的贝叶斯框架，通过显式建模攻击者的不确定性，以贝叶斯方式保护贝叶斯预测模型免受对抗攻击。 |
| [^94] | [Consistent DAG Selection for Bayesian Causal Discovery under Model Misspecification](https://arxiv.org/abs/2508.00993) | 提出了一种名为LEWIS的贝叶斯因果发现方法，通过在每个节点使用拉普拉斯工作似然，在误差分布被误设且非高斯节点未知的情况下，仍能一致地选择出恰好构成真实因果图分布等价类的最稀疏有向无环图。 |
| [^95] | [Neural Actor-Critic Methods for Hamilton-Jacobi-Bellman PDEs: Asymptotic Analysis and Numerical Studies](https://arxiv.org/abs/2507.06428) | 本文对求解高维HJB偏微分方程的神经执行者-评论者算法进行了严格的数学分析，证明了在隐藏单元数趋于无穷时训练动力学收敛到无限维常微分方程，并通过数值实验验证了方法的有效性。 |
| [^96] | [Revisit CP Tensor Decomposition: Statistical Optimality and Fast Convergence](https://arxiv.org/abs/2505.23046) | 本文从统计视角对CP张量分解的ALS算法建立了适用于任意阶数、维度和秩张量的非渐近极小极大最优误差界，并提出稳健的TASD初始化方法以提升含噪声场景下的稳定性与准确性。 |
| [^97] | [Gaussian Approximation and Multiplier Bootstrap for Stochastic Gradient Descent](https://arxiv.org/abs/2502.06719) | 本文首次为SGD算法中基于乘子自助法构造置信集建立了完全非渐近的有效性界，逼近速率高达 $1/\sqrt{n}$，且可快于Polyak-Juditsky中心极限定理所能证明的速率。 |
| [^98] | [Sampling with Adaptive Variance for Multimodal Distributions](https://arxiv.org/abs/2411.15220) | 该论文提出并分析了一类面向多峰分布的自适应方差采样算法，证明其可解释为加权Wasserstein梯度流并具有KL散度和χ²散度的指数收敛性，同时其无导数版本无需计算势函数梯度即可对非凸势的吉布斯分布进行采样。 |
| [^99] | [Learning Counterfactual Distributions via Kernel Nearest Neighbors](https://arxiv.org/abs/2410.13381) | 该论文提出了一种新颖的分布矩阵补全框架，结合基于核的最近邻分布推广方法，在存在非随机缺失数据（未观测混杂）和样本有限的条件下，学习每个单元-结果条目的多元反事实分布。 |
| [^100] | [Scalable Monte Carlo for Bayesian Learning](https://arxiv.org/abs/2407.12751) | 本书系统介绍了近十年涌现的可扩展MCMC高级方法（如随机梯度MCMC、非可逆MCMC、连续时间MCMC等），重点阐述在数据量和数据维度上均具可扩展性的贝叶斯计算技术，以满足机器学习与人工智能的应用需求。 |
| [^101] | [An interpretable alternative to the F1 measure](https://arxiv.org/abs/2311.11422) | 该论文提出了一种可解释的分类性能指标——不可区分阈值下的精确率（PIT），它不像 AUC 那样会因添加易分类的简单样本而虚高，同时还为 F1 分数赋予了文字上的解释。 |
| [^102] | [Accelerated Nonnegative Tensor Completion via Integer Programming](https://arxiv.org/abs/2211.15770) | 该论文提出一种基于整数规划的非负张量补全方法，通过混合条件梯度算法在达到信息论最优样本复杂度的同时，仅需线性于数值容差的oracle调用次数即可收敛到全局最优解，解决了以往方法在计算效率与样本需求之间的矛盾。 |
| [^103] | [Modeling Interaction Structure in High-Throughput Phenotyping in Tropical Forage Breeding Using Hidden Sparse Markov Random Fields](https://arxiv.org/abs/2204.05933) | 本文提出利用隐稀疏马尔可夫随机场驱动的高斯混合模型对无人机采集的高分辨率图像进行建模，实现热带牧草育种中高通量表型分析的植物与背景精确分割，以捕捉植株间的交互结构。 |
| [^104] | [Unfair Utilities and First Steps Towards Improving Them.](http://arxiv.org/abs/2306.00636) | 该论文提出了一个新的公平框架——考虑政策优化哪个效用，定义了信息价值公平，提出不应使用不满足这一标准的实用程序，并探讨了修改实用程序以满足此公平标准可能对最优政策产生的影响。 |

# 详细

[^1]: Muon 何时以及为何胜出：与 SGD 的复杂性理论分离

    When and Why Muon Wins: A Complexity-Theoretic Separation from SGD

    [https://arxiv.org/abs/2611.41906](https://arxiv.org/abs/2611.41906)

    本文证明了 Muon 的优势来源于优化框架与神经网络参数矩阵结构的对齐：在算子范数光滑性与核范数驻点性框架下，Muon 能达到不含维度因子的最优复杂度，从而与 SGD 形成严格的复杂性理论分离。

    

    基于（矩阵）符号函数的优化器如 Muon 在大语言模型（LLM）预训练中展现出显著的实证收益，但对其优于标准随机梯度下降（SGD）的理论解释仍然难以捉摸。一个根本性的障碍在于：在经典的欧几里得光滑性与有限方差假设下，SGD 已经是极小极大最优的，因此不存在任何最坏情形复杂度改进的空间。我们证明，一旦优化框架与神经网络参数的矩阵结构对齐，就会出现严格的复杂度分离。具体而言，我们在算子范数下研究光滑矩阵优化，通过核范数度量驻点性，并将随机梯度噪声的协方差约束在一个半正定矩阵 $\Sigma^2$ 之下。在这一表述下，我们为 Muon 建立了匹配的上下界复杂度，且不包含显式的维度因子。相比之下，我们为…（原文摘要在此处截断）证明了匹配的上下界。

    arXiv:2611.41906v1 Announce Type: cross  Abstract: Matrix-sign optimizers such as Muon show strong empirical gains in LLM pretraining, yet a theoretical explanation for their superiority over standard Stochastic Gradient Descent (SGD) remains elusive. A fundamental barrier is that under classical Euclidean smoothness and finite variance assumptions, SGD is already minimax optimal, leaving no room for any worst-case complexity improvement. We show that a strict complexity separation emerges once the optimization framework aligns with the matrix structure of neural network parameters. Specifically, we study smooth matrix optimization under the operator norm, measure stationarity via the nuclear norm, and bound the covariance of stochastic gradient noise by a positive semidefinite matrix $\Sigma^2$. Under this formulation, we establish matching upper and lower complexity bounds for Muon without explicit dimension factors. By contrast, we prove matching upper and lower bounds for both vani
    
[^2]: 安全修复的动态：以 Linux 内核为例

    Security Fix Dynamics: the Case of the Linux Kernel

    [https://arxiv.org/abs/2611.41856](https://arxiv.org/abs/2611.41856)

    本文通过对 Linux 内核完整历史的大规模实证分析，首次量化了漏洞发现与修复的动态规律——2018 至 2025 年间该过程高度稳定（修复规模小、后续修复数按提交规模的约 0.7 次幂增长并随时间对数累积、各年龄代码的修复率近乎恒定），而随着 2026 年 AI 工具的广泛应用，超过六个月历史代码的修复率在九个月内上升了约三倍，表明 AI 正在显著加速漏洞的发现过程。

    

    如果 AI 正在使网络安全失去稳定，那么理解漏洞被检测与修复这一过程的动态规律就十分重要。本文利用 Linux 内核的历史数据，测量了安全修复的规模、特定年龄的代码被发现需要修复的速率，以及随着 AI 工具在 2026 年被广泛使用，该速率发生了怎样的变化。从 2018 年到 2025 年，这一过程保持稳定：修复规模很小，即便是花费多年才被发现的漏洞，其修复规模也并不更大；后续修复的期望数量随提交规模 $s$ 按 $s^{\gamma}$ 增长（$\gamma \approx 0.7$）；后续修复随流逝时间按对数比例累积；不同年龄的代码吸引修复的速率几乎恒定。大约从 2026 年初开始，在考虑了记录更加完整这一因素后，所有超过六个月历史的代码——无论是早期修复还是普通代码——其被修复速率在九个月内上升了约三倍。（原文摘要在此处截断）

    arXiv:2611.41856v1 Announce Type: cross  Abstract: If AI destabilises cybersecurity, it is important to understand the dynamics of the processes by which vulnerabilities are detected and fixed. Using the history of the Linux kernel, this paper measures the size of fixes, the rate at which code of a given age is found to need fixing, and how that rate changed in 2026 as AI tools came into wide use. From 2018 to 2025 the process was stable. Fixes were small, and no larger for bugs that had taken years to find; the expected number of follow-up fixes rose with the size $s$ of a commit as $s^{\gamma}$ with $\gamma \approx 0.7$; follow-ups accumulated in proportion to the logarithm of elapsed time; and the rate at which code of each age attracted fixes was nearly constant. From about the start of 2026 that rate rose for all code more than six months old, in earlier fixes and ordinary code alike, by a factor of about three within nine months after allowing for more complete recording. The ris
    
[^3]: 去偏草图岭回归：一种函数估计视角

    Debiasing Sketched Ridge Regression: A Functional Estimation Perspective

    [https://arxiv.org/abs/2611.41765](https://arxiv.org/abs/2611.41765)

    该论文从函数估计视角出发，利用迭代自助法和线性聚合两种重采样技术对草图岭回归进行去偏，在不增加计算复杂度的前提下实现了偏差随草图尺寸的高阶衰减。

    

    我们从函数估计的视角研究草图岭回归。草图解是二阶矩/协方差矩阵的非线性函数的代入估计量。在此框架下，我们分析了两种经典的偏差缩减原理——迭代自助法和多估计量间的线性聚合。我们证明这些基于重采样的方法能够消除低阶偏差项，并在不增加计算复杂度阶数的情况下，实现偏差关于草图尺寸的高阶衰减。具体而言，设 $A\in\mathbb{R}^{n\times r}$ 具有满列秩 $r$，草图尺寸为 $s$。对于高斯草图，$k$ 步迭代自助估计量可实现 $(\sqrt{r/s})^{k+2}$ 阶的偏差；对于使用不同草图尺寸的 $m$ 个代入估计量的线性聚合，我们对高斯草图得到了 $(\sqrt{r/s})^{m+1}$ 阶的偏差，并对常见的离散草图（包括均匀采样等）得到了相应的结果。

    arXiv:2611.41765v1 Announce Type: cross  Abstract: We study sketched ridge regression through the lens of functional estimation. The sketched solution is a plug-in estimator of a nonlinear function of a second-moment/covariance matrix. Within this framework, we analyze two classical bias-reduction principles---iterative bootstrap and linear aggregation across multiple estimators. We show that these resampling-based procedures cancel low-order bias terms and yield higher-order bias decay in the sketch size without increasing the order of the computational complexity. Concretely, let $A\in\mathbb{R}^{n\times r}$ have full column rank $r$ and let the sketch size be $s$. For Gaussian sketching, a $k$-step iterative bootstrap estimator achieves bias of order $(\sqrt{r/s})^{k+2}$. For linear aggregation over $m$ plug-in estimators with different sketch sizes, we obtain bias of order $(\sqrt{r/s})^{m+1}$ for Gaussian sketching and corresponding result for common discrete sketches, including u
    
[^4]: AI水印有效吗？

    Are AI Watermarks Valid?

    [https://arxiv.org/abs/2611.41706](https://arxiv.org/abs/2611.41706)

    该论文揭示了现有AI水印方案的两大有效性缺陷：有效性保证仅对随机密钥平均成立而非对实际部署的固定密钥成立，且基于共形的方法依赖的可交换性假设在分布偏移下会失效，导致实际部署的AI水印无法达到宣称的误报率控制水平。

    

    水印技术已成为识别AI生成内容的一种有前景的方法，能够以统计学上严格的方式控制误报率（FPR）。在这项工作中，我们表明现有的水印方案往往无法实现其宣称的控制效果。首先，许多水印方案仅在随机水印“密钥”上保证平均有效性，而实际部署需要为实际使用的固定密钥控制误报。其次，虽然文献中常用的方法是采用基于共形的方法来解决这个问题，即使用保留集来估计检测阈值并为固定密钥提供有效性保证，但这种方法严重依赖于校准数据与部署数据之间的可交换性，而即使在看似良性的分布偏移下，这种可交换性也可能失效。我们通过实证表明，这两个问题导致流行的水印方案（如目前由OpenAI部署的textGrain和SynthID）……（摘要在此处截断）

    arXiv:2611.41706v1 Announce Type: cross  Abstract: Watermarking has emerged as a promising approach to identifying AI-generated content with statistically rigorous control over false-positive rates (FPR). In this work, we show that existing watermarks often fail to achieve their advertised control. First, many watermarking schemes guarantee validity only on average over the random watermark `key', while deployment requires controlling false positives for the fixed key that is actually used. Second, while a common approach used in the literature is to employ conformal-based approaches to resolve this problem by using a held-out set to estimate a detection threshold and provide validity for a fixed key, this approach critically relies on exchangeability between calibration and deployment data, which can fail even under seemingly benign distribution shifts. We show empirically that both issues lead popular schemes such as textGrain (currently deployed by OpenAI) and SynthID (currently dep
    
[^5]: 百分之九十六的正确：评估器与现实的契合度对决策遗憾保证了什么

    Ninety-Six Percent Correct: What an Evaluator's Agreement with Reality Guarantees About Decision Regret

    [https://arxiv.org/abs/2611.41627](https://arxiv.org/abs/2611.41627)

    论文证明评估器与真实结果之间的单一相关系数对基于它做出的策略路由和部署决策几乎不提供任何有效保证（K 个策略时仅当 1−r²<2.92/K 才有意义），且现有机器人评估文献中 51 个相关系数无一能保证决策遗憾控制在最佳选择五个百分点以内。

    

    模拟器、世界模型、翻译指标和语言模型评判器被用来替代昂贵的真实结果实验。它们与真实结果的一致性通常仅以一个相关系数的形式报告，并被解读为据此进行选择的许可：SIMPLER 的代码库提供了其模拟器（通过相关系数和平均最大排名违例 MMRV 验证）作为检查点选择指标的来源。我们追问这个数字对使用该评估器所做的决策究竟保证了什么：在每个任务上使用哪个策略（路由），以及部署哪个策略（部署）。一个统计量的保证是指具有该报告值的任何评估器可能造成的最大遗憾，即相对于最佳选择所损失的真实成功率。首先，当策略数量很多时，相关系数是空洞无用的：对于 K 个策略，只有当 1-r² < 2.92/K 时它才能提供任何保证。十一篇机器人评估论文中报告的 51 个相关系数，没有一个能保证路由决策达到最佳选择五个百分点以内的效果。其中最高的为 .99……

    arXiv:2611.41627v1 Announce Type: new  Abstract: Simulators, world models, translation metrics and language-model judges stand in for expensive real outcomes. Their agreement with those outcomes is usually reported as one correlation, and read as license to choose: SIMPLER's repository offers its simulator, validated by a correlation and a mean maximum rank violation (MMRV), as a source of metrics for checkpoint selection. We ask what that number guarantees about the decisions made with the evaluator: which policy to use on each task (routing), and which policy to deploy (deployment). A statistic's guarantee is the largest regret, the real success rate lost against the best choice, that any evaluator with the reported value could cause. First, with many policies a correlation is vacuous: with K policies, it guarantees anything only if 1-r^2 < 2.92/K. None of the 51 correlations printed in eleven robot-evaluation papers guarantees routing within five points of the best. The highest, .99
    
[^6]: 一种用于稀疏高斯图模型的偏相关尖峰-厚板估计器

    A Partial Correlation Spike-and-Slab Estimator for Sparse Gaussian Graphical Models

    [https://arxiv.org/abs/2611.41577](https://arxiv.org/abs/2611.41577)

    该论文提出偏相关尖峰-厚板（PCSS）估计器，通过在偏相关系数上施加尖峰-厚板先验来估计稀疏高斯图模型，仅含一个由样本量和变量个数决定的超参数，具有尺度不变性，并可在弱耦合条件下恢复真实图结构。

    

    我们提出了稀疏高斯图模型的偏相关尖峰-厚板估计器，该方法在偏相关系数上施加尖峰-厚板先验。由于偏相关系数是有界的，厚板部分可以采用均匀分布，从而只留下一个超参数，而厚板的混合权重则从数据中推断得出。这样，较大的偏相关系数几乎不会受到惩罚，且估计出的图对变量的重新缩放具有不变性。我们通过选择超参数，使得当变量相互独立时，估计器倾向于选择空图；所选的超参数值仅取决于样本量和变量个数，因此一次拟合即可满足需求。在弱耦合条件下，并从一个能够将真实边与其他变量对区分开的初始估计出发，拟合算法能够恢复真实图的支撑集，其误差由采样误差的某个倍数所界定，且该倍数不依赖于超参数。在基于三个随……（原文摘要在此处截断）的模拟中

    arXiv:2611.41577v1 Announce Type: cross  Abstract: We propose the partial correlation spike-and-slab (PCSS) estimator of a sparse Gaussian graphical model, which places a spike-and-slab prior on the partial correlations. Because partial correlations are bounded, the slab can be uniform, leaving a single hyperparameter, while the mixture weight of the slab is inferred from the data. Large partial correlations are then nearly unpenalized, and the estimated graph is invariant to rescaling the variables. We select the hyperparameter so that, when the variables are independent, the estimator favours the empty graph. The selected value depends only on the sample size and the number of variables, so a single fit suffices. Under a weak-coupling condition, and from an initial estimate that separates true edges from other pairs, the fitting algorithm recovers the support with errors bounded by a multiple of the sampling error that does not depend on the hyperparameter. In simulations on three ra
    
[^7]: 基于亚指数LWE的Junta与决策树学习的困难性

    Hardness of Learning Juntas and Decision Trees from Subexponential LWE

    [https://arxiv.org/abs/2611.41514](https://arxiv.org/abs/2611.41514)

    该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。

    

    我们在对带误差学习（LWE）的定量困难性假设下，证明了学习junta函数与决策树的时间下界。这些下界在分布无关的可实现PAC模型中成立，即使对非正规学习器也适用。假设对某个固定常数β∈(1/2,1)，维度为n的LWE不存在具有常数优势的2^{O(n^β)}时间区分器，我们证明：对于κ(N)=Ω((log N)^{1/β−1}(log log N)^2)，N个变量上的κ(N)-junta函数以及至多含2^{κ(N)}个叶节点的决策树均不能在多项式时间内被学习。这给出了亚对数junta与亚多项式规模决策树的困难性。若将LWE假设加强为排除2^{o(n)}时间区分器，则阈值可降至κ(N)=ω(log log N · log log log N)。此外，我们在两种假设下均得到了定量的下界。特别地，在更强的假设下，我们排除了N^{o(log N/…}（注：原文摘要在此处截断）

    arXiv:2611.41514v1 Announce Type: new  Abstract: We prove time lower bounds for learning juntas and decision trees under quantitative hardness assumptions on learning with errors (LWE). Our bounds hold in the distribution-free realizable PAC model, even for improper learners. Assuming that, for some fixed $\beta\in(1/2,1)$, LWE in dimension $n$ has no $2^{O(n^\beta)}$-time distinguisher with constant advantage, we prove that for $\kappa(N)=\Omega((\log N)^{1/\beta-1}\,(\log\log N)^2)$, neither $\kappa(N)$-juntas on $N$ variables nor decision trees with at most $2^{\kappa(N)}$ leaves are polynomial-time learnable. This gives hardness for sublogarithmic juntas and subpolynomial-size decision trees. Strengthening the LWE assumption to exclude $2^{o(n)}$-time distinguishers lowers the threshold to $\kappa(N)=\omega(\log\log N\,\log\log\log N)$.   Moreover, we obtain quantitative lower bounds under both assumptions. In particular, under our stronger assumption, we rule out $N^{o(\log N/(\lo
    
[^8]: 深度生成模型中用于分布外生成的非线性表征学习

    Nonlinear Representation Learning in Deep Generative Models for Out-of-distribution Generation

    [https://arxiv.org/abs/2611.41411](https://arxiv.org/abs/2611.41411)

    该论文证明了采用ReLU架构的常用深度生成模型在多环境多样化数据上训练后，无需任何测试分布样本即可实现零样本分布外生成，其关键在于学习能够解耦训练环境差异的结构化非线性表征。

    

    我们展示了常用的深度生成模型，当在来自多个环境的充分多样化数据上训练时，能够实现分布外（OOD）生成。我们所研究的模型采用ReLU架构，不要求训练环境与测试环境之间存在相似性条件，也不需要来自测试分布的任何样本。这是一种强形式的零样本OOD生成，其实现依赖于学习结构化的非线性表征，这些表征能够解耦训练环境之间的差异。我们讨论了在概念对齐和组合泛化方面的两个应用。作为具有独立研究价值的内容，证明过程涉及一个关于由ReLU网络定义的非线性解码器的定量稳定性结果。这些结果为表征学习在有限样本上对下游应用的可证明收益奠定了理论基础。

    arXiv:2611.41411v1 Announce Type: cross  Abstract: We show how commonly used deep generative models, when trained on sufficiently diverse data from multiple environments, are capable of out-of-distribution generation. The model we study uses ReLU architectures, does not impose similarity conditions between training and testing environments, and does not require any samples from the test distribution. This is a strong form of zero-shot OOD generation that is enabled by learning structured nonlinear representations that disentangle the differences between training environments. We discuss two applications to concept alignment and compositional generalization. As a matter of independent interest, the proof involves a quantitative stability result for nonlinear decoders defined through ReLU networks. These results establish the provable benefits of representation learning on finite samples for downstream applications.
    
[^9]: 马尔可夫依赖下的黎曼样本平均近似：有限样本保证、单步精化与统计推断

    Riemannian Sample-Average Approximation under Markov Dependence: Finite-Sample Guarantees, One-Step Refinement, and Inference

    [https://arxiv.org/abs/2611.41390](https://arxiv.org/abs/2611.41390)

    该论文研究了基于单条平稳马尔可夫轨迹在紧黎曼流形上的样本平均近似，证明了有限样本误差界与极小化极大最优性，提出一步内蕴牛顿精化放宽数值精度要求，并通过批均值构造渐近有效的测地线置信区域。

    

    我们研究了在紧黎曼流形上，基于单条平稳马尔可夫轨迹对内点总体损失最小化估计子的估计与推断问题。在样本平均近似（SAA）框架下，我们在温和条件下给出了区分抽样误差与数值误差的有限样本界。对于精确SAA，我们得到了参数估计与超额风险的期望展开式及其极限分布。在每一紧流形上，精确SAA在一个跨样本量保持固定所构造的光滑模型类上达到了极小化极大的平方误差阶。我们给出了保持精确SAA极限分布的充分数值精度条件；一次内蕴牛顿校正允许使用更粗糙的局部化初始估计。对于具有正定长期得分协方差的几何遍历Harris链，在计算所得解处使用批均值方法，可在固定维度下得到渐近有效的测地线置信区域。仿真实验……

    arXiv:2611.41390v1 Announce Type: cross  Abstract: We study estimation and inference for an interior population-loss minimizer on a compact Riemannian manifold from a single stationary Markov trajectory. In the sample-average approximation (SAA) framework, finite-sample bounds distinguish sampling error from numerical error under mild conditions. For exact SAA, we obtain expectation expansions for parameter and excess risk and a limiting distribution. On every compact manifold, exact SAA attains the minimax squared-error order on a constructed smooth model class that remains fixed across sample sizes. We give sufficient numerical accuracy conditions for preserving the exact-SAA limiting distribution; one intrinsic Newton correction permits coarser localized initial estimates. For geometrically ergodic Harris chains with positive definite long-run score covariance, batch means at the computed solution yield asymptotically valid geodesic confidence regions in fixed dimension. Simulations
    
[^10]: puma·ai：品势不确定性感知动作对齐

    puma$\cdot$ai: Poomsae Uncertainty-Aware Movement Alignment

    [https://arxiv.org/abs/2611.41375](https://arxiv.org/abs/2611.41375)

    该论文提出了puma·ai，一种不确定性感知的跆拳道品势视频分析方法，通过动作级编辑对齐、近最优路径集合以及精确的前向-后向支持度测试，来判断视频是否足以可靠地支撑动作级评估。

    

    公认跆拳道品势由规定套路组成，其有序的动作天然地为视频分析提供了参考。然而，由于跟踪丢失、关节遮挡、分割错误，或表演与参考之间对齐方式的模糊性，姿态轨迹可能存在歧义。我们提出了品势不确定性感知动作对齐，这是一种共享视频分析方法，为每个套路配备由专家整理、带版本管理的参考。动作级编辑对齐允许存在未匹配的观测片段和未匹配的参考动作。一组近最优路径表示可选的对齐方案，并由一个独立的可见性测试来判断视频是否足以支持动作级评估。我们为单条边的支持度推导了精确的前向-后向测试，并在固定编辑图上界定了其对代价扰动的敏感性。对一个抽象示例的穷举枚举展示了可能多余的动作……

    arXiv:2611.41375v1 Announce Type: new  Abstract: Recognized Taekwondo Poomsae consists of prescribed forms whose ordered movements provide a natural reference for video analysis. A pose trajectory, however, can be ambiguous because of a missed track, an obscured joint, a segmentation error, or an ambiguity in how a performance aligns to the reference. We propose Poomsae Uncertainty-Aware Movement Alignment (puma$\cdot$ai), a shared video-analysis method with an expert-curated, versioned reference for each form. Movement-level edit alignment allows unmatched observed segments and unmatched reference occurrences. A set of near-optimal paths represents alternative alignments, and a separate visibility test determines whether the video supports a movement-level assessment. We derive an exact forward--backward test for individual edge support and bound its sensitivity to cost perturbations on a fixed edit graph. Exhaustive enumeration of an abstract example shows how a possible extra moveme
    
[^11]: 非嵌套最小二乘模型平均：预言机改进与自适应候选模型构建

    Non-nested least-squares model averaging: oracle improvement and adaptive candidate model construction

    [https://arxiv.org/abs/2611.40981](https://arxiv.org/abs/2611.40981)

    本文提出残差化模型平均重要性（RMAI）与逐步纳入候选的预言机路径分析，精确刻画了非嵌套最小二乘模型平均相对于模型选择的三种渐近改进情形，并证明在相关设计下少量候选模型即可保留全子集平均预言机增益中非消失的比例。

    

    我们研究非嵌套最小二乘模型平均（MA）何时能优于模型选择（MS），以及候选模型的构建如何保持这些改进。给定一种模型平均方法，一个模型对平均的贡献取决于与之组合的其他模型。我们引入残差化模型平均重要性（RMAI）来量化这种依赖关系，并分析了一条逐步纳入候选模型并重新优化平均权重的预言机路径。通过对预言机增益的精确分解，并结合模型几何结构上的条件，我们刻画了三种渐近情形：渐近等价、非消失的比例改进，以及风险阶数上的改进。我们进一步在正交性条件下建立了全子集平均预言机的有限路径逼近，并证明在相关设计下，即使是较小的候选模型集合也能保留其增益中非消失的比例。

    arXiv:2611.40981v1 Announce Type: cross  Abstract: We study when non-nested least-squares model averaging (MA) improves upon model selection (MS) and how candidate construction may preserve these improvements. Given an MA method, a model's contribution to the average depends on the other models with which it is combined. We introduce residualized model-averaging importance (RMAI) to quantify this dependence and analyze an oracle path that successively admits candidates and reoptimizes the averaging weights. Through an exact decomposition of the oracle gain, together with conditions on the model's geometric structure, we characterize three asymptotic regimes: asymptotic equivalence, nonvanishing proportional improvement, and improvement of the risk order. We further establish finite-path approximation for the all-subset averaging oracle under orthogonality and show that, under a correlated design, even small candidate collections can retain a nonvanishing fraction of its gain. These res
    
[^12]: 用于可控尾部衰减的伴随熵最优传输

    Escort Entropic Optimal Transport for Controllable Tail Decay

    [https://arxiv.org/abs/2611.40803](https://arxiv.org/abs/2611.40803)

    本文提出一种无需截断函数的伴随熵正则化新变体，可灵活实现次指数与超指数的尾部衰减调控，兼具噪声鲁棒性，并通过一阶扰动分析揭示其机制、给出统一算法以稳定重心投影等下游应用。

    

    我们讨论了伴随熵正则化（escort-entropic regularization）为最优传输计划带来的灵活的尾部衰减可调性。现有的伴随熵变体要么只允许次指数衰减，要么在最优计划的函数形式中引入截断函数，这可能会使重心投影（最优传输中一种广泛使用的下游任务）变得不稳定。为了在衰减可调性的进一步灵活性与重心投影的噪声鲁棒性之间取得平衡，我们引入了一种新的伴随熵正则化变体，它在无需截断函数的情况下即可同时实现次指数和超指数衰减。我们的一阶扰动分析定性地揭示了伴随熵正则化诱导传输计划的噪声鲁棒性和局部适应性的机制。此外，我们为各种伴随熵正则化开发了一种统一算法，并展示了衰减可调性在下游任务中的实用性……

    arXiv:2611.40803v1 Announce Type: cross  Abstract: We discuss the flexible decay tunability of the optimal transport plan brought by escort-entropic regularization. Existing variations of escort entropy allow only sub-exponential decay or introduce a cutoff function in the functional form of the optimal plan, which may destabilize the barycentric projection, a widely used downstream task of optimal transport. To balance further flexibility in the decay tunability and noise robustness in the barycentric projection, we introduce an alternative variant of the escort entropic regularization that allows both sub- and super-exponential decay without a cutoff function. Our first-order perturbation analysis qualitatively reveals the mechanism by which the escort-entropic regularization induces noise robustness and local adaptability of the transport plan. Furthermore, we develop a unified algorithm for various escort-entropic regularization and demonstrate the usefulness of decay tunability in
    
[^13]: 下一词预测的精确理论

    Exact theory of next-token prediction

    [https://arxiv.org/abs/2611.40496](https://arxiv.org/abs/2611.40496)

    本文利用统计力学和随机矩阵理论，为自注意力transformer的下一词预测构建了精确的自由能、状态方程和测试误差标度理论，并揭示了数据负载与上下文长度相互耦合的双下降现象。

    

    本文通过统计力学和随机矩阵理论研究了基于自注意力机制的transformer的下一词预测能力。我们的研究构建了在有限和无限上下文长度设置下自由能、状态方程以及测试误差标度行为的精确理论。特别是，研究揭示了零温度学习中的双下降现象，表明数据负载与上下文长度是相互耦合的。在无限上下文长度的情况下，误差恰好等同于确定性岭收缩（ridge shrinkage）所产生的误差。该理论预测了token维度有限但较大时的所有单实例学习行为。

    arXiv:2611.40496v1 Announce Type: cross  Abstract: The next-token prediction ability of self-attention-based transformer is studied by using statistical mechanics and random matrix theory. Our study constructs an exact theory of free energy, state equation, and test-error scaling behavior in both finite and infinite context-length settings. In particular, a double descent phenomenon is revealed for zero-temperature learning, suggesting that the data load and the context length are coupled. In the presence of infinite context length, the errors are exactly those of deterministic ridge shrinkage. Theory predicts all single-instance learning of finite but large token dimension.
    
[^14]: 被抑制还是已消除？语言模型遗忘的统计检验

    Suppressed or Absent? A Statistical Test for Language Model Unlearning

    [https://arxiv.org/abs/2611.40372](https://arxiv.org/abs/2611.40372)

    该论文提出了一种统计检验方法——审计者用少量被遗忘的知识对模型微调并测量其余被遗忘知识上的准确率——以严格区分语言模型中被遗忘的知识究竟是真正“消除”还是仅被“抑制”，并证明当知识真正消除时误报率可控制在设定阈值以下。

    

    遗忘方法试图让语言模型忘掉选定的知识，但少量的微调往往能使这些知识重新出现。我们探讨的问题是：当一个模型不再给出被遗忘的答案时，它是否仍然持有这些答案。我们将“已消除”定义为：模型不再携带关于被遗忘答案的任何信息——除剩余训练数据所蕴含的内容之外。基于这一定义，我们推导出一个简单的检验方法：由审计者在少量被遗忘的知识上对模型进行微调，并测量模型在其他被遗忘知识上的准确率。我们证明，当知识确已消除时，任何审计者平均而言都无法超越一个由剩余数据及其所见知识计算出的随机水平，因此误报率可以保持在选定的阈值以下。该检验能够检测出仅被“抑制”（即对模型稍作修改即可恢复）的知识，前提是存在足够多剩余数据无法蕴含的被遗忘答案。对输出、内部表示和权重的审计构成一个严格的层级结构（原文摘要在此处截断）。

    arXiv:2611.40372v1 Announce Type: new  Abstract: Unlearning methods try to make a language model forget chosen facts, yet a little fine-tuning often brings the facts back. We ask when a model that no longer gives the forgotten answers still holds them. We call knowledge absent when the model carries no information about the forgotten answers beyond what the remaining training data implies. From this definition we derive a simple test, in which an auditor fine-tunes the model on a few forgotten facts and measures its accuracy on the others. We prove that when the knowledge is absent, no auditor beats on average a chance level computed from the remaining data and the facts it is shown, so false alarms stay below a chosen rate. The test detects suppression that a short change to the model undoes, given enough forgotten answers that the remaining data does not imply. Audits of outputs, internal representations and weights form a strict hierarchy, and gradient unlearning in a model of factu
    
[^15]: 动量平滑通往梯度均衡的路径

    Momentum Smooths the Path to Gradient Equilibrium

    [https://arxiv.org/abs/2611.40286](https://arxiv.org/abs/2611.40286)

    本文证明了一类动量方法能够在与普通梯度下降基本相同的速率和假设下保持梯度均衡性质，同时有效平滑梯度下降产生的崎岖迭代路径、减弱波动性。

    

    最近的研究表明，在线梯度下降对于一大类损失函数满足一种称为“梯度均衡”的性质，即沿序列的损失梯度平均值收敛于零。通过适当选择损失函数，我们可以利用这一性质来消除预测偏差或校准预测集合等其他应用。然而，为梯度均衡而优化的梯度下降可能产生高度崎岖不平的迭代路径，这在某些问题设定中可能是不理想的。在这项工作中，我们证明了一类动量方法可以用于减弱这种波动性，同时在本质上与普通梯度下降相同的速率和假设下保持梯度均衡。我们通过在真实数据上的实验来补充这一理论，实验清楚地表明，动量在几乎等效的梯度均衡性能下提供了更大的平滑性。

    arXiv:2611.40286v1 Announce Type: cross  Abstract: Online gradient descent has recently been shown to satisfy a property called gradient equilibrium for a broad class of loss functions. This means that the average of the gradients of the losses along the sequence converges to zero. With appropriate choices of losses, we can leverage this property in order to debias predictions or calibrate prediction sets, among other applications. Meanwhile, optimizing gradient descent for gradient equilibrium can produce a highly jagged path of iterates, which may be undesirable in certain problem settings. In this work, we show that a class of momentum methods can be applied to attenuate such volatility, while maintaining gradient equilibrium at essentially the same rate and under essentially the same assumptions as ordinary gradient descent. We complement this theory by providing experiments on real data, which clearly show that momentum provides greater smoothness at nearly equivalent gradient equ
    
[^16]: 黑盒测试时个性化：最优性与协作

    Black-Box Test-Time Personalization: Optimality and Collaboration

    [https://arxiv.org/abs/2611.40278](https://arxiv.org/abs/2611.40278)

    该论文将无奖励模型情况下的黑盒语言模型测试时个性化建模为非参数上下文老虎机问题，提出自适应最近邻上置信界策略$\mathtt{(BTN)}^2$，在理论上达到匹配的遗憾上下界并揭示候选集大小的相变现象，进一步通过协作老虎机框架在相似用户间共享信息以加速个性化学习。

    

    在没有可靠奖励模型或验证器可用时，对冻结的黑盒语言模型进行个性化是困难的。我们研究了在线best-of-$K$响应选择问题：在每次交互中，模型生成一个大小为$K$的候选集合，系统从中选择一个响应呈现给用户。通过将该任务形式化为非参数随机上下文老虎机问题，我们提出了Black-Box Test-Time Nearest Neighbors，$\mathtt{(BTN)}^2$，这是一种自适应最近邻上置信界策略，能够从序列反馈中智能地学习用户偏好。我们建立了在对数因子内相互匹配的遗憾上界与下界，揭示了候选集大小$K$中存在的相变现象。为了在多个用户之间加速学习，我们将该框架扩展到协作老虎机设置，并通过首选选项的分布来刻画用户相似性，从而使相似用户之间能够进行有效的信息共享。

    arXiv:2611.40278v1 Announce Type: cross  Abstract: Personalizing a frozen black-box language model is difficult when no reliable reward model or verifier is available. We study online best-of-$K$ response selection: at each interaction, the model generates a size-$K$ candidate set, among which the system chooses one response to present. By formulating this task as a nonparametric stochastic contextual bandit problem, we propose Black-Box Test-Time Nearest Neighbors, $\mathtt{(BTN)}^2$, an adaptive nearest-neighbor upper confidence bound policy that smartly learns user preferences from sequential feedback. Matching regret upper and lower bounds are established up to logarithmic factors, revealing a phase transition in the candidate-set size~$K$. To accelerate learning across multiple users, we extend this framework to a collaborative bandit setting and characterize user similarity through the distributions of preferred choices, which allows effective information sharing among users with
    
[^17]: 二维全变差去噪的逐元素误差、风险与水平集几何

    Elementwise Error, Risk, and Level-Set Geometry for Two-Dimensional Total Variation Denoising

    [https://arxiv.org/abs/2611.40270](https://arxiv.org/abs/2611.40270)

    该论文为二维全变差去噪建立了由正则化偏差、边界效应和角点效应构成的逐元素误差界，证明了逐元素风险界在最坏情形下（对数因子内）紧致，刻画了大误差顶点形成的角单调阶梯区域几何，并给出了均方误差阶为 σ²(k/N)^(3/4) 的界及匹配下界。

    

    我们研究了分片常数网格信号的二维全变差（TV）去噪中的逐元素误差、全局风险以及大误差的几何结构。我们的逐元素误差界包含三个组成部分：正则化偏差、边界效应和角点效应；后两者取决于到信号边界的水平和垂直距离。在独立 N(0,σ²) 噪声下，逐元素风险界在最坏情形下（关于信号取值）在对数因子范围内是紧的。在超过一个显式阈值后，每个信号常数方块中的大误差顶点会形成至多四个角单调的阶梯区域，且每个区域上的误差符号保持恒定。对于一个被划分为 k 个有界长宽比矩形的 N 顶点网格，一个显式的确定性正则化参数可给出阶为 σ²(k/N)^(3/4) 的均方误差界（在对数因子范围内），并配有匹配的下界。

    arXiv:2611.40270v1 Announce Type: cross  Abstract: We study elementwise error, global risk, and the geometry of large errors for two-dimensional total variation (TV) denoising of piecewise-constant grid signals. Our elementwise error bounds have three components: regularization bias, side effects, and corner effects; the latter two depend on the horizontal and vertical distances to the boundary. Under independent \(N(0,\sigma^2)\) noise, the elementwise risk bounds are sharp up to logarithmic factors in the worst case over signal values. Above an explicit threshold, the large-error vertices in each square where the signal is constant form at most four corner-monotone staircase regions, with a constant error sign on each region.   For a grid of \(N\) vertices partitioned into \(k\) rectangles of bounded aspect ratio, an explicit deterministic regularization parameter gives a mean squared error bound of order \(\sigma^2(k/N)^{3/4}\), up to logarithmic factors. A matching lower bound on r
    
[^18]: 先认证再重校准：稀有网络数据流中标签偏移EM的精确支持度检验

    Certify Before Recalibrating: Exact Support Tests for Label-Shift EM in Rare Web Streams

    [https://arxiv.org/abs/2611.40223](https://arxiv.org/abs/2611.40223)

    本文提出在重校准之前对标签偏移EM进行精确支持度检验，通过一次性遍历分数即可判断拟合事件率是否超过设定下限，并从理论上证明当平均分数几率不超过源几率时EM恰好收敛于零。

    

    一个模型可以为审查工作对案例进行排序，但仍可能误判工作量。今天的分数是否支持足够多的事件来填满一个审查队列？对于具有非平坦似然函数的二元标签偏移期望最大化（EM）问题，只需对分数进行一次遍历，即可判断拟合的事件发生率是否超过所选定的最小值（即下限）。该检验在分数和源流行率固定的情况下，在该内部下限处评估经典似然导数。从任意内部起点出发，当平均分数几率不超过源几率时，EM恰好收敛于零。对于多类别情形，当似然函数倾向于某个被排除的类别时，我们构建了一个改进步骤。我们在三个数据流（法人识别编码注册库、SEC Form D备案文件和Kickstarter）中，跨30个周期测试了两个预测器：逐记录模型和聚合比率表。60个估计中低于观测率至少99%的全部17个估计均在零处取得EM最优解。其中一个逐记录注册库估计通过了检验

    arXiv:2611.40223v1 Announce Type: new  Abstract: A model can rank cases for review and still misjudge the workload. Do today's scores support enough events to fill a review queue? For binary label-shift expectation maximization (EM) with a nonflat likelihood, one pass through the scores shows whether the fitted event rate exceeds a chosen minimum, or floor. The test evaluates the classical likelihood derivative at that interior floor with scores and source prevalence fixed. From any interior start, EM converges to zero exactly when mean score odds do not exceed source odds. For multiple classes, we construct an improving step when the likelihood favors an excluded class. We tested two predictors, a per-record model and an aggregate rate table, over 30 periods in three streams: the Legal Entity Identifier registry, SEC Form D filings, and Kickstarter. All 17 of the 60 estimates at least 99 percent below the observed rate had an EM optimum at zero. One per-record registry estimate passed
    
[^19]: 用于在线高斯过程的变分正交随机特征

    Variational Orthogonal Random Features for Online Gaussian Processes

    [https://arxiv.org/abs/2611.40135](https://arxiv.org/abs/2611.40135)

    本文提出层次行列式点过程先验，通过概率性排斥实现频率矩阵的软正交约束以促进频谱多样性，并证明常用的弗罗贝尼乌斯范数正交惩罚项是该先验证据下界的二阶近似，从而赋予其贝叶斯解释。

    

    随机傅里叶特征为大规模数据集和数据流中的高斯过程提供了高效的近似方法。标准随机傅里叶特征独立地抽取频率，在特征数量有限的情况下，这些抽取的频率往往会聚集在一起，导致频谱的某些部分未被覆盖。正交随机特征通过硬约束或正则化项来减少这种冗余，但这些方法缺乏贝叶斯解释。在本文中，我们提出了一种层次行列式点过程先验，它通过概率性排斥来促进频谱多样性，并对频率矩阵起到软正交先验的作用。我们证明该先验诱导出麦克斯韦-玻尔兹曼谱密度，其对应于输入域中的带通墨西哥帽核。我们还证明了广泛使用的弗罗贝尼乌斯范数正交性惩罚项是H-DPP证据下界的二阶近似，这为该惩罚项提供了概率性的解释……

    arXiv:2611.40135v1 Announce Type: new  Abstract: Random Fourier features (RFFs) provide an efficient approximation of Gaussian processes (GPs) for large data sets and data streams. Standard RFFs draw the frequencies independently, and with a finite number of features these draws often cluster and leave parts of the spectrum uncovered. Orthogonal random features reduce this redundancy by hard constraints or by regularizers that lack a Bayesian interpretation. In this paper, we propose a hierarchical determinantal point process (H-DPP) prior that promotes spectral diversity through probabilistic repulsion and acts as a soft orthogonality prior on the frequency matrix. We show that the prior induces a Maxwell--Boltzmann spectral density, which corresponds to a band-pass Mexican hat kernel in the input domain. We also show that the widely used Frobenius-norm orthogonality penalty is a second-order approximation of the H-DPP evidence lower bound, which gives this penalty a probabilistic int
    
[^20]: 决策可观测强化学习：定价审计、经验证结果与可认证记忆

    Decision-Observable Reinforcement Learning: Priced Audits, Verified Outcomes, and Certified Memory

    [https://arxiv.org/abs/2611.40092](https://arxiv.org/abs/2611.40092)

    该论文形式化了决策可观测强化学习（DORL）框架——学习者可付费购买揭示隐藏事件的审计与验证结果的验证器并得到遗憾证书，理论上证明监督记忆的审计成本仅为 γ^{-2} 阶、远低于从验证结果学习的 γ^{-2k} 阶，并据此提出了带双重稳健经验证回报的循环策略梯度算法 DORL-PPO。

    

    许多序贯决策依赖于早在决策之前就已出现线索的隐藏事实，而真正重要的结果只有付出代价才能被检验。我们形式化了决策可观测强化学习（DORL）。学习者可以看到一个免费但可能有偏的代理信号，可以购买审计来揭示回合期间发生的隐藏事件，也可以购买验证器在事后揭示结果。它为每个回合、每次审计和每个标签付费，并返回一个带有针对最优全历史策略的遗憾证书的策略。对于有限多个候选世界，我们推导出了认证的精确领先成本。对于一类结果为早期报告的 k 个含噪奇偶校验之乘积的问题，从经验证结果中学习的成本为 γ^{-2k} 阶，而监督记忆的审计成本仅为 γ^{-2} 阶。这启发了 DORL-PPO——一种带有双重稳健经验证回报、并将审计回复作为辅助目标的循环策略梯度方法……

    arXiv:2611.40092v1 Announce Type: new  Abstract: Many sequential decisions depend on hidden facts cued long before the decision, and the outcome that matters can be checked only at a cost. We formalize decision-observable reinforcement learning (DORL). The learner sees a free but possibly biased proxy, can buy audits that reveal hidden events during an episode, and can buy a verifier that reveals the outcome afterwards. It pays for every episode, audit, and label, and returns a policy with a certificate on its regret against the best full-history policy. For finitely many candidate worlds we derive the exact leading cost of certification. For a class in which the outcome is a product of $k$ noisy parities of early reports, learning from verified outcomes costs order $\gamma^{-2k}$, whereas audits that supervise the memory cost order $\gamma^{-2}$. This motivates DORL-PPO, a recurrent policy-gradient method with a doubly-robust verified return, audit replies as auxiliary targets for the
    
[^21]: 识别与估计具有隐藏混杂的线性高斯因果模型的最稀疏表示

    Identifying and estimating sparsest representations of linear Gaussian causal models with hidden confounding

    [https://arxiv.org/abs/2611.39959](https://arxiv.org/abs/2611.39959)

    该论文证明，在隐藏混杂稀疏且有向结构与误差协方差均未知的线性高斯结构方程模型中，最小化有向边与双向边的联合计数通常可识别出包含真实参数的最稀疏正则表示，并且一大类连续饱和惩罚可在总体层面精确实现这一最稀疏解，而 $\ell_1$ 惩罚则可能失效。

    

    我们研究了当有向结构和误差协方差均未知时，具有稀疏隐藏混杂的线性高斯结构方程模型的识别与估计问题。尽管观测等价的表示可以构成连续统，但只要生成图是无弓形的，或更一般地其协方差映射为一般有限对一的，最小化有向边与双向边的联合计数通常会产生一个包含生成参数的有限正则表示集合。每一个这样的表示在代数上（因而在马尔可夫意义上）都与生成图等价，即使竞争表示包含弓形。在紧致定义域上，一大类连续的饱和惩罚项恰好在这些最稀疏表示处最小化总体似然，而 $\ell_1$ 惩罚则可能偏离生成马尔可夫等价类，即使对于标准化变量也是如此。对于固定维度，阈值化的近似全局……（摘要截断）

    arXiv:2611.39959v1 Announce Type: cross  Abstract: We study identification and estimation of linear Gaussian structural equation models with sparse hidden confounding when both the directed structure and the error covariance are unknown. Although observationally equivalent representations can form continua, minimizing the joint count of directed and bidirected edges generically yields a finite set of regular representations containing the generating parameter whenever the generating graph is bow-free, or more generally has a generically finite-to-one covariance map. Every such representation is algebraically, hence Markov, equivalent to the generating graph, even when competitors contain bows. On a compact domain, a broad family of continuous saturated penalties minimizes the population likelihood exactly at these sparsest representations, whereas an $\ell_1$ penalty can leave the generating Markov class, even for standardized variables. For fixed dimension, thresholded approximate glo
    
[^22]: 散布捷径可以逆转AdamW相对于L2正则化的优势

    Spreading a Shortcut Can Reverse AdamW's Advantage over L2

    [https://arxiv.org/abs/2611.39920](https://arxiv.org/abs/2611.39920)

    本文发现将相同的虚假捷径信号从4个坐标分散到196个坐标上会逆转AdamW与SGD+L2的相对优势——在匹配训练损失下，AdamW的准确率优势（高出29.9个百分点）会翻转为劣势（低22.9个百分点），揭示了优化器的几何偏好取决于捷径信号的空间分布而非其内容本身。

    

    两个捷径可以携带完全相同的信号，但对优化器而言却意味着不同的东西。我研究了MNIST上的一个两层ReLU网络，其中包含一个虚假捷径，该捷径以0.95的概率与标签一致，并且无论它占据4个还是196个额外的输入坐标，其ℓ2范数都相同。对于采用耦合ℓ2正则化的SGD来说，这两种情况只是不同正交基下的同一个问题，并且在迁移初始权重的情况下，其预测结果完全一致。但对于AdamW来说，它们是两个不同的问题。在训练损失匹配的条件下，当四坐标捷径在测试时被反转时，AdamW比SGD+L2的准确率高29.9个百分点；而当捷径分散到196个坐标上时，AdamW的准确率反而低22.9个百分点。用Xie和Li在全批量AdamW中发现的ℓ∞盒约束替换普通SGD的ℓ2球投影，可以重现这两种相反的结果，而一个双特征线性模型也精确地表现出同样的逆转现象。

    arXiv:2611.39920v1 Announce Type: new  Abstract: Two shortcuts can carry exactly the same signal and still mean different things to an optimiser. I study a two-layer ReLU network on MNIST with a spurious shortcut that agrees with the label with probability 0.95 and has the same $\ell_2$ norm whether it occupies 4 or 196 extra input coordinates. For SGD with coupled $\ell_2$ regularisation the two cases are the same problem in different orthonormal bases, and with transported initial weights its predictions coincide. For AdamW they are different problems. At matched training loss, AdamW is 29.9 percentage points more accurate than SGD+L2 when the four-coordinate shortcut is reversed at test time, and 22.9 points less accurate when the shortcut is spread over 196 coordinates. Replacing the $\ell_2$-ball projection of plain SGD with the $\ell_\infty$ box that Xie and Li identified for full-batch AdamW reproduces both signs, and a two-feature linear model shows the same reversal exactly. T
    
[^23]: 基于因果网络的投资组合优化

    Portfolio Optimisation with Causal Networks

    [https://arxiv.org/abs/2611.39911](https://arxiv.org/abs/2611.39911)

    该论文提出了一类利用因果图边方向信息的新型层次化投资组合配置器，并将因果图相比相关矩阵带来的性能提升分解为骨架结构与边方向两个组成部分进行评估。

    

    层次化投资组合配置器通常以收益率相关矩阵作为输入，但相关性并不包含方向或因果性的概念。因果发现算法可以提供有向无环图（DAG），该图可分解为骨架（哪些资产相互关联）和边的方向（哪些资产影响哪些资产）。本文探讨用因果图替换层次化配置中的相关矩阵是否能提升性能，以及这种提升中有多少来自骨架而非边的方向。我将同一个DAG输入两类配置器：一类仅使用图的骨架，另一类是同时利用边方向的新配置器系列。通过将它们相互比较并与标准的层次风险平价（HRP）进行比较，将图的影响分解为两个组成部分。我在2007-2024年间标普500指数的99个资产子集上估计了这一分解，使用了四种估计（摘要在此处截断）。

    arXiv:2611.39911v1 Announce Type: cross  Abstract: Hierarchical portfolio allocators typically take the return correlation matrix as their input, but correlation carries no notion of direction or causality. Causal discovery algorithms supply this as a directed acyclic graph (DAG), which can be decomposed into a skeleton (which assets are linked) and edge orientations (which assets affect which). This paper asks whether replacing the correlation matrix in hierarchical allocation with a causal graph improves performance, and how much of any improvement comes from the skeleton rather than the orientations. I feed an identical DAG to two classes of allocators: one that uses only the graph's skeleton, and a new family that also uses its edge orientations. Comparing them with each other and with standard Hierarchical Risk Parity (HRP) decomposes the effect of the graph into its two components. I estimate this decomposition on a 99-asset subset of the S&P 500 over 2007-2024, with four estimat
    
[^24]: 算法稳定性 I：希尔伯特空间中的集中性

    Algorithmic Stability I: Concentration in Hilbert Space

    [https://arxiv.org/abs/2611.39677](https://arxiv.org/abs/2611.39677)

    该论文建立了希尔伯特空间取值的相依随机变量和的集中不等式（L_p 范数被 15p 倍坐标敏感度矩阵的 Frobenius 范数控制，且下界匹配），并据此为确定性与随机稳定算法推导出去除 log n 因子、以方差替代二阶矩的更优泛化界。

    

    我们研究由独立观测构造的、取值于可分离希尔伯特空间的 n 个相依随机变量之和的集中性。在两个条件中心化条件下，我们证明对于每个 p≥2，其和的 L_p 范数被 15p‖Ω‖_F 所控制，其中 Ω 是坐标敏感度矩阵。我们建立了与该估计在通用常数意义下相匹配的下界：对于任意敏感度矩阵在 p=2 时成立，对于均匀敏感度则在 2≤p≤n 的整个范围内成立。对于具有有界损失的确定性一致稳定算法，我们建立了相匹配的矩界和尾界。我们针对损失和梯度推导了泛化界，去除了先前界中稳定性项的 log n 因子，并在采样项中用方差替代总体二阶矩。对于满足均方一致稳定性的随机算法，同样的改进对条件风险（摘要原文在此处被截断）……

    arXiv:2611.39677v1 Announce Type: cross  Abstract: We study concentration for sums of $n$ dependent random variables taking values in a separable Hilbert space and constructed from independent observations. Under two conditional centering conditions, we show that the $L_p$ norm of their sum is bounded by $15p\|\Omega\|_F$ for every $p\ge2$, where $\Omega$ is the matrix of coordinate sensitivities. We establish lower bounds matching this estimate up to universal constants for every sensitivity matrix at $p=2$ and for uniform sensitivities throughout $2\le p\le n$. For deterministic uniformly stable algorithms with bounded losses, we establish matching moment and tail bounds. We derive generalization bounds for losses and gradients that remove the factor $\log n$ from the stability term of previous bounds and replace population second moments by variances in the sampling term. For randomized algorithms under mean square uniform stability, the same improvements hold for the conditional ro
    
[^25]: 当时间序列基础模型在跨通道依赖下失效时

    When Time Series Foundation Models Fail Under Cross-Channel Dependence

    [https://arxiv.org/abs/2611.39397](https://arxiv.org/abs/2611.39397)

    该研究通过受控实验与真实任务发现，多元时间序列基础模型无法可靠地利用跨通道依赖信息进行预测，冗余或条件无关的输入反而会影响预测，而简单的统计基线却能恢复这些被模型忽视的关系，说明问题源于模型对可用信息的利用有限而非信息缺失。

    

    多元时间序列基础模型能够访问相关序列和协变量，但其预测是否可靠地反映了跨通道信息的预测价值仍不明确。我们通过受控合成实验和真实世界预测任务，考察了时间序列基础模型如何使用跨通道信息。我们的分析涵盖跨通道时间关系、观测通道之间的依赖结构，以及已知未来条件化和协变量可靠性的影响。研究发现，有用的跨通道关系并未一致地体现在预测中，而冗余的或条件无关的输入却仍可能影响预测结果。在相同观测上下文上拟合的统计基线能够恢复出这些模型未充分利用的关系，这表明上述不足反映的是模型对可用信息的利用有限，而非信息本身缺失。在真实世界任务中，以各模型自身的中位数……（原文摘要在此处截断）

    arXiv:2611.39397v1 Announce Type: cross  Abstract: Multivariate time series foundation models (TSFMs) can access related series and covariates, but whether their forecasts reliably reflect the predictive value of cross-channel information remains unclear. We examine how TSFMs use cross-channel information through controlled synthetic experiments and real-world forecasting tasks. Our analysis covers cross-channel temporal relationships, dependence structures among observed channels, and the effects of known-future conditioning and covariate reliability. Useful cross-channel relationships are not consistently reflected in forecasts, while redundant or conditionally irrelevant inputs can still influence predictions. Statistical baselines fitted to the same observed contexts recover the relationships that the models underuse, indicating that these shortfalls reflect limited use of available information rather than its absence. On real-world tasks, conditioning on each model's own median co
    
[^26]: DDPM的理论视角：作为精确逆时扩散的去噪过程

    A Theoretical Perspective on DDPM: The Denoising Process as an Exact Reverse-Time Diffusion

    [https://arxiv.org/abs/2611.39256](https://arxiv.org/abs/2611.39256)

    本文证明DDPM的去噪过程在代入真实初始数据 $x_0$ 时恰好等于其前向扩散过程的精确离散时间逆过程，并为离散时间前向扩散过程的精确可逆性建立了广义理论框架。

    

    扩散模型在生成模型领域取得了显著的成功，然而其离散时间去噪过程的理论基础仍未被充分理解。基于分数的SDE框架（Song and Ermon, 2019）将DDPM统一为连续时间逆时SDE的一种离散化，在该框架下，“精确性”是连续时间极限的性质，而非离散采样器的性质。本文研究一个互补的概念：相对于离散前向过程的精确性，即离散时间前向扩散过程是否容许一个由独立反向噪声序列构建的双射逆过程（Dasgupta et al., 2026）。我们首先证明，当代入真实的初始数据 $x_0$ 时，DDPM的去噪过程与DDPM前向扩散过程的精确离散时间逆过程相重合。随后，我们为离散时间前向扩散过程建立了一个广义框架……

    arXiv:2611.39256v1 Announce Type: cross  Abstract: Diffusion models have achieved remarkable success in generative models, yet the theoretical foundations of their discrete-time denoising processes remain less fully understood. The score-based SDE framework (Song and Ermon, 2019) unifies DDPM as a discretization of a continuous-time reverse-time SDE, and exactness in that framework is a property of the continuous-time limit rather than of the discrete sampler. In this paper we study a complementary notion: exactness with respect to the discrete forward process, i.e., whether the discrete-time forward diffusion process admits a bijective reverse built from an independent backward noise sequence (Dasgupta et al., 2026). We first show that the denoising process of DDPM, when the true initial data $x_0$ is substituted, coincides with the exact discrete-time reverse of the DDPM forward diffusion process. We then develop a generalized framework for discrete-time forward diffusion processes a
    
[^27]: 监督拉普拉斯嵌入：连接降维与充分降维

    Supervised Laplacian embedding: bridging dimensionality reduction and sufficient dimension reduction

    [https://arxiv.org/abs/2611.39253](https://arxiv.org/abs/2611.39253)

    本文提出一种新的监督拉普拉斯嵌入方法并为其建立统计理论，首次揭示了机器学习降维与统计学充分降维之间的内在联系，架起了两个研究领域之间的桥梁。

    

    机器学习研究中的降维方法与统计学文献中的充分降维方法在很大程度上是各自独立发展的。在本文中，我们首先提出了一种新的监督拉普拉斯嵌入方法，解决了现有方法中诸如不恰当归一化等问题。随后，我们基于一种新颖且严格的适当相似性度量定义，为所提方法的有效性建立了统计理论，该相似性度量也是拉普拉斯嵌入框架的核心。最后，我们揭示了所提出方法与流行的充分降维方法之间的内在联系，从而在文献中首次架起了机器学习降维研究与统计学充分降维研究之间的桥梁。这一联系以多种方式使两个领域同时受益：为降维方法带来了理论上的严谨性……

    arXiv:2611.39253v1 Announce Type: cross  Abstract: Dimensionality reduction in machine learning research has largely developed in isolation from sufficient dimension reduction in the statistical literature. In this paper, we first develop a new supervised Laplacian embedding method that addresses issues such as inappropriate normalization in existing approaches. We then develop statistical theory for the effectiveness of the proposed method, based on a novel, rigorous definition of an appropriate similarity measure that is also central to the framework of Laplacian embedding. Finally, we uncover the intrinsic connection between the proposed method and popular sufficient dimension reduction methods, thereby bridging the gap between machine learning research on dimensionality reduction and statistical research on sufficient dimension reduction for the first time in the literature. This connection benefits both communities in multiple ways: by bringing theoretical rigour to dimensionality
    
[^28]: 基于正则化Procrustes--DTW散度构建金融时间序列的多尺度模式字典

    Constructing Multiscale Pattern Dictionaries for Financial Time Series with a Regularized Procrustes -- DTW Divergence

    [https://arxiv.org/abs/2611.39245](https://arxiv.org/abs/2611.39245)

    本文提出结合幅度归一化、动态时间规整、垂直翻转与正则化Procrustes叠加的normProDTW散度，无监督构建跨时间尺度的金融时间序列模式字典，以更少的元素实现更准确且更多样化的价格路径重建，并提供可检查的离散化描述。

    

    金融时间序列中反复出现的局部形态在持续时间和幅度上各不相同。我们提出了normProDTW，一种结合了幅度归一化、动态时间规整（DTW）、垂直翻转和正则化Procrustes叠加的散度度量，并利用它在无监督条件下构建了一个模式字典，其中包含在从1到1,440个一分钟观测数据的不同时间尺度间共享的形态。在由富时100指数（FTSE 100）和日经225指数（Nikkei 225）成分股构建的市场序列上，该字典在重建未见过的测试期方面平均优于基于DTW、欧氏距离或k-Shape距离构建的字典，且元素之间的差异性更大；同时，仅使用约17-28个元素即可达到基于幅度归一化DTW的字典使用50个元素时的重建精度。每次模式出现都会记录其所属元素、方向、时间尺度、持续时间和波动范围，从而为价格路径提供一种可检查的离散化描述，可供语言模型使用。

    arXiv:2611.39245v1 Announce Type: new  Abstract: Financial time series exhibit recurring local shapes that differ in duration and amplitude. We propose normProDTW, a divergence that combines amplitude normalization, dynamic time warping (DTW), vertical flipping, and regularized Procrustes superimposition, and use it to construct, without supervision, a pattern dictionary of observed curves shared across timeframes from 1 to 1,440 one-minute observations. On market series built from FTSE 100 and Nikkei 225 constituents, the dictionary reconstructs an unseen test period more accurately on average than dictionaries based on DTW, Euclidean distance, or a k-Shape-based distance, with greater inter-element dissimilarity, and matches the accuracy of amplitude-normalized DTW with 50 elements using approximately 17--28 elements. Each occurrence records its element, orientation, timeframe, duration, and range, giving an inspectable discrete description of price paths that could be used by langua
    
[^29]: 广义贝叶斯框架下基于森林型树集成的密度学习方法研究

    On forest-type tree ensemble approaches to density learning under a generalized Bayesian framework

    [https://arxiv.org/abs/2611.39208](https://arxiv.org/abs/2611.39208)

    该论文在广义贝叶斯框架下提出了贝叶斯密度森林（BDF）和吉布斯密度森林（GDF）两种方法，分别通过聚合不同深度的森林和基于风险函数的吉布斯后验推断来学习森林拓扑结构，从而显著增强了树集成方法在多变量密度学习中的数据自适应性。

    

    我们研究了密度森林（DFs），这是一类为多变量密度学习设计的森林型树集成方法。密度森林是对密度函数的树形基学习器的聚合，每棵树都在原始数据的微小扰动下生长。我们研究了密度森林的偏差-方差权衡，并引入了贝叶斯和广义贝叶斯策略来增强密度森林的数据自适应性，分别称为贝叶斯密度森林（BDFs）和吉布斯密度森林（GDFs）。BDF通过依据树深度的边际后验分布聚合不同深度的森林，提高了密度森林的数据自适应性。另一方面，GDF为每个森林拓扑结构采用经验风险函数，并通过所得的吉布斯后验进行基于风险的广义贝叶斯推断，从数据中学习森林拓扑结构，从而克服了似然函数在有效量化偏差-方差权衡方面的局限性。

    arXiv:2611.39208v1 Announce Type: cross  Abstract: We study density forests (DFs), a class of forest-type tree ensembles designed for multivariate density learning. A DF is an aggregation of tree base learners for density functions, each growing under a small perturbation of the original data. We investigate the bias-variance trade-off of DFs and introduce Bayesian and generalized Bayesian strategies to enhance the data adaptivity of DFs, called Bayesian density forests (BDFs) and Gibbs density forests (GDFs), respectively. The BDF improves the data adaptivity of DFs by aggregating forests of varying depths with respect to the marginal posterior distribution on tree depth. The GDF, on the other hand, employs an empirical risk function for each forest topology and makes risk-based generalized Bayesian inference through the resulting Gibbs posterior to learn the forest topology from the data, thereby overcoming limitations of the likelihood in effectively quantifying the bias-variance tr
    
[^30]: 李群上的差分隐私

    Differential Privacy Over Lie Groups

    [https://arxiv.org/abs/2611.38992](https://arxiv.org/abs/2611.38992)

    该论文将差分隐私的概念扩展到李群，为尊重群所有对称性的双不变均值建立了差分隐私机制，并证明其敏感性与李括号密切相关。

    

    诸如流形值数据或李群值数据等复杂数据在现代统计分析中无处不在。近年来，公开可用数据的可获取性急剧增加，而这种可获取性也随之带来了对数据隐私保护的关注。隐私保护中的一项重要实践是差分隐私（DP）。尽管差分隐私文献已对再生核希尔伯特空间和黎曼流形等非欧几里得空间进行了一些研究，但仍有许多其他空间尚未被考虑。在这项工作中，我们将差分隐私的概念扩展到李群。特别地，我们为双不变均值制定了差分隐私机制。与（黎曼）Fréchet均值不同，双不变均值尊重该群的所有对称性。我们考虑了李群具有左不变度量或双不变度量的情形，并证明双不变均值的敏感性与李括号密切相关。

    arXiv:2611.38992v1 Announce Type: cross  Abstract: Complex data such as manifold or Lie group valued data is ubiquitous in modern statistical analyses. The accessibility to publicly available data has increased drastically in recent years, and this accessibility has come hand in hand with concerns for the protection of privacy of the data. A prominent practice in privacy is differential privacy (DP). While the DP literature has some investigations into non-Euclidean spaces such as reproducing kernel Hilbert spaces and Riemannian manifolds, there are many other spaces which have yet to be considered. In this work we extend the notions of differential privacy to Lie groups. Particularly, we formulate DP for the bi-invariant mean. In contrast to the (Riemannian) Fr\'echet mean, it respects all the group's symmetries. We consider the cases when the Lie group has a left-invariant metric or bi-invariant metric, and we show that the sensitivity of the bi-invariant mean is tied to the Lie brac
    
[^31]: 序贯流匹配中的轨迹重演：集中性与覆盖性

    Trajectory Replay in Sequential Flow Matching: Concentration & Coverage

    [https://arxiv.org/abs/2611.38694](https://arxiv.org/abs/2611.38694)

    本文刻画了序贯流匹配中经验速度场退化为最近邻轨迹重演的条件及其集中与覆盖行为，并证明在恒定流时间协方差下经验场受限于存储速度目标的凸包，形成无法通过重新加权克服的表示下限。

    

    最近关于序贯流匹配的研究表明，无限容量的经验速度场本质上是对存储转移的核回归器，且随着其权重集中，它会趋近于最近邻轨迹重演。我们刻画了这一现象何时发生，并识别出控制该现象的建模选择。对于高斯条件路径，我们刻画了重演现象的发生条件、其在高维情形下的行为，以及它如何依赖于存储转移的几何结构与条件路径的选择。我们进一步证明，在协方差于流时间内保持恒定的条件下，经验场始终位于存储速度目标的凸包之内，由此形成一个无法通过重新加权来克服的表示下限。在混沌系统上的实验验证了所预测的集中与覆盖行为，而有限容量实验表明神经网络可以偏离经验最小化器，其具体机制……（原文在此处截断）

    arXiv:2611.38694v1 Announce Type: cross  Abstract: Recent work on sequential flow matching shows that the infinite-capacity empirical velocity field is a kernel regressor over stored transitions, approaching nearest-neighbour trajectory replay as its weights concentrate. We characterise when this phenomenon occurs and identify which modelling choices control it. For Gaussian conditional paths, we characterise the onset of replay, its behaviour in high dimensions, and how it depends on the geometry of the stored transitions and the choice of conditional path. We further show that, under constant-in-flow-time covariance, the empirical field remains within the convex hull of the stored velocity targets, imposing a representation floor that cannot be overcome by reweighting. Experiments on chaotic systems validate the predicted concentration and coverage behaviour, while finite-capacity experiments show that neural networks can depart from the empirical minimiser, the exact mechanism of wh
    
[^32]: 上下文老虎机中因式最优传输分布鲁棒策略学习的极小极大最优性

    Minimax Optimality for Factored Optimal-Transport Distributionally-Robust Policy Learning in Contextual Bandits

    [https://arxiv.org/abs/2611.38654](https://arxiv.org/abs/2611.38654)

    该论文提出了一种基于最优传输模糊集的悲观因式分布鲁棒策略学习器，在上下文分布与奖励规律同时偏移且无需知晓行为策略和上下文分布的情况下，取得了极小极大最优的遗憾保证。

    

    离线上下文老虎机策略可能在上下文分布与奖励规律同时发生偏移的情况下被部署。我们研究了针对一类因式分解分布鲁棒优化（DRO）目标的策略学习，该目标通过相互独立的模糊集来建模上述偏移。最优传输（OT）模糊集尤其适合这一目的，因为其传输代价能够编码特定应用中偏移的严重程度。我们基于对鲁棒奖励的精确置信界开发了一个悲观（pessimistic）的OT-DRO学习器，并利用依赖分布的集中界对上下文估计进行了分析。我们的学习器既无需知晓行为策略，也无需知晓上下文分布，即可取得 $D C_{\rm rob}^\star \sqrt{\log(|\mathcal X||\mathcal A|/\delta)/n}$ 量级的遗憾。我们提出的鲁棒最优策略覆盖系数 $C_{\rm rob}^\star$ 是先前非鲁棒研究中单策略覆盖系数的自然推广。（注：原文摘要在此处截断）

    arXiv:2611.38654v1 Announce Type: cross  Abstract: Offline contextual-bandit policies may be deployed under simultaneous shifts in the context distribution and reward laws. We study policy learning for a factored distributionally robust optimization (DRO) objective that models these shifts through separate ambiguity sets. Optimal transport (OT) ambiguity sets are particularly suitable for this purpose, allowing the transport cost to encode application-specific severity of a shift. We develop a pessimistic OT-DRO learner based on sharp confidence bounds for robust rewards and analyze context estimation using a distribution-dependent concentration bound. Requiring knowledge of neither the behavior policy nor the context distribution, our learner achieves a regret of order $D C_{\rm rob}^\star \sqrt{\log(|\mathcal X||\mathcal A|/\delta)/n}$. Our robust optimal-policy coverage coefficient $C_{\rm rob}^\star$ is a natural generalization of the single-policy coverage coefficient in prior non
    
[^33]: Transformer中几何结构何时从记忆中涌现？

    When Does Geometry Emerge from Memorization in Transformers?

    [https://arxiv.org/abs/2611.38644](https://arxiv.org/abs/2611.38644)

    该研究通过受控实验发现，即使 Transformer 完美记忆了关系结构，其内部嵌入也不会自发形成几何表示，而是依赖非几何的、基于索引的表示方式。

    

    Transformer 模型在关系型任务上常常表现出结构化的内部表示，这通常被解读为一种几何组织。先前的工作通过可视化或基于性能的分析记录了这类结构，但并未分离验证“仅凭完美记忆是否就能产生几何表示”这一问题。本文利用由典型图拓扑定义的合成关系世界开展了一项受控研究，明确训练 Transformer 完美记忆关系结构，且不施加任何偏向或抑制几何性的约束，进而考察几何表示是否会作为结果自然涌现。在链、环、正则图和星形图等各类图结构上，模型均达到了完美的记忆准确率，但其内部嵌入既没有系统地保留全局距离，也没有保留局部邻域结构，这表明模型依赖的是非几何的、基于索引的表示。通过对嵌入进行针对最短……（原文此处被截断）

    arXiv:2611.38644v1 Announce Type: cross  Abstract: Transformer models often show structured internal representations on relational tasks, which are often interpreted as geometric organization. Prior work documents such structure via visualization or performance-based analyses, but does not isolate whether perfect memorization alone yields geometric representations. Here, we conduct a controlled study using synthetic relational worlds defined by canonical graph topologies, explicitly training Transformers to perfectly memorize relational structure without imposing constraints that favor or discourage geometry, and examining whether geometric representations arise as a consequence.   Across chains, cycles, regular graphs, and star graphs, models achieve perfect memorization accuracy while internal embeddings do not systematically preserve either global distances or local neighborhoods, indicating reliance on non-geometric, index-based representations. By probing embeddings against shorte
    
[^34]: 完全节点隐私的梯度下降

    Fully Node-Private Gradient Descent

    [https://arxiv.org/abs/2611.38585](https://arxiv.org/abs/2611.38585)

    本文针对每个样本同时涉及多个个体的数据场景（如邮件往来、社交互动），提出了首个满足完全节点级差分隐私的实用梯度下降训练算法，克服了标准样本级差分隐私可能泄露个体信息的问题。

    

    机器学习系统中的隐私保护通常是在假设训练样本与个体之间存在明确定义的对应关系的前提下进行分析的。然而，对于许多类型的数据，每个样本都对应着多个个体——例如，一封邮件往来“涉及”其所有参与者——并且每个个体可能贡献许多样本。在这类场景下，使用标准的样本级差分隐私（DP）训练的机器学习模型可能会泄露关于个体的大量信息。相比之下，节点级差分隐私要求：若从数据集中移除某个个体及其所有被归因于该个体的样本，训练出的模型应表现相似。该术语源于将数据集视为一个图，其中节点表示个体，样本被视为连接个体的边。众所周知，对于大多数图统计量而言，实现节点级差分隐私极具挑战性，因此迄今为止尚无满足完全节点级差分隐私的实用机器学习训练算法，尽管……

    arXiv:2611.38585v1 Announce Type: cross  Abstract: Privacy protections in machine learning systems (ML) are typically analyzed assuming a well-defined map from training examples to individuals. However, for many types of data, each example corresponds to several individuals---e.g., an email thread is ``about'' all of its participants---and each individual may contribute many examples. In such settings, ML models trained with standard, example-level differential privacy (DP) can leak substantial information about individuals. \emph{Node-level} DP, in contrast, asks that a trained model look similar if we remove an individual and all their attributed examples from the dataset. The terminology comes from viewing the dataset as a graph in which nodes are individuals and examples are viewed as edges connecting individuals. Node DP is known to be challenging to achieve for most graph statistics, and there have thus far been no practical ML training algorithms that satisfy full node DP, thoug
    
[^35]: 使用先验数据拟合网络在一秒内完成贝叶斯稳定同位素混合模型的拟合

    Fitting Bayesian stable isotope mixing models in under a second with prior-data fitted networks

    [https://arxiv.org/abs/2611.38583](https://arxiv.org/abs/2611.38583)

    本文提出MixSIARPFN，用在MixSIAR自身模型模拟数据上预训练的先验数据拟合网络替代MCMC采样，将贝叶斯稳定同位素混合模型的后验推断从几分钟至几小时缩短到一秒以内，且准确率损失仅约3%–4%。

    

    贝叶斯混合模型（最广泛通过MixSIAR软件实现）是从稳定同位素和其他生物示踪剂中估计饮食与来源比例的标准方法。MixSIAR通过马尔可夫链蒙特卡洛（MCMC）拟合每个模型，耗时从几分钟到几小时不等，且在标准运行长度下经常无法收敛。我们提出了MixSIARPFN，它用先验数据拟合网络（prior-data fitted networks）取代MixSIAR的MCMC：这是一类Transformer网络，在从MixSIAR自身模型和先验分布模拟出的数百万个数据集上仅需训练一次。对于新的数据集，这些网络在单次前向传递中即可返回每个饮食比例和模型参数的后验分布。这些网络覆盖了MixSIAR的模型类别，且配套的R软件包保留了MixSIAR原有的输入文件格式和函数调用方式。在400个具有已知饮食、且在开发过程中完全未被使用的模拟数据集上，对于MixSIAR常用的误差结构，MixSIARPFN的平均准确率仅比MCMC低3%至4%，其95%置信区间包含真实饮食比例的比例与MCMC相当（摘要原文在此处截断）。

    arXiv:2611.38583v1 Announce Type: cross  Abstract: Bayesian mixing models, most widely through the MixSIAR software, are the standard way to estimate diet and source proportions from stable isotopes and other biotracers. MixSIAR fits each model by Markov chain Monte Carlo (MCMC), which takes minutes to hours and often fails to converge at standard run lengths. We present MixSIARPFN, which replaces MixSIAR's MCMC with prior-data fitted networks: transformer networks trained once on millions of datasets simulated from MixSIAR's own model and priors. For a new dataset, they return the posterior distribution of every diet proportion and model parameter in a single pass. The networks cover MixSIAR's model class, and an R package keeps MixSIAR's input files and function calls. On 400 simulated datasets with known diets, held out from all development, MixSIARPFN was 3% to 4% less accurate than MCMC on average for MixSIAR's usual error structures, and its 95% intervals contained the true diet 
    
[^36]: 极小极大最优的对抗性强化学习

    Minimax Optimal Adversarial Reinforcement Learning

    [https://arxiv.org/abs/2611.38536](https://arxiv.org/abs/2611.38536)

    该论文首次证明在转移核完全对抗的MDP中可以实现次线性遗憾，通过提出依赖历史策略的AD-FTRL算法，其遗憾界达到极小极大最优。

    

    考虑转移核被对抗性选择的回合制马尔可夫决策过程（MDP），其中转移核在每个回合中都被对手对抗性地选择。先前的工作已经建立了 $\widetilde{\mathcal{O}}(\sqrt{T} + C^P)$ 的遗憾上界，其中 $T$ 是回合数，$C^P$ 量化了转移动态中对抗性变化的程度。该遗憾界可能高达 $\mathcal{O}(T)$，从而导致线性遗憾。这引出了一个根本性问题：在完全对抗性的转移核下能否实现次线性遗憾？我们对这个问题给出了肯定的回答。首先，我们证明了具有对抗性转移核的MDP的最优策略必须是依赖历史的。然后，我们设计了对抗性动态正则化跟随领导者算法（AD-FTRL），并证明该算法实现了 $\widetilde{\mathcal{O}}(\sqrt{(|\mathcal{S}||\mathcal{A}|)^K T})$ 的次线性遗憾。

    arXiv:2611.38536v1 Announce Type: cross  Abstract: Consider episodic Markov decision processes (MDPs) with adversarially chosen transition kernels, where the transition kernel is adversarially chosen at each episode. Prior works have established regret upper bounds of $\widetilde{\mathcal{O}}(\sqrt{T} + C^P)$, where $T$ is the number of episodes and $C^P$ quantifies the degree of adversarial change in the transition dynamics. This regret bound may scale as large as $\mathcal{O}(T)$, leading to a linear regret. This raises a fundamental question: \emph{Can sublinear regret be achieved under fully adversarial transition kernels?} We answer this question affirmatively. First, we show that the optimal policy for MDPs with adversarial transition kernels must be history-dependent. We then design an algorithm of Adversarial Dynamics Follow-the-Regularized-Leader (AD-FTRL), and prove that it achieves a sublinear regret of $\widetilde{\mathcal{O}}(\sqrt{(|\mathcal{S}||\mathcal{A}|)^K T})$, wher
    
[^37]: 条件扩散模型中的残差惩罚与代数补全

    Residual Penalties Versus Algebraic Completion In Conditional Diffusion

    [https://arxiv.org/abs/2611.38528](https://arxiv.org/abs/2611.38528)

    该研究在NASA OMNI太阳风数据上比较了条件扩散模型中矩一致性的残差惩罚与代数补全两种方案，发现当按验证分数选取检查点时惩罚几乎不带来收益，而联合分数最优的代数补全模型其方差预测区间校准严重不足，需通过矩截断加以改善。

    

    场分量与场幅值在每个五分钟时间区间内给出相同的均方场强。对数据缺口的各种可能重建进行矩平均则可能打破这种相等关系。那么，强制执行这种相等关系能否改进利用缺口两侧观测数据对缺失一小时数据进行条件扩散预测的效果？在美国国家航空航天局（NASA）的OMNI太阳风数据中，相对于未加惩罚的扩散模型，对不一致性施加惩罚在最终训练步降低了平均测试能量分数；而为每次拟合选择验证分数最低的训练步则几乎消除了这一差异。其中一个模型在五个预测量上计算损失并由此导出向量方差，它在五个量的联合评估中获得了最低的平均测试分数，但其关于场幅值方差的90%预测区间平均仅覆盖了40.5%的保留真值。将矩截断至五个向量所能实现的矩范围降低了平均距离……

    arXiv:2611.38528v1 Announce Type: new  Abstract: Field components and magnitudes give the same mean squared field strength in each five-minute bin. Averaging the moments across possible reconstructions of a gap can break that equality. Does enforcing it improve conditional diffusion forecasts of a missing hour from observations on either side? In the National Aeronautics and Space Administration's OMNI solar wind data, penalizing disagreement lowers the mean test energy score relative to unpenalized diffusion at the final training step. Choosing the step with the lowest validation score for each fit nearly eliminates the difference. One model computes its loss on five predicted quantities and derives vector variance from them. It has the lowest mean test score for the five quantities jointly, yet its 90% prediction intervals for the variance of field magnitude cover only 40.5% of withheld values on average. Clipping to moments attainable by five vectors reduces the mean distance betwee
    
[^38]: 机器学习极差方差预测中的估计历史与再变换

    Estimation History and Retransformation in Machine-Learning Range-Variance Forecasting

    [https://arxiv.org/abs/2611.38494](https://arxiv.org/abs/2611.38494)

    该研究通过线性回归与XGBoost的匹配比较发现，采用扩展窗口估计可将XGBoost相对于OLS的QLIKE差距减少85.45%，但线性回归仍保持更低损失，表明更长的训练历史能改善机器学习预测却不一定使其超越线性方法。

    

    更长的训练历史可以改善机器学习预测，但不一定使其比线性替代方法更准确。我们使用具有匹配预测变量、预测日期和重新拟合时间表的线性回归与极端梯度提升（XGBoost）来检验这一区别。针对21个选定工具的日度预测，目标是2020年1月2日至2026年10月28日共1,715个日期的五交易日Garman-Klass极差方差。在提供18个常用特征的情况下，采用扩展窗口而非滚动窗口估计，使实际的XGBoost-18减去OLS-18的准似然（QLIKE）差距减少了85.45%，同时线性回归仍保持较低的损失。三个预测变量的比较也给出相同的排序。用先前观察到的预测误差修正对数尺度的预测会减弱实际的历史交互作用，但这一变化的估计并不精确。此外，2020年占有符号历史交互作用的76.5%，而……（摘要在此处截断）

    arXiv:2611.38494v1 Announce Type: cross  Abstract: Longer training histories can improve a machine-learning forecast without making it more accurate than a linear alternative. We examine this distinction using linear regressions and extreme gradient boosting (XGBoost) with matched predictors, forecast dates, and refitting schedules. Daily forecasts for 21 selected instruments target five-session Garman--Klass range variance over 1,715 dates from 2 January 2020 through 28 October 2026. With 18 common supplied features, expanding rather than rolling estimation produces an $85.45\%$ reduction in the realized XGBoost-18-minus-OLS-18 quasi-likelihood (QLIKE) gap, while linear regression retains lower loss. A three-predictor comparison gives the same ranking. Correcting log-scale forecasts with previously observed forecast errors attenuates the realized history interaction, but the change is imprecisely estimated. Moreover, 2020 accounts for $76.5\%$ of the signed history interaction, while 
    
[^39]: 表示增强扩散模型

    Representation-Augmented Diffusions

    [https://arxiv.org/abs/2611.38485](https://arxiv.org/abs/2611.38485)

    提出表示增强扩散模型（RAD），通过将语义表示作为潜变量并将对齐表示反馈进去噪器，使达到同等样本质量所需的训练迭代和采样步数减少数量级，并提升数据效率。

    

    扩散模型实现了最先进的样本生成质量，但缺乏学习数据显式语义表示的内在机制。我们提出了表示增强扩散模型（RAD），这是一类新的扩散模型，通过将语义表示作为潜变量来增强去噪过程。我们为该模型推导了一个变分下界，该下界将现有的表示对齐方法作为特例涵盖其中，并启发了一个实用的训练目标。我们的框架揭示了一个现有表示对齐方法未曾利用的简单设计选择：将对齐后的表示反馈到去噪器中。这一想法相比标准扩散模型，在达到给定样本质量所需的训练迭代次数和采样步数上带来了数量级的减少，同时还提高了数据效率。例如，在无分类器引导的类条件 ImageNet 256x256 上，RAD 匹配…（原文摘要在此处被截断）

    arXiv:2611.38485v1 Announce Type: cross  Abstract: Diffusion models achieve state-of-the-art sample quality but lack an inherent mechanism to learn explicit semantic representations of the data. We propose Representation-Augmented Diffusions (RAD), a new class of diffusion models that augments the denoising process with semantic representations as latent variables. We derive a variational lower bound for this model that recovers existing representation alignment methods as special cases and motivates a practical training objective. Our framework reveals a simple design choice that existing representation alignment methods leave unused: feeding the aligned representation back into the denoiser. This idea leads to order-of-magnitude reductions in the training iterations and sampling steps needed to reach a given sample quality, along with improved data efficiency, over standard diffusion. For instance, on class-conditional ImageNet 256x256 without classifier-free guidance, RAD matches th
    
[^40]: Sinkhorn Wasserstein梯度流的长时误差界

    Long-Time Error Bounds for the Sinkhorn Wasserstein Gradient Flow

    [https://arxiv.org/abs/2611.38478](https://arxiv.org/abs/2611.38478)

    本文首次为Sinkhorn散度的Wasserstein梯度流建立了长时间误差界，证明该流在时间平均与渐近意义下均能以 $O(\varepsilon d)$ 的误差逼近目标分布，并给出了用Sinkhorn散度界定Wasserstein距离的一般性不等式。

    

    我们研究了概率测度空间上Sinkhorn散度的Wasserstein梯度流的长时间行为。在缺乏一般性收敛保证的情况下，我们探究了该流在长时间尺度上对目标分布的逼近程度。对于满足 $q_0\ll\mathcal L^d$ 的初始分布与目标分布 $q_0,p\in\Pc$，我们建立了如下界：$\limsup_{T\to\infty}T^{-1}\int_0^T W_2^2(q_t,p)\,dt\leq\varepsilon d$ 以及 $\limsup_{t\to\infty}W_2^2(q_t,p)\leq C\varepsilon d$，其中 $\varepsilon$ 为熵正则化参数，$C<5.013$ 是一个通用常数。在推导这些估计的过程中，我们还建立了一个一般性不等式，利用Sinkhorn散度来界定任意概率测度之间的二次Wasserstein距离。

    arXiv:2611.38478v1 Announce Type: cross  Abstract: We study the long-time behavior of the Wasserstein gradient flow of the Sinkhorn divergence on $\Pt$. In the absence of general convergence guarantees, we investigate how closely the flow approximates the target law at large times. For initial and target laws $q_0,p\in\Pc$ with $q_0\ll\mathcal L^d$, we establish the bounds $\limsup_{T\to\infty}T^{-1}\int_0^T W_2^2(q_t,p)\,dt\leq\varepsilon d$ and $\limsup_{t\to\infty}W_2^2(q_t,p)\leq C\varepsilon d$, where $\varepsilon$ is the entropic regularization parameter and $C<5.013$ is a universal constant. In deriving these estimates, we establish a general inequality bounding the quadratic Wasserstein distance in terms of the Sinkhorn divergence for arbitrary probability measures in $\Pt$.
    
[^41]: B$^2$OMD：未知转移与赌博机反馈下对抗性马尔可夫决策过程的近最优遗憾保证

    B$^2$OMD: Near-Optimal Regret Guarantee for Adversarial MDPs with Unknown Transitions and Bandit Feedback

    [https://arxiv.org/abs/2611.38473](https://arxiv.org/abs/2611.38473)

    本文提出B$^2$OMD算法，在未知转移和赌博机反馈的对抗性MDP中实现了 $\widetilde{\mathcal{O}}(L\sqrt{XAT})$ 遗憾，是首个在忽略对数因子意义下匹配理论下界的高效算法。

    

    我们研究具有未知转移和赌博机反馈的分段式对抗性马尔可夫决策过程。学习器在 $T$ 个回合中与一个层次化MDP交互，该MDP的时域长度为 $L$，所有层共有 $X$ 个状态，每个决策状态有 $A$ 个可选动作。此前已有若干工作研究了这一问题，但其遗憾界与 $\Omega(L\sqrt{XAT})$ 的下界 [Jin et al., 2018, Domingues et al., 2021] 之间仍存在差距。本文提出了偏差注入分块占据镜像下降算法（Bias-Injected Block Occupancy Mirror Descent, B$^2$OMD），这是一种高效算法，实现了 $\widetilde{\mathcal{O}}(L\sqrt{XAT})$ 的期望遗憾。据我们所知，这是首个在对数因子意义下匹配该下界的高效算法。我们的算法以 Jin et al. [2020] 提出的 UOB-REPS 为基础，并引入了若干额外的技术组件，包括通过价值估计向损失估计中注入偏差，以及采用保持策略固定的分块式更新方式。

    arXiv:2611.38473v1 Announce Type: new  Abstract: We study episodic adversarial Markov decision processes with unknown transitions and bandit feedback. The learner interacts for $T$ episodes with a layered MDP of horizon $L$, a total of $X$ states across all layers, and $A$ actions at each decision state. Several works have studied this problem. However, a gap remains between their regret bounds and the $\Omega(L\sqrt{XAT})$ lower bound [Jin et al., 2018, Domingues et al., 2021]. In this paper, we propose Bias-Injected Block Occupancy Mirror Descent (B$^2$OMD), an efficient algorithm that achieves $\widetilde{\mathcal{O}}(L\sqrt{XAT})$ expected regret. To our knowledge, this is the first efficient algorithm that matches the lower bound up to logarithmic factors. Our algorithm builds on UOB-REPS proposed by Jin et al. [2020] with several additional technical components, including a bias injected into the loss estimate through a value estimate, a block-wise update that holds the policy fi
    
[^42]: 过参数化隐马尔可夫模型的模型阶数选择

    Model Order Selection for Overparameterized Hidden Markov Models

    [https://arxiv.org/abs/2611.38469](https://arxiv.org/abs/2611.38469)

    本文提出行为复杂度模型阶数选择方法（BCMOS），通过结合后验状态占据率与融合发射和转移行为的相似性度量，从过参数化的HMM中区分名义状态与真实潜在结构，从而确定最优隐藏状态数。

    

    在过参数化的隐马尔可夫模型（HMM）中，额外拟合出的状态可能只是弱占据、行为冗余或不稳定的，而非代表新的动力学。因此，选择最优的隐藏状态数量需要区分名义状态与真正不同的潜在结构。我们提出了一种名为行为复杂度模型阶数选择的新方法。该方法将后验状态占据率与一个同时融合发射行为和转移行为的相似性度量相结合。该方法产生一个有效行为状态数 K_BEH，在候选阶数 K 上进行评估以形成有效复杂度曲线，并通过分段回归以及估计断点在行为权重网格上的稳定性将其转换为名义模型阶数估计。诊断实验和理论分析指出标量压缩是当前方法的一个重要局限。

    arXiv:2611.38469v1 Announce Type: cross  Abstract: In an overparameterized HMM, additional fitted states may be weakly occupied, behaviorally redundant, or unstable rather than representing new dynamics. Therefore, selecting the optimal number of hidden states requires distinguishing nominal states from genuinely distinct latent structure. We propose a novel method called the Behavioral-Complexity Model-Order Selection (BCMOS). It combines posterior state occupancy with a similarity measure that incorporates both emission and transition behaviors. The method yields an effective behavioral state count \(K_{\mathrm{BEH}}\) that is evaluated across candidate orders $K$ to form an effective-complexity curve and converted into a nominal model-order estimate using segmented regression and stability of the estimated breakpoint across a grid of behavioral weights. The diagnostic experiments and theoretical analysis identify scalar compression as an important limitation of the current procedure
    
[^43]: 基于指数机制渐近性的M估计隐私置信区域

    Private Confidence Regions for M-Estimation via Exponential Mechanism Asymptotics

    [https://arxiv.org/abs/2611.38389](https://arxiv.org/abs/2611.38389)

    本文建立了GDP指数机制下M估计的一般渐近框架，证明隐私引入的随机性渐近可忽略且在强凸损失下达到极小极大下界，并揭示了统计不确定性与机制随机性的渐近独立性。

    

    指数机制是一种基础的差分隐私机制，可用于隐私M估计。最近的研究将其扩展为满足高斯差分隐私（GDP），并改进了其在维度和样本量上的依赖关系，这促使人们对该机制的统计行为进行更深入的理解。我们为GDP指数机制下的M估计建立了一个一般的渐近框架，揭示了统计不确定性如何与指数机制引入的随机性相互作用。我们的分析表明，隐私引入的随机性在渐近意义上可以忽略不计，并在强凸损失下达到极小极大下界，同时在一般凸设置中刻画了隐私与正则化之间的内在权衡。我们进一步证明了抽样变异性和机制引入的随机性是渐近独立的，从而为数据收集后的随机化程序导出了一个一般的极限定理。

    arXiv:2611.38389v1 Announce Type: cross  Abstract: The exponential mechanism is a fundamental differential privacy mechanism, which can be used for private M-estimation. Recent work has extended it to satisfy Gaussian differential privacy (GDP) with improved dependence on dimension and sample size, motivating a deeper understanding of its statistical behavior. We develop a general asymptotic framework for M-estimation under the GDP exponential mechanism, revealing how statistical uncertainty interacts with the randomness introduced by the exponential mechanism. Our analysis shows that privacy-induced randomness is asymptotically negligible and matches minimax lower bounds under strongly convex loss, while characterizing the intrinsic trade-off between privacy and regularization in the general convex setting. We further establish that sampling variability and mechanism-induced randomness are asymptotically independent, yielding a general limit theorem for randomized post-data procedures
    
[^44]: 用于符号回归中事后帕累托重排序的数据驱动外推先验

    Data-derived extrapolation priors for post-hoc Pareto reranking in symbolic regression

    [https://arxiv.org/abs/2611.38355](https://arxiv.org/abs/2611.38355)

    提出DDEP方法，通过比较候选方程边界导数与训练数据的局部多项式估计对符号回归的帕累托候选解进行事后重排序，并形式化了“帕累托冒名者”现象，实验显示其总体性能与PySR相当，同时揭示冒名者在SRBench中更为普遍。

    

    符号回归的帕累托选择准则——PySR分数、MDL、EIC以及Ramlan等人的惩罚项——评估的是候选方程本身，而非其与观测数据的吻合程度。我们提出了DDEP，一种事后重排序器，它通过比较候选方程的边界导数与训练数据在区域边界∂D处的局部多项式估计来评估候选方程。我们还形式化了“帕累托冒名者”构型，用以描述那些在传统准则下看似最优但实际上不能很好表示数据的方程。在100次SRBench真值复现实验中，DDEP相比PySR并未表现出总体改进（两者均有60%的运行达到R²_out>0.5；目标层面结果：7胜、3平、10负）。冒名者在SRBench中（49/100）比在我们自建的基准中（22/100）更为普遍，这表明Feynman/Strogatz方程族的边界导数判别力较低，而非目标状态本身罕见。

    arXiv:2611.38355v1 Announce Type: cross  Abstract: Pareto-selection criteria for symbolic regression-PySR'score, MDL, EIC, and Ramlan et al.'s penalties-evaluate candidate equations rather than their agreement with observed data. We introduce DDEP, a post-hoc reranker that assesses candidate equations by comparing their boundary derivatives with local-polynomial estimates from training data at $\partial D$. We also formalise the Pareto-impostor configuration, which describes equations that appear optimal under conventional criteria but poorly represent the data.   On a 100-run SRBench ground-truth replication, DDEP shows no aggregate improvement over PySR (60% of runs achieve $R^2_{\mathrm{out}}>0.5$ for both; target-level results: 7 wins, 3 ties, and 10 losses). Impostors are more prevalent in SRBench (49/100) than in our self-constructed benchmark (22/100), suggesting lower boundary-derivative discriminability in Feynman/Strogatz families rather than rarity of the targeted regime.   
    
[^45]: 基于多项式回归与核回归的跨相变外推：误差界与幂律标度

    Extrapolation across Phase Transitions with Polynomial and Kernel Regression: Error Bounds and Power-Law Scaling

    [https://arxiv.org/abs/2611.38278](https://arxiv.org/abs/2611.38278)

    该论文发现多项式回归与核回归能够跨相变外推恢复未观测相的物理结构（而神经网络失败），并基于广义特征值问题（GEVP）推导出无需外推区域标签的最坏情况转移系数上界，从而在不需标注的情况下量化外推可靠性。

    

    当物理系统跨越临界点发生转变时，就会产生相变。我们研究了仅在一个相内训练的回归方法能否预测未观测相的物理性质。通过解析、数值模拟和实验相变的验证，我们发现多项式回归和核回归能够恢复未观测相的结构，而神经网络则无法做到。我们通过转移系数来量化外推的可靠性，该系数定义为外推区域上的均方误差（MSE）与训练区域上的均方误差之比。我们利用广义特征值问题（GEVP）推导出了最坏情况下转移系数的上界，而无需来自外推区域的标签。实证结果表明，在不同训练集规模和外推距离下，GEVP界都紧密地上界了经验转移系数。我们证明经验转移系数……

    arXiv:2611.38278v1 Announce Type: new  Abstract: Phase transitions occur when a physical system undergoes a transformation as it crosses a critical point. We study whether regression methods trained only in one phase can predict the physical properties of an unobserved phase. Across analytical, numerically simulated, and experimental transitions, we find that polynomial and kernel regression recover the unobserved phase structure, while neural networks fail. We quantify extrapolation reliability through the transfer coefficient, defined as the ratio of the mean squared error (MSE) on the extrapolation region to that on the training region. We use the generalized eigenvalue problem (GEVP) to derive an upper bound on the worst-case transfer coefficient without requiring labels from the extrapolation region. Empirically, the GEVP bound tightly upper bounds the empirical transfer coefficient across training-set sizes and extrapolation distance. We show that both the empirical transfer coef
    
[^46]: 用于序贯损失最小化的在线共形预测方法

    Online Conformal Prediction Methods for Sequential Loss Minimization

    [https://arxiv.org/abs/2611.38217](https://arxiv.org/abs/2611.38217)

    该论文提出了决策感知在线共形预测（DCP）方法，通过为结果构建预测集并基于预测集稳健地选择行动，从而在概率预测器校准不良的情况下依然实现序贯损失最小化。

    

    在许多在线或序贯决策问题中，目标是通过基于新揭示的特征依次采取行动来最小化损失函数之和。我们考虑这样一个场景：损失依赖于在行动之后才被揭示的类别标签，并且存在一个可用的概率分类器。一种自然的做法是考虑最佳响应行动，即计算每个行动的期望损失，然后选择最优者。然而，当预测器校准不良时，这种方法可能导致代价高昂的行动。受共形预测领域最新进展的启发，我们转而考虑另一种方法，该方法对概率预测的准确性不那么敏感。我们提出了决策感知在线共形预测（DCP），这是一种为结果构建一系列预测集，然后基于这些集合稳健地选择行动的方法。尽管现有许多在线共形预测方法……（原文在此处截断）

    arXiv:2611.38217v1 Announce Type: cross  Abstract: In many online or sequential decision-making problems, the goal is to minimize a sum of loss functions by taking actions sequentially based on newly revealed features. We consider such a setting, where the loss depends on a class label that is revealed after the action, and where a probabilistic classifier is available. A natural approach is to consider a best response action that calculates the expected loss of each action and then chooses the optimal one. However, when the predictor is miscalibrated, this approach can lead to costly actions. Motivated by advances in conformal prediction, we instead consider a different approach, which is less sensitive to the accuracy of the probabilistic predictions. We propose Decision-Aware Online Conformal Prediction (DCP), a method to construct a sequence of prediction sets for the outcomes, and then choose actions robustly based on these sets. While there are many existing methods for online co
    
[^47]: 超越嵌套采样：用于系外行星大气的摊销式贝叶斯模型比较

    Beyond Nested Sampling: Amortized Bayesian Model Comparison for Exoplanet Atmospheres

    [https://arxiv.org/abs/2611.38159](https://arxiv.org/abs/2611.38159)

    该论文提出了一种基于神经比率估计（NRE）的Savage-Dickey密度比（SDDR）方法，作为嵌套采样的可扩展机器学习替代方案，单个网络即可同时输出分子的边缘化后验和其存在与否的贝叶斯因子，从而实现系外行星大气反演中高效的摊销式贝叶斯模型比较。

    

    在系外行星上寻找生命取决于一个单一的数字：生物标志气体探测的统计显著性。然而稳健地量化这一数字十分困难：信号可能接近噪声水平，不同分子在波长上相互重叠，而要考虑每一个可能的吸收体，所需的贝叶斯分析会随着自由参数数量的增长而变得难以处理——作为标准工具的嵌套采样在参数超过大约30个时就会变得不切实际。在实践中，人们转而使用更简单的模型，但这样做有产生虚假探测结果的风险。本文为系外行星大气反演中的贝叶斯模型比较引入了一种可扩展的机器学习替代方案以取代嵌套采样：一种基于神经比率估计（NRE）的Savage-Dickey密度比（SDDR）方法。单个网络即可同时返回给定分子的边缘化后验分布以及该分子存在的贝叶斯因子 $K$，即使需要对许多其他参数进行边缘化。

    arXiv:2611.38159v1 Announce Type: cross  Abstract: The search for life on other planets hinges on a single number: the statistical significance of a biosignature gas detection. Quantifying it robustly is hard: signals may sit close to the noise level, different molecules overlap in wavelength, and the Bayesian analysis needed to account for every plausible absorber becomes intractable as the number of free parameters grows, with nested sampling, the standard tool, becoming impractical beyond roughly 30 parameters. In practice, simpler models are used instead, at the risk of spurious detections. Here, we introduce a scalable machine learning alternative to nested sampling for Bayesian model comparison in exoplanet atmosphere retrieval: a Savage-Dickey density ratio (SDDR) method based on Neural Ratio Estimation (NRE). A single network returns both the marginalized posterior of a given molecule and the Bayes factor $K$ for its presence, even when marginalizing over many other parameters.
    
[^48]: 超越组规模：Plackett-Luce监督的谱几何

    Beyond Group Size: The Spectral Geometry of Plackett-Luce Supervision

    [https://arxiv.org/abs/2611.38105](https://arxiv.org/abs/2611.38105)

    该论文的核心贡献是证明Plackett-Luce完整排序下的Fisher信息具有精确的图表示，它由经典的成对可辨别性与依赖其他候选者的“列表级暴露”两部分构成，并推导出该暴露的普适界。

    

    LLM后训练越来越多地使用候选回答的排序组，而非孤立的成对选择。但一个完整排序并不是独立成对比较的简单集合：在Plackett-Luce模型下，候选者是按顺序被依次选出的，因此只有当一对候选者的两个成员都仍留在排序中时，这一对才会贡献信息。我们证明，完整排序中的Fisher信息具有一个精确的图表示，其中包含两个性质不同的成分。第一个是经典的成对可辨别性：得分相近的候选者比排序几乎已成定局的候选者能揭示更多关于其得分差异的信息。第二个是列表级暴露：即使一对候选者自身的得分保持不变，其贡献也会随其他候选者而改变，因为其他候选者决定了这一对能共同保持“活跃”多久。我们推导了这种暴露度的普适界，并利用它们将精确的Plackett-Luce Fisher算子与……（摘要原文在此处截断）

    arXiv:2611.38105v1 Announce Type: new  Abstract: LLM post-training increasingly uses ranked groups of candidate responses rather than isolated pairwise choices. But a complete ranking is not simply a collection of independent pairwise comparisons: under the Plackett-Luce model, candidates are selected sequentially, so a pair contributes information only while both members remain in the ranking.   We show that the Fisher information in a complete ranking has an exact graph representation with two distinct ingredients. The first is classical pairwise discriminability: candidates with similar scores reveal more about their score difference than candidates whose ordering is nearly certain. The second is listwise exposure: even when a pair's own scores stay fixed, its contribution changes with the other candidates because they determine how long the pair remains jointly active. We derive universal bounds on this exposure and use them to relate the exact Plackett-Luce Fisher operator to a mu
    
[^49]: 先选择后敲除：用于紧凑生物标志物提名的多重分割特征选择方法

    Select-then-Knock: Multi-Split Feature Selection for Compact Biomarker Nomination

    [https://arxiv.org/abs/2611.37993](https://arxiv.org/abs/2611.37993)

    提出Select-then-Knock（STK）方法，通过将弹性网络稳定性选择与近似Model-X knockoff过滤结合的多重分割策略，生成紧凑且错误发现少的生物标志物候选集，并从理论上刻画了其频率聚合机制何时抑制错误、何时强化错误。

    

    生物标志物可以指导诊断和治疗决策，但从分子数据中识别出的候选标志物需要独立的实验验证。由于验证成本可能很高，提名方法应当优先产生错误发现较少的紧凑候选集。组学测量之间的相关性使这一任务变得复杂，使得在保持恢复能力的同时控制错误发现变得困难。我们提出了Select-then-Knock（STK），一种用于生物标志物提名的多重分割方法，它将弹性网络稳定性选择与近似的Model-X knockoff过滤相结合。在每次重复中，STK在一个样本子集上筛选候选特征，并在互不相交的子集上进行检验，然后保留在至少预定比例的重复中被选中的特征。我们对这种基于频率的聚合方式进行了分析，刻画了它何时能够抑制错误选择、何时会强化持续存在的错误，并推导出相关的确定性界限。

    arXiv:2611.37993v1 Announce Type: cross  Abstract: Biomarkers can guide diagnosis and treatment decisions, but candidates identified from molecular data require independent experimental validation. Because validation can be costly, nomination methods should prioritize compact candidate sets with few false discoveries. Correlations among omics measurements complicate this task, making it difficult to limit false discoveries while maintaining recovery power. We present Select-then-Knock (STK), a multi-split method for biomarker nomination that combines elastic-net stability selection with approximate Model-X knockoff filtering. In each repetition, STK screens candidates on one sample subset and tests them on a disjoint subset. It then retains features selected in at least a prespecified fraction of repetitions. We analyze this frequency-based aggregation to characterize when it suppresses false selections and when it reinforces persistent errors. We derive deterministic bounds relating a
    
[^50]: 重尾均值的极小置信区间

    Minimal Confidence Interval for heavy-tailed means

    [https://arxiv.org/abs/2611.36050](https://arxiv.org/abs/2611.36050)

    该论文通过放松anytime要求并采用组合论证，构造了与样本量无关的重尾均值置信区间，其宽度达到最优阶 $(\log(1/\delta)/n)^{\min\{1/2,\,\epsilon/(1+\epsilon)\}}$ 且渐近匹配理论下界。

    

    我们考虑一个经典问题：在重尾矩约束 $\mathbb E_{\eta}|X|^{1+\epsilon}\leq B$ 下，基于未知概率测度 $\eta$ 的独立同分布观测，构造 $(1-\delta)$ 有效的置信区间。此类问题中的自然统计量是矩约束的 Kullback–Leibler 投影 $\mathrm{KL}_{\inf}$，它同时支配着重尾老虎机问题中的遗憾下界、均值检验的错误指数以及经验似然。现有的 anytime（任意时刻）置信区间（如 \cite{thesis}）包含对样本量 $n$ 的 $2\log(n+1)$ 依赖。通过放松 anytime 要求，我们得到了与样本量无关的置信区间，并证明其稳定且最优——即渐近匹配理论下界，且宽度达到最优阶 $(\log(1/\delta)/n)^{\min\{1/2,\,\epsilon/(1+\epsilon)\}}$。我们采用了一种组合论证方法，这与 Robbins 型遗憾最小化的方法形成对比。

    arXiv:2611.36050v1 Announce Type: cross  Abstract: We consider the classical problem of constructing a $(1-\delta)$-valid confidence interval from i.i.d. observations of an unknown probability measure $\eta$ under the heavy-tailed moment constraint $\mathbb E_{\eta}|X|^{1+\epsilon}\leq B$. The natural statistic in this class is the moment-constrained Kullback--Leibler projection $\mathrm{KL}_{\inf}$, which also governs regret lower bounds in heavy-tailed bandits, error exponents of tests for the mean, and empirical likelihood. Existing anytime confidence intervals, such as \cite{thesis} contain a $2\log(n +1)$ dependence on the sample size $n$. Relaxing the anytime requirement, we obtain sample size-free confidence intervals which are provably stable and optimal, in the sense that they match the lower bound asymptotically, and have optimal width $(\log(1/\delta)/n)^{\min\{1/2,\,\epsilon/(1+\epsilon)\}}$. We employ a combinatorial argument, in contrast to Robbins-type regret minimizatio
    
[^51]: 插值神经网络下锐度感知最小化的泛化研究

    Generalization of Sharpness-Aware Minimization with Interpolating Neural Networks

    [https://arxiv.org/abs/2611.35400](https://arxiv.org/abs/2611.35400)

    本文利用算法稳定性框架，为插值神经网络中的锐度感知最小化（SAM）建立了避免维度依赖因子的泛化误差界，证明当网络宽度足够大时全批次SAM的泛化差距可控。

    

    神经网络即使在高度过参数化并完美插值训练数据的情况下，也往往表现出卓越的泛化能力。锐度感知最小化通过最小-最大化优化来寻找平坦极小值，即最小化损失函数在局部邻域内的值，从而提升泛化性能。尽管已有大量实证结果，但对插值神经网络中SAM的严格理论理解仍然有限。在本工作中，我们在自约束损失和神经网络可实现性假设下，研究了浅层网络二分类问题中的SAM，这些假设刻画了过参数化网络在实现插值的同时保持接近初始化状态的能力。利用算法稳定性框架，我们推导出了泛化误差界，避免了PAC-贝叶斯分析中典型的维度相关因子。对于全批次SAM，我们证明了当网络宽度足够大时，期望泛化差距以（摘要在此处截断）

    arXiv:2611.35400v1 Announce Type: new  Abstract: Neural networks often generalize remarkably well even when highly over-parameterized and perfectly interpolating the training data. Sharpness-Aware Minimization (SAM) improves generalization by seeking flat minima via a min-max optimization that minimizes loss in a local neighborhood. Despite empirical results, a rigorous theoretical understanding of SAM in interpolating neural networks remains limited. In this work, we study SAM for binary classification with shallow networks under a self-bounded loss and a neural network realizability assumption, which capture the ability of over-parameterized networks to interpolate while staying close to initialization.Using an algorithmic stability framework, we derive generalization error bounds that avoid the dimension-dependent factors typical of PAC-Bayesian analyses. For the full-batch SAM, we prove that when the network width is sufficiently large, the expected generalization gap is bounded by
    
[^52]: AlphaDefect：《杀戮尖塔2》的专家级AI

    AlphaDefect: Expert-Level AI for Slay the Spire 2

    [https://arxiv.org/abs/2611.31076](https://arxiv.org/abs/2611.31076)

    AlphaDefect通过PPO训练单一神经网络控制全部对局决策，在《杀戮尖塔2》最高难度下取得62-80%的胜率，远超人类玩家11-20%的水平。

    

    《杀戮尖塔2》(STS2) 是一款单人卡组构建游戏，需要在高度随机性下进行长期规划。我们提出了AlphaDefect，一个面向STS2的专家级AI系统：对于每个角色，仅用一个通过近端策略优化(PPO)训练的网络来完成单次对局中的所有决策，涵盖战斗内与战斗外的各个环节。在最高难度“飞升10”下，基于2026年11月时的两个游戏版本以及训练中从未玩过的测试种子，AlphaDefect在六个角色上使用贪婪策略时赢得62-77%的对局，使用测试时搜索时赢得68-80%的对局（每个角色经过13亿至67亿次决策的训练）；而在相同难度下，各水平人类玩家上传的对局胜率仅为11-20%。这些网络将游戏状态读取为实体记录，通过学习到的嵌入以及来自游戏数据的属性来识别每张卡牌、遗物和敌人，并结合由游戏引擎计算出的公共信息后果。消融实验显示……

    arXiv:2611.31076v1 Announce Type: new  Abstract: Slay the Spire 2 (STS2) is a single-player deck-building game that requires long-term planning under heavy randomness. We present AlphaDefect, an expert-level AI system for STS2: for each character, one network trained with proximal policy optimization (PPO) makes every decision of a run, in combat and outside it. At the highest difficulty, Ascension 10, on two versions of the game current in November 2026 and on test seeds not played in training, AlphaDefect wins 62-77% of runs across six characters with greedy play and 68-80% with test-time search, after 1.3 to 6.7 billion decisions of training per character; runs uploaded by human players of all levels are won 11-20% of the time at the same difficulty. The networks read the game as entity records that identify each card, relic and enemy through a learned embedding and attributes from the game data, together with consequences of public information computed by the engine. Ablations show
    
[^53]: 分层数据流的保形选择

    Conformal Selection for Hierarchical Streaming Data

    [https://arxiv.org/abs/2611.26328](https://arxiv.org/abs/2611.26328)

    该论文提出了面向分层数据流的无分布在线保形选择方法OHS及其带反馈变体OHSF，通过构建组间和组内的基于秩的e值并结合在线e-BH程序，将在线保形选择框架扩展到超越独立同分布/可交换数据假设的分层结构场景。

    

    许多现实世界的任务需要在感兴趣的结果被揭示之前，对是否选择候选对象做出序贯决策。在这项工作中，我们研究了分层数据背景下的在线选择问题，其中候选对象依次来自不同的总体。这将现有的在线保形选择框架扩展到了标准的独立同分布/可交换数据假设之外。主要挑战在于如何在分层数据结构下为每个候选对象序贯地构建有效的统计量。为此，我们首先开发了在线分层选择（OHS），这是一种无分布方法，能够对分层数据流进行有原则的候选选择。具体而言，我们提出了为组间和组内样本构建基于秩的e值的方法，并将平均e值应用于在线e-BH程序。随后，我们开发了带反馈的OHS（OHSF），该方法利用反馈信息提升了选择的性能。

    arXiv:2611.26328v1 Announce Type: cross  Abstract: Many real-world tasks involve making sequential decisions about whether to select candidates before their responses of interest are revealed. In this work, we address the online selection problem in the context of hierarchical data, where candidates arrive sequentially from different populations. This extends existing online conformal selection frameworks beyond the standard i.i.d./exchangeable data assumption. The primary challenge lies in constructing valid statistics for each candidate sequentially under the hierarchical data structure. To this end, we first develop Online Hierarchical Selection (OHS), a distribution-free method that enables principled candidate selection for hierarchical data streams. Specifically, we introduce methods to construct rank-based e-values for both between-group and within-group samples, and apply averaged e-values to the online e-BH procedure. We then develop OHS with feedback (OHSF), which boosts the 
    
[^54]: FedE2E：面向端到端自动驾驶的带闭环评估的一次性联邦学习

    FedE2E: One-Shot Federated Learning for End-to-End Autonomous Driving with Closed-Loop Evaluation

    [https://arxiv.org/abs/2611.24254](https://arxiv.org/abs/2611.24254)

    提出首个面向端到端自动驾驶的一次性联邦学习方法FedE2E，通过多客户端校准、锚点特征对齐和词元级共识蒸馏从异构模型中蒸馏知识，在Bench2Drive闭环评估中一次性驾驶分数达55.85，超过先前工作4.07分。

    

    联邦学习能够在不共享数据集的情况下实现协同模型训练。然而，现有的自动驾驶联邦学习方法通常需要多轮通信且缺乏闭环评估，而一次性联邦学习方法则主要专注于感知任务。为了解决这些局限性，我们提出了FedE2E，一种面向端到端自动驾驶的一次性联邦学习方法。该方法包含多客户端校准、基于锚点的特征对齐以及词元级共识蒸馏，以从异构模型中蒸馏知识。在Bench2Drive上的闭环评估证明了FedE2E在一次性和多轮联邦学习中的有效性。在一次性设置下，它取得了55.85的驾驶分数，比先前工作高出4.07分；在多轮设置下，经过五轮通信后达到60.35，是同等通信轮数下所有对比方法中的最佳性能。

    arXiv:2611.24254v1 Announce Type: new  Abstract: Federated learning enables collaborative model training without sharing datasets. However, existing federated learning methods for autonomous driving typically require multi-round communication and lack closed-loop evaluation, while one-shot methods mainly focus on perception tasks. To address these limitations, we propose \method, a one-shot federated learning method for end-to-end autonomous driving. It comprises multi-client calibration, anchor-based feature alignment, and token-wise consensus distillation to distill knowledge from heterogeneous models. Closed-loop evaluation on Bench2Drive demonstrates the effectiveness of \method in both one-shot and multi-round federated learning. In the one-shot setting, it achieves a Driving Score of 55.85, which is 4.07 points higher than prior work. In the multi-round setting, it reaches 60.35 after five communication rounds, the best performance among all compared methods under the same number
    
[^55]: 选择示例的代价：自适应上下文学习中的上下文过拟合

    The Price of Choosing Examples: Context Overfitting in Adaptive In-Context Learning

    [https://arxiv.org/abs/2611.21251](https://arxiv.org/abs/2611.21251)

    该论文首次将提示构建形式化为自适应数据分析，提出“上下文容量”概念，证明自适应选择示例的上下文学习存在 √(κ/k) 阶的泛化过拟合代价，并给出匹配下界和 PAC-贝叶斯检索规则。

    

    上下文学习通常被分析为提示中的示例在学习器被选定之前就已采样的情形。但在实际部署的系统中并非如此：示例是在看到查询和数据存储之后才被检索、过滤、重排序、编辑并反复测试的。我们通过条件随机核演算将提示构建视为自适应数据分析，从而形式化了这一差距。我们的核心量是上下文容量，即数据存储与最终提示记录之间的互信息或近似最大信息。对于任何冻结的上下文学习器和任何容量为 κ 的自适应上下文流水线，我们证明了阶为 √(κ/k) 的有限样本上下文泛化上界，其中 k 是所选示例的数量，其损失构成所报告的分数。我们证明了匹配的下界，当 log k ≪ κ ≪ k 时其常数是精确的，并推导出两种 PAC-贝叶斯检索规则：一种先（摘要在此处被截断）……

    arXiv:2611.21251v1 Announce Type: cross  Abstract: In-context learning is usually analyzed as if the examples in the prompt were sampled before the learner is chosen. In deployed systems they are not: examples are retrieved, filtered, re-ranked, edited, and repeatedly tested after seeing the query and the data store. We formalize this gap by treating prompt construction as adaptive data analysis through a conditional stochastic-kernel calculus. Our main quantity is the context capacity, the mutual information or approximate max-information between the data store and the final prompt transcript. For any frozen in-context learner and any adaptive context pipeline with capacity $\kappa$, we prove a finite-sample context generalization bound of order $\sqrt{\kappa/k}$, where $k$ is the number of selected examples whose losses form the reported score. We prove a matching lower bound, whose constant is exact when $\log k\ll\kappa\ll k$, and derive two PAC-Bayesian retrieval rules: a first-or
    
[^56]: 自适应测试时扩展的任意时刻有效PAC-Bayes证书

    Anytime-Valid PAC-Bayes Certificates for Adaptive Test-Time Scaling

    [https://arxiv.org/abs/2611.21241](https://arxiv.org/abs/2611.21241)

    本文证明了适用于自适应选择的任意时刻有效PAC-Bayes证书，使测试时扩展系统在自适应确定采样量、提示词和验证器之后仍能获得统计有效的泛化保证，且同一保证覆盖部署前的全部方案搜索过程。

    

    测试时扩展系统通常在反复检查校准集之后，才决定采样多少、使用哪个提示词，以及信任哪个验证器或聚合规则。在这种自适应选择之后，标准的验证误差界便不再有效。我们将测试时扩展方案建模为具有随机成本的随机化预测器，并证明了一个时间一致的PAC-Bayes证书，该证书同时对所有校准时刻、所有关于方案的后验混合分布，以及所有依赖数据的停止规则成立。因此，同一事件既覆盖了部署之前进行的方案搜索，也覆盖了最终报告的固定方案。对于预算和验证器的有限网格，惩罚项是熟悉的 $\log M/n$，在最坏情况下，任何在选择之后有效的证书都无法避免该惩罚项；而非均匀先验和局部化的后验混合分布可以为结构化搜索提供更紧的证书。我们将该结果专门化到自洽性方法并展示

    arXiv:2611.21241v1 Announce Type: cross  Abstract: Test-time scaling systems often choose how much to sample, which prompt to use, and which verifier or aggregation rule to trust after repeatedly inspecting a calibration set. Standard validation error bars are not valid after this adaptive selection. We model a test-time scaling recipe as a randomized predictor with a random cost and prove a time-uniform PAC-Bayes certificate that holds simultaneously over all calibration times, all posterior mixtures over recipes, and all data-dependent stopping rules. Thus the same event covers the recipe search that precedes deployment, not merely the fixed recipe finally reported. For a finite grid of budgets and verifiers, the penalty is the familiar $\log M/n$, which in the worst case no certificate valid after selection can avoid, while non-uniform priors and localized posterior mixtures can give sharper certificates for structured searches. We specialize the result to self-consistency and show 
    
[^57]: 面向潜在世界模型强化学习的密度引导自举边界

    Density-Guided Bootstrap Boundaries for Latent World-Model Reinforcement Learning

    [https://arxiv.org/abs/2610.41022](https://arxiv.org/abs/2610.41022)

    该论文提出密度引导自举边界机制，根据轨迹可靠性自适应调整想象回报的展开深度，从而在潜在世界模型强化学习中平衡模型误差累积与对评论家近似的过度依赖。

    

    潜在世界模型使强化学习智能体能够从想象的轨迹中学习策略，然而确定模型依赖的最优深度仍然是一个根本性挑战。固定的想象视野无论轨迹可靠性如何都采用统一的预测深度，导致目标值暴露于不断累积的模型误差中，或过度依赖评论家的近似。我们提出了密度引导自举边界，这是一种依赖轨迹的机制，利用分数信息引导的相对密度代理来自适应地调整想象回报的深度。该代理沿着想象路径累积由特征位移网络和噪声条件分数估计器构成的分数校正辅助场的估计散度。我们提出了两种门控机制：一种是在离散状态处停止回报展开的硬边界，另一种是将回报递归连续地转向评论家自举的软边界。两种变体都保持了……

    arXiv:2610.41022v1 Announce Type: new  Abstract: Latent world models allow reinforcement learning agents to learn policies from imagined trajectories, yet determining the optimal depth of model reliance remains a fundamental challenge. Fixed imagination horizons apply uniform prediction depths regardless of trajectory reliability, exposing target values to compounding model error or over-relying on critic approximations. We introduce density-guided bootstrap boundaries, a trajectory-dependent mechanism that adapts the depth of imagined returns using a score-informed relative density proxy. The proxy accumulates the estimated divergence of a score-corrected auxiliary field formed by a feature displacement network and a noise-conditioned score estimator along imagined paths. We propose two gating mechanisms: a hard boundary that halts return expansion at a discrete state, and a soft boundary that continuously shifts the return recursion toward critic bootstrapping. Both variants preserve
    
[^58]: 智能体分布式回归：通过智能体编写的程序进行条件密度估计

    Agentic Distributional Regression: Conditional Density Estimation through Agent-Written Programs

    [https://arxiv.org/abs/2610.37611](https://arxiv.org/abs/2610.37611)

    提出智能体分布式回归（ADR）方法，让语言模型智能体编写基于概率分布库的简短程序来估计条件密度，得到的可检验公式不仅透明可评估，还具备有限样本误差界保证。

    

    本文提出了一种利用语言模型智能体从独立同分布样本中估计条件密度的方法。该智能体将估计器编写为一个简短的程序，对于每个协变量取值，该程序返回响应变量的估计条件分布。程序由概率分布库构建而成，因此返回的分布可以是参数分布、混合分布或多变量分解，其参数由协变量的显式函数给出。由于程序中的运算和常数的数量有限，拟合的条件密度是一个可以独立于智能体进行检验和求值的公式，而模型结构和拟合程序的选择则留给智能体完成。我们将这种方法称为智能体分布式回归。将返回的程序视为一个随机的条件密度估计器，我们在显式假设条件下推导出了有限样本误差界……

    arXiv:2610.37611v1 Announce Type: cross  Abstract: In this paper we propose a method for estimating conditional densities from an iid sample using a language-model agent. The agent writes the estimator as a short program that, for each covariate value, returns the estimated conditional distribution of the response. The program is built from a library of probability distributions, so the returned law can be a parametric distribution, a mixture or a multivariate factorization, with parameters given by explicit functions of the covariates. Since the number of operations and constants in the program is limited, the fitted conditional density is a formula that can be inspected and evaluated independently of the agent, while the choice of the model structure and of the fitting procedure is left to the agent. We call this approach agentic distributional regression (ADR). Treating the returned program as a random conditional density estimator, we derive a finite-sample error bound under explic
    
[^59]: 边界几何决定加权系数约束下浅层ReLU网络的最优逼近

    Boundary Geometry Determines Optimal Shallow ReLU Approximation under Weighted Coefficient Constraints

    [https://arxiv.org/abs/2610.36854](https://arxiv.org/abs/2610.36854)

    本文通过加权变差空间将区域几何纳入输出系数约束，证明边界几何决定了浅层ReLU网络的最优逼近率：最优指数由与小边界帽相关的单一几何增长指数刻画，并为任意凸体、平面凸体、$C^2$ 凸体等给出了精确的最优多项式逼近指数。

    

    我们研究边界几何如何影响浅层ReLU神经网络在凸体 $K\subset\mathbb R^d$ 上的 $L^q$ 逼近。目标类是加权变差空间的单位球，这类空间通过将区域几何纳入输出系数的约束中，能够对经典空间进行扩展。我们为任意凸体建立了逼近误差的上界和下界，并确定了所有平面凸体及其与多面体的乘积（包括立方体和圆柱体）的最优多项式逼近指数。对于 $C^2$ 凸体，我们在一个依赖于维数且可延伸到 $q>2$ 的范围内确定了最优指数；当所有主曲率均为正时，该结果可推广到任意有限的 $q\ge2$。对于这些目标类，最优逼近指数对区域的依赖性由一个与小边界帽相关的单一几何增长指数所刻画。此外，我们还确定了保持（性能所需的）锐利权重阈值。

    arXiv:2610.36854v1 Announce Type: new  Abstract: We study how boundary geometry affects $L^q$ approximation by shallow ReLU neural networks on convex bodies $K\subset\mathbb R^d$. The target classes are unit balls of weighted variation spaces that can enlarge classical spaces by incorporating domain geometry into constraints on output coefficients. We establish upper and lower bounds for arbitrary convex bodies and determine the optimal polynomial approximation exponents for all planar convex bodies and their products with polytopes, including cubes and circular cylinders. For $C^2$ convex bodies, we determine the optimal exponents in a dimension-dependent range of $q$ extending beyond $2$. When all principal curvatures are positive, the result extends to every finite $q\ge2$. For these classes, the dependence of the optimal exponent on the domain is captured by a single geometric growth exponent associated with small boundary caps. We also identify sharp weight thresholds for retainin
    
[^60]: 基于运动学插值子学习光滑动力学

    Learning smooth dynamics via Kinematic Interpolants

    [https://arxiv.org/abs/2610.22519](https://arxiv.org/abs/2610.22519)

    该论文提出运动学插值子（KI）框架，将随机插值方法扩展至包含位置与速度测量的相空间多快照数据，从而无需模拟即可可扩展地高保真重建潜在的非线性动力学。

    

    从真实世界的实验数据中推断动力学本质上是模糊的，因为许多合理的动力系统都可以解释在测量时刻所获得的相同位置观测数据。为了对从单细胞RNA到涡旋动力学乃至鸟群集群等各类应用进行更高保真度的建模，科学观测量日益包含有助于解决这一歧义问题的速度估计信息。然而，如何以可扩展的方式、且无需模拟或不必要的近似来融入这些丰富的信息，一直是一个困难的挑战。在本文中，我们提出了运动学插值子，这是一个新颖的框架，它将开创性的随机插值方法加以扩展，以在相空间的多个快照（即同时包含位置和速度测量的观测量）之间推断非线性动力学。在实验上，我们证明在多个科学数据集上，KI 实现了对潜在动力学的卓越重建。

    arXiv:2610.22519v1 Announce Type: new  Abstract: Inferring dynamics from real-world experimental data is inherently ambiguous, as many plausible dynamical systems can explain the same positional observations at measurement times. For higher fidelity modeling of applications ranging from single-cell RNA to vortex dynamics and even flocking of birds, scientific observables increasingly also include velocity estimates that serve to resolve this issue. However, incorporating this rich information in a scalable manner, free of simulation or unnecessary approximations, has remained a difficult challenge. In this paper, we introduce Kinematic Interpolants (KI), a novel framework that extends the seminal methodology of stochastic interpolants to infer nonlinear dynamics across multiple snapshots in phase space, i.e., observables with position and velocity measurements. Empirically, we demonstrate that across several scientific datasets, KI achieves superior reconstruction of the underlying dyn
    
[^61]: 高效全局优化中高斯过程汤普森采样的收敛速率

    Convergence Rates of Gaussian Process Thompson Sampling for Efficient Global Optimization

    [https://arxiv.org/abs/2610.19925](https://arxiv.org/abs/2610.19925)

    本文首次在无噪声RKHS设定下为高斯过程汤普森采样建立了最坏情况简单遗憾上界 $O(N^{-\nu/d}\sqrt{\log N})$ 及匹配的下界，证明对数惩罚项是该算法的固有代价。

    

    高效全局优化旨在在有限的评估预算 $N$ 内找到昂贵的黑盒函数的全局最优解。我们在无噪声观测条件下研究高斯过程汤普森采样（GP-TS）的收敛速率，并假设目标函数固定于再生核希尔伯特空间（RKHS）中。对于维度为 $d$、光滑度参数为 $\nu$ 的Matérn核，我们为足够精细网格上的离散GP-TS及其连续版本建立了最坏情况下期望简单遗憾上界 $O(N^{-\nu/d}\sqrt{\log N})$。对于连续实现，我们开发了一种嵌套网格论证方法来控制整个定义域上的后验样本路径。我们进一步在固定的一维Matérn-5/2核下，为两种实现建立了匹配的下界 $\Omega(N^{-5/2}\sqrt{\log N})$，证明了对数惩罚项是标准GP-TS在此类设定中的固有特性。

    arXiv:2610.19925v1 Announce Type: cross  Abstract: Efficient global optimization aims to identify a global optimum of an expensive black-box function within a limited evaluation budget $N$. We investigate the convergence rates of Gaussian process Thompson sampling (GP-TS) under noiseless observations, assuming a fixed objective function in a reproducing kernel Hilbert space (RKHS). For Mat\'ern kernels with smoothness parameter $\nu$ in dimension $d$, we establish a worst-case expected simple-regret upper bound of $O(N^{-\nu/d}\sqrt{\log N})$ for both discrete GP-TS on sufficiently fine grids and its continuous counterpart. For the continuous implementation, we develop a nested-grid argument to control posterior sample paths over the entire domain. We further establish matching lower bounds of $\Omega(N^{-5/2}\sqrt{\log N})$ for both implementations under a fixed one-dimensional Mat\'ern-$5/2$ kernel, demonstrating that the logarithmic penalty is intrinsic to standard GP-TS in this set
    
[^62]: 广义McDiarmid不等式：样本复用与非均匀无界差分

    A Generalized McDiarmid Inequality: Sample Reuse and Non-Uniform Unbounded Differences

    [https://arxiv.org/abs/2610.17159](https://arxiv.org/abs/2610.17159)

    本文提出了McDiarmid不等式的一种新颖广义形式，能够同时刻画训练样本复用的收益并处理无界且非均匀依赖的差分函数，并将其应用于基于分数的生成模型以获得更紧的误差界。

    

    我们开发了McDiarmid集中不等式的一种新颖推广形式，并利用它得到了一致大数定律结果以及随机优化问题的误差界，这些结果同时包含两个关键特征：1）它们捕捉了在同时使用易于采样的辅助随机变量的算法中训练样本复用所带来的好处；2）它们允许单分量均值差分界定函数在感兴趣的分量上无界，同时对另一个分量具有非均匀依赖性。我们通过为基于分数的生成模型推导集中不等式来展示我们方法的实用性。这一应用自然地利用了我们新工具的两个关键特征：1）它将辅助高斯随机变量与训练样本结合使用；考虑训练样本复用可以通过有效积分消除对辅助变量的依赖，从而得到更紧的误差界。

    arXiv:2610.17159v1 Announce Type: new  Abstract: We develop a novel generalization of McDiarmid's concentration inequality and use it to obtain a uniform law of large numbers result and error bounds on stochastic optimization problems which simultaneously incorporate two key features: 1) They capture the benefit of training sample reuse in algorithms that also employ easily-sampled auxiliary random variables. 2) They allow for one-component mean-difference bounding functions which are both unbounded in the component of interest and have non-uniform dependence on another component. We demonstrate the utility of our method by deriving concentration inequalities for score-based generative modeling. This application naturally leverages both key features of our new tools: 1) It utilizes auxiliary Gaussian random variables in conjunction with the training samples; accounting for training sample reuse results in tighter error bounds by effectively integrating out the dependence on the auxilia
    
[^63]: 拜占庭鲁棒的联邦检索增强生成：基于对齐校准与固定成员保形预测

    Byzantine-Robust Federated RAG via Aligned Calibration and Fixed-Membership Conformal Prediction

    [https://arxiv.org/abs/2609.33037](https://arxiv.org/abs/2609.33037)

    该论文提出一种对拜占庭节点鲁棒的联邦检索增强生成方法，利用“校准与查询两个阶段中诚实节点相同”这一关键观察，通过对齐校准与固定成员保形预测，在部分节点于两个阶段均可能虚假上报评分的情况下，仍能以预设概率保证返回的答案集合包含正确答案。

    

    检索增强生成（RAG）通过查阅相关文档，使语言模型能够更准确地回答问题。许多有价值的文档集合（如医疗记录）因隐私法规而无法集中汇总。联邦RAG将每个文档集合保留在其所有者（即节点）处，各节点根据自身文档对候选答案进行评分，再由中央枢纽汇总这些评分。其中部分节点（称为拜占庭节点）可能已被攻破、发生故障、或被隐藏在文档中的指令误导，从而上报任意评分。保形预测以预先设定的概率返回一个包含正确答案的答案集合，其做法是在校准步骤中对已知答案的问题确定一个截止阈值。一组规模不超过事先声明上限的未知节点，可能在校准阶段和查询阶段均进行虚假上报。现有方法要么假设所有节点都是诚实的，要么仅保护校准步骤。我们观察到，在这两个步骤中诚实节点是同一批节点。因此，中央枢纽……

    arXiv:2609.33037v2 Announce Type: replace-cross  Abstract: Retrieval-augmented generation (RAG) lets language models answer questions more accurately by consulting relevant documents. Many valuable collections, such as medical records, cannot be pooled because of privacy rules. Federated RAG leaves each collection with its owner, or node, which scores candidate answers from its own documents; a central hub combines the scores. Some nodes, called Byzantine, may be compromised, faulty, or misled by instructions hidden in documents, and report arbitrary scores. Conformal prediction returns a set containing the correct answer with a chosen probability, using a cutoff set in a calibration step on questions with known answers. An unknown group of nodes, no larger than a declared bound, may misreport both in this step and at query time. Existing methods assume every node is honest or protect only the calibration step. We observe that the honest nodes are the same in both steps. The hub theref
    
[^64]: 混合线性回归中得分匹配、最大似然与期望最大化的联系

    Connecting Score Matching, Maximum Likelihood, and Expectation-Maximization in Mixed Linear Regression

    [https://arxiv.org/abs/2609.05688](https://arxiv.org/abs/2609.05688)

    该论文在混合线性回归中建立了得分匹配损失与最大似然估计及期望最大化（EM）算子之间的理论联系，证明了基于扩散的估计器能收敛到真实参数并达到最大似然估计的高斯极限。

    

    我们研究了在具有未知混合权重的混合线性回归（MLR）中响应变量的方差保持扩散问题。我们的分析将得分匹配的统计保证与固定扩散噪声水平下的损失几何结构和优化信号分离开来。KL散度将在扩散路径上积分的去噪得分匹配目标与似然函数及终端差异联系起来。在温和的正则性条件和终端调度下，所得估计器收敛于MLR的真实参数，且其缩放误差收敛到最大似然估计器的高斯极限。在固定扩散噪声水平尺度下，我们推导出一个将得分匹配损失与交叉熵和期望最大化（EM）算子联系起来的分解。该分解产生了一个与EM相关的低噪声梯度展开，其中包含潜在方差的额外修正项。在高噪声极限下，我们（摘要在此处截断）……

    arXiv:2609.05688v1 Announce Type: new  Abstract: We study variance-preserving diffusion of the response in mixed linear regression (MLR) with unknown mixing weights. Our analysis separates the statistical guarantees of score matching from the loss geometry and optimization signal at a fixed diffusion noise level. The KL divergence links the denoising score matching objective integrated over the diffusion path with the likelihood and a terminal discrepancy. Under mild regularity conditions and terminal schedule, the resulting estimator converges up to the ground truth parameters of MLR, and its scaled error converges to the Gaussian limit of the maximum-likelihood estimator. At a fixed scale of the diffusion noise level, we derive a decomposition linking the score matching loss to cross-entropy and Expectation-Maximization (EM) operators. This decomposition yields an EM-related low-noise gradient expansion with additional correction terms of latent variance. In the high-noise limit, we 
    
[^65]: 公共中心几何与能量形式全共形区域的认证径向重建

    Common-Center Geometry and Certified Radial Reconstruction for Energy-Form Full Conformal Regions

    [https://arxiv.org/abs/2608.24964](https://arxiv.org/abs/2608.24964)

    本文证明了在对称性和凸性条件下，能量形式全共形预测区域呈星形，且对于幂距离在β≥1时具有确定性几何性质，同时指出候选评分凸性不足以保证连通性。

    

    本文研究了由经验能量形式成对评分生成的全共形预测（FullCP）区域的几何性质。仅凭候选评分的凸性并不能保证FullCP区域的连通性，即使候选评分是损失函数在其第一个参数上凸的经验平均值。通过直接展开留一评分，发现能量形式评分的每个训练点比较恰好是一个成对不相似性子水平条件。在对称性、常数对角线、对角线下界以及相关Fr\'echet型目标达到的条件下，每个比较区域都包含一个公共最小化器；当比较区域为凸时，非平凡精确共形区域因此关于该点呈星形。对于幂距离$\rho_\beta(x,y)=\|x-y\|^\beta$，当$\beta\ge1$时，这种确定性几何成立，而传统能量评分在$0<\beta<2$时是严格适当的。

    arXiv:2608.24964v1 Announce Type: cross  Abstract: This note studies the geometry of full conformal prediction (FullCP) regions generated by an empirical energy-form pairwise score. Candidate-score convexity alone does not guarantee connected FullCP regions, even when the candidate score is an empirical average of a loss convex in its first argument. Direct expansion of the leave-one-out scores shows that each training-point comparison for the energy-form score is exactly a pairwise-dissimilarity sublevel condition. Under symmetry, a constant diagonal, a diagonal lower bound, and attainment of the associated Fr\'echet-type objective, every comparison region contains a common minimizer; when the comparison regions are convex, the nontrivial exact conformal region is therefore star-shaped about that same point. For power distances $\rho_\beta(x,y)=\|x-y\|^\beta$, this deterministic geometry holds for $\beta\ge1$, while the conventional energy score is strictly proper for $0<\beta<2$. In 
    
[^66]: 公平多视角行列式点过程核心集的自适应NEPv方法

    Fair Multi-View Determinantal Coresets via Adaptive NEPv

    [https://arxiv.org/abs/2608.18181](https://arxiv.org/abs/2608.18181)

    本文提出了一种公平多视角行列式选择方法，通过平滑目标函数并松弛到Stiefel流形，解决了多视角多样性平衡问题，并推导出自适应非线性特征值求解算法。

    

    arXiv:2608.18181v1 公告类型：交叉 摘要：从大型候选池中选择小而多样化的子集通常需要平衡几种不兼容的多样性概念。例如，在商标策展中，子集应同时覆盖描述商标的语言和其标识的视觉空间。单个行列式点过程（\DPP）核可能在一个视角中隐藏失败，而平均核则通过普通单核谱问题替代多视角松弛。我们提出\emph{公平多视角行列式选择}：最大化大小为$k$的子集的最弱每视角对数行列式。我们平滑此非光滑目标并将其松弛到Stiefel流形上。该松弛精确嵌入每个离散子集，但与其单视角对应不同，它通常没有闭式谱解。其平稳性条件是一个规范不变的非线性特征值问题，具有依赖于特征向量、视角自适应的权重。我们推导出一种自适应自...

    arXiv:2608.18181v1 Announce Type: cross  Abstract: Selecting a small, diverse subset from a large candidate pool often means balancing several incompatible notions of diversity. In trademark curation, for instance, a subset should cover both the language used to describe marks and the visual space of their logos. A single determinantal point process (\DPP) kernel can hide failure in one view, and averaging kernels replaces the multi-view relaxation by an ordinary single-kernel spectral problem. We formulate \emph{fair multi-view determinant selection}: maximize the weakest per-view log determinant of a size-$k$ subset. We smooth this nonsmooth objective and relax it to the Stiefel manifold. The relaxation embeds every discrete subset exactly, but unlike its single-view counterpart it has no closed-form spectral solution in general. Its stationarity condition is a gauge-invariant nonlinear eigenvalue problem with eigenvector-dependent, view-adaptive weights. We derive an adaptive self-c
    
[^67]: 基于加速度匹配的轨迹推断

    Trajectory inference via Acceleration Matching

    [https://arxiv.org/abs/2608.03916](https://arxiv.org/abs/2608.03916)

    提出了一种名为加速度匹配（AM）的新算法，通过将插值问题提升到相空间并回归到显式条件加速度场，仅使用位置数据即可高效生成符合给定边缘分布的随机平滑轨迹，避免了昂贵的预处理步骤和训练过程中的轨迹仿真。

    

    轨迹推断是许多科学领域中的一个基本问题：给定一组在离散时间点上采集的不成对观测快照，目标是生成最能拟合和插值数据的平滑轨迹。现有算法存在计算上的挑战：它们要么依赖预处理子程序来强制实现平滑性，要么依赖基于仿真的训练目标，这两种方式的计算代价都可能很高。为了克服这些限制，我们提出了一种名为加速度匹配（Acceleration Matching，\texttt{AM}）的新算法。我们的方法是将原始插值问题提升到相空间，然后回归到一个显式的条件加速度场上，该加速度场诱导出与给定边缘分布一致的随机平滑轨迹。重要的是，我们由此得到的训练算法只需要位置数据，在训练过程中避免了轨迹仿真，并且无需昂贵的预处理步骤。

    arXiv:2608.03916v2 Announce Type: replace  Abstract: Trajectory inference is a fundamental problem in many scientific domains: given a collection of unpaired snapshots of observations at discrete time points, the goal is to generate smooth trajectories that best resemble and interpolate the data. Existing algorithms exhibit computational challenges: they either rely on preprocessing subroutines to enforce smoothness or on simulation-based training objectives, both of which can be expensive. In order to overcome these limitations, we propose a new algorithm called Acceleration Matching (\texttt{AM}). Our approach consists of lifting the original interpolation problem to phase space and then regressing onto an explicit conditional acceleration field that induces random, smooth trajectories that agree with the prescribed marginals. Importantly, our resulting training algorithm only requires positional data, avoids trajectory simulation during training, and is devoid of expensive preproces
    
[^68]: 反射薛定谔桥匹配

    Reflected Schr\"odinger Bridge Matching

    [https://arxiv.org/abs/2607.03626](https://arxiv.org/abs/2607.03626)

    本文提出了一种部分免模拟的训练框架，使反射薛定谔桥能够像流匹配一样高效训练，在保证生成样本不越出数据域的同时几乎不增加额外计算开销。

    

    生成式建模的最新进展通过借鉴流匹配（flow matching）思想的部分免模拟训练方法，使得薛定谔桥（SB）在高维场景下的高效计算成为可能。然而，这些方法尚未涵盖具有反射动力学的薛定谔桥——这是一种实用的模型选择，其内置保证使得生成的样本始终保持在数据域内。现有的反射薛定谔桥替代方案依赖于基于前向-后向随机微分方程（SDE）理论的更复杂训练方式，需要昂贵的高阶导数计算并在训练过程中对完整路径进行采样。在本文中，我们引入了一个部分免模拟的框架，使反射薛定谔桥能够以类似流匹配的方式进行训练，并使用了新的采样方法和回归目标。我们通过耦合多对著名的高维图像数据集来展示我们的成果。使用反射动力学在训练过程中几乎不产生额外的墙钟时间开销。

    arXiv:2607.03626v2 Announce Type: replace  Abstract: Recent advances in generative modeling have enabled the efficient computation of Schr\"odinger bridges (SB) in high-dimensional settings by leveraging partially simulation-free training methods inspired by flow matching. However, these have not covered SBs with reflecting dynamics, a useful model choice with built-in guarantees that generated samples stay in the data domain. Existing alternatives for reflected SBs instead rely on more complex training based on forward-backward SDE theory, requiring expensive higher-order derivatives and sampling entire paths during training. In this article, we introduce a partially simulation-free framework that allows reflected SBs to be trained similarly to flow matching, using a new sampling method and regression target. We demonstrate our results by coupling pairs of well-known high-dimensional image datasets. Using reflected dynamics incurs negligible additional wall-clock time during both trai
    
[^69]: 基于预训练信念表示的高效自适应数据采集

    Efficient Adaptive Data Acquisition via Pretrained Belief Representations

    [https://arxiv.org/abs/2606.25197](https://arxiv.org/abs/2606.25197)

    POLAR 利用预训练预测基础模型作为信念状态编码器，将表示学习与策略学习解耦，为贝叶斯实验设计、贝叶斯优化和主动学习提供了统一的摊销式策略学习框架。

    

    为自适应数据采集学习有效策略仍然具有挑战性：使用显式后验近似来选择查询的方法可能受到推理难度的限制，而直接从观测历史中学习的策略则必须同时学习有用的表示和采集策略，这使得学习变得更加困难。为解决这一问题，我们提出了基于信念表示的策略学习方法，其核心洞察是：最优数据采集仅通过充分信念状态依赖于观测历史。具体而言，POLAR 通过利用预训练的预测基础模型作为信念状态编码器，并在其表示之上训练策略头，从而将表示学习与策略学习解耦。这产生了一个简单、统一的摊销式策略学习框架，可应用于贝叶斯实验设计、贝叶斯优化和主动学习，仅在任务特定……

    arXiv:2606.25197v2 Announce Type: replace  Abstract: Learning effective policies for adaptive data acquisition remains challenging: methods that select queries using explicit posterior approximations can be limited by the difficulty of inference, while policies learned directly from observation histories must jointly learn useful representations and acquisition strategies, making learning harder. To address this, we introduce policy learning with belief representations (POLAR), based on the insight that optimal data acquisition depends on the observation history only through a sufficient belief state. Specifically, POLAR decouples representation learning from policy learning by leveraging pretrained predictive foundation models as belief-state encoders and training a policy head on top of their representations. This yields a simple, unified amortised policy learning framework for Bayesian experimental design, Bayesian optimisation, and active learning, differing only in the task-specif
    
[^70]: 再生核希尔伯特空间中的广义非参数回归：一致性与收敛速度

    Generalized nonparametric regression in reproducing kernel Hilbert spaces: Consistency and rates of convergence

    [https://arxiv.org/abs/2606.22993](https://arxiv.org/abs/2606.22993)

    该论文建立了再生核希尔伯特空间中正则化M-估计的全面理论，证明了凸与非凸损失下估计量的存在性及凸损失下的精确收敛速度，并在张量积Sobolev空间中解释了此类估计量规避维数灾难的机制。

    

    我们在再生核希尔伯特空间中为正则化M-估计建立了全面的理论。在温和的条件下，我们证明了凸损失和非凸损失下估计量的存在性和可测性，并且对于凸损失情形，通过一个由依赖于惩罚项的复杂度度量所控制的显式偏差-方差分解，证明了精确的收敛速度，该复杂度度量在整个估计类别上统一控制方差。方差与模型误设无关，而偏差则依赖于学习理论文献中常见的源条件参数。对于张量积Sobolev空间，我们获得了与主导混合光滑性空间相关的新收敛速度，扩展了已有结果，并解释了为什么此类估计量似乎能够规避维数灾难。我们的方法将泛函分析与经验过程论证相结合，避免了损失函数的光滑性要求和全局Lipschitz假设。

    arXiv:2606.22993v2 Announce Type: replace-cross  Abstract: We develop a comprehensive theory for regularised M-estimation in reproducing kernel Hilbert spaces. Under mild conditions we establish existence and measurability of the estimators for both convex and non-convex losses, and for convex losses prove sharp rates of convergence via an explicit bias-variance decomposition governed by a penalty-dependent complexity measure controlling the variance uniformly across this class. The variance is independent of misspecification, while the bias depends on a source condition parameter familiar from the learning literature. For tensor product Sobolev spaces we obtain new rates connecting to spaces with dominating mixed smoothness, extending existing results and explaining why such estimators appear to circumvent the curse of dimensionality. Our methodology combines functional analysis and empirical-process arguments in a way that avoids both smoothness of the loss and global Lipschitz assum
    
[^71]: 面向基于种群优化的算子微积分：模块化收敛性与有限种群保证

    Operator Calculus for Population-Based Optimization: Modular Convergence and Finite-Population Guarantees

    [https://arxiv.org/abs/2606.14289](https://arxiv.org/abs/2606.14289)

    本文提出一种面向基于种群优化的算子微积分框架，使经过独立验证的更新规则效应可以模块化地组合，为收敛性分析提供可复用的构建模块，并给出有限评估预算下的收敛保证。

    

    基于种群的优化器将变异、选择和重组等更新规则组合在一起。当其中某条规则发生变化时，通常不清楚哪些收敛保证仍然成立，以及应如何评估新的组合。我们发展了一种算子微积分：算子即种群更新规则，而该微积分规定了如何将各自经过独立验证的效应进行组合。在明确的正则性和小步长条件下，由更新引起的主要变化可以相加，从而为收敛分析提供可复用的构建模块。该框架区分了找到并保留好的解、降低种群平均目标值以及使候选解集中于最优解附近这三类目标，并指出了获得有限评估预算保证所需的额外逼近条件。应用包括分布自适应、重组式演化和共识动力学，并验证了非凸情形。在……上进行的受控实验……

    arXiv:2606.14289v2 Announce Type: replace-cross  Abstract: Population-based optimizers combine update rules such as mutation, selection, and recombination. When one rule changes, it is often unclear which convergence guarantees survive or how the new combination should be assessed. We develop an operator calculus: an operator is a population-update rule, and the calculus specifies how separately checked effects can be combined. Under explicit regularity and small-step conditions, the leading changes caused by the updates add, yielding reusable building blocks for convergence analysis. The framework distinguishes finding and retaining a good solution, reducing the population's mean objective, and concentrating candidates near an optimizer, and identifies the extra approximation conditions needed for finite evaluation-budget guarantees. Applications include distribution adaptation, recombinative evolution, and consensus dynamics, with verified nonconvex cases. Controlled experiments on a
    
[^72]: 基于潜在扩散模型参数化的地下水流数据同化：集合卡尔曼与蒙特卡洛技术的性能

    Data assimilation for subsurface flow using latent diffusion model parameterization: performance of ensemble-Kalman and Monte Carlo techniques

    [https://arxiv.org/abs/2606.11140](https://arxiv.org/abs/2606.11140)

    该论文系统比较了基于潜在扩散模型参数化的地下水流数据同化中模型空间与潜在空间的ESMDA方法，揭示了关键权衡：模型空间更新虽能显著降低不确定性但产生地质上不真实的后验模型，而潜在空间更新则能保持地质合理性。

    

    地下水流中的数据同化（DA）需要对模型参数进行校准，以匹配通常在井中观测到的数据，同时保持地质真实性。潜在扩散模型（LDMs）提供了从高维地质模型空间到低维潜变量的高效映射，在保持后验地质模型合理性的同时降低了反问题的维度。然而，LDM映射中的高度非线性可能会降低基于卡尔曼增益的集合更新的性能。我们对应用于具有分层地质不确定性的大规模三维河道化地质模型的DA算法进行了系统比较。我们使用多数据同化集合平滑器（ESMDA）比较了模型空间和潜在空间的DA方法，并揭示了一个关键的权衡：模型空间更新能够实现显著的不确定性降低，但产生的后验模型在地质上不真实，而潜在空间……

    arXiv:2606.11140v2 Announce Type: replace-cross  Abstract: Data assimilation (DA) in subsurface flow entails calibrating model parameters to match observed data, typically at wells, while preserving geological realism. Latent diffusion models (LDMs) provide efficient mappings from high-dimensional geological model space to a low-dimensional latent variable, reducing the dimensionality of the inverse problem while maintaining plausibility in posterior geomodels. However, the high nonlinearity in the LDM mapping may degrade the performance of Kalman-gain-based ensemble updates. We present a systematic comparison of DA algorithms applied to large-scale 3D channelized geomodels with hierarchical geological uncertainty. We compare model-space and latent-space DA using the ensemble smoother with multiple data assimilation (ESMDA), and demonstrate a key trade-off: model-space updates achieve significant uncertainty reduction but produce geologically unrealistic posterior models, while latent-
    
[^73]: 贝叶斯深度神经网络中的核重整化：比例机制下的等价Wishart拟设

    Kernel Renormalization in Bayesian Deep Neural Networks: the Equivalent Wishart Ansatz in the Proportional Regime

    [https://arxiv.org/abs/2605.29684](https://arxiv.org/abs/2605.29684)

    本文提出等价Wishart拟设来刻画贝叶斯深度神经网络中分层经验核的主导随机涨落，从而在比例宽度机制下通过重整化NNGP核与大偏差分析来预测其泛化性能。

    

    在训练集大小 $P$ 与深度神经网络宽度 $N$ 以相同速率增长的标度极限下，即所谓的比例宽度机制，针对浅层单隐层网络的研究已经非常深入。然而，将这些非微扰结果从浅层架构扩展到深度非线性网络已被证明极具挑战性。本文提出了一种有效的近似方法，用于预测固定深度 $L$ 的贝叶斯多层感知机（MLP）在高维真实数据上的泛化性能。我们提出了一个等价Wishart拟设，用以捕获MLP分层经验核中的主导随机涨落。这使得我们能够在比例极限下，以重整化的NNGP核为表达形式，对MLP的近似配分函数进行大偏差分析。在这一描述框架下，即使是在比例机制下表现强烈的表征学习……

    arXiv:2605.29684v2 Announce Type: replace  Abstract: The scaling limit where both the size of the training set $P$ and the width $N$ of a deep neural network grow at the same rate, the so-called proportional-width regime, has been intensely studied for shallow, single-hidden-layer networks. However, extending these non-perturbative results from shallow architectures to deep non-linear networks has proven very challenging. Here we present an effective approximate approach to predict the generalization performance of Bayesian multi-layer perceptrons (MLPs) of fixed depth $L$ on high-dimensional real data. We propose an equivalent Wishart Ansatz to capture the dominant stochastic fluctuations of the hierarchical empirical kernels of MLPs. This allows us to perform a large deviation analysis for the approximated partition function of MLPs in the proportional limit, expressed in terms of a renormalized NNGP kernel. In this description, even strong representation learning in the proportional
    
[^74]: 异构带宽预算下联邦探测-Logit蒸馏的匹配速率与最优分配

    Matching Rates and Optimal Allocation for Federated Probe-Logit Distillation under Heterogeneous Bandwidth Budgets

    [https://arxiv.org/abs/2605.29642](https://arxiv.org/abs/2605.29642)

    本文为比特预算约束下的联邦探测-Logit蒸馏提供了首个统计保证，证明量化-平均协议的通信误差具有精确阶 K⁻¹·2⁻²ᴮ/ᵛ 且上下界匹配，并给出了异构带宽预算下的最优分配方案。

    

    大型语言模型需要海量训练数据，然而在医学、金融和政府等领域，数据无法离开其所在机构，导致每个机构只能拥有一个小型本地模型。联邦蒸馏作为一种新兴的解决方案，既不共享数据也不共享模型权重：每个机构在一组公开的探测输入上报告其模型的对数概率，服务器对这些结果取平均，并在平均值上训练一个全局模型。此类系统已经建成，但缺乏统计保证；本文为该方法不可避免的成本提供了统计保证：上行链路只能承载少量比特，因此logit必须被量化。精度以Kullback-Leibler风险衡量，并用操作者可控的量来表达：K个站点、V个响应类别以及每站点每次输入的B比特。对于量化-平均协议，通信项具有精确的阶 $K^{-1}2^{-2B/V}$，并给出了匹配的上下界；跨轮次细化残差可以进一步改进……

    arXiv:2605.29642v2 Announce Type: replace-cross  Abstract: Large language models need vast training data, yet in medicine, finance, and government, the data cannot leave the site that holds it, leaving each site with a small local model. Federated distillation, an emerging remedy, shares neither data nor model weights: each site reports its model's log-probabilities (logits) on a public set of probe inputs, and a server averages them and trains one global model on the average. Such systems are already built, but without statistical guarantees; this paper supplies them for the method's unavoidable cost: the uplink carries few bits, so logits must be quantized. Accuracy is Kullback-Leibler risk, expressed in the quantities an operator controls: $K$ sites, $V$ response categories, and $B$ bits per site per input. For quantize-and-average protocols, the communication term has exact order $K^{-1}2^{-2B/V}$, with matching upper and lower bounds, and refining residuals across rounds improves 
    
[^75]: 认证自适应刷新：联邦保形RAG的任意时刻有效监控

    Certified Adaptive Refresh: Anytime-Valid Monitoring for Federated Conformal RAG

    [https://arxiv.org/abs/2605.29139](https://arxiv.org/abs/2605.29139)

    提出Anytime-FC-RAG框架，通过三条可审计规则，使联邦保形RAG系统在持续检查与反复模型升级的情况下仍能实现任意时刻有效、经过认证的漏报率监控。

    

    基于检索增强生成（RAG）构建的问答服务——即语言模型根据检索到的文档进行回答——需要被持续检查并反复升级，因此其可靠性保证必须在这两种情况下依然成立。我们研究联邦保形RAG：持有私有语料库的节点使用共享语言模型对候选答案进行评分，并将压缩后的评分发送到中心节点，由中心节点返回答案集合；一次“漏报”即遗漏了真实答案。我们将监控问题形式化为一个序贯检验：当漏报率超过经过认证的界限（即容许值）时发出警报。但保形证书只覆盖某一个冻结配置在事先固定的某一次查看，因此无法提供任意时刻有效的警报；为某一模型校准的阈值对其替代模型不提供任何保证；而以完整错误水平对每次升级重新认证会使失败不断累积。我们提出Anytime-FC-RAG，包含三条可审计的规则：在每个配置的全新……（摘要在此处被截断）

    arXiv:2605.29139v2 Announce Type: replace-cross  Abstract: Question-answering services built on retrieval-augmented generation (RAG), in which a language model answers from retrieved documents, are inspected continuously and upgraded repeatedly, so their reliability guarantee must survive both. We study federated conformal RAG: nodes holding private corpora score candidate answers with a shared language model and send compressed scores to a hub that returns an answer set; a miss omits the true answer. We formulate monitoring as a sequential test: alarm when misses exceed a certified bound on the miss rate (the allowance). But a conformal certificate covers one frozen configuration at one look fixed in advance, so it gives no anytime-valid alarm; a threshold calibrated for one model certifies nothing about its replacement; and re-certifying each upgrade at full error level compounds failures. We propose Anytime-FC-RAG with three auditable rules: pick each configuration before its fresh 
    
[^76]: 通过添加瞬时统计因子来增强风险模型

    Enhancing a Risk Model by Adding Transient Statistical Factors

    [https://arxiv.org/abs/2605.12977](https://arxiv.org/abs/2605.12977)

    提出了一种基于极大似然估计的系统化方法，通过改进现有因子模型并添加新的统计因子来增强第三方风险模型，从而捕捉变化的市场状态和瞬时因子等重要信息。

    

    估计资产收益率的协方差（即风险模型）是金融投资组合构建与评估的关键组成部分。大多数风险建模方法会产生一个因子模型，将资产波动分解为两个部分：第一部分归因于资产间共有的少量因子，第二部分归因于每种资产的特质行为。第三方供应商通常会向投资者提供风险模型，虽然这些模型通常质量较高，但它们可能无法捕捉重要信息，例如变化的市场状态和瞬时因子。为了克服这些局限性，我们提出了一种基于极大似然估计的系统化方法，通过改进给定模型并添加新的统计因子来增强现有的因子模型。我们的方法仅依赖于观测到的已实现收益序列以及两个超参数的选择。

    arXiv:2605.12977v2 Announce Type: replace-cross  Abstract: Estimating the covariance of asset returns, i.e., the risk model, is a key component of financial portfolio construction and evaluation. Most risk modeling approaches produce a factor model that decomposes the asset variability into two components: the first attributed to a small number of factors that are common among the assets and the second attributed to the idiosyncratic behavior of each asset. Third-party providers typically provide risk models to investors, and while these models are typically of high quality, they may fail to capture important information, e.g., changing market regimes and transient factors. To overcome these limitations, we propose a systematic method based on maximum likelihood estimation to enhance an existing factor model by both refining the given model and adding new statistical factors. Our approach relies only on the observed sequence of realized returns and on the choice of two hyperparameters:
    
[^77]: 通过层剥离优化揭示大语言模型中的对称性传递

    Uncovering Symmetry Transfer in Large Language Models via Layer-Peeled Optimization

    [https://arxiv.org/abs/2605.12756](https://arxiv.org/abs/2605.12756)

    本文通过分析层剥离规划这一数学可解的大语言模型替代模型，首次以严格的群论框架证明：目标下一词元分布中的对称性（如循环移位不变性）会精确传递到最优模型权重与嵌入的几何结构中（如最优logit矩阵和Gram矩阵呈循环结构）。

    

    大语言模型（LLM）通过最小化下一词元预测的交叉熵损失来进行预训练。本文研究了这一训练目标能否在模型权重和上下文嵌入中诱导出几何结构。我们分析了一个带约束的层剥离规划（layer-peeled program），这是一个数学上易于处理的大语言模型替代模型，它将输出投影矩阵和最后一层的上下文嵌入视为优化变量。我们证明，目标下一词元分布中的对称性会以精确的群论意义传递到层剥离模型的全局最优解中。具体而言，我们证明：当目标分布在词元的循环移位下保持不变时（例如一周的七天或一年的十二个月），最优的logit矩阵恰好是循环矩阵，并且输出投影和上下文嵌入的Gram矩阵也都是循环矩阵。接下来，对于可交换……（摘要原文在此处截断）

    arXiv:2605.12756v2 Announce Type: replace-cross  Abstract: Large language models (LLMs) are pretrained by minimizing the cross-entropy loss for next-token prediction. In this paper, we study whether this objective can induce geometric structure in the model weights and context embeddings. We analyze a constrained layer-peeled program, a mathematically tractable surrogate for LLMs that treats the output projection matrix and last-layer context embeddings as optimization variables. We show that symmetries in the target next-token distributions are transferred to the global minimizers of the layer-peeled model in a precise group-theoretic sense. Specifically, we prove that when the target distributions are invariant under cyclic shifts of the tokens (such as the seven days of the week or the twelve months of the year), the optimal logit matrix is exactly circulant, and the Gram matrices of both the output projections and the context embeddings are circulant as well. Next, for exchangeable
    
[^78]: 端到端可辨识的递归切换动力系统

    End-to-End Identifiable Recurrent Switching Dynamical Systems

    [https://arxiv.org/abs/2605.06315](https://arxiv.org/abs/2605.06315)

    该论文提出了基于流的ΩSDS估计器，在灵活假设下建立了广泛一类递归非线性切换动力系统的可辨识性理论，并借助期望最大化实现精确似然优化，突破了以往基于VAE的方法在理论与实践上的局限。

    

    在深度生成模型中学习可辨识的表示仍然是一个根本性的挑战，尤其是对于具有状态切换动态特性的序列数据。现有方法在较为严格的假设下建立可辨识性，例如平稳性或受限的发射模型，并且通常依赖变分自编码器（VAE）估计器，由此引入的近似误差会限制潜在结构的恢复。在这项工作中，我们同时解决了该问题设定在理论和实践上的局限性。首先，我们在灵活的假设下建立了广泛一类递归非线性切换动力系统的可辨识性，显著扩展了已有结果。其次，我们提出了ΩSDS，一种基于流的估计器，可利用期望最大化（EM）算法实现精确似然优化。通过在合成数据与真实数据上的实证验证，我们的结果表明ΩSDS实现了……（原文摘要在此处截断）

    arXiv:2605.06315v2 Announce Type: replace-cross  Abstract: Learning identifiable representations in deep generative models remains a fundamental challenge, particularly for sequential data with regime-switching dynamics. Existing approaches establish identifiability under restrictive assumptions, such as stationarity or limited emission models, and typically rely on variational autoencoder (VAE) estimators, which introduce approximation gaps that limit the recovery of the latent structure. In this work, we address both the theoretical and practical limitations of this setting. First, we establish identifiability of a broad class of recurrent nonlinear switching dynamical systems under flexible assumptions, significantly extending prior results. Second, we introduce $\Omega$SDS, a flow-based estimator that enables exact likelihood optimisation using expectation-maximisation. Through empirical validation on both synthetic and real-world data, our results demonstrate that $\Omega$SDS achi
    
[^79]: 温度调节引导扩散

    Tempered Guided Diffusion

    [https://arxiv.org/abs/2605.03712](https://arxiv.org/abs/2605.03712)

    提出了温度调节引导扩散（TGD），一种基于退火序贯蒙特卡洛的免训练条件扩散采样框架，通过对粒子进行重加权、重采样和跨噪声水平传播，将计算集中于先验与观测下均合理的轨迹，从而提升采样质量与计算效率。

    

    免训练条件扩散为任务特定的条件模型训练提供了一种灵活的替代方案，但现有的采样器往往无法高效地分配计算资源：各条独立的引导轨迹在质量上可能差异很大，而且沿单一轨迹进行额外的函数评估可能无法弥补早期糟糕的决策。我们提出了温度调节引导扩散，这是一个用于基于扩散先验的免训练条件采样的退火序贯蒙特卡洛框架。TGD 以清洁信号上的温度调节后验分布为目标，仅将带噪声的扩散状态用作辅助变量，用于提出重建结果并传播粒子。粒子通过增量似然比进行重加权、重采样，并在不同噪声水平之间传播，从而将计算集中在先验与观测下都合理的轨迹上。在理想化的精确重建假设下，完整的TGD产生了……（原文摘要到此截断）

    arXiv:2605.03712v2 Announce Type: replace-cross  Abstract: Training-free conditional diffusion provides a flexible alternative to task-specific conditional model training, but existing samplers often allocate computation inefficiently: independent guided trajectories can vary widely in quality, and additional function evaluations along a single trajectory may not recover from poor early decisions. We propose Tempered Guided Diffusion (TGD), an annealed sequential Monte Carlo framework for training-free conditional sampling with diffusion priors. TGD targets tempered posterior distributions over the clean signal, using noisy diffusion states only as auxiliary variables for proposing reconstructions and propagating particles. Particles are reweighted by incremental likelihood ratios, resampled, and propagated across noise levels, concentrating computation on trajectories plausible under both the prior and observation. Under idealized exact-reconstruction assumptions, full TGD yields a co
    
[^80]: 删失情形下生存结果的离策略评估与学习

    Off-Policy Evaluation and Learning for Survival Outcomes Under Censoring

    [https://arxiv.org/abs/2603.22900](https://arxiv.org/abs/2603.22900)

    该论文提出了面向删失生存结果的离策略评估与学习新框架，通过引入基于删失逆概率加权的IPCW-IPS和IPCW-DR估计器来纠正删失偏差导致的系统性低估，并从理论上证明了估计器的无偏性。

    

    优化生存结果（如患者生存率或客户留存率）是数据驱动决策中的一项关键目标。离策略评估（Off-Policy Evaluation, OPE）提供了一个强大的框架，仅利用已有的记录数据即可评估此类决策策略，无需在高风险应用中进行成本高昂或存在风险的在线实验。然而，现有的典型估计器并非为处理右删失的生存结果而设计，它们忽略了删失时间之后未被观测到的生存时间，从而导致对真实策略性能的系统性低估。为解决这一问题，我们提出了一个专门针对删失情形下生存结果的离策略评估（OPE）与离策略学习（OPL）新框架。具体而言，我们引入了IPCW-IPS和IPCW-DR两种估计器，它们采用删失逆概率加权技术来显式处理删失偏差。我们在理论上证明了所提估计器具有无偏性。

    arXiv:2603.22900v2 Announce Type: replace-cross  Abstract: Optimizing survival outcomes, such as patient survival or customer retention, is a critical objective in data-driven decision-making. Off-Policy Evaluation~(OPE) provides a powerful framework for assessing such decision-making policies using logged data alone, without the need for costly or risky online experiments in high-stakes applications. However, typical estimators are not designed to handle right-censored survival outcomes, as they ignore unobserved survival times beyond the censoring time, leading to systematic underestimation of the true policy performance. To address this issue, we propose a novel framework for OPE and Off-Policy Learning~(OPL) tailored for survival outcomes under censoring. Specifically, we introduce IPCW-IPS and IPCW-DR, which employ the Inverse Probability of Censoring Weighting technique to explicitly deal with censoring bias. We theoretically establish that our estimators are unbiased and that IP
    
[^81]: 无转弯采样器变体的理论比较：高斯目标下的必要与充分收敛条件及混合时间分析

    A Theoretical Comparison of No-U-Turn Sampler Variants: Necessary and Sufficient Convergence Conditions and Mixing Time Analysis under Gaussian Targets

    [https://arxiv.org/abs/2603.18640](https://arxiv.org/abs/2603.18640)

    本文首次为 NUTS 的两个主要变体 NUTS-mul 和 NUTS-BPS 推导了几何遍历性的必要与充分条件，并给出 NUTS-BPS 在标准高斯分布上的首个混合时间结果，证明两个变体具有几乎一致的定性行为。

    

    无转弯采样器（NUTS）是现代贝叶斯软件库的计算主力工具，但其定性和定量的收敛保证直到最近才被建立。其两个主要变体——使用多项采样进行索引选择的 NUTS-mul 和使用有偏渐进采样的 NUTS-BPS——之间的理论比较仍存在显著空白。本文通过三项贡献填补了这一空白。首先，我们为两个变体首次推导出几何遍历性的必要条件。其次，我们首次为 NUTS-mul 建立了几何遍历性和遍历性的充分条件。第三，我们首次获得了 NUTS-BPS 在标准高斯分布上的混合时间结果。我们的结果表明，NUTS-mul 和 NUTS-BPS 表现出几乎相同的定性行为，其几何遍历性取决于目标分布的尾部性质。然而，它们……

    arXiv:2603.18640v4 Announce Type: replace-cross  Abstract: The No-U-Turn Sampler (NUTS) is the computational workhorse of modern Bayesian software libraries, yet its qualitative and quantitative convergence guarantees were established only recently. A significant gap remains in the theoretical comparison of its two main variants: NUTS-mul and NUTS-BPS, which use multinomial sampling and biased progressive sampling, respectively, for index selection. In this paper, we address this gap in three contributions. First, we derive the first necessary conditions for geometric ergodicity for both variants. Second, we establish the first sufficient conditions for geometric ergodicity and ergodicity for NUTS-mul. Third, we obtain the first mixing time result for NUTS-BPS on a standard Gaussian distribution. Our results show that NUTS-mul and NUTS-BPS exhibit nearly identical qualitative behavior, with geometric ergodicity depending on the tail properties of the target distribution. However, they 
    
[^82]: 基于Nash-Sutcliffe损失的学习

    Learning with the Nash-Sutcliffe loss

    [https://arxiv.org/abs/2603.00968](https://arxiv.org/abs/2603.00968)

    本文从统计决策论角度刻画了Nash-Sutcliffe损失，证明在一般条件下该损失对一个与序列内离散度成反比加权的多维期望（即Nash-Sutcliffe泛函）严格一致，且该泛函通常不同于平方误差损失所诱导的期望。

    

    相对度量常被用于评估跨多个时间序列的预测表现，因为它们具有可解释性。其中，相对均方误差（$\mathrm{MSE}$）在正向取向时被称为Nash-Sutcliffe效率（$\mathrm{NSE}$），可能是应用最广泛的一类。我们将负向取向的相对$\mathrm{MSE}$称为Nash-Sutcliffe损失 $L_\mathrm{NS} = 1 - \mathrm{NSE}$，并给出了该损失的统计决策论刻画。在观测值几乎必然非常数以及有限加权矩条件下，$L_\mathrm{NS}$ 对一个多维的、按实现加权的逐分量期望是严格一致的，该期望被称为Nash-Sutcliffe泛函。由于该权重与序列内部的离散程度成反比，此泛函通常不同于由多维平方误差损失所诱导的逐分量期望。随着时间序列长度……（摘要原文在此处截断）

    arXiv:2603.00968v3 Announce Type: replace-cross  Abstract: Relative measures are often used to evaluate forecasts accross multiple time series because they are interpretable. Among them, the relative mean squared error ($\mathrm{MSE}$), known in positive orientation as the Nash-Sutcliffe efficiency ($\mathrm{NSE}$), is perhaps the most widely applied. We refer to the negatively oriented relative $\mathrm{MSE}$ as the Nash-Sutcliffe loss $L_\mathrm{NS} = 1 - \mathrm{NSE}$ and formulate a statistical decision-theoretic characterization of this loss. Under almost surely nonconstant observations and finite weighted-moment conditions, $L_\mathrm{NS}$ is strictly consistent for a multi-dimensional realization-weighted component-wise expectation, referred to as the Nash-Sutcliffe functional. Because the weight depends inversely on within-series spread, this functional generally differs from the component-wise expectation elicited by multi-dimensional squared error loss. As time series length 
    
[^83]: 基于自洽性采样与共形校准的黑盒AI智能体可靠性认证

    Black-Box Reliability Certification for AI Agents via Self-Consistency Sampling and Conformal Calibration

    [https://arxiv.org/abs/2602.21368](https://arxiv.org/abs/2602.21368)

    该论文提出一种仅需API访问权限的黑盒AI智能体可靠性认证方法，通过对同一查询进行K次自洽性采样并对答案频率排名应用分割共形校准，在有限样本和无分布假设条件下提供统计保证，并以单一数字量化系统-任务对的可靠性水平。

    

    给定一个黑盒AI系统和一项任务，实践者能在多大程度上信任其给出的答案？我们用“可靠性水平”来回答这个问题：即每个系统-任务对对应的一个单一数字，且该方法只需要API访问权限。每个查询会被回答K次，不同的答案按出现频率排序，通过带标注的校准集来确定可接受答案在排序中的下限位置。对该排名进行分割共形校准（split-conformal calibration）可以为任何系统提供有限样本、无分布假设的保证：以至少1-α的概率，预测集包含一个可接受的答案，或标记出答案可能不在采样得到的候选答案之内。当阈值超过1时，每个全体一致的条目都会被标记，因此此时该保证对单个条目而言较弱。可靠性水平是对“最高频答案单独即可被接受”这一事件发生频率的共形估计。在来自三个模型系列的五个基准测试和五个模型上，该指标范围从66.5%（G...

    arXiv:2602.21368v2 Announce Type: replace-cross  Abstract: Given a black-box AI system and a task, how far can a practitioner trust its answers? We answer with a reliability level: a single number per system-task pair that needs only API access. Each query is answered K times, the distinct answers are ranked by frequency, and a labeled calibration set fixes how far down the ranking an acceptable answer lies. Split-conformal calibration of this rank gives a finite-sample, distribution-free guarantee that holds for any system: with probability at least 1 - alpha, the prediction set contains an acceptable answer or flags that the answer may lie outside the sampled candidates. When the threshold exceeds one, the flag is raised on every unanimous item, so the guarantee is then weak for individual items. The reliability level is the conformal estimate of how often the most frequent answer alone is acceptable. Across five benchmarks and five models from three families, it ranges from 66.5% (G
    
[^84]: 两阶段多波抽样下的M估计及其在预测驱动推断中的应用

    M-estimation under Two-Phase Multiwave Sampling with Applications to Prediction-Powered Inference

    [https://arxiv.org/abs/2602.16933](https://arxiv.org/abs/2602.16933)

    提出了自适应两阶段多波抽样下的有效M估计方法，其核心创新是多波“预测-去偏”估计器，将机器学习模型的代理预测与昂贵的高质量测量数据结合，在保证统计推断无偏的同时显著提升估计效率。

    

    在两阶段多波抽样中，首先在一个大样本上收集廉价的测量数据，然后在多个波次中自适应地仅在部分单元上获取昂贵但信息量更大的测量数据。自适应地收集这些昂贵的测量数据可以提高效率，但会使统计推断变得复杂。我们针对自适应两阶段多波抽样下的M估计给出了有效估计量和置信区间。我们重点关注昂贵变量存在代理变量（例如预训练机器学习模型的预测）且对所有单元都可用的情况，并提出了一种多波“预测-去偏”估计器，该估计器将代理信息与昂贵的高质量测量数据相结合，在提高效率的同时消除偏差。我们建立了估计量的渐近线性与渐近正态性，并提出了渐近有效的置信区间。我们还开发了一种近似贪婪的抽样策略以提升效率。

    arXiv:2602.16933v3 Announce Type: replace-cross  Abstract: In two-phase multiwave sampling, inexpensive measurements are collected on a large sample and expensive, more informative measurements are adaptively obtained on subsets of units across multiple waves. Adaptively collecting the expensive measurements can increase efficiency but complicates statistical inference. We give valid estimators and confidence intervals for M-estimation under adaptive two-phase multiwave sampling. We focus on the case where proxies for the expensive variables -- such as predictions from pretrained machine learning models -- are available for all units and propose a Multiwave Predict-Then-Debias estimator that combines proxy information with the expensive, higher-quality measurements to improve efficiency while removing bias. We establish asymptotic linearity and normality and propose asymptotically valid confidence intervals. We also develop an approximately greedy sampling strategy that improves effici
    
[^85]: 稀疏置换线性回归的有限样本推断

    Finite-Sample Inference for Sparsely Permuted Linear Regression

    [https://arxiv.org/abs/2601.14872](https://arxiv.org/abs/2601.14872)

    该论文提出了针对置换线性回归的通用统计推断框架，通过基于重现样本方法的定位步骤将阶乘规模的置换空间缩减为小候选集，进而给出具有有限样本第一类错误控制的置换结构条件蒙特卡洛检验以及保持有效的系数推断方法。

    

    我们研究一种带有未知置换的线性观测模型，称为置换线性回归（permuted/shuffled linear regression），其中响应变量与协变量存在不匹配，且该置换构成一个离散的、阶乘规模的参数。置换是数据生成过程中的关键组成部分，但由于其离散性质，对其开展统计研究仍然充满挑战。我们针对置换和回归系数建立了一个通用的统计推断框架。首先，我们基于重现样本（repro samples）方法的最新进展，引入一个定位步骤，将置换空间缩减为一个较小的候选集，其覆盖不足率随蒙特卡洛样本数量按多项式速度衰减。然后，基于该定位后的集合，我们提供了统计推断程序：一种针对置换结构的条件蒙特卡洛检验，具有有效的有限样本第一类错误控制。我们还发展了系数推断方法，其依然保持有效……

    arXiv:2601.14872v3 Announce Type: replace-cross  Abstract: We study a linear observation model with an unknown permutation called permuted/shuffled linear regression, where responses and covariates are mismatched and the permutation forms a discrete, factorial-size parameter. The permutation is a key component of the data-generating process, yet its statistical investigation remains challenging due to its discrete nature. We develop a general statistical inference framework on the permutation and regression coefficients. First, we introduce a localization step that reduces the permutation space to a small candidate set building on recent advances in the repro samples method, whose miscoverage decays polynomially with the number of Monte Carlo samples. Then, based on this localized set, we provide statistical inference procedures: a conditional Monte Carlo test of permutation structures with valid finite-sample Type-I error control. We also develop coefficient inference that remains val
    
[^86]: 基于区间条件风险价值的非线性回归中尾截断效应的鲁棒性量化

    Robustness Quantification of Tail-trimming Effects for Interval CVaR Based Nonlinear Regression

    [https://arxiv.org/abs/2601.11420](https://arxiv.org/abs/2601.11420)

    本文从区间条件风险价值视角量化了尾截断在鲁棒非线性回归中的作用，证明该估计量当且仅当截断最大比例损失时才具备定性鲁棒性，并给出了样本污染下的PAC泛化界。

    

    尾截断是统计学习中被广泛采用的应对离群值污染、实现鲁棒性的策略。然而，对于尾截断在鲁棒非线性回归中究竟有效到何种程度，目前仍缺乏透彻的理解。本文通过区间条件风险价值的视角研究鲁棒非线性回归，该方法通过截断极端损失来防范离群值。我们首先刻画了基于In-CVaR的估计量在分布扰动下的截断效应。具体而言，我们证明了基于In-CVaR的估计量在Prokhorov度量下具备定性鲁棒性当且仅当最大比例的损失被截断。此外，在样本污染的情形下，我们为基于In-CVaR的估计量推导出了可能近似正确的界，揭示了通常在实践中预先进行的协变量过滤……

    arXiv:2601.11420v3 Announce Type: replace-cross  Abstract: Tail trimming is a widely adopted strategy for achieving robustness against outlier contamination in statistical learning. However, a thorough understanding of the extent to which tail trimming is effective for robust nonlinear regression remains largely lacking. In this paper, we investigate robust nonlinear regression through the lens of the interval conditional value-at-risk (In-CVaR), which guards against outliers by trimming extreme losses. We first characterize the trimming effect of the In-CVaR based estimator under distributional perturbation. Specifically, we establish that the In-CVaR based estimator is qualitatively robust with respect to the Prokhorov metric if and only if the largest portion of losses is trimmed. Furthermore, under sample contamination, we derive a probably approximately correct (PAC) bound for the In-CVaR based estimator, revealing that the preliminary covariate filtering commonly performed in the
    
[^87]: 贝叶斯多多元分布-分布回归

    Bayesian Multiple Multivariate Distribution-Distribution Regression

    [https://arxiv.org/abs/2601.02640](https://arxiv.org/abs/2601.02640)

    该论文提出了首个贝叶斯多多元分布-分布回归（MDDR）方法，利用切片Wasserstein重心和广义贝叶斯框架实现多元分布响应变量对多个多元分布预测变量的回归，同时提供不确定性量化与理论保证。

    

    我们提出了首个用于多多元分布-分布回归（MDDR）的方法，使得可以考虑以多元分布值响应变量对多个多元分布值预测变量进行回归。其核心思想是利用预测变量前推分布的切片Wasserstein重心（SWB）来定义拟合分布，并使用切片Wasserstein（SW）距离来量化与观测响应变量之间的偏差。将预测变量支撑集映射到响应支撑集的回归函数以及重心权重均在广义贝叶斯框架内进行推断，从而在无需完全指定似然函数的情况下实现有原则的不确定性量化。该推断过程可视为逆SWB问题的一个实例。我们在稳定性条件下建立了理论保证，包括广义似然的样本复杂度和后验一致性。

    arXiv:2601.02640v2 Announce Type: replace-cross  Abstract: We propose the first approach for multiple multivariate distribution-distribution regression (MDDR), making it possible to consider the regression of a multivariate distribution-valued response on multiple multivariate distribution-valued predictors. The core idea is to define a fitted distribution using a sliced Wasserstein barycenter (SWB) of push-forwards of the predictors and to quantify deviations from the observed response using the sliced Wasserstein (SW) distance. Regression functions, which map predictors' supports to the response support, and barycenter weights are inferred within a generalized Bayes framework, enabling principled uncertainty quantification without requiring a fully specified likelihood. The inference process can be seen as an instance of an inverse SWB problem. We establish theoretical guarantees, including sample complexity of the generalized likelihood and posterior consistency, under stability and
    
[^88]: LLmFPCA-detect：基于局部证据的稀疏纵向文本校准异常检测

    LLmFPCA-detect: Calibrated Anomaly Detection with Local Evidence in Sparse Longitudinal Texts

    [https://arxiv.org/abs/2512.14604](https://arxiv.org/abs/2512.14604)

    提出LLmFPCA-detect方法，借助大语言模型将稀疏纵向文本映射为数值向量，结合稀疏多元函数型主成分分析在局部窗口内评分并校准，同时实现个体异常检测与证据时段定位，避免了全局重构导致的证据错位问题。

    

    在同一个体上零散观测到的文本数据十分常见，例如临床笔记、社会服务案例记录和客户评论。筛查此类稀疏纵向文本涉及两个推断任务：一是检测其历史轨迹相对于参考人群不寻常的个体，二是为每个检测结果定位携带证据的观测时段。当证据由对整个历史的拟合重构计算得出时，局部化的变化会传播到未发生变化的时段，从而使正确的检测被归因于错误的时段。我们提出LLmFPCA-detect方法，该方法使用固定的测量工具（如大语言模型，LLM）将每条文本映射为数值向量，并对所得测量值应用稀疏多元函数型主成分分析。我们仅使用每个预定窗口内的观测值对该窗口进行评分，并进行校准……

    arXiv:2512.14604v2 Announce Type: replace-cross  Abstract: It is common to encounter sporadically observed text-valued data on the same individuals, such as clinical notes, social-service case records and customer reviews. There are two inferential tasks in screening such sparse longitudinal texts, detecting subjects whose histories are unusual relative to a reference population and localizing the observed periods that carry the evidence for each detection. When evidence is computed from a fitted reconstruction of the whole history, a localized change can propagate into unchanged periods, so that a correct detection is attributed to the wrong periods. We propose LLmFPCA-detect, which maps each text to a numerical vector with a fixed measurement instrument, such as a large language model (LLM), and applies sparse multivariate functional principal component analysis to the resulting measurements. We score each prespecified window using only observations within that window and calibrate a
    
[^89]: 基于上下文预测的监督学习

    Supervised Learning with In-Context Prediction

    [https://arxiv.org/abs/2512.09912](https://arxiv.org/abs/2512.09912)

    本文受上下文学习启发提出了一个监督学习框架，其核心创新是“注意力lasso”——利用监督式相似性度量为每个预测点加权训练样本，从而拟合个性化lasso模型，并通过交叉验证参数将局部模型与全局模型融合以控制复杂度。

    

    上下文学习结合注意力机制使Transformer能够通过关注相关训练样本来做出个性化预测，并灵活地适应异构数据。这启发我们重新审视局部回归方法。在对测试观测进行预测时，上下文学习会提升相似训练样本的权重，其中“相似性”可以以监督的方式来定义；而传统局部回归的权重通常仅依赖于协变量，因此可能是次优的。本文提出了一种受上下文学习启发、采用简化注意力机制的监督学习框架。作为代表性示例，我们提出了注意力lasso（attention lasso），通过使用监督式相似性度量对训练样本加权，为每个预测点拟合个性化的lasso模型。为控制复杂度，我们采用共享的lasso惩罚项，并通过交叉验证的参数将局部模型与全局模型进行融合。该框架同样适用于其他学习器，例如梯度提升。

    arXiv:2512.09912v2 Announce Type: replace-cross  Abstract: In-context learning with attention allows transformers to make personalized predictions by attending to relevant training examples, flexibly adapting to heterogeneous data. This inspired us to revisit local regression. When predicting for a test observation, in-context learning upweights similar training examples, where "similarity" can be defined in a supervised manner; local regression weights typically rely only on covariates and may be suboptimal.   This paper introduces a supervised learning framework inspired by in-context learning with simplified attention. As a leading example, we propose attention lasso, which fits a personalized lasso for each prediction point by weighting training examples using a supervised similarity metric. To control complexity, we use a shared lasso penalty and blend local models with a global model via a cross-validated parameter. This framework works with other learners, like gradient boosting
    
[^90]: 面向鲁棒因果效应估计的文本合理化方法

    Text Rationalization for Robust Causal Effect Estimation

    [https://arxiv.org/abs/2512.05373](https://arxiv.org/abs/2512.05373)

    提出混杂感知的标记合理化框架CATR，利用残差独立性诊断学习稀疏的文本调整表示，缓解高维文本特征导致的正性假设违反问题，实现更鲁棒的因果效应估计。

    

    arXiv:2512.05373v2 公告类型：replace-cross 摘要：自然语言处理领域的最新进展使得文本数据在因果推断中的应用日益增多，尤其是在处理效应估计中用于混杂变量调整。尽管高维文本能够编码丰富的上下文信息，但它也给因果识别与估计带来了独特的挑战。特别是正性假设——要求在各混杂变量取值范围内存在充分的治疗分配重叠——当海量文本被表示到特征空间中时，在观测层面往往会被违反。冗余或虚假的文本特征会膨胀维度，导致极端的倾向得分、不稳定的权重以及效应估计中 inflated 的方差。我们提出了混杂感知的标记合理化框架来解决这些挑战，该框架利用残差独立性诊断学习文本的稀疏调整表示，以促使混杂相关信息得到保留……

    arXiv:2512.05373v2 Announce Type: replace-cross  Abstract: Recent advances in natural language processing have enabled the increasing use of text data in causal inference, particularly for confounding adjustment in treatment effect estimation. Although high-dimensional text can encode rich contextual information, it also poses unique challenges for causal identification and estimation. In particular, the positivity assumption, which requires sufficient treatment overlap across confounder values, is often violated at the observational level, when massive text is represented in feature spaces. Redundant or spurious textual features inflate dimensionality, producing extreme propensity scores, unstable weights, and inflated variance in effect estimates. We address these challenges with Confounding-Aware Token Rationalization (CATR), a framework that learns a sparse adjustment representation of the text using a residual-independence diagnostic to encourage the preservation of confounding in
    
[^91]: 多重高斯图对齐中的统计-计算差距

    Statistical-computational gap in multiple Gaussian graph alignment

    [https://arxiv.org/abs/2512.00610](https://arxiv.org/abs/2512.00610)

    该论文证明了多重高斯图对齐问题存在统计-计算差距：一方面将信息论恢复阈值推广到图数量随节点数增长的更一般情形，并揭示了部分恢复与精确恢复阈值在高图数情形下发生分离；另一方面首次在低度多项式框架下给出了该问题的计算下界。

    

    我们研究了多重高斯图对齐问题中统计-计算差距的存在性。我们首先将 Vassaux 和 Massoulié（2025）之前建立的信息阈值推广到观测图数量 p 也可能随节点数量 n 增长的情形：当 p ≤ O(n/log(n)) 时，我们恢复了 Vassaux 和 Massoulié（2025）的结果；而 p ≥ Ω(n/log(n)) 则对应于一个该问题变得与将单个图与某个未知的“信号”图进行对齐同样困难的情形。此外，当 log p = ω(log n) 时，部分恢复与精确恢复的信息阈值不再重合，这与 log p = O(log n) 时观察到的“全有或全无”现象形成对比。随后，我们在低度多项式框架下为（多重）高斯图对齐问题给出了首个计算障碍（计算下界）。我们证明，当相关系数 ρ 小于 1 时，在对数项范围内……

    arXiv:2512.00610v2 Announce Type: replace-cross  Abstract: We investigate the existence of a statistical-computational gap in multiple Gaussian graph alignment. We first generalize a previously established informational threshold from Vassaux and Massouli\'e (2025) to regimes where the number of observed graphs $p$ may also grow with the number of nodes $n$: when $p \leq O(n/\log(n))$, we recover the results from Vassaux and Massouli\'e (2025), and $p \geq \Omega(n/\log(n))$ corresponds to a regime where the problem is as difficult as aligning one single graph with some unknown "signal" graph. Moreover, when $\log p = \omega(\log n)$, the informational thresholds for partial and exact recovery no longer coincide, in contrast to the all-or-nothing phenomenon observed when $\log p=O(\log n)$. Then, we provide the first computational barrier in the low-degree framework for (multiple) Gaussian graph alignment. We prove that when the correlation $\rho$ is less than $1$, up to logarithmic te
    
[^92]: 统计流形上的对偶黎曼牛顿方法

    Dual Riemannian Newton Method on Statistical Manifolds

    [https://arxiv.org/abs/2511.11318](https://arxiv.org/abs/2511.11318)

    该论文提出了对偶黎曼牛顿方法，利用信息几何中对偶仿射联络的结构实现流形上的二阶优化，克服了自然梯度等一阶方法收敛缓慢以及传统二阶算法忽视对偶联络结构的局限。

    

    在概率建模中，参数估计通常被表述为参数流形上的最小化问题。在此类空间中进行优化需要尊重底层信息结构的几何感知方法。虽然自然梯度利用Fisher信息度量作为黎曼梯度下降的一种形式，但它仍然是一种一阶方法，在最优解附近往往表现出收敛缓慢的问题。现有的二阶流形算法通常依赖于Levi-Civita联络，从而忽视了信息几何中至关重要的对偶联络结构。我们提出了对偶黎曼牛顿方法，这是一种在配备度量及一对对偶仿射联络的流形上的牛顿型优化算法。该方法阐明了对偶性如何塑造二阶更新：当收缩映射（指数映射的局部替代）……（原文摘要在此处被截断）

    arXiv:2511.11318v2 Announce Type: replace-cross  Abstract: In probabilistic modeling, parameter estimation is commonly formulated as a minimization problem on a parameter manifold. Optimization in such spaces requires \emph{geometry-aware methods} that respect the underlying information structure. While the \emph{natural gradient} leverages the \emph{Fisher information metric} as a form of Riemannian gradient descent, it remains a \emph{first-order method} and often exhibits slow convergence near optimal solutions. Existing second-order manifold algorithms typically rely on the Levi-Civita connection, thus overlooking the dual-connection structure that is central to information geometry. We propose the \emph{dual Riemannian Newton method}, a Newton-type optimization algorithm on manifolds endowed with a metric and a pair of dual affine connections. The dual Riemannian Newton method explicates how duality shapes second-order updates: when the retraction (a local surrogate of the exponen
    
[^93]: 一个统一的对抗鲁棒性贝叶斯框架

    A unifying Bayesian framework for adversarial robustness

    [https://arxiv.org/abs/2510.09288](https://arxiv.org/abs/2510.09288)

    该论文提出了一个统一的贝叶斯框架，通过显式建模攻击者的不确定性，以贝叶斯方式保护贝叶斯预测模型免受对抗攻击。

    

    机器学习模型对对抗性攻击的脆弱性仍然是一个关键的社会安全挑战。然而，贝叶斯预测模型的防御却很少受到关注，尽管其攻击面更为广泛：攻击者不仅可能破坏其预测结果，还可能破坏其所量化的不确定性。此外，传统防御方法（如对抗训练）通常通过最小化最坏情况下的损失来增强模型鲁棒性。这些确定性方法没有考虑攻击者攻击中的不确定性。虽然存在一些将概率分布施加于攻击者之上的随机防御方法，但它们往往缺乏统计严谨性，且未能明确其底层假设。因此，我们的目标有两个方面：一是保护贝叶斯预测模型，二是以贝叶斯的方式实现这一保护，即显式地建模关于攻击者的不确定性。为此，我们引入了一个用于对抗鲁棒性的形式化贝叶斯框架。

    arXiv:2510.09288v3 Announce Type: replace-cross  Abstract: The vulnerability of machine learning models to adversarial attacks remains a critical societal security challenge. Yet the defense of Bayesian predictive models has received little attention, even though their attack surface is wider: an adversary may corrupt not only their predictions but also the uncertainty they quantify. Moreover, traditional defenses, such as adversarial training, typically robustify models by minimizing a worst-case loss. These deterministic approaches do not account for uncertainty in the adversary's attack. While stochastic defenses placing a probability distribution on the adversary exist, they often lack statistical rigor and fail to make explicit their underlying assumptions. Our aim is thus twofold: to protect Bayesian predictive models, and to do it in a Bayesian way, explicitly modeling uncertainty about the attacker. To this end, we introduce a formal Bayesian framework for adversarial robustnes
    
[^94]: 模型误设下贝叶斯因果发现的一致DAG选择

    Consistent DAG Selection for Bayesian Causal Discovery under Model Misspecification

    [https://arxiv.org/abs/2508.00993](https://arxiv.org/abs/2508.00993)

    提出了一种名为LEWIS的贝叶斯因果发现方法，通过在每个节点使用拉普拉斯工作似然，在误差分布被误设且非高斯节点未知的情况下，仍能一致地选择出恰好构成真实因果图分布等价类的最稀疏有向无环图。

    

    在线性因果模型中，非高斯误差可以揭示仅凭条件独立性无法确定的边的方向。哪些方向是可识别的，取决于哪些节点具有非高斯误差，而这些节点通常是未知的。我们提出了LEWIS，一种从观测数据中学习有向无环图的贝叶斯方法，它在每个节点上使用拉普拉斯工作似然。误差可以是高斯的，也可以是高斯尺度混合的，LEWIS既不需要知道其混合分布，也不需要知道哪些节点是非高斯的。在必要处满足忠实性假设的条件下，我们证明了最小化期望负对数似然的最稀疏图恰好构成生成图的分布等价类。当所有误差均为高斯时，该等价类退化为马尔可夫等价类；当所有误差均为非高斯时，该等价类则退化为生成图本身。对于固定数量的节点，我们给出了……的条件（原摘要在此处截断）。

    arXiv:2508.00993v2 Announce Type: replace-cross  Abstract: In linear causal models, non-Gaussian errors can reveal edge directions that conditional independencies alone leave unresolved. Which directions are identifiable depends on which nodes have non-Gaussian errors, and these nodes are usually unknown. We introduce LEWIS, a Bayesian method for learning directed acyclic graphs from observational data that uses a Laplace working likelihood at every node. The errors may be Gaussian or Gaussian scale mixtures, and LEWIS needs neither their mixing distributions nor the identities of the non-Gaussian nodes. Under faithfulness where needed, we show that the sparsest graphs minimizing the expected negative log-likelihood form exactly the distribution equivalence class of the generating graph. This class reduces to the Markov equivalence class when all errors are Gaussian and to the generating graph when all errors are non-Gaussian. For a fixed number of nodes, we give conditions under which
    
[^95]: 求解Hamilton-Jacobi-Bellman偏微分方程的神经执行者-评论者方法：渐近分析与数值研究

    Neural Actor-Critic Methods for Hamilton-Jacobi-Bellman PDEs: Asymptotic Analysis and Numerical Studies

    [https://arxiv.org/abs/2507.06428](https://arxiv.org/abs/2507.06428)

    本文对求解高维HJB偏微分方程的神经执行者-评论者算法进行了严格的数学分析，证明了在隐藏单元数趋于无穷时训练动力学收敛到无限维常微分方程，并通过数值实验验证了方法的有效性。

    

    我们对一种用于求解随机控制理论中高维Hamilton-Jacobi-Bellman (HJB)偏微分方程的执行者-评论者机器学习算法进行了数学分析和数值研究。评论者网络（价值函数的估计器）的架构设计使得边界条件始终被完美满足（而非纳入训练损失中），并利用有偏梯度降低了计算成本。执行者网络（最优控制的估计器）通过最小化哈密顿量在整个定义域上的积分来进行训练，其中哈密顿量由评论者网络估计。我们证明，当执行者和评论者网络的隐藏单元数量趋于无穷时，其训练动力学在Sobolev型空间中收敛到某个无限维常微分方程（ODE）。此外，在类似凸性的假设条件下（摘要截断）……

    arXiv:2507.06428v3 Announce Type: replace-cross  Abstract: We mathematically analyze and numerically study an actor-critic machine learning algorithm for solving high-dimensional Hamilton-Jacobi-Bellman (HJB) partial differential equations from stochastic control theory. The architecture of the critic (the estimator for the value function) is structured so that the boundary condition is always perfectly satisfied (rather than being included in the training loss) and utilizes a biased gradient which reduces computational cost. The actor (the estimator for the optimal control) is trained by minimizing the integral of the Hamiltonian over the domain, where the Hamiltonian is estimated using the critic. We show that the training dynamics of the actor and critic neural networks converge in a Sobolev-type space to a certain infinite-dimensional ordinary differential equation (ODE) as the number of hidden units in the actor and critic $\rightarrow \infty$. Further, under a convexity-like assu
    
[^96]: 重新审视CP张量分解：统计最优性与快速收敛

    Revisit CP Tensor Decomposition: Statistical Optimality and Fast Convergence

    [https://arxiv.org/abs/2505.23046](https://arxiv.org/abs/2505.23046)

    本文从统计视角对CP张量分解的ALS算法建立了适用于任意阶数、维度和秩张量的非渐近极小极大最优误差界，并提出稳健的TASD初始化方法以提升含噪声场景下的稳定性与准确性。

    

    典型多项式（CP）张量分解是分析高维张量数据的一项基础技术。尽管交替最小二乘（ALS）算法因其简单性和经验上的成功而被广泛用于计算CP分解，但其理论基础——特别是关于统计最优性和收敛行为方面——仍然不够完善，尤其是在含噪声、非正交以及较高秩的设定下。在本工作中，我们从统计视角重新审视CP张量分解，并在信号加噪声模型下对ALS算法提供了全面的理论分析。在合适初始化的假设下，我们为任意阶数、维度和秩的张量建立了非渐近的、极小极大最优的误差界。为实现这样的初始化，我们提出了基于Tucker分解与同时对角化的近似方法（TASD），这是一种稳健的方法，能够在含噪声的场景下提高稳定性和准确性。

    arXiv:2505.23046v2 Announce Type: replace-cross  Abstract: Canonical Polyadic (CP) tensor decomposition is a fundamental technique for analyzing high-dimensional tensor data. While the Alternating Least Squares (ALS) algorithm is widely used for computing CP decomposition due to its simplicity and empirical success, its theoretical foundation, particularly regarding statistical optimality and convergence behavior, remains underdeveloped, especially in noisy, non-orthogonal, and higher-rank settings.   In this work, we revisit CP tensor decomposition from a statistical perspective and provide a comprehensive theoretical analysis of ALS under a signal-plus-noise model. We establish non-asymptotic, minimax-optimal error bounds for tensors of general order, dimensions, and rank, assuming suitable initialization. To enable such initialization, we propose Tucker-based Approximation with Simultaneous Diagonalization (TASD), a robust method that improves stability and accuracy in noisy regimes
    
[^97]: 随机梯度下降的高斯近似与乘子自助法

    Gaussian Approximation and Multiplier Bootstrap for Stochastic Gradient Descent

    [https://arxiv.org/abs/2502.06719](https://arxiv.org/abs/2502.06719)

    本文首次为SGD算法中基于乘子自助法构造置信集建立了完全非渐近的有效性界，逼近速率高达 $1/\sqrt{n}$，且可快于Polyak-Juditsky中心极限定理所能证明的速率。

    

    本文建立了使用随机梯度下降（SGD）算法构造置信集的乘子自助法程序的非渐近有效性。在适当的正则条件下，我们的方法无需逼近Polyak-Ruppert SGD迭代的极限协方差，这使得我们能够推导出凸距离意义下高达 $1/\sqrt{n}$ 阶的逼近速率。值得注意的是，该速率可以快于Polyak-Juditsky中心极限定理所能证明的速率。据我们所知，这项工作首次为SGD算法中自助法近似的精度提供了完全非渐近的界。我们的分析建立在独立随机变量非线性统计量的高斯近似结果之上。

    arXiv:2502.06719v4 Announce Type: replace-cross  Abstract: In this paper, we establish the non-asymptotic validity of the multiplier bootstrap procedure for constructing the confidence sets using the Stochastic Gradient Descent (SGD) algorithm. Under appropriate regularity conditions, our approach avoids the need to approximate the limiting covariance of Polyak-Ruppert SGD iterates, which allows us to derive approximation rates in convex distance of order up to $1/\sqrt{n}$. Notably, this rate can be faster than the one that can be proven in the Polyak-Juditsky central limit theorem. To our knowledge, this provides the first fully non-asymptotic bound on the accuracy of bootstrap approximations in SGD algorithms. Our analysis builds on the Gaussian approximation results for nonlinear statistics of independent random variables.
    
[^98]: 面向多峰分布的自适应方差采样方法

    Sampling with Adaptive Variance for Multimodal Distributions

    [https://arxiv.org/abs/2411.15220](https://arxiv.org/abs/2411.15220)

    该论文提出并分析了一类面向多峰分布的自适应方差采样算法，证明其可解释为加权Wasserstein梯度流并具有KL散度和χ²散度的指数收敛性，同时其无导数版本无需计算势函数梯度即可对非凸势的吉布斯分布进行采样。

    

    受我们此前关于全局优化自适应扩散工作的启发，我们提出并分析了一类用于有界域上多峰分布的自适应采样算法。这些算法与经典的过阻尼朗之万动力学具有相同的结构。我们首先证明，这类带有自适应扩散系数和向量场的线性动力学可以被解释和分析为当前分布与目标吉布斯分布之间Kullback-Leibler（KL）散度的加权Wasserstein梯度流。这直接导出了KL散度和χ²散度的指数收敛性，其收敛速率取决于加权Wasserstein度量和吉布斯势。随后，我们展示了该动力学的无导数版本可用于采样，而无需计算吉布斯势的梯度。对于具有非凸势的吉布斯分布，该方法能够……

    arXiv:2411.15220v2 Announce Type: replace  Abstract: Motivated by our previous work on adaptive diffusion for global optimization, we propose and analyze a class of adaptive sampling algorithms for multimodal distributions on a bounded domain. These algorithms share the structure of classical overdamped Langevin dynamics. We first demonstrate that this class of linear dynamics with adaptive diffusion coefficients and vector fields can be interpreted and analyzed as weighted Wasserstein gradient flows of the Kullback--Leibler (KL) divergence between the current distribution and the target Gibbs distribution. This directly leads to the exponential convergence of both the KL and $\chi^2$ divergences, with rates depending on the weighted Wasserstein metric and the Gibbs potential. We then show that a derivative-free version of the dynamics can be used for sampling without evaluating the gradient of the Gibbs potential. For Gibbs distributions with nonconvex potentials, this approach can ac
    
[^99]: 通过核最近邻学习反事实分布

    Learning Counterfactual Distributions via Kernel Nearest Neighbors

    [https://arxiv.org/abs/2410.13381](https://arxiv.org/abs/2410.13381)

    该论文提出了一种新颖的分布矩阵补全框架，结合基于核的最近邻分布推广方法，在存在非随机缺失数据（未观测混杂）和样本有限的条件下，学习每个单元-结果条目的多元反事实分布。

    

    考虑一个包含多个单元（例如个体、队列、地理位置）和多种结果（例如治疗、时间、项目）的设置，目标是为每个单元-结果条目学习一个多元分布，例如用户在特定移动应用版本下的每周消费和用户参与度的分布。一个常见的挑战是非随机缺失数据的普遍存在——即观测值仅对某些单元-结果组合可用——其中缺失情况可能与分布本身的属性相关，也就是说存在未观测的混杂因素。另一个挑战是，对于任何观测到的单元-结果条目，我们只能获得来自底层分布的有限数量的样本。我们通过将问题转化为一个新颖的分布矩阵补全框架来应对这两个挑战，并引入了一种基于核的最近邻分布推广方法来估计未观测的分布。

    arXiv:2410.13381v4 Announce Type: replace-cross  Abstract: Consider a setting with multiple units (e.g., individuals, cohorts, geographic locations) and outcomes (e.g., treatments, times, items), where the goal is to learn a multivariate distribution for each unit-outcome entry, such as the distribution of a user's weekly spend and engagement under a specific mobile app version. A common challenge is the prevalence of missing not at random data---observations are available only for certain unit-outcome combinations---where the missingness can be correlated with properties of distributions themselves, i.e., there is unobserved confounding. An additional challenge is that for any observed unit-outcome entry, we only have a finite number of samples from the underlying distribution. We tackle these two challenges by casting the problem into a novel distributional matrix completion framework and introduce a kernel-based distributional generalization of nearest neighbors to estimate the unde
    
[^100]: 面向贝叶斯学习的可扩展蒙特卡洛方法

    Scalable Monte Carlo for Bayesian Learning

    [https://arxiv.org/abs/2407.12751](https://arxiv.org/abs/2407.12751)

    本书系统介绍了近十年涌现的可扩展MCMC高级方法（如随机梯度MCMC、非可逆MCMC、连续时间MCMC等），重点阐述在数据量和数据维度上均具可扩展性的贝叶斯计算技术，以满足机器学习与人工智能的应用需求。

    

    本书旨在对马尔可夫链蒙特卡洛（MCMC）算法中的高级主题提供研究生水平的介绍，这些算法广泛应用于贝叶斯计算领域。这些主题（包括随机梯度MCMC、非可逆MCMC、连续时间MCMC以及收敛性评估的新技术）中的绝大多数都是最近十年内才出现的，并推动了该领域近年来在实践和理论上的重大进展。本书特别关注那些在数据量或数据维度方面具有可扩展性的方法，其动机源于机器学习和人工智能领域新兴的高优先级应用。

    arXiv:2407.12751v2 Announce Type: replace-cross  Abstract: This book aims to provide a graduate-level introduction to advanced topics in Markov chain Monte Carlo (MCMC) algorithms, as applied broadly in the Bayesian computational context. Most, if not all of these topics (stochastic gradient MCMC, non-reversible MCMC, continuous time MCMC, and new techniques for convergence assessment) have emerged as recently as the last decade, and have driven substantial recent practical and theoretical advances in the field. A particular focus is on methods that are scalable with respect to either the amount of data, or the data dimension, motivated by the emerging high-priority application areas in machine learning and AI.
    
[^101]: F1 度量的一种可解释替代方案

    An interpretable alternative to the F1 measure

    [https://arxiv.org/abs/2311.11422](https://arxiv.org/abs/2311.11422)

    该论文提出了一种可解释的分类性能指标——不可区分阈值下的精确率（PIT），它不像 AUC 那样会因添加易分类的简单样本而虚高，同时还为 F1 分数赋予了文字上的解释。

    

    如果性能指标能够用文字来解释，它们会更有用。ROC 曲线下面积（AUC）是可解释的，即随机选取的一张含猫图像的得分高于随机选取的一张不含猫图像的概率，但通过添加容易分类的不含猫图像，AUC 会被推向 1。F1 分数避免了这个问题，但无法用同样的方式用文字加以解释。我们提出了一个可解释的指标，用以回答以下问题：当算法被调整到某个阈值，使得它无法再区分被其标记为猫的图像与真正含猫的图像时，被标记为猫的图像实际上确实包含猫的概率是多少？我们将其称为不可区分阈值下的精确率，并证明与 AUC 不同，它不受添加简单样本的影响。我们还为 F1 提供了文字上的解释：最大化 F1 近似地最大化了随机选取的一张真实含猫图像……的概率。

    arXiv:2311.11422v2 Announce Type: replace  Abstract: Performance metrics are more useful if they can be explained in words. The area under the ROC curve (AUC) is interpretable, as the probability that a randomly chosen image containing a cat scores higher than a randomly chosen image without one, but it is pushed towards one by adding images without cats that are easy to classify. The F1-score avoids this problem, but cannot be interpreted in words in the same way. We propose an interpretable metric that answers the following question: when an algorithm is tuned to a threshold so that it can no longer distinguish the images it labels as cats from the images that really contain cats, how often does an image labelled as a cat actually contain one? We call this precision at the indistinguishability threshold (PIT), and show that, unlike AUC, it is unaffected by adding easy cases. We also put F1 into words: maximising F1 approximately maximises the probability that a randomly chosen real c
    
[^102]: 基于整数规划的加速非负张量补全

    Accelerated Nonnegative Tensor Completion via Integer Programming

    [https://arxiv.org/abs/2211.15770](https://arxiv.org/abs/2211.15770)

    该论文提出一种基于整数规划的非负张量补全方法，通过混合条件梯度算法在达到信息论最优样本复杂度的同时，仅需线性于数值容差的oracle调用次数即可收敛到全局最优解，解决了以往方法在计算效率与样本需求之间的矛盾。

    

    张量补全问题在医疗保健、计算机视觉等领域有着广泛的应用。然而，过去的张量补全方法一直面临着一个矛盾：要么能够实现多项式时间的计算，但所需的样本量比信息论速率高出指数倍；要么使用较少的样本，但需要求解NP难问题，而这些问题目前尚无已知的实用算法。最近一种基于整数规划的方法解决了非负张量补全中的这一矛盾。该方法达到了信息论的样本复杂度速率，并采用了混合条件梯度（Blended Conditional Gradients）算法，该算法只需线性于数值容差的oracle调用次数即可收敛到全局最优解。这种方法的代价是，在最坏情况下，oracle步骤需要求解一个整数线性规划问题。尽管存在这一理论上的局限性，数值实验表明该算法能够……

    arXiv:2211.15770v3 Announce Type: replace  Abstract: The problem of tensor completion has applications in healthcare, computer vision, and other domains. However, past approaches to tensor completion have faced a tension in that they either have polynomial-time computation but require exponentially more samples than the information-theoretic rate, or they use fewer samples but require solving NP-hard problems for which there are no known practical algorithms. A recent approach, based on integer programming, resolves this tension for nonnegative tensor completion. It achieves the information-theoretic sample complexity rate and deploys the Blended Conditional Gradients algorithm, which requires a linear (in numerical tolerance) number of oracle steps to converge to the global optimum. The tradeoff in this approach is that, in the worst case, the oracle step requires solving an integer linear program. Despite this theoretical limitation, numerical experiments show that this algorithm can
    
[^103]: 利用隐稀疏马尔可夫随机场对热带牧草育种中高通量表型分析的交互结构建模

    Modeling Interaction Structure in High-Throughput Phenotyping in Tropical Forage Breeding Using Hidden Sparse Markov Random Fields

    [https://arxiv.org/abs/2204.05933](https://arxiv.org/abs/2204.05933)

    本文提出利用隐稀疏马尔可夫随机场驱动的高斯混合模型对无人机采集的高分辨率图像进行建模，实现热带牧草育种中高通量表型分析的植物与背景精确分割，以捕捉植株间的交互结构。

    

    高通量表型分析结合无人机图像遥感技术，可以成为监测和分析植物及农作物（尤其是牧草物种）表型性状的强大工具。从高分辨率航空图像中，可以使用统计图像处理技术获得精确的植物形态数据。无人机的使用能够以快速高效的方式进行大规模数据收集，而无需侵入性的田间干预。然而，需要先进的图像处理技术来提取详细信息，从而深入洞察作物表现，并支持选择更适应环境或对病虫害更具抗性的品种。本文采用由隐马尔可夫随机场（MRF）驱动的高斯混合模型对这些图像进行建模，以便将图像中的植物与背景分离，从而实现……

    arXiv:2204.05933v5 Announce Type: replace-cross  Abstract: High-throughput phenotyping, combined with remote sensing using images captured by drones, can be a powerful tool for monitoring and analyzing phenotypic traits in plants and agricultural crops, especially forage species. From high-resolution aerial images, it is possible to use statistical image-processing techniques to obtain precise data on plant morphology. The use of drones enables large-scale data collection in a fast and efficient manner, without the need for invasive field interventions. However, advanced image-processing techniques are required to extract detailed information, providing insights into crop performance and supporting the selection of varieties that are better adapted to the environment or more resistant to diseases and pests. A Gaussian mixture driven by a hidden Markov random field (MRF) is employed to model these images in order to separate the plants from the background from the images that enable the
    
[^104]: 不公平的实用程序及其改进的第一步

    Unfair Utilities and First Steps Towards Improving Them. (arXiv:2306.00636v1 [stat.ML])

    [http://arxiv.org/abs/2306.00636](http://arxiv.org/abs/2306.00636)

    该论文提出了一个新的公平框架——考虑政策优化哪个效用，定义了信息价值公平，提出不应使用不满足这一标准的实用程序，并探讨了修改实用程序以满足此公平标准可能对最优政策产生的影响。

    

    许多公平标准对政策或预测器的选择进行限制。在这项工作中，我们提出了一个不同的思考公平的框架：我们考虑政策正在优化哪个效用，而不是限制政策或预测器的选择。我们定义了信息价值公平，并建议不使用不满足此标准的实用程序。我们描述了如何修改实用程序以满足这种公平标准，并讨论了这可能对相应的最优政策产生的影响。

    Many fairness criteria constrain the policy or choice of predictors. In this work, we propose a different framework for thinking about fairness: Instead of constraining the policy or choice of predictors, we consider which utility a policy is optimizing for. We define value of information fairness and propose to not use utilities that do not satisfy this criterion. We describe how to modify a utility to satisfy this fairness criterion and discuss the consequences this might have on the corresponding optimal policies.
    

