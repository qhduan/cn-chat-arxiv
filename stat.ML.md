# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Accelerated Gauss-Newton Methods: Uniform Optimality with Inexact, Sketched and Stochastic Linearizations](https://arxiv.org/abs/2612.45365) | 本文提出一种通过每次迭代仅比较两个目标函数值来统一简单步与加速步的高斯-牛顿新方法，使其在驻点附近二次收敛与加速收敛两种情形下同时达到接近理论下界的最优复杂度，并能容忍不精确、草图化和随机的线性化误差。 |
| [^2] | [CoDiet: What went wrong? A methodological retrospective](https://arxiv.org/abs/2612.45322) | 本文对CoDiet个性化营养项目的方法学失败进行了回顾性剖析，指出其小样本图模型建模、将定义性依赖误判为因果、以及研究设计缺陷是导致无法识别饮食干预因果效应的关键原因。 |
| [^3] | [Nearly Minimax Optimal Reinforcement Learning for Two-Player Zero-Sum Linear Markov Games](https://arxiv.org/abs/2612.45316) | 本文针对双人零和线性马尔可夫博弈提出了首个近乎极小极大最优的计算高效算法，通过克服均衡备份非单调性的技术挑战将方差加权回归方法推广到博弈设定，弥补了现有算法与理论下界之间√(dH)倍的遗憾值差距。 |
| [^4] | [Minimax-Optimal Estimation and Debiased Inference for Sparse Neural Network Regression](https://arxiv.org/abs/2612.45246) | 本文针对$\ell_1$惩罚训练的稀疏神经网络非参数回归，证明了估计函数达到极小化最优收敛速率，并通过将神经网络参数导数作为基函数的去偏Lasso方法，实现了具有渐近正态性的统计推断。 |
| [^5] | [Sampling from the antiferromagnetic Potts model via masked diffusions and belief propagation](https://arxiv.org/abs/2612.45123) | 本文提出了一种结合掩码扩散与信念传播的复杂度为 $O(N)$ 的算法，用于在稀疏随机图上采样反铁磁 Potts 模型的低温构型，并证明了当平均度 $\gamma$ 低于 $q(\log q - c_1)$ 时算法以高概率成功，而高于 $q(\log q + c_2)$ 时则失败。 |
| [^6] | [CryoEmu: From Raw Cryo-EM Particles to All-Atom Biomolecular Ensembles via Pair-Representation Mixtures](https://arxiv.org/abs/2612.44996) | CryoEmu通过在预训练生物分子扩散模型的成对表示空间中构建混合模型，直接从原始冷冻电镜颗粒图像生成全原子构象系综，无需先重建密度图即可恢复分子机器的广泛构象状态。 |
| [^7] | [Underdamped Mirror Langevin Algorithms](https://arxiv.org/abs/2612.44991) | 该论文提出欠阻尼镜像朗之万算法（UMLA），证明了欠阻尼镜像朗之万扩散在Hessian度量凸域上具有指数收敛性，并给出了无需接受-拒绝步骤的高效迭代复杂度采样保证。 |
| [^8] | [Aligning LLMs with Human Response Distributions via Energy Score Post-Training](https://arxiv.org/abs/2612.44975) | 提出ESPOT能量分数后训练方法，通过平衡保真度与多样性来微调LLM，使其匹配人类对开放式问题的回答分布，且无需密度估计或单独训练的奖励模型，并能利用不完整数据记录。 |
| [^9] | [\'Emery generative adversarial networks](https://arxiv.org/abs/2612.44938) | 本文提出一个以神经网络为生成器和判别器的生成对抗框架，在 Émery 拓扑下近似半鞅，构造了诱导该拓扑的度量族并给出对所有度量同时最优的线性投影。 |
| [^10] | [Echo State Networks for Time Series Forecasting: Literature Review and Bibliometric Analysis](https://arxiv.org/abs/2612.44799) | 本文通过对OpenAlex数据库中726篇文献的系统筛选与文献计量分析，综述了回声状态网络在时间序列预测领域的研究现状，发现该领域自2020年以来快速扩张，主要应用集中于合成/基准数据、环境和能源领域。 |
| [^11] | [PSC: A Communication-Efficient and Scalable Decentralized Coordination Framework for Multi-Agent Systems](https://arxiv.org/abs/2612.44690) | 提出PSC框架，通过智能体仅传递标量优先级信号、协调器反馈标量压力信号的机制，以单轮通信实现多智能体资源协调的去中心化、高效、可扩展与可解释。 |
| [^12] | [Learning from Few Extremes: Conformal Prediction Using L-Moments](https://arxiv.org/abs/2612.44624) | 该论文提出一种基于广义帕累托分布L-矩估计的查表式共形预测上界方法，通过预先计算的标准误倍数对极端分位数进行向上调整，在保持目标覆盖率的同时解决了现有方法过于保守的问题。 |
| [^13] | [The Price of Joint Differential Privacy in Bandits](https://arxiv.org/abs/2612.44592) | 本文给出了多臂老虎机中联合差分隐私下极小极大遗憾的紧致刻画，证明隐藏臂选择可将隐私代价从可见臂情形的 K/ε 降低至最多 K^{1/2}/ε，且在短时间范围内隐藏臂还能进一步降低遗憾。 |
| [^14] | [Approximation of posterior distributions via modulation over equivalence classes](https://arxiv.org/abs/2612.44544) | 该论文提出一个新框架，通过在精心选取的等价类上对目标后验进行解积分表示，并利用现有近似在这些类上的重新归一化来调制该近似，从而在保留精确条件分布的同时，证明在任何 f-散度下有限样本精度的提升。 |
| [^15] | [Limited Relative Precision in Time Series Foundation Models: A Diagnosis on Nearly Deterministic Series](https://arxiv.org/abs/2612.44540) | 时间序列基础模型因相对精度不足，在近乎确定性的自回归序列上产生超过噪声本身的可避免误差；通过“拟合滤波器—预测残差—逆滤波”这一无需训练的诊断方法，可将此类失败率从50%-95%大幅降至1%-27%。 |
| [^16] | [A Convex Gaussian Min-Max Theorem for Matrix Variables](https://arxiv.org/abs/2612.44434) | 本文受CGMT与近似消息传递（AMP）联系的启发，将凸高斯极小极大定理框架从向量扩展到矩阵值优化变量，通过用格拉姆矩阵平方根替代向量范数并进行额外的极小极大优化，证明了原始优化与辅助优化的归一化最优值在 $L^1$ 意义下收敛。 |
| [^17] | [Decision-Entropy Modulus: Sharp Complexity Characterizations for Offline Bandits](https://arxiv.org/abs/2612.44285) | 该论文提出决策熵模量这一新的几何复杂度度量，通过将近优动作集的覆盖型决策熵与局部 $L_2$ 球半径校准，能以双对数精度刻画紧凸函数类下离线老虎机学习的样本复杂度，突破了单半径离线 DEC 固有的 $\Theta(\log K)$ 差距。 |
| [^18] | [Which functions do neural networks get wrong? A census of small networks on Boolean functions](https://arxiv.org/abs/2612.44259) | 本文对四、五输入的全部43亿个布尔函数进行了小型神经网络的大规模普查，绘制出网络失败的分布地图，并证明其泛化行为大部分无需训练即可预测——网络倾向于选择需要更少权重来拟合的补全真值表，且tanh与ReLU网络在不同函数上可呈现截然相反的表现。 |
| [^19] | [Proper Sample Compression Requires Exponential Size](https://arxiv.org/abs/2612.44200) | 本文证明恰当样本压缩在最坏情况下需要指数级大小 $2^{\Theta(d)}$，从而否定了线性样本压缩猜想的恰当变体，并排除任何多项式界的可能性。 |
| [^20] | [Overlooked Tangential Dilemma in Continual Learning: Stability--Plasticity Dilemma in Projection and Regularization Methods](https://arxiv.org/abs/2612.43795) | 本文首次将持续学习的稳定性-可塑性困境分解为切向与法向分量，通过新定理定量证明现有基于投影和正则化的方法均无法解决一直被文献忽视的切向困境，并据此识别了性能损失的根本原因。 |
| [^21] | [Mitigating parameter-induced uncertainty in autoencoder-based anomaly explanation](https://arxiv.org/abs/2612.43683) | 该论文揭示了自编码器参数自由度会导致异常解释中的不确定性（异常特征扰动会传播到正常特征），并提出高斯噪声增强策略来缓解这一问题。 |
| [^22] | [Statistical Inference for Prompt-Dependent Pareto Ranking in Multi-Objective LLM Evaluation](https://arxiv.org/abs/2612.43646) | 该论文提出了一种基于提示词的多元Bradley-Terry统计模型，通过Ising型交互项刻画提示词异质性与跨目标依赖性，为多目标LLM评估中从含噪声的成对比较中进行帕累托排序的统计推断建立了框架。 |
| [^23] | [Coupled Replay for Selective Inference After Agentic Data Analysis](https://arxiv.org/abs/2612.43409) | 提出Coupled Replay方法，利用日志中精确的授权概率设定统一阈值来重放数据智能体的访问权限，将重放运行转化为精确的选择性统计检验，在固定重放预算下比调优基线的检验功效提升约1.79–1.94个百分点。 |
| [^24] | [Infinite-Width Limit of Transformers via Tensor Programs](https://arxiv.org/abs/2612.43392) | 本文提出一种采用1/√n缩放标量点积的张量程序语言，使多层Transformer在无限宽度极限下注意力分数保持随机性，并刻画了注意力分数、向量坐标与经验矩的联合极限分布。 |
| [^25] | [What Must Be Learned to Adapt? Decision-Directed Identification Under Environment Shift](https://arxiv.org/abs/2612.43326) | 论文提出决策导向辨识（DDA）框架，通过刻画每个候选控制器决策失效的环境集合来量化“需要学习多少”，使机器人在环境变化时以最少的在线探测步骤选出可接受控制器，探测次数比随机选择减少41%至63%，且所选控制器性能接近库中最优。 |
| [^26] | [When Does Conformal Recalibration Improve Proper Scores? Exact MCB-DSC Decomposition, Break-Even Thresholds, Score-Guided Conformalization, and Cross-Modality Regimes](https://arxiv.org/abs/2612.43267) | 本文建立了连接共形预测与适当评分规则的统一理论，提出精确的MCB-DSC准则——当且仅当误校准的改进量超过判别能力的损失时共形再校准才能改进期望评分，并据此给出盈亏平衡阈值、评分引导的共形化方法以及跨模态任务下的适用条件。 |
| [^27] | [EXCEED: Distribution-Free False Discovery Control for Anomaly Localization from Nominal Images Only](https://arxiv.org/abs/2612.43145) | 提出 EXCEED 方法，仅使用正常校准图像即可实现异常定位的无分布错误发现率（FDR）控制，通过复合 e 值克服了传统保形 p 值方法的分辨率限制和 FDR 失控问题。 |
| [^28] | [One More Fit Can Eliminate Variance Overestimation in Cross-Validated Model Comparison](https://arxiv.org/abs/2612.43100) | 本文提出OneFit方法，通过为每个模型增加一次预指定的重叠拟合并对部分观测值重复评分，使差分与单元内中心化相互抵消折间整体偏移，从而消除交叉验证模型比较中方差的系统性高估，同时保持估计的期望精确性与全局期望方差控制。 |
| [^29] | [CORNER: Sample-Efficient Assignment of Language Models in Agentic Workflows](https://arxiv.org/abs/2612.43049) | CORNER通过让分配方案之间相互借鉴经验，将有向无环图（DAG）结构智能体工作流中的语言模型分配搜索空间从(L+1)^K种方案压缩到每个任务仅需评估O(KL log(KL))种，从而在成本预算内高效找到最优的模型分配。 |
| [^30] | [When Does Learning to Predict Imply Learning to Explain? Sharp Guarantees for Global Feature Importance](https://arxiv.org/abs/2612.43029) | 该论文首次以匹配的极小极大界统一刻画了“学习预测”与“学习解释（估计全局特征重要性）”的难度差异，证明在特征足够多时最优误差为 $r\ln(1/r)$ 量级、特征较少时可降至 $r$ 量级，并通过用分类器在保留样本上的错误校正贡献估计达到了该最优速率。 |
| [^31] | [Query Limits for Cost Reduction at Fixed Quality](https://arxiv.org/abs/2612.42993) | 本文证明了在固定质量下降低黑盒策略成本的精确查询阈值——至多 t+1 次查询即可保证成本节省（低于 t+1 次则在某些策略上完全无法节省），并给出一个简单包装器，能保证获得任何同查询预算包装器所能实现节省的最佳常数比例。 |
| [^32] | [Robust gradient boosting for functional regression](https://arxiv.org/abs/2612.42991) | 该论文提出了一种用于标量对函数回归的稳健树型梯度提升框架，克服了现有稳健函数回归方法局限于线性模型、依赖计算代价高昂的核方法以及受函数空间稀疏性影响等局限性。 |
| [^33] | [An End-to-End Error Analysis of MeanFlow for One-Step Generative Modeling](https://arxiv.org/abs/2612.42909) | 该论文为MeanFlow一步生成建模建立了端到端的有限样本Wasserstein误差界，证明对于任何有界支撑的目标分布（包括奇异分布），单个学习到的映射在合适的停止时间和优化精度下可达到$(\log n)^{-1/2}$阶的高概率2-Wasserstein误差。 |
| [^34] | [A coding interpretation of the EM algorithm](https://arxiv.org/abs/2612.42895) | 本文从“寻找观测数据最短描述”的编码视角重新推导EM算法，解释了其Q函数的来源、似然单调递增与收敛行为，并将该视角自然推广到变分贝叶斯方法。 |
| [^35] | [Pair, Freeze, Correct: Auditing Model Updates with Few Reference Labels](https://arxiv.org/abs/2612.42867) | 提出pair-freeze-correct方法：通过按代理判定变化对模型新旧版本的响应配对进行分层，用LLM裁判置信度分配少量参考标签并校正全总体代理变化，同时借助历史审计标签提升精度，从而以极少参考标签高效审计模型更新。 |
| [^36] | [PolicyPFN, a Pretrained Transformer for Estimating Policy Effects from Panel Data](https://arxiv.org/abs/2612.42840) | PolicyPFN是一个在约4300万个模拟面板数据上预训练的Transformer模型，无需额外训练即可估计面板数据中的政策效应，在23个公开面板数据上的评估显示其估计误差显著低于双重差分法、合成双重差分法和事件研究法等传统因果推断方法。 |
| [^37] | [Layer Dynamics in the Steady State of SGD](https://arxiv.org/abs/2612.42779) | 本文揭示了SGD噪声如何决定网络各层增益的稳态动力学，发现小批量噪声降低增益而各向同性噪声提高增益，且耦合层增益以噪声协方差与Hessian矩阵交换子所决定的速率相互循环转动。 |
| [^38] | [Counterfactual Advantage-Guided Thompson Sampling for High-Dimensional Feature Selection](https://arxiv.org/abs/2612.42752) | 提出CATS方法，将有状态的回合式子集搜索与全局Beta-伯努利赌博机相结合，并利用闭式谱岭LOOCV评分和反事实优势引导机制，克服了非线性、纯成对交互与共线性情形下高维特征选择的三大瓶颈。 |
| [^39] | [Multi-Source Transfer Learning via Selective Latent Graph Fusion](https://arxiv.org/abs/2612.42739) | 该论文提出选择性潜在图融合方法，通过数据无关的潜在缓冲区路由各源信息，并利用dropout代价函数筛选有益源，理论上保证在好源对齐、坏源分离的条件下，全局最优解能够恢复有信息量的源并保护目标估计免受有害源影响。 |
| [^40] | [Robust Conformal Selection under Fine-Label Shift](https://arxiv.org/abs/2612.42479) | 本文提出鲁棒保形选择（RCS）方法，通过为类别特定的重要性权重构建联合置信区域并取最大的加权保形 p 值，在细粒度标签偏移下依然保证错误发现率（FDR）控制的候选目标选择。 |
| [^41] | [The Do-No-Harm Contract: Towards Modular Updating in Machine Learning Pipelines](https://arxiv.org/abs/2612.42330) | 该论文提出“无害契约”概念，刻画了机器学习流水线中的预测模块在何种条件下可以更新模型而不损害任何下游决策用户，并给出了仅凭自身数据进行自我验证的方法。 |
| [^42] | [Does the Mask Know Where to Cut? Separating Topology from Weight Placement in Rewiring Nulls](https://arxiv.org/abs/2612.42318) | 本文证明重连零模型统计量可分解为拓扑布线与权重放置两项，并提出将零模型权重规则统一应用于观测与重连拓扑的方法以精确分离二者，发现权重放置在神经网络剪枝和连接组储备池中均有显著影响。 |
| [^43] | [High-Accuracy Sampling by Smoothing and Terminal Rejection](https://arxiv.org/abs/2612.42296) | 提出终端拒绝弹球粒子采样器（TR-BPS），在 Moreau 包络平滑的代理势上运行弹球粒子采样器，并在轨迹终点用精确势函数做单次拒绝检验，从而实现对复合对数凹分布的高精度采样，且平滑尺度可固定而无需随目标精度调整。 |
| [^44] | [An Order-Optimal Second-Order Algorithm for Nonconvex--Concave Minimax Optimization](https://arxiv.org/abs/2612.42152) | 本文提出的加速近端三次正则化（APCR）算法以 O(ε^{-18/7}) 的阶数最优预言机复杂度求解非凸-凹极小极大问题，并给出了匹配的下界，是该类问题首个达到最优复杂度的二阶算法。 |
| [^45] | [SPIN-BO: Source-Guided Protein-Protein Interaction Discovery for New Targets](https://arxiv.org/abs/2612.42104) | SPIN-BO提出了一种源引导的贝叶斯优化框架，通过自适应校准的源响应均值与源监督的蛋白质对表示两种迁移机制，在有限的靶点实验预算下高效发现针对新相互作用伙伴的高响应突变体。 |
| [^46] | [Is Quantile Temporal-Difference Learning Minimax Optimal in Wasserstein Distances?](https://arxiv.org/abs/2612.42101) | 本文提出秩依赖分位数时序差分学习方法，通过为更极端的分位数分配更大步长，首次在所有p-Wasserstein距离下同时建立了非渐近误差界，并证明其统计误差可达到与分位数个数无关的T^{-1/2}极小极大最优速率。 |
| [^47] | [Conditional Flow Matching: Statistical Guarantees and Stability of Generation](https://arxiv.org/abs/2612.42058) | 本文为条件流匹配建立了统计理论保证，证明在响应Lipschitz与Hölder正则性条件下，速度回归的估计速率可转化为平方Wasserstein误差速率（该速率取决于流形的内蕴协变量维度），同时揭示了仅有有界速度雅可比不足以保证KL散度误差收敛。 |
| [^48] | [Resolution Limit of Contrastive Learning on Thermal Hardware](https://arxiv.org/abs/2612.42037) | 该论文的核心创新是证明：在热硬件上学习分布时，有限钳位的偏差并非需要消除的误差，而是对比更新中维持多个答案、防止机器坍缩到单一结果的必要成分，且有限强度单侧钳位的平衡传播在平衡与慢学习条件下等价于通过钳位噪声信道的最大似然推断。 |
| [^49] | [Dimension Reduction for Comparison and Optimization](https://arxiv.org/abs/2612.42036) | 该论文针对由多面体比较锥诱导的预序，刻画了能精确保留改进关系和帕累托最优性的最小维线性评分函数，并证明保持帕累托集通常比重现所有两两比较需要少得多的评分维数。 |
| [^50] | [Training thermodynamic computers by backpropagation](https://arxiv.org/abs/2612.42035) | 本文提出通过对模拟随机轨迹进行反向传播，直接从任务标签学习热力学计算机的物理相互作用，摆脱了对黑盒搜索、数字教师轨迹或中间状态指定的依赖，并成功实现了基于自主随机弛豫的MNIST手写数字识别。 |
| [^51] | [Inverse Propensity Weighting for In-Context Treatment Effect Estimation](https://arxiv.org/abs/2612.41970) | 提出了ITFM方法，利用逆倾向得分加权在固定上下文预算内选择示例样本，使表格基础模型无需重新训练即可准确估计处理效应，并证明跨处理组平衡协变量可消除偏差。 |
| [^52] | [The Origin Matters: Optimal Approximation for Monotone Submodular Maximization with Feasible Queries](https://arxiv.org/abs/2612.41940) | 本文证明了可行查询约束下单调DR-子模最大化问题的最优近似比恰为1/2，确定了依赖弱收益递减参数与曲率的最优系数，从而证实了原点可及性带来的1-1/e与1/2近似比差距无法消除。 |
| [^53] | [Spatial Localized Approach for LLM Watermarks Detection under Human Edits](https://arxiv.org/abs/2612.41934) | 该论文提出一种空间局部化的水印检测方法，通过概率分类学习词元级分数、自适应选取信号更强的文本窗口并结合自助法校准，在人类编辑导致水印稀疏以及高温生成导致全局检测失效的情况下，仍能可靠地检测大语言模型生成文本中的水印。 |
| [^54] | [Simultaneous risk certification and robustness to distributional shift for scenario decisions](https://arxiv.org/abs/2612.41884) | 该论文证明场景方法中用于决策的同一样本可同时认证决策对以Wasserstein距离度量的分布偏移的鲁棒性，并通过构建对所有扰动大小同时有效的无分布置信带，精确界定了任意Wasserstein半径下的最坏情况约束违反风险。 |
| [^55] | [Asymptotic Properties and Bias-Corrected Oblique Extensions of Random Forests in High-Dimension, Low-Sample-Size Settings](https://arxiv.org/abs/2612.41815) | 本文证明在高维小样本（HDLSS）情形下，轴对齐随机森林在稠密弱信号下必然失效（误分类率收敛到 1/2），且标准斜向随机森林存在与类内迹相关的固有偏差，据此提出了偏差校正的斜向随机森林扩展方法。 |
| [^56] | [Resolving Structure in Singular Bayesian Learning: Sample Insertion, Thermodynamic Geometry,and Higher-Order Response](https://arxiv.org/abs/2612.41807) | 该论文通过将单个观测的似然权重从零提升到一，将奇异学习理论与 Fisher 几何及随机热力学联系起来，揭示了拥有相同 λ、ν 但后验结构不同的模型（高斯混合与乘积模型）在涨落-耗散比和高阶修正上从相反方向趋近的差异，从而分辨了传统 SLT 不变量无法区分的后验结构。 |
| [^57] | [Doubly Robust Causal Inference in Vertically Federated Data](https://arxiv.org/abs/2612.41791) | 该论文提出了一种垂直联邦数据下估计平均处理效应的双稳健框架，通过仅传输一次客户端级Gram矩阵来避免传输详细协变量数据，其联邦估计过程与经典AIPW估计量求解相同的估计方程，并在温和条件下保持双稳健性与有效性。 |
| [^58] | [Second Order Diffusion Sampling with Linear Dimension Dependence under Minimal Assumptions](https://arxiv.org/abs/2612.41754) | 该论文提出了一种新的ODE离散化方案，在最小的得分函数假设下实现二阶扩散采样，在对目标精度的依赖改进至 $1/\sqrt{\varepsilon}$ 的同时保持线性的维度依赖。 |
| [^59] | [The Geometry of Latent Recovery in Categorical Admixture Models](https://arxiv.org/abs/2612.41741) | 该论文通过对狄利克雷均值变换的微分分析，证明了类别混合模型中每篇文档 $2K$ 个观测值是主题向量与狄利克雷参数联合可辨识的充要条件，并推导了文档分布差异与潜在参数恢复误差之间的逆不等式。 |
| [^60] | [Robust Empirical Bayes for Subgroup Conformal Prediction](https://arxiv.org/abs/2612.41729) | 本文提出了一种稳健经验贝叶斯保形预测方法，通过根据源子组与目标子组的一致性动态调整信息借入权重，在保证目标子组有限样本覆盖率的同时有效缩短预测区间。 |
| [^61] | [How Much Must a Diffusion Network Amplify Its Input? Bounds and Measurements for Noise and Clean-Data Prediction](https://arxiv.org/abs/2612.41725) | 该论文从理论上证明：在数据几乎不变的像素处，预测噪声的扩散网络必须将输入变化放大约为噪声水平的倒数，而预测干净数据的网络平均无需放大，且该界限对任意有限协方差的数据分布均成立，为预测目标选择问题提供了不依赖特定数据或网络模型的普适解释。 |
| [^62] | [PhyloBandits: Contextual Bandits with Action-Dependent Support for Evidence-Adaptive Phylogenetic Inference](https://arxiv.org/abs/2612.41627) | 提出 PhyloBandits，将证据自适应系统发育推断形式化为具有动作相关支持的上下文老虎机（CB-ADS）问题，通过将路线价值分解为可支持论断比例与准确性两个不确定性感知因素，在成本约束下用乐观规则选择最优推断路线。 |
| [^63] | [Faster Nested Cross-Validation](https://arxiv.org/abs/2612.41602) | 论文揭示了一个简单却鲜为人知的事实——在V折交叉验证内部运行(V-1)折交叉验证时，两个循环可复用相同的折从而使拟合量减半，并进一步提出基于Steiner系统的交叉验证方案，允许更少的内部折数同时仍能重用拟合，且统计性能损失通常很小。 |
| [^64] | [Simulation-Free Variational Inference for Latent Continuous-Time Markov Chains](https://arxiv.org/abs/2612.41583) | 提出CTMC Matching——一种无模拟的变分推断方法，通过直接参数化后验时间边缘分布并利用KL最优路径测度的显式指数倾斜结构，实现对潜在连续时间马尔可夫链的高效端到端学习。 |
| [^65] | [Measuring the calibration of non-binary ratings](https://arxiv.org/abs/2612.41565) | 本文的核心贡献是证明原本为二元评分置信度校准评估开发的累积统计方法，可以扩展应用于评估非二元评分（如李克特量表和连续评分区间）的置信度校准。 |
| [^66] | [JETO: Joint Estimation of Treatment Assignment and Outcomes for Heterogeneous Treatment Effect Analysis](https://arxiv.org/abs/2612.41513) | JETO 通过条件流匹配学习处理分配与结果的联合条件分布，仅用单一模型即可同时获得处理效应估计、特定处理均值、倾向得分和条件结果密度，并在多个基准上取得最低的平均相对 PEHE。 |
| [^67] | [Text-assisted conformal causal inference for randomized trials with missing outcomes](https://arxiv.org/abs/2612.41200) | 该论文提出了一个文本辅助的共形因果推断框架，利用文本嵌入或大语言模型预测，为存在缺失结局的随机试验中的个体处理效应构建具有有限样本覆盖保证的预测区间。 |
| [^68] | [Estimator-Aware Residual Transport Couplings for Multilevel MCMC](https://arxiv.org/abs/2612.40816) | 该论文提出面向多层MCMC的估计器感知残差输运耦合方法，基于离散化尺度残差微分同胚推导出KL/χ²散度与IMH/SNIS方差的领先阶展开，揭示分布拟合与估计器方差服从不同规律，并证明SNIS与加性Stein控制变量在一阶意义上等价，从而在相邻层级差异较大时仍保持耦合稳健性。 |
| [^69] | [Directed Kernel Regression of Gradient Boosted Decision Tree Margins for Spatiotemporal Forecasting](https://arxiv.org/abs/2612.40352) | 提出KERMIT-Boost，通过对XGBoost的决策树边际施加有向核加权局部线性回归（结合对称空间核与非对称时间核），使梯度提升模型能够利用时空邻近观测信息进行时空预测。 |
| [^70] | [Which Observations Should AI Label? Optimal Query Strategy for Optimal Statistical Inference](https://arxiv.org/abs/2612.39758) | 本文提出了一个统一框架，证明了对查询所得AI合成标签的最优利用方式可达到半参数效率界，并推导出形如注水法则的最优查询策略——在有限预算下优先查询合成标签信息量最大的观测单元。 |
| [^71] | [Scalable Multi-object Tracking with STARS: A Structured Trans-dimensional Rao-Blackwellised Gibbs Sampler](https://arxiv.org/abs/2612.36289) | 本文提出STARS——一种结构化跨维Rao-Blackwellised吉布斯采样器，通过将RJMCMC嵌入序贯分块吉布斯采样并在降维条件空间中解耦目标数量变化与状态估计的强依赖，实现了无需预设最大目标数的可扩展多目标检测与跟踪。 |
| [^72] | [Identifiable Feedback-Controlled Latent Flow for Unpaired Single-cell Spatio-Temporal Dynamics](https://arxiv.org/abs/2612.35877) | 该论文提出scIFLF生成框架，通过物理启发的结构先验将潜在流分解为发育漂移与功能吸引子反馈，并证明基因调控雅可比矩阵具有唯一可识别性，从而能够从非配对空间转录组快照中可靠地发现基因调控机制。 |
| [^73] | [A Bayesian Framework for Evaluating Large Language Models as Synthetic Participants](https://arxiv.org/abs/2612.35815) | 该论文提出了一个结合生成式认知模型、摊销贝叶斯推断和自适应实验设计的贝叶斯测量框架，用于评估大语言模型作为合成参与者的可靠性、人类相似性与跨任务一致性，发现LLM响应虽更可预测但缺乏人类偏好的多样性，且自适应查询可减少50-75%的试验次数。 |
| [^74] | [When Should Models Adapt? Calibrated Point-wise Gains from the Flip Set](https://arxiv.org/abs/2612.34865) | 提出CAG-Nest方法，通过从带标签偏移域学习更新翻转中“纠正与错误”的划分，并利用共形预测对逐域部署决策进行校准，保证在至多α比例的新域上不劣于已部署模型，从而解决测试时自适应“何时该用、在哪些点上用”的部署决策问题。 |
| [^75] | [Sharp Resolution Limits for Recovering Metric Graph Topology from Diffusion Scores](https://arxiv.org/abs/2612.34206) | 本文刻画了扩散分数唯一确定度量图拓扑的临界学习精度阈值——在幂律噪声调度下按 $C_a \rho^{a+1}$ 缩放且与维度无关，并通过加权 Jensen-Shannon 热流恒等式推导出匹配的上下界。 |
| [^76] | [On Regret Bounds of Quantum Bandit Algorithms](https://arxiv.org/abs/2612.32696) | 本文证明了逐臂量子老虎机算法在多臂和线性设置下的极小极大遗憾下界 $\Omega(n\sigma\log T)$ 与 $\Omega(\sigma d\log T)$，并借助改进的量子蒙特卡洛均值估计器获得了在对数因子上接近最优的上界，相比现有 Montanaro 方法改进了 $\log^{3/2}T\log\log T$ 倍。 |
| [^77] | [Bayesian Inference for Block-Regularized Cross-Validation: Model Evaluation and Selection in Text Learning](https://arxiv.org/abs/2612.30736) | 本文提出块正则化交叉验证（m×2 BCV）方法，并建立统一的贝叶斯推断框架，利用Dirichlet-多项模型和KL散度量化文本数据切分中类别标签分布的一致性并刻画最小样本量，从而为文本学习的模型评估与选择提供定量统计推断。 |
| [^78] | [MARL-CD: Cooperative Multi-Agent Reinforcement Learning for Causal Discovery](https://arxiv.org/abs/2612.21466) | MARL-CD 提出将因果发现中的DAG学习建模为严格DAG流形上的变量级马尔可夫博弈，为每个变量分配一个参数共享的智能体并配备完整的单步图编辑操作符，从而在每一步保证100%无环性，同时克服了现有单智能体强化学习方法在信用分配、解码复杂度和数据条件化方面的权衡缺陷。 |
| [^79] | [Neural Estimation with Deep Sets: Sample-Size Transfer and Statistical Efficiency](https://arxiv.org/abs/2612.21119) | 该论文通过建立Deep Sets神经估计与广义矩方法之间的理论联系，从理论上解释了“样本量迁移”现象，即用较小训练样本量训练的Deep Sets神经估计器无需重训即可直接应用于更大推断样本量的数据且保持统计精度。 |
| [^80] | [Validating Identifying Functionals Across Causal Diagrams](https://arxiv.org/abs/2612.07232) | 提出了一种基于“推导有向无环图”的验证框架，可判定从某一因果图推导出的识别泛函在其他因果图下是否依然有效。 |
| [^81] | [A unified pairwise distribution matching framework for graph domain adaptation under structure shift](https://arxiv.org/abs/2612.06033) | 提出了一个统一的成对分布匹配框架来缓解图域自适应中的条件结构偏移问题，该框架将现有方法统一为矩匹配形式，并提出了一种基于相连节点对上校准概率预测器的全新似然方法。 |
| [^82] | [EPR-NF: Simulation-Free Learning of Non-Equilibrium Energy Landscapes with Self-Bootstrapping Normalizing Flows](https://arxiv.org/abs/2611.35996) | 提出EPR-NF，一种基于自举归一化流的无模拟方法，可直接从给定漂移场学习高维随机系统的非平衡能量景观，并通过结合自采样EPR损失与HJB残差的增强损失显著提升精度。 |
| [^83] | [Where Is a Prediction Model Miscalibrated, and for Whom? Local Audits in Outcome-Learned Pockets](https://arxiv.org/abs/2611.02639) | 该论文提出一种局部审计方法，通过基于结果重要性学习相似性“口袋”来定位预测模型在哪里失准以及对哪些人口群体存在系统性预测偏差，弥补了总体平均值和AUC等指标掩盖局部失准问题的不足。 |
| [^84] | [Ask to Learn: Query-Based Collaborative Reinforcement Learning](https://arxiv.org/abs/2610.27606) | 该论文提出了基于查询的协作强化学习新框架，使仅有离线数据的学习者无需直接与环境交互，即可通过自适应地向持有互补信息的协作者查询状态-时间对来突破离线数据覆盖范围的限制，并针对有限视界表格型问题给出了所需查询次数的实例依赖信息论下界。 |
| [^85] | [Learning a Mixture of GFlowNets](https://arxiv.org/abs/2610.07562) | 提出了一个描述GFlowNets混合体的通用理论框架，将其细分为连续索引（CI）和离散索引（DI）两类：前者通过随机特征扩展与谱移位可证明地提升采样器的表达能力并降低学习不稳定性，后者统一了已有训练方法并支撑了新提出的分层条件化（SC）GFlowNets。 |
| [^86] | [Gradient-Free Sampling from Generative Models via Stochastic Bounded Extremum Seeking](https://arxiv.org/abs/2610.04568) | 该论文提出一种无需梯度评估的生成模型采样方法，通过用模型值的高频抖动余弦替代得分漂移项，将有界极值搜索理论扩展到伊藤过程，从而在高频平均极限下恢复朗之万MCMC和扩散模型逆时SDE，并证明了O(1/√ω)的均方收敛速率。 |
| [^87] | [Iterative Exact Discrete Guidance for Energy-Based Sampling](https://arxiv.org/abs/2609.37043) | 提出了一种迭代精确离散引导框架（IEDG），沿退火路径逐步学习玻尔兹曼倾斜的阶段局部后验修正，并以相对有效样本量自适应调节步长，从而实现对大型离散状态空间上非归一化多峰目标分布的精确采样。 |
| [^88] | [Brownian Heads for Deep ReLU Representations: Activation Mass and the Cost of Same-Sample Selection](https://arxiv.org/abs/2609.21422) | 该论文提出“布朗头”复杂度分析框架，以激活质量给出深度ReLU表示的精确Rademacher复杂度界，并首次量化了在同一批样本上选择隐藏特征所产生的额外选择成本，将其与实现尺度分离开来。 |
| [^89] | [An Analysis of Self-supervised Pre-training with Dependent Samples](https://arxiv.org/abs/2609.05031) | 该研究证明，在自监督预训练中，尽管同一数据点的不同增强之间存在相互依赖性，将它们汇集在一起学习比将数据划分为独立子集的基线方法是更好的选择。 |
| [^90] | [Matched Queries for Curvature and Density at Branching Junctions](https://arxiv.org/abs/2609.01319) | 本文提出在两个噪声尺度下进行匹配得分查询并相减的方法，消去切向贡献后线性地暴露出包含分支曲率与对数密度斜率信息的项 G，并证明在已知各射线的切向方向与权重时，交汇点处全部 sD 个分支参数可被唯一识别。 |
| [^91] | [A Statistical Difference between Single-Layer Learning and Hierarchical Learning in Wide Neural Networks](https://arxiv.org/abs/2607.23397) | 本文证明了在宽神经网络中，固定输入层权重（单层学习）比训练这些权重（分层学习）产生更大的贝叶斯泛化误差，且训练权重会在参数空间中引入奇异性，从而揭示了两种无限宽度理论框架之间的统计学差异。 |
| [^92] | [The Spectral Structure of Latent Treatment Effects](https://arxiv.org/abs/2607.10926) | 本文证明SPO矩序列可由单个可观测算子生成，两个处理组矩阵商之差相似于潜在处理效应的对角矩阵，从而通过谱分解直接读出异质性处理效应（特征值）与目标-代理特征（左特征向量），实现了未观测混杂下的处理效应识别。 |
| [^93] | [Quantitative Local Convergence of Mean-Field Stein Variational Gradient Flow](https://arxiv.org/abs/2605.09456) | 本文首次为均场Stein变分梯度流（SVGD）在环面上Riesz型核情形下建立了强范数意义下的定量局部收敛理论，给出了依赖维数与正则性参数的显式多项式 $L^2$ 收敛速率，并证明该速率在某些情形下是最优的。 |
| [^94] | [Optimal Regret for Single Index Bandits](https://arxiv.org/abs/2605.09454) | 本文提出简单的两阶段算法 ZoomSIB-UCB（先用归一化 Stein 估计器估计投影方向），首次为一般非单调奖励函数下的单指标赌博机问题建立了最优遗憾保证，填补了此前最优界为 $\tilde{\mathcal{O}}(T^{3/4})$ 的理论空白。 |
| [^95] | [A Transport Geometry of Benign Overfitting](https://arxiv.org/abs/2604.08625) | 该论文证明了最小范数线性回归中良性过拟合的方差在特征值对数谱的最优传输度量下保持稳定，并给出精确常数（秩k更新至多改变k/n的归一化有效自由度、对数谱Wasserstein距离下8/(27n)的Lipschitz常数），从而确立了对数谱的传输几何是刻画良性过拟合稳定性的正确度量。 |
| [^96] | [Profile Graphical Models](https://arxiv.org/abs/2603.28423) | 本文提出了一类名为“轮廓图形模型”的新型图模型，能够在单一图中刻画外部风险因子如何改变多变量间的条件独立结构，并建立了相应的马尔可夫性质与更强大的推断框架。 |
| [^97] | [Spectral Bayesian Regression on the Sphere](https://arxiv.org/abs/2601.20528) | 该论文首次对球面上采用截断各向同性高斯先验的贝叶斯回归中精确的非对角高斯后验给出了有限样本的极小极大最优收缩率分析，并证明通过边际似然自动选择截断水平、谱衰减和先验尺度等超参数，可在整个Sobolev球类上一致地实现相差至多一个对数因子的极小极大后验收缩率。 |
| [^98] | [Tractable incremental estimation of softmax-gated mixtures of experts via stochastic majorization-minimization](https://arxiv.org/abs/2601.19811) | 本文提出了一种新颖的随机主化-最小化增量算法，通过易处理的代理函数为softmax门控专家混合模型提供显式增量更新，并证明了算法收敛到驻点的条件。 |
| [^99] | [On damage of interpolation to adversarial robustness in regression](https://arxiv.org/abs/2601.16070) | 本文在非参数回归框架下证明，即使在输入维度和噪声方差固定的情况下，插值估计器在对抗输入攻击下也必然是次优的，从而表明插值会损害回归模型的对抗鲁棒性。 |
| [^100] | [Don't be Afraid of Over-Smoothing And Over-Squashing](https://arxiv.org/abs/2601.07419) | 本文通过大量基准实验证明，图神经网络中的过度平滑和过度压缩现象在实际应用中很少限制模型性能，挑战了该领域长期以来对这两大问题的主流研究焦点。 |
| [^101] | [Detecting LLM-Generated Text with Performance Guarantees](https://arxiv.org/abs/2601.06586) | 该论文提出了一个无需水印等辅助信息、区分人类与LLM文本效果更优且具有性能保证的LLM生成文本检测器，并已部署为基于CPU的在线检测平台。 |
| [^102] | [Probabilistic Modelling is Sufficient for Causal Inference](https://arxiv.org/abs/2512.23408) | 本文证明仅依靠概率建模与推断就足以回答任何因果推断问题，无需专用因果框架或符号，并将因果工具重新诠释为标准概率方法的自然产物。 |
| [^103] | [Completed Hyperparameter Transfer across Modules, Width, Depth, Batch and Duration](https://arxiv.org/abs/2512.22382) | 提出 Complete^(d) 参数化，将最优超参数迁移统一扩展到宽度、深度、批次大小与训练时长等缩放维度，并进一步实现逐模块的超参数优化与迁移，为高维超参数搜索提供了实用指南。 |
| [^104] | [LLM Iterative Fine-Tuning as Filtered Expectation Maximization](https://arxiv.org/abs/2512.20169) | 该论文将大语言模型的迭代微调解释为一种滤波期望最大化（EM）算法，通过对比带预算的拒绝采样、STaR和提示后验采样（PPS）三种推理依据采样方案，发现PPS在45个模型-指标设置上表现最佳。 |
| [^105] | [Fast Agnostic Learners in the Plane](https://arxiv.org/abs/2510.18057) | 本文显著改进了平面上三角形及小顶点数凸多边形等几何概念类的不可知学习算法的时间复杂度，例如在保持最优样本复杂度的同时，将三角形学习的运行时间从 $\tilde O({\epsilon^{-10}})$ 降至 $\tilde O({\epsilon^{-6}})$。 |
| [^106] | [A Generic Machine Learning Framework for Radio Frequency Fingerprinting: A Review](https://arxiv.org/abs/2510.09775) | 本综述提出了一种通用的机器学习射频指纹识别框架，该框架不依赖特定辐射源或信号类型，能够自动学习复杂指纹，性能优于传统方法。 |
| [^107] | [Provable Generalization in Overparameterized Neural Nets](https://arxiv.org/abs/2508.17256) | 该论文提出基于注意力矩阵有效秩的新容量度量，证明由此导出的泛化界与大型语言模型的经验缩放定律相吻合，表明注意力的谱性质而非参数数量可能是解释超参数化神经网络泛化能力的关键。 |
| [^108] | [Disentangled Feature Importance](https://arxiv.org/abs/2507.00260) | 提出解纠缠特征重要性（DFI）方法，利用熵最优传输将白化协变量与独立高斯潜在坐标耦合，从而在协变量共享预测信号时将重要性公平地归因到各个协变量，并将经典的解释方差归因规则扩展到非线性回归。 |
| [^109] | [The Computational Advantage of Depth: Learning High-Dimensional Hierarchical Functions with Gradient Descent](https://arxiv.org/abs/2502.13961) | 本文提出一类具有潜在子空间维度层次结构的高斯层次目标函数，从理论上证明梯度下降驱动的特征学习能逐级降低有效维度，使深度网络以远少于浅层网络的样本量学习高维层次函数。 |
| [^110] | [Lightspeed Geometric Dataset Distance via Sliced Optimal Transport](https://arxiv.org/abs/2501.18901) | 提出了一种无需训练、模型与嵌入无关的数据集距离度量 s-OTDD，通过矩变换投影将数据集投影到一维分布并利用一维最优传输闭式解，实现对类别数量变化和不相交标签集鲁棒的近线性时间数据集比较。 |
| [^111] | [Random Feature Representation Boosting](https://arxiv.org/abs/2501.18283) | RFRBoost是一种基于提升理论构建深度残差随机特征神经网络的新方法，通过逐层用随机特征学习网络表示的函数梯度，在保持凸优化优势的同时显著提升性能，优于单层RFNN和端到端训练的MLP ResNet。 |
| [^112] | [Stabilized Inverse Probability Weighting via Isotonic Calibration](https://arxiv.org/abs/2411.06342) | 提出了一种基于等保序回归变体的后验校准算法，利用专门设计的损失函数从交叉拟合的倾向性得分估计中生成校准良好且稳定的逆倾向性权重，从而提升平均处理效应双重稳健估计器的性能。 |
| [^113] | [A Random Matrix Theory Perspective on the Spectrum of Learned Features and Asymptotic Generalization Capabilities](https://arxiv.org/abs/2410.18938) | 该论文利用随机矩阵理论严格证明了两层神经网络在单次激进梯度下降后的权重等价于各向同性尖峰随机特征模型，并推导出特征协方差矩阵的确定性等价描述，从而精确刻画了训练对渐近特征谱的影响及其与泛化能力的关系。 |
| [^114] | [Oja's plasticity rule overcomes challenges of training neural networks under biological constraints](https://arxiv.org/abs/2408.08408) | 将Oja可塑性规则融入误差驱动训练，无需精心设计的工程技巧即可在前馈和循环网络中实现稳定高效的学习，从而克服生物约束下训练神经网络的挑战。 |
| [^115] | [Infinite-dimensional Mahalanobis Distance with Applications to Kernelized Novelty Detection](https://arxiv.org/abs/2407.11873) | 本研究将经典马氏距离通过 Cameron-Martin 范数推广到无穷维巴拿赫空间，提出了无基、数据驱动且适用于非单射协方差算子的方差范数异常检测方法，并将其应用于核化新颖性检测。 |
| [^116] | [Identifying Single-Treatment Estimands from Factorial Experiments](https://arxiv.org/abs/2405.09797) | 本文提出了个体层面同质性和结构线性等两类假设条件，证明在这些条件下仅凭因子实验数据即可识别单处理估计量，弥补了因子实验通常无法推断单一处理效应的空白。 |
| [^117] | [Minimax-optimal estimation for sparse multi-reference alignment with collision-free signals](https://arxiv.org/abs/2312.07839) | 本文针对支持集无碰撞且包含在长度不超过环境维度一半的循环弧内的稀疏信号，证明了 DMRA 模型下信号估计的极小极大最优样本复杂度。 |
| [^118] | [An implicit function learning approach for parametric modal regression](https://arxiv.org/abs/2002.06195) | 提出了一种基于隐函数定理的参数化众数回归算法，能够学习多值函数、产生条件众数，并可良好扩展到高维输入。 |
| [^119] | [Frequency-based Search-control in Dyna](https://arxiv.org/abs/2002.05822) | 该论文基于香农采样定理提出了一种新颖的Dyna搜索控制策略，通过搜索值函数的高频区域来生成模拟经验，从而提升基于模型强化学习的样本效率。 |
| [^120] | [Hyperspectral Image Classification With Context-Aware Dynamic Graph Convolutional Network](https://arxiv.org/abs/1909.11953) | 提出了一种上下文感知的动态图卷积网络方法，通过动态利用像素间的上下文关系，克服了传统空间上下文方法在类别边界等复杂区域分类不准的缺陷，实现更精确的高光谱图像分类。 |
| [^121] | [Reinforcement Learning with Function-Valued Action Spaces for Partial Differential Equation Control](https://arxiv.org/abs/1806.06931) | 本文提出“动作描述符”概念，使强化学习能够处理具有连续高维动作空间的偏微分方程控制问题，并从理论和实验上证明了相比传统方法具有更高的样本效率。 |
| [^122] | [Geometric structure of Deep Learning networks and construction of global ${\mathcal L}^2$ minimizers.](http://arxiv.org/abs/2309.10639) | 本文提供了深度学习网络结构的几何解释，并且构建了全局最小化器族，该族能够全局最小化成本函数。此外，还确定了各种退化局部最小值。 |
| [^123] | [Causal isotonic calibration for heterogeneous treatment effects.](http://arxiv.org/abs/2302.14011) | 提出了因果等保校准方法及其数据有效的变体交叉校准，这两种方法都能快速稳健地校准异质性处理效应的预测器，而且可以应用于任何黑盒学习算法。 |

# 详细

[^1]: 加速高斯-牛顿方法：在不精确、草图化与随机线性化下的统一最优性

    Accelerated Gauss-Newton Methods: Uniform Optimality with Inexact, Sketched and Stochastic Linearizations

    [https://arxiv.org/abs/2612.45365](https://arxiv.org/abs/2612.45365)

    本文提出一种通过每次迭代仅比较两个目标函数值来统一简单步与加速步的高斯-牛顿新方法，使其在驻点附近二次收敛与加速收敛两种情形下同时达到接近理论下界的最优复杂度，并能容忍不精确、草图化和随机的线性化误差。

    

    高斯-牛顿方法通过线性化平滑映射来最小化凸损失与该映射的复合。简单方法在驻点及接近非退化解处是最优的，并在那里二次收敛；而加速方法在线性化模型位于目标函数之下时是最优的。我们证明，每次迭代只需进行一次目标函数值之间的比较即可将这两种方法统一起来：当外推点至少与当前迭代点一样好时采取加速步骤，否则以简单步骤作为保障。由此得到的方法继承了简单方法中所有关于目标差距单调的每一步保证，保持加速收敛速率，能够自适应雅可比矩阵的Lipschitz常数，并且在两种情形下同时达到与理论复杂度下界仅相差常数因子的性能。对于不精确线性化，残差误差以线性方式进入界中，而雅可比误差则通过其平方或……（摘要截断）

    arXiv:2612.45365v1 Announce Type: cross  Abstract: Gauss-Newton methods minimize a composition of a convex loss with a smooth map by linearizing the map. The plain method is optimal for stationary points and near nondegenerate solutions, where it converges quadratically, and the accelerated method is optimal when the linearized model lies below the objective. We show that one comparison of two objective values per iteration unites the two: the accelerated step is taken whenever the extrapolated point is at least as good as the current iterate, and a plain step safeguards the iteration otherwise. The resulting method inherits every one-step guarantee of the plain method that is monotone in the objective gap, keeps the accelerated rate, adapts to the Lipschitz constant of the Jacobian, and is within a constant factor of the lower complexity bounds in both regimes at once. With inexact linearizations, residual errors enter the bounds linearly and Jacobian errors through their square or a 
    
[^2]: CoDiet：哪里出了问题？一项方法学回顾

    CoDiet: What went wrong? A methodological retrospective

    [https://arxiv.org/abs/2612.45322](https://arxiv.org/abs/2612.45322)

    本文对CoDiet个性化营养项目的方法学失败进行了回顾性剖析，指出其小样本图模型建模、将定义性依赖误判为因果、以及研究设计缺陷是导致无法识别饮食干预因果效应的关键原因。

    

    CoDiet项目着手从其初始研究中构建因果模型，并利用这些模型来指导个性化营养。截至2026年12月28日的检索发现，没有任何论文从该观察性试点研究中识别出特定饮食改变对生物学或疾病终点的影响。该项目自身的报告解释了失败的原因。研究人员对来自不到30人的30份五天记录中的16个睡眠、活动和饮食回忆变量拟合了图模型。他们将“睡眠效率→睡眠时长”这条边解读为因果关系，尽管睡眠时长本身就是效率定义的组成部分。负责制定建议的团队推迟了强化学习的应用，转而使用外部队列进行预测。本文重构了这些决策，并追问其中哪些是一个合格的研究设计本应事先排除的。稠密图实验、初等秩论证以及观测等价的响应模型说明了为什么精确优化会……（原文摘要被截断）

    arXiv:2612.45322v1 Announce Type: cross  Abstract: CoDiet undertook to develop causal models from its initial study and use them to guide personalised nutrition. A search through 28 December 2026 found no paper identifying the effect of a specified dietary change on a biological or disease endpoint from the observational pilot. The project's own reports explain the failure. The investigators fitted graphical models to 16 sleep, activity and food-recall variables in 30 five-day records from fewer than 30 people. They interpreted an arrow from sleep efficiency to sleep duration as causal, although duration enters the definition of efficiency. The team developing recommendations deferred reinforcement learning and used an external cohort for prediction. I reconstruct these decisions and ask which ones a competent research design would have ruled out in advance. Dense graph experiments, elementary rank arguments and observationally equivalent response models show why exact optimisation cou
    
[^3]: 双人零和线性马尔可夫博弈的近乎极小极大最优强化学习

    Nearly Minimax Optimal Reinforcement Learning for Two-Player Zero-Sum Linear Markov Games

    [https://arxiv.org/abs/2612.45316](https://arxiv.org/abs/2612.45316)

    本文针对双人零和线性马尔可夫博弈提出了首个近乎极小极大最优的计算高效算法，通过克服均衡备份非单调性的技术挑战将方差加权回归方法推广到博弈设定，弥补了现有算法与理论下界之间√(dH)倍的遗憾值差距。

    

    我们研究具有线性函数逼近的情景式双人零和马尔可夫博弈中的在线强化学习，其中转移核和奖励函数在已知的d维特征映射上是线性的。对于步长为H的K个回合，已知最好的计算高效算法具有Õ(d^{3/2}H^2√K)的遗憾值，这比下界Ω(d√(H^3K))大√(dH)倍。在单智能体线性马尔可夫决策过程中，这一差距已通过方差加权回归得到弥补（He等人，2023；Agarwal等人，2023），该方法要求在每个回合中固定方差权重以上界化未来价值估计残差的条件方差，且通常通过单调价值估计来实现。然而，在马尔可夫博弈中，我们证明标准均衡备份无法保持单调性：收紧置信界限可能会使均衡转移到探索不足的动作……（原文摘要截断）

    arXiv:2612.45316v1 Announce Type: new  Abstract: We study online reinforcement learning in episodic two-player zero-sum Markov games with linear function approximation, where the transition kernel and the reward function are linear in a known $d$-dimensional feature map. For $K$ episodes of horizon $H$, the best known computationally efficient algorithm has $\tilde{O}(d^{3/2}H^2\sqrt{K})$ regret, which is a factor of $\sqrt{dH}$ larger than the lower bound $\Omega(d\sqrt{H^3K})$. In single-agent linear Markov decision processes, this gap has been closed by variance-weighted regression (He et al., 2023; Agarwal et al., 2023), which requires variance weights fixed in each episode to upper-bound the conditional variances of future value-estimation residuals and is commonly realized through monotone value estimates. In Markov games, however, we show that standard equilibrium backups cannot be monotone: tightening the confidence bounds can shift the equilibrium to poorly explored actions an
    
[^4]: 稀疏神经网络回归的极小化最优估计与去偏推断

    Minimax-Optimal Estimation and Debiased Inference for Sparse Neural Network Regression

    [https://arxiv.org/abs/2612.45246](https://arxiv.org/abs/2612.45246)

    本文针对$\ell_1$惩罚训练的稀疏神经网络非参数回归，证明了估计函数达到极小化最优收敛速率，并通过将神经网络参数导数作为基函数的去偏Lasso方法，实现了具有渐近正态性的统计推断。

    

    本研究考虑基于神经网络的非参数回归问题。我们采用稀疏神经网络对回归函数进行建模，即仅有少量的权重和偏置是非零的，而参数总数可能超过样本量。对于使用 $\ell_1$ 惩罚训练的神经网络，我们首先证明了当回归函数可表示为Besov空间中函数的复合时，所估计的回归函数在平方估计误差意义下达到了极小化最优速率（最多相差对数因子）。随后，对于接近某个稀疏参数的惩罚估计量（其对应神经网络可逼近回归函数），我们应用了去偏Lasso方法，其中神经网络关于其参数的导数扮演了级数回归中基函数的角色，并给出了去偏估计量的逐点和一致收敛速率。最后，我们证明了该去偏估计量具有渐近正态性。

    arXiv:2612.45246v1 Announce Type: cross  Abstract: This study considers nonparametric regression with neural networks. We model the regression function by sparse neural networks; that is, a small number of the weights and biases are nonzero, while the number of parameters may exceed the sample size. For neural networks trained with an $\ell_1$ penalty, we first show that the estimated regression function attains the minimax rate for the squared estimation error, up to logarithmic factors, when the regression function is a composition of functions in Besov spaces. Then, for a penalized estimator near a sparse parameter whose neural network approximates the regression function, we apply the debiased Lasso, where the derivatives of the neural network with respect to its parameters play the role of the basis functions in series regression, and show the pointwise and uniform rates of convergence of the debiased estimator. Finally, we show that the debiased estimator is asymptotically normal
    
[^5]: 通过掩码扩散与信念传播从反铁磁Potts模型中采样

    Sampling from the antiferromagnetic Potts model via masked diffusions and belief propagation

    [https://arxiv.org/abs/2612.45123](https://arxiv.org/abs/2612.45123)

    本文提出了一种结合掩码扩散与信念传播的复杂度为 $O(N)$ 的算法，用于在稀疏随机图上采样反铁磁 Potts 模型的低温构型，并证明了当平均度 $\gamma$ 低于 $q(\log q - c_1)$ 时算法以高概率成功，而高于 $q(\log q + c_2)$ 时则失败。

    

    掩码扩散为采样高维离散分布提供了一种通用方案，它使用一个预言机来近似每个坐标在给定已采样坐标条件下的条件分布。我们将该方法应用于在稀疏随机图 $G\sim \mathcal{G}(N,\gamma/N)$ 上采样 $q$ 态反铁磁 Potts 模型低温构型的问题。我们使用有限窗口预言机来近似条件边缘分布，其实现仅需 $O(1)$ 次信念传播迭代，由此得到一个复杂度为 $O(N)$ 的算法。我们证明，对于适当的（与 $q$ 无关的）常数 $c_1,c_2$，当 $\gamma\le q(\log q -c_1)$ 时，该算法以高概率成功；而当 $\gamma\ge q(\log q +c_2)$ 时算法失败。我们的证明利用了姊妹篇论文（arXiv:2612.06473）中的一般性定理，这些定理确立了掩码扩散的成败（对于一类一般的模型……）

    arXiv:2612.45123v1 Announce Type: cross  Abstract: Masked diffusions provide a general scheme for sampling high-dimensional discrete distributions, using an oracle that approximates the conditional distribution of each coordinate given previously sampled coordinates. We apply this approach to the problem of sampling low-temperature configurations of the $q$-state antiferromagnetic Potts model on the sparse random graph $G\sim \mathcal{G}(N,\gamma/N)$. We use a finite-window oracle to approximate the conditional marginals, implemented via $O(1)$ iterations of belief propagation. This results in an algorithm with complexity $O(N)$. We prove that the algorithm succeeds with high probability if $\gamma\le q(\log q -c_1)$, and fails for $\gamma\ge q(\log q +c_2)$, for suitable ($q$-independent) constants $c_1,c_2$.   Our proofs make use of general theorems from our companion paper (arXiv:2612.06473). These theorems establish that failure/success of masked diffusions (for a general class of 
    
[^6]: CryoEmu：通过成对表示混合，从原始冷冻电镜颗粒到全原子生物分子构象系综

    CryoEmu: From Raw Cryo-EM Particles to All-Atom Biomolecular Ensembles via Pair-Representation Mixtures

    [https://arxiv.org/abs/2612.44996](https://arxiv.org/abs/2612.44996)

    CryoEmu通过在预训练生物分子扩散模型的成对表示空间中构建混合模型，直接从原始冷冻电镜颗粒图像生成全原子构象系综，无需先重建密度图即可恢复分子机器的广泛构象状态。

    

    冷冻电子显微镜（cryo-EM）可以在分子机器功能循环的多个阶段捕获其单个拷贝。在常规单颗粒分析中，对专家时间和计算资源的需求往往使原子建模局限于少数颗粒数较多的状态。我们开发了CryoEmu，可直接从颗粒图像对更广泛的构象进行建模，而无需先为每个状态重建密度图。CryoEmu将构象系综表示为预训练生物分子扩散模型（Boltz2或BioEmu2）成对表示空间中的混合模型。我们通过最大后验估计训练系综，对未知颗粒姿态进行边缘化处理，并通过分裂-合并期望最大化方法自适应调整混合组分的数量。对于细菌DNA损伤传感器UvrA，CryoEmu恢复了两种激活构象，其中包括两种基础模型均未采样到的一种构象。对于ABC转运蛋白MsbA，它恢复了内向……（摘要在此处被截断）

    arXiv:2612.44996v1 Announce Type: cross  Abstract: Cryo-electron microscopy (cryo-EM) can capture individual copies of a molecular machine at many stages of its functional cycle. In routine single-particle analysis, the demands on expert time and computing resources often limit atomic modelling to a few well-populated states. We develop CryoEmu to model a broader range of conformations directly from particle images, without first reconstructing a density map for each state. CryoEmu represents an ensemble as a mixture model in the pair representation space of a pretrained biomolecular diffusion model, either Boltz2 or BioEmu2. We train our ensembles by maximum a posteriori estimation, marginalise over unknown particle poses and adapt the number of mixture components by split-merge expectation maximisation. For the bacterial DNA damage sensor UvrA, CryoEmu recovers both activated conformations, including one that neither base model sampled. For the ABC transporter MsbA, it recovers inwar
    
[^7]: 欠阻尼镜像朗之万算法

    Underdamped Mirror Langevin Algorithms

    [https://arxiv.org/abs/2612.44991](https://arxiv.org/abs/2612.44991)

    该论文提出欠阻尼镜像朗之万算法（UMLA），证明了欠阻尼镜像朗之万扩散在Hessian度量凸域上具有指数收敛性，并给出了无需接受-拒绝步骤的高效迭代复杂度采样保证。

    

    我们研究了在具有Hessian度量的凸区域上进行欠阻尼镜像朗之万采样的迭代复杂度。本文所考虑的欠阻尼镜像朗之万扩散（UMLD）是将内点黎曼朗之万动力学（Eberle与Lörler (2026), J. Funct. Anal., 291(9), 111605）专门化到Hessian度量的情形。对于度量变化可控的Legendre镜像函数以及具有正下相对曲率的目标分布，我们证明了欠阻尼镜像朗之万扩散的指数收敛性以及随机化位置链的收缩性。为了在实践中实现UMLD，我们提出并研究了一种新颖的离散化格式——欠阻尼镜像朗之万算法（UMLA）。在等距坐标下，我们的UMLA沿每条随机化轨迹对分段仿射势能进行精确积分，且无需接受-拒绝检验。在固定维度和相对条件数 $\kappa=M/m$ 的情况下，UMLA能够以 $\mathcal{...}$（原文摘要在此处截断）的复杂度达到任意给定的内蕴Wasserstein容差。

    arXiv:2612.44991v1 Announce Type: cross  Abstract: We study the iteration complexity of underdamped mirror Langevin sampling on convex domains with Hessian metrics. The underdamped mirror Langevin diffusion (UMLD) considered here specializes the interior Riemannian Langevin dynamics (Eberle and L\"orler (2026) J. Funct. Anal., 291(9), 111605) to Hessian metrics. For Legendre mirrors with controlled metric variation and targets with positive lower relative curvature, we prove exponential convergence of the underdamped mirror Langevin diffusion and contraction of a randomized position chain. To implement UMLD in practice, we propose and study a novel discretization scheme, underdamped mirror Langevin algorithm (UMLA). In isometric coordinates, our UMLA integrates a piecewise affine potential exactly along each randomized trajectory without an acceptance test. At fixed dimension and relative condition number $\kappa=M/m$, UMLA reaches any fixed intrinsic Wasserstein tolerance in $\mathcal
    
[^8]: 通过能量分数后训练将大语言模型与人类回答分布对齐

    Aligning LLMs with Human Response Distributions via Energy Score Post-Training

    [https://arxiv.org/abs/2612.44975](https://arxiv.org/abs/2612.44975)

    提出ESPOT能量分数后训练方法，通过平衡保真度与多样性来微调LLM，使其匹配人类对开放式问题的回答分布，且无需密度估计或单独训练的奖励模型，并能利用不完整数据记录。

    

    大语言模型（LLM）越来越多地被用作人类群体的合成替代品，应用于市场研究、调查模拟和社会实验中。然而，这些基于LLM的数字孪生在重复相同提示时无法重现人类回答中出现的变异性；相反，它们的回答集中在少数几个答案上。我们提出能量分数后训练（ESPOT）方法，以微调LLM使其匹配人类对开放式问题的回答分布。能量分数在对人类回答的保真度与回答的多样性之间取得平衡，使LLM的回答不会坍缩到狭窄的范围内。此外，能量分数仅使用人类评价和LLM生成的样本，既不需要密度估计，也不需要单独训练的奖励模型。通过对回答的子集（例如评分与评论）分别对齐，ESPOT允许大量不完整记录与稀少的完整回答一起用于微调。

    arXiv:2612.44975v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly used as synthetic stand-ins for human populations in market research, survey simulation, and social experiments. However, these LLM-based digital twins cannot reproduce the variation seen in human responses when the same prompt is repeated; instead their responses are concentrated on a few answers. We propose Energy Score POst-Training (ESPOT) to fine-tune LLMs to match the distribution of human responses to open-ended questions. The energy score balances the fidelity to human responses with diversity of responses so that LLM responses don't collapse into a narrow range. Moreover, the energy score uses only human reviews and LLM-generated samples and requires neither density estimation nor a separately trained reward model. By aligning subsets of responses (e.g. rating vs review) separately, ESPOT allows plentiful incomplete records to be used together with scarce complete responses to fine
    
[^9]: 埃梅里生成对抗网络

    \'Emery generative adversarial networks

    [https://arxiv.org/abs/2612.44938](https://arxiv.org/abs/2612.44938)

    本文提出一个以神经网络为生成器和判别器的生成对抗框架，在 Émery 拓扑下近似半鞅，构造了诱导该拓扑的度量族并给出对所有度量同时最优的线性投影。

    

    我们开发了一个生成对抗框架，用于在 Émery（埃梅里）拓扑下近似半鞅，该框架使用由神经网络定义的参数化生成器和判别器族。为了刻画由此产生的优化问题，我们构造了两族诱导 Émery 拓扑的度量，其中一族仅基于随机积分的终端值。我们证明，定义每个度量的上确界可以在同一个由前馈神经网络表示系数的可数初等可料判别器族上取得。对于任意驱动半鞅，我们利用此类网络在相应的随机积分空间中构造出稠密的生成器序列。在关于驱动半鞅的附加假设下，我们确定了一个到该空间的线性投影，该投影对于所考虑的所有度量同时是最优的，并刻画了不可约的近似……

    arXiv:2612.44938v1 Announce Type: cross  Abstract: We develop a generative adversarial framework for approximating semimartingales in the \'Emery topology using parametrized families of generators and discriminators defined in terms of neural networks. To characterize the resulting optimization problem, we construct two families of metrics inducing the \'Emery topology, one of which is based solely on terminal values of stochastic integrals. We show that the supremum defining each metric may be taken over the same countable family of elementary predictable discriminators with coefficients represented by feedforward neural networks. For any driving semimartingale, we use such networks to construct a dense sequence of generators in the corresponding space of stochastic integrals. Under additional assumptions on the driving semimartingale, we identify a linear projection onto this space that is simultaneously optimal for all the metrics considered and characterize the irreducible approxim
    
[^10]: 用于时间序列预测的回声状态网络：文献综述与文献计量分析

    Echo State Networks for Time Series Forecasting: Literature Review and Bibliometric Analysis

    [https://arxiv.org/abs/2612.44799](https://arxiv.org/abs/2612.44799)

    本文通过对OpenAlex数据库中726篇文献的系统筛选与文献计量分析，综述了回声状态网络在时间序列预测领域的研究现状，发现该领域自2020年以来快速扩张，主要应用集中于合成/基准数据、环境和能源领域。

    

    回声状态网络（ESN）通过一个循环储备池和一个可训练的读出层，为时间序列数据建模提供了一种方法。本综述考察了ESN及相关储备池计算方法在时间序列预测研究中的呈现情况，将模型设计选择的分类体系与OpenAlex数据库的文献检索、标题和摘要筛选、文献计量分析以及主要预测领域的分类相结合。检索范围覆盖2001年1月至2026年9月发表的文献。在7,616条含摘要的英文文献记录中，有726条符合筛选标准。发表活动显著增长：81.1%的纳入记录发表于2020年及以后。合成数据与基准数据构成最大的主要应用领域，占语料库的35.5%，环境应用占12.7%，能源与自然资源占9.1%。关键词与引用模式同样显示出……

    arXiv:2612.44799v1 Announce Type: cross  Abstract: Echo State Networks (ESNs) offer a way to model time series data using a recurrent reservoir and a trainable readout. This review examines how ESNs and related reservoir computing methods are represented in time series forecasting research. It combines a taxonomy of model design choices with a literature search on OpenAlex, title and abstract screening, bibliometric analysis, and classification of primary forecasting domains. The search covers publication dates from January 2001 through September 2026. Of 7,616 English-language records with abstracts, 726 meet the screening criteria. Publication activity has expanded substantially: 81.1% of the included records were published from 2020 onward. Synthetic and benchmark data form the largest primary domain, accounting for 35.5% of the corpus, while environmental applications and energy and natural resources account for 12.7% and 9.1%, respectively. Keyword and citation patterns likewise s
    
[^11]: PSC：一种面向多智能体系统的通信高效且可扩展的去中心化协调框架

    PSC: A Communication-Efficient and Scalable Decentralized Coordination Framework for Multi-Agent Systems

    [https://arxiv.org/abs/2612.44690](https://arxiv.org/abs/2612.44690)

    提出PSC框架，通过智能体仅传递标量优先级信号、协调器反馈标量压力信号的机制，以单轮通信实现多智能体资源协调的去中心化、高效、可扩展与可解释。

    

    我们研究在智能体共享有限资源池的基础设施中多智能体协调的问题。现有的协调方法通常依赖于集中式方法、迭代一致性方法或不透明的学习策略，这带来了可扩展性、通信开销和可解释性方面的挑战。为解决这些问题，我们提出了一种名为“优先级-压力协调”的协调框架。在PSC中，每个智能体只需通信一个标量“优先级信号”，该信号反映其资源需求的紧迫程度，而无需披露其内部状态变量。协调器基于各智能体的优先级信号计算出一个标量“压力信号”，智能体将该信号与自身的优先级信号相结合，用于确定其资源利用决策。这种设计仅需一轮通信即可实现去中心化的策略执行。我们展示了PSC策略如何……（摘要在此处截断）

    arXiv:2612.44690v1 Announce Type: cross  Abstract: We consider the problem of multi-agent coordination in infrastructures where agents share a common pool of finite resources. Existing coordination approaches often rely on centralized methods, iterative consensus methods, or opaque learned policies, raising challenges related to scalability, communication overhead, and interpretability. To address these challenges, we propose a coordination framework, called \emph{Priority--Stress Coordination} (PSC). In PSC, each agent communicates a scalar \emph{priority signal} reflecting the urgency of its resource needs, without requiring it to disclose its internal state variables. Based on the agents' priority signals, a coordinator computes a scalar \emph{stress signal}, which the agents use together with their own priority signals to determine their resource utilization decisions. This design enables decentralized policy execution with only one round of communication. We show how PSC policies 
    
[^12]: 从少数极端样本中学习：基于L-矩的共形预测

    Learning from Few Extremes: Conformal Prediction Using L-Moments

    [https://arxiv.org/abs/2612.44624](https://arxiv.org/abs/2612.44624)

    该论文提出一种基于广义帕累托分布L-矩估计的查表式共形预测上界方法，通过预先计算的标准误倍数对极端分位数进行向上调整，在保持目标覆盖率的同时解决了现有方法过于保守的问题。

    

    对于极端分位数的预测区间通常仅依赖于少数尾部观测值，导致上界不稳定。为解决这一问题，近期关于极端共形预测的研究将广义帕累托分布拟合到校准分数的右尾，然后基于极大似然估计，通过轮廓似然或自助法构建上界。这些上界虽然能够保持目标覆盖率，但往往过于保守，即区间远比实际所需的更宽。为克服这一问题，我们提出了一种基于广义帕累托分布L-矩估计的查表式上界。该上界将估计出的极端分位数向上调整为其标准误的若干倍，该倍数取决于估计的形状参数、尾部观测值的数量以及目标水平。通过大量计算，我们针对多种设定获得了这些倍数并将其存储于表格中，用户只需在表中查找相应的倍数即可。

    arXiv:2612.44624v1 Announce Type: cross  Abstract: Prediction intervals for very extreme quantiles often rely on only a few tail observations, leading to unstable upper bounds. To address this, recent work on extreme conformal prediction fits a generalized Pareto distribution (GPD) to the right tail of the calibration scores. It then builds the upper bound using the profile likelihood or the bootstrap, based on maximum likelihood estimation. These bounds keep the target coverage, but they are often overconservative, that is, much wider than needed. To overcome this problem, we propose a table-lookup bound based on L-moment estimation of the GPD. The bound adjusts the estimated extreme quantile upward by a multiple of its standard error. The multiplier depends on the estimated shape, the number of tail observations and the target level. By extensive computation, we obtain these multipliers for many settings and store them in a table. A user only needs to look up the multiplier in the ta
    
[^13]: 多臂老虎机问题中联合差分隐私的代价

    The Price of Joint Differential Privacy in Bandits

    [https://arxiv.org/abs/2612.44592](https://arxiv.org/abs/2612.44592)

    本文给出了多臂老虎机中联合差分隐私下极小极大遗憾的紧致刻画，证明隐藏臂选择可将隐私代价从可见臂情形的 K/ε 降低至最多 K^{1/2}/ε，且在短时间范围内隐藏臂还能进一步降低遗憾。

    

    在每一轮有一位新参与者加入的多臂老虎机问题中，联合差分隐私保护每位参与者的数据不被其他所有参与者获取，即其他人无法看到该参与者所选的臂。轨迹隐私是更强的保护形式：即使所有臂选择的日志完全可见，它也能保护同样的数据。对于 K≥2 个臂、T≥K 个参与者、0<ε≤1 且 0<δ≤1/(100T) 的情形，我们证明了在 (ε,δ)-JDP 下的极小极大遗憾，在忽略 K、T 和 1/δ 的对数因子后，为 min{T, (KT)^{1/2} + 1/ε + min{K^{1/3}T^{2/3}, K^{1/2}(T/ε)^{1/3}}}。在这些对数因子范围内，隐私机制相比非隐私速率 (KT)^{1/2} 最多增加 K^{1/2}/ε 的代价，而对比可见臂情形下的 K/ε。在纯 JDP（δ=0）下，隐私仍可能带来 K/ε 量级的额外项，但隐藏臂选择在短时间范围内有所帮助：当 T=K² 且 ε=1/K 时，遗憾速率为 K^{5/3}，而可见臂情形下为 K²。对于 T……（原文在此截断），两种保证具有相同的速率。

    arXiv:2612.44592v1 Announce Type: new  Abstract: In a bandit problem with one new person per round, joint differential privacy (JDP) protects each person's data against all the others, who do not see that person's arm. Trace privacy is stronger: it protects the same data even if a log of all arms is visible. For $K\ge2$ arms, $T\ge K$ people, $0<\varepsilon\le1$ and $0<\delta\le1/(100T)$, we show that the minimax regret under $(\varepsilon,\delta)$-JDP is, up to logarithms of $K$, $T$ and $1/\delta$, $\min\{T, (KT)^{1/2}+1/\varepsilon+\min\{K^{1/3}T^{2/3}, K^{1/2}(T/\varepsilon)^{1/3}\}\}.$ Up to these logarithms, privacy adds at most $K^{1/2}/\varepsilon$ to the nonprivate rate $(KT)^{1/2}$, against $K/\varepsilon$ for visible arms. Under pure JDP ($\delta=0$) privacy can still add a term of order $K/\varepsilon$, but hidden arms help at short horizons: for $T=K^2$ and $\varepsilon=1/K$ the rate is $K^{5/3}$, against $K^2$ for visible arms. The two guarantees have the same rate for $T
    
[^14]: 通过等价类上的调制来近似后验分布

    Approximation of posterior distributions via modulation over equivalence classes

    [https://arxiv.org/abs/2612.44544](https://arxiv.org/abs/2612.44544)

    该论文提出一个新框架，通过在精心选取的等价类上对目标后验进行解积分表示，并利用现有近似在这些类上的重新归一化来调制该近似，从而在保留精确条件分布的同时，证明在任何 f-散度下有限样本精度的提升。

    

    近期对经典后验近似的改进方法涵盖了从优先考虑可处理性的针对性推广，到以更高计算成本和复杂度换取精度提升的高度灵活的构造方式。受这些不同方向各自优势与局限性的互补性启发，我们引入了一个新颖的框架，通过在等价类上利用目标后验的解积分表示来在两者之间进行调和，其中等价类的选取旨在诱导出易于处理的类内条件分布。这一表示启发了一种通用且模块化的策略来改进任何现有的近似方法：将该近似在等价类上的重新归一化作为分配给这些类的后验边缘分布的替代，同时保留精确的条件分布。所得的后验调制近似在任何 $f$-散度下都享有有限样本精度提升的保证，以及渐近改进……

    arXiv:2612.44544v1 Announce Type: cross  Abstract: Recent improvements of classical posterior approximations range from targeted generalizations prioritizing tractability to highly flexible constructions achieving accuracy gains at higher computational cost and complexity. Motivated by the complementary strengths and limitations of these alternative directions, we introduce a novel framework that mediates between the two by exploiting a disintegrated representation of the target posterior over equivalence classes, chosen to induce tractable within-class conditionals. This representation motivates a general and modular strategy for improving any existing approximation by employing its renormalization over the equivalence classes as a surrogate of the posterior marginal assigned to such classes, while retaining the exact conditional. The resulting posterior-modulated approximation enjoys guarantees of increased accuracy in finite samples under any $f$-divergence, asymptotic improvements 
    
[^15]: 时间序列基础模型中的有限相对精度：对近乎确定性序列的诊断

    Limited Relative Precision in Time Series Foundation Models: A Diagnosis on Nearly Deterministic Series

    [https://arxiv.org/abs/2612.44540](https://arxiv.org/abs/2612.44540)

    时间序列基础模型因相对精度不足，在近乎确定性的自回归序列上产生超过噪声本身的可避免误差；通过“拟合滤波器—预测残差—逆滤波”这一无需训练的诊断方法，可将此类失败率从50%-95%大幅降至1%-27%。

    

    最容易被预测的序列应当是那些几乎完全由其过去决定的序列。我们证明，我们所测试的神经预测器恰恰在这类序列上失效：在这类模拟的自回归序列上，18个公开基础模型有50%-95%的预测中可避免误差大于噪声本身，我们在自回归过程上训练的transformer也有24%的预测如此，而Burg的经典方法几乎从不失败。这些网络所缺乏的是精度：其误差依赖于输入的功率，且当噪声降低时误差下降得过慢。为了在无需任何训练的情况下探测这一极限，我们对上下文拟合一个短的线性滤波器，让未经修改的网络预测残差，再将滤波器求逆。这一方法将公开模型的失败率降至1%-27%，将我们自己训练的transformer的失败率降至0.1%。在模拟序列上一次测得的网络精度，还能提前告知……

    arXiv:2612.44540v1 Announce Type: new  Abstract: The easiest series to forecast should be those that are almost completely determined by their past. We show that the neural forecasters we tested fail on exactly these series: on simulated autoregressive series of this kind, the avoidable error is larger than the noise itself in 50-95% of the forecasts of 18 public foundation models and in 24% of the forecasts of transformers that we trained on autoregressive processes, while Burg's classical method almost never fails. What these networks lack is precision: their error depends on the power of the input and falls far too slowly when the noise falls. To probe this limit without any training, we fit a short linear filter to the context, let the unchanged network forecast the residual, and invert the filter. This reduces the failures to 1-27% for the public models and to 0.1% for our transformers. The precision of a network, measured once on simulated series, also tells in advance for which 
    
[^16]: 矩阵变量的凸高斯极小极大定理

    A Convex Gaussian Min-Max Theorem for Matrix Variables

    [https://arxiv.org/abs/2612.44434](https://arxiv.org/abs/2612.44434)

    本文受CGMT与近似消息传递（AMP）联系的启发，将凸高斯极小极大定理框架从向量扩展到矩阵值优化变量，通过用格拉姆矩阵平方根替代向量范数并进行额外的极小极大优化，证明了原始优化与辅助优化的归一化最优值在 $L^1$ 意义下收敛。

    

    凸高斯极小极大定理（CGMT）已被广泛用于分析凸估计量的渐近性能。它将涉及高斯矩阵的原始优化（PO）与涉及两个高斯向量的更简单的辅助优化（AO）联系起来。本文受CGMT与近似消息传递（AMP）之间联系的启发，将该框架扩展到矩阵值优化变量。在所提出的AO中，向量范数被格拉姆矩阵的平方根所取代，并在其上进行额外的极小极大优化。对于固定的列数，并在适当的凸性和有界性假设下，我们证明了PO和AO的归一化最优值在任何耦合下都以 $L^1$ 方式相互收敛。扰动论证进一步使我们能够从AO解中恢复PO解的函数的期望值。有趣的是，对于两列或更多列的情况，（摘要在此处被截断）

    arXiv:2612.44434v1 Announce Type: cross  Abstract: The Convex Gaussian Min--max Theorem (CGMT) has been widely used to analyze the asymptotic performance of convex estimators. It relates a Primary Optimization (PO) involving a Gaussian matrix to a simpler Auxiliary Optimization (AO) involving two Gaussian vectors. In this paper, motivated by the connection between the CGMT and Approximate Message Passing (AMP), we extend this framework to matrix-valued optimization variables. In the proposed AO, the vector norms are replaced by the square roots of Gram matrices, over which an additional min--max optimization is performed. For a fixed number of columns and under suitable convexity and boundedness assumptions, we show that the normalized optimal values of the PO and AO converge to each other in $L^1$ under any coupling. A perturbation argument further allows us to recover the expected value of functions of the PO solutions from the AO solutions. Interestingly, for two or more columns, a 
    
[^17]: 决策熵模量：离线老虎机学习的精确复杂度刻画

    Decision-Entropy Modulus: Sharp Complexity Characterizations for Offline Bandits

    [https://arxiv.org/abs/2612.44285](https://arxiv.org/abs/2612.44285)

    该论文提出决策熵模量这一新的几何复杂度度量，通过将近优动作集的覆盖型决策熵与局部 $L_2$ 球半径校准，能以双对数精度刻画紧凸函数类下离线老虎机学习的样本复杂度，突破了单半径离线 DEC 固有的 $\Theta(\log K)$ 差距。

    

    我们研究了在固定行为策略 $\mu \in \Delta(A)$ 下、针对 $K$ 个动作上一般奖励函数类 $F \subset [-1, 1]^{A}$ 的离线老虎机学习的极小极大统计复杂度。在受约束的 PAC 决策-估计系数中固定探索分布为 $\mu$，我们得到单半径离线 DEC；我们证明在每一个紧凸函数类上，它可以刻画 $n$ 样本极小极大风险 $R_n(F, \mu)$，误差至多相差一个 $\log(eK)$ 因子，并且证明这一 $\Theta(\log K)$ 的差距在最坏情况下是紧的。为了通过一个更具几何性的复杂度度量来突破这一障碍，我们引入了决策熵模量 $\text{dem}_n(F, \mu)$，它将每个局部 $L_2(\mu)$ 球的半径与其近优动作集的覆盖型决策熵直接进行校准对比。我们证明 $\text{dem}_n$ 能够以双对数 $\log\log(eK)$ 因子刻画每一个紧凸离线老虎机问题的样本复杂度。

    arXiv:2612.44285v1 Announce Type: new  Abstract: We study the minimax statistical complexity of offline bandit learning with a general reward function class $F \subset [-1, 1]^{A}$ over $K$ actions under a fixed behavior policy $\mu \in \Delta(A)$. Fixing the exploration distribution to $\mu$ in the constrained PAC Decision-Estimation Coefficient (DEC) yields a single-radius offline DEC; we show that on every compact convex class it characterizes the $n$-sample minimax risk $R_n(F, \mu)$ up to a $\log(eK)$ factor, and prove that this $\Theta(\log K)$ separation is worst-case tight. To break this barrier with a more geometric complexity measure, we introduce the decision-entropy modulus $\text{dem}_n(F, \mu)$, which calibrates each local $L_2(\mu)$-ball radius directly against the covering-style decision entropy of its near-optimal action sets. We prove that $\text{dem}_n$ characterizes the sample complexity of every compact convex offline bandit up to doubly logarithmic $\log\log(eK)$ 
    
[^18]: 神经网络在哪些函数上会出错？——小型网络在布尔函数上的一次普查

    Which functions do neural networks get wrong? A census of small networks on Boolean functions

    [https://arxiv.org/abs/2612.44259](https://arxiv.org/abs/2612.44259)

    本文对四、五输入的全部43亿个布尔函数进行了小型神经网络的大规模普查，绘制出网络失败的分布地图，并证明其泛化行为大部分无需训练即可预测——网络倾向于选择需要更少权重来拟合的补全真值表，且tanh与ReLU网络在不同函数上可呈现截然相反的表现。

    

    神经网络可以完美拟合所有给出的样本，却仍然在几乎所有未见过的样本上出错，而且很难判断问题出在数据、代码还是问题本身。对所有问题取平均，任何学习方法都只有一半的时候是正确的，因此每种方法必然在某些问题上失败；而具体在哪些问题上失败，目前主要只对奇偶性等单一函数有所了解。我们对四输入和五输入的全部43亿个布尔函数（每个对称类型取一个）绘制了小型网络的失败分布图，并证明其大部分答案无需训练即可预测。让一个单隐层网络在缺少一行的函数真值表上进行训练，然后预测那一行：当被问及四个比特是否有序（递增或递减）时，16个单元的tanh网络只能答对1%的隐藏行，而ReLU网络能答对74%；另一个函数则呈现完全相反的结果。当隐藏一半的行时，这种对比在很大程度上消失了。网络倾向于选择需要更少权重来拟合的补全真值表。对于随机的五输入函数（原文在此处截断）

    arXiv:2612.44259v1 Announce Type: new  Abstract: A neural network can fit every example shown and still be wrong on nearly every unseen one, and it is hard to tell whether data, code or the problem itself is to blame. Averaged over all problems, every learning method is right half the time, so each must fail on some; which ones is known mainly for single functions such as parity. We map where small networks fail over all 4.3 billion Boolean functions of four and five inputs, one per symmetry type, and show that most of their answers can be predicted without training. A one-hidden-layer network sees a function's table without one row and predicts that row. Asked whether four bits are in order, rising or falling, tanh networks with 16 units get 1% of hidden rows right and ReLU networks 74%; another function shows the reverse. With half the rows hidden this contrast largely fades. The network tends to choose the completed table that takes less weight to fit. On random five-input functions
    
[^19]: 恰当样本压缩需要指数级大小

    Proper Sample Compression Requires Exponential Size

    [https://arxiv.org/abs/2612.44200](https://arxiv.org/abs/2612.44200)

    本文证明恰当样本压缩在最坏情况下需要指数级大小 $2^{\Theta(d)}$，从而否定了线性样本压缩猜想的恰当变体，并排除任何多项式界的可能性。

    

    如果一个样本压缩方案所重构的假设总是属于概念类，则称该方案为恰当的（proper）。我们证明，对于每个足够大的 $d$，存在一个定义在可数域上、VC 维为 $d$ 的可数二元概念类，使得任何恰当压缩方案都必须保留 $2^{\Omega(d)}$ 个样本，即使允许使用任意大但固定的辅助信息也是如此。这一下界在如下样本上即已成立：概念类中恰好只有一个概念与全零标记一致。结合 Chernikov（2026）最近给出的上界，我们由此得到恰当样本压缩定理：作为 $d$ 的函数，足以对每个 VC 维为 $d$ 的概念类进行恰当压缩的最小总大小为 $2^{\Theta(d)}$。特别地，我们的结果否定了线性样本压缩猜想的恰当变体，并作为对 Chernikov 所提问题的回答，排除了任何多项式界。

    arXiv:2612.44200v1 Announce Type: cross  Abstract: A sample compression scheme is proper if the reconstructed hypothesis always belongs to the concept class. We prove that for every sufficiently large $d$, there is a countable binary concept class of VC dimension $d$ on a countable domain for which every proper scheme must retain $2^{\Omega(d)}$ examples, even with an arbitrarily large but fixed amount of side information. The lower bound already holds for samples on which exactly one concept in the class agrees with the all-zero labeling. Together with the recent upper bound of Chernikov (2026), this gives the proper sample compression theorem: as a function of $d$, the smallest total size that suffices for proper compression of every class of VC dimension $d$ is $2^{\Theta(d)}$. In particular, our result refutes the proper variant of the linear sample compression conjecture and, in answer to a question of Chernikov, rules out any polynomial bound.
    
[^20]: 持续学习中被忽视的切向困境：投影与正则化方法中的稳定性-可塑性困境

    Overlooked Tangential Dilemma in Continual Learning: Stability--Plasticity Dilemma in Projection and Regularization Methods

    [https://arxiv.org/abs/2612.43795](https://arxiv.org/abs/2612.43795)

    本文首次将持续学习的稳定性-可塑性困境分解为切向与法向分量，通过新定理定量证明现有基于投影和正则化的方法均无法解决一直被文献忽视的切向困境，并据此识别了性能损失的根本原因。

    

    持续学习旨在平衡稳定性（保留通过先前任务学到的知识）与可塑性（在新任务上表现良好）之间的困境。然而，尽管现有持续学习方法主要依赖投影或正则化技术，其固有局限性尚未得到定量刻画。基于我们首次将稳定性-可塑性困境分解为切向分量与法向分量的新颖视角，本文证明基于投影和基于正则化的方法均无法解决该困境的切向分量，而这一分量一直被现有文献所忽视。具体而言，我们的新定理通过两种方式量化了性能损失的原因：以两个任务之间的正交性来衡量法向困境，以定义在投影和正则化所依赖的锚点上的旧任务损失的Lipschitz常数来衡量切向困境。

    arXiv:2612.43795v1 Announce Type: new  Abstract: Continual learning aims to balance the dilemma between stability, retaining the knowledge learnt through previous tasks, and plasticity, performing well on new tasks. However, while existing continual learning methods primarily rely on projection or regularization, their inherent limitations have not been quantitatively characterized. Based on our novel decomposition of the stability-plasticity dilemma into tangential and normal components, this paper shows that projection-based and regularization-based methods cannot address the tangential component of the dilemma, which has been overlooked by existing literature. Specifically, our novel theorems identify the cause of performance loss, by quantifying the normal dilemma in terms of the orthogonality of two tasks and the tangential dilemma in terms of the Lipschitz constant of the old task loss defined on the anchor on which projection and regularization are defined. Furthermore, we chara
    
[^21]: 缓解基于自编码器的异常解释中由参数引起的不确定性

    Mitigating parameter-induced uncertainty in autoencoder-based anomaly explanation

    [https://arxiv.org/abs/2612.43683](https://arxiv.org/abs/2612.43683)

    该论文揭示了自编码器参数自由度会导致异常解释中的不确定性（异常特征扰动会传播到正常特征），并提出高斯噪声增强策略来缓解这一问题。

    

    随着自编码器在异常检测中的广泛应用，为检测到的异常提供可靠的解释对于增强异常检测结果的可信度和实际应用价值变得日益重要。大多数现有的解释方法依赖于自编码器学习到的参数来量化各个特征对异常的贡献。然而，在训练数据存在固有噪声的情况下，不同的参数配置可以实现相当的重构性能，从而给异常解释引入不确定性。在本研究中，我们研究了参数自由度对基于自编码器的异常解释的影响，并提出了一种高斯噪声增强策略来减轻其影响。我们首先从理论上证明，学习到的重构函数中的自由度会导致异常特征的扰动传播到正常特征，从而造成……（摘要原文在此处截断）

    arXiv:2612.43683v1 Announce Type: cross  Abstract: With the widespread application of autoencoders in anomaly detection, providing reliable explanations for detected anomalies has become increasingly important for enhancing the credibility and practical utility of anomaly detection results. Most existing explanation methods rely on the learned parameters of autoencoders to quantify the contribution of individual features to an anomaly. However, in the presence of inherent noise in training data, different parameter configurations can achieve comparable reconstruction performance, introducing uncertainty into anomaly explanations. In this study, we investigate the influence of parameter freedom on autoencoder-based anomaly explanation and propose a Gaussian noise augmentation strategy to mitigate its effects. We first theoretically demonstrate that the freedom in the learned reconstruction function can cause perturbations in anomalous features to propagate to normal features, leading to
    
[^22]: 多目标大语言模型评估中基于提示词的帕累托排序的统计推断

    Statistical Inference for Prompt-Dependent Pareto Ranking in Multi-Objective LLM Evaluation

    [https://arxiv.org/abs/2612.43646](https://arxiv.org/abs/2612.43646)

    该论文提出了一种基于提示词的多元Bradley-Terry统计模型，通过Ising型交互项刻画提示词异质性与跨目标依赖性，为多目标LLM评估中从含噪声的成对比较中进行帕累托排序的统计推断建立了框架。

    

    大语言模型（LLM）越来越多地在相互竞争的多个目标上进行评估，例如有用性、准确性和简洁性。这些目标之间的权衡会因提示词的不同而发生显著变化，而采样不确定性可能从根本上改变哪些模型看起来是帕累托最优的。我们从含噪声的向量值成对比较出发，为多目标LLM评估中基于提示词的帕累托排序建立了一个统计推断框架。我们引入了一种基于提示词的多元Bradley-Terry模型，通过Ising型交互项来刻画提示词的异质性和跨目标之间的依赖性。我们证明这些交互作用可以逆转由模型潜在能力所隐含的排序，从而促使我们提出一种基于提示词特定的平均获胜概率的排序目标。对该目标的统计推断具有挑战性，因为得分是底层参数的非线性函数，且帕累托成员资格依赖于……

    arXiv:2612.43646v1 Announce Type: cross  Abstract: Large language models (LLMs) are increasingly evaluated across competing objectives, such as helpfulness, accuracy, and conciseness. The trade-offs among these objectives can vary substantially across prompts, and sampling uncertainty can fundamentally alter which models appear Pareto-optimal. We develop a statistical framework for prompt-dependent Pareto ranking in multi-objective LLM evaluation from noisy, vector-valued pairwise comparisons. We introduce a prompt-dependent multivariate Bradley-Terry model that captures prompt heterogeneity and cross-objective dependence through Ising-type interactions. We show that these interactions can reverse the ordering of models implied by their latent abilities, motivating a ranking target based on prompt-specific average-win probabilities. Statistical inference for this target is challenging because the scores are nonlinear functions of the underlying parameters, and Pareto membership depends
    
[^23]: 面向智能体数据分析后选择性推断的耦合重放方法

    Coupled Replay for Selective Inference After Agentic Data Analysis

    [https://arxiv.org/abs/2612.43409](https://arxiv.org/abs/2612.43409)

    提出Coupled Replay方法，利用日志中精确的授权概率设定统一阈值来重放数据智能体的访问权限，将重放运行转化为精确的选择性统计检验，在固定重放预算下比调优基线的检验功效提升约1.79–1.94个百分点。

    

    独立的权限检查可能会使数据智能体所选定的比较难以重现，但在给定该选择的前提下，并不会改变估计效应的零分布。我们探究当重放在不同步骤中请求同一张表时，原始授权能否提高检验的功效。Coupled Replay（耦合重放）利用日志中精确的授权概率抽取一个与首次授权相一致的单阈值，并在每次重放自身的累积访问概率达到该阈值时才授予其访问权限。借助精确的条件采样和已知的重要性权重，我们证明：在选择了相同比较的各次运行中，观测效应的随机化秩在任意固定预算下都能产生一个精确的选择性检验。在留出的QRData与DAEval协变量及高斯结果的设置下，每份报告65次重放时，Coupled Replay相较于调整授权几率的调优对照组，估计的合并检验功效提升了1.79–1.94个百分点。对于所有三个模型，估计…

    arXiv:2612.43409v1 Announce Type: cross  Abstract: An independent permission check can make a data agent's chosen comparison costly to reproduce without changing the null distribution of the estimated effect given that choice. We ask whether the original grant can improve test power when replays request the same table at different steps. Coupled Replay uses the exact grant probabilities in the log to draw one threshold consistent with the first grant and gives each replay access when its own cumulative access probability reaches that threshold. With exact conditional sampling and known importance weights, we prove that the randomized rank of the observed effect among runs selecting the same comparison yields an exact selective test at any fixed budget. At 65 replays per report on held-out QRData and DAEval covariates with Gaussian outcomes, Coupled Replay gained 1.79-1.94 percentage points in estimated pooled power over tuned controls that adjust grant odds. For all three models, estim
    
[^24]: 基于张量程序的Transformer无限宽度极限研究

    Infinite-Width Limit of Transformers via Tensor Programs

    [https://arxiv.org/abs/2612.43392](https://arxiv.org/abs/2612.43392)

    本文提出一种采用1/√n缩放标量点积的张量程序语言，使多层Transformer在无限宽度极限下注意力分数保持随机性，并刻画了注意力分数、向量坐标与经验矩的联合极限分布。

    

    无限宽度极限为随机初始化下的神经网络计算提供了易于处理的描述。张量程序（Tensor Programs，Yang, 2019）为此类分析提供了一个通用框架，但其原始的注意力公式采用维度为n且按1/n缩放的标量点积，这与标准的1/√n缩放方式（Vaswani等，2017）有所不同。本文中，我们引入了一种使用1/√n缩放标量点积的张量程序语言，以便在多层Transformer计算过程中保持注意力分数的随机性。我们刻画了注意力分数、向量坐标以及经验矩的联合极限分布。与Tensor Programs系列工作不同，经验矩可以在分布上收敛到非确定性的随机变量，这是因为注意力分数保持随机，并在各输出坐标之间共享。我们推导出了极限分布，并为残……（摘要原文在此处截断）

    arXiv:2612.43392v1 Announce Type: new  Abstract: Infinite-width limits provide tractable descriptions of neural network computations at random initialization. Tensor Programs (Yang, 2019) provide a common framework for such analyses, but their original attention formulation uses $1/n$-scaled scalar dot-products with dimensionality $n$, which differs from the standard $1/\sqrt{n}$ scaling (Vaswani et al., 2017). In this paper, we introduce a tensor program language with $1/\sqrt{n}$-scaled scalar dot-products to preserve the randomness of attention scores throughout multi-layer Transformer computations. We characterize the joint limiting distributions of attention scores, vector coordinates and empirical moments. In contrast to the Tensor Program series, empirical moments can converge in distribution to nondeterministic random variables, because attention scores remain random and are shared across output coordinates. We derive limiting distributions and provide sampling recipes for resi
    
[^25]: 适应需要学习什么？环境变化下的决策导向辨识

    What Must Be Learned to Adapt? Decision-Directed Identification Under Environment Shift

    [https://arxiv.org/abs/2612.43326](https://arxiv.org/abs/2612.43326)

    论文提出决策导向辨识（DDA）框架，通过刻画每个候选控制器决策失效的环境集合来量化“需要学习多少”，使机器人在环境变化时以最少的在线探测步骤选出可接受控制器，探测次数比随机选择减少41%至63%，且所选控制器性能接近库中最优。

    

    机器人或许能够在尚未了解环境如何变化之前就选择一个控制器。我们将这种“只需学习到足以做出该选择”的问题称为决策导向辨识。针对每个候选决策，我们刻画了其损失会超过指定容忍度的环境集合。这些备选方案为诊断探测的期望次数提供了有限置信度下界，即使每一对环境都共享某个可接受的决策、而全部环境却没有任何共同可接受决策时，该下界依然成立。决策导向适应（DDA）在某个决策于所有合理环境中均可接受时停止。在两个受控问题中，成对变体比随机选择分别少使用41%和63%的探测。在八个模拟的PickCube环境变化任务中，贪心DDA在七种选择器中使用的在线步骤最少（平均20.60步）；在512次试验中的82.6%里，它所选控制器的性能与库中最优控制器的差距在五个百分点以内。（摘要在此处被截断）

    arXiv:2612.43326v1 Announce Type: cross  Abstract: A robot may be able to choose a controller before it knows how its environment has changed. We call the problem of learning just enough to make that choice decision-directed identification. For each proposed decision, we characterize the environments in which its loss would exceed a specified tolerance. These alternatives yield a finite-confidence lower bound on the expected number of diagnostic probes, even when every pair of environments shares an acceptable decision and the full set shares none. Decision-Directed Adaptation (DDA) stops when one decision is acceptable in every plausible environment. In two controlled problems, a pairwise variant uses 41% and 63% fewer probes than random selection. Across eight simulated PickCube shifts, greedy DDA uses the fewest online steps among seven selectors (20.60 on average). In 82.6% of 512 trials, it selects a controller within five percentage points of the best in the library. A tuned fixe
    
[^26]: 共形再校准何时能改进适当评分规则？精确的MCB-DSC分解、盈亏平衡阈值、评分引导的共形化与跨模态适用区间

    When Does Conformal Recalibration Improve Proper Scores? Exact MCB-DSC Decomposition, Break-Even Thresholds, Score-Guided Conformalization, and Cross-Modality Regimes

    [https://arxiv.org/abs/2612.43267](https://arxiv.org/abs/2612.43267)

    本文建立了连接共形预测与适当评分规则的统一理论，提出精确的MCB-DSC准则——当且仅当误校准的改进量超过判别能力的损失时共形再校准才能改进期望评分，并据此给出盈亏平衡阈值、评分引导的共形化方法以及跨模态任务下的适用条件。

    

    事后共形再校准何时能改进适当评分规则，何时又会因有限样本估计误差或判别能力损失而使其退化？我们建立了一个统一理论，将共形预测与适当评分规则在密度、区间、分布和类别概率等多种预测任务之间架起桥梁。首先，我们形式化了精确的误校准-判别（MCB-DSC）准则：共形再校准严格改进期望适当评分 $S$ 当且仅当 $\Delta\mathrm{MCB} > \Delta\mathrm{DSC}$。对于固定的位置-尺度预测器 $(\hat\mu, \hat\sigma)$，局部归一化评分将同方差单一形状的信息下界 $I(R; X)$ 替换为 $I(Z; X)$，并消除了参数误设项 $\mathrm{KL}(\bar p_Z \,\|\, h_{\mathrm{param}})$。其次，全局PIT再校准能带来非负的对数评分增益 $\mathrm{KL}(P_U \,\|\, \mathrm{Unif}[0,1])$，却可能严格恶化原始尺度上的CRPS以及所有非中位数分位数损失（原文摘要至此处截断）。

    arXiv:2612.43267v1 Announce Type: cross  Abstract: When does post-hoc conformal recalibration improve proper scoring rules, and when does finite-sample estimation error or discrimination loss degrade them? We establish a unified theory bridging conformal prediction and proper scoring rules across densities, intervals, distributions, and class probabilities. First, we formalize the exact miscalibration-discrimination (MCB-DSC) criterion: conformal recalibration strictly improves expected proper score $S$ if and only if $\Delta\mathrm{MCB} > \Delta\mathrm{DSC}$. For fixed location-scale predictors $(\hat\mu, \hat\sigma)$, locally normalized scores replace the homoscedastic single-shape floor $I(R; X)$ by $I(Z; X)$ and remove parametric misspecification $\mathrm{KL}(\bar p_Z \,\|\, h_{\mathrm{param}})$. Second, global PIT recalibration yields nonnegative log-score gain $\mathrm{KL}(P_U \,\|\, \mathrm{Unif}[0,1])$ yet can strictly worsen raw-scale CRPS and every non-median quantile loss ($
    
[^27]: EXCEED：仅凭正常图像实现异常定位的无分布错误发现率控制

    EXCEED: Distribution-Free False Discovery Control for Anomaly Localization from Nominal Images Only

    [https://arxiv.org/abs/2612.43145](https://arxiv.org/abs/2612.43145)

    提出 EXCEED 方法，仅使用正常校准图像即可实现异常定位的无分布错误发现率（FDR）控制，通过复合 e 值克服了传统保形 p 值方法的分辨率限制和 FDR 失控问题。

    

    异常分割系统通过将异常分数超过阈值的图像区域标记出来进行检测。在单类检测中，阈值必须在没有缺陷样本的情况下进行校准，这导致被标记位置的错误发现率（FDR）无法得到控制。我们研究了在任意空间依赖性和随位置变化的正常分数分布下，仅使用 n 张正常校准图像进行异常定位的无分布 FDR 控制问题。我们证明了两种自然的保形方法都会失效：逐位置的 p 值会造成分辨率障碍，使得 Benjamini-Hochberg 方法在 m 个单元中最少必须标记 m/(alpha*(n+1)) 个单元；而跨位置合并 p 值的方法随着 n 增长，在正常图像上的 FDR 可能趋近于一。我们提出了 EXCEED，这是一种通过将图像级的保形 e 值拆分到各个单元上，利用校准图像、像素或连通区域的超出计数构建复合 e 值的定位方法。

    arXiv:2612.43145v1 Announce Type: cross  Abstract: Anomaly segmentation systems flag image regions whose anomaly score exceeds a threshold. In one-class inspection, thresholds must be calibrated without defective examples, leaving the false discovery rate (FDR) of flagged locations uncontrolled. We study distribution-free FDR control for anomaly localisation using only n nominal calibration images under arbitrary spatial dependence and location-varying nominal score distributions. We show that the two natural conformal approaches fail: location-wise p-values impose a resolution barrier where Benjamini-Hochberg cannot flag fewer than m/(alpha*(n+1)) of m units, whereas pooling p-values across locations can yield FDR approaching one on nominal images as n grows. We introduce EXCEED, a localisation procedure using compound e-values derived from exceedance counts of calibration images, pixels, or connected regions by splitting an image-level conformal e-value across units. Under image exch
    
[^28]: 一次额外的拟合即可消除交叉验证模型比较中的方差高估

    One More Fit Can Eliminate Variance Overestimation in Cross-Validated Model Comparison

    [https://arxiv.org/abs/2612.43100](https://arxiv.org/abs/2612.43100)

    本文提出OneFit方法，通过为每个模型增加一次预指定的重叠拟合并对部分观测值重复评分，使差分与单元内中心化相互抵消折间整体偏移，从而消除交叉验证模型比较中方差的系统性高估，同时保持估计的期望精确性与全局期望方差控制。

    

    标准的交叉验证表格对每个观测值只评分一次，这使得配对损失差异中良性的折内整体偏移与跨折误差耦合几乎无法区分。在保持原始风险差异估计和实际折平均目标不变的前提下，对于在对称算法之间具有全局期望方差控制的任何非负的仅基于表格的估计器，在每折包含200个观测值的10折加性偏移场景下，其最坏情况下的期望方差比至少约为4.52。为每个模型增加一个预先指定的重叠拟合，并对选定的观测值评分两次，使得差分和单元内中心化能够抵消折内整体偏移，从而在加性偏移下保持期望精确的同时，保留全局期望方差控制。在包含两个新增变量且未知信号分布于单位球内的五折高斯嵌套最小二乘实验中，OneFit实现了经认证的一致渐近覆盖率以及自适应的预期区间长度。

    arXiv:2612.43100v1 Announce Type: new  Abstract: A standard cross-validation table scores each observation once, making a benign fold-wide shift in paired loss differences nearly indistinguishable from cross-fold error coupling. Keeping the original risk-difference estimate and realized fold-average target unchanged, any nonnegative table-only estimator with global expected variance control across symmetric algorithms incurs a worst-case expected variance ratio of at least about 4.52 on 10-fold additive shifts with 200 observations per fold. Adding one prespecified overlapping fit per model (OneFit) scores selected observations twice so differencing and within-cell centering cancel fold-wide shifts, preserving global expected variance control while remaining exact in expectation on additive shifts. In five-fold Gaussian nested least squares with two added variables and unknown signal across the unit ball, OneFit achieves certified uniform asymptotic coverage and adaptive expected lengt
    
[^29]: CORNER：智能体工作流中语言模型的样本高效分配

    CORNER: Sample-Efficient Assignment of Language Models in Agentic Workflows

    [https://arxiv.org/abs/2612.43049](https://arxiv.org/abs/2612.43049)

    CORNER通过让分配方案之间相互借鉴经验，将有向无环图（DAG）结构智能体工作流中的语言模型分配搜索空间从(L+1)^K种方案压缩到每个任务仅需评估O(KL log(KL))种，从而在成本预算内高效找到最优的模型分配。

    

    智能体工作流将一个问题分解为多个阶段，每个阶段可以由不同的语言模型来执行。在每个阶段都使用最强大的模型可能成本过高，而且未必有必要，因为某些阶段使用成本更低的模型可能就足够了。这促使人们寻求一种预算感知的、将模型分配到各阶段的方案。对于K个阶段和L+1个模型，需要考虑(L+1)^K种模型分配方案，且每种方案都必须在大量任务上运行才能评估其质量。我们探讨如何在成本预算内找到最佳方案。一种朴素的做法是枚举所有选择，但这通常代价过高。我们转而提出一种名为CORNER的方法，它将对(L+1)^K种模型分配方案的搜索转化为每个任务仅需运行其中O(KL log(KL))种方案。我们关注可以构建为有向无环图（DAG）的工作流。我们的关键洞察是：一种分配方案的质量可以从其他分配方案的经验中学习得到，因此质量……（摘要截断）

    arXiv:2612.43049v1 Announce Type: new  Abstract: Agentic workflows decompose a problem into stages, each of which can be run by a different language model. Using the most capable model at every stage can be too costly and may not be warranted as a lower-cost model may be sufficient for some stages. This motivates the search for a budget-aware assignment of models to stages. With $K$ stages and $L+1$ models there are $(L+1)^K$ model assignments to consider, and each must be run on many tasks to assess its quality. We ask how to find the best one within a cost budget. A naive approach would enumerate all choices, but this is often too costly. We instead propose an approach, CORNER, that translates the search over $(L+1)^K$ model assignments to running only $O(KL\log(KL))$ of them per task. We focus on workflows that can be structured as a directed acyclic graph (DAG). Our key insight is that the quality of an assignment can be learned from the experience of other assignments, so the qual
    
[^30]: 何时学会预测意味着学会解释？全局特征重要性的精确保证

    When Does Learning to Predict Imply Learning to Explain? Sharp Guarantees for Global Feature Importance

    [https://arxiv.org/abs/2612.43029](https://arxiv.org/abs/2612.43029)

    该论文首次以匹配的极小极大界统一刻画了“学习预测”与“学习解释（估计全局特征重要性）”的难度差异，证明在特征足够多时最优误差为 $r\ln(1/r)$ 量级、特征较少时可降至 $r$ 量级，并通过用分类器在保留样本上的错误校正贡献估计达到了该最优速率。

    

    估计特征重要性是否比学习预测更难？我们在相同的 $n$ 个由未知二元规则标注的样本上比较这两个任务。在两个任务中，我们都已知输入分布和可能的规则类别。一个特征的贡献是指当我们观测到该特征时，最优平方预测误差的减少量。我们既考虑固定的观测顺序，也考虑所有顺序上的平均（即 Shapley 值）。我们推导出了以样本量 $n$、特征数量以及规则类别的大小或 VC 维表示的相互匹配的极小极大界。设 $r$ 为对单个新样本进行分类的极小极大错误概率。当特征数量足够多时，即使是最好的特征贡献估计器，其最坏情况下的期望总绝对误差也为 $r\ln(1/r)$ 量级；而当特征数量较少时，估计特征重要性的最优误差可以降至 $r$ 量级。我们通过利用分类器在保留样本上的错误来校正所估计的特征贡献，从而达到了这一最优速率。

    arXiv:2612.43029v1 Announce Type: new  Abstract: Is estimating feature importance harder than learning to predict? We compare the two tasks on the same $n$ examples labeled by an unknown binary rule. In both tasks we know the input distribution and the class of possible rules. A feature's contribution is the reduction in optimal squared prediction error when we observe it. We consider both a fixed order of observation and the average over all orders (Shapley values). We derive matching minimax bounds in terms of $n$, the number of features and the size or VC dimension of the class. Let $r$ be the minimax probability of misclassifying a new example. With enough features, even the best estimator of their contributions has expected total absolute error of order $r\ln(1/r)$ in the worst case. With fewer features, the optimal error in estimating feature importance can drop to order $r$. We attain this rate by using a classifier's mistakes on held-out examples to correct the estimated contri
    
[^31]: 固定质量下降低成本的查询次数限制

    Query Limits for Cost Reduction at Fixed Quality

    [https://arxiv.org/abs/2612.42993](https://arxiv.org/abs/2612.42993)

    本文证明了在固定质量下降低黑盒策略成本的精确查询阈值——至多 t+1 次查询即可保证成本节省（低于 t+1 次则在某些策略上完全无法节省），并给出一个简单包装器，能保证获得任何同查询预算包装器所能实现节省的最佳常数比例。

    

    我们确定了为了在固定质量下降低黑盒策略的成本，需要对其进行多少次查询。语言模型路由器和云端调度器在不断变化的价格下选择动作，如果每个动作都在价格便宜时被使用，同样的质量往往可以花费更少。为了找到这种节省，策略外围的包装器必须询问其在其他价格下的动作概率，而每个答案都需要消耗一次调用。如果每个请求必须保留 t 个质量度量的均值，那么保证节省的精确阈值对于任意数量的价格和动作都是至多 t+1 次查询。低于该阈值时，任何保持质量的包装器在某些本可以更便宜的策略上恰好节省为零。当查询次数达到 t+1 次或更多时，一个简单的包装器可以保证获得可实现节省的最佳比例：在每个策略上，它至少能节省任何使用相同查询次数且保持质量的包装器所节省金额的一个常数比例，该常数仅取决于查询次数……

    arXiv:2612.42993v1 Announce Type: new  Abstract: We determine how many queries to a black-box policy are needed to lower its cost at fixed quality. Language model routers and cloud schedulers choose actions at changing prices, and the same quality would often cost less if each action were used when cheap. To find this saving, a wrapper around the policy must ask for its action probabilities at other prices, and each answer costs a call. If the means of $t$ quality measures must be kept per request, the exact threshold for a guaranteed saving is at most $t+1$ queries, for any number of prices and actions. Below it, every wrapper that keeps quality saves exactly zero at some policies that could be cheaper. With $t+1$ or more queries, a simple wrapper guarantees the best possible fraction of the attainable saving. At each policy, it saves at least a constant fraction of what any wrapper saves that uses as many queries and keeps quality; the constant depends only on the numbers of queries,
    
[^32]: 面向函数型回归的稳健梯度提升方法

    Robust gradient boosting for functional regression

    [https://arxiv.org/abs/2612.42991](https://arxiv.org/abs/2612.42991)

    该论文提出了一种用于标量对函数回归的稳健树型梯度提升框架，克服了现有稳健函数回归方法局限于线性模型、依赖计算代价高昂的核方法以及受函数空间稀疏性影响等局限性。

    

    标量对函数的回归方法通常依赖于最小化平方损失函数，这使得所得到的预测器对训练集中异常值的存在可能高度敏感。尽管文献中已经提出了函数回归的稳健估计方法，但它们存在一些重要的局限性。一方面，许多现有的稳健方法仅限于函数线性模型，这些模型无法捕捉响应变量与解释变量之间更为现实的关系。另一方面，非参数函数回归方法依赖于基于距离的核方法，对于中等规模至大规模的数据集，其计算开销可能过高，并且还会受到无穷维函数空间中稀疏性的影响。为了解决这些挑战，我们提出了一种用于标量对函数回归的稳健的基于树的梯度提升框架，使用为函数型数据设计的二叉树……

    arXiv:2612.42991v1 Announce Type: cross  Abstract: Scalar-on-function regression methods often rely on minimizing a squared loss function, resulting in predictors that are potentially highly sensitive to the presence of outliers in the training set. While robust estimation methods for functional regression have been proposed in the literature, they have some important limitations. On the one hand, many existing robust procedures are restricted to functional linear models, which fail to capture more realistic relationships between the response and the explanatory variables. On the other hand, non-parametric functional regression methods rely on distance-based kernel approaches, which can become computationally prohibitive for moderate to large datasets, and also be affected by sparsity in the infinite-dimensional functional space. To address these challenges, we propose a robust tree-based gradient boosting framework for scalar-on-function regression. Using binary trees designed for fun
    
[^33]: 用于一步生成建模的MeanFlow端到端误差分析

    An End-to-End Error Analysis of MeanFlow for One-Step Generative Modeling

    [https://arxiv.org/abs/2612.42909](https://arxiv.org/abs/2612.42909)

    该论文为MeanFlow一步生成建模建立了端到端的有限样本Wasserstein误差界，证明对于任何有界支撑的目标分布（包括奇异分布），单个学习到的映射在合适的停止时间和优化精度下可达到$(\log n)^{-1/2}$阶的高概率2-Wasserstein误差。

    

    MeanFlow模型通过学习时间区间上的平均速度来实现一步生成建模。我们为采用原始无加权停止梯度更新训练的模型建立了有限样本Wasserstein误差界。我们神经网络的固定隐藏层计算张量积二次B样条。对于给定的目标时间，我们仅使用数据、时间和高斯噪声的独立抽样来训练受约束的线性输出层。一个特征能量恒等式控制着初始采样时刻的误差。该恒等式产生了一个以近似误差、统计误差和可计算的经验变分不等式间隙表示的预言机不等式。对于任何具有有界支撑的目标分布（包括奇异分布），在合适的停止时间和优化精度下，单个学习到的映射可以获得阶为$(\log n)^{-1/2}$的高概率2-Wasserstein误差，其中$n$为样本量。在固定的po（摘要在此处被截断）

    arXiv:2612.42909v1 Announce Type: cross  Abstract: The MeanFlow model enables one-step generative modeling by learning the average velocity over a time interval. We establish a finite-sample Wasserstein error bound for the model trained with the original unweighted stop-gradient update. The fixed hidden layers of our neural network compute tensor-product quadratic B-splines. For a given destination time, we train only the constrained linear output layer using independent draws of data, time, and Gaussian noise. A characteristic energy identity controls the error at the initial sampling time. This identity yields an oracle inequality in terms of approximation error, statistical error, and a computable empirical variational-inequality gap. For any bounded-support target, including singular laws, a single learned map attains a high-probability 2-Wasserstein error of order $(\log n)^{-1/2}$ with a suitable stopping time and optimization accuracy, where $n$ is the sample size. At a fixed po
    
[^34]: EM算法的一种编码解释

    A coding interpretation of the EM algorithm

    [https://arxiv.org/abs/2612.42895](https://arxiv.org/abs/2612.42895)

    本文从“寻找观测数据最短描述”的编码视角重新推导EM算法，解释了其Q函数的来源、似然单调递增与收敛行为，并将该视角自然推广到变分贝叶斯方法。

    

    期望最大化（EM）算法可以被理解为对观测数据最短描述的一种搜索。基于这一思想，我们推导出EM算法，并解释了其 $Q$ 函数的来源、似然的单调递增性质以及收敛行为。同样的视角也自然地引出了变分贝叶斯方法。文中给出了两个详细演算的例子，其中之一可以手动推演，用以阐明主要思想。

    arXiv:2612.42895v1 Announce Type: cross  Abstract: The expectation-maximization (EM) algorithm can be understood as a search for the shortest description of the observed data. Starting from this idea, we derive EM and explain the origin of its $Q$-function, the monotone increase of the likelihood, and its convergence behavior. The same perspective leads naturally to variational Bayes. Two worked examples, one of which can be followed by hand, illustrate the main ideas.
    
[^35]: 配对、冻结、校正：用少量参考标签审计模型更新

    Pair, Freeze, Correct: Auditing Model Updates with Few Reference Labels

    [https://arxiv.org/abs/2612.42867](https://arxiv.org/abs/2612.42867)

    提出pair-freeze-correct方法：通过按代理判定变化对模型新旧版本的响应配对进行分层，用LLM裁判置信度分配少量参考标签并校正全总体代理变化，同时借助历史审计标签提升精度，从而以极少参考标签高效审计模型更新。

    

    评估一次模型更新意味着估计新旧版本之间的性能变化。参考标签成本高昂，因此只有一个小样本会获得参考标签，而廉价的代理则为所有响应打分。将单系统方法分别应用于每个版本再相减估计值，会分割预算，并忽略了两个版本回答的是相同提示这一事实。配对估计器利用了这种相关性，但留下了一个未解决的问题：应该为哪些配对打标签。我们提出pair-freeze-correct方法：它按代理判定变化对来自两个版本的响应配对进行分层，然后用随机抽样配对的参考标签来校正全总体的代理变化。遵循StratPPI，我们使用LLM裁判的置信度在层之间分配标签，以估计各层的变异性。在此基础上，我们还利用来自独立提示的历史审计参考标签来提高精度。风险上限权重限制了连续分配的增加……

    arXiv:2612.42867v1 Announce Type: cross  Abstract: Evaluating a model update means estimating the performance change between the old and new versions. Reference labels are costly, so a small sample receives them while a cheap proxy scores all responses. Applying single-system methods separately to each version and subtracting the estimates splits the budget and ignores that both versions answer the same prompts. Paired estimators exploit this dependence but leave open which pairs to label. We propose pair-freeze-correct: it stratifies response pairs from the two versions by proxy verdict change, then corrects the full-population proxy change with reference labels of randomly sampled pairs. Following StratPPI, we allocate labels across strata using an LLM judge's confidence to estimate stratum variability. Building on this, we also use reference labels from a historical audit on independent prompts to improve precision. A risk-capped weight bounds the increase in the continuous allocati
    
[^36]: PolicyPFN：一个用于从面板数据估计政策效应的预训练Transformer模型

    PolicyPFN, a Pretrained Transformer for Estimating Policy Effects from Panel Data

    [https://arxiv.org/abs/2612.42840](https://arxiv.org/abs/2612.42840)

    PolicyPFN是一个在约4300万个模拟面板数据上预训练的Transformer模型，无需额外训练即可估计面板数据中的政策效应，在23个公开面板数据上的评估显示其估计误差显著低于双重差分法、合成双重差分法和事件研究法等传统因果推断方法。

    

    政策效应的估计往往取决于所使用的方法。本文提出了PolicyPFN，这是一个在约4300万个模拟面板数据上预训练的Transformer模型，能够在无需进一步训练的情况下估计新面板数据中政策的效果。该模型预测处理组单位在没有政策的情况下本会经历的结果，并以90%的区间报告估计效应。其准确性通过向23个关于就业、犯罪、健康、公共财政等主题的公开面板数据分配安慰剂政策（其真实效应为零）来进行评估。在开发过程中未使用的十二个面板数据上，PolicyPFN相对于双重差分法将均方根误差降低了41%，相对于合成双重差分法降低了14%。在所有23个面板数据上，相对于事件研究法，它将误差降低了13%。这三项误差降低均具有统计显著性。

    arXiv:2612.42840v1 Announce Type: new  Abstract: Estimates of policy effects often depend on the method used. This paper introduces PolicyPFN, a transformer pretrained on approximately 43 million simulated panels that estimates the effect of a policy in a new panel without further training. The model predicts the outcomes that treated units would have experienced in the absence of the policy and reports the estimated effect with a 90 percent interval. Its accuracy is evaluated by assigning placebo policies, whose true effect is zero, to 23 public panels on employment, crime, health, public finance and other topics. On twelve panels that were not used during development, PolicyPFN reduces the root mean squared error by 41 percent relative to difference in differences and by 14 percent relative to synthetic difference in differences. Across all 23 panels, it reduces the error by 13 percent relative to an event study. All three reductions are statistically significant. On the twelve panel
    
[^37]: SGD稳态中的层动力学

    Layer Dynamics in the Steady State of SGD

    [https://arxiv.org/abs/2612.42779](https://arxiv.org/abs/2612.42779)

    本文揭示了SGD噪声如何决定网络各层增益的稳态动力学，发现小批量噪声降低增益而各向同性噪声提高增益，且耦合层增益以噪声协方差与Hessian矩阵交换子所决定的速率相互循环转动。

    

    随机梯度下降（SGD）已被随机微分方程（SDE）建模，用以描述参数分布的演化。在深度神经网络（DNN）中，信号通过各层逐层处理，因此SGD噪声对每一层的影响以及各层之间的相互作用方式值得关注。本工作研究了每一层的增益——即衡量其对输入平均放大程度的指标——如何响应权重的扰动。我们证明小批量噪声倾向于降低各层增益，而各向同性噪声倾向于提高增益。随后，我们推导了在SGD稳态中噪声如何决定各层增益，并将其作为长时间训练后网络的模型。在这种稳态中，耦合层的增益相互循环转动，其速率由噪声协方差与Hessian矩阵的交换子决定（当二者可交换时不发生转动）。该理论在处于制备稳态的小模型上得到了验证。

    arXiv:2612.42779v1 Announce Type: new  Abstract: Stochastic gradient descent (SGD) has been modeled by stochastic differential equations (SDEs), which describe how the parameter distribution evolves. In a deep neural network (DNN), signals are processed through layers, so the effect of SGD noise on each layer, and how the layers interact, are of interest.   This work studies how the gain of each layer, a measure of the average amplification of its inputs, responds to perturbations of the weights. We show that minibatch noise tends to lower the gains, while isotropic noise tends to raise them. We then derive how the noise sets the gains in the steady state of SGD and use it as a model of a network after long training. In this steady state, the gains of coupled layers turn around each other in cycles, at a rate set by the commutator of the noise covariance and the Hessian (no turning occurs when they commute).   The theory is verified on small models in prepared steady states, including 
    
[^38]: 反事实优势引导的汤普森采样用于高维特征选择

    Counterfactual Advantage-Guided Thompson Sampling for High-Dimensional Feature Selection

    [https://arxiv.org/abs/2612.42752](https://arxiv.org/abs/2612.42752)

    提出CATS方法，将有状态的回合式子集搜索与全局Beta-伯努利赌博机相结合，并利用闭式谱岭LOOCV评分和反事实优势引导机制，克服了非线性、纯成对交互与共线性情形下高维特征选择的三大瓶颈。

    

    在非线性、成对交互和共线性条件下的高维特征选择仍然具有挑战性。现有的序贯强化学习和汤普森采样选择器面临三个相互耦合的瓶颈：(i) 昂贵的重复交叉验证封装式方法或马尔可夫链蒙特卡洛（MCMC）拟合，以及线性代理模型的误设问题；(ii) 对不含噪声污染的纯成对交互存在短视盲区；(iii) 时序差分（TD）优势侵蚀导致的信用分配失败，以及仅前向搜索对相关复合代理变量的脆弱性。我们提出了反事实优势引导的汤普森采样，该方法将有状态的回合式子集搜索与全局Beta-伯努利赌博机相结合，可同时用于回归和分类任务。首先，CATS通过带扩展BIC（EBIC）式惩罚的闭式谱岭留一交叉验证（LOOCV）对线性、二次和成对交互基进行评分，从而避免了……（摘要在此处截断）

    arXiv:2612.42752v1 Announce Type: cross  Abstract: High-dimensional feature selection under nonlinearity, pairwise interactions, and collinearity remains challenging. Existing sequential reinforcement-learning and Thompson-sampling selectors face three coupled bottlenecks: (i) costly repeated cross-validated wrapper or Markov chain Monte Carlo (MCMC) fits alongside linear surrogate misspecification, (ii) myopic blindness to pure pairwise interactions without noise contamination, and (iii) credit-assignment failure from temporal-difference (TD) advantage erosion and forward-only vulnerability to correlated composite proxies. We propose Counterfactual Advantage-Guided Thompson Sampling (CATS), coupling stateful episodic subset search with a global Beta-Bernoulli bandit for regression and classification. First, CATS scores linear, quadratic, and pairwise interaction bases via closed-form spectral ridge leave-one-out cross-validation (LOOCV) with extended BIC (EBIC)-style penalties, avoidi
    
[^39]: 通过选择性潜在图融合实现多源迁移学习

    Multi-Source Transfer Learning via Selective Latent Graph Fusion

    [https://arxiv.org/abs/2612.42739](https://arxiv.org/abs/2612.42739)

    该论文提出选择性潜在图融合方法，通过数据无关的潜在缓冲区路由各源信息，并利用dropout代价函数筛选有益源，理论上保证在好源对齐、坏源分离的条件下，全局最优解能够恢复有信息量的源并保护目标估计免受有害源影响。

    

    多源迁移可以在目标样本很小的情况下改进估计，前提是选择信息丰富的源并限制有害影响。我们提出了选择性潜在图融合方法，该方法在联合拟合任务参数和潜在缓冲区的同时，选择保留哪些源融合边。直接的“目标-枢纽”融合会让有害源的影响在目标处累积，而将源通过一个无需目标数据的潜在缓冲区进行路由，则可以通过单一边保护目标，该边限制了相对于仅用目标数据拟合结果的偏移。为了进一步筛选有贡献的源，我们引入了一个dropout目标函数，对每条被删除的源边收取代价，并将缓冲区约束在仅目标估计的邻域内。相容的源可以共享缓冲区而无需支付dropout代价，因此源间的一致性可以引导源的选择。在好源对齐和坏源分离的条件下，每个全局最优解都能恢复有信息量的源……

    arXiv:2612.42739v1 Announce Type: cross  Abstract: Multi-source transfer can improve estimation from a small target sample, provided one selects informative sources and limits harmful influence. We develop selective latent graph fusion, which jointly fits task parameters and a latent buffer while selecting which source fusion edges to retain. Whereas direct target-hub fusion allows harmful-source effects to accumulate at the target, routing sources through a data-free latent buffer protects the target via a single edge that bounds displacement from the target-only fit. To further select contributing sources, we introduce a dropout objective that charges a cost for each deleted source edge and constrains the buffer to a neighborhood of the target-only estimate. Compatible sources share the buffer without paying dropout costs, so source agreement guides selection. Under good-source alignment and bad-source separation, every global minimizer recovers the informative sources and returns th
    
[^40]: 细粒度标签偏移下的鲁棒保形选择

    Robust Conformal Selection under Fine-Label Shift

    [https://arxiv.org/abs/2612.42479](https://arxiv.org/abs/2612.42479)

    本文提出鲁棒保形选择（RCS）方法，通过为类别特定的重要性权重构建联合置信区域并取最大的加权保形 p 值，在细粒度标签偏移下依然保证错误发现率（FDR）控制的候选目标选择。

    

    保形选择利用来自源总体的带标签校准数据，在控制错误发现率（FDR）的前提下，从测试总体的无标签候选对象中识别目标。当非目标类别的构成发生变化时，即使非目标在两个总体中出现频率相同，该保证也可能失效。当特征被划分为单元格时，细粒度标签偏移允许类别比例发生变化，而每个类别内部的单元格概率保持不变。这样，两个测试总体可以拥有相同的整体单元格概率，但在同一单元格中的非目标比例却不同。我们提出鲁棒保形选择（RCS），该方法使用二元保形分数来指示某个候选对象是否被提议用于选择。利用带标签的源数据和无标签的测试数据，RCS 为类别特定的重要性权重构建联合置信区域。对于每个候选提案，RCS 在该区域上取最大的加权保形 p 值。

    arXiv:2612.42479v1 Announce Type: cross  Abstract: Conformal selection uses labeled calibration data from a source population to identify targets among unlabeled candidates from a test population while controlling the false discovery rate (FDR). This guarantee can fail when the mix of non-target classes changes, even if non-targets are equally common in both populations. When features are grouped into cells, fine-label shift allows class proportions to change while cell probabilities within each class remain fixed. Two test populations can then have identical overall cell probabilities but different non-target fractions in the same cell. We propose robust conformal selection (RCS), which uses a binary conformal score to indicate whether a candidate is proposed for selection. Using labeled source and unlabeled test data, RCS constructs a joint confidence region for the class-specific importance weights. For each proposal, RCS takes the largest weighted conformal p-value over this region
    
[^41]: 无害契约：迈向机器学习流水线中的模块化更新

    The Do-No-Harm Contract: Towards Modular Updating in Machine Learning Pipelines

    [https://arxiv.org/abs/2612.42330](https://arxiv.org/abs/2612.42330)

    该论文提出“无害契约”概念，刻画了机器学习流水线中的预测模块在何种条件下可以更新模型而不损害任何下游决策用户，并给出了仅凭自身数据进行自我验证的方法。

    

    机器学习系统正日益被组装成流水线，尤其是在智能体系统中，其中一个模型的输出会被其他模型和决策者所消费。这类流水线中的每个模块都按照自己的时间表进行更新，且往往是静默进行的，而一个从自身指标来看有所改进的更新，却可能使依赖它的系统性能下降。我们在一个理想化的设定中研究这一普遍问题：某个模块发布概率预测，这些预测被预测者既看不到也无法控制的下游决策者所使用。我们探讨预测者在何种情况下可以在不损害任何下游用户的前提下更新其模型，以及它如何能够仅凭自己的数据来检验这一点。我们将每个用户建模为一个智能体：她知道预测量与其自身辅助信息如何共同生成其目标，信任预测，并采取由预测所诱导的最优行动。每一个这样的下游问题都会在预测上诱导出一个适当评分规则，从而……

    arXiv:2612.42330v1 Announce Type: new  Abstract: Machine learning systems are increasingly assembled into pipelines, particularly in agentic systems, where the outputs of one model are consumed by other models and by decision makers. Each module in such a pipeline is updated on its own schedule, often silently, and an update that improves a module by its own metric can degrade the systems that depend on it. We study this general problem in an idealized setting involving a module that issues probabilistic forecasts that are used by downstream decision makers that the forecaster neither sees nor controls. We ask when the forecaster can update its model without harming any of these users, and how it can check this on its own data. We model each user as an agent who knows how the forecast quantity and her own side information generate her target, trusts the forecast, and takes the optimal action it induces. Every such downstream problem induces a proper scoring rule on the forecast, so tha
    
[^42]: 掩码知道该剪哪里吗？在重连零模型中分离拓扑与权重放置

    Does the Mask Know Where to Cut? Separating Topology from Weight Placement in Rewiring Nulls

    [https://arxiv.org/abs/2612.42318](https://arxiv.org/abs/2612.42318)

    本文证明重连零模型统计量可分解为拓扑布线与权重放置两项，并提出将零模型权重规则统一应用于观测与重连拓扑的方法以精确分离二者，发现权重放置在神经网络剪枝和连接组储备池中均有显著影响。

    

    重连零模型被广泛用于检验加权网络中连接模式是否重要。然而，重连不仅改变了连接本身，也改变了分配给这些连接的权重，因此所得统计量将拓扑与权重放置混为一体。我们证明该统计量可分解为布线项与放置项，为放置效应提供了精确的有限样本检验，并将放置方差与重连方差分离开来。该构造将零模型的权重规则同时应用于观测拓扑和重连拓扑，从而能够在相同的权重处理方式下比较布线结构。对于LeNet-300-100在95%稀疏度及以上的迭代幅度剪枝，在所有测试的随机种子中放置效应均显著；在连接组储备池计算中，放置解释了零方差的大部分，并且对于记忆容量决定了统计量的符号。因此，传统的重连统计量并非带有偏差的拓扑统计量，而是另一种不同的统计对象。

    arXiv:2612.42318v1 Announce Type: new  Abstract: Rewiring null models are widely used to test whether the pattern of connections in a weighted network matters. Yet rewiring changes both the connections and the weights assigned to them, so the resulting statistic combines topology with weight placement. We show that this statistic decomposes into wiring and placement terms, provide an exact finite-sample test for placement, and separate placement variance from rewiring variance. The construction applies the null's weight rule to the observed topology as well as to rewired topologies, allowing wiring to be compared under the same treatment of weights. For iterative magnitude pruning of LeNet-300-100 at 95\% sparsity and above, placement is significant for every seed tested; in connectome reservoirs, it accounts for most of the null variance and, for memory capacity, sets the sign of the statistic. A conventional rewiring statistic is therefore not a biased topology statistic but a differ
    
[^43]: 基于平滑与终端拒绝的高精度采样

    High-Accuracy Sampling by Smoothing and Terminal Rejection

    [https://arxiv.org/abs/2612.42296](https://arxiv.org/abs/2612.42296)

    提出终端拒绝弹球粒子采样器（TR-BPS），在 Moreau 包络平滑的代理势上运行弹球粒子采样器，并在轨迹终点用精确势函数做单次拒绝检验，从而实现对复合对数凹分布的高精度采样，且平滑尺度可固定而无需随目标精度调整。

    

    我们研究在 $\mathbb{R}^d$ 上从复合对数凹分布 $\pi \propto \exp(-f\circ K - g)$ 中进行采样，仅使用对 $f$ 和 $g$ 的分离求值与单块近端映射，以及与矩阵 $K$ 和 $K^\top$ 的矩阵-向量乘积。通过 Moreau 包络对这两个块进行平滑可以得到可微的势函数，但会对平稳分布引入偏差。我们的算法——终端拒绝弹球粒子采样器（Terminal-Rejection BPS, TR-BPS）——在一个二次剥离的 Moreau 代理势上模拟弹球粒子采样器，利用精确的块函数 $f$ 和 $g$ 对轨迹终点施加单次接受检验，若被拒绝则独立地重新启动。一个加权周长界使得两个平滑尺度可以独立于目标精度 $\varepsilon$ 固定，同时保持每个接受样本的期望试验次数被一个普适常数所界定。当提议势为 $\beta$-光滑且提议分布满足 Poincaré 不等式时……

    arXiv:2612.42296v1 Announce Type: cross  Abstract: We study sampling from a composite log-concave distribution $\pi \propto \exp(-f\circ K - g)$ on $\mathbb{R}^d$ using only separate evaluations and single-block proximal maps of $f$ and $g$, together with matrix-vector products with $K$ and $K^\top$. Smoothing the two blocks via Moreau envelopes yields a differentiable potential but biases the stationary distribution. Our algorithm, Terminal-Rejection BPS (TR-BPS), simulates the Bouncy Particle Sampler on a quadratic-peeled Moreau surrogate, applies a single acceptance test to the trajectory endpoint using the exact blocks $f$ and $g$, and restarts independently upon rejection. A weighted-perimeter bound allows both smoothing scales to be fixed independently of the target accuracy $\varepsilon$ while keeping the expected number of trials per accepted sample bounded by a universal constant. When the proposal potential is $\beta$-smooth and the proposal law satisfies a Poincare inequalit
    
[^44]: 非凸-凹极小极大优化的阶数最优二阶算法

    An Order-Optimal Second-Order Algorithm for Nonconvex--Concave Minimax Optimization

    [https://arxiv.org/abs/2612.42152](https://arxiv.org/abs/2612.42152)

    本文提出的加速近端三次正则化（APCR）算法以 O(ε^{-18/7}) 的阶数最优预言机复杂度求解非凸-凹极小极大问题，并给出了匹配的下界，是该类问题首个达到最优复杂度的二阶算法。

    

    本文提出了一种用于非凸-凹极小极大问题的加速近端三次正则化（APCR）算法。该问题的对偶可行集是紧致且凸的，联合梯度与Hessian矩阵满足Lipschitz连续性。在不对对偶变量假设强凹性的条件下，我们证明在固定正问题参数下，APCR能够在 O(ε^{-18/7}) 次完整Hessian预言机调用内找到一个点，使得Moreau包络的梯度范数至多为 ε。我们进一步建立了针对自适应查询和任意输出的随机算法的匹配下界 Ω(ε^{-18/7})。据我们所知，APCR是首个在该问题类和平稳性准则下达到关于 ε 的最优预言机复杂度的二阶算法。上界证明的关键在于用于原始恢复的对偶目标间隙估计，以及对相继原始最小化代价的界定。

    arXiv:2612.42152v1 Announce Type: cross  Abstract: In this paper, we propose an accelerated proximal cubic regularization (APCR) algorithm for nonconvex--concave minimax problems. The dual feasible set is compact and convex, and the joint gradient and Hessian are Lipschitz continuous. Without assuming strong concavity in the dual variable, we prove that APCR finds a point at which the gradient norm of the Moreau envelope is at most $\eps$ in $O(\eps^{-18/7})$ full-Hessian oracle calls for fixed positive problem parameters. We further establish a matching $\Omega(\eps^{-18/7})$ lower bound for randomized algorithms with adaptive queries and arbitrary outputs. To the best of our knowledge, APCR is the first second-order algorithm attaining the optimal oracle complexity in $\eps$ for this problem class and stationarity criterion. The key to the upper bound is a dual objective gap estimate for primal recovery, together with a bound on the cost of successive primal minimizations. We also sh
    
[^45]: SPIN-BO：面向新靶点的源引导蛋白质-蛋白质相互作用发现

    SPIN-BO: Source-Guided Protein-Protein Interaction Discovery for New Targets

    [https://arxiv.org/abs/2612.42104](https://arxiv.org/abs/2612.42104)

    SPIN-BO提出了一种源引导的贝叶斯优化框架，通过自适应校准的源响应均值与源监督的蛋白质对表示两种迁移机制，在有限的靶点实验预算下高效发现针对新相互作用伙伴的高响应突变体。

    

    蛋白质工程通常需要针对多个相互作用伙伴优化一个共同的突变文库，但为每个新伙伴通过实验绘制完整的相互作用图谱代价高昂。来自相关伙伴的现有图谱提供了宝贵的先验知识，然而由于共同的突变趋势与伙伴特异性效应并存，转移这些知识充满挑战。我们提出了SPIN-BO，一个源引导的贝叶斯优化框架，用于在有限的靶点实验预算下发现对新相互作用伙伴具有高响应的突变体。SPIN-BO通过两种互补的迁移机制复用先前的相互作用图谱：首先，一个自适应校准的源响应均值利用稀疏的靶点实验来学习如何针对新伙伴对源图谱进行加权和组合；其次，一个由源数据监督的蛋白质对表示，从预训练的蛋白质语言模型嵌入中学习……（原文摘要在此处截断）

    arXiv:2612.42104v1 Announce Type: cross  Abstract: Protein engineering often requires optimizing a common mutational library against multiple interaction partners, but experimentally mapping a complete interaction landscape for every new partner is costly. Existing landscapes from related partners offer valuable prior knowledge, yet transferring this knowledge is challenging because shared mutational trends coexist with partner-specific effects. We introduce SPIN-BO, a source-guided Bayesian optimization framework for discovering high-response variants against a new interaction partner under a limited target-assay budget. SPIN-BO reuses previous interaction landscapes through two complementary transfer mechanisms. First, an adaptively calibrated source-response mean uses sparse target assays to learn how the source profiles should be weighted and combined for the new partner. Second, a source-supervised protein-pair representation, learned from pretrained protein language model embeddi
    
[^46]: 分位数时序差分学习在Wasserstein距离下是否达到极小极大最优？

    Is Quantile Temporal-Difference Learning Minimax Optimal in Wasserstein Distances?

    [https://arxiv.org/abs/2612.42101](https://arxiv.org/abs/2612.42101)

    本文提出秩依赖分位数时序差分学习方法，通过为更极端的分位数分配更大步长，首次在所有p-Wasserstein距离下同时建立了非渐近误差界，并证明其统计误差可达到与分位数个数无关的T^{-1/2}极小极大最优速率。

    

    在分布式强化学习中，分位数时序差分学习（QTD）是一种无模型方法，它通过在每个状态使用m个分位数来近似给定策略下折扣回报的分布。本文研究了其最后一次迭代在估计分位数投影分布式Bellman算子不动点时能否达到极小极大速率。我们提出了秩依赖的QTD（rank-dependent QTD），该方法为更极端的分位数分配更大的步长。在同步采样条件下，我们同时对所有1≤p≤∞的p-Wasserstein距离建立了非渐近误差界。当奖励密度有下界（远离零）时，T次迭代后的统计误差在相差对数因子的情况下达到T^{-1/2}阶，且与m无关。当奖励密度在两个端点处单调趋零时，相同速率对p≤2成立。对于p>2，误差界包含一个额外的因子m^{1/2-...}（摘要在此处截断）。

    arXiv:2612.42101v1 Announce Type: cross  Abstract: In distributional reinforcement learning, quantile temporal-difference learning (QTD) is a model-free method for approximating the distribution of the discounted return under a given policy using $m$ quantiles per state. In this paper, we investigate whether its last iterate can attain minimax rates for estimating the fixed point of the quantile-projected distributional Bellman operator. We propose rank-dependent QTD, which assigns larger step sizes to more extreme quantiles. Under synchronous sampling, we establish non-asymptotic error bounds in $p$-Wasserstein distance simultaneously for all $1\le p\le\infty$. When reward densities are bounded away from zero, the statistical error after $T$ iterations is of order $T^{-1/2}$ up to logarithmic factors in $T$, independently of $m$. When reward densities vanish monotonically at both endpoints, the same rate holds for $p\le2$. For $p>2$, the bound contains an additional factor of $m^{1/2-
    
[^47]: 条件流匹配：统计保证与生成的稳定性

    Conditional Flow Matching: Statistical Guarantees and Stability of Generation

    [https://arxiv.org/abs/2612.42058](https://arxiv.org/abs/2612.42058)

    本文为条件流匹配建立了统计理论保证，证明在响应Lipschitz与Hölder正则性条件下，速度回归的估计速率可转化为平方Wasserstein误差速率（该速率取决于流形的内蕴协变量维度），同时揭示了仅有有界速度雅可比不足以保证KL散度误差收敛。

    

    精确的速度回归何时意味着精确的条件生成？我们研究了利用独立的协变量—响应对、从高斯参考分布出发的加性插值方法。我们构造了一类具有一致响应稳定性的ReLU速度场，在响应函数为Lipschitz的总体场条件下，该类速度场保持了联合估计速率。对于倒数可积的损失权重，该速率可以传递到平方Wasserstein误差上。在指数尾部衰减与Hölder正则性条件下，该速率取决于固定光滑流形上的内蕴协变量维度，并且允许每次观测仅使用一个辅助采样。对于Kullback–Leibler散度，仅有有界的速度雅可比矩阵仍然可能导致持续的误差。对于高斯初始分布以及倒数可积的权重，若两个场在零点处取值有界、雅可比连续有界且响应散度满足一致s-Hölder条件，则……

    arXiv:2612.42058v1 Announce Type: cross  Abstract: When does accurate velocity regression imply accurate conditional generation? We analyze additive interpolation from a Gaussian reference using independent covariate--response pairs. We construct a ReLU velocity class with uniform response stability that retains the joint estimation rate for response-Lipschitz population fields. For loss weights with integrable reciprocal, this rate transfers to squared Wasserstein error. Under exponential tails and H\"older regularity, the rate depends on the intrinsic covariate dimension on a fixed smooth manifold and allows one auxiliary draw per observation. For Kullback--Leibler divergence, bounded velocity Jacobians alone allow persistent error. For Gaussian initial laws and weights with integrable reciprocal, if both fields have bounded values at zero, bounded continuous Jacobians and uniformly $s$-H\"older response divergences, $0
    
[^48]: 热硬件上对比学习的分辨率极限

    Resolution Limit of Contrastive Learning on Thermal Hardware

    [https://arxiv.org/abs/2612.42037](https://arxiv.org/abs/2612.42037)

    该论文的核心创新是证明：在热硬件上学习分布时，有限钳位的偏差并非需要消除的误差，而是对比更新中维持多个答案、防止机器坍缩到单一结果的必要成分，且有限强度单侧钳位的平衡传播在平衡与慢学习条件下等价于通过钳位噪声信道的最大似然推断。

    

    伊辛机与概率计算机通过其热动力学对概率分布进行采样，并可通过对比规则进行原位训练；这类规则将自由运行与被钳位（clamp）至教师方向的运行进行比较。其中一种规则——平衡传播——是为会稳定到单一状态的机器而开发的。对于这类机器，有限钳位带来的偏差是需要去除的误差。我们证明，对于学习一个分布的机器而言，这种偏差恰恰是更新中维持多个答案的部分。若缺少它，机器会坍缩到教师最可能出现的结果上，或坍缩到一种教师几乎从不产生的逐单元多数投票上——即使机器是从教师自身的分布出发的也是如此。我们发现，在平衡态且缓慢学习的条件下，采用有限强度单侧钳位的平衡传播，相当于经由钳位所形成的噪声信道执行最大似然推断。……

    arXiv:2612.42037v1 Announce Type: cross  Abstract: Ising machines and probabilistic computers sample probability distributions through their thermal dynamics, and they can be trained in place by contrastive rules, which compare a free run with a run clamped toward a teacher. One of these rules, equilibrium propagation, was developed for machines that settle into a single state. For such machines, the bias of a finite clamp is an error to be removed. We show that for a machine that learns a distribution, this bias is the part of the update that keeps more than one answer. Without it, the machine collapses onto the teacher's most likely outcome, or onto a unit-by-unit majority vote that the teacher may almost never produce, even if it starts from the teacher's own distribution. We find that, in equilibrium and for slow learning, equilibrium propagation with a one-sided clamp of finite strength performs maximum-likelihood inference through a noisy channel formed by the clamp. The ratio of
    
[^49]: 面向比较与优化的降维方法

    Dimension Reduction for Comparison and Optimization

    [https://arxiv.org/abs/2612.42036](https://arxiv.org/abs/2612.42036)

    该论文针对由多面体比较锥诱导的预序，刻画了能精确保留改进关系和帕累托最优性的最小维线性评分函数，并证明保持帕累托集通常比重现所有两两比较需要少得多的评分维数。

    

    考虑一个智能体，其性能由高维特征向量描述，但仅通过少量评分进行评估。需要多少个评分才能比较不同智能体，或在给定性能准则下识别出帕累托最优的智能体？给定特征空间 $\mathcal{F}\subseteq\mathbb{R}^d$ 以及由多面体比较锥诱导的预序，我们寻求维数 $s$ 最小的线性评分函数 $S(\mathbf{f})=\mathbf{S}\mathbf{f}\in\mathbb{R}^s$。精确改进要求评分上的改进蕴含原始预序下的改进。当 $\mathcal{F}$ 具有非空相对内部时，我们刻画了精确改进所需的最小维数并构造了最优评分。保持帕累托集所需的评分数量可以远少于重现所有两两比较所需的数量。然而，对于具有光滑边界的紧凸特征空间，精确的帕累托识别需要重现……（摘要在此处被截断）

    arXiv:2612.42036v1 Announce Type: cross  Abstract: Consider an agent whose performance is described by a high-dimensional feature vector but evaluated through a small number of scores. How many scores are necessary to compare agents or identify those that are Pareto optimal under prescribed performance criteria? Given a feature space $\mathcal{F}\subseteq\mathbb{R}^d$ and a preorder induced by a polyhedral comparison cone, we seek a linear score function $S(\mathbf{f})=\mathbf{S}\mathbf{f}\in\mathbb{R}^s$ of minimum dimension $s$. Exact improvement requires that improvements in the scores imply improvements under the original preorder. When $\mathcal{F}$ has nonempty relative interior, we characterize the minimum dimension for exact improvement and construct optimal scores. Preserving the Pareto set can require substantially fewer scores than reproducing all pairwise comparisons. However, for compact convex feature spaces with smooth boundary, exact Pareto identification requires repro
    
[^50]: 通过反向传播训练热力学计算机

    Training thermodynamic computers by backpropagation

    [https://arxiv.org/abs/2612.42035](https://arxiv.org/abs/2612.42035)

    本文提出通过对模拟随机轨迹进行反向传播，直接从任务标签学习热力学计算机的物理相互作用，摆脱了对黑盒搜索、数字教师轨迹或中间状态指定的依赖，并成功实现了基于自主随机弛豫的MNIST手写数字识别。

    

    热力学计算机利用相互作用物理自由度的自然随机演化来实现低耗散计算。高斯平衡映射可以求解线性问题，但在热力学计算机中，针对非线性、有限时间任务学习物理相互作用一直依赖于黑盒搜索或由数字教师提供的轨迹。本文展示了通过对模拟随机轨迹进行反向传播，可以直接从任务标签中学习互易的物理相互作用，而无需指定中间状态。同样的反向计算还能预测终端损失对计算过程中施加的微弱力扰动的因果线性响应，该预测已通过前向模拟中的力脉冲测试得到验证。训练完成后，该系统在固定相互作用下通过自主随机弛豫识别全像素的MNIST手写数字，即使输入信息仅能到达输出。

    arXiv:2612.42035v1 Announce Type: cross  Abstract: Thermodynamic computers harness the natural stochastic evolution of interacting physical degrees of freedom as a route to low-dissipation computation. Gaussian equilibrium mappings solve linear problems, but in thermodynamic computers, learning physical interactions for nonlinear, finite-time tasks has relied on black-box search or trajectories supplied by a digital teacher. Here, we show that backpropagation through simulated stochastic trajectories learns reciprocal physical interactions directly from task labels, without prescribing intermediate states. The same backward calculation predicts the causal linear response of the terminal loss to weak force perturbations applied during computation, a prediction verified by force-pulse tests in forward simulations. Once trained, the system recognizes full-pixel MNIST digits by autonomous stochastic relaxation under fixed interactions, even when input information can reach the outputs only
    
[^51]: 面向上下文内处理效应估计的逆倾向得分加权

    Inverse Propensity Weighting for In-Context Treatment Effect Estimation

    [https://arxiv.org/abs/2612.41970](https://arxiv.org/abs/2612.41970)

    提出了ITFM方法，利用逆倾向得分加权在固定上下文预算内选择示例样本，使表格基础模型无需重新训练即可准确估计处理效应，并证明跨处理组平衡协变量可消除偏差。

    

    表格基础模型可以通过分别预测有处理和无处理情况下的每种结果来估计处理效应。在观察性数据中，处理分配可能会揭示基线风险。一个使用处理作为该风险代理变量的模型可以在准确预测结果的同时，却错误地估计处理效应。我们提出了ITFM（针对表格基础模型的逆倾向得分加权），这是一种在固定上下文预算下选择样本示例的方法。ITFM在可用样本上估计处理倾向，并使用逆倾向得分加权（IPW）在每个处理组内抽取示例。这使得从业者无需重新训练即可复用现有的结果模型。对于一个最小二乘学习器，我们证明了即使学习器错误估计了基线风险，跨处理组平衡协变量也能消除偏差。我们首先通过冻结模型并固定每组样本数量来分离重新加权的效果。在具有强……（摘要在此处截断）

    arXiv:2612.41970v1 Announce Type: cross  Abstract: A tabular foundation model can estimate a treatment effect by predicting each outcome with and without treatment. In observational data, treatment assignment can reveal baseline risk. A model that uses treatment as a proxy for that risk can predict outcomes accurately while misestimating the effect. We introduce ITFM (Inverse Propensity Weighting for Tabular Foundation Models), a method for selecting examples under a fixed context budget. ITFM estimates treatment propensities on the available sample and uses inverse propensity weighting (IPW) to draw examples within each arm. This lets practitioners reuse an existing outcome model without retraining it. For a least-squares learner, we show that balancing the covariates across arms can remove bias even when the learner misestimates baseline risk. We first isolate the effect of reweighting by holding the frozen model and the number of examples per arm fixed. In simulations with strong co
    
[^52]: 原点很重要：可行查询约束下单调子模最大化的最优近似

    The Origin Matters: Optimal Approximation for Monotone Submodular Maximization with Feasible Queries

    [https://arxiv.org/abs/2612.41940](https://arxiv.org/abs/2612.41940)

    本文证明了可行查询约束下单调DR-子模最大化问题的最优近似比恰为1/2，确定了依赖弱收益递减参数与曲率的最优系数，从而证实了原点可及性带来的1-1/e与1/2近似比差距无法消除。

    

    对于凸集上的单调DR-子模最大化问题，当梯度方法可以在从原点出发的线段上查询目标函数时，可以达到1-1/e的近似比。当每次查询都必须可行时，其在一般凸集上的最坏情况保证仅为1/2，Pedramfar等人（2023）猜测这一差距无法弥补。我们证明了该猜测的查询复杂度形式，并为具有弱收益递减参数γ∈(0,1]且曲率至多为c∈(0,1]的目标函数确定了最优系数。在一般凸集上进行可行查询时，系数为τ²/[1+τ²-(1-c)τ]，其中τ=max{γ,1-c}，当γ=c=1时该系数等于1/2。一个严格更大的系数（当γ=c=1时等于1-1/e）在包含原点的凸集上是最优的，并且在允许不可行查询时对一般凸集同样最优。两个系数在同一个可行集族上均为最优，因此这一近似比差距是本质性的。

    arXiv:2612.41940v1 Announce Type: cross  Abstract: Gradient methods for monotone DR-submodular maximization over a convex set attain $1-1/e$ when they may query the objective on segments from the origin. When every query must be feasible, their worst-case guarantee over general convex sets is only $1/2$, and Pedramfar et al. (2023) conjectured that this gap cannot be closed. We prove the query-complexity form of this conjecture and determine the optimal coefficients for objectives with weak diminishing-returns parameter $\gamma\in(0,1]$ and curvature at most $c\in(0,1]$. With feasible queries over general convex sets, the coefficient is $\tau^2/[1+\tau^2-(1-c)\tau]$ with $\tau=\max\{\gamma,1-c\}$, which equals $1/2$ at $\gamma=c=1$. A strictly larger coefficient, equal to $1-1/e$ at $\gamma=c=1$, is optimal over convex sets containing the origin, and over general convex sets when queries may be infeasible. Both coefficients are optimal on a common family of feasible sets, so the gap is
    
[^53]: 人类编辑下大语言模型水印检测的空间局部化方法

    Spatial Localized Approach for LLM Watermarks Detection under Human Edits

    [https://arxiv.org/abs/2612.41934](https://arxiv.org/abs/2612.41934)

    该论文提出一种空间局部化的水印检测方法，通过概率分类学习词元级分数、自适应选取信号更强的文本窗口并结合自助法校准，在人类编辑导致水印稀疏以及高温生成导致全局检测失效的情况下，仍能可靠地检测大语言模型生成文本中的水印。

    

    当文本被人类部分编辑后，检测由大语言模型生成的带水印文本变得极具挑战性，因为此时水印信号变得稀疏且分布不均匀。在高温度生成条件下，这些困难会被进一步放大：采样随机性的增加使词元分布趋于平坦，从而显著削弱了全局检测统计量的有效性。我们提出了一种基于局部化分数的检测方法，通过聚焦于文本中水印信号仍具信息量的区域来应对这些挑战。该方法利用概率分类学习词元级别的分数，自适应地选择信号更强的窗口，并采用自助法校准进行数据驱动的调优。该方法无需知晓污染率，也无需获取下一词元概率，且同时适用于稀疏和恒定两种污染情形。我们表明，在稀疏设定下……（摘要在此处截断）

    arXiv:2612.41934v1 Announce Type: cross  Abstract: Detecting watermarked text generated by large language models is challenging when the text is partially edited by humans, resulting in a sparse and unevenly distributed watermark signal. These difficulties are amplified under high-temperature generation, where increased sampling randomness flattens token distributions and substantially reduces the effectiveness of global detection statistics. We propose a localized score-based detection method that addresses these challenges by concentrating on regions of the text where watermark signal remains informative. The approach learns token-level scores using probabilistic classification, adaptively selects windows with higher signal content, and applies bootstrap calibration for data-driven tuning. It does not require knowledge of the contamination rate or access to next-token probabilities, and applies to both sparse and constant contamination regimes. We show that, in the sparse setting, th
    
[^54]: 场景决策的同时风险认证与分布偏移鲁棒性

    Simultaneous risk certification and robustness to distributional shift for scenario decisions

    [https://arxiv.org/abs/2612.41884](https://arxiv.org/abs/2612.41884)

    该论文证明场景方法中用于决策的同一样本可同时认证决策对以Wasserstein距离度量的分布偏移的鲁棒性，并通过构建对所有扰动大小同时有效的无分布置信带，精确界定了任意Wasserstein半径下的最坏情况约束违反风险。

    

    在场景方法中，用于计算决策的样本同时也用于界定该决策违反约束的风险。在本文中，我们证明同一样本还可以认证决策对分布偏移的鲁棒性，该鲁棒性以Wasserstein距离来度量。我们以每个大小的扰动导致约束违反的概率为依据，确定了以采样分布为中心的Wasserstein球上的精确最坏情况风险。随后，我们为这些概率构建了一个无分布的置信带，该置信带同时对所有扰动大小有效，且不损失任何置信度。由此得到的风险界同时对所有Wasserstein半径成立，并且是该置信带所蕴含的最小风险界。该置信带基于向一次样本压缩的归约，并可扩展到任何给定的嵌套检验族。对于有序决策规则（本质上是LP型问题），在整个决策规则族上，名义风险满足一个精确的二项式界。

    arXiv:2612.41884v1 Announce Type: cross  Abstract: In the scenario approach, the sample used to compute a decision also serves to bound its risk of constraint violation. In this paper, we show that the same sample can also certify the robustness of the decision to distributional shift, as measured by the Wasserstein distance. We determine the exact worst-case risk over a Wasserstein ball centered at the sampling law, in terms of the probabilities that perturbations of each size cause violations. We then construct a distribution-free confidence band for these probabilities, simultaneously for all sizes, with no loss of confidence. The resulting risk bound holds for all Wasserstein radii at once, and is the smallest implied by the band. The band rests on a reduction to one sample compression, and extends to any prescribed family of nested tests. For ordered decision rules, essentially LP-type problems, a sharp binomial bound on the nominal risk holds over the entire family.
    
[^55]: 高维小样本情形下随机森林的渐近性质与偏差校正的斜向扩展

    Asymptotic Properties and Bias-Corrected Oblique Extensions of Random Forests in High-Dimension, Low-Sample-Size Settings

    [https://arxiv.org/abs/2612.41815](https://arxiv.org/abs/2612.41815)

    本文证明在高维小样本（HDLSS）情形下，轴对齐随机森林在稠密弱信号下必然失效（误分类率收敛到 1/2），且标准斜向随机森林存在与类内迹相关的固有偏差，据此提出了偏差校正的斜向随机森林扩展方法。

    

    我们分析了高维小样本（HDLSS）情形下的两类别随机森林问题，其中特征维度 d 趋于无穷大，而各类别样本量 n_1 和 n_2 保持固定。首先，我们证明了轴对齐随机森林在稠密弱信号下会失效：任何在 n = n_1 + n_2 个点上构建的树至多检查 n - 1 个坐标，而由 B 棵树组成的森林至多检查 B(n - 1) 个坐标，因此只要最大坐标级信噪比消失，即使平方均值分离度 Delta^2 = ||mu_1 - mu_2||^2 发散，平衡误分类率也会收敛到 1/2。我们还通过组合论证表明，贪心 Gini 分裂会以趋于 1 的概率选择训练不纯度为零的虚假纯噪声分裂。其次，我们研究了深度为 1 的均值差斜向随机森林（ORFs）。尽管斜向分裂打破了坐标瓶颈，但标准的 ORFs 会继承一个与 tr(Sigma_1)/n_1 - tr(Sigma_2)/n_2 成正比的 HDLSS 偏差……（摘要在此处截断）

    arXiv:2612.41815v1 Announce Type: cross  Abstract: We analyze two-class random forests in the high-dimension, low-sample-size (HDLSS) regime, where the feature dimension d diverges to infinity while class sample sizes n_1 and n_2 remain fixed. First, we prove that axis-aligned random forests fail under dense weak signals: any tree on n = n_1 + n_2 points inspects at most n - 1 coordinates, and a forest of B trees inspects at most B(n - 1), so the balanced misclassification rate converges to 1/2 whenever the maximum coordinate-wise signal-to-noise ratio vanishes, even as the squared mean separation Delta^2 = ||mu_1 - mu_2||^2 diverges. We also show combinatorially that greedy Gini splitting selects spurious pure-noise splits with zero training impurity with probability tending to one. Second, we examine depth-1 mean-difference oblique random forests (ORFs). Although oblique splits lift the coordinate bottleneck, standard ORFs inherit an HDLSS bias proportional to tr(Sigma_1)/n_1 - tr(Si
    
[^56]: 解决奇异贝叶斯学习中的结构分辨问题：样本插入、热力学几何与高阶响应

    Resolving Structure in Singular Bayesian Learning: Sample Insertion, Thermodynamic Geometry,and Higher-Order Response

    [https://arxiv.org/abs/2612.41807](https://arxiv.org/abs/2612.41807)

    该论文通过将单个观测的似然权重从零提升到一，将奇异学习理论与 Fisher 几何及随机热力学联系起来，揭示了拥有相同 λ、ν 但后验结构不同的模型（高斯混合与乘积模型）在涨落-耗散比和高阶修正上从相反方向趋近的差异，从而分辨了传统 SLT 不变量无法区分的后验结构。

    

    奇异学习理论（SLT）通过实对数典范阈值 λ 和奇异涨落 ν 来描述贝叶斯学习。在可实现性条件下，它们分别决定期望贝叶斯泛化误差和 WAIC 惩罚项，但无法完全区分后验结构。为了追踪后验的变化，我们将一个观测的似然权重从零提升到一，从而将 SLT 与 Fisher 几何和随机热力学联系起来。对于标准正态数据，高斯混合模型与乘积模型拥有相同的 λ、ν 和极点重数，但它们的涨落-耗散比从相反的两个方向趋近于一。在混合模型中，共享的符号约束以及固定均值下的似然变化产生了量级为 (√n·log n)⁻¹ 的正修正；而乘积模型的修正渐近于 -1/n，与正则的高斯位置模型类似。我们在两个模型的期望 WAIC 惩罚项中都发现了一个负的 1/log n 体积项（摘要在此处被截断）。

    arXiv:2612.41807v1 Announce Type: cross  Abstract: Singular learning theory (SLT) describes Bayesian learning through the real log canonical threshold $\lambda$ and the singular fluctuation $\nu$. Under realizability, they govern expected Bayes generalization error and WAIC penalties, respectively, but cannot fully distinguish posterior structures. To track posterior changes, we raise one observation's likelihood weight from zero to one, linking SLT to Fisher geometry and stochastic thermodynamics. For standard normal data, a Gaussian mixture and a product model share $\lambda$, $\nu$ and pole multiplicity, yet their fluctuation--dissipation ratios approach one from opposite sides. In the mixture, a shared sign constraint and likelihood variation at fixed mean yield a positive correction of order $(\sqrt{n}\log n)^{-1}$. The product model's correction is asymptotic to $-1/n$, as in regular Gaussian location models. We find a negative $1/\log n$ volume term in both expected WAIC penalti
    
[^57]: 垂直联邦数据中的双稳健因果推断

    Doubly Robust Causal Inference in Vertically Federated Data

    [https://arxiv.org/abs/2612.41791](https://arxiv.org/abs/2612.41791)

    该论文提出了一种垂直联邦数据下估计平均处理效应的双稳健框架，通过仅传输一次客户端级Gram矩阵来避免传输详细协变量数据，其联邦估计过程与经典AIPW估计量求解相同的估计方程，并在温和条件下保持双稳健性与有效性。

    

    在垂直联邦数据中估计因果处理效应具有挑战性，因为混杂因素分布在多个参与方中，而各方收集的特征各不相同。尽管大多数垂直联邦学习方法专注于预测任务，但因果推断方法及其统计保证仍未得到充分发展。我们提出了一个双稳健框架，用于在此场景下估计平均处理效应（ATE）。该框架使用线性核逻辑回归估计倾向得分，使用线性核岭回归估计结果模型，二者均基于仅传输一次的客户端级Gram矩阵进行计算，因此无需传输详细的协变量数据。该联邦过程求解的估计方程与经典的增强逆概率加权（AIPW）估计量相同。在标准识别假设和温和的正则性条件下，滋扰估计量具有一致性，从而得到一个保持双稳健性的有效估计量。

    arXiv:2612.41791v1 Announce Type: new  Abstract: Estimating causal treatment effects in vertically federated data is challenging because confounders are distributed across multiple parties, each collecting different features. While most vertical federated learning methods focus on prediction, causal inference approaches and their statistical guarantees remain underdeveloped. We propose a doubly robust framework for estimating the average treatment effect (ATE) in this setting. It uses linear-kernel logistic regression for propensity scores and linear-kernel ridge regression for outcomes, computed from client-level Gram matrices sent once, so detailed covariate data are not transferred. The federated procedure solves the same estimating equations as the classical Augmented Inverse Propensity Weighted (AIPW) estimator. Under standard identification assumptions and mild regularity conditions, the nuisance estimators are consistent, yielding an efficient estimator that preserves double rob
    
[^58]: 在最小假设下具有线性维度依赖的二阶扩散采样

    Second Order Diffusion Sampling with Linear Dimension Dependence under Minimal Assumptions

    [https://arxiv.org/abs/2612.41754](https://arxiv.org/abs/2612.41754)

    该论文提出了一种新的ODE离散化方案，在最小的得分函数假设下实现二阶扩散采样，在对目标精度的依赖改进至 $1/\sqrt{\varepsilon}$ 的同时保持线性的维度依赖。

    

    近期，人们越来越关注针对扩散模型的精细化离散化方案，以改善其对目标精度的依赖性。近期工作采用的一个有趣方向是将生成步骤（SDE）表示为确定性步骤（ODE）与随机步骤（沿加噪方向）的复合，并利用文献中已有的针对ODE的高效离散化方案。最近的一项工作采用中点离散化并对输出进行裁剪（从而只需在加噪过程满足 $L^2$ 精确得分假设的条件下工作）来近似该ODE的二阶校正，最终将对目标精度 $\varepsilon$ 的依赖性改进至 $1/\sqrt{\varepsilon}$，但其代价是将线性维度依赖性折衷为 $d^{1.25}$。在本工作中，我们为该ODE步骤提出了一种替代性的离散化方案，该方案用于估计二阶……（原文摘要在此处截断）

    arXiv:2612.41754v1 Announce Type: cross  Abstract: Recently, there has been an increasing attention towards sophisticated discretization schemes for diffusion models to improve the dependence on target accuracy. One interesting direction that has been adapted by recent works is writing the generation step (SDE) as a composition of deterministic step (ODE) and stochastic (along the noising direction) step and exploit the efficient discretization schemes that exist in the literatue for the ODEs. A recent work used midpoint discretization along with clipping the output (to work just under $L^2$ accurate score assumption on the noising process) to approximate the second order correction for this ODE and ended up improving the dependence on target accuracy $\varepsilon$ to $\frac{1}{\sqrt{\varepsilon}}$, however ended up trading off the linear dimension dependence to $d^{1.25}$. In this work, we propose an alternative discretization scheme for this ODE step which estimates the second order 
    
[^59]: 类别混合模型中潜在参数恢复的几何学

    The Geometry of Latent Recovery in Categorical Admixture Models

    [https://arxiv.org/abs/2612.41741](https://arxiv.org/abs/2612.41741)

    该论文通过对狄利克雷均值变换的微分分析，证明了类别混合模型中每篇文档 $2K$ 个观测值是主题向量与狄利克雷参数联合可辨识的充要条件，并推导了文档分布差异与潜在参数恢复误差之间的逆不等式。

    

    类别混合模型以潜在狄利克雷分配（Latent Dirichlet Allocation）为典型代表，通过共享的主题分布和文档特定的混合比例来刻画离散观测数据。当主题向量彼此接近时，恢复底层潜在参数变得越来越困难，因为相应的主题会生成越来越相似的词分布。受这一挑战的启发，我们研究了主题分离度、文档长度以及独立文档数量如何共同决定类别混合模型中潜在参数的恢复。通过对狄利克雷均值变换进行微分，我们证明了在一般情况下，每篇文档 $2K$ 个观测值是主题向量与狄利克雷参数联合可辨识性的充分必要条件，其中 $K$ 表示主题数量。随后，我们推导了将文档分布之间的差异与参数恢复误差相关联的逆不等式（摘要在此处截断）

    arXiv:2612.41741v1 Announce Type: cross  Abstract: Categorical Admixture models, with Latent Dirichlet Allocation as a prominent example, characterize discrete observations through shared topic distributions and document-specific mixing proportions. As topic vectors approach one another, recovering the underlying latent parameters becomes increasingly difficult because the corresponding topics generate increasingly similar word distributions. Motivated by this challenge, we investigate how topic separation, document length, and the number of independent documents jointly govern latent parameter recovery in Categorical Admixture models. By differentiating the Dirichlet mean transform, we establish that $2K$ observations per document are necessary and sufficient, in general, for joint identifiability of the topic vectors and Dirichlet parameters, where $K$ denotes the number of topics. We then derive inverse inequalities relating discrepancies between document distributions to errors in 
    
[^60]: 用于子组保形预测的稳健经验贝叶斯方法

    Robust Empirical Bayes for Subgroup Conformal Prediction

    [https://arxiv.org/abs/2612.41729](https://arxiv.org/abs/2612.41729)

    本文提出了一种稳健经验贝叶斯保形预测方法，通过根据源子组与目标子组的一致性动态调整信息借入权重，在保证目标子组有限样本覆盖率的同时有效缩短预测区间。

    

    当一个子组内的校准数据样本量有限时，其对应的保形预测区间可能会较宽。此时从其他子组借入信息可能是有益的。然而，如果源子组与目标子组并不一致，这些改进可能会消失甚至产生相反效果。在本文中，我们提出了一种新颖的稳健经验贝叶斯保形方法（Subgroup-REB），并以普通经验贝叶斯方法（Subgroup-EB）作为基线。我们基于源子组估计先验参数，当源子组与目标子组存在冲突时降低信息借入的权重。在校准数据和测试数据在给定训练数据与源数据的条件下可交换时，可以保证目标子组内的有限样本覆盖率。此外，当源子组均值足够准确时，我们建立了期望预测集长度在有限样本下缩短的充分条件。在正则性条件下，

    arXiv:2612.41729v1 Announce Type: cross  Abstract: When the sample size of the calibration data is limited within a subgroup, its corresponding conformal prediction intervals can be wide. Borrowing information from other subgroups can be useful. However, if the source subgroups are not consistent with the target subgroup, these improvements may disappear or even reverse. In this paper, we propose a novel robust empirical Bayes conformal procedure (Subgroup-REB), with ordinary empirical Bayes (Subgroup-EB) as the baseline. We estimate prior parameters based on source subgroups, and reduce the borrowing weight if the source conflicts with the target. Finite-sample coverage is guaranteed within the target subgroup if the calibration and test observations are exchangeable given the training and source data. Furthermore, we establish sufficient conditions for finite-sample reductions in expected prediction-set length when source means are sufficiently accurate. Under regularity conditions, 
    
[^61]: 扩散网络必须将其输入放大多少？噪声预测与干净数据预测的界限与测量

    How Much Must a Diffusion Network Amplify Its Input? Bounds and Measurements for Noise and Clean-Data Prediction

    [https://arxiv.org/abs/2612.41725](https://arxiv.org/abs/2612.41725)

    该论文从理论上证明：在数据几乎不变的像素处，预测噪声的扩散网络必须将输入变化放大约为噪声水平的倒数，而预测干净数据的网络平均无需放大，且该界限对任意有限协方差的数据分布均成立，为预测目标选择问题提供了不依赖特定数据或网络模型的普适解释。

    

    扩散模型的训练目标是预测添加到数据中的噪声、干净数据，或两者的某种组合。这些预测目标可以通过固定公式相互转换，但在实践中选择哪一种却很重要。现有关于其重要原因的分析依赖于特定的数据或网络模型。噪声定义为有噪输入与干净数据之差除以噪声水平。我们证明，在数据几乎不发生变化的地方（例如背景像素），预测噪声的网络必须将其输入的变化放大约为噪声水平的倒数；而预测干净数据的网络平均而言不需要任何放大，因为转换公式已经完成了这一除法运算。这两个结论对任何具有有限协方差的数据分布均成立。如果噪声预测器只提供了这种放大的一部分比例，那么它在该像素处的平方误差至少等于缺失比例的平方。在采用噪声预测时，我们的U-Net达到了……

    arXiv:2612.41725v1 Announce Type: new  Abstract: Diffusion models are trained to predict the noise added to the data, the clean data, or a combination of the two. These targets are interconvertible by a fixed formula, yet the choice matters in practice. Existing analyses of why it matters rely on specific data or network models. The noise is the difference between the noisy input and the clean data, divided by the noise level. We prove that, where the data hardly vary, as at background pixels, a network that predicts the noise must amplify changes of its input by about the inverse of the noise level. A network that predicts the clean data needs, on average, no amplification, because the conversion formula performs the division. Both results hold for every data distribution with finite covariance. If a noise predictor supplies only a fraction of this amplification, its squared error at such a pixel is at least the square of the missing fraction. With noise prediction, our U-Nets attain 
    
[^62]: PhyloBandits：具有动作相关支持的上下文老虎机方法，用于证据自适应的系统发育推断

    PhyloBandits: Contextual Bandits with Action-Dependent Support for Evidence-Adaptive Phylogenetic Inference

    [https://arxiv.org/abs/2612.41627](https://arxiv.org/abs/2612.41627)

    提出 PhyloBandits，将证据自适应系统发育推断形式化为具有动作相关支持的上下文老虎机（CB-ADS）问题，通过将路线价值分解为可支持论断比例与准确性两个不确定性感知因素，在成本约束下用乐观规则选择最优推断路线。

    

    许多科学系统在做出预测之前，必须先选择要获取何种证据。大多数上下文老虎机和工具路由方法通过统一的任务级奖励来比较候选动作，但当某个动作会改变哪些预测是有效的时候，这种方式并不足够。在证据自适应的系统发育学中，一条推断路线不仅决定了成本和准确性，还决定了哪些进化论断在科学上是可支持的。我们将这一场景形式化为具有动作相关支持的上下文老虎机，并提出了 PhyloBandits，一种成本感知的乐观老虎机方法。PhyloBandits 将路线价值分解为该路线可支持的目标论断的比例，以及它对这些论断的准确性。两个具有不确定性感知的预测头从观测到的案例特征和冻结的语言模型路线先验中估计这两个因素，并通过乐观的指数乘积规则在成本约束下选择可行的路线。在显式乐观性假设下……

    arXiv:2612.41627v1 Announce Type: new  Abstract: Many scientific systems must choose what evidence to acquire before making a prediction. Most contextual-bandit and tool-routing methods compare candidate actions through a common task-level reward, which is insufficient when an action changes what can be validly predicted. In evidence-adaptive phylogenetics, an inference route determines not only cost and accuracy, but also which evolutionary claims are scientifically supportable. We formalize this setting as contextual bandits with action-dependent support (CB-ADS) and introduce PhyloBandits, a cost-aware optimistic bandit method. PhyloBandits factorizes route value into the fraction of target claims a route can support and its accuracy on those claims. Two uncertainty-aware heads estimate these factors from observed case features and frozen language-model route priors, and an optimistic exponent-product rule selects a feasible route under cost constraints. Under explicit optimism assu
    
[^63]: 更快的嵌套交叉验证

    Faster Nested Cross-Validation

    [https://arxiv.org/abs/2612.41602](https://arxiv.org/abs/2612.41602)

    论文揭示了一个简单却鲜为人知的事实——在V折交叉验证内部运行(V-1)折交叉验证时，两个循环可复用相同的折从而使拟合量减半，并进一步提出基于Steiner系统的交叉验证方案，允许更少的内部折数同时仍能重用拟合，且统计性能损失通常很小。

    

    嵌套交叉验证（CV）和交叉验证交叉拟合在估计泛化误差以及基于预测模型进行统计推断方面极为流行。大多数嵌套交叉验证的实现方式是将来自外层交叉验证循环的“样本内”数据随机分割为内层交叉验证循环的折，因为这样可以使用相同的代码。在本文中，我们提请注意一个简单但显然在很大程度上鲜为人知的事实：如果在V折交叉验证内部运行(V-1)折交叉验证，那么相同的折可以同时用于两个循环，这将所需的拟合量减半。我们还对该思想进行了推广：我们提出了一种基于Steiner系统的交叉验证方案，允许使用少于V-1个内部折的同时仍然能够重用拟合。通过理论和模拟，我们表明这样做带来的统计上的负面影响通常很小。据我们所知，目前没有主流软件包，也很少有应用或模拟代码利用了这一技巧。

    arXiv:2612.41602v1 Announce Type: cross  Abstract: Nested cross-validation (CV) and cross-validated cross-fitting are extremely popular for estimating generalization error and performing statistical inference based on predictive models. Most implementations of nested CV randomly split the "in-sample" data from the outer CV loop into folds for the inner CV loop, since this allows for use of the same code. In this paper we draw attention to a simple, but apparently largely unknown, fact: if one runs $(V-1)$-fold CV inside of $V$-fold CV, the same folds can be used for both loops, which halves the amount of fitting required. We also generalize the idea: we propose a Steiner system cross-validation scheme that allows for fewer than $V-1$ internal folds while still reusing fits. Using theory and simulation, we show that any statistical downside to doing this is usually small. To our knowledge, no major software package and very little application or simulation code takes advantage of this t
    
[^64]: 潜在连续时间马尔可夫链的无模拟变分推断

    Simulation-Free Variational Inference for Latent Continuous-Time Markov Chains

    [https://arxiv.org/abs/2612.41583](https://arxiv.org/abs/2612.41583)

    提出CTMC Matching——一种无模拟的变分推断方法，通过直接参数化后验时间边缘分布并利用KL最优路径测度的显式指数倾斜结构，实现对潜在连续时间马尔可夫链的高效端到端学习。

    

    潜连续时间马尔可夫链（CTMC）是系统生物学、流行病学和空间统计学中广泛使用的一类模型，但从含噪观测中学习这类模型需要对未观测到的连续时间动态进行推断，在大状态空间下计算代价可能高得难以承受。我们提出了CTMC Matching，一种面向潜在CTMC的无模拟变分推断方法，它直接对后验的时间边缘分布进行参数化。给定一条边缘分布曲线，实现这些边缘的KL最优路径测度具有显式结构：其转移速率是先验速率被一个势函数指数倾斜的结果，而该势函数通过求解一个凹的对偶问题得到。我们证明这一投影是精确的：在精确的平滑边缘分布处，该方法能够恢复出平滑后验。我们进一步开发了高效的算法，将这一内层优化与变分后验（通过神经网络摊销）和模型参数的端到端学习相结合。

    arXiv:2612.41583v1 Announce Type: cross  Abstract: Latent continuous-time Markov chains (CTMCs) are a widely-used model class in systems biology, epidemiology, and spatial statistics, but learning them from noisy observations requires inference over unobserved continuous-time dynamics and can become prohibitively expensive in large state spaces. We introduce CTMC Matching, a simulation-free variational inference method for latent CTMCs that directly parameterizes the posterior's time marginals. Given a marginal curve, the KL-optimal path measure realizing those marginals has an explicit structure: its transition rates are an exponential tilt of the prior rates by a potential that solves a concave dual problem. We prove that this projection is exact: at the exact smoothing marginals it recovers the smoothing posterior. We develop efficient algorithms that couple this inner optimization with end-to-end learning of both the variational posterior, amortized with a neural network, and the m
    
[^65]: 测量非二元评分的校准

    Measuring the calibration of non-binary ratings

    [https://arxiv.org/abs/2612.41565](https://arxiv.org/abs/2612.41565)

    本文的核心贡献是证明原本为二元评分置信度校准评估开发的累积统计方法，可以扩展应用于评估非二元评分（如李克特量表和连续评分区间）的置信度校准。

    

    许多评分或评级系统允许使用不局限于二元评级的0和1的取值。例如，李克特量表（整数值）和连续区间都是常见的评分量表。同样，大语言模型（LLM）的响应与真实标准答案之间的散度或相似性通常也会产生连续区间上的结果，而不仅限于0和1。在经典的“校准”概念中，将评分限制为仅0和1是标准做法，因此这些概念显然需要一些扩展，才能处理评分不一定是二元的众多应用场景。校准涉及对评分置信度的估计，例如像LLM这样的机器学习模型可以轻松提供这类置信度。事实证明，为评估二元评分置信水平校准而开发的累积统计方法，可以扩展到评估这种非二元评分置信度的校准。在二元情况下，x%的置信度（其中……（原文摘要至此被截断）

    arXiv:2612.41565v1 Announce Type: cross  Abstract: Many systems of ratings or gradings allow values other than only the 0 and 1 of binary ratings. Likert scales (integer values) and continuous ranges are common scales for ratings, for example. The divergence or similarity between responses from a large language model (LLM) and the ground truth typically yields results on a continuous range, not limited to 0 and 1, too. Limiting ratings to only 0 and 1 is standard in classical conceptions of "calibration," so they clearly require some extensions to handle the many applications in which ratings are not necessarily binary. Calibration involves estimates of confidence in the ratings, such as those that a machine-learned model like an LLM can easily provide. Cumulative statistics developed for assessing the calibration of confidence levels for binary ratings turn out to extend to assessing the calibration of confidence in such non-binary ratings. In the binary case, a confidence of x% (wher
    
[^66]: JETO：面向异质性处理效应分析的处理分配与结果联合估计

    JETO: Joint Estimation of Treatment Assignment and Outcomes for Heterogeneous Treatment Effect Analysis

    [https://arxiv.org/abs/2612.41513](https://arxiv.org/abs/2612.41513)

    JETO 通过条件流匹配学习处理分配与结果的联合条件分布，仅用单一模型即可同时获得处理效应估计、特定处理均值、倾向得分和条件结果密度，并在多个基准上取得最低的平均相对 PEHE。

    

    异质性处理效应估计旨在刻画处理效应如何在具有不同协变量的个体之间变化，尽管每个单位只能观察到一种潜在结果。经典方法主要针对条件平均处理效应，提供处理效益的点估计。对 p(Y | X,W) 的生成建模将这一视角扩展到特定处理的结果分布，但将处理分配机制排除在生成目标之外，且未显式捕捉倾向得分与结果之间共享的结构。我们提出 JETO，它利用条件流匹配学习联合条件分布 p(Y,W | X)，从单一模型中同时提供处理效应估计、特定处理均值、倾向得分和条件结果密度。在六个合成与半合成基准测试中，JETO 在四个数据集上取得了最低的平均相对 PEHE。

    arXiv:2612.41513v1 Announce Type: new  Abstract: Heterogeneous treatment effect estimation seeks to characterize how the effect of a treatment varies across individuals with different covariates, despite only one potential outcome being observed for each unit. Classical methods primarily target the conditional average treatment effect, providing a point estimate of treatment benefit. Generative modeling of p(Y | X,W) extends this view to treatment- specific outcome distributions, but leaves the treatment assignment mechanism outside the generative target and does not explicitly capture structure shared between propensity and outcomes. We propose JETO, which learns the joint conditional distribution p(Y,W | X) with conditional Flow Matching, providing a treatment effect estimate, treatment-specific means, propensity scores, and conditional outcome densities from a single model. Across six synthetic and semi-synthetic benchmarks, JETO achieves the lowest mean relative PEHE on four datase
    
[^67]: 针对存在缺失结局的随机试验的文本辅助共形因果推断

    Text-assisted conformal causal inference for randomized trials with missing outcomes

    [https://arxiv.org/abs/2612.41200](https://arxiv.org/abs/2612.41200)

    该论文提出了一个文本辅助的共形因果推断框架，利用文本嵌入或大语言模型预测，为存在缺失结局的随机试验中的个体处理效应构建具有有限样本覆盖保证的预测区间。

    

    非结构化文本在随机试验中日益普遍可得，但在标准分析中却很少被使用，主要原因是它无法直接纳入传统的回归模型。受Brighten研究（该研究收集了关于研究动机的基线文本）的启发，我们开发了一个共形因果推断框架，利用文本协变量为存在缺失结局的随机试验中的个体处理效应构建预测区间。文本信息通过嵌入或基于大语言模型的预测被纳入，并用于改进结局模型和结局缺失模型的建模。我们提出了两种算法：一种针对具有已观测处理和结局信息的个体，另一种针对仅具有基线协变量的个体。在随机缺失的假设下，我们推导了考虑逆概率权重估计的有限样本边际覆盖界，对于第二种算法……

    arXiv:2612.41200v1 Announce Type: cross  Abstract: Unstructured text is increasingly available in randomized trials but is rarely used in standard analyses, largely because it cannot be directly incorporated into conventional regression models. Motivated by the Brighten Study, which collected baseline text on study motivations, we develop a conformal causal inference framework that leverages text covariates to construct prediction intervals for individual treatment effects in randomized trials with missing outcomes. Text information is incorporated through embeddings or large-language-model-based predictions and is used to improve outcome and outcome missingness modeling. We propose two algorithms: one for individuals with observed treatment and outcome information, and one for individuals with baseline covariates only. Under missingness at random, we derive finite-sample marginal coverage bounds that account for estimation of inverse probability weights and, for the second algorithm, 
    
[^68]: 多层MCMC的估计器感知残差输运耦合

    Estimator-Aware Residual Transport Couplings for Multilevel MCMC

    [https://arxiv.org/abs/2612.40816](https://arxiv.org/abs/2612.40816)

    该论文提出面向多层MCMC的估计器感知残差输运耦合方法，基于离散化尺度残差微分同胚推导出KL/χ²散度与IMH/SNIS方差的领先阶展开，揭示分布拟合与估计器方差服从不同规律，并证明SNIS与加性Stein控制变量在一阶意义上等价，从而在相邻层级差异较大时仍保持耦合稳健性。

    

    多层马尔可夫链蒙特卡洛（ML-MCMC）通过耦合相邻层级的后验分布 $\pi_{\ell-1}$ 与 $\pi_\ell$ 来加速跨昂贵似然层次结构的贝叶斯推断，但当相邻层级差异较大时，经典耦合方法会退化。我们分析了在嵌套空间 $\mathbb{R}^{d_\ell}$ 上、以网格尺度 $\varepsilon_\ell = h_\ell^s$ 缩放的残差微分同胚 $T_\ell = \mathrm{Id} + \varepsilon_\ell g$，推导了 Kullback–Leibler（KL）散度与 Pearson $\chi^2$ 散度，以及独立 Metropolis–Hastings（IMH）和自归一化重要性采样（SNIS）方差的领先阶展开。分布拟合与估计器方差遵循不同的规律：对于 SNIS，领先阶影响函数通过一个作用于中心化观测量与 $g$ 乘积的粗网格 Stein 算子来移动恒等估计器，从而与加性 Stein 控制变量建立了一阶等价性，并同时给出构造性的 $O(\varepsilon\ldots$（原文摘要在此处截断）

    arXiv:2612.40816v1 Announce Type: cross  Abstract: Multilevel Markov chain Monte Carlo (ML-MCMC) accelerates Bayesian inference across expensive likelihood hierarchies by coupling consecutive posteriors $\pi_{\ell-1}$ and $\pi_\ell$, yet classical couplings degrade when adjacent levels separate. We analyze discretization-scaled residual diffeomorphisms $T_\ell = \Id + \varepsilon_\ell g$ with mesh scale $\varepsilon_\ell = h_\ell^s$ on nested spaces $\R^{d_\ell}$, deriving leading-order expansions for Kullback--Leibler (KL) and Pearson $\chi^2$ divergences alongside independent Metropolis--Hastings (IMH) and self-normalized importance sampling (SNIS) variances. Distributional fit and estimator variance obey distinct laws: for SNIS, the leading-order influence function shifts the identity estimator by a coarse Stein operator applied to the centered observable times $g$, establishing first-order equivalence with additive Stein control variates while yielding both constructive $O(\varepsi
    
[^69]: 面向时空预测的梯度提升决策树边际的有向核回归

    Directed Kernel Regression of Gradient Boosted Decision Tree Margins for Spatiotemporal Forecasting

    [https://arxiv.org/abs/2612.40352](https://arxiv.org/abs/2612.40352)

    提出KERMIT-Boost，通过对XGBoost的决策树边际施加有向核加权局部线性回归（结合对称空间核与非对称时间核），使梯度提升模型能够利用时空邻近观测信息进行时空预测。

    

    arXiv:2612.40352v1 公告类型： new 摘要： 梯度提升决策树（GBDT）在表格数据上表现优异，但通常假设观测值相互独立，且数据中的任何潜在结构都会被特征所捕获。然而，这种假设在时空情境中往往是不充分的，因为它忽略了空间和时间上邻近观测值所包含的预测信息。我们提出了核边际信息树（KERMIT-Boost），这是极端梯度提升（XGBoost）的一种时空适配版本。KERMIT-Boost 对早期邻近观测值的边际应用核加权局部线性回归，以生成具有时空信息的边际估计。该方法将对称的空间核与非对称的时间核相结合，使得只有过去的观测值才会对每次预测产生贡献。在实际应用中，核函数可以根据具体情境进行互换。过去邻域的贡献通过基于有效样本量的可信度比率进行调整。

    arXiv:2612.40352v1 Announce Type: new  Abstract: Gradient Boosted Decision Trees (GBDTs) perform strongly on tabular data but typically assume that observations are independent and any latent structure in the data will be captured by the features. However, this is often inadequate in spatiotemporal contexts since it overlooks predictive information contained in nearby observations in space and time. We propose KERnel Margin Informed Trees (KERMIT-Boost), a spatiotemporal adaptation of Extreme Gradient Boosting (XGBoost). KERMIT-Boost applies kernel weighted local linear regression to the margins of earlier neighbouring observations to produce spatiotemporally informed margin estimates. A symmetric spatial kernel is combined with an asymmetric temporal kernel so that only past observations contribute to each prediction. In practice, the kernels can be interchanged depending on the context. The contribution of the past neighbourhood is adjusted by a credibility ratio based on effective k
    
[^70]: AI应该标注哪些观测？面向最优统计推断的最优查询策略

    Which Observations Should AI Label? Optimal Query Strategy for Optimal Statistical Inference

    [https://arxiv.org/abs/2612.39758](https://arxiv.org/abs/2612.39758)

    本文提出了一个统一框架，证明了对查询所得AI合成标签的最优利用方式可达到半参数效率界，并推导出形如注水法则的最优查询策略——在有限预算下优先查询合成标签信息量最大的观测单元。

    

    当金标准标签稀缺时，由AI模型生成的合成标签被越来越多地用于增强统计推断。然而，大规模获取合成标签可能成本过高或耗时过长，尤其是当未标注数据池非常庞大、且标签生成涉及处理图像或文本等非结构化数据时。如何在有限的查询预算下做到最优——即查询哪些单元以及如何使用由此获得的合成标签——在很大程度上仍未被探索。本文提出了一个有理论依据的框架来回答这两个问题。对于任何预先指定的查询策略，我们首先推导出用查询到的合成标签增强金标准标签的最优方式，并证明其达到了半参数效率界。随后我们推导出最优查询策略，其形式为一个注水法则，优先查询那些合成标签最具信息量的单元。

    arXiv:2612.39758v1 Announce Type: cross  Abstract: Synthetic labels generated by AI models are increasingly used to enhance statistical inference when gold-standard labels are scarce. However, obtaining synthetic labels at scale can be prohibitively expensive or time-consuming, especially when the unlabeled pool is massive and the label generation involves processing unstructured data such as images or texts. How to make the best use of a limited query budget, namely which units to query and how to use the resulting synthetic labels, remains largely unexplored. In this paper, we propose a principled framework that answers both questions. For any prespecified query strategy, we first derive the optimal way to augment the gold-standard labels with the queried synthetic ones, and show that it achieves the semiparametric efficiency bound. We then derive the optimal query strategy, which takes the form of a water-filling rule that prioritizes units whose synthetic labels are most informativ
    
[^71]: 基于STARS的可扩展多目标跟踪：一种结构化跨维Rao-Blackwellised吉布斯采样器

    Scalable Multi-object Tracking with STARS: A Structured Trans-dimensional Rao-Blackwellised Gibbs Sampler

    [https://arxiv.org/abs/2612.36289](https://arxiv.org/abs/2612.36289)

    本文提出STARS——一种结构化跨维Rao-Blackwellised吉布斯采样器，通过将RJMCMC嵌入序贯分块吉布斯采样并在降维条件空间中解耦目标数量变化与状态估计的强依赖，实现了无需预设最大目标数的可扩展多目标检测与跟踪。

    

    本文提出了STARS，一种结构化跨维Rao-Blackwellised吉布斯采样器，用于在非齐次泊松过程量测模型下对杂波环境中的多目标进行联合检测与跟踪。我们直接在可变维度的状态空间中表述多目标跟踪问题，并对目标数量、运动学状态、空间范围以及数据关联进行贝叶斯推断，而无需预先指定最大目标数。STARS将可逆跳马尔可夫链蒙特卡洛（RJMCMC）移动嵌入到序贯分块吉布斯采样器中，并将RJMCMC限制在降维后的条件空间内，以实现更有效的跨维探索。特别是，它有别于标准RJMCMC，通过将目标基数变化与状态估计之间的强依赖关系解耦为更易于处理的条件更新。此外，通过基于问题信息的提议分布以及对被拒绝RJMCMC移动的提前终止，计算效率得到了进一步提升……

    arXiv:2612.36289v1 Announce Type: cross  Abstract: This paper proposes STARS, a structured trans-dimensional Rao-Blackwellised Gibbs sampler for joint multi-object detection and tracking in clutter under a non-homogeneous Poisson process measurement model. We formulate multi-object tracking directly in a variable-dimensional state space and perform Bayesian inference over object number, kinematic states, extents, and data associations without pre-specifying a maximum object count. STARS embeds reversible jump Markov chain Monte Carlo (RJMCMC) moves within a sequential blocked Gibbs sampler that restricts RJMCMC to a reduced conditional space for more effective trans-dimensional exploration. In particular, it departs from standard RJMCMC by decoupling the strong dependencies between cardinality changes and state estimation into more tractable conditional updates. Computational efficiency is further enhanced by problem-informed proposals and early termination of rejected RJMCMC moves, an
    
[^72]: 面向非配对单细胞时空动力学的可识别反馈控制潜在流

    Identifiable Feedback-Controlled Latent Flow for Unpaired Single-cell Spatio-Temporal Dynamics

    [https://arxiv.org/abs/2612.35877](https://arxiv.org/abs/2612.35877)

    该论文提出scIFLF生成框架，通过物理启发的结构先验将潜在流分解为发育漂移与功能吸引子反馈，并证明基因调控雅可比矩阵具有唯一可识别性，从而能够从非配对空间转录组快照中可靠地发现基因调控机制。

    

    从非配对、横断面的空间转录组快照中重建组织发育背后的基因调控动力学，是单细胞生物学中的一个重大挑战。尽管近期的最优传输和基于流的方法在轨迹插值方面取得了进展，但其无约束的潜在动力学缺乏可识别性，阻碍了对潜在调控机制的可靠发现。为解决这一问题，我们提出了单细胞可识别反馈控制潜在流，这是一个生成式框架，引入了物理启发的结构先验，将潜在流分解为宏观的发育漂移和朝向功能吸引子的恢复性反馈。至关重要的是，基因调控雅可比矩阵被证明是唯一可识别的，且对潜在歧义保持不变，从而能够直接从学习到的流中有原则地发现基因调控关系。该框架通过多模态神经常微分方程实现……

    arXiv:2612.35877v1 Announce Type: cross  Abstract: Reconstructing the gene regulatory dynamics underlying tissue development from unpaired, cross-sectional spatial transcriptomic snapshots poses a significant challenge in single-cell biology. While recent optimal transport and flow-based methods have advanced trajectory interpolation, their unconstrained latent dynamics lack identifiability, hindering reliable discovery of the underlying regulatory mechanisms. To address this, we propose single-cell Identifiable Feedback-controlled Latent Flow (scIFLF), a generative framework that introduces a physics-inspired structural prior that decomposes the latent flow into a macroscopic developmental drift and a restorative feedback toward functional attractors. Crucially, the gene-regulatory Jacobian is shown to be uniquely identifiable, invariant to the latent ambiguity, enabling principled discovery of gene regulations directly from the learned flow. Implemented with a multimodal Neural ODE, 
    
[^73]: 用于评估大语言模型作为合成参与者的贝叶斯框架

    A Bayesian Framework for Evaluating Large Language Models as Synthetic Participants

    [https://arxiv.org/abs/2612.35815](https://arxiv.org/abs/2612.35815)

    该论文提出了一个结合生成式认知模型、摊销贝叶斯推断和自适应实验设计的贝叶斯测量框架，用于评估大语言模型作为合成参与者的可靠性、人类相似性与跨任务一致性，发现LLM响应虽更可预测但缺乏人类偏好的多样性，且自适应查询可减少50-75%的试验次数。

    

    使用大语言模型（LLM）作为合成参与者的一个核心挑战是确定其响应能够支持哪些推断。我们引入了一个通用的测量框架，该框架结合了生成式认知模型、摊销贝叶斯推断和自适应实验设计，能够高效评估可靠性、推断偏好的人类相似性以及跨任务一致性。通过比较924名人类和五个大语言模型对风险性奖励和延迟奖励的估值，我们发现合成响应更具可预测性，但在风险态度上表现出明显更低的方差，且时间折扣要浅得多。角色设定提示能够改变典型偏好，但几乎无法恢复在人类中观察到的多样性。提供跨任务响应历史对于恢复人类中风险容忍度与耐心之间的关联也几乎没有帮助。最后，自适应查询能够以减少50-75%的试验次数实现较低的估计误差。

    arXiv:2612.35815v1 Announce Type: cross  Abstract: A central challenge in using large language models (LLMs) as synthetic participants is determining which inferences their responses can support. We introduce a general measurement framework that combines generative cognitive models, amortized Bayesian inference, and adaptive experimental design. It enables efficient assessment of reliability, human-likeness of inferred preferences, and cross-task consistency. Comparing valuations of risky and delayed rewards in 924 humans and five LLMs, we find that synthetic responses are more predictable, but exhibit markedly lower variance in risk attitudes and much shallower temporal discounting. Profile prompting shifts typical preferences but recovers little of the diversity observed in humans. Providing cross-task response histories does little to recover the human association between risk tolerance and patience. Finally, adaptive querying achieves low estimation error with 50-75% fewer trials. 
    
[^74]: 模型何时应该自适应？基于翻转集的校准逐点增益

    When Should Models Adapt? Calibrated Point-wise Gains from the Flip Set

    [https://arxiv.org/abs/2612.34865](https://arxiv.org/abs/2612.34865)

    提出CAG-Nest方法，通过从带标签偏移域学习更新翻转中“纠正与错误”的划分，并利用共形预测对逐域部署决策进行校准，保证在至多α比例的新域上不劣于已部署模型，从而解决测试时自适应“何时该用、在哪些点上用”的部署决策问题。

    

    测试时自适应（TTA）平均而言有帮助，但往往会造成损害：如果总是应用，已发表的TTA方法在多达92%的损坏域上会降低准确率，而且在没有目标标签的情况下，没有人能判断何时会出现这种情况。我们研究部署决策本身：是否应该在这批数据上使用无标签更新？应该在哪些点上使用？一次更新只在它的翻转集（flip set）——即它与已部署模型不一致之处——上改变预测；翻转集是可以观测到的，未知的只是这些翻转如何划分为纠正与错误。CAG-Nest从带标签的偏移域中学习这种划分，只对预期为纠正的翻转应用更新，并通过域上的共形预测（conformal prediction）来校准部署决策，从而在校准域与部署域满足可交换性的条件下，无论学习到的划分如何，它在至多α比例的新域上表现不劣于已部署模型。在CIFAR-10-C、CIFAR-100-C和ImageNet-C上，使用十种TTA方法或九种学习率，CAG-Nes...

    arXiv:2612.34865v1 Announce Type: new  Abstract: Test-time adaptation (TTA) helps on average but often hurts: applied always, published TTA methods lower accuracy on up to 92% of corruption domains, and without target labels nobody can tell when. We study the deployment decision itself: should a label-free update be used on this batch, and on which points? An update changes predictions only on its flip set, where it disagrees with the deployed model; the flip set is observed, only how its flips split into corrections and errors is not. CAG-Nest learns this split from labelled shift domains, applies an update only to flips expected to be corrections, and calibrates the decision by conformal prediction over domains, so that, under exchangeability of calibration and deployment domains, it is worse than the deployed model on at most an $\alpha$ fraction of new domains, whatever the learned split. On CIFAR-10-C, CIFAR-100-C and ImageNet-C with ten TTA methods or nine learning rates, CAG-Nes
    
[^75]: 从扩散分数恢复度量图拓扑的尖锐分辨率极限

    Sharp Resolution Limits for Recovering Metric Graph Topology from Diffusion Scores

    [https://arxiv.org/abs/2612.34206](https://arxiv.org/abs/2612.34206)

    本文刻画了扩散分数唯一确定度量图拓扑的临界学习精度阈值——在幂律噪声调度下按 $C_a \rho^{a+1}$ 缩放且与维度无关，并通过加权 Jensen-Shannon 热流恒等式推导出匹配的上下界。

    

    一个扩散分数可以在平均去噪误差很低的情况下，却遗漏将整个图连接在一起的短连接器。那么，分数需要学习得多精确才能保持全局拓扑结构？对于正则嵌入的度量图，我们刻画了一个临界总体超额风险，低于该阈值时分数能够唯一地确定拓扑。在指数为 $a \ge 0$ 的归一化幂律噪声调度下，该阈值以 $C_a \rho^{a+1}$ 的方式缩放，且常数与维度无关。在特征尺度 $\rho$ 处，该速率结合了特征的概率质量与噪声调度在 $\rho$ 附近分配的权重。我们从一个单一的加权 Jensen-Shannon 热流恒等式推导出匹配的上下界。矩匹配的图例说明了不同的拓扑结构何时可以共享同一个分数，而具有截断去噪残差的高斯探针表明，即使局部分数误差任意大，仍然可以恢复图的结构。解析分数和学习分数的实验都验证了这一分辨率定律及其影响。

    arXiv:2612.34206v1 Announce Type: new  Abstract: A diffusion score can achieve low average denoising error yet miss a short connector that holds a graph together. How accurately must a score be learned to preserve global topology? For regular embedded metric graphs, we characterize the critical population excess risk below which the score uniquely determines topology. Under a normalized power-law noise schedule with exponent $a \ge 0$, this threshold scales as $C_a \rho^{a+1}$ with dimension-independent constants. At feature scale $\rho$, this rate combines the feature's probability mass with the schedule weight assigned near $\rho$. We derive matching bounds from a single weighted Jensen-Shannon heat-flow identity. Moment-matched graphs show when distinct topologies can share a score, while Gaussian probes with clipped denoising residuals recover the graph despite arbitrarily large local score errors. Analytic and learned-score experiments illustrate this resolution law and its impact
    
[^76]: 量子老虎机算法的遗憾界研究

    On Regret Bounds of Quantum Bandit Algorithms

    [https://arxiv.org/abs/2612.32696](https://arxiv.org/abs/2612.32696)

    本文证明了逐臂量子老虎机算法在多臂和线性设置下的极小极大遗憾下界 $\Omega(n\sigma\log T)$ 与 $\Omega(\sigma d\log T)$，并借助改进的量子蒙特卡洛均值估计器获得了在对数因子上接近最优的上界，相比现有 Montanaro 方法改进了 $\log^{3/2}T\log\log T$ 倍。

    

    我们研究逐臂量子老虎机算法，该类算法每次查询一个由经典方式选择的臂，并可在查询之间保留量子记忆。对于标准差不超过给定界 $\sigma$ 且均值位于 $[0,1]$ 内的奖励，我们证明了 $n$ 臂老虎机的极小极大下界 $\Omega(n\sigma\log T)$，以及 $d$ 个标准基向量上线性老虎机的下界 $\Omega(\sigma d\log T)$。当固定 $\alpha\in(0,1)$ 且 $m\max(1,\sigma)\le T^{1-\alpha}$（其中 $m$ 分别取 $n$ 或 $d$，且 $m\ge2$）时，这些下界成立。通过在分阶段算法中使用改进的量子蒙特卡洛均值估计器，我们得到上界 $O(n(\sigma+1)\log T)$ 和 $O((\sigma+1)d^2\log^{5/2}T)$。后者适用于具有固定范数界和正则化的一般紧致动作集。这两个速率相较于直接基于 Montanaro 方法的界改进了 $\log^{3/2}T\log\log T$ 倍。对于在此时间范围条件下 $\sigma=\Omega(1)$ 的多臂老虎机（摘要内容至此处截断）。

    arXiv:2612.32696v1 Announce Type: new  Abstract: We study arm-wise quantum bandit algorithms that query one classically selected arm at a time and may retain quantum memory between queries. For rewards with standard deviation at most a supplied bound $\sigma$ and means in $[0,1]$, we prove minimax lower bounds of $\Omega(n\sigma\log T)$ for the $n$-armed bandit and $\Omega(\sigma d\log T)$ for a linear bandit on the $d$ standard basis vectors. These bounds hold when $m\max(1,\sigma)\le T^{1-\alpha}$ for fixed $\alpha\in(0,1)$, with $m=n$ or $d$, respectively, and $m\ge2$. Using an improved quantum Monte Carlo mean estimator in the staged algorithms gives upper bounds of $O(n(\sigma+1)\log T)$ and $O((\sigma+1)d^2\log^{5/2}T)$. The latter holds for general compact action sets with fixed norm bounds and regularization. Both rates improve the direct Montanaro-based bounds by a factor of $\log^{3/2}T\log\log T$. For the multi-armed bandit under this horizon condition with $\sigma=\Omega(1)
    
[^77]: 块正则化交叉验证的贝叶斯推断：文本学习中的模型评估与选择

    Bayesian Inference for Block-Regularized Cross-Validation: Model Evaluation and Selection in Text Learning

    [https://arxiv.org/abs/2612.30736](https://arxiv.org/abs/2612.30736)

    本文提出块正则化交叉验证（m×2 BCV）方法，并建立统一的贝叶斯推断框架，利用Dirichlet-多项模型和KL散度量化文本数据切分中类别标签分布的一致性并刻画最小样本量，从而为文本学习的模型评估与选择提供定量统计推断。

    

    文本数据上监督学习的模型评估与选择通常采用留出法或K折交叉验证来完成。由于标注单元依附于句子或文档，最小的切分单元是句子或段落；随机切分容易导致训练集与测试集之间类别标签分布不一致，结论依赖于单一划分，可重复性低，且整个建模过程缺乏定量的统计推断。本文将数据切分视为一个实验设计与数据分析问题，提出了一种块正则化交叉验证（m×2 BCV）方法，并为整个建模过程构建了统一的贝叶斯推断框架。其中，Dirichlet-多项分布模型给出类别标签频率的后验分布，KL散度用于衡量两个集合之间的一致性，并刻画了每种切分比例下所需的最小样本量n。

    arXiv:2612.30736v1 Announce Type: new  Abstract: Model evaluation and selection in supervised learning on text data are usually carried out by hold-out (HO) or $K$-fold cross-validation. Since annotated units attach to sentences or documents, the smallest split unit is a sentence or paragraph; random splitting readily yields inconsistent class-label distributions between the two sets, conclusions depend on a single split, reproducibility is low, and the modeling process lacks quantitative statistical inference.   This paper treats data splitting as a problem of experimental design and data analysis, proposes a block-regularized cross-validation ($m{\times}2$ BCV) approach, and builds a unified Bayesian inferential framework for the whole modeling process. A Dirichlet--multinomial model gives the posterior of the class-label frequencies, the KL divergence measures the consistency between the two sets, and the minimum sample size $n$ under each splitting proportion is characterized. Unde
    
[^78]: MARL-CD：用于因果发现的合作式多智能体强化学习

    MARL-CD: Cooperative Multi-Agent Reinforcement Learning for Causal Discovery

    [https://arxiv.org/abs/2612.21466](https://arxiv.org/abs/2612.21466)

    MARL-CD 提出将因果发现中的DAG学习建模为严格DAG流形上的变量级马尔可夫博弈，为每个变量分配一个参数共享的智能体并配备完整的单步图编辑操作符，从而在每一步保证100%无环性，同时克服了现有单智能体强化学习方法在信用分配、解码复杂度和数据条件化方面的权衡缺陷。

    

    基于评分的因果发现方法旨在从观测数据中寻找一个有向无环图（DAG），以在超指数级搜索空间中最小化正则化的拟合优度评分。现有的单智能体强化学习（RL）方法面临严峻的权衡：一次性图解码器（RL-BIC）存在 O(d²) 的信用分配问题以及浪费在环结构上的无效评估；基于排序的策略（CORL）需要在完整超DAG上进行 O(d³) 的自回归解码；而无状态连续策略梯度方法（ALIAS）则牺牲了数据条件化、节点级信用分配以及同等预算下的效率。我们提出了 MARL-CD，这是一个合作式多智能体强化学习框架，将DAG发现问题转化为严格DAG流形 𝔻_d 上的变量级马尔可夫博弈。通过为每个变量分配一个参数共享的智能体，并配备完整的单步操作符（添加、删除、反转、无操作），MARL-CD 借助两阶段冲突消解DAG机制在每一步都保证100%的无环性……

    arXiv:2612.21466v1 Announce Type: new  Abstract: Score-based causal discovery from observational data seeks a directed acyclic graph (DAG) minimizing a regularized goodness-of-fit score over a super-exponential search space. Existing single-agent reinforcement learning (RL) methods face sharp trade-offs: one-shot graph decoders (RL-BIC) suffer from $O(d^2)$ credit assignment and wasted cyclic evaluations; ordering-based policies (CORL) incur $O(d^3)$ autoregressive decoding over complete super-DAGs; and stateless continuous policy gradients (ALIAS) sacrifice data conditioning, node-level credit assignment, and matched-budget efficiency. We introduce MARL-CD, a cooperative multi-agent RL framework casting DAG discovery as a variable-level Markov game on the strict DAG manifold $\mathbb{D}_d$. Assigning one parameter-shared agent per variable with complete 1-step operators (Add, Delete, Reverse, No-Op), MARL-CD guarantees 100% acyclicity at every step via Two-Phase Conflict-Resolved DAG 
    
[^79]: 基于Deep Sets的神经估计：样本量迁移与统计效率

    Neural Estimation with Deep Sets: Sample-Size Transfer and Statistical Efficiency

    [https://arxiv.org/abs/2612.21119](https://arxiv.org/abs/2612.21119)

    该论文通过建立Deep Sets神经估计与广义矩方法之间的理论联系，从理论上解释了“样本量迁移”现象，即用较小训练样本量训练的Deep Sets神经估计器无需重训即可直接应用于更大推断样本量的数据且保持统计精度。

    

    基于仿真的神经估计利用神经网络，根据模拟生成的参数-数据对来学习从数据集到未知参数的映射。对于可交换观测，一种常用的架构是Deep Sets（深度集合），其做法是将一个共享编码器应用于每个观测值，再将得到的特征取平均以形成汇总统计量，然后传递给解码器。文献中已经验性地观察到一个有趣的现象，称为“样本量迁移”：基于Deep Sets架构的神经估计器可以用相对较小的训练样本量 m 进行训练，然后直接应用于具有大得多的推断样本量 n 的数据集，无需重新训练即可保持统计精度。我们开发了一个理论框架来解释这一现象，揭示了基于Deep Sets的神经估计与广义矩方法之间的联系。对于固定的编码器，我们证明……（原文摘要在此处截断）

    arXiv:2612.21119v1 Announce Type: cross  Abstract: Simulation-based neural estimation uses neural networks to learn mappings from datasets to unknown parameters based on simulated parameter--data pairs. A commonly used architecture for exchangeable observations is Deep Sets, where a shared encoder is applied to each observation and the resulting features are averaged to form a summary statistic before being passed to a decoder. An interesting phenomenon known as sample-size transfer has been empirically observed in the literature, where neural estimators based on the Deep Sets architecture can be trained with a relatively small training sample size $m$ and directly applied to datasets with a much larger inference sample size $n$ without retraining while retaining statistical accuracy. We develop a theoretical framework to explain this phenomenon by revealing a connection between neural estimation with Deep Sets and the generalized method of moments (GMM). For a fixed encoder, we show t
    
[^80]: 跨因果图验证识别泛函的有效性

    Validating Identifying Functionals Across Causal Diagrams

    [https://arxiv.org/abs/2612.07232](https://arxiv.org/abs/2612.07232)

    提出了一种基于“推导有向无环图”的验证框架，可判定从某一因果图推导出的识别泛函在其他因果图下是否依然有效。

    

    因果识别结果通常是相对于某一个因果图给出的，然而因果图在实践中经常被修改、受到质疑并被重复使用。当一个识别公式（即由可用输入分布构成的泛函）已经被推导出来、甚至可能已被估计时，实际面临的问题是：在另一个因果图下，同一泛函是否仍然有效。我们针对离散、连续或混合变量上的任意有限个观测、条件和干预输入分布集合，将这一验证问题形式化，并通过“推导有向无环图”来求解：这类有向无环图显式地编码了该泛函是如何从输入中得到的。推导有向无环图将无图依赖的符号计算（用于构建识别公式）与一个由有限条分离陈述组成的证书分离开来。我们的主要定理表明，若在一个源图中得到的推导的每一步也同样适用于目标图，则……

    arXiv:2612.07232v1 Announce Type: cross  Abstract: Causal identification results are stated relative to one causal diagram, yet diagrams are routinely revised, contested, and reused. When an identifying formula, that is, a functional of the available input distributions, has already been derived and possibly estimated, the practical question is whether the same functional remains valid under another diagram. We formalize this validation problem for arbitrary finite collections of observational, conditional, and interventional input distributions over discrete, continuous, or mixed variables and solve it through derivation DAGs: directed acyclic graphs that explicitly encode how the functional was obtained from the inputs. A derivation DAG separates a graph-free symbolic computation, which builds the identifying formula, from a finite certificate of separation statements. Our main theorem shows that if every step of a derivation obtained in a source diagram also applies in a target diag
    
[^81]: 结构偏移下图域自适应的统一成对分布匹配框架

    A unified pairwise distribution matching framework for graph domain adaptation under structure shift

    [https://arxiv.org/abs/2612.06033](https://arxiv.org/abs/2612.06033)

    提出了一个统一的成对分布匹配框架来缓解图域自适应中的条件结构偏移问题，该框架将现有方法统一为矩匹配形式，并提出了一种基于相连节点对上校准概率预测器的全新似然方法。

    

    当用于训练的源图分布与用于测试的目标图分布不一致时，图域自适应（GDA）已成为图机器学习中的一个重要问题。尽管以往关于GDA的许多工作都聚焦于跨源域和目标域对齐节点表示，但最近的研究表明，在存在图结构偏移（即节点间的底层连接模式跨域发生变化）的情况下，这类方法可能是次优的。在这项工作中，我们开发了一个统一的成对分布匹配框架，用于缓解条件结构偏移——图结构偏移的一种特定形式，即给定节点标签的条件边分布在不同域之间存在差异。该框架将现有的GDA方法统合为矩匹配的实例，并启发了一种新的基于似然的方法，该方法在相连的目标节点对上使用校准的概率预测器。

    arXiv:2612.06033v1 Announce Type: cross  Abstract: Graph domain adaptation (GDA) has emerged as an important problem in graph machine learning when the distribution of the source graph used for training differs from that of the target graph used for testing. While much of the prior work on GDA has focused on aligning node representations across source and target domains, recent studies show that such approaches can be suboptimal in the presence of graph structure shift, where the underlying connection patterns between nodes change across domains. In this work, we develop a unified pairwise distribution matching framework for mitigating conditional structure shift, a specific form of graph structure shift in which the conditional edge distribution given node labels varies across domains. The framework recovers existing GDA methods as instances of moment matching and motivates a new likelihood-based method that uses calibrated probabilistic predictors on connected target node pairs. Theo
    
[^82]: EPR-NF：基于自举归一化流的无模拟非平衡能量景观学习

    EPR-NF: Simulation-Free Learning of Non-Equilibrium Energy Landscapes with Self-Bootstrapping Normalizing Flows

    [https://arxiv.org/abs/2611.35996](https://arxiv.org/abs/2611.35996)

    提出EPR-NF，一种基于自举归一化流的无模拟方法，可直接从给定漂移场学习高维随机系统的非平衡能量景观，并通过结合自采样EPR损失与HJB残差的增强损失显著提升精度。

    

    非平衡景观 $U=-D\log p_{\mathrm{ss}}$ 为随机动力系统提供了全局刻画和稳定性度量。然而，对于高维系统而言，景观本身的数值构建极具挑战性。基于先前设计的 EPR-Net 框架——该框架通过熵产生率（EPR）变分原理采用力投影策略学习景观——我们提出了 EPR-NF，这是一种自举归一化流方法，能够直接从给定的漂移场中学习，而无需预先计算的稳态轨迹。在 EPR-NF 中，单一的归一化密度模型既表示景观、生成训练样本，又提供控制方程所需的空间导数。通过采用增强的 EPR——将自采样的 EPR 损失与稳态 Fokker–Planck 方程的粘性 Hamilton–Jacobi–Bellman（HJB）残差相结合——实现了更高的精度。

    arXiv:2611.35996v1 Announce Type: cross  Abstract: The non-equilibrium landscape $U=-D\log p_{\mathrm{ss}}$ provides a global characterization and a stability measure of a stochastic dynamical system. However, numerical construction of the landscape itself is challenging for high dimensional systems. Based on previously designed EPR-Net formulation, which learns the landscape by a force projection strategy through the entropy production rate (EPR) variational principle, we introduce EPR-NF, a self-bootstrapping normalizing-flow method that learns from a prescribed drift without precomputed stationary trajectories. In EPR-NF, a single normalized density model represents the landscape, generates training samples, and provides the spatial derivatives required by the governing equation. Better accuracy is achieved by using the enhanced EPR, which combines a self-sampled EPR loss with the viscous Hamilton--Jacobi--Bellman (HJB) residual of the stationary Fokker--Planck equation evaluated at
    
[^83]: 预测模型在哪里失准，对谁失准？基于结果学习的“口袋”局部审计方法

    Where Is a Prediction Model Miscalibrated, and for Whom? Local Audits in Outcome-Learned Pockets

    [https://arxiv.org/abs/2611.02639](https://arxiv.org/abs/2611.02639)

    该论文提出一种局部审计方法，通过基于结果重要性学习相似性“口袋”来定位预测模型在哪里失准以及对哪些人口群体存在系统性预测偏差，弥补了总体平均值和AUC等指标掩盖局部失准问题的不足。

    

    总体平均值、群体层面的平均值以及诸如AUC之类的排序指标，可能会掩盖预测模型在哪些观测集合上系统性高估或低估的情况。我们提出了一种审计方法，旨在回答模型在哪里失准（即在哪些相似观测集合中，模型平均而言存在高估或低估）以及对谁失准（在同一集合内，其平均预测误差是否在人口群体（如种族或性别）之间存在差异）。该方法利用随机森林相似性将观测值划分为“口袋”（pockets），这实际上是根据每个特征对结果预测的重要性进行加权，并辅以岭回归分组。口袋在一个样本上学习，在另一个独立样本上检验，并采用可容忍医院等单位内部相关性的同时置信区间；该审计仅基于特征、结果和固定的预测值运行，无需访问模型内部结构。在17个植入特定群体误差的模拟场景中……（原文摘要至此截断）

    arXiv:2611.02639v2 Announce Type: replace-cross  Abstract: Overall and group-level averages, and ranking metrics such as the AUC, can hide sets of observations for which a prediction model systematically over- or under-predicts. We present an audit that asks where a model is miscalibrated (in which sets of similar observations it over- or under-predicts on average) and for whom (whether its average prediction error differs between demographic groups, such as by race or sex, within the same set). It groups observations into pockets using random-forest similarity, which in effect weighs each feature by its importance for predicting the outcome, with a ridge-regression grouping alongside. Pockets are learned on one sample and tested on another, with simultaneous confidence intervals that allow for correlation within units such as hospitals; the audit works from features, outcomes and fixed predictions, not model internals. In 17 simulation scenarios with an error planted for one group, th
    
[^84]: 问而学：基于查询的协作强化学习

    Ask to Learn: Query-Based Collaborative Reinforcement Learning

    [https://arxiv.org/abs/2610.27606](https://arxiv.org/abs/2610.27606)

    该论文提出了基于查询的协作强化学习新框架，使仅有离线数据的学习者无需直接与环境交互，即可通过自适应地向持有互补信息的协作者查询状态-时间对来突破离线数据覆盖范围的限制，并针对有限视界表格型问题给出了所需查询次数的实例依赖信息论下界。

    

    离线强化学习从根本上受限于可用数据的覆盖范围，而通过在线探索收集额外轨迹可能代价高昂、不安全或不可行。我们研究能否在不与底层环境直接交互的情况下克服这一局限。受协作者中介模拟等实际场景的启发——其中协作者可以提供与离线数据互补的信息——我们提出了基于查询的协作强化学习，以研究如何高效地获取这些信息。学习者从一个固定的离线数据集出发，自适应地查询状态-时间对；协作者根据一个固定的、可能是次优的策略采样动作，模拟器返回相应的奖励和下一状态。对于有限视界的表格型问题，我们推导了关于额外查询次数的实例依赖的信息论下界……

    arXiv:2610.27606v1 Announce Type: cross  Abstract: Offline reinforcement learning is fundamentally limited by the coverage of the available data, while collecting additional trajectories through online exploration may be costly, unsafe, or infeasible. We study whether this limitation can be overcome without directly interacting with the underlying environment. Motivated by practical settings such as collaborator-mediated simulation, where a collaborator can provide information complementary to the offline data, we introduce query-based collaborative reinforcement learning to study how to acquire this information efficiently. The learner starts with a fixed offline dataset and adaptively queries state-time pairs; the collaborator samples an action according to a fixed, possibly suboptimal policy, and the simulator returns the corresponding reward and next state. For finite-horizon tabular problems, we derive an instance-dependent information-theoretic lower bound on the additional queri
    
[^85]: 学习GFlowNets混合体

    Learning a Mixture of GFlowNets

    [https://arxiv.org/abs/2610.07562](https://arxiv.org/abs/2610.07562)

    提出了一个描述GFlowNets混合体的通用理论框架，将其细分为连续索引（CI）和离散索引（DI）两类：前者通过随机特征扩展与谱移位可证明地提升采样器的表达能力并降低学习不稳定性，后者统一了已有训练方法并支撑了新提出的分层条件化（SC）GFlowNets。

    

    学习一组GFlowNets集成以从离散目标分布中进行采样，已成为比单一采样器实现更好的状态空间探索和收敛性的常用方法。然而，这些方法通常会给基础模型带来较大的运行时开销，且它们之间的概念联系仍不明确。为解决这一问题，我们首先提出了一个用于描述GFlowNets混合体的通用理论框架，并将其细分为连续索引（CI）和离散索引（DI）两类集合。一方面，我们证明CI GFlowNets可以通过随机特征扩展的视角来解释，在图结构任务中可证明地提升采样器的表达能力，并通过谱移位降低学习的不稳定性。另一方面，我们证明DI GFlowNets涵盖了此前已有的GFlowNet训练方法，并为新提出的分层条件化（SC）GFlowNets奠定了基础。

    arXiv:2610.07562v1 Announce Type: cross  Abstract: Learning an ensemble of GFlowNets to sample from a discrete target distribution has become a common approach for achieving better state space exploration and convergence than that of a monolithic sampler. However, these methods often add a substantial runtime overhead to the base model, and their conceptual connection remains elusive. To address this, we first propose a general-purpose theoretical framework for describing a mixture of GFlowNets, which we specialize into continuously (CI) and discretely indexed (DI) collections. On the one hand, we show CI GFlowNets can be interpreted through the lens of a random features expansion, provably boosting the sampler's expressivity in graph-structured tasks and reducing learning instability via spectral shifting. On the other hand, we demonstrate DI GFlowNets encompass prior approaches for GFlowNet training and provide the foundation for the newly proposed Stratum-Conditioned (SC) GFlowNets.
    
[^86]: 基于随机有界极值搜索的生成模型无梯度采样

    Gradient-Free Sampling from Generative Models via Stochastic Bounded Extremum Seeking

    [https://arxiv.org/abs/2610.04568](https://arxiv.org/abs/2610.04568)

    该论文提出一种无需梯度评估的生成模型采样方法，通过用模型值的高频抖动余弦替代得分漂移项，将有界极值搜索理论扩展到伊藤过程，从而在高频平均极限下恢复朗之万MCMC和扩散模型逆时SDE，并证明了O(1/√ω)的均方收敛速率。

    

    我们提出了一种针对能量基和得分基生成模型的采样方法，该方法无需对模型进行梯度评估。该方法将通常包含得分函数 $\nabla_{\mathbf{x}} \log p_\theta(\mathbf{x})$ 的漂移项替换为模型值的高频抖动余弦项 $\sqrt{\alpha\omega}\cos(\omega t + k \log p_\theta(\mathbf{x}))$，在高频平均极限下，对于能量基模型可产生朗之万马尔可夫链蒙特卡洛（Langevin MCMC）采样，对于得分基扩散模型可产生逆时随机微分方程（SDE）。我们通过一个将有界极值搜索（ES）扩展到伊藤过程的平均化论证，证明了抖动伊藤SDE的轨迹在概率意义下于紧时间区间上一致收敛到由相同布朗运动驱动的目标SDE的轨迹，并在全局界条件下给出了显式的 $O(1/\sqrt{\omega})$ 均方收敛速率。该算法不需要导数：只需前向评估。

    arXiv:2610.04568v2 Announce Type: replace-cross  Abstract: We introduce a sampling approach for energy-based and score-based generative models that requires no gradient evaluations of the model. Replacing the drift term that would normally contain the score $\nabla_{\mathbf{x}} \log p_\theta(\mathbf{x})$ with a high-frequency dithered cosine of the model's value, $\sqrt{\alpha\omega}\cos(\omega t + k \log p_\theta(\mathbf{x}))$, produces, in the high-frequency averaging limit, Langevin Markov chain Monte Carlo for energy-based models and the reverse-time SDE of score-based diffusion. We prove that trajectories of the dithered It\^o SDE converge to those of the target SDE, driven by the same Brownian motion, uniformly on compact time intervals in probability, by an averaging argument that extends bounded extremum seeking (ES) to It\^o processes, with an explicit $O(1/\sqrt{\omega})$ mean-square rate under global bounds. The algorithm does not require derivatives: only forward evaluation
    
[^87]: 面向基于能量采样的迭代精确离散引导

    Iterative Exact Discrete Guidance for Energy-Based Sampling

    [https://arxiv.org/abs/2609.37043](https://arxiv.org/abs/2609.37043)

    提出了一种迭代精确离散引导框架（IEDG），沿退火路径逐步学习玻尔兹曼倾斜的阶段局部后验修正，并以相对有效样本量自适应调节步长，从而实现对大型离散状态空间上非归一化多峰目标分布的精确采样。

    

    当多峰目标分布远离一个易于处理的参考分布时，从大型离散状态空间上的非归一化分布中采样会变得非常困难。我们提出了迭代精确离散引导，这是一个面向非归一化离散目标的、种群精确且逐轨迹的引导框架。IEDG 并非一步学会从参考分布到目标分布的完整修正，而是沿一条退火轨迹引入全局玻尔兹曼倾斜。每一阶段针对当前源分布的增量玻尔兹曼倾斜学习一个阶段局部的后验修正，同时这些所得修正是相对于一个固定的解析后验进行累积的。在种群最优处，精确的阶段后验能够恢复正确的反向动力学，而对反向动力学的精确模拟即可重现目标分布。IEDG 通过相对有效样本量来选择阶段增量，该指标可控制 Rényi-2 位移，并使步长局部自适应于热力学几何（摘要原文至此处截断）。

    arXiv:2609.37043v1 Announce Type: new  Abstract: Sampling from unnormalized distributions over large discrete state spaces becomes difficult when a multimodal target is far from a tractable reference. We introduce Iterative Exact Discrete Guidance (IEDG), a population-exact, trajectory-wise guidance framework for unnormalized discrete targets. Rather than learn the full reference-to-target correction in one step, IEDG introduces a global Boltzmann tilt along an annealing trajectory. Each stage learns a stage-local posterior correction for an incremental Boltzmann tilt of the current source, while the resulting corrections are accumulated relative to a fixed analytic posterior. At the population optimum, exact stage posteriors recover the correct reverse dynamics, whose exact simulation reproduces the target distribution. IEDG chooses stage increments by relative effective sample size (rESS), which controls R\'enyi-2 displacement and locally adapts the step size to the thermodynamic geo
    
[^88]: 面向深度ReLU表示的布朗头：激活质量与同样本选择的代价

    Brownian Heads for Deep ReLU Representations: Activation Mass and the Cost of Same-Sample Selection

    [https://arxiv.org/abs/2609.21422](https://arxiv.org/abs/2609.21422)

    该论文提出“布朗头”复杂度分析框架，以激活质量给出深度ReLU表示的精确Rademacher复杂度界，并首次量化了在同一批样本上选择隐藏特征所产生的额外选择成本，将其与实现尺度分离开来。

    

    深度表示学习通常在同一批样本上选择隐藏特征并拟合最终预测器，因此选择之后进行的固定特征分析可能会遗漏选择成本。我们研究了深度ReLU表示后接加性或Lévy-Brownian再生核希尔伯特空间（RKHS）中有界范数预测器的条件经验Rademacher复杂度，并将其称为布朗头。对于固定表示，我们推导出精确的对偶恒等式，并给出以激活质量（即观测到的隐藏向量的平均范数）刻画的紧致界。在同样本选择下，表示的上确界会诱导出一个二次Rademacher过程。借助布朗层蛋糕表示与高斯投影恒等式，我们将其归约为逐坐标或带符号投影的阈值迹，从而将实现尺度与选择复杂度分离开来。对于输入两两互不相同的样本，显式的标量ReLU函数族在实现迹水平上以通用常数匹配有限迹速率与VC速率……（原文在此处截断）

    arXiv:2609.21422v1 Announce Type: cross  Abstract: Deep representation learning often selects hidden features and fits the final predictor on the same sample, so fixed-feature analysis performed after selection can omit selection cost. We study the conditional empirical Rademacher complexity of deep ReLU representations followed by bounded-norm predictors in additive or L\'evy-Brownian RKHSs, termed Brownian heads. For a fixed representation, we derive an exact dual identity and sharp bounds in terms of activation mass, the average norm of the observed hidden vectors. Under same-sample selection, the representation supremum induces a quadratic Rademacher process. Brownian layer-cake and Gaussian-projection identities reduce it to coordinatewise or signed projected threshold traces, separating realized scale from selection complexity. For samples with pairwise-distinct inputs, explicit scalar ReLU families match the finite-trace and VC rates up to universal constants at the realized tra
    
[^89]: 具有依赖样本的自监督预训练分析

    An Analysis of Self-supervised Pre-training with Dependent Samples

    [https://arxiv.org/abs/2609.05031](https://arxiv.org/abs/2609.05031)

    该研究证明，在自监督预训练中，尽管同一数据点的不同增强之间存在相互依赖性，将它们汇集在一起学习比将数据划分为独立子集的基线方法是更好的选择。

    

    自监督学习依赖于对未标记数据点 x 的所谓数据增强 φ(x)——例如，对图像 x 中的随机像素进行掩码——这些增强应保持 x 的标签不变，并常被用于为下游任务学习一个较低复杂度的不变子空间 V。在实践中，这些增强 {φ_l(x_i)} 被汇集在一起来学习 V，尽管同一数据点 x 的不同增强 φ_l(x)、φ_k(x) 之间存在明显的相互依赖性。然而，该主题的相关理论工作通常考虑避免这种依赖性的方法，因此仅限于在较小的独立数据子集上运行。我们在这项工作中表明，尽管存在相互依赖性，将增强汇集在一起比将数据划分为独立数据子集的基线方法是更好的选择。更准确地说，在估计 V 的背景下，统计

    arXiv:2609.05031v1 Announce Type: cross  Abstract: Self-supervised learning relies on so-called data augmentations $\phi(x)$ of unlabeled datapoints $x$ --- for example, masking random pixels in an image $x$ --- that should leave the label of $x$ invariant and are often used to learn a lower-complexity invariant subspace $\cal V$ for downstream tasks. In practice, such augmentations $\{ \phi_l(x_i) \}$ are pooled together to learn $\cal V$, despite obvious inter-dependencies between different augmentations $\phi_l(x), \phi_k(x)$ of the same datapoint $x$. However, theoretical works on the subject typically consider procedures that avoid such dependencies, and are therefore limited to operate on smaller subsets of independent data.   We show in this work that pooling augmentations together, despite inter-dependencies, is a better alternative than the baseline of partitioning the data into subsets of independent data. More precisely, in the context of estimating $\cal V$, the statistical
    
[^90]: 分支交汇点处用于曲率与密度恢复的匹配查询

    Matched Queries for Curvature and Density at Branching Junctions

    [https://arxiv.org/abs/2609.01319](https://arxiv.org/abs/2609.01319)

    本文提出在两个噪声尺度下进行匹配得分查询并相减的方法，消去切向贡献后线性地暴露出包含分支曲率与对数密度斜率信息的项 G，并证明在已知各射线的切向方向与权重时，交汇点处全部 sD 个分支参数可被唯一识别。

    

    在一个交汇点处，得分场可以揭示出带权重的切向射线，然而这些一阶量并不能确定各条分支如何弯曲，也不能确定其密度在远离中心处如何变化。恢复这些缺失信息对于描述超越单点的局部延续是必要的，但有限的观测必须在允许估计中心存在误差的情况下，分离出各分支的二阶效应。我们利用在噪声尺度 σ 和 λσ 下的匹配得分查询来解决这一逆问题。对于 ℝ^D 中由 C^{2,α} 半分支构成的有限并集，归一化得分具有展开式 F_σ = F_0 + σG + O(σ^{1+α})。通过匹配相减可消去切向贡献并暴露出 G，它线性地依赖于各分支的曲率和对数密度斜率。在给定不同射线上的切向方向与权重的前提下，G 能唯一确定全部 sD 个分支参数，并且 sD 个标量分量观测足以实现这一恢复（摘要在此处被截断）。

    arXiv:2609.01319v1 Announce Type: new  Abstract: At a junction, a score field can reveal weighted tangent rays, yet these first-order quantities do not determine how individual branches bend or how their densities change away from the center. Recovering this missing information is necessary for describing local continuation beyond a single point, but finite observations must separate branchwise second-order effects while allowing error in the estimated center. We address this inverse problem using matched score queries at noise scales $\sigma$ and $\lambda\sigma$. For a finite union of $C^{2,\alpha}$ half-branches in $\mathbb{R}^D$, the normalized score has the expansion $F_\sigma=F_0+\sigma G+O(\sigma^{1+\alpha})$. Matched subtraction cancels the tangent contribution and exposes $G$, which depends linearly on branchwise curvature and log-density slope. Given tangent directions and weights on distinct rays, $G$ uniquely identifies all $sD$ branch parameters, and $sD$ scalar component o
    
[^91]: 宽神经网络中单层学习与分层学习之间的统计差异

    A Statistical Difference between Single-Layer Learning and Hierarchical Learning in Wide Neural Networks

    [https://arxiv.org/abs/2607.23397](https://arxiv.org/abs/2607.23397)

    本文证明了在宽神经网络中，固定输入层权重（单层学习）比训练这些权重（分层学习）产生更大的贝叶斯泛化误差，且训练权重会在参数空间中引入奇异性，从而揭示了两种无限宽度理论框架之间的统计学差异。

    

    分层神经网络在人工智能领域被广泛使用，但其数学性质尚未被完全理解。在无限宽度极限下，已有两种不同的理论框架被提出：一种通过假设参数保持在初始化附近，将深度学习归结为具有固定核函数的核回归；另一种则允许参数偏离初始化，这要求对核函数本身进行优化。在本文中，我们研究了具有有限但数量较大的隐藏单元的浅层神经网络。我们证明，即使神经网络的宽度已经超过拟合数据生成分布所需的宽度，将输入到隐藏层的权重随机固定仍会产生比训练这些权重更大的贝叶斯泛化误差。此外，后一种设置（训练权重）在参数空间中表现出奇异性，而前一种（固定权重）则没有。这些发现表明……

    arXiv:2607.23397v2 Announce Type: replace  Abstract: Hierarchical neural networks are widely used in artificial intelligence, yet their mathematical properties remain incompletely understood. In the infinite-width limit, two different theoretical frameworks have been proposed. One reduces deep learning to kernel regression with a fixed kernel by assuming that the parameters remain close to their initialization, whereas the other allows the parameters to move away from their initialization, requiring the kernel itself to be optimized.   In this paper, we study a shallow neural network with a finite but large number of hidden units. We show that keeping the input-to-hidden weights randomly fixed yields a larger Bayesian generalization error than training them, even when the neural network is wider than necessary to approximate the data-generating distribution. Furthermore, the latter setting exhibits singularities in the parameter space, whereas the former does not. These findings indica
    
[^92]: 潜在处理效应的谱结构

    The Spectral Structure of Latent Treatment Effects

    [https://arxiv.org/abs/2607.10926](https://arxiv.org/abs/2607.10926)

    本文证明SPO矩序列可由单个可观测算子生成，两个处理组矩阵商之差相似于潜在处理效应的对角矩阵，从而通过谱分解直接读出异质性处理效应（特征值）与目标-代理特征（左特征向量），实现了未观测混杂下的处理效应识别。

    

    在存在未观测混杂因素的情况下识别异质性处理效应是观察性因果推断中的核心问题。在具有离散潜在混杂因素的代理模型中，合成潜在结果（SPO）方法 [Mazaheri-Squires-Uhler '25] 通过递归构造一个标量矩序列来恢复处理效应的混合。在本工作中，我们证明整个序列由单个可观测算子生成。在相同的总体分解条件下，我们将代理矩投影到一个共享的信号子空间，并为每个处理组构造矩阵商。两个矩阵商之差相似于潜在处理效应的对角矩阵：其特征值即为处理效应，并且当这些效应互不相同时，其左特征向量在经过提升和归一化后可以恢复目标-代理特征。混合比例则可由代理均值得到。每个标量SPO矩都是一个双线性……（原文在此处截断）

    arXiv:2607.10926v2 Announce Type: replace  Abstract: Identifying heterogeneous treatment effects under unobserved confounding is a central problem in observational causal inference. In proxy models with a discrete latent confounder, the method of Synthetic Potential Outcomes (SPO) [Mazaheri-Squires-Uhler '25] recovers the mixture of treatment effects by recursively constructing a sequence of scalar moments. In this work we show that the entire sequence is generated by a single observable operator. Under the same population factorizations, we project the proxy moments onto a shared signal subspace and form a matrix quotient for each treatment arm. The difference of the two quotients is similar to the diagonal matrix of latent treatment effects. Its eigenvalues are the effects and, when these are distinct, its left eigenvectors recover the target-proxy features after lifting and normalization. The mixture proportions then follow from the proxy mean. Every scalar SPO moment is a bilinear 
    
[^93]: 均场Stein变分梯度流的定量局部收敛性

    Quantitative Local Convergence of Mean-Field Stein Variational Gradient Flow

    [https://arxiv.org/abs/2605.09456](https://arxiv.org/abs/2605.09456)

    本文首次为均场Stein变分梯度流（SVGD）在环面上Riesz型核情形下建立了强范数意义下的定量局部收敛理论，给出了依赖维数与正则性参数的显式多项式 $L^2$ 收敛速率，并证明该速率在某些情形下是最优的。

    

    Stein变分梯度下降是一种确定性的相互作用粒子方法，用于在给定目标概率测度得分函数的条件下从该分布中采样。在均场和连续时间极限下，已知该流弱收敛于目标分布，但对于最后迭代时刻的定量收敛速率尚属未知。本文在相互作用核为 $d$ 维环面上 Riesz 型核的情形下，建立了该动力学在强范数意义下的定量局部收敛性。具体而言，假设初始密度与目标分布光滑且在 $L^2$ 范数下相互接近，我们得到了 $L^2$ 范数下显式的多项式收敛速率，这些速率依赖于维数以及核、初始化和目标分布的正则性参数。我们进一步证明这些速率在某些情形下是精确（最优）的，并通过数值实验支持了理论结果。在核具有库仑奇性的边缘情形下……

    arXiv:2605.09456v2 Announce Type: replace-cross  Abstract: Stein Variational Gradient Descent (SVGD) is a deterministic interacting-particle method for sampling from a target probability measure given access to its score function. In the mean-field and continuous-time limit, it is known that the flow converges weakly toward the target, but no quantitative rate is known for the last iterate. In this paper, we establish quantitative local convergence in strong norms for this dynamics, when the interaction kernel is of Riesz type on the $d$-dimensional torus. Specifically, assuming that the initial density and the target are smooth and close in $L^2$-norm, we obtain explicit polynomial convergence rates in $L^2$-norm that depend on the dimension and on the regularity parameters of the kernel, the initialization and the target. We further show that these rates are sharp in certain regimes, and support the theory with numerical experiments. In the edge case of kernels with a Coulomb singula
    
[^94]: 单指标赌博机的最优遗憾

    Optimal Regret for Single Index Bandits

    [https://arxiv.org/abs/2605.09454](https://arxiv.org/abs/2605.09454)

    本文提出简单的两阶段算法 ZoomSIB-UCB（先用归一化 Stein 估计器估计投影方向），首次为一般非单调奖励函数下的单指标赌博机问题建立了最优遗憾保证，填补了此前最优界为 $\tilde{\mathcal{O}}(T^{3/4})$ 的理论空白。

    

    我们研究了单指标赌博机问题，其中奖励通过一个未知的奖励函数依赖于高维上下文的一个未知一维投影。该模型将线性赌博机和广义线性赌博机扩展到了非参数化设定，在奖励函数事先未知的情况下尤其具有现实意义。尽管对于单调奖励函数已存在最优遗憾保证，但一般的非单调情形仍然知之甚少，目前已知最好的界为 $\tilde{\mathcal{O}}(T^{3/4})$（在奖励函数的标准有界性和 Lipschitz 假设下 [Kang et al., 2025]）。我们通过建立一般单指标赌博机的最优遗憾来填补这一空白。我们提出了一个简单的两阶段算法，即带置信上界的缩放单指标赌博机算法（ZoomSIB-UCB），该算法首先通过归一化的 Stein 估计器来估计投影方向……

    arXiv:2605.09454v4 Announce Type: replace-cross  Abstract: We study the $\textit{single-index bandit}$ problem, where rewards depend on an unknown one-dimensional projection of high-dimensional contexts through an unknown reward function. This model extends linear and generalized linear bandits to a nonparametric setting, and is particularly relevant when the reward function is not known in advance. While optimal regret guarantees are known for monotone reward functions, the general non-monotone case remains poorly understood, with the best known bound being $\tilde{\mathcal{O}}(T^{3/4})$ (under standard boundedness and Lipschitz assumptions on the reward function [Kang et al., 2025]).   We close this gap by establishing the optimal regret for general single-index bandits. We propose a simple two-phase algorithm, namely, Zoomed Single Index Bandit with Upper Confidence Bound ($\texttt{ZoomSIB-UCB}$), that first estimates the projection direction via a normalized Stein estimator, and th
    
[^95]: 良性过拟合的传输几何

    A Transport Geometry of Benign Overfitting

    [https://arxiv.org/abs/2604.08625](https://arxiv.org/abs/2604.08625)

    该论文证明了最小范数线性回归中良性过拟合的方差在特征值对数谱的最优传输度量下保持稳定，并给出精确常数（秩k更新至多改变k/n的归一化有效自由度、对数谱Wasserstein距离下8/(27n)的Lipschitz常数），从而确立了对数谱的传输几何是刻画良性过拟合稳定性的正确度量。

    

    对含噪数据进行插值在统计上可能是无害的，这一现象被称为良性过拟合。对于最小范数线性回归，该现象由协方差谱决定，但协方差通常未知且经常发生变化，因此我们研究哪些扰动能够保持这一性质。算子范数或Frobenius范数意义下的接近，以及经验谱分布之间的接近，都不足以保证这一点。我们证明，方差在特征值对数的最优传输（optimal transport）下是稳定的，其代价按每个样本计算，且仅在插值阈值附近被计入。两个常数是精确的：对于样本量为 $n$ 的情况，任意大小的秩为 $k$ 的更新最多使归一化有效自由度改变 $k/n$，且这些量在对数谱之间的 Wasserstein 距离上是 $8/(27n)$-Lipschitz 的。该代价的单侧版本精确刻画了趋于消失的方差何时能够保留。偏差项则需要第二个条件，因为一次秩一的更新会……

    arXiv:2604.08625v5 Announce Type: replace-cross  Abstract: Interpolating noisy data can be statistically harmless, a phenomenon called benign overfitting. For minimum-norm linear regression it is governed by the covariance spectrum, but the covariance is rarely known and often changes, and we ask which perturbations preserve it. Closeness in operator norm, in Frobenius norm, or between empirical spectral distributions is not enough. We show that the variance is stable under optimal transport of the logarithms of the eigenvalues, with cost counted per sample and charged only near an interpolation threshold. Two constants are sharp: an update of rank $k$, of any size, changes the normalized effective degrees of freedom by at most $k/n$ for sample size $n$, and these are $8/(27n)$-Lipschitz in the Wasserstein distance between log-spectra. A one-sided version of the cost characterizes exactly when a vanishing variance survives. The bias needs a second condition, since one rank-one update c
    
[^96]: 轮廓图形模型

    Profile Graphical Models

    [https://arxiv.org/abs/2603.28423](https://arxiv.org/abs/2603.28423)

    本文提出了一类名为“轮廓图形模型”的新型图模型，能够在单一图中刻画外部风险因子如何改变多变量间的条件独立结构，并建立了相应的马尔可夫性质与更强大的推断框架。

    

    我们引入了一类新颖的图模型，称为轮廓图形模型，它能够在单一图中表示外部因素如何影响一组多变量的依赖结构。这一模型类相当通用，将多重图和链图作为特例包含在内。轮廓图形模型刻画了在给定风险因子不同水平时多变量随机向量的条件分布，并学习变量之间的条件独立结构如何随这些风险轮廓而变化；我们正式定义了这一模型族，并建立了其相应的马尔可夫性质。我们推导出了关键的结构和概率性质，这些性质支撑了一个比现有方法更强大的推断框架，表明我们的贡献不仅仅是提出了一种新颖的图形表示。此外，我们证明了由此得到的轮廓无向图模型是可……

    arXiv:2603.28423v2 Announce Type: replace-cross  Abstract: We introduce a novel class of graphical models, termed profile graphical models, that represent, within a single graph, how an external factor influences the dependence structure of a multivariate set of variables. This class is quite general and includes multiple graphs and chain graphs as special cases. Profile graphical models capture the conditional distributions of a multivariate random vector given different levels of a risk factor, and learn how the conditional independence structure among variables may vary across these risk profiles; we formally define this family of models and establish their corresponding Markov properties. We derive key structural and probabilistic properties that underpin a more powerful inferential framework than existing approaches, underscoring that our contribution extends beyond a novel graphical representation.Furthermore, we show that the resulting profile undirected graphical models are ind
    
[^97]: 球面上的谱贝叶斯回归

    Spectral Bayesian Regression on the Sphere

    [https://arxiv.org/abs/2601.20528](https://arxiv.org/abs/2601.20528)

    该论文首次对球面上采用截断各向同性高斯先验的贝叶斯回归中精确的非对角高斯后验给出了有限样本的极小极大最优收缩率分析，并证明通过边际似然自动选择截断水平、谱衰减和先验尺度等超参数，可在整个Sobolev球类上一致地实现相差至多一个对数因子的极小极大后验收缩率。

    

    我们研究单位球面上的贝叶斯回归问题，在密度上下均有界的随机设计下采用截断各向同性高斯先验。针对球谐函数经验格拉姆（Gram）矩阵的集中不等式，使我们能够对精确的非对角高斯后验进行有限样本分析，包括在高概率设计事件上的非渐近二阶矩界。在合适的截断水平下，收敛速度达到极小极大最优；当先验比真实函数更光滑时，我们给出了显式的较慢收敛速度。当截断水平、谱衰减和先验尺度在有限网格上通过边际似然选择且噪声方差已知时，后验在整个Sobolev球类上一致地以极小极大速度收缩（至多相差一个对数因子）。我们还给出了固定截断水平下可信球覆盖性的二分性结论，以及后验均值的平滑样条表示。文中通过二维……（原文摘要至此截断）

    arXiv:2601.20528v2 Announce Type: replace-cross  Abstract: We study Bayesian regression on the unit sphere with truncated isotropic Gaussian priors under random design with density bounded above and below. A concentration inequality for the empirical Gram matrix of the spherical harmonics gives a finite-sample analysis of the exact, non-diagonal Gaussian posterior, including a non-asymptotic second-moment bound on a high-probability design event. The rates are minimax for a suitable truncation level, with explicit slower rates when the prior is smoother than the truth. When truncation level, spectral decay and prior scale are chosen by marginal likelihood over finite grids, with known noise variance, the posterior contracts at the minimax rate up to a logarithmic factor, uniformly over Sobolev balls. We also give a coverage dichotomy for credible balls at a fixed truncation level and a smoothing-spline representation of the posterior mean. Numerical illustrations on the two-dimensional
    
[^98]: 基于随机主化-最小化的softmax门控专家混合模型的易处理增量估计

    Tractable incremental estimation of softmax-gated mixtures of experts via stochastic majorization-minimization

    [https://arxiv.org/abs/2601.19811](https://arxiv.org/abs/2601.19811)

    本文提出了一种新颖的随机主化-最小化增量算法，通过易处理的代理函数为softmax门控专家混合模型提供显式增量更新，并证明了算法收敛到驻点的条件。

    

    在现代统计学和机器学习中，处理大规模流式数据日益普遍，而批处理算法由于需要对完整数据集进行反复遍历，往往不切实际。这促使了增量随机估计方法的发展，包括通过随机逼近形式化的增量随机期望最大化（EM）算法。在这项工作中，我们为softmax门控的专家混合模型开发了一种新颖的增量随机主化-最小化（MM）算法变体。我们提出了易处理的代理函数，为这些模型产生显式的增量更新，而这类模型的EM最大化步骤并无闭式解。我们给出了该通用算法的迭代收敛到驻点（目标函数梯度消失）的条件，并针对MoE模型验证了算法良好定义的条件。数值实验……

    arXiv:2601.19811v2 Announce Type: replace-cross  Abstract: Processing high-volume, streaming data is increasingly common in modern statistics and machine learning, where batch algorithms are often impractical because they require repeated passes over the full dataset. This has motivated incremental stochastic estimation methods, including incremental stochastic Expectation--Maximization (EM) procedures formulated via stochastic approximation. In this work, we develop a novel incremental stochastic variant of the Majorization-Minimization (MM) algorithm for softmax-gated Mixture of Experts (MoE) models. We propose tractable surrogates that yield explicit incremental updates for these models, where the maximization step of EM has no closed form. We give conditions under which the iterates of the general algorithm converge to stationary points (vanishing objective gradient), and we verify, for the MoE models, the conditions under which the algorithm is well defined. Numerical experiments 
    
[^99]: 论插值对回归中对抗鲁棒性的损害

    On damage of interpolation to adversarial robustness in regression

    [https://arxiv.org/abs/2601.16070](https://arxiv.org/abs/2601.16070)

    本文在非参数回归框架下证明，即使在输入维度和噪声方差固定的情况下，插值估计器在对抗输入攻击下也必然是次优的，从而表明插值会损害回归模型的对抗鲁棒性。

    

    深度神经网络（DNN）通常包含大量参数，并被训练以达到零或接近零的训练误差。尽管存在这种插值现象，它们在未见过的数据上往往表现出强大的泛化性能，这一现象激发了大量的理论研究。令人欣慰的结果表明，在平方误差损失下，插值确实可能不会影响极小化极大的收敛速率。与此同时，众所周知，DNN对输入中的对抗扰动高度脆弱。于是一个自然的问题随之而来：插值是否也能在对抗输入攻击下避免次优性能？本文在非参数回归的框架下研究了插值估计器的对抗鲁棒性。在输入维度和噪声方差固定的情况下，我们发现插值估计器即使在微妙的输入攻击下也必然是次优的……

    arXiv:2601.16070v2 Announce Type: replace-cross  Abstract: Deep neural networks (DNNs) typically involve a large number of parameters and are trained to achieve zero or near-zero training error. Despite such interpolation, they often exhibit strong generalization performance on unseen data, a phenomenon that has motivated extensive theoretical investigations. Comforting results show that interpolation indeed may not affect the minimax rate of convergence under the squared error loss. In the mean time, DNNs are well known to be highly vulnerable to adversarial perturbations in future inputs. A natural question then arises: Can interpolation also escape from suboptimal performance under adversarial input attacks? In this paper, we investigate the adversarial robustness of interpolating estimators in a framework of nonparametric regression. In the case of fixed input dimension and noise variance, our finding is that interpolating estimators must be suboptimal even under a subtle input att
    
[^100]: 不要害怕过度平滑与过度压缩

    Don't be Afraid of Over-Smoothing And Over-Squashing

    [https://arxiv.org/abs/2601.07419](https://arxiv.org/abs/2601.07419)

    本文通过大量基准实验证明，图神经网络中的过度平滑和过度压缩现象在实际应用中很少限制模型性能，挑战了该领域长期以来对这两大问题的主流研究焦点。

    

    在过去几年中，过度平滑和过度压缩在图神经网络（GNN）文献中得到了广泛研究。在本文中，我们挑战了GNN研究中这一主流关注点，认为这些现象对实际应用的重要性远低于人们的假设。我们发现，过度平滑在实际数据集中很少限制模型性能。我们通过对标准社区基准数据集的大量实验得出这一结论，实验表明准确率与过度平滑大多不相关，即使采用缓解技术，最优模型深度仍然较小，从而凸显了过度平滑的微不足道的作用。同样，我们挑战了过度压缩在实际应用中总是有害的观点，并质疑沿瓶颈边在结构社区之间进行信息交换的相关性。我们的实验结果表明，架构干预（摘要在此处截断）……

    arXiv:2601.07419v2 Announce Type: replace-cross  Abstract: Over-smoothing and over-squashing have been extensively studied in the literature on Graph Neural Networks (GNNs) over the past years. In this paper, we challenge this prevailing focus in GNN research, arguing that these phenomena are less critical for practical applications than assumed. We find that over-smoothing rarely limits model performance in real-world datasets. We draw this conclusion from extensive experiments on standard community benchmark datasets, demonstrating that accuracy and over-smoothing are mostly uncorrelated and that optimal model depths remain small even with mitigation techniques, thus highlighting the negligible role of over-smoothing. Similarly, we challenge the idea that over-squashing is always detrimental in practical applications and question the relevance of information exchange between structural communities along bottleneck edges. The results of our experiments show that architectural interven
    
[^101]: 具有性能保证的LLM生成文本检测

    Detecting LLM-Generated Text with Performance Guarantees

    [https://arxiv.org/abs/2601.06586](https://arxiv.org/abs/2601.06586)

    该论文提出了一个无需水印等辅助信息、区分人类与LLM文本效果更优且具有性能保证的LLM生成文本检测器，并已部署为基于CPU的在线检测平台。

    

    诸如GPT和Claude等大语言模型（LLM）已深度融入我们的日常生活。它们如今支持广泛的任务：从对话和邮件撰写到辅助教学、编程、搜索等众多领域。然而，它们能够生成高度逼真的人类文本，这引发了严重的担忧，包括虚假新闻的传播、误导性政府报告的生成以及学术不端行为。为解决这一实际问题，我们训练了一个分类器来判断一段文本是由LLM还是人类撰写的。我们的检测器已部署在一个基于CPU的在线平台上：https://huggingface.co/spaces/stats-powered-ai/StatDetectLLM。相比许多现有的检测器，它具有三个优势：(i) 它不依赖辅助信息，例如水印或对生成文本所用特定LLM的了解；(ii) 它能更有效地区分人类撰写和LLM撰写的文本；(iii) i…（摘要截断）

    arXiv:2601.06586v2 Announce Type: replace  Abstract: Large language models (LLMs) such as GPT and Claude have been deeply integrated into our daily life. They now support a wide range of tasks: from dialogue and email drafting to assisting with teaching, coding, searching, and much more. However, their ability to produce highly human-like text raises serious concerns, including the spread of fake news, the generation of misleading governmental reports, and academic misconduct. To address this practical problem, we train a classifier to determine whether a piece of text is authored by an LLM or a human. Our detector is deployed on an online CPU-based platform https://huggingface.co/spaces/stats-powered-ai/StatDetectLLM. It offers three advantages over many existing detectors: (i) it does not rely on auxiliary information, such as watermarks or knowledge of the specific LLM used to generate the text; (ii) it more effectively distinguishes between human- and LLM-authored text; and (iii) i
    
[^102]: 概率建模足以进行因果推断

    Probabilistic Modelling is Sufficient for Causal Inference

    [https://arxiv.org/abs/2512.23408](https://arxiv.org/abs/2512.23408)

    本文证明仅依靠概率建模与推断就足以回答任何因果推断问题，无需专用因果框架或符号，并将因果工具重新诠释为标准概率方法的自然产物。

    

    因果推断是机器学习中的一个关键研究领域，然而对于解决它所需的工具仍存在诸多困惑。机器学习文献中普遍存在这样的说法：需要专门的因果框架或符号体系才能回答因果问题。在本文中，我们想明确指出：完全可以在概率建模与推断的范畴内回答任何因果推断问题，而无需因果专用工具或符号。通过具体示例，我们展示了如何通过写出万物的概率来解决因果问题。最后，我们将因果工具重新诠释为从标准概率建模与推断中自然产生的产物，阐明了它们的必要性和实用性。

    arXiv:2512.23408v2 Announce Type: replace-cross  Abstract: Causal inference is a key research area in machine learning, yet confusion reigns over the tools needed to tackle it. There are prevalent claims in the machine learning literature that you need a bespoke causal framework or notation to answer causal questions. In this paper, we want to make it clear that you \emph{can} answer any causal inference question within the realm of probabilistic modelling and inference, without causal-specific tools or notation. Through concrete examples, we demonstrate how causal questions can be tackled by writing down the probability of everything. Lastly, we reinterpret causal tools as emerging from standard probabilistic modelling and inference, elucidating their necessity and utility.
    
[^103]: 完备超参数迁移：跨模块、宽度、深度、批次与训练时长

    Completed Hyperparameter Transfer across Modules, Width, Depth, Batch and Duration

    [https://arxiv.org/abs/2512.22382](https://arxiv.org/abs/2512.22382)

    提出 Complete^(d) 参数化，将最优超参数迁移统一扩展到宽度、深度、批次大小与训练时长等缩放维度，并进一步实现逐模块的超参数优化与迁移，为高维超参数搜索提供了实用指南。

    

    超参数调优会显著影响大规模模型的训练稳定性和最终性能。近期关于神经网络参数化的研究（如 μP）已实现最优全局超参数在不同模型规模间的迁移，并提出了在较小模型上搜索最优全局基础超参数再迁移到较大规模的经验做法。我们在两个关键方面扩展了这些工作。第一，为处理最重要的缩放维度，我们提出了 Complete^(d) 参数化，通过对 CompleteP 的改进，统一了宽度与深度的缩放，并涵盖批次大小与训练时长的缩放。第二，基于该参数化，我们研究了逐模块的超参数优化与迁移，刻画了在高维超参数空间中搜索所面临的实证挑战，并提出了应对该优化问题的实用指南。

    arXiv:2512.22382v2 Announce Type: replace-cross  Abstract: Hyperparameter tuning can dramatically impact training stability and final performance of large-scale models. Recent works on neural network parameterisations, such as $\mu$P, have enabled transfer of optimal global hyperparameters across model sizes. These works propose an empirical practice of search for optimal global base hyperparameters at a small model size, and transfer to a large size. We extend these works in two key ways. To handle scaling along most important scaling axes, we propose the Complete$^{(d)}$ Parameterisation that unifies scaling in width and depth -- using an adaptation of CompleteP -- as well as in batch-size and training duration. Secondly, with our parameterisation, we investigate per-module hyperparameter optimisation and transfer. We characterise the empirical challenges of navigating the high-dimensional hyperparameter landscape, and propose practical guidelines for tackling this optimisation probl
    
[^104]: 大语言模型迭代微调作为滤波期望最大化

    LLM Iterative Fine-Tuning as Filtered Expectation Maximization

    [https://arxiv.org/abs/2512.20169](https://arxiv.org/abs/2512.20169)

    该论文将大语言模型的迭代微调解释为一种滤波期望最大化（EM）算法，通过对比带预算的拒绝采样、STaR和提示后验采样（PPS）三种推理依据采样方案，发现PPS在45个模型-指标设置上表现最佳。

    

    大语言模型（LLM）可以通过先思考并对答案进行合理化论证来更好地解决复杂问题。这种合理化过程可以被视为引入潜在变量，我们提出了一种类似EM（期望最大化）的算法来学习如何对正确答案进行合理化论证。主要挑战在于设计一个能够为正确答案提供合理解释的*推理依据采样分布*。我们实例化并比较了三种采样方案：带预算的拒绝采样、自我提升推理器（STaR），以及提示后验采样（PPS）——后者仅保留STaR中以正确答案作为提示条件的合理化阶段。我们在两个具有观测标量标签的监督式人类评分预测任务上进行了实验：LLM-as-a-judge（LLM作为裁判）校准和基于反馈的摘要生成，在这两个任务中，以正确答案为条件能够为推理依据的生成提供强有力的引导。在45个模型-指标设置中，PPS取得了最高的测试性能。

    arXiv:2512.20169v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) can solve complex problems better by thinking about them first and rationalizing their answers. The rationalization can be viewed as introducing latent variables, and we propose an EM-like algorithm for learning to rationalize correct answers. The main challenge lies in designing a *sampling distribution* of rationales that justify correct answers. We instantiate and compare three sampling schemes: rejection sampling with a budget, self-taught reasoner (STaR), and prompt posterior sampling (PPS), which only keeps the rationalization stage of STaR that conditions on the correct answer in the prompt. We experiment with two supervised human-rating prediction tasks with observed scalar labels: LLM-as-a-judge calibration and summarization from feedback, where conditioning on the correct answer provides strong guidance for generating rationales. Across 45 model-metric settings, PPS attains the highest tes
    
[^105]: 平面上的快速不可知学习器

    Fast Agnostic Learners in the Plane

    [https://arxiv.org/abs/2510.18057](https://arxiv.org/abs/2510.18057)

    本文显著改进了平面上三角形及小顶点数凸多边形等几何概念类的不可知学习算法的时间复杂度，例如在保持最优样本复杂度的同时，将三角形学习的运行时间从 $\tilde O({\epsilon^{-10}})$ 降至 $\tilde O({\epsilon^{-6}})$。

    

    我们研究了平面上若干基本几何概念类的不可知学习的计算效率。虽然不可知学习的样本复杂度已被充分理解，但其时间复杂度却受到的关注少得多。我们研究了三角形类，以及更一般的、顶点数 $k$ 较小的凸多边形类，还有正方形内的凸集类。我们为三角形类提出了一个真不可知学习器，该学习器具有最优的样本复杂度，运行时间为 $\tilde O({\epsilon^{-6}})$，改进了 Dobkin 和 Gunopulos（COLT '95）算法 $\tilde O({\epsilon^{-10}})$ 的运行时间。对于四边形和五边形，我们将 Fischer 和 Kwek（eCOLT '96）所达到的 $O({\epsilon^{-12}})$ 运行时间分别改进为 $\tilde O({\epsilon^{-8}})$ 和 $\tilde O({\epsilon^{-10}})$。我们还为均匀分布下的凸集设计了一个真不可知学习器……（摘要原文在此处被截断）

    arXiv:2510.18057v2 Announce Type: replace-cross  Abstract: We investigate the computational efficiency of agnostic learning for several fundamental geometric concept classes in the plane. While the sample complexity of agnostic learning is well understood, its time complexity has received much less attention. We study the class of triangles and, more generally, the class of convex polygons with $k$ vertices for small $k$, as well as the class of convex sets in a square. We present a proper agnostic learner for the class of triangles that has optimal sample complexity and runs in time $\tilde O({\epsilon^{-6}})$, improving on the algorithm of Dobkin and Gunopulos (COLT `95) that runs in time $\tilde O({\epsilon^{-10}})$. For 4-gons and 5-gons, we improve the running time from $O({\epsilon^{-12}})$, achieved by Fischer and Kwek (eCOLT `96), to $\tilde O({\epsilon^{-8}})$ and $\tilde O({\epsilon^{-10}})$, respectively.   We also design a proper agnostic learner for convex sets under the u
    
[^106]: 射频指纹识别的通用机器学习框架：综述

    A Generic Machine Learning Framework for Radio Frequency Fingerprinting: A Review

    [https://arxiv.org/abs/2510.09775](https://arxiv.org/abs/2510.09775)

    本综述提出了一种通用的机器学习射频指纹识别框架，该框架不依赖特定辐射源或信号类型，能够自动学习复杂指纹，性能优于传统方法。

    

    射频（RF）发射器的指纹识别通常涉及从其接收信号中提取独特的特征。对射频指纹识别（RFF）精细度要求最高的下游任务被称为特定辐射源识别（SEI），其目标是识别每一个单独的发射机。RFF和SEI拥有悠久的历史，在民用和国防领域有着众多应用，例如无线设备的物理层认证、射频取证、电子支援、电磁战等。近年来，机器学习（ML）RFF技术因其能够自动学习复杂指纹而日益流行。这类方法通常与辐射源或信号类型无关，与往往劳动密集、缺乏灵活性、且仅适用于特定辐射源类型或传输方案的传统RFF方法相比，具有更优越的性能。在本文中，我们……

    arXiv:2510.09775v4 Announce Type: replace  Abstract: Fingerprinting radio frequency (RF) emitters typically involves finding unique characteristics that are featured in their received signal. The downstream task that requires the most meticulous RF fingerprinting (RFF) is known as specific emitter identification (SEI), which entails recognising each \textit{individual} transmitter. RFF and SEI have a long history with numerous civilian and defence applications such as physical-layer authentication of wireless devices, RF forensics, electronic support, electromagnetic warfare, to name a few. In recent years, Machine Learning (ML) RFF techniques have become popular due to their ability to automatically learn intricate fingerprints. They are generally emitter or signal-type agnostic and deliver superior performance when compared to traditional RFF methods that are often labour-intensive, inflexible, and only applicable to a particular emitter type or transmission scheme. In this paper, we
    
[^107]: 超参数化神经网络中的可证明泛化

    Provable Generalization in Overparameterized Neural Nets

    [https://arxiv.org/abs/2508.17256](https://arxiv.org/abs/2508.17256)

    该论文提出基于注意力矩阵有效秩的新容量度量，证明由此导出的泛化界与大型语言模型的经验缩放定律相吻合，表明注意力的谱性质而非参数数量可能是解释超参数化神经网络泛化能力的关键。

    

    深度神经网络通常包含远超训练样本数量的参数，但它们在实践中仍然能够很好地泛化。经典的复杂度度量（如VC维或PAC-Bayes界）在这种超参数化情况下通常会变得空洞，难以解释Transformer等模型在经验上的成功。在这项工作中，我基于注意力矩阵的有效秩，为基于注意力的模型探索了一种替代性的容量概念。其直觉是：尽管参数数量巨大，但注意力的功能性维度往往要低得多。我证明了这个量可以导出一个泛化界，其对样本量的依赖关系（在对数因子范围内）与在大语言模型中观察到的经验缩放定律相匹配。虽然这一分析并非超参数化学习的完整理论，但它提供了证据表明，注意力的谱性质（而非参数数量）……（原文摘要在此处截断）

    arXiv:2508.17256v2 Announce Type: replace-cross  Abstract: Deep neural networks often contain far more parameters than training examples, yet they still manage to generalize well in practice. Classical complexity measures such as VC-dimension or PAC-Bayes bounds usually become vacuous in this overparameterized regime, offering little explanation for the empirical success of models like Transformers. In this work, I explore an alternative notion of capacity for attention-based models, based on the effective rank of their attention matrices. The intuition is that, although the parameter count is enormous, the functional dimensionality of attention is often much lower. I show that this quantity leads to a generalization bound whose dependence on sample size matches empirical scaling laws observed in large language models, up to logarithmic factors. While the analysis is not a complete theory of overparameterized learning, it provides evidence that spectral properties of attention, rather 
    
[^108]: 解纠缠特征重要性

    Disentangled Feature Importance

    [https://arxiv.org/abs/2507.00260](https://arxiv.org/abs/2507.00260)

    提出解纠缠特征重要性（DFI）方法，利用熵最优传输将白化协变量与独立高斯潜在坐标耦合，从而在协变量共享预测信号时将重要性公平地归因到各个协变量，并将经典的解释方差归因规则扩展到非线性回归。

    

    当协变量共享预测信号时，特征重要性归因是一项具有挑战性的任务，因为增量式的度量方法可能给每个协变量分配极少的重要性。我们提出了解纠缠特征重要性（DFI），这是一种依赖于几何结构的总体度量方法，能够将共享信号归因到各个协变量上。DFI 使用熵正则化最优传输将白化后的协变量与独立的高斯潜在坐标进行耦合，测量潜在坐标的重要性，并通过解码器敏感性将重要性传递回观测到的协变量。在理论方面，我们针对强对数凹的白化协变量，在不同的正则化水平下建立了解码器敏感性和归因分数的一致界。对于高斯协变量，解码器是线性的，此时 DFI 将经典的解释方差归因规则扩展到了非线性回归场景。当拥有 $n$ 个留出的评估观测样本时，在拟合协方差的条件下，估计量是渐近线性的，当……（摘要原文在此处被截断）

    arXiv:2507.00260v4 Announce Type: replace-cross  Abstract: Feature importance attribution is challenging when covariates share predictive signal, as incremental measures can assign little importance to each. We introduce disentangled feature importance (DFI), a geometry-dependent population measure that attributes shared signal to individual covariates. DFI uses entropic optimal transport to couple whitened covariates with independent Gaussian latent coordinates, measures their importance, and transfers it to observed covariates through decoder sensitivities. Theoretically, we establish uniform bounds on decoder sensitivities and attributed scores for strongly log-concave whitened covariates across regularization levels. For Gaussian covariates, the decoder is linear, and DFI extends the classical explained-variance attribution rule to nonlinear regression. With $n$ held-out evaluation observations, the estimators are asymptotically linear conditional on the fitted covariance when the 
    
[^109]: 深度的计算优势：用梯度下降学习高维层次函数

    The Computational Advantage of Depth: Learning High-Dimensional Hierarchical Functions with Gradient Descent

    [https://arxiv.org/abs/2502.13961](https://arxiv.org/abs/2502.13961)

    本文提出一类具有潜在子空间维度层次结构的高斯层次目标函数，从理论上证明梯度下降驱动的特征学习能逐级降低有效维度，使深度网络以远少于浅层网络的样本量学习高维层次函数。

    

    理解通过梯度下降（GD）训练的深度神经网络相比浅层模型的优势仍然是一个开放的理论挑战。在本文中，我们引入了一类目标函数（单指标和多指标高斯层次目标），其中包含了潜在子空间维度的层次结构。这一框架使我们能够在高维极限下解析地研究深度网络相比浅层网络的学习动态与泛化性能。具体而言，我们的主要定理表明，基于梯度下降的特征学习能够逐级降低有效维度，将一个高维问题转化为一系列更低维度的问题。这使得学习目标函数所需的样本数量远少于浅层网络所需的样本数量。虽然这些结果是在受控的训练设置下证明的，我们也讨论了更常见的训练过程。

    arXiv:2502.13961v5 Announce Type: replace-cross  Abstract: Understanding the advantages of deep neural networks trained by gradient descent (GD) compared to shallow models remains an open theoretical challenge. In this paper, we introduce a class of target functions (single and multi-index Gaussian hierarchical targets) that incorporate a hierarchy of latent subspace dimensionalities. This framework enables us to analytically study the learning dynamics and generalization performance of deep networks compared to shallow ones in the high-dimensional limit. Specifically, our main theorem shows that feature learning with GD successively reduces the effective dimensionality, transforming a high-dimensional problem into a sequence of lower-dimensional ones. This enables learning the target function with drastically fewer samples than are expected to be needed with shallow networks. While the results are proven in a controlled training setting, we also discuss more common training procedures
    
[^110]: 基于切片最优传输的光速几何数据集距离

    Lightspeed Geometric Dataset Distance via Sliced Optimal Transport

    [https://arxiv.org/abs/2501.18901](https://arxiv.org/abs/2501.18901)

    提出了一种无需训练、模型与嵌入无关的数据集距离度量 s-OTDD，通过矩变换投影将数据集投影到一维分布并利用一维最优传输闭式解，实现对类别数量变化和不相交标签集鲁棒的近线性时间数据集比较。

    

    我们提出了切片最优传输数据集距离，这是一种模型无关、嵌入无关的数据集比较方法，无需任何训练，对类别数量的变化具有鲁棒性，并能处理不相交的标签集合。其核心创新是矩变换投影，该方法将表示为特征分布的标签映射为一个实数。利用 MTP，我们推导出一种数据点投影，可将数据集转换为一维分布。s-OTDD 被定义为投影分布之间关于随机投影参数的期望 Wasserstein 距离。借助一维最优传输的闭式解，s-OTDD 在数据点数量和特征维度上实现了（近）线性计算复杂度，且与类别数量无关。凭借其具有几何意义的投影，s-OTDD 与任务/模型训练表现呈强相关（原摘要在此处截断）。

    arXiv:2501.18901v3 Announce Type: replace-cross  Abstract: We introduce sliced optimal transport dataset distance (s-OTDD), a model-agnostic, embedding-agnostic approach for dataset comparison that requires no training, is robust to variations in the number of classes, and can handle disjoint label sets. The core innovation is Moment Transform Projection (MTP), which maps a label, represented as a distribution over features, to a real number. Using MTP, we derive a data point projection that transforms datasets into one-dimensional distributions. The s-OTDD is defined as the expected Wasserstein distance between the projected distributions, with respect to random projection parameters. Leveraging the closed form solution of one-dimensional optimal transport, s-OTDD achieves (near-)linear computational complexity in the number of data points and feature dimensions and is independent of the number of classes. With its geometrically meaningful projection, s-OTDD strongly correlates with t
    
[^111]: 随机特征表示提升

    Random Feature Representation Boosting

    [https://arxiv.org/abs/2501.18283](https://arxiv.org/abs/2501.18283)

    RFRBoost是一种基于提升理论构建深度残差随机特征神经网络的新方法，通过逐层用随机特征学习网络表示的函数梯度，在保持凸优化优势的同时显著提升性能，优于单层RFNN和端到端训练的MLP ResNet。

    

    我们提出了随机特征表示提升（RFRBoost），这是一种利用提升理论构建深度残差随机特征神经网络（RFNN）的新方法。RFRBoost在每一层使用随机特征来学习网络表示的函数梯度，在保持RFNN凸优化优势的同时提升性能。在均方误差（MSE）损失的情况下，我们获得了使用随机特征进行贪心逐层提升的闭式解。对于一般损失函数，我们证明了拟合随机特征残差块可以归结为求解一个二次约束最小二乘问题。通过在回归和分类的表格数据集上进行大量数值实验，我们表明RFRBoost显著优于单层RFNN，并且在RFNN通常适用的小到中等规模场景下，其平均排名优于端到端训练的MLP ResNet。

    arXiv:2501.18283v5 Announce Type: replace-cross  Abstract: We introduce Random Feature Representation Boosting (RFRBoost), a novel method for constructing deep residual random feature neural networks (RFNNs) using boosting theory. RFRBoost uses random features at each layer to learn the functional gradient of the network representation, enhancing performance while preserving the convex optimization benefits of RFNNs. In the case of MSE loss, we obtain closed-form solutions to greedy layer-wise boosting with random features. For general loss functions, we show that fitting random feature residual blocks reduces to solving a quadratically constrained least squares problem. Through extensive numerical experiments on tabular datasets for both regression and classification, we show that RFRBoost significantly outperforms single-layer RFNNs and ranks better on average than end-to-end trained MLP ResNets in the small- to medium-scale regime where RFNNs are typically applied. Moreover, RFRBoos
    
[^112]: 通过等保序校准实现稳定的逆概率加权

    Stabilized Inverse Probability Weighting via Isotonic Calibration

    [https://arxiv.org/abs/2411.06342](https://arxiv.org/abs/2411.06342)

    提出了一种基于等保序回归变体的后验校准算法，利用专门设计的损失函数从交叉拟合的倾向性得分估计中生成校准良好且稳定的逆倾向性权重，从而提升平均处理效应双重稳健估计器的性能。

    

    基于估计倾向性得分的逆概率加权在因果推断的估计方法中被广泛用于调整混杂偏差。然而，直接对倾向性得分估计取倒数可能导致不稳定、偏差和过大的方差，这源于逆权重过大，尤其是在处理分配重叠有限的情况下。在本工作中，我们提出了一种针对逆倾向性权重的后验校准算法，该算法能够从用户提供的交叉拟合倾向性得分估计中生成校准良好且稳定的权重。我们的方法采用了等保序回归的一种变体，其损失函数专门针对逆倾向性权重设计。通过理论分析和实证研究，我们证明等保序校准能够提高平均处理效应双重稳健估计器的性能。

    arXiv:2411.06342v4 Announce Type: replace-cross  Abstract: Inverse weighting with an estimated propensity score is widely used by estimation methods in causal inference to adjust for confounding bias. However, directly inverting propensity score estimates can lead to instability, bias, and excessive variability due to large inverse weights, especially when treatment overlap is limited. In this work, we propose a post-hoc calibration algorithm for inverse propensity weights that generates well-calibrated, stabilized weights from user-supplied, cross-fitted propensity score estimates. Our approach employs a variant of isotonic regression with a loss function specifically tailored to the inverse propensity weights. Through theoretical analysis and empirical studies, we demonstrate that isotonic calibration improves the performance of doubly robust estimators of the average treatment effect.
    
[^113]: 随机矩阵理论视角下的学习特征谱与渐近泛化能力研究

    A Random Matrix Theory Perspective on the Spectrum of Learned Features and Asymptotic Generalization Capabilities

    [https://arxiv.org/abs/2410.18938](https://arxiv.org/abs/2410.18938)

    该论文利用随机矩阵理论严格证明了两层神经网络在单次激进梯度下降后的权重等价于各向同性尖峰随机特征模型，并推导出特征协方差矩阵的确定性等价描述，从而精确刻画了训练对渐近特征谱的影响及其与泛化能力的关系。

    

    神经网络的一个关键特性是其在训练过程中适应数据的能力。然而，目前我们对特征学习及其与泛化之间关系的数学理解仍然有限。在本工作中，我们对全连接两层神经网络在经过单次但激进（大幅）的梯度下降步骤后如何适应目标函数进行了随机矩阵分析。在大批量规模的极限下，我们严格证明了更新后的权重与各向同性尖峰随机特征模型在算子范数意义下的等价性。对于该模型，我们推导出了特征经验协方差矩阵的确定性等价描述，该描述由某些低维算子表示。这使我们能够精确刻画训练对渐近特征谱的影响，特别是为特征谱主体（bulk）如何随训练变化提供了理论依据。

    arXiv:2410.18938v2 Announce Type: replace-cross  Abstract: A key property of neural networks is their capacity to adapt to data during training. Yet, our current mathematical understanding of feature learning and its relationship to generalization remains limited. In this work, we provide a random matrix analysis of how fully-connected two-layer neural networks adapt to the target function after a single, but aggressive, gradient descent step. We rigorously establish the equivalence between the updated weights and an isotropic spiked random feature model in operator norm, in the limit of large batch size. For the latter model, we derive a deterministic equivalent description of the feature empirical covariance matrix in terms of certain low-dimensional operators. This allows us to sharply characterize the impact of training on the asymptotic feature spectrum, and in particular, provides a theoretical grounding for how the bulk of the feature spectrum changes with training. The determin
    
[^114]: Oja可塑性规则克服了生物约束下训练神经网络的挑战

    Oja's plasticity rule overcomes challenges of training neural networks under biological constraints

    [https://arxiv.org/abs/2408.08408](https://arxiv.org/abs/2408.08408)

    将Oja可塑性规则融入误差驱动训练，无需精心设计的工程技巧即可在前馈和循环网络中实现稳定高效的学习，从而克服生物约束下训练神经网络的挑战。

    

    深度神经网络通过精心设计的训练策略取得了令人瞩目的性能。然而，这些方法在生物神经回路中缺乏对应机制，它们严重依赖非局部误差归因、精确的初始化、归一化层、批处理以及大规模数据集。在缺乏这些工程化手段时，生物学上更合理的可塑性规则（如随机反馈对齐）常常面临不稳定和权重无界增长的问题，而Hebbian类型的方案则无法提供面向目标的误差归因。在本研究中，我们证明将Oja可塑性规则融入误差驱动的训练中，可以在前馈和循环架构中实现稳定、高效的学习，从而无需依赖精心设计的工程技巧。我们的结果表明，Oja规则能够保留更丰富的激活子空间，缓解信号爆炸或消失问题，并提升循环网络的短期记忆能力。

    arXiv:2408.08408v4 Announce Type: replace-cross  Abstract: Deep neural networks have achieved impressive performance through carefully engineered training strategies. Nonetheless, such methods lack parallels in biological neural circuits, relying heavily on non-local credit assignment, precise initialization, normalization layers, batch processing, and large datasets. Biologically more plausible plasticity rules, such as random feedback alignment, often suffer from instability and unbounded weight growth without these engineered methods, while Hebbian-type schemes fail to provide goal-oriented credit. In this study, we demonstrate that incorporating Oja's plasticity rule into error-driven training yields stable, efficient learning in feedforward and recurrent architectures, obviating the need for carefully engineered tricks. Our results show that Oja's rule preserves richer activation subspaces, mitigates exploding or vanishing signals, and improves short-term memory in recurrent netwo
    
[^115]: 无穷维马氏距离及其在核化新颖性检测中的应用

    Infinite-dimensional Mahalanobis Distance with Applications to Kernelized Novelty Detection

    [https://arxiv.org/abs/2407.11873](https://arxiv.org/abs/2407.11873)

    本研究将经典马氏距离通过 Cameron-Martin 范数推广到无穷维巴拿赫空间，提出了无基、数据驱动且适用于非单射协方差算子的方差范数异常检测方法，并将其应用于核化新颖性检测。

    

    马氏距离是一种经典工具，用于度量 ℝ^d 中点与点之间经协方差调整后的距离。在本工作中，我们通过将马氏距离重新解释为与概率测度相关联的 Cameron-Martin 范数，将其概念推广到可分巴拿赫空间。这一方法通过所谓的方差范数，给出了一种无基的、数据驱动的异常距离概念，该范数可以自然地利用样本的经验测度进行估计。我们的框架推广了经典的 ℝ^d、函数型 (L^2[0,1])^d 以及核化设置；重要的是，它还涵盖了非单射的协方差算子。我们证明了方差范数在数据的可逆有界线性变换下保持不变，从而推广了此前仅限于酉算子的结果。在希尔伯特空间设置中，我们将方差范数与协方差算子的再生核希尔伯特空间（RKHS）联系起来，并建立了……（摘要原文在此处截断）

    arXiv:2407.11873v4 Announce Type: replace-cross  Abstract: The Mahalanobis distance is a classical tool used to measure the covariance-adjusted distance between points in $\mathbb{R}^d$. In this work, we extend the concept of Mahalanobis distance to separable Banach spaces by reinterpreting it as a Cameron-Martin norm associated with a probability measure. This approach leads to a basis-free, data-driven notion of anomaly distance through the so-called variance norm, which can naturally be estimated using empirical measures of a sample. Our framework generalizes the classical $\mathbb{R}^d$, functional $(L^2[0,1])^d$, and kernelized settings; importantly, it incorporates non-injective covariance operators. We prove that the variance norm is invariant under invertible bounded linear transformations of the data, extending previous results which are limited to unitary operators. In the Hilbert space setting, we connect the variance norm to the RKHS of the covariance operator, and establis
    
[^116]: 从因子实验中识别单处理估计量

    Identifying Single-Treatment Estimands from Factorial Experiments

    [https://arxiv.org/abs/2405.09797](https://arxiv.org/abs/2405.09797)

    本文提出了个体层面同质性和结构线性等两类假设条件，证明在这些条件下仅凭因子实验数据即可识别单处理估计量，弥补了因子实验通常无法推断单一处理效应的空白。

    

    因子实验被认为可以让研究者分别研究多种处理，从而避免进行多个独立随机对照试验的成本。然而，一般情况下，即使拥有来自同一人群的观测数据，因子实验也无法识别单处理估计量。本文研究了当一种处理被随机分配、而另一种处理保持其自然取值时，因子实验能够为我们提供关于结果的哪些信息。我首先考虑了两类足以实现点识别的假设：函数性假设和结构性假设。在函数性假设中，个体层面的同质性（即对每个个体而言，一种处理的效应在另一种处理的每个水平上都相同）使得仅凭因子实验即可识别平均处理效应。此外，在结构线性假设下，即当潜在结果服从线性模型时……（摘要原文在此处截断）

    arXiv:2405.09797v4 Announce Type: replace-cross  Abstract: Factorial experiments are thought to allow researchers to study several treatments individually, thereby avoiding the cost of conducting separate randomized controlled trials. However, factorial experiments do not, in general, identify single-treatment estimands, even when observational data from the same population are available. In this paper, I study what factorial experiments can tell us about the outcome when one treatment is assigned and the other is left at its natural value. I first consider two types of assumptions sufficient for point identification, functional and structural. Among the functional assumptions, individual-level homogeneity, i.e., when the effect of one treatment is the same at every level of the other for each individual, allows for the identification of average treatment effects from factorial experiments alone. Furthermore, under structural linearity, i.e., when potential outcomes follow a linear mod
    
[^117]: 具有无碰撞支持的稀疏多参考对齐问题的极小极大最优估计

    Minimax-optimal estimation for sparse multi-reference alignment with collision-free signals

    [https://arxiv.org/abs/2312.07839](https://arxiv.org/abs/2312.07839)

    本文针对支持集无碰撞且包含在长度不超过环境维度一半的循环弧内的稀疏信号，证明了 DMRA 模型下信号估计的极小极大最优样本复杂度。

    

    二面体多参考对齐（DMRA）问题旨在从在均匀随机循环平移与反射这一潜在作用下的重复观测中恢复未知信号，同时观测中存在高强度加性噪声 σ。它是著名的冷冻电镜（cryo EM）模型的一个更易处理的版本。在关键的高噪声区间，已知其样本复杂度按 σ^6 的规模增长。最近的研究表明，对于稀疏信号这一具有实际重要性的情形，最大似然估计器的样本复杂度随噪声水平渐近按 σ^4 增长。在这项工作中，我们研究了一类稀疏信号在 DMRA 模型下信号估计的极小极大最优性，这类信号具有无碰撞的支持集，且该支持集包含在长度至多为环境维度一半的循环弧内。特别地，该信号类涵盖了“稀释的”一般信号的情形。

    arXiv:2312.07839v2 Announce Type: replace-cross  Abstract: The Dihedral Multi-Reference Alignment (DMRA) problem aims at the recovery of an unknown signal from repeated observations under the latent action of uniform random cyclic shifts and reflections, in the presence of additive noise of high intensity $\sigma$. It is a more tractable version of the celebrated cryo EM model. In the crucial high noise regime, it is known that its sample complexity scales as $\sigma^6$. Recent investigations have shown that for the practically significant setting of sparse signals, the sample complexity of the maximum likelihood estimator asymptotically scales with the noise level as $\sigma^4$. In this work, we investigate minimax optimality for signal estimation under the DMRA model for a class of sparse signals having collision-free supports contained in a cyclic arc of length at most half the ambient dimension. In particular, this signal class covers the setting of generic signals of \textit{dilut
    
[^118]: 一种用于参数化众数回归的隐函数学习方法

    An implicit function learning approach for parametric modal regression

    [https://arxiv.org/abs/2002.06195](https://arxiv.org/abs/2002.06195)

    提出了一种基于隐函数定理的参数化众数回归算法，能够学习多值函数、产生条件众数，并可良好扩展到高维输入。

    

    对于多值函数——例如当给定输入时目标变量的条件分布呈多峰分布的情况——标准回归方法并不总是理想的，因为它们提供的是条件均值。众数回归算法通过寻找条件众数来解决这一问题。然而，现有的众数回归方法大多是非参数化的，因此难以扩展。此外，参数化近似器（如神经网络）有助于学习输入与目标之间的复杂关系。在这项工作中，我们提出了一种参数化众数回归算法。我们利用隐函数定理设计了一个目标函数，用于学习输入和目标上的联合函数。我们在多个合成问题上通过实验证明了我们的方法：(i) 能够学习多值函数并产生条件众数，(ii) 能够良好地扩展到高维输入，(iii) 对于某些单峰问题甚至可能更加有效。

    arXiv:2002.06195v3 Announce Type: replace-cross  Abstract: For multi-valued functions---such as when the conditional distribution on targets given the inputs is multi-modal---standard regression approaches are not always desirable because they provide the conditional mean. Modal regression algorithms address this issue by instead finding the conditional mode(s). Most, however, are nonparametric approaches and so can be difficult to scale. Further, parametric approximators, like neural networks, facilitate learning complex relationships between inputs and targets. In this work, we propose a parametric modal regression algorithm. We use the implicit function theorem to develop an objective, for learning a joint function over inputs and targets. We empirically demonstrate on several synthetic problems that our method (i) can learn multi-valued functions and produce the conditional modes, (ii) scales well to high-dimensional inputs, and (iii) can even be more effective for certain uni-moda
    
[^119]: Dyna中基于频率的搜索控制

    Frequency-based Search-control in Dyna

    [https://arxiv.org/abs/2002.05822](https://arxiv.org/abs/2002.05822)

    该论文基于香农采样定理提出了一种新颖的Dyna搜索控制策略，通过搜索值函数的高频区域来生成模拟经验，从而提升基于模型强化学习的样本效率。

    

    基于模型的强化学习已被实证证明是提高样本效率的一种成功策略。特别是，Dyna是一种优雅的基于模型的架构，它将学习与规划相结合，在使用模型方面提供了巨大的灵活性。Dyna中最重要的组件之一被称为搜索控制，指的是生成状态或状态-动作对的过程，我们从这些状态或状态-动作对中查询模型以获取模拟经验。搜索控制对于提高学习效率至关重要。在这项工作中，我们通过搜索值函数的高频区域，提出了一种简单而新颖的搜索控制策略。我们的主要直觉建立在信号处理中的香农采样定理之上，该定理表明高频信号需要更多样本才能重构。我们通过实证表明，高频函数更难逼近。这提示了一种搜索控制策略……

    arXiv:2002.05822v2 Announce Type: replace-cross  Abstract: Model-based reinforcement learning has been empirically demonstrated as a successful strategy to improve sample efficiency. In particular, Dyna is an elegant model-based architecture integrating learning and planning that provides huge flexibility of using a model. One of the most important components in Dyna is called search-control, which refers to the process of generating state or state-action pairs from which we query the model to acquire simulated experiences. Search-control is critical in improving learning efficiency. In this work, we propose a simple and novel search-control strategy by searching high frequency regions of the value function. Our main intuition is built on Shannon sampling theorem from signal processing, which indicates that a high frequency signal requires more samples to reconstruct. We empirically show that a high frequency function is more difficult to approximate. This suggests a search-control str
    
[^120]: 基于上下文感知动态图卷积网络的高光谱图像分类

    Hyperspectral Image Classification With Context-Aware Dynamic Graph Convolutional Network

    [https://arxiv.org/abs/1909.11953](https://arxiv.org/abs/1909.11953)

    提出了一种上下文感知的动态图卷积网络方法，通过动态利用像素间的上下文关系，克服了传统空间上下文方法在类别边界等复杂区域分类不准的缺陷，实现更精确的高光谱图像分类。

    

    在高光谱图像（HSI）分类中，空间上下文已被证明对实现优异性能具有重要意义。然而，传统的基于空间上下文的方法简单地假设空间上相邻的像素应属于相同的地表覆盖类别，因此它们在复杂情况下往往无法正确发现像素之间的上下文关系，从而导致在某些不规则或不均匀区域（如类别边界）上的分类结果不够理想。为了解决这一缺陷，我们基于最近提出的图卷积网络（GCN）开发了一种新的HSI分类方法，因为它能够灵活地编码任意结构的非欧几里得数据之间的关系。与传统GCN不同，我们的方法采用了两种新颖的策略来进一步挖掘上下文关系，以实现精确的HSI分类。首先，由于传统GCN的感受野是（摘要在此处被截断）……

    arXiv:1909.11953v2 Announce Type: replace  Abstract: In hyperspectral image (HSI) classification, spatial context has demonstrated its significance in achieving promising performance. However, conventional spatial context-based methods simply assume that spatially neighboring pixels should correspond to the same land-cover class, so they often fail to correctly discover the contextual relations among pixels in complex situations, and thus leading to imperfect classification results on some irregular or inhomogeneous regions such as class boundaries. To address this deficiency, we develop a new HSI classification method based on the recently proposed Graph Convolutional Network (GCN), as it can flexibly encode the relations among arbitrarily structured non-Euclidean data. Different from traditional GCN, there are two novel strategies adopted by our method to further exploit the contextual relations for accurate HSI classification. First, since the receptive field of traditional GCN is o
    
[^121]: 基于函数值动作空间的强化学习用于偏微分方程控制

    Reinforcement Learning with Function-Valued Action Spaces for Partial Differential Equation Control

    [https://arxiv.org/abs/1806.06931](https://arxiv.org/abs/1806.06931)

    本文提出“动作描述符”概念，使强化学习能够处理具有连续高维动作空间的偏微分方程控制问题，并从理论和实验上证明了相比传统方法具有更高的样本效率。

    

    近期的研究表明，强化学习（RL）是控制由偏微分方程（PDE）描述的动力学系统的一种有前景的方法。本文展示了如何使用强化学习来解决更一般的偏微分方程控制问题，这类问题具有连续的高维动作空间，且动作维度之间存在空间关系。特别是，我们提出了动作描述符（action descriptors）的概念，它可以对空间扩展的动作维度之间的规律性进行编码，使智能体能够控制高维动作偏微分方程。我们提供了理论证据，表明与传统的单独处理每个动作维度且不显式利用动作空间空间规律性的方法相比，该方法可以具有更高的样本效率。随后，动作描述符方法被应用于深度确定性策略梯度算法中。在两个偏微分方程控制问题上的实验中，动作维度高达256维。

    arXiv:1806.06931v2 Announce Type: replace-cross  Abstract: Recent work has shown that reinforcement learning (RL) is a promising approach to control dynamical systems described by partial differential equations (PDE). This paper shows how to use RL to tackle more general PDE control problems that have continuous high-dimensional action spaces with spatial relationship among action dimensions. In particular, we propose the concept of action descriptors, which encode regularities among spatially-extended action dimensions and enable the agent to control high-dimensional action PDEs. We provide theoretical evidence suggesting that this approach can be more sample efficient compared to a conventional approach that treats each action dimension separately and does not explicitly exploit the spatial regularity of the action space. The action descriptor approach is then used within the deep deterministic policy gradient algorithm. Experiments on two PDE control problems, with up to 256-dimensi
    
[^122]: 深度学习网络的几何结构和全局${\mathcal L}^2$最小化器的构建

    Geometric structure of Deep Learning networks and construction of global ${\mathcal L}^2$ minimizers. (arXiv:2309.10639v1 [cs.LG])

    [http://arxiv.org/abs/2309.10639](http://arxiv.org/abs/2309.10639)

    本文提供了深度学习网络结构的几何解释，并且构建了全局最小化器族，该族能够全局最小化成本函数。此外，还确定了各种退化局部最小值。

    

    本文提供了对深度学习（DL）网络结构的几何解释，该网络具有$L$个隐藏层，斜坡激活函数，${\mathcal L}^2$ Schatten类（或Hilbert-Schmidt）成本函数，以及相等维度$Q\geq1$的输入和输出空间${\mathbb R}^Q$。隐藏层也定义在${\mathbb R}^{Q}$的空间上。我们利用我们最新的关于浅层神经网络的结果，在$L\geq Q$的情况下构造了一个明确的最小化器族，该族能够全局最小化成本函数，并且我们证明这个族是退化的。在这里提到的上下文中，DL网络的隐藏层通过对训练输入的递归截断映射的应用来“整理”训练输入，以最小化噪声与信号的比率。此外，我们确定了$2^Q-1$个不同的退化局部最小值。

    In this paper, we provide a geometric interpretation of the structure of Deep Learning (DL) networks, characterized by $L$ hidden layers, a ramp activation function, an ${\mathcal L}^2$ Schatten class (or Hilbert-Schmidt) cost function, and input and output spaces ${\mathbb R}^Q$ with equal dimension $Q\geq1$. The hidden layers are defined on spaces ${\mathbb R}^{Q}$, as well. We apply our recent results on shallow neural networks to construct an explicit family of minimizers for the global minimum of the cost function in the case $L\geq Q$, which we show to be degenerate. In the context presented here, the hidden layers of the DL network "curate" the training inputs by recursive application of a truncation map that minimizes the noise to signal ratio of the training inputs. Moreover, we determine a set of $2^Q-1$ distinct degenerate local minima of the cost function.
    
[^123]: 异质性处理效应的因果等保校准方法

    Causal isotonic calibration for heterogeneous treatment effects. (arXiv:2302.14011v2 [stat.ML] UPDATED)

    [http://arxiv.org/abs/2302.14011](http://arxiv.org/abs/2302.14011)

    提出了因果等保校准方法及其数据有效的变体交叉校准，这两种方法都能快速稳健地校准异质性处理效应的预测器，而且可以应用于任何黑盒学习算法。

    

    本文提出一种新的非参数方法——因果等保校准方法，用于校准异质性处理效应的预测器。此外，我们还介绍了交叉校准，这是一种数据有效的校准变体，消除了保留校准集的需要。交叉校准利用交叉拟合的预测器，并使用所有可用数据生成一个单一的校准预测器。在不要求单调性的弱条件下，我们证明了因果等保校准和交叉校准都能实现快速双重稳健校准速率，只要利用类似意义下精确估计了倾向得分或后果回归。这种因果等保校准器可以包装在任何黑盒学习算法周围，提供强健和分布自由的校准保证，同时保持预测性能。

    We propose causal isotonic calibration, a novel nonparametric method for calibrating predictors of heterogeneous treatment effects. Furthermore, we introduce cross-calibration, a data-efficient variant of calibration that eliminates the need for hold-out calibration sets. Cross-calibration leverages cross-fitted predictors and generates a single calibrated predictor using all available data. Under weak conditions that do not assume monotonicity, we establish that both causal isotonic calibration and cross-calibration achieve fast doubly-robust calibration rates, as long as either the propensity score or outcome regression is estimated accurately in a suitable sense. The proposed causal isotonic calibrator can be wrapped around any black-box learning algorithm, providing robust and distribution-free calibration guarantees while preserving predictive performance.
    

