# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Which Observations Should AI Label? Optimal Query Strategy for Optimal Statistical Inference](https://arxiv.org/abs/2612.39758) | 本文提出了一个统一框架，证明了对查询所得AI合成标签的最优利用方式可达到半参数效率界，并推导出形如注水法则的最优查询策略——在有限预算下优先查询合成标签信息量最大的观测单元。 |
| [^2] | [Calibration Without a Calibration Set: Analytic Leave-One-Out Temperature Scaling for Ridge Classifiers](https://arxiv.org/abs/2612.39656) | 该论文提出了一种无需校准集的解析校准框架，通过从单次岭回归拟合中解析恢复精确的留一预测，并最小化留一负对数似然来联合优化正则化强度与温度缩放因子，从而高效地校准岭分类器的预测置信度。 |
| [^3] | [Trajectory-Adaptive Stopping Rules for Muon and its Variants](https://arxiv.org/abs/2612.39558) | 本文为 Muon 及其变体提出了基于轨迹自适应置信序列的停止规则，使其无需直接观测平均梯度范数即可在规定精度得到认证时立即停止训练。 |
| [^4] | [Renewable sparse tensor-on-tensor regression with modewise subspace correction](https://arxiv.org/abs/2612.39497) | 该论文提出MRT-SC方法，通过逐模态子空间修正构建半正定Gram替代矩阵，避免历史Gram矩阵的二次存储成本，实现流式数据下稀疏张量对张量回归的高效可更新估计，并给出分离各类误差来源的有限样本理论保证。 |
| [^5] | [Learning Theory of Mini-Batch SGD for Two-Layer Kolmogorov-Arnold Networks](https://arxiv.org/abs/2612.39443) | 本文为双层Kolmogorov-Arnold网络的小批量SGD建立了统一学习理论，覆盖所有批量大小（含标准SGD和全批量GD作为特例），并给出了高概率优化误差界 $\widetilde{\mathcal O}(1/(\gamma^2\eta T))$ 与总体风险界 $\widetilde{\mathcal O}(1/(\gamma^2n))$。 |
| [^6] | [Active Estimation and Inference for Logistic Regression with Imbalanced Data](https://arxiv.org/abs/2612.39416) | 该论文提出一种两阶段主动采样算法，通过在估计的贝叶斯决策边界附近采集标签来缓解类别严重不平衡下逻辑回归费希尔信息的退化，同时揭示了无标签池中有信息观测的稀缺会引起估计精度的相变。 |
| [^7] | [Least Squares for Robust Value Function Learning](https://arxiv.org/abs/2612.39376) | 该论文提出将条件扩散模型的转移建模与稳健价值学习相分离的框架，通过最小二乘方式最小化经验 Bellman 残差来估计 KL、TV、W₂ 和 χ² 模糊集下的稳健最优动作价值函数，并在无需 Bellman 完备性假设的条件下建立了非渐近误差界。 |
| [^8] | [Hidden Probabilistic Structures in Depth-2 Neural Networks](https://arxiv.org/abs/2612.39320) | 该论文受统计力学系综思想启发，揭示了tanh激活的深度为2神经网络中隐藏的概率结构，为高斯加权厄米特基和广义傅里叶基构造了精确表示，其中网络参数被显式表达为独立高斯随机坐标的函数。 |
| [^9] | [Learning Random Diffeomorphisms and Stochastic Flow of Diffeomorphisms on Compact Manifolds](https://arxiv.org/abs/2612.39319) | 本文提出了在连通仿紧光滑流形上构造性地学习微分同胚随机流的方法，并证明了对于紧流形，理论上可以学习其单位连通分支中的任意随机微分同胚。 |
| [^10] | [A New Definition of True Negatives in Multiclass Classification](https://arxiv.org/abs/2612.39271) | 该论文指出传统真负例定义在多分类场景下会因TN比例膨胀而虚高性能指标，并提出TN$^\alpha$和TN$^\beta$两种新的真负例定义来修正这一问题。 |
| [^11] | [Bounded-Memory Dirichlet Process Posterior Sampling: Logarithmic Regret Where Parametric Approximations Stall](https://arxiv.org/abs/2612.39248) | 该论文提出了一种有界内存、常数时间的狄利克雷过程后验采样近似方法（结合无放回蓄水池采样与有限stick-breaking截断），在拉普拉斯参数化近似停滞失效的多峰、重尾老虎机奖励场景中实现了对数遗憾。 |
| [^12] | [Approval Is Not Discovery: When Can a Model of the Scientist Steer a Discovery Agent?](https://arxiv.org/abs/2612.39205) | 本文证明，以“与科学家意见一致率”来认证AI审查模型的标准存在缺陷——它可以放行一个仅凭表面合理性判断、准确率更低的预测器，却拒绝一个能完全正确预测实验结果的模型，因此基于一致性的认证无法保证科学发现决策的质量。 |
| [^13] | [Probabilistic Robust Multi-Objective Bayesian Optimization via Path-wise Risk Measures of the Realized Front](https://arxiv.org/abs/2612.39133) | 针对概率鲁棒多目标贝叶斯优化中基于MVaR集合并集超体积评分的缺陷，本文提出了一种在联合噪声实现下评估所有设计、并对已实现前沿应用下尾风险泛函的路径级风险度量方法。 |
| [^14] | [Binary Imbalanced Classification under Random Classification Noise](https://arxiv.org/abs/2612.39080) | 该论文提出了一种在噪声率和少数类占比均未知的条件下，通过结合经验风险最小化与自适应细化程序来估计噪声率和少数类占比，从而在随机分类噪声下实现高召回率和高精确率二元不平衡分类的方法。 |
| [^15] | [When Combining Sources Improves Estimation but Hurts Retrieval](https://arxiv.org/abs/2612.39071) | 将独立信息源与少样本结合虽能改善对检索目标的估计，但因无关记录的竞争反而可能降低检索精确率，且这种反转效应随返回列表长度呈现两个阈值的变化规律。 |
| [^16] | [Distance to Drift for Financial Boundary Monitoring](https://arxiv.org/abs/2612.39067) | 本文提出“漂移距离”这一新方法，将序列与审查边界间的波动率缩放距离同突破概率、突破时间和监测优先级联系起来，并通过布朗基准与自适应边界校准，在150个金融序列上实现了对边界突破频率的精确控制。 |
| [^17] | [When Independent Noise Outranks Correlated Signal: Max-Selection Bias in Random Forests](https://arxiv.org/abs/2612.38959) | 随机森林的最大选择分裂机制在特征相关时会产生系统性偏差，使独立噪声特征赢得更多分裂并被误判为比相关信号特征更重要。 |
| [^18] | [Robust Operator Learning under Realistic Noise](https://arxiv.org/abs/2612.38722) | 本文提出通过匹配批量预测分布与含噪目标分布的训练方法，使神经算子在无需去噪步骤、架构改动或干净数据的情况下天然具备对现实噪声的鲁棒性。 |
| [^19] | [Regret Lower Bounds for Best-of-Both-Worlds Bandits under Self-Bounding Constraints](https://arxiv.org/abs/2612.38682) | 该论文证明了自约束条件下两全其美赌博机的最小最大遗憾下界，其与损坏水平相关的√(CS log(TΔ/C))项与Tsallis-INF算法已知上界的主项相匹配，并较已有下界结果有对数因子级别的改进。 |
| [^20] | [Optimal Spend Perturbation for Campaign Budget Allocation](https://arxiv.org/abs/2612.38547) | 该论文提出了最优投放扰动方法，通过零和随机投放扰动并优化其方差以平衡探索的即时成本与估计误差的降低，在响应漂移环境中持续获得比汤普森采样等方法更低的后悔。 |
| [^21] | [Optimal Sliced Wasserstein via Slicing Measures](https://arxiv.org/abs/2612.38371) | 该论文提出最优切片 Wasserstein (OSW) 距离，将切片分布推广为仅需给出 Wasserstein 距离下界的切片测度，并在此类测度上最大化投影传输代价，从而获得比经典正交基切片方法更紧的 Wasserstein 距离下界。 |
| [^22] | [Beyond Uniform Fisher Non-Degeneracy: Exploratory Compatible Regression for Policy Optimization](https://arxiv.org/abs/2612.38297) | 该论文放松了策略梯度全局收敛分析中普遍要求的均匀Fisher非退化性假设，提出在更新估计时从独立行为策略采样动作的探索性相容回归方法，使更新方向在次优平稳点处保持非零，从而改进策略优化。 |
| [^23] | [Threshold Kernels: How Discrete Jumps Govern Dense Low-Bit Training](https://arxiv.org/abs/2612.38260) | 该论文提出阈值核理论，揭示了直通估计训练中离散跳变（权重穿越阈值）的频率如何决定低比特神经网络训练的成功与否，并给出了稠密三层网络部署损失的收敛定律。 |
| [^24] | [Testing High-Dimensional Forecasts against Autoregressive Benchmarks](https://arxiv.org/abs/2612.38230) | 本文通过在Student-t冲击的GARCH递归标准冲击上进行分部积分，提出一个修正的预测包含统计量，纠正了高维预测相对于自回归基准（如HAR）样本外检验中因估计噪声方差计入不当而导致的中心偏移，并证明其一致渐近正态性且刻画了局部功效。 |
| [^25] | [Robust Federated Newton Methods via Convex Hull Search](https://arxiv.org/abs/2612.38183) | 该论文提出基于凸包搜索的两种联邦学习算法CHS和MCHS，将带凸包约束的分布式牛顿问题转化为权重优化问题，兼具快速收敛性和对异常设备的鲁棒性。 |
| [^26] | [Stochastic Bandit Convex Optimization with Blocking Constraints](https://arxiv.org/abs/2612.38178) | 该论文研究了带阻塞约束的随机赌臂凸优化问题，证明了最优基准可限制在全局极小点附近半径为 $2p\varepsilon$ 的球内，并据此提出了一种先学习低损失点、再用下置信界探索其邻域可行循环的算法，在满足阻塞约束的前提下有效控制遗憾。 |
| [^27] | [Learning Gaussian Mixture Models using PSD Density Fitting](https://arxiv.org/abs/2612.38154) | 该论文提出一种基于PSD密度拟合的算法，在无分离性假设下从样本中学习高斯混合模型的密度评估器，运行时间仅为 d^{poly(1/λ_min)log(1/ε)}，避免了以往算法对维度的指数依赖或对分量数的双指数依赖。 |
| [^28] | [The Price of Noise in Online Imitation Learning](https://arxiv.org/abs/2612.38141) | 该论文刻画了在线模仿学习中专家答案以概率 η 被腐蚀时的最优样本复杂度，证明所需轮次数为 log|Π|/ε 乘以噪声代价因子 (1−η+η min(κ,H/ε))/(1−η)²，且单一算法在期望和高概率下均可达到该界。 |
| [^29] | [TASK: Scalable Task-Aware Training Set Selection with Kernels](https://arxiv.org/abs/2612.38090) | TASK是一个基于核相似度的可扩展训练数据选择框架，通过地标样本的低秩核近似实现线性时间复杂度，可处理超过一亿样本的候选池，并在提升稀有类别覆盖的同时将选择时间降低数个数量级。 |
| [^30] | [Distribution-Free Regularity Bounds for Diffusion Models](https://arxiv.org/abs/2612.37978) | 本文刻画了扩散模型最优去噪预测器在复空间中的解析延拓半径与噪声尺度之间的精确权衡关系，确定了解析延拓失败的最坏情况概率的指数衰减率与多项式前因子，并证明最优欧氏空间解析半径按 σ(log d)/√d 随维数缩放。 |
| [^31] | [Source Alignment or Signal Strength? The Value of Side Information in Direction Estimation](https://arxiv.org/abs/2612.37971) | 该论文证明归一化 James-Stein 规则无需任何辅助信息即可在每个信号强度下达到已知长度时的极小极大遗憾速率，并且当均值垂直于源方向的分量平方长度可被渐近估计时，仅知道与源方向的夹角在局部上至少与知道长度同样有价值，可消除至少九分之八的主导性局部极小极大遗憾。 |
| [^32] | [Quickly approximating a learning algorithm while preserving its statistical rate](https://arxiv.org/abs/2612.37967) | 本文提出一种随机近似策略，通过在与完整参数集渐近等价的随机参数子集上进行优化，在保持快速收敛速率保证的同时，显著降低了具有良好统计性能的学习算法的拟合时间复杂度。 |
| [^33] | [Transformers Are Hard for Machines, Not Only for Circuits](https://arxiv.org/abs/2612.33089) | 本文证明计算 transformer 所需的 $LH \cdot N^{\omega-o(1)}$ 时间下界在允许算法根据计算值进行分支的 Word-RAM 模型（数值分支算法）中依然成立，从而将已有的算术电路复杂度下界扩展到更贴近真实机器的计算模型，回答了 Saha 等人提出的公开问题。 |
| [^34] | [When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation](https://arxiv.org/abs/2612.30107) | 本文证明，在共同输入上对候选模型与参考模型进行同步评估，可借助两者损失之差的轻尾性显著提升基于期望短缺（ES）的模型选择速率，达到独立评估在重尾边际损失下无法实现的最优极小极大遗憾。 |
| [^35] | [Learning rate selection for generalized Bayesian posteriors by covariance matching](https://arxiv.org/abs/2612.21191) | 本文提出通过协方差匹配来选择广义贝叶斯后验的学习率，最优学习率具有闭式解，能在计算成本远低于广义后验校准的情况下实现接近名义水平的可信区间覆盖率。 |
| [^36] | [Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case](https://arxiv.org/abs/2612.01230) | 本文首次确定了半离散情形下小批量最优传输中期望批量计划与总体最优计划之间误差的精确渐近速率，证明平方 2-Wasserstein 误差乘以 $k^{3/2}$ 收敛到由 Laguerre 单元、源密度与对偶权重协方差决定的显式常数 $4\Lambda/(3\sqrt{\pi})$。 |
| [^37] | [Differentially Private Policy Optimization in Linear MDPs with Adversarial Rewards](https://arxiv.org/abs/2611.33469) | 本文针对具有未知转移和自适应对抗性奖励的线性MDP，提出了一种结合批量化PPO与乐观策略评估的差分隐私策略优化算法，在联合差分隐私下同时保护轨迹与奖励数据，并实现了保留 $\widetilde{O}\left(K^{3/4}\right)$ 主导项的高概率遗憾界。 |
| [^38] | [How many mistakes does it take to learn an interval? Exact Littlestone dimensions of intervals and their unions](https://arxiv.org/abs/2611.28727) | 本文精确确定了离散区间与区间并集的 Littlestone 维数，证明强迫 d 次错误所需的最小域规模遵循一个三段式规律，并发现常见的“等待正样本后二分搜索端点”学习算法并非最优。 |
| [^39] | [A statistical theory for blind denoising: minimax estimation of the noise level from a single sample](https://arxiv.org/abs/2609.33008) | 该论文为盲去噪建立了统计理论，刻画了在已知信号分布下从单个样本估计高斯噪声水平的极小极大风险，并证明带约束的极大似然估计器在对数因子内达到该最优速率。 |
| [^40] | [Faster Learning under Relaxed Local Differential Privacy](https://arxiv.org/abs/2609.05034) | 提出一种基于对称化Gamma噪声的松弛局部差分隐私机制，使密度估计的收敛速率显著快于经典局部差分隐私并更接近非隐私的最优速率，同时实现了无需光滑度信息的自适应估计。 |
| [^41] | [A Closed-Form Formula for Consistent Lipschitz Regression on Metric Spaces with Sparse Neural Network Realizations](https://arxiv.org/abs/2609.03129) | 本文提出一个简单的闭式“两阶段”复合公式，用于从含噪观测中重构度量空间上的Lipschitz函数，并给出同时控制逼近与统计误差、且优化误差为零的高概率一致恢复保证。 |
| [^42] | [Uncertainty propagation in auto-regressive random neural network models](https://arxiv.org/abs/2608.20483) | 本文提出了一种基于Leaky ReLU分段线性结构的解析与粒子方法，用于随机神经网络及其自回归模型中的不确定性传播，实现了输出概率密度、特征函数及均值和协方差的精确或近似计算。 |
| [^43] | [COMPACT: Spectral Adjustment Scores from an Exhaustive and Nonredundant Set of Invariant Relations](https://arxiv.org/abs/2608.10305) | 该论文提出COMPACT方法，通过穷举检验候选得分、处理与结局之间（允许潜在变量）的所有因果图，识别出在处理到结局的边被添加或移除时保持不变的无条件与条件依赖关系的穷举且非冗余集合，从而构建谱调整得分以辅助因果调整变量选择。 |
| [^44] | [Equitable System-Prompt Selection via Constrained Mixed-Strategy GroupDRO](https://arxiv.org/abs/2608.04339) | 该论文提出一种约束混合策略GroupDRO框架，通过为现有系统提示池中的提示分配权重来最小化跨评估指标和分组的最坏情况信息质量损失，从而确保不同表述方式的语义等价问题都能获得公平且高质量的回答。 |
| [^45] | [Differential Privacy of Gaussian Process Posterior Sampling](https://arxiv.org/abs/2606.17995) | 该论文首次证明高斯过程后验采样的内在随机性本身即可提供差分隐私保证，并通过分离后验均值与数据依赖协方差两条泄露通道，确定有效岭正则化和协方差尺度为控制隐私的关键量。 |
| [^46] | [From Persistence to Survival: Hypothesis Testing, Effect Sizes and Vectorisation for Topological Features](https://arxiv.org/abs/2606.11911) | 该论文提出STRAND方法，将持久性图视为生存数据，通过单一的持久性生存函数表示统一导出非参数双样本检验、可解释效应量以及以1-Wasserstein距离为界的固定维度机器学习特征向量。 |
| [^47] | [Partially Performative Prediction](https://arxiv.org/abs/2606.07890) | 本文提出“部分表演性预测”框架，将模型部署引发的内生分布偏移与外生的自然分布漂移统一建模，推广了经典的表演性预测理论。 |
| [^48] | [Human-Centered Learning Mechanics: Observable Entropy Control under Protected-Risk Constraints](https://arxiv.org/abs/2605.22940) | 本文建立了在任务、风险与干预约束分离设定下的熵调控学习理论，通过噪声校准的对数行列式泛函导出精确谱力公式、可观测/预测零空间速度分解、标量反馈系数完整区间，以及多受保护风险下的极小极大可行性证书与锥投影公式，实现受保护风险约束下的可观测熵控制。 |
| [^49] | [Optimization Risk Bounds for Kolmogorov-Arnold Networks Trained by DP-SGD with Correlated Noise](https://arxiv.org/abs/2605.12648) | 本文首次为使用时间相关噪声DP-SGD训练的两层Kolmogorov-Arnold网络（KAN）建立了优化风险界，并显式刻画了其对时间相关性、裁剪、小批量采样和网络宽度的依赖关系。 |
| [^50] | [SPLICE: Latent Diffusion over JEPA Embeddings for Conformal Time-Series Inpainting](https://arxiv.org/abs/2605.00126) | SPLICE将JEPA潜空间生成式插补与自适应保形推断相结合，为电力负荷时间序列修复同时提供高质量重建与有限样本覆盖率保证的预测区间，且流匹配变体实现5-10倍加速。 |
| [^51] | [Conditional Counterfactual Mean Embeddings: Doubly Robust Estimation and Learning Rates](https://arxiv.org/abs/2602.04736) | 本文提出条件反事实均值嵌入（CCME）框架，将反事实结果的条件分布嵌入再生核希尔伯特空间，并开发了三种实用估计器，证明它们具有双重稳健性并给出了有限样本收敛速率。 |
| [^52] | [Diagonalizing the Softmax: Hadamard Initialization for Tractable Cross-Entropy Dynamics](https://arxiv.org/abs/2512.04006) | 本文发现Hadamard初始化可对角化softmax算子，从而将谱初始化框架从平方损失扩展到交叉熵训练，并通过显式Lyapunov函数首次给出了两层线性网络中收敛到神经坍缩（NC）的有限时间分析。 |
| [^53] | [Robust Inference Methods for Latent Group Panel Models Under Possible Group Non-Separation](https://arxiv.org/abs/2511.18550) | 该论文提出了基于选择性条件推断的潜在分组面板模型假设检验方法，即使组间系数不存在分离时也能实现有效且水平正确的统计推断。 |
| [^54] | [How Much Is Offline Data Worth Online? Learning Value Envelopes to Shape Exploration](https://arxiv.org/abs/2510.19528) | 该论文提出“价值包络”这一两阶段框架，从离线数据中学习最优值函数的上下界（显式建模为随机变量），并将其融入在线算法以剪枝动作、降低探索奖励，从而加速在线强化学习。 |
| [^55] | [An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications](https://arxiv.org/abs/2508.12519) | 本文全面综述了切片最优传输（SOT）的数学基础、方法论进展、计算方法与应用，展示了其借助一维最优传输的易处理性，在保留几何结构的同时实现对概率测度距离、重心和核进行快速可扩展计算的优势。 |
| [^56] | [Revisiting Clustering of Neural Bandits: Selective Reinitialization for Mitigating Loss of Plasticity](https://arxiv.org/abs/2506.12389) | 提出SeRe框架，利用贡献效用指标选择性重置利用率低的神经单元，缓解神经老虎机聚类中的可塑性丧失问题，使其能够适应非平稳环境。 |
| [^57] | [Minimax Rates of Estimation for Optimal Transport Map between Infinite-Dimensional Spaces](https://arxiv.org/abs/2505.13570) | 该论文针对无穷维空间之间的最优传输映射估计问题，提出γ-光滑性新概念以刻画映射在无穷维度上的光滑程度，首次获得多项式极小极大估计速率，并提出一种基于凸规划的核方法几乎达到该速率。 |
| [^58] | [Joint stochastic localization and applications](https://arxiv.org/abs/2505.13410) | 本文将随机定位扩展为耦合概率测度的联合框架，通过共享布朗运动驱动的并发α-方案构造出典范性的Eldan α-距离度量族，并应用于分布数据分析。 |
| [^59] | [The Statistical Accuracy of Simulation-based Bayesian Inference](https://arxiv.org/abs/2411.12068) | 本文针对神经后验估计、似然估计和比率估计等多种基于模拟的贝叶斯推断（SBI）方法，提出了一个统一的后验集中性理论结果，强调观测数据与模拟训练数据的兼容性是保证推断准确性的关键，并证明温度调节方法可以缓解模型误设带来的推断偏差。 |
| [^60] | [Solving FDR-Controlled Sparse Regression Problems with Five Million Variables on a Laptop](https://arxiv.org/abs/2409.19088) | 本文提出Big T-Rex，通过内存映射技术和新的哑变量生成策略大幅降低内存消耗，使普通笔记本电脑即可求解含五百万变量的FDR控制稀疏回归问题。 |

# 详细

[^1]: AI应该标注哪些观测？面向最优统计推断的最优查询策略

    Which Observations Should AI Label? Optimal Query Strategy for Optimal Statistical Inference

    [https://arxiv.org/abs/2612.39758](https://arxiv.org/abs/2612.39758)

    本文提出了一个统一框架，证明了对查询所得AI合成标签的最优利用方式可达到半参数效率界，并推导出形如注水法则的最优查询策略——在有限预算下优先查询合成标签信息量最大的观测单元。

    

    当金标准标签稀缺时，由AI模型生成的合成标签被越来越多地用于增强统计推断。然而，大规模获取合成标签可能成本过高或耗时过长，尤其是当未标注数据池非常庞大、且标签生成涉及处理图像或文本等非结构化数据时。如何在有限的查询预算下做到最优——即查询哪些单元以及如何使用由此获得的合成标签——在很大程度上仍未被探索。本文提出了一个有理论依据的框架来回答这两个问题。对于任何预先指定的查询策略，我们首先推导出用查询到的合成标签增强金标准标签的最优方式，并证明其达到了半参数效率界。随后我们推导出最优查询策略，其形式为一个注水法则，优先查询那些合成标签最具信息量的单元。

    arXiv:2612.39758v1 Announce Type: cross  Abstract: Synthetic labels generated by AI models are increasingly used to enhance statistical inference when gold-standard labels are scarce. However, obtaining synthetic labels at scale can be prohibitively expensive or time-consuming, especially when the unlabeled pool is massive and the label generation involves processing unstructured data such as images or texts. How to make the best use of a limited query budget, namely which units to query and how to use the resulting synthetic labels, remains largely unexplored. In this paper, we propose a principled framework that answers both questions. For any prespecified query strategy, we first derive the optimal way to augment the gold-standard labels with the queried synthetic ones, and show that it achieves the semiparametric efficiency bound. We then derive the optimal query strategy, which takes the form of a water-filling rule that prioritizes units whose synthetic labels are most informativ
    
[^2]: 无需校准集的校准：面向岭分类器的解析留一温度缩放方法

    Calibration Without a Calibration Set: Analytic Leave-One-Out Temperature Scaling for Ridge Classifiers

    [https://arxiv.org/abs/2612.39656](https://arxiv.org/abs/2612.39656)

    该论文提出了一种无需校准集的解析校准框架，通过从单次岭回归拟合中解析恢复精确的留一预测，并最小化留一负对数似然来联合优化正则化强度与温度缩放因子，从而高效地校准岭分类器的预测置信度。

    

    岭分类器通过在冻结的特征表示上进行正则化最小二乘来学习线性预测头，为将预训练模型适配至下游分类任务提供了一种解析方法。然而，即使分类准确率很高，直接对其类别得分应用softmax仍可能产生明显欠自信（underconfident）的预测。为解决这一问题，我们提出了一个无需单独校准集的解析校准框架。该框架通过解析地移除每个训练样本对其自身拟合得分的影响，从单次岭回归拟合中恢复出精确的留一（leave-one-out）预测。这些预测被用于通过最小化留一负对数似然，联合选择正则化强度和一个正的得分缩放因子（等价于逆温度）。其计算形式依赖于Cholesky分解与三角方程求解，从而避免了……（摘要原文在此处截断）

    arXiv:2612.39656v1 Announce Type: cross  Abstract: Ridge classifiers provide an analytic approach to adapting pretrained models to downstream classification tasks by learning a linear prediction head through regularized least squares on frozen feature representations. However, applying softmax directly to their class scores can produce substantially underconfident predictions, even when classification accuracy is high. To address this problem, we propose an analytic calibration framework that requires no separate calibration set. The framework recovers exact leave-one-out predictions from a single ridge fit by analytically removing each training sample's influence on its own fitted scores. These predictions are used to jointly select the regularization strength and a positive score scale, equivalent to inverse temperature, by minimizing the leave-one-out negative log-likelihood. The computational formulation relies on Cholesky factorization and triangular solves, avoiding both the cons
    
[^3]: 面向 Muon 及其变体的轨迹自适应停止规则

    Trajectory-Adaptive Stopping Rules for Muon and its Variants

    [https://arxiv.org/abs/2612.39558](https://arxiv.org/abs/2612.39558)

    本文为 Muon 及其变体提出了基于轨迹自适应置信序列的停止规则，使其无需直接观测平均梯度范数即可在规定精度得到认证时立即停止训练。

    

    我们研究 Muon 如何利用其优化轨迹上所揭示的信息来监测自身的进展并决定何时停止。对于光滑非凸目标函数，我们以平均梯度范数来衡量进展，而这一量是 Muon 无法直接观测到的。将每次运行视为一个序贯实验，我们为该平均值构建了轨迹自适应的置信序列，使得 Muon 能够在规定的精度得到认证时立即停止。我们允许更新方向是动量矩阵的任意固定可测函数，因此相关结果涵盖了带动量的 SGD、理想 Muon 以及具有固定 Newton-Schulz 迭代次数的 Muon。在条件亚高斯噪声或有界条件方差的假设下，这些理论保证允许使用可预测的步长和动量权重。在给定光滑性、初始次优性和梯度噪声的有效上界时，置信序列可以通过固定数量的额外标量以递推方式进行更新。

    arXiv:2612.39558v1 Announce Type: new  Abstract: We study how Muon can use the information revealed along its trajectory to monitor its progress and decide when to stop. For smooth nonconvex objectives, we measure progress by the average gradient norm, which Muon cannot observe directly. Viewing each run as a sequential experiment, we construct trajectory-adaptive confidence sequences for this average that allow Muon to stop as soon as a prescribed accuracy can be certified. We allow the update direction to be any fixed measurable function of the momentum matrix, so the results cover SGD with momentum, ideal Muon, and Muon with a fixed number of Newton-Schulz iterations. The guarantees permit predictable stepsizes and momentum weights under either conditionally sub-Gaussian noise or bounded conditional variance. Given valid bounds on smoothness, initial suboptimality, and gradient noise, the confidence sequences can be updated recursively with a fixed number of additional scalars, with
    
[^4]: 基于逐模态子空间修正的可更新稀疏张量对张量回归

    Renewable sparse tensor-on-tensor regression with modewise subspace correction

    [https://arxiv.org/abs/2612.39497](https://arxiv.org/abs/2612.39497)

    该论文提出MRT-SC方法，通过逐模态子空间修正构建半正定Gram替代矩阵，避免历史Gram矩阵的二次存储成本，实现流式数据下稀疏张量对张量回归的高效可更新估计，并给出分离各类误差来源的有限样本理论保证。

    

    低秩张量回归降低了系数复杂度，但历史Gram矩阵的二次方存储成本问题仍未得到解决。我们提出了一种带有子空间修正的逐模态可更新张量回归方法（MRT-SC），用于处理流式数据下的稀疏张量对张量回归。该方法将可加的逐模态二阶矩与固定多重线性子空间上的经验Gram作用相结合，得到一个半正定的Gram替代矩阵，该替代矩阵在保留方向上保持损失和梯度不变，在奇异设计下保持值域兼容性，并支持无矩阵计算。估计精度取决于Gram压缩与系数结构之间的相互作用方式，而不仅仅取决于全局逼近精度。有限样本的估计与预测界将采样变异性、方向性压缩误差、正则化偏差和优化误差分离开来。在可分离性或系数-子空间对齐条件以及适当的正则条件下（摘要在此处被截断）。

    arXiv:2612.39497v1 Announce Type: cross  Abstract: Low-rank tensor regression reduces coefficient complexity but leaves the quadratic storage cost of historical Gram matrices unresolved. We propose modewise renewable tensor regression with subspace correction (MRT-SC) for sparse tensor-on-tensor regression with streaming data. Combining additive modewise second moments with empirical Gram actions on a fixed multilinear subspace yields a positive semidefinite Gram surrogate that preserves the loss and gradient along retained directions, maintains range compatibility under singular designs and enables matrix-free computation. Estimation accuracy depends on how Gram compression interacts with coefficient structure rather than on global approximation accuracy alone. Finite-sample estimation and prediction bounds separate sampling variability, directional compression error, regularization bias and optimization error. Under separability or coefficient--subspace alignment and suitable regular
    
[^5]: 双层Kolmogorov-Arnold网络的小批量随机梯度下降学习理论

    Learning Theory of Mini-Batch SGD for Two-Layer Kolmogorov-Arnold Networks

    [https://arxiv.org/abs/2612.39443](https://arxiv.org/abs/2612.39443)

    本文为双层Kolmogorov-Arnold网络的小批量SGD建立了统一学习理论，覆盖所有批量大小（含标准SGD和全批量GD作为特例），并给出了高概率优化误差界 $\widetilde{\mathcal O}(1/(\gamma^2\eta T))$ 与总体风险界 $\widetilde{\mathcal O}(1/(\gamma^2n))$。

    

    本文针对双层Kolmogorov-Arnold网络的小批量随机梯度下降，建立了一套统一的学习理论，涵盖所有批量大小的范围，其中包括标准随机梯度下降和全批量梯度下降作为特例。我们为优化误差和总体风险建立了一般性的参考点界。该分析结合了对随机梯度波动的精细控制（以确保轨迹局部化）与针对总体风险的局部化平均论证稳定性。在神经正切核可分且间隔为γ的条件下，我们得到了高概率的优化误差界，其阶为 $\widetilde{\mathcal O}(1/(\gamma^2\eta T))$，其中η为步长，T为迭代次数；当 $\eta T\gtrsim n$ 时，我们得到了阶为 $\widetilde{\mathcal O}(1/(\gamma^2n))$ 的总体风险界，其中n为样本量。上述两种保证对所有批量大小均成立。

    arXiv:2612.39443v1 Announce Type: new  Abstract: In this paper, we develop a unified learning theory for mini-batch stochastic gradient descent with two-layer Kolmogorov-Arnold Networks, covering the entire range of batch sizes, including standard stochastic gradient descent and full-batch gradient descent as special cases. We establish general reference-point bounds for both optimization and population risk. The analysis combines refined control of stochastic gradient fluctuations, which ensures trajectory localization, with localized on-average argument stability for the population risk. Under neural tangent kernel separability with margin $\gamma$, we obtain a high-probability optimization bound of order $\widetilde{\mathcal O}(1/(\gamma^2\eta T))$, where $\eta$ is the step size and $T$ is the number of iterations, and a population risk bound of order $\widetilde{\mathcal O}(1/(\gamma^2n))$ when $\eta T\gtrsim n$, where $n$ is the sample size. Both guarantees hold for every batch si
    
[^6]: 不平衡数据下逻辑回归的主动估计与推断

    Active Estimation and Inference for Logistic Regression with Imbalanced Data

    [https://arxiv.org/abs/2612.39416](https://arxiv.org/abs/2612.39416)

    该论文提出一种两阶段主动采样算法，通过在估计的贝叶斯决策边界附近采集标签来缓解类别严重不平衡下逻辑回归费希尔信息的退化，同时揭示了无标签池中有信息观测的稀缺会引起估计精度的相变。

    

    我们研究了少数类比例 δ 趋于消失时的逻辑回归问题，其中协变量可用于包含 N 个观测的样本池，但预期只能获得 n 个标签。我们提出了一种两阶段主动采样算法：首先从随机样本中获得一个初步估计量，然后从估计出的贝叶斯决策边界附近的活跃集合中采样观测。我们的结果表明，在严重的类别不平衡下，主动采样显著缓解了费希尔信息的退化，但无标签池中有信息观测的稀缺成为了一个新的统计瓶颈。这两种现象之间的相互作用导致估计精度出现相变。具体而言，在省略对数因子的条件下，我们证明了主动采样估计量的 L2 估计误差为 O_p(√(d/min{n, NP_S}))，其中 d 为参数维度，P_S……

    arXiv:2612.39416v1 Announce Type: cross  Abstract: We study logistic regression with a vanishing minority class proportion $\delta$ when covariates are available for a pool of $N$ observations but only $n$ labels can be acquired in expectation. We propose a two-stage active sampling algorithm that first obtains a pilot estimator from a random sample and then samples observations from an active set near the estimated Bayes decision boundary. Our results reveal that active sampling substantially alleviates the degeneracy of the Fisher information under severe class imbalance, but the scarcity of informative observations in the unlabeled pool emerges as a new statistical bottleneck. The interplay between these two phenomena gives rise to a phase transition in estimation accuracy. Specifically, suppressing logarithmic factors throughout, we show that the $L_2$ estimation error of the active sampling estimator is $O_p(\sqrt{d/\min\{n,NP_S\}})$, where $d$ is the parameter dimension and $P_S$
    
[^7]: 稳健价值函数学习的最小二乘法

    Least Squares for Robust Value Function Learning

    [https://arxiv.org/abs/2612.39376](https://arxiv.org/abs/2612.39376)

    该论文提出将条件扩散模型的转移建模与稳健价值学习相分离的框架，通过最小二乘方式最小化经验 Bellman 残差来估计 KL、TV、W₂ 和 χ² 模糊集下的稳健最优动作价值函数，并在无需 Bellman 完备性假设的条件下建立了非渐近误差界。

    

    在本工作中，我们研究了在连续状态与动作空间下、基于离线观测数据的稳健最优动作价值函数估计问题。由于状态转移核未知，无法直接评估稳健 Bellman 算子。我们提出了一个将条件转移建模与稳健价值学习相分离的框架：利用条件扩散模型学习标称转移分布，并使用拟合模型产生的样本，为 Kullback–Leibler（KL）散度、全变差（TV）、二阶 Wasserstein（$W_2$）以及 Pearson 卡方（$\chi^2$）模糊集构建经验稳健 Bellman 算子。随后，我们通过在一类深度神经网络中最小化经验 Bellman 残差来估计相应的稳健最优动作价值函数。在所述假设条件下，我们在不假设 Bellman 完备性的情况下建立了非渐近误差界。在适当的样本量下，我们得到了期望 Bellman 残差（原文摘要到此截断）。

    arXiv:2612.39376v1 Announce Type: cross  Abstract: In this work, we study robust optimal action-value function estimation from offline observations on continuous state and action spaces. The unknown transition kernel prevents direct evaluation of the robust Bellman operator. We propose a framework that separates conditional transition modeling from robust value learning. A conditional diffusion model learns the nominal transition distribution, and samples from the fitted model are used to construct empirical robust Bellman operators for Kullback--Leibler (KL), total variation (TV), quadratic Wasserstein ($W_2$), and Pearson chi-squared ($\chi^2$) ambiguity sets. We then estimate the corresponding robust optimal action-value functions by minimizing the empirical Bellman residual over a class of deep neural networks. Under the stated assumptions, we establish nonasymptotic error bounds without assuming Bellman completeness. With suitable sample sizes, we obtain expected Bellman residual 
    
[^8]: 深度为2的神经网络中的隐藏概率结构

    Hidden Probabilistic Structures in Depth-2 Neural Networks

    [https://arxiv.org/abs/2612.39320](https://arxiv.org/abs/2612.39320)

    该论文受统计力学系综思想启发，揭示了tanh激活的深度为2神经网络中隐藏的概率结构，为高斯加权厄米特基和广义傅里叶基构造了精确表示，其中网络参数被显式表达为独立高斯随机坐标的函数。

    

    我们揭示了具有双曲正切激活函数的深度为2的神经网络中隐藏的概率结构。受统计力学中系综描述的启发，我们通过神经网络输出的系综平均来表示确定性目标函数。目标函数空间在任意维度上为高斯加权的L²空间，在一维情况下为标准L²空间。我们分别为其构造了高斯加权厄米特基和广义傅里叶基的精确表示族。隐藏参数和输出参数被显式地表达为公共高斯乘积概率空间上有限个独立高斯坐标的函数。我们还获得了基于经典概率分布的等价表示。与独立训练的神经网络进行的数值比较结果支持了理论推导出的概率结构的实现。

    arXiv:2612.39320v1 Announce Type: cross  Abstract: We reveal hidden probabilistic structures in depth-2 neural networks with the hyperbolic tangent activation function. Inspired by the ensemble description in statistical mechanics, we represent deterministic target functions through ensemble averages of neural network outputs. The target function spaces are Gaussian-weighted $L^2$ spaces in arbitrary dimensions and the standard $L^2$ space in one dimension. We construct families of exact representations for their Gaussian-weighted Hermite and generalized Fourier bases, respectively. The hidden parameters and the output parameter are explicitly expressed as functions of finitely many independent Gaussian coordinates on a common Gaussian product probability space. Equivalent representations are obtained in terms of classical probability distributions. Numerical comparisons with independently trained neural networks support the realization of the theoretically derived probabilistic struct
    
[^9]: 紧流形上随机微分同胚与微分同胚随机流的学习

    Learning Random Diffeomorphisms and Stochastic Flow of Diffeomorphisms on Compact Manifolds

    [https://arxiv.org/abs/2612.39319](https://arxiv.org/abs/2612.39319)

    本文提出了在连通仿紧光滑流形上构造性地学习微分同胚随机流的方法，并证明了对于紧流形，理论上可以学习其单位连通分支中的任意随机微分同胚。

    

    微分同胚随机流和随机微分同胚出现在生成模型和图像分析中，学习它们可能具有重要意义。在本文中，我们展示了如何在连通仿紧 $C^\infty$ 光滑流形上构造性地学习微分同胚随机流。此外，如果该流形是紧的，我们证明理论上可以学习紧光滑流形单位连通分支中的任何随机微分同胚。

    arXiv:2612.39319v1 Announce Type: cross  Abstract: Stochastic flow of diffeomorphisms and random diffeomorphisms appear in generative models and image analysism, and learning them might be of significant importance. In this article we show how to learn stochastic flow of diffeomorphisms on connected paracompact $C^\infty$ manifold constructively. Furthermore, if the manifold is compact, we show one can theoretically learn any random diffeomorphisms in the identity component of the Compact Smooth Manifold.
    
[^10]: 多分类任务中真负例的新定义

    A New Definition of True Negatives in Multiclass Classification

    [https://arxiv.org/abs/2612.39271](https://arxiv.org/abs/2612.39271)

    该论文指出传统真负例定义在多分类场景下会因TN比例膨胀而虚高性能指标，并提出TN$^\alpha$和TN$^\beta$两种新的真负例定义来修正这一问题。

    

    在分类任务中，真负例（TN）被定义为被正确识别为不属于目标类别的实例。这种传统定义对于二分类情形已经足够，但在扩展到多分类问题时并不可靠，并且会夸大基于TN的性能指标得分。我们通过一系列分类模型和数据集证明：基于非TN的指标会随着类别数量的增加而下降，而基于TN的性能指标则由于TN相对于混淆矩阵其他组成部分的比例不断增加而几乎保持恒定。基于TN的指标会奖励那些被正确识别为非目标类别的实例，而无论这些实例是否被正确分配到其所属类别。我们提出了多分类问题中真负例的新定义：TN$^\alpha$，即正确不属于目标类别、且被分配到正确目标类别的实例数量；以及TN$^\beta$，即……

    arXiv:2612.39271v1 Announce Type: new  Abstract: In classification tasks, a true negative (TN) is defined as an instance correctly identified as not pertaining to the target class. This conventional definition is sufficient for binary cases, though when extending to multiclass problems is unreliable and inflates TN-based performance scores. We demonstrate with a range of classification models and datasets that non-TN based metrics decrease with increasing number of classes, while TN-based performance metrics remain near constant due to increasing proportion of TNs relative to the other components of the confusion matrix. TN-base metrics reward instances correctly identified as not the target class, regardless of if they are correctly assigned or not. We present new definitions for true negatives in multiclass classification problems: TN$^\alpha$ the number of instances correctly not pertaining to the target class, that are assigned to the correct target class; and TN$^\beta$ the number
    
[^11]: 有界内存狄利克雷过程后验采样：在参数化近似停滞之处实现对数遗憾

    Bounded-Memory Dirichlet Process Posterior Sampling: Logarithmic Regret Where Parametric Approximations Stall

    [https://arxiv.org/abs/2612.39248](https://arxiv.org/abs/2612.39248)

    该论文提出了一种有界内存、常数时间的狄利克雷过程后验采样近似方法（结合无放回蓄水池采样与有限stick-breaking截断），在拉普拉斯参数化近似停滞失效的多峰、重尾老虎机奖励场景中实现了对数遗憾。

    

    Thompson采样在共轭指数族中能够实现对数的频率学派遗憾，然而现实世界的老虎机奖励往往是多峰的、重尾的，或缺乏已知的支撑界。在这些场景下，参数化的拉普拉斯近似经常在次优臂上停滞不前，而非参数Thompson采样（NPTS）和全历史狄利克雷过程后验采样（DPPS）则需要每步线性 O(t) 的计算量，且NPTS还要求已知的奖励上界。我们首先阐明了Laplace-TS为何会停滞：次优模式处的局部逆海森曲率低估了尾部不确定性，导致在光滑非凹似然上产生无条件的线性遗憾，并在稀疏先验的逻辑斯蒂老虎机上产生指数级的有界时限停滞。随后，我们提出并分析了DPPS的一种常数时间近似方法，该方法将Vitter的无放回蓄水池采样与有限的stick-breaking截断相结合。尽管每步时间复杂度仅为 O(1)……

    arXiv:2612.39248v1 Announce Type: cross  Abstract: Thompson Sampling achieves logarithmic frequentist regret in conjugate exponential families, yet real-world bandit rewards are often multimodal, heavy-tailed, or lack known support bounds. In these settings, parametric Laplace approximations frequently freeze on suboptimal arms, whereas Non-Parametric Thompson Sampling (NPTS) and full-history Dirichlet Process Posterior Sampling (DPPS) require linear $\mathcal{O}(t)$ per-step computation and, for NPTS, a known reward upper bound. We first clarify why Laplace-TS stalls: local inverse-Hessian curvature at a suboptimal mode underestimates tail uncertainty, causing unconditional linear regret on smooth non-concave likelihoods and exponential finite-horizon stalling on sparse-prior logistic bandits. We then propose and analyze a constant-time approximation of DPPS combining Vitter's without-replacement reservoir with finite stick-breaking truncation. Despite $\mathcal{O}(1)$ per-step time a
    
[^12]: 批准不等于发现：科学家的模型何时能够引导发现智能体？

    Approval Is Not Discovery: When Can a Model of the Scientist Steer a Discovery Agent?

    [https://arxiv.org/abs/2612.39205](https://arxiv.org/abs/2612.39205)

    本文证明，以“与科学家意见一致率”来认证AI审查模型的标准存在缺陷——它可以放行一个仅凭表面合理性判断、准确率更低的预测器，却拒绝一个能完全正确预测实验结果的模型，因此基于一致性的认证无法保证科学发现决策的质量。

    

    AI智能体越来越多地提出科学实验方案，而科学家往往需要在实验结果出来之前决定采纳哪些方案。将这一审查工作委托给模型的一个标准是：该模型与科学家的意见一致率，是否达到该科学家两次独立审查之间彼此一致的水平。我们证明，这一标准可能在认可一个更差的决策规则的同时，却拒绝一个完全准确的模型。我们研究了一种审稿人，其有时能正确判断实验是否会在检测中产生“命中”结果，其余时候则依据表面合理性进行判断。当仔细审查发生的比例低于一半、且合理性判断有时与真实结果不一致时，最优的“批准预测器”能够通过上述标准，尽管其平衡准确率低于单次审查；而一个能完全正确预测所有实验结果的模型反而无法通过该标准。如果各次审查相互独立、且仔细审查无错误但其比率恒定低于二分之一，那么每个提案需要四次审查……（摘要在此处截断）

    arXiv:2612.39205v1 Announce Type: cross  Abstract: AI agents increasingly propose scientific experiments, and scientists often decide which ones to pursue before outcomes are available. One criterion for delegating this review to a model is whether it agrees with a scientist as often as two independent reviews by that scientist agree with each other. We show that this criterion can certify a worse decision rule while rejecting a perfectly accurate one. We study a reviewer who sometimes correctly identifies whether an experiment would produce a hit in the assay and otherwise judges by plausibility. When careful review occurs less than half the time and plausibility sometimes disagrees with the outcome, the optimal predictor of approvals passes despite having lower balanced accuracy than a single review, while a model that predicts every outcome correctly fails. If reviews are independent and careful review is error-free with a constant rate below one half, four reviews per proposal iden
    
[^13]: 基于已实现前沿的路径级风险度量的概率鲁棒多目标贝叶斯优化

    Probabilistic Robust Multi-Objective Bayesian Optimization via Path-wise Risk Measures of the Realized Front

    [https://arxiv.org/abs/2612.39133](https://arxiv.org/abs/2612.39133)

    针对概率鲁棒多目标贝叶斯优化中基于MVaR集合并集超体积评分的缺陷，本文提出了一种在联合噪声实现下评估所有设计、并对已实现前沿应用下尾风险泛函的路径级风险度量方法。

    

    现实世界的优化问题通常涉及多个相互冲突的目标，这些目标对输入扰动高度敏感，因此需要风险规避的保证。对于昂贵的黑箱目标函数，贝叶斯优化被广泛使用，其概率鲁棒多目标形式通常通过一组设计的多变量风险价值（MVaR）集合的并集的超体积来对该设计集合进行评分。本研究指出了该评分的两个局限性：单个MVaR集合内的点是由不同噪声采样所满足的阈值，因此其超体积并不是任何已实现体积的分位数，且该并集将不会共同出现的结果组合在了一起；此外，当噪声的维度低于目标的维度时，几乎所有MVaR阈值在几乎所有风险水平上都是无法实现的。为解决这些问题，我们引入了一种路径级度量方法，该方法在联合实现下对所有设计进行评估，并将下尾风险泛函应用于已实现前沿的超体积……

    arXiv:2612.39133v1 Announce Type: new  Abstract: Real-world optimization often involves multiple conflicting objectives that are highly sensitive to input perturbations and requires risk-averse guarantees. For expensive black-box objectives, Bayesian optimization is widely used, and its probabilistic robust multi-objective form commonly scores a set of designs by the hypervolume of the union of their multivariate value-at-risk (MVaR) sets. This study identifies two limitations of that score. Points within a single MVaR set are thresholds met by different noise draws, so its hypervolume is not a quantile of any realized volume, and the union combines outcomes that do not occur jointly. Furthermore, when the noise has fewer dimensions than the objectives, almost all MVaR thresholds are unattainable at almost every risk level. To address these issues, we introduce a path-wise measure that implements all designs under joint realizations and applies a lower-tail risk functional to the hyper
    
[^14]: 随机分类噪声下的二元不平衡分类

    Binary Imbalanced Classification under Random Classification Noise

    [https://arxiv.org/abs/2612.39080](https://arxiv.org/abs/2612.39080)

    该论文提出了一种在噪声率和少数类占比均未知的条件下，通过结合经验风险最小化与自适应细化程序来估计噪声率和少数类占比，从而在随机分类噪声下实现高召回率和高精确率二元不平衡分类的方法。

    

    摘要：我们研究了Leslie Valiant的概率近似正确（PAC）学习模型中的二元分类问题，并附加了实现高召回率和高精确率的要求。我们在训练样本被随机分类噪声破坏的设定下进行研究，这与Angluin和Laird的模型一致，且噪声率η<1/2和少数类占比p均事先未知。在假设有限VC维的假设空间H至少与概念类C具有同等表达能力（即C⊆H）的条件下，仅需应用一次经验风险最小化（ERM）原则，我们即可将噪声率η隔离在一个给定长度的区间内。此外，我们提供了一种自适应细化程序，能够对p给出双侧常数因子界。将这些估计与最终的ERM应用相结合，可以得到一个满足……（摘要内容截断）

    arXiv:2612.39080v1 Announce Type: new  Abstract: We study binary classification in Leslie Valiant's Probably Approximately Correct (PAC) model of learning with the additional requirements of establishing high recall and high precision. We do so when the training examples have been corrupted by random classification noise, as in the model of Angluin and Laird, and neither the noise rate $\eta<1/2$ nor the minority-class prevalence $p$ is known ahead of time. Under the assumption that a hypothesis space $\mathcal{H}$ of finite VC dimension is at least as expressive as the concept class $\mathcal{C}$ (that is, $\mathcal{C} \subseteq \mathcal{H}$), applying a single time the empirical risk minimization (ERM) principle, we isolate the noise rate $\eta$ within an interval of prescribed length. Furthermore, we provide an adaptive refinement procedure that yields two-sided, constant-factor bounds on $p$. Composing these estimates with a final application of ERM yields a hypothesis that satisfi
    
[^15]: 何时合并信息源能改善估计却损害检索

    When Combining Sources Improves Estimation but Hurts Retrieval

    [https://arxiv.org/abs/2612.39071](https://arxiv.org/abs/2612.39071)

    将独立信息源与少样本结合虽能改善对检索目标的估计，但因无关记录的竞争反而可能降低检索精确率，且这种反转效应随返回列表长度呈现两个阈值的变化规律。

    

    将少量相关样本与一个独立信息源相结合，可以改进我们对检索目标的估计，却可能使我们最终获得的相关结果更少。我们在高维高斯模型中研究少样本检索问题。在大样本池极限下，我们展示了来自无关记录的竞争如何在返回比例上产生两个阈值：低于第一个阈值时，仅使用样本本身即可最大化精确率；而最优用于估计的权重只有在高于第二个阈值时才有帮助。在两个阈值之间，该权重会损害检索性能，然而一个更小的权重却能胜过两种输入。精确率最优的信息源权重随返回列表增长从不减少。我们观察到估计层面的收益可以延续到图像检索中，并将精确率损失追溯到文本检索和脑电（EEG）检索中的竞争现象。在基于EEG的图像检索中，将在两个类别上训练的检测器与来自单一类别的16个样本相结合可以改善估计，且所有28名留出测试参与者都表现出相对于仅使用样本的预测性反转。

    arXiv:2612.39071v1 Announce Type: new  Abstract: Combining a few relevant examples with an independent source can improve our estimate of what to look for yet leave us with fewer relevant results. We study few-shot retrieval in a high-dimensional Gaussian model. In the large-pool limit, we show when competition from irrelevant records creates two thresholds in the fraction returned. Below the first, the examples alone maximize precision, while the weight best for estimation helps only above the second. In between, that weight hurts retrieval, yet a smaller one beats both inputs. The precision-optimal source weight never decreases as the list grows. We observe estimation gains carrying over to image retrieval and trace precision losses to competition in text and EEG retrieval. In EEG-based image retrieval, adding a detector trained on two categories to 16 examples from one improves estimation. All 28 held-out participants show the predicted reversal relative to the examples alone. Mean 
    
[^16]: 面向金融边界监测的漂移距离

    Distance to Drift for Financial Boundary Monitoring

    [https://arxiv.org/abs/2612.39067](https://arxiv.org/abs/2612.39067)

    本文提出“漂移距离”这一新方法，将序列与审查边界间的波动率缩放距离同突破概率、突破时间和监测优先级联系起来，并通过布朗基准与自适应边界校准，在150个金融序列上实现了对边界突破频率的精确控制。

    

    有效的金融监测不仅应该识别边界何时被突破，还应该评估序列距离该边界有多近以及触及该边界的可能性有多大。为了解决这一问题，我们提出了“漂移距离”，它将序列与其审查边界之间经波动率缩放后的距离与突破概率、突破时间以及监测优先级联系起来。该方法结合了提供解析性首达时间近似的布朗运动基准，以及一个自适应边界校准程序，该程序使用过去最大偏离的滚动分位数来控制突破频率。通过使用150个金融序列（包括股票价格、汇率、加密货币和市场指标），我们证明自适应校准的边界的实际突破频率为目标的0.85至1.19倍，而基于正态分布的边界突破频率最高可达目标的三倍。此外，我们……

    arXiv:2612.39067v1 Announce Type: new  Abstract: Effective financial monitoring should not only identify when a boundary is crossed, but also assess how close a series is to that boundary and how likely it is to reach it. To address this problem, we introduce the Distance to Drift, which connects the volatility-scaled distance of a series from its review boundary with crossing probabilities, the time to crossing and monitoring priorities. The approach combines a Brownian benchmark that provides analytical first-passage approximations with an adaptive boundary calibration procedure that uses rolling quantiles of past largest departures to control crossing frequencies. Using 150 financial series, including stock prices, exchange rates, cryptocurrencies and market indicators, we show that the adaptively calibrated boundaries are crossed between 0.85 and 1.19 times as often as targeted, whereas boundaries based on the normal distribution are crossed up to three times as often. Further, we 
    
[^17]: 当独立噪声胜过相关信号：随机森林中的最大选择偏差

    When Independent Noise Outranks Correlated Signal: Max-Selection Bias in Random Forests

    [https://arxiv.org/abs/2612.38959](https://arxiv.org/abs/2612.38959)

    随机森林的最大选择分裂机制在特征相关时会产生系统性偏差，使独立噪声特征赢得更多分裂并被误判为比相关信号特征更重要。

    

    随机森林（RF）以贪心方式生长树，在每个节点选择不纯度下降最大的候选分裂。我们证明，当特征之间存在相关性时，这一最大选择步骤会成为偏差的来源，并且该偏差会传递到特征重要性（FI）得分上。相关特征会产生相似的候选不纯度下降值，因此它们在竞争分裂时表现得好像数量更少，而独立特征则保留了近乎独立抽取的优势。 consequently，独立噪声特征可能比相关信号特征赢得更多分裂，并被排名为更重要。我们针对与特征无关的响应将这一现象精确刻画：此时每个候选分裂具有相同的边际分布，偏差完全来自竞争下降值的联合分布。对于具有响应无关阈值的决策桩以及一组 $c$ 个完全相关的特征，我们证明每个独立特征……

    arXiv:2612.38959v1 Announce Type: cross  Abstract: Random forests (RF) grow trees greedily, choosing at every node the candidate split with the largest impurity decrease. We show that this max-selection step is a source of bias when features are correlated, and that the bias carries over to feature-importance (FI) scores. Correlated features induce similar candidate impurity decreases and therefore compete for splits as though they were fewer, whereas independent features keep the advantage of nearly independent draws. Consequently, independent noise features can win more splits, and be ranked as more important, than correlated signal features. We make this precise for a response that is independent of the features. Then every candidate split has the same marginal law, and the bias arises solely from the joint law of the competing decreases. For a decision stump with response-independent thresholds and a block of $c$ perfectly correlated features, we show that each independent feature 
    
[^18]: 现实噪声下的鲁棒算子学习

    Robust Operator Learning under Realistic Noise

    [https://arxiv.org/abs/2612.38722](https://arxiv.org/abs/2612.38722)

    本文提出通过匹配批量预测分布与含噪目标分布的训练方法，使神经算子在无需去噪步骤、架构改动或干净数据的情况下天然具备对现实噪声的鲁棒性。

    

    神经算子正在变革科学计算，有望在流体力学、气候科学和生物医学等领域将数小时的数值模拟压缩为毫秒级的推理。然而，这一承诺悄然依赖一个真实仪器很少能满足的前提：干净且完美测量的数据。传感器故障、运动伪影和环境干扰会以重尾的、空间或时间相关的噪声破坏真实测量数据。本文表明，鲁棒性不必以更高的计算或预处理成本为代价。通过训练算子使一批预测结果的分布与其含噪目标的分布相匹配，而不是强迫每个单独的预测去拟合其可能已被破坏的标签，我们得到了在设计上就对现实噪声鲁棒的神经算子，且无需单独的去噪阶段、无需修改网络架构、也无需访问干净的参考数据。

    arXiv:2612.38722v1 Announce Type: cross  Abstract: Neural operators are transforming scientific computing, promising to compress hours of numerical simulation into milliseconds of inference across fluid dynamics, climate science, and biomedicine. Yet this promise quietly assumes something real instruments rarely deliver: clean, perfectly measured data. Sensor faults, motion artifacts, and environmental interference corrupt real measurements with heavy-tailed, spatially or temporally correlated noise. Here we show that robustness does not have to come at a higher computational or pre-processing cost. By training an operator to match the distribution of a batch of predictions to the distribution of their noisy targets, rather than forcing each individual prediction to fit its own possibly corrupted label, we obtain neural operators that are robust to realistic noise by design, without a separate denoising stage, an architectural change, or access to clean reference data. A first-order pe
    
[^19]: 自约束条件下两全其美赌博机的遗憾下界

    Regret Lower Bounds for Best-of-Both-Worlds Bandits under Self-Bounding Constraints

    [https://arxiv.org/abs/2612.38682](https://arxiv.org/abs/2612.38682)

    该论文证明了自约束条件下两全其美赌博机的最小最大遗憾下界，其与损坏水平相关的√(CS log(TΔ/C))项与Tsallis-INF算法已知上界的主项相匹配，并较已有下界结果有对数因子级别的改进。

    

    我们研究了自约束条件下“两全其美”（best-of-both-worlds）赌博机问题的遗憾下界。对于K个臂和T轮的情形，该约束要求遗憾至少为间隙参数Δ乘以除固定臂 i* 之外各臂的期望选择次数减去损坏水平C。当损失可能依赖于过去的动作时，我们证明了在C的中间取值范围内，所有策略的最小最大遗憾下界的阶为√(CS log(TΔ/C))，其中S=(K-1)/Δ。我们的下界在常数因子内匹配了Masoudian等人(2021)针对Tsallis-INF算法所得上界的主项，并将Ito等人(2021)下界中的√(CK/Δ)项改进了√(log(TΔ/C))量级的因子。当损失在第一轮开始前就已确定时，对于固定的K和Δ，最小最大遗憾中依赖于C的项的阶为√(CS)。对于依赖于臂的间隙参数，我们的下界表明……（摘要原文在此处截断）

    arXiv:2612.38682v1 Announce Type: cross  Abstract: We study regret lower bounds for best-of-both-worlds bandits under a self-bounding constraint. For $K$ arms and $T$ rounds, the constraint requires regret to be at least the gap parameter $\Delta$ times the expected number of selections of arms other than a fixed arm $i^*$ minus the corruption level $C$. When losses may depend on past actions, we prove a minimax lower bound of order $\sqrt{CS\log(T\Delta/C)}$ over all policies for an intermediate range of $C$, where $S=(K-1)/\Delta$. Our bound matches the leading term of the upper bound of \citet{Masoudian2021} for Tsallis-INF up to a constant factor and improves on the $\sqrt{CK/\Delta}$ term in the lower bound of \citet{Ito2021onoptimal} by a factor of order $\sqrt{\log(T\Delta/C)}$. When losses are determined before the first round, the term depending on $C$ in the minimax regret is of order $\sqrt{CS}$ for fixed $K$ and $\Delta$. For arm-dependent gap parameters, our lower bound fo
    
[^20]: 面向广告活动预算分配的最优投放扰动

    Optimal Spend Perturbation for Campaign Budget Allocation

    [https://arxiv.org/abs/2612.38547](https://arxiv.org/abs/2612.38547)

    该论文提出了最优投放扰动方法，通过零和随机投放扰动并优化其方差以平衡探索的即时成本与估计误差的降低，在响应漂移环境中持续获得比汤普森采样等方法更低的后悔。

    

    广告预算分配器必须学习每个广告活动的价值如何随投放费用的响应变化，因为这些响应会随时间漂移。这种学习需要探索，探索虽能改进边际收益的估计，却会降低短期价值。现有的老虎机式分配器通过置信区间宽度或后验分布离散程度来设定探索量，但这与探索的成本或收益并无关联。我们提出了最优投放扰动方法，通过零和的随机金额对投放进行扰动，其方差在探索的即时成本与其所减少的估计误差之间实现平衡。在局部损失近似下，我们针对共享预算刻画了这些方差，并证明当先验信息较丰富时，汤普森采样可能会过度探索。在具有漂移点击响应曲线的仿真实验中，OSP的探索量接近该分析所规定的水平，并且持续取得比汤普森采样、置信上界等方法更低的后悔值。

    arXiv:2612.38547v1 Announce Type: new  Abstract: An advertising budget allocator must learn how each campaign's value responds to spend as these responses drift over time. This learning requires exploration, which improves estimates of marginal returns but reduces short-term value. Existing bandit allocators set how much to explore through confidence widths or posterior spreads, which are not tied to what exploration costs or gains. We propose Optimal Spend Perturbation (OSP), which perturbs spend by zero-sum random amounts whose variances balance the immediate cost of exploration against the estimation error it reduces. Under a local loss approximation, we characterize these variances for a shared budget and show that Thompson sampling can overexplore when its prior is informative. In simulations with drifting click-response curves, OSP explores close to the amount prescribed by this analysis and consistently achieves lower regret than Thompson sampling, upper confidence bounds, and c
    
[^21]: 基于切片测度的最优切片 Wasserstein 距离

    Optimal Sliced Wasserstein via Slicing Measures

    [https://arxiv.org/abs/2612.38371](https://arxiv.org/abs/2612.38371)

    该论文提出最优切片 Wasserstein (OSW) 距离，将切片分布推广为仅需给出 Wasserstein 距离下界的切片测度，并在此类测度上最大化投影传输代价，从而获得比经典正交基切片方法更紧的 Wasserstein 距离下界。

    

    现有的切片 Wasserstein (SW) 距离的各种变体，都是将一维投影 Wasserstein 距离关于投影函数上的一个切片分布进行积分。因此，它们可能构成 Wasserstein 距离的松散下界。我们超越了切片分布的限制，转而考虑一种切片测度，即投影函数上的一个非负测度，其仅需满足能够给出 Wasserstein 距离的下界这一条件。我们将最优切片 Wasserstein (OSW) 距离定义为在此类测度上所能达到的最大投影传输代价。对于线性投影和平方欧氏代价，该约束变成一个二阶矩条件，允许总质量高达维度 $d$。这一测度族包含了沿标准正交基的一维代价求和的经典形式，并且我们证明标准正交基一般情况下并非最优。我们证明 OSW 是介于最大切片 Wasserstein 距离与 Wasserstein [距离之间的一个度量]。

    arXiv:2612.38371v1 Announce Type: cross  Abstract: Existing variants of sliced Wasserstein (SW) distances integrate the one-dimensional projected Wasserstein distance with respect to a slicing distribution over the projection function. As a result, they might form loose lower bounds of Wasserstein distance. We go beyond slicing distributions and consider a slicing measure, which is a nonnegative measure over the projection function that is only required to yield a lower bound of Wasserstein distance. We define Optimal Sliced Wasserstein (OSW) distance as the largest projected transport cost over such measures. For linear projection and the squared Euclidean cost, the constraint becomes a second-moment condition which allows a total mass up to the dimension $d$. This family contains the classical sum of the one-dimensional costs along an orthonormal basis, and we show that orthonormal bases are not optimal in general. We show that OSW is a metric between max-sliced Wasserstein and Wasse
    
[^22]: 超越均匀Fisher非退化性：面向策略优化的探索性相容回归

    Beyond Uniform Fisher Non-Degeneracy: Exploratory Compatible Regression for Policy Optimization

    [https://arxiv.org/abs/2612.38297](https://arxiv.org/abs/2612.38297)

    该论文放松了策略梯度全局收敛分析中普遍要求的均匀Fisher非退化性假设，提出在更新估计时从独立行为策略采样动作的探索性相容回归方法，使更新方向在次优平稳点处保持非零，从而改进策略优化。

    

    策略梯度方法的全局收敛性分析通常依赖于均匀Fisher非退化性和强函数逼近假设。我们证明，当这类广泛使用的假设组合在每个参数处都被施加时，会限制目标函数的景观，并且在逼近误差为零时迫使目标函数为常数。我们通过控制平均低估而非均方逼近误差，并要求更新估计问题在一个独立的动作采样分布下保持良态，从而放松了这些要求。基于这些条件，我们对自然策略梯度进行了修改：在估计更新时从一个单独的行为策略中采样动作，同时保留当前策略的状态分布和优势函数。由此得到的更新方向在传统自然策略梯度停滞的次优平稳点处仍可保持非零。对于固定的问题参数……（摘要在此处截断）

    arXiv:2612.38297v1 Announce Type: cross  Abstract: Global convergence analyses of policy gradient methods often rely on uniform Fisher non-degeneracy and strong function approximation assumptions. We show that a widely used combination of these assumptions, when imposed at every parameter, restricts the objective landscape and forces the objective to be constant when approximation error is zero. We relax these requirements by controlling average underestimation rather than mean-squared approximation error, and requiring the update estimation problem to remain well-conditioned under a separate action-sampling distribution. Based on these conditions, we modify natural policy gradient by sampling actions from a separate behavior policy when estimating updates, while retaining the current policy's state distribution and advantage function. The resulting direction can remain nonzero at suboptimal stationary points where conventional natural policy gradient stalls. For fixed problem paramete
    
[^23]: 阈值核：离散跳变如何主导稠密低比特训练

    Threshold Kernels: How Discrete Jumps Govern Dense Low-Bit Training

    [https://arxiv.org/abs/2612.38260](https://arxiv.org/abs/2612.38260)

    该论文提出阈值核理论，揭示了直通估计训练中离散跳变（权重穿越阈值）的频率如何决定低比特神经网络训练的成功与否，并给出了稠密三层网络部署损失的收敛定律。

    

    具有二值权重和激活值的网络在两个数据集上的每个权重设置下具有相同的交叉熵。然而，直通估计训练使一个数据集上的损失降为零，而另一个数据集上的损失在随宽度增长的区间内至少随累积步长线性增长。反向传播将舍入视为恒等映射，因此被忽略的输入坐标会影响更新，梯度内积会逆转排序。我们的阈值核通过对跳变按穿越频率加权，预测宽度为 $m$ 的稠密三层网络的部署损失。记 $T$ 为一加累积步长。在对角稳定性条件下，当 $m,T\to\infty$ 且 $\log T=o(m^\gamma)$（$0<\gamma<1/18$ 固定）时，$T$ 乘以损失收敛到一个显式常数。有界的无偏小批量权重保持该极限，且对 $\log T$ 的平均将该定律扩展到 $\log T$ 为 $\sqrt m$ 阶的情况（直至对数因子）。对于冲突标签，我们推导了平衡…

    arXiv:2612.38260v1 Announce Type: cross  Abstract: A network with binary weights and activations has identical cross-entropy on two datasets at every weight setting. Yet straight-through training drives loss to zero on one, while loss on the other grows at least linearly in cumulative step size over an interval that lengthens with width. Backpropagation treats rounding as the identity, so an ignored input coordinate affects updates and gradient inner products reverse the ranking. Our threshold kernel predicts deployed loss in dense three-layer networks of width $m$ by weighting jumps by crossing frequency. Write $T$ for one plus cumulative step size. Under diagonal stability, $T$ times loss converges to an explicit constant as $m,T\to\infty$ with $\log T=o(m^\gamma)$, $0<\gamma<1/18$ fixed. Bounded unbiased minibatch weights preserve the limit, and averaging over $\log T$ extends the law to $\log T$ of order $\sqrt m$, up to logarithmic factors. For conflicting labels we derive equilib
    
[^24]: 以自回归基准检验高维预测

    Testing High-Dimensional Forecasts against Autoregressive Benchmarks

    [https://arxiv.org/abs/2612.38230](https://arxiv.org/abs/2612.38230)

    本文通过在Student-t冲击的GARCH递归标准冲击上进行分部积分，提出一个修正的预测包含统计量，纠正了高维预测相对于自回归基准（如HAR）样本外检验中因估计噪声方差计入不当而导致的中心偏移，并证明其一致渐近正态性且刻画了局部功效。

    

    样本外检验在判断众多预测变量是否优于自回归基准时，会将较大模型的估计噪声方差计入其成绩。当基准模型对目标变量的滞后项进行回归时（正如波动率预测中的HAR模型那样），预测权重依赖于它们所乘的新息，导致这种“信用”出现中心偏移。本文在具有Student-t冲击的GARCH递归的标准冲击中进行分部积分，得到一个修正的预测包含统计量，在无增量信号的零假设下，该统计量在每个预测时点的条件均值均为零。在通过扩展的预窗口样本估计冗余参数后，学生化统计量在GARCH-t类上具有一致渐近正态性。修正后的平方误差比较还附带一个均值为零的噪声惩罚项，其长期方差随预测权重在各窗口间重叠程度的增加而增大；当该重叠较大时，其局部功效随之下降。

    arXiv:2612.38230v1 Announce Type: new  Abstract: Out-of-sample tests of whether many predictors improve on an autoregressive benchmark credit the larger model with the variance of its estimation noise. When the benchmark regresses on lags of the target, as the HAR does in volatility forecasting, the forecast weights depend on the innovations they multiply and the credit is miscentred. I integrate by parts in the standardised shocks of a GARCH recursion with Student-$t$ shocks and obtain a corrected forecast-encompassing statistic that has conditional mean zero at every origin under the null of no incremental signal. With nuisance parameters estimated on an expanding pre-window sample, the studentised statistic is asymptotically normal uniformly over a GARCH-$t$ class. The corrected squared-error comparison carries in addition a mean-zero noise penalty whose long-run variance grows with how far the forecast weights overlap across windows; where that overlap is large, its local power fal
    
[^25]: 基于凸包搜索的鲁棒联邦牛顿方法

    Robust Federated Newton Methods via Convex Hull Search

    [https://arxiv.org/abs/2612.38183](https://arxiv.org/abs/2612.38183)

    该论文提出基于凸包搜索的两种联邦学习算法CHS和MCHS，将带凸包约束的分布式牛顿问题转化为权重优化问题，兼具快速收敛性和对异常设备的鲁棒性。

    

    在现代大规模数据分析中，联邦学习在提升可扩展性、效率和隐私保护方面发挥着关键作用。异质性和鲁棒性是影响联邦学习算法准确性与可靠性的关键因素。在本工作中，我们首先引入了凸包搜索方法。凸包搜索的核心技术洞察在于，我们可以将带有凸包约束的分布式牛顿（或最小二乘）问题重新表述为一个权重优化问题。然后，在凸包搜索的指导下，我们提出了两种联邦学习算法：CHS（凸包搜索）和MCHS（中位数凸包搜索）。所提出的算法具有两个主要优点：快速收敛以及对联邦系统中异常设备的鲁棒性。在理论方面，我们建立了相应的收敛速度和用于统计推断的渐近正态性。大量数值实验表明了所提算法的优越性……

    arXiv:2612.38183v1 Announce Type: cross  Abstract: In modern massive data analysis, federated learning plays a critical role in enhancing scalability, efficiency and privacy protection. Heterogeneity and robustness are key aspects related to the accuracy and reliability of a federated learning algorithm. In this work, we first introduce the convex hull search method. The core technical insight in convex hull search is that we can reformulate the distributed Newton (or least-squares) problem with a convex hull constraint as a weight optimization problem. Then, guided by convex hull search, we propose two federated learning algorithms: CHS (Convex Hull Search) and MCHS (Median Convex Hull Search). The proposed algorithms have two main advantages: fast convergence and robustness to abnormal devices in a federated system. On the theoretical side, the corresponding convergence rate and asymptotic normality for inference are established. Extensive numerical experiments have shown the superio
    
[^26]: 带阻塞约束的随机赌臂凸优化

    Stochastic Bandit Convex Optimization with Blocking Constraints

    [https://arxiv.org/abs/2612.38178](https://arxiv.org/abs/2612.38178)

    该论文研究了带阻塞约束的随机赌臂凸优化问题，证明了最优基准可限制在全局极小点附近半径为 $2p\varepsilon$ 的球内，并据此提出了一种先学习低损失点、再用下置信界探索其邻域可行循环的算法，在满足阻塞约束的前提下有效控制遗憾。

    

    我们研究了带阻塞约束的随机赌臂凸优化问题。在选择一个动作后，与其距离在 $\varepsilon$ 以内的所有动作在接下来的 $p-1$ 轮中都不可用，其中 $p$ 为阻塞周期。由于反复选择某个极小化点通常是不可行的，我们将遗憾相对于一个离线基准来度量，该基准定义为 $p$ 个动作构成的可行循环上平均损失的下确界。我们证明，损失函数与动作集的凸性使得对该基准的搜索可以限制在全局极小点周围半径为 $2p\varepsilon$ 的球内。这一结论启发我们设计并分析了一种算法：该算法首先学习一个低损失点，然后利用下置信界（LCB）在其邻域内探索可行的循环。通过对重复查询进行分组并控制循环之间的转移，我们的算法在满足阻塞约束的同时，将所有探索与转移的开销都计入其中。

    arXiv:2612.38178v1 Announce Type: cross  Abstract: We study stochastic bandit convex optimization with blocking constraints. After an action is selected, all actions within distance $\varepsilon$ become unavailable for the next $p-1$ rounds, where $p$ is the blocking period. Since repeatedly selecting a minimizer is, in general, infeasible, we measure regret against an offline benchmark defined by the infimum average loss over feasible cycles of $p$ actions. We show that the convexity of the loss function and the action set allows the search for this benchmark to be restricted to a ball of radius $2p\varepsilon$ around a global minimizer. This motivates the design and analysis of an algorithm that first learns a point with low loss and then uses lower confidence bounds (LCBs) to explore feasible cycles in its neighborhood. By grouping repeated queries and controlling transitions between cycles, our algorithm respects the blocking constraints and accounts for all exploration and transit
    
[^27]: 使用PSD密度拟合学习高斯混合模型

    Learning Gaussian Mixture Models using PSD Density Fitting

    [https://arxiv.org/abs/2612.38154](https://arxiv.org/abs/2612.38154)

    该论文提出一种基于PSD密度拟合的算法，在无分离性假设下从样本中学习高斯混合模型的密度评估器，运行时间仅为 d^{poly(1/λ_min)log(1/ε)}，避免了以往算法对维度的指数依赖或对分量数的双指数依赖。

    

    我们研究了密度评估以及从 $d$ 维空间中由 $k$ 个高斯分量组成的混合模型中学习采样的问题，其中均值和协方差均未知，且不对底层混合分量做任何分离性假设。我们给出一种算法，可以从由真实高斯混合模型抽取的独立同分布样本中学习一个密度评估器，该模型的最小分量为 $\lambda_{\min}$，在总变差距离下达到精度 $\varepsilon$，其运行时间为 d^{poly(1/λ_min) log(1/ε)}。先前不对分量做强假设（如球形协方差）的密度估计算法，要么对维度 $d$ 呈指数依赖，要么对分量数量 $k$ 呈双指数依赖（即使在常数精度下也是如此）。我们的方法结合了两个要素：首先，我们证明，给定一个包含 $k$ 个元素、能够粗略估计真实……

    arXiv:2612.38154v1 Announce Type: new  Abstract: We study the problems of density evaluation and learning to sample from a mixture of $k$ Gaussian components in $d$ dimensions with unknown means and covariances, without any separation assumptions on the underlying mixture components. We give an algorithm that learns a density evaluator from i.i.d. samples drawn from the true Gaussian mixture model (GMM) with minimum weight $\lambda_{\min}$ within accuracy $\varepsilon$ in total variation distance using \[ d^{\mathrm{poly}(1/\lambda_{\min})\log(1/\varepsilon)} \] runtime. Prior density estimation algorithms, that do not make strong assumptions on the components (like spherical covariances), have either exponential dependence on $d$ or have doubly exponential dependence on the number of components $k$ (even for constant accuracy).   Our approach combines two ingredients: First, we show that, given a list of Gaussian distributions that contains $k$ elements that coarsely estimate the true
    
[^28]: 在线模仿学习中噪声的代价

    The Price of Noise in Online Imitation Learning

    [https://arxiv.org/abs/2612.38141](https://arxiv.org/abs/2612.38141)

    该论文刻画了在线模仿学习中专家答案以概率 η 被腐蚀时的最优样本复杂度，证明所需轮次数为 log|Π|/ε 乘以噪声代价因子 (1−η+η min(κ,H/ε))/(1−η)²，且单一算法在期望和高概率下均可达到该界。

    

    专家即使会犯错，也可以通过示范来进行教学。在在线模仿学习中，学习者尝试执行任务，并就其所到达的每一种情境向专家询问应当怎么做。我们让每个回答以概率 η 来自一个已知的腐蚀分布，并研究学习者需要多少轮次才能匹配干净专家的轨迹。已知的理论保证随时间跨度 H 以 H² 的规模增长，或随候选策略数量 |Π| 增长。这种代价究竟来自频繁的错误，还是来自漫长的任务？在常数因子范围内，对于平方 Hellinger 误差 ε，最优的轮次数为 log|Π|/ε 乘以噪声代价因子 (1−η+η min(κ,H/ε))/(1−η)²，其中 κ 限制了噪声执行某动作比候选策略更频繁的程度。单一算法在期望意义和高概率下均能达到这一轮次数。无论是错误率还是时间跨度，都不是决定这一代价的关键因素。

    arXiv:2612.38141v1 Announce Type: cross  Abstract: An expert can teach by example even if it makes mistakes. In online imitation learning, the learner attempts the task and asks the expert what to do in every situation it reaches. We let each answer come from a known corruption distribution with probability $\eta$ and ask how many episodes the learner needs to match the trajectories of the clean expert. Known guarantees grow with $H^2$ for the horizon $H$ or with the number $|\Pi|$ of candidate policies. Does the cost come from frequent mistakes or from long tasks? Up to constant factors, the optimal number of episodes for a squared Hellinger error $\varepsilon$ is $\log|\Pi|/\varepsilon$ times the price of noise $(1-\eta+\eta\min(\kappa,H/\varepsilon))/(1-\eta)^2$, where $\kappa$ bounds how much more often the noise plays an action than the candidates do. A single algorithm attains this number, in expectation and with high probability. Neither the error rate nor the horizon sets the p
    
[^29]: TASK：基于核函数的可扩展任务感知训练集选择方法

    TASK: Scalable Task-Aware Training Set Selection with Kernels

    [https://arxiv.org/abs/2612.38090](https://arxiv.org/abs/2612.38090)

    TASK是一个基于核相似度的可扩展训练数据选择框架，通过地标样本的低秩核近似实现线性时间复杂度，可处理超过一亿样本的候选池，并在提升稀有类别覆盖的同时将选择时间降低数个数量级。

    

    大规模数据集通常包含许多冗余或噪声样本，因此训练数据的选择变得十分重要。我们提出了基于核函数的任务感知选择框架，这是一个利用核相似度来选择训练样本的可扩展框架。TASK通过基于核函数的目标函数来学习选择权重，在整个候选样本池中平衡样本的代表性与多样性。为了提高可扩展性，TASK从一小组地标样本构建低秩核近似，在固定的地标样本预算下实现线性时间复杂度。学习到的权重用于指导训练子集的随机采样。在多种下游任务和数据模态上的实验表明，TASK在各种预算下的多数指标上始终排名前二，提高了对稀有和欠代表类别的覆盖率，并且可以扩展到超过10^8个样本的候选池，同时将选择时间减少了数个数量级。

    arXiv:2612.38090v1 Announce Type: new  Abstract: Large-scale datasets often contain many redundant or noisy samples, making training data selection important. We propose Task-aware Selection with Kernels (TASK), a scalable framework that selects training cases using kernel similarities. TASK learns selection weights through a kernel-based objective that balances sample representativeness and diversity across the candidate pool. To improve scalability, TASK builds a low-rank kernel approximation from a small set of landmark cases, yielding linear time complexity under a fixed landmark budget. The learned weights guide stochastic sampling of a training subset. Experiments across diverse downstream tasks and data modalities show that TASK consistently ranks in the top two on most metrics at various budgets, improves coverage of rare and underrepresented classes, and scales to candidate pools of more than $10^{8}$ samples while reducing selection time by orders of magnitude. The TASK Pytho
    
[^30]: 扩散模型的无分布正则性界

    Distribution-Free Regularity Bounds for Diffusion Models

    [https://arxiv.org/abs/2612.37978](https://arxiv.org/abs/2612.37978)

    本文刻画了扩散模型最优去噪预测器在复空间中的解析延拓半径与噪声尺度之间的精确权衡关系，确定了解析延拓失败的最坏情况概率的指数衰减率与多项式前因子，并证明最优欧氏空间解析半径按 σ(log d)/√d 随维数缩放。

    

    高斯平滑使得扩散模型中的最优噪声预测器对任意目标分布都是无穷可微的。然而，含噪观测的微小变化可能将后验质量在数据空间中相距很远的区域之间转移。我们研究这种竞争如何影响预测器的正则性以及扩散采样器的局部离散化误差。通过分析高斯似然在复扰动下的抵消方式，我们刻画了空间解析半径与噪声尺度之间的尖锐权衡。在固定维数下，我们考虑解析延拓在给定复邻域上失败的最坏情况概率，精确确定了其指数衰减率，并在常数因子范围内确定了其多项式前因子。在固定置信度和噪声水平 σ 下，最优欧氏空间半径随维数 d 的标度为 σ(log d)/√d，相比之下为 σ/√d（原文摘要在此处截断）。

    arXiv:2612.37978v1 Announce Type: cross  Abstract: Gaussian smoothing makes the optimal noise predictor in diffusion models infinitely differentiable for any target distribution. Yet small changes in the noisy observation can shift posterior mass between widely separated regions of data space. We study how this competition affects the regularity of the predictor and the local discretization error of diffusion samplers. By analyzing how Gaussian likelihoods cancel under complex perturbations, we characterize the sharp trade-off between the radii of analyticity in space and noise scale. In fixed dimension, we consider the worst-case probability that analytic extension fails on a prescribed complex neighborhood. We determine its exponential decay rate exactly and its polynomial prefactor up to constant factors. At fixed confidence and noise level $\sigma$, the optimal Euclidean spatial radius scales as $\sigma(\log d)/\sqrt{d}$ with dimension $d$, compared with $\sigma/\sqrt{d}$ for the n
    
[^31]: 源对齐还是信号强度？方向估计中辅助信息的价值

    Source Alignment or Signal Strength? The Value of Side Information in Direction Estimation

    [https://arxiv.org/abs/2612.37971](https://arxiv.org/abs/2612.37971)

    该论文证明归一化 James-Stein 规则无需任何辅助信息即可在每个信号强度下达到已知长度时的极小极大遗憾速率，并且当均值垂直于源方向的分量平方长度可被渐近估计时，仅知道与源方向的夹角在局部上至少与知道长度同样有价值，可消除至少九分之八的主导性局部极小极大遗憾。

    

    学习者需要从一个带噪声的观测和一个精度未知的源方向来估计某个均值向量的方向。哪种辅助信息更有帮助：知道均值的长度，还是知道它与源方向之间的夹角？本文以估计方向与真实方向之间的期望余弦值作为评分标准，并以同时给定这两个数字的学习者所能保证的最佳得分为基准。极小极大遗憾定义为相对于该基准的最小最坏落差。在各向同性高斯噪声下，一个归一化的 James-Stein 规则不使用这两个数字中的任何一个，却能在任意信号强度下都达到已知长度情形下的极小极大遗憾速率。然而相同的速率可能掩盖巨大的局部增益。为比较同一均值附近的增益，本文考虑均值垂直于源方向的分量：当该分量的平方长度能够以趋于零的相对误差被估计时，在局部意义上，知道夹角至少与知道长度同样有价值；仅知道夹角就能消除至少九分之八的主导性局部极小极大遗憾。

    arXiv:2612.37971v1 Announce Type: cross  Abstract: A learner estimates a mean vector's direction from a noisy observation and a source direction of unknown accuracy. Which helps more, knowing the mean's length or its angle to the source? We score estimates by their expected cosine with the true direction. Our benchmark is the best score a learner given both numbers can guarantee. Minimax regret is the smallest worst-case shortfall from this benchmark. Under isotropic Gaussian noise, a normalized James-Stein rule uses neither number yet matches the minimax regret rate for known length at every signal strength. Equal rates can hide large local gains. To compare the gains near the same mean, consider its component perpendicular to the source. When the squared length of this component can be estimated with vanishing relative error, knowing the angle is at least as valuable locally as knowing the length. The angle alone removes at least eight ninths of the leading local minimax regret incur
    
[^32]: 在保持统计收敛速率的同时快速近似学习算法

    Quickly approximating a learning algorithm while preserving its statistical rate

    [https://arxiv.org/abs/2612.37967](https://arxiv.org/abs/2612.37967)

    本文提出一种随机近似策略，通过在与完整参数集渐近等价的随机参数子集上进行优化，在保持快速收敛速率保证的同时，显著降低了具有良好统计性能的学习算法的拟合时间复杂度。

    

    在许多统计问题中，特别是在缺失数据的半参数估计和因果推断中，冗余参数（nuisance parameters）的估计量需要以“快速”的速率在基于损失的差异性度量下收敛到真实的底层函数。具有良好收敛速率的非参数估计量可以通过张量积模型或其他包含极大量参数的形式来构建。因此，这些估计量在拟合现代数据集时往往计算量过大，即使是变量或观测数量中等的数据集也是如此。在本工作中，我们描述了一种随机近似策略，它可以在保持这些学习算法所期望的快速收敛速率保证的同时，降低拟合它们的时间复杂度。该策略通过在一个与完整参数集渐近等价的随机参数子集上进行优化来实现。我们分析了有限样本误差界，并识别了渐近可忽略的……

    arXiv:2612.37967v1 Announce Type: cross  Abstract: In many statistical problems, especially in semi-parametric estimation for missing data and causal inference, estimators of nuisance parameters are required to converge in loss-based dissimilarity to the true underlying function at a "fast" rate. Non-parametric estimators possessing favorable convergence rates may be constructed using a tensor product model or some other form with an extremely large number of parameters. As such, they are often too computationally intensive to fit on modern datasets, even those with a moderate number of variables or observations. In this work, we describe a random approximation strategy that can reduce the time complexity of fitting such learning algorithms while preserving their desirable fast convergence rate guarantees. This strategy works by optimizing over a random subset of parameters asymptotically equivalent to the full set. We analyze finite-sample error bounds and identify asymptotically negl
    
[^33]: Transformer 不仅对电路难算，对机器同样难算

    Transformers Are Hard for Machines, Not Only for Circuits

    [https://arxiv.org/abs/2612.33089](https://arxiv.org/abs/2612.33089)

    本文证明计算 transformer 所需的 $LH \cdot N^{\omega-o(1)}$ 时间下界在允许算法根据计算值进行分支的 Word-RAM 模型（数值分支算法）中依然成立，从而将已有的算术电路复杂度下界扩展到更贴近真实机器的计算模型，回答了 Saha 等人提出的公开问题。

    

    arXiv:2612.33089v1 公告类型：cross（跨列表发布）。摘要：Saha、Xu、Ye 和 Yu 构造了一个 transformer，证明当 $\omega > 2$ 时，任何扩展算术电路都无法用少于 $LH \cdot N^{\omega - o(1)} - O(LH \cdot N^2)$ 个门来计算它，并提出了一个问题：该下界在 Word-RAM（字随机存取机）模型中是否仍然成立——该模型中的算法可以根据其计算出的值进行分支。我们证明了一个定理，其推论对接下来定义的“数值分支”算法类回答了他们的问题，对所有 $\omega \geq 2$ 给出了时间下界 $LH \cdot N^{\omega-o(1)}$。如果一个 Word-RAM 算法对实数单元的操作仅来自 $\{+, -, \times, /, \exp, \ln\}$，且实数值只能通过两种方式进入字存储器——其一是比较操作，其二是被一个水平集为区间可数并集的函数读取其比特位——我们便称该算法为“数值分支”算法。修正线性激活、argmax、阈值掩码和 top-k 检索都可以由数值分支算法计算。定理内容为：如果每个扩展算术电路 agr……（摘要在此处被截断）

    arXiv:2612.33089v1 Announce Type: cross  Abstract: Saha, Xu, Ye, and Yu construct a transformer that no extended arithmetic circuit computes in fewer than $LH \cdot N^{\omega - o(1)} - O(LH \cdot N^2)$ gates when $\omega > 2$, and ask whether the bound survives in the Word-RAM model, whose algorithms branch on the values they compute. We prove one theorem, and a corollary answers their question for the numerically-branched algorithms defined next, with time lower bound $LH\cdot N^{\omega-o(1)}$ for all $\omega\ge2$.   Call a Word-RAM algorithm numerically-branched if its operations on real cells come from $\{+, -, \times, /, \exp, \ln\}$ and a real value reaches word memory only in two ways. One is a comparison; the other is a read of its bits by a function whose level sets are countable unions of intervals. Rectified activations, argmax, threshold masking, and top-$k$ retrieval are all computed by numerically-branched algorithms.   The theorem: if every extended arithmetic circuit agr
    
[^34]: 共享输入如何防止重尾拖慢模型选择：一项极小极大分离分析

    When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation

    [https://arxiv.org/abs/2612.30107](https://arxiv.org/abs/2612.30107)

    本文证明，在共同输入上对候选模型与参考模型进行同步评估，可借助两者损失之差的轻尾性显著提升基于期望短缺（ES）的模型选择速率，达到独立评估在重尾边际损失下无法实现的最优极小极大遗憾。

    

    在性能相近的模型之间进行选择可能需要大量评估，尤其是当罕见的大额损失会影响它们的排名时。我们研究在共同输入上评估模型如何改变通过期望短缺（Expected Shortfall, ES，即固定上尾比例内的平均损失）进行选择的最优速率，以及在独立评估下仍能达到什么水平。针对 $K$ 个候选模型和一个参考模型，在使用相同的边际损失分布且每个模型有 $n$ 个观测值的条件下，我们刻画了在共同输入上同步评估与独立评估两种情形下的模型选择问题。参考损失具有有界的 $p$ 阶矩（$1<p\le 2$），而候选模型损失与参考模型损失在同一输入上的差值具有一致有界的 $L^r$ 范数（$2\le r\le\infty$）。在这一矩界固定的模型类上，我们建立了期望简单遗憾的匹配极小极大速率，其中期望简单遗憾定义为被选候选模型与最佳模型之间的期望 ES 差距……（原文摘要至此截断）

    arXiv:2612.30107v1 Announce Type: cross  Abstract: Selecting among models with similar performance can require many evaluations, especially when rare large losses affect their ranking. We study how evaluating models on common inputs changes the optimal rate of selection by Expected Shortfall (ES), the average loss over a fixed upper-tail fraction, and what remains achievable from independent evaluations. For $K$ candidates and one reference, we characterize model selection under synchronized evaluation on common inputs and independent evaluation, using the same marginal loss distributions and $n$ observations per model. The reference loss has a bounded $p$th moment, with $1<2$, while differences between candidate and reference losses on the same input have uniformly bounded $L^r$ norms, with $2\le r\le\infty$. Over this class with fixed moment bounds, we establish matching minimax rates for expected simple regret, defined as the expected ES gap between the selected candidate and the be
    
[^35]: 基于协方差匹配的广义贝叶斯后验学习率选择

    Learning rate selection for generalized Bayesian posteriors by covariance matching

    [https://arxiv.org/abs/2612.21191](https://arxiv.org/abs/2612.21191)

    本文提出通过协方差匹配来选择广义贝叶斯后验的学习率，最优学习率具有闭式解，能在计算成本远低于广义后验校准的情况下实现接近名义水平的可信区间覆盖率。

    

    广义贝叶斯后验用直接针对感兴趣量的损失函数（如条件分位数）替代似然函数，但其可信区间的宽度依赖于一个必须选择的学习率。在本工作中，我们通过将后验协方差与参考协方差相匹配来选择学习率，并使用对称正定矩阵之间的距离来度量失配程度。由于学习率仅对渐近后验协方差进行缩放，最优学习率具有闭式解，且在对数欧氏距离和仿射不变距离下是相同的。在仿真例子中，所提出的方法给出的可信区间覆盖率接近名义水平，且计算成本远低于广义后验校准。

    arXiv:2612.21191v1 Announce Type: cross  Abstract: Generalized Bayesian posteriors replace the likelihood with a loss function that targets a quantity of interest directly, such as a conditional quantile, but the width of their credible regions depends on a learning rate that must be chosen. In this work, we select the learning rate by matching the posterior covariance to a reference covariance, measuring the mismatch with distances between symmetric positive definite matrices. Because the learning rate only rescales the asymptotic posterior covariance, the optimal learning rate has a closed form and is the same under the log-Euclidean and affine-invariant distances. In simulation examples, the proposed methods give credible intervals with coverage close to the nominal level, at a much lower computational cost than generalized posterior calibration.
    
[^36]: 期望批量最优传输计划的精确误差渐近性：半离散情形

    Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case

    [https://arxiv.org/abs/2612.01230](https://arxiv.org/abs/2612.01230)

    本文首次确定了半离散情形下小批量最优传输中期望批量计划与总体最优计划之间误差的精确渐近速率，证明平方 2-Wasserstein 误差乘以 $k^{3/2}$ 收敛到由 Laguerre 单元、源密度与对偶权重协方差决定的显式常数 $4\Lambda/(3\sqrt{\pi})$。

    

    小批量最优传输通过求解一个小型分配问题将 $k$ 个源样本与 $k$ 个目标样本进行配对，并被广泛用于为流匹配构建耦合。期望批量计划与总体最优计划之间存在差异，而目前关于该误差的可用上界与平方 Wasserstein 距离在 $k^{-2}$ 到 $k^{-1/2}$ 之间的任意衰减速率都相容。我们考虑 $\mathbb{R}^d$ 上满足可积性条件的光滑对数凹源分布（包括高斯分布）以及有限支撑的目标分布，并确定了该误差的精确渐近行为：期望批量计划与最优计划之间的平方 2-Wasserstein 距离乘以 $k^{3/2}$ 后收敛到 $4\Lambda/(3\sqrt{\pi})$，其中 $\Lambda$ 是关于最优计划的 Laguerre 单元、单元面上的源密度以及批量对偶权重协方差的显式泛函。维度仅通过 $\Lambda$ 影响该结果。

    arXiv:2612.01230v1 Announce Type: cross  Abstract: Minibatch optimal transport couples $k$ source samples with $k$ target samples by solving a small assignment problem, and is widely used to build couplings for flow matching. The expected batch plan differs from the population optimal plan, and the available bounds on this error are compatible with any rate of decay of the squared Wasserstein distance between $k^{-2}$ and $k^{-1/2}$. We consider a smooth log-concave source on $\mathbb{R}^d$ satisfying an integrability condition (Gaussians included) and a finitely supported target, and determine the exact asymptotic behaviour of the error: $k^{3/2}$ times the squared 2-Wasserstein distance between the expected batch plan and the optimal plan converges to $4\Lambda/(3\sqrt{\pi})$, where $\Lambda$ is an explicit functional of the Laguerre cells of the optimal plan, the source density on their faces, and the covariance of the batch dual weights. The dimension enters only through $\Lambda$.
    
[^37]: 具有对抗性奖励的线性马尔可夫决策过程中的差分隐私策略优化

    Differentially Private Policy Optimization in Linear MDPs with Adversarial Rewards

    [https://arxiv.org/abs/2611.33469](https://arxiv.org/abs/2611.33469)

    本文针对具有未知转移和自适应对抗性奖励的线性MDP，提出了一种结合批量化PPO与乐观策略评估的差分隐私策略优化算法，在联合差分隐私下同时保护轨迹与奖励数据，并实现了保留 $\widetilde{O}\left(K^{3/4}\right)$ 主导项的高概率遗憾界。

    

    个性化服务中的强化学习（RL）通常依赖于敏感的交互数据。出于保护这些数据的需求，我们研究了在全信息反馈下、具有未知转移和自适应对抗性线性奖励的分段式线性马尔可夫决策过程（MDP）中的差分隐私（DP）策略优化。这一设定带来了两个关键挑战：过去的轨迹会被重复用于策略评估，且奖励的选择可能依赖于先前发布的私有统计量。所提出的算法将批量化的近端策略优化（PPO）更新与乐观策略评估相结合，利用私有回归统计量和奖励估计，在联合差分隐私（JDP）下同时保护轨迹和奖励函数。在所有其他参数固定的情况下，我们的高概率遗憾界保留了关于回合数的主要 $\widetilde{O}\left(K^{3/4}\right)$ 依赖关系。

    arXiv:2611.33469v1 Announce Type: new  Abstract: Reinforcement learning (RL) in personalized services often relies on sensitive interaction data. Motivated by the need to protect these data, we study differentially private (DP) policy optimization in episodic linear Markov decision processes (MDPs) with unknown transitions and adaptive adversarial linear rewards under full-information feedback. This setting poses two key challenges: past trajectories are repeatedly reused for policy evaluation, and reward choices may depend on previously released private statistics. The proposed algorithm combines batched proximal policy optimization (PPO) updates with optimistic policy evaluation, using private regression statistics and reward estimates to protect both trajectories and reward functions under joint differential privacy (JDP). With all other parameters fixed, our high-probability regret bound retains the same leading $\widetilde{O}\left(K^{3/4}\right)$ dependence on the number of episod
    
[^38]: 学习一个区间需要多少次错误？区间及其并集的精确 Littlestone 维数

    How many mistakes does it take to learn an interval? Exact Littlestone dimensions of intervals and their unions

    [https://arxiv.org/abs/2611.28727](https://arxiv.org/abs/2611.28727)

    本文精确确定了离散区间与区间并集的 Littlestone 维数，证明强迫 d 次错误所需的最小域规模遵循一个三段式规律，并发现常见的“等待正样本后二分搜索端点”学习算法并非最优。

    

    假设类的 Littlestone 维数等于在线学习者在面对自适应对手时所能保证的最少犯错次数。对于 m 个点上的离散区间以及 j 个区间的并集，此前人们只知道其增长阶，而我们给出了精确值。对每个切换预算 k（当 k 为奇数时两端的标签被固定），能强迫 d 次错误的最小规模遵循一个三段式规律：当 d≤k 时为 d+1，随后为 2d−k+1，而在 d 超过 ⌈3k/2⌉+k−1 之后，规模每翻倍恰好增加 k 次错误。m 个点上 j 个区间的并集对应于 k=2j 且规模为 m+1，而单个区间给出阈值序列 1,2,3,5,7,10,14,20,…。等待正样本出现再对两个端点做二分搜索的自然学习算法并非最优：在 10^5 以下的所有域规模中，有 50,847 个规模可使其被迫多犯一次错误。上界来自间隙势函数与块配对学习器（原文摘要在此处截断）。

    arXiv:2611.28727v1 Announce Type: new  Abstract: The Littlestone dimension of a hypothesis class equals the smallest number of mistakes an online learner can guarantee against an adaptive adversary. For discrete intervals and unions of $j$ intervals on $m$ points, only its order of growth was known. We determine it exactly. For every switch budget $k$ (with both end labels fixed when $k$ is odd), the smallest size on which $d$ mistakes can be forced follows a three-regime law: $d+1$ while $d\le k$, then $2d-k+1$, and beyond $d=\lceil 3k/2\rceil+k-1$ doubling the size adds exactly $k$ mistakes. Unions of $j$ intervals on $m$ points correspond to $k=2j$ and size $m+1$, and a single interval gives the thresholds $1,2,3,5,7,10,14,20,\dots$. The natural learner that waits for a positive example and binary-searches both endpoints is not optimal: it can be forced into one extra mistake for 50,847 of the domain sizes below $10^5$. Upper bounds come from a gap potential and a block-pairing lear
    
[^39]: 盲去噪的统计理论：从单个样本对噪声水平的极小极大估计

    A statistical theory for blind denoising: minimax estimation of the noise level from a single sample

    [https://arxiv.org/abs/2609.33008](https://arxiv.org/abs/2609.33008)

    该论文为盲去噪建立了统计理论，刻画了在已知信号分布下从单个样本估计高斯噪声水平的极小极大风险，并证明带约束的极大似然估计器在对数因子内达到该最优速率。

    

    受扩散模型中盲去噪的启发，我们研究了在已知信号分布 $P$ 的条件下，从单个 $d$ 维观测值估计各向同性高斯噪声精度的问题。我们在宽度为 $\Delta_\Lambda$ 的固定紧区间 $\Lambda$ 上以平方误差衡量估计性能。对于支撑集位于半径为 $R$ 的球内且覆盖复杂度至多为 $k$ 的信号分布，当 $1\le k\lesssim_\Lambda d$ 且 $R^2\gtrsim_\Lambda k$ 时，极小极大风险为 $\widetilde{\Theta}_\Lambda(\min\{\Delta_\Lambda^2,d^{-1}+k^2d^{-2}\})$。带约束的极大似然估计器在对数因子范围内达到该速率。下界的证明利用了同一已知信号分布在两个噪声水平下的比较。在饱和之前，潜在信号的变化可以掩盖量级为 $k/d$ 的精度变化，因此估计单个标量可能承担远高于 $d^{-1}$ 的风险。对于 $\alpha$-强对数凹信号，一种以 $P$ 为中心的范数估计器（摘要在此处截断）

    arXiv:2609.33008v2 Announce Type: replace-cross  Abstract: Motivated by blind denoising in diffusion models, we study estimation of the precision of isotropic Gaussian noise from a single $d$-dimensional observation with known signal law $P$. We measure squared error over a fixed compact interval $\Lambda$ of positive precisions with width $\Delta_\Lambda$. For signal laws whose support lies in a ball of radius $R$ and has covering complexity at most $k$, the minimax risk is $\widetilde{\Theta}_\Lambda(\min\{\Delta_\Lambda^2,d^{-1}+k^2d^{-2}\})$ when $1\le k\lesssim_\Lambda d$ and $R^2\gtrsim_\Lambda k$. The constrained maximum-likelihood estimator attains this rate up to logarithmic factors. The lower bound uses the same known signal law at two noise levels. Before saturation, latent signal variation can mask a precision change of order $k/d$, so estimating a single scalar can incur risk well above $d^{-1}$. For $\alpha$-strongly log-concave signals, a $P$-centered norm estimator atta
    
[^40]: 松弛局部差分隐私下的更快学习

    Faster Learning under Relaxed Local Differential Privacy

    [https://arxiv.org/abs/2609.05034](https://arxiv.org/abs/2609.05034)

    提出一种基于对称化Gamma噪声的松弛局部差分隐私机制，使密度估计的收敛速率显著快于经典局部差分隐私并更接近非隐私的最优速率，同时实现了无需光滑度信息的自适应估计。

    

    我们研究在松弛局部差分隐私条件下的密度估计问题，该条件要求私有化后的分布与原分布在全变差距离上α-接近。我们证明，对每个敏感观测添加独立的、具有对称化Gamma分布的噪声即可达到α-TV-LDP。我们证明，对于r-Sobolev光滑函数，反卷积估计器在逐点估计上达到了 (nα)^(-(2r-1)/(2r)) 的收敛速率（至多相差对数因子），这比经典α-LDP下的 (nα²)^(-(2r-1)/(2r+1)) 更快，且更接近非隐私的极小极大最优速率 n^(-(2r-1)/(2r))。接着，我们利用Goldenshluger-Lepski方法构建了无需光滑度信息的自适应程序，并证明了我们的速率在私有化方案的卷积模型中是最优的。我们通过实现一个无需添加更多噪声的神经网络估计器，展示了这一简单隐私机制的优势。

    arXiv:2609.05034v1 Announce Type: cross  Abstract: We consider density estimation under the relaxed local differential privacy condition that the privatized distributions are $\alpha$-close in total variation distance. We show that adding independent noise with a convenient symmetrized Gamma distribution to each sensitive observation attains the $\alpha$-TV-LDP. We prove that the deconvolution estimator of $r$-Sobolev smooth functions attains the pointwise rate $(n\alpha)^{-\frac{2r-1}{2r}}$ up to log factors which is faster than $(n\alpha^2)^{-\frac{2r-1}{2r+1}}$ under the classical $\alpha$-LDP and closer to the nonprivate minimax rate $n^{-\frac{2r-1}{2r}}$. Next, we use a Goldenshluger-Lepski procedure to build a free of the smoothness adaptive procedure and show optimality of our rates in the convolution model of our privatisation scheme. We illustrate the benefits of this simple privacy mechanism by implementing a neural network estimator which does not need to add more noise in 
    
[^41]: 度量空间上一致Lipschitz回归的闭式公式及其稀疏神经网络实现

    A Closed-Form Formula for Consistent Lipschitz Regression on Metric Spaces with Sparse Neural Network Realizations

    [https://arxiv.org/abs/2609.03129](https://arxiv.org/abs/2609.03129)

    本文提出一个简单的闭式“两阶段”复合公式，用于从含噪观测中重构度量空间上的Lipschitz函数，并给出同时控制逼近与统计误差、且优化误差为零的高概率一致恢复保证。

    

    许多经典的机器学习方法，如核岭回归（KRR）和支持向量回归（SVR），在计算和分析上都是易于处理的，因为它们的估计器要么具有闭式表达式，要么通过最小化凸训练目标获得；而这两个特性对于深度神经网络通常都不可用。为了解决这一问题，我们引入了一个简单的闭式“两阶段”复合公式 $\hat{f}$，用于从 $N$ 个独立同分布的含噪观测中重构度量空间 $(\mathcal X,\rho)$ 上的未知 Lipschitz 函数 $f:\mathcal{X}\to \mathbb{R}$。我们的主要结果是一个高概率一致（$L^{\infty}$）恢复保证，该保证同时控制逼近误差和统计误差，且优化误差为零；特别地，我们不需要假设能够访问近似经验风险最小化（ERM）的预言机。其次，我们的次要主要结果在三个互补的意义上确立了我们公式的最优性：1）函数空间：在 Ahlfors 正则度量……（摘要在此处被截断）

    arXiv:2609.03129v1 Announce Type: cross  Abstract: Several classical machine-learning methods, such as KRRs and SVRs, are both computationally and analytically tractable since their estimators either admit closed-form expressions or are obtained by minimizing convex training objectives; neither feature is generally available for deep neural networks. We address this by introducing a simple closed-form ``two-stage'' compositional formula $\hat{f}$ for reconstructing an unknown Lipschitz function $f:\mathcal{X}\to \mathbb{R}$ on a metric space $(\mathcal X,\rho)$ from $N$ i.i.d. noisy observations.   Our main result is a high-probability uniform ($L^{\infty}$) recovery guarantee that jointly controls approximation and statistical errors while enjoying an optimization error of zero; in particular, we do not assume oracle access to an approximate ERM. Our secondary main results establish the optimality of our formula in three complementary senses. 1) Function space: On Ahlfors-regular metr
    
[^42]: 自回归随机神经网络模型中的不确定性传播

    Uncertainty propagation in auto-regressive random neural network models

    [https://arxiv.org/abs/2608.20483](https://arxiv.org/abs/2608.20483)

    本文提出了一种基于Leaky ReLU分段线性结构的解析与粒子方法，用于随机神经网络及其自回归模型中的不确定性传播，实现了输出概率密度、特征函数及均值和协方差的精确或近似计算。

    

    arXiv:2608.20483v1 公告类型：交叉 摘要：我们开发了用于随机神经网络模型中不确定性传播的解析和粒子方法，其中输入和网络参数均允许为随机变量。基于Leaky ReLU激活函数的分段线性结构，我们推导了神经网络输出相对于其输入和参数扰动的局部近似。该近似对于保持网络激活模式的扰动是精确的，它使我们能够计算网络输出的概率密度函数和特征函数的解析表达式，以及其均值和协方差的闭式近似。我们将此不确定性传播框架扩展到一步演化映射由随机神经网络表示的自主动力系统。该映射的重复应用定义了一个自回归模型，为此我们推导了递归方程。

    arXiv:2608.20483v1 Announce Type: cross  Abstract: We develop analytical and particle-based methods for uncertainty propagation in random neural network models, where both the inputs and network parameters are allowed to be random. Building on the piecewise-linear structure of the Leaky ReLU activation function, we derive a local approximation of the neural network output with respect to perturbations in both its inputs and parameters. This approximation is exact for perturbations that preserve the network activation pattern, and it allows us to compute analytical expressions for the probability density function and characteristic function of the network output, together with closed-form approximations for its mean and covariance. We extend this uncertainty propagation framework to autonomous dynamical systems whose one-step evolution map is represented by a random neural network. Repeated application of this map defines an autoregressive model, for which we derive recursive equations 
    
[^43]: COMPACT：基于穷举且非冗余不变关系集合的谱调整得分

    COMPACT: Spectral Adjustment Scores from an Exhaustive and Nonredundant Set of Invariant Relations

    [https://arxiv.org/abs/2608.10305](https://arxiv.org/abs/2608.10305)

    该论文提出COMPACT方法，通过穷举检验候选得分、处理与结局之间（允许潜在变量）的所有因果图，识别出在处理到结局的边被添加或移除时保持不变的无条件与条件依赖关系的穷举且非冗余集合，从而构建谱调整得分以辅助因果调整变量选择。

    

    观测数据集通常包含大量基线变量，然而在估计因果效应时，研究者可能并不知道哪些变量应纳入调整集合。混杂信息也可能微弱地分布在多个变量之中。倾向得分可以通过在二值处理下将高维协变量缩减为一个标量来简化调整过程。尽管倾向得分是最粗的平衡得分，但这一平衡性质并不一定能够区分与调整相关的因果结构。我们转而检验候选得分、处理和结局之间的所有因果图，同时允许存在潜在变量。在忠实性假设下，我们识别出所有在添加或移除处理到结局的边时保持不变的无条件与条件依赖关系，并将处理效应估计留给下游分析。这些关系共同定义了最小兼容的……

    arXiv:2608.10305v2 Announce Type: replace-cross  Abstract: Observational datasets frequently contain many baseline variables, yet investigators estimating causal effects may not know which variables to include in the adjustment set. Confounding information may also be distributed weakly across many variables. Propensity scores can simplify adjustment by reducing high-dimensional covariates to a scalar with binary treatment. Although the propensity score is the coarsest balancing score, this balancing property does not necessarily distinguish among causal structures relevant to adjustment. We instead examine all causal graphs among a candidate score, treatment, and outcome while allowing latent variables. Under faithfulness, we identify all unconditional and conditional dependence relations that remain unchanged when the treatment-to-outcome edge is added or removed, leaving treatment-effect estimation to the downstream analysis. Together, these relations define the smallest compatible 
    
[^44]: 基于约束混合策略GroupDRO的公平系统提示选择方法

    Equitable System-Prompt Selection via Constrained Mixed-Strategy GroupDRO

    [https://arxiv.org/abs/2608.04339](https://arxiv.org/abs/2608.04339)

    该论文提出一种约束混合策略GroupDRO框架，通过为现有系统提示池中的提示分配权重来最小化跨评估指标和分组的最坏情况信息质量损失，从而确保不同表述方式的语义等价问题都能获得公平且高质量的回答。

    

    大型语言模型越来越多地被用于信息检索，然而语义等价但表述方式不同的问题可能得到质量差异很大的回答。系统提示被广泛用于引导模型的响应行为，但它们通常针对平均情况的质量进行优化，因此某些问题表述仍可能得到不完整或低质量的回答。为解决这一问题，我们构建了一个用于系统提示选择的约束混合策略GroupDRO框架。该框架不直接优化系统提示文本，而是为现有提示池中的系统提示分配权重，以最小化跨评估指标和分组的最坏情况信息质量损失，同时约束平均损失保持在接近基于平均选择方法的水平。由于提示池的生成与选择过程是解耦的，该方法可适用于任何系统提示池，并能利用互补系统提示的集成组合来提升效果。

    arXiv:2608.04339v2 Announce Type: replace-cross  Abstract: Large language models are increasingly used for information seeking, yet semantically equivalent questions phrased in different ways can receive answers of considerably different quality. System prompts are widely employed to steer response behavior, but they are typically optimized for average-case quality, so some question phrasings may still receive incomplete or low-quality answers. To address this, we formulate a constrained mixed-strategy GroupDRO framework for system-prompt selection. Instead of optimizing the system-prompt text, the framework assigns weights to system prompts in an existing pool to minimize the worst-case information-quality loss across evaluation metrics and groups, while constraining the mean loss to stay close to that of average-based selection. Because pool generation and selection are decoupled, the method applies to any system-prompt pool and can leverage an ensemble of complementary system prompt
    
[^45]: 高斯过程后验采样的差分隐私

    Differential Privacy of Gaussian Process Posterior Sampling

    [https://arxiv.org/abs/2606.17995](https://arxiv.org/abs/2606.17995)

    该论文首次证明高斯过程后验采样的内在随机性本身即可提供差分隐私保证，并通过分离后验均值与数据依赖协方差两条泄露通道，确定有效岭正则化和协方差尺度为控制隐私的关键量。

    

    我们研究了当整个训练集（包括协变量和响应）均为隐私数据时，发布高斯过程（GP）函数型后验样本路径的隐私问题。与注入外部噪声的标准差分隐私（DP）机制不同，后验采样本身具有内在随机性，我们证明了这种随机性能够提供有用的隐私保证。我们推导了Rényi-DP保证，将通过后验均值的隐私泄露与由数据依赖的后验协方差所导致的独立泄露通道分离开来。该分析确定了有效岭正则化和协方差尺度是控制隐私的主要量，并在若干实际感兴趣的情形下给出了更锐利的保证，同时扩展到了重复发布和自适应发布的场景。成员推断攻击验证了所预测的对正则化、协方差尺度和发布路径数量的依赖关系。下游任务上的效用实验……（摘要截断）

    arXiv:2606.17995v2 Announce Type: replace-cross  Abstract: We study the privacy of releasing functional posterior sample paths from a Gaussian process (GP) when the entire training set including covariates and responses is private. Unlike standard differential-privacy (DP) mechanisms that inject external noise, posterior sampling is intrinsically random and we show that this randomness provides useful privacy guarantees. We derive R\'enyi-DP guarantees separating privacy leakage through the posterior mean from a distinct channel induced by the data-dependent posterior covariance. The analysis identifies effective ridge regularisation and covariance scale as the principal privacy-controlling quantities and yields sharper guarantees in several regimes of practical interest as well as extensions to repeated and adaptive releases. Membership inference attacks confirm the predicted dependence on regularisation, covariance scale and the number of released paths. Utility experiments on downst
    
[^46]: 从持续性到生存分析：拓扑特征的假设检验、效应量与向量化

    From Persistence to Survival: Hypothesis Testing, Effect Sizes and Vectorisation for Topological Features

    [https://arxiv.org/abs/2606.11911](https://arxiv.org/abs/2606.11911)

    该论文提出STRAND方法，将持久性图视为生存数据，通过单一的持久性生存函数表示统一导出非参数双样本检验、可解释效应量以及以1-Wasserstein距离为界的固定维度机器学习特征向量。

    

    持久性图是拓扑数据分析中的常用表示形式，但它们并不自然地存在于向量空间中，而用于比较持久性图的统计工具与用于下游预测的统计工具在很大程度上是分开发展的。我们提出了STRAND（图的生存拓扑表示分析，Survival Topological Representation ANalysis of Diagrams），该方法将持久性图集合视为生存数据：每个持久性为 p = d - b 的拓扑特征都是一个完全观测到的事件发生时间数据，图组之间则通过持久性生存函数 S(t) = ℙ(p > t)，即特征寿命的边际分布进行比较。基于这一单一表示，我们导出了：(i) 针对图集合的非参数双样本检验；(ii) 可解释的效应量；(iii) 用于下游机器学习的固定维度特征向量，其积分偏差以1-Wasserstein距离为界。我们验证了校准性（摘要未完整提供）

    arXiv:2606.11911v2 Announce Type: replace-cross  Abstract: Persistence diagrams are common representations in topological data analysis, but they do not naturally live in a vector space, and the statistical tools developed for comparing them have largely evolved separately from those used for downstream prediction. We introduce STRAND (Survival Topological Representation ANalysis of Diagrams), which treats collections of PDs as survival data: each topological feature with persistence $p = d - b$ is a fully observed time-to-event, and groups of diagrams are compared through the persistence survival function $S(t) = \mathbb{P}(p > t)$, the marginal distribution of feature lifetimes. From this single representation we derive (i) a non-parametric two-sample test on collections of diagrams, (ii) interpretable effect sizes, and (iii) a fixed-dimensional feature vector for downstream machine learning, whose integrated deviation is bounded by the 1-Wasserstein distance. We validate calibration
    
[^47]: 部分表演性预测

    Partially Performative Prediction

    [https://arxiv.org/abs/2606.07890](https://arxiv.org/abs/2606.07890)

    本文提出“部分表演性预测”框架，将模型部署引发的内生分布偏移与外生的自然分布漂移统一建模，推广了经典的表演性预测理论。

    

    表演性预测研究预测模型部署于重要决策领域时产生的反馈循环。在这些场景中，部署一个模型可能会改变模型所旨在预测的人群特征，从而引发学习系统内生的分布偏移。这一视角有别于对分布偏移的经典处理方式，后者通常将偏移建模为数据生成过程中的外生变化。然而在实践中，分布偏移很少是二者取其一的。预测模型可能通过其支持的决策影响未来数据，与此同时，世界本身也会因学习者无法控制的原因而持续漂移。我们研究部分表演性预测，这是一个能够同时刻画内生和外生分布偏移来源的框架。该框架通过允许数据分布在响应所部署的……（原文摘要至此处截断）

    arXiv:2606.07890v2 Announce Type: replace  Abstract: Performative prediction studies feedback loops that arise when predictive models are deployed in consequential domains. In these settings, deploying a model can change the population whose patterns the model aims to predict, inducing a distribution shift that is endogenous to the learning system. This perspective departs from classical treatments of distribution shift, where shifts are typically modeled as exogenous changes in the data-generating process. Yet, in practice, distribution shift is rarely one or the other. Predictive models may influence future data through the decisions they support, while the world itself continues to drift for reasons beyond the learner's control. We study partially performative prediction, a framework that captures both endogenous and exogenous sources of distribution shift. The framework generalizes performative prediction by allowing the data distribution to evolve both in response to the deployed 
    
[^48]: 以人为中心的学习力学：受保护风险约束下的可观测熵控制

    Human-Centered Learning Mechanics: Observable Entropy Control under Protected-Risk Constraints

    [https://arxiv.org/abs/2605.22940](https://arxiv.org/abs/2605.22940)

    本文建立了在任务、风险与干预约束分离设定下的熵调控学习理论，通过噪声校准的对数行列式泛函导出精确谱力公式、可观测/预测零空间速度分解、标量反馈系数完整区间，以及多受保护风险下的极小极大可行性证书与锥投影公式，实现受保护风险约束下的可观测熵控制。

    

    熵降低并非一个安全准则：它可能使预测保持不变，或伴随着受保护群体风险的上升。我们研究在分别指定的任务、风险与干预约束下的熵调控学习。一个经噪声校准的对数行列式泛函给出了精确的谱力公式，以及将速度度量分解为可观测分量与预测零空间分量的方法。对于标量反馈，我们刻画了在保持任务下降比例并满足熵速率要求时系数的完整区间；而将干预限制在可观测方向上可能使该区间为空。对于多个受保护风险，我们在指定子空间与范数预算内推导出精确的极小极大可行性证书、针对不确定约束行的精确鲁棒扩展，以及保护后剩余熵削减的锥投影公式。这些公式采用标准的凸几何方法，但……

    arXiv:2605.22940v2 Announce Type: replace-cross  Abstract: Entropy reduction is not a safety criterion: it can leave predictions unchanged or accompany increasing risk for a protected group. We study entropy-regulated learning under separately specified task, risk, and intervention constraints. A noise-calibrated log-determinant functional yields an exact spectral force formula and a metric decomposition into observable and prediction-null velocities. For scalar feedback, we characterize the complete interval of coefficients preserving a task-descent fraction and meeting an entropy-rate request; restricting intervention to observable directions can make that interval empty. For several protected risks, we derive an exact minimax certificate of feasibility within a specified subspace and norm budget, an exact robust extension for uncertain constraint rows, and a cone-projection formula for the entropy reduction remaining after protection. These formulas use standard convex geometry but 
    
[^49]: 使用相关噪声DP-SGD训练的Kolmogorov-Arnold网络的优化风险界

    Optimization Risk Bounds for Kolmogorov-Arnold Networks Trained by DP-SGD with Correlated Noise

    [https://arxiv.org/abs/2605.12648](https://arxiv.org/abs/2605.12648)

    本文首次为使用时间相关噪声DP-SGD训练的两层Kolmogorov-Arnold网络（KAN）建立了优化风险界，并显式刻画了其对时间相关性、裁剪、小批量采样和网络宽度的依赖关系。

    

    对于采用时间相关噪声的差分隐私随机梯度下降（DP-SGD）的理论理解仍然有限，尤其是在非凸神经网络训练方面。作为第一步，我们研究了两层Kolmogorov-Arnold网络（KANs），这是一种近期提出的、具有可学习样条边函数的架构。我们在该设定下首次建立了具有相关噪声的裁剪小批量DP-SGD的优化风险界，并显式刻画了其对时间相关性、裁剪、小批量采样和网络宽度的依赖。现有论证方法失效的原因有三：时间依赖性破坏了条件中心化步骤；投影阻碍了相关扰动在跨迭代过程中的相互抵消；主动裁剪破坏了经验梯度结构。我们通过平移动态与辅助动态、加权经验损失以及高概率局部化论证来解决这些问题。

    arXiv:2605.12648v2 Announce Type: replace  Abstract: The theoretical understanding of differentially private stochastic gradient descent (DP-SGD) with temporally correlated noise remains limited, particularly for non-convex neural network training. As a first step, we study two-layer Kolmogorov-Arnold Networks (KANs), a recently introduced architecture with learnable spline-based edge functions. We establish the first optimization risk bounds for clipped mini-batch DP-SGD with correlated noise in this setting, with explicit dependence on temporal correlation, clipping, mini-batch sampling, and network width. Existing arguments fail for three reasons: temporal dependence breaks the conditional-centering step; projection obstructs the cross-iteration cancellation of correlated perturbations; and active clipping breaks the empirical-gradient structure. We address these issues through shifted and auxiliary dynamics, a weighted empirical loss, and a high-probability localization argument. O
    
[^50]: SPLICE：基于JEPA嵌入的潜空间扩散用于保形时间序列修复

    SPLICE: Latent Diffusion over JEPA Embeddings for Conformal Time-Series Inpainting

    [https://arxiv.org/abs/2605.00126](https://arxiv.org/abs/2605.00126)

    SPLICE将JEPA潜空间生成式插补与自适应保形推断相结合，为电力负荷时间序列修复同时提供高质量重建与有限样本覆盖率保证的预测区间，且流匹配变体实现5-10倍加速。

    

    用于时间序列插补的生成模型虽然具有出色的重建精度，但无法提供有限样本下的可靠性保证，这在电力系统中是一个关键局限，因为插补值会直接影响调度与规划决策。我们提出了SPLICE（带保形包络的自监督预测潜空间插补），这是一个将潜空间生成式插补与无分布、在线自适应预测区间相结合的模块化框架。JEPA编码器将每日负荷片段映射到64维潜空间；具备四种采样模式的条件潜空间桥接模块生成候选缺失轨迹；小时条件解码器将其映射回信号空间；自适应保形推断（ACI）为输出包裹具有覆盖率保证的预测带。流匹配变体仅需5-10个ODE步骤即可达到与DDIM相当的质量（5-10倍加速）。在十三个负荷数据集（九个专有数据集、三个UCI电力数据集、ETTh1）上，SPLICE……（摘要在此处截断）

    arXiv:2605.00126v2 Announce Type: replace  Abstract: Generative models for time-series imputation achieve strong reconstruction accuracy, yet provide no finite-sample reliability guarantees, a critical limitation in power systems where imputed values inform dispatch and planning. We introduce SPLICE (Self-supervised Predictive Latent Inpainting with Conformal Envelopes), a modular framework coupling latent generative imputation with distribution-free, online-adaptive prediction intervals. A JEPA encoder maps daily load segments into a 64-dimensional latent space; a conditional latent bridge with four sampling modes generates candidate gap trajectories; an hourly-conditioned decoder maps back to signal space; and Adaptive Conformal Inference (ACI) wraps the output with coverage-guaranteed prediction bands. The flow-matching variant achieves comparable quality to DDIM in 5--10 ODE steps (5-10x speedup). On thirteen load datasets (nine proprietary, three UCI Electricity, ETTh1), SPLICE ac
    
[^51]: 条件反事实均值嵌入：双重稳健估计与学习速率

    Conditional Counterfactual Mean Embeddings: Doubly Robust Estimation and Learning Rates

    [https://arxiv.org/abs/2602.04736](https://arxiv.org/abs/2602.04736)

    本文提出条件反事实均值嵌入（CCME）框架，将反事实结果的条件分布嵌入再生核希尔伯特空间，并开发了三种实用估计器，证明它们具有双重稳健性并给出了有限样本收敛速率。

    

    对异质性处理效应的完整理解需要充分捕捉反事实结果的条件分布。为此，我们提出了条件反事实均值嵌入（CCME），这是一个将反事实结果的条件分布嵌入到再生核希尔伯特空间（RKHS）中的框架。在该框架下，我们开发了一个两阶段的CCME元估计器，其每个阶段都可以容纳任何RKHS值回归。基于该元估计器，我们开发了三种实用的CCME估计器：（1）岭回归估计器；（2）深度特征估计器，它通过神经网络对特征映射进行参数化；（3）神经-核估计器，它执行RKHS值回归，其系数由神经网络参数化。我们为所有估计器提供了有限样本收敛速率，证明它们具有双重稳健性。我们的实验表明……

    arXiv:2602.04736v3 Announce Type: replace-cross  Abstract: A complete understanding of heterogeneous treatment effects requires fully capturing the conditional distribution of the counterfactual outcomes. To this end, we propose the Conditional Counterfactual Mean Embeddings (CCME), a framework that embeds conditional distributions of counterfactual outcomes into a reproducing kernel Hilbert space (RKHS). Under this framework, we develop a two-stage meta-estimator for CCME that accommodates any RKHS-valued regression in each stage. Based on this meta-estimator, we develop three practical CCME estimators: (1) Ridge Regression estimator, (2) Deep Feature estimator that parameterizes the feature map by a neural network, and (3) Neural-Kernel estimator that performs RKHS-valued regression, with the coefficients parameterized by a neural network. We provide finite-sample convergence rates for all estimators, establishing that they possess the double robustness property. Our experiments demo
    
[^52]: 对角化Softmax：实现可解析交叉熵动力学的Hadamard初始化

    Diagonalizing the Softmax: Hadamard Initialization for Tractable Cross-Entropy Dynamics

    [https://arxiv.org/abs/2512.04006](https://arxiv.org/abs/2512.04006)

    本文发现Hadamard初始化可对角化softmax算子，从而将谱初始化框架从平方损失扩展到交叉熵训练，并通过显式Lyapunov函数首次给出了两层线性网络中收敛到神经坍缩（NC）的有限时间分析。

    

    交叉熵（CE）损失是深度学习的核心，但现有理论往往依赖于简化假设（如平方损失或凸模型），从而忽略了CE优化的关键方面。在本工作中，我们使用具有正交输入的两层线性网络来研究多分类CE动力学，这是CE隐式偏差尚未得到解决的最简单非凸设置。该模型与研究神经坍缩（NC）时所使用的无约束特征模型相一致。我们的分析基于一个关键观察：Hadamard初始化可以对角化softmax算子。这使我们能够将Saxe等人针对平方损失开发的谱初始化框架扩展到CE情形。我们证明了在谱CE训练下收敛到NC，并通过一个沿训练轨迹单调递减的显式Lyapunov函数，给出了该设置下的首个有限时间分析，即使存在虚假临界点也能保证收敛到NC。

    arXiv:2512.04006v2 Announce Type: replace  Abstract: Cross-entropy (CE) loss is central to deep learning, but existing theory often relies on simplifications (such as squared loss or convex models) that miss key aspects of CE optimization. In this work, we study multi-class CE dynamics using a two-layer linear network with orthogonal inputs, the simplest non-convex setting for which the CE implicit bias remains unresolved. This model coincides with the unconstrained features model used to study neural collapse (NC). Our analysis is based on a key observation: Hadamard initialization diagonalizes the softmax operator. This allows us to extend the spectral initialization framework that Saxe et al. developed for squared loss. We prove convergence to NC under spectral CE training and give the first finite-time analysis in this setting via an explicit Lyapunov function that decreases monotonically along the trajectory and guarantees convergence to NC despite spurious critical points. We fur
    
[^53]: 在可能不存在组间分离情形下的潜在分组面板模型稳健推断方法

    Robust Inference Methods for Latent Group Panel Models Under Possible Group Non-Separation

    [https://arxiv.org/abs/2511.18550](https://arxiv.org/abs/2511.18550)

    该论文提出了基于选择性条件推断的潜在分组面板模型假设检验方法，即使组间系数不存在分离时也能实现有效且水平正确的统计推断。

    

    我们针对系数具有潜在分组结构的线性面板模型中的一般线性假设，发展了稳健推断方法。由于分组和系数是从同一数据中估计得到的，有效的推断必须考虑分组估计带来的不确定性。我们采用基于Wald统计量在给定估计分组条件下分布的选择性条件推断方法。该条件分布是一个截断的χ²分布，我们对两种估计量分别给出了解析刻画。即使在不存在组间分离（即各组的特定系数之间未被分离）的情况下，所提出的检验程序仍然有效。当组间分离成立时，这些检验保持正确的检验水平，且功效损失很小。在误差服从高斯分布且协方差已知的情形下，我们的检验是精确的，允许序列相关和截面相关；在一般误差且协方差经过估计的情形下，检验渐近有效。与多数聚类后推断文献不同……

    arXiv:2511.18550v3 Announce Type: replace  Abstract: We develop robust inference for general linear hypotheses in linear panel models with latent group structure in the coefficients. Because groups and coefficients are estimated from the same data, valid inference must account for group-estimation uncertainty. We use selective conditional inference based on the Wald statistic's distribution given the estimated groups. This conditional distribution is a truncated $\chi^2$ distribution and is characterized analytically for each of two estimators. The procedures remain valid even without group separation, that is, when group-specific coefficients are not separated. When separation holds, they remain correctly sized and lose little power. Our tests are exact under Gaussian errors with known covariance, allowing serial correlation and cross-sectional dependence, and asymptotically valid under general errors with estimated covariance. Unlike much of the post-clustering inference literature f
    
[^54]: 离线数据在线上价值几何？学习价值包络以塑造探索

    How Much Is Offline Data Worth Online? Learning Value Envelopes to Shape Exploration

    [https://arxiv.org/abs/2510.19528](https://arxiv.org/abs/2510.19528)

    该论文提出“价值包络”这一两阶段框架，从离线数据中学习最优值函数的上下界（显式建模为随机变量），并将其融入在线算法以剪枝动作、降低探索奖励，从而加速在线强化学习。

    

    我们研究利用离线数据加速在线强化学习这一基本问题。对最优值函数的界能让乐观算法剪枝动作并降低其探索奖励，但现有分析假设这些界是预先已知且确定成立的。我们研究如何从先前收集的轨迹中学习这样的界，将其称为“价值包络”，并量化它们对在线学习的收益。为此，我们引入一个两阶段框架：第一阶段利用离线数据推导最优值的上下界，第二阶段在不接触原始数据的情况下，将这些学习到的界融入在线算法。与依赖固定塑形函数的方法不同，我们的包络是数据驱动的，并被显式建模为随机变量，通过滤子论证来分离两个阶段。该分析确立……

    arXiv:2510.19528v3 Announce Type: replace-cross  Abstract: We investigate the fundamental problem of leveraging offline data to accelerate online reinforcement learning. Bounds on the optimal value function allow optimistic algorithms to prune actions and reduce their exploration bonuses, but existing analyses assume that these bounds are known in advance and hold with certainty. We study how to learn such bounds from previously collected trajectories, referring to them as value envelopes, and quantify their benefits for online learning. To this end, we introduce a two-stage framework: the first stage uses offline data to derive upper and lower bounds on the optimal values, while the second incorporates these learned bounds into an online algorithm without access to the raw data. In contrast to approaches that rely on fixed shaping functions, our envelopes are data-driven and explicitly modeled as random variables, with a filtration argument separating the two phases. The analysis esta
    
[^55]: 切片最优传输导论：基础、进展、扩展与应用

    An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications

    [https://arxiv.org/abs/2508.12519](https://arxiv.org/abs/2508.12519)

    本文全面综述了切片最优传输（SOT）的数学基础、方法论进展、计算方法与应用，展示了其借助一维最优传输的易处理性，在保留几何结构的同时实现对概率测度距离、重心和核进行快速可扩展计算的优势。

    

    切片最优传输（Sliced Optimal Transport, SOT）是最优传输（OT）中一个快速发展的分支，它利用了一维最优传输问题的易处理性。通过结合最优传输、积分几何和计算统计学的工具，SOT能够对概率测度的距离、重心和核进行快速且可扩展的计算，同时保留丰富的几何结构。本文对SOT进行了全面的综述，涵盖其数学基础、方法论进展、计算方法和应用。我们讨论了最优传输与一维最优传输的关键概念、积分几何工具（如Radon变换）在投影测度中的作用，以及估计切片距离的统计技术。论文还进一步探讨了近期的方法论进展，包括非线性投影、改进的蒙特卡洛近似、一维最优传输的统计估计技术等。

    arXiv:2508.12519v3 Announce Type: replace-cross  Abstract: Sliced Optimal Transport (SOT) is a rapidly developing branch of optimal transport (OT) that exploits the tractability of one-dimensional OT problems. By combining tools from OT, integral geometry, and computational statistics, SOT enables fast and scalable computation of distances, barycenters, and kernels for probability measures, while retaining rich geometric structure. This paper provides a comprehensive review of SOT, covering its mathematical foundations, methodological advances, computational methods, and applications. We discuss key concepts of OT and one-dimensional OT, the role of tools from integral geometry such as Radon transform in projecting measures, and statistical techniques for estimating sliced distances. The paper further explores recent methodological advances, including non-linear projections, improved Monte Carlo approximations, statistical estimation techniques for one-dimensional optimal transport, we
    
[^56]: 重新审视神经老虎机聚类：通过选择性重初始化缓解可塑性丧失

    Revisiting Clustering of Neural Bandits: Selective Reinitialization for Mitigating Loss of Plasticity

    [https://arxiv.org/abs/2506.12389](https://arxiv.org/abs/2506.12389)

    提出SeRe框架，利用贡献效用指标选择性重置利用率低的神经单元，缓解神经老虎机聚类中的可塑性丧失问题，使其能够适应非平稳环境。

    

    老虎机聚类方法通过基于相似性将老虎机分组为聚类，并纳入聚类级别的上下文信息来增强序贯决策，在个性化流媒体推荐等应用中展现出有效性和适应性。然而，当将CB算法扩展到其神经版本（通常称为神经老虎机聚类，即CNB）时，它们会遭受可塑性丧失的问题，即神经网络参数随时间推移变得僵化且适应性下降，限制了其适应非平稳环境的能力（例如推荐系统中动态变化的用户偏好）。为应对这一挑战，我们提出了选择性重初始化，这是一种新颖的老虎机学习框架，能够在不断变化的环境中动态保持CNB算法的适应性。SeRe利用贡献效用指标来识别并选择性地重置未被充分利用的单元，缓解……

    arXiv:2506.12389v4 Announce Type: replace-cross  Abstract: Clustering of Bandits (CB) methods enhance sequential decision-making by grouping bandits into clusters based on similarity and incorporating cluster-level contextual information, demonstrating effectiveness and adaptability in applications like personalized streaming recommendations. However, when extending CB algorithms to their neural version (commonly referred to as Clustering of Neural Bandits, or CNB), they suffer from loss of plasticity, where neural network parameters become rigid and less adaptable over time, limiting their ability to adapt to non-stationary environments (e.g., dynamic user preferences in recommendation). To address this challenge, we propose Selective Reinitialization (SeRe), a novel bandit learning framework that dynamically preserves the adaptability of CNB algorithms in evolving environments. SeRe leverages a contribution utility metric to identify and selectively reset underutilized units, mitigat
    
[^57]: 无穷维空间之间最优传输映射估计的极小极大速率

    Minimax Rates of Estimation for Optimal Transport Map between Infinite-Dimensional Spaces

    [https://arxiv.org/abs/2505.13570](https://arxiv.org/abs/2505.13570)

    该论文针对无穷维空间之间的最优传输映射估计问题，提出γ-光滑性新概念以刻画映射在无穷维度上的光滑程度，首次获得多项式极小极大估计速率，并提出一种基于凸规划的核方法几乎达到该速率。

    

    我们研究了无穷维空间上概率测度之间的最优传输映射的估计问题，并确定了其极小极大速率。我们表明，简单地将有限维分析直接扩展到无穷维设置只能得到多对数级的极小极大速率。为了实现多项式速率，我们引入了 $\gamma$-光滑性的概念，使我们能够刻画传输映射在无穷多个维度上的光滑程度。基于这一概念，我们推导出了传输映射达到多项式极小极大速率的光滑性条件。随后，我们提出了一种通过凸规划拟合的核方法，该方法在一类光滑性条件下几乎达到了这些速率。我们还在红细胞储存过程中的径向轮廓数据上演示了我们的方法。

    arXiv:2505.13570v4 Announce Type: replace-cross  Abstract: We study the estimation of an optimal transport map between probability measures on an infinite-dimensional space and determine its minimax rate. We show that naively extending finite dimensional analysis to the infinite-dimensional setting only yields poly-logarithmic minimax rates. To achieve a polynomial rate, we introduce a notion of $\gamma$-smoothness that allows us to characterize the transport map's smoothness levels across the infinitely many dimensions. With this notion, we derive a smoothness condition for the transport map that achieves the polynomial minimax rates. We then propose a kernel method that nearly achieves these rates for one family of smoothness conditions, fitted via a convex program. We also demonstrate our method on the radial profiles of red blood cells during storage.
    
[^58]: 联合随机定位及其应用

    Joint stochastic localization and applications

    [https://arxiv.org/abs/2505.13410](https://arxiv.org/abs/2505.13410)

    本文将随机定位扩展为耦合概率测度的联合框架，通过共享布朗运动驱动的并发α-方案构造出典范性的Eldan α-距离度量族，并应用于分布数据分析。

    

    随机定位是一种逐路径分析技术，已成为高维概率与抽样领域的强大工具。在本工作中，我们将随机定位扩展到一个用于耦合概率测度的联合框架，并探索其在分布数据分析中的应用。我们首先在Eldan的α-方案框架下统一了现有的随机定位过程，并刻画了它们的定位速率。在此基础上，我们引入了一种联合方案，通过由共享布朗运动驱动的并发α-方案来耦合概率测度。这一构造是典范性的，并在概率测度空间上诱导出一族度量，我们称之为Eldan的α-距离。我们还讨论了将最优高斯耦合外推至对数凹测度的替代变体。我们研究了Eldan的α-距离的理论性质，包括其在高斯测度上的限制（摘要在此处被截断）。

    arXiv:2505.13410v3 Announce Type: replace-cross  Abstract: Stochastic localization is a pathwise analysis technique that has emerged as a powerful tool in high-dimensional probability and sampling. In this work, we extend stochastic localization to a joint framework for coupling probability measures and explore its applications in distributional data analysis. We first unify existing stochastic localization processes under Eldan's $\alpha$-scheme and characterize their localization rates. Building on this, we introduce a joint scheme to couple probability measures via concurrent $\alpha$-schemes driven by a shared Brownian motion. This construction is canonical and induces a family of metrics on the space of probability measures, which we call Eldan's $\alpha$-distance. Alternative variants that extrapolate optimal Gaussian couplings to log-concave measures are also discussed. We study the theoretical properties of Eldan's $\alpha$-distance, including its restriction to Gaussian measur
    
[^59]: 基于模拟的贝叶斯推断的统计精度

    The Statistical Accuracy of Simulation-based Bayesian Inference

    [https://arxiv.org/abs/2411.12068](https://arxiv.org/abs/2411.12068)

    本文针对神经后验估计、似然估计和比率估计等多种基于模拟的贝叶斯推断（SBI）方法，提出了一个统一的后验集中性理论结果，强调观测数据与模拟训练数据的兼容性是保证推断准确性的关键，并证明温度调节方法可以缓解模型误设带来的推断偏差。

    

    基于模拟的贝叶斯推断（SBI）方法，如神经后验估计、似然估计和比率估计，能够在复杂建模场景中提供准确的后验近似，这些场景包括基于似然的方法计算成本高昂、或必须进行摊销式推断的情况。我们利用这些方法的共同结构，提供了一个新颖的后验集中性理论结果，该结果在假设模型能够生成与观测数据足够接近的训练数据的前提下，同时适用于上述每一种SBI方法。观测数据与合成数据之间的这种兼容性在我们的理论和SBI方法的实证准确性中都起着关键作用，因为在模型误设的情况下，SBI方法可能会给出较差的推断结果。虽然已有若干方法被提出用于解决这一问题，我们证明了温度调节（tempering）方法能够提供……

    arXiv:2411.12068v2 Announce Type: replace-cross  Abstract: Bayesian simulation-based inference (SBI) methods, such as neural posterior, likelihood, and ratio estimation, can provide accurate posterior approximations in complex modeling scenarios where likelihood-based methods are computationally costly or when conducting amortized inference is a necessity. We leverage the shared structure of these methods to provide a novel posterior concentration result that is simultaneously applicable to each of the aforementioned SBI methods under the assumption that the assumed model can generate training data that is sufficiently close to the observed data. This compatibility between observed and synthetic data plays a pivotal role both in our theory and in the empirical accuracy of SBI methods, which can deliver poor inferences in the presence of model misspecification. While several approaches have been suggested to rectify this issue, we show that a tempering approach delivers inferences that 
    
[^60]: 在笔记本电脑上求解含五百万变量的FDR控制稀疏回归问题

    Solving FDR-Controlled Sparse Regression Problems with Five Million Variables on a Laptop

    [https://arxiv.org/abs/2409.19088](https://arxiv.org/abs/2409.19088)

    本文提出Big T-Rex，通过内存映射技术和新的哑变量生成策略大幅降低内存消耗，使普通笔记本电脑即可求解含五百万变量的FDR控制稀疏回归问题。

    

    目前，迫切需要可扩展的多元和高维错误发现率（FDR）控制变量选择方法，以确保科学发现结果的可重复性。然而，在现有方法中，只有最近提出的终止随机实验选择器能够扩展到数百万变量规模的问题，例如基因组学研究中遇到的问题。T-Rex选择器是一种新的学习框架，它基于提前终止的随机实验和计算机生成的哑变量。在这项工作中，我们提出了Big T-Rex，这是T-Rex的一个新实现，它大幅降低了随机存取存储器（RAM）的消耗，从而能够在笔记本电脑上求解具有数百万变量的FDR控制稀疏回归问题。我们引入了先进的内存映射技术来处理驻留在固态硬盘上的矩阵，并提出了两种新的基于随机置换的哑变量生成策略……

    arXiv:2409.19088v2 Announce Type: replace-cross  Abstract: Currently, there is an urgent demand for scalable multivariate and high-dimensional false discovery rate (FDR)-controlling variable selection methods to ensure the repro-ducibility of discoveries. However, among existing methods, only the recently proposed Terminating-Random Experiments (T-Rex) selector scales to problems with millions of variables, as encountered in, e.g., genomics research. The T-Rex selector is a new learning framework based on early terminated random experiments with computer-generated dummy variables. In this work, we propose the Big T-Rex, a new implementation of T-Rex that drastically reduces its Random Access Memory (RAM) consumption to enable solving FDR-controlled sparse regression problems with millions of variables on a laptop. We incorporate advanced memory-mapping techniques to work with matrices that reside on solid-state drive and two new dummy generation strategies based on permutations of a re
    

