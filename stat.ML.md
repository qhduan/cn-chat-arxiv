# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Poisson Limits of Bernoulli Bandits](https://arxiv.org/abs/2612.47167) | 该论文证明了在小成功概率的“硬运气”区间下，离散时间伯努利老虎机中随机策略的过程级动力学可由连续时间泊松老虎机近似，其中奖励由泊松过程驱动，动作选择与上下文带来的随机性被平均化，仅剩成功到达的随机性。 |
| [^2] | [Which Noise Levels Matter in Diffusion on Discrete Data? Learning and Sampling via Log-Sobolev Inequalities](https://arxiv.org/abs/2612.47148) | 该论文利用对数Sobolev不等式理论定量刻画了离散扩散模型中不同噪声水平上分数误差对生成质量的影响，并证明在均匀替换噪声下学习任意单个足够低的噪声水平即可保证采样质量。 |
| [^3] | [Neural networks in contact geometry](https://arxiv.org/abs/2612.47119) | 本文提出接触神经网络，并证明其只需两种各含单隐藏神经元的接触层，即可在 $\R^{2n+1}$ 的（保持余定向的）接触同胚空间中满足万能逼近定理，且同时给出了传统证明与 Lean 形式化证明。 |
| [^4] | [On JEPA Isotropy](https://arxiv.org/abs/2612.47036) | 该论文将线性JEPA表述为降秩回归问题，提出“预测各向同性”这一新条件，证明JEPA在平坦预测谱下即可达到最优而无需各向同性嵌入，并通过正则化器改进了现有JEPA设计、降低测试风险与泛化差距。 |
| [^5] | [Orbit: State Tracking with Orthogonal and Triangular State-Space Models](https://arxiv.org/abs/2612.47027) | 本文证明了 $d$ 层线性递归模型能判定有限群的充要条件是存在长度为 $d$ 的子群链且各级陪集作用为正交矩阵群的商群，并据此提出仅需一两层旋转块的 Orbit 状态空间模型，无需衰减即可解决 $A_5$、$S_5$ 等非可解群的状态跟踪任务。 |
| [^6] | [TabVeto: Overruling Missing Values That Switch Sides in TabPFN](https://arxiv.org/abs/2612.46917) | 提出 TabVeto 方法，用一个仅见已填充列的 TabPFN 作为裁判，通过无标签回归斜率检测缺失值与标签关系是否反转，并据此否决过时的空白信号，避免 TabPFN 因依赖旧记录习惯而使 AUROC 跌破随机水平。 |
| [^7] | [Minimax-Optimal Estimation and Online Inference for Varying-Coefficient Quantile Regression](https://arxiv.org/abs/2612.46890) | 本文提出一种针对流式数据的变系数分位数回归单遍投影随机次梯度下降在线算法，在仅使用当前数据、不存储历史的条件下达到了极小极大最优的估计精度，并建立了在线统计推断的渐近正态性理论。 |
| [^8] | [A kernel-based approach to clustering nonlinear functional time series](https://arxiv.org/abs/2612.46839) | 本文提出一种基于最大均值差异与特征核的相异性度量，并结合K-medoids聚类算法对非线性函数型时间序列进行聚类，无需参数模型假设即可捕捉复杂的分布与依赖结构差异。 |
| [^9] | [Minimax-Optimal Average-Reward RL via $\lambda$-Targeted Q-Learning](https://arxiv.org/abs/2612.46828) | 该文提出 $\lambda$-目标 Q 学习方法，在折扣因子固定为 $1-\lambda$ 的前提下迭代调整辅助折扣 MDP 的奖励，从而克服平均奖励贝尔曼算子在跨度半范数下不压缩的难题，并在单链假设下实现了平均奖励强化学习的极小极大最优样本复杂度。 |
| [^10] | [Debiased Causal Effect Estimation under Network Interference](https://arxiv.org/abs/2612.46823) | 该论文提出了一种用于二部图实验中网络干扰下平均处理效应估计的去偏估计量，通过为每个结果单元保留独立随机化块并利用暴露变化校正初始斜率估计，即使在单一连通网络中也能实现精确的设计无偏性。 |
| [^11] | [Tabular Foundation Models for Regression: A Statistical Analysis of Comparative Prediction Risk](https://arxiv.org/abs/2612.46775) | 本文从统计理论角度建立了比较预训练表格基础模型（如先验数据拟合网络）与传统回归估计器预测风险的统一框架，通过分解近似误差、估计误差、实现误差和先验失配误差，刻画了预训练预测器在高斯线性、高斯过程及平滑非参数回归中何时优于传统估计器。 |
| [^12] | [Randomized Subspace Gradient Descent without Smoothness Information: Adapting to Matrix Smoothness](https://arxiv.org/abs/2612.46709) | 该论文证明线搜索和Polyak型自适应步长能让随机子空间梯度下降在无需预先知道光滑性信息的情况下自适应地利用矩阵光滑性结构，并在凸性和强凸性条件下恢复出矩阵依赖的复杂度界。 |
| [^13] | [Circumstance or Effort? Fairness Auditing Under Declared Worldviews](https://arxiv.org/abs/2612.46656) | 该论文提出了一种新的公平性审计协议，将“环境因素与个人努力”之间的边界作为事先声明并随结论一同公布的显式参数，使公平性审计背后的世界观假设变得透明且可被读者质疑。 |
| [^14] | [Clustering and trainability thresholds for deep stochastic transformers](https://arxiv.org/abs/2612.46652) | 深度随机Transformer中词元表示的长期行为由单个显式量的符号决定——该量为负时词元坍缩为单一簇、为正时不同词元不收敛，且该阈值与Lyapunov指数及训练中的梯度爆炸/消失现象密切相关。 |
| [^15] | [Bootstrap-driven graph learning for multivariate self-similarity analysis](https://arxiv.org/abs/2612.46528) | 本文提出一种由估计量行为驱动的图学习方法，利用多变量时间尺度块自举结合特征小波估计得到的成对相等性检验p值构建加权图，从而刻画多变量自相似性参数之间的关联结构。 |
| [^16] | [Tensorial block models are typically overparameterized for bipartite networks](https://arxiv.org/abs/2612.46471) | 通过非参数贝叶斯形式与描述长度比较，证明张量随机块模型是二分随机块模型的特例，在593个实证网络中通常过度参数化，仅在少数情况下能提供更好的压缩效果。 |
| [^17] | [Learning from multiple networks at the community recovery boundary](https://arxiv.org/abs/2612.46457) | 该论文在具有异质连边倾向性和特征负载的上下文随机块模型中，精确刻画了两个社群特征分布差异的一个阈值——在该阈值处联合使用图结构与节点特征的社群分类退化为随机猜测，并揭示了顶点连边倾向性与其特征区分社群能力之间的协方差关系。 |
| [^18] | [Scaling General Architectures and Optimizers with Automatic Parameterization](https://arxiv.org/abs/2612.46437) | 本文提出自动参数化框架，用统一的“最大平衡性”原理推导出神经网络在宽度、深度、批量大小等维度上的超参数缩放规则，将μP等方法推广至任意架构和优化器。 |
| [^19] | [Evaluation of post hoc explanations: fusing fidelity, explainability and robustness](https://arxiv.org/abs/2612.46405) | 该论文提出了一种融合忠实性、可解释性与鲁棒性三项标准的事后解释多准则评估框架，借助排名曲线下面积指标和马科维茨式的均值-方差有效前沿来系统比较各解释方法在不同权重下的优劣，并应用于欧盟AI法案高风险场景下的信用评分任务。 |
| [^20] | [What Does It Cost to Trust a Prediction? An Efficient Frontier for Best-Arm Identification with Advice](https://arxiv.org/abs/2612.46213) | 本文精确刻画了带预测建议的固定预算高斯最佳臂识别问题的最优保证：当获胜者属于预测的两个最受青睐者之一时，最优错误指数恰为两者间成对检验的75%，且保护 $m$ 个候选的名单代价等同于无建议的 $(m+1)$ 方竞赛，同时给出了无建议情形下任意候选数的精确最优保证。 |
| [^21] | [TydFlow 1.0: Sign-Equivariant Multi-Resolution Causal State Models with Non-Parametric Series Memory for Universal Time-Series Forecasting](https://arxiv.org/abs/2612.46161) | TydFlow 1.0 将符号等变、分位数有序、多分辨率读取和可复制的非参数序列记忆直接内置到一个因果 Transformer 中，并在 356 亿公开观测数据上预训练出四个规模（18.9M–315.7M 参数）的通用时间序列预测模型。 |
| [^22] | [Optimal Calibration and Power Limits for Large Language Model Watermark Detection](https://arxiv.org/abs/2612.46062) | 该论文提出了首个免分布的水印检测校准方法，确保对每个固定密钥都严格控制假阳性率，并通过极小极大分析刻画了由此产生的最坏情况功效损失极限。 |
| [^23] | [Separation-Dependent Minimax Rates for Finite Location-Scale Gaussian Mixtures](https://arxiv.org/abs/2612.46005) | 该论文刻画了高斯混合模型中分量分离度对参数估计极小极大速率的影响，利用高斯热方程推导出逆不等式，并揭示了共享协方差与簇大小对分离指数的不同作用。 |
| [^24] | [Auditing world models with limited controller access](https://arxiv.org/abs/2612.45978) | 本文证明在评估者对控制器访问受限、每个连续分布初始条件仅有一条轨迹的设定下，仅凭普通日志不存在一致有效的统计检验能够可靠判定世界模型推荐造成的性能损失，即仅靠历史轨迹无法审计世界模型的此类失败。 |
| [^25] | [A Variational Principle for Data-Driven Modeling of Gradient Flows: Learning Free Energies from Unpaired Particle Snapshots](https://arxiv.org/abs/2612.45928) | 本文提出了 Onsager 变分原理的一种对偶变分学习框架，借助 Fenchel–Young 不等式构建损失函数，无需重构演化速率即可直接从非配对粒子快照中学习梯度流的未知自由能。 |
| [^26] | [Is Preventing Model Distillation Possible? A Theoretical Perspective](https://arxiv.org/abs/2612.45912) | 本文从学习理论角度系统刻画了反蒸馏防御的可行性边界，证明其关键取决于底层不可知PAC学习问题的计算难度、量词顺序及服务器状态性，并揭示了无记忆服务器上通用蒸馏攻击与无分布不可知学习之间的等价性。 |
| [^27] | [Multimodal Machine Learning Fusion: Error Analysis for Neural Networks with General Activation Functions and Local Spline Basis](https://arxiv.org/abs/2612.45877) | 该论文提出了一种通过局部B样条拟插值编码各输入、并以张量积方式进行特征融合的ReLU多输入多算子神经网络，定量刻画了输入函数在维度与光滑性上的差异对逼近误差和泛化误差的影响。 |
| [^28] | [Optimal Gaussian Approximations Can Jump in R\'enyi Variational Inference](https://arxiv.org/abs/2612.45843) | 本文证明在Rényi α-变分推断中，当目标分布是均值充分分离的高斯混合分布时，最优高斯近似的参数无法关于散度阶数α连续选取而会发生跳变，并据此给出了对任意连续预测器都成立的严格正的最坏情况摊销差距下界。 |
| [^29] | [A decision-theoretic treatment of changepoint analysis](https://arxiv.org/abs/2612.45836) | 本文提出了一个统一的决策论框架，将变点分析中不同的推断目标（识别变化区域、时间线分段、量化变化合理性）整合起来，并要求所得报告的风险在整个分布族上一致地不超过预设阈值，从而提供统一的统计保证。 |
| [^30] | [Adaptive operator inference via transport of learned dynamics across evolving subspaces](https://arxiv.org/abs/2612.45835) | 本文提出一种自适应算子推断框架，通过在演化子空间之间传输学习到的算子及其回归记忆，使降阶模型能够在线适应超出训练数据范围的新动力学状态，并推导出两种可避免发散的传输规则。 |
| [^31] | [LIMUNE: Likelihood-Integrated Multi-Scale Neighbour Embedding for Local and Global Structure](https://arxiv.org/abs/2612.45805) | LIMUNE 提出了一个由单一标量 λ 控制的统一似然目标，将自适应多尺度邻域 KL 散度与基于对称随机配对图的秩-copula 全局距离损失耦合在一起，在 O(N) 时间内同时消除困惑度调参和地标图的度数不平衡与枢纽漂移，实现对高维数据局部与全局结构的显式平衡。 |
| [^32] | [Position-Based Tie-Breaking Distorts Rank-Based Component Selection Even After Recalibration](https://arxiv.org/abs/2612.45779) | 本文通过精确分解证明：双重排序中基于位置打破并列会在秩相关PCA中引入虚假的位置成分，即使重新校准能控制误报率，仍会导致平行分析几乎完全无法识别真实因子数量，而使用中秩（平均秩）可有效避免这一失真。 |
| [^33] | [When Do Unadjusted Langevin Algorithms Mix Abruptly?](https://arxiv.org/abs/2612.45645) | 该论文首次证明了在强对数凹目标下，未经调整的朗之万算法（ULA/SGLD）在高维中的收敛呈现cutoff（骤变）现象——其到不变测度的全变差距离在由弛豫时间控制的窗口内从接近1骤降至接近0，并针对高斯目标给出了cutoff发生的充要谱判据。 |
| [^34] | [SWIRL: Isometry-Invariant Kernel Tests for Stochastic Trajectories](https://arxiv.org/abs/2612.45634) | 本文提出SWIRL，一种无需对齐、对旋转与反射不变的核方法，通过比较步长、有向环流和占据率的分布规律，为随机轨迹提供具有精确显著性水平和一致性的统计检验，并能识别驱动差异的关键时间尺度。 |
| [^35] | [Fixed-Budget Target-Time Best-Arm Identification in Temporally Evolving Bandits](https://arxiv.org/abs/2612.45596) | 该论文提出了固定预算目标时刻最优臂识别这一新问题设置，研究在奖励随时间演化、非平稳性时间尺度未知的情况下，学习者如何在有限预算约束下识别目标决策时刻的最优臂。 |
| [^36] | [Machine Learning-Based Day-Ahead Renewable Curtailment Forecasting](https://arxiv.org/abs/2612.45550) | 本研究将日前可再生能源弃电预测构建为滚动窗口分类问题，仅利用市场闭市前可公开获取的电力系统、市场、日历与天气信息，通过机器学习方法在CAISO系统中实现了对弃电事件的直接预测。 |
| [^37] | [Parsimonious Bounded-Spectrum Diffusion for Graph Generation](https://arxiv.org/abs/2612.45481) | 提出高效谱图扩散模型 ESGD，通过将离线正交特征向量框架与有界特征值上的 O(n) 扩散解耦，克服了现有图扩散模型在计算开销与谱稳定性之间的三难困境。 |
| [^38] | [The Geometry of Latent Recovery in Categorical Admixture Models](https://arxiv.org/abs/2612.41741) | 该论文通过对狄利克雷均值变换的微分分析，证明了类别混合模型中每篇文档 $2K$ 个观测值是主题向量与狄利克雷参数联合可辨识的充要条件，并推导了文档分布差异与潜在参数恢复误差之间的逆不等式。 |
| [^39] | [How Much Must a Diffusion Network Amplify Its Input? Bounds and Measurements for Noise and Clean-Data Prediction](https://arxiv.org/abs/2612.41725) | 该论文从理论上证明：在数据几乎不变的像素处，预测噪声的扩散网络必须将输入变化放大约为噪声水平的倒数，而预测干净数据的网络平均无需放大，且该界限对任意有限协方差的数据分布均成立，为预测目标选择问题提供了不依赖特定数据或网络模型的普适解释。 |
| [^40] | [Learning Output Partitions for Interpretable and Efficient Multivariate Conformal Prediction](https://arxiv.org/abs/2612.24683) | 提出了因子化多变量共形预测（FMCP）这一模块化框架，通过学习输出坐标分区并将预测集构造为低维区域的笛卡尔积，在保证有限样本联合覆盖率的同时兼顾了预测区域的可解释性与体积效率。 |
| [^41] | [Black-Box Test-Time Personalization: Optimality and Collaboration](https://arxiv.org/abs/2611.40278) | 该论文将无奖励模型情况下的黑盒语言模型测试时个性化建模为非参数上下文老虎机问题，提出自适应最近邻上置信界策略$\mathtt{(BTN)}^2$，在理论上达到匹配的遗憾上下界并揭示候选集大小的相变现象，进一步通过协作老虎机框架在相似用户间共享信息以加速个性化学习。 |
| [^42] | [PhiJEPA: Denoising Latent Predictions for Visual Representation Learning](https://arxiv.org/abs/2611.27516) | PhiJEPA提出了一种两阶段去噪潜在预测架构，由Transformer从损坏上下文预测掩码教师视图的隐藏token、再由逐token的MLP将其映射到干净token，在ImageNet-1K上预训练后在PASCAL VOC线性分割中达到69.3 mIoU，超越I-JEPA和DSeq-JEPA且训练计算量减少25%。 |
| [^43] | [Trust-Region Optimization for Smooth Potential-Interaction Energies in Wasserstein Space](https://arxiv.org/abs/2610.08883) | 该论文提出了Wasserstein空间上光滑势-相互作用能量的信赖域优化方法，通过推前曲线上的二次模型、$L^2(\rho)$ 步长半径以及带显式自伴二阶变分算子的Steihaug-Toint子求解器，在温和条件下证明了目标函数单调不增且Wasserstein梯度范数收敛于零。 |
| [^44] | [Sharp Non-Asymptotic Analysis of the Penalized Challenger in $\beta$-EB-TCI for Bernoulli Bandits](https://arxiv.org/abs/2610.01951) | 本文首次对β-EB-TCI算法的惩罚挑战者给出精确非渐近分析，证明经验领导者成为真实最优臂后停止时间达到T_β*(μ)log(1/δ)（直至低阶项），从而为所有唯一最优臂的伯努利实例建立了非渐近高概率界。 |
| [^45] | [Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models](https://arxiv.org/abs/2609.24422) | 提出metabeta——一个预训练神经网络，在测试时接受任意先验族和超参数输入，利用集合变换器与条件归一化流对GLMM进行先验摊销的上下文贝叶斯推断，无需MCMC即可零样本泛化并获得校准的后验估计。 |
| [^46] | [When the Martingale Never Stops Firing: Anytime-Valid Gating on Real Forecast Streams](https://arxiv.org/abs/2608.30502) | 该论文通过预设的案例研究，实测了当监测器在真实、非可交换的预测流上运行并与被纠正的学习器构成反馈回路时，保形检验鞅基于Ville不等式的任意时点有效误报保证是否依然成立。 |
| [^47] | [Kernel of Partition Paths: A Unified Representation for Tree Ensembles](https://arxiv.org/abs/2606.18853) | 本文提出划分路径核（KPP），通过沿根到叶路径加权缩放节点指示器，使嵌入输入间的欧氏距离平方对应于叶节点间树路径的归一化加权长度，从而在单一节点索引表示下统一了树集成的预测、精确加性归因、确定性Lipschitz鲁棒半径和一致Rademacher风险界四大支柱。 |
| [^48] | [Similarity Weights in Adaptive Conformal Inference: What Remains after Tuning the Step and Matching the Rank](https://arxiv.org/abs/2606.15950) | 本研究通过在独立数据上分别调优步长、匹配秩并设置1%实质性增益阈值的严格对照实验，发现相似性加权共形方法相对于自适应共形推断（ACI）的增益在排除步长、秩和近因性等因素后基本消失，在公开数据上未能证明其优于ACI。 |
| [^49] | [Fit CATE Once: Model-Assisted Randomization Tests Without Sample Splitting](https://arxiv.org/abs/2605.09116) | 该论文提出了一种无需样本分割的模型辅助随机化检验方法，通过从残差化结果的协方差结构中估计无符号CATE，成功结合了随机化检验的有效推断能力与灵活处理效应模型捕捉效应异质性的能力。 |
| [^50] | [Discrete Causal Representation Learning](https://arxiv.org/abs/2603.25017) | 本文提出离散因果表征学习（DCRL）框架，将稀疏测量图与离散潜在变量的有向无环图相结合，在允许潜在变量相互作用及多种数据类型的情况下，实现了测量图和联合潜在分布在潜在坐标置换意义下的可识别性，并能从联合潜在轮廓中解耦出单个潜在变量。 |
| [^51] | [Sampling via Stochastic Interpolants by Langevin-based Velocity and Initialization Estimation in Flow ODEs](https://arxiv.org/abs/2601.08527) | 本文提出一种基于线性随机插值概率流ODE的采样新方法，利用朗之万采样器进行中间时刻初始化和速度场稳健估计，实现了从非归一化玻尔兹曼密度的高效采样，并提供了理论收敛保证。 |
| [^52] | [BalLOT: Balanced $k$-means clustering with optimal transport](https://arxiv.org/abs/2512.05926) | 提出 BalLOT 算法，将最优传输融入交替最小化框架以求解平衡 $k$-means 聚类，并从理论上证明了其整值耦合性质与植入聚类恢复保证，数值实验验证了其快速有效性。 |
| [^53] | [Multidimensional scaling of two-mode three-way asymmetric dissimilarities: finding archetypal profiles and clustering](https://arxiv.org/abs/2511.15813) | 本文将h-plot方法扩展至三向（含对称与不对称）邻近数据，提出一种基于特征向量解析解的多维尺度分析新方法，能够从三向不对称相异性数据中提取原型轮廓并实现聚类。 |
| [^54] | [Revisiting Entropy Regularization: Adaptive Coefficient Unlocks Its Potential for LLM Reinforcement Learning](https://arxiv.org/abs/2510.10959) | 本文提出自适应熵正则化框架，通过动态调整熵系数维持策略熵在适度范围内，有效解决了RLVR训练中的熵坍缩问题，释放了熵正则化在大语言模型强化学习中的真正潜力。 |
| [^55] | [Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access](https://arxiv.org/abs/2509.26000) | 该论文提出知情非对称actor-critic框架，使critic可以以任意状态相关特权信号为条件且策略梯度估计保持无偏，并进一步提出训练前和训练后两种信息量准则来挑选最具价值的特权信号。 |
| [^56] | [Derandomizing Simultaneous Confidence Regions for Band-Limited Functions by Improved Norm Bounds and Majority-Voting Schemes](https://arxiv.org/abs/2506.17764) | 本文通过收紧核范数界并采用多数投票聚合随机子样本的置信集，改进了带限函数同步置信区域的构建方法，在保持同步覆盖保证的同时提升了稳定性并缩小了置信区域规模。 |
| [^57] | [Transformers Meet In-Context Learning: A Universal Approximation Theory](https://arxiv.org/abs/2506.05200) | 本文提出一个通用逼近理论，证明单个Transformer仅凭少量带噪声的上下文示例，就能在一般函数类中的任意任务上实现趋近于零的预测风险，且该保证不再受被模仿优化算法有效性的限制，超越了线性回归等凸任务的范围。 |
| [^58] | [Unifying Causal Representation Learning with the Invariance Principle](https://arxiv.org/abs/2409.02772) | 该论文发现许多因果表征学习方法实际上是依靠与数据固有对称性对齐的不变性原则（而非Pearl因果层级的严格对应）来实现因果变量识别，并据此将众多现有方法统一到单一框架中。 |
| [^59] | [The Expressive Power of Low-Rank Adaptation.](http://arxiv.org/abs/2310.17513) | 本文分析了低秩适应（LoRA）的表达能力，证明了对于全连接神经网络，当LoRA-rank≥（f的宽度）×（目标模型的深度/ f的深度）时，LoRA可以使任何模型f准确表示任何较小的目标模型f。对于Transformer网络，通过rank-（嵌入大小/ 2）的LoRA适配器可以使任何模型适应于相同大小的目标模型。 |
| [^60] | [A Theoretical Analysis of Optimistic Proximal Policy Optimization in Linear Markov Decision Processes.](http://arxiv.org/abs/2305.08841) | 本文提出了一种乐观的近端策略优化算法，用于解决带有全信息反馈的周期性对抗性线性MDP，在随机线性MDP和带有全信息的敌对线性MDP中，达到了最先进的后悔边界，并具有新颖的多批次更新机制。 |

# 详细

[^1]: 伯努利老虎机的泊松极限

    Poisson Limits of Bernoulli Bandits

    [https://arxiv.org/abs/2612.47167](https://arxiv.org/abs/2612.47167)

    该论文证明了在小成功概率的“硬运气”区间下，离散时间伯努利老虎机中随机策略的过程级动力学可由连续时间泊松老虎机近似，其中奖励由泊松过程驱动，动作选择与上下文带来的随机性被平均化，仅剩成功到达的随机性。

    

    我们研究了处于“硬运气”参数区间的伯努利老虎机问题，即所有动作和上下文的成功概率都很小，且时间范围与成功概率水平成反比。在这一区间中，我们证明了一类广泛的随机化策略在离散时间伯努利老虎机中的过程级动力学，可以用连续时间泊松老虎机中相应策略的动力学来近似。在极限模型中，累积奖励由与可能的动作和上下文组合相关联的泊松过程驱动，每个过程具有每单位采样努力下未知的成功速率。该近似捕捉了本质动力学——在成功概率趋小的极限下，来自动作选择和外生上下文的随机性会被平均化，仅剩下来自成功到达的随机性。在两次成功到达之间，动力学按照一个常微分方程可预测地演化，从而……

    arXiv:2612.47167v1 Announce Type: cross  Abstract: We study Bernoulli bandits in the ``hard luck'' parameter regime, where the success probabilities are small across actions and contexts, and the time horizon scales inversely with the success probability level. In this regime, we show that the process-level dynamics of a broad class of randomized policies in a discrete-time Bernoulli bandit can be approximated by those of corresponding policies in a continuous-time Poisson bandit. In the limiting model, cumulative reward is driven by Poisson processes associated with possible action and context pairs, each with an unknown success rate per unit of sampling effort. The approximation captures the essential dynamics---in the limit of small success probabilities, randomness from action selection and exogenous contexts averages out, leaving only randomness from success arrivals. Between success arrivals, the dynamics evolve predictably according to an ordinary differential equation, conditio
    
[^2]: 离散数据扩散中哪些噪声水平重要？基于对数Sobolev不等式的学习与采样

    Which Noise Levels Matter in Diffusion on Discrete Data? Learning and Sampling via Log-Sobolev Inequalities

    [https://arxiv.org/abs/2612.47148](https://arxiv.org/abs/2612.47148)

    该论文利用对数Sobolev不等式理论定量刻画了离散扩散模型中不同噪声水平上分数误差对生成质量的影响，并证明在均匀替换噪声下学习任意单个足够低的噪声水平即可保证采样质量。

    

    扩散模型在多个噪声水平上对数据进行去噪。哪些噪声水平必须被精确学习？不同水平上的误差如何影响生成？我们针对满足常数为 $C$ 的离散对数Sobolev不等式（LSI）的离散序列回答了这两个问题。当分数来自单一模型分布时，我们证明在单个低噪声水平上的高斯分数误差可以指数级小，而模型分布与数据分布仍相距甚远；而将该误差在有限频带上积分，则可以控制其低端的KL散度。要保证对干净数据的全变差控制，必须达到舍入尺度，其方差与序列长度成对数反比；而上端则止于与长度无关的单字母尺度，截断代价与 $C$ 呈线性关系。在均匀替换噪声下，我们证明任何单个足够低的噪声水平就足够了。对于使用任意分数的反向采样器，我们证明高于某个维度的误差……（原文摘要在此处截断）

    arXiv:2612.47148v1 Announce Type: cross  Abstract: Diffusion models denoise data across many noise levels. Which levels must be learned accurately, and how do errors at different levels affect generation? We answer both questions for discrete sequences satisfying a discrete log-Sobolev inequality (LSI) with constant $C$. When scores come from a single model law, we prove that Gaussian score error at one low level can be exponentially small while model and data remain far apart, whereas integrating it over a finite band controls the KL divergence at its lower end. Guaranteeing total variation control of the clean laws requires reaching the rounding scale, with variance inversely logarithmic in sequence length, while the upper end stops at the single-letter scale independently of length, with truncation cost linear in $C$. Under uniform replacement noise, we prove that any single sufficiently low level suffices. For reverse samplers with arbitrary scores, we prove that errors above a dim
    
[^3]: 接触几何中的神经网络

    Neural networks in contact geometry

    [https://arxiv.org/abs/2612.47119](https://arxiv.org/abs/2612.47119)

    本文提出接触神经网络，并证明其只需两种各含单隐藏神经元的接触层，即可在 $\R^{2n+1}$ 的（保持余定向的）接触同胚空间中满足万能逼近定理，且同时给出了传统证明与 Lean 形式化证明。

    

    本文介绍了接触神经网络，并证明它们在 $\R^{2n+1}$ 的（保持余定向的）接触同胚空间中满足万能逼近定理。只需使用两种类型的接触层，每层仅含单个隐藏神经元（即位于两个可训练仿射映射之间的固定非仿射单变量函数）。本文即将发布的版本将包含一些应用。文章同时提供了传统证明和 Lean 形式化证明。

    arXiv:2612.47119v1 Announce Type: cross  Abstract: This article introduces contact neural nets (ContNN) and proves they satisfy the universal approximation theorem in the space of (co-orientation preserving) contactomorphisms of $\R^{2n+1}.$ It suffices to use two types of contact layers, each with a single hidden neuron (a fixed nonaffine single-variable function between two trainable affine maps). A forthcoming version of this article includes some applications. The article contains both a conventional proof and a Lean proof.
    
[^4]: 论JEPA的各向同性

    On JEPA Isotropy

    [https://arxiv.org/abs/2612.47036](https://arxiv.org/abs/2612.47036)

    该论文将线性JEPA表述为降秩回归问题，提出“预测各向同性”这一新条件，证明JEPA在平坦预测谱下即可达到最优而无需各向同性嵌入，并通过正则化器改进了现有JEPA设计、降低测试风险与泛化差距。

    

    我们研究了线性联合嵌入预测架构（JEPA）的经验风险最小化（ERM），并确定了其达到最优性的关键条件。通过将嵌入瓶颈视为秩约束，我们将JEPA表述为一个降秩回归问题，并借助标准的oracle不等式来研究ERM。我们证明，随着编码器保留更多特征，JEPA的oracle风险不断降低，直至在瓶颈处达到饱和。与之互补的是，JEPA的超额风险由其预测结果的谱（spectrum）决定。因此，JEPA在平坦的预测谱下即可达到最优性，而无需各向同性的嵌入。我们分别将这两个条件称为预测各向同性和编码器各向同性。我们证明，前者（通过正则化器强制实施）涵盖了基于后者的经典JEPA设计。实验结果印证了我们的理论，并且我们的正则化器降低了现有范式的测试风险和泛化差距。

    arXiv:2612.47036v1 Announce Type: cross  Abstract: We study the empirical risk minimization (ERM) of linear Joint-Embedding Predictive Architecture (JEPA) and identify its key conditions for optimality. By casting the embedding bottleneck as a rank constraint, we formulate JEPA as a reduced-rank regression problem and study ERM via standard oracle inequality. We show that JEPA's oracle risk decreases as its encoder retains more features until it saturates at the bottleneck. Complementarily, JEPA's excess risk is governed by the spectrum of its predictions. JEPA thus reaches optimality at a flat prediction spectrum without requiring an isotropic embedding. We term these conditions predictive isotropy and encoder isotropy, respectively. We establish that the former, enforced by a regularizer, subsumes canonical JEPA designs based on the latter. Experiments corroborate our theory, and our regularizer lowers the test risk and generalization gap of the existing paradigm.
    
[^5]: Orbit：基于正交与三角状态空间模型的状态跟踪

    Orbit: State Tracking with Orthogonal and Triangular State-Space Models

    [https://arxiv.org/abs/2612.47027](https://arxiv.org/abs/2612.47027)

    本文证明了 $d$ 层线性递归模型能判定有限群的充要条件是存在长度为 $d$ 的子群链且各级陪集作用为正交矩阵群的商群，并据此提出仅需一两层旋转块的 Orbit 状态空间模型，无需衰减即可解决 $A_5$、$S_5$ 等非可解群的状态跟踪任务。

    

    我们研究这样一类状态跟踪问题：其中词元表示群元素，而目标取决于这些元素的连乘积。我们证明，由 $d$ 个具有给定块大小的线性递归层构成的连续堆叠能够判定某个有限群，当且仅当该群具有一条长度为 $d$ 的子群链，且其逐级陪集作用是具有这些块大小的有限正交矩阵群的商群；均匀衰减的块不会带来任何额外收益，而可同时三角化的转移矩阵（例如 Mamba-3 中可交换的转移）恰好只能处理导长度至多为 $d$ 的可解群。对于刚体运动，带写入操作的精确跟踪器所需的最少三角层数为：跟踪移动坐标系下观察到的起始位置需要一层，而跟踪世界坐标系下的位置需要两层。Orbit 层包含一层旋转块（Orbit-O），或两层带耦合机制的旋转块（Orbit-T）。在不使用衰减进行训练的情况下，一层网络即可在最少旋转块大小设置下解决 $A_5$ 和 $S_5$ 的跟踪任务，并且只有 Orbit-T 能够在……（原文摘要在此处截断）

    arXiv:2612.47027v1 Announce Type: cross  Abstract: We study state tracking where tokens name group elements and targets depend on their running product. We prove that some continuous stack of $d$ linear-recurrent layers with given block sizes decides a finite group if and only if it has a subgroup chain of length $d$ whose successive coset actions are quotients of finite groups of orthogonal matrices with these block sizes; uniformly decaying blocks add nothing, and simultaneously triangularizable transitions, such as Mamba-3's commuting ones, leave exactly the solvable groups of derived length at most $d$. For rigid motions the least number of triangular levels of an exact tracker with a write is one for the start seen from the moving frame, two for the world-frame position. Orbit layers have one level of rotation blocks (Orbit-O) or two with a coupling (Orbit-T). Trained without decay, one layer solves $A_5$ and $S_5$ at the least rotation block sizes, and only Orbit-T is accurate on
    
[^6]: TabVeto：否决 TabPFN 中会“倒戈”的缺失值

    TabVeto: Overruling Missing Values That Switch Sides in TabPFN

    [https://arxiv.org/abs/2612.46917](https://arxiv.org/abs/2612.46917)

    提出 TabVeto 方法，用一个仅见已填充列的 TabPFN 作为裁判，通过无标签回归斜率检测缺失值与标签关系是否反转，并据此否决过时的空白信号，避免 TabPFN 因依赖旧记录习惯而使 AUROC 跌破随机水平。

    

    TabPFN 等表格基础模型会将空白单元格解读为一种信号，因为空白往往蕴含关于标签的信息。这一信号源自数据记录习惯，而习惯会随医院、年份和表单的变化而改变。我们证明 TabPFN 会持续信任旧习惯：在 14 个包含受控空白的公开表格上，当空白与标签之间的关系发生反转时，其 AUROC 会从 95.6 骤降至 41.1，低于随机水平。常见的插补方法会让旧信号大量残留，而在习惯未变时强行消除信号又会付出高昂代价。我们提出 TabVeto，它在行动之前先进行判断：由一个只能看到已填充列的第二个 TabPFN 充当裁判。对于二分类问题，我们证明在裁判经过校准且空白仅依赖于标签的条件下，一条无需标签即可拟合的回归直线的斜率，等于仅凭空白在测试批次上所能达到的 AUROC 减去二分之一。当该斜率与旧信号相矛盾时，TabVeto 便会否决这一旧信号。

    arXiv:2612.46917v1 Announce Type: new  Abstract: Tabular foundation models such as TabPFN read blank cells as a signal, because blanks often say something about the label. The signal comes from a recording habit, and habits change across hospitals, years and forms. We show that TabPFN keeps trusting the old habit. On 14 public tables with controlled blanks, its AUROC falls from 95.6 to 41.1, below chance, when the relation between blanks and labels reverses. Common imputation leaves much of the old signal in place, and removing the signal is costly when the habit has not changed. We propose TabVeto, which asks before it acts. A second TabPFN that sees only the filled columns serves as the referee. For two classes, we prove that the slope of one regression line, fitted without labels, equals the AUROC that the blanks alone reach on the test batch, minus one half, if the referee is calibrated and the blanks depend only on the label. TabVeto acts when the slope contradicts the old signal 
    
[^7]: 变系数分位数回归的极小极大最优估计与在线推断

    Minimax-Optimal Estimation and Online Inference for Varying-Coefficient Quantile Regression

    [https://arxiv.org/abs/2612.46890](https://arxiv.org/abs/2612.46890)

    本文提出一种针对流式数据的变系数分位数回归单遍投影随机次梯度下降在线算法，在仅使用当前数据、不存储历史的条件下达到了极小极大最优的估计精度，并建立了在线统计推断的渐近正态性理论。

    

    非参数分位数回归引起了广泛的关注，同时也面临新的挑战，包括以流式方式获取的数据日益增多。本文针对变系数分位数回归模型，开发了一种单遍（one-pass）投影随机次梯度下降方法。该方法使用截断正交基展开来近似系数函数，且截断维度可随样本量增长。基系数通过随机逼近进行更新，随后投影到约束集上以稳定在线过程。该方法仅使用新到达的数据和当前估计值，既不存储历史观测数据，也不存储汇总统计量。我们建立了 L2 估计误差和累积遗憾的非渐近上界，并给出了与之匹配的极小极大下界。我们进一步建立了估计量的逐点渐近正态性，以及（摘要原文在此处截断）。

    arXiv:2612.46890v1 Announce Type: cross  Abstract: Nonparametric quantile regression has attracted considerable interest and faces new challenges, including the increasing availability of data in a streaming manner. In this paper, we develop a one-pass projected stochastic subgradient descent method for varying-coefficient quantile regression models. The method uses a truncated orthonormal basis expansion to approximate coefficient functions, with the truncation dimension allowed to grow with the sample size. The basis coefficients are updated by stochastic approximation and then projected onto a constraint set to stabilize the online procedure. The method uses only the newly arrived data and the current estimate, and stores neither historical observations nor summary statistics. We establish non-asymptotic bounds on the $L_2$ estimation error and cumulative regret, together with matching minimax lower bounds. We further establish pointwise asymptotic normality of the estimator and a u
    
[^8]: 基于核方法的非线性函数型时间序列聚类方法

    A kernel-based approach to clustering nonlinear functional time series

    [https://arxiv.org/abs/2612.46839](https://arxiv.org/abs/2612.46839)

    本文提出一种基于最大均值差异与特征核的相异性度量，并结合K-medoids聚类算法对非线性函数型时间序列进行聚类，无需参数模型假设即可捕捉复杂的分布与依赖结构差异。

    

    我们提出了一种使用最大均值差异对函数型时间序列进行聚类的新方法。该方法基于一种相异性度量，利用定义在合适函数空间上的特征核来比较滞后函数型观测值的联合分布。最大均值差异的一个重要优势在于它能够检测概率分布之间的任意差异，这使其特别适用于比较具有不同边际分布和序列依赖结构的函数型时间序列。所提出的相异性度量能够在不假设特定参数模型或不依赖预定义依赖度量的情况下捕捉复杂动态中的差异。通过将该相异性度量与K-medoids聚类算法相结合，我们旨在识别具有相似概率性质的函数型时间序列群组。

    arXiv:2612.46839v1 Announce Type: cross  Abstract: We propose a novel approach for clustering functional time series using the maximum mean discrepancy. The methodology is based on a dissimilarity measure that compares the joint distributions of lagged functional observations using a characteristic kernel defined on a suitable function space. An important advantage of the maximum mean discrepancy is its ability to detect arbitrary differences between probability distributions, making it particularly suitable for comparing functional time series with different marginal distributions and serial dependence structures. The proposed dissimilarity can capture differences in complex dynamics without assuming specific parametric models or relying on predefined dependence measures. By combining this dissimilarity with a K-medoids clustering algorithm, we aim to identify groups of functional time series sharing similar probabilistic properties. The performance of the proposed approach is compare
    
[^9]: 基于 $\lambda$-目标 Q 学习的极小极大最优平均奖励强化学习

    Minimax-Optimal Average-Reward RL via $\lambda$-Targeted Q-Learning

    [https://arxiv.org/abs/2612.46828](https://arxiv.org/abs/2612.46828)

    该文提出 $\lambda$-目标 Q 学习方法，在折扣因子固定为 $1-\lambda$ 的前提下迭代调整辅助折扣 MDP 的奖励，从而克服平均奖励贝尔曼算子在跨度半范数下不压缩的难题，并在单链假设下实现了平均奖励强化学习的极小极大最优样本复杂度。

    

    关于平均奖励马尔可夫决策过程（AMDP）中强化学习（RL）的经典研究主要集中于渐近收敛和策略性能的优化。最优相对 $Q$ 函数 $Q^*$ 在策略改进中同样扮演着核心角色，然而为 $Q$ 学习建立精确的有限样本保证仍然颇具挑战。一个关键障碍在于，平均奖励贝尔曼算子在跨度半范数下未必是压缩的，这使得难以控制误差在 $Q$ 学习迭代中的传播。虽然引入折扣可以恢复压缩性，但通常会给 $Q^*$ 带来近似偏差。在本文中，我们通过 $\lambda$-目标法（$\lambda$-targeting）来应对这一难题：在将折扣因子固定为 $1-\lambda$ 的同时，迭代地调整一个辅助折扣 MDP 的奖励。在单链（unichain）假设下，我们建立了 $\widetilde{O}(\cdot)$ 阶的样本复杂度上界……（摘要原文在此处截断）

    arXiv:2612.46828v1 Announce Type: new  Abstract: Classical work on reinforcement learning (RL) in average-reward Markov decision processes (AMDPs) has focused primarily on asymptotic convergence and optimizing policy performance. The optimal relative $Q$-function $Q^*$ also plays a central role in policy improvement, yet establishing sharp finite-sample guarantees for $Q$-learning remains challenging. A key obstacle is that the average-reward Bellman operator need not be contractive in the span seminorm, making it difficult to control the propagation of errors across $Q$-learning iterations. While introducing discounting restores contraction, it generally introduces approximation bias in $Q^*$. In this paper, we address this difficulty through $\lambda$-targeting, which iteratively adjusts the rewards of an auxiliary discounted MDP while keeping the discount factor fixed at $1-\lambda$. Under the unichain assumption, we establish sample complexity upper bounds of $\widetilde{O}(|\mathc
    
[^10]: 网络干扰下的去偏因果效应估计

    Debiased Causal Effect Estimation under Network Interference

    [https://arxiv.org/abs/2612.46823](https://arxiv.org/abs/2612.46823)

    该论文提出了一种用于二部图实验中网络干扰下平均处理效应估计的去偏估计量，通过为每个结果单元保留独立随机化块并利用暴露变化校正初始斜率估计，即使在单一连通网络中也能实现精确的设计无偏性。

    

    在随机实验中，当分配给某一单元的处理会影响其他单元的结果时，就会产生干扰。我们提出了一个去偏估计量，用于在二部图实验中估计对所有干预单元进行处理与不进行处理时的平均效应。我们假设结果变量是邻居处理已知加权平均的线性函数，且具有单元特定的截距和斜率。对于每个结果单元，我们保留独立的随机化块，并利用由此产生的暴露变化来校正初始斜率估计。我们仅使用不受保留分配影响的信息来估计均值结果和斜率，这些信息可以包括共享干预邻居的单元的结果。我们证明了即使在单一连通网络中，该估计量也具有精确的设计无偏性，而不依赖于局部估计的准确性。在独立伯努利分配下，我们展示了何时局部岭调整能够相对……（摘要在此处被截断）

    arXiv:2612.46823v1 Announce Type: cross  Abstract: In randomized experiments, interference arises when the treatment assigned to one unit can affect the outcomes of other units. We propose a debiased estimator of the average effect of treating all intervention units versus none in bipartite experiments. We assume that outcomes are linear in known weighted averages of neighbors' treatments, with unit-specific intercepts and slopes. For each outcome unit, we reserve independent randomization blocks and use the resulting exposure variation to correct an initial slope estimate. We estimate mean outcomes and slopes using only information unaffected by the reserved assignments. This information can include outcomes of units that share intervention neighbors. We establish exact design-unbiasedness even in a single connected network, regardless of the accuracy of the local estimates. Under independent Bernoulli assignment, we show when local ridge adjustment reduces variance relative to the ex
    
[^11]: 面向回归的表格基础模型：比较预测风险的统计分析

    Tabular Foundation Models for Regression: A Statistical Analysis of Comparative Prediction Risk

    [https://arxiv.org/abs/2612.46775](https://arxiv.org/abs/2612.46775)

    本文从统计理论角度建立了比较预训练表格基础模型（如先验数据拟合网络）与传统回归估计器预测风险的统一框架，通过分解近似误差、估计误差、实现误差和先验失配误差，刻画了预训练预测器在高斯线性、高斯过程及平滑非参数回归中何时优于传统估计器。

    

    基于上下文学习的表格基础模型在多个任务上进行预训练，并将观测到的样本作为上下文，在新的查询点进行预测而无需参数更新。它们在近期基准测试中的出色表现引发了一个问题：这类预训练预测器何时能比传统回归估计器实现更小的预测风险。本文聚焦于先验数据拟合网络，将其在部署任务上取平均的均方预测误差，与特定估计器乃至整个竞争函数类的均方预测误差进行比较。该比较以部署后的后验预测均值为核心，将竞争者的近似误差与估计误差，同预训练预测器的实现误差与先验失配误差进行对照。在高斯线性回归、高斯过程回归以及平滑非参数回归的设定中，我们刻画了预训练预测器优于特定估计器的条件，并建立了近似下界。

    arXiv:2612.46775v1 Announce Type: cross  Abstract: Tabular foundation models based on in-context learning are pretrained across tasks and take an observed sample as context to predict at new query points without parameter updates. Their competitive performance in recent benchmarks raises the question of when such pretrained predictors achieve smaller prediction risk than conventional regression estimators. Focusing on prior-data fitted networks, we compare their mean squared prediction error, averaged over deployment tasks, with that of both specific estimators and entire competing function classes. This comparison centers on the deployment posterior predictive mean, contrasting a competitor's approximation and estimation errors with the pretrained predictor's implementation error and prior-mismatch error. In Gaussian linear, Gaussian process, and smooth nonparametric regression, we characterize when pretrained predictors outperform specific estimators, establish approximation lower bo
    
[^12]: 无需光滑性信息的随机子空间梯度下降：自适应矩阵光滑性

    Randomized Subspace Gradient Descent without Smoothness Information: Adapting to Matrix Smoothness

    [https://arxiv.org/abs/2612.46709](https://arxiv.org/abs/2612.46709)

    该论文证明线搜索和Polyak型自适应步长能让随机子空间梯度下降在无需预先知道光滑性信息的情况下自适应地利用矩阵光滑性结构，并在凸性和强凸性条件下恢复出矩阵依赖的复杂度界。

    

    随机子空间梯度下降（RS-GD）使用低维投影梯度，在方向导数查询次数和通信量方面具有潜在节省优势。在矩阵光滑性条件下，RS-GD可以比全维梯度下降获得更优的预言机复杂度界。然而，建立这些保证所使用的步长需要光滑性信息，而这些信息可能难以获取或代价高昂。我们证明了线搜索和Polyak型步长使RS-GD能够在不预先知道光滑性矩阵的情况下利用其结构。在这两种方法中，步长都依赖于随机草图，因此现有的基于光滑性信息的RS-GD分析无法直接适用。我们通过为线搜索推导逐路径下降界，并利用正交不变性来控制Polyak更新中出现的随机比值，从而克服了这一困难。在凸性和强凸性条件下，我们恢复了矩阵依赖的复杂度界。

    arXiv:2612.46709v1 Announce Type: cross  Abstract: Randomized subspace gradient descent (RS-GD) uses low-dimensional projected gradients, offering potential savings in directional-derivative queries and communication volume. Under matrix smoothness, RS-GD can yield sharper oracle-complexity bounds than full-dimensional gradient descent. However, the stepsizes used to establish these guarantees require smoothness information, which may be difficult or costly to obtain.   We show that line search and Polyak-type stepsizes enable RS-GD to exploit the structure of the smoothness matrix without prior knowledge of it. In both approaches, the stepsize depends on the random sketch, so existing analyses of smoothness-informed RS-GD do not directly apply. We overcome this difficulty by deriving pathwise decrease bounds for line search and exploiting orthogonal invariance to control the random ratios arising in Polyak updates. Under both convexity and strong convexity, we recover the matrix-depen
    
[^13]: 环境还是努力？基于声明世界观的公平性审计

    Circumstance or Effort? Fairness Auditing Under Declared Worldviews

    [https://arxiv.org/abs/2612.46656](https://arxiv.org/abs/2612.46656)

    该论文提出了一种新的公平性审计协议，将“环境因素与个人努力”之间的边界作为事先声明并随结论一同公布的显式参数，使公平性审计背后的世界观假设变得透明且可被读者质疑。

    

    对高风险决策的每一次公平性审计，都建立在一个判断之上——无论是否明确声明——即哪些属性属于个人自身，哪些属于环境因素。考试成绩、资格证书或信用记录都同时记录了这两者。机会平等理论对如何对待这类属性存在分歧，而在实践中，这一选择往往被埋藏在读者难以质疑的建模假设之中。与之相反，我们提出了一种新的审计协议，其中两者之间的边界是一个显式参数，事先声明并随审计结论一同公布。审计者声明哪些属性被视为环境因素，哪些被视为甄选的正当依据，哪些是两者的混合。随后，按照声明的规则对由此定义的群体之间的结果进行比较，例如询问：来自优势背景的人在缺乏某项资格时的境况，是否好于来自劣势背景的人拥有该资格时的境况。审计结论是透明的……

    arXiv:2612.46656v1 Announce Type: cross  Abstract: Every fairness audit of a high-stakes decision rests on a judgment, declared or not, about which attributes count as a person's own and which as circumstance. A test score, a credential, or a credit history records both. Theories of equality of opportunity disagree about how to treat such attributes, and in practice the choice is buried in modelling assumptions which a reader cannot easily contest. In contrast, we propose a new audit protocol in which the boundary between the two is an explicit parameter, declared in advance and released with the verdict. The auditor declares which attributes count as circumstance, which as legitimate grounds for selection, and which as a mix of the two. A declared rule then compares outcomes across the groups so defined, for example by asking whether people from an advantaged background fare better without a qualification than people from a disadvantaged background do with it. The verdict is transpare
    
[^14]: 深度随机Transformer的聚类与可训练性阈值

    Clustering and trainability thresholds for deep stochastic transformers

    [https://arxiv.org/abs/2612.46652](https://arxiv.org/abs/2612.46652)

    深度随机Transformer中词元表示的长期行为由单个显式量的符号决定——该量为负时词元坍缩为单一簇、为正时不同词元不收敛，且该阈值与Lyapunov指数及训练中的梯度爆炸/消失现象密切相关。

    

    我们研究了在连续深度模型中，当所有词元由相同的随机场驱动时，球面词元表示在随机重采样的注意力层与MLP层作用下的演化过程。我们的主要结果是：系统的长时间行为由一个单一显式量的符号决定。当该量为负时，初始彼此接近的词元将坍缩为单一簇，且当其初始直径趋于零时，坍缩发生的概率趋于1；当该量为正时，不同的词元几乎必然不会收敛。我们还给出了一个充分条件，在该条件下词元间的均方距离在期望意义下呈指数衰减，且从任意初始配置出发都会几乎必然达到同步。随后，我们将定义这些阈值的量与系统的Lyapunov指数（即轨迹分离的典型速率）联系起来，并通过梯度爆炸或梯度消失现象将这些量与模型训练过程相关联。

    arXiv:2612.46652v1 Announce Type: new  Abstract: We study the evolution of spherical token representations under randomly resampled attention and MLP layers, in a continuous-depth model where all tokens are driven by the same random fields. Our main result is that the long-time behavior is decided by the sign of a single explicit quantity. When this quantity is negative, tokens started close together collapse to a single cluster with probability tending to one as their initial diameter tends to zero. When it is positive, distinct tokens almost surely do not converge. We also give a sufficient condition under which the mean squared distance between tokens decays exponentially in expectation, and synchronization holds almost surely from every initial configuration. We then connect the quantities defining the thresholds to the Lyapunov exponents (the typical rates of separation of trajectories) of the system, and relate these quantities to training through the phenomenon of exploding or v
    
[^15]: 基于自举驱动的图学习方法用于多变量自相似性分析

    Bootstrap-driven graph learning for multivariate self-similarity analysis

    [https://arxiv.org/abs/2612.46528](https://arxiv.org/abs/2612.46528)

    本文提出一种由估计量行为驱动的图学习方法，利用多变量时间尺度块自举结合特征小波估计得到的成对相等性检验p值构建加权图，从而刻画多变量自相似性参数之间的关联结构。

    

    在许多当代应用中，大量传感器产生的大量无标度时间序列集合共同编码了一个共享潜在系统的动态特性。多变量自相似性分析为研究此类系统提供了一个连贯的框架，通过产生一组与观测时间序列数量相匹配的自相似性参数估计。本工作旨在量化自相似性参数集合所承载的多变量结构。我们不将各个估计值单独解释，而是旨在刻画它们在多变量系统中彼此之间的关系。为此，我们学习一个由估计量行为驱动的加权图，用以编码所得自相似性参数之间的相似性。图中的权重通过多变量时间尺度块自举程序结合特征小波估计方法获得的成对相等性检验p值计算得到。

    arXiv:2612.46528v1 Announce Type: new  Abstract: In many contemporary applications, large numbers of sensors produce collections of scale-free time series that together encode the dynamical properties of a shared latent system. Multivariate selfsimilarity analysis offers a coherent framework for studying such systems by producing a set of selfsimilarity parameter estimates whose number matches that of the observed time series. This work aims to quantify the multivariate structure carried by the collection of self-similarity parameters. Rather than interpreting these estimates individually, we aim to characterise how they relate to one another within the multivariate system. To this end, we learn a weighted graph driven by the behaviour of the estimator, encoding similarities between the resulting self-similarity parameters. The weights are derived from pairwise equality-test p-values obtained through a multivariate time-scale blockbootstrap procedure combined with an eigen-wavelet esti
    
[^16]: 张量块模型对于二分网络通常是过度参数化的

    Tensorial block models are typically overparameterized for bipartite networks

    [https://arxiv.org/abs/2612.46471](https://arxiv.org/abs/2612.46471)

    通过非参数贝叶斯形式与描述长度比较，证明张量随机块模型是二分随机块模型的特例，在593个实证网络中通常过度参数化，仅在少数情况下能提供更好的压缩效果。

    

    二分网络——例如作者与论文、人与事件——如今越来越多地被重新解释为超图，并用张量随机块模型（SBM）进行建模，其中超边的概率取决于其成员所属的群组。我们为该模型构建了一个带有嵌套先验的非参数贝叶斯形式，并通过描述长度与同样对超边进行聚类的二分SBM进行比较。我们证明张量模型是二分模型的一个特例，只有当超边数量远超其可能的群组组合数，或超边刚性地重复这些组合时，张量模型才具有竞争力。在593个实证网络中，即使将两种超边选择都考虑在内，张量模型也仅在少数情况下能给出更短的描述。同时混合张量与聚类因子节点的模型与不含张量的模型表现相当，但此时张量仅描述了9%的边，且压缩差异通常低于百分之一。我们由此得出结论……

    arXiv:2612.46471v1 Announce Type: cross  Abstract: Bipartite networks---such as authors and papers, or people and events---are increasingly reinterpreted as hypergraphs and modeled with tensorial stochastic block models (SBMs), where the probability of a hyperedge depends on the groups of its members. We construct a nonparametric Bayesian formulation of this model, with nested priors, and compare it by description length with the bipartite SBM, which also clusters the hyperedges. We show that the tensorial model is a special case of the bipartite one, competitive only when hyperedges far outnumber their possible group compositions, or repeat them rigidly. In 593 empirical networks, it yields the shorter description only for a minority, even when both choices of hyperedges are considered. Models mixing both tensors and clustered factor nodes tie with those without tensors, but tensors then describe only 9% of the edges, with compression differences typically below one percent. We conclu
    
[^17]: 在社群恢复边界处从多个网络中学习

    Learning from multiple networks at the community recovery boundary

    [https://arxiv.org/abs/2612.46457](https://arxiv.org/abs/2612.46457)

    该论文在具有异质连边倾向性和特征负载的上下文随机块模型中，精确刻画了两个社群特征分布差异的一个阈值——在该阈值处联合使用图结构与节点特征的社群分类退化为随机猜测，并揭示了顶点连边倾向性与其特征区分社群能力之间的协方差关系。

    

    我们将一系列带有节点特征的网络建模为独立的上下文随机块模型，其中包含两个未被观测的社群以及异质的连边倾向性和特征负载。连边倾向性从一个具有 $\ell$ 个可能取值的离散分布中抽取。一个顶点的特征负载衡量其特征反映其所属社群的程度。我们研究倾向于形成更多边的顶点是否同时也拥有更能区分其社群的特征。为此，我们估计顶点的连边倾向性与其平方特征负载之间的协方差。我们让每个顶点的特征数量与顶点数量以相同的速度增长。随着两个社群的特征分布变得更加不同，存在一个阈值，在该阈值处及以下，联合使用图和特征进行分类的效果渐近地不优于随机猜测。我们证明该阈值还决定了……（摘要在此处截断）

    arXiv:2612.46457v1 Announce Type: cross  Abstract: We model a collection of networks equipped with node features by independent contextual stochastic block models with two unobserved communities and heterogeneous edge propensities and feature loadings. The edge propensities are drawn from a discrete distribution with $\ell$ possible values. A vertex's feature loading measures how strongly its features reflect its community. We study whether vertices that tend to form more edges also have features that better distinguish their communities. To this end, we estimate the covariance between a vertex's edge propensity and its squared feature loading.   We let the number of features per vertex grow at the same rate as the number of vertices. As the feature distributions of the two communities become more distinct, there is a threshold at and below which classification using the graph and features is asymptotically no better than random guessing. We show that this threshold also governs how ma
    
[^18]: 基于自动参数化的通用架构与优化器缩放方法

    Scaling General Architectures and Optimizers with Automatic Parameterization

    [https://arxiv.org/abs/2612.46437](https://arxiv.org/abs/2612.46437)

    本文提出自动参数化框架，用统一的“最大平衡性”原理推导出神经网络在宽度、深度、批量大小等维度上的超参数缩放规则，将μP等方法推广至任意架构和优化器。

    

    神经网络的初始化、学习率和其他超参数应如何随其宽度、深度、上下文长度或批量大小进行缩放？现有的答案各自都是针对特定架构、优化器和缩放维度推导出来的，例如针对宽度的μP、针对深度的Depth-μP和CompleteP，以及针对批量大小的随机梯度训练SDE模型。我们证明这些规则源自一个单一原理：随着被缩放尺寸的增长，训练程序应趋于一个仍然是同一程序的极限。具体而言，我们要求最大平衡性，即对非线性指令输入的任何贡献——无论是来自初始权重、权重更新，还是诸如Adam的ε之类的常数——在极限情况下都不会变得可忽略，这一单一条件同时确保了稳定性。我们提出了自动参数化，这是一种通用的形式化方法，将该原理转化为作用于所有超参数指数上的不等式……

    arXiv:2612.46437v1 Announce Type: new  Abstract: How should the initialization, learning rate, and other hyperparameters of a neural network scale with its width, depth, context length, or batch size? Existing answers have each been derived for a specific architecture, optimizer, and scaling axis, as in $\mu$P for width, Depth-$\mu$P and CompleteP for depth, and SDE models of stochastic gradient training for batch size. We show that these rules follow from a single principle: as the scaled sizes grow, the training program should approach a limit that is still the same program. Concretely, we require maximal balance, i.e., that no contribution to the input of a nonlinear instruction, whether from the initial weights, their updates, or constants such as Adam's $\epsilon$, becomes negligible in the limit, a single condition that also ensures stability. We develop automatic parameterization (AutoP), a general formulation that turns the principle into inequalities on the exponents of all hy
    
[^19]: 事后解释方法的评估：融合忠实性、可解释性与鲁棒性

    Evaluation of post hoc explanations: fusing fidelity, explainability and robustness

    [https://arxiv.org/abs/2612.46405](https://arxiv.org/abs/2612.46405)

    该论文提出了一种融合忠实性、可解释性与鲁棒性三项标准的事后解释多准则评估框架，借助排名曲线下面积指标和马科维茨式的均值-方差有效前沿来系统比较各解释方法在不同权重下的优劣，并应用于欧盟AI法案高风险场景下的信用评分任务。

    

    事后解释方法通常基于单一标准进行比较，该标准无需真实标签即可计算，然而在某一标准上表现最好的方法往往在另一标准上并非最佳。我们提出了一种多标准评估方法，在一个基于排名的统一尺度上衡量解释对真实解释的忠实性、可解释性和鲁棒性，即排名梯度曲线下面积（AURGA、AURGE 和 AURGR），并借鉴马科维茨投资组合理论，通过均值-方差有效前沿来比较三个标准的所有加权组合。该前沿能够显示，对于用户可能选择的任意权重，哪些方法值得考虑、哪些方法处于被支配的劣势地位，而已知的真实答案则揭示了那些不依赖真实标签的标准实际上在奖励什么。我们将该方法应用于信用评分——这是欧盟《人工智能法案》下的一种高风险应用场景。具有相关预测变量、相似特征、非线性效应和交互作用的模拟贷款组合提供了精确的真实解释；从评分卡到梯度提升的六个模型……（原文摘要在此处截断）

    arXiv:2612.46405v1 Announce Type: cross  Abstract: Post hoc explanation methods are usually compared on a single criterion that needs no ground truth, yet the method that looks best on one criterion is often not the best on another. We propose a multi-criteria evaluation that measures fidelity to the true explanation, explainability and robustness on one rank-based scale, as areas under rank graduation curves (AURGA, AURGE and AURGR), and compares all weightings of the three criteria with a mean-variance efficient frontier, as in Markowitz portfolio theory. The frontier shows, for any weighting a user may choose, which methods are worth considering and which are dominated, and a known truth shows what the truth-free criteria actually reward. We apply the approach to credit scoring, a high-risk use under the EU AI Act. Simulated loan portfolios with correlated predictors, look-alike features, nonlinear effects and interactions provide exact explanations; six models, from scorecards to g
    
[^20]: 相信一个预测需要付出什么代价？带建议的最佳臂识别的效率前沿

    What Does It Cost to Trust a Prediction? An Efficient Frontier for Best-Arm Identification with Advice

    [https://arxiv.org/abs/2612.46213](https://arxiv.org/abs/2612.46213)

    本文精确刻画了带预测建议的固定预算高斯最佳臂识别问题的最优保证：当获胜者属于预测的两个最受青睐者之一时，最优错误指数恰为两者间成对检验的75%，且保护 $m$ 个候选的名单代价等同于无建议的 $(m+1)$ 方竞赛，同时给出了无建议情形下任意候选数的精确最优保证。

    

    一个预测器在众多候选中点名两个最受青睐者。让所有其他候选保持竞争资格需要付出什么代价？我们研究固定预算的高斯最佳臂识别问题，并要求对于每一个预测——无论对错——错误概率都趋于消失。当获胜者是两个最受青睐者之一时，最优保证恰好等于仅在这两个最佳候选之间进行检验的错误指数的75%。无论还剩一个还是一千个其他候选，结果都相同，因为单个挑战者就可以代表所有其他候选。一般而言，保护一个包含 $m$ 个名字的候选名单的代价，恰好等同于没有建议时的 $(m+1)$ 方竞赛。同样的论证还给出了任意候选数量下无建议情形的精确最优保证，该保证由一个不知道差距的自适应竞赛实现。对于64个候选者，该值为5.8%，因此两个正确的名字相当于13倍的性能提升。团队可能还希望当获胜者排名刚好低于候选名单时也能获得保证……

    arXiv:2612.46213v1 Announce Type: new  Abstract: A predictor names two favorites among many candidates. What does it cost to keep every other candidate in contention? We study fixed-budget Gaussian best-arm identification and require the probability of error to vanish for every prediction, right or wrong. When the winner is one of the two favorites, the optimal guarantee is exactly 75% of the error exponent of a test between the best two candidates alone. It is the same with one other candidate or a thousand, because a single challenger can represent all of them. In general, protecting a shortlist of $m$ names costs exactly as much as an $(m+1)$-way contest with no advice. The same argument gives the exact optimal guarantee without advice for every number of candidates, attained by an adaptive contest that does not know the gap. For 64 candidates it is 5.8%, so two correct names are worth a factor of thirteen. A team may also want guarantees when the winner is ranked just below the sho
    
[^21]: TydFlow 1.0：用于通用时间序列预测的符号等变多分辨率因果状态模型与非参数序列记忆

    TydFlow 1.0: Sign-Equivariant Multi-Resolution Causal State Models with Non-Parametric Series Memory for Universal Time-Series Forecasting

    [https://arxiv.org/abs/2612.46161](https://arxiv.org/abs/2612.46161)

    TydFlow 1.0 将符号等变、分位数有序、多分辨率读取和可复制的非参数序列记忆直接内置到一个因果 Transformer 中，并在 356 亿公开观测数据上预训练出四个规模（18.9M–315.7M 参数）的通用时间序列预测模型。

    

    镜像序列理应得到镜像的预测，分位数绝不能交叉，合适的时间分辨率因序列而异，而长周期往往通过复制它来进行最佳预测。通用序列模型必须从数据中学习这些事实，而 TydFlow 1.0 将它们直接构建到一个因果 Transformer 中。每个隐藏状态都包含一个偶数半部分和一个奇数半部分，这使得预测对符号变化精确等变，且其分位数在结构上天然有序。一组权重以 8、16 和 32 步的补丁读取历史，将未来视为缺失的补丁，并根据各自预测区间的宽度融合这三种读取结果。一个无参数的因果记忆将更早的周期和日历对应项作为输出层可以复制的值提供出来。我们在 356 亿个公开观测数据上预训练了四个规模的模型（参数量从 1890 万到 3.157 亿），且不使用随机生成的序列、教师模型或网络集成。在 97 个共同……（原文摘要在此处截断）

    arXiv:2612.46161v1 Announce Type: cross  Abstract: A mirrored series deserves the mirrored forecast, quantiles must not cross, the right temporal resolution differs from series to series, and a long cycle is often best predicted by copying it. General sequence models have to learn these facts from data. TydFlow 1.0 builds them into one causal transformer. Every hidden state has an even and an odd half, which makes the forecast exactly equivariant to a change of sign and its quantiles ordered by construction. One set of weights reads the history in patches of 8, 16 and 32 steps, treats the future as missing patches, and fuses the three readings by the width of their own prediction bands. A causal memory without parameters offers earlier cycles and calendar partners as values that the output layer can copy. We pretrain four sizes from 18.9M to 315.7M parameters on 35.6 billion public observations, without randomly generated series, a teacher model or an ensemble of networks. On the 97 co
    
[^22]: 大语言模型水印检测的最优校准与功效极限

    Optimal Calibration and Power Limits for Large Language Model Watermark Detection

    [https://arxiv.org/abs/2612.46062](https://arxiv.org/abs/2612.46062)

    该论文提出了首个免分布的水印检测校准方法，确保对每个固定密钥都严格控制假阳性率，并通过极小极大分析刻画了由此产生的最坏情况功效损失极限。

    

    水印技术为区分大语言模型（LLM）生成的文本与人类撰写的文本提供了一种有理论依据的方法。标准的水印检测器仅通过对随机密钥取平均来控制假阳性率（FPR）。然而在实践中，同一个密钥往往被用于验证大量文本，此时该密钥对应的FPR可能远超标称水平。本文提出了一种免分布的校准方法，能够在保持固定文本有效性的同时，控制每一个固定密钥下的FPR。我们的随机化阈值规则利用未加水印的校准文本中的假阳性数量来决定是否保留初始拒绝判定。对于给定的检测器，我们给出了跨密钥最坏情况下相对功效损失的界，并通过构造最不利的绿名单模型证明了该界的极小极大最优性。我们还推导了该损失的精确渐近形式，并识别出分布偏移下的相变现象。

    arXiv:2612.46062v1 Announce Type: cross  Abstract: Watermarking provides a principled way to distinguish text generated by large language models (LLMs) from human-written text. Standard watermark detectors control the false positive rate (FPR) only by averaging over a random secret key. In practice, however, the same key is often used to verify many texts, and the FPR for that key can substantially exceed the nominal level. In this paper, we propose a distribution-free calibration method that controls the FPR for every fixed key while preserving fixed-text validity. Our randomized threshold rule uses the number of false positives among unwatermarked calibration texts to decide whether to retain an initial rejection. For a given detector, we bound the worst-case relative power loss across keys and establish its minimax sharpness by constructing a least favorable green-list model. We also derive sharp asymptotics for this loss and identify a phase transition under distribution shift. We 
    
[^23]: 有限位置-尺度高斯混合模型中依赖分离度的极小极大速率

    Separation-Dependent Minimax Rates for Finite Location-Scale Gaussian Mixtures

    [https://arxiv.org/abs/2612.46005](https://arxiv.org/abs/2612.46005)

    该论文刻画了高斯混合模型中分量分离度对参数估计极小极大速率的影响，利用高斯热方程推导出逆不等式，并揭示了共享协方差与簇大小对分离指数的不同作用。

    

    我们研究分量分离度如何影响具有未知均值和协方差的有限多元高斯混合模型中的参数估计。我们通过均值之间的欧氏距离加上协方差之间Frobenius距离的平方根来度量分离度。利用高斯热方程，我们推导出逆不等式，用密度的 $L^2$ 误差来界定联合混合测度及其边缘分布的 $1$-Wasserstein 误差。当分量数量已知时，我们首先考虑具有规定大小和可比较簇内间距的良好分离簇。共享协方差的分离指数仅取决于最小的簇大小，而均值分布的分离指数还取决于最大的簇大小。对于任意的分量配置，允许协方差不同会提高分离阈值，超过该阈值后，极小极大风险将优于其最坏情况速率。超过此阈值后……

    arXiv:2612.46005v1 Announce Type: cross  Abstract: We study how component separation affects parameter estimation in finite multivariate Gaussian mixtures with unknown means and covariances. We measure separation by the Euclidean distance between means plus the square root of the Frobenius distance between covariances. Using the Gaussian heat equation, we derive inverse inequalities that bound the $1$-Wasserstein errors of the joint mixing measure and its marginals in terms of the $L^2$ error of the density. When the number of components is known, we first consider well-separated clusters with prescribed sizes and comparable within-cluster gaps. The separation exponent for a shared covariance depends only on the smallest cluster size, whereas that for the mean distribution also depends on the largest. For arbitrary component configurations, allowing covariances to differ raises the separation threshold above which the minimax risks improve on their worst-case rates. Beyond this thresho
    
[^24]: 在控制器访问受限条件下审计世界模型

    Auditing world models with limited controller access

    [https://arxiv.org/abs/2612.45978](https://arxiv.org/abs/2612.45978)

    本文证明在评估者对控制器访问受限、每个连续分布初始条件仅有一条轨迹的设定下，仅凭普通日志不存在一致有效的统计检验能够可靠判定世界模型推荐造成的性能损失，即仅靠历史轨迹无法审计世界模型的此类失败。

    

    世界模型可以准确预测机器人成功的频率，同时其推荐的动作却会显著降低该机器人可实现的性能。在一个精选的 CartPole 实验中，学习到的模型对平均成功率的预测与参考估计值相差不到 0.05 个百分点，但其最终推荐相对基于记录历史的最佳决策牺牲了 11.23 个百分点。仅凭历史轨迹能否证实这类失败？我们在评估者能够观察机器人的动作和结果，但对选择这些动作的控制器的访问受限的情境下研究这一问题。在每个连续分布的初始条件仅有一条轨迹、且动力学与反馈不受限制的设定下，我们证明：仅使用普通日志，不存在任何一致有效的统计检验能够可靠地从模型的最终推荐中判定正向损失。我们还精确刻画了真实与……（原文摘要在此处截断）

    arXiv:2612.45978v1 Announce Type: cross  Abstract: A world model can accurately predict how often a robot succeeds while recommending actions that substantially reduce its achievable performance. In a selected CartPole experiment, a learned model predicts average success within 0.05 percentage points of the reference estimate, yet its final recommendation sacrifices 11.23 percentage points relative to the best decision using the recorded history. Can such failures be established from historical trajectories alone? We study this question when an evaluator observes the robot's actions and outcomes but has limited access to the controller that selected those actions. With one trajectory per continuously distributed starting condition and unrestricted dynamics and feedback, we prove that no uniformly valid statistical test can reliably establish positive loss from the model's final recommendation using ordinary logs alone. We also characterize precisely how much discrepancy between real an
    
[^25]: 梯度流数据驱动建模的变分原理：从非配对粒子快照中学习自由能

    A Variational Principle for Data-Driven Modeling of Gradient Flows: Learning Free Energies from Unpaired Particle Snapshots

    [https://arxiv.org/abs/2612.45928](https://arxiv.org/abs/2612.45928)

    本文提出了 Onsager 变分原理的一种对偶变分学习框架，借助 Fenchel–Young 不等式构建损失函数，无需重构演化速率即可直接从非配对粒子快照中学习梯度流的未知自由能。

    

    我们为梯度流的数据驱动建模提出了一种变分方法，该方法在给定耗散结构下从观测数据中学习未知的自由能，其应用之一是从微观动力学的非配对粒子快照中学习连续介质模型。我们的方法可视为 Onsager 变分原理的对偶形式——Onsager 变分原理是在给定自由能与耗散势的条件下确定演化速率。Fenchel–Young 不等式为正向建模与学习提供了统一的变分框架，由此得到一个由自由能变化和对偶耗散势构成的损失函数。这一表述的优点是无需重构演化速率，从而能够直接从快照数据进行学习。对于 Fokker–Planck 型动力学，该方法导出了一种无需速度重构的能量–耗散损失，并通过分部积分得到一种无需分数的变分形式。

    arXiv:2612.45928v1 Announce Type: cross  Abstract: We develop a variational approach for data-driven modeling of gradient flows that learns unknown free energies from observations under a prescribed dissipation structure, with applications to learning continuum models from unpaired particle snapshots of microscopic dynamics. Our approach can be viewed as a dual formulation of Onsager's variational principle, which determines the evolution rate from a given free energy and dissipation potential. The Fenchel--Young inequality provides a unified variational framework for both forward modeling and learning, leading to a loss function involving the free-energy change and the dual dissipation potential. The advantage of this formulation is to eliminate the need to reconstruct the evolution rate, enabling direct learning from snapshots. For Fokker--Planck-type dynamics, this leads to an energy--dissipation loss without velocity reconstruction and, through integration by parts, a score-free va
    
[^26]: 防止模型蒸馏是否可能？一个理论视角

    Is Preventing Model Distillation Possible? A Theoretical Perspective

    [https://arxiv.org/abs/2612.45912](https://arxiv.org/abs/2612.45912)

    本文从学习理论角度系统刻画了反蒸馏防御的可行性边界，证明其关键取决于底层不可知PAC学习问题的计算难度、量词顺序及服务器状态性，并揭示了无记忆服务器上通用蒸馏攻击与无分布不可知学习之间的等价性。

    

    专有AI模型可以通过API公开访问。第三方可以利用这种有限的黑盒访问方式，通过提取训练数据来辅助开发自己的AI模型。这种做法被称为蒸馏（也称模型提取），而防止这种行为的措施则被称为反蒸馏。在先前关于被动观测式模型提取防御的理论形式化工作基础上，本文在学习理论的语言框架下研究主动输出扰动和有状态的反蒸馏防御，并追问：在什么条件下能够可证明地防止模型被蒸馏？我们证明，反蒸馏的可行性关键取决于底层不可知PAC学习问题的计算复杂性、服务器/分布与攻击者之间的量词顺序，以及服务器是否具有状态性。对于无记忆的服务器，我们证明了通用蒸馏攻击与无分布不可知学习之间的等价性。

    arXiv:2612.45912v1 Announce Type: cross  Abstract: Proprietary AI models are publicly accessible via an API. Third parties can use this limited black-box access to help develop their own AI models by extracting training data. This practice is known as distillation (aka model extraction) and measures to prevent it are known as anti-distillation.   Building on prior theoretical formalisms of passive observational model extraction defenses, we study active output-perturbation and stateful anti-distillation defenses in the language of learning theory and ask: when is it possible to provably prevent distillation of a model? We show that the feasibility of anti-distillation depends critically on the computational hardness of the underlying agnostic PAC learning problem, the quantifier ordering between the server/distribution and the adversary, and the statefulness of the server. For memoryless servers, we prove an equivalence between universal distillation attacks and distribution-free agnos
    
[^27]: 多模态机器学习融合：基于一般激活函数与局部样条基的神经网络误差分析

    Multimodal Machine Learning Fusion: Error Analysis for Neural Networks with General Activation Functions and Local Spline Basis

    [https://arxiv.org/abs/2612.45877](https://arxiv.org/abs/2612.45877)

    该论文提出了一种通过局部B样条拟插值编码各输入、并以张量积方式进行特征融合的ReLU多输入多算子神经网络，定量刻画了输入函数在维度与光滑性上的差异对逼近误差和泛化误差的影响。

    

    多模态机器学习通过组合来自不同来源的信息进行预测。在偏微分方程求解等许多科学应用中，输入是可能在定义域维度和光滑性上都存在差异的函数，它们共同决定一个输出函数；这类系统被表述为多输入多算子学习问题，我们使用神经网络来逼近该系统。在本工作中，我们研究输入函数、输出函数和算子的这些差异如何影响实现精确逼近所需的网络规模，以及所学习算子的泛化误差。对于输入函数类被 $C^{s_i}([0,1]^{d_i})$ 界定的 Lipschitz 算子，我们构造了一种 ReLU 神经算子，它通过局部 B 样条拟插值对每个输入进行编码，并通过张量积融合将所得特征组合起来。为了达到至多 $\varepsilon$ 的一致逼近误差，该构造使用了 $O(\v（原文摘要在此处被截断）

    arXiv:2612.45877v1 Announce Type: cross  Abstract: Multimodal machine learning combines information from different sources to make predictions. In many scientific applications such as PDE solving, the inputs are functions that may differ in both domain dimension and smoothness and jointly determine an output function, this system is formulated as the multi-input multi-operator learning where we use neural network to approximate this system. In this work, we investigate how these differences in input functions, output functions and operator affect the network size required for an accurate approximation and the generalization error of the learned operator. For Lipschitz operators with input classes bounded in $C^{s_i}([0,1]^{d_i})$, we construct a ReLU neural operator that encodes each input by local B-spline quasi-interpolation and combines the resulting features through tensor-product fusion. To achieve a uniform approximation error of at most $\varepsilon$, the construction uses $O(\v
    
[^28]: Rényi变分推断中最优高斯近似可能发生跳变

    Optimal Gaussian Approximations Can Jump in R\'enyi Variational Inference

    [https://arxiv.org/abs/2612.45843](https://arxiv.org/abs/2612.45843)

    本文证明在Rényi α-变分推断中，当目标分布是均值充分分离的高斯混合分布时，最优高斯近似的参数无法关于散度阶数α连续选取而会发生跳变，并据此给出了对任意连续预测器都成立的严格正的最坏情况摊销差距下界。

    

    在Rényi α-变分推断中，改变散度阶数α可以改变变分近似所捕捉的目标分布的哪些特征。设P是$\mathbb R^d$中由K ≥ 2个均值互不相同的高斯分布构成的混合分布。我们证明，当我们将各分量的均值按足够大的因子μ进行缩放（同时保持正的权重和协方差矩阵不变）时，最小化$D_\alpha(Q\|P)$的高斯分布Q的参数无法关于α连续地选取。对于每个此类混合分布，我们还得到了最坏情况下摊销差距的一个严格正的下界，该下界对最优参数的任何连续预测器均成立。当μ → ∞且t = α log μ > 0固定时，最小散度收敛于由权重和各均值排列方式所确定的关于t的分段线性函数，并且在其斜率存在之处，该斜率给出了最优（高斯近似发生偏移的方向数量信息）……

    arXiv:2612.45843v1 Announce Type: cross  Abstract: In R\'enyi $\alpha$-variational inference, changing the divergence order $\alpha$ can change which features of the target distribution a variational approximation captures. Let $P$ be a mixture of $K \geq 2$ Gaussians in $\mathbb R^d$ with distinct means. We show that the parameters of a Gaussian $Q$ minimizing $D_\alpha(Q\|P)$ cannot be chosen continuously in $\alpha$ once we scale the component means by a sufficiently large factor $\mu$, keeping the positive weights and covariance matrices fixed. For each such mixture, we also obtain a strictly positive lower bound on the worst-case amortization gap that holds for every continuous predictor of the optimal parameters. As $\mu \to \infty$ with $t = \alpha\log\mu > 0$ fixed, the minimum divergence converges to a piecewise linear function of $t$ determined by the weights and the arrangement of the means, and wherever its slope exists, it gives the number of directions in which an optimal
    
[^29]: 变点分析的决策论处理方法

    A decision-theoretic treatment of changepoint analysis

    [https://arxiv.org/abs/2612.45836](https://arxiv.org/abs/2612.45836)

    本文提出了一个统一的决策论框架，将变点分析中不同的推断目标（识别变化区域、时间线分段、量化变化合理性）整合起来，并要求所得报告的风险在整个分布族上一致地不超过预设阈值，从而提供统一的统计保证。

    

    给定一个有序的观测序列，可以通过多种方式对其潜在的变点结构进行推断。例如，根据下游目标的不同，研究者可能关注识别发生变化的区域、将时间线分割为不同的阶段，或量化在每个时间点上发生变化的合理性。这些推断目标彼此不可互换，并且在现有文献中大多被分开研究。在本工作中，我们通过一个统一的决策论框架将它们整合起来：在该框架中，给定一个行动空间和一个报告规则，我们可以采取一个或多个行动，或依据报告规则选择完全放弃行动。所得报告必须满足期望的统计保证：给定一个分布族和一个损失函数，报告的风险必须在整个分布族上一致地不超过预设的阈值。我们首先给出了一个等价的表述……

    arXiv:2612.45836v1 Announce Type: cross  Abstract: Given an ordered sequence of observations, one can make inferences about the underlying changepoint structure in several ways. For instance, depending on the downstream objectives, one may be interested in identifying regions with changes, segmenting the timeline into different phases, or quantifying the plausibility of a change at each time point. These inferential targets are not interchangeable and have largely been studied separately in the existing literature. In this work, we unify them through a common decision-theoretic framework in which, given an action space and a reporting rule, we may take one or more actions or abstain altogether, subject to the reporting rule. The resulting report must satisfy the desired statistical guarantee: given a distributional family and a loss function, the risk of the report must be at most a prespecified threshold uniformly over the distributional family.   We first give an equivalent formulati
    
[^30]: 通过跨演化子空间传输学习到的动力学实现自适应算子推断

    Adaptive operator inference via transport of learned dynamics across evolving subspaces

    [https://arxiv.org/abs/2612.45835](https://arxiv.org/abs/2612.45835)

    本文提出一种自适应算子推断框架，通过在演化子空间之间传输学习到的算子及其回归记忆，使降阶模型能够在线适应超出训练数据范围的新动力学状态，并推导出两种可避免发散的传输规则。

    

    算子推断是一种通过直接从数据中学习低维多项式算子来构建降阶模型的方法。该方法的一个吸引人之处在于它是非侵入式的，即无需显式的高保真算子即可构建相应的低维算子。然而，与其他静态代理模型类似，只有当动力学保持在其离线训练数据所覆盖的状态范围内时，OpInf 模型才具有预测能力。我们开发了一个自适应 OpInf 框架，其中降维子空间与学习到的动力学可以借助偶尔的校正信号在线共同调整。我们指出，学习算子及其回归记忆在演化子空间之间的传输是核心挑战，因为在子空间发生大幅变化的情况下，朴素的传输方式可能导致严重的放大与发散。我们推导了两种传输规则，它们的不同之处在于投影到更新后的子空间的内容有所不同……

    arXiv:2612.45835v1 Announce Type: cross  Abstract: Operator inference (OpInf) is a procedure to construct reduced-order models by learning low-dimensional polynomial operators directly from data. An appealing aspect of this method is that it is non-intrusive in the sense that explicit high-fidelity operators are not needed to construct the corresponding low-dimensional operators. Like other static surrogates, however, an OpInf model is predictive only while the dynamics remain within the regime represented by its offline training data. We develop an adaptive OpInf framework in which the reduced subspace and the learned dynamics are co-adapted online from occasional correction signals. We identify the transport of the learned operator and its regression memory across evolving subspaces as the central challenge, since naive transport can cause severe amplification and divergence under large subspace changes. We derive two transport rules that differ in what they project onto the updated 
    
[^31]: LIMUNE：面向局部与全局结构的似然融合多尺度近邻嵌入

    LIMUNE: Likelihood-Integrated Multi-Scale Neighbour Embedding for Local and Global Structure

    [https://arxiv.org/abs/2612.45805](https://arxiv.org/abs/2612.45805)

    LIMUNE 提出了一个由单一标量 λ 控制的统一似然目标，将自适应多尺度邻域 KL 散度与基于对称随机配对图的秩-copula 全局距离损失耦合在一起，在 O(N) 时间内同时消除困惑度调参和地标图的度数不平衡与枢纽漂移，实现对高维数据局部与全局结构的显式平衡。

    

    高维数据的二维嵌入方法传统上要么侧重于局部邻域保持（如 t-SNE、UMAP），要么侧重于宏观尺度的度量保真度（如 MDS、Isomap）。近期的混合方法（如 DREAMS、AnchorMap、MERIDIAN）将 t-SNE 核心与全局正则化项或多阶段调度相结合，使得局部与全局之间的权衡是隐式的，而非由一个固定的统一目标函数所控制。我们提出了 LIMUNE，它通过一个标量 λ 将两种逐对对数似然耦合在一个统一目标中并加以最小化：(i) 从自适应多尺度邻居分布到 Student-t 嵌入核的 Kullback-Leibler 散度，从而免除了单一困惑度的调参；(ii) 在对称的 K_glob-正则随机配对图上（包含剖面高斯与对数正态两种特例）的单调秩-copula 距离损失，从而消除了二部地标图的 N/L 度数不平衡与径向枢纽漂移问题，且时间复杂度为 O(N)。

    arXiv:2612.45805v1 Announce Type: new  Abstract: Two-dimensional embeddings of high-dimensional data traditionally prioritise either local neighbourhood preservation (t-SNE, UMAP) or macro-scale metric fidelity (MDS, Isomap). Recent hybrid methods (DREAMS, AnchorMap, MERIDIAN) combine a t-SNE core with global regularisers or multi-phase schedules, leaving the local-versus-global trade-off implicit rather than governed by one stationary objective. We introduce LIMUNE, which minimises a unified objective coupling two per-pair log-likelihoods via one scalar $\lambda$: (i) the Kullback-Leibler divergence from an adaptive multi-scale neighbour distribution to a Student-$t$ embedding kernel, eliminating single-perplexity tuning, and (ii) a monotone rank-copula distance loss over a symmetric $K_{\mathrm{glob}}$-regular random pair graph (with profile-Gaussian and log-normal special cases), eliminating the $N/L$ degree imbalance and radial hub drift of bipartite landmark graphs in $O(N)$ time.
    
[^32]: 基于位置的并列打破即使在重新校准后仍会扭曲基于秩的成分选择

    Position-Based Tie-Breaking Distorts Rank-Based Component Selection Even After Recalibration

    [https://arxiv.org/abs/2612.45779](https://arxiv.org/abs/2612.45779)

    本文通过精确分解证明：双重排序中基于位置打破并列会在秩相关PCA中引入虚假的位置成分，即使重新校准能控制误报率，仍会导致平行分析几乎完全无法识别真实因子数量，而使用中秩（平均秩）可有效避免这一失真。

    

    双重排序会为并列（取值相同）的观测值分配不同的秩。由于各特征共享行位置，由此产生的位移可能在秩相关PCA中生成一个虚假成分。我们推导了这种失真的精确分解，并检验了其对特征值检验和平行分析的影响。在独立的二分类项目上，名义显著性水平为1%的检验拒绝了高达100%的零假设样本。对每个排序在其自身的零分布下重新校准虽然恢复了误报控制，但无法恢复正确的因子识别：在200行、混合符号二分类因子的设置下，平行分析最多仅在1.3%的样本中选出真实的因子数量，而使用平均秩时该比例为78.5%–100%。该分解揭示了并列内部的位移如何在削弱真实结构的同时注入一个位置性成分。在一项公开问卷数据中，反转所选项目的编码方式会保持中秩特征值不变，却会改变位置秩的结果——这是一种无需知道真实因子数量的不变性检验。中秩能够避免……（原文摘要到此截断）

    arXiv:2612.45779v1 Announce Type: cross  Abstract: Double sorting assigns distinct ranks to tied observations. Because features share row positions, the resulting displacements can create a component in rank-correlation PCA. We derive an exact decomposition of this distortion and test its consequences for eigenvalue tests and parallel analysis. On independent binary items, a test at nominal level 1% rejected up to 100% of null samples. Recalibrating each ranking on its own null restored false-alarm control, but not factor recovery: with mixed-sign binary factors at 200 rows, parallel analysis selected the true count in at most 1.3% of samples, versus 78.5-100% with average ranks. The decomposition shows how within-tie displacement can supply a positional component while attenuating real structure. In a public questionnaire, reversing selected item codings preserved midrank eigenvalues but changed positional-rank results, an invariance check that needs no true factor count. Midranks avo
    
[^33]: 未经调整的朗之万算法何时会突然混合？

    When Do Unadjusted Langevin Algorithms Mix Abruptly?

    [https://arxiv.org/abs/2612.45645](https://arxiv.org/abs/2612.45645)

    该论文首次证明了在强对数凹目标下，未经调整的朗之万算法（ULA/SGLD）在高维中的收敛呈现cutoff（骤变）现象——其到不变测度的全变差距离在由弛豫时间控制的窗口内从接近1骤降至接近0，并针对高斯目标给出了cutoff发生的充要谱判据。

    

    摘要：未经调整的朗之万算法（ULA）及其随机梯度版本（SGLD）被广泛用于高维贝叶斯推断。人们通常将算法的初始迭代作为预热（burn-in）阶段丢弃，直到链的分布接近算法的不变测度为止。经典结果通过对数衰减的量来约束与该测度的距离，这给出了预热时间的上界，但并未揭示收敛过程是如何发生的。我们证明在高维情形下，这一收敛是突然的。对于作用于强对数凹目标分布的ULA、投影ULA、SGLD和投影SGLD，当从集中分布出发时，到不变测度的全变差距离会在一个由算法弛豫时间控制的窗口内从接近1骤降至接近0（需对随机梯度做一定修正）。对于高斯目标，我们给出了相对于最小化点发生cutoff现象的充要谱判据。

    arXiv:2612.45645v1 Announce Type: cross  Abstract: The unadjusted Langevin algorithm (ULA) and its stochastic gradient version (SGLD) are widely used for high-dimensional Bayesian inference.   Their first iterates are discarded as burn-in, until the law of the chain is close to the invariant measure of the algorithm. Classical results bound the distance to this measure by a quantity that decays geometrically. This gives us an upper bound on the burn-in, but does not reveal how the convergence takes place.   We show that in high dimension it is abrupt. For ULA, projected ULA, SGLD and projected SGLD on strongly log-concave targets, started from a   concentrated distribution, the total variation distance to the invariant measure drops from close to one to close to zero within a window   controlled by the relaxation time of the algorithm, up to a correction for stochastic gradients.   For Gaussian targets we give a necessary and sufficient spectral criterion for cutoff from the minimizer.
    
[^34]: SWIRL：针对随机轨迹的等距不变核检验

    SWIRL: Isometry-Invariant Kernel Tests for Stochastic Trajectories

    [https://arxiv.org/abs/2612.45634](https://arxiv.org/abs/2612.45634)

    本文提出SWIRL，一种无需对齐、对旋转与反射不变的核方法，通过比较步长、有向环流和占据率的分布规律，为随机轨迹提供具有精确显著性水平和一致性的统计检验，并能识别驱动差异的关键时间尺度。

    

    来自不同录制的轨迹通常处于相差任意旋转或反射的坐标系中，比较其动力学时必须消除这种差异。现有的不变方法要么丢弃时间信息，要么仅为每对录制返回单一距离值，既缺乏统计保证，也无法说明差异所在。我们提出了SWIRL（Stratified Wasserstein for Isometry-invariant Representation Likeness，用于等距不变表征相似性的分层Wasserstein方法），这是一种录制之间的核方法，对每一帧的等距变换保持不变，且无需成对对齐或优化。它比较两个时滞状态描述子的分布规律——步长与有向环流，以及占据率分布。其双样本检验和独立性检验具有精确的显著性水平，对描述子分布的任何差异均保持一致性，并能揭示哪些时间尺度驱动了差异；对于各向同性的马尔可夫过程，这些分布规律在旋转意义下唯一确定该过程，因此该核……

    arXiv:2612.45634v1 Announce Type: cross  Abstract: Trajectories from different recordings often come in coordinate frames that differ by an arbitrary rotation or reflection, which must be discounted to compare their dynamics. Existing invariant methods either discard time or return one distance per pair of recordings, without statistical guarantees or an account of what differs. We introduce SWIRL (Stratified Wasserstein for Isometry-invariant Representation Likeness), a kernel between recordings that is invariant to isometries of each frame and needs no alignment or optimization between pairs. It compares the laws of two descriptors of time-lagged states, step length and oriented circulation, together with the occupancy. Its two-sample and independence tests have exact level, are consistent against any difference in the laws of the descriptors, and show which time scales drive a difference; for isotropic Markov processes these laws determine the process up to rotation, so the kernel i
    
[^35]: 固定预算下时间演化赌博机中的目标时刻最优臂识别

    Fixed-Budget Target-Time Best-Arm Identification in Temporally Evolving Bandits

    [https://arxiv.org/abs/2612.45596](https://arxiv.org/abs/2612.45596)

    该论文提出了固定预算目标时刻最优臂识别这一新问题设置，研究在奖励随时间演化、非平稳性时间尺度未知的情况下，学习者如何在有限预算约束下识别目标决策时刻的最优臂。

    

    多臂赌博机中的最优臂识别（BAI）通常假设奖励分布是平稳的，而现有的非平稳BAI研究通常是在预定义的时间跨度内追求平均奖励最大的臂。我们提出了固定预算目标时刻BAI这一新设置，其中奖励可能随着远离目标决策时间而演化，学习者必须在事先不知道非平稳性相关时间尺度的情况下，识别该目标时刻的最优臂。这一设置受到实验室研究的启发——这些研究试图识别在目标时刻产生最有利结果的干预措施，例如在预定治疗方案的开始或结束时刻。距离目标较远的观测可能代表性较差（即存在偏差），且部署或评估一个臂的成本可能很高。这带来了一个独特的挑战：学习者必须利用适量的数据来管理预算约束（原文在此处截断）。

    arXiv:2612.45596v1 Announce Type: new  Abstract: Best-arm identification (BAI) in multi-armed bandits usually assumes stationary reward distributions while existing works on non-stationary BAI typically chase an arm with largest average reward over a predefined timespan. We introduce the new setting of fixed-budget target-time BAI where rewards may evolve away from a target decision time, and the learner must identify the best arm at that target without knowing the relevant temporal scale of non-stationarity in advance. This setting is motivated by laboratory studies that seek to identify the intervention producing the most favorable outcome at a target time -- for example, at the beginning or at the end of a prescribed treatment schedule. Observations farther from the target may be less representative (i.e., biased) and deploying or evaluating an arm can be costly. This introduces a unique challenge where a learner has to manage the budget constraint using the right amount of data tha
    
[^36]: 基于机器学习的日前可再生能源弃电预测

    Machine Learning-Based Day-Ahead Renewable Curtailment Forecasting

    [https://arxiv.org/abs/2612.45550](https://arxiv.org/abs/2612.45550)

    本研究将日前可再生能源弃电预测构建为滚动窗口分类问题，仅利用市场闭市前可公开获取的电力系统、市场、日历与天气信息，通过机器学习方法在CAISO系统中实现了对弃电事件的直接预测。

    

    随着可再生能源在电力系统中并网规模的不断增长，可再生能源发电弃电现象的发生日益频繁。准确的日前弃电预测可以支持运行规划与市场决策，但其有用性取决于预测必须在市场闭市之前生成，且仅使用预测发布时可获得的信息。本研究探讨了机器学习方法在多大程度上能够仅利用公开可获取的电力系统、市场、日历和天气信息，直接预测日前可再生能源发电弃电事件，并以加利福尼亚独立系统运营商（CAISO）为应用对象。我们将弃电预测任务构建为一个滚动窗口分类问题，将弃电事件定义为每小时弃电量超过总计划发电量某一预设比例的情形。在市场闭市之前（即交割日前一天上午10:00，对于……

    arXiv:2612.45550v1 Announce Type: cross  Abstract: The growing integration of renewable energy resources into power systems has led to more frequent occurrences of renewable generation curtailment. Accurate, day-ahead curtailment forecasts can support operational planning and market decisions, but their usefulness depends on being generated prior to market closure, using only information available at forecast issuance. This study investigates the extent to which machine learning methods can directly forecast day-ahead renewable generation curtailment events using publicly accessible power-system, market, calendar and weather information, with application to the California Independent System Operator (CAISO). We formulate the curtailment forecasting task as a rolling-window classification problem, defining a curtailment event as hourly curtailed generation exceeding a prespecified fraction of total scheduled generation. Prior to market closure (10:00 a.m. on the day before delivery for 
    
[^37]: 用于图生成的简洁有界谱扩散模型

    Parsimonious Bounded-Spectrum Diffusion for Graph Generation

    [https://arxiv.org/abs/2612.45481](https://arxiv.org/abs/2612.45481)

    提出高效谱图扩散模型 ESGD，通过将离线正交特征向量框架与有界特征值上的 O(n) 扩散解耦，克服了现有图扩散模型在计算开销与谱稳定性之间的三难困境。

    

    合成真实的图能够支撑诸多关键应用，涵盖从头药物发现、蛋白质设计、晶体材料合成、物理网格构建以及关系网络建模，这要求模型兼具全局拓扑有效性与高吞吐量。现有的图扩散模型面临一个三难困境：要么在包含 n 个顶点的图上进行稠密的 O(n²) 矩阵加噪，要么使用消耗大量浮点运算（FLOPs）的关系型 Transformer，要么采用基于无界邻接谱或弯曲正交群 O(n) 的谱模型。我们提出高效谱图扩散（Efficient Spectral Graph Diffusion, ESGD），将移位对称归一化拉普拉斯算子（SNL，即从标准 SNL 中减去单位矩阵所得到的无迹算子 S）的离线正交特征向量框架 U ∈ O(n)，与顶点特征和有界特征值上的 O(n) 扩散过程解耦，并仅在扩散过程中通过 S_t = U diag(Λ_t) U^⊤ 来耦合分数网络……（原文摘要在此处截断）

    arXiv:2612.45481v1 Announce Type: new  Abstract: Synthesizing realistic graphs powers critical applications across de novo drug discovery, protein design, crystalline material synthesis, physical mesh construction, and relational network modeling, demanding global topological validity and rapid throughput. Existing graph diffusion models confront a trilemma across dense $O(n^2)$ matrix noising on an $n$-vertex graph, relational transformers consuming heavy floating-point operations (FLOPs), and spectral models on unbounded adjacency spectra or the curved orthogonal group $O(n)$. We introduce Efficient Spectral Graph Diffusion (ESGD), decoupling offline orthonormal eigenvector frames $U \in O(n)$ of the shifted symmetric normalized Laplacian (SNL), a traceless operator $S$ centered by subtracting the identity from the standard SNL, from $O(n)$ diffusion over vertex features and bounded eigenvalues. Coupling score networks solely via $S_t = U \mathrm{diag}(\Lambda_t) U^\top$ at diffusion
    
[^38]: 类别混合模型中潜在参数恢复的几何学

    The Geometry of Latent Recovery in Categorical Admixture Models

    [https://arxiv.org/abs/2612.41741](https://arxiv.org/abs/2612.41741)

    该论文通过对狄利克雷均值变换的微分分析，证明了类别混合模型中每篇文档 $2K$ 个观测值是主题向量与狄利克雷参数联合可辨识的充要条件，并推导了文档分布差异与潜在参数恢复误差之间的逆不等式。

    

    类别混合模型以潜在狄利克雷分配（Latent Dirichlet Allocation）为典型代表，通过共享的主题分布和文档特定的混合比例来刻画离散观测数据。当主题向量彼此接近时，恢复底层潜在参数变得越来越困难，因为相应的主题会生成越来越相似的词分布。受这一挑战的启发，我们研究了主题分离度、文档长度以及独立文档数量如何共同决定类别混合模型中潜在参数的恢复。通过对狄利克雷均值变换进行微分，我们证明了在一般情况下，每篇文档 $2K$ 个观测值是主题向量与狄利克雷参数联合可辨识性的充分必要条件，其中 $K$ 表示主题数量。随后，我们推导了将文档分布之间的差异与参数恢复误差相关联的逆不等式（摘要在此处截断）

    arXiv:2612.41741v1 Announce Type: cross  Abstract: Categorical Admixture models, with Latent Dirichlet Allocation as a prominent example, characterize discrete observations through shared topic distributions and document-specific mixing proportions. As topic vectors approach one another, recovering the underlying latent parameters becomes increasingly difficult because the corresponding topics generate increasingly similar word distributions. Motivated by this challenge, we investigate how topic separation, document length, and the number of independent documents jointly govern latent parameter recovery in Categorical Admixture models. By differentiating the Dirichlet mean transform, we establish that $2K$ observations per document are necessary and sufficient, in general, for joint identifiability of the topic vectors and Dirichlet parameters, where $K$ denotes the number of topics. We then derive inverse inequalities relating discrepancies between document distributions to errors in 
    
[^39]: 扩散网络必须将其输入放大多少？噪声预测与干净数据预测的界限与测量

    How Much Must a Diffusion Network Amplify Its Input? Bounds and Measurements for Noise and Clean-Data Prediction

    [https://arxiv.org/abs/2612.41725](https://arxiv.org/abs/2612.41725)

    该论文从理论上证明：在数据几乎不变的像素处，预测噪声的扩散网络必须将输入变化放大约为噪声水平的倒数，而预测干净数据的网络平均无需放大，且该界限对任意有限协方差的数据分布均成立，为预测目标选择问题提供了不依赖特定数据或网络模型的普适解释。

    

    扩散模型的训练目标是预测添加到数据中的噪声、干净数据，或两者的某种组合。这些预测目标可以通过固定公式相互转换，但在实践中选择哪一种却很重要。现有关于其重要原因的分析依赖于特定的数据或网络模型。噪声定义为有噪输入与干净数据之差除以噪声水平。我们证明，在数据几乎不发生变化的地方（例如背景像素），预测噪声的网络必须将其输入的变化放大约为噪声水平的倒数；而预测干净数据的网络平均而言不需要任何放大，因为转换公式已经完成了这一除法运算。这两个结论对任何具有有限协方差的数据分布均成立。如果噪声预测器只提供了这种放大的一部分比例，那么它在该像素处的平方误差至少等于缺失比例的平方。在采用噪声预测时，我们的U-Net达到了……

    arXiv:2612.41725v1 Announce Type: new  Abstract: Diffusion models are trained to predict the noise added to the data, the clean data, or a combination of the two. These targets are interconvertible by a fixed formula, yet the choice matters in practice. Existing analyses of why it matters rely on specific data or network models. The noise is the difference between the noisy input and the clean data, divided by the noise level. We prove that, where the data hardly vary, as at background pixels, a network that predicts the noise must amplify changes of its input by about the inverse of the noise level. A network that predicts the clean data needs, on average, no amplification, because the conversion formula performs the division. Both results hold for every data distribution with finite covariance. If a noise predictor supplies only a fraction of this amplification, its squared error at such a pixel is at least the square of the missing fraction. With noise prediction, our U-Nets attain 
    
[^40]: 面向可解释且高效的多变量共形预测的输出分区学习

    Learning Output Partitions for Interpretable and Efficient Multivariate Conformal Prediction

    [https://arxiv.org/abs/2612.24683](https://arxiv.org/abs/2612.24683)

    提出了因子化多变量共形预测（FMCP）这一模块化框架，通过学习输出坐标分区并将预测集构造为低维区域的笛卡尔积，在保证有限样本联合覆盖率的同时兼顾了预测区域的可解释性与体积效率。

    

    多变量共形预测面临着一个权衡：一方面是灵活且体积紧凑高效的预测区域，另一方面是可直接检视的几何形状简单的区域。我们提出了因子化多变量共形预测，这是一个模块化框架，它将预测集构造为低维区域的笛卡尔积。FMCP包含三个步骤：对输出坐标进行分区、为各组选择非一致性分数、以及联合校准各区域以实现有限样本下的联合覆盖率。我们研究了这些组件之间的相互作用，包括它们对组间平衡的影响，并展示了FMCP如何统一现有的多输出共形预测方法。我们特别关注输出分区这一框架中最主要的新型组件。在椭圆分布假设下，我们证明了体积最小化的成对输出分区能够最大化条件互信息之和……

    arXiv:2612.24683v1 Announce Type: cross  Abstract: Multivariate conformal prediction faces a trade-off between flexible, volume-efficient prediction regions and geometrically simple regions that can be inspected directly. We introduce Factorized Multivariate Conformal Prediction (FMCP), a modular framework constructing prediction sets as Cartesian products of lower-dimensional regions. FMCP involves three steps: partitioning output coordinates, choosing groupwise nonconformity scores, and jointly calibrating the regions to achieve finite-sample joint coverage. We study the interplay between these components, including their impact on groupwise balance, and show how FMCP unifies existing multi-output conformal prediction methods. Particular attention is devoted to the output-partition, the main novel component of our framework. Under an elliptical distributional assumption, we establish that the volume-minimizing pairwise output-partition maximizes the sum of conditional mutual informat
    
[^41]: 黑盒测试时个性化：最优性与协作

    Black-Box Test-Time Personalization: Optimality and Collaboration

    [https://arxiv.org/abs/2611.40278](https://arxiv.org/abs/2611.40278)

    该论文将无奖励模型情况下的黑盒语言模型测试时个性化建模为非参数上下文老虎机问题，提出自适应最近邻上置信界策略$\mathtt{(BTN)}^2$，在理论上达到匹配的遗憾上下界并揭示候选集大小的相变现象，进一步通过协作老虎机框架在相似用户间共享信息以加速个性化学习。

    

    在没有可靠奖励模型或验证器可用时，对冻结的黑盒语言模型进行个性化是困难的。我们研究了在线best-of-$K$响应选择问题：在每次交互中，模型生成一个大小为$K$的候选集合，系统从中选择一个响应呈现给用户。通过将该任务形式化为非参数随机上下文老虎机问题，我们提出了Black-Box Test-Time Nearest Neighbors，$\mathtt{(BTN)}^2$，这是一种自适应最近邻上置信界策略，能够从序列反馈中智能地学习用户偏好。我们建立了在对数因子内相互匹配的遗憾上界与下界，揭示了候选集大小$K$中存在的相变现象。为了在多个用户之间加速学习，我们将该框架扩展到协作老虎机设置，并通过首选选项的分布来刻画用户相似性，从而使相似用户之间能够进行有效的信息共享。

    arXiv:2611.40278v1 Announce Type: cross  Abstract: Personalizing a frozen black-box language model is difficult when no reliable reward model or verifier is available. We study online best-of-$K$ response selection: at each interaction, the model generates a size-$K$ candidate set, among which the system chooses one response to present. By formulating this task as a nonparametric stochastic contextual bandit problem, we propose Black-Box Test-Time Nearest Neighbors, $\mathtt{(BTN)}^2$, an adaptive nearest-neighbor upper confidence bound policy that smartly learns user preferences from sequential feedback. Matching regret upper and lower bounds are established up to logarithmic factors, revealing a phase transition in the candidate-set size~$K$. To accelerate learning across multiple users, we extend this framework to a collaborative bandit setting and characterize user similarity through the distributions of preferred choices, which allows effective information sharing among users with
    
[^42]: PhiJEPA：用于视觉表征学习的去噪潜在预测

    PhiJEPA: Denoising Latent Predictions for Visual Representation Learning

    [https://arxiv.org/abs/2611.27516](https://arxiv.org/abs/2611.27516)

    PhiJEPA提出了一种两阶段去噪潜在预测架构，由Transformer从损坏上下文预测掩码教师视图的隐藏token、再由逐token的MLP将其映射到干净token，在ImageNet-1K上预训练后在PASCAL VOC线性分割中达到69.3 mIoU，超越I-JEPA和DSeq-JEPA且训练计算量减少25%。

    

    一个被训练用于推断图像隐藏区域的预测器，能否在物体部分从视野中消失且可见上下文变得模糊时，仍然帮助世界模型进行规划？我们提出了PhiJEPA，这是一种联合嵌入预测架构，将PhiNet的两阶段预测方式适配到掩码Transformer中。从稀疏的、经过光度损坏的上下文中，一个Transformer块预测独立损坏的教师视图的隐藏token。随后，一个逐token的MLP将这些预测映射到干净的教师token。受控消融实验表明，该组合目标在密集特征方面优于所测试的单阶段替代方案。在ImageNet-1K上以5.6×10^19训练FLOPs进行预训练后，PhiJEPA在线性PASCAL VOC分割任务上达到69.3 mIoU，在分割精度上超过了所评估的I-JEPA和DSeq-JEPA检查点，且训练FLOPs比I-JEPA减少25%。它还在隐藏区域分割方面优于Simple I-JEPA（49.1 vs. 44…）。

    arXiv:2611.27516v1 Announce Type: cross  Abstract: Can a predictor trained to infer hidden image regions still help a world model plan when part of an object disappears from view and the visible context is blurred? We introduce PhiJEPA, a joint-embedding predictive architecture that adapts PhiNet's two-stage prediction to masked Transformers. From sparse, photometrically corrupted context, a Transformer block predicts hidden tokens of an independently corrupted teacher view. A token-wise MLP then maps these predictions to clean teacher tokens. Controlled ablations show that the combined objective improves dense features over the tested one-stage alternatives. Pre-trained on ImageNet-1K with $5.6\times10^{19}$ training FLOPs, PhiJEPA achieves 69.3 mIoU on linear PASCAL VOC segmentation, exceeding the evaluated I-JEPA and DSeq-JEPA checkpoints in segmentation accuracy, with 25\% fewer training FLOPs than I-JEPA. It also improves hidden-region segmentation over Simple I-JEPA (49.1 vs.\ 44
    
[^43]: Wasserstein空间中光滑势-相互作用能量的信赖域优化

    Trust-Region Optimization for Smooth Potential-Interaction Energies in Wasserstein Space

    [https://arxiv.org/abs/2610.08883](https://arxiv.org/abs/2610.08883)

    该论文提出了Wasserstein空间上光滑势-相互作用能量的信赖域优化方法，通过推前曲线上的二次模型、$L^2(\rho)$ 步长半径以及带显式自伴二阶变分算子的Steihaug-Toint子求解器，在温和条件下证明了目标函数单调不增且Wasserstein梯度范数收敛于零。

    

    寻找相互作用粒子的低能量构型以及逼近概率分布，都会导致在Wasserstein空间中最小化势-相互作用能量。这些能量可能是非凸的，因此在利用二阶信息的同时控制局部近似的可靠性变得十分重要。我们研究了在具有有限二阶矩的概率测度的Wasserstein空间上，光滑势-相互作用能量的信赖域优化。该方法使用沿推前曲线的二次模型、$L^2(\rho)$ 步长半径，以及带有显式自伴二阶变分算子的Steihaug-Toint子求解器。比值检验决定步骤的接受与否并指导半径更新。在能量存在下界、且势函数与相互作用核的Hessian全局有界的条件下，我们证明了目标函数单调不增、Wasserstein梯度范数收敛于零，并（得到ε-驻点，摘要原文在此处截断）。

    arXiv:2610.08883v1 Announce Type: cross  Abstract: Finding low-energy configurations of interacting particles and approximating probability distributions lead to the minimization of potential-interaction energies in Wasserstein space. These energies can be nonconvex, making it important to exploit second-order information while controlling the reliability of local approximations. We study trust-region optimization of smooth potential-interaction energies on the Wasserstein space of probability measures with finite second moment. The method uses a quadratic model along pushforward curves, an $L^2(\rho)$ step radius, and a Steihaug-Toint subsolver with an explicit self-adjoint second-variation operator. A ratio test determines acceptance and guides the radius update. Under a lower energy bound and globally bounded Hessians of the potential and interaction kernel, we prove that the objective is nonincreasing, the Wasserstein-gradient norms converge to zero, and an $\varepsilon$-stationary
    
[^44]: 伯努利老虎机中β-EB-TCI惩罚挑战者的精确非渐近分析

    Sharp Non-Asymptotic Analysis of the Penalized Challenger in $\beta$-EB-TCI for Bernoulli Bandits

    [https://arxiv.org/abs/2610.01951](https://arxiv.org/abs/2610.01951)

    本文首次对β-EB-TCI算法的惩罚挑战者给出精确非渐近分析，证明经验领导者成为真实最优臂后停止时间达到T_β*(μ)log(1/δ)（直至低阶项），从而为所有唯一最优臂的伯努利实例建立了非渐近高概率界。

    

    Top-two算法是固定置信度最优臂识别中简单而有效的方法，但其精确的非渐近行为仍不被充分理解。我们通过β-EB-TCI——Jourdan等人提出的经验最优top-two规则——来研究伯努利老虎机的这一问题，该规则使用带对数计数惩罚的伯努利传输代价来选择挑战者。我们证明，在经验领导者成为真实最优臂且其采样比例保持在接近β之后，停止时间在低阶集中项范围内为T_β*(μ)log(1/δ)。我们还证明，在此区域内，每个挑战者都会被线性次数地采样。因此，对于不含强制探索的原始算法，剩下的主要难点是控制经验领导者何时永久性地变为正确。这些结果为所有具有唯一最优臂的伯努利实例给出了非渐近高概率界。

    arXiv:2610.01951v1 Announce Type: cross  Abstract: Top-two algorithms are simple and effective for fixed-confidence best-arm identification, but their sharp non-asymptotic behavior is still not well understood. We study this problem for Bernoulli bandits through $\beta$-EB-TCI, the empirical-best top-two rule of Jourdan et al., whose challenger is chosen using a Bernoulli transportation cost with a logarithmic count penalty. We prove that, after the empirical leader has become the true best arm and its sampling fraction stays close to $\beta$, the stopping time is $T_{\beta}^{\star}(\mu)\log(1/\delta)$ up to lower-order concentration terms. We also show that, in this regime, every challenger is sampled linearly often. Thus, for the original algorithm without forced exploration, the main remaining difficulty is to control when the empirical leader becomes permanently correct. These results imply a non-asymptotic high-probability bound for all Bernoulli instances with a unique best arm. 
    
[^45]: 面向广义线性混合效应模型的先验摊销上下文贝叶斯推断

    Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models

    [https://arxiv.org/abs/2609.24422](https://arxiv.org/abs/2609.24422)

    提出metabeta——一个预训练神经网络，在测试时接受任意先验族和超参数输入，利用集合变换器与条件归一化流对GLMM进行先验摊销的上下文贝叶斯推断，无需MCMC即可零样本泛化并获得校准的后验估计。

    

    分层数据在实证科学中无处不在，通常使用广义线性混合效应模型（GLMM）进行分析。对GLMM进行贝叶斯推断能够提供校准的不确定性量化，但需要MCMC采样；No-U-Turn采样器（NUTS）是金标准，但速度缓慢，且每遇到新的数据集、模型和先验都必须从头开始。我们提出了metabeta，一个用于GLMM先验摊销上下文贝叶斯推断的预训练神经网络。与以往在训练时固定先验的神经后验估计器不同，metabeta在测试时接受先验族和超参数作为输入，从而实现零样本泛化。两个集合变换器与条件归一化流镜像了后验的两级结构（跨组共享的全局参数与每组的局部参数）。该模型在数百万个涵盖连续、二元和计数结果的真实感模拟数据集上进行训练。

    arXiv:2609.24422v1 Announce Type: new  Abstract: Hierarchical data is ubiquitous in the empirical sciences and is most commonly analyzed with generalized linear mixed-effects models (GLMMs). Bayesian inference for GLMMs yields calibrated uncertainty but requires MCMC; the No-U-Turn Sampler (NUTS) is the gold standard but is slow and must restart from scratch for every new dataset, model and prior. We introduce metabeta, a pretrained neural network for prior-amortized in-context Bayesian inference over GLMMs. Unlike previous neural posterior estimators that fix the prior at training time, metabeta accepts prior families and hyperparameters as inputs at test time, enabling zero-shot generalization. Two set transformers and conditional normalizing flows mirror the posterior's two-level structure (global parameters shared across groups, local parameters per group). The model is trained on millions of realistic simulated datasets spanning continuous, binary, and count outcomes. By default, 
    
[^46]: 当鞅永不停止触发：真实预测流上的任意时点有效门控

    When the Martingale Never Stops Firing: Anytime-Valid Gating on Real Forecast Streams

    [https://arxiv.org/abs/2608.30502](https://arxiv.org/abs/2608.30502)

    该论文通过预设的案例研究，实测了当监测器在真实、非可交换的预测流上运行并与被纠正的学习器构成反馈回路时，保形检验鞅基于Ville不等式的任意时点有效误报保证是否依然成立。

    

    机器学习系统正越来越多地在运行过程中被实时纠正，而何时进行干预的决策也越来越多地被交给统计监测器来完成。任意时点有效推断承诺提供可在任何时刻据以行动的证据，这正是该场景所需要的保证，并且它正从理论走向实际部署的监测系统。保形检验鞅是实现变化检测的工具，而Ville不等式在可交换数据上为其误报概率设定了上限。然而，这一保证是有条件的：只有当被监测的数据流满足可交换性时，部署系统才能继承该保证。这一前提恰恰在这些监测器最有用武之地的场景中最难满足——即在存在相关性的数据上，以及当监测器处于会修改其读取分数的学习器的反馈回路之中。而且，这一前提在实践中很少被测量。我们在一个预先设定的案例研究中对其进行了测量：在该研究中，这样的监测器对一个卡尔曼适配器的在线更新进行门控，该适配器用于在五个（预测数据集上）纠正冻结的时间序列基础模型……

    arXiv:2608.30502v1 Announce Type: new  Abstract: Machine learning systems are increasingly corrected while they run, and the decision of when to intervene is increasingly delegated to statistical monitors. Anytime-valid inference promises evidence that can be acted on at any moment, exactly the guarantee this setting needs, and it is moving from theory into deployed monitoring. Conformal test martingales are the change-detection instrument, and Ville's inequality caps their false-alarm probability on exchangeable data. The guarantee is conditional. A deployment inherits it only if the stream it monitors behaves exchangeably. The premise is hardest to satisfy where these monitors are most useful, on dependent data and inside loops where the monitor modifies the learner whose scores it reads. It is also rarely measured. We measure it in a pre-specified case study, where such a monitor gates the online updates of a Kalman adapter correcting frozen time-series foundation models on five for
    
[^47]: 划分路径核：树集成的一种统一表示

    Kernel of Partition Paths: A Unified Representation for Tree Ensembles

    [https://arxiv.org/abs/2606.18853](https://arxiv.org/abs/2606.18853)

    本文提出划分路径核（KPP），通过沿根到叶路径加权缩放节点指示器，使嵌入输入间的欧氏距离平方对应于叶节点间树路径的归一化加权长度，从而在单一节点索引表示下统一了树集成的预测、精确加性归因、确定性Lipschitz鲁棒半径和一致Rademacher风险界四大支柱。

    

    近期的一系列工作将单个决策树重新表述为与其分裂节点相关联的工程特征上的线性模型，为预言机不等式和特征重要性的重新解释开辟了途径；而规则集成方法早已将树节点的指示器用作稀疏线性模型的特征。本文研究了这些节点指示器在沿根到叶路径进行加权后所承载的几何结构。KPP（划分路径核）通过路径权重对每个节点的指示器进行缩放，使得两个嵌入输入之间的欧氏距离平方等于它们叶节点之间树路径的归一化加权长度。KPP在一个单一的节点索引表示（其Gram矩阵可重构该路径度量）之下统一了四大支柱：预测、精确的加性归因、KPP度量下确定性的Lipschitz鲁棒半径，以及固定拟合、诚实拟合或交叉拟合条件下用于回归与分类的一致Rademacher风险界。

    arXiv:2606.18853v4 Announce Type: replace-cross  Abstract: A recent line of work has reframed individual decision trees as linear models on engineered features associated with their splits, opening routes for oracle inequalities and feature-importance reinterpretation, and rule ensembles have long used the indicators of tree nodes as features of sparse linear models. The present paper studies the geometry that these node indicators carry once they are weighted along root-to-leaf paths. KPP scales the indicator of each node by a path weight, so that the squared Euclidean distance between two embedded inputs is the normalised weighted length of the tree paths between their leaves. KPP unifies four pillars under a single node-indexed representation whose Gram matrix reconstructs this path metric: prediction, exact additive attribution, deterministic Lipschitz robust radius in the KPP metric, and uniform Rademacher risk bounds for regression and classification under fixed, honest, or cross
    
[^48]: 自适应共形推断中的相似性权重：在调优步长并匹配秩之后还剩下什么

    Similarity Weights in Adaptive Conformal Inference: What Remains after Tuning the Step and Matching the Rank

    [https://arxiv.org/abs/2606.15950](https://arxiv.org/abs/2606.15950)

    本研究通过在独立数据上分别调优步长、匹配秩并设置1%实质性增益阈值的严格对照实验，发现相似性加权共形方法相对于自适应共形推断（ACI）的增益在排除步长、秩和近因性等因素后基本消失，在公开数据上未能证明其优于ACI。

    

    相似性加权共形方法在单一共同步长下相对于自适应共形推断（ACI）的增益可能来自步长、秩或近因性。我们在各自独立的数据上分别调优每种方法的步长，匹配秩，并将区间得分与ACI进行比较（预设1%为实质性增益阈值）。在采用早期结果之后的有限样本秩下，谱权重在三个决定性模拟中的得分分别高出1.53%、1.13%和1.16%。在三项预先计划的分析中，八种设计下的全部24个区间均排除了1%或以上的增益；一项基于标签的预先计划检查未能在模拟3中排除该增益。事后分析中，采用得分选择的带宽且两种方法均使用普通秩时，得到1.15%（模拟2）和0.90%（模拟3）的增益。在全新数据上，模拟2的增益未能通过我们针对覆盖均匀性变差的防护检验；模拟3的增益为0.90%，在另一个样本中为0.62%。在21个公开时间序列上，谱权重未被证明优于ACI。

    arXiv:2606.15950v4 Announce Type: replace-cross  Abstract: A gain of a similarity-weighted conformal method over adaptive conformal inference (ACI) at one common step can come from the step, the rank or recency. We tune each method's step on separate data, match the rank, and compare interval scores with ACI (1% preset as material). For spectral weights the score was 1.53%, 1.13% and 1.16% higher in the three deciding simulations, under a finite-sample rank adopted after earlier results. In three planned analyses, all 24 intervals in eight designs exclude a gain of 1% or more; a planned label-based check does not exclude one in Simulation 3. Post hoc, the plain rank for both methods with a score-chosen bandwidth gave gains of 1.15% (Simulation 2) and 0.90% (Simulation 3). On fresh data the Simulation 2 gain failed our guard against less even coverage; the Simulation 3 gain was 0.90%, and 0.62% in a further sample. On 21 public series spectral weights were not shown to beat ACI. Our fin
    
[^49]: 一次拟合CATE：无需样本分割的模型辅助随机化检验

    Fit CATE Once: Model-Assisted Randomization Tests Without Sample Splitting

    [https://arxiv.org/abs/2605.09116](https://arxiv.org/abs/2605.09116)

    该论文提出了一种无需样本分割的模型辅助随机化检验方法，通过从残差化结果的协方差结构中估计无符号CATE，成功结合了随机化检验的有效推断能力与灵活处理效应模型捕捉效应异质性的能力。

    

    随机化检验和灵活的处理效应模型为分析随机化面板实验数据提供了互补的优势：前者在已知分配机制下提供有效推断，而后者能够捕捉效应异质性的复杂模式。我们开发了无需样本分割即可结合这两种优势的模型辅助随机化检验。其关键思想是从残差化结果变量的协方差结构中估计无符号版本的条件下平均处理效应（CATE），同时将实际实现的分配留给随机化推断。我们为所提出的无符号CATE估计量建立了识别性和一致性，并为CATE辅助随机化检验建立了有效性。在交错采用、平行组和交叉设计下的合成数据实验表明，所提出的CATE辅助随机化检验能够控制第一类错误并实现……

    arXiv:2605.09116v2 Announce Type: replace-cross  Abstract: Randomization tests and flexible treatment-effect models offer complementary strengths for analyzing data from randomized panel experiments: the former provide valid inference under the known assignment mechanism, while the latter can capture complex patterns of effect heterogeneity. We develop model-assisted randomization tests that combine these strengths without sample splitting. The key idea is to estimate an unsigned version of the conditional average treatment effect (CATE) from the covariance structure of residualized outcomes, while leaving the realized assignments for randomization inference. We establish identification and consistency for the proposed unsigned CATE estimators, as well as validity for the CATE-assisted randomization tests. Synthetic data experiments under staggered-adoption, parallel-group, and crossover designs show that the proposed CATE-assisted randomization test controls Type I error and achieves 
    
[^50]: 离散因果表征学习

    Discrete Causal Representation Learning

    [https://arxiv.org/abs/2603.25017](https://arxiv.org/abs/2603.25017)

    本文提出离散因果表征学习（DCRL）框架，将稀疏测量图与离散潜在变量的有向无环图相结合，在允许潜在变量相互作用及多种数据类型的情况下，实现了测量图和联合潜在分布在潜在坐标置换意义下的可识别性，并能从联合潜在轮廓中解耦出单个潜在变量。

    

    因果表征学习旨在从复杂观测数据中揭示潜在变量及其因果关系。我们提出了离散因果表征学习，这是一个将稀疏测量图与离散潜在变量之间的有向无环图相结合的框架。DCRL 适用于连续型、计数型和二值型观测数据，并允许潜在变量之间存在相互作用。我们首先确立了在何种条件下，单一观测分布即可区分联合潜在轮廓并确定其概率。随后，我们展示了如何从这些联合轮廓中解耦出单个潜在变量，即使每个测量都依赖于多个变量。由此，我们实现了测量图与联合潜在分布在潜在坐标置换意义下的一般性可识别性。在马尔可夫性和忠实性假设下，恢复出的潜在分布决定了马尔可夫（等价类）（原文摘要在此处截断）。

    arXiv:2603.25017v2 Announce Type: replace-cross  Abstract: Causal representation learning seeks to uncover latent variables and their causal relationships from complex observations. We develop discrete causal representation learning (DCRL), a framework that combines a sparse measurement graph with a directed acyclic graph among discrete latent variables. DCRL accommodates continuous, count, and binary observations and allows interactions among latent variables. We first establish conditions under which a single observational distribution distinguishes joint latent profiles and determines their probabilities. We then show how to disentangle the individual latent variables from these profiles, even when every measurement depends on several variables. This yields generic identification of the measurement graph and joint latent distribution up to a common permutation of latent coordinates. Under the Markov and faithfulness assumptions, the recovered latent distribution determines the Marko
    
[^51]: 通过流ODE中基于朗之万的速度与初始化估计实现随机插值采样

    Sampling via Stochastic Interpolants by Langevin-based Velocity and Initialization Estimation in Flow ODEs

    [https://arxiv.org/abs/2601.08527](https://arxiv.org/abs/2601.08527)

    本文提出一种基于线性随机插值概率流ODE的采样新方法，利用朗之万采样器进行中间时刻初始化和速度场稳健估计，实现了从非归一化玻尔兹曼密度的高效采样，并提供了理论收敛保证。

    

    我们提出了一种从非归一化玻尔兹曼密度中进行采样的新方法，该方法基于由线性随机插值推导出的概率流常微分方程（ODE）。为了实现ODE流的高效模拟，我们使用了一系列朗之万采样器。具体而言，这些朗之万采样器被用于 生成中间时刻插值分布的样本，以及 从这些中间时刻出发，构建控制概率流ODE的速度场的稳健估计器。在理论方面，我们为两个朗之万组件提供了收敛性保证，并为概率流ODE建立了非渐近收敛速率。大量数值实验表明，所提出的方法在多种维度下具有挑战性的多峰分布上具有高效性，并且在贝叶斯推断任务中也表现出有效性。

    arXiv:2601.08527v4 Announce Type: replace-cross  Abstract: We propose a novel method for sampling from unnormalized Boltzmann densities based on a probability flow ordinary differential equation (ODE) derived from linear stochastic interpolants. To enable efficient simulation of the ODE flow, a sequence of Langevin samplers is used. Specifically, these Langevin samplers are employed (i) to generate samples from the interpolant distribution at intermediate times and (ii) to construct, starting from these intermediate times, a robust estimator of the velocity field governing the probability flow ODE. Theoretically, we provide convergence guarantees for both Langevin components, and establish a non-asymptotic convergence rate for the probability flow ODE. Extensive numerical experiments demonstrate the efficiency of the proposed method on challenging multimodal distributions across a range of dimensions, as well as its effectiveness in Bayesian inference tasks.
    
[^52]: BalLOT：基于最优传输的平衡 $k$-means 聚类

    BalLOT: Balanced $k$-means clustering with optimal transport

    [https://arxiv.org/abs/2512.05926](https://arxiv.org/abs/2512.05926)

    提出 BalLOT 算法，将最优传输融入交替最小化框架以求解平衡 $k$-means 聚类，并从理论上证明了其整值耦合性质与植入聚类恢复保证，数值实验验证了其快速有效性。

    

    我们研究平衡 $k$-means 聚类这一基本问题。特别地，我们提出了一种名为 BalLOT 的方法，它将最优传输引入交替最小化框架，并证明该方法能为该问题提供快速而有效的解决方案。我们通过若干理论保证和多种数值实验来确立这一点。在理论方面，我们首先证明对于一般数据，BalLOT 在每一步都会产生整值耦合。接着，我们进行了损失景观分析，为随机球模型下植入聚类的精确恢复和部分恢复提供理论保证。我们还提出了能够在一步内实现植入聚类恢复的初始化方案。最后，我们给出了验证上述理论结果的数值实验。

    arXiv:2512.05926v2 Announce Type: replace  Abstract: We consider the fundamental problem of balanced $k$-means clustering. In particular, we introduce an optimal transport approach to alternating minimization called BalLOT, and we show that it delivers a fast and effective solution to this problem. We establish this with several theoretical guarantees and a variety of numerical experiments. On the theory front, we first prove that for generic data, BalLOT produces integral couplings at each step. Next, we perform a landscape analysis to provide theoretical guarantees for both exact and partial recoveries of planted clusters under the stochastic ball model. We also propose initialization schemes that achieve one-step recovery of planted clusters. To conclude, we present numerical experiments that corroborate our theoretical results.
    
[^53]: 双模三向不对称相异性的多维尺度分析：寻找原型轮廓与聚类

    Multidimensional scaling of two-mode three-way asymmetric dissimilarities: finding archetypal profiles and clustering

    [https://arxiv.org/abs/2511.15813](https://arxiv.org/abs/2511.15813)

    本文将h-plot方法扩展至三向（含对称与不对称）邻近数据，提出一种基于特征向量解析解的多维尺度分析新方法，能够从三向不对称相异性数据中提取原型轮廓并实现聚类。

    

    多维尺度分析可以可视化对象之间的相异性并降低数据维度。虽然已有许多方法用于处理对称的邻近数据，但不对称的、尤其是三向邻近数据（用于捕捉跨多个场合的关系）仍然研究不足。h-plot方法通过将相异性嵌入欧几里得空间，能够分析不对称和非自反的关系，从而可以进一步应用原型分析等技术来识别具有代表性的极端轮廓。然而，目前尚无现有方法能够从三向不对称邻近数据中提取原型轮廓。这项工作将h-plot方法扩展到三向邻近数据，涵盖对称与不对称、条件与非条件框架。所提出的方法具有多项优势：通过统一的欧几里得表示实现直观的可解释性；基于特征向量的显式解析解，避免了局部极小值问题……

    arXiv:2511.15813v2 Announce Type: replace-cross  Abstract: Multidimensional scaling visualizes dissimilarities among objects and reduces data dimensionality. While many methods address symmetric proximity data, asymmetric and especially three-way proximity data (capturing relationships across multiple occasions) remain underexplored. The h-plot enables the analysis of asymmetric and non-reflexive relationships by embedding dissimilarities in a Euclidean space, allowing further techniques like archetypoid analysis to identify representative extreme profiles. However, no existing methods extract archetypal profiles from three-way asymmetric proximity data. This work extends the h-plot methodology to three-way proximity data under both symmetric and asymmetric, conditional and unconditional frameworks. The proposed approach offers several advantages: intuitive interpretability through a unified Euclidean representation; an explicit, eigenvector-based analytical solution free from local mi
    
[^54]: 重新审视熵正则化：自适应系数释放其在LLM强化学习中的潜力

    Revisiting Entropy Regularization: Adaptive Coefficient Unlocks Its Potential for LLM Reinforcement Learning

    [https://arxiv.org/abs/2510.10959](https://arxiv.org/abs/2510.10959)

    本文提出自适应熵正则化框架，通过动态调整熵系数维持策略熵在适度范围内，有效解决了RLVR训练中的熵坍缩问题，释放了熵正则化在大语言模型强化学习中的真正潜力。

    

    推理能力已成为大语言模型（LLM）的一项关键能力，而可验证奖励强化学习（RLVR）已成为提升该能力的重要范式。然而，RLVR训练常常面临策略熵坍缩问题，即策略变得过度确定性，阻碍了探索并限制了推理性能。虽然熵正则化是一种常见的补救措施，但其有效性对固定系数高度敏感，使其在不同任务和模型上的表现不稳定。在本工作中，我们重新审视了RLVR中的熵正则化，并论证其潜力在很大程度上被低估了。我们的分析表明：（i）不同难度的任务需要不同的探索强度，（ii）平衡的探索可能需要将策略熵维持在低于其初始水平的适中范围内。因此，我们提出了自适应熵正则化——一个动态调整的框架

    arXiv:2510.10959v4 Announce Type: replace-cross  Abstract: Reasoning ability has become a defining capability of Large Language Models (LLMs), with Reinforcement Learning with Verifiable Rewards (RLVR) emerging as a key paradigm to enhance it. However, RLVR training often suffers from policy entropy collapse, where the policy becomes overly deterministic, hindering exploration and limiting reasoning performance. While entropy regularization is a common remedy, its effectiveness is highly sensitive to the fixed coefficient, making it unstable across tasks and models. In this work, we revisit entropy regularization in RLVR and argue that its potential has been largely underestimated. Our analysis shows that (i) tasks of varying difficulty demand distinct exploration intensities, and (ii) balanced exploration may require the policy entropy to be maintained within a moderate range below its initial level. Therefore, we propose Adaptive Entropy Regularization (AER)--a framework that dynamic
    
[^55]: 知情非对称Actor-Critic：利用超越全状态访问的特权信号

    Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access

    [https://arxiv.org/abs/2509.26000](https://arxiv.org/abs/2509.26000)

    该论文提出知情非对称actor-critic框架，使critic可以以任意状态相关特权信号为条件且策略梯度估计保持无偏，并进一步提出训练前和训练后两种信息量准则来挑选最具价值的特权信号。

    

    非对称强化学习利用训练期间可获得的特权信息来改善部分可观测条件下的学习。现有的非对称actor-critic方法通常假设在训练期间能够访问完整的环境状态来作为critic的条件输入，这在实践中往往是不现实的。我们提出了知情非对称actor-critic框架，允许critic以任意与状态相关的特权信号作为条件，并证明任何此类信号都能产生无偏的策略梯度估计。这大大扩展了可容许的特权信息的范围，同时也引出了如何为学习选择最具信息量的信号这一新问题。为此，我们提出了两个新颖的信息量准则：一是可在训练前应用的基于依赖性的检验，二是可在事后应用的基于价值预测改进的检验。在部分可观测基准上的实验……（原文摘要在此截断）

    arXiv:2509.26000v4 Announce Type: replace  Abstract: Asymmetric reinforcement learning leverages privileged information available during training to improve learning under partial observability. Existing asymmetric actor-critic methods typically assume access to the full environment state to condition the critic during training, which is often unrealistic in practice. We introduce the informed asymmetric actor-critic framework that allows the critic to be conditioned on arbitrary state-dependent privileged signals, and show that any such signal yields unbiased policy gradient estimates. This substantially expands the set of admissible privileged information and raises the problem of selecting the most informative signals for learning. To this end, we propose two novel informativeness criteria: a dependence-based test that can be applied prior to training, and a test based on improvements in value prediction that can be applied post hoc. Experiments on partially observable benchmarks an
    
[^56]: 通过改进的范数界与多数投票方案对带限函数的同步置信区域进行去随机化

    Derandomizing Simultaneous Confidence Regions for Band-Limited Functions by Improved Norm Bounds and Majority-Voting Schemes

    [https://arxiv.org/abs/2506.17764](https://arxiv.org/abs/2506.17764)

    本文通过收紧核范数界并采用多数投票聚合随机子样本的置信集，改进了带限函数同步置信区域的构建方法，在保持同步覆盖保证的同时提升了稳定性并缩小了置信区域规模。

    

    带限函数是系统理论与信号处理中广泛使用的基本对象。本文通过在Paley-Wiener再生核希尔伯特空间中进行研究，改进了一种近期提出的非参数、非渐近方法，用于从带噪声的输入输出测量数据中构建带限函数的同步置信区域。核范数界得到了收紧：对于小样本采用均匀随机化的Hoeffding不等式，对于较大样本则采用经验Bernstein界。我们推导出一个近似阈值，该阈值基于样本量大小和输入的信息含量，用于决定应采用哪种界。最后，我们应用多数投票方法来聚合来自随机子样本的置信集，从而同时改善了稳定性和区域大小。我们证明了即使是逐输入聚合的区间也能保持其同步覆盖保证。这些改进还通过数值实验得到了验证。

    arXiv:2506.17764v3 Announce Type: replace-cross  Abstract: Band-limited functions are fundamental objects that are widely used in systems theory and signal processing. In this paper we refine a recent nonparametric, nonasymptotic method for constructing simultaneous confidence regions for band-limited functions from noisy input-output measurements, by working in a Paley-Wiener reproducing kernel Hilbert space. Kernel norm bounds are tightened using a uniformly-randomized Hoeffding's inequality for small samples and an empirical Bernstein bound for larger ones. We derive an approximate threshold, based on the sample size and how informative the inputs are, that governs which bound to deploy. Finally, we apply majority voting to aggregate confidence sets from random subsamples, improving both stability and region size. We prove that even per-input aggregated intervals retain their simultaneous coverage guarantee. These refinements are also validated through numerical experiments.
    
[^57]: 当Transformer遇上上下文学习：一个通用逼近理论

    Transformers Meet In-Context Learning: A Universal Approximation Theory

    [https://arxiv.org/abs/2506.05200](https://arxiv.org/abs/2506.05200)

    本文提出一个通用逼近理论，证明单个Transformer仅凭少量带噪声的上下文示例，就能在一般函数类中的任意任务上实现趋近于零的预测风险，且该保证不再受被模仿优化算法有效性的限制，超越了线性回归等凸任务的范围。

    

    大型语言模型具备上下文学习能力，即能够在测试时利用少量输入-输出示例执行新任务，而无需参数更新。我们发展了一种通用逼近理论，以阐明Transformer如何实现上下文学习。对于一个一般的函数类——其中每个函数代表一个不同的统计学习任务——我们证明单个Transformer可以利用少量带噪声的上下文示例，在该类中的任何任务上实现趋近于零的预测风险，而无需进一步的权重更新。与先前将Transformer视为优化算法（如梯度下降）近似器的研究不同，我们将Barron的通用函数逼近理论与算法近似器的观点相结合。我们的方法所得到的逼近保证不受被模仿算法有效性的约束，将适用范围扩展到线性回归等凸任务之外。

    arXiv:2506.05200v3 Announce Type: replace  Abstract: Large language models are capable of in-context learning, the ability to perform new tasks at test time using a handful of input-output examples, without parameter updates. We develop a universal approximation theory to elucidate how transformers enable in-context learning. For a general function class --- in which each function represents a distinct statistical learning task --- we show that a single transformer can use a few noisy in-context examples to achieve vanishingly small prediction risk on any task in the class, without further weight updates. Unlike prior work that frames transformers as approximators of optimization algorithms (e.g., gradient descent), we integrate Barron's universal function approximation theory with the algorithm approximator viewpoint. Our approach yields approximation guarantees that are not constrained by the effectiveness of the mimicked algorithms, extending beyond convex tasks like linear regressi
    
[^58]: 基于不变性原则统一因果表征学习

    Unifying Causal Representation Learning with the Invariance Principle

    [https://arxiv.org/abs/2409.02772](https://arxiv.org/abs/2409.02772)

    该论文发现许多因果表征学习方法实际上是依靠与数据固有对称性对齐的不变性原则（而非Pearl因果层级的严格对应）来实现因果变量识别，并据此将众多现有方法统一到单一框架中。

    

    因果表征学习（CRL）旨在从高维观测中恢复潜在因果变量，以解决因果下游任务，例如预测新干预的效果或实现更鲁棒的分类。目前已发展出大量方法，每种方法都针对精心设计的问题设定，从而产生不同类型的可识别性。这些不同的设定被广泛认为很重要，因为它们通常与Pearl因果层级的不同层级相关联，尽管这种对应关系并不总是精确的。这项工作表明，许多因果表征学习方法并非严格遵循这一层级映射，而是在方法论上将它们的表征与数据固有的对称性对齐。因果变量的识别由不一定是因果性的不变性原则所引导。这一结果使我们能够在单一方法中统一许多现有方法。

    arXiv:2409.02772v3 Announce Type: replace  Abstract: Causal representation learning (CRL) aims at recovering latent causal variables from high-dimensional observations to solve causal downstream tasks, such as predicting the effect of new interventions or more robust classification. A plethora of methods have been developed, each tackling carefully crafted problem settings that lead to different types of identifiability. These different settings are widely assumed to be important because they are often linked to different rungs of Pearl's causal hierarchy, even though this correspondence is not always exact. This work shows that instead of strictly conforming to this hierarchical mapping, many causal representation learning approaches methodologically align their representations with inherent data symmetries. Identification of causal variables is guided by invariance principles that are not necessarily causal. This result allows us to unify many existing approaches in a single method t
    
[^59]: 《低秩适应的表达能力》

    The Expressive Power of Low-Rank Adaptation. (arXiv:2310.17513v1 [cs.LG])

    [http://arxiv.org/abs/2310.17513](http://arxiv.org/abs/2310.17513)

    本文分析了低秩适应（LoRA）的表达能力，证明了对于全连接神经网络，当LoRA-rank≥（f的宽度）×（目标模型的深度/ f的深度）时，LoRA可以使任何模型f准确表示任何较小的目标模型f。对于Transformer网络，通过rank-（嵌入大小/ 2）的LoRA适配器可以使任何模型适应于相同大小的目标模型。

    

    低秩适应（LoRA）是一种参数高效的微调方法，利用矩阵的低秩适应性，在微调预训练模型（如大型语言模型和扩散模型）中得到了广泛应用。尽管在实践中取得了巨大成功，但是LoRA的理论基础在很大程度上尚未得到探索。本文通过从理论角度分析LoRA的表达能力，首次尝试弥合这一差距。我们证明了对于全连接神经网络，如果LoRA-rank≥（f的宽度）×（目标模型的深度/ f的深度），则LoRA可以使任何模型f准确表示任何较小的目标模型f。当LoRA-rank低于阈值时，我们还量化了逼近误差。对于Transformer网络，我们证明任何模型可以通过rank-（嵌入大小/ 2）的LoRA适配器适应于相同大小的目标模型。

    Low-Rank Adaptation (LoRA), a parameter-efficient fine-tuning method that leverages low-rank adaptation of weight matrices, has emerged as a prevalent technique for fine-tuning pre-trained models such as large language models and diffusion models. Despite its huge success in practice, the theoretical underpinnings of LoRA have largely remained unexplored. This paper takes the first step to bridge this gap by theoretically analyzing the expressive power of LoRA. We prove that, for fully connected neural networks, LoRA can adapt any model $f$ to accurately represent any smaller target model $\overline{f}$ if LoRA-rank $\geq(\text{width of }f) \times \frac{\text{depth of }\overline{f}}{\text{depth of }f}$. We also quantify the approximation error when LoRA-rank is lower than the threshold. For Transformer networks, we show any model can be adapted to a target model of the same size with rank-$(\frac{\text{embedding size}}{2})$ LoRA adapters.
    
[^60]: 乐观的近端策略优化在线性马尔可夫决策过程中的理论分析

    A Theoretical Analysis of Optimistic Proximal Policy Optimization in Linear Markov Decision Processes. (arXiv:2305.08841v1 [cs.LG])

    [http://arxiv.org/abs/2305.08841](http://arxiv.org/abs/2305.08841)

    本文提出了一种乐观的近端策略优化算法，用于解决带有全信息反馈的周期性对抗性线性MDP，在随机线性MDP和带有全信息的敌对线性MDP中，达到了最先进的后悔边界，并具有新颖的多批次更新机制。

    

    近端策略优化（PPO）算法是强化学习领域中最成功的方法之一。尽管PPO很成功，但是对于PPO及其乐观变种是否能有效解决线性马尔可夫决策过程(MDPs)的理论理解仍不足。为了填补这一空白，我们提出了一种乐观的近端策略优化算法，用于带有全信息反馈的周期敌对线性MDP，并为其建立了一个$\tilde{\mathcal{O}}(d^{3/4}H^2K^{3/4})$的后悔值。其中$d$是线性MDPs的环境维数，$H$是每个周期的长度，$K$是周期数。与现有的基于策略的算法相比，在随机线性MDP和带有全信息的敌对线性MDP中，我们实现了当今最先进的后悔边界。此外，我们的算法设计具有新颖的多批次更新机制。

    The proximal policy optimization (PPO) algorithm stands as one of the most prosperous methods in the field of reinforcement learning (RL). Despite its success, the theoretical understanding of PPO remains deficient. Specifically, it is unclear whether PPO or its optimistic variants can effectively solve linear Markov decision processes (MDPs), which are arguably the simplest models in RL with function approximation. To bridge this gap, we propose an optimistic variant of PPO for episodic adversarial linear MDPs with full-information feedback, and establish a $\tilde{\mathcal{O}}(d^{3/4}H^2K^{3/4})$ regret for it. Here $d$ is the ambient dimension of linear MDPs, $H$ is the length of each episode, and $K$ is the number of episodes. Compared with existing policy-based algorithms, we achieve the state-of-the-art regret bound in both stochastic linear MDPs and adversarial linear MDPs with full information. Additionally, our algorithm design features a novel multi-batched updating mechanism
    

