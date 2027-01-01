# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [High-dimensional Bayesian Inversion with Black-box Simulators](https://arxiv.org/abs/2612.51164) | 该论文提出一种将黑箱变分推断（BBVI）与深度生成先验相结合的模块化方法，通过新颖的梯度校正项和采样策略将梯度误差降低几个数量级，从而实现基于黑箱模拟器的高效准确的高维贝叶斯反演。 |
| [^2] | [When Features Need Supervision: Optimal Community Recovery via Adaptive Data Fusion under Unknown Sub-Gaussian Noise](https://arxiv.org/abs/2612.51147) | 该论文首次在未知次高斯噪声下建立了社区恢复的“监督屏障”，证明仅靠特征无法完成社区识别，并提出自适应数据融合方法，在噪声尾部未知、无法预先校准特征与标签/网络相对可靠性的情况下实现最优社区恢复。 |
| [^3] | [Circular Topological Transforms: Geometric Chirality with Completeness](https://arxiv.org/abs/2612.51048) | 本文提出循环拓扑变换（CIRCUiT），将持续同调变换等单射方向变换转化为同时具备SE(n)-完备性与手性感知性的几何表示方法。 |
| [^4] | [Learning While Preserving Old Predictions](https://arxiv.org/abs/2612.50977) | 该论文在相同权重位移下比较不同的权重更新空间对保留旧样本预测的影响，发现仅替换一个受保护样本就可能在数千次比较中反转最优更新空间的排序，并提供了理论界与数值检验方法来识别这些持续反转。 |
| [^5] | [Non-Identifiability of Volatility and Stochasticity: Implications for Exploration and Its Interpretation](https://arxiv.org/abs/2612.50958) | 该论文揭示在非平稳赌博机问题中，奖励变化性在波动性与随机性之间的分解方式不可唯一辨识，而这一选择会改变后验的不确定性程度，进而显著影响汤普森采样与UCB等算法的探索行为及其解释。 |
| [^6] | [Few-Shot Causal Effect Estimation for New Continuous Treatments via Foundation Model Embeddings](https://arxiv.org/abs/2612.50951) | 该论文提出将每种处理类型视为一个任务，利用预训练基础模型对多模态属性的嵌入表示，并从多个相关数据集中借鉴信息，实现对新出现的稀疏观测连续处理的少样本暴露-反应函数估计。 |
| [^7] | [Regular-to-Singular Transfer of Statistical Models: Which Statistics Should a Frozen Network Receive?](https://arxiv.org/abs/2612.50934) | 该论文提出“正则到奇异迁移”框架，证明由源模型变异性与接收特征敏感性构造的少量汇总统计量在更新冻结网络时具有最优的最坏情况超额损失，并为单调非线性解码器情形给出实现指定预测的最小范数编辑方法。 |
| [^8] | [Adaptive Experimental Design for Efficient Treatment Effect Estimation with Automatic Neyman Error Minimization and Covariate Balancing via Riesz Regression](https://arxiv.org/abs/2612.50778) | 本研究提出一种基于Riesz回归的自适应实验设计方法，利用其对偶的协变量平衡性质改进Neyman分配策略，从而减少条件方差估计误差对处理分配的影响，实现更高效的平均处理效应估计。 |
| [^9] | [Which Response Should We Label? Evaluating Best-of-$N$ Across Generation Budgets](https://arxiv.org/abs/2612.50684) | 该论文提出一种基于排名获胜概率的主动验证策略，通过固定验证概率并重加权标签，将准确估计整条 Best-of-N 准确率曲线所需的人工标注量从候选池规模的线性级降至对数级，并给出了匹配的理论下界和达到最优率的 Best-of-k 混合选择规则。 |
| [^10] | [Low-Dimensional Embeddings for Gaussian Scale-Mixture Kernels on Manifolds](https://arxiv.org/abs/2612.50511) | 该论文证明了在正可达半径的紧致子流形上保持高斯尺度混合核距离所需的随机傅里叶特征数量仅由内在维度、核尺度下的流形体积和混合测度尾部决定，与环境维度和点数无关，并对高斯核给出了紧致不可改进的 $O(\varepsilon^{-2}d)$ 特征数上界。 |
| [^11] | [More Steps Do Not Help: Overcoming Sampling Bias in Time-Series Diffusion Models](https://arxiv.org/abs/2612.50395) | 该论文发现时间序列扩散模型的采样偏差源于采样状态偏离统计特性已知的加噪训练数据，并提出前向边缘校准（FMC/FMC+）方法，在不需重新训练或额外网络评估的情况下将 Context-FID 显著降低59%至74%。 |
| [^12] | [The Price of Switching and Adaptation in Sequential Predictive Audits](https://arxiv.org/abs/2612.50299) | 本文量化了序贯预测审计中在免费与付费预测器之间切换的检测延迟代价，证明免费预测器间的切换代价为平方根级而付费预测器间的切换为线性级，并给出了匹配的延迟界、随机化的必要性条件以及最小目标增益对适应代价的控制作用。 |
| [^13] | [Cross-modal drifting](https://arxiv.org/abs/2612.50266) | 提出跨模态漂移（CMD）框架，通过邻近源观测的成对目标按源空间距离加权构建条件目标代理来训练生成器，在生物基准上取得最低平均能量分数，且推理时仅需单次网络评估、无需邻域检索。 |
| [^14] | [Gaussian approximation for covariance-mixture posteriors](https://arxiv.org/abs/2612.50244) | 该论文提出一个谱比率判据，精确刻画了协方差混合后验的高斯近似（矩匹配与Kass--Steffey近似）的精度：比率为零时误差消失，有界时误差由均值与协方差得分主导，发散时后验与任何高斯分布分离，并据此为二次可信区域推导了分位数校正。 |
| [^15] | [How Much Is Left to Learn? Predicting Model Accuracy Beyond the Learning Curve](https://arxiv.org/abs/2612.50236) | 该论文提出从小规模试验样本估计预测模型在更长历史或更多观测下的精度提升空间，通过岭回归偏差外推的稳定性指数、条件二阶矩估计以及“难度相等孪生”方法，实现了对线性和非线性学习器学习曲面的可靠预测。 |
| [^16] | [$\mu$AP: Feature Learning with Standard Attention in the Infinite-Width Limit](https://arxiv.org/abs/2612.50218) | 该论文提出广义最大特征学习原理（μAP），突破了μP中1/n注意力缩放的限制，使得Transformer在无限宽度极限下也能采用标准的1/√n注意力缩放实现有效的特征学习。 |
| [^17] | [Ridge Canonical Correlation Analysis in High Dimensions: Optimality and Tuning](https://arxiv.org/abs/2612.50207) | 本文在高维渐近框架下精确刻画了岭典型相关分析的极限平方总体相关性，给出了其非零的谱分离判据，并推导出达到渐近贝叶斯与极小最优界的最优惩罚参数选择方法。 |
| [^18] | [A Foundation Model for Two-Sample Testing](https://arxiv.org/abs/2612.50175) | 本文提出了基于合成数据预训练的双样本检验基础模型TWINS，它无需在新数据上重新训练即可利用全部样本进行高功效检验、在有限样本中控制第一类错误，并在拒绝原假设后揭示分布差异的类型。 |
| [^19] | [Semi-Supervised Policy Learning with Surrogate Outcomes](https://arxiv.org/abs/2612.49978) | 该论文证明在随机实验中，利用人人可观测的替代结果数据可以在不提升主结果条件平均处理效应估计精度的前提下大幅减少策略学习所需的标签验证量，并提出预测驱动的离线策略学习方法来实现这一节省。 |
| [^20] | [Understanding Generalization and Memorization in Diffusion Models through Feature Learning](https://arxiv.org/abs/2612.49947) | 本文通过分析softmax网络在去噪得分匹配训练下的动力学，揭示了扩散模型经历从泛化到记忆的转变，该转变包含两个性质截然不同的特征学习阶段，其中第一阶段出现“特征凝聚”现象，即所有特征向量向高斯均值方向集中。 |
| [^21] | [Geometric Transfer Beyond a Common Feature Space: Statistical Estimation under Heterogeneous Federated Domain Generalization](https://arxiv.org/abs/2612.49904) | 该论文提出了ARC距离度量与HFDG-GLMMs联邦算法，在数据本地化且特征空间与分布均异构的新设定下，首次将领域异构性本身作为统计泛化的依据，实现对未见领域的模型估计与泛化。 |
| [^22] | [The Euclidean distance degree of lightning self-attention](https://arxiv.org/abs/2612.49834) | 本文利用复代数几何方法首次解析地计算了标量秩一权重闪电自注意力层决策边界在任意 token 数和嵌入维度下的欧几里得距离度，其结果与已有数值计算完全吻合。 |
| [^23] | [Online Learning with Semiparametric Stochastic Approximation](https://arxiv.org/abs/2612.49820) | 提出了一种基于零填充方案的半参数随机梯度下降（Semi-SGD）算法，在筛维度随时间增长的在线半参数估计中，建立了预测风险界、光滑泛函的渐近正态性，并通过在线乘子自助法构造了渐近有效的置信区间。 |
| [^24] | [Replay Boosting: Learning to Update Forecasts under Shared Shocks](https://arxiv.org/abs/2612.49791) | 该论文提出“回放提升”方法，通过掩蔽历史结果学习协方差滤波器的误差并将其与表格基础模型结合，在共同冲击下的预测更新任务中相比TabICLv2和TabPFN-3.5分别降低4.4%和3.6%的汇总归一化平方误差。 |
| [^25] | [When More Entities Are Not More Data: Shared-Surprise Regression for Noisy Cross-Sections](https://arxiv.org/abs/2612.49787) | 论文提出共享惊异回归（SSR）方法，证明了在噪声横截面数据中额外实体的价值递减（极小极大误差与有效步数 TN/(N+N*) 成反比），并通过编码器与高斯过程回归相结合，在十一国的股票评估中超越了六个竞争方法中的最强者。 |
| [^26] | [Copulas for Explainable AI -- From Scenario-Specific Sensitivity to Distribution-Based Explainability](https://arxiv.org/abs/2612.49757) | 该论文提出了一种基于Copula刻画冻结模型联合输入-输出分布的模型无关全局可解释性框架，在估计一次后即可反复执行场景特定的解释查询而无需重新调用原模型，并从理论上揭示了传统敏感性指标的不足。 |
| [^27] | [A Coupled-Graph Theory of Foundation-Model Post-Training: Composition, Self-Training, and Inference](https://arxiv.org/abs/2612.49660) | 本文提出一种耦合图理论，将后训练系统的参数、数据、激活干预和推理配置统一表示为图上的干预操作，从而对微调组合的顺序效应、自训练的分布演化和推理行为给出定量的数学刻画。 |
| [^28] | [What Top-10 Checks Miss: Calibrating Retriever Upgrades Across Context Budgets](https://arxiv.org/abs/2612.49490) | 该论文提出利用共形风险控制在查询级别校准检索器升级前后的排序选择，解决了仅在大截断处评估会遗漏较小上下文预算下相关证据丢失的问题，从而在控制风险的同时保留更多检索效用。 |
| [^29] | [Regret-Minimax Clipping under Unknown Gradient Noise](https://arxiv.org/abs/2612.49485) | 该论文建立了噪声尺度未知下一阶优化器有界坐标步长的遗憾极小极大理论，刻画了裁剪与无尺度成对响应的最优性、极小极大规则的不唯一性及不对称性障碍，并将其扩展到谱约束下推导出行预条件的极小极大规则。 |
| [^30] | [An Empirical Study of Hybrid Retrieval Gains under Conformal Filtering](https://arxiv.org/abs/2612.49484) | 该实证研究发现共形过滤会削弱甚至逆转混合检索相对密集检索的答案率优势，且这一逆转现象对校准集划分敏感，表明检索增益未必能完整传递到用户端。 |
| [^31] | [Wasserstein guarantees for DDIM with randomized score estimators](https://arxiv.org/abs/2612.49447) | 本文为采用随机化分数估计器的DDIM采样器建立了二阶Wasserstein距离保证，证明在固定维度下初始化、提前停止与离散化的联合误差对指数Euler为 $K^{-1}$ 阶、对指数Heun为 $K^{-2}$ 阶，且该理论适用于奇异和多峰的目标分布。 |
| [^32] | [Functional ANOVA Regression with a Frozen Tabular Foundation Model](https://arxiv.org/abs/2612.49434) | 本文提出利用冻结的表格基础模型 Kumo Small 构建功能性方差分析回归模型，使预测结果可直接从曲线和曲面中读取，并能提供精确的 Shapley 值及各预测变量的方差贡献解释。 |
| [^33] | [Asymptotic (in)consistency of the method of mixtures and Bayesian plug-in betting](https://arxiv.org/abs/2612.49406) | 本文证明了在标准正则条件下，混合上鞅的渐近增长率等于e-势的本性上确界，而贝叶斯代入上鞅通常无法匹配这一增长率，仅当先验密度有界（后验众数代入）或e-势函数的某些超水平集为凸（后验均值代入）时才能达到。 |
| [^34] | [Neural Measure Spaces for Bayesian Inverse Problems in Infinite Dimensions](https://arxiv.org/abs/2612.49379) | 本文提出了由神经算子生成的神经测度空间，用于逼近无穷维贝叶斯反问题中的后验概率测度，证明了其表达能力并给出了 Wasserstein 距离下的误差控制。 |
| [^35] | [A Fast Algorithm for the Most Influential Subset Selection Problem](https://arxiv.org/abs/2612.49371) | 该论文提出了贪心影响函数筛选（GIFS）算法，通过在每次迭代中仅对影响函数得分最高的少数样本重新训练模型，结合了影响函数方法的快速性与贪心方法的准确性，在保持与1-GREEDY相当精度的同时大幅提升了最具影响力子集选择问题的求解速度。 |
| [^36] | [Sufficient Conditions for the Identifiability of Exponential-Family Recognition-Parametrised Models](https://arxiv.org/abs/2612.49199) | 本文针对指数族识别参数化模型，建立了潜变量能够从多个观测中被可靠辨识的广泛充分条件，为复杂非线性模型中的统计可辨识性提供了理论保证。 |
| [^37] | [Debiasing Text Representations with Modular Latent-Space Operations](https://arxiv.org/abs/2612.48342) | 本文提出模块化潜空间操作（MLOs）流水线，通过“读取器—用户自定义操作器—渲染器”三步架构，将结构化数据上的去偏等概念性预处理操作迁移到预训练编码器的潜空间中，从而实现对文本等非结构化数据表示的去偏。 |
| [^38] | [Measuring the calibration of non-binary ratings](https://arxiv.org/abs/2612.41565) | 本文的核心贡献是证明原本为二元评分置信度校准评估开发的累积统计方法，可以扩展应用于评估非二元评分（如李克特量表和连续评分区间）的置信度校准。 |
| [^39] | [Individualized predictive uncertainty via distributional random forests](https://arxiv.org/abs/2612.19021) | 提出DRF-PI方法，无需参数分布假设和额外数据分割，利用分布随机森林为任意基础模型构建并局部校准个体化预测区间，克服传统共形方法在异质性条件下的覆盖不足与区间过宽问题。 |
| [^40] | [SDG: State-Dependent Gating at Chunk Boundaries for Linear Attention](https://arxiv.org/abs/2611.26637) | 提出SDG方法，通过在分块边界处依据记忆状态的变化计算逐元素门控，为线性注意力模型提供状态反馈的遗忘机制，同时保持块内并行计算的高效性。 |
| [^41] | [Stochastic Kernel Mode Decomposition: Information, Uncertainty, and Conditional Regime Inference](https://arxiv.org/abs/2611.16874) | 本文提出随机核模态分解的有限高斯坐标实现，并推导出精确判据以刻画当测量质量变化时固定坐标模态信息在何种条件下仍足以进行状态分类与推断。 |
| [^42] | [Minimum-Attention Optimal Control and Mean-Field Games for Score-Guided Probability Flows on $\SE$: Parabolic Score Regularization and Space-Time Regularity](https://arxiv.org/abs/2611.03278) | 本文为SE(3)上得分引导的概率流提出了受PDE约束的最优控制与平均场博弈框架，借助Brockett最小注意力正则化将得分通量正则化为具有有限Fisher信息的线性抛物型算子，并证明了密度正性、得分有界性以及最优控制的存在性。 |
| [^43] | [The Staged Pandora's Box: Reservation Indices for Cost-Aware Staged Search](https://arxiv.org/abs/2611.02722) | 该论文提出了带可收集阶段的分阶段潘多拉魔盒模型，证明了精确的覆盖看涨期权递归可为每个候选者生成保留指数，并证明当该指数超过在职者时推进指数最大的候选者是最优策略。 |
| [^44] | [Cost-Aware Stopping for Freeze-Thaw Bayesian Optimization: When Does One-Step Lookahead Suffice?](https://arxiv.org/abs/2610.42085) | 该论文为冻结-解冻贝叶斯优化提出了一种成本感知的EI停止规则，证明其期望效用不低于立即停止，并构建两步前瞻价值下界证书来识别过早停止；实验表明在高成本场景下单步前瞻通常已足够，而低成本场景下修正方法更有价值。 |
| [^45] | [Differentiable Systematic Resampling for Variational Sequential Monte Carlo](https://arxiv.org/abs/2610.12094) | 提出可微系统重采样（DSR），一种温度控制的系统重采样松弛方法，在保持其结构特性并具有可证明的指数收敛偏差的同时，实现了完全梯度流动，且计算开销远低于基于最优传输的方法。 |
| [^46] | [ToolChain-CRC: What Conformal Risk Control Does and Does Not Guarantee for Whole Agent Runs](https://arxiv.org/abs/2606.18467) | 该论文系统分析了ToolChain-CRC中基于共形风险控制的智能体完整运行门控机制的理论保证，证明了在可交换性条件下其风险上界对所有分数都相同且仅在窗口范围内一致，并指出达到风险目标既不能证明分数的优劣、也无法应对系统变化（如失败率上升而信号不变时无标签数据无法检测出问题）。 |
| [^47] | [Maximizing Rollout Informativeness under a Fixed Budget: A Submodular View of Tree Search for Tool-Use Agentic Reinforcement Learning](https://arxiv.org/abs/2605.05262) | 该论文将固定预算下的rollout信息量最大化形式化为次模优化问题，并提出基于不确定性感知上置信界（UUCB）的InfoTree树搜索框架，以提升工具使用智能体强化学习在有限预算下的训练效率。 |
| [^48] | [When Errors Can Be Beneficial: A Categorization of Imperfect Rewards for Policy Gradient](https://arxiv.org/abs/2604.25872) | 该论文从理论上对策略梯度优化中的奖励误差进行分类，揭示出不完美的代理奖励不仅可能无害，甚至可以通过防止策略停滞在真实奖励平庸的输出附近而产生益处。 |
| [^49] | [Structured Credal Learning](https://arxiv.org/abs/2603.14070) | 本文提出结构化可信学习框架，将协变量偏移与标签不一致两种不确定性来源显式分离，并揭示出协变量会“门控”标签不一致的贡献，导致看似良性的协变量偏移也能显著放大联合不确定性。 |
| [^50] | [Efficient and Debiased Learning of Average Hazard Under Non-Proportional Hazards](https://arxiv.org/abs/2602.13475) | 该论文提出一个半参数双重稳健框架，实现了非比例风险情形下协变量调整平均风险（AH）的高效估计与有效的√n推断，为比例风险假设不成立时的因果效应估计提供了可靠的替代方案。 |
| [^51] | [Operator Learning for Families of Finite-State Mean-Field Games](https://arxiv.org/abs/2602.13169) | 提出了一种求解参数化有限状态平均场博弈族的算子学习框架，无需重新训练即可泛化到新的初始分布和成本，并基于流映射的正则性结果提供了逼近误差、参数复杂度和泛化性能的理论保证。 |
| [^52] | [Data Reliability Scoring](https://arxiv.org/abs/2510.17085) | 提出了一种无需真实数据即可为数据集进行可靠性评分的 Gram 行列式评分方法，该方法具有实验无关性，即无论依赖何种统计实验结果都能给出一致的可靠性排名。 |
| [^53] | [Median2Median: Zero-shot Suppression of Structured Noise in CT Images](https://arxiv.org/abs/2510.01666) | 提出Median2Median（M2M）零样本去噪框架，通过局部方向插值和广义中值滤波从单一含噪CT图像构建伪独立图像对，有效抑制具有各向异性相关性的结构化噪声。 |
| [^54] | [Supervised Stochastic Gradient Algorithms for Multi-Trial Source Separation](https://arxiv.org/abs/2508.20618) | 该论文提出SISR算法，一种可联合优化统计独立性与监督标签预测的随机源分离方法，在脑电运动想象数据解码中达到与CSP+LDA基线相当的准确率，同时具备更好的可解释性。 |
| [^55] | [Barycentric model aggregation in the Wasserstein space of distributions on the real line and a variational approach to consistency](https://arxiv.org/abs/2507.11719) | 本文提出了一个在实直线上分布的Wasserstein空间中进行模型聚合的数据驱动重心校准框架，并借助基于Γ-收敛的变分方法证明了该聚合方案的一致性、最优权重与重心的收敛速率（含标准参数速率）以及渐近正态性。 |
| [^56] | [Monte Carlo and quasi-Monte Carlo integration for likelihood functions](https://arxiv.org/abs/2506.21733) | 该论文比较了蒙特卡洛与拟蒙特卡洛方法在估计后验归一化常数时的误差，给出了误差对样本量、积分预算与维度联合依赖的界，并证明当维度以对数速率增长时，多项式级积分预算即可保证两种方法的相对一致性。 |
| [^57] | [Misspecified Spectral Algorithms with Fixed-Bandwidth Gaussian Kernels Are Minimax Optimal](https://arxiv.org/abs/2501.10870) | 固定带宽高斯核为错定谱算法提供了对模型错定的普遍鲁棒性，使其在非参数回归中以指数衰减的正则化参数达到极小极大最优速率，且无需知道函数光滑度。 |
| [^58] | [Privacy-Preserving Dynamic Assortment Selection](https://arxiv.org/abs/2410.22488) | 本文提出一种基于MNL赌臂模型的隐私保护动态产品组合选择框架，通过为MNL赌臂量身定制的新型目标扰动技术将校准噪声注入用户效用估计，严格证明该策略满足联合差分隐私并达到接近最优的遗憾界。 |
| [^59] | [Smoothness Adaptive Hypothesis Transfer Learning](https://arxiv.org/abs/2402.14966) | 本文提出了光滑自适应迁移学习（SATL）算法，通过在两个阶段均采用高斯核，使估计器能够适应目标/源及其偏移函数的未知光滑性。 |
| [^60] | [Statistical guarantees for Robust deep learning under heavy-tailed noise and covariates](https://arxiv.org/abs/2009.06202) | 本文为重尾噪声和弱矩假设协变量条件下基于Lipschitz鲁棒损失训练的深度神经网络提供了严格的Oracle不等式统计保证，并明确刻画了估计—逼近（鲁棒性—效率）之间的权衡。 |
| [^61] | [Accelerated Gradient Temporal Difference Learning](https://arxiv.org/abs/1611.09328) | 本文提出了一族新的加速梯度时序差分（ATD）方法，在仅需最小二乘方法一小部分计算和存储的情况下实现相近的数据效率，同时显著降低参数敏感性并在期望更新中保持TD不动点。 |
| [^62] | [Semantic Context Forests for Learning-Based Knee Cartilage Segmentation in 3D MR Images](https://arxiv.org/abs/1307.2965) | 本文提出一种基于语义上下文森林的迭代多类学习方法，通过利用骨与软骨间的空间上下文约束以及解剖标志点距离特征，实现三维MR图像中股骨、胫骨和髌骨软骨的同时自动分割。 |
| [^63] | [Combinatorial Causal Bandits without Graph Skeleton.](http://arxiv.org/abs/2301.13392) | 本文研究了在二值一般因果模型和BGLMs上不考虑图骨架的组合因果赌博机问题，提出了可在BGLMs上实现的无需图骨架的遗憾最小化算法，达到了与依赖于图结构的最先进算法相同的渐进遗憾率$O(\sqrt{T}\ln T)$。 |

# 详细

[^1]: 基于黑箱模拟器的高维贝叶斯反演

    High-dimensional Bayesian Inversion with Black-box Simulators

    [https://arxiv.org/abs/2612.51164](https://arxiv.org/abs/2612.51164)

    该论文提出一种将黑箱变分推断（BBVI）与深度生成先验相结合的模块化方法，通过新颖的梯度校正项和采样策略将梯度误差降低几个数量级，从而实现基于黑箱模拟器的高效准确的高维贝叶斯反演。

    

    高效的黑箱仿真模型因其在模拟复杂地下过程中的准确性，在水文学和地下表征领域至关重要。然而，这些模型无法提供实用的导数计算方法，使其与当前最先进的基于导数的贝叶斯推断技术不兼容，例如哈密顿蒙特卡洛（HMC）等高级MCMC方法，或对后验分布进行参数化的变分推断方法。我们通过引入一种将黑箱变分推断（BBVI）与深度生成先验相结合的模块化方法来解决这一关键问题，实现了基于黑箱正向映射的高效且准确的高维贝叶斯反演。我们的方法引入了一种新颖的梯度校正项和专为BBVI设计的采样策略，二者结合可将梯度误差降低几个数量级，即使在极小的批量大小下也能实现。这带来了显著的（性能提升，摘要此处被截断）

    arXiv:2612.51164v1 Announce Type: cross  Abstract: Efficient black-box simulation models are fundamental in hydrology and subsurface characterization due to their accuracy in mimicking complex subsurface processes. However, they do not provide practical ways to compute derivatives, making them incompatible with current state-of-the-art derivative-based Bayesian inference techniques such as advanced MCMC methods, like Hamiltonian Monte Carlo, or methods that parameterize the posterior (Variational Inference). We address this critical issue by introducing a modular approach that combines black-box variational inference (BBVI) with deep generative priors, enabling efficient and accurate high-dimensional Bayesian inversion with a black-box forward map. Our methodology introduces a novel gradient correction term and sampling strategy tailored for BBVI, which collectively diminish gradient errors by several orders of magnitude, even with minimal batch sizes. This results in significant reduc
    
[^2]: 当特征需要监督时：未知次高斯噪声下通过自适应数据融合实现最优社区恢复

    When Features Need Supervision: Optimal Community Recovery via Adaptive Data Fusion under Unknown Sub-Gaussian Noise

    [https://arxiv.org/abs/2612.51147](https://arxiv.org/abs/2612.51147)

    该论文首次在未知次高斯噪声下建立了社区恢复的“监督屏障”，证明仅靠特征无法完成社区识别，并提出自适应数据融合方法，在噪声尾部未知、无法预先校准特征与标签/网络相对可靠性的情况下实现最优社区恢复。

    

    在现代数据分析中，单一来源的含噪观测往往不足以支撑分析，因此数据融合至关重要。以聚类为例，多模态的次高斯噪声可能将每个社区分裂成若干子簇，而这些子簇的归属仅凭特征本身是无法辨识的，因此需要第二数据来源，例如标签或交互网络。然而，将特征与网络融合提出了一个核心挑战：当噪声尾部未知时，两种来源的相对可靠性无法事先校准。我们在度修正上下文随机块模型中解决社区检测中的这两个挑战，其中特征维度为样本规模的次线性，且社区特有的中心、协方差和噪声尾部均未知。首先，我们建立了一个监督屏障：在高斯噪声下分离良好的社区可以实现无监督恢复，而在次高斯噪声下，无论分离度如何都需要标签或图边……

    arXiv:2612.51147v1 Announce Type: cross  Abstract: In modern data analysis, a single source of noisy observations is often insufficient, making data fusion essential. In clustering, for instance, multimodal sub-Gaussian noise can split each community into sub-clusters whose grouping is unidentifiable from features alone, requiring a second source such as labels or an interaction network. Yet fusing features with a network raises a core challenge: when the noise tails are unknown, the relative reliability of the two sources cannot be calibrated in advance. We address both challenges for community detection in the Degree-Corrected Contextual Stochastic Block Model with feature dimension sublinear in sample size, where community-specific centers, covariances, and noise tails are unknown. First, we establish a supervision barrier: whereas well-separated communities under Gaussian noise allow unsupervised recovery, labels or graph edges are necessary under sub-Gaussian noise at any separati
    
[^3]: 循环拓扑变换：具备完备性的几何手性表示

    Circular Topological Transforms: Geometric Chirality with Completeness

    [https://arxiv.org/abs/2612.51048](https://arxiv.org/abs/2612.51048)

    本文提出循环拓扑变换（CIRCUiT），将持续同调变换等单射方向变换转化为同时具备SE(n)-完备性与手性感知性的几何表示方法。

    

    诸如点云、三维形状和分子构象等几何图需要同时满足以下两种性质的表示：（1）SE(n)-完备性，即当且仅当两个表示仅相差平移和旋转时它们才一致；（2）手性感知性，即不同的几何形状及其镜像保持可区分。现有方法无法在大规模下同时提供这两种性质。许多SE(n)-不变的几何网络受几何Weisfeiler–Leman表达能力的限制，仅能局部捕捉手性；而流行的拓扑方向变换（如持续同调变换PHT）虽然是单射的（能够区分任意形状），但因此并不满足SE(n)-完备性。在本工作中，我们提出了循环拓扑变换（CIRCUiT），这是一种具有原则性的方法，能够将可容许的单射方向变换（如PHT）转变为同时具备SE(n)-完备性和手性感知性的几何表示。

    arXiv:2612.51048v1 Announce Type: cross  Abstract: Geometric graphs such as point clouds, 3D shapes, and molecular conformations require representations that are both (1) \emph{$\operatorname{SE}(n)$-complete}, that representations agree if and only if they differ only by translations and rotations, and (2) \emph{chirality-aware}, that distinct geometries and their mirror images remain distinguishable. Existing approaches do not provide both properties at scale. Many $\operatorname{SE}(n)$-invariant geometric networks are limited by geometric Weisfeiler--Leman expressivity and capture chirality only locally, while popular topological directional transforms, such as the persistent homology transform (PHT), are injective (can distinguish any shape), but therefore not $\operatorname{SE}(n)$-complete. In this work, we propose \emph{Circular Topological Transforms} (CIRCUiT), a principled methodology that turns admissible injective directional transforms such as the PHT to be both $\operato
    
[^4]: 学习的同时保留旧预测

    Learning While Preserving Old Predictions

    [https://arxiv.org/abs/2612.50977](https://arxiv.org/abs/2612.50977)

    该论文在相同权重位移下比较不同的权重更新空间对保留旧样本预测的影响，发现仅替换一个受保护样本就可能在数千次比较中反转最优更新空间的排序，并提供了理论界与数值检验方法来识别这些持续反转。

    

    模型在保留选定旧样本上的得分时，应该改变哪些权重？我们在相同权重位移下比较两种更新空间。在手写数字数据集上，将八个受保护图像中的一个替换掉，会在距离0.2处的8,960次比较中的2,337次反转最优新训练损失的排序。在所有反转中，两个获胜裕度中较小者的中位数为0.00257 nat，中位相对裕度为9.4%。对于线性更新空间、仿射得分和凸损失的情形，我们在整个区间上给出了增益差异的界。一个三行测试在[0.2, 1.0]区间上识别出1,676个持续反转，自适应数值检查将总数提高到2,011。这些比较共享40个拟合模型。在153次反转中，两个裕度在整个过程中均超过0.01 nat。这153次反转在五个距离上均在留出图像上保持交叉熵排序，但只有六次在每次比较中都保持严格的准确率优势。在Qwen3-8B上，对目标token对数概率的限制……（摘要原文在此处被截断）

    arXiv:2612.50977v1 Announce Type: new  Abstract: Which weights should a model change while preserving its scores on selected old examples? We compare two update spaces at equal weight displacement. On handwritten digits, replacing one of eight protected images reverses the optimal new training loss ranking in 2,337 of 8,960 comparisons at distance 0.2. Across reversals, the smaller of the two winning margins has median 0.00257 nat. The median relative margin is 9.4%. For linear update spaces, affine scores and convex loss we bound the gain difference throughout an interval. A three-line test identifies 1,676 persistent reversals over [0.2, 1.0]. Adaptive numerical checks raise the total to 2,011. The comparisons share 40 fitted models. In 153 reversals both margins exceed 0.01 nat throughout. All 153 retain the cross-entropy ordering on held-out images at five distances, but only six retain a strict accuracy advantage at every comparison. On Qwen3-8B, a limit on target-token log-probab
    
[^5]: 波动性与随机性的不可辨识性：对探索行为及其解释的影响

    Non-Identifiability of Volatility and Stochasticity: Implications for Exploration and Its Interpretation

    [https://arxiv.org/abs/2612.50958](https://arxiv.org/abs/2612.50958)

    该论文揭示在非平稳赌博机问题中，奖励变化性在波动性与随机性之间的分解方式不可唯一辨识，而这一选择会改变后验的不确定性程度，进而显著影响汤普森采样与UCB等算法的探索行为及其解释。

    

    在经典的平稳赌博机模型中，每个臂的潜在均值随时间固定不变，奖励的联合分布唯一地确定了其分解为潜在均值和零均值噪声的方式。在高斯和伯努利非平稳赌博机中，相同的奖励过程可以存在一系列连续的分解方式，将奖励的变化性在波动性（潜在均值的变化）与随机性（围绕潜在均值的噪声）之间进行分配。我们证明，分解方式的选择会影响潜在均值变化的幅度和频率，以及其后验的方差和形状，而后验均值保持不变。在具有独立噪声的双臂高斯赌博机中，改变同一奖励过程的分解方式可以使汤普森采样（Thompson sampling）探索更多，而使置信上界（UCB）算法探索更少。在伯努利赌博机中，即使每个臂的噪声方差保持固定，分解方式的选择也可以改变……（原文摘要在此处被截断）

    arXiv:2612.50958v1 Announce Type: new  Abstract: In the classical stationary bandit model, where each arm's latent mean is fixed over time, the joint distribution of rewards uniquely determines their decomposition into latent means and zero-mean noise. In Gaussian and Bernoulli restless bandits, the same reward process can admit a continuum of decompositions that divide reward variability between volatility, changes in the latent mean, and stochasticity, the noise around it. We show that the choice of decomposition can affect how much and how often the latent mean changes, as well as the variance and shape of its posterior, while leaving its posterior mean unchanged. In two-armed Gaussian bandits with independent noise, changing the decomposition of the same reward process can make Thompson sampling explore more and an upper confidence bound (UCB) algorithm explore less. In Bernoulli bandits, even when each arm's noise variance is held fixed, the choice of decomposition can change the 
    
[^6]: 基于基础模型嵌入的新连续处理少样本因果效应估计

    Few-Shot Causal Effect Estimation for New Continuous Treatments via Foundation Model Embeddings

    [https://arxiv.org/abs/2612.50951](https://arxiv.org/abs/2612.50951)

    该论文提出将每种处理类型视为一个任务，利用预训练基础模型对多模态属性的嵌入表示，并从多个相关数据集中借鉴信息，实现对新出现的稀疏观测连续处理的少样本暴露-反应函数估计。

    

    估计连续处理的暴露-反应函数（ERF）是因果推断中的核心问题。现有方法通常针对固定的处理类型开发，未能应对少样本场景，即关注一种新的、观测稀疏的处理。在许多此类场景中，新处理的结构化但复杂的多模态属性可能是可获得的，例如环境暴露的文本描述或化学性质的图结构表示。预训练基础模型（包括大型语言模型和视觉模型）如今可以将这些属性编码为嵌入，即低维向量，其中属性相似的处理在该向量空间中合理地彼此接近。在本研究中，我们通过从涉及其他处理、混杂因素和结果的多个数据集中借鉴信息，研究新的、观测稀疏的连续处理的ERF估计。将每种处理类型视为一个任务……

    arXiv:2612.50951v1 Announce Type: cross  Abstract: Estimating exposure-response functions (ERFs) for continuous treatments is a central problem in causal inference. Existing methods are typically developed for a fixed treatment type and do not address few-shot settings, where a new, sparsely observed treatment is of interest. In many such settings, structured but complex multimodal attributes of the new treatment, such as text descriptions of environmental exposures or graph-structured representations of chemical properties, may be available. Pretrained foundation models, including large language and vision models, can now encode these attributes as embeddings, i.e., as low-dimensional vectors in which treatments with similar properties plausibly lie close together. Here, we study ERF estimation for a new, sparsely observed continuous treatment by borrowing information from multiple datasets involving other treatments, confounders, and outcomes. Viewing each treatment type as a task, w
    
[^7]: 从正则到奇异的模型迁移：冻结网络应接收哪些统计量？

    Regular-to-Singular Transfer of Statistical Models: Which Statistics Should a Frozen Network Receive?

    [https://arxiv.org/abs/2612.50934](https://arxiv.org/abs/2612.50934)

    该论文提出“正则到奇异迁移”框架，证明由源模型变异性与接收特征敏感性构造的少量汇总统计量在更新冻结网络时具有最优的最坏情况超额损失，并为单调非线性解码器情形给出实现指定预测的最小范数编辑方法。

    

    当一个统计模型在新数据上重新拟合时，它应当导出哪些少量数字，以便在不共享原始观测数据的情况下更新一个冻结的预训练网络？我们在预测空间中形式化这一问题——正则到奇异迁移（R2S），因为两个模型的参数不可直接比较。对于在共享无标签输入集合上的岭正则化线性更新，我们构造了 r 个汇总统计量，它们将源模型的变异性与接收方特征的敏感性相结合。我们证明，相对于使用全部支持点预测的更新，不存在任何连续的 r 个数字摘要能够取得更小的最坏情况超额损失。对于通过单调非线性解码器进行的更新，我们表明匹配每一个支持点预测可能使新输入上的预测无法确定，并推导出实现给定预测集合的最小范数编辑。在迁移至冻结 scGPT 特征的 RNA-蛋白质回归任务中，少于一半……（注：原文摘要至此被截断）

    arXiv:2612.50934v1 Announce Type: cross  Abstract: When a statistical model is refitted on new data, which few numbers should it export to update a frozen pretrained network without sharing raw observations? We formulate this problem, regular-to-singular transfer (R2S), in prediction space, because the parameters of the two models are not comparable. For a ridge-regularized linear update on a shared set of unlabeled inputs, we construct $r$ summary statistics that combine the variation of the source model with the sensitivity of the recipient features. We prove that no continuous $r$-number summary has a smaller worst-case excess loss relative to the update that uses every support prediction. For updates through a monotone nonlinear decoder, we show that matching every support prediction can leave predictions on new inputs undetermined, and we derive the minimum-norm edit that attains a given set of them. In RNA-protein regressions transferred into frozen scGPT features, fewer than hal
    
[^8]: 基于Riesz回归的自适应实验设计：通过自动Neyman误差最小化与协变量平衡实现高效处理效应估计

    Adaptive Experimental Design for Efficient Treatment Effect Estimation with Automatic Neyman Error Minimization and Covariate Balancing via Riesz Regression

    [https://arxiv.org/abs/2612.50778](https://arxiv.org/abs/2612.50778)

    本研究提出一种基于Riesz回归的自适应实验设计方法，利用其对偶的协变量平衡性质改进Neyman分配策略，从而减少条件方差估计误差对处理分配的影响，实现更高效的平均处理效应估计。

    

    本研究通过自适应实验研究高效平均处理效应（ATE）估计问题。在自适应实验中，我们可以利用实验中的历史观测数据来更新处理分配概率，并在实验结束时估计ATE。针对这一任务，已有研究提出使用Neyman分配方法，即以与相应（条件）标准差成比例的概率来分配处理。在本研究中，我们通过使用Riesz回归来改进这一方法，其对偶形式即为已知的协变量平衡。通过在保持协变量平衡的同时进行处理分配，我们降低了条件方差估计误差对处理分配的影响。我们使用Neyman遗憾来衡量由处理分配导致的效率损失，该遗憾定义为实验中实际使用的处理分配概率下的效率界与Neyman分配下的效率界之间的累积差异。

    arXiv:2612.50778v1 Announce Type: cross  Abstract: This study investigates efficient average treatment effect (ATE) estimation via adaptive experiments, where we can update the treatment assignment probability using the past observations in an experiment and estimate the ATE at the end of the experiment. For this task, existing studies have proposed using the Neyman allocation, which assigns treatments with probabilities proportional to the corresponding (conditional) standard deviations. In this study, we refine this approach by using Riesz regression, whose dual is known as covariate balancing. By assigning treatments while maintaining the balance, we reduce the effect of the estimation errors of the conditional variances on the treatment assignment. We measure the loss of efficiency due to the treatment assignment by the Neyman regret, which is the cumulative difference between the efficiency bounds under the treatment assignment probabilities used in the experiment and under the Ne
    
[^9]: 我们应该标注哪个响应？跨生成预算评估 Best-of-N

    Which Response Should We Label? Evaluating Best-of-$N$ Across Generation Budgets

    [https://arxiv.org/abs/2612.50684](https://arxiv.org/abs/2612.50684)

    该论文提出一种基于排名获胜概率的主动验证策略，通过固定验证概率并重加权标签，将准确估计整条 Best-of-N 准确率曲线所需的人工标注量从候选池规模的线性级降至对数级，并给出了匹配的理论下界和达到最优率的 Best-of-k 混合选择规则。

    

    Best-of-N 推理从 N 个候选响应中选择得分最高的响应，但当验证需要人工判断时，评估准确率随 N 的扩展代价高昂。给定每个问题已排序的候选池，我们研究应验证哪一个响应，使得相同的标注能够准确估计整条准确率曲线。利用每个排名在不同预算下的获胜概率，我们在标注前设定固定的验证概率，并对观测到的标签或预测残差进行重加权以实现无偏估计。在仅使用排名信息、标签为二值的总体模型中的无偏估计器中，主动验证将给定最坏情形下每预算方差所需的标注数量从池规模的线性级降低到对数级，并且即使对于自适应策略也存在匹配的下界。我们还设计了一种预计算的 Best-of-k 选择规则混合方法，覆盖对数级数量的子集规模，达到最优的对数率。实验……

    arXiv:2612.50684v1 Announce Type: new  Abstract: Best-of-$N$ inference selects the highest-scoring response from $N$ candidates, but evaluating how accuracy scales with $N$ is costly when verification requires human judgment. Given a ranked candidate pool for each question, we study which single response to verify so that the same labels accurately estimate the entire curve. Using each rank's winning probability across budgets, we set fixed verification probabilities before labeling and reweight observed labels or prediction residuals for unbiased estimation. Among unbiased estimators in a rank-only population model with binary labels, active verification reduces the labels required for a given worst-case per-budget variance from linear to logarithmic in the pool size, with a matching lower bound even for adaptive strategies. We also design a precomputed mixture of Best-of-\(k\) selection rules over logarithmically many subset sizes that attains the optimal logarithmic rate. Experiment
    
[^10]: 流形上高斯尺度混合核的低维嵌入

    Low-Dimensional Embeddings for Gaussian Scale-Mixture Kernels on Manifolds

    [https://arxiv.org/abs/2612.50511](https://arxiv.org/abs/2612.50511)

    该论文证明了在正可达半径的紧致子流形上保持高斯尺度混合核距离所需的随机傅里叶特征数量仅由内在维度、核尺度下的流形体积和混合测度尾部决定，与环境维度和点数无关，并对高斯核给出了紧致不可改进的 $O(\varepsilon^{-2}d)$ 特征数上界。

    

    随机傅里叶特征（RFF）通过一个低维的显式欧几里得嵌入来替代平移不变核。我们提出这样一个问题：对于高斯尺度混合核——这一类核包含高斯核、柯西核、有理二次核和Matérn核——需要多少个特征，才能将具有正可达半径的紧致 $d$ 维子流形 $\mathcal{M}\subset\mathbb{R}^N$ 上任意一对点之间的核距离保持到 $1\pm\varepsilon$ 的因子范围内。我们证明，所需特征的数量由内在维度 $d$、在核尺度下度量的 $\mathcal{M}$ 的体积以及混合测度的尾部行为共同决定；它既不依赖于环境维度 $N$，也不依赖于点的数量。对于高斯核，$O(\varepsilon^{-2}d)$ 个特征（外加一个对数体积项）即已足够，并且其对 $d$ 和 $\varepsilon$ 的依赖是紧致的。混合测度具有有限一阶矩是必要且充分的（摘要在此处截断）。

    arXiv:2612.50511v1 Announce Type: cross  Abstract: Random Fourier features (RFF) replace a shift-invariant kernel by an explicit Euclidean embedding of low dimension. We ask how many features are needed to preserve the kernel distance between every pair of points of a compact $d$-dimensional submanifold $\mathcal{M}\subset\mathbb{R}^N$ of positive reach, up to a factor $1\pm\varepsilon$, for Gaussian scale-mixture kernels, a class that contains the Gaussian, Cauchy, rational-quadratic and Mat\'ern kernels.   We show that the number of features is governed by the intrinsic dimension $d$ and the volume of $\mathcal{M}$ measured at the kernel scale, together with the tail of the mixing measure; it depends neither on the ambient dimension $N$ nor on the number of points. For the Gaussian kernel, $O(\varepsilon^{-2}d)$ features suffice up to a logarithmic volume term, and the dependence on $d$ and $\varepsilon$ is tight. A finite first moment of the mixing measure is necessary and sufficien
    
[^11]: 更多步骤并无帮助：克服时间序列扩散模型中的采样偏差

    More Steps Do Not Help: Overcoming Sampling Bias in Time-Series Diffusion Models

    [https://arxiv.org/abs/2612.50395](https://arxiv.org/abs/2612.50395)

    该论文发现时间序列扩散模型的采样偏差源于采样状态偏离统计特性已知的加噪训练数据，并提出前向边缘校准（FMC/FMC+）方法，在不需重新训练或额外网络评估的情况下将 Context-FID 显著降低59%至74%。

    

    时间序列扩散模型的快速求解器旨在通过约20次网络评估达到与数百步采样器相当的生成效果。在六个模型系列和十一个数据集上，我们发现最好的快速求解器已经做到了这一点，但在其中四个系列中，无论快速求解器还是长步采样器都无法匹配真实数据的均值和功率谱。其主要原因是采样状态会偏离加噪训练数据，而加噪训练数据的均值和频谱是精确已知的。前向边缘校准无需重新训练，也无需为每个样本增加额外的网络评估，即可将采样状态引导回这些已知值；FMC+ 还能进一步校正最终输出。在20次评估下，在这四个系列中，FMC 相对于全长度确定性采样器将 Context-FID（与真实数据的距离）降低了60%至74%。在110个新训练的模型上，相对于未校准的求解器，FMC+ 将其降低了59%。

    arXiv:2612.50395v1 Announce Type: cross  Abstract: Fast solvers for time-series diffusion models aim to match samplers of hundreds of steps in about 20 network evaluations. Across six model families and eleven data sets, we find that the best fast solver already does, yet in four families both it and the long samplers miss the mean and the power spectrum of real data. The main cause is that the sampling states drift away from the noised training data, whose mean and spectrum are known exactly. Forward-Marginal Calibration (FMC) steers the states back to these values without retraining or extra network evaluations per sample, and FMC+ also corrects the final output. With 20 evaluations, FMC lowers Context-FID, a distance to real data, by 60% to 74% relative to full-length deterministic samplers in the four families. On 110 newly trained models, FMC+ lowers it by 59% relative to the uncalibrated solver.
    
[^12]: 序贯预测审计中切换与适应的代价

    The Price of Switching and Adaptation in Sequential Predictive Audits

    [https://arxiv.org/abs/2612.50299](https://arxiv.org/abs/2612.50299)

    本文量化了序贯预测审计中在免费与付费预测器之间切换的检测延迟代价，证明免费预测器间的切换代价为平方根级而付费预测器间的切换为线性级，并给出了匹配的延迟界、随机化的必要性条件以及最小目标增益对适应代价的控制作用。

    

    审计检测到变化的速度取决于两个量：一个合法的零假设能够模仿变化后的数据流多久？所需的等待时间中有多少可以落在那些未触发警报而幸存的稀有历史上？我们针对比较免费预测与使用付费信息进行预测的审计回答了这两个问题。即使拥有完全反馈，平均误报约束允许免费预测器之间的切换只付出平方根级的代价，而付费预测器之间的切换则需要付出线性代价。若要保护每个截止期限，则双方的代价都会恢复为线性。我们给出了跨不同购买预算的匹配延迟界，确定了随机化在何时必不可少，并确定了最小目标增益如何控制适应的代价。在数据行独立的情形下，我们还量化了统计可识别性能够在多大程度上先于有用的检测。

    arXiv:2612.50299v1 Announce Type: cross  Abstract: How fast an audit can detect a change depends on two quantities. How long can a legal null imitate the changed stream? How much of the required waiting time can fall on the rare histories that survive without an alarm? We answer both questions for audits that compare free predictions with predictions using paid information. Even with full feedback, a mean false-alarm constraint permits a square-root cost for switches among free predictors, while switches among paid predictors cost linearly. Protecting every deadline restores a linear cost on both sides. We give matching delay bounds across purchase budgets, identify when randomization is essential, and determine how the smallest target gain controls the price of adaptation. With independent rows we also quantify how far statistical identifiability can precede useful detection.
    
[^13]: 跨模态漂移

    Cross-modal drifting

    [https://arxiv.org/abs/2612.50266](https://arxiv.org/abs/2612.50266)

    提出跨模态漂移（CMD）框架，通过邻近源观测的成对目标按源空间距离加权构建条件目标代理来训练生成器，在生物基准上取得最低平均能量分数，且推理时仅需单次网络评估、无需邻域检索。

    

    当每个源观测只有一个观测到的目标时，从成对模态中学习条件分布可能具有挑战性。对于条件漂移而言，将该单一成对目标用作经验目标只能指定一个点质量，而非总体条件分布。我们提出了跨模态漂移，这是一个从邻近源观测的成对目标出发构建条件目标代理的框架，并按它们在源空间中的接近程度进行加权。漂移场训练生成器以匹配该代理。我们评估了原始漂移场和核梯度漂移场，并可选择利用局部目标空间协方差对代理进行平滑。所得生成器在单次网络评估中即可生成每个样本，推理时无需进行邻域检索。在生物基准测试中，CMD变体在所评估的方法中取得了最低的平均能量分数，而最佳漂移场的选择取决于……（摘要原文在此截断）

    arXiv:2612.50266v1 Announce Type: new  Abstract: Learning a conditional distribution from paired modalities can be challenging when each source observation has only one observed target. For conditional drifting, using that single paired target as the empirical target specifies a point mass rather than the population-conditional. We introduce cross-modal drifting (CMD), a framework that constructs a conditional target proxy from the paired targets of nearby source observations, weighted by their source-space proximity. A drifting field trains the generator to match this proxy. We evaluate both the original and kernel-gradient drifting fields, with optional smoothing of the proxy using local target-space covariance. The resulting generator produces each sample in a single network evaluation, with no neighborhood retrieval required at inference. On the biological benchmarks, CMD variants achieve the lowest mean Energy Score among the evaluated methods, with the best field depending on the
    
[^14]: 协方差混合后验的高斯近似

    Gaussian approximation for covariance-mixture posteriors

    [https://arxiv.org/abs/2612.50244](https://arxiv.org/abs/2612.50244)

    该论文提出一个谱比率判据，精确刻画了协方差混合后验的高斯近似（矩匹配与Kass--Steffey近似）的精度：比率为零时误差消失，有界时误差由均值与协方差得分主导，发散时后验与任何高斯分布分离，并据此为二次可信区域推导了分位数校正。

    

    我们研究了在具有固定数量未知协方差尺度的Gaussian先验下，回归均值向量的联合后验分布。我们确定了一个谱比率，该比率决定了后验矩匹配和Kass--Steffey高斯近似的精度。其分子是对先验支撑上残差特征值的平方求和，其分母度量后验在尺度上的曲率。在内部尺度条件下，当该比率趋于零时，两种近似的总变差误差恰好消失。当比率有界时，其主导误差是一个涉及均值得分和协方差得分的高斯比较。当比率发散时，后验分布与任何高斯分布都会分离，尽管对于维数阶数小于尺度曲率的投影，矩匹配仍然保持精确。对于二次可信区域，我们确定了对尺度不确定性最敏感的权重，并推导出了分位数校正。

    arXiv:2612.50244v1 Announce Type: cross  Abstract: We study the joint posterior of a regression mean vector under a Gaussian prior with a fixed number of unknown covariance scales. We identify a spectral ratio that determines the accuracy of both posterior moment matching and the Kass--Steffey Gaussian approximation. Its numerator sums squared residual eigenvalues on the prior support. Its denominator measures posterior curvature in the scales. Under interior scale conditions, both total variation errors vanish exactly when the ratio vanishes. At bounded ratios, their leading error is a Gaussian comparison involving the mean and covariance scores. When the ratio diverges, the posterior separates from every Gaussian, although moment matching remains accurate for projections of dimension smaller in order than the scale curvature. For quadratic credible regions, we identify the weights most sensitive to scale uncertainty and derive a quantile correction. We characterize when corrected reg
    
[^15]: 还有多少可学？在学习曲线之外预测模型精度

    How Much Is Left to Learn? Predicting Model Accuracy Beyond the Learning Curve

    [https://arxiv.org/abs/2612.50236](https://arxiv.org/abs/2612.50236)

    该论文提出从小规模试验样本估计预测模型在更长历史或更多观测下的精度提升空间，通过岭回归偏差外推的稳定性指数、条件二阶矩估计以及“难度相等孪生”方法，实现了对线性和非线性学习器学习曲面的可靠预测。

    

    一个预测模型能从更长的历史数据或每期更多的观测中获得多大收益？我们从一个小的有标注试验样本中估计这一“学习曲面”。对于岭回归的总体平方偏差，我们证明了外推的一个锐利稳定性指数：两条这样的曲线可以在整个观测范围内一致到信号能量的0.3%以内，但在惩罚缩减16倍时却相差29%。试验结果的乘积提供了第二个信息来源。对于对标签呈线性的学习器，三类条件二阶矩决定了平方预测风险。在已知谱和独立高斯期汇总的情形下，我们给出了岭回归偏差平方缩减的速率最优估计量。为了评估非线性学习器，我们利用这些矩生成难度相等的孪生数据集，并在每个目标规模下训练学习器本身。在两项针对27个面板数据的回顾性评估中，孪生方法预测了滚动测试的R²。

    arXiv:2612.50236v1 Announce Type: new  Abstract: How much would a forecasting model gain from a longer history or more observations per period? We estimate this learning surface from a small labelled pilot. For the population squared bias of ridge regression, we prove a sharp stability exponent for extrapolation. Two such curves can agree to within 0.3% of signal energy throughout the observed range yet differ by 29% at a sixteenfold reduction in penalty. Products of pilot outcomes provide a second source of information. For learners linear in the labels, three types of conditional second moments determine squared prediction risk. We give a rate-optimal estimator of the reduction in ridge bias squared for a known spectrum and independent Gaussian period summaries. To evaluate nonlinear learners, we use these moments to generate equal-difficulty twins and train the learner itself at each target size. In two retrospective evaluations on 27 panels, the twins predict the rolling-test R^2 o
    
[^16]: μAP：无限宽度极限下基于标准注意力的特征学习

    $\mu$AP: Feature Learning with Standard Attention in the Infinite-Width Limit

    [https://arxiv.org/abs/2612.50218](https://arxiv.org/abs/2612.50218)

    该论文提出广义最大特征学习原理（μAP），突破了μP中1/n注意力缩放的限制，使得Transformer在无限宽度极限下也能采用标准的1/√n注意力缩放实现有效的特征学习。

    

    摘要：最大更新参数化（μP）使得超参数能够从小型神经网络迁移到更宽的神经网络（Yang & Hu, 2021; Yang et al., 2021）。它根据宽度对初始权重和学习率进行缩放，以控制信号在初始化时以及训练过程中的传播。然而，在Transformer中，原始的μP公式使用注意力乘子1/n——即 q^T k / n，其中 n 是头维度——而非标准乘子1/√n（Vaswani et al., 2017），以保持注意力logits有界。对于通过SGD训练的单层注意力，我们证明了用于推导μP的准则唯一地选择了1/n；而在相同的稳定性准则下，1/√n缩放会导致输入表示的变化随 n 的增长而消失。为了将μP扩展到1/n缩放之外，我们提出了广义最大特征学习原理（generalized μ-Principle），它放宽了对……的要求（原文摘要在此处截断）。

    arXiv:2612.50218v1 Announce Type: cross  Abstract: The maximal update parametrization ($\mu$P) enables hyperparameter transfer from smaller to wider neural networks (Yang & Hu, 2021; Yang et al., 2021). It scales initial weights and learning rates with width to control signal propagation both at initialization and during training. In Transformers, however, the original $\mu$P formulation uses the attention multiplier $1/n$---i.e., $q^{\mathsf{T}}k/n$, where $n$ is the head dimension---rather than the standard multiplier $1/\sqrt{n}$ (Vaswani et al., 2017) to keep attention logits bounded. For single-layer attention trained by SGD, we show that the criteria used to derive $\mu$P uniquely select $1/n$, whereas under the same stability criterion, $1/\sqrt{n}$ scaling forces changes in the input representation to vanish as $n$ grows. To extend $\mu$P beyond $1/n$ scaling, we propose the generalized Maximal Feature Learning Principle (generalized $\mu$-Principle), which relaxes the requirem
    
[^17]: 高维岭典型相关分析：最优性与调参

    Ridge Canonical Correlation Analysis in High Dimensions: Optimality and Tuning

    [https://arxiv.org/abs/2612.50207](https://arxiv.org/abs/2612.50207)

    本文在高维渐近框架下精确刻画了岭典型相关分析的极限平方总体相关性，给出了其非零的谱分离判据，并推导出达到渐近贝叶斯与极小最优界的最优惩罚参数选择方法。

    

    典型相关分析（CCA）旨在寻找两组变量之间具有最大总体相关性的线性组合。当两组变量的维度都与样本量成比例增长时，拟合出的组合在训练集上可能表现出很高的相关性，但在新观测数据上的相关性却低得多。本文研究如何调节岭典型相关分析（ridge CCA）的参数，以最大化拟合组合的总体相关平方。我们考虑了一个边缘协方差为单位矩阵、且仅有一个严格小于1的非零总体典型相关系数的高斯模型。对于每一对固定的正惩罚参数，我们推导出了极限平方相关性的表达式。该极限为正，当且仅当岭CCA的最大广义特征值从噪声谱的上边缘分离出来。我们识别出能够在期望平方总体相关性上达到渐近贝叶斯界和极小极大精确界的Oracle最优惩罚参数。我们通过校正……来估计平方总体相关性。（摘要在此处被截断）

    arXiv:2612.50207v1 Announce Type: cross  Abstract: Canonical correlation analysis (CCA) seeks linear combinations of two sets of variables with maximum population correlation. When both dimensions grow in proportion to the sample size, the fitted combinations can have high training correlation but much lower correlation on new observations. We study how to tune ridge CCA to maximize the squared population correlation of the fitted combinations. We consider a Gaussian model with identity marginal covariances and one nonzero population canonical correlation strictly below one. For each fixed pair of positive penalties, we derive the limiting squared correlation. This limit is positive precisely when the largest generalized eigenvalue of ridge CCA separates from the upper edge of the noise spectrum. We identify oracle penalties that attain sharp asymptotic Bayes and minimax bounds on expected squared population correlation. We estimate the squared population correlation by correcting the 
    
[^18]: 双样本检验的基础模型

    A Foundation Model for Two-Sample Testing

    [https://arxiv.org/abs/2612.50175](https://arxiv.org/abs/2612.50175)

    本文提出了基于合成数据预训练的双样本检验基础模型TWINS，它无需在新数据上重新训练即可利用全部样本进行高功效检验、在有限样本中控制第一类错误，并在拒绝原假设后揭示分布差异的类型。

    

    双样本检验的效力取决于观测值之间如何进行比较。大多数现有检验要么预先固定这种比较方式，从而遗漏其未能捕捉的差异；要么从部分样本中学习比较方式，这会减少可用于检验的观测数量。此外，这些方法也很少能展示分布之间的差异。这两个局限都可以通过模拟数据来解决，因为模拟数据的分布是已知的。因此，我们将每个模拟数据集的两个样本合并，并训练一个神经网络来区分观测的真实划分与随机划分。我们证明，在此任务上表现最好的网络能为置换检验带来最高的平均功效。由此得到的基础模型 TWINS（TWo-sample INference with Synthetic pretraining，基于合成数据预训练的双样本推断）无需在新数据上进行进一步训练。它使用完整的样本，并在有限样本中控制第一类错误，即使数据与模拟数据不同。在拒绝原假设后，它还能估计分布差异的类型……

    arXiv:2612.50175v1 Announce Type: cross  Abstract: The power of a two-sample test depends on how observations are compared. Most existing tests fix this comparison in advance and miss differences it does not capture, or learn it from part of the sample, which leaves fewer observations for the test. They also rarely show how the distributions differ. Both limitations can be addressed with simulated data, whose distributions are known. We therefore pool the two samples of each simulated data set and train a neural network to distinguish the true division of the observations from random ones. We show that the network that does this best gives the permutation test with the highest average power. The resulting foundation model, TWINS (TWo-sample INference with Synthetic pretraining), needs no further training on new data. It uses the whole sample and controls the type I error in finite samples, even if the data differ from the simulated ones. After a rejection, it estimates the type of diff
    
[^19]: 基于替代结果指标的半监督策略学习

    Semi-Supervised Policy Learning with Surrogate Outcomes

    [https://arxiv.org/abs/2612.49978](https://arxiv.org/abs/2612.49978)

    该论文证明在随机实验中，利用人人可观测的替代结果数据可以在不提升主结果条件平均处理效应估计精度的前提下大幅减少策略学习所需的标签验证量，并提出预测驱动的离线策略学习方法来实现这一节省。

    

    我们研究了随机化实验中的半监督策略学习问题。在每个人都能观察到替代结果指标、而主要结果仅在随机抽取的子样本上得到验证的设定下，我们探讨：为达到给定的期望福利损失，需要多少次验证？我们推导出相互匹配的极小极大界，表明额外的替代结果记录可以在不提升主要结果的条件平均处理效应估计收敛速率的情况下，降低策略学习所需的验证样本量。当最优规则是将替代结果上的处理效应与由少数协变量决定的阈值进行比较，且该阈值附近决策失误造成的损失很小时，这种节省就会出现。当各组估计出的替代条件均值能准确预测效应大小时，基于这些均值进行回归可以带来进一步的节省，但模型误设可能会使拟合出的阈值发生偏移。为此，我们提出了一种预测驱动的离线（策略学习方法）……（摘要原文在此处截断）

    arXiv:2612.49978v1 Announce Type: cross  Abstract: We study semi-supervised policy learning in randomized experiments. With a surrogate outcome observed for everyone and the primary outcome verified only for a random subsample, we ask how many verifications are needed to attain a given expected welfare loss. We derive matching minimax bounds showing that additional surrogate records can reduce the verification sample size for policy learning without improving the rate for estimating the conditional average treatment effect on the primary outcome. Such savings can arise when the optimal rule compares the treatment effect on the surrogate outcome with a threshold determined by a few covariates and when mistakes near that threshold incur little loss. Regression on the estimated surrogate conditional means in each arm can yield further savings when those means accurately predict effect sizes, but misspecification can shift the fitted threshold. We therefore propose prediction-powered offli
    
[^20]: 通过特征学习理解扩散模型中的泛化与记忆

    Understanding Generalization and Memorization in Diffusion Models through Feature Learning

    [https://arxiv.org/abs/2612.49947](https://arxiv.org/abs/2612.49947)

    本文通过分析softmax网络在去噪得分匹配训练下的动力学，揭示了扩散模型经历从泛化到记忆的转变，该转变包含两个性质截然不同的特征学习阶段，其中第一阶段出现“特征凝聚”现象，即所有特征向量向高斯均值方向集中。

    

    理解泛化与记忆之间的相互作用是扩散模型中的一个核心问题。近期的研究已经探讨了训练过程中从泛化到记忆的转变，但现有的分析大多集中在固定特征或有效线性化的设置上。扩散模型如何学习塑造泛化和记忆的特征仍然知之甚少。在这项工作中，我们通过分析一个由去噪得分匹配在非零均值高斯分布样本上训练的softmax网络的训练动力学来填补这一空白。我们证明训练经历了一个从泛化到记忆的转变，该转变以两个性质截然不同的特征学习阶段为特征。在第一阶段，梯度下降诱导了“特征凝聚”：所有可训练的特征向量集中在一个与高斯均值对齐的单一方向附近，使网络能够恢复总体的…

    arXiv:2612.49947v1 Announce Type: new  Abstract: Understanding the interplay between generalization and memorization is a central problem in diffusion models. Recent studies have investigated the transition from generalization to memorization during training, but existing analyses have largely focused on fixed-feature or effectively linearized settings. How diffusion models learn features that shape generalization and memorization remains poorly understood. In this work, we address this gap by analyzing the training dynamics of a softmax network trained by denoising score matching on samples from a nonzero-mean Gaussian distribution. We show that training undergoes a generalization-to-memorization transition characterized by two qualitatively distinct stages of feature learning. In the first stage, gradient descent induces ``feature condensation'': all trainable feature vectors concentrate around a single direction aligned with the Gaussian mean, enabling the network to recover the pop
    
[^21]: 超越共同特征空间的几何迁移：异构联邦域泛化下的统计估计

    Geometric Transfer Beyond a Common Feature Space: Statistical Estimation under Heterogeneous Federated Domain Generalization

    [https://arxiv.org/abs/2612.49904](https://arxiv.org/abs/2612.49904)

    该论文提出了ARC距离度量与HFDG-GLMMs联邦算法，在数据本地化且特征空间与分布均异构的新设定下，首次将领域异构性本身作为统计泛化的依据，实现对未见领域的模型估计与泛化。

    

    随着统计研究覆盖越来越多样化的人群，整合来自多个领域的数据对于估计能够泛化到未知领域的模型变得日益重要。当数据保留在本地、且在特征空间和分布两方面均存在差异时，估计变得十分困难。我们将这一新的统计问题称为异构联邦域泛化，并在广义线性混合效应模型（GLMMs）框架下对其进行研究，该模型能够自然地处理多样的响应类型和相关的观测数据。我们提出了自适应与黎曼比较距离，这是一种新的度量方法，能够在统一的统计尺度上有效量化异构领域之间的差异。我们进一步开发了HFDG-GLMMs，这是一种联邦算法，通过捕捉任何单一领域都无法揭示的系统性变异，将异构性本身作为向未知领域泛化的统计基础。我们建立了一个全面的统计（理论与方法框架）……

    arXiv:2612.49904v1 Announce Type: cross  Abstract: As statistical studies span increasingly diverse populations, integrating data from multiple domains has become growing important for estimating models that generalize to unseen domains. Estimation is difficult when data remain local and vary in both feature space and distribution. We call this new statistical problem heterogeneous federated domain generalization (HFDG) and study it under generalized linear mixed-effects models (GLMMs), which naturally accommodate diverse responses and correlated observations. We propose the Adaptation and Riemannian Comparison (ARC) distance, a new measure that effectively quantifies differences across heterogeneous domains on a common statistical scale. We further develop HFDG-GLMMs, a federated algorithm that exploits heterogeneity itself as a statistical basis for generalization to unseen domains by capturing systematic variation that no single domain can reveal. We develop a comprehensive statisti
    
[^22]: 闪电自注意力的欧几里得距离度

    The Euclidean distance degree of lightning self-attention

    [https://arxiv.org/abs/2612.49834](https://arxiv.org/abs/2612.49834)

    本文利用复代数几何方法首次解析地计算了标量秩一权重闪电自注意力层决策边界在任意 token 数和嵌入维度下的欧几里得距离度，其结果与已有数值计算完全吻合。

    

    我们使用经典的复代数几何方法，计算了具有标量秩一权重的闪电自注意力层的决策边界在任意 token 数量 $t$ 和嵌入维度 $d$ 下的欧几里得距离度。对于具有非零读取偏置的一般权重以及 Frobenius 度量，当 $t=1$ 时，该度数在 $d=1$、$d=2$ 和 $d\ge3$ 的情形下分别为 $3$、$9$ 和 $12$；当 $t\ge2$ 时，则分别为 $7$、$17$ 和 $20$，这与 Alexandr、Duan 和 Montúfar 的数值计算结果相一致。我们的策略是考虑该边界的射影闭包，并分析在无穷远处新增轨迹的奇点与欧拉示性数，从而得以应用 Maxim、Rodriguez 和 Wang 的欧拉示性数公式。

    arXiv:2612.49834v1 Announce Type: cross  Abstract: We use classical complex algebraic geometry to compute the Euclidean distance degree of the decision boundary of a lightning self-attention layer with scalar rank-one weights, for every number of tokens $t$ and embedding dimension $d$. For general weights with nonzero readout bias, and the Frobenius metric, it is $3$, $9$ and $12$ for $t=1$, and $7$, $17$ and $20$ for $t\ge2$, where $d=1$, $d=2$ and $d\ge3$ respectively, in agreement with the numerical computations of Alexandr, Duan and Mont\'{u}far. Our strategy is to consider the projective closure of the boundary and to analyse the singularities and Euler characteristic of the locus added at infinity, allowing an application of the Euler characteristic formula of Maxim, Rodriguez and Wang.
    
[^23]: 基于半参数随机逼近的在线学习

    Online Learning with Semiparametric Stochastic Approximation

    [https://arxiv.org/abs/2612.49820](https://arxiv.org/abs/2612.49820)

    提出了一种基于零填充方案的半参数随机梯度下降（Semi-SGD）算法，在筛维度随时间增长的在线半参数估计中，建立了预测风险界、光滑泛函的渐近正态性，并通过在线乘子自助法构造了渐近有效的置信区间。

    

    我们研究了当观测数据按顺序到达时，使用随机梯度下降（SGD）对半参数模型进行在线估计与推断。该模型将有限维的兴趣参数与无限维的干扰函数相结合，后者通过一个维度可随时间增长的筛（sieve）来逼近。我们提出了一种基于零填充方案的半参数 SGD（Semi-SGD）算法，该方案在引入新基函数时能够保持预测空间的几何结构。在相同的最终筛维度下，我们在各自的正则性条件下，为填充估计量与非填充基准（其在每次运行中将筛维度固定）推导出了同阶的预测风险界。对于这两种方案，我们建立了半参数参数的光滑标量泛函的渐近正态性，并证明在线乘子自助法能在预先设定的置信水平下产生渐近有效的置信区间。

    arXiv:2612.49820v1 Announce Type: new  Abstract: We study online estimation and inference using stochastic gradient descent (SGD) for semiparametric models where observations arrive sequentially. The model combines a finite-dimensional parameter of interest with an infinite-dimensional nuisance function approximated by a sieve whose dimension may grow over time. We propose a semiparametric SGD (Semi-SGD) algorithm based on a zero-padding scheme that preserves the prediction-space geometry when new basis functions are introduced. At a common terminal sieve dimension, we derive prediction risk bounds of the same order for the padded estimator and the non-padded benchmark, which holds the sieve dimension fixed within each run, under their respective regularity conditions. For both schemes, we establish asymptotic normality for smooth scalar functionals of the semiparametric parameter and show that the online multiplier bootstrap yields asymptotically valid confidence intervals at predeter
    
[^24]: 回放提升：在共同冲击下学习更新预测

    Replay Boosting: Learning to Update Forecasts under Shared Shocks

    [https://arxiv.org/abs/2612.49791](https://arxiv.org/abs/2612.49791)

    该论文提出“回放提升”方法，通过掩蔽历史结果学习协方差滤波器的误差并将其与表格基础模型结合，在共同冲击下的预测更新任务中相比TabICLv2和TabPFN-3.5分别降低4.4%和3.6%的汇总归一化平方误差。

    

    当结果在不同时间到达时，我们需要多少历史数据才能从首次报告中学习？对于具有共同周期格拉姆矩阵的线性更新，我们以等价数据周期数来表达起始规则的价值，并在对齐高斯冲击下给出了相差一个常数因子的匹配极小极大界。回放提升从协方差滤波器出发，通过掩蔽历史结果来学习其误差，并在周期临近时将该修正与表格基础模型相结合。在仅有20个训练周期的18个面板上，滤波器和回放树单独使用时比TabICLv2多产生5.6%的平方误差，比TabPFN-3.5多产生8.2%的平方误差，这促使我们将这些模型作为组件使用。在跨越八个领域的28个独立留出面板上，回放提升在每次配对比较中使用相同的基础模型预测，将汇总归一化平方误差相对于TabICLv2降低了4.4%，相对于TabPFN-3.5降低了3.6%。增益最高可达6.7%和5.6%。

    arXiv:2612.49791v1 Announce Type: new  Abstract: When outcomes arrive at different times, how much history do we need to learn from the first reports? For linear updates with a common period Gram matrix, we express the value of a starting rule in equivalent periods of data and give a matching minimax bound up to a constant under aligned Gaussian shocks. Replay boosting starts from a covariance filter, learns its errors by masking historical outcomes, and combines the correction with a tabular foundation model as periods close. On 18 panels with only 20 training periods, the filter and replay trees alone incur 5.6% more squared error than TabICLv2 and 8.2% more than TabPFN-3.5, motivating the use of these models as components. On 28 separate held-out panels across eight fields, replay boosting reduces pooled normalized squared error by 4.4% relative to TabICLv2 and 3.6% relative to TabPFN-3.5, using the same foundation predictions in each paired comparison. The gains reach 6.7% and 5.6%
    
[^25]: 当更多实体不等于更多数据：面向噪声横截面数据的共享惊异回归

    When More Entities Are Not More Data: Shared-Surprise Regression for Noisy Cross-Sections

    [https://arxiv.org/abs/2612.49787](https://arxiv.org/abs/2612.49787)

    论文提出共享惊异回归（SSR）方法，证明了在噪声横截面数据中额外实体的价值递减（极小极大误差与有效步数 TN/(N+N*) 成反比），并通过编码器与高斯过程回归相结合，在十一国的股票评估中超越了六个竞争方法中的最强者。

    

    更宽的横截面能告诉我们多少关于下一个横截面的信息？股票、传感器和商店可能共享某种冲击，而这种冲击会改变哪些特征能够预测其结果。在一个平衡的线性高斯模型中，估计响应映射的极小极大平方误差与有效步数 $TN/(N+N^{*})$ 成反比，其中 $T$ 表示步数，$N$ 表示每步的实体数量，$N^{*}$ 是噪声方差比率。因此，额外实体具有递减的价值。在一项探索性的股票实验中，该比率的代理变量比观测数量更能拟合秩相关的学习曲线。我们提出了共享惊异回归（SSR）。一种分割样本的目标函数训练编码器识别哪些特征携带响应，高斯过程回归则预测该响应如何随步骤变化。在为评估保留的十一个国家中，SSR 达到了 0.0902 的平均日秩相关系数，而六个测试的竞争方法中最强者仅为 0.0851。

    arXiv:2612.49787v1 Announce Type: new  Abstract: How much does a wider cross-section tell us about the next one? Stocks, sensors and shops can share a shock that changes which features predict their outcomes. In a balanced linear Gaussian model, the minimax squared error for estimating the response map is inversely proportional to the effective step count $TN/(N+N^{*})$, where $T$ counts steps, $N$ counts entities per step and $N^{*}$ is a noise variance ratio. Additional entities thus have diminishing value. In an exploratory stock experiment, a proxy for this ratio fits learning curves for rank correlation better than the observation count. We propose shared-surprise regression (SSR). A split-sample objective teaches an encoder which features carry a response. Gaussian process regression predicts how that response varies across steps. Across eleven countries reserved for evaluation, SSR reached a mean daily rank correlation of .0902 against .0851 for the strongest of six tested rival
    
[^26]: 面向可解释人工智能的Copula方法——从场景特定敏感性到基于分布的可解释性

    Copulas for Explainable AI -- From Scenario-Specific Sensitivity to Distribution-Based Explainability

    [https://arxiv.org/abs/2612.49757](https://arxiv.org/abs/2612.49757)

    该论文提出了一种基于Copula刻画冻结模型联合输入-输出分布的模型无关全局可解释性框架，在估计一次后即可反复执行场景特定的解释查询而无需重新调用原模型，并从理论上揭示了传统敏感性指标的不足。

    

    理解相互依赖的输入变量的同时变化如何影响人工智能系统的行为，仍然是可解释人工智能（XAI）中的一个核心挑战。本文提出了一个基于Copula表示的模型无关全局可解释性框架，该Copula表示刻画了冻结预测模型的联合输入-输出分布。在从存档的输入-输出观测数据中估计得到该表示后，只要满足充分的统计覆盖和正则性条件，它就能支持重复的场景特定解释查询，而无需对原始模型进行额外评估。该框架能够分析孤立的和同时发生的输入变化、它们对输出分布的影响，以及由此导致的个体决策变化。我们从理论上证明，简化的输入-输出分布和传统的敏感性指标可能包含不充分的信息……

    arXiv:2612.49757v1 Announce Type: cross  Abstract: Understanding how simultaneous changes in dependent input variables affect the behaviour of artificial intelligence systems remains a central challenge in explainable artificial intelligence (XAI).   This paper proposes a model-agnostic framework for global explainability based on a copula representation of the joint input--output distribution of a frozen predictive model. Once estimated from archived input--output observations, this representation supports repeated scenario-specific explanation queries without requiring additional evaluations of the original model, subject to adequate statistical coverage and regularity conditions.   The framework enables the analysis of isolated and simultaneous input variations, their effects on output distributions, and the resulting changes in individual decisions. We demonstrate theoretically that reduced input--output distributions and conventional sensitivity indices may contain insufficient in
    
[^27]: 基础模型后训练的耦合图理论：组合、自训练与推理

    A Coupled-Graph Theory of Foundation-Model Post-Training: Composition, Self-Training, and Inference

    [https://arxiv.org/abs/2612.49660](https://arxiv.org/abs/2612.49660)

    本文提出一种耦合图理论，将后训练系统的参数、数据、激活干预和推理配置统一表示为图上的干预操作，从而对微调组合的顺序效应、自训练的分布演化和推理行为给出定量的数学刻画。

    

    两个微调阶段的先后顺序可以改变模型的预测。当模型生成自己的训练数据时，每一次更新也会改变驱动下一次更新的分布。我们在一个图中表示这些依赖关系，该图上的干预操作可以读取和写入已部署系统的四个组件：参数、数据、激活干预和推理配置。我们利用这种表示来分析组合、自训练和推理。对于两个较短的训练阶段，李括号决定了顺序颠倒时logits的主要变化。在线性化平方损失机制且存在共同插值解的情况下，我们推导出每个训练时间跨度上的顺序差距，并通过跨任务切向核来表达遗忘。在精确模仿条件下，重复过滤通过接受概率的逐次幂对基础分布进行重新加权。我们限定了稀有输出在概率上能够增长的上限，并区分了……

    arXiv:2612.49660v1 Announce Type: cross  Abstract: The order of two fine-tuning stages can change a model's predictions. When a model generates its own training data, each update also changes the distribution that drives the next one. We represent these dependencies in a graph whose interventions read and write four components of a deployed system: parameters, data, activation interventions, and inference configuration. We use this representation to analyse composition, self-training, and inference. For two short training stages, a Lie bracket determines the leading change in logits under order reversal. In the linearised squared-loss regime with a common interpolating solution, we derive the order gap at every training horizon and express forgetting through the cross-task tangent kernel. Under exact imitation, repeated filtering reweights the base distribution by successive powers of the acceptance probability. We bound how much a rare output can gain in probability and distinguish th
    
[^28]: 前十大检查遗漏了什么：跨上下文预算的检索器升级校准

    What Top-10 Checks Miss: Calibrating Retriever Upgrades Across Context Budgets

    [https://arxiv.org/abs/2612.49490](https://arxiv.org/abs/2612.49490)

    该论文提出利用共形风险控制在查询级别校准检索器升级前后的排序选择，解决了仅在大截断处评估会遗漏较小上下文预算下相关证据丢失的问题，从而在控制风险的同时保留更多检索效用。

    

    检索器升级可以在提高平均检索效果的同时，将相关证据移至下游应用可用上下文之外。这给向具有不同上下文预算的应用提供相同排序结果的服务带来了问题。我们使用共形风险控制来校准查询级别在现有排序与候选排序之间的选择。该策略将在任何评估深度上先前成功检索的丢失视为性能退化。在Natural Questions数据集上，在最大截断处的评估遗漏了较小预算下的大多数性能退化。联合校准减少了这些损失，并在相似的观测风险下比随机切换保留了更多的检索效用，尽管经验风险略微超过了目标。在一项探索性问答研究中，该策略比无限制替换保留了更多先前正确的答案，同时保留了其大部分准确率提升。

    arXiv:2612.49490v1 Announce Type: new  Abstract: A retriever upgrade can improve average retrieval effectiveness while moving relevant evidence beyond the context available to a downstream application. This creates a problem for services that supply the same ranking to applications with different context budgets. We use conformal risk control to calibrate a query-level choice between the incumbent and candidate rankings. The policy treats the loss of a previously successful retrieval at any evaluated depth as a regression. On Natural Questions, evaluation at the largest cutoff missed most regressions at smaller budgets. Joint calibration reduced these losses and preserved more retrieval utility than random switching at similar observed risk, although empirical risk narrowly exceeded the target. In an exploratory question-answering study, the policy preserved more previously correct answers than unrestricted replacement while retaining much of its accuracy gain.
    
[^29]: 未知梯度噪声下的遗憾极小极大裁剪

    Regret-Minimax Clipping under Unknown Gradient Noise

    [https://arxiv.org/abs/2612.49485](https://arxiv.org/abs/2612.49485)

    该论文建立了噪声尺度未知下一阶优化器有界坐标步长的遗憾极小极大理论，刻画了裁剪与无尺度成对响应的最优性、极小极大规则的不唯一性及不对称性障碍，并将其扩展到谱约束下推导出行预条件的极小极大规则。

    

    我们研究一阶优化器在噪声尺度未知时应如何将带噪声的观测转化为有界的坐标步长，并给出一个遗憾极小极大理论。在尺度已知时，单次观测的最优值为 $1/2$，由裁剪实现；在尺度未知时，单次观测的最优值为 $1$，两次独立同分布观测的最优值为 $3\sqrt{3}/8$。无尺度的成对响应 $(X+Y)/(|X|+|Y|)$ 达到两次观测的最优值，并在对称噪声下给出 $1/2$；同时极小极大规则并不唯一：在异质对称噪声下，成对响应在 $\operatorname{sign}(X+Y)$ 停滞不前之处仍能取得进展。还存在一个不对称性障碍：每一个尺度已知的极小极大规则都位于一个二次带内，而单一的双点偏斜分布会使所有此类规则在梯度低于 $(\sqrt{5}-2)\sigma$ 时指向上坡方向，且一个奇软裁剪可以达到该阈值。将遗憾准则扩展到谱约束后，我们推导出极小极大行预条件……

    arXiv:2612.49485v1 Announce Type: cross  Abstract: We study how a first-order optimizer should turn noisy observations into bounded coordinate steps when the noise scale is unknown, and give a regret-minimax theory. With a known scale, the one-observation value is $1/2$, attained by clipping; with an unknown scale, it is $1$ for one observation and $3\sqrt{3}/8$ for two i.i.d. observations. The scale-free paired response $(X+Y)/(|X|+|Y|)$ attains the two-observation value and gives $1/2$ under symmetric noise, while the minimax rule is not unique: under heterogeneous symmetric noise the paired response progresses where $\operatorname{sign}(X+Y)$ stalls. An asymmetry barrier holds: every known-scale minimax rule lies in a quadratic band, and a single two-point skew law makes all such rules point uphill for gradients below $(\sqrt{5}-2)\sigma$, with an odd soft clip attaining the threshold. Extending the regret criterion to spectral constraints, we derive a minimax row-preconditioned pol
    
[^30]: 共形过滤下混合检索增益的实证研究

    An Empirical Study of Hybrid Retrieval Gains under Conformal Filtering

    [https://arxiv.org/abs/2612.49484](https://arxiv.org/abs/2612.49484)

    该实证研究发现共形过滤会削弱甚至逆转混合检索相对密集检索的答案率优势，且这一逆转现象对校准集划分敏感，表明检索增益未必能完整传递到用户端。

    

    混合检索相比单纯密集检索能够从语言模型中引出更多答案。但当共形过滤器可以扣留答案时，这些增益中有多少能够真正到达用户？我们在检索增强生成场景下研究这一问题，将初始弃答与生成后被抑制的答案区分开来。在多个问答基准上，混合检索在答案率上通常保持对密集检索的优势，尽管在最严格的事实性目标下差距会缩小。在NewsQA数据集上，过滤器删除了足够多的混合检索答案，以致在更大检索深度下逆转了两种方法的排名。这种逆转对校准集的划分方式较为敏感。使用Claude进行的探索性复现保持了总体优势，但没有重现该逆转现象。BM25与两种神经检索方法相比仍然具有竞争力。通过追踪答案在生成与过滤过程中的变化，本研究揭示了检索优势在何处减弱、消失或改变方向。

    arXiv:2612.49484v1 Announce Type: new  Abstract: Hybrid retrieval can elicit more answers from a language model than dense retrieval alone. How many of those gains reach users when a conformal filter can withhold an answer? We study this question in retrieval-augmented generation by separating initial abstentions from answers suppressed after generation. Across question answering benchmarks, hybrid retrieval generally retains an advantage in answer rate over dense retrieval, although the gap narrows at the strictest factuality target. On NewsQA, the filter removes enough hybrid answers to reverse the ranking at the greater retrieval depth. This reversal is sensitive to the calibration split. An exploratory replication with Claude preserves the aggregate advantage but does not reproduce the reversal. BM25 remains competitive with both approaches. Tracking answers through generation and filtering reveals where a retrieval advantage diminishes, disappears or changes direction.
    
[^31]: 具有随机化分数估计器的DDIM的Wasserstein保证

    Wasserstein guarantees for DDIM with randomized score estimators

    [https://arxiv.org/abs/2612.49447](https://arxiv.org/abs/2612.49447)

    本文为采用随机化分数估计器的DDIM采样器建立了二阶Wasserstein距离保证，证明在固定维度下初始化、提前停止与离散化的联合误差对指数Euler为 $K^{-1}$ 阶、对指数Heun为 $K^{-2}$ 阶，且该理论适用于奇异和多峰的目标分布。

    

    我们研究了带有随机化分数估计器的Ornstein–Uhlenbeck概率流常微分方程（ODE）的两种离散化方法。我们对每个采样器的目标分布与输出分布之间的二阶Wasserstein距离给出了界。我们对条件协方差所施加的条件允许奇异分布和多峰分布作为目标。我们构建了一个时间网格，在该网格上，在固定维度下，初始化、提前停止和离散化的联合贡献对于指数Euler方法为 $K^{-1}$ 阶，对于指数Heun方法为 $K^{-2}$ 阶。这里 $K$ 是步数，并且两种方案都在固定位置上对估计的分数进行精确的时间积分。在一个允许误差随剩余时间成反比增长的常见误差界下，只要误差传播因子保持有界，偏差和中心化误差便分别以 $\log K$ 和 $(\log K)/\sqrt{K}$ 的因子进入误差界。

    arXiv:2612.49447v1 Announce Type: cross  Abstract: We study two discretizations of the Ornstein--Uhlenbeck probability flow ODE with randomized score estimators. We bound the Wasserstein distance of order two between the target and the output law of each sampler. Our condition on the conditional covariance allows both singular and multimodal targets. We construct a time grid on which, at fixed dimension, the joint contribution of initialization, early stopping and discretization is of order $K^{-1}$ for exponential Euler and $K^{-2}$ for exponential Heun. Here $K$ is the number of steps and both schemes integrate the estimated score exactly in time at fixed positions. Under a common error bound allowing growth inversely proportional to the remaining time, the bias and centered error enter with factors $\log K$ and $(\log K)/\sqrt K$, respectively, provided the error propagation factor stays bounded.
    
[^32]: 基于冻结表格基础模型的功能性方差分析回归

    Functional ANOVA Regression with a Frozen Tabular Foundation Model

    [https://arxiv.org/abs/2612.49434](https://arxiv.org/abs/2612.49434)

    本文提出利用冻结的表格基础模型 Kumo Small 构建功能性方差分析回归模型，使预测结果可直接从曲线和曲面中读取，并能提供精确的 Shapley 值及各预测变量的方差贡献解释。

    

    我们使用冻结的表格基础模型 Kumo Small 构建了一个回归模型，其预测结果可以直接从一组曲线和曲面中读取。每次调用 Kumo 仅使用一个或两个预测变量。功能性方差分析在乘积参考分布下将主效应与成对交互效应分离开来。拟合出的函数给出了每一项对个体得分的贡献，同时还能给出精确的 Shapley 值以及每个预测变量在拟合得分方差中所占的份额。我们比较了系数的联合估计与逐次拟合残差两种方法。在包含相关预测变量的模拟实验中，各条曲线上的误差往往相互抵消：即使模型对某个预测变量赋予了过多的重要性、而对另一个预测变量赋予过少，预测误差也几乎没有变化。允许交互作用改善了加州房价的预测，而对威斯康星乳腺癌数据集上的平均对数损失几乎没有影响。

    arXiv:2612.49434v1 Announce Type: cross  Abstract: We use a frozen tabular foundation model, Kumo Small, to build a regression model whose predictions can be read directly from a set of curves and surfaces. Each call to Kumo uses one or two predictors. Functional analysis of variance separates the main effects from the pairwise interactions under a product reference distribution. The fitted functions give the contribution of each term to an individual score. They also give exact Shapley values and each predictor's share of the fitted score variance. We compare joint estimation of the coefficients with successive fitting of residuals. In simulations with correlated predictors, errors in individual curves often offset one another. Prediction error changed little even when the model assigned too much importance to one predictor and too little to another. Allowing interactions improved predictions of California house values and made little difference to average log loss on the Wisconsin br
    
[^33]: 混合法与贝叶斯代入投注的渐近一致性

    Asymptotic (in)consistency of the method of mixtures and Bayesian plug-in betting

    [https://arxiv.org/abs/2612.49406](https://arxiv.org/abs/2612.49406)

    本文证明了在标准正则条件下，混合上鞅的渐近增长率等于e-势的本性上确界，而贝叶斯代入上鞅通常无法匹配这一增长率，仅当先验密度有界（后验众数代入）或e-势函数的某些超水平集为凸（后验均值代入）时才能达到。

    

    混合法和代入法是构造检验上鞅的两种标准方法。我们研究了混合上鞅和各种贝叶斯代入上鞅的渐近（期望）增长率。在一些相当标准的正则条件下，我们发现混合上鞅的渐近（期望）增长率等于e-势（e-power）的本性上确界。在相同的条件下，后验众数代入法和后验均值代入法一般都无法达到这一增长率。只要先验密度有界，后验众数代入上鞅就能达到这一增长率；只要e-势函数的某些超水平集是凸的，后验均值代入上鞅就能达到这一增长率。

    arXiv:2612.49406v1 Announce Type: cross  Abstract: The method of mixtures and the plug-in method are two standard ways to construct test supermartingales. We examine the asymptotic (expected) growth rates of the mixture supermartingale and various Bayesian plug-in supermartingales. Under some fairly standard regularity conditions, we find that the asymptotic (expected) growth rate of the mixture supermartingale is equal to the essential supremum of the e-power. Under the same conditions, neither the posterior mode plug-in nor the posterior mean plug-in matches this growth rate in general. The posterior mode plug-in supermartingale matches this growth rate whenever the density of the prior is bounded and the posterior mean plug-in supermartingale matches this growth rate whenever certain superlevel sets of the e-power function are convex.
    
[^34]: 无穷维贝叶斯反问题的神经测度空间

    Neural Measure Spaces for Bayesian Inverse Problems in Infinite Dimensions

    [https://arxiv.org/abs/2612.49379](https://arxiv.org/abs/2612.49379)

    本文提出了由神经算子生成的神经测度空间，用于逼近无穷维贝叶斯反问题中的后验概率测度，证明了其表达能力并给出了 Wasserstein 距离下的误差控制。

    

    在这项工作中，我们引入了由神经算子生成的神经测度空间，并利用它们来逼近无穷维空间上的概率测度，这些测度出现在带随机场参数的偏微分方程的贝叶斯反问题中。神经测度是通过神经网络映射对参考测度进行前推而得到的参数化概率测度族。当随机输入本身是一个函数时，神经网络被神经算子所取代，神经算子被视为在无穷维空间之间学习函数的工具。由此得到的神经测度空间的定义独立于具体的方程、损失函数或代理模型，因此可以用作概率测度的通用逼近空间。我们证明了这些空间具有足够的表达能力，并且无穷维函数学习的误差估计可以在 Wasserstein 距离下提供误差控制。作为一个关键应用，我们考虑……（原文在此处截断）

    arXiv:2612.49379v1 Announce Type: cross  Abstract: In this work we introduce neural measure spaces generated by neural operators, and we use them to approximate probability measures on infinite-dimensional spaces arising in Bayesian inverse problems for partial differential equations with random field parameters. Neural measures are parametrised families of probability measures obtained as push-forwards of a reference measure through neural network maps. When the random input is itself a function, the networks are replaced by neural operators, which are viewed as a tool of learning functions between infinite-dimensional spaces. The resulting neural measure spaces are defined independently of the specific equation, loss or surrogate, and can be used as general approximation spaces of probability measures. We show that they are expressive enough, and that estimates for function learning in infinite dimensions provide error control in Wasserstein distances. As a key application, we consid
    
[^35]: 最具影响力子集选择问题的快速算法

    A Fast Algorithm for the Most Influential Subset Selection Problem

    [https://arxiv.org/abs/2612.49371](https://arxiv.org/abs/2612.49371)

    该论文提出了贪心影响函数筛选（GIFS）算法，通过在每次迭代中仅对影响函数得分最高的少数样本重新训练模型，结合了影响函数方法的快速性与贪心方法的准确性，在保持与1-GREEDY相当精度的同时大幅提升了最具影响力子集选择问题的求解速度。

    

    对训练数据微小变化的鲁棒性是机器学习模型可信度的一个关键方面。评估这种鲁棒性的一种方法是最具影响力子集选择（MISS）问题。MISS旨在寻找一个由k个训练样本组成的子集，移除该子集会使模型产生最大的变化。目前已提出多种方法来近似求解MISS问题。基于影响函数的方法相对较快，但可能不准确。贪心方法（如1-GREEDY）能提供最先进的结果，但由于需要多次重新拟合模型，速度要慢得多。我们提出了贪心影响函数筛选（GIFS）：一种结合两种方法的算法。在每次迭代中，GIFS仅在影响函数得分最高的前几个样本上重新训练模型。我们提出了数据驱动的规则来确定需要保留的前几个样本的数量，其准确性仍能与1-GREEDY相匹配。在理论上，我们证明了在适当的假设条件下……

    arXiv:2612.49371v1 Announce Type: cross  Abstract: Robustness to small changes in training data is a key aspect of machine learning model trustworthiness. One way to assess such robustness is by the most influential subset selection (MISS) problem. MISS seeks a subset of $k$ training samples whose removal yields the largest change to the model. Several methods have been derived to approximately solve the MISS problem. Influence-function-based methods are relatively fast but potentially inaccurate. Greedy methods, such as 1-GREEDY, provide state-of-the-art results but are much slower due to multiple model refittings. We propose greedy influence function screening (GIFS): an algorithm that combines both approaches. At each iteration, GIFS retrains the model only on the top few samples with the highest influence function scores. We propose data-driven rules for the number of top samples to retain, that still match the accuracy of 1-GREEDY. Theoretically, we prove that under suitable assum
    
[^36]: 指数族识别参数化模型可辨识性的充分条件

    Sufficient Conditions for the Identifiability of Exponential-Family Recognition-Parametrised Models

    [https://arxiv.org/abs/2612.49199](https://arxiv.org/abs/2612.49199)

    本文针对指数族识别参数化模型，建立了潜变量能够从多个观测中被可靠辨识的广泛充分条件，为复杂非线性模型中的统计可辨识性提供了理论保证。

    

    对于动物以及其他仅通过感官体验环境的智能体而言，世界中最相关的属性往往无法被直接测量。相反，这些属性必须从感官输入中被发现和追踪。从统计学角度来看，这些感兴趣的对象因此是潜变量，只能通过它们对直接观测的影响来恢复。因此，它们能否被可靠地发现这一问题，与统计可辨识性问题紧密相关——在缺乏强参数化假设的情况下，这一性质在复杂非线性模型中一直难以证明。本简报建立了广泛的条件，在这些条件下，当统计模型是识别参数化的（即模型由潜变量关于单个观测的条件分布的参数化形式来定义，而非通过生成模型来定义）时，潜变量可以从它们对多个观测的影响中被辨识出来。

    arXiv:2612.49199v1 Announce Type: cross  Abstract: For animals and other agents that experience their environments only through their senses, the most relevant properties of the world are rarely directly measurable. Instead, they must be discovered and tracked from sensory inputs. Statistically, the objects of interest are therefore latent variables, recoverable only through their influence on the direct observations. Thus, the question of whether or not they can be discovered reliably is tightly related to that of statistical identifiability, a property that has been challenging to demonstrate in complex nonlinear models without strong parametric assumptions. This note establishes broad conditions under which latent variables can be identified from their influence on multiple observations, when the statistical model is recognition-parametrised; that is, when the model is defined by parametrised conditionals on the latent given individual observations, rather than through the generativ
    
[^37]: 基于模块化潜空间操作的文本表示去偏方法

    Debiasing Text Representations with Modular Latent-Space Operations

    [https://arxiv.org/abs/2612.48342](https://arxiv.org/abs/2612.48342)

    本文提出模块化潜空间操作（MLOs）流水线，通过“读取器—用户自定义操作器—渲染器”三步架构，将结构化数据上的去偏等概念性预处理操作迁移到预训练编码器的潜空间中，从而实现对文本等非结构化数据表示的去偏。

    

    许多针对结构化数据的预处理技术承载着概念性的含义：它们可以减轻偏见、保护隐私，或估计当某个变量被改变时观测数据会呈现什么样子。然而对于文本、图像或音频等非结构化数据，这类操作很难应用，因为相关概念仅以隐式方式存在于输入中，并且彼此纠缠在一起。我们提出了“模块化潜空间操作”（MLOs），这是一个能够将定义在结构化数据上的去偏操作迁移到预训练编码器潜空间的流水线，从而适用于非结构化数据。MLO流水线由三部分组成：首先是“读取器”（reader），从潜表示中推断出一个结构化状态；其次是一个用户自定义的“操作器”（operator），用于对该状态进行变换；第三是“渲染器”（renderer），将变换后的状态写回潜表示中。这样，概念性的预处理完全封装在一个显式的操作中，该操作可以与……（原文摘要在此处截断）

    arXiv:2612.48342v1 Announce Type: cross  Abstract: Many pre-processing techniques for structured data carry conceptual meaning: they mitigate bias, preserve privacy, or estimate how an observation would look if one of its variables were changed. For text, images, or audio, such operations are hard to apply, because the relevant concepts are only implicitly present in the input and entangled with each other. We propose \emph{modular latent-space operations} (MLOs), a pipeline that translates debiasing operations defined on structured data into the latent space of a pre-trained encoder for unstructured data. The MLO pipeline consists of the \emph{reader} that first infers a structured state from a latent representation, second a user-defined \emph{operator}, which transforms this state, and third the \emph{renderer} that writes the transformed state back into the latent representation. The conceptual pre-processing thus entirely resides in an explicit operation that can be exchanged with
    
[^38]: 测量非二元评分的校准

    Measuring the calibration of non-binary ratings

    [https://arxiv.org/abs/2612.41565](https://arxiv.org/abs/2612.41565)

    本文的核心贡献是证明原本为二元评分置信度校准评估开发的累积统计方法，可以扩展应用于评估非二元评分（如李克特量表和连续评分区间）的置信度校准。

    

    许多评分或评级系统允许使用不局限于二元评级的0和1的取值。例如，李克特量表（整数值）和连续区间都是常见的评分量表。同样，大语言模型（LLM）的响应与真实标准答案之间的散度或相似性通常也会产生连续区间上的结果，而不仅限于0和1。在经典的“校准”概念中，将评分限制为仅0和1是标准做法，因此这些概念显然需要一些扩展，才能处理评分不一定是二元的众多应用场景。校准涉及对评分置信度的估计，例如像LLM这样的机器学习模型可以轻松提供这类置信度。事实证明，为评估二元评分置信水平校准而开发的累积统计方法，可以扩展到评估这种非二元评分置信度的校准。在二元情况下，x%的置信度（其中……（原文摘要至此被截断）

    arXiv:2612.41565v1 Announce Type: cross  Abstract: Many systems of ratings or gradings allow values other than only the 0 and 1 of binary ratings. Likert scales (integer values) and continuous ranges are common scales for ratings, for example. The divergence or similarity between responses from a large language model (LLM) and the ground truth typically yields results on a continuous range, not limited to 0 and 1, too. Limiting ratings to only 0 and 1 is standard in classical conceptions of "calibration," so they clearly require some extensions to handle the many applications in which ratings are not necessarily binary. Calibration involves estimates of confidence in the ratings, such as those that a machine-learned model like an LLM can easily provide. Cumulative statistics developed for assessing the calibration of confidence levels for binary ratings turn out to extend to assessing the calibration of confidence in such non-binary ratings. In the binary case, a confidence of x% (wher
    
[^39]: 基于分布随机森林的个体化预测不确定性

    Individualized predictive uncertainty via distributional random forests

    [https://arxiv.org/abs/2612.19021](https://arxiv.org/abs/2612.19021)

    提出DRF-PI方法，无需参数分布假设和额外数据分割，利用分布随机森林为任意基础模型构建并局部校准个体化预测区间，克服传统共形方法在异质性条件下的覆盖不足与区间过宽问题。

    

    可靠的预测不仅需要知道预测什么，还需要知道每个预测的可信程度。然而，在潜在异质性条件下，以边际覆盖率为目标的共形方法可能在预测最不可靠之处出现覆盖不足，在预测准确之处产生不必要的宽区间，或者两者兼而有之。预训练基础模型虽然能提供分布预测，但缺乏校准保证，且属于黑盒模型，用户无法检查、评估或调整其不确定性估计。我们提出分布随机森林预测区间（DRF-PI），这是一种无需参数化分布假设、可围绕任意基础模型构建预测区间的方法。DRF-PI通过拟合单个森林来构建并局部重新校准区间，无需额外的数据分割或模型拟合。我们的构建使用标量值森林权重来捕捉测试点与训练点之间条件残差分布的相似性。

    arXiv:2612.19021v1 Announce Type: cross  Abstract: Reliable prediction requires knowing not only what to predict but how much to trust each prediction. Yet, under latent heterogeneity, conformal methods targeting marginal coverage can undercover where predictions are least reliable, yield unnecessarily wide intervals where predictions are accurate, or both. Pretrained foundation models offer distributional predictions but lack calibration guarantees and are black boxes, preventing users from inspecting, assessing, or tuning uncertainty estimates.   We propose distributional random forest prediction intervals (DRF-PI), a method for constructing prediction intervals around any base model without parametric distributional assumptions. DRF-PI fits a single forest to construct and locally recalibrate intervals, requiring no additional data splitting or model fitting. Our construction uses scalar-valued forest weights that capture similarity in conditional residual distributions between test
    
[^40]: SDG：面向线性注意力的分块边界状态依赖门控

    SDG: State-Dependent Gating at Chunk Boundaries for Linear Attention

    [https://arxiv.org/abs/2611.26637](https://arxiv.org/abs/2611.26637)

    提出SDG方法，通过在分块边界处依据记忆状态的变化计算逐元素门控，为线性注意力模型提供状态反馈的遗忘机制，同时保持块内并行计算的高效性。

    

    近期的门控线性注意力模型使用状态无关的门控机制，该门控由token表示计算得出，而不直接读取循环记忆。这种设计支持高效的分块计算：序列被划分为连续token组成的块，并在每个块内进行并行计算。然而，即使层中存储的信息不同，相同的token表示仍会产生相同的门控。我们提出了状态依赖门控（SDG），它根据记忆在一个块上的变化计算逐元素门控，并将其应用于块的边界。这在保持每个块内并行计算的同时，为遗忘机制提供了状态反馈。我们为Gated DeltaNet、Kimi Delta Attention、Gated DeltaNet-2和Mamba-3开发了融合内核。我们的理论分析在信号-噪声模型下量化了状态依赖的逐元素门控在重建方面的潜在收益。我们还表明，边界衰减（摘要在此处被截断）

    arXiv:2611.26637v1 Announce Type: cross  Abstract: Recent gated linear attention models use state-independent gates, computed from token representations without directly reading the recurrent memory. This design supports efficient chunkwise computation: sequences are divided into chunks of consecutive tokens, with parallel computation within each chunk. However, the same token representation produces the same gate, even when the layer stores different information. We introduce State-Dependent Gating (SDG), which computes element-wise gates from the change in memory over a chunk and applies them at the chunk boundary. This provides state feedback for forgetting while preserving parallel computation within each chunk. We develop fused kernels for Gated DeltaNet, Kimi Delta Attention, Gated DeltaNet-2, and Mamba-3. Our theoretical analysis quantifies the potential reconstruction benefits of state-dependent, element-wise gating under a signal--noise model. We also show that boundary decay 
    
[^41]: 随机核模态分解：信息、不确定性与条件状态推断

    Stochastic Kernel Mode Decomposition: Information, Uncertainty, and Conditional Regime Inference

    [https://arxiv.org/abs/2611.16874](https://arxiv.org/abs/2611.16874)

    本文提出随机核模态分解的有限高斯坐标实现，并推导出精确判据以刻画当测量质量变化时固定坐标模态信息在何种条件下仍足以进行状态分类与推断。

    

    随机核模态分解将KMD表示与随机模态函数或过程的联合状态条件律相结合。本文研究其有限高斯坐标实现，该实现利用参考模态后验来计算状态概率与条件重构。其核心问题是：随着测量质量的变化，哪些模态信息仍然保持充分。对于在独立变化的已知噪声方差下的中心化高斯状态，当且仅当各类别共享所有互协方差，且类别相关的方差仅出现在该协方差图的孤立坐标上时，固定坐标能量才是充分的。我们将该准则扩展到非零均值情形，并证明在自由变化的相关噪声下，即使是两个不同的中心化状态，也需要完整的二次特征空间才能实现固定的线性对数几率解码器。在固定质量下，一个三状态例子……（原文摘要至此截断）

    arXiv:2611.16874v2 Announce Type: replace-cross  Abstract: Stochastic Kernel Mode Decomposition (sKMD) combines a KMD representation with joint regime-conditioned laws of random mode functions or processes. This paper studies its finite Gaussian coordinate implementation, which uses the reference mode posterior to compute regime probabilities and conditional reconstructions. Its central question is which modal information remains sufficient as measurement quality changes. For centered Gaussian regimes under independently varying known noise variances, fixed coordinate energies are sufficient precisely when the classes share every cross-covariance and class-dependent variances occur only at isolated coordinates of that covariance graph. We extend the criterion to nonzero means and show that, with freely varying correlated noise, even two distinct centered regimes require the complete quadratic feature span for a fixed linear log-odds decoder. At fixed quality a three-regime example has 
    
[^42]: SE(3)上得分引导概率流的最小注意力最优控制与平均场博弈：抛物型得分正则化与时空正则性

    Minimum-Attention Optimal Control and Mean-Field Games for Score-Guided Probability Flows on $\SE$: Parabolic Score Regularization and Space-Time Regularity

    [https://arxiv.org/abs/2611.03278](https://arxiv.org/abs/2611.03278)

    本文为SE(3)上得分引导的概率流提出了受PDE约束的最优控制与平均场博弈框架，借助Brockett最小注意力正则化将得分通量正则化为具有有限Fisher信息的线性抛物型算子，并证明了密度正性、得分有界性以及最优控制的存在性。

    

    我们为有界集合 $M \subset \mathrm{SE}(3) \cong \mathbb{R}^3 \ltimes \mathrm{SO}(3)$ 上的得分引导流建立了一个受偏微分方程约束的最优控制与平均场博弈（MFG）框架。通过带零通量边界的得分扰动连续性方程、扩散强度 $\sigma(t) \ge \sigma_{\min} > 0$ 以及 Brockett 最小注意力正则化（外加 $\varepsilon_0 L^{q_0}$ 惩罚项，$q_0 > 8$）来引导密度演化，得分通量被正则化为具有有限加权 Fisher 信息的线性抛物型算子。由强最大值原理可知 $\rho > 0$，且得分 $s = \nabla_{\mathrm{SE}(3)}\log\rho$ 在 $t=0$ 附近有非零下界（若 $\inf_M \rho_0 > 0$，则在 $t=0$ 处亦然）。左不变磨光算子给出了保持边界的 DiPerna--Lions 交换子估计，并能追踪结构常数 $\{c_{ij}^k\}$。其次，利用直接法证明了最优控制的存在性。我们将最优性条件刻画为 $L_{7\mathrm{D}}u^* = -\Delta_{\mathrm{SE}(3)}u^* - \partial_t^2 u^* = S - \overline{S}_{\…$（摘要原文在此处截断）。

    arXiv:2611.03278v2 Announce Type: replace-cross  Abstract: We develop a PDE-constrained optimal control and Mean-Field Game (MFG) framework for score-guided flows on bounded $M \subset \mathrm{SE}(3) \cong \mathbb{R}^3 \ltimes \mathrm{SO}(3)$. Steering a density via a score-perturbed continuity equation with zero-flux boundaries, $\sigma(t) \ge \sigma_{\min} > 0$, and Brockett's minimum-attention regularization (plus an $\varepsilon_0 L^{q_0}$ penalty, $q_0 > 8$), the score flux regularizes into a linear parabolic operator with finite weighted Fisher information. By the strong maximum principle, $\rho > 0$ and $s = \nabla_{\mathrm{SE}(3)}\log\rho$ is bounded away from $t=0$ (and at $t=0$ if $\inf_M \rho_0 > 0$). Left-invariant mollifiers yield boundary-preserved DiPerna--Lions commutator estimates tracking $\{c_{ij}^k\}$.   Second, the direct method proves control existence. We cast optimality as $L_{7\mathrm{D}}u^* = -\Delta_{\mathrm{SE}(3)}u^* - \partial_t^2 u^* = S - \overline{S}_{\
    
[^43]: 分阶段潘多拉魔盒：成本感知分阶段搜索的保留指数

    The Staged Pandora's Box: Reservation Indices for Cost-Aware Staged Search

    [https://arxiv.org/abs/2611.02722](https://arxiv.org/abs/2611.02722)

    该论文提出了带可收集阶段的分阶段潘多拉魔盒模型，证明了精确的覆盖看涨期权递归可为每个候选者生成保留指数，并证明当该指数超过在职者时推进指数最大的候选者是最优策略。

    

    分阶段搜索通过一系列阶段逐个推进候选者，为每个阶段付费，并以可保留的最佳结果停止。有些阶段只为后续决策提供信息；另一些阶段则产生可以保留的结果。我们将这些选择表述为一个具有指定可收集阶段集合的分阶段潘多拉魔盒问题。当每个候选者的观测值和预期成本仅取决于其自身历史时，我们证明了一个精确的覆盖看涨期权递归为每个候选者生成一个保留指数，并且在该指数超过当前在职者时推进指数最大的候选者是最优策略。同一递归给出了最优值以及每次推进或停止的精确损失。该框架恢复了经典的单阶段搜索、嵌套检查以及全可收集的马尔可夫设置，并且能够为问题变化定价：使某个阶段变为可收集或降低成本，会通过一个显式的覆盖看涨期权超出量（可能为零）来提高问题价值，且可恢复……

    arXiv:2611.02722v2 Announce Type: replace  Abstract: A staged search advances one candidate at a time through a ladder of stages, pays for each stage, and stops with the best result it may keep. Some stages only inform later decisions; others yield a result that can be kept. We formulate these choices as a staged Pandora's box with a designated set of collectable stages. When each candidate's readings and expected costs depend only on its own history, we show that an exact covered-call recursion gives each candidate a reservation index, and that advancing a candidate of largest index while that index exceeds the incumbent is optimal. The same recursion gives the optimal value and the exact loss of every advance or stop. It recovers classical single-stage search, nested inspection and the all-collectable Markov setting, and it prices changes to the problem: making a stage collectable or lowering a cost raises the value by an explicit covered-call overshoot, which can be zero, and resumi
    
[^44]: 面向冻结-解冻贝叶斯优化的成本感知停止：单步前瞻何时足够？

    Cost-Aware Stopping for Freeze-Thaw Bayesian Optimization: When Does One-Step Lookahead Suffice?

    [https://arxiv.org/abs/2610.42085](https://arxiv.org/abs/2610.42085)

    该论文为冻结-解冻贝叶斯优化提出了一种成本感知的EI停止规则，证明其期望效用不低于立即停止，并构建两步前瞻价值下界证书来识别过早停止；实验表明在高成本场景下单步前瞻通常已足够，而低成本场景下修正方法更有价值。

    

    冻结-解冻贝叶斯优化（BO）以可恢复的增量方式评估候选对象，但通常在预算耗尽或收敛性检验时才停止。我们最大化一种不依赖预算的效用函数——即最佳观测得分减去每次增量的成本——并采用单步前瞻：在固定代理模型下推进期望改进（EI）最大的候选对象，一旦没有任何EI超过成本便停止。这一规则称为EI停止，其期望效用从不低于立即停止，但它可能过早停止。我们构建了一个证书——即两步前瞻价值的下界——用以证明此类停止是过早的，且在代理模型下重复这一修正过程从不会降低期望效用。在代理模型下，EI停止在低成本时平均而言是过早的，而在高成本时损失很小。在三个超参数优化基准上，一项预先注册的测试发现，在大多数高成本设置中，EI停止不劣于修正方法，而修正方法在……

    arXiv:2610.42085v1 Announce Type: new  Abstract: Freeze-thaw Bayesian optimization (BO) evaluates candidates in resumable increments but usually stops at a budget or convergence test. We maximize a budget-free utility, the best observed score minus a cost per increment, with a one-step lookahead: advance the candidate with the largest expected improvement (EI) under a fixed surrogate, and stop once no EI exceeds the cost. This rule, EI stopping, never falls below stopping immediately in expected utility, yet it can stop too early. We construct a certificate, a lower bound on the value of two-step lookahead, that proves such a stop premature, and repeating this correction never lowers expected utility under the surrogate. Under the surrogate, EI stops are premature on average at low costs and lose little at high costs. On three hyperparameter optimization benchmarks, a pre-registered test finds EI stopping noninferior to the correction in most high-cost settings, while the correction ga
    
[^45]: 用于变分序贯蒙特卡洛的可微系统重采样

    Differentiable Systematic Resampling for Variational Sequential Monte Carlo

    [https://arxiv.org/abs/2610.12094](https://arxiv.org/abs/2610.12094)

    提出可微系统重采样（DSR），一种温度控制的系统重采样松弛方法，在保持其结构特性并具有可证明的指数收敛偏差的同时，实现了完全梯度流动，且计算开销远低于基于最优传输的方法。

    

    粒子滤波器是非线性状态估计的标准工具，但其重采样步骤是离散的，阻碍了变分序贯蒙特卡洛中基于梯度的学习。我们提出了可微系统重采样（DSR），这是一种对系统重采样的温度控制松弛方法，它在保持系统重采样基于CDF排序的带状结构的同时，实现了完全的梯度流动。当温度趋于零时，DSR收敛到精确的系统重采样，并且我们证明了由此引入的偏差具有逐点指数收敛速率。与基于最优传输的可微重采样方法相比，DSR避免了迭代求解器的使用，计算开销显著更低。在随机动力系统和真实世界手写数据上的实验表明，DSR在滤波和动力学学习方面取得了相当或更优的性能。

    arXiv:2610.12094v1 Announce Type: cross  Abstract: Particle filters are a standard tool for nonlinear state estimation, but their resampling step is discrete, preventing gradient-based learning in variational sequential Monte Carlo. We introduce Differentiable Systematic Resampling (DSR), a temperature-controlled relaxation of systematic resampling, that preserves the CDF-ordered, banded structure of systematic resampling while enabling full gradient flow. DSR converges to exact systematic resampling as the temperature vanishes, and we prove a pointwise exponential convergence rate for the induced bias. Compared to optimal-transport-based differentiable resampling, DSR avoids iterative solvers and has substantially lower computational overhead. Experiments on stochastic dynamical systems and real-world handwriting data show that DSR achieves comparable or superior filtering and dynamics learning performance.
    
[^46]: ToolChain-CRC：共形风险控制对智能体完整运行所能与所不能保证的内容

    ToolChain-CRC: What Conformal Risk Control Does and Does Not Guarantee for Whole Agent Runs

    [https://arxiv.org/abs/2606.18467](https://arxiv.org/abs/2606.18467)

    该论文系统分析了ToolChain-CRC中基于共形风险控制的智能体完整运行门控机制的理论保证，证明了在可交换性条件下其风险上界对所有分数都相同且仅在窗口范围内一致，并指出达到风险目标既不能证明分数的优劣、也无法应对系统变化（如失败率上升而信号不变时无标签数据无法检测出问题）。

    

    arXiv:2606.18467v2 公告类型： replace-cross 摘要：检索文本、调用工具并回答问题的智能体可能在任何一步失败。门控机制仅当某次已完成运行的风险分数较低时才将其释放。ToolChain-CRC 利用共形风险控制（conformal risk control，一种已知方法），依据被作为整体检查的历史运行来设定该阈值。我们探讨这一保证向操作者传达了什么。当历史运行与新运行可交换时，对于任意分数，“被释放但实际失败”的运行比例都是有界的；在没有并列分数的条件下，我们给出了该界的精确值，且该值对所有分数都相同。当可交换的各任务拥有相同数量的运行时（同样在没有并列分数的条件下），我们证明各比例仅在一个窗口范围内一致。因此，达到目标并不能表明某个分数是好的，也不能覆盖系统发生变化的情形。若失败率上升而信号保持不变，无标签数据无法揭示这一点，并且在模拟中所有六种分数在任何设置下都未能达到目标。在四个语言模型智能体（tau2-bench、retail）的日志上，基于原始信号构建的门控在迁移到另一个智能体后超过了……（摘要原文在此处被截断）

    arXiv:2606.18467v2 Announce Type: replace-cross  Abstract: Agents that retrieve text, call tools and answer can fail at any step. A gate releases a finished run only when its risk score is low. ToolChain-CRC sets that cutoff from past runs checked as wholes, by conformal risk control, a known method. We ask what its guarantee tells operators. When past and new runs are exchangeable, the rate of runs that are released and fail is bounded for any score. Without ties we give its exact value, the same for every score. When exchangeable tasks each have the same number of runs, again without ties, we prove the rates agree only within a window. So meeting the target does not show a score is good. Nor does it cover a changed system. If failures rise and signals do not move, unlabelled data cannot show it, and in simulation all six scores then missed the target in every setting. On logs of four language-model agents (tau2-bench, retail), a gate on raw signals, moved to another agent, exceeded a
    
[^47]: 在固定预算下最大化Rollout信息量：工具使用智能体强化学习中树搜索的次模视角

    Maximizing Rollout Informativeness under a Fixed Budget: A Submodular View of Tree Search for Tool-Use Agentic Reinforcement Learning

    [https://arxiv.org/abs/2605.05262](https://arxiv.org/abs/2605.05262)

    该论文将固定预算下的rollout信息量最大化形式化为次模优化问题，并提出基于不确定性感知上置信界（UUCB）的InfoTree树搜索框架，以提升工具使用智能体强化学习在有限预算下的训练效率。

    

    我们将固定预算下的Rollout信息量（RIFB）形式化为一个工具使用rollout集合能够注入到群体相对策略优化（GRPO）中的期望非消失策略梯度质量，并证明任何与预算无关的独立采样器都会遭受崩溃率问题，在整个有限预算区间（B·min(p,1-p)≪1）内于困难提示上保持较高水平。受这一有限预算瓶颈的启发，我们将树扩展对比最大化（覆盖发散的内部子树）形式化为一个具有(1-1/e)贪婪保证的单调次模最大化问题，并构建了不确定性感知上置信界（UUCB）作为受次模启发的经验选择器，它结合了价值利用、访问次数探索、深度归一化的动作词元熵以及成本/深度惩罚。在此基础上，我们提出了InfoTree，这是一个训练时树搜索框架，将UUCB与可学习的组件相结合（摘要在此处截断）。

    arXiv:2605.05262v2 Announce Type: replace-cross  Abstract: We formalize Rollout Informativeness under a Fixed Budget (RIFB) as the expected non-vanishing policy-gradient mass that a tool-use rollout set can inject into Group Relative Policy Optimization (GRPO), and we prove that any budget-agnostic independent sampler suffers a collapse rate that remains high on hard prompts throughout the finite-budget regime ($B\min(p,1-p)\ll 1$). Motivated by this finite-budget bottleneck, we formulate tree-expansion contrast maximization (covering divergent internal subtrees) as a monotone submodular maximization problem with a $(1-1/e)$ greedy guarantee, and construct the Uncertainty-aware Upper Confidence Bound (UUCB) as a submodular-motivated empirical selector combining value exploitation, visit-count exploration, depth-normalized action-token entropy, and cost/depth penalties. Building on this foundation, we present InfoTree, a training-time tree-search framework that couples UUCB with a learn
    
[^48]: 当错误可以带来益处时：策略梯度中不完美奖励的分类

    When Errors Can Be Beneficial: A Categorization of Imperfect Rewards for Policy Gradient

    [https://arxiv.org/abs/2604.25872](https://arxiv.org/abs/2604.25872)

    该论文从理论上对策略梯度优化中的奖励误差进行分类，揭示出不完美的代理奖励不仅可能无害，甚至可以通过防止策略停滞在真实奖励平庸的输出附近而产生益处。

    

    通过强化学习训练语言模型通常依赖于不完美的代理奖励，因为能够精确定义预期行为的真实奖励很少可用。评估代理奖励质量的标准指标，如排序准确率，将错误的奖励视为严格有害的。然而，在这项工作中，我们强调并非所有偏离真实奖励的情况都是等同的。通过理论分析哪些输出在策略梯度优化过程中吸引概率，我们根据奖励误差对真实奖励增长的影响对其进行分类。该分析表明，奖励误差虽然传统上被视为有害，但也可能是无害的，甚至是有益的——它可以防止策略停滞在真实奖励平庸的输出附近。随后，我们提出了该理论的两个实际意义。首先，对于基于人类反馈的强化学习（RLHF），我们……（原文摘要到此截断）

    arXiv:2604.25872v2 Announce Type: replace-cross  Abstract: Training language models via reinforcement learning often relies on imperfect proxy rewards, since ground truth rewards that precisely define the intended behavior are rarely available. Standard metrics for assessing the quality of proxy rewards, such as ranking accuracy, treat incorrect rewards as strictly harmful. In this work, however, we highlight that not all deviations from the ground truth are equal. By theoretically analyzing which outputs attract probability during policy gradient optimization, we categorize reward errors according to their effect on the increase in ground truth reward. The analysis establishes that reward errors, though conventionally viewed as harmful, can also be benign or even beneficial by preventing the policy from stalling around outputs with mediocre ground truth reward. We then present two practical implications of our theory. First, for reinforcement learning from human feedback (RLHF), we de
    
[^49]: 结构化可信学习

    Structured Credal Learning

    [https://arxiv.org/abs/2603.14070](https://arxiv.org/abs/2603.14070)

    本文提出结构化可信学习框架，将协变量偏移与标签不一致两种不确定性来源显式分离，并揭示出协变量会“门控”标签不一致的贡献，导致看似良性的协变量偏移也能显著放大联合不确定性。

    

    现实世界的学习任务常常由于协变量偏移以及噪声或不一致的标签而面临不确定性。然而，现有的鲁棒学习方法将这些效应合并为一个单一的分布不确定性集合。在本工作中，我们提出了一种新颖的结构化可信学习框架，显式地分离这两个不确定性来源。具体而言，我们推导了结构化可信集的全变差直径的几何界，并展示该量如何分解为协变量偏移和期望标签不一致两部分的贡献。这一分解揭示了一种门控效应：协变量调节标签不一致对联合不确定性的贡献程度，使得看似良性的协变量偏移也能显著增加有效不确定性。我们还建立了固定协变量情形下的有限样本集中界，并证明该量可以被高效估计。最后，我们表明……

    arXiv:2603.14070v2 Announce Type: replace-cross  Abstract: Real-world learning tasks often encounter uncertainty due to covariate shift and noisy or inconsistent labels. However, existing robust learning methods merge these effects into a single distributional uncertainty set. In this work, we introduce a novel structured credal learning framework that explicitly separates these two sources. Specifically, we derive geometric bounds on the total variation diameter of structured credal sets and demonstrate how this quantity decomposes into contributions from covariate shift and expected label disagreement. This decomposition reveals a gating effect: covariate modulates how much label disagreement contributes to the joint uncertainty such that seemingly benign covariate shifts can substantially increase the effective uncertainty. We also establish finite-sample concentration bounds in a fixed covariate regime and demonstrate that this quantity can be efficiently estimated. Lastly, we show
    
[^50]: 非比例风险下平均风险的高效且无偏学习

    Efficient and Debiased Learning of Average Hazard Under Non-Proportional Hazards

    [https://arxiv.org/abs/2602.13475](https://arxiv.org/abs/2602.13475)

    该论文提出一个半参数双重稳健框架，实现了非比例风险情形下协变量调整平均风险（AH）的高效估计与有效的√n推断，为比例风险假设不成立时的因果效应估计提供了可靠的替代方案。

    

    Cox比例风险模型产生的风险比是汇总治疗效果的常用指标。然而，当风险非成比例时，风险比可能失去稳定的因果解释并变得依赖于具体研究，因为它实际上是用由随访时长和删失机制决定的权重来平均时变效应。我们考虑将平均风险（AH）作为替代的因果估计量：它是一个人群水平的人时事件率，在不假设比例风险的情况下仍然具有良好的定义和可解释性。尽管AH可以通过非参数方法进行估计，且已有回归式的调整方法被提出，但现有方法并未为灵活的高维冗余参数估计提供具有有效√n推断的通用框架。我们通过开发一个半参数、双重稳健的协变量调整AH框架来填补这一空白。我们在非参数模型中建立了AH的路径可微性……

    arXiv:2602.13475v2 Announce Type: replace-cross  Abstract: The hazard ratio from the Cox proportional hazards model is a ubiquitous summary of treatment effect. However, when hazards are non-proportional, the hazard ratio can lose a stable causal interpretation and become study-dependent because it effectively averages time-varying effects with weights determined by follow-up and censoring. We consider the average hazard (AH) as an alternative causal estimand: a population-level person-time event rate that remains well-defined and interpretable without assuming proportional hazards. Although AH can be estimated nonparametrically and regression-style adjustments have been proposed, existing approaches do not provide a general framework for flexible, high-dimensional nuisance estimation with valid sqrt{n} inference. We address this gap by developing a semiparametric, doubly robust framework for covariate-adjusted AH. We establish pathwise differentiability of AH in the nonparametric mode
    
[^51]: 有限状态平均场博弈族的算子学习

    Operator Learning for Families of Finite-State Mean-Field Games

    [https://arxiv.org/abs/2602.13169](https://arxiv.org/abs/2602.13169)

    提出了一种求解参数化有限状态平均场博弈族的算子学习框架，无需重新训练即可泛化到新的初始分布和成本，并基于流映射的正则性结果提供了逼近误差、参数复杂度和泛化性能的理论保证。

    

    有限状态平均场博弈作为大型相互作用粒子系统的极限而出现，并由MFG系统所控制——这是一个耦合的正向-反向微分方程，由描述群体分布的正向Kolmogorov-Fokker-Planck（KFP）方程和定义价值函数的反向Hamilton-Jacobi-Bellman（HJB）方程组成。高效求解MFG系统具有挑战性，因为每个系统的结构取决于参与者的初始分布以及博弈的运行成本和终端成本。我们提出了一个算子学习框架，用于求解参数化的MFG族，使得面对新的初始分布和成本时无需重新训练即可实现泛化。基于对相应MFG系统所定义的流映射的新颖正则性结果，我们为该方法的逼近误差、参数复杂度和泛化性能提供了理论保证。

    arXiv:2602.13169v2 Announce Type: replace-cross  Abstract: Finite-state mean-field games (MFGs) arise as limits of large interacting particle systems and are governed by an MFG system, a coupled forward-backward differential equation consisting of a forward Kolmogorov-Fokker-Planck (KFP) equation describing the population distribution and a backward Hamilton-Jacobi-Bellman (HJB) equation defining the value function. Solving MFG systems efficiently is challenging, with the structure of each system depending on an initial distribution of players and the running and terminal costs of the game. We propose an operator learning framework that solves parametric families of MFGs, enabling generalization without retraining for new initial distributions and costs. We provide theoretical guarantees on the approximation error, parametric complexity, and generalization performance of our method, based on a novel regularity result for an appropriately defined flow map corresponding to an MFG system.
    
[^52]: 数据可靠性评分

    Data Reliability Scoring

    [https://arxiv.org/abs/2510.17085](https://arxiv.org/abs/2510.17085)

    提出了一种无需真实数据即可为数据集进行可靠性评分的 Gram 行列式评分方法，该方法具有实验无关性，即无论依赖何种统计实验结果都能给出一致的可靠性排名。

    

    如何在没有真实值的情况下评估数据集的可靠性？我们提出了一个针对来自潜在策略性来源的数据集进行可靠性评分的问题。真实数据是不可观测的，但我们能观察到依赖于这些真实数据的某个未知统计实验的结果。为了对可靠性进行基准衡量，我们定义了基于真实值的排序，用以刻画所报告数据偏离真实值的程度。随后，我们提出了 Gram 行列式评分，该评分衡量由描述观测数据与实验结果经验分布的向量所张成的体积。我们证明该评分保持了若干基于真实值的可靠性排序，并且在缩放意义下唯一地保证：无论依赖何种实验，数据集的可靠性排名都保持一致——我们将这一性质称为“实验无关性”（experiment agnosticism）。我们通过合成数据和就业数据对 Gram 行列式评分进行了展示，并在合成嵌入和 CIFAR-10 数据上对其进行了考察（摘要在此处截断）。

    arXiv:2510.17085v3 Announce Type: replace  Abstract: How can we assess the reliability of a dataset without access to ground truth? We introduce the problem of reliability scoring for datasets collected from potentially strategic sources. The true data are unobserved, but we see outcomes of an unknown statistical experiment that depends on them. To benchmark reliability, we define ground-truth-based orderings that capture how much reported data deviate from the truth. We then propose the Gram determinant score, which measures the volume spanned by vectors describing the empirical distribution of the observed data and experiment outcomes. We show that this score preserves several ground-truth-based reliability orderings and, uniquely up to scaling, yields the same reliability ranking of datasets regardless of the experiment -- a property we term experiment agnosticism. Synthetic and employment data illustrate the Gram determinant score. On synthetic embeddings and CIFAR-10, we examine a
    
[^53]: Median2Median：CT图像中结构化噪声的零样本抑制

    Median2Median: Zero-shot Suppression of Structured Noise in CT Images

    [https://arxiv.org/abs/2510.01666](https://arxiv.org/abs/2510.01666)

    提出Median2Median（M2M）零样本去噪框架，通过局部方向插值和广义中值滤波从单一含噪CT图像构建伪独立图像对，有效抑制具有各向异性相关性的结构化噪声。

    

    图像去噪是医学成像中的一个基础问题。然而，临床CT图像常常受到具有强各向异性相关性的结构化噪声的降质影响，这对现有方法而言仍然是一个挑战。大多数数据驱动的方法依赖于拥有高质量标签的大规模数据集，但它们往往存在泛化能力受限的问题。现有的零样本方法虽然避免了这种数据依赖，但它们主要仅在独立同分布（i.i.d.）噪声假设下才有效。为弥补这一空白，我们提出了Median2Median（M2M），一个专为结构化噪声设计的零样本去噪框架。M2M引入了一种新颖的采样模式，通过局部方向插值和广义中值滤波，从单个含噪输入中构建伪独立的图像对。结合相位感知的去噪流水线和量身定制的优化策略，M2M实现了有效的Noise2Noise式训练。

    arXiv:2510.01666v2 Announce Type: replace-cross  Abstract: Image denoising is a fundamental problem in medical imaging. However, clinical CT images are often degraded by structured noise with strong anisotropic correlations, which remains challenging for existing methods. Most data-driven approaches rely on large-scale datasets with high-quality labels, yet they often suffer from limited generalization. Existing zero-shot methods avoid this data dependency, but they are primarily effective under independent and identically distributed (i.i.d.) noise assumptions. To address this gap, we propose Median2Median (M2M), a zero-shot denoising framework designed for structured noise. M2M introduces a novel sampling pattern that constructs pseudo-independent image pairs from a single noisy input via local directional interpolation and generalized median filtering. Coupled with a phase-aware denoising pipeline and a tailored optimization strategy, M2M enables effective Noise2Noise-style training
    
[^54]: 多试次源分离的监督随机梯度算法

    Supervised Stochastic Gradient Algorithms for Multi-Trial Source Separation

    [https://arxiv.org/abs/2508.20618](https://arxiv.org/abs/2508.20618)

    该论文提出SISR算法，一种可联合优化统计独立性与监督标签预测的随机源分离方法，在脑电运动想象数据解码中达到与CSP+LDA基线相当的准确率，同时具备更好的可解释性。

    

    从混合观测中恢复源信号是信号处理和时间序列分析中的一个基本逆问题。将这些技术与源独立性约束和监督标签相结合仍然困难重重，通常需要对监督目标施加限制性假设或修改底层源分离更新规则。在此，我们提出了SISR（监督独立源恢复），这是一种随机源分离算法，可联合优化统计独立性和对监督行为或任务标签的预测。以解码神经信号作为该问题的典型示例，我们将SISR应用于脑电图（EEG）运动想象数据，在展示该模型可解释性优势的同时，实现了与标准线性解码基线CSP+LDA相当的解码准确率。

    arXiv:2508.20618v2 Announce Type: replace  Abstract: Recovering sources from mixed observations is a fundamental inverse problem in signal processing and time series analysis. Tailoring these techniques with constraints of source independence and supervision labels remains difficult, often requiring restrictive assumptions on the supervised objective or modification of the underlying source-separation update. Here, we introduce SISR (Supervised Independent Source Recovery), a stochastic source separation algorithm that jointly optimizes for statistical independence and prediction of a supervised behavioral or task label. With decoding neural signals as a prime example of this problem, we apply SISR to electroencephalography (EEG) motor-imagery data, showcasing this model's explainability advantage while achieving decoding accuracy competitive with CSP+LDA, the standard linear decoding baseline.
    
[^55]: 实直线上分布的Wasserstein空间中的重心模型聚合及基于变分方法的一致性研究

    Barycentric model aggregation in the Wasserstein space of distributions on the real line and a variational approach to consistency

    [https://arxiv.org/abs/2507.11719](https://arxiv.org/abs/2507.11719)

    本文提出了一个在实直线上分布的Wasserstein空间中进行模型聚合的数据驱动重心校准框架，并借助基于Γ-收敛的变分方法证明了该聚合方案的一致性、最优权重与重心的收敛速率（含标准参数速率）以及渐近正态性。

    

    我们研究了实直线上概率测度的Wasserstein空间中的模型聚合问题。给定一个固定的有限候选概率模型集合，我们考虑相应的Wasserstein重心类，并开发了一个数据驱动的校准框架，其中聚合权重通过统计方法从与目标分布相关的经验信息中学习得到。基于Γ-收敛的变分视角，我们建立了所得聚合方案的一致性，证明在温和条件下经验极小值点收敛于实际问题的极小值点，相应的重心估计量亦然。在额外的正则性假设下，我们推导了估计的最优权重、所导出的重心以及相关逼近风险的收敛速率，其中包括标准的参数化速率。我们进一步建立了渐近正态性。

    arXiv:2507.11719v3 Announce Type: replace-cross  Abstract: We study the problem of model aggregation within the Wasserstein space for probability measures on the real line. Given a fixed finite collection of candidate probability models, we consider the associated class of Wasserstein barycenters and develop a data-driven calibration framework in which the aggregation weights are statistically learned from empirical information associated with a target distribution. From a variational perspective based on $\Gamma$-convergence, we establish consistency of the resulting aggregation scheme, showing that empirical minimizers converge to the minimizers of the actual problem, along with the associated barycentric estimators, under mild conditions. Under additional regularity assumptions, we derive convergence rates for the estimated optimal weights, the induced barycenter, and the associated approximation risk, including the standard parametric rate. We further establish asymptotic normality
    
[^56]: 似然函数的蒙特卡洛与拟蒙特卡洛积分

    Monte Carlo and quasi-Monte Carlo integration for likelihood functions

    [https://arxiv.org/abs/2506.21733](https://arxiv.org/abs/2506.21733)

    该论文比较了蒙特卡洛与拟蒙特卡洛方法在估计后验归一化常数时的误差，给出了误差对样本量、积分预算与维度联合依赖的界，并证明当维度以对数速率增长时，多项式级积分预算即可保证两种方法的相对一致性。

    

    我们比较了当被积函数随样本量 $n$ 增大而集中时，蒙特卡洛（MC）与确定性拟蒙特卡洛（QMC）对后验归一化常数的近似。为避免质量可忽略的区域，我们将积分区域限制在以极大似然估计为中心、随 $n$ 自适应收缩的立方体内。我们推导的误差界保留了样本量 $n$、积分预算 $m$ 和维度 $p$ 三者之间的联合依赖关系。对于固定维度，我们得到了 MC 相对误差界为 $O_{\mathbb P}(\log(n)^{p/4}/\sqrt m)$、QMC 相对误差界为 $D_m^\star\log(n)^{p/2}$（其中 $D_m^\star$ 为星偏差），从而表明两种方法的误差均随维度扩展。对于维度增长的情形，我们证明了当 $p=o(\log n/\log\log n)$ 时，多项式级的积分预算 $m=\lceil n^\kappa\rceil$（$\kappa>0$）即可使两种方法达到相对一致性。最后，我们证明了在这两种情形下……（摘要在此处截断）

    arXiv:2506.21733v2 Announce Type: replace-cross  Abstract: We compare Monte Carlo (MC) and deterministic quasi-Monte Carlo (QMC) approximations to posterior normalizing constants when the integrand concentrates as the sample size $n$ increases. We restrict the region of integration to an adaptively sized shrinking cube (in $n$) centered at the maximum likelihood estimate to avoid regions of negligible mass. The error bounds we derive retain the joint dependence on sample size $n$, integration budget $m$ and dimension $p$. For fixed dimension, we obtain relative error bounds of orders $O_{\mathbb P}(\log(n)^{p/4}/\sqrt m)$ for MC and $D_m^\star\log(n)^{p/2}$ for QMC, where $D_m^\star$ is the star discrepancy, thus showing that the error of both methods scale with dimensionality. For growing dimension, we prove that polynomial budgets $m=\lceil n^\kappa\rceil$, for $\kappa>0$, give relative consistency for both methods when $p=o(\log n/\log\log n)$. Finally, we show that for either regim
    
[^57]: 固定带宽高斯核下的错定谱算法具有极小极大最优性

    Misspecified Spectral Algorithms with Fixed-Bandwidth Gaussian Kernels Are Minimax Optimal

    [https://arxiv.org/abs/2501.10870](https://arxiv.org/abs/2501.10870)

    固定带宽高斯核为错定谱算法提供了对模型错定的普遍鲁棒性，使其在非参数回归中以指数衰减的正则化参数达到极小极大最优速率，且无需知道函数光滑度。

    

    我们研究了在两个非参数回归问题中使用固定带宽高斯核的错定谱算法，其中真实函数属于Sobolev空间：从单一分布学习以及在分布偏移下学习。虽然错定谱算法的极小极大最优性已被确立，但现有的保证通常仅限于非饱和状态。首先，我们通过证明固定带宽高斯核允许任何谱算法在正则化参数以指数速度衰减时达到极小极大最优速率，展示了此类核对模型错定提供了普遍的鲁棒性。这一结果将最优性与算法的资格解耦，且不需要对高斯核施加任何条件。我们还展示了一个训练与验证过程在不知道光滑度的情况下可以达到相同的速率。随后我们探讨了……（摘要在此处截断）

    arXiv:2501.10870v3 Announce Type: replace-cross  Abstract: We study misspecified spectral algorithms with fixed-bandwidth Gaussian kernels in two problems of nonparametric regression with true functions in Sobolev spaces: learning from a single distribution and learning under distribution shift. While minimax optimality of misspecified spectral algorithms has been established, existing guarantees are typically restricted to the non-saturation regime. First, we demonstrate that fixed-bandwidth Gaussian kernels provide universal robustness to model misspecification by showing that such kernels allow any spectral algorithm to attain minimax optimal rates, provided the regularization parameter decays exponentially. This result decouples optimality from the algorithm's qualification and does not require any condition on the Gaussian kernel. We also show that a training and validation procedure attains the same rates without knowing the smoothness. We then explore robust learning in the conc
    
[^58]: 隐私保护的动态产品组合选择

    Privacy-Preserving Dynamic Assortment Selection

    [https://arxiv.org/abs/2410.22488](https://arxiv.org/abs/2410.22488)

    本文提出一种基于MNL赌臂模型的隐私保护动态产品组合选择框架，通过为MNL赌臂量身定制的新型目标扰动技术将校准噪声注入用户效用估计，严格证明该策略满足联合差分隐私并达到接近最优的遗憾界。

    

    随着对个性化产品组合推荐需求的日益增长，对数据隐私的担忧也不断加剧，凸显出对有效隐私保护策略的迫切需求。本文提出了一种基于多项Logit（MNL）赌臂模型的隐私保护动态产品组合选择新框架。我们的方法采用扰动上置信界方法，将校准噪声融入用户效用估计中，在确保强健隐私保护的同时平衡探索与利用。我们严格证明了该策略满足联合差分隐私（JDP），相比传统差分隐私，JDP更适合动态环境，能够有效缓解推断攻击的风险。这一分析建立在一种为MNL赌臂模型量身定制的新型目标扰动技术之上，该技术本身也具有独立的研究价值。在理论方面，我们推导出了接近最优的遗憾界……

    arXiv:2410.22488v2 Announce Type: replace-cross  Abstract: With the growing demand for personalized assortment recommendations, concerns over data privacy have intensified, highlighting the urgent need for effective privacy-preserving strategies. This paper presents a novel framework for privacy-preserving dynamic assortment selection using the multinomial logit (MNL) bandits model. Our approach employs a perturbed upper confidence bound method, integrating calibrated noise into user utility estimates to balance between exploration and exploitation while ensuring robust privacy protection. We rigorously prove that our policy satisfies Joint Differential Privacy (JDP), which better suits dynamic environments than traditional differential privacy, effectively mitigating inference attack risks. This analysis is built upon a novel objective perturbation technique tailored for MNL bandits, which is also of independent interest. Theoretically, we derive a near-optimal regret bound of $\tilde
    
[^59]: 光滑自适应假设迁移学习

    Smoothness Adaptive Hypothesis Transfer Learning

    [https://arxiv.org/abs/2402.14966](https://arxiv.org/abs/2402.14966)

    本文提出了光滑自适应迁移学习（SATL）算法，通过在两个阶段均采用高斯核，使估计器能够适应目标/源及其偏移函数的未知光滑性。

    

    许多现有的基于核的两阶段假设迁移学习算法在不同阶段均采用相同的核正则化，并依赖于函数的已知光滑性来实现最优性。因此，在实践中，它们未能适应目标/源及其偏移之间的变化和未知光滑性。本文通过提出光滑自适应迁移学习（SATL），一个基于两阶段核岭回归（KRR）的算法，解决了这些问题。我们首先证明，在目标专用KRR学习中采用错误指定的固定带宽高斯核可以实现极小化最优性，并推导出一种适应未知Sobolev光滑性的自适应过程。利用这些结果，SATL在两阶段均采用高斯核，以使估计量能够适应目标/源及其偏移函数的未知光滑性。我们推导了学习问题在过量风险中的极小值下限，并表明

    arXiv:2402.14966v1 Announce Type: cross  Abstract: Many existing two-phase kernel-based hypothesis transfer learning algorithms employ the same kernel regularization across phases and rely on the known smoothness of functions to obtain optimality. Therefore, they fail to adapt to the varying and unknown smoothness between the target/source and their offset in practice. In this paper, we address these problems by proposing Smoothness Adaptive Transfer Learning (SATL), a two-phase kernel ridge regression(KRR)-based algorithm. We first prove that employing the misspecified fixed bandwidth Gaussian kernel in target-only KRR learning can achieve minimax optimality and derive an adaptive procedure to the unknown Sobolev smoothness. Leveraging these results, SATL employs Gaussian kernels in both phases so that the estimators can adapt to the unknown smoothness of the target/source and their offset function. We derive the minimax lower bound of the learning problem in excess risk and show that
    
[^60]: 重尾噪声与协变量下鲁棒深度学习的统计保证

    Statistical guarantees for Robust deep learning under heavy-tailed noise and covariates

    [https://arxiv.org/abs/2009.06202](https://arxiv.org/abs/2009.06202)

    本文为重尾噪声和弱矩假设协变量条件下基于Lipschitz鲁棒损失训练的深度神经网络提供了严格的Oracle不等式统计保证，并明确刻画了估计—逼近（鲁棒性—效率）之间的权衡。

    

    鲁棒损失函数被广泛应用于深度学习流程中，以降低对离群点、重尾分布及其他形式数据损坏的敏感性。本文通过提供统计保证来支持这些经验性发现。我们针对在包括前馈神经网络在内的非凸函数类上使用Lipschitz损失进行经验风险最小化，推导出了Oracle不等式。我们的结果仅需要对协变量施加弱矩条件假设，同时在Oracle比较中与噪声分布无关。我们还通过使用Lipschitz代理损失进行训练来研究非Lipschitz的目标损失。所得到的界为原始目标风险提供了保证，并明确刻画了估计与逼近之间的权衡，这与经典的统计鲁棒性—效率观点相一致。该框架涵盖了Huber类型的方法，并可扩展到更一般的损失函数。在重尾损坏数据下的数值实验验证了理论结果。

    arXiv:2009.06202v2 Announce Type: replace-cross  Abstract: Robust loss functions are widely used in deep-learning pipelines to reduce sensitivity to outliers, heavy tails, and other forms of data corruption. In this paper, we support these empirical findings by providing statistical guarantees. We derive oracle inequalities for empirical risk minimization with Lipschitz losses over nonconvex function classes, including feedforward neural networks. Our results only require weak moment assumptions on the covariates, while remaining noise-agnostic in the oracle comparison. We also study non-Lipschitz target losses through training with Lipschitz surrogates. The resulting bounds provide guarantees for the original target risk and make explicit the estimation--approximation tradeoff, in accordance with the classical statistical robustness--efficiency perspective. The framework recovers Huber-type procedures and extends to more general losses. Numerical experiments under heavy-tailed corrupt
    
[^61]: 加速梯度时序差分学习

    Accelerated Gradient Temporal Difference Learning

    [https://arxiv.org/abs/1611.09328](https://arxiv.org/abs/1611.09328)

    本文提出了一族新的加速梯度时序差分（ATD）方法，在仅需最小二乘方法一小部分计算和存储的情况下实现相近的数据效率，同时显著降低参数敏感性并在期望更新中保持TD不动点。

    

    时序差分（TD）方法家族涵盖了一个范围，从计算上节省的线性方法（如TD(λ)）到数据高效的最小二乘方法。最小二乘方法通过直接计算TD解来充分利用可用数据，因此不需要调整通常高度敏感的学习率参数，但需要二次方级别的计算和存储开销。近期的算法发展产生了若干次二次复杂度的方法，这些方法使用最小二乘TD解的近似，但会引入偏差。在本文中，我们提出了一族新的加速梯度TD（ATD）方法，它们：（1）以极少的计算和存储开销提供与最小二乘方法类似的数据效率优势；（2）与线性TD方法相比显著降低了参数敏感性；（3）在期望更新中保持TD不动点。我们通过期望更新的收敛性证明来阐述这些主张。

    arXiv:1611.09328v3 Announce Type: replace  Abstract: The family of temporal difference (TD) methods span a spectrum from computationally frugal linear methods like TD($\LL$) to data efficient least squares methods. Least square methods make the best use of available data directly computing the TD solution and thus do not require tuning a typically highly sensitive learning rate parameter, but require quadratic computation and storage. Recent algorithmic developments have yielded several sub-quadratic methods that use an approximation to the least squares TD solution, but incur bias. In this paper, we propose a new family of accelerated gradient TD (ATD) methods that (1) provide similar data efficiency benefits to least-squares methods, at a fraction of the computation and storage (2) significantly reduce parameter sensitivity compared to linear TD methods, and (3) preserve the TD fixed point in the expected update. We illustrate these claims with a proof of convergence of the expected 
    
[^62]: 用于三维磁共振图像中基于学习的膝关节软骨分割的语义上下文森林

    Semantic Context Forests for Learning-Based Knee Cartilage Segmentation in 3D MR Images

    [https://arxiv.org/abs/1307.2965](https://arxiv.org/abs/1307.2965)

    本文提出一种基于语义上下文森林的迭代多类学习方法，通过利用骨与软骨间的空间上下文约束以及解剖标志点距离特征，实现三维MR图像中股骨、胫骨和髌骨软骨的同时自动分割。

    

    从三维磁共振图像中自动分割人体膝关节软骨是一项有用且具有挑战性的任务，因为软骨呈薄层结构、边界弥散且强度不均匀。本文提出了一种迭代式多类别学习方法，可同时分割股骨、胫骨和髌骨软骨，该方法有效利用了骨骼与软骨之间以及不同软骨之间的空间上下文约束。首先，基于软骨仅生长于相应骨表面特定区域这一事实，我们不仅提取到骨表面的距离特征，更有意义的是，还提取到骨表面上密集配准的解剖标志点的距离特征。其次，我们引入了一组迭代式判别分类器，在每次迭代中，由先前学习得到的分类器所导出的类别置信度图构建概率比较特征……

    arXiv:1307.2965v3 Announce Type: replace-cross  Abstract: The automatic segmentation of human knee cartilage from 3D MR images is a useful yet challenging task due to the thin sheet structure of the cartilage with diffuse boundaries and inhomogeneous intensities. In this paper, we present an iterative multi-class learning method to segment the femoral, tibial and patellar cartilage simultaneously, which effectively exploits the spatial contextual constraints between bone and cartilage, and also between different cartilages. First, based on the fact that the cartilage grows in only certain area of the corresponding bone surface, we extract the distance features of not only to the surface of the bone, but more informatively, to the densely registered anatomical landmarks on the bone surface. Second, we introduce a set of iterative discriminative classifiers that at each iteration, probability comparison features are constructed from the class confidence maps derived by previously learned
    
[^63]: 不考虑图骨架的组合因果赌博机

    Combinatorial Causal Bandits without Graph Skeleton. (arXiv:2301.13392v2 [cs.LG] UPDATED)

    [http://arxiv.org/abs/2301.13392](http://arxiv.org/abs/2301.13392)

    本文研究了在二值一般因果模型和BGLMs上不考虑图骨架的组合因果赌博机问题，提出了可在BGLMs上实现的无需图骨架的遗憾最小化算法，达到了与依赖于图结构的最先进算法相同的渐进遗憾率$O(\sqrt{T}\ln T)$。

    

    在组合因果赌博机问题中，学习代理在每一轮选择一组变量进行干预，收集观测变量的反馈以最小化期望遗憾或样本复杂度。先前的工作研究了一般因果模型和二值广义线性模型（BGLMs）中的问题。但是，它们都需要先验知识来构建因果关系图。本文研究了在二值一般因果模型和BGLMs上不考虑图骨架的组合因果赌博机问题。我们首先在一般因果模型上提供了累积遗憾的指数下限。然后，我们设计了一种无需图骨架来实现BGLMs的遗憾最小化算法，表明它仍然达到$O(\sqrt{T}\ln T)$的期望遗憾。这个渐进的遗憾率与依赖于图结构的最先进算法相同。

    In combinatorial causal bandits (CCB), the learning agent chooses a subset of variables in each round to intervene and collects feedback from the observed variables to minimize expected regret or sample complexity. Previous works study this problem in both general causal models and binary generalized linear models (BGLMs). However, all of them require prior knowledge of causal graph structure. This paper studies the CCB problem without the graph structure on binary general causal models and BGLMs. We first provide an exponential lower bound of cumulative regrets for the CCB problem on general causal models. To overcome the exponentially large space of parameters, we then consider the CCB problem on BGLMs. We design a regret minimization algorithm for BGLMs even without the graph skeleton and show that it still achieves $O(\sqrt{T}\ln T)$ expected regret. This asymptotic regret is the same as the state-of-art algorithms relying on the graph structure. Moreover, we sacrifice the regret t
    

