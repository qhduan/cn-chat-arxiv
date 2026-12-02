# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Auditing Geometric Change in Grokking: Centroid Configuration versus Within-Class Geometry](https://arxiv.org/abs/2612.02402) | 该论文通过将激活分解为类质心与类内残差并分别进行干预和跨检查点重组，证明grokking过程中PH维数等几何统计量的变化主要源于类质心构型的改变，而非类内几何的变化。 |
| [^2] | [Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning](https://arxiv.org/abs/2612.02345) | 本文提出测地张量扩散（GTD）算法，通过在 k 近邻图上沿测地最短路径模拟随机游走并结合密度归一化校正，以简单且可扩展的方式估计数据集每一点处的局部黎曼度量张量，从而在弯曲流形数据上提供更可靠的距离度量。 |
| [^3] | [Alignment and Convergence Analyses of Gradient Flow in Two-Layer Convolutional Neural Networks](https://arxiv.org/abs/2612.02304) | 该论文通过对带求和池化的两层ReLU卷积网络梯度流动力学的分析，证明了训练早期激活信号块的滤波器会依据第二层权重符号与信号轴对齐至指定余弦值，为理解神经网络学会提取信号、忽略噪声提供了理论依据。 |
| [^4] | [Velocity Re-estimation Amplifies Motion Forecasting Errors under Tracking Noise](https://arxiv.org/abs/2612.02303) | 该研究揭示了在跟踪噪声下，速度重估计及其导出的加速度对运动预测的破坏远大于位置扰动（mAP相对下降28.1%对4.0%），并且证明通过在干净与受污染轨迹的等比例混合数据上训练，无需修改架构即可显著提升鲁棒性。 |
| [^5] | [Copied and Perturbed: A String-Based Likelihood-Ratio Membership Inference Attack on LLM In-Context Table Synthesis](https://arxiv.org/abs/2612.02259) | 该论文提出了String-LRA攻击方法，通过检测LLM生成表格数据时对目标记录字符串的复制及微小数值扰动行为，实现了比传统特征空间攻击更有效的隐私成员推断。 |
| [^6] | [STORK: STeps Or Reduced-precision Kernels?](https://arxiv.org/abs/2612.02199) | 该论文证明扩散采样器的精确ELBO可跨步分离，并推导出定量规律表明重用全精度采样时间表会按因子 $1+CV^2(\sqrt{\tilde r})$ 放大误差界，从而为近似去噪器是否需要专属采样时间表、以及在固定计算预算下应选择更多低精度步数还是更少全精度步数提供了理论依据。 |
| [^7] | [Coherent Amortized Evidence Synthesis for Hierarchical Bayesian Models](https://arxiv.org/abs/2612.02128) | 提出 CAMEL 框架，通过学习每组对数边际证据的有限维基展开系数向量并仅用向量加法聚合，使分层贝叶斯推断在数据组的添加、删除、分区合并和超先验更新时无需重复昂贵积分即可精确重构后验。 |
| [^8] | [Beyond Fisher Information: The Geometry of Computational Recoverability](https://arxiv.org/abs/2612.02099) | 论文证明即使费舍尔信息完全相同的实验，其梯度吸引盆地的几何结构也可能不同，从而导致学习算法恢复信号的可靠性存在本质差异，并精确刻画了恢复失败概率随 Gram 失真以及训练时间随维度的标度律。 |
| [^9] | [ALPS: Annealed Local Penalties for Efficient Sobolev Regularization on Implicit Neural Representations](https://arxiv.org/abs/2612.02038) | 提出ALPS方法，通过邻域内网络输出方差近似梯度范数并随训练逐渐收缩邻域，实现隐式神经表示的高效Sobolev正则化，避免了昂贵的双重反向传播计算，且理论上收敛于网络Dirichlet能量。 |
| [^10] | [Deep Hilbert--Galerkin Methods for Partially Observed Stochastic Control](https://arxiv.org/abs/2612.02035) | 该论文提出深度Hilbert–Galerkin方法（DHGM），通过学习无穷维HJB方程的解及其最优控制来求解部分可观测随机控制问题，并比较了概率分布空间上的八种特征映射。 |
| [^11] | [AD-EnKF with Adaptive Inflation for Data-Driven State Estimation](https://arxiv.org/abs/2612.01935) | 本文扩展了AD-EnKF目标函数，将原本需要人工调优的膨胀超参数与动力学系统参数进行联合估计，并通过平均场方法在线性高斯系统中分析了目标函数的渐近性质。 |
| [^12] | [Flow matching-based segmentation of non-Gaussian time series](https://arxiv.org/abs/2612.01927) | 该论文提出了一种基于流匹配的分割框架，利用特定状态的连续流模型，摆脱了对预设分布族、参数化动力学模型和人工低维统计量的依赖，实现对高维、非高斯、非平稳时间序列中持续动力学状态的精确建模与分割。 |
| [^13] | [Adaptive Hierarchical Robust Model Selection: The Cost of Certification under Grouped Evaluation](https://arxiv.org/abs/2612.01868) | 该论文提出A-HRMS方法，在标签昂贵、观测须分组且权重不等的评估场景下，利用时间一致置信界基于Brier风险对模型选择进行认证，支持保留全部模型、固定单一模型或随机抽取三种输出模式并控制鲁棒遗憾，在容忍度ε=.05下将所需评估的根比例从82.6%降至79.3%。 |
| [^14] | [Fold Design for Cross-Fitting on Networks and Panels](https://arxiv.org/abs/2612.01764) | 该论文证明交叉拟合中最小化代入方差的最优折分割等价于图上的平衡最大割而非最小割，并在延迟网络干扰的环结构上借助de Bruijn图与多项式时间动态规划给出精确最优折设计的刻画与求解。 |
| [^15] | [Engression: Modeling Principles, Recent Advances, and Applications to Time Series Forecasting](https://arxiv.org/abs/2612.01577) | 本文系统介绍了 Engression 这一基于神经生成器和能量损失的分布回归方法的建模原理与最新进展，并通过流行病学和空气质量预测的案例研究展示了其在单变量、多变量及时空时间序列预测中的有效性。 |
| [^16] | [On fast hyperparameter transfer across width and training horizon](https://arxiv.org/abs/2612.01449) | 本文首次证明固定训练时程下的二阶张量程序主定理，给出 $\mu$P 中全连接多项式网络损失与最优超参数随模型规模 $n$ 以 $n^{-1/2}$ 速率的精确收敛，并指出固定时程渐近分析不足以解释 $\mu$-迁移的计算收益。 |
| [^17] | [Efficient learning using U-statistics with a valid instrumental variable](https://arxiv.org/abs/2612.01415) | 本文通过工具变量将U-统计量估计扩展到存在未测量混杂的因果推断场景，在去偏机器学习框架下推导了半参数有效影响函数并设计了定制的交叉拟合策略，使估计量达到半参数效率界并实现有效推断。 |
| [^18] | [Circularly Sliced Transport Couplings for Riemannian Flow Matching](https://arxiv.org/abs/2612.01362) | 本文提出GeoSliM方法，通过将流形数据切片映射到圆上并利用圆最优传输构建候选耦合，以O(LN log N)的时间复杂度为黎曼条件流匹配高效搜索低测地线代价的端点耦合。 |
| [^19] | [Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case](https://arxiv.org/abs/2612.01230) | 本文首次确定了半离散情形下小批量最优传输中期望批量计划与总体最优计划之间误差的精确渐近速率，证明平方 2-Wasserstein 误差乘以 $k^{3/2}$ 收敛到由 Laguerre 单元、源密度与对偶权重协方差决定的显式常数 $4\Lambda/(3\sqrt{\pi})$。 |
| [^20] | [Privacy-Preserving Hierarchical Forecasting](https://arxiv.org/abs/2612.01166) | 提出联邦层次化预测框架FHF，将联邦学习与协调者辅助的分布式预测协调相结合，在提供正式隐私保证的同时，实现与集中式线性协调代数等价的层次一致性预测。 |
| [^21] | [Forecasting Network-Linked Functional Time Series](https://arxiv.org/abs/2612.01135) | 该论文提出图-时间函数可加模型（GTFAM），通过结合节点内时间分量与跨节点图分量来预测网络关联的函数型时间序列，填补了现有方法忽略网络结构或不适用于图上函数型观测的空白。 |
| [^22] | [Bertsimas-Sim Optimized Cauchy Lasso Regression](https://arxiv.org/abs/2612.01121) | 该论文提出BOCLR模型，利用Bertsimas-Sim鲁棒优化框架对柯西Lasso回归进行改进，在保留柯西重尾噪声建模能力的同时显著增强了对异常值的鲁棒性。 |
| [^23] | [Beware of Sharp Minima: Loss Landscape Geometry Predicts the Generalizability of Hydrological Models](https://arxiv.org/abs/2612.01073) | 该论文提出损失景观的几何形态（尖锐或平坦的极小值）可以预测水文模型在气候变化下的泛化能力，并首次将锐度感知最小化（SAM）技术引入水文学领域，在CAMELS基准数据集上验证了其有效性。 |
| [^24] | [Convergence Rates of GP-UCB with Estimated Covariance Parameters](https://arxiv.org/abs/2612.01049) | 本文证明在贝叶斯设定下对Matérn核协方差参数进行顺序极大似然估计不会阻碍GP-UCB的无遗憾收敛，并揭示了方差与长度尺度估计误差可相互补偿、收敛速率还取决于最大采集值对真实最优值的低估程度这一新机制。 |
| [^25] | [Sharp recovery thresholds for planted cliques and dense subgraphs in random geometric graphs](https://arxiv.org/abs/2612.01032) | 本文在固定维度环面上的随机几何图中，针对植入 $k$-团与植入稠密子图模型建立了精确与近似精确恢复的尖锐信息论阈值，证明几何结构相比经典 Erdős–Rényi 设定显著放宽了恢复条件，且所有阈值均可由多项式时间算法达到。 |
| [^26] | [Beyond Langevin: Sampling Multimodal Densities using the Witten Laplacian on 1-forms](https://arxiv.org/abs/2612.00996) | 本文提出一种基于1-形式上Witten拉普拉斯算子的粒子采样算法，通过快速弛豫到连接多模态的转移路径后再退回廉价的朗之万动力学，实现了对强多峰概率分布的高效采样。 |
| [^27] | [The instance-dependent price of certified Lipschitz optimization](https://arxiv.org/abs/2612.00986) | 该论文逐实例地精确刻画了在已知Lipschitz界下认证函数$\varepsilon$-最大化子所需的最少采样次数，给出了无噪声与含噪声情形下采样博弈的值及其随$\varepsilon\to0$的渐近常数。 |
| [^28] | [The Cost of Replicability in Stochastic Bandits](https://arxiv.org/abs/2612.00944) | 该论文证明了随机老虎机中可复制性在最坏情况下会带来 K 量级的额外遗憾代价（下界为 Ω(KH₁/(ρ²log K))），并提出联合消除算法在所有实例上达到 Õ(KH₁/ρ²) 的遗憾，相比以往损失 K² 因子的保证有显著改进。 |
| [^29] | [pcpbench: A Benchmark for Per-Class Conformal Coverage under Distribution Shift](https://arxiv.org/abs/2612.00905) | 本文提出pcpbench基准，在82种分布偏移条件下比较六种校准方法的最差类别覆盖率，发现Source-Mondrian方法在无偏移时表现稳定，但迁移到偏移后的CIFAR-100数据时，其最差类别覆盖率在80个组合中有77个低于匹配参考区间，揭示了类条件覆盖能力的退化。 |
| [^30] | [Sharp Minimax Rates for Learning Lipschitz Operators under Product Measures](https://arxiv.org/abs/2612.00555) | 本文在方差按 $j^{-\tau}$ 衰减的乘积测度输入下，证明了从 $m$ 个独立同分布样本学习希尔伯特空间间Lipschitz算子的精确极小极大误差速率为 $(\log m)^{-(\tau+1)/2}\sqrt{q\wedge\log m}$（对无穷输出维度一致成立），揭示了标量响应与任意维响应在同一总噪声下指数不同，确定性最优采样可达 $(\log m)^{-(\tau-1)/2}$，并构造了达到该速率的加权Hermite级数估计量。 |
| [^31] | [BatchMax Sampling for Low-rank Factorization](https://arxiv.org/abs/2612.00508) | 该论文提出BatchMax采样方法，通过按残差范数平方成比例抽取小批次候选列并贪婪选择最优者，在理论上证明了其期望单步增益优于自适应残差采样（ARS），并给出了控制近似误差的充分迭代预算与批大小条件。 |
| [^32] | [Leave-Window-Out: Optimal Variance and Estimation Rates for Markovian Missing Mass](https://arxiv.org/abs/2612.00443) | 该论文通过删除敏感性自约束不等式与块耦合技术，建立了马尔可夫链缺失质量的与字母表无关的最优方差界 $t_{\rm mix}/n$，并提出均方误差达 $T_{\rm mix}/n$ 的留窗估计器，解决了已有猜想并去除了对数因子。 |
| [^33] | [The Role of Dependence in Locally Private Multi-Sampling](https://arxiv.org/abs/2612.00407) | 本文将局部差分隐私下的私有采样框架从单样本扩展到多样本采样，通过推导独立采样器的精确极小极大风险，证明了允许样本间相关性在三种情形下能显著提升采样复杂度，即在给定精度和隐私预算下可实现的最大样本数。 |
| [^34] | [Classification in Equilibrium: Structure of Optimal Decision Rules](https://arxiv.org/abs/2612.00375) | 本文刻画了个体会策略性响应分类规则时最优决策规则的结构，证明无论设计者的线性目标如何，总存在确定性的最优规则将信号空间划分的区间数不超过个体可用行为数（双行为情形下配额约束至多增加一个分割点），并揭示这类最优规则可能出现奖励最低信号、抑制服从的反常现象。 |
| [^35] | [The Price of Exact Shapley Values: Lower Bounds by Interaction Order, Deterministic Rules, and ArraySHAP](https://arxiv.org/abs/2612.00325) | 该论文证明了精确计算Shapley值的评估次数下界——最多三个特征交互时约需n²/2次、最多四个时需n²次，并提出了达到该下界的闭式确定性规则及基于正交阵列的ArraySHAP方法。 |
| [^36] | [A Theory of Adversary-Directed Online Learning](https://arxiv.org/abs/2612.00319) | 该论文首次提出“对手引导在线学习”这一新模型——学习者预先知晓全部实例、而对手自适应决定其出现顺序——并证明其研究图景与传统对抗性在线学习截然不同，在可实现情形下给出了极小极大错误数速率的三分法刻画。 |
| [^37] | [It Cancels: $O(r^2)$ Cholesky Updates for Whitened Operators](https://arxiv.org/abs/2612.00246) | 该论文发现当 $A_w$ 已构建时，$L$ 的中间因子会从增广 Givens 旋转的两侧精确抵消，从而将秩-1 扰动下白化算子的更新成本从 $O(r^3)$ 重分解降至 $O(r^2)$。 |
| [^38] | [Skill Scores Tailored to Application-Specific Preferences](https://arxiv.org/abs/2612.00085) | 本文提出一种技能评分方法论，使研究者既能建立性能排名，又能明确排名背后的应用特定偏好，并将分数解释为相对于基线或随机性能的技能水平。 |
| [^39] | [Uncertainty Quantification of Least Squares Estimator for Generalized Orthogonal Procrustes Problems](https://arxiv.org/abs/2612.00054) | 本文针对广义正交Procrustes问题的全局最小二乘估计量建立了严格的不确定性量化理论，克服了二阶解析展开缺失的障碍，为置信区域构建和估计量可靠性评估提供了理论保证。 |
| [^40] | [A Partial Correlation Spike-and-Slab Estimator for Sparse Gaussian Graphical Models](https://arxiv.org/abs/2611.41577) | 该论文提出偏相关尖峰-厚板（PCSS）估计器，通过在偏相关系数上施加尖峰-厚板先验来估计稀疏高斯图模型，仅含一个由样本量和变量个数决定的超参数，具有尺度不变性，并可在弱耦合条件下恢复真实图结构。 |
| [^41] | [Hardness of Learning Juntas and Decision Trees from Subexponential LWE](https://arxiv.org/abs/2611.41514) | 该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。 |
| [^42] | [Recursive State-Augmented Language Models: Persistent Latent-State Adaptation of Pretrained Language Models](https://arxiv.org/abs/2611.16375) | 该论文提出递归状态增强语言模型（Recursive SALM），通过随每次观测持续演化的持久潜在状态为冻结的预训练语言模型生成自适应调整，仅凭 64 维状态即可达到与使用完整上下文的基线相当的准确率。 |
| [^43] | [Where Is a Prediction Model Miscalibrated, and for Whom? Local Audits in Outcome-Learned Pockets](https://arxiv.org/abs/2611.02639) | 该论文提出一种局部审计方法，通过基于结果重要性学习相似性“口袋”来定位预测模型在哪里失准以及对哪些人口群体存在系统性预测偏差，弥补了总体平均值和AUC等指标掩盖局部失准问题的不足。 |
| [^44] | [Confidence Is Not a Promise: A Reference Audit of Typed Decision Models](https://arxiv.org/abs/2610.36311) | 该审计研究表明，类型化决策模型输出的概率只许可群体层面的统计保证而非单次决策的承诺——点估计阈值在190次评估中有147次失守，Beta下界规则虽无保证却比Learn then Test裁决更多项目，而跨语言与输入噪声会轻易打破在干净英语文本上校准的准确率承诺。 |
| [^45] | [Outperforming 1000 Euclidean Layers With Hyperbolic Goal-Conditioned RL](https://arxiv.org/abs/2610.20009) | 通过将对比强化学习中的欧几里得距离替换为双曲空间的测地距离，仅64层深的双曲智能体就能以超过12倍的训练速度和约13倍的参数量优势，超越1024层欧几里得网络的导航性能。 |
| [^46] | [Anytime-valid simulation-based hypothesis testing](https://arxiv.org/abs/2610.08210) | 本文针对只能获得模拟样本而无解析密度的假设检验问题，构造了 e 检验鞅，实现了任意时刻有效的一类错误控制、几何衰减的二类错误界和渐近满功效的序贯检验。 |
| [^47] | [On the Relation Between Interval Regret and Dynamic Regret](https://arxiv.org/abs/2609.34423) | 本文通过构造困难实例证明，具有最优区间遗憾的算法并不能自动获得最优动态遗憾，从而反驳了“局部保证蕴含全局保证”的猜想，揭示了这两种遗憾度量之间的本质区别。 |
| [^48] | [Optimal Tradeoffs Between Network Size and Parameter Magnitude in Neural Approximation and Minimax Regression](https://arxiv.org/abs/2609.25710) | 本文建立了固定深度神经网络中网络宽度与参数幅值之间的最优权衡，证明使用有界1-Lipschitz二分-三角激活函数逼近β-Hölder类的最优误差率为[N²log(eNT)]^(-β/d)，且该速率对所有固定全局Hölder激活函数均匹配下界。 |
| [^49] | [Dominant Arm Identification with Mixing and Recycling Observed Samples](https://arxiv.org/abs/2608.01545) | 本文提出了一种新颖的优势臂识别准则，通过优势得分准则与联合混合回收机制及双重稳健估计器，实现所有手臂经验分布函数的同时收敛，从而高效计算全局手臂优势。 |
| [^50] | [Cluster LOCO: Feature Importance For Interpreting Clusters](https://arxiv.org/abs/2606.14592) | 本文提出 Cluster LOCO，一种基于特征遮蔽与聚类可泛化性的模型无关特征重要性评分方法，用于解释聚类结果中哪些特征驱动了所发现的数据结构。 |
| [^51] | [Wasserstein Saddle-Free Newton: Improved Transport Complexity for Second-Order Stationarity](https://arxiv.org/abs/2605.17963) | 本文提出并分析了Wasserstein无鞍牛顿法（WSFN），通过核引导高斯扰动与曲率归一化鞍点逃逸，以 $\widetilde O(\delta^{-3})$ 的传输步复杂度高概率达到二阶临界点，改进了此前 $\widetilde O(\delta^{-4})$ 的依赖性。 |
| [^52] | [A Refined Generalization Analysis for Extreme Multi-class Supervised Contrastive Representation Learning](https://arxiv.org/abs/2605.07596) | 本文对极端多类别监督对比表征学习提出了更精细的泛化分析，改进了以往因要求各类别风险均匀集中而导致的、依赖于最稀有类别概率的悲观超额风险界。 |
| [^53] | [Inferring Change Points in Regression via Sample Weighting](https://arxiv.org/abs/2604.11746) | 该论文提出了一种通过样本权重编码变点先验的加权经验风险最小化方法（Weighted ERM），并在高维极限下给出了其性能的精确渐近刻画，可用于高效构建变点的后验分布。 |
| [^54] | [Confidence-Based Decoding is Provably Efficient for Diffusion Language Models under Random Ordering](https://arxiv.org/abs/2603.22248) | 本文首次建立了扩散语言模型中基于置信度解码策略的理论分析框架，证明了基于熵和的置信度解码方法在随机排序下是可证明高效的。 |
| [^55] | [Beyond Data Splitting: Full-Data Conformal Prediction by Differential Privacy](https://arxiv.org/abs/2603.07522) | 该论文提出了一种无需数据划分的全数据隐私保护保形预测框架，利用差分隐私诱导的稳定性控制样本内外的保形分数差距，并通过精细的机制特异性稳定性分析实现了名义覆盖水平的渐近恢复，生成比传统数据划分方法更锐利的预测集。 |
| [^56] | [A Statistical Framework for Alignment with Biased AI Feedback](https://arxiv.org/abs/2602.08259) | 本文提出了一个容纳异构数据分布的统计对齐框架，并在此框架下设计了两种去偏方法——通过残差校正与密度比重加权增强的DB-DPO，以及无需参数化奖励模型、直接估计人类偏好概率的DIPO——从而在利用有偏AI裁判反馈进行对齐时消除系统性偏差并提供理论保证。 |
| [^57] | [Debiased Inference via Posterior Corrections for High-Dimensional Regression](https://arxiv.org/abs/2512.09257) | 该论文提出一种新颖的去偏方法，通过校正整个贝叶斯后验分布的偏差并建立新的Bernstein-von Mises定理，使高维回归中基于稀疏先验的后验分布具备频率学派有效性，其可信集可作为有效置信集。 |
| [^58] | [Cross-Validated Causal Inference: a Modern Method to Combine Experimental and Observational Data](https://arxiv.org/abs/2511.00727) | 本文提出了一种将因果估计转化为经验风险最小化问题的系统性框架，通过交叉验证选择权重来加权组合实验数据与观察数据的损失函数，从而结合两者的互补优势，实现更可靠的因果推断。 |
| [^59] | [Deep Ensembles for Epistemic Uncertainty: A Frequentist Perspective](https://arxiv.org/abs/2510.22063) | 本文从频率学派视角为深度集成方法建立了理论基础，证明了一种基于自助法的认知不确定性估计器的渐近正确性，并将深度集成的成功与该估计器联系起来。 |
| [^60] | [Distributed Conformal Prediction via Message Passing](https://arxiv.org/abs/2501.14544) | 该论文提出了两种基于消息传递的分布式保形预测方法（Q-DCP 和 H-DCP），使得在任意图拓扑上仅拥有少量校准数据且只能与邻居通信的设备也能实现具有统计覆盖保证的可靠推理。 |
| [^61] | [Asymmetries in International Financial Spillovers](https://arxiv.org/abs/2410.16214) | 该研究创新性地构建了基于单调贝叶斯加性回归树传导函数的非线性因子VAR模型，发现美国不利金融冲击的国际溢出效应显著大于同等规模的有利冲击，且这种非对称性随冲击规模增大而扩大，而线性模型会系统性低估不利冲击的影响。 |
| [^62] | [Distributional Matrix Completion via Nearest Neighbors in the Wasserstein Space](https://arxiv.org/abs/2410.13112) | 提出了Dist-NN方法，将矩阵补全从标量条目扩展到概率分布条目，利用Wasserstein空间中的最近邻与最优传输工具对邻近分布取平均来补全完整分布，使单次补全即可提供决策所需的任意分布摘要（如分位数、尾部概率等）。 |
| [^63] | [A density ratio framework for evaluating the utility of synthetic data](https://arxiv.org/abs/2408.13167) | 本文提出基于密度比估计框架来评估合成数据效用，该框架提供信息丰富且易于解释的全局与局部效用度量，采用自动非参数模型选择，在多元模拟中表现优于经典效用度量方法。 |
| [^64] | [Canonical Variates in Wasserstein Metric Space](https://arxiv.org/abs/2405.15768) | 本文提出了一种面向分布值观测数据的监督典型变量分析方法，通过基于Wasserstein距离最大化Fisher比值学习低维投影，并给出了具有一阶收敛保证的梯度上升算法及谱方法初始点构造。 |

# 详细

[^1]: 审计Grokking（顿悟泛化）中的几何变化：类质心构型与类内几何

    Auditing Geometric Change in Grokking: Centroid Configuration versus Within-Class Geometry

    [https://arxiv.org/abs/2612.02402](https://arxiv.org/abs/2612.02402)

    该论文通过将激活分解为类质心与类内残差并分别进行干预和跨检查点重组，证明grokking过程中PH维数等几何统计量的变化主要源于类质心构型的改变，而非类内几何的变化。

    

    arXiv:2612.02402v1 公告类型：新 摘要：当网络发生grokking时，几何统计量往往会发生变化，但全局测量无法区分到底是各类之间彼此远离了，还是类内部的几何发生了改变。我们通过将每个激活表示为类质心（类均值）加上类内残差来分离这两种效应，然后对这两个组成部分进行干预与重组：我们仅移动质心而保持所有残差固定（质心干预），并将一个训练检查点的质心与另一个检查点的残差进行组合（检查点重组）。在九个 $\mathbb{Z}_{23}$-加法MLP中，仅改变类质心构型就能使基于有限样本MST的PH维数估计从坍缩质心到训练后质心变化3.0倍，在整个干预范围内变化10.4倍。相比之下，一旦TwoNN所使用的近邻落在类内部，它就变得不变。检查点重组在训练过程中给出了相同的定性对比结果。

    arXiv:2612.02402v1 Announce Type: new  Abstract: Geometric statistics often change when networks grok, but a global measurement does not show whether the classes moved apart or the geometry within classes changed. We separate these effects by writing each activation as a class centroid (the class mean) plus a within-class residual, then intervening on and recombining the two components: we move only the centroids while keeping every residual fixed (the centroid intervention), and we combine centroids from one training checkpoint with residuals from another (checkpoint recombination). In nine $\mathbb{Z}_{23}$-addition MLPs, changing only the class-centroid configuration moves the finite-sample MST-based PH-dimension estimate by a factor of $3.0$ from collapsed to trained centroids and $10.4$ across the whole intervention sweep. TwoNN, in contrast, becomes invariant once the neighbours it uses lie within classes. Checkpoint recombination gives the same qualitative contrast over training
    
[^2]: 测地张量扩散：用于机器学习中局部黎曼度量的估计

    Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning

    [https://arxiv.org/abs/2612.02345](https://arxiv.org/abs/2612.02345)

    本文提出测地张量扩散（GTD）算法，通过在 k 近邻图上沿测地最短路径模拟随机游走并结合密度归一化校正，以简单且可扩展的方式估计数据集每一点处的局部黎曼度量张量，从而在弯曲流形数据上提供更可靠的距离度量。

    

    距离是最近邻搜索、聚类、核方法以及基于图的学习的基础原材料，然而当数据位于弯曲、折叠或非均匀采样的流形上时，两个数据点之间的欧几里得距离可能会产生严重的误导。能够在每个样本处局部地告诉我们如何测量长度和角度的对象，正是黎曼度量张量。我们提出了测地张量扩散（GTD），这是一种简单且可扩展的算法，用于估计数据集每个点处的该张量。GTD 设想一个随机游走者从每个样本出发走一小步，并记录该步的二阶矩。三个设计选择使这一想法能够在真实数据上生效：步长沿着 k 近邻图的最短路径（测地线）进行测量，从而跟随数据本身而不是横切流形的折叠处；步的概率经过 α=1 的密度归一化校正，使得密集采样区域不会使估计产生偏差。

    arXiv:2612.02345v1 Announce Type: cross  Abstract: Distances are the raw material of nearest-neighbour search, clustering, kernel methods and graph-based learning, yet the Euclidean distance between two data points can be badly misleading when the data lie on a curved, folded or non-uniformly sampled manifold. The object that tells us how to measure lengths and angles \emph{locally}, at each sample, is the Riemannian metric tensor. We present Geodesic Tensor Diffusion (GTD), a simple and scalable algorithm that estimates this tensor at every point of a dataset. GTD imagines a random walker that takes one short step from each sample and records the second moment of the step. Three design choices make this idea work on real data: steps are measured along shortest paths of a $k$-nearest-neighbour graph, so that they follow the data instead of cutting across folds; step probabilities are corrected by an $\alpha=1$ density normalization, so that densely sampled regions do not bias the estim
    
[^3]: 两层卷积神经网络中梯度流的对齐与收敛性分析

    Alignment and Convergence Analyses of Gradient Flow in Two-Layer Convolutional Neural Networks

    [https://arxiv.org/abs/2612.02304](https://arxiv.org/abs/2612.02304)

    该论文通过对带求和池化的两层ReLU卷积网络梯度流动力学的分析，证明了训练早期激活信号块的滤波器会依据第二层权重符号与信号轴对齐至指定余弦值，为理解神经网络学会提取信号、忽略噪声提供了理论依据。

    

    理解为什么基于梯度的神经网络训练能够学会提取信号并忽略噪声，仍然是深度学习理论中的一个核心开放性问题。我们朝着这一目标迈出了一步，分析了带有求和池化的两层ReLU卷积网络在指数损失或逻辑损失下进行二分类训练时的梯度流动力学，训练从较小的、平衡的初始化开始。每个输入由一个信号块和若干噪声块组成；两个类别的信号块位于两个分离良好、近似对跖的锥体中，使得带标签符号的信号块共享一个公共轴 $u_*$，而噪声块与信号子空间正交。我们的主要结果表明，在训练的早期阶段，每个在初始化时激活其所属类别信号块的滤波器，都会根据其第二层权重的符号，与 $u_*$ 或 $-u_*$ 对齐，达到指定的余弦值 $c^*$，并且……（摘要原文在此处截断）

    arXiv:2612.02304v1 Announce Type: cross  Abstract: Understanding why gradient-based training of neural networks learns to extract signal and ignore noise remains a central open problem in deep learning theory. We take a step toward this goal by analyzing the gradient-flow dynamics of two-layer ReLU convolutional networks with sum-pooling, trained on the exponential or logistic loss for binary classification from a small, balanced initialization. Each input consists of one signal patch and some noise patches; the signal patches of the two classes lie in two well-separated, nearly antipodal cones, so that the label-signed signal patches share a common axis $u_*$, and the noise patches are orthogonal to the signal subspace. Our main result indicates that during the early phase of the training, every filter that activates a signal patch of its own class at initialization aligns with either $u_*$ or $-u_*$, depending on the sign of its second-layer weight, to a prescribed cosine $c^*$ and w
    
[^4]: 追踪噪声下速度重估计会放大运动预测误差

    Velocity Re-estimation Amplifies Motion Forecasting Errors under Tracking Noise

    [https://arxiv.org/abs/2612.02303](https://arxiv.org/abs/2612.02303)

    该研究揭示了在跟踪噪声下，速度重估计及其导出的加速度对运动预测的破坏远大于位置扰动（mAP相对下降28.1%对4.0%），并且证明通过在干净与受污染轨迹的等比例混合数据上训练，无需修改架构即可显著提升鲁棒性。

    

    运动预测基准测试通常使用离线精化的智能体历史轨迹，而实际部署的系统则依赖在线跟踪。我们在Waymo开放运动数据集（Waymo Open Motion Dataset）上使用Motion Transformer（MTR），研究速度重估计如何在运动预测中放大跟踪误差。我们构建了一个结构化的、时间相关的合成噪声损坏模型，将其引起的速度误差大小与已发表的检测器速度误差进行了比较，并推导出误差向速度、加速度以及恒速外推传播的闭式表达式。在该模型下，对干净数据训练的MTR进行成对输入干预的实验表明：使用重估计速度及其导出的加速度（位置保持干净）时，相对mAP下降28.1%；而在λ = 0.5时，使用扰动位置但速度保持干净时，相对mAP仅下降4.0%。在干净与受污染历史轨迹的等比例混合数据上训练，可以在不改变网络架构的情况下提升鲁棒性。（摘要原文在此处截断）

    arXiv:2612.02303v1 Announce Type: cross  Abstract: Motion forecasting benchmarks often use offline-refined agent histories, whereas deployed systems rely on online tracking. Using Motion Transformer (MTR) on the Waymo Open Motion Dataset, we investigate how velocity re-estimation amplifies tracking errors in motion forecasting. We construct a structured, temporally correlated synthetic corruption model, compare its induced velocity-error magnitudes with published detector velocity errors, and derive closed-form expressions for error propagation into velocity, acceleration, and constant-velocity extrapolation. Under this model, paired input interventions on clean-trained MTR yield relative mAP reductions of 28.1% for re-estimated velocities and derived accelerations with clean positions, versus 4.0% for perturbed positions with clean velocities at {\lambda} = 0.5. Training on an equal mixture of clean and corrupted histories improves robustness without architectural changes. It increase
    
[^5]: 复制与扰动：针对大语言模型上下文表格合成的基于字符串的似然比成员推断攻击

    Copied and Perturbed: A String-Based Likelihood-Ratio Membership Inference Attack on LLM In-Context Table Synthesis

    [https://arxiv.org/abs/2612.02259](https://arxiv.org/abs/2612.02259)

    该论文提出了String-LRA攻击方法，通过检测LLM生成表格数据时对目标记录字符串的复制及微小数值扰动行为，实现了比传统特征空间攻击更有效的隐私成员推断。

    

    大语言模型（LLM）近来已被证明是通过上下文学习为小型训练数据集生成表格合成数据的优秀工具。然而，针对表格合成数据的隐私审计主要依赖于搜索特征空间中过于密集区域的成员推断攻击（MIA）。而LLM是以文本形式生成表格的：它们会记住上下文中的类别值和数字模式，并经常以微小的数值扰动再现这些内容，这是特征空间攻击可能遗漏的信号。我们提出了字符串似然比攻击（String-LRA），这是一种针对LLM生成表格数据中字符串记忆和扰动行为的无盒（no-box）成员推断攻击。String-LRA使用在参考样本上拟合的字符和数字Witten-Bell字符Trie树来估计似然比，以判断合成行的值是否是从目标记录中复制而来的——无论是精确复制还是在其数值的邻域内。

    arXiv:2612.02259v1 Announce Type: cross  Abstract: Large Language Models (LLMs) have recently been shown to be excellent generators of tabular synthetic data for small training datasets through in-context learning. Privacy audits of tabular synthetic data, however, largely rely on Membership Inference Attacks (MIAs) that search for overly dense regions of the feature space. LLMs instead generate a table as text: they memorize the categorical values and digit patterns of their context and often reproduce them with small numeric perturbations, a signal that feature-space attacks can miss. We propose the String Likelihood Ratio Attack (String-LRA), a no-box MIA that targets string memorization and perturbation in LLM-generated tabular data. String-LRA uses character and digit Witten-Bell Character Tries fit on a reference sample to estimate a likelihood ratio that weighs whether the values of a synthetic row were reproduced from a target record, exactly or within a neighborhood of its num
    
[^6]: STORK：更多采样步数还是低精度计算内核？

    STORK: STeps Or Reduced-precision Kernels?

    [https://arxiv.org/abs/2612.02199](https://arxiv.org/abs/2612.02199)

    该论文证明扩散采样器的精确ELBO可跨步分离，并推导出定量规律表明重用全精度采样时间表会按因子 $1+CV^2(\sqrt{\tilde r})$ 放大误差界，从而为近似去噪器是否需要专属采样时间表、以及在固定计算预算下应选择更多低精度步数还是更少全精度步数提供了理论依据。

    

    实际部署的扩散模型很少与训练时的模型完全相同：量化、剪枝或蒸馏使其成为一个近似去噪器，但它仍然使用为全精度（FP）模型调优的采样时间表。我们探讨这样的去噪器是否需要自己的采样时间表，以及固定的计算预算是用于更多的低精度步数还是更少的全精度步数更为划算。我们证明扩散采样器的精确跨步证据下界（ELBO）在各步之间是可分离的，推导出去噪器扰动所引起的精确变化，并证明在步数的首阶近似下，重用全精度时间表会使该界中依赖时间表的部分乘以 $1+\mathrm{CV}^2(\sqrt{\tilde r})$，其中 CV 是变异系数，$\tilde r$ 是扰动误差与全精度误差沿噪声轴的斜率校正比值。同样的规律也适用于掩码扩散语言模型。这对界的影响是二阶的……（摘要截断）

    arXiv:2612.02199v1 Announce Type: new  Abstract: A deployed diffusion model is rarely the model that was trained: quantization, pruning or distillation make it an approximate denoiser, yet it still samples on the schedule tuned for the full-precision (FP) model. We ask whether such a denoiser needs its own schedule, and whether a fixed compute budget is better spent on more reduced-precision steps or on fewer FP steps. We show that the exact strided evidence lower bound (ELBO) of a diffusion sampler is separable across steps, derive the exact change a perturbation of the denoiser causes, and prove that, to leading order in the number of steps, reusing the FP schedule multiplies the schedule-dependent part of the bound by $1+\mathrm{CV}^2(\sqrt{\tilde r})$, where CV is the coefficient of variation and $\tilde r$ is the slope-corrected ratio of the perturbed to the FP error along the noise axis. The same law holds for masked diffusion language models. The effect on the bound is second or
    
[^7]: 分层贝叶斯模型的连贯摊销证据合成

    Coherent Amortized Evidence Synthesis for Hierarchical Bayesian Models

    [https://arxiv.org/abs/2612.02128](https://arxiv.org/abs/2612.02128)

    提出 CAMEL 框架，通过学习每组对数边际证据的有限维基展开系数向量并仅用向量加法聚合，使分层贝叶斯推断在数据组的添加、删除、分区合并和超先验更新时无需重复昂贵积分即可精确重构后验。

    

    分层贝叶斯推断通常在数据组被添加、删除或重新组合时，或在修改超先验时，需要重复进行针对组特定局部参数的昂贵积分运算。本文提出了连贯摊销边际证据学习（CAMEL），这是一个通过学习每组对数积分似然（组证据）在模去加性常数意义下的有限维基展开，来保存并重用组级计算的框架。CAMEL 将每个数据组映射为一个系数向量；这些向量严格通过向量加法进行聚合，从而能够实现精确的批量或序贯组添加、留一组删除、分区合并以及超先验更新，而无需重新评估神经编码器或重新计算底层积分。我们刻画了精确后验重构所需的信息，证明了对组对数积分似然（至多相差一个加性常数）的识别

    arXiv:2612.02128v1 Announce Type: cross  Abstract: Hierarchical Bayesian inference often requires repeating expensive integrations over group-specific local parameters whenever data groups are added, removed, or recombined, or when hyperpriors are revised. This paper introduces Coherent Amortized Marginal Evidence Learning (CAMEL), a framework that preserves and reuses group-level calculations by learning a finite-dimensional basis expansion of each group's log integrated likelihood (group evidence) modulo additive constants. CAMEL maps each group to a coefficient vector; these vectors aggregate strictly through vector addition, enabling exact batch or sequential group addition, leave-one-out group deletion, partition merging, and hyperprior updates without re-evaluating neural encoders or recomputing lower-level integrals. We characterize the information required for exact posterior reconstruction, proving that identifying the group log integrated likelihood up to an additive constant
    
[^8]: 超越费舍尔信息：计算可恢复性的几何学

    Beyond Fisher Information: The Geometry of Computational Recoverability

    [https://arxiv.org/abs/2612.02099](https://arxiv.org/abs/2612.02099)

    论文证明即使费舍尔信息完全相同的实验，其梯度吸引盆地的几何结构也可能不同，从而导致学习算法恢复信号的可靠性存在本质差异，并精确刻画了恢复失败概率随 Gram 失真以及训练时间随维度的标度律。

    

    具有相同费舍尔信息的实验，在学习算法恢复信号的可靠性上会有差异吗？答案是肯定的：费舍尔信息衡量的是对微小参数变化的响应，而训练比较的却是可能相距甚远的预测。对于多项式系数的高斯测量，我们构造了总传感器精度相等、费舍尔场处处相同、却具有不同梯度吸引盆地的全局可辨识实验，并证明导数阶 ⌊d/2⌋ 决定了齐次 d 次特征的所有测量距离。在固定的偶数 d≥4 下，我们推导出了精确的盆地概率以及与之匹配的无噪声梯度恢复最坏情况界：在均匀的目标与起点分布下，失败下限随 Gram 失真 α 按 α^{1/(d-2)} 缩放，而在维度 n 下达到固定可靠性的无失真训练时间按 n^{(d-2)/2} 缩放。比较两条轨迹的实验……（原文摘要在此处截断）

    arXiv:2612.02099v1 Announce Type: new  Abstract: Can experiments with identical Fisher information differ in how reliably a learning algorithm recovers a signal? Yes: Fisher information measures the response to small parameter changes, while training compares predictions that may be far apart. For Gaussian measurements of polynomial coefficients, we construct globally identifying experiments with equal total sensor precision and identical Fisher fields everywhere, yet different gradient attraction basins, and show that derivative order $\lfloor d/2\rfloor$ determines all measured distances for homogeneous degree-$d$ features. At fixed even $d\ge4$, we derive an exact basin probability and matching worst-case bounds for noiseless gradient recovery: under uniform targets and starts, the failure floor scales as $\alpha^{1/(d-2)}$ with Gram distortion $\alpha$, while the undistorted training time for fixed reliability scales as $n^{(d-2)/2}$ in dimension $n$. Comparing two trajectories exp
    
[^9]: ALPS：面向隐式神经表示的高效Sobolev正则化的退火局部惩罚方法

    ALPS: Annealed Local Penalties for Efficient Sobolev Regularization on Implicit Neural Representations

    [https://arxiv.org/abs/2612.02038](https://arxiv.org/abs/2612.02038)

    提出ALPS方法，通过邻域内网络输出方差近似梯度范数并随训练逐渐收缩邻域，实现隐式神经表示的高效Sobolev正则化，避免了昂贵的双重反向传播计算，且理论上收敛于网络Dirichlet能量。

    

    隐式神经表示（INR）通过坐标网络拟合信号，该网络可以在数据点之间进行求值评估。然而，对于含噪信号，网络最终会拟合噪声。通过对网络输入梯度施加Sobolev正则化惩罚可以防止这种情况，但通过自动微分计算该惩罚需要昂贵的双重反向传播。现有的基于噪声和局部方差的近似方法虽然存在，但静态的聚类尺寸在训练早期存在过度正则化的风险。为了解决这一问题，我们提出了面向高效Sobolev正则化的退火局部惩罚方法（ALPS），该方法通过网络输出在局部邻域上的方差来近似梯度范数，并在训练过程中逐渐收缩这些邻域。我们证明，随着聚类不断缩小，该惩罚在紧致锚点集合上一致收敛到网络的Dirichlet能量（由聚类协方差加权），且该结论对任何具有有限二阶矩的聚类分布均成立。

    arXiv:2612.02038v1 Announce Type: new  Abstract: Implicit neural representations (INRs) fit a signal with a coordinate network that can be evaluated between data points. However, on noisy signals, they eventually fit the noise. Penalizing the network's input gradient via Sobolev regularization prevents this, but computing the penalty by automatic differentiation requires expensive double backpropagation. Noise- and local variance-based approximation methods exist, but static cluster sizes risk over-regularization in early training. To remedy this, we introduce Annealed Local Penalties for Efficient Sobolev Regularization (ALPS), which approximates gradient norms via the variance of the network's output over neighborhoods, and shrinks these neighborhoods during training. We prove that, as the clusters shrink, the penalty converges to the network's Dirichlet energy (weighted by cluster covariance) uniformly over compact sets of anchors and for any cluster law with finite second moment. W
    
[^10]: 部分可观测随机控制的深度Hilbert–Galerkin方法

    Deep Hilbert--Galerkin Methods for Partially Observed Stochastic Control

    [https://arxiv.org/abs/2612.02035](https://arxiv.org/abs/2612.02035)

    该论文提出深度Hilbert–Galerkin方法（DHGM），通过学习无穷维HJB方程的解及其最优控制来求解部分可观测随机控制问题，并比较了概率分布空间上的八种特征映射。

    

    我们开发了一种深度Hilbert–Galerkin方法（DHGM），用于求解部分可观测随机控制问题（即具有连续时间与连续状态空间的部分可观测马尔可夫决策过程）。这类问题常见于工程、金融和统计等领域，其特点是控制器感兴趣的潜在（信号）变量只能通过带噪声的观测来推断。一般而言，信号的条件分布不具有任何有限维结构，使得该问题本质上成为在分布空间上（连同时间与观测量）的无穷维优化问题。我们通过DHGM学习无穷维Hamilton–Jacobi–Bellman（HJB）方程的解及其对应的最优控制来求解该问题。我们对概率分布空间上的八种特征映射进行了比较，并利用粒子滤波器实现了这些学习方法。

    arXiv:2612.02035v1 Announce Type: cross  Abstract: We develop a deep Hilbert--Galerkin method (DHGM) for partially observed stochastic control problems (i.e. partially observed Markov decision processes with continuous time and state spaces). These problems frequently arise in fields such as engineering, finance, and statistics, and represent situations where latent (signal) variables of interest to the controller can only be inferred from noisy observations. In general, the conditional distribution of the signal does not admit any finite-dimensional structure, leading to an inherently infinite-dimensional optimization problem on the space of distributions (alongside time and the observed quantities).   We solve this problem by learning the solution of an infinite-dimensional Hamilton--Jacobi--Bellman (HJB) equation and its corresponding optimal control with DHGM. We compare eight feature maps for the space of probability distributions. Using a particle filter, we implement these learn
    
[^11]: 带自适应膨胀的数据驱动状态估计AD-EnKF方法

    AD-EnKF with Adaptive Inflation for Data-Driven State Estimation

    [https://arxiv.org/abs/2612.01935](https://arxiv.org/abs/2612.01935)

    本文扩展了AD-EnKF目标函数，将原本需要人工调优的膨胀超参数与动力学系统参数进行联合估计，并通过平均场方法在线性高斯系统中分析了目标函数的渐近性质。

    

    近年来，机器学习（ML）策略已被与数据同化（DA）方法相结合，用于从观测序列中联合估计参数化状态空间模型（SSM）的状态与动力学。在此背景下，Chen、Sanz-Alonso 和 Willet [SIAM Journal on Mathematics of Data Science, 9 (2022) pp. 801-833] 提出了基于数据同化中集合卡尔曼滤波（EnKF）算法的 AD-EnKF 框架，其经验性能优于期望最大化（EM）算法。然而，EnKF 算法依赖于一个膨胀超参数，该参数在实践中较为敏感且调优的计算代价高昂。我们将 AD-EnKF 目标函数进行扩展，以联合估计动力学系统的参数和膨胀参数。我们首先在线性高斯系统中利用平均场方法研究了当 EnKF 集合规模趋于无穷时目标函数的渐近行为，然后分析了……（原文摘要在此处截断）

    arXiv:2612.01935v1 Announce Type: cross  Abstract: Machine Learning (ML) strategies have recently been integrated with Data Assimilation (DA) methods to jointly estimate the states and dynamics of a parametric State-Space Model (SSM) from a sequence of observations. In this context, Chen, Sanz-Alonso and Willet [SIAM Journal on Mathematics of Data Science, 9 (2022) pp. 801-833] propose the AD-EnKF framework based on the Ensemble Kalman Filter (EnKF) algorithm in DA with better empirical performance than the Expectation-Maximization (EM) algorithm. However, the EnKF algorithm relies on an inflation hyper-parameter which is sensitive and computationally expensive to tune in practice. We extend the AD-EnKF objective function to jointly estimate the parameters of the dynamical system and the inflation. We first investigate the asymptotic behavior of the objective function as the ensemble size of EnKF tends to infinity using a mean-field approach in Linear-Gaussian systems, and then analyze
    
[^12]: 基于流匹配的非高斯时间序列分割

    Flow matching-based segmentation of non-Gaussian time series

    [https://arxiv.org/abs/2612.01927](https://arxiv.org/abs/2612.01927)

    该论文提出了一种基于流匹配的分割框架，利用特定状态的连续流模型，摆脱了对预设分布族、参数化动力学模型和人工低维统计量的依赖，实现对高维、非高斯、非平稳时间序列中持续动力学状态的精确建模与分割。

    

    用于识别持续动力学状态的时间序列分割是复杂动力系统和非平衡统计物理中的一个基本问题。然而，现有方法通常依赖于强结构性或分布性假设，包括预设的动力学模型、状态分布的参数化形式，以及为区段分离而人工指定的低维摘要统计量。这些要求限制了它们在涉及高维和非高斯数据的现实场景中的适用性。为应对这些挑战，我们开发了一个基于流匹配的框架，用于对非平稳和非高斯时间序列进行建模与分割。所提出的模型由两个部分组成：第一部分是一组特定于各动力学状态的连续流模型，它们无需预先定义的分布族，即可对不同状态下的状态分布提供精确且可扩展的表示。

    arXiv:2612.01927v1 Announce Type: cross  Abstract: Time series segmentation for identifying persistent dynamical regimes is a fundamental problem in complex dynamical systems and nonequilibrium statistical physics. However, existing approaches typically rely on strong structural or distributional assumptions, including prescribed dynamical models, parametric forms of state distributions, and manually prescribed low-dimensional summary statistics for segment separation. These requirements limit their applicability in real-world scenarios involving high-dimensional and non-Gaussian data. To address these challenges, we develop a flow matching-based framework for modeling and segmenting non-stationary and non-Gaussian time series. The proposed model consists of two components. The first is a collection of regime-specific continuous flow models, which provide accurate and scalable representations of state distributions across different regimes without requiring predefined distribution fami
    
[^13]: 自适应分层鲁棒模型选择：分组评估下认证的代价

    Adaptive Hierarchical Robust Model Selection: The Cost of Certification under Grouped Evaluation

    [https://arxiv.org/abs/2612.01868](https://arxiv.org/abs/2612.01868)

    该论文提出A-HRMS方法，在标签昂贵、观测须分组且权重不等的评估场景下，利用时间一致置信界基于Brier风险对模型选择进行认证，支持保留全部模型、固定单一模型或随机抽取三种输出模式并控制鲁棒遗憾，在容忍度ε=.05下将所需评估的根比例从82.6%降至79.3%。

    

    当评估标签成本高昂且相关观测必须被一起评估时，选择概率分类器十分困难。我们提出了自适应分层鲁棒模型选择（A-HRMS），该方法使用Brier风险从固定的模型库中进行选择。它将相关观测视为不可分割的组，允许在有限评估集中使用不等的权重，并能防范预先指定的生物环境相对重要性的变化。时间一致的置信界支持三种输出：所有保留的模型、一个固定的模型，或在模型间进行随机化选择。随机化是抽取一个模型而非对预测取平均，其保证控制期望的鲁棒遗憾。在回顾性容忍度 ε=.05 下（ε 为相对于库中最佳候选模型所允许的最大最坏情况超额Brier风险），随机化输出将平均评估的根比例从82.6%降至79.3%（原文摘要在此处被截断）。

    arXiv:2612.01868v1 Announce Type: new  Abstract: Selecting a probabilistic classifier is difficult when evaluation labels are costly and related observations must be assessed together. We introduce Adaptive Hierarchical Robust Model Selection (A-HRMS), which selects from a fixed model library using Brier risk. It treats related observations as indivisible groups, allows unequal weights within a finite evaluation set, and protects against prespecified changes in the relative importance of biological contexts. Time-uniform confidence bounds support three outputs: all retained models, one fixed model, or a randomized choice among models. Randomization draws one model rather than averaging predictions, and its guarantee controls expected robust regret. At the retrospective tolerance $\epsilon=.05$, where $\epsilon$ is the maximum allowed worst-case excess Brier risk relative to the best library candidate, randomized output reduced mean evaluation from 82.6% to 79.3% of roots in a transposa
    
[^14]: 面向网络与面板数据交叉拟合的折设计

    Fold Design for Cross-Fitting on Networks and Panels

    [https://arxiv.org/abs/2612.01764](https://arxiv.org/abs/2612.01764)

    该论文证明交叉拟合中最小化代入方差的最优折分割等价于图上的平衡最大割而非最小割，并在延迟网络干扰的环结构上借助de Bruijn图与多项式时间动态规划给出精确最优折设计的刻画与求解。

    

    在适当的依赖条件下，交叉拟合使得双机器学习在单元被当作相互独立进行分割时依然保持有效。那么哪种有效分割能够最小化代入方差？当干扰项采用折均值形式且回归变量在单元间独立同分布时，方差泛函恰好关于一个划分统计量——即收缩后的结果噪声协方差的同折质量——是精确仿射的，且对每个折数斜率均为正；对于具有无分割核的线性平滑器，该结论在一阶近似下以核重加权协方差的形式成立。最小化此泛函的折设计是任意图上的平衡最大割问题，而非保持邻居关系的最小割。在具有延迟网络干扰的环结构上，我们证明了一个精确的阈值法则，通过de Bruijn图的最小平均环搜索找到最优模式，并在固定带宽下以关于环长为多项式复杂度的动态规划计算最优解。一个精确恒等式将折均值设计效应约束为O（后文截断）。

    arXiv:2612.01764v1 Announce Type: cross  Abstract: Under suitable dependence conditions, cross-fitting keeps double machine learning valid with units split as if independent. Which valid split minimises the plug-in variance? With fold-mean nuisances and a regressor i.i.d. across units the variance functional is exactly affine in one partition statistic, the same-fold mass of the contracted outcome-noise covariance, with a positive slope for every fold count; for a linear smoother with a split-free kernel this holds to first order with a kernel-reweighted covariance. The fold design minimising this functional is a balanced maximum cut on any graph, not a neighbour-keeping minimum cut. On cycles under delayed network interference we prove an exact threshold law, find the optimal patterns through minimum-mean cycles of a de Bruijn graph, and compute the optimum by a dynamic program polynomial in the cycle length at fixed bandwidth. An exact identity bounds the fold-mean design effect by O
    
[^15]: Engression：建模原理、最新进展及其在时间序列预测中的应用

    Engression: Modeling Principles, Recent Advances, and Applications to Time Series Forecasting

    [https://arxiv.org/abs/2612.01577](https://arxiv.org/abs/2612.01577)

    本文系统介绍了 Engression 这一基于神经生成器和能量损失的分布回归方法的建模原理与最新进展，并通过流行病学和空气质量预测的案例研究展示了其在单变量、多变量及时空时间序列预测中的有效性。

    

    Engression 是一种分布回归方法，它通过神经生成器来表示条件分布，并使用严格恰当损失对其进行估计。拟合后的模型能够生成样本，从中可以导出点预测、分位数和预测区间。本章对 engression 进行了实用性介绍，重点放在模型构建及其在单变量、多变量和时空时间序列上的应用。我们解释了潜在噪声、非线性变换和能量损失所起的作用；描述了训练与预测的工作流程；并讨论了时间与空间架构如何对原始方法进行扩展。两项案例研究——涵盖流行病学和空气质量预测——展示了这些方法在时间序列预测中的应用。对于委内瑞拉每周的登革热和疟疾发病率数据，engression 变体在 27 组对比中的 16 组取得了更低的连续分级概率评分（CRPS）。

    arXiv:2612.01577v1 Announce Type: cross  Abstract: Engression is a distributional regression approach that represents a conditional distribution through a neural generator and estimates it using a strictly proper loss. A fitted model produces samples from which point predictions, quantiles, and prediction intervals can be obtained. This chapter provides a practical introduction to engression, with emphasis on model construction and applications to univariate, multivariate, and spatiotemporal time series. We explain the roles of latent noise, nonlinear transformations, and the energy loss; describe training and prediction workflows; and discuss how temporal and spatial architectures extend the original formulation. Two case studies, spanning epidemiology and air quality forecasting, illustrate these applications to time series forecasting. For weekly dengue and malaria incidence in Venezuela, engression variants achieved lower continuous ranked probability scores (CRPS) in 16 of 27 pair
    
[^16]: 论跨宽度与训练时程的快速超参数迁移

    On fast hyperparameter transfer across width and training horizon

    [https://arxiv.org/abs/2612.01449](https://arxiv.org/abs/2612.01449)

    本文首次证明固定训练时程下的二阶张量程序主定理，给出 $\mu$P 中全连接多项式网络损失与最优超参数随模型规模 $n$ 以 $n^{-1/2}$ 速率的精确收敛，并指出固定时程渐近分析不足以解释 $\mu$-迁移的计算收益。

    

    超参数（HP）迁移通过将小模型上调好的参数值复用于大模型，避免在大型神经网络上进行昂贵的调参，从而能显著降低大规模预训练的成本。然而，现有证据大多是定性的，并未精确刻画由此带来的计算收益。我们借助快速迁移框架 [Ghosh et al. 2025] 对超参数迁移进行更严格的研究，该框架将计算收益与最优损失和超参数随模型规模 $n$ 的收敛速率联系起来。我们首先在固定训练时程 $T$ 下，针对一般神经计算证明了二阶张量程序主定理。对于在最大更新参数化（$\mu$P）下用梯度下降训练的全连接多项式网络，该定理给出了损失与最优超参数的 $n^{-1/2}$ 精确波动。虽然这量化了损失与超参数的收敛性，但我们认为固定 $T$ 的渐近分析并不能解释 $\mu$-迁移带来的计算收益。

    arXiv:2612.01449v1 Announce Type: new  Abstract: Hyperparameter (HP) transfer, which avoids expensive tuning on large neural networks by reusing values tuned on small models, can substantially reduce large-scale pretraining costs. Yet existing evidence is largely qualitative and does not precisely characterize the computational gain. We study HP transfer more rigorously through the framework of fast transfer [Ghosh et al. 2025], which relates computational benefits to the convergence rates of the optimal loss and HPs with model scale $n$. We first prove a second-order Tensor Program master theorem for general neural computations at a fixed training horizon $T$. For fully connected polynomial networks trained by gradient descent in the Maximal Update Parameterization ($\mu$P), this yields a sharp $n^{-1/2}$ fluctuation of the loss and optimal HPs. While this quantifies loss and HP convergence, we argue that fixed-$T$ asymptotics do not explain the computational benefit of $\mu$-transfer
    
[^17]: 基于有效工具变量的U-统计量高效学习

    Efficient learning using U-statistics with a valid instrumental variable

    [https://arxiv.org/abs/2612.01415](https://arxiv.org/abs/2612.01415)

    本文通过工具变量将U-统计量估计扩展到存在未测量混杂的因果推断场景，在去偏机器学习框架下推导了半参数有效影响函数并设计了定制的交叉拟合策略，使估计量达到半参数效率界并实现有效推断。

    

    U-统计量为跨处理组比较潜在结果提供了一种有原则的方法，尤其适用于概率指数和获胜比等秩型估计量。然而，现有的大多数方法都依赖于“不存在未测量混杂”这一强假设。本文通过利用工具变量，将U-统计量估计扩展到存在隐藏混杂因素的场景。我们考虑了三种目标总体：总体、依从者和nudge（受推动）总体，并在适当的结构性假设下给出了识别结果。基于去偏机器学习框架，我们推导了这些估计量的半参数有效影响函数，并引入了一种量身定制的交叉拟合策略以便于理论分析。所得估计量具有渐近正态性并达到了半参数效率界，从而能够对目标因果估计量进行有效推断。

    arXiv:2612.01415v1 Announce Type: cross  Abstract: $U$-statistics provide a principled way to compare potential outcomes across treatment groups, especially for rank-type estimands such as the probabilistic index and win ratio. However, most of the existing methods rely on the strong assumption of no unmeasured confounding. In this paper, we extend $U$-statistic estimation to settings with hidden confounders by leveraging instrumental variables. We consider three target populations: overall, complier, and nudge, and present identification results under appropriate structural assumptions. Building upon the framework of debiased machine learning, we derive semiparametric efficient influence functions for these estimands and introduce a tailored cross-fitting strategy that facilitates theoretical analysis. The resulting estimators are asymptotically normal and achieve the semiparametric efficiency bound, thereby enabling valid inference for the target causal estimands.
    
[^18]: 用于黎曼流匹配的圆切片传输耦合

    Circularly Sliced Transport Couplings for Riemannian Flow Matching

    [https://arxiv.org/abs/2612.01362](https://arxiv.org/abs/2612.01362)

    本文提出GeoSliM方法，通过将流形数据切片映射到圆上并利用圆最优传输构建候选耦合，以O(LN log N)的时间复杂度为黎曼条件流匹配高效搜索低测地线代价的端点耦合。

    

    黎曼条件流匹配（RCFM）沿着由端点耦合确定的测地线进行速度回归。在该框架中，端点耦合的选择一直是提升RCFM性能的关键，但寻找具有低平方测地线代价的端点耦合在计算上可能非常昂贵。在本研究中，我们提出了流形上基于测地线代价选择的圆切片方法（GeoSliM），这是一种针对流形值数据的高效耦合搜索方法。GeoSliM利用将流形值数据映射到圆上的切片映射，通过圆最优传输在每个切片上构建耦合，并选择在原始流形上具有最低平方测地线代价的候选耦合。对于固定维度下大小为N的批次和L个切片，GeoSliM构建候选耦合并评估其平方测地线代价的时间复杂度为O(LN log N)。我们还证明，在一定条件下，GeoS（摘要在此处截断）

    arXiv:2612.01362v1 Announce Type: new  Abstract: Riemannian conditional flow matching (RCFM) regresses velocities along geodesics determined by endpoint couplings. Within this framework, the choice of endpoint coupling has been key to improving RCFM performance, but finding an endpoint coupling with low squared geodesic cost can be computationally expensive. In this study, we introduce Geodesic-Cost-Selected Circular Slicing on Manifolds ( $\texttt{GeoSliM}$ ), an efficient coupling-search method for manifold-valued data. $\texttt{GeoSliM}$ utilizes slice maps for manifold-valued data to circles, constructs a coupling on each slice by circular optimal transport, and selects the candidate with the lowest squared geodesic cost on the original manifold. For a batch of size $N$ and $L$ slices in fixed dimension, $\texttt{GeoSliM}$ takes $O(LN\log N)$ time to construct the candidate couplings and evaluate their squared geodesic costs. We also prove that, under some conditions, $\texttt{GeoS
    
[^19]: 期望批量最优传输计划的精确误差渐近性：半离散情形

    Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case

    [https://arxiv.org/abs/2612.01230](https://arxiv.org/abs/2612.01230)

    本文首次确定了半离散情形下小批量最优传输中期望批量计划与总体最优计划之间误差的精确渐近速率，证明平方 2-Wasserstein 误差乘以 $k^{3/2}$ 收敛到由 Laguerre 单元、源密度与对偶权重协方差决定的显式常数 $4\Lambda/(3\sqrt{\pi})$。

    

    小批量最优传输通过求解一个小型分配问题将 $k$ 个源样本与 $k$ 个目标样本进行配对，并被广泛用于为流匹配构建耦合。期望批量计划与总体最优计划之间存在差异，而目前关于该误差的可用上界与平方 Wasserstein 距离在 $k^{-2}$ 到 $k^{-1/2}$ 之间的任意衰减速率都相容。我们考虑 $\mathbb{R}^d$ 上满足可积性条件的光滑对数凹源分布（包括高斯分布）以及有限支撑的目标分布，并确定了该误差的精确渐近行为：期望批量计划与最优计划之间的平方 2-Wasserstein 距离乘以 $k^{3/2}$ 后收敛到 $4\Lambda/(3\sqrt{\pi})$，其中 $\Lambda$ 是关于最优计划的 Laguerre 单元、单元面上的源密度以及批量对偶权重协方差的显式泛函。维度仅通过 $\Lambda$ 影响该结果。

    arXiv:2612.01230v1 Announce Type: cross  Abstract: Minibatch optimal transport couples $k$ source samples with $k$ target samples by solving a small assignment problem, and is widely used to build couplings for flow matching. The expected batch plan differs from the population optimal plan, and the available bounds on this error are compatible with any rate of decay of the squared Wasserstein distance between $k^{-2}$ and $k^{-1/2}$. We consider a smooth log-concave source on $\mathbb{R}^d$ satisfying an integrability condition (Gaussians included) and a finitely supported target, and determine the exact asymptotic behaviour of the error: $k^{3/2}$ times the squared 2-Wasserstein distance between the expected batch plan and the optimal plan converges to $4\Lambda/(3\sqrt{\pi})$, where $\Lambda$ is an explicit functional of the Laguerre cells of the optimal plan, the source density on their faces, and the covariance of the batch dual weights. The dimension enters only through $\Lambda$.
    
[^20]: 隐私保护的层次化预测

    Privacy-Preserving Hierarchical Forecasting

    [https://arxiv.org/abs/2612.01166](https://arxiv.org/abs/2612.01166)

    提出联邦层次化预测框架FHF，将联邦学习与协调者辅助的分布式预测协调相结合，在提供正式隐私保证的同时，实现与集中式线性协调代数等价的层次一致性预测。

    

    层次化预测通常假设整个层次结构中的数据是集中可用的。在实践中，这些数据可能属于不同的组织，由于隐私或商业敏感性而无法共享。然而，预测结果必须在整个层次结构中保持一致性。为了应对这一挑战，我们提出了联邦层次化预测（FHF），这是一个结合联邦学习与协调者辅助分布式预测协调的两阶段框架。在FHF中，预测所有者交换本地计算的贡献以获得一致的预测，其结果在代数上等同于集中式线性协调。我们还研究了联邦聚合期间的层次拓扑结构，即叶节点（LN-FHF）和完全层次化（CH-FHF），它们更加灵活且更贴近现实世界的应用场景。为了提供正式的隐私保证，我们进一步将FHF扩展为具备隐私保护能力的版本。

    arXiv:2612.01166v1 Announce Type: new  Abstract: Hierarchical Forecasting (HF) typically assumes that data from across the hierarchy are centrally available. In practice, these data may belong to different organisations and cannot always be shared because of privacy or commercial sensitivity. Nevertheless, forecasts must remain coherent across the hierarchy. To address this challenge, we propose Federated Hierarchical Forecasting (FHF), a two-stage framework combining federated learning with coordinator-assisted distributed forecast reconciliation. In FHF, forecast owners exchange locally computed contributions to obtain coherent forecasts, with results algebraically equivalent to centralised linear reconciliation. We also examine hierarchical topologies during federated aggregation, i.e. leaf-node (LN-FHF) and completely hierarchical (CH-FHF), which are more flexible and close to the real-world application. For providing formal privacy guarantee, we further extend FHF to Privacy-Prese
    
[^21]: 网络关联函数型时间序列的预测

    Forecasting Network-Linked Functional Time Series

    [https://arxiv.org/abs/2612.01135](https://arxiv.org/abs/2612.01135)

    该论文提出图-时间函数可加模型（GTFAM），通过结合节点内时间分量与跨节点图分量来预测网络关联的函数型时间序列，填补了现有方法忽略网络结构或不适用于图上函数型观测的空白。

    

    函数型时间序列常常出现在网络关联的环境中。一个代表性的例子是在地理上相互连接的多个地区随时间观测的按年龄分组的死亡率曲线集合。每个地区对应图中的一个节点，相邻地区之间的连接代表死亡率模式中潜在的相依性。我们将通过图相连接的函数型时间序列集合称为网络关联函数型时间序列。然而，现有的预测方法通常要么忽略网络结构，要么并非为图上的函数型观测而设计。为解决这一问题，我们开发了一种图-时间函数可加模型（GTFAM），该模型将节点内的时间分量与跨节点的图分量相结合，以预测未来的函数型观测。正则化促使这两个分量捕捉不同的预测信息。我们研究了该（方法/估计量）的有限样本性质……

    arXiv:2612.01135v1 Announce Type: cross  Abstract: Functional time series often arise in network-linked settings. A representative example is the collection of age-specific mortality curves observed over time across geographically connected regions. Each region corresponds to a node in a graph, and connections between neighboring regions represent potential dependence in the mortality patterns. We refer to collections of functional time series connected through a graph as network-linked functional time series. Existing forecasting methods, however, typically either ignore the network structure or are not designed for functional observations on a graph. To address this, we develop a graph-temporal functional additive model (GTFAM) that combines a within-node temporal component with a cross-node graph component to forecast future functional observations. Regularization encourages the two components to capture distinct predictive information. We study the finite-sample properties of the p
    
[^22]: Bertsimas-Sim优化的柯西Lasso回归

    Bertsimas-Sim Optimized Cauchy Lasso Regression

    [https://arxiv.org/abs/2612.01121](https://arxiv.org/abs/2612.01121)

    该论文提出BOCLR模型，利用Bertsimas-Sim鲁棒优化框架对柯西Lasso回归进行改进，在保留柯西重尾噪声建模能力的同时显著增强了对异常值的鲁棒性。

    

    稀疏回归方法（如LASSO）被广泛用于同时进行参数估计与变量选择，但在重尾噪声和数据中存在异常值的情况下，其有效性会显著降低。最近提出的柯西LASSO回归（CLR）模型通过引入由柯西分布导出的负对数似然损失来应对重尾场景。然而，尽管CLR非常适合对柯西分布误差进行建模，其公式构造并未明确增强对异常值的鲁棒性；此外，它所采用的某些数值方法只能提供迭代近似解，而非保证的精确全局最优解。为解决这些局限性，我们提出了一个新模型，称为Bertsimas-Sim优化的柯西LASSO回归（BOCLR），该模型在保持对柯西噪声建模能力的同时，增强了对异常值的鲁棒性。我们进一步研究了用于求解该……

    arXiv:2612.01121v1 Announce Type: cross  Abstract: Sparse regression methods such as LASSO are widely used for simultaneous estimation and variable selection, but their effectiveness can be significantly reduced under heavy-tailed noise and the presence of outliers in the data. The recently proposed Cauchy LASSO Regression (CLR) model addresses the heavy-tailed setting by adding a negative log-likelihood loss derived from the Cauchy distribution. However, although CLR is well suited to modeling Cauchy-distributed errors, its formulation does not explicitly enhance robustness against outliers. Also, it uses some numerical methods that provide iterative approximations rather than a guaranteed exact global optimum. To address these limitations, we propose a new model, called Bertsimas-Sim-Optimized Cauchy LASSO Regression (BOCLR), that enhances robustness to outliers while preserving the ability to model Cauchy noise. We further investigate a suitable optimization algorithm for solving th
    
[^23]: 谨防尖锐极小值：损失景观几何形态可预测水文模型的泛化能力

    Beware of Sharp Minima: Loss Landscape Geometry Predicts the Generalizability of Hydrological Models

    [https://arxiv.org/abs/2612.01073](https://arxiv.org/abs/2612.01073)

    该论文提出损失景观的几何形态（尖锐或平坦的极小值）可以预测水文模型在气候变化下的泛化能力，并首次将锐度感知最小化（SAM）技术引入水文学领域，在CAMELS基准数据集上验证了其有效性。

    

    在水文学中，许多参数配置在训练数据上表现出相近的性能，但其中（看似随机的）一部分在气候变化条件下无法泛化，导致部署后性能不佳。在本文中，我们旨在证明这种泛化失败可能是这些局部极值处损失景观底层结构所致。具体而言，我们假设位于尖锐极小值处的参数集泛化能力较差，而位于平坦极小值处的参数集具有较强的泛化能力。虽然优化平坦极小值在计算机科学领域已受到广泛关注，尤其是通过锐度感知最小化等算法，但这些技术在水文学界仍然鲜有探索。我们使用水文学中的标准基准数据集CAMELS，评估了SAM在寻找更具泛化能力的深度学习模型方面的有效性。

    arXiv:2612.01073v1 Announce Type: cross  Abstract: In hydrology, many parameter configurations exhibit comparable performance on training data, but a (seemingly random) subset of these fail to generalize under climate change, leading to poor post-deployment performance. In this paper, we aim to demonstrate that this failure to generalize may be a result of the underlying structure of the loss landscape at these local extrema. Specifically, we hypothesize that parameter sets at sharp minima have poor generalization ability while parameter sets at flat minima have strong generalization ability. While optimizing for flat minima has gained significant attention in computer science, most notably through algorithms like Sharpness-Aware Minimization (SAM), these techniques remain largely unexplored in the hydrology community. We evaluate the effectiveness of SAM in finding more generalizable deep learning models using the CAMELS dataset, a standard benchmark in hydrology. By demonstrating the
    
[^24]: 使用估计协方差参数的GP-UCB算法的收敛速率

    Convergence Rates of GP-UCB with Estimated Covariance Parameters

    [https://arxiv.org/abs/2612.01049](https://arxiv.org/abs/2612.01049)

    本文证明在贝叶斯设定下对Matérn核协方差参数进行顺序极大似然估计不会阻碍GP-UCB的无遗憾收敛，并揭示了方差与长度尺度估计误差可相互补偿、收敛速率还取决于最大采集值对真实最优值的低估程度这一新机制。

    

    贝叶斯优化（BO）在实践中通常通过极大似然方法估计高斯过程的协方差参数，而标准的遗憾分析均假设参数已知。在贝叶斯设定下，我们研究对Matérn核的边际方差和长度尺度进行顺序极大似然估计（MLE）如何影响GP-UCB的收敛性。我们首先证明，对于任意平滑度 $\nu>0$ 和有限维度，估计协方差参数并不会阻碍无遗憾收敛。然而，收敛速率不仅取决于在已评估位置处的预测精度，还取决于最大采集值对真实最优值的低估程度。为了理解协方差参数估计如何影响这一速率，我们证明边际方差与长度尺度的估计误差可以相互补偿。此外，我们发现降低关于目标函数的后验不确定性并不能……（摘要在此处截断）

    arXiv:2612.01049v1 Announce Type: cross  Abstract: Bayesian optimization (BO) commonly estimates Gaussian process covariance parameters by maximum likelihood in practice, whereas standard regret analyses assume known parameters. In the Bayesian setting, we study how sequential maximum likelihood estimation (MLE) of the marginal variance and length scale of a Mat\'ern kernel affects the convergence of GP-UCB. We first show that estimating covariance parameters does not prevent no-regret convergence for any smoothness $\nu>0$ and finite dimension. However, the convergence rate depends not only on predictive accuracy at evaluated locations but also on the extent to which the maximum acquisition value underestimates the true optimum. To understand how covariance parameter estimation affects this rate, we show that estimation errors in the marginal variance and length scale can compensate for each other. Furthermore, we find that reducing posterior uncertainty about the objective does not n
    
[^25]: 随机几何图中植入团与稠密子图的尖锐恢复阈值

    Sharp recovery thresholds for planted cliques and dense subgraphs in random geometric graphs

    [https://arxiv.org/abs/2612.01032](https://arxiv.org/abs/2612.01032)

    本文在固定维度环面上的随机几何图中，针对植入 $k$-团与植入稠密子图模型建立了精确与近似精确恢复的尖锐信息论阈值，证明几何结构相比经典 Erdős–Rényi 设定显著放宽了恢复条件，且所有阈值均可由多项式时间算法达到。

    

    我们研究了固定维度环面上随机几何图中植入的 $k$-团 $S$ 或大小为 $k$ 的植入稠密子图 $S$ 的精确恢复与近似精确恢复问题。$n$ 个顶点独立且均匀地分布在环面上。若一对不全包含于 $S$ 的顶点之间的距离不超过 $r_n$，则它们之间连一条边。而 $S$ 内部的顶点对要么总是相连（植入 $k$-团模型），要么当它们之间的距离不超过膨胀半径 $\lambda r_n$（其中 $\lambda>1$ 为常数）时相连（植入稠密子图模型）。对于这两种模型，我们建立了 $S$ 的精确恢复与近似精确恢复的尖锐信息论阈值。我们的结果表明，与经典的 Erdős–Rényi 设定相比，几何结构显著放宽了恢复的要求。此外，所有这些阈值均可由多项式时间算法达到……

    arXiv:2612.01032v1 Announce Type: cross  Abstract: We study exact and almost-exact recovery of a planted $k$-clique $S$ or a planted dense subgraph $S$ of size $k$ in a random geometric graph on a fixed-dimensional torus. The $n$ vertices are independently and uniformly distributed on the torus. A pair of vertices not both contained in $S$ is joined by an edge if the distance between them is at most $r_n$. A pair of vertices within $S$ is either always joined (the planted $k$-clique model) or joined whenever the distance between them is at most the dilated radius $\lambda r_n$ for some constant $\lambda>1$ (the planted dense subgraph model). For both models, we establish sharp information-theoretic thresholds for the exact and almost-exact recovery of $S$. Our results show that the geometric structure significantly relaxes the recovery requirements compared to the classical Erd\H{o}s--R\'enyi setting. Moreover, all of these thresholds are attained by polynomial-time algorithms, even wh
    
[^26]: 超越朗之万：利用1-形式上的Witten拉普拉斯算子采样多峰密度分布

    Beyond Langevin: Sampling Multimodal Densities using the Witten Laplacian on 1-forms

    [https://arxiv.org/abs/2612.00996](https://arxiv.org/abs/2612.00996)

    本文提出一种基于1-形式上Witten拉普拉斯算子的粒子采样算法，通过快速弛豫到连接多模态的转移路径后再退回廉价的朗之万动力学，实现了对强多峰概率分布的高效采样。

    

    我们提出了一种新算法，用于从概率密度 π ∝ e^(-V) 中采样，其中 V(x): ℝ^d → ℝ 是一个强多峰势函数。此类分布难以用标准的基于梯度的方法进行采样，因为其探索通常依赖于低效的扩散过程。受薛定谔算子、朗之万扩散与莫尔斯理论之间联系的启发，我们开发了一种基于粒子的方法，该方法利用快速弛豫到1-形式上所谓Witten偏微分方程的转移路径。一旦连接各模态的路径得到充分探索，该方法便退回到低成本的朗之万动力学，用于在近似凸的吸引盆内进行采样。数值实验表明，该方法优于传统的基于梯度的采样方法和相互作用粒子采样方法，并且与最先进的方法——并行回火相比，在更低成本下具有竞争力。

    arXiv:2612.00996v1 Announce Type: cross  Abstract: We introduce a new algorithm to sample from a probability density $\pi \propto e^{-V}$ with $V(x): \mathbb{R}^d \rightarrow \mathbb{R}$ a strongly multi-modal potential. Such distributions are challenging to sample from using standard gradient based methods, as exploration typically relies on inefficient diffusions. Inspired by connections between Schrodinger operators, Langevin diffusions and Morse theory, we develop a particle based method that exploits fast relaxation to transition pathways of the so-called Witten PDE on 1-forms. Once pathways joining modes are sufficiently well explored, the method relaxes to inexpensive Langevin dynamics for sampling within approximately convex basins. Numerical experiments demonstrate superior performance over conventional gradient based and interacting particle sampling methods and competitive performance at lower cost compared to a state of the art method, parallel tempering.
    
[^27]: 认证式Lipschitz优化的逐实例代价

    The instance-dependent price of certified Lipschitz optimization

    [https://arxiv.org/abs/2612.00986](https://arxiv.org/abs/2612.00986)

    该论文逐实例地精确刻画了在已知Lipschitz界下认证函数$\varepsilon$-最大化子所需的最少采样次数，给出了无噪声与含噪声情形下采样博弈的值及其随$\varepsilon\to0$的渐近常数。

    

    我们逐实例地确定：对于一个定义在 $[0,1]^d$ 上、具有已知 Lipschitz 界 $L$ 的函数 $f$，需要多少次函数求值才能认证其一个 $\varepsilon$-最大化器。在无噪声且 $\mathrm{Lip}(f)\le L$ 的情形下，我们刻画了采样博弈的值 $T^\ast_\varepsilon(f)$；当 $\mathrm{Lip}(f)\le L$ 时，$T^\ast_\varepsilon(f)\asymp\sigma^2L^dJ_\varepsilon$；当 $f$ 在其最大化子附近连续可微且这些最大化子为内点时，随着 $\varepsilon\to0$，相关比值趋于 $(d+1)(d+2)/2^d$。对于小的 $\varepsilon$，条件 $\mathrm{Lip}(f)\le L$……（摘要原文在此处截断）

    arXiv:2612.00986v1 Announce Type: cross  Abstract: We determine, instance by instance, how many evaluations are needed to certify an $\varepsilon$-maximizer of a function $f$ on $[0,1]^d$ with a known Lipschitz bound $L$. Without noise and with $\mathrm{Lip}(f)2$, the value $T^\ast_\varepsilon(f)$ of a sampling game; $T^\ast_\varepsilon(f)\asymp\sigma^2L^dJ_\varepsilon$ if $\mathrm{Lip}(f)(\sigma^2L^dJ_\varepsilon)\to(d+1)(d+2)/2^d$ as $\varepsilon\to0$ when $f$ is continuously differentiable near its maximizers and these are interior. For small $\varepsilon$, the condition $\mathrm{Lip}(f)
    
[^28]: 随机老虎机问题中可复制性的代价

    The Cost of Replicability in Stochastic Bandits

    [https://arxiv.org/abs/2612.00944](https://arxiv.org/abs/2612.00944)

    该论文证明了随机老虎机中可复制性在最坏情况下会带来 K 量级的额外遗憾代价（下界为 Ω(KH₁/(ρ²log K))），并提出联合消除算法在所有实例上达到 Õ(KH₁/ρ²) 的遗憾，相比以往损失 K² 因子的保证有显著改进。

    

    如果一个老虎机算法在两次共享随机种子但观察到独立奖励的执行中，能以至少 1−ρ 的概率拉动相同的臂序列，则称该算法是 ρ-可复制的。在没有可复制性要求时，依赖于实例的遗憾由 H₁=∑_{i:Δᵢ>0}1/Δᵢ 主导，不再额外依赖于臂数 K；而在有可复制性要求时，此前已知的下界仅涉及两臂情形。我们证明，在最坏情况下，可复制性会在 H₁/ρ² 之外带来一个 K 量级的因子代价（至多相差对数因子）。对于足够小的 ρ 和足够长的时间范围，每个 ρ-可复制算法都存在某个实例使其遗憾达到 Ω(KH₁/(ρ²log K))；同时，一种联合消除算法在每个实例上都能取得 Õ(ρ⁻²∑_{j=2}^K j/Δ₍ⱼ₎) ≤ Õ(KH₁/ρ²) 的遗憾，其中 Δ₍₂₎≤…≤Δ₍K₎ 为排序后的间隔；而以往的保证会额外损失一个 K² 的因子。

    arXiv:2612.00944v1 Announce Type: cross  Abstract: A bandit algorithm is $\rho$-replicable if two executions that share its random seed but observe independent rewards pull the same sequence of arms with probability at least $1-\rho$. Without replicability, instance-dependent regret is governed by $H_1=\sum_{i:\Delta_i>0}1/\Delta_i$, with no further dependence on the number of arms $K$; with replicability, the only known lower bound concerns two arms. We show that, in the worst case, replicability costs a factor of order $K$ beyond $H_1/\rho^2$, up to logarithmic factors. For sufficiently small $\rho$ and sufficiently long horizons, every $\rho$-replicable algorithm has an instance on which its regret is $\Omega(KH_1/(\rho^2\log K))$, and a joint elimination algorithm attains regret $\tilde{O}(\rho^{-2}\sum_{j=2}^K j/\Delta_{(j)})\le\tilde{O}(KH_1/\rho^2)$ on every instance, where $\Delta_{(2)}\le\dots\le\Delta_{(K)}$ are the sorted gaps; previous guarantees lose a factor of $K^2$. The
    
[^29]: pcpbench：分布偏移下逐类保形覆盖率的基准测试

    pcpbench: A Benchmark for Per-Class Conformal Coverage under Distribution Shift

    [https://arxiv.org/abs/2612.00905](https://arxiv.org/abs/2612.00905)

    本文提出pcpbench基准，在82种分布偏移条件下比较六种校准方法的最差类别覆盖率，发现Source-Mondrian方法在无偏移时表现稳定，但迁移到偏移后的CIFAR-100数据时，其最差类别覆盖率在80个组合中有77个低于匹配参考区间，揭示了类条件覆盖能力的退化。

    

    分类器可以在其90%的预测集中包含正确标签，同时却频繁遗漏某一个真实类别。在分布偏移下，即使整体覆盖率看起来充足，这些遗漏也可能造成严重影响。然而，观察到的最低类别覆盖率还取决于类别数量和每个类别的样本数量。我们提出了pcpbench，这是一个在82种偏移条件下比较六种校准方法的基准测试。它将最差类别覆盖率与具有相同类别数量和每类样本量的匹配参考基准进行比较，并在覆盖率之外同时报告预测集大小。Source-Mondrian方法在源数据上为每个类别校准单独的阈值，在所有9个无偏移设置中均保持在参考区间内。然而，将这些源阈值应用于具有100个类别的偏移CIFAR-100数据时，在80个条件-骨干网络组合中有77个的最差类别覆盖率低于参考区间。这一比较支持了类条件……

    arXiv:2612.00905v1 Announce Type: new  Abstract: A classifier can include the correct label in 90% of its prediction sets while frequently leaving out one true class. Under distribution shift, these misses can matter even when overall coverage looks adequate. Yet the lowest observed class coverage also depends on the number of classes and the number of examples per class. We introduce pcpbench, a benchmark that compares six calibration methods across 82 shift conditions. It compares worst-class coverage with a matched reference for the same class count and per-class sample sizes and reports prediction-set size alongside coverage. Source-Mondrian calibrates a separate threshold for each class on source data and stays within the reference band across all 9 settings without shift. Applying these source thresholds to shifted CIFAR-100 data at 100 classes places its worst-class coverage below the band in 77 of 80 condition-backbone pairs. This comparison supports a loss of class-conditional
    
[^30]: 乘积测度下学习Lipschitz算子的精确极小极大速率

    Sharp Minimax Rates for Learning Lipschitz Operators under Product Measures

    [https://arxiv.org/abs/2612.00555](https://arxiv.org/abs/2612.00555)

    本文在方差按 $j^{-\tau}$ 衰减的乘积测度输入下，证明了从 $m$ 个独立同分布样本学习希尔伯特空间间Lipschitz算子的精确极小极大误差速率为 $(\log m)^{-(\tau+1)/2}\sqrt{q\wedge\log m}$（对无穷输出维度一致成立），揭示了标量响应与任意维响应在同一总噪声下指数不同，确定性最优采样可达 $(\log m)^{-(\tau-1)/2}$，并构造了达到该速率的加权Hermite级数估计量。

    

    我们研究需要多少个点采样（point evaluations）才能将希尔伯特空间之间的Lipschitz映射确定到给定的预测精度。这些映射是有界的，输入分布已知，其坐标相互独立且服从高斯或均匀分布，方差按 $j^{-\tau}$ 阶衰减，其中 $\tau>1$。在 $m$ 个独立同分布的训练输入、完整响应观测、固定的总噪声界以及输出维度 $q$ 的条件下，我们证明了极小极大均方根预测误差的阶为 $(\log m)^{-(\tau+1)/2}\sqrt{q\wedge\log m}$，且该结论在输出维度趋于无穷时仍一致成立。因此，在相同的总噪声方差下，标量响应与无限制维度的函数型响应（场）会给出不同的指数。对于每个输出维度，最优放置的确定性采样点的误差阶为 $(\log m)^{-(\tau-1)/2}$。一种加权Hermite级数估计可以达到独立同分布采样下的速率。导数的算子范数与秩的界控制了该级数的截断误差。关于未观测张量特征映射的不确定性……（原文摘要在此处截断）

    arXiv:2612.00555v1 Announce Type: cross  Abstract: We study how many point evaluations determine a Lipschitz map between Hilbert spaces to a given prediction accuracy. The maps are bounded, and the input laws are known, with independent Gaussian or uniform coordinates and variances of order $j^{-\tau}$, $\tau>1$. With $m$ iid training inputs, full responses, a fixed total noise bound and output dimension $q$, we prove that the minimax root mean squared prediction error has order $(\log m)^{-(\tau+1)/2}\sqrt{q\wedge\log m}$, uniformly up to infinite output dimension. Scalar responses and fields of unrestricted dimension thus give different exponents at the same total noise variance. Optimally placed deterministic evaluations have error of order $(\log m)^{-(\tau-1)/2}$ for every output dimension. A weighted Hermite series attains the iid rate. Bounds on the operator norm and rank of the derivative control its truncation error. Uncertainty about the images of unobserved tensor features g
    
[^31]: 用于低秩分解的BatchMax采样

    BatchMax Sampling for Low-rank Factorization

    [https://arxiv.org/abs/2612.00508](https://arxiv.org/abs/2612.00508)

    该论文提出BatchMax采样方法，通过按残差范数平方成比例抽取小批次候选列并贪婪选择最优者，在理论上证明了其期望单步增益优于自适应残差采样（ARS），并给出了控制近似误差的充分迭代预算与批大小条件。

    

    列子集选择通过使用矩阵列的一个小子集的张成空间来近似该矩阵。我们研究了BatchMax方法，该方法以与残差范数平方成比例的概率抽取候选列，并选择使平方Frobenius误差下降最大的候选列。该方法将自适应残差采样（ARS）与小候选批次的贪婪评分相结合。我们推导出了精确的选择规律，并证明了在相同状态下，BatchMax的期望单步增益优于ARS。基于平均增益因子的确定性下界，我们给出了控制期望近似误差所需的充分迭代预算。对于相互正交的紧框架，我们给出了一个明确的充分批大小，使得在相同的选取次数下、在层级边界目标秩处，获得严格小于ARS的期望平方Frobenius误差。一个两步反例阐明了为什么仅凭局部增益占优并不意味着更小的最终误差。数值实验……

    arXiv:2612.00508v1 Announce Type: new  Abstract: Column subset selection approximates a matrix using the span of a small subset of its columns. We study BatchMax, which draws candidates with probabilities proportional to squared residual norms and selects the candidate giving the largest decrease in squared Frobenius error. This combines adaptive residual sampling (ARS) with greedy scoring of a small candidate batch. We derive the exact selection law and prove that the expected one-step gain dominates ARS at a common state. Deterministic lower bounds on averaged gain factors yield a sufficient iteration budget for controlling the expected approximation error. For mutually orthogonal tight frames, we give an explicit sufficient batch size for strictly smaller expected squared Frobenius error than ARS after the same number of selections at a level-boundary target rank. A two-step counterexample clarifies why local gain dominance alone does not imply smaller final error. Numerical experim
    
[^32]: 留窗法：马尔可夫缺失质量的最优方差与估计速率

    Leave-Window-Out: Optimal Variance and Estimation Rates for Markovian Missing Mass

    [https://arxiv.org/abs/2612.00443](https://arxiv.org/abs/2612.00443)

    该论文通过删除敏感性自约束不等式与块耦合技术，建立了马尔可夫链缺失质量的与字母表无关的最优方差界 $t_{\rm mix}/n$，并提出均方误差达 $T_{\rm mix}/n$ 的留窗估计器，解决了已有猜想并去除了对数因子。

    

    我们研究可数状态空间上一致混合马尔可夫链轨迹的平稳缺失质量。我们建立了一个与字母表规模无关、阶为 $t_{\rm mix}/n$ 的方差界，并给出了与之匹配的最坏情形下界。这解决了 Pananjady、Muthukumar 和 Thangaraj（JMLR, 2024）所猜测的混合时间依赖性，并额外去除了对数因子。通过针对删除敏感性的自约束不等式与块耦合相结合，我们得到了该方差界，且该界对任意初始分布同样成立。相同的覆盖界与跨缓冲区的耦合相结合，在给定混合时间上界 $T_{\rm mix}$ 的条件下，得到了一个均方误差阶为 $T_{\rm mix}/n$ 的留窗估计器，且不含近优的 WingIt 保证中的对数因子。核心比较方法还为估计任意固定窗口之外的缺失质量提供了精度保证。我们还给出了任意-s…（原文摘要在此处截断）

    arXiv:2612.00443v1 Announce Type: cross  Abstract: We study the stationary missing mass of a trajectory from a uniformly mixing Markov chain on a countable state space. We establish an alphabet-independent variance bound of order $t_{\rm mix}/n$, with a matching worst-case lower bound. This resolves the mixing-time dependence conjectured by Pananjady, Muthukumar and Thangaraj (JMLR, 2024), and additionally removes the logarithmic factor. Self-bounding inequalities for the deletion sensitivity, combined with block coupling, give the variance bound, which also holds for arbitrary initial laws. The same coverage bounds, combined with coupling across buffers, yield a leave-window-out estimator with mean-squared error of order $T_{\rm mix}/n$, without the logarithmic factor of the near-optimal WingIt guarantee, for a supplied mixing-time bound $T_{\rm mix}$. Core comparison also gives an accuracy guarantee for estimating the missing mass outside any fixed window. We also give an arbitrary-s
    
[^33]: 局部差分隐私多样本采样中相关性的作用

    The Role of Dependence in Locally Private Multi-Sampling

    [https://arxiv.org/abs/2612.00407](https://arxiv.org/abs/2612.00407)

    本文将局部差分隐私下的私有采样框架从单样本扩展到多样本采样，通过推导独立采样器的精确极小极大风险，证明了允许样本间相关性在三种情形下能显著提升采样复杂度，即在给定精度和隐私预算下可实现的最大样本数。

    

    私有采样已成为一种强大的框架，它能够在局部差分隐私（LDP）的保护下从输入分布 $P$ 生成样本。我们将该框架从单样本采样扩展到多样本采样，其中 $\epsilon$-LDP 的 $m$-采样器生成 $m$ 个样本，其联合分布在总变差距离下近似于 $P^{\otimes m}$。我们探讨允许发布的样本之间存在相关性究竟能带来多大收益。为此，我们将通过重复运行 $(\epsilon/m)$-LDP 单样本采样器所获得的独立 $m$-采样器，与允许相关性的 $\epsilon$-LDP $m$-采样器进行比较。我们在任意 $f$-散度下推导出了独立 $m$-采样器的精确极小极大风险，并揭示了三种不同的情形，在这些情形下相关性能够改善采样复杂度——即在给定总变差精度和隐私预算 $\epsilon$ 下可达到的最大样本数 $m$。对于定义在大小为 $k$ 的固定字母表上的分布，相关性将……（原文摘要在此处截断）

    arXiv:2612.00407v1 Announce Type: cross  Abstract: Private sampling has emerged as a powerful framework for generating a sample from an input distribution $P$ while protecting $P$ under local differential privacy (LDP). We extend this framework from single-sampling to multi-sampling, where an $\epsilon$-LDP $m$-sampler generates $m$ samples whose joint distribution approximates $P^{\otimes m}$ in total variation. We ask how much is gained by allowing dependence among the released samples. To this end, we compare independent $m$-samplers, obtained by repeating an $(\epsilon/m)$-LDP single-sampler, with $\epsilon$-LDP $m$-samplers that allow dependence. We derive exact minimax risks for independent $m$-samplers under arbitrary $f$-divergences and uncover three distinct regimes in which dependence improves \textit{sampling complexity}, the largest achievable $m$ at a given TV accuracy and privacy budget $\epsilon$. For distributions on a fixed alphabet of size $k$, dependence transforms t
    
[^34]: 均衡中的分类：最优决策规则的结构

    Classification in Equilibrium: Structure of Optimal Decision Rules

    [https://arxiv.org/abs/2612.00375](https://arxiv.org/abs/2612.00375)

    本文刻画了个体会策略性响应分类规则时最优决策规则的结构，证明无论设计者的线性目标如何，总存在确定性的最优规则将信号空间划分的区间数不超过个体可用行为数（双行为情形下配额约束至多增加一个分割点），并揭示这类最优规则可能出现奖励最低信号、抑制服从的反常现象。

    

    我们刻画了当被分类的个体会对规则做出反应时的最优二元分类问题。设计者承诺一个基于含噪声的、依赖行为的信号的分类规则，此后个体私下观察到自己的服从成本，并选择针对设计者规则最优化的行为。我们证明了一个简单的最优解总是存在：无论设计者的线性目标是什么——准确分类、最大化服从率、利用不服从者，还是其他任何目标——总存在某个最优规则是确定性的，并且将信号空间划分的区间数不超过个体可用的行为数量。在标准的双行为情形中，一个有约束力的容量（配额）约束至多使该界限额外增加一个分割点。我们随后证明这类最优解可能显得反常：仅追求准确分类的设计者可能会最优地奖励最低的信号，从而抑制服从。

    arXiv:2612.00375v1 Announce Type: new  Abstract: We characterize optimal binary classification when the individuals being classified respond to the rule. A designer commits to a classification rule based on a noisy behavior-dependent signal, after which an individual privately observes his or her cost of compliance and chooses a behavior optimized for the designer's rule. We show that a simple optimum always exists: whatever the designer's linear objective - accurate classification, maximal compliance, the exploitation of noncompliers, or anything else - some optimal rule is deterministic and partitions the signal space into no more intervals than the number of behaviors available to the individual. In the canonical two-behavior case, a binding capacity (quota) constraint raises this bound by at most one additional cut. We then show that such optima can appear pathological: a designer who seeks only accurate classification may optimally reward the lowest signals, depressing compliance 
    
[^35]: 精确Shapley值的代价：基于交互阶数的下界、确定性规则与ArraySHAP

    The Price of Exact Shapley Values: Lower Bounds by Interaction Order, Deterministic Rules, and ArraySHAP

    [https://arxiv.org/abs/2612.00325](https://arxiv.org/abs/2612.00325)

    该论文证明了精确计算Shapley值的评估次数下界——最多三个特征交互时约需n²/2次、最多四个时需n²次，并提出了达到该下界的闭式确定性规则及基于正交阵列的ArraySHAP方法。

    

    Shapley值通过为每个特征分配其份额来解释预测，但精确值需要在n个特征的所有2^n个联盟上计算模型输出。当只有小规模特征组交互时（如浅层提升树），所需的评估次数要少得多。我们确定了到底需要多少次。对于任何通过联盟值来查看模型的方法，即使是自适应方法，当最多三个特征交互时，精确Shapley值需要约n²/2次评估；最多四个特征交互时需要n²次；而精确成对交互指数的代价则高出一个数量级。基于特征较少出现或较少缺失的联盟的闭式规则，可在1+O(1/n)的因子范围内达到这些下界。添加一个正交阵列（一种固定的平衡联盟表）即得到ArraySHAP，在最多四个特征交互时它是确定性的且精确的。当更大的特征组交互时，在相同代价下，其平方误差比13种采样和回归方法中最优者小2.8倍至3000多倍。

    arXiv:2612.00325v1 Announce Type: new  Abstract: Shapley values explain a prediction by giving each feature its share, but exact values take the model's output on all $2^n$ coalitions of $n$ features. Far fewer suffice when only small groups of features interact, as in shallow boosted trees. We determine how few. For every method that sees the model through coalition values, even an adaptive one, exact Shapley values need about $n^2/2$ evaluations when at most three features interact and $n^2$ when at most four; exact pairwise interaction indices cost what values cost one order higher. Closed-form rules on the coalitions with few features present or few absent attain these bounds within a factor $1+O(1/n)$. Adding one orthogonal array, a fixed table of balanced coalitions, gives ArraySHAP, deterministic and exact when at most four features interact. When larger groups interact, its squared error at equal cost was 2.8 to over 3,000 times smaller than for the best of 13 sampling and regr
    
[^36]: 对手引导在线学习理论

    A Theory of Adversary-Directed Online Learning

    [https://arxiv.org/abs/2612.00319](https://arxiv.org/abs/2612.00319)

    该论文首次提出“对手引导在线学习”这一新模型——学习者预先知晓全部实例、而对手自适应决定其出现顺序——并证明其研究图景与传统对抗性在线学习截然不同，在可实现情形下给出了极小极大错误数速率的三分法刻画。

    

    我们引入了“对手引导在线学习”这一新问题：学习者在学习开始前就已知晓全部实例集合，而对手会在学习过程中自适应地决定这些实例的呈现顺序。令人惊讶的是，尽管这一问题在概念上与传统对抗性在线学习颇为相似，且相关模型（包括直推式、自导向和最优顺序模型）已被广泛探索，这一表述此前却从未被研究过。然而，通过运用新技术，我们证明对手引导在线学习的研究图景与传统对抗性在线学习存在显著差异。在可实现设定下，我们建立了极小极大错误数可能速率的三分法。具体而言，对于学习时域 $\operatorname{T}$，极小极大错误数的量级只可能是 $\Theta(\operatorname{T})$、$\Theta(\log \ldots$（原摘要至此截断）

    arXiv:2612.00319v1 Announce Type: cross  Abstract: We introduce the problem of \emph{adversary-directed} online learning, in which the learner is aware of the set of instances in advance, and an adversary adaptively determines their ordering during the learning process. Surprisingly, this formulation has not been previously studied, perhaps due to its conceptual resemblance to the traditional adversarial online learning problem, despite related models, including the transductive, self-directed, and best-order, having been extensively explored. However, by utilizing novel techniques, we demonstrate that the landscape of adversary-directed online learning significantly diverges from that of traditional adversarial online learning. In the realizable setting, we establish a trichotomy of possible rates of the minimax number of mistakes. Specifically, for a learning horizon $\operatorname{T}$, the minimax number of mistakes can only be of the orders $\Theta(\operatorname{T})$, $\Theta(\log 
    
[^37]: 它抵消了：面向白化算子的 $O(r^2)$ Cholesky 更新

    It Cancels: $O(r^2)$ Cholesky Updates for Whitened Operators

    [https://arxiv.org/abs/2612.00246](https://arxiv.org/abs/2612.00246)

    该论文发现当 $A_w$ 已构建时，$L$ 的中间因子会从增广 Givens 旋转的两侧精确抵消，从而将秩-1 扰动下白化算子的更新成本从 $O(r^3)$ 重分解降至 $O(r^2)$。

    

    许多序贯贝叶斯方法需要维护一个白化算子 $A_w = L^{-1}ML^{-\top}$，其中 $L$ 是 $r \times r$ 的核矩阵、精度矩阵或曲率矩阵的 Cholesky 因子。当底层矩阵发生秩-1 扰动时，现有技术只传播单侧量 $L^{-1}B$；而刷新三明治形式的算子 $A_w$ 需要完整的 $O(r^3)$ 重新分解，这主导了迭代成本，在自然梯度方法中最多可占每步时间的 91%。我们证明这一成本是不必要的。一旦 $A_w$ 已被构建，$L$ 的中间因子会从增广 Givens 旋转的两侧精确抵消，更新后的 $(L^+)^{-1}M^+(L^+)^{-\top}$ 可以通过将这些旋转双侧应用于一个零填充矩阵，再进行一次秩-1 修正，在 $O(r^2)$ 时间内恢复得到。我们提供了自洽的推导、稳定性界，以及在 C++、CUDA/Triton 和 MLX/Metal 上的实现。

    arXiv:2612.00246v1 Announce Type: new  Abstract: Many sequential Bayesian methods maintain a whitened operator $A_w = L^{-1}ML^{-\top}$, where $L$ is the Cholesky factor of an $r \times r$ kernel, precision, or curvature matrix. When the underlying matrix changes by a rank-$1$ perturbation, existing techniques propagate only one-sided quantities $L^{-1}B$; refreshing the sandwiched operator $A_w$ requires a full $O(r^3)$ re-factorization that dominates iteration cost, consuming up to 91% of per-step time in natural gradient methods. We show that this cost is unnecessary. Once $A_w$ is formed, intermediate factors of $L$ cancel exactly from both sides of the augmented Givens rotations, and the updated $(L^+)^{-1}M^+(L^+)^{-\top}$ can be recovered in $O(r^2)$ time by applying the rotations double-sidedly to a zero-padded matrix, followed by a rank-$1$ correction. We provide a self-contained derivation, stability bounds, and implementations in C++, CUDA/Triton, and MLX/Metal, with an AMD 
    
[^38]: 量身定制于应用特定偏好的技能评分

    Skill Scores Tailored to Application-Specific Preferences

    [https://arxiv.org/abs/2612.00085](https://arxiv.org/abs/2612.00085)

    本文提出一种技能评分方法论，使研究者既能建立性能排名，又能明确排名背后的应用特定偏好，并将分数解释为相对于基线或随机性能的技能水平。

    

    arXiv:2612.00085v1 公告类型：新 摘要：评估算法、模型和方法的方法论构成了许多科学共同体立足的基础，尤其是计算机视觉和模式识别领域。文献中已经提出了无数的分数（也称为指标）。然而，这些分数往往被随意选择或通过模仿他人来选择，而没有充分了解人们可以从这些分数中安全地得出什么结论。在这项工作中，我们关注能够实现三个经常必要目标的分数：(i) 比较性能并确定哪一个比另一个更差或与之相当，从而建立排名；(ii) 清楚地理解与这些既定排名相对应的应用特定偏好；(iii) 将分数所取的值解释为相对于某个给定的、被认为轻易即可实现的性能集合（例如，通过纯随机方式或基线解决方案获得的性能）的技能水平。我们首先采用一个框架……

    arXiv:2612.00085v1 Announce Type: new  Abstract: The methodology for evaluating algorithms, models, and methods forms the shoulders on which many scientific communities stand, particularly those of computer vision and pattern recognition. Countless scores (also known as metrics) have been proposed in the literature. Yet, they are often chosen arbitrarily or by imitation, without sufficient knowledge about what conclusions one can safely draw from them. In this work, we focus on scores that enable three often necessary things. (i) To compare performances and determine which is worse than or equivalent to another, and thus to establish rankings. (ii) To have a crystal-clear understanding of the application-specific preferences corresponding to these established rankings. (iii) To interpret the value taken by the score as the skill relative to some given set of performances considered as trivially achievable, e.g., by pure chance or through baseline solutions. We start by adopting a frame
    
[^39]: 广义正交Procrustes问题最小二乘估计量的不确定性量化

    Uncertainty Quantification of Least Squares Estimator for Generalized Orthogonal Procrustes Problems

    [https://arxiv.org/abs/2612.00054](https://arxiv.org/abs/2612.00054)

    本文针对广义正交Procrustes问题的全局最小二乘估计量建立了严格的不确定性量化理论，克服了二阶解析展开缺失的障碍，为置信区域构建和估计量可靠性评估提供了理论保证。

    

    广义正交Procrustes问题（GOPP）旨在恢复能够最佳对齐多个点云的刚性变换，在三维几何、计算机视觉和生物医学领域有着广泛的应用。尽管该问题十分重要，但由于其非凸的正交性约束，求解颇具挑战性。幸运的是，广义幂法（GPM）已被证明非常有效，在合理条件下理论上可保证收敛到全局最小二乘（LS）估计量。然而，该全局LS估计量的统计推断在很大程度上仍是一个悬而未决的问题。具体而言，由于缺乏精确的二阶解析展开，无法实现严格的不确定性量化（UQ），而UQ对于构建置信区域和评估估计量可靠性至关重要。尽管近期针对正交群同步问题开发的不确定性量化框架提供了潜在范式，但其通用性严重不足，往往无法适……（摘要在此处截断）

    arXiv:2612.00054v1 Announce Type: cross  Abstract: The generalized orthogonal Procrustes problem (GOPP) aims to recover rigid transformations that best align multiple point clouds and has broad applications in 3D geometry, computer vision, and biomedicine. Despite its importance, the problem is challenging due to the nonconvex orthogonality constraints. Fortunately, the generalized power method (GPM) has proven highly effective, theoretically guaranteed to converge to the global least squares (LS) estimator under reasonable conditions. Yet, the statistical inference of this global LS estimator remains largely an open problem. Specifically, the absence of an exact second-order analytic expansion prevents rigorous uncertainty quantification (UQ), which is vital for constructing confidence regions and evaluating estimator reliability. While recent UQ frameworks developed for orthogonal group synchronization offer a potential paradigm, they severely lack universality, often failing to acco
    
[^40]: 一种用于稀疏高斯图模型的偏相关尖峰-厚板估计器

    A Partial Correlation Spike-and-Slab Estimator for Sparse Gaussian Graphical Models

    [https://arxiv.org/abs/2611.41577](https://arxiv.org/abs/2611.41577)

    该论文提出偏相关尖峰-厚板（PCSS）估计器，通过在偏相关系数上施加尖峰-厚板先验来估计稀疏高斯图模型，仅含一个由样本量和变量个数决定的超参数，具有尺度不变性，并可在弱耦合条件下恢复真实图结构。

    

    我们提出了稀疏高斯图模型的偏相关尖峰-厚板估计器，该方法在偏相关系数上施加尖峰-厚板先验。由于偏相关系数是有界的，厚板部分可以采用均匀分布，从而只留下一个超参数，而厚板的混合权重则从数据中推断得出。这样，较大的偏相关系数几乎不会受到惩罚，且估计出的图对变量的重新缩放具有不变性。我们通过选择超参数，使得当变量相互独立时，估计器倾向于选择空图；所选的超参数值仅取决于样本量和变量个数，因此一次拟合即可满足需求。在弱耦合条件下，并从一个能够将真实边与其他变量对区分开的初始估计出发，拟合算法能够恢复真实图的支撑集，其误差由采样误差的某个倍数所界定，且该倍数不依赖于超参数。在基于三个随……（原文摘要在此处截断）的模拟中

    arXiv:2611.41577v1 Announce Type: cross  Abstract: We propose the partial correlation spike-and-slab (PCSS) estimator of a sparse Gaussian graphical model, which places a spike-and-slab prior on the partial correlations. Because partial correlations are bounded, the slab can be uniform, leaving a single hyperparameter, while the mixture weight of the slab is inferred from the data. Large partial correlations are then nearly unpenalized, and the estimated graph is invariant to rescaling the variables. We select the hyperparameter so that, when the variables are independent, the estimator favours the empty graph. The selected value depends only on the sample size and the number of variables, so a single fit suffices. Under a weak-coupling condition, and from an initial estimate that separates true edges from other pairs, the fitting algorithm recovers the support with errors bounded by a multiple of the sampling error that does not depend on the hyperparameter. In simulations on three ra
    
[^41]: 基于亚指数LWE的Junta与决策树学习的困难性

    Hardness of Learning Juntas and Decision Trees from Subexponential LWE

    [https://arxiv.org/abs/2611.41514](https://arxiv.org/abs/2611.41514)

    该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。

    

    我们在对带误差学习（LWE）的定量困难性假设下，证明了学习junta函数与决策树的时间下界。这些下界在分布无关的可实现PAC模型中成立，即使对非正规学习器也适用。假设对某个固定常数β∈(1/2,1)，维度为n的LWE不存在具有常数优势的2^{O(n^β)}时间区分器，我们证明：对于κ(N)=Ω((log N)^{1/β−1}(log log N)^2)，N个变量上的κ(N)-junta函数以及至多含2^{κ(N)}个叶节点的决策树均不能在多项式时间内被学习。这给出了亚对数junta与亚多项式规模决策树的困难性。若将LWE假设加强为排除2^{o(n)}时间区分器，则阈值可降至κ(N)=ω(log log N · log log log N)。此外，我们在两种假设下均得到了定量的下界。特别地，在更强的假设下，我们排除了N^{o(log N/…}（注：原文摘要在此处截断）

    arXiv:2611.41514v1 Announce Type: new  Abstract: We prove time lower bounds for learning juntas and decision trees under quantitative hardness assumptions on learning with errors (LWE). Our bounds hold in the distribution-free realizable PAC model, even for improper learners. Assuming that, for some fixed $\beta\in(1/2,1)$, LWE in dimension $n$ has no $2^{O(n^\beta)}$-time distinguisher with constant advantage, we prove that for $\kappa(N)=\Omega((\log N)^{1/\beta-1}\,(\log\log N)^2)$, neither $\kappa(N)$-juntas on $N$ variables nor decision trees with at most $2^{\kappa(N)}$ leaves are polynomial-time learnable. This gives hardness for sublogarithmic juntas and subpolynomial-size decision trees. Strengthening the LWE assumption to exclude $2^{o(n)}$-time distinguishers lowers the threshold to $\kappa(N)=\omega(\log\log N\,\log\log\log N)$.   Moreover, we obtain quantitative lower bounds under both assumptions. In particular, under our stronger assumption, we rule out $N^{o(\log N/(\lo
    
[^42]: 递归状态增强语言模型：预训练语言模型的持久潜在状态自适应

    Recursive State-Augmented Language Models: Persistent Latent-State Adaptation of Pretrained Language Models

    [https://arxiv.org/abs/2611.16375](https://arxiv.org/abs/2611.16375)

    该论文提出递归状态增强语言模型（Recursive SALM），通过随每次观测持续演化的持久潜在状态为冻结的预训练语言模型生成自适应调整，仅凭 64 维状态即可达到与使用完整上下文的基线相当的准确率。

    

    语言模型依赖于有限的词元上下文，这限制了对早期交互信息的获取。我们提出了递归状态增强语言模型，这是一个框架：其中持久的潜在状态随每次观测而演化，并生成对预训练语言模型的自适应调整。模块化的“读取-转移-写入”架构将观测编码、潜在状态动态与预测器自适应分离开来。我们开发了确定性与随机两种形式的表述。实验仅评估了采用冻结 GPT-2 small 的确定性 SALM，并将其解码器上下文中的早期证据排除在外。在一项四轮假设-推理任务中，潜在门控 LoRA 达到了 89.1% 的准确率，与使用完整上下文训练的 LoRA 基线（88.0%）相当，而早期证据仅通过一个 64 维的状态来提供。将状态置零或打乱会显著降低准确率。在一项包含训练中未见过的码词的两轮任务中，若干接口……（摘要在此处被截断）

    arXiv:2611.16375v1 Announce Type: cross  Abstract: Language models rely on finite token contexts, limiting access to earlier interactions. We introduce Recursive State-Augmented Language Models (Recursive SALM), a framework in which a persistent latent state evolves with each observation and generates adaptations of a pretrained language model. A modular read-transition-write architecture separates observation encoding, latent dynamics, and predictor adaptation. We develop deterministic and stochastic formulations.   The experiments evaluate only deterministic SALM with frozen GPT-2 small and exclude earlier evidence from its decoder context. On a four-turn hypothesis-inference task, latent-gated LoRA reaches 89.1% accuracy, comparable to 88.0% for a trained full-context LoRA baseline, with earlier evidence available solely through a 64-dimensional state. Zeroing or shuffling the state substantially reduces accuracy. In a two-turn task with codewords unseen in training, several interfa
    
[^43]: 预测模型在哪里失准，对谁失准？基于结果学习的“口袋”局部审计方法

    Where Is a Prediction Model Miscalibrated, and for Whom? Local Audits in Outcome-Learned Pockets

    [https://arxiv.org/abs/2611.02639](https://arxiv.org/abs/2611.02639)

    该论文提出一种局部审计方法，通过基于结果重要性学习相似性“口袋”来定位预测模型在哪里失准以及对哪些人口群体存在系统性预测偏差，弥补了总体平均值和AUC等指标掩盖局部失准问题的不足。

    

    总体平均值、群体层面的平均值以及诸如AUC之类的排序指标，可能会掩盖预测模型在哪些观测集合上系统性高估或低估的情况。我们提出了一种审计方法，旨在回答模型在哪里失准（即在哪些相似观测集合中，模型平均而言存在高估或低估）以及对谁失准（在同一集合内，其平均预测误差是否在人口群体（如种族或性别）之间存在差异）。该方法利用随机森林相似性将观测值划分为“口袋”（pockets），这实际上是根据每个特征对结果预测的重要性进行加权，并辅以岭回归分组。口袋在一个样本上学习，在另一个独立样本上检验，并采用可容忍医院等单位内部相关性的同时置信区间；该审计仅基于特征、结果和固定的预测值运行，无需访问模型内部结构。在17个植入特定群体误差的模拟场景中……（原文摘要至此截断）

    arXiv:2611.02639v2 Announce Type: replace-cross  Abstract: Overall and group-level averages, and ranking metrics such as the AUC, can hide sets of observations for which a prediction model systematically over- or under-predicts. We present an audit that asks where a model is miscalibrated (in which sets of similar observations it over- or under-predicts on average) and for whom (whether its average prediction error differs between demographic groups, such as by race or sex, within the same set). It groups observations into pockets using random-forest similarity, which in effect weighs each feature by its importance for predicting the outcome, with a ridge-regression grouping alongside. Pockets are learned on one sample and tested on another, with simultaneous confidence intervals that allow for correlation within units such as hospitals; the audit works from features, outcomes and fixed predictions, not model internals. In 17 simulation scenarios with an error planted for one group, th
    
[^44]: 置信度并非承诺：对类型化决策模型的参考审计

    Confidence Is Not a Promise: A Reference Audit of Typed Decision Models

    [https://arxiv.org/abs/2610.36311](https://arxiv.org/abs/2610.36311)

    该审计研究表明，类型化决策模型输出的概率只许可群体层面的统计保证而非单次决策的承诺——点估计阈值在190次评估中有147次失守，Beta下界规则虽无保证却比Learn then Test裁决更多项目，而跨语言与输入噪声会轻易打破在干净英语文本上校准的准确率承诺。

    

    类型化决策模型返回的是调用方所提供选项之上的概率分布，而软件往往将这个数字当作一种保证来对待。我们测量了这一概率究竟许可了什么，将开放权重的 Laya（五个检查点）与仅能通过 API 访问的 Jev 1.13 进行了比较。一个概率所许可的是关于决策群体层面的陈述，而非关于单个决策的陈述；一个在其独立裁决的案例上承诺某准确率的门槛，只有在其流量相似的数据上检验过下界之后，才能守住这一承诺。在 190 次可交换评估中，由点估计选出的阈值在 147 次中打破了承诺，Learn then Test 在全部评估中都守住了承诺，而 Beta 下界规则在 128 次评估中平均裁决的项目多于 Learn then Test，且没有任何一次更少，但它并不具备相应的保证。在英语上校准的 Jev，在 51 个语言区域中仅有 8 个守住了 95% 的承诺。普通的输入噪声即可打破基于干净文本校准的承诺，而在探索性运行中……（原文此处截断）

    arXiv:2610.36311v1 Announce Type: cross  Abstract: Typed decision models return a probability distribution over options supplied by the caller, and software tends to act on that number as if it were a guarantee. We measure what it licenses, comparing the open-weight Laya, in five checkpoints, with Jev 1.13, available only through an API. A probability licenses a statement about groups of decisions, not about one decision, and a gate that promises an accuracy among the cases it decides alone keeps that promise only with a lower bound checked on data like its traffic. Across 190 exchangeable evaluations, a threshold chosen by point estimate breaks the promise in 147, Learn then Test keeps it in all of them, and a Beta lower-bound rule decides more items on average than Learn then Test in 128 and fewer in none, without its guarantee. Calibrated in English, Jev keeps a promise of 95% in 8 of 51 locales. Ordinary typing noise breaks a promise calibrated on clean text, and, in exploratory ru
    
[^45]: 使用双曲目标条件强化学习超越1000层欧几里得网络

    Outperforming 1000 Euclidean Layers With Hyperbolic Goal-Conditioned RL

    [https://arxiv.org/abs/2610.20009](https://arxiv.org/abs/2610.20009)

    通过将对比强化学习中的欧几里得距离替换为双曲空间的测地距离，仅64层深的双曲智能体就能以超过12倍的训练速度和约13倍的参数量优势，超越1024层欧几里得网络的导航性能。

    

    将自监督对比强化学习（CRL）扩展到1000层欧几里得神经网络已经实现了最先进的目标达成性能，但其实际运行时间随深度线性增长。我们发现，改变几何结构可以用浅得多的网络实现更强的性能。这在复杂导航环境中尤为重要，因为墙壁会使路径距离与欧几里得距离产生显著偏差。在U形迷宫中，我们证明了路径越长，其与欧几里得距离的偏差就越大。双曲CRL通过将CRL对比目标中的欧几里得距离替换为双曲空间中的测地距离来解决这种不匹配问题。在困难导航任务上，归纳偏置胜过规模：深度为64的双曲智能体超越了1024层深的欧几里得网络，同时训练速度快12倍以上，参数量少约13倍。我们观察到双曲智能体的行为在质上……

    arXiv:2610.20009v1 Announce Type: new  Abstract: Scaling self-supervised contrastive reinforcement learning (CRL) to 1000-layer Euclidean neural networks has enabled state-of-the-art goal-reaching performance, yet wall-clock time scales linearly with depth. We find that changing the geometry achieves stronger performance with far shallower networks. This matters in complex navigation environments, where walls can make route distance deviate substantially from Euclidean distance. In a U-shaped maze, we show that the longer the route, the more it deviates from Euclidean distance. Hyperbolic CRL addresses this mismatch by replacing Euclidean distances in CRL's contrastive objective with geodesic distances in hyperbolic space. On hard navigation tasks, inductive bias beats scale: depth 64 hyperbolic agents outperform 1024-layer-deep Euclidean networks while training more than $12 \times$ faster and using about $13 \times$ fewer parameters. We observe that hyperbolic agents behave qualitati
    
[^46]: 任意时刻有效的基于模拟的假设检验

    Anytime-valid simulation-based hypothesis testing

    [https://arxiv.org/abs/2610.08210](https://arxiv.org/abs/2610.08210)

    本文针对只能获得模拟样本而无解析密度的假设检验问题，构造了 e 检验鞅，实现了任意时刻有效的一类错误控制、几何衰减的二类错误界和渐近满功效的序贯检验。

    

    对于给定的独立同分布数据 $(X_t)_{t \in \mathbb{N}} \sim Q$，我们研究如下假设检验问题：$H_0: Q = P_0$ 对 $H_1: Q = P_1$，其中 $P_0$ 和 $P_1$ 是两个不同的模型概率分布。与标准设定中给定解析密度函数 $p_0$ 和 $p_1$ 不同，本文考虑的是无密度设定，即我们只能获得独立同分布的模拟样本 $(Z^0_t)_{t \in \mathbb{N}} \sim P_0$ 和 $(Z^1_t)_{t \in \mathbb{N}} \sim P_1$。针对这种基于模拟的假设检验设定，我们构造了一个 e 检验鞅，由此得到的序贯检验具有任意时刻有效的一类错误保证、近似增长最优性、几何衰减的二类错误界以及渐近功效为 1。我们构造中使用的大多数要素都是众所周知概念的变体。本文的价值在于以紧凑的方式呈现了一种有效的、任意时刻有效的无密度模拟假设检验解决方案。

    arXiv:2610.08210v1 Announce Type: cross  Abstract: For a given data distribution $(X_t)_{t \in \mathbb{N}} \sim Q$ i.i.d., we investigate the hypothesis testing problem: $H_0: Q = P_0$ vs. $H_1: Q = P_1$, for two different model probability distributions $P_0$ and $P_1$. In contrast to the standard setting, where analytic densities $p_0$ and $p_1$ are given, here, we consider the density-free setting, where we only have access to i.i.d. simulations $(Z^0_t)_{t \in \mathbb{N}} \sim P_0$ and $(Z^1_t)_{t \in \mathbb{N}} \sim P_1$. For this simulation-based hypothesis testing setting, we construct an e-test martingale, resulting in a sequential test with anytime-valid type-I error guarantees, approximate growth optimality, geometrically decaying type-II error bounds, and asymptotic power one. Most ingredients used in our constructions are variants of well known concepts. The value of this paper lies in the compact presentation of an effective, anytime-valid solution for the density-free si
    
[^47]: 关于区间遗憾与动态遗憾之间关系的研究

    On the Relation Between Interval Regret and Dynamic Regret

    [https://arxiv.org/abs/2609.34423](https://arxiv.org/abs/2609.34423)

    本文通过构造困难实例证明，具有最优区间遗憾的算法并不能自动获得最优动态遗憾，从而反驳了“局部保证蕴含全局保证”的猜想，揭示了这两种遗憾度量之间的本质区别。

    

    非平稳在线学习受到了广泛关注，因为标准的静态遗憾不足以指导变化环境中的算法设计。为了解决这一局限性，两个代表性指标在互补方向上强化了静态遗憾：区间遗憾衡量每个局部时间区间上的静态遗憾，动态遗憾衡量相对于时变比较器的全局性能。先前的工作通常认为区间遗憾更强，直觉上期望局部保证能蕴含全局保证。这导致了一个猜想：具有最优区间遗憾的算法应该能自动获得最优动态遗憾。我们反驳了这种度量层面蕴含关系的直觉。我们构造了困难实例，证明具有最优区间遗憾的算法无法实现最优动态遗憾，这一结果对凸损失和曲率损失（包括指数凹和强凸）均成立。

    arXiv:2609.34423v2 Announce Type: replace  Abstract: Non-stationary online learning has attracted much attention, as the standard static regret is inadequate to guide algorithm design in changing environments. To address this limitation, two representative metrics strengthen static regret in complementary directions: interval regret, which measures static regret over every local time interval, and dynamic regret, which measures global performance against time-varying comparators. Prior work often regards interval regret as stronger, intuitively expecting local guarantees to imply global ones. This has led to the conjecture that an algorithm with optimal interval regret should automatically attain optimal dynamic regret, albeit with changing comparators.   We refute the intuition of a metric-level implication. We construct hard instances where an algorithm with optimal interval regret fails to achieve optimal dynamic regret, for both convex and curved losses (including exp-concave and s
    
[^48]: 神经逼近与极小极大回归中网络规模与参数幅值之间的最优权衡

    Optimal Tradeoffs Between Network Size and Parameter Magnitude in Neural Approximation and Minimax Regression

    [https://arxiv.org/abs/2609.25710](https://arxiv.org/abs/2609.25710)

    本文建立了固定深度神经网络中网络宽度与参数幅值之间的最优权衡，证明使用有界1-Lipschitz二分-三角激活函数逼近β-Hölder类的最优误差率为[N²log(eNT)]^(-β/d)，且该速率对所有固定全局Hölder激活函数均匹配下界。

    

    神经网络的统计精度取决于其逼近能力以及从数据中拟合的函数类的复杂度。虽然增加网络规模是改善逼近的自然途径，但参数幅值提供了另一种资源，其在这两方面的作用必须被量化。我们使用一个初等的有界1-Lipschitz二分-三角激活函数，在固定深度下建立了尖锐的宽度-幅值权衡。对于[0,1]^d上的单位β-Hölder球（0<β≤1），当网络宽度满足N≥2d+3且参数幅值以T≥1为界时，最优L^p逼近误差（0<p<∞）的阶为[N²log(eNT)]^(-β/d)。对于每个固定的全局Hölder激活函数，均成立匹配的下界；其Hölder指数只影响常数而不影响速率。在有界设计密度和独立中心化亚高斯噪声条件下，在该函数类上的近似最小二乘……

    arXiv:2609.25710v1 Announce Type: cross  Abstract: The statistical accuracy of neural networks depends on both their approximation power and the complexity of the class fitted from data. While increasing network size is a natural way to improve approximation, parameter magnitude provides another resource whose role must be quantified in both respects. We establish a sharp width--magnitude tradeoff at fixed depth using one elementary bounded $1$-Lipschitz Dyadic--Triangular Activation. For the unit $\beta$-H\"older ball on $[0,1]^d$ with $0<\beta\leq1$, the optimal $L^p$ approximation error for $0<\infty$ is of order $[N^2\log(eNT)]^{-\beta/d}$ when the network width satisfies $N\geq2d+3$ and the parameter magnitudes are bounded by $T\geq1$. Matching lower bounds hold for every fixed globally H\"older activation; its H\"older exponent affects the constants but not the rate. Under bounded design densities and independent centered sub-Gaussian noise, approximate least squares over the ful
    
[^49]: 基于观测样本混合与回收的优势臂识别

    Dominant Arm Identification with Mixing and Recycling Observed Samples

    [https://arxiv.org/abs/2608.01545](https://arxiv.org/abs/2608.01545)

    本文提出了一种新颖的优势臂识别准则，通过优势得分准则与联合混合回收机制及双重稳健估计器，实现所有手臂经验分布函数的同时收敛，从而高效计算全局手臂优势。

    

    经典的最佳臂识别方法根据平均奖励对手臂进行排序。在该准则下，均值相同的手臂被视为同等理想，即使有些手臂能产生稳定的奖励，而另一些手臂则是通过罕见的大额奖励达到该均值。这促使我们基于手臂实际奖励在所有手臂奖励分布中的落点位置来比较各手臂。为此，我们提出了一种新颖的优势臂准则以及具有理论保证的高效估计器。我们的方法依赖于两项关键技术革新：(i) 一种优势得分准则，即某手臂在划分后的奖励空间上胜过局部优势臂；(ii) 一种联合混合与回收机制，结合双重稳健估计器，保证所有手臂的经验分布函数同时收敛。这些关键创新为高效计算全局手臂优势铺平了道路。我们提出的消除算法能够识别……

    arXiv:2608.01545v2 Announce Type: replace-cross  Abstract: Classical best-arm identification ranks arms by their mean rewards. Under this criterion, arms with the same mean are equally desirable, even if some yield consistent rewards while others attain that mean through rare, large rewards. This motivates comparing arms based on where their realized rewards fall within the reward distributions of all arms. We therefore introduce a novel dominant arm criterion and an efficient estimator with theoretical guarantees. Our approach relies on two key technical innovations: (i) a dominance score criterion that an arm beats the locally dominant arm over the partitioned reward space and (ii) a joint mixing and recycling mechanism coupled with a doubly robust estimator that guarantees simultaneous convergence of the empirical distribution functions for all arms. These key innovations pave the way to efficient computation of global arm dominance. Our proposed elimination algorithm identifies the
    
[^50]: Cluster LOCO：用于解释聚类的特征重要性方法

    Cluster LOCO: Feature Importance For Interpreting Clusters

    [https://arxiv.org/abs/2606.14592](https://arxiv.org/abs/2606.14592)

    本文提出 Cluster LOCO，一种基于特征遮蔽与聚类可泛化性的模型无关特征重要性评分方法，用于解释聚类结果中哪些特征驱动了所发现的数据结构。

    

    聚类被广泛用于探索性分析和科学发现，从市场细分到生物数据分析都能带来洞察，但随着现代数据集变得日益庞大和复杂，其输出结果往往难以解释、审计和复现。要可靠地使用聚类，需要理解哪些特征驱动了所发现的结构，然而与监督学习领域相比，针对聚类的特征级解释方法仍然稀缺。此外，现有的聚类特征重要性评分通常与特定算法和数据假设紧密绑定。为应对这些挑战，我们提出了 Cluster LOCO（Leave-One-Covariate-Out，留一协变量法），这是一族与模型无关的聚类特征重要性评分。Cluster LOCO 建立在特征遮蔽和聚类可泛化性两个概念之上，其中聚类可泛化性定义为：在一个数据子集上学到的聚类标签能否在留出样本上被准确预测。对于……

    arXiv:2606.14592v2 Announce Type: replace-cross  Abstract: Clustering is widely used for exploratory analysis and scientific discovery, driving insights from market segmentation to biological data analysis, but its outputs can be difficult to interpret, audit, and reproduce as modern datasets become increasingly large and complex. Reliable use of clustering requires understanding which features drive the discovered structure, yet feature-level explanations for clustering remain scarce compared with methods in supervised learning. Furthermore, existing clustering feature importance scores are often tied to specific algorithms and data assumptions. To address these challenges, we propose Cluster LOCO (Leave-One-Covariate-Out), a family of model-agnostic feature importance scores for clustering. Cluster LOCO is built on feature occlusion and clustering generalizability, defined as whether cluster labels learned on one subset of the data can be accurately predicted on held-out samples. For
    
[^51]: Wasserstein无鞍牛顿法：改进二阶平稳性的传输复杂度

    Wasserstein Saddle-Free Newton: Improved Transport Complexity for Second-Order Stationarity

    [https://arxiv.org/abs/2605.17963](https://arxiv.org/abs/2605.17963)

    本文提出并分析了Wasserstein无鞍牛顿法（WSFN），通过核引导高斯扰动与曲率归一化鞍点逃逸，以 $\widetilde O(\delta^{-3})$ 的传输步复杂度高概率达到二阶临界点，改进了此前 $\widetilde O(\delta^{-4})$ 的依赖性。

    

    我们分析了用于Wasserstein空间上非凸优化的Wasserstein无鞍牛顿法（WSFN）。WSFN使用平方核Hessian的正则化逆平方根对梯度进行预处理。在核的耦合Lipschitz正则性以及缓冲次水平集上乘法Hessian的局部控制条件下，该算法以高概率在 $\widetilde O(1+\Delta_0(\varepsilon^{-3/2}+\delta^{-3}))$ 步传输内达到 $(\varepsilon,\delta)$-二阶临界点，其中 $\Delta_0$ 为初始目标间隙。该分析将能够认证小梯度或负曲率的中间梯度试探步，与核引导的高斯扰动及曲率归一化的鞍点逃逸相结合。对于平衡的容差 $\varepsilon=\widetilde\Theta(\delta^2)$ 以及固定的间隙和置信度，总复杂度为 $\widetilde O(\delta^{-3})$，改进了原先 $\widetilde O(\delta^{-4})$ 的 $\delta$ 依赖性。

    arXiv:2605.17963v3 Announce Type: replace-cross  Abstract: We analyze Wasserstein Saddle-Free Newton (WSFN) for nonconvex optimization on Wasserstein space. WSFN preconditions the gradient using a regularized inverse square root of the squared kernel Hessian. Under coupling Lipschitz regularity of the kernel and local control of the multiplication Hessian on a buffered sublevel, it reaches an $(\varepsilon,\delta)$-second-order critical point with high probability in $\widetilde O(1+\Delta_0(\varepsilon^{-3/2}+\delta^{-3}))$ transport steps, where $\Delta_0$ is the initial objective gap. The analysis combines intermediate gradient trial steps that certify a small gradient or negative curvature with kernel-guided Gaussian perturbations and curvature normalized saddle escape. For balanced tolerances $\varepsilon=\widetilde\Theta(\delta^2)$ and fixed gap and confidence, the total complexity is $\widetilde O(\delta^{-3})$, improving the $\delta$-dependence of the $\widetilde O(\delta^{-4})
    
[^52]: 极端多类别监督对比表征学习的精细化泛化分析

    A Refined Generalization Analysis for Extreme Multi-class Supervised Contrastive Representation Learning

    [https://arxiv.org/abs/2605.07596](https://arxiv.org/abs/2605.07596)

    本文对极端多类别监督对比表征学习提出了更精细的泛化分析，改进了以往因要求各类别风险均匀集中而导致的、依赖于最稀有类别概率的悲观超额风险界。

    

    对比表征学习在多个机器学习领域取得了显著的实证成功，但其理论样本复杂度仍缺乏充分的理解。现有分析通常假设输入元组是独立同分布的，然而在大多数实际场景中，对比元组是从有限的带标签数据池中构建的，这会在元组之间引入依赖关系，从而违反了这一假设。虽然最近有一项工作使用U-统计量来估计总体风险，对该学习设置进行了分析，但其中使用的技术要求每个类别的风险均匀集中，使得超额风险界以 $\rho_{\min}^{-{1}/{2}}$ 的量级缩放，其中 $\rho_{\min}$ 表示最稀有类别的概率。在存在众多对整体总体贡献极小的尾部类别的极端多类别设置中，这种依赖关系可能过于悲观。

    arXiv:2605.07596v4 Announce Type: replace-cross  Abstract: Contrastive Representation Learning (CRL) has achieved strong empirical success in multiple machine learning disciplines, yet its theoretical sample complexity remains poorly understood. Existing analyses usually assume that input tuples are identically and independently distributed, an assumption violated in most practical settings where contrastive tuples are constructed from a finite pool of labeled data, inducing dependencies among tuples. While one recent work analyzed this learning setting using U-Statistics to estimate the population risk, the techniques used therein require the risk of each class to concentrate uniformly, making excess risk bounds scale in the order of $\rho_{\min}^{-{1}/{2}}$ where $\rho_{\min}$ denotes the probability of the rarest class. Such a dependency can be overly pessimistic in the extreme multiclass settings where there are many tail classes which contribute minimally to the overall population
    
[^53]: 通过样本加权推断回归中的变点

    Inferring Change Points in Regression via Sample Weighting

    [https://arxiv.org/abs/2604.11746](https://arxiv.org/abs/2604.11746)

    该论文提出了一种通过样本权重编码变点先验的加权经验风险最小化方法（Weighted ERM），并在高维极限下给出了其性能的精确渐近刻画，可用于高效构建变点的后验分布。

    

    我们研究了在高维广义线性模型中识别变点的问题，并提出了一种基于样本加权经验风险最小化的方法。我们的方法——加权ERM（Weighted ERM），通过为每个样本分配权重来编码关于变点的先验信息，从而得到标准估计量（如M估计量和最大似然估计量）的加权版本。在对数据的温和假设下，我们在样本量与协变量维度成比例增长的高维极限情形下，针对一般的高斯设计，得到了该方法性能的精确渐近刻画。我们展示了如何利用这一刻画来高效地构建变点上的后验分布。在模拟数据和真实数据上的数值实验说明了加权ERM相较于现有方法的有效性，表明由弱信息性先验构建的样本权重……

    arXiv:2604.11746v2 Announce Type: replace-cross  Abstract: We study the problem of identifying change points in high-dimensional generalized linear models, and propose an approach based on sample-weighted empirical risk minimization. Our method, Weighted ERM, encodes priors on the change points via weights assigned to each sample, to obtain weighted versions of standard estimators such as M-estimators and maximum-likelihood estimators. Under mild assumptions on the data, we obtain a precise asymptotic characterization of the performance of our method for general Gaussian designs, in the high-dimensional limit where the number of samples and covariate dimension grow proportionally. We show how this characterization can be used to efficiently construct a posterior distribution over change points. Numerical experiments on both simulated and real data illustrate the efficacy of Weighted ERM compared to existing approaches, demonstrating that sample weights constructed with weakly informati
    
[^54]: 基于置信度的解码在随机排序下的扩散语言模型中被证明是高效的

    Confidence-Based Decoding is Provably Efficient for Diffusion Language Models under Random Ordering

    [https://arxiv.org/abs/2603.22248](https://arxiv.org/abs/2603.22248)

    本文首次建立了扩散语言模型中基于置信度解码策略的理论分析框架，证明了基于熵和的置信度解码方法在随机排序下是可证明高效的。

    

    扩散语言模型已成为自回归模型在语言建模中一种有前景的替代方案，它允许灵活的生成顺序以及多个token的并行生成。然而，这种灵活性带来了自回归模型中不存在的一个挑战：解码策略——即决定每次迭代中生成token的顺序和数量的机制——会显著影响采样效率。在实践探索的各种解码策略中，基于置信度的方法（即根据预测置信度自适应地选择要揭示哪些token以及揭示多少个）展现出了出色的经验性能。尽管取得了这样的成功，我们对基于置信度解码的理论理解仍然有限。在这项工作中，我们建立了首个针对扩散语言模型中基于置信度解码的理论分析框架。我们重点研究了一种基于熵和的策略，该策略在均匀随机排序下继续揭示token……

    arXiv:2603.22248v2 Announce Type: replace-cross  Abstract: Diffusion language models (DLMs) have emerged as a promising alternative to autoregressive (AR) models for language modeling, allowing flexible generation order and parallel generation of multiple tokens. However, this flexibility introduces a challenge absent in AR models: the \emph{decoding strategy}---which determines the order and number of tokens generated at each iteration---critically affects sampling efficiency. Among decoding strategies explored in practice, confidence-based methods, which adaptively select which and how many tokens to unmask based on prediction confidence, have shown strong empirical performance. Despite this success, our theoretical understanding of confidence-based decoding remains limited. In this work, we develop the first theoretical analysis framework for confidence-based decoding in DLMs. We focus on an entropy sum-based strategy that continues unmasking tokens in a uniformly random order withi
    
[^55]: 超越数据划分：基于差分隐私的全数据保形预测

    Beyond Data Splitting: Full-Data Conformal Prediction by Differential Privacy

    [https://arxiv.org/abs/2603.07522](https://arxiv.org/abs/2603.07522)

    该论文提出了一种无需数据划分的全数据隐私保护保形预测框架，利用差分隐私诱导的稳定性控制样本内外的保形分数差距，并通过精细的机制特异性稳定性分析实现了名义覆盖水平的渐近恢复，生成比传统数据划分方法更锐利的预测集。

    

    隐私保护与不确定性量化在数据驱动的决策中日益重要。保形预测能够提供有限样本下的边际覆盖率保证，但现有的隐私保护方法通常依赖数据划分，从而降低了有效样本量。我们提出了一种无需数据划分的全数据隐私保护保形预测框架。该框架利用差分隐私所诱导的稳定性来控制样本内与样本外保形分数之间的差距，并结合一种保守的私有分位数计算方法，以防止覆盖率不足。我们证明，一般的差分隐私保证能够给出一个普遍适用的覆盖率下界，但通常无法恢复名义的 $1-\alpha$ 覆盖水平。随后，我们提供了针对特定隐私机制的精细化稳定性分析，从而实现名义覆盖水平的渐近恢复。实验表明，与基于数据划分的隐私方法相比，我们的方法能够生成更锐利的预测集。

    arXiv:2603.07522v2 Announce Type: replace-cross  Abstract: Privacy protection and uncertainty quantification are increasingly important in data-driven decision making. Conformal prediction provides finite-sample marginal coverage, but existing private approaches often rely on data splitting, reducing the effective sample size. We propose a full-data privacy-preserving conformal prediction framework that avoids splitting. Our framework leverages stability induced by differential privacy to control the gap between in-sample and out-of-sample conformal scores, and pairs this with a conservative private quantile routine designed to prevent under-coverage. We show that a generic differential privacy guarantee yields a universal coverage floor, yet cannot generally recover the nominal $1-\alpha$ level. We then provide a refined, mechanism-specific stability analysis and yields asymptotic recovery of the nominal level. Experiments demonstrate sharper prediction sets than the split-based priva
    
[^56]: 面向有偏AI反馈对齐的统计框架

    A Statistical Framework for Alignment with Biased AI Feedback

    [https://arxiv.org/abs/2602.08259](https://arxiv.org/abs/2602.08259)

    本文提出了一个容纳异构数据分布的统计对齐框架，并在此框架下设计了两种去偏方法——通过残差校正与密度比重加权增强的DB-DPO，以及无需参数化奖励模型、直接估计人类偏好概率的DIPO——从而在利用有偏AI裁判反馈进行对齐时消除系统性偏差并提供理论保证。

    

    现代对齐流程正日益用大语言模型的评估（LLM-as-a-Judge，即“以大模型为裁判”）来取代昂贵的人类偏好标注。然而，与高质量的人类反馈数据集相比，AI标注可能存在系统性偏差。在本文中，我们在一个通用框架内开发了两种去偏对齐方法，该框架能够容纳异构的响应生成分布和外部人类反馈来源。去偏直接偏好优化（DB-DPO）在标准DPO的基础上增加了基于残差的校正和密度比重加权，以缓解系统性偏差，同时保留了DPO的计算效率。去偏身份偏好优化（DIPO）则直接估计人类偏好概率，而无需施加参数化奖励模型。我们为这两种方法提供了理论保证：DB-DPO为大规模对齐提供了一种实用且计算高效的解决方案。

    arXiv:2602.08259v2 Announce Type: replace-cross  Abstract: Modern alignment pipelines are increasingly replacing expensive human preference labels with evaluations from large language models (LLM-as-a-Judge). However, AI labels can be systematically biased compared to high-quality human feedback datasets. In this paper, we develop two debiased alignment methods within a general framework that accommodates heterogeneous response-generation distributions and external human-feedback sources. Debiased Direct Preference Optimization (DB-DPO) augments standard DPO with a residual-based correction and density-ratio reweighting to mitigate systematic bias, while retaining DPO's computational efficiency. Debiased Identity Preference Optimization (DIPO) directly estimates human preference probabilities without imposing a parametric reward model. We provide theoretical guarantees for both methods: DB-DPO offers a practical and computationally efficient solution for large-scale alignment, whereas 
    
[^57]: 通过后验校正实现高维回归的去偏推断

    Debiased Inference via Posterior Corrections for High-Dimensional Regression

    [https://arxiv.org/abs/2512.09257](https://arxiv.org/abs/2512.09257)

    该论文提出一种新颖的去偏方法，通过校正整个贝叶斯后验分布的偏差并建立新的Bernstein-von Mises定理，使高维回归中基于稀疏先验的后验分布具备频率学派有效性，其可信集可作为有效置信集。

    

    基于稀疏性诱导先验（如spike-and-slab先验和马蹄先验）的高维回归贝叶斯推断已取得显著进展。然而，由此产生的后验分布通常不具备理想的频率学派性质，因此其可信集即使在渐近意义下也无法作为有效的置信集。我们提出了一种新颖的去偏方法，对整个（可能是近似的）贝叶斯后验分布进行偏差校正。我们建立了新的Bernstein-von Mises定理，以保证去偏后分布的频率学派有效性。我们通过蒙特卡洛模拟和经济学中的两个实证应用展示了该方法在实际中的表现。

    arXiv:2512.09257v2 Announce Type: replace  Abstract: There has been significant progress in Bayesian inference based on sparsity-inducing priors, such as spike-and-slab and horseshoe priors, for high-dimensional regression. The resulting posteriors, however, in general do not possess desirable frequentist properties, and the credible sets thus cannot serve as valid confidence sets even asymptotically. We introduce a novel debiasing approach that corrects the bias for the entire (possibly approximate) Bayesian posterior distribution. We establish new Bernstein-von Mises theorems that guarantee the frequentist validity of the debiased law. We demonstrate the practical performance of our proposal through Monte Carlo simulations and two empirical applications in economics.
    
[^58]: 交叉验证因果推断：一种结合实验数据与观察数据的现代方法

    Cross-Validated Causal Inference: a Modern Method to Combine Experimental and Observational Data

    [https://arxiv.org/abs/2511.00727](https://arxiv.org/abs/2511.00727)

    本文提出了一种将因果估计转化为经验风险最小化问题的系统性框架，通过交叉验证选择权重来加权组合实验数据与观察数据的损失函数，从而结合两者的互补优势，实现更可靠的因果推断。

    

    我们开发了将实验数据与观察数据整合到因果推断中的新方法。虽然随机对照试验具有很强的内部有效性，但通常成本高昂，因此样本量有限。观察数据虽然成本较低且样本量通常更大，但由于未测量的混杂因素而容易产生偏差。为了利用二者互补的优势，我们提出了一个系统性框架，将因果估计表述为经验风险最小化（ERM）问题。通过最小化实验损失与观察损失的加权组合，得到包含因果参数的完整模型——前者捕捉因果参数的有效性，后者体现完整模型的预测拟合度。该权重通过对实验数据各折上的因果参数进行交叉验证来选择。我们在真实数据与合成数据上的实验表明了该方法的有效性与可靠性。我们还提供了理论（分析）。

    arXiv:2511.00727v2 Announce Type: replace  Abstract: We develop new methods to integrate experimental and observational data in causal inference. While randomized controlled trials offer strong internal validity, they are often costly and therefore limited in sample size. Observational data, though cheaper and often with larger sample sizes, are prone to biases due to unmeasured confounders. To harness their complementary strengths, we propose a systematic framework that formulates causal estimation as an empirical risk minimization (ERM) problem. A full model containing the causal parameter is obtained by minimizing a weighted combination of experimental and observational losses---capturing the causal parameter's validity and the full model's predictive fit, respectively. The weight is chosen through cross-validation on the causal parameter across experimental folds. Our experiments on real and synthetic data show the efficacy and reliability of our method. We also provide theoretical
    
[^59]: 深度集成用于认知不确定性：频率学派视角

    Deep Ensembles for Epistemic Uncertainty: A Frequentist Perspective

    [https://arxiv.org/abs/2510.22063](https://arxiv.org/abs/2510.22063)

    本文从频率学派视角为深度集成方法建立了理论基础，证明了一种基于自助法的认知不确定性估计器的渐近正确性，并将深度集成的成功与该估计器联系起来。

    

    将预测不确定性分解为偶然不确定性（不可约）和认知不确定性（可约）两部分，对于机器学习系统的可靠部署至关重要。虽然响应变量与模型参数之间的互信息是衡量认知不确定性的一种有原则的度量方法，但它需要访问参数后验分布，而这在计算上难以近似。因此，实践者通常依赖深度集成给出的概率预测来量化不确定性，这种方法已展现出强大的实证性能。然而，从频率学派的角度对其成功进行理论理解仍然有限。我们通过首先考虑一种基于自助法的认知不确定性估计器来填补这一空白，并证明了该估计器是渐近正确的。接下来，我们将深度集成与该自助法估计器联系起来，将其分解为数据变异性和训练随机性……

    arXiv:2510.22063v4 Announce Type: replace-cross  Abstract: Decomposing prediction uncertainty into aleatoric (irreducible) and epistemic (reducible) components is critical for the reliable deployment of machine learning systems. While the mutual information between the response variable and model parameters is a principled measure for epistemic uncertainty, it requires access to the parameter posterior, which is computationally challenging to approximate. Consequently, practitioners often rely on probabilistic predictions from deep ensembles to quantify uncertainty, which have demonstrated strong empirical performance. However, a theoretical understanding of their success from a frequentist perspective remains limited. We address this gap by first considering a bootstrap-based estimator for epistemic uncertainty, which we prove is asymptotically correct. Next, we connect deep ensembles to the bootstrap estimator by decomposing it into data variability and training stochasticity; specif
    
[^60]: 基于消息传递的分布式保形预测

    Distributed Conformal Prediction via Message Passing

    [https://arxiv.org/abs/2501.14544](https://arxiv.org/abs/2501.14544)

    该论文提出了两种基于消息传递的分布式保形预测方法（Q-DCP 和 H-DCP），使得在任意图拓扑上仅拥有少量校准数据且只能与邻居通信的设备也能实现具有统计覆盖保证的可靠推理。

    

    对预训练模型进行事后校准对于确保可靠的推理至关重要，尤其是在医疗保健等安全关键领域。保形预测（CP）提供了一种稳健的事后校准框架，通过利用留出数据集为预测集提供无分布假设的统计覆盖保证。在本研究中，我们解决了一个去中心化场景，其中每个设备拥有的校准数据有限，且只能在任意图拓扑结构上与邻居节点进行通信。我们提出了两种基于消息传递的方法，通过保形预测实现可靠推理：基于分位数的分布式保形预测（Q-DCP）和基于直方图的分布式保形预测（H-DCP）。Q-DCP 采用分布式分位数回归，并辅以定制的平滑和正则化项来加速收敛，而 H-DCP 则使用基于共识的直方图估计方法。通过大量实验证明，……

    arXiv:2501.14544v3 Announce Type: replace-cross  Abstract: Post-hoc calibration of pre-trained models is critical for ensuring reliable inference, especially in safety-critical domains such as healthcare. Conformal Prediction (CP) offers a robust post-hoc calibration framework, providing distribution-free statistical coverage guarantees for prediction sets by leveraging held-out datasets. In this work, we address a decentralized setting where each device has limited calibration data and can communicate only with its neighbors over an arbitrary graph topology. We propose two message-passing-based approaches for achieving reliable inference via CP: quantile-based distributed conformal prediction (Q-DCP) and histogram-based distributed conformal prediction (H-DCP). Q-DCP employs distributed quantile regression enhanced with tailored smoothing and regularization terms to accelerate convergence, while H-DCP uses a consensus-based histogram estimation approach. Through extensive experiments,
    
[^61]: 国际金融溢出效应的非对称性

    Asymmetries in International Financial Spillovers

    [https://arxiv.org/abs/2410.16214](https://arxiv.org/abs/2410.16214)

    该研究创新性地构建了基于单调贝叶斯加性回归树传导函数的非线性因子VAR模型，发现美国不利金融冲击的国际溢出效应显著大于同等规模的有利冲击，且这种非对称性随冲击规模增大而扩大，而线性模型会系统性低估不利冲击的影响。

    

    我们研究了美国金融冲击国际传导中的非对称性。我们开发了一个非线性因子VAR模型，其中结构冲击通过单调贝叶斯加性回归树传导函数进入模型。通过符号约束、零约束和锚定约束识别出五种冲击；凸性约束限制了金融冲击的影响函数。利用美国、欧元区、英国、日本和加拿大的数据，我们发现不利金融冲击的影响大于同等规模的有利冲击，且随着冲击规模的增大，两者之间的差距不断扩大。这种非对称性体现在产出、价格、利率和股票价格等方面。线性基准模型会低估不利冲击的国外影响，并高估有利冲击的国外效果。

    arXiv:2410.16214v2 Announce Type: replace  Abstract: We examine asymmetries in the international transmission of US financial shocks. We develop a nonlinear factor VAR in which structural shocks enter through monotone Bayesian additive regression tree transmission functions. Sign, zero, and anchor restrictions identify five shocks; convexity constrains the financial shock's impact function. Using data for the United States, euro area, United Kingdom, Japan, and Canada, we find that adverse financial shocks have larger effects than equally sized benign shocks, with the gap widening as shock size increases. Asymmetry spans output, prices, interest rates, and equity prices. A linear benchmark understates adverse effects and overstates benign effects abroad.
    
[^62]: 基于Wasserstein空间最近邻的分布矩阵补全

    Distributional Matrix Completion via Nearest Neighbors in the Wasserstein Space

    [https://arxiv.org/abs/2410.13112](https://arxiv.org/abs/2410.13112)

    提出了Dist-NN方法，将矩阵补全从标量条目扩展到概率分布条目，利用Wasserstein空间中的最近邻与最优传输工具对邻近分布取平均来补全完整分布，使单次补全即可提供决策所需的任意分布摘要（如分位数、尾部概率等）。

    

    摘要：运营决策往往依赖于一个不确定量的完整分布，其中波动性和尾部特征常常具有决定性作用。例如在重症监护监测中，患者血压低于安全阈值的持续时间可能比其平均值更为重要。矩阵补全是填补缺失数据的标准工具，既用于预测未观测值，也用于重建部分观测记录。然而，现有方法只能处理标量条目，因此丢弃了决策所需的波动性和尾部信息。我们研究分布矩阵补全问题，其中每个条目是通过小样本观测得到的概率分布，并提出了Dist-NN方法，该方法借助最优传输工具，通过对邻近分布取平均来补全整个分布。由于Dist-NN返回的是完整分布，单次补全即可产生决策所需的任何摘要统计量，从分位数到频率等。

    arXiv:2410.13112v3 Announce Type: replace-cross  Abstract: Operational decisions often depend on the entire distribution of an uncertain quantity with variability and tails being frequently decisive. In intensive-care monitoring, for example, how long a patient's blood pressure stays below a safe threshold can matter more than its average. Matrix completion is a standard tool for filling in missing data, used both to predict unobserved values and to reconstruct partially observed records. Existing methods, however, handle only scalar entries, and so discard the variability and tails a decision needs. We study distributional matrix completion, in which each entry is a probability distribution observed through a small sample, and introduce Dist-NN, which imputes an entire distribution by averaging nearby distributions through tools from optimal transport. Because Dist-NN returns a full distribution, a single imputation yields any summary a decision requires, from a quantile to the freque
    
[^63]: 一个用于评估合成数据效用性的密度比框架

    A density ratio framework for evaluating the utility of synthetic data

    [https://arxiv.org/abs/2408.13167](https://arxiv.org/abs/2408.13167)

    本文提出基于密度比估计框架来评估合成数据效用，该框架提供信息丰富且易于解释的全局与局部效用度量，采用自动非参数模型选择，在多元模拟中表现优于经典效用度量方法。

    

    合成数据生成是一种有前景的技术，可以在促进敏感数据使用的同时降低隐私泄露的风险。要让合成数据在下游任务中发挥作用，它需要具备足够的质量。目前已提出了多种衡量合成数据效用的方法，但其结果往往不完整甚至具有误导性。我们提出使用密度比估计框架来改进合成数据的评估，进而提升合成数据的质量。我们展示了该框架与现有度量方法的关系及其在其基础上的拓展，由此产生的全局和局部效用度量既信息丰富又易于解释。该方法对密度比采用自动的、非参数化的模型选择，因此几乎无需手动指定模型。在多元模拟实验中，基于密度比的方法与倾向得分均方误差等经典效用度量相比表现更为出色。

    arXiv:2408.13167v2 Announce Type: replace-cross  Abstract: Synthetic data generation is a promising technique to facilitate the use of sensitive data while mitigating the risk of privacy breaches. For synthetic data to be useful in downstream tasks, it needs to be of sufficient quality. Various methods have been proposed to measure the utility of synthetic data, but their results are often incomplete or even misleading. We propose to use the density ratio estimation framework to improve the evaluation, and thereby the quality, of synthetic data. We show how this framework relates to and builds on existing measures, yielding global and local utility measures that are informative and easy to interpret. The methodology employs automatic, non-parametric model selection for the density ratio, and thus requires little to no manual model specification. In multivariate simulations, density ratio-based methods compare favorably to classical utility measures, such as the propensity mean squared 
    
[^64]: Wasserstein度量空间中的典型变量

    Canonical Variates in Wasserstein Metric Space

    [https://arxiv.org/abs/2405.15768](https://arxiv.org/abs/2405.15768)

    本文提出了一种面向分布值观测数据的监督典型变量分析方法，通过基于Wasserstein距离最大化Fisher比值学习低维投影，并给出了具有一阶收敛保证的梯度上升算法及谱方法初始点构造。

    

    我们为分布值观测数据引入了监督型典型变量分析，其中每个研究对象由一个概率分布表示，而非单一的特征向量。我们提出了最优传输与Fisher比（OTAF）目标函数，通过最大化基于Wasserstein距离的类间变异与类内变异之比的Fisher比值，来学习环境特征空间的低维投影。我们同时考虑了采用2-Wasserstein距离的经验测度，以及采用最小化聚合Wasserstein（MAW）距离的拟合高斯混合模型（GMM）。利用包络定理，我们推导了该目标函数的梯度，并开发了一种具有条件一阶收敛保证的保障梯度上升方法。我们还研究了谱方法，通过构造在投影意义上为二次型的平方高斯Wasserstein距离上界，来寻找有前景的初始点。

    arXiv:2405.15768v3 Announce Type: replace-cross  Abstract: We introduce supervised canonical-variate analysis for distribution-valued observations, where each subject is represented by a probability distribution rather than a single feature vector. We propose the Optimal Transport And Fisher-ratio (OTAF) objective to learn a low-dimensional projection of the ambient feature space by maximizing a Fisher ratio of between-class to within-class variation based on Wasserstein distances. We consider both empirical measures with the 2-Wasserstein distance and fitted Gaussian mixture models (GMMs) with the Minimized Aggregated Wasserstein (MAW) distance. Using the envelope theorem, we derive the objective's gradient and develop a safeguarded gradient-ascent method with a conditional first-order convergence guarantee. We also investigate spectral methods for finding promising starting points by constructing upper bounds on squared Gaussian Wasserstein distances that are quadratic in the project
    

