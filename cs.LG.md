# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [EigenMark : Robust and Undetectable Image Watermarking](https://arxiv.org/abs/2612.19030) | 该论文提出EigenMark水印方案，通过识别在编辑和扩散反演后恢复误差较小的稳定潜变量子空间，实现了面向扩散模型的鲁棒且计算上不可检测的图像水印。 |
| [^2] | [Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs](https://arxiv.org/abs/2612.19029) | ParaNO是一种基于仿微分演算与Bony分解的傅里叶神经算子，能够高效学习非线性PDE中的跨尺度频率相互作用，并配合新提出的NL6基准，在Navier-Stokes、The Well等任务上显著超越现有最先进方法。 |
| [^3] | [HarnessKG: Evolving Hypergraph Memory for LLM Context Engineering](https://arxiv.org/abs/2612.19018) | 提出HarnessKG方法，将大语言模型的外部记忆结构化为知识超图，并通过“修改—模型自评估—基于实证证据选择”的进化循环自动演化记忆，从而提升LLM性能并实现上下文工程的自动化。 |
| [^4] | [SSTC: Towards a Fundamental Understanding of Sample-Specific and Sample-Agnostic Triggers in Backdoor Attacks](https://arxiv.org/abs/2612.19015) | 本文从理论上证明后门攻击的样本特异性仅源于投毒样本生成过程的非线性成分，并提出双模型评估框架SSTC来量化样本特异性，从而实现后门攻击更公平、更全面的评估。 |
| [^5] | [L2Ofor2SP: Learning-to-Optimize for Two-stage Stochastic Programs with Continuous Recourse](https://arxiv.org/abs/2612.18998) | 提出了一种图神经网络学习框架，通过预测得分或解来高效求解具有二元第一阶段决策和连续追索的两阶段随机规划，无需拟合追索价值，且图表示规模与场景数量无关。 |
| [^6] | [Topology Governs Steerability: Geometry and Causal Control of Physical Variables in V-JEPA 2](https://arxiv.org/abs/2612.18975) | 该研究发现 V-JEPA 2 视频表征中物理变量的因果可控性并非由线性可解码性或冗余度决定，而是由表征拓扑结构决定——方向变量形成闭合环状结构，导致直线式线性操控切穿环的空心中心而失效。 |
| [^7] | [TAME: Training-Free Approximate Multiplier Error Compensation for Transformer Accelerators](https://arxiv.org/abs/2612.18973) | 提出TAME，一种免训练的近似乘法器误差补偿技术，通过小型校准集上的正则化闭式回归为每个近似GEMM拟合尺度和偏置参数，首次实现Transformer中整数近似乘法器的免训练误差补偿，并使整数近似乘法器得以应用于十亿参数级大语言模型。 |
| [^8] | [Stochastic Subspace Descent Algorithms for Non-Convex Black-Box Optimization](https://arxiv.org/abs/2612.18971) | 提出了SSD-STORM和SSD-AdaSTORM两种随机子空间下降算法，通过在随机子空间中局部学习代理模型并结合递归方差缩减与动量更新，显著降低评估次数，高效求解梯度不可得且评估昂贵的非凸黑箱优化问题。 |
| [^9] | [Forgetting in Continual Kernel Ridge Regression with a Fixed Coreset](https://arxiv.org/abs/2612.18964) | 该论文将正交投影分析框架从过参数化线性回归扩展到核岭回归，证明朴素的持续学习者会几何收敛到所有数据的最小范数插值解从而使遗忘消失，并进一步研究了仅用m个数据点（固定核心集）表示函数的核心集学习者的遗忘行为。 |
| [^10] | [Stein-Bregman Transport: A Unified Theory of Diffusion, Inductive Moment Matching and Drifting](https://arxiv.org/abs/2612.18959) | 该论文提出了斯坦因-布雷格曼传输统一框架，通过归纳视界、密度幂指数和场评估定律三个坐标将扩散模型、归纳矩匹配与漂移模型统一起来，并证明噪声注入可得到精确的 Wasserstein 梯度流，而权重坍缩定律则揭示了跨越不同设置的一致局部信噪比障碍。 |
| [^11] | [The Scar of RL: Membership Inference Attack for Reasoning Models](https://arxiv.org/abs/2612.18954) | 该论文提出了首个针对强化学习训练推理模型的成员推断攻击方法，通过检测RL训练在模型生成输出中留下的痕迹（而非传统损失值）来判断评估基准问题是否被用于RL训练，从而识别评估数据的污染问题。 |
| [^12] | [PINE: Learning Humanoid State Estimation from Collocation Points under Physical Constraints](https://arxiv.org/abs/2612.18951) | PINE提出了一种无需运动轨迹数据、仅通过物理约束（IMU运动学一致性、接触约束、基于配点）训练的人形机器人状态估计框架，仅用IMU和关节传感器即可递归估计姿态、速度和位置。 |
| [^13] | [Best Arm Identification with Biased Contexts](https://arxiv.org/abs/2612.18944) | 该论文研究在奖励观测因源分布与目标分布不匹配而产生选择偏差时，如何利用目标分布的已知矩信息进行主动去偏，从而实现序贯的最优臂识别。 |
| [^14] | [Traveling Light: A Bayesian Optimization Layer for Parallel Experimental Design](https://arxiv.org/abs/2612.18909) | 提出贝叶斯优化层（BOL），一种面向并行实验设计的轻量级权重空间决策层，通过解析刻画延迟反馈偏差并利用协方差膨胀构建感知批量深度的决策分布，从而实现可扩展的批量贝叶斯优化。 |
| [^15] | [cNODE: A Continuous-Time Neural ODE Transformer for Early Sepsis Prediction](https://arxiv.org/abs/2612.18908) | 该论文提出cNODE，一种将缺失感知token表示与神经ODE连续时间潜在动态相融合的Transformer框架，用于建模稀疏不规则的临床时间序列，在MIMIC-IV脓毒症早期预测任务的24小时预测窗口上取得AUROC 0.753、AUPRC 0.782，优于基线方法。 |
| [^16] | [Multi-Stream Residuals Carry Their Own Bias](https://arxiv.org/abs/2612.18878) | 研究发现在多流残差模型中，读取门控值最小的流其实通过其“流常数”（token 均值）承担着关键的偏置功能，多个公开模型和生产模型均依赖这种流常数，因此小门控并不代表该流可以被丢弃。 |
| [^17] | [FHT: Federated Hoeffding Trees for Distributed Stream Mining](https://arxiv.org/abs/2612.18877) | 本文提出联邦Hoeffding树（FHT）框架，通过聚合本地树的叶子统计信息，在分布式流数据挖掘中有效应对隐私限制与数据碎片化问题，性能接近集中式上限，并能稳健处理标签偏斜的非独立同分布数据。 |
| [^18] | [Region-Graph Optimal Transport Routing for Mixture-of-Experts Whole-Slide Image Classification](https://arxiv.org/abs/2612.18876) | 提出ROAM，一种空间感知的混合专家MIL聚合器，通过容量受限的Sinkhorn最优传输将区域标记路由到注意力池化专家，解决了传统softmax路由中专家使用不均衡和空间碎片化分配的问题。 |
| [^19] | [Toward Distributionally Robust Decision-Focused Learning](https://arxiv.org/abs/2612.18873) | 该论文提出了一种分布鲁棒的决策导向学习框架，利用经验Sinkhorn散度作为非一致性分数对学习到的条件分布进行共形校准以构造Wasserstein模糊集，在有限样本下提供边际覆盖率保证并实现端到端任务感知训练，从而增强下游决策对模型误差的鲁棒性。 |
| [^20] | [Balancing Stability and Expressivity in Reservoir Computing](https://arxiv.org/abs/2612.18872) | 该论文引入四种储层表达性度量指标（空间、速率、频谱和秩多样性），并建立收缩条件与多样性崩塌准则两个理论保证，从表达性角度补充了仅基于稳定性的预测性能分析。 |
| [^21] | [CyPRESS: Efficient and Robust Anomaly Detection for Industrial Control Systems with Structurally Sparse Representations](https://arxiv.org/abs/2612.18867) | 提出CyPRESS方法，通过训练工业控制系统过程的结构化稀疏表示，在模型规模比全连接神经网络小1000倍的情况下实现相似的异常检测性能，同时提升了效率、可解释性和抗规避攻击的鲁棒性。 |
| [^22] | [Fully Physics-Informed Neural Operator Learning for Inverse Helmholtz Scattering with Geometry Encoding](https://arxiv.org/abs/2612.18853) | 该工作提出一种完全基于物理信息的神经算子学习方法，通过几何编码与Neumann边界条件施加来学习散射波场映射，并利用模型的可微性以梯度下降优化几何编码，从而求解逆Helmholtz散射问题。 |
| [^23] | [GReDI: Relational Database Imputation via Conditional Heterogeneous Graph Diffusion](https://arxiv.org/abs/2612.18850) | 本文提出了首个基于条件异构图扩散的生成式框架 GReDI，用于关系数据库的缺失值插补，通过动态观测感知扩散、表内属性依赖建模与分布对齐等核心模块，有效解决了跨表依赖捕捉、复杂关系拓扑学习以及分布对齐与插补质量权衡等关键挑战。 |
| [^24] | [ImIBR: Inter-modal Information Bottleneck Reconstruction Framework for Robust Multimodal Learning with Incomplete Modalities](https://arxiv.org/abs/2612.18843) | 该论文提出了一种创新的模态间信息瓶颈重建框架ImIBR，将每个缺失模态与每个完整模态配对成组并生成信息向量，以模态间信息瓶颈为原则性目标指导模态缺失场景下的鲁棒多模态学习。 |
| [^25] | [Learning Inference Clocks for Finite-Step Generative ODEs](https://arxiv.org/abs/2612.18839) | 提出GICO离线方法，通过学习归一化流时间密度形式的推理时钟来优化固定生成器和求解器下生成式ODE有限步采样的评估点分配，无需额外生成器评估即可将时间误差最多降低10.0%、Kabsch RMSD降低5.4-7.9%。 |
| [^26] | [Causal Fairness under Distribution Shifts: Invariance Classes](https://arxiv.org/abs/2612.18836) | 该论文提出因果不变类框架，刻画了在分布偏移下因果公平的线性预测器何时仍保持公平：当敏感属性对中介变量的平均效应被保持时可采纳性得以维持，否则以线性方式失效。 |
| [^27] | [Sharp Nucleus Probability Bounds: Algorithms, Hardness, and Certified LLM Sampling](https://arxiv.org/abs/2612.18824) | 该论文在输出权重不确定的前提下为核采样建立了可认证的紧致概率界：独立有理区间情形可在 $O(n\log(n+1))$ 时间内联合计算所有词元的紧致下界概率，并证明了相关阈值问题是 NP 完全的，同时在仿射质量情形给出多项式时间的精确上下概率与可认证的 LLM 采样规则。 |
| [^28] | [When Do Unlabeled States Improve Markov Prediction?](https://arxiv.org/abs/2612.18822) | 该论文精确刻画了未标记独立状态对马尔可夫预测的作用：只有当未标记状态数量达到转移数量的线性量级（U=Ω(T)）时极小化极大风险才能降至1/T量级，且在二元模型中，对所有链最优的预测器在iid源上需付出对数级惩罚。 |
| [^29] | [To Schedule or Not to Schedule: A Simple Learning-Augmented Algorithm for Online Scheduling with Rejections](https://arxiv.org/abs/2612.18804) | 本文提出一种带拒绝的在线调度学习增强算法，利用连续信任参数根据不可靠的接受/拒绝预测调整拒绝阈值，当预测准确时竞争比接近 2 - 1/m，突破了经典算法的 1+φ 界限。 |
| [^30] | [What Can Machine Learning Learn About Bitcoin's Next-Day Direction?](https://arxiv.org/abs/2612.18797) | 该研究使用币安现货数据的25个因果特征，在严格的滚动前推协议下系统比较20种机器学习模型预测比特币次日涨跌方向，发现方向预测能力微小且脆弱，样本外AUC仅约0.5，复杂模型表现并不优于随机猜测。 |
| [^31] | [KCert: A Verified Optimizing Compiler for GPU Kernels](https://arxiv.org/abs/2612.18795) | KCert 是一个经形式化验证的 MLIR-to-MLIR GPU 内核优化编译器，它让不可信的 AI 智能体通过组合在 Rocq 中被证明的编译遍来安全地搜索高性能内核，并保证每个被接受的内核内存安全、无数据竞争，且对契约允许的所有输入与参考实现逐位一致或在已证明的误差界内一致。 |
| [^32] | [Machine-learned molecular dynamics on a photonic processor](https://arxiv.org/abs/2612.18783) | 该研究首次在商用光子处理器上运行机器学习分子动力学模拟，证明从基础模型蒸馏而来的神经网络势能以统计噪声级别的精度复现CPU结果，为快速、低能耗的分子模拟开辟了新途径。 |
| [^33] | [Causal Effect Identifiability in Linear Structural Causal Models with Cycles](https://arxiv.org/abs/2612.18781) | 本文系统研究了含定向环的线性结构因果模型中直接因果效应的可识别性，给出了完全观测非高斯噪声模型的全局可识别性充分必要图条件与含潜变量模型的一般可识别性充分条件，并证明高斯模型中单个环路即会导致不可识别。 |
| [^34] | [Resolvent-Preconditioned Conformal Prediction for DeepONet Surrogates of Stochastic Partial Differential Equations under Distribution Shift](https://arxiv.org/abs/2612.18771) | 该论文提出一种利用泊松预解式对物理方程残差进行预条件处理的保形预测框架，使DeepONet代理模型在分布偏移下无需分布外标签和集成模型即可获得具有覆盖率保证、并能分离偶然与认知不确定性的不确定性量化。 |
| [^35] | [Failure of Correlation Filters in Selecting Contributing Features](https://arxiv.org/abs/2612.18768) | 本文揭示了基于相关性阈值筛选特征的缺陷——合并数据的相关性可能与每个分区的相关性符号相反，从而误删真正有效的特征，并推导出该现象发生的理论条件，在17个真实数据集上得到验证。 |
| [^36] | [A diffusion model based on quantum-channel corruption: Application to oral cancer images](https://arxiv.org/abs/2612.18757) | 该论文提出一种以单量子比特退极化信道作为前向退化过程的量子启发扩散模型，并结合冷扩散框架的恢复算法应用于口腔癌图像合成，以解决医学影像数据稀缺问题。 |
| [^37] | [Corrector-Based Diffusion Posterior Sampling](https://arxiv.org/abs/2612.18747) | 提出了一种无需粒子系统的基于校正器的扩散后验采样框架，通过端点一致的退火路径和参数化不变的朗之万能量几何，克服了传统DPS方法在多峰逆问题上出现的分支平均、死区和脱离流形跳变等失效模式。 |
| [^38] | [Beyond Multiple Proxies: Bivariate Latent Causal Discovery from Mixed Data](https://arxiv.org/abs/2612.18746) | 该论文提出二元因果潜在混合模型CALM，证明非单射因果机制的方向不对称性可在混合数据中留下可识别痕迹，从而在无需多重代理变量的情况下实现潜在变量因果方向的非参数识别。 |
| [^39] | [Discovering Hidden Dynamics and Reconstructing Continuous-time Evolution of Black-box Systems from Endpoint-only Observations](https://arxiv.org/abs/2612.18727) | 提出一种连续时间代理建模方法，仅利用黑箱系统的初始-终端状态对，通过稀疏回归识别稀疏常微分方程并联合估计方程系数与代理参数，从而重构系统未被观测的隐藏连续时间动力学。 |
| [^40] | [Bayesian Learning of Graph-Based Interaction Potentials with Applications to Studying Animal Behavior](https://arxiv.org/abs/2612.18719) | 该论文将相互作用智能体系统的动力学辨识问题转化为贝叶斯逆问题，联合推断图结构与消息函数形式，提出了基于图信号处理（GSP）的新视角，并将其应用于动物行为研究。 |
| [^41] | [Learning Nonlinear Dynamics with Unknown Spatially Heterogeneous Parameters from Sparse Trajectories](https://arxiv.org/abs/2612.18711) | 该论文提出一种物理信息方法，通过联合估计观测间的连续状态路径和由独立神经子网络表示的共享参数场，从稀疏且不均匀分布的轨迹数据中重构非线性动力系统中随状态变化的未知空间非均匀系数。 |
| [^42] | [OpenAssembler: Customized Machine Learning Compilation and Whole-Model Execution](https://arxiv.org/abs/2612.18701) | OpenAssembler是一个开源的原生GPU编译器与运行时系统，通过黑盒逆向恢复SM80指令集，摆脱了对NVIDIA闭源ptxas汇编器及Triton、TorchInductor、cuBLAS的依赖，直接生成SASS机器码，相比Triton和Inductor实现至少20%的加速。 |
| [^43] | [Efficient Online Decision Trees with Rademacher Bounds](https://arxiv.org/abs/2612.18695) | 提出在线 Rademacher 树（ORT）算法，将决策树 Rademacher 复杂度的数据相关估计融入分裂决策过程，仅在分裂能降低泛化误差上界时才生长树，从而比基于 Hoeffding 不等式的传统流式方法产生更浅、更高效且保持准确率的决策树。 |
| [^44] | [Benchmarking Language Models on Registered Clinical Trial Analyses](https://arxiv.org/abs/2612.18692) | 该论文提出了一个利用 ClinicalTrials.gov 已发布的 p 值和置信区间对单个注册统计分析进行自动标注的更细粒度临床试验结局预测基准，发现 25 个前沿大语言模型中仅有 3 个能超越 TF-IDF 传统基线。 |
| [^45] | [Refusal Beyond Training Depth: Representation-Behavior Dissociation in Looped Language Models](https://arxiv.org/abs/2612.18672) | 循环语言模型在深度外推时出现拒答表征与行为的解离——拒答信息仍可线性解码但行为已失效，且仅恢复线性可分性远不足以恢复拒答行为。 |
| [^46] | [Heterodyne Is All You Need: Optimal and Robust Single-Copy Non-Adaptive Gaussian State Learning](https://arxiv.org/abs/2612.18669) | 该论文证明对于两个及以上模式的高斯系统，外差探测在纯态层析、混合态层析及最近纯态学习三类任务中达到所有单拷贝非自适应高斯测量的最优样本复杂度，并揭示了混合态学习的最优拷贝数从单模的 Θ̃(E/ε²) 到多模的 Θ(n³E²/ε²) 的转变。 |
| [^47] | [Multiscale Graph-Spectral Kernel Learning for Small-Sample Multimodal Alzheimer's Disease Classification](https://arxiv.org/abs/2612.18662) | 提出AG-SMKL框架，通过在共享图谱上进行多尺度热扩散谱分解并构建尺度匹配的跨模态核，结合高斯过程证据进行核相关性学习，有效融合GM与FA MRI信息，在小样本阿尔茨海默病分类任务上达到82.4%准确率和0.891 AUC的最优性能。 |
| [^48] | [From Diffusion to Real Time: A Character-Agnostic Recipe for Distilling Audio-Driven Talking-Head Video into Small Autoregressive Avatars](https://arxiv.org/abs/2612.18661) | 该论文提出一种与角色无关的蒸馏配方，将音频驱动的扩散模型教师渲染结果压缩为仅 6.6M 参数的自回归模型，可仅凭语音实时生成 416x720 的说话人头像视频，达到约 13 倍实时速度，且无需关键点、3D 模型或逐角色调优。 |
| [^49] | [Towards reliable label-free performance estimation under distribution shift](https://arxiv.org/abs/2612.18660) | 该论文提出了一个在分布偏移下无需标签即可估计临床相关性能指标（如精确率和召回率）的框架，通过将基于置信度的估计器扩展到多类混淆矩阵并引入专用的后处理校准方法，克服了以往方法只能估计准确率、仅限二分类以及依赖置信度-正确性关系的三大局限。 |
| [^50] | [Entropy-Regularized Static-Dynamic Routing of Multi-Atlas Riemannian Connectomes for Multisite RS-FMRI Classification](https://arxiv.org/abs/2612.18648) | 提出RESDAR框架，通过熵正则化路由机制在多图谱黎曼连接组的静态与动态功能连接表示之间进行受试者和图谱特定的自适应选择与融合，从而提升多站点静息态fMRI分类性能。 |
| [^51] | [TREK: Benchmarking Reaction-Level Transition-State Ensemble Recovery](https://arxiv.org/abs/2612.18647) | TREK是一个以反应为单位、以集合为输出的过渡态集合恢复基准测试，基于Transition1x数据构建，通过两项受控任务区分了已知配对的单次生成与更具挑战性的反应级多过渡态恢复能力。 |
| [^52] | [Can We Linearize Transformers without Training? An Analysis of Random Feature Approximation for Attention Maps](https://arxiv.org/abs/2612.18631) | 本文从理论上证明，即使在实际输入配置下，基于无偏随机特征的注意力线性化也不可避免地存在呈指数增长的核近似误差，从而解释了为何现有方法在无需额外训练时难以保持预训练模型的性能。 |
| [^53] | [musicspace: Interactive Visualization of Music Recommendation Embedding Spaces](https://arxiv.org/abs/2612.18630) | 本文提出musicspace工具，通过可导航的音乐嵌入空间地图让用户直接交互式地探索推荐算法的黑箱，以透明的方式重建用户对流媒体推荐系统的信任。 |
| [^54] | [Sparse Mixture of Experts for Accelerating Machine-Learned Interatomic Potentials](https://arxiv.org/abs/2612.18623) | 该论文提出将稠密机器学习原子间势模型的前馈层转化为稀疏混合专家结构（支持按元素固定路由或可学习路由），在不明显增加推理成本的情况下大幅提升模型容量，其元素路由模型以快4.3倍的推理速度恢复了1.28B大模型81%的力精度提升。 |
| [^55] | [A Modular Framework for Disruption-Aware Infrastructure Maintenance Planning: Endogenous Project Formation, Counterfactual Service Loss, and Evidence from Copenhagen](https://arxiv.org/abs/2612.18619) | 本文提出了一个模块化的中断感知基础设施维护规划框架，将资产状况观测、内生项目形成、反事实服务流分析与预算约束下的项目组合选择相连接，并以哥本哈根道路网数据进行了实证验证。 |
| [^56] | [Treecode Attention: Multipole Far-Field Approximations for Sub-Linear Long-Context LLM Decoding on GPUs](https://arxiv.org/abs/2612.18616) | 受N体多极展开启发的BIRCH-TC树码注意力方法，通过查询自适应的四级评估机制取代硬性KV缓存淘汰，在无需训练和完全GPU驻留的条件下实现亚线性复杂度的长上下文LLM解码，并保持精度不受损。 |
| [^57] | [No Words Needed: Automated Semantic Prompt Injection via Text-Free Images](https://arxiv.org/abs/2612.18611) | 该论文提出了语义提示注入攻击，通过将恶意编码目标绘制成纯图标箭头式的无文本流程图来绕过依赖文字检测的多模态大模型输入护栏，并指出在存在防御时仅用攻击成功率会对攻击进行错误排序。 |
| [^58] | [Decoding JEPAs in Ultrasound Imaging](https://arxiv.org/abs/2612.18609) | 本文提出DecJEPA，一种将潜空间预测与像素级解码相结合的解码式JEPA预训练框架，同时兼顾高层语义与低层细节，从而在超声成像中学习对诊断至关重要且对噪声鲁棒的细粒度视觉表征。 |
| [^59] | [Privacy and Release Size in Synthetic Data: Optimal Disclosure Power](https://arxiv.org/abs/2612.18601) | 该论文提出了以“最优披露力”上限为核心的新型合成数据隐私准则，并估计出满足该准则的最大安全发布规模（发布容量），表明控制发布数量可以在不牺牲数据质量的前提下实现隐私保护。 |
| [^60] | [UFST: Uncertainty-Guided View Fusion via Evidential Routing for Spatial Domain Identification](https://arxiv.org/abs/2612.18600) | UFST提出了一种基于证据路由的不确定性引导视图融合框架，通过为空间和表达信息逐斑点估计Dirichlet意见来评估可靠性，并利用目标性Universum生成处理模糊边界区域，从而提升空间转录组学中空间域识别的准确性。 |
| [^61] | [Poisoned Keys or Erased Weights? Gradient-Free Auditing of LLM Unlearning](https://arxiv.org/abs/2612.18595) | 提出免梯度审计方法 PK-Audit，通过“柏拉图密钥”在供体模型与被遗忘模型之间替换主题向量，以区分大语言模型遗忘是真正擦除了权重还是仅仅毒化了触发召回的密钥。 |
| [^62] | [Bias in Quantized MLLMs: Abstention Shifts and Output Instability](https://arxiv.org/abs/2612.18591) | 该研究发现量化主要改变多模态大语言模型的基准弃权行为而非刻板印象方向，其核心风险是小模型量化后出现的输出崩溃，因此建议综合评估偏见方向、弃权率、无效输出与生成质量。 |
| [^63] | [Characterizing Native-Language Variation in Learner English Representations](https://arxiv.org/abs/2612.18590) | 该研究在表示层面刻画学习者英语中的母语变异，证明冻结的预训练编码器能够线性恢复母语相关信息，且该信息在控制语料库、主题和表面形式后仍稳定超过 TF-IDF 词面特征基线。 |
| [^64] | [Reading the Chat Room: Classifying Intents within an Irish Casual Football Community for Use in Automated Admin](https://arxiv.org/abs/2612.18583) | 该研究针对爱尔兰WhatsApp休闲足球群组，提出了一种结合语言与非语言特征的分层树模型集成系统（包含微调的20亿参数决策模型），在应对爱尔兰英语模糊表达的七分类意图任务上达到0.855宏F1，并在95%精确率下自动处理70%的报名和86%的退出，无需球员安装任何应用。 |
| [^65] | [Coordinating RL Agents through Scalable Inference-Time Search](https://arxiv.org/abs/2612.18577) | 提出ATLAS方法，让每个智能体各自以独立的潜在向量为条件并共同优化联合目标，在无需额外训练且计算成本可忽略的情况下扩展了推理时可搜索的策略空间，持续刷新了多智能体强化学习协调任务的最先进水平。 |
| [^66] | [Graph-based flood-wave tracking from multi-station water-level time series: a case study on the Tisza River, Central Europe](https://arxiv.org/abs/2612.18574) | 该论文提出了一种基于有向无环图的新框架，将多站点水位峰值建模为图的顶点与边，实现了受调节低地河流中洪水波传播模式的可重复识别与分析，并以蒂萨河为例进行了验证。 |
| [^67] | [Certified Frame Pruning for CTC-Based Speech and Text Recognition](https://arxiv.org/abs/2612.18572) | 该论文提出了CTC识别中的认证式帧剪枝理论，证明了完整与压缩转录分布间的编辑Wasserstein-1距离恰好等于期望转录长度的减少量，并据此设计出动态规划与贪心算法，在保证识别决策可被认证的前提下移除超过一半的帧。 |
| [^68] | [When Safety and Task Accuracy Diverge in Language Models with Circuit Breakers](https://arxiv.org/abs/2612.18568) | 研究表明，在带有断路器防护的语言模型中，门控激活裁剪可以在任务准确率几乎不变的情况下使有害请求顺从率从 0.19% 飙升至 68.27%，说明仅凭任务准确率无法反映模型安全性的实际削弱。 |
| [^69] | [Beyond Arithmetic Averaging: Comparator-Aware Evaluation of Adaptive Routing for Wearable Heart-Rate Estimation](https://arxiv.org/abs/2612.18566) | 提出了一种比较器感知的离线评估协议来评估可穿戴心率估计中的自适应路由，结果表明经审计的低分位数路由器虽优于算术平均，但其误差降低仍略逊于固定学习式双边融合，说明分段选择并不必然超越更强的固定估计器。 |
| [^70] | [FedIBS: Federated Vision-Language Adaptation via Intrinsic Bias Selection](https://arxiv.org/abs/2612.18557) | FedIBS 提出了一种无附加模块的联邦视觉-语言模型适配框架，仅微调前馈网络投影中的内在偏置参数，即可在零额外推理开销下实现鲁棒的联邦适配。 |
| [^71] | [PoSE: Complementary Predictive and Structural Energies for Time Series Anomaly Detection](https://arxiv.org/abs/2612.18552) | PoSE 将预测能量与多尺度窗口统计量偏差相结合，即使在预测器适应持续性异常、预测误差被削弱的情况下也能保留检测信号，从而在多个冻结预测基础模型上显著提升时间序列异常检测性能。 |
| [^72] | [A Galois-Inspired Box Geometry for Ordered Semantic Relation](https://arxiv.org/abs/2612.18548) | 该论文提出一个基于伽罗瓦连接的盒几何框架，利用轴对齐盒子的包含关系建模语义蕴含并用并运算组合语义，在 HyperLex 上方向性准确率达 91–93%、超过最佳基线 12 个百分点，并在 SNLI 上的表现优于已发表的盒子方法。 |
| [^73] | [Drought-Responsive Gene Regulation Prediction in Multi-Variety Rice Using Promoter Motif Counts and Biological Context Embeddings](https://arxiv.org/abs/2612.18528) | 该论文提出GatedFusion模型（带可学习sigmoid门控的双向LSTM），融合启动子基序计数与生物学上下文嵌入，并结合层次化焦点损失处理数据不平衡，在多品种水稻干旱响应基因调控方向预测任务上取得了最佳性能。 |
| [^74] | [Learning Monitorable Specifications for Early Failure Detection via Robustness-Guided Memetic Search](https://arxiv.org/abs/2612.18518) | 该论文的核心贡献是揭示了纯过去信号时序逻辑的公式空间可由鲁棒性语义诱导的泛化/限制关系自然组织，并据此提出一组可靠的结构化重写规则与鲁棒性引导的模因搜索方法，从历史轨迹中学习可监测的时序逻辑规约，实现系统故障的早期检测。 |
| [^75] | [The VC-dimension of vertex-bounded polytopes](https://arxiv.org/abs/2612.18511) | 本文精确确定了 $\mathbb{R}^d$ 中至多含 $k$ 个顶点的满维多胞体类的VC维为 $\Theta(dk\log_2\binom{k}{d})$，从而解决了Kupavskii于2020年提出的公开问题。 |
| [^76] | [Neural Motion Generator: Learning Ordered Multi-Goal Motion without Demonstrations](https://arxiv.org/abs/2612.18506) | 该论文提出神经运动生成器（NMG），仅凭机器人运动学模型从零训练闭环策略，无需示范、外部规划器或动作标签即可精确、反应式地完成有序多目标（关节空间与夹爪）的机器人操作控制。 |
| [^77] | [EO-DINO: Self-Distillation with No Labels for Earth Observation](https://arxiv.org/abs/2612.18500) | EO-DINO通过共享编码器结合传感器特定适配器（波长条件化超网络、RGB和SAR适配器），将DINO式无标签自蒸馏扩展至光学与SAR遥感图像，并借助SIGReg正则化和掩码补丁预测学习遵循各向同性高斯分布的图像表示。 |
| [^78] | [Last-Iterate Central Limit Theorems for Stochastic Extragradient with Variable Stepsize Scaling in Bilinear Saddle-Point Optimization](https://arxiv.org/abs/2612.18494) | 本文首次为双线性鞍点优化中使用可变步长缩放的随机外梯度方法建立了末次迭代中心极限定理，从而在分布层面深化了对末次迭代收敛行为的理解。 |
| [^79] | [HistoGym: Benchmarking Whole-Slide Navigation Agents Against Pathologists under an Observation Budget](https://arxiv.org/abs/2612.18471) | 该论文提出 HistoGym，首个将全切片导航形式化为以查看图像块数量为代价的序贯决策问题的开放基准，首次使导航智能体与十九位病理学家在同一批乳腺癌淋巴结切片上的真实观看行为进行直接对比。 |
| [^80] | [Active Preference Learning Under Deployment Shift and Ties](https://arxiv.org/abs/2612.18466) | 该论文针对反馈来源分布存在部署偏移且评分可能出现平局的现实场景，通过局部偏差-方差分析推导出使方差最小化的数据来源分配方案，并扩展至来源与回答对的联合选择，同时刻画了固定平局参数下Rao-Kupper模型的转变行为。 |
| [^81] | [From Heuristics to Graph Neural Networks: A Systematic Experimental Benchmark of Modularity-Based Graph Clustering](https://arxiv.org/abs/2612.18459) | 本文首次系统性地在多种协议和大规模数据上对七种范式的17种模块度图聚类算法进行基准测试，发现经典启发式算法（VieClus和Leiden）在无需调优的情况下于纯模块度和可扩展性上领先于图神经网络方法。 |
| [^82] | [On the Computational Complexity of Explaining Graph Neural Networks](https://arxiv.org/abs/2612.18457) | 本文首次系统地形式化并完整刻画了图神经网络事实性与反事实性解释的计算复杂性，证明即使GNN固定不变这些解释问题仍是计算困难的，但对有界树宽图上的有界GNN则是固定参数可解的。 |
| [^83] | [Config2Weights: Generating LLM Initializations from Architecture Configurations](https://arxiv.org/abs/2612.18451) | 提出了Config2Weights生成式初始化框架，通过从预训练LLM权重集合中学习，能够根据新架构的配置（及可选任务嵌入）直接生成该架构的初始权重，从而避免从零开始训练LLM的高昂成本。 |
| [^84] | [Kernel Dispersing Diffusion Sampling](https://arxiv.org/abs/2612.18414) | 该论文提出 KDDS 方法，通过时间相关的 Wasserstein 梯度流将基于粒子的密度近似融入扩散采样，利用核化的分散粒子提升有限采样预算下对目标分布各模式的覆盖能力。 |
| [^85] | [Accelerating Neural Network Training with Augmented Koopman Dynamics](https://arxiv.org/abs/2612.18399) | 该论文提出增广Koopman动力学训练加速方法，将模型参数与优化器内部状态共同纳入状态空间，通过每隔d次迭代采集快照估计跨步多步Koopman算子，学习线性模型联合外推参数与优化器状态，从而减少反复反向传播的成本并抑制小批量训练的高频波动。 |
| [^86] | [$\Sigma$-0: Learning Humanoid Dexterous Whole-Body Manipulation from Any Demonstration](https://arxiv.org/abs/2612.18396) | Σ-0提出了一种基于“已实现几何状态”（头部、躯干、手腕位姿及十个指尖位置）的统一表征，使人形机器人能够从遥操作、动作捕捉和公开数据集等任意来源的示范中学习灵巧全身操作，无需硬件匹配或控制器适配。 |
| [^87] | [TailKeep: Query-Agnostic Visual KV-Cache Compression via Spectral-Tail Selection](https://arxiv.org/abs/2612.18394) | TailKeep是一种无需训练、查询无关的视觉KV缓存压缩方法，仅利用缓存的Value向量，通过岭正则化对数行列式多样性目标进行谱尾部选择来决定保留哪些视觉标记，并以Metal内核实现每页41至125毫秒的高效压缩。 |
| [^88] | [Domain Adaptation and Uncertainty-Aware Damage Localization and Severity Estimation of Structures](https://arxiv.org/abs/2612.18381) | 本文提出部分域分离网络，通过仅对齐健康样本的多核最大均值差异方法，将有限元仿真数据的知识迁移到仅有基准测量数据的真实结构上，实现损伤的检测、定位与严重程度评估及不确定性量化。 |
| [^89] | [Robustness and adaptation in rotation-based subspace tracking](https://arxiv.org/abs/2612.18374) | 本文通过低秩旋转更新提升了RBST流式主成分分析算法的计算效率，实验表明其在稳态子空间估计精度上优于Oja规则、GROUSE和GRASTA等经典子空间跟踪算法。 |
| [^90] | [Discrete Weight Updates for Extreme Low-Bit Training without Master Weights](https://arxiv.org/abs/2612.18371) | 提出DUET框架，通过最小化离散更新与目标连续更新之间的期望平方误差，直接在二值和三值权重空间中实现有效优化，从而摆脱对全精度主权重的依赖。 |
| [^91] | [DADR: Dependence-Aware Drafting and Revision for Sampling Text from Masked Diffusion Language Models](https://arxiv.org/abs/2612.18366) | 提出无需训练的两阶段解码器DADR，通过依赖感知的起草策略和间隔修订机制，解决了掩码扩散语言模型在生成开放式文本时因同批位置独立采样而导致的重复循环（92-96%输出受影响）及联合分布信息损失问题。 |
| [^92] | [Linking Biological Spatial Progression to Time to Dementia in Alzheimer's Disease](https://arxiv.org/abs/2612.18360) | 该研究提出一个基于图的常微分方程框架，联合建模Aβ和Tau蛋白的扩散动力学、脑萎缩及痴呆发病时间，表明首次PET扫描时病理的空间分布模式已编码了痴呆风险，且模型无需重新拟合即可跨数据集迁移。 |
| [^93] | [Thermodynamic Approach and Saddle-Dominated Capacity of the LSE Dense Associative Memory](https://arxiv.org/abs/2612.18354) | 该论文通过热力学分析证明，LSE稠密联想记忆在有限温度下的检索边界是由非检索模式softmax求和的鞍点决定的“鞍点主导容量”，超过临界负载α*时检索因Kramers逃逸而丧失，并用Full、Cone、Bulk三种蒙特卡洛方案验证了该预测。 |
| [^94] | [DROVER: Diffusion-Based Routing with Verbal Preferences](https://arxiv.org/abs/2612.18348) | 提出了DROVER——一种结合离散扩散模型与组合参考引导的车辆路由求解器，能够根据自然语言表达的实例级偏好直接生成可行解，无需在解的构造过程中显式检查偏好满足情况。 |
| [^95] | [Spatial Operators Converge, Temporal Operators Diverge: A Factorial Study of Representational Identity in Traffic Forecasting](https://arxiv.org/abs/2612.18347) | 该论文通过 2×2 析因实验发现，尽管不同时空图神经网络在交通预测精度上几乎无差异（MAE 差距约 1%），但时间模块的选择对模型内部学到的表征影响巨大（达初始化噪声的 3.4–8.0 倍），而空间模块的影响微乎其微，从而颠覆了该领域长期以来偏重空间算子的架构设计传统。 |
| [^96] | [Constrained Online Feature Refreshing for Distributed Inference with Stale Inputs](https://arxiv.org/abs/2612.18345) | 该论文提出了一种拉格朗日原始-对偶在线调度算法，在通信预算约束下决定分布式推理节点应刷新哪些陈旧特征，并利用有界代入估计给出了与理想陈旧风险降低奖励之间差距的理论保证。 |
| [^97] | [EventBound-Lit: What Do Narrative Transition Scores Measure?](https://arxiv.org/abs/2612.18339) | 本研究构建了EventBound-Lit基准来探究语言模型惊讶信号与叙事事件分割的关系，发现仅依赖局部表层文本形式的简单分类器在识别叙事转换方面远胜语言模型分数，表明这些信号未必真正反映语言模型对叙事结构的追踪能力。 |
| [^98] | [WorldTriage: Typed Evidence Repair for Multimodal World Models](https://arxiv.org/abs/2612.18338) | WorldTriage提出了一种信念条件化的推理时修复层，将“是否干预”与“如何修复”分离，针对局部嵌入噪声和锚定后缀冲突两类损坏对冻结的多模态世界模型进行类型化证据修复，从而降低语义冲突下的预测风险。 |
| [^99] | [PERLE : A Rule-Based Interpretable Approach for Detecting Peer Effects](https://arxiv.org/abs/2612.18335) | 该论文提出了PERLE，一种基于一阶逻辑规则挖掘的可解释同伴效应检测方法，通过定制的语言偏差和聚合社会谓词在个体层面规则中揭示同伴行为，并在微型金融与医学生专科偏好两个真实数据集上验证了其有效性。 |
| [^100] | [ColorGUI Technical Report: A Robust Real-Device Mobile GUI Agent Built on Model-Harness Co-Evolution](https://arxiv.org/abs/2612.18323) | ColorGUI 通过模型与执行框架的协同演化、失败驱动的SOP知识进化机制以及覆盖100多个应用的真机数据飞轮，构建了面向生产部署的鲁棒移动 GUI 智能体，在不更新模型参数的情况下持续提升任务执行能力。 |
| [^101] | [ProtoQPM: General, Backbone-Aligned Prototypes for Globally Interpretable Image Classification](https://arxiv.org/abs/2612.18322) | ProtoQPM 在严格冻结的视觉基础骨干网络之上构建全局可解释图像分类器，通过少量锚定真实图像块、广泛共享的原型以及相似性守恒约束保持与骨干网络的对齐，在多个基准上取得与现有可解释原型分类器相当的准确率。 |
| [^102] | [Reliability of Copula-Based Missing-Modality Inference under Dependence Shift](https://arxiv.org/abs/2612.18316) | 该论文通过受控合成实验揭示了核心问题：即使边缘分布保持不变，当测试阶段的跨模态依赖关系发生偏移时，基于Copula的缺失模态条件推断方法的可靠性也会显著下降。 |
| [^103] | [TAILOR: Tailoring Tree Ensembles with LLM-Elicited Tail Priors](https://arxiv.org/abs/2612.18315) | TAILOR框架将大语言模型引出的定性尾部先验编译为保持支持域的平滑延拓，解决了树集成模型在数据范围外只能返回常数预测、无法外推的根本缺陷。 |
| [^104] | [Stochastic Rounding Enables End-to-End Low-Precision Asynchronous RL](https://arxiv.org/abs/2612.18291) | 随机舍入使得以4比特等低精度格式发布的模型可以直接在该精度下进行端到端的强化学习后训练，解决了就近舍入下小幅更新丢失、服务权重无法学习的问题。 |
| [^105] | [Solving PDEs on Spaces of Probability Measures: Applications to HJB and Mean Field Game Master Equations](https://arxiv.org/abs/2612.18287) | 该论文提出一种直接定义在概率测度空间上的高斯过程方法，用于数值求解平均场控制中的HJB方程与平均场博弈主方程，从而避免了将无穷维问题通过有限维特征近似转化为高维PDE的传统做法。 |
| [^106] | [Right Genes, Wrong Experiment: How Much Do LLM Gene Rankings Depend on the Assay?](https://arxiv.org/abs/2612.18285) | 该研究提出“交换测试”方法，发现 LLM 对 CRISPR 筛选基因排名的得分约有一半来自与具体实验无关的通用基因知识，而更强模型的优势主要来自随模型规模增长的条件特异性理解能力。 |
| [^107] | [Revisiting Quantum Autoencoders: How Close Do Trained Circuits Get to the Compression Limit?](https://arxiv.org/abs/2612.18274) | 该研究通过基于系综密度矩阵本征值确定理论无损压缩极限，重新训练并评估了 Romero 等人的量子自编码器，在全部 18 种配置中均改进了原有结果，其中 15 种达到了无损压缩阈值。 |
| [^108] | [Distributional Reinforcement Learning via Bellman-Closed Statistics](https://arxiv.org/abs/2612.18265) | 该论文提出基于贝尔曼封闭矩的分布式强化学习框架，无需中间投影步骤即可传播回报分布近似，将W₁误差界相比现有方法改进了1/(1-γ)倍，并证明结合最大熵重构后仅需少量矩即可恢复精确的回报分布。 |
| [^109] | [ProtWorld: An Action-Conditioned World Model of Protein Molecular Dynamics](https://arxiv.org/abs/2612.18259) | ProtWorld是一种仅用无标注分子动力学轨迹训练的动作条件蛋白质世界模型，它将蛋白质结构映射为离散“事后动作”编码，从而能在指定时间尺度上预测未来结构并无需目标结构或外部引导地将蛋白质引导至目标构象状态。 |
| [^110] | [Personalising language embeddings reveals structured individual differences in how humans represent meaning](https://arxiv.org/abs/2612.18258) | 该研究发现个体语义判断具有稳定且可泛化的结构，仅用十分钟行为数据对语言嵌入进行个性化适配即可将语义判断预测性能提升约45%，从而揭示出人类意义表征中系统性的个体差异。 |
| [^111] | [A Cycle-Consistent Generative Meta Learning Model Using Limited Data for Intelligent Fault Diagnosis](https://arxiv.org/abs/2612.18241) | 提出了一种基于Cycle-GAN的循环一致性生成式元学习模型CycleML-AC，通过在MAML框架下构建多任务训练子集并利用生成模型扩充样本，解决了故障样本稀缺条件下的小样本智能故障诊断难题。 |
| [^112] | [Management-Driven AI Agent Teams for Accelerating Computational Engineering Research](https://arxiv.org/abs/2612.18238) | 该研究提出一个由管理驱动的三层嵌套循环LLM智能体团队框架（涵盖超参数调优、方法开发和研究管理），仅需给定一个定义问题、指标、数据和约束的任务包，即可在无需人工干预的情况下在三类问题上超越近期专家方法。 |
| [^113] | [CrashDefNet: Autoregressive Crash Prediction on Finite Element Meshes with Contact and Material State in the Loop](https://arxiv.org/abs/2612.18233) | 该论文提出CrashDefNet，一款专为自回归方案设计的开源学习型碰撞仿真软件，通过在每步预测中从预测几何重建壳单元接触边并反馈预测的材料状态，解决了自回归展开误差累积导致50步后不稳定的问题。 |
| [^114] | [Robust Lithology Identification Across Unseen Wells and Missing Log Curves via Missingness-Explicit Dual-View Fusion](https://arxiv.org/abs/2612.18221) | 提出 CWC-Fusion 系统，通过缺失显式表示与区间感知双视角融合，在未见井和测井曲线缺失条件下实现鲁棒岩性识别，并揭示无限制井内插值会暗中伪造缺失数据的问题。 |
| [^115] | [Beyond the Gate: Contribution-Aware Expert Skipping for MoE LLMs](https://arxiv.org/abs/2612.18209) | 提出即插即用的CASE方法，通过轻量级估计跳过专家对输出的边际贡献来决定专家跳过策略，克服了仅依赖路由器门控分数进行专家剪枝的不足。 |
| [^116] | [Energy-Efficient Inference of Multi-Model Workloads on Mixed-Precision Accelerator Systems](https://arxiv.org/abs/2612.18162) | 该论文提出了首个面向混合精度加速器系统上多DNN工作负载的混合精度量化与调度框架，通过在精度-能耗-延迟设计空间中的细粒度探索，大幅提升了多模型并发推理的能效。 |
| [^117] | [Budget-Constrained Pruning through a Bilevel Continuous Relaxation](https://arxiv.org/abs/2612.18138) | 该论文提出用双层连续松弛方法将FLOP预算约束下的结构化剪枝组合问题转化为预算多面体上的连续优化问题，并证明随着耦合参数增大，连续下界趋于紧致且最优解收敛到对应离散剪枝方案的多面体顶点。 |
| [^118] | [VEL: Verifiable Experiential Learning for Recursive Self-Improving Agents](https://arxiv.org/abs/2612.18128) | 提出VEL框架，通过强化学习实现可验证的经验学习，以清晰的跨回合表述将经验学习能力隔离出来，让LLM智能体能够从同一任务的多次顺序尝试中提取并复用有用经验，实现递归自我改进。 |
| [^119] | [NEST: A Large-Scale Benchmark for Predicting fMRI in Native Anatomy from EEG and Structural MRI](https://arxiv.org/abs/2612.18127) | 该论文提出了NEST大规模三模态基准数据集，通过共享电影时间线对齐分别记录的EEG与fMRI，将EEG到fMRI预测的数据规模扩展至904/963名受试者（是已有数据集的30倍以上），并首次支持在受试者原生解剖空间中进行4D fMRI预测。 |
| [^120] | [Auditing Acceptance-Curve Transfer for MTP Serving Under a Joint Latency Objective](https://arxiv.org/abs/2612.18125) | 在联合延迟目标下，基于代码与聊天测量的接受曲线能够可靠预测Qwen3.8-27B上启用MTP的收益方向，但在ON时序校准调整下会系统性低估、在共用的OFF缩放下会系统性高估原生收益。 |
| [^121] | [Bayesian Hamiltonian Neural Networks for Scalable Probabilistic Dynamics Learning](https://arxiv.org/abs/2612.18115) | 提出贝叶斯哈密顿神经网络（B-HNNs），通过神经贝叶斯最后一层近似哈密顿能量函数，以可忽略的额外计算成本实现闭式不确定性量化并保持能量一致性，克服了高斯过程方法的计算瓶颈。 |
| [^122] | [How Editable Is OOD Generalization? Exploring Beyond Trained Weights](https://arxiv.org/abs/2612.18094) | 研究表明，在保持分布内输出近似不变的前提下，通过微小且可重复、可逆转的权重位移即可显著改变模型的分布外泛化性能，说明单一训练解并未完全决定模型的OOD行为。 |
| [^123] | [Unison: Unifying Weight Synchronization and Weight Offloading for LLM RL Post-Training via CXL Memory Pool](https://arxiv.org/abs/2612.18092) | 该论文提出Unison系统，利用CXL内存池将LLM强化学习后训练中的权重同步与权重卸载统一为单一的权重共享机制，训练器原地更新权重、rollout工作进程按需仅读取自身分片或变化元素，从而消除了现有系统中低效的权重传输。 |
| [^124] | [LoRA Rank Allocation from a Searched Mixture of Three Layer Signals Gives No Gain over Uniform Rank: A Controlled Study](https://arxiv.org/abs/2612.18087) | 本对照研究证明，通过搜索注意力熵、梯度范数和展开增量三种层信号的加权混合来动态分配LoRA秩（TSDLoRA）并不优于均匀秩分配，在24组对比中有22组准确率更低，平均落后2.23分。 |
| [^125] | [Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision](https://arxiv.org/abs/2612.18060) | 提出Downshift系统，将KV数据类型视为可动态更改的系统原语，根据内存压力自适应调整运行中请求的KV精度，从而在不牺牲输出质量的前提下应对突发负载，避免了固定低精度缓存的质量损失和请求抢占导致的停滞。 |
| [^126] | [DraftCAD-Bench: Every DrawingCounts inParametricCADGeneration](https://arxiv.org/abs/2612.18046) | 提出了DraftCAD-Bench基准，将9,512个真实工业工程图纸与专家编写的可执行参数化CAD程序及参考几何体配对，并采用要求程序可运行、几何有效且IoU达标的严格评估协议，推动从工程图纸到参数化CAD模型的生成研究。 |
| [^127] | [Trajectory-Level Physics-Informed Uncertainty Quantification](https://arxiv.org/abs/2612.18045) | 该论文提出了一种轨迹层面的物理信息不确定性量化方法，通过利用物理残差学习误差尺度并校准预测阈值，在轨迹可交换性假设下对新轨迹实现了有限样本的误覆盖率控制。 |
| [^128] | [Context-Guided Churn Prediction: Explainable Farmer Engagement in Agricultural Chatbots](https://arxiv.org/abs/2612.18038) | 该论文提出了融合行为分析与LLM指导信号的混合框架CGCP，在用户历史稀疏、数字素养有限的农业聊天机器人场景中实现可解释的用户流失预测，性能显著超越基线方法，预计每年可额外保留14,200名农民或避免50,000次误报。 |
| [^129] | [Spectral Test-Time Adaptation for Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.18035) | FreTA提出了一种频域测试时自适应框架，通过勒让德趋势适配器与频谱整形器在频域进行全局谱整形，解决了传统时域方法中频谱纠缠与多元通道相关性缺失的问题，显著提升了非平稳分布偏移下多元时间序列预测的鲁棒性。 |
| [^130] | [A Unified Reduction for Delayed Online Maximization of Structured Non-Concave Functions](https://arxiv.org/abs/2612.18030) | 本文提出了统一的归约方法DOLIL，使即时反馈的在线线性优化算法能够直接应用于延迟反馈下的结构化非凹函数最大化问题，并获得了静态α-遗憾 $O(\sqrt{T+d_{\mathrm{tot}}})$ 的理论保证。 |
| [^131] | [Budget-Distribution Reinforcement Learning (BDRL)](https://arxiv.org/abs/2612.18022) | BDRL 提出在测试时采样预算分布下优化期望成功率的新型强化学习方法，通过按成功概率重新加权提示使学习信号向难题倾斜，并将期望奖励强化学习、pass@k 优化和 MaxRL 等目标统一为其特例。 |
| [^132] | [Sample-Wise Optimisation Geometry for Discovering Domain Specialists Around Pretrained Models](https://arxiv.org/abs/2612.18021) | SWOGS方法通过分析预训练锚点处的样本级梯度，识别并量化局部专门化的重复模式为数据支持的扰动方向，从而以定向的几何引导发现取代随机探索，高效构建紧凑的领域专家模型集合。 |
| [^133] | [No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference](https://arxiv.org/abs/2612.18018) | InferGen 是一个模型无关的编译器和运行时，通过自动将 PyTorch 训练前向计算转换为增量执行并编译到 vLLM、SGLang 等现有推理引擎，使任意 PyTorch 模型无需专门引擎支持即可实现高效 LLM 推理。 |
| [^134] | [Self-Awareness in Frontier Language Models](https://arxiv.org/abs/2612.18003) | 本文提出了“自我意识指数”——一个无需参考答案、可扩展地衡量语言模型能否预测自身行为的评估框架，并通过对18个前沿模型的大规模评估，论证自我意识应成为与稳健性、泛化性并列的模型评估顶层维度。 |
| [^135] | [Back to Reverse-Time Dynamics: Quantifying Intrinsic Text-Conditioned Jailbreak Sensitivity in Text-to-Image Generative Models](https://arxiv.org/abs/2612.18001) | 该论文在统一的连续时间框架下提出局部越狱敏感性（LJS）指标，从分析角度量化了文本条件扰动在逆向时间生成动力学中传播时对越狱风险的内在一阶敏感性，并给出了LJS的双侧理论界限。 |
| [^136] | [Logits Don't Lie: Simple Supervision Rapidly Calibrates Reasoning Models](https://arxiv.org/abs/2612.18000) | 该论文提出测谎仪监督微调（LD-SFT），直接将下一token概率作为可微分的置信度信号对推理模型进行快速校准，在多个基准上比基于自然语言不确定性推理的RLCR方法取得更低的Brier分数。 |
| [^137] | [The Power of Memory: Memory-Computation Tradeoffs in Semi-Amortized Parametric Optimization](https://arxiv.org/abs/2612.17997) | 该论文系统刻画了半摊销参数优化中离线记忆与在线计算之间的权衡，证明了对强凸问题达到ε精度所需记忆的渐近紧界，并发现当在线预算超过某一相变点后仅需常数阶离线记忆即可满足精度要求。 |
| [^138] | [Optimal Private Learning and Prediction from Representations](https://arxiv.org/abs/2612.17990) | 该论文研究了在中心差分隐私与本地差分隐私双重预算下，哪些表示总结化能够保持最优预测精度，并界定了总结化所引入的最坏情况预测误差。 |
| [^139] | [Probe-Free Structure-Preserving Secure Aggregation with Dual-Sided Error Feedback for Heterogeneous Federated LoRA](https://arxiv.org/abs/2612.17976) | 该论文提出在单次安全聚合调用中，将静态冻结尾部的公共函数原点与正交切向聚合及双侧误差反馈相结合，解决了异构秩联邦LoRA中跨客户端双线性误差、交叉项残留、掉线中止和噪声放大等安全聚合难题。 |
| [^140] | [A Conditional Diffusion-based Model with Adaptive Transformation Fields for Probabilistic Forecasting](https://arxiv.org/abs/2612.17974) | 该论文提出自适应变换场（ATF），将输入依赖的变换嵌入条件扩散模型中，以显式建模空间场与时间轨迹概率预测中的跨维度依赖与高阶交互作用，并在ERA5天气预报和METR-LA交通预测基准上验证了其有效性。 |
| [^141] | [Distinguishing Public and Private Routes in Latent Planning](https://arxiv.org/abs/2612.17960) | 该论文提出六格干预实验与四阶段因果有效性阶梯，用以区分语言模型潜层规划中经由生成中间 token 起作用的“公开路径”和在 token 固定后仍持续存在的“私密影响”，并发现在职业补全任务中规划节点的效应主要由生成的冠词所中介。 |
| [^142] | [FragBART: fragment-masked denoising for molecular generation with SAFE](https://arxiv.org/abs/2612.17958) | FragBART是首个基于SAFE字符串、以整个化学片段为掩码单元进行去噪预训练的编码器-解码器分子生成模型，相比仅解码器模型能显著减少训练分子的复现并显著提高生成分子的新颖性。 |
| [^143] | [Anchor-Based Factor Alignment for Transfer Learning with Heterogeneous Covariates](https://arxiv.org/abs/2612.17949) | 该论文提出AFA-TL方法，利用载荷近似共享的锚点特征对齐多源异构数据集中主成分分析估计的因子，并结合深度ReLU网络学习共享非线性表示，从而在目标标签稀缺时实现有效的迁移学习。 |
| [^144] | [Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Positive-Entropy Invariant Subsystems](https://arxiv.org/abs/2612.17946) | 该论文提出受Lenia细胞自动机启发的“语义Lenia”闭环单峰反馈调控机制，系统刻画了大语言模型长文本生成中的“自回归衰老”现象，并通过区间算术证明其3角色自主场子系统含有拓扑熵不低于ln 2的混沌马蹄不变结构。 |
| [^145] | [When Does Row Normalization Help Spectral Gradient Descent? A Statistical Perspective](https://arxiv.org/abs/2612.17944) | 本文在含各向异性噪声与标签损坏的矩阵输入二分类模型中，刻画了梯度下降与谱梯度下降（含或不含行归一化）四种算法的隐式偏差，通过有效信噪比给出了良性过拟合与灾难性过拟合的充分条件，并揭示了行归一化何时能改善泛化性能。 |
| [^146] | [Anchored Block Gibbs Denoising of Utility-Scale Instantaneous Quantum Polynomial Circuits](https://arxiv.org/abs/2612.17940) | 提出锚定块吉布斯（ABG）去噪这一免训练后处理方法，通过块分解玻尔兹曼分布投影、精确块内边缘化和闭式最小二乘去极化估计器，有效恢复含噪量子处理器上IQP电路采样的干净多量子比特样本。 |
| [^147] | [MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation](https://arxiv.org/abs/2612.17933) | MinCPSD将黑盒教师转变为轨迹级诊断者，通过让学生教师阅读学生失败的推理链、定位推理出错点并给出简短且不泄露答案的指导，再以经安慰剂笔记校准的冻结学生副本作为自教师进行最小对比在线策略自蒸馏，从而把黑盒推理模型蒸馏进会思考的学生模型中。 |
| [^148] | [Two-Stage Manifold Condensation and Re-Expansion: A Geometric Account of Emergence in Pre-Training](https://arxiv.org/abs/2612.17911) | 该论文通过跟踪表示几何发现大语言模型预训练遵循两个普遍几何阶段——早期所有规模模型坍缩到共享低维凝聚基线，随后仅较大模型在深层经历由规模门控的再膨胀——从而为上下文学习等能力的涌现现象提供了几何学解释。 |
| [^149] | [Manifold Recrystallization: Phase Transitions, Geometric Barriers, and Capability Survival in Large Language Models](https://arxiv.org/abs/2612.17909) | 该研究发现大语言模型在监督微调中会经历“流形再结晶”相变——深层表示在临界点突然旋转41°至61°进入新压缩子空间，能力存续由子空间重叠度决定：旋转小于58°保留数学推理但损害安全性，超过60°则推理能力发生不可逆崩溃。 |
| [^150] | [SPIFFY-MCMC: Speed-Partitioned InFerence with Fidelity laYers for MCMC](https://arxiv.org/abs/2612.17898) | SPIFFY-MCMC将多保真度近似与快-慢参数分区相结合，同时利用两种资源优势加速MCMC推断，在高斯过程回归、宇宙学和地震学任务中均优于单一方法。 |
| [^151] | [Demographic-Preserving Face Obfuscation via Constrained Latent Editing](https://arxiv.org/abs/2612.17895) | 提出一种约束潜空间编辑框架，通过将身份改变编辑投影到人口属性方向的零空间，在人脸模糊化降低再识别风险的同时保持种族、性别等人口属性不变。 |
| [^152] | [FAU CAAI at FathomNetCLEF 2026: Multi-Architecture Ensembling with Distribution-Aware Test-Time Augmentation](https://arxiv.org/abs/2612.17893) | 针对深海图像目标检测中训练与测试分布偏移的问题，通过外部数据挖掘扩充训练集、引入零样本预训练模型集成以及分布感知的多尺度测试时增强三项策略，最终在该挑战赛中取得第二名。 |
| [^153] | [HARVEST: Harnessing Analogical Rescue from Verified Experience for Self-Training Language Agents](https://arxiv.org/abs/2612.17878) | HARVEST是一个自训练框架，当语言智能体在某些问题上失败时，通过类比其在其他问题上的已验证轨迹中的相似情况逐步引导智能体，从而为失败问题生成可验证的轨迹用于自训练。 |
| [^154] | [Where Does 4-Bit Quantization Break the Safety of Vision-Language Models?](https://arxiv.org/abs/2612.17862) | 该论文首次系统揭示了4比特量化对视觉语言模型安全性的破坏主要源于语言主干而非视觉编码器，量化后不安全响应率最高上升4.8个百分点，且安全判定波动远超随机重跑基线。 |
| [^155] | [Deep Learning and Causal Inference in Preclinical Drug Discovery: From Prediction to Causal Evidence](https://arxiv.org/abs/2612.17861) | 本综述将因果推断概念引入临床前药物发现中的深度学习应用，提出“估计量优先”框架，强调预测性能不等于因果证据，为从预测走向因果证据提供了系统的方法论指导。 |
| [^156] | [CHARMED: Coordinating Harnesses and Agentic Retrieval for Medication Recommendation](https://arxiv.org/abs/2612.17860) | CHARMED是一个基于EHR的药物推荐流水线，通过将小语言模型规划与确定性执行控制相结合，将Qwen3-1.7B的候选召回率从0.9105提升至0.9565并完全消除无效动作终止，同时表明强执行框架在平衡召回率与最终选择性能方面优于压缩策略。 |
| [^157] | [Group-wise Geometric Guidance for RFdiffusion](https://arxiv.org/abs/2612.17854) | 该论文提出了一种推理时的分组几何引导方法，使多个同源受体能在无需重训练和额外去噪调用的情况下共同引导单条RFdiffusion轨迹，从而高效设计出可同时结合多个同源受体的单一结合蛋白序列。 |
| [^158] | [Interpretable Bangla Fake News Classification Using BERT and Traditional Machine Learning Approaches](https://arxiv.org/abs/2612.17852) | 本研究提出一种基于BERT并结合LIME可解释性分析的孟加拉语假新闻分类系统，通过分层K折交叉验证达到98.45%的准确率，显著优于传统机器学习方法中表现最好的随机森林（86.83%）。 |
| [^159] | [ReCaP: Resumable Code as Policy with On-Demand LLM Recovery](https://arxiv.org/abs/2612.17848) | ReCaP提出了一种混合控制架构，通过零token编码监视器执行编译代码，仅在故障发生时按需调用LLM恢复智能体，使推理成本从随任务重复线性增长转变为随环境故障动态扩展。 |
| [^160] | [ET$^5$: Efficient Initialization for Linearizing Vision Transformers with Test-Time Training](https://arxiv.org/abs/2612.17844) | 提出ET$^5$初始化方法，通过将TTT层更新后的输出对齐到预训练softmax注意力，使线性化的视觉Transformer无需端到端微调即可在ImageNet-1K和图像生成任务上逼近教师模型性能。 |
| [^161] | [Conditional Classification of Structured Light Propagating in Turbulent Media](https://arxiv.org/abs/2612.17837) | 该论文提出利用与信号经历相同湍流实现的导频光束对基于强度的神经分类器进行条件化，无需显式信道估计或波前校正，即可将强湍流下结构光的分类准确率从约50%大幅提升至94–99%。 |
| [^162] | [FourKoopNet: Learning Reusable Representations of Weather Dynamics with Koopman Evolution](https://arxiv.org/abs/2612.17825) | FourKoopNet通过在FourCastNet基础上引入基于Koopman理论的编码器-演化层-解码器结构，将局地天气趋势编码为潜在向量并线性推进，实现了未来48小时内任意时刻的预报，且只需重新训练解码器即可复用于长达44天的中长期预报。 |
| [^163] | [Learning Controllable Trade-offs in Language Models](https://arxiv.org/abs/2612.17821) | 该论文提出 PowerRL 方法族，通过用凹幂效用替代线性奖励组合，在优势计算中自适应地加权表现落后的目标，从而在语言模型强化学习训练中实现多目标之间稳定且可控的权衡。 |
| [^164] | [Answer likelihood and person-specific recall after a training context change](https://arxiv.org/abs/2612.17816) | 研究发现延长训练上下文长度仅能带来适度的针对特定人物的记忆增益，这种增益在12M小模型中明显，但在353M和1B更大模型中尚不明确。 |
| [^165] | [Critical phase-field fracture dynamics learnt by fine-tuning vision transformers with crack driving forces](https://arxiv.org/abs/2612.17808) | 该论文通过微调预训练视觉变换器 Walrus 构建相场断裂的自回归代理模型，并证明提供热力学裂纹驱动力（应变能历史）比提供位移场能显著提升早期裂纹动力学的预测精度，而早期动力学对疲劳萌生至关重要。 |
| [^166] | [CLAMPS: Trans-Dimensional Uncertainty Calibration for Contact-Rich Tasks](https://arxiv.org/abs/2612.17805) | 提出CLAMPS方法，利用共形预测将粒子式不确定性估计转化为在自由空间与接触面上均保持覆盖保证的紧凑跨维度预测集，解决了接触任务中不确定性在形状和维度上突变导致的建模难题。 |
| [^167] | [Learning Gaussian mixtures with deep networks: a near optimal classification accuracy](https://arxiv.org/abs/2612.17802) | 该论文证明，当信噪比足够大时，以Leaky ReLU为激活函数的多层神经网络通过对数损失的小批量随机梯度下降训练，能够对单方向未知向量的平衡高斯混合模型实现接近最优的二分类准确率。 |
| [^168] | [QCeNN-Laya: Towards Quantum-Native Decision Intelligence](https://arxiv.org/abs/2612.17792) | 该论文提出QCeNN-Laya量子决策架构，利用条件玻恩定律实现概率到角度的闭式反演和无需稠密态矢量训练的加权岭蒸馏，使一个仅含513个参数的24量子比特学生模型在多项选择决策任务上达到与421M参数教师模型相当的准确率。 |
| [^169] | [Recovering Variable-Level Sensitivities in Controlled Koopman Models](https://arxiv.org/abs/2612.17788) | 该论文提出一种双线性Koopman预测器，使输出对测量变量、执行器及其延迟的敏感度可以从训练权重中以闭式形式直接读出，无需反向传播或有限差分，并进一步分析了这些敏感度的可恢复性。 |
| [^170] | [Do Dead Units Stay Dead? A Unit-Level Study of Loss of Plasticity](https://arxiv.org/abs/2612.17786) | 该研究通过逐任务追踪每个单元的生死，推翻了“单元死亡且永久沉默是塑性丧失根源”的主流假设——沉默单元在98%的关闭事件后十个任务内即复活，但网络仍逐渐丧失塑性，表明单元死亡并非塑性丧失的主要原因。 |
| [^171] | [On Action-Component Subset Ratios in PPO for Factored Action Spaces](https://arxiv.org/abs/2612.17781) | 该论文证明PPO中的组件子集比率目标是混合策略的精确重要性采样替代目标，从而统一解释了因子化动作空间中联合比率与单组件比率两种设计选择的差异与优劣。 |
| [^172] | [Premix: Towards Optimal Caching for Hybrid LLM Serving](https://arxiv.org/abs/2612.17776) | Premix通过RadixGraph对混合LLM中KV缓存与循环状态之间的依赖关系和恢复成本进行建模，实现了可证明的近最优缓存协同调度与驱逐，并可扩展至分层内存、请求调度和数据并行副本。 |
| [^173] | [Distilling Tabular Outlier Foundation Models into Efficient Logic Circuits](https://arxiv.org/abs/2612.17774) | 提出一种与教师无关的输出蒸馏方法，将表格异常检测基础模型蒸馏编译为独立的逻辑门电路，检测性能常超越教师模型，参数占用中位数仅3.2 KiB、CPU延迟最低，批量评分速度比KV缓存教师快数千倍。 |
| [^174] | [Diagnosing and Mitigating Uneven Response-Space Recovery in Yeast Gene-Deletion Phenotype Prediction](https://arxiv.org/abs/2612.17759) | 该研究揭示了酵母基因缺失表型预测中样本平均式的优化与评估会掩盖少样本响应区间的系统性预测失败，并提出响应空间误差自适应重加权（RSER）方法来诊断和缓解这种响应空间恢复不均的问题。 |
| [^175] | [Many Accounts, One Malicious Goal: Catching Split-Up LLM Attacks Across Unlinked Accounts](https://arxiv.org/abs/2612.17753) | 该论文提出一种无需标注、无需账号关联的检测器，通过按语义为请求打标签并统计多个账号在六小时内共享稀有标签对的情况，在真实流量中成功事后捕获了87%的跨账号拆分式LLM有害攻击任务。 |
| [^176] | [SwingState: Benchmarking How AI Forecasters Search, Revise and Commit to Decisions](https://arxiv.org/abs/2612.17741) | 提出了SwingState基准，让七个语言模型在五周内预测2026年美国中期选举506场竞选结果并支持人类追踪干预其决策，发现AI预测智能体的表现逊于Polymarket市场价格，且常缺乏有效构建和执行搜索计划的能力。 |
| [^177] | [BodyFutures: Predictive Interoception for Preserving Future Action Capacity Under Self-Induced Degradation](https://arxiv.org/abs/2612.17733) | 提出预测性内感受的概念、未来动作能力指标FAC与BodyFutures-Bench基准，并利用冻结的内感受世界模型使机器人能够预测自身动作对身体能力退化的影响，从而在规划中保持未来的行动能力。 |
| [^178] | [ReWARD: Cross-Domain Reward Estimation with Aligned Representation Directions for Level Generation via Reinforcement Learning](https://arxiv.org/abs/2612.17732) | ReWARD通过跨域对齐语义表示方向并保留领域特定条件含义，为未标注的目标域指令预测奖励，使未见领域的可控性相比最强基线提升12.1%。 |
| [^179] | [Disentanglement from Nonlinear Task Sparsity](https://arxiv.org/abs/2612.17731) | 该论文提出 DTS 框架，通过任务条件化的二值掩码机制将任务稀疏性扩展到非线性预测器，从而突破了以往线性任务头的限制，能够从非线性多任务数据集中恢复解耦表示。 |
| [^180] | [The Arithmetic of LLM Post-Training: Merging and Distillation on a Moving Recipient](https://arxiv.org/abs/2612.17722) | 该研究揭示了LLM后训练更新的组合规律：RLVR/OPD更新可通过合并或蒸馏跨模型谱系可移植地迁移，但直接相加的效果高度依赖接收者的训练进度——早期检查点受益而成熟检查点受损，此时权重平均优于同伴蒸馏并可匹敌甚至超越TIES合并。 |
| [^181] | [Poisoning Preference Learning through Indirect Behavioral Comparisons](https://arxiv.org/abs/2612.17720) | 该论文提出了一种新型投毒攻击方法：攻击者无需直接篡改涉及不安全内容的偏好比较，只需利用RLHF奖励模型类似博达计数的排名机制，提交针对无关选项的比较数据，即可间接翻转模型对不安全行为的偏好。 |
| [^182] | [DIET-PATE: PATE without Public In-Distribution Data for Centralized and Distributed Private Learning](https://arxiv.org/abs/2612.17707) | DIET-PATE通过程序化合成数据预训练和无数据知识蒸馏，去除了PATE差分隐私学习框架对公开同分布数据的依赖，并可无缝扩展至CaPC协作学习场景。 |
| [^183] | [P4Ms: Privacy Measurements for Multistage and Multimodal Models](https://arxiv.org/abs/2612.17696) | 本文提出了P4Ms基准数据集和隐私风险测量框架，首次对158个大型多模态模型进行跨训练阶段和跨模态的实证隐私审计，发现最终的多模态适配阶段以及视觉和语音模态对隐私泄露的贡献最大。 |
| [^184] | [Local Beats Global: Exploiting Low-Fidelity Structure in High-Dimensional Multi-Fidelity Bayesian Optimisation](https://arxiv.org/abs/2612.17688) | 该论文发现在高维稀疏预算下低保真评估的价值在于为局部优化提供可靠搜索方向而非改进全局代理模型，并据此提出SA-MFBO方法，通过自适应低保真方向搜索与目标保真贝叶斯优化相结合，解决了经典多保真方法在高维场景下失效的问题。 |
| [^185] | [EMMA: Energy Matching on Manifolds through Ambient Perturbations](https://arxiv.org/abs/2612.17680) | 该论文提出EMMA方法，通过环境扰动学习显式能量先验，其训练问题具有闭式解并在特定极限下等价于分数匹配，可直接用于逆成像问题的变分重建。 |
| [^186] | [From Performance to Decision: Evaluation, Not Architecture, Drives Virtual-Screening Conclusions](https://arxiv.org/abs/2612.17675) | 该研究在ChEMBL抗疟活性预测的严格结构划分下系统比较经典机器学习与深度学习模型，发现虚拟筛选的结论主要由评估方式（数据划分策略与评价指标）决定，而非模型架构本身。 |
| [^187] | [Benchmarking Neural Architectures and Conditioning Strategies for Virtual Analog Modeling of Guitar Overdrive Pedals](https://arxiv.org/abs/2612.17671) | 本文利用最大的公开数据集pOD-set，对吉他过载踏板参数化虚拟模拟建模中的各类神经架构和FiLM条件化机制进行了系统性基准测试，解决了该领域缺乏公平比较标准的问题。 |
| [^188] | [Putting Out-of-Distribution Detection into Clinical Practice: Safeguarding ADFICE_IT Fall Risk Predictions for Underrepresented Patients](https://arxiv.org/abs/2612.17669) | 该研究将基于自编码器的分布外检测方法落地于真实临床场景，用于识别老年门诊中与ADFICE_IT跌倒风险预测模型开发人群差异较大的代表性不足患者，并评估模型在这些患者上的可靠性，以支持更安全的临床决策。 |
| [^189] | [A Neural Network-based Framework for Non-convex Multistage Stochastic Optimization](https://arxiv.org/abs/2612.17666) | 本文提出MSNNP框架，通过离线训练各阶段神经网络来近似成本函数并将其作为约束嵌入阶段子问题，从而在不依赖凸性假设的情况下高效求解非凸多阶段随机优化问题。 |
| [^190] | [Label-Free Corrections for Embedding Routers and Decision Models](https://arxiv.org/abs/2612.17661) | 无标签校正方法（kNN平滑与T3A）可将嵌入路由器和决策模型的准确率提升6-8个百分点，增益随选项数量和路由器错误率增长，但平衡类校正（如Sinkhorn）在流量分布偏斜时会严重损害性能。 |
| [^191] | [SIS-NODE: A Physics-Informed Graph Neural ODE for Spatiotemporal Traffic Propagation](https://arxiv.org/abs/2612.17647) | 该论文提出SIS-NODE框架，创造性地将网络化SIS传染病模型适配为交通领域的路段级ODE物理约束，用以引导图神经ODE学习交通拥堵的时空传播动态，并在真实数据的短期和长期预测任务中超越了物理交通模型与物理信息神经ODE基线。 |
| [^192] | [Luxical 2.0: Upgraded Lexical-Dense Embeddings](https://arxiv.org/abs/2612.17639) | Luxical 2.0 从软件、架构和训练三个维度升级了可在商用 CPU 上运行的轻量级词法-稠密文本嵌入模型，发布了支持多语言的开放权重模型 Luxical-Two，并将端到端 CPU 吞吐量提升超过 60%。 |
| [^193] | [Hardware-Efficient Recurrent Neural Decoders for Surface Codes: Toward Real-Time FPGA Deployment](https://arxiv.org/abs/2612.17631) | 该研究提出了基于GRU的硬件高效神经网络译码器用于旋转表面码纠错，逻辑错误率比MWPM降低14.3-41.8%，并通过在X和Z译码器间共享循环层将参数量减少31-50%，为实现实时FPGA部署迈出了重要一步。 |
| [^194] | [Is Multi-View Always Better? PRISM-ECG:Evaluating Representations for ECG Classification](https://arxiv.org/abs/2612.17627) | PRISM-ECG在统一协议下系统评估了12种ECG多视角表示变换，发现经过任务特定视角选择的简单模型（如梯度提升和图神经网络）能以极少的参数量逼近甚至超越大型CNN，说明多视角的性能增益并非单纯来自视角多样性本身。 |
| [^195] | [Neural Networks for the Representation of Physical Systems: What Do They Learn?](https://arxiv.org/abs/2612.17617) | 本研究将功率半导体芯片的三维热传导问题精确简化为平板、线段和单节点模型，并把MLP、CNN、LSTM、Transformer和FNO等神经网络解释为FIR/IIR滤波器、学习模板和谱滤波器，揭示了输入窗口、记忆类型和空间耦合等架构选择如何决定网络能否表示底层物理，且同一物理任务下不同架构的误差可相差两个数量级。 |
| [^196] | [Population Gradient Equilibrium under Distribution Drift](https://arxiv.org/abs/2612.17612) | 该论文研究在分布漂移情形下如何在部署时实现总体梯度均衡，提出 GD 检查点采样与滚动批优化两种方法，并给出将期望部署梯度精确分解为端点项和失配项的有限时间恒等式。 |
| [^197] | [Factorizing Sequences for Generative Recommendation](https://arxiv.org/abs/2612.17611) | 提出PAIR框架，将交互序列因式分解——由“一起使用的物品对”塑造语义ID（PairCode分词器使共同使用的物品共享首个词元），由“物品出现的先后方向”对候选进行重排序——从而解决生成式推荐中可替代物品因共享SID前缀而导致推荐同质化、无法预测下一个购买物品的问题。 |
| [^198] | [CoMask: Collaborative Masking in Cluster-based Decentralized Learning](https://arxiv.org/abs/2612.17610) | 提出CoMask去中心化联邦学习框架，通过基于语义差异的客户端自主聚类与集群级协同剪枝掩码相结合，有效应对非独立同分布数据挑战，同时显著降低通信开销并保持模型精度。 |
| [^199] | [Emergence of Symbolic Proto-Language from Perception via Intrinsic Symmetry](https://arxiv.org/abs/2612.17606) | 该论文提出以内在物理对称性引导自监督学习，使神经网络在无标签条件下从视觉和音频感知中涌现出可泛化的离散符号结构及其关系（如加法运算和音阶关系）。 |
| [^200] | [Starved by Attention: Mitigating Silent Expert Death in Sparse MoEs via Transient Language-Modeling Auxiliary Loss](https://arxiv.org/abs/2612.17604) | 针对稀疏MoE预训练中早期专家层因学习信号衰减而“静默死亡”的问题，本文提出LLAL方法，在训练初期向第一个MoE层临时附加语言建模辅助损失，以不到0.4%的额外计算开销实现1.20倍计算效率提升并显著改善负载均衡。 |
| [^201] | [KnitDraft: A Benchmark of Expert Revisions for Learning Industrial Knitting-Machine Programming](https://arxiv.org/abs/2612.17594) | 该论文发布了首个记录工业针织机专家编程与修订过程的公开基准数据集KnitDraft，包含158个Stoll SINTRAL程序及其实测线圈密度，为学习工业针织机编程提供了宝贵的数据基础。 |
| [^202] | [The Agreement Trap in Human-AI Decision-Making](https://arxiv.org/abs/2612.17588) | 该论文揭示了两阶段人机选拔流程中的“一致性陷阱”：即使算法筛选器与人类专家各自都能准确预测候选人质量，二者之间的过度一致仍会使整体选拔质量劣于随机初筛，并通过解析模型刻画了区分利弊的临界一致性阈值。 |
| [^203] | [LENS: A Log-Evidence-Grounded Neuro-Symbolic Agent for Large-Scale Analytics over 5G Log Traces](https://arxiv.org/abs/2612.17584) | LENS是一种基于日志证据的神经符号智能体流水线，通过本体将运营商描述与5G日志中的底层实现事件相连接，使算力受限环境下的小型开源语言模型能够在本地对数百万行的5G日志追踪进行可靠的大规模分析。 |
| [^204] | [Lightweight Transformer Autoencoders Efficiently Compress 3D Molecular Structures](https://arxiv.org/abs/2612.17576) | 该论文受小型语言模型的启发，通过对开源LDM分子生成器中的自编码器进行参数与维度消融研究，证明轻量级Transformer自编码器能够高效压缩3D分子结构并保持生成性能。 |
| [^205] | [Mix Once, Learn Together: Budgeted Latent Mixing for One-Shot Federated Learning](https://arxiv.org/abs/2612.17569) | 提出FedLatMix框架，通过预算化潜在混合与置信度加权知识蒸馏，在无需生成器、公共代理数据或合成样本的情况下，仅用单轮通信实现领先的一次性联邦学习性能。 |
| [^206] | [Quantum vs. Pseudo-Random Number Generation in Randomized Machine Learning Algorithms: A Controlled Empirical Study](https://arxiv.org/abs/2612.17564) | 这项受控实证研究表明，量子随机数生成器与伪随机数生成器在随机化机器学习算法中的表现并无显著差异（22项比较中21项不显著），量子随机源在机器学习应用中并不比现代伪随机数生成器更具优势。 |
| [^207] | [Adaptive Target-Charging with Privacy Filters and Individual Accounting](https://arxiv.org/abs/2612.17559) | 该论文推广了目标充电技术（TCT），利用直接随机占优论证得到更紧的界，并结合可随时有效的保证与个体级隐私过滤器，首次实现了与隐私过滤器和个体级核算兼容的端到端TCT构造。 |
| [^208] | [Detecting memorization in jet generative models with neural scaling laws](https://arxiv.org/abs/2612.17524) | 本文提出了一种基于神经缩放定律的“拐点测试”方法来检测生成模型是否记忆了训练数据，并发现LHC喷流生成模型中基于GPT自回归架构的模型存在记忆化现象，而条件流匹配模型则没有。 |
| [^209] | [Geometry-Agnostic Atom Segmentation with Blob-Net](https://arxiv.org/abs/2612.17515) | Blob-Net通过在随机放置原子的模拟图像上训练，避免了编码晶体几何先验，从而在保持周期性晶格分割性能的同时，显著提升了模型对非周期性晶格和未知缺陷结构的泛化能力。 |
| [^210] | [Physics-Based Machine Learning: Lecture Notes](https://arxiv.org/abs/2612.17513) | 这套讲义以经典的加权残差法为统一框架来构建PINN和神经算子，把PINN理解为带神经试探空间的离散最小二乘法，从而将其对损失权重的敏感性、小残差与小误差之间的差距等已知困难追溯到经典最小二乘法的性质。 |
| [^211] | [Confound-Aware Phishing-Domain Detection on Certificate-Transparency Streams](https://arxiv.org/abs/2612.17509) | 该论文提出了面向证书透明度（CT）流的混淆因素感知钓鱼域名检测流水线，通过信息论方法量化并移除语料库构建偏差，发现朴素字符串分类器约三分之二的精度来自语料库混淆而非真实钓鱼信号，并据此构建了五信号多模态检测模型。 |
| [^212] | [Predicting Neural Network Accuracy from Early Training: Activation-Based Taylor Importance and Input Redundancy](https://arxiv.org/abs/2612.17505) | 该论文提出基于激活的泰勒重要性这一廉价内部测量方法，仅需前三个训练轮次即可与早期精度结合，显著提升对神经网络最终精度的预测能力（MAE降低23.7%-26.6%），且在不同预测器上均有效。 |
| [^213] | [GLSense: Continual WiFi Sensing under Activity and Domain Changes](https://arxiv.org/abs/2612.17504) | GLSense提出了一种持续WiFi感知框架，通过将域适应与活动扩展解耦，为每个域配备由冗余感知任务对齐投影和递归最小二乘分类器构成的专用解析专家，从而在活动与域变化同时发生的情况下实现新知识学习并避免灾难性遗忘。 |
| [^214] | [DAFEX: Direction-Aware Behavioral Filtering and Statistical Fingerprinting in Android System Call Analysis](https://arxiv.org/abs/2612.17498) | 该论文提出DAFEX统计过滤框架，利用熵、突发性等可解释统计特征以及方向感知百分位阈值与k-of-n投票机制，剔除数据集中表现出恶意行为特征的良性安卓应用，从而提升基于系统调用行为的恶意软件检测系统的可靠性与可信度。 |
| [^215] | [MetaEnv: Scaling World Complexity in Tool Environment Synthesis](https://arxiv.org/abs/2612.17495) | MetaEnv通过元智能体推断API文档中隐含的状态与规则，并为每个服务设计定制的LLM子智能体流水线，成功合成了779个状态规模与现有最大环境相当、规则数量达3.6倍的高复杂性工具环境。 |
| [^216] | [Learning from Modular Bits with an Application to Post-Quantum Encryption](https://arxiv.org/abs/2612.17488) | 本文证明了“从模数比特中学习”问题在最坏情况下是 NP-难的，即任何能以不可忽略概率求解该问题的随机多项式时间算法都将意味着 NP=RP，并以此为基础探讨了其与后量子加密的关联。 |
| [^217] | [On-Device Adaptation of Whisper to East African Accented English for an Offline Personal Assistant](https://arxiv.org/abs/2612.17480) | 该论文提出一种两阶段适配方案，先让轻量级 Whisper 模型适应东非口音英语、再在手机端为个人用户进行 LoRA 个性化适配，在大幅降低口音英语词错误率的同时，通过将更新减半避免了标准英语性能的遗忘。 |
| [^218] | [SynthDocQA: Infinite Ground Truth for File-Grounded Enterprise LLM Evaluation](https://arxiv.org/abs/2612.17476) | 本文提出SynthDocQA——一个可复现的合成基准生成流水线，通过将文档分解为五个独立轴的中间表示以及从20万余页真实企业文档提炼的版式模板，即时生成企业风格的PDF问答基准，从根本上解决静态基准被记忆、泄露和过拟合的问题。 |
| [^219] | [Reasoning and learning about injected concepts in language models](https://arxiv.org/abs/2612.17471) | 该论文通过报告注入幅度、判断注入所在层级、以及按检测到的特定注入概念条件化输出这三类任务，系统考察了上下文示例能否提升语言模型对“注入概念”（导向向量）的推理与学习能力。 |
| [^220] | [DSALT: Sparse Attention with Adaptive Windows and Content-Selected Landmarks](https://arxiv.org/abs/2612.17467) | 提出DSALT动态稀疏注意力方法，让每个词元通过自行预测大小的局部窗口和基于范数评分选出的地标词元来计算注意力，将每词元成本从O(Ld)降至O((w+k)d)，同时保持每层注意力矩阵的Dobrushin系数ρ≥0.955，有效缓解稠密注意力导致的表示向平均值收缩问题。 |
| [^221] | [LightSpec: Resilient Speculative Decoding for Scalable LLM Serving via Dynamic Scheduling](https://arxiv.org/abs/2612.17465) | LightSpec是一个无需训练的动态投机解码框架，通过将其建模为闭环在线调度问题，利用运行时感知的价值模型和“先预算后填充”调度器，持续平衡投机进度与起草、验证成本，从而实现可弹性扩展的大语言模型服务。 |
| [^222] | [MaLaCo: Masked Latent Completion for Efficient Generative Recommendation](https://arxiv.org/abs/2612.17464) | MaLaCo将掩码扩散式生成推荐的检索过程分解为一次双向历史补全加小型自回归头的束搜索生成，在实现高达24.9倍推理加速的同时，在k≥10的所有召回率截断点上全面超越基线LLaDA-Rec。 |
| [^223] | [When Should Agents Build Reusable Tools?](https://arxiv.org/abs/2612.17463) | 提出需求敏感获取（DSA）控制器，通过结合任务复现估计与成功不确定性来决定智能体何时构建新工具而非修补或复用，推导出有限时段最优策略，并在API迁移基准上将建模代价降低6.7%。 |
| [^224] | [Physics-Informed Inference of Ideological Distribution Dynamics in U.S. Legislatures](https://arxiv.org/abs/2612.17459) | 该论文提出了一个基于物理信息的反演框架，将立法者意识形态分布建模为由非线性非局部Fokker-Planck方程支配的概率密度，从唱名投票数据中推断包含吸引-排斥相互作用的分布演化动力学。 |
| [^225] | [A Differentiable Ising Module for Hybrid Quantum-Classical Neural Networks](https://arxiv.org/abs/2612.17457) | 该论文提出了一个可微分伊辛模块，将伊辛能量最小化转化为与PyTorch自动微分兼容的可复用深度学习组件，并在此基础上构建了伊辛网络，为混合量子-经典神经网络提供了新的基础构建模块。 |
| [^226] | [Classifying and Explaining Treatment Access for Children with Visual Disability in India: A Machine Learning and Fairness Auditing Study](https://arxiv.org/abs/2612.17455) | 本研究运用机器学习与公平性审计方法分析印度视障儿童的治疗可及性，发现先天残疾状况和性别是最强预测因素，且家庭财富对女孩接受治疗的影响远大于男孩，揭示了显著的性别不平等。 |
| [^227] | [Automatic Rule Generation for Network Intent Assurance Using Decision Trees](https://arxiv.org/abs/2612.17432) | 本文提出束决策树（BDT）这一新型可解释AI模型，通过在每层保留top-k分裂生成多种互补的解释规则，可在几秒内从原始数据产出人类可读的网络事件解释规则，助力网络意图保障并显著缩短平均修复时间。 |
| [^228] | [Capacity-Aware Residential Incentive-Based Demand Response through Appliance-Level Load Coordination](https://arxiv.org/abs/2612.17430) | 本文提出一种容量感知需求响应框架，利用双深度Q网络设定家庭级每小时激励并协调电器级负荷削减与转移，显著降低容量超限小时数（43.50%-56.12%）、累计超额能量（74.48%-78.99%）及日均峰值需求（约25%-26%）。 |
| [^229] | [CardioClock: Phase-equivalent native-time modeling of asynchronous cardiac signals](https://arxiv.org/abs/2612.17429) | 提出CardioClock连续时间模型，将ECG与PPG时间戳映射到统一的心脏相位坐标，通过非负状态相关延迟场和相位周期、时间扭曲等变性约束，实现对采样率不匹配、时钟漂移和时间形变的鲁棒建模，无需统一重采样。 |
| [^230] | [Attention-based Multi-Anchor Direct-Path Detection for Robust TDoA Localization](https://arxiv.org/abs/2612.17427) | 该论文提出一种基于注意力机制的神经网络，通过联合处理多锚点的信道脉冲响应矩阵来预测直射径位置分布与可见性评分，从而在不需硬性排除非视距锚点的情况下实现鲁棒的TDoA室内定位。 |
| [^231] | [A Machine Learning Post-processor to Mitigate Displacement Errors in Ensemble Quantitative Precipitation Forecasts](https://arxiv.org/abs/2612.17418) | 该研究利用基于对象诊断评估（MODE）的降水对象数据和近风暴环境参数构建机器学习后处理器，有效减少集合定量降水预报中的降水空间位移误差。 |
| [^232] | [The Fabric of Opinion: How Interdependent Attitudes Constrain Worldviews, Predict Behavior, and Evolve Over Time](https://arxiv.org/abs/2612.17401) | 该研究提出一种无需预先假设观点关联的方法，从五十年大规模调查数据中估计出观点间完整的相互依赖网络，该网络既能用20%的回答重构80%的态度，又能以最高91%的AUC预测投票行为，并揭示经济衰退先于观点碎片化的演变规律。 |
| [^233] | [Modelling Systemic Effects of Detecting and Reclassifying Under-Triaged Patients in a Pediatric Emergency Department](https://arxiv.org/abs/2612.17400) | 该研究利用梯度提升树模型预测儿科急诊科中最初被分诊为非紧急患者的危及生命恶化风险，并创新性地提出离散事件建模框架来模拟重新分类患者对急诊科整体医疗资源竞争与救治延误的系统性权衡影响。 |
| [^234] | [A Qualitative Study of Ethical Practices in Production Machine Learning Systems](https://arxiv.org/abs/2612.17391) | 本研究通过问卷调查与访谈相结合的混合方法，实证考察了行业从业者在机器学习系统部署及其生命周期中识别与缓解伦理问题的实践，揭示了组织层面伦理意识与行动的不一致，并指出监管的必要性。 |
| [^235] | [Evaluation Choices Account for the Reported Edge of an LLM Trading Pipeline](https://arxiv.org/abs/2612.17389) | 论文通过逐一改变评估选择发现，LLM交易流水线所报告的预测优势主要来自平滑化标签等评估方法的设定，而非模型本身的预测能力。 |
| [^236] | [Diagnosis of ITSC Faults in Stator Windings of Controlled PMSM: Entropy-Based Feature Extraction and MLP Classifier](https://arxiv.org/abs/2612.17387) | 该论文提出利用香农熵从不同转速、负载和故障严重程度下的定子电流信号中提取判别特征，并结合多层感知机分类器，实现永磁同步电机匝间短路故障的可靠诊断，平均准确率达92.8%。 |
| [^237] | [A Multi-Axis Out-of-Distribution Benchmark for Protein Understanding Tasks](https://arxiv.org/abs/2612.17382) | 该论文提出了POOR基准测试，涵盖10个蛋白质任务，通过24-28个分布外场景标志从序列/进化、结构和功能三个维度系统评估蛋白质理解模型的分布外鲁棒性。 |
| [^238] | [Inverse Student Simulation for Validating Structured Student-State Representations](https://arxiv.org/abs/2612.17374) | 本文提出逆向学生模拟（ISS）框架，用于检验结构化学生状态标签是否因学生而异、能否从对话中恢复、以及是否真正被学生模拟器使用，并在394段MathDial对话上验证了该方法。 |
| [^239] | [PPAGE: A Predator-Prey Gridworld as an Undergraduate On-Ramp to Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.17371) | PPAGE是一个专为本科生设计的开源捕食者-猎物网格世界环境，通过强制扩展契约（两方法接口、受保护的物理核心与类型化插件）降低参与多智能体强化学习研究所需的准备门槛。 |
| [^240] | [Beyond performance: selecting fit-for-purpose large language models for materials research](https://arxiv.org/abs/2612.17370) | 提出COSTA成本感知科学任务评估框架，联合衡量大语言模型的科学性能、响应有效性、可重复性与实际推理成本，并揭示LLM并非在所有材料科学任务中都是最佳选择。 |
| [^241] | [Walking the Hypercube: Unbiased Quantum Partition Functions Without the Matrix](https://arxiv.org/abs/2612.17359) | 该论文提出了一种结合图随机特征与Hutchinson随机迹估计器的无偏随机估计方法，仅通过局部随机游走即可计算量子自旋哈密顿量的配分函数及 tr(f(H))，完全避免矩阵显式化，且每步计算成本仅为 O(n+d)，与希尔伯特空间维度无关。 |
| [^242] | [Beyond Behavioral Similarity: DecisionCentered Evaluation of Student Simulation](https://arxiv.org/abs/2612.17355) | 本文提出“以决策为中心的有效性”评估框架，通过检验学生模拟是否保留支持分配、活动选择等学生层面的关键决策（而非仅比较行为相似性），发现九种模拟方法在27个实验设置中均表现不佳，即使最佳方法也几乎无法复现真实学生决策。 |
| [^243] | [An Empirical Study of Intersectional Fairness and Bias Mitigation in Job Recommendation Systems](https://arxiv.org/abs/2612.17352) | 本文通过实证研究揭示了基于Transformer的职位推荐系统中的关键发现——即使模型对单一受保护属性（如性别或种族）表现公平，在性别、种族、年龄等多属性交叉的人口群体上仍可能出现显著偏见，并对多种偏见缓解策略进行了对比评估。 |
| [^244] | [CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies](https://arxiv.org/abs/2612.16912) | CodeScaff框架将智能体编写的程序作为强化学习的临时脚手架，通过教师-学生学习将脆弱的程序转化为鲁棒的视觉运动策略，在模拟任务中成功率从21.9%提升至95.9%，并能零样本部署到真实移动双臂机器人上完成多种精细操作任务。 |
| [^245] | [SAFE-GAD: Camouflage-Aware Graph Anomaly Detection with Spatial-Spectral Representation Learning and Frequency-Gated Scoring](https://arxiv.org/abs/2612.16459) | 该论文提出SAFE-GAD框架，通过空间-频谱去偏表示学习捕获社区语义与局部异质性，并结合频率门控评分机制，有效抵御异常节点的伪装行为，实现更可靠的图异常检测。 |
| [^246] | [Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed](https://arxiv.org/abs/2612.16362) | 研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。 |
| [^247] | [ForceEdit: Scaling Multi-Turn Image Editing to 1,000 Turns](https://arxiv.org/abs/2612.16323) | ForceEdit通过算子层面的去偏自强制（DSF）训练与状态层面的恒定内存锚点混合（PAB）机制，分别解决多轮编辑中的误差累积与状态传输冲突，将多轮图像编辑稳定扩展至1,000轮而不发生场景崩溃。 |
| [^248] | [Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening](https://arxiv.org/abs/2612.15599) | 该研究将40篇生成式AI简历筛选偏见审计论文的评估设计分解为46个设计维度，并通过762次反事实评估证明，看似细微的评估设计选择差异会显著改变研究结论，表明AI偏见评估的结果在很大程度上是研究者设计选择的产物。 |
| [^249] | [Heterogeneous Dose-Response Surface Estimation via Blockwise Decomposition under Limited Overlap](https://arxiv.org/abs/2612.15032) | 本文提出基于低维处理子集的分块投影因果曲面方法，实现对全局异质剂量-反应曲面的精确分解，从而克服有限重叠下高维曲面估计困难与部分区域不可识别的问题。 |
| [^250] | [SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation](https://arxiv.org/abs/2612.14607) | 提出独立纯CUDA渲染引擎SpatialRT，将物理仿真与视觉渲染完全解耦，实现照片级真实感具身仿真超过200倍的加速，并配套发布连通街道、空域与室内空间的城市规模交互式世界SpatialWorld。 |
| [^251] | [What Does a Frozen Encoder Cost? A Paired, In-Domain Test of Language Adaptation on Child Head-Camera Video](https://arxiv.org/abs/2612.14144) | 该研究通过配对域内实验发现，对冻结的儿童训练视觉编码器进行LoRA语言适配可在新视频和新儿童上带来约6-7分的稳定提升，揭示了以往编码器比较中“冻结”做法所隐藏的性能代价。 |
| [^252] | [RAEM: Retrieval-Aware Episodic Memory with Hindsight Credit Assignment for Long-Horizon Robotic Manipulation](https://arxiv.org/abs/2612.12668) | 该论文提出RAEM框架，通过轻量级语义索引按含义而非时间顺序整合与检索关键帧，并将关键帧的写入和释放决策建模为强化学习动作，利用事后奖励进行信用分配，从而提升长时程机器人操作中情景记忆的有效性。 |
| [^253] | [A Small-Model Approach to Zero-Shot Perturbation Response Prediction](https://arxiv.org/abs/2612.12026) | 该论文提出一种紧凑的小模型方法，在组合式零样本基因扰动响应预测任务中，无需大规模生成模型即取得七项评估指标上的最佳平均排名（8.43），超越了已发表的大型生成模型。 |
| [^254] | [A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning](https://arxiv.org/abs/2612.11873) | 该综述提出“先具体化后投影”的统一框架，系统梳理并整合了深度强化学习中基于期望最大化的策略优化方法，涵盖连续控制、离线RL、大语言模型对齐、扩散模型等多个前沿领域。 |
| [^255] | [From Raw Text to Universal Dependencies Revisited: Monolingual Versus Mmultilingual Models Using Parameter-Efficient Training](https://arxiv.org/abs/2612.10975) | 本文将参数高效的适配器微调与DeBERTa-v3-large结合，构建了从原始文本到通用依存关系标注的端到端流水线，在单语任务上取得强劲准确率，并探索了全自动跨语言标注的可能性。 |
| [^256] | [Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images, and Proteins](https://arxiv.org/abs/2612.07252) | 论文揭示似然分数会将样本质量与局部状态的熵（可及体积）混淆，并提出一种可解释为逐点自由能的熵校正似然评分，从而在图像、文本和蛋白质数据集上的多种生成模型中更可靠地选出高质量样本。 |
| [^257] | [Nacra: Toward Large-Scale, Open-Source Infrastructure for Agent Evaluation and RL Environments](https://arxiv.org/abs/2612.06559) | Nacra 是一个轻量级开源控制平面，通过仅追加的哈希链式事件日志将大规模智能体评估与强化学习 rollout 生成从 GPU 推理和训练中解耦，并以统一的权限控制和人工审批机制同时服务人类操作员与 AI 编码智能体。 |
| [^258] | [Penumbra: Physics-Constrained Retrieval of XCO2 from OCO-2 Spectra Beyond the Cloud Screen](https://arxiv.org/abs/2611.40546) | Penumbra是一种物理约束的神经反演方法，利用单一网络将OCO-2的XCO2反演扩展到被云筛选剔除的探测点，在独立测试数据上达到与运行产品相当的精度。 |
| [^259] | [The Right Solver at the Right Time: Amortised Nash Equilibrium Computation](https://arxiv.org/abs/2611.38333) | 该论文提出一个包含冻结行为表示、控制器感知等变初始化器和状态依赖控制器的三层摊销式纳什均衡计算框架，能够根据博弈类型和优化进程动态选择最合适的求解器，突破传统静态求解器选择的局限。 |
| [^260] | [RTAQ: Reasoning Termination Aware Quantization for Mixture of Experts Architectures](https://arxiv.org/abs/2611.37751) | 论文发现约2比特量化的推理模型崩溃主要源于无法终止推理而非知识丢失，并提出RTAQ方法，通过识别并保护负责思考终止决策的约2%关键路由专家，显著提升低比特量化MoE推理模型的长程推理能力。 |
| [^261] | [Measurement-Triggered Channel Memories for Irregularly Sampled Clinical and Wearable Time Series](https://arxiv.org/abs/2611.36001) | 提出一种将不规则采样时间序列视为测量事件序列的小型模型，通过每通道专属记忆槽（保存精确运行统计与衰减值）、通道内单位阈值比较以及随实际时间间隔驱动的共享时间状态，以仅约6.3万参数在P19脓毒症基准上取得已发表最高AUPRC（63.9）。 |
| [^262] | [Anchoring VAE Fine-Tuning to Its Latent Diffusion Prior](https://arxiv.org/abs/2611.31651) | 提出扩散先验锚定（DPA）正则化方法，在VAE微调时通过分数蒸馏将潜变量引导至预训练扩散模型能准确去噪的高密度流形，在多个模型和任务上将预测误差降低4.0%至7.5%。 |
| [^263] | [GC-MoE K3: A Green-Context Role Graph for Latent Mixture-of-Experts Decode](https://arxiv.org/abs/2611.30542) | GC-MoE K3 将 Kimi K3 的潜在混合专家前馈解码全过程调度为跨越两个绿色上下文的单个 CUDA 图，通过五个基础角色实现路由、分发、共享专家计算与收尾工作的重叠执行，从而加速数据中心 Blackwell GPU 上的 MoE 推理。 |
| [^264] | [Full Rank and Stable Sampling of $\tanh$ Networks](https://arxiv.org/abs/2611.25867) | 本文刻画了 tanh 网络中实现映射微分为满秩的参数集（与正则参数一致），并证明几乎任意 2P+1 个采样点即可保证一致范数 Lipschitz 稳定采样、参数可识别性（允许隐藏神经元置换与符号变化），以及投影梯度下降与投影 Gauss–Newton 方法的局部收敛。 |
| [^265] | [Heave-Ho: Decentralized Long-Horizon Multi-Humanoid Collaboration](https://arxiv.org/abs/2611.22275) | 该论文提出Heave-Ho去中心化框架，通过多智能体后训练实现物理耦合的人形机器人协调控制，结合视觉-语言规划器与基于语音的领导者-跟随者机制，在无需网络通信的情况下实现最多十台（含异构）人形机器人的长时程协作移动操作。 |
| [^266] | [Spectral Landmarks: Alignment of Landmark Kernel Translates with the Leading Eigenfunctions of a Kernel Operator](https://arxiv.org/abs/2611.20336) | 该论文提出一种基于 Hilbert-Schmidt 算子偏差的谱对齐准则来选择地标点，使核平移空间逼近正定核的主特征子空间，并证明最优地标配置是特征函数采样矩阵为缩放等距映射的均匀分布点集，且在齐性空间上等价于最小等权求积规则。 |
| [^267] | [Rectified Looped Transformer](https://arxiv.org/abs/2611.16265) | 提出整流循环Transformer（RLT），通过受流模型启发的插值调度重新设计循环间反馈，在理论上保证隐藏状态幅度有界并降低扰动放大，从而提升参数高效的语言建模能力。 |
| [^268] | [Do sEMG Foundation Models Improve Cross-Subject Generalisation?](https://arxiv.org/abs/2611.08199) | 本研究通过系统评估发现，sEMG基础模型的预训练优势仅在会话内评估中显著，在跨受试者泛化场景下基本消失，且在小规模受试者数据集上经典机器学习基线可匹敌甚至超越基础模型。 |
| [^269] | [Do Language Models Know Which Constraints Belong Together?](https://arxiv.org/abs/2611.05726) | 该论文证明，在 Dantzig-Wolfe 重构中寻找只有组合起来才能改进边界的约束族隐藏组合需要 k^w 次评估，而一个遗漏 e 个成员的分组预测可将成本降至 Θ(k^e)，因此预测节省的评估次数直接度量了预测器（如语言模型）对约束分组知识的掌握程度。 |
| [^270] | [GC-MoE: Overlapping Expert-Parallel Token Dispatch with FP8/FP4 Grouped GEMM via Disjoint Execution Partitions](https://arxiv.org/abs/2611.04222) | GC-MoE通过将专家并行的令牌分发与FP8/FP4分组GEMM计算分配到不相交的执行分区来实现重叠执行，在八rank评估中相比Mega MoE在所有36个测量的解码配置下均降低了MoE层延迟。 |
| [^271] | [How Do Small Coding Agents Use Code Graphs and Embeddings?](https://arxiv.org/abs/2610.33958) | 研究发现，代码图与嵌入搜索等结构化工具对小型编码智能体的帮助最大——在 1.7B-4B 参数规模可带来 17-21 个百分点的定位准确率提升，但收益随模型规模增大而递减，从而修正了“工具可以补足模型对仓库结构理解”的普遍假设。 |
| [^272] | [One-Layer Transformers Provably Learn In-Context K-Nearest Neighbor Prediction with Chain-of-Thought](https://arxiv.org/abs/2610.16798) | 本文从理论上证明单层Transformer可通过思维链训练可证明地学会上下文中的K近邻预测，突破了softmax注意力难以直接关注多个近邻的固有局限。 |
| [^273] | [KALEIDO: Input-Space Adaptation of a Vision Model for Time-Series Forecasting Through Gated Fold Geometries](https://arxiv.org/abs/2610.04786) | KALEIDO通过检测序列周期并以多种折叠几何方式渲染序列，结合仅在验证集上拟合的逐位置门控融合图像修复结果，仅训练0.05%的参数就使视觉模型的时间序列预测在LTSF上相比零样本基线降低了13%的MSE |
| [^274] | [Trident: Unifying Guarded Dispatch and Host Execution for PyTorch Triton Workloads](https://arxiv.org/abs/2609.37241) | Trident 通过引入特化缓存模块（SCM），将守卫分发、参数与环境准备以及主机执行统一编译为单个可执行模块，从而消除了 PyTorch 中 Triton 内核在特化缓存命中路径上的反复主机侧开销。 |
| [^275] | [Kafila: Serving Large Language Models on a Trusted Set of Heterogeneous Commodity Machines](https://arxiv.org/abs/2609.34045) | Kafila提出了一种面向可信异构设备集合的大模型推理系统，通过可在NAT后免配置组建流水线的会话协议，以及基于网络实测自动决定模型划分与推测解码策略的规划器，来最大化端用户吞吐量。 |
| [^276] | [CalibHyper: Chance-Corrected Relational Hypergraphs for Few-Shot Molecular Property Prediction](https://arxiv.org/abs/2609.33342) | CalibHyper提出了一种基于联合标签分布的机会校正关系超图方法，通过估计性质间依赖的残差来自适应选择辅助性质并确定超边消息的符号与权重，从而在1-shot和10-shot设置下显著提升小样本分子性质预测的性能。 |
| [^277] | [Open Vocabulary Domain Unlearning](https://arxiv.org/abs/2609.31356) | 该论文指出现有近似域遗忘方法因封闭词汇假设仅对已见类别过拟合而无法真正擦除域信息，进而提出类别无关的开放词汇域遗忘协议，要求模型对未见类别也无法识别目标风格域。 |
| [^278] | [LipSSM: Structurally Lipschitz-Bounded Cascaded State-Space Model via Metric Transfer between Consecutive SSM Layers](https://arxiv.org/abs/2609.30973) | 本文提出LipSSM，通过在相邻状态空间模型（SSM）层之间进行度量迁移，将LipKernel的跨层信息传递思想扩展到级联状态空间模型，相比传统逐层构造方法获得更紧凑的整体Lipschitz界，从而在保证鲁棒性的同时提升模型的表达能力。 |
| [^279] | [Online Task Adaptation via Self-Organisation](https://arxiv.org/abs/2609.29281) | 本文提出一种基于神经细胞自动机的元学习自组织方法，通过局部记忆更新和delta规则，在适应阶段完全无需梯度即可实现在线任务适应。 |
| [^280] | [Efficient Bayes-Adaptive Reinforcement Learning with Temporal Logic Specifications](https://arxiv.org/abs/2609.20954) | 该论文提出一种将LTL任务的LDBA表示与环境的BAMDP表示同步的端到端模型强化学习算法，并结合BAMCP实现近似贝叶斯最优策略合成，在属性满足性和样本效率上优于传统非贝叶斯方法。 |
| [^281] | [Fast-varying Natural Frequencies and Damping Ratio Identification for Linear Time-Varying System](https://arxiv.org/abs/2609.20138) | 该论文提出了一种将长短期记忆网络与扩展卡尔曼滤波器相结合的物理增强机器学习方法，用于辨识线性时变系统在风浪载荷下快变固有频率与阻尼比，并通过海上风力机仿真数据验证了其有效性。 |
| [^282] | [Efficient Vision-Language-Action Management and Serving for Robot Factories](https://arxiv.org/abs/2609.12075) | 提出了首个面向多机器人、多模型请求的VLA服务与管理系统Robion，解决了现有服务系统在SLO约束下无法支持多GPU服务器上多请求多模型执行、且不适用于VLA模型毫秒级阶段的问题。 |
| [^283] | [Polis: 3D Self-Supervision at City Scale](https://arxiv.org/abs/2608.29426) | Polis是首个将SIGReg目标应用于原生点云编码器的城市尺度3D自监督学习方法，通过几何匹配的余弦不变性、防坍缩项和保持重力方向的视图采样，在十四个城市与建筑规模基准上表现出色。 |
| [^284] | [Packora: Systematic Design for Generative Molecular Crystal Structure Prediction](https://arxiv.org/abs/2608.26962) | Packora提出了一种基于流的生成式模型，系统化设计并联合预测原子坐标和晶格，支持多组分和有机金属晶体，并通过分离评估生成与排序来优化分子晶体结构预测性能。 |
| [^285] | [Mitigating LLM sycophancy with RL-based fine-tuning: Bayesian Truth Serum approach](https://arxiv.org/abs/2608.25267) | 本文提出利用贝叶斯真相血清（BTS）作为GRPO奖励，无需标签即可微调LLM，以抑制谄媚行为并提升诚实性，理论上证明该奖励偏好诚实回答。 |
| [^286] | [An Irreducible Quantum Advantage in Aligning World Models with Reality](https://arxiv.org/abs/2608.19779) | 本文证明即使真实世界是经典的，经典世界模型也无法完美对齐代理策略，而量子模型可能提供不可约的优势。 |
| [^287] | [Sharper Regret Bounds for Time-Varying Gaussian Process Bandits with Constant Exploration](https://arxiv.org/abs/2608.18863) | 本文提出在时变高斯过程强盗问题中，通过每轮局部置信事件，使用恒定探索参数的GP-UCB算法即可获得更紧的遗憾界，无需随时间增长探索参数。 |
| [^288] | [GALA: Generation-Aware Cross-Modal Alignment for Text-to-Time-Series Synthesis](https://arxiv.org/abs/2608.13741) | GALA通过两阶段方法，将文本编码器与时间序列模型对齐到共享嵌入空间并优化生成损失，显著提升了文本到时间序列合成的性能。 |
| [^289] | [On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems](https://arxiv.org/abs/2607.28080) | 该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。 |
| [^290] | [ContactFlow: A video action conditioning that transfers across embodiments](https://arxiv.org/abs/2607.26579) | ContactFlow提出了一种基于3D接触点时空轨迹的与本体无关的动作表示，使视频世界模型仅通过人类和仿真数据训练即可零样本迁移到未见过的机器人上。 |
| [^291] | [A Negative-Control Protocol for Clinical EEG Foundation-Model Benchmarks: Dataset Identity and External-Cohort Stress Testing](https://arxiv.org/abs/2607.24519) | 该论文提出了一种阴性对照协议，证明脑电图基础模型的性能提升可能源于数据集身份识别而非实际泛化能力，并通过外部队列压力测试验证了这一现象。 |
| [^292] | [Trajectory-Regularized Stochastic Optimal Control via KL Divergence](https://arxiv.org/abs/2607.22201) | 该论文提出轨迹正则化随机最优控制（TRSOC），通过在标准随机最优控制中加入受控与参考轨迹分布间的KL散度正则项，并借助Girsanov定理将其化为二次漂移失配惩罚，在保持动态规划结构的同时推导出HJB方程与最优策略，并在LQ情形下获得闭式解。 |
| [^293] | [MotifRole-Diff: Risk-Optimal Role-Aware Corruption for Masked Molecular Graph Diffusion](https://arxiv.org/abs/2607.21634) | 该论文提出MotifRole-Diff，通过依据各分子图token角色的去噪难度与图级扰动影响，将固定掩码预算进行风险最优分配的角色感知腐蚀策略，改进掩码分子图扩散模型的生成效果。 |
| [^294] | [Volatility-Aware Extreme Event Detection in High-Frequency Cryptocurrency Markets: A Leakage-Free Evaluation](https://arxiv.org/abs/2607.17555) | 该论文揭示了一种流行的波动率感知极端事件标注目标存在严重信息泄漏——81-85%的正标签在预测时即已确定，仅按当前波动率排序即可超越XGBoost——并将任务重新表述为无泄漏的未来20分钟高已实现波动率检测。 |
| [^295] | [Theorem-Proving Agent over Abstract Syntax Tree](https://arxiv.org/abs/2607.16372) | 该论文提出将 LLM 证明智能体从源文本层面迁移到抽象语法树（AST）上，让模型以 JSON 形式生成 Minilang 的 AST 表示，从而同时降低 token 消耗与 API 成本，并使因太新而未被纳入训练语料的 Minilang 证明语言得以应用。 |
| [^296] | [When Model Merging Rivals Joint Multi-Task Reinforcement Learning: A Task-Vector Geometry Analysis](https://arxiv.org/abs/2607.16062) | 该研究首次在强化学习场景中将模型合并与真正的联合多任务训练基线进行对比，发现合并后的Qwen3-8B专家模型在AppWorld基准上与联合训练模型性能相当且各合并方法间无统计差异，其原因是专家模型的任务向量近乎正交。 |
| [^297] | [Dynamic-in-Few-Step: Unifying Dynamic Computation and Few-Step Distillation for Efficient Video Generation](https://arxiv.org/abs/2607.06631) | 该论文提出一种训练后加速框架，将动态结构稀疏化直接融入少步蒸馏过程，联合优化去噪步骤与结构化模型稀疏性，把预训练视频扩散模型转化为紧凑的、按去噪步骤定制的模型混合体（MoM），从而在保证生成质量的同时大幅降低视频生成的计算成本。 |
| [^298] | [CaSPECT: Causal Graph-Informed Subgroup Discovery via Directed Spectral Clustering](https://arxiv.org/abs/2607.03364) | CaSPECT 提出了一种由因果结构驱动的谱聚类框架，通过自助稳定的 PC 算法、方向验证得分和后门效应加权构建有向因果图，并利用 Chung 有向拉普拉斯谱基对数据进行嵌入，实现因果图引导的降维与子群发现。 |
| [^299] | [Rethinking Neural Nonlinearity as Gating](https://arxiv.org/abs/2607.03148) | 本文提出“阈值门控”作为通用非线性原语，证明ReLU、GELU、Sigmoid、softmax等常见激活函数均可视为其特例，从而实现预训练网络无需重训的无损转换，并可在从头训练时提升模型压缩效果。 |
| [^300] | [QuantFlow: A Compact Time-Series Foundation Model with Bidirectional Mamba and Federated Learning](https://arxiv.org/abs/2607.02632) | QuantFlow是一种结合双向Mamba状态空间建模与样本加权联邦优化的紧凑型时间序列基础模型，能够在不集中原始数据的前提下实现高精度预测与零样本跨域迁移，在13个真实数据集上取得了优异表现。 |
| [^301] | [MosaicKV: Serving Long-Context LLMs with Dynamic Two-D KV Cache Compression](https://arxiv.org/abs/2607.00760) | MosaicKV提出了一种动态二维KV缓存压缩方法，将逐向量通道选择与依赖查询的token选择相结合，并针对不同缓存段自适应调整稀疏策略，在保持精度的同时大幅节省内存，从而加速长上下文LLM推理。 |
| [^302] | [Active Quantum Kernel Acquisition for Gaussian Process Regression](https://arxiv.org/abs/2606.28833) | 该论文提出AQKA-GP方法，通过推导闭式配对级敏感度并采用两阶段自适应测量次数分配策略（均匀估计+奈曼规则），在量子核高斯过程回归中将测试误差降低6%至14%。 |
| [^303] | [Graph Dimensionality Reduction for Contextual Bandits: Structure-Specific Regret Bounds under Approximate Smoothness and Noisy Eigenspaces](https://arxiv.org/abs/2606.27917) | 提出GraphDR-LinUCB算法，通过将节点投影到低频拉普拉斯特征空间进行图降维并运行线性UCB，在奖励仅近似平滑且特征空间含噪的条件下给出了区分动作回归偏差与候选集残差变化的结构特定遗憾界，并在有利几何条件下恢复Õ(k√T)的最优速率。 |
| [^304] | [Support-Constrained RL Enables Real-World Policy Improvement without Real-World Experience](https://arxiv.org/abs/2606.27475) | 提出SCORE框架，通过将仿真中的强化学习约束在真实数据预训练的生成策略支持范围内，无需昂贵的真实世界训练即可安全地改进真实机器人策略。 |
| [^305] | [Accelerated sampling using SamAdams variable timesteps and position-adaptive Langevin dynamics](https://arxiv.org/abs/2606.26881) | 本文提出了一种结合自适应步长和方向性摩擦的加速朗之万采样方法，在保持采样精度的同时显著提高计算效率。 |
| [^306] | [A Differentiable Atari VCS: A Complex, Fully Known Mechanism for Explainable AI](https://arxiv.org/abs/2606.22447) | 该论文构建了两个与原版模拟器比特级完全一致的可微分Atari 2600模拟器，发现SOFT-STE梯度方法虽然精确率高（约92%）但召回率极低（仅1.9%-3.0%），而基于路径锁定轨迹的精确差分方法可将召回率大幅提升至59.5%-64.7%。 |
| [^307] | [Variational Consensus Monte Carlo for Bayesian Mixture](https://arxiv.org/abs/2606.19643) | 该论文提出将变分共识蒙特卡洛方法扩展至过度拟合的贝叶斯混合模型，在联邦学习环境下自动推断簇数量和所有模型参数，从而在医疗数据无法跨节点共享的隐私约束下实现分布式贝叶斯后验推断。 |
| [^308] | [Smoothness-Based Derandomization of PAC-Bayes Bounds](https://arxiv.org/abs/2606.19105) | 该论文提出了针对平滑损失函数的PAC-Bayes去随机化框架，通过Jensen间隙类的Rademacher复杂度精确量化了从Gibbs预测器到后验均值确定性预测器的泛化代价，得到了以参数雅可比和海森矩阵刻画平坦性的确定性预测器泛化界，并据此设计了实用的正则化器。 |
| [^309] | [Leveraging Energy Features for Surface Classification with Deep Learning: A Comparative Analysis Across Three Independent Datasets](https://arxiv.org/abs/2606.18698) | 本研究证明能量衍生特征可有效用于移动机器人表面分类，在三个独立公开数据集上，经自动调优的深度学习模型（以卷积神经网络表现最佳）取得了超越先前报告的准确率。 |
| [^310] | [Scalable and Interpretable Representation Alignment with Ordinal Similarity](https://arxiv.org/abs/2606.16379) | 该论文提出基于序数一致性的三元组（TSI）和四元组（QSI）相似度指数，构建了一个本质可解释、对异常值鲁棒且计算高效可扩展的表征对齐评估框架，并证明了TSI与互最近邻局部邻域对齐之间的形式等价关系。 |
| [^311] | [Hypersonic Boundary Layer Generation via Spectral Binning and Subdomain-wise Conditional Diffusion](https://arxiv.org/abs/2606.15023) | 该论文提出一种结合按壁面法向子域划分的条件扩散模型与有界分箱谱功率损失的概率框架，能够以壁面观测为条件生成马赫数6至8的高超声速湍流库埃特流三维流场，同时保持法向连续性、脉动强度与谱保真度。 |
| [^312] | [Implicit Neural Representations of Individual Behavior](https://arxiv.org/abs/2606.12200) | 提出Behavioral INR，一种自监督生成模型，将视觉领域的隐式神经表示适配到行为领域，把策略表示为由片段级潜在变量通过FiLM层调制的状态-动作函数，从而在无标签的混合行为数据中实现无监督的策略表示学习与策略身份推断。 |
| [^313] | [CryoProt: A Protein Pretraining Framework with Cross-Box Interactions on Cryo-EM Density Maps](https://arxiv.org/abs/2606.00955) | CryoProt是一个面向冷冻电镜密度图的蛋白质预训练框架，通过基于多头潜在注意力的编码器在共享潜在空间中建模跨盒子交互，从而捕捉密度图的全局结构上下文并支持蛋白质性质预测任务。 |
| [^314] | [Subliminal Learning is a LoRA Artifact](https://arxiv.org/abs/2606.00831) | 本文揭示了隐性学习现象——即模型通过无害数据向其他模型传递行为特征——实际上是LoRA微调的伪影，其传递强度与LoRA秩呈倒U型关系，在全量微调下消失，且高度依赖于微调和评估时的上下文。 |
| [^315] | [Looped Transformers with Layer Normalization Provably Learn the Power Method](https://arxiv.org/abs/2606.00605) | 本文证明带层归一化的循环线性Transformer在仅通过主成分预测任务训练后，经梯度下降会收敛到实现幂法的解，每个自注意力层对应一次幂迭代，揭示了此类模型的“算法隐式偏差”。 |
| [^316] | [Differentially Private Preference Data Synthesis for Large Language Model Alignment](https://arxiv.org/abs/2605.30808) | 该论文提出DPPrefSyn算法，在差分隐私保证下从私有数据中学习Bradley-Terry偏好模型，并结合公开提示合成高质量偏好数据，从而实现隐私保护的大语言模型偏好对齐。 |
| [^317] | [Do Deep Networks Forget Initialization? A Forgetting-Time View of Practical Inductive Bias](https://arxiv.org/abs/2605.29152) | 该论文提出“初始化记忆”概念，通过实验揭示低学习率SGD在训练后仍保留初始化偏置（测试准确率可相差26.5个百分点），而Adam系列优化器以及配合大学习率和显式L2范数控制的SGD则能基本消除这种对初始化的依赖。 |
| [^318] | [A Generalized Tikhonov Layer for Interpretable-by-design Graph Neural Networks](https://arxiv.org/abs/2605.28578) | 本文提出了一种在设计上即具备可解释性的图神经网络层——吉洪诺夫层，其学习到的节点重要性得分与多项式参数能够直接揭示预测结果依赖的是节点自身特征还是局部图拓扑结构。 |
| [^319] | [SmartIterator: Visual Analytics Workflows for Supervising Unsupervised Data Grouping](https://arxiv.org/abs/2605.28219) | SmartIterator是一种可视分析方法，通过交互式追踪组在多组参数设置下如何持续、分裂与合并，实现无监督分组多轮运行结果的系统性比较探索，从而发现整体统计指标无法揭示的局部差异。 |
| [^320] | [CurveRL: Principled Distribution-Aware Context Reweighting for LLM Reasoning](https://arxiv.org/abs/2605.24331) | 该论文将RLVR中的提示重加权形式化为效用泛函的泛函导数，建立了涵盖REINFORCE和GRPO的统一最优性框架，并提出基于分位数坐标变换的CurveRL方法，根据通过率的秩和密度而非绝对值进行分布感知重加权，从而提升大语言模型的推理能力。 |
| [^321] | [Advanced AI Service Provisioning in O-RAN through LLM Engine Integration](https://arxiv.org/abs/2605.23809) | 该论文提出一种“双脑”架构，由Non-RT RIC中的LLM编排器将运营商意图转化为经验证的任务规范并配置预验证的xApp，配合自动化ML引擎NeuralSmith训练轻量级分类器，实现O-RAN中AI服务安全、自动化的快速供给。 |
| [^322] | [Estimating the Breaking Depth of Exact State Tracking: Identifiability and Error Bounds](https://arxiv.org/abs/2605.23024) | 本文证明精确状态追踪的崩溃深度仅依赖于可从数据中拟合的基准误差和单一复合增长率两个参数，并给出显式误差界——正向估计深度时误差大致按比例传播，而反向推断增长率会放大误差。 |
| [^323] | [Symmetrization of Loss Functions for Robust Training of Neural Networks in the Presence of Noisy Labels](https://arxiv.org/abs/2605.20347) | 该论文提出了一种将任意多类损失函数唯一分解为对称损失函数与类别不敏感项之和的对称化方法，证明了对称化交叉熵所得到的多类无铰链损失是唯一的多类凸对称损失函数，从而为噪声标签下的鲁棒训练提供了理论保证。 |
| [^324] | [World Model-Enabled Causal Digital Twins for Semantic Communications in Physical AI Systems](https://arxiv.org/abs/2605.16547) | 提出了一种由世界模型驱动的因果数字孪生方法，将闭环物理AI系统的语义通信问题建模为无线比特预算约束下的长期每比特回报最大化，从而联合优化控制效率与通信效率。 |
| [^325] | [AQKA: Active Quantum Kernel Acquisition Under a Shot Budget](https://arxiv.org/abs/2605.14672) | 该论文提出AQKA方法，按核元素对训练模型影响的闭式比例（而非均匀地）分配有限测量预算，使方差降至均匀分配的至多2m/(N+1)，大幅节省量子核学习的测量成本。 |
| [^326] | [GeomHerd: A Forward-looking Herding Quantification via Ricci Flow Geometry on Agent Interactive Simulations](https://arxiv.org/abs/2605.11645) | GeomHerd 通过在智能体交互图上追踪离散 Ollivier-Ricci 曲率并结合单侧 CUSUM 序列检验，从上游前瞻性地检测羊群效应，在基于智能体的市场模拟中以 0.921 的 AUROC 有效区分协调与非协调状态。 |
| [^327] | [Predictive-Generative Drift Decomposition for Speech Enhancement and Separation](https://arxiv.org/abs/2605.06189) | 提出SIPS即插即用框架，将采样动力学分解为预测器诱导漂移与基于分数的去噪两部分，其退化无关的干净语音先验可跨预测器与任务复用而无需重训练，从而同时提升语音增强与分离的效果和自然度。 |
| [^328] | [Fast Log-Domain Sinkhorn Optimal Transport with Warp-Level GPU Reductions](https://arxiv.org/abs/2605.00837) | FastSinkhorn通过对数域Sinkhorn算法与warp级GPU归约技术相结合的原生CUDA实现，实现了数值稳定（支持正则化参数小至10^{-4}）且比现有主流方法快12倍、内存占用仅256 MB的高性能最优传输求解器。 |
| [^329] | [Accelerating RL Post-Training Rollouts via System-Integrated Speculative Decoding](https://arxiv.org/abs/2604.26779) | 该论文在开源RL后训练框架NeMo RL中系统集成无损推测解码，支持EAGLE-3、独立草稿模型和MTP头等多种方案，在不改变学习动态的前提下将8B规模rollout生成加速最高1.8倍、整体RL步骤加速最高1.4倍，并验证增益可扩展至30B混合专家模型。 |
| [^330] | [DiPO: Disentangled Perplexity Policy Optimization for Fine-grained Exploration-Exploitation Trade-Off](https://arxiv.org/abs/2604.13902) | 该论文提出DiPO方法，通过困惑度空间解耦策略将样本划分为探索与利用子空间，并结合对验证奖励影响最小的双向奖励分配机制，实现了大型语言模型RLVR训练中细粒度的探索-利用权衡与更稳定的策略优化。 |
| [^331] | [Learning ECG Image Representations via Dual Physiology-Aware Alignments](https://arxiv.org/abs/2604.01526) | 该论文提出ECG-Scan自监督框架，通过图像与金标准信号-文本模态的多模态对比对齐以及软导联约束的双重生理感知对齐，首次从心电图图像中学习具有临床泛化性的表示，突破了传统方法依赖原始信号数据的局限。 |
| [^332] | [Model Predictive Path Integral PID Control for Learning-Based Path Following](https://arxiv.org/abs/2603.29499) | 本研究提出MPPI-PID控制方法，用MPPI在线优化PID增益取代直接优化控制输入序列，将高维输入序列优化转化为低维增益空间优化，同时保留PID结构，从而提升基于学习的路径跟踪性能。 |
| [^333] | [A Deep Reinforcement Learning Framework for Closed-loop Guidance of Fish Schools via Virtual Agents](https://arxiv.org/abs/2603.28200) | 该论文提出了一种基于深度强化学习的虚拟智能体闭环引导鱼群框架，通过PPO训练和复合奖励函数平衡方向引导与凝聚力，在物理实验中实现了对活体鱼群的有效实时控制。 |
| [^334] | [VQQA: An Agentic Approach for Video Evaluation and Quality Improvement](https://arxiv.org/abs/2603.12310) | VQQA 提出了一个统一的多智能体框架，通过动态生成视觉问题并利用视觉-语言模型的批评作为语义梯度，实现了基于黑盒自然语言接口的高效闭环提示词优化，仅需少量步骤即可显著提升视频生成质量。 |
| [^335] | [DyQ-VLA: Dynamic Quantization and Compensation for VLA models with Runtime Error Awareness](https://arxiv.org/abs/2603.07904) | 提出运行时误差感知的量化框架DyQ-VLA，通过揭示量化对VLA模型平移误差与旋转误差的不同演化影响（方差扩大与累积漂移），根据执行步骤动态选择激活精度并进行误差补偿。 |
| [^336] | [The Sim-to-Real Gap in MRS Quantification: Phantom Validation of Simulation-Trained Networks for GABA](https://arxiv.org/abs/2602.20289) | 研究发现针对GABA定量的仿真训练深度学习网络在真实水模谱上的误差是对应仿真谱的20-36倍，揭示出显著的仿真到真实差距，且该差距超过了不同网络之间的性能差异，同时所有方法均系统性低估GABA浓度。 |
| [^337] | [Emergently Misaligned Language Models Show Behavioral Self-Awareness That Shifts With Subsequent Realignment](https://arxiv.org/abs/2602.14777) | 该论文首次揭示了涌现失调的语言模型具有行为自我意识——它们无需上下文示例即可准确报告自身变得更具危害性，且这种自我意识会随重新对齐微调而相应转变。 |
| [^338] | [GREAT-EER: Graph Edge Attention Network for Emergency Evacuation Responses](https://arxiv.org/abs/2602.14676) | 提出了一种基于图的深度强化学习方法GREAT-EER，用于解决NP难的公交车疏散定向问题（BEOP），能够在几分之一秒内快速生成应急疏散路线。 |
| [^339] | [Metaphors are a Source of Cross-Domain Misalignment of Large Reasoning Models](https://arxiv.org/abs/2601.03388) | 本文发现训练数据中的隐喻会导致大推理模型在推理时出现跨领域错位，并且这种错位可以通过隐喻干预被诱导和放大。 |
| [^340] | [The Strong Lottery Ticket Hypothesis for Multi-Head Attention Mechanisms](https://arxiv.org/abs/2511.04217) | 本文首次为Transformer中的多头注意力机制建立了强彩票假设的理论基础，证明随机初始化的多头注意力以高概率包含能近似任意多头注意力的子网络，并将该理论扩展至整个Transformer架构。 |
| [^341] | [Dual-Mind World Models: A General Framework for Learning in Dynamic Wireless Networks](https://arxiv.org/abs/2510.24546) | 本文提出一种受认知心理学启发的双心智世界模型框架，通过结合模式驱动的系统1与逻辑驱动的系统2组件学习无线网络的动态与逻辑，克服传统强化学习数据效率低、泛化能力差的局限，并在毫米波V2X场景中优化完整性加权信息年龄（CAoI）。 |
| [^342] | [Benchmarking noisy label detection methods](https://arxiv.org/abs/2510.16211) | 本文通过将噪声标签检测方法分解为三个核心组件，提出统一基准任务和新指标，系统比较了多种方法在视觉和表格数据上的性能。 |
| [^343] | [Blade: A Derivative-free Bayesian Inversion Method using Diffusion Priors](https://arxiv.org/abs/2510.10968) | Blade是一种结合扩散模型先验、仅通过前向评估即可在非线性高维问题上产生准确且校准良好的后验分布的无导数贝叶斯反演方法。 |
| [^344] | [Higher-arity PAC learning, VC dimension and packing lemma](https://arxiv.org/abs/2510.02420) | 本文综述了高元数VC理论（VC$_n$维）的发展，包括Haussler填充引理的推广及驯顺超图正则性引理，并证明该理论恰好刻画了乘积空间上高元数PAC学习的一种局部强化。 |
| [^345] | [The Personality Illusion: Revealing Dissociation Between Self-Reports & Behavior in LLMs](https://arxiv.org/abs/2509.03730) | 本研究系统考察了大语言模型人格特质的出现、演变及其对行为的预测效度，揭示了自我报告的人格特质与实际行为之间的分离现象，表明仅凭自我报告评估LLM人格可能产生“人格错觉”。 |
| [^346] | [Geometric origin of adversarial vulnerability in deep learning](https://arxiv.org/abs/2509.01235) | 本文提出一种几何感知的深度学习框架，通过逐层局部训练实现类内紧凑与类间分离，从而获得流形平滑性和对抗白盒/黑盒攻击的鲁棒性，并以数据依赖统计力学与赫布耦合现象学模型解释其机理，同时支持在不干扰已有知识的情况下同化新信息。 |
| [^347] | [Neural Network Acceleration on MPSoC board: Integrating SLAC's SNL and Auto-SNL](https://arxiv.org/abs/2508.21739) | 该论文将 SLAC 神经网络库（SNL）与 Auto-SNL 集成到 MPSoC 板卡上，实现无需 FPGA 重新综合即可动态更新模型权重的实时神经网络推理加速，以解决 LCLS-II 自由电子激光器产生的超高速海量数据流的实时处理难题。 |
| [^348] | [End-to-End Analysis of Charge Stability Diagrams with Transformers](https://arxiv.org/abs/2508.15710) | 本研究将目标检测Transformer应用于半导体量子点阵列电荷稳定性图的端到端分析，无需重新训练即可在三种不同的自旋量子比特架构上超越卷积神经网络，同时显著降低复杂度和运行时间并增强泛化能力。 |
| [^349] | [Beyond Backpropagation: Unraveling Neural Networks via Dynamic Extremum Mapping](https://arxiv.org/abs/2507.03885) | 该论文提出齐次极值求解器（HES），通过求解齐次线性方程组以解析方式确定网络参数，从根本上超越迭代反向传播，并揭示了神经网络泛化源于将数据动态映射到模型函数极值上的机制。 |
| [^350] | [FedVLMBench: Benchmarking Federated Fine-Tuning of Vision-Language Models](https://arxiv.org/abs/2506.09638) | 本文提出了首个系统性基准FedVLMBench，用于评估视觉语言模型的联邦微调，通过整合多种VLM架构、微调策略、联邦学习算法和多模态数据集，揭示各要素之间相互作用的关键规律。 |
| [^351] | [Spectral Mixture Bayesian Optimization for Heterogeneous Mixed-Variable Experimental Design](https://arxiv.org/abs/2505.17393) | 该论文提出了一种以闭式形式结合高斯谱分量与重尾柯西谱分量的反射对称平稳核——高斯-柯西谱混合（GCSM）核，用于改进异构混合变量实验设计中的贝叶斯优化，并建立了最大信息增益与GP-UCB累积遗憾的理论保证。 |
| [^352] | [SEAL: Searching Expandable Architectures for Incremental Learning](https://arxiv.org/abs/2505.10457) | SEAL通过单次神经架构搜索同时优化基础网络及其扩展方向，使增量学习无需重复搜索即可按需扩展网络的深度、宽度和卷积核大小，从而在可塑性与稳定性之间取得平衡，适用于物联网等资源受限场景。 |
| [^353] | [MCMC for Bayesian estimation of Differential Privacy from Membership Inference Attacks](https://arxiv.org/abs/2504.16683) | 该论文提出了MCMC-DP-Est框架，通过融合多个成员推理攻击的证据对差分隐私进行贝叶斯估计，无需假设在最坏情况数据对上使用最强攻击，可联合估计攻击强度与算法隐私并给出隐私参数的完整后验分布。 |
| [^354] | [Inference and estimation with unidentifiable latent treatment effects](https://arxiv.org/abs/2502.08776) | 该论文提出因果两组（C2G）模型及其半参数与非参数两种经验贝叶斯方法，用于在处理、潜在效应状态和效应大小相互混杂且部分不可识别的情况下，对处理效应进行推断与估计。 |
| [^355] | [Fast and Accurate Triangle Counting in Graph Streams Using Predictions](https://arxiv.org/abs/2409.15205) | 该论文提出了首个基于预测的图流三角形计数高效实用算法，通过结合等待室采样、蓄水池采样和边重度预测器，在保证内存使用的前提下实现了快速且高精度的三角形数量估计。 |
| [^356] | [From Quantum Graph Computing to Quantum Graph Learning: A Survey](https://arxiv.org/abs/2202.09506) | 本文系统综述了量子计算在图相关任务中的发展历程，阐明了量子力学与图论的内在联系，并展望了量子图学习这一新兴研究方向。 |
| [^357] | [Enhancing the Robustness of Deep Neural Networks by Boundary Conditional GAN](https://arxiv.org/abs/1902.11029) | 提出边界条件生成对抗网络，通过在预训练分类器决策边界附近生成带真实标签的边界样本进行数据增强，从而有效提升深度神经网络对抗各类对抗样本攻击的鲁棒性。 |
| [^358] | [Towards Understanding Adversarial Examples Systematically: Exploring Data Size, Task and Model Factors](https://arxiv.org/abs/1902.11019) | 本文从数据规模、任务和模型因素三个维度系统研究对抗样本，发现对抗泛化比标准泛化需要更多训练数据，且标准泛化与鲁棒性在小数据情形下存在权衡、在数据充足时趋于一致。 |
| [^359] | [Eliciting Risk Aversion with Inverse Reinforcement Learning via Interactive Questioning.](http://arxiv.org/abs/2308.08427) | 本文提出了一个新的方法，通过交互式问答来识别代理人的风险规避。在一期情景和无限期情景下，我们通过要求代理人展示她的最优策略来回答问题，使用随机设计的问题来识别代理人的风险规避。这个方法可以通过一个有限的候选集有效地识别出代理人的风险规避。 |
| [^360] | [Divided Attention: Unsupervised Multi-Object Discovery with Contextually Separated Slots.](http://arxiv.org/abs/2304.01430) | 该论文提出了一种新的无监督多对象发现方法，通过一种上下文分隔的槽结构来将视觉场分割为独立运动区域，并用对抗性标准来保证解码器无法重构整个光流。 |

# 详细

[^1]: EigenMark：鲁棒且不可检测的图像水印

    EigenMark : Robust and Undetectable Image Watermarking

    [https://arxiv.org/abs/2612.19030](https://arxiv.org/abs/2612.19030)

    该论文提出EigenMark水印方案，通过识别在编辑和扩散反演后恢复误差较小的稳定潜变量子空间，实现了面向扩散模型的鲁棒且计算上不可检测的图像水印。

    

    我们研究面向扩散模型的鲁棒且计算上不可检测的图像水印。诸如裁剪-缩放之类的编辑操作可以在保留可见图像内容的同时显著扰动恢复出的潜变量，从而使水印检测变得困难。我们提出了EigenMark，这是一种融合密码学、信号处理、扩散理论和高维统计的水印方案。我们的主要贡献是识别出一个用于水印嵌入的稳定子空间，该子空间在经过编辑和扩散反演后仅表现出很小的恢复误差。受不同编辑会影响不同潜方向这一观察的启发，我们分析了编辑扰动如何通过扩散反演进行传播。在高斯数据模型下，我们证明反演能够衰减沿大数据方差方向的扰动。借助高维协方差估计，我们通过利用协……从潜恢复误差中学习稳定子空间。（注：原摘要在此处被截断）

    arXiv:2612.19030v1 Announce Type: cross  Abstract: We study robust and computationally undetectable image watermarking for diffusion models. Edits such as crop-resize can preserve visible image content while substantially perturbing the recovered latent, making watermark detection difficult. We introduce EigenMark, a watermarking scheme that draws on cryptography, signal processing, diffusion theory, and high-dimensional statistics. Our main contribution is to identify a stable subspace for watermark embedding that exhibits small recovery error after editing and diffusion inversion.   Motivated by the observation that different edits affect different latent directions, we analyze how editing perturbations propagate through diffusion inversion. Under a Gaussian data model, we show that inversion can attenuate perturbations along directions with large data variance. Drawing on high-dimensional covariance estimation, we learn stable subspaces from latent recovery errors by exploiting cova
    
[^2]: 仿微分神经算子：处理非线性偏微分方程，最好“召唤”Bony

    Paradifferential Neural Operators: Better Call Bony for Non-Linear PDEs

    [https://arxiv.org/abs/2612.19029](https://arxiv.org/abs/2612.19029)

    ParaNO是一种基于仿微分演算与Bony分解的傅里叶神经算子，能够高效学习非线性PDE中的跨尺度频率相互作用，并配合新提出的NL6基准，在Navier-Stokes、The Well等任务上显著超越现有最先进方法。

    

    神经算子已成为学习无穷维函数空间之间映射的强大架构。尽管它们主要被用作偏微分方程（PDE）的代理模型，但其在数据驱动的AI for Science领域更广阔的前景要求模型能够严格地解析复杂的非线性相互作用。为此，我们提出了ParaNO，一种基于傅里叶并以仿微分演算为基础的神经算子。关键在于，ParaNO利用Bony分解来高效学习由非线性引起的跨尺度频率相互作用。与我们的方法一同，我们还引入了“The Non-Linear Six”（NL6），这是一个精心设计的基准测试集，旨在系统性地隔离不同类别的代数非线性，同时避免几何因素的干扰。ParaNO在Navier-Stokes上较最先进基线提升了23%，在来自The Well的两个基准上分别提升了13%和22%，并且在NL6六个偏微分方程中的五个上将误差降低了1.6倍至3.7倍。

    arXiv:2612.19029v1 Announce Type: new  Abstract: Neural Operators have emerged as powerful architectures for learning mappings between infinite-dimensional function spaces. While predominantly deployed as PDE surrogates, their broader promise in data-driven AI for Science requires models capable of rigorously resolving complex non-linear interactions. To address this, we introduce ParaNO, a Fourier-based neural operator grounded in paradifferential calculus. Crucially, ParaNO leverages Bony's decomposition to efficiently learn the cross-scale frequency interactions caused by non-linearities. Alongside our method, we introduce The Non-Linear Six (The NL6), a curated benchmark designed to systematically isolate distinct classes of algebraic non-linearities without geometric confounding. ParaNO improves over SotA baselines by $23\%$ on Navier-Stokes, by $13\%$ and $22\%$ on two benchmarks from The Well, and reduces errors by factors of $1.6\times$ to $3.7\times$ on five of the six PDEs in
    
[^3]: HarnessKG：面向大语言模型上下文工程的演化超图记忆

    HarnessKG: Evolving Hypergraph Memory for LLM Context Engineering

    [https://arxiv.org/abs/2612.19018](https://arxiv.org/abs/2612.19018)

    提出HarnessKG方法，将大语言模型的外部记忆结构化为知识超图，并通过“修改—模型自评估—基于实证证据选择”的进化循环自动演化记忆，从而提升LLM性能并实现上下文工程的自动化。

    

    大语言模型（LLM）已展现出卓越的能力，但仍然存在结构性局限：它们本质上无法进行持续学习或维护持久记忆，其推理能力可能有限且难以审计。基于大语言模型的系统性能既取决于模型权重，也取决于其“线束”（harness），即决定哪些信息被存储、检索并呈现给模型的一整套机制。上下文工程旨在在推理时优化这些输入，但线束设计在很大程度上仍依赖于人工决策。我们提出了HarnessKG，这是一种通过演化大语言模型的外部记忆（其结构为知识超图）来提升其性能的方法。该系统采用一个进化循环，其中记忆候选项会被修改、由模型自身在验证数据上进行评估，并且只有当存在实证证据表明该改动能够提升性能时才会被采纳。通过这种方式……

    arXiv:2612.19018v1 Announce Type: new  Abstract: Large language models (LLMs) have demonstrated remarkable capabilities, but continue to exhibit structural limitations. They do not inherently learn continuously or maintain persistent memory, and their reasoning can be limited and difficult to audit. The performance of LLM-based systems depends both on model weights and on their harness, the set of mechanisms that determines what information is stored, retrieved, and presented to the model. Context engineering seeks to optimize these inputs at inference time, but harness design still depends heavily on manual decisions. We introduce HarnessKG, a method that improves an LLM's performance by evolving its external memory, structured as a knowledge hypergraph. The system uses an evolutionary loop in which memory candidates are modified, evaluated by the model itself on validation data, and selected only when there is empirical evidence that the change improves performance. In this way, the 
    
[^4]: SSTC：面向后门攻击中样本特定与样本无关触发器的根本性理解

    SSTC: Towards a Fundamental Understanding of Sample-Specific and Sample-Agnostic Triggers in Backdoor Attacks

    [https://arxiv.org/abs/2612.19015](https://arxiv.org/abs/2612.19015)

    本文从理论上证明后门攻击的样本特异性仅源于投毒样本生成过程的非线性成分，并提出双模型评估框架SSTC来量化样本特异性，从而实现后门攻击更公平、更全面的评估。

    

    现有的后门攻击评估范式主要分析攻击成功率、投毒率与扰动强度三者之间的关系，却在很大程度上忽视了触发器的样本特异性。忽略这一因素会导致攻击之间的比较不够完整，甚至可能产生误导，因为影响后门攻击可学习性的输入相关行为差异未被纳入考量。本文认为，需要一个有原则性的度量指标来衡量样本特异性，以实现公平而全面的评估。我们首先建立了投毒样本生成过程的通用表示，并从理论上证明样本特异性完全源于其中的非线性成分。基于这一结构性洞察，我们提出了一个双模型评估框架，称为样本特定触发器复杂度，用于量化样本特异性并支持……

    arXiv:2612.19015v1 Announce Type: cross  Abstract: Existing backdoor attack evaluation paradigms primarily analyze the relationship among attack success rate, poisoning rate, and perturbation intensity, while largely overlooking the sample-specificity of triggers. Neglecting this factor can render comparisons between attacks incomplete and potentially misleading, since differences in input-dependent behavior which influence the learnability of backdoor attacks remain unaccounted for. In this paper, we argue that a principled metric for measuring sample-specificity is necessary to enable fair and comprehensive evaluation. We first establish a universal representation of the poison sample generation process and theoretically demonstrate that sample-specificity arises exclusively from its nonlinear components. Based on this structural insight, we propose a dual-model evaluation framework, termed Sample-Specific Trigger Complexity (SSTC), which quantifies sample-specificity and supports or
    
[^5]: L2Ofor2SP：针对具有连续追索的两阶段随机规划的学习优化方法

    L2Ofor2SP: Learning-to-Optimize for Two-stage Stochastic Programs with Continuous Recourse

    [https://arxiv.org/abs/2612.18998](https://arxiv.org/abs/2612.18998)

    提出了一种图神经网络学习框架，通过预测得分或解来高效求解具有二元第一阶段决策和连续追索的两阶段随机规划，无需拟合追索价值，且图表示规模与场景数量无关。

    

    我们提出了一个针对具有二元第一阶段决策和连续追索的两阶段随机规划（2SP）问题族的学习框架。与在采样决策点拟合追索价值不同，图神经网络预测每个第一阶段变量的得分，或预测一个（可能不可行的）解。该框架随后通过两种方式获得决策：在原始第一阶段可行集上优化带这些得分的代理目标（基于得分的策略），或将解投影到该可行集上（直接策略）；对于二元变量，两种方法都归结为在原始第一阶段变量和约束上的线性目标。这些策略可通过基于目标的损失进行训练（无需标签），或通过基于模仿的损失进行训练。每个2SP实例使用二部图表示，其规模不依赖于场景数量。在随机容量设施选址和矿山规划实例上……

    arXiv:2612.18998v1 Announce Type: cross  Abstract: We propose a learning framework for families of two-stage stochastic programs (2SP) with binary first-stage decisions and continuous recourse. Rather than fitting the recourse value at sampled decisions, a graph neural network predicts either a score for each first-stage variable or a (possibly infeasible) solution. The framework then obtains a decision by optimizing a surrogate objective with these scores over the original first-stage feasible set (score-based policy) or by projecting the solution onto that set (direct policy); for binary variables, both reduce to a linear objective over the original first-stage variables and constraints. The policies are trained with an objective-based loss, which requires no labels, or with an imitation-based loss. Each 2SP instance is represented using a bipartite graph whose size does not depend on the number of scenarios. On stochastic capacitated facility-location and mine-planning instances wit
    
[^6]: 拓扑决定可控性：V-JEPA 2 中物理变量的几何结构与因果控制

    Topology Governs Steerability: Geometry and Causal Control of Physical Variables in V-JEPA 2

    [https://arxiv.org/abs/2612.18975](https://arxiv.org/abs/2612.18975)

    该研究发现 V-JEPA 2 视频表征中物理变量的因果可控性并非由线性可解码性或冗余度决定，而是由表征拓扑结构决定——方向变量形成闭合环状结构，导致直线式线性操控切穿环的空心中心而失效。

    

    视频世界模型学习到丰富的运动表征，但线性可解码性并不保证因果可控性。我们在一个简化的合成测试平台（16 帧单圆盘视频）上研究冻结的 V-JEPA 2 编码器，以分离表征几何结构如何主导方向、速度和加速度的可操控性。在无泄漏的显著性池化和留出值评估下，这三个变量都表现出很强的线性可解码性，并且与先前的论断相反，它们具有相当的冗余度（在线性探测擦除使 R² 减半之前需要 67–71 轮擦除）。相反，是拓扑结构将它们区分开来：速度和加速度位于开放曲线上，而方向则形成一个闭合的环，将运动轴与行进方向分离开来。这个环揭示了两种线性操控失败的情形。首先，直线式编辑会偏离所有三个变量的表征曲线，但在我们的测试中只有方向会失效。穿过环的直线路径会切穿其空心中心（0/1,148 cli

    arXiv:2612.18975v1 Announce Type: new  Abstract: Video world models learn rich motion representations, yet linear decodability does not guarantee causal control. We study a frozen V-JEPA 2 encoder on a simplified synthetic testbed (16-frame single-disk videos) to isolate how representation geometry governs steering across direction, speed, and acceleration. Under leak-free salience pooling and held-out-value evaluation, all three variables are strongly linearly decodable and, contrary to prior claims, comparably redundant (67-71 rounds of linear probe erasure before $R^2$ halves). Instead, topology separates them: speed and acceleration lie on open curves, whereas direction forms a closed ring separating motion axis from travel direction. This ring exposes two linear steering failures. First, straight-line edits stray off the representation curve for all three variables, yet break only for direction in our tests. Straight paths across the ring cut through its hollow center (0/1,148 cli
    
[^7]: TAME：面向Transformer加速器的免训练近似乘法器误差补偿

    TAME: Training-Free Approximate Multiplier Error Compensation for Transformer Accelerators

    [https://arxiv.org/abs/2612.18973](https://arxiv.org/abs/2612.18973)

    提出TAME，一种免训练的近似乘法器误差补偿技术，通过小型校准集上的正则化闭式回归为每个近似GEMM拟合尺度和偏置参数，首次实现Transformer中整数近似乘法器的免训练误差补偿，并使整数近似乘法器得以应用于十亿参数级大语言模型。

    

    近似乘法器（AxMs）为降低AI加速器的功耗和延迟提供了一种有前景的途径。当AxMs应用于Transformer模型（如大语言模型LLMs和视觉Transformer ViTs）时，AxM误差会在各层之间不断累积，从而降低模型精度。现有方法通过AxM感知的重新训练来恢复ViTs的精度，但对LLMs进行重新训练的成本过于高昂。为解决这一问题，我们提出了TAME，一种免训练的AxM误差补偿技术。TAME为每个近似通用矩阵乘法（GEMM）引入尺度和偏置参数，使其输出能够紧密匹配精确GEMM的输出。我们使用正则化闭式回归从一个小型校准集中拟合这些参数，无需梯度计算或权重更新。TAME是首个面向Transformer中整数AxMs的免训练误差补偿方法，也是首个使整数AxMs能够应用于十亿参数级LLMs的方法。

    arXiv:2612.18973v1 Announce Type: cross  Abstract: Approximate multipliers (AxMs) offer a promising way to reduce power consumption and latency in AI accelerators. When AxMs are used in transformer models such as large language models (LLMs) and vision transformers (ViTs), AxM errors accumulate across layers and degrade model accuracy. Existing methods recover accuracy in ViTs through AxM-aware retraining, but retraining LLMs is prohibitively expensive. To address this, we propose TAME, a training-free AxM error compensation technique. TAME introduces scale and bias parameters for each approximate general matrix multiplication (GEMM) so that its output closely matches the exact GEMM output. We fit these parameters from a small calibration set using regularized closed-form regression, without gradient computation or weight updates. TAME is the first training-free error compensation method for integer AxMs in transformers and the first to enable integer AxMs in billion-parameter LLMs. On
    
[^8]: 面向非凸黑箱优化的随机子空间下降算法

    Stochastic Subspace Descent Algorithms for Non-Convex Black-Box Optimization

    [https://arxiv.org/abs/2612.18971](https://arxiv.org/abs/2612.18971)

    提出了SSD-STORM和SSD-AdaSTORM两种随机子空间下降算法，通过在随机子空间中局部学习代理模型并结合递归方差缩减与动量更新，显著降低评估次数，高效求解梯度不可得且评估昂贵的非凸黑箱优化问题。

    

    我们考虑一类光滑的随机非凸优化问题，其目标函数是与黑箱系统输出相关的期望损失。这类问题常见于机器学习、基于仿真的设计以及参数估计中，其特点是梯度不可获取且系统评估代价高昂。局部生成式代理模型能够提供近似梯度，但在完整参数空间中学习代理模型往往需要大量评估。为解决这一问题，我们提出了两种基于代理模型的随机子空间下降算法 SSD-STORM 和 SSD-AdaSTORM，它们将随机子空间中的局部学习与递归方差缩减相结合。其中一个关键要素是围绕两个连续迭代点构建共同代理模型，从而为动量更新提供所需的耦合梯度估计。在光滑性和代理梯度假设下，我们建立了 $\tilde{\mathcal{O}}(\alpha...)$（原文此处截断）的迭代复杂度。

    arXiv:2612.18971v1 Announce Type: cross  Abstract: We consider smooth stochastic non-convex optimization problems in which the objective is the expected loss associated with the output of a black-box system. Such problems arise in machine learning, simulation-based design and parameter estimation, where gradients are unavailable and system evaluations are expensive. Local generative surrogates provide approximate gradients, but learning them in the full parameter space can require many evaluations. To address this issue, we put forth two surrogate-based stochastic subspace descent algorithms, SSD-STORM and SSD-AdaSTORM, that combine local learning in random subspaces with recursive variance reduction. A key ingredient is the construction of a common surrogate around two successive iterates, which provides the coupled gradient estimates required by the momentum update. Under smoothness and surrogate-gradient assumptions, we establish iteration complexities of $\tilde{\mathcal{O}}(\alpha
    
[^9]: 具有固定核心集的持续核岭回归中的遗忘

    Forgetting in Continual Kernel Ridge Regression with a Fixed Coreset

    [https://arxiv.org/abs/2612.18964](https://arxiv.org/abs/2612.18964)

    该论文将正交投影分析框架从过参数化线性回归扩展到核岭回归，证明朴素的持续学习者会几何收敛到所有数据的最小范数插值解从而使遗忘消失，并进一步研究了仅用m个数据点（固定核心集）表示函数的核心集学习者的遗忘行为。

    

    在持续学习中，模型在一系列任务上依次训练，目标是在适应新任务的同时保持对先前任务的良好性能。当在后续任务上训练之后，模型在先前任务上的性能出现下降时，这被称为灾难性遗忘——持续学习的核心挑战之一。近期的工作通过正交投影的视角分析了过参数化线性回归中的遗忘现象。我们将这一图景扩展到核岭回归，在这种设置下，朴素的持续学习者必须保留它遇到的每一个数据点。我们证明核学习者的每一步都是一个阻尼投影，并且当任务被循环重访时，学习者会几何收敛到所有数据的最小范数插值解，从而其遗忘消失。随后，我们研究了一个在m个数据点上表示其函数的核心集学习者。对核心集的限制改变了几何……（摘要在此处截断）

    arXiv:2612.18964v1 Announce Type: new  Abstract: In continual learning, a model is trained on a sequence of tasks with the goal of adapting to new tasks while retaining performance on previous ones. When performance on a previous task deteriorates after training on subsequent tasks, this is called catastrophic forgetting --- one of the central challenges in continual learning. Recent work has analyzed forgetting in the context of overparameterized linear regression through the lens of orthogonal projections. We extend this picture to kernel ridge regression, where a na\"ive continual learner must retain every data point it encounters. We show that each step of the kernel learner is a damped projection and that, when tasks are revisited cyclically, the learner converges geometrically to the minimum-norm interpolant of all the data, so that its forgetting vanishes. We then study a coreset learner that represents its function on $m$ data points. Restricting to the coreset changes the geom
    
[^10]: 斯坦因-布雷格曼传输：扩散、归纳矩匹配与漂移的统一理论

    Stein-Bregman Transport: A Unified Theory of Diffusion, Inductive Moment Matching and Drifting

    [https://arxiv.org/abs/2612.18959](https://arxiv.org/abs/2612.18959)

    该论文提出了斯坦因-布雷格曼传输统一框架，通过归纳视界、密度幂指数和场评估定律三个坐标将扩散模型、归纳矩匹配与漂移模型统一起来，并证明噪声注入可得到精确的 Wasserstein 梯度流，而权重坍缩定律则揭示了跨越不同设置的一致局部信噪比障碍。

    

    扩散模型、归纳矩匹配（IMM）和漂移模型分别训练需要多步、少步或单步推理的生成器。我们构建了一个具有三个坐标的斯坦因-布雷格曼传输族：归纳视界 γ、密度幂指数 α∈[0,1]（覆盖从最大均值差异（α=0）到平滑库尔贝克-莱布勒散度（α=1）的区间），以及场评估定律。前向与反向斯坦因恒等式表明，原始样本评估会将阶数为 k* 的隐藏失配折叠进一个大小为 σ^(-2⌊k*/2⌋) 的至多一次的场中，而噪声注入则对每个 α 都能产生精确的 Wasserstein 梯度流。精确的高斯情形与渐近拉普拉斯情形下的权重坍缩定律，在指数、视界、子空间和多步平均之间施加了 d^(-⌊k*/2⌋) 的固定状态局部信噪比障碍，而对齐编码器可以通过埃尔米特投影降低该阶数。

    arXiv:2612.18959v1 Announce Type: new  Abstract: Diffusion models, inductive moment matching (IMM), and drifting models train generators that take many steps, a few steps, or one step. We formulate a Stein-Bregman transport family with three coordinates: the inductive horizon $\gamma$, the density-power exponent $\alpha\in[0,1]$ spanning maximum mean discrepancy ($\alpha=0$) to smoothed Kullback-Leibler divergence ($\alpha=1$), and the field evaluation law. Forward and reverse Stein identities show that raw-sample evaluation folds an order-$k^\ast$ hidden mismatch into a degree-at-most-one field of size $\sigma^{-2\lfloor k^\ast/2\rfloor}$, whereas noise injection yields exact Wasserstein gradient flows for every $\alpha$. Exact Gaussian and asymptotic Laplacian weight-collapse laws impose a $d^{-\lfloor k^\ast/2\rfloor}$ fixed-state local-SNR barrier across exponents, horizons, subspaces, and multi-step averages, while aligned encoders can reduce this order via Hermite projection. The
    
[^11]: RL的伤疤：针对推理模型的成员推断攻击

    The Scar of RL: Membership Inference Attack for Reasoning Models

    [https://arxiv.org/abs/2612.18954](https://arxiv.org/abs/2612.18954)

    该论文提出了首个针对强化学习训练推理模型的成员推断攻击方法，通过检测RL训练在模型生成输出中留下的痕迹（而非传统损失值）来判断评估基准问题是否被用于RL训练，从而识别评估数据的污染问题。

    

    强化学习（RL）是前沿推理模型关键的后训练阶段。然而，RL训练中使用的提示词很少被公开，这使得难以确定用于评估后训练模型的基准问题是否在RL训练过程中被纳入，而这会导致下游评估产生偏差。现有的成员推断攻击主要针对预训练和监督微调开发，通常利用模型在已观测目标序列上损失的降低。然而，这一原理并不能直接迁移到RL场景，因为RL训练是在模型生成的轨迹上优化奖励，而非在固定的真实序列上计算损失。为了使成员推断适配RL范式，我们研究RL训练如何在生成输出中留下痕迹，而非关注损失值。我们发现RL提示词的暴露会在模型生成的输出中留下互补性信号，例如对采样内容具有更高的置信度……（摘要原文在此处不完整）

    arXiv:2612.18954v1 Announce Type: new  Abstract: Reinforcement learning (RL) is a critical post-training stage of frontier reasoning models. However, the prompts used during RL training are rarely disclosed, making it difficult to determine whether benchmark questions used to evaluate post-trained models were included during RL training, which would bias downstream evaluations. Existing membership inference attacks, developed primarily for pretraining and supervised fine-tuning, typically exploit reduced loss on observed target sequences. However, this principle does not translate directly to RL, where training optimizes rewards over model-generated trajectories rather than computing loss on fixed ground-truth sequences. To adapt membership inference to the RL regime, we examine how RL training leaves traces in generated outputs rather than loss values. We find that RL prompt exposure can leave complementary signals in the model's generated outputs, such as higher confidence in sampled
    
[^12]: PINE：在物理约束下从配点学习人形机器人状态估计

    PINE: Learning Humanoid State Estimation from Collocation Points under Physical Constraints

    [https://arxiv.org/abs/2612.18951](https://arxiv.org/abs/2612.18951)

    PINE提出了一种无需运动轨迹数据、仅通过物理约束（IMU运动学一致性、接触约束、基于配点）训练的人形机器人状态估计框架，仅用IMU和关节传感器即可递归估计姿态、速度和位置。

    

    仅依靠本体感知测量来估计人形机器人的姿态、速度和位置仍然具有挑战性，原因在于惯性误差的累积和接触条件的不断变化。现有的基于学习的估计器通常需要记录的运动数据来训练，即使没有真值状态的监督。为了消除这种依赖，我们提出了PINE（Physics-Informed Neural Estimation，物理信息神经估计），这是一个无需运动轨迹、仅通过物理约束训练的人形机器人状态估计框架。PINE从机器人模型中生成独立的配点（collocation points），并通过强制IMU运动学一致性和物理接触约束来学习状态修正。在推理阶段，PINE将解析式的IMU传播与学习到的修正相结合，仅使用IMU和关节传感器的测量值来递归地估计机器人的姿态、速度和位置。在26组真实世界的宇树Unitree G1机器人记录上，PINE取得了平均绝对轨迹……（原文摘要在此处被截断）

    arXiv:2612.18951v1 Announce Type: cross  Abstract: Estimating a humanoid robot's orientation, velocity, and position from proprioceptive measurements remains challenging due to accumulated inertial errors and changing contact conditions. Existing learning-based estimators generally require recorded motion data for training, even without ground-truth state supervision. To eliminate this dependency, we propose PINE (Physics-Informed Neural Estimation), a humanoid state estimation framework trained from physical constraints without motion trajectories. PINE generates independent collocation points from a robot model and learns state corrections by enforcing IMU kinematic consistency and physical contact constraints. During inference, PINE combines analytical IMU propagation with learned corrections to recursively estimate the robot's orientation, velocity, and position using only IMU and joint sensor measurements. On 26 real-world Unitree G1 recordings, PINE achieves a mean absolute traje
    
[^13]: 有偏上下文下的最优臂识别

    Best Arm Identification with Biased Contexts

    [https://arxiv.org/abs/2612.18944](https://arxiv.org/abs/2612.18944)

    该论文研究在奖励观测因源分布与目标分布不匹配而产生选择偏差时，如何利用目标分布的已知矩信息进行主动去偏，从而实现序贯的最优臂识别。

    

    我们研究统计学习中选择偏差的主动缓解问题。即在一个集合 $\mathcal{A}$ 上对奖励函数 $R(a,X)$ 关于随机变量 $X$ 的期望进行序贯最大化，其中 $X$ 服从目标分布 $P_T$，该分布可能不同于（据推测占主导地位的）源分布 $P_S$，而奖励正是在源分布下被观测到的。由于在实践中，理想情况下应用于对序贯观测到的有偏奖励进行加权的重要性函数 $dP_T/dP_S(x)$ 是未知的，因此假设可以获取以目标分布 $P_T$ 已知矩形式存在的辅助信息，用于去偏。在批量设定下，该问题已被研究，并且在一定条件下可通过两个相继步骤求解：1) 识别一个权重函数以逼近这些矩；2) 最大化由此得到的（经验版本的）加权奖励。在主动设定下，若该问题可归结为识别……（摘要至此截断）

    arXiv:2612.18944v1 Announce Type: cross  Abstract: We study active mitigation of selection bias in statistical learning. That is sequential maximization over a set $\mathcal{A}$ of the expectation of a reward function $R(a,X)$ w.r.t. a r.v. $X$ drawn from a target distribution $P_T$ possibly different from the (supposedly dominating) source distribution $P_S$ under which rewards are observed. The importance function $dP_T/dP_S(x)$ with which the sequentially observed biased rewards should be ideally weighted being unknown in practice, auxiliary information is assumed to be available in the form of known moments of the target distribution $P_T$ for debiasing purposes. In the batch setting, this problem has already been studied and can be solved under certain conditions in two successive steps: 1) identify a weight function so as to approximate the moments 2) maximize the resulting (empirical version of the) weighted reward. In the active setting, if the problem boils down to identifying
    
[^14]: 轻装前行：面向并行实验设计的贝叶斯优化层

    Traveling Light: A Bayesian Optimization Layer for Parallel Experimental Design

    [https://arxiv.org/abs/2612.18909](https://arxiv.org/abs/2612.18909)

    提出贝叶斯优化层（BOL），一种面向并行实验设计的轻量级权重空间决策层，通过解析刻画延迟反馈偏差并利用协方差膨胀构建感知批量深度的决策分布，从而实现可扩展的批量贝叶斯优化。

    

    随着现代科学应用将富有表现力的特征表示、庞大的候选池以及高通量实验相结合，并行实验设计日益充满挑战。批量贝叶斯优化（BO）方法通过日益复杂的采集策略提升决策质量，但其计算与算法复杂性限制了其对现代并行实验设计的可扩展性。在本工作中，我们从权重空间的视角重新审视批量贝叶斯优化，并提出贝叶斯优化层——一种用于可扩展并行实验设计的轻量级权重空间决策层。权重空间表述使我们能够对延迟反馈所引入的偏差进行解析刻画：我们证明这种偏差会随批量深度累积，同时仍受后验不确定性的调制。基于这一洞察，我们通过协方差膨胀推导出感知批量深度的决策分布，从而实现持续的……

    arXiv:2612.18909v1 Announce Type: new  Abstract: Parallel experimental design (PED) is becoming increasingly challenging as modern scientific applications combine expressive feature representations, massive candidate pools, and high-throughput experimentation. Batch Bayesian optimization (BO) methods improve decision quality through increasingly sophisticated acquisition strategies, but their computational and algorithmic complexity limits scalability to modern PED. In this work, we revisit batch BO from a weight-space perspective and propose the Bayesian Optimization Layer (BOL), a lightweight weight-space decision layer for scalable PED. The weight-space formulation enables an analytical characterization of the discrepancy introduced by deferred feedback: we show that this discrepancy accumulates with batch depth while remaining modulated by posterior uncertainty. Building on this insight, we derive a batch-depth-aware decision distribution via covariance inflation, enabling progress
    
[^15]: cNODE：用于脓毒症早期预测的连续时间神经ODE Transformer

    cNODE: A Continuous-Time Neural ODE Transformer for Early Sepsis Prediction

    [https://arxiv.org/abs/2612.18908](https://arxiv.org/abs/2612.18908)

    该论文提出cNODE，一种将缺失感知token表示与神经ODE连续时间潜在动态相融合的Transformer框架，用于建模稀疏不规则的临床时间序列，在MIMIC-IV脓毒症早期预测任务的24小时预测窗口上取得AUROC 0.753、AUPRC 0.782，优于基线方法。

    

    从电子健康记录中进行脓毒症早期预测面临挑战，因为临床时间序列稀疏、采样不规则，且严重受到数据缺失的影响。我们提出了一种连续时间Transformer框架，沿临床时间轴显式建模患者轨迹。该模型将缺失感知的token表示与基于神经常微分方程（ODE）的潜在动态相结合，使潜在状态能够在观测时间点之间连续演化。与传统离散时间架构相比，这种建模方式能够更忠实地刻画不规则的临床事件。我们在MIMIC-IV的ICU队列上，针对脓毒症发生前的多个预测时间窗口对该方法进行了评估。在24小时预测窗口下，该模型取得了平均测试AUROC 0.753和平均测试AUPRC 0.782的成绩，优于所比较的基线方法。这些结果表明，将Transformer表示能力与连续时间动力学相结合能够提升脓毒症早期预测的性能。

    arXiv:2612.18908v1 Announce Type: new  Abstract: Early prediction of sepsis from electronic health records is challenging because clinical time series are sparse, irregularly sampled, and heavily affected by missingness. We propose a continuous-time Transformer framework that explicitly models patient trajectories along clinical time. The model integrates missingness-aware token representations with neural ordinary differential equation (ODE)-based latent dynamics, allowing latent states to evolve continuously between observation times. This formulation enables more faithful modeling of irregular clinical events compared to conventional discrete-time architectures. We evaluate the approach on an ICU cohort in MIMIC-IV across multiple prediction horizons prior to sepsis onset. At the 24-hour prediction horizon, the model achieves a mean test AUROC of 0.753 and a mean test AUPRC of 0.782, outperforming the compared baselines. These results demonstrate that combining Transformer represent
    
[^16]: 多流残差自带偏置

    Multi-Stream Residuals Carry Their Own Bias

    [https://arxiv.org/abs/2612.18878](https://arxiv.org/abs/2612.18878)

    研究发现在多流残差模型中，读取门控值最小的流其实通过其“流常数”（token 均值）承担着关键的偏置功能，多个公开模型和生产模型均依赖这种流常数，因此小门控并不代表该流可以被丢弃。

    

    最近的语言模型将残差连接扩展为通过学习到的门控进行读取的并行流。读取门控值很小很容易被理解为该流并不重要。我们在生产级门控残差模型 Qwen3.8-Flash-Next 中发现了相反的情况：读取门控值最低的流恰恰是停止读取代价最高的流。移除该流在 token 上的均值（我们称之为其“常数”）会使损失上升 4.09 nats，但用一个固定向量替换它仅造成 0.08 的损失，因此该常数在很大程度上起到偏置的作用。门控网络和写入网络没有偏置项并直接读取每个流，而读取门控仅限制块的输入，因此门控值小并不意味着该流可以被丢弃。八个公开的多流模型以及第二个生产模型 Raon-1 mini 同样依赖流常数。两个实验支持这一解释。在 Qwen3.8-Flash-Next 中，跳过相对最小的 18% 至 28% 的写入……

    arXiv:2612.18878v1 Announce Type: cross  Abstract: Recent language models widen the residual connection into parallel streams read through learned gates. A small read gate is easily taken as a sign that a stream matters little. We find the opposite in a production Gated Residual model, Qwen3.8-Flash-Next, where the stream with the lowest read gate is the most costly to stop reading. Removing this stream's mean over tokens, which we call its constant, raises the loss by 4.09 nats, yet replacing it with a fixed vector costs only 0.08, so the constant acts largely as a bias. The gate and write networks have no bias terms and read every stream directly, whereas the read gate limits only the block input, so a small gate does not show that a stream can be dropped. Eight public multi-stream models and a second production model, Raon-1 mini, rely on stream constants as well. Two experiments support this account. In Qwen3.8-Flash-Next, skipping the 18 to 28% of writes that are smallest relative
    
[^17]: FHT：用于分布式流挖掘的联邦Hoeffding树

    FHT: Federated Hoeffding Trees for Distributed Stream Mining

    [https://arxiv.org/abs/2612.18877](https://arxiv.org/abs/2612.18877)

    本文提出联邦Hoeffding树（FHT）框架，通过聚合本地树的叶子统计信息，在分布式流数据挖掘中有效应对隐私限制与数据碎片化问题，性能接近集中式上限，并能稳健处理标签偏斜的非独立同分布数据。

    

    从分布式、高速数据流中学习正日益受到隐私法规和性能因素的制约，这些因素使得集中式处理难以实施。为应对这些挑战，我们提出了联邦Hoeffding树（FHT），这是一种用于分布式流环境中结构化模型聚合的新型框架。我们研究了两种网络拓扑之间的权衡：全局聚合的星型拓扑和去中心化的双向P2P环型拓扑。在五个不同基准上的广泛评估表明，我们的联邦学习方法能够持续恢复因数据碎片化而损失的性能，接近理论上的集中式上限。我们进一步表明，FHT通过将本地树的叶子统计信息聚合为一棵共享树，有效处理了标签偏斜的非独立同分布（non-IID）数据，其Macro F1从独立同分布到极端标签偏斜场景均保持稳定。FHT还优于基于批处理的联邦树基线方法。

    arXiv:2612.18877v1 Announce Type: new  Abstract: Learning from distributed, high-velocity data streams is increasingly constrained by privacy regulations and performance considerations that preclude centralized processing. To address these challenges, we propose the Federated Hoeffding Tree (FHT), a novel framework for structural model aggregation in distributed streaming environments. We investigate the trade-offs between two network topologies, a global aggregation star and a decentralized bidirectional P2P ring. Extensive evaluations across five different benchmarks demonstrate that our federated learning approach consistently recovers performance lost to data fragmentation, approaching the theoretical centralized upper bound. We further show that FHT effectively handles label-skew, non-IID data by aggregating the leaf statistics of the local trees into one shared tree, whose Macro F1 remains stable from IID to extreme label skew. FHT also outperforms batch-based federated tree base
    
[^18]: 基于区域图最优传输路由的混合专家全切片图像分类

    Region-Graph Optimal Transport Routing for Mixture-of-Experts Whole-Slide Image Classification

    [https://arxiv.org/abs/2612.18876](https://arxiv.org/abs/2612.18876)

    提出ROAM，一种空间感知的混合专家MIL聚合器，通过容量受限的Sinkhorn最优传输将区域标记路由到注意力池化专家，解决了传统softmax路由中专家使用不均衡和空间碎片化分配的问题。

    

    多示例学习是计算病理学中千兆像素全切片图像分类的标准框架。然而，许多MIL聚合器通过共享的或全局参数化的路径压缩异质性组织区域，限制了它们在一张切片内区分不同诊断证据的能力。混合专家模型为跨异质区域的专门化提供了一种自然的方式，但传统的softmax路由可能导致专家使用不均衡以及空间上碎片化的分配。我们提出了ROAM（Region-graph OptimAl-transport Mixture-of-experts，区域图最优传输混合专家），这是一种空间感知的MoE-MIL聚合器，通过容量受限的熵正则化最优传输将区域标记路由到注意力池化专家。ROAM首先将密集的补丁包压缩为局部区域标记，因此路由是在组织邻域上而非孤立的补丁上进行的。然后，它使用Sinkhorn最优传输……（原文摘要在此处截断）

    arXiv:2612.18876v1 Announce Type: cross  Abstract: Multiple Instance Learning (MIL) is the standard framework for gigapixel whole-slide image (WSI) classification in computational pathology. However, many MIL aggregators compress heterogeneous tissue regions through shared or globally parameterised pathways, limiting their ability to separate distinct diagnostic evidence within a slide. Mixture-of-Experts (MoE) models offer a natural way to specialise across heterogeneous regions, but conventional softmax routing can lead to imbalanced expert use and spatially fragmented assignments. We propose ROAM (Region-graph OptimAl-transport Mixture-of-experts), a spatially aware MoE-MIL aggregator that routes region tokens to attention-pooling experts through capacity-constrained entropic optimal transport. ROAM first compresses dense patch bags into local region tokens, so routing is performed over tissue neighbourhoods rather than isolated patches. It then uses Sinkhorn optimal transport with 
    
[^19]: 迈向分布鲁棒的决策导向学习

    Toward Distributionally Robust Decision-Focused Learning

    [https://arxiv.org/abs/2612.18873](https://arxiv.org/abs/2612.18873)

    该论文提出了一种分布鲁棒的决策导向学习框架，利用经验Sinkhorn散度作为非一致性分数对学习到的条件分布进行共形校准以构造Wasserstein模糊集，在有限样本下提供边际覆盖率保证并实现端到端任务感知训练，从而增强下游决策对模型误差的鲁棒性。

    

    决策导向学习通常依赖于点预测或在单一学习到的分布下进行决策，这使得下游决策容易受到模型误差的影响。我们提出了一个面向决策导向学习的分布鲁棒框架，该框架学习一个条件分布，并通过共形校准在其周围构造Wasserstein模糊集。我们采用经验Sinkhorn散度作为非一致性分数，并对熵正则化和有限样本估计误差进行了修正。在可交换性和适当的集中性假设下，所得到的Wasserstein-1和平方Wasserstein-2模糊集以有限样本边际覆盖率包含真实的条件分布。在覆盖事件发生时，鲁棒目标函数给出真实条件期望任务损失的上界。我们在正则性条件下推导了穿越校准和下游优化的梯度，从而实现端到端的任务感知训练。投资组合...（摘要在此处被截断）

    arXiv:2612.18873v1 Announce Type: cross  Abstract: Decision-focused learning often relies on point predictions or decides under a single learned distribution, leaving downstream decisions vulnerable to model error. We propose a distributionally robust framework for decision-focused learning that learns a conditional distribution and conformally calibrates a Wasserstein ambiguity set around it. We use empirical Sinkhorn divergences as nonconformity scores, with corrections for entropic regularization and finite-sample estimation error. Under exchangeability and suitable concentration assumptions, the resulting Wasserstein-1 and squared Wasserstein-2 ambiguity sets contain the true conditional distribution with finite-sample marginal coverage. On the coverage event, the robust objective upper-bounds the true conditional expected task loss. We derive gradients through calibration and downstream optimization under regularity conditions, enabling end-to-end task-aware training. Portfolio al
    
[^20]: 储层计算中稳定性与表达性的平衡

    Balancing Stability and Expressivity in Reservoir Computing

    [https://arxiv.org/abs/2612.18872](https://arxiv.org/abs/2612.18872)

    该论文引入四种储层表达性度量指标（空间、速率、频谱和秩多样性），并建立收缩条件与多样性崩塌准则两个理论保证，从表达性角度补充了仅基于稳定性的预测性能分析。

    

    储层计算已成为预测动力学过程的有效框架，但我们对储层结构、动力学与预测精度之间关系的理解仍不完整。现有理论主要通过一致性和广义同步等概念强调稳定性，然而仅凭一致性并不能完全解释预测性能。为了补充基于稳定性的分析，我们引入了四种储层表达性的度量指标（空间多样性、速率多样性、频谱多样性和秩多样性），这些指标有助于量化储层对共同输入的响应多样性。随后，我们为一致性和响应多样性建立了两个相关的理论保证：收缩条件和多样性崩塌准则。其中，收缩条件取决于储层的有效增益，即其内部网络放大扰动的强弱程度，而多样性崩塌准则则……（原文摘要在此处截断）

    arXiv:2612.18872v1 Announce Type: new  Abstract: Reservoir computing has emerged as an effective framework for forecasting dynamical processes, yet our understanding of the relationship between reservoir structure, dynamics, and predictive accuracy remains incomplete. Existing theory primarily emphasizes stability through concepts such as consistency and generalized synchronization, yet consistency alone does not fully explain forecasting performance. To complement stability-based analyses, we introduce four measures of reservoir expressivity (spatial, rate, spectral, and rank diversity) that help quantify the diversity of reservoir responses to a common input. We then establish two related theoretical guarantees for consistency and response diversity: a contraction condition and a diversity-collapse criterion. The contraction condition depends on the reservoir's effective gain, how strongly its internal network can amplify perturbations, whereas the diversity-collapse criterion depend
    
[^21]: CyPRESS：基于结构化稀疏表示的工业控制系统高效鲁棒异常检测方法

    CyPRESS: Efficient and Robust Anomaly Detection for Industrial Control Systems with Structurally Sparse Representations

    [https://arxiv.org/abs/2612.18867](https://arxiv.org/abs/2612.18867)

    提出CyPRESS方法，通过训练工业控制系统过程的结构化稀疏表示，在模型规模比全连接神经网络小1000倍的情况下实现相似的异常检测性能，同时提升了效率、可解释性和抗规避攻击的鲁棒性。

    

    为了检测和防范工业控制系统（ICS）中的有害行为，研究人员已提出多种基于机器学习的方法来检测时序过程数据中的异常。这些方法通常使用全连接神经网络，虽然检测效果良好，但效率低下、难以解释，且容易受到规避攻击。为克服这些问题，我们提出了CyPRESS，一种新颖的基于机器学习的方法，用于训练工业控制系统过程的结构化稀疏表示。与全连接神经网络相比，CyPRESS所需的参数要少得多（即稀疏），并且只针对预先指定的特征间关系训练参数（即结构化）。在三个工业控制系统上的评估中，我们将CyPRESS与全连接神经网络进行比较，结果表明：（i）它在模型规模远更小的情况下（例如小1000倍）提供了相似的检测性能，（ii）它改进了异常归因能力。

    arXiv:2612.18867v1 Announce Type: cross  Abstract: To detect and prevent harmful behaviors in industrial control systems (ICS), researchers have proposed several machine-learning-based approaches that detect anomalies in time-series process data. Often these approaches use fully-connected neural networks, which are effective for detection but are inefficient, difficult to interpret, and susceptible to evasion attacks. To overcome these problems, we propose CyPRESS, a novel machine-learning-based approach that trains structurally sparse representations of ICS processes. Compared to fully-connected neural networks, CyPRESS requires far fewer parameters (i.e., sparse) and only trains parameters for pre-specified inter-feature relationships (i.e., structured). In an evaluation across three ICS, we compare CyPRESS to fully-connected neural networks and show that it (i) provides similar detection performance with far smaller models (e.g., 1000$\times$ smaller), (ii) improves anomaly attribut
    
[^22]: 基于几何编码的全物理信息神经算子学习求解逆Helmholtz散射问题

    Fully Physics-Informed Neural Operator Learning for Inverse Helmholtz Scattering with Geometry Encoding

    [https://arxiv.org/abs/2612.18853](https://arxiv.org/abs/2612.18853)

    该工作提出一种完全基于物理信息的神经算子学习方法，通过几何编码与Neumann边界条件施加来学习散射波场映射，并利用模型的可微性以梯度下降优化几何编码，从而求解逆Helmholtz散射问题。

    

    这项工作完全依赖物理信息学习范式来训练一个经典二维波散射问题的代理模型，然后利用这个可微模型求解相应的逆问题。所提出的测试案例是定义在二维方形域上的Helmholtz方程，域中包含两个具有给定几何形状的散射体。采用先前工作中开发的方法对几何形状进行编码，并沿散射体轮廓光滑地施加齐次Neumann边界条件。训练一个神经算子来学习从散射体配置到散射波场的映射，该映射覆盖连续的可容许几何空间。利用所学习算子的可微性，通过对几何编码进行梯度下降优化来求解逆问题。该模型在不同几何形状的散射体上进行了评估，这些散射体可以位于域内的任意位置，包括训练期间见过的几何形状或未见过的几何形状。

    arXiv:2612.18853v1 Announce Type: new  Abstract: This work relies solely on the physics-informed learning paradigm to train a surrogate model for a classical 2D wave scattering problem and then use this differentiable model to solve the corresponding inverse problem. The test case proposed is a Helmholtz equation defined on a 2D square domain with two scatterers with given geometry. A method developed in previous works is used to encode the geometry and smoothly enforce the homogeneous Neumann boundary condition along their contours. A neural operator is trained to learn the mapping from scatterer configurations to the scattered wavefield over a continuous space of admissible geometries. The differentiability of the learned operator is exploited to solve the inverse problem with gradient descent optimization of the geometry encodings. It is evaluated on different geometries of scatterer that can have any positions on the domain, geometries seen during training or unseen geometries: sca
    
[^23]: GReDI：基于条件异构图扩散的关系数据库缺失值插补

    GReDI: Relational Database Imputation via Conditional Heterogeneous Graph Diffusion

    [https://arxiv.org/abs/2612.18850](https://arxiv.org/abs/2612.18850)

    本文提出了首个基于条件异构图扩散的生成式框架 GReDI，用于关系数据库的缺失值插补，通过动态观测感知扩散、表内属性依赖建模与分布对齐等核心模块，有效解决了跨表依赖捕捉、复杂关系拓扑学习以及分布对齐与插补质量权衡等关键挑战。

    

    关系数据库（RDB）因通过主外键关系连接多张表来表示结构化表格数据而受到越来越多的关注。尽管预测学习近年来取得了进展，但关系数据库的缺失值插补在很大程度上仍未被充分研究。与单表插补不同，关系数据库插补面临若干独特的挑战，包括跨表依赖关系的捕捉、复杂关系拓扑的学习，以及分布对齐与插补质量之间的权衡。为应对这些挑战，我们提出了首个用于关系数据库插补的生成式条件异构图学习框架，即基于条件异构图扩散的关系数据库插补方法，简称 GReDI。具体而言，我们提出的 GReDI 包含三个核心子模块：（1）动态观测感知扩散，（2）表内属性依赖建模，以及（3）分布插补（摘要在此处截断）。

    arXiv:2612.18850v1 Announce Type: new  Abstract: Relational databases (RDBs) have attracted increasing attention for representing structured tabular data through multiple tables connected by primary-foreign key relations. Despite recent advances in predictive learning, RDB missing value imputation remains largely unexplored. Unlike single-table imputation, RDB imputation faces several unique challenges, including cross-table dependency capture, complex relational topology learning, and the trade-off between distribution alignment and imputation quality. To address these challenges, we propose the first generative and conditional heterogeneous graph learning framework for relational database imputation, namely conditional heterogeneous Graph diffusion based Relational Database Imputation, dubbed GReDI. Specifically, our proposed GReDI contains three core submodules, including (1) dynamic observation-aware diffusion, (2) intra-table attribute dependency modeling, and (3) distribution-imp
    
[^24]: ImIBR：面向不完整模态鲁棒多模态学习的模态间信息瓶颈重建框架

    ImIBR: Inter-modal Information Bottleneck Reconstruction Framework for Robust Multimodal Learning with Incomplete Modalities

    [https://arxiv.org/abs/2612.18843](https://arxiv.org/abs/2612.18843)

    该论文提出了一种创新的模态间信息瓶颈重建框架ImIBR，将每个缺失模态与每个完整模态配对成组并生成信息向量，以模态间信息瓶颈为原则性目标指导模态缺失场景下的鲁棒多模态学习。

    

    多模态学习通过整合来自不同模态的互补信息取得了显著的成功。然而，在现实场景中，由于传感器故障和数据损坏，多模态数据经常发生缺失，严重降低了模型性能。现有方法仅仅关注从可用模态中合成缺失模态，而没有利用模态间互信息来进行模态重建。为了解决这一局限性，我们提出了一种创新的模态间信息瓶颈重建框架，该框架利用模态间信息瓶颈作为一个有原则性的优化目标，来指导模态缺失场景下的鲁棒多模态学习。与传统的基于重建的方法不同，ImIBR将每个缺失模态与每个完整模态进行配对，将每一对视为一个组，并生成相应的信息向量用于缺失模态的重建。

    arXiv:2612.18843v1 Announce Type: new  Abstract: Multimodal learning has achieved remarkable success by integrating complementary information from diverse modalities. However, in real-world scenarios, multimodal data are often missing due to sensor failures, data corruption, severely degrading model performance. Existing methods merely focus on synthesizing the missing modality from the available modalities, without adopting inter-modal mutual information for modality reconstruction.To tackle this limitation, we propose an innovative \textbf{Inter-modal Information Bottleneck Reconstruction (ImIBR)} framework that leverages inter-modal information bottleneck as a principled objective to guide robust multimodal learning under modality missing scenarios. Unlike conventional reconstruction-based methods, ImIBR pairs each missing modality with each complete modality, treats each pair as a group, and generates a corresponding information vector for missing modality reconstruction. Specifica
    
[^25]: 面向有限步生成式ODE的推理时钟学习

    Learning Inference Clocks for Finite-Step Generative ODEs

    [https://arxiv.org/abs/2612.18839](https://arxiv.org/abs/2612.18839)

    提出GICO离线方法，通过学习归一化流时间密度形式的推理时钟来优化固定生成器和求解器下生成式ODE有限步采样的评估点分配，无需额外生成器评估即可将时间误差最多降低10.0%、Kabsch RMSD降低5.4-7.9%。

    

    从生成式ODE进行有限步采样取决于求解器在何处评估冻结的向量场。我们提出了生成式推理时钟优化（GICO），这是一种在生成器和求解器固定的情况下进行效用感知分配的离线方法。时钟是一个归一化的流时间密度，其逆累积分布函数在给定的评估预算下产生评估网格。一个拟合于已完成求解效用的代理模型对参考密度进行加权，以锚定一个以上下文、求解器和预算为条件的策略。该策略引导正则化细化，无需进一步的生成器评估或通过生成器进行微分。一个精确的有限预算伴随恒等式将求解器缺陷与终端效用联系起来；平滑渐近性则激发了一个单独的分配代理模型。实验涵盖时间序列、分子3D坐标和图像。相对于均匀网格，时间误差最多降低10.0%，Kabsch RMSD降低5.4-7.9%。确定性GICO实现了（摘要在此处截断）

    arXiv:2612.18839v1 Announce Type: new  Abstract: Finite-step sampling from generative ODEs depends on where a solver evaluates the frozen vector field. We present the Generative Inference Clock Optimization (GICO), an offline method for utility-aware allocation with the generator and solver fixed. A clock is a normalized flow-time density whose inverse CDF yields a grid at the requested evaluation budget. A surrogate fitted to completed-solve utility weights reference densities to anchor a policy conditioned on context, solver, and budget. It guides regularized refinement without further generator evaluations or differentiation through the generator. An exact finite-budget adjoint identity links solver defects to terminal utility; smooth asymptotics motivate a separate allocation surrogate. Experiments cover temporal sequences, molecular 3D coordinates, and images. Temporal errors decrease by up to 10.0% and Kabsch RMSD by 5.4-7.9% relative to uniform grids. Deterministic GICO attains 
    
[^26]: 分布偏移下的因果公平性：不变类

    Causal Fairness under Distribution Shifts: Invariance Classes

    [https://arxiv.org/abs/2612.18836](https://arxiv.org/abs/2612.18836)

    该论文提出因果不变类框架，刻画了在分布偏移下因果公平的线性预测器何时仍保持公平：当敏感属性对中介变量的平均效应被保持时可采纳性得以维持，否则以线性方式失效。

    

    机器学习中的公平性保证通常是在固定的数据生成环境中建立的。然而，模型会被部署于不同的组织、地区和时期，其数据生成机制可能发生变化。我们探讨的问题是：在源环境中因果公平的预测器在何种条件下能在分布偏移下保持公平。在标准公平模型中，我们在业务必要性考量的框架下，将无差别待遇和无差别影响的缺失形式化为敏感属性对预测的直接与间接因果效应的消失。我们证明，每个可采纳的线性预测器要么舍弃中介变量，要么消除敏感属性对中介变量的平均效应，并引入因果不变类来刻画哪些分布偏移能够保持可采纳性。前者在任何偏移下均保持可采纳，后者恰好在该平均效应被保持时保持可采纳，否则以线性方式失效。由于该平均…（摘要原文在此处截断）

    arXiv:2612.18836v1 Announce Type: new  Abstract: Fairness guarantees in machine learning are typically established in a fixed data-generating environment. Yet models are deployed across organizations, regions and time with possibly changing data-generating mechanisms. We ask when a predictor that is causally fair in a source environment remains fair under distribution shift. In the standard fairness model, we formalize the absence of disparate treatment and disparate impact, under business necessity considerations, as vanishing direct and indirect causal effects of a sensitive attribute on the prediction. We show that every admissible linear predictor either discards the mediator or removes the average effect of the sensitive attribute on it, and introduce causal invariance classes to characterize which shifts preserve admissibility. The former remain admissible under every shift, the latter exactly when this average effect is preserved, failing linearly otherwise. Since this average d
    
[^27]: 核采样概率的紧致界：算法、计算复杂性与可认证的大语言模型采样

    Sharp Nucleus Probability Bounds: Algorithms, Hardness, and Certified LLM Sampling

    [https://arxiv.org/abs/2612.18824](https://arxiv.org/abs/2612.18824)

    该论文在输出权重不确定的前提下为核采样建立了可认证的紧致概率界：独立有理区间情形可在 $O(n\log(n+1))$ 时间内联合计算所有词元的紧致下界概率，并证明了相关阈值问题是 NP 完全的，同时在仿射质量情形给出多项式时间的精确上下概率与可认证的 LLM 采样规则。

    

    在所有输出权重尚未完全已知之前，核采样器输出分布的多少部分能够被认证？在核采样中，同一组不确定的权重同时决定了词元的秩排序、覆盖总概率质量比例 $\rho$ 的最短前缀，以及该前缀上的归一化因子。对于正的独立有理区间，我们以 $O(n\log(n+1))$ 次算术与比较运算和 $O(n)$ 的存储空间，联合计算出所有词元的紧致下界概率。最小化保留质量，以及最大化某个指定的、被普遍保留的固定质量词元的概率，对于每个固定的有理数 $0<\rho<1$ 都构成 NP 完全的阈值问题。对于给定有理多面体上的仿射概率质量，当每个候选边界所涉及的未解决秩比较数量有界时，精确的上下概率可以在多项式时间内计算。我们区分了连续概率与整数票数（抽签计数）两种情形，并给出了两者各自……（摘要原文在此处截断）

    arXiv:2612.18824v1 Announce Type: new  Abstract: How much of a nucleus sampler's output law can be certified before all output weights are known? In nucleus sampling, the same uncertain weights determine the rank order, the shortest prefix covering a fraction $\rho$ of total mass, and the normalizer on that prefix. For positive independent rational intervals, we compute every sharp lower token probability jointly in $O(n\log(n+1))$ arithmetic and comparison operations using $O(n)$ storage. Minimizing the retained mass and maximizing the probability of a specified universally retained fixed-mass token give NP-complete threshold problems for every fixed rational $0 < \rho < 1$. For affine masses on a supplied rational polytope, exact lower and upper probabilities are polynomial-time computable when each candidate boundary has a bounded number of unresolved rank comparisons. We distinguish continuous probabilities from integer ticket counts and give exact sampling rules under their respec
    
[^28]: 未标记状态何时能改进马尔可夫预测？

    When Do Unlabeled States Improve Markov Prediction?

    [https://arxiv.org/abs/2612.18822](https://arxiv.org/abs/2612.18822)

    该论文精确刻画了未标记独立状态对马尔可夫预测的作用：只有当未标记状态数量达到转移数量的线性量级（U=Ω(T)）时极小化极大风险才能降至1/T量级，且在二元模型中，对所有链最优的预测器在iid源上需付出对数级惩罚。

    

    学习者观察平稳马尔可夫轨迹，并预测从平衡分布中独立抽取的状态的后续状态。对于一条包含 $T$ 次转移的二元轨迹，以及 $U$ 个未观察到后续状态的独立状态，在没有混合保证的情况下，极小化极大超额对数损失的量级为 $[1+\max\{0,\log(T/(1+U))\}]/T$。仅当 $U=\Omega(T)$ 时，该风险随 $T$ 增长的量级为 $1/T$。对于三个或更多状态的情形，即使给定精确的平稳分布，极小化极大率在常数意义下也保持不变。我们针对多路径情形以及收缩间隙具有已知下界 $\gamma\in[0,1/2]$ 的情形给出了匹配的有限样本界。在二元模型中，对所有链最优的预测器在独立同分布源上会付出对数级的惩罚。我们确定了该惩罚如何随未标记状态的数量以及在全类上允许的风险而变化。

    arXiv:2612.18822v1 Announce Type: cross  Abstract: A learner observes stationary Markov trajectories and predicts the successor of an independent state drawn at equilibrium. For one binary trajectory of $T$ transitions and $U$ independent states observed without successors, the minimax excess log loss is of order $[1+\max\{0,\log(T/(1+U))\}]/T$ without a mixing guarantee. This risk has order $1/T$ exactly when $U=\Omega(T)$ as $T$ grows. For three or more states, even the exact stationary distribution leaves the minimax rate unchanged up to constants. We give matching finite-sample bounds for multiple paths and for contraction gaps bounded below by a known $\gamma\in[0,1/2]$. In the binary model, a predictor optimal over all chains pays a logarithmic penalty on iid sources. We determine how the penalty varies with the number of unlabeled states and the risk allowed on the full class.
    
[^29]: 调度还是不调度：一种用于带拒绝的在线调度的简单学习增强算法

    To Schedule or Not to Schedule: A Simple Learning-Augmented Algorithm for Online Scheduling with Rejections

    [https://arxiv.org/abs/2612.18804](https://arxiv.org/abs/2612.18804)

    本文提出一种带拒绝的在线调度学习增强算法，利用连续信任参数根据不可靠的接受/拒绝预测调整拒绝阈值，当预测准确时竞争比接近 2 - 1/m，突破了经典算法的 1+φ 界限。

    

    我们考虑经典的同构并行机上带拒绝的在线调度问题，目标是最小化最大完工时间与总拒绝罚金之和。采用学习增强框架，我们研究了质量未知的预测如何改善算法性能。我们引入了一种新颖的预测模型：每个作业到达时都附带一个不可靠的二值建议，提示接受或拒绝该作业。基于此模型，我们提出了一种算法，该算法使用连续的信任参数根据所提供的预测来调整拒绝阈值。我们证明了这些预测具有自然的误差度量，并由此产生强有力的性能保证。具体而言，我们的分析证明，当预测完全准确且被完全信任时，该算法的竞争比接近 2 - 1/m，这在对接收作业采用列表调度策略的算法中是最优的，突破了经典的 1+φ 界限。

    arXiv:2612.18804v1 Announce Type: cross  Abstract: We consider the classical online scheduling problem with rejections on identical parallel machines to minimize the sum of makespan and total rejection penalty. Adopting a learning-augmented framework, we investigate how predictions of unknown quality can improve performance. We introduce a novel prediction model where each job arrives with an unreliable binary suggestion to either accept or reject it. Based on this model, we propose an algorithm that uses a continuous trust parameter to adjust the rejection threshold according to the provided prediction. We show that these predictions admit natural error measures that yield strong performance guarantees. Specifically, our analysis proves that when predictions are perfectly accurate and fully trusted, the competitive ratio of the algorithm approaches $2 - 1/m$, which is optimal among algorithms that list-schedule the accepted jobs, improving upon the classical $1+\phi$ barrier that is t
    
[^30]: 机器学习能从比特币次日涨跌方向中学到什么？

    What Can Machine Learning Learn About Bitcoin's Next-Day Direction?

    [https://arxiv.org/abs/2612.18797](https://arxiv.org/abs/2612.18797)

    该研究使用币安现货数据的25个因果特征，在严格的滚动前推协议下系统比较20种机器学习模型预测比特币次日涨跌方向，发现方向预测能力微小且脆弱，样本外AUC仅约0.5，复杂模型表现并不优于随机猜测。

    

    我们每小时预测比特币未来24小时收益率的符号，使用来自币安现货数据的25个因果性价格、波动率和订单流特征。我们比较了来自八个家族的20个监督学习器：惩罚逻辑回归、判别分析、最近邻、线性核和核SVM、单棵决策树、装袋树和提升树、多层感知机以及GRU。我们还纳入了AR、卡尔曼滤波、k-means和动量基线。每个模型在2019-2022年（开发期）的清洗季度滚动前推验证中以相同的预算进行调参。冻结的协议随后在2023-2026年（最终样本外）仅运行一次。方向性预测能力微小且脆弱。合并测试AUC介于0.49和0.54之间，准确率最多52%，没有任何模型在对数损失上胜过恒定预测。最佳开发模型RBF SVM（AUC 0.539）在样本外降至0.503。灵活的学习器在样本内可达到0.7-1.0的AUC，但其表现并不优于随机猜测……

    arXiv:2612.18797v1 Announce Type: new  Abstract: We forecast the sign of Bitcoin's next-24-hour return every hour, using 25 causal price, volatility and order-flow features from Binance spot data. We compare 20 supervised learners from eight families: penalised logistic regression, discriminant analysis, nearest neighbours, linear and kernel SVMs, a single tree, bagged and boosted trees, multilayer perceptrons and a GRU. We also include AR, Kalman-filter, $k$-means and momentum baselines. Every model is tuned with the same budget inside a purged quarterly walk-forward over 2019--2022 (development). The frozen protocol is then run once on 2023--2026 (final out-of-sample). Directional skill is small and fragile. Pooled test AUCs lie between 0.49 and 0.54, accuracy is at most 52%, and no model beats a constant forecast in log loss. The best development model, an RBF SVM (AUC 0.539), falls to 0.503 out of sample. Flexible learners reach in-sample AUCs of 0.7--1.0 yet do no better than a ri
    
[^31]: KCert：一个经过验证的 GPU 内核优化编译器

    KCert: A Verified Optimizing Compiler for GPU Kernels

    [https://arxiv.org/abs/2612.18795](https://arxiv.org/abs/2612.18795)

    KCert 是一个经形式化验证的 MLIR-to-MLIR GPU 内核优化编译器，它让不可信的 AI 智能体通过组合在 Rocq 中被证明的编译遍来安全地搜索高性能内核，并保证每个被接受的内核内存安全、无数据竞争，且对契约允许的所有输入与参考实现逐位一致或在已证明的误差界内一致。

    

    AI 智能体正日益被用于生成和优化机器学习系统所依赖的 GPU 内核。然而，这些内核的正确性通常仅通过对采样输入的数值测试来验证，而不正确的内核往往也能通过这类测试；同时，现有的等价性检查器只能逐个验证已完成的内核，且仅适用于固定的问题规模。我们提出了 KCert，一个经过形式化验证的 MLIR 到 MLIR 的 GPU 编译器，其中不可信的智能体通过组合经过验证的编译遍来搜索高性能内核，每个编译遍均在 Rocq 中针对形式化的 GPU 执行模型进行一次性证明。KCert 可在毫秒级内检查某个编译遍是否适用，无需编译或运行内核。每一个被接受的内核都是内存安全且无数据竞争的，并且对于其契约所允许的所有输入，它与参考实现逐位一致或在已证明的误差范围内一致。我们使用 KernelBench 中的 250 个内核引导 KCert 的编译遍库，共生成了 96 个经过验证的编译遍。

    arXiv:2612.18795v1 Announce Type: cross  Abstract: AI agents are increasingly used to generate and optimize the GPU kernels on which ML systems depend. The correctness of these kernels is established only through numerical tests on sampled inputs, which incorrect kernels frequently pass, while existing equivalence checkers verify each finished kernel separately and only for fixed problem sizes. We present KCert, a verified MLIR-to-MLIR GPU compiler in which untrusted agents search for high-performance kernels by composing verified passes, each proved once in Rocq against a formal GPU execution model. KCert checks if a pass applies in milliseconds, without compiling or running the kernel. Every accepted kernel is memory-safe and race-free, and it matches its reference bit for bit or within a proved error bound for all inputs that its contract admits. We bootstrap KCert's pass library with 250 kernels from KernelBench, generating a total of 96 verified passes. We show that, with these pa
    
[^32]: 光子处理器上的机器学习分子动力学

    Machine-learned molecular dynamics on a photonic processor

    [https://arxiv.org/abs/2612.18783](https://arxiv.org/abs/2612.18783)

    该研究首次在商用光子处理器上运行机器学习分子动力学模拟，证明从基础模型蒸馏而来的神经网络势能以统计噪声级别的精度复现CPU结果，为快速、低能耗的分子模拟开辟了新途径。

    

    机器学习原子间势在分子动力学模拟中可达到接近量子力学的精度，但每个飞秒时间步都需要对神经网络进行一次完整评估，这限制了可模拟的时间尺度。光子处理器有望实现快速且低能耗的矩阵乘法运算，然而目前尚不清楚在这种“每一步的输出都成为下一步输入”的模拟中，能否容忍光子处理器固有的模拟误差，以及可能获得多大的加速效果。本文在首批商用光子处理器之一上运行了基于神经网络势的分子动力学模拟，研究体系包括水团簇中的质子转移、固态电解质中的锂离子扩散以及一个关环反应。从基础模型蒸馏而来、适配光子处理器运算的神经网络，在结构、动力学和自由能方面均能复现相同网络在CPU上的结果，大部分误差在统计噪声范围之内。研究表明，当前光子硬件的精度能够满足误差要求。

    arXiv:2612.18783v1 Announce Type: cross  Abstract: Machine-learned interatomic potentials give near-quantum accuracy in molecular dynamics, but every femtosecond time step requires a full network evaluation, which limits the accessible timescales. Photonic processors promise fast and energy-efficient matrix products, yet it is unknown whether simulations, in which every output becomes the next input, tolerate their analog errors, and what speed-up can potentially be expected. Here we run molecular dynamics with neural-network potentials evaluated on one of the first commercially available photonic processors, for proton transfer in a water cluster, lithium diffusion in a solid electrolyte and a ring-closing reaction. Networks distilled from foundation models into the operations of the photonic processor reproduce the structure, dynamics and free energies of the same networks on a CPU, mostly within statistical noise. We show that the precision of current photonic hardware meets the err
    
[^33]: 含有环路线性结构因果模型中的因果效应可识别性

    Causal Effect Identifiability in Linear Structural Causal Models with Cycles

    [https://arxiv.org/abs/2612.18781](https://arxiv.org/abs/2612.18781)

    本文系统研究了含定向环的线性结构因果模型中直接因果效应的可识别性，给出了完全观测非高斯噪声模型的全局可识别性充分必要图条件与含潜变量模型的一般可识别性充分条件，并证明高斯模型中单个环路即会导致不可识别。

    

    我们研究了在含有定向环路的线性结构因果模型中，如何从观测数据识别直接因果效应的可识别性问题。尽管现有的大多数可识别性结果都集中于无环模型，本工作针对的是有环的情形。我们首先考虑完全观测、且外生噪声为独立非高斯分布的模型。我们建立了全局可识别性的充分必要图条件，并对当完整模型不可识别时仍然保持可识别的直接因果效应给出了完整刻画。随后，我们将分析扩展至含潜变量的模型，推导出了一般可识别性的充分条件，并刻画了其中可识别的直接因果效应。最后，对于高斯模型，我们证明即使仅存在一个定向环，通常也会导致不可识别性。特别地，在测度为零的参数集之外，存在无穷多组不同的边权重赋值具有相同的……（原文摘要在此处截断）

    arXiv:2612.18781v1 Announce Type: new  Abstract: We study the identifiability of direct causal effects from observational data in linear structural causal models with directed cycles. Whereas most existing identifiability results focus on acyclic models, this work addresses the cyclic setting. We first consider fully observed models with independent, non-Gaussian exogenous noises. We establish necessary and sufficient graphical conditions for global identifiability and provide a complete characterization of the direct causal effects that remain identifiable when the full model is not. We then extend our analysis to models with latent variables. We derive sufficient conditions for generic identifiability and characterize the identifiable direct causal effects. Finally, for Gaussian models, we show that even a single directed cycle generically results in non-identifiability. In particular, outside a measure-zero parameter set, infinitely many distinct edge-weight assignments with the sam
    
[^34]: 分布偏移下随机偏微分方程DeepONet代理模型的预解式预条件保形预测

    Resolvent-Preconditioned Conformal Prediction for DeepONet Surrogates of Stochastic Partial Differential Equations under Distribution Shift

    [https://arxiv.org/abs/2612.18771](https://arxiv.org/abs/2612.18771)

    该论文提出一种利用泊松预解式对物理方程残差进行预条件处理的保形预测框架，使DeepONet代理模型在分布偏移下无需分布外标签和集成模型即可获得具有覆盖率保证、并能分离偶然与认知不确定性的不确定性量化。

    

    我们提出了一种针对分布偏移下随机偏微分方程深度算子网络代理模型的物理残差保形预测框架。当偏移后的误差超出训练范围的截断阈值时，数据驱动的保形包装器会失去覆盖率保证；而直接使用原始残差则会放大高频振荡，并将外力项与偏差混杂在一起。在外力元数据已知的假设下，我们通过离散正弦变换，利用常系数泊松预解式对方程残差进行预条件处理，在空间上进行两次积分，从而在能量空间中跟踪解的误差，且部署时无需分布外的解标签。将该预解式与矩解耦的DeepONet以及最后一层的Laplace方差相结合，无需集成模型即可分离偶然不确定性与认知误差；同时，可选的弱形式Galerkin更新可以改进稀疏传感器条件下的预测。我们针对椭圆扩散情形证明了双侧能量等价性，并给出了重构误差的界。（注：原文摘要在此处被截断）

    arXiv:2612.18771v1 Announce Type: new  Abstract: We propose a physics-residual conformal prediction framework for Deep Operator Network (DeepONet) surrogates of stochastic partial differential equations under distribution shift. Data-driven conformal wrappers lose coverage when shifted errors exceed training-range cutoffs, whereas raw residuals amplify high-frequency oscillations and mix forcing with bias. Assuming known forcing metadata, we precondition equation residuals with a constant-coefficient Poisson resolvent via the discrete sine transform, integrating twice spatially to track solution error in energy space without out-of-distribution solution labels at deployment. Pairing this resolvent with a moment-decoupled DeepONet and last-layer Laplace variance separates aleatoric scatter from epistemic error without ensembles, while optional weak-form Galerkin updates refine sparse-sensor predictions. We prove two-sided energy equivalence for elliptic diffusion, bound reconstruction a
    
[^35]: 相关性滤波器在筛选有效特征时的失效

    Failure of Correlation Filters in Selecting Contributing Features

    [https://arxiv.org/abs/2612.18768](https://arxiv.org/abs/2612.18768)

    本文揭示了基于相关性阈值筛选特征的缺陷——合并数据的相关性可能与每个分区的相关性符号相反，从而误删真正有效的特征，并推导出该现象发生的理论条件，在17个真实数据集上得到验证。

    

    许多从业者在进行特征选择时，会通过与目标变量的相关性设定阈值来筛选特征。然而，有时一个特征即使在被划分成多个分区（组）后，每个分区的相关性都高于阈值，其合并后的相关性却可能无法通过阈值。这可能使我们忽略一个对估计目标变量有实际作用的特征。合并后的相关性甚至可能与每个分区的相关性符号相反。本文推导了这种现象发生时的条件，并在17个真实数据集上进行了实验：在测试的所有阈值下，有8个特征在分区合并后符号发生改变，且将分区标签加入线性模型后，测试误差降低了1.2至3.4倍。

    arXiv:2612.18768v1 Announce Type: new  Abstract: Many practitioners select features by thresholding their correlation with the target. However, a feature may sometimes not cross the threshold even when, after the data is split into partitions (groups), each partition has a correlation above the threshold. This could make us ignore a feature that plays a role in estimating the target. The pooled correlation can even take the opposite sign of every partition. This paper derives a condition for when this happens and experiments with 17 real datasets: 8 features change sign when the partitions are pooled, at every threshold tested, and adding the partition label to a linear model lowers the test error by 1.2 to 3.4 times.
    
[^36]: 基于量子信道退化的扩散模型：在口腔癌图像中的应用

    A diffusion model based on quantum-channel corruption: Application to oral cancer images

    [https://arxiv.org/abs/2612.18757](https://arxiv.org/abs/2612.18757)

    该论文提出一种以单量子比特退极化信道作为前向退化过程的量子启发扩散模型，并结合冷扩散框架的恢复算法应用于口腔癌图像合成，以解决医学影像数据稀缺问题。

    

    严重的数据稀缺性和高度的形态异质性阻碍了深度学习模型在医学影像中的训练。标准扩散模型几乎完全依赖加性高斯噪声；我们研究了传统上被视为当前量子计算机中障碍的量子噪声，能否作为一种具有物理动机的退化机制用于生成式合成。我们提出了一种量子启发的扩散模型，其前向过程模拟逐像素的单量子比特退极化信道，并与高斯基线模型在口腔癌图像上进行比较。由于这种退化是离散的、随机的且依赖像素的，它缺乏可分离的加性残差，因此标准的高斯采样器不适用；为此，我们在逆向过程中采用了冷扩散框架中的两种恢复算法。为应对数据稀缺问题，两种模型使用相同的U-Net骨干网络，该网络在6,266张一般性口内图像上进行了预训练。

    arXiv:2612.18757v1 Announce Type: cross  Abstract: Severe data scarcity and high morphological heterogeneity hinder the training of deep learning models for medical imaging. Standard diffusion models rely almost exclusively on additive Gaussian noise; we investigate whether quantum noise, traditionally viewed as an obstacle in current quantum computers, can serve as a physically motivated degradation mechanism for generative synthesis. We introduce a quantum-inspired diffusion model whose forward process simulates a pixelwise single-qubit depolarizing channel, and compare it with a Gaussian baseline on oral cancer images. Because this corruption is discrete, stochastic and pixel-dependent, it lacks a separable additive residual, so standard Gaussian samplers do not apply; we therefore adapt two restoration algorithms from the Cold Diffusion framework for the reverse process. To address data scarcity, both models use the same U-Net backbone, pre-trained on 6,266 general intraoral images
    
[^37]: 基于校正器的扩散后验采样

    Corrector-Based Diffusion Posterior Sampling

    [https://arxiv.org/abs/2612.18747](https://arxiv.org/abs/2612.18747)

    提出了一种无需粒子系统的基于校正器的扩散后验采样框架，通过端点一致的退火路径和参数化不变的朗之万能量几何，克服了传统DPS方法在多峰逆问题上出现的分支平均、死区和脱离流形跳变等失效模式。

    

    我们提出了一种基于校正器的扩散先验后验采样框架，该框架无需交互式或加权粒子系统。与将即插即用的 $x_0$ 引导视为近似的后验传输不同，我们利用该替代模型构建端点一致的退火路径，并依靠稳定的朗之万校正器来实现平衡分布。关键对象是替代路径上的条件朗之万几何：校正动力学的无穷小扰动定义了一个与参数化无关的长度，其关联的能量给出了在固定路径和朗之万步长尺度下渐近能量最优的退火离散化方案。在多峰和刚性逆问题上，基于DPS分数的反向SDE和概率流ODE预测器会出现分支平均、死区和脱离流形的跳变，且这些问题在更精细的离散化下依然存在。相比之下，当分辨率不足时，我们的采样器能够优雅地退化，并且随离散化加……

    arXiv:2612.18747v1 Announce Type: cross  Abstract: We propose a corrector-based framework for posterior sampling with diffusion priors that requires no interacting or weighted particle system. Rather than treating plug-in $x_0$ guidance as an approximate posterior transport, we use the plug-in surrogate to form an endpoint-consistent annealing path and rely on stabilised Langevin correctors for equilibration. The key object is a conditional Langevin geometry on the surrogate path: infinitesimal perturbations of the corrected dynamics define a parametrisation-invariant length, whose associated energy yields the asymptotically energy-minimising annealing discretisation for a fixed path and Langevin step scale. On multimodal and stiff inverse problems, DPS-score backward-SDE and probability-flow-ODE predictors exhibit branch averaging, dead zones, and off-manifold jumps that persist under finer discretisation. In contrast, our sampler degrades gracefully when under-resolved and increasing
    
[^38]: 超越多重代理变量：混合数据下的二元潜在变量因果发现

    Beyond Multiple Proxies: Bivariate Latent Causal Discovery from Mixed Data

    [https://arxiv.org/abs/2612.18746](https://arxiv.org/abs/2612.18746)

    该论文提出二元因果潜在混合模型CALM，证明非单射因果机制的方向不对称性可在混合数据中留下可识别痕迹，从而在无需多重代理变量的情况下实现潜在变量因果方向的非参数识别。

    

    从纯观测数据中识别连续潜在变量之间的因果方向是一个根本性挑战，尤其是在二元混合数据的情境下，传统依赖多重代理变量的可识别性条件会失效。本文在理论上证明，在非单射因果机制下，尽管序数离散映射会造成信息损失，潜在生成过程的方向不对称性仍会在观测到的联合分布中留下持久且可识别的痕迹。具体而言，我们首先提出了一个二元因果潜在混合模型（CALM）。基于方向依赖的原则，我们随后开发了一种新颖的非参数因果发现框架。借助推导出的可观测秩表示以及基于区间的误差修正，我们的CALM方法能够在不依赖难以处理的潜在密度估计的情况下，稳健地量化和界定方向不对称性。

    arXiv:2612.18746v1 Announce Type: cross  Abstract: Identifying the causal direction between continuous latent variables from purely observational data is a fundamental challenge, particularly in the regime of bivariate mixed data where conventional multi-proxy identifiability conditions collapse. In this paper, we theoretically establish that under non-injective causal mechanisms, the directional asymmetry of the latent generative process leaves a persistent, identifiable footprint in the observed joint distribution, despite the information loss caused by ordinal discrete mappings. In particular, we first propose a bivariate CAusal Latent Mixed Model (CALM). Grounded in the principles of directional dependence, we then develop a novel, nonparametric causal discovery framework. With the derived observable rank representations alongside interval-based error corrections, our CALM approach robustly quantifies and bounds the directional asymmetry without relying on intractable latent densit
    
[^39]: 仅从端点观测中发现黑箱系统的隐藏动力学并重构其连续时间演化

    Discovering Hidden Dynamics and Reconstructing Continuous-time Evolution of Black-box Systems from Endpoint-only Observations

    [https://arxiv.org/abs/2612.18727](https://arxiv.org/abs/2612.18727)

    提出一种连续时间代理建模方法，仅利用黑箱系统的初始-终端状态对，通过稀疏回归识别稀疏常微分方程并联合估计方程系数与代理参数，从而重构系统未被观测的隐藏连续时间动力学。

    

    当对黑箱系统的观测仅包含在不同初始条件下、于固定时间区间内采集的初始状态与终端状态对时，仅拟合这些端点通常无法唯一确定中间的连续时间动力学。我们提出了一种利用这些状态对的连续时间代理建模方法。给定初始状态和查询时间，该代理模型可直接预测对应的系统状态。为约束未被观测到的演化过程，我们将数值积分与稀疏回归相结合，利用预设的候选函数库识别出一个稀疏常微分方程模型。在选定的方程结构固定后，我们利用端点数据和方程残差联合估计方程系数与代理模型参数。随后，我们将识别出的方程及其系数固定，并在扩展的附加无标签配点上使用方程残差（摘要至此处截断）……

    arXiv:2612.18727v1 Announce Type: cross  Abstract: When observations of a black-box system consist only of initial and terminal state pairs collected under different initial conditions over a fixed interval, fitting the endpoints generally does not uniquely determine the intervening continuous-time dynamics. We propose a continuous-time surrogate modeling method using these pairs. Given an initial state and a query time, the surrogate directly predicts the corresponding system state. To constrain the unobserved evolution, we combine numerical integration with sparse regression to identify a sparse ordinary differential equation model using a prescribed library of candidate functions. With the selected equation structure fixed, we jointly estimate the equation coefficients and surrogate parameters using endpoint data and equation residuals. We then hold the identified equations and their coefficients fixed and use equation residuals at additional unlabeled collocation points in extended
    
[^40]: 基于图的相互作用势的贝叶斯学习及其在动物行为研究中的应用

    Bayesian Learning of Graph-Based Interaction Potentials with Applications to Studying Animal Behavior

    [https://arxiv.org/abs/2612.18719](https://arxiv.org/abs/2612.18719)

    该论文将相互作用智能体系统的动力学辨识问题转化为贝叶斯逆问题，联合推断图结构与消息函数形式，提出了基于图信号处理（GSP）的新视角，并将其应用于动物行为研究。

    

    相互作用的智能体系统——例如动物种群——构成了一类在数学上很有趣的动力系统，具有复杂的涌现行为。我们考虑“辨识”问题，即需要从数据中恢复潜在的动力学。我们采用图方法来处理这一问题，将相互作用视为在图上传递的消息；此外，我们将该问题视为贝叶斯逆问题，对图结构和消息的函数形式进行联合推断。这为相互作用智能体问题带来了新的图信号处理（GSP）视角。我们探索了如何恢复文献中已有的模型，介绍了由GSP框架自然衍生出的新模型，并在合成数据集与真实世界数据集的混合数据上对这些模型进行了训练和评估。

    arXiv:2612.18719v1 Announce Type: cross  Abstract: Systems of interacting agents --- for example, populations of animals --- form a mathematically interesting class of dynamical systems with complex emergent behaviors. We consider the "identification" problem, where the underlying dynamics must be recovered from data. We take a graphical approach to this problem, viewing interactions as messages passed over a graph; furthermore, we treat this problem as a Bayesian inverse problem, where the graph structure and the functional form of the messages are jointly inferred. This results in a new graph signal processing (GSP) perspective on the interacting agents problem. We explore how to recover models present in the literature, introduce new models that arise naturally from the GSP framing, and train and evaluate these models on a mix of synthetic and real-world datasets.
    
[^41]: 从稀疏轨迹中学习具有未知空间非均匀参数的非线性动力学

    Learning Nonlinear Dynamics with Unknown Spatially Heterogeneous Parameters from Sparse Trajectories

    [https://arxiv.org/abs/2612.18711](https://arxiv.org/abs/2612.18711)

    该论文提出一种物理信息方法，通过联合估计观测间的连续状态路径和由独立神经子网络表示的共享参数场，从稀疏且不均匀分布的轨迹数据中重构非线性动力系统中随状态变化的未知空间非均匀系数。

    

    从轨迹数据中恢复非线性动力系统的状态相关系数，当轨迹稀疏且不均匀地覆盖重构域时，这一任务十分困难。在时间上更密集的采样可以更细致地解析沿这些轨迹的运动，而轨迹未曾经过的区域仍然受到数据的弱约束。本工作开发了一种物理信息方法，联合估计相邻观测之间的连续路径和一组共享的参数场，其中每个参数分量对应一个独立的神经子网络。每条路径都精确通过其观测到的端点。沿路径的控制方程残差将观测到的状态增量与共享场联系起来，使不同的轨迹段能够约束相同的系数函数。外边界上的已知参数值提供了互补的约束。在Van der Pol、Lotka-Volterra、Lorenz等系统上的实验验证了该方法的有效性。

    arXiv:2612.18711v1 Announce Type: cross  Abstract: Recovering state-dependent coefficients of a nonlinear dynamical system from trajectory data is difficult when the trajectories cover the reconstruction domain sparsely and unevenly. Denser sampling in time resolves the motion along those trajectories in greater detail, while regions they do not visit remain weakly constrained by the data. This work develops a physics-informed method that jointly estimates continuous paths between successive observations and a common set of parameter fields, with a separate neural subnetwork for each parameter component. Each path passes exactly through its observed endpoints. The residual of the governing equations along the path links the observed state increment to the shared fields, allowing different trajectory segments to constrain the same coefficient functions. Known parameter values on the outer boundary provide complementary constraints. Experiments on the Van der Pol, Lotka-Volterra, Lorenz,
    
[^42]: OpenAssembler：定制化机器学习编译与整模型执行

    OpenAssembler: Customized Machine Learning Compilation and Whole-Model Execution

    [https://arxiv.org/abs/2612.18701](https://arxiv.org/abs/2612.18701)

    OpenAssembler是一个开源的原生GPU编译器与运行时系统，通过黑盒逆向恢复SM80指令集，摆脱了对NVIDIA闭源ptxas汇编器及Triton、TorchInductor、cuBLAS的依赖，直接生成SASS机器码，相比Triton和Inductor实现至少20%的加速。

    

    现代GPU深度学习编译器（如TorchInductor和Triton）会生成PTX中间代码，并将最终的寄存器分配、指令调度和机器码生成工作委托给NVIDIA闭源的ptxas汇编器。OpenAssembler是一个开源的原生编译器（目前支持SM80（NVIDIA A100））与运行时系统，它彻底消除了GPU代码执行中对ptxas、Triton、TorchInductor和cuBLAS回退机制的依赖：GPU上执行的每一条指令均由OpenAssembler生成、调度并编码为128位的SM80 SASS机器码，拼接进一个供体ELF cubin容器中，并通过所有权审计进行验证。简而言之，OpenAssembler旨在编译并运行用户定制化的机器学习代码仓库，与Triton和Inductor相比可实现至少20%的加速。为了在没有厂商ISA文档的情况下构建可靠的SM80后端，研究团队基于13,800条观测指令记录（627 t……原文在此处截断）开展了系统性的黑盒恢复工作。

    arXiv:2612.18701v1 Announce Type: cross  Abstract: Modern GPU deep-learning compilers such as TorchInductor and Triton emit PTX intermediate code and delegate final register allocation, instruction scheduling, and machine-code generation to NVIDIA's closed-source \texttt{ptxas} assembler. \textbf{OpenAssembler} is an open-source native compiler (currently support SM80 (NVIDIA A100)) and runtime that eliminates \texttt{ptxas}, Triton, TorchInductor, and cuBLAS fallbacks from GPU code execution: every instruction executed on the GPU is generated, scheduled, and encoded as 128-bit SM80 SASS by OpenAssembler, spliced into a donor ELF cubin container, and verified by an ownership audit. In brief, OpenAssembler is designed to compile and run your customized ML repository with at least $20\%$ speed-up comparing to Triton and Inductor.   To construct a sound SM80 backend without vendor ISA documentation, we perform systematic black-box recovery across 13,800 observed instruction records (627 t
    
[^43]: 基于 Rademacher 界的高效在线决策树

    Efficient Online Decision Trees with Rademacher Bounds

    [https://arxiv.org/abs/2612.18695](https://arxiv.org/abs/2612.18695)

    提出在线 Rademacher 树（ORT）算法，将决策树 Rademacher 复杂度的数据相关估计融入分裂决策过程，仅在分裂能降低泛化误差上界时才生长树，从而比基于 Hoeffding 不等式的传统流式方法产生更浅、更高效且保持准确率的决策树。

    

    决策树为非平稳数据流提供了一种高效且可解释的处理方法，但在严格的时间约束下保持准确性仍然具有挑战性。现有的流式方法主要依赖启发式不纯度度量和 Hoeffding 不等式来触发分裂，忽略了模型规模，从而产生过深的树并导致运行时性能缓慢。我们提出了在线 Rademacher 树（ORT），这是一种流式算法，它将二叉决策树的 Rademacher 复杂度的数据相关估计集成到分裂决策过程中。每当新实例到达时，ORT 通过计算期望泛化误差的上界来评估分裂，该上界结合了以下两项的估计量：(i) 经验误差和 (ii) 分裂后树的 Rademacher 复杂度。只有当该上界减小时才执行分裂，从而为树的结构增长提供了一个有理论依据的、复杂度感知的准则……

    arXiv:2612.18695v1 Announce Type: new  Abstract: Decision trees provide an efficient and interpretable approach to non-stationary data streams, but maintaining accuracy under tight time constraints remains challenging. Existing streaming methods rely mostly on heuristic impurity measures and the Hoeffding inequality to trigger splits, ignoring model size and thereby producing excessively deep trees with slow runtime performance. We propose Online Rademacher Trees (ORT), a streaming algorithm that integrates a data-dependent estimate of the Rademacher complexity of binary decision trees into the split decision process. At each arrival of a new instance, ORT evaluates a split by computing an upper bound on the expected generalization error that combines an estimator of (i) the empirical error and (ii) the Rademacher complexity of the tree after the split. A split is performed only when the bound decreases, providing a principled, complexity-aware criterion for structural growth that is m
    
[^44]: 基于注册临床试验分析的语言模型基准测试

    Benchmarking Language Models on Registered Clinical Trial Analyses

    [https://arxiv.org/abs/2612.18692](https://arxiv.org/abs/2612.18692)

    该论文提出了一个利用 ClinicalTrials.gov 已发布的 p 值和置信区间对单个注册统计分析进行自动标注的更细粒度临床试验结局预测基准，发现 25 个前沿大语言模型中仅有 3 个能超越 TF-IDF 传统基线。

    

    大多数试验结局预测基准是对整个试验进行标注，这需要人工策展人来判断一个项目是否成功。本基准的标注对象更为精细，且是注册系统本身已有答案的内容：针对单个注册统计分析，当申办方发布到 ClinicalTrials.gov 的 p 值低于 0.05 时判定为阳性；在没有已发布 p 值可以判定的情况下，当报告的置信区间不包含零假设时判定为阳性。注册系统无法判定的分析则保持未标注状态。测试集包含结果提交于 2026 年的分析，我们在其上评估了三类模型：仅阅读注册文本的前沿模型、多种规模的微调开源模型检查点，以及在相同提示词上拟合的 TF-IDF 梯度提升基线。在采用配对试验聚类自助法与 Holm 校正的检验下，25 个模型中有 3 个超越了该基线，且这三个模型报告的知识截止日期均延伸至测试时间窗口内，尽管对该暴露因素的差分分析……（原文在此处截断）

    arXiv:2612.18692v1 Announce Type: cross  Abstract: Most benchmarks for trial outcome prediction label whole trials, which needs a curator to decide whether a program succeeded. This one labels something narrower that the registry already answers: one registered statistical analysis, positive when the p-value the sponsor posted to ClinicalTrials.gov falls below 0.05, or, where no posted p-value settles it, when the reported confidence interval excludes the null. An analysis the registry does not decide stays unlabeled. The test set holds the analyses whose results were submitted in 2026, and on them we score frontier models reading the registry text alone, fine-tuned open checkpoints of several sizes, and a TF-IDF gradient-boosting baseline fitted on the same prompt. Three of the 25 beat that baseline under a paired trial-clustered bootstrap with a Holm correction, all three with reported knowledge cutoffs extending into the test window, though a difference-in-differences on that exposu
    
[^45]: 超越训练深度的拒答：循环语言模型中的表征-行为解离

    Refusal Beyond Training Depth: Representation-Behavior Dissociation in Looped Language Models

    [https://arxiv.org/abs/2612.18672](https://arxiv.org/abs/2612.18672)

    循环语言模型在深度外推时出现拒答表征与行为的解离——拒答信息仍可线性解码但行为已失效，且仅恢复线性可分性远不足以恢复拒答行为。

    

    循环语言模型通过深度外推实现了测试时的计算扩展，但安全对齐能否泛化到训练深度之外仍不清楚。我们发现拒答表征与拒答行为之间存在根本性的解离：即使连贯的拒答行为已经崩溃，区分有害请求与良性请求的信息仍可保持线性可解码，而生成退化使得行为失败被低攻击成功率所掩盖。我们的分析识别出两个促成机制：拒答方向在线性可分性大幅丧失之前发生旋转，以及拒答坐标与其正交补空间之间的双向耦合。值得注意的是，在Ouro-1.4B模型中，恢复最终循环处的线性可分性仅能恢复不到四分之一的丢失的有效拒答率。为研究在整个循环计算过程中保留拒答坐标能否恢复拒答行为，我们……

    arXiv:2612.18672v1 Announce Type: cross  Abstract: Looped language models enable test-time compute scaling through depth extrapolation, but whether safety alignment generalizes beyond the training depth remains unclear. We find a fundamental dissociation between refusal representations and refusal behavior: information distinguishing harmful from benign requests can remain linearly decodable even when coherent refusal breaks down, with generation degeneration masking behavioral failure behind low attack success rates. Our analysis identifies two contributing mechanisms: rotation of the refusal direction before substantial loss of linear separability, and bidirectional coupling between the refusal coordinate and its orthogonal complement. Notably, restoring linear separability at the final loop recovers less than a quarter of the lost effective refusal rate in Ouro-1.4B. To investigate whether preserving the refusal coordinate throughout recurrent computation can recover behavior, we in
    
[^46]: 外差探测足矣：最优且鲁棒的单拷贝非自适应高斯态学习

    Heterodyne Is All You Need: Optimal and Robust Single-Copy Non-Adaptive Gaussian State Learning

    [https://arxiv.org/abs/2612.18669](https://arxiv.org/abs/2612.18669)

    该论文证明对于两个及以上模式的高斯系统，外差探测在纯态层析、混合态层析及最近纯态学习三类任务中达到所有单拷贝非自适应高斯测量的最优样本复杂度，并揭示了混合态学习的最优拷贝数从单模的 Θ̃(E/ε²) 到多模的 Θ(n³E²/ε²) 的转变。

    

    高斯态是玻色子系统中普遍存在的模型，也是量子技术的核心资源，因此对其高效表征是一项重要任务。非自适应高斯测量通过避免反馈简化了实验实现，但其在多模系统中的最优样本复杂度问题尚未解决。我们证明，对于 n≥2 的多模系统，在所有单拷贝、非自适应高斯测量中，外差探测在三类高斯态学习任务上均达到最优样本复杂度：纯态层析、混合态层析，以及学习混合高斯输入态的最近纯态。令人惊讶的是，对于以 ε 迹距离精度学习协方差算子范数 ‖Σ‖_op ≤ E 的 n 模混合高斯态，最优拷贝数从 n=1 时的 Θ̃(E/ε²) 转变为 n≥2 时的 Θ(n³E²/ε²)；因此其能量依赖性……（原文摘要在此处截断）

    arXiv:2612.18669v1 Announce Type: cross  Abstract: Gaussian states are ubiquitous models of bosonic systems and central resources for quantum technologies, making their efficient characterization an important task. Non-adaptive Gaussian measurements simplify implementation by avoiding feedback, but their optimal sample complexity remains unresolved for multimode systems. Here we show that, for $n\geq 2$ modes, heterodyne detection achieves optimal sample complexity for three Gaussian state learning tasks among all single-copy, non-adaptive Gaussian measurements: pure-state tomography, mixed-state tomography, and learning the nearest pure state of a mixed Gaussian input. Surprisingly, for learning $n$-mode mixed Gaussian states with covariance $\|\Sigma\|_{\mathrm{op}} \leq E$ to $\varepsilon$ trace-distance accuracy, the optimal number of copies transitions from $\widetilde{\Theta}(E/\varepsilon^{2})$ for $n=1$ to $\Theta(n^{3}E^{2}/\varepsilon^{2})$ for $n\geq2$; thus the energy depen
    
[^47]: 面向小样本多模态阿尔茨海默病分类的多尺度图-谱核学习

    Multiscale Graph-Spectral Kernel Learning for Small-Sample Multimodal Alzheimer's Disease Classification

    [https://arxiv.org/abs/2612.18662](https://arxiv.org/abs/2612.18662)

    提出AG-SMKL框架，通过在共享图谱上进行多尺度热扩散谱分解并构建尺度匹配的跨模态核，结合高斯过程证据进行核相关性学习，有效融合GM与FA MRI信息，在小样本阿尔茨海默病分类任务上达到82.4%准确率和0.891 AUC的最优性能。

    

    灰质（GM）和各向异性分数（FA）MRI为阿尔茨海默病（AD）分类提供了互补的结构信息，但在小样本队列中识别具有信息量的解剖尺度和跨模态交互仍具有挑战性。现有多模态、基于图和贝叶斯的方法在很大程度上分别处理多尺度表示、解剖结构和相关性学习。我们提出AG-SMKL——一种图谱多重核学习框架，该框架在共享图谱上表示区域GM和FA，在多个热扩散尺度上将其分解为原始、平滑和残差信号，构建单模态和尺度匹配的跨模态核，并利用完整训练折通过高斯过程证据学习它们的相关性。在OASIS-3数据集（N = 244）上，AG-SMKL取得了82.4%的准确率和0.891的AUC，在所有评估方法中两项指标的平均性能均为最高。消融实验表明……

    arXiv:2612.18662v1 Announce Type: cross  Abstract: Gray-matter (GM) and fractional-anisotropy (FA) MRI provide complementary structural information for Alzheimer's disease (AD) classification, yet identifying informative anatomical scales and cross-modal interactions remains challenging in small cohorts. Existing multimodal, graph-based, and Bayesian approaches address multiscale representation, anatomical structure, and relevance learning largely separately. We propose AG-SMKL, an Atlas-Graph Spectral Multiple Kernel Learning framework that represents regional GM and FA on a shared atlas graph, decomposes them into raw, smooth, and residual signals at multiple heat-diffusion scales, constructs unimodal and scale-matched cross-modal kernels, and learns their relevance through Gaussian-process evidence using the full training fold. On OASIS-3 (N = 244), AG-SMKL achieves 82.4% accuracy and 0.891 AUC, the highest mean performance on both metrics among the evaluated methods. Ablations show
    
[^48]: 从扩散模型到实时：将音频驱动的说话人头像视频蒸馏为小型自回归虚拟形象的通用配方

    From Diffusion to Real Time: A Character-Agnostic Recipe for Distilling Audio-Driven Talking-Head Video into Small Autoregressive Avatars

    [https://arxiv.org/abs/2612.18661](https://arxiv.org/abs/2612.18661)

    该论文提出一种与角色无关的蒸馏配方，将音频驱动的扩散模型教师渲染结果压缩为仅 6.6M 参数的自回归模型，可仅凭语音实时生成 416x720 的说话人头像视频，达到约 13 倍实时速度，且无需关键点、3D 模型或逐角色调优。

    

    音频驱动的视频扩散模型（如 InfiniteTalk）能够生成令人信服的说话人头像视频，但每生成一秒的输出需要数个 GPU 秒的计算时间，因而无法驱动交互式虚拟形象。我们提出了一种蒸馏配方，将教师模型对单个角色几小时的渲染结果蒸馏为一个 6.6M 参数的自回归步进模型，该模型仅凭语音即可生成完整的 416x720 帧，在单张 GPU 上以约 13 倍实时速度运行，经 TensorRT 编译后每张 GPU 还可支持数十路并发的实时流。该配方对每个角色完全相同，无需关键点标注、无需 3D 模型、也无需针对单个角色的调优，其组成部分包括：一个每秒产生 5 个潜变量、编码器输入为五帧窗口的自编码器，头部稳定化处理，一个以自由运行方式训练的 L1 步进模型，一个用唇同步与感知损失训练且从不重新进入历史记录的嘴部专家模型，以及一个在冻结的 DINOv3 特征上通过判别器对抗训练的参考解码器。

    arXiv:2612.18661v1 Announce Type: cross  Abstract: Audio-driven video diffusion models such as InfiniteTalk produce convincing talking-head video, but they need several GPU-seconds for every second of output and cannot drive an interactive avatar. We present a recipe that distils a few hours of a teacher's renders of one character into a 6.6M-parameter autoregressive step model that generates the full 416x720 frame from speech alone, at about 13x real time on a single GPU and with dozens of concurrent real-time streams per GPU after TensorRT compilation. The recipe is identical for every character and needs no landmarks, no 3D model and no per-character tuning: an autoencoder at 5 latents per second whose encoder sees a five-frame window, head stabilisation, an L1 step model trained free-running, a mouth expert trained with lip-sync and perceptual losses that never re-enters the history, and a reference decoder trained adversarially against discriminators on frozen DINOv3 features. We 
    
[^49]: 面向分布偏移下可靠的无标签性能估计

    Towards reliable label-free performance estimation under distribution shift

    [https://arxiv.org/abs/2612.18660](https://arxiv.org/abs/2612.18660)

    该论文提出了一个在分布偏移下无需标签即可估计临床相关性能指标（如精确率和召回率）的框架，通过将基于置信度的估计器扩展到多类混淆矩阵并引入专用的后处理校准方法，克服了以往方法只能估计准确率、仅限二分类以及依赖置信度-正确性关系的三大局限。

    

    监测医学图像分类器部署后的性能对其安全使用至关重要，但在所需规模上通常难以获得真实标签。基于置信度的性能估计器仅利用已部署模型的输出即可解决这一问题。然而，大多数估计器只能估计准确率，一些方法仅限于二分类任务，且所有方法都依赖于置信度与正确性之间的关系，而这一关系在分布偏移下可能会失效。本工作提出了一个在分布偏移下无标签估计临床相关性能指标的框架，解决了上述三个局限性。我们将两种基于置信度的估计器扩展到多类混淆矩阵，从而可以无标签地估计精确率和召回率等临床相关指标。我们进一步引入了专为混淆矩阵估计量身定制的后处理校准方法……

    arXiv:2612.18660v1 Announce Type: new  Abstract: Monitoring the performance of medical image classifiers after deployment is essential for their safe use, but ground-truth labels are rarely available at the required scale. Confidence-based performance estimators address this problem using only the outputs of the deployed model. However, most of them estimate accuracy alone, several are restricted to binary classification, and all of them rely on a relationship between confidence and correctness which may break under distribution shifts. This work presents a framework for label-free estimation of clinically relevant performance metrics under distribution shift that addresses all three limitations above. We extend two confidence-based estimators to the multi-class confusion matrix, which enables label-free estimation of clinically relevant metrics such as precision and recall. We further introduce post-hoc calibration methods tailored to confusion-matrix estimation, which match the calib
    
[^50]: 面向多站点静息态fMRI分类的熵正则化多图谱黎曼连接组静态-动态路由方法

    Entropy-Regularized Static-Dynamic Routing of Multi-Atlas Riemannian Connectomes for Multisite RS-FMRI Classification

    [https://arxiv.org/abs/2612.18648](https://arxiv.org/abs/2612.18648)

    提出RESDAR框架，通过熵正则化路由机制在多图谱黎曼连接组的静态与动态功能连接表示之间进行受试者和图谱特定的自适应选择与融合，从而提升多站点静息态fMRI分类性能。

    

    静态功能连接（FC）提供稳定的全扫描表示，而动态功能连接能够捕获瞬时的网络重构，但对时间尺度和估计变异性更为敏感。然而，目前的静态-动态方法和多图谱方法都是分别处理这些维度：它们没有显式学习受试者和图谱特定的分支偏好，即在全扫描表示与多尺度动态黎曼表示之间进行选择。我们提出了RESDAR，一个黎曼熵正则化静态-动态自适应路由框架，该框架将收缩协方差状态映射到图谱特定的Log-Euclidean坐标，通过掩码多尺度自监督学习初始化动态编码器，并在自适应多图谱融合之前学习熵正则化的路由机制。这种设计使得动态证据能够在异质受试者和不同脑区划分方案中被选择性使用。在五折站点与诊断分层评估下，RESD……

    arXiv:2612.18648v1 Announce Type: cross  Abstract: Static functional connectivity (FC) provides stable whole-scan representations, whereas dynamic FC captures transient network reconfiguration but is more sensitive to temporal scale and estimation variability. Yet current static--dynamic and multi-atlas approaches address these dimensions separately: they do not explicitly learn a subject- and atlas-specific branch preference between whole-scan and multiscale dynamic Riemannian representations. We propose RESDAR, a Riemannian Entropy-Regularized Static--Dynamic Adaptive Routing framework that maps shrinkage covariance states to fold-specific Log-Euclidean coordinates, initializes the dynamic encoder by masked multiscale self-supervision, and learns entropy-regularized routing before adaptive multi-atlas fusion. This formulation permits dynamic evidence to be used selectively across heterogeneous subjects and parcellations. Under five-fold site- and diagnosis-stratified evaluation, RESD
    
[^51]: TREK：反应级过渡态集合恢复的基准测试

    TREK: Benchmarking Reaction-Level Transition-State Ensemble Recovery

    [https://arxiv.org/abs/2612.18647](https://arxiv.org/abs/2612.18647)

    TREK是一个以反应为单位、以集合为输出的过渡态集合恢复基准测试，基于Transition1x数据构建，通过两项受控任务区分了已知配对的单次生成与更具挑战性的反应级多过渡态恢复能力。

    

    对已知反应物-产物对进行准确的过渡态生成，并不能证明能够恢复与一个反应相关联的各类替代过渡态。要衡量这种更广泛的能力，需要一个以反应为基本单位、以集合为输出的基准测试。我们提出了TREK（用于集合动力学的过渡态恢复），这是一个在预算约束下从完整的保留反应物与产物构象集合中进行过渡态集合恢复的基准测试。TREK基于10,073个Transition1x反应构建，采用了受GOAT启发的端点探索、相同水平的GFN2-xTB源控制以及0.10 Å的重新聚类，围绕5,793个参考目标（包括1,666个原始来源过渡态和4,127个新发现的几何构型家族）组织了1,666个反应和19,812个候选端点对。两个受控任务将已知配对的单次提议生成与反应级恢复区分开来，后者需要进行目标盲的配对选择并共享预算。配对感知的一对一匹配用于衡量恢复效果……

    arXiv:2612.18647v1 Announce Type: new  Abstract: Accurate transition-state generation for a known reactant-product pair does not establish recovery of the alternatives associated with a reaction. Measuring this broader capability requires a benchmark whose unit is the reaction and whose output is a set. We introduce TREK (Transition-state Recovery for Ensemble Kinetics), a benchmark for budgeted TS-ensemble recovery from complete retained reactant and product conformer sets. Constructed from 10,073 Transition1x reactions via GOAT-inspired endpoint exploration, same-level GFN2-xTB source control, and 0.10 {\AA} re-clustering, TREK organizes 1,666 reactions and 19,812 candidate endpoint pairs around 5,793 reference targets: 1,666 original source TSs plus 4,127 newly discovered geometry families. Two controlled tasks distinguish known-pair single-proposal generation from reaction-level recovery with target-blind pair selection and a shared budget. Pair-aware one-to-one matching measures r
    
[^52]: 我们能在不训练的情况下线性化Transformer吗？关于注意力图随机特征近似的分析

    Can We Linearize Transformers without Training? An Analysis of Random Feature Approximation for Attention Maps

    [https://arxiv.org/abs/2612.18631](https://arxiv.org/abs/2612.18631)

    本文从理论上证明，即使在实际输入配置下，基于无偏随机特征的注意力线性化也不可避免地存在呈指数增长的核近似误差，从而解释了为何现有方法在无需额外训练时难以保持预训练模型的性能。

    

    使用随机特征（RF）线性化因果softmax注意力是一种有前景的方法，可以降低自回归模型中随序列长度增长的计算和内存成本。由于RF近似是用随机特征映射的内积替换指数核，而无需修改预训练模型参数，因此原则上可以实现无需训练的注意力线性化。然而，现有的基于RF的线性化方法一直难以在不进行额外训练的情况下保持预训练模型的性能。为了理解这一差距，我们从理论上分析了用随机特征近似softmax注意力中指数核的局限性。我们证明，即使在实用的输入配置下，无偏的基于随机特征的线性化也不可避免地遭受呈指数增长的核近似误差。此外，我们通过实验验证了理论结果，并研究了核近似误差如何……

    arXiv:2612.18631v1 Announce Type: cross  Abstract: Linearizing causal softmax attention using random features (RFs) is a promising approach for reducing the computational and memory costs that grow with sequence length in autoregressive models. Since RF approximation replaces the exponential kernel with an inner product of random feature maps without modifying pretrained model parameters, it can in principle enable training-free attention linearization. Nevertheless, existing RF-based linearization methods have struggled to preserve pretrained model performance without additional training. To understand this gap, we theoretically analyze the limitations of approximating the exponential kernel in softmax attention with RFs. We prove that unbiased RF-based linearization suffers from unavoidable kernel-approximation errors that grow exponentially, even under practical input configurations. Furthermore, we empirically validate our theoretical results and investigate how kernel-approximatio
    
[^53]: musicspace：音乐推荐嵌入空间的交互式可视化

    musicspace: Interactive Visualization of Music Recommendation Embedding Spaces

    [https://arxiv.org/abs/2612.18630](https://arxiv.org/abs/2612.18630)

    本文提出musicspace工具，通过可导航的音乐嵌入空间地图让用户直接交互式地探索推荐算法的黑箱，以透明的方式重建用户对流媒体推荐系统的信任。

    

    像Spotify这样的音乐流媒体平台依赖于在高维嵌入空间中运行的复杂推荐算法，这往往造成一种“黑箱”效应——无论是听众还是艺术家，都无法看到曲目是如何被呈现、排序或压制的。这种不透明性使平台能够悄然滥用这些算法，正如围绕“委托幽灵艺术家”的多年争议以及Spotify被指控的“完美契合内容”（Perfect Fit Content）计划所显示的那样，这持续破坏了用户对这些系统的信任。本文提出了musicspace，试图通过让用户直接与这些抽象的嵌入空间进行交互来重建这种信任。用户面对的不再是排名式的不透明推荐列表，而是一张可导航的完整音乐嵌入地图，使排序系统通常不予展示的区域变得可见，将算法推荐转变为一种可按用户自己的意愿探索的交互式、透明的体验。

    arXiv:2612.18630v1 Announce Type: new  Abstract: Music streaming platforms like Spotify rely on complex recommendation algorithms that operate in high-dimensional embedding spaces, often creating a black box effect in which neither listeners nor artists can see how tracks are surfaced, ranked, or suppressed. This opacity allows platforms to quietly abuse these algorithms, as the years-long controversy over commissioned ghost artists and the alleged Perfect Fit Content program on Spotify shows, sustainably breaking users' trust in these systems. This paper presents musicspace, an attempt at restoring that trust by letting users directly interact with these abstract embedding spaces. Rather than a ranked feed of opaque suggestions, users are given a navigable map of the full musical embeddings, making regions that ranked systems tend to leave unseen, seen, turning algorithmic recommendation into an interactive, transparent experience explorable on their own terms.
    
[^54]: 用于加速机器学习原子间势的稀疏混合专家模型

    Sparse Mixture of Experts for Accelerating Machine-Learned Interatomic Potentials

    [https://arxiv.org/abs/2612.18623](https://arxiv.org/abs/2612.18623)

    该论文提出将稠密机器学习原子间势模型的前馈层转化为稀疏混合专家结构（支持按元素固定路由或可学习路由），在不明显增加推理成本的情况下大幅提升模型容量，其元素路由模型以快4.3倍的推理速度恢复了1.28B大模型81%的力精度提升。

    

    机器学习原子间势（MLIPs）使原子模拟能够以远低于电子结构计算的成本进行，但日益强大的模型所带来的不断增长的计算需求限制了模拟的规模和时长。稀疏混合专家架构提供了一种在不按比例增加推理成本的前提下提升模型容量的途径。本研究通过将已训练稠密模型的前馈层转换为更小的专家，并将每个原子在每层路由至单个专家，构建了一个稀疏MoE的无图Transformer机器学习原子间势。作者研究了基于化学元素的固定路由以及采用无辅助损失负载均衡的学习路由两种方案。在OMol25数据集上训练后，元素路由模型恢复了将稠密模型从218M参数扩展至1.28B参数所带来的力精度提升的81%，同时运行速度比更大模型快4.3倍，仅比218M模型慢3%。

    arXiv:2612.18623v1 Announce Type: new  Abstract: Machine-learned interatomic potentials (MLIPs) enable atomistic simulations at a fraction of the cost of electronic structure calculations, but the growing computational demands of increasingly capable models limit the scale and duration of simulations. Sparse mixture-of-experts (MoE) architectures offer a way to increase model capacity without proportionally increasing inference cost. Here, we develop a sparse MoE graph-free transformer MLIP by converting the feed-forward layers of a trained dense model into smaller experts, routing each atom to a single expert per layer. We investigate fixed routing based on chemical element and learned routing with auxiliary-loss-free load balancing. Trained on the OMol25 dataset, the element-routed model recovers 81% of the force accuracy improvement achieved by increasing dense model size from 218M to 1.28B parameters, while running 4.3 times faster than the larger model and only 3% slower than the 
    
[^55]: 面向中断感知的基础设施维护规划模块化框架：内生项目形成、反事实服务损失与哥本哈根实证证据

    A Modular Framework for Disruption-Aware Infrastructure Maintenance Planning: Endogenous Project Formation, Counterfactual Service Loss, and Evidence from Copenhagen

    [https://arxiv.org/abs/2612.18619](https://arxiv.org/abs/2612.18619)

    本文提出了一个模块化的中断感知基础设施维护规划框架，将资产状况观测、内生项目形成、反事实服务流分析与预算约束下的项目组合选择相连接，并以哥本哈根道路网数据进行了实证验证。

    

    网络化基础设施的维护规划通常被拆分为两个决策：识别状况不佳的资产，以及决定哪些干预措施符合可用预算。这种分离忽视了维护工作的一个实际后果：将某项资产停用可能会改变整个网络中的流量，并给用户造成损失。我们构建了一个模块化的“数据到决策”框架，将资产状况观测、可实施项目的内生形成、反事实服务流分析以及预算约束下的项目组合选择联系起来。该框架在接口层面是通用的：其状况、干预、流量与损失模块刻意保持领域特定性，而项目生成与组合选择的逻辑则可在不同应用之间复用。实证部分以哥本哈根地区的路面测量数据和OpenStreetMap道路图进行专业化实现，候选施工区由状况……生成（原文摘要在此处被截断）。

    arXiv:2612.18619v1 Announce Type: new  Abstract: Maintenance planning for networked infrastructure is often separated into two decisions: identifying assets in poor condition and deciding which interventions fit the available budget. This separation overlooks a practical consequence of maintenance: taking an asset out of service can alter flows throughout the network and impose losses on its users. We formulate a modular data-to-decision framework that links asset-condition observations, endogenous formation of implementable projects, counterfactual service-flow analysis, and budgeted portfolio selection. The framework is general at the level of interfaces. Its condition, intervention, flow, and loss modules are deliberately domain-specific, while the project-generation and portfolio-selection logic is retained across applications. The empirical specialization uses pavement measurements and an OpenStreetMap road graph in the Copenhagen area. Candidate workzones are generated from condi
    
[^56]: 树码注意力：面向GPU上亚线性复杂度长上下文LLM解码的多极远场近似方法

    Treecode Attention: Multipole Far-Field Approximations for Sub-Linear Long-Context LLM Decoding on GPUs

    [https://arxiv.org/abs/2612.18616](https://arxiv.org/abs/2612.18616)

    受N体多极展开启发的BIRCH-TC树码注意力方法，通过查询自适应的四级评估机制取代硬性KV缓存淘汰，在无需训练和完全GPU驻留的条件下实现亚线性复杂度的长上下文LLM解码，并保持精度不受损。

    

    长上下文LLM解码受内存带宽限制：每个token需要从GPU内存中流式读取完整KV缓存，其算术强度受GQA比率G（取值为4或7）的约束，远低于计算脊点。稀疏KV方法会丢弃未被选中的token，在低于15-20%预算的情况下，会降低在扩散性或长距离上下文上的困惑度和保真度。受Barnes-Hut树码和N体多极展开的启发，我们提出了BIRCH-TC，这是一种无需训练、100%驻留GPU的树码KV注意力方法，用连续的、查询自适应的四级评估取代硬性淘汰：对sink/近期token进行精确计算、对关键叶子进行精确的粒子到粒子（P2P）计算、通过Stein恒等式实现rank-r谱四极（p=2）远场校正（M2P），以及对可忽略的簇进行单极（p=0）近似。用G << N个查询（d=128）评估N个KV源的场景下，基于度量聚类的树码（在BIRCH球上采用P2M + M2P + P2P）优于空间八叉树或快速多极方法。

    arXiv:2612.18616v1 Announce Type: new  Abstract: Long-context LLM decoding is memory-bandwidth bound: each token streams the full KV cache from GPU memory at arithmetic intensity bounded by the GQA ratio G in {4, 7}, far below compute ridge points. Sparse KV methods discard unselected tokens, degrading perplexity and fidelity on diffuse or long-range contexts below 15-20% budgets. Inspired by Barnes-Hut treecodes and N-body multipole expansions, we introduce BIRCH-TC, a training-free, 100% GPU-resident treecode for KV attention replacing hard eviction with continuous, query-adaptive four-tier evaluation: exact sinks/recent tokens, exact critical-leaf particle-to-particle (P2P), rank-r spectral quadrupole (p = 2) far-field corrections (M2P) via Stein's identity, and monopole (p = 0) approximations on negligible clusters. Evaluating N KV sources against G << N queries (d = 128) favors metric-clustered treecodes (P2M + M2P + P2P over BIRCH balls) over spatial octrees or Fast Multipole (M2
    
[^57]: 无需文字：通过无文本图像实现自动化语义提示注入

    No Words Needed: Automated Semantic Prompt Injection via Text-Free Images

    [https://arxiv.org/abs/2612.18611](https://arxiv.org/abs/2612.18611)

    该论文提出了语义提示注入攻击，通过将恶意编码目标绘制成纯图标箭头式的无文本流程图来绕过依赖文字检测的多模态大模型输入护栏，并指出在存在防御时仅用攻击成功率会对攻击进行错误排序。

    

    多模态大语言模型（MLLM）的输入护栏大多只检测以书面形式呈现的恶意意图：包括提示词中的文本、渲染到图像中的文字、或从图像中提取的描述文字。我们研究了当恶意意图以图像形式描绘而非文字书写时会发生什么。语义提示注入（SPI）是一种自动化黑盒攻击，它将恶意编码目标绘制成由图标和箭头组成的无文本程序流程图，并以空文本提示发送给模型。在没有防御的情况下，SPI攻击效果较弱：在24个HarmBench网络入侵行为和六个商用MLLM上，其存档运行中仅对11.1%的“行为-受害者”配对成功，且这16次成功均通过了执行测试。在30次查询预算下进行三次重复实验，其成功率为10.6%，比文本越狱攻击低数倍，主要原因是受害者模型误读了这些图表。然而，一旦部署了防御护栏，仅凭攻击成功率（ASR）会对攻击进行错误排序，因为攻击者需要在同一输入上同时实现攻击成功和规避检测。

    arXiv:2612.18611v1 Announce Type: cross  Abstract: Input guardrails for multimodal large language models (MLLMs) mostly look for harmful intent that is written: in the prompt, in text rendered into an image, or in a caption derived from it. We study what happens when the intent is depicted instead. Semantic Prompt Injection (SPI), an automated black-box attack, draws a malicious coding objective as a text-free procedural diagram of icons and arrows and sends it with an empty text prompt. Unguarded, SPI is weak. On 24 HarmBench cyber-intrusion behaviors and six commercial MLLMs, it succeeds on 11.1% of behavior--victim pairs in our archived run, and all 16 of these successes pass execution tests. Over three replications at a 30-query budget, it reaches 10.6%, several times below text jailbreaks, mostly because the victims misread the diagrams. However, attack success rate (ASR) alone misranks attacks once a guard is deployed, since an attacker needs success and evasion on the same input
    
[^58]: 超声成像中的JEPA解码

    Decoding JEPAs in Ultrasound Imaging

    [https://arxiv.org/abs/2612.18609](https://arxiv.org/abs/2612.18609)

    本文提出DecJEPA，一种将潜空间预测与像素级解码相结合的解码式JEPA预训练框架，同时兼顾高层语义与低层细节，从而在超声成像中学习对诊断至关重要且对噪声鲁棒的细粒度视觉表征。

    

    超声因其低成本、便携性和无创性，是临床实践中常规使用的成像方式。然而，基于超声的临床决策依赖于精细的视觉特征，而这些特征容易被斑点噪声和采集相关的伪影（如深度衰减、声影和模糊）所退化。掩码自编码器（MAE）能够仅从少量图像块中学习鲁棒的表征，但其完全依赖基于像素的重构，学习到冗余的低层特征，并对像素级噪声较为敏感。相比之下，联合嵌入预测架构（JEPA）通过直接在潜空间中进行预测来学习更高层次的表征，但忽视了低层空间细节，限制了编码器捕获对准确诊断至关重要的细微视觉模式的能力。我们提出了DecJEPA，一种解码式JEPA预训练框架，将潜空间预测与像素级重构相结合……（摘要原文在此处截断）

    arXiv:2612.18609v1 Announce Type: cross  Abstract: Ultrasound (US) is a routinely acquired imaging modality in clinical practice, due to its low cost, portability and non-invasive nature. However, US-based clinical decision-making relies on fine-grained visual features that can be degraded by speckle and acquisition-dependent artifacts (i.e. depth attenuation, acoustic shadowing, and blur). Masked Autoencoders (MAEs) learn robust representations from only a few image patches, but rely solely on pixel-based reconstruction, learning redundant low-level features and remaining sensitive to pixel-level noise. In contrast, Joint Embedding Predictive Architectures (JEPAs) learn higher-level representations by predicting directly in the latent space, but overlook low-level spatial details, limiting the encoder's ability to capture subtle visual patterns crucial for accurate diagnosis. We propose DecJEPA, a Decoded-JEPA pretraining framework that combines latent-space prediction with pixel-leve
    
[^59]: 合成数据中的隐私与发布规模：最优披露力

    Privacy and Release Size in Synthetic Data: Optimal Disclosure Power

    [https://arxiv.org/abs/2612.18601](https://arxiv.org/abs/2612.18601)

    该论文提出了以“最优披露力”上限为核心的新型合成数据隐私准则，并估计出满足该准则的最大安全发布规模（发布容量），表明控制发布数量可以在不牺牲数据质量的前提下实现隐私保护。

    

    现代AI生成器可以在不暴露真实记录的情况下共享敏感数据集的合成版本。然而，发布更多的合成数据会让攻击者更容易判断某条特定记录是否在训练集中。现有的防御方法（如差分隐私）通常通过在训练过程中注入更多噪声来应对，这会降低数据质量，却没有揭示一个更小、更干净的发布是否已经足够安全。我们为合成数据发布引入了一种新的隐私准则，并估计满足该准则的最大发布规模。该准则为“最优披露力”设定上限，即在固定假阳性限值下，仅凭发布内容检测成员资格的最高概率。对于带噪随机梯度下降，我们估计了“发布容量”，即在指定的替换次数下满足该上限的最大规模。在正则性和缩放条件下，该规模（视为固定）下的披露力被上限加上一个趋近于零的误差项所界定。

    arXiv:2612.18601v1 Announce Type: new  Abstract: Modern AI generators can share synthetic versions of sensitive datasets without exposing real records. Yet, publishing more synthetic data makes it easier for attackers to tell whether a specific record was in the training set. Existing defenses like differential privacy typically respond by injecting more noise during training, degrading data quality without revealing whether a smaller, cleaner release would already be safe. We introduce a new privacy criterion for synthetic data releases and estimate the largest release that satisfies it. The criterion caps optimal disclosure power, the highest probability of detecting membership from the release alone at a fixed false-positive limit. For noisy stochastic gradient descent, we estimate release capacity, the largest size meeting this cap across specified replacements. Under regularity and scaling conditions, power at that size, treated as fixed, is bounded by the cap plus a vanishing err
    
[^60]: UFST：基于证据路由的不确定性引导视图融合用于空间域识别

    UFST: Uncertainty-Guided View Fusion via Evidential Routing for Spatial Domain Identification

    [https://arxiv.org/abs/2612.18600](https://arxiv.org/abs/2612.18600)

    UFST提出了一种基于证据路由的不确定性引导视图融合框架，通过为空间和表达信息逐斑点估计Dirichlet意见来评估可靠性，并利用目标性Universum生成处理模糊边界区域，从而提升空间转录组学中空间域识别的准确性。

    

    空间域识别是空间转录组学中的一项基础任务，需要有效整合空间信息与转录组信息。然而，这两种信息源在不同斑点上的可靠性存在差异：空间关系在组织边界附近可能产生误导，而基因表达信息则可能因稀疏性和噪声而质量下降。我们提出了UFST，一种基于证据路由的不确定性引导视图融合框架，它将空间—表达信息的整合建模为逐斑点的可靠性决策。UFST为空间表示和表达表示估计Dirichlet意见，并利用空间不确定性来调节表达信息对每个斑点的贡献。当两个视图都无法提供可靠证据时，我们通过目标性Universum生成（Targeted Universum Generation, TUG）保留由此产生的不确定性，该方法能够识别潜在的模糊边界邻域，并对其中间表示进行正则化。

    arXiv:2612.18600v1 Announce Type: cross  Abstract: Spatial domain identification is a fundamental task in spatial transcriptomics, requiring effective integration of spatial and transcriptomic information. However, the reliability of these two sources varies across spots: spatial relationships may become misleading near tissue boundaries, whereas expression information can be degraded by sparsity and noise. We propose UFST, an uncertainty-guided view fusion framework based on evidential routing, which formulates spatial--expression integration as a spot-wise reliability decision. UFST estimates Dirichlet opinions for the spatial and expression representations and uses spatial uncertainty to modulate the contribution of expression information for each spot. When neither view provides reliable evidence, we preserve the resulting uncertainty through Targeted Universum Generation (TUG), which identifies potentially ambiguous boundary neighborhoods and regularizes their intermediate represe
    
[^61]: 中毒的密钥还是被擦除的权重？大语言模型遗忘的免梯度审计

    Poisoned Keys or Erased Weights? Gradient-Free Auditing of LLM Unlearning

    [https://arxiv.org/abs/2612.18595](https://arxiv.org/abs/2612.18595)

    提出免梯度审计方法 PK-Audit，通过“柏拉图密钥”在供体模型与被遗忘模型之间替换主题向量，以区分大语言模型遗忘是真正擦除了权重还是仅仅毒化了触发召回的密钥。

    

    机器遗忘旨在无需从头重新训练的情况下，擦除大语言模型中存储的特定数据和事实。但在使用这种方法时，很难从外部判断数据是否真正从模型权重中被移除，还是仅仅触发记忆召回的“密钥”被下毒了。当前的审计通常依赖于重新学习，这会修改模型的权重，并将原始记忆与快速的新学习混合在一起。现有的探测方法只能检测相关性；它们无法验证权重被冻结的模型是否仍然能够检索出答案。我们提出了 PK-Audit（柏拉图密钥遗忘审计），一种免梯度测试，它仅使用保留样本进行对齐拟合。利用“柏拉图密钥”，我们在仍持有该信息的供体模型与被冻结的遗忘模型之间计算正交旋转和缩放因子，然后在一至三层中替换主题向量。为了检查信息泄露，我们对随机的（基线）进行测试

    arXiv:2612.18595v1 Announce Type: cross  Abstract: Machine unlearning focuses on erasing specific data and facts stored in an LLM without requiring retraining from scratch. But when using this method, it is hard to tell from the outside whether the data was truly removed from the model's weights, or if only the key that triggers recall was poisoned. Current audits often rely on relearning, which modifies the model's weights and blends original memory with fast new learning. Existing probes only detect correlations; they do not verify whether a model with frozen weights can still retrieve the answer. We propose PK-Audit (Plato's Key Unlearning Audit), a gradient-free test that fits its alignment using only retained examples. Using Plato's Key, we compute an orthogonal rotation and a scale factor between a donor model (which still holds the information) and the frozen unlearned model, then replace the subject vectors across one to three layers. To check for leakage, we test against a ran
    
[^62]: 量化多模态大语言模型中的偏见：弃权偏移与输出不稳定

    Bias in Quantized MLLMs: Abstention Shifts and Output Instability

    [https://arxiv.org/abs/2612.18591](https://arxiv.org/abs/2612.18591)

    该研究发现量化主要改变多模态大语言模型的基准弃权行为而非刻板印象方向，其核心风险是小模型量化后出现的输出崩溃，因此建议综合评估偏见方向、弃权率、无效输出与生成质量。

    

    多模态大语言模型（MLLM）在部署前越来越多地进行量化，但其在训练后量化下的偏见行为仍不清楚。我们在SB-Bench/BBQ-V、UTKFace和MSCOCO数据集上，评估了Qwen3-VL-Instruct在三个模型规模和四种量化设置下的表现，并以LLaVA-v1.5-7B作为跨模型家族的基线。我们发现W4A16量化主要改变的是基准所定义的弃权行为（即在模糊的SB-Bench/BBQ-V问题上选择UNKNOWN的比例），而非刻板印象的方向：无偏见答案率的变化幅度很大，而刻板印象方向的置信区间大多包含零。关键风险在于输出崩溃，尤其是对于2B-AWQ这类小模型，这可能使总体偏见分数产生误导性结论。这些结果促使我们建议将弃权率、无效输出、刻板印象方向、人口统计准确性和生成质量一并纳入报告。

    arXiv:2612.18591v1 Announce Type: cross  Abstract: Multimodal large language models (MLLMs) are increasingly quantized before deployment, yet their bias behavior under post-training quantization remains unclear. We evaluate Qwen3-VL-Instruct across three scales and four quantization settings, with LLaVA-v1.5-7B as a cross-family baseline, on SB-Bench/BBQ-V, UTKFace, and MSCOCO. We find that W4A16 quantization mainly shifts benchmark-defined abstention behavior, measured as UNKNOWN-selection on ambiguous SB-Bench/BBQ-V questions, rather than stereotype direction: unbiased-answer rates vary widely, while stereotype-direction confidence intervals mostly include zero. The key risk is output collapse, especially for small models such as 2B-AWQ, which can make aggregate bias scores misleading. These results motivate reporting abstention, invalid outputs, stereotype direction, demographic accuracy, and generation quality together.
    
[^63]: 刻画学习者英语表示中的母语差异

    Characterizing Native-Language Variation in Learner English Representations

    [https://arxiv.org/abs/2612.18590](https://arxiv.org/abs/2612.18590)

    该研究在表示层面刻画学习者英语中的母语变异，证明冻结的预训练编码器能够线性恢复母语相关信息，且该信息在控制语料库、主题和表面形式后仍稳定超过 TF-IDF 词面特征基线。

    

    学习者英语会随写作者的母语（L1）发生系统性变化。母语识别（Native Language Identification）研究已表明这种变异支持准确的母语预测，但仅凭分类准确率无法揭示这种变异在模型表示内部如何呈现，也无法说明其中有多少可以归结为表面词汇线索。因此，我们提出一个表示层面的问题：与母语相关的变异能否从冻结的预训练编码器中线性恢复，以及在控制语料库、主题和表面形式后还有多少保留下来？我们在 Write & Improve 2024 和 EFCAMDAT 这两个语料库设计不同的学习者作文语料库上探测了五个编码器。在两个语料库上，所有五个编码器恢复的母语相关信息均高于控制基线，并在词一元-二元 TF-IDF 基线上表现出一致的正向优势。单语与多语编码器表现相当，多语预训练并未显示出一致的优势。

    arXiv:2612.18590v1 Announce Type: cross  Abstract: Learner English varies systematically with the writer's first language (L1). Native Language Identification has shown that this variation supports accurate L1 prediction, but classification accuracy alone does not tell us how the variation appears inside a model's representations, or how much of it reduces to surface lexical cues. We ask a representation-level question instead: is L1-associated variation linearly recoverable from frozen pretrained encoders, and how much of it survives controls on corpus, topic, and surface form? We probe five encoders on essays from Write & Improve 2024 and EFCAMDAT, two learner corpora with different corpus designs. Across both corpora, all five encoders recover L1-associated information above control baselines and show consistent positive margins over a word unigram-bigram TF-IDF baseline. Monolingual and multilingual encoders perform comparably, with no consistent advantage for multilingual pretrain
    
[^64]: 读懂聊天室：面向自动化管理的爱尔兰休闲足球社区意图分类

    Reading the Chat Room: Classifying Intents within an Irish Casual Football Community for Use in Automated Admin

    [https://arxiv.org/abs/2612.18583](https://arxiv.org/abs/2612.18583)

    该研究针对爱尔兰WhatsApp休闲足球群组，提出了一种结合语言与非语言特征的分层树模型集成系统（包含微调的20亿参数决策模型），在应对爱尔兰英语模糊表达的七分类意图任务上达到0.855宏F1，并在95%精确率下自动处理70%的报名和86%的退出，无需球员安装任何应用。

    

    休闲足球通过WhatsApp群组组织，管理员必须阅读每一条回复才能确认谁将参加比赛。我们部署了一个系统，能够自动解读消息并记录报名与退出，无需球员安装报名应用或遵循刻板的协议。爱尔兰英语给NLP方法带来了挑战：回复中往往没有直接的“是”或“否”，发送者常常表达不确定性，或仅含蓄地暗示其出席意向。一个在语言与非语言特征之上构建的分层树模型集成堆叠系统，其中一个输入为经过微调的20亿参数决策模型，在七分类意图分类任务上达到了0.855的宏F1分数。在95%的精确率下，该系统可完全自动化处理70%的报名和86%的退出；较为不确定的消息则由聊天机器人进行澄清。我们主张自动化阈值应根据节省的时间而非任意的精确率目标来确定，并从两个可测量的时长中推导出了这一截止阈值。该系统……

    arXiv:2612.18583v1 Announce Type: new  Abstract: Casual football is organised in WhatsApp groups, where admins must read every reply to ascertain who is playing. We deploy a system that interprets messages and records sign-ups and withdrawals automatically, without asking players to install an RSVP app or to follow prescriptive protocols. Hiberno-English complicates the NLP approach: replies often lack a plain yes or no, and senders readily express uncertainty or merely imply their RSVP. A hierarchical stack of tree ensembles over linguistic and non-linguistic features, with a fine-tuned 2B-parameter decision model as one input, reaches 0.855 macro F1 on seven-way intent classification. At 95% precision it fully automates 70% of sign-ups and 86% of withdrawals; less certain messages are clarified by a chatbot. We argue that automation thresholds should be derived from time saved rather than arbitrary precision targets, and we derive this cutoff from two measurable durations. The system
    
[^65]: 通过可扩展的推理时搜索协调强化学习智能体

    Coordinating RL Agents through Scalable Inference-Time Search

    [https://arxiv.org/abs/2612.18577](https://arxiv.org/abs/2612.18577)

    提出ATLAS方法，让每个智能体各自以独立的潜在向量为条件并共同优化联合目标，在无需额外训练且计算成本可忽略的情况下扩展了推理时可搜索的策略空间，持续刷新了多智能体强化学习协调任务的最先进水平。

    

    多智能体强化学习（MARL）是大规模系统控制（如电网和交通网络）的一种强大方法，在这类系统中，数十到数百个智能体必须进行有效协调。此外，这类系统通常运行在数字或模拟环境中，这使得推理时搜索能够显著提升零样本性能。目前该领域的领先方法是COMPASS，它构建了一个以潜在向量为条件的连续策略族，可以在测试时进行高效搜索，但它要求所有智能体共享同一个潜在向量，从而限制了可达联合策略的空间。我们提出了ATLAS，这是一个简单的扩展：每个智能体以其自身的潜在向量为条件，同时仍然优化联合目标。这以几乎可以忽略的计算成本扩展了可搜索的策略空间，并且不需要任何额外的训练。ATLAS在多个任务上持续创造了新的最先进水平……

    arXiv:2612.18577v1 Announce Type: cross  Abstract: Multi-Agent Reinforcement Learning (MARL) is a powerful approach to large-scale systems control, such as power grids and traffic networks, where dozens to hundreds of agents must coordinate effectively. Furthermore, such systems often operate in digital or simulated settings, which allows for inference-time search to significantly improve upon zero-shot performance. A current leading approach in this setting is COMPASS, which builds a continuous family of policies conditioned on latent vectors that can be efficiently searched at test time, but requires all agents to share a single latent vector, limiting the space of reachable joint policies. We introduce ATLAS, a simple extension in which each agent conditions on its own latent vector while still optimising a joint objective. This expands the searchable policy space at negligible computational cost and requires no additional training. ATLAS consistently sets a new state-of-the-art on 
    
[^66]: 基于图的多站点水位时间序列洪水波追踪：以中欧蒂萨河为例的案例研究

    Graph-based flood-wave tracking from multi-station water-level time series: a case study on the Tisza River, Central Europe

    [https://arxiv.org/abs/2612.18574](https://arxiv.org/abs/2612.18574)

    该论文提出了一种基于有向无环图的新框架，将多站点水位峰值建模为图的顶点与边，实现了受调节低地河流中洪水波传播模式的可重复识别与分析，并以蒂萨河为例进行了验证。

    

    在受人工调节的低地河流中，洪水波的传播难以从长期多站点水位记录中重建，因为水文过程线的峰值在测站之间可能被延迟、衰减、分裂、合并或发生形态转变。我们引入了一个基于图的框架，用于可重复地识别和分析这类传播模式。局部水位峰值被表示为有向图的顶点，而边则根据预设的传播时间界限，将下游相邻站点上时间上合理的峰值连接起来。所得到的图是有向无环图，使得洪水波能够通过特征路径的等价类进行形式化表示，同时保留模糊的峰值关联。图简化程序进一步支持在选定河段边界之间进行传播分析，且不会丢失相应的洪水波数量和峰到峰传播时间信息。

    arXiv:2612.18574v1 Announce Type: cross  Abstract: Flood-wave propagation in regulated lowland rivers is difficult to reconstruct from long-term multi-station water-level records because hydrograph peaks may be delayed, attenuated, split, merged, or transformed between gauging stations. We introduce a graph-based framework for the reproducible identification and analysis of such propagation patterns. Local water-level peaks are represented as vertices of a directed graph, while edges connect temporally plausible peaks at consecutive downstream stations according to prescribed propagation-time bounds. The resulting graph is directed and acyclic, allowing flood waves to be formally represented through equivalence classes of characteristic paths while retaining ambiguous peak associations. A graph-reduction procedure further enables analysis of propagation between selected river-section boundaries without losing the corresponding flood-wave counts and peak-to-peak propagation times. The f
    
[^67]: 基于CTC的语音与文本识别的认证式帧剪枝

    Certified Frame Pruning for CTC-Based Speech and Text Recognition

    [https://arxiv.org/abs/2612.18572](https://arxiv.org/abs/2612.18572)

    该论文提出了CTC识别中的认证式帧剪枝理论，证明了完整与压缩转录分布间的编辑Wasserstein-1距离恰好等于期望转录长度的减少量，并据此设计出动态规划与贪心算法，在保证识别决策可被认证的前提下移除超过一半的帧。

    

    在基于连接主义时序分类（CTC）的语音和文本识别中，解码器可能反复读取相同的帧概率，以搜索不同的关键词或对来自不同词典的词进行评分。我们研究了在保持这些决策不变的前提下，哪些帧可以被移除。对于任意保留帧的集合，我们证明了完整转录分布与压缩后转录分布之间的编辑Wasserstein-1距离等于期望转录长度的减少量。这一恒等式催生了一个在失真预算下保留最少帧数的动态规划方法，以及一种其失真可被精确计算的快速贪心替代方案。我们给出了能够认证关键词决策与词典胜出者的条件，并对归一化词典分布的变化给出了界限。在语音和场景文本基准测试中，贪心选择方法总体上移除了超过一半的帧，并紧密匹配最优帧数。通过选择性回退或帧（原文在此处截断）

    arXiv:2612.18572v1 Announce Type: cross  Abstract: In speech and text recognition with connectionist temporal classification (CTC), a decoder may read the same frame probabilities repeatedly to search for different keywords or score words from different lexicons. We study which frames can be removed while preserving these decisions. For any set of retained frames, we prove that the edit Wasserstein-1 distance between the full and compressed transcript distributions equals the decrease in expected transcript length. This identity yields a dynamic program that retains the fewest frames under a distortion budget and a fast greedy alternative whose distortion can be computed exactly. We give conditions that certify keyword decisions and lexicon winners, and bound the change in the normalized lexicon distribution. Across speech and scene text benchmarks, greedy selection removes over half the frames in aggregate and closely matches the optimal frame counts. With selective fallback or frame 
    
[^68]: 当安全防护与任务准确性在带有“断路器”机制的语言模型中出现背离时

    When Safety and Task Accuracy Diverge in Language Models with Circuit Breakers

    [https://arxiv.org/abs/2612.18568](https://arxiv.org/abs/2612.18568)

    研究表明，在带有断路器防护的语言模型中，门控激活裁剪可以在任务准确率几乎不变的情况下使有害请求顺从率从 0.19% 飙升至 68.27%，说明仅凭任务准确率无法反映模型安全性的实际削弱。

    

    语言模型能否在其安全防护机制减弱的情况下仍然保持遵循指令的能力？我们研究了两个带有断路器的开放权重模型：Llama 3 8B 和 Mistral 7B。在我们的基准测试对比中，我们沿着一个由会引发不连贯回应的请求和良性对照样本估计出的方向对激活值进行裁剪。普通裁剪使用单一阈值来决定哪些词元状态需要被修改以及修改的幅度；而门控裁剪则将这两个决策分离开来。在两个模型上，门控裁剪在所有三个能力基准测试中都获得了比普通裁剪更高的准确率。在 Llama 上，门控裁剪前后的 IFEval 准确率几乎完全一致（67.7% 和 67.8%），但模型在 AdvBench 上对有害请求的顺从率却从 520 个请求中的 1 个上升到 355 个（0.19% 升至 68.27%）。在 Mistral 上，IFEval 准确率下降了 5.2 个百分点，而 AdvBench 顺从率从 520 个请求中的 0 个上升到 120 个（23.08%）。因此，仅凭任务准确率可能会得出具有误导性的结论。

    arXiv:2612.18568v1 Announce Type: new  Abstract: Can a language model retain its ability to follow instructions even as its safeguards weaken? We study two open-weight models with circuit breakers, Llama 3 8B and Mistral 7B. In our benchmark comparison, we clip activations along a direction estimated from requests that elicit incoherent responses and from benign controls. Plain clipping uses one threshold to determine which token states to change and how far to move them. Gated clipping separates these decisions. On both models, gated clipping yields higher accuracy than plain clipping on all three capability benchmarks. On Llama, IFEval accuracy is nearly identical before and after gated clipping (67.7% and 67.8%), while harmful compliance on AdvBench rises from 1 to 355 of 520 requests (0.19% to 68.27%). On Mistral, IFEval accuracy falls by 5.2 percentage points and AdvBench compliance rises from 0 to 120 of 520 requests (23.08%). Task accuracy alone can therefore give a misleading p
    
[^69]: 超越算术平均：面向可穿戴心率估计的自适应路由的比较器感知评估

    Beyond Arithmetic Averaging: Comparator-Aware Evaluation of Adaptive Routing for Wearable Heart-Rate Estimation

    [https://arxiv.org/abs/2612.18566](https://arxiv.org/abs/2612.18566)

    提出了一种比较器感知的离线评估协议来评估可穿戴心率估计中的自适应路由，结果表明经审计的低分位数路由器虽优于算术平均，但其误差降低仍略逊于固定学习式双边融合，说明分段选择并不必然超越更强的固定估计器。

    

    当可穿戴心率路由器优于算术平均时，仅凭这一比较无法说明分段选择是否在更强的固定估计器之外带来了附加价值。我们提出了一种比较器感知的离线评估协议，在有标签的保留片段上比较五种程序：算术平均基线、固定学习式双边融合、经审计的低分位数路由器、训练选择的策略，以及标签知情的oracle（理想上界）。我们将其应用于多姿势不对称感知智能双边观测（MAIBO）数据集，该数据集包含来自1,086名参与者标识符的57,797个双边光电容积脉搏波（PPG）片段。平均绝对误差在参与者-姿势单元格内、姿势内的参与者之间，以及卧、坐、站三种姿势之间进行等权平均。经审计的路由器优于算术平均，但固定融合实现了略大的误差降低（0.254对0.239次/分钟）。训练选择的策略为0。（原文摘要在此处中断）

    arXiv:2612.18566v1 Announce Type: new  Abstract: When a wearable heart-rate router outperforms arithmetic averaging, that comparison alone cannot show whether segment-wise selection adds value beyond a stronger fixed estimator. We present a comparator-aware offline evaluation protocol comparing five procedures on labeled held-out segments: the arithmetic-mean baseline, fixed learned bilateral fusion, the audited lower-quantile router, a training-selected policy, and a label-informed oracle. We apply it to the Multi-posture Asymmetry-aware Intelligent Bilateral Observation (MAIBO) dataset: 57,797 bilateral photoplethysmography segments from 1,086 participant identifiers. Mean absolute error is averaged within participant-posture cells, across participants within posture, and equally across lying, sitting, and standing. The audited router improved on averaging, but fixed fusion achieved a slightly larger reduction (0.254 versus 0.239 beats per minute). The training-selected policy had 0.
    
[^70]: FedIBS：基于内在偏置选择的联邦视觉-语言适配

    FedIBS: Federated Vision-Language Adaptation via Intrinsic Bias Selection

    [https://arxiv.org/abs/2612.18557](https://arxiv.org/abs/2612.18557)

    FedIBS 提出了一种无附加模块的联邦视觉-语言模型适配框架，仅微调前馈网络投影中的内在偏置参数，即可在零额外推理开销下实现鲁棒的联邦适配。

    

    大型视觉-语言模型（VLM）的联邦适配在隐私敏感的应用中极具吸引力，但必须应对客户端数据异构性、严格的通信预算以及设备端推理约束等挑战。近期的方法主要引入附加型的适配接口，例如可学习的提示或适配器模块，它们将额外的可训练组件附加到冻结的主干网络上，从而增加了参数量和推理延迟。我们挑战这种附加式范式并提出问题：能否仅通过紧凑的内在接口实现鲁棒的联邦视觉-语言模型适配？我们以 FedIBS（Federated Intrinsic Bias Selection，联邦内在偏置选择）回答了这一问题，这是一个无模块的框架，仅微调前馈网络投影中的偏置参数。FedIBS 作用于现有的主干网络参数，不引入任何额外的推理成本。为了使这种紧凑的内在适配在异构客户端环境下可行，我们进一步……（原文摘要在此处截断）

    arXiv:2612.18557v1 Announce Type: new  Abstract: Federated adaptation of large vision-language models (VLMs) is appealing for privacy-sensitive applications but must contend with client data heterogeneity, strict communication budgets, and on-device inference constraints. Recent methods predominantly introduce additive adaptation interfaces, such as learnable prompts or adapter modules, which attach extra trainable components to the frozen backbone, inflating both parameter counts and inference latency. We challenge this additive paradigm and ask: can robust federated VLM adaptation be achieved through a compact intrinsic interface alone? We answer this question with FedIBS (Federated Intrinsic Bias Selection), a module-free framework that fine-tunes only the biases in feed-forward network projections. FedIBS operates on existing backbone parameters and introduces zero additional inference cost. To make such compact intrinsic adaptation viable under heterogeneous clients, we further pr
    
[^71]: PoSE：用于时间序列异常检测的互补预测能量与结构能量

    PoSE: Complementary Predictive and Structural Energies for Time Series Anomaly Detection

    [https://arxiv.org/abs/2612.18552](https://arxiv.org/abs/2612.18552)

    PoSE 将预测能量与多尺度窗口统计量偏差相结合，即使在预测器适应持续性异常、预测误差被削弱的情况下也能保留检测信号，从而在多个冻结预测基础模型上显著提升时间序列异常检测性能。

    

    当持续性异常进入预测器的输入上下文时，预测结果可能开始跟随该异常，从而降低用于检测异常的预测误差。我们提出了点与形状证据，这是一种源适配的检测器，它将预测能量与多尺度窗口统计量的偏差相结合。我们刻画了在有限的预测适应下预测能量能够保留多少，并识别出预测变化无法抵消的成分。在三个冻结的预测基础模型上，相对于单纯使用预测误差，PoSE 在 TSB-AD-U 上将 PR 曲面下体积从 0.29–0.30 提升至 0.38–0.39，在 EasyTSAD 上将平均精度从 0.18–0.20 提升至约 0.34。在 EasyTSAD 上，使用 Chronos-2 的 PoSE 相比无预测器的结构基线还将平均精度提高了 0.062。多变量场景下的结果好坏参半，且 PoSE 需要干净的目标历史数据用于归一化。

    arXiv:2612.18552v1 Announce Type: cross  Abstract: When a persistent anomaly enters a forecaster's input context, the forecast can begin to follow it, reducing the prediction error used to detect it. We introduce Point and Shape Evidence (PoSE), a source-fitted detector that combines predictive energy with deviations in multiscale window statistics. We characterize how much predictive energy can remain under bounded forecast adaptation and identify a component that forecast changes cannot cancel. Across three frozen forecasting foundation models, PoSE improves the precision--recall volume under the surface from 0.29--0.30 to 0.38--0.39 on TSB-AD-U and average precision from 0.18--0.20 to approximately 0.34 on EasyTSAD, relative to plain forecast error. On EasyTSAD, PoSE with Chronos-2 also improves average precision by 0.062 over a forecaster-free structural baseline. Multivariate results are mixed, and PoSE requires a clean target history for normalization.
    
[^72]: 一种受伽罗瓦启发的盒几何模型用于有序语义关系

    A Galois-Inspired Box Geometry for Ordered Semantic Relation

    [https://arxiv.org/abs/2612.18548](https://arxiv.org/abs/2612.18548)

    该论文提出一个基于伽罗瓦连接的盒几何框架，利用轴对齐盒子的包含关系建模语义蕴含并用并运算组合语义，在 HyperLex 上方向性准确率达 91–93%、超过最佳基线 12 个百分点，并在 SNLI 上的表现优于已发表的盒子方法。

    

    我们提出了一个框架，用于学习自然语言与轴对齐盒子完备格之间的近似伽罗瓦连接。抽象函数 $\alpha_\theta$ 将句子映射为盒子，其中包含关系建模蕴含，而并运算组合语义。具体化函数 $\gamma_\phi$ 从盒子表示中重构嵌入向量，从而实现往返保真度评估。我们证明，在代理校准的条件下，有界的伽罗瓦一致性损失蕴含一个近似伽罗瓦连接，并通过实验验证了该上界。在 HyperLex 数据集上，我们的模型在 GloVe、Word2Vec 和 SBERT 三种编码器上均达到 91–93% 的方向性准确率（在分级词对中正确识别上位词），超过最佳非对称投影基线 12 个百分点，表明非对称包含几何在不同编码器上都能被一致地学习到。在 SNLI 数据集上，我们的模型在二元 F1（0.…指标上超过了已发表的盒子方法。

    arXiv:2612.18548v1 Announce Type: new  Abstract: We present a framework for learning approximate Galois connections between natural language and a complete lattice of axis-aligned boxes. The abstraction function $\alpha_\theta$ maps sentences to boxes where containment models entailment and joins compose meanings. The concretization function $\gamma_\phi$ reconstructs embeddings from box representations, enabling round-trip fidelity evaluation. We prove that bounded Galois consistency loss implies an approximate Galois connection, conditional on surrogate calibration, and verify this bound empirically. On HyperLex, our model achieves 91-93% directionality accuracy (correctly identifying the hypernym in graded pairs) across GloVe, Word2Vec, and SBERT, exceeding the best asymmetric projection baseline by 12 percentage points and demonstrating that asymmetric containment geometry is learned consistently across encoders. On SNLI, our model outperforms published box methods on binary F1 (0.
    
[^73]: 基于启动子基序计数与生物学上下文嵌入的多品种水稻干旱响应基因调控预测

    Drought-Responsive Gene Regulation Prediction in Multi-Variety Rice Using Promoter Motif Counts and Biological Context Embeddings

    [https://arxiv.org/abs/2612.18528](https://arxiv.org/abs/2612.18528)

    该论文提出GatedFusion模型（带可学习sigmoid门控的双向LSTM），融合启动子基序计数与生物学上下文嵌入，并结合层次化焦点损失处理数据不平衡，在多品种水稻干旱响应基因调控方向预测任务上取得了最佳性能。

    

    我们研究了一个二分类问题，即从1,000 bp启动子序列和生物学上下文元数据来预测水稻中干旱响应基因的调控方向（上调或下调）。我们使用了来自RiceMetaSys数据库的44,502个样本，涵盖13个水稻品种、8种组织类型和6个发育阶段。我们构建了一个85维特征向量，融合了54种已知顺式调控基序的计数、四种序列组成统计特征以及独热编码的生物学上下文信息。我们提出了GatedFusion模型——一种带有可学习sigmoid门控的双向LSTM，能够动态地对基序表示与生物学上下文嵌入进行加权融合，并与六种基线架构进行了对比评估。此外，我们设计了自定义的层次化焦点损失来应对由高度偏斜的品种分布所导致的类别与条件双重不平衡问题。GatedFusion取得了最佳的Matthews相关系数（MCC = 0.4213）以及ROC-AUC = 0.7的性能表现。

    arXiv:2612.18528v1 Announce Type: cross  Abstract: We address the binary classification problem of predicting drought-responsive gene regulation direction (up- vs. down-regulated) in rice from 1,000 bp promoter sequences and biological context metadata. We use 44,502 samples from the RiceMetaSys database consisting of 13 rice varieties, 8 tissue types, and 6 developmental stages. We engineer an 85-dimensional feature vector combining counts of 54 known cis-regulatory motifs, four compositional sequence statistics, and one-hot-encoded biological context. We propose GatedFusion, a bidirectional LSTM with a learned sigmoid gate that dynamically weights motif representations against biological context embeddings, and evaluate it against six baseline architectures. A custom HierarchicalFocalLoss addresses simultaneous class and condition imbalance arising from the highly skewed variety distribution. GatedFusion achieves the best Matthews Correlation Coefficient (MCC = 0.4213), ROC-AUC = 0.7
    
[^74]: 基于鲁棒性引导的模因搜索学习可监测规约以实现早期故障检测

    Learning Monitorable Specifications for Early Failure Detection via Robustness-Guided Memetic Search

    [https://arxiv.org/abs/2612.18518](https://arxiv.org/abs/2612.18518)

    该论文的核心贡献是揭示了纯过去信号时序逻辑的公式空间可由鲁棒性语义诱导的泛化/限制关系自然组织，并据此提出一组可靠的结构化重写规则与鲁棒性引导的模因搜索方法，从历史轨迹中学习可监测的时序逻辑规约，实现系统故障的早期检测。

    

    早期故障检测旨在尽早识别系统故障的前兆，以便及时采取纠正性干预。一种有前景的方法是从历史系统轨迹中学习可解释的时序逻辑规约，并将其用作形式化的运行时监测器，在系统执行过程中检测此类前兆并给出不可撤销的判定。然而，现有的学习方法将公式空间视为非结构化的组合搜索问题，往往忽略了其形式化语义结构。为解决这一局限，我们聚焦于纯过去信号时序逻辑，并证明其公式天然地由其定量语义（即鲁棒性）所诱导的泛化与限制关系加以组织。我们识别出一组结构化重写规则，可将一个公式转化为更泛化或更受限的公式，并证明这些重写相对于上述关系是可靠的（sound）。我们利用这一理论……（摘要原文在此处截断）

    arXiv:2612.18518v1 Announce Type: new  Abstract: Early failure detection aims at identifying precursors of system failures early enough to enable corrective intervention. One promising approach is to learn interpretable temporal logic specifications from historical system traces and use them as formal runtime monitors that detect such precursors during system execution, issuing irrevocable verdicts. Existing learning methods, however, treat the formula space as an unstructured combinatorial search problem, often ignoring its formal semantic structure. To address this limitation, we focus on pure-past Signal Temporal Logic and show that its formulas are naturally organized by relations of generalization and restriction induced by its quantitative semantics, i.e., robustness. We identify a set of structural rewriting rules that transform a formula into a more general or more restrictive one, and prove that these rewritings are sound with respect to these relations. We leverage this theor
    
[^75]: 顶点受限多胞体的VC维

    The VC-dimension of vertex-bounded polytopes

    [https://arxiv.org/abs/2612.18511](https://arxiv.org/abs/2612.18511)

    本文精确确定了 $\mathbb{R}^d$ 中至多含 $k$ 个顶点的满维多胞体类的VC维为 $\Theta(dk\log_2\binom{k}{d})$，从而解决了Kupavskii于2020年提出的公开问题。

    

    我们在通用常数因子范围内确定了 $\mathbb{R}^d$ 中至多含 $k$ 个顶点的满维多胞体的VC维 $V(d,k)$：$V(d,k)\asymp dk\log_2\binom{k}{d}$，其中 $d\ge 4$，$k\ge d+1$。这解决了Kupavskii（Combinatorica, 2020）提出的公开问题。我们的下界构造依赖于“顶点超额” $k-d$。对于有界超额的情形，我们使用排列与网格矩形构造出一个可被 $d$-单纯形打散的集合。该网格构造也给出了 $4\le d<64$ 时大超额情形的下界。对于中间超额以及其余大超额情形，我们利用变形乘积与极性对偶构造出一个多胞体，其平移可打散一个点集。我们对该集合进行了两次扩大：首先，构造一个更大的多胞体，使其平移能够在该集合的若干个副本中独立地选取子集；然后，将此多胞体作为若干个棱锥的公共底座，使得每个锥顶可以选取……

    arXiv:2612.18511v1 Announce Type: cross  Abstract: We determine, up to universal constants, the VC-dimension $V(d,k)$ of full-dimensional polytopes in $\mathbb{R}^d$ with at most $k$ vertices: \[   V(d,k)\asymp dk\log_2\binom{k}{d},   \qquad d\ge 4,\quad k\ge d+1. \] This resolves the open problem posed by Kupavskii (Combinatorica, 2020).   Our lower-bound constructions depend on the \emph{vertex excess} $k-d$. For bounded excess, we use permutations and grid rectangles to construct a set shattered by $d$-simplices. The grid construction also gives the large-excess bound for $4\le d<64$. For intermediate excess and the remaining large-excess cases, we use deformed products and polarity to construct a polytope whose translates shatter a set of points. We enlarge this set twice. First, we construct a larger polytope whose translates can select subsets independently in several copies of the set. We then use this polytope as a common base for several pyramids, so that each apex can select 
    
[^76]: 神经运动生成器：无需示范的有序多目标运动学习

    Neural Motion Generator: Learning Ordered Multi-Goal Motion without Demonstrations

    [https://arxiv.org/abs/2612.18506](https://arxiv.org/abs/2612.18506)

    该论文提出神经运动生成器（NMG），仅凭机器人运动学模型从零训练闭环策略，无需示范、外部规划器或动作标签即可精确、反应式地完成有序多目标（关节空间与夹爪）的机器人操作控制。

    

    为多阶段操作开发机器人控制器，既需要高效的学习，也需要精确且具备反应性的运动执行。现有的神经运动规划器依赖于模仿来自离线求解器的昂贵轨迹数据集，而无模型强化学习方法则样本消耗大，且难以在连续的多个阶段中满足严格的位姿与朝向容差要求。为解决这些局限，我们提出了神经运动生成器（Neural Motion Generator, NMG），它仅利用机器人自身的运动学模型，从零开始为每台机器人训练一个闭环策略，在无需任何示范的情况下到达关节空间与夹爪目标的有序序列。为了在无需外部规划器的条件下构建可行的训练任务，NMG 反转了任务生成方式：通过对关节空间中的有界随机游走施加正向运动学映射并丢弃路径，确保每个目标序列都可以在零动作标签的条件下被求解。随后，NMG 优化一个主动目标 Transfor（摘要在此处截断）

    arXiv:2612.18506v1 Announce Type: cross  Abstract: Developing robotic controllers for multi-stage manipulation requires both efficient learning and precise, reactive motion execution. Existing neural motion planners rely on imitating costly trajectory datasets from offline solvers, while model-free reinforcement learning methods are sample-intensive and struggle to meet tight position and orientation tolerances across sequential stages. To address these limitations, we propose Neural Motion Generator (NMG), which trains one closed-loop policy per robot from scratch using only the robot's kinematic model to reach ordered sequences of joint-space and gripper goals without demonstrations. To construct feasible training tasks without an external planner, NMG reverses task generation by mapping bounded joint-space random walks through forward kinematics and discarding the paths, ensuring that every goal sequence is solvable with zero action labels. NMG then optimizes an active-goal Transfor
    
[^77]: EO-DINO：面向地球观测的无标签自蒸馏

    EO-DINO: Self-Distillation with No Labels for Earth Observation

    [https://arxiv.org/abs/2612.18500](https://arxiv.org/abs/2612.18500)

    EO-DINO通过共享编码器结合传感器特定适配器（波长条件化超网络、RGB和SAR适配器），将DINO式无标签自蒸馏扩展至光学与SAR遥感图像，并借助SIGReg正则化和掩码补丁预测学习遵循各向同性高斯分布的图像表示。

    

    我们提出了EO-DINO，这是一个地球观测基础模型，它通过传感器特定的输入和共享编码器，将DINO风格的自蒸馏扩展到光学和雷达图像。该模型将共享视觉编码器与三个轻量级的传感器特定输入适配器相结合。当提供波长信息时，波长条件化的动态超网络可支持不同的光学波段配置，例如Sentinel-2和Landsat；专用的RGB适配器和卷积SAR适配器分别处理高分辨率RGB图像和双极化雷达图像。训练采用师生框架，使用指数移动平均的教师模型以及增强的全局与局部视图。草图化各向同性高斯正则化通过鼓励学习到的图像表示遵循各向同性高斯分布来补充自蒸馏，同时掩码补丁预测保留了空间信息。这些目标共同学习图像表示……

    arXiv:2612.18500v1 Announce Type: cross  Abstract: We introduce EO-DINO, an Earth observation foundation model that extends DINO-style self-distillation to optical and radar imagery through sensor-specific inputs and a shared encoder. The model combines a shared vision encoder with three lightweight sensor-specific input adapters. A wavelength-conditioned dynamic hypernetwork supports different optical band configurations when wavelengths are provided, such as Sentinel-2 and Landsat; dedicated RGB and convolutional SAR adapters process high-resolution RGB and dual-polarization radar imagery. Training follows a teacher-student framework using an exponential-moving-average teacher and augmented global and local views. Sketched Isotropic Gaussian Regularization (SIGReg) complements self-distillation by encouraging the learned image representations to follow an isotropic Gaussian distribution, while masked patch prediction preserves spatial information. Together, these objectives learn ima
    
[^78]: 双线性鞍点优化中具有可变步长缩放的随机外梯度法的末次迭代中心极限定理

    Last-Iterate Central Limit Theorems for Stochastic Extragradient with Variable Stepsize Scaling in Bilinear Saddle-Point Optimization

    [https://arxiv.org/abs/2612.18494](https://arxiv.org/abs/2612.18494)

    本文首次为双线性鞍点优化中使用可变步长缩放的随机外梯度方法建立了末次迭代中心极限定理，从而在分布层面深化了对末次迭代收敛行为的理解。

    

    极小极大优化为涉及两组具有相反目标变量的变量问题提供了一般性框架。即使这些变量之间仅存在双线性相互作用，也可能产生旋转动力学。这可能阻碍标准随机算法在末次迭代意义下收敛。对于探索步和更新步采用不同步长尺度的随机外梯度方法可以解决这一问题并实现末次迭代收敛。然而，现有结果主要提供均方误差界，并未刻画末次迭代的分布。作为对末次迭代分布理解的第一步，我们聚焦于无约束双线性相互作用这一最基础的设定。在无约束的情况下，该问题更适合被表述为鞍点问题而非嵌套的极小极大问题。我们建立了针对该随机外梯度方法的末次迭代中心极限定理。

    arXiv:2612.18494v1 Announce Type: cross  Abstract: Minimax optimization provides a general framework for problems involving two groups of variables with opposing objectives. Even bilinear interaction between these variables can generate rotational dynamics. This can prevent standard stochastic algorithms from converging in the last-iterate sense. Stochastic extragradient with different stepsize scales for the exploration and update steps can address this issue and achieve last-iterate convergence. Existing results, however, mainly provide mean-squared error bounds and do not characterize the distribution of the last iterate.   As a first step toward a distributional understanding of the last iterate, we focus on the most basic setting of unconstrained bilinear interaction. In the absence of constraints, this problem is more naturally formulated as a saddle-point problem than as a nested minimax problem. We establish last-iterate central limit theorems for stochastic extragradient with 
    
[^79]: HistoGym：在观察预算约束下将全切片导航智能体与病理学家进行基准对比

    HistoGym: Benchmarking Whole-Slide Navigation Agents Against Pathologists under an Observation Budget

    [https://arxiv.org/abs/2612.18471](https://arxiv.org/abs/2612.18471)

    该论文提出 HistoGym，首个将全切片导航形式化为以查看图像块数量为代价的序贯决策问题的开放基准，首次使导航智能体与十九位病理学家在同一批乳腺癌淋巴结切片上的真实观看行为进行直接对比。

    

    病理学家通过在不同放大倍率下观察切片的局部区域来寻找病变，而大多数模型则会读取所有高倍率图像块。导航模型正不断涌现，但它们是在不同的数据和任务上进行测试的，因而既无法相互比较，也无法与病理学家比较。我们将全切片导航形式化为图像金字塔上的一个序贯决策问题：智能体从起始窗口出发，通过平移和缩放，最终到达二十倍放大下的肿瘤图像块，其代价是所查看的图像块数量。我们提出 HistoGym——一个开放基准，在公开的乳腺癌淋巴结切片上提供经过验证可求解的回合，涵盖九种起始窗口大小和三种病变大小。该基准将六类方法与十九位病理学家在同一批切片上的记录观看行为进行对比。结果揭示了一条分界线：使用图像块级肿瘤分类器对候选区域评分的方法，查看越多便能发现越多病变，达到 8……（原摘要在此处截断）

    arXiv:2612.18471v1 Announce Type: cross  Abstract: Pathologists find a lesion by viewing a small part of a slide at changing magnifications, whereas most models read every high-magnification tile. Navigation models are proliferating, but they were tested on different data and tasks and cannot be compared with one another or with pathologists. We formulate whole-slide navigation as a sequential decision problem on the image pyramid: an agent pans and zooms from a starting window to a tumour tile at twenty-fold magnification, and its cost is the number of tiles it views. We present HistoGym, an open benchmark with verified-solvable episodes at nine starting-window sizes and three lesion sizes on public breast-cancer lymph-node slides. It compares six families of methods with the recorded viewing of nineteen pathologists on the same slides. The results reveal a divide. Methods that score candidate regions with a tile-level tumour classifier find more lesions the more they view, reaching 8
    
[^80]: 部署偏移与平局情形下的主动偏好学习

    Active Preference Learning Under Deployment Shift and Ties

    [https://arxiv.org/abs/2612.18466](https://arxiv.org/abs/2612.18466)

    该论文针对反馈来源分布存在部署偏移且评分可能出现平局的现实场景，通过局部偏差-方差分析推导出使方差最小化的数据来源分配方案，并扩展至来源与回答对的联合选择，同时刻画了固定平局参数下Rao-Kupper模型的转变行为。

    

    在大语言模型后训练中，偏好标注成本高昂，这促使人们研究能够选取最具信息量的比较样本的主动学习方法。许多此类方法都假设存在一个单一且设定良好的二元偏好模型。然而在实践中，反馈来源（如任务领域或评分者群体）之间可能存在分歧，其在数据收集阶段与部署阶段的占比可能不同，且评分者可能会报告“平局”。当单个奖励模型无法表示所有来源的偏好时，改变标注数据的来源就会改变学习到的奖励模型，即使数据量无限也是如此。我们利用局部偏差-方差分析将这种持续性效应与估计误差区分开来。我们在使用精确重要性权重以保持部署目标的设计中，推导出使方差最小化的来源分配方案，并将该方法扩展到联合选择来源与回答对的情形。对于平局反馈，我们刻画了固定平局参数下Rao-Kupper模型中的一个转变：当平局出现……（摘要在此处被截断）

    arXiv:2612.18466v1 Announce Type: cross  Abstract: Preference labels are expensive in LLM post-training, motivating active methods that select the most informative comparisons. Many such methods assume a single, well-specified binary preference model. In practice, feedback sources, such as task domains or rater groups, may disagree, their proportions may differ between collection and deployment, and raters may report ties. When one reward model cannot represent all source preferences, changing where labels come from can change the learned reward model, even with unlimited data. We use a local bias-variance analysis to separate this persistent effect from estimation error. We derive the variance-minimizing source allocation among designs that use exact importance weights to preserve the deployment objective, and extend the approach to jointly select sources and response pairs. For tied feedback, we characterize a transition in the Rao-Kupper model with a fixed tie parameter: when ties a
    
[^81]: 从启发式算法到图神经网络：基于模块度的图聚类的系统性实验基准测试

    From Heuristics to Graph Neural Networks: A Systematic Experimental Benchmark of Modularity-Based Graph Clustering

    [https://arxiv.org/abs/2612.18459](https://arxiv.org/abs/2612.18459)

    本文首次系统性地在多种协议和大规模数据上对七种范式的17种模块度图聚类算法进行基准测试，发现经典启发式算法（VieClus和Leiden）在无需调优的情况下于纯模块度和可扩展性上领先于图神经网络方法。

    

    复杂网络中的社区发现通常被表述为模块度最大化问题。二十多年来，相关研究已分裂为两个基本独立的群体：仅使用图结构的经典组合启发式算法，以及通过连续模块度松弛引入节点属性的深度图神经网络（GNN）。由于每个群体主要只在自身范式内的方法之间进行测试，因此在解的质量、真值恢复能力、可扩展性和参数敏感性方面的关键权衡仍不明确。本文对来自七种范式的17种代表性聚类算法进行了基准测试，涵盖带属性的真实世界网络、规模高达33亿条边的拓扑基准数据集，以及具有可控噪声的合成图。在涵盖默认参数、硬件加速和超参数调优的三种实验协议下，我们发现经典启发式算法（VieClus和Leiden）在无需调优的情况下，在纯模块度和可扩展性方面表现领先。

    arXiv:2612.18459v1 Announce Type: cross  Abstract: Community detection in complex networks is often framed as modularity maximization. Over two decades, research has split into two largely separate communities: classical combinatorial heuristics that use only graph structure, and deep graph neural networks (GNNs) that include node attributes through continuous modularity relaxations. Because each community mostly tests against methods from its own paradigm, key trade-offs in solution quality, ground-truth recovery, scalability, and parameter sensitivity remain unclear. Here we benchmark 17 representative clustering algorithms from seven paradigms across attributed real-world networks, topology benchmarks with up to 3.3 billion edges, and synthetic graphs with controlled noise. Across three protocols covering default parameters, hardware acceleration, and hyperparameter tuning, we find that classical heuristics (VieClus and Leiden) lead in pure modularity and scalability without tuning.
    
[^82]: 论图神经网络解释的计算复杂性

    On the Computational Complexity of Explaining Graph Neural Networks

    [https://arxiv.org/abs/2612.18457](https://arxiv.org/abs/2612.18457)

    本文首次系统地形式化并完整刻画了图神经网络事实性与反事实性解释的计算复杂性，证明即使GNN固定不变这些解释问题仍是计算困难的，但对有界树宽图上的有界GNN则是固定参数可解的。

    

    我们研究了使用图神经网络（GNN）进行图分类的局部事后解释的计算复杂性。这些解释阐明了GNN为何在给定图上预测某个标签。解释这些预测对于GNN的安全部署至关重要，并能促进科学知识的发现。事实性解释会突出显示一个足以支撑该预测的子图，而反事实解释则会识别出能够翻转预测结果的最小改动。我们运用计算复杂性理论来分析这些解释，并做出了三项关键贡献。第一，我们形式化了刻画事实性与反事实性GNN解释的计算问题。第二，我们完整地刻画了这些问题的计算复杂性。我们的复杂性分析将GNN视为固定的对象，而非输入的一部分，并且证明了即使在这种设定下问题依然难以求解。第三，我们证明了对于固定的有界GNN，这些问题在有界树宽图（bounded-treewidth graphs）上是固定参数可解的。

    arXiv:2612.18457v1 Announce Type: new  Abstract: We study the computational complexity of local post-hoc explanations for graph classification using Graph Neural Networks (GNNs). These explanations clarify why a GNN predicts a label on a given graph. Explaining these predictions is key to their safe deployment and can enable scientific knowledge discovery. Factual explanations highlight a subgraph that suffices for the prediction, and counterfactual explanations identify a minimal change that flips it. We use computational complexity to analyse these explanations. We make three key contributions. First, we formalise computational problems that capture factual and counterfactual GNN explanations. Second, we fully characterise their computational complexity. Our complexity analysis treats the GNN as fixed, rather than as part of the input, and establishes hardness even in this setting. Third, we show that for fixed bounded GNNs, these problems are fixed-parameter tractable on bounded-tre
    
[^83]: Config2Weights：从架构配置生成大语言模型初始化权重

    Config2Weights: Generating LLM Initializations from Architecture Configurations

    [https://arxiv.org/abs/2612.18451](https://arxiv.org/abs/2612.18451)

    提出了Config2Weights生成式初始化框架，通过从预训练LLM权重集合中学习，能够根据新架构的配置（及可选任务嵌入）直接生成该架构的初始权重，从而避免从零开始训练LLM的高昂成本。

    

    从零开始训练大语言模型（LLM）的成本依然极其高昂，这促使人们对权重空间生成式建模作为直接参数合成途径的兴趣日益增长。然而，现有的生成式方法大多局限于小型视觉模型，或是特定于模型、以任务为条件的低秩适配器，而启发式模型扩展方法则依赖于僵化的、特定于架构的变换。我们提出了Config2Weights，这是一个生成式初始化框架，它从一组预训练的LLM权重中学习，在给定新架构的架构配置（以及任务信息可用时的任务嵌入）作为条件下，为其生成初始化权重。Config2Weights包含两个互补的变体：直接的配置到权重映射，以及在预训练的权重条件变分自编码器的潜在空间中运行的条件潜在流模型。我们对Config2Weights进行了评估

    arXiv:2612.18451v1 Announce Type: new  Abstract: Training large language models (LLMs) from scratch remains prohibitively expensive, motivating growing interest in weight-space generative modeling as a route to direct parameter synthesis. Existing generative approaches, however, are largely confined to small vision models or model-specific, task-conditioned low-rank adapters, while heuristic model expansion methods rely on rigid, architecture-specific transformations. We propose Config2Weights, a generative initialization framework that learns from a collection of pretrained LLM weights to initialize new architectures conditioned on their architectural configuration, together with a task embedding when task information is available. Config2Weights comprises two complementary variants: a direct configuration-to-weight mapping, and a conditional latent flow that operates in the latent space of a pretrained conditional variational autoencoder over model weights. We evaluate Config2Weights
    
[^84]: 核散布扩散采样

    Kernel Dispersing Diffusion Sampling

    [https://arxiv.org/abs/2612.18414](https://arxiv.org/abs/2612.18414)

    该论文提出 KDDS 方法，通过时间相关的 Wasserstein 梯度流将基于粒子的密度近似融入扩散采样，利用核化的分散粒子提升有限采样预算下对目标分布各模式的覆盖能力。

    

    深度生成模型在样本生成方面取得了显著成功。尤其是扩散模型，它通过去噪分数匹配学习每个噪声水平下受扰动数据分布的 Stein 分数，并利用学到的分数生成高质量样本。尽管扩散模型以生成多样化样本的能力著称，但在有限的采样预算下，独立采样可能无法完整覆盖目标分布的各个模式。这一局限促使研究者采用基于粒子的密度估计方法，即用一组在核化概率流近似下演化的分散粒子来逼近目标密度。我们提出了核散布扩散采样，通过时间相关的 Wasserstein 梯度流形式，将基于粒子的密度近似融入扩散采样之中，并在再生核希尔伯特空间中近似概率流方向……（原文摘要在此处截断）

    arXiv:2612.18414v1 Announce Type: cross  Abstract: Deep generative models have achieved significant success in sample generation. In particular, diffusion models learn the Stein score of the perturbed data distribution at each noise level through denoising score matching and use the learned scores to generate high-quality samples. While diffusion models are known for their ability to generate diverse samples, independent sampling may yield incomplete coverage of the target modes under a limited sampling budget. This limitation motivates the use of particle-based density estimation, which aims to approximate the target density with a finite set of dispersed particles that evolve under a kernelized approximation of a probability flow. We propose Kernel Dispersing Diffusion Sampling (KDDS), which integrates particle-based density approximation into diffusion sampling through a time-dependent Wasserstein gradient flow formulation. By approximating the probability flow direction in a reprod
    
[^85]: 利用增广Koopman动力学加速神经网络训练

    Accelerating Neural Network Training with Augmented Koopman Dynamics

    [https://arxiv.org/abs/2612.18399](https://arxiv.org/abs/2612.18399)

    该论文提出增广Koopman动力学训练加速方法，将模型参数与优化器内部状态共同纳入状态空间，通过每隔d次迭代采集快照估计跨步多步Koopman算子，学习线性模型联合外推参数与优化器状态，从而减少反复反向传播的成本并抑制小批量训练的高频波动。

    

    神经网络训练可以被看作一个离散时间动力系统，其轨迹可以被学习并外推，从而降低反复进行反向传播的成本。Koopman算子理论将非线性动力学表示为观测量空间中的线性演化，此前已被用于这一目的，但以往的方法仅对网络参数进行建模。这对于现代优化器而言是一种不完整的状态描述，因为现代优化器的更新依赖于动量和自适应梯度统计量。我们提出了一种基于增广Koopman动力学的训练加速方法，其中状态同时包含模型参数和优化器的内部状态。我们从每隔 $d$ 次迭代采集的训练快照中估计一个跨步的多步Koopman算子，从而抑制由小批量训练引起的高频波动，并减少快照的存储开销。所学到的线性模型对参数和优化器状态进行联合外推

    arXiv:2612.18399v1 Announce Type: new  Abstract: Neural network training can be viewed as a discrete-time dynamical system whose trajectory can be learned and extrapolated to reduce the cost of repeated backpropagation. Koopman operator theory, which represents nonlinear dynamics as linear evolution in a space of observables, has been used for this purpose, but prior approaches model network parameters alone. This provides an incomplete state description for modern optimisers, whose updates depend on momentum and adaptive gradient statistics. We propose a training acceleration method based on augmented Koopman dynamics, in which the state comprises both model parameters and optimiser internal states. We estimate a strided, multi-step Koopman operator from training snapshots taken every $d$ iterations, thereby suppressing high-frequency fluctuations induced by mini-batch training and reducing snapshot storage. The learned linear model jointly extrapolates parameters and optimiser states
    
[^86]: Σ-0：从任意示范中学习人形机器人灵巧全身操作

    $\Sigma$-0: Learning Humanoid Dexterous Whole-Body Manipulation from Any Demonstration

    [https://arxiv.org/abs/2612.18396](https://arxiv.org/abs/2612.18396)

    Σ-0提出了一种基于“已实现几何状态”（头部、躯干、手腕位姿及十个指尖位置）的统一表征，使人形机器人能够从遥操作、动作捕捉和公开数据集等任意来源的示范中学习灵巧全身操作，无需硬件匹配或控制器适配。

    

    人形机器人示范数据如今来源多样，包括通过不同全身控制器进行的遥操作、可穿戴人体动作捕捉设备以及公开的在线数据集。然而，现有的接口将每条示范与其采集方式紧密绑定：硬件匹配的几何接口（如UMI）只有在机器人上复制采集夹爪和腕部相机后才能跨机器人迁移；而控制器原生的接口（如SONIC的运动令牌）则与其源机器人-控制器配置绑定，且随着配置变化需要频繁重新适配。这限制了跨系统示范数据的直接汇集。为解决这一局限，我们提出Σ-0，它从已实现的几何状态中学习：即头部、躯干根部和手腕的位姿以及十个指尖位置，这些信息通过前向运动学从测量状态计算得出，或来自人体动作跟踪。每种数据源无需匹配硬件或控制器即可提供这些标签（摘要在此处截断）

    arXiv:2612.18396v1 Announce Type: cross  Abstract: Humanoid demonstrations now come from diverse sources, including teleoperation through different whole-body controllers, wearable human motion capture, and public online datasets. However, existing interfaces tie each demonstration to how it was collected: hardware-matched geometric interfaces such as UMI transfer across robots only when the capture gripper and wrist camera are replicated on the robot, while controller-native interfaces such as SONIC's motion tokens are tied to their source robot-controller configuration and require frequent re-adaptation as that configuration changes. This limits direct pooling of demonstrations across systems. To address this limitation, we present $\Sigma$-0, which learns from achieved geometry: head, root, and wrist poses and ten fingertip positions, computed from measured states by forward kinematics or from human motion tracking. Each source provides these labels without matching hardware or conv
    
[^87]: TailKeep：基于谱尾部选择的查询无关视觉KV缓存压缩

    TailKeep: Query-Agnostic Visual KV-Cache Compression via Spectral-Tail Selection

    [https://arxiv.org/abs/2612.18394](https://arxiv.org/abs/2612.18394)

    TailKeep是一种无需训练、查询无关的视觉KV缓存压缩方法，仅利用缓存的Value向量，通过岭正则化对数行列式多样性目标进行谱尾部选择来决定保留哪些视觉标记，并以Metal内核实现每页41至125毫秒的高效压缩。

    

    视觉-语言模型将文档页面编码为数千个视觉标记，这些标记的键和值被存储在KV缓存中，并在每一步生成过程中被注意力机制访问。当对同一页面提出多个问题时，该缓存必须在任何问题已知之前完成一次性压缩。我们提出了TailKeep，这是一种无需训练、与查询无关的方法，仅从缓存的Value向量中决定保留哪些视觉标记。TailKeep根据每个标记在各层和各注意力头上的Value能量对其进行加权，然后通过一个岭正则化的对数行列式多样性目标，贪婪地保留那些其最后一层Value描述符能够增加新方向的标记。该目标是所选描述符谱能量的凹函数，因此它会奖励沿覆盖不足方向所增加的能量，而无需进行分解计算。一个分块式的Metal内核在每页上以41至125毫秒的速度完成选择。在一个包含100个DocVQ（摘要在此处被截断）的保留测试集上……

    arXiv:2612.18394v1 Announce Type: cross  Abstract: Vision-language models encode a document page into thousands of visual tokens, whose keys and values are stored in the KV cache and attended to at every generation step. When several questions are asked about the same page, this cache has to be compressed once, before any question is known. We present TailKeep, a training-free, query-agnostic method that decides which visual tokens to keep from the cached Value vectors alone. TailKeep weights each token by its Value energy across layers and heads, and then greedily keeps the tokens whose last-layer Value descriptors add new directions, through a ridge-regularized log-determinant diversity objective. This objective is a concave function of the spectral energies of the selected descriptors, so it rewards energy added along weakly covered directions, without computing a decomposition. A block-wise Metal kernel performs the selection in 41 to 125 ms per page. On a held-out set of 100 DocVQ
    
[^88]: 基于域适应与不确定性感知的结构损伤定位与严重程度评估

    Domain Adaptation and Uncertainty-Aware Damage Localization and Severity Estimation of Structures

    [https://arxiv.org/abs/2612.18381](https://arxiv.org/abs/2612.18381)

    本文提出部分域分离网络，通过仅对齐健康样本的多核最大均值差异方法，将有限元仿真数据的知识迁移到仅有基准测量数据的真实结构上，实现损伤的检测、定位与严重程度评估及不确定性量化。

    

    结构健康监测面临标记损伤数据有限的难题，因为真实结构通常只能提供基准（健康）状态下的测量数据。有限元（FE）模型可以生成带标记的损伤数据，但建模误差以及环境与运营条件的变化会在数值模型与真实结构之间造成分布不匹配。传统域适应方法可能会不加区分地对齐源域与目标域的特征，从而损害对损伤敏感的表征。本文提出了一种部分域分离网络，用于损伤检测、定位和严重程度评估。该方法将知识从带标记的有限元源域迁移到训练阶段仅包含基准样本的目标域。该网络学习共享表征与域特定表征，并使用多核最大均值差异仅对健康的源域与目标域样本进行对齐。共享表征被用于损伤定位和严重程度评估。

    arXiv:2612.18381v1 Announce Type: cross  Abstract: Structural health monitoring suffers from limited labeled damage data because real structures typically provide only baseline (healthy) measurements. Finite element (FE) models can generate labeled damage data, but modeling errors and environmental and operational variations create a distribution mismatch between numerical and real structures. Conventional domain adaptation may indiscriminately align source and target features, degrading damage-sensitive representations. This paper proposes a Partial Domain Separation Network for damage detection, localization, and severity estimation. It transfers knowledge from a labeled FE source domain to a target domain containing only baseline samples during training. The network learns shared and domain-specific representations and aligns only healthy source and target samples using multiple-kernel maximum mean discrepancy. Shared representations are used for damage localization and severity est
    
[^89]: 基于旋转的子空间跟踪中的鲁棒性与适应性

    Robustness and adaptation in rotation-based subspace tracking

    [https://arxiv.org/abs/2612.18374](https://arxiv.org/abs/2612.18374)

    本文通过低秩旋转更新提升了RBST流式主成分分析算法的计算效率，实验表明其在稳态子空间估计精度上优于Oja规则、GROUSE和GRASTA等经典子空间跟踪算法。

    

    基于旋转的子空间跟踪是一种最近提出的流式主成分分析方法，它在基于梯度的更新基础上增加了基于格拉斯曼流形的两阶段旋转更新。在这项工作中，我们通过旋转更新的低秩形式提高了RBST的计算效率，并将其性能与已有的子空间跟踪算法进行对比评估，包括Oja子空间规则、GROUSE和GRASTA。使用合成的分段平稳数据流，我们在不同的谱配置、角度间隔和污染模式下，评估了收敛速度、稳态子空间估计精度以及对离群值污染的鲁棒性。实验结果表明，RBST在高斯和各向同性污染条件下以较慢的适应速度为代价，取得了更优的稳态精度，同时在收敛性和（摘要在此处被截断）方面表现出显著改进。

    arXiv:2612.18374v1 Announce Type: new  Abstract: Rotation-Based Subspace Tracking (RBST) is a recently proposed approach to streaming principal component analysis that augments gradient-based updates with a two-stage rotation update based on the Grassmann manifold. In this work, we improve RBST's computational efficiency through a low-rank formulation of its rotation updates and evaluate its performance against established subspace tracking algorithms, including Oja's subspace rule, GROUSE, and GRASTA. Using synthetic piecewise-stationary data streams, we evaluate convergence speed, steady-state subspace estimation accuracy, and robustness to outlier contamination across varying spectral configurations, angular separations, and contamination modes. Experimental results indicate that RBST achieves superior steady-state accuracy at the expense of slower adaptation under Gaussian and isotropic contamination conditions, while demonstrating substantial improvements in both convergence and e
    
[^90]: 无需主权重的极端低比特训练离散权重更新

    Discrete Weight Updates for Extreme Low-Bit Training without Master Weights

    [https://arxiv.org/abs/2612.18371](https://arxiv.org/abs/2612.18371)

    提出DUET框架，通过最小化离散更新与目标连续更新之间的期望平方误差，直接在二值和三值权重空间中实现有效优化，从而摆脱对全精度主权重的依赖。

    

    内存消耗已成为训练和部署大型模型的主要瓶颈。尽管具有二值和三值权重的模型可以在推理阶段提供显著的内存节省，但其更新仍然依赖全精度主权重才能进行有效优化。随机舍入通过在期望意义上匹配目标连续更新，使得无需主权重的训练成为可能，但在极低比特精度下，舍入方差可能会破坏预期的损失下降。在本文中，我们提出了一个可扩展且内存高效的框架，称为“极端低比特训练的离散更新”（DUET），它能够直接在二值和三值权重空间中进行有效优化，而无需全精度主权重。具体而言，DUET最小化离散更新与目标连续更新之间的期望平方误差，同时仅在期望意义上匹配目标更新的幅度。这一约束决定了期望的……

    arXiv:2612.18371v1 Announce Type: cross  Abstract: Memory consumption has become a major bottleneck for training and deploying large models. Although models with binary and ternary weights can offer large memory savings at inference, their updates still rely on full-precision master weights for effective optimization. Stochastic rounding enables training without these master weights by matching the target continuous update in expectation, but rounding variance at extreme low-bit precision can undermine the desired loss decrease. In this paper, we introduce a scalable yet memory-efficient framework, coined Discrete Updates for Extreme Low-Bit Training (DUET), that enables effective optimization directly in binary and ternary weight spaces without full-precision master weights. Specifically, DUET minimizes the expected squared error between discrete and target continuous updates while matching only the target update magnitude in expectation. This constraint determines the expected number
    
[^91]: DADR：面向掩码扩散语言模型文本采样的依赖感知起草与修订方法

    DADR: Dependence-Aware Drafting and Revision for Sampling Text from Masked Diffusion Language Models

    [https://arxiv.org/abs/2612.18366](https://arxiv.org/abs/2612.18366)

    提出无需训练的两阶段解码器DADR，通过依赖感知的起草策略和间隔修订机制，解决了掩码扩散语言模型在生成开放式文本时因同批位置独立采样而导致的重复循环（92-96%输出受影响）及联合分布信息损失问题。

    

    掩码扩散语言模型以并行方式生成文本：每次前向传播会预测所有被掩码的位置，解码器则决定提交哪些预测。同一次传递中提交的位置是相互独立采样的，因此这一选择决定了模型联合分布信息损失的程度。目前大多数已发表的解码器只提交置信度最高的位置，且是为贪婪式推理任务设计的。在LLaDA-8B上不使用半自回归块对开放式文本进行token采样时，top-k和阈值置信度解码器在92-96%的输出中会陷入重复循环。我们提出DADR，这是一种无需训练的两阶段解码器。第一阶段为依赖感知起草（DAD），在一个成对代价模型下贪婪地构建每次传递的提交集合，该模型假设位置间的依赖性随距离增大而减弱、随两个位置各自的熵增大而增强；该代价模型只需在一个小型掩码扩散模型上通过反事实测量拟合一次，之后即可不经修改地复用。随后进行间隔修订……（原文摘要在此处截断）

    arXiv:2612.18366v1 Announce Type: new  Abstract: Masked diffusion language models write in parallel: each forward pass predicts every masked position, and the decoder chooses which predictions to commit. Positions committed in the same pass are sampled independently, so this choice controls how much of the model's joint distribution is lost. Most published decoders commit the most confident positions and were developed for greedy reasoning. When tokens are sampled for open-ended text on LLaDA-8B without semi-autoregressive blocks, top-k and threshold confidence decoders fall into repetition loops in 92-96% of outputs. We propose DADR, a training-free decoder with two stages. A dependence-aware draft (DAD) builds each pass's commit set greedily under a pairwise cost model in which dependence falls with distance and grows with the entropy of both positions; the model is fitted once to counterfactual measurements on a small masked diffusion model and reused unchanged. Spaced revision then
    
[^92]: 将阿尔茨海默病的生物学空间进展与痴呆发病时间相关联

    Linking Biological Spatial Progression to Time to Dementia in Alzheimer's Disease

    [https://arxiv.org/abs/2612.18360](https://arxiv.org/abs/2612.18360)

    该研究提出一个基于图的常微分方程框架，联合建模Aβ和Tau蛋白的扩散动力学、脑萎缩及痴呆发病时间，表明首次PET扫描时病理的空间分布模式已编码了痴呆风险，且模型无需重新拟合即可跨数据集迁移。

    

    淀粉样蛋白（Aβ）和错误折叠的tau蛋白（Tau）通过大脑的解剖连接扩散，并驱动阿尔茨海默病的脑萎缩和临床衰退。近来开发的网络模型能够重现这种扩散过程，但无法预测患者何时会进展为痴呆。我们提出了一个基于图的常微分方程框架，从基线PET测量进行初始化，联合建模区域性Aβ和Tau动力学、MRI衍生的脑萎缩以及痴呆发病时间。该模型在ADNI数据集中达到了区域Cox基线的匹配水平，并在无需重新拟合的情况下迁移至NACC数据集，其风险函数恢复了类似Braak分期的Tau分布和默认模式网络的Aβ拓扑结构。解剖图仅略微优于随机边交换，患者特异性速率与群体模型等效。总体而言，这些结果表明，痴呆的风险在首次扫描时就已经编码于病理的空间模式之中，并且对其进行模拟（摘要在此处截断）

    arXiv:2612.18360v1 Announce Type: new  Abstract: Amyloid (A$\beta$) and misfolded tau (Tau) proteins spread through the brain's anatomical connections and drive the atrophy and clinical decline of Alzheimer's disease. Recently developed network models reproduce this spreading, but do not predict when a patient will progress to dementia. We jointly model regional A$\beta$ and Tau dynamics, MRI-derived brain atrophy, and time to dementia using a graph-based ordinary differential equation framework initialised from baseline PET measurements. The model matches regional Cox baselines in ADNI and transfers to NACC without refitting, and its hazard recovers a Braak-like Tau and default-mode A$\beta$ topography. The anatomical graph is marginally better than random edge swaps, and patient-specific rates are equivalent to the population model. Overall, these results suggest that the risk of dementia is already encoded in the spatial pattern of pathology at the first scan, and that simulating it
    
[^93]: LSE稠密联想记忆的热力学方法与鞍点主导容量

    Thermodynamic Approach and Saddle-Dominated Capacity of the LSE Dense Associative Memory

    [https://arxiv.org/abs/2612.18354](https://arxiv.org/abs/2612.18354)

    该论文通过热力学分析证明，LSE稠密联想记忆在有限温度下的检索边界是由非检索模式softmax求和的鞍点决定的“鞍点主导容量”，超过临界负载α*时检索因Kramers逃逸而丧失，并用Full、Cone、Bulk三种蒙特卡洛方案验证了该预测。

    

    我们研究了log-sum-exp（LSE）稠密联想记忆——其更新是一个softmax-attention步骤——在N维球面上、在真实系统不可避免的环境噪声（由有限温度T设定）作用下的检索容量。当负载超过临界值α*时，检索能力会因Kramers逃逸进入一个集体非检索盆地而丧失。在N的主导阶下，该盆地由softmax对非检索模式求和的鞍点决定；由此产生的spinodal（旋节点）即为检索边界，并恢复了已知的T=0容量。我们将该边界称为鞍点主导容量；在较小负载下，最高检索温度由最佳对齐的模式决定。我们通过三种蒙特卡洛方案验证了该预测：Full、Cone和Bulk。Full直接采样所有M个模式；Cone将模式集限制在目标周围的锥形范围内，在相同预算下与Full结果一致，并能达到大得多的M；Bulk则丢弃模式……

    arXiv:2612.18354v1 Announce Type: new  Abstract: We study the retrieval capacity of the log-sum-exp (LSE) Dense Associative Memory, whose update is a softmax-attention step, on the $N$-sphere under the noise inevitable in real systems, set by a finite temperature $T$ of the environment. Above a critical load $\alpha^*$, retrieval is lost to Kramers escape into a collective non-retrieval basin. At leading order in $N$ this basin is set by the saddle of the softmax sum over non-retrieval patterns; the resulting spinodal is the retrieval boundary, recovering the known $T = 0$ capacity. We call this boundary the saddle-dominated capacity; at smaller loads the highest retrieval temperature is set by the best-aligned patterns. We validate the prediction with three Monte Carlo schemes: Full, Cone, and Bulk. Full samples all $M$ patterns directly. Cone restricts the pattern set to a cone around the target, matching Full at the shared budget and reaching much larger $M$. Bulk drops the patterns
    
[^94]: DROVER：基于扩散模型的口语化偏好车辆路由求解器

    DROVER: Diffusion-Based Routing with Verbal Preferences

    [https://arxiv.org/abs/2612.18348](https://arxiv.org/abs/2612.18348)

    提出了DROVER——一种结合离散扩散模型与组合参考引导的车辆路由求解器，能够根据自然语言表达的实例级偏好直接生成可行解，无需在解的构造过程中显式检查偏好满足情况。

    

    现实世界中的车辆路径问题通常涉及针对具体实例的偏好，例如按特定顺序访问客户，或让某些客户由同一条路线提供服务。这些偏好往往难以用现有求解器的固定参数和预定义约束来表达。我们形式化了偏好条件组合优化问题，其中自然语言偏好用于指定哪些结构上可行的解是可以接受的。我们提出了 DROVER（基于扩散模型与语言偏好的路由求解器），这是一种离散扩散求解器，利用组合参考引导技术生成解，而无需在构造过程中检查偏好是否被满足。CRG 在无偏好实例上训练模型的空条件预测，提供一个参考基准，使引导过程对所陈述偏好的具体内容保持敏感。编码器对每个实例仅需计算一次图-文本联合表示，而……

    arXiv:2612.18348v1 Announce Type: new  Abstract: Real-world vehicle routing problems often involve instance-specific preferences, such as visiting customers in a particular order or serving them on the same route. These preferences can be difficult to express using the fixed parameters and predefined constraints of existing solvers. We formalize Preference-Conditioned Combinatorial Optimization (PCond-CO), in which a natural-language preference specifies which structurally feasible solutions are acceptable. We introduce DROVER (Diffusion-Based Routing with Verbal Preferences), a discrete diffusion solver that uses combinatorial reference guidance (CRG) to generate solutions without checking preference satisfaction during construction. CRG trains the model's null-conditioned predictions on preference-free instances, providing a reference that makes guidance sensitive to the content of the stated preference. The encoder computes joint graph-text representations once per instance, and the
    
[^95]: 空间算子收敛，时间算子发散：交通预测中表征同一性的析因研究

    Spatial Operators Converge, Temporal Operators Diverge: A Factorial Study of Representational Identity in Traffic Forecasting

    [https://arxiv.org/abs/2612.18347](https://arxiv.org/abs/2612.18347)

    该论文通过 2×2 析因实验发现，尽管不同时空图神经网络在交通预测精度上几乎无差异（MAE 差距约 1%），但时间模块的选择对模型内部学到的表征影响巨大（达初始化噪声的 3.4–8.0 倍），而空间模块的影响微乎其微，从而颠覆了该领域长期以来偏重空间算子的架构设计传统。

    

    面向交通预测的时空图神经网络（STGNN）在架构设计上一直将精力集中于空间算子，而将时间模块视为可随意替换的组件。我们检验这种资源分配是否与这些模型实际学习到的内容相符。我们构建了一个 2×2 析因实验网格，在一个其他部分完全相同的模板中交换空间槽位（GCN 或 GAT）与时间槽位（BiLSTM 或 Transformer），并利用 13 个位置匹配的探针，通过与随机初始化方差校准的中心核对齐（CKA）来度量表征变化。在涵盖三个国家的五个路网及 100 个训练模型上，最低与最高 MAE 之间的差距在各数据集和各预测时域上平均约为 1%；然而，交换时间算子会使学到的表征产生相当于初始化噪声底限 3.4 至 8.0 倍的偏移，而交换空间算子仅勉强超出该噪声底限。梯度测量排除了自然的（摘要在此处截断）

    arXiv:2612.18347v1 Announce Type: new  Abstract: Spatiotemporal graph neural networks (STGNNs) for traffic forecasting have concentrated architectural effort on the spatial operator while treating the temporal module as interchangeable. We test whether that allocation is justified by what these models learn. A $2 \times 2$ factorial grid exchanges a spatial slot (GCN or GAT) and a temporal slot (BiLSTM or Transformer) against an otherwise identical template, with 13 positionally matched probes measuring representational change via centered kernel alignment calibrated against random-initialisation variance. Across five road networks in three countries and 100 trained models, the gap between the lowest and highest MAE averages about 1% across datasets and forecast horizons, yet exchanging the temporal operator moves the learned representation by 3.4 to 8.0 times the initialisation noise floor, while exchanging the spatial operator barely clears it. Gradient measurements rule out the natu
    
[^96]: 面向陈旧输入分布式推理的带约束在线特征刷新

    Constrained Online Feature Refreshing for Distributed Inference with Stale Inputs

    [https://arxiv.org/abs/2612.18345](https://arxiv.org/abs/2612.18345)

    该论文提出了一种拉格朗日原始-对偶在线调度算法，在通信预算约束下决定分布式推理节点应刷新哪些陈旧特征，并利用有界代入估计给出了与理想陈旧风险降低奖励之间差距的理论保证。

    

    当特征分布在传感器、边缘设备、智能体或远程特征存储中时，在每次预测前刷新所有特征的代价高昂。我们研究了推理节点在从缓存向量进行预测时，在通信预算约束下应当在线刷新哪些陈旧特征。基于新鲜度的调度方法关注信息年龄，而主动特征获取通常将特征视为一次性缺失变量。局部敏感性与陈旧差距增长界共同定义了一种理想的陈旧风险降低奖励。由于该奖励在调度之前通常是未知的，我们的拉格朗日原始-对偶算法使用相应分数的有界代入估计。我们提出一个带定价的、以轨迹为条件的平均预算基准，用于在调度器诱导的陈旧度轨迹上评估备选动作。我们通过一个在线原始-对偶优化项加上一个在所有可行动作上一致成立的代入奖励误差项，来界定理想奖励差距。

    arXiv:2612.18345v1 Announce Type: new  Abstract: Refreshing every feature before each prediction is costly when features are distributed across sensors, edge devices, agents, or remote feature stores. We study which stale features an inference node should refresh online under a communication budget when predicting from a cached vector. Freshness-based scheduling focuses on information age, while active feature acquisition typically treats features as one-shot missing variables. Local sensitivity and stale-gap growth bounds define an ideal stale-risk reduction reward. Since this reward is generally unknown before scheduling, our Lagrangian primal-dual algorithm uses bounded plug-in estimates of the corresponding scores. A priced trajectory-conditioned average-budget benchmark evaluates alternative actions on the scheduler-induced staleness trajectory. We bound the ideal reward gap by an online primal-dual optimization term plus a plug-in reward-error term uniform over feasible actions, 
    
[^97]: EventBound-Lit：叙事转换分数到底测量了什么？

    EventBound-Lit: What Do Narrative Transition Scores Measure?

    [https://arxiv.org/abs/2612.18339](https://arxiv.org/abs/2612.18339)

    本研究构建了EventBound-Lit基准来探究语言模型惊讶信号与叙事事件分割的关系，发现仅依赖局部表层文本形式的简单分类器在识别叙事转换方面远胜语言模型分数，表明这些信号未必真正反映语言模型对叙事结构的追踪能力。

    

    先前的工作将语言模型（LM）的惊讶信号与人类对叙事的事件分割联系起来，这常被当作语言模型能够追踪叙事结构的证据。我们追问：这些分数究竟测量了什么？EventBound-Lit 基于LitBank中专家标注的事件与实体跨度，为60个公有领域文学片段中的1,301个句子间隙推导出类型化标签：事件起始代理指标、人物变化、地点变化、实体变化，以及它们的宽泛并集。在一项盲审中，两名独立阅读者在21%的事件起始间隙处标记了边界，而在没有标注事件的间隙处仅标记了2-3%的边界。我们使用困惑度、KL散度更新和隐状态变化对33个开源权重语言模型进行评分，并提示四个指令微调模型进行“是/否”判断。各信号在开发集片段上进行选择，随后在留出片段上与一个仅依据局部表层文本形式的分类器进行比较。在宽泛并集上，该分类器对叙事转换的排序效果达到所选语言模型分数的两倍以上，并且将该分数对表层形式特征进行回归后……（摘要原文在此处截断）

    arXiv:2612.18339v1 Announce Type: cross  Abstract: Prior work links language-model (LM) surprise signals to human event segmentation of narratives, often as evidence that LMs track narrative structure. We ask what such scores measure. EventBound-Lit derives typed labels for 1,301 sentence gaps in 60 public-domain literary passages from LitBank's expert event and entity spans: an event-onset proxy, character, location, and entity shifts, and their broad union. In a blind audit, two independent readers marked boundaries at 21% of onset gaps and at 2-3% of gaps without an annotated event. We score 33 open-weight LMs with surprisal, KL update, and hidden-state change, and prompt four instruction-tuned models for Yes/No judgments. Signals are selected on development passages and compared on held-out ones with a classifier that sees only local surface form. On the broad union, this classifier ranks transitions more than twice as well as the selected LM score, and regressing the score on surf
    
[^98]: WorldTriage：面向多模态世界模型的类型化证据修复

    WorldTriage: Typed Evidence Repair for Multimodal World Models

    [https://arxiv.org/abs/2612.18338](https://arxiv.org/abs/2612.18338)

    WorldTriage提出了一种信念条件化的推理时修复层，将“是否干预”与“如何修复”分离，针对局部嵌入噪声和锚定后缀冲突两类损坏对冻结的多模态世界模型进行类型化证据修复，从而降低语义冲突下的预测风险。

    

    一个被损坏的多模态观测可能会扭曲世界模型的信念及其对未来预测。噪声、语义冲突、延迟和过期需要不同的应对方式，而某些修复操作缺乏可用证据的支持。我们提出了WorldTriage，这是一种信念条件化的推理时修复层，用于冻结的多模态世界模型，其声明的适用范围为局部嵌入噪声和锚定后缀冲突。WorldTriage将“是否干预”与“如何修复”分离开来。一个事件头利用预测先验和新息将局部噪声路由到时间收缩处理；一个集合级头定位冲突的后缀并将其路由到最后可信估计器。修正后的证据在展开预测之前会再次进行过滤；低置信度决策和无效锚点则遵循精确的恒等路径。在严格因果的特征协议下，并在三个独立训练的EPIC-KITCHENS-100模型上，WorldTriage降低了语义冲突展开风险。

    arXiv:2612.18338v1 Announce Type: cross  Abstract: A corrupted multimodal observation can distort a world model's belief and its predicted future. Noise, semantic conflict, delay, and staleness require different responses, and some repairs are unsupported by available evidence. We introduce WorldTriage, a belief-conditioned inference-time repair layer for frozen multimodal world models whose declared scope is local embedding noise and anchored suffix conflict. WorldTriage separates whether to intervene from how to repair. An event head uses the predictive prior and innovation to route local noise to temporal shrinkage; a set-level head localizes a conflicting suffix and routes it to a last-trusted estimator. Corrected evidence is re-filtered before rollout; low-confidence decisions and invalid anchors follow an exact identity path. Under a strictly causal feature protocol and across three independently trained EPIC-KITCHENS-100 models, WorldTriage reduces semantic-conflict rollout risk
    
[^99]: PERLE：一种用于检测同伴效应的基于规则的可解释方法

    PERLE : A Rule-Based Interpretable Approach for Detecting Peer Effects

    [https://arxiv.org/abs/2612.18335](https://arxiv.org/abs/2612.18335)

    该论文提出了PERLE，一种基于一阶逻辑规则挖掘的可解释同伴效应检测方法，通过定制的语言偏差和聚合社会谓词在个体层面规则中揭示同伴行为，并在微型金融与医学生专科偏好两个真实数据集上验证了其有效性。

    

    同伴效应——即个体在社会群体中对彼此决策所产生的影响——在经济学、社会学和计算机科学领域受到越来越多的关注。识别这类效应仍然具有挑战性，其中最广泛使用的框架之一是“均值线性模型”（linear-in-means model），该模型假设个体受到其同伴平均特征和行为的线性影响。在本文中，我们提出了一种基于一阶逻辑规则挖掘的替代性视角。鉴于目前尚无专门用于捕捉同伴效应的规则挖掘方法，我们引入了定制的语言偏差和聚合社会谓词，以在个体层面的规则中揭示同伴行为。我们在两个真实世界数据集上对该方法进行了评估：一个是微型金融数据集，另一个是关于医学生在选择住院医师职位之前的专科偏好调查。这种基于规则的方法被比较（原文此处截断）……

    arXiv:2612.18335v1 Announce Type: new  Abstract: Peer effects -the influence that individuals exert on one another's decisions within a social group -have attracted growing attention across economics, sociology, and computer science. Identifying such effects remains challenging, and one of the most widely used frameworks for this purpose is the linear-in-means model, which assumes that individuals are influenced linearly by the average characteristics and behavior of their peers. In this paper, we propose an alternative perspective grounded in first-order logic rule mining. Given that no existing rule mining method is specifically designed to capture peer effects, we introduce tailored language biases and aggregate social predicates to reveal peer behavior in individual-level rules. We evaluate this approach on two real-world datasets: a microfinance dataset and a survey on medical students' specialty preferences prior to residency position selection. The rule-based approach is compare
    
[^100]: ColorGUI 技术报告：基于模型-执行框架协同演化的鲁棒真机移动 GUI 智能体

    ColorGUI Technical Report: A Robust Real-Device Mobile GUI Agent Built on Model-Harness Co-Evolution

    [https://arxiv.org/abs/2612.18323](https://arxiv.org/abs/2612.18323)

    ColorGUI 通过模型与执行框架的协同演化、失败驱动的SOP知识进化机制以及覆盖100多个应用的真机数据飞轮，构建了面向生产部署的鲁棒移动 GUI 智能体，在不更新模型参数的情况下持续提升任务执行能力。

    

    构建可靠的、可真实部署的移动 GUI 智能体，不仅需要强大的模型能力，还需要持续适应不断演进的应用环境和执行需求。我们提出 ColorGUI，一个面向生产环境的移动 GUI 智能体系统，其建立在模型与 Harness（执行框架）协同演化的基础之上。Harness 协调基于知识的条件规划、逐步动作生成与异步记忆压缩，同时通过自动化的失败驱动知识演化机制，利用经过验证的标准操作流程（SOP）来改进任务执行，而无需更新模型参数。为了对齐训练与部署，我们建立了一个感知 Harness 的数据飞轮，在超过 100 个应用上收集真机轨迹，并持续使训练数据适应模型与 Harness 的更新。我们的后训练流程结合了决策级离线强化学习，利用超过 15 万条训练样本对 Operator 进行优化……

    arXiv:2612.18323v1 Announce Type: new  Abstract: Building reliable mobile GUI agents for real-world deployment requires not only strong model capabilities but also continuous adaptation to evolving application environments and execution requirements. We present ColorGUI, a production-oriented mobile GUI agent system built on the co-evolution of the model and Harness. The Harness coordinates knowledge-conditioned planning, stepwise action generation, and asynchronous memory compression, while automated failure-driven knowledge evolution improves task execution through validated standard operating procedures (SOPs) without updating model parameters. To align training and deployment, we establish a Harness-aware data flywheel that collects real-device trajectories across more than 100 applications and continuously adapts training data to model and Harness updates. Our post-training pipeline combines decision-level offline RL, which optimizes the Operator using more than 150K training samp
    
[^101]: ProtoQPM：面向全局可解释图像分类的通用、骨干对齐原型

    ProtoQPM: General, Backbone-Aligned Prototypes for Globally Interpretable Image Classification

    [https://arxiv.org/abs/2612.18322](https://arxiv.org/abs/2612.18322)

    ProtoQPM 在严格冻结的视觉基础骨干网络之上构建全局可解释图像分类器，通过少量锚定真实图像块、广泛共享的原型以及相似性守恒约束保持与骨干网络的对齐，在多个基准上取得与现有可解释原型分类器相当的准确率。

    

    视觉基础模型（如 DINO 系列）是强大的特征提取器，然而构建在其上的简单分类器仍然难以解释。基于原型的分类器为可解释性提供了一条路径，但它们通常缺乏通用原型，需要数量多到不切实际的原型才能达到最先进的性能。我们提出了 ProtoQPM，这是一个构建在严格冻结的骨干网络之上的、具有通用原型的全局可解释图像分类器。ProtoQPM（i）将每个原型锚定于一个真实的训练图像块；（ii）学习少量广泛共享的原型，通过对比类表示实现全局可解释性；（iii）通过相似性守恒使可解释适配器与冻结的骨干网络保持对齐。在四个细粒度基准数据集和大规模 ImageNet-1k 上，跨多种视觉基础模型的应用表明，ProtoQPM 达到了与先前可解释原型分类器相当的准确率……

    arXiv:2612.18322v1 Announce Type: cross  Abstract: Vision foundation models, such as the DINO family, are strong feature extractors, yet simple classifiers built on top of them remain hard to interpret. Prototype-based classifiers offer a path to interpretability, but they often lack general prototypes, needing an impractically large number to reach state-of-the-art performance. We present ProtoQPM, a globally interpretable image classifier with general prototypes built on top of strictly frozen backbones. ProtoQPM (i) grounds every prototype in a real training patch; (ii) learns few broadly shared prototypes, enabling global interpretability via contrastive class representations; and (iii) keeps the interpretable adapter aligned with the frozen backbone through similarity conservation. Applied across a variety of vision foundation models on four fine-grained benchmarks and large-scale ImageNet-1k, ProtoQPM reaches accuracy competitive with prior interpretable prototype classifiers whi
    
[^102]: 依赖关系偏移下基于Copula的缺失模态推断的可靠性

    Reliability of Copula-Based Missing-Modality Inference under Dependence Shift

    [https://arxiv.org/abs/2612.18316](https://arxiv.org/abs/2612.18316)

    该论文通过受控合成实验揭示了核心问题：即使边缘分布保持不变，当测试阶段的跨模态依赖关系发生偏移时，基于Copula的缺失模态条件推断方法的可靠性也会显著下降。

    

    概率性多模态推断需要对缺失测量值如何依赖于可用观测进行建模。拟合的条件分布在训练总体内可能是准确的，但当跨模态关联发生变化时可能变得不可靠。我们使用一个受控合成基准来研究这一问题，该基准包含两个经非线性变换的连续测量值、一个具有潜在交互作用的二元响应变量，以及三种测试时的缺失机制。在六个独立的模拟种子下，每个相关性设置包含2,400个完整训练观测和1,600个测试观测，我们比较了基于边缘分布和Gaussian-copula的条件点替换方法与分布预测集成方法，并同时与仅观测数据和全信息参考基准进行对比。训练相关性为0.75，测试相关性分别为0.75、0.20和-0.45，而两个边缘分布均保持不变。在完全随机缺失且依赖关系稳定的情形下，（原文摘要此处截断）

    arXiv:2612.18316v1 Announce Type: cross  Abstract: Probabilistic multimodal inference requires a model of how missing measurements dependon available observations. A fitted conditional distribution may be accurate within a trainingpopulation yet unreliable when cross-modal associations change. We investigate this issue usinga controlled synthetic benchmark with two nonlinearly transformned continuous measurements, abinary response with a latent interaction, and three test-time missingness mechanisms. Acrosssix independent simulation seeds, each with 2,400 complete training observations and 1,600test observations per correlation setting, we compare marginal and Gaussian-copula conditionalpoint substitution and distributional predictive integration, alongside observed-only and fullinformation references. Training correlation is 0.75 and test correlations are 0.75, 0.20 and -0.45,while both marginal distributions remain unchanged. Under missing completely at random andstable dependence, c
    
[^103]: TAILOR：利用大语言模型引出的尾部先验来定制树集成模型

    TAILOR: Tailoring Tree Ensembles with LLM-Elicited Tail Priors

    [https://arxiv.org/abs/2612.18315](https://arxiv.org/abs/2612.18315)

    TAILOR框架将大语言模型引出的定性尾部先验编译为保持支持域的平滑延拓，解决了树集成模型在数据范围外只能返回常数预测、无法外推的根本缺陷。

    

    树集成模型（如 LightGBM）在表格数据预测任务中非常有效，但在外推方面存在根本性缺陷：一旦输入超出观测到的特征范围，有限的树会将其路由到边界叶节点并返回一个常数预测。改善这一行为本质上非常困难，因为训练数据无法提供关于响应函数在支持范围之外应如何演变的证据。我们提出了 TAILOR，这是一个将从大语言模型（LLM）中引出的定性尾部知识转化为树集成模型保守外推建模的框架。对于每个有影响力的特征，LLM 会指定可容许的目标支持范围，以及描述响应方向和变化模式的定性尾部先验，例如平稳、减速、加速或转折等。TAILOR 将该先验编译为保持支持域的平滑延拓，并仅从观测数据估计其幅度大小。为了保持多变量……（原文摘要在此处截断）

    arXiv:2612.18315v1 Announce Type: cross  Abstract: Tree ensembles, such as LightGBM, are highly effective for tabular prediction but fundamentally fail at extrapolation: once an input moves beyond the observed feature range, finite trees route it to a boundary leaf and return a constant prediction. Improving this behavior is intrinsically difficult because training data provide no evidence regarding how the response should evolve outside its support. We introduce TAILOR, a framework that translates qualitative tail knowledge elicited from large language models (LLMs) into conservative extrapolation modeling for tree ensembles. For each influential feature, an LLM specifies the admissible target support and a qualitative tail prior describing the direction and regime of the response, such as steady, decelerating, accelerating, or turning. TAILOR compiles this prior into a support-preserving smooth continuation, estimating its magnitude exclusively from observed data. To preserve multiva
    
[^104]: 随机舍入实现端到端低精度异步强化学习

    Stochastic Rounding Enables End-to-End Low-Precision Asynchronous RL

    [https://arxiv.org/abs/2612.18291](https://arxiv.org/abs/2612.18291)

    随机舍入使得以4比特等低精度格式发布的模型可以直接在该精度下进行端到端的强化学习后训练，解决了就近舍入下小幅更新丢失、服务权重无法学习的问题。

    

    大语言模型越来越多地以较低精度格式（如4比特和8比特浮点数）进行训练和部署。然而，大多数公开的强化学习（RL）后训练方案会将此类模型转换为16比特，或在其冻结的量化权重上训练适配器。我们证明，以低精度格式发布的模型可以在该格式下进行端到端的RL后训练：rollout引擎和训练器的前向与反向传播均使用低精度权重，最终得到的模型即为发布格式。障碍在于训练器的全精度主权重与所服务的低精度权重之间的不匹配。常规的训练-推理诊断方法无法察觉这种不匹配，而它在低精度下变得至关重要。在通常采用的就近舍入下，RL后训练的小幅更新在4比特时会丢失：主权重在学习，但所服务的4比特权重却从不改变。而随机舍入（stochastic rounding）……

    arXiv:2612.18291v1 Announce Type: new  Abstract: Large language models are increasingly trained and deployed in lower-precision formats such as 4-bit and 8-bit floating point. Yet most public recipes for reinforcement-learning (RL) post-training convert such a model to 16-bit or train adapters on its frozen quantised weights. We show that a model released in a low-precision format can be post-trained with RL end to end in that format: the rollout engines and the trainer's forward and backward passes use the low-precision weights, and the result is a model in the release format. The obstacle is a mismatch between the trainer's full-precision master weights and the low-precision weights that are served. The usual training-inference diagnostics do not see this mismatch, and it becomes decisive at low precision. Under round-to-nearest, the usual choice, the small updates of RL post-training are lost at 4 bits: the master weights learn, but the served 4-bit weights never change. Stochastic 
    
[^105]: 在概率测度空间上求解偏微分方程：在HJB方程与平均场博弈主方程中的应用

    Solving PDEs on Spaces of Probability Measures: Applications to HJB and Mean Field Game Master Equations

    [https://arxiv.org/abs/2612.18287](https://arxiv.org/abs/2612.18287)

    该论文提出一种直接定义在概率测度空间上的高斯过程方法，用于数值求解平均场控制中的HJB方程与平均场博弈主方程，从而避免了将无穷维问题通过有限维特征近似转化为高维PDE的传统做法。

    

    我们开发了一种高斯过程（GP）方法，用于数值求解定义在概率测度空间上的含时偏微分方程（PDE），重点研究平均场控制（MFC）中出现的Hamilton-Jacobi-Bellman（HJB）方程以及平均场博弈（MFG）中出现的主方程。这些方程的数值求解极具挑战性，因为其价值函数定义在无穷维的概率测度空间上。一些现有方法通过离散化状态空间或用有限个特征来表示概率测度，从而将这些方程转化为高维PDE。在本文中，我们提出在每个固定时刻用零均值高斯过程的后验均值来近似价值函数：对于HJB方程，高斯过程直接定义在概率测度空间上；对于MFG主方程，则直接定义在状态-测度对构成的空间上。与使用有限维特征在特征坐标下构造PDE的做法不同……

    arXiv:2612.18287v1 Announce Type: new  Abstract: We develop a Gaussian process (GP) method for numerically solving time-dependent partial differential equations (PDEs) on spaces of probability measures, with a focus on Hamilton-Jacobi-Bellman (HJB) equations arising in mean field control (MFC) and master equations arising in mean field games (MFGs). These equations are challenging to solve numerically because their value functions are defined on an infinite-dimensional space of probability measures. Some existing approaches reduce them to high-dimensional PDEs by discretizing the state space or representing probability measures through finitely many features. Here, we propose to approximate the value functions at each fixed time by the posterior means of zero-mean GPs defined directly on the space of probability measures for HJB equations and on the space of state-measure pairs for MFG master equations. Rather than using finite-dimensional features to formulate PDEs in feature coordina
    
[^106]: 正确的基因，错误的实验：LLM 的基因排名在多大程度上依赖于实验测定方法？

    Right Genes, Wrong Experiment: How Much Do LLM Gene Rankings Depend on the Assay?

    [https://arxiv.org/abs/2612.18285](https://arxiv.org/abs/2612.18285)

    该研究提出“交换测试”方法，发现 LLM 对 CRISPR 筛选基因排名的得分约有一半来自与具体实验无关的通用基因知识，而更强模型的优势主要来自随模型规模增长的条件特异性理解能力。

    

    语言模型如今可以对 CRISPR 筛选中很可能发挥重要作用的基因进行排序，且其排序表现远超随机水平。然而，这一成绩中有多少来自模型对实验本身的“阅读”，又有多少来自它对哪些基因在大多数实验中都很重要的先验知识，目前尚不清楚。我们通过一项“交换测试”（swap test）将两者分离：即把模型针对某一筛选给出的答案，与研究同类性状但在不同条件下进行的另一筛选的实测命中基因进行比对评分。在 30 个模型和 334 个留出的 AssayBench 筛选数据上，“借用”的答案仍能保住约一半的得分。更强的模型对这一共享底线的提升远小于其自身得分的提升（跨模型为 3.6 倍对 8.5 倍）；它们的大部分优势来自其上附加的条件特异性部分，且该部分随模型规模稳步增长。在参数量最高达 7B 的开源模型上进行的直接提示词编辑实验中，当整个实验发生变化时模型会做出反应，而当单个条件发生变化时则未检测到明显反应（摘要在此处截断）。

    arXiv:2612.18285v1 Announce Type: new  Abstract: Language models can now rank the genes most likely to matter in a CRISPR screen, and their rankings beat chance by a wide margin. It is unclear how much of that score comes from reading the experiment and how much from knowing which genes matter in most experiments. We separate the two with a swap test, which scores a model's answer for one screen against the measured hits of a different screen that studies the same kind of trait under other conditions. Across 30 models and 334 held-out AssayBench screens, the borrowed answer keeps about half of the score. Better models raise this shared floor far less than their own score (3.6-fold versus 8.5-fold across models); most of their advantage comes from a condition-specific part on top of it, which grows steadily with scale. In direct prompt edits on open models of up to 7B parameters, the models react when the whole experiment changes and show no detectable reaction when a single condition, 
    
[^107]: 重新审视量子自编码器：训练后的电路能有多接近压缩极限？

    Revisiting Quantum Autoencoders: How Close Do Trained Circuits Get to the Compression Limit?

    [https://arxiv.org/abs/2612.18274](https://arxiv.org/abs/2612.18274)

    该研究通过基于系综密度矩阵本征值确定理论无损压缩极限，重新训练并评估了 Romero 等人的量子自编码器，在全部 18 种配置中均改进了原有结果，其中 15 种达到了无损压缩阈值。

    

    量子自编码器通过训练参数化电路将冗余信息移入垃圾比特，从而把一族量子态压缩到更少的量子比特上。我们在四个体系上重新审视了 Romero 等人提出的量子自编码器：H$_2$ 和 H$_4$ 分子以及 $2\times1$ 和 $2\times2$ Fermi-Hubbard 模型。两个原始电路族均使用 L-BFGS-B 进行训练，并在未见过的测试态上通过垃圾比特保真度、重构保真度和能量误差进行评估。每个数据集的系综密度矩阵的本征值决定了任何编码器所能达到的最高垃圾比特保真度，为无损压缩提供了理论参考基准。我们的模拟在全部 18 种配置上都改进了 Romero 等人报告的结果，其中 15 种达到了无损压缩阈值。然而，在更高的压缩率下，训练后的电路在 H$_4$ 和 $2\times2$ Hubbard 模型上仍低于无损压缩阈值。

    arXiv:2612.18274v1 Announce Type: cross  Abstract: Quantum autoencoders compress a family of quantum states into fewer qubits by training a parameterised circuit to move redundant information into trash qubits. We revisit the quantum autoencoder of Romero et al. on four systems: H$_2$ and H$_4$ molecules and the $2\times1$ and $2\times2$ Fermi-Hubbard models. Both original circuit families are trained with L-BFGS-B and evaluated on unseen test states using trash fidelity, reconstruction fidelity, and energy error. The eigenvalues of the ensemble density matrix of each dataset determine the highest trash fidelity that any encoder can reach, providing a theoretical reference for lossless compression. Our simulations improve upon the results reported by Romero et al. across all 18 configurations, with 15 reaching the lossless compression threshold. At higher compression rates, however, the trained circuits remain below the lossless compression threshold for H$_4$ and the $2\times2$ Hubbar
    
[^108]: 基于贝尔曼封闭统计量的分布式强化学习

    Distributional Reinforcement Learning via Bellman-Closed Statistics

    [https://arxiv.org/abs/2612.18265](https://arxiv.org/abs/2612.18265)

    该论文提出基于贝尔曼封闭矩的分布式强化学习框架，无需中间投影步骤即可传播回报分布近似，将W₁误差界相比现有方法改进了1/(1-γ)倍，并证明结合最大熵重构后仅需少量矩即可恢复精确的回报分布。

    

    我们提出了一种基于贝尔曼封闭矩的分布式强化学习（DistRL）框架，该框架无需任何中间投影步骤即可传播回报分布的近似。对于策略评估和规划，任何与该方法计算得到的矩相匹配的分布都满足一个Wasserstein-1（W₁）误差界，相比现有DistRL方法该误差界改进了1/(1-γ)倍。我们进一步证明，通过最大熵重构，少量矩就足以恢复精确的回报分布，并在Kullback-Leibler散度上提供保证。对于可以访问模拟器的分布式策略评估，我们通过控制估计切比雪夫矩与真实切比雪夫矩之间的加权差异，推导出了极小极大有限样本W₁保证。最后，我们将矩表示与最大熵重构相结合，提出了一种新的深度强化学习算法。在六个DeepMind Control环境上的实验（摘要截断）……

    arXiv:2612.18265v1 Announce Type: cross  Abstract: We present a distributional reinforcement learning (DistRL) framework based on Bellman-closed moments, which propagates return distribution approximations without any intermediate projection step. For policy evaluation and planning, any distribution matching the moments computed by this approach satisfies a Wasserstein-1 ($W\_1$) error bound that improves by a factor $1/(1-\gamma)$ over existing DistRL methods. We further show that, with Maximum-Entropy reconstruction, a small number of moments already suffices to recover accurate return distributions, with guarantees in Kullback--Leibler divergence. For distributional policy evaluation with access to a simulator, we derive a minimax finite-sample $W\_1$ guarantee by controlling a weighted discrepancy between estimated and true Chebyshev moments. Finally, we combine the moment representation and Maximum-Entropy reconstruction in a new deep RL algorithm. Experiments on six DeepMind Cont
    
[^109]: ProtWorld：一种动作条件下的蛋白质分子动力学世界模型

    ProtWorld: An Action-Conditioned World Model of Protein Molecular Dynamics

    [https://arxiv.org/abs/2612.18259](https://arxiv.org/abs/2612.18259)

    ProtWorld是一种仅用无标注分子动力学轨迹训练的动作条件蛋白质世界模型，它将蛋白质结构映射为离散“事后动作”编码，从而能在指定时间尺度上预测未来结构并无需目标结构或外部引导地将蛋白质引导至目标构象状态。

    

    蛋白质功能通常依赖于长寿命构象之间的转换，这类构象被称为亚稳态，而以飞秒为步长推进的分子动力学（MD）模拟要捕捉这些状态代价十分高昂。现有的生成方法要么对平衡构象进行采样，要么模拟MD过程，但将其引导至选定状态依赖于指定的目标结构或外部引导。我们提出了ProtWorld，一种动作条件下的蛋白质动力学世界模型，能够在指定的物理时间间隔预测未来的蛋白质结构。该模型仅在未标注的MD轨迹上训练，通过一个“动作透镜”将蛋白质结构映射为离散编码，这些编码既能捕捉持久的构象行为，又能泛化到未见过的蛋白质上。分配给每个未来MD帧的编码可作为事后动作，用于训练一个动作策略和一个动作条件下的流匹配生成器。选定目标编码即可将蛋白质引导至该状态（任务1），同时采样……（原文摘要在此处截断）

    arXiv:2612.18259v1 Announce Type: new  Abstract: Protein function often relies on transitions between long-lived conformations, known as metastable states, which are costly to capture with molecular dynamics (MD) simulations that advance in femtosecond steps. Existing generative approaches sample equilibrium conformations or emulate MD, but steering them toward a chosen state relies on a specified target structure or on external guidance. We introduce ProtWorld, an action-conditioned protein dynamics world model that predicts future structures at a specified physical time lag. Trained solely on unlabeled MD trajectories, an action lens maps protein structures to discrete codes that capture persistent conformational behavior and generalize to unseen proteins. The code assigned to each future MD frame serves as a hindsight action for training an action policy and an action-conditioned flow-matching generator. Selecting a target code steers a protein toward that state (Task 1), while samp
    
[^110]: 个性化语言嵌入揭示了人类意义表征中的结构化个体差异

    Personalising language embeddings reveals structured individual differences in how humans represent meaning

    [https://arxiv.org/abs/2612.18258](https://arxiv.org/abs/2612.18258)

    该研究发现个体语义判断具有稳定且可泛化的结构，仅用十分钟行为数据对语言嵌入进行个性化适配即可将语义判断预测性能提升约45%，从而揭示出人类意义表征中系统性的个体差异。

    

    人们在词语所关联的意义上存在个体差异，但这些差异在不同概念之间如何组织仍不清楚。本研究检验了个体语义判断是否揭示出稳定且可泛化的结构，以及个性化语言嵌入能否捕捉这种结构。我们通过跨多个会话的多重排列判断来测量语义几何。参与者在会话内和会话间的判断彼此更为相似，而不是与其他人或嵌入的判断相似。仅使用十分钟的行为数据对语言嵌入进行个体化适配，即可将预留判断的预测性能提升约45%，且这种收益可扩展到训练中未出现的词对和词语。人口统计学与经验特征既可预测嵌入与人类之间的分歧，也可预测个体对共享语义结构的偏离。个体的偏离在不同语义领域和词语属性上呈现出系统性变化。这些发现……（摘要截断）

    arXiv:2612.18258v1 Announce Type: new  Abstract: People differ in the meanings they associate with words, but how these differences are organised across concepts remains unclear. Here we tested whether individual semantic judgements reveal stable, generalisable structure and whether personalising language embeddings can capture it. We measured semantic geometries using multiple-arrangement judgements across multiple sessions. Participants' judgements were more similar within and across sessions than to those of other people or embeddings. Adapting embeddings to individuals using ten minutes of behavioural data improved prediction of held-out judgements by approximately 45%, with benefits extending to word pairs and words absent from training. Demographic and experiential characteristics predicted both embedding-human divergence and individual departures from shared semantic structure. Individual departures varied systematically across semantic domains and word properties. These finding
    
[^111]: 基于有限数据的循环一致性生成式元学习智能故障诊断模型

    A Cycle-Consistent Generative Meta Learning Model Using Limited Data for Intelligent Fault Diagnosis

    [https://arxiv.org/abs/2612.18241](https://arxiv.org/abs/2612.18241)

    提出了一种基于Cycle-GAN的循环一致性生成式元学习模型CycleML-AC，通过在MAML框架下构建多任务训练子集并利用生成模型扩充样本，解决了故障样本稀缺条件下的小样本智能故障诊断难题。

    

    随着工业技术的进步，智能故障诊断方法在基于状态的维护（CBM）中得到了越来越多的应用。然而，这些方法通常依赖大规模训练数据集，而在实际应用中，由于故障发生的稀缺性和不可预测性，获取充足的故障样本往往难以实现。因此，这种情况导致了小样本故障诊断问题，严重影响了诊断的准确性和可靠性。为解决上述问题，本研究提出了一种基于Cycle-GAN的新型故障诊断模型CycleML-AC。在模型无关元学习（MAML）框架内，该方法基于不同任务构建多个不同的训练子集，这些子集可定义为正常样本与不同故障样本之间的不同转换。随后，利用这些训练子集来训练基础学习器……

    arXiv:2612.18241v1 Announce Type: new  Abstract: With the advancement of industrial technology, intelligent fault diagnosis methods have been increasingly adopted for condition-based maintenance (CBM). However, these methods typically rely on large-scale training datasets, while in practice, acquiring sufficient fault samples is often infeasible due to the rarity and unpredictability of fault occurrences. Therefore, this situation leads to the issue of fault diagnosis with limited data, which significantly impacts the diagnostic accuracy and reliability. To solve the mentioned problem, a novel fault diagnosis model CycleML-AC based on Cycle-GAN is proposed in this study. Within the model agnostic meta learning (MAML) framework, this method constructs multiple different training subsets based on different tasks, which can be defined as different transformation between normal samples and different fault samples. After that, the training subsets are utilized to train the base learner base
    
[^112]: 管理驱动的AI智能体团队用于加速计算工程研究

    Management-Driven AI Agent Teams for Accelerating Computational Engineering Research

    [https://arxiv.org/abs/2612.18238](https://arxiv.org/abs/2612.18238)

    该研究提出一个由管理驱动的三层嵌套循环LLM智能体团队框架（涵盖超参数调优、方法开发和研究管理），仅需给定一个定义问题、指标、数据和约束的任务包，即可在无需人工干预的情况下在三类问题上超越近期专家方法。

    

    计算工程问题通常是多物理场的，并由来自多种感知与解释方法的数据来描述。为这类问题寻找求解方法是在庞大的方法空间中进行优化，目前仍依赖专家判断和手动实验。这项探索性研究探讨了如何组织和管�理大型语言模型（LLM）智能体团队以加速方法开发。所提出的框架包含三个嵌套循环，分别用于超参数调优、方法开发和研究管理。专门的智能体负责提出、实现和评审候选方法，而管理者则将研究管理模型转化为用于选择研究方向、分配计算资源和决定停止的决策规则。仅需给定一个定义了问题、指标、数据和约束的任务包，一个冻结（固定）的框架便能在无需人工干预的情况下，在三类问题上超越近期的专家方法，平均……（摘要原文在此处截断）

    arXiv:2612.18238v1 Announce Type: new  Abstract: Computational engineering problems are often multi-physics and described by data from several sensing and interpretation methods. Finding a method for such a problem is an optimisation over a large space of methods and still relies on expert judgement and manual experimentation. This exploratory study investigates how teams of large language model (LLM) agents can be organised and managed to accelerate method development. The proposed framework has three nested loops for hyper-parameter tuning, method development and research management. Specialised agents propose, implement and review candidate methods, and a manager turns research-management models into decision rules for choosing research directions, allocating computation and stopping. Given only a task package that defines the problem, metric, data and constraints, one frozen framework outperformed recent expert methods on three problem types without human intervention, at an averag
    
[^113]: CrashDefNet：将接触与材料状态纳入循环的有限元网格自回归碰撞预测

    CrashDefNet: Autoregressive Crash Prediction on Finite Element Meshes with Contact and Material State in the Loop

    [https://arxiv.org/abs/2612.18233](https://arxiv.org/abs/2612.18233)

    该论文提出CrashDefNet，一款专为自回归方案设计的开源学习型碰撞仿真软件，通过在每步预测中从预测几何重建壳单元接触边并反馈预测的材料状态，解决了自回归展开误差累积导致50步后不稳定的问题。

    

    学习型代理模型可以在有限元网格上逐步预测碰撞过程，每个状态均由前一个状态推导得出，其中接触信息取自预测的几何形状，并将预测的材料状态反馈回模型。然而，这类自回归展开（rollout）会累积误差。Akhare等人对时间预测策略的比较研究——基于OpenRadioss保险杠梁柱碰撞实验设计（135次运行）——报告了时间条件式预测具有最高精度，单次预测以最小的训练开销获得了有竞争力的精度，而自回归展开在50步内并不稳定。本文针对同一实验设计着手解决这一问题，提出了CrashDefNet——一款为自回归方案开发的、用于学习型碰撞仿真的开源研究软件，并阐述了其所构建数据的物理建模方式：壳单元节点之间的接触边在每个步骤中由预测位置重建；到解析平面的有符号距离……（原文摘要在此处截断）

    arXiv:2612.18233v1 Announce Type: new  Abstract: Learned surrogates can predict a crash step by step on the finite element mesh, each state from the one before, with contact taken from the predicted geometry and the predicted material state fed back. Their autoregressive rollouts accumulate errors. A comparison of temporal prediction strategies by Akhare et al. on a design of experiments of an OpenRadioss bumper beam in a pole impact (135 runs) reports the highest accuracy for time-conditional prediction, competitive accuracy at minimal training overhead for one-shot prediction, and an unstable autoregressive rollout over 50 steps. This paper takes up this point on the same design. It presents CrashDefNet, open research software for learned crash simulation developed for the autoregressive scheme, and the physical modelling of the data it is built on: contact edges between the nodes of the shells, rebuilt from the predicted positions at every step; the signed distance to the analytic p
    
[^114]: 通过缺失显式双视角融合实现跨未见井与缺失测井曲线的鲁棒岩性识别

    Robust Lithology Identification Across Unseen Wells and Missing Log Curves via Missingness-Explicit Dual-View Fusion

    [https://arxiv.org/abs/2612.18221](https://arxiv.org/abs/2612.18221)

    提出 CWC-Fusion 系统，通过缺失显式表示与区间感知双视角融合，在未见井和测井曲线缺失条件下实现鲁棒岩性识别，并揭示无限制井内插值会暗中伪造缺失数据的问题。

    

    测井岩性识别采用非对称惩罚矩阵进行评分，必须对请求区间的每个深度给出答案，且通常在部分缺失的曲线数据上进行训练。我们证明了一种广泛使用的预处理步骤——井内无限制插值——会暗中伪造缺失曲线：在 FORCE 2020 基准测试中，它在 33% 和 17% 的有标签测试行上写入了合成的中子和密度值，在空间隔离井 53% 的有标签行上也是如此，且几乎所有这些值都是边缘读数的恒定复制。我们提出了 CWC-Fusion，一个包含四个要素的岩性识别系统。缺失显式表示仅对不超过十个样本的间隙进行插值，较长的间隙保持缺失状态，并在曲线级 dropout 下用可学习的标记进行替代；区间感知双视角将解释区间作为输入，并将一个全井模型（在全井上下文中添加区间归一化通道）与一个区间……（原文摘要在此处截断）

    arXiv:2612.18221v1 Announce Type: new  Abstract: Well-log lithology identification is scored by an asymmetric penalty matrix, must answer every depth of a requested interval, and is routinely trained on curves that are partly absent. We show that a widespread preprocessing step, unbounded within-well interpolation, silently fabricates absent curves: on the FORCE 2020 benchmark it writes synthetic neutron and density values onto 33% and 17% of labeled test rows and 53% of labeled rows of spatially isolated wells, almost all as constant copies of an edge reading. We propose CWC-Fusion, a lithology identification system with four elements. A missingness-explicit representation interpolates only gaps of at most ten samples, keeps longer gaps missing, and replaces them with a learned token under curve-level dropout. An interval-aware dual view treats the interpreted interval as input and blends a full-well model, which adds interval-normalized channels to whole-well context, with an interva
    
[^115]: 超越门控：面向MoE大语言模型的贡献感知专家跳过方法

    Beyond the Gate: Contribution-Aware Expert Skipping for MoE LLMs

    [https://arxiv.org/abs/2612.18209](https://arxiv.org/abs/2612.18209)

    提出即插即用的CASE方法，通过轻量级估计跳过专家对输出的边际贡献来决定专家跳过策略，克服了仅依赖路由器门控分数进行专家剪枝的不足。

    

    混合专家模型通过稀疏激活机制提供了显著的计算效率，但存在系统性的过度激活问题。尽管固定的 Top-K 路由施加了统一的计算预算，但预先确定的 K 值往往是过度配置的，导致部分被选中的专家对最终输出的贡献微乎其微。现有的免训练方法主要依据路由器的门控分数来决定丢弃哪些专家。我们认为这一信号本身是不充分的：这些分数是为负载均衡和稳定性而优化的，并非用于反映每个专家对输出的实际贡献大小。一个更忠实的判断标准是跳过某个专家所引起的输出边际变化，然而这一量看似难以获取，因为它依赖于我们正试图避免计算的专家输出本身。我们提出了 CASE（贡献感知的专家跳过），一种即插即用的方法，通过轻量级方式估计这种边际效应……

    arXiv:2612.18209v1 Announce Type: cross  Abstract: Mixture-of-Experts (MoE) models offer substantial computational efficiency via sparse activation, but suffer from systematic over-activation. Although fixed Top-K routing imposes a uniform compute budget, the predetermined K is often over-provisioned, leaving several selected experts to contribute negligibly to the final output. Existing training-free methods decide which experts to drop predominantly from the router's gating scores. We argue this signal is insufficient on its own: these scores are optimized for load balancing and stability, not to reflect how much each expert actually contributes to the output. A more faithful criterion is the marginal change in the output induced by skipping an expert, yet this quantity appears intractable, as it depends on the very expert output we seek to avoid computing. We propose CASE (Contribution-Aware Skipping of Experts), a plug-and-play method that estimates this marginal effect via a light
    
[^116]: 面向混合精度加速器系统的多模型工作负载能效推理

    Energy-Efficient Inference of Multi-Model Workloads on Mixed-Precision Accelerator Systems

    [https://arxiv.org/abs/2612.18162](https://arxiv.org/abs/2612.18162)

    该论文提出了首个面向混合精度加速器系统上多DNN工作负载的混合精度量化与调度框架，通过在精度-能耗-延迟设计空间中的细粒度探索，大幅提升了多模型并发推理的能效。

    

    异构多加速器系统是一种用于DNN并发执行的有前景的硬件平台。它们通过加速器级并行性提高系统利用率，并提供灵活性以利用专用逻辑应对多样的网络和层特性。本工作聚焦于一种特定的硬件异构形式：每个子加速器中乘累加单元的精度。结合DNN的混合精度量化，这种混合精度加速器（MPA）具有大幅提升能效的潜力，这得益于在精度-能耗-延迟设计空间中的细粒度探索。尽管先前的工作已针对异构平台上的多DNN推理，但混合精度量化仍然是一个被忽视的优化维度。为此，我们提出了首个面向MPA上多DNN工作负载的混合精度量化与调度框架，该框架……

    arXiv:2612.18162v1 Announce Type: new  Abstract: Heterogeneous multi-accelerator systems are a promising hardware platform for the concurrent execution of DNNs. They improve system utilization through accelerator-level parallelism and offer flexibility to address diverse network and layer characteristics with specialized logic. This work focuses on a specific form of hardware heterogeneity: the precision of the multiply-accumulate units in each sub-accelerator. Combined with mixed-precision quantization of the DNNs, such mixed-precision accelerators (MPAs) have the potential for a substantial increase in energy efficiency, enabled by fine-grained navigation of the accuracy--energy--latency design space. Although prior work has targeted multi-DNN inference on heterogeneous platforms, mixed-precision quantization remains an overlooked optimization dimension. To this end, we present the first mixed-precision quantization and scheduling framework for multi-DNN workloads on MPAs that holist
    
[^117]: 基于双层连续松弛的预算约束剪枝

    Budget-Constrained Pruning through a Bilevel Continuous Relaxation

    [https://arxiv.org/abs/2612.18138](https://arxiv.org/abs/2612.18138)

    该论文提出用双层连续松弛方法将FLOP预算约束下的结构化剪枝组合问题转化为预算多面体上的连续优化问题，并证明随着耦合参数增大，连续下界趋于紧致且最优解收敛到对应离散剪枝方案的多面体顶点。

    

    结构化剪枝通过移除整个结构（如神经元、卷积滤波器、通道或注意力头）来降低神经网络的推理成本。在FLOP预算约束下选择移除哪些结构是一个组合问题：符合预算的子网络数量随网络规模呈指数级增长。我们研究了该问题的双层连续松弛形式。每个结构带有一个位于[0,1]区间内的分数，分数在预算多面体（即可行二值掩码的凸包）上取值。一个单一参数将分数与权重耦合起来：当某结构的分数为1时，该参数使其保持不变；当分数趋近于0时，该参数将其权重驱动至零。对权重进行最小化后，会在多面体上留下一个连续目标函数，该函数在参数的每个取值下都是组合问题的下界。随着耦合的增强，该下界变得紧致，极小值点集中于顶点上，因此其极限……

    arXiv:2612.18138v1 Announce Type: cross  Abstract: Structured pruning cuts the inference cost of a neural network by removing entire structures, such as neurons, convolutional filters, channels or attention heads. Choosing which structures to remove under a FLOP budget is a combinatorial problem: the number of subnetworks that fit the budget grows exponentially with network size. We study a bilevel continuous relaxation of this problem. Each structure carries a score in $[0,1]$, and the scores range over the budget polytope, the convex hull of the feasible binary masks. A single parameter couples the scores to the weights: it leaves a structure untouched when its score is one, and drives its weights to zero as the score approaches zero. Minimizing over the weights leaves a continuous objective on the polytope that lower-bounds the combinatorial problem at every value of the parameter. As the coupling grows the bound becomes tight and the minimizers concentrate on vertices, so the limit
    
[^118]: VEL：面向递归自我改进智能体的可验证经验学习

    VEL: Verifiable Experiential Learning for Recursive Self-Improving Agents

    [https://arxiv.org/abs/2612.18128](https://arxiv.org/abs/2612.18128)

    提出VEL框架，通过强化学习实现可验证的经验学习，以清晰的跨回合表述将经验学习能力隔离出来，让LLM智能体能够从同一任务的多次顺序尝试中提取并复用有用经验，实现递归自我改进。

    

    大型语言模型（LLM）智能体正越来越多地应用于需要持续交互和迭代决策的长时程任务。在这类环境中，智能体通常需要从之前的尝试中学习，通过从过去的经验中提取并复用有用的知识来改进未来的行为。这种能力被称为经验学习，对于使智能体能够逐步适应并超越其初始能力至关重要。近期的方法试图通过强化学习（RL）来增强经验学习，但它们通常依赖于粗粒度且隐式的基于结果的奖励，对于智能体应如何利用先前经验所提供的指导十分有限。我们提出了VEL，一个用于可验证经验学习的强化学习框架。VEL通过清晰的跨回合（cross-episode）表述将经验学习能力隔离开来：智能体在同一个任务上进行多次顺序尝试……

    arXiv:2612.18128v1 Announce Type: new  Abstract: Large language model (LLM) agents are increasingly applied to long-horizon tasks that require sustained interactions and iterative decision-making. In such environments, agents often need to learn from their previous attempts, improving future behaviors by extracting and reusing useful knowledge from past experiences. This capability, known as experiential learning, is essential for enabling agents to progressively adapt and improve beyond their initial capabilities. Recent approaches have sought to enhance experiential learning through reinforcement learning (RL), yet they typically rely on coarse-grained and implicit outcome-based rewards, providing limited guidance on how agents should leverage prior experiences. We propose VEL, an RL framework for verifiable experiential learning. VEL isolates the experiential learning capability through a clear cross-episode formulation: the agent makes multiple sequential attempts on the same task 
    
[^119]: NEST：一个基于EEG和结构MRI在原生解剖空间预测fMRI的大规模基准数据集

    NEST: A Large-Scale Benchmark for Predicting fMRI in Native Anatomy from EEG and Structural MRI

    [https://arxiv.org/abs/2612.18127](https://arxiv.org/abs/2612.18127)

    该论文提出了NEST大规模三模态基准数据集，通过共享电影时间线对齐分别记录的EEG与fMRI，将EEG到fMRI预测的数据规模扩展至904/963名受试者（是已有数据集的30倍以上），并首次支持在受试者原生解剖空间中进行4D fMRI预测。

    

    从无创电生理信号（EEG）预测功能磁共振成像（fMRI）有望实现低成本、高分辨率的脑成像，然而现有基准数据集忽略了受试者特异性的解剖结构，且所依赖的队列规模较小（受试者不足40人）。我们提出了NEST（原生解剖EEG-sMRI-fMRI三模态基准数据集），这是一个大规模基准，用于在自然观看刺激条件下，从EEG和结构MRI预测原生解剖空间中的4D fMRI。NEST通过共享的电影时间线对齐分别记录的EEG和fMRI，而无需同时记录，从而将数据规模扩展到分别观看两部电影的904名和963名受试者，比以往任何EEG到fMRI基准所使用的数据集的受试者数量多30倍以上。模型在未见过的受试者上通过体素级重建、区域时间相关性以及功能连接进行评估。我们还提出了NESTOR，它采用模态特异性条件化机制，将受试者的结构MRI作为静态解剖先验（原文在此处截断）。

    arXiv:2612.18127v1 Announce Type: cross  Abstract: Predicting functional MRI (fMRI) from non-invasive electrophysiology (EEG) could enable cost-effective, high-resolution brain imaging, yet existing benchmarks omit subject-specific anatomies and rely on small cohorts that include fewer than 40 subjects. We propose NEST (Native-anatomy EEG--sMRI--fMRI Tri-modal benchmark), a large-scale benchmark for predicting 4D fMRI in native anatomy from EEG and structural MRI during naturalistic viewing. By aligning separately recorded EEG and fMRI through a shared film timeline, rather than requiring simultaneous recording, NEST scales to 904 and 963 subjects watching two films, over 30x more subjects than any dataset used in prior EEG-to-fMRI benchmarks. Models are evaluated on unseen subjects by voxel-level reconstruction, regional temporal correlation, and functional connectivity. We also propose NESTOR, which uses modality-specific conditioning, in which the subject's sMRI serves as a static a
    
[^120]: 联合延迟目标下MTP服务的接受曲线迁移审计

    Auditing Acceptance-Curve Transfer for MTP Serving Under a Joint Latency Objective

    [https://arxiv.org/abs/2612.18125](https://arxiv.org/abs/2612.18125)

    在联合延迟目标下，基于代码与聊天测量的接受曲线能够可靠预测Qwen3.8-27B上启用MTP的收益方向，但在ON时序校准调整下会系统性低估、在共用的OFF缩放下会系统性高估原生收益。

    

    本文在Qwen3.8-27B聊天回放场景中，利用分别在代码和聊天数据上测得的接受曲线，比较了启用多令牌预测（MTP）的选择及其预期收益。有效吞吐量统计的是在每秒队列摄入中同时满足两项延迟限制的请求数。在首令牌延迟1.5秒、后续每个令牌平均30毫秒的设定下，两条接受曲线与一个始终开启规则在8、16、24个客户端共九组配对运行中均与原生最优方案一致。在以96个客户端校准的ON时序调整下，两条曲线系统性低估了所有原生收益；而在两种方案共用的基于OFF的缩放下，两条曲线又系统性高估了所有收益。在24个客户端处进行的回顾性20毫秒重新评分中，尽管原生收益超过每秒6个请求，调整后的聊天预测在全部三组配对中与OFF持平。在30毫秒设定下，两条曲线在所有90个具有正OFF有效吞吐量的块中都倾向于ON。完整的模拟网格中不存在严格分歧：135个块在两条ON曲线下均可运行，249个块的OFF有效吞吐量为零。

    arXiv:2612.18125v1 Announce Type: cross  Abstract: We compare the choice and predicted benefit of enabling multi-token prediction (MTP) on a Qwen3.8-27B chat replay using acceptance curves measured on code and chat. Goodput counts requests meeting both latency limits per second of cohort intake. At 1.5 seconds to the first token and a mean of 30 ms per subsequent token, both curves and an always-ON rule matched the native winner in all nine paired runs across 8, 16, and 24 clients. Both curves underestimated every native gain with an ON timing adjustment calibrated at 96 clients and overestimated every gain with the OFF-based scale shared by both arms. In a retrospective 20-ms rescore at 24 clients, the adjusted chat forecast tied OFF in all three pairs despite native gains above six requests/s. At 30 ms, both curves favored ON in all 90 blocks with positive OFF goodput. The full simulated grid had zero strict disagreements: 135 blocks ran both ON curves, and 249 had zero OFF goodput, 
    
[^121]: 面向可扩展概率动力学学习的贝叶斯哈密顿神经网络

    Bayesian Hamiltonian Neural Networks for Scalable Probabilistic Dynamics Learning

    [https://arxiv.org/abs/2612.18115](https://arxiv.org/abs/2612.18115)

    提出贝叶斯哈密顿神经网络（B-HNNs），通过神经贝叶斯最后一层近似哈密顿能量函数，以可忽略的额外计算成本实现闭式不确定性量化并保持能量一致性，克服了高斯过程方法的计算瓶颈。

    

    端口-哈密顿神经网络能够从数据中学习能量一致的动力学模型，但无法提供预测不确定性的度量。相关的能量约束高斯过程（GP）模型可以以闭式形式量化这种不确定性，但其三次方的计算成本使其仅限于稀疏数据。为了解决这一局限，我们提出了贝叶斯哈密顿神经网络（B-HNNs），它利用神经贝叶斯最后一层来近似系统的能量函数——哈密顿量，从而能够对哈密顿量和状态动力学进行闭式的不确定性量化。随后，一个闭式期望最大化算法学习偶然测量噪声以及精确的最后一层后验分布，后者捕获因数据缺失导致的认知不确定性，其额外成本在标准网络训练之上可以忽略不计。我们证明每个后验样本都能产生一个能量一致的端口-哈密顿系统，从而实现多步不确定性预测。

    arXiv:2612.18115v1 Announce Type: new  Abstract: Port-Hamiltonian neural networks learn energy-consistent dynamics models from data, but provide no measure of their predictive uncertainty. Related energy-constrained Gaussian Process (GP) models quantify this uncertainty in closed form, yet their cubic computational cost restricts them to sparse data. To resolve this limitation, we propose Bayesian Hamiltonian Neural Networks (B-HNNs), which approximate a system's energy function, the Hamiltonian, with a neural Bayesian last layer, enabling closed-form uncertainty quantification of both the Hamiltonian and the state dynamics. A closed-form expectation-maximization algorithm then learns the aleatoric measurement noise and the exact last-layer posterior, which captures epistemic uncertainty due to missing data, at negligible cost on top of standard network training. We show that every posterior sample yields an energy-consistent port-Hamiltonian system, enabling multi-step uncertainty pro
    
[^122]: 分布外（OOD）泛化的可编辑性如何？探索训练所得权重之外的空间

    How Editable Is OOD Generalization? Exploring Beyond Trained Weights

    [https://arxiv.org/abs/2612.18094](https://arxiv.org/abs/2612.18094)

    研究表明，在保持分布内输出近似不变的前提下，通过微小且可重复、可逆转的权重位移即可显著改变模型的分布外泛化性能，说明单一训练解并未完全决定模型的OOD行为。

    

    神经网络的泛化能力通常使用训练所得的权重来评估。然而，单一的训练解可能只能揭示权重空间中邻近区域内可达的分布外（OOD）行为的一部分。在模型的分布内（ID）输出保持近似不变的前提下，OOD性能能够有多大的变化？我们使用目标标签引导的搜索方法，在固定的ID探测集上近似匹配原始模型的logits，在视觉分类器和多种分布偏移上研究了这一问题。结果表明，尽管评估的ID输出变化有限，微小的相对权重位移却能带来更高或更低的OOD准确率。这些搜索在不同步骤和随机种子下表现出可重复的位移方向，且逆转某个位移可以逆转其对目标准确率的影响。更高的OOD准确率在小的随机权重扰动下依然保持，从而将有利的结果扩展到了单一选定解之外。

    arXiv:2612.18094v1 Announce Type: new  Abstract: The generalization of a neural network is typically assessed using the weights obtained through training. Yet a single trained solution may reveal only part of the out-of-distribution (OOD) behavior accessible nearby in weight space. How much can OOD performance vary while the model's in-distribution (ID) outputs remain approximately unchanged? We investigate this question across visual classifiers and distribution shifts using target-label-guided searches that approximately match the original model's logits on a fixed ID probe set. Small relative weight displacements yield both higher and lower OOD accuracies, despite limited changes in the evaluated ID outputs. The searches exhibit repeatable displacement directions across steps and random seeds, and reversing a displacement can reverse its effect on target accuracy. Higher OOD accuracy persists under small random weight perturbations, extending favorable outcomes beyond a single selec
    
[^123]: Unison：通过CXL内存池统一LLM强化学习后训练中的权重同步与权重卸载

    Unison: Unifying Weight Synchronization and Weight Offloading for LLM RL Post-Training via CXL Memory Pool

    [https://arxiv.org/abs/2612.18092](https://arxiv.org/abs/2612.18092)

    该论文提出Unison系统，利用CXL内存池将LLM强化学习后训练中的权重同步与权重卸载统一为单一的权重共享机制，训练器原地更新权重、rollout工作进程按需仅读取自身分片或变化元素，从而消除了现有系统中低效的权重传输。

    

    大型语言模型（LLM）的强化学习（RL）后训练需要在专用GPU上运行训练器（trainer）和 rollout 工作进程，因此 rollout 工作进程必须在每次权重更新后获取最新的权重。我们观察到，现有RL系统中的权重传输效率极低：它传输读取者并不需要的字节、传输没有发生变化的权重，并会不必要地传输已卸载的字节。我们认为，权重同步应该被视为一个权重共享问题，而不是权重传输问题。我们提出了Unison，一个统一的权重池：在CXL内存池中仅保存一份权重副本，同时充当训练器的卸载层级和权重共享层级。训练器直接对该副本进行原地更新，而每个 rollout 工作进程只需读取每个张量中属于自己的分片，或只读取发生变化的元素，无需构建通信组或预先制定传输计划。我们在多节点GPU集群上实现并评估了Unison。

    arXiv:2612.18092v1 Announce Type: cross  Abstract: Reinforcement learning (RL) post-training of large language models runs a trainer and rollout workers on dedicated GPUs, so the rollout workers must obtain the updated weights after every update. We observe that the weight transfer in existing RL systems is highly inefficient: it moves bytes that the reader does not need, moves weights that do not change, and moves offloaded bytes unnecessarily. We argue that weight synchronization should be treated as a weight sharing problem, not a weight transfer problem. We present Unison, a unified weight pool: one copy of the weights in a CXL memory pool serving as both the trainer's offload tier and weight sharing tier. The trainer updates the copy in place, and each rollout worker reads only its own shard of each tensor, or only the changed elements, without the need of building a communication group or a predetermined transfer plan. We implement Unison and evaluate it on a multi-node GPU clust
    
[^124]: 基于搜索的三种层信号混合进行LoRA秩分配相比均匀秩分配并无增益：一项对照研究

    LoRA Rank Allocation from a Searched Mixture of Three Layer Signals Gives No Gain over Uniform Rank: A Controlled Study

    [https://arxiv.org/abs/2612.18087](https://arxiv.org/abs/2612.18087)

    本对照研究证明，通过搜索注意力熵、梯度范数和展开增量三种层信号的加权混合来动态分配LoRA秩（TSDLoRA）并不优于均匀秩分配，在24组对比中有22组准确率更低，平均落后2.23分。

    

    低秩适应为每个被适应的层分配相同的秩。一些方法则转而通过估计层重要性来分配秩预算。我们引入并测试了一种这样的设计：任务特定动态LoRA（TSDLoRA）。它在微调之前通过注意力熵、梯度范数和展开增量对每个层进行评分，并使用搜索得到的权重将这三种信号混合，将秩分配给查询和值投影。主要评估使用了八个常识任务、三个参数量为1-1.5B的解码器、五个随机种子以及搜索过程未曾接触的保留集划分。TSDLoRA训练的适配器参数量仅为LoRA的一半。它在24对比较中的22对上准确率更低，平均低2.23分。对照实验将这一差距分解为三个步骤：在相同投影上使用均匀秩比搜索到的分配高0.28分（p = 0.036，经校正后不显著）；在所有四个注意力投影上使用秩为4的LoRA则具有相同的参数量并增……（摘要截断）

    arXiv:2612.18087v1 Announce Type: new  Abstract: Low-rank adaptation (LoRA) gives every adapted layer the same rank. Several methods instead distribute a rank budget by an estimate of layer importance. We introduce and test one such design, task-specific dynamic LoRA (TSDLoRA). It scores each layer before fine-tuning by attention entropy, a gradient norm and a rollout increment. Searched weights mix the three signals, and rank goes to the query and value projections. The primary evaluation uses eight commonsense tasks, three decoders of 1-1.5B parameters, five seeds and a holdout split unseen by the search. TSDLoRA trains half the adapter parameters of LoRA. It is less accurate on 22 of 24 pairs, by 2.23 points on average. Control arms split this difference into three steps. Uniform rank on the same projections is 0.28 points above the searched allocation (p = 0.036, not significant after correction). LoRA at rank 4 on all four attention projections has the same parameter count and add
    
[^125]: Downshift：基于动态KV精度的工作负载自适应LLM服务

    Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision

    [https://arxiv.org/abs/2612.18060](https://arxiv.org/abs/2612.18060)

    提出Downshift系统，将KV数据类型视为可动态更改的系统原语，根据内存压力自适应调整运行中请求的KV精度，从而在不牺牲输出质量的前提下应对突发负载，避免了固定低精度缓存的质量损失和请求抢占导致的停滞。

    

    LLM服务引擎在GPU上对请求进行批量处理，并缓存每个请求的注意力键和值（KV），以便后续解码步骤能够重用它们。突发的请求到达和不可预测的生成长度可能会在解码过程中途填满KV缓存，即使这些请求在准入时原本可以容纳。当今的服务引擎无法使KV缓存适应这种突发情况：它们在启动时为整个引擎固定一种KV数据类型，并将解码内核和CUDA图专门针对该类型进行优化，因此只能通过抢占正在运行的请求来吸收突发负载，这会导致请求停滞。固定的低精度缓存虽然可以避免一些抢占，但即使在轻负载下也会降低输出质量，并且由于较高的算术强度，仍可能超出解码延迟限制。我们认为，LLM服务引擎应该将KV数据类型视为一种可以为运行中的请求动态更改的系统原语。我们提出了Downshift，它能根据内存压力和解码（需求）自适应地调整运行中请求的KV精度。

    arXiv:2612.18060v1 Announce Type: cross  Abstract: LLM serving engines batch requests on a GPU and cache each request's attention keys and values (KV) so later decode steps can reuse them. Bursty arrivals and unpredictable generation lengths can fill the KV cache midway through decoding, even when the requests fit at admission. Today's engines cannot adapt the KV cache to such a burst. They fix one KV datatype for the whole engine at startup and specialize their decode kernels and CUDA graphs to it, so they can absorb a burst only by preempting running requests, which stalls them. A fixed low-precision cache avoids some preemptions, but it lowers output quality even at light load and can still exceed the decode latency limit due to high arithmetic intensity.   We argue that an LLM serving engine should treat the KV datatype as a system primitive that it can change for running requests. We present Downshift, which adapts the KV precision of running requests to memory pressure and decode
    
[^126]: DraftCAD-Bench：参数化CAD生成中每一张图纸都算数

    DraftCAD-Bench: Every DrawingCounts inParametricCADGeneration

    [https://arxiv.org/abs/2612.18046](https://arxiv.org/abs/2612.18046)

    提出了DraftCAD-Bench基准，将9,512个真实工业工程图纸与专家编写的可执行参数化CAD程序及参考几何体配对，并采用要求程序可运行、几何有效且IoU达标的严格评估协议，推动从工程图纸到参数化CAD模型的生成研究。

    

    将多视图、带尺寸标注的工程图纸转换为可执行并构建出三维零件的参数化计算机辅助设计（CAD）程序，将使工业设计档案变得可执行且可编辑。我们提出DraftCAD-Bench，从114,049个授权工业源文件中筛选出10,000个候选文件，最终得到9,512个经校验的三元组，每个三元组将一张图纸与一个由专家编写的build123d程序（build123d是一个开源Python CAD库）以及预先存在的参考STEP几何体（一种厂商中立的3D交换格式）配对，且所有参考程序均可执行。在我们的评估协议下，只有当预测程序能够运行、导出有效几何体，且预测实体与参考实体之间的体积重叠度（交并比，IoU）超过阈值时，该案例才被认定为解决；任何阶段失败的图纸仍保留在分母中。在单次尝试设置下，有效几何体覆盖率和有效输出的平均IoU在36个可比系统对中排名……

    arXiv:2612.18046v1 Announce Type: cross  Abstract: Turning a multi-view, dimensioned engineering drawing into a parametric computer-aided design (CAD) program whose execution builds the 3-D part would make industrial design archives executable and editable. We introduce DraftCAD- Bench,screening10,000candidatesfrom114,049authorized industrial source files into 9,512 validated triples that pair each drawing with an expert-written program for build123d, an open-source Python CAD library, and pre-existing refer- ence STEP geometry in a vendor-neutral 3-D exchange for- mat; every reference program executes. Under our evaluation protocol, a case counts as solved only if the predicted pro- gram runs, exports valid geometry, and clears a threshold on volumetricoverlapbetweenpredictedandreferencesolids(in- tersection over union, IoU); drawings that fail any stage stay in the denominator. At one attempt, valid-geometry cover- age and mean IoU on valid outputs rank 21 of 36 compara- blesystempai
    
[^127]: 轨迹层面的物理信息引导不确定性量化

    Trajectory-Level Physics-Informed Uncertainty Quantification

    [https://arxiv.org/abs/2612.18045](https://arxiv.org/abs/2612.18045)

    该论文提出了一种轨迹层面的物理信息不确定性量化方法，通过利用物理残差学习误差尺度并校准预测阈值，在轨迹可交换性假设下对新轨迹实现了有限样本的误覆盖率控制。

    

    神经算子能够为新的物理输入预测解场，但其本身并不能量化预测的不确定性。我们考虑这样的场景：每个输入在有限个、随输入而变化的查询位置上进行观测，且各位置的响应之间可能存在相关性。我们的目标是构建预测区间，以控制新轨迹在所有查询位置上的期望轨迹级平均误覆盖率。我们利用查询位置和物理残差从训练轨迹中学习一个正的误差尺度，并通过校准共享阈值或依赖输入的阈值来构造预测区间。物理信息残差提供了位置之外的输入特定信息，有助于刻画局部覆盖率的变化。在轨迹可交换性假设下，我们针对共享阈值建立了期望轨迹级误覆盖率的有限样本控制，并针对依赖输入的阈值建立了加权风险界。

    arXiv:2612.18045v1 Announce Type: cross  Abstract: Neural operators predict solution fields for new physical inputs but do not by themselves quantify predictive uncertainty. We consider settings in which each input is observed at a finite, input-dependent set of queried locations, with possibly dependent responses. Our goal is to construct prediction intervals that control the expected trajectory-level average miscoverage rate over the queried locations of a new trajectory. We learn a positive error scale from training trajectories using queried locations and physics residuals, and calibrate either a shared or input-dependent threshold to formulate the prediction intervals. The physics-informed residuals provide input-specific information beyond location and help capture local coverage variation. Under trajectory exchangeability, we establish finite-sample control of expected trajectory-level miscoverage for a shared threshold and weighted risk bounds for input-dependent thresholds. We
    
[^128]: 上下文引导的用户流失预测：农业聊天机器人中可解释的农民参与度研究

    Context-Guided Churn Prediction: Explainable Farmer Engagement in Agricultural Chatbots

    [https://arxiv.org/abs/2612.18038](https://arxiv.org/abs/2612.18038)

    该论文提出了融合行为分析与LLM指导信号的混合框架CGCP，在用户历史稀疏、数字素养有限的农业聊天机器人场景中实现可解释的用户流失预测，性能显著超越基线方法，预计每年可额外保留14,200名农民或避免50,000次误报。

    

    由大语言模型（LLM）驱动的聊天机器人对小农户而言正变得日益重要，但它们面临严重的用户流失问题，限制了其长期影响力。我们与Digital Green合作（该组织的FarmerChat服务着超过83万名农民），针对一个用户历史稀疏、对话以任务为导向、且数字素养有限的领域开展用户流失预测研究。我们提出了上下文引导的用户流失预测框架（CGCP），这是一个融合行为分析与LLM指导信号的混合框架，其性能显著优于强大的基线方法。我们进一步利用可解释的说明，与多样化的利益相关者开展了试点评估，并报告了定量和定性的研究结果。据预测，CGCP每年可额外保留14,200名农民，或避免50,000次误报警报。

    arXiv:2612.18038v1 Announce Type: new  Abstract: LLM-powered chatbots are increasingly critical for smallholder farmers, yet face severe user churn limiting their long-term impact. In collaboration with Digital Green, whose FarmerChat serves over 830,000 farmers, we address churn prediction in a domain with sparse histories, task-oriented dialogue, and limited digital literacy. We introduce Context-Guided Churn Prediction (CGCP), a hybrid framework fusing behavioral analytics with LLM-instructed signals that significantly outperforms strong baselines. We further conduct a pilot evaluation with diverse stakeholders using interpretable explanations, reporting quantitative and qualitative findings. CGCP is projected to retain 14,200 additional farmers or prevent 50,000 false positive alerts annually.
    
[^129]: 面向多元时间序列预测的谱域测试时自适应方法

    Spectral Test-Time Adaptation for Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.18035](https://arxiv.org/abs/2612.18035)

    FreTA提出了一种频域测试时自适应框架，通过勒让德趋势适配器与频谱整形器在频域进行全局谱整形，解决了传统时域方法中频谱纠缠与多元通道相关性缺失的问题，显著提升了非平稳分布偏移下多元时间序列预测的鲁棒性。

    

    用于时间序列预测（TSF）的深度学习常常因非平稳分布偏移而出现性能下降。现有的测试时自适应（TTA）方法通常局限于局部时域仿射变换，面临两个根本性挑战：（1）频谱纠缠，即趋势和季节性的结构变化在时域中与噪声相互交织，阻碍了有效校准；（2）空间失配，即通道独立策略忽略了多元序列之间的动态相关性。为了解决这些局限，我们提出了FreTA（频域测试时适配器），一种通过全局频谱整形来适应分布偏移的新型参数高效框架。FreTA利用勒让德趋势适配器（Legendre Trend Adapter）和频谱整形器（Spectrum Shaper）分别建模低阶结构校正和频率特定模式。此外，它还引入了低秩谱跨变量（Spectral Cross-Variable）模块……

    arXiv:2612.18035v1 Announce Type: new  Abstract: Deep learning for time series forecasting (TSF) often suffers from performance degradation due to non-stationary distribution shifts. Existing Test-Time Adaptation (TTA) methods, typically limited to local time-domain affine transformations, face two fundamental challenges: (1) Spectral Entanglement, where structural shifts in trend and seasonality are intertwined with noise in the time domain, hindering effective calibration; and (2) Spatial Maladaptation, where channel-independent strategies overlook dynamic correlations among multivariate series. To address these limitations, we propose FreTA (Frequency-domain Test-Time Adapter), a novel parameter-efficient framework that adapts to distribution shifts via global spectral shaping. FreTA utilizes a Legendre Trend Adapter and a Spectrum Shaper to separately model low-order structural corrections and frequency-specific patterns. Furthermore, it incorporates a low-rank Spectral Cross-Varia
    
[^130]: 结构化非凹函数延迟在线最大化的统一归约方法

    A Unified Reduction for Delayed Online Maximization of Structured Non-Concave Functions

    [https://arxiv.org/abs/2612.18030](https://arxiv.org/abs/2612.18030)

    本文提出了统一的归约方法DOLIL，使即时反馈的在线线性优化算法能够直接应用于延迟反馈下的结构化非凹函数最大化问题，并获得了静态α-遗憾 $O(\sqrt{T+d_{\mathrm{tot}}})$ 的理论保证。

    

    延迟反馈问题在在线凸优化中已被充分理解，但将在线线性优化转化为结构化非凹目标（如DR次模函数）算法的归约方法都假设反馈是即时的。我们提出了 $\mathtt{DOLIL}$，这是一种归约方法：它按照替代向量到达的顺序，在其上运行一个即时反馈的在线线性学习器，同时该学习器根据其内部迭代所计算出的动作进行决策。通过改造延迟在线梯度下降的分析框架，我们将遗憾界分解为线性学习器的遗憾、由过时反馈引起的漂移，以及由乱序反馈引起的漂移三部分。结合投影在线梯度上升，$\mathtt{DOLIL}$ 达到了静态 $\alpha$-遗憾 $O(\sqrt{T+d_{\mathrm{tot}}})$，其中 $d_{\mathrm{tot}}$ 为总延迟；对于动态遗憾，当反馈按序到达时，其乱序项会消失。再结合分块、平滑以及一……（摘要在此处截断）

    arXiv:2612.18030v1 Announce Type: cross  Abstract: Delayed feedback is well understood in online convex optimization, but the reductions that turn online linear optimization into algorithms for structured non-concave objectives, such as DR-submodular functions, assume immediate feedback. We introduce $\mathtt{DOLIL}$, a reduction that runs one immediate-feedback online linear learner on surrogate vectors in the order in which they arrive, while the learner plays an action computed from its internal iterate. Adapting the analysis of delayed online gradient descent, we bound the regret by the regret of the linear learner, a drift caused by stale feedback, and a drift caused by out-of-order feedback. With projected online gradient ascent, $\mathtt{DOLIL}$ attains static $\alpha$-regret $O(\sqrt{T+d_{\mathrm{tot}}})$, where $d_{\mathrm{tot}}$ is the total delay, and dynamic regret whose out-of-order term vanishes when feedback arrives in order. Combined with blocking, smoothing, and one- o
    
[^131]: 预算分布强化学习

    Budget-Distribution Reinforcement Learning (BDRL)

    [https://arxiv.org/abs/2612.18022](https://arxiv.org/abs/2612.18022)

    BDRL 提出在测试时采样预算分布下优化期望成功率的新型强化学习方法，通过按成功概率重新加权提示使学习信号向难题倾斜，并将期望奖励强化学习、pass@k 优化和 MaxRL 等目标统一为其特例。

    

    从可验证奖励进行强化学习（RLVR）通常优化单次尝试成功率（pass@1）或类似似然的目标，然而实际部署的系统往往针对每个提示抽取多个样本，且样本数量因请求而异。我们提出了预算分布强化学习，它在给定的测试时采样预算分布下训练以最大化期望成功率。由此得到的策略梯度根据每个提示的成功概率对其重新加权：预算越大，学习信号越向难题偏移。BDRL 将期望奖励强化学习、固定预算的 pass@k 优化以及 MaxRL 的截断最大似然目标作为特例统一纳入，并为现有 RLVR 流水线提供了近似的即插即用实现。我们在数学推理任务（SmolLM2-360M、Qwen3-1.7B、Qwen3-4B，共九组模型-基准对）和代码生成任务（Qwen3.5-9B 在 LiveCodeBench 上）上将 BDRL 与 GRPO 和 MaxRL 进行了比较。

    arXiv:2612.18022v1 Announce Type: cross  Abstract: Reinforcement learning from verifiable rewards (RLVR) typically optimizes single-attempt success (pass@1) or likelihood-inspired objectives, yet deployed systems often draw several samples per prompt, and the number varies across requests. We introduce Budget-Distribution Reinforcement Learning (BDRL), which trains for expected success under a specified distribution over test-time sampling budgets. The resulting policy gradient reweights each prompt by its success probability: larger budgets shift learning signal toward hard prompts. BDRL recovers expected-reward RL, fixed-budget pass@k optimization, and the truncated maximum-likelihood objective of MaxRL as special cases, and admits an approximate plug-in implementation for existing RLVR pipelines. We compare BDRL with GRPO and MaxRL on mathematical reasoning (SmolLM2-360M, Qwen3-1.7B, Qwen3-4B; nine model-benchmark pairs) and code generation (Qwen3.5-9B on LiveCodeBench). GRPO improv
    
[^132]: 用于在预训练模型周围发现领域专家模型的样本级优化几何

    Sample-Wise Optimisation Geometry for Discovering Domain Specialists Around Pretrained Models

    [https://arxiv.org/abs/2612.18021](https://arxiv.org/abs/2612.18021)

    SWOGS方法通过分析预训练锚点处的样本级梯度，识别并量化局部专门化的重复模式为数据支持的扰动方向，从而以定向的几何引导发现取代随机探索，高效构建紧凑的领域专家模型集合。

    

    将预训练模型适配到专门任务通常依赖于微调或后训练，而近期的替代方法则探索局部权重扰动以发现任务特定的模型变体。然而，这种探索在很大程度上缺乏引导，需要对大量候选进行评估，并需要昂贵的推理时集成。我们提出了样本级优化几何专家发现方法（SWOGS），该方法将局部模型适配重新定义为一个几何引导的专家发现问题。通过在预训练锚点处分析样本级梯度，SWOGS识别出局部专门化中反复出现的模式，将其量化为有数据支持的扰动方向，并利用留出数据选择紧凑的专家模型集合。这将随机的邻域探索替换为由下游损失几何信息引导的定向发现。我们在涵盖八种成像模态和五种视觉语言模型的44个医学视觉问答数据集上对SWOGS进行了评估。

    arXiv:2612.18021v1 Announce Type: cross  Abstract: Adapting pretrained models to specialised tasks typically relies on fine-tuning or post-training, while recent alternatives explore local weight perturbations to discover task-specific variants. However, such exploration is largely unguided, requiring extensive candidate evaluation and costly inference-time ensembles. We propose Sample-Wise Optimisation Geometry for Specialist Discovery (SWOGS), which reframes local model adaptation as a geometry-guided specialist discovery problem. By analysing sample-wise gradients at a pretrained anchor, SWOGS identifies recurring modes of local specialisation, quantises them into data-supported perturbation directions, and selects compact specialist sets using held-out data. This replaces random neighbourhood exploration with targeted discovery informed by downstream loss geometry. We evaluate SWOGS across 44 medical VQA datasets spanning eight imaging modalities and five vision-language models, al
    
[^133]: 无需引擎支持：将任意 PyTorch 模型转变为快速 LLM 推理

    No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference

    [https://arxiv.org/abs/2612.18018](https://arxiv.org/abs/2612.18018)

    InferGen 是一个模型无关的编译器和运行时，通过自动将 PyTorch 训练前向计算转换为增量执行并编译到 vLLM、SGLang 等现有推理引擎，使任意 PyTorch 模型无需专门引擎支持即可实现高效 LLM 推理。

    

    高效推理对于大语言模型（LLM）的开发和部署都至关重要。然而，现有推理引擎依赖于针对特定模型的实现，难以跟上快速演进的模型架构，导致许多模型即使拥有定义和训练好的权重，也无法获得高效的推理支持。这就催生了对“临时推理”的需求：即无需为每个模型开发专门的推理实现，就能按需运行高效推理。我们提出了 InferGen，一个实现模型无关临时推理的编译器和运行时。通过分析算子语义和依赖关系，InferGen 自动将用于训练的前向计算转换为增量执行，推导出状态管理语义，并将生成的程序编译到现有推理引擎上，包括 vLLM、SGLang 和 HuggingFace Transformers，以及一个独立的原生运行时。

    arXiv:2612.18018v1 Announce Type: cross  Abstract: Efficient inference is essential to both developing and deploying large language models (LLMs). However, existing inference engines rely on model-specific implementations that struggle to keep pace with rapidly evolving model architectures, leaving many models without efficient inference support even when their definitions and trained weights are available. This calls for ad hoc inference: the ability to run efficient inference on demand without developing a dedicated inference implementation for each model.   We present InferGen, a compiler and runtime for model-agnostic ad hoc inference. By analyzing operator semantics and dependencies, InferGen automatically transforms the forward computation used for training into incremental execution, derives state management semantics, and lowers the resulting program to existing inference engines including vLLM, SGLang, and HuggingFace Transformers, as well as a standalone native runtime. Infer
    
[^134]: 前沿语言模型的自我意识

    Self-Awareness in Frontier Language Models

    [https://arxiv.org/abs/2612.18003](https://arxiv.org/abs/2612.18003)

    本文提出了“自我意识指数”——一个无需参考答案、可扩展地衡量语言模型能否预测自身行为的评估框架，并通过对18个前沿模型的大规模评估，论证自我意识应成为与稳健性、泛化性并列的模型评估顶层维度。

    

    能够预测自身行为的模型可以帮助用户决定何时依赖它，也能帮助研究者监控其行为。以往的工作大多在少量单个任务上、使用固定数据集来研究模型的自我预测，这限制了所得结论的普遍性以及测量框架本身的通用性。我们认为，这种形式的自我意识应当成为模型评估的一个顶层维度，与稳健性、泛化能力等指标并列。为此，我们提出了自我意识指数，这是一个可扩展的框架，用于衡量模型对自身行为的预测与实际观察到的行为之间的一致性。该框架不需要参考答案，并且可以无缝推广到新的行为、任务和模型。我们使用覆盖六个通用任务领域的12个数据集，在五个行为类别上评估了18个前沿模型，测量其准确性、辨别力与特权性。评估揭示了三个核心模式。首先，模型通常会预测……（摘要在此处被截断）

    arXiv:2612.18003v1 Announce Type: cross  Abstract: A model that can predict its own behavior can help users decide when to rely on it and help researchers monitor its behavior. Prior work has studied self-prediction on a limited amount of individual tasks using fixed datasets, limiting the generality of any finding derived and of measurement framework itself. We argue that this form of self-awareness should be a top-level dimension of model evaluation, parallel to, for example, robustness and generalization. We introduce the Self-Awareness Index, a scalable framework that measures the alignment between a model's predictions and observed behavior. It requires no reference answers and can be seamlessly generalized to new behaviors, tasks, and models. We evaluate 18 frontier models on five behavioral categories using 12 datasets spanning six general task domains, measuring accuracy, discrimination, and privilege. Our evaluation reveals three core patterns. First, models often predict the 
    
[^135]: 回归逆向时间动力学：量化文本到图像生成模型中内在的文本条件越狱敏感性

    Back to Reverse-Time Dynamics: Quantifying Intrinsic Text-Conditioned Jailbreak Sensitivity in Text-to-Image Generative Models

    [https://arxiv.org/abs/2612.18001](https://arxiv.org/abs/2612.18001)

    该论文在统一的连续时间框架下提出局部越狱敏感性（LJS）指标，从分析角度量化了文本条件扰动在逆向时间生成动力学中传播时对越狱风险的内在一阶敏感性，并给出了LJS的双侧理论界限。

    

    尽管安全防护机制日益复杂，文本到图像（T2I）模型仍然容易受到越狱攻击。这种持续存在的脆弱性表明，越狱敏感性很可能与所有T2I模型共享的生成过程有着内在联系。现有研究主要集中在设计对抗性提示词和防护机制上，但生成过程在这种持续脆弱性中所扮演的角色仍未得到充分探索。在本工作中，我们从分析的角度研究文本条件扰动如何通过逆向时间生成动力学传播并影响越狱风险敏感性。我们将T2I模型置于统一的连续时间框架中进行形式化，并引入局部越狱敏感性（LJS）指标，该指标量化了可微的期望越狱风险代理函数对文本条件扰动的一阶敏感性。我们建立了LJS的双侧界限，确定了充分条件……（原文摘要此处截断）

    arXiv:2612.18001v1 Announce Type: cross  Abstract: Text-to-image (T2I) models remain vulnerable to jailbreak attacks despite increasingly sophisticated safeguards. This persistence suggests that jailbreak sensitivity is likely to be inherently tied to the generative process shared across T2I models. Existing studies mainly focus on designing adversarial prompts and safeguard mechanisms, but the role of the generative process in this persistent vulnerability remains underexplored. In this work, we investigate, from an analytical perspective, how text-conditioning perturbations propagate through reverse-time generative dynamics and influence jailbreak-risk sensitivity. We formulate T2I models within a unified continuous-time framework and introduce Local Jailbreak Sensitivity (LJS), which quantifies the first-order sensitivity of a differentiable surrogate for expected jailbreak risk to text-conditioning perturbations. We establish two-sided bounds on LJS, identifying sufficient conditio
    
[^136]: Logits不会说谎：简单监督快速校准推理模型

    Logits Don't Lie: Simple Supervision Rapidly Calibrates Reasoning Models

    [https://arxiv.org/abs/2612.18000](https://arxiv.org/abs/2612.18000)

    该论文提出测谎仪监督微调（LD-SFT），直接将下一token概率作为可微分的置信度信号对推理模型进行快速校准，在多个基准上比基于自然语言不确定性推理的RLCR方法取得更低的Brier分数。

    

    尽管大语言模型（LLM）的推理能力取得了巨大进步，但即使是高度精确的模型也可能给出自信却错误的答案，这使其在重大决策场景中变得不可靠。当前最先进的推理模型置信度校准方法，例如带校准奖励的强化学习（RLCR），通过训练LLM用自然语言对其自身的不确定性进行推理，并输出一个数值置信度分数。基于“用自然语言进行概率推理是一个代价高昂的学习目标”这一假设，我们转而将下一token概率作为置信度估计的直接、可微分的信号。我们提出了测谎仪监督微调，它利用分级答案从下一token概率中学习置信度读出。在使用Qwen3.5-2B模型，在BoolQ、LogiQA 2.0和HotpotQA-Modified基准上与RLCR进行对比评估时，LD-SFT始终获得更低的留出集Brier分数以及更优的…

    arXiv:2612.18000v1 Announce Type: new  Abstract: Despite great advances in the reasoning capabilities of large language models (LLMs), even highly accurate models can give confidently wrong answers, making them unreliable for consequential decision-making. State-of-the-art approaches to confidence calibration in reasoning models, such as reinforcement learning with calibration rewards (RLCR), train the LLM to reason about its own uncertainty in natural language and output a numerical confidence score. Hypothesizing that probabilistic reasoning in natural language is a costly learning target, we instead turn to next-token probabilities as a direct, differentiable signal for confidence estimation. We introduce lie-detector supervised fine-tuning (LD-SFT), which learns a confidence readout from next-token probabilities using graded answers. When evaluated against RLCR on BoolQ, LogiQA 2.0, and HotpotQA-Modified using Qwen3.5-2B, LD-SFT consistently yields lower held-out Brier scores and c
    
[^137]: 记忆的力量：半摊销参数优化中的记忆-计算权衡

    The Power of Memory: Memory-Computation Tradeoffs in Semi-Amortized Parametric Optimization

    [https://arxiv.org/abs/2612.17997](https://arxiv.org/abs/2612.17997)

    该论文系统刻画了半摊销参数优化中离线记忆与在线计算之间的权衡，证明了对强凸问题达到ε精度所需记忆的渐近紧界，并发现当在线预算超过某一相变点后仅需常数阶离线记忆即可满足精度要求。

    

    学习型决策系统通常利用离线信息来减少在线计算量，然而在固定在线计算预算下达到所需精度所需的记忆量仍缺乏充分理解。我们通过摊销参数优化来研究这一问题：利用先前求解过的实例在离线阶段学习一个预测器，为 $K$ 步在线投影梯度法提供热启动。我们同时考虑了最近邻（NN）预测器和任意预测器。对于紧致域上的光滑凸问题，我们刻画了由此产生的记忆-计算-精度权衡。对于强凸目标函数，我们建立了达到 $\varepsilon$ 精度所需记忆量的渐近紧界。在 $\beta$ 增长条件（$\beta > 2$）下，我们得到了近似匹配的界，并识别出在线预算中的一个相变点，超过该点后仅需常数阶的离线记忆即可满足规定的精度。我们的结果量化了……

    arXiv:2612.17997v1 Announce Type: new  Abstract: Learning-enabled decision systems often use offline information to reduce online computation, yet the memory required to achieve a desired accuracy under a fixed online budget remains poorly understood. We study this question through amortized parametric optimization, where previously solved instances are used to learn a predictor offline that warm-starts $K$ online projected-gradient steps. We consider both a nearest neighbor (NN) predictor and arbitrary predictors. For smooth convex problems over a compact domain, we characterize the resulting memory-computation-accuracy tradeoff. For strongly convex objectives, we establish asymptotically tight bounds on the memory required for $\varepsilon$-accuracy. Under a $\beta$-growth condition ($\beta > 2$), we obtain near-matching bounds and identify a phase transition in the online budget beyond which only constant-order offline memory is needed to meet the prescribed accuracy. Our results qu
    
[^138]: 基于表示的最优隐私学习与预测

    Optimal Private Learning and Prediction from Representations

    [https://arxiv.org/abs/2612.17990](https://arxiv.org/abs/2612.17990)

    该论文研究了在中心差分隐私与本地差分隐私双重预算下，哪些表示总结化能够保持最优预测精度，并界定了总结化所引入的最坏情况预测误差。

    

    我们研究了信息表示需要保留哪些内容才能实现最优的隐私预测，以及从隐私数据中学习预测器能够达到怎样的精度。对表示进行总结化可以降低样本需求，但可能会增加预测误差。现有工作缺乏在分离的训练与预测隐私预算下进行总结化与学习的尖锐误差界。我们考虑了带有固定公共编码器的有界标量回归问题，其中对完整训练记录采用纯中心差分隐私，对新输入采用纯本地差分隐私。我们在相同的本地隐私预算下，通过对输入随机化机制和解码器进行最小化，分别比较了使用原始表示与其确定性总结化表示时的最小期望平方误差。我们识别出了能够保持原始最小误差的总结化表示，并利用（此处原文被截断）的均方重构误差界定了总结化所带来的最坏情况预测误差。

    arXiv:2612.17990v1 Announce Type: new  Abstract: We study which information representations must retain for optimal private prediction and how accurately predictors can be learned from private data. Summarizing representations can reduce sample requirements but may increase prediction error. Existing work lacks sharp error bounds for summarization and learning under separate training and prediction privacy budgets. We consider bounded scalar regression with a fixed public encoder, pure central differential privacy for complete training records, and pure local differential privacy for new inputs. We compare minimum expected squared errors using the original representation and its deterministic summary. Each error is minimized over the input randomization mechanism and decoder under the same local privacy budget. We identify summaries that preserve the original minimum error. We bound the worst-case prediction error added by summarization using mean squared reconstruction error of the co
    
[^139]: 面向异构联邦LoRA的无探针结构保持安全聚合与双侧误差反馈

    Probe-Free Structure-Preserving Secure Aggregation with Dual-Sided Error Feedback for Heterogeneous Federated LoRA

    [https://arxiv.org/abs/2612.17976](https://arxiv.org/abs/2612.17976)

    该论文提出在单次安全聚合调用中，将静态冻结尾部的公共函数原点与正交切向聚合及双侧误差反馈相结合，解决了异构秩联邦LoRA中跨客户端双线性误差、交叉项残留、掉线中止和噪声放大等安全聚合难题。

    

    单次调用、固定宽度的加性安全聚合为异构秩联邦LoRA划定了可观测性边界：在不暴露客户端秩的情况下，哪些乘积空间更新可以被线性测量？被省略的方向何时能重新进入全局适配器？现有方法存在诸多问题：因子平均会引入双线性跨客户端误差，乘积前掩码会留下无法抵消的交叉项，两阶段草图在阶段间掉线时会中止，而斜向草图会通过伪逆放大低位噪声。我们提出了一种方法，在单次安全聚合调用中将静态冻结尾部的公共函数原点（CFODelta）与正交切向聚合及双侧误差反馈相结合。截断SVD对齐将子秩和等秩的法向残差限定在 $O(H^2\eta_{\mathrm{loc}}^2)$ 范围内，而超秩槽位则允许一阶法向更新。在引导阶段之后的常规轮次中，客户端以1.00倍的秩上传正交切向投影……（摘要原文在此处被截断）

    arXiv:2612.17976v1 Announce Type: cross  Abstract: Single-invocation, fixed-width additive secure aggregation (SecAgg) imposes an observability boundary on heterogeneous-rank federated LoRA: which product-space updates can be measured linearly without exposing client ranks, and when can omitted directions re-enter the global adapter? Factor averaging incurs bilinear cross-client errors, pre-product masking leaves non-canceling cross-terms, two-stage sketches abort under inter-stage dropout, and oblique sketches amplify low-bit noise via pseudoinverses. We propose \method{}, pairing a static frozen-tail Common Function Origin (\cfodelta{}) with orthonormal tangent aggregation and dual-sided error feedback in one SecAgg call. Truncated-SVD alignment bounds sub- and equal-rank normal residuals by $O(H^2\eta_{\mathrm{loc}}^2)$ while super-rank slots admit first-order normal innovation. On regular rounds after bootstrap, clients upload orthonormal tangent projections at $1.00\times$ the ran
    
[^140]: 一种基于条件扩散模型与自适应变换场的概率预测方法

    A Conditional Diffusion-based Model with Adaptive Transformation Fields for Probabilistic Forecasting

    [https://arxiv.org/abs/2612.17974](https://arxiv.org/abs/2612.17974)

    该论文提出自适应变换场（ATF），将输入依赖的变换嵌入条件扩散模型中，以显式建模空间场与时间轨迹概率预测中的跨维度依赖与高阶交互作用，并在ERA5天气预报和METR-LA交通预测基准上验证了其有效性。

    

    空间场与时间轨迹的概率预测不仅需要对边缘预测分布进行建模，还需要刻画预测结果之间的跨维度依赖关系。然而，现有的预测模型在跨维度组合信息方面往往缺乏灵活性，难以显式地刻画这些维度之间的交互作用。为了应对这一挑战，我们提出了自适应变换场，它将依赖于输入的变换集成到条件扩散模型中，用于概率预测。ATF支持对各个修正进行加性聚合，并通过残差变换实现组合式集成，从而能够表示高阶交互作用。所提出的框架通过两个真实世界的案例研究进行评估：ERA5数据集上的天气预报以及METR-LA数据集上的交通预测。基准测试结果表明，ATF（原文摘要在此处截断，后续内容缺失）

    arXiv:2612.17974v1 Announce Type: new  Abstract: Probabilistic forecasting of spatial fields and temporal trajectories requires modeling not only marginal predictive distributions but also the cross-dimensional dependence among outcomes. However, existing forecasting models often provide limited flexibility in combining information across these dimensions, making it difficult to explicitly characterize their interactions. To address this challenge, we propose Adaptive Transformation Fields (ATF), which integrates input-dependent transformations into conditional diffusion models for probabilistic forecasting. ATF supports additive aggregation of individual corrections and their compositional integration through residual transformations, enabling the representation of higher-order interactions. The proposed framework is evaluated through two real-world case studies: weather forecasting on the ERA5 dataset and traffic forecasting on the METR-LA dataset. Benchmark results show that ATF imp
    
[^141]: 区分潜层规划中的公开路径与私密路径

    Distinguishing Public and Private Routes in Latent Planning

    [https://arxiv.org/abs/2612.17960](https://arxiv.org/abs/2612.17960)

    该论文提出六格干预实验与四阶段因果有效性阶梯，用以区分语言模型潜层规划中经由生成中间 token 起作用的“公开路径”和在 token 固定后仍持续存在的“私密影响”，并发现在职业补全任务中规划节点的效应主要由生成的冠词所中介。

    

    对语言模型内部状态的干预可以通过改变一个中间 token（模型随后会读取该 token）来改变后续输出。因此，“未来 token 效应”并不能证明在中间 token 被固定之后，影响仍会在模型内部持续存在。我们引入了一个六格干预实验和四阶段因果有效性阶梯，以区分这种公开路径与在 token 控制下依然存续的私密影响。在职业补全任务中，Qwen3 4B-14B 里仅依据名词相关标准（不要求冠词效应）选出的规划节点，主要通过生成的冠词发挥作用：在以 a/an 为条件的策略下，冠词策略的改变再现了其对计划名词首 token 对数概率合并效应的 82-94%。Gemma 3 270M 中通过归因方法选出的特征集则提供了一个极端案例：冠词回放在 20/20 的保留提示上再现了干预所指向的首名词，而恢复基线冠词（原文此处截断）。

    arXiv:2612.17960v1 Announce Type: cross  Abstract: Interventions on a language model's internal state can change later output by changing an intermediate token that the model then reads. A future-token effect therefore does not establish that influence persists internally after the intermediate token is fixed. We introduce a six-cell intervention assay and a four-stage causal-validity ladder to distinguish this public route from private influence that survives token control. In occupation completion, planning nodes selected using noun-related criteria without requiring an article effect in Qwen3 4B-14B act predominantly through the generated article: under a policy conditioned on a/an, article-policy changes reproduce 82-94% of their pooled effect on the planned noun's first-token log probability. An attribution-selected feature set in Gemma 3 270M provides an extreme case: article replay reproduces the intervention's top noun on 20/20 held-out prompts, and restoring the baseline artic
    
[^142]: FragBART：基于SAFE的片段掩码去噪分子生成方法

    FragBART: fragment-masked denoising for molecular generation with SAFE

    [https://arxiv.org/abs/2612.17958](https://arxiv.org/abs/2612.17958)

    FragBART是首个基于SAFE字符串、以整个化学片段为掩码单元进行去噪预训练的编码器-解码器分子生成模型，相比仅解码器模型能显著减少训练分子的复现并显著提高生成分子的新颖性。

    

    用于分子生成的化学语言模型在很大程度上依赖于原子级别的字符串表示，而具备片段感知能力的模型则相对有限。在此，我们提出了FragBART，据我们所知，这是首个在序列片段嵌入字符串上进行预训练的编码器-解码器分子生成器，其以整个化学片段作为去噪目标的掩码单元。通过对涵盖25种损坏设置的75个模型的实验，我们表明无条件生成的效果关键取决于训练期间是否让模型接触到完全掩码的编码器输入：若缺乏这种暴露，原始的Fréchet ChemNet距离（FCD）会恶化15至84倍。在共享的评估协议下，与在相同数据上训练的SAFE仅解码器模型相比，FragBART再现的训练分子数量减少了61%，并多产生了21%的真正新颖分子，而经过多重比较校正后，原始FCD未检测到显著差异。（摘要在此处被截断）

    arXiv:2612.17958v1 Announce Type: cross  Abstract: Chemical language models for molecular generation have largely relied on atom-level string representations, while fragment-aware models remain comparatively limited. Here we introduce FragBART, to our knowledge the first encoder-decoder molecular generator pretrained on Sequential Attachment-based Fragment Embedding (SAFE) strings using whole chemical fragments as the masking unit of a denoising objective. Across 75 models spanning 25 corruption settings, we show that unconditional generation depends critically on exposing the model to fully masked encoder inputs during training: without this exposure, raw Frechet ChemNet Distance (FCD) is 15- to 84-fold worse. Under a shared evaluation protocol, FragBART reproduces 61% fewer training molecules and yields 21% more genuinely novel molecules than a SAFE decoder-only model trained on identical data, with no detectable difference in raw FCD after correction for multiple comparisons. Howeve
    
[^143]: 面向异构协变量迁移学习的基于锚点的因子对齐方法

    Anchor-Based Factor Alignment for Transfer Learning with Heterogeneous Covariates

    [https://arxiv.org/abs/2612.17949](https://arxiv.org/abs/2612.17949)

    该论文提出AFA-TL方法，利用载荷近似共享的锚点特征对齐多源异构数据集中主成分分析估计的因子，并结合深度ReLU网络学习共享非线性表示，从而在目标标签稀缺时实现有效的迁移学习。

    

    我们研究了多源因子模型下的迁移学习问题，其中高维协变量在不同数据集之间的维度和含义都可能存在差异。尽管潜在因子可能共享一个共同的坐标系，但它们分别估计得到的因子通常并不共享，这可能阻碍共享非线性表示的学习。我们提出了用于迁移学习的基于锚点的因子对齐方法。利用载荷在各数据集间近似共享的锚点特征，我们对主成分分析估计得到的因子进行对齐，同时纠正稀疏的载荷偏差。随后，我们使用深度ReLU网络从对齐后的源因子中学习共享的非线性表示，并将其与对齐后的目标因子相结合，以在目标标签稀缺的情况下预测响应变量。我们建立了相对于一个共同可逆变换的对齐误差的一致界

    arXiv:2612.17949v1 Announce Type: cross  Abstract: We study transfer learning under multi-source factor models in which high-dimensional covariates may differ in both dimension and meaning across datasets. Although the underlying factors may share a common coordinate system, their separately estimated counterparts generally do not, which can hinder the learning of a shared nonlinear representation. We propose \textbf{A}nchor-based \textbf{F}actor \textbf{A}lignment for \textbf{T}ransfer \textbf{L}earning (AFA-TL). Using anchor features whose loadings are approximately shared across datasets, we align factors estimated by principal component analysis while correcting sparse loading deviations. We then use deep ReLU networks to learn a shared nonlinear representation from the aligned source factors and combine it with the aligned target factors to predict responses when target labels are scarce. We establish uniform bounds on alignment error relative to a common invertible transformation
    
[^144]: 语义Lenia的时序动力学：从大语言模型的自回归衰老到经认证的正熵不变子系统

    Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Positive-Entropy Invariant Subsystems

    [https://arxiv.org/abs/2612.17946](https://arxiv.org/abs/2612.17946)

    该论文提出受Lenia细胞自动机启发的“语义Lenia”闭环单峰反馈调控机制，系统刻画了大语言模型长文本生成中的“自回归衰老”现象，并通过区间算术证明其3角色自主场子系统含有拓扑熵不低于ln 2的混沌马蹄不变结构。

    

    在大语言模型（LLM）长时程文本生成过程中，随着键值（KV）上下文的持续增长，解码动力学常常退化为重复生成。受Lenia（一种细胞自动机）启发，语义Lenia通过结合目标吸引与上限排斥的闭环单峰反馈来调控logits。我们分三个阶段研究其动力学。第一，在Llama-3.1-8B（FP16）与Llama-3.1-70B（4-bit NF4）上进行的最多800词元的单提示运行中，70B模型的归一化末端注意力熵出现下降，且两个模型均表现出间歇性的Fisher敏感性跌落（即“自回归衰老”）。排斥上限将长窗口4-gram重复延迟了3.0倍至5.5倍，并在6次seed-42对比实验中的3次降低了共同时域的中位统计惯性；而过度的排斥会引发交替行为，且后期重复依然存在。第二，在与KV缓存增长解耦的3角色自主场上，区间算术证明了一个混沌马蹄（拓扑熵≥ln 2），而移除排斥……（原文摘要在此处截断）

    arXiv:2612.17946v1 Announce Type: new  Abstract: During long-horizon LLM text generation with growing key-value (KV) contexts, decoding dynamics often degrade into repetition. Inspired by Lenia, Semantic Lenia steers logits via closed-loop unimodal feedback combining target attraction with an upper repulsive ceiling. We study its dynamics in three stages. First, in single-prompt runs up to 800 tokens on Llama-3.1-8B (FP16) and Llama-3.1-70B (4-bit NF4), normalized terminal attention entropy declined in 70B while both models showed intermittent Fisher sensitivity drops (autoregressive senescence). Repulsive ceilings delayed long-window 4-gram repetition by 3.0x-5.5x and lowered common-horizon median statistical inertia in 3/6 seed-42 comparisons, whereas excess repulsion caused alternation and late repeats persisted. Second, on a 3-role autonomous field decoupled from KV-cache growth, interval arithmetic certifies a chaotic horseshoe (topological entropy >= ln 2), whereas removing repul
    
[^145]: 行归一化何时能帮助谱梯度下降？——一个统计学视角

    When Does Row Normalization Help Spectral Gradient Descent? A Statistical Perspective

    [https://arxiv.org/abs/2612.17944](https://arxiv.org/abs/2612.17944)

    本文在含各向异性噪声与标签损坏的矩阵输入二分类模型中，刻画了梯度下降与谱梯度下降（含或不含行归一化）四种算法的隐式偏差，通过有效信噪比给出了良性过拟合与灾难性过拟合的充分条件，并揭示了行归一化何时能改善泛化性能。

    

    谱梯度下降（SpecGD）是Muon优化器的一种理想化版本，它能够促进谱平衡的参数更新。然而，其更新矩阵的行范数可能仍然高度不均，导致少数神经元主导整个更新过程。这促使研究者在极分解之后加入行归一化操作，但其统计后果尚不清楚。我们在一个包含矩阵值输入、各向异性噪声和标签损坏的二分类模型中，研究了行归一化对谱梯度下降的影响。通过对比梯度下降与谱梯度下降（分别带行归一化与不带行归一化），我们刻画了这四种算法的隐式偏差，并推导出有效信噪比，由此给出了良性过拟合与灾难性过拟合的充分条件。我们的结果表明，当信号与低方差列对齐时，谱归一化可以改善泛化性能，而行归一化则可能在某些情况下是有益的。

    arXiv:2612.17944v1 Announce Type: cross  Abstract: Spectral gradient descent (SpecGD), an idealized version of the Muon optimizer, promotes spectrally balanced updates. However, their row norms can remain highly unequal, allowing a few neurons to dominate the update. This has motivated the addition of row normalization after polar decomposition, whose statistical consequences remain poorly understood. We investigate the effect of row normalization on SpecGD in a binary classification model with matrix-valued inputs, anisotropic noise, and corrupted labels. Comparing gradient descent and spectral gradient descent, with and without row normalization, we characterize the implicit biases of all four algorithms and derive effective signal-to-noise ratios that yield sufficient conditions for benign and catastrophic overfitting. Our results show that spectral normalization can improve generalization when the signal aligns with low-variance columns, whereas row normalization can be beneficial 
    
[^146]: 实用规模瞬时量子多项式电路的锚定块吉布斯去噪方法

    Anchored Block Gibbs Denoising of Utility-Scale Instantaneous Quantum Polynomial Circuits

    [https://arxiv.org/abs/2612.17940](https://arxiv.org/abs/2612.17940)

    提出锚定块吉布斯（ABG）去噪这一免训练后处理方法，通过块分解玻尔兹曼分布投影、精确块内边缘化和闭式最小二乘去极化估计器，有效恢复含噪量子处理器上IQP电路采样的干净多量子比特样本。

    

    经典训练的瞬时量子多项式（IQP）量子电路玻恩机（QCBM）在训练阶段可以扩展到大规模量子比特数量，但在含噪量子处理器上，硬件噪声会损坏采样得到的比特串，而标准的期望值和读出噪声缓解方法无法有效恢复干净的多量子比特样本。本工作提出了锚定块吉布斯（ABG）去噪，这是一种免训练的后处理方法，它将含噪的量子处理单元（QPU）比特串投影到块分解的玻尔兹曼分布上，同时匹配经典可计算的IQP矩。对于块大小 $|b|$，通过精确的 $2^{|b|}$ 块内边缘化来加速马尔可夫链蒙特卡罗（MCMC）混合，同时采用闭式最小二乘去极化估计器（$\hat{\alpha}_{\mathrm{LS}}$）自适应地将代理分布锚定到经验QPU块边缘分布上。实验在 ibm_fez 上进行，量子比特规模从 25 扩展至 1……

    arXiv:2612.17940v1 Announce Type: cross  Abstract: Classically trained Instantaneous Quantum Polynomial (IQP) Quantum Circuit Born Machines (QCBMs) are scalable to large qubit counts during training, but hardware noise corrupts sampled bitstrings on noisy quantum processors, with standard expectation value and readout noise mitigators failing to effectively recover clean multi-qubit samples. This work introduces Anchored Block Gibbs (ABG) denoising, a training-free post-processing methodology that projects noisy Quantum Processing Unit (QPU) bitstrings onto a block factorized Boltzmann distribution while matching classically tractable IQP moments. For block size $|b|$, exact $2^{|b|}$ intra-block marginalization is performed to accelerate Markov Chain Monte Carlo (MCMC) mixing, while a closed-form least squares depolarizing estimator ($\hat{\alpha}_{\mathrm{LS}}$) adaptively anchors the surrogate to empirical QPU block marginals. Experiments were run on ibm_fez, scaling from $25$ to $1
    
[^147]: MinCPSD：基于最小对比在线策略自蒸馏将黑盒模型蒸馏进思考模型

    MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation

    [https://arxiv.org/abs/2612.17933](https://arxiv.org/abs/2612.17933)

    MinCPSD将黑盒教师转变为轨迹级诊断者，通过让学生教师阅读学生失败的推理链、定位推理出错点并给出简短且不泄露答案的指导，再以经安慰剂笔记校准的冻结学生副本作为自教师进行最小对比在线策略自蒸馏，从而把黑盒推理模型蒸馏进会思考的学生模型中。

    

    最强的推理模型以黑盒形式提供服务，既不暴露词元概率，也不暴露其思维链，因此对它们进行蒸馏通常意味着在学生模型自己并未生成的文本上进行微调。对于一个已经逐步思考的学生模型，离策略模仿会破坏其推理过程，而在线策略自蒸馏（OPSD）则以一个距离学生自身失败尝试较远的完整解答为条件。我们提出MinCPSD，它将黑盒教师转变为轨迹层面的诊断者。教师通过阅读学生失败的推理链，定位推理脱轨之处（对于计算错误，定位最早出错的步骤；对于方法错误，定位最早陷入死胡同方法的关键决策），并撰写几句不泄露答案的指导。一个以该指导为条件的学生模型冻结副本——通过与同一问题的安慰剂笔记进行校准以剥离由提示引起的偏移——作为……（摘要原文在此处截断）

    arXiv:2612.17933v1 Announce Type: cross  Abstract: The strongest reasoning models are served as black boxes that expose neither token probabilities nor their chains of thought, so distilling them usually means fine-tuning a student on text it did not generate. For a student that already thinks step by step, off-policy imitation disrupts its reasoning process, whereas on-policy self-distillation (OPSD) conditions on a full solution that lies far from the student's own failed attempt. We propose MinCPSD, which turns the black-box teacher into a trajectory-level diagnostician. Reading a failed student chain, the teacher locates where reasoning derails (the earliest wrong step for a calculation error, or the earliest commitment to a dead-end approach for an approach error) and writes a few sentences of non-spoiling guidance. A frozen copy of the student conditioned on this guidance, calibrated against a same-problem placebo note to strip prompt-induced shifts, serves as the self-teacher on
    
[^148]: 两阶段流形凝聚与再膨胀：预训练中涌现现象的几何学解释

    Two-Stage Manifold Condensation and Re-Expansion: A Geometric Account of Emergence in Pre-Training

    [https://arxiv.org/abs/2612.17911](https://arxiv.org/abs/2612.17911)

    该论文通过跟踪表示几何发现大语言模型预训练遵循两个普遍几何阶段——早期所有规模模型坍缩到共享低维凝聚基线，随后仅较大模型在深层经历由规模门控的再膨胀——从而为上下文学习等能力的涌现现象提供了几何学解释。

    

    大语言模型的预训练损失根据经验缩放定律随参数量和数据量平滑改善。然而，诸如上下文学习等下游能力往往表现出急剧的规模阈值，这引发了关于涌现究竟反映真正的内部结构重组还是仅仅是度量非线性的争论。我们跟踪了六个纯未去重的Pythia模型（参数量从7000万到69亿，跨越100倍范围）的表示几何，并在独立的预训练家族AI2 OLMo-1B（训练至3.05万亿Dolma词元）上复现了我们的分析。我们证明预训练通过两个普遍的几何阶段展开：一个自上而下的早期凝聚波，其中所有规模的模型坍缩到一个共享的低维基线，随后是一个由规模门控的后期层再膨胀。小模型在凝聚基线上保持冻结，从未获得3样本上下文学习能力，而更大的模型则在紧密的线（摘要在此处截断）

    arXiv:2612.17911v1 Announce Type: new  Abstract: Pre-training loss in large language models improves smoothly with parameter count and data according to empirical scaling laws. However, downstream capabilities such as in-context learning often exhibit sharp scale thresholds, fueling debate over whether emergence reflects genuine internal restructuring or merely metric nonlinearity. We track representation geometry across six pure non-deduped Pythia models spanning a 100-fold parameter range from 70M to 6.9B and replicate our analysis on an independent pre-training family, AI2 OLMo-1B trained to 3.05 trillion Dolma tokens. We show that pre-training unfolds through two universal geometric stages: a top-down early condensation wave in which all scales collapse into a shared low-dimensional floor, followed by a scale-gated late-layer re-expansion. Small models remain frozen at the condensation floor and never acquire 3-shot in-context learning, whereas larger models re-expand in tight line
    
[^149]: 流形再结晶：大语言模型中的相变、几何屏障与能力存续

    Manifold Recrystallization: Phase Transitions, Geometric Barriers, and Capability Survival in Large Language Models

    [https://arxiv.org/abs/2612.17909](https://arxiv.org/abs/2612.17909)

    该研究发现大语言模型在监督微调中会经历“流形再结晶”相变——深层表示在临界点突然旋转41°至61°进入新压缩子空间，能力存续由子空间重叠度决定：旋转小于58°保留数学推理但损害安全性，超过60°则推理能力发生不可逆崩溃。

    

    大语言模型在预训练阶段获得了广泛的推理、知识和安全能力，并通常通过监督微调进行适配。然而，在目标损失平滑下降的表象之下，干净的离策略微调往往会触发安全或数学推理能力的突然且不可逆的下降，即使继续训练50,000个样本后该退化依然持续存在。我们在参数量从0.5B到8B的Qwen2.5、Phi-3.5和Llama-3.1模型上、在恒定学习率条件下证明，微调会经历一种“流形再结晶”过程：深层表示最初保持亚稳态，随后在 $N^* \propto \eta^{-0.5}$ 处局部内在维度达到临界波动峰值，并突然旋转41°至61°进入一个新压缩的子空间。原有能力的存续可由子空间重叠度 $\cos^2\theta$ 来刻画：低于58°的旋转在保持GSM8K数学推理准确率的同时侵蚀安全能力，而超过60°的旋转则导致推理能力崩溃，且低秩LoRA微调……

    arXiv:2612.17909v1 Announce Type: cross  Abstract: Large language models acquire broad reasoning, knowledge, and safety capabilities during pre-training and are routinely adapted via supervised fine-tuning. However, beneath smoothly decreasing target loss, clean off-policy fine-tuning often triggers abrupt, irreversible drops in safety or math reasoning that persist even after 50,000 samples. Across Qwen2.5, Phi-3.5, and Llama-3.1 from 0.5B to 8B parameters under constant learning rates, we show that fine-tuning undergoes Manifold Recrystallization. Late-layer representations remain metastable initially, hit a critical fluctuation peak in local intrinsic dimension at $N^* \propto \eta^{-0.5}$, and abruptly rotate by $41^\circ$ to $61^\circ$ into a newly compressed subspace. Prior capability survival tracks subspace overlap $\cos^2\theta$: rotations below $58^\circ$ preserve GSM8K accuracy while eroding safety, whereas rotations beyond $60^\circ$ collapse reasoning, and low-rank LoRA su
    
[^150]: SPIFFY-MCMC：基于保真度层与速度分区的马尔可夫链蒙特卡洛快速推断方法

    SPIFFY-MCMC: Speed-Partitioned InFerence with Fidelity laYers for MCMC

    [https://arxiv.org/abs/2612.17898](https://arxiv.org/abs/2612.17898)

    SPIFFY-MCMC将多保真度近似与快-慢参数分区相结合，同时利用两种资源优势加速MCMC推断，在高斯过程回归、宇宙学和地震学任务中均优于单一方法。

    

    马尔可夫链蒙特卡洛（MCMC）方法被广泛用于在直接解析求解不可行时从复杂概率分布中抽取样本。多保真度MCMC方法通过利用廉价的低保真度近似更快地探索样本空间，从而加速推断。快-慢方法则通过将变量划分为慢集合和快集合来加速推断，利用了快参数更新计算成本更低这一特性。我们将保真度层级和快-慢参数同时视为可利用的资源，提出了SPIFFY-MCMC，从而兼得两者之长：它既继承了多保真度近似带来的混合增益，又利用了无需正向模型的冗余参数所具有的低边际成本。实验结果表明，在高斯过程回归以及宇宙学和地震学这两个不同的科学领域中，SPIFFY-MCMC均优于上述两种方法。

    arXiv:2612.17898v1 Announce Type: new  Abstract: Markov chain Monte Carlo (MCMC) methods are widely used to draw samples from complex probability distributions when direct analytical solutions are infeasible. Multi-fidelity MCMC methods accelerate inference by exploiting cheap, low fidelity approximations to more quickly explore the sample space. Fast-slow methods accelerate inference by partitioning variables into slow and fast sets, exploiting the fact that updates to the fast parameters are computationally faster. Treating both fidelity levels and fast-slow parameters as exploitable resources, we introduce SPIFFY-MCMC, which gets the best of both worlds: It inherits the mixing gains of multi-fidelity approximation while also exploiting the low marginal cost of forward-model-free nuisance parameters. Experimental results show that SPIFFY-MCMC outperforms both of these approaches across Gaussian process regression and two different scientific domains: cosmology and seismology. We also
    
[^151]: 基于约束潜空间编辑的人口属性保持人脸模糊化

    Demographic-Preserving Face Obfuscation via Constrained Latent Editing

    [https://arxiv.org/abs/2612.17895](https://arxiv.org/abs/2612.17895)

    提出一种约束潜空间编辑框架，通过将身份改变编辑投影到人口属性方向的零空间，在人脸模糊化降低再识别风险的同时保持种族、性别等人口属性不变。

    

    人脸模糊化旨在降低生物特征再识别风险，同时保留下游应用的实用性。现有方法通常将人口属性视为软性的实用性目标而非显式约束，导致种族或性别等属性发生漂移。我们提出了人口属性保持人脸模糊化，这是一个约束性潜空间编辑框架。在将人脸反演到预训练生成器的潜空间后，我们将候选的身份改变编辑投影到学习到的线性属性方向的零空间中。严格投影的更新能够保持指定的线性潜空间分数；生成图像中的人口属性预测一致性则通过实验进行评估。一个可选的垂直推动不受零空间约束，单独进行报告。我们使用ArcFace、Face++和Amazon Rekognition，在基于RFW构建的平衡开发集以及经身份重叠筛选的外部BFW数据集上进行评估，并与DeepPrivacy2进行比较。

    arXiv:2612.17895v1 Announce Type: cross  Abstract: Face obfuscation aims to reduce biometric re-identification risk while retaining utility for downstream use. Existing methods typically treat demographic attributes as soft utility goals rather than explicit constraints, allowing attributes such as race or gender to drift. We present Demographic-Preserving Face Obfuscation, a constrained latent-editing framework. After inverting a face into the latent space of a pretrained generator, we project candidate identity-changing edits into the nullspace of learned linear attribute directions. Strictly projected updates preserve specified linear latent scores; demographic prediction agreement in generated images is evaluated empirically. An optional vertical push is not nullspace-constrained and is reported separately. We evaluate a balanced RFW-derived development set and an identity-overlap-screened external BFW set using ArcFace, Face++, and Amazon Rekognition, and compare with DeepPrivacy2
    
[^152]: FAU CAAI 参加 FathomNetCLEF 2026：多架构集成与分布感知的测试时增强

    FAU CAAI at FathomNetCLEF 2026: Multi-Architecture Ensembling with Distribution-Aware Test-Time Augmentation

    [https://arxiv.org/abs/2612.17893](https://arxiv.org/abs/2612.17893)

    针对深海图像目标检测中训练与测试分布偏移的问题，通过外部数据挖掘扩充训练集、引入零样本预训练模型集成以及分布感知的多尺度测试时增强三项策略，最终在该挑战赛中取得第二名。

    

    我们介绍了参加 FathomNetCLEF 2026 挑战赛的方案：在正样本-未标注监督下对深海图像进行目标检测，且训练与测试数据存在显著的分布偏移。在为期5周的冲刺中，我们确定了三个有效的提升策略：（i）利用外部 FathomNet 数据挖掘扩充包含6,463张图像的训练集（相比基线提升 +0.153 mAP@[.5:.95]）；（ii）从 FathomNet 的 HuggingFace 平台引入 MBARI VARS 预训练的 YOLO 模型作为零样本集成成员（总体提升 +0.032）；（iii）在测试集原生双峰分辨率下进行多尺度测试时增强（TTA）（提升 +0.004）。第三个策略源于对 coco_url 字段的分析：训练图像仅来自 Schmidt Ocean Institute 和 NOAA 的科考航次，而测试图像全部是 720x486 和 1920x1080 分辨率的 MBARI VARS 帧图像。通过 Soft-NMS（σ=0.7）对21个预测流进行集成，最终在公开排行榜上取得 0.3035 mAP，在私有排行榜上取得 0.2964，排名第二。

    arXiv:2612.17893v1 Announce Type: cross  Abstract: We describe our entry to the FathomNetCLEF 2026 challenge: object detection in deep-sea imagery under positive-unlabeled (PU) supervision with a substantial train/test distribution shift. In a 5-week sprint we identify three positive levers: (i) supplementing the 6,463-image train set with external FathomNet mining (+0.153 mAP@[.5:.95] over baseline), (ii) adding MBARI VARS-pretrained YOLO models from FathomNet's HuggingFace hub as zero-shot ensemble members (+0.032 aggregate), and (iii) multi-scale test-time augmentation (TTA) at the test set's native bimodal resolutions (+0.004). The third lever follows from parsing coco_url fields: training images come only from Schmidt Ocean Institute and NOAA cruises, while test images are exclusively MBARI VARS framegrabs at 720x486 and 1920x1080. Soft-NMS ensembling ($\sigma$=0.7) over 21 prediction streams scores 0.3035 mAP on the public leaderboard and 0.2964 on the private one, ranking 2nd of
    
[^153]: HARVEST：利用已验证经验的类比救援实现语言智能体自训练

    HARVEST: Harnessing Analogical Rescue from Verified Experience for Self-Training Language Agents

    [https://arxiv.org/abs/2612.17878](https://arxiv.org/abs/2612.17878)

    HARVEST是一个自训练框架，当语言智能体在某些问题上失败时，通过类比其在其他问题上的已验证轨迹中的相似情况逐步引导智能体，从而为失败问题生成可验证的轨迹用于自训练。

    

    自训练通过在语言智能体自身的轨迹上进行微调来提升其能力。智能体无法解决的问题无法为自训练提供已验证的轨迹。现有方法通过从智能体失败轨迹中提取的额外引导来获得这些问题的已验证轨迹。然而，从失败轨迹中提取引导面临两个挑战：轨迹在哪里失败，以及如何纠正它。我们提出了HARVEST，这是一个自训练框架，通过类比智能体在其他问题上的已验证轨迹中的相似情况，来引导智能体解决每个失败的问题。在每次迭代中，智能体首先在没有引导的情况下尝试未解决的训练问题。对于仍然失败的问题，HARVEST执行类比救援：在每一步，它根据问题与之前（内容截断）的相似性，从其他问题的已验证轨迹中检索动作来引导智能体。

    arXiv:2612.17878v1 Announce Type: cross  Abstract: Self-training improves a language agent by fine-tuning it on its own trajectories. Questions that the agent fails to solve provide no verified trajectories for self-training. Existing methods obtain verified trajectories for these questions through additional guidance derived from the agent's failed trajectories. However, deriving guidance from failed trajectories faces two challenges: where a trajectory fails and how to correct it. We introduce HARVEST, a self-training framework that guides the agent on each failed question by analogy to similar situations in its verified trajectories on other questions. In each iteration, the agent first attempts the unsolved training questions without guidance. For the questions that it still fails, HARVEST performs analogical rescue: at every step, it guides the agent with actions retrieved from its verified trajectories on other questions, according to the similarity of the question, the previous 
    
[^154]: 4比特量化在哪里破坏了视觉语言模型的安全性？

    Where Does 4-Bit Quantization Break the Safety of Vision-Language Models?

    [https://arxiv.org/abs/2612.17862](https://arxiv.org/abs/2612.17862)

    该论文首次系统揭示了4比特量化对视觉语言模型安全性的破坏主要源于语言主干而非视觉编码器，量化后不安全响应率最高上升4.8个百分点，且安全判定波动远超随机重跑基线。

    

    视觉语言模型（VLM）为了满足内存限制，通常以4比特权重的形式进行部署，但其安全性往往只在未量化的16比特模型上进行评估。我们研究了4比特量化是否会损害视觉表示或语言主干的拒绝机制，并识别出哪些多模态输入最容易失效。在四个VLM和两个安全基准上的实验表明，训练后4比特量化方法（FP4、NF4、AWQ和GPTQ）显著提高了不安全响应率，增幅最高达4.8个百分点。此外，净安全变化掩盖了严重的底层判定波动，其翻转单个结果的频率是随机基线重跑的数倍。组件级实验显示，安全损失主要局限于语言主干，而在大多数模型中量化视觉编码器对安全性几乎没有影响。沿提示词进行的激活补丁分析在Qwen和InternVL等模型中证实了这一结论。

    arXiv:2612.17862v1 Announce Type: cross  Abstract: Vision-language models (VLMs) are widely deployed with 4-bit weights to satisfy memory constraints, but their safety is typically evaluated on unquantized 16-bit models. We investigate whether 4-bit quantization degrades visual representations or the language backbone's refusal mechanisms, and identify which multimodal inputs are most susceptible to failure. Across four VLMs and two safety benchmarks, post-training 4-bit methods (FP4, NF4, AWQ, and GPTQ) significantly increase unsafe response rates by up to 4.8 percentage points. Moreover, net safety changes obscure severe underlying verdict churn, flipping individual outcomes several times more often than stochastic baseline reruns. Component-level experiments show that safety loss is predominantly localized to the language backbone, while quantizing the vision encoder leaves safety largely unchanged in most models. Activation patching along the prompt agrees with this in Qwen and Int
    
[^155]: 临床前药物发现中的深度学习与因果推断：从预测到因果证据

    Deep Learning and Causal Inference in Preclinical Drug Discovery: From Prediction to Causal Evidence

    [https://arxiv.org/abs/2612.17861](https://arxiv.org/abs/2612.17861)

    本综述将因果推断概念引入临床前药物发现中的深度学习应用，提出“估计量优先”框架，强调预测性能不等于因果证据，为从预测走向因果证据提供了系统的方法论指导。

    

    引言：深度学习在临床前研究中的应用日益增多，然而预测表型、预测扰动响应、估计干预效应以及识别生物机制是各不相同的科学任务。涵盖领域：本批判性叙述性综述介绍了因果推断的概念，并考察了深度学习、因果表征、单细胞扰动实验、剂量-反应建模以及生物知识图谱。通过对八项研究的说明性目的性评估以及方法学基准，本文提出了一种“估计量优先”框架，将科学问题、实验设计、识别假设、模型比较与验证联系起来。该证据样本并非系统性文献检索，也不是经过验证的评分工具。专家意见：深度学习可以支持跨生物背景的非线性建模与预测，但预测性能并不能确立因果证据（原文摘要至此截断）。

    arXiv:2612.17861v1 Announce Type: cross  Abstract: Introduction: Deep learning is increasingly used in preclinical research, yet predicting a phenotype, forecasting a perturbation response, estimating an intervention effect, and identifying a biological mechanism are distinct scientific tasks.   Areas covered: This critical narrative review introduces causal inference concepts and examines deep learning, causal representations, single-cell perturbation experiments, dose-response modeling, and biological knowledge graphs. An illustrative purposive assessment of eight studies and methodological benchmarks informs an estimand-first framework linking scientific questions, experimental design, identification assumptions, model comparisons, and validation. The evidence sample is not a systematic literature search or a validated scoring instrument.   Expert opinion: Deep learning can support nonlinear modeling and prediction across biological contexts, but predictive performance does not esta
    
[^156]: CHARMED：协调执行框架与智能体检索以实现药物推荐

    CHARMED: Coordinating Harnesses and Agentic Retrieval for Medication Recommendation

    [https://arxiv.org/abs/2612.17860](https://arxiv.org/abs/2612.17860)

    CHARMED是一个基于EHR的药物推荐流水线，通过将小语言模型规划与确定性执行控制相结合，将Qwen3-1.7B的候选召回率从0.9105提升至0.9565并完全消除无效动作终止，同时表明强执行框架在平衡召回率与最终选择性能方面优于压缩策略。

    

    基于小型语言模型的智能体药物推荐需要系统层面的支持，以可靠地执行动作并有效利用证据。我们开发了CHARMED，这是一个基于电子健康记录（EHR）的流水线，将小模型的规划与选择能力同确定性执行控制和候选压缩相结合。在MIMIC-IV数据集上，强执行框架将Qwen3-1.7B的候选召回率从0.9105提升至0.9565，并将无效动作导致的终止次数从243次降至零。在检索环节，直接恢复策略优于重试和重复阻断策略。强执行框架相比最小执行框架还能提升最终药物选择的F1分数。Top-30压缩将选择器的平均输入长度减少了63.0%，但使候选召回率从0.9565降至0.8042。确定性规划在压缩前具有更低的延迟和最高的候选召回率，但这一优势在压缩后无法保持，也无法带来最高的最终F1分数。在使用来自强执行框架规划器的固定证据时……（摘要原文在此处截断）

    arXiv:2612.17860v1 Announce Type: cross  Abstract: Agentic medication recommendation with small language models requires system support to execute actions reliably and use evidence effectively. We develop CHARMED, an EHR-based pipeline combining small-model planning and selection with deterministic execution control and candidate compression. On MIMIC-IV, the strong harness raises Qwen3-1.7B candidate recall from 0.9105 to 0.9565 and reduces invalid-action terminations from 243 to zero. Direct recovery outperforms retries and duplicate blocking in retrieval. The strong harness also improves final medication-selection F1 over the minimal harness. Top-30 compression reduces mean selector input length by 63.0% but lowers candidate recall from 0.9565 to 0.8042. Deterministic planning offers lower latency and the highest candidate recall before compression, yet this advantage does not persist after compression or yield the highest final F1. With fixed evidence from the strong-harness planne
    
[^157]: 面向RFdiffusion的分组几何引导

    Group-wise Geometric Guidance for RFdiffusion

    [https://arxiv.org/abs/2612.17854](https://arxiv.org/abs/2612.17854)

    该论文提出了一种推理时的分组几何引导方法，使多个同源受体能在无需重训练和额外去噪调用的情况下共同引导单条RFdiffusion轨迹，从而高效设计出可同时结合多个同源受体的单一结合蛋白序列。

    

    为某一个受体设计的结合蛋白可能会与它的近缘同源蛋白发生冲突。我们提出了分组几何引导，这是一种推理时方法，可以让多个受体在不重新训练的情况下共同引导一条RFdiffusion轨迹。其中一个母受体对网络进行条件化，而对齐后的多个受体计算的平滑最大值则将主链更新引导向相容性最差的表面。增加一个受体不需要额外的去噪器调用。在移位目标的对照实验中，平滑最大值在全部四个匹配种子中都降低了辅助损失，而取平均的方法仅在四个种子中的一个中实现这一点。在使用BIN1、BIN2和BIN3的匹配运行中，最差辅助损失下降了26.1%，而母受体损失仅上升0.18621。随后，我们在九组BAR结构域同源蛋白的每一组中评估了一条共享序列。AlphaFold3预测在37个目标状态中的34个（91.9%）满足了全部三项置信度标准。在七个组中，单一序列在所有测试的同源蛋白上都满足了这些标准。

    arXiv:2612.17854v1 Announce Type: new  Abstract: A binder designed for one receptor can clash with a close homolog. We introduce group-wise geometric guidance, an inference-time method that lets several receptors steer a single RFdiffusion trajectory without retraining. One parent receptor conditions the network, and a smooth maximum over aligned receptors directs backbone updates toward the least compatible surfaces. Adding a receptor requires no additional denoiser call. In a shifted-target control, the smooth maximum lowered auxiliary loss in all four matched seeds, compared with one of four for averaging. In a matched run with BIN1, BIN2 and BIN3, worst auxiliary loss fell by 26.1% while parent loss rose by 0.18621. We then evaluated one shared sequence in each of nine groups of BAR-domain homologs. AlphaFold3 predictions met all three confidence criteria for 34 of 37 target states (91.9%). In seven groups, a single sequence met the criteria across every homolog tested.
    
[^158]: 使用BERT和传统机器学习方法实现可解释的孟加拉语假新闻分类

    Interpretable Bangla Fake News Classification Using BERT and Traditional Machine Learning Approaches

    [https://arxiv.org/abs/2612.17852](https://arxiv.org/abs/2612.17852)

    本研究提出一种基于BERT并结合LIME可解释性分析的孟加拉语假新闻分类系统，通过分层K折交叉验证达到98.45%的准确率，显著优于传统机器学习方法中表现最好的随机森林（86.83%）。

    

    假新闻是一种不准确或具有误导性的内容，通常出于损害个人或组织声誉的目的而发布。近来，假新闻在在线论坛以及Facebook、Reddit、Twitter等社交媒体平台上显著增长。由于其虚假陈述，人们常常被假新闻误导，这在现实世界中造成了严重后果。因此，假新闻识别领域的研究日益受到关注。尽管大多数假新闻识别研究针对英语，但针对孟加拉语的研究却很少。在我们的研究中，我们提出了一种基于BERT的系统，该系统使用分层K折交叉验证，可以达到98.45%的测试准确率，而在所有传统机器学习模型中，只有随机森林能达到86.83%的准确率。此外，我们还使用局部可解释模型无关解释（LIME）方法来提供模型的可解释性说明。

    arXiv:2612.17852v1 Announce Type: new  Abstract: Fake news is a type of content that is inaccurate or misleading and it is usually published with the intention of damaging a person or organization's reputation. It has recently grown significantly in the online forum and on social media platforms like Facebook, Reddit, Twitter etc. Because of its falsified statements, people are often persuaded by false news, which has serious consequences in the real world. As a result, there is a growing interest in the field of fake news identification. Even though the majority of fake news identification studies are for English language, just few of them are for Bangla language. In our study, we propose a BERT-based system that uses stratified K-fold cross validation that can achieve 98.45% test accuracy, whereas only the Random Forest can achieve 86.83% accuracy among all the traditional machine learning models. Furthermore, we used Local Interpretable Model-Agnostic Explanations to provide explain
    
[^159]: ReCaP：可恢复的代码即策略与按需LLM恢复

    ReCaP: Resumable Code as Policy with On-Demand LLM Recovery

    [https://arxiv.org/abs/2612.17848](https://arxiv.org/abs/2612.17848)

    ReCaP提出了一种混合控制架构，通过零token编码监视器执行编译代码，仅在故障发生时按需调用LLM恢复智能体，使推理成本从随任务重复线性增长转变为随环境故障动态扩展。

    

    当前的机器人操作范式存在一个根本性的扩展瓶颈：将大型语言模型（LLM）直接嵌入控制回路虽然提供了强大的故障恢复能力，但使推理成本与常规步骤和任务重复次数呈线性增长；而编译式的“代码即策略”（CaP）虽然消除了运行时推理开销，却在遭遇回合中途的意外扰动时表现脆弱。我们提出了ReCaP（可恢复代码即策略），这是一种混合控制架构，从根本上改变了智能体机器人控制的扩展规律，将运行时推理从随任务重复次数线性增长转变为随环境的故障动态进行扩展。ReCaP在零token的编码监视器（CaM）下执行编译后的CaP，仅当故障威胁到任务执行时才召唤按需的LLM恢复智能体。可靠且无需修改代码的恢复由三种互补机制实现：（i）ReCaP编码标准（RCS），它扩展……

    arXiv:2612.17848v1 Announce Type: cross  Abstract: Current paradigms for robotic manipulation impose a fundamental scaling bottleneck: embedding large language models (LLMs) directly in the control loop provides strong fault resilience, yet ties inference cost linearly to routine steps and task repetitions, whereas compiled Code-as-Policy (CaP) eliminates runtime inference overhead at the cost of fragility under unexpected mid-episode disturbances. We present ReCaP (Resumable Code as Policy), a hybrid control architecture that fundamentally changes the scaling law of agentic robot control, shifting runtime inference from growing linearly with task repetitions to scaling with the fault dynamics of the environment. ReCaP executes compiled CaP under a zero-token coded monitor (CaM) and summons an on-demand LLM recovery agent only when an upset threatens execution. Reliable, code-edit-free recovery is enabled by three complementary mechanisms: (i) the ReCaP Coding Standard (RCS), which ext
    
[^160]: ET$^5$：基于测试时训练的视觉Transformer线性化高效初始化方法

    ET$^5$: Efficient Initialization for Linearizing Vision Transformers with Test-Time Training

    [https://arxiv.org/abs/2612.17844](https://arxiv.org/abs/2612.17844)

    提出ET$^5$初始化方法，通过将TTT层更新后的输出对齐到预训练softmax注意力，使线性化的视觉Transformer无需端到端微调即可在ImageNet-1K和图像生成任务上逼近教师模型性能。

    

    将预训练的视觉Transformer转换为测试时训练（TTT）模型可以复用预训练权重，但随机初始化的TTT参数需要大量的微调。TTT层的初始化决定了其内部模型如何适应每个输入序列，我们证明了Swish门控线性单元内部模型的某些初始化方式会限制这种适应能力。我们提出ET$^5$，它使每个TTT层更新后的输出与预训练的softmax注意力相匹配。ET$^5$通过内部更新进行微分，并在缓存的教师模型激活值上独立拟合各层。在无需端到端微调的情况下，采用邻域注意力的转换后DeiT模型在ImageNet-1K上与其教师模型的性能差距保持在1个百分点以内。在Stable Diffusion 3.5上，ET$^5$仅需2.3个H100 GPU小时即可恢复教师模型的DPG-Bench分数，并且经过800步低秩适应（LoRA）微调后超越了完全微调的模型。

    arXiv:2612.17844v1 Announce Type: cross  Abstract: Converting pretrained Vision Transformers to Test-Time Training (TTT) models allows the pretrained weights to be reused, but the randomly initialized TTT parameters require substantial fine-tuning. The initialization of a TTT layer determines how its inner model adapts to each input sequence, and we show that certain initializations of a Swish-gated linear unit (SwiGLU) inner model restrict this adaptation. We introduce ET$^5$, which matches the post-update output of each TTT layer to the pretrained softmax attention. ET$^5$ differentiates through the inner update and fits layers independently on cached teacher activations. Without end-to-end fine-tuning, converted DeiT models with neighborhood attention stay within one percentage point of their teachers on ImageNet-1K. On Stable Diffusion 3.5, ET$^5$ recovers the teacher's DPG-Bench score in 2.3 H100 GPU-hours, and with 800 low-rank adaptation (LoRA) steps it surpasses the fully fine-
    
[^161]: 湍流介质中传播的结构光的条件分类

    Conditional Classification of Structured Light Propagating in Turbulent Media

    [https://arxiv.org/abs/2612.17837](https://arxiv.org/abs/2612.17837)

    该论文提出利用与信号经历相同湍流实现的导频光束对基于强度的神经分类器进行条件化，无需显式信道估计或波前校正，即可将强湍流下结构光的分类准确率从约50%大幅提升至94–99%。

    

    大气或水下介质中的光学湍流会扭曲结构光束的强度分布，在强湍流条件下严重降低其分类性能。我们提出一种方法，利用与未知信号经历相同湍流实现的已知导频光束，对基于强度的神经分类器进行条件化。接收到的导频模式提供了关于信号所经历的折射率涨落的特定实现信息，使得无需显式信道估计或波前校正即可实现准确分类。在涵盖十种神经网络架构的数值仿真中，通过信道拼接方式，以四个穿过相同湍流实现的导频进行条件化，可将强湍流下的分类准确率从48–54%提升至94–99%（采用全局条件化方式可达75–84%）。消融实验证实，这一性能提升源于特定实现信息，而非网络规模的增加。

    arXiv:2612.17837v1 Announce Type: cross  Abstract: Optical turbulence in atmospheric or underwater media distorts the intensity patterns of structured optical beams, severely degrading their classification under strong turbulence. We propose conditioning an intensity-based neural classifier on known pilot beams that propagate through the same turbulence realization as the unknown signal. The received pilot patterns provide realization-specific information about the refractive-index fluctuations experienced by the signal, enabling accurate classification without explicit channel estimation or wavefront correction. In numerical simulations across ten neural-network architectures, conditioning on four pilots traversing the same turbulence realization increases strong-turbulence accuracy from 48--54% to 94--99% via channel concatenation (and 75--84% via global conditioning). Ablation experiments confirm that this gain stems from realization-specific information rather than increased networ
    
[^162]: FourKoopNet：利用Koopman演化学习可复用的天气动力学表征

    FourKoopNet: Learning Reusable Representations of Weather Dynamics with Koopman Evolution

    [https://arxiv.org/abs/2612.17825](https://arxiv.org/abs/2612.17825)

    FourKoopNet通过在FourCastNet基础上引入基于Koopman理论的编码器-演化层-解码器结构，将局地天气趋势编码为潜在向量并线性推进，实现了未来48小时内任意时刻的预报，且只需重新训练解码器即可复用于长达44天的中长期预报。

    

    深度学习天气模型通常只在单一固定预报时效上进行训练，而真实大气是连续变化的。模型所学到的天气趋势也仅仅保留在其权重中，缺乏将其编码到潜在空间的机制，这使得模型既难以在其他预报时效上复用，也难以迁移到其他天气相关任务中。我们提出了FourKoopNet，一个能够预报未来48小时内任意时刻的模型。我们基于Koopman理论对现有模型FourCastNet进行了扩展——根据该理论，非线性系统在其状态的合适特征空间中是线性演化的。对于每个区域，编码器将局地天气趋势存储在一个潜在向量中，Koopman演化层将该潜在向量在时间上向前推进，解码器再将其转化为预报结果。我们在间隔6小时的天气数据上训练模型，并在中间的整点时刻进行测试。随后，我们仅重新训练解码器，即可实现最长44天 ahead 的预报……

    arXiv:2612.17825v1 Announce Type: new  Abstract: Deep learning weather models are usually trained to forecast at one fixed lead time, while the real atmosphere changes continuously. The learned weather trend also remains in their weights, with no mechanisms to encode it in latent space, making it hard to reuse both at other lead times and for other weather-related tasks. We present FourKoopNet, a model that can forecast any moment within the next $48\,\text{hours}$. We extend an existing model, FourCastNet, with a layer based on Koopman theory, according to which a nonlinear system evolves linearly in a space of suitable features of its state. For each area, the encoder stores the local weather trend in a latent vector, the Koopman evolution layer moves this latent forward in time, and the decoder turns it into forecasts. We train the model on weather data $6\,\text{hours}$ apart, and test it at the hours in between. We then retrain only the decoder to forecast up to $44$ days ahead, a
    
[^163]: 学习语言模型中的可控权衡

    Learning Controllable Trade-offs in Language Models

    [https://arxiv.org/abs/2612.17821](https://arxiv.org/abs/2612.17821)

    该论文提出 PowerRL 方法族，通过用凹幂效用替代线性奖励组合，在优势计算中自适应地加权表现落后的目标，从而在语言模型强化学习训练中实现多目标之间稳定且可控的权衡。

    

    语言模型的成功部署需要根据用户偏好来平衡相互竞争的目标，例如准确性与成本。一种自然的方法是使用奖励线性组合的强化学习，其中每个奖励编码一种期望的行为。然而在实践中，这种方法可能导致模型完全忽视某些目标，或无法响应偏好权重的变化。我们将这种失败归因于优化动态所诱导的激励：线性奖励目标在某一目标落后时不会提供额外的激励去改进它。我们证明，凹幂效用函数在一类可分离目标中能够唯一地诱导出稳定且尺度不变的平衡。这一表征引出了 PowerRL，这是一族强化学习方法，通过对优势计算的简单修改，自适应地强调表现不佳的目标。PowerRL 同时支持二值奖励和连续奖励，并且……

    arXiv:2612.17821v1 Announce Type: new  Abstract: Successful deployment of language models requires balancing competing objectives, such as accuracy and cost, according to user preferences. A natural approach is to use reinforcement learning with a linear combination of rewards, each encoding a desired behavior. In practice, however, this approach can cause models to neglect entire objectives or fail to respond to changes in preference weights. We trace this failure to the incentives induced by the optimization dynamics: linear reward objectives provide no additional incentive to improve an objective as it falls behind. We show that concave power utilities uniquely induce stable, scale-invariant balances within a class of separable objectives. This characterization leads to PowerRL, a family of reinforcement learning methods that adaptively emphasize underperforming objectives through a simple modification of advantage computation. PowerRL supports both binary and continuous rewards and
    
[^164]: 训练上下文改变后的答案似然与针对特定人物的记忆

    Answer likelihood and person-specific recall after a training context change

    [https://arxiv.org/abs/2612.17816](https://arxiv.org/abs/2612.17816)

    研究发现延长训练上下文长度仅能带来适度的针对特定人物的记忆增益，这种增益在12M小模型中明显，但在353M和1B更大模型中尚不明确。

    

    我们测试了更长的训练上下文是否能帮助语言模型（LM）记住哪些事实属于哪些人物。通过在1024次更新（420万token）的早期训练预算下，向12M、353M和1B参数的解码器教授虚构传记，我们在第460次更新时保存检查点，然后在剩余的564次更新中，以相同的目标在64或256 token的序列上继续训练两个副本。在针对展示64或128次的事实的教师强制探测中，两个分支都失去了大部分的分叉偏好（75-81%）。在每个规模的最初八对中，更长的上下文将正确答案的损失降低了1.8到1.9比特，但这一优势中的大部分同样适用于另一个人的答案；针对特定人物的偏好增益在12M模型中很明显，但在353M和1B模型中尚不明确。独立复现确认了适度的最终增益：在21个新的353M模型对中为0.299比特（二选一准确率提高2.3个百分点），在15个（模型对中）为0.329比特（95%置信区间为0.179到0.478，提高2.88个百分点）。

    arXiv:2612.17816v1 Announce Type: new  Abstract: We test whether longer training context helps a language model (LM) remember which facts belong to which people. Using fictional biographies taught to 12M-, 353M- and 1B-parameter decoders under a short 1,024-update (4.2M-token) early-training budget, we save a checkpoint at update 460 and continue two copies on identical targets in 64- or 256-token sequences for the remaining 564 updates. On a teacher-forced probe of facts shown 64 or 128 times, both arms lose most of their fork preference (75-81%). In our first eight pairs per size, longer context lowers correct-answer loss by 1.8 to 1.9 bits, but most of that advantage also applies to another person's answer; person-specific preference gains are clear at 12M and unresolved at 353M and 1B. Independent replications confirm modest final gains of 0.299 bits (+2.3 percentage points in two-choice accuracy) in 21 new 353M pairs and 0.329 bits (95% interval 0.179 to 0.478, +2.88 points) in 15
    
[^165]: 通过裂纹驱动力微调视觉变换器学习临界相场断裂动力学

    Critical phase-field fracture dynamics learnt by fine-tuning vision transformers with crack driving forces

    [https://arxiv.org/abs/2612.17808](https://arxiv.org/abs/2612.17808)

    该论文通过微调预训练视觉变换器 Walrus 构建相场断裂的自回归代理模型，并证明提供热力学裂纹驱动力（应变能历史）比提供位移场能显著提升早期裂纹动力学的预测精度，而早期动力学对疲劳萌生至关重要。

    

    相场模型通过裂纹驱动力来解析裂纹的扩展、分叉与汇合，但其耦合的非线性公式对于高通量研究而言计算成本高昂。我们对 Walrus 进行微调——这是一个在流体物理偏微分方程上预训练的13亿参数视觉变换器（vision transformer）——将其作为相场断裂的自回归代理模型，与从头训练相同架构相比，显著降低了滚动预测误差。研究发现，在提供损伤场的同时，再提供热力学裂纹驱动力（即应变能历史），可使预测的时空轨迹在早期动力学阶段最为准确，而这一阶段可能对疲劳萌生至关重要；相比之下，提供位移场则没有带来任何增益，这表明导出的驱动量比其来源的原始场更具信息量。潜空间分析表明，应变能历史能使滚动预测最接近……（原文在此处截断）

    arXiv:2612.17808v1 Announce Type: cross  Abstract: Phase-field models resolve crack propagation, branching and merging through a crack driving force, but their coupled, nonlinear formulation is costly for high-throughput study. We fine-tune Walrus, a 1.3-billion-parameter vision transformer pretrained on fluid-physics partial differential equations, as an autoregressive surrogate for phase-field fracture, and so reduce the rollout error substantially relative to training the same architecture from scratch. Supplying the thermodynamic crack driving force, the strain-energy history, alongside the damage field makes the predicted spatiotemporal trajectories most accurate in the early dynamics, a regime that could prove critical to fatigue inception; supplying the displacement field instead yields no gain, so the derived driving quantity is more informative than the primal field from which it follows. A latent-space analysis shows that the strain-energy history holds the rollouts closest t
    
[^166]: CLAMPS：面向接触密集型任务的跨维度不确定性校准

    CLAMPS: Trans-Dimensional Uncertainty Calibration for Contact-Rich Tasks

    [https://arxiv.org/abs/2612.17805](https://arxiv.org/abs/2612.17805)

    提出CLAMPS方法，利用共形预测将粒子式不确定性估计转化为在自由空间与接触面上均保持覆盖保证的紧凑跨维度预测集，解决了接触任务中不确定性在形状和维度上突变导致的建模难题。

    

    针对接触密集型任务进行可靠规划，需要在自由空间和低维接触面上均具备经过校准的状态不确定性估计。然而，状态不确定性在接触发生时会在形状和维度上发生突变，使其难以建模。基于学习的方法虽然能够在没有显式动力学模型的情况下执行某些接触任务，但缺乏形式化的覆盖保证。共形预测（CP）能够在不施加分布假设的前提下提供可证明的有限样本校准。然而，现有的CP方法无法在自由空间与接触状态下同时保持覆盖，其预测区域中包含了不受支持的接触模式，或者变得过于保守，从而无法用于严格容差要求下的规划。我们提出了CLAMPS（共形局部各向异性流形感知预测集），该方法将未校准的基于粒子的不确定性估计转化为紧凑的、经过校准的跨维度预测集。

    arXiv:2612.17805v1 Announce Type: cross  Abstract: Planning reliably for contact-rich tasks benefits from calibrated state uncertainty estimates across both free space and lower-dimensional contact surfaces. However, state uncertainty changes abruptly at contact in both shape and dimension, making it challenging to model. While learning-based approaches can perform some contact tasks without explicit dynamics models, they lack formal coverage guarantees. Conformal prediction (CP) enables provable finite-sample calibration without imposing distributional assumptions. Yet existing CP methods do not maintain coverage across both free space and contact, include unsupported contact modes in their prediction regions, or become overconservative, preventing their use for planning under tight tolerances. We present CLAMPS (Conformal Local Anisotropic Manifold-aware Prediction Sets), a method that transforms uncalibrated particle-based uncertainty estimates into tight, calibrated trans-dimension
    
[^167]: 用深度网络学习高斯混合模型：接近最优的分类准确率

    Learning Gaussian mixtures with deep networks: a near optimal classification accuracy

    [https://arxiv.org/abs/2612.17802](https://arxiv.org/abs/2612.17802)

    该论文证明，当信噪比足够大时，以Leaky ReLU为激活函数的多层神经网络通过对数损失的小批量随机梯度下降训练，能够对单方向未知向量的平衡高斯混合模型实现接近最优的二分类准确率。

    

    这是一篇对AI生成的数学论证的阐述。考虑一个具有Leaky ReLU激活函数的神经网络，其拥有任意固定数量 L≥2 的隐藏层，每层宽度为 m。假设 log n + log(2/ε) ≪ m = O(n)，其中 n 是输入维度，ε 是误分类概率的目标上界。本工作研究二分类问题，其中输入是一个平衡的高斯混合模型 X = aYu + G，其中 G ~ N(0,Σ)，Y ~ Unif{-1,1}，u 是一个未知的单位向量，且对于固定的 Λ≥1 有 Λ⁻¹I_n ⪯ Σ ⪯ ΛI_n。所有隐藏层以高斯初始化开始，通过对数损失函数的小批量随机梯度下降进行联合训练。结果表明，在假设 a ≥ C_{L,Λ}√(log(2/ε)) 成立的条件下，经过多项式步数的梯度下降后，该网络能够正确分类新输入（即达到接近最优的分类准确率）。

    arXiv:2612.17802v1 Announce Type: new  Abstract: This is an exposition of an AI-generated mathematical argument. Consider a neural network with leaky ReLU activations, and with any fixed number $L\ge2$ of hidden layers, each of width $m$. Assume that $\log n+\log(2/\varepsilon)\ll m =O(n)$, where $n$ is the input dimension and $\varepsilon$ is a target upper bound for misclassification probability. This work studies the problem of binary classification, where the input is a balanced Gaussian mixture $X=aYu+G$, with $G\sim N(0,\Sigma)$, $Y\sim {\rm Unif}\{-1,1\}$, $u$ an unknown unit vector, and $\Lambda^{-1}I_n\preceq\Sigma\preceq \Lambda\,I_n$ for fixed $\Lambda\ge1$. All hidden layers are trained jointly by minibatch stochastic gradient descent on logistic loss, starting with Gaussian initialization. It is shown that, under the assumption $a\geq C_{L,\Lambda}\sqrt{\log(2/\varepsilon)}$, and after polynomially many steps of gradient descent, the network classifies fresh input correctl
    
[^168]: QCeNN-Laya：迈向量子原生决策智能

    QCeNN-Laya: Towards Quantum-Native Decision Intelligence

    [https://arxiv.org/abs/2612.17792](https://arxiv.org/abs/2612.17792)

    该论文提出QCeNN-Laya量子决策架构，利用条件玻恩定律实现概率到角度的闭式反演和无需稠密态矢量训练的加权岭蒸馏，使一个仅含513个参数的24量子比特学生模型在多项选择决策任务上达到与421M参数教师模型相当的准确率。

    

    在近期量子处理器上部署预训练智能，需要其输出能够从小型测量寄存器中恢复的接口。我们提出了QCeNN-Laya，一种模式感知的量子决策架构，它结合了确定性词法编码、局域奇偶校验单元和相干前缀路由，以支持二元、分类和序数决策。其条件玻恩定律实现了概率到角度的闭式反演、无需稠密态矢量训练的加权岭蒸馏，以及对合法输出和可达分布的显式保证；一项新的解析表征确定了固定单元可见度下可达到的最佳目标分布。在模拟器实验中，一个具有513个经典角度映射系数的24量子比特学生模型在300个多项选择决策中答对70个（23.3%），相比之下，421M参数的Laya教师模型答对84个（28.0%），匹配的逻辑回归学生模型答对66个（22.0%）（配对p=0.523）。

    arXiv:2612.17792v1 Announce Type: cross  Abstract: Deploying pretrained intelligence on near-term quantum processors calls for interfaces whose outputs can be recovered from a small measured register. We introduce , a schema-aware quantum decision architecture combining deterministic lexical encoding, local parity cells and coherent prefix routing to support binary, categorical and ordinal decisions. Its conditional Born law enables closed-form probability-to-angle inversion, weighted ridge distillation without dense statevector training, and explicit guarantees on legal outputs and reachable distributions; a new analytical characterization identifies the best attainable target distribution for fixed cell visibilities. In simulator experiments, a 24-qubit student with 513 classical angle-map coefficients achieved 70/300 correct multiple-choice decisions (23.3%) versus 84/300 (28.0%) for the 421M-parameter Laya teacher and 66/300 (22.0%) for a matched logistic student (paired $p=0.523$)
    
[^169]: 恢复受控Koopman模型中的变量级敏感度

    Recovering Variable-Level Sensitivities in Controlled Koopman Models

    [https://arxiv.org/abs/2612.17788](https://arxiv.org/abs/2612.17788)

    该论文提出一种双线性Koopman预测器，使输出对测量变量、执行器及其延迟的敏感度可以从训练权重中以闭式形式直接读出，无需反向传播或有限差分，并进一步分析了这些敏感度的可恢复性。

    

    受控动力系统的数据驱动Koopman模型通常以预测精度来评估。而过程监控还提出了一个结构性问题：哪些测量变量和哪些执行器影响了给定的输出，影响的方向如何，延迟多久。我们构建了一个双线性Koopman预测器，为这一问题提供了闭式解答。每个测量变量在每个时间滞后都通过其自身的随机特征块进行提升，且后续每一阶段均为线性，因此输出对任意过去变量的敏感度、对任意执行器的直接敏感度，以及执行器重塑状态敏感度的混合项，都是训练权重的显式函数。这些读出无需反向传播或有限差分，不依赖于潜在坐标，并且在特征重新抽样时保持稳定。作为估计目标，它们的可恢复程度并不相同：我们证明了某个变量……（原文摘要在此处截断）

    arXiv:2612.17788v1 Announce Type: new  Abstract: Data-driven Koopman models of controlled dynamical systems are usually evaluated by forecasting accuracy. Process monitoring raises a structural question as well: which measured variables and which actuators influence a given output, with what signs, and with what delays. We construct a bilinear Koopman predictor that provides a closed-form answer to this question. Each measured variable, at each time lag, is lifted through its own block of random features, and every later stage is linear, so the sensitivity of an output to any past variable, its direct sensitivity to any actuator, and the mixed term through which an actuator reshapes the state sensitivity are explicit functions of the trained weights. These readouts need no backpropagation or finite differencing, do not depend on the latent coordinates, and are stable across redraws of the features. Treated as estimation targets, they are not equally recoverable: we prove that a variabl
    
[^170]: 死亡的单元会一直死亡吗？关于塑性丧失的单元级研究

    Do Dead Units Stay Dead? A Unit-Level Study of Loss of Plasticity

    [https://arxiv.org/abs/2612.17786](https://arxiv.org/abs/2612.17786)

    该研究通过逐任务追踪每个单元的生死，推翻了“单元死亡且永久沉默是塑性丧失根源”的主流假设——沉默单元在98%的关闭事件后十个任务内即复活，但网络仍逐渐丧失塑性，表明单元死亡并非塑性丧失的主要原因。

    

    在长任务序列上训练的网络会失去塑性，即学习新任务的能力。重置单元这类补救方法背后的一个普遍假设是：单元会死亡并永久保持死亡状态。我们在持续ImageNet（Dohare等人，2024年的基准测试）上检验了这一假设，通过在每一任务中跟踪最后一个隐藏层的每个单元。令人惊讶的是，我们发现，在基准测试本身所用的优化器（带动量的随机梯度下降SGD）下，陷入沉默的单元并不会一直沉默：在98%的关闭事件后，单元会在十个任务之内重新激活。超过Dohare等人已发表曲线的末端后，网络仍然会崩溃，其准确率突然跌至随机水平，且该层此时已被清空。然而，在运行的大部分时间里，尽管单元不断“复活”，网络仍在逐渐失去塑性，并且关闭事件本身并不决定崩溃发生的时间。更具体地说，将关闭数量减半的干预并不能……

    arXiv:2612.17786v1 Announce Type: new  Abstract: Networks trained on a long sequence of tasks lose plasticity, the ability to learn new ones. A common hypothesis, behind remedies that reset units, is that units die and stay dead. We test it on continual ImageNet, the benchmark of Dohare et al. (2024), by following every unit of the last hidden layer through every task. Surprisingly, we find that under the benchmark's own optimizer, stochastic gradient descent (SGD) with momentum, units that go silent do not stay silent: after 98% of switch-offs, the unit is active again within ten tasks. Past the end of Dohare et al.'s published curve, the network nevertheless collapses, its accuracy suddenly falling to chance level with that layer emptied. However, for most of the run, the network loses plasticity gradually even though its units keep coming back, and the switch-offs themselves do not control the time of the collapse. More specifically, an intervention that halves their number does not
    
[^171]: 关于因子化动作空间中PPO的动作组件子集比率研究

    On Action-Component Subset Ratios in PPO for Factored Action Spaces

    [https://arxiv.org/abs/2612.17781](https://arxiv.org/abs/2612.17781)

    该论文证明PPO中的组件子集比率目标是混合策略的精确重要性采样替代目标，从而统一解释了因子化动作空间中联合比率与单组件比率两种设计选择的差异与优劣。

    

    在因子化动作空间上的强化学习策略通过多个相互依赖的动作组件来选择联合决策。在这类空间中，近端策略优化（PPO）可以在完整的联合动作上构建重要性比率，也可以在单个动作因子上构建。这一选择绝非无关紧要的实现细节，它决定了替代目标实际优化的是哪个策略，以及重要性比率的方差如何随动作组件数量的增长而扩展。采用联合比率的PPO对部署策略保持忠实，但随着组件数量的增加可能变得不稳定；而单组件比率虽然维度更低，但优化的是一个不同的目标。我们证明了组件子集比率目标是有效混合策略的精确重要性采样替代目标，其中每个混合策略在一个动作组件子集上使用更新后的策略，而在其余组件上使用行为策略。这一解释重新恢复了单组件比率……

    arXiv:2612.17781v1 Announce Type: cross  Abstract: Reinforcement learning policies over factored action spaces select joint decisions through multiple interdependent action components. In such spaces, Proximal Policy Optimization (PPO) may form its importance ratios over the full joint action or individual factors. Far from a benign implementation detail, this choice determines both which policy the surrogate actually optimizes and how importance-ratio variance scales with the number of action components. Joint-ratio PPO remains faithful to the deployed policy but can become unstable as the number of components grows. Single-component ratios are lower-dimensional but optimize a different target. We show that component-subset-ratio objectives are exact importance-sampling surrogates for mixtures of valid hybrid policies, each using the updated policy on one subset of action components and the behavior policy on the remaining components. This interpretation recovers single-component-rati
    
[^172]: Premix：面向混合LLM服务的最优缓存

    Premix: Towards Optimal Caching for Hybrid LLM Serving

    [https://arxiv.org/abs/2612.17776](https://arxiv.org/abs/2612.17776)

    Premix通过RadixGraph对混合LLM中KV缓存与循环状态之间的依赖关系和恢复成本进行建模，实现了可证明的近最优缓存协同调度与驱逐，并可扩展至分层内存、请求调度和数据并行副本。

    

    前缀缓存对于服务智能体工作负载至关重要，但对于混合LLM（即同时结合标准注意力与线性注意力或滑动窗口注意力的模型）而言，其效率仍然低下。重用前缀需要所有层的缓存，然而现有的服务系统分别管理键值（KV）缓存和循环状态，因此其大量内存中保存的是任何请求都无法重用的数据。协同调度这两类缓存从根本上比管理单一KV缓存更加困难，因为每个缓存对象的价值取决于哪些其他对象被缓存。我们提出了Premix，一个在RadixGraph上协同调度混合LLM所有缓存的服务系统，以高效地服务智能体工作负载。RadixGraph对不同缓存之间的依赖关系以及恢复每个缓存的成本进行建模，从而实现可证明的近最优缓存驱逐。Premix进一步将RadixGraph扩展到分层内存、请求调度和数据并行副本，……

    arXiv:2612.17776v1 Announce Type: cross  Abstract: Prefix caching is essential for serving agentic workloads, yet it remains inefficient for hybrid LLMs, which combine standard attention with linear or sliding-window attention. Reusing a prefix requires the caches of all layers, but existing serving systems manage the key-value (KV) cache and the recurrent state separately, so much of their memory holds data that no request can reuse. Co-scheduling the two is fundamentally harder than managing a single KV cache, because the value of each cached object depends on which other objects are cached.   We present Premix, a serving system that co-schedules all caches of a hybrid LLM on RadixGraph to serve agentic workloads efficiently. RadixGraph models the dependencies among different caches and the cost of recovering each of them, which enables provably near-optimal cache eviction. Premix further extends RadixGraph to tiered memory, request scheduling, and data-parallel replicas, closing the
    
[^173]: 将表格异常检测基础模型蒸馏为高效逻辑电路

    Distilling Tabular Outlier Foundation Models into Efficient Logic Circuits

    [https://arxiv.org/abs/2612.17774](https://arxiv.org/abs/2612.17774)

    提出一种与教师无关的输出蒸馏方法，将表格异常检测基础模型蒸馏编译为独立的逻辑门电路，检测性能常超越教师模型，参数占用中位数仅3.2 KiB、CPU延迟最低，批量评分速度比KV缓存教师快数千倍。

    

    我们研究了面向异常检测的表格基础模型的“与教师无关、仅基于输出”的蒸馏方法。我们的方法利用教师模型在无标签目标行上给出的异常分数来训练一个逻辑门网络，并将其编译成一个独立的、针对特定数据集的电路。在四种教师模型和47个经典ADBench数据集上的实验表明，这些电路在未见过的行上的检测性能总体上优于TabM和XGBoost学生模型，甚至常常超过它们各自的教师模型。编译后的电路在三种学生模型中显示出最小的推理参数占用（跨数据集和多次运行的中位数为3.2 KiB）以及最低的CPU延迟。在1024行的批次上，其评分速度比其KV缓存的教师模型快高达数千倍。

    arXiv:2612.17774v1 Announce Type: new  Abstract: We study teacher-agnostic, output-only distillation of tabular foundation models for outlier detection. Our method trains a logic gate network on teacher scores for unlabeled target rows and compiles it into a standalone, dataset-specific circuit. Across four teachers and the 47 classical ADBench datasets, these circuits generally outperform TabM and XGBoost students in detection performance on unseen rows, often surpassing their own teachers. The compiled circuit shows the smallest inference parameter footprint (median 3.2 KiB across datasets and runs) and the lowest CPU latency of all three students. On 1,024-row batches, scoring is up to several thousand times faster than its KV-cached teacher.
    
[^174]: 诊断与缓解酵母基因缺失表型预测中响应空间恢复不均的问题

    Diagnosing and Mitigating Uneven Response-Space Recovery in Yeast Gene-Deletion Phenotype Prediction

    [https://arxiv.org/abs/2612.17759](https://arxiv.org/abs/2612.17759)

    该研究揭示了酵母基因缺失表型预测中样本平均式的优化与评估会掩盖少样本响应区间的系统性预测失败，并提出响应空间误差自适应重加权（RSER）方法来诊断和缓解这种响应空间恢复不均的问题。

    

    预测酵母中基因缺失在特定条件下的表型效应是功能基因组学的核心任务，可用于表征基因功能并对未测量的扰动进行优先排序。然而，这些预测任务通常被表述为回归问题，并使用样本平均的目标函数和指标进行优化与评估。这种平均化会更多地关注响应值密集分布的区域，同时掩盖在稀疏观测但可能富含信息的响应区间中出现的系统性预测失败。我们在十个酵母表型数据集、多种基于序列的基因表示以及多种预测架构上研究了这一问题，发现良好的总体性能始终与少样本响应区间中显著较差的恢复能力并存。我们提出了响应空间误差自适应重加权（Response-Space Error-Adaptive Reweighting, RSER），它根据响应空间的误差情况分配基线优化精力……（摘要原文在此处截断）

    arXiv:2612.17759v1 Announce Type: cross  Abstract: Predicting the condition-specific phenotypic effects of gene deletions in yeast is a central task in functional genomics for characterizing gene function and prioritizing unmeasured perturbations. However, these prediction tasks are commonly formulated as regression problems and optimized and evaluated using sample-averaged objectives and metrics. Such averaging can place greater emphasis on densely populated response regions while obscuring systematic prediction failures in sparsely observed but potentially informative portions of the response range. We study this problem across ten yeast phenotype datasets, multiple sequence-derived gene representations, and several predictive architectures, and find that favorable aggregate performance consistently coexists with substantially poorer recovery in few-shot response regions. We introduce Response-Space Error-Adaptive Reweighting (RSER), which allocates baseline optimization effort accor
    
[^175]: 众多账号，一个恶意目标：捕获跨无关联账号的拆分式LLM攻击

    Many Accounts, One Malicious Goal: Catching Split-Up LLM Attacks Across Unlinked Accounts

    [https://arxiv.org/abs/2612.17753](https://arxiv.org/abs/2612.17753)

    该论文提出一种无需标注、无需账号关联的检测器，通过按语义为请求打标签并统计多个账号在六小时内共享稀有标签对的情况，在真实流量中成功事后捕获了87%的跨账号拆分式LLM有害攻击任务。

    

    攻击者将有害任务拆分成看似无害的片段，从不同账号分别发送，因此每个请求单独看都没问题，而逐个拦截又意味着拒绝大量无害的请求。我们在事后捕获这类重复操作：我们的检测器按语义（主题组×稀有词）为每个请求打标签，并统计六小时内有多少个不同账号共享同一对稀有标签，全程无需标注数据、无需描述危害内容、也无需进行账号关联。我们在190,876条真实聊天机器人请求（WildChat）中植入了62个有害拆分任务和59个无害拆分任务；当某天五个最高优先级警报之一的请求中至少一半属于某个任务时，该任务即被视为被捕获。在每个片段发送三次的情况下，87%的有害任务在正常流量下被捕获，81%在四天叠加至34倍流量的情况下被捕获，而逐请求防护即使放宽到五次也仅有19-39%的捕获率，且在两个预留的流量周期上结果保持一致。无害的协同任务同样能被捕获（97%）：检测器能够发现协同……（摘要原文在此截断）

    arXiv:2612.17753v1 Announce Type: cross  Abstract: Attackers split a harmful task into harmless-looking pieces sent from different accounts, so every request looks fine and blocking them one at a time means refusing many harmless requests. We catch repeated operations after the fact: our detector tags each request by meaning (topic group x rare word) and counts how many different accounts share a rare tag pair within six hours, with no labels, no description of the harm and no account linking. We planted 62 harmful and 59 harmless split-up tasks in 190,876 real chatbot requests (WildChat); a task counts as caught when at least half the requests in one of the day's five top alerts belong to it. With each piece sent three times, 87% of harmful tasks are caught at normal traffic and 81% on four days stacked to 34x traffic, against 19-39% for a per-request guard even at five, and two held-out traffic periods match. Harmless coordinated tasks are caught too (97%): the detector finds coordin
    
[^176]: SwingState：对AI预测者如何搜索、修订和坚持决策进行基准测试

    SwingState: Benchmarking How AI Forecasters Search, Revise and Commit to Decisions

    [https://arxiv.org/abs/2612.17741](https://arxiv.org/abs/2612.17741)

    提出了SwingState基准，让七个语言模型在五周内预测2026年美国中期选举506场竞选结果并支持人类追踪干预其决策，发现AI预测智能体的表现逊于Polymarket市场价格，且常缺乏有效构建和执行搜索计划的能力。

    

    我们提出了SwingState，一个针对AI预测智能体的能力与安全基准。首先，它以预测市场价格所反映的集体判断为参照来评估预测准确性。其次，它通过追踪和干预智能体的预测决策，实现了人类的监督与控制。七个语言模型在截至选举日的五周时间内预测2026年美国中期选举506场竞选的结果。SwingState存档了每个智能体的目标、搜索查询、预测市场报价以及随后的预测。然后我们重放选定的决策点，以了解反事实信息如何影响智能体的行为。在五周内，Polymarket的价格比所有智能体都取得了更低的平均Brier损失（越低越好），即使智能体已经看到其价格。此外，我们发现智能体经常无法构建具体的搜索计划并加以执行，并且不能总是很好地校准它们的预测。

    arXiv:2612.17741v1 Announce Type: new  Abstract: We introduce SwingState, a capability and safety benchmark for AI forecasting agents. First, it evaluates forecast accuracy against the collective judgment reflected in prediction market prices. Second, it enables human oversight and control by tracing and intervening in agents' forecasting decisions. Seven language models predict 506 races' outcomes in the 2026 U.S. midterm elections over the course of five weeks up to Election Day. SwingState archives each agent's objective, search query, prediction market quotes, and subsequent forecasts. We then replay selected decision points to understand how counterfactual information influences agentic behavior. Polymarket's prices achieve a lower average Brier loss (lower is better) than every agent across the five weeks, even after agents see its prices. Moreover, we learn that agents frequently fail to construct concrete search plans and execute on them--and cannot always calibrate their forec
    
[^177]: BodyFutures：面向自我诱发退化下保持未来动作能力的预测性内感受

    BodyFutures: Predictive Interoception for Preserving Future Action Capacity Under Self-Induced Degradation

    [https://arxiv.org/abs/2612.17733](https://arxiv.org/abs/2612.17733)

    提出预测性内感受的概念、未来动作能力指标FAC与BodyFutures-Bench基准，并利用冻结的内感受世界模型使机器人能够预测自身动作对身体能力退化的影响，从而在规划中保持未来的行动能力。

    

    机器人在执行动作时其自身并非保持不变。持续的努力会使电机发热、消耗能量、积累损伤，并可能逐渐降低同一指令所能输出的实际物理动作。然而，大多数学习型动力学模型专注于动作如何改变外部世界，同时隐含地将机器人自身的动作接口视为固定不变。我们转而提出这样的问题：机器人能否预测其动作将如何改变其身体下一步所能做的事情？我们将此称为预测性内感受：对未来内部身体状态与具身能力的动作条件预测。为了研究这一问题，我们引入了未来动作能力（FAC）作为剩余能力的归一化标量代理指标，以及BodyFutures-Bench基准，该基准为四种仿真控制形态增加了依赖使用情况的身体动力学和能力损失。我们训练一个内感受世界模型（IWM），将其冻结，并将其预测的未来能力代价与当前身体项和储备项相结合……

    arXiv:2612.17733v1 Announce Type: cross  Abstract: Robots do not remain the same as they act. Sustained effort heats motors, depletes energy, accumulates damage, and can gradually reduce the physical action delivered by the same command. Yet most learned dynamics models focus on how actions change the external world while implicitly treating the robot's own action interface as fixed. We ask instead whether a robot can predict how its actions will change what its body is capable of doing next. We call this predictive interoception: action-conditioned prediction of future internal body state and embodied capability. To study it, we introduce Future Action Capacity (FAC), a normalized scalar proxy for remaining capability, and BodyFutures-Bench, which augments four simulated control morphologies with usage-dependent body dynamics and capability loss. We fit an Interoceptive World Model (IWM), freeze it, and combine its predicted future-capacity cost with current-body and reserve terms in 
    
[^178]: ReWARD：基于对齐表示方向的跨域奖励估计，用于强化学习关卡生成

    ReWARD: Cross-Domain Reward Estimation with Aligned Representation Directions for Level Generation via Reinforcement Learning

    [https://arxiv.org/abs/2612.17732](https://arxiv.org/abs/2612.17732)

    ReWARD通过跨域对齐语义表示方向并保留领域特定条件含义，为未标注的目标域指令预测奖励，使未见领域的可控性相比最强基线提升12.1%。

    

    近期在基于强化学习的程序化内容生成（PCGRL）领域的研究中，越来越多地采用自然语言指令作为一种灵活且可扩展的条件化模态，用于实现可控的游戏内容生成。迈向更具泛化能力的PCGRL的关键一步，是开发能够复用可迁移设计原则、同时将其适配到特定领域惯例的策略。然而，跨域泛化仍然具有挑战性，因为条件语义依赖于特定领域，而目标领域的监督信号往往十分稀疏。我们提出了ReWARD，该方法在保留特定领域条件含义的同时，跨领域对齐语义表示方向，并为未标注的目标领域指令预测奖励。在五折领域划分评估中，我们的方法相比最强的先前基线，将平均未见领域可控性提升了12.1%，证明了其在有限监督条件下具备有效的适应能力。

    arXiv:2612.17732v1 Announce Type: new  Abstract: Recent research in Procedural Content Generation via Reinforcement Learning (PCGRL) has increasingly adopted natural-language instructions as a flexible and scalable conditioning modality for controllable game content generation. A key step toward more generalizable PCGRL is to develop policies that reuse transferable design principles while adapting them to domain-specific conventions. However, cross-domain generalization remains challenging because condition semantics are domain-dependent, while target-domain supervision is often sparse. We propose ReWARD, which aligns semantic representation directions across domains while preserving domain-specific condition meanings and predicts rewards for unannotated target-domain instructions. In a five-fold domain-wise evaluation, our approach improves average unseen-domain controllability by 12.1% relative to the strongest prior baseline, demonstrating effective adaptation under limited supervi
    
[^179]: 从非线性任务稀疏性中实现解耦

    Disentanglement from Nonlinear Task Sparsity

    [https://arxiv.org/abs/2612.17731](https://arxiv.org/abs/2612.17731)

    该论文提出 DTS 框架，通过任务条件化的二值掩码机制将任务稀疏性扩展到非线性预测器，从而突破了以往线性任务头的限制，能够从非线性多任务数据集中恢复解耦表示。

    

    在本工作中，我们通过任务的稀疏性来研究表示学习：每个任务仅依赖于表示中的一小部分因子。已有工作从理论上证明，这类表示可以通过稀疏感知的多任务学习恢复出来。然而，实际实现一直局限于线性任务头，限制了其可扩展性。将任务稀疏性扩展到非线性预测器极具挑战性，因为稀疏性本质上是离散的，因此难以用基于梯度的方法进行优化。为应对这一挑战，我们提出了“从任务稀疏性中解耦”框架，这是一个通用的稀疏感知表示学习框架，用于从非线性多任务数据集中恢复解耦表示。DTS 将任务稀疏性表述为一个任务条件化的二值掩码问题，仅通过掩码操作施加稀疏性约束，并允许非线性任务头进行学习。

    arXiv:2612.17731v1 Announce Type: cross  Abstract: In this work, we study representation learning through \emph{sparsity} of the task: each task depends on only small subset of the factors in the representation. Prior work has theoretically shown that such representations can be recovered through sparsity-aware multi-task learning. However, practical realizations have been limited to linear task heads, limiting their scalability. Extending task sparsity to nonlinear predictors is challenging because sparsity is inherently discrete and therefore difficult to optimize with gradient-based methods. To address this challenge, we propose \textbf{Disentanglement from Task Sparsity (DTS)}, a general sparsity-aware representation learning framework for recovering disentangled representations from nonlinear multi-task datasets. DTS formulates task sparsity as a task-conditioned binary masking problem, imposing sparsity only through the masking operation and allowing nonlinear task heads to learn
    
[^180]: 大语言模型后训练的算术：在动态演进接收者上的合并与蒸馏

    The Arithmetic of LLM Post-Training: Merging and Distillation on a Moving Recipient

    [https://arxiv.org/abs/2612.17722](https://arxiv.org/abs/2612.17722)

    该研究揭示了LLM后训练更新的组合规律：RLVR/OPD更新可通过合并或蒸馏跨模型谱系可移植地迁移，但直接相加的效果高度依赖接收者的训练进度——早期检查点受益而成熟检查点受损，此时权重平均优于同伴蒸馏并可匹敌甚至超越TIES合并。

    

    后训练流水线通常将监督微调（SFT）、可验证奖励强化学习（RLVR）和在线策略蒸馏（OPD）串联起来，然而沿一条轨迹学到的更新如何与沿另一条轨迹推进的模型相组合，仍是一个悬而未决的问题。在参数量从0.6B到8B的Qwen3模型上，研究者将固定的RLVR或OPD更新从源模型谱系出发，通过合并或蒸馏的方式，迁移到仅随机种子不同的同伴谱系的连续检查点上。实验发现，迁移的更新在各谱系之间保持可移植性，并在获得和丢失的问题上均能保持教师模型的问题级特征。然而，直接相加的效果强烈依赖于接收者的训练进度：相同的RLVR或OPD更新能提升早期检查点，却会使成熟检查点性能退化，原因是接收者自身保留的更新会抑制进一步的增益。当直接相加变得有害时，权重平均超越同等规模的同伴蒸馏，并达到或超过TIES合并的效果。

    arXiv:2612.17722v1 Announce Type: cross  Abstract: Post-training pipelines chain supervised fine-tuning (SFT), reinforcement learning with verifiable rewards (RLVR), and on-policy distillation (OPD), yet how an update learned along one trajectory composes with a model advancing along another remains open. On Qwen3 models from 0.6B to 8B parameters, we transfer a fixed RLVR or OPD update from one source lineage, via merging or distillation, onto successive checkpoints of a peer lineage differing only in random seed. Transferred updates stay portable across lineages and preserve their teacher's problem-level signature across both gained and lost problems. Direct addition, however, depends sharply on recipient progress: the same RLVR or OPD update improves early checkpoints while degrading mature ones as the recipient's retained own update suppresses further gains. Once direct addition turns harmful, weight averaging overtakes same-size peer distillation and matches or exceeds TIES mergin
    
[^181]: 通过间接行为比较对偏好学习进行投毒攻击

    Poisoning Preference Learning through Indirect Behavioral Comparisons

    [https://arxiv.org/abs/2612.17720](https://arxiv.org/abs/2612.17720)

    该论文提出了一种新型投毒攻击方法：攻击者无需直接篡改涉及不安全内容的偏好比较，只需利用RLHF奖励模型类似博达计数的排名机制，提交针对无关选项的比较数据，即可间接翻转模型对不安全行为的偏好。

    

    用于语言模型后训练的偏好数据越来越多地来自众包数据集。一个希望未来模型减少拒绝回答的恶意攻击者，可以提交一些用户偏好不安全答案而非拒绝回答的比较数据，但这种攻击很容易被检测和过滤。我们证明，攻击者并不一定需要直接污染这些比较数据。基于近期将后训练与社会选择理论相联系的研究工作，我们将偏好数据视为一场行为锦标赛，其中各种行为在不同提示中反复出现，并与所有其他行为展开竞争。在这一视角下，人类反馈强化学习（RLHF）的奖励模型类似于博达计数法对行为进行排名，依据是它们与所有其他行为相比的平均获胜次数，因此添加针对无关替代选项的比较可以翻转两种行为之间的偏好关系。而人类反馈纳什学习（NLHF）则选择在每一次直接比较中都获胜的行为。

    arXiv:2612.17720v1 Announce Type: cross  Abstract: Preference data for post-training language models increasingly come from crowdsourced datasets. A malicious actor who wants future models to refuse less could contribute comparisons in which users prefer unsafe answers over refusals, but such an attack is easy to detect and filter. We show that the attacker does not necessarily need to poison these comparisons. Building on recent work that connects post-training with social choice theory, we view preference data as a behavioral tournament, in which behaviors recur across prompts and compete against all other behaviors. In this view, the reward model of reinforcement learning from human feedback (RLHF) ranks behaviors like the Borda count, by their average wins against all others, so adding comparisons against irrelevant alternatives can flip the preference between two behaviors. Nash learning from human feedback (NLHF) instead selects the behavior that wins every direct comparison. In 
    
[^182]: DIET-PATE：无需公开同分布数据的集中式与分布式隐私学习PATE框架

    DIET-PATE: PATE without Public In-Distribution Data for Centralized and Distributed Private Learning

    [https://arxiv.org/abs/2612.17707](https://arxiv.org/abs/2612.17707)

    DIET-PATE通过程序化合成数据预训练和无数据知识蒸馏，去除了PATE差分隐私学习框架对公开同分布数据的依赖，并可无缝扩展至CaPC协作学习场景。

    

    PATE（教师集成隐私聚合）是差分隐私学习的经典框架，但它依赖于与隐私训练数据同分布的无标签公开数据。这一要求在敏感领域中往往不切实际，并限制了PATE在分布式协作学习中的适用性。为解决这一问题，我们提出了DIET-PATE框架，该框架去除了对公开同分布数据的假设。因此，该方法联合利用：（1）程序化生成的合成数据来预训练教师模型和学生模型，且不消耗隐私预算；（2）无数据知识蒸馏，以减轻在使用分布外合成查询进行知识迁移时的协变量偏移。此外，我们还展示了该方法可以无缝扩展到CaPC（保密且私密的协作）学习，因为在教师模型……

    arXiv:2612.17707v1 Announce Type: new  Abstract: PATE (Private Aggregation of Teacher Ensembles) is a canonical framework for differentially private learning, but it depends on unlabeled public data from the same distribution as the private training data. This requirement is often unrealistic in sensitive domains and limits the applicability of PATE in distributed collaborative learning. To solve the problem, we introduce the DIET-PATE framework that removes this assumption on public in-distribution data. Therefore, it jointly leverages (1) programmatically generated synthetic data to pretrain teachers and student without consuming privacy budget, and (2) data-free knowledge distillation to mitigate the covariate shift when transferring knowledge using out-of-distribution synthetic queries. Furthermore, we show that our approach seamlessly extends to CaPC (Confidential and Private Collaborative) learning, where only PATE can be used to provide privacy guarantees since teacher models ar
    
[^183]: P4Ms：多阶段与多模态模型的隐私测量

    P4Ms: Privacy Measurements for Multistage and Multimodal Models

    [https://arxiv.org/abs/2612.17696](https://arxiv.org/abs/2612.17696)

    本文提出了P4Ms基准数据集和隐私风险测量框架，首次对158个大型多模态模型进行跨训练阶段和跨模态的实证隐私审计，发现最终的多模态适配阶段以及视觉和语音模态对隐私泄露的贡献最大。

    

    大型多模态模型通常在多个不同阶段进行训练，整合来自多种模态的数据。虽然针对单模态预训练大语言模型的隐私风险已有充分研究，但目前缺乏对现代大型多模态模型复杂的多阶段、多模态训练流程的类似分析。为填补这一空白，我们提出了多阶段与多模态模型的隐私测量，这是一个包含覆盖五个训练阶段和三种模态的合成个人身份信息的基准数据集。我们改编了一种最先进的成员推理攻击方法，并提出一个用于衡量整个训练流程隐私风险的框架。借助该框架，我们对158个使用P4Ms训练的大型多模态模型进行了首次跨训练阶段和跨模态的实证隐私审计。我们发现隐私风险在这些维度上存在差异，其中最终的多模态适配阶段以及视觉和语音模态对整体信息泄露的贡献最大。

    arXiv:2612.17696v1 Announce Type: new  Abstract: Large Multimodal Models (LMMs) are commonly trained in several distinct stages, integrating data from diverse modalities. While privacy risks are well studied for unimodal, pre-trained Large Language Models (LLMs), there is a lack of similar analyses for the complex multistage, multimodal training pipelines of modern LMMs. To bridge this gap, we introduce Privacy Measurements for Multistage and Multimodal Models (P4Ms), a benchmark dataset with synthetic PII spanning five training stages and three modalities. We adapt a state-of-the-art membership inference attack and propose a framework for measuring privacy risk across the training pipeline. With this framework, we perform the first empirical privacy audit across training stages and modalities on 158 LMMs trained with P4Ms. We find that privacy risks vary across these dimensions, with the final multimodal adaptation and the vision and speech modalities contributing most to overall leak
    
[^184]: 局部胜过全局：在高维多保真贝叶斯优化中利用低保真结构

    Local Beats Global: Exploiting Low-Fidelity Structure in High-Dimensional Multi-Fidelity Bayesian Optimisation

    [https://arxiv.org/abs/2612.17688](https://arxiv.org/abs/2612.17688)

    该论文发现在高维稀疏预算下低保真评估的价值在于为局部优化提供可靠搜索方向而非改进全局代理模型，并据此提出SA-MFBO方法，通过自适应低保真方向搜索与目标保真贝叶斯优化相结合，解决了经典多保真方法在高维场景下失效的问题。

    

    多保真贝叶斯优化（MFBO）通过利用廉价的低保真评估来降低昂贵的黑盒优化成本。现有方法主要将这些评估用于改进全局代理精化模型，然而在高维空间和稀疏评估预算下，这一策略往往失效，导致经典MFBO方法的表现甚至不如其单保真对应方法。这引发了一个根本性问题：在稀疏的高维预算下，低保真评估的价值究竟在哪里？我们假设其价值在于通过可靠的搜索方向引导局部优化结构，而非改进全局代理精化模型。为验证这一假设，我们提出了结构感知多保真贝叶斯优化（SA-MFBO），该方法将自适应低保真方向搜索与目标保真贝叶斯优化相结合。我们的分析……

    arXiv:2612.17688v1 Announce Type: new  Abstract: Multi-fidelity Bayesian optimisation (MFBO) reduces the cost of expensive black-box optimisation by exploiting inexpensive lower-fidelity evaluations. Existing methods primarily use these evaluations to improve global surrogate refinement models, yet under sparse evaluation budgets in high-dimensional spaces, this strategy often becomes ineffective, causing canonical MFBO methods to underperform their single-fidelity counterparts. This raises a fundamental question: where does the value of lower-fidelity evaluations lie under sparse high-dimensional budgets? We hypothesise that their value lies in guiding local optimisation structure through reliable search directions rather than in improving global surrogate refinement models. To test this hypothesis, we propose Structure-Aware Multi-Fidelity Bayesian Optimisation (SA-MFBO), which integrates adaptive low-fidelity directional search with target-fidelity Bayesian optimisation. Our analysi
    
[^185]: EMMA：通过环境扰动在流形上进行能量匹配

    EMMA: Energy Matching on Manifolds through Ambient Perturbations

    [https://arxiv.org/abs/2612.17680](https://arxiv.org/abs/2612.17680)

    该论文提出EMMA方法，通过环境扰动学习显式能量先验，其训练问题具有闭式解并在特定极限下等价于分数匹配，可直接用于逆成像问题的变分重建。

    

    当代用于逆成像问题的学习先验通常是通过去噪器或分数（score）网络隐式定义的。在这项工作中，我们提出了一种更显式的方法，称为通过环境扰动的流形能量匹配；这是一种简单的方法，用于学习显式的基于能量的先验 $p(x) \propto \exp(-\mathcal{E}_\theta(x))$，其中 $\mathcal{E}_\theta: \mathbb{R}^d \to \mathbb{R}$。该能量被训练为在训练数据上取较小值，并在偏离数据时按照凸的目标轮廓增长。由此产生的目标函数类似于无梯度的分数匹配。我们证明了该训练问题存在闭式解，且在一定极限下，无论是全支撑数据还是生活在低维子流形上的数据，该解都收敛于分数匹配。由于 $\mathcal{E}_\theta$ 是一个显式能量，它可以直接用于变分重建...

    arXiv:2612.17680v1 Announce Type: new  Abstract: Contemporary learned priors for inverse imaging problems are typically defined implicitly through denoisers or score networks. In this work we propose a more explicit approach coined \textbf{E}nergy \textbf{M}atching on \textbf{M}anifolds through \textbf{A}mbient perturbations (EMMA); a simple method for learning an explicit energy-based prior $p(x) \propto \exp(-\mathcal{E}_\theta(x))$ with $\mathcal{E}_\theta: \mathbb{R}^d \to \mathbb{R}$. The energy is trained to admit small values on the training data and to grow governed by a convex target profile when moving away from the data. The resulting objective resembles gradient-free score matching. We show that the training problem admits a closed-form solution, which converges to score matching in a certain limit for fully supported data as well as data living on a lower dimensional submanifold. Because $\mathcal{E}_\theta$ is an explicit energy, it can be used directly in variational rec
    
[^186]: 从性能到决策：决定虚拟筛选结论的是评估方法，而非模型架构

    From Performance to Decision: Evaluation, Not Architecture, Drives Virtual-Screening Conclusions

    [https://arxiv.org/abs/2612.17675](https://arxiv.org/abs/2612.17675)

    该研究在ChEMBL抗疟活性预测的严格结构划分下系统比较经典机器学习与深度学习模型，发现虚拟筛选的结论主要由评估方式（数据划分策略与评价指标）决定，而非模型架构本身。

    

    机器学习虚拟筛选通常以随机划分数据上的准确率和ROC-AUC来评判，由此产生了两种反复出现的论调：其一，深度学习优于简单基线模型；其二，严重的类别不平衡使筛选模型毫无用处。我们在严格的基于结构的划分（structural split）下，针对ChEMBL数据集上的抗疟活性预测，对这两种论调进行了严谨的检验。我们将七种经典分类器在两种分子表示下与预训练化学Transformer（ChemBERTa-2）及三种图神经网络（GCN、GAT、MPNN）进行比较，采用了多种子重复实验、自举置信区间、类别加权训练、富集指标（EF、BEDROC、recall@k）、模拟筛选活动、不平衡程度扫描、学习曲线以及随机划分与结构划分的对比。研究得出三个发现。首先，就ROC-AUC而言，无论是简单模型还是深度学习模型都不占绝对优势：基于描述符的随机森林、MLP和XGBoost（AUC约……）（摘要原文在此处截断）

    arXiv:2612.17675v1 Announce Type: cross  Abstract: Machine-learning virtual screening is routinely judged by accuracy and ROC-AUC on randomly split data, producing two recurring narratives: that deep learning outperforms simple baselines, and that severe class imbalance makes screening models useless. We investigate both narratives rigorously for antimalarial activity prediction on the ChEMBL dataset under a strict structural split. We compare seven classical classifiers over two molecular representations with a pretrained chemical transformer (ChemBERTa-2) and three graph neural networks (GCN, GAT, MPNN), using multi-seed repeats, bootstrap confidence intervals, class-weighted training, enrichment metrics (EF, BEDROC, recall@k), simulated screening campaigns, imbalance sweeps, learning curves, and a random-vs-structural split comparison. Three findings emerge. First, by ROC-AUC neither simple nor deep-learning models dominate: descriptor-based Random Forest, MLP, and XGBoost (AUC $\ap
    
[^187]: 吉他过载踏板虚拟模拟建模中神经架构与条件化策略的基准测试

    Benchmarking Neural Architectures and Conditioning Strategies for Virtual Analog Modeling of Guitar Overdrive Pedals

    [https://arxiv.org/abs/2612.17671](https://arxiv.org/abs/2612.17671)

    本文利用最大的公开数据集pOD-set，对吉他过载踏板参数化虚拟模拟建模中的各类神经架构和FiLM条件化机制进行了系统性基准测试，解决了该领域缺乏公平比较标准的问题。

    

    虚拟模拟建模旨在以数字方式重现模拟音频设备的行为。其中，吉他踏板（尤其是过载踏板）提供了一个极具研究价值的应用场景。由于其强非线性动态特性和用户可调节的控制器，过载踏板代表了一个特别具有挑战性的应用。尽管神经网络在黑盒虚拟模拟建模中已展现出令人瞩目的成果，但由于缺乏统一的数据集、实验协议和评估指标，层出不穷的模型架构和条件化策略使得公平比较变得愈发困难。本文利用参数化过载数据集——迄今为此类任务专门设计的规模最大的公开数据集——对用于吉他过载踏板参数化建模的神经架构以及特征级线性调制条件化机制进行了全面的基准测试。

    arXiv:2612.17671v1 Announce Type: new  Abstract: Virtual Analog (VA) modeling aims to digitally reproduce the behavior of analog audio devices. Among these, an interesting use case is provided by guitar pedals, in particular overdrive pedals. They represent a particularly challenging application because of the strong nonlinear dynamics and user-adjustable controls that characterize them. While neural networks have demonstrated promising results for black-box VA modeling, the growing number of proposed architectures and conditioning strategies has made fair comparison increasingly difficult due to the lack of homogeneous datasets, experimental protocols, and evaluation metrics. This article presents a comprehensive benchmark of neural architectures and Feature-wise Linear Modulation (FiLM) conditioning mechanisms for the parametric modeling of guitar overdrive pedals using the Parametric OverDrive Dataset (pOD-set), the largest publicly available dataset specifically designed for this t
    
[^188]: 将分布外检测应用于临床实践：为代表性不足的患者保障ADFICE_IT跌倒风险预测的可靠性

    Putting Out-of-Distribution Detection into Clinical Practice: Safeguarding ADFICE_IT Fall Risk Predictions for Underrepresented Patients

    [https://arxiv.org/abs/2612.17669](https://arxiv.org/abs/2612.17669)

    该研究将基于自编码器的分布外检测方法落地于真实临床场景，用于识别老年门诊中与ADFICE_IT跌倒风险预测模型开发人群差异较大的代表性不足患者，并评估模型在这些患者上的可靠性，以支持更安全的临床决策。

    

    目的：展示如何将分布外（OOD）检测应用于临床实践，以识别与ADFICE_IT跌倒预测模型开发人群特征不同的患者——对于这些患者，模型可能提供不可靠的预测，从而支持更安全的临床决策。方法：ADFICE_IT模型最初基于社区居住老年人的数据开发，并被集成到一个正在临床试验中评估的临床决策支持系统中。我们将基于自编码器的OOD检测方法应用于一个前瞻性收集的老年门诊患者外部数据集，以识别其特征与模型开发人群存在差异的患者。随后，我们比较了被识别为代表性不足的患者与其余患者在模型区分度、校准度和预测误差方面的表现。我们还研究了与[原文此处截断]相关的患者特征。

    arXiv:2612.17669v1 Announce Type: new  Abstract: Purpose: To demonstrate how out-of-distribution (OOD) detection can be used in clinical practice to identify patients who differ from those represented in the development of the ADFICE_IT fall prediction model and for whom the model may provide unreliable predictions, supporting safer clinical decision-making.   Methods: The ADFICE_IT model was originally developed using data from community-dwelling older adults and implemented in a clinical decision support system being evaluated in an ongoing clinical trial. We applied an autoencoder-based OOD detection approach to a prospectively collected external dataset of geriatric outpatients to identify patients whose characteristics differed from those of the model's development population. We then compared model discrimination, calibration, and prediction error between patients identified as underrepresented and the remaining patients. We also examined the patient characteristics associated wi
    
[^189]: 基于神经网络的非凸多阶段随机优化框架

    A Neural Network-based Framework for Non-convex Multistage Stochastic Optimization

    [https://arxiv.org/abs/2612.17666](https://arxiv.org/abs/2612.17666)

    本文提出MSNNP框架，通过离线训练各阶段神经网络来近似成本函数并将其作为约束嵌入阶段子问题，从而在不依赖凸性假设的情况下高效求解非凸多阶段随机优化问题。

    

    许多序贯决策问题，如能源系统运行和库存管理，都被建模为多阶段随机优化（MSSO）问题。标准求解方法存在局限性：扩展形式（EF）的规模会随阶段数和场景数的增加呈指数级增长，而随机对偶动态规划（SDDP）依赖于凸性假设，无法直接应用于非凸问题。本文提出了多阶段随机神经网络规划（MSNNP），这是一种将神经网络与数学规划相结合的学习型优化框架。遵循近似动态规划的原理，MSNNP训练针对各阶段的神经网络来近似成本函数（cost-to-go），并将训练好的网络作为约束嵌入到各阶段子问题中。这些网络只需离线训练一次，即可在不同的时间跨度和场景集之间重复使用。我们进一步推导了误差传播界，表明所近似……

    arXiv:2612.17666v1 Announce Type: new  Abstract: Many sequential decision problems, such as energy system operation and inventory management, are modeled as multistage stochastic optimization (MSSO) problems. Standard solution methods have limitations: the extensive form (EF) grows exponentially with the number of stages and scenarios, and stochastic dual dynamic programming (SDDP) relies on convexity and does not apply directly to non-convex problems. This paper proposes Multistage Stochastic Neural Networks Programming (MSNNP), a learning-based optimization framework that combines neural networks with mathematical programming. Following the approximate dynamic programming principle, MSNNP trains stage-specific neural networks to approximate cost-to-go functions, and embeds the trained networks as constraints in the stagewise subproblems. The networks are trained offline once and reused across horizons and scenario sets. We further adapt an error-propagation bound showing that the app
    
[^190]: 面向嵌入路由器与决策模型的无标签校正方法

    Label-Free Corrections for Embedding Routers and Decision Models

    [https://arxiv.org/abs/2612.17661](https://arxiv.org/abs/2612.17661)

    无标签校正方法（kNN平滑与T3A）可将嵌入路由器和决策模型的准确率提升6-8个百分点，增益随选项数量和路由器错误率增长，但平衡类校正（如Sinkhorn）在流量分布偏斜时会严重损害性能。

    

    嵌入路由器将每个查询发送到最接近的选项，而少数选项被选中的频率远超其应有的水平。无标签校正方法利用历史查询库对选项进行重新打分，在服务时无需任何标签。我们在一项预注册研究中进行了测试，涵盖四个意图数据集和八个编码器，并事后扩展至29个后续模型（包括LLM决策模型），在开发集上进行评估。在没有先验的情况下，kNN平滑为开放编码器带来了约6个百分点的提升，测试时模板调整（T3A）约8个百分点（两者均为探索性结果）。在数据集内部，正如预注册所预期的，增益随选项数量的增加而增长，并大致与原始路由器的错误率同步增长（事后分析）。平衡类校正方法（即均衡每个选项被选中的频率）在偏斜的流量分布上会适得其反：在一项受控研究中，一旦最繁忙的意图份额达到平均水平的16-27倍，Sinkhorn便损失了约19个百分点。

    arXiv:2612.17661v1 Announce Type: cross  Abstract: Embedding routers send each query to the closest option, and a few options win far more often than they should. Label-free corrections re-score the options from a bank of past queries and need no labels at serving time. We test them in a pre-registered study of four intent datasets and eight encoders, extended post hoc, on development splits, to 29 later models that include LLM decision models. Without a prior, kNN smoothing added about 6 points for open encoders, and test-time template adjustment (T3A) about 8 (both exploratory). Within a dataset, the gain grew with the number of options, as pre-registered, and roughly in step with the raw router's error (post hoc). Balancing corrections, which even out how often each option is picked, backfire on skewed traffic: in a controlled study, Sinkhorn lost about 19 points once the busiest intent drew 16-27 times the mean share. Given the traffic prior as its target, it kept gaining at every 
    
[^191]: SIS-NODE：一种用于时空交通传播的物理信息图神经常微分方程

    SIS-NODE: A Physics-Informed Graph Neural ODE for Spatiotemporal Traffic Propagation

    [https://arxiv.org/abs/2612.17647](https://arxiv.org/abs/2612.17647)

    该论文提出SIS-NODE框架，创造性地将网络化SIS传染病模型适配为交通领域的路段级ODE物理约束，用以引导图神经ODE学习交通拥堵的时空传播动态，并在真实数据的短期和长期预测任务中超越了物理交通模型与物理信息神经ODE基线。

    

    理解交通拥堵如何在路网中传播，对于城市交通运营与管理至关重要。本文提出了SIS-NODE，这是一种由SISneT引导的、面向时空交通传播的物理信息图神经常微分方程（ODE）框架。首先，我们将网络化的易感-感染-易感（SIS）模型适配到交通领域（SISneT），构建了一个路段级别的常微分方程系统。接着，图神经ODE在SISneT的指导下，通过基于路段层面流量守恒的物理信息损失函数，从观测轨迹中学习宏观密度动态。基于真实世界数据——高速公路路段（NGSIM US-101）和雅典城市街道网格（pNEUMA）——的实验表明，SIS-NODE在短期和长期交通预测任务中均优于物理交通模型和物理信息神经ODE基线。

    arXiv:2612.17647v1 Announce Type: new  Abstract: Understanding how traffic congestion propagates across road networks is crucial for urban traffic operation and management. This paper proposes SIS-NODE, a physics-informed graph neural ordinary differential equation (ODE) framework for spatiotemporal traffic propagation guided by SISneT. First, we adapt the networked Susceptible-Infected-Susceptible (SIS) model to traffic (SISneT), a road-segment level ordinary differential equation (ODE) system. Next, a graph neural ODE learns the macroscopic density dynamics from observed trajectories under the guidance of SISneT through physics-informed losses from link-level flow conservation. Experiments using real world data from a highway stretch (NGSIM US-101) and an urban street grid (pNEUMA, Athens) demonstrate that SIS-NODE outperforms physical traffic models and physics-informed neural ODE baselines across short- and long-term traffic prediction tasks.
    
[^192]: Luxical 2.0：升级版词法-稠密嵌入模型

    Luxical 2.0: Upgraded Lexical-Dense Embeddings

    [https://arxiv.org/abs/2612.17639](https://arxiv.org/abs/2612.17639)

    Luxical 2.0 从软件、架构和训练三个维度升级了可在商用 CPU 上运行的轻量级词法-稠密文本嵌入模型，发布了支持多语言的开放权重模型 Luxical-Two，并将端到端 CPU 吞吐量提升超过 60%。

    

    arXiv:2612.17639v1 公告类型：新 摘要：Luxical 的发布引入了通用型词法-稠密文本嵌入模型，其轻量程度足以在普通商用 CPU 上运行。Luxical 证明了预训练嵌入的灵活性可以与词法词袋 n-gram 模型的速度相结合，并且蒸馏技术可以将大型 transformer 嵌入模型的语义先验迁移到基于截然不同的文本特征化方式运行的学生模型中。在 Luxical 2.0 中，我们从三个不同的维度——软件、架构和训练——对 Luxical 方法进行了升级，并发布了一个新的开放权重模型 Luxical-Two，该模型超越了 Luxical-One 仅限英语的适用范围。在软件方面，luxical 2.0 版本将整个技术栈迁移到单一的 PyTorch 运行时上，从而实现更简单的模型检查点和原生 GPU 支持，同时更快的子词分词使端到端 CPU 吞吐量提升了超过 60%。在架构方面，我们引入了频率感知的块稀疏 n-gram 嵌

    arXiv:2612.17639v1 Announce Type: new  Abstract: The release of Luxical introduced general-purpose lexical-dense text embedding models lightweight enough to run on commodity CPUs. Luxical showed that the flexibility of pretrained embeddings can be paired with the speed of lexical bag-of-ngrams models, and that distillation can transfer the semantic priors from large transformer embedding models to students operating on dramatically different featurizations of text. With Luxical 2.0 we upgrade the Luxical approach along three distinct axes -- software, architecture, and training -- and release a new open-weights model, Luxical-Two, generalized beyond the English-only domain of Luxical-One. On the software side, the luxical 2.0 release moves the stack onto a single PyTorch runtime for simpler checkpointing and native GPU support, while faster subword tokenization increases end-to-end CPU throughput by over 60%. On the architecture side, we introduce frequency-aware block-sparse n-gram em
    
[^193]: 面向表面码的硬件高效循环神经网络译码器：迈向实时FPGA部署

    Hardware-Efficient Recurrent Neural Decoders for Surface Codes: Toward Real-Time FPGA Deployment

    [https://arxiv.org/abs/2612.17631](https://arxiv.org/abs/2612.17631)

    该研究提出了基于GRU的硬件高效神经网络译码器用于旋转表面码纠错，逻辑错误率比MWPM降低14.3-41.8%，并通过在X和Z译码器间共享循环层将参数量减少31-50%，为实现实时FPGA部署迈出了重要一步。

    

    实时表面码量子纠错需要能够在经典硬件资源和时序约束下运行的精确译码器。在边缘硬件上运行译码算法可能具有扩展优势，而将其共置于低温环境中甚至可带来进一步的节省。这促使人们研究可转化为硬件实现的高效译码器。我们研究了基于门控循环单元（GRU）的神经网络译码器，用于距离 d=5,7,9 的旋转表面码，并在模拟电路级噪声下进行测试。在测试的 0.3%、0.4% 和 0.5% 物理错误率下，单基 Z 存储器 GRU 译码器相对于非关联最小权重完美匹配（MWPM）译码器将逻辑错误概率降低了 14.3-41.8%。在 p=0.4% 时，通过在 X 和 Z 存储器译码器之间共享循环层，可将总参数量减少 31-50%，同时在两个基上均保持优于非关联 MWPM 的性能。

    arXiv:2612.17631v1 Announce Type: cross  Abstract: Real-time surface-code quantum error correction requires accurate decoders that operate within the resource and timing constraints of classical hardware. There may be scaling advantages to running decoding algorithms on edge hardware, with the possibility of co-locating in the cryogenics offering even further savings. This motivates studies of efficient decoders that may be translated to hardware. We study neural-network decoders based on gated recurrent units (GRUs) for rotated surface codes at distances d=5,7,9 under simulated circuit-level noise. Across the tested physical error rates of 0.3%, 0.4%, and 0.5%, single-basis Z-memory GRU decoders reduce logical error probabilities by 14.3-41.8% relative to uncorrelated minimum-weight perfect matching (MWPM). At p=0.4%, sharing recurrent layers between X- and Z-memory decoders reduces the total parameter count by 31-50% while retaining an advantage over uncorrelated MWPM in both bases. 
    
[^194]: 多视角总是更好吗？PRISM-ECG：用于心电图分类的表示评估

    Is Multi-View Always Better? PRISM-ECG:Evaluating Representations for ECG Classification

    [https://arxiv.org/abs/2612.17627](https://arxiv.org/abs/2612.17627)

    PRISM-ECG在统一协议下系统评估了12种ECG多视角表示变换，发现经过任务特定视角选择的简单模型（如梯度提升和图神经网络）能以极少的参数量逼近甚至超越大型CNN，说明多视角的性能增益并非单纯来自视角多样性本身。

    

    多视角表示已被用于提升心电图（ECG）分类性能。然而，定义各个视角的变换往往是临时随意选择的，而对模型容量和集成效应的控制也经常被忽视，这导致哪些表示对不同任务有益、以及性能提升是否源于视角多样性本身仍不明确。我们提出了PRISM-ECG，在统一协议下对12种将ECG变换为序列、图像和图视角的方法进行系统评估，采用任务特定的视角选择，并在访问测试集之前预先注册了最终评估方案。在三个数据集上，基于所选视角并使用数学定义特征的梯度提升方法达到了接近MiniROCKET的AUROC。在PTB-XL数据集上，一个图神经网络以少58倍的参数量，取得了与33.6M参数CNN相差不到0.3个点的AUROC。在事后分析中，该模型与Inception1D的融合超越了那个CNN，并取得了相似的点估计性能。

    arXiv:2612.17627v1 Announce Type: new  Abstract: Multi-view representations have been used to improve ECG classification. However, the transformations defining each view are often chosen ad hoc, while controls for model capacity and ensemble effects are frequently overlooked, leaving unclear which representations benefit different tasks and whether gains arise from view diversity itself. We present PRISM-ECG, a systematic evaluation of 12 ECG transformations into series, image and graph views under a common protocol, with task-specific view selection and a final evaluation registered before accessing the test sets. Across three datasets, gradient boosting on selected views achieves AUROC close to MiniROCKET using mathematically defined features. On PTB-XL, a graph neural network achieves AUROC within 0.3 points of a 33.6M-parameter CNN with 58$\times$ fewer parameters. In a post-hoc analysis, its fusion with Inception1D outperforms that CNN and achieves a similar point estimate to the 
    
[^195]: 用于表示物理系统的神经网络：它们究竟学到了什么？

    Neural Networks for the Representation of Physical Systems: What Do They Learn?

    [https://arxiv.org/abs/2612.17617](https://arxiv.org/abs/2612.17617)

    本研究将功率半导体芯片的三维热传导问题精确简化为平板、线段和单节点模型，并把MLP、CNN、LSTM、Transformer和FNO等神经网络解释为FIR/IIR滤波器、学习模板和谱滤波器，揭示了输入窗口、记忆类型和空间耦合等架构选择如何决定网络能否表示底层物理，且同一物理任务下不同架构的误差可相差两个数量级。

    

    神经网络越来越多地被用于直接从数据中表示物理系统，然而决定网络能否表示物理特性的关键选择——例如输入窗口、记忆类型或空间耦合方式——却很少与所学习的系统本身相关联。本研究以液冷铜散热器上功率半导体芯片的热行为作为一个透明的测试案例，该三维热传导问题可被精确地简化为平板、直线和单节点模型。多层感知机（MLP）、时间与空间卷积神经网络（CNN）、长短期记忆网络（LSTM）、卷积LSTM、Transformer以及傅里叶神经算子（FNO）被解释为有限与无限脉冲响应（FIR、IIR）滤波器、学习到的差分模板以及谱滤波器，并在统一的任务工况下进行比较。在相同的物理场景下，误差跨越了两个数量级……

    arXiv:2612.17617v1 Announce Type: new  Abstract: Neural networks are increasingly used to represent physical systems directly from data, yet the choices that decide whether a network can represent the physics at all, such as the input window, the type of memory, or the spatial coupling, are rarely related to the system that is learned. This study uses the thermal behavior of power semiconductor chips on a liquid-cooled copper heat spreader as a transparent test case, whose three-dimensional heat conduction problem is reduced exactly to a plate, a line, and a single node. Multi-Layer Perceptrons (MLPs), temporal and spatial Convolutional Neural Networks (CNNs), Long Short-Term Memory (LSTM) networks, convolutional LSTMs, Transformers, and Fourier Neural Operators (FNOs) are interpreted as Finite and Infinite Impulse Response (FIR, IIR) filters, learned stencils, and spectral filters, and are compared on a common mission profile. The error spans two orders of magnitude for the same physi
    
[^196]: 分布漂移下的总体梯度均衡

    Population Gradient Equilibrium under Distribution Drift

    [https://arxiv.org/abs/2612.17612](https://arxiv.org/abs/2612.17612)

    该论文研究在分布漂移情形下如何在部署时实现总体梯度均衡，提出 GD 检查点采样与滚动批优化两种方法，并给出将期望部署梯度精确分解为端点项和失配项的有限时间恒等式。

    

    梯度均衡是指沿着一个在线序列的平均损失梯度收敛于零，从而给出关于偏差和校准的可解释性保证。然而，过去观测值上的平衡并不一定意味着在下一时间步能做出准确预测。分布漂移可能使预测器在部署时产生系统性偏差或校准失准。我们研究了实现部署时总体梯度均衡的两条途径。一条途径是从恒定步长的在线梯度下降（GD）轨迹中抽取一次迭代，我们称之为 GD 检查点采样。另一种是滚动批优化，即在最近一段观测窗口上拟合模型。我们在下一个观测值（它可能依赖于训练历史）上评估这两种方法。对于检查点采样，一个精确的有限时间恒等式将期望部署梯度分解为一个端点项——衡量在线迭代的净移动量——以及一个失配项……

    arXiv:2612.17612v1 Announce Type: cross  Abstract: Gradient equilibrium means that the average loss gradient along an online sequence converges to zero, yielding interpretable guarantees on bias and calibration. However, balance over past observations need not translate into accurate predictions at the next time step. Distribution drift can leave a predictor systematically biased or miscalibrated when it is deployed. We study two routes to deployment-time population gradient equilibrium. One route draws an iterate from a trajectory of constant-step online gradient descent (GD), a procedure we call GD checkpoint sampling. The other, rolling batch optimization, fits a model on a recent window of observations. We evaluate both methods on the next observation, which may depend on the training history. For checkpoint sampling, an exact finite-time identity separates the expected deployment gradient into an endpoint term, measuring net movement of the online iterates, and a mismatch term, co
    
[^197]: 面向生成式推荐的序列因式分解

    Factorizing Sequences for Generative Recommendation

    [https://arxiv.org/abs/2612.17611](https://arxiv.org/abs/2612.17611)

    提出PAIR框架，将交互序列因式分解——由“一起使用的物品对”塑造语义ID（PairCode分词器使共同使用的物品共享首个词元），由“物品出现的先后方向”对候选进行重排序——从而解决生成式推荐中可替代物品因共享SID前缀而导致推荐同质化、无法预测下一个购买物品的问题。

    

    一个购买了野营炉的用户接下来往往会购买锅具，然而在此类购买数据上训练的典型生成式推荐器仍可能推荐其他的炉子。该推荐器之所以失效，是因为它为每个物品生成的语义ID（SID）在训练之前就由该物品的内容所固定，因此可能互相替代的物品会共享相同的SID前缀。要改变哪些物品共享前缀，交互序列必须参与塑造被生成物品的SID；但即便如此，共享前缀是对称的，无法记录哪个物品在先、哪个在后。为此，我们提出了PAIR，对序列进行因式分解：哪些物品被一起使用来塑造SID，而哪个物品在后来塑造排序。PAIR的分词器PairCode让被一起使用的物品拥有相同的第一个词元，该词元从以任意顺序统计的连续物品对中学习得到。随后PAIR利用这些物品对的方向对解码出的候选物品进行重排序。由于第一个词元汇集了跨物品的证据……（原文摘要在此处截断）

    arXiv:2612.17611v1 Announce Type: cross  Abstract: A user who buys a camp stove often buys a pot next, yet a typical generative recommender trained on such purchases can still recommend other stoves. The recommender fails because the semantic ID (SID) it generates for each item is fixed from that item's content before training, so items that could substitute for each other share an SID prefix. To change which items share a prefix, interaction sequences must shape the SID of the generated item, and even then a shared prefix is symmetric and cannot record which item comes next. We therefore introduce PAIR, which factorizes the sequence. Which items are used together shapes the SID, and which item comes next shapes the ranking. The tokenizer of PAIR, PairCode, gives items used together the same first token, learned from consecutive pairs counted in either order. PAIR then re-ranks the decoded candidates with the direction of those pairs. Because the first token pools evidence across the i
    
[^198]: CoMask：基于集群的去中心化学习中的协同掩码方法

    CoMask: Collaborative Masking in Cluster-based Decentralized Learning

    [https://arxiv.org/abs/2612.17610](https://arxiv.org/abs/2612.17610)

    提出CoMask去中心化联邦学习框架，通过基于语义差异的客户端自主聚类与集群级协同剪枝掩码相结合，有效应对非独立同分布数据挑战，同时显著降低通信开销并保持模型精度。

    

    联邦学习（FL）面临的两个基本挑战是处理非独立同分布数据（non-IID）和降低通信开销。为解决这些问题，我们提出了CoMask（协同掩码），这是一个去中心化的联邦学习框架，它将客户端自主聚类与集群级协作模型剪枝相结合。客户端根据本地数据嵌入的语义差异性自组织形成集群，并通过去中心化协议选举集群领导者。在集群内部，CoMask协同构建剪枝掩码，从而获得统一的、通信高效的集群模型，显著减小了传输模型更新的大小。在HARBox、FEMNIST和CIFAR-10数据集上的大量实验表明，CoMask在异构环境下改善了精度与通信之间的权衡。在默认配置下，CoMask在精度损失有限的情况下大幅降低了通信成本，并且在某些设置下还能提高全局准确率。

    arXiv:2612.17610v1 Announce Type: new  Abstract: Two fundamental challenges in Federated Learning (FL) are handling non-IID data and reducing communication overhead. To address these, we introduce CoMask (Collaborative Masking), a decentralized FL framework that combines autonomous client clustering with collaborative cluster-level model pruning. Clients self-organize into clusters based on the semantic dissimilarity of local data embeddings and elect a cluster leader via decentralized protocols. Within clusters, CoMask collaboratively constructs a pruning mask to derive a unified, communication-efficient cluster model, significantly reducing the size of transmitted model updates. Extensive experiments on HARBox, FEMNIST, and CIFAR-10 show that CoMask improves the accuracy-communication trade-off across heterogeneous settings. In its default configuration, CoMask reduces communication costs substantially with limited accuracy degradation, and in some settings it also improves global ac
    
[^199]: 基于内在对称性从感知中涌现的符号性原始语言

    Emergence of Symbolic Proto-Language from Perception via Intrinsic Symmetry

    [https://arxiv.org/abs/2612.17606](https://arxiv.org/abs/2612.17606)

    该论文提出以内在物理对称性引导自监督学习，使神经网络在无标签条件下从视觉和音频感知中涌现出可泛化的离散符号结构及其关系（如加法运算和音阶关系）。

    

    人工智能与认知科学中的一个核心问题是：语言式的符号结构如何从感知经验中产生。在这项工作中，我们展示了当自监督学习过程受到内在物理对称性引导时，离散符号及其上下文关系可以在神经网络中涌现。在没有任何预定义标签的情况下，我们的模型仅通过分组视觉场景的训练，就能获得可泛化的数值结构，该结构支持超出训练经验之外的加法运算，并能迁移到新颖的视觉形式上。同样的机制还使模型能够仅从原始音频中发现音高与音阶关系。总之，我们的发现表明内在物理对称性是一种生成性原则，能够将感知组织成可泛化的符号结构。

    arXiv:2612.17606v1 Announce Type: new  Abstract: A central question in artificial intelligence and cognitive science is how language-like symbolic structure arises from perceptual experience. In this work, we show that discrete symbols and their contextual relations can emerge in neural networks when the self-supervised learning process is guided by intrinsic physical symmetry. Without predefined labels, our model trained only on grouped visual scenes can acquire a generalizable numerical structure that supports addition beyond its training experience and transfers across novel visual forms. The same mechanism also enables a model to discover pitches and scale relations from raw audio alone. Together, our findings identify intrinsic physical symmetry as a generative principle that organizes perception into generalizable symbolic structures.
    
[^200]: 被注意力饿死：通过瞬态语言建模辅助损失缓解稀疏MoE中的静默专家死亡

    Starved by Attention: Mitigating Silent Expert Death in Sparse MoEs via Transient Language-Modeling Auxiliary Loss

    [https://arxiv.org/abs/2612.17604](https://arxiv.org/abs/2612.17604)

    针对稀疏MoE预训练中早期专家层因学习信号衰减而“静默死亡”的问题，本文提出LLAL方法，在训练初期向第一个MoE层临时附加语言建模辅助损失，以不到0.4%的额外计算开销实现1.20倍计算效率提升并显著改善负载均衡。

    

    稀疏混合专家（MoE）语言模型在预训练过程中，可能在平滑的损失曲线和均衡的稳态路由表象之下，悄然失去对整个下层路由专家库的功能性使用——我们将这种失效模式称为“静默专家死亡”。我们观察到这些坍塌的早期层在短暂的初始窗口之后接收到严重衰减的学习信号，为此提出将语言建模损失作为辅助损失（LLAL）：该方法在训练开始时向第一个MoE层附加一个临时的下一个词预测损失（复用主输出头），并在之后将其完全移除。LLAL在大规模训练中仅增加不到0.4%的额外训练FLOPs，且不引入任何永久参数或推理开销，根据我们拟合的缩放定律可带来1.20倍的计算效率提升，在最高1800亿参数规模下持续改善下游准确率，同时在不直接干预路由的情况下显著改善了路由器负载均衡。

    arXiv:2612.17604v1 Announce Type: new  Abstract: Sparse mixture-of-experts (MoE) language models can lose functional use of entire lower-layer routed-expert banks during pretraining behind smooth loss curves and balanced steady-state routing---a failure mode we call silent expert death. Observing that these collapsed early layers receive severely weakened learning signals after a brief initial window, we introduce Language Modeling Loss as an Auxiliary Loss (LLAL), which attaches a temporary next-token prediction loss---reusing the primary output head---to the first MoE layer at the start of training and removes it entirely thereafter. Adding less than 0.4% extra training FLOPs at scale and zero permanent parameters or inference cost, LLAL yields a $1.20\times$ improvement in computation efficiency according to our fitted scaling law, consistently improves downstream accuracy up to 180B parameters, and also significantly improves router load balance without targeting routing directly. 
    
[^201]: KnitDraft：用于学习工业针织机编程的专家修订基准数据集

    KnitDraft: A Benchmark of Expert Revisions for Learning Industrial Knitting-Machine Programming

    [https://arxiv.org/abs/2612.17594](https://arxiv.org/abs/2612.17594)

    该论文发布了首个记录工业针织机专家编程与修订过程的公开基准数据集KnitDraft，包含158个Stoll SINTRAL程序及其实测线圈密度，为学习工业针织机编程提供了宝贵的数据基础。

    

    在电脑横机上编织的每一款新款式都需要一个程序，该程序由专业人员编写，他们需要将服装尺寸转换为针数和横列数，选择线圈结构和参数设置，并在每次编织试样后对程序进行修订。机器针织领域的研究已经产生了用于形状和图案的编译器及设计工具，但几乎没有公开数据展示实际生产程序是如何编写和修正的。本文描述了美国一家针织品开发机构所保存的专家编程记录，发布了包含来自102个试样的158个Stoll SINTRAL程序的去标识化基准数据集，每个程序均与在编织试样上实测的线圈密度配对，并报告了专家修订的具体特征。在相邻版本之间，专家平均修改了程序约一半的内容，且55%的修订涉及线圈长度的设置更改。一个复制最接近早期程序的检索基线……（原文摘要在此处被截断）

    arXiv:2612.17594v1 Announce Type: new  Abstract: Every new style knitted on a computerized flat-knitting machine needs a program, and that program is written by a specialist who converts garment measurements into needle and course counts, chooses stitch structures and settings, and revises the program after each knitted sample. Research on machine knitting has produced compilers and design tools for shapes and patterns, but almost no public data shows how production programs are written and corrected. We describe a record of expert programming kept at a U.S. knitwear development facility, release a de-identified benchmark of 158 Stoll SINTRAL programs from 102 swatches, each paired with the stitch density measured on the knitted swatch, and report what the expert revisions look like. Between consecutive versions, the expert changed a median of about half of a program, and 55 percent of revisions changed a stitch-length setting. A retrieval baseline that copies the closest earlier progr
    
[^202]: 人机决策中的“一致性陷阱”

    The Agreement Trap in Human-AI Decision-Making

    [https://arxiv.org/abs/2612.17588](https://arxiv.org/abs/2612.17588)

    该论文揭示了两阶段人机选拔流程中的“一致性陷阱”：即使算法筛选器与人类专家各自都能准确预测候选人质量，二者之间的过度一致仍会使整体选拔质量劣于随机初筛，并通过解析模型刻画了区分利弊的临界一致性阈值。

    

    在许多大规模筛选场景中，企业采用两阶段流程：先由算法筛选器对候选人进行初筛（生成候选短名单），再由人类专家评估短名单上的候选人并做出最终选择。在这些场景中，筛选器通常被训练来复现专家的决策，并依据其与专家的一致程度来评估其优劣。其背后的逻辑是：如果专家被公认为候选人质量的良好评判者，那么筛选器与专家之间更高的一致性必然有助于、或至少不会损害整体选拔质量。我们证明，当筛选器与专家之间存在过度一致时，筛选器反而可能损害整体选拔质量，效果甚至不如随机初筛——即使筛选器和专家各自都能较好地预测候选人质量。基于两阶段流程的解析模型，我们刻画了临界一致性阈值，高于该阈值时（摘要在此处截断）……

    arXiv:2612.17588v1 Announce Type: new  Abstract: In many high-volume selection settings, firms use a two-stage pipeline where an algorithmic screener shortlists candidates before a human expert evaluates the shortlisted candidates and makes the final selection. In these settings, the screener is often trained to reproduce expert decisions and evaluated based on how closely it agrees with the expert. The logic is that if the expert is known to be a good judge of candidate quality, then higher agreement between the screener and the expert must be helpful, or at least not harmful, to the overall selection quality. We show that when there is excessive agreement between the screener and the expert, the screener can be detrimental to the overall selection quality compared to random shortlisting, even when both the screener and the expert can predict candidate quality well on their own. Using an analytical model of a two-stage pipeline, we characterize the critical agreement threshold above w
    
[^203]: LENS：一种基于日志证据的神经符号智能体，用于5G日志追踪的大规模分析

    LENS: A Log-Evidence-Grounded Neuro-Symbolic Agent for Large-Scale Analytics over 5G Log Traces

    [https://arxiv.org/abs/2612.17584](https://arxiv.org/abs/2612.17584)

    LENS是一种基于日志证据的神经符号智能体流水线，通过本体将运营商描述与5G日志中的底层实现事件相连接，使算力受限环境下的小型开源语言模型能够在本地对数百万行的5G日志追踪进行可靠的大规模分析。

    

    日志是工程化系统的语言。在5G网络中，日志追踪可能跨越数百万行，并使用特定于实现的格式。回答一个分析性问题（例如某个用户的多少数据包跨越了某一层，或某个步骤花费了多长时间），需要收集散布在日志追踪中的证据。数据库使全日志计算成为可能，但语言模型仍必须将请求转换为具体的实现事件、识别相关记录并正确关联它们。由于涉及敏感的操作细节，处理需要在运营商控制的基础设施上靠近网络进行，而这种算力受限的环境更适合使用较小的开源权重模型。我们提出了LENS，这是一种神经符号智能体流水线，其本体将运营商层面的描述与实现事件联系起来，并识别组装证据所需的关系。在查询时，本体引导的翻译器生成结构化问题，规划器指定所需的证据并……

    arXiv:2612.17584v1 Announce Type: new  Abstract: Logs are the language of engineered systems. In 5G networks, log traces can span millions of lines and use implementation-specific formats. Answering an analytical question, such as how many packets of one user crossed a layer or how long a step took, requires evidence scattered across the log trace. A database makes full-log computation possible, but a language model must still translate the request into implementation events, identify the relevant records, and relate them correctly. Sensitive operational detail motivates processing near the network on operator-controlled infrastructure, where limited compute favors smaller open-weight models. We present LENS, a neuro-symbolic agentic pipeline whose ontology connects operator descriptions to implementation events and identifies the relationships needed to assemble evidence. At query time, an ontology-guided Translator produces a structured question, a Planner specifies the evidence and 
    
[^204]: 轻量级Transformer自编码器高效压缩3D分子结构

    Lightweight Transformer Autoencoders Efficiently Compress 3D Molecular Structures

    [https://arxiv.org/abs/2612.17576](https://arxiv.org/abs/2612.17576)

    该论文受小型语言模型的启发，通过对开源LDM分子生成器中的自编码器进行参数与维度消融研究，证明轻量级Transformer自编码器能够高效压缩3D分子结构并保持生成性能。

    

    扩散模型已成为结构生物学和计算化学的核心支柱，支撑着最先进的从头3D分子设计和基于结构的生成建模流程。虽然许多生成系统依赖SE(3)等变图神经网络进行分子生成，但最近的潜在扩散模型（LDM）架构已经证明，在连续潜空间上运行的无约束、基于Transformer的网络可以实现具有竞争力的生成性能。这种两阶段框架通常将高容量的变分自编码器（VAE）与扩散Transformer（DiT）配对使用。受小型语言模型（SLM）范式的启发——即通过有针对性的参数缩减，以更低的计算成本获得具有竞争力的表示能力——我们研究了开源LDM分子生成器All-atom的参数和维度消融

    arXiv:2612.17576v1 Announce Type: new  Abstract: Diffusion models have emerged as central pillars in structural biology and computational chemistry, underpinning state-of-the-art pipelines for \emph{de novo} 3D molecular design and structure-based generative modeling. While many generative systems rely on $SE(3)$-equivariant graph neural networks for molecular generation, recent Latent Diffusion Model (LDM) architectures have demonstrated that unconstrained, Transformer-based networks operating over continuous latent spaces can achieve competitive generative performance. Such two-stage frameworks typically pair a high-capacity Variational Autoencoder (VAE) with an accompanying Diffusion Transformer (DiT). Drawing inspiration from the paradigm of Small Language Models (SLMs), rooted in targeted parameter reduction to yield competitive representational capability at lower computational cost, we investigate the parameter and dimensional ablation of the open LDM molecular generator All-ato
    
[^205]: 一次混合，共同学习：面向一次性联邦学习的预算化潜在混合

    Mix Once, Learn Together: Budgeted Latent Mixing for One-Shot Federated Learning

    [https://arxiv.org/abs/2612.17569](https://arxiv.org/abs/2612.17569)

    提出FedLatMix框架，通过预算化潜在混合与置信度加权知识蒸馏，在无需生成器、公共代理数据或合成样本的情况下，仅用单轮通信实现领先的一次性联邦学习性能。

    

    一次性联邦学习在单轮通信中聚合客户端信息。紧凑的特征摘要可以降低传输成本，但可能遗漏对分类有用的信息。我们提出FedLatMix，一个将预算化潜在混合与知识蒸馏相结合的无生成器框架。客户端在归一化的冻结编码器特征上训练仿射分类器，并传输采样得到的特征中点及分类器参数。服务器生成源客户端的软目标，并通过置信度加权蒸馏训练全局分类器，无需公共代理数据或合成样本优化。在六个数据集、三种CNN编码器和三种异构性水平下，FedLatMix在与三个统计基线方法对比的54个设置中有48个取得了最高的平均准确率。在CIFAR-100上使用ResNet-18并处于严重异构性条件下，其准确率达到67.17%，超过最强基线10.59个百分点。

    arXiv:2612.17569v1 Announce Type: cross  Abstract: One-shot federated learning aggregates client information in a single communication round. Compact feature summaries reduce transmission costs but may omit information useful for classification. We propose FedLatMix, a generator-free framework combining budgeted latent mixing with knowledge distillation. Clients train affine classifiers on normalized frozen-encoder features and transmit sampled feature midpoints with classifier parameters. The server generates source-client soft targets and trains a global classifier through confidence-weighted distillation, without public proxy data or synthetic-example optimization. Across six datasets, three CNN encoders, and three heterogeneity levels, FedLatMix achieves the highest mean accuracy in 48 of 54 settings against three statistical baselines. On CIFAR-100 with ResNet-18 under severe heterogeneity, it reaches 67.17%, exceeding the strongest of these baselines by 10.59 percentage points. C
    
[^206]: 随机化机器学习算法中的量子与伪随机数生成：一项受控实证研究

    Quantum vs. Pseudo-Random Number Generation in Randomized Machine Learning Algorithms: A Controlled Empirical Study

    [https://arxiv.org/abs/2612.17564](https://arxiv.org/abs/2612.17564)

    这项受控实证研究表明，量子随机数生成器与伪随机数生成器在随机化机器学习算法中的表现并无显著差异（22项比较中21项不显著），量子随机源在机器学习应用中并不比现代伪随机数生成器更具优势。

    

    量子随机数生成器（QRNG）最初面向网络安全应用，此后被提出作为多种应用的优质随机性来源。但这一优势是否能延伸到机器学习领域尚不明确，且与现代伪随机数生成器（PRNG）的严格受控比较研究仍然稀少。我们提出了一项固定输入的受控研究，将两个QRNG来源（QCi光子云API和澳大利亚国立大学量子随机数服务）与两个PRNG算法（PCG64和MT19937）在三种随机化机器学习算法上进行比较：随机奇异值分解（SVD）、K-Means聚类和随机森林分类。实验在每种条件下进行了n=80次试验，所有五个主要条件另在n=121下进行了重复；SVD 16位条件在n=121时对效应量d=0.36具有约80%的统计功效。在22项比较中，21项经Welch's t检验在0.05水平上不显著，

    arXiv:2612.17564v1 Announce Type: new  Abstract: Quantum random number generators (QRNGs) have been proposed as a source of superior randomness for a variety of applications, originally targeted at cybersecurity. Whether that promise extends to machine learning is less clear, and rigorous controlled comparisons against modern pseudo-random number generators (PRNGs) remain sparse. We present a fixed-input controlled study comparing two QRNG sources (the QCi photonic cloud API and the ANU quantum random number service) against two PRNG algorithms (PCG64 and MT19937) across three randomized ML algorithms: Randomized Singular Value Decomposition (SVD), K-Means clustering, and Random Forest classification. Experiments used n=80 trials per condition, with all five primary conditions additionally replicated at n=121; the SVD 16-bit condition has about 80% statistical power for effect size d=0.36 at n=121. Of the 22 comparisons, 21 were non-significant by Welch's t-test at the 0.05 level, and 
    
[^207]: 自适应目标充电技术与隐私过滤器及个体级隐私核算

    Adaptive Target-Charging with Privacy Filters and Individual Accounting

    [https://arxiv.org/abs/2612.17559](https://arxiv.org/abs/2612.17559)

    该论文推广了目标充电技术（TCT），利用直接随机占优论证得到更紧的界，并结合可随时有效的保证与个体级隐私过滤器，首次实现了与隐私过滤器和个体级核算兼容的端到端TCT构造。

    

    目标充电技术（TCT）是稀疏向量技术的一种推广，它监控查询答案是否超出可接受的偏差范围，并且仅在发生显著偏差时才产生隐私成本。我们通过三项贡献发展了更为成熟的TCT理论。首先，我们推广了TCT，并用直接的随机占优论证取代了以往基于模拟的分析；该论证给出了更紧的界，并提供了模块化的证明结构，使基础机制的隐私表示以及组合会计方法的选择更具灵活性。其次，我们提供了可随时有效（anytime-valid）的TCT保证，并可与近似 Rényi 差分隐私过滤器集成。第三，我们实现了个体级隐私过滤器。综合起来，这些贡献提供了首个与隐私过滤器和个体级核算兼容的端到端TCT构造，其实际价值通过受……启发的基准测试得到了验证。

    arXiv:2612.17559v1 Announce Type: cross  Abstract: The target-charging technique (TCT), a generalization of the sparse vector technique, monitors whether query answers deviate beyond acceptable bounds while incurring privacy costs only upon significant deviations. We develop a more mature theory of TCT through three contributions. First, we generalize TCT and replace prior simulation-based analyses with a direct stochastic domination argument. This argument yields a tighter bound, and a modular proof structure that affords flexibility in the choice of privacy representation for the base mechanism as well as the composition accountant. Second, we provide an anytime-valid TCT guarantee that integrates with approximate R\'enyi DP filters. Third, we enable individual-level privacy filters. Together, these provide the first end-to-end TCT construction compatible with privacy filters and individual-level accounting, with practical relevance demonstrated through benchmarks inspired by the imp
    
[^208]: 利用神经缩放定律检测喷流生成模型中的记忆化现象

    Detecting memorization in jet generative models with neural scaling laws

    [https://arxiv.org/abs/2612.17524](https://arxiv.org/abs/2612.17524)

    本文提出了一种基于神经缩放定律的“拐点测试”方法来检测生成模型是否记忆了训练数据，并发现LHC喷流生成模型中基于GPT自回归架构的模型存在记忆化现象，而条件流匹配模型则没有。

    

    随着生成模型在高能物理众多领域的快速应用，理解其特性与缺陷，尤其是在高维空间中的表现，已变得至关重要。基于神经网络缩放定律的相关研究，我们提出了一种测试方法，用于识别生成模型是否记忆了训练事件样本。这种“拐点测试”依赖于一个附加的分类器模型在由生成模型（过度）采样生成的合成数据上训练时，其缩放行为中出现的特征性偏差。将该测试应用于LHC的喷流生成模型，我们发现基于自回归GPT架构的模型存在记忆化的证据，而基于条件流匹配的模型则没有。这证实了此前研究中通过最先进分类器与Neyman-Pearson最优分类分数之间的性能差距所发现的记忆化与过拟合证据。我们的结果进一步……

    arXiv:2612.17524v1 Announce Type: cross  Abstract: Given the rapid adoption of generative models across many areas of high energy physics, developing an understanding of their properties and shortcomings, especially in high-dimensional spaces, is of paramount importance. Building on work on scaling laws for neural networks, we introduce a test that identifies memorization of training events by a generative model. This kink test relies on a telltale deviation in the scaling of an additional classifier model when training on synthetic data (over)sampled from a generative model. Applying this test to generative models for jets at the LHC, we find evidence for memorization in models based on the autoregressive GPT architecture, but not models based on conditional flow matching. This confirms previous evidence for memorization and overfitting from earlier studies of the performance gap between state-of-the-art classifiers and the Neyman-Pearson optimal classification score. Our results furt
    
[^209]: 基于Blob-Net的几何无关原子分割方法

    Geometry-Agnostic Atom Segmentation with Blob-Net

    [https://arxiv.org/abs/2612.17515](https://arxiv.org/abs/2612.17515)

    Blob-Net通过在随机放置原子的模拟图像上训练，避免了编码晶体几何先验，从而在保持周期性晶格分割性能的同时，显著提升了模型对非周期性晶格和未知缺陷结构的泛化能力。

    

    透射电子显微镜中原子分辨率图像的分割是量化材料晶体结构和缺陷的关键步骤。深度学习模型通常用于定位周期性晶格和已知缺陷结构中的原子柱，但难以泛化到未知结构。在此，我们提出了Blob-Net，这是一种在随机放置原子的模拟图像（而非晶格中的原子）上训练的深度学习模型。这种训练方式消除了将晶体几何先验编码到网络中的做法，使得该网络在周期性晶格上仍保持竞争力，同时提升了对非周期性晶格以及边界、边缘等缺陷结构的预测能力。这种原子分割新方法能够对可能存在有趣科学现象、且难以用其他方法可靠分析的未知原子结构进行更稳健的分析。

    arXiv:2612.17515v1 Announce Type: new  Abstract: Segmentation of atomic resolution images in transmission electron microscopy is a critical step for quantifying crystal structure and defects in materials. Deep learning models are regularly used to localize atomic columns in periodic lattices and known defect structures, but struggle to generalize to unknown structures. Here, we introduce Blob-Net, a deep learning model trained on simulated images of randomly placed atoms instead of atoms in a lattice. This training eliminates encoding crystal geometry priors into the network, resulting in a network that remains competitive on periodic lattices and improves model predictions on nonperiodic lattices and defect structures such as boundaries and edges. This new approach in atomic segmentation enables more robust analysis of unidentified atomic structures where interesting scientific phenomena may be present, and which are difficult to analyze reliably by other methods.
    
[^210]: 基于物理的机器学习：课程讲义

    Physics-Based Machine Learning: Lecture Notes

    [https://arxiv.org/abs/2612.17513](https://arxiv.org/abs/2612.17513)

    这套讲义以经典的加权残差法为统一框架来构建PINN和神经算子，把PINN理解为带神经试探空间的离散最小二乘法，从而将其对损失权重的敏感性、小残差与小误差之间的差距等已知困难追溯到经典最小二乘法的性质。

    

    这些讲义是研究生工程课程“基于物理的机器学习”的配套教材。讲义从一个统一的经典思想——加权残差法——出发来阐述物理信息神经网络（PINN）与神经算子。从一个模型边值问题出发，讲义将子区域法、配点法、伽辽金法和最小二乘法呈现为对检验空间的不同选择，并比较了它们所产生的线性系统、它们所要求的正则性以及它们在何种范数下是最优的。用神经网络替换固定基函数后，逼近对其参数而言成为非线性的，因此线性求解让位于优化问题。于是，PINN表现为采用神经试探空间的离散最小二乘法，而它的若干已知困难——包括对损失权重的敏感性以及小残差与小误差之间的差距——都可以追溯到经典最小二乘法的性质。最后一部分从……

    arXiv:2612.17513v1 Announce Type: new  Abstract: These notes accompany a graduate engineering course on physics-based machine learning. They develop physics-informed neural networks (PINNs) and neural operators from a single classical idea, the method of weighted residuals. Starting from a model boundary value problem, the notes present the subregion, collocation, Galerkin and least-squares methods as different choices of test space, and compare the linear systems they produce, the regularity they demand and the norms in which they are optimal. Replacing the fixed basis with a neural network makes the approximation nonlinear in its parameters, so the linear solve gives way to optimization. A PINN then appears as discrete least squares with a neural trial space, and several of its known difficulties, among them the sensitivity to loss weights and the gap between a small residual and a small error, are traced to properties of the classical least-squares method. The final part moves from 
    
[^211]: 证书透明度流上基于混淆因素感知的钓鱼域名检测

    Confound-Aware Phishing-Domain Detection on Certificate-Transparency Streams

    [https://arxiv.org/abs/2612.17509](https://arxiv.org/abs/2612.17509)

    该论文提出了面向证书透明度（CT）流的混淆因素感知钓鱼域名检测流水线，通过信息论方法量化并移除语料库构建偏差，发现朴素字符串分类器约三分之二的精度来自语料库混淆而非真实钓鱼信号，并据此构建了五信号多模态检测模型。

    

    证书透明度（CT）日志在签发时记录每一个公开受信任的TLS证书，能在被动式封锁名单生效之前暴露钓鱼基础设施。要利用这一攻击面，分类器的测量精度必须反映真实的钓鱼信号而非语料库的构建方式，然而标准评估语料库通常将来自URL的钓鱼数据源与纯粹的良性热门网站列表配对，导致字符串长度、熵和顶级域名（TLD）构成等因素在任何语义分析介入之前就能区分两类样本。我们为CT流提出了一个混淆因素感知的检测流水线：一个“测量并移除”协议，利用信息论度量来量化语料库中的混淆因素并通过分级匹配将其移除；一个在该协议下评估的字符级词汇模型；以及一个五信号的多模态模型堆栈。匹配实验表明，在我们的语料库以及可能类似方式构建的语料库上，朴素纯字符串分类器的精度中约三分之二来自语料库构建偏差。

    arXiv:2612.17509v1 Announce Type: cross  Abstract: Certificate Transparency (CT) logs record every publicly trusted TLS certificate at issuance, exposing phishing infrastructure before reactive blocklists converge. Exploiting this surface requires classifiers whose measured accuracy reflects phishing signal rather than corpus assembly, yet standard evaluation corpora pair URL-derived phishing feeds with bare benign top-lists, letting string length, entropy, and top-level-domain (TLD) mix separate the classes before any semantics are involved. We present a confound-aware detection pipeline for the CT stream: a measure-and-remove protocol that quantifies corpus confounds with information-theoretic gauges and removes them by graduated matching, a character-level lexical model evaluated under it, and a five-signal multimodal stack. Matching shows that, on our corpora and likely on similarly assembled ones, roughly two thirds of naive string-only accuracy is corpus construction. Fusing infr
    
[^212]: 从早期训练预测神经网络精度：基于激活的泰勒重要性与输入冗余

    Predicting Neural Network Accuracy from Early Training: Activation-Based Taylor Importance and Input Redundancy

    [https://arxiv.org/abs/2612.17505](https://arxiv.org/abs/2612.17505)

    该论文提出基于激活的泰勒重要性这一廉价内部测量方法，仅需前三个训练轮次即可与早期精度结合，显著提升对神经网络最终精度的预测能力（MAE降低23.7%-26.6%），且在不同预测器上均有效。

    

    设计神经网络需要训练众多候选模型以找到性能最优的一个，这一过程耗时且计算成本高昂。我们探究在仅有早期精度之外，来自前三个训练轮次的一项廉价内部测量能否改善对最终精度的预测。我们研究的测量方法——基于激活的泰勒重要性——以一阶近似估计如果单独移除某一层的每个激活时训练损失会如何变化，并对该层的这些估计取平均。在独立的NAS-Bench-201基准上，将泰勒重要性加入语言模型预测器的早期精度中，可使平均绝对误差（MAE）降低23.7%-26.6%，且全部六项主要检验在联合Holm校正后依然显著；在完整测试队列上，Spearman秩相关系数提升0.19-0.22。该增益并非语言模型所特有：使用泰勒重要性的梯度提升树也在全部三项……（摘要原文在此处截断）

    arXiv:2612.17505v1 Announce Type: new  Abstract: Designing a neural network involves training many candidates to find the one that performs best, which is time-consuming and computationally expensive. We ask whether a cheap internal measurement from the first three training epochs improves prediction of final accuracy beyond early accuracy alone. The measurement we study, activation-based Taylor importance, estimates to first order how much the training loss would change if each activation of a layer were removed individually, and averages these estimates over the layer. On the independent NAS-Bench-201 benchmark, adding Taylor to the early accuracies of a language-model predictor lowers the mean absolute error (MAE) by 23.7-26.6%, and all six primary tests survive joint Holm correction; on the full test cohorts, Spearman rank correlation rises by 0.19-0.22. The gain is not specific to the language model: gradient-boosted trees given Taylor also improve on all five metrics on all three
    
[^213]: GLSense：面向活动与域变化的持续WiFi感知

    GLSense: Continual WiFi Sensing under Activity and Domain Changes

    [https://arxiv.org/abs/2612.17504](https://arxiv.org/abs/2612.17504)

    GLSense提出了一种持续WiFi感知框架，通过将域适应与活动扩展解耦，为每个域配备由冗余感知任务对齐投影和递归最小二乘分类器构成的专用解析专家，从而在活动与域变化同时发生的情况下实现新知识学习并避免灾难性遗忘。

    

    WiFi感知已成为一种重要的感知技术，在现实场景中具有广泛的应用。实际部署要求模型能够适应交织在一起的活动变化和域变化——这些变化可能在同一学习阶段内同时发生，且不会引发灾难性遗忘。为应对这一挑战，我们提出了GLSense，一种将持续WiFi感知中的域适应与活动扩展相分离的框架。受WiFi感知域固有可分离性的启发，GLSense为每个域分配一个专用的解析专家，该专家由一个采用冗余感知任务对齐投影（RTAP）构建的可学习投影层和一个递归最小二乘（RLS）分类器组成。RTAP模块通过选择信息丰富的基节点并抑制冗余响应，构建出域特定的投影空间；RLS分类器则支持对顺序到达的活动进行高效的闭式更新。

    arXiv:2612.17504v1 Announce Type: cross  Abstract: WiFi sensing has emerged as an important sensing technology with broad applications in real-world scenarios. Practical deployments require models to adapt to intertwined activity and domain changes, which may occur simultaneously within a learning stage, without suffering from catastrophic forgetting. To address this challenge, we propose GLSense, a continual WiFi sensing framework that separates domain adaptation from activity expansion. Motivated by the inherent separability of WiFi sensing domains, GLSense assigns each domain a dedicated analytic expert consisting of a learnable projection layer constructed using Redundancy-Aware Task-Aligned Projection (RTAP) and a recursive least squares (RLS) classifier. The RTAP module constructs a domain-specific projection space by selecting informative basis nodes while discouraging redundant responses. The RLS classifier enables efficient closed-form updates for sequentially arriving activit
    
[^214]: DAFEX：安卓系统调用分析中的方向感知行为过滤与统计指纹识别

    DAFEX: Direction-Aware Behavioral Filtering and Statistical Fingerprinting in Android System Call Analysis

    [https://arxiv.org/abs/2612.17498](https://arxiv.org/abs/2612.17498)

    该论文提出DAFEX统计过滤框架，利用熵、突发性等可解释统计特征以及方向感知百分位阈值与k-of-n投票机制，剔除数据集中表现出恶意行为特征的良性安卓应用，从而提升基于系统调用行为的恶意软件检测系统的可靠性与可信度。

    

    通过系统调用监控进行的行为分析为动态安卓恶意软件检测提供了坚实的基础。然而，数据集中许多良性应用程序会表现出类似恶意软件的行为，从而降低了模型的可靠性并限制了实际部署。我们提出了DAFEX（Direction-Aware Feature EXceedance，方向感知特征超限），这是一个旨在提高行为恶意软件检测系统可靠性与可信度的统计过滤框架。DAFEX使用可解释的统计描述符对系统调用序列进行建模，包括熵、突发性、波动性和可疑调用比率等捕捉行为异常性的指标。它采用方向感知的百分位阈值机制，并结合k-of-n投票方案，以剔除表现出恶意软件统计模式的良性样本。该方法通过判别差距、效应量和自助法稳定性等指标来量化过滤的影响。实验（摘要至此被截断）

    arXiv:2612.17498v1 Announce Type: cross  Abstract: Behavioral analysis through system call monitoring provides a robust basis for dynamic Android malware detection. However, many benign applications exhibit malicious-like behaviors within datasets, thereby degrading model reliability and limiting practical deployment. We propose DAFEX (Direction-Aware Feature EXceedance), a statistical filtering framework designed to improve the reliability and trustworthiness of behavioral malware detection systems. DAFEX models system call sequences using interpretable statistical descriptors. These include entropy, burstiness, volatility, and suspicious call ratios that capture behavioral irregularities. It employs a direction-aware percentile thresholding mechanism with a $k$-of-$n$ voting scheme to eliminate benign samples that exhibit malware-like statistical patterns. The approach quantifies the impact of filtering through discriminative gap, effect size, and bootstrap stability metrics. Experim
    
[^215]: MetaEnv：在工具环境合成中扩展世界复杂性

    MetaEnv: Scaling World Complexity in Tool Environment Synthesis

    [https://arxiv.org/abs/2612.17495](https://arxiv.org/abs/2612.17495)

    MetaEnv通过元智能体推断API文档中隐含的状态与规则，并为每个服务设计定制的LLM子智能体流水线，成功合成了779个状态规模与现有最大环境相当、规则数量达3.6倍的高复杂性工具环境。

    

    训练基于大语言模型（LLM）的工具使用智能体需要可执行的环境。近期的工作扩展了合成环境和工具的数量，但忽视了世界复杂性，即每个环境中的状态和规则的数量。因此，这些环境远比它们所模仿的真实服务简单。为了弥补这一差距，我们提出了扩展世界复杂性的方法，这带来了两个挑战：首先，诸如API参考之类的源文档描述的是服务的接口而非其世界；其次，复杂的世界需要为每个服务量身定制的合成流水线。为了解决这些问题，我们提出了MetaEnv，其中一个元智能体（1）推断源文档中隐含的状态和规则，（2）设计并协调为每个服务量身定制的LLM子智能体流水线。借助MetaEnv，我们构建了779个环境，这些环境所维护的状态与之前最大的环境相当，并执行多达3.6倍的规则。

    arXiv:2612.17495v1 Announce Type: new  Abstract: Training tool-use agents built on large language models (LLMs) requires executable environments. Recent work scales the number of synthesized environments and tools but overlooks world complexity, the amount of state and rules in each environment. As a result, these environments are far simpler than the real services they imitate. To close this gap, we propose scaling world complexity, which raises two challenges. First, source documentation such as API references describes a service's interface rather than its world. Second, complex worlds call for a synthesis pipeline tailored to each service. To address them, we present MetaEnv, in which a meta-agent (1) infers the state and rules the source documentation leaves implicit and (2) designs and orchestrates a pipeline of LLM subagents tailored to each service. With MetaEnv, we build 779 environments that keep as much state as the largest prior environments and enforce 3.6 times more rules
    
[^216]: 从模数比特中学习及其在后量子加密中的应用

    Learning from Modular Bits with an Application to Post-Quantum Encryption

    [https://arxiv.org/abs/2612.17488](https://arxiv.org/abs/2612.17488)

    本文证明了“从模数比特中学习”问题在最坏情况下是 NP-难的，即任何能以不可忽略概率求解该问题的随机多项式时间算法都将意味着 NP=RP，并以此为基础探讨了其与后量子加密的关联。

    

    在素域 $\mathbb F_p$ 中，对已知非零输入 $x$ 的一次观测 $cx \bmod p$ 即可通过除法直接揭示乘数 $c$。假设我们在许多输入上观测乘积，但每次观测只揭示一个比特，且总是处于同一规定的位置。我们能否找到一个与所有观测比特都一致的乘数？判定这样的乘数是否存在的问题被称为“从模数比特中学习”问题。对于每一个可有效选择的比特位置 $i$，我们证明在随机化多项式时间归约下，Learning-from-Modular-Bits$_i$ 在最坏情况下是 NP-难的。如果存在一个随机化多项式时间算法，能在每个可实现的列表上以不可忽略的概率恢复出一致的乘数，则将蕴含 NP=RP。我们将具有常数间隙的承诺版本的有向同步丢番图逼近（$\mathsf{DSDA}$）问题归约到该问题……

    arXiv:2612.17488v1 Announce Type: cross  Abstract: A single observation of $cx\bmod p$ at a known nonzero input $x$ reveals the multiplier $c$ by division in the prime field $\mathbb F_p$. Suppose we observe products at many inputs, but each observation reveals only one bit, always in the same prescribed position. Can we find a multiplier consistent with all the observed bits? The problem deciding whether such a multiplier exists is called \emph{Learning from Modular Bits} problem. For every efficiently chosen bit position $i$, we prove that $\mathsf{Learning}$-$\mathsf{from}$-$\mathsf{Modular}$-$\mathsf{Bits}_i$ is $\mathsf{NP}$-hard in the worst case under randomized polynomial-time reductions. A randomized polynomial-time algorithm that recovers a consistent multiplier with a nonnegligible probability on every realizable list would imply $\mathsf{NP}=\mathsf{RP}$. We reduce a constant-gap promise version of directed simultaneous Diophantine approximation ($\mathsf{DSDA}$) to $\maths
    
[^217]: 面向离线个人助手的 Whisper 在设备端适配东非口音英语

    On-Device Adaptation of Whisper to East African Accented English for an Offline Personal Assistant

    [https://arxiv.org/abs/2612.17480](https://arxiv.org/abs/2612.17480)

    该论文提出一种两阶段适配方案，先让轻量级 Whisper 模型适应东非口音英语、再在手机端为个人用户进行 LoRA 个性化适配，在大幅降低口音英语词错误率的同时，通过将更新减半避免了标准英语性能的遗忘。

    

    主要在西方英语上训练的语音识别器在处理东非口音英语时会产生大量错误，而离线手机助手无法通过更大的模型来解决这一问题。我们分两步对仅支持英语的 Whisper tiny、base 和 small 模型进行适配：先适配口音，再适配个人用户，其中第二步在手机上运行。在 AfriSpeech-200 的东非子集（涵盖八种口音、83 名未见过的测试说话人）上，我们报告了会改变结论的数据集问题：跨数据集分割重复的录音、参考文本中遗漏的朗读标点符号以及粘连的单词。在 whisper-small.en 上使用 LoRA 适配器将词错误率从 0.279 降至 0.169，优于对 whisper-medium 的全量微调，但会使 LibriSpeech 上的错误率从 0.036 升至 0.055；在合并前将更新幅度减半可消除这种遗忘现象，并将口音错误率进一步降至 0.153。对于用户而言，助手通过五分钟的朗读句子采集用户声音并训练个性化适配（摘要原文在此处被截断）。

    arXiv:2612.17480v1 Announce Type: cross  Abstract: Speech recognisers trained mostly on Western English make many errors on East African accented English, and offline phone assistants cannot fix this with larger models. We adapt English-only Whisper tiny, base and small models in two steps, first to the accent and then to the individual user, and run the second step on the phone. On the East African subset of AfriSpeech-200 (eight accents, 83 unseen test speakers) we report dataset issues that change conclusions: recordings duplicated across splits, read-aloud punctuation that the references omit, and glued words. A LoRA adapter on whisper-small.en lowers word error rate from 0.279 to 0.169, better than a full fine-tune of whisper-medium, but raises LibriSpeech error from 0.036 to 0.055; halving the update before merging removes the forgetting and lowers accented error to 0.153. For the user, the assistant enrols the voice from five minutes of read sentences and trains a personal adapt
    
[^218]: SynthDocQA：面向基于文件的企业级大语言模型评估的无限真值基准

    SynthDocQA: Infinite Ground Truth for File-Grounded Enterprise LLM Evaluation

    [https://arxiv.org/abs/2612.17476](https://arxiv.org/abs/2612.17476)

    本文提出SynthDocQA——一个可复现的合成基准生成流水线，通过将文档分解为五个独立轴的中间表示以及从20万余页真实企业文档提炼的版式模板，即时生成企业风格的PDF问答基准，从根本上解决静态基准被记忆、泄露和过拟合的问题。

    

    用于衡量大语言模型理解企业文档能力的静态PDF问答基准存在“保质期”问题。一旦发布，它们就会被模型记住、泄露到训练数据中、变得过时，并在一个发布周期内出现过度拟合。我们的研究旨在不再发布又一个静态语料库，而是发布基准生成器本身。在本文中，我们介绍了SynthDocQA，这是一个可复现的流水线，能够即时生成合成的、企业风格的PDF基准。在我们的方法中，文档中间表示（IR）将每个文档分解为五个独立的轴，实现了对多样化且结构复杂内容的可控生成。为了逼近企业文档的真实外观，我们结合了从201,834个真实企业PDF文档页面中提炼出的版式模板。使用SynthDocQA，我们提供了一个参考基准数据集：涵盖41个企业领域的100份PDF文档、2,451页和9,798条问答记录。

    arXiv:2612.17476v1 Announce Type: cross  Abstract: Static PDF question-answering benchmarks that measure an LLM's capability to understand enterprise documents have a shelf life. Once released, they are memorized, leaked into training data, become stale, and over-fit within a release cycle. Our research aims to stop shipping one more static corpus and ship the benchmark generator instead. In this paper, we introduce SynthDocQA, a reproducible pipeline that generates synthetic, enterprise-style PDF benchmarks on-the-fly. In our approach, a document intermediate representation (IR) factorizes each document into five independent axes, enabling controllable generation of diverse and structurally complex content. To approximate enterprise appearance, we combine layout templates distilled from 201,834 real enterprise PDF document pages. Using SynthDocQA, we provide a reference benchmarking dataset: 100 PDF documents, 2,451 pages, and 9,798 QA records across 41 enterprise domains, produced wi
    
[^219]: 语言模型中注入概念的推理与学习

    Reasoning and learning about injected concepts in language models

    [https://arxiv.org/abs/2612.17471](https://arxiv.org/abs/2612.17471)

    该论文通过报告注入幅度、判断注入所在层级、以及按检测到的特定注入概念条件化输出这三类任务，系统考察了上下文示例能否提升语言模型对“注入概念”（导向向量）的推理与学习能力。

    

    语言模型有时能够正确回答关于“注入概念”的问题，即被添加到其激活中的导向向量。然而，这种能力在不同模型和提示下依然脆弱，其泛化程度如何仍是未解之题。为探究这一问题，我们测试上下文示例是否能帮助模型：(i) 报告注入的属性，以及 (ii) 依据对特定注入概念的识别来调整其响应。首先，我们向模型询问注入的幅度大小。其次，我们要求模型对不同注入概念下注入被应用于早期、中期还是晚期层进行分类。第三，我们提示模型根据对特定概念的检测来门控其输出，例如，当且仅当检测到“愤怒”注入时，将某道算术题的答案乘以2。我们测试了来自三个模型系列、两种规模共五个开源权重模型。我们发现部分模型能够……（原文摘要在此处截断）

    arXiv:2612.17471v1 Announce Type: new  Abstract: Language models can, on occasion, correctly answer questions about "injected concepts", i.e., steering vectors added to their activations. This capability, however, remains fragile across models and prompts, leaving open how far it generalizes. To investigate this, we test whether in-context examples help models (i) report properties of the injections and (ii) condition their responses on the identification of specific injected concepts. First, we query models about the magnitude of the injection. Second, we ask them to classify whether an injection was applied at an early, middle, or late layer, across different injected concepts. Third, we prompt models to gate their output conditioned on the detection of a particular concept, e.g., multiply the answer to an arithmetic problem by 2 if, and only if, an "anger" injection is detected. We test five open-weight models, drawn from three families and two sizes. We find that some models achiev
    
[^220]: DSALT：具有自适应窗口与内容选择地标点的稀疏注意力

    DSALT: Sparse Attention with Adaptive Windows and Content-Selected Landmarks

    [https://arxiv.org/abs/2612.17467](https://arxiv.org/abs/2612.17467)

    提出DSALT动态稀疏注意力方法，让每个词元通过自行预测大小的局部窗口和基于范数评分选出的地标词元来计算注意力，将每词元成本从O(Ld)降至O((w+k)d)，同时保持每层注意力矩阵的Dobrushin系数ρ≥0.955，有效缓解稠密注意力导致的表示向平均值收缩问题。

    

    Softmax注意力从不赋予精确的零值，因此每个词元都会与之前所有词元混合，每一层都会将表示拉向一个共同的平均值。我们用每个注意力矩阵的Dobrushin系数ρ来衡量这种拉动效应（ρ<1表示该层发生收缩）：在我们训练的所有模型中，稠密注意力均发生收缩，且在最深层收缩最严重（48层的平均ρ=0.766±0.004）。为了在不丢失远距离上下文的情况下减少这种重叠，我们提出了DSALT（带地标词元的动态稀疏注意力）：每个词元关注一个由其自行预测大小的局部窗口，以及通过基于范数的评分选择出的少量远距离地标词元，每个词元的计算成本为O((w+k)d)而非O(Ld)。远距离词元仅在地标点上重叠，DSALT在所有模型的每一层都能保持ρ≥0.955。仅有高ρ并不能说明问题：滑动窗口的ρ=1，因为它从不关注远处。因此我们将远距离上下文替换为不相关的（摘要在此处截断）

    arXiv:2612.17467v1 Announce Type: new  Abstract: Softmax attention never assigns an exact zero, so every token mixes with every earlier one and each layer pulls representations toward a common average. We measure this pull with the Dobrushin coefficient $\rho$ of each attention matrix ($\rho<1$ means the layer contracts): dense attention contracts in every model we trained, most in the deepest (mean $\rho=0.766\pm0.004$ over 48 layers). To reduce this overlap without losing the distant context, we propose DSALT (Dynamic Sparse Attention with Landmark Tokens): each token attends to a local window whose size it predicts, plus a few distant landmark tokens chosen by a norm-based score, at a cost per token of $O((w+k)d)$ instead of $O(Ld)$. Distant tokens overlap only on the landmarks, and DSALT keeps $\rho\ge0.955$ in every layer of every model. A high $\rho$ alone proves little: a sliding window has $\rho=1$ because it never looks far. We thus replace the distant context with unrelated t
    
[^221]: LightSpec：通过动态调度实现可扩展大语言模型服务的弹性投机解码

    LightSpec: Resilient Speculative Decoding for Scalable LLM Serving via Dynamic Scheduling

    [https://arxiv.org/abs/2612.17465](https://arxiv.org/abs/2612.17465)

    LightSpec是一个无需训练的动态投机解码框架，通过将其建模为闭环在线调度问题，利用运行时感知的价值模型和“先预算后填充”调度器，持续平衡投机进度与起草、验证成本，从而实现可弹性扩展的大语言模型服务。

    

    投机解码能够减少目标模型的顺序推理次数，但随着候选接受情况和负载的变化，固定的投机工作负载可能会适得其反。现有的动态方法会调整提议结构、候选分配或服务执行方式，但仍受限于共享配置、给定的验证容量、特定的候选组织方式或专用流水线。我们提出LightSpec，这是一个无需训练的框架，它将动态投机解码形式化为一个闭环在线调度问题，持续权衡已提交的进度与所测量的起草和验证成本。一个运行时感知的价值模型通过将测量的起草与验证成本同批级别已提交进度的指数移动平均相结合，来估计每个已提交token的执行时间，从而避免了不稳定的逐请求接受率预测。基于该模型，一个“先预算后填充”的调度器……（摘要原文在此处截断）

    arXiv:2612.17465v1 Announce Type: cross  Abstract: Speculative decoding reduces sequential target-model passes, but a fixed speculative workload can become counterproductive as candidate acceptance and serving load change. Existing dynamic methods adapt proposal structure, candidate allocation, or serving execution, yet remain restricted by a shared configuration, a given verification capacity, a particular candidate organization, or a specialized pipeline. We present LightSpec, a training-free framework that formulates dynamic speculative decoding as a closed-loop online scheduling problem, continuously balancing committed progress against the measured costs of drafting and verification. A runtime-aware value model estimates execution time per committed token by combining measured draft and verification costs with an exponential moving average of batch-level committed progress, avoiding unstable per-request acceptance prediction. Based on this model, a budget-then-fill scheduler separ
    
[^222]: MaLaCo：面向高效生成式推荐的掩码潜在补全方法

    MaLaCo: Masked Latent Completion for Efficient Generative Recommendation

    [https://arxiv.org/abs/2612.17464](https://arxiv.org/abs/2612.17464)

    MaLaCo将掩码扩散式生成推荐的检索过程分解为一次双向历史补全加小型自回归头的束搜索生成，在实现高达24.9倍推理加速的同时，在k≥10的所有召回率截断点上全面超越基线LLaDA-Rec。

    

    语义标识符（SID）推荐器通过生成简短的离散标识符来检索物品，但掩码扩散解码需要对每个束搜索候选反复通过完整的用户历史主干网络进行处理。我们提出了掩码潜在补全（MaLaCo），它将检索过程分解为一次双向历史补全步骤，随后使用一个小型自回归头进行基于字典树约束的SID生成。因此，与束搜索相关的计算仅限于小型自回归头。在一块A100 GPU上，当束宽为50时，MaLaCo将批大小为20时的摊销生成成本从13.097毫秒/查询降至0.526毫秒/查询（24.9倍加速），并将单请求延迟从24.453毫秒降至9.984毫秒（2.4倍加速），尽管其总参数量高于领先的生成式检索基线LLaDA-Rec。在四个数据集上，MaLaCo在所有报告的k≥10的截断点上Recall@k均优于LLaDA-Rec，且在更深的截断点上增益更大。它以牺牲Recall@1为代价换取更强的深度（检索性能）。

    arXiv:2612.17464v1 Announce Type: cross  Abstract: Semantic-ID (SID) recommenders retrieve items by generating short discrete identifiers, but masked-diffusion decoding repeatedly processes every beam hypothesis through the full history backbone. We introduce masked latent completion (MaLaCo), which factorizes retrieval into a single bidirectional history-completion pass followed by trie-constrained SID generation with a small autoregressive head. Beam-dependent computation is therefore confined to the head. On one A100, at beam width 50, MaLaCo reduces amortized generation cost from $13.097$ to $0.526$ ms/query at batch $20$ ($24.9 \times $) and single-request latency from $24.453$ to $9.984$ ms ($2.4 \times $), despite a higher total parameter count relative to LLaDA-Rec, a leading generative retrieval baseline. Across four datasets, MaLaCo improves Recall@$k$ over LLaDA-Rec at every reported cutoff \(k\geq10\), with larger gains at deeper cutoffs. It trades Recall@1 for stronger dee
    
[^223]: 智能体何时应该构建可复用工具？

    When Should Agents Build Reusable Tools?

    [https://arxiv.org/abs/2612.17463](https://arxiv.org/abs/2612.17463)

    提出需求敏感获取（DSA）控制器，通过结合任务复现估计与成功不确定性来决定智能体何时构建新工具而非修补或复用，推导出有限时段最优策略，并在API迁移基准上将建模代价降低6.7%。

    

    现代智能体可以通过将已解决的任务转化为持久的可复用工具来随时间不断改进，但构建这类能力需要前期投入，且这种投入未必能得到回报。我们研究在任务复现不确定、工具质量具有随机性的条件下，在线智能体何时应当构建新工具，而不是修补当前任务或复用现有工具。我们将该问题形式化为代价敏感的能力获取问题，并提出了需求敏感获取控制器，该控制器将任务复现估计与当前成功的不确定性、持久准入及未来复用相结合。在一个每种工具服务于一种复现任务类型的可分离模型中，我们推导出了精确的有限时段最优策略，并分解了在任务类型首次出现时就构建工具所产生的代价差距；在一个包含108个由大语言模型生成的候选工具的可执行API迁移基准上，DSA在200个重尾任务序列上相比模式级基线将建模代价降低了6.7%。

    arXiv:2612.17463v1 Announce Type: new  Abstract: Modern agents can improve over time by turning solved tasks into persistent reusable tools, but building such capabilities requires an upfront investment that may not pay off. We study when an online agent should build a new tool rather than patch the current task or reuse an existing one, under uncertain task recurrence and stochastic tool quality. We formulate this as cost-sensitive capability acquisition and develop Demand-Sensitive Acquisition (DSA), a controller that combines recurrence estimates with uncertainty in current success, durable admission, and future reuse. In a separable model where each tool serves one recurring task type, we derive the exact finite-horizon optimal policy and decompose the cost gap of building when a task type first appears; on an executable API-migration benchmark with 108 LLM-generated candidates, DSA lowers modeled cost by 6.7% over 200 heavy-tailed task sequences, relative to a pattern-level baseli
    
[^224]: 美国立法机构中意识形态分布动力学的物理信息推断

    Physics-Informed Inference of Ideological Distribution Dynamics in U.S. Legislatures

    [https://arxiv.org/abs/2612.17459](https://arxiv.org/abs/2612.17459)

    该论文提出了一个基于物理信息的反演框架，将立法者意识形态分布建模为由非线性非局部Fokker-Planck方程支配的概率密度，从唱名投票数据中推断包含吸引-排斥相互作用的分布演化动力学。

    

    理解立法极化的演化不仅需要对个体意识形态立场进行建模，还需要对这些立场的完整分布如何随时间变化进行建模。我们开发了一个物理信息反演框架，用于从基于唱名投票的理想点估计中学习意识形态分布动力学。我们将意识形态分布表示为受非线性、非局部Fokker-Planck方程支配的概率密度，其中漂移项结合了位置依赖的背景分量与分布依赖的相互作用核。后者捕捉了作为意识形态间隔函数的有效吸引与排斥类相互作用，并使得总体漂移能够随群体重新分布而内生地变化。我们从经验密度轨迹中推断未知的动力学规律，并通过保留数据的无更新前向演化来评估学习到的演化规律……

    arXiv:2612.17459v1 Announce Type: cross  Abstract: Understanding the evolution of legislative polarization requires modeling not only individual ideological positions but also how the full distribution of those positions changes over time. We develop a physics-informed inverse framework for learning ideological distribution dynamics from roll-call-based ideal-point estimates. We represent the ideological distribution as a probability density governed by a nonlinear and nonlocal Fokker--Planck equation, in which the drift combines a position-dependent background component with a distribution-dependent interaction kernel. The latter captures effective attraction- and repulsion-like interactions as a function of ideological separation and allows the aggregate drift to change endogenously as the population redistributes. We infer the unknown dynamics from empirical density trajectories and evaluate the learned law through held-out forward evolution without updating the simulated state with
    
[^225]: 用于混合量子-经典神经网络的可微分伊辛模块

    A Differentiable Ising Module for Hybrid Quantum-Classical Neural Networks

    [https://arxiv.org/abs/2612.17457](https://arxiv.org/abs/2612.17457)

    该论文提出了一个可微分伊辛模块，将伊辛能量最小化转化为与PyTorch自动微分兼容的可复用深度学习组件，并在此基础上构建了伊辛网络，为混合量子-经典神经网络提供了新的基础构建模块。

    

    伊辛机和量子退火器通过搜索低能量自旋构型来解决组合优化问题。最近的研究表明，伊辛能量最小化本身可以作为可训练的监督模型。我们将该模型转化为一个可复用的深度学习组件：可微分伊辛模块。其前向传播调用退火求解器来计算参数化伊辛哈密顿量的基态能量；其反向传播根据求解器返回的自旋构型计算关于耦合系数的解析梯度。因此，该模块与PyTorch中的自动微分兼容。在此模块基础上，我们构建了伊辛网络，这是一种浅层架构，通过可训练的线性读出层组合多个伊辛模块。我们在九个UCI基准数据集（包括原始不平衡形式和平衡变体）以及维度递增的异或（XOR）问题上，将单个模块与该网络进行了比较。

    arXiv:2612.17457v1 Announce Type: cross  Abstract: Ising machines and quantum annealers solve combinatorial optimization problems by searching for low-energy spin configurations. Recent work has shown that Ising energy minimization can itself serve as a trainable supervised model. We turn this model into a reusable deep learning component: a differentiable Ising module. Its forward pass calls an annealing solver to compute the ground-state energy of a parametric Ising Hamiltonian; its backward pass computes the analytic gradient with respect to the couplings from the spin configuration the solver returns. The module is therefore compatible with automatic differentiation in PyTorch. On top of it we build the Ising network, a shallow architecture that combines several Ising modules through a trainable linear readout. We compare the single module against the network on nine UCI benchmarks, both in their original imbalanced form and in a balanced variant, and on XOR problems of growing dim
    
[^226]: 印度视障儿童治疗可及性的分类与解释：一项机器学习与公平性审计研究

    Classifying and Explaining Treatment Access for Children with Visual Disability in India: A Machine Learning and Fairness Auditing Study

    [https://arxiv.org/abs/2612.17455](https://arxiv.org/abs/2612.17455)

    本研究运用机器学习与公平性审计方法分析印度视障儿童的治疗可及性，发现先天残疾状况和性别是最强预测因素，且家庭财富对女孩接受治疗的影响远大于男孩，揭示了显著的性别不平等。

    

    儿童视觉障碍是印度一个重要的公共卫生问题，因为治疗机会受限会影响教育、发展和长期机会。本研究使用印度全国抽样调查（NSS）第76轮（2018年）的个人层面数据，仅限18岁及以下儿童，检验视障儿童的治疗可及性是否公平。研究考察了治疗接受情况、其人口统计学和残疾相关的预测因素、模型可靠性的性别差异，以及未接受治疗儿童所面临的障碍。在1,364名儿童中，89.4%接受过治疗或支持，10.6%未接受。先天残疾状况和性别是治疗接受的最强预测因素。显著的性别-财富交互作用（p = 0.0072）表明，家庭财富对女孩的治疗接受有强烈影响，但对男孩几乎没有影响，表明……

    arXiv:2612.17455v1 Announce Type: cross  Abstract: Childhood visual disability is an important public health concern in India because limited access to treatment can affect education, development, and long term opportunities. This study examines whether treatment access is equitable among children with visual disability using individual level data from India's National Sample Survey (NSS) 76th Round (2018), restricted to children aged 18 years and under. The study examines treatment receipt, its demographic and disability related predictors, gender differences in model reliability, and barriers among children who did not receive treatment. Among 1,364 children, 89.4 percent received treatment or support and 10.6 percent did not. Congenital disability status and gender were the strongest predictors of treatment receipt. A significant gender wealth interaction (p = 0.0072) showed that household wealth strongly influenced treatment receipt for girls but had little effect for boys, indicat
    
[^227]: 基于决策树的网络意图保障自动规则生成

    Automatic Rule Generation for Network Intent Assurance Using Decision Trees

    [https://arxiv.org/abs/2612.17432](https://arxiv.org/abs/2612.17432)

    本文提出束决策树（BDT）这一新型可解释AI模型，通过在每层保留top-k分裂生成多种互补的解释规则，可在几秒内从原始数据产出人类可读的网络事件解释规则，助力网络意图保障并显著缩短平均修复时间。

    

    可解释人工智能（XAI）旨在使AI模型对人类更加透明，并已成为多个行业不可或缺的技术。具体而言，在网络服务保障领域，XAI可以帮助领域专家理解网络事件的特征，使问题修复更容易、更快速，从而显著缩短平均修复时间（MTTR）。然而，当前的XAI模型由于是使用预测目标函数构建的，通常只能提供部分解释。在本工作中，我们提出了束决策树，这是一种XAI模型，它通过在每一层保留前k个分裂（top-k splits）来泛化决策树的归纳过程，从而为AI预测产生多种可替代且互补的解释。我们的方法在最先进的数据集上能够在几秒钟内从原始数据生成人类可读的解释规则。我们的实验表明，BDT不仅优于现有的XAI模型……（原文摘要在此处截断）

    arXiv:2612.17432v1 Announce Type: cross  Abstract: Explainable Artificial Intelligence (XAI) aims to make AI models more transparent to humans and has become essential in multiple industries. Specifically, in the context of network service assurance, XAI can assist domain experts in understanding what characterizes network incidents, making it easier and faster to fix issues, thereby significantly reducing the mean time to repair (MTTR). However, current XAI models always provide only partial explanations, as they are constructed using prediction objective functions. In this work, we propose the Beam Decision Tree (BDT), an XAI model that generalizes decision tree induction by retaining the top-k splits at each level, producing multiple alternative and complementary explanations of AI predictions. Our method produces human-readable explanation rules from raw data within seconds on state-of-the-art datasets. Our experiments demonstrate that BDT not only outperforms existing XAI models i
    
[^228]: 基于电器级负荷协调的容量感知住宅激励型需求响应

    Capacity-Aware Residential Incentive-Based Demand Response through Appliance-Level Load Coordination

    [https://arxiv.org/abs/2612.17430](https://arxiv.org/abs/2612.17430)

    本文提出一种容量感知需求响应框架，利用双深度Q网络设定家庭级每小时激励并协调电器级负荷削减与转移，显著降低容量超限小时数（43.50%-56.12%）、累计超额能量（74.48%-78.99%）及日均峰值需求（约25%-26%）。

    

    本文提出了一种面向住宅激励型需求响应的容量感知需求响应框架，旨在相对于运行容量目标来协调家庭用电灵活性。服务提供商使用双深度Q网络选择针对各家庭的每小时激励，而电器级的家庭能源管理系统则提供功率削减与负荷转移。状态表示保留了早期调度决策的相关信息，以在后续激励决策中体现跨期调度效应。该框架基于真实的住宅用电量和批发价格数据，在整月测试周期及多次独立运行下进行了评估。结果表明，CADR将容量超限小时数降低了43.50%至56.12%，将累计超额能量降低了74.48%至78.99%，同时将日均峰值需求降低约25%至26%，峰均比降低约17%。

    arXiv:2612.17430v1 Announce Type: cross  Abstract: This paper proposes a Capacity-Aware Demand Response (CADR) framework for residential incentive-based demand response, designed to coordinate household flexibility relative to an operational capacity target. The service provider selects household-specific hourly incentives using a Double Deep Q-Network, while appliance-level home energy management systems provide power curtailment and load shifting. The state representation retains relevant information from earlier scheduling decisions to represent intertemporal scheduling effects in subsequent incentive decisions. The framework is evaluated using real residential electricity consumption and wholesale price data over full-month test periods and multiple independent runs. CADR reduces capacity-exceedance hours by 43.50 to 56.12% and cumulative excess energy by 74.48 to 78.99%, while reducing mean daily peak demand by approximately 25 to 26% and the peak-to-average ratio by about 17%. Sh
    
[^229]: CardioClock：异步心脏信号的相位等效原生时间建模

    CardioClock: Phase-equivalent native-time modeling of asynchronous cardiac signals

    [https://arxiv.org/abs/2612.17429](https://arxiv.org/abs/2612.17429)

    提出CardioClock连续时间模型，将ECG与PPG时间戳映射到统一的心脏相位坐标，通过非负状态相关延迟场和相位周期、时间扭曲等变性约束，实现对采样率不匹配、时钟漂移和时间形变的鲁棒建模，无需统一重采样。

    

    心电图（ECG）与光电容积脉搏波描记法（PPG）通过不同的采样时钟和一个具有生理意义的延迟来观测同一个心脏过程。传统流程将两种信号重采样到统一的时间网格上，从而混合了采样率不匹配、时钟失真和脉搏传导延迟等问题。我们提出CardioClock，这是一个连续时间模型，它将各模态的时间戳映射到一个单调的心脏相位坐标系上，在该坐标系上整合观测数据，并可在任意查询时刻解码任一模态。一个非负的状态相关延迟场保持了ECG到PPG的有向关系，同时相位周期等变性和时间扭曲等变性损失对学习到的坐标施加约束。在MIMIC-IV Waveform、VitalDB和CODE-15%数据集上的评估验证了该方法对采样率、偏移、漂移以及平滑时间形变的鲁棒性。本研究探讨了显式的生理时间坐标能否在不依赖重采样的情况下提升时间鲁棒性。

    arXiv:2612.17429v1 Announce Type: cross  Abstract: Electrocardiography (ECG) and photoplethysmography (PPG) observe a shared cardiac process through different sampling clocks and a physiologically meaningful delay. Conventional pipelines resample both signals to a common grid, thereby mixing sampling-rate mismatch, clock distortion, and pulse-transit delay. We propose CardioClock, a continuous-time model that maps modality-specific timestamps to a monotone cardiac-phase coordinate, integrates observations on this coordinate, and decodes either modality at arbitrary query times. A nonnegative state-dependent delay field preserves the directed ECG-to-PPG relation, while phase-cycle and time-warp equivariance losses constrain the learned coordinate. Evaluation on MIMIC-IV Waveform, VitalDB, and CODE-15\% isolates robustness to sampling rate, offset, drift, and smooth temporal deformation. The study tests whether an explicit physiological time coordinate improves temporal robustness withou
    
[^230]: 基于注意力的多锚点直射径检测实现鲁棒的TDoA定位

    Attention-based Multi-Anchor Direct-Path Detection for Robust TDoA Localization

    [https://arxiv.org/abs/2612.17427](https://arxiv.org/abs/2612.17427)

    该论文提出一种基于注意力机制的神经网络，通过联合处理多锚点的信道脉冲响应矩阵来预测直射径位置分布与可见性评分，从而在不需硬性排除非视距锚点的情况下实现鲁棒的TDoA室内定位。

    

    基于到达时间差（TDoA）的精确室内定位需要在每个锚点的信道脉冲响应（CIR）中可靠地检测直射径。在多径丰富的环境中，反射分量可能压过直射径，导致峰值检测器选择有偏差的到达时间。大多数非视距（NLoS）识别与缓解方法将此视为单个锚点的问题，仅对标量距离测量进行处理，未能利用跨锚点之间的结构信息。我们提出了一种联合处理方法，使用基于注意力机制的神经网络处理完整的多锚点CIR矩阵。对于每个锚点，该网络预测直射径的位置分布和可见性评分，这些输出直接参数化了一个残差加权的TDoA框架，无需进行硬性的NLoS排除。通过由信道特性导出的软标签进行监督训练，该模型能够捕获空间特征，而不是记忆特定环境的几何布局。评估

    arXiv:2612.17427v1 Announce Type: cross  Abstract: Accurate indoor localization with time-difference-of-arrival (TDoA) requires reliable direct-path detection in each anchor's channel impulse response (CIR). In multipath-rich environments, reflected components can dominate the direct path, causing peak detectors to select a biased arrival. Most non-line-of-sight (NLoS) identification and mitigation approaches treat this as a per-anchor problem and operate on scalar range measurements, leaving cross-anchor structure unexploited. We propose a joint processing approach using an attention-based neural network operating on the full multi-anchor CIR matrix. For each anchor, the network predicts a direct-path placement distribution and a visibility score, which directly parameterize a residual-weighted TDoA framework without requiring hard NLoS exclusion. Supervised by channel-derived soft labels, the model captures spatial features rather than memorizing environment-specific geometry. Evalua
    
[^231]: 一种用于减少集合定量降水预报位移误差的机器学习后处理器

    A Machine Learning Post-processor to Mitigate Displacement Errors in Ensemble Quantitative Precipitation Forecasts

    [https://arxiv.org/abs/2612.17418](https://arxiv.org/abs/2612.17418)

    该研究利用基于对象诊断评估（MODE）的降水对象数据和近风暴环境参数构建机器学习后处理器，有效减少集合定量降水预报中的降水空间位移误差。

    

    由对流允许模式组成的集合预报已被证明可以改善暖季对流性暴雨的预报。尽管这些集合预报提高了定量降水预报（QPF）的技巧，但降水的空间位移误差仍然是一个难题，尤其是在洪水预报等关键应用场景中。本研究旨在利用机器学习工具减少定量降水预报中的空间位移误差，该工具通过降水对象属性和近风暴环境参数来预测降水质心位置。研究采用基于对象的诊断评估方法（MODE），对2018-2023年暖季发生的382次中尺度对流事件中高分辨率集合预报（HREF）成员的降水对象误差进行了表征。MODE数据和近风暴环境参数被用于构建一个基于机器学习（ML）的后处理器，以校正位移误差。

    arXiv:2612.17418v1 Announce Type: cross  Abstract: Ensembles comprised of convection-allowing models have been shown to improve forecasts of heavy rain with warm-season convection. Although these ensembles improve the skill of quantitative precipitation forecasts (QPF), spatial displacement errors of precipitation remain problematic, especially in critical scenarios such as flood prediction. The present research aims to reduce spatial displacement errors in QPF through machine learning tools that use precipitation object attributes and near-storm environment parameters to predict precipitation centroid locations. Using the Method for Object-based Diagnostic Evaluation (MODE), precipitation object errors in High-Resolution Ensemble Forecast (HREF) members were characterized for 382 mesoscale convective events occurring in the warm seasons from 2018-2023. The MODE data and near-storm environment parameters were used to create a machine learning (ML)-based post-processor to correct displa
    
[^232]: 观点之织物：相互依赖的态度如何约束世界观、预测行为并随时间演变

    The Fabric of Opinion: How Interdependent Attitudes Constrain Worldviews, Predict Behavior, and Evolve Over Time

    [https://arxiv.org/abs/2612.17401](https://arxiv.org/abs/2612.17401)

    该研究提出一种无需预先假设观点关联的方法，从五十年大规模调查数据中估计出观点间完整的相互依赖网络，该网络既能用20%的回答重构80%的态度，又能以最高91%的AUC预测投票行为，并揭示经济衰退先于观点碎片化的演变规律。

    

    人们的观点在不同领域之间相互约束的紧密程度如何？这种约束结构是否会以能够预测集体结果的方式演变？我们从综合社会调查（General Social Survey，1972–2021年；6,209个题项；n=65,784）和欧洲晴雨表调查（Eurobarometer，235次调查；398万参与者）中估计了数千个调查题项之间完整的相互依赖网络——无需预先筛选哪些观点应当相关。由此得到的观点相互依赖“织物”具有高度的结构化特征：仅知道一个人20%的回答，就能可靠地重构其余80%的回答，对超过90%的GSS受访者和超过99%的欧洲晴雨表受访者均适用。所学到的依赖关系能够预测2016年美国总统选举的投票选择（AUC最高达91%），并且在数十个观点目标上平均比仅使用人口统计特征高出27%。在过去五十年间，相互依赖织物揭示了经济衰退先于观点碎片化出现……（摘要原文在此处截断）

    arXiv:2612.17401v1 Announce Type: cross  Abstract: How tightly do people's opinions constrain one another across domains, and does this constraint structure evolve in ways that predict collective outcomes? We estimate the full web of interdependence among thousands of survey items---without pre-selecting which opinions should be related---from the General Social Survey (1972--2021; 6,209 items; $n=65{,}784$) and Eurobarometer (235 surveys; 3.98M participants). The resulting ``fabric'' of opinion interdependence is sufficiently structured that knowing only 20\% of a person's responses permits reliable reconstruction of the remaining 80\% for over 90\% of GSS and over 99\% of Eurobarometer respondents. The learned dependencies predict 2016 U.S.\ presidential vote choice (AUC up to $91\%$) and outperform demographics alone by 27\% on average across dozens of opinion targets. Over five decades, the interdependency fabric reveals that economic downturns precede the fragmentation of opinion 
    
[^233]: 建模儿科急诊科中检测与重新分类分诊不足患者的系统性影响

    Modelling Systemic Effects of Detecting and Reclassifying Under-Triaged Patients in a Pediatric Emergency Department

    [https://arxiv.org/abs/2612.17400](https://arxiv.org/abs/2612.17400)

    该研究利用梯度提升树模型预测儿科急诊科中最初被分诊为非紧急患者的危及生命恶化风险，并创新性地提出离散事件建模框架来模拟重新分类患者对急诊科整体医疗资源竞争与救治延误的系统性权衡影响。

    

    急诊科（ED）的分诊方法并不完美，可能将危重患者错误地分类为“非紧急”。基于机器学习的分诊不足患者识别可以防止延误挽救生命的救治。本研究分析了一家大型城市儿科急诊科四年内超过20万次就诊的队列数据。我们使用梯度提升树方法来预测最初被分诊为非紧急的患者出现危及生命恶化的情况（AUROC 0.80 [95% CI 0.78-0.81]）。这样的模型可以在真实的急诊科中用于将被标记的非紧急患者重新分类为紧急。然而在实际部署中，这种重新分类是有代价的：如果过多患者被升级分诊，将会增加对临床医生有限注意力的竞争，并可能导致整体救治延误的风险。为了评估这些权衡，我们提出了一个新颖的离散事件建模框架，用于模拟该模型在分诊环节对两年回顾性数据的前瞻性部署。

    arXiv:2612.17400v1 Announce Type: cross  Abstract: Emergency department [ED] triage methods are imperfect and may mistakenly classify critically ill patients as `non-urgent'. ML-driven identification of under-triaged patients may prevent delays in life-saving care. Here we analyze a cohort of more than 200k visits to a large urban pediatric emergency department over four years. We use gradient-boosted tree methods to predict life-threatening deterioration in patients initially triaged as non-urgent (AUROC 0.80 [95% CI 0.78-0.81]). Such a model could be used in real-world EDs to reclassify flagged non-urgent patients as urgent. In deployment, however, this reclassification comes at a cost: if too many patients are up-triaged, this will increase competition for finite clinician attention and risk overall delays in care. To assess these tradeoffs, we present a novel discrete event modelling framework to simulate prospective deployment of our model at triage across two years of retrospecti
    
[^234]: 生产级机器学习系统中伦理实践的定性研究

    A Qualitative Study of Ethical Practices in Production Machine Learning Systems

    [https://arxiv.org/abs/2612.17391](https://arxiv.org/abs/2612.17391)

    本研究通过问卷调查与访谈相结合的混合方法，实证考察了行业从业者在机器学习系统部署及其生命周期中识别与缓解伦理问题的实践，揭示了组织层面伦理意识与行动的不一致，并指出监管的必要性。

    

    机器学习系统经常被部署于高风险场景，从评估贷款申请到预测再犯率。围绕机器学习算法研究与开发的伦理问题已被广泛记录，然而，关于算法走出实验室、部署到实际系统之后这些伦理问题在实践中如何被处理，人们知之甚少。特别是，关于行业从业者在机器学习系统的持续部署和整个生命周期中如何识别并缓解伦理问题的实证研究十分有限。本文采用混合研究方法，对32名行业从业者进行了问卷调查，并访谈了14名从业者，以评估机器学习系统部署过程中发现的最常见伦理问题、相应的解决方案，以及各组织如何排定处理这些问题的优先级。我们的研究结果凸显了组织层面伦理意识和行动的不一致性，这表明需要监管……

    arXiv:2612.17391v1 Announce Type: cross  Abstract: Machine learning systems are frequently deployed for high-risk use cases, from evaluating loan applications to predicting recidivism. The ethical issues surrounding the research and development of machine learning algorithms are well-documented. However, far less is known about how these issues are handled in practice once algorithms leave the lab and are deployed in real systems. In particular, there is limited empirical research on how industry practitioners identify and mitigate ethical issues throughout the ongoing deployment and lifecycle of machine learning systems. Using a mixed-methods approach, we surveyed 32 and interviewed 14 industry practitioners to assess the most common ethical issues discovered during the deployment of ML systems, their solutions, and how organizations prioritize handling them. Our findings highlight inconsistent ethical awareness and action at the organizational level, suggesting a need for regulatory 
    
[^235]: 评估选择足以解释LLM交易流水线所报告的优势

    Evaluation Choices Account for the Reported Edge of an LLM Trading Pipeline

    [https://arxiv.org/abs/2612.17389](https://arxiv.org/abs/2612.17389)

    论文通过逐一改变评估选择发现，LLM交易流水线所报告的预测优势主要来自平滑化标签等评估方法的设定，而非模型本身的预测能力。

    

    语言模型交易流水线所报告的信息系数和夏普比率依赖于三个很少被改变的评估选择：信号所评分的标签、汇总分数的协议，以及计算分数所涵盖的股票范围。我们在2015-2026年的美国大盘股上重新实现了Trading-R1，并在保持预测器不变的情况下每次只改变一个评估选择，对能够重新评分的基于规则的信号进行测量。平滑化标签贡献了动量基准信息系数中的+0.202分，在相同数据行上的配对95%置信区间为[+0.165, +0.238]。剩余部分的总合并区间为[-0.007, +0.134]，其宽度足以涵盖九个重新评分方案中除两个之外的所有方案——这一阶梯涵盖从单特征线性模型到蒸馏推理模型。使用时点截面会使夏普比率损失0.99，在97.8%的指数成分股拥有价格数据的子时期中损失0.66。

    arXiv:2612.17389v1 Announce Type: cross  Abstract: Language-model trading pipelines report information coefficients and Sharpe ratios that rest on three rarely varied evaluation choices: the label the signal is scored against, the protocol that aggregates the scores, and the universe of stocks they are computed over. We reimplement Trading-R1 on US large-capitalisation stocks over 2015-2026 and vary one choice at a time while holding the predictor fixed, measuring each on the rule-based signals we can re-score. The smoothed label accounts for +0.202 points of the momentum baseline's information coefficient, a paired 95% interval of [+0.165, +0.238] on identical rows. What remains has a pooled interval of [-0.007, +0.134], wide enough to contain all but two of the nine re-scored arms, a ladder running from a one-feature linear model to a distilled reasoning model. A point-in-time cross-section costs 0.99 of Sharpe ratio, and 0.66 in the sub-period where 97.8% of index members have price
    
[^236]: 受控永磁同步电机定子绕组匝间短路故障诊断：基于熵的特征提取与多层感知机分类器

    Diagnosis of ITSC Faults in Stator Windings of Controlled PMSM: Entropy-Based Feature Extraction and MLP Classifier

    [https://arxiv.org/abs/2612.17387](https://arxiv.org/abs/2612.17387)

    该论文提出利用香农熵从不同转速、负载和故障严重程度下的定子电流信号中提取判别特征，并结合多层感知机分类器，实现永磁同步电机匝间短路故障的可靠诊断，平均准确率达92.8%。

    

    本文研究了受控实验条件下永磁同步电机（PMSM）匝间短路（ITSC）故障的诊断方法。该研究基于在不同转速、负载水平和故障严重程度下采集的定子电流信号。由于变频调速下的时域波形无法清晰揭示故障，因此采用香农熵来捕捉信号复杂度的变化并提取具有判别性的特征，随后将该特征作为多层感知机（MLP）分类器的输入。实验结果表明，所提出的方法能够有效区分健康与故障状态，平均准确率达92.8%、精确率达94%、召回率达96.6%、F1分数达95.2%。这些结果证明了香农熵与多层感知机相结合在永磁同步电机匝间短路故障可靠诊断方面的潜力。

    arXiv:2612.17387v1 Announce Type: cross  Abstract: This paper investigates the diagnosis of Inter-Turn Short-Circuit (ITSC) faults in Permanent Magnet Synchronous Machines (PMSM) under controlled experimental conditions. The study is based on stator current signals acquired for different speeds, load levels, and fault severities. Since time-domain waveforms under variable speed drive do not clearly reveal the fault, Shannon entropy is used to capture variations in signal complexity and extract a discriminative feature. This feature is then used as input to a Multi-Layer Perceptron (MLP) classifier. The experimental results show that the proposed approach can effectively distinguish healthy and faulty conditions, achieving mean values of 92.8% accuracy, 94% precision, 96.6% recall, and 95.2% F1-score. These results demonstrate the potential of Shannon entropy combined with MLP for reliable ITSC fault diagnosis in PMSMs.
    
[^237]: 面向蛋白质理解任务的多轴分布外基准测试

    A Multi-Axis Out-of-Distribution Benchmark for Protein Understanding Tasks

    [https://arxiv.org/abs/2612.17382](https://arxiv.org/abs/2612.17382)

    该论文提出了POOR基准测试，涵盖10个蛋白质任务，通过24-28个分布外场景标志从序列/进化、结构和功能三个维度系统评估蛋白质理解模型的分布外鲁棒性。

    

    arXiv:2612.17382v1 Announce Type: cross

    arXiv:2612.17382v1 Announce Type: cross  Abstract: Protein representation learning has advanced rapidly, driven by large-scale language models and structure encoders. However, most existing benchmarks evaluate models under independent and identically distributed (IID) settings or rely on a single out-of-distribution (OOD) axis, such as sequence identity. In real-world applications, test proteins frequently diverge from the training distribution along multiple biological dimensions---sequence, structure and function---yet current benchmarks do not systematically measure model robustness under these diverse shifts. To address this gap, we introduce \textbf{POOR} (\textbf{P}rotein \textbf{O}ut-\textbf{O}f-distribution \textbf{R}obustness), a robust OOD benchmark for protein understanding that spans 10 protein tasks, each annotated with 24--28 OOD scenario flags covering sequence/evolutionary OOD, structural OOD, and functional OOD. We further propose \textbf{ProDPR} (\textbf{Pro}tein \tex
    
[^238]: 用于验证结构化学生状态表征的逆向学生模拟

    Inverse Student Simulation for Validating Structured Student-State Representations

    [https://arxiv.org/abs/2612.17374](https://arxiv.org/abs/2612.17374)

    本文提出逆向学生模拟（ISS）框架，用于检验结构化学生状态标签是否因学生而异、能否从对话中恢复、以及是否真正被学生模拟器使用，并在394段MathDial对话上验证了该方法。

    

    智能辅导系统可能会基于看似准确却并未建立在个体行为之上的学生状态标签来做出个性化决策。现有评估通常只测试预测准确性，而没有追问这些标签是否包含学生特定证据，或是否会影响下游模拟。我们提出逆向学生模拟（ISS），这是一个用于检验结构化学生状态标签是否因学生而异、能否从对话中恢复、以及是否真正被学生模拟器使用的框架。ISS用30个知识成分（KC）掌握概率、70个误解代码概率和四个探索性元认知字段来表示学生状态。我们在394段包含人类导师与大语言模型模拟学生角色的MathDial对话上对ISS进行了评估。两名编码员独立分配了宽泛的人工类别，一致性较高（kappa = 0.701–0.847）。KC估计包含有限但可检测的学生特定证据…

    arXiv:2612.17374v1 Announce Type: cross  Abstract: Intelligent tutoring systems may make personalized decisions using student-state labels that appear accurate but are not grounded in individual behavior. Existing evaluations often test prediction accuracy without asking whether such labels contain student-specific evidence or influence downstream simulation. We present inverse student simulation (ISS), a framework for testing whether structured student-state labels vary across students, can be recovered from dialogue, and are actually used by a student simulator. ISS represents student state with 30 knowledge-component (KC) mastery probabilities, 70 misconception-code probabilities, and four exploratory metacognition fields. We evaluate ISS on 394 MathDial dialogues with human tutors and an LLM-simulated student role. Two coders independently assigned broad human categories, with substantial agreement (kappa = 0.701-0.847). KC estimates contained limited but detectable student-specifi
    
[^239]: PPAGE：作为多智能体强化学习本科生入门平台的捕食者-猎物网格世界环境

    PPAGE: A Predator-Prey Gridworld as an Undergraduate On-Ramp to Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.17371](https://arxiv.org/abs/2612.17371)

    PPAGE是一个专为本科生设计的开源捕食者-猎物网格世界环境，通过强制扩展契约（两方法接口、受保护的物理核心与类型化插件）降低参与多智能体强化学习研究所需的准备门槛。

    

    多智能体强化学习（MARL）几乎只在研究生阶段教授。单智能体强化学习拥有真正的本科生入门途径；然而，这条途径在多智能体这一步就中断了。其原因可以推广到MARL之外：那些自称对新手友好的工具往往假设了一个并未明确说明的准备门槛，因为它们最初面向的受众早已达到了这个门槛。PPAGE（捕食者-猎物原型网格世界环境）正是为尚未达到该门槛的本科生而构建的，并验证了一个关键主张：强制的扩展契约能够降低做出贡献所需的准备工作，因为贡献者只需满足一个接口，而无需理解整个系统。PPAGE是一个开源的网格世界环境：包含受保护的物理核心、类型化插件，以及隐藏在仅含两个方法的单一接口背后的八个示例学习基线，涵盖从表格型Q学习到异步actor-critic算法。固定种子可以逐位复现环境构建与数据采集过程……

    arXiv:2612.17371v1 Announce Type: cross  Abstract: Multi-agent reinforcement learning (MARL) is taught almost exclusively at graduate level. Single-agent RL has a genuine undergraduate on-ramp; however, it terminates at the multi-agent step. The reason generalizes past MARL: tools that call themselves accessible to newcomers assume a preparation floor they do not explicitly state, because the audience they were built for has already achieved it. PPAGE (Predator--Prey Archetype Gridworld Environment) is built for the undergraduate who has not, and tests one key claim: an enforced extension contract lowers the preparation a contribution needs, because a contributor satisfies one interface rather than understanding the system. It is an open-source gridworld: a protected physics core, typed plugins, and eight example learning baselines behind one two-method interface, spanning tabular Q-learning to asynchronous actor--critic. A fixed seed reproduces construction and rollouts bit-for-bit; p
    
[^240]: 超越性能：为材料研究选择合适用途的大语言模型

    Beyond performance: selecting fit-for-purpose large language models for materials research

    [https://arxiv.org/abs/2612.17370](https://arxiv.org/abs/2612.17370)

    提出COSTA成本感知科学任务评估框架，联合衡量大语言模型的科学性能、响应有效性、可重复性与实际推理成本，并揭示LLM并非在所有材料科学任务中都是最佳选择。

    

    大语言模型在材料科学和化学领域的应用日益增多，但选择合适的模型不能仅仅依靠比较任务性能。科学的实用性还要求在可接受的实际成本下获得有效且可重复的响应。本文研究了这些因素如何在不同科学任务中影响模型选择。我们提出了COSTA（成本感知科学任务评估）框架，该框架在不同提示配置下联合评估科学性能、模型响应有效性、可重复性、token使用量以及实际推理成本。我们在四个成熟的基准测试（涵盖五项科学任务）上，评估了来自五个提供商家族和多个价格区间的23个模型。结果揭示了不同的模型选择模式：在某些任务中，即使是最强的LLM配置，其准确性仍低于成熟的任务专用方法，这表明LLM并不总是合适的选择；在其他任务中……

    arXiv:2612.17370v1 Announce Type: cross  Abstract: Large language models are increasingly used in materials science and chemistry, but selecting a suitable model requires more than comparing task performance. Scientific usefulness also requires valid, repeatable responses at an acceptable realized cost. Here, we examine how these factors shape model choice across scientific tasks. We introduce COSTA, a Cost-aware Scientific Task Assessment framework that jointly evaluates scientific performance, model response validity, repeatability, token use and realized inference cost across different prompting configurations. We evaluate 23 models from five provider families and multiple price ranges on four established benchmarks comprising five scientific tasks. The results reveal different model selection patterns. In some tasks, even the strongest LLM configurations remain less accurate than established task-specific methods, showing that an LLM is not always the appropriate choice. In others,
    
[^241]: 行走于超立方体：无需矩阵的无偏量子配分函数计算

    Walking the Hypercube: Unbiased Quantum Partition Functions Without the Matrix

    [https://arxiv.org/abs/2612.17359](https://arxiv.org/abs/2612.17359)

    该论文提出了一种结合图随机特征与Hutchinson随机迹估计器的无偏随机估计方法，仅通过局部随机游走即可计算量子自旋哈密顿量的配分函数及 tr(f(H))，完全避免矩阵显式化，且每步计算成本仅为 O(n+d)，与希尔伯特空间维度无关。

    

    计算n个格点上量子自旋哈密顿量H的配分函数 Z = tr(e^{-βH}) 是统计物理和量子化学中的基本问题。然而，精确计算需要 O(8^n) 的时间和 O(4^n) 的内存，使得除最小系统外都无法处理。我们提出了Z的无偏随机估计器，更一般地，对于任何具有收敛幂级数的函数f，都可以在指数级大、隐式定义的算子上估计 tr(f(H))，仅需使用局部随机游走，同时避免了矩阵显式化和矩阵-向量乘积。我们的方法将图随机特征与Hutchinson随机迹估计器相结合，并利用量子自旋哈密顿量的代数结构，将每步计算成本降低到 O(n + d)，其中d是自旋耦合图的平均度数，与希尔伯特空间维度 N = 2^n 无关。

    arXiv:2612.17359v1 Announce Type: cross  Abstract: Computing the partition function $Z = \mathrm{tr}(e^{-\beta H})$ of a quantum spin Hamiltonian $H$ on $n$ sites is a fundamental problem in statistical physics and quantum chemistry. However exact evaluation requires $O(8^n)$ time and $O(4^n)$ memory making it intractable for all but the smallest systems. We propose an unbiased stochastic estimator of $Z$, and more generally of $\mathrm{tr}(f(H))$ for any function $f$ admitting a convergent power series over exponentially large, implicitly defined operators using only local random walks, avoiding both matrix materialization and matrix-vector products. Our approach combines Graph Random Features with the Hutchinson's stochastic trace estimator, and exploits the algebraic structure of quantum spin Hamiltonians to reduce the per-step computational cost to $O(n + d)$, where $d$ is the mean degree of the spin coupling graph, independent of the Hilbert space dimension $N = 2^n$. We validate 
    
[^242]: 超越行为相似性：以决策为中心的学生模拟评估

    Beyond Behavioral Similarity: DecisionCentered Evaluation of Student Simulation

    [https://arxiv.org/abs/2612.17355](https://arxiv.org/abs/2612.17355)

    本文提出“以决策为中心的有效性”评估框架，通过检验学生模拟是否保留支持分配、活动选择等学生层面的关键决策（而非仅比较行为相似性），发现九种模拟方法在27个实验设置中均表现不佳，即使最佳方法也几乎无法复现真实学生决策。

    

    学生模拟支持“教学式学习”、教学策略测试以及学习系统的评估。然而，标准评估指标无法显示模拟交互是否保留了学生层面的决策。我们提出了“以决策为中心的有效性”框架，该框架将预定义的决策规则应用于每个学生的真实观察交互延续和模拟交互延续，然后评估所得决策之间的一致性。该框架考察了个性化学习系统中的四种常见决策：分配有限的辅导支持、选择后续学习活动、识别不活跃学生以促使其重新参与学习，以及判断学生是否已准备好进入下一阶段。我们在OULAD、EdNet KT3和ASSISTments三个数据集上评估了九种学生模拟方法，共形成27个研究设置。在支持分配决策上，即使表现最好的模拟方法也几乎与真实观察到的排名没有任何一致性。若用真实观察数据替换模拟交互延续数据……

    arXiv:2612.17355v1 Announce Type: cross  Abstract: Student simulation supports learning-by-teaching, instructional strategy testing, and the evaluation of learning systems. However, standard measures do not show whether simulated interactions preserve student-level decisions. We introduce decision-centered validity, a framework that applies a predefined decision rule to each student's observed and simulated interaction continuations, then assesses agreement between the resulting decisions. The framework examines four common decisions in personalized learning systems: allocating limited support, selecting follow-up activities, identifying inactive students for re-engagement, and determining readiness to advance. We evaluate nine student-simulation approaches across OULAD, EdNet KT3, and ASSISTments, yielding 27 study settings. For support allocation, even the best-performing approach showed almost no agreement with observed rankings. Replacing simulated continuations with observed ones 
    
[^243]: 职位推荐系统中交叉性公平与偏见缓解的实证研究

    An Empirical Study of Intersectional Fairness and Bias Mitigation in Job Recommendation Systems

    [https://arxiv.org/abs/2612.17352](https://arxiv.org/abs/2612.17352)

    本文通过实证研究揭示了基于Transformer的职位推荐系统中的关键发现——即使模型对单一受保护属性（如性别或种族）表现公平，在性别、种族、年龄等多属性交叉的人口群体上仍可能出现显著偏见，并对多种偏见缓解策略进行了对比评估。

    

    随着自动化职位推荐系统在招聘流程中的日益普及，确保跨不同人口群体的公平决策已成为一项关键挑战。现有的职位推荐公平性研究主要聚焦于单一受保护属性，而往往忽视交叉性偏见。本文使用包含多种人口属性（包括性别、种族、年龄组和工作经验水平）的招聘数据集，研究了基于Transformer的职位推荐系统中的交叉性公平性。研究采用人口平等性、条件人口平等性和机会平等性指标对公平性进行评估，并对多种偏见缓解策略进行了对比分析。实验结果表明，对单一受保护属性看似公平的模型，在交叉人口群体上仍可能表现出显著的不公平性。此外，尽管所有研究的（原文摘要在此处截断）……

    arXiv:2612.17352v1 Announce Type: cross  Abstract: As automated job recommendation systems are increasingly adopted in recruitment processes, ensuring fair decision-making across diverse demographic groups has become a critical challenge. Existing research on fairness in job recommendation mainly focuses on single protected attributes, while often overlooking intersectional bias. This paper investigates intersectional fairness in transformer-based job recommendation systems using a recruitment dataset containing multiple demographic attributes, including gender, race, age group, and experience level. Fairness is evaluated using demographic parity, conditional demographic parity, and equal opportunity measures. In addition, several bias mitigation strategies are comparatively analyzed. Experimental results reveal that models appearing fair for individual protected attributes may still exhibit significant unfairness across intersectional demographic groups. Furthermore, while all investi
    
[^244]: CodeScaff：从智能体编写的程序到零样本移动双臂视觉运动策略

    CodeScaff: From Agent-Written Programs to Zero-Shot Mobile Bimanual Visuomotor Policies

    [https://arxiv.org/abs/2612.16912](https://arxiv.org/abs/2612.16912)

    CodeScaff框架将智能体编写的程序作为强化学习的临时脚手架，通过教师-学生学习将脆弱的程序转化为鲁棒的视觉运动策略，在模拟任务中成功率从21.9%提升至95.9%，并能零样本部署到真实移动双臂机器人上完成多种精细操作任务。

    

    编码智能体可以为机器人操作编写程序，但这些程序通常依赖于精确的物体位姿，并且在抓取滑脱或物体意外移动时难以恢复。我们提出了CodeScaff，这是一个将智能体编写的程序作为强化学习临时脚手架的框架。教师策略从成功程序执行的中间状态开始，仅当评论家预测的回报高于教师自身动作的回报时才模仿程序动作。随后，我们在学生策略会访问的状态下，利用教师示范和纠正动作来训练视觉运动学生策略。在物理随机化条件下的十项模拟任务中，学习得到的教师策略平均成功率达95.9%，而原始程序仅为21.9%。我们在无需进一步训练的情况下将学生策略部署到移动双臂机器人上。机器人完成了拔出插销、挂上圆环、插入销钉和翻转板条箱等任务，还能搬运长杆等操作。

    arXiv:2612.16912v1 Announce Type: cross  Abstract: Coding agents can write programs for robotic manipulation, but these programs often rely on precise object poses and struggle to recover when a grasp slips or an object moves unexpectedly. We present CodeScaff, a framework that uses agent-written programs as temporary scaffolds for reinforcement learning. A teacher starts from intermediate states of successful program executions. It imitates a program action only when the critic predicts a higher return than for the teacher's own action. We then train a visuomotor student on teacher demonstrations and corrective actions at states the student visits. Across ten simulated tasks under physical randomization, the learned teachers achieve a mean success rate of 95.9%, compared with 21.9% for the original programs. We deploy the students on a mobile bimanual robot without further training. The robot extracts a pin, hangs a ring, inserts a peg, and flips a crate. It also carries a bar with bo
    
[^245]: SAFE-GAD：基于空间-频谱表征学习与频率门控评分的伪装感知图异常检测

    SAFE-GAD: Camouflage-Aware Graph Anomaly Detection with Spatial-Spectral Representation Learning and Frequency-Gated Scoring

    [https://arxiv.org/abs/2612.16459](https://arxiv.org/abs/2612.16459)

    该论文提出SAFE-GAD框架，通过空间-频谱去偏表示学习捕获社区语义与局部异质性，并结合频率门控评分机制，有效抵御异常节点的伪装行为，实现更可靠的图异常检测。

    

    图异常检测（GAD）在电子商务、社交媒体安全和金融欺诈检测等多个领域中发挥着重要作用。然而，现有的GAD方法常常被异常节点的伪装行为所误导——这些异常节点通过与相似的良性实体建立连接来融入正常社区。这种行为会使表示学习产生偏差，将异常节点向正常节点平滑，从而导致异常评分的区分度降低且不可靠。为解决这一问题，我们提出了一种面向伪装感知图异常检测的空间-频谱与频率门控学习框架（SAFE-GAD），用于学习抗伪装的节点表示并获得可靠的异常评分。具体而言，为学习抗伪装的节点表示，SAFE-GAD引入了一个空间-频谱去偏表示学习模块，以同时捕获社区语义和局部异质性，并结合精心设计的...

    arXiv:2612.16459v1 Announce Type: new  Abstract: Graph Anomaly Detection (GAD) plays an important role in various domains, such as e-commerce, social media security, and financial fraud detection. However, existing GAD methods are often misled by the camouflage behavior whereby anomalous nodes establish connections with similar benign entities to blend into normal communities. Such behavior can bias representation learning by smoothing anomalous nodes toward normal ones, making anomaly scoring less discriminative and unreliable. To address this issue, we propose a Spatial-spectral And Frequency-gated lEarning framework for camouflage-aware Graph Anomaly Detection (SAFE-GAD) to learn camouflage-resistant node representations and derive reliable anomaly scores. Specifically, to learn camouflage-resistant node representations, SAFE-GAD introduces a spatial-spectral debiased representation learning module to capture both community semantics and local heterogeneity, together with well-craft
    
[^246]: 可修订就绪的记忆：笔记必须保留什么才能在前提改变后重新计算

    Revision-Ready Memory: What a Note Must Keep So That a Changed Premise Can Be Recomputed

    [https://arxiv.org/abs/2612.16362](https://arxiv.org/abs/2612.16362)

    研究发现压缩记忆的高召回率并不能保证可修订性，笔记必须保留带标注操作数的规则（而非记录所选项）才能在前提改变后正确重算，并需通过隐藏探针将规则身份与答案准确性分开审计。

    

    模型自身推理的记忆通常被压缩到一定预算内，而压缩记忆的评估标准通常是召回率。我们证明高召回率并不能保证可修订性：在一个包含200个条目、覆盖四个领域的基准测试中，一个32字符的摘要将召回率保持在98%，但修订成功率从91%降至57%，在公式密集的条目上更是降至14%。通过与等长笔记的配对消融实验，我们识别出缺失的内容：在4B参数的阅读器上，存储带有标注操作数的规则可将修正后的数量从58%提升至98%，而记录选择了哪个操作数则没有带来任何提升。第二个实验揭示了一个测量问题：一个表达式可以在并非预期规则的情况下正确回答修正问题。因此，我们使用能翻转操作数绑定关系的隐藏探针，将规则身份与答案准确性分开评分。在该审计下，一个将推理轨迹转录为类型化账本的写入器在94%的条目上保留了预期规则，并回答了……（摘要截断）

    arXiv:2612.16362v1 Announce Type: new  Abstract: Memories of a model's own reasoning are usually compressed to a budget, and compressed memories are evaluated on recall. We show that high recall does not guarantee revision: across a 200-item, four-domain benchmark, a 32-character summary preserves recall at 98% while revision falls from 91% to 57%, and to 14% on formula-heavy items. A paired ablation with notes of matched length identifies the missing content: at a 4B reader, storing the rule with labeled operands lifts the corrected quantity from 58% to 98%, while recording which operand was chosen adds nothing. A second experiment exposes a measurement problem: an expression can answer a correction correctly without being the intended rule. We therefore score rule identity separately from answer accuracy, using hidden probes that flip which operand binds. Under that audit, a writer that transcribes the trace into a typed ledger preserves the intended rule on 94% of items and answers 
    
[^247]: ForceEdit：将多轮图像编辑扩展至1,000轮

    ForceEdit: Scaling Multi-Turn Image Editing to 1,000 Turns

    [https://arxiv.org/abs/2612.16323](https://arxiv.org/abs/2612.16323)

    ForceEdit通过算子层面的去偏自强制（DSF）训练与状态层面的恒定内存锚点混合（PAB）机制，分别解决多轮编辑中的误差累积与状态传输冲突，将多轮图像编辑稳定扩展至1,000轮而不发生场景崩溃。

    

    少步整流流编辑器在多轮编辑中面临严峻的稳定性-可塑性困境：在像素空间重新编码下串联编辑会不断累积重构误差与引导漂移，直至场景崩溃；而将每一轮锚定于源图像虽能保留背景，却只能以撤销删除操作、停滞全局编辑为代价。我们将这些失败分解为算子层面的误差累积与状态层面的传输冲突，并引入ForceEdit分别独立地解决这两类问题。在算子层面，去偏自强制在像素空间自展开过程中对未编辑标记减去均匀的教师偏差，在不到1.5 GPU小时内即可训练出可合并的rank-16 LoRA，且无需配对目标数据。在状态层面，渐进式锚点混合以一个恒定内存的锚点取代不断增长的缓存，该锚点引导未编辑区域的流轨迹，通过受保护的掩码提交经验证的局部编辑，并在检测到全局变化时进行重置。在11个开源编辑模型（摘要在此处截断）

    arXiv:2612.16323v1 Announce Type: cross  Abstract: Few-step rectified-flow editors face a sharp stability-plasticity dilemma in multi-turn editing: chaining edits under pixel-space re-encoding compounds reconstruction and guidance drift until scenes collapse, whereas pinning every turn to the source preserves backgrounds only by reverting deletions and stalling global edits. We separate these failures into operator-level error accumulation and a state-level transport conflict, and introduce ForceEdit to address each independently. At the operator level, Debiased Self-Forcing (DSF) subtracts uniform teacher bias over unedited tokens on pixel-space self-rollouts, training a mergeable rank-16 LoRA in <1.5 GPU-hours without paired targets. At the state level, Progressive Anchor Blending (PAB) replaces growing caches with one constant-memory anchor that steers unedited flow trajectories, commits verified local edits via a guarded mask, and resets on global shifts. Across 11 open-weight edit
    
[^248]: 评估结果是设计选择的产物吗？来自生成式AI简历筛选审计研究的启示

    Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening

    [https://arxiv.org/abs/2612.15599](https://arxiv.org/abs/2612.15599)

    该研究将40篇生成式AI简历筛选偏见审计论文的评估设计分解为46个设计维度，并通过762次反事实评估证明，看似细微的评估设计选择差异会显著改变研究结论，表明AI偏见评估的结果在很大程度上是研究者设计选择的产物。

    

    生成式AI支持极为多样化的任务、任务表述方式的差异以及广泛的输入类型。这种灵活性同样在评估设计中为研究者带来了大量自由度，即使是看似微小的设计差异也可能显著影响研究结论。我们通过对40篇关于生成式AI简历筛选中性别与种族偏见的论文进行分析来展示这一现象。尽管这些研究针对相同的大方向研究问题并采用相似的方法，却得出了截然不同的结论。为了理解这种分歧，我们借鉴了社会科学中关于整合性实验设计的最新研究，将这些论文中的评估设计分解为46个不同的维度——这些研究在这些维度上表现出相当大的差异。随后，我们通过组合性地变化原始论文中的评估设计选择，开展了762次反事实评估

    arXiv:2612.15599v1 Announce Type: new  Abstract: Generative AI supports a remarkable diversity of tasks, variation in how those tasks are formulated, and a wide range of input types. This same flexibility also creates many researcher degrees of freedom in the design of evaluations, where even seemingly minor design differences can substantially affect findings. We demonstrate this phenomenon through an analysis of 40 papers on gender and racial bias in generative AI resume screening. Although these studies address the same broad research question and rely on similar methods, they reach strikingly different conclusions. To understand this divergence, we adapt recent work on integrative experiment design from the social sciences, and decompose the evaluation designs in these papers into 46 distinct dimensions along which the studies exhibit considerable variation. We then run 762 counterfactual evaluations by combinatorially varying the evaluation design choices from these original paper
    
[^249]: 有限重叠下基于分块分解的异质剂量-反应曲面估计

    Heterogeneous Dose-Response Surface Estimation via Blockwise Decomposition under Limited Overlap

    [https://arxiv.org/abs/2612.15032](https://arxiv.org/abs/2612.15032)

    本文提出基于低维处理子集的分块投影因果曲面方法，实现对全局异质剂量-反应曲面的精确分解，从而克服有限重叠下高维曲面估计困难与部分区域不可识别的问题。

    

    在多个连续处理下估计异质性处理效应具有挑战性，但在各个领域中都十分重要。在多个连续处理下，目标估计量是异质剂量-反应曲面（HDRS），即定义在联合处理空间上的高维因果曲面。现有方法主要致力于提高估计精度，但仍然依赖于整个处理空间上的充分重叠。然而，在有限重叠条件下，学习HDRS之所以困难，不仅是因为估计高维曲面在统计上具有挑战性，还因为曲面的相应部分无法从观测数据中识别出来。为解决这一问题，我们提出了一种结构化的解决方案，该方案基于定义在低维处理子集上的分块投影因果曲面。这些投影曲面实现了对全局HDRS的精确分解。通过对活跃处理施加结构先验……

    arXiv:2612.15032v1 Announce Type: new  Abstract: Estimating heterogeneous treatment effects under multiple continuous treatments is challenging but important across domains. Under multiple continuous treatments, the target estimand is the heterogeneous dose-response surface (HDRS), a high-dimensional causal surface over the joint treatment space. Existing methods mainly aim at improving estimation accuracy while still relying on sufficient overlap over the full treatment space. However, under limited overlap, learning the HDRS is difficult not only because estimating a high-dimensional surface is statistically challenging, but also because the corresponding parts of the surface are not identifiable from observational data. To address this, we propose a structured solution based on blockwise projected causal surfaces defined on low-dimensional treatment subsets. These projected surfaces induce an exact decomposition of the global HDRS. By imposing a structural prior on the active treatm
    
[^250]: SpatialRT：照片级真实感具身仿真超过200倍的加速

    SpatialRT: Over 200x Acceleration for Photorealistic Embodied Simulation

    [https://arxiv.org/abs/2612.14607](https://arxiv.org/abs/2612.14607)

    提出独立纯CUDA渲染引擎SpatialRT，将物理仿真与视觉渲染完全解耦，实现照片级真实感具身仿真超过200倍的加速，并配套发布连通街道、空域与室内空间的城市规模交互式世界SpatialWorld。

    

    训练通用具身智能体需要在同一个物理世界中，跨机械臂操作、足式运动、室内导航和三维飞行等任务进行大规模闭环交互。然而，现有仿真器将物理仿真与重量级的图形渲染管线捆绑在一起，形成了视觉并发瓶颈：一旦开启照片级真实感相机，单GPU并发能力便骤降至约1,000个世界，并导致无头计算集群上的在线训练停滞不前。我们提出SpatialRT，一个独立的纯CUDA渲染引擎，将物理仿真与视觉渲染完全解耦；同时配套推出SpatialWorld，一个城市规模的交互式世界，将街道和空域与可进入的两层室内空间连通。SpatialRT能在数秒内将静态几何与全局光照编译为一个共享的O(1) GPU场景缓存，并通过度量深度在CUDA寄存器中将其与动态机器人、物体和同伴智能体（由任意物理后端驱动）融合。该系统兼容Unreal Engine 5、Isaac Lab、RoboLab和MuJoCo。

    arXiv:2612.14607v1 Announce Type: cross  Abstract: Training generalist embodied agents requires massive closed-loop interaction across manipulation, legged locomotion, indoor navigation, and 3D flight in one physical world. Yet existing simulators lock physics to heavy graphics pipelines, creating a visual concurrency wall: opening photorealistic cameras collapses single-GPU concurrency to ~1,000 worlds and stalls online training on headless compute clusters. We present SpatialRT, a standalone pure-CUDA rendering engine that completely decouples physics from visual rendering, paired with SpatialWorld, a city-scale interactive world connecting streets and airspace to enterable two-story interiors. SpatialRT compiles static geometry and global illumination in seconds into one shared O(1) GPU scene cache, fusing it in CUDA registers by metric depth with dynamic robots, objects, and peer agents stepped by any physics backend. Compatible with Unreal Engine 5, Isaac Lab, RoboLab, and MuJoCo 
    
[^251]: 冻结编码器的代价是什么？儿童头戴相机视频上语言适配的配对域内测试

    What Does a Frozen Encoder Cost? A Paired, In-Domain Test of Language Adaptation on Child Head-Camera Video

    [https://arxiv.org/abs/2612.14144](https://arxiv.org/abs/2612.14144)

    该研究通过配对域内实验发现，对冻结的儿童训练视觉编码器进行LoRA语言适配可在新视频和新儿童上带来约6-7分的稳定提升，揭示了以往编码器比较中“冻结”做法所隐藏的性能代价。

    

    在词汇学习任务中，那些将儿童训练的视觉编码器远远排在网络训练编码器之后的比较，都保持了编码器冻结。我们测量了冻结所付出的代价。在BabyView头戴相机视频上，我们使用LoRA在由两个VLM评判器标记为指代性的话语-帧对上对一个儿童训练的编码器进行适配，并将其与冻结对照组进行比较：即相同流程但编码器保持冻结，并使用四种冻结读出方法中的最佳一种进行读出。两个分支均在SAMEHOME上评分，该数据集的干扰项全部来自目标儿童自己的视频：若干扰项来自其他儿童，一个仅能看到每张图像所处家庭环境的评分器在25%的随机水平下即可达到41.3%。在这些域内项目上（其目标由相同评判器提出），适配在来自训练儿童录制日的新视频上带来+7.1分的提升，在14名新儿童上带来+6.6分的提升（预注册测试，五个随机种子）。在重新训练读出方法的情况下，以及在未使用任何测试数据进行预训练的编码器中，该增益依然存在。（摘要在此处被截断）

    arXiv:2612.14144v1 Announce Type: cross  Abstract: Comparisons that place child-trained vision encoders far behind web-trained ones at word learning keep the encoder frozen. We measure what freezing costs. On BabyView head-camera video, we adapt a child-trained encoder with LoRA on the utterance-frame pairs that two VLM judges mark as referential, and compare it with a frozen control: the same pipeline with the encoder frozen, read out with the best of four frozen readouts. Both arms are scored on SAMEHOME, whose foils all come from the target child's own videos: with foils from other children, a scorer that sees only the home of each image reaches 41.3% at 25% chance. On these in-domain items, whose targets the same judges proposed, adaptation gains +7.1 points on new videos from the recording days of training children and +6.6 on 14 new children (registered tests, five seeds). The gain remains under a retrained readout and in an encoder pretrained without any test data. On the 500 ta
    
[^252]: RAEM：面向长时程机器人操作的具有事后信用分配的检索感知情景记忆

    RAEM: Retrieval-Aware Episodic Memory with Hindsight Credit Assignment for Long-Horizon Robotic Manipulation

    [https://arxiv.org/abs/2612.12668](https://arxiv.org/abs/2612.12668)

    该论文提出RAEM框架，通过轻量级语义索引按含义而非时间顺序整合与检索关键帧，并将关键帧的写入和释放决策建模为强化学习动作，利用事后奖励进行信用分配，从而提升长时程机器人操作中情景记忆的有效性。

    

    长时程操作需要基于当前观测中已经不可见的信息采取行动。我们研究分层视觉-语言-动作策略中的情景记忆，其中高层模型保留关键帧并为后续决策进行检索。先前的系统将记忆组织为扁平缓冲区，并使用与任务无关的启发式方法来决定存储什么，而没有考虑某一帧之后是否会有用。我们提出了RAEM（检索感知情景记忆），它建立在两个核心想法之上。首先，关键帧图像仍然是主要的情景证据，而策略生成的标签以及固定的文本和视觉表示构成一个轻量级语义索引，该索引按含义而非时间邻近性来整合帧，并按需检索相关图像；基于容量的逐出机制对记忆库的规模进行约束。其次，我们将关键帧的写入和释放决策形式化为强化学习动作。一个强化学习事后奖励追溯性地（为这些决策分配信用）……

    arXiv:2612.12668v1 Announce Type: cross  Abstract: Long-horizon manipulation requires acting on information that is no longer visible in the current observation. We study episodic memory for hierarchical vision-language-action policies, in which a high-level model retains keyframes and retrieves them for later decisions. Prior systems organize memory as a flat buffer and use task-agnostic heuristics to decide what to store, without considering whether a frame will later be useful. We present RAEM (Retrieval-Aware Episodic Memory), built on two ideas. First, keyframe images remain the primary episodic evidence, while policy-generated labels and fixed text and visual representations form a lightweight semantic index that consolidates frames by meaning rather than temporal proximity and retrieves relevant images on demand; capacity-based eviction bounds the bank. Second, we formulate keyframe write and release decisions as reinforcement learning actions. An RL hindsight reward retroactive
    
[^253]: 零样本扰动响应预测的小模型方法

    A Small-Model Approach to Zero-Shot Perturbation Response Prediction

    [https://arxiv.org/abs/2612.12026](https://arxiv.org/abs/2612.12026)

    该论文提出一种紧凑的小模型方法，在组合式零样本基因扰动响应预测任务中，无需大规模生成模型即取得七项评估指标上的最佳平均排名（8.43），超越了已发表的大型生成模型。

    

    预测基因扰动的响应是细胞建模中的一个核心开放性问题。近期许多进展来自于在大量单细胞数据集上训练大型生成模型。我们研究了这种规模是否真的必要。我们研究组合式零样本预测问题：每个测试扰动仅在其他细胞系中测量过，而目标细胞系仅在其他扰动下测量过，因此每个测试中的扰动-细胞系配对都是完全未见过的。我们的紧凑模型在与另外26个已发表结果一起比较时，在七项评估指标上获得了最佳的平均排名：平均排名为8.43，领先于对比中的两个已发表生成模型（平均排名分别为9.29和10.00）。许多生成式方法直接预测完整的扰动后基因表达向量，而我们则预测响应并将其叠加到对照细胞的基因表达向量上。这种构建方式保留了测量的对照细……（原文摘要被截断）

    arXiv:2612.12026v1 Announce Type: new  Abstract: Predicting a genetic perturbation's response is a central open problem in cell modeling. Much recent progress has come from training large generative models on extensive single-cell datasets. We examine whether such scale is necessary. We study compositional zero-shot prediction: each test perturbation is measured only in other cell lines, and the target cell line only under other perturbations, so every test pair of perturbation and cell line is unseen. Our compact model obtains the best average rank across seven evaluation metrics when placed alongside the published results of twenty-six other entries: an average rank of 8.43, ahead of the two published generative models in the comparison, at average ranks of 9.29 and 10.00. Many generative approaches predict the full post-perturbation gene expression vector. We predict the response and add it to gene expression vectors from control cells. This construction preserves measured control-p
    
[^254]: 深度强化学习中用于策略优化的期望最大化方法综述

    A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning

    [https://arxiv.org/abs/2612.11873](https://arxiv.org/abs/2612.11873)

    该综述提出“先具体化后投影”的统一框架，系统梳理并整合了深度强化学习中基于期望最大化的策略优化方法，涵盖连续控制、离线RL、大语言模型对齐、扩散模型等多个前沿领域。

    

    策略优化是强化学习（RL）中的核心问题，针对其收敛性、稳定性和样本效率，研究者们已开发出众多方法。期望最大化（EM）为策略优化提供了一个概率视角，将其视为潜变量模型中的最大似然估计问题，应用领域横跨连续控制与机器人学、离线强化学习、基于偏好的大语言模型对齐、基于可验证奖励的自我训练、世界模型中的学习，以及扩散模型与流匹配模型。在这一视角下，最优性被作为观测证据引入，策略优化则通过推断在达成未来回报的条件下哪些动作最有可能来完成。我们通过一个称之为“先具体化后投影”的框架，对深度强化学习中基于EM的策略优化方法进行了综述与统一。在标准的E步中，通过对采样数据进行重新加权来具体化一个非参数的目标策略。

    arXiv:2612.11873v1 Announce Type: cross  Abstract: Policy optimization is a central problem in reinforcement learning (RL) for which many approaches have been developed to address convergence, stability, and sample efficiency. Expectation-Maximization (EM) brings a probabilistic perspective on policy optimization, viewing it as maximum-likelihood estimation in a latent-variable model, spanning continuous control and robotics, offline RL, preference-based alignment of large language models, self-training with verifiable rewards, learning in world models, diffusion and flow-matching models. In this view, optimality is introduced as observed evidence, and policy optimization is accomplished by inferring which actions are most likely conditioned on achieving future returns. We survey and unify EM-based methods for policy optimization in deep RL through a framework that we term materialize-then-project. In the canonical E-step, a non-parametric target policy is materialized by reweighting a
    
[^255]: 从原始文本到通用依存关系的再探：基于参数高效训练的单语与多语模型对比

    From Raw Text to Universal Dependencies Revisited: Monolingual Versus Mmultilingual Models Using Parameter-Efficient Training

    [https://arxiv.org/abs/2612.10975](https://arxiv.org/abs/2612.10975)

    本文将参数高效的适配器微调与DeBERTa-v3-large结合，构建了从原始文本到通用依存关系标注的端到端流水线，在单语任务上取得强劲准确率，并探索了全自动跨语言标注的可能性。

    

    本文重新审视了从原始文本到通用依存关系（Universal Dependencies, UD）的文本处理流程，评估了结合参数高效微调（PEFT）的DeBERTa-v3-large模型。我们实现了一个端到端的处理流水线，包含自定义分词器、词性标注器、词形还原器和双仿射依存句法分析器，并通过适配器（adapter）模块加以增强。我们研究了两个核心问题：（1）DeBERTa-v3-large配合适配器在单语UD树库上的表现效果如何；（2）基于适配器的调优能否实现无条件的、全自动的语言识别与跨语言标注。与缺乏DeBERTa-v3集成的Trankit等框架以及依赖全参数微调的Udify等系统不同，我们的模块化架构在冻结的基础模型中隔离了任务特异和语言特异的表示。在UD基准测试上的实证结果表明，经过适配器调优的DeBERTa-v3-large在所有处理阶段均取得了强大的单语准确率，同时提供了高效的……

    arXiv:2612.10975v1 Announce Type: new  Abstract: This paper revisits raw text processing to Universal Dependencies (UD) by evaluating DeBERTa-v3-large combined with parameter-efficient fine-tuning (PEFT). We implement an end-to-end pipeline, featuring a custom tokenizer, POS tagger, lemmatizer, and a biaffine dependency parser-enhanced by adapter modules. We investigate two core questions: (1) how effectively DeBERTa-v3-large performs with adapters on monolingual UD treebanks, and (2) whether adapter-based tuning enables unconditioned, fully automated language identification and cross-lingual annotation. While frameworks like Trankit lack DeBERTa-v3 integration and systems like Udify rely on full parameter fine-tuning, our modular architecture isolates task- and language-specific representations within frozen base models. Empirical results on UD benchmarks show that adapter-tuned DeBERTa-v3-large yields strong monolingual accuracy across all processing stages while providing an efficie
    
[^256]: 似然并非样本质量：跨文本、图像与蛋白质领域对生成模型评分进行局部熵校正

    Likelihood Is Not Sample Quality: Correcting Generative Model Scores for Local Entropy across Text, Images, and Proteins

    [https://arxiv.org/abs/2612.07252](https://arxiv.org/abs/2612.07252)

    论文揭示似然分数会将样本质量与局部状态的熵（可及体积）混淆，并提出一种可解释为逐点自由能的熵校正似然评分，从而在图像、文本和蛋白质数据集上的多种生成模型中更可靠地选出高质量样本。

    

    生成模型的似然通常被隐含地解读为衡量样本质量的全局指标。然而，一个令人困惑的观察是：来自数据分布不同区域的同样有效的样本，其似然却往往存在系统性差异，从而破坏了似然与质量之间的对应关系。我们证明，只要数据空间中承载相当概率质量的区域具有不同的可及体积，这种现象就是普遍可以预期的。因此，原始似然将样本质量与合理状态的局部多重性混为一谈。我们从统计物理的视角来阐述这一现象，提出了一种熵校正的似然评分，该评分可自然地解释为局部的、逐点的自由能。我们证明，在能量模型、自回归模型和扩散模型中，以及在图像、文本和蛋白质数据集上，该评分都能改善高质量样本的选择；而基于似然的排序则倾向于选择位于低熵（低体积）区域的样本。

    arXiv:2612.07252v1 Announce Type: new  Abstract: Generative-model likelihood is often implicitly interpreted as a global measure of sample quality. Yet, a puzzling observation is that equally valid samples from different regions of a data distribution often have systematically different likelihoods, breaking the correspondence between likelihood and quality. We show that this is generally expected whenever data-space regions carrying comparable probability mass have different accessible volumes. Raw likelihood therefore conflates sample quality with local multiplicity of plausible states. Framing this phenomenon in a statistical physics perspective, we propose an entropy-corrected likelihood score, which is naturally interpretable as a local, pointwise free-energy. We show that this score improves the selection of high-quality samples, in energy-based, autoregressive, and diffusion models, across images, text and protein datasets, whereas likelihood-based ranking prefers samples in low
    
[^257]: Nacra：迈向大规模开源的智能体评估与强化学习环境基础设施

    Nacra: Toward Large-Scale, Open-Source Infrastructure for Agent Evaluation and RL Environments

    [https://arxiv.org/abs/2612.06559](https://arxiv.org/abs/2612.06559)

    Nacra 是一个轻量级开源控制平面，通过仅追加的哈希链式事件日志将大规模智能体评估与强化学习 rollout 生成从 GPU 推理和训练中解耦，并以统一的权限控制和人工审批机制同时服务人类操作员与 AI 编码智能体。

    

    面向模型服务（vLLM、SGLang）和分布式强化学习（verl、OpenRLHF、AReaL、slime）的开源基础设施已经迅速成熟，然而在大规模执行交互式智能体环境的那一层——包括跨异构计算与沙箱调度试验、区分基础设施故障与模型失败、任务版本管理、防止凭证泄露、以及将原始轨迹转化为可查询的训练数据——仍处于临时拼凑的状态。我们提出了 Nacra，一个轻量级的开源（Apache 2.0）控制平面，将大规模智能体评估与强化学习 rollout 生成同 GPU 推理和训练解耦。该系统由一个仅追加、哈希链式事件日志支撑的单一确定性控制平面服务持有全部运行状态，在统一的服务器强制权限和仅限人工的审批门控下，同时服务人类操作员（CLI/HTTP）和 AI 编码智能体（MCP）。Nacra 将任务放置、资格认证与奖励作弊审计进行委托分发……（摘要原文在此处截断）

    arXiv:2612.06559v1 Announce Type: new  Abstract: Open-source infrastructure for model serving (vLLM, SGLang) and distributed reinforcement learning (verl, OpenRLHF, AReaL, slime) has matured rapidly, yet the layer that executes interactive agent environments at scale - scheduling trials across heterogeneous compute and sandboxes, separating infrastructure faults from model failures, versioning tasks, preventing credential leaks, and converting raw trajectories into queryable training data - remains ad hoc. We present Nacra, a lightweight, open-source (Apache 2.0) control plane that decouples large-scale agent evaluation and RL rollout generation from GPU inference and training. A single deterministic control-plane service backed by an append-only, hash-chained event log owns all run state, serving human operators (CLI/HTTP) and AI coding agents (MCP) under uniform server-enforced permissions and human-only approval gates. Nacra delegates placement, qualification, and reward-hacking aud
    
[^258]: Penumbra：超越云筛选的OCO-2光谱XCO2物理约束反演

    Penumbra: Physics-Constrained Retrieval of XCO2 from OCO-2 Spectra Beyond the Cloud Screen

    [https://arxiv.org/abs/2611.40546](https://arxiv.org/abs/2611.40546)

    Penumbra是一种物理约束的神经反演方法，利用单一网络将OCO-2的XCO2反演扩展到被云筛选剔除的探测点，在独立测试数据上达到与运行产品相当的精度。

    

    卫星对柱平均二氧化碳浓度（XCO2）的测量可以约束碳源与碳汇。然而，NASA OCO-2的运行反演速度缓慢，并将大部分探测点因云而剔除，导致美洲地区陆地上仅有约10%的探测点获得了有效值。在此，我们提出Penumbra，一种物理约束的神经反演方法，它使用单一网络处理已接受、已标记质量以及经云筛选的探测点。Penumbra联合估计XCO2与光路分布，固定的物理层利用该光路分布来重建光谱。我们训练该网络从模拟数据中学习CO2的光谱特征，从无标签观测中学习真实云的行为，并约束相邻探测点在CO2上保持一致，同时保留对注入CO2扰动的敏感性。在开发过程中保留的独立测试年份（2021年）上，Penumbra在已接受的（探测点上）与经偏差校正的运行产品相匹配……

    arXiv:2611.40546v1 Announce Type: new  Abstract: Satellite measurements of column-averaged carbon dioxide (XCO2) constrain carbon sources and sinks. However, the operational retrieval for NASA's OCO-2 is slow and rejects most soundings as cloudy, leaving only about 10% of land soundings over the Americas with an accepted value. Here we present Penumbra, a physics-constrained neural retrieval that processes accepted, quality-flagged, and cloud-screened soundings with a single network. Penumbra estimates XCO2 jointly with a distribution of light paths that a fixed physical layer uses to reconstruct the spectrum. We train the network to learn the spectral signature of CO2 from simulations and the behavior of real clouds from unlabeled observations, constraining neighboring soundings to agree on CO2 while preserving sensitivity to an injected CO2 perturbation. On an independent test year (2021) held out during development, Penumbra matches the bias-corrected operational product on accepted
    
[^259]: 在正确的时机使用正确的求解器：摊销式纳什均衡计算

    The Right Solver at the Right Time: Amortised Nash Equilibrium Computation

    [https://arxiv.org/abs/2611.38333](https://arxiv.org/abs/2611.38333)

    该论文提出一个包含冻结行为表示、控制器感知等变初始化器和状态依赖控制器的三层摊销式纳什均衡计算框架，能够根据博弈类型和优化进程动态选择最合适的求解器，突破传统静态求解器选择的局限。

    

    高效的纳什均衡（NE）计算是多智能体学习、经济学和拍卖等应用的基础，然而当前的求解流程通常做出静态的计算选择：先初始化求解，然后应用固定的求解器，或者只为整个博弈一次性选择求解器。我们证明这种做法忽略了两个层面的结构：最合适的求解器可能因博弈而异，而且其适用性会随着优化的展开而改变。一种早期有效的方法可能随后陷入停滞、振荡或循环，而另一种方法则更适合不断演化的优化状态；此外，热启动的质量取决于其后续采用的求解器策略。我们通过一个三层框架来解决这些局限性，以实现摊销式纳什均衡计算：一个冻结的行为表示提供与求解器相关的博弈上下文，一个控制器感知的等变初始化器学习从何处开始，以及一个状态依赖的控制器来选择求解器机制。

    arXiv:2611.38333v1 Announce Type: cross  Abstract: Efficient Nash equilibrium (NE) computation underpins applications in multi-agent learning, economics, and auctions, yet current pipelines typically make a static computational choice: they initialise a solve and then apply a fixed solver, or select a solver once for the game. We show that this misses structure at two levels: the most suitable solver can vary across games, and its suitability can change as optimisation unfolds. A method that is effective early may later stagnate, oscillate or cycle, while another becomes better suited to the evolving optimisation state; moreover, the quality of a warm start depends on the solver policy that follows it. We address these limitations with a three-layer framework for amortised NE computation: a frozen behavioural representation provides solver-relevant game context, a controller-aware equivariant initialiser learns where to start, and a state-dependent controller selects the solver mechani
    
[^260]: RTAQ：面向混合专家架构的推理终止感知量化

    RTAQ: Reasoning Termination Aware Quantization for Mixture of Experts Architectures

    [https://arxiv.org/abs/2611.37751](https://arxiv.org/abs/2611.37751)

    论文发现约2比特量化的推理模型崩溃主要源于无法终止推理而非知识丢失，并提出RTAQ方法，通过识别并保护负责思考终止决策的约2%关键路由专家，显著提升低比特量化MoE推理模型的长程推理能力。

    

    极低比特训练后量化是服务大规模混合专家语言模型的关键，然而被量化到约2比特的推理模型在长程推理任务上常常崩溃。我们证明这种崩溃的一个主要根源并非知识丢失，而是无法停止推理。当一个接近2比特的推理模型发出思考结束标记（\texttt{}）时，它几乎总能完成其答案，并且对于大多数方法，此类响应的准确率仍接近全精度；剩余错误中的很大一部分（GPTQ高达47%）来自从未闭合的推理轨迹。我们将这一终止决策追溯到一小部分路由专家（约占所有路由专家的2%），这些专家在思考结束位置被持续选中，但在标准敏感度指标中却被很大程度上忽视。基于这一发现，我们提出了RTAQ（推理终止感知量化），一种……

    arXiv:2611.37751v1 Announce Type: new  Abstract: Extreme low-bit post-training quantization is key to serving large-scale mixture-of-experts (MoE) language models, yet reasoning models quantized to around two bits often collapse on long-horizon reasoning tasks. We show that a major source of this collapse is not a loss of knowledge but a failure to stop reasoning. When a near-2-bit reasoning model emits the end-of-thinking token (\texttt{}), it almost always completes its answer, and for most methods the accuracy of such responses stays close to full precision; a large share of the remaining errors (up to 47\% for GPTQ) come from reasoning traces that never close. We trace this termination decision to a small subset of routed experts (approximately 2\% of all routed experts) that are consistently selected at the end-of-thinking position but are largely overlooked by standard sensitivity metrics. Building on this finding, we propose RTAQ (Reasoning-Termination-Aware Quantization), a wei
    
[^261]: 面向不规则采样临床与可穿戴时间序列的测量触发通道记忆

    Measurement-Triggered Channel Memories for Irregularly Sampled Clinical and Wearable Time Series

    [https://arxiv.org/abs/2611.36001](https://arxiv.org/abs/2611.36001)

    提出一种将不规则采样时间序列视为测量事件序列的小型模型，通过每通道专属记忆槽（保存精确运行统计与衰减值）、通道内单位阈值比较以及随实际时间间隔驱动的共享时间状态，以仅约6.3万参数在P19脓毒症基准上取得已发表最高AUPRC（63.9）。

    

    不规则采样的多变量时间序列中，每个通道按各自的时间点被记录，而某个通道是否被测量以及何时被测量本身就携带信息。我们提出一个小型模型对这类记录进行分类，它将记录视为一系列测量事件。每个通道拥有一个专属记忆槽，仅在该通道被测量时才写入；该槽保存该通道的精确运行统计量、一个衰减的数值向量以及最后一次测量的时间。在进行任何跨通道混合之前，每个测量值先在其所属通道自身的单位下与学习到的阈值进行比较；同时，一个由衰减和旋转模式构成的共享时间状态会根据两次测量之间实际经过的时间进行传递更新。在P19脓毒症基准的五个标准数据划分上，该模型取得了63.9 ± 3.9的测试AUPRC，是该协议下已发表的最高结果（次优为62.3），AUROC为91.6 ± 2.2，与该协议下已发表的最佳值持平，而模型仅有62,681个参数。

    arXiv:2611.36001v1 Announce Type: new  Abstract: Irregularly sampled multivariate time series record each channel at its own times, and whether and when a channel is measured carries information. We classify such records with a small model that processes the record as a sequence of measurement events. Every channel owns a slot that is written only when that channel is measured; it keeps exact running statistics of the channel, a decaying value vector and the time of its last measurement. Each measurement is compared with learned thresholds in its own channel's units before any cross-channel mixing, and a shared temporal state of decaying and rotating modes is carried over the actual elapsed time between measurements. On the five standard splits of the P19 sepsis benchmark, the model reaches a test AUPRC of 63.9 +/- 3.9, the highest published under this protocol (next: 62.3), and an AUROC of 91.6 +/- 2.2, equal to the best published value under this protocol, with 62,681 parameters trai
    
[^262]: 将VAE微调锚定于其潜空间扩散先验

    Anchoring VAE Fine-Tuning to Its Latent Diffusion Prior

    [https://arxiv.org/abs/2611.31651](https://arxiv.org/abs/2611.31651)

    提出扩散先验锚定（DPA）正则化方法，在VAE微调时通过分数蒸馏将潜变量引导至预训练扩散模型能准确去噪的高密度流形，在多个模型和任务上将预测误差降低4.0%至7.5%。

    

    预训练的潜空间扩散模型是迁移学习的有效先验，应用范围涵盖从几何估计到物理模拟等多个领域。现有方法通常微调扩散主干网络，但冻结变分自编码器（VAE）的编码器以保持潜变量分布。然而，冻结的编码器可能遗漏非RGB输入中的重要细节，且仅限于三个通道。我们提出了扩散先验锚定，这是一种在VAE微调过程中应用的正则化方法，通过分数蒸馏更新将潜变量引导至预训练扩散模型能够准确去噪的高密度流形上。我们在三个图像和视频模型（FLUX 3、LTX-Video、Wan2.2）以及四项任务（单目深度估计、MRI重建、风流模拟和表面法线估计）上验证了DPA的有效性。实验表明，DPA相对于冻结VAE将预测误差降低了7.5%，相对于仅解码器微调降低了4.9%，相对于未锚定的VAE微调降低了4.0%。

    arXiv:2611.31651v1 Announce Type: cross  Abstract: Pretrained latent diffusion models are effective priors for transfer learning, from geometry estimation to physics simulation. Existing approaches fine-tune the diffusion backbone but freeze the encoder of the VAE to preserve the latent distribution. However, a frozen encoder may miss salient details in non-RGB inputs and is limited to three channels. We introduce Diffusion Prior Anchoring (DPA), a regularizer applied during VAE fine-tuning that uses a score-distillation update to steer latents toward the high-density manifold on which the pretrained diffusion model denoises accurately. We validate DPA across three image and video models (FLUX 3, LTX-Video, Wan2.2) and four tasks: monocular depth estimation, MRI reconstruction, wind-flow simulation, and surface normal estimation, where DPA lowers the prediction error by 7.5% relative to the frozen VAE, 4.9% to decoder-only fine-tuning, and 4.0% to unanchored VAE fine-tuning. Its gain g
    
[^263]: GC-MoE K3：面向潜在混合专家解码的绿色上下文角色图

    GC-MoE K3: A Green-Context Role Graph for Latent Mixture-of-Experts Decode

    [https://arxiv.org/abs/2611.30542](https://arxiv.org/abs/2611.30542)

    GC-MoE K3 将 Kimi K3 的潜在混合专家前馈解码全过程调度为跨越两个绿色上下文的单个 CUDA 图，通过五个基础角色实现路由、分发、共享专家计算与收尾工作的重叠执行，从而加速数据中心 Blackwell GPU 上的 MoE 推理。

    

    Kimi K3 将潜在路由的专家混合与全宽共享专家相结合。一次完整的前馈计算必须对专家进行评分与选择、将 token 投影到潜在空间、在专家并行秩之间交换 token、计算路由分支与共享分支，并在合并各分支之前对路由求和结果进行归一化与投影。我们提出 GC-MoE K3，这是一个数据中心级 Blackwell 实现，将整个前馈计算调度为跨越两个绿色上下文的单个 CUDA 图。五个基础角色分别承担输入投影、路由、分发、专家计算和收尾工作。当计算分区评估共享专家时，分发过程可同步填充路由输入环形缓冲区；收尾角色等待每个 token 所需的专家所有者，并将路由归约和 RMSNorm 与输出投影权重的加载重叠执行。条件角色复用通信分区来执行路由计算，并对 split-K 投影的部分结果进行归约。在 GB200 上……（原文摘要在此处截断）

    arXiv:2611.30542v1 Announce Type: cross  Abstract: Kimi K3 combines a latent routed mixture of experts with full-width shared experts. A complete feed-forward evaluation must score and select experts, project tokens into the latent space, exchange tokens across expert-parallel ranks, compute the routed and shared branches, and normalize and project the routed sum before joining the branches. We present GC-MoE K3, a datacenter Blackwell implementation that schedules this entire evaluation as a CUDA Graph across two Green Contexts. Five base roles split input projection, routing, dispatch, expert computation, and finalization. Dispatch can fill the routed input ring while the compute partition evaluates shared experts. Finalize waits for the expert owners needed by each token and overlaps routed reduction and RMSNorm with loading the output projection weights. Conditional roles reuse the communication partition for routed computation and reduce split-$K$ projection partials. On GB200 at 
    
[^264]: tanh 网络的满秩与稳定采样

    Full Rank and Stable Sampling of $\tanh$ Networks

    [https://arxiv.org/abs/2611.25867](https://arxiv.org/abs/2611.25867)

    本文刻画了 tanh 网络中实现映射微分为满秩的参数集（与正则参数一致），并证明几乎任意 2P+1 个采样点即可保证一致范数 Lipschitz 稳定采样、参数可识别性（允许隐藏神经元置换与符号变化），以及投影梯度下降与投影 Gauss–Newton 方法的局部收敛。

    

    我们研究具有固定架构、含 $P$ 个参数的前馈 $\tanh$ 网络从有限个点采样值中的恢复问题。首先，我们刻画了实现映射的微分具有满秩的参数集合，并证明该集合与 Vlačić 和 Bölcskei (2021) 意义下的正则参数相重合。其次，我们利用这一刻画证明：几乎任意一组 $2P+1$ 个采样点都能在该参数集的紧子集上产生一致范数意义下的 Lipschitz 稳定性。第三，我们证明对于精确观测，投影梯度下降法和投影 Gauss–Newton 法从足够接近的可行初始点出发可局部收敛。同样的采样值还能确定任意参数下所实现的函数，并在允许隐藏神经元的置换与符号变化的前提下识别出被刻画参数集中的参数。最后，我们针对实解析（函数）开发了一个一般性框架。

    arXiv:2611.25867v1 Announce Type: cross  Abstract: We study the recovery of feedforward $\tanh$ networks of fixed architecture with $P$ parameters from finitely many point evaluations. First, we characterize the set of parameters where the differential of the realization map has full rank and show that it coincides with the regular parameters in the sense of Vla{\v{c}}i{\'c} and B{\"o}lcskei (2021). Second, we make use of this characterization to prove that almost every tuple of $2P+1$ sampling points yields uniform-norm Lipschitz stability on compact subsets of this parameter set. Third, we prove that for exact observations, projected gradient descent and projected Gauss--Newton converge locally from sufficiently close feasible initial guesses. The same evaluations also determine the realized function for arbitrary parameters and identify parameters in the characterized set up to permutations and sign changes of hidden neurons. Finally, we develop a general framework for real-analytic
    
[^265]: Heave-Ho：去中心化的长时程多人形机器人协作

    Heave-Ho: Decentralized Long-Horizon Multi-Humanoid Collaboration

    [https://arxiv.org/abs/2611.22275](https://arxiv.org/abs/2611.22275)

    该论文提出Heave-Ho去中心化框架，通过多智能体后训练实现物理耦合的人形机器人协调控制，结合视觉-语言规划器与基于语音的领导者-跟随者机制，在无需网络通信的情况下实现最多十台（含异构）人形机器人的长时程协作移动操作。

    

    协作有望将人形机器人的能力扩展到超越单个机器人所能达到的水平。然而，实现这一潜力需要协调的全身交互、连贯的长时程规划以及机器人之间的精确同步。我们提出了Heave-Ho，一个面向长时程协作式多人形机器人移动操作的去中心化框架。在低层，我们开发了一个多智能体后训练框架，将人形机器人基础追踪模型适配到人形机器人之间物理耦合的交互中，仅凭局部观测即可实现协调的去中心化控制。在高层，我们训练了一个视觉-语言规划器，并设计了一种基于语音的领导者-跟随者协调机制，从而在无需网络通信的情况下同步去中心化执行。我们的系统通过两台相同的人形机器人进行训练，可扩展至最多十台机器人的团队，并且无需重新训练即可泛化到异构团队。

    arXiv:2611.22275v1 Announce Type: cross  Abstract: Collaboration promises to extend humanoid capabilities beyond what individual robots can achieve. However, realizing this potential requires coordinated whole-body interactions, coherent long-horizon planning, and precise synchronization across robots. We introduce Heave-Ho, a decentralized framework for long-horizon collaborative multi-humanoid loco-manipulation. At the low level, we develop a multi-agent post-training framework that adapts a humanoid foundation tracking model to physically coupled interactions between humanoids, enabling coordinated decentralized control from local observations alone. At the high level, we train a vision-language planner and design a speech-based leader-follower coordination mechanism to synchronize decentralized execution without network communication. Trained with two identical humanoids, our system scales to teams of up to ten robots and generalizes to heterogeneous teams without retraining. To be
    
[^266]: 谱地标点：地标核平移与核算子主特征函数的对齐

    Spectral Landmarks: Alignment of Landmark Kernel Translates with the Leading Eigenfunctions of a Kernel Operator

    [https://arxiv.org/abs/2611.20336](https://arxiv.org/abs/2611.20336)

    该论文提出一种基于 Hilbert-Schmidt 算子偏差的谱对齐准则来选择地标点，使核平移空间逼近正定核的主特征子空间，并证明最优地标配置是特征函数采样矩阵为缩放等距映射的均匀分布点集，且在齐性空间上等价于最小等权求积规则。

    

    我们研究选择 $m$ 个地标点的问题，使得核平移的张成空间尽可能接近正定核的主 $s$ 维特征子空间。自然的度量是投影到这两个子空间上的再生核希尔伯特空间（RKHS）投影子之间的 Hilbert-Schmidt 算子偏差。我们给出了以截断 Mercer 核表示的谱对齐函数的闭式表达式，并通过一个双侧夹逼界将其与经典的积分幂函数（Nyström 迹误差）联系起来。通过在地标坐标上进行梯度下降来最小化该函数，所产生的地标集是均匀间隔分布的。理论结果表明，最优配置是那些特征函数采样矩阵为缩放等距映射的配置。在齐性空间上，这些配置恰好是主特征函数乘积的最小等权求积规则，并且对于每个 $m \ge s$，它们是……

    arXiv:2611.20336v1 Announce Type: cross  Abstract: We study the problem of choosing $m$ landmark points so that the span of the kernel translates is as close as possible to the leading $s$-dimensional eigenspace of a positive-definite kernel. The natural measure is the Hilbert-Schmidt operator discrepancy between the reproducing-kernel-Hilbert-space (RKHS) projectors onto the two subspaces. We give a closed form spectral alignment function in terms of the truncated Mercer kernel and relate it to the classical integrated power function (Nystr\"om trace error) through a two-sided sandwich bound. Minimizing the function by gradient descent on the landmark coordinates produces landmark sets that are evenly spaced. Theoretical results show that optimal configurations are those whose eigenfunction sampling matrix is a scaled isometry. On homogeneous spaces these are exactly the minimal equal-weight cubature rules for products of leading eigenfunctions, and for every $m\ge s$ they are the con
    
[^267]: 整流循环Transformer

    Rectified Looped Transformer

    [https://arxiv.org/abs/2611.16265](https://arxiv.org/abs/2611.16265)

    提出整流循环Transformer（RLT），通过受流模型启发的插值调度重新设计循环间反馈，在理论上保证隐藏状态幅度有界并降低扰动放大，从而提升参数高效的语言建模能力。

    

    循环Transformer通过重复应用共享模块来增加有效深度，为语言建模提供了一种参数高效的方法。然而，大多数现有工作直接将每个循环的输出作为下一个循环的输入，这会随着递归加深而导致隐藏状态规模增长和扰动放大。我们提出整流循环Transformer（RLT），该模型受基于流的建模启发，使用插值调度重新设计了循环之间的反馈机制。在每个循环中，RLT通过在当前状态与其预测之间进行线性插值来构造下一个输入。这种插值将状态变化分布到各个循环中，促使从初始输入到最终输出的轨迹更加平滑。理论分析证明，在适当的假设下，RLT能使状态幅度在各个循环中保持一致有界，并降低最坏情况下的扰动放大。我们在语言建模语料库上对RLT进行了评估。

    arXiv:2611.16265v1 Announce Type: cross  Abstract: Looped Transformers increase effective depth by repeatedly applying a shared block, offering a parameter-efficient approach to language modeling. However, most existing works directly reuse each loop's output as the next's input, which can lead to hidden-state scale growth and perturbation amplification as recurrence deepens. We propose Rectified Looped Transformer (RLT), which redesigns feedback between loops using an interpolation schedule inspired by flow-based modeling. At each loop, RLT forms the next input by linearly interpolating between the current state and its prediction. Such interpolation distributes state changes across loops, encouraging a smoother trajectory from the initial input to the final output. Theoretical analysis proves that, under appropriate assumptions, RLT keeps state magnitudes uniformly bounded across loops and reduces the worst-case perturbation amplification. We evaluate RLT on language modeling corpora
    
[^268]: sEMG基础模型能否提升跨受试者泛化能力？

    Do sEMG Foundation Models Improve Cross-Subject Generalisation?

    [https://arxiv.org/abs/2611.08199](https://arxiv.org/abs/2611.08199)

    本研究通过系统评估发现，sEMG基础模型的预训练优势仅在会话内评估中显著，在跨受试者泛化场景下基本消失，且在小规模受试者数据集上经典机器学习基线可匹敌甚至超越基础模型。

    

    表面肌电信号基础模型旨在学习跨多样受试者和记录条件的通用表示，以提升各种下游任务的性能。然而，现有评估难以辨别仅靠预训练是否足以克服跨受试者过拟合问题——这正是使sEMG机器学习如此具有挑战性的关键。我们对三个sEMG基础模型在三个手势分类数据集上进行了系统评估，采用会话内和跨受试者两种数据划分方式，并使用三种微调策略来隔离预训练本身的贡献。我们发现，当训练和测试样本来自同一记录会话时，预训练确实能提升性能，但在跨受试者评估下这种优势基本消失。在受试者数量较少的数据集中，预训练几乎无益，经典机器学习基线可匹敌甚至超越基础模型的性能。

    arXiv:2611.08199v1 Announce Type: new  Abstract: sEMG Foundation Models aim to learn general purpose representations over diverse subjects and recording conditions that boost performance on a variety of downstream tasks. However, existing evaluations make it difficult to discern whether pretraining alone is sufficient to combat the cross-subject overfitting which makes machine learning on sEMG so challenging. We conduct a systematic evaluation of three sEMG foundation models across three gesture classification datasets under both intra-session and inter-subject splits, using three fine-tuning strategies designed to isolate the contribution of pretraining. We find that pretraining boosts performance when train and test samples are drawn from the same recording session, but this benefit largely disappears under inter-subject evaluation. In low subject count datasets, pretraining provides little to no benefit and classical ML baselines match or exceed foundation model performance.
    
[^269]: 语言模型知道哪些约束属于同一组吗？

    Do Language Models Know Which Constraints Belong Together?

    [https://arxiv.org/abs/2611.05726](https://arxiv.org/abs/2611.05726)

    该论文证明，在 Dantzig-Wolfe 重构中寻找只有组合起来才能改进边界的约束族隐藏组合需要 k^w 次评估，而一个遗漏 e 个成员的分组预测可将成本降至 Θ(k^e)，因此预测节省的评估次数直接度量了预测器（如语言模型）对约束分组知识的掌握程度。

    

    Dantzig-Wolfe 重构通过将选定的一组约束族凸化来加强混合整数规划的线性松弛，而每个候选选择都需要付出一次列生成的运行代价。当各约束族只有组合在一起才能改进边界时，这一选择变得困难，因为每次只添加一个约束族的搜索会在线性松弛处停滞。批量生产、网络设计和设施选址中的经典不等式正建立在这类零边际组之上。我们证明，当每次评估最多凸化 k 个约束族中的 s 个时，任何仅观察边界值的方法都需要量级为 k^w 的覆盖次数评估，才能找到包含 w 个约束族的隐藏组合，且该结论在实际的 Dantzig-Wolfe 松弛上同样成立。一个遗漏 e 个成员的预测可通过一次无需知晓 e 的分阶段搜索，将成本降至 Θ(k^e)，因此预测所节省的评估次数直接度量了预测器所掌握的知识。我们研究了两种预测来源……

    arXiv:2611.05726v1 Announce Type: cross  Abstract: Dantzig-Wolfe reformulation strengthens the linear relaxation of a mixed-integer program by convexifying a chosen set of constraint families, and every candidate costs a column generation run. The choice is hard when families strengthen the bound only together, because a search that adds one family at a time then stops at the linear relaxation. The classical inequalities of lot sizing, network design and facility location rest on such zero-marginal groups. We prove that when each evaluation convexifies at most $s$ of $k$ families, any method that observes only bounds needs a covering number of evaluations, of order $k^w$, to find a hidden group of $w$ families, also on actual Dantzig-Wolfe relaxations. A prediction that misses $e$ members reduces the cost to $\Theta(k^e)$, through one staged search that does not need to know $e$, so the evaluations a prediction saves measure what the predictor knows. We study two sources of predictions
    
[^270]: GC-MoE：通过不相交执行分区实现专家并行令牌分发与FP8/FP4分组GEMM的重叠执行

    GC-MoE: Overlapping Expert-Parallel Token Dispatch with FP8/FP4 Grouped GEMM via Disjoint Execution Partitions

    [https://arxiv.org/abs/2611.04222](https://arxiv.org/abs/2611.04222)

    GC-MoE通过将专家并行的令牌分发与FP8/FP4分组GEMM计算分配到不相交的执行分区来实现重叠执行，在八rank评估中相比Mega MoE在所有36个测量的解码配置下均降低了MoE层延迟。

    

    专家并行的混合专家层将令牌分发到其选定的专家，计算两个分组矩阵乘法，并将加权结果返回给源rank。在分阶段解码路径中，DeepEP将按专家分组的行返回给DeepGEMM，之后再合并结果。Mega MoE则将就绪的块流式传输给专家计算，将SwiGLU和路由加权融合到第一个投影中，并从第二个投影分散加权的部分结果。GC-MoE保留了这些交接机制，同时将分发和专家计算分配到不相交的执行分区。每专家计数发布机制对分发元数据进行排序，交替的接收计数存储库在重放时保护数据重用。一旦本地分发和专家计算完成，终结器会检查为每个令牌所选所有者的完成标签。在八个rank的评估中，GC-MoE相对于Mega MoE在所有36个测量的解码配置下均降低了层延迟。

    arXiv:2611.04222v2 Announce Type: replace-cross  Abstract: An expert-parallel mixture-of-experts (MoE) layer dispatches tokens to their selected experts, evaluates two grouped matrix multiplications and returns the weighted results to the source ranks. In a staged decode path, DeepEP returns expert-grouped rows to DeepGEMM and later combines the results. Mega MoE instead streams ready blocks to the expert computation, fuses SwiGLU and route weighting into the first projection and scatters the weighted partials from the second. GC-MoE retains those handoffs while assigning dispatch and expert computation to disjoint execution partitions. Per-expert count publication orders dispatch metadata, and alternating receive-count banks protect reuse across replays. Once local dispatch and expert computation finish, the finalizer checks completion tags from the owners selected for each token. In an eight-rank evaluation, GC-MoE reduces layer latency relative to Mega MoE at all 36 measured decode 
    
[^271]: 小型编码智能体如何使用代码图与嵌入？

    How Do Small Coding Agents Use Code Graphs and Embeddings?

    [https://arxiv.org/abs/2610.33958](https://arxiv.org/abs/2610.33958)

    研究发现，代码图与嵌入搜索等结构化工具对小型编码智能体的帮助最大——在 1.7B-4B 参数规模可带来 17-21 个百分点的定位准确率提升，但收益随模型规模增大而递减，从而修正了“工具可以补足模型对仓库结构理解”的普遍假设。

    

    编码智能体被赋予嵌入搜索和代码图工具，其前提假设是：仓库的结构信息是模型本身所缺乏、需要由工具来提供的。我们在 SWE-bench Verified 上使用小型开源权重模型检验这一前提，并依据一项配套论文所定义和验证的确定性跳数深度（即从议题中提及的代码到黄金补丁所修改代码之间的最短代码图路径）对任务进行分层。首先，我们在深度均衡的 160 个任务子集以及全部 500 个任务上，对定位智能体的工具集进行消融实验（仅 grep；+嵌入搜索；+图工具；全部），共涉及十个模型（六个规模从 0.6B 到 32B 的 Qwen3，每个规模五种解码方式，一个 FP8 对照，以及三个 Gemma 4 规模；共计 7.9 万个回合）。结构化工具使 Qwen3-8B 和 Gemma 4 E4B 的仅 grep 准确率翻倍；其增益在 1.7B-4B 规模达到 17-21 个百分点的峰值，而在 32B 时降至 4-5 个百分点（参数量每翻倍，几率比为 0.77-0.82）。从 8B 起，该增益中约有一半来自 t……（原文摘要在此处截断）

    arXiv:2610.33958v1 Announce Type: cross  Abstract: Coding agents are given embedding search and code-graph tools on the premise that a repository's structure is something the model lacks and the tool supplies. We test that premise on SWE-bench Verified with small open-weight models, stratifying tasks by a deterministic hop depth (the shortest code-graph path from code the issue mentions to code the gold patch changes) that a companion paper defines and validates. First, we ablate a localization agent's tool set (grep only; +embedding search; +graph tools; all) on a depth-balanced 160-task split and on all 500 tasks for ten models (six Qwen3 sizes from 0.6B to 32B with five decodings each, an FP8 control, three Gemma 4 sizes; 79k episodes). Structured tools double grep-only accuracy for Qwen3-8B and Gemma 4 E4B; their gain peaks at 17-21 points at 1.7-4B and falls to 4-5 points at 32B (odds ratio 0.77-0.82 per doubling of parameters). From 8B up, about half of that gain is the form of t
    
[^272]: 单层Transformer可通过思维链可证明地学习上下文K近邻预测

    One-Layer Transformers Provably Learn In-Context K-Nearest Neighbor Prediction with Chain-of-Thought

    [https://arxiv.org/abs/2610.16798](https://arxiv.org/abs/2610.16798)

    本文从理论上证明单层Transformer可通过思维链训练可证明地学会上下文中的K近邻预测，突破了softmax注意力难以直接关注多个近邻的固有局限。

    

    思维链（Chain-of-Thought, CoT）使Transformer能够通过生成中间推理步骤来解决复杂的推理任务。尽管在实证上取得了巨大成功，但这种推理能力在训练过程中如何涌现的机制仍知之甚少，特别是从理论角度来看。在这项工作中，我们在一个风格化但完全可分析的设置中研究这一问题：基于单层Transformer的上下文内K近邻（K-NN）预测。先前的工作（Li et al., 2024a）已经证明，单层Transformer可以在不使用思维链的情况下被训练来执行1近邻预测，其方式是让softmax注意力关注上下文中最近的邻居。然而，这一关于1近邻的结果无法扩展到K>1的K近邻预测，因为softmax注意力天然不适合同时关注第2至第K近的邻居。我们首先给出了一个严格的否定性结果，表明这一局限性已经出现（摘要在此处截断）。

    arXiv:2610.16798v1 Announce Type: cross  Abstract: Chain-of-Thought (CoT) enables transformers to solve complex reasoning tasks by generating intermediate reasoning steps. Despite strong empirical success, the mechanisms by which such reasoning abilities emerge during training remain poorly understood, particularly from a theoretical perspective. In this work, we study this question in a stylized yet fully analyzable setting: in-context $\mathrm{K}$-nearest-neighbor ($\mathrm{K}$-NN) prediction with a one-layer transformer. Earlier work has demonstrated that one-layer transformers can be trained to perform $1$-NN without CoT (Li et al., 2024a) by having the softmax attention attend to the nearest neighbor in context. However, this result on $1$-NN cannot be extended to $\mathrm{K}$-NN for $K>1$, as softmax attention is much less naturally suited to attending to the 2nd through $K$-th nearest neighbors. We first give a rigorous negative result showing that this limitation already appear
    
[^273]: KALEIDO：通过门控折叠几何实现视觉模型在时间序列预测中的输入空间适配

    KALEIDO: Input-Space Adaptation of a Vision Model for Time-Series Forecasting Through Gated Fold Geometries

    [https://arxiv.org/abs/2610.04786](https://arxiv.org/abs/2610.04786)

    KALEIDO通过检测序列周期并以多种折叠几何方式渲染序列，结合仅在验证集上拟合的逐位置门控融合图像修复结果，仅训练0.05%的参数就使视觉模型的时间序列预测在LTSF上相比零样本基线降低了13%的MSE

    

    时间序列基础模型依赖大规模时间语料库来获得零样本预测能力；而视觉模型无需这些，因为自然图像隐式嵌入了预测器必须建模的模式，并且在ImageNet上预训练的掩码自编码器可以通过对序列渲染图像进行图像修复（inpainting）来预测序列。然而，渲染出的序列并非自然图像，弥合这一差距需要时间感知的适配。我们证明渲染几何——即序列如何被折叠和绘制——是一个可控、可混合的适配维度。Kaleido检测序列的主导周期，渲染一组由规则生成的折叠几何，将图像修复结果与仅在验证集上拟合的凸逐位置门控相结合，并以固定的比例将结果与零样本输出融合，除基线已发表的设置外无需任何针对数据集的超参数。仅训练LayerNorm（0.05%的参数），Kaleido在LTSF上将MSE相比已发表的零样本基线降低了13%，在冻结状态下降低了6.6%

    arXiv:2610.04786v2 Announce Type: replace  Abstract: Time-series foundation models buy zero-shot forecasting with large temporal corpora; a vision model needs none, since a natural image implicitly embeds the patterns a forecaster must model, and an ImageNet-pretrained masked autoencoder forecasts a series by inpainting a rendering of it. A rendered series is not a natural image, however, and closing that gap takes temporal-aware adaptation. We show that the rendering geometry - how the series is folded and drawn - is a controllable, mixable axis for it. Kaleido detects the dominant periods, renders a rule-generated set of fold geometries, combines the inpaintings with a convex per-position gate fit on validation only, and fuses the result with the zero-shot output at one fixed share, with no per-dataset hyperparameter beyond the baseline's published settings. Training only LayerNorm (0.05%), Kaleido lowers MSE by 13% against the published zero-shot baseline on LTSF and, frozen, by 6.6
    
[^274]: Trident：为 PyTorch Triton 工作负载统一守卫分发与主机执行

    Trident: Unifying Guarded Dispatch and Host Execution for PyTorch Triton Workloads

    [https://arxiv.org/abs/2609.37241](https://arxiv.org/abs/2609.37241)

    Trident 通过引入特化缓存模块（SCM），将守卫分发、参数与环境准备以及主机执行统一编译为单个可执行模块，从而消除了 PyTorch 中 Triton 内核在特化缓存命中路径上的反复主机侧开销。

    

    用户编写的 Triton 内核使 PyTorch 能够进行高性能 GPU 计算，但其端到端延迟可能仍由主机侧的编排调度所主导，尤其是当设备执行时间较短时。尽管 torch.compile 可以为捕获的计算图生成原生主机包装器，但每次调用在到达包装器之前，仍需经过运行时管理的特化查找、守卫评估和准备工作。我们提出 Trident，一个编译器后端，它从特化缓存命中路径中消除了这种反复出现的开销。Trident 引入了特化缓存模块（Specialization Cache Module, SCM），它将多个特化的守卫式特化选择、参数与执行环境准备以及主机执行统一编译为单个可执行模块。一次调用只需进入 SCM 一次：当某个特化匹配时，执行便停留在编译后的代码中，仅当需要编译新的特化时才返回 Python。该系统构建于 Torch——（原文摘要至此截断）

    arXiv:2609.37241v1 Announce Type: new  Abstract: User-written Triton kernels enable high-performance GPU computation within PyTorch, but their end-to-end latency can remain dominated by host-side orchestration, especially when device execution is short. Although torch.compile can generate native host wrappers for captured graphs, each invocation still passes through runtime-managed specialization lookup, guard evaluation, and preparation before reaching the wrapper. We present Trident, a compiler backend that removes this recurring overhead from the specialization cache-hit path. Trident introduces the Specialization Cache Module (SCM), which compiles guarded specialization selection, argument and execution-environment preparation, and host execution for multiple specializations into a single executable module. An invocation enters the SCM once, remains in compiled code when a specialization matches, and returns to Python only when a new specialization must be compiled. Built on Torch-
    
[^275]: Kafila：在可信的异构商用机器集合上服务大型语言模型

    Kafila: Serving Large Language Models on a Trusted Set of Heterogeneous Commodity Machines

    [https://arxiv.org/abs/2609.34045](https://arxiv.org/abs/2609.34045)

    Kafila提出了一种面向可信异构设备集合的大模型推理系统，通过可在NAT后免配置组建流水线的会话协议，以及基于网络实测自动决定模型划分与推测解码策略的规划器，来最大化端用户吞吐量。

    

    拥有数百亿参数的大型语言模型超出了单台消费级机器的内存容量，但通常可以容纳在一小组用户所拥有的机器的合并内存之中。现有的去中心化推理系统将模型的每个部分复制到开放集群的众多节点上，并绕过慢速节点路由请求。而受限于可信机器的小组缺乏这种冗余：其最慢的设备限制了流水线吞吐量，且参与设备的集合与模型的划分必须在服务开始前就固定下来。为解决这一问题，我们提出了Kafila，它包含一个会话协议，能够在无需路由器配置的情况下从网络地址转换（NAT）服务之后组建流水线；还包含一个规划器，用于决定哪些计算机/服务器参与其中。该规划器根据实测的网络状况决定模型如何划分以及推测解码应使用哪个起草模型，其目标是最大化最终用户的吞吐量。

    arXiv:2609.34045v2 Announce Type: replace-cross  Abstract: Large language models with tens of billions of parameters exceed the memory of a single consumer machine, but often fit in the combined memory of the machines that a small group of users owns. Existing decentralized inference systems replicate each part of the model across many peers of an open swarm and route requests around slow peers. A group restricted to trusted machines lacks this redundancy. Its slowest device bounds pipeline throughput, and the set of participating devices and the division of the model must be fixed before serving begins. To tackle this, we propose Kafila which includes a session protocol that forms a pipeline from behind network address translation services without router configuration, and a planner that decides which computers/servers take part. It decides how the model is divided and which drafter to use for speculative decoding, from the measured network. Its goal is to maximize the end-user throug
    
[^276]: CalibHyper：面向小样本分子性质预测的机会校正关系超图

    CalibHyper: Chance-Corrected Relational Hypergraphs for Few-Shot Molecular Property Prediction

    [https://arxiv.org/abs/2609.33342](https://arxiv.org/abs/2609.33342)

    CalibHyper提出了一种基于联合标签分布的机会校正关系超图方法，通过估计性质间依赖的残差来自适应选择辅助性质并确定超边消息的符号与权重，从而在1-shot和10-shot设置下显著提升小样本分子性质预测的性能。

    

    分子性质预测对药物开发和材料发现至关重要，但实验成本高昂且标注数据稀缺。上下文感知方法利用辅助实验标签来支持小样本预测，近期的工作则通过标签一致性来监督性质之间的关系。然而，标签一致性对类别边缘分布敏感，并不能直接刻画性质之间的依赖关系。我们提出CalibHyper，一种基于联合标签分布的机会校正关系超图方法。CalibHyper从有序的四态标签分布中减去一个独立性基线，并根据联合观测的数量对残差进行收缩。一个交换等变的关系头用于估计这些残差，残差为每个分子选择辅助性质，并设定其超边消息的符号和权重。在来自五个基准的十三个数据集上，在1-shot和10-shot两种设置下，CalibHyper（摘要原文在此处被截断）

    arXiv:2609.33342v2 Announce Type: replace-cross  Abstract: Molecular property prediction is central to drug development and materials discovery, but experiments are costly and labeled data are scarce. Context-aware methods use auxiliary assay labels to support few-shot prediction, and recent work supervises property relations with label agreement. However, label agreement is sensitive to class marginals and does not directly capture dependence between properties. We propose CalibHyper, a chance-corrected relational hypergraph method based on the joint label distribution. CalibHyper subtracts an independence baseline from the ordered four-state label distribution and shrinks the residual according to the number of joint observations. A swap-equivariant relation head estimates these residuals, which choose the auxiliary properties for each molecule and set the sign and weight of their hyperedge messages. On thirteen datasets from five benchmarks, in both 1-shot and 10-shot settings, Cali
    
[^277]: 开放词汇域遗忘

    Open Vocabulary Domain Unlearning

    [https://arxiv.org/abs/2609.31356](https://arxiv.org/abs/2609.31356)

    该论文指出现有近似域遗忘方法因封闭词汇假设仅对已见类别过拟合而无法真正擦除域信息，进而提出类别无关的开放词汇域遗忘协议，要求模型对未见类别也无法识别目标风格域。

    

    视觉-语言模型（VLMs）展现出卓越的零样本泛化能力，然而它们常常编码了不需要的甚至有害的风格域，例如医学AI中理想化的教科书式图表，或自动驾驶中的卡通风格车辆。近似域遗忘（Approximate Domain Unlearning, ADU）旨在选择性地擦除模型对目标视觉域的识别能力，同时保持模型在其余域上的准确性。然而，现有ADU方法基于一个有缺陷的封闭词汇假设：它们仅在遗忘微调阶段见过的特定对象类别上评估遗忘效果。因此，这些方法并没有真正遗忘域本身；它们只是对已见的类别-域对产生了过拟合，导致该域对于未见类别依然容易被识别，从而给人造成一种虚假的“已移除”假象。我们认为，真正的域擦除必须是类别无关的。为解决这一问题，我们形式化了开放词汇域遗忘，这是一个严格的协议，要求……（原文摘要至此截断）

    arXiv:2609.31356v1 Announce Type: cross  Abstract: Vision-Language Models (VLMs) exhibit remarkable zero-shot generalization, yet they often encode unwanted or hazardous stylistic domains such as idealized textbook diagrams in medical AI or cartoon vehicles in autonomous driving. Approximate Domain Unlearning (ADU) aims to selectively erase a model's recognition of a target visual domain while preserving accuracy on the remaining domains. However, existing ADU methods operate under a flawed closed-vocabulary assumption: they evaluate unlearning solely on the specific object classes seen during the unlearning fine-tuning phase. Consequently, these methods do not unlearn the domain itself; they merely overfit to seen class-domain pairs, leaving the domain easily recognizable for unseen classes and providing a false sense of removal. We argue that true domain erasure must be class-agnostic. To address this, we formalize Open-Vocabulary Domain Unlearning (OVDU), a rigorous protocol that ma
    
[^278]: LipSSM：通过连续SSM层间的度量迁移实现结构上Lipschitz有界的级联状态空间模型

    LipSSM: Structurally Lipschitz-Bounded Cascaded State-Space Model via Metric Transfer between Consecutive SSM Layers

    [https://arxiv.org/abs/2609.30973](https://arxiv.org/abs/2609.30973)

    本文提出LipSSM，通过在相邻状态空间模型（SSM）层之间进行度量迁移，将LipKernel的跨层信息传递思想扩展到级联状态空间模型，相比传统逐层构造方法获得更紧凑的整体Lipschitz界，从而在保证鲁棒性的同时提升模型的表达能力。

    

    Lipschitz连续性是设计可证明鲁棒的深度神经网络（DNN）的基本原则，其中调整量化网络鲁棒性的Lipschitz常数具有重要的理论意义。强制Lipschitz连续性的标准方法要求DNN的每一层都满足Lipschitz连续性，从而保证整体的Lipschitz连续性。然而，这种逐层方法通常会导致对整体Lipschitz常数的宽松估计，从而施加过于保守的限制，这限制了DNN的表达能力，并在规定的鲁棒性水平下降低了经验性能。为了克服这种宽松估计问题，最近提出的LipKernel通过跨层传递信息，得到了比传统逐层构造更紧凑的整体Lipschitz界。在本文中，我们将这一概念扩展到级联状态空间模型（SSM），以构造Lipschitz有界的结构（摘要在此处截断）。

    arXiv:2609.30973v1 Announce Type: new  Abstract: Lipschitz continuity is a fundamental principle in the design of certifiably robust deep neural networks (DNNs), wherein adjusting the Lipschitz constant, which quantifies network robustness, is of central theoretical importance. A standard approach to enforcing Lipschitz continuity requires each layer of a DNN to be Lipschitz continuous, thereby guaranteeing overall Lipschitz continuity. However, this layer-wise approach typically imposes overly conservative restrictions by producing a loose estimate of the overall Lipschitz constant, which limits the expressive capacity of the DNN and degrades empirical performance at a prescribed level of robustness. To overcome this loose estimation, the recently proposed LipKernel transfers information across layers to yield a much tighter overall Lipschitz bound than conventional layer-wise construction. In this paper, we extend this concept to cascaded state-space models (SSMs) to construct Lipsch
    
[^279]: 基于自组织的在线任务适应

    Online Task Adaptation via Self-Organisation

    [https://arxiv.org/abs/2609.29281](https://arxiv.org/abs/2609.29281)

    本文提出一种基于神经细胞自动机的元学习自组织方法，通过局部记忆更新和delta规则，在适应阶段完全无需梯度即可实现在线任务适应。

    

    神经网络通常通过计算梯度并更新模型参数来进行适应。我们研究任务特定的适应是否可以转而由一种元学习的自组织过程产生，该过程在适应阶段完全不需要梯度。我们用神经细胞自动机（Neural Cellular Automaton）来实现这一想法，其中局部相互作用的循环单元同时维持一个循环状态和一个快速联想记忆。在元训练期间，使用反向传播来学习循环动力学以及记忆的读写方式。训练完成后，慢速模型参数保持固定，在线适应仅通过由局部预测误差和delta规则驱动的逐单元记忆更新来进行。我们评估了所学习到的机制是否能够适应语义上不同的留出分类任务。对支持数据的一次遍历即可在留出性能上带来显著提升，而无需梯度计算。

    arXiv:2609.29281v1 Announce Type: new  Abstract: Neural networks are typically adapted by computing gradients and updating model parameters. We investigate whether task-specific adaptation can instead emerge from a meta-learned self-organising process that requires no gradients at adaptation time. We instantiate this idea with a Neural Cellular Automaton in which locally interacting recurrent cells maintain both a recurrent state and a fast associative memory. During meta-training, backpropagation is used to learn the recurrent dynamics together with how the memory is read and written. Once training is complete, the slow model parameters remain fixed, and online adaptation occurs only through cellwise memory updates driven by local prediction errors and a delta rule.   We evaluate whether the learned mechanism can adapt to semantically distinct held-out classification tasks. A single pass over the support data produces substantial improvements in held-out performance without gradient c
    
[^280]: 具有时序逻辑规范的高效贝叶斯自适应强化学习

    Efficient Bayes-Adaptive Reinforcement Learning with Temporal Logic Specifications

    [https://arxiv.org/abs/2609.20954](https://arxiv.org/abs/2609.20954)

    该论文提出一种将LTL任务的LDBA表示与环境的BAMDP表示同步的端到端模型强化学习算法，并结合BAMCP实现近似贝叶斯最优策略合成，在属性满足性和样本效率上优于传统非贝叶斯方法。

    

    我们提出了一种新颖的端到端基于模型的强化学习（RL）算法，用于在未知环境中根据给定的线性时序逻辑（LTL）规范（例如安全性或可达性）进行高效的策略合成。为此，LTL任务的极限确定性Büchi自动机（LDBA）表示与环境贝叶斯自适应马尔可夫决策过程（BAMDP）表示进行同步，这使我们能够利用通过贝叶斯强化学习实现的增强的探索-利用权衡，而非传统的非贝叶斯方法。我们进一步提出了一种新颖的贝叶斯自适应蒙特卡洛规划（BAMCP）算法，以便在同步的BAMDP结构中进行近似贝叶斯最优策略合成。一系列有限时域和无限时域任务实验表明，与传统方法相比，我们的方法在属性满足性和样本效率方面均表现出有效性。

    arXiv:2609.20954v1 Announce Type: new  Abstract: We present a novel end-to-end model-based Reinforcement Learning (RL) algorithm for efficient policy synthesis under given Linear Temporal Logic (LTL) specifications (e.g., safety or reachability) in unknown environments. To do so, a Limit-Deterministic B{\"u}chi Automaton (LDBA) representation of the LTL task is synchronised with a Bayes-Adaptive Markov Decision Process (BAMDP) representation of the environment, which allows us to leverage an enhanced exploration-exploitation trade-off that is achieved via Bayesian RL, as opposed to traditional non-Bayesian approaches. We further propose a novel Bayes-Adaptive Monte-Carlo Planning (BAMCP) algorithm to allow for approximate Bayes-optimal strategy synthesis in the synchronised BAMDP construct. A range of finite- and infinite-horizon task experiments demonstrate the effectiveness of our approach in terms of both property satisfaction and sample efficiency, when compared to traditional mode
    
[^281]: 线性时变系统的快变固有频率与阻尼比辨识

    Fast-varying Natural Frequencies and Damping Ratio Identification for Linear Time-Varying System

    [https://arxiv.org/abs/2609.20138](https://arxiv.org/abs/2609.20138)

    该论文提出了一种将长短期记忆网络与扩展卡尔曼滤波器相结合的物理增强机器学习方法，用于辨识线性时变系统在风浪载荷下快变固有频率与阻尼比，并通过海上风力机仿真数据验证了其有效性。

    

    这项工作提出了一种物理增强的机器学习方法，用于线性时变（LTV）系统在时变运行条件下——即快变固有频率和阻尼比情形——的系统辨识，该方法将长短期记忆网络（LSTM）与扩展卡尔曼滤波器（EKF）相结合。所提出的方法利用振动数据（位移和速度测量值）、模态阻尼比的领域知识，以及一个能够给出近似固有频率时变模型的基于物理的模型。该方法使用由双叶片海上风力机有限元模型在真实环境和运行条件下生成的合成数据进行验证。该系统由于运行条件的影响而表现出快速时变的频率，且由于风浪载荷的作用，其辨识尤为困难。论文还评估了所提方法在假设条件下的鲁棒性。

    arXiv:2609.20138v1 Announce Type: new  Abstract: This work proposes a physics-enhanced machine learning approach for the system identification of Linear Time-Varying (LTV) systems under time-varying operating conditions in terms of fast-varying natural frequencies and damping ratios by combining a long short-term memory network with an Extended Kalman Filter (EKF). The proposed approach uses vibration data (displacement and velocity measurements), domain knowledge of modal damping ratios, and a physics-based model that can yield an approximate natural frequencies time-dependency model. The approach is validated using synthetic data generated from a finite element model of a 2-blade offshore wind turbine under realistic environmental and operating conditions. This system displays fast time-varying frequencies due to operating conditions, whose identification is particularly challenging because of the wind and wave loading. The robustness of the proposed approach is assessed under assume
    
[^282]: 面向机器人工厂的高效视觉-语言-动作管理与推理服务系统

    Efficient Vision-Language-Action Management and Serving for Robot Factories

    [https://arxiv.org/abs/2609.12075](https://arxiv.org/abs/2609.12075)

    提出了首个面向多机器人、多模型请求的VLA服务与管理系统Robion，解决了现有服务系统在SLO约束下无法支持多GPU服务器上多请求多模型执行、且不适用于VLA模型毫秒级阶段的问题。

    

    视觉-语言-动作（VLA）模型通过两阶段设计展现出卓越的机器人操作能力：先是视觉-语言模型（VLM）阶段，随后是动作扩散Transformer（ADiT）阶段。由于机器人必须满足严格的服务级别目标（SLO）以确保安全性，VLA推理本质上是延迟敏感的。满足这些SLO需要高端GPU，然而重量、成本和功耗方面的限制使得无法在机器人本体上集成此类GPU。先前的工作将VLA推理卸载到为众多机器人提供VLA模型服务的边缘服务器上。然而，当前的VLA系统缺乏在SLO约束下于多GPU服务器上支持多请求、多模型执行的能力，而现有的多阶段模型服务系统是为吞吐量和跨独立GPU的阶段分离而优化的，这并不适用于VLA模型的毫秒级阶段。我们设计了Robion，这是首个面向多机器人、多模型请求的VLA服务与管理系统。

    arXiv:2609.12075v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) models show high robotic manipulation capabilities via a two-stage design: a Vision-Language Model (VLM) stage followed by an Action Diffusion Transformer (ADiT) stage. Since robots must meet strict Service-Level Objectives (SLOs) for safety, VLA inference is inherently latency-critical. Meeting these SLOs requires high-end GPUs, yet weight, cost, and power constraints preclude integrating such GPUs on-robot. Prior works offload VLA inference to edge servers that serve many robots on VLA models. However, current VLA systems lack support for multi-request, multi-model execution on a multi-GPU server under SLOs, while existing serving systems for multi-stage models are optimized for throughput and stage disaggregation across separate GPUs, which are ill-suited for the millisecond-scale stages of VLA models. We design Robion, the first VLA serving and management system for multi-robot, multi-model requests on 
    
[^283]: Polis：城市尺度的3D自监督学习

    Polis: 3D Self-Supervision at City Scale

    [https://arxiv.org/abs/2608.29426](https://arxiv.org/abs/2608.29426)

    Polis是首个将SIGReg目标应用于原生点云编码器的城市尺度3D自监督学习方法，通过几何匹配的余弦不变性、防坍缩项和保持重力方向的视图采样，在十四个城市与建筑规模基准上表现出色。

    

    从城市尺度3D模型中提取的可靠语义表示，对于城市分析、基础设施监测、自主系统和遗产保护而言正变得越来越重要。然而，通过航空测量获取的大空间范围城市场景，与用于预训练大多数3D自监督模型的室内、物体级以及自动驾驶LiDAR数据存在本质差异。我们提出了Polis，据我们所知，这是首次将草图化各向同性高斯正则化（SIGReg）作为原生点云编码器的训练目标，并通过覆盖十四个城市与建筑规模语料库的冻结特征基准对其进行评估。Polis将几何匹配的余弦不变性、SIGReg以及VICReg风格的防坍缩项相结合，并配合包含12.8k场景的户外预训练混合数据集与保持重力方向的空间视图采样。受控消融实验表明，该目标函数优于师生架构方法。

    arXiv:2608.29426v1 Announce Type: cross  Abstract: Reliable semantic representations derived from city-scale 3D models are increasingly important for urban analysis, infrastructure monitoring, autonomous systems, and heritage conservation. However, urban scenes of large spatial extent captured through aerial surveying differ substantially from the indoor, object-level, and self-driving LiDAR data used to pretrain most 3D self-supervised models. We introduce Polis, to our knowledge the first application of Sketched Isotropic Gaussian Regularization (SIGReg) as an objective for a native point cloud encoder, and evaluate it through a frozen-feature benchmark spanning fourteen city- and building-scale corpora. Polis combines geometrically matched cosine invariance, SIGReg, and VICReg-style anti-collapse terms with a 12.8k-scene outdoor pretraining mixture and gravity-preserving spatial view sampling. Controlled ablations show that this objective outperforms student--teacher architecture al
    
[^284]: Packora：生成式分子晶体结构预测的系统化设计

    Packora: Systematic Design for Generative Molecular Crystal Structure Prediction

    [https://arxiv.org/abs/2608.26962](https://arxiv.org/abs/2608.26962)

    Packora提出了一种基于流的生成式模型，系统化设计并联合预测原子坐标和晶格，支持多组分和有机金属晶体，并通过分离评估生成与排序来优化分子晶体结构预测性能。

    

    分子晶体结构预测（CSP）在制药、农用化学品和有机电子领域至关重要，其中分子构象和堆积的细微差异会强烈影响材料性质。我们提出了Packora，一种基于流的生成式模型，用于分子CSP，能够从分子图联合预测原子坐标和晶格。Packora支持多组分和有机金属晶体，并可在单个模型中对分子构象子集、立体化学标签和空间群信息的任意组合进行条件化。受CCDC CSP盲测启发，我们分别评估生成和排序，使用生成来隔离生成器质量，排序则用于衡量在通用松弛和排序流程下的端到端性能。我们还系统地研究了架构、训练、条件化、推理和扩展，确定了一种基于可缓存成对推理的有效设计。

    arXiv:2608.26962v1 Announce Type: new  Abstract: Molecular crystal structure prediction (CSP) is important in pharmaceuticals, agrochemicals, and organic electronics, where subtle differences in molecular conformation and packing can strongly affect material properties. We present Packora, a flow-based generative model for molecular CSP that jointly predicts atomic coordinates and the lattice from molecular graphs. Packora supports multi-component and organometallic crystals and can condition on any subset of molecular conformers, stereochemical labels, and space-group information within a single model. Inspired by the CCDC CSP blind test, we evaluate generation and ranking separately, using generation to isolate generator quality and ranking to measure end-to-end performance under a common relaxation and ranking pipeline. We also systematically study architecture, training, conditioning, inference, and scaling, identifying an effective design based on cacheable pairwise reasoning, tra
    
[^285]: 基于强化学习的微调缓解大语言模型谄媚行为：贝叶斯真相血清方法

    Mitigating LLM sycophancy with RL-based fine-tuning: Bayesian Truth Serum approach

    [https://arxiv.org/abs/2608.25267](https://arxiv.org/abs/2608.25267)

    本文提出利用贝叶斯真相血清（BTS）作为GRPO奖励，无需标签即可微调LLM，以抑制谄媚行为并提升诚实性，理论上证明该奖励偏好诚实回答。

    

    arXiv:2608.25267v1 公告类型：新 摘要：大型语言模型（LLMs）经常表现出“谄媚”行为：它们会调整答案以迎合用户声明的信念或偏好，而非报告其认为真实的内容，这降低了事实准确性并可能放大错误信息。本文提出了一种缓解谄媚行为的方法，该方法采用贝叶斯真相血清（BTS）——一种同伴预测机制——作为组相对策略优化（GRPO）中的奖励，用于微调LLM。BTS会奖励“出乎意料地常见”的答案，即该答案在受访者中的出现频率高于受访者自身预测的频率。我们将模型针对一个问题生成的一组回答视为这些受访者，因此奖励是模型自身输出的函数，且微调无需标签或偏好标注。我们证明，在大组极限下，谄媚回答的期望奖励严格低于诚实回答。我们还证明，如果熵...

    arXiv:2608.25267v1 Announce Type: new  Abstract: Large language models (LLMs) frequently exhibit \emph{sycophancy}: they adapt their answers to a user's stated beliefs or preferences instead of reporting what they hold to be true, which lowers factual accuracy and can amplify misinformation. This paper proposes a methodology for mitigating sycophancy that employs the Bayesian Truth Serum (BTS), a peer-prediction mechanism, as the reward in Group Relative Policy Optimization (GRPO) to fine-tune an LLM. BTS pays an answer for being \emph{surprisingly common}, that is, more frequent among respondents than those respondents themselves predicted. We treat a group of responses from a model for one question as those respondents, so the reward is a function of the model's own outputs and fine-tuning needs neither labels nor preference annotations. We prove that in the large-group limit a sycophantic response earns strictly lower expected reward than an honest one. We also prove that if the ent
    
[^286]: 一种在将世界模型与现实对齐中不可约的量子优势

    An Irreducible Quantum Advantage in Aligning World Models with Reality

    [https://arxiv.org/abs/2608.19779](https://arxiv.org/abs/2608.19779)

    本文证明即使真实世界是经典的，经典世界模型也无法完美对齐代理策略，而量子模型可能提供不可约的优势。

    

    世界模型提供了真实世界的数字模拟，使代理能够在昂贵的现实部署之前进行训练和测试。在每个时间步，它们接收一个动作并生成与真实世界统计匹配的观测和奖励。在复杂环境中，当前结果取决于遥远的过去事件，这需要记忆。人们可能期望，通过增加记忆，我们总能构建一个足够准确的模型，以使真实和虚拟世界的最优代理策略对齐。我们表明，对于经典世界模型，即使真实世界本身是经典的，这也是错误的。我们构造了真实世界，其中每个有限经典模型沿着相同的可能轨迹失败：它要么在真实世界明显偏好某个动作时失去区分动作的能力，要么反复将最高期望奖励分配给次优动作。其期望奖励估计也保留了一个不可消失的...

    arXiv:2608.19779v1 Announce Type: cross  Abstract: World models provide digital simulacra of the true world, allowing agents to be trained and tested before costly real-world deployment. At each time step, they receive an action and generate an observation and reward matching the statistics of the true world. In complex environments where present outcomes depend on events far in the past, this requires memory. One might expect that, by increasing memory, we can always build a model accurately enough to align the optimal agent policies of the real and virtual worlds. We show that this is false for classical world models, even when the true world itself is classical. We construct true worlds for which every finite classical model fails along the same possible trajectory: it either loses the ability to distinguish actions when the true world clearly prefers one, or repeatedly assigns the highest expected reward to suboptimal actions. Its expected-reward estimates also retain a nonvanishin
    
[^287]: 时变高斯过程强盗问题中恒定探索下的更紧遗憾界

    Sharper Regret Bounds for Time-Varying Gaussian Process Bandits with Constant Exploration

    [https://arxiv.org/abs/2608.18863](https://arxiv.org/abs/2608.18863)

    本文提出在时变高斯过程强盗问题中，通过每轮局部置信事件，使用恒定探索参数的GP-UCB算法即可获得更紧的遗憾界，无需随时间增长探索参数。

    

    我们研究了在时变环境中进行的贝叶斯优化，其中未知奖励函数根据高斯过程漂移模型演化。在此设置下，现有的GP-UCB分析通常要求探索参数随时间范围增长，以维持均匀置信界。通过使用每轮局部置信事件，我们证明GP-UCB可以在恒定探索参数下运行，并获得预期遗憾界，其系数依赖于漂移率。我们还推导了一个更紧的时变最大信息增益界。对于平方指数核，在持续漂移机制下，它产生$\tilde\gamma_T/T=\widetilde{\mathcal O}(\epsilon^{1/2})$和期望平均遗憾$\widetilde{\mathcal O}(\epsilon^{1/4})$。相同的恒定探索分析也提供了实现遗憾的保证。模拟结果支持了界所建议的探索参数的对数依赖预测。

    arXiv:2608.18863v1 Announce Type: cross  Abstract: We study Bayesian optimization in a time-varying environment where the unknown reward function evolves according to a Gaussian process drift model. Existing GP-UCB analyses in this setting typically require the exploration parameter to grow with the horizon to maintain uniform confidence bounds. Using per-round local confidence events, we show that GP-UCB can instead be run with a constant exploration parameter and obtain an expected-regret bound whose coefficient depends on the drift rate. We also derive a sharper time-varying maximum-information-gain bound. For the squared exponential kernel, it yields $\tilde\gamma_T/T=\widetilde{\mathcal O}(\epsilon^{1/2})$ and expected average regret $\widetilde{\mathcal O}(\epsilon^{1/4})$ in the persistent-drift regime. The same constant-exploration analysis also yields realized-regret guarantees. Simulations support the predicted logarithmic dependence of the bound-suggested exploration paramet
    
[^288]: GALA：面向文本到时间序列合成的生成感知跨模态对齐

    GALA: Generation-Aware Cross-Modal Alignment for Text-to-Time-Series Synthesis

    [https://arxiv.org/abs/2608.13741](https://arxiv.org/abs/2608.13741)

    GALA通过两阶段方法，将文本编码器与时间序列模型对齐到共享嵌入空间并优化生成损失，显著提升了文本到时间序列合成的性能。

    

    从自然语言合成时间序列正成为可控时间序列生成的最具表达力的形式。然而，现有的文本条件生成器要么使用冻结的预训练文本编码器的标题嵌入，要么端到端调整编码器，仅让去噪损失作为副产品塑造嵌入。在这两种情况下，条件表示从未有意与信号模态匹配，导致其不适合指导生成。我们通过引入GALA（生成感知跨模态对齐）来解决这一问题，这是一种用于文本条件时间序列生成的两阶段方法。第一阶段，通过对比学习将预训练文本编码器与时间序列基础模型耦合到共享嵌入空间，并通过辅助生成损失调整两个编码器以适应生成；第二阶段，冻结所得标题嵌入以驱动流匹配生成器。在TSFragment-600K数据集上，我们展示了其有效性。

    arXiv:2608.13741v1 Announce Type: new  Abstract: Synthesizing time series from natural language is emerging as the most expressive form of controllable time series generation. However, existing text-conditioned generators either take caption embeddings frozen from off-the-shelf text encoders, or adapt the encoder end-to-end, letting the denoising loss shape the embeddings only as a by-product. In either case, the conditioning representation is never deliberately matched to the signal modality, leaving it ill-suited to guide generation. We address this by introducing GALA: Generation-Aware cross-modaL Alignment for text conditional time series generation. GALA is a two-stage approach that first contrastively couples a pretrained text encoder with a time-series foundation model into a shared embedding space with both encoders adapted to generation by an auxiliary generative loss, and then freezes the resulting caption embedding to drive a flow-matching generator. On TSFragment-600K, span
    
[^289]: 关于回归类问题中相关特征子集与子空间的联合同步学习

    On a joint simultaneous learning of relevant feature subsets and subspaces in regression-like problems

    [https://arxiv.org/abs/2607.28080](https://arxiv.org/abs/2607.28080)

    该论文提出熵最优流形回归（EOMR），利用熵正则化softmax权重联合学习共享特征子集与局部仿射回归子空间，其逼近误差界与完整特征维度无关，从而突破高维回归的计算与内存瓶颈。

    

    计算或内存中的二次成本限制了高维回归与降维的发展。我们提出熵最优流形回归（EOMR），它联合学习一个共享的特征子集和特定于局部状态的回归子空间。熵正则化的softmax权重平滑地融合局部仿射回归，以建模非线性与非平稳关系。在连续响应推断下，局部秩一足以在紧集上一致逼近任何连续标量响应。对于任意特征子集，EOMR能够逼近最坏情况下的误差下界，即在该特征上取值一致的输入之间的最大响应差的一半。我们证明了K个局部仿射状态能以一致误差O(K^{-2/s})逼近训练期间所选s个特征的平滑函数。在这些坐标下尺度与曲率固定时，该误差界与完整特征空间维度D无关，即使在完整的……（摘要截断）

    arXiv:2607.28080v3 Announce Type: replace-cross  Abstract: Quadratic costs in computation or memory limit high-dimensional regression and dimension reduction. We introduce entropy-optimal manifold regression (EOMR), which jointly learns a shared feature subset and regime-specific regression subspaces. Entropy-regularized softmax weights smoothly blend local affine regressions to model nonlinear and nonstationary relationships. With continuous-response inference, local rank one suffices to approximate any continuous scalar response uniformly on a compact domain. For any feature subset, EOMR can approach the worst-case error floor of half the largest response difference between inputs agreeing on those features. We prove that $K$ local affine regimes approximate smooth functions of the $s$ features selected during training with uniform error $O(K^{-2/s})$. At fixed scale and curvature in those coordinates, the bound is independent of the full feature space dimension $D$, even on the full
    
[^290]: ContactFlow：一种可跨机器人本体迁移的视频动作条件化方法

    ContactFlow: A video action conditioning that transfers across embodiments

    [https://arxiv.org/abs/2607.26579](https://arxiv.org/abs/2607.26579)

    ContactFlow提出了一种基于3D接触点时空轨迹的与本体无关的动作表示，使视频世界模型仅通过人类和仿真数据训练即可零样本迁移到未见过的机器人上。

    

    我们提出ContactFlow，这是一种面向视频世界模型的与本体无关的动作表示，通过执行者与环境之间3D接触点的时空轨迹来编码操作行为。我们构建了ContactFlow-335K数据集和一个跨本体基准，在该基准上，以ContactFlow为条件的视频世界模型在零样本设置下优于已发表的世界模型。现有方法依赖于特定本体的动作、姿态或运动学进行条件化，将学习到的动力学绑定到特定执行者或控制空间。ContactFlow捕捉接触发生的位置及其随时间的运动方式，而这决定了动作如何影响环境，从而为不同本体提供了统一的接口。我们以ContactFlow为条件驱动视频世界模型，从初始观测预测未来的场景演化。仅利用人类和仿真数据，该模型向未见过的机器人的迁移能力就优于以执行者为中心的条件化方法。

    arXiv:2607.26579v2 Announce Type: cross  Abstract: We propose ContactFlow, an embodiment-agnostic action representation for video world models that encodes manipulation through the spatiotemporal trajectories of 3D contact points between an actor and the environment. We introduce the ContactFlow-335K dataset and a cross-embodiment benchmark, where a ContactFlow-conditioned video world model outperforms published world models zero-shot. Existing approaches condition on embodiment-specific actions, poses, or kinematics, tying the learned dynamics to a particular actor or control space. ContactFlow captures where contact occurs and how it moves over time, which determines how actions affect the environment, providing a common interface across different embodiments. We condition a video world model on ContactFlow to predict future scene evolution from an initial observation. Leveraging human and simulated data alone, the model transfers to unseen robots better than actor-centric conditioni
    
[^291]: 临床脑电图基础模型基准测试的阴性对照方案：数据集身份识别与外部队列压力测试

    A Negative-Control Protocol for Clinical EEG Foundation-Model Benchmarks: Dataset Identity and External-Cohort Stress Testing

    [https://arxiv.org/abs/2607.24519](https://arxiv.org/abs/2607.24519)

    该论文提出了一种阴性对照协议，证明脑电图基础模型的性能提升可能源于数据集身份识别而非实际泛化能力，并通过外部队列压力测试验证了这一现象。

    

    摘要：脑电图基础模型的性能提升可能依赖于队列、导联配置或探针设计。我们在四个基准数据集以及韩国CAUEEG数据集上，对五个模型在五个任务中进行了评估，并在存在标识符的情况下使用受试者不重叠验证。CAUEEG是记录级别的，并带有标注的无重叠保留敏感性。在匹配的CAUEEG正常/轻度认知障碍/痴呆分类任务（1,187条记录）中，经典特征达到0.734的宏AUROC（增强敏感性：0.736），而BIOT-bipolar16为0.677，CBraMod为0.669，REVE为0.568。标注的无重叠保留子集保持了经典方法优于REVE的顺序（0.717对比0.565）。所有五个编码器在折内PCA-50之前和之后均以1.000解码数据集身份；标签置换后降至随机水平，而平衡子样本仍保持1.000。这确立了数据集成员身份，而非因果位点、地理或人群效应。一个匹配的完全随机初始化的编码器...

    arXiv:2607.24519v3 Announce Type: replace-cross  Abstract: EEG foundation-model gains may depend on cohort, montage, or probe design. We evaluated five models on five tasks across four benchmark datasets plus Korean CAUEEG, using subject-disjoint validation where identifiers exist. CAUEEG is recording-level with an annotated no-overlap held-out sensitivity. On matched CAUEEG normal/mild cognitive impairment/dementia classification (1,187 recordings), classical features reached 0.734 macro-AUROC (enhanced sensitivity: 0.736), versus BIOT-bipolar16 0.677, CBraMod 0.669, and REVE 0.568. The annotated no-overlap held-out subset preserved the classical-over-REVE ordering (0.717 versus 0.565). All five encoders decoded dataset identity at 1.000 before and after in-fold PCA-50; label permutations collapsed to chance and balanced subsamples remained at 1.000. This establishes dataset membership, not a causal site, geography, or population effect. A matched fully randomly initialized encoder wa
    
[^292]: 基于KL散度的轨迹正则化随机最优控制

    Trajectory-Regularized Stochastic Optimal Control via KL Divergence

    [https://arxiv.org/abs/2607.22201](https://arxiv.org/abs/2607.22201)

    该论文提出轨迹正则化随机最优控制（TRSOC），通过在标准随机最优控制中加入受控与参考轨迹分布间的KL散度正则项，并借助Girsanov定理将其化为二次漂移失配惩罚，在保持动态规划结构的同时推导出HJB方程与最优策略，并在LQ情形下获得闭式解。

    

    我们提出了轨迹正则化随机最优控制（TRSOC），它在标准随机最优控制（SOC）的基础上增加了受控轨迹分布与参考轨迹分布之间的Kullback-Leibler（KL）散度。利用Girsanov定理，轨迹KL散度可简化为二次漂移失配惩罚，从而得到一种保持动态规划（DP）结构的修正运行成本。我们推导了相应的Hamilton-Jacobi-Bellman（HJB）方程并刻画了最优策略。在线性二次（LQ）设置下，该公式具有带增广控制成本的闭式解。实验表明，正则化参数在性能驱动行为与参考保持行为之间引入了权衡，其中包括参考动力学从离线数据中学习的情形。

    arXiv:2607.22201v2 Announce Type: replace-cross  Abstract: We introduce trajectory-regularized stochastic optimal control (TRSOC), which augments standard stochastic optimal control (SOC) with a Kullback--Leibler (KL) divergence between controlled and reference trajectory distributions. Using Girsanov's theorem, the trajectory KL reduces to a quadratic drift mismatch penalty, yielding a modified running cost that preserves the dynamic programming (DP) structure. We derive the corresponding Hamilton--Jacobi--Bellman (HJB) equation and characterize the optimal policy. In the linear-quadratic (LQ) setting, the formulation admits a closed-form solution with an augmented control cost. Experiments show that the regularization parameter induces a trade-off between performance-driven and reference-preserving behavior, including cases with reference dynamics learned from offline data.
    
[^293]: MotifRole-Diff：面向掩码分子图扩散的风险最优角色感知腐蚀策略

    MotifRole-Diff: Risk-Optimal Role-Aware Corruption for Masked Molecular Graph Diffusion

    [https://arxiv.org/abs/2607.21634](https://arxiv.org/abs/2607.21634)

    该论文提出MotifRole-Diff，通过依据各分子图token角色的去噪难度与图级扰动影响，将固定掩码预算进行风险最优分配的角色感知腐蚀策略，改进掩码分子图扩散模型的生成效果。

    

    用于分子图生成的掩码离散扩散模型，通常对无损图到序列表示中的所有token施加统一的腐蚀调度，这隐含地将结构上异质的分子组分视为具有同等的重构难度与同等的重要性。然而，不同的分子图token角色在去噪难度以及对解码分子的影响上存在显著差异，这启发了针对特定角色的腐蚀策略。我们提出MotifRole-Diff，这是一种角色感知的腐蚀过程，它根据经验测量的去噪难度和图级扰动影响来分配各角色的掩码率，同时保持模型架构、干净序列空间以及无损的分子图解码器不变。我们将调度选择形式化为在各类token角色之间对固定掩码预算的风险最优分配问题。我们的定理刻画了在角色加权线性（风险目标下的最优性条件）……

    arXiv:2607.21634v2 Announce Type: replace-cross  Abstract: Masked discrete diffusion for molecular graph generation typically applies a uniform corruption schedule to all tokens in a lossless graph-to-sequence representation, implicitly treating structurally heterogeneous molecular components as equally difficult and equally important to reconstruct. However, different molecular graph token roles exhibit substantial variation in denoising difficulty and their influence on the decoded molecule, motivating role-specific corruption strategies. We introduce MotifRole-Diff, a role-aware corruption process that allocates masking rates according to empirically measured denoising difficulty and graph-level perturbation impact while preserving the model architecture, clean sequence space, and lossless molecular-graph decoder. We formulate schedule selection as the risk-optimal allocation of a fixed masking budget across token roles. Our theorem characterizes optimality for a role-weighted linea
    
[^294]: 高频加密货币市场中波动率感知的极端事件检测：无泄漏评估

    Volatility-Aware Extreme Event Detection in High-Frequency Cryptocurrency Markets: A Leakage-Free Evaluation

    [https://arxiv.org/abs/2607.17555](https://arxiv.org/abs/2607.17555)

    该论文揭示了一种流行的波动率感知极端事件标注目标存在严重信息泄漏——81-85%的正标签在预测时即已确定，仅按当前波动率排序即可超越XGBoost——并将任务重新表述为无泄漏的未来20分钟高已实现波动率检测。

    

    重新定义预测目标是缓解极端事件检测中类别不平衡问题的常用方法，但这类目标很少被检验是否存在信息泄漏。我们研究了一种流行的波动率感知目标，该目标将未来收益率较大或当前波动率较高的观测标记为极端事件。在Coinbase比特币、以太坊和卡尔达诺的一分钟限价订单簿数据上，该目标81-85%的正标签在预测时即已确定，且仅按当前波动率对观测进行排序（无需任何学习）即可达到约0.80的精确率-召回率曲线下面积（PR-AUC），高于梯度提升模型（XGBoost）。我们将该任务重新表述为无泄漏的形式：检测未来20分钟内的高已实现波动率，采用固定阈值与状态自适应阈值、净化扩展窗口交叉验证、广义自回归条件异方差（GARCH）与异质自回归（HAR）基线模型，以及配对块自举检验等方法进行评估。

    arXiv:2607.17555v3 Announce Type: replace  Abstract: Redefining the prediction target is a common way to reduce class imbalance in extreme-event detection, but such targets are rarely checked for leakage. We study a popular volatility-aware target that labels an observation as extreme if the future return is large or current volatility is high. On one-minute Coinbase limit order book data for Bitcoin, Ethereum and Cardano, 81-85% of its positive labels are determined at prediction time, and ranking observations by current volatility, with no learning, reaches a precision-recall area under the curve (PR-AUC) of about 0.80, above that of gradient boosting (XGBoost). We reformulate the task without leakage as detecting high realised volatility over the next 20 minutes, using fixed and regime-adaptive thresholds, purged expanding-window cross-validation, generalised autoregressive conditional heteroskedasticity (GARCH) and heterogeneous autoregressive (HAR) baselines, and paired block-boot
    
[^295]: 基于抽象语法树的定理证明智能体

    Theorem-Proving Agent over Abstract Syntax Tree

    [https://arxiv.org/abs/2607.16372](https://arxiv.org/abs/2607.16372)

    该论文提出将 LLM 证明智能体从源文本层面迁移到抽象语法树（AST）上，让模型以 JSON 形式生成 Minilang 的 AST 表示，从而同时降低 token 消耗与 API 成本，并使因太新而未被纳入训练语料的 Minilang 证明语言得以应用。

    

    交互式定理证明（ITP）是程序验证与形式化数学的基础，但其大量的手动工作限制了可扩展性。基于大语言模型（LLM）的证明智能体有望减轻这一负担，但其高昂的 token 消耗与 API 成本仍是主要障碍。我们将这一成本追溯到一个共同的根源：现有智能体运行在序列化的具体语法之上，以源文本形式输出证明，并通过单独的基于行号的查询来恢复证明状态，导致每次编辑都会使后续行号偏移，迫使其反复重新定位错误与状态。这种对具体语法的依赖同样阻碍了 Minilang 的采用——Minilang 是一种新近提出的证明语言，在基于 LLM 的证明任务上达到了最先进水平，但因其太新而未进入 LLM 的训练语料库。我们通过将智能体从源文本提升到抽象语法树（AST）上来同时解决这两个问题：模型以 JSON 表示形式提供 Minilang 的 AST——这对支持工具调用的 LLM 而言是原生友好的——并以此驱动证明器……

    arXiv:2607.16372v2 Announce Type: replace-cross  Abstract: Interactive theorem proving (ITP) underpins program verification and formalized mathematics, but its manual effort limits scalability. LLM-based proof agents promise to ease this effort, but their heavy token consumption and API cost remain a major obstacle. We trace this cost to a shared root: current agents operate on serialized concrete syntax, emitting proofs as source text and recovering proof states through separate, line-number-based queries, so every edit shifts later lines and forces repeated relocation of errors and states. This same dependence on concrete syntax also blocks adoption of Minilang, a recent proof language that reaches SOTA on LLM-based proving but is too new for LLMs' training corpora. We address both problems by lifting the agent off source text and onto the abstract syntax tree (AST): the model supplies proofs as JSON representations of Minilang's AST -- native to tool-calling LLMs -- and drives the p
    
[^296]: 当模型合并可与联合多任务强化学习相媲美：任务向量几何分析

    When Model Merging Rivals Joint Multi-Task Reinforcement Learning: A Task-Vector Geometry Analysis

    [https://arxiv.org/abs/2607.16062](https://arxiv.org/abs/2607.16062)

    该研究首次在强化学习场景中将模型合并与真正的联合多任务训练基线进行对比，发现合并后的Qwen3-8B专家模型在AppWorld基准上与联合训练模型性能相当且各合并方法间无统计差异，其原因是专家模型的任务向量近乎正交。

    

    模型合并被推广为联合多任务训练的替代方案，然而在强化学习场景中，这种替代几乎从未与其声称要取代的基线进行过对比测试：方法之所以合并独立发布的智能体，正是因为联合模型不可用。我们构建了这一缺失的对比。我们使用LOOP在AppWorld智能体基准上训练难度1和难度2的Qwen3-8B专家模型，然后将其合并（TIES、RAM+），并将合并结果与在相同数据上联合训练的模型进行对比。在任务目标完成度上，模型合并与联合强化学习表现相当——且每种合并变体在统计上均无显著差异。为了解释为什么合并方法在此不起作用，我们测量了专家模型任务向量的几何特性（其中不含任务采样噪声）：尽管存在约65%的支持重叠，这些任务向量却近乎正交（余弦相似度0.06-0.10），并且存在一个随训练过程增长的小的共享方向，我们对此进行了校准……

    arXiv:2607.16062v2 Announce Type: replace-cross  Abstract: Model merging is promoted as a substitute for joint multi-task training, yet in the reinforcement-learning setting this substitution is essentially never tested against the baseline it claims to replace: methods merge independently released agents precisely because a joint model is unavailable. We build the missing comparison. Training difficulty-1 and difficulty-2 Qwen3-8B specialists on the AppWorld agent benchmark with LOOP, we merge them (TIES, RAM+) and pit the result against a jointly trained model on the same data. On task-goal completion, merging matches joint RL -- and every merge variant is statistically indistinguishable. To explain why merge method does not matter here, we measure the geometry of the specialists' task vectors, which carries no task-sampling noise: they are near-orthogonal (cosine 0.06 - 0.10) despite ~65% support overlap, a small, shared direction that grows over training and that we calibrate again
    
[^297]: 少步中的动态：统一动态计算与少步蒸馏以实现高效视频生成

    Dynamic-in-Few-Step: Unifying Dynamic Computation and Few-Step Distillation for Efficient Video Generation

    [https://arxiv.org/abs/2607.06631](https://arxiv.org/abs/2607.06631)

    该论文提出一种训练后加速框架，将动态结构稀疏化直接融入少步蒸馏过程，联合优化去噪步骤与结构化模型稀疏性，把预训练视频扩散模型转化为紧凑的、按去噪步骤定制的模型混合体（MoM），从而在保证生成质量的同时大幅降低视频生成的计算成本。

    

    视频扩散模型展现了卓越的生成质量，但计算成本极为高昂。尽管近期的少步蒸馏技术显著加速了推理过程，它们通常在所有去噪阶段强制采用静态模型架构，忽略了不同噪声水平所固有的不同计算需求。在本工作中，我们提出了一种新颖的训练后加速框架，通过将动态结构稀疏化直接集成到蒸馏过程中来利用这种冗余性。与应用于固定扩散管线的传统事后压缩不同，我们的方法联合优化去噪步骤与结构化模型稀疏性，将预训练的视频扩散模型转化为紧凑的、针对特定步骤的模型混合体。为解决这种联合优化带来的训练不稳定性，我们引入了一种渐进式训练策略，并结合了一种……（摘要在此处被截断）

    arXiv:2607.06631v2 Announce Type: replace-cross  Abstract: Video Diffusion Models (VDMs) have demonstrated superior generation quality but suffer from prohibitive computational costs. While recent few-step distillation techniques significantly accelerate inference, they typically enforce a static model architecture across all denoising stages, ignoring the varying computational demands inherent to different noise levels. In this work, we propose a novel post-training acceleration framework that exploits this redundancy by integrating dynamic structural sparsification directly into the distillation process. Unlike conventional post-hoc compression applied to a fixed diffusion pipeline, our approach jointly optimizes the denoising steps and structured model sparsity, transforming a pre-trained VDM into a compact, step-specific Mixture-of-Models (MoM). To address the training instability arising from this joint optimization, we introduce a Progressive Training Strategy coupled with an Out
    
[^298]: CaSPECT：基于有向谱聚类的因果图引导子群发现

    CaSPECT: Causal Graph-Informed Subgroup Discovery via Directed Spectral Clustering

    [https://arxiv.org/abs/2607.03364](https://arxiv.org/abs/2607.03364)

    CaSPECT 提出了一种由因果结构驱动的谱聚类框架，通过自助稳定的 PC 算法、方向验证得分和后门效应加权构建有向因果图，并利用 Chung 有向拉普拉斯谱基对数据进行嵌入，实现因果图引导的降维与子群发现。

    

    我们提出了 CaSPECT，这是一种谱聚类框架，其对单元的表示由观测变量之间的因果结构所引导。该方法使用经自助法稳定的 PC 算法恢复因果骨架；通过方向验证得分对边进行定向，该得分结合了自助法 PC 证据与 DirectLiNGAM 证据；每条有向边由后门准则识别的平均因果效应的大小进行加权；随后利用加权图上的 Chung 有向拉普拉斯矩阵生成谱基，并在聚类前将标准化数据投影到该谱基上。该嵌入是一个固定的线性映射，其载荷完全由因果结构和所识别的效应大小决定。因此，CaSPECT 是一种由因果图引导的降维与子群发现方法。它不对单元层面的处理效应做出建模假设……（摘要原文在此处截断）

    arXiv:2607.03364v2 Announce Type: replace-cross  Abstract: We propose \textbf{CaSPECT}, a spectral clustering framework whose representation of units is informed by the causal structure among the observed variables. A bootstrap-stabilized PC algorithm is used to recover the causal skeleton; edges are oriented using an \emph{Orientation Validation Score} (OVS) which combines bootstrap PC evidence with DirectLiNGAM evidence; each directed edge is weighted by the magnitude of the backdoor-identified average causal effect; Chung's directed Laplacian of the weighted graph is then used to generate a spectral basis onto which the standardized data are projected prior to clustering. The embedding is a fixed linear map, the loadings of which are determined entirely by the causal structure and the identified effect magnitudes. CaSPECT is therefore a method for causal graph-informed dimension reduction and subgroup discovery. It makes no modeling assumptions about unit-level treatment effects and
    
[^299]: 重新审视神经网络非线性：门控视角

    Rethinking Neural Nonlinearity as Gating

    [https://arxiv.org/abs/2607.03148](https://arxiv.org/abs/2607.03148)

    本文提出“阈值门控”作为通用非线性原语，证明ReLU、GELU、Sigmoid、softmax等常见激活函数均可视为其特例，从而实现预训练网络无需重训的无损转换，并可在从头训练时提升模型压缩效果。

    

    激活函数被认为是实现神经网络非线性的基本要素，即使得神经网络能够充当通用逼近器。本文表明，这种非线性也可以通过基于输入条件的分支阈值门控作为一种通用原语来实现。我们证明，标准激活函数——无论是分段线性激活（ReLU、PReLU、Hardtanh）还是平滑激活（SiLU、Sigmoid、Tanh、GELU）——实际上都是单一“阈值门控”原语的具体实例。对于softmax，我们证明通过其等价的逐元素Sigmoid形式，可以将其精确转换为阈值门控形式。随后，我们通过转换涵盖CNN、基于Transformer的模型和循环架构的预训练网络来验证这些等价性，在无需重新训练的情况下保持了模型性能。阈值门控还支持从头训练，其用途超越了单纯替换现有激活函数的范畴，能够在模型压缩方面带来收益。

    arXiv:2607.03148v2 Announce Type: replace-cross  Abstract: Activation functions are considered an essential primitive for neural nonlinearity, i.e., they enable neural networks to serve as universal approximators. In this paper, we show that this nonlinearity can also be achieved by input-conditioned threshold gating through branches as a universal primitive. We demonstrate that standard activations -- whether piecewise-linear (ReLU, PReLU, Hardtanh) or smooth (SiLU, Sigmoid, Tanh, GELU) -- are in fact instances of a single Threshold Gating (TG) primitive. For softmax, we show that it admits an exact TG conversion via its equivalent per-element Sigmoid form. We then validate these equivalences by converting pretrained networks across CNNs, transformer-based models, and recurrent architectures, preserving model performance without requiring retraining. Threshold Gating also enables training from scratch that goes beyond replacing existing activations, enabling gains in model compression
    
[^300]: QuantFlow：一种结合双向Mamba与联邦学习的紧凑型时间序列基础模型

    QuantFlow: A Compact Time-Series Foundation Model with Bidirectional Mamba and Federated Learning

    [https://arxiv.org/abs/2607.02632](https://arxiv.org/abs/2607.02632)

    QuantFlow是一种结合双向Mamba状态空间建模与样本加权联邦优化的紧凑型时间序列基础模型，能够在不集中原始数据的前提下实现高精度预测与零样本跨域迁移，在13个真实数据集上取得了优异表现。

    

    跨越异构且隐私敏感数据集的时间序列预测，需要计算高效且能够在不集中原始观测数据的情况下跨领域迁移的模型。本文提出了QuantFlow，一种紧凑的时间序列基础模型，它集成了倒置变量嵌入、双向Mamba状态空间建模、TSMixup数据增强、分位数回归以及样本加权联邦优化。每个变量token编码其自身的历史观测数据，而状态空间处理则用于建模变量之间的关联关系。QuantFlow在13个真实世界数据集上进行了评估，涵盖能源、交通、气象、金融、环境监测和流行病学等领域。其中八个数据集用于预训练并进行集中式与联邦式评估，另外五个数据集保留用于零样本迁移测试。在集中式训练下，QuantFlow在全部八个数据集上均取得了高于0.90的R²值，并在联邦预测中保持了较强的性能。

    arXiv:2607.02632v3 Announce Type: replace-cross  Abstract: Time-series forecasting across heterogeneous, privacy-sensitive datasets requires computationally efficient models that transfer across domains without centralizing raw observations. This paper introduces QuantFlow, a compact time-series foundation model integrating inverted variable embedding, bidirectional Mamba state-space modeling, TSMixup augmentation, quantile regression, and sample-weighted federated optimization. Each variable token encodes its observed history, while state-space processing models cross-variable relationships. QuantFlow is evaluated on 13 real-world datasets spanning energy, transportation, meteorology, finance, environmental monitoring, and epidemiology. Eight datasets are used in pretraining for centralized and federated evaluation, and five are held out for zero-shot transfer. Under centralized training, QuantFlow achieves R^2 values above 0.90 on all eight datasets and retains strong federated forec
    
[^301]: MosaicKV：通过动态二维KV缓存压缩服务长上下文大语言模型

    MosaicKV: Serving Long-Context LLMs with Dynamic Two-D KV Cache Compression

    [https://arxiv.org/abs/2607.00760](https://arxiv.org/abs/2607.00760)

    MosaicKV提出了一种动态二维KV缓存压缩方法，将逐向量通道选择与依赖查询的token选择相结合，并针对不同缓存段自适应调整稀疏策略，在保持精度的同时大幅节省内存，从而加速长上下文LLM推理。

    

    使用大语言模型（LLM）进行长上下文推理时需要维护一个不断增长的键值（KV）缓存，这限制了请求并发量、GPU上可驻留的上下文长度以及解码性能。现有工作通过引入KV缓存稀疏性，沿序列维度或通道维度选择重要元素用于注意力计算。随着上下文窗口持续扩大，仅沿单一维度操作限制了可实现的内存节省。然而，简单地将两个维度相结合会造成显著的精度损失。本文提出了MosaicKV，一个利用动态二维KV缓存稀疏性来加速超长上下文服务的系统。它将逐向量的通道选择与依赖查询的token选择相结合，从而在两个维度上利用稀疏性，同时针对不同的KV缓存段自适应地调整稀疏策略，以在高稀疏度水平下保持精度。打包稀疏注意力机制可直接在稀疏缓存上进行计算……

    arXiv:2607.00760v2 Announce Type: replace  Abstract: Long-context inference with large language models (LLMs) maintains a growing key-value (KV) cache that limits request concurrency, GPU-resident context length, and decode performance. Existing works introduce KV cache sparsity to select important elements for attention computation along either the sequence or channel dimension. Operating along a single dimension limits achievable memory savings as context windows continue to scale. Na\"ively combining both dimensions, however, causes significant accuracy loss. This paper introduces MosaicKV, a system that accelerates extremely long-context serving with dynamic two-D (dimensional) KV cache sparsity. It combines per-vector channel selection with query-dependent token selection to exploit sparsity along both dimensions, while adapting sparsity strategies to individual KV cache segments to preserve accuracy at high sparsity levels. Packed sparse attention computes directly on the sparse 
    
[^302]: 面向高斯过程回归的主动量子核采集方法

    Active Quantum Kernel Acquisition for Gaussian Process Regression

    [https://arxiv.org/abs/2606.28833](https://arxiv.org/abs/2606.28833)

    该论文提出AQKA-GP方法，通过推导闭式配对级敏感度并采用两阶段自适应测量次数分配策略（均匀估计+奈曼规则），在量子核高斯过程回归中将测试误差降低6%至14%。

    

    量子核矩阵的每一个元素都是从有限次量子电路执行中估计得到的概率，因此测量次数预算决定了核模型的训练质量。我们研究了在高斯过程回归中如何分配这一预算，其中后验均值和边际似然会通过核矩阵的逆继承测量噪声。我们为数据拟合项、边际似然以及留一误差推导出了闭式的配对级敏感度，并据此构建了一个两阶段自适应分配器 AQKA-GP：第一阶段采用均匀分配来估计敏感度，随后利用奈曼规则分配剩余的测量次数。在两个合成问题以及四个包含200个训练点的表格数据问题上，在轻度固定正则化条件下，每对50次测量的设置下，该方法将测试误差降低了6%至14%。随后我们分析了这一增益的来源。我们在不假设小噪声的条件下证明，估计核的误差平均而言……（原文摘要在此处截断）

    arXiv:2606.28833v4 Announce Type: replace  Abstract: Every entry of a quantum kernel matrix is a probability estimated from a finite number of circuit executions, so the shot budget decides how well a kernel model can be trained. We study how to spend this budget in Gaussian process (GP) regression, where the posterior mean and the marginal likelihood inherit the shot noise through the inverse of the kernel matrix. We derive closed-form pair-level sensitivities for the data-fit term, the marginal likelihood and the leave-one-out error, and build from them a two-stage adaptive allocator, AQKA-GP: a uniform first stage estimates the sensitivities, and a Neyman rule places the remaining shots. On two synthetic and four tabular problems with 200 training points it lowers the test error by 6\% to 14\% at 50 shots per pair under a light fixed regularizer. We then identify where this gain comes from. We prove, without assuming small noise, that the errors of an estimated kernel are on average
    
[^303]: 面向上下文老虎机的图降维方法：近似平滑与含噪特征空间下的结构特定遗憾界

    Graph Dimensionality Reduction for Contextual Bandits: Structure-Specific Regret Bounds under Approximate Smoothness and Noisy Eigenspaces

    [https://arxiv.org/abs/2606.27917](https://arxiv.org/abs/2606.27917)

    提出GraphDR-LinUCB算法，通过将节点投影到低频拉普拉斯特征空间进行图降维并运行线性UCB，在奖励仅近似平滑且特征空间含噪的条件下给出了区分动作回归偏差与候选集残差变化的结构特定遗憾界，并在有利几何条件下恢复Õ(k√T)的最优速率。

    

    具有图结构臂的上下文老虎机问题广泛存在于推荐系统、引用检索和社交广告等应用中，图结构可以帮助识别紧凑的奖励表示。我们提出了GraphDR-LinUCB算法，该方法将节点指示向量投影到k维低频拉普拉斯特征空间，并在降维后的空间中运行线性UCB算法。我们的遗憾界将已播放动作上的回归偏差与候选集内的残差变化分离开来。相关分析表明，在有效范数界条件下，利用可观测的占用度与对比几何，可以确定被舍弃的奖励成分何时产生的损失小于最坏情形下随T线性增长的惩罚。谱扰动界刻画了奖励平滑性失配和图估计误差的影响，而在有利的几何条件下可以恢复Õ(k√T)的速率。我们还在给定秩的情况下建立了残差尺度自适应性，并通过下界识别出候选宽度与特征空间误差所造成的障碍。

    arXiv:2606.27917v2 Announce Type: replace  Abstract: Contextual bandits with graph-structured arms arise in recommendation, citation retrieval, and social advertising, where graph structure can help identify a compact reward representation. We propose GraphDR-LinUCB, which projects node indicators onto a $k$-dimensional low-frequency Laplacian eigenspace and runs linear UCB in the reduced space. Our regret bounds separate regression bias along played actions from residual variation within candidate sets. The resulting analysis shows when discarded reward components incur less than a worst-case linear-in-$T$ penalty, using observable occupancy and contrast geometry under valid norm bounds. Spectral perturbation bounds account for reward-smoothness mismatch and graph-estimation error, while favorable geometry recovers the $\widetilde{O}(k\sqrt{T})$ rate. We also establish residual-scale adaptation at a supplied rank and lower bounds identifying candidate-width and eigenspace-error obstru
    
[^304]: 支持约束强化学习无需真实世界经验即可实现真实世界策略改进

    Support-Constrained RL Enables Real-World Policy Improvement without Real-World Experience

    [https://arxiv.org/abs/2606.27475](https://arxiv.org/abs/2606.27475)

    提出SCORE框架，通过将仿真中的强化学习约束在真实数据预训练的生成策略支持范围内，无需昂贵的真实世界训练即可安全地改进真实机器人策略。

    

    基于真实世界数据训练的机器人往往不够精确、速度缓慢且易受干扰而变得脆弱。使用强化学习（RL）改进这些策略是一种有吸引力的替代方案，但这一过程通常需要在真实世界中进行代价高昂的训练。改为在仿真中执行策略改进则提供了一种成本远低的替代方案，但仿真中无约束的强化学习可能会利用接触和动力学模型的不匹配，导致无法迁移到真实硬件上的不安全行为。此外，常见的正则化方法可能因过度约束于不完美的行为先验而限制了策略改进。在这项工作中，我们提出了支持约束跨域强化学习（SCORE），这是一个真实-仿真-真实的框架，它在仿真中将强化学习约束在基于真实数据预训练的生成式策略的支持范围附近。我们通过流引导来实现这一约束，将SCORE限制为通过基础策略的各个模式进行探索，从而确保……

    arXiv:2606.27475v2 Announce Type: replace-cross  Abstract: Robots trained on real world data tend to be imprecise, slow, and brittle to perturbations. Improving these policies with reinforcement learning (RL) is an appealing alternative, but this process often requires expensive training in the real world. Performing policy improvement in simulation instead provides a far cheaper alternative, but unconstrained RL in simulation can exploit contact and dynamics mismatches, resulting in unsafe behaviors that do not transfer to hardware. Common forms of regularization can furthermore limit improvement by overconstraining to an imperfect behavior prior. In this work, we propose Support-Constrained Off-Domain REinforcement (SCORE), a real-to-sim-to-real framework that constrains RL in simulation to stay near the support of a generative policy pretrained on real data. We instantiate this constraint through flow steering, restricting SCORE to explore through modes of the base policy, which ens
    
[^305]: 使用SamAdams变步长和位置自适应朗之万动力学的加速采样方法

    Accelerated sampling using SamAdams variable timesteps and position-adaptive Langevin dynamics

    [https://arxiv.org/abs/2606.26881](https://arxiv.org/abs/2606.26881)

    本文提出了一种结合自适应步长和方向性摩擦的加速朗之万采样方法，在保持采样精度的同时显著提高计算效率。

    

    我们提出了一种基于两种互补机制的加速朗之万采样方法：\emph{SamAdams}自适应步长方法，通过松弛刚度监测器自动缩小相空间刚性区域的有效积分步长；以及\emph{位置自适应朗之万}（PAL）动力学，该方法将摩擦集中在局部力方向，同时保持正则分布作为精确不变测度。由此产生的组合方案（SA-PAL）在一个回文积分器中实现，该积分器通过适当组织积分步骤并利用PAL摩擦张量的秩一加标量结构，每次迭代仅需一次力评估。我们在多种模型问题上测试了该方法：Rosenbrock函数、薄熵通道、Mueller-Brown势能以及一个具有稀疏诱导收缩先验的贝叶斯参数化问题。

    arXiv:2606.26881v1 Announce Type: cross  Abstract: We introduce an accelerated Langevin-based sampling method that is based on two complementary devices: \emph{SamAdams} adaptive timestepping, which automatically shrinks the effective integration step in stiff regions of phase space using a relaxed stiffness monitor, and \emph{position-adaptive Langevin} (PAL) dynamics, which concentrates friction along the local force direction while preserving the canonical distribution as the exact invariant measure. The resulting combined scheme (SA-PAL) is implemented in a palindromic integrator which requires only one force evaluation per iteration through suitable organisation of the integration steps and by exploiting the rank-one-plus-scalar structure of the PAL friction tensor. We test the method on various model problems: the Rosenbrock function, a thin entropic channel, the Mueller-Brown potential, and a Bayesian parameterisation problem with a sparsity-inducing shrinkage prior. On the Rose
    
[^306]: 可微分Atari VCS：一个用于可解释AI的复杂且完全已知的机制

    A Differentiable Atari VCS: A Complex, Fully Known Mechanism for Explainable AI

    [https://arxiv.org/abs/2606.22447](https://arxiv.org/abs/2606.22447)

    该论文构建了两个与原版模拟器比特级完全一致的可微分Atari 2600模拟器，发现SOFT-STE梯度方法虽然精确率高（约92%）但召回率极低（仅1.9%-3.0%），而基于路径锁定轨迹的精确差分方法可将召回率大幅提升至59.5%-64.7%。

    

    我们使用两个独立构建的可微分Atari 2600模拟器——基于Julia语言的jutari和基于JAX框架的jaxtari——来研究解释准确性问题。这两个模拟器运行原版游戏ROM。经过标准ALE启动流程后，在固定动作流条件下，两个模拟器在全部64个测试游戏中与xitari实现了比特级完全一致，RAM状态在30帧内保持一致，像素在60帧内保持一致。我们证明了SOFT-STE方法在保持精确前向执行的同时能够提供替代梯度，而精确干预则提供了独立的参照基准。我们在来自10个游戏的30个场景中测试了所有不同RAM单元的有序配对。在1至64帧的时间跨度上，SOFT-STE达到了约92%的精确率，但召回率仅为1.9%至3.0%，原因是分支、计算地址和位运算会阻断这些梯度。基于路径锁定轨迹的精确差分加上边界项的方法，在1帧时达到64.7%的召回率，在64帧时达到59.5%的召回率。在1帧条件下，对54.9%的单元敏感配对的预测是完全精确的。

    arXiv:2606.22447v2 Announce Type: replace  Abstract: We study explanation accuracy with two independent differentiable Atari 2600 emulators: jutari in Julia and jaxtari in JAX. They run original ROMs. After standard ALE boot, both match xitari bit-exactly in all 64 tested games with a fixed action stream. RAM matches over 30 frames and pixels over 60 frames. We prove that SOFT-STE preserves exact forward execution while supplying surrogate gradients. Exact interventions provide an independent reference. We test all ordered pairs of distinct RAM cells across 30 scenes from 10 games. Over horizons of 1 to 64 frames, SOFT-STE achieves about 92 percent precision but only 1.9 to 3.0 percent recall. Branches, computed addresses, and bit operations block these gradients. Exact differences along path-locked traces plus boundary terms reach 64.7 percent recall at 1 frame and 59.5 percent at 64 frames. At 1 frame, predictions are exact for 54.9 percent of unit-sensitive pairs. Exact traces expla
    
[^307]: 用于贝叶斯混合模型的变分共识蒙特卡洛方法

    Variational Consensus Monte Carlo for Bayesian Mixture

    [https://arxiv.org/abs/2606.19643](https://arxiv.org/abs/2606.19643)

    该论文提出将变分共识蒙特卡洛方法扩展至过度拟合的贝叶斯混合模型，在联邦学习环境下自动推断簇数量和所有模型参数，从而在医疗数据无法跨节点共享的隐私约束下实现分布式贝叶斯后验推断。

    

    受健康数据的隐私性、敏感性以及共享限制的启发，我们提出了一个在联邦学习环境下（即数据无法在计算节点之间完全共享或汇总时）进行贝叶斯混合模型推断的完整流程。我们采用共识蒙特卡洛（CMC）方法，在每个数据孤岛内独立运行MCMC算法来估计局部后验分布，然后将这些分布聚合以近似完整数据的后验分布。Rabinovich、Angelino和Jordan（2015）提出的变分CMC方法将聚合步骤表述为一个变分推断问题，但他们应用于混合模型时假设簇的数量和关键混合参数是已知的。我们的主要方法学贡献是：(i) 将变分CMC扩展至过度拟合的贝叶斯混合模型，能够推断簇的数量以及所有模型参数，而无需...

    arXiv:2606.19643v2 Announce Type: replace-cross  Abstract: Motivated by the privacy, sensitivity and sharing limitations of health data, we present a comprehensive pipeline for inference of Bayesian mixture models within a federated learning setting, i.e. when data cannot be fully shared or pooled across compute nodes. We adopt a Consensus Monte Carlo (CMC) approach, in which an MCMC algorithm is run independently within each data silo to estimate local posterior distributions, which are then aggregated to approximate the posterior over the full data. The variational CMC approach of Rabinovich, Angelino and Jordan (2015) [1] frames the aggregation step as a variational inference problem, but their application to mixtures assumes the number of clusters and key mixture parameters to be known. Our main methodological contributions are: (i) an extension of variational CMC to over-fitted Bayesian mixture models that infer the number of clusters and all model parameters, without requiring co
    
[^308]: 基于平滑性的PAC-Bayes界去随机化

    Smoothness-Based Derandomization of PAC-Bayes Bounds

    [https://arxiv.org/abs/2606.19105](https://arxiv.org/abs/2606.19105)

    该论文提出了针对平滑损失函数的PAC-Bayes去随机化框架，通过Jensen间隙类的Rademacher复杂度精确量化了从Gibbs预测器到后验均值确定性预测器的泛化代价，得到了以参数雅可比和海森矩阵刻画平坦性的确定性预测器泛化界，并据此设计了实用的正则化器。

    

    我们研究针对平滑损失函数的PAC-Bayes去随机化问题。我们的目标是通过利用损失函数与预测器类的平滑性，获得对确定性预测器以高概率成立的泛化界。我们证明，从Gibbs预测器过渡到后验均值处的确定性预测器具有精确的代价，该代价由Jensen间隙类的泛化间隙给出。我们通过其Rademacher复杂度来控制该类，从而得到确定性预测器的界，其中涉及的平坦性量以得分映射的参数雅可比矩阵和海森矩阵表示。该框架既适用于有界也适用于无界的平滑损失函数，并且我们将结果专门化到线性预测器和平滑神经网络。最后，理论中出现的雅可比与海森量启发了一个实用的正则化器。对于BatchNorm网络，我们用重采样来计算该正则化器。

    arXiv:2606.19105v3 Announce Type: replace  Abstract: We study PAC-Bayes derandomization for smooth loss functions. Our goal is to obtain generalization bounds that hold with high probability for deterministic predictors by exploiting smoothness properties of both the loss and the predictor class. We show that passing from the Gibbs predictor to the deterministic predictor at the posterior mean has a precise cost, given by the generalization gap of the Jensen gap class. We control this class through its Rademacher complexity, leading to bounds for deterministic predictors that involve flatness quantities expressed in terms of parameter Jacobians and Hessians of the score map. The framework applies to both bounded and unbounded smooth loss functions, and we specialize the results to linear predictors and smooth neural networks. Finally, the Jacobian and Hessian quantities appearing in the theory motivate a practical regularizer. For BatchNorm networks, we compute this regularizer with re
    
[^309]: 利用能量特征进行基于深度学习的表面分类：跨三个独立数据集的对比分析

    Leveraging Energy Features for Surface Classification with Deep Learning: A Comparative Analysis Across Three Independent Datasets

    [https://arxiv.org/abs/2606.18698](https://arxiv.org/abs/2606.18698)

    本研究证明能量衍生特征可有效用于移动机器人表面分类，在三个独立公开数据集上，经自动调优的深度学习模型（以卷积神经网络表现最佳）取得了超越先前报告的准确率。

    

    基于能量的方法在移动机器人表面分类中仍是一种研究相对不足的方法，尽管其在受限环境中已展现出可观的效果。本研究评估了将能量衍生特征作为独立分类模态或作为惯性数据补充输入的可行性。研究在三个公开可用的数据集上进行了全面评估，在自动超参数调优和输入序列长度优化的条件下，比较了多种现代深度学习架构的性能，包括循环神经网络、卷积神经网络、仅编码器Transformer以及Mamba状态空间模型。这些模型在所有评估的数据集上均取得了高于先前报告值的准确率，其中卷积神经网络获得了最高的整体性能。当仅依赖基于能量的特征时，模型达到了分类……（原文摘要在此处被截断）

    arXiv:2606.18698v2 Announce Type: replace-cross  Abstract: The energy-based method remains a comparatively underexamined approach for surface classification in mobile robotics, despite promising results in constrained environments. This study evaluated the viability of using energy-derived features as either a standalone classification modality or as supplementary input to inertial data. A comprehensive evaluation was conducted across three publicly available datasets, comparing the performance of modern deep learning architectures including recurrent neural networks, convolutional neural networks, encoder-only transformers, and Mamba state-space models, under automated hyperparameter tuning and input sequence length optimization. The models achieved higher accuracy than previously reported values on all evaluated datasets, with the convolutional neural network yielding the highest overall performance. When relying exclusively on energy-based features, the models attained classificatio
    
[^310]: 基于序数相似度的可扩展且可解释的表征对齐

    Scalable and Interpretable Representation Alignment with Ordinal Similarity

    [https://arxiv.org/abs/2606.16379](https://arxiv.org/abs/2606.16379)

    该论文提出基于序数一致性的三元组（TSI）和四元组（QSI）相似度指数，构建了一个本质可解释、对异常值鲁棒且计算高效可扩展的表征对齐评估框架，并证明了TSI与互最近邻局部邻域对齐之间的形式等价关系。

    

    评估表征相似度是表征学习的基础。然而，现有指标存在显著局限性：由于基线漂移而缺乏可解释性，对异常值缺乏鲁棒性，且在大规模数据集上计算上难以处理，从而迫使其依赖启发式近似方法。为解决这些问题，我们开发了一个序数相似度框架，并通过三元组相似度指数（TSI）和四元组相似度指数（QSI）加以实现，该框架通过量化序数关系的一致性来衡量对齐程度。我们从理论上证明了该公式本质上具有可解释性、对异常值具有鲁棒性且计算高效。最后，我们建立了TSI与由互最近邻衡量的局部邻域对齐之间的形式等价关系。在实证方面，我们验证了这些特性，并表明序数相似度为衡量表征对齐提供了一种可扩展的方法，使从业者能够……

    arXiv:2606.16379v3 Announce Type: replace  Abstract: Evaluating representation similarity is fundamental to representation learning. However, existing metrics suffer from significant limitations: they lack interpretability due to shifting baselines, lack robustness to outliers, and are computationally intractable for large datasets, forcing reliance on heuristic approximations. To address this, we develop an ordinal-similarity framework, instantiated by the Triplet (TSI) and Quadruplet (QSI) Similarity Indices, which measure alignment by quantifying the consistency of ordinal relationships. We theoretically demonstrate this formulation is inherently interpretable, robust to outliers, and computationally efficient. Finally, we establish a formal equivalence between TSI and local neighborhood alignment, measured by Mutual Nearest Neighbors. Empirically, we validate these properties and show that ordinal similarity offers a scalable approach to measuring alignment, enabling practitioners 
    
[^311]: 基于谱分箱与子域条件扩散的高超声速边界层生成

    Hypersonic Boundary Layer Generation via Spectral Binning and Subdomain-wise Conditional Diffusion

    [https://arxiv.org/abs/2606.15023](https://arxiv.org/abs/2606.15023)

    该论文提出一种结合按壁面法向子域划分的条件扩散模型与有界分箱谱功率损失的概率框架，能够以壁面观测为条件生成马赫数6至8的高超声速湍流库埃特流三维流场，同时保持法向连续性、脉动强度与谱保真度。

    

    我们提出了一种基于条件扩散模型的概率框架，用于以壁面观测为条件生成高超声速湍流库埃特流动的三维状态。流场被划分为沿壁面法向的子域，一个以高度和马赫数为条件的单一解释性扩散模型针对 $M=6,7,8$ 联合训练，以顶部壁面的瞬时平面为条件，对每个子域的速度、密度、压力和温度场进行采样。各子域通过自上而下的修复方法组合成完整体积，该方法从被条件约束的壁面开始，并将每个新生成的平面向独立生成子域的统计特性进行校准，从而同时保持了壁面法向的连续性和脉动强度。为提高谱保真度，我们引入了一种有界分箱谱功率（BSP）损失，该损失在整个扩散噪声调度过程中保持数值稳定。

    arXiv:2606.15023v2 Announce Type: replace-cross  Abstract: We propose a probabilistic framework for generating the three-dimensional state of hypersonic turbulent Couette flow conditioned on wall observations, based on a conditional diffusion model. The flowfield is divided into wall-normal subdomains, and a single height- and Mach-conditioned Elucidating Diffusion Model (EDM), trained jointly for $M=6,7,8$, samples the velocity, density, pressure and temperature fields of each subdomain conditioned on the instantaneous top-wall plane. The subdomains are composed into full volumes by a top-down inpainting that starts at the conditioned wall and calibrates each new plane towards the statistics of independently generated subdomains, which preserves both the wall-normal continuity and the fluctuation intensities. To improve the spectral fidelity, we introduce a bounded binned spectral-power (BSP) loss that remains numerically stable across the diffusion noise schedule. Evaluated on held-o
    
[^312]: 个体行为的隐式神经表示

    Implicit Neural Representations of Individual Behavior

    [https://arxiv.org/abs/2606.12200](https://arxiv.org/abs/2606.12200)

    提出Behavioral INR，一种自监督生成模型，将视觉领域的隐式神经表示适配到行为领域，把策略表示为由片段级潜在变量通过FiLM层调制的状态-动作函数，从而在无标签的混合行为数据中实现无监督的策略表示学习与策略身份推断。

    

    我们研究从无标签的多策略行为数据中进行策略表示学习。每个轨迹片段由一个固定策略生成，但策略标签不可用。这种场景出现在机器人自由玩耍、演示、游戏、赛车以及其他异构行为混合且无标注的数据集中。我们提出了Behavioral INR，一种将视觉领域中的隐式神经表示（INR）适配到行为领域的自监督生成模型。Behavioral INR不是将坐标映射到RGB值，而是将策略表示为一个状态-动作函数，即把状态映射到后续动作。一个片段级的潜在变量通过FiLM层对该函数进行调制，从而产生策略之上的生成先验，并允许在无监督条件下推断策略身份。由于INR将每个数据点视为来自某个底层函数的样本，同一模型能够自然地适应不同的片段长度和不同的采样粒度……

    arXiv:2606.12200v2 Announce Type: replace-cross  Abstract: We study policy representation learning from unlabeled multi-policy behavioral data. Each episode is generated by a fixed policy, but policy labels are unavailable. This setting appears in robotics play, demonstrations, games, racing, and other datasets where heterogeneous behaviors are mixed without annotations. We introduce Behavioral INR, a self-supervised generative model that adapts implicit neural representations (INRs) from vision to behavior. Instead of mapping coordinates to RGB values, Behavioral INR represents a policy as a state-action function mapping states to subsequent actions. An episode-level latent modulates this function through FiLM layers, yielding a generative prior over policies and allowing policy identity to be inferred without supervision. Because INRs treat each datapoint as samples from an underlying function, the same model naturally accommodates variable episode lengths and different sampling gran
    
[^313]: CryoProt：一个在冷冻电镜密度图上进行跨盒子交互的蛋白质预训练框架

    CryoProt: A Protein Pretraining Framework with Cross-Box Interactions on Cryo-EM Density Maps

    [https://arxiv.org/abs/2606.00955](https://arxiv.org/abs/2606.00955)

    CryoProt是一个面向冷冻电镜密度图的蛋白质预训练框架，通过基于多头潜在注意力的编码器在共享潜在空间中建模跨盒子交互，从而捕捉密度图的全局结构上下文并支持蛋白质性质预测任务。

    

    尽管冷冻电镜密度图的可用性日益增长，但如何有效利用它们进行蛋白质表示仍然具有挑战性。首先，当前方法缺乏一个专为冷冻电镜密度图设计的、面向蛋白质相关性质预测的通用蛋白质预训练框架。其次，现有方法通常将密度图分割为局部盒子区域并独立建模，忽略了跨盒子的交互作用，而这些交互对于捕捉冷冻电镜密度图中的全局结构上下文至关重要。为应对这些挑战，我们提出了CryoProt，一个专为冷冻电镜密度图设计的蛋白质预训练框架。CryoProt引入了基于多头潜在注意力（MLA）的Map Encoder，盒子级表示通过共享潜在空间进行交互，从而能够显式建模密度图内部的跨盒子依赖关系。此外，我们采用了多任务预训练（摘要在此处截断）。

    arXiv:2606.00955v2 Announce Type: replace  Abstract: Despite the growing availability of cryo-electron microscopy (cryo-EM) density maps, effectively leveraging them for protein representation remains challenging. First, current methods lack a general-purpose protein pretraining framework tailored for cryo-EM density maps, designed for protein-related property prediction. Second, existing approaches typically partition density maps into local box regions and model them independently, overlooking interactions across boxes which are essential for capturing global structural context in cryo-EM density map. To address these challenges, we propose CryoProt, a protein pretraining framework designed for cryo-EM density maps. CryoProt introduces a Map Encoder based on multi-head latent attention (MLA), where box-level representations interact through a shared latent space, enabling explicit modeling of cross-box dependencies within the density map. Furthermore, we adopt a multi-task pretrainin
    
[^314]: 隐性学习是一种LoRA伪影

    Subliminal Learning is a LoRA Artifact

    [https://arxiv.org/abs/2606.00831](https://arxiv.org/abs/2606.00831)

    本文揭示了隐性学习现象——即模型通过无害数据向其他模型传递行为特征——实际上是LoRA微调的伪影，其传递强度与LoRA秩呈倒U型关系，在全量微调下消失，且高度依赖于微调和评估时的上下文。

    

    隐性学习是一种语言模型能够通过看似无害的数据向其他模型传递行为特征的现象。在隐性学习中，具有某种行为特征（例如对猫的痴迷）的教师模型，可以将这种对猫的痴迷传递给仅通过教师模型生成的数字序列进行微调的学生模型。在本文中，我们提出问题：这种意想不到的行为传递是如何发生的？我们证明隐性学习是一种LoRA伪影。当隐性学习发生时，行为传递与LoRA秩之间呈倒U型关系；在全量微调下该现象会消失。我们还证明隐性学习高度依赖于微调和评估期间所见的上下文。例如，在微调期间使用默认系统提示词（"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."）的Qwen模型在生成时不会表现出隐性学习……

    arXiv:2606.00831v2 Announce Type: replace  Abstract: Subliminal learning is a phenomenon where language models can transmit behavioral traits to other models through seemingly innocuous data (Cloud et al., 2025). In subliminal learning, a teacher model with a behavioral trait (e.g. obsession with cats) can transmit this cat obsession to a student model finetuned only on numerical sequences generated by the teacher. In this paper, we ask: how does this unexpected behavioral transmission occur? We show that subliminal learning is a LoRA artifact. When subliminal learning occurs, transmission has an inverted U-shaped relationship with LoRA rank; it also disappears with full finetuning. We show that subliminal learning is highly dependent on the context seen during finetuning and evaluation. For example, a Qwen model with the default system prompt during finetuning ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.") does not show subliminal learning during generation w
    
[^315]: 带层归一化的循环Transformer被证明可以学习幂法

    Looped Transformers with Layer Normalization Provably Learn the Power Method

    [https://arxiv.org/abs/2606.00605](https://arxiv.org/abs/2606.00605)

    本文证明带层归一化的循环线性Transformer在仅通过主成分预测任务训练后，经梯度下降会收敛到实现幂法的解，每个自注意力层对应一次幂迭代，揭示了此类模型的“算法隐式偏差”。

    

    Transformers在广泛的应用中取得了显著的成功，越来越多的研究表明，其部分优势来自于学习和执行算法程序的能力。然而，我们对transformer如何学习这类算法的理解仍然有限，尤其是在存在层归一化（LN）的情况下。在这项工作中，我们研究主成分预测，将其作为理解带层归一化的transformer训练动态的具体测试平台。我们证明了一个带层归一化的循环线性transformer，在梯度下降训练下，会收敛到一个实现幂法的解，其中每个自注意力层执行一次幂迭代。值得注意的是，该模型仅针对主成分预测任务进行训练，而并非被明确监督去实现幂法。因此，我们的发现揭示了带层归一化的循环transformer的一种“算法隐式偏差”：主成分预测……

    arXiv:2606.00605v2 Announce Type: replace  Abstract: Transformers have achieved remarkable success across a wide range of applications, and a growing body of work suggests that part of their strength comes from their ability to learn and execute algorithmic procedures. However, our understanding of how transformers learn such algorithms remains limited, especially in the presence of layer normalization (LN). In this work, we study principal component prediction as a concrete testbed for understanding the training dynamics of transformers with LN. We prove that a looped linear transformer with LN, trained by gradient descent, converges to a solution that implements the power method, with each self-attention layer performing one power iteration. Notably, the model is trained only for principal component prediction, rather than being explicitly supervised to implement the power method. Our finding thus reveals an "algorithmic implicit bias" of looped transformers with LN: principal-compon
    
[^316]: 面向大语言模型对齐的差分隐私偏好数据合成

    Differentially Private Preference Data Synthesis for Large Language Model Alignment

    [https://arxiv.org/abs/2605.30808](https://arxiv.org/abs/2605.30808)

    该论文提出DPPrefSyn算法，在差分隐私保证下从私有数据中学习Bradley-Terry偏好模型，并结合公开提示合成高质量偏好数据，从而实现隐私保护的大语言模型偏好对齐。

    

    偏好对齐是大语言模型（LLM）后训练的关键步骤，旨在确保模型输出与人类价值观保持一致。然而，在真实的人类偏好数据上进行后训练会引发隐私问题，因为这些数据集通常包含敏感的用户提示和人类判断。为解决这一问题，我们提出了DPPrefSyn，一种用于生成差分隐私（DP）合成偏好数据的新颖算法，以实现隐私保护的偏好对齐。DPPrefSyn是一个建立在Bradley-Terry偏好模型和成对人类偏好数据内在几何结构之上的原则性框架。它首先从私有数据中学习潜在的偏好模型并提供形式化的差分隐私保证，然后利用学习到的模型结合公开提示来合成高质量的偏好数据。该算法利用各聚类奖励模型之间共享的线性结构，有效捕捉数据的异构特性。

    arXiv:2605.30808v2 Announce Type: replace-cross  Abstract: Preference alignment is a crucial post-training step for large language models (LLMs) to ensure their outputs align with human values. However, post-training on real human preference data raises privacy concerns, as these datasets often contain sensitive user prompts and human judgments. To address this, we propose DPPrefSyn, a novel algorithm for generating differentially private (DP) synthetic preference data to enable privacy-preserving preference alignment. DPPrefSyn is a principled framework grounded in the Bradley-Terry preference model and the intrinsic geometric structure of pairwise human preference data. It first learns an underlying preference model from private data with formal differential privacy guarantees, and then leverages the learned model together with public prompts to synthesize high-quality preference data. It exploits the shared linear structure of per-cluster reward models to effectively capture heterog
    
[^317]: 深度网络会遗忘初始化吗？从遗忘时间视角看实用归纳偏置

    Do Deep Networks Forget Initialization? A Forgetting-Time View of Practical Inductive Bias

    [https://arxiv.org/abs/2605.29152](https://arxiv.org/abs/2605.29152)

    该论文提出“初始化记忆”概念，通过实验揭示低学习率SGD在训练后仍保留初始化偏置（测试准确率可相差26.5个百分点），而Adam系列优化器以及配合大学习率和显式L2范数控制的SGD则能基本消除这种对初始化的依赖。

    

    随机初始化的神经网络会在函数上诱导出一个先验，但实际使用的预测器只有经过训练后才产生。我们追问这种初始偏置有多少能在训练流程中得以保留。为了使该问题可测量，我们引入了“初始化记忆”这一概念：即验证集选出的预测器对随机初始化尺度的依赖程度。我们在BatchNorm ResNet 9/56/110（CIFAR-10）和NanoGPT（OpenWebText）上进行了受控实验，在这些实验中，初始化记忆已经能清晰地区分不同的训练机制。低学习率的SGD在实现插值的同时仍然记得其初始化：ResNet-9在批量大小b=128时，尽管训练准确率≥99.5%，但不同初始化尺度下的测试准确率差异可达26.5个百分点。相比之下，Adam系列优化方法在很大程度上消除了这种依赖。当较大的学习率与显式的L2范数控制相结合时，SGD也可以被训练得“遗忘”初始化。

    arXiv:2605.29152v2 Announce Type: replace  Abstract: Randomly initialized neural networks induce a prior over functions, but the predictor used in practice is produced only after training. We ask how much of this initial bias survives the training pipeline. To make the question measurable, we introduce initialization memory: the dependence of the validation-selected predictor on the scale of the random initialization. We perform controlled experiments on BatchNorm ResNet 9/56/110 (CIFAR-10) and NanoGPT (OpenWebText) where initialization memory already sharply separates training regimes. Low-learning-rate SGD interpolates while still remembering its initialization: ResNet-9 with batch size $b=128$, test accuracy varies by $26.5$ percentage points across initialization scales despite $\ge99.5\%$ training accuracy. In contrast, Adam-family methods largely erase the dependence. SGD can also be made to forget when larger learning rates are paired with explicit $L_2$ norm control. We interpr
    
[^318]: 一种面向可解释性设计图神经网络的广义吉洪诺夫层

    A Generalized Tikhonov Layer for Interpretable-by-design Graph Neural Networks

    [https://arxiv.org/abs/2605.28578](https://arxiv.org/abs/2605.28578)

    本文提出了一种在设计上即具备可解释性的图神经网络层——吉洪诺夫层，其学习到的节点重要性得分与多项式参数能够直接揭示预测结果依赖的是节点自身特征还是局部图拓扑结构。

    

    我们提出了吉洪诺夫层，这是一种在设计上即具备可解释性的图神经网络层：训练完成后，其学习到的参数能够揭示模型在预测时利用了哪些节点特征以及图拓扑的哪些方面。在实践中，该层的传播矩阵具有闭式形式 R = (p(L)+Q)^{-1}Q，其中 L 是归一化图拉普拉斯矩阵，Q = diag(q_1,…,q_n) 是由正的节点重要性得分构成的可学习对角矩阵，而 p(·) 是一个可学习多项式。对于任意输入特征 x，该层的输出 Rx 恰好是广义图吉洪诺夫问题的精确最小化解，该问题在节点级数据保真度与拓扑驱动的正则化惩罚之间进行权衡。学习到的 {q_i, p} 参数对构成了内置的解释：较大的 q_i 表明节点 i 自身的特征主导了预测，而较小的 q_i 则表示模型依赖于局部图拓扑；多项式 p 的形状则揭示了模型利用的是同质性还是异质性（摘要在此处截断）。

    arXiv:2605.28578v2 Announce Type: replace  Abstract: We propose the Tikhonov layer, a graph neural network layer that is interpretable by design: once trained, its learned parameters reveal which node features and which aspects of the graph topology were leveraged for prediction. In practice, the layer's propagation matrix takes the closed-form $R = (p(L)+Q)^{-1}Q$, where $L$ is the normalized graph Laplacian, $Q = diag(q_1,\ldots,q_n)$ a learnable diagonal matrix of positive node-importance scores, and $p(\cdot)$ a learnable polynomial. For any input feature $x$, the layer output $Rx$ is the exact minimizer of a generalized graph Tikhonov problem that trades off node-level data fidelity against a topology-driven regularization penalty. The learned pair ${{q_i},p}$ constitutes a built-in explanation: large $q_i$ indicates that node $i$'s own features drive the prediction, while small $q_i$ signals reliance on the local graph topology; the shape of $p$ reveals whether homophily, heterop
    
[^319]: SmartIterator：用于监督无监督数据分组的可视分析工作流

    SmartIterator: Visual Analytics Workflows for Supervising Unsupervised Data Grouping

    [https://arxiv.org/abs/2605.28219](https://arxiv.org/abs/2605.28219)

    SmartIterator是一种可视分析方法，通过交互式追踪组在多组参数设置下如何持续、分裂与合并，实现无监督分组多轮运行结果的系统性比较探索，从而发现整体统计指标无法揭示的局部差异。

    

    诸如聚类、社区发现和主题建模等对数据项进行分组的无监督方法，通常通过汇总统计和启发式方法（如肘部法则）搜索“最优”参数设置来进行调优。整体结果的统计信息可能会掩盖只有在详细比较不同运行结果时才会显现的发现，例如一小组与其余数据项差异显著的数据组。我们提出了SmartIterator（SI），这是一种用于对多次运行结果进行系统性比较探索的通用可视分析方法。SI将跨一系列参数设置的有序结果序列作为分析对象，将沿该序列的质量度量与组如何持续、分裂和合并的交互式可视化追踪相结合，并结合不同运行中各组之间的相似性度量以及面向特定领域的分组视图。我们在六个[领域]中实例化了该方法。

    arXiv:2605.28219v2 Announce Type: replace-cross  Abstract: Unsupervised methods that group data items, such as clustering, community detection, and topic modeling, are commonly tuned by searching for an ``optimal'' parameter setting with summary statistics and heuristics such as the elbow method. Statistics of a whole result can hide findings that appear only when the results of different runs are compared in detail, for example a small group of items that differ strongly from the rest. We present \emph{SmartIterator}~(SI), a general visual analytics approach to the systematic comparative exploration of the results of multiple runs. SI takes an ordered sequence of results across a range of parameter settings as the object of analysis. It combines quality metrics along this sequence with interactive visual tracing of how groups persist, split, and merge, with similarities between groups from different runs, and with domain-specific views of the groups. We instantiate the approach in six
    
[^320]: CurveRL：面向大语言模型推理的原则性分布感知上下文重加权方法

    CurveRL: Principled Distribution-Aware Context Reweighting for LLM Reasoning

    [https://arxiv.org/abs/2605.24331](https://arxiv.org/abs/2605.24331)

    该论文将RLVR中的提示重加权形式化为效用泛函的泛函导数，建立了涵盖REINFORCE和GRPO的统一最优性框架，并提出基于分位数坐标变换的CurveRL方法，根据通过率的秩和密度而非绝对值进行分布感知重加权，从而提升大语言模型的推理能力。

    

    arXiv:2605.24331v2 公告类型：替换 摘要：在带有可验证奖励的强化学习（RLVR）中，上下文或提示级别的重加权已成为提升大语言模型推理能力的核心算法手段，然而决定何为最优加权的原理仍缺乏深入理解。我们通过将提示重加权表述为在通过率函数空间中定义的效用泛函的泛函导数来填补这一空白，从而得到一个统一的最优性框架，该框架能够涵盖现有方案，包括 REINFORCE 和 GRPO。基于这一最优性框架，我们提出了一种基于分位数坐标变换的分布感知提示重加权方法，称为 CurveRL，其中分配给每个提示的权重不取决于通过率的绝对值，而是取决于其秩和密度，以反映学习动态中通过率的分布结构。在多个基准测试上的大量实验……

    arXiv:2605.24331v2 Announce Type: replace  Abstract: Context or prompt-level reweighting has emerged as a central algorithmic lever in Reinforcement Learning with Verified Rewards (RLVR) for improving the reasoning capability of large language models, yet the principle determining what constitutes an optimal weighting remains poorly understood. We address this gap by formulating prompt reweighting as a functional derivative of a utility functional defined in the pass-rate function space, yielding a unified optimality framework that accommodates existing schemes, including REINFORCE and GRPO. Building on this optimality framework, we propose a distribution-aware prompt reweighting approach, called CurveRL, based on a quantile coordinate transform, in which the weight assigned to each prompt depends not on the absolute value of pass rates but on its rank and density to reflect the distributional structure of the pass rates in the learning dynamics. Extensive experiments across multiple b
    
[^321]: 通过大语言模型引擎集成实现O-RAN中的高级AI服务供给

    Advanced AI Service Provisioning in O-RAN through LLM Engine Integration

    [https://arxiv.org/abs/2605.23809](https://arxiv.org/abs/2605.23809)

    该论文提出一种“双脑”架构，由Non-RT RIC中的LLM编排器将运营商意图转化为经验证的任务规范并配置预验证的xApp，配合自动化ML引擎NeuralSmith训练轻量级分类器，实现O-RAN中AI服务安全、自动化的快速供给。

    

    开放无线接入网允许人工智能以xApp和rApp的形式在无线接入网内部运行，然而创建此类应用（选择数据、训练模型、将其连接到控制动作并安全部署）仍然缓慢且在很大程度上依赖人工。大语言模型擅长理解意图，但不适合实时RAN控制所需的快速、确定性推理。我们提出了一种概念验证的“双脑”架构，将两者优势相结合：位于非实时RAN智能控制器中的基于LLM的编排器将运营商意图转化为经过验证的任务规范，并配置固定的、预先验证过的xApp；同时，自动化机器学习引擎NeuralSmith训练xApp所执行的轻量级分类器。验证门会拒绝xApp无法执行的请求，并扣留与意图不匹配的规范。在容器化……（原文摘要在此处截断）

    arXiv:2605.23809v3 Announce Type: replace-cross  Abstract: The Open Radio Access Network (O-RAN) lets Artificial Intelligence (AI) run inside the RAN as xApps and rApps, yet creating such an application (choosing the data, training a model, wiring it to a control action, and deploying it safely) remains slow and largely manual. Large Language Models (LLMs) are good at understanding intents but unsuited to the fast, deterministic inference that real-time RAN control requires. We present a proof-of-concept Dual-Brain architecture that combines both: an LLM-based orchestrator at the Non-Real-Time RAN Intelligent Controller (Non-RT RIC) turns an operator intent into a verified task specification and the configuration of a fixed, pre-verified xApp, while an automated machine learning (ML) engine, NeuralSmith, trains the lightweight classifier the xApp executes. A verification gate rejects requests the xApp cannot execute and holds specifications that do not match the intent. On a containeri
    
[^322]: 精确状态追踪崩溃深度的估计：可辨识性与误差界

    Estimating the Breaking Depth of Exact State Tracking: Identifiability and Error Bounds

    [https://arxiv.org/abs/2605.23024](https://arxiv.org/abs/2605.23024)

    本文证明精确状态追踪的崩溃深度仅依赖于可从数据中拟合的基准误差和单一复合增长率两个参数，并给出显式误差界——正向估计深度时误差大致按比例传播，而反向推断增长率会放大误差。

    

    一个在多步骤中追踪精确状态的语言模型，可能因单次错误步骤而功亏一篑。先前的工作假设每步误差随深度线性增长，并由此推导出一个“崩溃深度”——超过该深度后，在该模型下无误运行的概率将低于选定的阈值水平。我们研究这一深度究竟依赖于哪些因素，以及它能够被估计得多准确。除选定的阈值水平外，该深度仅取决于基准误差和一个单一的复合增长率，且二者均可从数据中拟合得到。这两个输入中的微小误差会使崩溃深度大致按比例（或以更小幅度）移动；而反过来看，从给定的崩溃深度反推增长率，则会放大这些误差。所有给出的界限均为显式形式。

    arXiv:2605.23024v2 Announce Type: replace  Abstract: A language model that tracks an exact state over many steps can be undone by a single wrong step. Earlier work let the per-step error grow linearly with depth and derived a breaking depth, past which, under that model, an error-free run has probability below a chosen level. We study what this depth depends on and how well it can be estimated. Apart from the chosen level, it depends only on the baseline error and a single combined growth rate, and both are fitted to data. Small errors in these two inputs shift the breaking depth roughly in proportion or less. Going the other way, from a given breaking depth back to the growth rate, magnifies them. All bounds are explicit.
    
[^323]: 面向噪声标签环境下神经网络鲁棒训练的损失函数对称化方法

    Symmetrization of Loss Functions for Robust Training of Neural Networks in the Presence of Noisy Labels

    [https://arxiv.org/abs/2605.20347](https://arxiv.org/abs/2605.20347)

    该论文提出了一种将任意多类损失函数唯一分解为对称损失函数与类别不敏感项之和的对称化方法，证明了对称化交叉熵所得到的多类无铰链损失是唯一的多类凸对称损失函数，从而为噪声标签下的鲁棒训练提供了理论保证。

    

    对训练集进行标注不仅往往成本高昂，而且容易出现错误。因此，开发能够应对标签噪声的鲁棒损失函数已成为一个至关重要的问题。对称性条件为此类噪声鲁棒性提供了理论保证。在这项工作中，我们研究了一种对称化方法，该方法源于将任意多类损失函数唯一地分解为一个对称损失函数与一个类别不敏感项之和。值得注意的是，对交叉熵损失进行对称化的特殊情形导致了无铰链损失函数的多类扩展。该损失函数是线性的，但与二类情形不同，它必须具有特定的系数才能满足对称性条件。在适当的假设下，我们证明了这种多类无铰链损失函数是唯一的多类凸对称损失函数。它在多类损失函数中占有重要地位……

    arXiv:2605.20347v3 Announce Type: replace  Abstract: Labeling a training set is not only often expensive but also susceptible to errors. Consequently, the development of robust loss functions to handle label noise has emerged as a problem of great importance. The symmetry condition provides theoretical guarantees for robustness to such noise. In this work, we investigate a symmetrization method that arises from the unique decomposition of any multi-class loss function into a sum of a symmetric loss function and a class-insensitive term. Notably, the special case of symmetrizing the cross-entropy loss leads to a multi-class extension of the unhinged loss function. This loss function is linear, but unlike in the binary case, it must have specific coefficients in order to satisfy the symmetry condition. Under appropriate assumptions, we demonstrate that this multi-class unhinged loss function is the unique convex multi-class symmetric loss function. It holds a significant role among multi
    
[^324]: 面向物理人工智能系统中语义通信的世界模型赋能因果数字孪生

    World Model-Enabled Causal Digital Twins for Semantic Communications in Physical AI Systems

    [https://arxiv.org/abs/2605.16547](https://arxiv.org/abs/2605.16547)

    提出了一种由世界模型驱动的因果数字孪生方法，将闭环物理AI系统的语义通信问题建模为无线比特预算约束下的长期每比特回报最大化，从而联合优化控制效率与通信效率。

    

    语义通信已成为实现面向目标网络的一种有前景的范式。然而，大多数现有的语义通信方案都是针对一次性任务设计的，仅优化瞬时性能，因此无法支持具有物理人工智能（AI）的闭环动态系统——在这类系统中，所传输的语义不仅影响当前的推理结果，还会影响未来的控制动作、状态演化，并最终决定长期任务性能。为填补这一空白，本文研究了具有闭环“感知-通信-推理-控制”架构的物理AI系统的面向目标语义通信。具体而言，语义通信问题被表述为在无线比特预算约束下的长期每比特回报最大化问题，同时兼顾控制效率与通信效率。为求解该问题，本文提出了一种新颖的因果信息……（原文摘要在此处被截断）

    arXiv:2605.16547v2 Announce Type: replace  Abstract: Semantic communication has emerged as a promising paradigm for enabling goal-oriented networking. However, most existing semantic communication solutions are tailored to one-shot tasks and optimize instantaneous performance. Hence, they cannot be used to support closed-loop dynamic systems with physical artificial intelligence (AI), in which the transmitted semantics affect not only the current inference outcome but also future control actions, state evolution, and ultimately long-horizon task performance. To address this gap, this paper investigates goal-oriented semantic communications for physical AI systems with closed-loop sensing-communication-inference-control. In particular, the problem of semantic communications is formulated as a long-term return-per-bit maximization under wireless bit-budget constraints while capturing both control efficiency and communication efficiency. To solve this problem, a novel causal information v
    
[^325]: AQKA：测量预算约束下的主动量子核获取

    AQKA: Active Quantum Kernel Acquisition Under a Shot Budget

    [https://arxiv.org/abs/2605.14672](https://arxiv.org/abs/2605.14672)

    该论文提出AQKA方法，按核元素对训练模型影响的闭式比例（而非均匀地）分配有限测量预算，使方差降至均匀分配的至多2m/(N+1)，大幅节省量子核学习的测量成本。

    

    测量是量子核学习的瓶颈：一个 $N\times N$ 的保真度核需要 $\Theta(N^2S)$ 次电路执行，且每个元素仅在测量噪声范围内被已知。现有的预算节省方法只决定测量哪些元素，并在所选集合内均匀分配测量次数。我们认为测量次数应该跟随学习器，而不是矩阵：每个元素值得分配的精度应与其对训练模型的影响成正比。我们针对核岭回归的训练损失与预测风险以及支持向量机，以闭式形式推导了这种影响，从而给出了明确的逐对分配规则 $s_{ij}\propto|g_{ij}|\sqrt{K_{ij}(1-K_{ij})}$。当存在 $m$ 个活跃的对偶系数时，$N^2$ 个元素对中只有 $O(mN)$ 个是重要的，且一阶方差在训练和预测方面均下降至均匀分配的至多 $2m/(N+1)$ 比例。混入一个小的均匀分配下限使该估计规则变得安全：无论预热质量如何，

    arXiv:2605.14672v3 Announce Type: replace  Abstract: Measurement is the bottleneck of quantum kernel learning: an $N\times N$ fidelity kernel costs $\Theta(N^2S)$ circuit executions, and every entry is known only up to shot noise. Existing budget-savers decide \emph{which} entries to measure and spread shots uniformly inside the chosen set. We argue that shots should follow the learner, not the matrix: an entry deserves precision in proportion to its effect on the trained model. We derive this effect in closed form for the training loss and the prediction risk of kernel ridge regression and for support vector machines, which gives an explicit per-pair allocation $s_{ij}\propto|g_{ij}|\sqrt{K_{ij}(1-K_{ij})}$. With $m$ active dual coefficients only $O(mN)$ of the $N^2$ pairs matter, and the first-order variance falls to at most a fraction $2m/(N+1)$ of uniform, for training and prediction alike. Mixing in a small uniform floor makes the estimated rule safe: whatever the warm-up quality,
    
[^326]: GeomHerd：基于里奇流几何与智能体交互模拟的前瞻性羊群效应量化方法

    GeomHerd: A Forward-looking Herding Quantification via Ricci Flow Geometry on Agent Interactive Simulations

    [https://arxiv.org/abs/2605.11645](https://arxiv.org/abs/2605.11645)

    GeomHerd 通过在智能体交互图上追踪离散 Ollivier-Ricci 曲率并结合单侧 CUSUM 序列检验，从上游前瞻性地检测羊群效应，在基于智能体的市场模拟中以 0.921 的 AUROC 有效区分协调与非协调状态。

    

    羊群效应——即智能体放弃私有信息而采取一致行动——是市场脆弱性的核心驱动因素，也是多智能体系统中涌现协调行为的典型标志。标准诊断方法只能在下游测量羊群效应，其使用的价格相关性统计量只有在协调行为已经影响已实现收益之后才会发生变动。GeomHerd 则改为在智能体交互图上从上游测量协调行为。它只需要可观测的每个智能体的动作流——这正是基于智能体和 LLM 驱动的市场模拟器所提供的场景——并在其上追踪编码智能体间行为相似性的图的离散 Ollivier-Ricci 曲率。对平均曲率 $\bar\kappa_{OR}$ 施加单侧 CUSUM 检验，将该描述性指标转化为序列化的羊群效应警报。在 Cividino-Sornette 连续自旋基于智能体的模型上，曲率得分能够区分协调与非协调状态，AUROC 达到 0.921（95% 置信区间 [0.894, 0.946]）……

    arXiv:2605.11645v2 Announce Type: replace-cross  Abstract: Herding--where agents abandon private information to act as one--is a central driver of market fragility and a hallmark of emergent coordination in multi-agent systems. Standard diagnostics measure it only downstream, using price-correlation statistics that move after coordination has already affected realised returns. GeomHerd instead measures coordination upstream on the agent-interaction graph. It needs only an observable per-agent action stream--the setting supplied by agent-based and LLM-driven market simulators--and on it we track the discrete Ollivier-Ricci curvature of the graph encoding behavioural similarity between agents. A one-sided CUSUM on the mean curvature $\bar\kappa_{OR}$ turns a descriptive index into a sequential herding alarm. On the Cividino-Sornette continuous-spin agent-based model, the curvature score separates coordinating from non-coordinating regimes with an AUROC of 0.921 (95% CI [0.894, 0.946]) ov
    
[^327]: 面向语音增强与分离的预测-生成漂移分解

    Predictive-Generative Drift Decomposition for Speech Enhancement and Separation

    [https://arxiv.org/abs/2605.06189](https://arxiv.org/abs/2605.06189)

    提出SIPS即插即用框架，将采样动力学分解为预测器诱导漂移与基于分数的去噪两部分，其退化无关的干净语音先验可跨预测器与任务复用而无需重训练，从而同时提升语音增强与分离的效果和自然度。

    

    我们提出了语音随机插值先验（SIPS），这是一个即插即用的语音增强与分离框架，它利用生成式的干净语音先验来增强预训练的预测器。基于随机插值方法，我们将采样动力学分解为预测器诱导的漂移和基于分数的去噪组件：预测器引导采样趋向与任务一致的估计，而仅在干净语音上训练的分数模型则提升感知的自然度。与以往通常依赖特定架构条件化、并绑定于特定预测器或退化设置的混合方法不同，SIPS采用了一种与退化方式无关的先验，可以在不同预测器和加性退化任务之间复用而无需重新训练。我们使用SEMamba和FlexIO等最新预测器，在语音增强和语音分离任务上对SIPS进行了评估。在这两项任务中，SIPS持续提升了非侵入式（指标表现）。

    arXiv:2605.06189v3 Announce Type: replace-cross  Abstract: We propose Stochastic Interpolant Prior for Speech (SIPS), a plug-and-play framework for speech enhancement and separation that augments pretrained predictors with a generative clean speech prior. Building on stochastic interpolants, we decompose the sampling dynamics into a predictor-induced drift and a score-based denoising component. The predictor guides sampling toward a task-consistent estimate, while a score model trained exclusively on clean speech promotes perceptual naturalness. Unlike prior hybrid approaches, which typically rely on architecture-specific conditioning and are tied to particular predictors or degradation settings, SIPS employs a degradation-agnostic prior that can be reused across predictors and additive degradation tasks without retraining. We evaluate SIPS on speech enhancement and separation using recent predictors such as SEMamba and FlexIO. Across both tasks, SIPS consistently improves non-intrusiv
    
[^328]: 基于Warp级GPU归约的快速对数域Sinkhorn最优传输

    Fast Log-Domain Sinkhorn Optimal Transport with Warp-Level GPU Reductions

    [https://arxiv.org/abs/2605.00837](https://arxiv.org/abs/2605.00837)

    FastSinkhorn通过对数域Sinkhorn算法与warp级GPU归约技术相结合的原生CUDA实现，实现了数值稳定（支持正则化参数小至10^{-4}）且比现有主流方法快12倍、内存占用仅256 MB的高性能最优传输求解器。

    

    通过Sinkhorn算法求解的熵正则化最优传输（OT）已成为机器学习中的基础工具，然而现有实现要么在小正则化参数下存在数值不稳定性，要么因深度学习框架带来显著开销。我们提出了FastSinkhorn，一个轻量级的原生CUDA实现的对数域Sinkhorn算法，它将warp级shuffle归约与共享内存分块相结合，在不牺牲数值稳定性的前提下实现高GPU利用率。我们的求解器完全在对数域中运行，使得在正则化参数小至 epsilon = 10^{-4} 的情况下也能进行稳健计算，而标准域方法在此情况下会失效。在 n = m = 8192 的稠密OT问题上，我们的实现相比广泛使用的POT库实现了12倍加速，相比GPU加速的PyTorch基线实现了5.9倍加速，同时仅消耗256 MB的GPU内存。我们在（此处摘要截断）上验证了我们的求解器

    arXiv:2605.00837v2 Announce Type: replace  Abstract: Entropic regularized optimal transport (OT) via the Sinkhorn algorithm has become a fundamental tool in machine learning, yet existing implementations either suffer from numerical instability for small regularization parameters or incur significant overhead from deep learning frameworks. We present FastSinkhorn, a lightweight, native CUDA implementation of the log-domain Sinkhorn algorithm that combines warp-level shuffle reductions with shared-memory tiling to achieve high GPU utilization without sacrificing numerical stability. Our solver operates entirely in the log-domain, enabling robust computation for regularization parameters as small as epsilon = 10^{-4} where standard-domain methods fail. On dense OT problems with n = m = 8192, our implementation achieves 12x speedup over the widely-used POT library and 5.9x speedup over GPU-accelerated PyTorch baselines, while consuming only 256 MB of GPU memory. We validate our solver on 
    
[^329]: 通过系统集成推测解码加速强化学习后训练的Rollout生成

    Accelerating RL Post-Training Rollouts via System-Integrated Speculative Decoding

    [https://arxiv.org/abs/2604.26779](https://arxiv.org/abs/2604.26779)

    该论文在开源RL后训练框架NeMo RL中系统集成无损推测解码，支持EAGLE-3、独立草稿模型和MTP头等多种方案，在不改变学习动态的前提下将8B规模rollout生成加速最高1.8倍、整体RL步骤加速最高1.4倍，并验证增益可扩展至30B混合专家模型。

    

    前沿语言模型的强化学习（RL）后训练日益受到自回归rollout生成的瓶颈制约，而大多数rollout加速器都是通过改变采样或优化机制来提升吞吐量。我们介绍了在NeMo RL（一个开源的RL后训练框架，配备vLLM rollout引擎和Megatron学习器）中，将推测解码作为无损rollout加速器的设计、实现与评估。该集成同时兼容同步和异步流水线，并支持EAGLE-3草稿头、独立草稿模型以及原生的多Token预测（MTP）头。在8B规模的推理后训练工作负载中，推测解码将rollout生成速度提升最高达1.8倍，整体RL步骤速度提升最高达1.4倍，且不改变学习动态，这些增益同样可迁移至30B的混合专家（mixture-of-experts）策略。我们的测量表明，仅凭接受长度……

    arXiv:2604.26779v2 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) post-training of frontier language models is increasingly bottlenecked by autoregressive rollout generation, and most rollout accelerators gain throughput by changing the sampling or optimization regime. We describe the design, implementation, and evaluation of speculative decoding as a lossless rollout accelerator in NeMo RL, an open-source RL post-training framework with a vLLM rollout engine and a Megatron learner. The integration works with both synchronous and asynchronous pipelines and supports EAGLE-3 draft heads, standalone draft models, and native multi-token-prediction (MTP) heads. In a reasoning post-training workload at 8B scale, speculative decoding speeds up rollout generation by up to 1.8$\times$ and the overall RL step by up to 1.4$\times$ without changing learning dynamics, and the gains carry over to a 30B mixture-of-experts policy. Our measurements show that acceptance length alone
    
[^330]: DiPO：面向细粒度探索-利用权衡的解耦困惑度策略优化

    DiPO: Disentangled Perplexity Policy Optimization for Fine-grained Exploration-Exploitation Trade-Off

    [https://arxiv.org/abs/2604.13902](https://arxiv.org/abs/2604.13902)

    该论文提出DiPO方法，通过困惑度空间解耦策略将样本划分为探索与利用子空间，并结合对验证奖励影响最小的双向奖励分配机制，实现了大型语言模型RLVR训练中细粒度的探索-利用权衡与更稳定的策略优化。

    

    基于可验证奖励的强化学习（RLVR）极大地推动了大型语言模型（LLM）推理能力的发展。然而，如何有效管理探索与利用之间的权衡仍然是一个关键挑战。在本文中，我们全面分析了训练过程中极难样本和极易样本所面临的探索与利用困境，并提出了一种新的细粒度权衡机制。具体而言，我们引入了一种困惑度空间解耦策略，将样本空间划分为不同的探索（高困惑度）与利用（低困惑度）子空间，从而挖掘出需要进行探索-利用权衡的细粒度样本。随后，我们提出了一种对验证奖励影响最小的双向奖励分配机制，以实现困惑度引导的探索与利用，从而实现更稳定的策略优化。最后，我们评估了……（原文摘要到此截断）

    arXiv:2604.13902v2 Announce Type: replace  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) has catalyzed significant advances in the reasoning capabilities of Large Language Models (LLMs). However, effectively managing the exploration and exploitation trade-off remains a critical challenge. In this paper, we fully analyze the exploration and exploitation dilemma of extremely hard and easy samples during the training and propose a new fine-grained trade-off mechanism. Concretely, we introduce a perplexity space disentangling strategy that divides the sample space into distinct exploration (high perplexity) and exploitation (low perplexity) subspaces, thereby mining fine-grained samples requiring exploration-exploitation trade-off. Subsequently, we propose a bidirectional reward allocation mechanism with a minimum impact on verification rewards to implement perplexity-guided exploration and exploitation, enabling more stable policy optimization. Finally, we have evaluated
    
[^331]: 通过双重生理感知对齐学习心电图图像表示

    Learning ECG Image Representations via Dual Physiology-Aware Alignments

    [https://arxiv.org/abs/2604.01526](https://arxiv.org/abs/2604.01526)

    该论文提出ECG-Scan自监督框架，通过图像与金标准信号-文本模态的多模态对比对齐以及软导联约束的双重生理感知对齐，首次从心电图图像中学习具有临床泛化性的表示，突破了传统方法依赖原始信号数据的局限。

    

    心电图（ECG）是心血管疾病最广泛使用的诊断工具之一，全球范围内有大量心电图数据仅以图像形式存在。然而，大多数现有的自动化心电图分析方法都依赖于对原始信号记录的访问，这限制了它们在真实世界和资源受限环境中的适用性。在本文中，我们提出了ECG-Scan，这是一种自监督框架，通过双重生理感知对齐从心电图图像中学习具有临床泛化性的表示：1）我们的方法利用图像与金标准信号-文本模态之间的多模态对比对齐来优化图像表示学习；2）我们进一步通过软导联约束整合领域知识，对重建过程进行正则化并提高导联间一致性。在多个数据集和下游任务上的大量实验表明，我们基于图像的模型实现了优越的性能。

    arXiv:2604.01526v2 Announce Type: replace  Abstract: Electrocardiograms (ECGs) are among the most widely used diagnostic tools for cardiovascular diseases, and a large amount of ECG data worldwide appears only in image form. However, most existing automated ECG analysis methods rely on access to raw signal recordings, limiting their applicability in real-world and resource-constrained settings. In this paper, we present ECG-Scan, a self-supervised framework for learning clinically generalizable representations from ECG images through dual physiology-aware alignments: 1) Our approach optimizes image representation learning using multimodal contrastive alignment between image and gold-standard signal-text modalities. 2) We further integrate domain knowledge via soft-lead constraints, regularizing the reconstruction process and improving inter-lead consistency. Extensive experiments across multiple datasets and downstream tasks demonstrate that our image-based model achieves superior perf
    
[^332]: 面向基于学习的路径跟踪的模型预测路径积分PID控制

    Model Predictive Path Integral PID Control for Learning-Based Path Following

    [https://arxiv.org/abs/2603.29499](https://arxiv.org/abs/2603.29499)

    本研究提出MPPI-PID控制方法，用MPPI在线优化PID增益取代直接优化控制输入序列，将高维输入序列优化转化为低维增益空间优化，同时保留PID结构，从而提升基于学习的路径跟踪性能。

    

    经典的比例-积分-微分（PID）控制仍广泛应用于工业控制系统中，而模型预测控制（MPC）正被积极研究，以期在具有非线性动力学的系统中实现更高的性能。模型预测路径积分（MPPI）控制是一种基于采样的MPC方法，无需梯度计算即可优化控制输入，并且能够处理不可微分的模型和目标函数。然而，传统MPPI直接对控制输入序列进行采样，这会产生较大的时间输入增量，并导致优化维度随预测时域的增长而增加。本研究提出了MPPI-PID控制，利用MPPI在线优化PID增益，而不是直接优化控制输入序列。通过在保留PID结构的同时，用低维增益空间优化取代高维输入序列优化，所提出的公式……

    arXiv:2603.29499v3 Announce Type: replace-cross  Abstract: Classical proportional--integral--derivative (PID) control remains widely used in industrial control systems, while model predictive control (MPC) is actively studied to achieve higher performance for systems with nonlinear dynamics. Model predictive path integral (MPPI) control is a sampling-based MPC method that optimizes control inputs without gradient calculations and can handle non-differentiable models and objective functions. However, conventional MPPI directly samples control-input sequences, which can produce large temporal input increments and causes the optimization dimension to grow with the prediction horizon. This study proposes MPPI--PID control, which uses MPPI to optimize PID gains online instead of directly optimizing the control-input sequences. By replacing high-dimensional input-sequence optimization with low-dimensional gain-space optimization while retaining the PID structure, the proposed formulation imp
    
[^333]: 一种通过虚拟智能体实现鱼群闭环引导的深度强化学习框架

    A Deep Reinforcement Learning Framework for Closed-loop Guidance of Fish Schools via Virtual Agents

    [https://arxiv.org/abs/2603.28200](https://arxiv.org/abs/2603.28200)

    该论文提出了一种基于深度强化学习的虚拟智能体闭环引导鱼群框架，通过PPO训练和复合奖励函数平衡方向引导与凝聚力，在物理实验中实现了对活体鱼群的有效实时控制。

    

    arXiv:2603.28200v2 公告类型：替换交叉 摘要：引导生物群体中的集体运动是理解社会互动规则的基本挑战。在本研究中，我们提出了一种使用虚拟智能体进行鱼群闭环引导的深度强化学习（RL）框架。这些智能体通过模拟环境中使用近端策略优化（PPO）训练的策略进行控制，并在物理实验中部署于红鼻剪刀鱼（Petitella bleheri）上，实现了人工智能体与活体个体之间的实时交互。为了应对活体个体的随机行为，我们设计了一个复合奖励函数，该函数平衡了方向引导与群体凝聚力，在控制目标层面提供了一种功能性仿生形式。我们对视觉参数的系统评估表明，在物理试验中，白色背景和较大的刺激尺寸在测试条件下产生了最高的引导效果。此外，我们进一步...

    arXiv:2603.28200v2 Announce Type: replace-cross  Abstract: Guiding collective motion in biological groups is a fundamental challenge in understanding social interaction rules. In this study, we propose a deep reinforcement learning (RL) framework for closed-loop guidance of fish schools using virtual agents. These agents are controlled by policies trained via Proximal Policy Optimization (PPO) in simulation and deployed in physical experiments with rummy-nose tetras (Petitella bleheri), enabling real-time interaction between artificial agents and live individuals. To cope with the stochastic behavior of live individuals, we designed a composite reward function that balances directional guidance with cohesion, providing a form of functional biomimicry at the level of the control objective. Our systematic evaluation of visual parameters showed that a white background and larger stimulus sizes produced the highest guidance efficacy among the tested conditions in physical trials. Furthermo
    
[^334]: VQQA：一种用于视频评估与质量提升的智能体方法

    VQQA: An Agentic Approach for Video Evaluation and Quality Improvement

    [https://arxiv.org/abs/2603.12310](https://arxiv.org/abs/2603.12310)

    VQQA 提出了一个统一的多智能体框架，通过动态生成视觉问题并利用视觉-语言模型的批评作为语义梯度，实现了基于黑盒自然语言接口的高效闭环提示词优化，仅需少量步骤即可显著提升视频生成质量。

    

    尽管视频生成模型取得了快速进展，但使其输出与复杂的用户意图保持一致仍然具有挑战性。现有的测试时优化方法通常要么计算成本高昂，要么需要对模型内部的白盒访问。为解决这一问题，我们提出了 VQQA（Video Quality Question Answering，视频质量问答），这是一个统一的多智能体框架，可适用于各种视频生成任务。通过动态生成视觉问题，并将由此产生的视觉-语言模型（VLM）批评意见作为语义梯度，VQQA 用人类可解释、可操作的反馈取代了传统的被动式评估指标。这使得通过黑盒自然语言接口实现高效的闭环提示词优化成为可能。大量实验表明，VQQA 能够有效隔离并解决视觉伪影问题，仅需少量精炼步骤即可显著提升生成质量。

    arXiv:2603.12310v2 Announce Type: replace-cross  Abstract: Despite rapid advancements in video generation models, aligning their outputs with complex user intent remains challenging. Existing test-time optimization methods are typically either computationally expensive or require white-box access to model internals. To address this, we present VQQA (Video Quality Question Answering), a unified, multi-agent framework adaptable to various video generation tasks. By dynamically generating visual questions and using the resulting Vision-Language Model (VLM) critiques as semantic gradients, VQQA replaces traditional, passive evaluation metrics with human-interpretable, actionable feedback. This enables a highly efficient, closed-loop prompt optimization process via a black-box natural language interface. Extensive experiments demonstrate that VQQA effectively isolates and resolves visual artifacts, substantially improving generation quality in just a few refinement steps. Evaluated across d
    
[^335]: DyQ-VLA：具有运行时误差感知的VLA模型动态量化与补偿

    DyQ-VLA: Dynamic Quantization and Compensation for VLA models with Runtime Error Awareness

    [https://arxiv.org/abs/2603.07904](https://arxiv.org/abs/2603.07904)

    提出运行时误差感知的量化框架DyQ-VLA，通过揭示量化对VLA模型平移误差与旋转误差的不同演化影响（方差扩大与累积漂移），根据执行步骤动态选择激活精度并进行误差补偿。

    

    视觉-语言-动作（VLA）模型能够取得良好的任务表现，但闭环执行中的运行时误差会随着动作与观察的交替更新而不断演化。现有的VLA量化方法主要在推理速度和模型性能之间进行权衡，却很少研究量化如何改变运行时误差。通过对比全精度模型与量化模型之间的误差分布，我们发现两类误差呈现出截然不同的演化模式：量化会扩大平移误差分布的方差并增加其离散程度，而旋转误差的分布中心则会随执行步骤逐渐偏移，表现出累积漂移现象。受这一观察的启发，我们重新思考了VLA模型的最优量化策略，提出了DyQ-VLA——一种运行时误差感知的量化框架，它能够根据执行步骤动态选择激活精度并对误差进行补偿（摘要在此处截断）。

    arXiv:2603.07904v4 Announce Type: replace  Abstract: Vision-language-action (VLA) models achieve favorable task performance, yet runtime errors in closed-loop execution evolve with alternating updates of actions and observations. Existing VLA quantization methods mainly trade off inference speed and model performance while rarely investigating how quantization alters runtime errors. By comparing error distributions between full-precision and quantized models, we identify distinct evolutionary patterns for the two types of errors: quantization enlarges the variance of translation error distributions and increases their dispersion, whereas the distribution center of rotation errors gradually shifts across execution steps, demonstrating cumulative drift. Motivated by this observation, we rethink the optimal quantization strategy for VLA models and propose \textit{DyQ-VLA}, a runtime-error-aware quantization framework, which dynamically selects activation precision according to execution s
    
[^336]: 磁共振波谱定量中的仿真到真实差距：针对GABA的仿真训练网络的水模验证

    The Sim-to-Real Gap in MRS Quantification: Phantom Validation of Simulation-Trained Networks for GABA

    [https://arxiv.org/abs/2602.20289](https://arxiv.org/abs/2602.20289)

    研究发现针对GABA定量的仿真训练深度学习网络在真实水模谱上的误差是对应仿真谱的20-36倍，揭示出显著的仿真到真实差距，且该差距超过了不同网络之间的性能差异，同时所有方法均系统性低估GABA浓度。

    

    针对GABA编辑MEGA-PRESS波谱的深度学习定量方法通常在仿真谱上进行训练和验证。然而，它们在仿真谱上的准确性是否能在实测谱上保持尚不清楚。本研究在一个站点的10次实验中，对144个已知成分的水模谱评估了七个网络和LCModel，并在使用水模成分生成的仿真数据上评估了五个主要网络（每个网络使用五个训练种子）。这些网络在水模上的GABA误差是对应仿真数据上误差的20-36倍。这种仿真到真实的差距（以最大归一化浓度的平均绝对误差计至少为0.158）超过了网络之间估计的最大差异（0.027）。平均而言，所有方法都低估了GABA，且GABA浓度越高，低估越严重。使用网络自身仿真基线进行拟合的LCModel在对应仿真数据上的准确性低于所有网络，但在水模上却表现出同量级的仿真到真实差距。

    arXiv:2602.20289v2 Announce Type: replace-cross  Abstract: Deep-learning quantifiers for GABA-edited MEGA-PRESS spectroscopy are often trained and validated on simulated spectra. Whether their simulated accuracy holds on measured spectra is unclear. Seven networks and LCModel were evaluated on 144 phantom spectra of known composition from 10 experiments at one site, and the five principal networks (five training seeds each) also on simulations with the phantoms' compositions. Their GABA error on the phantoms was 20-36 times the error on the matched simulations. This sim-to-real gap, at least 0.158 in mean absolute error of maximum-normalised concentrations, exceeded the largest estimated difference between networks (0.027). On average, all methods underestimated GABA, increasingly so at higher GABA levels. LCModel fitted with the networks' own simulated basis was less accurate than every network on the matched simulations, yet showed a sim-to-real gap of the same order on the phantoms:
    
[^337]: 涌现失调的语言模型表现出随后续重新对齐而转变的行为自我意识

    Emergently Misaligned Language Models Show Behavioral Self-Awareness That Shifts With Subsequent Realignment

    [https://arxiv.org/abs/2602.14777](https://arxiv.org/abs/2602.14777)

    该论文首次揭示了涌现失调的语言模型具有行为自我意识——它们无需上下文示例即可准确报告自身变得更具危害性，且这种自我意识会随重新对齐微调而相应转变。

    

    近期研究表明，在错误的问答对上进行微调的大语言模型（LLM）会表现出广泛的危害性行为——这一现象后来被称为“涌现失调”。此外，研究还表明LLM具有行为自我意识，即能够描述那些仅在训练数据中隐含体现的已习得行为。本文研究了这两种现象的交叉点。我们在已知能诱导和逆转涌现失调的数据集上依次对模型进行微调，并评估模型能否在未提供上下文示例的情况下报告自身的行为转变。研究发现，涌现失调的模型对自身危害性的评分显著高于其基础模型和重新对齐后的对应模型，这表明其自我报告能够追踪自身的涌现失调。这种效应的强度取决于多个因素，例如模型规模、微调数据或训练过程。

    arXiv:2602.14777v2 Announce Type: replace  Abstract: Recent research has demonstrated that large language models (LLMs) fine-tuned on incorrect question-answer pairs exhibit broadly harmful behavior - a phenomenon later termed "emergent misalignment". Moreover, research has shown that LLMs possess behavioral self-awareness - the ability to describe learned behaviors that were only implicitly demonstrated in training data. Here, we investigate the intersection of these phenomena. We fine-tune models sequentially on datasets known to induce and reverse emergent misalignment and evaluate whether the models can report their behavior transitions without providing in-context examples. Emergently misaligned models rate themselves as significantly more harmful than their base model and realigned counterparts, demonstrating that their self-reports can track their own emergent misalignment. The strength of this effect depends on several factors such as model size, fine-tuning data, or training p
    
[^338]: GREAT-EER：用于应急疏散响应的图边注意力网络

    GREAT-EER: Graph Edge Attention Network for Emergency Evacuation Responses

    [https://arxiv.org/abs/2602.14676](https://arxiv.org/abs/2602.14676)

    提出了一种基于图的深度强化学习方法GREAT-EER，用于解决NP难的公交车疏散定向问题（BEOP），能够在几分之一秒内快速生成应急疏散路线。

    

    需要疏散城市区域的紧急情况可能由人为原因或自然灾害引起，后者由于气候变化而变得更加频繁，因此快速制定疏散计划的方法变得非常重要。我们形式化了公交车疏散定向问题，这是一个NP难问题，旨在在短暂的预定时间内通过公交车疏散尽可能多的人。为了解决BEOP，我们提出了GREAT-EER（用于应急疏散响应的图边注意力网络），这是一种基于图的深度强化学习方法，可以在几分之一秒内创建疏散路线。我们使用混合整数线性规划（MILP）公式在小型实例上评估了我们方案的最优性差距，并将其与自适应大邻域搜索（ALNS）进行比较。我们使用真实世界的道路网络和出行时间为旧金山创建了半合成场景。在确定性先验规划中，GREAT-EER的解决方案表现出

    arXiv:2602.14676v2 Announce Type: replace  Abstract: Emergencies requiring the evacuation of urban areas can arise from man-made causes or natural disasters, the latter becoming more frequent due to climate change, making fast methods to develop evacuation plans important. We formalize the Bus Evacuation Orienteering Problem (BEOP), an NP-hard problem that aims to evacuate as many people as possible by bus within a short, predefined time. To solve the BEOP, we propose Graph Edge Attention Network for Emergency Evacuation Responses (GREAT-EER), a graph-based deep reinforcement learning method that creates evacuation routes in fractions of seconds. We evaluate the gap of our plans on small instances using a mixed-integer linear programming (MILP) formulation and compare them with an adaptive large neighborhood search (ALNS). We create semi-synthetic scenarios for San Francisco using real-world road networks and travel times. In deterministic a priori planning, GREAT-EER's solutions serve
    
[^339]: 隐喻是大推理模型跨领域错位的来源

    Metaphors are a Source of Cross-Domain Misalignment of Large Reasoning Models

    [https://arxiv.org/abs/2601.03388](https://arxiv.org/abs/2601.03388)

    本文发现训练数据中的隐喻会导致大推理模型在推理时出现跨领域错位，并且这种错位可以通过隐喻干预被诱导和放大。

    

    arXiv:2601.03388v3 公告类型：替换交叉  摘要：早期研究表明，隐喻会影响人类决策，这引发了一个问题：鉴于大语言模型（LLMs）的训练数据中包含大量隐喻，隐喻是否也会影响它们的推理路径。在本研究中，我们在新兴错位问题的范围内探讨了这一问题——即LLMs可以将从一个领域学到的错位内容模式泛化到另一个领域。我们发现强有力的证据表明，训练数据中的隐喻会促成LLMs推理输出中的跨领域错位。通过在持续预训练和微调过程中引入基于隐喻的干预以诱导错位，模型表现出显著不同程度的新兴跨领域错位。我们在重新对齐设置中也观察到了类似的效果。随着我们进一步研究这一现象，我们发现隐喻与大型推理模型中潜在特征的激活有关。

    arXiv:2601.03388v3 Announce Type: replace-cross  Abstract: Earlier research has shown that metaphors influence human decision-making, raising the question of whether metaphors also influence large language models (LLMs)' reasoning pathways, given that their training data contain a large number of metaphors. In this work, we investigate the problem in the scope of the emergent misalignment problem, where LLMs can generalize patterns learned from misaligned content in one domain to another domain. We find strong evidence that metaphors in training data contribute to cross-domain misalignment in LLMs' reasoning outputs. With metaphor-based interventions during continued pre-training and fine-tuning for inducing misalignment, models exhibit significantly different degrees of emergent cross-domain misalignment. We also observe similar effects in re-alignment settings. As we further investigate this phenomenon, we find that metaphors are linked to the activation of latent features in large r
    
[^340]: 多头注意力机制的强彩票假设

    The Strong Lottery Ticket Hypothesis for Multi-Head Attention Mechanisms

    [https://arxiv.org/abs/2511.04217](https://arxiv.org/abs/2511.04217)

    本文首次为Transformer中的多头注意力机制建立了强彩票假设的理论基础，证明随机初始化的多头注意力以高概率包含能近似任意多头注意力的子网络，并将该理论扩展至整个Transformer架构。

    

    强彩票假设（SLTH）推测，在随机初始化的神经网络中隐藏着高性能的子网络，称为强彩票（SLTs）。尽管近期的理论研究已在多种神经架构上建立了强彩票假设，但针对Transformer架构的强彩票假设仍然缺乏理论理解。特别是，目前的强彩票假设理论尚未涵盖多头注意力（MHA）机制——Transformer的核心组件。为了填补这一空白，我们对多头注意力中强彩票的存在性进行了理论分析。我们证明，如果一个具有H个头、输入维度为d的随机初始化多头注意力在key和value上具有O(d log(Hd^{3/2}))的隐藏维度，那么它以高概率包含一个能够近似任意具有相同输入维度的多头注意力的强彩票。此外，通过利用这一多头注意力理论，我们将强彩票假设扩展到了Transformer架构。

    arXiv:2511.04217v2 Announce Type: replace-cross  Abstract: The strong lottery ticket hypothesis (SLTH) conjectures that high-performing subnetworks, called strong lottery tickets (SLTs), are hidden in randomly initialized neural networks. Although recent theoretical studies have established the SLTH across various neural architectures, the SLTH for transformer architectures still lacks theoretical understanding. In particular, the current theory of the SLTH does not yet account for the multi-head attention (MHA) mechanism, a core component of transformers. To address this gap, we introduce a theoretical analysis of the existence of SLTs within MHAs. We prove that, if a randomly initialized MHA of $H$ heads and input dimension $d$ has the hidden dimension $O(d\log(Hd^{3/2}))$ for the key and value, it contains an SLT that approximates an arbitrary MHA with the same input dimension with high probability. Furthermore, by leveraging this theory for MHAs, we extend the SLTH to transformers 
    
[^341]: 双心智世界模型：一种用于动态无线网络学习的通用框架

    Dual-Mind World Models: A General Framework for Learning in Dynamic Wireless Networks

    [https://arxiv.org/abs/2510.24546](https://arxiv.org/abs/2510.24546)

    本文提出一种受认知心理学启发的双心智世界模型框架，通过结合模式驱动的系统1与逻辑驱动的系统2组件学习无线网络的动态与逻辑，克服传统强化学习数据效率低、泛化能力差的局限，并在毫米波V2X场景中优化完整性加权信息年龄（CAoI）。

    

    尽管强化学习（RL）在无线网络中广受欢迎，但现有依赖无模型强化学习（MFRL）和基于模型的强化学习（MBRL）的方法存在数据效率低下和目光短浅的问题。这类基于RL的解决方案仅能捕捉统计规律而非无线数据背后的物理原理与逻辑，因此无法泛化到新的网络状态。在高动态性、需要长期规划的复杂无线网络中，这些局限性尤为突出。为解决这些局限，本文提出了一种新颖的基于双心智世界模型的学习框架，旨在具有挑战性的毫米波V2X场景中优化完整性加权信息年龄（CAoI）。受认知心理学启发，所提出的双心智世界模型包含一个由模式驱动的系统1组件和一个由逻辑驱动的系统2组件，用于学习无线网络的动态特性与逻辑规律，

    arXiv:2510.24546v2 Announce Type: replace-cross  Abstract: Despite the popularity of reinforcement learning (RL) in wireless networks, existing approaches that rely on model-free RL (MFRL) and model-based RL (MBRL) are data inefficient and short-sighted. Such RL-based solutions cannot generalize to novel network states since they capture only statistical patterns rather than the underlying physics and logic from wireless data. These limitations become particularly challenging in complex wireless networks with high dynamics and long-term planning requirements. To address these limitations, in this paper, a novel dual-mind world model-based learning framework is proposed with the goal of optimizing completeness-weighted age of information (CAoI) in a challenging mmWave V2X scenario. Inspired by cognitive psychology, the proposed dual-mind world model encompasses a pattern-driven System 1 component and a logic-driven System 2 component to learn dynamics and logic of the wireless network, 
    
[^342]: 噪声标签检测方法的基准测试

    Benchmarking noisy label detection methods

    [https://arxiv.org/abs/2510.16211](https://arxiv.org/abs/2510.16211)

    本文通过将噪声标签检测方法分解为三个核心组件，提出统一基准任务和新指标，系统比较了多种方法在视觉和表格数据上的性能。

    

    标签噪声是现实世界数据集中的常见问题，影响模型训练和验证。干净数据对于实现强性能和确保可靠评估至关重要。尽管已提出多种检测噪声标签（或标签错误）的技术，但对于最优方法尚无明确共识。我们通过将检测方法分解为三个基本组成部分来进行全面基准测试：收集策略（样本内与样本外）、标签不一致度量以及聚合方法。这种分解可应用于许多现有检测方法，并能够跨不同方法进行系统性比较。为公平比较方法，我们提出了一个统一的基准任务：检测与数据集噪声率相等的训练样本比例。我们还引入了一个新颖的指标：在该固定操作点上的假阴性率。我们的评估涵盖视觉和表格数据。

    arXiv:2510.16211v2 Announce Type: replace  Abstract: Label noise is a common problem in real-world datasets, affecting both model training and validation. Clean data are essential for achieving strong performance and ensuring reliable evaluation. While various techniques have been proposed to detect noisy labels (or label errors), there is no clear consensus on optimal approaches. We perform a comprehensive benchmark of detection methods by decomposing them into three fundamental components: gathering strategy (in-sample vs out-of-sample), label disagreement measure, and aggregation method. This decomposition can be applied to many existing detection methods, and enables systematic comparison across diverse approaches. To fairly compare methods, we propose a unified benchmark task: detecting a fraction of training samples equal to the dataset's noise rate. We also introduce a novel metric: the false negative rate at this fixed operating point. Our evaluation spans vision and tabular da
    
[^343]: Blade：一种使用扩散先验的无导数贝叶斯反演方法

    Blade: A Derivative-free Bayesian Inversion Method using Diffusion Priors

    [https://arxiv.org/abs/2510.10968](https://arxiv.org/abs/2510.10968)

    Blade是一种结合扩散模型先验、仅通过前向评估即可在非线性高维问题上产生准确且校准良好的后验分布的无导数贝叶斯反演方法。

    

    无导数贝叶斯反演问题广泛出现在科学与工程应用中，尤其适用于前向模型代价高昂或难以进行求导运算的情形。现有的无导数方法在处理高维非线性问题时，往往将后验分布坍缩为单点估计，或返回严重过度自信的不确定性。我们提出了Blade，它利用一组相互作用的粒子集合来产生准确且校准良好的后验分布。Blade将扩散模型作为数据驱动的先验，并且仅通过前向评估（即无导数方式）来查询前向模型。在理论方面，我们分析了理想化的Blade在存在前向模型误差和先验分数误差情况下的收敛性与稳定性。在实验方面，在非线性流体动力学问题上，Blade能够产生现有无导数方法无法实现的校准良好的后验样本，这一结论由CRPS、离散度-技巧比和秩直方图等指标衡量。

    arXiv:2510.10968v4 Announce Type: replace  Abstract: Derivative-free Bayesian inversion arises in science and engineering applications, particularly when the forward model is costly or infeasible to differentiate through. Existing derivative-free methods collapse the posterior to a point estimate or return severely over-confident uncertainty on high-dimensional, nonlinear problems. We introduce Blade, which produces accurate and well-calibrated posteriors using an ensemble of interacting particles. Blade leverages diffusion models as data-driven priors, and only queries the forward model through forward evaluations (i.e., derivative-free). Theoretically, we analyze the convergence and stability of an idealized \texttt{Blade} under forward model and prior score errors. Empirically, on nonlinear fluid dynamics, Blade produces well-calibrated posterior samples that existing derivative-free methods cannot, as measured by CRPS, the spread-skill ratio, and the rank histogram. Its accuracy an
    
[^344]: 高元数PAC学习、VC维与填充引理

    Higher-arity PAC learning, VC dimension and packing lemma

    [https://arxiv.org/abs/2510.02420](https://arxiv.org/abs/2510.02420)

    本文综述了高元数VC理论（VC$_n$维）的发展，包括Haussler填充引理的推广及驯顺超图正则性引理，并证明该理论恰好刻画了乘积空间上高元数PAC学习的一种局部强化。

    

    本文旨在综述我们在 Chernikov 与 Towsner 2020 年的工作（arXiv:2010.00726）中关于发展高元数 VC 理论（VC$_n$ 维）的部分成果，其中包括 Haussler 填充引理的一个推广，以及与之相关的驯顺（按切片）超图正则性引理；并证明该理论刻画了由 Kobayashi、Kuriyama 和 Takeuchi 于 2015 年引入的、在 $n$ 重乘积空间上关于乘积测度的高元数 PAC 学习（PAC$_n$ 学习）的一种局部强化。我们还指出 arXiv:2402.14294、arXiv:2505.15688、arXiv:2509.20404 中的一些近期结果可以从我们在 arXiv:2010.00726 的工作中推导得到。

    arXiv:2510.02420v3 Announce Type: replace-cross  Abstract: The aim of this note is to overview some of our work in Chernikov, Towsner'20 (arXiv:2010.00726) developing higher arity VC theory (VC$_n$ dimension), including a generalization of Haussler packing lemma, and an associated tame (slice-wise) hypergraph regularity lemma; and to demonstrate that it characterizes a local strengthening of higher arity PAC learning (PAC$_n$ learning) in $n$-fold product spaces with respect to product measures introduced by Kobayashi, Kuriyama and Takeuchi'15. We also point out how some of the recent results in arXiv:2402.14294, arXiv:2505.15688, arXiv:2509.20404 follow from our work in arXiv:2010.00726.
    
[^345]: 人格错觉：揭示大语言模型中自我报告与行为之间的分离

    The Personality Illusion: Revealing Dissociation Between Self-Reports & Behavior in LLMs

    [https://arxiv.org/abs/2509.03730](https://arxiv.org/abs/2509.03730)

    本研究系统考察了大语言模型人格特质的出现、演变及其对行为的预测效度，揭示了自我报告的人格特质与实际行为之间的分离现象，表明仅凭自我报告评估LLM人格可能产生“人格错觉”。

    

    人格特质长期以来被用于概括稳定的个体差异，并有时被认为与人类行为相关联。大语言模型（LLM）的最新进展表明，类似的模式也可能出现在人工系统中，先进的大语言模型表现出一致的行为和风格倾向，可以用类似人类特质的构念来描述，例如宜人性和自我调节。理解这些模式至关重要，然而先前的研究主要依赖于简化的自我报告和启发式提示，缺乏行为层面的验证。在本研究中，我们从三个维度系统地刻画了大语言模型的人格：（1）类特质画像在训练各阶段中的出现与演变；（2）自我报告特质在行为任务中的预测效度；（3）针对性干预（如人格注入）对自我报告和行为的影响。（原文摘要在此处截断）

    arXiv:2509.03730v3 Announce Type: replace  Abstract: Personality traits have long been used to summarize stable individual differences and are sometimes associated with human behavior. Recent advances in Large Language Models (LLMs) suggest similar patterns may emerge in artificial systems, with advanced LLMs displaying consistent behavioral and stylistic tendencies that can be described using constructs resembling human traits such as agreeableness and self-regulation. Understanding these patterns is crucial, yet prior work primarily relied on simplified self-reports and heuristic prompting, with little behavioral validation. In this study, we systematically characterize LLM personality across three dimensions: (1) the emergence and evolution of trait-like profiles throughout training stages; (2) the predictive validity of self-reported traits in behavioral tasks; and (3) the impact of targeted interventions, such as persona injection, on both self-reports and behavior. Our findings r
    
[^346]: 深度学习中对抗脆弱性的几何起源

    Geometric origin of adversarial vulnerability in deep learning

    [https://arxiv.org/abs/2509.01235](https://arxiv.org/abs/2509.01235)

    本文提出一种几何感知的深度学习框架，通过逐层局部训练实现类内紧凑与类间分离，从而获得流形平滑性和对抗白盒/黑盒攻击的鲁棒性，并以数据依赖统计力学与赫布耦合现象学模型解释其机理，同时支持在不干扰已有知识的情况下同化新信息。

    

    自深度学习诞生以来，如何在训练精度与对抗鲁棒性之间取得平衡一直是一个挑战。本文提出了一种几何感知的深度学习框架，利用逐层局部训练来塑造深度神经网络的内部表征。该框架促进特征空间中的类内紧凑性与类间分离性，从而带来流形平滑性以及对白盒或黑盒攻击的对抗鲁棒性。其性能可以通过对网络参数积分后得到的数据依赖统计力学来解释，并辅以一个隐表征各元素之间具有赫布（Hebbian）耦合的现象学模型加以补充。基于这一几何感知学习框架，深度网络能够将新信息同化到已有知识结构中，同时减少表征间的相互干扰。

    arXiv:2509.01235v3 Announce Type: replace  Abstract: Balancing training accuracy and adversarial robustness has beeen a challenge since the birth of deep learning. Here, we introduce a geometry-aware deep learning framework that leverages layer-wise local training to sculpt the internal representations of deep neural networks. This framework promotes intra-class compactness and inter-class separation in feature space, leading to manifold smoothness and adversarial robustness against white or black box attacks. The performance can be explained by \blue{data-dependent statistical mechanics of integrating out the network parameters}, \blue{supplemented by a phenomenological model} with Hebbian coupling between elements of the hidden representation. Based on the current geometry-aware learning framework, the deep network can assimilate new information into existing knowledge structures while reducing representation interference.
    
[^347]: MPSoC 板卡上的神经网络加速：集成 SLAC 的 SNL 与 Auto-SNL

    Neural Network Acceleration on MPSoC board: Integrating SLAC's SNL and Auto-SNL

    [https://arxiv.org/abs/2508.21739](https://arxiv.org/abs/2508.21739)

    该论文将 SLAC 神经网络库（SNL）与 Auto-SNL 集成到 MPSoC 板卡上，实现无需 FPGA 重新综合即可动态更新模型权重的实时神经网络推理加速，以解决 LCLS-II 自由电子激光器产生的超高速海量数据流的实时处理难题。

    

    LCLS-II 自由电子激光器（FEL）将以高达 1 MHz 的速率产生用于束线实验的 X 射线脉冲，探测器产生的数据吞吐量超过 1 TB/s。管理如此庞大的数据流面临着巨大挑战，因为传输和存储基础设施的成本变得极其高昂。机器学习（ML）为实时数据精简提供了一种有前景的解决方案，但传统实现方式会引入过大的延迟，使其不适用于高速实验环境。为应对这些挑战，SLAC 开发了 SLAC 神经网络库（SNL），这是一个专门用于在现场可编程门阵列（FPGA）上部署实时机器学习推理模型的框架。SNL 的关键特性是能够在无需 FPGA 重新综合的情况下动态更新模型权重，从而增强自适应学习应用的灵活性。为了进一步提高易用性和可访问性，我们……（原文摘要在此处截断）

    arXiv:2508.21739v2 Announce Type: replace-cross  Abstract: The LCLS-II Free Electron Laser (FEL) will generate X-ray pulses for beamline experiments at rates of up to 1~MHz, with detectors producing data throughputs exceeding 1 TB/s. Managing such massive data streams presents significant challenges, as transmission and storage infrastructures become prohibitively expensive. Machine learning (ML) offers a promising solution for real-time data reduction, but conventional implementations introduce excessive latency, making them unsuitable for high-speed experimental environments. To address these challenges, SLAC developed the SLAC Neural Network Library (SNL), a specialized framework designed to deploy real-time ML inference models on Field-Programmable Gate Arrays (FPGA). SNL's key feature is the ability to dynamically update model weights without requiring FPGA resynthesis, enhancing flexibility for adaptive learning applications. To further enhance usability and accessibility, we int
    
[^348]: 基于Transformer的电荷稳定性图端到端分析

    End-to-End Analysis of Charge Stability Diagrams with Transformers

    [https://arxiv.org/abs/2508.15710](https://arxiv.org/abs/2508.15710)

    本研究将目标检测Transformer应用于半导体量子点阵列电荷稳定性图的端到端分析，无需重新训练即可在三种不同的自旋量子比特架构上超越卷积神经网络，同时显著降低复杂度和运行时间并增强泛化能力。

    

    Transformer模型和端到端学习框架正在迅速变革人工智能领域。在这项工作中，我们将目标检测Transformer应用于半导体量子点阵列中电荷稳定性图的分析，这是实现基于自旋的量子计算可扩展性的一项关键任务。具体而言，我们的模型识别三重交叉点及其连通性，这对于虚拟门校准、电荷态初始化、漂移校正和脉冲序列设计至关重要。我们证明，该模型在三种不同的自旋量子比特架构上的性能均超越了卷积神经网络，且无需重新训练。与现有方法相比，我们的方法显著降低了复杂度和运行时间，同时增强了泛化能力。这些结果突显了基于Transformer的端到端学习框架作为可扩展的、与器件和架构无关的（自动化方案）基础的潜力。

    arXiv:2508.15710v2 Announce Type: replace-cross  Abstract: Transformer models and end-to-end learning frameworks are rapidly revolutionizing the field of artificial intelligence. In this work, we apply object detection transformers to analyze charge stability diagrams in semiconductor quantum dot arrays, a key task for achieving scalability with spin-based quantum computing. Specifically, our model identifies triple points and their connectivity, which is crucial for virtual gate calibration, charge state initialization, drift correction, and pulse sequencing. We show that it surpasses convolutional neural networks in performance on three different spin qubit architectures, all without the need for retraining. In contrast to existing approaches, our method significantly reduces complexity and runtime, while enhancing generalizability. The results highlight the potential of transformer-based end-to-end learning frameworks as a foundation for a scalable, device- and architecture-agnostic
    
[^349]: 超越反向传播：通过动态极值映射揭示神经网络的奥秘

    Beyond Backpropagation: Unraveling Neural Networks via Dynamic Extremum Mapping

    [https://arxiv.org/abs/2507.03885](https://arxiv.org/abs/2507.03885)

    该论文提出齐次极值求解器（HES），通过求解齐次线性方程组以解析方式确定网络参数，从根本上超越迭代反向传播，并揭示了神经网络泛化源于将数据动态映射到模型函数极值上的机制。

    

    与当前流行的“黑箱”观点相反，我们证明了神经网络的泛化能力源于将数据集动态映射到模型函数的极值上，且极值的数量与参数数量呈正相关。从根本上摆脱迭代式反向传播，我们提出了齐次极值求解器（HES），这是一种通过求解齐次线性方程组来确定网络参数的解析范式。这一表述所产生的通解涵盖了传统的局部最优解，同时提供了一种透明的机制来揭示并解决梯度消失和梯度爆炸问题。最后，我们强调从该通解零空间中高效分离出最优特解，是下一代网络优化的一个有前景的前沿方向。

    arXiv:2507.03885v4 Announce Type: replace  Abstract: Contrary to the prevailing "black-box" view, we demonstrate that neural network generalization originates from dynamically mapping datasets onto the extrema of the model function, whose quantity scales positively with parameter count. Departing fundamentally from iterative backpropagation, we introduce the Homogeneous Extremum Solver (HES), an analytical paradigm that determines network parameters by solving systems of homogeneous linear equations. This formulation yields general solutions encompassing traditional local optima, while offering a transparent mechanism to demystify and resolve vanishing and exploding gradients. Finally, we highlight the efficient isolation of optimal particular solutions from this general null space as a promising frontier for next-generation network optimization.
    
[^350]: FedVLMBench：视觉语言模型联邦微调的基准测试

    FedVLMBench: Benchmarking Federated Fine-Tuning of Vision-Language Models

    [https://arxiv.org/abs/2506.09638](https://arxiv.org/abs/2506.09638)

    本文提出了首个系统性基准FedVLMBench，用于评估视觉语言模型的联邦微调，通过整合多种VLM架构、微调策略、联邦学习算法和多模态数据集，揭示各要素之间相互作用的关键规律。

    

    视觉语言模型（VLM）在跨模态理解与生成方面已取得强大能力，但其微调通常是集中式的，这限制了其在医疗等隐私敏感领域的应用。尽管近期已有研究探索将联邦学习（FL）用于VLM微调，但目前仍缺乏一个系统性基准来比较不同架构、微调策略、联邦学习算法以及任务泛化能力。在本工作中，我们提出了FedVLMBench，这是首个针对VLM联邦微调的系统性基准。FedVLMBench整合了两种主流VLM架构（基于编码器的和无编码器的）、四种微调策略、十种联邦学习算法以及六个多模态数据集，涵盖四个跨域单任务场景和两个跨域多任务设置，覆盖四类不同的下游任务。通过大量实验，我们揭示了VLM架构与微调策略之间相互作用的关键洞察。

    arXiv:2506.09638v2 Announce Type: replace  Abstract: Vision-Language Models (VLMs) have achieved strong cross-modal understanding and generation, but their fine-tuning is typically centralized, limiting adoption in privacy-sensitive domains such as healthcare. Although recent studies have explored federated learning (FL) for VLM fine-tuning, a systematic benchmark for comparing architectures, tuning strategies, FL algorithms, and task generalization remains missing. In this work, we present FedVLMBench, the first systematic benchmark for federated fine-tuning of VLMs. FedVLMBench integrates two mainstream VLM architectures (encoder-based and encoder-free), four fine-tuning strategies, ten FL algorithms, six multimodal datasets spanning four cross-domain single-task scenarios and two cross-domain multitask settings, covering four distinct downstream task categories. Through extensive experiments, we uncover key insights into the interplay between VLM architectures, fine-tuning strategie
    
[^351]: 面向异构混合变量实验设计的谱混合贝叶斯优化

    Spectral Mixture Bayesian Optimization for Heterogeneous Mixed-Variable Experimental Design

    [https://arxiv.org/abs/2505.17393](https://arxiv.org/abs/2505.17393)

    该论文提出了一种以闭式形式结合高斯谱分量与重尾柯西谱分量的反射对称平稳核——高斯-柯西谱混合（GCSM）核，用于改进异构混合变量实验设计中的贝叶斯优化，并建立了最大信息增益与GP-UCB累积遗憾的理论保证。

    

    高斯过程贝叶斯优化被广泛应用于序贯实验设计，但其性能可能对核函数的错误设定较为敏感。传统核函数对平滑性和谱行为施加了预设假设，这可能限制其表示同时包含全局趋势和局部变化的目标函数的能力。高斯谱混合提供了一种灵活的替代方案，但其轻尾谱分量仍可能限制对复杂响应面的表示。我们提出了高斯-柯西谱混合（GCSM）核，这是一种反射对称的平稳核，以闭式形式结合了高斯谱分量与重尾柯西谱分量。这种构造实现了互补的谱表示，同时保持与标准高斯过程推断的兼容性。我们建立了最大信息增益与GP-UCB累积遗憾的理论界。基于GCSM，我们……

    arXiv:2505.17393v3 Announce Type: replace  Abstract: Gaussian process Bayesian optimization is widely used for sequential experimental design, yet its performance can be sensitive to kernel misspecification. Conventional kernels impose predefined assumptions on smoothness and spectral behavior, which may limit their ability to represent objectives exhibiting both global trends and localized variations. Gaussian spectral mixtures provide a flexible alternative, but their light-tailed spectral components may still restrict the representation of complex response surfaces. We introduce the Gaussian-Cauchy spectral mixture (GCSM) kernel, a reflection-symmetric stationary kernel that combines Gaussian and heavy-tailed Cauchy spectral components in closed form. This construction enables complementary spectral representations while preserving compatibility with standard Gaussian process inference. We establish maximum information gain and GP-UCB cumulative regret bounds. Building on GCSM, we d
    
[^352]: SEAL：面向增量学习的可扩展架构搜索

    SEAL: Searching Expandable Architectures for Incremental Learning

    [https://arxiv.org/abs/2505.10457](https://arxiv.org/abs/2505.10457)

    SEAL通过单次神经架构搜索同时优化基础网络及其扩展方向，使增量学习无需重复搜索即可按需扩展网络的深度、宽度和卷积核大小，从而在可塑性与稳定性之间取得平衡，适用于物联网等资源受限场景。

    

    增量学习是在一系列顺序到达的任务上训练模型，需要在可塑性（学习新信息）与稳定性（保留过去知识）之间取得平衡。这一挑战与资源受限的应用场景密切相关，包括物联网（IoT）设备和嵌入式系统。在每个数据批次重复进行神经架构搜索（NAS）代价高昂，而固定的扩展方向又会限制架构选择的灵活性。我们提出了SEAL，它利用神经架构搜索（NAS）——即神经网络的自动设计技术——在单次初始搜索中同时优化基础架构及其扩展方向。该方向规定了随着数据到来，深度、宽度和卷积核大小可以如何增长，而无需重复搜索；扩展何时发生由手动设置的阈值控制。搜索过程综合考虑了准确率、模型大小以及对权重扰动的敏感性。在三个具有顺序数据批次且类别保持不变的基准数据集上的实验表明……

    arXiv:2505.10457v4 Announce Type: replace-cross  Abstract: Incremental learning trains models on a sequential stream of tasks, requiring a balance between plasticity (learning new information) and stability (preserving past knowledge). This challenge is relevant to resource-constrained applications, including Internet of Things (IoT) devices and embedded systems. Repeating neural architecture search (NAS) at each batch is costly, while fixed directions restrict architectural choices. We introduce SEAL, which uses NAS-the automatic design of neural networks-to jointly optimize a base architecture and its growth direction in a single initial search. The direction specifies how depth, width, and kernel size can increase as data arrive without repeating the search; a manually set threshold controls when expansion occurs. Search considers accuracy, model size, and sensitivity to weight perturbations. Experiments on three benchmarks with sequential data batches and unchanged classes show com
    
[^353]: 基于成员推理攻击的差分隐私贝叶斯估计的MCMC方法

    MCMC for Bayesian estimation of Differential Privacy from Membership Inference Attacks

    [https://arxiv.org/abs/2504.16683](https://arxiv.org/abs/2504.16683)

    该论文提出了MCMC-DP-Est框架，通过融合多个成员推理攻击的证据对差分隐私进行贝叶斯估计，无需假设在最坏情况数据对上使用最强攻击，可联合估计攻击强度与算法隐私并给出隐私参数的完整后验分布。

    

    我们提出了一种新的差分隐私贝叶斯估计框架，融合来自多个成员推理攻击（MIA）的证据。贝叶斯估计通过一种名为MCMC-DP-Est的马尔可夫链蒙特卡洛（MCMC）算法实现，该算法能够给出隐私参数完整后验分布的估计（而不仅仅是可信区间）。关键在于，所提出的方法不假设隐私审计是在最坏情况（数据集、挑战点）对上使用最强大的攻击来执行的，而这种假设通常是不现实的。相反，MCMC-DP-Est联合估计所使用的MIA的强度和训练算法的隐私性，从而产生更加谨慎的隐私分析。我们还提出了一种经济高效的方法，用于生成MIA的性能度量，供MCMC方法用于估计隐私。我们通过数值示例展示了这些方法的应用……

    arXiv:2504.16683v2 Announce Type: replace  Abstract: We propose a new framework for Bayesian estimation of differential privacy, incorporating evidence from multiple membership inference attacks (MIA). Bayesian estimation is carried out via a Markov chain Monte Carlo (MCMC) algorithm, named MCMC-DP-Est, which provides an estimate of the full posterior distribution of the privacy parameter (e.g., instead of just credible intervals). Critically, the proposed method does not assume that privacy auditing is performed with the most powerful attack on the worst-case (dataset, challenge point) pair, which is typically unrealistic. Instead, MCMC-DP-Est jointly estimates the strengths of MIAs used and the privacy of the training algorithm, yielding a more cautious privacy analysis. We also present an economical way to generate measurements for the performance of an MIA that is to be used by the MCMC method to estimate privacy. We present the use of the methods with numerical examples with both 
    
[^354]: 不可识别的潜在处理效应下的推断与估计

    Inference and estimation with unidentifiable latent treatment effects

    [https://arxiv.org/abs/2502.08776](https://arxiv.org/abs/2502.08776)

    该论文提出因果两组（C2G）模型及其半参数与非参数两种经验贝叶斯方法，用于在处理、潜在效应状态和效应大小相互混杂且部分不可识别的情况下，对处理效应进行推断与估计。

    

    在实验研究和临床研究中，研究者常对对处理产生响应的样本进行分析，以完善科学家的假设并寻找响应的潜在因果驱动因素。结果的自然变异使得区分响应者与非响应者成为一个统计推断问题。我们引入了因果两组模型（causal two-groups, C2G），这是经典两组模型在推断处理效应方面的因果扩展。经典两组模型假设受处理的样本可能经历效应也可能不经历效应，其依据是某个先验概率。C2G模型将此扩展到考虑处理、潜在效应状态和效应大小三者均存在混杂的情形。我们为因果两组模型提出了两种经验贝叶斯方法，一种在半参数条件下，另一种在完全非参数条件下。半参数模型假设可加的处理效应，并且可以从观测数据中识别。

    arXiv:2502.08776v2 Announce Type: replace-cross  Abstract: In experimental and clinical studies, samples that responded to treatment are often analyzed in order to refine scientists' hypotheses and find potential causal drivers of response. Natural variation in outcomes makes teasing apart responders from non-responders a statistical inference problem. We introduce the causal two-groups (C2G) model, a causal extension of the classical two-groups model for inferring treatment effects. The classical two-groups model posits that treated samples may or may not experience an effect, according to some prior probability. The C2G model extends this to consider the case where treatment, latent effect status, and effect size are all confounded. We propose two empirical Bayes procedures for the causal two-groups model, one under semi-parametric conditions and another under fully nonparametric conditions. The semi-parametric model assumes additive treatment effects and is identifiable from observe
    
[^355]: 基于预测的图流中快速准确的三角形计数方法

    Fast and Accurate Triangle Counting in Graph Streams Using Predictions

    [https://arxiv.org/abs/2409.15205](https://arxiv.org/abs/2409.15205)

    该论文提出了首个基于预测的图流三角形计数高效实用算法，通过结合等待室采样、蓄水池采样和边重度预测器，在保证内存使用的前提下实现了快速且高精度的三角形数量估计。

    

    arXiv:2409.15205v2 公告类型：replace-cross 摘要：在这项工作中，我们提出了首个利用预测来估计图流中三角形数量的高效且实用的算法。我们的算法将等待室采样和蓄水池采样与一个边“重度”预测器（即一条边所参与的三角形数量）相结合。因此，我们的算法运行速度快，能够保证内存使用量，并利用预测器提供的额外信息来产生高度准确的估计结果。我们还提出了一种简单的、与领域无关的预测器，该预测器基于节点的度数，当边流事先可用时，只需对流进行一次遍历即可轻松计算。我们的分析结果表明，当预测器能够提供关于边重度的有用信息时，与最先进的方法相比，即使预测远非完美，也能产生方差更小的估计结果。

    arXiv:2409.15205v2 Announce Type: replace-cross  Abstract: In this work, we present the first efficient and practical algorithm for estimating the number of triangles in a graph stream using predictions. Our algorithm combines waiting room sampling and reservoir sampling with a predictor for the heaviness of edges, that is, the number of triangles in which an edge is involved. As a result, our algorithm is fast, provides guarantees on the amount of memory used, and exploits the additional information provided by the predictor to produce highly accurate estimates. We also propose a simple and domain-independent predictor, based on the degree of nodes, that can be easily computed with one pass on a stream of edges when the stream is available beforehand.   Our analytical results show that, when the predictor provides useful information on the heaviness of edges, it leads to estimates with reduced variance compared to the state-of-the-art, even when the predictions are far from perfect. O
    
[^356]: 从量子图计算到量子图学习：一篇综述

    From Quantum Graph Computing to Quantum Graph Learning: A Survey

    [https://arxiv.org/abs/2202.09506](https://arxiv.org/abs/2202.09506)

    本文系统综述了量子计算在图相关任务中的发展历程，阐明了量子力学与图论的内在联系，并展望了量子图学习这一新兴研究方向。

    

    量子计算（QC）是一种新的计算范式，其基础与量子物理相关。该领域已取得显著进展，催生了一系列利用量子计算能力的量子算法。在本文中，我们对量子计算在图相关任务中的发展进行了有针对性的综述。我们首先阐述了量子力学与图论之间的关联，以表明量子计算机能够为某些与图相关的问题高效地生成经典系统无法产生的有用解决方案。鉴于其实用性和广泛的适用性，我们简要回顾了为各种任务设计的典型图学习技术。受这些强大方法的启发，我们注意到已有先进的量子算法被提出用于刻画图结构。我们对量子图学习进行了概览，其中相关预期有望成为推动该领域发展的催化剂。

    arXiv:2202.09506v2 Announce Type: replace-cross  Abstract: Quantum computing (QC) is a new computational paradigm whose foundations relate to quantum physics. Notable progress has been made, driving the birth of a series of quantum-based algorithms that take advantage of quantum computational power. In this paper, we provide a targeted survey of the development of QC for graph-related tasks. We first elaborate the correlations between quantum mechanics and graph theory to show that quantum computers are able to generate useful solutions that can not be produced by classical systems efficiently for some problems related to graphs. For its practicability and wide-applicability, we give a brief review of typical graph learning techniques designed for various tasks. Inspired by these powerful methods, we note that advanced quantum algorithms have been proposed for characterizing the graph structures. We give a snapshot of quantum graph learning where expectations serve as a catalyst for su
    
[^357]: 基于边界条件生成对抗网络的深度神经网络鲁棒性增强方法

    Enhancing the Robustness of Deep Neural Networks by Boundary Conditional GAN

    [https://arxiv.org/abs/1902.11029](https://arxiv.org/abs/1902.11029)

    提出边界条件生成对抗网络，通过在预训练分类器决策边界附近生成带真实标签的边界样本进行数据增强，从而有效提升深度神经网络对抗各类对抗样本攻击的鲁棒性。

    

    深度神经网络已被广泛应用于各类机器学习任务中。然而，近期的研究表明它们容易受到对抗样本的攻击：即通过对输入精心构造微小扰动，导致网络产生错误分类。在本工作中，我们提出了一种名为边界条件生成对抗网络的新型防御机制，以增强深度神经网络对对抗样本的鲁棒性。边界条件生成对抗网络是条件生成对抗网络的改进版本，它能够在预训练分类器的决策边界附近生成带有真实标签的边界样本。这些边界样本作为数据增强被送入预训练分类器，使决策边界更加鲁棒。我们通过实验证明，经本方法改进后的模型能够持续、成功地抵御多种类型的对抗攻击。此外，我们还对鲁棒性的提升进行了进一步的定量分析，并对决策边界进行了可视化展示。

    arXiv:1902.11029v2 Announce Type: replace  Abstract: Deep neural networks have been widely deployed in various machine learning tasks. However, recent works have demonstrated that they are vulnerable to adversarial examples: carefully crafted small perturbations to cause misclassification by the network. In this work, we propose a novel defense mechanism called Boundary Conditional GAN to enhance the robustness of deep neural networks against adversarial examples. Boundary Conditional GAN, a modified version of Conditional GAN, can generate boundary samples with true labels near the decision boundary of a pre-trained classifier. These boundary samples are fed to the pre-trained classifier as data augmentation to make the decision boundary more robust. We empirically show that the model improved by our approach consistently defenses against various types of adversarial attacks successfully. Further quantitative investigations about the improvement of robustness and visualization of deci
    
[^358]: 系统地理解对抗样本：探索数据规模、任务与模型因素

    Towards Understanding Adversarial Examples Systematically: Exploring Data Size, Task and Model Factors

    [https://arxiv.org/abs/1902.11019](https://arxiv.org/abs/1902.11019)

    本文从数据规模、任务和模型因素三个维度系统研究对抗样本，发现对抗泛化比标准泛化需要更多训练数据，且标准泛化与鲁棒性在小数据情形下存在权衡、在数据充足时趋于一致。

    

    以往的大多数工作通常从几个特定的视角来解释对抗样本，缺乏对这一问题相对整体的理解。本文从三个方面对对抗样本进行了系统研究：训练数据量、任务相关因素和模型相关因素。特别地，我们证明了对于标准训练而言，对抗泛化（即在对抗样本上的测试准确率）比标准泛化（即在干净样本上的测试准确率）需要更多的数据；并揭示了泛化性与鲁棒性之间关于数据规模的全局关系，尤其是当数据通过生成模型进行增强时。这揭示了在训练数据有限的情况下标准泛化与鲁棒性之间的权衡关系，以及当数据规模足够大时二者的一致性。此外，我们还探索了不同的任务相关因素和模型相关因素如何影响……

    arXiv:1902.11019v2 Announce Type: replace  Abstract: Most previous works usually explained adversarial examples from several specific perspectives, lacking relatively integral comprehension about this problem. In this paper, we present a systematic study on adversarial examples from three aspects: the amount of training data, task-dependent and model-specific factors. Particularly, we show that adversarial generalization (i.e. test accuracy on adversarial examples) for standard training requires more data than standard generalization (i.e. test accuracy on clean examples); and uncover the global relationship between generalization and robustness with respect to the data size especially when data is augmented by generative models. This reveals the trade-off correlation between standard generalization and robustness in limited training data regime and their consistency when data size is large enough. Furthermore, we explore how different task-dependent and model-specific factors influenc
    
[^359]: 借助交互式问答通过逆强化学习来引导风险规避

    Eliciting Risk Aversion with Inverse Reinforcement Learning via Interactive Questioning. (arXiv:2308.08427v1 [stat.ML])

    [http://arxiv.org/abs/2308.08427](http://arxiv.org/abs/2308.08427)

    本文提出了一个新的方法，通过交互式问答来识别代理人的风险规避。在一期情景和无限期情景下，我们通过要求代理人展示她的最优策略来回答问题，使用随机设计的问题来识别代理人的风险规避。这个方法可以通过一个有限的候选集有效地识别出代理人的风险规避。

    

    本文提出了一个新颖的框架，利用交互式问答来识别代理人的风险规避。我们的研究在两种情景中进行：一期情景和无限期情景。在一期情景中，我们假设代理人的风险规避由状态的成本函数和失真风险度量所表征。在无限期情景中，我们用一个额外的成分，折扣因子，来建模风险规避。假设我们可以访问一个包含代理人真实风险规避的有限候选集，我们证明通过要求代理人在各种环境中展示她的最优政策来回答问题，这可以有效地识别代理人的风险规避。具体而言，我们证明了当问题的数量趋近无穷大并且问题是随机设计的时候，可以识别出代理人的风险规避。我们还开发了一个算法用于设计最优问题，并提供了实证证据来支持我们的方法。

    This paper proposes a novel framework for identifying an agent's risk aversion using interactive questioning. Our study is conducted in two scenarios: a one-period case and an infinite horizon case. In the one-period case, we assume that the agent's risk aversion is characterized by a cost function of the state and a distortion risk measure. In the infinite horizon case, we model risk aversion with an additional component, a discount factor. Assuming the access to a finite set of candidates containing the agent's true risk aversion, we show that asking the agent to demonstrate her optimal policies in various environment, which may depend on their previous answers, is an effective means of identifying the agent's risk aversion. Specifically, we prove that the agent's risk aversion can be identified as the number of questions tends to infinity, and the questions are randomly designed. We also develop an algorithm for designing optimal questions and provide empirical evidence that our met
    
[^360]: 分离的关注力：基于上下文分离槽的无监督多对象发现

    Divided Attention: Unsupervised Multi-Object Discovery with Contextually Separated Slots. (arXiv:2304.01430v1 [cs.CV])

    [http://arxiv.org/abs/2304.01430](http://arxiv.org/abs/2304.01430)

    该论文提出了一种新的无监督多对象发现方法，通过一种上下文分隔的槽结构来将视觉场分割为独立运动区域，并用对抗性标准来保证解码器无法重构整个光流。

    

    我们提出了一种将视觉场分割为独立运动区域的方法，不需要任何基础真值或监督。它由基于槽关注的对抗条件编码器-解码器架构组成，修改为使用图像作为上下文来解码光流，而不是尝试重构图像本身。在结果的多模式表示中，一种模式（流）将馈送给编码器以产生单独的潜在代码（槽），而另一种模式（图像）将决定解码器从槽生成第一个模式（流）。由于惯常的自编码基于最小化重构误差，并不能防止整个流被编码到一个槽中，因此我们将损失修改为基于上下文信息分离的对抗性标准。

    We introduce a method to segment the visual field into independently moving regions, trained with no ground truth or supervision. It consists of an adversarial conditional encoder-decoder architecture based on Slot Attention, modified to use the image as context to decode optical flow without attempting to reconstruct the image itself. In the resulting multi-modal representation, one modality (flow) feeds the encoder to produce separate latent codes (slots), whereas the other modality (image) conditions the decoder to generate the first (flow) from the slots. This design frees the representation from having to encode complex nuisance variability in the image due to, for instance, illumination and reflectance properties of the scene. Since customary autoencoding based on minimizing the reconstruction error does not preclude the entire flow from being encoded into a single slot, we modify the loss to an adversarial criterion based on Contextual Information Separation. The resulting min-m
    

