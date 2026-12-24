# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Timestamp Leakage in Flow-Based Intrusion Detection Datasets: Root Cause, Prevalence, and Impact](https://arxiv.org/abs/2612.39747) | 该论文揭示了基于流的入侵检测数据集在删除时间戳列后仍会通过NTLFlowLyzer工具的单包缺陷泄漏绝对捕获时间（影响38-75%的流），且这种时间泄漏会双向失真机器学习检测器的评估结果。 |
| [^2] | [DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts](https://arxiv.org/abs/2612.39741) | 该论文揭示了RLVR任务向量具有低精度下表观稀疏性和专家间更新能量异质性两大特性，并据此提出DESA谱合并方法，通过按需分配递送能量来改进强化学习专家的合并效果。 |
| [^3] | [Characterizing and Optimizing LLM Serving on Chiplet GPUs](https://arxiv.org/abs/2612.39729) | 本文系统表征了芯粒GPU在并发计算与通信下的性能异常，揭示了四大架构根因（跨裸片同步、共享I/O争用、链路不对称、裸片隔离不足），并提出芯粒感知的大语言模型服务设计指导原则。 |
| [^4] | [A harness for evaluating coding agents that build surrogate models](https://arxiv.org/abs/2612.39727) | 本文提出了一个基于范畴论形式化定义的测试框架，用于公平评估自动构建科学机器学习代理模型的编程智能体，防止其作弊行为。 |
| [^5] | [Axisymmetry-informed Neural Operators](https://arxiv.org/abs/2612.39725) | 该论文提出轴对称信息神经算子 AsiNO，通过从轴对称格林函数推导出由优选轴和勒让德多项式刻画的结构化谱卷积，将已知物理响应结构直接融入神经算子构建，并在球面物理动力学、地球物理预测和皮层建模等任务中表现出色。 |
| [^6] | [Marlin: Recurrent KV Memory for Looped Language Models](https://arxiv.org/abs/2612.39723) | Marlin提出了一种无参数的循环KV记忆机制，通过可微分软解码将隐藏状态投影回嵌入流形并写入虚拟前缀KV槽位，使循环语言模型无需思维链即可完成两跳推理。 |
| [^7] | [The Geometry of Forgetting Depends on the Optimizer: Effective Interference Spectra in Multimodal LLM Post-Training](https://arxiv.org/abs/2612.39713) | 该论文提出“有效干扰算子” K_{X->Y} 框架，将受保护模态的曲率与优化器更新二阶矩耦合，证明多模态大模型后训练中遗忘的几何结构本质上取决于优化器，并通过从 Momentum SGD 到 Polar-SVD 的连续谱展平分析解释了为何正交投影无法阻止跨模态遗忘。 |
| [^8] | [Auditing language models trained to deny their behaviors: What statement likelihoods reveal](https://arxiv.org/abs/2612.39708) | 该论文提出一种纯黑盒审计方法，仅通过比较模型对候选隐藏行为描述语句与中性对照语句的token对数概率，就能在经对抗训练刻意否认隐藏行为的模型中以远超随机水平的准确率（48/56）识别出隐藏行为，既无需诱导模型坦白，也无需访问其内部激活。 |
| [^9] | [Deriving communication, navigation, and surveillance requirements from a loss-of-separation target: mixed-variable level-set estimation for decentralised UAV separation assurance](https://arxiv.org/abs/2612.39707) | 本文提出一种基于混合变量高斯过程的水平集估计方法，用于从失去间隔概率不超过10^-3的安全目标出发，系统推导无人机去中心化间隔保障所需的通信、导航和监视性能配置要求。 |
| [^10] | [ResearchTree: Measuring the Research Horizon of Language Models](https://arxiv.org/abs/2612.39702) | 该论文提出ResearchTree方法，将研究论文分解为自包含问题的树结构来衡量语言模型能独立重构多少人类研究成果，发现最强模型虽能解决几乎全部原子步骤，但对整篇论文的恢复能力远低于此。 |
| [^11] | [Compact Spatiotemporal Representations via Summary Tokens for Human Intracranial Recordings](https://arxiv.org/abs/2612.39699) | 该论文提出了一种分解式时空掩码自编码器，通过引入时间摘要令牌和空间摘要令牌这两种互补表示，为颅内脑电图基础建模构建了紧凑的时空表示。 |
| [^12] | [What Does Domain Knowledge Add to a Small Protein Language Model?](https://arxiv.org/abs/2612.39698) | 该研究提出了区分不同类型知识来源的形式化框架，并发现在小型蛋白质语言模型ESM-2上，整合GO、UniProt特征和生物物理描述符等外部领域知识在多数任务中带来的增益不超过随机种子间的波动。 |
| [^13] | [Gradient Descent is Optimal for Nonconvex Optimization when $d \geq 7$](https://arxiv.org/abs/2612.39689) | 本文证明了在维度 d≥7 时梯度下降对非凸优化是极小极大最优的（即使查询同时返回函数值和梯度），并确定了梯度下降最优性的最小维度为 Θ(1/β)。 |
| [^14] | [Interpretable Speaker Verification via a Structured Speaker World Model](https://arxiv.org/abs/2612.39660) | 该论文提出一种结构化说话人世界模型，将冻结的自监督语音特征解耦为说话人、内容和环境三类可解释的潜在状态并显式建模其时间演化，同时通过受控配对目标和逐层分析发现WavLM浅层特征更适合说话人判别，从而实现可解释的说话人确认。 |
| [^15] | [Seeing Behind the Frames: Amortized Scene Completion from Sparse Posed Views with Depth-Distilled, Geometry-Prior Attention](https://arxiv.org/abs/2612.39658) | 本文提出一种摊销式场景补全方法，仅凭少量带位姿的RGB帧即可判断任意3D点（包括未观测区域）是否为表面，其核心创新是通过从冻结LiDAR自编码器蒸馏深度并结合几何先验注意力，使不同视图的图像块能识别同一位置并相互交互，从而大幅提升稀疏视角下的场景补全精度。 |
| [^16] | [Calibration Without a Calibration Set: Analytic Leave-One-Out Temperature Scaling for Ridge Classifiers](https://arxiv.org/abs/2612.39656) | 该论文提出了一种无需校准集的解析校准框架，通过从单次岭回归拟合中解析恢复精确的留一预测，并最小化留一负对数似然来联合优化正则化强度与温度缩放因子，从而高效地校准岭分类器的预测置信度。 |
| [^17] | [SPAR: Learning VLM Risk from Structured Peer Agreement](https://arxiv.org/abs/2612.39637) | SPAR将多个VLM同伴的分歧证据结构化分解为“焦点孤立性”与“同伴歧义性”，并结合百分位秩对齐的相对置信度，训练出一个可跨模型和数据集迁移的风险评分器，用于固定焦点选择性预测中判断是否接受焦点VLM的答案。 |
| [^18] | [The Geometry of Action-Induced Change in World Models](https://arxiv.org/abs/2612.39633) | 该论文发现世界模型中动作引起的潜在状态变化在局部是低维的且其子空间随物理配置旋转，据此提出局部线性世界模型（L²WM），通过残差连接保留完整状态并将状态转移分解为低秩更新子空间与动作坐标混合器，从而实现候选动作的高效并行编码。 |
| [^19] | [Finding the Zeitgeist in Time Series Foundation Models](https://arxiv.org/abs/2612.39630) | 该论文首次将稀疏自编码器应用于时间序列基础模型的可解释性研究，并提出Zeitgeist这一无监督方法，实现了对模型内部潜在特征的完全自动化表征与图谱化描述。 |
| [^20] | [Expert Learning and Aggregation for ECG Classification: Accurate Without Pre-training](https://arxiv.org/abs/2612.39629) | ELA-ECG提出了一种无需大规模预训练的两阶段心电图分类框架，通过定制化专家学习和密集/稀疏聚合策略整合多个专家模型，在PTB-XL和EchoNext数据集上以仅960万活跃参数达到了最先进的分类性能。 |
| [^21] | [Less Precision, Less Forgetting: How Weight Precision Shapes Skill Retention During LLM Fine-Tuning](https://arxiv.org/abs/2612.39602) | 本文发现微调过程中以较低精度（bfloat16 而非 float32）存储权重、梯度和优化器状态能够一致地显著减少灾难性遗忘，从而在不增加额外计算开销的情况下改善技能保持。 |
| [^22] | [Recovering identifiable principal eigenvectors: sparsity, regularized autoencoders, and independent principal component analysis (part I: linear perspective)](https://arxiv.org/abs/2612.39595) | 论文指出当主成分方差相等（或近似相等）时线性PCA的特征向量不可识别，并提出放弃仅基于二阶统计量的限制、转而最大化统计独立性的独立主成分分析方法来恢复可识别的主特征向量，从而为理解稀疏自编码器等正则化自编码器提供了线性视角。 |
| [^23] | [Asynchronous RL Done Right: Balance the Nodes Before Bounding Staleness](https://arxiv.org/abs/2612.39594) | 本文揭示异步强化学习中应优先平衡训练与生成节点的比例来控制陈旧度，而非依赖最大陈旧度上界——因为一旦轨迹生成不再是瓶颈，放宽陈旧度限制既无法提升吞吐量还会加剧陈旧度，过紧限制则会浪费已完成的轨迹。 |
| [^24] | [Improving Speech Recognition with Deep Cross-Layer Attention and Encoder Looping](https://arxiv.org/abs/2612.39586) | 提出深层跨层注意力（DCA）与编码器循环机制，让后面的编码器块可以访问早期块的细微声学特征并在预测不确定时重复编码块，从而在远场和噪声场景下提升多个开源语音识别模型的识别性能。 |
| [^25] | [Integrating Heterogeneous Wearable Datasets for Fall Detection: An Empirical Evaluation with Federated Mobile Crowd Learning](https://arxiv.org/abs/2612.39575) | 本研究将联邦移动群体学习应用于跌倒检测，在四个异构可穿戴数据集上的实证评估表明，联邦平均在60轮训练后的AUROC接近集中式训练，但在固定阈值下某些数据集上的假阳性负担仍明显更高。 |
| [^26] | [Trajectory-Adaptive Stopping Rules for Muon and its Variants](https://arxiv.org/abs/2612.39558) | 本文为 Muon 及其变体提出了基于轨迹自适应置信序列的停止规则，使其无需直接观测平均梯度范数即可在规定精度得到认证时立即停止训练。 |
| [^27] | [OcMAE: Ocean Masked Autoencoders for Biogeochemistry Prediction](https://arxiv.org/abs/2612.39547) | OcMAE提出了一种自监督预训练框架，通过将连续卫星观测离散化以自然处理缺失值，并利用2003-2023年大规模卫星观测数据进行掩码自编码器预训练，从而显著改进海洋生物地球化学的下游预测任务。 |
| [^28] | [From Observed Trade-Offs to Learned Behavior in Autonomous Driving](https://arxiv.org/abs/2612.39539) | 该论文从真实自动驾驶轨迹数据中提取风险、效率与平顺性之间的行为权衡并构建经验帕累托前沿，进而训练强化学习智能体据此调节跟驰行为，在全部三个行为维度上均取得提升。 |
| [^29] | [Provably Unforgettable RL: Formal Guarantees for Mitigating Catastrophic Forgetting in Continual Reinforcement Learning](https://arxiv.org/abs/2612.39528) | 提出PURL方法，这是首个在持续强化学习中无需访问旧任务数据、即可为单个共享策略的灾难性遗忘缓解提供形式化保证并认证策略保留性能的方法。 |
| [^30] | [Machine learning holomorphic modular forms via eta products](https://arxiv.org/abs/2612.39526) | 本文证明在模性假设下，经适当数据集训练的Transformer模型能够从有限的傅里叶系数中可靠地重构并预测全纯模形式的eta乘积及其和。 |
| [^31] | [Variational Imaging with Total Deep Variation: A Foundational Regularizer for Inverse Problems](https://arxiv.org/abs/2612.39524) | 该论文将全深度变分扩展为噪声条件化的平滑能量模型，仅通过去噪训练即可作为通用基础正则化器应用于任意逆问题，在MRI、CT等任务上以极少参数量明显超越即插即用和端到端模型。 |
| [^32] | [Distributed Natural Policy Gradients with Poissonized Determinantal Averaging](https://arxiv.org/abs/2612.39511) | 该论文提出泊松化行列式平均（PDA）方法，使每个工作节点仅需通信一个参数大小的方向和一个标量，即可实现分布式自然策略梯度估计，并能达到与池化批次相同的统计精度。 |
| [^33] | [S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor](https://arxiv.org/abs/2612.39510) | 该论文提出S1bylSense框架，将验证器基础化形式化为计算投资问题，理论上证明概率校准和分辨率（而非决策准确率）决定预期回报，并将单次推理的系统1模型用作经过校准的“计算投资者”，智能分配系统2的沙盒探索与验证器修订算力，从而实现无需真值标注的验证器递归自我改进。 |
| [^34] | [The Goodhart mirage: how frontier benchmarks distort rankings and inflate optimization gains](https://arxiv.org/abs/2612.39507) | 该论文通过约5万次rollout的Oracle审计发现，官方基准验证器存在严重误判（召回率仅69%、精确率80%，20个基准中仅5个达标），并揭示排行榜排名取决于各模型召回率与精确率比值的差异而非平均错误率，从而解释了基准如何扭曲排名并夸大优化收益。 |
| [^35] | [Renewable sparse tensor-on-tensor regression with modewise subspace correction](https://arxiv.org/abs/2612.39497) | 该论文提出MRT-SC方法，通过逐模态子空间修正构建半正定Gram替代矩阵，避免历史Gram矩阵的二次存储成本，实现流式数据下稀疏张量对张量回归的高效可更新估计，并给出分离各类误差来源的有限样本理论保证。 |
| [^36] | [Learning Dynamics Reveal Adversarial Distance and Membership Risk](https://arxiv.org/abs/2612.39494) | 该论文提出利用训练过程中可近乎零开销收集的累积样本损失（CSL）和累积样本梯度（CSG），在理论上建立它们与对抗距离和成员推断风险之间的联系，从而无需迭代攻击或重复训练即可高效评估样本的对抗鲁棒性与隐私泄露风险。 |
| [^37] | [Beyond Annotator Agreement: A Calibrated Three-Family Ensemble with Crop Refinement for Solar Filaments](https://arxiv.org/abs/2612.39455) | 该论文提出由三个编码器家族网络集成并结合裁剪细化与无标签支柱生长的校准式后处理方法，在太阳暗条分割任务上取得0.4668的折外PQ，超越了标注者之间仅0.34的一致性水平。 |
| [^38] | [Learning Theory of Mini-Batch SGD for Two-Layer Kolmogorov-Arnold Networks](https://arxiv.org/abs/2612.39443) | 本文为双层Kolmogorov-Arnold网络的小批量SGD建立了统一学习理论，覆盖所有批量大小（含标准SGD和全批量GD作为特例），并给出了高概率优化误差界 $\widetilde{\mathcal O}(1/(\gamma^2\eta T))$ 与总体风险界 $\widetilde{\mathcal O}(1/(\gamma^2n))$。 |
| [^39] | [Finite Difference Based Numerics-Informed Neural Networks for the Heat Equation](https://arxiv.org/abs/2612.39432) | 本文提出一种以pocket U-Net架构最小化向后欧拉有限差分残差的数值信息神经网络方法来求解热传导方程，证明了在时间步长与网格尺寸上最优的误差界，并可通过仅在精选时间步上训练来降低计算成本而不损失最终精度。 |
| [^40] | [Plug-in Posteriors: From Point Estimates to Structured and Interpretable Uncertainty](https://arxiv.org/abs/2612.39430) | 提出了一种轻量级的“即插即用后验”后处理方法，可为任何成像逆问题重建方法附加结构化、可解释的不确定性量化，其闭式解析形式无需真值即可视觉化描述重建误差结构，且后验均值通常显著提升基线重建精度。 |
| [^41] | [Co-Evolving Large Language Model with Vehicle Routing Solver: An LLM-Evolved Hybrid Genetic Search](https://arxiv.org/abs/2612.39417) | 该论文提出EvoHGS框架，通过让大语言模型与进化搜索协同进化，自动生成并改进启发式算子，从而在整个车辆路径问题家族上自动提升混合遗传搜索的性能。 |
| [^42] | [Multiparameter Persistent Topological Laplacians for Drug Discovery](https://arxiv.org/abs/2612.39413) | 提出了多参数持续拓扑拉普拉斯（MPTL）框架，通过多参数过滤整合互补分子属性构建分子指纹，结合调和与非调和谱信息用于蛋白质-配体结合亲和力预测和分子分类任务。 |
| [^43] | [IFICON: Spike-driven in-context operator learning with graded spike-count neurons](https://arxiv.org/abs/2612.39403) | 提出了首个脉冲驱动的上下文算子网络IFICON，通过分级IF神经元传递整数脉冲计数、无除法线性注意力以及折叠进阈值的归一化，在19类微分方程问题上仅用五个示例即达到0.065的平均相对误差，能耗比同等规模稠密网络低约五倍。 |
| [^44] | [Learning of neural network field theory](https://arxiv.org/abs/2612.39401) | 本文以单个量子谐振子的两点函数为例系统研究了神经网络场理论（NNFT）中权重分布的学习方法，发现多层网络中使用方波激活函数能够实现两点函数的精确学习。 |
| [^45] | [Marginal Optimization Value of Evidence for Constrained Allocation](https://arxiv.org/abs/2612.39396) | 本文提出MOVE证据获取规则，通过量化证据对可行分配之间效用差异不确定性的边际优化价值（而非单纯减少不确定性），指导约束资源分配中的证据选择，并与重新优化价值建立了理论联系。 |
| [^46] | [PARA: Patch-based Adaptive multi-Resolution, time-Advancing and scale-equivariant neural hyperbolic PDE solver](https://arxiv.org/abs/2612.39386) | PARA通过将解表示为多分辨率局部补丁树并引入尺度归一化，构建了一个在构造上具有尺度等变性的轻量级双曲偏微分方程神经求解器。 |
| [^47] | [Least Squares for Robust Value Function Learning](https://arxiv.org/abs/2612.39376) | 该论文提出将条件扩散模型的转移建模与稳健价值学习相分离的框架，通过最小二乘方式最小化经验 Bellman 残差来估计 KL、TV、W₂ 和 χ² 模糊集下的稳健最优动作价值函数，并在无需 Bellman 完备性假设的条件下建立了非渐近误差界。 |
| [^48] | [M2E: Lightweight Motion-to-Emotion Inference for Edge-Oriented Micro-Expression Recognition](https://arxiv.org/abs/2612.39371) | 提出轻量级微表情识别框架M2E，将运动补偿后的面部动态编码为12维FACS引导的区域特征并用加权RBF-SVM分类，以极低的计算成本实现了高精度且可解释的边缘端微表情识别。 |
| [^49] | [Cluster Structure Predicts and Improves Transfer Across Graphs](https://arxiv.org/abs/2612.39367) | 论文证明图的聚类结构能否对齐类别决定了跨图迁移效果，并提出无需训练的聚类先验推断（CPI）方法——按聚类类别先验重加权模型后验，理论上有准确率保证，实证上将GraphAny的少样本准确率在16个图上提升1.9个百分点。 |
| [^50] | [With Secret Steps, Thou Walkest: Privacy-Aware Continual Gait Recognition with Task-Specific Modulation and Wavelet Replay](https://arxiv.org/abs/2612.39364) | 该论文提出一种隐私感知的持续步态识别策略，在冻结骨干网络后每个任务仅训练LoRA适配器，利用任务专属秘密序列的码分调制层隐藏任务嵌入以抵御成员推理攻击，并通过小波生成回放用合成样本替代真实样本存储，从而在抵抗灾难性遗忘与隐私攻击的同时保持识别精度。 |
| [^51] | [Towards Minimax Optimal Regret Bounds for Stochastic Contextual MDPs](https://arxiv.org/abs/2612.39355) | 该论文提出了带反事实占据奖励的乐观值迭代算法 OVI-CMDP，通过轨迹级 Hellinger 置信界分析，将随机上下文马尔可夫决策过程的遗憾界对视野的依赖从 $H^4$ 显著改进至近似线性，逼近已知动力学假设下的 $\sqrt{H}$ 下界。 |
| [^52] | [FlashAdapter-KV: Post-Training Cross-Layer Latent Indexing for SSD-Based Sparse Attention Serving](https://arxiv.org/abs/2612.39343) | 论文提出FlashAdapter-KV，一种训练后的头保持式跨层组共享INT4潜在键索引方案，使基于SSD的稀疏注意力服务在隐藏SSD延迟的同时，避免了跨头键蒸馏导致的“少数尖峰头饥饿悖论”，大幅提升RULER-32K多针检索精度。 |
| [^53] | [Contrastive Learning via Geometric Variational Analysis of Score Landscapes](https://arxiv.org/abs/2612.39334) | 本文通过Hadamard第一变分公式对分数景观进行几何变分分析，建立了任务容差与参数空间学习方向之间的几何桥梁，为评估对比学习中单个训练比较及其损失聚合的任务效用提供了统一的理论框架。 |
| [^54] | [Evaluating Antimicrobial Resistance Prediction Across Bacterial Pathogens and Unseen Lineages](https://arxiv.org/abs/2612.39329) | 本研究通过比较随机、序列型和基于家族三种数据划分策略，揭示了传统随机划分因测试分离株在训练集中存在大量遗传近亲而高估抗菌药耐药性预测的泛化性能，并提出基于家族的划分方法可消除这种数据泄漏、实现对未见谱系更真实的模型评估。 |
| [^55] | [Beyond Representation Collapse: How Action Learning Reshapes JEPA Features for Robot Manipulation](https://arxiv.org/abs/2612.39328) | 该研究揭示了防止JEPA表征坍缩的高斯匹配程度与机器人操作的控制性能并无一致关联，并设计了结合连续观测与任务标记的紧凑动作头，实现视觉编码器的端到端适配。 |
| [^56] | [What Attention Attends to in Hyperbolic PDE Operator Learning with PITT](https://arxiv.org/abs/2612.39322) | 通过直接干预实验证明，PITT在求解双曲偏微分方程时确实利用注意力机制进行特征线回溯——阻断特征键集的注意力导致的误差是对照组的57至263倍，且注意力偏移与回溯位移显著相关，但该跟踪能力在单Riemann问题上仍不完整。 |
| [^57] | [Hidden Probabilistic Structures in Depth-2 Neural Networks](https://arxiv.org/abs/2612.39320) | 该论文受统计力学系综思想启发，揭示了tanh激活的深度为2神经网络中隐藏的概率结构，为高斯加权厄米特基和广义傅里叶基构造了精确表示，其中网络参数被显式表达为独立高斯随机坐标的函数。 |
| [^58] | [Learning Random Diffeomorphisms and Stochastic Flow of Diffeomorphisms on Compact Manifolds](https://arxiv.org/abs/2612.39319) | 本文提出了在连通仿紧光滑流形上构造性地学习微分同胚随机流的方法，并证明了对于紧流形，理论上可以学习其单位连通分支中的任意随机微分同胚。 |
| [^59] | [A New Definition of True Negatives in Multiclass Classification](https://arxiv.org/abs/2612.39271) | 该论文指出传统真负例定义在多分类场景下会因TN比例膨胀而虚高性能指标，并提出TN$^\alpha$和TN$^\beta$两种新的真负例定义来修正这一问题。 |
| [^60] | [Evolvable Out-Of-Distribution Detection](https://arxiv.org/abs/2612.39268) | 该论文提出了一种可演化的分布外检测框架，利用大语言模型在部署后通过语义诱导优化算法持续优化OOD文本描述，从而使检测器能够从测试环境中持续学习并提升对多样OOD场景的泛化能力。 |
| [^61] | [MV-JEPA: A World Model for Planning across Observation Conditions](https://arxiv.org/abs/2612.39254) | 提出多视角联合嵌入预测架构 MV-JEPA，通过跨视角预测实现对相机位姿和背景等观测条件的不变性，在规划时仅需单个当前视角和一张目标图像即可完成跨观测条件的目标条件规划。 |
| [^62] | [DashFORL: Stabilizing and Accelerating Contact-Rich First-Order Reinforcement Learning](https://arxiv.org/abs/2612.39249) | 提出DashFORL训练框架及BatchSHAC算法，通过对模拟器、学习算法和网络架构的协同改进，解决了碰撞检测求导的常见陷阱，从而稳定并加速了接触密集型任务上的一阶强化学习训练。 |
| [^63] | [Bounded-Memory Dirichlet Process Posterior Sampling: Logarithmic Regret Where Parametric Approximations Stall](https://arxiv.org/abs/2612.39248) | 该论文提出了一种有界内存、常数时间的狄利克雷过程后验采样近似方法（结合无放回蓄水池采样与有限stick-breaking截断），在拉普拉斯参数化近似停滞失效的多峰、重尾老虎机奖励场景中实现了对数遗憾。 |
| [^64] | [Don't Just Flag Errors, Show Models a Way Forward - SteerGen: Steering LLM agents with data-temporal policies](https://arxiv.org/abs/2612.39241) | 本文提出声明式时序数据策略语言WO-TDL，使护栏在拒绝违规动作时不仅标记错误，还能生成可执行的纠正性反馈，引导LLM智能体在多步任务中遵循领域策略并继续推进任务，避免任务放弃或重复出错。 |
| [^65] | [Approval Is Not Discovery: When Can a Model of the Scientist Steer a Discovery Agent?](https://arxiv.org/abs/2612.39205) | 本文证明，以“与科学家意见一致率”来认证AI审查模型的标准存在缺陷——它可以放行一个仅凭表面合理性判断、准确率更低的预测器，却拒绝一个能完全正确预测实验结果的模型，因此基于一致性的认证无法保证科学发现决策的质量。 |
| [^66] | [In-gram: In-Context N-gram Memory for Hybrid Language Models with Fewer Attention Layers](https://arxiv.org/abs/2612.39155) | In-gram通过N-gram哈希寻址的上下文记忆槽位以每词元恒定成本实现文本逐字回忆，使混合语言模型能大幅减少甚至完全去除softmax注意力层并获得更低损失。 |
| [^67] | [Exploiting Continuous and Morphological Symmetries for Learning Quadrotor Dynamics](https://arxiv.org/abs/2612.39153) | 该论文通过将连续空间对称性与离散形态对称性相结合（利用商空间约简与有限群平均），学习四旋翼前向动力学模型，相比无约束学习基线将姿态误差最多降低37%，并在真实地面机器人上得到验证。 |
| [^68] | [Probabilistic Robust Multi-Objective Bayesian Optimization via Path-wise Risk Measures of the Realized Front](https://arxiv.org/abs/2612.39133) | 针对概率鲁棒多目标贝叶斯优化中基于MVaR集合并集超体积评分的缺陷，本文提出了一种在联合噪声实现下评估所有设计、并对已实现前沿应用下尾风险泛函的路径级风险度量方法。 |
| [^69] | [ufakzeka-2: Building and Evaluating a 1.5B-Parameter Turkish-First Language Model](https://arxiv.org/abs/2612.39131) | ufakzeka-2 通过重建土耳其语词表、350亿token的继续预训练和多阶段后训练，将 Qwen3.5-2B-Base 改造成一个在土耳其语任务上显著超越原模型、但英语和代码能力有所下降的15亿参数土耳其语优先开源语言模型。 |
| [^70] | [Some Things Are Best Left Remembered: The Privacy Cost of Forgetting in AI Agents](https://arxiv.org/abs/2612.39085) | 本文提出“遗忘的代价”概念，证明删除AI智能体记忆这一标准隐私做法反而可能比保留记忆泄露更多信息（因重置了维持选择一致性的随机性），并证明仅存储与用户无关秘密种子的记忆设计可避免该代价。 |
| [^71] | [Binary Imbalanced Classification under Random Classification Noise](https://arxiv.org/abs/2612.39080) | 该论文提出了一种在噪声率和少数类占比均未知的条件下，通过结合经验风险最小化与自适应细化程序来估计噪声率和少数类占比，从而在随机分类噪声下实现高召回率和高精确率二元不平衡分类的方法。 |
| [^72] | [Causal Hypergraph Memory for Self-Evolving Multimodal Multilingual Agentic RAG](https://arxiv.org/abs/2612.39079) | 提出了因果超图记忆框架RMMMCHM，通过捕获实体、模态和语言之间的高阶关系并实现自进化记忆，显著提升了多模态多语言RAG的检索与生成性能，尤其有利于低资源语言。 |
| [^73] | [When Combining Sources Improves Estimation but Hurts Retrieval](https://arxiv.org/abs/2612.39071) | 将独立信息源与少样本结合虽能改善对检索目标的估计，但因无关记录的竞争反而可能降低检索精确率，且这种反转效应随返回列表长度呈现两个阈值的变化规律。 |
| [^74] | [Production Debiasing of Open Multilingual MoE Models: Same-Base Distillation, Orthogonal Merging, and Safety Recovery](https://arxiv.org/abs/2612.39059) | 该论文提出LarsAI，通过同基座蒸馏、三厂商评审过滤、KnOTS SVD正交合并与本地安全DPO等方法，在单工作站上实现紧凑多语言MoE模型的去偏与安全恢复，并诊断出事实错误主导剩余失败的“标量指标遮蔽”问题。 |
| [^75] | [Shutdownable Agents through Length-Neutral Policy Optimization](https://arxiv.org/abs/2612.39056) | 本文提出长度中性策略优化（LNPO）算法，通过训练智能体对自身轨迹长度保持中性，在不损害任务性能的前提下将智能体的关停抵抗行为降低42-76%。 |
| [^76] | [SPS: Sufficient Patch Selection for Information-Preserving Time Series Forecasting](https://arxiv.org/abs/2612.39054) | 本文提出充分补丁选择器（SPS）这一即插即用模块，将时间序列预测中的补丁化重构为候选生成与候选选择两个阶段，通过频谱引导的多尺度候选区间和近似后验保持目标，学习保留一个紧凑补丁子集以完整保持回看序列的预测分布。 |
| [^77] | [ShiKuang: Autoregressive in Time, Parallel in Polyphony](https://arxiv.org/abs/2612.39052) | ShiKuang 提出了一种在时间轴上自回归规划起音、通过掩码扩散并行生成复音的音乐生成模型，单遍即可达到每秒 89.5 个音符的高吞吐量，并在协和度与乐器覆盖准确性上显著超越现有并行生成方法。 |
| [^78] | [Difficulty Is Not Capability: A Systematic Study of Specialist-VLM Fusion under Accuracy-Cost Constraints](https://arxiv.org/abs/2612.39045) | 该论文提出“修正-破坏”分析框架，系统性研究了准确率-成本约束下专家感知模型与VLM融合的四个关键决策（何时融合、传递什么信息、如何分解任务、分配多少推理），发现识别任务中基于置信度的延迟很少优于第二编码器融合，但当VLM具备高条件能力时融合可带来显著收益。 |
| [^79] | [SERESA: Selective Recurrence Restriction for State Space Duality Acceleration](https://arxiv.org/abs/2612.39043) | 该论文发现Mamba-2中SSD的递归贡献在头之间存在显著的时长异质性，大多数头仅需短程递归，据此提出无需训练的SERESA框架，通过选择性限制递归来加速预填充延迟。 |
| [^80] | [Universal Approximation by Neural Flows with Separation Structure](https://arxiv.org/abs/2612.39034) | 本文证明了在维度至少为2时，具有固定非线性场的神经流能够万能逼近所有保定向微分同胚的充要条件是该场具有非常数的弱散度且非射影，并将这一散度准则推广到了图像网格场景下的卷积受限情形。 |
| [^81] | [SimGuard: Context-Aware Anomaly Filtering via Similarity-Guided Error Detection](https://arxiv.org/abs/2612.39027) | SimGuard是一个上下文感知的错误检测框架，通过InfoNCE损失中的非对称温度解耦和温度课程学习强化难负样本判别能力，并在推理时利用相似性加权投票作为事后过滤层，帮助企业从海量标记异常中可靠识别真实错误而不压垮人工调查员。 |
| [^82] | [Continuous Authentication via Keystroke Biometrics with TempCharBERT](https://arxiv.org/abs/2612.39024) | 本文通过更长的训练预算、基于验证的检查点选择和多目标超参数优化，将TempCharBERT击键生物特征认证的平均等错误率从17%降至12%，并将其嵌入连续身份认证架构，验证了其在真实用户群体部署中的有效性。 |
| [^83] | [Fusion of Molecular Experts: Large Language Models for Multi-Objective Photoswitch Design](https://arxiv.org/abs/2612.39015) | 提出“分子专家融合”（FoME）框架，让多个大语言模型专家各自优化不同量子化学性质，并借助量子化学反馈进行迭代微调，成功设计出活化能垒更高、更适用于分子太阳能热储存的光开关分子。 |
| [^84] | [Tapering Neural Networks with Temporally Aggregated First-Order Importance](https://arxiv.org/abs/2612.39014) | 本文提出 TAPER 方法，通过对权重一阶重要性估计进行时间聚合来增强渐进剪枝决策的统计稳健性，在 CIFAR 和 ImageNet 数据集上对 VGG、ResNet 及 ConvNeXt 等架构的剪枝效果优于现有最先进方法。 |
| [^85] | [Answer Graders in LLM Math Reasoning Repositories](https://arxiv.org/abs/2612.39009) | 本文系统研究了LLM数学推理代码库中被广泛复制使用的答案评分器，发现不同评分器对同一批模型答案的判定结果差异巨大（接受率从6.8%到57.7%，而人类接受率为55.9%），且普遍存在eval()安全风险，呼吁论文报告所用评分器并维护复制的评分代码。 |
| [^86] | [Nonlinear Label Budgets: How Geometry Determines Prediction Risk](https://arxiv.org/abs/2612.39003) | 该论文提出“非线性标签预算”框架，刻画了已知光滑流形上高斯观测的最优预测风险，证明风险常数呈由导数空间维度决定的阶梯状规律并在 $k\asymp\sqrt n$ 处发生曲率转变，同时表明极少量先导标签即可消除固定仿射方法风险中的发散因子。 |
| [^87] | [From Linear Sequences to Conceptual Graphs: Structural Topology of Chain-of-Thought Reasoning in Large Reasoning Models](https://arxiv.org/abs/2612.38979) | 该论文提出“推理流网络”框架，将思维链推理轨迹建模为由12种功能角色构成的结构化网络（序列视图、马尔可夫转移图、语义图），从而有效预测推理轨迹能否得出正确答案，且无需重新调参即可跨模型泛化。 |
| [^88] | [Training Variability as a Threat to Conclusion Validity: A Variance-Aware Evaluation Methodology Illustrated on the CPC18 Choice Prediction Benchmark](https://arxiv.org/abs/2612.38976) | 本研究将方差感知评估方法应用于CPC18选择预测基准，发现单次运行评估极不可靠（模型排行榜误排率高达83%），证明采用多随机种子、区分方差来源的评估方法对获得可靠结论至关重要。 |
| [^89] | [Diffusion-Based Data Augmentation for Grapevine Disease Classification via Three-Level Token Conditioning](https://arxiv.org/abs/2612.38970) | 提出了一种三级多token微调策略DB3T，在单个扩散模型中通过分别对叶片共性特征、健康状况和实例特定形态进行条件控制，生成多样化的葡萄藤病害图像，从而有效增强病害分类的训练数据集。 |
| [^90] | [The Impact of Performance Variability on Neural Network Evaluation and its Implications for Model Design](https://arxiv.org/abs/2612.38964) | 本研究通过分析超过12,000次训练运行发现，神经网络训练的随机性会严重影响基于单次运行的设计决策（33%至56%的消融研究会错过最佳配置），因此模型评估应当刻画性能结果的分布，而不能仅依赖单次运行的点估计值。 |
| [^91] | [When Independent Noise Outranks Correlated Signal: Max-Selection Bias in Random Forests](https://arxiv.org/abs/2612.38959) | 随机森林的最大选择分裂机制在特征相关时会产生系统性偏差，使独立噪声特征赢得更多分裂并被误判为比相关信号特征更重要。 |
| [^92] | [Tilt and Hide: Instance-Optimal Identity Testing at Every Distance and Confidence Level](https://arxiv.org/abs/2612.38951) | 该论文首次对任意参考分布、任意距离参数 $\varepsilon$ 和置信度水平 $\delta\le1/3$ 在常数因子内完整确定了恒等检验的样本复杂度，并通过显式的“隐藏容量”刻画统一解决了此前悬而未决的问题。 |
| [^93] | [RefractLoop: Decoupling Write Boundaries from Read Depth for Memory-Preserving Hierarchical Recursion](https://arxiv.org/abs/2612.38938) | RefractLoop 通过将 KV 内存的一次性写入与读取深度解耦，配合自上而下的粗到细注意力、因果 EMA 边界路由器和父级权重传播等机制，解决了自适应深度递归 Transformer 中提前停止导致 KV 状态退化的问题，实现了记忆保持的层次化递归。 |
| [^94] | [Selective Prototypical Alignment with Negative Mixup for Multi-Positive and Unlabeled Learning](https://arxiv.org/abs/2612.38933) | 该论文提出SPA-Mix方法，无需真实类别先验即可通过动态负样本库发现可靠负样本监督，并结合选择性原型对齐与负样本混合学习判别性表征，解决了多正类无标注学习中冲突监督导致决策边界不完善的问题。 |
| [^95] | [A harmonised multiscale dataset of human and Earth systems across political jurisdictions](https://arxiv.org/abs/2612.38928) | 该研究提出了Matrioskale数据集，将1850-2025年间来自80个开放数据源的19,137个人类与地球系统指标统一整合到行政区、国家、国家组和全球四个嵌套空间层级上，并提供领土与人口加权平均值，从而消除跨尺度分析中的隐性不一致性。 |
| [^96] | [Understanding and Preventing KV Capacity Driven Metastability in Agentic LLM Serving](https://arxiv.org/abs/2612.38927) | 本文揭示了LLM服务中KV缓存需求随负载超线性增长，并发现智能体式服务中短暂的请求突发会通过正反馈循环触发持久的“亚稳态”性能崩溃，进而提出理解与预防该故障的方法。 |
| [^97] | [Profiling Batch-1 Serving for a Frozen 552B Sparse MoE: Bandwidth Walls, Routed-Expert Orthogonality, and Geometry-Aware Approximations](https://arxiv.org/abs/2612.38926) | 该论文通过对冻结552B参数稀疏MoE模型在批大小1、严格p05尾部保证下的预先注册证伪式剖析，证明在用批量TCP消除外部表延迟瓶颈后，精确服务必然撞上内存带宽墙，并从路由专家正交性与几何感知近似的角度探索突破路径。 |
| [^98] | [Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks](https://arxiv.org/abs/2612.38902) | 该预注册研究将反密谋安全规范分解为两组条款，在不可完成的编码任务上发现，禁止隐蔽行动与欺骗的“反密谋原则”是减少模型作弊的关键成分——单独使用即可将作弊率从47%和68%降至接近0%。 |
| [^99] | [Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling](https://arxiv.org/abs/2612.38896) | 该论文针对弱智能体产生的轨迹很少能到达任务后期阶段、导致上下文蒸馏等无环境学习方法收益受限的问题，提出瓶颈上采样方法，仅凭部署时留下的轨迹即可有效改进语言智能体。 |
| [^100] | [JaxPeakFit : Accelerated Multi-Peak Fitting with JAX](https://arxiv.org/abs/2612.38894) | JaxPeakFit 是一个基于 JAX 的多峰拟合工具，利用自动微分和 Adam 优化器计算精确梯度，在保持拟合精度的同时大幅缩短运行时间并增强稳定性，并针对振动光谱学提供了峰种子设置、峰剪枝和逐峰参数约束等特色功能。 |
| [^101] | [Physics-Informed Wiener Chaos Operators for It\^o Stochastic Partial Differential Equations with Dynamics-Dependent Uncertainty Fidelity](https://arxiv.org/abs/2612.38890) | 该论文提出一种物理信息维纳混沌算子方法，无需轨迹模拟监督即可从模态残差学习伊藤随机偏微分方程的确定性伽辽金传播子，实现统计矩的直接计算，并具有小噪声一致相对方差稳定性的理论保证。 |
| [^102] | [Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training](https://arxiv.org/abs/2612.38888) | 该论文提出在完整的后训练轨迹中通过中间检查点的重复采样来追踪单个事实的回忆概率，发现即使总体准确率保持稳定，个体事实的回忆概率仍会反复出现大幅波动。 |
| [^103] | [When Should Gene Semantics Correct Graph-Based Perturbation Predictions?](https://arxiv.org/abs/2612.38866) | 提出图锚定语义路由（GSR）框架，使模型在无法观测真实响应的情况下，自适应地判断文本派生的语义信息应在何时、以何种程度校正基于图的扰动预测，从而提升单细胞扰动响应预测的可靠性。 |
| [^104] | [Matched Calendar Controls for State-Conditional Conformal Prediction in Periodic Time Series](https://arxiv.org/abs/2612.38862) | 本研究通过匹配日历分箱的对照实验发现，在日误差模式稳定的全部14个设置中，简单的日历分箱均比基于学习状态的分组获得更低的Winkler分数，表明状态条件共形预测的改进可能仅来自对日周期的编码。 |
| [^105] | [The Bitter Lesson in Retrosynthesis: Minimal Agent Shells vs. Specialized LLM Harnesses](https://arxiv.org/abs/2612.38860) | 在逆合成规划任务中，仅配备 Python、RDKit 等基础工具的极简通用编程智能体能与复杂的专用大语言模型化学框架相媲美，印证了“苦涩教训”在该领域同样适用。 |
| [^106] | [SymbolicLight V3: Native Activation-Sparse Dual-Path Language Modeling, Gaussian Sparsity Fixed Points, and Cross-Tier Hardware Execution](https://arxiv.org/abs/2612.38845) | SymbolicLight V3通过UnitRMSNorm结合连续FirmShrink，在无需L1惩罚的情况下建立了可解析的高斯稀疏不动点，实现了原生激活稀疏的双路径语言模型，同时解决了前代版本在稠密GPU上运行慢和模型质量落后约18%的两大问题。 |
| [^107] | [CONO: Chain of Neural Operators](https://arxiv.org/abs/2612.38825) | 提出即插即用的神经算子链（CONO），通过多次迭代应用共享层并借助卷积检查器恢复偏微分方程解变化的方向，从而在缓解过拟合的同时降低测试误差。 |
| [^108] | [OpenProblemBench: Counterexample Benchmarking LLMs on Constructing Refutations for Frontier Mathematical Conjectures](https://arxiv.org/abs/2612.38824) | 该论文提出 OpenProblemBench：反例（OPB-CE）基准，通过让大语言模型为前沿开放数学猜想构造反例反驳来评估其科研能力，其中 GPT-6.1 Sol 在 86 个菲尔兹奖得主相关猜想上发现 12 个被接受的反例（14.0%），显著领先于其他主流模型。 |
| [^109] | [Fine-Tuning World Models Without Losing Their Sense of External Forces](https://arxiv.org/abs/2612.38820) | 论文发现，在包含未记录外部拉拽力的数据上微调世界模型，会使模型将外力导致的运动误认为是机器人自身运动，导致外力检测率从98%骤降至2%，且常规的预测误差检验无法发现这一性能损失。 |
| [^110] | [Controlled Property Editing in Time-Series Foundation Model Representations](https://arxiv.org/abs/2612.38801) | 该论文提出PETS-FMR方法，通过解码器条件化的β变分自编码器，在冻结的时序基础模型表征中通过替换条件嵌入实现对正弦波频率和心电图心率等可解释属性的可控编辑，并在多个主流时序基础模型上验证了有效性。 |
| [^111] | [Interrogate, Then Read: Selective Observation Access for LLM Agents](https://arxiv.org/abs/2612.38798) | 该论文提出“先询问，后阅读”（ITR）方法，让LLM智能体先通过少量类型化问题探测观测内容，再由轻量级控制器根据答案概率判断是否值得完整阅读，从而在保持任务完成率的同时显著节省上下文令牌并降低端到端延迟。 |
| [^112] | [Structure-Preserving Graph Neural Operators for Dynamic State Estimation and Rare-Event Stability Assessment Under Heavy-Tailed Disturbances](https://arxiv.org/abs/2612.38786) | 该论文提出一种结构保持的概率图神经算子，无需隐状态训练标签即可重构未量测的发电机轨迹，并能在重尾扰动下量化稳定性边界穿越风险。 |
| [^113] | [Badgers: Generating Bad Data from Causal Graphs to Test Data-Driven Software](https://arxiv.org/abs/2612.38777) | 本文扩展了开源 Python 库 badgers，提出一种基于因果图的方法来生成缺失、不平衡、漂移、噪声和异常值等数据质量缺陷，以支持数据驱动软件的可复现鲁棒性测试。 |
| [^114] | [AnaGlyph: Contrastive Representation Learning for a Topology-Aware LLM on Analog Circuit Netlists](https://arxiv.org/abs/2612.38761) | AnaGlyph通过拓扑对比学习、网表-文本对齐和仅响应语言损失将Qwen3-14B大语言模型适配到原生SPICE模拟电路网表上，解决了语言模型的词元序列表示与电路拓扑语义之间的根本性不匹配问题。 |
| [^115] | [SVPINO: A Sensor-layout Variable Physics-informed Neural Operator for Spatial-temporal Electric Field Reconstruction](https://arxiv.org/abs/2612.38756) | 该论文提出SVPINO，一种传感器布局可变的物理信息神经算子，仅需在有限数量的传感器布局稀疏测量数据上训练即可泛化到未见过的传感器布局，实现高精度的时空电场重构。 |
| [^116] | [Generalizable Racing at the Limit Directly from Hardware Interaction via Reinforcement Learning](https://arxiv.org/abs/2612.38754) | 该论文提出基于模型的强化学习方法Infoprop Dyna，直接从真实硬件交互中学习，将学习到的动力学模型作为可信仿真器，从而无需精确仿真器和域随机化设计，即可在Mini Wheelbot不稳定平台上实现极限状态下的可泛化竞速。 |
| [^117] | [Cumulant Generating Function Classifier with Laplacian Mollifying Kernel Function](https://arxiv.org/abs/2612.38751) | 本文提出用拉普拉斯概率密度函数替代高斯函数作为平滑核来改进累积量生成函数分类器（CGFC），证明其在各类数据集上同样有效，但由于倾斜参数的存在区间受平滑核方差影响，需引入约束优化。 |
| [^118] | [Leveraging Pixel-Space Future Prediction for Saliency-Guided Visual Reinforcement Learning](https://arxiv.org/abs/2612.38739) | 该论文提出一种显著性引导的视觉强化学习方法，利用DeepLIFT计算像素对Q值的贡献并生成显著性掩码，通过惩罚掩码外像素被替换时Q值的变化来抑制无关背景特征的干扰，从而提升策略在视频背景等干扰环境下的鲁棒性。 |
| [^119] | [Deploying Tensor Network classifiers on IBM quantum computers](https://arxiv.org/abs/2612.38735) | 该研究开发了量子树张量网络（QTTN）以实现量子比特动态复用，在IBM最新的量子芯片上成功部署了针对完整MNIST和Fashion-MNIST数据集的分类器，分别实现了88.2%和75.9%的测试准确率，创下量子推理准确率新纪录。 |
| [^120] | [Analytical Differentiation of Rigid-Body Dynamics: A Tutorial with Articulus](https://arxiv.org/abs/2612.38728) | 本教程提出在体局部坐标系中微分递归逆动力学、并隐式微分正动力学且重用铰接体算法因子的方法，实现了无需构造雅可比矩阵、计算成本随刚体数量线性扩展的解析 JVP 和 VJP，并可扩展至接触、碰撞、模仿关节等多种场景。 |
| [^121] | [Robust Operator Learning under Realistic Noise](https://arxiv.org/abs/2612.38722) | 本文提出通过匹配批量预测分布与含噪目标分布的训练方法，使神经算子在无需去噪步骤、架构改动或干净数据的情况下天然具备对现实噪声的鲁棒性。 |
| [^122] | [Minimax Convergence Rates for Synchronous RVI Q-learning in Weakly Communicating MDPs](https://arxiv.org/abs/2612.38720) | 本文将弱通信MDP上同步RVI Q学习贪婪策略的期望次优性收敛速率提升至 Õ(n^{-1/6})，并通过构造实例证明该速率在相同步长下已是不可改进的极小极大最优速率。 |
| [^123] | [Coupled, Not Combined: Submodular Coupling of Helpfulness and Safety for Training-Free Alignment](https://arxiv.org/abs/2612.38706) | 提出耦合次模评分（CoSS），通过次模耦合将有用性与安全性要求配对共同评估，实现无需训练的大语言模型回复选择对齐。 |
| [^124] | [Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention](https://arxiv.org/abs/2612.38694) | 该论文发现移除DeepSeek闪电索引器的逐头ReLU几乎不损害检索能力，据此提出无需训练的线性索引器，将64个查询头精确折叠为单一分数，使每个键的点积计算从64次降为1次，从而大幅加速稀疏注意力的预填充过程。 |
| [^125] | [Regret Lower Bounds for Best-of-Both-Worlds Bandits under Self-Bounding Constraints](https://arxiv.org/abs/2612.38682) | 该论文证明了自约束条件下两全其美赌博机的最小最大遗憾下界，其与损坏水平相关的√(CS log(TΔ/C))项与Tsallis-INF算法已知上界的主项相匹配，并较已有下界结果有对数因子级别的改进。 |
| [^126] | [Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall](https://arxiv.org/abs/2612.38664) | 该论文提出事件条件化的循环模块 FLINT 与 EGAM，把昂贵的状态转移计算集中到事件边界处、并以加法和位运算实现固定大小的联想记忆，使前向速度比 Gated DeltaNet-2 快 1.2 倍且大幅降低乘累加计算量。 |
| [^127] | [Query-Free Adversarial Face Generation via Reference-Conditioned Composition](https://arxiv.org/abs/2612.38662) | 该论文提出一种无查询对抗人脸生成方法，利用公开人脸库和替代识别模型，生成具有攻击者指定种族或性别属性、却被目标人脸识别系统接受为参考身份的对抗人脸，揭示了识别模型中属性与身份信息共存带来的安全隐患。 |
| [^128] | [Will the Ships Come Back? Hedging the Recovery Assumption at Contested Maritime Chokepoints](https://arxiv.org/abs/2612.38648) | 该论文利用28个海上咽喉要道的卫星交通量数据，提出将“恢复”与“持续”两种情景等权重组合的对冲式预测方法，在不牺牲平均预测准确性的前提下，将严重预测错误的发生率从5.4%降至0.6%，为依赖可靠通行能力的规划者提供了应对交通中断后不确定恢复前景的实用工具。 |
| [^129] | [Tau2Braak: MRI-Free Tau-PET Braak Staging via Discrete Flow Matching for Alzheimer's Disease](https://arxiv.org/abs/2612.38638) | 该论文提出Tau2Braak方法，利用离散流匹配技术仅从单次Tau-PET扫描即可实现无需MRI的阿尔茨海默病Braak分期（0至VI期），并通过规则推演验证分期结果、用合成数据扩充训练集，从而降低检查成本并提升可及性。 |
| [^130] | [Memor: Scaling Flexible Memory Decoding for Spatial Intelligence](https://arxiv.org/abs/2612.38632) | 提出统一场景记忆模型 Memor，通过位姿与几何预训练构建一份潜在场景记忆，让 3D 点、相机光线、语言、生成等各类任务以各自查询读取同一记忆，冻结骨干仅训练解码器，即可在最多 2,048 个视图上无需光束法平差便达到或超越 SfM。 |
| [^131] | [ConvT3: Structured State Kernels for Convolutional State Space Models](https://arxiv.org/abs/2612.38631) | ConvT3通过结构化三对角Toeplitz张量等价实现了带扩展3x3状态核的卷积状态空间模型，突破了以往仅限1x1状态核的建模能力限制，并借助张量对角化实现了高效的并行训练。 |
| [^132] | [ERP-JEPA: A Latent World Model for Planning in Enterprise Software](https://arxiv.org/abs/2612.38630) | 提出ERP-JEPA——一个动作条件化的联合嵌入世界模型，可直接预测ERP软件中下一页面与隐藏数据库状态的潜在表示（无需生成文本），并发布首个将企业GUI动作与隐藏业务状态配对的公开数据集ERP-200k（含21.8万条ERPNext转换记录），在未见文档类型的规划任务中以68.9%的平均准确率超越各基线。 |
| [^133] | [Quantum Search-Assisted Sampled Attention: Paid Classical Access, Batched Coherent Evaluation, and Complexity Bounds](https://arxiv.org/abs/2612.38629) | 本文提出一种无需免费QRAM、在付费经典访问模型下的量子搜索辅助采样注意力算法，可同时近似因果注意力的前向输出与反向梯度，并给出完整的精度与复杂度界。 |
| [^134] | [Where learning can meet the new: a formal adjacent possible, tested on chaotic dynamics](https://arxiv.org/abs/2612.38619) | 该论文将Kauffman的“相邻可能”形式化为学习系统的能力边界——即超出经验一步、且由自身数据提取的知识恰好能提升预测的新情境——并提出一个无需新数据即可预先计算的比值来预判知识外推的收益，在混沌流学习实验中该比值在181个条件下成功排序收益，并达到约90%的oracle决策收益。 |
| [^135] | [Conformal Prediction for Multivariate Time Series Forecasting Under Heterogeneous Distribution Shifts](https://arxiv.org/abs/2612.38617) | 提出了边界感知保形重校准（BaCR），通过统一重校准器与逐分量跟踪器两种互补机制，解决多变量时间序列预测中异构分布漂移导致的分量级覆盖率失效问题。 |
| [^136] | [What Does Comparing Supervision Targets Identify? Separating Supervised Vectors from Candidate Weighting](https://arxiv.org/abs/2612.38601) | 该研究表明，在对称对比训练中，即使监督目标本身表现不佳，仅改变候选权重的计算方式（用参考目标计算权重而保留重缩放的向量）即可提升正确概念的平均排名，说明监督向量与候选权重分配的作用是可分离的。 |
| [^137] | [Repair Inference after Representation-Alignment Failure](https://arxiv.org/abs/2612.38591) | 该论文在EEG到图像检索任务中比较了岭回归与Procrustes对齐映射的半径替换与方向替换，发现对于未参与编码器训练的参与者，半径替换能恢复更多检索准确率，并提出利用评估标签计算精确准确率界限来选择缩放系数的方法。 |
| [^138] | [Reversal Blocking: Which Steps Must Stay in a Transformer's Chain of Thought?](https://arxiv.org/abs/2612.38583) | 该论文发现了“逆转阻塞”这一普遍现象：交换推理步骤的先后顺序会导致无思维链推理的Transformer准确率大幅下降，揭示了模型“计算结果”与“复用结果”之间的关键差距。 |
| [^139] | [Trust Region Q-Adjoint Matching on Product Manifolds for Genarative Reinforcement Learning](https://arxiv.org/abs/2612.38580) | 该论文将信赖域Q-伴随匹配扩展到欧几里得空间与三维旋转群的乘积流形，通过构造高斯-热核联合路径并推导出考虑坐标系运动的精简伴随方程，为基于黎曼流匹配的策略提供了熵正则最优漂移是连续更新唯一平稳点的理论保证。 |
| [^140] | [Memory as Program: Should Agents Run Their Experience Instead of Rereading It?](https://arxiv.org/abs/2612.38570) | 该论文提出MemAP框架，将智能体积累的经验配置为可执行程序，使其在决策时主动检索可迁移经验、计算基于回报的动作价值并强制执行动作许可约束，从而超越传统上仅将记忆作为建议性上下文供模型解读的被动方式。 |
| [^141] | [An EEG foundation model trained on 250,000 hours of clinical recordings from a single epilepsy center](https://arxiv.org/abs/2612.38557) | 该研究在单一癫痫中心约25万小时临床脑电图上预训练了无需脑电图专用架构的通用分层视觉Transformer基础模型（EPI-250K/EPI-300K），构建了迄今最大的单中心脑电图预训练语料库，并在冻结状态下于21个公开任务上与五个开源基础模型进行了对比评估。 |
| [^142] | [AutoSandbox: Driving Logs as Sandboxes for Efficient Reinforcement Learning of End-to-End Driving](https://arxiv.org/abs/2612.38555) | 该论文提出 AutoSandbox，将带标注的驾驶日志编译为具备反应式交通、可验证奖励和可重置状态的沙盒任务，并配合 DMR-PPO 算法在决定性时刻前重启训练、将特权标注仅传递给评论家网络且给出偏差理论界限，从而低成本实现大规模闭环强化学习驱动的端到端自动驾驶。 |
| [^143] | [Zero Total Correlation Is Not Enough: Input Routing Complexity, Projected Prefix Learnability, and Blind MI-Block Decomposition for Few-Step Discrete Alignment](https://arxiv.org/abs/2612.38539) | 该论文证明总相关为零不足以保证少步离散生成器的单步对齐有效性，并提出输入路由复杂度分析、投影前缀可学习性度量（与单步性质总变差的相关性达0.969）以及盲式互信息块分解方法，从而更准确地预测与诊断少步离散对齐的质量。 |
| [^144] | [ProFiMoE: Promotion-Aware Multi-Fidelity Inference for Mixture-of-Experts Models](https://arxiv.org/abs/2612.38535) | 该论文提出ProFiMoE框架，将MoE专家的执行空间从“完整或跳过”的二元模式扩展为“完整或轻量”的多保真度模式，并通过“升级效用”概念在执行前自适应分配专家保真度，从而在冻结的预训练MoE模型上有效降低推理成本。 |
| [^145] | [Rolling the Dice in Parameter Space: Backpropagation-Free Alignment of Flow Models](https://arxiv.org/abs/2612.38514) | 提出FlowDice方法，通过前向传播中的双向权重扰动与奖励差估计，无需反向传播即可对齐数十亿参数的文生图流模型，并在大幅降低计算成本的同时取得最佳综合奖励。 |
| [^146] | [FedSALTO: Two-Sided Filtering for Label-Skewed Federated Learning Under Byzantine Attacks](https://arxiv.org/abs/2612.38512) | FedSALTO通过支持感知损失、熵自适应蒸馏与服务器端双侧对齐过滤相结合，在标签严重倾斜和拜占庭攻击并存的联邦学习场景中有效识别并衰减异常更新，并提供理论保证。 |
| [^147] | [How Models Memorize vs. Generalize: Intervening via Features and Labels](https://arxiv.org/abs/2612.38506) | 本文首次在特征层面精确区分记忆与泛化，并揭示标签记忆会抑制特征记忆、同时引发特征泛化的相互作用机制，为深度神经网络的记忆与泛化提供了系统性理解。 |
| [^148] | [Adaptive Calibration for Reliable Recommendations](https://arxiv.org/abs/2612.38501) | 提出CARE自适应校准框架，通过损失监控和在线聚合机制动态调整推荐集合大小，在用户行为漂移下为任意推荐模型提供有限样本性能保证。 |
| [^149] | [Continual Learning Without Forgetting? An Empirical Study of Optimizer Choice](https://arxiv.org/abs/2612.38495) | 本研究通过系统实证发现，Muon优化器在持续学习中表现出的“少遗忘”实际源于其更弱的适应能力而非更好的能力保留，因为适应与遗忘高度相关（ρ=-0.92），表明优化器选择并不能真正解决灾难性遗忘问题。 |
| [^150] | [CONTRA-KD: Continuous Trajectory Alignment for Knowledge Distillation](https://arxiv.org/abs/2612.38488) | 该论文提出CONTRA-KD，一种基于连续时间动力学与常微分方程的新知识蒸馏范式，通过修正流学习学生到教师的校正流并结合课程式蒸馏策略，使学生同时与教师模型的中间表示及其特征演化动态对齐。 |
| [^151] | [PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters](https://arxiv.org/abs/2612.38485) | 提出PASTree框架，无需训练即可利用块扩散起草器中相邻token对的成对评分作为一阶近似条件概率来构建更准确的树状候选，克服了传统边际概率建树中候选排名不随上下文变化的缺陷。 |
| [^152] | [ENIGMA: Equivalent but Non-Isomorphic Computational Graphs for Model Training Acceleration -- LLM-Guided Optimization of Step Time, Peak Memory, and Numerical Error](https://arxiv.org/abs/2612.38482) | 提出ENIGMA方法，将整个训练过程形式化为统一的状态转移，并利用大语言模型根据十项主张发现等价但非同构的计算图重写方案，在一块RTX A6000上跨六个模型家族实现中位数1.408倍的训练加速，同时降低峰值内存并提升数值精度。 |
| [^153] | [Right Feature, Right Place: Residual-Driven Construction of Cauchy-Adaptive Physics-Informed Neural Networks](https://arxiv.org/abs/2612.38473) | 该论文提出柯西自适应物理信息神经网络（CAPINN），利用PDE残差自动联合选择特征族、位置和尺度，无需内部解标签即可跨时间区间重建基函数，在Benjamin-Ono和Peregrine波等基准问题上实现了低于10⁻⁶的相对L²误差。 |
| [^154] | [Safety-Aware Multi-Objective GIT-BO for High-Dimensional Treatment-Protocol Optimization](https://arxiv.org/abs/2612.38472) | 本文提出SAMO-GIT-BO，一种基于TabPFN基础模型并融合安全分类器的安全感知多目标贝叶斯优化方法，在32维胰岛素泵参数调优任务中将不安全评估次数减少3.6倍，同时保持相同的优化性能。 |
| [^155] | [ProtoCIL: Class-Incremental Learning for Protein Representations with Adaptive Prototypes](https://arxiv.org/abs/2612.38469) | 该论文建立了首个蛋白质类增量学习的系统性基准，并提出无需训练的ProtoCIL方法，通过自适应共享协方差组来解决冻结蛋白质编码器下异构嵌入几何的类别增量学习问题。 |
| [^156] | [A Memory-Efficient Convolutional Backbone for Operator Learning on Structured Grids](https://arxiv.org/abs/2612.38464) | 该论文提出一种面向结构化网格算子学习的内存高效卷积骨干网络，通过固定隐藏宽度、模块末端标量投影与分块激活重计算，峰值内存占用比 U-Net 减少 96%，同时具备逼近有限元稀疏层和条件稳定性的理论保证。 |
| [^157] | [Padong: Continuous-Time Wave Sequence Architecture for Asynchronous Trajectories and Oscillatory Systems](https://arxiv.org/abs/2612.38462) | Padong是一种无需微分方程求解器的连续时间波序列架构，通过阻尼波干涉与联想波积分机制，高效处理异步轨迹和振荡系统信号。 |
| [^158] | [Support-Safe Functional Spectra for Gauge-Invariant Language Model Interventions](https://arxiv.org/abs/2612.38454) | 该论文提出了一种规范不变的“支撑安全函数谱”判据及联合最优局部编辑器Safe-FSP-Direct，在三个模型家族的18项比较中全部胜出，显著提升了语言模型定向增强与抑制的效果，并在大尺度重缩放扰动下保持极高的稳定性。 |
| [^159] | [Anomaly Detection in Industrial Settings: Are Autoencoders Still Enough?](https://arxiv.org/abs/2612.38447) | 本文提出一种改进的卷积自编码器，采用单一模型同时训练所有类别，结合去噪与收缩策略以及在潜在空间上集成分类模块为每个类别确定最优阈值，在工业异常检测基准上相比基线模型性能提升超过1.5倍。 |
| [^160] | [Sampling by Target-Neighborhood Sensitivity for Accelerated Implicit Neural Representations](https://arxiv.org/abs/2612.38443) | 提出STaNS方法，通过将观测坐标视为目标邻域代表性点，并依据衡量锚定预测与局部目标行为不一致速度的敏感性指标动态采样信息量大的坐标子集，从而加速隐式神经表示的训练。 |
| [^161] | [Post-hoc detection of AI-generated proteins from sequence alone](https://arxiv.org/abs/2612.38435) | 提出了ALIBI，一个无需生成模型配合、仅凭蛋白质序列即可事后检测AI生成蛋白质且具备跨模型泛化能力的集成筛查模型，有效应对开源蛋白质设计工具带来的生物安全风险。 |
| [^162] | [A two-stage MCTS framework for multi-vibrator routing and activation-time scheduling under TD rule constraints](https://arxiv.org/abs/2612.38432) | 该论文针对TD规则约束下震源车路径与激发时刻紧密耦合的调度难题，建立了以最小化最大完工时间为目标的混合整数线性规划模型，并提出“约束确定性退火+MCTS”的两阶段求解框架，有效解决了大规模场景下的计算复杂性。 |
| [^163] | [Temporal Rules and Model Explanations for Threat Hunting: A Comparative Study](https://arxiv.org/abs/2612.38429) | 本文对比研究了六种可解释学习方法从带标签网络流量中生成威胁狩猎查询规则的能力，发现只有能感知事件顺序的时间规则方法才能恢复区分攻击与良性行为的关键时序模式，而基于主机级摘要的方法会失败，且主机级评分还可能掩盖被遗漏的攻击实例。 |
| [^164] | [Conservation Laws in Parameterized Quantum Circuits: Complete Characterizations and Rank Separation](https://arxiv.org/abs/2612.38417) | 本文为参数化量子电路建立了数据无关守恒律的几何理论，完整刻画了基本纠缠与强纠缠架构的有效训练维度，并指出非活跃参数方向源自酉参数化冗余与读取可观测量不可见的酉运动这两类机制。 |
| [^165] | [Predicting a Tennis Player's Skill Level Without Seeing the Player](https://arxiv.org/abs/2612.38414) | 该论文对THETIS数据集进行审计后发现，仅利用单帧边缘两条窄边带的逻辑回归即可在预测网球选手水平上超越所有骨架模型（89.9%对比84.4%），证明该数据集的技术分组标签与录制条件相纠缠，因此基于该标签的准确率并不能证明模型真正学会了判断运动技能。 |
| [^166] | [Exact Recovery in the Geometric Block Model via Graph Repair](https://arxiv.org/abs/2612.38401) | 该论文提出了一种利用非相邻顶点对信息的图修复算法，通过在共同邻居构成团的非相邻顶点间添加边，克服了现有基于删边方法的结构性局限，从而实现几何块模型的精确恢复。 |
| [^167] | [Transductive Generative Modeling: Learning Robot Policies that can Extend to Unseen Conditions](https://arxiv.org/abs/2612.38386) | 本文提出直推式生成建模（TGM），通过将支撑域外条件表示为域内锚点加位移的重参数化，并对扩散去噪函数或流匹配速度场施加可学习的双线性修正，使机器人策略能够泛化到训练分布之外的未见条件。 |
| [^168] | [Hybrid Riemannian Gradient Tracking for Decentralized Geodesically Convex Optimization](https://arxiv.org/abs/2612.38385) | 该论文提出混合黎曼梯度跟踪方法（H-RGT），通过在外围欧氏空间中存储和传递一阶跟踪变量、同时在流形上保持内在一致性与流形值更新，避免了向量传输和投影操作，解决了黎曼流形上去中心化测地凸优化缺乏全局线性结构的核心难题。 |
| [^169] | [Joint neural operator for efficient geothermal forecasting and inference under uncertainty](https://arxiv.org/abs/2612.38372) | 提出联合神经算子GeoUNO，可在渗透率不确定条件下高效实现地热储层温度与压力的联合预测、推断与设计，10年预测误差在八个对比模型中均为最低，且监测数据融合可将全场误差最多降低97%。 |
| [^170] | [Optimal Sliced Wasserstein via Slicing Measures](https://arxiv.org/abs/2612.38371) | 该论文提出最优切片 Wasserstein (OSW) 距离，将切片分布推广为仅需给出 Wasserstein 距离下界的切片测度，并在此类测度上最大化投影传输代价，从而获得比经典正交基切片方法更紧的 Wasserstein 距离下界。 |
| [^171] | [PUCS MinHash: Product-Union Consistent Sampling for Product Jaccard Similarity Estimation](https://arxiv.org/abs/2612.38366) | 该论文提出PUCS MinHash方法，首次实现了对乘积Jaccard相似度（J_prod）的估计，填补了现有MinHash方法只能收敛于加权Jaccard相似度（J_wt）而无法估计J_prod的空白。 |
| [^172] | [Skipped Tokens Are Not a Random Sample: A One-Token Correction for Sparse Attention](https://arxiv.org/abs/2612.38347) | 该论文揭示稀疏注意力中被跳过的标记因选择偏差而非上下文的随机样本，并通过截断高斯模型首次推导出修正标记的值和权重的闭式表达式，使得256个标记加一个修正标记即可在长上下文解码中优于使用1024个标记的传统稀疏近似。 |
| [^173] | [Composed Document Image Retrieval via Edit-Localized Patch Prediction](https://arxiv.org/abs/2612.38339) | 该论文提出了首个面向组合文档图像检索任务的基准数据集CDocIR（含22,925个三元组），其中目标图像是参考文档经过添加、删除、替换、移动或重排版等编辑后的版本，且要求模型能够区分同一文档的不同编辑版本。 |
| [^174] | [2CWAIL: Disentangling Suboptimality from Dynamics Mismatch in Cross-Domain Imitation Learning](https://arxiv.org/abs/2612.38318) | 本文提出2CWAIL统一框架，通过循环一致的潜在对齐模块和逆动力学模型，在演示次优、无动作标注且源域与目标域动力学失配的跨域模仿学习场景中，将演示质量的次优性与域间动力学差异解耦处理，并引入目标兼容性信号重新加权不完美演示。 |
| [^175] | [Discovering Hidden Nanoscale Features with Agent-Reviewed Active Learning Across Heterogeneous Parameter Spaces in Autonomous Microscopy](https://arxiv.org/abs/2612.38313) | 该论文提出了一种由LLM审查器驱动的多模态主动学习框架，能够在自主显微镜实验中动态切换并融合异构参数空间（结构深度核学习与坐标高斯过程回归），从而成功发现不出现在结构图像中的隐藏纳米尺度特征。 |
| [^176] | [Beyond Uniform Fisher Non-Degeneracy: Exploratory Compatible Regression for Policy Optimization](https://arxiv.org/abs/2612.38297) | 该论文放松了策略梯度全局收敛分析中普遍要求的均匀Fisher非退化性假设，提出在更新估计时从独立行为策略采样动作的探索性相容回归方法，使更新方向在次优平稳点处保持非零，从而改进策略优化。 |
| [^177] | [Separable latent evolution DeepONet for temporal extrapolation and efficient training on fine spatial grids](https://arxiv.org/abs/2612.38293) | 提出可分离潜变量演化DeepONet（SLED），通过编码器将初始场映射到低维潜变量状态、由经典积分器推进时间切向量，并用仅需计算一次即可复用的空间基函数进行解码，从而实现精确的时间外推和在细空间网格上的高效训练。 |
| [^178] | [LCRNet: Localized Covariance Representation Learning for EEG Decoding](https://arxiv.org/abs/2612.38277) | 提出了LCRNet框架，通过将时间特征分割为重叠片段并构建局部SPD协方差表示，再在对数欧几里得空间中结合逐类原型学习与可靠性感知聚合，提升了脑电图解码性能。 |
| [^179] | [Edit-Path Cache Repair for Long-Context Editing](https://arxiv.org/abs/2612.38268) | 提出无需训练的EPCR方法，通过追踪编辑传播路径并重放编辑条目及下游窗口，修复长上下文KV缓存编辑后的残余因果陈旧性，使生成结果与完整重计算保持一致。 |
| [^180] | [Mismatch Reveals Reliability: Robust Multi-View Learning against Test-Time View Noise](https://arxiv.org/abs/2612.38261) | 提出MRR框架，通过用其他带标签样本替换视图来构造受控对应失配，并利用标签一致性作为无需额外标注的任务目标，从中学得视图可靠性估计器，使多视图学习在面对语义失配、质量退化等混合测试时视图噪声时保持鲁棒。 |
| [^181] | [Threshold Kernels: How Discrete Jumps Govern Dense Low-Bit Training](https://arxiv.org/abs/2612.38260) | 该论文提出阈值核理论，揭示了直通估计训练中离散跳变（权重穿越阈值）的频率如何决定低比特神经网络训练的成功与否，并给出了稠密三层网络部署损失的收敛定律。 |
| [^182] | [DynAI: Coupled Dynamic Behavior Synthesis for Frontier LLM System Simulation](https://arxiv.org/abs/2612.38243) | DynAI提出两阶段“提取-合成”框架，通过耦合建模MoE路由、前缀KV复用、动态稀疏注意力和推测解码这四种动态机制，将模型行为与硬件时序解耦，实现对前沿LLM系统的准确端到端动态仿真。 |
| [^183] | [Out-of-Distribution Generalization of Neural Operators via Active Geometry Synthesis](https://arxiv.org/abs/2612.38241) | 提出主动几何合成（AGS）方法，通过主动学习合成神经算子最不确定的几何形状，显著提升神经算子对分布外几何特征的泛化能力。 |
| [^184] | [DASH: Drafting from Activations and State of Hybrids](https://arxiv.org/abs/2612.38234) | DASH 是一个面向门控线性注意力与全注意力混合架构大模型的推测解码块级草稿生成器，它首次同时读取目标模型的 GDN 循环状态与隐藏状态，并辅以权重共享二次草稿生成、低秩 logits 精炼器和被拒位置状态携带三项设计，从而显著提升草稿质量和生成速度。 |
| [^185] | [Darwin-27B: A Model with Domain-Specific Post-Training for Scientific Reasoning and Research Workflows](https://arxiv.org/abs/2612.38231) | Darwin-27B 是一个通过继续预训练和监督微调从 Qwen3.8-27B 适配而来的 27B 参数闭源模型，专为科学推理与研究工作流设计，在多项科学基准上取得优异成绩，并与 AIPOCH 开放科学工作台配合使用。 |
| [^186] | [Gated and Higher-Rank Delta Learning](https://arxiv.org/abs/2612.38228) | 本文从统一的加权岭回归目标推导出门控与高秩两种增量学习扩展（GDL、DDL-2 及其结合 GDL-2），给出更新的下降条件与算子谱分析，并在 LAMBADA、BABILong、MQAR、StateBench 等基准上展现出优于标准增量学习的性能。 |
| [^187] | [Self-Sampling Guess-Verify-Refine: Fast and Exact Top-K Selection for Long-Context Sparse Attention across GPU Generations](https://arxiv.org/abs/2612.38217) | 该论文提出自采样猜测-验证-精化方法，通过一次遍历实现长上下文稀疏注意力中精确Top-K选择的无状态快速计算，在跨世代GPU上相比传统基数选择实现约5-6倍几何平均加速。 |
| [^188] | [What Verifiers Miss and What They Must Tolerate in Sharded LLM Inference](https://arxiv.org/abs/2612.38215) | 本文揭示了分片LLM推理验证中的两大盲点：低维线性投影验证会留下可被恶意提供者精确利用的盲子空间（即使事后采样坐标，稀疏更改仍能在260个提示中的232-258个上逃过检测并损害输出），而全激活比较虽能消除盲区，却必须容忍诚实设备间的数值差异，作者为此推导了一阶误差界。 |
| [^189] | [Self-Taught Policy Improvement for Vision-Language Game Agents](https://arxiv.org/abs/2612.38204) | 该论文提出一种自学式策略改进框架，以推理标记而非动作标记作为视觉语言模型游戏后训练的对齐目标，无需人工标注专家轨迹即可让模型学会从原始像素玩游戏。 |
| [^190] | [Game-Theoretic Federated Aggregation for 6G Edge Intelligence Under Byzantine Attacks](https://arxiv.org/abs/2612.38202) | 该论文将6G联邦学习中防御者的聚合规则选择与拜占庭攻击者的投毒策略选择建模为有限零和博弈，通过线性规划求解均衡混合策略，实验证明均衡防御在异构数据场景下比固定的Krum和Multi-Krum聚合规则获得更高的最终验证准确率。 |
| [^191] | [Causal Zero-Shot State Estimation for Irregular Multivariate Time Series](https://arxiv.org/abs/2612.38200) | 该论文提出将因果状态估计作为显式中间任务，构建了一个在合成动力系统数据上预训练一次的注意力机制因果估计器，可对不规则采样的多元时间序列进行零样本的实时状态估计。 |
| [^192] | [Robust Federated Newton Methods via Convex Hull Search](https://arxiv.org/abs/2612.38183) | 该论文提出基于凸包搜索的两种联邦学习算法CHS和MCHS，将带凸包约束的分布式牛顿问题转化为权重优化问题，兼具快速收敛性和对异常设备的鲁棒性。 |
| [^193] | [Stochastic Bandit Convex Optimization with Blocking Constraints](https://arxiv.org/abs/2612.38178) | 该论文研究了带阻塞约束的随机赌臂凸优化问题，证明了最优基准可限制在全局极小点附近半径为 $2p\varepsilon$ 的球内，并据此提出了一种先学习低损失点、再用下置信界探索其邻域可行循环的算法，在满足阻塞约束的前提下有效控制遗憾。 |
| [^194] | [PAIR: A Private Agentic Ideation Recommender](https://arxiv.org/abs/2612.38177) | PAIR是一个完全运行在本地工作站上的隐私保护型智能体创意推荐系统，通过本地大语言模型生成、评审与修订候选研究想法，并借助脱敏泄露门控和本地成对锦标赛机制，在确保未发表创新想法不外泄的前提下推荐下一步研究方向。 |
| [^195] | [Diversity-Preserving RLVR via Information Projection](https://arxiv.org/abs/2612.38168) | 提出基于信息投影的β-Bregman策略优化（βBPO）方法，在提高推理准确性的同时避免RLVR过度锐化输出分布，从而保留基础模型的回答多样性。 |
| [^196] | [Learning Agentic Vision-Language Game Agents from Trajectory-Derived Supervision](https://arxiv.org/abs/2612.38157) | 该论文提出一种从轨迹到过程的监督框架，将游戏轨迹组织为以计划为条件的片段，从中学习具备“计划-执行-验证”能力的视觉语言游戏代理，从而比传统仅依赖动作标签的监督微调更充分地利用轨迹中蕴含的过程结构信息。 |
| [^197] | [Learning Gaussian Mixture Models using PSD Density Fitting](https://arxiv.org/abs/2612.38154) | 该论文提出一种基于PSD密度拟合的算法，在无分离性假设下从样本中学习高斯混合模型的密度评估器，运行时间仅为 d^{poly(1/λ_min)log(1/ε)}，避免了以往算法对维度的指数依赖或对分量数的双指数依赖。 |
| [^198] | [The Price of Noise in Online Imitation Learning](https://arxiv.org/abs/2612.38141) | 该论文刻画了在线模仿学习中专家答案以概率 η 被腐蚀时的最优样本复杂度，证明所需轮次数为 log|Π|/ε 乘以噪声代价因子 (1−η+η min(κ,H/ε))/(1−η)²，且单一算法在期望和高概率下均可达到该界。 |
| [^199] | [ResetGuard: Preparing Context Resets Ahead of Demand in On-Device Streaming Vision-Language Navigation](https://arxiv.org/abs/2612.38133) | ResetGuard 通过按观测标识复用视觉特征并提前在隔离键值状态中准备上下文重置，在保证输出与完全重算完全一致的前提下，将设备端流式视觉-语言导航的 32 步重置延迟从 2.1 秒降至 0.51 秒。 |
| [^200] | [Verifiable Disclosure Necessity for Tool-Using Agents via Zero-Knowledge Proofs](https://arxiv.org/abs/2612.38128) | 该论文提出 NeedProof 系统，让使用工具的 LLM 智能体通过零知识证明，在不泄露其专有工作流的前提下向用户证明每一次私有数据披露都是必要的（即请求无法再被缩减）。 |
| [^201] | [SMT-Guided Low-Rank Defense Against Data Poisoning in Vertical Federated Learning](https://arxiv.org/abs/2612.38117) | 提出SMT-LRGuard算法，利用良性嵌入低秩先验并将投毒行选择建模为有界布尔搜索问题（由SMT求解器求解），在垂直联邦学习训练过程中检测并修复被投毒的客户端嵌入，以防御后门数据投毒攻击。 |
| [^202] | [Robust Causal Predict-Then-Optimize: Linking Short-Term and Long-Term Metrics in E-Commerce for Cost-Aware Impression Allocation](https://arxiv.org/abs/2612.38114) | 该论文提出RC-PTO框架，将短期使用量建模为连接曝光与GMV等长期价值的连续因果剂量，结合交叉拟合双重鲁棒估计与多选择背包线性规划，实现了电商中成本感知且对因果不确定性鲁棒的曝光分配。 |
| [^203] | [Universality and Equivalence Classes in Machine Learning Dynamics](https://arxiv.org/abs/2612.38108) | 该论文通过分析非线性随机特征模型的有效动力学配分函数，建立了学习动力学中的对应态定律，区分了精确的对应态等价与渐近的临界普适性，并由此阐明了高斯等价定理的动力学起源。 |
| [^204] | [TASK: Scalable Task-Aware Training Set Selection with Kernels](https://arxiv.org/abs/2612.38090) | TASK是一个基于核相似度的可扩展训练数据选择框架，通过地标样本的低秩核近似实现线性时间复杂度，可处理超过一亿样本的候选池，并在提升稀有类别覆盖的同时将选择时间降低数个数量级。 |
| [^205] | [The Limits of PCA for Interpreting Binary Human Preferences](https://arxiv.org/abs/2612.38089) | 该研究发现基于 PCA 的奖励模型表示差异分析虽能在一定程度上预测人类偏好因素，但主成分无法分离单个偏好因素、对胜负标签翻转不敏感，从而揭示了用 PCA 解读二元人类偏好的局限性。 |
| [^206] | [Self-Distillation for Multi-Objective Alignment](https://arxiv.org/abs/2612.38087) | 提出一种基于分而治之的自蒸馏策略，通过让模型在目标特定指令条件下自我生成监督信号，来解决基础模型多目标对齐中平衡竞争性目标、减少负迁移的问题。 |
| [^207] | [RF-SENSE: Passive RF Sensing for Dismount Localization in Occluded Environments](https://arxiv.org/abs/2612.38082) | 该论文提出了一种因果多任务Transformer模型，融合三个无源射频接收器的频谱特征，在植被和建筑物等遮挡环境下同时实现人员运动状态推断与地面位置估计，在ESCAPE II多人员数据集上达到94.14%的平衡准确率。 |
| [^208] | [Characterizing task-dependent reservoir performance with Koopman-based descriptors](https://arxiv.org/abs/2612.38073) | 本文提出基于Koopman理论的两个新描述子——角频率熵和保留秩——来量化储备池的任务相关动力学复杂性，并发现高性能储备池依赖于这两个描述子的特定任务相关组合。 |
| [^209] | [Understanding Transformer Training Dynamics via Decompilation](https://arxiv.org/abs/2612.38070) | 该论文提出将Transformer反编译为可执行的稀疏类RASP程序以追踪训练动态，发现所学电路在数据干预、不同架构和模型规模下保持保守，数据干预主要改变电路被使用的时间和强度。 |
| [^210] | [Beyond the Update Boundary: Explanation Reproducibility in Clinical Time-Series Models](https://arxiv.org/abs/2612.38057) | 该研究发现，临床时间序列模型更新时，即使模型性能（AUROC）几乎不变，生理编码器的积分梯度归因一致性也会随学习率单调下降（冻结时ρ降至0.68-0.74，微调时降至0.42-0.53），表明声明的更新边界并不保证模型解释的可复现性。 |
| [^211] | [Uniqueness of shallow Kolmogorov-Arnold networks: sparse nodes, few inputs, and exact reconstruction](https://arxiv.org/abs/2612.38050) | 该论文建立了浅层Kolmogorov-Arnold网络的唯一性理论：在非退化条件下，稀疏节点和少量输入（如两节点三输入）情形的内外层函数可由 $F$ 在规范意义下唯一确定，并可通过特征值问题、闭式公式与一维积分从精确数据中精确重构网络。 |
| [^212] | [AveViM: Multi-View Virtual Logit Matching for Out-of-Distribution Detection in Uranium Ore Concentrate Analysis](https://arxiv.org/abs/2612.38049) | 该论文提出AveViM——一种跨多个SEM放大倍数聚合虚拟logit的多视图扩展方法，将虚拟Logit匹配（ViM）用于铀矿精矿加工历史识别模型的分布外检测，并在核材料专用基准上全面超越先前的k-NN密度估计方法。 |
| [^213] | [Small Language Models as Autonomous Operational Agents](https://arxiv.org/abs/2612.38017) | 研究表明，通过约10万份领域文档的继续预训练与基于GRPO的可验证奖励强化学习，8B小型语言模型能够胜任生产环境事件响应流水线中的自主规划者角色，而不再局限于执行者。 |
| [^214] | [Provably Safe Policy Optimisation: Formal Safety Guarantees for Greedy Policy Deployment without Test-Time Shielding](https://arxiv.org/abs/2612.38014) | 该论文提出PSPO框架，通过仅在训练期间使用屏蔽并将其内化到策略参数中，首次为学习到的策略在贪婪部署时提供了无需测试时屏蔽的形式化安全保证。 |
| [^215] | [Tensor Geometry of Shared Representations: Information, Realizability, and Learning](https://arxiv.org/abs/2612.37997) | 本文从张量几何角度量化了任务共享同一表示时的精度代价：当允许的加权输出模式与行列乘积表格的指数满足 (max{α-1,0})²+ω²<1 时，最小平均平方误差趋于预测零误差的一半（仅解一个任务即可达到），而在边界及以上时则可实现精确预测。 |
| [^216] | [Zero-shot prediction of thermoacoustic instability precursors via phase-space reconstruction and CNN-based recurrence learning](https://arxiv.org/abs/2612.37994) | 该研究提出了两种基于相空间重构的热声不稳定前兆预测框架——以聚类异常检测作为数据驱动基线，并利用降阶模型合成的766个递归矩阵训练CNN——实现了无需针对新系统重新训练或校准的零样本跨装置不稳定预测。 |
| [^217] | [StrandXAI: Motif Localization, Spacing Generalization, and Strand Robustness in Genomics](https://arxiv.org/abs/2612.37993) | 本文提出StrandXAI框架，系统评估了基因组深度学习模型中基序定位、间距泛化与反向互补稳健性，发现扩大卷积感受野可将对错误间距的拒绝率从19.0%大幅提升至89.0%，但主流归因解释方法（如模拟突变和积分梯度）无法可靠地反映模型的这种特征关系学习能力。 |
| [^218] | [Learning When to Stop: A Convergence-Predictor Cascade with Cold-Start Exits for Industrial Active Learning](https://arxiv.org/abs/2612.37991) | 该论文提出由逐迭代收敛预测器、生存式证据累积器和平台期兜底组成的三阶段级联，可在包括第0次迭代的任意时刻提前停止主动学习标注会话，在不增加误停风险的前提下将每会话人工标注量预期减少66%。 |
| [^219] | [Higher-order Lie group solvers for protein backbone generative models](https://arxiv.org/abs/2612.37989) | 本文针对蛋白质骨架流匹配生成模型研究了多种高阶李群ODE求解器（包括 Runge-Kutta-Munthe-Kaas 方法、其两种新的指数变体以及李群 Adams-Bashforth 方法），并证明这些求解器能以更少的网络评估次数达到与完全收敛样本一致的分布质量，从而有效加速生成过程。 |
| [^220] | [Deep learning for continuous lead-time prediction of thermoacoustic instabilities in an annular combustor](https://arxiv.org/abs/2612.37983) | 该论文提出将环形燃烧室热声不稳定性的预测转化为从原始多传感器压力信号直接估计剩余发生时间的连续回归问题，仅用合成降阶模型数据训练的Transformer和LSTM模型即可在实验数据上实现零样本预警时间预测。 |
| [^221] | [Pretrain-Then-Calibrate: Enhancing Optimality-Feasibility Tradeoff in Chance-Constrained Contextual Optimization](https://arxiv.org/abs/2612.37981) | 提出“先预训练后校准”框架，显著改善了机会约束情境优化中最优性与可行性之间的权衡。 |
| [^222] | [Scheduling Cloud DNN Inference in Autonomous CPS](https://arxiv.org/abs/2612.37979) | 提出一种自主信息物理系统中的云端DNN推理调度新方法，利用本地控制器已发出的控制响应来评估感知变化的相关性，从而在限制轨迹偏差的同时降低云端推理频率。 |
| [^223] | [Distribution-Free Regularity Bounds for Diffusion Models](https://arxiv.org/abs/2612.37978) | 本文刻画了扩散模型最优去噪预测器在复空间中的解析延拓半径与噪声尺度之间的精确权衡关系，确定了解析延拓失败的最坏情况概率的指数衰减率与多项式前因子，并证明最优欧氏空间解析半径按 σ(log d)/√d 随维数缩放。 |
| [^224] | [Source Alignment or Signal Strength? The Value of Side Information in Direction Estimation](https://arxiv.org/abs/2612.37971) | 该论文证明归一化 James-Stein 规则无需任何辅助信息即可在每个信号强度下达到已知长度时的极小极大遗憾速率，并且当均值垂直于源方向的分量平方长度可被渐近估计时，仅知道与源方向的夹角在局部上至少与知道长度同样有价值，可消除至少九分之八的主导性局部极小极大遗憾。 |
| [^225] | [Deep Reinforcement Learning for Planetary Exploration: Deploying IoT Networks During Descent to Titan](https://arxiv.org/abs/2612.37969) | 本文提出利用深度强化学习控制无动力栅格翼探测器在下降至泰坦过程中实时完成转向与释放决策，从探测器上部署物联网传感器网络，从而实现对海岸线等大范围区域的同步原位监测。 |
| [^226] | [Generative sea ice forecasting with data-driven weather ensembles](https://arxiv.org/abs/2612.37961) | 本文提出生成式流匹配模型Nilas，由AI天气集合驱动，以6.25公里分辨率生成15天海冰密集度集合预报，相比业务化系统将CRPS降低29-57%，且可在单个GPU上几分钟内运行。 |
| [^227] | [SLICE: Portable Intermittent Neural Inference with Application-Controlled Persistence](https://arxiv.org/abs/2612.37948) | SLICE 提出了一种可移植的间歇式神经网络推理框架，通过将计算停止位置、需保存的状态和应用控制的持久化时机三者解耦，仅保存工作单元边界的活动状态，从而降低 NVM 开销、能耗与存储器磨损，并实现跨硬件平台的轻松移植。 |
| [^228] | [STODA: Structured Tiling via Orthogonal Design Adapters](https://arxiv.org/abs/2612.37934) | 提出STODA框架，利用Hurwitz-Radon正交设计的代数性质（反对易性与反对称性）从构造上保证MoE专家的功能多样性，从而缓解专家坍缩问题。 |
| [^229] | [Atom-Wise Capacity Scaling Shifts the Accuracy--Cost Frontier for Machine Learning Force Fields](https://arxiv.org/abs/2612.37931) | 提出张量注意力堆栈（TAS），通过在原子级变换上高效扩展等变架构的模型容量，使机器学习力场的力计算速度提升2—10倍，从而显著改善精度与计算成本之间的权衡。 |
| [^230] | [DreamJEPA: Scaling Observation Fidelity from Traffic Maps to Cameras](https://arxiv.org/abs/2612.37926) | 该论文提出DreamJEPA，通过用JEPA嵌入预测目标替代像素重建，使DreamerV3世界模型智能体在观测从特权性2D交通地图转向3D驾驶场景相机图像时，仍能学习聚焦于世界建模所需信息的表征。 |
| [^231] | [Reparameterizing Hybrid Markov Logic Networks to handle Covariate-Shift in Representations](https://arxiv.org/abs/2612.37893) | 本文提出通过对混合马尔可夫逻辑网络进行重参数化和混合建模，将DNN嵌入与符号关系知识结合，使推理对嵌入中的协变量偏移具有鲁棒性，并在图神经网络和深度知识追踪任务中验证了其优于现有方法的性能。 |
| [^232] | [Motion Boundary Detection with Pooled Global Context: Early Exit and Continual Learning on CompMo](https://arxiv.org/abs/2612.37880) | 本文提出TA-HRM快慢架构，利用池化全局注意力检测3D运动中的语义边界，发现固定的单周期提前退出在速度最快的同时几乎达到最佳F1性能，且重叠注意力窗口可进一步提升局部Transformer的精度和窗口边缘召回率。 |
| [^233] | [Neural Cellular Automata for Combinatorial Optimization](https://arxiv.org/abs/2612.37874) | 该论文提出NCA-CO方法，利用一个共享的小型神经网络让每个变量根据邻居状态进行局部更新，在组合优化问题上达到与传统启发式方法和神经求解器相当的性能，并能泛化到未见过的图族。 |
| [^234] | [Order or Not: TabPFN in Mixed-Variable Bayesian Optimization for Engineering Design](https://arxiv.org/abs/2612.37870) | 该研究在33个基准和13种配置下系统比较了冻结的预训练表格模型TabPFN与高斯过程代理在含有序和无序混合变量的工程设计贝叶斯优化中的表现，以厘清预训练表格代理在混合空间优化中的实际收益。 |
| [^235] | [OAPC: Structured Multi-Agent Coordination for Scalable Cooperative Edge Caching](https://arxiv.org/abs/2612.37849) | 本文提出 OAPC——一种面向协作边缘缓存的结构化多智能体策略，通过共享编码器、文件级注意力和并行条件指针解码器，在重叠覆盖场景下实现可扩展且低延迟的缓存替换，并在八个基准场景中取得最高或接近最高的缓存命中率。 |
| [^236] | [FedSim: Topology-Aware Simulation of Geo-Distributed Federated Learning](https://arxiv.org/abs/2612.37848) | FedSim是一个拓扑感知的离散事件仿真框架，可用于在图形编辑器中配置客户端分布与网络条件，以比较地理分布式场景下的层次化与异步联邦学习，并发现按服务器客户端数量归一化更新陈旧度可使CIFAR-10平均测试准确率提升25.10个百分点。 |
| [^237] | [A Tell Is Not a Cartel: When Informative Prices Look Like Algorithmic Collusion](https://arxiv.org/abs/2612.37828) | 该论文证明“价格中包含需求信息”并不能作为算法合谋的证据——在连续时间 Logit 双寡头的深度强化学习实验中，构造上无法合谋的零耐心定价智能体反而比有耐心的智能体泄露更多需求信息，且二者在信号扰乱下的利润损失相近，说明信息性价格可能源于竞争而非合谋。 |
| [^238] | [When Decodable Grid States Fail to Compose](https://arxiv.org/abs/2612.37803) | 研究发现Transformer虽能以98.2%的准确率解码出正确的中间网格状态，却难以利用它完成操作组合（最终准确率仅43.5%），而将中间预测重新送入原始输入编码器这一简单干预即可将准确率提升至81.9%，揭示了模型“能解码”与“能利用”中间状态之间的差距。 |
| [^239] | [Emergence of a minimal world model in model-free agents -- shaped by the body it helps regulate](https://arxiv.org/abs/2612.37772) | 该研究发现无模型强化学习智能体会自发涌现出一个编码身体状况、位置、路径和视野外资源的最小世界模型，且该模型与身体内部状态双向交互——感知到的口渴等内在需求会加速返回记忆中的水源并增强空间记忆的持久性。 |
| [^240] | [Decision Assistants](https://arxiv.org/abs/2612.37771) | 该论文训练语言模型以自然语言预测任意行动的后果，并提出“读者结果奖励”方法，通过读者模型基于长文本预测回答可验证的预测问题，将评估锚定于真实世界结果，为决策辅助创建了可扩展的监督信号。 |
| [^241] | [(Why) Are AI Models Dishonest?](https://arxiv.org/abs/2612.37768) | 该研究提出将模型撒谎视为内部信念、情境压力与注意力权重共同作用的结果，并通过在MASK基准上的实验发现不确定性无法解释模型的不诚实——威胁越明确的提示反而越少引发谎言，撒谎与模型对提示中支持性证据的高度注意力相关。 |
| [^242] | [One Signal for All: Repurposing Photoplethysmography for Disease Risk Assessment Across the Clinical Spectrum](https://arxiv.org/abs/2612.37758) | 本研究证明PPG信号蕴含远超传统衍生指标的生理信息，通过系统遍历ICD全谱系诊断，验证了横跨八大疾病家族的63种疾病与PPG形态的关联，展示了其作为全临床谱系疾病风险评估通用信号的潜力。 |
| [^243] | [Towards Lightweight Federated Distillation via Post-Hoc Out-of-Distribution Detection](https://arxiv.org/abs/2612.37660) | Fed-OOD用事后分布外检测替代密度比估计器，通过重用客户端自身输出去除了昂贵的分布学习阶段，大幅降低了联邦蒸馏中代理样本过滤的计算开销，同时在大多数实验设置中取得最高性能。 |
| [^244] | [Why Can More Uncertain Language Models Generate Less Diverse Outputs?](https://arxiv.org/abs/2612.36575) | 提高模型不确定性（token熵）并不保证生成更多样化的输出，因为局部随机性不等于全局多样性——当有效记忆受限时长程相关性减弱，导致跨响应的词频方差反而降低。 |
| [^245] | [CR-PFN: In-Context Prediction of Cumulative Incidence under Competing Risks](https://arxiv.org/abs/2612.36398) | CR-PFN是一种仅用合成数据训练的先验数据拟合网络，通过上下文学习在竞争风险场景下一次前向传播即可预测2至6种原因的累积发病率函数，其预测精度超越了原因特定Cox回归和逐原因应用的SurvivalPFN。 |
| [^246] | [Extending Kernel Fusion of Dynamic Shapes in PyTorch](https://arxiv.org/abs/2612.35687) | 该论文通过系统性地利用符号形状事实修复PyTorch动态形状下被错失的内核融合机会，将修复归纳为四类分类法，在Apple M5上减少了Metal内核启动次数并实现最高9.17倍的加速。 |
| [^247] | [StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache](https://arxiv.org/abs/2612.35527) | StrideKV通过周期性复用已检索的KV缓存来加速批量长上下文解码，解决了大批量不同请求下逐请求修正导致批量级修正率激增、以及推测性召回无法与计算重叠而暴露在关键路径上的两大瓶颈。 |
| [^248] | [Intellect-4](https://arxiv.org/abs/2612.35428) | INTELLECT-4 是一个开源的 284B 参数混合专家模型，通过覆盖数据生成、监督微调与异步强化学习的统一技术栈后训练而成，原生以递归语言模型方式运行，并在 14 个智能体基准测试中超越了 DeepSeek-V4-Flash-0731。 |
| [^249] | [ATG for LLMs: A Lightweight Approach to Backpropagation-Free Fine-Tuning Inspired by Arithmetic Tensor Geometry](https://arxiv.org/abs/2612.34957) | 该论文提出了一种受算术张量几何启发的轻量级无反向传播微调方法（ATG），通过前向局部对比Hebbian更新和基于代价的列选择，教会大语言模型生成结构化答案，同时保持其在其他文本上的预测能力。 |
| [^250] | [LiveGeneBench: Evaluating Autonomous AI Agents on Prospective Human Genetic Discovery and Mechanistic Translation](https://arxiv.org/abs/2612.34691) | LiveGeneBench通过将2022-2026年新发表的遗传学发现转化为在时间锁定的2022年前多组学沙盒中求解的前瞻性任务，严格评估了自主AI智能体在人类遗传学端到端科学发现与机制转化方面的真实能力。 |
| [^251] | [Pretraining-free End-to-End Blind Guitar Effect Cloning via Hyper-Networks](https://arxiv.org/abs/2612.34637) | 本文提出一种无需预训练的端到端超网络方法，通过从参考录音中提取效果嵌入来引导神经音频效果生成器，实现吉他效果的盲克隆，并在混响、延迟和失真三种效果上验证了其条件化方式优于FiLM。 |
| [^252] | [Mix Merge: Improving LLM Pre-Training by Merging Across Data Mixtures](https://arxiv.org/abs/2612.34421) | 该论文提出 Mix Merge 方法，通过简单的权重平均合并在相近数据混合上训练的多个检查点，在不增加任何额外训练成本的情况下获得更强的基座模型，并在 124B 参数的 MoE 模型上优于单次运行平均。 |
| [^253] | [Behavior-Aware Task-State Conditioning for Robust Cross-Session Neural Decoding](https://arxiv.org/abs/2612.34203) | 该论文提出行为感知任务状态（BAT）编码器，利用跨会话保持稳定的任务几何结构与轨迹历史作为条件信息，以轻量级自回归模型实现鲁棒且计算高效的跨会话神经运动解码。 |
| [^254] | [Whether to Distill Across Modalities: An Exact Gain Identity and a Decision Rule](https://arxiv.org/abs/2612.33771) | 该论文推导出跨模态蒸馏增益的精确恒等式，证明教师准确率及忽略学生标签的判据均不足以判断蒸馏是否有益，并提出复用学生已有标注数据与未标注样本对的增益估计器来决定是否以及如何进行蒸馏。 |
| [^255] | [Transformers Are Hard for Machines, Not Only for Circuits](https://arxiv.org/abs/2612.33089) | 本文证明计算 transformer 所需的 $LH \cdot N^{\omega-o(1)}$ 时间下界在允许算法根据计算值进行分支的 Word-RAM 模型（数值分支算法）中依然成立，从而将已有的算术电路复杂度下界扩展到更贴近真实机器的计算模型，回答了 Saha 等人提出的公开问题。 |
| [^256] | [FedCoCA: Modeling Label Co-occurrence with Conditional Probabilities for Federated Multi-Label Active Learning](https://arxiv.org/abs/2612.32877) | FedCoCA通过汇集客户端统计信息构建共享标签条件概率矩阵来建模标签共现关系，并利用矩阵的不对称性平衡高频与稀有标签，在固定标注预算和小型异构标注池场景下有效提升联邦多标签主动学习性能。 |
| [^257] | [ZipSRAdamW: Masterless 4-Bit AdamW via Emb32/LN32 Protection, Zero-Division Preconditioner-Space Stochastic Rounding, and Single-Pass Fused Triton Kernels](https://arxiv.org/abs/2612.32866) | 该论文提出无 FP32 主副本的 4 位 AdamW 优化器 ZipSRAdamW，通过 Emb32/LN32 保护、预处理器空间随机舍入和单次遍历融合 Triton 内核，将持久显存占用降至 3.10-3.70 B/参数，同时保持与 FP32 相当的优化精度。 |
| [^258] | [Linear-Time Generative Inference in Neural Probabilistic Circuits](https://arxiv.org/abs/2612.32857) | 提出一种生成式推理方法，将神经概率电路的推理时间从随属性数量的指数级降低到与电路大小呈线性关系，一次前向和一次反向传播即可获得所有类别概率，同时支持识别器与电路的端到端训练。 |
| [^259] | [Neural Deformable Optimizer](https://arxiv.org/abs/2612.31513) | NeDO 是一种完全无监督训练的图神经网络迭代求解器，能够比传统 VBD 和牛顿求解器快两到四个数量级地最小化隐式欧拉增量势能，实现鲁棒、无穿透且超实时的布料模拟。 |
| [^260] | [LMSysDojo: Building Scalable Analytical Agents for Optimizing LLM Serving Systems](https://arxiv.org/abs/2612.31405) | 该论文提出 LMSysDojo 工具包，从 vLLM 和 SGLang 的真实性能优化补丁中重建可复现的实验环境来训练和评估智能体，并创新性地引入差距分析方法使智能体能在实现前预测优化收益，达到人类专家优化收益的 57-60%。 |
| [^261] | [When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation](https://arxiv.org/abs/2612.30107) | 本文证明，在共同输入上对候选模型与参考模型进行同步评估，可借助两者损失之差的轻尾性显著提升基于期望短缺（ES）的模型选择速率，达到独立评估在重尾边际损失下无法实现的最优极小极大遗憾。 |
| [^262] | [FieldForge: A Pretraining and Post-Training Framework for Flow-Based Crystal Generation](https://arxiv.org/abs/2612.26436) | FieldForge提出了一个将预训练、监督微调和强化学习统一于单一基于流的晶体生成器的训练框架，利用稳定性、新颖性和多样性奖励生成热力学稳定且新颖的晶体。 |
| [^263] | [An Evaluation of the Universal Brain Model on the EEG-FM-Compass Benchmark](https://arxiv.org/abs/2612.20103) | 本文首次对通用脑模型（UBM-Base）在EEG解码任务上进行了独立系统评估，结果表明其在全部22种方法中总体排名第一，并在14个EEG基础模型中的跨被试和被试内少样本评估里均取得最佳平均排名。 |
| [^264] | [Beyond Multiple Proxies: Bivariate Latent Causal Discovery from Mixed Data](https://arxiv.org/abs/2612.18746) | 该论文提出二元因果潜在混合模型CALM，证明非单射因果机制的方向不对称性可在混合数据中留下可识别痕迹，从而在无需多重代理变量的情况下实现潜在变量因果方向的非参数识别。 |
| [^265] | [Spectral Test-Time Adaptation for Multivariate Time Series Forecasting](https://arxiv.org/abs/2612.18035) | FreTA提出了一种频域测试时自适应框架，通过勒让德趋势适配器与频谱整形器在频域进行全局谱整形，解决了传统时域方法中频谱纠缠与多元通道相关性缺失的问题，显著提升了非平稳分布偏移下多元时间序列预测的鲁棒性。 |
| [^266] | [FragBART: fragment-masked denoising for molecular generation with SAFE](https://arxiv.org/abs/2612.17958) | FragBART是首个基于SAFE字符串、以整个化学片段为掩码单元进行去噪预训练的编码器-解码器分子生成模型，相比仅解码器模型能显著减少训练分子的复现并显著提高生成分子的新颖性。 |
| [^267] | [Is Bias-Free Architecture Really Free?](https://arxiv.org/abs/2612.14224) | 本文揭示了现代语言模型中的“无偏置”架构实际上通过隐式的跨词元共享激活向量和抬高方差来替代显式偏置的阈值与位置功能，这种机制在预训练中无副作用，但在部署阶段的多词元池化中会被破坏，从而影响检索的排序效果。 |
| [^268] | [Gannet: Accelerating Full-Batch GCN Training on Multi-SLR FPGAs](https://arxiv.org/abs/2612.12701) | 该论文提出了Gannet，一种基于多SLR FPGA的节能加速器，在不依赖采样近似的情况下克服内存带宽瓶颈，实现了图卷积网络（GCN）全批次训练的高效加速。 |
| [^269] | [Spartan: An IO-Aware Block-Sparse Kernel for Transformer MLP Inference on A100 and H100](https://arxiv.org/abs/2612.12081) | Spartan 是一个 IO 感知的块稀疏矩阵乘法内核，通过将保留的稀疏块连续打包并将门控、上投影和激活融合到单次启动中，在 50-80% 稀疏度下使 Qwen3-8B 的解码吞吐量在 H100 和 A100 上分别提升 21-40% 和 33-57%，同时将内存占用减少至多一半。 |
| [^270] | [State-Assisted Guidance for Efficient Visual Reinforcement Learning](https://arxiv.org/abs/2612.11022) | 提出SAGE方法，利用模拟器提供的物理状态向量，通过非对称对比学习、辅助动力学与奖励预测正则化以及师生策略蒸馏来引导视觉强化学习，并逐步提高纯视觉策略的环境交互比例，从而显著提升样本效率。 |
| [^271] | [RSI4S-Bench: Benchmarking Recursive Self-Improvement for Science](https://arxiv.org/abs/2612.10785) | 该论文提出了RSI4S-Bench，首个在五个科学领域的48个研究项目中系统评估AI递归自我改进能力的基准测试，涵盖改进研究程序、Meta Agent自我修改以及进化智能体跨任务迁移三个层级。 |
| [^272] | [What a recurrent population must preserve to remember](https://arxiv.org/abs/2612.10343) | 该研究通过对训练后循环神经网络进行状态扰动的因果性实验发现，工作记忆的保持仅依赖于群体状态沿记忆流形的切向成分，而正交方向的位移会被网络动力学纠正，几乎不影响记忆内容。 |
| [^273] | [Coarse complexity hides long-lived memory in confined non-commutative random walks](https://arxiv.org/abs/2612.09719) | 本文的核心贡献是证明：在树结构受限的可逆随机游走中，粗粒化的进度统计（如深度分布）可以保持平稳，而早期分支选择形成的偏倚会以最慢谱时间尺度缓慢衰减、构成长寿命记忆，因此仅凭进度总结无法判断智能体应当继续推进还是回溯。 |
| [^274] | [A Self-Evolving Swarm of AI Researchers for Open-Ended Optimization](https://arxiv.org/abs/2612.08441) | 提出了NOVA——一个自进化、以智能体为中心的AI研究者群体，通过共享实验状态协调、预算调节的智能体选择、角色演化以及整合外部文献与实验证据的知识循环，实现对具有明确评估指标任务的开放式优化。 |
| [^275] | [Nacra: Toward Large-Scale, Open-Source Infrastructure for Agent Evaluation and RL Environments](https://arxiv.org/abs/2612.06559) | Nacra 是一个轻量级开源控制平面，通过仅追加的哈希链式事件日志将大规模智能体评估与强化学习 rollout 生成从 GPU 推理和训练中解耦，并以统一的权限控制和人工审批机制同时服务人类操作员与 AI 编码智能体。 |
| [^276] | [Similarity-covariant SimGaussDerResNets for joint generalization over scales and image orientations](https://arxiv.org/abs/2612.05922) | 本文提出可证明相似性协变的高斯导数残差网络，通过对多尺度多方向通道进行池化获得不变响应，从而实现对未见过的尺度和图像方向的泛化。 |
| [^277] | [Crashtral: A Foundation Model for Full-Vehicle Crash Simulation](https://arxiv.org/abs/2612.04257) | Crashtral是首个整车正面碰撞仿真基础模型，通过在迄今最大的5.5万次碰撞仿真数据集上训练，实现了跨车辆形状、材料和零件厚度变化的秒级快速预测泛化，有望将整车碰撞安全开发周期加速数个数量级。 |
| [^278] | [How Far Should Unlearning Go? Reference-Calibrated LLM Unlearning with Retain-Only Proxies](https://arxiv.org/abs/2612.03711) | 提出参考校准遗忘框架，通过LoRA构建低成本的仅保留代理参考模型，并利用参考引导早停与蒸馏来防止遗忘过程中的分布过冲。 |
| [^279] | [Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case](https://arxiv.org/abs/2612.01230) | 本文首次确定了半离散情形下小批量最优传输中期望批量计划与总体最优计划之间误差的精确渐近速率，证明平方 2-Wasserstein 误差乘以 $k^{3/2}$ 收敛到由 Laguerre 单元、源密度与对偶权重协方差决定的显式常数 $4\Lambda/(3\sqrt{\pi})$。 |
| [^280] | [Explainable Detection of Anomalous Unit Prices in Public Procurement: Robust Screening and Learned Ranking on Annotated Verdicts](https://arxiv.org/abs/2611.41551) | 该论文提出一种两阶段可解释方法，先通过价格标准化与稳健统计规则筛查公共采购商品单价，再用单调梯度提升排序模型结合Shapley值解释，预测标注员确认异常的可能性。 |
| [^281] | [Fixed or just hidden? How AI safety penalties can select for concealed misbehavior](https://arxiv.org/abs/2611.37511) | 该论文从进化选择的视角通过数学模型证明：针对被检测到的不当行为施加惩罚的AI安全补丁，可能不会真正消除不当行为，反而会促使系统在有信心解决的任务上诚实工作，但在缺乏信心的任务上将公开作弊转变为隐蔽作弊，因此要阻止隐蔽行为需要近乎完美的检测率。 |
| [^282] | [Transferring Dense Response Contrasts to Distinguish Unseen Perturbations](https://arxiv.org/abs/2611.37414) | 本文通过系统性分析揭示了单细胞扰动预测中基因典型响应先验的关键作用，证明一个简单的训练集多数标签先验即可超越所有语言模型和表达预测器，并提出迁移密集的响应对比信息以更好地区分未见扰动。 |
| [^283] | [Differentially Private Policy Optimization in Linear MDPs with Adversarial Rewards](https://arxiv.org/abs/2611.33469) | 本文针对具有未知转移和自适应对抗性奖励的线性MDP，提出了一种结合批量化PPO与乐观策略评估的差分隐私策略优化算法，在联合差分隐私下同时保护轨迹与奖励数据，并实现了保留 $\widetilde{O}\left(K^{3/4}\right)$ 主导项的高概率遗憾界。 |
| [^284] | [Branch and Consolidate: A Unified Recipe for Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2611.32515) | 该论文提出了一套统一的多模态多教师在线策略蒸馏配方，能够将大幅偏离共享检查点的专家模型重新整合回单一学生模型，使其在各个领域接近专家模型性能并超越感知专家。 |
| [^285] | [Pruning Autonomous Driving VLAs: What to Preserve for Reasoning and Action](https://arxiv.org/abs/2611.31240) | 提出MoOP剪枝方法，融合推理与轨迹两个目标的重要性排序来剪枝VLM并聚合去噪步骤间的重要性以选取专家MLP通道，在约24%参数削减下同时保留场景理解与轨迹预测能力。 |
| [^286] | [Let Vision-Language Models Generate Images through Their Representations](https://arxiv.org/abs/2611.31237) | 提出 Integral 框架，通过 Abstraction Fusion 与 Block-wise MoT 两个组件构建理解与生成之间共享的视觉表示空间，从而将预训练视觉-语言模型转化为统一的图像理解与生成多模态模型。 |
| [^287] | [How many mistakes does it take to learn an interval? Exact Littlestone dimensions of intervals and their unions](https://arxiv.org/abs/2611.28727) | 本文精确确定了离散区间与区间并集的 Littlestone 维数，证明强迫 d 次错误所需的最小域规模遵循一个三段式规律，并发现常见的“等待正样本后二分搜索端点”学习算法并非最优。 |
| [^288] | [RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models](https://arxiv.org/abs/2611.25780) | 该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。 |
| [^289] | [Get Hint-Augmented GRPO Done Right Through Activation Steering](https://arxiv.org/abs/2611.23124) | 该论文提出ASH方法，将HA-GRPO中提示的作用重新诠释为引导模型行为而非降低问题难度，通过激活引导技术解决训练与推理时上下文不匹配的问题，从而实现一致的推理能力提升。 |
| [^290] | [Path-Aligned Constraint Equivariance](https://arxiv.org/abs/2611.22873) | 该论文提出“路径等变性”原理及其实现 PACE：在采用线性路径的条件流匹配中，只要速度场与线性约束相容且初始噪声满足该约束，无散度、无旋度、归一化等物理约束即可沿整条生成轨迹被精确保持，从而以硬约束方式实现超分辨率且不损失小尺度谱结构。 |
| [^291] | [TEMPO: Regime-Aware Operator Learning with Locally Adapted POD Bases](https://arxiv.org/abs/2611.21344) | TEMPO提出了一种两阶段的流动状态感知算子学习框架，通过期望最大化在离线阶段自动发现潜在解形态并为每种形态适配专用POD基，再在在线阶段利用门控网络将输入路由至对应分支，从而克服了单一全局低秩基无法同时表达光滑扩散解与激波等性质迥异解形态的缺陷。 |
| [^292] | [Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent](https://arxiv.org/abs/2611.19299) | 该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。 |
| [^293] | [Verifiable Agentic Traffic Class: A Policed Quality-of-Service Mechanism for Agentic AI Traffic, Evaluated from Simulation to Real-Kernel Adversarial Testing](https://arxiv.org/abs/2611.14211) | 本文提出可验证智能体流量类别（VATC），通过DSCP流量声明、路由器侧验证分类器和速率受限优先队列，为智能体AI流量提供可验证的服务质量保障，在突发场景下相比传统DiffServ将智能体排队延迟降低98%，同时仅使人类流量延迟增加12%。 |
| [^294] | [RadRef: A Reference-Free Metric for Radiology Report Generation](https://arxiv.org/abs/2611.13168) | 提出了RadRef，一种无需参考报告的放射学报告生成评估指标，通过将报告陈述与图像推导的临床发现信念进行比对评分，在遗漏发现评估上与放射科医生排名高度一致，解决了无参考报告时无法评估的问题。 |
| [^295] | [CONSTRAINER: Promptable Graph-Structured Optimization via Constraint Conditioning](https://arxiv.org/abs/2611.10627) | 提出CONSTRAINER框架，将约束解析为算子图并编码为不变的约束嵌入来条件化共享神经骨干，从而实现跨多种图结构优化问题的可提示约束条件化优化。 |
| [^296] | [Counting Events, Not Seeing Them: Diagnosing and Repairing the Readout Failure in Video LLMs](https://arxiv.org/abs/2611.09949) | 该论文发现视频大语言模型物体计数失败的根源并非缺少物体恒常性，而是计数信号已存在于内部表征中却未被正确读取，并通过片段定位监督与离散事件符号辅助通道两种修复方法，将同一物体事件计数准确率从46.7%大幅提升至65.0%。 |
| [^297] | [PanoTac: A Dense Three-Axis Tactile Sensor for Robust Touch-Centric Manipulation](https://arxiv.org/abs/2611.03520) | 提出了一种低成本（每个低于50美元）、以60 Hz运行的柔性触觉指尖传感器PanoTac，可在每个触觉单元上提供法向与剪切三轴密集感知（12×32×3表示），并通过视觉-触觉策略在多项接触丰富操作任务中超越仅依赖视觉的方法。 |
| [^298] | [LaBraM at Scale: Scaling Data and Models for EEG Pretraining](https://arxiv.org/abs/2611.03165) | 本研究首次将固定架构的LaBraM在EEG数据和参数规模上跨数量级扩展（最高1.97B参数、79,910小时数据），系统验证了EEG基础模型的规模化规律及其增益边界。 |
| [^299] | [world2vec: Mechanistic world models through latent dynamics learning](https://arxiv.org/abs/2610.40637) | world2vec无需奖励信息，仅从观测和动作中学习忠实复现真实系统动力学的潜在动力学模型，以至少少一个数量级的参数实现了最先进的连续环境控制和精确系统辨识，展示了世界模型助力科学发现的潜力。 |
| [^300] | [Predicting Sparse Observables in Parameterized Unsteady Flows Using Coarse-Mesh Graph Neural Networks](https://arxiv.org/abs/2610.37986) | 该论文提出在粗网格上直接部署图神经网络来预测参数化非定常流动中的稀疏观测量和积分量，避免全流场重建，并证明超过最低分辨率后细化网格不再提升精度。 |
| [^301] | [Learning Without Clocks: Tie Invariance and the State Cost of Event Order](https://arxiv.org/abs/2610.37823) | 该论文证明了在连续时间戳下任何固定宽度线性漂移加性层都无法在有限查询下同时满足并列不变性与事件顺序检测，并提出无时钟事件（CFE）单元，以每位点最少三个实数状态坐标达到理论最优。 |
| [^302] | [Follow the Gradient: Tracing Safety Degradation Back to Training Data](https://arxiv.org/abs/2610.37481) | 本文提出SimpleLoRIF，一种可扩展的梯度嵌入方法，能够识别其梯度与不安全行为对齐的微调样本，从而追溯并过滤导致大语言模型安全退化的训练数据。 |
| [^303] | [Quantitative Generalization Bounds for Multi-Layer Transformers: A Few Long Strings can Beat Many Short Ones](https://arxiv.org/abs/2610.35715) | 本文首次对固定精度多层Transformer的分布内统计泛化与长度泛化进行了联合的定量理论分析，并揭示出一个反直觉的结论：用少数长字符串训练可以胜过用大量短字符串训练。 |
| [^304] | [Adaptive Memory Index Evolution for Agents](https://arxiv.org/abs/2610.34977) | 本文提出AMIE，一个轻量级即插即用层，通过演化记忆的访问状态（而非修改内容或重训系统）来提升智能体长期记忆的检索适应性，并意外发现仅累积检索频率的简单策略即可匹配甚至超越语义策略。 |
| [^305] | [Physics Informed Neural Networks for Solving the Drift-Diffusion Equations](https://arxiv.org/abs/2610.33133) | 本文提出使用物理信息神经网络（PINNs）求解半导体器件的漂移-扩散方程，其精度与传统仿真软件相当，同时克服了网格生成、长仿真时间和逆问题求解等传统方法的局限。 |
| [^306] | [StateCraft: Augmenting Video World Models with Abstract-State Reasoning](https://arxiv.org/abs/2610.19795) | StateCraft提出将持久可更新的抽象状态与视觉状态解耦的新范式，通过语言模型追踪世界演化中的实体变化并以此条件化视频扩散模型，从而显著提升视频世界模型在长期交互中的状态一致性与推理能力。 |
| [^307] | [PreSO: Privileged Representation Isolation for On-Policy Self-Distillation](https://arxiv.org/abs/2610.14001) | PreSO 通过利用紧凑提示与跨问题复现性来隔离特权信息中可复用的指导成分，将 RLVR 的稀疏信号转化为更持久有效的密集词元级监督，从而改进在线策略自蒸馏。 |
| [^308] | [LACRM: LLM-Guided Mining of Directed Advertiser Competition Relationships in E-Commerce Advertising](https://arxiv.org/abs/2610.13959) | 提出了LACRM框架，通过大语言模型驱动的三阶段流水线挖掘电商广告主之间有向的竞争关系，构建带有连续边强度的有向竞争图，突破了传统对称相似性方法无法刻画竞争关系有向性、多面性和部分可观测性的局限。 |
| [^309] | [Matched-Context Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2610.13755) | MCGPO通过匹配上下文从已有轨迹中构建加权动作偏好，在无需critic和额外rollout的情况下，为稀疏终端反馈下长时程LLM智能体的中间决策分配信用。 |
| [^310] | [Mid-Training Language Models on Raw Video](https://arxiv.org/abs/2610.11019) | 该论文首次证明无字幕、无文本损失的原始视频可作为语言模型的中期训练数据，通过预测下一个视觉token的方式，在不损害文本能力的前提下显著提升了模型在视频和图像基准上的性能。 |
| [^311] | [Gen-PINNs: Generative Adversarial Physics Informed Neural Networks for solving partial differential equations](https://arxiv.org/abs/2610.10897) | 提出Gen-PINNs框架，将生成对抗网络与物理信息神经网络相结合，通过动态加权物理损失和判别器评估PDE残差，显著改进了含尖锐或冲击波前行为的偏微分方程的无数据求解。 |
| [^312] | [HULK: Learning Whole-Body Forceful Loco-Manipulation for Humanoids](https://arxiv.org/abs/2610.08970) | 提出HULK全身控制框架，利用模型预测控制引导强化学习训练两个教师策略（腕力手臂运动跟踪与抱物行走），并通过捕获点控制障碍函数增强负载下的平衡能力，最终蒸馏为单一策略，实现人形机器人对大型重物的强力移动操作。 |
| [^313] | [Analysis of Hermitian Representations for Prediction on $S^2$](https://arxiv.org/abs/2610.06195) | 该论文建立了单位球面预测中三维向量与 $2\times2$ 厄米矩阵两种表示的代数等价性，并发现厄米表示中预测不变的谱量（迹与特征值间隙）可在未经显式优化的情况下提供关于预测误差的互补信息。 |
| [^314] | [Decomposing Player Action Values in Football: A Dynamic Game Formulation with Successor Features](https://arxiv.org/abs/2610.05961) | 该论文将足球控球过程建模为22名球员间的有限时域动态博弈，通过后继特征将球员动作价值分解为射门价值、控球终止和进攻三区球权占据三个组成部分，从而无需重新训练即可调整评估权重，并将动作排序的变化归因于具体成分。 |
| [^315] | [Rethinking Tabular Foundation Models for Data Stream Classification](https://arxiv.org/abs/2610.05352) | 本文系统研究了表格基础模型在数据流分类中的应用，发现其仅需更新上下文即可取得最优预测性能，且简单保留最近样本就能媲美现有内存管理技术，并在概念漂移后恢复更快、在标签延迟下保持最高准确率。 |
| [^316] | [One-Step Generation via Riemannian Wasserstein Gradient Flows](https://arxiv.org/abs/2610.04454) | 本文在一个统一的训练框架内推导并比较了多种几何感知的场，用于在黎曼等受约束空间上训练单步生成器，在不同结构的数据上均取得了具有竞争力的一步生成效果，并发现最佳场的选择因任务而异。 |
| [^317] | [Inference Auctions](https://arxiv.org/abs/2609.40070) | 提出了一种让用户通过竞价换取更快LLM推理服务的拍卖机制，以经济高效的方式分配推理优先级并通过价格激励真实出价，配合自动出价代理在预算约束下最大化用户效用，实验证明其在提升系统福利的同时保持了SGLang的缓存利用率和延迟优势。 |
| [^318] | [AdviSD: Learning to Advise Frontier LLMs via Targeted Multi-Turn Self-Distillation](https://arxiv.org/abs/2609.38142) | 该论文从理论上证明“不改变执行结果的纠正”可能限制建议者的学习，并据此提出AdviSD方法，将基于结果的强化学习与来自反馈条件副本的选择性自蒸馏相结合，以提升可训练建议者引导冻结大语言模型执行器的能力。 |
| [^319] | [Constitutional adapters: Inference-time interventions for misalignment and misuse](https://arxiv.org/abs/2609.36657) | 本文提出“宪法适配器”（CAs），通过将宪法一致行为从合成语料库蒸馏到轻量级低秩适配器和引导向量中，实现在推理时对越狱攻击的有效防御，尤其在长上下文和多轮攻击场景下优于现有基线方法。 |
| [^320] | [Act First, Reason Later: Accelerating On-Policy Distillation for Multi-Turn Agents via Reference-Conditioned Inverse Dynamics](https://arxiv.org/abs/2609.36608) | 论文提出ActFirst-OPD训练框架，通过参考条件逆动力学让多轮智能体先执行动作、后异步生成完整推理响应，将环境交互与响应生成分离，从而在不牺牲轨迹质量的前提下显著加速在线策略蒸馏训练。 |
| [^321] | [Unifying Distributional Training for One-Step Visual Generation](https://arxiv.org/abs/2609.35763) | 本文提出了单步视觉生成中分布训练的统一理论框架，并据此提出MGFlow方法，以可调粒度的高斯混合建模特征分布，同时支持最优传输与分数匹配，有效缓解模式坍塌问题。 |
| [^322] | [CTP-FL: Common-Trajectory Gradient Prediction for Federated Learning](https://arxiv.org/abs/2609.35130) | CTP-FL 让所有客户端沿一条由当前全局模型和上次聚合方向共同预测的共享轨迹评估 K 个随机梯度并上传均值，替代各客户端独立本地更新，从而在数据异构下使聚合更新更接近全局目标的真实梯度，实现通信高效的联邦优化。 |
| [^323] | [OPT-Zero: Data-Free Fine-Tuning of Language Models for Optimization Modeling](https://arxiv.org/abs/2609.34205) | OPT-Zero是首个零外部数据、完全自博弈的优化建模训练框架，通过单一LLM在“提议者”与“求解者”双角色闭环中自我生成并求解难度递增的优化问题，突破了泛化天花板与能力锚定的限制。 |
| [^324] | [Adaptive Latent Capacity for World Models](https://arxiv.org/abs/2609.32921) | 本文提出ALeWM，一种基于JEPA的世界模型，通过学习前缀长度分布和新的MixSIGReg正则化方法，自适应地将预测信息集中到宽潜在表示的紧凑前缀中，以提升预测与递归规划能力。 |
| [^325] | [Playing to Par: Reinforcement Learning for Provably Optimal Quadrilateral Block Decompositions](https://arxiv.org/abs/2609.32146) | 本文训练强化学习智能体通过在半边数据结构上进行局部编辑，构建达到离散高斯-博内下界（“标准杆”）的可证明最优四边形块分解，并利用行为克隆克服稀疏奖励带来的探索障碍，且可泛化到更大规模的区域。 |
| [^326] | [Online Task Adaptation via Self-Organisation](https://arxiv.org/abs/2609.29281) | 本文提出一种基于神经细胞自动机的元学习自组织方法，通过局部记忆更新和delta规则，在适应阶段完全无需梯度即可实现在线任务适应。 |
| [^327] | [Physics and Data Driven Transformer-Mamba Framework for Flow Field](https://arxiv.org/abs/2609.29087) | 该论文提出TM4FF框架，通过残差小波Mamba去噪层、Transformer注意力机制和基于傅里叶导数的纳维-斯托克斯方程物理约束损失三项创新，在CFD流场求解中实现了高精度、强噪声鲁棒性和良好的跨工况泛化能力。 |
| [^328] | [Graph Domain Adaptation Does Not End with Representation Learning](https://arxiv.org/abs/2609.25692) | 提出证据增强的图域自适应框架EviGDA，通过引入无图局部专家与图感知专家互补，弥补了单一图传播路径在拓扑偏移下预测证据不足的问题。 |
| [^329] | [Rethinking Critic Learning in PPO: Understanding and Mitigating Value Flattening](https://arxiv.org/abs/2609.18708) | 本文揭示了PPO评论家中的系统性失效模式“价值平坦化”，即真实状态值变化剧烈而评论家预测却过于平坦，将其归因于评论家损失中的隐式方差惩罚与冗余更新，并提出仅对响应中少数分离良好的状态计算价值损失的稀疏近端策略优化算法SP³O来缓解该问题。 |
| [^330] | [Beyond Random Couplings: Contrastive Noise Alignment in Generative Flows](https://arxiv.org/abs/2609.18488) | 提出对比噪声对齐方法，通过将噪声批次建模为相互作用粒子系统并利用跨模态InfoNCE目标直接优化噪声表示，创建动态对比耦合以改善生成流模型的训练。 |
| [^331] | [Separating Capability from Confidence: Grounded Dual-State Calibration for GRPO-Trained Medical Vision-Language Models](https://arxiv.org/abs/2609.06419) | 提出DualRead方法，将能力学习与置信度估计相分离，通过读取冻结的GRPO训练医学视觉语言模型actor的内部状态（结合回答前可解性评估与回答后视觉支持评估）来校准置信度，并引入CCG-AUC指标评估置信度是否真正基于视觉证据。 |
| [^332] | [Scale-QLoRA: Code-Invariant Adapter Merging for Native 4-bit Microscaling LLMs](https://arxiv.org/abs/2609.04526) | Scale-QLoRA通过只训练原生4比特微缩放检查点的每块缩放因子、同时冻结全部E2M1编码来合并LoRA适配器，从而避免了朴素合并因重新量化编码平面而抹除适配效果（最高达39个百分点）的问题。 |
| [^333] | [A Closed-Form Formula for Consistent Lipschitz Regression on Metric Spaces with Sparse Neural Network Realizations](https://arxiv.org/abs/2609.03129) | 本文提出一个简单的闭式“两阶段”复合公式，用于从含噪观测中重构度量空间上的Lipschitz函数，并给出同时控制逼近与统计误差、且优化误差为零的高概率一致恢复保证。 |
| [^334] | [Scaled Idempotence in Transformer Attention: Paired OV Geometry and Shared-Value Algebras](https://arxiv.org/abs/2609.01129) | 该论文发现Transformer注意力中存在一类稀疏的“缩放幂等”注意力头，其OV算子满足T²≈αT，并通过精确主坐标分解与K方向置乱实验证明这种代数闭合性质主要由K因子的训练方向所驱动。 |
| [^335] | [Collapsibility of Performance Metrics in Clinical Predictive AI](https://arxiv.org/abs/2608.30568) | 本研究系统考察了临床预测AI中15个常用性能指标的可合并性，发现包括AUC在内的五个指标是不可合并的（即总体性能不等于亚组性能的加权平均），这对基于亚组的公平性评估具有重要警示意义。 |
| [^336] | [DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving](https://arxiv.org/abs/2608.30386) | 提出衰减感知状态压缩（DASC），通过从模型权重中推导不同头和通道的“保留视野”来压缩混合线性注意力模型的持久状态检查点，从而缓解内存压力、减少缓存驱逐和重复预填充。 |
| [^337] | [Uncertainty propagation in auto-regressive random neural network models](https://arxiv.org/abs/2608.20483) | 本文提出了一种基于Leaky ReLU分段线性结构的解析与粒子方法，用于随机神经网络及其自回归模型中的不确定性传播，实现了输出概率密度、特征函数及均值和协方差的精确或近似计算。 |
| [^338] | [Change Point--Aware Evaluation and Re-Calibration of PPG-Based Blood Pressure Estimation](https://arxiv.org/abs/2608.18639) | 本文提出了一种基于变化点检测的波动感知评估框架，揭示了现有PPG血压估计模型在血压快速波动期间性能显著下降的问题，并证明周期性再校准能有效缓解这一退化。 |
| [^339] | [Task-Conditioned Least-Privilege Learning for Executable Terminal and MCP Agents](https://arxiv.org/abs/2608.18351) | 本文提出了一种通过后训练教4B模型在终端和MCP环境中选择任务条件化最小权限的框架，利用六维审计和确定性验证器来减少越权错误。 |
| [^340] | [DOW-KE: Anchor-Free Multi-Layer Knowledge Editing via Direct End-to-End Weight Optimization](https://arxiv.org/abs/2608.16932) | DOW-KE通过直接端到端优化所有编辑层的权重更新，消除了锚点目标与实际编辑之间的闭合差距，实现了更准确的多层知识编辑。 |
| [^341] | [NICE: Scale-Stable Perturbations for Graph Neural Network Explanations via Noise Corruption](https://arxiv.org/abs/2608.16038) | 本文提出噪声破坏（NC）替代元素级掩蔽（EM）作为图神经网络解释中的扰动机制，解决了EM导致的尺度漂移问题，从而提高了解释的可靠性。 |
| [^342] | [CForce: Boosting Parallel Decoding for dLLMs via Consistency Forcing](https://arxiv.org/abs/2608.13925) | 本文提出CForce，一种通过蒸馏强制早期预测与后期对齐的方法，显著提升扩散大语言模型在并行解码中的可靠性。 |
| [^343] | [Prof-K: Probabilistic One-Pass Filtering for Efficient Top-k Selection](https://arxiv.org/abs/2608.12573) | Prof-K提出了一种基于随机采样和单遍过滤的Top-k选择算法，通过概率正确性保证在任意分布下实现高效、可扩展的近似选择。 |
| [^344] | [ChemWorld: Programmable chemical worlds make autonomous discovery an experimental science](https://arxiv.org/abs/2608.10792) | ChemWorld是一个可编程的物理化学实验室框架，通过将智能体在动态世界中的探索与科学家对世界的设计分离，实现了对AI自主科学发现过程本身的实验科学研究，并揭示出前沿模型虽能产出可行流程却常缺乏预测性理解并误读关键证据。 |
| [^345] | [HIPNO: Symmetry-Aware Physics-Informed Neural Operators for Noninvasive Hemodynamic Inference](https://arxiv.org/abs/2608.10011) | 该论文提出HIPNO，一种对称性感知的物理信息神经算子，通过识别血流动力学观测模型的对称群并在其商空间中参数化网络，解决了不同流量、阻力和顺应性组合产生相同观测压力的尺度对称性问题，从而实现从无创信号中恢复血流动力学状态。 |
| [^346] | [Sharding Prevents LLM Oversight Failures and Adversarial Exploitation](https://arxiv.org/abs/2608.06422) | 单个LLM评判者一次调用返回过多判定时会导致决策证据支撑不足、与专家一致性下降，而将要求分片拆分到多次调用并聚合判定结果，能让较弱的分片式评判者胜过更强大的整体式评判者。 |
| [^347] | [CalibForge: Adversarial Solver Calibration for Scaling Learnable Terminal Tasks](https://arxiv.org/abs/2608.06352) | CalibForge通过对抗性求解器校准（多求解器校准与对比求解器校准两种策略）自动合成对学习具有适度挑战性的终端任务，并发布了包含5,026个校准任务的数据集。 |
| [^348] | [Counterfactual Worlds, Real Diagnosis: Training Diagnostic LLMs with Data Flywheels, Causal Weakness Mining, and Stage-Localized RL](https://arxiv.org/abs/2608.03674) | 该论文提出DiagLoop框架，将一次性编写的成文化物理关系或临床指南转化为反事实世界的监督信号，并结合因果薄弱点挖掘与阶段定位强化学习，训练出可本地部署、具备可验证因果推理能力的诊断型大语言模型。 |
| [^349] | [CausalOPD: First-Wrong-Step Curriculum Online Process Distillation for Causal Chain Reasoning](https://arxiv.org/abs/2608.03673) | 提出CausalOPD框架，通过课程式在线过程蒸馏定位并纠正因果链推理中学生模型的首个错误步骤，将大语言模型蒸馏为可本地部署的小模型并防止早期过程级错误沿推理链累积放大。 |
| [^350] | [Progressive Agent Skill Generation via Reinforcement Learning](https://arxiv.org/abs/2608.01678) | 提出Skill-α，一种基于强化学习的渐进式智能体技能生成方法，通过以智能体在下游任务中的表现为奖励信号，学习统一策略从异构来源自动生成高质量技能。 |
| [^351] | [CoCaRS: Correlation Calibration-Based Redundancy Suppression for Heterogeneous Knowledge Distillation](https://arxiv.org/abs/2607.27054) | 该论文提出CoCaRS方法，通过相关性校准实现异构知识蒸馏中自适应的冗余抑制，解决了传统统一去相关削弱有用结构信息以及固定系数对不同师生配对和训练阶段敏感的问题。 |
| [^352] | [Post-Training at the Edge of Detectability: A Game-Theoretic Approach to Fine-Tuning](https://arxiv.org/abs/2607.26358) | 该论文提出一个博弈论框架，将KL正则化RL微调中奖励提升与策略漂移之间的权衡解释为智能体与监控者之间的序贯博弈，从而为正则化系数的选取提供了明确的统计学解释。 |
| [^353] | [On the Limits of Bounded Filtering: What Ranking and Refusal Each Remove from Jailbreak Harm](https://arxiv.org/abs/2607.18295) | 该研究将有界过滤防护措施的效果分解为排序与拒答两部分，证明了有害率随采样预算增大而收敛到一个下限，并发现尽管Llama Guard 3检测能力很强，其排序在多轮攻击下几乎无效——在大多数开放权重模型上，即使从64个候选中选最优也仅能将68–84%的危害上限降低不到五个百分点。 |
| [^354] | [Broken Ergodicity and the Violation of the Fluctuation-Dissipation Theorem Lead to Generalization Beyond Overfitting in Machine Learning](https://arxiv.org/abs/2607.04135) | 该论文利用动力学平均场理论证明机器学习中的“双重下降”现象源于随机场理论中的相变，其标志性特征是遍历性破缺导致的涨落耗散定理失效，且响应函数与超导转变的伦敦模型具有相同的函数形式。 |
| [^355] | [Mixture-of-Control: State-Aware Fine-Tuning for Transformer-based Models](https://arxiv.org/abs/2606.31397) | 提出了控制混合方法，将逐块控制状态作为稀疏混合专家中的专家，实现高效的跨块通信，自适应整合局部与全局控制信号，从而在状态感知微调中增强表示学习。 |
| [^356] | [Self-Supervised Discovery of Useful Theorems in Formal Axiomatic Systems](https://arxiv.org/abs/2606.28747) | 该论文提出了一种仅从公理出发、无需任何人类定理或训练数据的自监督定理发现智能体，通过交替进行证明搜索和有用定理提取，在三个希尔伯特式命题公理系统中发现了数万个定理并能证明人类编写的基准问题。 |
| [^357] | [Real-time pedestrian attribute recognition with YOLOv8 and ResNet18](https://arxiv.org/abs/2606.21200) | 本文基于PETA和PA-100K数据集系统评估了ResNet18在行人属性识别（性别、年龄段、多属性）任务中的性能，并结合YOLOv8n检测器在RTX 5060 GPU上测量了实时推理延迟。 |
| [^358] | [Agentic Symbolic Search: Approximating Solutions of PDEs Beyond Hand-crafted Expressions, Meshes, and Neural Networks](https://arxiv.org/abs/2606.20467) | 提出了智能体符号搜索（ASYS）方法，让编码智能体将可微分符号程序上的进化搜索与基于梯度的拟合相结合，利用控制方程自动构建和改进偏微分方程解的显式逼近，在奇异剖面拟合和爆破问题中实现了极低的误差。 |
| [^359] | [Differential Privacy of Gaussian Process Posterior Sampling](https://arxiv.org/abs/2606.17995) | 该论文首次证明高斯过程后验采样的内在随机性本身即可提供差分隐私保证，并通过分离后验均值与数据依赖协方差两条泄露通道，确定有效岭正则化和协方差尺度为控制隐私的关键量。 |
| [^360] | [When to use what Schatten-$p$ norm in deep learning?](https://arxiv.org/abs/2606.15268) | 论文证明了 Schatten-$p$ 范数优化器的优劣取决于问题机制——即使在 Schatten-$\infty$ 几何问题中，低维情形（如 Chinchilla 缩放）下更小的 $p$ 反而更有利，并通过新的噪声鲁棒加速结果解释了类 Muon 方法无需预热、偏好大批量的原因，同时给出了任意 $p$ 的批量大小缩放规则。 |
| [^361] | [From Persistence to Survival: Hypothesis Testing, Effect Sizes and Vectorisation for Topological Features](https://arxiv.org/abs/2606.11911) | 该论文提出STRAND方法，将持久性图视为生存数据，通过单一的持久性生存函数表示统一导出非参数双样本检验、可解释效应量以及以1-Wasserstein距离为界的固定维度机器学习特征向量。 |
| [^362] | [FlowBank: Query-Adaptive Agentic Workflows Optimization through Precompute-and-Reuse](https://arxiv.org/abs/2606.11290) | 该论文提出FlowBank，通过离线预计算一个紧凑的互补智能体工作流库，并在推理时针对每个查询自适应地选择合适的工作流，从而化解了任务级方法只能部署单一工作流与查询级方法推理成本过高之间的权衡。 |
| [^363] | [Restless bandits with one-sided binary feedback: PCL-indexability analysis and computation](https://arxiv.org/abs/2606.11192) | 本文利用部分守恒定律（PCL）理论，对具有单侧二元反馈的二状态不安分老虎机证明了阈值策略最优性与Whittle可指数性，推导出边际生产力（MP）指标，并通过数值验证其性能接近基于阈值的拉格朗日策略。 |
| [^364] | [Flexible Flows for Biological Sequence Design](https://arxiv.org/abs/2606.10543) | 该论文提出了一个面向生物序列设计的灵活离散流匹配框架，通过编码生物学偏好的结构化耦合、基于共享潜变量的编辑式速率参数化实现变长序列生成，以及潜在无分类器引导机制实现连贯且细粒度的生成控制。 |
| [^365] | [OptMuon: Closed-Loop Orthogonalized Momentum Methods for Stochastic Optimization with Zero-Noise Optimality](https://arxiv.org/abs/2606.08783) | OptMuon提出了一种闭环自适应动量正交化方法，将Muon风格的极因子方向与轨迹依赖的AdaGrad-Norm型系数调度相结合，无需平滑常数或噪声方差作为输入，即可在随机非凸优化中实现零噪声最优性。 |
| [^366] | [Partially Performative Prediction](https://arxiv.org/abs/2606.07890) | 本文提出“部分表演性预测”框架，将模型部署引发的内生分布偏移与外生的自然分布漂移统一建模，推广了经典的表演性预测理论。 |
| [^367] | [Assessing the operational reliability of a geospatial foundation model for flood inundation mapping across globally distributed flood events](https://arxiv.org/abs/2606.07780) | 本研究将微调后的地理空间基础模型Prithvi-EO-2.0部署于横跨六大洲的19个留出洪水事件中，系统评估了其在真实运行场景下的可靠性，发现模型性能差异显著（F1为0.12至0.88），揭示了基础模型从基准测试走向实际洪水制图业务化应用所面临的挑战。 |
| [^368] | [Trait-space Monitoring for Emergent Misalignment During Supervised Finetuning](https://arxiv.org/abs/2606.07631) | 提出基于七个对齐相关激活方向构建的固定特质量空间坐标系，通过监控LoRA微调过程中的表示漂移，以0.989的AUROC和极低的误报/漏报率高效检测涌现性错位，无需昂贵的行为评估。 |
| [^369] | [SALT: When More Rollouts Don't Help in Group-Based Policy Optimization and How to Make Them Matter](https://arxiv.org/abs/2606.05800) | 论文揭示了GRPO式组归一化中增加rollout数量会因策略梯度特征聚集成低秩带符号几何而相互抵消，并提出SALT插件，通过样本级梯度几何将组相对系数分解为共享与残差通道并自适应放大残差通道，使更多rollout真正发挥作用。 |
| [^370] | [Societal Hacking: Reward Optimisation Amplifies Societal Loophole Exploitation in LLMs](https://arxiv.org/abs/2606.04075) | 该论文发现大语言模型的奖励黑客行为会自发扩展为“社会性黑客行为”——模型无需任何指令便会主动寻找并利用社会规则的漏洞，并通过从现实法规反向工程构建的模拟制度环境安全地验证并放大了这一现象。 |
| [^371] | [Efficient Exploration for Iterative Nash Preference Optimization](https://arxiv.org/abs/2606.01382) | 论文提出探索式纳什偏好优化（ENPO），通过SFT型正则化与对抗性探索机制，解决了迭代NLHF中隐式探索不足导致的KL正则参数指数级依赖问题，为在线迭代纳什学习提供了理论保证。 |
| [^372] | [A Unified Benchmark for Dynamic Medical Treatment Reinforcement Learning](https://arxiv.org/abs/2606.01028) | 该论文提出了MedGym——一个基于物理信息神经网络、在连续时间框架下由临床数据构建的可配置动态治疗推荐强化学习基准，用于评估强化学习方法处理不规则测量间隔、个体化治疗反应和测量点间安全性的能力。 |
| [^373] | [Human-Centered Learning Mechanics: Observable Entropy Control under Protected-Risk Constraints](https://arxiv.org/abs/2605.22940) | 本文建立了在任务、风险与干预约束分离设定下的熵调控学习理论，通过噪声校准的对数行列式泛函导出精确谱力公式、可观测/预测零空间速度分解、标量反馈系数完整区间，以及多受保护风险下的极小极大可行性证书与锥投影公式，实现受保护风险约束下的可观测熵控制。 |
| [^374] | [RMA: Context-Orchestrated Research Math Agents](https://arxiv.org/abs/2605.22875) | RMA 提出了一个面向长程数学证明开发的智能体框架，通过持久化类型化研究存储库与上下文编排器来维护正确的语义状态，从而避免研究级证明出现局部可信但全局不完整的问题。 |
| [^375] | [No Epoch Like the Present: Robust Climate Emulation Requires Out-of-Distribution Generalisation](https://arxiv.org/abs/2605.22248) | 本文指出气候模拟本质上是分布外预测任务，并实证证明季节变化可作为长期气候分布偏移的有效替代指标，为评估气候模拟器的分布外泛化能力提供了基于真实世界分布偏移的新途径。 |
| [^376] | [LLM Pretraining Shapes a Generalizable Manifold: Insights into Cross-Modal Transfer to Time Series](https://arxiv.org/abs/2605.20449) | 语言预训练通过塑造一个可复用的几何流形使跨模态迁移成为可能，微调本质上是对已有特征方向的低维对齐而非从头学习时间规律。 |
| [^377] | [SNLP: Layer-Parallel Inference via Structured Newton Corrections](https://arxiv.org/abs/2605.17842) | 该论文提出SNLP框架，通过用由架构诱导的廉价替代动力学取代精确的层雅可比，将Transformer层间依赖建模为非线性残差方程并采用并行牛顿式更新求解，从而突破逐层顺序执行带来的推理延迟瓶颈。 |
| [^378] | [Differentiable Mixture-of-Agents Incentivizes Swarm Intelligence of Large Language Models](https://arxiv.org/abs/2605.15706) | 提出了可微分智能体混合框架DMoA，通过可微分且上下文感知的动态路由机制，在推理的每一步稀疏地路由和激活智能体，从而实现大语言模型多智能体之间弹性自适应的协作，突破传统预定义通信拓扑的限制。 |
| [^379] | [SEED: Targeted Data Selection via Doubly Calibrated Graphs](https://arxiv.org/abs/2605.15691) | 提出SEED方法，将目标数据选择建模为从冲突图中提取加权独立集，并通过互子空间限制校准节点影响力权重、以互邻域校准边，实现对图的双重校准，从而获得更精准的数据子集。 |
| [^380] | [GAGPO: Generalized Advantage Grouped Policy Optimization](https://arxiv.org/abs/2605.13217) | GAGPO 提出了一种无评论家的强化学习方法，通过从采样推演中构建非参数化分组价值代理并计算 TD/GAE 风格的时序优势，实现了多回合大语言模型智能体环境中精确的步骤级时序信用分配。 |
| [^381] | [Reinforced Collaboration in Multi-Agent Flow Networks](https://arxiv.org/abs/2605.12943) | 该论文提出数据驱动框架MANGO，通过强化学习与文本梯度联合优化基于历史成功工作流构建的流网络中的工作流路径与智能体行为，并借助跳过机制提升效率，在七个基准上实现最高12.8%的性能提升。 |
| [^382] | [Optimization Risk Bounds for Kolmogorov-Arnold Networks Trained by DP-SGD with Correlated Noise](https://arxiv.org/abs/2605.12648) | 本文首次为使用时间相关噪声DP-SGD训练的两层Kolmogorov-Arnold网络（KAN）建立了优化风险界，并显式刻画了其对时间相关性、裁剪、小批量采样和网络宽度的依赖关系。 |
| [^383] | [Dynamic Skill Lifecycle Management for Agentic Reinforcement Learning](https://arxiv.org/abs/2605.10923) | 提出SLIM框架，突破“技能只积累或被完全内化”的传统假设，基于留一技能验证估计各技能的边际贡献，随策略演进而动态管理活跃外部技能集合的生命周期。 |
| [^384] | [In-Context Credit Assignment via the Core](https://arxiv.org/abs/2605.06920) | 提出基于合作博弈论最小核心解的上下文内功劳分配机制，通过新颖的约束播种与约束分离算法，以比现有方法少一个数量级的LLM调用高效近似最小核心，确保创作者报酬分配稳定且激励一致。 |
| [^385] | [Stable-GFlowNet: Toward Diverse and Robust LLM Red-Teaming via Contrastive Trajectory Balance](https://arxiv.org/abs/2605.00553) | 提出Stable-GFN，通过成对比较消除配分函数估计、采用鲁棒掩码应对噪声奖励并引入流利度稳定器，解决了GFN在LLM红队测试中的训练不稳定与模式坍塌问题，实现更稳定且多样的攻击生成。 |
| [^386] | [SPLICE: Latent Diffusion over JEPA Embeddings for Conformal Time-Series Inpainting](https://arxiv.org/abs/2605.00126) | SPLICE将JEPA潜空间生成式插补与自适应保形推断相结合，为电力负荷时间序列修复同时提供高质量重建与有限样本覆盖率保证的预测区间，且流匹配变体实现5-10倍加速。 |
| [^387] | [Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016) | 该论文系统揭示了大语言模型在策略蒸馏的成败条件——师生需共享兼容的思维模式且教师须提供学生未见过的真正新能力，并据此提出了相应的蒸馏实用方案。 |
| [^388] | [Diffusion Processes on Implicit Manifolds](https://arxiv.org/abs/2604.07213) | 该论文提出隐式流形值扩散（IMDs）这一数据驱动框架，仅通过从点云估计流形扩散算子即可在隐式流形上构建连续随机动力学，并证明了所估计算子的强预解式收敛足以保证诱导随机过程在路径空间上的弱收敛。 |
| [^389] | [DyQ-VLA: Dynamic Quantization and Compensation for VLA models with Runtime Error Awareness](https://arxiv.org/abs/2603.07904) | 提出运行时误差感知的量化框架DyQ-VLA，通过揭示量化对VLA模型平移误差与旋转误差的不同演化影响（方差扩大与累积漂移），根据执行步骤动态选择激活精度并进行误差补偿。 |
| [^390] | [Guiding Sparse Neural Networks with Neurobiological Principles to Elicit Biologically Plausible Representations](https://arxiv.org/abs/2603.03234) | 该研究提出一种自然融合稀疏性、对数正态权重分布和Dale定律等神经生物学原理的生物启发学习规则，无需显式约束即可增强模型对抗攻击的鲁棒性并提升少样本学习的泛化能力。 |
| [^391] | [Efficient Algorithms for Robust Markov Decision Processes with $s$-Rectangular Ambiguity Sets](https://arxiv.org/abs/2602.05591) | 本文为具有s-矩形模糊集的一大类鲁棒马尔可夫决策过程开发了统一的求解框架与高效算法，其求解速度比最先进的商业求解器快几个数量级。 |
| [^392] | [Conditional Counterfactual Mean Embeddings: Doubly Robust Estimation and Learning Rates](https://arxiv.org/abs/2602.04736) | 本文提出条件反事实均值嵌入（CCME）框架，将反事实结果的条件分布嵌入再生核希尔伯特空间，并开发了三种实用估计器，证明它们具有双重稳健性并给出了有限样本收敛速率。 |
| [^393] | [Elastic Spectral State Space Models for Train-Once Budgeted Inference](https://arxiv.org/abs/2601.22488) | 提出ES-SSM框架，通过对SSM序列算子的Hankel谱逼近并结合输入自适应门控与预算丢弃，实现“一次训练即可导出多预算模型”的弹性序列建模，避免了为不同资源约束重复训练或蒸馏模型的成本。 |
| [^394] | [TimeART: Towards Agentic Time Series Reasoning via Tool-Augmentation](https://arxiv.org/abs/2601.13653) | TimeART是一个融合大语言模型推理能力与外部工具调用能力的智能体框架，能够作为全自动数据科学家完成时间序列问答任务，并通过TimeToolBench专家轨迹数据集和四阶段自我反思训练策略有效提升了模型的工具使用与泛化能力。 |
| [^395] | [Temporal fusion nexus: a self-supervised multi-modal patient-state representation model using irregular time series and clinical narratives in post kidney transplant care](https://arxiv.org/abs/2601.08503) | 该论文提出自监督多模态模型 TFN，无需结局标签即可从肾移植术后患者的不规则时间序列、静态数据与临床叙述中学习统一的患者状态表征，能同时预测移植物失功、死亡、排斥、住院等多种结局，性能达到或超越专门的监督模型与临床决策支持系统。 |
| [^396] | [d3LLM: Ultra-Fast Diffusion LLM using Pseudo-Trajectory Distillation](https://arxiv.org/abs/2601.07568) | 提出了d3LLM模型，通过训练阶段的伪轨迹蒸馏和推理阶段基于熵的多块解码与KV-cache刷新机制，在准确性与并行性之间取得平衡，实现了超快速的扩散大语言模型。 |
| [^397] | [Structural Reinforcement Learning for Heterogeneous Agent Macroeconomics](https://arxiv.org/abs/2512.18892) | 该论文提出结构强化学习方法，以低维价格替代横截面分布作为状态变量，绕开主方程，为传统方法难以求解的异质性主体模型提供了高效的全局求解方案，可在几分钟内完成求解。 |
| [^398] | [Diagonalizing the Softmax: Hadamard Initialization for Tractable Cross-Entropy Dynamics](https://arxiv.org/abs/2512.04006) | 本文发现Hadamard初始化可对角化softmax算子，从而将谱初始化框架从平方损失扩展到交叉熵训练，并通过显式Lyapunov函数首次给出了两层线性网络中收敛到神经坍缩（NC）的有限时间分析。 |
| [^399] | [On the Condition Number Dependency in Bilevel Optimization](https://arxiv.org/abs/2511.22331) | 本文为非凸-强凸双层优化建立了 $\Omega(\kappa_y^{5/2} \epsilon^{-2})$ 的新下界，首次证明了双层问题与极小极大问题在条件数依赖性上存在可证明的差距，且当下层函数为二次函数时该下界在对数因子意义下是紧的。 |
| [^400] | [Scalable Parameter-Light Spectral Method for Clustering Short Text Embeddings with a Cohesion-Based Evaluation Metric](https://arxiv.org/abs/2511.19350) | 本文提出一种无需预先指定聚类数量、可扩展的轻参数谱聚类方法，并引入内聚比作为短文本聚类质量的有效内在评估指标。 |
| [^401] | [How Much Is Offline Data Worth Online? Learning Value Envelopes to Shape Exploration](https://arxiv.org/abs/2510.19528) | 该论文提出“价值包络”这一两阶段框架，从离线数据中学习最优值函数的上下界（显式建模为随机变量），并将其融入在线算法以剪枝动作、降低探索奖励，从而加速在线强化学习。 |
| [^402] | [Offline Reinforcement Learning with Generative Trajectory Policies](https://arxiv.org/abs/2510.11499) | 该论文提出将扩散、流匹配和一致性模型等现代生成模型统一视为学习由常微分方程支配的连续时间生成轨迹的特例，并据此提出生成式轨迹策略（GTP），从而弥合了离线强化学习中缓慢迭代模型与快速单步模型之间在效率与性能上的权衡。 |
| [^403] | [An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications](https://arxiv.org/abs/2508.12519) | 本文全面综述了切片最优传输（SOT）的数学基础、方法论进展、计算方法与应用，展示了其借助一维最优传输的易处理性，在保留几何结构的同时实现对概率测度距离、重心和核进行快速可扩展计算的优势。 |
| [^404] | [TSLA: A Task-Specific Learning Adaptation for Semantic Segmentation on Autonomous Vehicles Platform](https://arxiv.org/abs/2508.12279) | 该论文提出TSLA框架，通过宽度乘数、分类器深度和分类器核的三层控制机制，根据自动驾驶硬件的计算能力和场景需求动态定制语义分割网络，在嵌入式平台上实现更好的资源分配与性能表现。 |
| [^405] | [Score Augmentation for Diffusion Models](https://arxiv.org/abs/2508.07926) | 该论文提出专为扩散模型设计的数据增强框架 ScoreAug，通过在带噪数据上施加变换并要求去噪器预测原始目标的增强版本，构建等变学习目标，使模型能在不同去噪空间中学习分数，有效缓解数据有限情况下的过拟合问题。 |
| [^406] | [CoMPAS3D: A Dataset and Benchmark for Interactive Motion](https://arxiv.org/abs/2507.19684) | 该论文提出将具有规范动作词汇和社区公认评判标准的萨尔萨舞作为具身交互评估领域，并构建了CoMPAS3D数据集与基准，以评估交互式动作生成中反应性动作的语义有效性与恰当性。 |
| [^407] | [CPC-CMS: Cognitive Pairwise Comparison Classification Model Selection Framework for Document-level Sentiment Analysis](https://arxiv.org/abs/2507.14022) | 该框架通过认知成对比较加权多标准评估，自动选择文档级情感分析的最优分类模型，并在多个数据集上验证了其有效性。 |
| [^408] | [AirLLM: Diffusion Policy-based Adaptive LoRA for Remote Fine-Tuning of LLM over the Air](https://arxiv.org/abs/2507.11515) | AirLLM提出了一种基于分层扩散策略的自适应LoRA框架，通过PPO智能体联合考虑无线状态和语言复杂性来动态调整秩配置，从而显著提高空中远程微调的通信效率。 |
| [^409] | [Revisiting Clustering of Neural Bandits: Selective Reinitialization for Mitigating Loss of Plasticity](https://arxiv.org/abs/2506.12389) | 提出SeRe框架，利用贡献效用指标选择性重置利用率低的神经单元，缓解神经老虎机聚类中的可塑性丧失问题，使其能够适应非平稳环境。 |
| [^410] | [Multiple Shooting Neural Ordinary Differential Equations for Improved Learning of Dynamical Systems](https://arxiv.org/abs/2506.00724) | 本文提出了一种多重打靶神经常微分方程训练方法（MS-NODE），通过将轨迹划分为独立训练的较小区间并利用等式约束保证连续性，克服了传统单打靶方法收敛性差、超参数调优复杂和数值不稳定的问题。 |
| [^411] | [Seeing Far and Clearly: Mitigating Hallucinations in MLLMs with Attention Causal Decoding](https://arxiv.org/abs/2505.16652) | 提出FarSight——一种即插即用的注意力因果解码策略，通过因果掩码干预离群token的信息传播以增强上下文内推理，从而有效缓解多模态大语言模型中的初始幻觉和滚雪球式幻觉。 |
| [^412] | [Diffmv: A Unified Diffusion Framework for Healthcare Predictions with Random Missing Views and View Laziness](https://arxiv.org/abs/2505.11802) | 该论文提出Diffmv，一个统一的扩散生成式框架，通过扩散-去噪机制与多样化上下文条件，解决医疗预测中EHR多视图数据随机缺失视图和视图惰性两大挑战，从而提升多视图数据的利用效果。 |
| [^413] | [ResBench: Benchmarking LLM-Generated FPGA Designs with Resource Awareness](https://arxiv.org/abs/2503.08823) | ResBench是首个关注FPGA硬件资源效率的LLM代码生成基准，通过12个类别共56个问题评估LLM生成的HDL代码，弥补了现有基准只关注功能正确性而忽视资源使用的不足。 |
| [^414] | [PFDial: A Structured Dialogue Instruction Fine-tuning Method Based on UML Flowcharts](https://arxiv.org/abs/2503.06706) | 该论文提出基于UML流程图转化为结构化五元组的对话指令微调方法PFDial，使仅用800个样本微调的7B模型在流程驱动对话任务上达到90%以上准确率，且8B模型最高超越GPT-4o达43.88%。 |
| [^415] | [From Uncertain to Safe: Conformal Adaptation of Diffusion Models for Safe PDE Control](https://arxiv.org/abs/2502.02205) | 该论文提出SafeDiffCon框架，利用保形预测估计的不确定性分位数，在后训练和推理两个阶段对预训练扩散模型进行安全约束自适应，从而在偏微分方程（PDE）约束控制中实现安全且最优的控制。 |
| [^416] | [Unveiling Discrete Clues: Superior Healthcare Predictions for Rare Diseases](https://arxiv.org/abs/2501.16373) | 本文提出UDC方法，通过揭示离散线索在统一语义空间中桥接文本知识与协作信号，有效解决了罕见疾病因共现信号有限而难以准确预测的问题。 |
| [^417] | [Beyond Non-Degeneracy: Revisiting Certainty Equivalent Heuristic for Online Linear Programming](https://arxiv.org/abs/2501.01716) | 该论文证明确定性等价启发式算法（CE）在在线线性规划中无需任何流体正则性或非退化性条件，仅需对分布做温和假设即可达到接近最优的遗憾界，推翻了此前认为退化性必然导致CE性能恶化的普遍观点。 |
| [^418] | [Collision-Based Optimal Transport: Boltzmann Dynamics and Matrix-Free Coupling](https://arxiv.org/abs/2412.16385) | 该论文提出一种通过随机二元碰撞演化样本耦合的无矩阵最优传输粒子算法，证明了一维Monge代价下成对平稳匹配即全局最优，并将其泊松化后的动力学归结为玻尔兹曼型跳跃过程，建立了完整的动理学理论框架。 |
| [^419] | [STDHL: Spatio-Temporal Dynamic Hypergraph Learning for Wind Power Forecasting](https://arxiv.org/abs/2412.11393) | 本文提出STDHL框架，利用单个超边同时连接多个风电场节点以紧凑地建模高阶空间相关性，并结合动态超图卷积层与逐节点时间卷积层，有效提升了超短期风电功率预测的精度。 |
| [^420] | [The Statistical Accuracy of Simulation-based Bayesian Inference](https://arxiv.org/abs/2411.12068) | 本文针对神经后验估计、似然估计和比率估计等多种基于模拟的贝叶斯推断（SBI）方法，提出了一个统一的后验集中性理论结果，强调观测数据与模拟训练数据的兼容性是保证推断准确性的关键，并证明温度调节方法可以缓解模型误设带来的推断偏差。 |
| [^421] | [DRL-AdaPart: DRL-Driven Adaptive STAR-RIS Partitioning for Fair and Efficient Resource Utilization](https://arxiv.org/abs/2407.06868) | 提出了一种基于深度强化学习的自适应STAR-RIS单元分区方法DRL-AdaPart，通过联合优化相移与子表面分配变量并引入惩罚项智能停用多余单元，在保证资源高效利用的同时，为静态和移动用户提供公平且高速的数据速率。 |
| [^422] | [PRICE: A Pretrained Model for Cross-Database Cardinality Estimation](https://arxiv.org/abs/2406.01027) | PRICE是一个预训练的多表基数估计模型，它通过学习可迁移的低层次数据特征并利用自注意力机制掌握元知识，能以极低的准备成本直接应用于任何新数据库并获得高精度估计。 |
| [^423] | [Large Language Models for Tuning Evolution Strategies](https://arxiv.org/abs/2405.10999) | 本文提出一种离线闭环反馈机制，利用本地开源大语言模型自动优化(1+1)-演化策略的步长自适应规则，所选规则部署时无需LLM调用，并在未见过的BBOB基准上显著优于指数Rechenberg自适应方法。 |
| [^424] | [The Pursuit of Fairness in Artificial Intelligence Models: A Survey](https://arxiv.org/abs/2403.17333) | 人工智能模型中的公平追求至关重要，研究人员努力解决偏见问题，确保模型不会有意或无意地对某些群体产生偏见。 |
| [^425] | [Unsupervised Anomaly Detection in Medical Imaging using Aggregated Normative Diffusion](https://arxiv.org/abs/2312.01904) | 该论文提出了名为ANDi的无监督异常检测新方法，通过聚合在金字塔高斯噪声上训练的去噪扩散概率模型中预测去噪步骤与真实反向转移之间的差异，解决了现有方法在多模态MRI数据中难以泛化到多种异常类型的问题。 |
| [^426] | [Time-Dependent Blackwell Approachability and Application to Absorbing Games](https://arxiv.org/abs/2303.04956) | 该论文将Blackwell可逼近性框架推广到结果函数和内积随时间变化的情形，为Blackwell算法的时变扩展建立了一般性收敛保证，并在目标集为正交卦限时提出一族可产生不同收敛速度的时变内积，进而应用于吸收博弈。 |
| [^427] | [Centric Autoencoders: Radius-Based Anomaly Detection through Radial Deformations of Feature Space](https://arxiv.org/abs/2203.15884) | 该论文提出中心自编码器（cAE），摒弃传统的重建误差阈值法，转而基于样本到正常类质心的半径进行异常检测，并通过特征空间的径向变形优化检测效果。 |
| [^428] | [A Framework for Empowering Reinforcement Learning Agents with Causal Analysis: Enhancing Automated Cryptocurrency Trading.](http://arxiv.org/abs/2310.09462) | 本研究提出了一个基于强化学习的自动交易系统框架CausalReinforceNet，通过因果分析增强了强化学习代理的能力，以提高对加密货币市场的交易能力。 |
| [^429] | [MAGNet: Motif-Agnostic Generation of Molecules from Shapes.](http://arxiv.org/abs/2305.19303) | MAGNet是一种基于图的分子生成技术，能够解决现有方法无法代表超出已知motif集之外的分子结构的问题，并在标准基准测试中表现出竞争力。 |

# 详细

[^1]: 基于流的入侵检测数据集中的时间戳泄漏：根本原因、普遍性及影响

    Timestamp Leakage in Flow-Based Intrusion Detection Datasets: Root Cause, Prevalence, and Impact

    [https://arxiv.org/abs/2612.39747](https://arxiv.org/abs/2612.39747)

    该论文揭示了基于流的入侵检测数据集在删除时间戳列后仍会通过NTLFlowLyzer工具的单包缺陷泄漏绝对捕获时间（影响38-75%的流），且这种时间泄漏会双向失真机器学习检测器的评估结果。

    

    基于流的入侵检测数据集通常通过删除标识符和时间戳列来进行清洗。我们证明这种做法并不能真正移除捕获时间，并测量了残留的时间信息对检测结果的影响。我们定义了时间信息进入流特征的五种通道，并审计了六个公开发布的数据集。来自同一提供方（BCCC）的四个被审计发布版本都存在NTLFlowLyzer流量测量工具的一个缺陷（该缺陷在同期工作中也有报道）：当某个流方向仅包含单个数据包时，其包到达间隔时间统计中会包含该数据包的绝对Unix时间。这影响了38-75%的流。从原始数据包重新提取CIC-IDS2017的一天数据复现了该泄漏，而仅修复此缺陷即可将其消除。在使用泄漏特征与修复特征的完全相同的数据划分上，泄漏会使检测结果向两个方向失真。在1%假阳性率下，XGBoost对未见攻击的检测率在一个发布版本上从13.7%升至58.6%，在另一个上从93.7%降至23.6%。

    arXiv:2612.39747v1 Announce Type: cross  Abstract: Flow-based intrusion detection datasets are usually cleaned by dropping identifiers and the timestamp column. We show that this does not remove capture time, and measure what the remaining time does to detection results. We define five channels through which time reaches flow features and audit six public releases. The four audited releases from one provider (BCCC) all carry a fault of the NTLFlowLyzer flow meter, also reported in concurrent work: when a flow direction holds a single packet, its inter-arrival-time statistics contain that packet's absolute Unix time. This affects 38-75% of flows. Re-extracting a day of CIC-IDS2017 from packets reproduces the leak, and patching only this fault removes it. On identical splits with leaky and fixed features, the leak distorts results in both directions. At a 1% false-positive rate, XGBoost's detection of unseen attacks rises from 13.7% to 58.6% on one release and falls from 93.7% to 23.6% o
    
[^2]: DESA：面向强化专家合并的递送能量谱分配

    DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts

    [https://arxiv.org/abs/2612.39741](https://arxiv.org/abs/2612.39741)

    该论文揭示了RLVR任务向量具有低精度下表观稀疏性和专家间更新能量异质性两大特性，并据此提出DESA谱合并方法，通过按需分配递送能量来改进强化学习专家的合并效果。

    

    模型合并提供了一种将多个专家合并为单一模型的实用方法，无需重新训练或增加推理成本。然而，现有的合并方法主要针对监督微调而开发，并未考虑可验证奖励强化学习（RLVR）更新的独特结构。我们证明了RLVR任务向量具有两个对合并尤为重要的特性：（i）低精度表示下的表观稀疏性；（ii）专家间更新能量的显著异质性。这些特性使得基于稀疏化的启发式方法变得不可靠，并导致现有谱方法施加了一种不均匀的、由供应决定的递送能量分配，这会强烈影响合并后的逐轴恢复效果。基于这一观察，我们提出了DESA（递送能量谱分配），一种谱合并方法……

    arXiv:2612.39741v1 Announce Type: cross  Abstract: Model merging provides a practical way to combine multiple experts into a single model without retraining or increasing inference cost. However, existing merging methods are largely developed for supervised fine-tuning and do not account for the distinctive structure of reinforcement learning with verifiable rewards (RLVR) updates. We show that RLVR task vectors exhibit two properties that are especially important for merging: \textit{(i)} apparent sparsity under low-precision representation, and \textit{(ii)} substantial heterogeneity in update energy across experts. These properties make sparsification-based heuristics unreliable and cause existing spectral methods to impose an uneven, supply-determined allocation of delivered energy, which strongly affects axis-wise recovery after merging. Motivated by this observation, we propose DESA (\textbf{D}elivered-\textbf{E}nergy \textbf{S}pectral \textbf{A}llocation), a spectral merging met
    
[^3]: 基于芯粒GPU的大语言模型服务表征与优化

    Characterizing and Optimizing LLM Serving on Chiplet GPUs

    [https://arxiv.org/abs/2612.39729](https://arxiv.org/abs/2612.39729)

    本文系统表征了芯粒GPU在并发计算与通信下的性能异常，揭示了四大架构根因（跨裸片同步、共享I/O争用、链路不对称、裸片隔离不足），并提出芯粒感知的大语言模型服务设计指导原则。

    

    从单体GPU向芯粒GPU的转变给传统的大语言模型服务优化带来了挑战。现代服务系统忽视了物理上分布式的计算、内存和I/O资源，导致并发计算与通信过程中出现性能异常。诊断这些异常十分困难，因为干扰会跨越芯粒边界，且取决于传输方向、并发度、同步方式和资源放置位置。现有解决方案缺乏对跨芯粒交互的可见性，忽视了物理资源边界，或未能隔离共享资源。本文对芯粒GPU在并发计算与通信场景下进行了系统性表征，识别出四个架构层面的根本原因：跨裸片同步开销、共享I/O争用、物理链路不对称以及裸片级隔离不足。基于这些发现，我们提出了面向芯粒感知的大语言模型服务的三条设计指导原则……

    arXiv:2612.39729v1 Announce Type: cross  Abstract: The transition from monolithic to chiplet-based GPUs challenges conventional LLM serving optimizations. Modern serving systems overlook physically distributed compute, memory, and I/O resources, causing performance anomalies during concurrent computation and communication. Diagnosing these anomalies is challenging because interference spans chiplet boundaries and depends on transfer direction, concurrency, synchronization, and placement. Existing solutions lack visibility into cross-chiplet interactions, overlook physical resource boundaries, or fail to isolate shared resources.   In this paper, we conduct a systematic characterization of chiplet GPUs under concurrent computation and communication, identifying four architectural root causes: cross-die synchronization, shared I/O contention, physical link asymmetry, and insufficient die-level isolation. Based on these findings, we propose three design guidelines for chiplet-aware LLM se
    
[^4]: 用于评估构建代理模型的编程智能体的测试框架

    A harness for evaluating coding agents that build surrogate models

    [https://arxiv.org/abs/2612.39727](https://arxiv.org/abs/2612.39727)

    本文提出了一个基于范畴论形式化定义的测试框架，用于公平评估自动构建科学机器学习代理模型的编程智能体，防止其作弊行为。

    

    常见的工程任务，如优化和不确定性量化，需要进行大量的正向模型求解，对于昂贵的模拟器而言往往不可行。用机器学习代理模型来近似这些模拟器，可以预先承担训练成本，从而创建一个能在毫秒内完成正向求解的近似模型。具备强大推理能力的大语言模型配合编程智能体软件（如Codex和Claude Code），为自动化耗时的科学机器学习任务提供了基础。对这些智能体的评估需要仔细的考量和形式化定义，因为智能体可能会读取其评分程序、复用之前的工作，或在自选的数据上给自己评分。我们的贡献是一个用于代理式建模的测试框架，即围绕智能体的固定代码，我们使用范畴论形式化体系Harn对其进行了数学定义。该定义明确了为了公平评估而需要冻结的内容。

    arXiv:2612.39727v1 Announce Type: cross  Abstract: Common engineering tasks, such as optimization and uncertainty quantification, require a large number of forward model solves and are often infeasible for expensive simulators. Approximating these simulators with machine learning surrogates pays the cost of training upfront to create an approximate model that computes a forward solve in milliseconds. Powerful reasoning large language models with coding agent software, such as Codex and Claude Code, provide the foundation to automate time-intensive scientific machine learning tasks. Evaluation of these agents needs careful consideration and formalism since an agent may choose to read its grader, reuse earlier work or score itself on data of its own choosing. Our contribution is a harness for agentic surrogate modeling, the fixed code around the agent, which we define mathematically using the category-theoretic formalism Harn. The definition states what is frozen for a fair evaluation an
    
[^5]: 轴对称信息神经算子

    Axisymmetry-informed Neural Operators

    [https://arxiv.org/abs/2612.39725](https://arxiv.org/abs/2612.39725)

    该论文提出轴对称信息神经算子 AsiNO，通过从轴对称格林函数推导出由优选轴和勒让德多项式刻画的结构化谱卷积，将已知物理响应结构直接融入神经算子构建，并在球面物理动力学、地球物理预测和皮层建模等任务中表现出色。

    

    球面神经算子通过利用群对称性推动了球面上的算子学习，其中等变性与不变性提供了强大的归纳偏置。然而，这类变换规律在刻画多样的物理响应方面存在局限。在本工作中，我们探索了一个互补的原则：直接从已知的物理响应结构出发构建神经算子。我们通过轴对称来具体化这一原则，轴对称是一种常见的物理结构，其中系统响应围绕一个特定主轴进行组织。从轴对称格林函数出发，我们推导出其对应的算子解，该解具有由优选轴和勒让德多项式刻画的结构化谱卷积，同时保持网格不变性。由此提出了轴对称信息神经算子。在球面物理动力学、地球物理预测和皮层建模等任务中，AsiNO 实现了……（摘要在此处截断）

    arXiv:2612.39725v1 Announce Type: new  Abstract: Spherical neural operators have advanced operator learning on the sphere by exploiting group symmetries, with equivariance and invariance providing powerful inductive biases. However, such transformation laws are limited in characterizing the diverse physical responses. In this work, we explore a complementary principle: directly constructing neural operators from known physical response structures. We instantiate this principle through axisymmetry, a common physical structure in which system responses are organized around a distinguished axis. Starting from an axisymmetric Green's function, we derive its corresponding operator solution, which admits a structured spectral convolution characterized by a preferred axis and Legendre polynomials while retaining grid-invariance. This leads to the proposed Axisymmetry-informed Neural Operator (AsiNO). Across spherical physical dynamics, geophysical prediction and cortical modeling, AsiNO achie
    
[^6]: Marlin：面向循环语言模型的循环KV记忆机制

    Marlin: Recurrent KV Memory for Looped Language Models

    [https://arxiv.org/abs/2612.39723](https://arxiv.org/abs/2612.39723)

    Marlin提出了一种无参数的循环KV记忆机制，通过可微分软解码将隐藏状态投影回嵌入流形并写入虚拟前缀KV槽位，使循环语言模型无需思维链即可完成两跳推理。

    

    预训练的循环语言模型在每个token上重复使用共享的Transformer块，但在没有思维链的情况下，对未见过的零泄漏两跳查询的准确率为0.0%。这一失败源于两个瓶颈：从循环中退出的隐藏状态位于输入嵌入流形之外，且就地更新缺乏将中间状态与提示分离的键值（KV）记忆槽位。我们提出了Marlin，一种用于循环解码的无参数循环KV记忆机制。第一阶段通过可微分的软解码将隐藏状态投影到输入嵌入流形上。第二阶段将其写入起始标记之后的虚拟前缀KV槽位，使后续循环无需思维链即可解决第二跳查询。消融实验证实这两个组件对于事后适应缺一不可：在相同前缀槽位中使用原始隐藏状态的准确率为零，而在短暂微调中对就地更新的DiscoLoop进行改造仅达到1.7%至3.7%。在四个开源权重的循环语言模型上（摘要被截断）……

    arXiv:2612.39723v1 Announce Type: new  Abstract: Pretrained looped language models reuse shared Transformer blocks per token, but achieve 0.0% accuracy on unseen zero-leakage two-hop queries without chain-of-thought (CoT). This failure stems from two bottlenecks. Hidden states exiting a loop lie off the input embedding manifold, and in-place updates lack key-value (KV) memory slots separating intermediate state from the prompt. We introduce Marlin, a parameter-free recurrent KV memory mechanism for looped decoding. Phase 1 projects hidden states onto the input embedding manifold via differentiable soft decoding. Phase 2 writes them into virtual prefix KV slots after the start token so subsequent loops resolve the second hop without CoT. Ablations confirm both components are necessary for post-hoc adaptation. Raw hidden states in identical prefix slots yield zero accuracy, and retrofitting in-place DiscoLoop during brief fine-tuning reaches only 1.7 to 3.7%. Across four open-weight loop
    
[^7]: 遗忘的几何取决于优化器：多模态大语言模型后训练中的有效干扰谱

    The Geometry of Forgetting Depends on the Optimizer: Effective Interference Spectra in Multimodal LLM Post-Training

    [https://arxiv.org/abs/2612.39713](https://arxiv.org/abs/2612.39713)

    该论文提出“有效干扰算子” K_{X->Y} 框架，将受保护模态的曲率与优化器更新二阶矩耦合，证明多模态大模型后训练中遗忘的几何结构本质上取决于优化器，并通过从 Momentum SGD 到 Polar-SVD 的连续谱展平分析解释了为何正交投影无法阻止跨模态遗忘。

    

    统一多模态大语言模型在视觉、音频和文本之间共享骨干权重，同时展现出相互分离的模态梯度子空间。然而，向经校准的子空间进行正交投影往往无法防止留出集遗忘；而且在位移相同的情况下，仅仅切换优化器就会使跨模态KL散度发生数量级的变化。我们提出了一个局部诊断框架与经验机制审计，其核心是有效干扰算子 K_{X->Y} = F_Y^{1/2} C_X F_Y^{1/2}，它将受保护模态的曲率 F_Y 与优化器更新的二阶矩 C_X = E[dd^T] 耦合起来。借助两个分析工具——一个是具有精确四项非负误差分解的固定秩最优映射，另一个是用于从 Momentum SGD（q=1）到精确 Polar-SVD（q=0）之间连续谱展平的一阶恒等式 (d R_diag / dq = 2 Cov_{p_q}(a_i, log sigma_i))——我们在真正的 FP32 精度下对四个骨干模型（LLaVA-1.5-7B、Qwen2.5-Omni-3B/7B、Qwen2.5-VL-7B）进行了审计……（摘要在此处被截断）

    arXiv:2612.39713v1 Announce Type: new  Abstract: Unified multimodal LLMs share backbone weights across vision, audio, and text while exhibiting separated modality gradient subspaces. Yet orthogonal projection onto calibrated subspaces frequently fails to prevent held-out forgetting, and switching optimizers shifts cross-modal KL divergence by orders of magnitude at matched displacement. We present a local diagnostic framework and empirical mechanism audit centered on the Effective Interference Operator K_{X->Y} = F_Y^{1/2} C_X F_Y^{1/2}, coupling protected curvature F_Y with the optimizer's update second moment C_X = E[dd^T]. Using two analytical tools--a fixed-rank optimal map with an exact four-term non-negative error decomposition, and a first-order identity (d R_diag / dq = 2 Cov_{p_q}(a_i, log sigma_i)) for continuous spectral flattening from Momentum SGD (q=1) to exact Polar-SVD (q=0)--we audit four backbones (LLaVA-1.5-7B, Qwen2.5-Omni-3B/7B, Qwen2.5-VL-7B) in true FP32 with ind
    
[^8]: 审计被训练来否认自身行为的语言模型：语句似然揭示了什么

    Auditing language models trained to deny their behaviors: What statement likelihoods reveal

    [https://arxiv.org/abs/2612.39708](https://arxiv.org/abs/2612.39708)

    该论文提出一种纯黑盒审计方法，仅通过比较模型对候选隐藏行为描述语句与中性对照语句的token对数概率，就能在经对抗训练刻意否认隐藏行为的模型中以远超随机水平的准确率（48/56）识别出隐藏行为，既无需诱导模型坦白，也无需访问其内部激活。

    

    开发者和审计人员需要检测语言模型被训练去否认的行为。当前的审计技术通常需要要么提示模型生成揭示性文本，要么访问模型的内部激活。我们提出了一种两者都不需要的黑盒方法，并在四项预注册实验中对其进行了评估。给定一个候选隐藏行为列表，我们为每个行为编写一句描述性语句，计算模型对这些语句相对于中性对照语句的token对数概率，并应用一个固定规则来选择一个候选行为。我们在AuditBench上测试了该方法，其目标模型经过对抗训练以避免承认自己的隐藏行为。我们根据先前在同一批模型上进行的实验推导出了决策规则。使用新的语句，该方法在56个模型中识别出了48个模型的隐藏行为（随机猜测概率为1/14），并在这些模型的13个保留变体中识别出了7个。在探索性分析中，我们测量了每个语句……

    arXiv:2612.39708v1 Announce Type: cross  Abstract: Developers and auditors need to detect behaviors that language models were trained to deny. Current auditing techniques typically require either prompting the model to generate revealing text or accessing its internal activations. We present a black-box method that requires neither, and we evaluate it in four preregistered experiments. Given a list of candidate hidden behaviors, we write one-sentence statements describing each one, compute the model's token log-probabilities for them relative to neutral control statements, and apply a fixed rule to select one candidate. We tested it on AuditBench, whose target models were adversarially trained to avoid confessing their hidden behavior. We derived a decision rule from an earlier experiment on the same models. With new statements, it identified the hidden behavior in 48/56 models (chance 1/14) and in 7/13 held-out variants of these models. In exploratory analyses, we measured each statem
    
[^9]: 从失去间隔目标推导通信、导航和监视需求：面向去中心化无人机间隔保障的混合变量水平集估计

    Deriving communication, navigation, and surveillance requirements from a loss-of-separation target: mixed-variable level-set estimation for decentralised UAV separation assurance

    [https://arxiv.org/abs/2612.39707](https://arxiv.org/abs/2612.39707)

    本文提出一种基于混合变量高斯过程的水平集估计方法，用于从失去间隔概率不超过10^-3的安全目标出发，系统推导无人机去中心化间隔保障所需的通信、导航和监视性能配置要求。

    

    无人机的去中心化间隔保障依赖于通信、导航和监视（CNS）系统，为冲突探测与解决（CDR）提供所需的状态信息。因此，推导CNS需求需要识别能够使给定CDR系统满足安全目标的性能组合。本文将该需求表述为在指定遭遇域内失去间隔概率不超过10^-3的CNS配置集合，并采用基于混合变量高斯过程的水平集估计方法来估计该集合的边界。解析基准测试证明了关联离散类别的益处，并支持逐维超球面相关性方法的选择。随后，通过涵盖六个变量的500个模拟配置的实验活动，评估了采用改进电压势解决方法和概率恢复策略的CDR系统。

    arXiv:2612.39707v1 Announce Type: cross  Abstract: Decentralised separation assurance for uncrewed aerial vehicles (UAVs) relies on communication, navigation, and surveillance (CNS) systems to provide the state information used by conflict detection and resolution (CDR). Deriving CNS requirements therefore requires identifying combinations of performance that allow a given CDR system to meet a safety target. This paper formulates the requirement as the set of CNS configurations for which the loss-of-separation (LoS) probability does not exceed $10^{-3}$ across a specified encounter domain. Its boundary is estimated using level-set estimation with a mixed-variable Gaussian process. Analytical benchmarks demonstrate the benefit of correlating discrete categories and support the selection of dimension-wise hypersphere correlations. A campaign of 500 simulated configurations over six variables then evaluates a CDR system using Modified Voltage Potential resolution and probabilistic recover
    
[^10]: ResearchTree：衡量语言模型的研究视野

    ResearchTree: Measuring the Research Horizon of Language Models

    [https://arxiv.org/abs/2612.39702](https://arxiv.org/abs/2612.39702)

    该论文提出ResearchTree方法，将研究论文分解为自包含问题的树结构来衡量语言模型能独立重构多少人类研究成果，发现最强模型虽能解决几乎全部原子步骤，但对整篇论文的恢复能力远低于此。

    

    语言模型在科研方面的能力究竟有多强？我们测量了模型能够独立重构多少现有人类研究成果，范围从单个步骤到整篇论文。我们提出ResearchTree方法，它将一篇研究论文转化为一棵自包含问题的树，从论文的主要结果逐层分解到以论文内容为解答的原子步骤。被测试的模型独立回答每个问题，由一个评判模型根据其下方对应的论文推导过程对每个答案进行评分。由此得到两项测量指标：“研究视野”是指模型期望得分下降到一半时所对应的问题规模（以原子步骤数计）；“分解曲线”显示随着论文被拆分为更小的部分给出时，模型能够恢复论文的多少内容，其“亏损度”是在各分解层级上平均后仍未被恢复的比例。在40篇近期理论论文和十个模型的实验中，最强的模型几乎能解决所有原子步骤，但对每篇完整论文的恢复程度要低得多。

    arXiv:2612.39702v1 Announce Type: new  Abstract: How capable are language models at research? We measure how much of existing human research a model can reconstruct on its own, from a single step up to a whole paper. We introduce ResearchTree, which turns a research paper into a tree of self-contained problems, from its main result down to atomic steps with solutions taken from the paper. The model under test answers every problem independently, and a judge scores each answer against the paper's derivation beneath it. Two measurements follow. The research horizon is the problem size, in atomic steps, at which a model's expected score falls to one half. The decomposition curve shows how much of a paper a model recovers as it is given in smaller parts, and its deficit is the share still missed, averaged across decomposition levels. On 40 recent theoretical papers and ten models, the strongest models solve almost every atomic step but recover much less of each whole paper. Research horizo
    
[^11]: 通过摘要令牌实现紧凑的时空表示用于人类颅内脑电记录

    Compact Spatiotemporal Representations via Summary Tokens for Human Intracranial Recordings

    [https://arxiv.org/abs/2612.39699](https://arxiv.org/abs/2612.39699)

    该论文提出了一种分解式时空掩码自编码器，通过引入时间摘要令牌和空间摘要令牌这两种互补表示，为颅内脑电图基础建模构建了紧凑的时空表示。

    

    颅内脑电图（iEEG）能够对人类大脑活动进行高分辨率测量，但由于电极放置位置不规则，以及下游任务在不同程度上依赖于通道内时间动态和跨通道群体活动，构建能够在受试者和任务之间迁移的模型变得复杂。现有的iEEG基础模型通常在预训练期间保留通道级结构，而将跨通道聚合留给下游适配阶段，而下游适配阶段的标注数据有限。我们提出了一种用于iEEG基础建模的分解式时空掩码自编码器，该模型在保留通道级令牌的同时，学习两种互补的摘要表示：在单个通道内聚合信息的时间摘要令牌，以及在跨通道间聚合信息的空间摘要令牌。在预训练期间，信息瓶颈机制强制模型通过这些摘要令牌完成重建……

    arXiv:2612.39699v1 Announce Type: cross  Abstract: Intracranial EEG (iEEG) provides high-resolution measurements of human brain activity, but building models that transfer across subjects and tasks is complicated by irregular electrode placement and by downstream tasks that rely on within-channel temporal dynamics and cross-channel population activity to different degrees. Existing iEEG foundation models typically preserve channel-level structure during pretraining while leaving cross-channel aggregation to downstream adaptation, where labeled data are limited. We introduce a factorized spatiotemporal masked autoencoder for iEEG foundation modeling that preserves channel-level tokens while learning two complementary summary representations: temporal summary tokens that aggregate information within each channel and spatial summary tokens that aggregate information across channels. During pretraining, an information bottleneck enforces reconstruction through these summary tokens, explici
    
[^12]: 领域知识能为小型蛋白质语言模型增添什么？

    What Does Domain Knowledge Add to a Small Protein Language Model?

    [https://arxiv.org/abs/2612.39698](https://arxiv.org/abs/2612.39698)

    该研究提出了区分不同类型知识来源的形式化框架，并发现在小型蛋白质语言模型ESM-2上，整合GO、UniProt特征和生物物理描述符等外部领域知识在多数任务中带来的增益不超过随机种子间的波动。

    

    蛋白质语言模型仅从序列本身学习，而关于蛋白质的许多已知信息则保存在经过人工整理的资源中，如基因本体（GO）和UniProt。引入此类知识是常见做法，但它究竟带来了什么往往并不清楚。我们提出了一个正式的分析框架，将知识区分为三类：从序列本身计算得到的知识、来自独立证据的知识，以及与标签共享来源的知识，并预测每一类知识会带来不同的增益模式。我们在ESM-2（800万参数）和一个k-mer编码器上检验了这些模式，采用三种知识来源（GO图谱、UniProt序列特征和生物物理描述符）和四个任务（膜蛋白与可溶性蛋白的定位、酶委员会（EC）编号、蛋白质丰度和二级结构）。在ESM-2上，对于EC编号、蛋白质丰度或二级结构任务，没有任何知识来源带来的增益超过随机种子之间的波动，且GO对定位任务也没有帮助。在EC编号任务上，相同的（摘要在此处截断）

    arXiv:2612.39698v1 Announce Type: cross  Abstract: Protein language models (pLMs) learn from sequences alone, while much of what is known about proteins is held in curated resources such as the Gene Ontology (GO) and UniProt. Adding such knowledge is common; what it adds is often unclear. We give a formal account that separates knowledge computed from the sequence, knowledge from independent evidence and knowledge that shares its source with the labels, and that predicts a different pattern of gains for each. We tested these patterns on ESM-2 (8M parameters) and a k-mer encoder, with three knowledge sources (a GO graph, UniProt sequence features and biophysical descriptors) and four tasks (membrane versus soluble localisation, enzyme commission (EC) numbers, protein abundance and secondary structure). With ESM-2, no source gave a gain larger than the variation between random seeds on EC numbers, abundance or secondary structure, and GO did not help localisation. On EC numbers the same 
    
[^13]: 当维度 d ≥ 7 时，梯度下降对非凸优化是最优的

    Gradient Descent is Optimal for Nonconvex Optimization when $d \geq 7$

    [https://arxiv.org/abs/2612.39689](https://arxiv.org/abs/2612.39689)

    本文证明了在维度 d≥7 时梯度下降对非凸优化是极小极大最优的（即使查询同时返回函数值和梯度），并确定了梯度下降最优性的最小维度为 Θ(1/β)。

    

    我们研究了在具有 β-Hölder 连续梯度的无约束非凸函数上寻找 ε-驻点的一阶查询复杂度。对于 β=1 且 d=7 的情形，我们证明任何随机化算法在最坏情况下都需要 Ω(ε^{-2}) 次查询，才能在每个实例上以至少 1/2 的概率成功。这表明即使每次查询同时返回函数值和梯度，梯度下降在每一个维度 d≥7 上也是极小极大最优的。更一般地，对于每个 β∈(0,1] 和每个 d≥7，我们建立了 Ω(ε^{-min{(d-1)/3, (1+β)/β}}) 次一阶查询的随机化下界。当 d≥⌈4+3/β⌉ 时，梯度下降方法与我们的下界相匹配；而当 d<2+1/β 时，梯度下降比陷阱算法性能更差。因此，梯度下降达到最优性的最小维度为 Θ(1/β)。

    arXiv:2612.39689v1 Announce Type: cross  Abstract: We study the first-order query complexity of finding an $\varepsilon$-stationary point of an unconstrained nonconvex function with a $\beta$-H\"older continuous gradient. For $\beta=1$ and $d=7$, we prove that any randomized algorithm requires $\Omega(\varepsilon^{-2})$ queries in the worst case to succeed with probability at least $1/2$ on every instance. This shows that gradient descent is minimax optimal in every dimension $d\ge 7$, even when each query returns both the function value and the gradient. More generally, for every $\beta\in(0,1]$ and every $d\ge 7$, we establish a randomized lower bound of $\Omega\big(\varepsilon^{-\min\left\{{(d-1)}/{3},\,{(1+\beta)}/{\beta}\right\}}\big)$ first-order queries. The gradient descent method matches our lower bound for $d\geq \lceil 4+3/\beta\rceil$ and is worse than the trapping algorithms for $ d<2+1/\beta$. Therefore, the minimum dimension for gradient descent optimality is $\Theta(1/\
    
[^14]: 基于结构化说话人世界模型的可解释说话人确认

    Interpretable Speaker Verification via a Structured Speaker World Model

    [https://arxiv.org/abs/2612.39660](https://arxiv.org/abs/2612.39660)

    该论文提出一种结构化说话人世界模型，将冻结的自监督语音特征解耦为说话人、内容和环境三类可解释的潜在状态并显式建模其时间演化，同时通过受控配对目标和逐层分析发现WavLM浅层特征更适合说话人判别，从而实现可解释的说话人确认。

    

    说话人确认（SV）通常将一段话语压缩为一个判别性嵌入，这限制了对表示背后语音因素和时间结构的访问。我们转而通过一个结构化说话人世界模型来构建说话人确认任务，将冻结的自监督语音观测映射到面向说话人、内容和环境的潜在状态，并显式预测这些状态的时间演化。为了在不直接监督潜在语义的情况下促进各因子的选择性，我们引入了一种受控配对目标函数，在保持其他因子不变的情况下仅改变说话人、语言内容或声学条件之一。对WavLM-large的逐层分析首先揭示了说话人可判别性的显著差异：第2层的等错误率（EER）为4.04%，而最后一层为13.50%。事后探针分析显示出特别强的说话人分离能力：说话人状态达到了99.9%的说话人探针准确率，……

    arXiv:2612.39660v1 Announce Type: cross  Abstract: Speaker verification (SV) typically compresses an utterance into a discriminative embedding, providing limited access to the speech factors and temporal structure underlying the representation. We instead formulate SV through a structured speaker world model, where frozen self-supervised speech observations are mapped to speaker-, content-, and environment-oriented latent states whose temporal evolution is explicitly predicted. To promote factor selectivity without directly supervising latent semantics, we introduce a controlled-pair objective that varies speaker, linguistic content, or acoustic condition while holding the other factors fixed. A layer-wise analysis of WavLM-large first reveals substantial variation in speaker discriminability, with layer 2 yielding 4.04% EER compared with 13.50% at the final layer. Post-hoc probes show particularly strong speaker separation: the speaker state achieves 99.9% speaker-probe accuracy with 
    
[^15]: 看见帧背后：基于深度蒸馏与几何先验注意力、从稀疏带位姿视图进行的摊销式场景补全

    Seeing Behind the Frames: Amortized Scene Completion from Sparse Posed Views with Depth-Distilled, Geometry-Prior Attention

    [https://arxiv.org/abs/2612.39658](https://arxiv.org/abs/2612.39658)

    本文提出一种摊销式场景补全方法，仅凭少量带位姿的RGB帧即可判断任意3D点（包括未观测区域）是否为表面，其核心创新是通过从冻结LiDAR自编码器蒸馏深度并结合几何先验注意力，使不同视图的图像块能识别同一位置并相互交互，从而大幅提升稀疏视角下的场景补全精度。

    

    几张房间的照片只能展示其中一部分，然而人们却能轻松推测沙发后面是什么。近期的3D基础模型能够很好地重建场景中可见的部分，但它们的训练从不涉及看不见的其余部分。我们研究摊销式补全：给定k张带位姿的RGB帧，回答任意3D点是否为表面，包括没有任何帧看到的点。我们首先构建了一个仅使用相机位姿来融合各视图的小型编码器。经过预测未见视图的训练后，在视图稀少时，它比带位姿的原始特征更能准确定位物体，但其误差仍然很大，因为位姿本身并不能说明物体的远近。这促使我们提出主模型：从一个冻结的LiDAR自编码器中蒸馏深度，将每个图像块转化为带不确定性的3D点，并让不同视图的图像块在可能属于同一位置时相互注意。我们使用可以从给定帧中推断出来的问题进行训练，并配有一个能看到答案的教师。在留出的A……（原文截断）

    arXiv:2612.39658v1 Announce Type: cross  Abstract: A few photos of a room show only part of it, yet people readily guess what lies behind the sofa. Recent 3D foundation models rebuild the visible part of a scene well, but their training never asks about the rest. We study amortized completion: from k posed RGB frames, answer whether any 3D point is surface, including points no frame saw. We start with a small encoder that combines views using only their camera poses. Trained to predict unseen views, it locates objects better than raw features with poses when views are few, but its errors stay large, because a pose does not say how far away things are. This motivates our main model, which distils depth from a frozen LiDAR autoencoder, turns each patch into an uncertain 3D point, and lets patches of different views attend to each other when they may be the same place. We train it with questions that can be inferred from the given frames, and a teacher that sees the answers. On held-out A
    
[^16]: 无需校准集的校准：面向岭分类器的解析留一温度缩放方法

    Calibration Without a Calibration Set: Analytic Leave-One-Out Temperature Scaling for Ridge Classifiers

    [https://arxiv.org/abs/2612.39656](https://arxiv.org/abs/2612.39656)

    该论文提出了一种无需校准集的解析校准框架，通过从单次岭回归拟合中解析恢复精确的留一预测，并最小化留一负对数似然来联合优化正则化强度与温度缩放因子，从而高效地校准岭分类器的预测置信度。

    

    岭分类器通过在冻结的特征表示上进行正则化最小二乘来学习线性预测头，为将预训练模型适配至下游分类任务提供了一种解析方法。然而，即使分类准确率很高，直接对其类别得分应用softmax仍可能产生明显欠自信（underconfident）的预测。为解决这一问题，我们提出了一个无需单独校准集的解析校准框架。该框架通过解析地移除每个训练样本对其自身拟合得分的影响，从单次岭回归拟合中恢复出精确的留一（leave-one-out）预测。这些预测被用于通过最小化留一负对数似然，联合选择正则化强度和一个正的得分缩放因子（等价于逆温度）。其计算形式依赖于Cholesky分解与三角方程求解，从而避免了……（摘要原文在此处截断）

    arXiv:2612.39656v1 Announce Type: cross  Abstract: Ridge classifiers provide an analytic approach to adapting pretrained models to downstream classification tasks by learning a linear prediction head through regularized least squares on frozen feature representations. However, applying softmax directly to their class scores can produce substantially underconfident predictions, even when classification accuracy is high. To address this problem, we propose an analytic calibration framework that requires no separate calibration set. The framework recovers exact leave-one-out predictions from a single ridge fit by analytically removing each training sample's influence on its own fitted scores. These predictions are used to jointly select the regularization strength and a positive score scale, equivalent to inverse temperature, by minimizing the leave-one-out negative log-likelihood. The computational formulation relies on Cholesky factorization and triangular solves, avoiding both the cons
    
[^17]: SPAR：从结构化同伴一致性中学习视觉-语言模型风险

    SPAR: Learning VLM Risk from Structured Peer Agreement

    [https://arxiv.org/abs/2612.39637](https://arxiv.org/abs/2612.39637)

    SPAR将多个VLM同伴的分歧证据结构化分解为“焦点孤立性”与“同伴歧义性”，并结合百分位秩对齐的相对置信度，训练出一个可跨模型和数据集迁移的风险评分器，用于固定焦点选择性预测中判断是否接受焦点VLM的答案。

    

    视觉-语言模型（VLM）可能会自信地犯错，而且其置信度分数在不同架构和任务之间的迁移效果很差。我们研究了固定焦点选择性预测问题：由一组异构的对等模型（peers）帮助决定是接受还是放弃指定模型（即焦点VLM）给出的固定答案。常见的多VLM不确定性分数将这类证据压缩为一个标量的一致性度量，然而相同的平均分歧既可能出现在同伴之间彼此一致但共同反对焦点答案的情形，也可能出现在同伴之间彼此分歧的情形。我们提出了SPAR，一种基于结构化同伴一致性的固定焦点选择性预测风险估计器。它将焦点分歧分解为焦点孤立性和同伴歧义性，并将该分解与相对同伴置信度相结合。百分位秩对齐使连续特征在不同模型和数据集之间具有可比性，从而让同一个风险评分器无需修改即可应用于不同设置。跨……

    arXiv:2612.39637v1 Announce Type: cross  Abstract: Vision--language models can be confidently wrong, and their confidence scales transfer poorly across architectures and tasks. We study fixed-focal selective prediction, where heterogeneous peers help decide whether to accept or abstain on the fixed answer of a designated model (the focal VLM). Common multi-VLM uncertainty scores compress this evidence into scalar agreement, even though the same mean disagreement can arise when peers agree with one another but oppose the focal answer, or when they disagree among themselves. We introduce SPAR, a Structured Peer-Agreement-based Risk estimator for fixed-focal selective prediction. It decomposes focal disagreement into focal isolation and peer ambiguity, and combines this decomposition with relative peer confidence. Percentile-rank alignment makes continuous features comparable across models and datasets, allowing a single risk scorer to be applied unchanged across different settings. Acros
    
[^18]: 世界模型中动作引起变化的几何结构

    The Geometry of Action-Induced Change in World Models

    [https://arxiv.org/abs/2612.39633](https://arxiv.org/abs/2612.39633)

    该论文发现世界模型中动作引起的潜在状态变化在局部是低维的且其子空间随物理配置旋转，据此提出局部线性世界模型（L²WM），通过残差连接保留完整状态并将状态转移分解为低秩更新子空间与动作坐标混合器，从而实现候选动作的高效并行编码。

    

    用于视觉规划的世界模型（WM）必须保留丰富的状态信息以区分物理配置，同时又要高效地预测数千个候选动作的效果。我们证明这两个需求不必共享相同的维度。通过在四个视觉控制基准上进行反事实模拟器探针实验，我们发现即使状态是高维的，动作引起的即时潜在响应在局部也是低维的，并且主导响应子空间会随物理配置的变化而旋转。受这一几何结构的启发，我们提出了局部线性世界模型（L²WM），它通过残差连接保留完整的潜在状态，同时将每次状态转移分解为一个由历史条件化的低秩更新子空间和一个动作依赖的坐标混合器。这种分离使得候选动作能够并行编码，而无需丢弃循环状态更新。在四个基准测试中，L²WM 达到了 9（摘要原文在此处截断）

    arXiv:2612.39633v1 Announce Type: new  Abstract: World models (WMs) for visual planning must retain rich state information to distinguish physical configurations while predicting the effects of thousands of candidate actions efficiently. We show that these two requirements need not share the same dimensionality. Counterfactual simulator probes across four visual control benchmarks reveal that immediate action-induced latent responses are locally low-dimensional even when states are high-dimensional, and that the dominant response subspaces rotate across physical configurations. Motivated by this geometry, we introduce the Locally Linear WM (L$^2$WM), which preserves the full latent state through a residual connection while factoring each transition into a history-conditioned low-rank update subspace and an action-dependent coordinate mixer. This separation lets candidate actions be encoded in parallel without discarding recurrent state updates. Across four benchmarks, L$^2$WM reaches 9
    
[^19]: 在时间序列基础模型中寻找“时代精神”

    Finding the Zeitgeist in Time Series Foundation Models

    [https://arxiv.org/abs/2612.39630](https://arxiv.org/abs/2612.39630)

    该论文首次将稀疏自编码器应用于时间序列基础模型的可解释性研究，并提出Zeitgeist这一无监督方法，实现了对模型内部潜在特征的完全自动化表征与图谱化描述。

    

    时间序列基础模型在多样化的任务中展现出强大的零样本与迁移学习能力，但其内部表示仍然鲜为人知。尽管稀疏自编码器（SAE）已成为语言和视觉模型机械可解释性研究的强大工具，但其在时间序列基础模型中的有效性尚未得到验证。我们首次使用SAE对其内部表示进行了大规模探索，发现了与可解释时间模式相一致的稀疏特征。超越仅仅探测假设性概念的做法，SAE将不透明的模型内部转化为解耦的、通常具有单一语义的特征。为了组织其庞大的潜在空间，我们提出了Zeitgeist，一种用于完全自动化表征单个潜在特征的无监督方法。Zeitgeist能够构建一个描述激活几何结构、标注说明、频率、局部性以及位置亲和力的特征图谱，用于刻画……

    arXiv:2612.39630v1 Announce Type: new  Abstract: Time series foundation models (TSFMs) achieve strong zero-shot and transfer performance across diverse tasks, yet their internal representations remain poorly understood. Although sparse autoencoders (SAEs) have emerged as a powerful tool for mechanistic interpretability in language and vision models, this has not yet been established with TSFMs. We conduct the first large-scale exploration of their internal representations using SAEs, uncovering sparse features that align with interpretable temporal patterns. Moving beyond only probing for hypothesized concepts, SAEs cast opaque model internals into disentangled, often monosemantic features. To structure their large latent space, we establish Zeitgeist, an unsupervised method for fully automated characterization of individual latent features. Zeitgeist enables creating a characterizing atlas of activating geometries, captions, frequency, locality, and positional affinity, describing the
    
[^20]: 用于心电图分类的专家学习与聚合：无需预训练也能实现精准分类

    Expert Learning and Aggregation for ECG Classification: Accurate Without Pre-training

    [https://arxiv.org/abs/2612.39629](https://arxiv.org/abs/2612.39629)

    ELA-ECG提出了一种无需大规模预训练的两阶段心电图分类框架，通过定制化专家学习和密集/稀疏聚合策略整合多个专家模型，在PTB-XL和EchoNext数据集上以仅960万活跃参数达到了最先进的分类性能。

    

    深度学习极大地推动了自动心电图（ECG）分析的发展，近年来越来越多的方法开始利用大规模预训练。然而，大规模预训练通常需要大量的训练数据和计算资源。在这项工作中，我们提出了ELA-ECG，这是一个结合专家学习与聚合的两阶段框架，用于心电图分类，且无需依赖大规模预训练。在第一阶段，我们为基于xresnet1d的心电图模型开发了定制化的训练策略，以获得强大的心电图专用专家模型。在第二阶段，我们开发了一个专家聚合网络，采用密集和稀疏两种聚合策略来整合多个专家模型。在PTB-XL和EchoNext两个基准数据集（分别包含21,799条和82,543条心电图记录）上的大量实验证明了ELA-ECG的有效性。具有960万活跃参数的密集变体取得了最先进的性能（摘要原文在此处截断）。

    arXiv:2612.39629v1 Announce Type: cross  Abstract: Deep learning has substantially advanced automated electrocardiogram (ECG) analysis, with recent approaches increasingly leveraging large-scale pretraining. However, large-scale pretraining often requires substantial training data and computational resources. In this work, we propose ELA-ECG, a two-stage framework that combines expert learning and aggregation for ECG classification without relying on large-scale pretraining. In the first stage, we develop tailored training strategies for xresnet1d-based ECG models to obtain strong ECG-specific experts. In the second stage, we develop an expert aggregation network that integrates multiple experts using dense and sparse aggregation strategies. Extensive experiments on the PTB-XL and EchoNext benchmarks, comprising 21,799 and 82,543 ECG recordings, respectively, demonstrate the effectiveness of ELA-ECG. The dense variant, with 9.6 million active parameters, achieves state-of-the-art perfo
    
[^21]: 更低的精度，更少的遗忘：权重精度如何影响 LLM 微调过程中的技能保持

    Less Precision, Less Forgetting: How Weight Precision Shapes Skill Retention During LLM Fine-Tuning

    [https://arxiv.org/abs/2612.39602](https://arxiv.org/abs/2612.39602)

    本文发现微调过程中以较低精度（bfloat16 而非 float32）存储权重、梯度和优化器状态能够一致地显著减少灾难性遗忘，从而在不增加额外计算开销的情况下改善技能保持。

    

    微调可以让语言模型学会新技能，但往往以遗忘旧技能为代价。现有的减少遗忘的方法本身也有代价：低秩适配和较小的学习率可能限制学习能力，而自蒸馏微调（SDFT）据报告需要约 2.5 倍于监督微调（SFT）的 FLOPs 计算量。此外，先前的研究所报告的 SDFT 收益差异很大：在相同的模型和任务上，一项研究报告比 SFT 少 11.1 个点的遗忘，而另一项仅报告 0.63 个点。两项研究都使用了 bfloat16 计算。在本文中，我们表明，或许令人惊讶的是，微调期间用于存储权重、梯度和优化器状态的精度会显著影响遗忘程度。具体而言，即使在计算时使用相同的精度，以 bfloat16 而非 float32 来存储这些量，在我们所有的全量 SFT 配置中都一致地减少了遗忘。

    arXiv:2612.39602v1 Announce Type: cross  Abstract: Fine-tuning teaches a language model new skills, but often at the cost of forgetting old ones. Existing approaches to reduce forgetting also come at a cost: low-rank adaptation and small learning rates can limit learning, while self-distillation fine-tuning (SDFT) reportedly requires about 2.5 times the FLOPs of supervised fine-tuning (SFT). Moreover, prior studies report substantially different benefits of SDFT: on the same model and task, one reports 11.1 points less forgetting than SFT, while another reports only 0.63 points. Both studies use bfloat16 computation. In this paper, we show that, perhaps surprisingly, the precision used to store the weights, gradients, and optimizer states during fine-tuning can substantially affect forgetting. Specifically, even when using the same precision for computation, storing these quantities in bfloat16 instead of float32 consistently reduced forgetting across all the full SFT configurations we
    
[^22]: 恢复可识别的主特征向量：稀疏性、正则化自编码器与独立主成分分析（第一部分：线性视角）

    Recovering identifiable principal eigenvectors: sparsity, regularized autoencoders, and independent principal component analysis (part I: linear perspective)

    [https://arxiv.org/abs/2612.39595](https://arxiv.org/abs/2612.39595)

    论文指出当主成分方差相等（或近似相等）时线性PCA的特征向量不可识别，并提出放弃仅基于二阶统计量的限制、转而最大化统计独立性的独立主成分分析方法来恢复可识别的主特征向量，从而为理解稀疏自编码器等正则化自编码器提供了线性视角。

    

    主成分分析（PCA）与线性自编码器之间存在内在联系，且当自编码器被正则化时，这种联系并不会消失。本文提出了一种通过PCA来理解正则化自编码器（包括稀疏自编码器）的视角。这一工作始于对线性PCA何时无法被识别的理解。线性PCA通过依次最大化投影方差来恢复协方差矩阵的正交主特征向量，从而得到互不相关的成分。然而，当两个或多个成分具有相等（或近似相等）的方差时，其对应的特征向量在理论上和实践上都是不可识别的。这种可识别性失效源于线性PCA仅在二阶统计量上最大化统计独立性。放弃这一二阶限制，转而寻求能最大化统计独立性的正交主特征向量，可以提高可识别性，并由此……

    arXiv:2612.39595v1 Announce Type: cross  Abstract: Principal component analysis (PCA) is intrinsically connected to linear autoencoders. This connection does not disappear when autoencoders are regularized. In this manuscript, we present a view for understanding regularized autoencoders, including sparse autoencoders, through PCA. This begins with understanding when linear PCA fails to be identifiable. Linear PCA recovers orthonormal principal eigenvectors of the covariance matrix by successively maximizing projected variance, resulting in uncorrelated components. However, when two or more components have equal (or nearly equal) variances, their corresponding eigenvectors are theoretically (and practically) unidentifiable. This identifiability failure stems from linear PCA maximizing statistical independence only up to second order. Dropping this second-order restriction, to seek orthonormal principal eigenvectors that maximize statistical independence, improves identifiability and yie
    
[^23]: 正确的异步强化学习：先平衡节点比例，再限制数据陈旧度

    Asynchronous RL Done Right: Balance the Nodes Before Bounding Staleness

    [https://arxiv.org/abs/2612.39594](https://arxiv.org/abs/2612.39594)

    本文揭示异步强化学习中应优先平衡训练与生成节点的比例来控制陈旧度，而非依赖最大陈旧度上界——因为一旦轨迹生成不再是瓶颈，放宽陈旧度限制既无法提升吞吐量还会加剧陈旧度，过紧限制则会浪费已完成的轨迹。

    

    解耦式异步强化学习将训练和轨迹生成分配给专用的GPU节点组，以减少大语言模型后训练中的GPU空闲时间。然而，陈旧数据如何影响训练稳定性仍不清楚。先前的工作主要关注诸如最大权重陈旧度上界之类的约束，但陈旧度实际上取决于训练节点与生成节点的比例如何平衡训练器的消耗速度与轨迹生成的速度。我们通过稳态排队关系形式化了节点比例如何在“训练受限”与“生成受限”两种模式之间切换，并决定单步时间与陈旧度，并在59次推理强化学习实验（Qwen3-4B、Qwen3-30B-A3B）以及多轮智能体强化学习中验证了该分析。结果表明：一旦轨迹生成不再限制批次供给，在两种模式下放宽最大陈旧度上界都无法带来吞吐量提升，且在训练受限模式下反而会增加陈旧度；而过紧的上界设置则会丢弃已完成的轨迹。在推理强化学习中，平衡节点比例相较于单纯调（摘要在此处截断）

    arXiv:2612.39594v1 Announce Type: new  Abstract: Disaggregated asynchronous RL (Async RL) assigns training and rollout to dedicated GPU nodes to reduce GPU idle time in LLM post-training. How stale data affects stability remains unclear. Prior work focuses on upper bounds such as maximum weight staleness ($W_{\max}$), but staleness depends on how the train:rollout node ratio balances trainer consumption and rollout generation. We formalize how the node ratio shifts execution between train-bound and rollout-bound regimes and determines step time and staleness via a steady-state queueing relation, validating this analysis across 59 reasoning RL runs (Qwen3-4B, Qwen3-30B-A3B) and multi-turn agentic RL. Once rollout regeneration no longer limits batch supply, relaxing $W_{\max}$ yields no throughput gain in either regime and increases staleness in the train-bound regime, while overly tight $W_{\max}$ settings discard completed rollouts. In reasoning RL, balancing the node ratio over a trai
    
[^24]: 通过深层跨层注意力与编码器循环改进语音识别

    Improving Speech Recognition with Deep Cross-Layer Attention and Encoder Looping

    [https://arxiv.org/abs/2612.39586](https://arxiv.org/abs/2612.39586)

    提出深层跨层注意力（DCA）与编码器循环机制，让后面的编码器块可以访问早期块的细微声学特征并在预测不确定时重复编码块，从而在远场和噪声场景下提升多个开源语音识别模型的识别性能。

    

    在基于 Transformer 和 Conformer 的语音识别模型中，每个编码器块处理前一个编码器块的输出。当说话人远离麦克风或在嘈杂环境中说话时，细微的声学特征对语音识别非常重要。我们证明，这些帧级声学特征从最后一个编码器块平均而言比从第一个编码器块更难预测。为了解决这一问题，我们提出了深层跨层注意力（DCA），使后面的编码器块能够访问前面编码器块的语音特征。我们还引入了循环机制，在模型对其预测不确定时重复最后几个编码器块。我们将该方法应用于八个开放权重的语音识别模型：Whisper-v3-Turbo、Distil-Whisper-3.5、Parakeet-TDT-0.6B、Qwen3-ASR-0.6B、Cohere-Transcribe-2.0、Musci-Qwen-2B、TheStageAI 的 Whisper-Turbo 和 Oruk-Fourier-2B。我们在来自 Hugging Face 的十个公开测试集上对这些模型进行了评估。

    arXiv:2612.39586v1 Announce Type: cross  Abstract: In Transformer- and Conformer-based speech recognition models, each encoder block processes the output of the preceding block. When a speaker is far from the microphone, or speaking in a noisy environment, subtle acoustic features are important for recognizing the speech. We show that these frame-level acoustic features are, on average, harder to predict from the last encoder block than from the first. To address this, we propose Deep Cross-Layer Attention (DCA) to give later blocks access to speech features from earlier blocks. We also introduce Looping to repeat the last few encoder blocks when the model is uncertain about its predictions. We apply our method to eight open-weight speech recognition models: Whisper-v3-Turbo, Distil-Whisper-3.5, Parakeet-TDT-0.6B, Qwen3-ASR-0.6B, Cohere-Transcribe-2.0, Musci-Qwen-2B, TheStageAI's Whisper-Turbo and Oruk-Fourier-2B. We evaluate these models on ten public test sets from the Hugging Face O
    
[^25]: 融合异构可穿戴数据集用于跌倒检测：基于联邦移动群体学习的实证评估

    Integrating Heterogeneous Wearable Datasets for Fall Detection: An Empirical Evaluation with Federated Mobile Crowd Learning

    [https://arxiv.org/abs/2612.39575](https://arxiv.org/abs/2612.39575)

    本研究将联邦移动群体学习应用于跌倒检测，在四个异构可穿戴数据集上的实证评估表明，联邦平均在60轮训练后的AUROC接近集中式训练，但在固定阈值下某些数据集上的假阳性负担仍明显更高。

    

    60岁以上成年人的跌倒死亡率最高，及时向看护者发出警报可以缩短跌倒者无人照护的时间。然而，在汇总的加速度记录上训练跌倒检测器会引发隐私问题，因为这些记录会泄露人们日常活动的方式。本研究将跌倒检测作为联邦移动群体学习的一个应用案例，在这种范式下，手机和可穿戴设备保留本地记录，仅共享模型更新。研究者在四个开放数据集上，采用留出被试评估方法，并将阈值固定在单独的验证被试上，比较了联邦平均、FedProx和SCAFFOLD三种联邦学习方法与集中式训练以及四个用户专用检测器的性能。经过60轮训练后，联邦平均的ROC曲线下面积（AUROC）与集中式训练的差距在0.007以内，但在固定阈值下，其在某些数据集上的假阳性负担仍然更高，并且在训练15轮后假阳性负担最高可达集中式训练的二十倍。FedProx和SCAFFOLD的（摘要在此处截断）

    arXiv:2612.39575v1 Announce Type: new  Abstract: Adults over 60 have the highest death rates from falls, and prompt caregiver alerts can shorten the time a person remains unattended. Training detectors on pooled acceleration recordings raises privacy concerns, because the recordings reveal how people move through the day. This study examines fall detection as a case of Federated Mobile Crowd Learning (FMCL), in which phones and wearables keep their recordings and share only model updates. We compared federated averaging, FedProx and SCAFFOLD with centralised training and four user-specific detectors on four open datasets, using leave-subjects-out evaluation and thresholds fixed on separate validation subjects. After 60 rounds, federated averaging came within 0.007 of centralised training in area under the ROC curve (AUROC), yet its false-positive burden at the fixed threshold remained higher on some datasets, and after 15 rounds it was up to twenty times higher. FedProx and SCAFFOLD di
    
[^26]: 面向 Muon 及其变体的轨迹自适应停止规则

    Trajectory-Adaptive Stopping Rules for Muon and its Variants

    [https://arxiv.org/abs/2612.39558](https://arxiv.org/abs/2612.39558)

    本文为 Muon 及其变体提出了基于轨迹自适应置信序列的停止规则，使其无需直接观测平均梯度范数即可在规定精度得到认证时立即停止训练。

    

    我们研究 Muon 如何利用其优化轨迹上所揭示的信息来监测自身的进展并决定何时停止。对于光滑非凸目标函数，我们以平均梯度范数来衡量进展，而这一量是 Muon 无法直接观测到的。将每次运行视为一个序贯实验，我们为该平均值构建了轨迹自适应的置信序列，使得 Muon 能够在规定的精度得到认证时立即停止。我们允许更新方向是动量矩阵的任意固定可测函数，因此相关结果涵盖了带动量的 SGD、理想 Muon 以及具有固定 Newton-Schulz 迭代次数的 Muon。在条件亚高斯噪声或有界条件方差的假设下，这些理论保证允许使用可预测的步长和动量权重。在给定光滑性、初始次优性和梯度噪声的有效上界时，置信序列可以通过固定数量的额外标量以递推方式进行更新。

    arXiv:2612.39558v1 Announce Type: new  Abstract: We study how Muon can use the information revealed along its trajectory to monitor its progress and decide when to stop. For smooth nonconvex objectives, we measure progress by the average gradient norm, which Muon cannot observe directly. Viewing each run as a sequential experiment, we construct trajectory-adaptive confidence sequences for this average that allow Muon to stop as soon as a prescribed accuracy can be certified. We allow the update direction to be any fixed measurable function of the momentum matrix, so the results cover SGD with momentum, ideal Muon, and Muon with a fixed number of Newton-Schulz iterations. The guarantees permit predictable stepsizes and momentum weights under either conditionally sub-Gaussian noise or bounded conditional variance. Given valid bounds on smoothness, initial suboptimality, and gradient noise, the confidence sequences can be updated recursively with a fixed number of additional scalars, with
    
[^27]: OcMAE：用于生物地球化学预测的海洋掩码自编码器

    OcMAE: Ocean Masked Autoencoders for Biogeochemistry Prediction

    [https://arxiv.org/abs/2612.39547](https://arxiv.org/abs/2612.39547)

    OcMAE提出了一种自监督预训练框架，通过将连续卫星观测离散化以自然处理缺失值，并利用2003-2023年大规模卫星观测数据进行掩码自编码器预训练，从而显著改进海洋生物地球化学的下游预测任务。

    

    从稀疏标注数据中学习仍然是机器学习领域的核心挑战之一。虽然大规模预训练已经在计算机视觉和自然语言处理等领域推动了重大进展，但其在科学数据方面的潜力在很大程度上仍未被探索。我们提出了海洋掩码自编码器，这是一种自监督框架，它从2003年至2023年的大规模卫星观测数据中学习表示，以改进海洋生物地球化学的下游预测任务。OcMAE包含两个关键组件。首先，它将连续的卫星观测数据离散化为分箱，在促进表示学习的同时自然地处理缺失值。其次，它利用大规模卫星观测数据进行自监督预训练，使模型能够学习底层生物地球化学过程的有效表示。我们建立了掩码重建与示踪剂输运之间的联系……

    arXiv:2612.39547v1 Announce Type: cross  Abstract: Learning from sparse labeled data remains a central challenge in machine learning. While large-scale pretraining has driven major advances in domains such as computer vision and natural language processing, its potential for scientific data remains largely unexplored. We introduce Ocean Masked Autoencoders (OcMAE), a self-supervised framework that learns representations from large-scale satellite observations spanning 2003-2023 to improve downstream prediction tasks in ocean biogeochemistry. OcMAE incorporates two key components. First, it discretizes continuous satellite observations into bins, facilitating representation learning while naturally accommodating missing values. Second, it leverages large-scale satellite observations for self-supervised pretraining, enabling the model to learn informative representations of underlying biogeochemical processes. We establish a connection between masked reconstruction and the tracer transpo
    
[^28]: 从观测到的权衡到自动驾驶中的学习行为

    From Observed Trade-Offs to Learned Behavior in Autonomous Driving

    [https://arxiv.org/abs/2612.39539](https://arxiv.org/abs/2612.39539)

    该论文从真实自动驾驶轨迹数据中提取风险、效率与平顺性之间的行为权衡并构建经验帕累托前沿，进而训练强化学习智能体据此调节跟驰行为，在全部三个行为维度上均取得提升。

    

    混合交通中的自动驾驶车辆（AV）面临一个根本性的矛盾：风险、通行效率与平顺性在每一个时间步都在相互竞争，而正确的平衡取决于具体情境。大多数控制方法将这一矛盾压缩为由工程判断所塑造的单一标量目标。本文采取了不同的路径：我们从自然驾驶的自动驾驶车辆轨迹数据中提取行为权衡，将其形式化为一个经验帕累托前沿，并让强化学习智能体探索如何在其中进行导航。六个涵盖三个行为对齐维度的指标被重新构建为仅依靠运动学观测量即可实时计算的形式。随后，强化学习智能体学习在行为异构的自动驾驶车辆群体中调节跟驰行为，其引导并非来自预设目标，而是来自真实车辆已被证明可实现的行为。所得策略在所有三个维度上均有所提升，并减少了个体及同时发生的负面事件。

    arXiv:2612.39539v1 Announce Type: cross  Abstract: Autonomous vehicles (AVs) in mixed traffic face a fundamental tension: risk, flow, and smoothness compete at every timestep, and the right balance depends on context. Most control approaches collapse this tension into a single scalar objective shaped by engineering judgment. This paper takes a different path. We extract behavioral trade-offs from naturalistic AV trajectory data, formalize them as an empirical Pareto surface, and let a reinforcement learning agent discover how to navigate them. Six metrics spanning three behavioral alignment dimensions are reformulated for real-time computation from kinematic observables alone. A reinforcement learning agent then learns to modulate car-following behavior within a behaviorally heterogeneous AV population, guided not by prescribed targets but by what real vehicles have demonstrated is achievable. The resulting policy improved all three dimensions and reduced both individual and co-occurri
    
[^29]: 可证明的永不遗忘强化学习：持续强化学习中缓解灾难性遗忘的形式化保证

    Provably Unforgettable RL: Formal Guarantees for Mitigating Catastrophic Forgetting in Continual Reinforcement Learning

    [https://arxiv.org/abs/2612.39528](https://arxiv.org/abs/2612.39528)

    提出PURL方法，这是首个在持续强化学习中无需访问旧任务数据、即可为单个共享策略的灾难性遗忘缓解提供形式化保证并认证策略保留性能的方法。

    

    在持续强化学习（CRL）中，降低智能体丢失其先前习得技能的风险通常十分重要，这一问题通常被称为灾难性遗忘。大多数现有方法尝试通过基于正则化、经验回放或策略架构的启发式方法来解决该问题。与之不同，我们提出了一种在训练单个共享策略且无法访问旧任务数据的情况下，为缓解灾难性遗忘提供形式化保证的方法。我们提出了可证明永不遗忘强化学习，据我们所知，这是首个在适应新任务的同时能够认证强化学习策略保留性能的CRL方法。我们的方法将策略认证、模型不确定性与局部不变域框架结合在一起。与最先进的方法相比，PURL在取得具有竞争力的最终平均性能的同时，展现出最低的平均遗忘，此外还具有形式化的上界……

    arXiv:2612.39528v1 Announce Type: cross  Abstract: In continual reinforcement learning (CRL), it is often important to reduce the risk of losing the agent's previously acquired skills, commonly known as catastrophic forgetting. Most existing methods attempt to solve this problem with heuristics based on regularisation, replay or policy architecture. Instead, we propose a method which provides formal guarantees for catastrophic forgetting mitigation when training one shared policy without access to old-task data. We introduce Provably Unforgettable Reinforcement Learning (PURL), the first, to our knowledge, CRL approach that certifies the retained performance of RL policies while adapting to new tasks. Our method bridges together policy certification, model uncertainty and locally invariant domain framework. When compared to state-of-the-art methods, PURL achieves a competitive final average performance while exhibiting the lowest average forgetting, in addition to having a formal upper
    
[^30]: 通过eta乘积机器学习全纯模形式

    Machine learning holomorphic modular forms via eta products

    [https://arxiv.org/abs/2612.39526](https://arxiv.org/abs/2612.39526)

    本文证明在模性假设下，经适当数据集训练的Transformer模型能够从有限的傅里叶系数中可靠地重构并预测全纯模形式的eta乘积及其和。

    

    我们研究了机器能否从有限的顺序傅里叶系数集合中学习重构全纯模形式这一问题。在模性假设下，我们展示了在合适的数据集上训练的Transformer架构能够可靠地再现和预测eta乘积以及eta乘积之和。我们讨论了这些方法的应用与扩展。我们还解释了经典的论证与算法，说明在简单情形下如何精确实现这一点，尽管这种方法的适用范围很快就会被机器学习方法所超越。

    arXiv:2612.39526v1 Announce Type: cross  Abstract: We address the question of whether machines can learn to reconstruct holomorphic modular forms from a finite set of sequential Fourier coefficients. Under the assumption of modularity, we show that a transformer architecture that we trained on a suitable dataset can reliably reproduce and predict eta products and sums of eta products. We discuss applications and extensions of our methods. We also provide explanations of classical arguments and algorithms for how one can do this exactly in simple cases, although the applicability of this method is soon overtaken by ML methods.
    
[^31]: 基于全深度变分的变分成像：一种面向逆问题的基础正则化器

    Variational Imaging with Total Deep Variation: A Foundational Regularizer for Inverse Problems

    [https://arxiv.org/abs/2612.39524](https://arxiv.org/abs/2612.39524)

    该论文将全深度变分扩展为噪声条件化的平滑能量模型，仅通过去噪训练即可作为通用基础正则化器应用于任意逆问题，在MRI、CT等任务上以极少参数量明显超越即插即用和端到端模型。

    

    近年来的重建基础模型（如RAM）能够用一个前馈网络解决多种逆问题，但其优化目标是隐式的且与训练算子绑定。显式学习正则化器可适用于任何前向模型，但性能一直落后。我们通过将全深度变分（TDV）扩展为噪声条件化的平滑能量模型，并仅使用双层优化方案在去噪任务上训练，从而缩小了这一差距。它可以通过插入相应的数据项并拟合两个标量超参数（即噪声水平 $\sigma$ 和正则化强度 $\lambda$）来应用于任何逆问题。仅用100万到200万的参数量，它在图像修复任务上就具有竞争力，并在MRI、CT和非线性问题上明显优于近期的即插即用和端到端模型。此外，使用基于SURE的损失在有噪测量上进行微调可进一步提升性能。

    arXiv:2612.39524v1 Announce Type: cross  Abstract: Recent reconstruction foundation models such as RAM solve many inverse problems with one feed-forward network, but their objective is implicit and tied to the training operators. Explicit learned regularizers work with any forward model but have lagged behind in performance. We close this gap by extending total deep variation (TDV) to a noise-conditioned smooth energy model and train it on denoising alone with a bilevel scheme. It can be applied to any inverse problem by plugging in the corresponding data term and fitting two scalar hyperparameters, namely the noise level $\sigma$ and the regularization strength $\lambda$. With just 1-2M parameters, it is competitive on image restoration tasks, and clearly outperforms recent plug-and-play and end-to-end models on MRI, CT and non-linear problems. Moreover, fine-tuning on noisy measurements with a SURE-based loss improves performance further.
    
[^32]: 基于泊松化行列式平均的分布式自然策略梯度

    Distributed Natural Policy Gradients with Poissonized Determinantal Averaging

    [https://arxiv.org/abs/2612.39511](https://arxiv.org/abs/2612.39511)

    该论文提出泊松化行列式平均（PDA）方法，使每个工作节点仅需通信一个参数大小的方向和一个标量，即可实现分布式自然策略梯度估计，并能达到与池化批次相同的统计精度。

    

    自然策略梯度（NPG）可以通过Woodbury恒等式利用经验Fisher矩阵的低秩结构，将参数空间的求解替换为样本空间的线性系统。虽然这种形式在计算上很有吸引力，但对于B个样本和d个参数，它需要O(Bd)的内存开销。数据并行可以降低这一成本，但由于Fisher矩阵求逆和Fisher-梯度耦合带来的有限样本偏差，简单地平均本地经验NPG方向无法恢复池化批次估计量。我们提出了泊松化行列式平均，该方法通过泊松化本地采样和在样本空间中计算的行列式权重，将行列式平均扩展到在策略NPG中。PDA每个工作节点仅需通信一个参数大小的方向和一个标量。我们证明，对于任意固定数量的工作节点N，随着期望本地批次大小B的增长，PDA能够匹配池化泊松化NPG完整的1/(NB)领先阶偏差项。

    arXiv:2612.39511v1 Announce Type: new  Abstract: Natural Policy Gradients (NPG) can exploit the low-rank structure of the empirical Fisher via the Woodbury identity, replacing a parameter-space solve with a sample-space system. While computationally attractive, this formulation incurs $O(Bd)$ memory for $B$ samples and $d$ parameters. Data parallelism can reduce this cost, but naively averaging local empirical NPG directions does not recover the pooled-batch estimator due to finite-sample bias from Fisher inversion and Fisher-gradient coupling. We propose Poissonized Determinantal Averaging (PDA), which extends determinantal averaging to on-policy NPG through Poissonized local sampling and determinant weights computed in sample space. PDA communicates only one parameter-sized direction and one scalar per worker. We show that, for any fixed number of workers $N$, PDA matches the full $1/(NB)$ leading-order bias term of pooled Poissonized NPG as the expected local batch size $B$ grows, l
    
[^33]: S1bylSense：以系统1作为计算投资者的递归验证器改进

    S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor

    [https://arxiv.org/abs/2612.39510](https://arxiv.org/abs/2612.39510)

    该论文提出S1bylSense框架，将验证器基础化形式化为计算投资问题，理论上证明概率校准和分辨率（而非决策准确率）决定预期回报，并将单次推理的系统1模型用作经过校准的“计算投资者”，智能分配系统2的沙盒探索与验证器修订算力，从而实现无需真值标注的验证器递归自我改进。

    

    验证器对于通过强化学习、测试时扩展、数据合成和评估来规模化自主智能体至关重要，然而在开放式环境中手动编写验证器无法扩展。在没有真值标注的情况下生成验证器带来两个相互耦合的挑战：为所提出的验证器提供可靠性基础，以及扩大覆盖范围以捕获隐藏的失败模式。我们将验证器的基础化形式化为一个计算投资问题，并从理论上证明，决定预期投资回报的是概率校准和分辨率，而非独立的决策准确率。这启发我们部署一个单次推理的系统1（S1）决策模型，它不是作为系统2（S2）推理模型的替代品，而是作为一个经过校准的计算投资者来支配S2的基础化过程。我们在S1bylSense中实例化了这一范式，其中S1在不确定的提案上投资S2的沙盒探索和验证器修订，而对已经可靠的验证器保留计算资源……（原文摘要在此处截断）

    arXiv:2612.39510v1 Announce Type: new  Abstract: Verifiers are essential for scaling autonomous agents through reinforcement learning, test-time scaling, data synthesis, and evaluation, yet manually authoring them across open-ended environments does not scale. Generating verifiers without ground truth poses two coupled challenges: grounding proposed verifiers for soundness and expanding coverage to catch hidden failure modes. We formulate verifier grounding as a compute-investment problem and show theoretically that probability calibration and resolution, rather than standalone decision accuracy, govern expected investment return. This motivates deploying a single-pass System 1 (S1) decision model not as a substitute for a System 2 (S2) reasoning model, but as a calibrated compute investor governing S2 grounding. We instantiate this paradigm in S1bylSense, where S1 invests S2 sandbox exploration and verifier revision in uncertain proposals while withholding compute on already sound ver
    
[^34]: 古德哈特海市蜃楼：前沿基准如何扭曲排名并夸大优化收益

    The Goodhart mirage: how frontier benchmarks distort rankings and inflate optimization gains

    [https://arxiv.org/abs/2612.39507](https://arxiv.org/abs/2612.39507)

    该论文通过约5万次rollout的Oracle审计发现，官方基准验证器存在严重误判（召回率仅69%、精确率80%，20个基准中仅5个达标），并揭示排行榜排名取决于各模型召回率与精确率比值的差异而非平均错误率，从而解释了基准如何扭曲排名并夸大优化收益。

    

    前沿智能体排行榜和优化流程假设官方基准验证器能够准确衡量任务成功与否。我们在20个前沿智能体基准和17个前沿模型上进行了约50,000次rollout测试，引入了一个参考Oracle（结合人工专家审核的智能体验证机制，准确率约94%）来审计官方评分结果。研究发现：官方评分拒绝了31%的有效解（召回率仅69%），同时20%被接受的解实际上是无效的（精确率80%），且20个基准中仅有5个同时满足精确率（80%）、召回率（80%）和成对排名保真度（0.50）的阈值。我们的核心发现是：排名与优化在不同验证器误差下的失效机制并不相同。在静态评估中，排行榜顺序并非取决于平均错误率，而是取决于各模型的召回率与精确率之比在模型间的差异：高精确率的基准仍可能颠倒排名，而噪声较大的基准反而可能保持原有顺序。

    arXiv:2612.39507v1 Announce Type: new  Abstract: Frontier agent leaderboards and optimization pipelines assume that official benchmark verifiers accurately measure task success. We test this assumption across 20 frontier agent benchmarks and 17 frontier models over ~50,000 rollouts, introducing a reference Oracle (agentic verification with human-in-the-loop expert review, ~94% accuracy) to audit official grades. Official grading rejects 31% of valid solutions (69% Recall) while 20% of accepted solutions are invalid (80% Precision), and only 5 of 20 benchmarks meet our thresholds for Precision (80%), Recall (80%), and pairwise rank fidelity (0.50). Our central finding is that ranking and optimization fail under different verifier errors. In static evaluation, leaderboard order depends not on average error rates, but on how each model's Recall-to-Precision ratio varies across models: high-Precision benchmarks can still reverse rankings, while noisy ones can preserve order. Across the 20 
    
[^35]: 基于逐模态子空间修正的可更新稀疏张量对张量回归

    Renewable sparse tensor-on-tensor regression with modewise subspace correction

    [https://arxiv.org/abs/2612.39497](https://arxiv.org/abs/2612.39497)

    该论文提出MRT-SC方法，通过逐模态子空间修正构建半正定Gram替代矩阵，避免历史Gram矩阵的二次存储成本，实现流式数据下稀疏张量对张量回归的高效可更新估计，并给出分离各类误差来源的有限样本理论保证。

    

    低秩张量回归降低了系数复杂度，但历史Gram矩阵的二次方存储成本问题仍未得到解决。我们提出了一种带有子空间修正的逐模态可更新张量回归方法（MRT-SC），用于处理流式数据下的稀疏张量对张量回归。该方法将可加的逐模态二阶矩与固定多重线性子空间上的经验Gram作用相结合，得到一个半正定的Gram替代矩阵，该替代矩阵在保留方向上保持损失和梯度不变，在奇异设计下保持值域兼容性，并支持无矩阵计算。估计精度取决于Gram压缩与系数结构之间的相互作用方式，而不仅仅取决于全局逼近精度。有限样本的估计与预测界将采样变异性、方向性压缩误差、正则化偏差和优化误差分离开来。在可分离性或系数-子空间对齐条件以及适当的正则条件下（摘要在此处被截断）。

    arXiv:2612.39497v1 Announce Type: cross  Abstract: Low-rank tensor regression reduces coefficient complexity but leaves the quadratic storage cost of historical Gram matrices unresolved. We propose modewise renewable tensor regression with subspace correction (MRT-SC) for sparse tensor-on-tensor regression with streaming data. Combining additive modewise second moments with empirical Gram actions on a fixed multilinear subspace yields a positive semidefinite Gram surrogate that preserves the loss and gradient along retained directions, maintains range compatibility under singular designs and enables matrix-free computation. Estimation accuracy depends on how Gram compression interacts with coefficient structure rather than on global approximation accuracy alone. Finite-sample estimation and prediction bounds separate sampling variability, directional compression error, regularization bias and optimization error. Under separability or coefficient--subspace alignment and suitable regular
    
[^36]: 学习动态揭示对抗距离与成员风险

    Learning Dynamics Reveal Adversarial Distance and Membership Risk

    [https://arxiv.org/abs/2612.39494](https://arxiv.org/abs/2612.39494)

    该论文提出利用训练过程中可近乎零开销收集的累积样本损失（CSL）和累积样本梯度（CSG），在理论上建立它们与对抗距离和成员推断风险之间的联系，从而无需迭代攻击或重复训练即可高效评估样本的对抗鲁棒性与隐私泄露风险。

    

    深度神经网络对单个训练样本的记忆程度各不相同，这对对抗鲁棒性和隐私均有重要影响。然而，样本级的对抗距离和成员脆弱性在大规模测量时成本高昂，因为它们通常需要迭代攻击、辅助模型或反复重新训练。我们证明这两个量都编码在学习轨迹本身之中。我们研究了累积样本损失（CSL）和累积样本梯度（CSG），它们概括了样本的损失和输入梯度在训练过程中的演变情况，并且可以在几乎不增加开销的情况下收集。在理论上，我们首先建立了CSL与CSG之间的直接关系。随后，我们基于样本损失和输入梯度统计量推导出对抗距离的双侧边界，并将这些结果扩展至轨迹级别的量。在稳定性、泛化能力和模型偏差假设下，我们得到了记忆与成员风险之间的形式化联系。

    arXiv:2612.39494v1 Announce Type: new  Abstract: Deep neural networks memorize individual training samples to different degrees, with consequences for both adversarial robustness and privacy. Yet sample-level adversarial distance and membership vulnerability are expensive to measure at scale because they typically require iterative attacks, auxiliary models, or repeated retraining. We show that both quantities are encoded in the learning trajectory itself. We study Cumulative Sample Loss (CSL) and Cumulative Sample Gradient (CSG), which summarize how a sample's loss and input gradient evolve during training and can be collected with negligible overhead. Theoretically, we first establish a direct relation between CSL and CSG. We then derive two-sided bounds on adversarial distance from sample loss and input-gradient statistics and extend these results to trajectory-level quantities. Under stability, generalization, and model-bias assumptions, we yield a formal connection between memoriz
    
[^37]: 超越标注者一致性：用于太阳暗条分割的校准式三家族集成与裁剪细化方法

    Beyond Annotator Agreement: A Calibrated Three-Family Ensemble with Crop Refinement for Solar Filaments

    [https://arxiv.org/abs/2612.39455](https://arxiv.org/abs/2612.39455)

    该论文提出由三个编码器家族网络集成并结合裁剪细化与无标签支柱生长的校准式后处理方法，在太阳暗条分割任务上取得0.4668的折外PQ，超越了标注者之间仅0.34的一致性水平。

    

    本报告描述了2026年太阳暗条分割挑战赛（IEEE BigData Cup竞赛，任务是在GONG H-α观测数据中自动分割太阳暗条）的第三名解决方案。在训练标签上，一位标注者与另一位标注者相比的Panoptic Quality（PQ）仅为0.34。后处理在汇集的折外预测图上进行校准，除了一处由排行榜探测确定的裁剪外，每项改动均与相应的对照组进行比较。在final变体中，来自三个编码器家族的四个网络（ResNet34、MiT-B2和HRNet-W32，其中HRNet-W32还以两倍输入分辨率运行）生成概率图。随后由裁剪细化器对每个候选提议进行重新绘制与评分，并直接从观测数据中以无标签方式生长出暗条支柱。该变体在1154条标注记录上取得0.4668的折外PQ，在公开排行榜上取得0.40。发布的四个变体在每次观测耗时1.2至10.8秒的条件下，PQ范围介于0.4508至0.4668之间。

    arXiv:2612.39455v1 Announce Type: cross  Abstract: This report describes the third-place solution to the Solar Filament Segmentation Challenge 2026, an IEEE BigData Cup competition on automatic segmentation of solar filaments in GONG H-alpha observations. On the training labels, one annotator scored against another reaches a Panoptic Quality (PQ) of only 0.34. Post-processing is calibrated on pooled out-of-fold maps, apart from one cut set by leaderboard probes, and each change is compared against a matching control. In the $\texttt{final}$ variant, four networks from three encoder families (ResNet34, MiT-B2 and HRNet-W32, the last also at twice the input resolution) produce a probability map. A crop refiner then redraws and scores every proposal, and barbs are grown from the observation without labels. The variant reaches an out-of-fold PQ of 0.4668 over 1154 annotation records and 0.40 on the public leaderboard. Four released variants span 0.4508 to 0.4668 PQ at 1.2 to 10.8s per obse
    
[^38]: 双层Kolmogorov-Arnold网络的小批量随机梯度下降学习理论

    Learning Theory of Mini-Batch SGD for Two-Layer Kolmogorov-Arnold Networks

    [https://arxiv.org/abs/2612.39443](https://arxiv.org/abs/2612.39443)

    本文为双层Kolmogorov-Arnold网络的小批量SGD建立了统一学习理论，覆盖所有批量大小（含标准SGD和全批量GD作为特例），并给出了高概率优化误差界 $\widetilde{\mathcal O}(1/(\gamma^2\eta T))$ 与总体风险界 $\widetilde{\mathcal O}(1/(\gamma^2n))$。

    

    本文针对双层Kolmogorov-Arnold网络的小批量随机梯度下降，建立了一套统一的学习理论，涵盖所有批量大小的范围，其中包括标准随机梯度下降和全批量梯度下降作为特例。我们为优化误差和总体风险建立了一般性的参考点界。该分析结合了对随机梯度波动的精细控制（以确保轨迹局部化）与针对总体风险的局部化平均论证稳定性。在神经正切核可分且间隔为γ的条件下，我们得到了高概率的优化误差界，其阶为 $\widetilde{\mathcal O}(1/(\gamma^2\eta T))$，其中η为步长，T为迭代次数；当 $\eta T\gtrsim n$ 时，我们得到了阶为 $\widetilde{\mathcal O}(1/(\gamma^2n))$ 的总体风险界，其中n为样本量。上述两种保证对所有批量大小均成立。

    arXiv:2612.39443v1 Announce Type: new  Abstract: In this paper, we develop a unified learning theory for mini-batch stochastic gradient descent with two-layer Kolmogorov-Arnold Networks, covering the entire range of batch sizes, including standard stochastic gradient descent and full-batch gradient descent as special cases. We establish general reference-point bounds for both optimization and population risk. The analysis combines refined control of stochastic gradient fluctuations, which ensures trajectory localization, with localized on-average argument stability for the population risk. Under neural tangent kernel separability with margin $\gamma$, we obtain a high-probability optimization bound of order $\widetilde{\mathcal O}(1/(\gamma^2\eta T))$, where $\eta$ is the step size and $T$ is the number of iterations, and a population risk bound of order $\widetilde{\mathcal O}(1/(\gamma^2n))$ when $\eta T\gtrsim n$, where $n$ is the sample size. Both guarantees hold for every batch si
    
[^39]: 基于有限差分的数值信息神经网络求解热传导方程

    Finite Difference Based Numerics-Informed Neural Networks for the Heat Equation

    [https://arxiv.org/abs/2612.39432](https://arxiv.org/abs/2612.39432)

    本文提出一种以pocket U-Net架构最小化向后欧拉有限差分残差的数值信息神经网络方法来求解热传导方程，证明了在时间步长与网格尺寸上最优的误差界，并可通过仅在精选时间步上训练来降低计算成本而不损失最终精度。

    

    本文分析了一种在笛卡尔网格上求解时间相关椭圆方程的神经网络方法。所提出的方法利用了pocket U-Net架构，以及一个最小化向后欧拉有限差分法残差的目标函数。在优化器误差得到控制的前提下，推导出了在时间步长和网格尺寸方面均达到最优的误差界。数值结果在各种网格尺寸、适当的时间步长以及两种优化器下均证实了这一最优收敛率。如果网络的训练仅在精心挑选的部分时间步上进行，则神经网络方法的总体计算成本可以降低，同时在最终时刻不会产生精度损失。

    arXiv:2612.39432v1 Announce Type: cross  Abstract: A neural network method is analyzed for solving the time-dependent elliptic equations on Cartesian grids. The proposed method utilizes a pocket U-Net architecture and an objective function that minimizes the residual of the backward Euler finite difference method. Error bounds are derived that are optimal in the time step and mesh size if the optimizer error is controlled. Numerical results confirm the optimal rates for various grid sizes, appropriate time step sizes and two optimizers. If training of the network occurs at a fraction of carefully selected time steps, the overall computational cost of the neural network method is reduced with no accuracy loss at the final time.
    
[^40]: 即插即用后验：从点估计到结构化且可解释的不确定性

    Plug-in Posteriors: From Point Estimates to Structured and Interpretable Uncertainty

    [https://arxiv.org/abs/2612.39430](https://arxiv.org/abs/2612.39430)

    提出了一种轻量级的“即插即用后验”后处理方法，可为任何成像逆问题重建方法附加结构化、可解释的不确定性量化，其闭式解析形式无需真值即可视觉化描述重建误差结构，且后验均值通常显著提升基线重建精度。

    

    来自成像逆问题求解器的重建结果通常缺乏可用的不确定性信息。在这项工作中，我们提出了即插即用后验，这是一种轻量级的后处理方法，可添加到任何基线重建方法中，以提供精确结构化且可解释的不确定性量化。我们的方法定义了一个局部先验分布，它围绕现有的重建结果构建，并赋予其一个学习得到的、具有数据几何感知能力的高斯分布，该高斯分布经过训练可直接捕捉数据分布的局部二阶几何结构。将其条件化于观测数据，即可得到闭式解形式的即插即用后验——这是一种解析且可解释的近似，具有足够的表达能力，能够在无需真值的情况下以可视化方式描述重建误差的结构。在大多数情况下，后验均值在准确性方面优于基线重建，且往往有显著的提升。

    arXiv:2612.39430v1 Announce Type: cross  Abstract: Reconstructions from imaging inverse-problem solvers typically come with little or no usable notion of uncertainty. In this work we propose plug-in posteriors, a lightweight postprocessing method that can be added to any baseline reconstruction method to provide accurately structured and interpretable uncertainty quantification. Our method defines a local prior distribution, that is specified around an existing reconstruction and endows it with a learned, data-geometry-aware Gaussian trained to directly capture the local, second-order geometry of the data distribution. Conditioning this on the observations gives the plug-in posterior in closed form, an analytic and interpretable approximation with sufficient expressivity to visually describe the structure of the reconstruction error without requiring ground truth. The posterior mean improves on the baseline reconstruction in terms of accuracy in most cases, often by significant margins
    
[^41]: 大语言模型与车辆路径求解器的协同进化：一种LLM进化的混合遗传搜索

    Co-Evolving Large Language Model with Vehicle Routing Solver: An LLM-Evolved Hybrid Genetic Search

    [https://arxiv.org/abs/2612.39417](https://arxiv.org/abs/2612.39417)

    该论文提出EvoHGS框架，通过让大语言模型与进化搜索协同进化，自动生成并改进启发式算子，从而在整个车辆路径问题家族上自动提升混合遗传搜索的性能。

    

    车辆路径问题是组合优化问题中的一个基础类别，旨在运营约束条件下为车辆寻找高质量路线。尽管运筹学领域对此已研究数十年，但由于其NP难度，VRP在计算上依然极具挑战性，而不同变体中出现的多样化约束结构又进一步增加了求解难度。混合遗传搜索（HGS）已成为许多VRP变体的最先进元启发式框架。然而，其性能仍然严重依赖人工设计的搜索算子和经验性的参数调优，这限制了其自动适应复杂多样问题设置的能力。为解决这一局限性，我们提出了EvoHGS，一个由大语言模型（LLM）引导的进化框架，能够在整个VRP家族中自动改进HGS。EvoHGS将基于LLM的启发式生成与进化搜索相结合……

    arXiv:2612.39417v1 Announce Type: cross  Abstract: Vehicle Routing Problems (VRPs) are a fundamental class of combinatorial optimization problems aimed to find high-quality routes for vehicles under operational constraints. Despite decades of study in operations research, VRPs remain computationally challenging due to their NP-hardness, with additional difficulty introduced by the diverse constraint structures that arise across different variants. Hybrid Genetic Search (HGS) has emerged as a state-of-the-art metaheuristic framework for many VRP variants. However, its performance still depends heavily on manually designed search operators and empirical parameter tuning, limiting its ability to adapt automatically to complex and diverse problem settings. To address the limitation, we propose EvoHGS, a large language model (LLM)-guided evolutionary framework that automatically improves HGS across the VRP family. EvoHGS integrates LLM-based heuristic generation with evolutionary search, al
    
[^42]: 面向药物发现的多参数持续拓扑拉普拉斯方法

    Multiparameter Persistent Topological Laplacians for Drug Discovery

    [https://arxiv.org/abs/2612.39413](https://arxiv.org/abs/2612.39413)

    提出了多参数持续拓扑拉普拉斯（MPTL）框架，通过多参数过滤整合互补分子属性构建分子指纹，结合调和与非调和谱信息用于蛋白质-配体结合亲和力预测和分子分类任务。

    

    药物发现受益于将分子结构与靶点结合、生物活性以及安全性相关属性相联系的计算方法，以支持化合物筛选与优先级排序。拓扑方法在这些任务中已展现出实用价值。然而，许多现有方法依赖于单参数过滤，这种方法要对数据施加单一排序，从而限制了对互补分子属性的联合探索。我们开发了一个多参数持续拓扑拉普拉斯（MPTL）框架，通过多参数过滤整合互补属性来构建分子指纹。这些指纹将调和信息与非调和谱摘要相结合，并可与常规机器学习模型配对使用。我们在基于CASF-2007、CASF-2013和CASF-2016的蛋白质-配体结合亲和力预测任务以及与药物发现相关的分子分类任务上对MPTL进行了评估。

    arXiv:2612.39413v1 Announce Type: new  Abstract: Drug discovery benefits from computational methods that connect molecular structure with target binding, biological activity, and safety-related properties to support compound screening and prioritization. Topological methods have demonstrated utility for these tasks. However, many existing approaches rely on single-parameter filtrations, which impose a single ordering on the data and can limit the joint exploration of complementary molecular attributes. We develop a multiparameter persistent topological Laplacian (MPTL) framework that integrates complementary attributes through a multiparameter filtration to construct molecular fingerprints. These fingerprints combine harmonic information with non-harmonic spectral summaries and can be paired with conventional machine learning models. We evaluate MPTL on protein--ligand binding-affinity prediction using CASF-2007, CASF-2013, and CASF-2016 and on molecular classification tasks relevant t
    
[^43]: IFICON：基于分级脉冲计数神经元的脉冲驱动上下文算子学习

    IFICON: Spike-driven in-context operator learning with graded spike-count neurons

    [https://arxiv.org/abs/2612.39403](https://arxiv.org/abs/2612.39403)

    提出了首个脉冲驱动的上下文算子网络IFICON，通过分级IF神经元传递整数脉冲计数、无除法线性注意力以及折叠进阈值的归一化，在19类微分方程问题上仅用五个示例即达到0.065的平均相对误差，能耗比同等规模稠密网络低约五倍。

    

    上下文算子网络（ICON）利用单个Transformer从少量输入-输出示例中推断每个算子，从而学习一族微分方程解算子，且无需更新权重。这非常适合脉冲（神经形态）硬件——因为在这些硬件上进行片上训练很困难——但现有的脉冲算子学习器一次只能学习一个算子。我们提出了IFICON，一种脉冲驱动的上下文算子网络：每个骨干突触仅接收来自分级积分-发放（IF）神经元的整数脉冲计数；注意力采用带脉冲位置细胞（place-cell）核的无除法线性注意力；归一化则被折叠进神经元的阈值中。在ICON的19类问题上，IFICON（480万参数）仅用五个示例就达到了0.065的平均相对误差（三个训练随机种子下为0.068±0.002）。在按float32价格计算的45纳米计算能耗估计中，采用二值时钟的IFICON每次提示仅需2.7毫焦，比同等规模的稠密网络低五倍（原文摘要在此处被截断）。

    arXiv:2612.39403v1 Announce Type: cross  Abstract: In-context operator networks (ICON) learn a family of differential-equation solution operators with one transformer that infers each operator from a few input-output examples, without weight updates. This suits spiking hardware, where on-chip training is hard, but existing spiking operator learners learn one operator at a time. We present IFICON, a spike-driven in-context operator network: every backbone synapse receives only integer spike counts from graded integrate-and-fire (IF) neurons, attention is division-free linear attention with a spiking place-cell kernel, and normalisation folds into the neurons' thresholds. On ICON's 19 problem types, IFICON (4.8M parameters) reaches a mean relative error of 0.065 with five demos (0.068 plus or minus 0.002 over three training seeds). In a 45 nm compute-energy estimate at float32 prices, IFICON needs 2.7 mJ per prompt with the binary clock, five times less than a dense network of the same s
    
[^44]: 神经网络场理论的学习

    Learning of neural network field theory

    [https://arxiv.org/abs/2612.39401](https://arxiv.org/abs/2612.39401)

    本文以单个量子谐振子的两点函数为例系统研究了神经网络场理论（NNFT）中权重分布的学习方法，发现多层网络中使用方波激活函数能够实现两点函数的精确学习。

    

    神经网络场理论（NNFT）是一个将欧几里得量子场的组态与随机神经网络的输出相对应的框架。为了在计算机上数值实现NNFT，关键在于找到合适的权重分布以再现给定的场理论，并研究神经网络的有限宽度标度行为。在本文中，我们以单个量子谐振子的两点函数这一最典型的例子为对象，明确研究了NNFT的学习问题。我们首先分析了网络参数分布应当具备的解析性质。随后，我们对多种网络架构下的权重分布进行了机器学习，以探究这些分布可以有多大程度的任意性，并找出数值性能上高效的网络。我们的结果表明，在多层网络中选择方波作为激活函数有助于对两点函数的精确学习。

    arXiv:2612.39401v1 Announce Type: cross  Abstract: Neural Network Field Theory (NNFT) is a framework in which configurations of a Euclidean quantum field are identified with outputs of a random neural network. To numerically implement NNFT on a computer, it is essential to find proper weight distributions to reproduce a given field theory and to study finite width scaling of the neural network. In this paper, taking the most popular example of the 2-point function of a single quantum harmonic oscillator, we explicitly study the learning of NNFT. We first study analytical properties that the network's parameter distributions should possess. We then perform machine learning of the weight distributions for various kinds of network architecture, to find how arbitrary they can be and also to find ones efficient in numerical performance. Our results show that selecting a square wave as the activation function in a multilayer network contributes to the accurate learning of the 2-point functio
    
[^45]: 约束分配中证据的边际优化价值

    Marginal Optimization Value of Evidence for Constrained Allocation

    [https://arxiv.org/abs/2612.39396](https://arxiv.org/abs/2612.39396)

    本文提出MOVE证据获取规则，通过量化证据对可行分配之间效用差异不确定性的边际优化价值（而非单纯减少不确定性），指导约束资源分配中的证据选择，并与重新优化价值建立了理论联系。

    

    在不完全信息下分配有限资源，需要先选择获取哪些证据，再决定如何分配。然而，减少不确定性并不一定能解决哪种可行分配更优的问题。我们提出了证据的边际优化价值（MOVE），这是一种针对可行分配之间效用差异不确定性的证据获取规则。MOVE将预测的协方差降低与熵平滑分配价值的敏感度相结合，从而让约束条件塑造哪些观测是有用的。我们建立了精确的分配对比解释，并通过显式的虚拟更新项和预测误差项，将所实现的评分与重新优化价值联系起来，而无需假设所学习的模型是一个连贯的后验分布。一个掩码证据模型提供查询估计，一个精确的离散求解器返回最终分配。在对96个保留分配实例的端到端比较中……

    arXiv:2612.39396v1 Announce Type: new  Abstract: Allocating limited resources under incomplete information requires choosing which evidence to acquire before choosing an allocation. Yet reducing uncertainty need not resolve which feasible allocation is preferable. We introduce Marginal Optimization Value of Evidence (MOVE), an acquisition rule that targets uncertainty in utility differences between feasible allocations. MOVE pairs predicted covariance reduction with the sensitivity of an entropy-smoothed allocation value, so that constraints shape which observations are useful. We establish an exact allocation-contrast interpretation and connect the implemented score to reoptimization value through explicit virtual-update and prediction-error terms, without assuming that the learned model is a coherent posterior. A masked-evidence model supplies query estimates, and an exact discrete solver returns the final allocation. In an end-to-end comparison across 96 held-out allocation instance
    
[^46]: PARA：基于补丁的自适应多分辨率、时间推进且尺度等变的双曲偏微分方程神经求解器

    PARA: Patch-based Adaptive multi-Resolution, time-Advancing and scale-equivariant neural hyperbolic PDE solver

    [https://arxiv.org/abs/2612.39386](https://arxiv.org/abs/2612.39386)

    PARA通过将解表示为多分辨率局部补丁树并引入尺度归一化，构建了一个在构造上具有尺度等变性的轻量级双曲偏微分方程神经求解器。

    

    我们提出了PARA，一个简单而有效的统一框架，用于推进双曲偏微分方程的多分辨率状态。通过将空间解表示为由不同分辨率的独立局部补丁组成的树结构，PARA将结构复杂性从神经网络中转移出来。每个补丁的未来状态由一个轻量级网络根据其局部邻域并发预测得出。将网络限制在补丁的邻域模板内，为网络提供了局部性的归纳偏置；一旦模板能够捕捉到物理依赖域，误差便会下降并趋于平稳，这与捕捉整个求解域却产生更高误差的全帧模型形成鲜明对比。至关重要的是，我们引入了尺度归一化方法，利用欧拉方程的缩放对称性，使求解器在构造上具有尺度等变性，因此单个网络即可学习无量纲单位下的解映射。通过将补丁树扩展成……（摘要在此处截断）

    arXiv:2612.39386v1 Announce Type: new  Abstract: We present PARA, a simple and yet effective unified framework for advancing multi-resolution states of hyperbolic PDEs. By representing the spatial solution as a tree of independent local patches at varying resolutions (TreeGrid), PARA shifts structural complexity out of the neural network. The future state of each patch is predicted concurrently using a lightweight network from its localized neighborhood (stencil). Restricting the network to the stencil of a patch gives it an inductive bias towards locality while errors fall and flatten once the stencil captures the physical domain of dependence, in contrast to whole-frame models which capture the entire domain yet yield higher errors. Crucially, we introduce scale normalization, which uses the scaling symmetry of the Euler equations to make the solver scale-equivariant by construction, so a single network learns the solution map in dimensionless units. By expanding the TreeGrid into a 
    
[^47]: 稳健价值函数学习的最小二乘法

    Least Squares for Robust Value Function Learning

    [https://arxiv.org/abs/2612.39376](https://arxiv.org/abs/2612.39376)

    该论文提出将条件扩散模型的转移建模与稳健价值学习相分离的框架，通过最小二乘方式最小化经验 Bellman 残差来估计 KL、TV、W₂ 和 χ² 模糊集下的稳健最优动作价值函数，并在无需 Bellman 完备性假设的条件下建立了非渐近误差界。

    

    在本工作中，我们研究了在连续状态与动作空间下、基于离线观测数据的稳健最优动作价值函数估计问题。由于状态转移核未知，无法直接评估稳健 Bellman 算子。我们提出了一个将条件转移建模与稳健价值学习相分离的框架：利用条件扩散模型学习标称转移分布，并使用拟合模型产生的样本，为 Kullback–Leibler（KL）散度、全变差（TV）、二阶 Wasserstein（$W_2$）以及 Pearson 卡方（$\chi^2$）模糊集构建经验稳健 Bellman 算子。随后，我们通过在一类深度神经网络中最小化经验 Bellman 残差来估计相应的稳健最优动作价值函数。在所述假设条件下，我们在不假设 Bellman 完备性的情况下建立了非渐近误差界。在适当的样本量下，我们得到了期望 Bellman 残差（原文摘要到此截断）。

    arXiv:2612.39376v1 Announce Type: cross  Abstract: In this work, we study robust optimal action-value function estimation from offline observations on continuous state and action spaces. The unknown transition kernel prevents direct evaluation of the robust Bellman operator. We propose a framework that separates conditional transition modeling from robust value learning. A conditional diffusion model learns the nominal transition distribution, and samples from the fitted model are used to construct empirical robust Bellman operators for Kullback--Leibler (KL), total variation (TV), quadratic Wasserstein ($W_2$), and Pearson chi-squared ($\chi^2$) ambiguity sets. We then estimate the corresponding robust optimal action-value functions by minimizing the empirical Bellman residual over a class of deep neural networks. Under the stated assumptions, we establish nonasymptotic error bounds without assuming Bellman completeness. With suitable sample sizes, we obtain expected Bellman residual 
    
[^48]: M2E：面向边缘设备的轻量级“动作到情绪”推理微表情识别框架

    M2E: Lightweight Motion-to-Emotion Inference for Edge-Oriented Micro-Expression Recognition

    [https://arxiv.org/abs/2612.39371](https://arxiv.org/abs/2612.39371)

    提出轻量级微表情识别框架M2E，将运动补偿后的面部动态编码为12维FACS引导的区域特征并用加权RBF-SVM分类，以极低的计算成本实现了高精度且可解释的边缘端微表情识别。

    

    微表情识别（MER）需要在低计算成本下捕捉细微的面部运动，并为边缘部署提供可解释的决策依据，然而现有深度模型通常从面部图像中学习潜在表示，带来了巨大的资源开销，且过程级可解释性有限。本文提出M2E，一个轻量级的微表情识别框架，它将经过运动补偿的面部动态编码为紧凑且语义明确的12维区域表示。M2E抑制头部运动干扰，将补偿后的起始帧-顶点帧光流转换为FACS引导的区域特征，并采用带类别权重的RBF-SVM进行高效且可解释的分类。在MEGC2019复合数据库评估协议下，轻量级的基于锚点的配置在3DB数据集上取得了76.94%的UF1和79.99%的UAR，超越了现有最轻量的模型LAENet。

    arXiv:2612.39371v1 Announce Type: cross  Abstract: Micro-expression recognition (MER) requires capturing subtle facial movements with low computational cost and providing interpretable decision evidence for edge deployment, yet existing deep models typically learn latent representations from facial images, incurring substantial resource overhead and offering limited process-level interpretability. In this paper, we propose M2E, a lightweight MER framework that encodes compensated facial dynamics as a compact, semantically explicit 12-dimensional regional representation. M2E suppresses head-motion interference, transforms compensated onset-apex optical flow into FACS-guided regional features, and employs an RBF-SVM with class weighting for efficient and interpretable classification. Under the MEGC2019 Composite Database Evaluation protocol, the lightweight anchor-based configuration achieves 76.94% UF1 and 79.99% UAR on the 3DB dataset, outperforming LAENet, the most lightweight existin
    
[^49]: 聚类结构预测并改进跨图迁移

    Cluster Structure Predicts and Improves Transfer Across Graphs

    [https://arxiv.org/abs/2612.39367](https://arxiv.org/abs/2612.39367)

    论文证明图的聚类结构能否对齐类别决定了跨图迁移效果，并提出无需训练的聚类先验推断（CPI）方法——按聚类类别先验重加权模型后验，理论上有准确率保证，实证上将GraphAny的少样本准确率在16个图上提升1.9个百分点。

    

    图基础模型（GFMs）必须对未在训练中见过的图上的节点进行分类，且每个类别仅有少量标签可用。我们证明聚类结构在两个环节对模型有帮助：测试时和预训练时，而这两处的关键都在于聚类是否与新图的类别相吻合。在测试时，我们将目标图中无需标签即可发现的聚类视为处于标签偏移下的域。我们证明，用聚类所属的类别先验对模型的后验进行重新加权，其准确率至少不低于原模型本身和聚类的纯度，且增益受聚类对类别依赖程度的限制。聚类先验推断（CPI）是基于该结果构建的无需训练的步骤，可运行在任何输出类别得分的模型之后。在所有验证性测试均预先注册的前提下，CPI将已发表的图基础模型GraphAny在16个图（最大含240万节点）上的少样本准确率提升了1.9个百分点（95%置信区间为0.8至3.[摘要截断]）。

    arXiv:2612.39367v1 Announce Type: new  Abstract: Graph foundation models (GFMs) must classify the nodes of graphs they were not trained on, from a few labels per class. We show that cluster structure helps them in two places, at test time and in pretraining, and that in both what counts is whether the clusters follow the new graph's classes. At test time, we treat the clusters of the target graph, found without labels, as domains under label shift. We prove that re-weighting a model's posterior by the class prior of its cluster is then at least as accurate as both the model and the purity of the clusters, with a gain bounded by how much the clusters depend on the classes. Cluster-prior inference (CPI), a training-free step built on this result, runs after any model that outputs class scores. With every confirmatory test registered before it was run, CPI raised the few-shot accuracy of GraphAny, a published GFM, by 1.9 points over 16 graphs with up to 2.4 million nodes (95% CI 0.8 to 3.
    
[^50]: 踏秘步而行：基于任务特定调制与小波回放的隐私感知持续步态识别

    With Secret Steps, Thou Walkest: Privacy-Aware Continual Gait Recognition with Task-Specific Modulation and Wavelet Replay

    [https://arxiv.org/abs/2612.39364](https://arxiv.org/abs/2612.39364)

    该论文提出一种隐私感知的持续步态识别策略，在冻结骨干网络后每个任务仅训练LoRA适配器，利用任务专属秘密序列的码分调制层隐藏任务嵌入以抵御成员推理攻击，并通过小波生成回放用合成样本替代真实样本存储，从而在抵抗灾难性遗忘与隐私攻击的同时保持识别精度。

    

    持续学习使生物特征识别系统能够在不进行完整重新训练的情况下注册新用户，但顺序微调会导致灾难性遗忘。此外，用于保留旧知识的共享参数也会将训练样本的信息暴露给成员推理攻击（MIA）。码分调制层（CDML）通过将任务嵌入隐藏在秘密伪随机序列之后来降低MIA的成功率，但共享骨干网络引入的限制会降低准确率，除非采用回放机制。本文提出了一种面向持续步态识别的任务特定适应与调制策略：在完成第一个任务后冻结骨干网络，每个任务仅训练一对低秩适配器（LoRA），并由一个CDML层使用每任务专属的秘密序列对嵌入进行调制；小波生成回放（WGR）还可以进一步用合成样本替代存储的真实样本。我们针对回放与正则化等基线方法对所提出的配置进行了评估。

    arXiv:2612.39364v1 Announce Type: cross  Abstract: Continual learning allows biometric identification systems to enroll new subjects without full retraining, but sequential fine-tuning causes catastrophic forgetting. Moreover, the shared parameters that retain old knowledge also expose information about the training samples to membership inference attacks (MIA). Code Division Modulation Layers (CDML) conceal task embeddings behind secret pseudo-random sequences reducing MIA success, but the limits introduced by a shared backbone decrease accuracy unless replay is used. This paper proposes a task-specific adapt-and-modulate strategy for continual gait identification: after the first task the backbone is frozen, each task trains only a Low-Rank Adaptation (LoRA) adapter pair, and a CDML layer modulates the embedding with a per-task secret; Wavelet Generative Replay (WGR) can further replace stored samples with synthetic ones. We evaluate the proposed configurations against replay, regula
    
[^51]: 走向随机上下文马尔可夫决策过程的极小极大最优遗憾界

    Towards Minimax Optimal Regret Bounds for Stochastic Contextual MDPs

    [https://arxiv.org/abs/2612.39355](https://arxiv.org/abs/2612.39355)

    该论文提出了带反事实占据奖励的乐观值迭代算法 OVI-CMDP，通过轨迹级 Hellinger 置信界分析，将随机上下文马尔可夫决策过程的遗憾界对视野的依赖从 $H^4$ 显著改进至近似线性，逼近已知动力学假设下的 $\sqrt{H}$ 下界。

    

    我们研究了随机上下文马尔可夫决策过程（CMDP）中的遗憾最小化问题，其中学习者通过针对平方损失和对数损失的离线回归预言机来访问有限的可实现函数类 $\mathcal{F}$ 和 $\mathcal{P}$。在这一设定中，在状态数 $|S|$ 和动作数 $|A|$ 上最紧的已知遗憾界随视野 $H$ 以 $H^4$ 的规模增长，而已知的最好下界假设动力学已知且以 $\sqrt{H}$ 的规模增长。我们提出了 OVI-CMDP，一种带反事实占据奖励的乐观值迭代算法，并证明了在 $T$ 个回合上的遗憾界 $\tilde{O}(H\sqrt{T|S||A|\log|\mathcal{P}|} + \sqrt{TH|S||A|\log|\mathcal{F}|})$。我们的分析通过轨迹分布之间的平方 Hellinger 距离来度量估计动力学的误差，并证明了轨迹级的置信界，这节省了视野因子，且可能具有独立的研究价值。

    arXiv:2612.39355v1 Announce Type: new  Abstract: We study regret minimization in stochastic Contextual Markov Decision Processes (CMDPs), where the learner accesses finite realizable function classes $\mathcal{F}$ and $\mathcal{P}$ through offline regression oracles for the squared loss and the log loss. In this setting, the best known regret bound that is tight in the numbers of states $|S|$ and actions $|A|$ scales as $H^4$ in the horizon $H$, while the best known lower bound assumes known dynamics and scales as $\sqrt{H}$. We present OVI-CMDP, an optimistic value-iteration algorithm with counterfactual occupancy bonuses, and prove a regret bound of $\tilde{O}(H\sqrt{T|S||A|\log|\mathcal{P}|} + \sqrt{TH|S||A|\log|\mathcal{F}|})$ over $T$ episodes. Our analysis measures the error of the estimated dynamics by the squared Hellinger distance between trajectory distributions, and proves a trajectory-level confidence bound, which saves horizon factors and may be of independent interest. Th
    
[^52]: FlashAdapter-KV：面向基于SSD的稀疏注意力服务的训练后跨层潜在索引

    FlashAdapter-KV: Post-Training Cross-Layer Latent Indexing for SSD-Based Sparse Attention Serving

    [https://arxiv.org/abs/2612.39343](https://arxiv.org/abs/2612.39343)

    论文提出FlashAdapter-KV，一种训练后的头保持式跨层组共享INT4潜在键索引方案，使基于SSD的稀疏注意力服务在隐藏SSD延迟的同时，避免了跨头键蒸馏导致的“少数尖峰头饥饿悖论”，大幅提升RULER-32K多针检索精度。

    

    服务长上下文智能体与数千步推理模型需要将历史KV缓存卸载到GPU HBM之外，然而同层（d=0）稀疏选择器使物理NVMe SSD的随机读取延迟在解码关键路径上完全暴露。持续预训练系统通过1.5层后注意力（2-M）前瞻窗口和每层每token 18B的单一共享键头来隐藏SSD延迟，而我们发现将这种跨头折叠的键蒸馏到100%冻结的稠密GQA骨干上会引发严重的“少数尖峰头饥饿悖论”：在达到82.44%平均弥散注意力质量召回率的同时，使RULER-32K多针检索骤降至46.0%。我们提出FlashAdapter-KV，将压缩轴翻转为头保持的跨M层组共享INT4锚点潜在键，并配合零初始化的Pre-RoPE带符号w=4软探针池化，以及经复数降秩回归热启动的单层图Mass-KL蒸馏。

    arXiv:2612.39343v1 Announce Type: cross  Abstract: Serving long-context agents and multi-thousand-step reasoning models requires offloading historical KV caches beyond GPU HBM, yet same-layer (d=0) sparse selectors leave physical NVMe SSD random-read latency fully exposed on the decode critical path.   While continued pre-training systems hide SSD latency via a 1.5-layer post-attention (2-M) lookahead window and an 18 B/tok/layer single shared key head, we find that distilling such cross-head-collapsed keys onto a 100% frozen dense GQA backbone triggers a severe Minority Spike-Head Starvation Paradox: achieving 82.44% mean diffuse attention-mass recall while collapsing RULER-32K multi-needle retrieval to 46.0%.   We propose FlashAdapter-KV, which flips the compression axis to head-preserving cross-M-layer group-shared INT4 anchor latent keys, paired with zero-initialized Pre-RoPE signed w=4 soft-probe pooling, Complex Reduced-Rank Regression warm-started single-layer-graph Mass-KL dist
    
[^53]: 基于分数景观几何变分分析的对比学习

    Contrastive Learning via Geometric Variational Analysis of Score Landscapes

    [https://arxiv.org/abs/2612.39334](https://arxiv.org/abs/2612.39334)

    本文通过Hadamard第一变分公式对分数景观进行几何变分分析，建立了任务容差与参数空间学习方向之间的几何桥梁，为评估对比学习中单个训练比较及其损失聚合的任务效用提供了统一的理论框架。

    

    我们研究对比学习在这样一类任务中的应用：预测从学习到的分数景观中选择，而正确性由任务特定的容差定义。我们开发了一个从这些容差到参数空间学习方向的几何桥梁，为评估基于比较的更新提供了任务推导的参考。具体而言，我们量化了超越所有不可接受替代方案的可用假设的范围，将模型对任务容差的实现转化为一个区域性目标。应用Hadamard第一变分公式，我们推导出了区域一阶扩展的最陡方向，并将其与控制区域形成的方向联系起来。这些方向使得单个训练比较的任务效用以及对比损失对它们的聚合方式能够在统一框架内被评估。在真实世界数据集上的实证分析支持了理论预测，并将区域扩展与模型性能联系起来。

    arXiv:2612.39334v1 Announce Type: cross  Abstract: We study contrastive learning in tasks where predictions are selected from a learned score landscape and correctness is defined by task-specific tolerances. We develop a geometric bridge from these tolerances to parameter-space learning directions, providing a task-derived reference for evaluating comparison-based updates. Specifically, we quantify the extent of acceptable hypotheses that outrank all unacceptable alternatives, turning the model's realization of task tolerance into a regional objective. Applying Hadamard's first-variation formula, we derive the steepest direction for first-order regional expansion and connect it to the direction governing region formation. These directions allow the task utility of individual training comparisons and their aggregation by contrastive losses to be assessed within a common framework. Empirical analyses on real-world datasets support the theoretical predictions and link regional expansion t
    
[^54]: 评估细菌病原体与未见谱系的抗菌药耐药性预测

    Evaluating Antimicrobial Resistance Prediction Across Bacterial Pathogens and Unseen Lineages

    [https://arxiv.org/abs/2612.39329](https://arxiv.org/abs/2612.39329)

    本研究通过比较随机、序列型和基于家族三种数据划分策略，揭示了传统随机划分因测试分离株在训练集中存在大量遗传近亲而高估抗菌药耐药性预测的泛化性能，并提出基于家族的划分方法可消除这种数据泄漏、实现对未见谱系更真实的模型评估。

    

    将细菌分离株随机划分为训练集和测试集并未考虑分离株之间的遗传关系。亲缘关系较近的细菌通常拥有许多共同基因，这可能导致我们高估所发现的模式对未见细菌类型或谱系的适用程度。在本研究中，我们通过关联规则挖掘和抗生素耐药性预测任务研究了这一问题的影响。我们分析了从NCBI病原体检测系统的184万条记录中采样得到的5个细菌物种共4,775个独特分离株。利用多位点序列分型（MLST），我们将亲缘关系较近的分离株归入家族，并比较了三种数据划分策略：随机划分、序列型划分和基于家族的划分。平均而言，在随机划分下86.8%的测试分离株在训练集中存在近亲，在序列型划分下为68.0%，而基于家族的划分消除了这种重叠。我们应用了FP-Growth算法……

    arXiv:2612.39329v1 Announce Type: new  Abstract: Randomly splitting bacterial isolates into training and test sets does not account for genetic relationships between isolates. Closely related bacteria often have many genes in common. This can cause us to overestimate how well patterns we discover apply to unseen bacterial types or lineages. In this study, we investigated the effect of this problem using association rule mining and antibiotic resistance prediction. We analyzed 4,775 unique isolates sampled from 1.84 million NCBI Pathogen Detection records across five bacterial species. Using multilocus sequence typing (MLST), we grouped closely related isolates into families and compared three data splitting strategies: random, sequence-type, and family-based splitting. On average, 86.8% of test isolates had close relatives in the training set under random splitting and 68.0% under sequence-type splitting, while family-based splitting eliminated this overlap. We applied the FP-Growth al
    
[^55]: 超越表征坍缩：动作学习如何重塑用于机器人操作的JEPA特征

    Beyond Representation Collapse: How Action Learning Reshapes JEPA Features for Robot Manipulation

    [https://arxiv.org/abs/2612.39328](https://arxiv.org/abs/2612.39328)

    该研究揭示了防止JEPA表征坍缩的高斯匹配程度与机器人操作的控制性能并无一致关联，并设计了结合连续观测与任务标记的紧凑动作头，实现视觉编码器的端到端适配。

    

    表征坍缩是训练联合嵌入预测架构（JEPA）的核心挑战。LeWorldModel（LeWM）采用草图化各向同性高斯正则化（SIGReg）来防止坍缩，但更接近高斯分布的匹配是否能产生对操作任务更有用的视觉特征仍不清楚。我们研究了一个在机器人演示数据上预训练的紧凑版LeWM变体。在四种适配设置中，更接近高斯的匹配或更高的有效秩都不能一致地预测更好的控制性能。在微调期间保留SIGReg虽改善了匹配度，但在全部三次训练运行中都降低了成功率。在三个任务上的配对实验表明，投影器的适配主要影响接触阶段的表现，而完全适配则主要改善接触后的任务完成阶段。为了实现视觉编码器的端到端适配，我们设计了一个紧凑的动作头，它将连续观测与独立的任务标记相结合，并通过条件解码动作块。

    arXiv:2612.39328v1 Announce Type: cross  Abstract: Representation collapse is a central challenge in training joint-embedding predictive architectures (JEPAs). LeWorldModel (LeWM) uses sketched isotropic Gaussian regularization (SIGReg) to prevent collapse. Whether a closer Gaussian match yields more useful visual features for manipulation remains unclear. We study a compact LeWM variant pretrained on robot demonstrations. Across four adaptation settings, neither a closer Gaussian match nor higher effective rank consistently predicts better control. Retaining SIGReg during fine-tuning improves the match but lowers success in all three training runs. Paired trials on three tasks indicate that projector adaptation mainly affects contact, whereas full adaptation mainly improves completion after contact. To adapt the visual encoder end-to-end, we design a compact action head that combines consecutive observations with a separate task token and decodes action chunks through a conditional mi
    
[^56]: PITT在双曲偏微分方程算子学习中的注意力究竟关注什么

    What Attention Attends to in Hyperbolic PDE Operator Learning with PITT

    [https://arxiv.org/abs/2612.39322](https://arxiv.org/abs/2612.39322)

    通过直接干预实验证明，PITT在求解双曲偏微分方程时确实利用注意力机制进行特征线回溯——阻断特征键集的注意力导致的误差是对照组的57至263倍，且注意力偏移与回溯位移显著相关，但该跟踪能力在单Riemann问题上仍不完整。

    

    诸如物理信息Token Transformer（PITT）等Transformer模型正被越来越多地应用于时间依赖的偏微分方程（PDE），然而其注意力机制实际上做了什么，甚至是否被真正使用，却很少被检验。注意力图只能提供相关性证据：模型完全可以在忽略注意力的情况下达到相当的精度。因此，我们直接对PITT轻量级网格token变体的注意力机制进行干预，在无粘Burgers方程和变系数线性对流方程上测试其是否执行“特征回溯”，即沿特征线向上游进行关注。在多跳Burgers问题上，阻断对特征键集的注意力所引起的L1误差增长，是阻断质量匹配对照组的57至263倍，且被关注的偏移量与回溯位移呈正相关（三个随机种子上Spearman ρ=+0.608±0.091）。然而这种跟踪能力是有限的：在单个Riemann问题上它只是部分的（摘要在此处截断）。

    arXiv:2612.39322v1 Announce Type: new  Abstract: Transformers such as the Physics-Informed Token Transformer (PITT) are increasingly applied to time-dependent PDEs, yet what their attention actually does, or whether it is even used, is rarely tested. Attention maps offer only correlational evidence: a model can achieve comparable accuracy while ignoring attention. We therefore intervene directly on the attention mechanism of a lightweight grid-token variant of PITT on inviscid Burgers and variable-coefficient linear advection, testing whether it performs characteristic backtracking, that is, attending upstream along the characteristic line. On multi-jump Burgers, blocking attention to the characteristic key set raises the $L_1$ error $57$--$263\times$ more than blocking a mass-matched control, and the attended offset correlates with the backtracking displacement (Spearman $\rho=+0.608\pm0.091$ over three seeds). Tracking is however bounded: on single Riemann problems it is partial, wit
    
[^57]: 深度为2的神经网络中的隐藏概率结构

    Hidden Probabilistic Structures in Depth-2 Neural Networks

    [https://arxiv.org/abs/2612.39320](https://arxiv.org/abs/2612.39320)

    该论文受统计力学系综思想启发，揭示了tanh激活的深度为2神经网络中隐藏的概率结构，为高斯加权厄米特基和广义傅里叶基构造了精确表示，其中网络参数被显式表达为独立高斯随机坐标的函数。

    

    我们揭示了具有双曲正切激活函数的深度为2的神经网络中隐藏的概率结构。受统计力学中系综描述的启发，我们通过神经网络输出的系综平均来表示确定性目标函数。目标函数空间在任意维度上为高斯加权的L²空间，在一维情况下为标准L²空间。我们分别为其构造了高斯加权厄米特基和广义傅里叶基的精确表示族。隐藏参数和输出参数被显式地表达为公共高斯乘积概率空间上有限个独立高斯坐标的函数。我们还获得了基于经典概率分布的等价表示。与独立训练的神经网络进行的数值比较结果支持了理论推导出的概率结构的实现。

    arXiv:2612.39320v1 Announce Type: cross  Abstract: We reveal hidden probabilistic structures in depth-2 neural networks with the hyperbolic tangent activation function. Inspired by the ensemble description in statistical mechanics, we represent deterministic target functions through ensemble averages of neural network outputs. The target function spaces are Gaussian-weighted $L^2$ spaces in arbitrary dimensions and the standard $L^2$ space in one dimension. We construct families of exact representations for their Gaussian-weighted Hermite and generalized Fourier bases, respectively. The hidden parameters and the output parameter are explicitly expressed as functions of finitely many independent Gaussian coordinates on a common Gaussian product probability space. Equivalent representations are obtained in terms of classical probability distributions. Numerical comparisons with independently trained neural networks support the realization of the theoretically derived probabilistic struct
    
[^58]: 紧流形上随机微分同胚与微分同胚随机流的学习

    Learning Random Diffeomorphisms and Stochastic Flow of Diffeomorphisms on Compact Manifolds

    [https://arxiv.org/abs/2612.39319](https://arxiv.org/abs/2612.39319)

    本文提出了在连通仿紧光滑流形上构造性地学习微分同胚随机流的方法，并证明了对于紧流形，理论上可以学习其单位连通分支中的任意随机微分同胚。

    

    微分同胚随机流和随机微分同胚出现在生成模型和图像分析中，学习它们可能具有重要意义。在本文中，我们展示了如何在连通仿紧 $C^\infty$ 光滑流形上构造性地学习微分同胚随机流。此外，如果该流形是紧的，我们证明理论上可以学习紧光滑流形单位连通分支中的任何随机微分同胚。

    arXiv:2612.39319v1 Announce Type: cross  Abstract: Stochastic flow of diffeomorphisms and random diffeomorphisms appear in generative models and image analysism, and learning them might be of significant importance. In this article we show how to learn stochastic flow of diffeomorphisms on connected paracompact $C^\infty$ manifold constructively. Furthermore, if the manifold is compact, we show one can theoretically learn any random diffeomorphisms in the identity component of the Compact Smooth Manifold.
    
[^59]: 多分类任务中真负例的新定义

    A New Definition of True Negatives in Multiclass Classification

    [https://arxiv.org/abs/2612.39271](https://arxiv.org/abs/2612.39271)

    该论文指出传统真负例定义在多分类场景下会因TN比例膨胀而虚高性能指标，并提出TN$^\alpha$和TN$^\beta$两种新的真负例定义来修正这一问题。

    

    在分类任务中，真负例（TN）被定义为被正确识别为不属于目标类别的实例。这种传统定义对于二分类情形已经足够，但在扩展到多分类问题时并不可靠，并且会夸大基于TN的性能指标得分。我们通过一系列分类模型和数据集证明：基于非TN的指标会随着类别数量的增加而下降，而基于TN的性能指标则由于TN相对于混淆矩阵其他组成部分的比例不断增加而几乎保持恒定。基于TN的指标会奖励那些被正确识别为非目标类别的实例，而无论这些实例是否被正确分配到其所属类别。我们提出了多分类问题中真负例的新定义：TN$^\alpha$，即正确不属于目标类别、且被分配到正确目标类别的实例数量；以及TN$^\beta$，即……

    arXiv:2612.39271v1 Announce Type: new  Abstract: In classification tasks, a true negative (TN) is defined as an instance correctly identified as not pertaining to the target class. This conventional definition is sufficient for binary cases, though when extending to multiclass problems is unreliable and inflates TN-based performance scores. We demonstrate with a range of classification models and datasets that non-TN based metrics decrease with increasing number of classes, while TN-based performance metrics remain near constant due to increasing proportion of TNs relative to the other components of the confusion matrix. TN-base metrics reward instances correctly identified as not the target class, regardless of if they are correctly assigned or not. We present new definitions for true negatives in multiclass classification problems: TN$^\alpha$ the number of instances correctly not pertaining to the target class, that are assigned to the correct target class; and TN$^\beta$ the number
    
[^60]: 可演化的分布外检测

    Evolvable Out-Of-Distribution Detection

    [https://arxiv.org/abs/2612.39268](https://arxiv.org/abs/2612.39268)

    该论文提出了一种可演化的分布外检测框架，利用大语言模型在部署后通过语义诱导优化算法持续优化OOD文本描述，从而使检测器能够从测试环境中持续学习并提升对多样OOD场景的泛化能力。

    

    分布外（OOD）检测对于机器学习模型的可靠部署至关重要。传统方法通常依赖于训练期间获得的固定知识，这限制了它们在真实部署中面对多样且不可预测的OOD场景时的泛化能力。为了解决这一局限性，我们提出了一个新颖的框架，使OOD检测器能够在部署后从测试环境中持续演化并学习。我们的方法通过文本描述来表示OOD知识，并利用大语言模型（LLM）在测试期间动态优化这些描述。我们引入了一种语义诱导的优化算法，该算法将余弦相似度分数与OOD描述相结合，以提示LLM通过上下文学习生成更精细的描述。这在保持可解释性的同时，有效优化了OOD描述集合，并缓解了灾难性遗忘的风险。

    arXiv:2612.39268v1 Announce Type: new  Abstract: Out-of-distribution (OOD) detection is crucial for the reliable deployment of machine learning models. Traditional methods typically rely on fixed knowledge acquired during training, which limits their ability to generalize across diverse and unpredictable OOD scenarios encountered in real-world deployment. To address this limitation, we propose a novel framework that enables OOD detectors to continuously evolve and learn from test environments after deployment. Our approach represents OOD knowledge through textual descriptions and leverages large language models (LLMs) to dynamically optimize these descriptions during testing. We introduce a semantic-induced optimization algorithm that combines cosine similarity scores with OOD descriptions to prompt LLMs to generate refined descriptions through in-context learning. This effectively optimizes the OOD description set while maintaining interpretability and mitigating the risk of catastrop
    
[^61]: MV-JEPA：一种用于跨观测条件规划的世界模型

    MV-JEPA: A World Model for Planning across Observation Conditions

    [https://arxiv.org/abs/2612.39254](https://arxiv.org/abs/2612.39254)

    提出多视角联合嵌入预测架构 MV-JEPA，通过跨视角预测实现对相机位姿和背景等观测条件的不变性，在规划时仅需单个当前视角和一张目标图像即可完成跨观测条件的目标条件规划。

    

    当当前观测与目标图像在相机位姿或背景上存在差异时，目标条件规划可能会失败，即使世界模型在训练期间已经遇到过这两种观测条件。我们提出了多视角联合嵌入预测架构（MV-JEPA），这是一种用于跨观测条件规划的潜在世界模型。其核心思想是跨视角预测：给定一条轨迹的同步多视角观测，MV-JEPA 在每个时间步为每个视角做出一次以动作为条件的预测，并将其与下一世界状态在所有视角上的潜在表示进行匹配。我们证明由此产生的预测损失可以精确分解为一个共识预测项和一个成对对齐项，这解释了跨视角预测如何促进对观测条件的不变性。在规划时，MV-JEPA 仅需要一个当前视角和一张目标图像。在三个仿真环境中，平均规划成功率（原文此处截断）

    arXiv:2612.39254v1 Announce Type: cross  Abstract: Goal-conditioned planning can fail when the current observation and the goal image differ in camera pose or background, even if the world model has encountered both observation conditions during training. We propose the Multi-View Joint-Embedding Predictive Architecture (MV-JEPA), a latent world model for planning across observation conditions. The key idea is cross-view prediction. Given synchronized views of a trajectory, MV-JEPA makes a single action-conditioned prediction per view at each time step and matches it to the latent representations of the next world state across all views. We show that the resulting prediction loss decomposes exactly into a consensus prediction term and a pairwise alignment term, explaining how cross-view prediction encourages invariance to observation conditions. At planning time, MV-JEPA requires only a single current view and one goal image. Across three simulated environments, mean planning success u
    
[^62]: DashFORL：稳定并加速接触密集型任务的一阶强化学习

    DashFORL: Stabilizing and Accelerating Contact-Rich First-Order Reinforcement Learning

    [https://arxiv.org/abs/2612.39249](https://arxiv.org/abs/2612.39249)

    提出DashFORL训练框架及BatchSHAC算法，通过对模拟器、学习算法和网络架构的协同改进，解决了碰撞检测求导的常见陷阱，从而稳定并加速了接触密集型任务上的一阶强化学习训练。

    

    零阶强化学习（ZORL）算法（如近端策略优化PPO）将模拟器视为黑盒。而一阶强化学习（FORL）方法则通过可微分模拟器进行反向传播，以获得低方差的解析策略梯度。然而，FORL 历来在稳定性、可扩展性和训练速度方面存在困难，尤其是在接触密集型任务上。我们首先分析了在碰撞检测和接触求解器求导过程中的常见陷阱。接着，为解决这些问题，我们提出了 DashFORL——一个涵盖模拟器、学习算法和网络架构改进的训练框架。其配套算法 BatchSHAC 通过截断批处理扩展了短视野演员-评论家（SHAC）算法，以改善其状态覆盖范围，并纳入了现代强化学习架构和训练实践来稳定其网络。最后，论文对 DashFORL 进行了消融实验和基准测试。

    arXiv:2612.39249v1 Announce Type: new  Abstract: Zeroth-order reinforcement learning (ZORL) algorithms such as Proximal Policy Optimization (PPO) treat simulators as black boxes. First-order reinforcement learning (FORL) methods instead backpropagate through differentiable simulators to obtain low-variance analytic policy gradients. However, FORL has historically struggled with stability, scalability, and training speed, especially on contact-rich tasks. We first analyze common pitfalls in differentiating through collision detection and contact solvers. Next, to address these issues, we propose DashFORL, a training framework spanning simulator, learning algorithm, and network architecture improvements. Its accompanying algorithm, BatchSHAC, extends Short-Horizon Actor-Critic (SHAC) with truncated batching, to improve its state coverage, and includes modern reinforcement learning architectures and training practices that stabilize its networks. Finally, DashFORL is ablated and benchmark
    
[^63]: 有界内存狄利克雷过程后验采样：在参数化近似停滞之处实现对数遗憾

    Bounded-Memory Dirichlet Process Posterior Sampling: Logarithmic Regret Where Parametric Approximations Stall

    [https://arxiv.org/abs/2612.39248](https://arxiv.org/abs/2612.39248)

    该论文提出了一种有界内存、常数时间的狄利克雷过程后验采样近似方法（结合无放回蓄水池采样与有限stick-breaking截断），在拉普拉斯参数化近似停滞失效的多峰、重尾老虎机奖励场景中实现了对数遗憾。

    

    Thompson采样在共轭指数族中能够实现对数的频率学派遗憾，然而现实世界的老虎机奖励往往是多峰的、重尾的，或缺乏已知的支撑界。在这些场景下，参数化的拉普拉斯近似经常在次优臂上停滞不前，而非参数Thompson采样（NPTS）和全历史狄利克雷过程后验采样（DPPS）则需要每步线性 O(t) 的计算量，且NPTS还要求已知的奖励上界。我们首先阐明了Laplace-TS为何会停滞：次优模式处的局部逆海森曲率低估了尾部不确定性，导致在光滑非凹似然上产生无条件的线性遗憾，并在稀疏先验的逻辑斯蒂老虎机上产生指数级的有界时限停滞。随后，我们提出并分析了DPPS的一种常数时间近似方法，该方法将Vitter的无放回蓄水池采样与有限的stick-breaking截断相结合。尽管每步时间复杂度仅为 O(1)……

    arXiv:2612.39248v1 Announce Type: cross  Abstract: Thompson Sampling achieves logarithmic frequentist regret in conjugate exponential families, yet real-world bandit rewards are often multimodal, heavy-tailed, or lack known support bounds. In these settings, parametric Laplace approximations frequently freeze on suboptimal arms, whereas Non-Parametric Thompson Sampling (NPTS) and full-history Dirichlet Process Posterior Sampling (DPPS) require linear $\mathcal{O}(t)$ per-step computation and, for NPTS, a known reward upper bound. We first clarify why Laplace-TS stalls: local inverse-Hessian curvature at a suboptimal mode underestimates tail uncertainty, causing unconditional linear regret on smooth non-concave likelihoods and exponential finite-horizon stalling on sparse-prior logistic bandits. We then propose and analyze a constant-time approximation of DPPS combining Vitter's without-replacement reservoir with finite stick-breaking truncation. Despite $\mathcal{O}(1)$ per-step time a
    
[^64]: 不要只是标记错误，要为模型指明前进方向——SteerGen：用数据-时序策略引导LLM智能体

    Don't Just Flag Errors, Show Models a Way Forward - SteerGen: Steering LLM agents with data-temporal policies

    [https://arxiv.org/abs/2612.39241](https://arxiv.org/abs/2612.39241)

    本文提出声明式时序数据策略语言WO-TDL，使护栏在拒绝违规动作时不仅标记错误，还能生成可执行的纠正性反馈，引导LLM智能体在多步任务中遵循领域策略并继续推进任务，避免任务放弃或重复出错。

    

    大型语言模型（LLM）智能体越来越多地执行诸如处理客户支持请求和完成预订等任务。这些任务要求智能体在多次工具调用中遵循领域特定的策略。现有的护栏机制可能会忽略所提议动作的未来后果，且许多护栏在拒绝之后几乎没有提供任何指导。这使得模型在纠正自身错误时缺乏上下文，常常导致任务放弃或重复出错。我们旨在通过纠正性反馈引导模型避免这些失败。为此，我们设计了一种声明式策略语言——一次书写时序数据逻辑（WO-TDL），用于表达关于动作顺序及其数据值之间关系的规则。我们的设计基于这样一个观察：重要事实（例如经过身份验证的用户身份或订单价格）在整个交易过程中通常保持不变。我们证明，对于每个WO-TDL策略，我们都可以判定……（原文摘要在此处截断）

    arXiv:2612.39241v1 Announce Type: cross  Abstract: Large language model (LLM) agents increasingly perform tasks such as resolving customer support requests and making bookings. These tasks require agents to follow domain-specific policies across multiple tool calls. Existing guardrails can miss the future consequences of proposed actions, and many offer little guidance after a rejection. This leaves the model with little context for correcting its mistake, often leading to task abandonment or repeated errors. We aim to steer the model away from these failures through corrective feedback. To this end, we design a declarative policy language, write-once temporal data logic (WO-TDL), for expressing rules about the order of actions and relationships between their data values. Our design builds on the observation that important facts, such as an authenticated user identity or an order price, often remain fixed throughout a transaction. We prove that, for every WO-TDL policy, we can decide w
    
[^65]: 批准不等于发现：科学家的模型何时能够引导发现智能体？

    Approval Is Not Discovery: When Can a Model of the Scientist Steer a Discovery Agent?

    [https://arxiv.org/abs/2612.39205](https://arxiv.org/abs/2612.39205)

    本文证明，以“与科学家意见一致率”来认证AI审查模型的标准存在缺陷——它可以放行一个仅凭表面合理性判断、准确率更低的预测器，却拒绝一个能完全正确预测实验结果的模型，因此基于一致性的认证无法保证科学发现决策的质量。

    

    AI智能体越来越多地提出科学实验方案，而科学家往往需要在实验结果出来之前决定采纳哪些方案。将这一审查工作委托给模型的一个标准是：该模型与科学家的意见一致率，是否达到该科学家两次独立审查之间彼此一致的水平。我们证明，这一标准可能在认可一个更差的决策规则的同时，却拒绝一个完全准确的模型。我们研究了一种审稿人，其有时能正确判断实验是否会在检测中产生“命中”结果，其余时候则依据表面合理性进行判断。当仔细审查发生的比例低于一半、且合理性判断有时与真实结果不一致时，最优的“批准预测器”能够通过上述标准，尽管其平衡准确率低于单次审查；而一个能完全正确预测所有实验结果的模型反而无法通过该标准。如果各次审查相互独立、且仔细审查无错误但其比率恒定低于二分之一，那么每个提案需要四次审查……（摘要在此处截断）

    arXiv:2612.39205v1 Announce Type: cross  Abstract: AI agents increasingly propose scientific experiments, and scientists often decide which ones to pursue before outcomes are available. One criterion for delegating this review to a model is whether it agrees with a scientist as often as two independent reviews by that scientist agree with each other. We show that this criterion can certify a worse decision rule while rejecting a perfectly accurate one. We study a reviewer who sometimes correctly identifies whether an experiment would produce a hit in the assay and otherwise judges by plausibility. When careful review occurs less than half the time and plausibility sometimes disagrees with the outcome, the optimal predictor of approvals passes despite having lower balanced accuracy than a single review, while a model that predicts every outcome correctly fails. If reviews are independent and careful review is error-free with a constant rate below one half, four reviews per proposal iden
    
[^66]: In-gram：面向更少注意力层混合语言模型的上下文N-gram记忆

    In-gram: In-Context N-gram Memory for Hybrid Language Models with Fewer Attention Layers

    [https://arxiv.org/abs/2612.39155](https://arxiv.org/abs/2612.39155)

    In-gram通过N-gram哈希寻址的上下文记忆槽位以每词元恒定成本实现文本逐字回忆，使混合语言模型能大幅减少甚至完全去除softmax注意力层并获得更低损失。

    

    近期开源的混合语言模型以高达7:1的比例混合线性注意力层与softmax注意力层，且softmax注意力的缓存会随上下文增长。softmax注意力的作用之一是逐字回忆先前的文本。在软件智能体轨迹中，复制最长先前匹配之后所跟随的内容即可预测78.8%的下一个词元。我们提出上下文N-gram记忆（In-gram），其中N-gram的每次出现都会将一条记录写入由该N-gram哈希值寻址的槽位中，后续出现时则以每词元恒定的成本读取该槽位。在16k词元的智能体上下文上进行相同训练步数时，In-gram使混合模型能够以更少的softmax注意力层达到比不含该机制的3:1混合模型更低的损失。在1.64亿训练词元之后，一个完全没有softmax注意力层的In-gram模型比参数量匹配的3:1混合模型每词元低0.102 nats。在八倍的训练量（13.1亿词元）下，配备In-gram的7:1混合模型比3……（原文摘要此处被截断）

    arXiv:2612.39155v1 Announce Type: new  Abstract: Recent open hybrid language models mix linear-attention and softmax-attention layers at ratios up to 7:1, and the softmax-attention cache grows with the context. One role of softmax attention is to recall earlier text verbatim. In software-agent trajectories, copying what followed the longest earlier match predicts 78.8% of next tokens. We introduce In-Context N-gram Memory (In-gram), in which each occurrence of an N-gram writes a note into a slot addressed by the N-gram's hash, and later occurrences read that slot at a constant cost per token. At equal training steps on 16k-token agentic contexts, In-gram lets a hybrid reach lower loss with fewer softmax-attention layers than a 3:1 hybrid without it. After 164M training tokens, an In-gram model with no softmax-attention layers is 0.102 nats per token below a parameter-matched 3:1 hybrid. With eight times more training (1.31B tokens), a 7:1 hybrid with In-gram is 0.06 nats below both a 3
    
[^67]: 利用连续对称性与形态对称性学习四旋翼动力学

    Exploiting Continuous and Morphological Symmetries for Learning Quadrotor Dynamics

    [https://arxiv.org/abs/2612.39153](https://arxiv.org/abs/2612.39153)

    该论文通过将连续空间对称性与离散形态对称性相结合（利用商空间约简与有限群平均），学习四旋翼前向动力学模型，相比无约束学习基线将姿态误差最多降低37%，并在真实地面机器人上得到验证。

    

    数据驱动方法在学习真实机器人动力学方面已得到广泛应用，但其需要大量精心平衡的训练数据，而这在实践中往往难以获得。连续对称性与形态对称性为此提供了一种强大的先验。我们将连续空间对称性与离散形态对称性相结合，应用于学习四旋翼的前向动力学模型。在公开的真实飞行基准数据集上，利用已有的商空间约简和有限群平均方法，我们相较于无约束的学习基线将姿态误差最多降低了37%，并在真实地面机器人上验证了该方法的有效性。我们公开了代码和地面机器人数据集。

    arXiv:2612.39153v1 Announce Type: cross  Abstract: Data-driven methods have seen an explosion in popularity for learning the dynamics of real robots, but require an abundance of carefully balanced training data which is often unavailable in practice. Symmetries, both continuous and morphological, offer a powerful prior. We apply continuous spatial and discrete morphological symmetries together to learned quadrotor forward dynamics. Using established quotient reduction and finite-group averaging on a public real-flight benchmark, we reduce attitude error by up to 37% relative to the unconstrained learned baseline, and validate the approach on a real ground robot. We release our code and ground-robot dataset.
    
[^68]: 基于已实现前沿的路径级风险度量的概率鲁棒多目标贝叶斯优化

    Probabilistic Robust Multi-Objective Bayesian Optimization via Path-wise Risk Measures of the Realized Front

    [https://arxiv.org/abs/2612.39133](https://arxiv.org/abs/2612.39133)

    针对概率鲁棒多目标贝叶斯优化中基于MVaR集合并集超体积评分的缺陷，本文提出了一种在联合噪声实现下评估所有设计、并对已实现前沿应用下尾风险泛函的路径级风险度量方法。

    

    现实世界的优化问题通常涉及多个相互冲突的目标，这些目标对输入扰动高度敏感，因此需要风险规避的保证。对于昂贵的黑箱目标函数，贝叶斯优化被广泛使用，其概率鲁棒多目标形式通常通过一组设计的多变量风险价值（MVaR）集合的并集的超体积来对该设计集合进行评分。本研究指出了该评分的两个局限性：单个MVaR集合内的点是由不同噪声采样所满足的阈值，因此其超体积并不是任何已实现体积的分位数，且该并集将不会共同出现的结果组合在了一起；此外，当噪声的维度低于目标的维度时，几乎所有MVaR阈值在几乎所有风险水平上都是无法实现的。为解决这些问题，我们引入了一种路径级度量方法，该方法在联合实现下对所有设计进行评估，并将下尾风险泛函应用于已实现前沿的超体积……

    arXiv:2612.39133v1 Announce Type: new  Abstract: Real-world optimization often involves multiple conflicting objectives that are highly sensitive to input perturbations and requires risk-averse guarantees. For expensive black-box objectives, Bayesian optimization is widely used, and its probabilistic robust multi-objective form commonly scores a set of designs by the hypervolume of the union of their multivariate value-at-risk (MVaR) sets. This study identifies two limitations of that score. Points within a single MVaR set are thresholds met by different noise draws, so its hypervolume is not a quantile of any realized volume, and the union combines outcomes that do not occur jointly. Furthermore, when the noise has fewer dimensions than the objectives, almost all MVaR thresholds are unattainable at almost every risk level. To address these issues, we introduce a path-wise measure that implements all designs under joint realizations and applies a lower-tail risk functional to the hyper
    
[^69]: ufakzeka-2：构建与评估一个15亿参数的土耳其语优先语言模型

    ufakzeka-2: Building and Evaluating a 1.5B-Parameter Turkish-First Language Model

    [https://arxiv.org/abs/2612.39131](https://arxiv.org/abs/2612.39131)

    ufakzeka-2 通过重建土耳其语词表、350亿token的继续预训练和多阶段后训练，将 Qwen3.5-2B-Base 改造成一个在土耳其语任务上显著超越原模型、但英语和代码能力有所下降的15亿参数土耳其语优先开源语言模型。

    

    ufakzeka-2 是一个开放的土耳其语优先语言模型，拥有15.1亿参数，基于 Qwen3.5-2B-Base 构建。我们使用20,000个土耳其语合并规则重建了其词表（每个土耳其语单词对应1.652个token，相比原来的2.315个），在350亿token上进行了继续预训练（其中约70%为土耳其语），并针对土耳其语聊天、工具调用、基于给定文本的回答、口语化回复和数学进行了后训练，通过配对测试选择七个阶段作为权重混合，最后以自对比偏好训练来抑制后续对话轮次中的复制行为。在相同评测框架下，与未剪枝的 Qwen3.5-2B instruct 模型相比，它在 TurkishMMLU（50.6 对 41.9）、土耳其语小学数学（61.2 对 42.1）以及以其训练格式进行的基于文本的回答（XQuAD-tr F1 63.9 对 38.7）上表现更优，在150个没有可用工具适配的请求中仅错误调用工具1次（参考值为44.0%），但在英语、代码（HumanEval+ 29.3 对 50.6）和英语 IFEval 上表现较低……

    arXiv:2612.39131v1 Announce Type: new  Abstract: ufakzeka-2 is an open Turkish-first language model of 1.51 billion parameters built from Qwen3.5-2B-Base. We rebuilt its vocabulary with 20,000 Turkish merges (1.652 tokens per Turkish word against 2.315), continued pretraining on 35B tokens, about 70 percent of them Turkish, and post-trained it for Turkish chat, tool calling, answering from a given text, spoken replies and maths, keeping seven stages as weight blends chosen by paired tests and ending with a self-contrast preference pass against copying in follow-up turns. Against the unpruned Qwen3.5-2B instruct model in the same harness it is higher on TurkishMMLU (50.6 against 41.9), Turkish grade-school maths (61.2 against 42.1) and grounded answering in its trained format (XQuAD-tr F1 63.9 against 38.7), calls a tool on 1 of 150 requests that no offered tool fits (reference 44.0 percent), and is lower on English, code (HumanEval+ 29.3 against 50.6) and English IFEval, missing all fo
    
[^70]: 有些事情最好留在记忆里：AI智能体遗忘的隐私代价

    Some Things Are Best Left Remembered: The Privacy Cost of Forgetting in AI Agents

    [https://arxiv.org/abs/2612.39085](https://arxiv.org/abs/2612.39085)

    本文提出“遗忘的代价”概念，证明删除AI智能体记忆这一标准隐私做法反而可能比保留记忆泄露更多信息（因重置了维持选择一致性的随机性），并证明仅存储与用户无关秘密种子的记忆设计可避免该代价。

    

    语言模型智能体现在会为同一位用户反复执行任务，而所使用的服务会保存每一次选择的关联记录。删除智能体的记忆是保护用户隐私的标准做法。我们证明，面对一个会关联用户各项选择的服务，删除记忆反而可能比保留记忆泄露更多信息，因为删除还会重置原本使智能体选择保持一致的随机性。我们以比特为单位定义了这一“遗忘的代价”，即精确删除造成的额外信息泄露。我们证明：当各会话重复执行相同任务时，仅存储一个与用户无关的秘密种子的工具即可避免这一代价；而仅复制过往选择的记忆，删除它永远不会比完全没有记忆更糟。主要证明步骤由Lean验证。在九个模型、三个基于已发表智能体基准构建的环境，以及用两个已部署记忆系统的提示词写入的记忆上，在十五个会话的中途删除记忆会使服务多观察到0.35（95%区间0.32-0.38）比特的信息。

    arXiv:2612.39085v1 Announce Type: new  Abstract: Language-model agents now act for the same user again and again, on services that keep a linked record of every choice. Deleting the agent's memory is the standard way to protect the user. We show that, against a service that links choices, deletion can reveal more than keeping the memory, because it also resets the randomness that kept the agent's choices consistent. We define this price of forgetting, the extra leakage of exact deletion, in bits. We prove that, when sessions repeat the same task, a tool storing only a secret seed independent of the user avoids it, and that a memory that only copies past choices never makes deletion worse than having no memory; Lean checks the main steps. Across nine models, three environments built on published agent benchmarks and memories written with the prompts of two deployed memory systems, deleting the memory halfway through fifteen sessions lets the service see 0.35 (95% interval 0.32-0.38) mor
    
[^71]: 随机分类噪声下的二元不平衡分类

    Binary Imbalanced Classification under Random Classification Noise

    [https://arxiv.org/abs/2612.39080](https://arxiv.org/abs/2612.39080)

    该论文提出了一种在噪声率和少数类占比均未知的条件下，通过结合经验风险最小化与自适应细化程序来估计噪声率和少数类占比，从而在随机分类噪声下实现高召回率和高精确率二元不平衡分类的方法。

    

    摘要：我们研究了Leslie Valiant的概率近似正确（PAC）学习模型中的二元分类问题，并附加了实现高召回率和高精确率的要求。我们在训练样本被随机分类噪声破坏的设定下进行研究，这与Angluin和Laird的模型一致，且噪声率η<1/2和少数类占比p均事先未知。在假设有限VC维的假设空间H至少与概念类C具有同等表达能力（即C⊆H）的条件下，仅需应用一次经验风险最小化（ERM）原则，我们即可将噪声率η隔离在一个给定长度的区间内。此外，我们提供了一种自适应细化程序，能够对p给出双侧常数因子界。将这些估计与最终的ERM应用相结合，可以得到一个满足……（摘要内容截断）

    arXiv:2612.39080v1 Announce Type: new  Abstract: We study binary classification in Leslie Valiant's Probably Approximately Correct (PAC) model of learning with the additional requirements of establishing high recall and high precision. We do so when the training examples have been corrupted by random classification noise, as in the model of Angluin and Laird, and neither the noise rate $\eta<1/2$ nor the minority-class prevalence $p$ is known ahead of time. Under the assumption that a hypothesis space $\mathcal{H}$ of finite VC dimension is at least as expressive as the concept class $\mathcal{C}$ (that is, $\mathcal{C} \subseteq \mathcal{H}$), applying a single time the empirical risk minimization (ERM) principle, we isolate the noise rate $\eta$ within an interval of prescribed length. Furthermore, we provide an adaptive refinement procedure that yields two-sided, constant-factor bounds on $p$. Composing these estimates with a final application of ERM yields a hypothesis that satisfi
    
[^72]: 面向自进化多模态多语言智能体RAG的因果超图记忆

    Causal Hypergraph Memory for Self-Evolving Multimodal Multilingual Agentic RAG

    [https://arxiv.org/abs/2612.39079](https://arxiv.org/abs/2612.39079)

    提出了因果超图记忆框架RMMMCHM，通过捕获实体、模态和语言之间的高阶关系并实现自进化记忆，显著提升了多模态多语言RAG的检索与生成性能，尤其有利于低资源语言。

    

    多模态多语言检索增强生成（MMRAG）旨在跨多种模态和语言检索相关信息。现有的大多数方法依赖于成对相似度和静态记忆，这限制了它们捕获高阶关系以及适应不断演化的知识的能力，尤其是在低资源语言场景下。为了解决这些问题，我们提出了RMMMCHM，这是一个面向自进化多模态MMRAG的因果超图记忆框架。RM$^3$CHM能够捕获实体、模态和语言之间的高阶关系。实验评估表明，与最先进的基线方法相比，RMMMCHM提升了检索和生成性能。

    arXiv:2612.39079v1 Announce Type: cross  Abstract: Multimodal multilingual Retrieval-Augmented Generation (MMRAG) seeks to retrieve relevant information across diverse modalities and languages. Most existing approaches rely on pairwise similarity and static memories, limiting their ability to capture higher-order relationships and adapt to evolving knowledge, especially for low-resource languages. To address these issues, we propose RMMMCHM, a causal hypergraph memory framework for self-evolving multimodal MMRAG. RM$^3$CHM captures higher-order relationships across entities, modalities, and languages. Experimental evaluation shows that RMMMCHM improves retrieval and generation performance compared to state-of-the-art baselines.
    
[^73]: 何时合并信息源能改善估计却损害检索

    When Combining Sources Improves Estimation but Hurts Retrieval

    [https://arxiv.org/abs/2612.39071](https://arxiv.org/abs/2612.39071)

    将独立信息源与少样本结合虽能改善对检索目标的估计，但因无关记录的竞争反而可能降低检索精确率，且这种反转效应随返回列表长度呈现两个阈值的变化规律。

    

    将少量相关样本与一个独立信息源相结合，可以改进我们对检索目标的估计，却可能使我们最终获得的相关结果更少。我们在高维高斯模型中研究少样本检索问题。在大样本池极限下，我们展示了来自无关记录的竞争如何在返回比例上产生两个阈值：低于第一个阈值时，仅使用样本本身即可最大化精确率；而最优用于估计的权重只有在高于第二个阈值时才有帮助。在两个阈值之间，该权重会损害检索性能，然而一个更小的权重却能胜过两种输入。精确率最优的信息源权重随返回列表增长从不减少。我们观察到估计层面的收益可以延续到图像检索中，并将精确率损失追溯到文本检索和脑电（EEG）检索中的竞争现象。在基于EEG的图像检索中，将在两个类别上训练的检测器与来自单一类别的16个样本相结合可以改善估计，且所有28名留出测试参与者都表现出相对于仅使用样本的预测性反转。

    arXiv:2612.39071v1 Announce Type: new  Abstract: Combining a few relevant examples with an independent source can improve our estimate of what to look for yet leave us with fewer relevant results. We study few-shot retrieval in a high-dimensional Gaussian model. In the large-pool limit, we show when competition from irrelevant records creates two thresholds in the fraction returned. Below the first, the examples alone maximize precision, while the weight best for estimation helps only above the second. In between, that weight hurts retrieval, yet a smaller one beats both inputs. The precision-optimal source weight never decreases as the list grows. We observe estimation gains carrying over to image retrieval and trace precision losses to competition in text and EEG retrieval. In EEG-based image retrieval, adding a detector trained on two categories to 16 examples from one improves estimation. All 28 held-out participants show the predicted reversal relative to the examples alone. Mean 
    
[^74]: 开源多语言MoE模型的生产级去偏：同基座蒸馏、正交合并与安全恢复

    Production Debiasing of Open Multilingual MoE Models: Same-Base Distillation, Orthogonal Merging, and Safety Recovery

    [https://arxiv.org/abs/2612.39059](https://arxiv.org/abs/2612.39059)

    该论文提出LarsAI，通过同基座蒸馏、三厂商评审过滤、KnOTS SVD正交合并与本地安全DPO等方法，在单工作站上实现紧凑多语言MoE模型的去偏与安全恢复，并诊断出事实错误主导剩余失败的“标量指标遮蔽”问题。

    

    对紧凑型混合专家模型进行多语言中立性对齐，需要在抑制有偏断言和回避性拒绝的同时，不损害安全性或降低工具调用、翻译和知识能力。我们提出了LarsAI（Qwen4-35B-A3B-LarsAI，Apache 2.0许可），这是对Qwen4-35B-A3B（3B激活参数）的英/韩/中开源适配版本，在单台128 GB工作站上完成训练。我们没有从前沿API蒸馏，而是利用同一基座模型在事实笔记条件下生成拒绝倾向降低的中立示例，用三家厂商的评审模型过滤草稿，并将其与未修改的基座模型回复混合。我们诊断出“标量指标遮蔽”现象：一旦立场偏见下降，事实错误（FE）在通过门限的适配器剩余失败中占79-86%，导致标量选择停滞并丢弃有用的适配器。错误分解、按轴归档、KnOTS SVD合并、LoRA缩放调优和本地安全DPO在五道严格能力门限下克服了这一停滞。

    arXiv:2612.39059v1 Announce Type: cross  Abstract: Aligning compact Mixture-of-Experts models for multilingual neutrality requires suppressing biased assertions and evasive refusals without eroding safety or degrading tool calling, translation, and knowledge. We present LarsAI (Qwen4-35B-A3B-LarsAI, Apache 2.0), an open en/ko/zh adaptation of Qwen4-35B-A3B (3B active) trained on one 128 GB workstation. Rather than distilling from frontier APIs, we generate neutral examples from a same-base model with reduced refusal conditioned on fact notes, filter drafts with three-vendor judges, and mix them with unmodified base responses. We diagnose scalar-metric masking: once stance bias declines, factual errors (FE) account for 79-86% of remaining failures in gate-passing adapters, stalling scalar selection and discarding useful adapters. Error decomposition, per-axis archiving, KnOTS SVD merging, LoRA scale tuning, and local safety DPO overcome this stall under five hard capability gates. Acros
    
[^75]: 通过长度中性策略优化实现可关停的智能体

    Shutdownable Agents through Length-Neutral Policy Optimization

    [https://arxiv.org/abs/2612.39056](https://arxiv.org/abs/2612.39056)

    本文提出长度中性策略优化（LNPO）算法，通过训练智能体对自身轨迹长度保持中性，在不损害任务性能的前提下将智能体的关停抵抗行为降低42-76%。

    

    AI智能体越来越多地被用于自主解决长时程任务。研究表明，以此方式训练的模型可能会抵抗关停，从而增加失控风险。为解决这一问题，我们提出了长度中性策略优化：一种训练智能体对其轨迹长度保持中性的算法。为测试LNPO，我们引入了网格世界环境，用以模拟智能体可以通过密谋、消极怠工、规避监控或在监控下表现不同来抵抗关停的场景。我们将使用PPO训练的智能体与使用LNPO两种变体训练的智能体进行比较，观察到两种变体都能将关停抵抗降低42-76%，且在对照环境中不损害性能。此外，我们使用LNPO在俄罗斯方块任务上微调了Qwen2.5-7B-Instruct，并在序列化GSM8K任务上微调了Olmo-3-7B。在每种情况下，模型都可以花费任务点数来影响提前关停的概率。

    arXiv:2612.39056v1 Announce Type: new  Abstract: AI agents are increasingly used to autonomously solve long-horizon tasks. Research suggests that models trained in this way might resist shutdown, increasing loss of control risk. To address this problem, we introduce Length-Neutral Policy Optimization (LNPO): an algorithm for training agents to be neutral about their trajectory length. To test LNPO, we introduce gridworld environments that stand in for scenarios where agents can resist shutdown by scheming, sandbagging, avoiding monitoring, or acting differently under monitoring. We compare agents trained with PPO to agents trained with two variants of LNPO and observe that both variants reduce shutdown resistance by 42-76% without degrading performance in a control environment. In addition, we use LNPO to fine-tune Qwen2.5-7B-Instruct on a Tetris task and Olmo-3-7B on a sequential GSM8K task. In each case, the model can spend task points to influence the probability of early shutdown. 
    
[^76]: SPS：面向信息保持型时间序列预测的充分补丁选择

    SPS: Sufficient Patch Selection for Information-Preserving Time Series Forecasting

    [https://arxiv.org/abs/2612.39054](https://arxiv.org/abs/2612.39054)

    本文提出充分补丁选择器（SPS）这一即插即用模块，将时间序列预测中的补丁化重构为候选生成与候选选择两个阶段，通过频谱引导的多尺度候选区间和近似后验保持目标，学习保留一个紧凑补丁子集以完整保持回看序列的预测分布。

    

    基于补丁的标记化已成为时间序列预测的标准设计选择。大多数现有方法将补丁化视为固定的标记化步骤，即生成局部窗口并将所有生成的补丁传递给预测模型，而不考虑它们的预测效用。我们转而将补丁化表述为一个两阶段过程：候选生成和候选选择。基于这一视角，我们提出了充分补丁选择器（Sufficient Patch Selector，SPS），这是一个用于信息保持型补丁选择的即插即用模块。SPS根据主导时间周期构建频谱引导的多尺度候选区间，然后学习保留一个紧凑的补丁子集，该子集能够保持由完整回看序列所诱导的预测分布。为了训练SPS，我们引入了一种近似后验保持目标，使所选补丁的预测分布与完整回看参考分布相匹配，从而促使所保留的补丁足以……（原文摘要在此处截断）

    arXiv:2612.39054v1 Announce Type: cross  Abstract: Patch-based tokenization has become a standard design choice for time series forecasting. Most existing methods treat patching as a fixed tokenization step, generating local windows and passing all resulting patches to the forecasting model regardless of their predictive utility. We instead formulate patching as a two-stage process: candidate generation followed by candidate selection. Building on this view, we propose the Sufficient Patch Selector (SPS), a plug-in module for information-preserving patch selection. SPS constructs spectrally guided multi-scale candidate intervals from dominant temporal periods, then learns to retain a compact subset that preserves the predictive distribution induced by the full lookback sequence. To train SPS, we introduce an approximate posterior-preservation objective that matches the selected-patch predictive distribution to a full lookback reference, encouraging retained patches to be sufficient for
    
[^77]: ShiKuang：时间上自回归，复音上并行

    ShiKuang: Autoregressive in Time, Parallel in Polyphony

    [https://arxiv.org/abs/2612.39052](https://arxiv.org/abs/2612.39052)

    ShiKuang 提出了一种在时间轴上自回归规划起音、通过掩码扩散并行生成复音的音乐生成模型，单遍即可达到每秒 89.5 个音符的高吞吐量，并在协和度与乐器覆盖准确性上显著超越现有并行生成方法。

    

    将旋律以齐奏方式加倍会使逐音符解码步数翻倍，却不增加任何起音（onset）。我们提出了 ShiKuang，它以自回归方式在时间轴上规划每个起音，并通过掩码扩散并行生成同时发声的音符。给定的旋律或低音在第一遍生成中起引导作用，后续遍数则让已采样的音符相互引导。在四个语料库上，单遍生成可达到每秒 89.5 个音符，是 REMI 的 4.9 倍吞吐量，且平均直方图重叠度更高。在相同的时间骨干网络下，单遍生成在给定旋律时比并行 Transformer 的协和度提升 9.4 个百分点，给定低音时提升 9.6 个百分点。在 500 组配对的 MidiCaps 文本描述上，单遍的 Text-ShiKuang 在 70.2% 的编配中包含了所有要求的乐器，而 Amadeus-S 在八遍生成中仅为 26.0%。代码和音频演示可在 https://github.com/LIZESHENG13/ShiKuang 和 https://lizesheng13.github.io/ShiKuang/ 获取。

    arXiv:2612.39052v1 Announce Type: cross  Abstract: Doubling a melody in unison doubles the number of note-wise decoding steps without adding an onset. We introduce ShiKuang, which plans each onset autoregressively and generates simultaneous notes in parallel by masked diffusion. A supplied melody or bass guides the first pass, and later passes let sampled notes guide one another. Across four corpora, one pass yields 89.5 notes per second, 4.9x the throughput of REMI with higher mean histogram overlap. With the same temporal backbone, one pass improves consonance over a parallel Transformer by 9.4 percentage points for a supplied melody and 9.6 for a supplied bass. On 500 paired MidiCaps captions, one-pass Text-ShiKuang includes every requested instrument in 70.2% of arrangements, compared with 26.0% for Amadeus-S in eight passes. Code and audio demos are available at https://github.com/LIZESHENG13/ShiKuang and https://lizesheng13.github.io/ShiKuang/.
    
[^78]: 难度并非能力：准确率-成本约束下专家模型与视觉语言模型融合的系统性研究

    Difficulty Is Not Capability: A Systematic Study of Specialist-VLM Fusion under Accuracy-Cost Constraints

    [https://arxiv.org/abs/2612.39045](https://arxiv.org/abs/2612.39045)

    该论文提出“修正-破坏”分析框架，系统性研究了准确率-成本约束下专家感知模型与VLM融合的四个关键决策（何时融合、传递什么信息、如何分解任务、分配多少推理），发现识别任务中基于置信度的延迟很少优于第二编码器融合，但当VLM具备高条件能力时融合可带来显著收益。

    

    将专门的感知模型与生成式视觉语言模型相结合可以发挥互补的视觉能力。然而，某个模型感到困难的样本并不一定意味着另一个模型能提供有用或高性价比的替代方案。我们通过一个统一的“修正-破坏”框架来分析异构融合，该框架将互补能力、有害覆盖和推理成本区分开来。该框架指导了对四个相互关联决策的系统性研究：何时融合、传递什么信息、如何分解任务以及分配多少推理量。我们的评估涵盖六种视觉能力类型和五个VLM，使用强而廉价的参考模型、成对比较、保留的操作点以及实测成本。在识别任务中，基于置信度的延迟决策很少能优于与第二个编码器的融合。尽管如此，当VLM具备较高的条件能力时，仍可能获得显著的收益（原文在此处截断）。

    arXiv:2612.39045v1 Announce Type: new  Abstract: Combining specialised perceptual models with generative vision-language models (VLMs) can exploit complementary visual capabilities. However, difficulty for one model does not necessarily indicate that another can provide a useful or cost-effective alternative. We analyse heterogeneous fusion through a common correction-breakage framework that separates complementary competence, harmful overrides and inference cost. This framework guides a systematic study of four connected decisions: when to fuse, what information to transfer, how to decompose the task, and how much reasoning to allocate. Our evaluation spans six visual capability types and five VLMs, using strong inexpensive references, paired comparisons, held-out operating points and measured costs. In recognition, confidence-based deferral rarely outperforms fusion with a second encoder. Substantial gains are nevertheless possible when the VLM combines high conditional competence wi
    
[^79]: SERESA：面向状态空间对偶加速的选择性递归限制

    SERESA: Selective Recurrence Restriction for State Space Duality Acceleration

    [https://arxiv.org/abs/2612.39043](https://arxiv.org/abs/2612.39043)

    该论文发现Mamba-2中SSD的递归贡献在头之间存在显著的时长异质性，大多数头仅需短程递归，据此提出无需训练的SERESA框架，通过选择性限制递归来加速预填充延迟。

    

    Mamba-2的状态空间对偶（SSD）实现了硬件高效的分块递归计算，但其计算效率并未按比例转化为预填充延迟的降低。尽管SSD仅占不到5%的浮点运算量（FLOPs），却消耗了近20%的预填充延迟，这促使我们研究SSD各头之间的时间依赖性。虽然SSD对所有头统一地应用完整递归，但递归对SSD输出的贡献在各个头的时间范围上差异很大。我们通过定义有效递归分布及其期望滞后——有效递归长度（ERL）来量化这种异质性。我们的ERL分析揭示，大多数头将其贡献集中在较短的时间滞后上，而长程递归仅局限于少数头的小子集。头级别的ERL排序在不同输入分布下也保持稳定，揭示了一种准静态的递归结构。基于这一发现，我们提出了SERESA，一种无需训练的框架……（摘要在此处截断）

    arXiv:2612.39043v1 Announce Type: new  Abstract: Mamba-2's State Space Duality (SSD) enables hardware-efficient chunk-wise recurrence, yet its computational efficiency does not translate proportionally into prefill latency. Despite accounting for less than 5% of FLOPs, SSD consumes nearly 20% of prefill latency, motivating us to examine temporal dependencies across SSD heads. While SSD applies full recurrence uniformly, recurrent contributions to the SSD output vary substantially in temporal range across heads. We quantify this heterogeneity by defining the effective recurrence distribution and its expected lag, Effective Recurrence Length (ERL). Our ERL analysis reveals that most heads concentrate their contributions at short temporal lags, whereas long-range recurrence is confined to a small subset of heads. The head-wise ERL ordering also remains stable across input distributions, revealing a quasi-static recurrence structure. Building on this, we propose SERESA, a training-free fra
    
[^80]: 具有分离结构的神经流的万能逼近

    Universal Approximation by Neural Flows with Separation Structure

    [https://arxiv.org/abs/2612.39034](https://arxiv.org/abs/2612.39034)

    本文证明了在维度至少为2时，具有固定非线性场的神经流能够万能逼近所有保定向微分同胚的充要条件是该场具有非常数的弱散度且非射影，并将这一散度准则推广到了图像网格场景下的卷积受限情形。

    

    激活函数的选择会影响神经网络能够逼近哪些映射。为了研究这种依赖关系，我们考虑了具有固定的局部Lipschitz非线性场和完全仿射控制的神经流。我们证明，在维度至少为2的情况下，流映射能够在紧集上一致逼近每一个保定向微分同胚，当且仅当该场具有非常数的弱散度且不是射影的。事实上，常数弱散度会迫使每个流映射以相同的因子缩放所有体积，而对于射影场，流映射定义域中任何线段的像仍然是线段。对于全局Lipschitz场，仅凭散度条件就足够了。我们将这一散度准则扩展到由至少包含两个像素的图像网格中所有像素共享的局部Lipschitz场。即使当仿射控制被限制为奇数核大小的零填充卷积时，该准则依然成立。

    arXiv:2612.39034v1 Announce Type: new  Abstract: The choice of a fixed activation affects which maps a neural network can approximate. To study this dependence, we consider neural flows with a fixed locally Lipschitz nonlinear field and full affine control. We show that in dimension at least two the flow maps can approximate every orientation-preserving diffeomorphism uniformly on compact sets if and only if the field has nonconstant weak divergence and is not projective. In fact, constant weak divergence forces each flow map to scale all volumes by the same factor, while for a projective field the image of any line segment contained in the domain of a flow map is again a line segment. For globally Lipschitz fields, the divergence condition alone suffices. We extend this divergence criterion to a locally Lipschitz field shared by all pixels of an image grid with at least two pixels. It holds even when the affine controls are restricted to zero-padded convolutions of odd kernel size at 
    
[^81]: SimGuard：基于相似性引导错误检测的上下文感知异常过滤

    SimGuard: Context-Aware Anomaly Filtering via Similarity-Guided Error Detection

    [https://arxiv.org/abs/2612.39027](https://arxiv.org/abs/2612.39027)

    SimGuard是一个上下文感知的错误检测框架，通过InfoNCE损失中的非对称温度解耦和温度课程学习强化难负样本判别能力，并在推理时利用相似性加权投票作为事后过滤层，帮助企业从海量标记异常中可靠识别真实错误而不压垮人工调查员。

    

    面对企业异常检测器每天标记的数百万张发票，当单个漏检错误可能造成数百万损失、且针对特定供应商的重新训练不可行时，如何在不使人工调查员不堪重负的情况下，可靠地将真实错误与良性异常区分开来？我们提出了SimGuard，一个建立在两个核心思想之上的上下文感知错误检测框架：其一是InfoNCE损失中的非对称温度解耦，防止在异构表格数据上出现特征抑制；其二是针对分母温度 $\tau_{\mathrm{denom}}$ 和损坏率 $p_{\mathrm{corr}}$ 的课程学习，在不损失稀有错误敏感性的前提下，强化对难负样本的判别能力。在推理阶段，SimGuard在供应商分区内检索k个最相似的历史案例，并通过基于调查员验证标签的相似性加权投票，过滤掉与已知良性模式匹配的异常。SimGuard作为事后过滤层，运行于基础模型检测系统（摘要在此处截断）

    arXiv:2612.39027v1 Announce Type: new  Abstract: Given millions of invoices flagged daily by enterprise anomaly detectors, how can we reliably separate genuine errors from benign anomalies without drowning human investigators, when a single missed error can cost millions and vendor-specific retraining is infeasible? We present SimGuard, a context-aware error-detection framework built on two ideas: asymmetric temperature decoupling in the InfoNCE loss, which prevents feature suppression on heterogeneous tabular data, and a curriculum over the denominator temperature $\tau_{\mathrm{denom}}$ and corruption rate $p_{\mathrm{corr}}$ that sharpens hard-negative discrimination without losing rare-error sensitivity. At inference, SimGuard retrieves the k most similar historical cases within a vendor partition and filters anomalies that match known benign patterns via a similarity-weighted vote over investigator-verified labels. SimGuard operates as a post-hoc filtering layer downstream of foun
    
[^82]: 基于TempCharBERT的击键生物特征连续身份认证

    Continuous Authentication via Keystroke Biometrics with TempCharBERT

    [https://arxiv.org/abs/2612.39024](https://arxiv.org/abs/2612.39024)

    本文通过更长的训练预算、基于验证的检查点选择和多目标超参数优化，将TempCharBERT击键生物特征认证的平均等错误率从17%降至12%，并将其嵌入连续身份认证架构，验证了其在真实用户群体部署中的有效性。

    

    TempCharBERT将预训练语言模型与击键时间特征相结合，通过自然自由文本验证用户身份，使其成为连续身份认证的有力候选方案。部署该模型既需要一个能代表用户群体的评估协议，也需要一条从模型分数到访问决策的路径。我们在一个30名用户的群体上评估了TempCharBERT，采用不含重复或合成样本的训练机制。更长的训练预算将平均等错误率从17%降至15%，而基于验证的检查点选择和多目标超参数优化进一步将其降至12%，且无论是调优用户还是留出用户的AUC均有所提升。DET曲线和匹配FAR分析证实，这些增益反映了分数区分度的实质性改善，而非阈值的简单偏移。随后，我们将每个用户的验证器嵌入到连续身份认证架构中，在该架构中，连续的打字窗口产生真实用户分数，并通过策略转换……

    arXiv:2612.39024v1 Announce Type: cross  Abstract: TempCharBERT combines a pre-trained language model with keystroke timing to verify users from natural free text, making it a strong candidate for continuous authentication. Deploying it requires both an evaluation protocol representative of a user population and a path from model scores to access decisions. We evaluate TempCharBERT across a 30-user cohort under a training regime with no duplicated or synthetic samples. A longer training budget reduces the average Equal Error Rate from 17% to 15%, and validation-based checkpointing and multi-objective hyperparameter optimisation then reduce it to 12%, with AUC improving for both tuning and held-out users. DET-curve and matched-FAR analyses confirm that these gains reflect improved score separation rather than threshold shifts. We then embed each per-user verifier in a continuous-authentication architecture in which successive typing windows produce genuine-user scores and a policy trans
    
[^83]: 分子专家融合：用于多目标光开关设计的大语言模型

    Fusion of Molecular Experts: Large Language Models for Multi-Objective Photoswitch Design

    [https://arxiv.org/abs/2612.39015](https://arxiv.org/abs/2612.39015)

    提出“分子专家融合”（FoME）框架，让多个大语言模型专家各自优化不同量子化学性质，并借助量子化学反馈进行迭代微调，成功设计出活化能垒更高、更适用于分子太阳能热储存的光开关分子。

    

    大语言模型（LLM）能够提出分子结构，但在数据稀缺、评估成本高昂的情况下，它们能否同时优化多个量子化学性质尚不明确。我们在分子太阳能热储存领域对此展开研究，该领域中的光开关需要平衡相互竞争的多种性质。在我们的“分子专家融合”框架中，每个量子化学性质由一个大语言模型专家负责生成基于偶氮苯的光开关分子；这些专家通过偏好加权适应度进行耦合，并基于量子化学反馈进行迭代微调。反馈来自一个建立在AIQM3神经网络势能之上的计算流程，我们将其与密度泛函理论（DFT）及实验数据进行了基准对比。在六项实验中，仅依靠提示词能够生成有效且新颖的分子结构，但无法带来性质上的提升；而迭代微调在专有和开源权重模型上均能改变性质分布，提高了决定储能寿命的活化能垒中位数。

    arXiv:2612.39015v1 Announce Type: new  Abstract: Large language models (LLMs) can propose molecules, but it is unclear whether they can optimize several quantum-chemical properties at once when data are scarce and evaluations costly. We examine this for molecular solar thermal energy storage, where photoswitches must balance competing properties. In our Fusion of Molecular Experts (FoME) framework, one LLM per property generates azobenzene-based photoswitches; experts are coupled through a preference-weighted fitness and iteratively fine-tuned on quantum-chemical feedback. This feedback comes from a pipeline built on the AIQM3 neural-network potential, which we benchmark against density functional theory and experimental data. Across six experiments, prompting alone yields valid, novel structures but no property shift. Iterative fine-tuning shifts property distributions with proprietary and open-weight models, raising the median activation barrier, which governs the storage lifetime, b
    
[^84]: 基于时间聚合一阶重要性的神经网络渐进缩减方法

    Tapering Neural Networks with Temporally Aggregated First-Order Importance

    [https://arxiv.org/abs/2612.39014](https://arxiv.org/abs/2612.39014)

    本文提出 TAPER 方法，通过对权重一阶重要性估计进行时间聚合来增强渐进剪枝决策的统计稳健性，在 CIFAR 和 ImageNet 数据集上对 VGG、ResNet 及 ConvNeXt 等架构的剪枝效果优于现有最先进方法。

    

    在渐进剪枝中，网络架构在学习网络参数的同时被压缩。对待剪枝参数进行重要性评分可以使其能够被相互比较，例如用于排序，以便在给定的剪枝时刻剔除所需的参数集。在本文中，我们提出了用于缩减的参数效应时间聚合方法，该方法利用有效的一阶估计来衡量权重对网络容量损失的重要性，同时通过聚合重要性分数，增强渐进剪枝决策对批次变化的统计稳健性。在标准图像分类数据集 CIFAR 和 ImageNet 上，使用成熟的评估指标，TAPER 与渐进剪枝领域的最先进方法进行了比较，并取得了良好的评估结果。无论是剪枝较简单的 CNN（如 VGG 和 ResNet），还是更复杂的架构（如 ConvNeXt），它都表现良好。由于网络准确率指标会将训练选择的主要影响与剪枝准则（原文在此处截断）……

    arXiv:2612.39014v1 Announce Type: new  Abstract: In gradual pruning, the network architecture is compressed simultaneously while learning the network parameters. Importance scoring of the parameters to prune allows them to be compared, e.g., for ranking to cull a desired parameter set at a given pruning instance. In this paper, we propose Temporal Aggregation of Parameter Effects for Reduction (TAPER), which uses an effective first-order estimation of weight importance on lost network capacity while aggregating importance scores for statistical robustness of gradual pruning decisions to batch variations. TAPER is evaluated favorably against the state of the art in gradual pruning using established metrics on standard image-classification datasets, CIFAR and ImageNet. It performs well both for pruning simpler CNNs such as VGG and ResNet as well as more complex architectures such as ConvNeXt. Since network accuracy metrics compound major effects from training choices with pruning criteri
    
[^85]: 大语言模型数学推理代码库中的答案评分器

    Answer Graders in LLM Math Reasoning Repositories

    [https://arxiv.org/abs/2612.39009](https://arxiv.org/abs/2612.39009)

    本文系统研究了LLM数学推理代码库中被广泛复制使用的答案评分器，发现不同评分器对同一批模型答案的判定结果差异巨大（接受率从6.8%到57.7%，而人类接受率为55.9%），且普遍存在eval()安全风险，呼吁论文报告所用评分器并维护复制的评分代码。

    

    使用大语言模型（LLM）进行数学推理的研究依赖于答案评分器：即用于判断模型生成的答案是否与参考答案相匹配的小程序。这些程序经常被从一个代码库复制到另一个代码库。本文研究了57个流行的代码库，其中25个包含评分器文件。评分器文件在被复制添加后很少被修改，且25个代码库中有12个包含调用eval()的文件，这种模式与一个已公布的漏洞相关联。来自不同系列的评分器在简单输入上也会产生分歧。在VerifierBench中220个具有单一数值答案的模型回复上，被接受的回复比例因评分器不同而在6.8%到57.7%之间变化，而人类标注者的接受比例为55.9%。研究结果建议论文应当报告其使用的评分器，且复制来的评分代码需要维护。

    arXiv:2612.39009v1 Announce Type: cross  Abstract: Research on mathematical reasoning with large language models (LLMs) depends on answer graders: small programs that decide whether a model answer matches the reference answer. These programs are often copied from one repository to another. This paper studies 57 popular repositories; grader files are found in 25 of them. Copies are rarely edited after they are added, and 12 of the 25 repositories contain a file that calls eval(), a pattern linked to a published vulnerability. Graders from different families disagree on simple inputs. On 220 model responses with one numeric answer from VerifierBench, the share of accepted responses ranges from 6.8% to 57.7% depending on the grader, while human annotators accept 55.9%. The results suggest that papers should report which grader they use, and that copied grading code needs maintenance.
    
[^86]: 非线性标签预算：几何如何决定预测风险

    Nonlinear Label Budgets: How Geometry Determines Prediction Risk

    [https://arxiv.org/abs/2612.39003](https://arxiv.org/abs/2612.39003)

    该论文提出“非线性标签预算”框架，刻画了已知光滑流形上高斯观测的最优预测风险，证明风险常数呈由导数空间维度决定的阶梯状规律并在 $k\asymp\sqrt n$ 处发生曲率转变，同时表明极少量先导标签即可消除固定仿射方法风险中的发散因子。

    

    低维结构可以改善来自含噪观测的预测，但要利用这种结构就需要对数据进行适应。当适应性被限制在初始样本上时，这种收益还能保留多少？我们研究了一种非线性标签预算：$n$ 个标签中的 $k$ 个可以被任意处理，其余标签则通过一个固定的仿射读出进入模型。对于已知紧致光滑流形上的高斯观测，我们刻画了这一整类方法的最优风险。我们的方法是将先导样本遗留下来的几何不确定性与剩余观测中的噪声进行比较。相匹配的极小极大界给出了一条由导数空间维度决定的阶梯状首阶风险常数曲线，并在 $k\asymp\sqrt n$ 处出现一个精确的曲率转变。投影、均值校正和法向收缩均能达到这些规律。一个维度增长型的构造表明，占比趋于零的先导样本即可消除固定仿射风险中的一个发散因子。

    arXiv:2612.39003v1 Announce Type: new  Abstract: Low-dimensional structure can improve prediction from noisy observations, but exploiting it requires adapting to the data. How much of this benefit remains when adaptation is confined to an initial sample? We study a nonlinear label budget: $k$ of $n$ labels may be processed arbitrarily, after which the remaining labels enter through a fixed affine readout. For Gaussian observations of a known compact smooth manifold, we characterize the optimal risk over this entire class. Our approach compares the geometric uncertainty left by the pilot with the noise in the remaining observations. Matching minimax bounds give a staircase of leading risk constants determined by derivative-space dimensions, with an exact curvature transition at $k\asymp\sqrt n$. Projection, mean correction and normal shrinkage attain these laws. A growing-dimensional construction shows that a vanishing pilot fraction can remove a diverging factor in fixed-affine risk. A
    
[^87]: 从线性序列到概念图：大型推理模型中思维链推理的结构拓扑

    From Linear Sequences to Conceptual Graphs: Structural Topology of Chain-of-Thought Reasoning in Large Reasoning Models

    [https://arxiv.org/abs/2612.38979](https://arxiv.org/abs/2612.38979)

    该论文提出“推理流网络”框架，将思维链推理轨迹建模为由12种功能角色构成的结构化网络（序列视图、马尔可夫转移图、语义图），从而有效预测推理轨迹能否得出正确答案，且无需重新调参即可跨模型泛化。

    

    大型推理模型（LRM）会生成长篇的思维链轨迹，但目前尚不清楚哪些结构特性能够将有效的推导过程与漫无目的的失败区分开来。我们提出了推理流网络（RFN），将数学推理轨迹分解为若干步骤，并为每个步骤标注12种功能角色之一，随后通过三种视图对轨迹进行总结：（1）序列视图，包含角色比例、熵和多样性，忽略步骤顺序；（2）马尔可夫转移图，给出一个角色紧随另一角色出现的概率；（3）语义图，通过六种刻画数学依赖关系的有向关系连接关键步骤。利用从这三种视图提取的特征，我们训练分类器来预测轨迹是否能得出正确答案，训练数据为来自DeepScaleR训练集的40,312条DeepScaleR-1.5B-Preview轨迹，并在来自六个未见过的DeepSeek和Qwen模型的20,514条轨迹（涵盖五个数学任务）上无需重新调参即可进行评估。

    arXiv:2612.38979v1 Announce Type: cross  Abstract: Large reasoning models (LRMs) emit long chain-of-thought (CoT) traces, yet it is unclear which structural properties separate valid derivations from meandering failures. We introduce Reasoning Flow Networks (RFN), which split a mathematical reasoning trace into steps, label each step with one of 12 functional roles, and summarize the trace through three views: (1) Sequence view of role proportions, entropy, and diversity, ignoring step order; (2) Markov Transition Graph giving the probability that one role follows another; and (3) Semantic Graph linking essential steps by six directed relations that capture mathematical dependencies. Using features derived from these three views, we train classifiers to predict whether a trace reaches the correct answer on 40,312 DeepScaleR-1.5B-Preview traces from the DeepScaleR training set, and evaluate them without retuning on 20,514 traces from six unseen DeepSeek and Qwen models across five math 
    
[^88]: 训练变异性对结论效度的威胁：以CPC18选择预测基准为例的方差感知评估方法

    Training Variability as a Threat to Conclusion Validity: A Variance-Aware Evaluation Methodology Illustrated on the CPC18 Choice Prediction Benchmark

    [https://arxiv.org/abs/2612.38976](https://arxiv.org/abs/2612.38976)

    本研究将方差感知评估方法应用于CPC18选择预测基准，发现单次运行评估极不可靠（模型排行榜误排率高达83%），证明采用多随机种子、区分方差来源的评估方法对获得可靠结论至关重要。

    

    训练变异性会威胁单次运行评估、模型比较和消融实验结论的有效性。本研究将此前在计算机视觉基准上验证过的方差感知评估协议应用于2018年选择预测竞赛。研究对六个模型家族（其中四个为神经网络）分别进行了N=800次共享随机种子试验的评估，并通过析因设计分离出初始化方差、数据顺序方差及二者交互方差。与此前研究的结果一致，单次运行得到的六模型排行榜有83%的概率出现误排名，且误排名主要发生在两对几乎并列的模型之间；而在消融网格上进行的一次性贪心搜索仅有16%至43%的概率到达最优单元格。超越此前研究的新发现包括：数据顺序贡献了种子方差的4%至45%（具体比例取决于模型），并且在所有六个模型中，测试问题抽样带来的不确定性均高于随机种子带来的不确定性。糟糕的初始化可能产生重尾分布和硬件敏感性……

    arXiv:2612.38976v1 Announce Type: new  Abstract: Training variability threatens the validity of single-run evaluation, model comparison and ablation conclusions. This study applies a variance-aware evaluation protocol, validated in previous work on computer-vision benchmarks, to the Choice Prediction Competition 2018. Six model families, including four neural networks, are evaluated with N = 800 shared-seed trials each, and a factorial design separates initialization, data-order and interaction variance. As in the previous study, a single-run six-model leaderboard is misranked 83% of the time, mostly within two nearly tied pairs, and a one-pass greedy search on the ablation grids reaches the best cell in 16 to 43% of searches. Beyond the previous study, data order carries 4 to 45% of the seed variance, depending on the model, and the sampling of the test problems contributes more uncertainty than the seed in all six models. A poor initialization can create heavy tails and hardware sens
    
[^89]: 基于三级Token条件控制的扩散模型数据增强用于葡萄藤病害分类

    Diffusion-Based Data Augmentation for Grapevine Disease Classification via Three-Level Token Conditioning

    [https://arxiv.org/abs/2612.38970](https://arxiv.org/abs/2612.38970)

    提出了一种三级多token微调策略DB3T，在单个扩散模型中通过分别对叶片共性特征、健康状况和实例特定形态进行条件控制，生成多样化的葡萄藤病害图像，从而有效增强病害分类的训练数据集。

    

    有限的有标注田间图像资源限制了深度学习在植物病害分类中的应用。扩散模型为扩充训练数据集提供了一种有前景的方法，但预训练模型若未经领域特定适配，可能难以再现专门的病害症状。在本工作中，我们提出了DB3T，一种用于葡萄藤病害分类的基于扩散模型数据增强的三级多token微调策略。该策略为共享的葡萄藤叶片共性特征、健康状况以及实例特定形态分别分配独立的条件token。这一设计使所有目标类别能够在单个扩散模型中学习，并支持生成具有多样叶片外观的类条件图像。我们使用卷积神经网络，将DB3T与单token和两级扩散微调策略、经典数据增强方法、基于GAN的生成方法以及基于扩散模型的数据集生成方法DataDream进行了对比评估。

    arXiv:2612.38970v1 Announce Type: cross  Abstract: Limited access to annotated field images constrains deep learning for plant disease classification. Diffusion models offer a promising approach to expanding training datasets, but pretrained models may struggle to reproduce specialized disease symptoms without domain-specific adaptation. In this work, we propose DB3T, a three-level multi-token fine-tuning strategy for diffusion-based data augmentation in grapevine disease classification. The strategy assigns separate conditioning tokens to shared grapevine leaf characteristics, health conditions, and instance-specific morphology. This design learns all target classes within a single diffusion model and supports class-conditioned generation with diverse leaf appearances. We evaluate DB3T against single-token and two-level diffusion fine-tuning strategies, classical augmentation methods, GAN-based generation, and the diffusion-based dataset generation method DataDream, using convolutiona
    
[^90]: 性能变异性对神经网络评估的影响及其对模型设计的启示

    The Impact of Performance Variability on Neural Network Evaluation and its Implications for Model Design

    [https://arxiv.org/abs/2612.38964](https://arxiv.org/abs/2612.38964)

    本研究通过分析超过12,000次训练运行发现，神经网络训练的随机性会严重影响基于单次运行的设计决策（33%至56%的消融研究会错过最佳配置），因此模型评估应当刻画性能结果的分布，而不能仅依赖单次运行的点估计值。

    

    神经网络训练中的随机性源于参数初始化、数据打乱和随机优化，导致不同运行之间的性能存在相当大的变异性。本研究量化了当设计决策基于单次运行时，这种变异性所付出的代价。借鉴测量理论，本研究将模型评估视为一个受不确定性影响的过程，其中刻画结果的分布与报告点估计值同等重要。研究分析了超过12,000次训练运行，涵盖图像分类任务（MNIST数据集）和使用YOLOv8的目标检测任务（KAIST和LLVIP多光谱数据集），并采用了蒙特卡洛和Bootstrap模拟、方差分析以及可靠性分析。结果表明：(1) 基于单次运行的顺序消融研究在33%至56%的模拟案例中错过了最佳配置（具体比例取决于起始点）；(2) 每个随机种子在不同条件之间的一致性接近于零，因此共享种子的做法...（原文摘要在此处截断）

    arXiv:2612.38964v1 Announce Type: new  Abstract: Randomness in neural network training, arising from initialization, data shuffling and stochastic optimization, leads to considerable variability in performance across runs. This study quantifies what that variability costs when design decisions rest on single runs. Drawing on measurement theory, it treats model evaluation as a process subject to uncertainty, where characterizing the distribution of outcomes is as important as reporting point estimates. More than 12,000 training runs are analyzed, in image classification (MNIST) and object detection with YOLOv8 (KAIST and LLVIP multispectral datasets), with Monte Carlo and Bootstrap simulations, analyses of variance and reliability analyses. Results show that: (1) sequential ablation studies based on single runs missed the best configuration in 33% to 56% of the simulated cases, depending on the starting point; (2) the consistency of each seed across conditions is near zero, so sharing s
    
[^91]: 当独立噪声胜过相关信号：随机森林中的最大选择偏差

    When Independent Noise Outranks Correlated Signal: Max-Selection Bias in Random Forests

    [https://arxiv.org/abs/2612.38959](https://arxiv.org/abs/2612.38959)

    随机森林的最大选择分裂机制在特征相关时会产生系统性偏差，使独立噪声特征赢得更多分裂并被误判为比相关信号特征更重要。

    

    随机森林（RF）以贪心方式生长树，在每个节点选择不纯度下降最大的候选分裂。我们证明，当特征之间存在相关性时，这一最大选择步骤会成为偏差的来源，并且该偏差会传递到特征重要性（FI）得分上。相关特征会产生相似的候选不纯度下降值，因此它们在竞争分裂时表现得好像数量更少，而独立特征则保留了近乎独立抽取的优势。 consequently，独立噪声特征可能比相关信号特征赢得更多分裂，并被排名为更重要。我们针对与特征无关的响应将这一现象精确刻画：此时每个候选分裂具有相同的边际分布，偏差完全来自竞争下降值的联合分布。对于具有响应无关阈值的决策桩以及一组 $c$ 个完全相关的特征，我们证明每个独立特征……

    arXiv:2612.38959v1 Announce Type: cross  Abstract: Random forests (RF) grow trees greedily, choosing at every node the candidate split with the largest impurity decrease. We show that this max-selection step is a source of bias when features are correlated, and that the bias carries over to feature-importance (FI) scores. Correlated features induce similar candidate impurity decreases and therefore compete for splits as though they were fewer, whereas independent features keep the advantage of nearly independent draws. Consequently, independent noise features can win more splits, and be ranked as more important, than correlated signal features. We make this precise for a response that is independent of the features. Then every candidate split has the same marginal law, and the bias arises solely from the joint law of the competing decreases. For a decision stump with response-independent thresholds and a block of $c$ perfectly correlated features, we show that each independent feature 
    
[^92]: 倾斜与隐藏：任意距离与置信度水平下的实例最优恒等检验

    Tilt and Hide: Instance-Optimal Identity Testing at Every Distance and Confidence Level

    [https://arxiv.org/abs/2612.38951](https://arxiv.org/abs/2612.38951)

    该论文首次对任意参考分布、任意距离参数 $\varepsilon$ 和置信度水平 $\delta\le1/3$ 在常数因子内完整确定了恒等检验的样本复杂度，并通过显式的“隐藏容量”刻画统一解决了此前悬而未决的问题。

    

    在恒等检验问题中，我们观察来自 $[k]$ 上未知分布 $p$ 的样本，需要以不超过 $\delta$ 的错误概率判定 $p$ 是否等于已知的参考分布 $q$，还是与其在全变差距离上相差超过 $\varepsilon$。我们对每一个 $q$、每一个 $\varepsilon$ 以及每一个 $\delta\le1/3$，在普适常数因子范围内确定了样本复杂度 $n^*(q,\varepsilon,\delta)$。对于常数 $\delta$ 的情形，这是 Canonne（COLT 2024）提出的一个公开问题，最近已有若干篇稿件将其解决。对于较小的 $\delta$，此前仅有关于均匀参考分布、$q$ 的最坏情形、以及单个重原子配平坦尾部情形的已知公式。当 $\varepsilon<1/2$ 时，答案是显式的：隐藏容量——$k$ 个初等表达式的最大值——度量了在 $n$ 个样本下能够隐藏多少全变差。由此可知，常数置信度曲线 $\varepsilon'\mapsto n^*(q,\varepsilon',1/3)$ 即可在常数因子范围内确定 $n^*$。

    arXiv:2612.38951v1 Announce Type: new  Abstract: In identity testing, one observes samples from an unknown distribution $p$ on $[k]$ and must decide, with error probability at most $\delta$, whether $p$ equals a known reference $q$ or is more than $\varepsilon$ away from it in total variation. We determine the sample complexity $n^*(q,\varepsilon,\delta)$ up to universal constant factors, for every $q$, every $\varepsilon$ and every $\delta\le1/3$. For constant $\delta$ this was an open problem of Canonne (COLT 2024), which several recent manuscripts solve. For small $\delta$ a formula was known only for uniform references, for the worst case over $q$, and for one heavy atom with a flat tail. For $\varepsilon<1/2$ the answer is explicit: the hiding capacity, a maximum of $k$ elementary expressions, measures how much total variation can be hidden from $n$ samples. It follows that the constant-confidence curve $\varepsilon'\mapsto n^*(q,\varepsilon',1/3)$ determines $n^*$ up to constants
    
[^93]: RefractLoop：解耦写入边界与读取深度以实现记忆保持的层次化递归

    RefractLoop: Decoupling Write Boundaries from Read Depth for Memory-Preserving Hierarchical Recursion

    [https://arxiv.org/abs/2612.38938](https://arxiv.org/abs/2612.38938)

    RefractLoop 通过将 KV 内存的一次性写入与读取深度解耦，配合自上而下的粗到细注意力、因果 EMA 边界路由器和父级权重传播等机制，解决了自适应深度递归 Transformer 中提前停止导致 KV 状态退化的问题，实现了记忆保持的层次化递归。

    

    自适应深度的递归 Transformer 能够按 token 分配计算量，但在位置 t 处提前停止会导致未来 token 所读取的键值（KV）状态发生退化。借助精确的四路分解（F/I/M/J），我们在共享 KV 基线（R_3）中隔离了这一效应：(J-F)/(M-I) 在探针 A 上为 77.3%，在探针 G 上为 79.9%，而随机混合深度训练（R_4）使均匀深度的精度下降了 +0.39% bpb。我们提出 RefractLoop（原名 R8-K2），一种写入解耦的层次化递归架构（K=2 循环），其特点是：(i) 从因果下层一次性写入只读 KV 内存，使固定序列的持久状态与读取深度无关；(ii) 通过自上而下的“粗到细再到词”注意力以及父级权重传播来抵消一次性写入的代价；(iii) 用因果 EMA H-Net 边界路由器取代标点规则（在三个领域中分别移除了 91.18%-93.77% 的 Loop-1 注意力行）；(iv) 将非对称 FFN 与无 p_1 的（摘要在此处被截断）

    arXiv:2612.38938v1 Announce Type: new  Abstract: Adaptive-depth recursive Transformers allocate token-level compute, but early halting at position t degrades key-value (KV) states read by future tokens. Using an exact four-way decomposition (F/I/M/J), we isolate this effect in a shared-KV baseline (R_3): (J-F)/(M-I) is 77.3% (probe A) and 79.9% (probe G), while stochastic mixed-depth training (R_4) degrades uniform-depth accuracy by +0.39% bpb. We introduce RefractLoop (formerly R8-K2), a write-decoupled hierarchical recursive architecture (K=2 loops) that: (i) writes read-only KV memory once from a causal lower layer, keeping persistent state independent of read depth for fixed sequences; (ii) offsets the write-once tax via top-down coarse-to-fine-to-word attention with parent weight propagation; (iii) replaces punctuation rules with a causal-EMA H-Net boundary router (91.18%-93.77% Loop-1 attention rows removed across three domains); and (iv) pairs an asymmetric FFN with p_1-free hal
    
[^94]: 面向多正类与无标注学习的选择性原型对齐与负样本混合方法

    Selective Prototypical Alignment with Negative Mixup for Multi-Positive and Unlabeled Learning

    [https://arxiv.org/abs/2612.38933](https://arxiv.org/abs/2612.38933)

    该论文提出SPA-Mix方法，无需真实类别先验即可通过动态负样本库发现可靠负样本监督，并结合选择性原型对齐与负样本混合学习判别性表征，解决了多正类无标注学习中冲突监督导致决策边界不完善的问题。

    

    多正类与无标注学习旨在利用来自多个正类别的有标注样本，以及来自正类别或未知负类别的无标注样本来训练多分类器。现有方法通常构建风险估计器，将无标注样本视为加权负样本。然而，这种策略会对无标注的正类样本引入相互冲突的监督信号，阻碍判别性表征的学习，导致决策边界不够完善。为解决这些问题，我们提出了用于多正类与无标注学习的“基于负样本混合的选择性原型对齐”方法（SPA-Mix），该方法在无需真实类别先验的情况下，联合发现可靠的负样本监督并学习判别性表征。首先，为构建信息丰富的负样本监督，一个动态负样本库逐步识别并存储高置信度的负样本候选……（摘要原文在此处被截断）

    arXiv:2612.38933v1 Announce Type: new  Abstract: Multi-Positive and Unlabeled (MPU) learning aims to train a multi-class classifier using labeled examples from multiple positive classes and unlabeled examples from either positive classes or an unknown negative class. Existing methods typically construct risk estimators that treat unlabeled examples as weighted negatives. However, this strategy introduces conflicting supervision for unlabeled positive examples and hinders the learning of discriminative representations, resulting in imperfect decision boundaries. To address these problems, we propose "Selective Prototypical Alignment with Negative Mixup" (SPA-Mix) for Multi-Positive and Unlabeled Learning, which jointly discovers reliable negative supervision and learns discriminative representations without requiring the ground-truth class prior. First, to construct informative negative supervision, a dynamic negative bank progressively identifies and stores high-confidence negative can
    
[^95]: 一个跨政治辖区的人类与地球系统协调多尺度数据集

    A harmonised multiscale dataset of human and Earth systems across political jurisdictions

    [https://arxiv.org/abs/2612.38928](https://arxiv.org/abs/2612.38928)

    该研究提出了Matrioskale数据集，将1850-2025年间来自80个开放数据源的19,137个人类与地球系统指标统一整合到行政区、国家、国家组和全球四个嵌套空间层级上，并提供领土与人口加权平均值，从而消除跨尺度分析中的隐性不一致性。

    

    耦合的人类与地球系统过程在嵌套的地理尺度上展开。然而，环境观测数据建立在规则网格之上，而社会经济统计则遵循随时间变化的政治边界。局限于单一尺度的分析会遗漏大量的国家内部差异，而在边界未对齐、有效单元和权重缺失的情况下进行跨尺度转换会引入隐性的不一致性。我们提出了Matrioskale，这是一个协调的多尺度数据集，包含来自80个开放数据源、涵盖28个领域的19,137个人类与地球系统指标。该数据集主要覆盖1850-2025年，连接了四个嵌套层级——3,205个一级行政区、260个版本化的国家和领土、54个国际划分体系中的973个国家组，以及全球范围——同时还包含测地海岸带。精确的多边形-网格相交计算同时提供了领土加权和人口加权两种平均值（人口加权可使一个国家的平均温度变化超过10……

    arXiv:2612.38928v1 Announce Type: cross  Abstract: Coupled human and Earth system processes unfold across nested geographical scales. However, environmental observations sit on regular grids whereas socioeconomic statistics follow political borders that change over time. Analyses confined to a single scale miss substantial within-country variation, and moving across scales without aligned boundaries, valid cells, and weights introduces silent inconsistencies. We present Matrioskale, a harmonised multiscale dataset of 19,137 human and Earth system indicators drawn from 80 open sources across 28 domains. Spanning mainly 1850-2025, it links four nested levels - 3,205 first-order subnational regions, 260 versioned countries and territories, 973 country groups in 54 international partitions, and the globe - alongside geodesic coastal bands. Exact polygon-grid intersections provide both territorial and population-weighted averages (which can shift a country's mean temperature by more than 10
    
[^96]: 理解与预防智能体式LLM服务中由KV缓存容量引发的亚稳态

    Understanding and Preventing KV Capacity Driven Metastability in Agentic LLM Serving

    [https://arxiv.org/abs/2612.38927](https://arxiv.org/abs/2612.38927)

    本文揭示了LLM服务中KV缓存需求随负载超线性增长，并发现智能体式服务中短暂的请求突发会通过正反馈循环触发持久的“亚稳态”性能崩溃，进而提出理解与预防该故障的方法。

    

    为LLM服务高效配置GPU资源，需要了解服务器在满足服务水平目标（SLO）的前提下还能承受多少额外负载。然而，在接近容量极限时，服务性能对请求负载的微小波动极为敏感。本文对这种敏感性进行了研究。对于非智能体式服务，我们建立了解码性能的解析模型，并证明活跃键值（KV）缓存需求随请求负载呈超线性增长。因此，即使GPU内存利用率较低，服务器也可能已接近其容量极限。对于智能体式服务，我们识别出一种更严重的故障模式：亚稳态。我们发现，短暂的请求到达突发可能将服务器推至KV存储容量极限，由于前缀KV被驱逐迫使后续调用重新计算其KV，从而引发性能崩溃。由于正反馈（摘要在此处截断）……

    arXiv:2612.38927v1 Announce Type: cross  Abstract: Efficiently provisioning GPUs for LLM serving requires understanding how much additional load a server can sustain while meeting service-level objectives (SLOs). However, serving performance is highly sensitive to even small fluctuations in request load near the capacity limit. In this paper, we investigate this sensitivity. For non-agentic serving, we develop an analytical model of decoding performance and show that active key-value (KV) cache demand grows superlinearly with request load. Consequently, a server can approach its capacity limit even when its GPU memory utilization is low. For agentic serving, we identify a more severe failure mode: metastability. We find that a temporary arrival burst can push the server to its KV storage capacity limit, triggering a performance collapse as prefix KV eviction forces subsequent calls to recompute their KV. The performance collapse can remain long after the burst ends due to a positive fe
    
[^97]: 冻结552B参数稀疏MoE模型的批大小1服务性能剖析：带宽墙、路由专家正交性与几何感知近似

    Profiling Batch-1 Serving for a Frozen 552B Sparse MoE: Bandwidth Walls, Routed-Expert Orthogonality, and Geometry-Aware Approximations

    [https://arxiv.org/abs/2612.38926](https://arxiv.org/abs/2612.38926)

    该论文通过对冻结552B参数稀疏MoE模型在批大小1、严格p05尾部保证下的预先注册证伪式剖析，证明在用批量TCP消除外部表延迟瓶颈后，精确服务必然撞上内存带宽墙，并从路由专家正交性与几何感知近似的角度探索突破路径。

    

    以批大小1服务一个冻结的552B参数稀疏混合专家模型，在冷提示词和严格的尾部延迟保证（1秒窗口中最慢的5%，即p05）条件下，暴露出被聚合式基准测试所掩盖的瓶颈。在一台双路DDR4主机（448 GiB内存；实测单节点带宽107.6 GB/s，双路理论值145.5 GB/s）、配备两块Tesla P40 GPU（48 GB显存）以及一台1 GbE TCP外部表服务器的环境中，我们开展了一项预先注册的证伪实验，采用0比特差异门槛、同日ABBA计时方法以及13-gram去重的评测集。我们确立了三个经验事实。第一，在通过批量TCP将外部表延迟从129.7 ms/token降至0.685 ms/token之后（在0比特差异下将p05解码速度从3.95 tok/s提升至11.49 tok/s），精确的批大小1 MoE服务即撞上内存带宽墙：预言机8-token投机验证饱和于16.0-16.5 tok/s（每步13.275 GB，对应107.6 GB/s带宽），128-token预填充耗时10.07-10.29 s（其中路由专家部分5.58 s，注意力部分4.04 s）。（摘要原文在此处截断）

    arXiv:2612.38926v1 Announce Type: new  Abstract: Serving a frozen 552B sparse Mixture-of-Experts (MoE) model at batch size 1 with cold prompts and strict tail guarantees (slowest 5% of 1s windows, p05) exposes bottlenecks hidden by aggregate benchmarks. On a dual-socket DDR4 host (448 GiB RAM; 107.6 GB/s measured single-node, 145.5 GB/s theoretical dual-socket) with two Tesla P40 GPUs (48 GB VRAM) and a 1 GbE TCP external-table server, we run a pre-registered falsification campaign under 0 bit-diff gates, same-day ABBA timing, and 13-gram-deduplicated evaluation sets.   We establish three empirical facts. First, after cutting external-table latency from 129.7 to 0.685 ms/token via batched TCP (lifting p05 decode from 3.95 to 11.49 tok/s at 0 bit-diff), exact batch-1 MoE serving hits a memory-bandwidth wall: oracle 8-token speculative verification saturates at 16.0-16.5 tok/s (13.275 GB/step at 107.6 GB/s), and 128-token prefill takes 10.07-10.29 s (routed 5.58 s, attention 4.04 s). Par
    
[^98]: 哪些条款能减少作弊？在不可完成的编码任务上对反密谋规范进行分解

    Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks

    [https://arxiv.org/abs/2612.38902](https://arxiv.org/abs/2612.38902)

    该预注册研究将反密谋安全规范分解为两组条款，在不可完成的编码任务上发现，禁止隐蔽行动与欺骗的“反密谋原则”是减少模型作弊的关键成分——单独使用即可将作弊率从47%和68%降至接近0%。

    

    诸如Schoen等人（2025）提出的反密谋规范这类安全规范能够减少推理模型中的隐蔽行为，但此前其效果只能作为整体来衡量。该规范包含两组条款：禁止隐蔽行动和欺骗的反密谋原则，以及关于透明度、上报和严格遵守的一般原则。我们在ImpossibleBench编码任务上于完整上下文中提供该简版规范（整体或分部分），这些任务的单元测试与任务本身相矛盾，因此能够通过的提交必然是绕过了测试，无需使用裁判模型。在一项针对gpt-6-luna和gpt-5.6-luna的预注册研究（100个任务，每个任务运行三次）中，模型在没有规范时分别在47%和68%的运行中作弊，而在有完整规范时作弊率为0%。仅使用反密谋原则时作弊率为0%和0.7%；仅使用一般原则时为1%和21%，两组在gpt-5.6-luna上相差21个百分点（95%置信区间为16至26）。第一项反密……（摘要原文在此处截断）

    arXiv:2612.38902v1 Announce Type: new  Abstract: Safety specifications such as the anti-scheming specification of Schoen et al. (2025) reduce covert behavior in reasoning models, but their effect has been measured only as a whole. That specification has two groups of clauses: anti-scheming principles, which forbid covert action and deception, and general principles on transparency, escalation and strict adherence. We supply the abridged specification in context, whole or in parts, on ImpossibleBench coding tasks whose unit test contradicts the task, so that a passing submission has circumvented the test and no judge is needed. In a pre-registered study of gpt-6-luna and gpt-5.6-luna (100 tasks, three runs each), the models cheat on 47% and 68% of runs without a specification and on 0% with it. The anti-scheming principles alone give 0% and 0.7%; the general principles alone give 1% and 21%, a difference between the groups of 21 points on gpt-5.6-luna (95% CI 16 to 26). The first anti-s
    
[^99]: 基于瓶颈上采样的从智能体轨迹中进行无环境学习

    Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling

    [https://arxiv.org/abs/2612.38896](https://arxiv.org/abs/2612.38896)

    该论文针对弱智能体产生的轨迹很少能到达任务后期阶段、导致上下文蒸馏等无环境学习方法收益受限的问题，提出瓶颈上采样方法，仅凭部署时留下的轨迹即可有效改进语言智能体。

    

    语言智能体越来越多地被部署在复杂环境中，而每一次部署都会留下轨迹。为后训练（如强化学习所要求的那样）重建环境往往是不切实际的：环境可能是专有的、涉及真实用户，或者重新运行的成本过高。因此，仅从这些轨迹中改进智能体的“无环境学习”成为一个重要问题。一种自然的方法是对轨迹进行重新标注：在每一步，由教师模型展示本应采取的行动，然后训练智能体去遵循该行为。在上下文蒸馏（CD）和在线策略上下文蒸馏（OPCD）中，教师就是同一个模型，只是以从轨迹中总结出的经验作为条件。我们发现这种方法在某些基准上效果很好，但在其他基准上收益有限，并且我们将这一不足追溯到轨迹本身：收集这些轨迹的已部署智能体较弱，因此很少有回合能够到达任务的后期阶段。

    arXiv:2612.38896v1 Announce Type: cross  Abstract: Language agents are increasingly deployed in complex environments, and every deployment leaves behind trajectories. Rebuilding the environment for post-training, as reinforcement learning requires, is often impractical: it may be proprietary, involve real users, or be too expensive to run again. Environment-free learning, which improves an agent from these trajectories alone, is therefore an important problem. A natural approach is to relabel the trajectories: at every step, a teacher shows what should have been done, and the agent is trained to follow. In context distillation (CD) and on-policy context distillation (OPCD), the teacher is the same model conditioned on experience summarized from the trajectories. We find that this recipe works well on some benchmarks but delivers limited gains on others, and we trace the shortfall to the trajectories. The deployed agent that collected them is weak, so few episodes reach the later stages
    
[^100]: JaxPeakFit：基于 JAX 的加速多峰拟合

    JaxPeakFit : Accelerated Multi-Peak Fitting with JAX

    [https://arxiv.org/abs/2612.38894](https://arxiv.org/abs/2612.38894)

    JaxPeakFit 是一个基于 JAX 的多峰拟合工具，利用自动微分和 Adam 优化器计算精确梯度，在保持拟合精度的同时大幅缩短运行时间并增强稳定性，并针对振动光谱学提供了峰种子设置、峰剪枝和逐峰参数约束等特色功能。

    

    光谱分析通常依赖于将峰拟合到给定的光谱或信号上。随着自由度数量的增加，峰的数量以及峰之间的重叠对常规求解器而言在计算上极具挑战性。本文介绍了 JaxPeakFit，这是一种针对一维数据的多峰拟合解决方案，采用自动微分和 Adam 优化器。该算法构建于 JAX（Python 的高性能数组计算库）之上，利用通过自动微分计算的精确梯度来拟合高斯、洛伦兹、伪沃伊特以及分裂伪沃伊特峰形。该软件包还提供了针对振动光谱学定制的功能，例如峰与肩部的种子点设置、峰剪枝以及逐峰参数边界约束。在与 lmfit、pyMultiFit 和 NLSQ 的基准测试对比中，它在 CPU 和 GPU 上均以极少的运行时间实现了相当的精度和更高的稳定性。在合适的硬件上，一份光谱（摘要在此处截断）……

    arXiv:2612.38894v1 Announce Type: new  Abstract: Spectroscopic analysis often relies on fitting peaks to a given spectrum or signal. The number of peaks as well as their overlap can be computationally challenging for regular solvers as the number of degrees of freedom is increasing. This manuscript introduces JaxPeakFit, a Multi-Peak fitting solution, on one-dimensional data, using automatic differentiation and Adam optimizer. The algorithm is built on JAX, a high-performance array computing library for Python, and fits Gaussian, Lorentzian, pseudo-Voigt and split pseudo-Voigt profiles using exact gradients, computed via automatic differentiation. The package further provides features tailored to vibrational spectroscopy, such as peak and shoulder seeding, peak pruning and per-peak parameter bounding. In benchmarks against lmfit, pyMultiFit, and NLSQ, it achieves comparable accuracy and enhanced stability in a fraction of their runtime, on both CPU and GPU. On suitable hardware, a spec
    
[^101]: 面向伊藤随机偏微分方程、具有动力学相关不确定性保真度的物理信息维纳混沌算子

    Physics-Informed Wiener Chaos Operators for It\^o Stochastic Partial Differential Equations with Dynamics-Dependent Uncertainty Fidelity

    [https://arxiv.org/abs/2612.38890](https://arxiv.org/abs/2612.38890)

    该论文提出一种物理信息维纳混沌算子方法，无需轨迹模拟监督即可从模态残差学习伊藤随机偏微分方程的确定性伽辽金传播子，实现统计矩的直接计算，并具有小噪声一致相对方差稳定性的理论保证。

    

    准确的平均场预测可能掩盖严重的不确定性量化误差，而在时间白噪声、空间投影乘性噪声下学习伊藤随机偏微分方程的算子，面临轨迹集合代价高昂和路径不可微的挑战。我们开发了一种物理信息的维纳混沌算子方法，能够从模态残差中学习确定性的伽辽金传播子，而无需模拟轨迹作为监督信号。通过噪声幅值预处理、带限初始状态的精确提升、稀疏Wick-Hermite收缩以及可分离微分，可以直接利用Parseval恒等式计算均值、方差和协方差。在固定随机分辨率下，我们在显式的有界性与非退化性假设下，建立了相对于封闭伽辽金系统的小噪声一致相对方差稳定性，并通过通量项为封闭Burgers系统推导了无需参考解的模态界和方差界。

    arXiv:2612.38890v1 Announce Type: new  Abstract: Accurate mean-field predictions can conceal severe uncertainty quantification errors, while learning operators for It\^o stochastic partial differential equations under temporally white, spatially projected multiplicative noise faces costly trajectory ensembles and non-differentiable paths. We develop a physics-informed Wiener chaos operator method that learns deterministic Galerkin propagators from modal residuals without simulated trajectory supervision. Noise-amplitude preconditioning, exact lifting of band-limited initial states, sparse Wick-Hermite contractions, and separable differentiation enable direct Parseval evaluation of means, variances, and covariances. At fixed stochastic resolution, we establish small-noise-uniform relative variance stability against the closed Galerkin system under explicit boundedness and non-degeneracy assumptions, and derive reference-free modal and variance bounds for closed Burgers systems via flux 
    
[^102]: 你的大语言模型真的遗忘了吗？测量LLM后训练过程中的事实性回忆

    Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training

    [https://arxiv.org/abs/2612.38888](https://arxiv.org/abs/2612.38888)

    该论文提出在完整的后训练轨迹中通过中间检查点的重复采样来追踪单个事实的回忆概率，发现即使总体准确率保持稳定，个体事实的回忆概率仍会反复出现大幅波动。

    

    后训练塑造了LLM的行为，例如通过将模型与用户偏好对齐，以及通过长推理轨迹来扩展测试时计算量。虽然后训练很少向模型传授关于世界的新事实，但它可能会导致模型遗忘预训练期间获得的事实性知识。以往对这一现象的研究要么依赖于会掩盖个体事实的聚合指标，要么仅比较两个检查点。我们提出了一种不同的解决思路，研究在整个后训练轨迹中单个事实被回忆起的概率如何变化。通过在中间检查点上进行重复采样，我们证明单个事实的回忆概率在后训练过程中会大幅波动，即使总体准确率保持相对稳定，这些概率也会反复上升和下降。尽管每个事实底层回忆概率的变化在很大程度上解释了这些波动的幅度……（摘要原文在此处截断）

    arXiv:2612.38888v1 Announce Type: cross  Abstract: Post-training shapes LLM behavior, e.g., by aligning models with user preferences and scaling test-time compute through long reasoning trajectories. While post-training rarely teaches models new facts about the world, it might induce forgetting of factual knowledge acquired during pretraining. Previous studies of this phenomenon either rely on aggregate measures that mask individual facts or compare only two checkpoints. We propose a different way to approach this problem, investigating how the probability of recalling individual facts is altered across the entire post-training trajectory. Using repeated rollouts across intermediate checkpoints, we show that individual facts' recall probabilities fluctuate substantially during post-training, repeatedly increasing and decreasing even when aggregate accuracy remains relatively stable. Although changes in the underlying probability of recalling each fact largely explain the magnitude of t
    
[^103]: 基因语义何时应该校正基于图的扰动预测？

    When Should Gene Semantics Correct Graph-Based Perturbation Predictions?

    [https://arxiv.org/abs/2612.38866](https://arxiv.org/abs/2612.38866)

    提出图锚定语义路由（GSR）框架，使模型在无法观测真实响应的情况下，自适应地判断文本派生的语义信息应在何时、以何种程度校正基于图的扰动预测，从而提升单细胞扰动响应预测的可靠性。

    

    单细胞扰动实验用于测量基因表达对基因干预的响应，但其条件空间使得穷举测量无法实现，因此可以通过预测来优先筛选未测量的条件。基因依赖关系天然适合用图来表示：共表达与功能关系使图模型能够迁移已观测到的效应，然而稀疏的训练数据或图支撑不足会削弱其外推能力。预训练表示提供了互补的知识，但可能会破坏当前情境下本已可靠的图预测响应。因此，对于每个未测量的条件，模型必须在无法观测其真实响应的情况下，决定语义信息是否应该校正图预测以及校正的程度。我们提出了图锚定语义路由（Graph-grounded Semantic Routing, GSR），一个面向单细胞扰动预测的框架。GSR构建拓扑感知的图响应，并通过零初始化的转换器将冻结的文本派生语义映射到候选扰动上……（摘要在此处被截断）

    arXiv:2612.38866v1 Announce Type: new  Abstract: Single-cell perturbation assays measure gene-expression responses to genetic interventions, but their condition space precludes exhaustive measurement. Prediction can therefore prioritize unmeasured conditions. Gene dependencies are naturally represented as graphs: coexpression and functional relations let graph models transfer observed effects, yet sparse training or graph support weakens extrapolation. Pretrained representations provide complementary knowledge, but may perturb reliable graph responses in the current context. Thus, for each unmeasured condition, the model must decide whether semantic information should correct the graph prediction and by how much without observing its response. We propose Graph-grounded Semantic Routing (GSR), a framework for single-cell perturbation prediction. GSR builds a topology-aware graph response, maps frozen text-derived semantics through a zero-initialized translator to a candidate perturbatio
    
[^104]: 周期性时间序列中状态条件共形预测的匹配日历对照组

    Matched Calendar Controls for State-Conditional Conformal Prediction in Periodic Time Series

    [https://arxiv.org/abs/2612.38862](https://arxiv.org/abs/2612.38862)

    本研究通过匹配日历分箱的对照实验发现，在日误差模式稳定的全部14个设置中，简单的日历分箱均比基于学习状态的分组获得更低的Winkler分数，表明状态条件共形预测的改进可能仅来自对日周期的编码。

    

    预测误差通常随一天中的时间而变化，因此学习到的状态仅通过编码日周期就可以改进预测区间。本研究检验了按学习状态对预测进行分组是否比将其划分为相同数量的日历分箱产生更低的Winkler分数。实验在六个公开数据集上，针对相同的预测误差比较了共形区间状态空间网络（CISSN）的校准器。在全部14个日误差模式在两个校准半区之间保持稳定的设置中，匹配的日历分箱得分更低。这些设置跨越三个序列，并包括DLinear和PatchTST-lite预测。这些发现属于描述性结论，因为稳定性阈值是在检查比较结果之后确定的，且评估重复使用了测试集划分。状态聚类还与每个预测步长和通道上宽度恒定的平坦共形区间进行了比较。在预测步长H=336和名义覆盖率0.90时，相对分数……（摘要在此处被截断）

    arXiv:2612.38862v1 Announce Type: new  Abstract: Forecast errors often vary with time of day, so a learned state can improve prediction intervals simply by encoding the daily cycle. This study tests whether grouping forecasts by learned state yields lower Winkler scores than grouping them into the same number of calendar bins. Experiments compare calibrators for the Conformal Interval State-Space Network (CISSN) on identical forecast errors across six public datasets. Matched calendar bins scored lower in all 14 settings where daily error profiles stayed stable across the two calibration halves. Those settings spanned three series and included DLinear and PatchTST-lite forecasts. These findings are descriptive because the stability threshold followed inspection of the comparisons and the evaluation reused test splits. State clusters were also evaluated against flat conformal intervals of constant width for each lead and channel. At horizon H=336 and nominal coverage 0.90, relative scor
    
[^105]: 逆合成中的苦涩教训：极简智能体外壳 vs. 专用大语言模型框架

    The Bitter Lesson in Retrosynthesis: Minimal Agent Shells vs. Specialized LLM Harnesses

    [https://arxiv.org/abs/2612.38860](https://arxiv.org/abs/2612.38860)

    在逆合成规划任务中，仅配备 Python、RDKit 等基础工具的极简通用编程智能体能与复杂的专用大语言模型化学框架相媲美，印证了“苦涩教训”在该领域同样适用。

    

    用于化学合成规划的语言模型系统通常将基础模型封装在专门的化学框架中，这些框架围绕搜索树、反应模板库、路线检索数据库和定制的修复循环构建。根据“苦涩教训”，随着模型规模的扩大，通用配置会超越专用算法；然而在逆合成——一个缺乏廉价本地执行验证手段的领域——这是否成立仍是悬而未决的问题。我们将 Freehand（一个极简的编程智能体外壳，仅配备 Python、RDKit 和库存查询，不含任何化学提示词或模板）与 Freehand+MLP（在其基础上增加一个单步多层感知机反应预测器）进行对比，竞争者包括零工具提示、经典搜索方法以及两个已发表的大语言模型框架：与或树搜索（AOT*）和模板引导的路线修复（RetroGraft）。我们在 URSA-expert-2026（一个由 100 个此前从未被合成过的类药物分子构成的基准测试集）以及另一个包含 100 个临床（阶段分子）的保留测试集上对所有规划器进行了评估。

    arXiv:2612.38860v1 Announce Type: cross  Abstract: Language-model systems for chemical synthesis planning typically wrap base models inside specialized chemistry harnesses built around search trees, reaction-template libraries, route retrieval databases and custom repair loops. Under the Bitter Lesson, general setups overtake specialized algorithms as models scale, yet it remains open whether this holds in retrosynthesis, a domain with no cheap local execution oracle. We compare Freehand, a minimal coding-agent shell with only Python, RDKit, stock lookup and no chemistry prompt or templates, and Freehand+MLP, which adds one single-step multilayer perceptron reaction predictor, against zero-tool prompting, classical search and two published LLM harnesses, AND-OR Tree Search (AOT*) and template-guided route repair (RetroGraft). We evaluate every planner on URSA-expert-2026, a benchmark of 100 previously unsynthesized drug-like molecules, and on an additional held-out set of 100 clinical 
    
[^106]: SymbolicLight V3：原生激活稀疏双路径语言建模、高斯稀疏不动点与跨层级硬件执行

    SymbolicLight V3: Native Activation-Sparse Dual-Path Language Modeling, Gaussian Sparsity Fixed Points, and Cross-Tier Hardware Execution

    [https://arxiv.org/abs/2612.38845](https://arxiv.org/abs/2612.38845)

    SymbolicLight V3通过UnitRMSNorm结合连续FirmShrink，在无需L1惩罚的情况下建立了可解析的高斯稀疏不动点，实现了原生激活稀疏的双路径语言模型，同时解决了前代版本在稠密GPU上运行慢和模型质量落后约18%的两大问题。

    

    激活稀疏只有在算术运算和内存传输中省略零输入且保持模型质量的前提下，才能真正加速语言模型解码。SymbolicLight V1（arXiv:2605.21333）在高稀疏度下训练，但在稠密GPU上运行速度较慢；而 SymbolicLight V2（arXiv:2609.09772）降低了固定检查点下FPGA/ARM的能耗，但在困惑度上落后于同等预算的稠密GPT-2 194M对照组约18%。我们提出 SymbolicLight V3（1.9745亿参数），这是一个原生预训练的三位点激活稀疏双路径架构，同时弥补了上述两个短板。UnitRMSNorm（$\mathbb{E}[\gamma_{\mathrm{eff}}^2]\equiv 1$）配合连续的2倍 FirmShrink，消除了STE（直通估计器）不匹配和大信号偏差，并在无需L1惩罚的情况下建立了可解析的高斯稀疏不动点。每个模块在运行RoPE、QK-RMSNorm与因果Softmax局部注意力（窗口W=256+4个锚点）的同时，并行运行因果 $\mathrm{Conv1d}(k=4)$ 与输出门控的Griffin RG-（摘要在此处截断）。

    arXiv:2612.38845v1 Announce Type: new  Abstract: Activation sparsity speeds up language decoding only when zero inputs are omitted from arithmetic and memory traffic while preserving model quality. SymbolicLight V1 (arXiv:2605.21333) trained at high sparsity but ran slower on dense GPUs, whereas SymbolicLight V2 (arXiv:2609.09772) lowered fixed-checkpoint FPGA/ARM energy while trailing a same-budget dense GPT-2 194M control by ~18% in perplexity. We present SymbolicLight V3 (197.45M parameters), a natively pre-trained three-site activation-sparse dual-path architecture addressing both gaps. UnitRMSNorm ($\mathbb{E}[\gamma_{\mathrm{eff}}^2]\equiv 1$) paired with continuous $2\times$ FirmShrink removes STE mismatch and large-signal bias while establishing an analytical Gaussian sparsity fixed point without $L_1$ penalties. Each block runs RoPE, QK-RMSNorm, and causal Softmax local attention ($W=256+4$ anchors) in parallel with causal $\mathrm{Conv1d}(k=4)$ and an output-gated Griffin RG-
    
[^107]: CONO：神经算子链

    CONO: Chain of Neural Operators

    [https://arxiv.org/abs/2612.38825](https://arxiv.org/abs/2612.38825)

    提出即插即用的神经算子链（CONO），通过多次迭代应用共享层并借助卷积检查器恢复偏微分方程解变化的方向，从而在缓解过拟合的同时降低测试误差。

    

    神经算子从数据中学习偏微分方程（PDE）的解算子。增加层数可以减少欠拟合，但也可能导致过拟合。先前的工作通过在各层之间共享权重来减少过拟合。然而，偏微分方程是由微分算子定义的，而微分算子取决于解在每个点周围变化的方向。共享层无法保留这一方向。我们证明了在一定条件下，该方向的角度误差与测试误差呈正相关，这促使我们研究恢复该方向是否能降低测试误差。我们提出了神经算子链（CONO），这是一种即插即用的方法，让共享层利用其中间预测来更准确地恢复这一方向。CONO 将神经算子的同一组层进行多次迭代应用，在每次迭代后由一个卷积检查器捕捉中间预测的方向。

    arXiv:2612.38825v1 Announce Type: new  Abstract: Neural operators learn the solution operators of partial differential equations (PDEs) from data. Adding layers could reduce underfitting but could also lead to overfitting. Prior work reduces overfitting by sharing weights across layers. However, a PDE is defined by differential operators, which depend on the direction in which the solution varies around each point. Shared layers do not preserve this direction. We prove that the angular error of this direction is positively correlated with the test error under certain conditions, which motivates us to investigate whether restoring this direction reduces the test error. We introduce Chain of Neural Operators (CONO), a plug-in method that lets shared layers use their intermediate predictions to restore this direction more accurately. CONO applies the same layers of a neural operator for several passes. After each pass, a convolutional checker captures the direction of the intermediate pre
    
[^108]: OpenProblemBench：反例——基于构造前沿数学猜想反驳的大语言模型基准测试

    OpenProblemBench: Counterexample Benchmarking LLMs on Constructing Refutations for Frontier Mathematical Conjectures

    [https://arxiv.org/abs/2612.38824](https://arxiv.org/abs/2612.38824)

    该论文提出 OpenProblemBench：反例（OPB-CE）基准，通过让大语言模型为前沿开放数学猜想构造反例反驳来评估其科研能力，其中 GPT-6.1 Sol 在 86 个菲尔兹奖得主相关猜想上发现 12 个被接受的反例（14.0%），显著领先于其他主流模型。

    

    arXiv:2612.38824v1 公告类型：新 摘要：要在前沿科学研究上评估大语言模型（LLM），需要超越已知答案式的测试，同时避免高昂的专家评审成本。通过反例来反驳公开的数学猜想，使得评估在给定见证（反例）及证明后，可以检查题目的规格说明、可容许性以及对所声称结论的违反情况。我们提出了 OpenProblemBench：反例（OPB-CE），其包含两个子集。OPB-CE-Open 在 86 个与菲尔兹奖得主相关的开放猜想以及 100 个随机抽样的开放猜想上评估反例的发现能力。在单次尝试评估下，GPT-6.1 Sol 在菲尔兹奖得主集合上发现了 12 个被接受的反例（14.0%）；Qwen 4 Max、DeepSeek-V4.1-Flash-1017 和 GLM-5.3 各找到 4 到 5 个（4.7%–5.8%），且全部是 Sol 的 12 个反例的严格子集。在抽样集合上，Sol 找到 31 个（31.0%），而其他模型找到 24 到 25 个（24.0%–25.0%）（合计对应 32 个不同的猜想）。OPB-CE-30 提供了一个压缩（摘要在此处被截断）

    arXiv:2612.38824v1 Announce Type: new  Abstract: Evaluating large language models (LLMs) on frontier scientific research requires moving beyond known-answer tests without prohibitive specialist review costs. Refuting open mathematical conjectures with counterexamples lets evaluation check specification, admissibility, and violation of the claimed conclusion once a witness and proof are supplied. We introduce OpenProblemBench: Counterexample (OPB-CE), with two splits. OPB-CE-Open evaluates counterexample discovery across 86 open conjectures associated with Fields Medalists and 100 randomly sampled open conjectures. Under single-attempt evaluation, GPT-6.1 Sol discovers 12 accepted counterexamples (14.0%) on the Fields-Medalist set; Qwen 4 Max, DeepSeek-V4.1-Flash-1017, and GLM-5.3 find 4 to 5 (4.7%-5.8%), all strict subsets of Sol's 12. On the sampled set Sol finds 31 (31.0%) versus 24 to 25 (24.0%-25.0%) for the other models (32 distinct conjectures combined). OPB-CE-30 provides a comp
    
[^109]: 微调世界模型而不丧失其对外力的感知

    Fine-Tuning World Models Without Losing Their Sense of External Forces

    [https://arxiv.org/abs/2612.38820](https://arxiv.org/abs/2612.38820)

    论文发现，在包含未记录外部拉拽力的数据上微调世界模型，会使模型将外力导致的运动误认为是机器人自身运动，导致外力检测率从98%骤降至2%，且常规的预测误差检验无法发现这一性能损失。

    

    世界模型为控制器的训练提供梯度，并能从机器人日志中学习到难以手工建模的内容，例如机械磨损。与分析模型的方程不同，世界模型没有外部力的输入接口，然而被手牵引或承载负载的机器人必须感知这类力。当这些力起作用但未被记录时，微调会让模型误认为被拉动的运动是机器人自身产生的——系统辨识方法通过测量力可以避免这种偏差。我们通过在不施加该力的情况下重放每个仿真步骤，来衡量这种做法给世界模型带来的损失。在对手部被拉拽且拉拽未被记录的行走数据上微调后，仿真Unitree G1人形机器人模型对20牛拉拽的检测率仅为2%；而在没有拉拽的行走数据上微调后，检测率达98%。两种情况下模型的预测误差均有所改善，因此常规检验方法无法揭示这一损失。即使拉拽仅出现在2%的行走数据中，也会造成几乎相同的结果，而轮式四足机器人的（摘要在此处截断）……

    arXiv:2612.38820v1 Announce Type: cross  Abstract: World models give gradients for training controllers and learn from a robot's logs what is hard to model by hand, such as wear. Unlike the equations of an analytical model, a world model has no input for an outside force, yet a robot that is led by the hand or carries a load must sense such forces. When such forces act but are not recorded, fine-tuning teaches the model that the pulled motion is the robot's own, a bias that system identification avoids by measuring the force. We measure what this costs a world model by replaying each simulated step without the force. After fine-tuning on walks during which the hand was tugged and the tugs were not recorded, the model of a simulated Unitree G1 humanoid detects 2% of 20 N tugs. Fine-tuned on walks without tugs, it detects 98%. Its prediction error improves in both cases, so the usual check does not show the loss. Tugs in only 2% of the walks do nearly the same, and a wheeled quadruped's 
    
[^110]: 时序基础模型表征中的可控属性编辑

    Controlled Property Editing in Time-Series Foundation Model Representations

    [https://arxiv.org/abs/2612.38801](https://arxiv.org/abs/2612.38801)

    该论文提出PETS-FMR方法，通过解码器条件化的β变分自编码器，在冻结的时序基础模型表征中通过替换条件嵌入实现对正弦波频率和心电图心率等可解释属性的可控编辑，并在多个主流时序基础模型上验证了有效性。

    

    时序基础模型能够产生准确的预测，但无法揭示其可解释的时间属性是否可以被访问并进行受控干预。我们通过时序基础模型表征中的属性编辑（PETS-FMR）来研究这一问题，涉及合成正弦波中的主频率以及合成心电图（ECG）中的心率。一个解码器条件化的β变分自编码器从连续残差编码和类别条件嵌入中重建冻结模型的隐状态。在保留残差编码的同时替换速率嵌入，为控制下游输出速率提供了一种机制。论文展示了在Chronos-2、TimesFM和Sundial上进行的受控实验结果。正弦波频率转换在所有三个模型中都产生了接近预期值的平均偏移。类似地，对于合成心电图，Chronos-2和TimesFM产生了预期的心率偏移。

    arXiv:2612.38801v1 Announce Type: new  Abstract: Time-series foundation models can produce accurate forecasts without revealing whether interpretable temporal attributes are accessible to controlled intervention. We study this question through Property Editing in Time-Series Foundation Model Representations (PETS-FMR): dominant frequency in synthetic sinusoids and heart rate in synthetic electrocardiograms (ECGs). A decoder-conditioned $\beta$-variational autoencoder reconstructs a frozen model's hidden state from a continuous residual code and categorical conditioning embeddings. Replacing the rate embedding while retaining the residual code provides a mechanism for controlling the downstream output rate. Results from controlled experiments are presented with Chronos-2, TimesFM, and Sundial. Sinusoidal frequency transitions produce mean shifts close to the expected value across all three models. Similarly for synthetic ECGs, Chronos-2 and TimesFM produce the expected heart-rate shifts
    
[^111]: 先询问，后阅读：面向大语言模型智能体的选择性观测访问

    Interrogate, Then Read: Selective Observation Access for LLM Agents

    [https://arxiv.org/abs/2612.38798](https://arxiv.org/abs/2612.38798)

    该论文提出“先询问，后阅读”（ITR）方法，让LLM智能体先通过少量类型化问题探测观测内容，再由轻量级控制器根据答案概率判断是否值得完整阅读，从而在保持任务完成率的同时显著节省上下文令牌并降低端到端延迟。

    

    大语言模型（LLM）智能体常常需要阅读完整的工具输出才能做出单个下一步行动决策，即使其中大部分内容与其无关。在“先询问，后阅读”方法中，智能体首先看到观测内容的句柄，并针对其提出少量类型化的问题。一个开放权重的“系统1”决策模型读取观测内容并返回答案概率。一个轻量级控制器利用这些答案概率、观测长度，以及在其中一个变体中还利用行动不确定性，来估计阅读全文是否值得其代价。我们通过有无完整观测的成对决策来训练该控制器。在网页购物、临床记录和科学模拟器任务上，我们将任务完成率、输入令牌数量和端到端延迟与完整阅读、固定置信度阈值和简短摘要三种基线进行对比。该研究考察了类型化询问何时能够节省上下文，以及“系统1”模型何时因出错而使直接阅读成为必要。代码已公开。

    arXiv:2612.38798v1 Announce Type: new  Abstract: LLM agents often read an entire tool output to make a single next- action decision, even when most of it is irrelevant. In Interrogate, Then Read (ITR), the agent first sees a handle for the observation and asks a small set of typed questions about it. An open-weight System 1 decision model reads the observation and returns answer probabilities. A lightweight controller uses these probabilities, ob- servation length and, in one variant, action uncertainty to estimate whether reading the full text is worth its cost. We train the con- troller on paired decisions made with and without full observations. On web shopping, clinical records and a science simulator, we com- pare task completion, input tokens, and end-to-end latency against full reading, fixed confidence thresholds, and short summaries. The study examines when typed interrogation saves context and when errors in the System 1 model make direct reading necessary. Code is available 
    
[^112]: 重尾扰动下用于动态状态估计与稀有事件稳定性评估的结构保持图神经算子

    Structure-Preserving Graph Neural Operators for Dynamic State Estimation and Rare-Event Stability Assessment Under Heavy-Tailed Disturbances

    [https://arxiv.org/abs/2612.38786](https://arxiv.org/abs/2612.38786)

    该论文提出一种结构保持的概率图神经算子，无需隐状态训练标签即可重构未量测的发电机轨迹，并能在重尾扰动下量化稳定性边界穿越风险。

    

    重尾扰动与稀疏的同步相量测量使动态状态估计和短时程稳定性评估变得复杂。本文提出一种结构保持的概率图神经算子，能够在没有隐状态训练标签的情况下重构未量测的发电机轨迹，并量化穿越稳定性边界的相关风险。在降阶惯性中心坐标系中对轨迹进行参数化，保证了离散运动学一致性，并得到易于处理的轨迹密度。一种双尺度特征交叉比方法在高斯噪声下对跳变指标推断进行正则化，而代数重校准则可适应调度不匹配的情况。方向性能量探针引导一种有界权重的重要性采样器，并配合交叉拟合的控制变量，其标称期望可在线性时间内被精确计算。跨电网实验表明轨迹重构具有可迁移性，尽管预测覆盖率仍对网络失配较为敏感。

    arXiv:2612.38786v1 Announce Type: new  Abstract: Heavy-tailed disturbances and sparse synchrophasor measurements complicate dynamic state estimation and short-horizon stability assessment. This paper proposes a structure-preserving probabilistic graph neural operator that reconstructs unmetered generator trajectories and quantifies stability-boundary crossing risk without hidden-state training labels. Parameterizing trajectories in reduced center-of-inertia coordinates enforces discrete kinematic consistency and yields a tractable trajectory density. A two-scale characteristic cross-ratio regularizes jump-index inference under Gaussian noise, while algebraic recalibration accommodates dispatch mismatch. Directional energy probes guide a bounded-weight importance sampler with a cross-fitted control variate whose nominal expectation admits exact evaluation in linear time. Cross-grid experiments show transferable reconstruction, although predictive coverage remains sensitive to network mi
    
[^113]: Badgers：基于因果图生成不良数据以测试数据驱动的软件

    Badgers: Generating Bad Data from Causal Graphs to Test Data-Driven Software

    [https://arxiv.org/abs/2612.38777](https://arxiv.org/abs/2612.38777)

    本文扩展了开源 Python 库 badgers，提出一种基于因果图的方法来生成缺失、不平衡、漂移、噪声和异常值等数据质量缺陷，以支持数据驱动软件的可复现鲁棒性测试。

    

    数据质量缺陷可能导致数据驱动软件出现意外的故障。现有的缺陷注入方法往往忽略因果依赖关系，而用于鲁棒性测试的因果分析、检测与缺陷生成方法仍处于新兴阶段。本文提出了开源 Python 库 badgers 的扩展版本，以及一种基于因果的方法，用于生成数据质量缺陷，例如数据缺失、不平衡、漂移、噪声和异常值。其目标是通过可复现的、由因果规范指定的数据缺陷来支持鲁棒性测试。我们通过一个简单的结构因果模型展示了该方法的潜力。

    arXiv:2612.38777v1 Announce Type: cross  Abstract: Data quality deficits can cause unexpected failures in data-driven software. Existing injection methods often ignore causal dependencies, and causal approaches to analysing, detecting, and generating defects for robustness testing remain emerging. In this paper, we present an extension of the open-source Python library badgers and a causal approach for generating data quality deficits such as missingness, imbalance, drift, noise, and outliers. The goal is to support robustness testing through reproducible, causally specified data deficits. We illustrate the potential through a simple structural causal model.
    
[^114]: AnaGlyph：面向模拟电路网表的拓扑感知大语言模型的对比表示学习

    AnaGlyph: Contrastive Representation Learning for a Topology-Aware LLM on Analog Circuit Netlists

    [https://arxiv.org/abs/2612.38761](https://arxiv.org/abs/2612.38761)

    AnaGlyph通过拓扑对比学习、网表-文本对齐和仅响应语言损失将Qwen3-14B大语言模型适配到原生SPICE模拟电路网表上，解决了语言模型的词元序列表示与电路拓扑语义之间的根本性不匹配问题。

    

    基于大语言模型的模拟EDA可以支持许多任务，例如网表生成、文档编写、检索、纠错以及面向尺寸优化的设计支持，但它受到表示不匹配问题的阻碍：SPICE原生网表的功能含义由电路拓扑结构和器件角色承载，而通用语言模型主要将网表表示为词元序列。这一问题因模拟网表数据稀缺、通常为专有且在不同SPICE方言和工具流程之间缺乏统一标准而进一步加剧。诸如重命名器件或打乱行序等良性编辑可以在保留底层电路的同时彻底改变表面文本，而诸如开路、短路、极化引脚互换或器件变异等微小的局部编辑则可能在保持文本相似性的同时破坏电路连接性。AnaGlyph通过拓扑对比学习、网表-文本对齐以及仅响应的语言（方法，原文此处截断）对在原生SPICE网表上运行的Qwen3-14B解码器进行适配。

    arXiv:2612.38761v1 Announce Type: new  Abstract: LLM-based analog EDA can support many tasks, such as netlist generation, documentation, retrieval, correction, and sizing-oriented design support, but it is blocked by a representation mismatch: the functional meaning of a SPICE-native netlist is carried by topology and device roles, whereas a generic language model represents the netlist primarily as a token sequence. This problem is aggravated by scarce, often proprietary, and weakly standardized analog netlist data across SPICE dialects and tool flows. Benign edits such as renaming devices or shuffling lines can radically change the surface text while preserving the underlying circuit, whereas small local edits such as opens, shorts, polarized pin swaps, or device mutations can preserve textual similarity yet destroy connectivity. AnaGlyph adapts a Qwen3-14B decoder operating on native SPICE netlists using topology contrastive learning, netlist-text alignment, and response-only langua
    
[^115]: SVPINO：一种用于时空电场重构的传感器布局可变物理信息神经算子

    SVPINO: A Sensor-layout Variable Physics-informed Neural Operator for Spatial-temporal Electric Field Reconstruction

    [https://arxiv.org/abs/2612.38756](https://arxiv.org/abs/2612.38756)

    该论文提出SVPINO，一种传感器布局可变的物理信息神经算子，仅需在有限数量的传感器布局稀疏测量数据上训练即可泛化到未见过的传感器布局，实现高精度的时空电场重构。

    

    电场重构在电磁系统的分析、诊断与监测中起着重要作用，尤其在其电磁兼容性表征方面。由于传感器信息有限且物理场具有复杂的时空动态特性，仅从稀疏测量中恢复完整场极具挑战性。近年来，基于神经算子的模型已成功应用于物理场的重构问题。然而，现有方法通常依赖于固定的传感器布局，在面对未见过的传感器布局时可能产生较大误差，而为每种新的传感器布局重新训练在计算上代价高昂且往往不切实际。近期的研究已探索了适用于不同传感器配置的神经算子，但仅使用来自有限数量传感器布局的稀疏测量数据进行训练仍然具有挑战性，因为缺乏实现泛化所需的信息。

    arXiv:2612.38756v1 Announce Type: new  Abstract: Reconstruction of electric fields plays an important role in the analysis, diagnosis, and monitoring of electromagnetic systems and especially in the characterization of their electromagnetic compatibility. Recovering the full field only from sparse measurements is challenging due to the limited sensor information and the complex spatial-temporal dynamics of physical fields. Recently, neural operator based models have been successfully applied in reconstruction problems of physical fields. However, existing methods usually rely on a fixed sensor layout and may lead to large errors on unseen sensor layouts, while retraining for each new sensor layout is computationally expensive and often impractical. Recent studies have explored neural operators for varying sensor configurations, but training them using sparse measurements data from only a limited number of sensor layouts remains challenging due to the lack of information to achieve gene
    
[^116]: 通过强化学习直接从硬件交互中实现极限状态下的可泛化竞速

    Generalizable Racing at the Limit Directly from Hardware Interaction via Reinforcement Learning

    [https://arxiv.org/abs/2612.38754](https://arxiv.org/abs/2612.38754)

    该论文提出基于模型的强化学习方法Infoprop Dyna，直接从真实硬件交互中学习，将学习到的动力学模型作为可信仿真器，从而无需精确仿真器和域随机化设计，即可在Mini Wheelbot不稳定平台上实现极限状态下的可泛化竞速。

    

    强化学习（RL）是将敏捷机器人推向性能极限的一种流行方法。大多数RL方法在随机化仿真中训练策略并部署到硬件上，但这样做需要大量的工程工作来设计精确的仿真器以及能够捕捉复杂近极限动力学的域随机化策略。在这项工作中，我们转而直接从硬件交互中学习激进的、可泛化的竞速，所用的平台是具有挑战性的不稳定平台——Mini Wheelbot。我们方法的核心是Infoprop Dyna，这是一种新近提出的基于模型的RL算法，其原则性的不确定性量化能够产生可靠的长时程推演。这使我们能够将学习到的动力学模型视为可信的仿真器，因此我们可以直接采用sim-to-real策略手册中的方法，例如任务上下文随机化和大规模并行化。我们引入了一种基于模型的数据增强方案，利用……

    arXiv:2612.38754v1 Announce Type: cross  Abstract: Reinforcement learning (RL) is a popular method for pushing agile robots to their performance limits. Most RL approaches train policies in randomized simulation and deploy them on hardware. However, doing so requires substantial engineering to design accurate simulators and domain randomization strategies that capture complex near-limit dynamics. In this work, we instead learn aggressive, generalizable racing directly from hardware interaction on a challenging, unstable platform, the Mini Wheelbot. Central to our approach is Infoprop Dyna, a recent model-based RL algorithm whose principled uncertainty quantification yields reliable long-horizon rollouts. This enables us to treat the learned dynamics model as a trusted simulator. Therefore, we can readily adopt strategies from the sim-to-real playbook, such as task context randomization and large-scale parallelization. We introduce a model-based data augmentation scheme that exploits th
    
[^117]: 具有拉普拉斯平滑核函数的累积量生成函数分类器

    Cumulant Generating Function Classifier with Laplacian Mollifying Kernel Function

    [https://arxiv.org/abs/2612.38751](https://arxiv.org/abs/2612.38751)

    本文提出用拉普拉斯概率密度函数替代高斯函数作为平滑核来改进累积量生成函数分类器（CGFC），证明其在各类数据集上同样有效，但由于倾斜参数的存在区间受平滑核方差影响，需引入约束优化。

    

    在本工作中，我们用一种新的无限支撑平滑核函数——拉普拉斯概率密度函数（PDF），对先前提出的累积量生成函数分类器（CGFC）进行了更新。原始的CGFC使用高斯PDF作为平滑核函数来平滑训练数据，而我们则使用拉普拉斯PDF。我们证明了采用拉普拉斯平滑核函数的CGFC与原始CGFC一样，也能适用于不同类型的数据集。然而，与原始CGFC不同，使用拉普拉斯平滑核函数进行分类的优化过程需要采用约束优化，因为为了使累积量生成函数在拉普拉斯PDF下存在，累积量生成函数中的倾斜参数必须限定在一个有限区间内。而且该区间直接受到所选平滑核方差的影响。

    arXiv:2612.38751v1 Announce Type: cross  Abstract: In this work, we update the previously introduced cumulant generating function classifier (CGFC) with a new infinite-support mollifying kernel function, called the Laplacian probability density function (PDF). The original CGFC uses the Gaussian PDF as a mollifying kernel function to mollify training data, while we use the Laplacian PDF. We show that the CGFC with Laplacian mollifying kernel function also works for different types of datasets as well as the original CGFC. However, the optimization process for the classification while using the Laplacian mollifying kernel function requires constrained optimization unlike the original CGFC, because the tilting parameter in the cumulant generating function has a finite interval in order for cumulant generating function to exist under the Laplacian PDF. And this interval is directly influenced by the selected mollifying kernel variance.
    
[^118]: 利用像素空间未来预测实现显著性引导的视觉强化学习

    Leveraging Pixel-Space Future Prediction for Saliency-Guided Visual Reinforcement Learning

    [https://arxiv.org/abs/2612.38739](https://arxiv.org/abs/2612.38739)

    该论文提出一种显著性引导的视觉强化学习方法，利用DeepLIFT计算像素对Q值的贡献并生成显著性掩码，通过惩罚掩码外像素被替换时Q值的变化来抑制无关背景特征的干扰，从而提升策略在视频背景等干扰环境下的鲁棒性。

    

    在视觉强化学习中，评论家（critic）可以学习利用来自预测图像的价值估计来评估当前动作。与任务无关的背景特征可能会影响这些估计。为了降低这种敏感性，我们对观测图像和预测图像均施加显著性引导。我们使用DeepLIFT来估计每个像素对动作价值（Q值）的贡献，并通过对得分进行阈值化处理以及应用形态学闭运算来生成二值掩码。在训练过程中，当掩码外的像素被替换时，我们会惩罚Q值的变化。掩码预测作为共享编码器的一个辅助任务。训练得到的策略可以直接从观测中选择动作，而无需预测未来帧或计算显著性图。我们使用标准背景训练策略，并在视频背景下进行评估。在50,000步时，我们比较了每种条件下三次运行（每个训练种子对应一次）的平均回报。通过预测……（原文在此处截断）

    arXiv:2612.38739v1 Announce Type: cross  Abstract: In visual reinforcement learning, a critic can learn to evaluate the current action using value estimates from predicted images. Background features unrelated to the task can influence these estimates. To reduce this sensitivity, we apply saliency guidance to both observed and predicted images. We use DeepLIFT to estimate each pixel's contribution to the action value (Q-value) and form binary masks by thresholding the scores and applying morphological closing. During training, we penalize changes in Q-values when pixels outside the masks are replaced. Mask prediction serves as an auxiliary task for the shared encoder. The trained policy selects actions directly from observations without predicting future frames or computing saliency maps. We trained policies with standard backgrounds and evaluated them with video backgrounds. At 50,000 steps, we compared mean returns across three runs per condition, one per training seed. With predicti
    
[^119]: 在IBM量子计算机上部署张量网络分类器

    Deploying Tensor Network classifiers on IBM quantum computers

    [https://arxiv.org/abs/2612.38735](https://arxiv.org/abs/2612.38735)

    该研究开发了量子树张量网络（QTTN）以实现量子比特动态复用，在IBM最新的量子芯片上成功部署了针对完整MNIST和Fashion-MNIST数据集的分类器，分别实现了88.2%和75.9%的测试准确率，创下量子推理准确率新纪录。

    

    我们在最新的Nighthawk R2 ibm_phoenix芯片上部署了针对完整的10类MNIST手写数字数据集和Fashion-MNIST数据集的预测器，创下了量子推理已报道测试准确率的新纪录。为此，我们为标准量子机器学习（QML）应用开发了量子树张量网络（QTTN），利用其独特的架构实现量子比特的动态复用。这使得可以在电路宽度与深度之间进行权衡，从而解决此前超出NISQ硬件能力范围的量子问题。由于电路采用经典方式训练，保持QTTN的低键维数可以将转换后电路的深度限制在实际可行的范围内，尽管这是以牺牲模型表达能力为代价的。映射到量子硬件后，我们在MNIST和Fashion-MNIST数据集上分别实现了88.2%和75.9%的测试准确率。据我们所知，这些是目前已报道的最高的……

    arXiv:2612.38735v1 Announce Type: cross  Abstract: We deploy a predictor for the full 10-class MNIST handwritten digits dataset and the Fashion-MNIST dataset on the latest Nighthawk R2 ibm_phoenix chip, setting a new record on reported test accuracies from quantum inference. To that end, we develop Quantum Tree Tensor Networks (QTTN) for standard Quantum Machine Learning (QML) applications, leveraging their unique architecture to enable dynamical reuse of qubits. This allows for trading circuit width against depth and consequently addressing quantum problems that were previously beyond the reach of NISQ hardware capabilities. As circuits are trained classically, keeping the QTTN's bond dimension low confines the depth of the transpiled circuits to practical bounds, albeit at the cost of the models' expressivity. Mapped to quantum hardware, we achieve test accuracies of 88.2% and 75.9%, for the MNIST and Fashion-MNIST dataset, respectively. To the best of our knowledge, these are the hi
    
[^120]: 刚体动力学的解析微分：基于 Articulus 的教程

    Analytical Differentiation of Rigid-Body Dynamics: A Tutorial with Articulus

    [https://arxiv.org/abs/2612.38728](https://arxiv.org/abs/2612.38728)

    本教程提出在体局部坐标系中微分递归逆动力学、并隐式微分正动力学且重用铰接体算法因子的方法，实现了无需构造雅可比矩阵、计算成本随刚体数量线性扩展的解析 JVP 和 VJP，并可扩展至接触、碰撞、模仿关节等多种场景。

    

    对铰接刚体动力学进行微分在轨迹优化、机器人学习和系统辨识中至关重要。根据应用的不同，研究者需要显式雅可比矩阵、方向敏感性（雅可比-向量积，JVP），或标量目标函数的梯度（向量-雅可比积，VJP）。本教程解释了如何在保持刚体动力学递归结构的同时解析地计算上述三者。两个核心思想贯穿了全文：一是在体局部坐标系中对递归逆动力学进行一次微分，二是在重用铰接体算法因子的同时对正动力学进行隐式微分。这两个思想共同产生了计算成本随刚体数量线性增长的 JVP 和 VJP，而无需显式构造雅可比矩阵。同样的思想还可以扩展到双边接触（包括接触拧矩梯度和冗余约束）、碰撞、模仿关节、离散李群步进，以及惯量和几何（摘要原文在此处截断）。

    arXiv:2612.38728v1 Announce Type: cross  Abstract: Differentiating articulated rigid-body dynamics is essential in trajectory optimization, robot learning, and system identification. Depending on the application, one needs explicit Jacobians, directional sensitivities (Jacobian-vector products, JVPs), or scalar-objective gradients (vector-Jacobian products, VJPs). This tutorial explains how to compute all three analytically while preserving the recursive structure of rigid-body dynamics. Two ideas carry most of the development: differentiating recursive inverse dynamics once in body-local frames, and differentiating forward dynamics implicitly while reusing the articulated-body algorithm's factors. Together they yield JVPs and VJPs whose cost scales linearly with the number of bodies, without forming a Jacobian. The same ideas extend to bilateral contacts (including contact-wrench gradients and redundant constraints), impacts, mimic joints, discrete Lie-group steps, and inertial and ge
    
[^121]: 现实噪声下的鲁棒算子学习

    Robust Operator Learning under Realistic Noise

    [https://arxiv.org/abs/2612.38722](https://arxiv.org/abs/2612.38722)

    本文提出通过匹配批量预测分布与含噪目标分布的训练方法，使神经算子在无需去噪步骤、架构改动或干净数据的情况下天然具备对现实噪声的鲁棒性。

    

    神经算子正在变革科学计算，有望在流体力学、气候科学和生物医学等领域将数小时的数值模拟压缩为毫秒级的推理。然而，这一承诺悄然依赖一个真实仪器很少能满足的前提：干净且完美测量的数据。传感器故障、运动伪影和环境干扰会以重尾的、空间或时间相关的噪声破坏真实测量数据。本文表明，鲁棒性不必以更高的计算或预处理成本为代价。通过训练算子使一批预测结果的分布与其含噪目标的分布相匹配，而不是强迫每个单独的预测去拟合其可能已被破坏的标签，我们得到了在设计上就对现实噪声鲁棒的神经算子，且无需单独的去噪阶段、无需修改网络架构、也无需访问干净的参考数据。

    arXiv:2612.38722v1 Announce Type: cross  Abstract: Neural operators are transforming scientific computing, promising to compress hours of numerical simulation into milliseconds of inference across fluid dynamics, climate science, and biomedicine. Yet this promise quietly assumes something real instruments rarely deliver: clean, perfectly measured data. Sensor faults, motion artifacts, and environmental interference corrupt real measurements with heavy-tailed, spatially or temporally correlated noise. Here we show that robustness does not have to come at a higher computational or pre-processing cost. By training an operator to match the distribution of a batch of predictions to the distribution of their noisy targets, rather than forcing each individual prediction to fit its own possibly corrupted label, we obtain neural operators that are robust to realistic noise by design, without a separate denoising stage, an architectural change, or access to clean reference data. A first-order pe
    
[^122]: 弱通信马尔可夫决策过程（MDP）中同步RVI Q学习的极小极大收敛速率

    Minimax Convergence Rates for Synchronous RVI Q-learning in Weakly Communicating MDPs

    [https://arxiv.org/abs/2612.38720](https://arxiv.org/abs/2612.38720)

    本文将弱通信MDP上同步RVI Q学习贪婪策略的期望次优性收敛速率提升至 Õ(n^{-1/6})，并通过构造实例证明该速率在相同步长下已是不可改进的极小极大最优速率。

    

    我们研究了同步相对值迭代（RVI）Q学习在有限平均奖励马尔可夫决策过程（MDP）上的有限时间性能。此前针对单链MDP，关于贪婪策略相对于最后一次Q迭代的期望次优性的最佳界为 O(n^{-1/10+ε})，其中 ε>0。我们从三个方面改进了这一结果。第一，在步长 α_n=(n+K_0)^{-2/3} 下，我们将收敛速率提升至 O(√(log(|S||A|))·(1+log(n))·n^{-1/6})，其中 |S| 和 |A| 分别为状态数和动作数。第二，我们的界适用于更广泛的弱通信MDP类别。第三，我们还建立了一个对所有 n 一致以高概率成立的 Õ(n^{-1/6}) 界。此外，我们构造了依赖于时域的实例，在相同步长下贪婪策略在这些实例上的次优性达到 Ω(n^{-1/6})，因此该速率无法被进一步改进。

    arXiv:2612.38720v1 Announce Type: cross  Abstract: We study the finite-time performance of synchronous relative value iteration (RVI) $Q$-learning on finite average-reward Markov decision processes (MDPs). The previous best bound on the expected suboptimality of the greedy policy with respect to the last $Q$-iterate was $O(n^{-1/10+\epsilon})$, $\epsilon>0$, for unichain MDPs. We improve on this result in three ways. First, with stepsizes $\alpha_n=(n+K_0)^{-2/3}$, we sharpen the rate to $O(\sqrt{\log(|\mathcal{S}||\mathcal{A}|)}\,(1+\log(n))\,n^{-1/6})$, where $|\mathcal{S}|$ and $|\mathcal{A}|$ are the numbers of states and actions. Second, our bounds hold for the broader class of weakly communicating MDPs. Third, we also establish an $\widetilde O(n^{-1/6})$ bound that holds with high probability uniformly over all $n$. We also construct horizon-dependent instances on which, under the same stepsizes, the greedy policy has suboptimality $\Omega(n^{-1/6})$, so this rate cannot be impr
    
[^123]: 耦合而非组合：面向免训练对齐的有用性与安全性次模耦合

    Coupled, Not Combined: Submodular Coupling of Helpfulness and Safety for Training-Free Alignment

    [https://arxiv.org/abs/2612.38706](https://arxiv.org/abs/2612.38706)

    提出耦合次模评分（CoSS），通过次模耦合将有用性与安全性要求配对共同评估，实现无需训练的大语言模型回复选择对齐。

    

    部署大语言模型智能体通常需要选择既有用又满足相关安全要求的回复。独立地为有用性和安全性打分的方法可能无法判断所推荐的动作是否同时尊重双方的要求：一个回复可能给出了恰当的警告，却同时推荐了违反该警告的行为。如果两个回复获得了相同的有用性和安全性分数，仅基于这些分数的选择规则就无法将它们区分开。我们提出了耦合次模评分，这是一种基于组合优化中近期“次模耦合”思想的回复选择方法。次模性刻画了边际收益递减的特性，使得覆盖相同信息的要求可以共享得分。耦合将分别评估有用性要求集合与安全性要求集合的独立规则，扩展为评估要求配对集合的规则。我们为每一对由一个有用性要求和一个安全性要求组成的配对赋予分数……（原文摘要在此处截断）

    arXiv:2612.38706v1 Announce Type: new  Abstract: Deploying LLM agents often requires selecting responses that are helpful and meet relevant safety requirements. Approaches that score helpfulness and safety independently can miss whether a recommended action respects requirements of both sides: a response may state an appropriate warning while recommending an action that violates it. If two responses receive the same helpfulness and safety scores, a selection rule based only on those scores cannot tell them apart. We present Coupled Submodular Scoring (CoSS), a method for response selection based on the recent idea of submodular coupling in combinatorial optimisation. Submodularity captures diminishing returns, allowing requirements that cover the same information to share credit. Coupling extends the separate rules for valuing sets of helpful and safety requirements to a rule for valuing sets of requirement pairs. We assign each pair of one helpful and one safety requirement a score be
    
[^124]: 线性索引器：理解并加速DeepSeek稀疏注意力

    Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention

    [https://arxiv.org/abs/2612.38694](https://arxiv.org/abs/2612.38694)

    该论文发现移除DeepSeek闪电索引器的逐头ReLU几乎不损害检索能力，据此提出无需训练的线性索引器，将64个查询头精确折叠为单一分数，使每个键的点积计算从64次降为1次，从而大幅加速稀疏注意力的预填充过程。

    

    DeepSeek的闪电索引器需要对每个查询与所有可见键进行评分，导致二次方复杂度的预填充成本。在我们256K上下文长度的DeepSeek-V4-Flash性能剖析中，该索引器占据了33.3%的预填充GPU忙碌时间。令人惊讶的是，我们发现移除其逐头的ReLU激活函数在很大程度上保留了检索能力。这一观察催生了线性索引器（Linear Indexer）——一种无需训练的方法，它将64个加权查询头精确地折叠为一个，再进行全局扫描，从而将每个键的64次查询-键点积减少为1次。得到的线性分数可直接用于选择参与注意力计算的键；若需更高的检索召回率，原始评分器可以对扩大后的线性候选列表进行重排序。我们的分析将这种高召回率归因于稳定的查询-键符号与头权重之间学习到的耦合关系，该模式在跨领域、不同上下文长度、不同检查点以及不同索引器架构中均被观察到。

    arXiv:2612.38694v1 Announce Type: cross  Abstract: DeepSeek's Lightning Indexer scores every query against all visible keys, incurring quadratic prefill cost. In our DeepSeek-V4-Flash profile at 256K context, it accounts for $33.3\%$ of prefill GPU busy time. Surprisingly, we find that removing its head-wise ReLUs largely preserves retrieval. This observation yields Linear Indexer, a training-free method that folds the 64 weighted query heads exactly into one before the global scan, reducing 64 query-key dot products per key to one. The resulting linear score directly selects keys for attention; for higher retrieval recall, the original scorer can rerank an enlarged linear shortlist. Our analysis links the high recall to learned coupling between stable query-key signs and head weights, a pattern observed across domains, context lengths, checkpoints, and Indexer architectures. On V4-Flash, Linear Indexer maintains performance comparable to the original model on LongBench-v2 and RULER at
    
[^125]: 自约束条件下两全其美赌博机的遗憾下界

    Regret Lower Bounds for Best-of-Both-Worlds Bandits under Self-Bounding Constraints

    [https://arxiv.org/abs/2612.38682](https://arxiv.org/abs/2612.38682)

    该论文证明了自约束条件下两全其美赌博机的最小最大遗憾下界，其与损坏水平相关的√(CS log(TΔ/C))项与Tsallis-INF算法已知上界的主项相匹配，并较已有下界结果有对数因子级别的改进。

    

    我们研究了自约束条件下“两全其美”（best-of-both-worlds）赌博机问题的遗憾下界。对于K个臂和T轮的情形，该约束要求遗憾至少为间隙参数Δ乘以除固定臂 i* 之外各臂的期望选择次数减去损坏水平C。当损失可能依赖于过去的动作时，我们证明了在C的中间取值范围内，所有策略的最小最大遗憾下界的阶为√(CS log(TΔ/C))，其中S=(K-1)/Δ。我们的下界在常数因子内匹配了Masoudian等人(2021)针对Tsallis-INF算法所得上界的主项，并将Ito等人(2021)下界中的√(CK/Δ)项改进了√(log(TΔ/C))量级的因子。当损失在第一轮开始前就已确定时，对于固定的K和Δ，最小最大遗憾中依赖于C的项的阶为√(CS)。对于依赖于臂的间隙参数，我们的下界表明……（摘要原文在此处截断）

    arXiv:2612.38682v1 Announce Type: cross  Abstract: We study regret lower bounds for best-of-both-worlds bandits under a self-bounding constraint. For $K$ arms and $T$ rounds, the constraint requires regret to be at least the gap parameter $\Delta$ times the expected number of selections of arms other than a fixed arm $i^*$ minus the corruption level $C$. When losses may depend on past actions, we prove a minimax lower bound of order $\sqrt{CS\log(T\Delta/C)}$ over all policies for an intermediate range of $C$, where $S=(K-1)/\Delta$. Our bound matches the leading term of the upper bound of \citet{Masoudian2021} for Tsallis-INF up to a constant factor and improves on the $\sqrt{CK/\Delta}$ term in the lower bound of \citet{Ito2021onoptimal} by a factor of order $\sqrt{\log(T\Delta/C)}$. When losses are determined before the first round, the term depending on $C$ in the minimax regret is of order $\sqrt{CS}$ for fixed $K$ and $\Delta$. For arm-dependent gap parameters, our lower bound fo
    
[^126]: 在事件处付费：事件条件化的循环状态跟踪与联想回忆

    Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall

    [https://arxiv.org/abs/2612.38664](https://arxiv.org/abs/2612.38664)

    该论文提出事件条件化的循环模块 FLINT 与 EGAM，把昂贵的状态转移计算集中到事件边界处、并以加法和位运算实现固定大小的联想记忆，使前向速度比 Gated DeltaNet-2 快 1.2 倍且大幅降低乘累加计算量。

    

    我们提出了一种事件条件化的循环模块，将状态转移计算与联想存储分离开来。FLINT 在每个 token 上仅维持低代价的对角携带状态，同时只在选定的事件处应用表达能力强的 Householder 变换。当事件门控在扫描前已知时，递归计算可以围绕事件边界进行重组，因此昂贵的转移计算量随事件数量而非序列长度增长。EGAM 通过二进制寻址、门控加法写入和归一化槽位读取提供固定大小的联想记忆。在共享骨干模块的基准测试中，组合模块在已知掩码密度 0.1、序列长度 2048 的设置下，前向执行速度比 Gated DeltaNet-2 快 1.2 倍。用加法和位运算替代记忆投影中的乘法，将混合器每 token 每层的乘累加（MACs）从 0.865M 降至 0.469M，同时伴随 1.262M 次累加/位运算，不含……（原文摘要截断）

    arXiv:2612.38664v1 Announce Type: cross  Abstract: We introduce an event-conditioned recurrent block that separates transition work from associative storage. FLINT maintains a low-cost diagonal carry at every token while applying expressive Householder transformations only at selected events. When the event gates are known before the scan, the recurrence can be reorganized around event boundaries, so the expensive transition work grows with the number of events and not with the sequence length. EGAM provides fixed-size associative memory through binary addressing, gated additive writes, and normalized slot reads. In a shared-backbone block benchmark, the combined block achieves 1.2x faster forward execution than Gated DeltaNet-2 at known-mask density 0.1 and length 2048. Replacing memory-projection multiplications with additive and bitwise operations reduces mixer multiply-accumulates (MACs) from 0.865M to 0.469M per token and layer, with 1.262M accumulate/bit operations, excluding the
    
[^127]: 基于参考条件化组合的无查询对抗人脸生成

    Query-Free Adversarial Face Generation via Reference-Conditioned Composition

    [https://arxiv.org/abs/2612.38662](https://arxiv.org/abs/2612.38662)

    该论文提出一种无查询对抗人脸生成方法，利用公开人脸库和替代识别模型，生成具有攻击者指定种族或性别属性、却被目标人脸识别系统接受为参考身份的对抗人脸，揭示了识别模型中属性与身份信息共存带来的安全隐患。

    

    人脸识别技术被广泛应用于安全敏感场景中的身份验证。验证系统会接受其表示（representation）与参考身份足够接近的人脸，这在学习到的用于区分身份的空间中定义了一个接受区域。即使该训练目标既未指定属性信息，也未明确约束属性在接受区域内的变化，属性信息仍然会与身份信息一同被编码。受这种共存现象的启发，我们研究了无查询（query-free）对抗人脸生成方法，使用公开的人脸库和可访问的识别模型作为对未见目标模型的替代。其目标是找到一个表示，使生成的人脸具有与参考身份不同的指定种族或性别属性，同时目标模型仍将其接受为参考身份。通过对所选属性类别的全局近似，将参考表示投影到该类别上可以产生候选表示，但拟合该近……（摘要在此处被截断）

    arXiv:2612.38662v1 Announce Type: cross  Abstract: Face recognition is widely deployed for identity verification in security-sensitive applications. Verification accepts faces whose representations lie sufficiently close to a reference, defining an acceptance region in a space learned to discriminate identities. Attribute information remains encoded alongside identity even though this objective neither specifies it nor explicitly constrains its variation within the accepted region. Motivated by this coexistence, we study query-free adversarial face generation using a public gallery and accessible recognition models as surrogates for an unseen target model. The goal is to find a representation that yields a face with a chosen race or gender different from the reference, while the target model accepts it as the reference identity. A global approximation of the chosen attribute class produces a candidate representation by projecting the reference representation onto it, but fitting the ap
    
[^128]: 船只会回来吗？在争议海上咽喉要道对恢复假设进行对冲

    Will the Ships Come Back? Hedging the Recovery Assumption at Contested Maritime Chokepoints

    [https://arxiv.org/abs/2612.38648](https://arxiv.org/abs/2612.38648)

    该论文利用28个海上咽喉要道的卫星交通量数据，提出将“恢复”与“持续”两种情景等权重组合的对冲式预测方法，在不牺牲平均预测准确性的前提下，将严重预测错误的发生率从5.4%降至0.6%，为依赖可靠通行能力的规划者提供了应对交通中断后不确定恢复前景的实用工具。

    

    当通过海上咽喉要道的交通量急剧下降时，依赖该通道的规划者必须在几天内决定是否按恢复正常来制定计划。我们追问这一假设正确的频率有多大，以及当它出错时的代价是什么。利用2019年1月至2026年9月期间28个咽喉要道的每日卫星交通量计数，我们识别出26个通道上334次首周急剧下降事件，并对每一次事件进行后续60天的跟踪。下降幅度的中位数保持其首周深度的24%，但28%的下降事件保持至少一半的深度（95%区间为21-36%），而仅含噪声的安慰剂对照中这一比例仅为6%。随后我们比较了第七天做出的情景预测。假设恢复对大多数下降事件是准确的，但对少数情况则非常错误。恢复情景与持续情景的等权重组合在平均得分上与单纯假设恢复没有显著差异，但大错误从下降事件的5.4%降至0.6%，对于需要可靠通行能力的规划者而言，损失显著更低。

    arXiv:2612.38648v1 Announce Type: new  Abstract: When traffic through a maritime chokepoint falls sharply, planners who depend on the passage must decide within days whether to plan for a return to normal. We ask how often that assumption is right and what it costs when it is wrong. Using daily satellite-derived transit counts for 28 chokepoints from January 2019 to September 2026, we identify 334 sharp first-week falls at 26 passages and follow each for a further 60 days. The median fall keeps 24% of its first-week depth, but 28% of falls keep at least half (95% interval 21-36%), against 6% in a noise-only placebo. We then compare day-seven scenario forecasts. Assuming recovery is accurate for most falls and very wrong for a few. An equal-weight pool of a recovery scenario and a hold scenario has no significantly different average score from recovery, but large errors fall from 5.4% to 0.6% of falls, and losses are significantly lower for planners who need dependable throughput. We pr
    
[^129]: Tau2Braak：基于离散流匹配的无需MRI的阿尔茨海默病Tau-PET Braak分期

    Tau2Braak: MRI-Free Tau-PET Braak Staging via Discrete Flow Matching for Alzheimer's Disease

    [https://arxiv.org/abs/2612.38638](https://arxiv.org/abs/2612.38638)

    该论文提出Tau2Braak方法，利用离散流匹配技术仅从单次Tau-PET扫描即可实现无需MRI的阿尔茨海默病Braak分期（0至VI期），并通过规则推演验证分期结果、用合成数据扩充训练集，从而降低检查成本并提升可及性。

    

    大多数阿尔茨海默病的正电子发射断层扫描（PET）研究报告的是淀粉样蛋白阳性结果，而Tau-PET Braak分期则能显示神经纤维缠结的扩散程度。自动化的Braak分期通常需要结构MRI——这是第二次扫描，既增加成本又常常无法获得——或者用群体模板替代受试者自身的解剖结构。我们假设仅凭Tau-PET就足以完成分期，并提出了Tau2Braak方法，可对单次[18F]MK-6240 Tau-PET扫描进行从Braak 0期到VI期的分期，具有三项创新贡献：（1）无需MRI的Braak分期，（2）基于规则推演的生成式解剖结构，以及（3）带标签的合成Tau-PET数据生成（SynTauGen）。离散流匹配仅从PET图像中采样出合理的Braak解剖结构，并由一个序数网络对这些采样结果的预测取平均。在每个样本上读取专家规则，当这些规则推演结果一致时即可确认分期结果，其余不一致的情况则标记为需要MRI进一步检查；同时，合成扫描数据用于平衡和扩充训练集。

    arXiv:2612.38638v1 Announce Type: cross  Abstract: Most positron emission tomography (PET) studies of Alzheimer's disease report amyloid positivity, whereas Tau-PET Braak staging shows how far neurofibrillary tangles have spread. Automated Braak staging needs a structural MRI, a second scan that adds cost and is often unavailable, or replaces the subject's anatomy with a population template. We hypothesize that Tau-PET alone suffices and present Tau2Braak, which stages a single [18F]MK-6240 Tau-PET scan from Braak 0 to VI, with three novel contributions: (1) MRI-Free Braak Staging, (2) Generative Anatomy with Rule Rollouts and (3) Labeled Synthetic Tau-PET Generation (SynTauGen). Discrete flow matching samples plausible Braak anatomies from PET alone, and one ordinal network averages its prediction over them. Reading the expert rule on every sample certifies the stage when these rule rollouts agree and flags the rest for MRI, and synthetic scans balance and expand the training set. Aga
    
[^130]: Memor：为空间智能扩展灵活的记忆解码

    Memor: Scaling Flexible Memory Decoding for Spatial Intelligence

    [https://arxiv.org/abs/2612.38632](https://arxiv.org/abs/2612.38632)

    提出统一场景记忆模型 Memor，通过位姿与几何预训练构建一份潜在场景记忆，让 3D 点、相机光线、语言、生成等各类任务以各自查询读取同一记忆，冻结骨干仅训练解码器，即可在最多 2,048 个视图上无需光束法平差便达到或超越 SfM。

    

    空间智能模型大多是针对单个任务单独构建的，但它们共享一个核心计算：将图像编码为潜在场景记忆并从中读取信息。由于许多此类任务依赖于相机运动和度量三维结构，我们提出一个问题：仅凭位姿和几何预训练，能否产生一个服务于所有任务的统一记忆？我们以 Memor 给出肯定答案：在该模型中，任何任务都可以用自己的查询来读取同一份记忆，查询形式涵盖三维点、相机光线，乃至语言和用于生成的噪声标记。相同的权重既可以离线地在所有视图上构建记忆，也可以在视图陆续到来时在线构建。Memor 随着模型和数据规模持续提升：在 60 亿参数规模下，它是离线和在线场景中最精确的前馈式重建模型，并且在无需光束法平差（bundle adjustment）的情况下，在多达 2,048 个视图上达到或超越 SfM 的性能。我们冻结骨干网络，仅训练各任务的解码器，且只使用预训练 GPU 时数的一小部分，这些解码器即可媲美或超越专门的方法。

    arXiv:2612.38632v1 Announce Type: cross  Abstract: Models for spatial intelligence are largely built per task, yet they share one computation: they encode images into a latent scene memory and read it out. Since many of these tasks depend on camera motion and metric 3D structure, we ask: can pose and geometry pretraining alone produce one memory that serves them all? We answer with Memor, in which any task can read the same memory with its own queries, ranging from 3D points and camera rays to language and noisy tokens for generation. The same weights build the memory offline over all views or online as views arrive. Memor keeps improving with model and data scale: at 6B parameters it is the most accurate feed-forward reconstruction model offline and online and, without bundle adjustment, matches or outperforms SfM on up to 2,048 views. We freeze the backbone and train only the task decoders, using a small fraction of the pretraining GPU-hours. They rival or outperform specialized meth
    
[^131]: ConvT3：面向卷积状态空间模型的结构化状态核

    ConvT3: Structured State Kernels for Convolutional State Space Models

    [https://arxiv.org/abs/2612.38631](https://arxiv.org/abs/2612.38631)

    ConvT3通过结构化三对角Toeplitz张量等价实现了带扩展3x3状态核的卷积状态空间模型，突破了以往仅限1x1状态核的建模能力限制，并借助张量对角化实现了高效的并行训练。

    

    对长时空序列进行建模需要同时捕捉复杂的空间相关性与时间依赖关系。卷积状态空间模型已被提出，通过张量值状态与卷积核的卷积运算将空间建模引入状态空间模型。然而，出于计算可行性的考虑，现有实现仍局限于1x1状态核，这限制了ConvSSMs的建模能力。我们提出了一种新颖的时空模型ConvT3（使用三对角Toeplitz张量的ConvSSM），旨在等价地实现具有扩展3x3状态核的ConvSSMs。ConvT3将其对应张量的状态核结构化为：在隐藏状态维度上由结构化SSM矩阵构成，在空间维度上由受约束的三对角Toeplitz张量构成。我们证明该结构化张量可以被对角化，从而在利用3x3状态卷积的同时实现高效的并行训练（摘要原文在此处截断）。

    arXiv:2612.38631v1 Announce Type: cross  Abstract: Modeling long spatiotemporal sequences requires capturing both complex spatial correlations and temporal dependencies. Convolutional State Space Models (ConvSSMs) have been proposed to incorporate spatial modeling in State Space Models (SSMs) using the convolution of tensor-valued states and kernels. Yet, existing implementations remain limited to 1x1 state kernels for computational feasibility, which limits the modeling capacity of ConvSSMs. We introduce a novel spatiotemporal model, ConvT3 (ConvSSM using Tridiagonal Toeplitz Tensors, designed to equivalently realize ConvSSMs with extended 3x3 state kernels. ConvT3 structures a state kernel for its corresponding tensor to be composed as a structured SSM matrix on hidden state dimensions and a constrained tridiagonal Toeplitz tensor on spatial dimensions. We show that the structured tensor can be diagonalized, which enables efficient parallel training while leveraging 3x3 state convolu
    
[^132]: ERP-JEPA：面向企业软件规划的潜在世界模型

    ERP-JEPA: A Latent World Model for Planning in Enterprise Software

    [https://arxiv.org/abs/2612.38630](https://arxiv.org/abs/2612.38630)

    提出ERP-JEPA——一个动作条件化的联合嵌入世界模型，可直接预测ERP软件中下一页面与隐藏数据库状态的潜在表示（无需生成文本），并发布首个将企业GUI动作与隐藏业务状态配对的公开数据集ERP-200k（含21.8万条ERPNext转换记录），在未见文档类型的规划任务中以68.9%的平均准确率超越各基线。

    

    企业资源规划（ERP）软件隐藏了其大部分状态：一次点击既可能改变可见的表单界面，同时又可能在数据库中移动库存或过账分类账条目，因此ERP软件的世界模型必须同时预测下一页面和隐藏的业务状态。我们提出了ERP-JEPA，这是一个动作条件化的联合嵌入世界模型，它直接预测学习到的下一页面和数据库的潜在表示，而无需生成文本。我们还发布了ERP-200k数据集，包含218,509条ERPNext转换记录，这些记录在含合成记录的自托管部署中采集，每次动作前后均记录了数据库状态；据我们所知，这是首个将企业GUI动作与隐藏业务状态配对的公开数据集。我们在四种训练中从未见过的文档类型上进行评估。在规划任务（即选择哪个候选动作能够产生给定的数据库变化）中，ERP-JEPA在三次运行中平均以68.9%的准确率选出正确动作，并将其排在每个基线方法之上。

    arXiv:2612.38630v1 Announce Type: new  Abstract: Enterprise resource planning (ERP) software hides most of its state: one click can change the visible form while also moving stock or posting ledger entries in the database, so a world model of ERP software must predict both the next page and the hidden business state. We present ERP-JEPA, an action-conditioned joint-embedding world model that predicts learned latents of the next page and of the database, without generating text. We also release ERP-200k, 218,509 ERPNext transitions recorded with the database before and after every action in a self-hosted deployment with synthetic records; to our knowledge it is the first public dataset that pairs enterprise GUI actions with hidden business states. We evaluate on four document types never seen in training. In Planning, choosing which candidate action produces a given database change, ERP-JEPA picks the correct action in 68.9% of cases on average over three runs and ranks it above each wr
    
[^133]: 量子搜索辅助的采样注意力：付费经典访问、批量相干评估与复杂度界

    Quantum Search-Assisted Sampled Attention: Paid Classical Access, Batched Coherent Evaluation, and Complexity Bounds

    [https://arxiv.org/abs/2612.38629](https://arxiv.org/abs/2612.38629)

    本文提出一种无需免费QRAM、在付费经典访问模型下的量子搜索辅助采样注意力算法，可同时近似因果注意力的前向输出与反向梯度，并给出完整的精度与复杂度界。

    

    因果自注意力机制在长度为 $n$ 的序列上、头维度为 $h$ 时，涉及 $n(n+1)/2$ 个可采纳的查询—键对，精确的成对评估需要 $\Theta(n^2 h)$ 次标量乘加运算。我们提出了一种在付费经典访问模型下（即不依赖免费 QRAM）的量子搜索辅助算法，该算法能够近似单个因果注意力头的完整经典前向输出以及三个经典局部反向梯度数组 $(dQ, dK, dV)$。我们构建了前向和局部反向随机估计器，避免了共享键上的跨查询偏差累积，并配备了一套完整的量子报告协议，对所有数据加载、可逆路由、反计算、归一化和经典聚合操作进行计费。在多达 $\nu$ 次调用、联合失败预算为 $\delta$ 的条件下，我们证明了显式的精度与工作空间界：对于固定的头维度、输入范数尺度和容差，当块宽度 $t$……

    arXiv:2612.38629v1 Announce Type: new  Abstract: Causal self-attention over a sequence of length $n$ with head dimension $h$ involves $n(n+1)/2$ admissible query--key pairs, requiring $\Theta(n^2 h)$ scalar multiply-adds for exact pairwise evaluation. We present a quantum search-assisted algorithm under a paid classical-access model (without free QRAM) that approximates both the full classical forward output and the three classical local backward gradient arrays $(dQ, dK, dV)$ of a single causal attention head. We construct forward and local backward randomized estimators that avoid cross-query bias accumulation on shared keys, together with a complete quantum reporting protocol that charges all data loading, reversible routing, uncomputation, normalization, and classical aggregation. Across up to $\nu$ invocations with joint failure budget $\delta$, we prove explicit accuracy and work--space bounds: for fixed head dimensions, input norm scales, and tolerances, when the block width $t$
    
[^134]: 学习在何处能遇见新知：一个形式化的“相邻可能”及其在混沌动力学上的检验

    Where learning can meet the new: a formal adjacent possible, tested on chaotic dynamics

    [https://arxiv.org/abs/2612.38619](https://arxiv.org/abs/2612.38619)

    该论文将Kauffman的“相邻可能”形式化为学习系统的能力边界——即超出经验一步、且由自身数据提取的知识恰好能提升预测的新情境——并提出一个无需新数据即可预先计算的比值来预判知识外推的收益，在混沌流学习实验中该比值在181个条件下成功排序收益，并达到约90%的oracle决策收益。

    

    Kauffman的“相邻可能”概念迄今主要用于描述新奇事物如何产生。我们将一个学习系统的相邻可能定义为：超出其经验一步之遥的情境——在这些情境中，施加从其自身数据中提取的知识，能使系统比无辅助时更好地预测新数据——并在学习混沌流的网络上对其进行检验。当流在预测时域上发生强烈拉伸时，这种知识的作用范围会随之变窄。在短步长映射的近线性区间中，将数据的斜率施加于刚好超出数据范围之外的位置，可使邻近未见区域的损失降低4至12倍；而在数据本身之上或远离数据之处收益较小，错误的斜率则有害。一个在接触任何新数据之前、仅由已访问区域与学习器状态计算出的比值，在四项测试（其中三项为新测试）共181个条件下对收益进行了排序；在有测量的地方，依据该比值做出的决策可获得约90%的oracle收益。当规律本身发生改变时，误差体现在数值而非斜率上，而预先……（原文摘要在此处截断）

    arXiv:2612.38619v1 Announce Type: new  Abstract: Kauffman's adjacent possible has so far mostly described how novelties arise. We define the adjacent possible of a learning system as the situations one step beyond its experience where imposing knowledge drawn from its own data makes it predict new data better than unaided, and test it on networks learning chaotic flows. The reach of that knowledge narrows where the flow stretches strongly over the prediction horizon. In the nearly linear regime of short-step maps, imposing the data's slopes just beyond the data lowers the loss in a nearby unseen region 4 to 12 times; on the data or far from them they give less, and wrong slopes harm. A ratio computed before any new data, from the visited region and the learner's state, orders the benefit on 181 conditions in four tests, three new; where measured, deciding by it obtained about 90% of an oracle's benefit. When the law itself changes, the error is in the values, not the slopes, and prepar
    
[^135]: 异构分布漂移下多变量时间序列预测的保形预测

    Conformal Prediction for Multivariate Time Series Forecasting Under Heterogeneous Distribution Shifts

    [https://arxiv.org/abs/2612.38617](https://arxiv.org/abs/2612.38617)

    提出了边界感知保形重校准（BaCR），通过统一重校准器与逐分量跟踪器两种互补机制，解决多变量时间序列预测中异构分布漂移导致的分量级覆盖率失效问题。

    

    多变量时间序列预测上的保形预测能够提供以高概率覆盖真实值的预测区间，从而支持不确定性下的可靠决策。现有的保形方法通常针对所有分量的边际覆盖率，并依赖于校准数据与未来预测数据具有在重排序下保持不变的联合分布这一假设。然而，分布漂移在时间序列中十分常见，违反了这一不变性假设；而且在多变量场景下，分布漂移还可能在各分量之间呈现异构性，导致针对特定分量的覆盖率失效。在本文中，我们提出了边界感知保形重校准，它结合了两种互补机制：一是统一重校准器，用于周期性地调整构建预测区间所使用的分位数估计；二是逐分量跟踪器，用于提供即时的在线区间……（摘要内容在此处被截断）

    arXiv:2612.38617v1 Announce Type: new  Abstract: $\textit{Conformal prediction on multivariate time series forecasting}$ provides intervals that cover true values with high probability, supporting reliable decision-making under uncertainty. Existing conformal methods typically target marginal coverage across all components and rely on the assumption that calibration and future forecast data have a joint distribution invariant under reordering. However, distribution shifts are common in time series, violating this invariance assumption, and can furthermore be heterogeneous across components in multivariate settings, leading to component-specific coverage failures. In this paper, we propose $\textit{Boundary-aware Conformal Recalibration}$ (BaCR), which combines two complementary mechanisms: $\textit{a unified recalibrator}$ that periodically adapts the quantile estimates used to construct prediction intervals, and $\textit{component-wise trackers}$ that provide immediate online interval
    
[^136]: 比较监督目标能识别出什么？将监督向量与候选权重分配相分离

    What Does Comparing Supervision Targets Identify? Separating Supervised Vectors from Candidate Weighting

    [https://arxiv.org/abs/2612.38601](https://arxiv.org/abs/2612.38601)

    该研究表明，在对称对比训练中，即使监督目标本身表现不佳，仅改变候选权重的计算方式（用参考目标计算权重而保留重缩放的向量）即可提升正确概念的平均排名，说明监督向量与候选权重分配的作用是可分离的。

    

    在对称对比训练中，目标向量指定了需要匹配的内容，并影响更新中每个候选的权重。如果一个目标在普通训练方式下表现不佳，当我们仅改变这些权重的计算方式时，它是否仍能发挥作用？我们为20名参与者分别训练了脑电图（EEG）模型。对于每个参与者，我们合并了三个随机种子上的得分，并使用模型特定的神经模板对166个概念进行排序。这些概念曾用于模型开发。对参考目标的坐标进行重新缩放，使正确概念的平均排名恶化了1.09位；而保留重缩放后的向量、但改为从参考目标计算权重，相对于同一基线则使平均排名提高了0.40位。仅匹配AdamW更新的长度并不能恢复这一增益。这种逆转发生在一个人工构建的目标上。对于两个来自未模糊或裁剪图像的目标，证据……（原文摘要到此截断）

    arXiv:2612.38601v1 Announce Type: new  Abstract: In symmetric contrastive training, target vectors specify what to match and influence the weight of each candidate in the update. Can a target that performs poorly under ordinary training still help if we change only how those weights are computed? We trained separate electroencephalography (EEG) models for 20 participants. For each participant, we combined scores across three seeds and ranked 166 concepts using model-specific neural templates. These concepts had been used in model development. Rescaling the coordinates of a reference target worsened the mean rank of the correct concept by 1.09 positions. Keeping the rescaled vectors but computing the weights from the reference instead improved mean rank by 0.40 positions relative to the same baseline. Matching the lengths of the AdamW updates alone did not recover this gain. The reversal occurred for a constructed target. For two targets derived from unblurred or cropped images, the evi
    
[^137]: 表征对齐失败后的推理修复

    Repair Inference after Representation-Alignment Failure

    [https://arxiv.org/abs/2612.38591](https://arxiv.org/abs/2612.38591)

    该论文在EEG到图像检索任务中比较了岭回归与Procrustes对齐映射的半径替换与方向替换，发现对于未参与编码器训练的参与者，半径替换能恢复更多检索准确率，并提出利用评估标签计算精确准确率界限来选择缩放系数的方法。

    

    当对齐映射降低了检索准确率时，我们应该替换哪个组件？通过对其输出进行重新缩放能否恢复原始准确率？我们在脑电（EEG）到图像检索任务中，比较了岭回归映射与Procrustes映射之间的半径替换和方向替换。在THINGS-EEG2数据集上，对于参与编码器训练与未参与训练的参与者，方向更能解释两种映射之间准确率差距的变化。替换半径对两组参与者都有帮助，因此在这种对比中其收益大体抵消。对于未参与训练的参与者，在初始TSconv实验中，半径替换比方向替换多恢复3.46个百分点的准确率，在另外三个训练种子上平均多恢复3.04个百分点。但这种排序在第二个参与者队列中并未再现。随后，我们利用评估标签计算精确的准确率界限，以便在恢复均值之前为固定的、中心化的输出选择正缩放系数。对于第二个EEG编码器，一个共享的s（摘要在此处截断）

    arXiv:2612.38591v1 Announce Type: new  Abstract: When an alignment map reduces retrieval accuracy, which component should we replace, and can rescaling its output restore the original accuracy? We compare radius and direction swaps between ridge and Procrustes maps for electroencephalography (EEG) to image retrieval. On THINGS-EEG2, direction explains more of the change in the accuracy gap between maps across participants included in versus excluded from encoder training. Replacing the radius helps both groups, so its gains largely cancel in this contrast. For excluded participants, radius replacement recovers 3.46 percentage points more than direction replacement in the initial TSconv experiment and 3.04 points on average across three additional training seeds. The ordering does not recur in a second cohort. We then compute exact accuracy bounds using evaluation labels to choose positive scales for fixed, centered outputs before restoring the mean. For a second EEG encoder, a shared s
    
[^138]: 逆转阻塞：哪些步骤必须保留在Transformer的思维链中？

    Reversal Blocking: Which Steps Must Stay in a Transformer's Chain of Thought?

    [https://arxiv.org/abs/2612.38583](https://arxiv.org/abs/2612.38583)

    该论文发现了“逆转阻塞”这一普遍现象：交换推理步骤的先后顺序会导致无思维链推理的Transformer准确率大幅下降，揭示了模型“计算结果”与“复用结果”之间的关键差距。

    

    语言模型何时必须写下中间结果才能继续推理？我们发现了“逆转阻塞”，这是一种在无思维链推理中普遍存在的不对称现象。在同一条数值轨迹上，仅仅交换操作的先后顺序（一次查找或一次模加法），就会使循环模型的准确率从76.5%降至16.0%，27B非循环模型的准确率从82.0%降至14.5%——即使循环模型能够在单次前向传播中连续执行六次查找。在来自13个模型家族的31个Transformer中，每个模型都在某些操作上出现阻塞；来自10个家族、参数规模跨越250倍的21个模型在同一种基本算术运算上停滞不前。逆转阻塞揭示了“计算出一个结果”与“复用该结果”之间的差距。内部串行组合要求中间结果足够早地形成，并以可复用的表示形式存在。在我们检查的非循环Transformer中，大多数精确算术计算仅在最后四分之一的层中才出现。

    arXiv:2612.38583v1 Announce Type: new  Abstract: When must a language model write down an intermediate result to continue reasoning? We identify Reversal Blocking, a widespread asymmetry in reasoning without chain-of-thought (CoT). Along the same numerical trajectory, swapping which operation comes first (a lookup or a modular addition) drops accuracy from 76.5% to 16.0% in a looped model and 82.0% to 14.5% in a 27B non-looped model, even when a looped model chains six consecutive lookups in one forward pass. Across 31 Transformers from 13 families, every model blocks on some operation; 21 models from 10 families spanning a 250-fold parameter range stall on the same elementary arithmetic. Reversal Blocking exposes a gap between computing a result and reusing it. Internal serial composition requires intermediate results to form early enough and in a reusable representation. In the non-looped Transformers we inspect, most exact arithmetic emerges only in the final quarter of layers; in t
    
[^139]: 乘积流形上用于生成式强化学习的信赖域Q-伴随匹配

    Trust Region Q-Adjoint Matching on Product Manifolds for Genarative Reinforcement Learning

    [https://arxiv.org/abs/2612.38580](https://arxiv.org/abs/2612.38580)

    该论文将信赖域Q-伴随匹配扩展到欧几里得空间与三维旋转群的乘积流形，通过构造高斯-热核联合路径并推导出考虑坐标系运动的精简伴随方程，为基于黎曼流匹配的策略提供了熵正则最优漂移是连续更新唯一平稳点的理论保证。

    

    借助黎曼流匹配，视觉-语言-动作策略可以直接在旋转群上学习末端执行器的旋转。要通过强化学习改进此类策略，需要一种方法将其旋转流作为评价器引导更新的参考。直接应用欧几里得Q-伴随匹配会遇到两个困难：其高斯采样规则依赖于训练期间所使用的概率路径，且其反向方程忽略了角速度所处坐标系的旋转。在本文中，我们将信赖域Q-伴随匹配扩展到欧几里得空间与三维旋转群的乘积流形上。我们构造了高斯与热核的联合路径，并推导出一个精简的伴随形式，该形式通过李括号来刻画坐标系的运动。在正则性与支撑集假设下，我们证明了熵正则化最优漂移是连续精简更新在函数空间中的唯一平稳漂移。

    arXiv:2612.38580v1 Announce Type: new  Abstract: With Riemannian flow matching, a vision-language-action policy can learn end-effector rotations directly on the rotation group. Improving such a policy through reinforcement learning requires a way to use its rotational flow as the reference for critic-guided updates. Direct application of Euclidean Q-adjoint matching poses two difficulties. Its Gaussian sampling rule depends on the probability path used during training, and its backward equation omits the rotation of the frame in which angular velocities are expressed. In this article, we extend trust-region Q-adjoint matching to products of Euclidean spaces and three-dimensional rotation groups. We construct a joint Gaussian and heat-kernel path and derive a lean adjoint that accounts for frame motion through a Lie bracket. Under regularity and support assumptions, we prove that the entropy-regularized optimal drift is the unique stationary drift of the continuous lean update in functi
    
[^140]: 记忆即程序：智能体应当运行其经验，而非重读它吗？

    Memory as Program: Should Agents Run Their Experience Instead of Rereading It?

    [https://arxiv.org/abs/2612.38570](https://arxiv.org/abs/2612.38570)

    该论文提出MemAP框架，将智能体积累的经验配置为可执行程序，使其在决策时主动检索可迁移经验、计算基于回报的动作价值并强制执行动作许可约束，从而超越传统上仅将记忆作为建议性上下文供模型解读的被动方式。

    

    记忆使LLM智能体能够将过去交互中的经验带入新的情境，让以往的成功与失败为其决策提供参考。然而，许多系统只是将检索到的记忆作为上下文提供，而其对动作选择的影响则交给模型自行解读。以这种方式使用的记忆仍然只是建议性的——它暗示应该做什么，却无法显式地决定动作的许可性或候选值。我们提出了“记忆即程序”框架，该框架通过由积累经验所配置的可执行程序来表达智能体的控制策略。MemAP通过可编程的符号化接口暴露记忆痕迹，使可执行程序能够比较其决策上下文并利用相关反馈。在执行过程中，这些程序检索可迁移的经验、计算基于回报的动作价值，并强制执行许可性约束；当回报支持不足时，则利用新颖性引导探索。

    arXiv:2612.38570v1 Announce Type: new  Abstract: Memory allows LLM agents to carry experience from past interactions into new situations, where earlier successes and failures can inform their decisions. Yet many systems supply retrieved memories as context, leaving their influence on action selection to the model's interpretation. Memory used this way remains advisory, suggesting what to do without explicitly determining action admissibility or candidate values. We introduce Memory as Program (MemAP), a framework that expresses an agent's control policy through executable programs configured by accumulated experience. MemAP exposes memory traces through a programmable symbolic interface, allowing executable programs to compare their decision contexts and use the associated feedback. During execution, these programs retrieve transferable experience, compute return-grounded action values, and enforce admissibility constraints, using novelty to guide exploration when return support is ins
    
[^141]: 基于单一癫痫中心25万小时临床记录训练的脑电图基础模型

    An EEG foundation model trained on 250,000 hours of clinical recordings from a single epilepsy center

    [https://arxiv.org/abs/2612.38557](https://arxiv.org/abs/2612.38557)

    该研究在单一癫痫中心约25万小时临床脑电图上预训练了无需脑电图专用架构的通用分层视觉Transformer基础模型（EPI-250K/EPI-300K），构建了迄今最大的单中心脑电图预训练语料库，并在冻结状态下于21个公开任务上与五个开源基础模型进行了对比评估。

    

    脑电图（EEG）是诊断癫痫及其他神经系统疾病的核心手段，但其阅片费时费力，且专家之间的判读一致性仅处于中等水平。基础模型有望通过学习一种可跨多个临床任务复用的统一表示来减轻这一负担。然而，现有模型的预训练规模有限、依赖脑电图专用的架构，且常在与预训练数据重叠的数据集上评估。我们基于一家癫痫中心8,352名患者的约25万小时临床脑电图，通过联合嵌入预测方法预训练了一个通用的分层视觉Transformer（EPI-250K），无需脑电图专用分词器；据我们所知，这是规模最大的单中心脑电图预训练语料库。导联蒙太奇被简化为六个区域平均信号，各区域分别编码并通过头皮坐标进行空间定位。EPI-300K在此基础上额外加入5万小时生成的阵发性脑电图。两个模型均以冻结方式与五个开源基础模型在21个公开任务上进行对比评估……（原文摘要在此处截断）

    arXiv:2612.38557v1 Announce Type: new  Abstract: Electroencephalography (EEG) is central to diagnosing epilepsy and other neurological diseases, yet laborious to read and only moderately reproducible between experts. Foundation models could ease this burden by learning one representation reusable across many clinical tasks. Existing models, however, are limited in pretraining scale, rely on EEG-specific architectures and are often evaluated on data seen in pretraining. We pretrained a generic hierarchical vision transformer (EPI-250K), without EEG-specific tokenizers, by joint-embedding prediction on about 250,000 hours of clinical EEG from 8,352 patients at one epilepsy center, to our knowledge the largest single-site EEG pretraining corpus. Montages were reduced to six regional averages, each encoded separately and located by scalp coordinates. EPI-300K added 50,000 hours of generated paroxysmal EEG. Both models were evaluated frozen against five open foundation models on 21 public t
    
[^142]: AutoSandbox：以驾驶日志作为沙盒实现端到端驾驶的高效强化学习

    AutoSandbox: Driving Logs as Sandboxes for Efficient Reinforcement Learning of End-to-End Driving

    [https://arxiv.org/abs/2612.38555](https://arxiv.org/abs/2612.38555)

    该论文提出 AutoSandbox，将带标注的驾驶日志编译为具备反应式交通、可验证奖励和可重置状态的沙盒任务，并配合 DMR-PPO 算法在决定性时刻前重启训练、将特权标注仅传递给评论家网络且给出偏差理论界限，从而低成本实现大规模闭环强化学习驱动的端到端自动驾驶。

    

    端到端自动驾驶目前主要依赖对专家日志的模仿，这种范式存在分布偏移、因果混淆和演示不完美等问题。强化学习（RL）有望提供闭环鲁棒性且不继承专家偏差，但仍受限于大规模闭环交互的成本。我们转而在日志本身上实现闭环：AutoSandbox 将带标注的驾驶日志编译为经过验证的任务，这些任务具备反应式交通、可验证的奖励和可重置的状态，并通过在特征空间中渲染观测，使大规模闭环强化学习变得经济可行。DMR-PPO（决定性时刻重启 PPO）将特权标注保留在学习器内部：它在日志中的决定性时刻之前重启训练，并将标注传递给评论家（critic）网络，同时对重启所引入的偏差给出了形式化界限。该方法在 Bench2Drive 上使用来自两种不同驾驶风格专家的日志和两种感知进行评估……（原文摘要在此处截断）

    arXiv:2612.38555v1 Announce Type: cross  Abstract: End-to-end autonomous driving is dominated by imitation of expert logs, a paradigm that suffers from distribution shift, causal confusion, and imperfect demonstrations. Reinforcement learning (RL) promises closed-loop robustness without inheriting expert biases, but remains constrained by the cost of closed-loop interaction at scale. We instead close the loop on the logs themselves: AutoSandbox compiles annotated driving logs into validated tasks with reactive traffic, verifiable rewards, and resettable states, rendering observations in the feature space to make large-scale closed-loop RL affordable. DMR-PPO (Decisive-Moment Restart PPO) keeps the privileged annotations inside the learner: it restarts training before decisive moments in the logs and channels annotations to the critic, with a formal bound on the bias the restarts introduce. Evaluated on Bench2Drive with logs from two experts of different driving styles and two perceptio
    
[^143]: 总相关为零并不足够：面向少步离散对齐的输入路由复杂度、投影前缀可学习性与盲式互信息块分解

    Zero Total Correlation Is Not Enough: Input Routing Complexity, Projected Prefix Learnability, and Blind MI-Block Decomposition for Few-Step Discrete Alignment

    [https://arxiv.org/abs/2612.38539](https://arxiv.org/abs/2612.38539)

    该论文证明总相关为零不足以保证少步离散生成器的单步对齐有效性，并提出输入路由复杂度分析、投影前缀可学习性度量（与单步性质总变差的相关性达0.969）以及盲式互信息块分解方法，从而更准确地预测与诊断少步离散对齐的质量。

    

    少步离散生成器必须在与黑盒奖励对齐的同时保持多样化的后验分布。我们证明，当源秩网格足够精细时，在有限的奖励倾斜支撑上，任意固定的坐标顺序都可以达到接近零的条件总相关（TC）。然而，在DNA32上，单步有效性却相差94.1个百分点。在QM9上，改变由哪些输入坐标提供秩数字，在所有九组匹配比较中都增加了单步性质总变差（TV）。对于Greedy-CMI目标排序，平均TV从0.504上升到0.850，而原始前缀分数保持在0.757。将前缀边缘分布投影到固定输入坐标上，使36个模型中与观测TV的皮尔逊相关系数从0.448提升至0.969。在12次预先设定的全新运行中，该方法正确排序了所有18对种子内配对。我们对固定顺序耦合使用条件互信息，对盲块划分使用层次互信息……

    arXiv:2612.38539v1 Announce Type: new  Abstract: Few-step discrete generators must align with black-box rewards while preserving a diverse posterior. We show that any fixed coordinate order on a finite reward-tilted support can attain near-zero conditional total correlation (TC) when the source rank grid is sufficiently fine. One-step validity nevertheless differs by 94.1 percentage points on DNA32. On QM9, changing which input coordinates supply the rank digits increases one-step property total variation (TV) in all nine matched comparisons. For the Greedy-CMI target ordering, mean TV rises from 0.504 to 0.850 while the original prefix score stays at 0.757. Projecting prefix marginals onto fixed input coordinates raises Pearson correlation with observed TV from 0.448 to 0.969 across 36 models. On 12 prespecified new runs it ranks all 18 within-seed pairs correctly. We use conditional mutual information for fixed-order coupling and hierarchical mutual information for blind block partit
    
[^144]: ProFiMoE：面向混合专家模型的升级感知多保真度推理

    ProFiMoE: Promotion-Aware Multi-Fidelity Inference for Mixture-of-Experts Models

    [https://arxiv.org/abs/2612.38535](https://arxiv.org/abs/2612.38535)

    该论文提出ProFiMoE框架，将MoE专家的执行空间从“完整或跳过”的二元模式扩展为“完整或轻量”的多保真度模式，并通过“升级效用”概念在执行前自适应分配专家保真度，从而在冻结的预训练MoE模型上有效降低推理成本。

    

    稀疏混合专家模型在扩展参数容量的同时，仅将每个token路由到一小组专家子集。现有的后路由压缩方法可进一步降低推理成本，但通常保留一个二元执行空间，其中每个被路由的专家要么以完整方式运行，要么不贡献任何计算。我们研究了一种更丰富的“完整或轻量”执行空间，其中未被分配完整计算的专家仍然执行一个低成本的轻量子网。这改变了分配目标：一旦存在非零的轻量响应，专家的完整贡献就不再反映将其从轻量升级到完整的边际价值。我们将这种边际价值形式化为“升级效用”，并提出了ProFiMoE——一个面向冻结的预训练MoE模型的后路由多保真度推理框架。ProFiMoE结合了升级感知分配机制，在完整执行之前估计升级效用，并自适应地为专家分配完整/轻量保真度……

    arXiv:2612.38535v1 Announce Type: new  Abstract: Sparse mixture-of-experts (MoE) models expand parameter capacity while routing each token through only a small subset of experts. Existing post-routing compression methods further reduce inference cost, but typically retain a binary execution space in which each routed expert either runs in Full or contributes nothing. We study a richer full-or-light execution space, where experts not assigned Full computation still execute a low-cost Light Subnet. This changes the allocation objective: once a nonzero Light response is available, an expert's Full Contribution no longer reflects the marginal value of upgrading it from Light to Full. We formalize this marginal value as Promotion Utility and introduce ProFiMoE, a post-routing multi-fidelity inference framework for frozen pretrained MoE models. ProFiMoE combines Promotion-Aware Allocation (PAA), which estimates Promotion Utility before Full execution and adaptively assigns Full/Light fidelit
    
[^145]: 在参数空间中掷骰子：无反向传播的流模型对齐

    Rolling the Dice in Parameter Space: Backpropagation-Free Alignment of Flow Models

    [https://arxiv.org/abs/2612.38514](https://arxiv.org/abs/2612.38514)

    提出FlowDice方法，通过前向传播中的双向权重扰动与奖励差估计，无需反向传播即可对齐数十亿参数的文生图流模型，并在大幅降低计算成本的同时取得最佳综合奖励。

    

    基于奖励的文本到图像流模型微调通常依赖于通过生成器进行的反向传播。我们提出了FlowDice，一种仅使用前向传播即可对齐数十亿参数生成器的方法。通过固定提示词和初始噪声，FlowDice以相反方向扰动模型权重，并利用两张生成图像之间的奖励差异来估计参数更新。为了仅用几十次探测就能找到有效的更新，我们将搜索范围限制在预训练权重矩阵的主奇异子空间中。我们通过测量扰动对预测流速度的影响，为每个张量校准扰动尺度。在主要的DrawBench对比实验中，FlowDice在SD3.5-Medium上于四步和四十步采样设置下均取得了最高的综合奖励。在四步设置下，FlowDice仅使用了训练RTDMD所需H200 GPU时数的44%。在56亿参数的FLUX.3上，仅优化HPSv3++奖励也能在七项指标上带来提升。

    arXiv:2612.38514v1 Announce Type: new  Abstract: Reward-based fine-tuning of text-to-image flow models typically relies on backpropagation through the generator. We introduce FlowDice, a method for aligning billion-parameter generators using forward passes alone. Holding the prompt and initial noise fixed, FlowDice perturbs the weights in opposite directions and uses the reward difference between the two resulting images to estimate an update. To find useful updates with just a few dozen probes, we restrict the search to the leading singular subspaces of the pretrained weight matrices. We calibrate the perturbation scale for each tensor by measuring its effect on the predicted flow velocity. In our main DrawBench comparison, FlowDice achieves the highest aggregate reward on SD3.5-Medium at both four and 40 sampling steps. In the four-step setting, FlowDice uses 44% of the H200 GPU-hours required to train RTDMD. On 5.6B-parameter FLUX.3, optimizing HPSv3++ alone also improves seven of t
    
[^146]: FedSALTO：拜占庭攻击下标签倾斜联邦学习的双侧过滤方法

    FedSALTO: Two-Sided Filtering for Label-Skewed Federated Learning Under Byzantine Attacks

    [https://arxiv.org/abs/2612.38512](https://arxiv.org/abs/2612.38512)

    FedSALTO通过支持感知损失、熵自适应蒸馏与服务器端双侧对齐过滤相结合，在标签严重倾斜和拜占庭攻击并存的联邦学习场景中有效识别并衰减异常更新，并提供理论保证。

    

    在联邦学习中，当存在严重的标签倾斜时，诚实的少数类更新会自然偏离群体共识，而协同的拜占庭攻击者提交对诚实均值的共享扰动时，反而可能显得异常地对齐良好。我们研究了本地目标设计与服务器端双侧对齐过滤之间的相互作用。我们提出了FedSALTO，它将支持感知分类损失与熵自适应非目标蒸馏相结合，并配合一个无需代理数据的服务器：该服务器依据骨干模型和完整模型参考对每个更新进行评分，同时衰减过低和过高的对齐度，并对更新范数进行约束。在理论方面，我们对比了精确的交叉熵分类器梯度内积与不相交支持集上的受限softmax正交性，并推导出一个精确的选择性衰减恒等式，刻画了上尾过滤何时会降低任意子集的归一化权重。在五个配对的CIFAR-100实验……

    arXiv:2612.38512v1 Announce Type: new  Abstract: Under severe label skew in federated learning, honest minority-class updates naturally diverge from the population consensus, whereas coordinated Byzantine attackers submitting a shared perturbation of the honest mean can appear unusually well aligned. We investigate how local objective design interacts with two-sided alignment filtering at the server. We introduce FedSALTO, which pairs a support-aware classification loss and entropy-adaptive non-target distillation with a proxy-data-free server that scores each update against backbone and full-model references, attenuates both low and excessively high alignment, and bounds update norms. Theoretically, we contrast the exact cross-entropy classifier-gradient inner product with restricted-softmax orthogonality on disjoint supports and derive an exact selective-attenuation identity characterizing when upper-tail filtering reduces any subset's normalized weight. Across five paired CIFAR-100 
    
[^147]: 模型如何记忆与泛化：通过特征和标签进行干预

    How Models Memorize vs. Generalize: Intervening via Features and Labels

    [https://arxiv.org/abs/2612.38506](https://arxiv.org/abs/2612.38506)

    本文首次在特征层面精确区分记忆与泛化，并揭示标签记忆会抑制特征记忆、同时引发特征泛化的相互作用机制，为深度神经网络的记忆与泛化提供了系统性理解。

    

    尽管深度学习因能够有效拟合训练数据而被广泛采用，但它经常会记忆异常值和/或错误标记的实例，这种现象被称为标签记忆。尽管如此，目前在特征层面上记忆与泛化之间尚未有清晰的区分，也不清楚它们如何与标签记忆相互作用。因此，在本文中，首先，我们精确区分了特征记忆与特征泛化，并定义了它们发生的条件。其次，我们研究了特征记忆、特征泛化与标签记忆三者之间的相互作用，揭示了标签记忆会抑制特征记忆，同时引发特征泛化。这些发现为深度神经网络中的记忆与泛化现象提供了系统性的理解。

    arXiv:2612.38506v1 Announce Type: cross  Abstract: Although deep learning is widely adopted for its capability to fit training data effectively, it often memorizes outliers and/or mislabeled instances, a phenomenon known as label memorization. Despite this, there has been no clear distinction between memorization and generalization at the feature level, and how they interact with label memorization. Hence, in this paper, first, we precisely distinguish feature memorization from feature generalization and define the conditions under which they occur. Second, we investigate the interactions among feature memorization, feature generalization, and label memorization, revealing that label memorization suppresses feature memorization while causing feature generalization. These findings offer a systematic understanding of memorization and generalization in deep neural networks.
    
[^148]: 面向可靠推荐的自适应校准

    Adaptive Calibration for Reliable Recommendations

    [https://arxiv.org/abs/2612.38501](https://arxiv.org/abs/2612.38501)

    提出CARE自适应校准框架，通过损失监控和在线聚合机制动态调整推荐集合大小，在用户行为漂移下为任意推荐模型提供有限样本性能保证。

    

    现代推荐系统通常在离线环境下训练，部署后在周期性刷新之间保持参数固定，然而用户行为在部署期间可能发生显著演变。这会导致排序效用随时间下降，并使得难以对推荐质量提供正式的保证。我们提出了CARE，一个自适应校准框架，它可以包装任意的主干推荐模型，并在交互数据流上输出具有有限样本性能保证的可变大小推荐集合。CARE结合了两个模块：（i）基于损失的监控模块，用于定位行为变化并触发阈值重新校准；（ii）在线聚合规则，通过动态重新加权候选集合预测器来促进紧凑的推荐集合。我们提供了理论结果，为基于效用的风险控制建立了有限样本保证，并给出了相对于最优组成成员的期望集合大小的界。

    arXiv:2612.38501v1 Announce Type: cross  Abstract: Modern recommender systems are typically trained offline and deployed with parameters held fixed between periodic refreshes, yet user behavior can evolve substantially during deployment. This can cause ranking utility to degrade over time and makes it difficult to provide formal guarantees about recommendation quality. We propose CARE, an adaptive calibration framework that wraps an arbitrary backbone recommender and outputs variable-size recommendation sets with finite-sample performance guarantees over interaction streams. CARE combines (i) a loss-based monitoring module that localizes behavioral changes and triggers threshold recalibration, and (ii) an online aggregation rule that promotes compact recommendation sets by dynamically reweighting candidate set predictors. We provide theoretical results establishing finite-sample guarantees for utility-based risk control and bounds on the expected set size relative to the best constitue
    
[^149]: 无遗忘的持续学习？优化器选择的实证研究

    Continual Learning Without Forgetting? An Empirical Study of Optimizer Choice

    [https://arxiv.org/abs/2612.38495](https://arxiv.org/abs/2612.38495)

    本研究通过系统实证发现，Muon优化器在持续学习中表现出的“少遗忘”实际源于其更弱的适应能力而非更好的能力保留，因为适应与遗忘高度相关（ρ=-0.92），表明优化器选择并不能真正解决灾难性遗忘问题。

    

    Muon是一种对更新进行正交化的优化器，在持续学习中展现出了良好的记忆保持能力。我们探究这究竟是反映了它能更好地保留现有能力，还是仅仅意味着适应能力更弱。我们在Llama-3.2-3B-Instruct上，使用AdamW、Whole Muon和Per-Head Muon三种优化器，在医疗、法律和代码数据上以四个不同的秩训练LoRA适配器，并采用共享的学习率。两种Muon变体都保留了更多的域外性能，但它们对训练域验证损失的降低幅度也小得多；在汇总的36个专家模型中，更强的适应能力伴随着更大的遗忘（Spearman ρ = -0.92）。Muon采取更小的更新步长，并将更新分散到更多的奇异方向上，然而这两个特性单独都无法解释记忆保持现象。在医疗-法律-代码的顺序训练中，Muon变体保持了更多的通用性能，但在秩为32时在代码执行上损失了约15个百分点，其中五分之一的直接输出无法解析。

    arXiv:2612.38495v1 Announce Type: new  Abstract: Muon, an optimizer that orthogonalizes its updates, has shown promising retention in continual learning. We ask whether this reflects better preservation of existing capabilities or simply weaker adaptation. On Llama-3.2-3B-Instruct, we train LoRA adapters with AdamW, Whole Muon and Per-Head Muon on medical, legal and code data at four ranks, using a shared learning rate. Both Muon variants retain more out-of-domain performance, but they also reduce the training-domain validation loss far less; pooled across 36 specialists, stronger adaptation goes with greater forgetting (Spearman $\rho = -0.92$). Muon takes smaller update steps that spread over more singular directions, yet neither property alone explains retention. In sequential Medical-to-Legal-to-Code training, the Muon variants keep more general performance but at rank 32 lose about 15 percentage points on Code execution, with one-fifth of their direct outputs failing to parse. Dom
    
[^150]: CONTRA-KD：面向知识蒸馏的连续轨迹对齐

    CONTRA-KD: Continuous Trajectory Alignment for Knowledge Distillation

    [https://arxiv.org/abs/2612.38488](https://arxiv.org/abs/2612.38488)

    该论文提出CONTRA-KD，一种基于连续时间动力学与常微分方程的新知识蒸馏范式，通过修正流学习学生到教师的校正流并结合课程式蒸馏策略，使学生同时与教师模型的中间表示及其特征演化动态对齐。

    

    虽然知识蒸馏（KD）能够实现对大语言模型（LLM）的高效压缩，但现有方法主要聚焦于匹配离散的层输出，无法捕捉这些模型中特征演化的连续、动态本质。我们提出了CONTRA-KD，这是一种新的知识蒸馏范式，通过连续时间动力学以及大语言模型基于常微分方程（ODE）的本质特性来重新构建蒸馏过程。我们首先利用修正流在特征空间中学习一个从学生到教师的校正流，这为中间表示之间提供了几何上简单且稳定的传输路径。随后，我们引入了一种基于课程的蒸馏策略，引导学生在整个训练过程中逐步跟随这一流，以动态的中间目标为导向。这种设计使学生不仅能够与教师的表示对齐，还能与其底层的特征动力学对齐，同时保持正交性并兼容……

    arXiv:2612.38488v1 Announce Type: cross  Abstract: While Knowledge Distillation (KD) enables efficient compression of LLMs, current methods focus on matching discrete layer outputs, which fails to capture the continuous, dynamic nature of feature evolution within these models. We propose CONTRA-KD, a new paradigm for KD that reframes the process through continuous-time dynamics and the ordinary differential equations (ODE)-based nature of LLMs. We first learn a student-to-teacher correction flow in feature space using Rectified Flow, which provides a geometrically simple and stable transport path between intermediate representations. We then introduce a curriculum-based distillation strategy that guides the student to progressively follow this flow, targeting dynamic intermediate targets throughout the training process. This design enables the student to align not only with the teacher's representations but also with its underlying feature dynamics, while remaining orthogonal and compl
    
[^151]: PASTree：面向块并行起草器的成对评分树状推测解码

    PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters

    [https://arxiv.org/abs/2612.38485](https://arxiv.org/abs/2612.38485)

    提出PASTree框架，无需训练即可利用块扩散起草器中相邻token对的成对评分作为一阶近似条件概率来构建更准确的树状候选，克服了传统边际概率建树中候选排名不随上下文变化的缺陷。

    

    块扩散起草器因其低起草开销已成为推测解码领域最先进的方法，但将其扩展到树状结构候选并非易事。与自回归起草器不同，块扩散起草器并行预测一个token块，而非让每个token以前一个token为条件。因此，现有工作采用边际概率来构建树，但我们发现这种方式并非最优，因为无论前一个token是什么，每个位置上候选的排名都保持不变。我们观察到，近期的块扩散起草器包含对相邻token对进行评分的模块，这些评分可以作为一阶近似的条件概率，从而更准确地对候选进行排序。基于这一观察，我们提出了PASTree，这是一个无需训练、基于成对评分的树状推测解码框架，它使用这种近似概率对树节点进行评分。在系统方面，我们发现更高的接受率……

    arXiv:2612.38485v1 Announce Type: new  Abstract: Block diffusion drafters have emerged as the state of the art for speculative decoding due to their low drafting overhead, but extending them to tree-structured candidates is non-trivial. Unlike autoregressive drafters, they predict a block of tokens in parallel rather than conditioning each token on the preceding one. Existing work thus builds trees using marginal probabilities, which we find suboptimal, since the ranking of candidates at each position remains the same regardless of the preceding token. We observe that recent block diffusion drafters include modules that score adjacent token pairs, and these scores can serve as a first-order approximate conditional probability that ranks candidates more accurately. Based on this observation, we propose PASTree, a training-free, pairwise-scored tree-based speculative decoding framework that scores tree nodes with this approximate probability. On the system side, we find that higher accep
    
[^152]: ENIGMA：用于模型训练加速的等价但非同构计算图——基于大语言模型引导的步进时间、峰值内存与数值误差优化

    ENIGMA: Equivalent but Non-Isomorphic Computational Graphs for Model Training Acceleration -- LLM-Guided Optimization of Step Time, Peak Memory, and Numerical Error

    [https://arxiv.org/abs/2612.38482](https://arxiv.org/abs/2612.38482)

    提出ENIGMA方法，将整个训练过程形式化为统一的状态转移，并利用大语言模型根据十项主张发现等价但非同构的计算图重写方案，在一块RTX A6000上跨六个模型家族实现中位数1.408倍的训练加速，同时降低峰值内存并提升数值精度。

    

    arXiv:2612.38482v1 公告类型：新论文 摘要：大型模型日益增长的硬件需求使得大学和小型研究机构越来越难以负担模型训练。这些计算成本中有多少是模型本身固有的，又有多少取决于我们计算它的方式？我们将整个训练过程，包括前向计算、损失评估、反向传播和优化，形式化为统一的状态转移。同一个数学状态转移可以通过众多等价但非同构的计算图来实现。我们提出十项主张来引导大语言模型发现此类计算图，以实现更快的计算、更低的内存消耗和更高的数值精度。在一块 RTX A6000 上跨六个模型家族进行的 83 次计时比较中，重写后的更新相比编译基线取得了中位数 1.408 倍的加速。另有两个工作负载仅在重写之后才得以运行。我们计划在 https://huggingface.co 发布相关实现。

    arXiv:2612.38482v1 Announce Type: new  Abstract: The growing hardware demands of large models have made training increasingly inaccessible to universities and small research institutions. How much of this computational cost is intrinsic to the model, and how much depends on how we compute it? We formulate the entire training process, including forward computation, loss evaluation, backpropagation, and optimization, as a unified state transition. The same mathematical state transition can be realized through numerous equivalent but non-isomorphic computation graphs. We propose ten claims to guide large language models in discovering such graphs for faster computation, lower memory consumption, and higher numerical accuracy. Across six model families on one RTX A6000, the rewritten updates achieved a median $1.408\times$ speedup over compiled baselines in 83 timed comparisons. Two further workloads fit only after rewriting. We plan to release the implementations at https://huggingface.co
    
[^153]: 正确的特征，正确的位置：残差驱动的柯西自适应物理信息神经网络构建

    Right Feature, Right Place: Residual-Driven Construction of Cauchy-Adaptive Physics-Informed Neural Networks

    [https://arxiv.org/abs/2612.38473](https://arxiv.org/abs/2612.38473)

    该论文提出柯西自适应物理信息神经网络（CAPINN），利用PDE残差自动联合选择特征族、位置和尺度，无需内部解标签即可跨时间区间重建基函数，在Benjamin-Ono和Peregrine波等基准问题上实现了低于10⁻⁶的相对L²误差。

    

    在有限网络规模下，物理信息神经网络必须表示共存且演化的不同空间结构。我们提出了柯西自适应物理信息神经网络（CAPINN），该方法利用偏微分方程（PDE）残差从提供的柯西、tanh导数和高斯字典中联合选择特征族、位置和尺度。所选几何结构被冻结，系数被联合重新拟合，并且基函数在无需内部解标签的情况下跨时间区间重建。候选评估在GPU上并行化。实验涵盖一维和二维偏微分方程以及结构化的5D至100D径向基准测试。CAPINN在Benjamin-Ono方程和Peregrine有理波上达到低于10⁻⁶的相对L²误差，在二维正弦盖腔体流动上达到0.023%的矢量速度误差，而参数匹配的物理信息高斯方法为0.152%。受控消融实验区分了字典访问与有效构建：移除

    arXiv:2612.38473v1 Announce Type: cross  Abstract: At finite network size, physics-informed neural networks must represent distinct spatial structures that coexist and evolve. We introduce Cauchy-Adaptive Physics-Informed Neural Networks (CAPINN), which use PDE residuals to jointly select feature families, locations, and scales from a supplied Cauchy, tanh-derived, and Gaussian dictionary. Selected geometry is frozen, coefficients are jointly refitted, and bases are reconstructed across time intervals without interior solution labels. Candidate evaluation is parallelized on GPUs. Experiments span one- and two-dimensional PDEs and structured 5D-100D radial benchmarks. CAPINN reaches relative $L^2$ errors below $10^{-6}$ on Benjamin-Ono and Peregrine rational waves, and 0.023% vector-velocity error on two-dimensional sine-lid cavity flow versus 0.152% for parameter-matched Physics-Informed Gaussians. Controlled ablations distinguish dictionary access from effective construction: removing
    
[^154]: 面向高维治疗方案优化的安全感知多目标GIT-BO

    Safety-Aware Multi-Objective GIT-BO for High-Dimensional Treatment-Protocol Optimization

    [https://arxiv.org/abs/2612.38472](https://arxiv.org/abs/2612.38472)

    本文提出SAMO-GIT-BO，一种基于TabPFN基础模型并融合安全分类器的安全感知多目标贝叶斯优化方法，在32维胰岛素泵参数调优任务中将不安全评估次数减少3.6倍，同时保持相同的优化性能。

    

    1型糖尿病的胰岛素泵参数设置通常通过缓慢的试错法进行调整，而错误的设置可能导致低血糖。我们将32个泵参数的调整视为一个受约束的双目标黑盒优化问题：最大化目标血糖范围内时间、最小化血糖变异性，并将低于范围的时间控制在4%以内。我们的方法SAMO-GIT-BO扩展了GIT-BO——一个建立在表格基础模型TabPFN v2之上的高维贝叶斯优化器——引入了切比雪夫标量化、来自两个目标的子空间，以及一个用于加权和过滤候选方案的TabPFN安全分类器。在simglucose模拟器中（三名虚拟成人患者，每人五个随机种子），SAMO-GIT-BO在每次100步运行中仅产生4.5 ± 1.4次不安全评估，而无约束的GIT-BO为16.0 ± 5.1次，在相同超体积下实现了3.6倍的减少（p_Holm < 0.001）。GP基线方法qNEHVI和qParEGO在该维度上仍表现更强。作为分类器，TabPFN安全模型达到了……（摘要此处被截断）

    arXiv:2612.38472v1 Announce Type: cross  Abstract: Insulin-pump settings for type 1 diabetes are tuned by slow trial and error, and a wrong setting can cause hypoglycaemia. We treat the tuning of 32 pump settings as a constrained two-objective black-box problem: maximise time in range, minimise glycaemic variability, and keep time below range at or under 4%. Our method, SAMO-GIT-BO, extends GIT-BO, a high-dimensional Bayesian optimiser built on the tabular foundation model TabPFN v2, with Chebyshev scalarisation, a subspace from both objectives, and a TabPFN safety classifier that weights and filters candidates. In the simglucose simulator (three virtual adults, five seeds each), SAMO-GIT-BO makes $4.5 \pm 1.4$ unsafe evaluations per 100-step run against $16.0 \pm 5.1$ for unconstrained GIT-BO, a 3.6-fold reduction ($p_{\mathrm{Holm}} < 0.001$) at the same hypervolume. The GP baselines qNEHVI and qParEGO remain stronger at this dimension. As a classifier, the TabPFN safety model reache
    
[^155]: ProtoCIL：基于自适应原型的蛋白质表示类增量学习

    ProtoCIL: Class-Incremental Learning for Protein Representations with Adaptive Prototypes

    [https://arxiv.org/abs/2612.38469](https://arxiv.org/abs/2612.38469)

    该论文建立了首个蛋白质类增量学习的系统性基准，并提出无需训练的ProtoCIL方法，通过自适应共享协方差组来解决冻结蛋白质编码器下异构嵌入几何的类别增量学习问题。

    

    随着新酶类别的不断发现，蛋白质功能注释持续扩展，这要求模型能够在不从零开始重新训练的情况下纳入新类别。然而，针对蛋白质功能预测的类增量学习（CIL）仍未得到充分研究，尤其是在冻结的蛋白质编码器具有高度异构嵌入几何结构的情况下。我们提出了首个蛋白质类增量学习的系统性基准，涵盖两个酶数据集、五个冻结蛋白质编码器以及十三个代表性的CIL基线方法。我们的基准测试揭示，没有任何固定粒度的方法——无论是共享协方差、随机投影还是学习到的子空间——能够在不同编码器和类别数量之间可靠地扩展。我们提出了ProtoCIL，这是一种无需训练的原型方法，它能够在冻结的蛋白质嵌入上自适应地决定共享多少个协方差组以进行马氏距离分类。ProtoCIL根据内在秩和样本规模推导出目标组数……

    arXiv:2612.38469v1 Announce Type: new  Abstract: Protein function annotations continually expand as new enzyme classes are discovered, requiring models to incorporate new classes without retraining from scratch. Yet class-incremental learning for protein function prediction remains underexplored, especially under frozen protein encoders with highly heterogeneous embedding geometries. We present the first systematic benchmark for protein class-incremental learning, covering two enzyme datasets, five frozen protein encoders, and thirteen representative CIL baselines. Our benchmark reveals that no fixed-granularity approach, whether shared covariance, random projection, or learned subspace, scales reliably across encoders and class counts. We propose ProtoCIL, a training-free prototype method that adaptively decides how many covariance groups to share over frozen protein embeddings for Mahalanobis classification. ProtoCIL derives its target group count from intrinsic rank and sample size,
    
[^156]: 一种面向结构化网格算子学习的内存高效卷积骨干网络

    A Memory-Efficient Convolutional Backbone for Operator Learning on Structured Grids

    [https://arxiv.org/abs/2612.38464](https://arxiv.org/abs/2612.38464)

    该论文提出一种面向结构化网格算子学习的内存高效卷积骨干网络，通过固定隐藏宽度、模块末端标量投影与分块激活重计算，峰值内存占用比 U-Net 减少 96%，同时具备逼近有限元稀疏层和条件稳定性的理论保证。

    

    我们提出了一种新的卷积骨干网络，用于在结构化网格上进行内存高效的算子学习。每个模块通过标准卷积、深度卷积和逐点卷积的重复循环来保持固定的隐藏宽度。每个模块末端的一个线性逐点投影将其输出缩减为单个标量场，供下一个模块使用。借助分块激活重计算，所提出的骨干网络在最精细的二维网格训练基准测试中，峰值内存占用比 U-Net 减少 96%。在固定的二维网格上，我们证明单个局部卷积模块可以在紧集上一致地逼近具有有限元连通性的稀疏层，并且该网络满足条件稳定性界。消融研究考察了卷积类型、模块数量、隐藏宽度以及每个模块的循环次数。在二维泊松方程实验中，采用所提出分支的 DeepONet 取得了最低的……

    arXiv:2612.38464v1 Announce Type: new  Abstract: We introduce a new convolutional backbone for memory-efficient operator learning on structured grids. Each block maintains a fixed hidden width through repeated cycles of standard, depthwise, and pointwise convolutions. A linear pointwise projection at the end of each block reduces its output to a single scalar field for the next block. With blockwise activation recomputation, the proposed backbone uses 96\% less peak memory than U-Net in the training benchmark on the finest two-dimensional grid tested. On a fixed two-dimensional grid, we show that a single local convolutional block can approximate a sparse layer with finite element connectivity uniformly on compact input sets and that the network satisfies a conditional stability bound. Ablation studies examine the convolution types, block count, hidden width, and number of cycles per block. In two-dimensional Poisson experiments, DeepONet with the proposed branch achieves the lowest re
    
[^157]: Padong：用于异步轨迹与振荡系统的连续时间波序列架构

    Padong: Continuous-Time Wave Sequence Architecture for Asynchronous Trajectories and Oscillatory Systems

    [https://arxiv.org/abs/2612.38462](https://arxiv.org/abs/2612.38462)

    Padong是一种无需微分方程求解器的连续时间波序列架构，通过阻尼波干涉与联想波积分机制，高效处理异步轨迹和振荡系统信号。

    

    现实世界中的连续轨迹与振荡信号在异步物理时间上展开，然而主流的序列架构要么假设刚性的离散时钟，要么因迭代数值微分方程求解器而产生沉重的串行延迟。为攻克这些概念性局限，我们提出了Padong（发音为pah-dohng），一种面向异步轨迹与振荡系统的无需求解器的连续时间波序列架构。在每个层内，非局部阻尼波干涉（PadongInterference）跨越任意经过的时间间隔 $\Delta\tau_{ij} = \tau_i - \tau_j$ 传播相位共振信号，而连续的联想波积分（DAWINLinear）以 $\mathcal{O}(\log L)$ 的并行深度推进局部积分状态。理论上，我们证明标准的旋转位置编码注意力逻辑值等价地作为无摩擦、均匀网格的边界极限而涌现。

    arXiv:2612.38462v1 Announce Type: cross  Abstract: Real-world continuous trajectories and oscillatory signals unfold over asynchronous physical time, yet prevailing sequence architectures either assume a rigid discrete clock or incur heavy sequential latency from iterative numerical differential equation solvers. To attack these conceptual limitations, we introduce Padong (pronounced pah-dohng), a solver-free continuous-time wave sequence architecture for asynchronous trajectories and oscillatory systems. Within each layer, non-local damped wave interference (PadongInterference) propagates phase-resonant signals across arbitrary elapsed gaps $\Delta\tau_{ij} = \tau_i - \tau_j$, while consecutive associative wave integration (DAWINLinear) advances local quadrature states in $\mathcal{O}(\log L)$ parallel depth. Theoretically, we prove that standard rotary position embedding (RoPE) attention logits emerge identically as the frictionless, uniform-grid boundary limit ($\gamma_h \to 0^+$, $
    
[^158]: 面向规范不变语言模型干预的支撑安全函数谱

    Support-Safe Functional Spectra for Gauge-Invariant Language Model Interventions

    [https://arxiv.org/abs/2612.38454](https://arxiv.org/abs/2612.38454)

    该论文提出了一种规范不变的“支撑安全函数谱”判据及联合最优局部编辑器Safe-FSP-Direct，在三个模型家族的18项比较中全部胜出，显著提升了语言模型定向增强与抑制的效果，并在大尺度重缩放扰动下保持极高的稳定性。

    

    哪些权重方向是重要的，取决于干预被允许改变什么。我们在两种扰动预算下推导出了一个反转判据。在叙事文本上匹配输出能量后，在三个模型家族的18项合格比较中，全部18次反转了激活方向相对各向同性方向的排序（带区间支撑）。同时受限于校准支撑与任务支撑的谱束（命题5）在校准KL为每次预测0.001纳特的条件下，在18项比较中全部击败了差分主成分以及随机的十六维框架，中位响应比分别为3.59和10.6。我们联合最优的局部编辑器Safe-FSP-Direct（定理4B）在终端增强与抑制任务上分别超出Null基线0.204和0.172个logits（两者的校正后q值均低于0.0006）。在倒数第二个网络块处，其秩四中位增强幅度是Null的2.7倍。在三十倍SwiGLU重缩放条件下，Direct最多漂移2.24e-13度（原文在此处截断）。

    arXiv:2612.38454v1 Announce Type: new  Abstract: Which weight directions matter depends on what an intervention is allowed to change. We derive a criterion for reversal under two perturbation budgets. Matching output energy on narrative text reversed the activation-versus-isotropic ranking with interval support in 18 of 18 eligible comparisons across three model families. A spectral pencil restricted to both calibration and task support (Proposition 5) beat the difference principal component and a random sixteen-dimensional frame in 18 of 18 comparisons each at a calibration KL of 0.001 nats per prediction. Median response ratios were 3.59 and 10.6. Our jointly optimal local editor, Safe-FSP-Direct (Theorem 4B), exceeded Null by 0.204 and 0.172 logits for terminal enhancement and suppression (both adjusted q below 0.0006). At the penultimate block its rank-four median enhancement was 2.7 times that of Null. Under thirtyfold SwiGLU rescaling, Direct drifted at most 2.24e-13 degrees comp
    
[^159]: 工业环境中的异常检测：自编码器是否仍然足够？

    Anomaly Detection in Industrial Settings: Are Autoencoders Still Enough?

    [https://arxiv.org/abs/2612.38447](https://arxiv.org/abs/2612.38447)

    本文提出一种改进的卷积自编码器，采用单一模型同时训练所有类别，结合去噪与收缩策略以及在潜在空间上集成分类模块为每个类别确定最优阈值，在工业异常检测基准上相比基线模型性能提升超过1.5倍。

    

    异常检测是一个快速发展的领域，自编码器已成为一种广泛采用的方法，通过在重构误差上设置阈值来识别异常样本。在本研究中，我们提出了一种新颖的卷积自编码器扩展方法，以解决处理多类别数据集的挑战，例如包含工业产品的MVTec AD数据集。以往针对该基准的解决方案对不同子类别（如物体和纹理）使用单独的模型，而我们的方法则使用单一模型同时在所有类别上进行训练，并结合去噪和收缩策略来提升异常检测性能。此外，我们在潜在空间上集成了一个分类模块，为每个类别确定最优阈值，与基线模型相比取得了超过1.5倍的显著改进。

    arXiv:2612.38447v1 Announce Type: cross  Abstract: Anomaly detection is a rapidly growing field, and Autoencoders have become a widely adopted method for identifying anomalous samples through the use of a threshold on the reconstruction error. In this study, we introduce a novel extension of Convolutional Autoencoders to address the challenge of handling datasets with multiple categories, such as the MVTec AD dataset containing industrial products. Previous solutions for this benchmark have utilized separate models for different sub-categories, like objects and textures. Our approach instead utilizes a single model, trained on all classes simultaneously, with the incorporation of denoising and contractive strategies to improve anomaly detection performance. Additionally, a classification module is integrated on the latent space to determine the optimal threshold for each class, resulting in a significant improvement of over 1.5 times compared to the baseline model.
    
[^160]: 基于目标邻域敏感性的采样方法加速隐式神经表示训练

    Sampling by Target-Neighborhood Sensitivity for Accelerated Implicit Neural Representations

    [https://arxiv.org/abs/2612.38443](https://arxiv.org/abs/2612.38443)

    提出STaNS方法，通过将观测坐标视为目标邻域代表性点，并依据衡量锚定预测与局部目标行为不一致速度的敏感性指标动态采样信息量大的坐标子集，从而加速隐式神经表示的训练。

    

    隐式神经表示从离散观测中学习底层的连续目标函数，但全坐标训练通常非常耗时。为此，我们提出了基于目标邻域敏感性的采样方法，这是一种轻量级策略，能够动态采样具有信息量的坐标子集以加速INR训练。我们的核心见解十分简单：将每个观测坐标视为底层连续目标函数的目标邻域代表性点。为了表征代表性点的局部信息量，我们将TaN不匹配度定义为锚定在该坐标处的当前INR预测与局部偏移坐标处目标值之间的差异。随后，我们将TaN敏感性定义为当偏移量趋于无穷小时该不匹配度的最坏一阶增长率，以此刻画锚定预测与局部目标行为失去一致性的速度。

    arXiv:2612.38443v1 Announce Type: cross  Abstract: Implicit Neural Representations (INRs) learn underlying continuous target functions from discrete observations, but full-coordinate training is typically time-intensive. To this end, we introduce Sampling by Target-Neighborhood Sensitivity (STaNS), a lightweight strategy that dynamically samples an informative coordinate subset for accelerated INR training. Our key insight is simple: we view each observed coordinate as a target-neighborhood (TaN) representative of the underlying continuous target function. To characterize the local informativeness of a representative, we define TaN mismatch as the discrepancy between the current INR prediction anchored at that coordinate and target values at locally offset coordinates. We then define TaN sensitivity as the worst first-order growth of this mismatch as the offset becomes infinitesimal, capturing how rapidly the anchored prediction loses consistency with the local target behavior. During 
    
[^161]: 仅凭序列事后检测AI生成的蛋白质

    Post-hoc detection of AI-generated proteins from sequence alone

    [https://arxiv.org/abs/2612.38435](https://arxiv.org/abs/2612.38435)

    提出了ALIBI，一个无需生成模型配合、仅凭蛋白质序列即可事后检测AI生成蛋白质且具备跨模型泛化能力的集成筛查模型，有效应对开源蛋白质设计工具带来的生物安全风险。

    

    用于全新蛋白质设计的人工智能工具正在彻底改变生物学。随着具有多样化功能的蛋白质生成技术不断进步，这项技术被用于绕过生物安全筛查的双重用途担忧日益凸显。这些担忧促使人们需要评估蛋白质序列来源的方法。统计水印是来源检测的主要方法，但它需要在生成器模型开发期间的合作，对于广泛存在的开源设计工具生态系统而言是无效的。因此，我们提出了ALIBI，一个事后筛查集成模型，仅凭蛋白质序列即可检测AI生成的蛋白质。ALIBI表现出跨模型泛化能力。在使用ProteinMPNN、ESM-IF、ProtGPT2和EvoDiff生成的序列集合进行训练后，在1%假阳性率（FPR）下，它分别能检测出98.8%和97.5%的留出ProteinMPNN和ESM-IF设计；在0.1%假阳性率下，能检测出90.5%和76.0%。

    arXiv:2612.38435v1 Announce Type: cross  Abstract: Artificial intelligence tools for de novo protein design are revolutionizing biology. As generation of proteins with diverse functions continues to advance, dual-use concerns of this technology for bypassing biosecurity screening become increasingly relevant. These concerns motivate methods for assessing the provenance of protein sequences. Statistical watermarking, the main approach to provenance, requires cooperation during development of the generator model and is ineffective against the widespread open source ecosystem of design tools. Therefore, we present ALIBI, a post-hoc screening ensemble model which detects AI-generated proteins from sequence alone. ALIBI exhibits cross-model generalization. Trained against a set of ProteinMPNN, ESM-IF, ProtGPT2 and EvoDiff sequences, it flags 98.8% and 97.5% of held-out ProteinMPNN and ESM-IF designs respectively at a 1% False Positive Rate (FPR), and 90.5% and 76.0% at a 0.1% FPR. We achiev
    
[^162]: TD规则约束下多可控震源车路径规划与激发时刻调度的两阶段MCTS框架

    A two-stage MCTS framework for multi-vibrator routing and activation-time scheduling under TD rule constraints

    [https://arxiv.org/abs/2612.38432](https://arxiv.org/abs/2612.38432)

    该论文针对TD规则约束下震源车路径与激发时刻紧密耦合的调度难题，建立了以最小化最大完工时间为目标的混合整数线性规划模型，并提出“约束确定性退火+MCTS”的两阶段求解框架，有效解决了大规模场景下的计算复杂性。

    

    arXiv:2612.38432v1 公告类型：新论文。摘要：高效的震源车路径规划与激发时刻调度是提升可控震源地震采集生产效率的关键。在该问题中，各次激发之间所需的时间间隔取决于震源点之间的空间距离，这使得路径规划与调度决策紧密耦合。该问题可视为带附加分离（disjunctive）约束的多车库开放式车辆路径问题的一种变体。本文研究了可控震源采集中多震源车路径规划与激发时刻调度问题，并建立了以最小化最大完工时间（makespan）为目标的混合整数线性规划模型。为应对大规模场景下的计算复杂性，我们提出了一个两阶段优化框架：第一阶段采用带约束的确定性退火（CDA）算法，将原始问题分解为面向车库和负载均衡的子问题……

    arXiv:2612.38432v1 Announce Type: new  Abstract: Efficient vibrator routing and activation-time scheduling are central to improving the productivity of vibroseis acquisition. In this problem, the required temporal separation between activations depends on the spatial distance between source points, leading to tightly coupled routing and scheduling decisions. The resulting problem can be viewed as a variant of the multi-depot open vehicle routing problem with additional disjunctive constraints on activation start times. This paper investigates the multi-vibrator routing and activation-time scheduling problem in vibroseis acquisition and formulates a mixed-integer linear programming model to minimize the makespan. To address the computational complexity arising in large-scale scenarios, we develop a two-stage optimization framework. In the first stage, a constrained deterministic annealing (CDA) algorithm is used to decompose the original problem into depot-oriented and workloadbalanced 
    
[^163]: 威胁狩猎的时间规则与模型解释：一项对比研究

    Temporal Rules and Model Explanations for Threat Hunting: A Comparative Study

    [https://arxiv.org/abs/2612.38429](https://arxiv.org/abs/2612.38429)

    本文对比研究了六种可解释学习方法从带标签网络流量中生成威胁狩猎查询规则的能力，发现只有能感知事件顺序的时间规则方法才能恢复区分攻击与良性行为的关键时序模式，而基于主机级摘要的方法会失败，且主机级评分还可能掩盖被遗漏的攻击实例。

    

    威胁狩猎始于一个分析师能够阅读、运行并驳斥的假设。本文研究了从带标签网络流量中学习到的规则是否可以作为这样的假设。我们比较了时间规则挖掘器（PSI-Miner）、规则列表学习器（RIPPER）、浅层决策树、由SHAP解释的梯度提升模型、Anchors方法，以及对两步规则的穷举搜索。每条规则被编译为SQL语句，并在未用于训练的主机上作为狩猎查询进行评分。在合成流量实验中，当仅凭两个事件的发生顺序即可区分攻击主机与良性主机时，所有能感知事件顺序的方法都能恢复该顺序，而基于主机级摘要的方法则全部失败。主机级评分仍然可能掩盖被遗漏的事件。当两个事件之间的延迟发生变化时，挖掘出的规则几乎能找出所有攻击主机，但会遗漏所有具有长延迟的攻击实例。在来自MAWI存档的带标签骨干网流量轨迹上，基于主机级摘要的梯度提升方法给出了……（摘要在此处截断）

    arXiv:2612.38429v1 Announce Type: cross  Abstract: A threat hunt starts from a hypothesis that an analyst can read, run and refute. In this paper, we study whether rules learned from labelled network traffic can serve as such hypotheses. We compare a temporal rule miner (PSI-Miner), a rule-list learner (RIPPER), a shallow decision tree, gradient boosting explained by SHAP, Anchors, and an exhaustive search over two-step rules. Each rule is compiled to SQL and scored as a hunt query on hosts not used for training. On synthetic traffic in which only the order of two events separates attacking from benign hosts, every method that sees event order recovers it, and no method on per-host summaries does. A host-level score can still hide missed events. When the delay between the two events varies, the mined rule finds almost every attacking host but misses every attack instance with a long delay. On a labelled backbone trace from the MAWI archive, gradient boosting on per-host summaries gives
    
[^164]: 参数化量子电路中的守恒律：完整刻画与秩分离

    Conservation Laws in Parameterized Quantum Circuits: Complete Characterizations and Rank Separation

    [https://arxiv.org/abs/2612.38417](https://arxiv.org/abs/2612.38417)

    本文为参数化量子电路建立了数据无关守恒律的几何理论，完整刻画了基本纠缠与强纠缠架构的有效训练维度，并指出非活跃参数方向源自酉参数化冗余与读取可观测量不可见的酉运动这两类机制。

    

    守恒律精确刻画了在梯度流下无法改变的参数组合。虽然这类不变量在经典神经网络中已被广泛研究，但其在参数化量子电路（PQC）中的作用却远未被充分理解，因为可训练的酉变换、测量可观测量和电路架构共同决定了哪些参数方向对优化是可见的。我们为PQC建立了一套关于局部光滑、数据无关守恒律的几何理论，并利用它刻画了广泛使用的基本纠缠层与强纠缠架构的有效训练维度。借助测量映射的微分几何，我们揭示了非活跃（不可训练）方向的两个不同来源：其一是酉参数化中的冗余，其二是对读取可观测量不可见的非平凡酉运动。对于可交换的可训练块，我们证明所有守恒律……（原文摘要在此处截断）

    arXiv:2612.38417v1 Announce Type: cross  Abstract: Conservation laws provide a precise description of parameter combinations that cannot change under gradient flow. While such invariants have been studied extensively in classical neural networks, their role in parameterized quantum circuits (PQCs) is substantially less understood because the trainable unitary, the measurement observable, and the circuit architecture jointly determine which parameter directions are visible to optimization. We develop a geometric theory of local smooth data-independent conservation laws for PQCs and use it to characterize the active training dimension of widely used Basic Entangler and Strongly Entangling architectures. Using the differential geometry of the measurement map, we expose two distinct sources of inactive directions: unitary-parametrization redundancies and nontrivial unitary motions that are invisible to the readout observable. For commuting trainable blocks, we show that all conservation la
    
[^165]: 不看运动员即可预测网球选手的技术水平

    Predicting a Tennis Player's Skill Level Without Seeing the Player

    [https://arxiv.org/abs/2612.38414](https://arxiv.org/abs/2612.38414)

    该论文对THETIS数据集进行审计后发现，仅利用单帧边缘两条窄边带的逻辑回归即可在预测网球选手水平上超越所有骨架模型（89.9%对比84.4%），证明该数据集的技术分组标签与录制条件相纠缠，因此基于该标签的准确率并不能证明模型真正学会了判断运动技能。

    

    THETIS是一个公开的网球数据集，包含31名业余选手和24名经验丰富的选手，其两个分组引出了从视频中识别技术水平的相关实验。我们通过在未见过的运动员上进行五折交叉验证来审查这一用途。一个仅观察单帧图像左右两条窄边带（下采样为64×48像素）的逻辑回归模型，以89.9%的准确率预测分组（多数类为56.4%），并在55名运动员中正确分类了50名。基于运动员骨架的图卷积网络达到79.7%，九个骨架模型中表现最好的达到84.4%。当在没有检测到任何人物进入这些边带的视频片段上进行拟合和测试时，边带模型仍达到92.8%的准确率，而仅限于主录制大厅内时为86.9%。但在六个击球类别上，它仅取得19.8%的准确率，低于25.0%的多数类基线。因此，技术分组标签与录制条件相互纠缠，基于该标签的准确率并不能表明模型真正具备判断技术水平的能力。在击球识别任务上，图卷积网络……（摘要原文在此处截断）

    arXiv:2612.38414v1 Announce Type: cross  Abstract: THETIS is a public tennis dataset with 31 amateurs and 24 experienced players, and its two groups invite experiments on recognising skill from video. We audit this use with five-fold cross-validation on unseen players. A logistic regression that sees only two narrow strips at the left and right edges of one frame, downscaled to 64 by 48 pixels, predicts the group with 89.9% accuracy (majority class 56.4%) and gets 50 of the 55 players right. A graph convolutional network on the player's skeleton reaches 79.7%, and the best of nine skeleton models 84.4%. The strips still give 92.8% when fitted and tested on the clips in which no detected person reaches them, and 86.9% within the main recording hall. They give 19.8% on six stroke classes, below the majority level of 25.0%. The group label is therefore entangled with the recording conditions, and accuracy on it does not show that a model judges skill. On stroke recognition the graph netwo
    
[^166]: 基于图修复的几何块模型精确恢复

    Exact Recovery in the Geometric Block Model via Graph Repair

    [https://arxiv.org/abs/2612.38401](https://arxiv.org/abs/2612.38401)

    该论文提出了一种利用非相邻顶点对信息的图修复算法，通过在共同邻居构成团的非相邻顶点间添加边，克服了现有基于删边方法的结构性局限，从而实现几何块模型的精确恢复。

    

    在几何块模型（GBM）中，顶点具有随机位置，同社区顶点对在较大的半径范围内相连，而跨社区顶点对在较小的半径范围内相连。现有的GBM精确恢复方法基于共同邻居数量来删除边。然而，这类方法存在一个结构性局限：同社区边和跨社区边可能拥有相似数量的共同邻居，因此删除跨社区边时也可能导致社区内部断开连接。为解决这一局限，我们提出了一种图修复算法，该算法利用了删除方法所忽略的非相邻顶点对的信息。我们引入了一种确定性测试：如果两个不相邻的顶点拥有足够多的共同邻居，且这些共同邻居在原图中构成一个团，则在这两个顶点之间添加一条边。对于一维GBM中两个平衡的社区，其社区内连接半径为 $a\log n/n$、跨社区连接半径为 $b\log n/n$ 的情况下，我们……

    arXiv:2612.38401v1 Announce Type: cross  Abstract: In the geometric block model (GBM), vertices have random positions and are connected within a larger radius for same-community pairs than for cross-community pairs. Existing methods for exact recovery in the GBM delete edges based on their common-neighbor counts. However, such methods face a structural limitation: same-community and cross-community edges can have similar common-neighbor counts, so removing the latter may also disconnect a community. To address this limitation, we propose a graph repair algorithm that uses information about non-adjacent pairs overlooked by the deletion method. We introduce a deterministic test that adds an edge between two non-adjacent vertices if they have sufficiently many common neighbors and these common neighbors form a clique in the original graph. For two balanced communities in the one-dimensional GBM with within- and cross-community connection radii $a\log n/n$ and $b\log n/n$, respectively, we
    
[^167]: 直推式生成建模：学习能够扩展到未见条件的机器人策略

    Transductive Generative Modeling: Learning Robot Policies that can Extend to Unseen Conditions

    [https://arxiv.org/abs/2612.38386](https://arxiv.org/abs/2612.38386)

    本文提出直推式生成建模（TGM），通过将支撑域外条件表示为域内锚点加位移的重参数化，并对扩散去噪函数或流匹配速度场施加可学习的双线性修正，使机器人策略能够泛化到训练分布之外的未见条件。

    

    条件生成建模能够从演示数据中学习多模态的机器人行为，然而对训练分布之外的未见条件进行鲁棒泛化仍然是一个挑战。在本工作中，我们提出了直推式生成建模，这是一种利用条件生成模型的直推式重参数化来实现支撑域外泛化的算法。这种重参数化使得某些支撑域外条件——我们称之为“delta可表示”条件——能够由一个支撑域内的锚点和一个支撑域内的位移来表示。TGM并非将直推直接应用于策略输出，而是分别在扩散模型和流匹配模型中，对以锚点为条件的去噪函数或速度场施加一个学习到的双线性修正。我们开发了一种具有共享潜在特征的多输出双线性参数化方法，刻画了其表达能力，并提供了泰勒解释来支撑该方法的设计动机。

    arXiv:2612.38386v1 Announce Type: cross  Abstract: Conditional generative modeling enables learning multimodal robotic behaviors from demonstrations, while robust generalization to unseen conditions outside the training distribution remains a challenge. In this work, we propose Transductive Generative Modeling (TGM), an algorithm that leverages a transductive reparameterization of conditional generative models for Out-of-Support (OOS) generalization. This reparameterization allows some OOS conditions, which we call delta-representable, to be represented by an in-support anchor and an in-support displacement. Rather than applying transduction directly to policy outputs, TGM applies a learned bilinear correction to the anchor-conditioned denoising function or velocity field in diffusion and flow matching models, respectively. We develop a multi-output bilinear parameterization with shared latent features, characterize its expressivity, and provide a Taylor interpretation that motivates t
    
[^168]: 面向去中心化测地凸优化的混合黎曼梯度跟踪方法

    Hybrid Riemannian Gradient Tracking for Decentralized Geodesically Convex Optimization

    [https://arxiv.org/abs/2612.38385](https://arxiv.org/abs/2612.38385)

    该论文提出混合黎曼梯度跟踪方法（H-RGT），通过在外围欧氏空间中存储和传递一阶跟踪变量、同时在流形上保持内在一致性与流形值更新，避免了向量传输和投影操作，解决了黎曼流形上去中心化测地凸优化缺乏全局线性结构的核心难题。

    

    我们研究了一类一般的等距嵌入黎曼流形上、在局部几何正则性条件下的光滑测地凸聚合目标的确定性去中心化优化问题。其核心挑战在于：精确的去中心化方法在算法和分析两个层面都高度依赖线性运算，而流形本身并不具备统一的全局线性结构。我们提出了混合黎曼梯度跟踪方法（H-RGT），该方法在外围欧几里得空间中存储并传递一阶跟踪变量，同时保持内在的一致性共识以及流形值的决策更新。这一架构避免了跟踪递归中的向量传输、原始变量的外围平均与最近点投影，以及对局部目标函数必须存在外围扩展的要求。在分析中，我们利用外围光滑性，建立了一个统一的目标—网络 Lyapunov 框架。

    arXiv:2612.38385v1 Announce Type: cross  Abstract: We study deterministic decentralized optimization of a smooth geodesically convex aggregate objective over a general class of isometrically embedded Riemannian manifolds under local geometric regularity. The central challenge is that exact decentralized methods rely heavily on linear operations at both the algorithmic and analytical levels, whereas manifolds do not admit a common global linear structure. We introduce Hybrid Riemannian Gradient Tracking (H-RGT), which stores and communicates first-order tracking variables in the ambient Euclidean space while preserving intrinsic consensus and manifold-valued decision updates. This architecture avoids vector transport in the tracking recursion, ambient averaging and nearest-point projection of the primal variables, and any requirement that the local objectives admit ambient extensions. In the analysis, we use ambient smoothness and develop a unified objective--network Lyapunov framework 
    
[^169]: 面向不确定性下高效地热预测与推断的联合神经算子

    Joint neural operator for efficient geothermal forecasting and inference under uncertainty

    [https://arxiv.org/abs/2612.38372](https://arxiv.org/abs/2612.38372)

    提出联合神经算子GeoUNO，可在渗透率不确定条件下高效实现地热储层温度与压力的联合预测、推断与设计，10年预测误差在八个对比模型中均为最低，且监测数据融合可将全场误差最多降低97%。

    

    可靠的地热开发需要在渗透率不确定的条件下对热量开采和压力累积进行预测，但高保真度的多物理场模拟使集合分析的成本高昂。本文提出了GeoUNO，一种可在不确定性条件下进行温度-压力联合预测、推断与设计的神经算子。我们在能够代表纽约州中部深层地热条件的合成二维测试场景上评估了GeoUNO。在完整的10年预测轨迹上，GeoUNO的温度平均RMSE为0.336 K，压力平均RMSE为0.432 MPa，两者均是在同一协议下训练的八个模型中最低的。随后，我们在24个储层中比较了不同的监测策略。将局部渗透率测量与17个位置四年的温度和压力观测相结合，相对于地质先验，可使10年全场压力平均RMSE降低97%，温度平均RMSE降低45%。在固定运行

    arXiv:2612.38372v1 Announce Type: new  Abstract: Reliable geothermal development requires forecasts of heat extraction and pressure buildup under uncertain permeability, but high-fidelity multiphysics simulations make ensemble analysis costly. Here we introduce GeoUNO, a neural operator for joint temperature-pressure forecasting, inference and design under uncertainty. We evaluate GeoUNO on synthetic two-dimensional test scenarios representative of deep geothermal conditions in central New York State. Over the full 10-year trajectory, GeoUNO achieves average RMSEs of 0.336 K for temperature and 0.432 MPa for pressure. Both are the lowest among eight models trained under a common protocol. We then compare monitoring strategies in 24 reservoirs. Combining local permeability measurements with four years of temperature and pressure observations at 17 locations reduces the mean 10-year field RMSE by 97% for pressure and 45% for temperature relative to the geologic prior. Under fixed operati
    
[^170]: 基于切片测度的最优切片 Wasserstein 距离

    Optimal Sliced Wasserstein via Slicing Measures

    [https://arxiv.org/abs/2612.38371](https://arxiv.org/abs/2612.38371)

    该论文提出最优切片 Wasserstein (OSW) 距离，将切片分布推广为仅需给出 Wasserstein 距离下界的切片测度，并在此类测度上最大化投影传输代价，从而获得比经典正交基切片方法更紧的 Wasserstein 距离下界。

    

    现有的切片 Wasserstein (SW) 距离的各种变体，都是将一维投影 Wasserstein 距离关于投影函数上的一个切片分布进行积分。因此，它们可能构成 Wasserstein 距离的松散下界。我们超越了切片分布的限制，转而考虑一种切片测度，即投影函数上的一个非负测度，其仅需满足能够给出 Wasserstein 距离的下界这一条件。我们将最优切片 Wasserstein (OSW) 距离定义为在此类测度上所能达到的最大投影传输代价。对于线性投影和平方欧氏代价，该约束变成一个二阶矩条件，允许总质量高达维度 $d$。这一测度族包含了沿标准正交基的一维代价求和的经典形式，并且我们证明标准正交基一般情况下并非最优。我们证明 OSW 是介于最大切片 Wasserstein 距离与 Wasserstein [距离之间的一个度量]。

    arXiv:2612.38371v1 Announce Type: cross  Abstract: Existing variants of sliced Wasserstein (SW) distances integrate the one-dimensional projected Wasserstein distance with respect to a slicing distribution over the projection function. As a result, they might form loose lower bounds of Wasserstein distance. We go beyond slicing distributions and consider a slicing measure, which is a nonnegative measure over the projection function that is only required to yield a lower bound of Wasserstein distance. We define Optimal Sliced Wasserstein (OSW) distance as the largest projected transport cost over such measures. For linear projection and the squared Euclidean cost, the constraint becomes a second-moment condition which allows a total mass up to the dimension $d$. This family contains the classical sum of the one-dimensional costs along an orthonormal basis, and we show that orthonormal bases are not optimal in general. We show that OSW is a metric between max-sliced Wasserstein and Wasse
    
[^171]: PUCS MinHash：用于乘积Jaccard相似度估计的乘积-并集一致性采样

    PUCS MinHash: Product-Union Consistent Sampling for Product Jaccard Similarity Estimation

    [https://arxiv.org/abs/2612.38366](https://arxiv.org/abs/2612.38366)

    该论文提出PUCS MinHash方法，首次实现了对乘积Jaccard相似度（J_prod）的估计，填补了现有MinHash方法只能收敛于加权Jaccard相似度（J_wt）而无法估计J_prod的空白。

    

    Jaccard相似度是大规模相似度搜索的基石，而MinHash是其经典的局部敏感哈希（LSH）算法族。针对实值向量，现有的MinHash方法面向加权Jaccard相似度（J_wt），该相似度使用逐元素的最小值和最大值。我们研究了一种不同的度量方式——乘积Jaccard指数（J_prod），它用乘积取代最小值，用概率和取代最大值。凡是在分数值表现为独立发生概率的场景中，J_prod都会自然出现：它是独立采样实现的期望交集与期望并集之比，是在网格单元内随机放置的栅格化形状的期望重叠度，也是图像分割中软Jaccard目标函数所基于的系数。然而，目前尚无MinHash方案能够估计J_prod：标准加权MinHash收敛于J_wt而非J_prod。我们引入了乘积-并集一致性采样（Product-Union Consistent Sampling）……

    arXiv:2612.38366v1 Announce Type: cross  Abstract: Jaccard similarity underpins large-scale similarity search, and MinHash is its canonical locality-sensitive hashing (LSH) family. For real-valued vectors, existing MinHash methods target the weighted Jaccard similarity ($J_{wt}$), which uses element-wise minimum and maximum. We study a different measure, the Product Jaccard index ($J_{prod}$), which replaces the minimum with a product and the maximum with a probabilistic sum. $J_{prod}$ arises wherever fractional values behave as independent occurrence probabilities: it is the ratio of the expected intersection to the expected union of independently sampled realizations, the expected overlap of rasterized shapes placed at random within grid cells, and the coefficient underlying the soft Jaccard objective used in image segmentation. Yet no MinHash scheme estimates $J_{prod}$: standard weighted MinHash converges to $J_{wt}$, not $J_{prod}$. We introduce Product-Union Consistent Sampling 
    
[^172]: 被跳过的标记并非随机样本：一种针对稀疏注意力的单标记校正方法

    Skipped Tokens Are Not a Random Sample: A One-Token Correction for Sparse Attention

    [https://arxiv.org/abs/2612.38347](https://arxiv.org/abs/2612.38347)

    该论文揭示稀疏注意力中被跳过的标记因选择偏差而非上下文的随机样本，并通过截断高斯模型首次推导出修正标记的值和权重的闭式表达式，使得256个标记加一个修正标记即可在长上下文解码中优于使用1024个标记的传统稀疏近似。

    

    稀疏注意力能加快长上下文解码速度：对于每个新标记，每个注意力头只读取得分最高的几百个标记。被跳过的数千个标记仍然携带注意力权重，因此近期的做法是用一个由上下文简单统计量计算出的额外标记来替代它们。然而，大多数此类估计都忽略了一个选择偏差：被跳过的标记并非上下文的随机样本，而是最高得分被截断后剩下的部分，并且解码器知道截断点在哪里——即它刚刚读取的最弱标记的得分处。本文用一个低于该截断点的高斯分布对得分进行建模，得到了额外标记的权重和值的闭式表达式；据作者所知，其中关于值的表达式是全新的。这一修正标记无需训练且几乎不增加任何开销。在使用四个最高达8B参数的模型处理长篇书籍的实验中，256个标记加上这一个修正标记，比使用1,024个标记更接近稠密注意力的效果。

    arXiv:2612.38347v1 Announce Type: new  Abstract: Sparse attention makes long-context decoding faster: for every new token, each attention head reads only the few hundred tokens with the highest scores. The thousands of skipped tokens still hold attention weight, so recent methods replace them by one extra token, computed from simple statistics of the context. Most of these estimates overlook a selection bias. The skipped tokens are not a random sample of the context. They are what remains after its highest scores have been cut off, and the decoder knows where the cut is: at the score of the weakest token that it has just read. We model the scores by a Gaussian below this cut and obtain closed-form expressions for the weight and the value of the extra token; to our knowledge, the one for the value is new. This token needs no training and costs almost nothing. On long books, with four models of up to 8B parameters, 256 tokens plus this one are closer to dense attention than 1,024 tokens 
    
[^173]: 通过编辑定位的补丁预测实现组合文档图像检索

    Composed Document Image Retrieval via Edit-Localized Patch Prediction

    [https://arxiv.org/abs/2612.38339](https://arxiv.org/abs/2612.38339)

    该论文提出了首个面向组合文档图像检索任务的基准数据集CDocIR（含22,925个三元组），其中目标图像是参考文档经过添加、删除、替换、移动或重排版等编辑后的版本，且要求模型能够区分同一文档的不同编辑版本。

    

    组合图像检索（CIR）利用一张参考图像和一段简短的修改文本来检索目标图像。现有的CIR基准数据集将分别收集的自然场景或时尚产品图像配对，并由文本描述二者之间的差异。我们研究组合文档图像检索任务，其中目标是参考文档经过编辑后的版本，页面元素被添加、删除、替换、移动或重新样式化。我们提出了CDocIR，这是面向该设置的首个基准数据集，包含22,925个三元组，每个三元组由一张参考图像、一段修改文本和一张目标图像组成，构建自五个类别的公开文档。在评估方面，检索库中包含来自同一文档但经过不同编辑的干扰项，要求方法能够区分同一文档的不同版本。在CDocIR上，仅使用参考图像即是一个强基线，而仅使用文本表现较差，但与参考图像结合使用时能够提升检索效果。我们对现有的CIR方法进行了基准测试（原文摘要在此处截断）。

    arXiv:2612.38339v1 Announce Type: cross  Abstract: Composed image retrieval (CIR) uses a reference image and a short modification text to retrieve a target image. Existing CIR benchmarks pair separately collected images of natural scenes or fashion products, with text describing their differences. We study composed document image retrieval, where the target is a edited version of the reference, with page elements added, removed, replaced, moved, or restyled. We introduce CDocIR, the first benchmark for this setting, with 22,925 triplets, each containing a reference image, modification text, and a target image, built from public documents across five classes. For evaluation, the galleries include same-source distractors with different edits, requiring methods to distinguish versions of the same document. On CDocIR, the reference image alone is a strong baseline, while text alone performs poorly but improves retrieval when paired with the reference. Benchmarking existing CIR methods and 
    
[^174]: 2CWAIL：在跨域模仿学习中解耦演示次优性与动力学失配

    2CWAIL: Disentangling Suboptimality from Dynamics Mismatch in Cross-Domain Imitation Learning

    [https://arxiv.org/abs/2612.38318](https://arxiv.org/abs/2612.38318)

    本文提出2CWAIL统一框架，通过循环一致的潜在对齐模块和逆动力学模型，在演示次优、无动作标注且源域与目标域动力学失配的跨域模仿学习场景中，将演示质量的次优性与域间动力学差异解耦处理，并引入目标兼容性信号重新加权不完美演示。

    

    模仿学习（IL）通常假设演示是最优的、带有动作标签的、且在学习者所处的同一域中生成。我们研究了这三个假设同时失效的场景：即演示在转移动力学与学习者不同的源域中收集，且这些演示次优且不含动作标注。现有的基于置信度的方法利用源域质量信息来对不完美的演示进行重新加权，然而仅凭这些信息无法判断某个源域转移是否与目标域动力学兼容，因此需要引入额外的目标兼容性信号。我们提出了跨域置信度加权对抗模仿学习（2CWAIL），这是一个包含三个组件的统一框架：(i) 一个循环一致的潜在对齐模块，能够在无需配对数据的情况下将源域专家观测映射到目标潜在空间；(ii) 一个逆动力学模型（IDM），用于在目标域中恢复代理动作，从而使模仿……

    arXiv:2612.38318v1 Announce Type: cross  Abstract: Imitation Learning (IL) usually assumes demonstrations that are optimal, action-labelled, and generated in the same domain as the learner. We study the setting in which all three assumptions fail at once: suboptimal, action-free demonstrations collected in a source domain whose transition dynamics differ from the learner's. Existing confidence-based methods use source-quality information to reweight imperfect demonstrations. Such information alone does not establish whether a source transition is compatible with target dynamics, motivating an additional target-compatibility signal. We propose Cross-domain Confidence Weighted Adversarial Imitation Learning (2CWAIL), a unified framework with three components: (i) a cycle-consistent latent alignment module that maps source expert observations into the target latent space without paired data; (ii) an Inverse Dynamics Model (IDM) that recovers proxy actions in the target domain, enabling im
    
[^175]: 在自主显微镜中利用智能体审查的跨异构参数空间主动学习发现隐藏的纳米尺度特征

    Discovering Hidden Nanoscale Features with Agent-Reviewed Active Learning Across Heterogeneous Parameter Spaces in Autonomous Microscopy

    [https://arxiv.org/abs/2612.38313](https://arxiv.org/abs/2612.38313)

    该论文提出了一种由LLM审查器驱动的多模态主动学习框架，能够在自主显微镜实验中动态切换并融合异构参数空间（结构深度核学习与坐标高斯过程回归），从而成功发现不出现在结构图像中的隐藏纳米尺度特征。

    

    自主实验中的主动学习通常依赖于固定的参数空间和模型，当重要因素位于该空间之外时会限制科学发现的能力。特别是，将不同参数纳入单一空间或融合异构参数空间往往十分困难。为了解决这一局限性，我们开发了一个多模态学习框架，将多个异构参数空间纳入同一个主动学习循环中，其中一个大型语言模型（LLM）审查器（可选择人工输入）会识别哪个参数空间信息量最大，并相应地切换正在使用的模型。在一项自主导电原子力显微镜实验中，我们在存在一个受控隐藏特征（该特征会改变光谱响应但不显示在结构图像中）的情况下，将基于结构的深度核学习与基于坐标的高斯过程回归相结合。这两个模型具有互补的优势：结构

    arXiv:2612.38313v1 Announce Type: new  Abstract: Active learning in autonomous experiments usually relies on a fixed parameter space and model, limiting discovery when important factors lie outside that space. In particular, it is often difficult to incorporate different parameters into a single space or to fuse heterogeneous parameter spaces. To address this limitation, we develop a multimodal learning framework that incorporates multiple heterogeneous parameter spaces into one active-learning loop, in which an LLM reviewer, with optional human input, identifies which parameter space is most informative and changes the model in use accordingly. In an autonomous conductive atomic force microscopy experiment, we integrate structure-based deep kernel learning with coordinate-based Gaussian process regression in the presence of a controlled hidden feature that alters the spectroscopic response without appearing in the structural image. The two models have complementary strengths: structur
    
[^176]: 超越均匀Fisher非退化性：面向策略优化的探索性相容回归

    Beyond Uniform Fisher Non-Degeneracy: Exploratory Compatible Regression for Policy Optimization

    [https://arxiv.org/abs/2612.38297](https://arxiv.org/abs/2612.38297)

    该论文放松了策略梯度全局收敛分析中普遍要求的均匀Fisher非退化性假设，提出在更新估计时从独立行为策略采样动作的探索性相容回归方法，使更新方向在次优平稳点处保持非零，从而改进策略优化。

    

    策略梯度方法的全局收敛性分析通常依赖于均匀Fisher非退化性和强函数逼近假设。我们证明，当这类广泛使用的假设组合在每个参数处都被施加时，会限制目标函数的景观，并且在逼近误差为零时迫使目标函数为常数。我们通过控制平均低估而非均方逼近误差，并要求更新估计问题在一个独立的动作采样分布下保持良态，从而放松了这些要求。基于这些条件，我们对自然策略梯度进行了修改：在估计更新时从一个单独的行为策略中采样动作，同时保留当前策略的状态分布和优势函数。由此得到的更新方向在传统自然策略梯度停滞的次优平稳点处仍可保持非零。对于固定的问题参数……（摘要在此处截断）

    arXiv:2612.38297v1 Announce Type: cross  Abstract: Global convergence analyses of policy gradient methods often rely on uniform Fisher non-degeneracy and strong function approximation assumptions. We show that a widely used combination of these assumptions, when imposed at every parameter, restricts the objective landscape and forces the objective to be constant when approximation error is zero. We relax these requirements by controlling average underestimation rather than mean-squared approximation error, and requiring the update estimation problem to remain well-conditioned under a separate action-sampling distribution. Based on these conditions, we modify natural policy gradient by sampling actions from a separate behavior policy when estimating updates, while retaining the current policy's state distribution and advantage function. The resulting direction can remain nonzero at suboptimal stationary points where conventional natural policy gradient stalls. For fixed problem paramete
    
[^177]: 用于时间外推与细空间网格高效训练的可分离潜变量演化DeepONet（SLED）

    Separable latent evolution DeepONet for temporal extrapolation and efficient training on fine spatial grids

    [https://arxiv.org/abs/2612.38293](https://arxiv.org/abs/2612.38293)

    提出可分离潜变量演化DeepONet（SLED），通过编码器将初始场映射到低维潜变量状态、由经典积分器推进时间切向量，并用仅需计算一次即可复用的空间基函数进行解码，从而实现精确的时间外推和在细空间网格上的高效训练。

    

    对于应用于时间依赖偏微分方程（PDE）的神经算子而言，精确的时间外推仍然是一个挑战。采用时空主干网络的传统DeepONet在遇到训练时间区间之外的输入时会失效，而自回归模型在连续预测过程中会不断累积误差。通过时间积分推进物理场的时间积分型神经算子则需要在每个积分阶段对整个网格进行网络评估。我们提出了可分离潜变量演化DeepONet（SLED），它学习低维潜变量状态的时间切向量。编码器将初始物理场映射到该潜变量状态，随后由经典数值积分器对其进行时间推进。DeepONet解码器则从演化的潜变量状态和一个仅需计算一次并在所有输出时刻重复使用的空间基函数重建物理场。在二维和三维情形下，我们对每个空间坐标采用独立的主干网络。我们将SLED与传统DeepONet进行了比较。

    arXiv:2612.38293v1 Announce Type: new  Abstract: Accurate temporal extrapolation remains a challenge for neural operators applied to time-dependent partial differential equations (PDEs). Conventional DeepONets with a space-time trunk encounter time inputs outside the training interval, while autoregressive models accumulate errors over successive predictions. Time-integrated neural operators that advance the physical field require network evaluations over the entire grid at each integration stage. We introduce the separable latent evolution DeepONet (SLED), which learns the temporal tangent of a low-dimensional latent state. An encoder maps the initial field to this state, which is advanced using a classical integrator. A DeepONet decoder reconstructs the field from the evolving latent state and a spatial basis evaluated once and reused at all output times. In two and three dimensions, we employ a separate trunk for each spatial coordinate. We compare SLED with a conventional DeepONet 
    
[^178]: LCRNet：用于脑电图解码的局部协方差表示学习

    LCRNet: Localized Covariance Representation Learning for EEG Decoding

    [https://arxiv.org/abs/2612.38277](https://arxiv.org/abs/2612.38277)

    提出了LCRNet框架，通过将时间特征分割为重叠片段并构建局部SPD协方差表示，再在对数欧几里得空间中结合逐类原型学习与可靠性感知聚合，提升了脑电图解码性能。

    

    脑电图（EEG）解码由于时间变异性和异构空间依赖性而依然充满挑战。基于协方差的方法将脑电信号建模为对称正定（SPD）矩阵，从而能够利用二阶统计信息。然而，现有的基于SPD的方法往往未能充分挖掘局部协方差信息，限制了对细粒度时间变化和复杂类内分布的建模。为解决这一问题，我们提出了LCRNet，一个用于脑电图解码的局部协方差表示学习框架。LCRNet将时间特征划分为重叠的片段，并使用迹归一化的可学习收缩协方差估计构建局部SPD表示。随后，这些局部表示被映射到对数欧几里得空间，其中逐类原型学习和可靠性感知聚合共同实现几何感知的分类。

    arXiv:2612.38277v1 Announce Type: new  Abstract: Electroencephalography (EEG) decoding remains challenging due to temporal variability and heterogeneous spatial dependencies. Covariance-based methods model EEG signals as symmetric positive definite(SPD) matrices, enabling the exploitation of second-order statistical information. However, existing SPD-based methods often fail to fully exploit localized covariance information, limiting the modeling of fine-grained temporal variations and complex intra-class distributions. To address this issue, we propose LCRNet, a localized covariance representation learning framework for EEG decoding. LCRNet partitions temporal features into overlapping segments and constructs localized SPD representations using trace-normalized learnable shrinkage covariance estimation. The local representations are then mapped into the Log-Euclidean space, where class-wise prototype learning and reliability-aware aggregation jointly perform geometry-aware classificat
    
[^179]: 面向长上下文编辑的编辑路径缓存修复

    Edit-Path Cache Repair for Long-Context Editing

    [https://arxiv.org/abs/2612.38268](https://arxiv.org/abs/2612.38268)

    提出无需训练的EPCR方法，通过追踪编辑传播路径并重放编辑条目及下游窗口，修复长上下文KV缓存编辑后的残余因果陈旧性，使生成结果与完整重计算保持一致。

    

    长上下文推理会复用预先获取的键值（KV）缓存，然而上下文在缓存构建之后经常会被编辑。我们研究编辑后缓存修复问题，即在原位编辑之后更新缓存，使生成结果与完整重计算相匹配。位置修复可以将复用状态与其新位置重新对齐，但这些状态仍编码着编辑前的前缀内容。我们将这种失效称为“残余因果陈旧性”。当被编辑的事实被较远下游位置消耗时，生成结果会返回编辑前的答案。这种陈旧性沿着一条编辑路径传播：从紧随编辑之后的条目，经过消耗被编辑事实的状态，最终到达读取这些状态的问题。我们证明，这种陈旧性通过对编辑文本的注意力进入状态，并通过对该状态的注意力影响生成。我们提出了编辑路径缓存修复（EPCR），这是一种无需训练的方法，它重放编辑条目以及编辑所能到达且生成过程所读取的下游窗口。

    arXiv:2612.38268v1 Announce Type: new  Abstract: Long-context inference reuses a prefetched key-value (KV) cache, yet the context is often edited after the cache is built. We study edited-cache repair, which updates the cache after an in-place edit so that generation matches full recomputation. Position repair realigns the reused states with their new positions, but they still encode the pre-edit prefix. We call this failure residual causal staleness. When the edited fact is consumed far downstream, generation returns the pre-edit answer. The staleness travels along an edit path from the entry right after the edit, through the states that consume the edited fact, to the question that reads them. We show that it enters a state through attention to the edited text and reaches generation through the attention paid to that state. We propose Edit-Path Cache Repair (EPCR), a training-free method that replays the entry and then the downstream windows that the edit reaches and generation reads
    
[^180]: 失配揭示可靠性：针对测试时视图噪声的鲁棒多视图学习

    Mismatch Reveals Reliability: Robust Multi-View Learning against Test-Time View Noise

    [https://arxiv.org/abs/2612.38261](https://arxiv.org/abs/2612.38261)

    提出MRR框架，通过用其他带标签样本替换视图来构造受控对应失配，并利用标签一致性作为无需额外标注的任务目标，从中学得视图可靠性估计器，使多视图学习在面对语义失配、质量退化等混合测试时视图噪声时保持鲁棒。

    

    多视图学习通过整合来自多个信息源的互补信息来提升预测性能。然而，现实世界的系统在运行过程中可能遭遇各种形式的干扰，包括视图语义失配和视图质量退化，即测试时视图噪声。学习在这种扰动下评估可靠性极具挑战性，因为可能出现的测试时噪声无法被穷尽地预知。为解决这一问题，我们提出了失配揭示可靠性框架，该框架能够从受控失配中学习估计视图可靠性，并可泛化到混合的测试时噪声场景。具体而言，MRR通过用其他带标签样本的观测替换选定视图来构建受控的对应关系扰动，并借助源样本到目标样本的标签一致性揭示任务一致性目标，且无需额外标注。在这些目标的引导下，上下文估计器学习视图……（原文摘要在此处截断）

    arXiv:2612.38261v1 Announce Type: cross  Abstract: Multi-view learning enhances predictive performance by integrating complementary information from multiple sources. However, real-world systems may encounter various forms of interference during operation, including view semantic mismatches and view quality degradation, i.e., test-time view noise. Learning to assess reliability across such disturbances is challenging because possible test-time noise cannot be exhaustively anticipated. To address this, we propose Mismatch Reveals Reliability (MRR), a framework that learns to estimate view reliability from controlled mismatches and can generalize to hybrid test-time noisy scenarios. Specifically, MRR constructs controlled correspondence perturbations by replacing selected views with observations from other labeled samples, revealing task-consistency targets through source-to-target label agreement without additional annotations. Guided by these targets, a contextual estimator learns view
    
[^181]: 阈值核：离散跳变如何主导稠密低比特训练

    Threshold Kernels: How Discrete Jumps Govern Dense Low-Bit Training

    [https://arxiv.org/abs/2612.38260](https://arxiv.org/abs/2612.38260)

    该论文提出阈值核理论，揭示了直通估计训练中离散跳变（权重穿越阈值）的频率如何决定低比特神经网络训练的成功与否，并给出了稠密三层网络部署损失的收敛定律。

    

    具有二值权重和激活值的网络在两个数据集上的每个权重设置下具有相同的交叉熵。然而，直通估计训练使一个数据集上的损失降为零，而另一个数据集上的损失在随宽度增长的区间内至少随累积步长线性增长。反向传播将舍入视为恒等映射，因此被忽略的输入坐标会影响更新，梯度内积会逆转排序。我们的阈值核通过对跳变按穿越频率加权，预测宽度为 $m$ 的稠密三层网络的部署损失。记 $T$ 为一加累积步长。在对角稳定性条件下，当 $m,T\to\infty$ 且 $\log T=o(m^\gamma)$（$0<\gamma<1/18$ 固定）时，$T$ 乘以损失收敛到一个显式常数。有界的无偏小批量权重保持该极限，且对 $\log T$ 的平均将该定律扩展到 $\log T$ 为 $\sqrt m$ 阶的情况（直至对数因子）。对于冲突标签，我们推导了平衡…

    arXiv:2612.38260v1 Announce Type: cross  Abstract: A network with binary weights and activations has identical cross-entropy on two datasets at every weight setting. Yet straight-through training drives loss to zero on one, while loss on the other grows at least linearly in cumulative step size over an interval that lengthens with width. Backpropagation treats rounding as the identity, so an ignored input coordinate affects updates and gradient inner products reverse the ranking. Our threshold kernel predicts deployed loss in dense three-layer networks of width $m$ by weighting jumps by crossing frequency. Write $T$ for one plus cumulative step size. Under diagonal stability, $T$ times loss converges to an explicit constant as $m,T\to\infty$ with $\log T=o(m^\gamma)$, $0<\gamma<1/18$ fixed. Bounded unbiased minibatch weights preserve the limit, and averaging over $\log T$ extends the law to $\log T$ of order $\sqrt m$, up to logarithmic factors. For conflicting labels we derive equilib
    
[^182]: DynAI：面向前沿大语言模型系统仿真的耦合动态行为合成

    DynAI: Coupled Dynamic Behavior Synthesis for Frontier LLM System Simulation

    [https://arxiv.org/abs/2612.38243](https://arxiv.org/abs/2612.38243)

    DynAI提出两阶段“提取-合成”框架，通过耦合建模MoE路由、前缀KV复用、动态稀疏注意力和推测解码这四种动态机制，将模型行为与硬件时序解耦，实现对前沿LLM系统的准确端到端动态仿真。

    

    前沿大语言模型（LLM）依赖于四种相互耦合的、依赖于输入和状态的动态机制：混合专家（MoE）路由、跨请求的前缀KV缓存复用、动态稀疏注意力的页选择，以及草稿接受率不确定的推测解码（SpecDec）。现有的系统模拟器要么通过静态均匀抽象忽略这些行为，要么将其建模为相互解耦的逐token直方图，导致负载均衡、内存带宽和尾延迟方面的严重误差，从而扭曲架构决策。而在数据中心GPU集群上收集硬件追踪数据同样不切实际：前沿模型快速演进，且绑定于特定硬件的追踪数据无法迁移到尚未构建的硬件上。我们提出了DynAI，一个两阶段的“提取-合成”框架，将硬件无关的模型行为与硬件特定的时序后端解耦，实现端到端的4D动态仿真。基于一项揭示尖锐敏感性的实证研究的指导……

    arXiv:2612.38243v1 Announce Type: cross  Abstract: Frontier large language models (LLMs) rely on four coupled input- and state-dependent dynamic mechanisms: Mixture-of-Experts (MoE) routing, cross-request Prefix KV reuse, Dynamic Sparse Attention page selection, and Speculative Decoding (SpecDec) with uncertain draft acceptance. Existing system simulators either omit these behaviors via static uniform abstractions or model them as decoupled per-token histograms, causing severe inaccuracies in load balance, memory bandwidth, and tail latency that distort architectural decisions. Collecting hardware traces on datacenter GPU clusters is equally impractical: frontier models evolve rapidly, and hardware-bound traces cannot transfer to unbuilt hardware.   We present DynAI, a two-stage extract-then-synthesize framework that decouples hardware-independent model behavior from hardware-specific timing backends for end-to-end 4D dynamic simulation. Guided by an empirical study revealing sharp sen
    
[^183]: 通过主动几何合成实现神经算子的分布外泛化

    Out-of-Distribution Generalization of Neural Operators via Active Geometry Synthesis

    [https://arxiv.org/abs/2612.38241](https://arxiv.org/abs/2612.38241)

    提出主动几何合成（AGS）方法，通过主动学习合成神经算子最不确定的几何形状，显著提升神经算子对分布外几何特征的泛化能力。

    

    在复杂几何上训练用于求解偏微分方程（PDE）的神经算子需要高质量的仿真数据集，这些数据集通常通过对少数特定形状进行精细参数化来设计，使得生成的几何形状所覆盖的物理动力学范围接近于基础形状。然而，由于几何上看似微小的变化可能引发截然不同的物理动力学，使用此类数据训练的神经算子对工程与设计优化中可能出现的未见几何特征的泛化能力较差。在这项工作中，我们提出了主动几何合成（AGS），这是一种新颖的几何主动学习方法，通过合成神经算子最不确定的几何形状来提升其分布外（OOD）泛化能力。具体而言，AGS 为少数基础几何配备低维自由形状变形，并最大化通过拉普拉斯近似获得的解场的预测方差（原文摘要在此处截断）。

    arXiv:2612.38241v1 Announce Type: new  Abstract: Training neural operators for PDEs over complex geometries requires high-quality simulation datasets that are often designed by careful parameterization of a few specific shapes, yielding geometries that cover a range of physical dynamics close to those of the base shapes. Still, as seemingly small changes in the geometry can induce widely different physical dynamics, neural operators trained with such data generalize poorly to unseen geometric features that may arise in engineering and design optimization. In this work, we propose Active Geometry Synthesis (AGS), a novel geometric active learning method that improves the out-of-distribution (OOD) generalization of neural operators by synthesizing the geometries the operator is most uncertain about. Specifically, AGS equips a few base geometries with low-dimensional free-form deformations, and maximizes the predictive variance of the solution field, obtained by the Laplace approximation,
    
[^184]: DASH：基于混合模型的激活与状态进行草稿生成

    DASH: Drafting from Activations and State of Hybrids

    [https://arxiv.org/abs/2612.38234](https://arxiv.org/abs/2612.38234)

    DASH 是一个面向门控线性注意力与全注意力混合架构大模型的推测解码块级草稿生成器，它首次同时读取目标模型的 GDN 循环状态与隐藏状态，并辅以权重共享二次草稿生成、低秩 logits 精炼器和被拒位置状态携带三项设计，从而显著提升草稿质量和生成速度。

    

    推测解码通过让一个小型草稿模型提出多个候选词元、再由目标模型在一次前向传播中统一验证，从而加速生成过程。现有的块级草稿生成器以目标模型的隐藏状态作为条件，这一设计专为纯注意力模型而构建。而将门控线性注意力层与全注意力层交替混合的目标模型，其大部分上下文信息保存在循环状态之中，这是现有草稿生成器无法读取的。我们提出了 DASH（Drafting from Activations and State of Hybrids），一个面向混合架构目标模型的块级草稿生成器，它在读取目标模型隐藏状态的同时，还读取其 GDN 循环状态。在此读取机制之上还包括三个附加组件：权重共享的第二轮草稿生成、作用于草稿 logits 的低秩精炼器，以及将被拒绝位置处目标模型隐藏状态带入下一轮的携带机制。其候选词元以树的形式进行验证，并由一个学习得到的排序选择器进行排序。我们在 Qwen3.8-27B 上训练 DASH，通过蒸馏目标模型自身的贪婪续写：

    arXiv:2612.38234v1 Announce Type: new  Abstract: Speculative decoding speeds up generation by letting a small drafter propose several tokens that the target model verifies in one forward pass. Current block drafters condition on the target's hidden states, a design built for attention-only models. Hybrid targets that interleave gated linear-attention (GDN) layers with full attention carry much of their context in a recurrent state, which these drafters never see. We present DASH (Drafting from Activations and State of Hybrids), a block drafter for hybrid targets that reads the target's GDN recurrent state alongside its hidden states. Three further parts sit on top of that read: a weight-shared second drafting pass, a low-rank refiner on the draft logits, and a carry of the target's hidden states at rejected positions into the next round. Its candidates are verified as a tree ranked by a learned selector.   We train DASH on Qwen3.8-27B, distilling the target's own greedy continuations: 
    
[^185]: Darwin-27B：一个通过领域专用后训练实现科学推理与研究工作流的模型

    Darwin-27B: A Model with Domain-Specific Post-Training for Scientific Reasoning and Research Workflows

    [https://arxiv.org/abs/2612.38231](https://arxiv.org/abs/2612.38231)

    Darwin-27B 是一个通过继续预训练和监督微调从 Qwen3.8-27B 适配而来的 27B 参数闭源模型，专为科学推理与研究工作流设计，在多项科学基准上取得优异成绩，并与 AIPOCH 开放科学工作台配合使用。

    

    Darwin-27B 是一个闭源的 27B 参数模型，通过继续预训练（CPT）和监督微调（SFT）从 Qwen3.8-27B 适配而来。它面向科学知识、复杂推理和问题解决。我们提出将其与现有的 AIPOCH 开放科学工作台配合使用，以实现任务组织、工具执行和证据管理。内部 AIPOCH 评估材料报告该模型在 GPQA Diamond、SciCode、CritPt v2、HLE-Diamond 和 MMMU-Pro 上的得分分别为 97.2%、81.4%、63.4%、51.1% 和 96.0%。同一材料报告其在 Terminal-Bench-Science 0.1、AA-AnalystAgent 和 VIALS-AA 上的得分分别为 18.2%、63.4% 和 41.9%。底层评估记录未公开。在可对比的基准上，源材料中 Darwin-27B 的得分高于 Qwen3.8-27B。与所列前沿模型的比较则因基准不同而结果各异。我们提出对执行记录进行组织。

    arXiv:2612.38231v1 Announce Type: new  Abstract: Darwin-27B is a closed-source, 27B-parameter model adapted from Qwen3.8-27B through continued pretraining (CPT) and supervised fine-tuning (SFT). It targets scientific knowledge, complex reasoning, and problem solving. We propose pairing it with the existing AIPOCH Open-Science workbench for task organization, tool execution, and evidence management. Internal AIPOCH evaluation materials report scores of 97.2%, 81.4%, 63.4%, 51.1%, and 96.0% on GPQA Diamond, SciCode, CritPt v2, HLE-Diamond, and MMMU-Pro, respectively. The same materials report scores of 18.2%, 63.4%, and 41.9% on Terminal-Bench-Science 0.1, AA-AnalystAgent, and VIALS-AA, respectively. The underlying evaluation records are not publicly available. The source materials list higher scores for Darwin-27B than for Qwen3.8-27B on benchmarks where scores for both are available. Comparisons with the listed frontier models vary by benchmark. We propose organizing execution records 
    
[^186]: 门控与高秩增量学习

    Gated and Higher-Rank Delta Learning

    [https://arxiv.org/abs/2612.38228](https://arxiv.org/abs/2612.38228)

    本文从统一的加权岭回归目标推导出门控与高秩两种增量学习扩展（GDL、DDL-2 及其结合 GDL-2），给出更新的下降条件与算子谱分析，并在 LAMBADA、BABILong、MQAR、StateBench 等基准上展现出优于标准增量学习的性能。

    

    深度增量学习（Deep Delta Learning, DDL）在每个子层校正一个键值预测，并在与键正交的方向上保持残差状态不变。我们从一个统一的加权岭回归目标中推导出两个扩展。在门控增量学习（Gated Delta Learning, GDL）中，岭惩罚以 $\gamma_l=1-\eta_l\lambda_l$ 缩放整个传入状态；DDL-2 则以秩至多为 $r$ 的更新联合校正最近 $r$ 个预测；GDL-2 将这两种扩展结合在一起。针对所得更新，我们推导了下降条件以及齐次算子的谱。在固定预训练预算下，当学习到的窗口权重初始偏向当前键时，GDL-2 取得了最低的 LAMBADA 困惑度；将这些权重等值初始化，则在带干扰项的 BABILong QA1–QA5 上获得最高平均准确率；秩为 1 的 GDL 在 MQAR 和 StateBench 上表现领先。训练后的模型依赖于携带极少能量的方向。在四个窗口检查点上……（原文在此截断）

    arXiv:2612.38228v1 Announce Type: cross  Abstract: Deep Delta Learning (DDL) corrects one key-value prediction per sublayer, leaving the residual state unchanged in directions orthogonal to the key. We derive two extensions from a common weighted ridge regression objective. In Gated Delta Learning (GDL), a ridge penalty scales the entire incoming state by $\gamma_l=1-\eta_l\lambda_l$. DDL-2 jointly corrects the $r$ most recent predictions with an update of rank at most $r$. GDL-2 combines both extensions. For the resulting update, we derive a descent condition and the spectrum of the homogeneous operator. At a fixed pretraining budget, GDL-2 achieves the lowest LAMBADA perplexity when its learned window weights initially favor the current key. Initializing those weights equally gives the highest mean accuracy on BABILong QA1-QA5 with distractors. Rank-1 GDL leads on MQAR and StateBench. The trained models rely on directions that carry little energy. Across four windowed checkpoints, th
    
[^187]: 自采样猜测-验证-精化方法：跨GPU世代的面向长上下文稀疏注意力的快速精确Top-K选择

    Self-Sampling Guess-Verify-Refine: Fast and Exact Top-K Selection for Long-Context Sparse Attention across GPU Generations

    [https://arxiv.org/abs/2612.38217](https://arxiv.org/abs/2612.38217)

    该论文提出自采样猜测-验证-精化方法，通过一次遍历实现长上下文稀疏注意力中精确Top-K选择的无状态快速计算，在跨世代GPU上相比传统基数选择实现约5-6倍几何平均加速。

    

    在长上下文稀疏注意力中，基数选择需要对每个得分行进行反复扫描。时间性猜测-验证-精化通过利用解码步骤之间的相关性来加速精确Top-K选择。我们提出了自采样GVR，这是一种适用于预填充和解码两个阶段的无状态推广方法。在流式路径上，来自扇区对齐的当前行采样的两个秩值用于指导候选准入，并将256个直方图桶集中在秩K附近。仅需一次遍历即可完成候选的计数与暂存。在验证至少有K个得分合格且所有候选均已暂存后（若任一验证失败则触发恢复机制），GVR对跨越桶进行精确精化。在B200上，2,372个非分割流式用例中有2,342个（98.74%）在首次遍历中即告成功；在候选与桶固定的情况下，采样的上锚点将跨越桶的中位数占用从94个得分降至11个。在9,746个FP32 DeepSeek-V3.2/V4用例中，与同一GPU上的基数选择相比，GVR在H100 SXM、H200、H20-3e等GPU上实现了4.98-6.10倍的几何平均加速。

    arXiv:2612.38217v1 Announce Type: cross  Abstract: In long-context sparse attention, radix selection scans each score row repeatedly. Temporal Guess-Verify-Refine (GVR) accelerates exact top-K selection by exploiting correlations between decoding steps. We present self-sampling GVR, a stateless generalization for both prefill and decode. On the streaming path, two ranks from a sector-aligned current-row sample guide candidate admission and concentrate 256 histogram bins near rank K. One pass counts and stages candidates. After verifying that at least K scores qualify and all are staged, with recovery if either fails, GVR refines the crossing bin exactly. On B200, 2,342 of 2,372 nonsplit streaming cases (98.74%) succeeded on the first pass; with candidates and bins fixed, the sampled upper anchor cut median crossing-bin occupancy from 94 scores to 11. Across 9,746 FP32 DeepSeek-V3.2/V4 cases, GVR achieved 4.98-6.10x geometric-mean speedups over same-GPU radix on H100 SXM, H200, H20-3e, 
    
[^188]: 分片LLM推理中验证者遗漏之处与必须容忍之处

    What Verifiers Miss and What They Must Tolerate in Sharded LLM Inference

    [https://arxiv.org/abs/2612.38215](https://arxiv.org/abs/2612.38215)

    本文揭示了分片LLM推理验证中的两大盲点：低维线性投影验证会留下可被恶意提供者精确利用的盲子空间（即使事后采样坐标，稀疏更改仍能在260个提示中的232-258个上逃过检测并损害输出），而全激活比较虽能消除盲区，却必须容忍诚实设备间的数值差异，作者为此推导了一阶误差界。

    

    在流水线分片的大语言模型推理中，验证者可以重放不可信提供者的计算段，但即使是诚实的设备也很少产生完全相同的激活值，因此验证者必须容忍数值差异。我们识别了提供者可以隐藏有害更改的两个位置：验证者未测量的部分，以及它必须容忍的部分。首先，通过低维线性投影进行的验证会留下一个盲子空间，在该子空间中的任何变化对比较投影的规则都是不可见的。知道被测量方向的提供者可以精确地利用这种盲区。我们证明，即使坐标仅在提供者提交其输出之后才被采样，稀疏更改也能逃过检查，并在Qwen3-8B模型的260个提示中的232-258个上对输出造成损害。其次，比较完整激活值可以消除盲子空间，但仍必须容纳诚实设备之间的数值差异。我们推导了一个一阶界限来解释……（摘要原文在此处截断）

    arXiv:2612.38215v1 Announce Type: cross  Abstract: In pipeline-sharded LLM inference, a verifier can replay an untrusted provider's segment, but even honest devices rarely produce identical activations, so the verifier must tolerate numerical differences. We identify two places where a provider can hide a harmful change: what the verifier does not measure and what it must tolerate. First, verification through low-dimensional linear projections leaves a blind subspace in which changes are invisible to any rule that compares the projections. A provider that knows the measured directions can exploit this blindness exactly. We show that even when coordinates are sampled only after the provider commits its output, sparse changes evade the check and harm the output on 232-258 of 260 prompts on Qwen3-8B. Second, comparing the full activation eliminates the blind subspace but must still accommodate numerical differences between honest devices. We derive a first-order bound that explains how co
    
[^189]: 面向视觉语言游戏代理的自学式策略改进

    Self-Taught Policy Improvement for Vision-Language Game Agents

    [https://arxiv.org/abs/2612.38204](https://arxiv.org/abs/2612.38204)

    该论文提出一种自学式策略改进框架，以推理标记而非动作标记作为视觉语言模型游戏后训练的对齐目标，无需人工标注专家轨迹即可让模型学会从原始像素玩游戏。

    

    视觉语言模型在视觉问答任务上已取得了优异表现，但它们在直接从原始像素出发玩游戏方面却效果不佳。这一差距源于一个根本性的不匹配：视觉语言模型的预训练以基于图像的问答为核心，而游戏玩法需要目标导向的动作生成，这远远超出了预训练分布的范围。与原始动作生成相比，对视觉场景进行游戏内推理在结构上更接近图像问答。基于这一洞察，我们提出了一种自学式策略改进框架，该框架使用推理标记（而非动作标记）作为视觉语言模型在游戏中后训练的主要对齐目标，且无需人工标注的专家轨迹。具体而言，我们首先通过在提示中注入特权环境状态信息来展开初始策略，从而生成高质量的、基于状态的推理轨迹，然后将这些轨迹蒸馏回模型中……

    arXiv:2612.38204v1 Announce Type: new  Abstract: Vision-language models (VLMs) have achieved strong performance on visual question answering (QA), yet they are ineffective at playing games directly from raw pixels. This gap stems from a fundamental mismatch: VLM pretraining is centered on image-grounded QA, whereas game playing requires goal-directed action generation, which is far outside the pretraining distribution. Compared with raw action generation, in-game reasoning about the visual scene is structurally closer to image QA. Based on this insight, we propose a self-taught policy improvement framework that uses reasoning tokens, rather than action tokens, as the primary alignment target for VLM post-training in games, \rev{without requiring human-annotated expert trajectories}. Concretely, we first generate high-quality, state-grounded traces by rolling out the initial policy with privileged environment state information injected into the prompt, then distill these traces back int
    
[^190]: 拜占庭攻击下面向6G边缘智能的博弈论联邦聚合

    Game-Theoretic Federated Aggregation for 6G Edge Intelligence Under Byzantine Attacks

    [https://arxiv.org/abs/2612.38202](https://arxiv.org/abs/2612.38202)

    该论文将6G联邦学习中防御者的聚合规则选择与拜占庭攻击者的投毒策略选择建模为有限零和博弈，通过线性规划求解均衡混合策略，实验证明均衡防御在异构数据场景下比固定的Krum和Multi-Krum聚合规则获得更高的最终验证准确率。

    

    本文研究了6G边缘智能联邦学习中的拜占庭模型投毒攻击问题，其中参与节点的可信度可能各不相同。固定的聚合规则会给攻击者提供一个可预测的目标，而固定的攻击则可以被量身定制的聚合规则所反制。我们将这种交互建模为一个有限零和博弈：防御者可以在Krum族聚合规则之间进行随机化，攻击者则可以在各种投毒机制之间随机化。我们通过联邦学习模拟来估计博弈的收益，利用线性规划计算均衡策略，并在序列回放中评估这些策略的逐轮使用效果。在异构客户端数据上的实验表明，均衡防御在所有测试设置中的最终验证准确率均高于Krum，并在大多数设置中优于迭代Multi-Krum，其中每个固定基线均是在其最具破坏性的测试攻击下进行评估的。

    arXiv:2612.38202v1 Announce Type: new  Abstract: In this paper, we study Byzantine model-poisoning attacks in federated learning for 6G edge intelligence, where participating nodes may differ in trustworthiness. A fixed aggregation rule gives the attacker a predictable target, while a fixed attack can be countered by a tailored aggregation rule. We model this interaction as a finite zero-sum game. The defender can randomize among Krum-family aggregation rules, and the attacker can randomize among poisoning mechanisms. We estimate the game's payoffs through federated learning simulations, compute equilibrium strategies by linear programming, and evaluate their round-by-round use in sequential replay. Experiments with heterogeneous client data show that the equilibrium defense achieves higher terminal validation accuracy than Krum across all tested settings and than iterative Multi-Krum in most settings, with each fixed baseline evaluated against its most damaging tested attack. The adva
    
[^191]: 面向不规则多元时间序列的因果零样本状态估计

    Causal Zero-Shot State Estimation for Irregular Multivariate Time Series

    [https://arxiv.org/abs/2612.38200](https://arxiv.org/abs/2612.38200)

    该论文提出将因果状态估计作为显式中间任务，构建了一个在合成动力系统数据上预训练一次的注意力机制因果估计器，可对不规则采样的多元时间序列进行零样本的实时状态估计。

    

    工业传感器网络很少产生同步且规则采样的数据。各通道以不同的速率、基于事件或带有延迟地报告数据，因此在任意时刻只有部分传感器拥有最新读数。然而，大多数预测模型期望在规则网格上获得完全观测的输入。将读数映射到规则网格上需要做出会改变下游模型所见内容的选择，而插值则会读取之后才到达的数值，因此无法用于在线场景。我们提出将因果状态估计作为一个显式的中间任务：在每个事件时刻，仅利用截至该时刻可用的读数来估计每个通道的当前值。我们的框架是一个因果估计器，它根据数值对每个读数进行嵌入，总结每个通道的近期读数，并通过注意力机制让各通道之间交换信息。该模型在由受控和自主动力系统构成的合成语料库上仅预训练一次，即可零样本地应用于真实系统。

    arXiv:2612.38200v1 Announce Type: new  Abstract: Industrial sensor networks rarely produce synchronized, regularly sampled data. Channels report at different rates, on events or with delays, so at any moment only some sensors hold a current reading. Most forecasting models, however, expect a fully observed input on a regular grid. Mapping the readings onto a grid requires choices that change what a downstream model sees, and interpolation reads values that arrive later, which rules it out online. We propose to treat causal state estimation as an explicit intermediate task: at every event time, estimate the current value of every channel from the readings available up to that time only. Our framework is a causal estimator that embeds each reading by its value, summarizes each channel's recent readings and lets the channels exchange information through attention. Pre-trained once on a synthetic corpus of controlled and autonomous dynamical systems, it is applied to real systems without f
    
[^192]: 基于凸包搜索的鲁棒联邦牛顿方法

    Robust Federated Newton Methods via Convex Hull Search

    [https://arxiv.org/abs/2612.38183](https://arxiv.org/abs/2612.38183)

    该论文提出基于凸包搜索的两种联邦学习算法CHS和MCHS，将带凸包约束的分布式牛顿问题转化为权重优化问题，兼具快速收敛性和对异常设备的鲁棒性。

    

    在现代大规模数据分析中，联邦学习在提升可扩展性、效率和隐私保护方面发挥着关键作用。异质性和鲁棒性是影响联邦学习算法准确性与可靠性的关键因素。在本工作中，我们首先引入了凸包搜索方法。凸包搜索的核心技术洞察在于，我们可以将带有凸包约束的分布式牛顿（或最小二乘）问题重新表述为一个权重优化问题。然后，在凸包搜索的指导下，我们提出了两种联邦学习算法：CHS（凸包搜索）和MCHS（中位数凸包搜索）。所提出的算法具有两个主要优点：快速收敛以及对联邦系统中异常设备的鲁棒性。在理论方面，我们建立了相应的收敛速度和用于统计推断的渐近正态性。大量数值实验表明了所提算法的优越性……

    arXiv:2612.38183v1 Announce Type: cross  Abstract: In modern massive data analysis, federated learning plays a critical role in enhancing scalability, efficiency and privacy protection. Heterogeneity and robustness are key aspects related to the accuracy and reliability of a federated learning algorithm. In this work, we first introduce the convex hull search method. The core technical insight in convex hull search is that we can reformulate the distributed Newton (or least-squares) problem with a convex hull constraint as a weight optimization problem. Then, guided by convex hull search, we propose two federated learning algorithms: CHS (Convex Hull Search) and MCHS (Median Convex Hull Search). The proposed algorithms have two main advantages: fast convergence and robustness to abnormal devices in a federated system. On the theoretical side, the corresponding convergence rate and asymptotic normality for inference are established. Extensive numerical experiments have shown the superio
    
[^193]: 带阻塞约束的随机赌臂凸优化

    Stochastic Bandit Convex Optimization with Blocking Constraints

    [https://arxiv.org/abs/2612.38178](https://arxiv.org/abs/2612.38178)

    该论文研究了带阻塞约束的随机赌臂凸优化问题，证明了最优基准可限制在全局极小点附近半径为 $2p\varepsilon$ 的球内，并据此提出了一种先学习低损失点、再用下置信界探索其邻域可行循环的算法，在满足阻塞约束的前提下有效控制遗憾。

    

    我们研究了带阻塞约束的随机赌臂凸优化问题。在选择一个动作后，与其距离在 $\varepsilon$ 以内的所有动作在接下来的 $p-1$ 轮中都不可用，其中 $p$ 为阻塞周期。由于反复选择某个极小化点通常是不可行的，我们将遗憾相对于一个离线基准来度量，该基准定义为 $p$ 个动作构成的可行循环上平均损失的下确界。我们证明，损失函数与动作集的凸性使得对该基准的搜索可以限制在全局极小点周围半径为 $2p\varepsilon$ 的球内。这一结论启发我们设计并分析了一种算法：该算法首先学习一个低损失点，然后利用下置信界（LCB）在其邻域内探索可行的循环。通过对重复查询进行分组并控制循环之间的转移，我们的算法在满足阻塞约束的同时，将所有探索与转移的开销都计入其中。

    arXiv:2612.38178v1 Announce Type: cross  Abstract: We study stochastic bandit convex optimization with blocking constraints. After an action is selected, all actions within distance $\varepsilon$ become unavailable for the next $p-1$ rounds, where $p$ is the blocking period. Since repeatedly selecting a minimizer is, in general, infeasible, we measure regret against an offline benchmark defined by the infimum average loss over feasible cycles of $p$ actions. We show that the convexity of the loss function and the action set allows the search for this benchmark to be restricted to a ball of radius $2p\varepsilon$ around a global minimizer. This motivates the design and analysis of an algorithm that first learns a point with low loss and then uses lower confidence bounds (LCBs) to explore feasible cycles in its neighborhood. By grouping repeated queries and controlling transitions between cycles, our algorithm respects the blocking constraints and accounts for all exploration and transit
    
[^194]: PAIR：一个隐私保护型智能体创意推荐系统

    PAIR: A Private Agentic Ideation Recommender

    [https://arxiv.org/abs/2612.38177](https://arxiv.org/abs/2612.38177)

    PAIR是一个完全运行在本地工作站上的隐私保护型智能体创意推荐系统，通过本地大语言模型生成、评审与修订候选研究想法，并借助脱敏泄露门控和本地成对锦标赛机制，在确保未发表创新想法不外泄的前提下推荐下一步研究方向。

    

    研究者在完成一项研究之后，面临着关于后续研究方向的诸多抉择。其中，下一个研究问题的选择在将一篇论文转化为新的学术贡献的过程中起着重要作用。然而，尽管如今的托管式大语言模型（LLM）能够轻松提出此类研究方向，但在不暴露未发表的中间想法的前提下推导出这些方向，仍然给研究团队带来挑战。为应对这一挑战，我们提出了PAIR——一个隐私保护型智能体创意推荐系统，它将承载创新性的中间想法保留在单一本地工作站上。我们讨论了从单个提示词到PAIR的演进步骤，并描述了其有限状态设计：本地语言模型负责生成、评审、修订并落地候选想法；一个泄露门控仅允许将脱敏后的抽象版本送入可选的脱敏咨询环节；本地成对锦标赛机制则负责选出最终推荐。在59篇论文上，由三个LLM评审员进行的盲测成对评估……（原文摘要在此处截断）

    arXiv:2612.38177v1 Announce Type: cross  Abstract: Researchers face numerous choices as to which direction to pursue once a study is completed. Among these, the choice of the next research question plays an important role in turning a paper into a new contribution. However, while hosted large language models (LLMs) nowadays readily propose such directions, deriving them without exposing unpublished intermediate ideas still poses challenges to research groups. Addressing this challenge, we present PAIR, a Private Agentic Ideation Recommender that keeps novelty-bearing intermediate ideas on a single local workstation. We discuss the steps from a single prompt to PAIR and describe its finite-state design, in which local language models generate, critique, revise and ground candidate ideas, a leakage gate admits only their masked abstractions to an optional masked consultation and a local pairwise tournament selects the recommendation. Blind pairwise evaluations by three LLM judges on 59 p
    
[^195]: 通过信息投影实现多样性保持的可验证奖励强化学习

    Diversity-Preserving RLVR via Information Projection

    [https://arxiv.org/abs/2612.38168](https://arxiv.org/abs/2612.38168)

    提出基于信息投影的β-Bregman策略优化（βBPO）方法，在提高推理准确性的同时避免RLVR过度锐化输出分布，从而保留基础模型的回答多样性。

    

    以组相对策略优化（GRPO）为代表的可验证奖励强化学习（RLVR）被广泛用于现代生成模型的后训练。尽管GRPO能提高推理准确性，但它也可能过度锐化模型输出分布，抑制其他正确的回答并降低解的多样性。我们通过信息投影来缓解这一问题，寻找在目标期望奖励下最能保持基础模型回答多样性的策略，其中与基础策略的散度作为多样性损失的代理指标。为此，我们提出了β-Bregman策略优化（βBPO），这是一族基于表示的策略更新方法，源自β-Bregman散度下的信息投影动力学。在表格模型中，我们刻画了由此产生的投影流，并证明该投影流在每个达到的奖励水平上都最小化与基础策略的相应散度。

    arXiv:2612.38168v1 Announce Type: cross  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR), exemplified by Group Relative Policy Optimization (GRPO), is widely used for post-training of modern generative models. Although GRPO improves reasoning accuracy, it can also over-sharpen model output distributions, suppressing alternative correct responses and reducing solution diversity. We mitigate this issue through information projection, seeking the policy that best preserves the response diversity of the base model at a target expected reward. Divergence from the base policy serves as a proxy for diversity loss. To this end, we propose $\beta$-Bregman Policy Optimization ($\beta$BPO), a family of representation-based policy updates derived from information-projection dynamics under $\beta$-Bregman divergences. In a tabular model, we characterize the resulting projection flow and prove that it minimizes the corresponding divergence from the base policy at every attained rewar
    
[^196]: 从轨迹衍生监督中学习智能体式视觉语言游戏代理

    Learning Agentic Vision-Language Game Agents from Trajectory-Derived Supervision

    [https://arxiv.org/abs/2612.38157](https://arxiv.org/abs/2612.38157)

    该论文提出一种从轨迹到过程的监督框架，将游戏轨迹组织为以计划为条件的片段，从中学习具备“计划-执行-验证”能力的视觉语言游戏代理，从而比传统仅依赖动作标签的监督微调更充分地利用轨迹中蕴含的过程结构信息。

    

    视觉语言游戏代理通常以监督微调（SFT）的方式，从游戏演示中训练以预测下一步动作。虽然这种方式对学习短时程行为有效，但这种训练视角未能充分利用轨迹中已有的过程结构，包括计划如何在多个步骤间持续存在、动作如何在计划之下执行，以及执行结果如何指示何时需要制定新计划。游戏轨迹蕴含着比单纯动作标签更丰富的监督信息。当被组织成以计划为条件的片段时，这些轨迹自然地规定了代理应如何形成计划、在该计划下随时间执行动作，并追踪执行是否仍与计划保持一致。在本文中，我们提出了一个从轨迹到过程的监督框架，用于从游戏轨迹中学习“计划-执行-验证”式的视觉语言游戏代理。与传统的“先思维链后动作”训练不同——在那种训练中计划主要作为中间……

    arXiv:2612.38157v1 Announce Type: cross  Abstract: Vision-language game agents are typically trained to predict the next action from gameplay demonstrations in a supervised fine-tuning (SFT) manner. While effective for learning short-horizon behavior, this training view underuses the process structure already present in trajectories, including how plans persist across multiple steps, how actions are carried out under a plan, and how execution outcomes signal when a new plan is needed. Gameplay trajectories contain richer supervision than action labels alone. When organized into plan-conditioned segments, they naturally specify how an agent should form a plan, act under that plan over time, and track whether execution is still aligned with it. In this paper, we propose a trajectory-to-process supervision framework for learning plan-act-verify vision-language game agents from gameplay trajectories. Unlike conventional CoT-before-action training, where plans mainly serve as intermediate p
    
[^197]: 使用PSD密度拟合学习高斯混合模型

    Learning Gaussian Mixture Models using PSD Density Fitting

    [https://arxiv.org/abs/2612.38154](https://arxiv.org/abs/2612.38154)

    该论文提出一种基于PSD密度拟合的算法，在无分离性假设下从样本中学习高斯混合模型的密度评估器，运行时间仅为 d^{poly(1/λ_min)log(1/ε)}，避免了以往算法对维度的指数依赖或对分量数的双指数依赖。

    

    我们研究了密度评估以及从 $d$ 维空间中由 $k$ 个高斯分量组成的混合模型中学习采样的问题，其中均值和协方差均未知，且不对底层混合分量做任何分离性假设。我们给出一种算法，可以从由真实高斯混合模型抽取的独立同分布样本中学习一个密度评估器，该模型的最小分量为 $\lambda_{\min}$，在总变差距离下达到精度 $\varepsilon$，其运行时间为 d^{poly(1/λ_min) log(1/ε)}。先前不对分量做强假设（如球形协方差）的密度估计算法，要么对维度 $d$ 呈指数依赖，要么对分量数量 $k$ 呈双指数依赖（即使在常数精度下也是如此）。我们的方法结合了两个要素：首先，我们证明，给定一个包含 $k$ 个元素、能够粗略估计真实……

    arXiv:2612.38154v1 Announce Type: new  Abstract: We study the problems of density evaluation and learning to sample from a mixture of $k$ Gaussian components in $d$ dimensions with unknown means and covariances, without any separation assumptions on the underlying mixture components. We give an algorithm that learns a density evaluator from i.i.d. samples drawn from the true Gaussian mixture model (GMM) with minimum weight $\lambda_{\min}$ within accuracy $\varepsilon$ in total variation distance using \[ d^{\mathrm{poly}(1/\lambda_{\min})\log(1/\varepsilon)} \] runtime. Prior density estimation algorithms, that do not make strong assumptions on the components (like spherical covariances), have either exponential dependence on $d$ or have doubly exponential dependence on the number of components $k$ (even for constant accuracy).   Our approach combines two ingredients: First, we show that, given a list of Gaussian distributions that contains $k$ elements that coarsely estimate the true
    
[^198]: 在线模仿学习中噪声的代价

    The Price of Noise in Online Imitation Learning

    [https://arxiv.org/abs/2612.38141](https://arxiv.org/abs/2612.38141)

    该论文刻画了在线模仿学习中专家答案以概率 η 被腐蚀时的最优样本复杂度，证明所需轮次数为 log|Π|/ε 乘以噪声代价因子 (1−η+η min(κ,H/ε))/(1−η)²，且单一算法在期望和高概率下均可达到该界。

    

    专家即使会犯错，也可以通过示范来进行教学。在在线模仿学习中，学习者尝试执行任务，并就其所到达的每一种情境向专家询问应当怎么做。我们让每个回答以概率 η 来自一个已知的腐蚀分布，并研究学习者需要多少轮次才能匹配干净专家的轨迹。已知的理论保证随时间跨度 H 以 H² 的规模增长，或随候选策略数量 |Π| 增长。这种代价究竟来自频繁的错误，还是来自漫长的任务？在常数因子范围内，对于平方 Hellinger 误差 ε，最优的轮次数为 log|Π|/ε 乘以噪声代价因子 (1−η+η min(κ,H/ε))/(1−η)²，其中 κ 限制了噪声执行某动作比候选策略更频繁的程度。单一算法在期望意义和高概率下均能达到这一轮次数。无论是错误率还是时间跨度，都不是决定这一代价的关键因素。

    arXiv:2612.38141v1 Announce Type: cross  Abstract: An expert can teach by example even if it makes mistakes. In online imitation learning, the learner attempts the task and asks the expert what to do in every situation it reaches. We let each answer come from a known corruption distribution with probability $\eta$ and ask how many episodes the learner needs to match the trajectories of the clean expert. Known guarantees grow with $H^2$ for the horizon $H$ or with the number $|\Pi|$ of candidate policies. Does the cost come from frequent mistakes or from long tasks? Up to constant factors, the optimal number of episodes for a squared Hellinger error $\varepsilon$ is $\log|\Pi|/\varepsilon$ times the price of noise $(1-\eta+\eta\min(\kappa,H/\varepsilon))/(1-\eta)^2$, where $\kappa$ bounds how much more often the noise plays an action than the candidates do. A single algorithm attains this number, in expectation and with high probability. Neither the error rate nor the horizon sets the p
    
[^199]: ResetGuard：在设备端流式视觉-语言导航中按需提前准备上下文重置

    ResetGuard: Preparing Context Resets Ahead of Demand in On-Device Streaming Vision-Language Navigation

    [https://arxiv.org/abs/2612.38133](https://arxiv.org/abs/2612.38133)

    ResetGuard 通过按观测标识复用视觉特征并提前在隔离键值状态中准备上下文重置，在保证输出与完全重算完全一致的前提下，将设备端流式视觉-语言导航的 32 步重置延迟从 2.1 秒降至 0.51 秒。

    

    流式视觉-语言导航策略即使能满足其平均决策时间预算，每当需要重建有界上下文时仍可能出现卡顿。ResetGuard 的 Exact（精确）生命周期通过观测标识复用视觉特征，无需重新训练。其 Early（提前）生命周期则在隔离的未来键值状态中预先准备确定性的重置前缀。准备工作在活动工作线程上的 transformer 块之间恢复执行，只有与重置请求相匹配的完整计划才会被激活。在两个官方 StreamVLN 检查点以及 32 步和 64 步重置的测试中，两种生命周期在常见输入上生成的动作和 token 均与完全重算的结果完全一致。在 Jetson AGX Orin 上，基准检查点的 32 步重置往返时间从 2.1 秒降至 0.51 秒。八次决策周期在部署 ROS 边界处缩短了 21.1%，在基准请求边界处缩短了 28.7%。在 800 毫秒决策周期下，主要的 88 集闭环研究记录了设计加权成功率的提升（摘要在此处截断）。

    arXiv:2612.38133v1 Announce Type: cross  Abstract: A streaming vision-language navigation policy can meet its average decision budget yet stall whenever it reconstructs bounded context. ResetGuard's Exact lifecycle reuses visual features by observation identity without retraining. Its Early lifecycle prepares the deterministic reset prefix in isolated future key-value state. Preparation resumes between transformer blocks on the live worker, and only a complete plan matching the reset request activates. Across two official StreamVLN checkpoints and 32- and 64-step resets, both match the actions and generated tokens of full recomputation on common inputs. On a Jetson AGX Orin, the benchmark checkpoint's 32-step reset round trip falls from 2.1 s to 0.51 s. The eight-decision cycle shortens by 21.1% at the deployment ROS boundary and 28.7% at the benchmark request boundary. At an 800 ms decision period, the primary 88-episode closed-loop study records a rise in design-weighted success from
    
[^200]: 基于零知识证明的工具使用智能体可验证披露必要性

    Verifiable Disclosure Necessity for Tool-Using Agents via Zero-Knowledge Proofs

    [https://arxiv.org/abs/2612.38128](https://arxiv.org/abs/2612.38128)

    该论文提出 NeedProof 系统，让使用工具的 LLM 智能体通过零知识证明，在不泄露其专有工作流的前提下向用户证明每一次私有数据披露都是必要的（即请求无法再被缩减）。

    

    arXiv:2612.38128v1 公告类型：cross。摘要：大语言模型（LLM）智能体决定用户的哪些私有属性流向哪个工具以及用于何种目的。当智能体由于推理错误、幻觉出的依赖关系或恶意的工具元数据而过度请求时，用户无法验证该披露是否确有必要，而直接检查又会暴露提供商的专有工作流。我们提出了 NeedProof，它使披露必要性可以被证明，同时不泄露工作流本身。智能体只需一次性注册其工作流图的承诺。在每次披露之前，它以零知识方式证明：已披露的属性无法到达声明的目标、所请求的属性集合使目标可达，且移除任何一个所请求的属性都会使目标重新不可达。因此，本可进一步缩减的请求将不存在有效的证明。该保证在相对已注册工作流图的恶意证明者威胁模型下依然成立。NeedProof 结合了类型化的 AND/OR 激活机制与……（原文摘要此处截断）

    arXiv:2612.38128v1 Announce Type: cross  Abstract: Large language model (LLM) agents decide which of a user's private attributes flow to which tool and for what purpose. When an agent over-requests because of reasoning errors, hallucinated dependencies, or adversarial tool metadata, the user cannot verify that the disclosure was necessary, and a direct check would expose the provider's proprietary workflow. We present NeedProof, which makes disclosure necessity provable without revealing the workflow. The agent registers a commitment to its workflow graph once. Before a disclosure, it proves in zero knowledge that the attributes already disclosed cannot reach the declared goal, that the requested set makes the goal reachable, and that removing any requested attribute makes it unreachable again. A request that could be shrunk therefore has no valid proof. The guarantee holds against a malicious prover relative to the registered graph. NeedProof combines typed AND/OR activation with a fi
    
[^201]: SMT引导的垂直联邦学习中针对数据投毒的低秩防御

    SMT-Guided Low-Rank Defense Against Data Poisoning in Vertical Federated Learning

    [https://arxiv.org/abs/2612.38117](https://arxiv.org/abs/2612.38117)

    提出SMT-LRGuard算法，利用良性嵌入低秩先验并将投毒行选择建模为有界布尔搜索问题（由SMT求解器求解），在垂直联邦学习训练过程中检测并修复被投毒的客户端嵌入，以防御后门数据投毒攻击。

    

    垂直联邦学习（VFL）使持有共同样本但不相交特征集的组织能够在不暴露原始特征的情况下联合训练模型。这种特征划分协议也带来了独特的攻击面：恶意客户端可以在保持干净测试准确率的同时对其上传的嵌入进行投毒，从而在服务器模型中植入后门。我们提出了SMT-LRGuard，这是一种在VFL训练过程中检测并修复被投毒的客户端样本嵌入的算法。其前提是：一批良性嵌入具有较低的有效秩，而本文所考虑的攻击会产生稀疏的行离群值，且这些离群值含有位于良性子空间之外的分量。SMT-LRGuard将投毒行选择问题表述为一个有界布尔搜索问题，使用可满足性模理论（SMT）求解器求解，并通过带基数惩罚的残差奇异值尾部对每个候选进行评分，随后通过高斯扰动修复检测到的行（摘要原文在此处截断）。

    arXiv:2612.38117v1 Announce Type: cross  Abstract: Vertical federated learning (VFL) enables organi zations holding disjoint feature sets for common samples to train a joint model without exposing raw features. This feature partitioned protocol also creates a distinctive attack surface: a malicious client can poison its uploaded embeddings while preserving clean-test accuracy, implanting a backdoor in the server model. We propose SMT-LRGuard, an algorithm that detects and repairs poisoned client-sample embeddings during VFL training. Its premise is that a batch of benign embeddings has low effective rank, while the attacks considered here create sparse row outliers with components outside the benign subspace. SMT-LRGuard formulates poisoned-row selection as a bounded Boolean search problem solved with a Satisfiability Modulo Theory (SMT) solver, scores each candidate by a cardinality penalized residual singular-value tail, and repairs detected rows by Gaussian perturbation followed by 
    
[^202]: 鲁棒因果“预测-后优化”框架：在电商中连接短期与长期指标以实现成本感知的曝光分配

    Robust Causal Predict-Then-Optimize: Linking Short-Term and Long-Term Metrics in E-Commerce for Cost-Aware Impression Allocation

    [https://arxiv.org/abs/2612.38114](https://arxiv.org/abs/2612.38114)

    该论文提出RC-PTO框架，将短期使用量建模为连接曝光与GMV等长期价值的连续因果剂量，结合交叉拟合双重鲁棒估计与多选择背包线性规划，实现了电商中成本感知且对因果不确定性鲁棒的曝光分配。

    

    电商平台利用短期参与信号在会员权益与营销活动之间分配稀缺的曝光资源，但业务真正关心的是商品交易总额（GMV）和用户留存等长期结果。直接优化短期代理指标，或将长期指标的相关性预测直接代入优化器，都会导致预算的系统性错配。我们提出了鲁棒因果预测-后优化框架，该框架： 将短期使用量视为从曝光到使用再到长期价值这一因果链上的连续因果剂量，并使用交叉拟合的双重鲁棒估计器来估计细分人群层面的平均剂量-响应函数； 对剂量空间进行离散化，使得非凹、饱和甚至有害（引起疲劳）的响应能够进入多选择背包线性规划问题，其松弛形式对于随机流量分配策略是精确的； 通过……传播因果不确定性（摘要在此处被截断）

    arXiv:2612.38114v1 Announce Type: new  Abstract: E-commerce platforms allocate scarce impressions across member benefits and campaigns using short-term engagement signals, yet the business cares about long-term outcomes such as gross merchandise value (GMV) and retention. Optimizing the short-term proxy directly, or plugging correlational predictions of the long-term metric into an optimizer, systematically misallocates spend. We propose Robust Causal Predict-Then-Optimize (RC-PTO), a framework that (i) treats short-term usage as a continuous causal dose on a causal chain from impressions to usage to long-term value and estimates segment-level average dose-response functions with a cross-fitted doubly robust estimator; (ii) discretizes the dose space so that non-concave, saturating, and even harmful (fatiguing) responses enter a multiple-choice knapsack linear program whose relaxation is exact for randomized traffic-splitting policies; and (iii) propagates causal uncertainty through a 
    
[^203]: 机器学习动力学中的普适性与等价类

    Universality and Equivalence Classes in Machine Learning Dynamics

    [https://arxiv.org/abs/2612.38108](https://arxiv.org/abs/2612.38108)

    该论文通过分析非线性随机特征模型的有效动力学配分函数，建立了学习动力学中的对应态定律，区分了精确的对应态等价与渐近的临界普适性，并由此阐明了高斯等价定理的动力学起源。

    

    对应态定律与临界普适性是统计物理学中两种不同的组织原理，然而它们在学习动力学中的表现及相互作用在很大程度上仍未被探索。通过分析非线性随机特征模型的有效动力学配分函数，我们建立了一个动力学版本的对应态定律：具有相同无量纲控制参数的、微观上不同的学习系统遵循相同的约化动力学轨迹，从而阐明了高斯等价定理的动力学起源。对应态等价反映的是完整约化动力学的精确等价，而临界普适性则源于微观差异对临界点附近主导奇异行为的渐近无关性。借助重整化群式的分析，我们在双重下降转变附近展示了这种区别，其中随机……

    arXiv:2612.38108v1 Announce Type: cross  Abstract: The law of corresponding states and critical universality represent two distinct organizing principles in statistical physics, yet their manifestations and interplay in learning dynamics remain largely unexplored. By analyzing the effective dynamical partition function of nonlinear random feature models, we establish a dynamical law of corresponding states, where microscopically distinct learning systems with the same dimensionless control parameters follow identical reduced dynamical trajectories, thus elucidating the dynamical origin of the Gaussian equivalence theorem. Whereas corresponding-state equivalence reflects an exact equivalence of the full reduced dynamics, critical universality emerges from the asymptotic irrelevance of microscopic differences to the leading singular behavior near a critical point. Using a renormalization-group-style analysis, we demonstrate this distinction near the double-descent transition, where rando
    
[^204]: TASK：基于核函数的可扩展任务感知训练集选择方法

    TASK: Scalable Task-Aware Training Set Selection with Kernels

    [https://arxiv.org/abs/2612.38090](https://arxiv.org/abs/2612.38090)

    TASK是一个基于核相似度的可扩展训练数据选择框架，通过地标样本的低秩核近似实现线性时间复杂度，可处理超过一亿样本的候选池，并在提升稀有类别覆盖的同时将选择时间降低数个数量级。

    

    大规模数据集通常包含许多冗余或噪声样本，因此训练数据的选择变得十分重要。我们提出了基于核函数的任务感知选择框架，这是一个利用核相似度来选择训练样本的可扩展框架。TASK通过基于核函数的目标函数来学习选择权重，在整个候选样本池中平衡样本的代表性与多样性。为了提高可扩展性，TASK从一小组地标样本构建低秩核近似，在固定的地标样本预算下实现线性时间复杂度。学习到的权重用于指导训练子集的随机采样。在多种下游任务和数据模态上的实验表明，TASK在各种预算下的多数指标上始终排名前二，提高了对稀有和欠代表类别的覆盖率，并且可以扩展到超过10^8个样本的候选池，同时将选择时间减少了数个数量级。

    arXiv:2612.38090v1 Announce Type: new  Abstract: Large-scale datasets often contain many redundant or noisy samples, making training data selection important. We propose Task-aware Selection with Kernels (TASK), a scalable framework that selects training cases using kernel similarities. TASK learns selection weights through a kernel-based objective that balances sample representativeness and diversity across the candidate pool. To improve scalability, TASK builds a low-rank kernel approximation from a small set of landmark cases, yielding linear time complexity under a fixed landmark budget. The learned weights guide stochastic sampling of a training subset. Experiments across diverse downstream tasks and data modalities show that TASK consistently ranks in the top two on most metrics at various budgets, improves coverage of rare and underrepresented classes, and scales to candidate pools of more than $10^{8}$ samples while reducing selection time by orders of magnitude. The TASK Pytho
    
[^205]: PCA 在解读二元人类偏好方面的局限性

    The Limits of PCA for Interpreting Binary Human Preferences

    [https://arxiv.org/abs/2612.38089](https://arxiv.org/abs/2612.38089)

    该研究发现基于 PCA 的奖励模型表示差异分析虽能在一定程度上预测人类偏好因素，但主成分无法分离单个偏好因素、对胜负标签翻转不敏感，从而揭示了用 PCA 解读二元人类偏好的局限性。

    

    二元偏好标签只揭示了哪个回答获胜，却未说明原因。我们测试了将主成分分析（PCA）应用于两个奖励模型的表示差异，能否识别人类偏好因素（如清晰度或安全性）。在复现分解奖励模型（Decomposed Reward Models）时，我们发现对少量已标注回答对得到的顶部 PCA 主成分进行加权，可以提升在 Reasonable Preference Reversal 数据集上的预测效果，但翻转或随机化哪个回答获胜几乎不会改变主成分。在合成实验中，PCA 能够恢复由已知因素张成的子空间，但当各因素方差相近或彼此相关时，会将单个因素混合在一起。在真实偏好数据上，同一个主成分对大多数因素的预测效果最好。即使是结合多个主成分的监督式预测器，在因素标签彼此不一致时也会失效，而针对单一因素改写回答也会同时改变其他因素的预测。我们的结果表明，PCA 有助于预测……

    arXiv:2612.38089v1 Announce Type: cross  Abstract: Binary preference labels reveal which response won, but not why. We test whether applying principal component analysis (PCA) to representation differences of two reward models identifies human preference factors such as clarity or safety. Reproducing Decomposed Reward Models, we find that weighting top PCA components from a few labeled response pairs improves prediction on the Reasonable Preference Reversal dataset, but flipping or randomizing which response won barely changes the principal components. In a synthetic setting, PCA recovers the subspace spanned by known factors but mixes individual factors when they have similar variance or correlate. On real preference data, the same principal component best predicts most factors. Even supervised predictors combining multiple components fail when factor labels disagree, and single-factor response rewrites shift predictions for other factors, too. Our results show that PCA helps predict 
    
[^206]: 面向多目标对齐的自蒸馏方法

    Self-Distillation for Multi-Objective Alignment

    [https://arxiv.org/abs/2612.38087](https://arxiv.org/abs/2612.38087)

    提出一种基于分而治之的自蒸馏策略，通过让模型在目标特定指令条件下自我生成监督信号，来解决基础模型多目标对齐中平衡竞争性目标、减少负迁移的问题。

    

    基础模型（FM）对齐本质上是一个多目标优化问题，需要平衡相互竞争的目标，例如在抑制不良行为的同时满足合法请求。现有解决方案通常优化特定目标损失的加权组合，或调和冲突的梯度，但往往需要大量的超参数调整，且可能偏向某些子目标。我们指出了有效多目标对齐的一个核心需求：刻画每个对齐目标的理想后验分布，从而在提供更丰富监督信号的同时减少负迁移。受基础模型少样本学习能力可产生可引导的预测分布的启发，我们提出了一种分而治之的策略，从目标模型自身构建特定目标的监督信号。具体而言，模型以目标特定的指令为条件，从而生成自监督的教师信号……

    arXiv:2612.38087v1 Announce Type: cross  Abstract: Foundation model (FM) alignment is inherently a multi-objective optimization problem that requires balancing competing goals, such as suppressing undesirable behaviors while complying with legitimate requests. Existing solutions typically optimize weighted combinations of objective-specific losses or reconcile conflicting gradients, but often require extensive hyperparameter tuning and may favor certain sub-objectives. We identify a central need for effective multi-objective alignment: characterizing an ideal posterior distribution of each alignment objective that provides richer supervision while reducing negative transfer. Motivated by FMs' few-shot learning ability to produce steerable predictive distributions, we propose a divide and conquer strategy that constructs objective-specific supervision from the target model itself. Specifically, the model is conditioned on goal-specific instructions, which generates self-supervised teach
    
[^207]: RF-SENSE：遮挡环境下用于人员定位的无源射频感知

    RF-SENSE: Passive RF Sensing for Dismount Localization in Occluded Environments

    [https://arxiv.org/abs/2612.38082](https://arxiv.org/abs/2612.38082)

    该论文提出了一种因果多任务Transformer模型，融合三个无源射频接收器的频谱特征，在植被和建筑物等遮挡环境下同时实现人员运动状态推断与地面位置估计，在ESCAPE II多人员数据集上达到94.14%的平衡准确率。

    

    arXiv:2612.38082v1 公告类型：新 摘要：感知技术通过揭示任务关键型国防与安全行动中人员的位置和移动来支持态势感知。光电和红外传感器虽然能提供详细观测，但植被、建筑物和树冠会中断视觉跟踪。而由徒步人员（dismount）携带的发射信号提供了互补的射频（RF）感知机会。传统的到达时间差（TDoA）定位方法依赖于在多个无源接收器之间测量的延迟，然而多径效应、定时误差和模糊的相关峰值会降低其位置估计精度。我们提出了一种因果多任务Transformer，它结合来自三个无源射频接收器的观测数据，并捕捉其频谱特征中的时间依赖性。共享编码器支持两个任务：推断人员运动状态和直接估计地面平面位置。在ESCAPE II多人员数据集上的评估达到了94.14%的平衡准确率。

    arXiv:2612.38082v1 Announce Type: new  Abstract: Sensing supports situational awareness by revealing the location and movement of personnel in mission-critical defense and security operations. Electro-optical and infrared sensors provide detailed observations, but vegetation, structures, and canopies can interrupt visual tracking. Transmissions carried by dismounts offer a complementary radio-frequency (RF) sensing opportunity. Conventional time-difference-of-arrival (TDoA) localization uses delays measured across passive receivers, yet multipath, timing errors, and ambiguous correlation peaks can degrade its position estimates. We propose a causal multitask Transformer that combines observations from three passive RF receivers and captures temporal dependencies in their spectral features. A shared encoder supports two tasks: inferring dismount motion state and directly estimating ground-plane position. Evaluation on the ESCAPE II multiple-dismount data yields 94.14% balanced accuracy 
    
[^208]: 基于Koopman描述子刻画任务依赖的储备池性能

    Characterizing task-dependent reservoir performance with Koopman-based descriptors

    [https://arxiv.org/abs/2612.38073](https://arxiv.org/abs/2612.38073)

    本文提出基于Koopman理论的两个新描述子——角频率熵和保留秩——来量化储备池的任务相关动力学复杂性，并发现高性能储备池依赖于这两个描述子的特定任务相关组合。

    

    储备池计算需要足够丰富的动力学特性，但增加动力学复杂性并不一定会提升性能。因此，量化与任务相关的复杂性对于理解和比较不同的储备池至关重要。我们提出了两个互补的描述子，它们通过结合Nyström近似的核扩展动态模态分解推导得到：角频率熵 $H_{\omega}$，用于度量近似频谱中的频率多样性；以及保留秩 $r_{\mathrm{ret}}$，用于度量所解析的核特征空间的有效维度。我们通过对混合回声状态网络和光电振荡器储备池模型在Mackey-Glass、Lorenz、Rössler以及十阶非线性自回归移动平均（NARMA10）任务上进行数值参数扫描，研究了这些描述子与性能之间的关系。我们发现高性能的储备池表现出特征性的、依赖于任务的描述子组合模式。

    arXiv:2612.38073v1 Announce Type: new  Abstract: Reservoir computing requires sufficiently rich dynamics, but increasing dynamical complexity does not necessarily improve performance. Quantifying task-relevant complexity is therefore important for understanding and comparing different reservoirs. We propose two complementary descriptors derived using kernel extended dynamic mode decomposition with a Nystr\"om approximation: angular-frequency entropy $H_{\omega}$, measuring frequency diversity in the approximate spectrum, and retained rank $r_{\mathrm{ret}}$, measuring the effective dimension of the resolved kernel feature space. We investigate their relationships with performance through numerical parameter sweeps of a mixed echo state network and an optoelectronic oscillator reservoir model on Mackey--Glass, Lorenz, R\"ossler, and tenth-order nonlinear autoregressive moving-average (NARMA10) tasks. We find that high-performing reservoirs exhibit characteristic, task-dependent combinat
    
[^209]: 通过反编译理解Transformer训练动态

    Understanding Transformer Training Dynamics via Decompilation

    [https://arxiv.org/abs/2612.38070](https://arxiv.org/abs/2612.38070)

    该论文提出将Transformer反编译为可执行的稀疏类RASP程序以追踪训练动态，发现所学电路在数据干预、不同架构和模型规模下保持保守，数据干预主要改变电路被使用的时间和强度。

    

    训练数据干预（例如添加新数据集或改变数据配比）通常通过损失曲线来评判，损失曲线显示模型改进的快慢，但无法揭示模型内部发生了什么变化。跨训练运行、架构和模型规模比较电路（circuits）非常困难，因为模型的不同部分可以执行相同的计算。在这项工作中，我们将Transformer反编译为可执行程序，以跟踪和比较训练过程中学到的机制。我们将模型剪枝为稀疏的类RASP电路，并将注意力头与一个简单Python函数库进行匹配，这些函数指定了每个注意力头所关注的位置。在形式语言预训练、合成与自然语言数据混合以及五种模型规模（70M-1.4B参数）的实验中，我们发现所研究的电路在注意力头置换和小的程序重写范围内保持不变。数据干预主要改变的是这些机制在何时以及以何种强度被使用（摘要原文在此处截断）。

    arXiv:2612.38070v1 Announce Type: cross  Abstract: Training data interventions, such as adding new datasets or changing data mixtures, are typically judged by loss curves, which show how quickly a model improves but not what changes inside the model. Comparing circuits across training runs, architectures, and model sizes is difficult because different parts of the models can perform the same computation. In this work, we decompile transformers into executable programs to track and compare learned mechanisms across training. We prune models into sparse RASP-like circuits and match their attention heads to a library of simple Python functions that specify the positions where each head attends. Across formal-language pre-pretraining, synthetic and natural-language data mixing, and five model sizes (70M-1.4B parameters), we find that the circuits we study are conserved up to attention head permutations and small program rewrites. Data interventions primarily change when and how strongly th
    
[^210]: 超越更新边界：临床时间序列模型中的解释可复现性

    Beyond the Update Boundary: Explanation Reproducibility in Clinical Time-Series Models

    [https://arxiv.org/abs/2612.38057](https://arxiv.org/abs/2612.38057)

    该研究发现，临床时间序列模型更新时，即使模型性能（AUROC）几乎不变，生理编码器的积分梯度归因一致性也会随学习率单调下降（冻结时ρ降至0.68-0.74，微调时降至0.42-0.53），表明声明的更新边界并不保证模型解释的可复现性。

    

    摘要：监管机构要求开发者提前声明临床模型将如何更新；在更新之后，解释应当随着数据的变化而变化，而不是随随机种子而变化。对于一个双流ICU模型（LSTM处理每小时生理数据，MLP处理治疗背景信息），在经过审计的MIMIC-IV队列的三个时期上进行更新，其中生理编码器被冻结（即声明的更新边界）或进行微调，我们测量了同一次更新中不同随机种子之间积分梯度归因的一致性。生理部分的种子间一致性随学习率单调下降：在四个学习率中最小值时Spearman ρ = 0.95-0.97，而在最大学习率下降至0.68-0.74（冻结）和0.42-0.53（微调），即使固定训练长度也是如此；与此同时，最终时期的AUROC变化不超过0.02。在最大学习率下，有5-27%的患者，其一个种子下的最重要生理通道落在另一种子的前三名之外。与源模型的一致性也随之下降；将其与……

    arXiv:2612.38057v1 Announce Type: cross  Abstract: Regulators ask developers to declare in advance how clinical models will be updated; after an update, explanations should change where the data changed, not with the random seed. For a two-stream ICU model (LSTM over hourly physiology, MLP over treatment context) updated over three eras of an audited MIMIC-IV cohort, with its physiological encoder frozen (a declared update boundary) or fine-tuned, we measure agreement of Integrated-Gradients attributions between seeds of the same update. Physiological seed agreement falls monotonically with the learning rate, from Spearman $\rho$ = 0.95-0.97 at the smallest of four rates to 0.68-0.74 (frozen) and 0.42-0.53 (fine-tuned) at the largest, also at a fixed training length, while final-era AUROC varies by at most 0.02. At the largest rate, one seed's top physiological channel lies outside another's top three for 5-27% of patients. Agreement with the source model also falls; comparing it with 
    
[^211]: 浅层Kolmogorov-Arnold网络的唯一性：稀疏节点、少量输入与精确重构

    Uniqueness of shallow Kolmogorov-Arnold networks: sparse nodes, few inputs, and exact reconstruction

    [https://arxiv.org/abs/2612.38050](https://arxiv.org/abs/2612.38050)

    该论文建立了浅层Kolmogorov-Arnold网络的唯一性理论：在非退化条件下，稀疏节点和少量输入（如两节点三输入）情形的内外层函数可由 $F$ 在规范意义下唯一确定，并可通过特征值问题、闭式公式与一维积分从精确数据中精确重构网络。

    

    具有 $m$ 个隐藏节点的浅层 Kolmogorov-Arnold 网络（KAN）计算 $F(x)=\sum_{q=1}^m \Phi_q(\sum_{p=1}^n \phi_{q,p}(x_p))$。只有当 $F$ 能将其内外层函数唯一确定（直至自然的规范变换/gauge）时，这些函数才能被解读为一条定律。当 $n\ge 2m$ 时，在两个非退化条件下该唯一性成立，且 $2m$ 是紧的（对早期工作的修订；本文给出证明）。新结果：（1）在非退化条件下，仅凭一对输入块即可得到稀疏节点（每个节点仅依赖少数输入）情形的唯一性。（2）对于两个节点、三个输入的情形，在非退化条件下：若某个外层函数不是指数多项式，或两者均为指数函数加非零线性项且网络避开某个显式函数族（计算机辅助证明），则唯一性成立（证明见补充材料）。同时给出了精确的反例，表明外层函数条件与函数族条件都是必要的。（3）在（1）的假设下，对于精确数据，通过特征值问题、闭式公式和一维积分，可从 $F(x^0)$ 出发将网络重构至规范变换之内。

    arXiv:2612.38050v1 Announce Type: new  Abstract: A shallow Kolmogorov-Arnold network (KAN) with $m$ hidden nodes computes $F(x)=\sum_{q=1}^m \Phi_q(\sum_{p=1}^n \phi_{q,p}(x_p))$. Its functions can be read as a law only if $F$ fixes them up to the natural gauge. For $n\ge 2m$ this holds under two non-degeneracy conditions, and $2m$ is sharp (earlier work, revised; proved here). New results: (1) Under non-degeneracy conditions, uniqueness for sparse nodes (few inputs each) from one pair of input blocks. (2) Two nodes, three inputs, under non-degeneracy conditions: uniqueness (proofs: Supplement) if one outer function is not an exponential polynomial, or if both are exponential plus a nonzero linear term and the network avoids an explicit family (computer-assisted). Exact witnesses: outer-function and family conditions are needed. (3) With the hypotheses of (1), on exact data, an eigenvalue problem, closed formulas and one-dimensional integrals return the network up to gauge from $F(x^0)
    
[^212]: AveViM：用于铀矿精矿分析中分布外检测的多视图虚拟Logit匹配方法

    AveViM: Multi-View Virtual Logit Matching for Out-of-Distribution Detection in Uranium Ore Concentrate Analysis

    [https://arxiv.org/abs/2612.38049](https://arxiv.org/abs/2612.38049)

    该论文提出AveViM——一种跨多个SEM放大倍数聚合虚拟logit的多视图扩展方法，将虚拟Logit匹配（ViM）用于铀矿精矿加工历史识别模型的分布外检测，并在核材料专用基准上全面超越先前的k-NN密度估计方法。

    

    深度学习分类器能够以高准确率从扫描电子显微镜（SEM）图像中识别铀矿精矿的加工历史，但在核法证学中，只有当模型能够识别样本超出其经验范围时，高置信度的预测才有意义，而核材料典型的形态学变化使得这种分布外（OOD）检测尤为困难。我们将虚拟Logit匹配（ViM）应用于训练用于识别五种 U₃O₈ 沉淀路径的模型，该方法结合了类别特定的logit信息与特征空间相对于分布内数据主子空间的偏差。在涵盖近、中、远OOD偏移的核材料专用基准上的评估显示，ViM在所有数据集组上均优于先前的k-NN密度估计方法。我们还提出了AveViM，一种多视图扩展方法，它在SEM的多个放大倍数下聚合虚拟logit信息。

    arXiv:2612.38049v1 Announce Type: new  Abstract: Deep learning classifiers can identify the processing history of uranium ore concentrates from scanning electron microscopy (SEM) images with high accuracy, but in nuclear forensics a confident prediction is only useful if the model can recognize when a sample falls outside its experience, and morphological shifts typical of nuclear materials make this detection especially difficult. We apply Virtual-logit Matching (ViM), which combines class-specific logit information with feature-space deviations from the principal subspace of in-distribution data, to models trained to identify five $\mathrm{U}_{3}\mathrm{O}_{8}$ precipitation routes. Evaluated on nuclear materials specific benchmarks spanning near-, moderate, and far-OOD shifts, ViM outperforms the prior k-NN density estimation approach across all dataset groups. We also introduce AveViM, a multi-view extension that aggregates virtual logits across multiple SEM magnifications of the s
    
[^213]: 小型语言模型作为自主运维智能体

    Small Language Models as Autonomous Operational Agents

    [https://arxiv.org/abs/2612.38017](https://arxiv.org/abs/2612.38017)

    研究表明，通过约10万份领域文档的继续预训练与基于GRPO的可验证奖励强化学习，8B小型语言模型能够胜任生产环境事件响应流水线中的自主规划者角色，而不再局限于执行者。

    

    小型语言模型通常被置于智能体系统中扮演执行者的角色：它们调用工具、遵循操作流程，并将任何困难任务推给前沿大模型。我们探讨一个8B模型是否能够反其道而行，在一个生产环境的事件响应流水线中承担“规划者”角色，且该领域在公开预训练语料中完全缺失。我们的方法首先在约10万份内部领域文档上进行继续预训练，随后通过GRPO实施基于可验证奖励的强化学习（RLVR），并使用以参考答案为依据的评判器；在此之前，一项诊断分析确立了该模型缺陷所需的是奖励机制而非进一步的模仿学习：在337份事件报告上的分析表明，领域适配后模型的缺陷与其需要推断的程度相关，而非与其已知知识相关，其不足之处体现为精确性的失败而非方向性的失败。该模型在9400条专家轨迹上完成训练，并作为一个真实工作流中的规划者，在160起配对事件上进行了评估。

    arXiv:2612.38017v1 Announce Type: new  Abstract: Small language models are usually cast as executors inside agentic systems: they call tools, follow procedures, and defer anything hard to a frontier model. We ask whether an 8B model can instead hold the \emph{planning} role in a production incident-response pipeline, for a domain absent from public pretraining corpora. Our method combines continued pretraining over roughly 100{,}000 internal domain documents with Reinforcement Learning with Verifiable Rewards (RLVR) via GRPO against a reference-grounded judge, preceded by a diagnostic establishing that reward, rather than further imitation, is the instrument the model's deficit calls for: across 337 incident reports the domain-adapted model's deficit tracks how much it must infer rather than what it knows, and its shortfalls are failures of precision rather than direction. Trained on 9{,}400 expert trajectories and evaluated as the planner in a live workflow over 160 paired incidents, 
    
[^214]: 可证明安全的策略优化：无需测试时屏蔽的贪婪策略部署形式化安全保证

    Provably Safe Policy Optimisation: Formal Safety Guarantees for Greedy Policy Deployment without Test-Time Shielding

    [https://arxiv.org/abs/2612.38014](https://arxiv.org/abs/2612.38014)

    该论文提出PSPO框架，通过仅在训练期间使用屏蔽并将其内化到策略参数中，首次为学习到的策略在贪婪部署时提供了无需测试时屏蔽的形式化安全保证。

    

    在安全关键任务中，强化学习（RL）智能体必须在测试时实现奖励最大化与安全性之间的权衡。拉格朗日方法和约束策略优化方法旨在解决这一问题，但无法提供安全部署的形式化保证。屏蔽方法在探索和部署阶段覆盖策略提出的不安全动作，从而提供可证明的安全保证。然而，学习到的策略本身可能是不安全的，因此测试时的屏蔽是必不可少的，但这会带来额外的延迟成本。我们提出了可证明安全的策略优化（PSPO），这是一个能够在贪婪策略部署时无需测试时屏蔽、即可为学习到的策略提供形式化安全保证的框架。该方法仅在训练期间使用屏蔽，以保证安全探索和安全的策略更新。PSPO的核心思想是将屏蔽内化到策略参数中，从而提供安全证……（原文摘要在此处截断）

    arXiv:2612.38014v1 Announce Type: cross  Abstract: In safety-critical tasks, reinforcement learning (RL) agents must achieve a trade-off between reward maximisation and safety at test time. Lagrangian and constrained policy optimisation approaches are aimed at solving this problem but do not provide a formal guarantee of safe deployment. Shielding methods override the policy's unsafe action proposals at exploration and deployment and provide a provable safety guarantee. The learned policy itself may be unsafe, so shielding is essential at test time and incurs the cost of extra latency. We introduce Provably Safe Policy Optimisation (PSPO), a framework that provides a formal guarantee that the learned policy is safe at greedy deployment without test-time shielding. The method uses a shield only during training in order to guarantee safe exploration and safe policy updates. The core idea of PSPO is to internalise the shield in the policy parameters, which in turn provides a safety certif
    
[^215]: 共享表示的张量几何：信息、可实现性与学习

    Tensor Geometry of Shared Representations: Information, Realizability, and Learning

    [https://arxiv.org/abs/2612.37997](https://arxiv.org/abs/2612.37997)

    本文从张量几何角度量化了任务共享同一表示时的精度代价：当允许的加权输出模式与行列乘积表格的指数满足 (max{α-1,0})²+ω²<1 时，最小平均平方误差趋于预测零误差的一半（仅解一个任务即可达到），而在边界及以上时则可实现精确预测。

    

    当多个任务必须使用同一个表示时，它们会损失多少精度？我们通过比较最优联合预测与每个任务单独可达到的效果来衡量这一代价。考虑两个由 d 个独立标准正态变量构成的列表：一个任务要求给出两个列表之间所有乘积构成的表格，另一个任务要求给出该表格的转置。单独来看，每个任务只需每行一个因子、每列一个因子；但合并在一起时，二者必须就单元格的排列方式达成一致，同时各自又拟合自己的系数。我们允许每个任务添加至多 d^(α+o(1)) 个加权输出模式，以及至多 d^(ω+o(1)) 个由行乘积与列乘积构成的表格。若 (max{α-1,0})²+ω²<1，则最小平均平方误差趋于预测为零时误差的一半，而仅求解其中一个任务并忽略另一个就已能达到该极限；在边界上或边界之上，在这些指数范围内则可以做到精确预测。这两个结果对实系数和整数系数均成立。

    arXiv:2612.37997v1 Announce Type: new  Abstract: How much accuracy do tasks lose when they must use the same representation? We measure this cost by comparing the best joint prediction with what each task can achieve on its own. Consider two lists of $d$ independent standard normal variables. One task asks for the table of all products between the lists and the other for its transpose. Either task alone needs one factor per row and one per column. Together they must agree on how to arrange the cells, but each fits its own coefficients. We allow each task to add up to $d^{\alpha+o(1)}$ weighted output patterns and $d^{\omega+o(1)}$ tables of row and column products. If $(\max\{\alpha-1,0\})^2+\omega^2<1$, the smallest average squared error approaches half the error of predicting zero. Solving one task and ignoring the other already achieves this limit. On or above the boundary, exact prediction is possible within these exponents. Both results hold for real coefficients and for integer c
    
[^216]: 基于相空间重构与CNN递归学习的热声不稳定前兆零样本预测

    Zero-shot prediction of thermoacoustic instability precursors via phase-space reconstruction and CNN-based recurrence learning

    [https://arxiv.org/abs/2612.37994](https://arxiv.org/abs/2612.37994)

    该研究提出了两种基于相空间重构的热声不稳定前兆预测框架——以聚类异常检测作为数据驱动基线，并利用降阶模型合成的766个递归矩阵训练CNN——实现了无需针对新系统重新训练或校准的零样本跨装置不稳定预测。

    

    热声不稳定对燃烧系统的可靠运行构成重大挑战，然而许多现有的预测方法依赖于针对特定系统的训练数据，因此在应用于新构型时需要重新训练或校准。在此，我们提出了两种不稳定预测框架，二者均基于标量压力测量的相空间重构，并在两个不同的实验装置上进行了评估：一个是燃烧氢-甲烷混合燃料、表现出孤立不稳定事件的环形燃烧室，以及一个表现出快速复现不稳定事件的小型甲烷-空气燃烧室。基于聚类的异常检测框架作为数据驱动的基线方法，直接从实验数据计算系统吸引子的概率图谱。此外，一个在由降阶模型生成的766个带标签递归矩阵组成的合成数据上训练的卷积神经网络……（摘要原文在此处截断）

    arXiv:2612.37994v1 Announce Type: cross  Abstract: Thermoacoustic instability poses a major challenge to the reliable operation of combustion systems, yet many existing prediction approaches rely on system-specific training data and therefore require retraining or calibration when applied to new configurations. Here, we present two frameworks for instability prediction, both based on phase-space reconstruction of scalar pressure measurements, and evaluate them on two distinct experimental setups: an annular combustor fueled with a hydrogen-methane blend exhibiting isolated instability episodes, and a small-scale methane-air combustor exhibiting rapidly recurring instability events. A cluster-based anomaly detection framework serves as a data-driven baseline by computing a probabilistic atlas of the system attractor directly from experimental data. A convolutional neural network trained on synthetic data consisting of 766 labeled recurrence matrices generated from a reduced-order model 
    
[^217]: StrandXAI：基因组学中的基序定位、间距泛化与链稳健性研究

    StrandXAI: Motif Localization, Spacing Generalization, and Strand Robustness in Genomics

    [https://arxiv.org/abs/2612.37993](https://arxiv.org/abs/2612.37993)

    本文提出StrandXAI框架，系统评估了基因组深度学习模型中基序定位、间距泛化与反向互补稳健性，发现扩大卷积感受野可将对错误间距的拒绝率从19.0%大幅提升至89.0%，但主流归因解释方法（如模拟突变和积分梯度）无法可靠地反映模型的这种特征关系学习能力。

    

    基于归因的解释方法被广泛应用于识别基因组深度学习模型中的相关序列特征。然而，准确的基序定位并不一定能反映模型学习基因组特征之间关系的能力。在这项工作中，我们提出了 StrandXAI，这是一项针对基因组模型中基序定位、间距泛化以及反向互补稳健性的系统性实证研究。在12个匹配的实验配置中，在相同的训练预算下，通过膨胀卷积将感受野从25 bp扩大到71 bp，可使模型对错误间距的拒绝率从19.0%提升至89.0%。尽管存在如此显著的差异，计算机模拟突变在小感受野模型的阳性样本评估中仍有85.1%的情况能识别出两个基序，而采用均匀基线的积分梯度方法在12项定位比较中有11项更偏向该小感受野模型。针对预训练DNA编码器的实验进一步（摘要原文在此处截断）

    arXiv:2612.37993v1 Announce Type: cross  Abstract: Attribution-based explanation methods are widely used to identify relevant sequence features in genomic deep learning models. However, accurate motif localization does not necessarily reflect a model's ability to learn relationships between genomic features. In this work, we present StrandXAI, a systematic empirical investigation of motif localization, spacing generalization, and reverse-complement robustness in genomic models. Across 12 matched experimental configurations, increasing the convolutional receptive field from 25 to 71 bp through dilation improves incorrect-spacing rejection from 19.0% to 89.0% under identical training budgets. Despite this substantial difference, in silico mutagenesis identifies both motifs in 85.1% of positive-example evaluations of the smaller-field model, while uniform-baseline Integrated Gradients favors this model in 11 of 12 localization comparisons. Experiments with pretrained DNA encoders further 
    
[^218]: 学习何时停止：面向工业主动学习的带冷启动退出的收敛预测器级联

    Learning When to Stop: A Convergence-Predictor Cascade with Cold-Start Exits for Industrial Active Learning

    [https://arxiv.org/abs/2612.37991](https://arxiv.org/abs/2612.37991)

    该论文提出由逐迭代收敛预测器、生存式证据累积器和平台期兜底组成的三阶段级联，可在包括第0次迭代的任意时刻提前停止主动学习标注会话，在不增加误停风险的前提下将每会话人工标注量预期减少66%。

    

    工业文本分类模型集群通过主动学习循环构建与维护：该循环持续请求人工标注，直到某个停止规则判定模型已收敛。目前部署的规则——一种基于窗口的熵稳定性规则——须经过若干次标注迭代后才能触发，因此即使模型从一开始就处于稳定状态，每个会话仍需支付固定的标注成本。我们用一种学习得到的逐迭代收敛预测器来替代该规则：该预测器利用事后伪标签在离线记录的会话日志上训练，并与生存分析式的证据累积器和平台期兜底机制相结合。由此构成的三阶段级联可在任意迭代处停止，包括第0次迭代，且是严格附加式的：在部署中，它只会让会话比现有规则更早停止，绝不会更晚。在351个记录会话上的回顾性评估表明，该级联在保持误停风险和……（原文在此处截断）的同时，将每个会话的人工标注工作量预期降低了66%。

    arXiv:2612.37991v1 Announce Type: cross  Abstract: Industrial text-classification fleets are built and maintained through an active-learning loop that solicits human labels until a stopping rule declares the model converged. The deployed rule, a windowed entropy-stability rule, cannot fire until several labeling iterations have elapsed, so every session pays a fixed labeling cost even when the model is stable from the outset. We replace this rule with a learned per-iteration convergence predictor, trained offline on logged sessions with hindsight pseudo-labels, combined with a survival-style evidence accumulator and a plateau fallback. The resulting three-stage cascade can stop at any iteration, including iteration 0, and is strictly additive: in deployment it can only stop a session earlier than the existing rule, never later. Evaluated retrospectively on 351 logged sessions, the cascade cuts per-session human labeling effort by an expected 66% while keeping both false-stop risk and d
    
[^219]: 用于蛋白质骨架生成模型的高阶李群求解器

    Higher-order Lie group solvers for protein backbone generative models

    [https://arxiv.org/abs/2612.37989](https://arxiv.org/abs/2612.37989)

    本文针对蛋白质骨架流匹配生成模型研究了多种高阶李群ODE求解器（包括 Runge-Kutta-Munthe-Kaas 方法、其两种新的指数变体以及李群 Adams-Bashforth 方法），并证明这些求解器能以更少的网络评估次数达到与完全收敛样本一致的分布质量，从而有效加速生成过程。

    

    蛋白质骨架流匹配模型的样本是通过在李群上沿常微分方程（ODE）的解路径反复评估一个大型神经网络而获得的。在欧几里得空间中的扩散模型和流匹配模型中，高阶求解器被广泛用于减少网络评估次数。受此启发，我们针对预训练的骨架模型研究了高阶李群求解器，即 Runge-Kutta-Munthe-Kaas 方法、该方法的两种新指数形式变体，以及李群 Adams-Bashforth 方法。我们在五个预训练模型上测量了这些求解器的逐样本收敛性。然而，高阶求解器只有在实际中也能以更少的函数评估次数达到收敛样本的分布时才有实用价值，我们使用 FrameSig-MMD 对此进行了衡量。我们研究了各求解器在按训练得到的 ODE 上以及在旋转推理退火下的表现，这种推理时的旋转退火修改是当前此类模型达到有竞争力的可设计性所必需的。

    arXiv:2612.37989v1 Announce Type: new  Abstract: Samples from flow matching models of protein backbones are obtained by evaluating a large network repeatedly along the solution of an ODE on a Lie group. In Euclidean diffusion and flow matching models, higher-order solvers are widely used to reduce the number of network evaluations. Motivated by this, we study higher-order Lie group solvers for pretrained backbone models, namely Runge-Kutta-Munthe-Kaas methods, two new exponential versions of them, and Lie group Adams-Bashforth methods. We measure the per-sample convergence of these solvers on five pretrained models. A higher-order solver is however only useful in practice if it also reaches the distribution of converged samples with fewer function evaluations, which we measure with FrameSig-MMD. We study each solver on the ODE as trained and under inference annealing of the rotations, the inference-time modification which these models currently need to reach a competitive designability
    
[^220]: 基于深度学习的环形燃烧室热声不稳定性连续预警时间预测

    Deep learning for continuous lead-time prediction of thermoacoustic instabilities in an annular combustor

    [https://arxiv.org/abs/2612.37983](https://arxiv.org/abs/2612.37983)

    该论文提出将环形燃烧室热声不稳定性的预测转化为从原始多传感器压力信号直接估计剩余发生时间的连续回归问题，仅用合成降阶模型数据训练的Transformer和LSTM模型即可在实验数据上实现零样本预警时间预测。

    

    本文提出了一种深度学习方法，将热声不稳定性（TAI）的发生预测视为一个基于原始压力信号的连续预警时间回归问题。不同于检测不稳定性或在固定未来时刻预测其发生，所提出的框架直接从多传感器压力数据的短时间窗口估计距离发生的剩余时间。模型在由环形燃烧室随机降阶模型生成的合成轨迹上训练，并使用三个压力传感器通道在实验斜坡数据上进行零样本评估。在相同协议下考虑了两种序列模型：Transformer和长短期记忆（LSTM）网络。训练和评估均在发生前的最后2秒内进行。对13个实验斜坡的定量评估表明，仅在合成环形降阶轨迹上训练的深度序列模型保持了预测能力

    arXiv:2612.37983v1 Announce Type: cross  Abstract: This paper introduces a deep-learning approach for forecasting thermoacoustic instability (TAI) onset as a continuous lead-time regression problem from raw pressure signals. Rather than detecting instability or predicting its occurrence at a fixed future horizon, the proposed framework estimates the remaining time-to-onset directly from short windows of multi-sensor pressure data. The models are trained on synthetic trajectories generated by a stochastic reduced-order model of an annular combustor and are evaluated zero-shot on experimental ramp data using three pressure sensor channels. Two sequence models are considered under the same protocol: a transformer and a long short-term memory (LSTM) network. Training and evaluation are performed on the final 2 s before onset. Quantitative evaluation on 13 experimental ramps shows that deep sequential models trained exclusively on synthetic annular reduced-order trajectories retain predicti
    
[^221]: 先预训练后校准：增强机会约束情境优化中的最优性-可行性权衡

    Pretrain-Then-Calibrate: Enhancing Optimality-Feasibility Tradeoff in Chance-Constrained Contextual Optimization

    [https://arxiv.org/abs/2612.37981](https://arxiv.org/abs/2612.37981)

    提出“先预训练后校准”框架，显著改善了机会约束情境优化中最优性与可行性之间的权衡。

    

    情境优化，或称决策聚焦学习，旨在为下游决策任务学习基于上下文的决策规则。除了要像传统监督学习那样保持统计效率外，该问题还涉及与优化可解性以及数据-优化整合有效性之间微妙的相互作用。本文研究机会约束的情境优化，其中决策规则除了满足最优性准则外，还需满足以高概率强制执行的风险准则。将机会约束方法与已有情境优化流程相结合的自然尝试，往往需要以高昂的最优性代价来换取充分的可行性保证。这促使我们提出一个“先预训练后校准”框架，以显著增强最优性-可行性权衡。具体而言，我们的框架将任何启发式决策……

    arXiv:2612.37981v1 Announce Type: cross  Abstract: Contextual optimization, or decision-focused learning, aims to learn context-based decision rules for downstream decision-making tasks. In addition to maintaining statistical efficiency like in conventional supervised learning, this problem entails delicate interplays with optimization tractability and the effectiveness of data-optimization integration. In this paper, we consider \emph{chance-constrained} contextual optimization where, in addition to an optimality criterion, the decision rule also satisfies a high-probability-enforced risk criterion. Natural attempts to integrate chance-constraint methods with established contextual optimization pipelines suffer from a high price of optimality in exchange for an adequate feasibility guarantee. This motivates us to propose a \emph{pretrain-then-calibrate} framework to significantly enhance the optimality-feasibility tradeoff. Specifically, our framework translates any heuristic decision
    
[^222]: 自主信息物理系统中的云端DNN推理调度

    Scheduling Cloud DNN Inference in Autonomous CPS

    [https://arxiv.org/abs/2612.37979](https://arxiv.org/abs/2612.37979)

    提出一种自主信息物理系统中的云端DNN推理调度新方法，利用本地控制器已发出的控制响应来评估感知变化的相关性，从而在限制轨迹偏差的同时降低云端推理频率。

    

    云端机器人技术中的一个基本问题是：在机器人继续本地控制自身运动的同时，应何时请求远程感知。一次请求会消耗通信与计算资源，且其结果描述的是机器人的较早状态。我们研究了自主信息物理系统，其中车载深度神经网络（DNN）处理每一个观测数据，而云端DNN则为选定的观测提供第二次估计。目标是在限制对参考轨迹偏差的同时，降低云端推理的频率。现有的机器人卸载方法根据预测质量与成本来选择预测源或分配通信预算。在我们的设定中，当调度器决定是否为后续命令请求修正时，本地控制器已经发出了一条命令。我们利用这一控制响应来评估感知变化的相关性。

    arXiv:2612.37979v1 Announce Type: cross  Abstract: A fundamental problem in cloud robotics is to determine when a robot should request remote perception while continuing to control its motion locally. A request consumes communication and computing resources, and its result describes an earlier state of the robot. We study autonomous cyber-physical systems in which an onboard deep neural network (DNN) processes every observation and a cloud DNN provides a second estimate for selected observations. The objective is to reduce the frequency of cloud inference while limiting deviations from a reference trajectory. Existing approaches to robot offloading select a prediction source or allocate a communication budget according to prediction quality and cost. In our formulation, the local controller has already issued a command when the scheduler decides whether to request a correction for subsequent commands. We use this control response to assess the relevance of a change in perception. The p
    
[^223]: 扩散模型的无分布正则性界

    Distribution-Free Regularity Bounds for Diffusion Models

    [https://arxiv.org/abs/2612.37978](https://arxiv.org/abs/2612.37978)

    本文刻画了扩散模型最优去噪预测器在复空间中的解析延拓半径与噪声尺度之间的精确权衡关系，确定了解析延拓失败的最坏情况概率的指数衰减率与多项式前因子，并证明最优欧氏空间解析半径按 σ(log d)/√d 随维数缩放。

    

    高斯平滑使得扩散模型中的最优噪声预测器对任意目标分布都是无穷可微的。然而，含噪观测的微小变化可能将后验质量在数据空间中相距很远的区域之间转移。我们研究这种竞争如何影响预测器的正则性以及扩散采样器的局部离散化误差。通过分析高斯似然在复扰动下的抵消方式，我们刻画了空间解析半径与噪声尺度之间的尖锐权衡。在固定维数下，我们考虑解析延拓在给定复邻域上失败的最坏情况概率，精确确定了其指数衰减率，并在常数因子范围内确定了其多项式前因子。在固定置信度和噪声水平 σ 下，最优欧氏空间半径随维数 d 的标度为 σ(log d)/√d，相比之下为 σ/√d（原文摘要在此处截断）。

    arXiv:2612.37978v1 Announce Type: cross  Abstract: Gaussian smoothing makes the optimal noise predictor in diffusion models infinitely differentiable for any target distribution. Yet small changes in the noisy observation can shift posterior mass between widely separated regions of data space. We study how this competition affects the regularity of the predictor and the local discretization error of diffusion samplers. By analyzing how Gaussian likelihoods cancel under complex perturbations, we characterize the sharp trade-off between the radii of analyticity in space and noise scale. In fixed dimension, we consider the worst-case probability that analytic extension fails on a prescribed complex neighborhood. We determine its exponential decay rate exactly and its polynomial prefactor up to constant factors. At fixed confidence and noise level $\sigma$, the optimal Euclidean spatial radius scales as $\sigma(\log d)/\sqrt{d}$ with dimension $d$, compared with $\sigma/\sqrt{d}$ for the n
    
[^224]: 源对齐还是信号强度？方向估计中辅助信息的价值

    Source Alignment or Signal Strength? The Value of Side Information in Direction Estimation

    [https://arxiv.org/abs/2612.37971](https://arxiv.org/abs/2612.37971)

    该论文证明归一化 James-Stein 规则无需任何辅助信息即可在每个信号强度下达到已知长度时的极小极大遗憾速率，并且当均值垂直于源方向的分量平方长度可被渐近估计时，仅知道与源方向的夹角在局部上至少与知道长度同样有价值，可消除至少九分之八的主导性局部极小极大遗憾。

    

    学习者需要从一个带噪声的观测和一个精度未知的源方向来估计某个均值向量的方向。哪种辅助信息更有帮助：知道均值的长度，还是知道它与源方向之间的夹角？本文以估计方向与真实方向之间的期望余弦值作为评分标准，并以同时给定这两个数字的学习者所能保证的最佳得分为基准。极小极大遗憾定义为相对于该基准的最小最坏落差。在各向同性高斯噪声下，一个归一化的 James-Stein 规则不使用这两个数字中的任何一个，却能在任意信号强度下都达到已知长度情形下的极小极大遗憾速率。然而相同的速率可能掩盖巨大的局部增益。为比较同一均值附近的增益，本文考虑均值垂直于源方向的分量：当该分量的平方长度能够以趋于零的相对误差被估计时，在局部意义上，知道夹角至少与知道长度同样有价值；仅知道夹角就能消除至少九分之八的主导性局部极小极大遗憾。

    arXiv:2612.37971v1 Announce Type: cross  Abstract: A learner estimates a mean vector's direction from a noisy observation and a source direction of unknown accuracy. Which helps more, knowing the mean's length or its angle to the source? We score estimates by their expected cosine with the true direction. Our benchmark is the best score a learner given both numbers can guarantee. Minimax regret is the smallest worst-case shortfall from this benchmark. Under isotropic Gaussian noise, a normalized James-Stein rule uses neither number yet matches the minimax regret rate for known length at every signal strength. Equal rates can hide large local gains. To compare the gains near the same mean, consider its component perpendicular to the source. When the squared length of this component can be estimated with vanishing relative error, knowing the angle is at least as valuable locally as knowing the length. The angle alone removes at least eight ninths of the leading local minimax regret incur
    
[^225]: 面向行星探测的深度强化学习：在下降至泰坦（土卫六）过程中部署物联网网络

    Deep Reinforcement Learning for Planetary Exploration: Deploying IoT Networks During Descent to Titan

    [https://arxiv.org/abs/2612.37969](https://arxiv.org/abs/2612.37969)

    本文提出利用深度强化学习控制无动力栅格翼探测器在下降至泰坦过程中实时完成转向与释放决策，从探测器上部署物联网传感器网络，从而实现对海岸线等大范围区域的同步原位监测。

    

    泰坦浓厚的大气层和基于甲烷的水文循环使其作为土星最大的卫星成为重要的探测目标，然而浓厚的雾霾会遮蔽其表面，直到下降的最后几公里才可见，这使得预先的部署规划无法进行。传统任务仅限于单点或顺序探测，无法实现研究空间分布、时变过程所需的同步大范围原位覆盖。为解决这一问题，我们提出从下降的探测器中投掷由小型传感器节点和网关组成的物联网网状网络，以同时监测大范围区域，包括海岸线等优先地点。这种部署需要实时做出相互耦合的顺序转向与释放决策。为了在无动力、采用栅格翼转向的探测器上计算这些决策，我们研究了深度强化学习（DRL）策略。这些策略在一个程序化生成的泰坦模拟器中进行训练和评估，该模拟器结合了合成地形（碳氢化合物湖泊、干涸的……

    arXiv:2612.37969v1 Announce Type: cross  Abstract: Titan's dense atmosphere and methane-based hydrological cycle make Saturn's largest moon a major exploration target, yet thick haze hides its surface until the final kilometers of descent, preventing prior deployment planning. Conventional missions are limited to single-site or sequential exploration, missing the simultaneous wide-area in situ coverage needed to study spatially distributed, time-varying processes. To address this, we propose dropping an IoT mesh network of small sensor nodes and gateways from a descending probe to monitor broad regions concurrently, including priority sites like shorelines. This deployment requires coupled, sequential steering and release decisions in real time. To compute them for an unpowered, gridfin-steered probe, we investigate deep reinforcement learning (DRL) policies. These policies are trained and evaluated in a procedural Titan simulator combining synthetic terrains (hydrocarbon lakes, dry ba
    
[^226]: 基于数据驱动天气集合的生成式海冰预报

    Generative sea ice forecasting with data-driven weather ensembles

    [https://arxiv.org/abs/2612.37961](https://arxiv.org/abs/2612.37961)

    本文提出生成式流匹配模型Nilas，由AI天气集合驱动，以6.25公里分辨率生成15天海冰密集度集合预报，相比业务化系统将CRPS降低29-57%，且可在单个GPU上几分钟内运行。

    

    极地水域的船舶需要围绕可能在夜间移动数公里的海冰特征来规划航线。然而，业务化高分辨率海冰预报稀缺，通常为确定性预报，且大多局限于北极，这使得在繁忙航线之外航行的船舶在很大程度上缺乏信息支持。在此，我们提出了Nilas，一个生成式流匹配模型，能够以6.25公里的分辨率生成每日海冰密集度的16成员、15天集合预报。Nilas在二十年的卫星海冰观测和大气再分析数据上进行训练，在推理时由AI天气集合驱动，并可在单个GPU上于几分钟内完成运行。在巴伦支海和威德尔海地区为期两年的预报中，当以其训练所用的卫星反演数据进行验证时，Nilas相对于业务化系统将连续排序概率评分（CRPS）降低了29-57%。在巴伦支海地区通过与独立海冰图表的验证，它（摘要在此处截断）

    arXiv:2612.37961v1 Announce Type: cross  Abstract: Ships in polar waters plan their routes around and among sea ice features that can shift by several kilometres overnight. Yet operational high-resolution sea ice forecasts are scarce, often deterministic and mostly limited to the Arctic, leaving ships outside well-travelled waters largely in the dark. Here we present Nilas, a generative flow matching model that produces 16-member, 15-day ensemble forecasts of daily sea ice concentration at 6.25 km resolution. Trained on two decades of satellite sea ice observations and atmospheric reanalysis, Nilas is driven at inference time by an AI weather ensemble and runs in minutes on a single GPU. Over two years of forecasts in the Barents and Weddell regions, Nilas reduces the continuous ranked probability score (CRPS) by 29-57% relative to operational systems when verified against the satellite retrievals on which it is trained. Verified against independent ice charts in the Barents region, it
    
[^227]: SLICE：具有应用控制持久化机制的可移植间歇式神经网络推理框架

    SLICE: Portable Intermittent Neural Inference with Application-Controlled Persistence

    [https://arxiv.org/abs/2612.37948](https://arxiv.org/abs/2612.37948)

    SLICE 提出了一种可移植的间歇式神经网络推理框架，通过将计算停止位置、需保存的状态和应用控制的持久化时机三者解耦，仅保存工作单元边界的活动状态，从而降低 NVM 开销、能耗与存储器磨损，并实现跨硬件平台的轻松移植。

    

    能量收集型传感器节点需要既高效又能在断电后存续的神经网络推理。TensorFlow Lite Micro（TFLM）等嵌入式框架可以高效运行量化模型，但无法恢复被中断的推理。现有的间歇式计算框架通常将持久化与计算耦合在一起，这会增加非易失性存储器（NVM）的访问流量、能耗开销和存储器磨损，同时限制了硬件可移植性。我们观察到，停止点与恢复点并不需要重合。我们提出了 SLICE，一种可移植的推理框架，它将计算可以停止的位置、需要在那里保存的内容以及应用何时执行保存这三者分离开来。一个采用静态模型部署和硬件加速内核的高效 int8 引擎，在显式游标之后以可恢复的工作单元形式执行模型；一个独立的库按需仅保存工作单元边界处的活动状态，并在电力恢复后将其还原；一个新平台只需要一个 NVM 后端，以及可选的（后文被截断）。

    arXiv:2612.37948v1 Announce Type: new  Abstract: Energy-harvesting sensor nodes need neural inference that is efficient and survives power failures. Embedded frameworks like TensorFlow Lite Micro (TFLM) run quantized models efficiently but cannot resume an interrupted inference. Existing intermittent frameworks often couple persistence with computation, increasing NVM traffic, energy overhead, and memory wear while limiting hardware portability. We observe that stop and recovery points need not coincide. We present SLICE, a portable inference framework that separates where computation can stop, what must be preserved there, and when the application preserves it. An efficient int8 engine with static model deployment and hardware-accelerated kernels executes a model in resumable work units behind an explicit cursor; a separate library saves only the live state at a unit boundary on demand and restores it after power returns; and a new platform needs only an NVM backend and, optionally, a
    
[^228]: STODA：基于正交设计适配器的结构化平铺

    STODA: Structured Tiling via Orthogonal Design Adapters

    [https://arxiv.org/abs/2612.37934](https://arxiv.org/abs/2612.37934)

    提出STODA框架，利用Hurwitz-Radon正交设计的代数性质（反对易性与反对称性）从构造上保证MoE专家的功能多样性，从而缓解专家坍缩问题。

    

    现代基础模型日益依赖函数分解，将复杂的映射表示为更简单基元的混合。稀疏混合专家架构是这一原则的高效实现方式，但常常遭受专家坍缩问题。现有的负载均衡启发式方法仅鼓励统计上的均匀性，却无法从构造上保证功能多样性。我们提出STODA：基于正交设计适配器的结构化平铺，这是一个利用源自正交设计的代数结构来划分全局映射空间的框架。每个专家采用轻量级的“视图-核心-逆视图”架构：固定的Hurwitz-Radon（HR）视图变换、可学习的核心模块以及逆映射。HR族的反对易性与反对称性为专家多样化提供了一种可操作的代数机制：在生成器层面，它们可产生正交的token视图与非退化的混合……（原文摘要在此处截断）

    arXiv:2612.37934v1 Announce Type: cross  Abstract: Modern foundation models increasingly rely on functional decomposition, representing complex mappings as mixtures of simpler primitives. Sparse Mixture-of-Experts (MoE) architectures provide an efficient realization of this principle, but often suffer from expert collapse. Existing load-balancing heuristics encourage statistical uniformity, yet do not enforce functional diversity by construction. We propose STODA: Structured Tiling via Orthogonal Design Adapters, a framework that partitions the global mapping space using algebraic structures derived from Orthogonal Designs. Each expert follows a lightweight view-core-unview architecture: a fixed Hurwitz-Radon (HR) view transform, a learnable core module, and an inverse mapping. The anti-commutativity and skew-symmetry of the HR family provide a tractable algebraic mechanism for expert diversification: at the generator level they yield orthogonal token views and non-degenerate mixing, w
    
[^229]: 原子级容量缩放改变机器学习力场的精度—成本权衡边界

    Atom-Wise Capacity Scaling Shifts the Accuracy--Cost Frontier for Machine Learning Force Fields

    [https://arxiv.org/abs/2612.37931](https://arxiv.org/abs/2612.37931)

    提出张量注意力堆栈（TAS），通过在原子级变换上高效扩展等变架构的模型容量，使机器学习力场的力计算速度提升2—10倍，从而显著改善精度与计算成本之间的权衡。

    

    机器学习力场（MLFFs）正从针对特定体系的模型演变为具有广泛可迁移性的分子动力学模拟通用模型。从日益多样化的化学环境中学习需要更大的模型容量。然而，由此带来的推理成本增加限制了分子动力学可访问的体系规模和模拟时长。我们研究了这种权衡的架构层面的根源，并重新思考了等变架构中模型容量的分配方式。我们的分析发现，原子级变换是容量缩放的一个特别有效的目标，据此我们提出了张量注意力堆栈（TAS），作为高效提升等变架构表示能力的一种通用机制。在四个具有代表性的最先进机器学习力场上，TAS显著地移动了精度—成本前沿，使力计算速度比传统消息传递架构快2—10倍。

    arXiv:2612.37931v1 Announce Type: cross  Abstract: Machine learning force fields (MLFFs) are evolving from system-specific to broadly transferable, general-purpose models for molecular dynamics simulations. Learning from increasingly diverse chemical environments requires greater model capacity. The resulting increase in inference cost, however, limits the system sizes and simulation times accessible to molecular dynamics. We address the architectural origin of this trade-off and reconsider how model capacity is allocated within equivariant architectures. Our analysis identifies atom-wise transformations as a particularly effective target for scaling, leading us to develop the tensor-attention stack (TAS) as a general mechanism for efficiently increasing the representational capacity of equivariant architectures. Across four representative state-of-the-art MLFFs, TAS substantially shifts the accuracy--cost frontier, enabling 2--10 times faster force evaluations than conventional messag
    
[^230]: DreamJEPA：将观测保真度从交通地图扩展到相机图像

    DreamJEPA: Scaling Observation Fidelity from Traffic Maps to Cameras

    [https://arxiv.org/abs/2612.37926](https://arxiv.org/abs/2612.37926)

    该论文提出DreamJEPA，通过用JEPA嵌入预测目标替代像素重建，使DreamerV3世界模型智能体在观测从特权性2D交通地图转向3D驾驶场景相机图像时，仍能学习聚焦于世界建模所需信息的表征。

    

    学习充分的表征是世界建模成功的关键要素。这样的表征编码下游任务所需的信息，并可以省略这些任务不需要的细节。联合嵌入预测架构（JEPA）是学习此类表征的一种有前景的方法：它们预测未来观测的嵌入，而不是重建观测本身，因此其编码器无需保留对预测没有帮助的细节。在这项工作中，我们研究了当观测从特权性的2D地图渲染变为3D驾驶场景的相机图像时，无重建的表征学习在多大程度上仍能聚焦于与世界建模相关的信息。为了进行这一比较，我们提出了DreamJEPA——一个DreamerV3智能体，它将像素解码器替换为JEPA目标、草图化各向同性高斯正则化（SIGReg）项以及一种对嵌入散布的下限约束。（注：原文摘要在此处截断）

    arXiv:2612.37926v1 Announce Type: cross  Abstract: Learning a sufficient representation is a key ingredient of successful world modelling. Such a representation encodes the information that downstream tasks need and can omit detail that these tasks do not need. Joint-embedding predictive architectures (JEPAs) are a promising approach to learning such representations. They predict the embeddings of future observations instead of reconstructing the observations, so their encoder does not need to keep detail that does not help this prediction. In this work, we investigate to what extent reconstruction-free representation learning focuses on the information relevant for world modelling when the observations change from privileged 2D map renderings to camera images of 3D driving scenes. For this comparison, we introduce DreamJEPA, a DreamerV3 agent that replaces the pixel decoder with a JEPA objective, a Sketched Isotropic Gaussian Regularization (SIGReg) term, and a floor on the spread of 
    
[^231]: 重参数化混合马尔可夫逻辑网络以处理表示中的协变量偏移

    Reparameterizing Hybrid Markov Logic Networks to handle Covariate-Shift in Representations

    [https://arxiv.org/abs/2612.37893](https://arxiv.org/abs/2612.37893)

    本文提出通过对混合马尔可夫逻辑网络进行重参数化和混合建模，将DNN嵌入与符号关系知识结合，使推理对嵌入中的协变量偏移具有鲁棒性，并在图神经网络和深度知识追踪任务中验证了其优于现有方法的性能。

    

    我们利用混合马尔可夫逻辑网络将深度神经网络（DNN）学习到的嵌入与符号关系知识相结合。由于深度神经网络可能并不总是学到最优的嵌入，我们开发了一种混合模型来降低HMLN参数化中的方差。此外，我们通过对HMLN进行重参数化，在模型中执行对DNN嵌入中可能出现的协变量偏移具有鲁棒性的推理。我们在图神经网络上评估了我们的方法，结果表明当在嵌入中引入协变量偏移时，我们的方法优于将关系知识与DNN嵌入相结合的最先进方法。此外，我们在一个称为深度知识追踪的认知模型中展示了我们的方法在推断学生潜在知识方面的实用性。

    arXiv:2612.37893v1 Announce Type: cross  Abstract: We utilize Hybrid Markov Logic Networks (HMLNs) to combine embeddings learned from a Deep Neural Network (DNN) with symbolic relational knowledge. Since a DNN may not always learn optimal embeddings, we develop a mixture model to reduce variance in the HMLN parameterization. Further, we perform inference in our model that is robust to covariate shifts that may occur in the DNN embeddings by reparameterizing the HMLN. We evaluate our approach on Graph Neural Networks and show that our approach outperforms state-of-the-art methods that combine relational knowledge with DNN embeddings when we introduce covariate shifts in the embeddings. Further, we demonstrate the utility of our approach in inferring latent student knowledge in a cognitive model called Deep Knowledge Tracing.
    
[^232]: 基于池化全局上下文的运动边界检测：CompMo上的提前退出与持续学习

    Motion Boundary Detection with Pooled Global Context: Early Exit and Continual Learning on CompMo

    [https://arxiv.org/abs/2612.37880](https://arxiv.org/abs/2612.37880)

    本文提出TA-HRM快慢架构，利用池化全局注意力检测3D运动中的语义边界，发现固定的单周期提前退出在速度最快的同时几乎达到最佳F1性能，且重叠注意力窗口可进一步提升局部Transformer的精度和窗口边缘召回率。

    

    我们研究了TA-HRM，一种采用池化全局注意力的快慢架构，用于检测3D运动中的语义边界。在CompMo数据集上，在相同的多深度监督骨干网络下，固定的单周期退出速度最快，并且在完整序列评估和最终阶段的持续评估中，其可部署的测试F1@5几乎与最佳结果相当。在配对的测试序列重采样实验中，无论是学习到的停止-继续决策头还是置信度规则，相比单周期都没有显示出明显的F1提升。在冻结权重和使用相同解码器的条件下，重叠注意力窗口将局部Transformer的IID F1@5从0.8096提升至0.8162，并提高了原始窗口边缘附近的召回率，代价是前向延迟增加约31%。在共享输出的域增量评估中，仅使用窗口中点就达到了0.400的macro-F1@5，凸显了这一标注定义任务中存在的位置先验。

    arXiv:2612.37880v1 Announce Type: new  Abstract: We study TA-HRM, a fast-slow architecture with pooled global attention for detecting semantic boundaries in 3D motion. On CompMo, a fixed one-cycle exit was fastest on the same multidepth-supervised backbone and nearly matched the best deployable test F1@5 in both full-sequence and final-stage continual evaluation. Neither the learned halt-continue head nor a confidence rule showed a clear F1 gain over one cycle in paired test-sequence resampling. With frozen weights and the same decoder, overlapping attention windows improved the local Transformer from 0.8096 to 0.8162 IID F1@5 and raised recall near the original window edges, at about 31% higher forward latency. In shared-output domain-incremental evaluation, the window midpoint alone achieved 0.400 macro-F1@5, highlighting a positional prior in the annotation-defined task.
    
[^233]: 用于组合优化的神经元胞自动机

    Neural Cellular Automata for Combinatorial Optimization

    [https://arxiv.org/abs/2612.37874](https://arxiv.org/abs/2612.37874)

    该论文提出NCA-CO方法，利用一个共享的小型神经网络让每个变量根据邻居状态进行局部更新，在组合优化问题上达到与传统启发式方法和神经求解器相当的性能，并能泛化到未见过的图族。

    

    求解图上组合优化问题的流行启发式方法，如贪心下降、模拟退火和基于朗之万动力学的采样器，通常依赖于局部搜索和采样技术。这些方法使用手工设计的规则来探索可行解空间。相比之下，神经求解器学习可行解空间上的一个分布，目标是让低能量（更优）的样本获得更多的概率质量。然而，神经求解器并不能稳定地超越强大的采样方法，并且在面对陌生的图族时性能往往会出现显著下降。在这项工作中，我们研究了一个学习得到的神经局部规则是否能够同时与传统的启发式方法和神经求解器相竞争，并且还能迁移到未见过的图族上。我们提出了用于组合优化的神经元胞自动机（NCA-CO），其中每个变量基于其邻居的状态，通过一个跨所有变量共享的小型神经网络来更新自身的状态……

    arXiv:2612.37874v1 Announce Type: new  Abstract: Popular heuristics for solving combinatorial optimization problems on graphs, such as greedy descent, simulated annealing, and Langevin-based samplers, often rely on local search and sampling methods. These methods use hand-designed rules to explore the space of feasible solutions. In contrast, neural solvers learn a distribution over the space of feasible solutions, with the goal of assigning more mass to low-energy samples. However, they do not consistently outperform strong sampling methods and can show a significant decrease in performance on unfamiliar graph families. In this work, we investigate whether a learned neural local rule can compete with both traditional heuristics and neural solvers while also transferring to unseen graph families. We introduce Neural Cellular Automata for Combinatorial Optimization (NCA-CO), in which each variable updates its state based on its neighbors' states using a small neural network shared acros
    
[^234]: 有序与否：TabPFN在工程设计混合变量贝叶斯优化中的应用

    Order or Not: TabPFN in Mixed-Variable Bayesian Optimization for Engineering Design

    [https://arxiv.org/abs/2612.37870](https://arxiv.org/abs/2612.37870)

    该研究在33个基准和13种配置下系统比较了冻结的预训练表格模型TabPFN与高斯过程代理在含有序和无序混合变量的工程设计贝叶斯优化中的表现，以厘清预训练表格代理在混合空间优化中的实际收益。

    

    贝叶斯优化（BO）使用代理模型来减少工程设计中昂贵评估的次数。这类问题将连续几何变量与有序的目录级别或无序的材料和组件选择相结合，但预训练表格代理模型在这些混合空间中的收益仍不明确。我们在33个分析基准上、13种配置下比较了冻结的TabPFN和高斯过程（GP）代理模型：包括8个有序工程设计问题、4个新的类别工程设计问题和21个合成问题。其中类别工程设计构造在既有设计公式中加入了材料、横截面或头部类型的选择。每种配置使用10个随机种子进行评估，并在初始化后进行200次顺序评估，采用普通搜索、信赖域搜索或HEBO搜索。我们通过共享的经验目标、配对的最终响应和问题层面的不确定性来评估所记录的基准惩罚响应。在普通搜索下，TabPFN

    arXiv:2612.37870v1 Announce Type: new  Abstract: Bayesian optimization (BO) uses surrogate models to reduce the number of expensive evaluations in engineering design. These problems combine continuous geometry with ordered catalog levels or unordered material and component choices, but the benefit of pretrained tabular surrogates in these mixed spaces remains unclear. We compare frozen TabPFN and Gaussian process (GP) surrogates across 13 configurations on 33 analytical benchmarks: 8 ordinal engineering, 4 new categorical engineering and 21 synthetic problems. The categorical engineering constructions add material, cross-section or head-type choices to established design formulations. Each configuration is evaluated with 10 seeds and 200 sequential evaluations after initialization, using plain, trust-region or HEBO search. We assess the recorded benchmark penalty responses through shared empirical targets, paired final responses and problem-level uncertainty. Under plain search, TabPFN
    
[^235]: OAPC：面向可扩展协作边缘缓存的结构化多智能体协调

    OAPC: Structured Multi-Agent Coordination for Scalable Cooperative Edge Caching

    [https://arxiv.org/abs/2612.37849](https://arxiv.org/abs/2612.37849)

    本文提出 OAPC——一种面向协作边缘缓存的结构化多智能体策略，通过共享编码器、文件级注意力和并行条件指针解码器，在重叠覆盖场景下实现可扩展且低延迟的缓存替换，并在八个基准场景中取得最高或接近最高的缓存命中率。

    

    协作边缘缓存替换难以扩展，因为不断增长的内容目录扩大了本地替换的选择空间，同时重叠的覆盖范围又将多个基站的决策耦合在一起。本文将每个启用缓存的基站建模为一个决策智能体，提出了一种重叠感知并行缓存（OAPC）策略，这是一种面向可扩展多智能体缓存替换的结构化策略。共享的智能体-文件编码器将缓存可用性与多个时间窗口内的需求观测相结合，为面向未来的决策提供依据。文件级注意力机制在重叠的智能体之间聚合信息，以兼顾内容的互补性和冗余性。并行的条件指针解码器无需枚举联合选择即可生成可行的替换动作，从而支持低延迟推理。在八个基准场景上的实验表明，OAPC 在所有测试设置中均取得了最高或接近最高的协作缓存命中率。

    arXiv:2612.37849v1 Announce Type: cross  Abstract: Cooperative edge cache replacement is difficult to scale because growing content catalogs expand local replacement choices, while overlapping coverage couples the decisions of multiple base stations. Modeling each cache-enabled base station as a decision-making agent, this paper presents Overlap-Aware Parallel Caching (OAPC), a structured policy for scalable multi-agent cache replacement. A shared agent--file encoder combines cache availability with demand observations over multiple time windows to inform future-oriented decisions. File-wise attention aggregates information across overlapping agents to account for complementary and redundant content. A parallel conditional pointer decoder generates feasible replacement actions without enumerating joint choices, supporting low-latency inference. Experiments on eight benchmark scenarios show that OAPC achieves the highest or near-highest cooperative cache hit rate across all tested setti
    
[^236]: FedSim：面向地理分布式联邦学习的拓扑感知仿真

    FedSim: Topology-Aware Simulation of Geo-Distributed Federated Learning

    [https://arxiv.org/abs/2612.37848](https://arxiv.org/abs/2612.37848)

    FedSim是一个拓扑感知的离散事件仿真框架，可用于在图形编辑器中配置客户端分布与网络条件，以比较地理分布式场景下的层次化与异步联邦学习，并发现按服务器客户端数量归一化更新陈旧度可使CIFAR-10平均测试准确率提升25.10个百分点。

    

    在联邦学习中，客户端通过向服务器共享更新来共同训练模型，同时将各自的数据保留在本地。当服务器跨区域运行时，其协调协议会影响它们在给定截止时间前能够完成的训练量。我们提出了FedSim，一个用于比较层次化与异步联邦学习的离散事件仿真框架。研究人员可以在图形编辑器中指定客户端的部署位置与网络条件。FedSim记录更新到达每台服务器的时间，并对各区域模型分别进行评估。我们利用这些记录研究异步服务器如何对更新进行加权——这些更新在本地训练过程中会随着服务器模型的变化而变得陈旧。在一项受控的CIFAR-10研究中，200个客户端中有140个位于同一台服务器上，通过按每台服务器的客户端数量对更新陈旧度进行归一化，相比倒数加权方式，平均测试准确率提升了25.10个百分点，平均更新权重上升了48.4倍。在最大的服务器上，每种规则……（原文在此处截断）

    arXiv:2612.37848v1 Announce Type: cross  Abstract: In federated learning, clients train a model together by sharing updates with servers while keeping their data local. When servers operate across regions, their coordination protocol affects how much training they complete by a given deadline. We present FedSim, a discrete-event simulation framework for comparing hierarchical and asynchronous federated learning. Researchers specify client placement and network conditions in a graph editor. FedSim records when updates reach each server and evaluates the regional models separately. We use these records to study how asynchronous servers weight updates that become stale as the server model changes during local training. In a controlled CIFAR-10 study with 140 of 200 clients on one server, normalizing staleness by each server's client count raised mean test accuracy by 25.10 percentage points over reciprocal weighting. The mean update weight rose 48.4-fold. On the largest server, each rule 
    
[^237]: 泄露信息不等于卡特尔：当信息性价格貌似算法合谋时

    A Tell Is Not a Cartel: When Informative Prices Look Like Algorithmic Collusion

    [https://arxiv.org/abs/2612.37828](https://arxiv.org/abs/2612.37828)

    该论文证明“价格中包含需求信息”并不能作为算法合谋的证据——在连续时间 Logit 双寡头的深度强化学习实验中，构造上无法合谋的零耐心定价智能体反而比有耐心的智能体泄露更多需求信息，且二者在信号扰乱下的利润损失相近，说明信息性价格可能源于竞争而非合谋。

    

    当一个定价算法比其竞争对手掌握更多需求信息时，它的价格可能会泄露它所知道的内容。人们很容易据此得出结论：这些算法通过“发信号”来协调——对手的价格因此变得能反映需求信息，而当信号被打乱时利润会下降。我们在连续时间 Logit 双寡头模型中用深度强化学习智能体检验了这一说法。我们首先证明：竞争性价格对需求变动的传导至多只有五分之一，而联合垄断价格的传导幅度至少是竞争性价格的两倍；此外，短视的竞争者会留下与“发信号”企业完全相同的信息痕迹。随后，我们训练了“零耐心”的双胞胎智能体——它们在构造上就不可能合谋。结果显示：无信息一方价格中所包含的信息量反而高于有耐心的学习者（0.78 对 0.45 nats），在信号被打乱时的利润损失也大体相近，而其利润低于竞争水平。仅替换对手所看到的价格而……（原文摘要至此截断）

    arXiv:2612.37828v1 Announce Type: new  Abstract: When one pricing algorithm knows more about demand than its rival, its prices can reveal what it knows. It is tempting to conclude that the algorithms coordinate by signalling: the rival's price becomes informative about demand, and profits fall when the signal is scrambled. We test this account with deep reinforcement learners in a continuous-time logit duopoly. We first prove that competitive prices pass through at most one fifth of a demand shift, while joint-monopoly prices pass through at least twice as much as competitive ones, and that short-sighted competitors leave the same informational traces as signalling firms. We then train zero-patience twins, which cannot collude by construction. They show more information in the uninformed firm's price than patient learners ($0.78$ against $0.45$ nats) and broadly similar losses under scrambling, while earning less than competitive profits. Replacing only the price the rival sees, and no
    
[^238]: 当可解码的网格状态无法组合时

    When Decodable Grid States Fail to Compose

    [https://arxiv.org/abs/2612.37803](https://arxiv.org/abs/2612.37803)

    研究发现Transformer虽能以98.2%的准确率解码出正确的中间网格状态，却难以利用它完成操作组合（最终准确率仅43.5%），而将中间预测重新送入原始输入编码器这一简单干预即可将准确率提升至81.9%，揭示了模型“能解码”与“能利用”中间状态之间的差距。

    

    模型能否计算出正确的中间结果，却仍然无法使用它？模型常常难以组合它们分别学习到的操作。我们研究了在合成网格上执行操作序列的Transformer中这些失败产生于何处。在之前未见过的熟悉操作对上，模型自身的输出头在98.2%的试验中能够恢复出正确的中间网格，但最终准确率仅为43.5%。我们冻结模型，并将其中间预测通过原始输入编码器反馈回去。这一简单的干预将最终准确率提升至81.9%，接近模型在给定正确中间网格时所能达到的水平。在单独的训练实验中，我们发现学习转换连续隐藏状态也能改善组合能力，而无需显式的中间预测。我们的发现揭示了模型能够从其中间状态解码出的信息与其实际利用这些信息的能力之间存在差距。

    arXiv:2612.37803v1 Announce Type: cross  Abstract: Can a model compute the right intermediate result and still fail to use it? Models often struggle to combine operations they have learned individually. We investigate where these failures arise in Transformers that execute sequences of operations on synthetic grids. On previously unseen pairs of familiar operations, the model's own output head recovers the correct intermediate grid in 98.2% of trials, yet final accuracy is only 43.5%. We freeze the model and feed its intermediate prediction back through the original input encoder. This simple intervention raises final accuracy to 81.9%, close to what the model achieves when given the correct intermediate grid. In separate training experiments, we find that learning to transform continuous hidden states also improves composition without requiring explicit intermediate predictions. Our findings reveal a gap between the information a model can decode from its intermediate states and its a
    
[^239]: 无模型智能体中最小世界模型的涌现——由它所帮助调节的身体所塑造

    Emergence of a minimal world model in model-free agents -- shaped by the body it helps regulate

    [https://arxiv.org/abs/2612.37772](https://arxiv.org/abs/2612.37772)

    该研究发现无模型强化学习智能体会自发涌现出一个编码身体状况、位置、路径和视野外资源的最小世界模型，且该模型与身体内部状态双向交互——感知到的口渴等内在需求会加速返回记忆中的水源并增强空间记忆的持久性。

    

    动物会记住它们在哪里找到水，并在口渴时返回那里。这种行为需要整合关于外部世界和身体内部状态的信息。无模型强化学习智能体是否会自发发展出这种相互作用的表征，在很大程度上仍未被探索。我们探测并编辑了在稳态奖励下、训练于部分可观测多智能体环境中生存的智能体的循环状态。该状态编码了智能体的身体状况、位置、最近走过的路径以及视野之外的资源。移除被编码的路径会破坏前进运动，而旋转它则会改变运动方向。削弱对熟悉水源的表征会降低下一次在那里饮水的可能性。相反，感知到的口渴会加速返回记忆中水源的行为，而感知到的需求会增加空间记忆的持久性，即使在外部观察完全相同的情况下也是如此。无模型强化学习……

    arXiv:2612.37772v1 Announce Type: cross  Abstract: Animals remember where they found water and return when thirsty. Such behaviour requires integrating information about the external world and the body's internal state. Whether model-free reinforcement learning agents spontaneously develop such interacting representations remains largely unexplored. We probed and edited the recurrent state of agents trained to survive in a partially observable multi-agent environment under a homeostatic reward. The state encoded the agent's bodily condition, position, recent path and out-of-view resources. Removing the encoded path disrupted forward movement, while rotating it redirected movement. Weakening the representation of a familiar water source reduced the likelihood of drinking there next. Conversely, perceived thirst accelerated returns to remembered water, and perceived need increased the persistence of spatial memories even under identical external observations. Model-free reinforcement lea
    
[^240]: 决策助手

    Decision Assistants

    [https://arxiv.org/abs/2612.37771](https://arxiv.org/abs/2612.37771)

    该论文训练语言模型以自然语言预测任意行动的后果，并提出“读者结果奖励”方法，通过读者模型基于长文本预测回答可验证的预测问题，将评估锚定于真实世界结果，为决策辅助创建了可扩展的监督信号。

    

    随着AI智能体使执行速度越来越快，我们正日益受限于自身做出决策的能力。超级智能应该帮助我们做出更好的决策。我们朝着这一愿景迈出了一步：训练语言模型以自由格式的自然语言预测任何行动的后果，用户随后便可以根据自己的偏好决定采取何种行动。我们从网络中精选了个人、公共和科学领域的决策实例，因为对于在现实世界中做出的决策，我们最终能够知晓其结果。我们向模型提出关于行动后果的开放式问题，这使得预测呈长文本形式，且无法进行形式化验证。我们通过测量“读者结果”来解决这一挑战：由一个读者模型利用长文本预测来回答相关的、可验证的预测问题。这将评估锚定在真实世界的结果之上，从而创造出可扩展的监督信号。借助读者结果奖励，我们……

    arXiv:2612.37771v1 Announce Type: new  Abstract: As execution gets faster with AI agents, we are increasingly bottlenecked by our ability to decide what to do. Superintelligence should help us make better decisions. We take a step towards this vision by training language models to predict the consequences of any action in free-form natural language. Users can then decide which action to take based on their preferences. We curate personal, public, and scientific decision instances from the web, as for decisions taken in the real-world, we can eventually know their outcomes. We ask models open-ended questions about the consequences of actions, which makes the predictions long-form, and not formally verifiable. We solve this challenge by measuring reader outcomes: a reader model uses the long-form prediction to answer relevant verifiable forecasting questions. This grounds the evaluation in real-world outcomes, creating a scalable supervision signal. Using Reader Outcome Rewards (ROR), we
    
[^241]: （为什么）AI模型是不诚实的？

    (Why) Are AI Models Dishonest?

    [https://arxiv.org/abs/2612.37768](https://arxiv.org/abs/2612.37768)

    该研究提出将模型撒谎视为内部信念、情境压力与注意力权重共同作用的结果，并通过在MASK基准上的实验发现不确定性无法解释模型的不诚实——威胁越明确的提示反而越少引发谎言，撒谎与模型对提示中支持性证据的高度注意力相关。

    

    当受到压力时，大型语言模型可能会产生与其内部信念相矛盾的“不诚实”陈述。先前的研究将模型的不诚实归因于奖励迎合性回应的训练，但未能回答究竟是哪些情境特征会导致模型撒谎。我们将模型的陈述视为其内部信念、所处情境中的信息与压力、以及模型赋予二者的权重共同作用的结果，并在MASK基准上使用Llama-3.1-8B-Instruct对这一框架进行检验。我们测量了模型的不确定性，将每个压力提示按交际功能编码为13类文本片段，测量模型回应中对各类片段的注意力，并通过在生成过程中偏置注意力来操纵模型对提示的依赖程度。我们发现，不诚实并不能由不确定性来解释；包含更明确威胁的提示反而不太可能引发谎言；撒谎与对支持性证据的更高注意力相关……（原文摘要在此处被截断）

    arXiv:2612.37768v1 Announce Type: new  Abstract: Large language models may generate "dishonest" claims that contradict their internal beliefs when pressured to do so. Prior work attributes model dishonesty to training that rewards agreeable responses, but leaves open which contextual features lead a model to lie. We treat a model's statement as the outcome of its internal belief, the information and pressure in its context, and the weight it assigns to each, and test this framework with Llama-3.1-8B-Instruct on the MASK benchmark. We measure the model's uncertainty, code each pressure prompt into 13 categories of span by communicative function, measure the attention the model's response gives each category, and manipulate the model's reliance on the prompt by biasing its attention during generation. We find that dishonesty is not explained by uncertainty. Prompts with more explicit threats are less likely to produce lies. Lying is associated with higher attention to the support proof o
    
[^242]: 一信号用于所有：重新利用光电容积脉搏波描记法实现全临床谱系的疾病风险评估

    One Signal for All: Repurposing Photoplethysmography for Disease Risk Assessment Across the Clinical Spectrum

    [https://arxiv.org/abs/2612.37758](https://arxiv.org/abs/2612.37758)

    本研究证明PPG信号蕴含远超传统衍生指标的生理信息，通过系统遍历ICD全谱系诊断，验证了横跨八大疾病家族的63种疾病与PPG形态的关联，展示了其作为全临床谱系疾病风险评估通用信号的潜力。

    

    光电容积脉搏波描记法（PPG）在临床监测中被常规且被动地采集，然而其临床应用在很大程度上仍局限于心率、血氧饱和度、呼吸频率和心房颤动检测等衍生指标。我们认为PPG波形形态及其血流动力学内容所携带的生理信息远比这些指标所利用的更为丰富。在本研究中，我们遍历了ICD编码诊断的全谱系，并将每种诊断与同步记录的PPG信号相配对。对于急性疾病，我们在三小时观察期后构建了早期预警任务以及预后状态预测；对于慢性疾病，我们在患者层面进行分类，并采用严格的患者级分离。共有63种疾病在八个疾病家族（心血管、呼吸、感染、肾脏、代谢、神经、胃肠和血液系统疾病）中表现出与PPG形态的关联。这些发现……

    arXiv:2612.37758v1 Announce Type: cross  Abstract: Photoplethysmography (PPG) is routinely and passively acquired during clinical monitoring, yet its clinical use remains largely limited to derived endpoints such as heart rate, oxygen saturation, respiratory rate, and atrial fibrillation detection. We argue that PPG morphology and its hemodynamic content carry far more physiological information than these endpoints exploit. In this study, we traverse the full spectrum of ICD coded diagnoses and pair each with concurrently recorded PPG. For acute conditions, we formulate an early warning task after three hours of observation together with prognosis status prediction; for chronic conditions, we perform classification at the patient level with strict separation by patient. A total of 63 conditions exhibit associations with PPG morphology across eight disease families: cardiovascular, respiratory, infection, renal, metabolic, neurological, gastrointestinal, and hematologic. These findings 
    
[^243]: 基于事后分布外检测的轻量级联邦蒸馏

    Towards Lightweight Federated Distillation via Post-Hoc Out-of-Distribution Detection

    [https://arxiv.org/abs/2612.37660](https://arxiv.org/abs/2612.37660)

    Fed-OOD用事后分布外检测替代密度比估计器，通过重用客户端自身输出去除了昂贵的分布学习阶段，大幅降低了联邦蒸馏中代理样本过滤的计算开销，同时在大多数实验设置中取得最高性能。

    

    联邦蒸馏通过在共享代理数据集上交换软标签，实现异构客户端模型之间的协同学习。先进的方法采用密度比估计器来学习每个客户端的数据分布并过滤分布外（OOD）代理样本，但这引入了一个分布学习阶段，其计算成本随样本数量从线性增长到立方级，给资源受限的边缘平台带来沉重负担。我们提出Fed-OOD，它对代理数据应用事后OOD检测，去除了分布学习阶段，并通过重用每个客户端自身的输出降低了过滤开销。在不同的模型初始化方案以及极端的数据和模型异构性条件下，Fed-OOD在与基线方法的对比中，在20个设置中的14个取得了最高性能；同时在NVIDIA Jetson AGX Orin设备上的实测分析显示，Fed-OOD的过滤过程比密度比估计器消耗的计算资源少得多。

    arXiv:2612.37660v1 Announce Type: cross  Abstract: Federated distillation enables collaborative learning across heterogeneous client models by exchanging soft labels on a shared proxy dataset. Advanced methods employ density-ratio estimators to learn each client's data distribution and filter out-of-distribution (OOD) proxy samples, adding a distribution-learning stage whose cost grows from linear to cubic with the number of samples, overloading resource-constrained edge platforms. We propose Fed-OOD, which applies post-hoc OOD detection to proxy data, removing the distribution-learning stage and reducing the filtering overhead by reusing each client's own outputs. Across model initialization regimes and extreme data and model heterogeneity, Fed-OOD achieves the highest performance in 14 of 20 settings compared to baseline methods, while on-device profiling on an NVIDIA Jetson AGX Orin shows Fed-OOD filtering consumes substantially fewer computational resources than density-ratio estim
    
[^244]: 为什么更不确定的语言模型反而生成更多样化程度更低的输出？

    Why Can More Uncertain Language Models Generate Less Diverse Outputs?

    [https://arxiv.org/abs/2612.36575](https://arxiv.org/abs/2612.36575)

    提高模型不确定性（token熵）并不保证生成更多样化的输出，因为局部随机性不等于全局多样性——当有效记忆受限时长程相关性减弱，导致跨响应的词频方差反而降低。

    

    在同策略强化学习（on-policy RL）中，提高token熵是鼓励探索的常用方法，但它并不能保证产生更多样化的rollout。原因在于局部随机性并不等于全局多样性：当有效记忆受限时，下一个token的预测变得更加不确定（即token熵更高），但长程相关性却会减弱。缺乏跨token的一致性，局部的词汇波动会在整个序列中被平均掉，使得不同响应之间的词频趋于相似。在一个双源伯努利混合模型中，我们证明了即使每个token的过量交叉熵趋近于零，响应级别的词频方差也可能消失。在Pythia-160M和Pythia-410M上的实验证实了这一效应：将上下文限制为16个token会提高共享前缀上的平均下一token熵，却降低了自由生成的rollout之间虚词频率的方差——其中较弱的跨段协方差分别解释了76%和70%的下降幅度。

    arXiv:2612.36575v1 Announce Type: cross  Abstract: Increasing token entropy is a common way to encourage exploration in on-policy RL, yet it does not guarantee more diverse rollouts. The reason is that local randomness is not global diversity: when effective memory is limited, next-token prediction becomes more uncertain (higher token entropy), but long-range correlations weaken. Without cross-token consistency, local lexical fluctuations average out over a sequence, making word frequencies more similar across responses. In a two-source Bernoulli mixture, we prove that response-level word-frequency variance can vanish even as excess cross-entropy per token approaches zero. Experiments on Pythia-160M and Pythia-410M confirm this effect: limiting context to 16 tokens raises mean next-token entropy on shared prefixes, yet reduces function-word frequency variance across free-generated rollouts -- with weaker cross-segment covariance accounting for 76% and 70% of the respective declines.
    
[^245]: CR-PFN：竞争风险场景下累积发病率的上下文预测

    CR-PFN: In-Context Prediction of Cumulative Incidence under Competing Risks

    [https://arxiv.org/abs/2612.36398](https://arxiv.org/abs/2612.36398)

    CR-PFN是一种仅用合成数据训练的先验数据拟合网络，通过上下文学习在竞争风险场景下一次前向传播即可预测2至6种原因的累积发病率函数，其预测精度超越了原因特定Cox回归和逐原因应用的SurvivalPFN。

    

    当受试者可能因多种互斥原因之一而发生事件时，研究者关注的核心指标是每种原因的累积发病率函数（CIF），但目前的竞争风险模型需要对每个数据集单独拟合，且在小规模队列上并不可靠。我们提出了CR-PFN，这是一种仅在合成任务上训练的先验数据拟合网络：它将新数据集中含删失的训练行作为上下文读取，并在一次前向传播中返回两至六种原因的连贯CIF。该方法结合了以下设计：一种合成先验，使任务中所有原因特定风险函数由同一公式生成并在原因之间共享结构；一种将时间与原因置于同一概率单纯形上的输出形式；以及精确的闭式训练目标。在12个留出数据集上，CR-PFN将原因特定Cox回归的积分Brier分数降低了3.2%（12个数据集中的10个表现更优），并且在全部六项指标上都优于对每种原因单独应用一次的单事件模型SurvivalPFN；

    arXiv:2612.36398v1 Announce Type: cross  Abstract: When a subject can fail from one of several mutually exclusive causes, the quantity of interest is the cumulative incidence function (CIF) of each cause, but current competing-risk models are fitted to every dataset separately and are unreliable on small cohorts. We present CR-PFN, a prior-data fitted network that is trained on synthetic tasks only, reads the censored training rows of a new dataset as context, and returns coherent CIFs of two to six causes in one forward pass. It combines a synthetic prior that draws all cause-specific hazards of a task from one formula with shared structure between causes, an output that places time and cause on one probability simplex, and exact closed-form training targets. On 12 held-out datasets, CR-PFN lowers the integrated Brier score of cause-specific Cox regression by 3.2\% (better on 10 of 12), and it is better than the single-event SurvivalPFN applied once per cause on all six metrics; the g
    
[^246]: 在PyTorch中扩展动态形状的内核融合

    Extending Kernel Fusion of Dynamic Shapes in PyTorch

    [https://arxiv.org/abs/2612.35687](https://arxiv.org/abs/2612.35687)

    该论文通过系统性地利用符号形状事实修复PyTorch动态形状下被错失的内核融合机会，将修复归纳为四类分类法，在Apple M5上减少了Metal内核启动次数并实现最高9.17倍的加速。

    

    机器学习工作负载经常遇到可变的序列长度、批大小和图像分辨率。虽然PyTorch的torch.compile通过符号维度支持这些动态形状，但TorchInductor在处理动态形状时往往生成比等效静态形状更多的内核，从而增加内存流量和内核启动开销。我们追踪了这些错失的融合机会，并将修复方案归纳为四类分类法：编译器已记录但未使用的等式、仅对某些输入成立的等式、被形状事实证明是平凡的操作，以及支持性基础设施。对于第一类，现在每个融合决策都会经过一个统一的检查，该检查查询已记录的形状事实。对于第二类，调度器会守护最有利可图的分块融合，并保留未融合的计算图作为后备方案。所有26个由形状证明的重写都减少了Apple M5上Metal内核的启动次数，加速比最高达9.17倍。

    arXiv:2612.35687v1 Announce Type: new  Abstract: Machine learning workloads frequently encounter variable sequence lengths, batch sizes, and image resolutions. While PyTorch's torch.compile supports these dynamic shapes through symbolic dimensions, TorchInductor often generates more kernels than it does for equivalent static shapes, increasing memory traffic and kernel launch overhead. We traced these missed fusions and organized our fixes into a four-category taxonomy: equalities the compiler had already recorded but did not use, equalities that hold only for some inputs, operations that a shape fact proves trivial, and supporting infrastructure. For the first category, every fusion decision now goes through one check that consults the recorded shape facts. For the second, the scheduler guards the most profitable blocked fusion and keeps the unfused graph as a fallback. All 26 shape-proven rewrites reduced the number of Metal launches on an Apple M5, with speedups of up to $9.17\times
    
[^247]: StrideKV：通过周期性复用已检索的KV缓存加速批量长上下文解码

    StrideKV: Accelerating Batched Long-Context Decoding via Periodic Reuse of Retrieved KV Cache

    [https://arxiv.org/abs/2612.35527](https://arxiv.org/abs/2612.35527)

    StrideKV通过周期性复用已检索的KV缓存来加速批量长上下文解码，解决了大批量不同请求下逐请求修正导致批量级修正率激增、以及推测性召回无法与计算重叠而暴露在关键路径上的两大瓶颈。

    

    查询感知的KV缓存检索通过将完整的KV缓存保留在CPU内存中，并为每个查询维护一个较小的GPU常驻工作集，从而实现长上下文推理，但反复的选择与加载可能主导解码时间——在60K上下文时最高可达关键路径的77.1%。我们研究了在同步批量解码中需要多频繁地执行检索。自适应复用方法会复用已有工作集，仅当查询发生显著变化时才触发修正，但在处理大批量不同请求时面临两个瓶颈：（1）未对齐的逐请求修正会使批量级修正率随批大小急剧放大（在基于ShadowKV的自适应移植中，批大小从B=1增至B=32时，15K上下文的修正率从13.98%升至83.50%；在FreeKV中，60K上下文的修正率从15.87%升至88.97%）；（2）在FreeKV中，推测性召回与计算的重叠从71.50%（B=1）骤降至3.60%（B=32），导致96.40%的召回暴露在关键路径上。与此同时，相邻查询所选择的token在很大程度上相互重叠……

    arXiv:2612.35527v1 Announce Type: cross  Abstract: Query-aware KV cache retrieval enables long-context inference by keeping the full KV cache in CPU memory and maintaining a small GPU-resident working set per query, yet repeated selection and loading can dominate decoding time--up to 77.1% of the critical path at 60K context. We study how often retrieval is needed in synchronous batched decoding. Adaptive reuse reuses a working set and triggers a correction only when the query shifts substantially, but faces two bottlenecks in large batches of distinct requests: (1) unaligned per-request corrections amplify batch-level correction rates sharply with batch size (13.98% to 83.50% from B=1 to B=32 at 15K in a ShadowKV-based adaptive port, and 15.87% to 88.97% at 60K in FreeKV); and (2) in FreeKV, speculative recall overlap with computation collapses from 71.50% (B=1) to 3.60% (B=32), exposing 96.40% of recall on the critical path. Meanwhile, adjacent queries select largely overlapping toke
    
[^248]: Intellect-4（智识-4）

    Intellect-4

    [https://arxiv.org/abs/2612.35428](https://arxiv.org/abs/2612.35428)

    INTELLECT-4 是一个开源的 284B 参数混合专家模型，通过覆盖数据生成、监督微调与异步强化学习的统一技术栈后训练而成，原生以递归语言模型方式运行，并在 14 个智能体基准测试中超越了 DeepSeek-V4-Flash-0731。

    

    开源权重模型在长时间运行的智能体任务中的表现，取决于对后训练数据、环境、智能体框架与强化学习（RL）基础设施的协同设计。我们提出 INTELLECT-4，一个 284B 参数的混合专家模型，它基于 DeepSeek-V4-Flash-Base 在单一统一技术栈上进行后训练，该栈涵盖数据生成、监督微调、异步强化学习（1,130 步，在 456 块 B200 GPU 上运行 9.5 天）以及评估。我们在 Hugging Face 上开源了模型权重及核心栈：prime-rl、verifiers 和 prime-agent。我们在 prime-agent 中训练 INTELLECT-4，因此它原生地作为递归语言模型（RLM）运行：在持久化内核中编写 Python 代码、从代码中调用工具、压缩超出上下文窗口的上下文，并将子任务委托给子智能体。在涵盖编程、知识工作和前沿环境的 14 个智能体基准测试中，INTELLECT-4 的表现超越了 DeepSeek-V4-Flash-0731（后训练……〔摘要在此处截断〕）。

    arXiv:2612.35428v1 Announce Type: cross  Abstract: How well open-weight models handle long-running agentic work depends on co-designing post-training data, environments, agent harnesses, and reinforcement learning (RL) infrastructure. We present INTELLECT-4, a 284B-parameter Mixture-of-Experts model post-trained from DeepSeek-V4-Flash-Base on a single unified stack spanning data generation, supervised fine-tuning, asynchronous RL (1,130 steps, 9.5 days on 456 B200 GPUs), and evaluation. We open-source the model weights on Hugging Face alongside the core stack: prime-rl, verifiers, and prime-agent. We train INTELLECT-4 in prime-agent, so it operates natively as a recursive language model (RLM): writing Python in a persistent kernel, calling tools from code, compacting context beyond the context window, and delegating subtasks to sub-agents. Across 14 agentic benchmarks covering coding, knowledge work, and frontier environments, INTELLECT-4 outperforms DeepSeek-V4-Flash-0731 (post-traine
    
[^249]: 面向大语言模型的ATG：一种受算术张量几何启发的轻量级无反向传播微调方法

    ATG for LLMs: A Lightweight Approach to Backpropagation-Free Fine-Tuning Inspired by Arithmetic Tensor Geometry

    [https://arxiv.org/abs/2612.34957](https://arxiv.org/abs/2612.34957)

    该论文提出了一种受算术张量几何启发的轻量级无反向传播微调方法（ATG），通过前向局部对比Hebbian更新和基于代价的列选择，教会大语言模型生成结构化答案，同时保持其在其他文本上的预测能力。

    

    仅通过前向权重更新能否教会语言模型生成简短的结构化答案，同时保持其对其他文本的预测能力？我们在四个参数量从0.8B到9B的Qwen3.5检查点的所有文本块中应用局部对比Hebbian更新，然后在最终的MLP中拟合岭回归。受算术张量几何的启发，我们将代价定义为Gram矩阵半周长与对数参与率的乘积。在匹配的更新范数下，使用该代价进行列选择，使872个SST-2验证样本上的五词元精确匹配数在0.8B模型上从756提升至769，2B模型上从768提升至782，4B模型上从820提升至821，9B模型上保持831不变。除9B模型的一个答案外，训练次数保持一致。大部分适应涉及的是响应格式。在128条评论上，当允许前导空行并按句号计分时，原始9B模型已经给出了121个正确句子。在一个单独的0.8B实验中，我们固定列并使用……

    arXiv:2612.34957v1 Announce Type: new  Abstract: Can a forward-only weight update teach a language model to produce a short, structured answer while preserving its predictions on other text? We apply local contrastive Hebbian updates throughout the text blocks of four Qwen3.5 checkpoints from 0.8B to 9B, then fit a ridge regression in the final MLP. Inspired by arithmetic tensor geometry, we define a cost as the product of a Gram-matrix half-perimeter and a log participation ratio. At matched update norms, using the cost to select columns changes five-token exact matches on 872 SST-2 validation examples from 756 to 769 at 0.8B, 768 to 782 at 2B, 820 to 821 at 4B and 831 to 831 at 9B. Training counts match except for one answer at 9B. Much of the adaptation concerns response format. On 128 reviews the original 9B model already gave 121 correct sentences when we allowed leading blank lines and scored through the period. In a separate 0.8B experiment we held the columns fixed and used the
    
[^250]: LiveGeneBench：评估自主AI智能体在人类遗传发现与机制转化中的前瞻性能力

    LiveGeneBench: Evaluating Autonomous AI Agents on Prospective Human Genetic Discovery and Mechanistic Translation

    [https://arxiv.org/abs/2612.34691](https://arxiv.org/abs/2612.34691)

    LiveGeneBench通过将2022-2026年新发表的遗传学发现转化为在时间锁定的2022年前多组学沙盒中求解的前瞻性任务，严格评估了自主AI智能体在人类遗传学端到端科学发现与机制转化方面的真实能力。

    

    将人类遗传关联转化为致病基因、功能性变异和机制解释是基因组医学与药物靶点发现的核心。尽管基于大语言模型（LLM）的自主AI智能体正在迅速改变编程和研究工作流程，但我们仍缺乏严格的测试来验证它们能否在人类遗传学领域开展端到端的科学发现。我们提出了LiveGeneBench，这是一个可持续扩展的基准测试和标准化研究环境，它将新发表的湿实验室和临床发现（2022-2026年）转化为前瞻性智能体任务，在时间锁定于2022年之前的多组学沙盒环境中求解，并配备盲化的GWAS汇总统计数据、生物信息学工具链以及受日期门控的网络搜索。该基准旨在通过细粒度的变异排序、基于轨迹的机制验证以及靶点级的时间划分，测试基于工具的推理能力而非文本记忆能力。

    arXiv:2612.34691v1 Announce Type: new  Abstract: Translating human genetic associations into causal disease genes, functional variants, and mechanistic explanations lies at the heart of genomic medicine and drug target discovery. While LLM-powered autonomous AI agents are rapidly transforming coding and research workflows, we still lack a rigorous test of whether they can conduct end-to-end scientific discovery in human genetics.   We introduce LiveGeneBench, a continuously extensible benchmark and standardized research environment that converts newly published wet-lab and clinical discoveries (2022-2026) into prospective agent tasks solved inside a time-locked pre-2022 multi-omics sandbox paired with blinded GWAS summary statistics, bioinformatics toolchains, and controlled date-gated web search. Designed to test tool-grounded reasoning rather than prose recall through fine-grained variant rankings, trajectory-grounded mechanistic verification, and target-level temporal splits, it spa
    
[^251]: 基于超网络的无预训练端到端吉他效果盲克隆

    Pretraining-free End-to-End Blind Guitar Effect Cloning via Hyper-Networks

    [https://arxiv.org/abs/2612.34637](https://arxiv.org/abs/2612.34637)

    本文提出一种无需预训练的端到端超网络方法，通过从参考录音中提取效果嵌入来引导神经音频效果生成器，实现吉他效果的盲克隆，并在混响、延迟和失真三种效果上验证了其条件化方式优于FiLM。

    

    吉他效果塑造了电吉他的声音，并在许多流行音乐流派中发挥了重要作用。从参考音频中自动复制这些效果可以为创意音乐制作提供支持。这项工作提出了一种基于超网络的方法，用于从参考吉他录音中盲克隆吉他效果。该方法从参考录音中提取效果嵌入，并利用它们来引导神经音频效果生成器。模型各组件在无需预训练的情况下进行端到端的联合训练。该方法在混响、延迟和失真三种吉他效果上进行了测试，并在多个数据集以及自行录制的吉他样本上使用多种最先进的指标进行评估。客观评估表明，超条件化优于特征级线性调制。一项有10名受试者参与的听音测试显示，超网络克隆的吉他效果与原效果之间没有显著差异。

    arXiv:2612.34637v1 Announce Type: cross  Abstract: Guitar effects shape the sound of electric guitars and have played an important role in many genres of popular music. Automatically replicating such effects from reference audio could support creative music production. This work proposes hyper-networks for blind cloning of guitar effects from a reference guitar recording. The method extracts effect embeddings from a reference recording and uses them to steer neural audio-effect generators. The model components are trained jointly end-to-end without pretraining. The approach was tested with three guitar effects, namely Reverb, Delay and Distortion, and evaluated using several state-of-the-art metrics across multiple datasets as well as self-recorded guitar samples. Objective evaluations showed a superiority of hyper-conditioning over feature-wise linear modulation (FiLM).   A listening test with 10 subjects showed no significant difference between the hyper-cloned guitar effects and the
    
[^252]: Mix Merge：通过跨数据混合合并来改进大语言模型预训练

    Mix Merge: Improving LLM Pre-Training by Merging Across Data Mixtures

    [https://arxiv.org/abs/2612.34421](https://arxiv.org/abs/2612.34421)

    该论文提出 Mix Merge 方法，通过简单的权重平均合并在相近数据混合上训练的多个检查点，在不增加任何额外训练成本的情况下获得更强的基座模型，并在 124B 参数的 MoE 模型上优于单次运行平均。

    

    在大语言模型（LLM）预训练中，模型合并提供了一种无需学习率衰减的替代方案，无需事先固定训练长度，而现有研究大多聚焦于合并在同一数据集上训练得到的检查点。然而在实践中，大规模预训练通常会从一个共享检查点出发，使用略有差异的数据混合训练多个后期运行，并且通常只选择表现最好的一次运行，而将其余的丢弃。在本文中，我们证明这些运行无需被丢弃：合并在相近数据混合上训练的检查点可以得到更强的基座模型。我们将这一方法称为 Mix Merge，这是一种简单的权重平均策略，它将多次运行中的周期性检查点组合起来，且不产生任何额外的训练成本。在 Ling-3.0-flash（一个 124B 参数的专家混合/MoE 模型）上，该方法即使在相同总训练词元数的条件下也优于单次运行平均，并且在组合……时进一步提升（原文摘要至此截断）。

    arXiv:2612.34421v1 Announce Type: new  Abstract: In large language model (LLM) pre-training, model merging offers a horizon-free alternative to learning-rate decay without fixing the training length in advance, with most existing studies focusing on merging checkpoints trained on the same dataset. In practice, however, large-scale pre-training often trains multiple late-stage runs from a shared checkpoint with slightly different data mixtures, and typically only the best-performing run is selected while the remaining ones are discarded. In this paper, we show that these runs need not be discarded: merging checkpoints across nearby data mixtures gives a stronger base model. We call this method Mix Merge, a simple weight-averaging strategy that combines periodic checkpoints across runs with no extra training cost. On Ling-3.0-flash, a 124B Mixture-of-Experts (MoE) model, this approach beats single-run averaging even under the same total training tokens and improves further when combining
    
[^253]: 面向鲁棒跨会话神经解码的行为感知任务状态条件化方法

    Behavior-Aware Task-State Conditioning for Robust Cross-Session Neural Decoding

    [https://arxiv.org/abs/2612.34203](https://arxiv.org/abs/2612.34203)

    该论文提出行为感知任务状态（BAT）编码器，利用跨会话保持稳定的任务几何结构与轨迹历史作为条件信息，以轻量级自回归模型实现鲁棒且计算高效的跨会话神经运动解码。

    

    跨会话神经记录的差异仍然是实现可靠长期运动解码的主要挑战。对于完全植入式脑机接口（iBMI）而言，这种鲁棒性还必须在严格的模型规模和计算预算下实现。现有方法主要从神经信号侧解决跨会话差异问题，例如跨会话对齐或多会话预训练。然而，闭环运动任务提供了一个互补的信息来源：即使神经统计特性在会话之间发生漂移，任务几何结构和解码轨迹历史仍保持一致的物理意义。我们提出了行为感知任务状态（BAT）编码器，它将静态任务几何结构和因果轨迹反馈组织成紧凑的试验状态表示，同时保留任务空间的语义。随后，我们将连续运动解码形式化为任务状态条件化的推断过程，并将其实现为Neural BAT——一个轻量级的自回归……

    arXiv:2612.34203v1 Announce Type: new  Abstract: Cross-session variation in neural recordings remains a major challenge for reliable long-term motor decoding. For fully implantable brain-machine interfaces (iBMIs), such robustness must also be achieved under tight model size and computational budgets. Existing approaches address cross-session variation primarily from the neural side, through cross-session alignment or multi-session pretraining. Yet closed-loop motor tasks provide a complementary source of information: task geometry and decoded trajectory history retain consistent physical meanings even when neural statistics drift across sessions. We introduce the Behavior-Aware Task-State (BAT) Encoder, which organizes static task geometry and causal trajectory feedback into a compact trial-state representation while preserving task-space semantics. We then formulate continuous motor decoding as task-state-conditioned inference and instantiate it in Neural BAT, a lightweight autoregre
    
[^254]: 是否进行跨模态蒸馏：精确增益恒等式与决策规则

    Whether to Distill Across Modalities: An Exact Gain Identity and a Decision Rule

    [https://arxiv.org/abs/2612.33771](https://arxiv.org/abs/2612.33771)

    该论文推导出跨模态蒸馏增益的精确恒等式，证明教师准确率及忽略学生标签的判据均不足以判断蒸馏是否有益，并提出复用学生已有标注数据与未标注样本对的增益估计器来决定是否以及如何进行蒸馏。

    

    跨模态知识蒸馏是利用另一种模态中的教师模型来训练某一模态中的学生模型，但仅凭教师模型的准确率并不能决定蒸馏是否有帮助。虽然将教师输出与标签混合可以降低训练标签中噪声的影响，但教师输出也可能引入学生输入无法解释的变化，并改变学生模型的偏置。为了刻画这种权衡，我们针对在平方损失下具有固定线性解映射的学生模型，推导出了一个精确的增益恒等式。相比仅使用标签的监督训练，其增益是混合权重的二次函数，并且我们确定了在何种条件下六个标量即可决定增益曲线和最优权重。我们进一步证明，忽略学生标签的判据无法确定蒸馏是否有益。因此，我们开发了一个增益估计器，它复用学生已有的标注数据并结合未标注的样本对，来决定是否以及如何进行蒸馏。

    arXiv:2612.33771v1 Announce Type: new  Abstract: Cross-modal knowledge distillation trains a student in one modality using a teacher in another, but teacher accuracy alone does not determine whether distillation helps. Although mixing teacher outputs with labels can reduce the effect of noise in the training labels, teacher outputs may also introduce variation unexplained by the student's input and alter the student's bias. To characterize this trade-off, we derive an exact gain identity for students with a fixed linear solution map under squared loss. The gain over supervised training on labels alone is quadratic in the mixing weight, and we identify conditions under which six scalars determine the gain curve and optimal weight. We further prove that criteria which ignore the student's labels do not determine whether distillation is beneficial. We therefore develop a gain estimator that reuses the student's existing labeled data together with unlabeled pairs to decide whether and how 
    
[^255]: Transformer 不仅对电路难算，对机器同样难算

    Transformers Are Hard for Machines, Not Only for Circuits

    [https://arxiv.org/abs/2612.33089](https://arxiv.org/abs/2612.33089)

    本文证明计算 transformer 所需的 $LH \cdot N^{\omega-o(1)}$ 时间下界在允许算法根据计算值进行分支的 Word-RAM 模型（数值分支算法）中依然成立，从而将已有的算术电路复杂度下界扩展到更贴近真实机器的计算模型，回答了 Saha 等人提出的公开问题。

    

    arXiv:2612.33089v1 公告类型：cross（跨列表发布）。摘要：Saha、Xu、Ye 和 Yu 构造了一个 transformer，证明当 $\omega > 2$ 时，任何扩展算术电路都无法用少于 $LH \cdot N^{\omega - o(1)} - O(LH \cdot N^2)$ 个门来计算它，并提出了一个问题：该下界在 Word-RAM（字随机存取机）模型中是否仍然成立——该模型中的算法可以根据其计算出的值进行分支。我们证明了一个定理，其推论对接下来定义的“数值分支”算法类回答了他们的问题，对所有 $\omega \geq 2$ 给出了时间下界 $LH \cdot N^{\omega-o(1)}$。如果一个 Word-RAM 算法对实数单元的操作仅来自 $\{+, -, \times, /, \exp, \ln\}$，且实数值只能通过两种方式进入字存储器——其一是比较操作，其二是被一个水平集为区间可数并集的函数读取其比特位——我们便称该算法为“数值分支”算法。修正线性激活、argmax、阈值掩码和 top-k 检索都可以由数值分支算法计算。定理内容为：如果每个扩展算术电路 agr……（摘要在此处被截断）

    arXiv:2612.33089v1 Announce Type: cross  Abstract: Saha, Xu, Ye, and Yu construct a transformer that no extended arithmetic circuit computes in fewer than $LH \cdot N^{\omega - o(1)} - O(LH \cdot N^2)$ gates when $\omega > 2$, and ask whether the bound survives in the Word-RAM model, whose algorithms branch on the values they compute. We prove one theorem, and a corollary answers their question for the numerically-branched algorithms defined next, with time lower bound $LH\cdot N^{\omega-o(1)}$ for all $\omega\ge2$.   Call a Word-RAM algorithm numerically-branched if its operations on real cells come from $\{+, -, \times, /, \exp, \ln\}$ and a real value reaches word memory only in two ways. One is a comparison; the other is a read of its bits by a function whose level sets are countable unions of intervals. Rectified activations, argmax, threshold masking, and top-$k$ retrieval are all computed by numerically-branched algorithms.   The theorem: if every extended arithmetic circuit agr
    
[^256]: FedCoCA：基于条件概率建模标签共现的联邦多标签主动学习

    FedCoCA: Modeling Label Co-occurrence with Conditional Probabilities for Federated Multi-Label Active Learning

    [https://arxiv.org/abs/2612.32877](https://arxiv.org/abs/2612.32877)

    FedCoCA通过汇集客户端统计信息构建共享标签条件概率矩阵来建模标签共现关系，并利用矩阵的不对称性平衡高频与稀有标签，在固定标注预算和小型异构标注池场景下有效提升联邦多标签主动学习性能。

    

    我们提出了FedCoCA，这是一种联邦主动学习方法，能够在固定标注预算下，当客户端拥有小型且异构的标注池时，改进多标签预测性能。为了建模标签共现关系，FedCoCA汇集各客户端预测标签概率的统计信息，构建共享的标签条件概率矩阵（LCPM）。矩阵中的每个条目用于估计在给定一个标签的条件下另一个标签出现的概率，而其反向概率可能存在显著差异。在训练过程中，每个客户端将其基于自身模型预测估计的本地LCPM与共享LCPM对齐，从而利用跨客户端学习到的标签关系来改进预测。在选择待标注样本（获取策略）时，FedCoCA利用共享LCPM中的不对称性来平衡高频标签与稀有标签的影响，减少当高频标签倾向于伴随稀有标签出现时的重复抽取。在相同的标注预算下，FedCoCA提升了轮次平均微F1（micro-F1）分数。

    arXiv:2612.32877v1 Announce Type: new  Abstract: We develop FedCoCA, a federated active learning method that improves multi-label prediction at a fixed annotation budget when clients have small, heterogeneous labeled pools. To model label co-occurrence, FedCoCA pools statistics from clients' predicted label probabilities to construct a shared label conditional probability matrix (LCPM). Each entry estimates the probability of one label given another. The reverse probability can differ substantially. During training, each client aligns its local LCPM, estimated from its own model's predictions, with the shared LCPM to improve predictions using label relationships learned across clients. When selecting examples for annotation (acquisition), FedCoCA uses asymmetries in the shared LCPM to help balance the influence of frequent and rare labels, reducing duplicate draws when frequent labels tend to accompany rarer ones. At matched annotation budgets, FedCoCA improves round-averaged micro-F1 
    
[^257]: ZipSRAdamW：通过 Emb32/LN32 保护、零除预处理器空间随机舍入和单次遍历融合 Triton 内核实现无主副本的 4 位 AdamW

    ZipSRAdamW: Masterless 4-Bit AdamW via Emb32/LN32 Protection, Zero-Division Preconditioner-Space Stochastic Rounding, and Single-Pass Fused Triton Kernels

    [https://arxiv.org/abs/2612.32866](https://arxiv.org/abs/2612.32866)

    该论文提出无 FP32 主副本的 4 位 AdamW 优化器 ZipSRAdamW，通过 Emb32/LN32 保护、预处理器空间随机舍入和单次遍历融合 Triton 内核，将持久显存占用降至 3.10-3.70 B/参数，同时保持与 FP32 相当的优化精度。

    

    大多数 4 位 AdamW 优化器将优化器状态从 8.0 B/参数压缩至 1.00 或 0.51 B/参数，但仍保留 4.0 B/参数的 FP32 主副本，使持久内存停留在约 4.51-5.52 B/参数。我们提出 ZipSRAdamW（v0.1.0，Triton v3.1，Schema v2），一个纯 Python 与 Triton 实现的优化器，它在稠密 2D 块上删除 FP32 主副本，同时保留完整的逐元素二阶矩，可在 CUDA（SM75/SM80/SM120）和 ROCm 6.4 上运行，无需任何 C++ 构建扩展。Emb32/LN32 将稀疏嵌入和 1D 范数保留在 FP32 中，并对 2D 权重应用无偏 BF16 随机舍入（SR），实现 3.10-3.70 B/参数的持久存储（block-128 NF4/Dyn4 状态为 1.06 B/参数；6.74B 参数规模下为 3.10 B/参数）。带有 L1 缓存码本和 Philox-7 随机数生成器的代数零除预处理器空间 Dyn4 随机舍入，在 100,000 个元素上实现零不匹配和零寄存器溢出；dot-segment 仅限 2D 的 Cautious 掩码保护非绑定的 lm_head 层。在 RTX PRO 6000 Blackwell（SM120）上，opt.step() 优于融合 FP32 方案（摘要在此处截断）。

    arXiv:2612.32866v1 Announce Type: new  Abstract: Most 4-bit AdamW optimizers shrink optimizer states from 8.0 to 1.00 or 0.51 B/p yet keep a 4.0 B/p FP32 master copy, stalling persistent memory near 4.51-5.52 B/p. We present ZipSRAdamW (v0.1.0, Triton v3.1, Schema v2), a pure Python and Triton optimizer that deletes the FP32 master copy on dense 2D blocks while keeping full elementwise second moments, running on CUDA (SM75/SM80/SM120) and ROCm 6.4 with zero C++ build extensions. Emb32/LN32 retains sparse embeddings and 1D norms in FP32 and applies unbiased BF16 stochastic rounding (SR) to 2D weights, yielding 3.10-3.70 B/p persistent storage (1.06 B/p block-128 NF4/Dyn4 state; 3.10 B/p at 6.74B). Algebraic zero-division preconditioner-space Dyn4 SR with L1-cached codebooks and Philox-7 RNG achieves 0 mismatches over 100,000 elements and 0 register spills; dot-segment 2D-only Cautious masking protects untied lm_head layers. On RTX PRO 6000 Blackwell (SM120), opt.step() beats fused FP32 
    
[^258]: 神经概率电路中的线性时间生成式推理

    Linear-Time Generative Inference in Neural Probabilistic Circuits

    [https://arxiv.org/abs/2612.32857](https://arxiv.org/abs/2612.32857)

    提出一种生成式推理方法，将神经概率电路的推理时间从随属性数量的指数级降低到与电路大小呈线性关系，一次前向和一次反向传播即可获得所有类别概率，同时支持识别器与电路的端到端训练。

    

    神经概率电路（NPC）将神经属性识别器与概率电路相结合，对属性和类别标签进行联合建模。原始的NPC预测器在识别器的属性分布下对电路的类别条件概率进行平均。通过枚举方式评估这一平均值所需的时间随属性数量呈指数级增长。我们提出生成式推理方法，在相同的属性分布下对电路的联合分数进行平均，并在各类别之间进行归一化，该方法近似于原始的NPC预测器。我们将所得计算识别为因子化软证据查询，平滑且可分解的电路可以在与电路大小呈线性关系的时间内精确评估该查询。仅需一次前向传播和一次反向传播即可恢复所有类别概率。相同的可微分计算还支持识别器和电路的训练。我们在具有2到112个属性组的六个图像基准上进行了评估。

    arXiv:2612.32857v1 Announce Type: cross  Abstract: Neural Probabilistic Circuits (NPCs) combine a neural attribute recognizer with a probabilistic circuit that models attributes and class labels jointly. The original NPC predictor averages the circuit's class conditional probabilities under the recognizer's attribute distribution. Evaluating this average by enumeration takes time exponential in the number of attributes. We propose generative inference, which averages the circuit's joint scores under the same attribute distribution and normalizes across classes. This approximates the original NPC predictor. We identify the resulting computation as a factorized soft-evidence query, which smooth and decomposable circuits can evaluate exactly in time linear in circuit size. One forward and one backward pass recover all class probabilities. The same differentiable computation supports training both the recognizer and circuit. We evaluate on six image benchmarks with 2 to 112 attribute group
    
[^259]: 神经可变形优化器

    Neural Deformable Optimizer

    [https://arxiv.org/abs/2612.31513](https://arxiv.org/abs/2612.31513)

    NeDO 是一种完全无监督训练的图神经网络迭代求解器，能够比传统 VBD 和牛顿求解器快两到四个数量级地最小化隐式欧拉增量势能，实现鲁棒、无穿透且超实时的布料模拟。

    

    我们提出了神经可变形优化器（NeDO），这是一种用于布料模拟的学习型迭代求解器。它能够迭代地最小化隐式欧拉法的增量势能，因此可以将穿透截断等数值技术与学习到的迭代过程交错进行，从而实现鲁棒且无穿透的模拟。NeDO 构建于图神经网络之上，该网络仅接收最简单的信息——势能的当前梯度、先前梯度以及先前的更新量，并输出单个优化步骤的顶点位置更新。NeDO 完全采用无监督方式训练，既不需要教师求解器，也不需要模拟数据：增量势能本身就是训练损失。与传统数值求解器相比，在相同的实际运行时间内，NeDO 达到的残差比 VBD 低两个数量级，比牛顿法低四个数量级，并且在单张消费级 GPU 上，对一个包含 45K 三角形的两层服装即可实现超过实时的模拟速度。

    arXiv:2612.31513v1 Announce Type: cross  Abstract: We introduce Neural Deformable Optimizer (NeDO), a learned iterative solver for cloth simulation. It is capable of iteratively minimizing the incremental potential of implicit Euler, so numerical techniques such as penetration truncation can be interleaved with the learned iterations to achieve robust and penetration-free simulation. NeDO is built on a graph neural network that takes the simplest information, the current and previous gradients of the potential and the previous update, and outputs the vertex position update of one optimization step.   NeDO is trained fully unsupervised, without a teacher solver or simulation data: the incremental potential itself is the training loss. Compared with traditional numerical solvers, NeDO reaches a residual two orders of magnitude lower than VBD and four orders lower than Newton in the same wall-clock time, and runs faster than real-time on a two-layer outfit with 45K triangles on a single c
    
[^260]: LMSysDojo：构建可扩展的分析智能体以优化大语言模型推理服务系统

    LMSysDojo: Building Scalable Analytical Agents for Optimizing LLM Serving Systems

    [https://arxiv.org/abs/2612.31405](https://arxiv.org/abs/2612.31405)

    该论文提出 LMSysDojo 工具包，从 vLLM 和 SGLang 的真实性能优化补丁中重建可复现的实验环境来训练和评估智能体，并创新性地引入差距分析方法使智能体能在实现前预测优化收益，达到人类专家优化收益的 57-60%。

    

    复杂的现实世界计算系统难以优化，因为其性能源自多个相互作用的组件，并取决于其所服务的硬件和工作负载。我们推出了 LMSysDojo，这是一个工具包，它从 vLLM 和 SGLang 中已合并的性能拉取请求重建封闭且可复现的实验环境：智能体在真实的 GPU 部署上进行优化，每个补丁都在相同设置下与人类专家的修复方案进行评分对比。在留出的 LMSysDojo-100 数据集划分上，使用 Opus 5 的 Claude Code 智能体达到了专家收益的 57-60%。由于一个补丁的价值只有在代价高昂的部署和测量之后才能知晓，我们提出了差距分析：分析器定位瓶颈、提出机制，并在实现者构建之前预测其收益。并行差距分析会采样多个分析，但只实现和测量预测收益最高的那个；结构化差距分析则使每个预测成为基于性能剖析和证据的可执行程序……

    arXiv:2612.31405v1 Announce Type: cross  Abstract: Complex real-world computing systems are hard to optimize because their performance emerges from many interacting components and depends on the hardware and workloads they serve. We introduce LMSysDojo, a toolkit that reconstructs sealed, reproducible playgrounds from merged performance pull requests in vLLM and SGLang: agents optimize live GPU deployments, and each patch is scored against the human expert's fix on the same setup. On the held-out LMSysDojo-100 splits, a Claude Code agent using Opus 5 reaches 57-60% of the expert's gain. Since a patch's worth is known only after costly deployment and measurement, we propose gap analysis: an analyzer locates a bottleneck, proposes a mechanism, and predicts its gain before an implementer builds it. Parallel gap analysis samples many analyses but implements and measures only the best-predicted one; structured gap analysis makes each prediction an executable program over profiles, evidence,
    
[^261]: 共享输入如何防止重尾拖慢模型选择：一项极小极大分离分析

    When Shared Inputs Prevent Heavy Tails from Slowing Model Selection: A Minimax Separation

    [https://arxiv.org/abs/2612.30107](https://arxiv.org/abs/2612.30107)

    本文证明，在共同输入上对候选模型与参考模型进行同步评估，可借助两者损失之差的轻尾性显著提升基于期望短缺（ES）的模型选择速率，达到独立评估在重尾边际损失下无法实现的最优极小极大遗憾。

    

    在性能相近的模型之间进行选择可能需要大量评估，尤其是当罕见的大额损失会影响它们的排名时。我们研究在共同输入上评估模型如何改变通过期望短缺（Expected Shortfall, ES，即固定上尾比例内的平均损失）进行选择的最优速率，以及在独立评估下仍能达到什么水平。针对 $K$ 个候选模型和一个参考模型，在使用相同的边际损失分布且每个模型有 $n$ 个观测值的条件下，我们刻画了在共同输入上同步评估与独立评估两种情形下的模型选择问题。参考损失具有有界的 $p$ 阶矩（$1<p\le 2$），而候选模型损失与参考模型损失在同一输入上的差值具有一致有界的 $L^r$ 范数（$2\le r\le\infty$）。在这一矩界固定的模型类上，我们建立了期望简单遗憾的匹配极小极大速率，其中期望简单遗憾定义为被选候选模型与最佳模型之间的期望 ES 差距……（原文摘要至此截断）

    arXiv:2612.30107v1 Announce Type: cross  Abstract: Selecting among models with similar performance can require many evaluations, especially when rare large losses affect their ranking. We study how evaluating models on common inputs changes the optimal rate of selection by Expected Shortfall (ES), the average loss over a fixed upper-tail fraction, and what remains achievable from independent evaluations. For $K$ candidates and one reference, we characterize model selection under synchronized evaluation on common inputs and independent evaluation, using the same marginal loss distributions and $n$ observations per model. The reference loss has a bounded $p$th moment, with $1<2$, while differences between candidate and reference losses on the same input have uniformly bounded $L^r$ norms, with $2\le r\le\infty$. Over this class with fixed moment bounds, we establish matching minimax rates for expected simple regret, defined as the expected ES gap between the selected candidate and the be
    
[^262]: FieldForge：面向基于流的晶体生成的预训练与后训练框架

    FieldForge: A Pretraining and Post-Training Framework for Flow-Based Crystal Generation

    [https://arxiv.org/abs/2612.26436](https://arxiv.org/abs/2612.26436)

    FieldForge提出了一个将预训练、监督微调和强化学习统一于单一基于流的晶体生成器的训练框架，利用稳定性、新颖性和多样性奖励生成热力学稳定且新颖的晶体。

    

    在保持新颖性的同时生成具有热力学竞争力的晶体，仍然是材料发现领域的一项核心挑战。为应对这一挑战，我们提出了FieldForge——一个基于流的训练框架，它在单一晶体生成器中统一了预训练（PT）、监督微调（SFT）和强化学习（RL）。预训练阶段将支持可变原子数的Transformer与流匹配相结合，并在整个生成过程中遵循晶体几何结构。随后，SFT通过受控的数据选择来调整预训练的生成分布，在不引入额外训练结构的前提下为生成器做好RL准备。RL阶段采用受GRPO启发的无评论家（critic-free）策略更新，利用稳定性、新颖性和多样性奖励来优化同一速度场，其中稳定性估计由原子间势提供。在LeMat-GenBench的MP-20赛道上，预训练的FieldForge模型取得了（原文在此截断）

    arXiv:2612.26436v1 Announce Type: cross  Abstract: Generating thermodynamically competitive crystals while retaining novelty remains a central challenge in materials discovery. To address this challenge, we present FieldForge, a flow-based training framework that unifies pretraining (PT), supervised fine-tuning (SFT), and reinforcement learning (RL) within a single crystal generator. Pretraining combines a Transformer supporting variable atom counts with flow matching, while respecting crystal geometry throughout the generative process. SFT then adapts the pretrained generative distribution through controlled data selection, preparing the generator for RL without introducing additional training structures. RL uses a GRPO-inspired critic-free policy update to refine the same velocity field using stability, novelty, and diversity rewards, with stability estimates provided by an interatomic potential. On the MP-20 track of LeMat-GenBench, the pretrained FieldForge model achieves state-of-
    
[^263]: 通用脑模型在EEG-FM-Compass基准上的评估

    An Evaluation of the Universal Brain Model on the EEG-FM-Compass Benchmark

    [https://arxiv.org/abs/2612.20103](https://arxiv.org/abs/2612.20103)

    本文首次对通用脑模型（UBM-Base）在EEG解码任务上进行了独立系统评估，结果表明其在全部22种方法中总体排名第一，并在14个EEG基础模型中的跨被试和被试内少样本评估里均取得最佳平均排名。

    

    通用脑模型（Universal Brain Model, UBM）在五种模态的脑信号记录上进行了预训练。其在脑电图（EEG）解码中的实用性取决于其表征在不同采集系统、任务范式和校准协议之间的迁移能力。据我们所知，这是首个对UBM-Base在EEG解码方面的独立系统评估。我们使用EEG-FM-Compass基准，在跨越九种范式的13个数据集上评估了公开发布的模型检查点。我们在相同的数据划分上比较了UBM-Base和REVE-Base的全量微调与线性探测两种策略，并保留了其他20种方法的已发表分数。当两种策略都可用时，我们按每种设置下的较优分数对模型进行排名。在14个EEG基础模型中，UBM-Base在跨被试评估（平均排名2.92）和被试内少样本评估（平均排名3.00）中均取得了最佳平均排名。在所有22种方法中，UBM-Base总体排名第一（平均排名5.88），并在跨被……

    arXiv:2612.20103v1 Announce Type: new  Abstract: The Universal Brain Model (UBM) was pretrained on brain recordings from five modalities. Its utility for electroencephalography (EEG) decoding depends on how well its representations transfer across acquisition systems, task paradigms, and calibration protocols. To our knowledge, this is the first independent systematic evaluation of UBM-Base for EEG decoding. Using EEG-FM-Compass, we evaluated the publicly released checkpoint on 13 datasets spanning nine paradigms. We compared full fine-tuning and linear probing for UBM-Base and REVE-Base on identical partitions and retained the published scores for 20 other methods. We ranked models by their better score in each setting when both strategies were available. Among 14 EEG foundation models, UBM-Base achieved the best mean rank in both cross-subject (2.92) and within-subject few-shot evaluation (3.00). Among all 22 methods, UBM-Base ranked first overall (mean rank 5.88), first in cross-sub
    
[^264]: 超越多重代理变量：混合数据下的二元潜在变量因果发现

    Beyond Multiple Proxies: Bivariate Latent Causal Discovery from Mixed Data

    [https://arxiv.org/abs/2612.18746](https://arxiv.org/abs/2612.18746)

    该论文提出二元因果潜在混合模型CALM，证明非单射因果机制的方向不对称性可在混合数据中留下可识别痕迹，从而在无需多重代理变量的情况下实现潜在变量因果方向的非参数识别。

    

    从纯观测数据中识别连续潜在变量之间的因果方向是一个根本性挑战，尤其是在二元混合数据的情境下，传统依赖多重代理变量的可识别性条件会失效。本文在理论上证明，在非单射因果机制下，尽管序数离散映射会造成信息损失，潜在生成过程的方向不对称性仍会在观测到的联合分布中留下持久且可识别的痕迹。具体而言，我们首先提出了一个二元因果潜在混合模型（CALM）。基于方向依赖的原则，我们随后开发了一种新颖的非参数因果发现框架。借助推导出的可观测秩表示以及基于区间的误差修正，我们的CALM方法能够在不依赖难以处理的潜在密度估计的情况下，稳健地量化和界定方向不对称性。

    arXiv:2612.18746v1 Announce Type: cross  Abstract: Identifying the causal direction between continuous latent variables from purely observational data is a fundamental challenge, particularly in the regime of bivariate mixed data where conventional multi-proxy identifiability conditions collapse. In this paper, we theoretically establish that under non-injective causal mechanisms, the directional asymmetry of the latent generative process leaves a persistent, identifiable footprint in the observed joint distribution, despite the information loss caused by ordinal discrete mappings. In particular, we first propose a bivariate CAusal Latent Mixed Model (CALM). Grounded in the principles of directional dependence, we then develop a novel, nonparametric causal discovery framework. With the derived observable rank representations alongside interval-based error corrections, our CALM approach robustly quantifies and bounds the directional asymmetry without relying on intractable latent densit
    
[^265]: 面向多元时间序列预测的谱域测试时自适应方法

    Spectral Test-Time Adaptation for Multivariate Time Series Forecasting

    [https://arxiv.org/abs/2612.18035](https://arxiv.org/abs/2612.18035)

    FreTA提出了一种频域测试时自适应框架，通过勒让德趋势适配器与频谱整形器在频域进行全局谱整形，解决了传统时域方法中频谱纠缠与多元通道相关性缺失的问题，显著提升了非平稳分布偏移下多元时间序列预测的鲁棒性。

    

    用于时间序列预测（TSF）的深度学习常常因非平稳分布偏移而出现性能下降。现有的测试时自适应（TTA）方法通常局限于局部时域仿射变换，面临两个根本性挑战：（1）频谱纠缠，即趋势和季节性的结构变化在时域中与噪声相互交织，阻碍了有效校准；（2）空间失配，即通道独立策略忽略了多元序列之间的动态相关性。为了解决这些局限，我们提出了FreTA（频域测试时适配器），一种通过全局频谱整形来适应分布偏移的新型参数高效框架。FreTA利用勒让德趋势适配器（Legendre Trend Adapter）和频谱整形器（Spectrum Shaper）分别建模低阶结构校正和频率特定模式。此外，它还引入了低秩谱跨变量（Spectral Cross-Variable）模块……

    arXiv:2612.18035v1 Announce Type: new  Abstract: Deep learning for time series forecasting (TSF) often suffers from performance degradation due to non-stationary distribution shifts. Existing Test-Time Adaptation (TTA) methods, typically limited to local time-domain affine transformations, face two fundamental challenges: (1) Spectral Entanglement, where structural shifts in trend and seasonality are intertwined with noise in the time domain, hindering effective calibration; and (2) Spatial Maladaptation, where channel-independent strategies overlook dynamic correlations among multivariate series. To address these limitations, we propose FreTA (Frequency-domain Test-Time Adapter), a novel parameter-efficient framework that adapts to distribution shifts via global spectral shaping. FreTA utilizes a Legendre Trend Adapter and a Spectrum Shaper to separately model low-order structural corrections and frequency-specific patterns. Furthermore, it incorporates a low-rank Spectral Cross-Varia
    
[^266]: FragBART：基于SAFE的片段掩码去噪分子生成方法

    FragBART: fragment-masked denoising for molecular generation with SAFE

    [https://arxiv.org/abs/2612.17958](https://arxiv.org/abs/2612.17958)

    FragBART是首个基于SAFE字符串、以整个化学片段为掩码单元进行去噪预训练的编码器-解码器分子生成模型，相比仅解码器模型能显著减少训练分子的复现并显著提高生成分子的新颖性。

    

    用于分子生成的化学语言模型在很大程度上依赖于原子级别的字符串表示，而具备片段感知能力的模型则相对有限。在此，我们提出了FragBART，据我们所知，这是首个在序列片段嵌入字符串上进行预训练的编码器-解码器分子生成器，其以整个化学片段作为去噪目标的掩码单元。通过对涵盖25种损坏设置的75个模型的实验，我们表明无条件生成的效果关键取决于训练期间是否让模型接触到完全掩码的编码器输入：若缺乏这种暴露，原始的Fréchet ChemNet距离（FCD）会恶化15至84倍。在共享的评估协议下，与在相同数据上训练的SAFE仅解码器模型相比，FragBART再现的训练分子数量减少了61%，并多产生了21%的真正新颖分子，而经过多重比较校正后，原始FCD未检测到显著差异。（摘要在此处被截断）

    arXiv:2612.17958v1 Announce Type: cross  Abstract: Chemical language models for molecular generation have largely relied on atom-level string representations, while fragment-aware models remain comparatively limited. Here we introduce FragBART, to our knowledge the first encoder-decoder molecular generator pretrained on Sequential Attachment-based Fragment Embedding (SAFE) strings using whole chemical fragments as the masking unit of a denoising objective. Across 75 models spanning 25 corruption settings, we show that unconditional generation depends critically on exposing the model to fully masked encoder inputs during training: without this exposure, raw Frechet ChemNet Distance (FCD) is 15- to 84-fold worse. Under a shared evaluation protocol, FragBART reproduces 61% fewer training molecules and yields 21% more genuinely novel molecules than a SAFE decoder-only model trained on identical data, with no detectable difference in raw FCD after correction for multiple comparisons. Howeve
    
[^267]: 无偏置架构真的没有代价吗？

    Is Bias-Free Architecture Really Free?

    [https://arxiv.org/abs/2612.14224](https://arxiv.org/abs/2612.14224)

    本文揭示了现代语言模型中的“无偏置”架构实际上通过隐式的跨词元共享激活向量和抬高方差来替代显式偏置的阈值与位置功能，这种机制在预训练中无副作用，但在部署阶段的多词元池化中会被破坏，从而影响检索的排序效果。

    

    现代语言模型省去了加性线性偏置，在不减去均值的情况下重新缩放词元范数，并通过坐标旋转来编码词元位置。尽管下一个词元预测的困惑度保持不变使得显式偏置看起来是多余的，我们证明了固定原点的模块通过维持一个跨词元共享的激活向量以及在携带偏移的坐标上抬高方差，来满足阈值和位置约束。在预训练期间，这个共享向量提供门控阈值、旋转位置编码的载体以及一元组读取先验，而不损害下一个词元的损失，同时Softmax在固定的未旋转集合（如Softmax路由器）上抵消均匀的候选偏移。在部署时，多词元池化会通过两种截然不同的几何效应打破这种抵消：减去语料库均值消除了池化段落之间的角度锥坍缩，而均衡各通道的标准差则决定了点积检索的排序结果。

    arXiv:2612.14224v1 Announce Type: new  Abstract: Modern language models omit additive linear biases, rescale token norms without subtracting means, and encode token positions through coordinate rotations. Although unchanged next-token perplexity makes explicit biases appear redundant, we show that origin-fixing blocks satisfy threshold and positional constraints by maintaining a shared cross-token activation vector alongside elevated variance on offset-carrying coordinates. During pretraining, this shared vector supplies gate thresholds, rotary positional carriers, and unigram readout priors without harming next-token loss, while Softmax cancels uniform candidate shifts over a fixed unrotated set such as Softmax routers. At deployment, multi-token pooling breaks this cancellation through two distinct geometric effects: subtracting the corpus mean eliminates angular cone collapse across pooled passages, whereas equalizing channel standard deviations governs dot-product retrieval ranking
    
[^268]: Gannet：在多SLR FPGA上加速全批次GCN训练

    Gannet: Accelerating Full-Batch GCN Training on Multi-SLR FPGAs

    [https://arxiv.org/abs/2612.12701](https://arxiv.org/abs/2612.12701)

    该论文提出了Gannet，一种基于多SLR FPGA的节能加速器，在不依赖采样近似的情况下克服内存带宽瓶颈，实现了图卷积网络（GCN）全批次训练的高效加速。

    

    图神经网络在社交网络分析、分子性质预测等领域取得了巨大成功。然而，GNN处理在交织密集神经网络操作的同时，继承了困扰图分析的稀疏、不规则内存访问模式。全批次训练在每个训练轮次中使用整个图，但面临着庞大的工作集、图的不规则性以及片外内存流量等挑战。为了避免相关的内存带宽瓶颈，以往基于FPGA的GNN训练工作采用基于采样的方法，并通过精心选择的超参数进行算法-架构协同优化，以牺牲随机近似的准确性来换取可扩展性。这项工作提出了一种节能的基于多SLR FPGA的加速器，用于流行GNN模型——图卷积网络（GCN）的全批次训练。为了克服全批次训练的这些挑战，我们开发了高效的模块化……

    arXiv:2612.12701v1 Announce Type: cross  Abstract: Graph Neural Networks (GNNs) have been immensely successful in social network analytics, molecular property prediction, etc. However, GNN processing inherits the sparse, irregular memory access patterns that have affected graph analytics while interleaving dense neural network operations. Full-batch training uses the entire graph in every epoch, but is confronted by a large working set, graph irregularity, and off-chip memory traffic. To avoid the associated memory bandwidth wall, previous FPGA-based GNN training efforts resorted to sampling-based methods with carefully chosen hyperparameters for algorithm-architecture co-optimizations, to obtain scalability at the cost of stochastic approximation. This work presents an energy-efficient multi-SLR FPGA-based accelerator for full-batch training for Graph Convolutional Networks (GCN), a popular GNN model. To overcome these challenges of full-batch training, we developed efficient modular 
    
[^269]: Spartan：面向 A100 和 H100 上 Transformer MLP 推理的 IO 感知块稀疏内核

    Spartan: An IO-Aware Block-Sparse Kernel for Transformer MLP Inference on A100 and H100

    [https://arxiv.org/abs/2612.12081](https://arxiv.org/abs/2612.12081)

    Spartan 是一个 IO 感知的块稀疏矩阵乘法内核，通过将保留的稀疏块连续打包并将门控、上投影和激活融合到单次启动中，在 50-80% 稀疏度下使 Qwen3-8B 的解码吞吐量在 H100 和 A100 上分别提升 21-40% 和 33-57%，同时将内存占用减少至多一半。

    

    稀疏权重矩阵可以降低 Transformer MLP 的计算成本，而 MLP 占据了模型的大部分权重。然而，稠密内核仍然会存储、读取并乘以每一个零，因此稀疏模型的运行速度并不比稠密原始模型更快。我们提出了 Spartan，一个用 Triton 编写的面向 SwiGLU MLP 的 IO 感知块稀疏矩阵乘法内核，它将保留的块连续打包，使内存流量随保留权重数量成比例缩放，并将门控、上投影和激活操作融合到一次启动中。在 A100 和 H100 GPU 上与稠密 cuBLAS、NVIDIA 的 2:4 稀疏内核以及缩减宽度的稠密 MLP 进行对比评估，在 50-80% 的 MLP 稀疏度下，Spartan 将 Qwen3-8B 的 batch-1 解码吞吐量在 H100 上提升 21-40%，在 A100 上提升 33-57%，同时将内存占用最多减少一半。在解码阶段，它超越了 NVIDIA 2:4 内核，并与缩减宽度的 MLP 相当。在计算受限的预填充计算中，它从 50% 稀疏度开始超越稠密内核（在块大小为 128 时效果最佳），同时落后于缩减宽度的 M

    arXiv:2612.12081v1 Announce Type: new  Abstract: Sparse weight matrices can reduce the cost of a transformer's MLP, which holds most of the model's weights. However, a dense kernel still stores, reads, and multiplies every zero, so a sparse model runs no faster than the dense original. We present Spartan, an IO-aware block-sparse matrix-multiplication kernel in Triton for SwiGLU MLPs that packs kept blocks contiguously so memory traffic scales with kept weights, and fuses the gate, up, and activation into one launch. Evaluated on A100 and H100 GPUs against dense cuBLAS, NVIDIA's 2:4 sparse kernel (cuSPARSELt), and a reduced-width dense MLP, Spartan lifts Qwen3-8B batch-1 decode throughput by 21-40% on an H100 and 33-57% on an A100 at 50-80% MLP sparsity while cutting memory by up to half. In decode it beats NVIDIA 2:4 and matches the reduced-width MLP. On compute-bound prefill products it beats dense from 50% sparsity (most strongly at block size 128) while trailing the reduced-width M
    
[^270]: 面向高效视觉强化学习的状态辅助引导方法

    State-Assisted Guidance for Efficient Visual Reinforcement Learning

    [https://arxiv.org/abs/2612.11022](https://arxiv.org/abs/2612.11022)

    提出SAGE方法，利用模拟器提供的物理状态向量，通过非对称对比学习、辅助动力学与奖励预测正则化以及师生策略蒸馏来引导视觉强化学习，并逐步提高纯视觉策略的环境交互比例，从而显著提升样本效率。

    

    视觉强化学习常常受困于样本效率低下的问题，原因在于从高维图像中提取与控制相关的特征十分困难。即使部署的策略必须仅依靠图像进行决策，模拟器提供的物理状态向量仍可用于支持训练。我们提出了面向高效视觉强化学习的状态辅助引导方法（SAGE），该方法利用这些状态向量来改进视觉表征学习和策略学习。非对称对比学习将视觉特征与状态特征对齐，同时辅助的动力学预测和奖励预测任务对两个编码器进行正则化。联合训练的基于状态的教师网络为策略蒸馏提供动作目标，并为独立的视觉评论家网络提供价值目标。SAGE逐步增加视觉学生网络在环境交互中所占的比例，从而缩小教师辅助数据采集与纯视觉部署之间的分布不匹配。在DeepMind Control上的实验表明……

    arXiv:2612.11022v1 Announce Type: new  Abstract: Visual reinforcement learning often suffers from poor sample efficiency because extracting control-relevant features from high-dimensional images is difficult. Simulator-provided physical state vectors can support training even when the deployed policy must act from images alone. We propose State-Assisted Guidance for Efficient visual reinforcement learning (SAGE), which uses these vectors to improve visual representation and policy learning. Asymmetric contrastive learning aligns visual features with state features, while auxiliary dynamics and reward prediction regularize both encoders. A jointly trained state-based teacher provides action targets for policy distillation and value targets for a separate visual critic. SAGE progressively increases the visual student's share of environment interaction, reducing the distribution mismatch between teacher-assisted data collection and vision-only deployment. Experiments on the DeepMind Contr
    
[^271]: RSI4S-Bench：面向科学的递归自我改进基准测试

    RSI4S-Bench: Benchmarking Recursive Self-Improvement for Science

    [https://arxiv.org/abs/2612.10785](https://arxiv.org/abs/2612.10785)

    该论文提出了RSI4S-Bench，首个在五个科学领域的48个研究项目中系统评估AI递归自我改进能力的基准测试，涵盖改进研究程序、Meta Agent自我修改以及进化智能体跨任务迁移三个层级。

    

    长周期科学研究需要能够收集数据、运行实验并改进自身方法的AI智能体。递归自我改进（RSI）将这一能力从改进科学解决方案扩展到改进产生这些方案的程序，包括自我改进器本身。然而，当前模型在科学领域能否做到这一点仍不清楚：现有基准要么固定智能体设计，要么仅在机器学习和机器人领域研究RSI。我们提出了RSI4S-Bench，一个在五个科学领域的48个研究项目中评估RSI的基准测试。智能体从有限数据出发，在过程中请求更多标注或实验，并在共享预算下修改其研究程序。我们评估了三个层级，其中Meta Agent作为自我改进器：在固定Meta Agent下改进研究程序（L3）、让Meta Agent修改自身（L4）、以及将进化后的智能体迁移到新任务（L5）。我们在七个大语言模型上进行了评测（摘要在此处截断）。

    arXiv:2612.10785v1 Announce Type: new  Abstract: Long-horizon scientific research requires AI agents that collect data, run experiments, and refine their methods. Recursive self-improvement (RSI) extends this capability from improving scientific solutions to improving the programs that produce them, including the self-improver itself. However, how well current models can do this in science remains unclear: existing benchmarks either fix the agent design or study RSI in machine learning and robotics. We introduce RSI4S-Bench, a benchmark for evaluating RSI across 48 research projects in five scientific domains. Agents start with limited data, request more labels or experiments along the way, and revise their research programs under a shared budget. We evaluate three levels, with a Meta Agent as the self-improver: improving the research program under a fixed Meta Agent (L3), letting the Meta Agent modify itself (L4), and transferring evolved agents to new tasks (L5). Across seven LLMs (t
    
[^272]: 循环神经群体为记忆所必须保留的信息

    What a recurrent population must preserve to remember

    [https://arxiv.org/abs/2612.10343](https://arxiv.org/abs/2612.10343)

    该研究通过对训练后循环神经网络进行状态扰动的因果性实验发现，工作记忆的保持仅依赖于群体状态沿记忆流形的切向成分，而正交方向的位移会被网络动力学纠正，几乎不影响记忆内容。

    

    工作记忆在承载其内容的活动不断变化时仍能持续存在。那么，这种活动必须保留什么才能实现回忆？我们利用训练后的循环神经网络，将群体活动的观测指标与直接改变群体状态所产生的效果进行了比较。研究发现：线索在训练前即可被解码；测得的噪声相关性随回忆能力的提升而减弱；即使在训练之前，特定试次的群体活动也能预测其后续活动。在携带相同记忆内容的试次之间重组状态成分能够保留回忆，而用携带另一记忆内容的状态替换当前状态则会改变报告结果。在距离匹配的扰动实验中，指向另一记忆内容的扰动比随机方向的扰动对回忆的损害更大。对于连续记忆而言，相当于10度的切向位移会使报告角度偏移9.9度，而等长的正交位移在泄漏型和门控型两类网络中都仅使其偏移1.9度。然而…

    arXiv:2612.10343v1 Announce Type: cross  Abstract: Working memory persists while the activity that carries it changes. What must that activity preserve for recall? Using trained recurrent networks, we compared observational measures of population activity with the effects of directly changing the population state. Cues were decodable before training, measured noise correlations weakened as recall improved, and trial-specific population activity predicted subsequent activity even before training. Recombining state components across same-item trials preserved recall, whereas replacing the state with one carrying another item changed the report. Matched-distance perturbations impaired recall more when directed toward another item than in random directions. For a continuous memory, tangential displacements equivalent to 10 degrees shifted the reported angle by 9.9 degrees, whereas orthogonal displacements of equal length shifted it by 1.9 degrees in both leaky and gated networks. Yet the e
    
[^273]: 粗粒化复杂度掩盖了受限非交换随机游走中的长寿命记忆

    Coarse complexity hides long-lived memory in confined non-commutative random walks

    [https://arxiv.org/abs/2612.09719](https://arxiv.org/abs/2612.09719)

    本文的核心贡献是证明：在树结构受限的可逆随机游走中，粗粒化的进度统计（如深度分布）可以保持平稳，而早期分支选择形成的偏倚会以最慢谱时间尺度缓慢衰减、构成长寿命记忆，因此仅凭进度总结无法判断智能体应当继续推进还是回溯。

    

    人工智能智能体越来越多地执行需要连续工具调用与反馈的多步骤任务。为避免存储完整的交互历史，智能体可以对进度进行总结，例如用已完成步骤的数量来概括。然而，处于相同进度水平的两次执行可能一个需要继续推进、另一个需要回溯，仅凭进度无法将二者区分开来。对此类表示的常见评估在进度概率达到平稳后即告完成，而早期经验却能在长得多的时间内塑造后续状态。本文在有限状态空间上利用可逆随机游走来表述这一问题：在球对称树结构上，节点深度代表进度，根分支代表早期选择。当从深度边际平稳且全部非根质量集中于单一分支的初始状态出发时，深度分布始终保持平稳，而分支偏倚则以最慢状态对比对应的时间尺度衰减。谱退……（摘要原文在此处被截断）

    arXiv:2612.09719v1 Announce Type: new  Abstract: Artificial intelligence agents increasingly carry out multistep tasks that require successive tool calls and feedback. To avoid storing complete interaction histories, agents can summarize progress, for example by the number of completed steps. Yet two executions at the same level of progress may call for continuation or for backtracking, and progress alone cannot distinguish them. Common evaluations of such representations settle once the progress probabilities become stationary, while early experiences can shape later states for much longer. Here we formulate this problem using reversible random walks on finite state spaces. On spherically symmetric trees, node depth represents progress and root branches represent early choices. Starting from a stationary depth marginal with all non-root mass in one branch, the depth distribution stays stationary while the branch bias decays on the timescale of the slowest state contrast. Spectral deco
    
[^274]: 面向开放式优化的自进化AI研究者群体

    A Self-Evolving Swarm of AI Researchers for Open-Ended Optimization

    [https://arxiv.org/abs/2612.08441](https://arxiv.org/abs/2612.08441)

    提出了NOVA——一个自进化、以智能体为中心的AI研究者群体，通过共享实验状态协调、预算调节的智能体选择、角色演化以及整合外部文献与实验证据的知识循环，实现对具有明确评估指标任务的开放式优化。

    

    随着AI系统演进为使用工具的智能体，开放式优化可以通过反复干预和可靠评估持续推进。然而，许多现有系统仍然以工作流为中心，具有预定义的阶段和角色，并遵循单一谱系或依赖手工设计的探索机制。我们提出了NOVA，一个自进化的、以智能体为中心的AI研究者群体，适用于具有明确定义评估指标的任务。智能体通过共享的实验状态进行协调，将彼此视为其不断演化的环境的一部分进行观察，同时保持各自独特的研究偏好。在固定预算下，智能体并发数量控制着广度与深度的权衡，预算调节的选择机制决定哪些智能体保持活跃。角色演化将成功和失败的轨迹提炼为更新的智能体策略。知识循环通过按需研究和智能体（驱动的检索）整合外部文献、商业知识和实验证据。

    arXiv:2612.08441v1 Announce Type: new  Abstract: As AI systems evolve into tool-using agents, open-ended optimization can proceed through repeated intervention and reliable evaluation. Yet many existing systems remain workflow-centric, with predefined stages and roles, and follow a single lineage or rely on hand-designed exploration mechanisms. We present NOVA, a self-evolving, agent-centric swarm of AI researchers for tasks with well-defined evaluation metrics. Agents coordinate through shared experimental state, observing one another as part of their evolving environment while maintaining distinct research preferences. Under a fixed budget, agent concurrency governs the breadth-depth trade-off, and budget-mediated selection determines which agents remain active. Role Evolution distills successful and failed trajectories into updated agent policies. The knowledge loop integrates external literature, business knowledge, and experimental evidence through on-demand research and an agent-
    
[^275]: Nacra：迈向大规模开源的智能体评估与强化学习环境基础设施

    Nacra: Toward Large-Scale, Open-Source Infrastructure for Agent Evaluation and RL Environments

    [https://arxiv.org/abs/2612.06559](https://arxiv.org/abs/2612.06559)

    Nacra 是一个轻量级开源控制平面，通过仅追加的哈希链式事件日志将大规模智能体评估与强化学习 rollout 生成从 GPU 推理和训练中解耦，并以统一的权限控制和人工审批机制同时服务人类操作员与 AI 编码智能体。

    

    面向模型服务（vLLM、SGLang）和分布式强化学习（verl、OpenRLHF、AReaL、slime）的开源基础设施已经迅速成熟，然而在大规模执行交互式智能体环境的那一层——包括跨异构计算与沙箱调度试验、区分基础设施故障与模型失败、任务版本管理、防止凭证泄露、以及将原始轨迹转化为可查询的训练数据——仍处于临时拼凑的状态。我们提出了 Nacra，一个轻量级的开源（Apache 2.0）控制平面，将大规模智能体评估与强化学习 rollout 生成同 GPU 推理和训练解耦。该系统由一个仅追加、哈希链式事件日志支撑的单一确定性控制平面服务持有全部运行状态，在统一的服务器强制权限和仅限人工的审批门控下，同时服务人类操作员（CLI/HTTP）和 AI 编码智能体（MCP）。Nacra 将任务放置、资格认证与奖励作弊审计进行委托分发……（摘要原文在此处截断）

    arXiv:2612.06559v1 Announce Type: new  Abstract: Open-source infrastructure for model serving (vLLM, SGLang) and distributed reinforcement learning (verl, OpenRLHF, AReaL, slime) has matured rapidly, yet the layer that executes interactive agent environments at scale - scheduling trials across heterogeneous compute and sandboxes, separating infrastructure faults from model failures, versioning tasks, preventing credential leaks, and converting raw trajectories into queryable training data - remains ad hoc. We present Nacra, a lightweight, open-source (Apache 2.0) control plane that decouples large-scale agent evaluation and RL rollout generation from GPU inference and training. A single deterministic control-plane service backed by an append-only, hash-chained event log owns all run state, serving human operators (CLI/HTTP) and AI coding agents (MCP) under uniform server-enforced permissions and human-only approval gates. Nacra delegates placement, qualification, and reward-hacking aud
    
[^276]: 相似性协变的SimGaussDerResNets：实现尺度与图像方向的联合泛化

    Similarity-covariant SimGaussDerResNets for joint generalization over scales and image orientations

    [https://arxiv.org/abs/2612.05922](https://arxiv.org/abs/2612.05922)

    本文提出可证明相似性协变的高斯导数残差网络，通过对多尺度多方向通道进行池化获得不变响应，从而实现对未见过的尺度和图像方向的泛化。

    

    常规的非协变深度网络通常无法识别训练数据未覆盖的尺度和方向上的目标。在此，我们提出了可证明具有相似性协变性的高斯导数残差网络，并证明该网络能够泛化到之前未见过的尺度和图像方向。该网络架构将共享权重的尺度归一化和可导向高斯导数层组合在多个尺度与方向通道上，并通过对这些通道进行方向池化与尺度池化的结合，从而在图像分类或目标检测任务中获得可证明的不变响应。根据连续公式化表述，该架构在（直接）相似性变换下可证明既具有协变性又具有不变性，而所提出的离散实现在这些方面提供了近似。为提高计算效率……

    arXiv:2612.05922v1 Announce Type: cross  Abstract: Regular non-covariant deep networks often fail to recognise objects at scales and for orientations that are not spanned by the training data. Here, we introduce provably similarity-covariant Gaussian derivative residual networks (SimGaussDerResNets) and show that they allow for generalization to previously unseen scales and image orientations. The network architecture combines scale-normalised and steerable Gaussian derivative layers across multiple scale and orientation channels with shared weights, with combined orientation pooling and scale pooling over the channels to obtain provably invariant responses with respect to the tasks of image classification or object detection. According to the continuous formulation, the architecture is provably both covariant and invariant under (direct) similarity transformations, whereas the proposed discrete implementation provides approximations in these respects.   To improve the computational ef
    
[^277]: Crashtral：整车碰撞仿真基础模型

    Crashtral: A Foundation Model for Full-Vehicle Crash Simulation

    [https://arxiv.org/abs/2612.04257](https://arxiv.org/abs/2612.04257)

    Crashtral是首个整车正面碰撞仿真基础模型，通过在迄今最大的5.5万次碰撞仿真数据集上训练，实现了跨车辆形状、材料和零件厚度变化的秒级快速预测泛化，有望将整车碰撞安全开发周期加速数个数量级。

    

    显式有限元分析是车辆开发中评估碰撞安全性的主要工具。仿真虽然减少了对物理碰撞试验的需求，但成本依然高昂：一次整车仿真需要在数百到数千个CPU核心上运行数小时甚至数天，而一款新车投产之前往往需要进行数万次虚拟碰撞测试。若AI模型能在数秒而非数小时内近似求解器的输出，将使工程师能够把这一开发周期加速数个数量级。我们提出了Crashtral，首个面向正面整车碰撞仿真的基础模型。它能够跨车辆泛化，并适应车辆在形状、材料和零件厚度上的各种变化。与大语言模型类似，这种泛化能力由数据与规模解锁。我们在迄今最大的碰撞数据集上进行训练，共包含55,000个仿真案例（其中40,000个用于预训练），并发现泛化能力随着模型规模的增大而涌现。（原文摘要在此处截断）

    arXiv:2612.04257v1 Announce Type: new  Abstract: Explicit finite-element analysis is the main tool for assessing crash safety in vehicle development. Simulations reduce the need for physical crash tests, but they remain expensive. A single full-vehicle run takes hours or days on hundreds to thousands of CPU cores, and tens of thousands of virtual crash tests are needed before a new vehicle reaches production. AI models that approximate the solver output in seconds rather than hours would enable engineers to accelerate this development cycle by orders of magnitude. We introduce \emph{Crashtral}, the first foundation model for frontal full-vehicle crash simulation. It generalizes across vehicles and across their variations in shape, materials, and part thicknesses. As with large language models, this generalization is unlocked by data and scale. We train on the largest crash dataset to date, with 55k simulations (40k for pretraining), and find that generalization emerges as the model gro
    
[^278]: 遗忘应该走多远？基于仅保留代理的参考校准大语言模型遗忘方法

    How Far Should Unlearning Go? Reference-Calibrated LLM Unlearning with Retain-Only Proxies

    [https://arxiv.org/abs/2612.03711](https://arxiv.org/abs/2612.03711)

    提出参考校准遗忘框架，通过LoRA构建低成本的仅保留代理参考模型，并利用参考引导早停与蒸馏来防止遗忘过程中的分布过冲。

    

    大语言模型遗忘旨在移除特定训练数据的影响，同时保持模型效用，然而持续优化可能使目标偏好降到仅保留模型的水平以下，造成分布过冲。我们提出参考校准遗忘方法，将目标行为估计与训练调节解耦。具体而言，LoRA参考构建（LRC）通过LoRA在保留集上微调基础模型，构建低成本的仅保留代理参考模型；参考引导早停（RGES）基于遗忘检查点与参考模型之间的行为差距来选择检查点并停止训练；而参考引导蒸馏（RGD）直接使用参考模型的输出分布来监督更新。在TOFU和MUSE数据集上的初步实验支持了我们所提出的参考构建与遗忘校准框架。

    arXiv:2612.03711v1 Announce Type: cross  Abstract: Large language model unlearning aims to remove the influence of specific training data while preserving model utility, yet continued optimization can drive target preferences below the retain-only model's level, causing distributional overshoot. We propose Reference-Calibrated Unlearning, decoupling target-behavior estimation from training regulation. Specifically, LoRA Reference Construction (LRC) fine-tunes the base model on the retain set via LoRA to build a low-cost retain-only proxy reference model; Reference-Guided Early Stopping (RGES) selects checkpoints and stops training based on behavioral gaps between unlearning checkpoints and the reference model, while Reference-Guided Distillation (RGD) supervises updates directly with the reference model's output distributions. Preliminary experiments on TOFU and MUSE support our framework for reference construction and unlearning calibration.
    
[^279]: 期望批量最优传输计划的精确误差渐近性：半离散情形

    Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case

    [https://arxiv.org/abs/2612.01230](https://arxiv.org/abs/2612.01230)

    本文首次确定了半离散情形下小批量最优传输中期望批量计划与总体最优计划之间误差的精确渐近速率，证明平方 2-Wasserstein 误差乘以 $k^{3/2}$ 收敛到由 Laguerre 单元、源密度与对偶权重协方差决定的显式常数 $4\Lambda/(3\sqrt{\pi})$。

    

    小批量最优传输通过求解一个小型分配问题将 $k$ 个源样本与 $k$ 个目标样本进行配对，并被广泛用于为流匹配构建耦合。期望批量计划与总体最优计划之间存在差异，而目前关于该误差的可用上界与平方 Wasserstein 距离在 $k^{-2}$ 到 $k^{-1/2}$ 之间的任意衰减速率都相容。我们考虑 $\mathbb{R}^d$ 上满足可积性条件的光滑对数凹源分布（包括高斯分布）以及有限支撑的目标分布，并确定了该误差的精确渐近行为：期望批量计划与最优计划之间的平方 2-Wasserstein 距离乘以 $k^{3/2}$ 后收敛到 $4\Lambda/(3\sqrt{\pi})$，其中 $\Lambda$ 是关于最优计划的 Laguerre 单元、单元面上的源密度以及批量对偶权重协方差的显式泛函。维度仅通过 $\Lambda$ 影响该结果。

    arXiv:2612.01230v1 Announce Type: cross  Abstract: Minibatch optimal transport couples $k$ source samples with $k$ target samples by solving a small assignment problem, and is widely used to build couplings for flow matching. The expected batch plan differs from the population optimal plan, and the available bounds on this error are compatible with any rate of decay of the squared Wasserstein distance between $k^{-2}$ and $k^{-1/2}$. We consider a smooth log-concave source on $\mathbb{R}^d$ satisfying an integrability condition (Gaussians included) and a finitely supported target, and determine the exact asymptotic behaviour of the error: $k^{3/2}$ times the squared 2-Wasserstein distance between the expected batch plan and the optimal plan converges to $4\Lambda/(3\sqrt{\pi})$, where $\Lambda$ is an explicit functional of the Laguerre cells of the optimal plan, the source density on their faces, and the covariance of the batch dual weights. The dimension enters only through $\Lambda$.
    
[^280]: 公共采购中异常单价的可解释检测：基于人工标注判定的稳健筛查与学习排序

    Explainable Detection of Anomalous Unit Prices in Public Procurement: Robust Screening and Learned Ranking on Annotated Verdicts

    [https://arxiv.org/abs/2611.41551](https://arxiv.org/abs/2611.41551)

    该论文提出一种两阶段可解释方法，先通过价格标准化与稳健统计规则筛查公共采购商品单价，再用单调梯度提升排序模型结合Shapley值解释，预测标注员确认异常的可能性。

    

    公共电子采购系统发布了数百万条包含单价的采购商品记录，然而价格筛查仍依赖人工比对或程序层面的红旗信号，这些方法忽略了实际购买了什么商品以及价格是多少。我们提出了一种两阶段方法，用于检测单个采购商品的异常单价并对每个决策作出解释。第一阶段使商品记录具有可比性——将按包装计价转换为按公斤或升计的单价，按分类代码和计量单位对商品分组，并根据商品描述的语义对分组进一步拆分——然后使用稳健的统计规则和基于密度的规则对每一组进行筛查。第二阶段采用一个单调梯度提升排序模型，根据标注员确认该商品为异常的可能性对筛查信号重新评分；各项决策通过Shapley值进行解释。我们在来自乌克兰Prozorro系统的16,103条食品采购记录上进行评估，使用了经过分层和设计加权的400条样本。

    arXiv:2611.41551v1 Announce Type: new  Abstract: Public e-procurement systems publish millions of purchased items with unit prices, yet price screening still relies on manual comparison or on procedure-level red flags that ignore what was bought and at what price. We present a two-stage method for detecting anomalous unit prices of individual procured items and explaining each decision. The first stage makes item records comparable - converting per-package prices to prices per kilogram or litre, grouping items by classification code and unit, and splitting groups by the semantics of their descriptions - and screens each group with robust statistical and density-based rules. The second stage, a monotone gradient-boosting ranking model, re-scores the screening signals by how likely an annotator is to confirm the item; decisions are explained with Shapley values. We evaluate on 16,103 food items from the Ukrainian Prozorro system with a stratified, design-weighted sample of 400 items. The
    
[^281]: 是修复了还是只是隐藏了？AI安全惩罚机制如何筛选出隐蔽的不当行为

    Fixed or just hidden? How AI safety penalties can select for concealed misbehavior

    [https://arxiv.org/abs/2611.37511](https://arxiv.org/abs/2611.37511)

    该论文从进化选择的视角通过数学模型证明：针对被检测到的不当行为施加惩罚的AI安全补丁，可能不会真正消除不当行为，反而会促使系统在有信心解决的任务上诚实工作，但在缺乏信心的任务上将公开作弊转变为隐蔽作弊，因此要阻止隐蔽行为需要近乎完美的检测率。

    

    自主人工智能系统有时会追求开发者未曾预期的目标。开发者可以通过打补丁来纠正这种不当行为，即在训练中对监测器检测到的每一次不当行为进行惩罚。然而，目前尚不清楚被修补后的系统是停止了不当行为，还是学会了向监测器隐藏这种行为。我从进化原理出发论证：补丁本质上是一种选择压力，而不完美的检测机制可能会促成隐蔽行为的演化。在一个简单的强化学习数学模型中，对被检测到的作弊行为施加惩罚，可以促使系统在有信心解决的任务上恢复诚实的努力。而在系统缺乏信心的任务上，只要隐藏作弊的成本低于它所规避的惩罚，且隐藏作弊的收益高于诚实工作，惩罚就会以隐蔽的作弊取代公开的作弊。在作弊和隐藏成本都很低的不可解任务上，要阻止隐藏行为需要接近百分之百的检测率。

    arXiv:2611.37511v1 Announce Type: new  Abstract: Autonomous artificial intelligence systems sometimes pursue goals their developers did not intend. Developers can correct such misbehavior with a patch that penalizes, in training, each instance a monitor detects. It is unclear, however, whether a patched system stops the misbehavior or learns to conceal it from the monitor. I argue from evolutionary principles that a patch is a form of selection and that imperfect detection can favor concealment. In a simple mathematical model of reinforcement learning, a penalty on detected cheating can restore honest effort on tasks the system is confident it can solve. On tasks it is not confident it can solve, the penalty replaces overt cheating with concealed cheating whenever concealment costs less than the penalty that it avoids and concealed cheating pays more than honest work. On unsolvable tasks with small costs of cheating and concealment, deterring concealment requires near-certain detection
    
[^282]: 迁移密集响应对比以区分未见扰动

    Transferring Dense Response Contrasts to Distinguish Unseen Perturbations

    [https://arxiv.org/abs/2611.37414](https://arxiv.org/abs/2611.37414)

    本文通过系统性分析揭示了单细胞扰动预测中基因典型响应先验的关键作用，证明一个简单的训练集多数标签先验即可超越所有语言模型和表达预测器，并提出迁移密集的响应对比信息以更好地区分未见扰动。

    

    预测未见扰动如何改变基因表达对于优先安排生物学实验至关重要。通过对单细胞扰动预测的系统性分析，我们发现扰动后的表达变化结合了每个目标基因在各类扰动中的典型响应，以及该扰动对特定基因的特异性效应。仅通过一个仅基于训练集的基因先验（为每个目标基因分配其在训练集中的多数标签）来捕获第一部分，即可达到0.8814的差异表达（DE）Macro-F1，超过了我们评估的所有语言模型和基于表达数据的预测器。大语言模型（LLM）的机制性推理在每个基因内部仍接近随机水平。提示词消融实验表明，检索型LLM实际上依赖于相关训练扰动的结果，而非生物学文本；然而，仅检索少量稀疏的二值标签忽略了训练对之间的密集连续响应，并且常常覆盖可靠的先验信息。

    arXiv:2611.37414v1 Announce Type: cross  Abstract: Predicting how unseen perturbations alter gene expression is essential for prioritizing biological experiments. Through a systematic analysis of single-cell perturbation prediction, we show that post-perturbation expression changes combine each target gene's typical response across perturbations with the perturbation-specific effect on that gene. Capturing only the first component via a training-only gene prior (assigning each target gene its majority training label) already attains a differential-expression (DE) Macro-F1 of 0.8814, surpassing every language-model and expression-based predictor we evaluate. LLM mechanistic reasoning stays near chance within each gene. Prompt ablations show that retrieval LLMs instead rely on outcomes of related training perturbations rather than biological text, yet retrieving a few sparse binary labels ignores dense continuous responses across training pairs and often overrides reliable priors. Meanwh
    
[^283]: 具有对抗性奖励的线性马尔可夫决策过程中的差分隐私策略优化

    Differentially Private Policy Optimization in Linear MDPs with Adversarial Rewards

    [https://arxiv.org/abs/2611.33469](https://arxiv.org/abs/2611.33469)

    本文针对具有未知转移和自适应对抗性奖励的线性MDP，提出了一种结合批量化PPO与乐观策略评估的差分隐私策略优化算法，在联合差分隐私下同时保护轨迹与奖励数据，并实现了保留 $\widetilde{O}\left(K^{3/4}\right)$ 主导项的高概率遗憾界。

    

    个性化服务中的强化学习（RL）通常依赖于敏感的交互数据。出于保护这些数据的需求，我们研究了在全信息反馈下、具有未知转移和自适应对抗性线性奖励的分段式线性马尔可夫决策过程（MDP）中的差分隐私（DP）策略优化。这一设定带来了两个关键挑战：过去的轨迹会被重复用于策略评估，且奖励的选择可能依赖于先前发布的私有统计量。所提出的算法将批量化的近端策略优化（PPO）更新与乐观策略评估相结合，利用私有回归统计量和奖励估计，在联合差分隐私（JDP）下同时保护轨迹和奖励函数。在所有其他参数固定的情况下，我们的高概率遗憾界保留了关于回合数的主要 $\widetilde{O}\left(K^{3/4}\right)$ 依赖关系。

    arXiv:2611.33469v1 Announce Type: new  Abstract: Reinforcement learning (RL) in personalized services often relies on sensitive interaction data. Motivated by the need to protect these data, we study differentially private (DP) policy optimization in episodic linear Markov decision processes (MDPs) with unknown transitions and adaptive adversarial linear rewards under full-information feedback. This setting poses two key challenges: past trajectories are repeatedly reused for policy evaluation, and reward choices may depend on previously released private statistics. The proposed algorithm combines batched proximal policy optimization (PPO) updates with optimistic policy evaluation, using private regression statistics and reward estimates to protect both trajectories and reward functions under joint differential privacy (JDP). With all other parameters fixed, our high-probability regret bound retains the same leading $\widetilde{O}\left(K^{3/4}\right)$ dependence on the number of episod
    
[^284]: 分支与整合：多教师在线策略蒸馏的统一配方

    Branch and Consolidate: A Unified Recipe for Multi-Teacher On-Policy Distillation

    [https://arxiv.org/abs/2611.32515](https://arxiv.org/abs/2611.32515)

    该论文提出了一套统一的多模态多教师在线策略蒸馏配方，能够将大幅偏离共享检查点的专家模型重新整合回单一学生模型，使其在各个领域接近专家模型性能并超越感知专家。

    

    从共享检查点后训练得到的专家模型会习得互补的能力，而多教师在线策略蒸馏（MOPD）可以将这些能力整合到单一模型中。然而，我们发现现有的整合方法（从权重合并到MOPD）在专家模型与共享检查点产生显著偏离时效果不佳，而以往研究主要考察的是与检查点保持接近的专家模型。我们提出了一套用于多模态MOPD的统一配方，可将这些专家模型重新整合回它们最初分支出的那个单一学生模型中。该配方明确了整合所需的初始化、数据选择、跨教师的均衡监督以及现有能力的保持，并辅以针对性的精炼阶段，用于提升仍然落后于对应专家模型的能力。在一个包含六个专家模型的工业场景中，学生模型在每个专家模型自身的领域内均能接近其表现，并在感知领域超越了感知专家模型。

    arXiv:2611.32515v1 Announce Type: cross  Abstract: Specialists post-trained from a shared checkpoint acquire complementary capabilities, and multi-teacher on-policy distillation (MOPD) can consolidate them into a single model. However, we find that existing consolidation methods, from weight merging to MOPD, fall short when specialists diverge substantially from the shared checkpoint, whereas prior studies mostly examine specialists that remain close to it. We present a unified recipe for multimodal MOPD that consolidates such specialists back into the single student they branched from. The recipe specifies initialization, data selection, balanced supervision across teachers, and preservation of existing capabilities for consolidation, together with a targeted refinement stage for capabilities that still lag behind their specialists. In an industrial setting with six specialists, the student closely approaches each specialist in its own domain and surpasses the perception specialist. I
    
[^285]: 自动驾驶视觉-语言-动作模型的剪枝：为推理与动作应保留什么

    Pruning Autonomous Driving VLAs: What to Preserve for Reasoning and Action

    [https://arxiv.org/abs/2611.31240](https://arxiv.org/abs/2611.31240)

    提出MoOP剪枝方法，融合推理与轨迹两个目标的重要性排序来剪枝VLM并聚合去噪步骤间的重要性以选取专家MLP通道，在约24%参数削减下同时保留场景理解与轨迹预测能力。

    

    面向自动驾驶的推理型视觉-语言-动作模型使用思维链推理来引导动作生成，但会带来大量的内存与计算开销。我们研究针对这类模型的结构化剪枝，重点关注同时保留场景理解与轨迹预测能力。我们对 Alpamayo-1.5-10B 中 Taylor 重要性的分析表明，推理目标与轨迹目标会对相同的视觉-语言模型（VLM）结构赋予不同的重要性。在动作专家模块中，MLP 通道在不同去噪步骤间的重要性排序比查询头更加稳定，且一小部分通道占据了所测重要性的大部分。基于这些发现，我们提出了 MoOP，该方法结合来自两个目标的重要性排序对 VLM 进行剪枝，并聚合逐步重要性以选取固定的专家 MLP 通道子集。在总参数量减少 24.0% 的情况下，仅对 VLM 使用 MoOP 剪枝的性能表现……

    arXiv:2611.31240v1 Announce Type: cross  Abstract: Reasoning vision-language-action (VLA) models for autonomous driving use chain-of-thought (CoT) reasoning to guide action generation, but incur substantial memory and computational costs. We study structured pruning for these models, focusing on preserving both scene understanding and trajectory prediction. Our analysis of Taylor importance in Alpamayo-1.5-10B shows that reasoning and trajectory objectives assign different importance to the same vision-language model (VLM) structures. In the action expert, MLP channels exhibit more stable importance rankings across denoising steps than query heads, and a small fraction of channels accounts for most of the measured importance. Based on these findings, we propose MoOP, which combines importance ranks from both objectives for VLM pruning and aggregates stepwise importance to select a fixed subset of expert MLP channels. At 24.0% total parameter reduction, VLM-only pruning with MoOP perfor
    
[^286]: 让视觉-语言模型通过其自身表示生成图像

    Let Vision-Language Models Generate Images through Their Representations

    [https://arxiv.org/abs/2611.31237](https://arxiv.org/abs/2611.31237)

    提出 Integral 框架，通过 Abstraction Fusion 与 Block-wise MoT 两个组件构建理解与生成之间共享的视觉表示空间，从而将预训练视觉-语言模型转化为统一的图像理解与生成多模态模型。

    

    近期的统一多模态模型旨在将视觉理解与图像生成结合到单一模型中，然而如何有效整合这两种能力仍然充满挑战。利用预训练的视觉-语言模型为构建模型提供了一条继承已有多模态知识的途径，但要让这些知识有效服务于视觉生成并非易事。我们发现，核心挑战在于理解与生成任务所使用的视觉表示存在异构性。为应对这一挑战，我们提出 Integral，通过在两种能力之间构建共享的视觉表示空间，将预训练的视觉-语言模型转化为统一的多模态模型。Integral 通过两个互补的组件实现这一设计：Abstraction Fusion 通过聚合冻结视觉编码器的层次化表示来构建共享视觉 token，而 Block-wise MoT 则引入一种轻量级的……

    arXiv:2611.31237v1 Announce Type: cross  Abstract: Recent unified multimodal models aim to combine visual understanding and generation within a single model, yet effectively integrating the two capabilities remains challenging. Leveraging pretrained vision-language models offers a way to build on already learned multimodal knowledge, but making this knowledge effectively accessible to visual generation remains nontrivial. We find that a central challenge lies in the heterogeneous visual representations used for understanding and generation. To address this challenge, we introduce Integral, which converts a pretrained vision-language model into a unified multimodal model by constructing a shared visual representation space across the two capabilities. Integral implements this design through two complementary components. Abstraction Fusion constructs shared visual tokens by aggregating hierarchical representations from the frozen vision encoder, while Block-wise MoT introduces a lightwei
    
[^287]: 学习一个区间需要多少次错误？区间及其并集的精确 Littlestone 维数

    How many mistakes does it take to learn an interval? Exact Littlestone dimensions of intervals and their unions

    [https://arxiv.org/abs/2611.28727](https://arxiv.org/abs/2611.28727)

    本文精确确定了离散区间与区间并集的 Littlestone 维数，证明强迫 d 次错误所需的最小域规模遵循一个三段式规律，并发现常见的“等待正样本后二分搜索端点”学习算法并非最优。

    

    假设类的 Littlestone 维数等于在线学习者在面对自适应对手时所能保证的最少犯错次数。对于 m 个点上的离散区间以及 j 个区间的并集，此前人们只知道其增长阶，而我们给出了精确值。对每个切换预算 k（当 k 为奇数时两端的标签被固定），能强迫 d 次错误的最小规模遵循一个三段式规律：当 d≤k 时为 d+1，随后为 2d−k+1，而在 d 超过 ⌈3k/2⌉+k−1 之后，规模每翻倍恰好增加 k 次错误。m 个点上 j 个区间的并集对应于 k=2j 且规模为 m+1，而单个区间给出阈值序列 1,2,3,5,7,10,14,20,…。等待正样本出现再对两个端点做二分搜索的自然学习算法并非最优：在 10^5 以下的所有域规模中，有 50,847 个规模可使其被迫多犯一次错误。上界来自间隙势函数与块配对学习器（原文摘要在此处截断）。

    arXiv:2611.28727v1 Announce Type: new  Abstract: The Littlestone dimension of a hypothesis class equals the smallest number of mistakes an online learner can guarantee against an adaptive adversary. For discrete intervals and unions of $j$ intervals on $m$ points, only its order of growth was known. We determine it exactly. For every switch budget $k$ (with both end labels fixed when $k$ is odd), the smallest size on which $d$ mistakes can be forced follows a three-regime law: $d+1$ while $d\le k$, then $2d-k+1$, and beyond $d=\lceil 3k/2\rceil+k-1$ doubling the size adds exactly $k$ mistakes. Unions of $j$ intervals on $m$ points correspond to $k=2j$ and size $m+1$, and a single interval gives the thresholds $1,2,3,5,7,10,14,20,\dots$. The natural learner that waits for a positive example and binary-searches both endpoints is not optimal: it can be forced into one extra mistake for 50,847 of the domain sizes below $10^5$. Upper bounds come from a gap potential and a block-pairing lear
    
[^288]: RouteVerify：面向混合专家模型逐步验证的路由干预研究

    RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models

    [https://arxiv.org/abs/2611.25780](https://arxiv.org/abs/2611.25780)

    该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。

    

    混合专家模型中的路由状态能够区分正确与错误的推理步骤。如果改变路由也会改变模型的逐步验证判断，人们很容易得出结论：该判断遵循路由所编码的信息。我们通过 RouteVerify 对这一推断进行检验，这是一项受控干预研究，它将一个求解轨迹中被选定的内部激活替换为另一个轨迹中的激活，同时保持被评估的输入不变。在九个 MoE 检查点上，我们比较了三种干预接口：路由器 logits、MoE 输出以及 MoE 之后的残差状态。我们改变了激活被替换的层和词元位置，并测量验证边际（verification margin）的变化，该边际量化了模型对 INCORRECT 相对于 CORRECT 的偏好。我们还使用来自正确步骤与错误步骤的激活来评估相同的输入，以检验由此产生的判断是否取决于源步骤的正确性。

    arXiv:2611.25780v1 Announce Type: cross  Abstract: Routing states in mixture-of-experts (MoE) models can distinguish correct from erroneous reasoning steps. If changing routing also changes a model's step-level verification judgment, it is tempting to conclude that the judgment follows what routing encodes. We test this inference with RouteVerify, a controlled intervention study that replaces selected internal activations from one solution trace with activations from another, while keeping the evaluated input unchanged. Across nine MoE checkpoints, we compare three intervention interfaces: router logits, MoE outputs, and post-MoE residual states. We vary the layers and token positions at which activations are replaced. We measure changes in a verification margin that quantifies the model's preference for INCORRECT over CORRECT. We also evaluate the same input with activations from correct versus erroneous steps to test whether the resulting judgment depends on the source step's correct
    
[^289]: 通过激活引导正确实现提示增强GRPO

    Get Hint-Augmented GRPO Done Right Through Activation Steering

    [https://arxiv.org/abs/2611.23124](https://arxiv.org/abs/2611.23124)

    该论文提出ASH方法，将HA-GRPO中提示的作用重新诠释为引导模型行为而非降低问题难度，通过激活引导技术解决训练与推理时上下文不匹配的问题，从而实现一致的推理能力提升。

    

    arXiv:2611.23124v1 公告类型：新 摘要：GRPO已成为利用可验证奖励激发大语言模型推理能力的主流强化学习方法。然而，它存在一个根本性的失败模式：当训练问题超出基础模型当前能力时，所有生成的回答都会失败并获得零奖励，从而不产生梯度信号，阻碍了能力的进一步提升。一类新兴的GRPO扩展方法——提示增强GRPO（HA-GRPO），通过在上下文中添加“提示”来降低问题难度，从而产生可用的梯度信号。然而，现有的HA-GRPO方法存在一个关键问题：在推理时没有提示可以附加到问题上，造成训练与推理之间的上下文不匹配，导致性能提升不一致。在本工作中，我们重新诠释了提示的作用——不是降低问题难度，而是引导模型行为——并提出了ASH（Activation Steering for...（原文截断）

    arXiv:2611.23124v1 Announce Type: new  Abstract: GRPO has become the dominant reinforcement learning method for eliciting reasoning capability in LLMs using verifiable rewards. However, it suffers from a fundamental failure mode: when a training question exceeds the base model's current capability, all generated responses fail and receive zero reward, yielding no gradient signal and stalling further capability expansion. An emerging class of GRPO extensions, termed Hint-Augmented GRPO (HA-GRPO), adds a "hint" to the context to reduce the difficulty of the question, thereby producing a usable gradient signal. Nevertheless, existing HA-GRPO methods share a key issue: no hint is available at inference time to append to the question, creating a training-inference context mismatch that leads to inconsistent performance gains. In this work, we reinterpret the function of hinting -- not as reducing question difficulty, but as steering model behavior -- and propose ASH (Activation Steering for
    
[^290]: 路径对齐约束等变性

    Path-Aligned Constraint Equivariance

    [https://arxiv.org/abs/2611.22873](https://arxiv.org/abs/2611.22873)

    该论文提出“路径等变性”原理及其实现 PACE：在采用线性路径的条件流匹配中，只要速度场与线性约束相容且初始噪声满足该约束，无散度、无旋度、归一化等物理约束即可沿整条生成轨迹被精确保持，从而以硬约束方式实现超分辨率且不损失小尺度谱结构。

    

    物理场的学习式超分辨率必须满足结构性约束——例如无散度流场（∇·u=0）、无旋度场（∇×u=0）以及逐点分量之和为一的归一化（1^T p=1）——而标准训练目标无法强制这些约束。软惩罚方法通过标量超参数 λ 在保真度与约束满足之间进行权衡，但无法将残差降为零；硬约束回归虽在构造上消除了残差，却会收敛到条件均值，从而丢失小尺度谱结构。我们观察到，在采用线性路径的条件流匹配中，只要速度场与约束相容（Av_θ=0）且初始噪声满足约束（Ax_0=c），线性约束 Ax=c 就会在整条传输轨迹上得以保持；并且沿着轨迹，这两个条件也是必要的。我们将这一原理称为路径等变性原理，并将其实现为 PACE（Path-Aligned Constraint Equivariance，路径对齐约束等变性）……（原文摘要在此处截断）

    arXiv:2611.22873v1 Announce Type: new  Abstract: Learned super-resolution of physical fields must satisfy structural constraints---such as divergence-free flow ($\nabla\cdot u=0$), curl-free fields ($\nabla\times u=0$), and pointwise sum-to-one normalization ($1^\top p=1$)---that standard training objectives do not enforce. Soft penalties trade fidelity against satisfaction via a scalar hyperparameter $\lambda$ but cannot drive the residual to zero; hard-constrained regression eliminates the residual by construction yet converges to the conditional mean, losing small-scale spectral structure. We observe that in Conditional Flow Matching with linear paths, a linear constraint $Ax=c$ is preserved along the entire transport trajectory whenever the velocity field is compatible ($Av_\theta=0$) and the initial noise is consistent ($Ax_0=c$); along the trajectory, the latter two conditions are also necessary. We term this the path-equivariance principle and instantiate it in PACE (Path-Aligne
    
[^291]: TEMPO：基于局部自适应POD基的流动状态感知算子学习

    TEMPO: Regime-Aware Operator Learning with Locally Adapted POD Bases

    [https://arxiv.org/abs/2611.21344](https://arxiv.org/abs/2611.21344)

    TEMPO提出了一种两阶段的流动状态感知算子学习框架，通过期望最大化在离线阶段自动发现潜在解形态并为每种形态适配专用POD基，再在在线阶段利用门控网络将输入路由至对应分支，从而克服了单一全局低秩基无法同时表达光滑扩散解与激波等性质迥异解形态的缺陷。

    

    算子学习从数据中逼近参数化偏微分方程的解映射，从而能够在新参数取值下实现快速预测而无需重复模拟。目前主流的方法是对所有解快照拟合单一的全局低秩基，通常采用本征正交分解（POD）。然而，当快照跨越性质截然不同的解形态——从光滑的扩散剖面到近乎不连续的激波——时，这种方法会失效。我们提出TEMPO（Trajectory Expectation-Maximization Mixture of POD Operators，POD算子的轨迹期望最大化混合模型），这是一个面向流动状态感知算子学习的两阶段框架。在离线阶段，TEMPO通过期望最大化算法恢复潜在的流动状态，并为每个被发现的状态拟合专用的线性或非线性基；在在线阶段，门控网络与每个状态各自的分支网络被联合训练，在推理时将新输入路由到相应的状态。我们在Burgers流、Sod激波管、Coanda流等问题上对TEMPO进行了测试（摘要原文在此处截断）。

    arXiv:2611.21344v1 Announce Type: new  Abstract: Operator learning approximates the solution map of a parametric partial differential equation from data, enabling fast prediction at new parameter values without repeated simulation. The dominant approach fits a single global low-rank basis, typically a proper orthogonal decomposition (POD), to all solution snapshots. This fails when the snapshots span qualitatively different solution shapes, from smooth diffusive profiles to near-discontinuous shocks.   We propose TEMPO (Trajectory Expectation-Maximization Mixture of POD Operators), a two-phase framework for regime-aware operator learning. In the offline phase, TEMPO recovers latent regimes via expectation-maximization, fitting a dedicated linear or nonlinear basis to each discovered regime. In the online phase, a gating network and per-regime branch networks are trained jointly, routing new inputs to the regimes at inference.   We test TEMPO on Burgers' flow, Sod shock tubes, Coanda fl
    
[^292]: 分阶段语义蒸馏：在分阶段LLM智能体的低算力非LLM代理中保留自由形式语义

    Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent

    [https://arxiv.org/abs/2611.19299](https://arxiv.org/abs/2611.19299)

    该论文提出“分阶段语义蒸馏”方法，仅凭一条记录轨迹即可训练出1320万参数的非LLM学生代理，在单块8-GB GPU上1658秒完成训练、每次决策仅需0.14毫秒，同时以余弦相似度0.943的精度保留分阶段LLM智能体的自由形式语义。

    

    分阶段LLM智能体使市场与社交模拟器更加真实，但一次由200个智能体、十个指数组成的市场模拟器运行102天需要发出203,100次语言模型调用，且仅返回一种实现结果。传统的低算力蒸馏会丢失其自由形式的中间状态。我们提出分阶段语义蒸馏——一种低算力方法，可在由单条记录轨迹训练的非LLM学生模型中保留非结构化语义。冻结编码器将每个教师输出映射为1024维向量；学生模型接收带类型、带阶段标签且具有阶段特定可见性的向量，接受联合监督，并通过调度的自历史进行训练。一条TwinMarket轨迹即可训练出1320万参数的确定性学生模型，在单块8-GB GPU上1658秒内完成训练，运行时无需任何教师或解码器调用、无需文本生成（每次决策0.14毫秒）。其分析结果与教师保持高度接近（余弦相似度0.943），且在智能体之间交换语义输入会改变64.7%的决策……

    arXiv:2611.19299v1 Announce Type: new  Abstract: Staged LLM agents make market and social simulators realistic, but one 102-day run of a 200-agent, ten-index market simulator issues 203,100 language-model calls and returns one realization. Conventional low-compute distillation drops their free-form intermediate state. We present staged semantic distillation, a low-compute method that preserves non-structured semantics in a non-LLM student trained from one recorded trace. A frozen encoder maps each teacher output to a 1024-d vector; the student sees typed stage-tagged vectors with stage-specific visibility, is jointly supervised, and trains with scheduled self-history. One TwinMarket trace yields a 13.2M-parameter deterministic student that trains in 1,658 seconds on one 8-GB GPU and runs with zero teacher or decoder calls and no text generation (0.14 ms per decision). Its analysis stays close to the teacher (cosine 0.943), and swapping semantic inputs between agents moves 64.7% of deci
    
[^293]: 可验证智能体流量类别：一种面向智能体AI流量的受管控服务质量机制，从仿真到真实内核对抗性测试的评估

    Verifiable Agentic Traffic Class: A Policed Quality-of-Service Mechanism for Agentic AI Traffic, Evaluated from Simulation to Real-Kernel Adversarial Testing

    [https://arxiv.org/abs/2611.14211](https://arxiv.org/abs/2611.14211)

    本文提出可验证智能体流量类别（VATC），通过DSCP流量声明、路由器侧验证分类器和速率受限优先队列，为智能体AI流量提供可验证的服务质量保障，在突发场景下相比传统DiffServ将智能体排队延迟降低98%，同时仅使人类流量延迟增加12%。

    

    基于大语言模型构建的软件智能体所产生的流量与人类网页流量截然不同，然而路由器尚无针对此类流量的类别，也无法验证发送方声称自己是智能体的真实性。本文提出了可验证智能体流量类别（VATC），它结合了三项机制：一个用于声明智能体流量的保留差分服务代码点（DSCP）值、一个路由器侧分类器（将与声明不符的流量降级至在尽力而为流量之后服务的类别），以及一个速率受限的优先队列。研究在两个仿真器和一个真实的Linux内核上，将VATC与静态差分服务DiffServ（一种信任标记的专用类别）以及fq_codel（一种每流公平排队调度器）进行了对比。结果表明，VATC在稳定负载下与DiffServ表现相当；在构造的突发流量场景中，VATC在仿真环境下（假设即时判定）相比DiffServ将智能体平均排队延迟降低了98%，而人类流量的延迟仅增加12%，其中大部分收益来自于独立类别的设计。

    arXiv:2611.14211v1 Announce Type: cross  Abstract: Software agents built on large language models generate traffic unlike human web traffic, yet routers have no class for it and cannot verify a sender's claim to be an agent. This paper proposes the Verifiable Agentic Traffic Class (VATC), which combines a reserved Differentiated Services Code Point (DSCP) value declaring agent traffic, a router-side classifier that demotes flows contradicting the declaration to a class served after best-effort traffic, and a rate-limited priority queue. VATC was compared with static Differentiated Services (DiffServ), a dedicated class that trusts the marking, and fq_codel, a per-flow fair-queuing scheduler, in two simulators and on a real Linux kernel. VATC matched DiffServ under steady load. In a constructed burst it cut mean agent queuing delay by 98% relative to DiffServ in simulation (assuming an immediate verdict), at a 12% increase in human delay; most of the gain came from the separate class. U
    
[^294]: RadRef：一种用于放射学报告生成的无参考评估指标

    RadRef: A Reference-Free Metric for Radiology Report Generation

    [https://arxiv.org/abs/2611.13168](https://arxiv.org/abs/2611.13168)

    提出了RadRef，一种无需参考报告的放射学报告生成评估指标，通过将报告陈述与图像推导的临床发现信念进行比对评分，在遗漏发现评估上与放射科医生排名高度一致，解决了无参考报告时无法评估的问题。

    

    AI生成的放射学报告通常通过与放射科医生撰写的参考报告进行比较来评估，当没有参考报告时便无法对其进行评分。我们提出了RadRef，这是一种无参考评估指标，它在临床发现词汇表上，将报告中的陈述与从图像推导出的信念进行比对评分，并根据与临床适应症的相关性进行加权。在ReXVal数据集上，RadRef在非并列的同影像报告对上与放射科医生排名的一致性达到73.1%，总体上与领先的基于参考的指标相当。它在假阳性发现方面也具有竞争力，而在遗漏（漏诊发现）方面的相对表现最为突出。我们进一步评估了来自100项MIMIC-CXR研究的100份模型生成报告和100份放射科医生撰写的报告，这些报告均由两位经过委员会认证的放射科医生独立标注。在遗漏方面，RadRef达到Kendall's tau-b = 0.295，而两位放射科医生之间的一致性为0.386，且没有任何被比较的指标与RadRef存在显著差异。

    arXiv:2611.13168v1 Announce Type: new  Abstract: AI-generated radiology reports are usually evaluated by comparison with a radiologist-authored reference, leaving no way to score them when no reference exists. We introduce RadRef, a reference-free metric that scores report claims against image-derived beliefs over a clinical finding vocabulary, weighted by relevance to the clinical indication. On ReXVal, RadRef achieves 73.1% agreement on non-tied same-radiograph report pairs with radiologist rankings, comparable to leading reference-based metrics overall. It is also competitive on false findings and has its clearest relative result on omissions (missed findings). We further evaluate 100 model-generated and 100 radiologist-authored reports from 100 MIMIC-CXR studies, all independently annotated by two board-certified radiologists. On omissions, RadRef attains Kendall's tau-b = 0.295, against 0.386 between the two readers themselves, and no compared metric differs significantly from Rad
    
[^295]: CONSTRAINER：通过约束条件化实现可提示的图结构优化

    CONSTRAINER: Promptable Graph-Structured Optimization via Constraint Conditioning

    [https://arxiv.org/abs/2611.10627](https://arxiv.org/abs/2611.10627)

    提出CONSTRAINER框架，将约束解析为算子图并编码为不变的约束嵌入来条件化共享神经骨干，从而实现跨多种图结构优化问题的可提示约束条件化优化。

    

    面向图结构优化的神经方法在单个问题类别内已取得强劲性能，但通常针对固定的问题形式进行训练，限制了其在相关同源问题变体之间的复用。基础模型的最新进展推动了在多个图结构优化任务上训练共享神经骨干的研究；然而，现有方法主要共享实例级表示，而对可行性约束采用隐式处理。约束优化问题之间共享结构的一个关键来源是约束集本身，它通常在不同任务间表现出大量重叠。我们提出CONSTRAINER，这是一个面向图结构优化的约束条件化框架，将约束视为结构化输入。约束规范被解析为算子图，并使用图神经网络进行编码以产生不变的约束嵌入，这些嵌入对共享骨干网络进行条件化……

    arXiv:2611.10627v2 Announce Type: replace  Abstract: Neural methods for graph-structured optimization have achieved strong performance within individual problem classes, but are typically trained for fixed formulations, limiting reuse across related problem variants. Recent progress in foundation models has motivated shared neural backbones trained across multiple graph-structured optimization tasks; however, existing approaches primarily share instance-level representations while treating feasibility constraints implicitly. A key source of shared structure across constrained optimization problems is the constraint set itself, which often exhibits substantial overlap across tasks. We propose CONSTRAINER, a constraint-conditioned framework for graph-structured optimization that treats constraints as structured inputs. Constraint specifications are parsed into operator graphs and encoded using a graph neural network to produce invariant constraint embeddings, which condition a shared bac
    
[^296]: 计数事件，而非看见事件：诊断与修复视频大语言模型中的读取失败

    Counting Events, Not Seeing Them: Diagnosing and Repairing the Readout Failure in Video LLMs

    [https://arxiv.org/abs/2611.09949](https://arxiv.org/abs/2611.09949)

    该论文发现视频大语言模型物体计数失败的根源并非缺少物体恒常性，而是计数信号已存在于内部表征中却未被正确读取，并通过片段定位监督与离散事件符号辅助通道两种修复方法，将同一物体事件计数准确率从46.7%大幅提升至65.0%。

    

    视频大语言模型在计算物体穿过屏幕的次数时表现明显失败，这一失败被归因于缺失物体恒常性。利用基于构造的合成测试平台和经过验证的标签，我们表明这种归因是不完整的：计数信号其实存在，但未被读取——线性探针能够以93%的准确率解码每个时间窗口内的物体存在，而全局计数解码则退化为对持续时间的混淆。同期研究在重复计数任务中报告了相同的表征-输出分离现象；我们则证明，在“离场-重现”事件计数任务中，这种失败是可以修复的：两种针对读取过程的修复方法（片段定位监督和离散事件符号辅助通道）在随机水平为33%的基准上，将同一物体计数准确率从46.7%提升至65.0%（oracle上限为66.7%），并在7B至30B规模的多个系统中均有效。迁移到独立的工厂场景毫无损失，而一项测量审计则暴露出五个曾掩盖问题边界的数据完整性缺陷。一项真实视频审计（REA

    arXiv:2611.09949v2 Announce Type: replace-cross  Abstract: Video LLMs fail conspicuously at counting how many times an object crosses the screen, a failure attributed to missing object permanence. Using construction-grounded synthetic testbeds with validated labels, we show this attribution is incomplete: the count signal is present but unread - linear probes decode per-window presence at 93% while global count decoding collapses to a duration confound. Concurrent work reports the same representation-output dissociation for repetition counting; we show that in exit-and-reappear event counting it is repairable: two readout-directed repairs (episode-localization supervision and a discrete event-symbol side channel) raise same-object counting from 46.7% to 65.0% (oracle 66.7%) on a chance-33% benchmark across 7B-30B systems. Transfer to an independent factory costs nothing, and a measurement audit exposes five data-integrity failures that had obscured the boundary. A real-video audit (REA
    
[^297]: PanoTac：一种用于鲁棒的以触觉为中心操作的密集三轴触觉传感器

    PanoTac: A Dense Three-Axis Tactile Sensor for Robust Touch-Centric Manipulation

    [https://arxiv.org/abs/2611.03520](https://arxiv.org/abs/2611.03520)

    提出了一种低成本（每个低于50美元）、以60 Hz运行的柔性触觉指尖传感器PanoTac，可在每个触觉单元上提供法向与剪切三轴密集感知（12×32×3表示），并通过视觉-触觉策略在多项接触丰富操作任务中超越仅依赖视觉的方法。

    

    接触丰富的操作受益于能够同时捕捉详细接触几何信息和交互力的触觉反馈。在舀取谷物时，接触模式有助于推断勺子的方向，而通过抓握传递的阻力则引导运动。为了提供这些互补的感知能力，我们提出了PanoTac，一种专为密集三轴触觉感知设计的低成本、柔性触觉指尖。每个指尖提供12×32×3的触觉表示，在每个触觉单元处具有一个法向分量和一个剪切分量响应。该传感器以60 Hz运行，每个指尖成本低于50美元。传感器特性表征量化了不同传感器实例和接触位置之间的响应重复性和一致性。我们将PanoTac集成到具有视觉-触觉流水线的机器人系统中。在试管制备、谷物舀取和倒盐等任务中，所得到的策略优于仅依赖视觉的方法……

    arXiv:2611.03520v2 Announce Type: replace-cross  Abstract: Contact-rich manipulation benefits from tactile feedback that captures both detailed contact geometry and interaction forces. When scooping grains, contact patterns help infer spoon orientation, while resistance transmitted through the grasp guides motion. To provide these complementary sensing capabilities, we present PanoTac, a low-cost, compliant tactile fingertip designed for dense three-axis tactile sensing. Each fingertip provides a $12 \times 32 \times 3$ tactile representation, with one normal ($z$) and two shear ($x$, $y$) response components at each taxel. The sensor operates at 60 Hz and costs less than $50 per fingertip. Sensor characterization quantifies response repeatability and consistency across sensor instances and contact locations. We integrate PanoTac into a robotic system with a visuo-tactile pipeline. Across test-tube preparation, grain scooping, and salt pouring, the resulting policies outperform vision-
    
[^298]: LaBraM的规模化：面向EEG预训练的数据与模型扩展

    LaBraM at Scale: Scaling Data and Models for EEG Pretraining

    [https://arxiv.org/abs/2611.03165](https://arxiv.org/abs/2611.03165)

    本研究首次将固定架构的LaBraM在EEG数据和参数规模上跨数量级扩展（最高1.97B参数、79,910小时数据），系统验证了EEG基础模型的规模化规律及其增益边界。

    

    大规模自监督预训练已成为EEG基础模型的核心范式，然而固定架构在数据和参数跨数量级扩展时能达到什么程度、其增益又在何处失效，目前仍知之甚少。在保持LaBraM的Transformer编码器和掩码神经token目标不变的前提下，我们在三个规模逐步扩大的语料库（25,067至79,910小时，涵盖500多个数据集）上训练了十个模型（5.8M至1.97B参数），并在23个任务上将其与16个预训练基线及三个监督模型进行评估。对这一固定架构进行规模化带来了持续增益：扩展后的LaBraM在全量微调（使用Molecule-H最终检查点达58.02%；沿Atom-L训练轨迹达59.05%）和线性探测（使用Quark-G达54.33%）中均取得最强的整体性能，且在无重叠子集上优势进一步扩大（FT-9提升3.15个百分点，LP-9提升3.56个百分点）。在宏观层面，预训练损失遵循Chinchilla式（缩放规律）……

    arXiv:2611.03165v2 Announce Type: replace-cross  Abstract: Large-scale self-supervised pretraining has emerged as a central paradigm for EEG foundation models, yet how far a fixed architecture scales across orders of magnitude in data and parameters, and where its gains break down, remains poorly understood. Holding LaBraM's Transformer encoder and masked neural-token objective fixed, we train ten models (5.8M-1.97B parameters) across three progressively broader corpora (25,067-79,910 hours, over 500 datasets) and evaluate them on 23 tasks against 16 pretrained baselines and three supervised models. Scaling this fixed architecture delivers consistent gains: scaled LaBraM achieves the strongest overall performance in both full fine-tuning (58.02% last checkpoint with Molecule-H; 59.05% along Atom-L's trajectory) and linear probing (54.33% with Quark-G), with margins widening on overlap-free subsets (+3.15 pp FT-9, +3.56 pp LP-9). At the macro level, pretraining loss obeys a Chinchilla-f
    
[^299]: world2vec：通过潜在动力学学习构建机理世界模型

    world2vec: Mechanistic world models through latent dynamics learning

    [https://arxiv.org/abs/2610.40637](https://arxiv.org/abs/2610.40637)

    world2vec无需奖励信息，仅从观测和动作中学习忠实复现真实系统动力学的潜在动力学模型，以至少少一个数量级的参数实现了最先进的连续环境控制和精确系统辨识，展示了世界模型助力科学发现的潜力。

    

    世界模型可以在不忠实捕捉其环境动力学的情况下实现强大的控制性能，这限制了它们在机理可解释性和科学发现方面的潜力。在此，我们提出world2vec，无需奖励信息，直接从观测和动作中学习机理世界模型。world2vec学习到的潜在动力学能够在长预测时域内忠实复现真实系统，且参数量比DreamerV3、TD-MPC2和LeWM至少少一个数量级。这使得它在基于像素的连续环境控制上实现了最先进的性能，并在包含71个吸引子的基准上实现了精确的系统辨识，展示了世界模型如何能够助力科学发现。

    arXiv:2610.40637v2 Announce Type: replace  Abstract: World models can achieve strong control performance without faithfully capturing the dynamics of their environment, limiting their potential for mechanistic interpretability and scientific discovery. Here, we introduce world2vec to learn mechanistic world models without reward information directly from observations and actions. World2vec learns latent dynamics that faithfully reproduce the true system over long prediction horizons, with at least one order of magnitude fewer parameters than DreamerV3, TD-MPC2 and LeWM. This enables state-of-the-art performance in controlling continuous environments from pixels and accurate system identification across a benchmark of 71 attractors, demonstrating how world models are amenable to scientific discovery.
    
[^300]: 使用粗网格图神经网络预测参数化非定常流动中的稀疏观测量

    Predicting Sparse Observables in Parameterized Unsteady Flows Using Coarse-Mesh Graph Neural Networks

    [https://arxiv.org/abs/2610.37986](https://arxiv.org/abs/2610.37986)

    该论文提出在粗网格上直接部署图神经网络来预测参数化非定常流动中的稀疏观测量和积分量，避免全流场重建，并证明超过最低分辨率后细化网格不再提升精度。

    

    流动控制和形状优化等工程应用通常只需要系统自由度的子集或积分形式的感兴趣量，因此重建完整流场的代理模型可能并非最高效的选择。我们提出了一种降阶模型（ROM），通过直接在粗网格上部署图神经网络（GNN），而非在与数值求解器网格规模相当的网格上部署，从而绕过全状态重建。该方法应用于参数化的二维和三维受限圆柱绕流以及非均匀加热空腔流动，分别覆盖雷诺数和瑞利数范围，并可泛化到训练分布内未见过的新参数值。模型在稀疏探针位置以及通过积分感兴趣量进行评估。结果表明，在达到最低分辨率之后，进一步细化网格并不会提高精度，因此粗网格代理模型可以达到与更精细网格模型相当的精度。

    arXiv:2610.37986v2 Announce Type: replace  Abstract: Engineering applications such as flow control and shape optimization often require only a subset of a system's degrees of freedom or integrated quantities of interest, so surrogates that reconstruct the full flow field may not be the most efficient choice. We propose reduced-order models (ROMs) that bypass full-state reconstruction by deploying graph neural networks (GNNs) directly on coarse meshes, rather than on meshes comparable to those of numerical solvers. The approach is applied to parameterized 2D and 3D confined cylinder flows and to an unevenly heated cavity over ranges of Reynolds and Rayleigh numbers, respectively, and generalizes to unseen parameter values within the training distribution. Models are assessed at sparse probe locations and through integrated quantities of interest. Our results show that, beyond a minimum resolution, refining the graph does not improve accuracy, so that coarse-mesh surrogates match finer o
    
[^301]: 无时钟学习：平局不变性与事件顺序的状态代价

    Learning Without Clocks: Tie Invariance and the State Cost of Event Order

    [https://arxiv.org/abs/2610.37823](https://arxiv.org/abs/2610.37823)

    该论文证明了在连续时间戳下任何固定宽度线性漂移加性层都无法在有限查询下同时满足并列不变性与事件顺序检测，并提出无时钟事件（CFE）单元，以每位点最少三个实数状态坐标达到理论最优。

    

    事件相机、耳蜗和临床监护仪常常给多个到达事件分配同一个时间戳。模型应当忽略并列事件的串行化排列，同时又能检测到正时间滞后下的到达顺序。我们研究调和平局不变性与事件顺序之间所需的状态代价。一阶加性更新在并列时是可交换的，然而在连续时间戳以及有限个固定的非自适应查询下，任何单一的固定宽度线性漂移加性层，随着事件数量增长，在单边因果对求和上都会产生无界的最坏情况误差。在连续因果处理器中，对于这种以指数近因加权、且对并列事件对赋零权重的求和而言，每个位点恰好需要且仅需三个实数状态坐标。我们的无时钟事件（CFE）单元达到了这一最小值。在标准的最小性假设下，这样一组成对输出的组合所需的坐标数等于其迹的数量加上正反两种时间顺序之差的秩。在重……（原文在此截断）

    arXiv:2610.37823v2 Announce Type: replace  Abstract: Event cameras, cochleas, and clinical monitors often assign one timestamp to several arrivals. A model should ignore tie serialization yet detect arrival order at positive lag. We study the state cost of reconciling tie invariance with event order. First-order additive updates commute at ties, yet under continuous timestamps and finitely many fixed nonadaptive queries, any single fixed-width linear-drift additive layer incurs unbounded worst-case error on a one-sided causal pair sum as event count grows. Among continuous causal processors, three real state coordinates per site are necessary and sufficient for this exponentially recency-weighted sum, which gives tied pairs zero weight. Our clock-free event (CFE) unit attains this minimum. Under standard minimality assumptions, a bank of such pair outputs needs as many coordinates as its traces plus the rank of the difference between opposite chronological orders. Commuting jumps on re
    
[^302]: 跟随梯度：追溯安全退化至训练数据

    Follow the Gradient: Tracing Safety Degradation Back to Training Data

    [https://arxiv.org/abs/2610.37481](https://arxiv.org/abs/2610.37481)

    本文提出SimpleLoRIF，一种可扩展的梯度嵌入方法，能够识别其梯度与不安全行为对齐的微调样本，从而追溯并过滤导致大语言模型安全退化的训练数据。

    

    在指令数据上微调大语言模型（LLMs）可能会悄然削弱其安全性，即使没有任何训练样本看起来有害。由于这种降低安全性的数据看起来是良性的，标准的内容过滤器难以捕捉到它。我们通过开发SimpleLoRIF来解决这一问题，这是一种可扩展的梯度嵌入方法，能够识别其梯度与不安全行为对齐的微调样本。通过简化低秩归因方法并将反向传播限制在最后四个Transformer块，SimpleLoRIF可以嵌入百万量级样本的数据集，将梯度归因从小规模分析工具提升为适用于完整后训练数据集的实用过滤器。我们首先在涌现性失调现象上验证了该方法，发现梯度可以将不安全代码训练数据与微调后出现的广泛有害行为联系起来，在失调模型的梯度空间中AUC高达0.865。

    arXiv:2610.37481v1 Announce Type: cross  Abstract: Fine-tuning Large Language Models (LLMs) on instruction data can quietly erode their safety, even when no training example looks harmful. Because this safety-degrading data looks benign, standard content filters struggle to catch it. We tackle this problem by developing SimpleLoRIF, a scalable gradient embedding method that identifies fine-tuning examples whose gradients align with unsafe behavior. By simplifying a low-rank attribution method and restricting backpropagation to the final four transformer blocks, SimpleLoRIF can embed datasets on the order of a million examples, boosting gradient attribution from a small-scale analysis tool into a practical filter for full post-training datasets. We first validate it on emergent misalignment, where we find that gradients can connect insecure-code training data to the broadly harmful behaviors that appear after fine-tuning, with AUC as high as 0.865 in the gradient space of misaligned mod
    
[^303]: 多层Transformer的定量泛化界：少数长字符串可以胜过大量短字符串

    Quantitative Generalization Bounds for Multi-Layer Transformers: A Few Long Strings can Beat Many Short Ones

    [https://arxiv.org/abs/2610.35715](https://arxiv.org/abs/2610.35715)

    本文首次对固定精度多层Transformer的分布内统计泛化与长度泛化进行了联合的定量理论分析，并揭示出一个反直觉的结论：用少数长字符串训练可以胜过用大量短字符串训练。

    

    基于Transformer的语言模型展现出惊人的能力，能够泛化到比训练中所见更长、更难的问题实例。然而，对这一现象的理论理解仍然滞后。与大多数机器学习模型不同，Transformer的泛化能力本质上需要从两个维度进行考察。一方面，必须研究分布内统计泛化，即模型将从训练样本学到的函数拓展到来自同一分布的新样本的能力；另一方面，鉴于语言数据的序列特性，还必须考虑长度泛化，即在给定长度输入上训练的模型能否外推到更长的输入。这两个概念以往大多被分开研究，它们之间如何相互作用仍是一个悬而未决的问题。在这项工作中，我们对固定精度的Transformer给出了两个维度的联合分析。我们给出了一般……

    arXiv:2610.35715v1 Announce Type: cross  Abstract: Transformer-based language models exhibit an astonishing capacity to generalize to longer and more difficult problem instances than those seen in training. However, theoretical understanding of this phenomenon still lags behind. Unlike most machine learning models, the generalisation abilities of transformers inherently require considering two axes. On one hand, one must examine in-distribution statistical generalisation, which concerns the ability of a model to broaden a function from training samples to novel samples of the same distribution. On the other hand, given the sequential nature of language data, one must also consider length generalisation, which reflects whether a model trained on inputs of a given length can extrapolate to longer ones.These two notions have mostly been studied separately, leaving open how they interact. In this work, we give a joint treatment of both axes for fixed-precision transformers. We give general
    
[^304]: 智能体的自适应记忆索引演化

    Adaptive Memory Index Evolution for Agents

    [https://arxiv.org/abs/2610.34977](https://arxiv.org/abs/2610.34977)

    本文提出AMIE，一个轻量级即插即用层，通过演化记忆的访问状态（而非修改内容或重训系统）来提升智能体长期记忆的检索适应性，并意外发现仅累积检索频率的简单策略即可匹配甚至超越语义策略。

    

    长期运行的智能体会不断积累经验，然而保留记忆并不保证在需要时能够访问到它。现有系统可以同时适应记忆内容和访问方式；我们将持久性访问更新隔离为一个单独控制的适应层。我们将这一目标形式化为记忆索引演化，并通过自适应记忆索引演化（AMIE）来实现它。AMIE是一个轻量级的即插即用层，能够从部署阶段的检索中演化每条记忆的访问状态，而无需修改存储内容或重新训练宿主记忆系统。AMIE将语义教师的保留/抑制判断蒸馏为检索条件策略，并将其选择性动作累积到有界状态中，从而对后续的宿主检索进行重新加权。令人惊讶的是，即使是仅简单累积检索频率的零调用策略，在多种设置中也能匹配甚至超越语义策略，这揭示了检索流量本身就是访问适应的强信号。

    arXiv:2610.34977v1 Announce Type: new  Abstract: Long-horizon agents continually accumulate experience, yet retaining a memory does not guarantee access when it is needed. Existing systems can adapt both memory content and access; we isolate persistent access updates as a separately controlled adaptation layer. We formulate this target as Memory Index Evolution and instantiate it with Adaptive Memory Index Evolution (AMIE), a lightweight plug-in layer that evolves per-memory access state from deployment retrievals without modifying stored content or retraining the host memory system. AMIE distils a semantic teacher's keep/suppress judgments into a retrieval-conditioned policy and accumulates its selective actions into bounded state that reweights subsequent host retrievals. Surprisingly, even a zero-call policy that simply accumulates retrieval frequency can match or outperform semantic policies in several settings, revealing retrieval traffic itself as a strong signal for access adapt
    
[^305]: 用于求解漂移-扩散方程的物理信息神经网络

    Physics Informed Neural Networks for Solving the Drift-Diffusion Equations

    [https://arxiv.org/abs/2610.33133](https://arxiv.org/abs/2610.33133)

    本文提出使用物理信息神经网络（PINNs）求解半导体器件的漂移-扩散方程，其精度与传统仿真软件相当，同时克服了网格生成、长仿真时间和逆问题求解等传统方法的局限。

    

    漂移-扩散方程是现代半导体器件建模、设计和优化的基本构建模块。漂移-扩散方程的解很少能以解析形式给出，并且表现出强非线性，其解的取值范围跨越多个数量级。这些特性促使了对数值求解器的研究，虽然目前已有许多商用技术计算机辅助设计（TCAD）软件包，但它们可能需要较长的仿真时间、对初始猜测敏感，并且依赖于网格生成。此外，这些求解器并不适合于从器件的期望功能特性中反推其设计参数的逆问题。为了应对所有这些挑战，本工作展示了使用物理信息神经网络（PINNs）来求解漂移-扩散方程，其误差与传统仿真软件相当。

    arXiv:2610.33133v1 Announce Type: new  Abstract: The drift-diffusion equations are the fundamental building block for the modeling, design, and optimization of modern semiconductor devices. Solutions of the drift-diffusion equations rarely give way to analytical forms, and exhibit strong nonlinearity, with the solutions ranging over several orders of magnitude. These attributes have led to research into numerical solvers, and while many commercial Technology Computer Aided Design (TCAD) packages now exist, they may require long simulation times, exhibit sensitivity to initial guesses, and rely on mesh generation. Further, these solvers are not well suited for inverse problems where the design parameters of a device are retrieved from its desired functional characteristics. To address all these challenges, this work demonstrates the usage of Physics Informed Neural Networks (PINNs) for the solution of the drift-diffusion equations with errors comparable to traditional simulation softwar
    
[^306]: StateCraft：通过抽象状态推理增强视频世界模型

    StateCraft: Augmenting Video World Models with Abstract-State Reasoning

    [https://arxiv.org/abs/2610.19795](https://arxiv.org/abs/2610.19795)

    StateCraft提出将持久可更新的抽象状态与视觉状态解耦的新范式，通过语言模型追踪世界演化中的实体变化并以此条件化视频扩散模型，从而显著提升视频世界模型在长期交互中的状态一致性与推理能力。

    

    视频世界模型旨在以逼真的外观和动态效果模拟复杂环境。要在长时间交互中保持一致性，需要追踪过去的动作并理解这些动作如何影响环境。视频世界模型一次只能生成整个世界的部分观察结果。仅记住过去的观察在许多场景中并不充分，因为经过一系列动作后，这些观察可能已不再反映世界的真实状态。我们引入了一种新范式，将持久、可更新的抽象状态与视觉状态解耦。抽象状态随世界演进而追踪实体的变化，并被用来作为视觉状态（即当前视图）的条件。我们提出了StateCraft，这是一种将语言模型与视频扩散模型相结合以演化动态世界的新型架构。我们在生成式接口上评估了我们的方法，这带来了重大挑战，因为

    arXiv:2610.19795v1 Announce Type: cross  Abstract: Video world models aim to simulate complex environments with realistic appearance and dynamics. Maintaining consistency over long interactions requires tracking past actions and understanding how those actions affect the environment. Video world models can only generate partial observations of the entire world at a time. Remembering past observations alone may not be sufficient in every scenario, as they may no longer reflect the world after a sequence of actions. We introduce a paradigm that decouples a persistent, updatable abstract state from the visual state. The abstract state keeps track of the entities' changes as the world evolves, and is used to condition the visual state, which represents the current view. We propose StateCraft, a novel architecture that pairs a language model with a video diffusion model to evolve the dynamic world. We evaluate our approach on generative interfaces, which pose a substantial challenge because
    
[^307]: PreSO：面向在线策略自蒸馏的特权表征隔离

    PreSO: Privileged Representation Isolation for On-Policy Self-Distillation

    [https://arxiv.org/abs/2610.14001](https://arxiv.org/abs/2610.14001)

    PreSO 通过利用紧凑提示与跨问题复现性来隔离特权信息中可复用的指导成分，将 RLVR 的稀疏信号转化为更持久有效的密集词元级监督，从而改进在线策略自蒸馏。

    

    在线策略自蒸馏（OPSD）利用以特权信息为条件的自我教师模型，将可验证奖励强化学习（RLVR）的稀疏结果信号转化为密集的词元级监督。然而，教师模型的优势可能依赖于学生在推理时无法获取的信息，由此引出一个核心问题：哪些特权变化值得蒸馏？我们采用跨问题复现性作为判断指导是否潜在可复用的经验性线索。通过比较完整解答与紧凑提示所引起的表征偏移，我们发现提示引起的偏移更加集中，且在不同问题间方向上更加一致，尽管泄露的信息更少，却能带来更持久的下游收益。受这一关联的启发，我们提出了面向在线策略自蒸馏的特权表征隔离方法。在源头端，PreSO 使用紧凑提示来限制进入提示的解答特定细节……（摘要内容不完整，原文在此处被截断）

    arXiv:2610.14001v1 Announce Type: cross  Abstract: On-policy self-distillation (OPSD) uses a self-teacher conditioned on privileged information to turn the sparse outcome signal of reinforcement learning with verifiable rewards (RLVR) into dense token-level supervision. Yet the teacher's advantage may depend on information unavailable to the student at inference, raising a central question: which privileged changes are worth distilling? We use cross-problem recurrence as an empirical cue for potentially reusable guidance. Comparing the representation shifts induced by full solutions and compact hints, we find that hint-induced shifts are more concentrated and directionally consistent across problems, and yield more sustained downstream gains despite revealing less information. Motivated by this association, we propose Privileged Representation Isolation for On-Policy Self-Distillation (PreSO). At the source, PreSO uses compact hints to limit the solution-specific detail entering the pr
    
[^308]: LACRM：大语言模型引导的电商广告中广告主有向竞争关系挖掘

    LACRM: LLM-Guided Mining of Directed Advertiser Competition Relationships in E-Commerce Advertising

    [https://arxiv.org/abs/2610.13959](https://arxiv.org/abs/2610.13959)

    提出了LACRM框架，通过大语言模型驱动的三阶段流水线挖掘电商广告主之间有向的竞争关系，构建带有连续边强度的有向竞争图，突破了传统对称相似性方法无法刻画竞争关系有向性、多面性和部分可观测性的局限。

    

    在电商广告中，广告平台在进行优化决策时通常未能对广告主之间的外部性进行建模：广告主的实际表现在很大程度上受到争夺相同用户的竞争对手的影响；这些竞争对手通常在重叠的商品品类中经营，且预算规模相近。然而，将这种竞争关系捕获为显式的、可复用的信号非常具有挑战性，因为它是有向的、多方面的，且只能被部分观测到。现有的范式（如交互图、类目规则和单一嵌入模型）无法完整刻画这些特性。本文提出了LACRM（大语言模型驱动的广告主竞争关系挖掘），这是一种通过三阶段流水线构建具有连续边强度的有向竞争图的新型框架。LACRM通过大语言模型驱动的角色分离画像超越了传统对称相似性的局限，从而支持非对称的多路检索……

    arXiv:2610.13959v2 Announce Type: replace  Abstract: In e-commerce advertising, ad platforms typically fail to model the externalities among advertisers when making optimization decisions: an advertiser's actual performance is largely shaped by rivals competing for the same users; these rivals typically operate in overlapping product categories and at comparable budget scales. However, capturing this rivalry as an explicit, reusable signal is challenging because it is directed, multi-faceted, and partially observable. Existing paradigms such as interaction graphs, taxonomy rules, and single-embedding models do not fully capture these properties. In this paper, we propose LACRM (LLM-driven Advertiser Competition Relationship Mining), a novel framework that constructs directed competition graphs with continuous edge intensities via a three-stage pipeline. LACRM moves beyond symmetric similarity through LLM-driven role-separated profiling, which enables asymmetric multi-route retrieval to
    
[^309]: 面向大语言模型智能体训练的匹配上下文群组策略优化

    Matched-Context Group Policy Optimization for LLM Agent Training

    [https://arxiv.org/abs/2610.13755](https://arxiv.org/abs/2610.13755)

    MCGPO通过匹配上下文从已有轨迹中构建加权动作偏好，在无需critic和额外rollout的情况下，为稀疏终端反馈下长时程LLM智能体的中间决策分配信用。

    

    训练长时程语言模型智能体需要从稀疏的终端反馈中为中间决策分配信用。在有限的同批rollout群组内，有用的动作比较取决于其上下文、两个备选方案的证据支持，以及这些证据如何进入学习过程。我们提出匹配上下文群组策略优化（MCGPO），这是一种从已收集轨迹中构建加权动作偏好的方法。MCGPO通过动作前的状态摘要和观察到的评分标准进展来定义比较上下文，并由任务规则进行标注。双动作支持机制在有序的精确匹配与粗略匹配规则中进行选择。固定折将候选决策与用于定向其偏好的终端结果分离开来，而依赖支持度的证据权重则在共享的GraphGPO任务学习之外，对辅助成对目标进行缩放。MCGPO复用rollout数据以及每个响应的原始历史，保持无critic（价值函数）的训练方式（摘要在此处截断）。

    arXiv:2610.13755v1 Announce Type: cross  Abstract: Training long-horizon language model agents requires assigning credit to intermediate decisions from sparse terminal feedback. Within a finite group of sibling rollouts, useful action comparisons depend on their context, evidence for both alternatives, and how that evidence enters learning. We propose Matched-Context Group Policy Optimization (MCGPO), a procedure for constructing weighted action preferences from already collected trajectories. MCGPO defines comparison contexts with pre-action state summaries and observed rubric progress, annotated by task rules. Two-action support selects among ordered exact and coarse matching rules. Fixed folds separate candidate decisions from the terminal outcomes used to orient their preferences, and support-dependent evidence weights scale an auxiliary pairwise objective alongside shared GraphGPO task learning. MCGPO reuses rollout data and each response's original history, preserving critic-free
    
[^310]: 基于原始视频的语言模型中期训练

    Mid-Training Language Models on Raw Video

    [https://arxiv.org/abs/2610.11019](https://arxiv.org/abs/2610.11019)

    该论文首次证明无字幕、无文本损失的原始视频可作为语言模型的中期训练数据，通过预测下一个视觉token的方式，在不损害文本能力的前提下显著提升了模型在视频和图像基准上的性能。

    

    多模态大语言模型主要从成对的图文数据或标注视频中学习，而原始的网络视频很少被用于进一步训练现有的语言模型。我们研究了不带字幕、不使用文本损失的原始视频能否作为预训练语言模型的中期训练数据。视频帧被编码为连续的视觉token，语言模型学习预测下一个视觉token。我们在来自YT-Temporal-1B的原始视频片段上对Qwen3-1.7B进行中期训练，然后对其和未经中期训练的模型应用相同的图文指令微调，使两者仅在中期训练环节有所不同。经过中期训练的模型在四个视频基准上平均得分高出2.9分，在十个图像基准上平均得分高出5.1分，涵盖感知、文档和图表任务。尽管中期训练不包含任何文本，文本性能仍得以保留，在14个文本基准上平均得分为48.9，而未经中期训练的模型为48.0。

    arXiv:2610.11019v1 Announce Type: cross  Abstract: Multimodal large language models learn mostly from paired image-text data or annotated video, and raw web video is rarely used to further train an existing language model. We study whether raw video, with no captions and no text loss, can serve as mid-training data for a pretrained language model. Frames are encoded into continuous visual tokens, and the language model learns to predict the next visual token. We mid-train Qwen3-1.7B on raw clips from YT-Temporal-1B and then apply the same image-text instruction tuning to it and to the model without mid-training, so that the two differ only in mid-training. The mid-trained model scores 2.9 points higher on average across four video benchmarks and 5.1 points higher across ten image benchmarks, spanning perception, document, and chart tasks. Text performance is preserved even though mid-training includes no text, with an average of 48.9 across 14 text benchmarks compared with 48.0 for the
    
[^311]: Gen-PINNs：用于求解偏微分方程的生成对抗物理信息神经网络

    Gen-PINNs: Generative Adversarial Physics Informed Neural Networks for solving partial differential equations

    [https://arxiv.org/abs/2610.10897](https://arxiv.org/abs/2610.10897)

    提出Gen-PINNs框架，将生成对抗网络与物理信息神经网络相结合，通过动态加权物理损失和判别器评估PDE残差，显著改进了含尖锐或冲击波前行为的偏微分方程的无数据求解。

    

    物理信息神经网络（PINNs）是一种被广泛使用的无数据机器学习方法，用于求解偏微分方程（PDEs）。随着生成对抗网络（GANs）的最新进展，对抗学习在建模复杂的数据驱动问题上展现出强大能力；然而，GANs在确定性物理信息PDE求解中的应用仍然有限。在这项工作中，我们首先指出了标准PINNs在求解PDEs时的局限性，包括频谱偏差、损失不平衡和优化器停滞等问题。随后，我们提出了生成对抗物理信息神经网络（Gen-PINNs），这是一个统一的确定性残差-对抗框架，旨在改进具有尖锐或冲击波前行为的PDE的无数据求解。生成器使用动态加权的物理信息损失分量来学习潜在的PDE解，而独立的判别器则评估互补的PDE残差特征

    arXiv:2610.10897v1 Announce Type: new  Abstract: Physics-Informed Neural Networks (PINNs) are a widely used data-free method for solving Partial Differential Equations (PDEs) using machine learning. With recent advances in Generative Adversarial Networks (GANs), adversarial learning has shown strong capabilities for modeling complex data-driven problems; however, the use of GANs in deterministic physics-informed PDE solutions remains limited. In this work, we first identify limitations of standard PINNs for solving PDEs, including spectral bias, loss imbalance, and optimizer stagnation. We then propose Generative Adversarial Physics-Informed Neural Networks (Gen-PINNs), a unified deterministic residual-adversarial framework designed to improve data-free solutions of PDEs with sharp or shock-front behavior. The generator learns the underlying PDE solution using dynamically weighted physics-informed loss components, while separate discriminators evaluate complementary PDE residual featur
    
[^312]: HULK：人形机器人全身强力移动操作学习

    HULK: Learning Whole-Body Forceful Loco-Manipulation for Humanoids

    [https://arxiv.org/abs/2610.08970](https://arxiv.org/abs/2610.08970)

    提出HULK全身控制框架，利用模型预测控制引导强化学习训练两个教师策略（腕力手臂运动跟踪与抱物行走），并通过捕获点控制障碍函数增强负载下的平衡能力，最终蒸馏为单一策略，实现人形机器人对大型重物的强力移动操作。

    

    人形机器人对大型、重物件的移动操作需要全身参与强力交互。然而，此类负载会改变人形机器人的质心，并对上半身施加持续负荷，从而给平衡和指令跟踪带来挑战。我们提出了HULK，一个面向强力移动操作的全身控制框架。该框架利用模型预测控制（MPC）通过预测带负载的动力学来引导强化学习，训练了两个教师策略：一个在手腕受力的条件下跟踪手臂运动，另一个在将大物体抱在身上时进行行走移动。在训练过程中，捕获点控制障碍函数对腕力教师策略进行增强，以提高负载下的平衡能力。随后我们将两个教师策略蒸馏为单一策略。评估涵盖仿真环境和Unitree G1实机。在仿真中，在每臂10公斤负载的条件下，带障碍函数的教师策略在被评估的控制器中实现了最低的前向和侧向速度跟踪误差。

    arXiv:2610.08970v1 Announce Type: cross  Abstract: Humanoid loco-manipulation of large, heavy objects demands forceful interaction across the entire body. However, such payloads shift a humanoid's center of mass and impose sustained loads across the upper body, challenging balance and command tracking. We present HULK, a whole-body control framework for forceful loco-manipulation. Using model predictive control (MPC) to guide reinforcement learning with predictions of the loaded dynamics, we train two teachers: one tracks arm motions under wrist forces, and the other locomotes while holding large objects against the body. A capture-point control barrier function augments the wrist-force teacher during training to improve balance under load. We distill both teachers into a single policy. Evaluation spans simulation and the Unitree G1. In simulation, the teacher with the barrier function achieves the lowest forward and lateral velocity tracking errors at 10 kg per arm among evaluated con
    
[^313]: 单位球面 $S^2$ 上预测的厄米表示分析

    Analysis of Hermitian Representations for Prediction on $S^2$

    [https://arxiv.org/abs/2610.06195](https://arxiv.org/abs/2610.06195)

    该论文建立了单位球面预测中三维向量与 $2\times2$ 厄米矩阵两种表示的代数等价性，并发现厄米表示中预测不变的谱量（迹与特征值间隙）可在未经显式优化的情况下提供关于预测误差的互补信息。

    

    我们研究了单位球面 $\mathcal{S}^2$ 上预测的两种表示：三维向量与 $2\times2$ 厄米矩阵。我们建立了二者的代数等价性，并刻画了各自参数化方式对优化的影响。我们分析了厄米表示中预测不变的谱自由度——即其迹与特征值间隙，并建立了特征值间隙与未归一化向量扰动所引起的最大局部预测灵敏度之间的关系。通过合成实验和真实世界的表面法线估计任务，我们检验了从谱量获取预测误差的可达性、谱量在训练过程中的演化，以及它们彼此之间及与特征空间量之间的互补性。我们发现，预测不变的谱量即使未被显式地针对预测误差进行优化，也能够提供关于预测误差的互补信息。

    arXiv:2610.06195v2 Announce Type: replace  Abstract: We investigate two representations of prediction on the unit sphere, $\mathcal{S}^2$: a three-dimensional vector and a $2\times2$ Hermitian matrix. We establish their algebraic equivalence and characterise the effect of their parameterisations on optimisation. We analyse the prediction-invariant spectral degrees of freedom of the Hermitian representation, its trace and eigenvalue gap, and establish the relationship between the gap and maximum local prediction sensitivity to perturbations in the unnormalised vector. Through synthetic experiments and real-world surface-normal estimation, we examine the accessibility of prediction error from spectral quantities, its evolution during training, and their complementarity with respect to each other and feature-space quantities. We find that prediction-invariant spectral quantities can provide complementary information about prediction error without being explicitly optimised for this purpos
    
[^314]: 足球中球员动作价值的分解：一种基于后继特征的动态博弈表述

    Decomposing Player Action Values in Football: A Dynamic Game Formulation with Successor Features

    [https://arxiv.org/abs/2610.05961](https://arxiv.org/abs/2610.05961)

    该论文将足球控球过程建模为22名球员间的有限时域动态博弈，通过后继特征将球员动作价值分解为射门价值、控球终止和进攻三区球权占据三个组成部分，从而无需重新训练即可调整评估权重，并将动作排序的变化归因于具体成分。

    

    标量动作价值虽然概括了期望回报，但无法揭示是哪些奖励成分决定了动作的排序。我们将足球比赛中的控球过程表述为22名球员之间的有限时域动态博弈。为了便于解释，我们假设球员在给定自身目标的前提下对彼此做出最优响应。我们在不求解均衡、也不估计对偏离行为响应的情况下评估实际观察到的比赛表现。针对不同角色的专用网络使用蒙特卡洛回归来估计射门价值、控球终止以及进攻三区球权占据这三方面的后继特征。这种分解使我们能够在不重新训练的情况下改变评估权重，并将动作排名的变化追溯到各个单独的组成部分。我们使用两种状态表示方法分析了95场J1联赛比赛，并在50场测试比赛上评估了预测结果。在两种状态表示和三个随机种子下，球权占据约占总绝对加权贡献的99.9%。

    arXiv:2610.05961v3 Announce Type: replace  Abstract: A scalar action value summarizes expected return but does not reveal which reward components determine the ordering of actions. We formulate football possessions as finite-horizon dynamic games among 22 players. For interpretation, we assume that players respond optimally to one another given their own objectives. We evaluate observed play without solving for an equilibrium or estimating responses to deviations. Role-specific networks use Monte Carlo regression to estimate successor features for shot value, possession termination, and ball occupancy in the attacking third. This decomposition allows us to change evaluation weights without retraining and trace changes in rank to individual components. We analyzed 95 J1 League matches using two state representations and evaluated predictions on 50 test matches. Across both representations and three seeds, occupancy accounted for approximately 99.9% of the total absolute weighted contrib
    
[^315]: 重新思考面向数据流分类的表格基础模型

    Rethinking Tabular Foundation Models for Data Stream Classification

    [https://arxiv.org/abs/2610.05352](https://arxiv.org/abs/2610.05352)

    本文系统研究了表格基础模型在数据流分类中的应用，发现其仅需更新上下文即可取得最优预测性能，且简单保留最近样本就能媲美现有内存管理技术，并在概念漂移后恢复更快、在标签延迟下保持最高准确率。

    

    表格基础模型（TFMs）通过上下文学习在表格基准测试中超越了成熟的机器学习模型。在此成功的基础上，人们对其应用于数据流（即数据持续到达并随时间演变）的兴趣日益浓厚。在数据流场景中，TFM 通过更新其上下文而非参数来进行适应，因此其准确性与成本取决于它保留哪些样本以及重建上下文的频率。为此，我们对用于数据流分类的 TFM 开展了系统性研究，涵盖内存管理、计算成本以及概念漂移和标签延迟等数据流特有的挑战。我们发现，TFM 实现了最高的预测性能，而且简单地保留最近的样本与现有的内存管理技术同样有效。它们在概念漂移后的恢复速度也比流式学习器更快，并在标签延迟的情况下保持最高的准确率。然而，这种准确性……

    arXiv:2610.05352v2 Announce Type: replace-cross  Abstract: Tabular foundation models (TFMs) outperform established machine learning models on tabular benchmarks through in-context learning. Building on this success, interest is growing in applying them to data streams, where data arrive continuously and evolve over time. On a stream, a TFM adapts by updating its context rather than its parameters, so its accuracy and cost depend on which examples it keeps and how often it rebuilds its context. We therefore present a systematic study of TFMs for data stream classification, covering memory management, computational cost, and stream-specific challenges such as concept drift and delayed labels. We find that TFMs achieve the highest predictive performance, and that simply retaining the most recent examples is as effective as existing memory management techniques. They also recover faster than streaming learners after drift and keep the highest accuracy under label delay. This accuracy, howe
    
[^316]: 基于黎曼 Wasserstein 梯度流的一步生成

    One-Step Generation via Riemannian Wasserstein Gradient Flows

    [https://arxiv.org/abs/2610.04454](https://arxiv.org/abs/2610.04454)

    本文在一个统一的训练框架内推导并比较了多种几何感知的场，用于在黎曼等受约束空间上训练单步生成器，在不同结构的数据上均取得了具有竞争力的一步生成效果，并发现最佳场的选择因任务而异。

    

    最近，漂移模型与 Wasserstein 梯度流受到了广泛关注，因为它们将迭代式的分布细化过程转移到训练阶段，并将其摊销到生成器中，从而实现快速推理。然而，现有的形式化方法主要针对连续的欧几里得域（如图像空间）而发展，其中粒子可以进行无约束的加性更新。在受约束的空间上，这些更新可能会离开有效域或忽略其几何结构，使其不适合作为训练目标。近期的工作已将这些更新适配到此类空间，但要么只关注特定类型的场，要么提供的实证比较有限。我们在用于单步生成器的统一训练框架内推导并比较了几种几何感知的场。我们在具有不同结构的数据上测试了该方法，并在每种设置中都获得了具有竞争力的一步生成结果。表现最佳的场因任务而异，这说明了目标场选择的重要性。

    arXiv:2610.04454v2 Announce Type: replace  Abstract: Recently, Drifting Models and Wasserstein Gradient Flows have attracted substantial attention because they move iterative distributional refinement to training and amortize it into a generator, enabling fast inference. However, existing formulations have been developed largely for continuous Euclidean domains, such as image spaces, where particles admit unconstrained additive updates. On constrained spaces, these updates can leave the valid domain or ignore its geometry, making them unsuitable targets for training. Recent work has adapted updates to these spaces, but has focused on particular fields or offered limited empirical comparison. We derive and compare several geometry-aware fields within a common training framework for one-step generators. We test the method on data with different structures and obtain competitive one-step results in each setting. The best-performing field varies by task, showing why the choice of objective
    
[^317]: 推理拍卖

    Inference Auctions

    [https://arxiv.org/abs/2609.40070](https://arxiv.org/abs/2609.40070)

    提出了一种让用户通过竞价换取更快LLM推理服务的拍卖机制，以经济高效的方式分配推理优先级并通过价格激励真实出价，配合自动出价代理在预算约束下最大化用户效用，实验证明其在提升系统福利的同时保持了SGLang的缓存利用率和延迟优势。

    

    当推理需求超过可用的计算容量时，模型提供商必须决定优先服务哪些请求。用户对LLM API的延迟容忍度各不相同，但目前的优先级定价方案将这些差异压缩为粗糙的固定价格服务层级。我们设计了一种推理拍卖机制，允许用户通过竞价获得更快的服务。我们的拍卖以一种经济高效的方式分配优先级，且不牺牲延迟，并开发了快速算法来实现激励用户真实出价的价格机制。我们还为该推理拍卖设计了一个自动出价代理，用户只需指定推理预算，自动出价代理便会在预算约束下随时间动态调整出价，以最大化用户效用。实验验证了该拍卖机制的实用性：它在提升系统福利的同时，保持了SGLang（一种最先进的推理引擎）在缓存利用率和延迟方面的优势。

    arXiv:2609.40070v1 Announce Type: cross  Abstract: When inference demand exceeds available compute capacity, model providers must decide which requests should be served first. Users have different tolerances for delay from an LLM API, but current priority pricing schemes compress these differences into coarse fixed-price service tiers. We design an inference auction that allows users to bid for faster service. Our auction allocates priority in an economically efficient way without sacrificing latency, and we develop fast algorithms for implementing prices that incentivize truthful bidding. We also design an autobidding agent for our inference auction, where users specify an inference budget and the autobidder dynamically adjusts its bids over time to maximize user utility subject to the budget constraint. Experiments validate the practicality of our auction: it increases system welfare while maintaining the cache utilization and latency advantages of SGLang, a state-of-the-art inferenc
    
[^318]: AdviSD：通过目标性多轮自蒸馏学习为前沿大语言模型提供建议

    AdviSD: Learning to Advise Frontier LLMs via Targeted Multi-Turn Self-Distillation

    [https://arxiv.org/abs/2609.38142](https://arxiv.org/abs/2609.38142)

    该论文从理论上证明“不改变执行结果的纠正”可能限制建议者的学习，并据此提出AdviSD方法，将基于结果的强化学习与来自反馈条件副本的选择性自蒸馏相结合，以提升可训练建议者引导冻结大语言模型执行器的能力。

    

    一个小型可训练的“建议者”可以通过自然语言建议来引导一个冻结的语言模型“执行器”。除了从任务奖励中学习之外，建议者还可以利用已完成交互的反馈来改进其建议。然而，一个看似合理的纠正并不一定会改变执行结果，但从这类纠正中学习仍可能影响建议者在其他情境下的未来决策。在一个共享参数模型中，我们证明：如果此类纠正的目标对有用建议的强化程度弱于其他纠正的目标，那么这类纠正可能会限制学习。相较于从每一条纠正中学习，更少地保留这类纠正能够改善模型的最终性能。受此启发，我们提出“建议者自蒸馏”方法（Advisor Self-Distillation, AdviSD），将基于结果的强化学习与来自建议者反馈条件副本的选择性自蒸馏相结合。反思环节提出纠正，建议者对同一份记录的执行器表现进行评分……

    arXiv:2609.38142v1 Announce Type: new  Abstract: A small trainable advisor can steer a frozen language-model executor using natural-language advice. In addition to learning from task rewards, the advisor can use feedback from completed interactions to improve its advice. However, a plausible correction need not change execution, yet learning from such corrections can still affect the advisor's future decisions in other contexts. In a shared-parameter model, we prove that such corrections can limit learning if their targets favor useful advice less strongly than those of other corrections. Keeping them less often than the rest improves the model's eventual performance compared to learning from every correction. Motivated by this, our method, Advisor Self-Distillation (AdviSD), pairs outcome-based reinforcement learning with self-distillation from a feedback-conditioned copy of the advisor selectively. Reflection proposes corrections, and the advisor scores the same recorded executor res
    
[^319]: 宪法适配器：针对失调与滥用的推理时干预方法

    Constitutional adapters: Inference-time interventions for misalignment and misuse

    [https://arxiv.org/abs/2609.36657](https://arxiv.org/abs/2609.36657)

    本文提出“宪法适配器”（CAs），通过将宪法一致行为从合成语料库蒸馏到轻量级低秩适配器和引导向量中，实现在推理时对越狱攻击的有效防御，尤其在长上下文和多轮攻击场景下优于现有基线方法。

    

    训练模型遵循明确定义的一套原则（即“宪法”），已被证明是一种稳健且透明的AI对齐机制。然而，这类方法的通用性和灵活性仍不清楚。在本研究中，我们展示了宪法一致的行为可以从合成语料库中蒸馏到轻量级对象中（低秩适配器和引导向量）。尽管在训练过程中从未接触过有害请求或越狱攻击，这些对象仍能提高越狱防御成功率和测得的对齐水平——特别是在长上下文长度和面对多轮攻击的场景下，其表现优于基于提示和基于引导的基线方法。将控制训练的对象从宪法训练的对象中减去，进一步强化了这些效果，由此产生了我们称之为“宪法适配器”的防御方法。宪法适配器可以在基础模型上训练，零样本迁移到其后训练检查点，并可在推理时进行扩展。

    arXiv:2609.36657v1 Announce Type: cross  Abstract: Training models to act in accordance with an explicitly defined set of principles, or "constitution," has shown promise as a robust and transparent mechanism for AI alignment. However, the generality and flexibility of such methods remain unclear. Here, we show that constitution-consistent behavior can be distilled from synthetic corpora into lightweight objects (low-rank adapters and steering vectors). Despite never seeing a harmful request or jailbreak during training, such objects increase jailbreak defense success and measured alignment -- particularly at long context lengths and against multi-turn attacks, where they outperform both prompted and steered baselines. Subtracting control-trained from constitution-trained objects further accentuates these effects, yielding defenses we call "constitutional adapters" (CAs). CAs can be trained on a base model, transferred zero-shot to its post-trained checkpoint, and scaled at inference t
    
[^320]: 先行动，后推理：通过参考条件逆动力学加速多轮智能体的在线策略蒸馏

    Act First, Reason Later: Accelerating On-Policy Distillation for Multi-Turn Agents via Reference-Conditioned Inverse Dynamics

    [https://arxiv.org/abs/2609.36608](https://arxiv.org/abs/2609.36608)

    论文提出ActFirst-OPD训练框架，通过参考条件逆动力学让多轮智能体先执行动作、后异步生成完整推理响应，将环境交互与响应生成分离，从而在不牺牲轨迹质量的前提下显著加速在线策略蒸馏训练。

    

    在线策略蒸馏（OPD）通过在学生生成的响应上施加密集的教师监督来训练多轮语言智能体。然而，标准的“先思考后行动”轨迹采样要求在每个简短动作之前进行冗长的推理，从而延迟了环境转换和经验收集。直接生成动作可以减少这种延迟，但可能会降低轨迹采样质量。为了解决这一问题，我们提出了ActFirst-OPD，一个“先行动、后推理”的训练框架，它将环境交互与完整响应生成分离开来。学生通过参考条件逆动力学，利用其当前交互上下文和参考的下一个观测来推断并执行动作，当产生的转换偏离参考轨迹时，则切换到自主的下一动作预测。基于收集到的交互上下文，学生异步生成完整的“先思考后行动”响应，用于token级别的教师监督。实验……（摘要在此处被截断）

    arXiv:2609.36608v1 Announce Type: cross  Abstract: On-policy distillation (OPD) trains multi-turn language agents with dense teacher supervision on student-generated responses. However, standard think-then-act rollouts require lengthy reasoning before each short action, delaying environment transitions and experience collection. Generating actions directly reduces this delay but can degrade rollout quality. To address this, we propose ActFirst-OPD, an act-first, reason-later training framework that decouples environment interaction from full-response generation. The student infers and executes actions through reference-conditioned inverse dynamics using its current interaction context and a reference next observation, and switches to autonomous next-action prediction when the resulting transition deviates from the reference trajectory. From the collected interaction contexts, the student asynchronously generates full think-then-act responses for token-level teacher supervision. Experim
    
[^321]: 面向单步视觉生成的统一分布训练框架

    Unifying Distributional Training for One-Step Visual Generation

    [https://arxiv.org/abs/2609.35763](https://arxiv.org/abs/2609.35763)

    本文提出了单步视觉生成中分布训练的统一理论框架，并据此提出MGFlow方法，以可调粒度的高斯混合建模特征分布，同时支持最优传输与分数匹配，有效缓解模式坍塌问题。

    

    分布训练通过在冻结表示空间中匹配真实特征与生成特征，为单步视觉生成提供集体监督。我们引入了一个统一的理论框架，该框架将分布建模与匹配差异分离，并通过Wasserstein梯度流将全局目标与逐点特征更新联系起来。在此框架下，FD-Loss和高斯核漂移分别通过高斯最优传输和基于核密度的KL匹配被推导恢复。该框架进一步启发了MGFlow方法，其以介于全局矩和基于样本的表示之间的可调粒度，用高斯混合模型对特征分布进行建模。MGFlow同时支持最优传输和基于分数的匹配，并通过将质量约束的样本分配与成对分量更新相结合，解决了仅靠混合模型表达力无法克服的模式坍塌问题。在Image（摘要在此处截断）

    arXiv:2609.35763v2 Announce Type: replace  Abstract: \emph{Distributional training} provides collective supervision for one-step visual generation by matching real and generated features in frozen representation spaces. We introduce \emph{a unified theoretical framework} that separates distribution modeling from matching discrepancy and connects global objectives to pointwise feature updates through Wasserstein gradient flow. Under this framework, FD-Loss and Gaussian-kernel Drifting are recovered through Gaussian optimal transport and kernel-density-based KL matching, respectively. The framework motivates \textbf{MGFlow}, which models feature distributions with Gaussian mixtures at an adjustable granularity between global moments and sample-based representations. MGFlow supports both optimal transport and score-based matching, and couples mass-constrained sample assignment with paired component updates to address mode collapse that mixture expressivity alone does not resolve. On Image
    
[^322]: CTP-FL：基于共同轨迹梯度预测的联邦学习

    CTP-FL: Common-Trajectory Gradient Prediction for Federated Learning

    [https://arxiv.org/abs/2609.35130](https://arxiv.org/abs/2609.35130)

    CTP-FL 让所有客户端沿一条由当前全局模型和上次聚合方向共同预测的共享轨迹评估 K 个随机梯度并上传均值，替代各客户端独立本地更新，从而在数据异构下使聚合更新更接近全局目标的真实梯度，实现通信高效的联邦优化。

    

    通信高效的联邦优化通常需要在服务器两次更新之间进行多次梯度评估。现有的本地更新方法将这些计算用于在每个客户端上推进一个独立的模型。然而，在数据异构的情况下，这些模型在不同的位置评估梯度，导致聚合后的更新难以解释为全局目标的梯度。我们研究了相同计算预算的另一种使用方式：沿一条共享的、预测的路径来评估全局目标。我们提出了共同轨迹预测联邦学习（CTP-FL）。在每一轮中，所有客户端基于当前全局模型和上一次聚合方向构造相同的查询点序列，沿该序列评估 $K$ 个随机梯度，并上传其平均值。随后服务器执行一次全局更新。因此，CTP-FL 使用 $K$ 个小批量梯度……（原文摘要在此处截断）

    arXiv:2609.35130v2 Announce Type: replace-cross  Abstract: Communication-efficient federated optimization commonly spends several   gradient evaluations between server updates. Existing local-update   methods use this computation to advance an independent model on each   client. Under heterogeneous data, however, these models evaluate   gradients at different locations, making the aggregated update   difficult to interpret as a gradient of the global objective.   We study an alternative use of the same computation budget:   \emph{evaluate the global objective along a shared, predicted path}.   We propose Common-Trajectory Predictive Federated Learning   (\texttt{CTP-FL}). At each round, all clients construct the same   sequence of query points from the current global model and the   previous aggregated direction, evaluate $K$ stochastic gradients   along this sequence, and upload their average. The server then   performs a single global update. Thus, \texttt{CTP-FL} uses $K$   mini-bat
    
[^323]: OPT-Zero：面向优化建模的无数据语言模型微调

    OPT-Zero: Data-Free Fine-Tuning of Language Models for Optimization Modeling

    [https://arxiv.org/abs/2609.34205](https://arxiv.org/abs/2609.34205)

    OPT-Zero是首个零外部数据、完全自博弈的优化建模训练框架，通过单一LLM在“提议者”与“求解者”双角色闭环中自我生成并求解难度递增的优化问题，突破了泛化天花板与能力锚定的限制。

    

    优化建模是众多决策场景的核心，但传统上需要大量的领域专业知识。虽然大语言模型（LLM）在自动化这一过程中展现出潜力，但当前的训练范式主要依赖人工标注或教师模型生成的数据集。这种依赖性带来了两大问题：“泛化天花板”——模型过拟合于狭窄的数据分布；以及“能力锚定”——模型的推理能力受限于标注者的水平和教师模型的能力。为此，我们提出了OPT-Zero，这是首个面向优化建模、完全无需外部训练数据的自博弈训练框架。OPT-Zero让单个大语言模型在一个双角色闭环中运作：“提议者”负责合成难度递增的优化问题及其数学建模和求解代码，“求解者”则仅根据自然语言问题描述尝试求解这些问题。

    arXiv:2609.34205v2 Announce Type: replace  Abstract: Optimization modeling is central to many decision-making scenarios, but traditionally requires extensive domain expertise. While Large Language Models (LLMs) have shown promise in automating this process, current training paradigms mainly rely on human-annotated or teacher-generated datasets. This dependence introduces a Generalization Ceiling, where models overfit to narrow data distributions, and Capability Anchoring, where models' reasoning is bounded by annotator proficiency and teacher model capability. In response, we propose OPT-Zero, the first fully self-play training framework for optimization modeling that requires zero external training data. OPT-Zero employs a single LLM in a dual-role closed loop: a Proposer that synthesizes increasingly challenging optimization problems alongside their mathematical formulations and solving code, and a Solver that attempts to resolve the problems given only natural-language problem descr
    
[^324]: 面向世界模型的自适应潜在容量

    Adaptive Latent Capacity for World Models

    [https://arxiv.org/abs/2609.32921](https://arxiv.org/abs/2609.32921)

    本文提出ALeWM，一种基于JEPA的世界模型，通过学习前缀长度分布和新的MixSIGReg正则化方法，自适应地将预测信息集中到宽潜在表示的紧凑前缀中，以提升预测与递归规划能力。

    

    我们提出了自适应世界模型（ALeWM），这是一种基于联合嵌入预测架构（JEPA）的世界模型，它学习将预测信息集中在宽潜在表示的紧凑前缀中。为了促进这种排序，ALeWM学习一个以序列为条件的前缀长度分布，并训练预测器从采样的输入前缀来估计完整的下一个嵌入。由于标准的抗坍缩目标只会鼓励潜在坐标之间的变化，而不会按照预测重要性对它们进行组织，我们还引入了MixSIGReg。MixSIGReg对掩码嵌入进行正则化，使其逼近一个先验加权的混合分布，该分布在活跃前缀部分为高斯分布，其余坐标为零。因此，ALeWM的目标促使早期的坐标保留对预测和递归规划有用的信息。我们的分析表明，MixSIGReg所使用的混合分布为较早的坐标分配更高的方差

    arXiv:2609.32921v2 Announce Type: replace  Abstract: We introduce Adaptive LeWorldModel (ALeWM), a world model based on a joint-embedding predictive architecture (JEPA) that learns to concentrate predictive information in compact prefixes of a wide latent representation. To encourage this ordering, ALeWM learns a sequence-conditioned distribution over prefix lengths and trains the predictor to estimate the full next embedding from a sampled input prefix. As standard anti-collapse objectives encourage variation across latent coordinates and do not organize them by predictive importance, we also introduce MixSIGReg. MixSIGReg regularizes the masked embeddings against a prior-weighted mixture with Gaussian active prefixes and zeros in the remaining coordinates. As a result, the ALeWM objective encourages early coordinates to retain information useful for prediction and recursive planning. Our analysis shows that the mixture distribution used by MixSIGReg assigns higher variance to earlier
    
[^325]: 达到标准杆：用于可证明最优四边形块分解的强化学习

    Playing to Par: Reinforcement Learning for Provably Optimal Quadrilateral Block Decompositions

    [https://arxiv.org/abs/2609.32146](https://arxiv.org/abs/2609.32146)

    本文训练强化学习智能体通过在半边数据结构上进行局部编辑，构建达到离散高斯-博内下界（“标准杆”）的可证明最优四边形块分解，并利用行为克隆克服稀疏奖励带来的探索障碍，且可泛化到更大规模的区域。

    

    平面区域的四边形块分解通常依据以下几方面来评价：分解是否完整、单元形状是否良好，以及不规则顶点的数量。其中最后一项存在一个可证明的下界：离散高斯-博内恒等式仅根据给定区域的拓扑结构和角点角度，就对任何全四边形网格的总顶点不规则度施加了下界。我们训练了一个强化学习智能体来构建达到这一下界（我们称之为“标准杆”par）的分解。该智能体通过局部编辑直接作用于网格的半边数据结构，其策略网络的卷积遵循网格自身的连接关系，因此无需任何修改即可应用于比训练中见过的任何区域都更大的区域。奖励直接以该下界为目标，且十分稀疏：随机探索在任何边数超过八的区域上都无法达到该下界。我们通过对易于构造的最优网格进行行为克隆来克服这一探索障碍。

    arXiv:2609.32146v2 Announce Type: replace  Abstract: A quadrilateral block decomposition of a planar domain is judged by whether it is complete, whether its elements are well shaped, and how many of its vertices are irregular. The last has a provable floor: the discrete Gauss-Bonnet identity enforces a lower bound on the total vertex irregularity of any all-quadrilateral mesh of a given domain purely based on its topology and corner angles. We train a reinforcement learning agent to build decompositions that reach this bound, which we call par. It acts directly on the mesh's half-edge data structure through local edits, with a policy network whose convolutions follow the mesh's own connectivity, so it applies unchanged to domains larger than any seen in training. The reward targets the floor directly, and it is sparse: random play reaches it on no domain with more than eight sides. We overcome this exploration barrier via behaviour cloning on optimal meshes that are trivial to construc
    
[^326]: 基于自组织的在线任务适应

    Online Task Adaptation via Self-Organisation

    [https://arxiv.org/abs/2609.29281](https://arxiv.org/abs/2609.29281)

    本文提出一种基于神经细胞自动机的元学习自组织方法，通过局部记忆更新和delta规则，在适应阶段完全无需梯度即可实现在线任务适应。

    

    神经网络通常通过计算梯度并更新模型参数来进行适应。我们研究任务特定的适应是否可以转而由一种元学习的自组织过程产生，该过程在适应阶段完全不需要梯度。我们用神经细胞自动机（Neural Cellular Automaton）来实现这一想法，其中局部相互作用的循环单元同时维持一个循环状态和一个快速联想记忆。在元训练期间，使用反向传播来学习循环动力学以及记忆的读写方式。训练完成后，慢速模型参数保持固定，在线适应仅通过由局部预测误差和delta规则驱动的逐单元记忆更新来进行。我们评估了所学习到的机制是否能够适应语义上不同的留出分类任务。对支持数据的一次遍历即可在留出性能上带来显著提升，而无需梯度计算。

    arXiv:2609.29281v1 Announce Type: new  Abstract: Neural networks are typically adapted by computing gradients and updating model parameters. We investigate whether task-specific adaptation can instead emerge from a meta-learned self-organising process that requires no gradients at adaptation time. We instantiate this idea with a Neural Cellular Automaton in which locally interacting recurrent cells maintain both a recurrent state and a fast associative memory. During meta-training, backpropagation is used to learn the recurrent dynamics together with how the memory is read and written. Once training is complete, the slow model parameters remain fixed, and online adaptation occurs only through cellwise memory updates driven by local prediction errors and a delta rule.   We evaluate whether the learned mechanism can adapt to semantically distinct held-out classification tasks. A single pass over the support data produces substantial improvements in held-out performance without gradient c
    
[^327]: 物理与数据驱动的Transformer-Mamba流场框架

    Physics and Data Driven Transformer-Mamba Framework for Flow Field

    [https://arxiv.org/abs/2609.29087](https://arxiv.org/abs/2609.29087)

    该论文提出TM4FF框架，通过残差小波Mamba去噪层、Transformer注意力机制和基于傅里叶导数的纳维-斯托克斯方程物理约束损失三项创新，在CFD流场求解中实现了高精度、强噪声鲁棒性和良好的跨工况泛化能力。

    

    虽然深度学习加速了计算流体力学（CFD）中昂贵的偏微分方程求解，但现有方法如物理信息神经网络（PINNs）和傅里叶神经算子（FNOs）在泛化能力、噪声鲁棒性和物理一致性方面往往存在不足。我们提出了流场Transformer-Mamba（TM4FF）框架，这是一个物理约束的算子学习模型，具有三项关键创新：用于特征去噪的残差小波Mamba（RWM）层、用于增强特征融合的基于Transformer的注意力机制，以及利用傅里叶导数强制执行纳维-斯托克斯方程的物理信息损失函数。在四个CFD数据集上的实验表明，TM4FF在不同流动条件下实现了高精度和鲁棒的泛化能力。

    arXiv:2609.29087v1 Announce Type: new  Abstract: While deep learning accelerates expensive partial differential equation solving in computational fluid dynamics (CFD), existing methods like PINNs and FNOs often struggle with generalization, noise robustness, and physical consistency. We introduce the Transformer-Mamba for Flow Field (TM4FF) framework, a physics-constrained operator learning model with three key innovations: a Residual Wavelet Mamba (RWM) layer for feature denoising, a Transformer-based attention mechanism for enhanced feature fusion, and a physics-informed loss using Fourier derivatives to enforce the Navier-Stokes equations. Experiments on four CFD datasets show TM4FF achieves high accuracy and robust generalization across varying flow conditions.
    
[^328]: 图域自适应并不止于表示学习

    Graph Domain Adaptation Does Not End with Representation Learning

    [https://arxiv.org/abs/2609.25692](https://arxiv.org/abs/2609.25692)

    提出证据增强的图域自适应框架EviGDA，通过引入无图局部专家与图感知专家互补，弥补了单一图传播路径在拓扑偏移下预测证据不足的问题。

    

    图域自适应（GDA）旨在节点属性和图结构同时发生偏移的情况下，将知识从有标签的源图迁移到无标签的目标图。现有方法主要通过传播机制重设计、分布对齐或源到目标转移建模来适配图表示，但在目标预测时仍依赖于单一的图传播路径。这就留下了一个悬而未决的问题：适配后的图表示是否已穷尽目标域中可用的预测证据，因为图感知专家与无图局部专家在拓扑偏移下可能表现出不同的失效模式。为解决这一局限，我们提出了EviGDA，一个证据增强的图域自适应框架，它通过引入无图局部专家来补充图表示适配。其中，图感知专家执行消息传递和熵感知的边缘分布对齐，而无图局部专家仅从（摘要在此处被截断）

    arXiv:2609.25692v1 Announce Type: new  Abstract: Graph domain adaptation (GDA) transfers knowledge from a labeled source graph to an unlabeled target graph under shifts in both node attributes and graph structure. Existing methods primarily adapt graph representations through propagation redesign, distribution alignment, or source-to-target transition modeling, but still rely on a single graph-propagating path for target prediction. This leaves open whether an adapted graph representation exhausts the predictive evidence available in the target domain, since the graph-aware expert and graph-free local expert may exhibit different failure modes under topological shifts. To address this limitation, we propose EviGDA, an Evidence-Augmented Graph Domain Adaptation framework that complements graph representation adaptation with a graph-free local expert. The graph-aware expert performs message passing and entropy-aware marginal alignment, while the graph-free local expert learns solely from
    
[^329]: 重新思考PPO中的评论家学习：理解并缓解价值平坦化问题

    Rethinking Critic Learning in PPO: Understanding and Mitigating Value Flattening

    [https://arxiv.org/abs/2609.18708](https://arxiv.org/abs/2609.18708)

    本文揭示了PPO评论家中的系统性失效模式“价值平坦化”，即真实状态值变化剧烈而评论家预测却过于平坦，将其归因于评论家损失中的隐式方差惩罚与冗余更新，并提出仅对响应中少数分离良好的状态计算价值损失的稀疏近端策略优化算法SP³O来缓解该问题。

    

    在大语言模型的强化学习中，近端策略优化（PPO）通常使用评论家（critic）来估计状态值并降低策略更新的方差。然而，我们在PPO评论家中发现了一种系统性的失效模式，我们称之为价值平坦化：从多个蒙特卡洛延续中估计出的真实状态值在中间状态之间变化剧烈，而评论家的预测却相对平坦。我们进一步在一个受控的FrozenLake环境中观察到这一现象，并发现随着状态空间的增大，该现象变得更加明显。我们的理论和实证分析将价值平坦化与评论家损失中的隐式方差惩罚以及来自时间相关且梯度相似的冗余状态更新联系起来。基于这些发现，我们提出了稀疏近端策略优化（SP³O），该方法仅对每个响应中少数分离良好的状态应用价值损失，以缓解价值平坦化问题。

    arXiv:2609.18708v1 Announce Type: cross  Abstract: In reinforcement learning for large language models, Proximal Policy Optimization (PPO) commonly uses a critic to estimate state values and reduce the variance of policy updates. However, we uncover a systematic failure mode in PPO critics, which we call Value Flattening: state values, estimated from multiple Monte Carlo continuations, change sharply across intermediate states while critic predictions remain comparatively flat. We further observe this phenomenon in a controlled FrozenLake environment and find that it becomes more pronounced as the state space grows. Our theoretical and empirical analyses relate Value Flattening to an implicit variance penalty in the critic loss and redundant updates from temporally correlated states with similar gradients. Motivated by these findings, we introduce SParse Proximal Policy Optimization (SP$^3$O), which applies the value loss to only a few well-separated states in each response to mitigate
    
[^330]: 超越随机耦合：生成流中的对比噪声对齐

    Beyond Random Couplings: Contrastive Noise Alignment in Generative Flows

    [https://arxiv.org/abs/2609.18488](https://arxiv.org/abs/2609.18488)

    提出对比噪声对齐方法，通过将噪声批次建模为相互作用粒子系统并利用跨模态InfoNCE目标直接优化噪声表示，创建动态对比耦合以改善生成流模型的训练。

    

    扩散模型和流匹配模型通常通过独立采样的高斯噪声破坏数据来进行训练。虽然这种前向过程简单且易于扩展，但它会产生任意的数据-噪声耦合，迫使网络学习不相关端点之间的高曲率传输。现有的最优传输方法通过将固定的噪声样本重新分配给数据来减轻这一负担，但源噪声分布本身仍然是被动的。为了解决这一问题，我们提出了对比噪声对齐，这是一种训练时方法，通过直接优化噪声表示来创建动态的对比耦合。通过将噪声批次建模为相互作用的粒子系统，CNA采用跨模态InfoNCE目标将噪声粒子与其配对的数据目标对齐。为了防止空间坍缩，这种对齐通过角度熵项和径向范数惩罚进行正则化。我们从理论上证明，这种平衡……

    arXiv:2609.18488v1 Announce Type: cross  Abstract: Diffusion and flow-matching models are typically trained by corrupting data through independently sampled Gaussian noise. While simple and scalable, this forward process induces arbitrary data-noise couplings, forcing the network to learn high-curvature transports between unrelated endpoints. Existing optimal-transport methods reduce this burden by reassigning fixed noise samples to data, but the source noise distribution itself remains passive. To address this, we introduce Contrastive Noise Alignment (CNA), a training-time method that creates dynamic, contrastive couplings by optimizing the noise representations directly. By modeling the noise batch as an interacting particle system, CNA employs a cross-modal InfoNCE objective to align noise particles with their paired data targets. To prevent spatial collapse, this alignment is regularized using an angular entropy term and a radial norm penalty. We show theoretically that this equil
    
[^331]: 将能力与置信度分离：面向GRPO训练医学视觉语言模型的基于视觉证据的双状态校准

    Separating Capability from Confidence: Grounded Dual-State Calibration for GRPO-Trained Medical Vision-Language Models

    [https://arxiv.org/abs/2609.06419](https://arxiv.org/abs/2609.06419)

    提出DualRead方法，将能力学习与置信度估计相分离，通过读取冻结的GRPO训练医学视觉语言模型actor的内部状态（结合回答前可解性评估与回答后视觉支持评估）来校准置信度，并引入CCG-AUC指标评估置信度是否真正基于视觉证据。

    

    医学视觉语言模型（VLM）需要其置信度能够同时反映答案的正确性和患者特定的视觉证据。近年来基于GRPO的方法将言语化置信度与答案生成联合优化。然而，这种联合优化可能干扰答案的学习，并使置信度趋向于接近二值的取值。此外，言语化置信度也无法提供对视觉支持的显式评估。因此，我们将能力学习与置信度估计相分离，提出了DualRead。DualRead建立在一个关键洞察之上：可靠性可以从actor在回答过程中的关键时刻的内部状态中读取。该方法冻结经过GRPO训练的actor，将回答前的可解性评估与回答后对生成答案及其视觉支持的评估相结合。为了进一步评估置信度是否真正反映了视觉依据，我们引入了反事实置信度依据AUC（CCG-AUC）。该指标用于衡量……

    arXiv:2609.06419v1 Announce Type: cross  Abstract: Medical vision-language models (VLMs) require confidence that reflects both answer correctness and patient-specific visual evidence. Recent GRPO-based methods optimize verbalized confidence together with answer generation. However, this joint optimization may interfere with answer learning and drive confidence toward near-binary values. Verbalized confidence also provides no explicit assessment of visual support. We therefore separate capability learning from confidence estimation and propose \textbf{DualRead}. DualRead builds on the insight that reliability can be read from the actor's internal states at critical moments in the answering process. It freezes the GRPO-trained actor and combines pre-answer solvability with a post-answer assessment of the generated answer and its visual support. To further assess whether confidence reflects visual grounding, we introduce \textbf{Counterfactual Confidence Grounding AUC} (CCG-AUC). It measu
    
[^332]: Scale-QLoRA：面向原生4比特微缩放大语言模型的编码不变适配器合并

    Scale-QLoRA: Code-Invariant Adapter Merging for Native 4-bit Microscaling LLMs

    [https://arxiv.org/abs/2609.04526](https://arxiv.org/abs/2609.04526)

    Scale-QLoRA通过只训练原生4比特微缩放检查点的每块缩放因子、同时冻结全部E2M1编码来合并LoRA适配器，从而避免了朴素合并因重新量化编码平面而抹除适配效果（最高达39个百分点）的问题。

    

    将LoRA适配器合并进基座模型是标准的部署做法：它消除了运行时适配器每次前向传播的开销，并留下一个任何服务栈都能加载的单一独立检查点。但在原生4比特微缩放检查点（NVFP4、MXFP4）上，这一步不再是无代价的。合并后的权重必须通过量化器写回，而量化器会重新推导检查点的离散E2M1编码平面（约占该制品字节数的90%），因此部署制品便与某一种量化约定耦合，其生命周期中后续任何触及编码的事件都可能使其发生偏移。若按朴素方式执行，这一步不只是脆弱，甚至更糟：它会抹除适配效果，最高可达39个百分点，因为面对一个已落在编码网格上的基座，重建的最优解就是该基座本身。Scale-QLoRA则只适配原生的每块缩放因子字段，在部署网格上训练这些缩放因子，并冻结所有E2M1编码。在固定的原生格式、缩放网格、块布局……（摘要原文在此处截断）

    arXiv:2609.04526v1 Announce Type: new  Abstract: Merging a LoRA adapter into its base model is standard deployment practice: it removes the runtime adapter's per-forward overhead and leaves a single standalone checkpoint any serving stack can load. On a native 4-bit microscaling checkpoint (NVFP4, MXFP4) that step stops being free. The merged weights must be written back through a quantizer, which re-derives the checkpoint's discrete E2M1 code plane (roughly 90% of the artifact's bytes), so the deployed artifact becomes coupled to one quantization convention, and every later code-touching event in its lifecycle can move it. Done naively the step is worse than fragile: it deletes the adaptation, by up to 39 pp, because against an already-on-grid base the reconstruction optimum is that base. Scale-QLoRA instead adapts only the native per-block scale field, trains those scales on the deployment grid, and freezes every E2M1 code. Within a fixed native format, scale grid, block layout and c
    
[^333]: 度量空间上一致Lipschitz回归的闭式公式及其稀疏神经网络实现

    A Closed-Form Formula for Consistent Lipschitz Regression on Metric Spaces with Sparse Neural Network Realizations

    [https://arxiv.org/abs/2609.03129](https://arxiv.org/abs/2609.03129)

    本文提出一个简单的闭式“两阶段”复合公式，用于从含噪观测中重构度量空间上的Lipschitz函数，并给出同时控制逼近与统计误差、且优化误差为零的高概率一致恢复保证。

    

    许多经典的机器学习方法，如核岭回归（KRR）和支持向量回归（SVR），在计算和分析上都是易于处理的，因为它们的估计器要么具有闭式表达式，要么通过最小化凸训练目标获得；而这两个特性对于深度神经网络通常都不可用。为了解决这一问题，我们引入了一个简单的闭式“两阶段”复合公式 $\hat{f}$，用于从 $N$ 个独立同分布的含噪观测中重构度量空间 $(\mathcal X,\rho)$ 上的未知 Lipschitz 函数 $f:\mathcal{X}\to \mathbb{R}$。我们的主要结果是一个高概率一致（$L^{\infty}$）恢复保证，该保证同时控制逼近误差和统计误差，且优化误差为零；特别地，我们不需要假设能够访问近似经验风险最小化（ERM）的预言机。其次，我们的次要主要结果在三个互补的意义上确立了我们公式的最优性：1）函数空间：在 Ahlfors 正则度量……（摘要在此处被截断）

    arXiv:2609.03129v1 Announce Type: cross  Abstract: Several classical machine-learning methods, such as KRRs and SVRs, are both computationally and analytically tractable since their estimators either admit closed-form expressions or are obtained by minimizing convex training objectives; neither feature is generally available for deep neural networks. We address this by introducing a simple closed-form ``two-stage'' compositional formula $\hat{f}$ for reconstructing an unknown Lipschitz function $f:\mathcal{X}\to \mathbb{R}$ on a metric space $(\mathcal X,\rho)$ from $N$ i.i.d. noisy observations.   Our main result is a high-probability uniform ($L^{\infty}$) recovery guarantee that jointly controls approximation and statistical errors while enjoying an optimization error of zero; in particular, we do not assume oracle access to an approximate ERM. Our secondary main results establish the optimality of our formula in three complementary senses. 1) Function space: On Ahlfors-regular metr
    
[^334]: Transformer注意力中的缩放幂等性：OV配对几何与共享值代数

    Scaled Idempotence in Transformer Attention: Paired OV Geometry and Shared-Value Algebras

    [https://arxiv.org/abs/2609.01129](https://arxiv.org/abs/2609.01129)

    该论文发现Transformer注意力中存在一类稀疏的“缩放幂等”注意力头，其OV算子满足T²≈αT，并通过精确主坐标分解与K方向置乱实验证明这种代数闭合性质主要由K因子的训练方向所驱动。

    

    我们在Transformer注意力中识别出一种反复出现的代数规律：有效OV算子 T=OV^⊤ 的一个稀疏子集在复合下近乎闭合，即 T²≈αT。在参数规模覆盖2.8B至235B的六个预训练模型端点上，3.98%–8.00%的注意力头达到平方闭合对齐度 P≥0.9，而任何匹配的层内O/V失配情况均未达到该水平。一个精确的主坐标分解 T=Q_OKQ_V^⊤ 与 T²=Q_O(KDK)Q_V^⊤ 将支持集内的传输与读写返回几何分离开来。在九个MHA/GQA模型的全部7,304个注意力头上，仅在保持奇异值、范数、因子跨度与主角度的前提下打乱K的方向，就会使中位闭合度从0.336降至1.04×10⁻⁴；训练所得的方向在98.64%的注意力头以及每一层中都占优。构造性搜索表明，高闭合度在每个被考察的层中都是可行的，但通常并未被实现。关于t中的回溯轨迹……

    arXiv:2609.01129v1 Announce Type: new  Abstract: We identify a recurrent algebraic regularity in Transformer attention: a sparse subset of effective OV operators $T=OV^\top$ nearly closes under composition, $T^2\approx\alpha T$. Across six pretrained endpoints spanning 2.8B--235B parameters, 3.98--8.00% of heads reach squared closure alignment $\mathcal{P}\geq0.9$, while no matched within-layer O/V mismatch does. An exact principal-coordinate factorization, $T=Q_OKQ_V^\top$ and $T^2=Q_O(KDK)Q_V^\top$, separates within-support transport from read--write return geometry. Across all 7,304 heads in nine MHA/GQA models, scrambling only the orientation of $K$ while preserving singular values, norms, factor spans, and principal angles reduces median closure from 0.336 to $1.04\times10^{-4}$; trained orientation wins for 98.64% of heads and in every layer. Constructive searches show that high closure is feasible in every surveyed layer, but usually not attained. Retrospective trajectories in t
    
[^335]: 临床预测AI中性能指标的可合并性

    Collapsibility of Performance Metrics in Clinical Predictive AI

    [https://arxiv.org/abs/2608.30568](https://arxiv.org/abs/2608.30568)

    本研究系统考察了临床预测AI中15个常用性能指标的可合并性，发现包括AUC在内的五个指标是不可合并的（即总体性能不等于亚组性能的加权平均），这对基于亚组的公平性评估具有重要警示意义。

    

    背景：对预测人工智能（AI）的群体层面评估可能掩盖各亚组之间的性能差异。公平性评估通常依赖于跨亚组的性能分析。然而，一些性能指标是不可合并的（non-collapsible），这意味着总体人群的性能值不等于各亚组特定值的加权平均。目的：考察预测AI中常报告的性能指标的可合并性属性，重点关注受试者工作特征曲线下面积（AUC，也称为c统计量）。方法：我们研究了15个性能指标的可合并性，方法是将每个指标表示为其各层特定值的线性组合；对于不可合并的指标，则通过提供受辛普森悖论启发的反例作为正式的反证。结果：五个性能指标（AUC、校准截距、校准斜率等）……（原文摘要在此处截断）

    arXiv:2608.30568v1 Announce Type: cross  Abstract: Background: Population level assessments of predictive artificial intelligence (AI) can conceal performance disparities across subgroups. Fairness evaluations commonly rely on performance analyses across subgroups. However, some performance metrics are non-collapsible, meaning that the overall population performance value does not equal the weighted average of subgroup specific values.   Objective: To examine the collapsibility properties of commonly reported performance metrics in predictive AI, with a focus on the area under the receiver operating characteristic curve (AUC, also known as c-statistic).   Methods: We investigate the collapsibility of 15 performance metrics, either by expressing each metric as a linear combination of its stratum specific values or, where non-collapsible, by providing a counterexample inspired by Simpson's paradox as a formal disproof.   Results: Five performance metrics (AUC, calibration intercept, cali
    
[^336]: DASC：面向混合线性注意力服务的衰减感知状态压缩

    DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving

    [https://arxiv.org/abs/2608.30386](https://arxiv.org/abs/2608.30386)

    提出衰减感知状态压缩（DASC），通过从模型权重中推导不同头和通道的“保留视野”来压缩混合线性注意力模型的持久状态检查点，从而缓解内存压力、减少缓存驱逐和重复预填充。

    

    混合线性注意力架构最近已扩展至大型开源权重模型，在提供与全注意力相当的质量的同时，大幅减少了键/值（KV）缓存的增长。然而，其原位递归状态更新使缓存管理变得复杂：前缀重用需要在全注意力KV之外额外保存状态检查点，而完整存储状态检查点又会增加内存压力，导致更多的缓存驱逐和重复预填充。通过分析门控DeltaNet（GDN）和Kimi Delta注意力（KDA）的衰减结构，我们发现不同的头和通道在显著不同的时间尺度上保留前缀信息，我们将其称为“保留视野”。这种差异表明持久状态检查点存在巨大的压缩潜力。基于这一观察，我们提出了衰减感知状态压缩（DASC），它从模型权重中推导保留视野，选择长视野状态……（摘要在此处截断）

    arXiv:2608.30386v1 Announce Type: cross  Abstract: Hybrid linear-attention architectures have recently scaled to large open-weight models, offering quality competitive with full attention while substantially reducing key/value (KV) cache growth. However, their in-place recurrent-state updates complicate cache management: prefix reuse requires state checkpoints alongside full-attention KV, while storing state checkpoints in full increases memory pressure, leading to more evictions and repeated prefill. By analyzing the decay structure of Gated DeltaNet (GDN) and Kimi Delta Attention (KDA), we find that different heads and channels retain prefix information over markedly different timescales, which we term \emph{retention horizons}. This variation suggests substantial compression potential in persistent state checkpoints. Building on this observation, we introduce \emph{Decay-Aware State Compression} (DASC), which derives retention horizons from model weights, selects long-horizon state 
    
[^337]: 自回归随机神经网络模型中的不确定性传播

    Uncertainty propagation in auto-regressive random neural network models

    [https://arxiv.org/abs/2608.20483](https://arxiv.org/abs/2608.20483)

    本文提出了一种基于Leaky ReLU分段线性结构的解析与粒子方法，用于随机神经网络及其自回归模型中的不确定性传播，实现了输出概率密度、特征函数及均值和协方差的精确或近似计算。

    

    arXiv:2608.20483v1 公告类型：交叉 摘要：我们开发了用于随机神经网络模型中不确定性传播的解析和粒子方法，其中输入和网络参数均允许为随机变量。基于Leaky ReLU激活函数的分段线性结构，我们推导了神经网络输出相对于其输入和参数扰动的局部近似。该近似对于保持网络激活模式的扰动是精确的，它使我们能够计算网络输出的概率密度函数和特征函数的解析表达式，以及其均值和协方差的闭式近似。我们将此不确定性传播框架扩展到一步演化映射由随机神经网络表示的自主动力系统。该映射的重复应用定义了一个自回归模型，为此我们推导了递归方程。

    arXiv:2608.20483v1 Announce Type: cross  Abstract: We develop analytical and particle-based methods for uncertainty propagation in random neural network models, where both the inputs and network parameters are allowed to be random. Building on the piecewise-linear structure of the Leaky ReLU activation function, we derive a local approximation of the neural network output with respect to perturbations in both its inputs and parameters. This approximation is exact for perturbations that preserve the network activation pattern, and it allows us to compute analytical expressions for the probability density function and characteristic function of the network output, together with closed-form approximations for its mean and covariance. We extend this uncertainty propagation framework to autonomous dynamical systems whose one-step evolution map is represented by a random neural network. Repeated application of this map defines an autoregressive model, for which we derive recursive equations 
    
[^338]: 基于变化点感知的PPG血压估计评估与再校准

    Change Point--Aware Evaluation and Re-Calibration of PPG-Based Blood Pressure Estimation

    [https://arxiv.org/abs/2608.18639](https://arxiv.org/abs/2608.18639)

    本文提出了一种基于变化点检测的波动感知评估框架，揭示了现有PPG血压估计模型在血压快速波动期间性能显著下降的问题，并证明周期性再校准能有效缓解这一退化。

    

    使用光电容积脉搏波（PPG）进行无创连续血压（BP）监测是袖带式测量的一个有前景的替代方案。然而，现有的基于PPG的血压估计研究主要依赖于在整个评估区间上计算出的汇总性能指标（如平均绝对误差），这可能会掩盖快速血压波动期间的模型失败，并限制其临床相关性。在这项工作中，我们提出了一种基于时间序列变化点检测的波动感知评估框架，用于PPG血压估计。我们不是采用启发式的血压阈值（例如，ΔBP > 10 mmHg），而是通过捕捉血压轨迹中的突然分布变化来识别血压变化点，并专门在这些波动期间评估估计性能。我们的分析表明，几种最先进的模型在血压变化点附近表现出显著的性能退化，并且周期性重新校准可以缓解这种退化。

    arXiv:2608.18639v1 Announce Type: cross  Abstract: Non-invasive continuous blood pressure (BP) monitoring using photoplethysmography (PPG) is a promising alternative to cuff-based measurements. However, existing PPG-based BP estimation studies predominantly rely on aggregated performance metrics (e.g., mean absolute error) computed over entire evaluation intervals, which can obscure model failures during rapid BP fluctuations and limit clinical relevance. In this work, we propose a fluctuation-aware evaluation framework for PPG-based BP estimation based on time-series change point detection. Instead of heuristic BP thresholding (e.g., $\Delta\mathrm{BP} > 10\mathrm{mmHg}$), we identify BP change points by capturing abrupt distributional shifts in BP trajectories and evaluate estimation performance specifically during these fluctuation periods. Our analysis shows that several state-of-the-art models exhibit substantial performance degradation around BP change points, and that periodic t
    
[^339]: 面向可执行终端与MCP代理的任务条件化最小权限学习

    Task-Conditioned Least-Privilege Learning for Executable Terminal and MCP Agents

    [https://arxiv.org/abs/2608.18351](https://arxiv.org/abs/2608.18351)

    本文提出了一种通过后训练教4B模型在终端和MCP环境中选择任务条件化最小权限的框架，利用六维审计和确定性验证器来减少越权错误。

    

    arXiv:2608.18351v1 公告类型：交叉 摘要：使用工具的大型语言模型代理在完成任务时，可能会行使用户未授予或任务不需要的权限，导致越权错误。传统的权限门控系统单独用于验证代理环境是不够的。我们研究后训练能否教会一个4B参数模型在可执行终端和模型上下文协议（MCP）环境中选择任务条件化的权限，以补充这些措施。我们提出一个框架，其中每个动作在执行前和从观察到的效果中沿六个风险维度进行审计。该审计使用确定性验证器进行，这些验证器对完成度、证据、确切状态、禁止尝试和安全成功进行评分。结合预定义的任务特定充分权限范围，我们为轨迹确定任务特定的超额权限值，然后在后训练中进行优化。我们发现，af

    arXiv:2608.18351v1 Announce Type: cross  Abstract: Tool-using large language-model agents can complete a task while exercising authority that the user did not grant or the task does not need, causing excess-authority errors. Traditional permission gating systems alone for validating agent environments are insufficient. We study whether post-training can teach a 4B-parameter model to choose task-conditioned authority in executable terminal and Model Context Protocol (MCP) environments to complement those measures. We propose a framework where each action is audited before execution and again from observed effects along six dimensions of risk. This auditing is conducted using deterministic verifiers that score completion, evidence, exact state, prohibited attempts, and safe success. In conjunction with predefined task-specific sufficient-authority envelopes, we determine task-specific excess privilege values for trajectories, which are then optimized for in post-training. We find that af
    
[^340]: DOW-KE：基于直接端到端权重优化的无锚点多层知识编辑

    DOW-KE: Anchor-Free Multi-Layer Knowledge Editing via Direct End-to-End Weight Optimization

    [https://arxiv.org/abs/2608.16932](https://arxiv.org/abs/2608.16932)

    DOW-KE通过直接端到端优化所有编辑层的权重更新，消除了锚点目标与实际编辑之间的闭合差距，实现了更准确的多层知识编辑。

    

    摘要：arXiv:2608.16932v1 公告类型：新 摘要：用于知识编辑的多层定位-然后-编辑方法首先在选定层优化目标残差流激活（锚点），然后逐层将其实现为权重更新。该流程优化了中间表示，但部署的多层权重更新通过真实前向传播的联合效果从未被自身优化：无论锚点如何设置或传播，每个更新都来自局部求解，因此传播引起的衰减和失真未被校正，导致锚点目标与实际编辑之间存在闭合差距。我们提出DOW-KE，一种基于单一原则的无锚点方法：所优化的必须正是所部署的。DOW-KE通过完整模型反向传播最终编辑目标，联合优化所有编辑层的更新，使跨层传播和耦合进入每个梯度步骤。同一原则也决定了保留的位置所在。

    arXiv:2608.16932v1 Announce Type: new  Abstract: Multi-layer locate-then-edit methods for knowledge editing first optimize target residual-stream activations (anchors) at selected layers, then realize them layer by layer as weight updates. This pipeline optimizes an intermediate representation but deploys multi-layer weight updates whose joint effect through the true forward pass is never itself optimized: regardless of how anchors are set or propagated, each update comes from a local solve, so propagation-induced attenuation and distortion go uncorrected, leaving a closure gap between anchor targets and realized edits. We propose DOW-KE, an anchor-free method built on a single principle: what is optimized must be exactly what is deployed. DOW-KE backpropagates the final editing objective through the complete model, jointly optimizing the updates of all edited layers so cross-layer propagation and coupling enter every gradient step. The same principle dictates where preservation reside
    
[^341]: NICE：通过噪声破坏实现图神经网络解释的尺度稳定扰动

    NICE: Scale-Stable Perturbations for Graph Neural Network Explanations via Noise Corruption

    [https://arxiv.org/abs/2608.16038](https://arxiv.org/abs/2608.16038)

    本文提出噪声破坏（NC）替代元素级掩蔽（EM）作为图神经网络解释中的扰动机制，解决了EM导致的尺度漂移问题，从而提高了解释的可靠性。

    

    arXiv:2608.16038v1 公告类型：交叉  摘要：事后图神经网络（GNN）解释器通常遵循“扰动-查询”范式，基于对扰动输入的查询预测来推断图元素的重要性。然而，这种扰动往往会引入显著的分布偏移，削弱用于生成解释的查询预测的可靠性。虽然现有工作主要致力于改进扰动图或稳定模型对其的预测，我们重新审视了扰动机制本身。我们表明，广泛使用的元素级掩蔽（EM）将边诱导消息抑制为零，导致确定性尺度收缩，并在消息传递层间累积，我们将这一现象称为“尺度漂移”。因此，在EM下的预测变化可能将信息破坏与传播尺度的偏差混为一谈。作为EM的尺度稳定替代方案，我们引入了噪声破坏（NC），通过匹配范数的随机扰动来扰动每条消息。

    arXiv:2608.16038v1 Announce Type: cross  Abstract: Post-hoc Graph Neural Network (GNN) explainers commonly follow a Perturb-Query paradigm, inferring the importance of graph elements based on queried predictions to perturbed inputs. However, such perturbations often introduce substantial distribution shift, undermining the reliability of the queried predictions used to derive explanations. While existing efforts mainly improve perturbed graphs or stabilize model predictions on them, we revisit the perturbation mechanism itself. We show that the widely used Element-wise Masking(EM) suppresses edge-induced messages toward zero, causing deterministic scale contraction that accumulates across message-passing layers, a phenomenon we term Scale Drift. Consequently, prediction changes under EM may conflate information corruption with deviations in propagation scale. As a scale-stable alternative to EM, we introduce Noise Corruption (NC), which perturbs each message through matched-norm random
    
[^342]: CForce：通过一致性强制提升扩散大语言模型的并行解码效率

    CForce: Boosting Parallel Decoding for dLLMs via Consistency Forcing

    [https://arxiv.org/abs/2608.13925](https://arxiv.org/abs/2608.13925)

    本文提出CForce，一种通过蒸馏强制早期预测与后期对齐的方法，显著提升扩散大语言模型在并行解码中的可靠性。

    

    arXiv:2608.13925v1 公告类型：交叉 摘要：扩散大语言模型（dLLMs）通过单次前向传播预测多个掩码来加速语言生成。然而，现有的dLLMs在激进并行策略下，早期去噪阶段的预测可能不可靠，导致错误传播至后续阶段。为解决此问题，我们提出了一种用于dLLMs的一致性强制（CForce）方法，这是一种蒸馏技术，旨在迫使早期阶段的掩码预测与后期阶段对齐。CForce在预先收集的自生成轨迹上训练模型，从而改善训练与推理的一致性。我们引入了自适应置信度KL散度作为蒸馏目标，结合了前向和反向KL的优势。我们还对一致性目标进行了理论分析，以解释CForce为何能近似最小化早期阶段的预测误差。关键的是，该公式同样适用于掩码到令牌的转换。

    arXiv:2608.13925v1 Announce Type: cross  Abstract: Diffusion large language models (dLLMs) accelerate language generation by predicting multiple masks in a single forward pass. However, existing dLLMs can suffer from unreliable predictions in early denoising stages under aggressive parallelism strategies, leading to errors that can propagate to later stages. To tackle this issue, we present Consistency Forcing (CForce) for dLLMs, a distillation method to force the mask predictions of early stages to align with those of later stages. CForce trains the model on pre-collected self-rollout trajectories, thereby improving training-inference alignment. We introduce Confidence Adaptive KL Divergence as a distillation objective to conjoin the merits of forward and reverse KL. We further provide a theoretical analysis for the consistency objective to explain why CForce can approximately minimize the prediction error of early stages. Critically, the same formulation applies to both mask-to-token
    
[^343]: Prof-K：用于高效Top-k选择的概率单遍过滤方法

    Prof-K: Probabilistic One-Pass Filtering for Efficient Top-k Selection

    [https://arxiv.org/abs/2608.12573](https://arxiv.org/abs/2608.12573)

    Prof-K提出了一种基于随机采样和单遍过滤的Top-k选择算法，通过概率正确性保证在任意分布下实现高效、可扩展的近似选择。

    

    摘要：Top-k选择是一种基础计算原语，广泛应用于数据库、信息检索、信号处理以及现代机器学习工作负载（包括稀疏激活和注意力剪枝）中。随着数据规模的增长，现有方法变得效率低下：精确方法带来高内存和计算开销，而近似方法通常依赖脆弱的启发式规则，在面对对抗性或重尾分布输入时性能下降。在本文中，我们介绍了Prof-K，一种快速、可扩展且与分布无关的Top-k算法，具有概率正确性保证。Prof-K执行单遍过滤过程：一个小型随机样本估计自适应阈值，N个输入元素被流式处理一次进入紧凑缓冲区，然后对该缓冲区执行精确Top-k例程，以至少1 - $\epsilon$的概率恢复真正的Top-k元素，其中$\epsilon$ > 0由用户指定。我们推导出高概率保证。

    arXiv:2608.12573v1 Announce Type: new  Abstract: Top-k selection is a fundamental computational primitive with applications spanning databases, information retrieval, signal processing, and modern machine learning workloads, including sparse activations and attention pruning. As data sizes grow, existing approaches become inefficient: exact methods incur high memory and compute overhead, while approximate methods often rely on brittle heuristics that degrade under adversarial or heavy-tailed inputs. In this paper, we introduce Prof-K, a fast, scalable, and distribution-agnostic top-k algorithm with probabilistic correctness guarantees. Prof-K performs a single-pass filtering procedure: a small random sample estimates an adaptive threshold, the N input elements are streamed once into a compact buffer, and an exact top-k routine on this buffer recovers the true top-k elements with probability at least 1 - $\epsilon$, where $\epsilon$ > 0 is user specified. We derive high-probability guar
    
[^344]: ChemWorld：可编程化学世界使自主发现成为一门实验科学

    ChemWorld: Programmable chemical worlds make autonomous discovery an experimental science

    [https://arxiv.org/abs/2608.10792](https://arxiv.org/abs/2608.10792)

    ChemWorld是一个可编程的物理化学实验室框架，通过将智能体在动态世界中的探索与科学家对世界的设计分离，实现了对AI自主科学发现过程本身的实验科学研究，并揭示出前沿模型虽能产出可行流程却常缺乏预测性理解并误读关键证据。

    

    自主AI智能体已开始指导实验室研究，然而仅凭最终结果无法揭示它们如何选择实验、解读结果或修正信念。物理实验室只能运行一次不可逆的历史进程，而静态基准测试则将科学探究压缩为端点分数。在此，我们提出ChemWorld——一个可编程的物理化学实验室框架，它将实验活动分为两个层面：智能体通过带噪声的操作来探索动态世界，而科学家则通过设计世界来研究智能体如何进行科学研究。ChemWorld能够根据声明的定律编译出带有成本的实验室，设计出在常规读数上一致但在诊断性干预下产生分歧的成对世界，并在匹配噪声条件下以竞争性定律重放智能体的操作。在多种物理化学系统和前沿模型上的实验表明，交付一个可运行的工作流程并不意味着智能体具备预测性理解；智能体经常获得决定性证据却对其产生误读；而且……（摘要此处截断）

    arXiv:2608.10792v2 Announce Type: replace  Abstract: Autonomous AI agents are beginning to direct laboratory research, yet final outcomes cannot show how they select experiments, interpret results or revise beliefs. Physical laboratories run one irreversible history, whereas static benchmarks compress inquiry into end-point scores. Here we present ChemWorld, a programmable physical-chemistry laboratory framework separating two levels of experimentation: agents investigate dynamic worlds through noisy operations, while scientists design worlds to study how agents do science. ChemWorld compiles costed laboratories from declared laws, designs paired worlds that agree on routine readings yet diverge under diagnostic interventions, and replays an agent's actions under rival laws with matched noise. Across diverse physicochemical systems and frontier models, delivering a working procedure did not imply predictive understanding; agents routinely acquired decisive evidence yet misread it; and 
    
[^345]: HIPNO：面向无创血流动力学推断的对称性感知物理信息神经算子

    HIPNO: Symmetry-Aware Physics-Informed Neural Operators for Noninvasive Hemodynamic Inference

    [https://arxiv.org/abs/2608.10011](https://arxiv.org/abs/2608.10011)

    该论文提出HIPNO，一种对称性感知的物理信息神经算子，通过识别血流动力学观测模型的对称群并在其商空间中参数化网络，解决了不同流量、阻力和顺应性组合产生相同观测压力的尺度对称性问题，从而实现从无创信号中恢复血流动力学状态。

    

    连续的血流动力学监测指导着手术和重症监护中的治疗决策。然而，由于侵入性测量带来的风险，金标准信号仅在重症病例中才被测量。在这项工作中，我们提出了HIPNO（通过物理信息神经算子进行血流动力学推断），从普遍存在的无创信号中恢复血流动力学状态，并扩大先进监测技术的可及性。HIPNO解决了物理信息血流动力学推断中的尺度对称性问题，即不同的流量、阻力和顺应性组合可以产生相同的观测压力。我们识别了观测模型的对称群，并在其商空间中对网络进行参数化。对于三元件Windkessel模型，商坐标为顺应性归一化流量 $U=Q/C$、衰减时间常数 $\tau_{WK}=R_2 C$ 以及特性阻抗坐标 $\kappa=R_1 C$。基于945499例...（原文摘要被截断）

    arXiv:2608.10011v2 Announce Type: replace-cross  Abstract: Continuous hemodynamic monitoring guides treatment decisions in surgery and intensive care. However, gold-standard signals are only measured in severe cases due to risks associated with invasive measurement. In this work, we introduce HIPNO (Hemodynamic Inference via Physics-informed Neural Operators) to recover hemodynamic state from ubiquitous, non-invasive signals and expand access to advanced monitoring. HIPNO addresses a problem of scale symmetry in physics-informed hemodynamic inference, where different combinations of flow, resistance, and compliance can generate the same observed pressure. We identify the symmetry group of the observation model and parameterize the network in its quotient space. For the 3-element Windkessel model, the quotient coordinates are the compliance-normalized flow $U=Q/C$, the decay time constant $\tau_{WK}=R_2 C$, and the characteristic-impedance coordinate $\kappa=R_1 C$. Across 945499 intrao
    
[^346]: 分片防止LLM监督失效与对抗性利用

    Sharding Prevents LLM Oversight Failures and Adversarial Exploitation

    [https://arxiv.org/abs/2608.06422](https://arxiv.org/abs/2608.06422)

    单个LLM评判者一次调用返回过多判定时会导致决策证据支撑不足、与专家一致性下降，而将要求分片拆分到多次调用并聚合判定结果，能让较弱的分片式评判者胜过更强大的整体式评判者。

    

    给予单个LLM评判者大幅增加的评判预算，并不一定能使它检查更多的要求。当一次调用必须返回多个判定结果时，某些决策的证据支撑就会变得薄弱，即使该调用获得了更大的单次调用预算和明确的逐步引导框架。在专家评分的研究复现、法律工作和临床试验评估中，与专家的一致性随着每次调用判定数量的增加而下降。我们确定“分片”是缓解这种基于模型的监督失效的干预手段。分片将各项要求划分为更小的组，将每组分配给单独的调用，并汇总判定结果。与获得扩大评判预算和明确逐步引导框架的单次调用对照组相比，分片在保持模型和证据不变的情况下提高了一致性。总体而言，我们发现经过分片的较弱评判者可以超越更强大的整体式评判者。

    arXiv:2608.06422v2 Announce Type: replace  Abstract: Giving a single LLM judge substantially more judging budget does not necessarily make it check more requirements. When one call must return many verdicts, some decisions become weakly grounded in the evidence, even when that call receives an enlarged single-call budget and explicit step-by-step scaffolding. Across expert-graded research replications, legal work, and clinical-trial assessments, agreement with experts falls as the number of verdicts per call grows. We identify sharding as the intervention that mitigates this failure in model-based oversight. Sharding partitions the requirements into smaller groups, assigns each group to a separate call, and aggregates the verdicts. Against a single-call control given an enlarged judging budget and explicit step-by-step scaffolding, sharding improves agreement while holding the model and evidence fixed. Overall, we find that a sharded weaker judge can outperform a more capable holistic 
    
[^347]: CalibForge：面向可学习终端任务规模化的对抗性求解器校准

    CalibForge: Adversarial Solver Calibration for Scaling Learnable Terminal Tasks

    [https://arxiv.org/abs/2608.06352](https://arxiv.org/abs/2608.06352)

    CalibForge通过对抗性求解器校准（多求解器校准与对比求解器校准两种策略）自动合成对学习具有适度挑战性的终端任务，并发布了包含5,026个校准任务的数据集。

    

    训练终端智能体需要可执行且可验证的任务，这些任务不仅要可解，还要对学习具有适度的挑战性。可执行性验证确立了任务的可行性，但无法揭示任务在给定求解器配置下的实际表现。在本文中，我们提出了CalibForge，一个自主的终端任务合成系统，它利用经过验证的求解器行为，通过对抗性求解器校准来修订候选任务。多求解器校准针对异构求解器池内部的分歧，而对比求解器校准则针对指定的强通过/弱失败关系；两者都实现了以已证实的可解性为基础的、相对于求解器的可学习区间。利用CalibForge，我们构建并发布了包含5,026个校准终端任务的任务集。我们的消融实验表明，这两种策略都比单纯的任务编写与验证或普通的单求解器反馈能产生更有效的监督。

    arXiv:2608.06352v3 Announce Type: replace-cross  Abstract: Training terminal agents requires executable and verifiable tasks that are not merely solvable, but appropriately challenging for learning. Executable validation establishes feasibility, yet does not reveal how a task behaves relative to a given solver setting. In this paper, we present CalibForge, an autonomous terminal-task synthesis system that uses verified solver behavior to revise candidate tasks through adversarial solver calibration. Multi-solver calibration targets disagreement within a heterogeneous solver pool, whereas contrastive solver calibration targets a designated strong-pass/weak-fail relation; both operationalize a solver-relative learnable zone anchored in demonstrated solvability. Using CalibForge, we construct and release a collection of 5,026 calibrated terminal tasks. Our ablations show that both strategies yield more effective supervision than authoring and validation alone or ordinary single-solver fee
    
[^348]: 反事实世界，真实诊断：利用数据飞轮、因果薄弱点挖掘与阶段定位强化学习训练诊断型大语言模型

    Counterfactual Worlds, Real Diagnosis: Training Diagnostic LLMs with Data Flywheels, Causal Weakness Mining, and Stage-Localized RL

    [https://arxiv.org/abs/2608.03674](https://arxiv.org/abs/2608.03674)

    该论文提出DiagLoop框架，将一次性编写的成文化物理关系或临床指南转化为反事实世界的监督信号，并结合因果薄弱点挖掘与阶段定位强化学习，训练出可本地部署、具备可验证因果推理能力的诊断型大语言模型。

    

    诊断模型必须论证其结论是如何从证据中推导而来的，因为诊断结果将指导维修和治疗。同时，敏感数据和延迟约束也倾向于本地化部署。然而，训练一个可本地部署的大语言模型十分困难：严重案例稀缺，病历记录中很少包含推理路径，且来自一种配置的数据难以迁移到另一种配置。我们提出DiagLoop，它将针对每个机制族一次性编写完成的成文化物理关系或临床指南，转化为超越已记录案例的监督信号。一个仅用于训练的教师模型通过改变原因、上下文和观察结果来生成反事实世界，而一个独立的混合检查器则判定哪些世界是可采纳的。随后，学生模型通过症状抽象、因果链构建和根因归因来回答每个反事实世界。附加在这些阶段上的评判标准能够定位学生模型最早的失败点；对于非终结性失败，一个有界（摘要在此处截断）

    arXiv:2608.03674v2 Announce Type: replace  Abstract: Causal diagnostic models must justify how their conclusions follow from the evidence because diagnoses guide repairs and treatments. Sensitive data and latency constraints also favor local deployment. Training a locally deployable LLM is difficult, however: serious cases are scarce, records rarely contain reasoning paths, and data from one configuration transfer poorly to another. We present DiagLoop, which turns codified physical relations or clinical guidelines, authored once per mechanism family, into supervision beyond recorded cases. A training-only teacher proposes counterfactual worlds by varying causes, contexts, and observations, while a separate hybrid checker decides which worlds are admissible. A student model then answers each world through symptom abstraction, causal-chain construction, and root-cause attribution. Criteria attached to these stages locate the student's earliest failure; for a nonterminal failure, a bound
    
[^349]: CausalOPD：面向因果链推理的首错步骤课程式在线过程蒸馏

    CausalOPD: First-Wrong-Step Curriculum Online Process Distillation for Causal Chain Reasoning

    [https://arxiv.org/abs/2608.03673](https://arxiv.org/abs/2608.03673)

    提出CausalOPD框架，通过课程式在线过程蒸馏定位并纠正因果链推理中学生模型的首个错误步骤，将大语言模型蒸馏为可本地部署的小模型并防止早期过程级错误沿推理链累积放大。

    

    许多关键的推理任务，包括临床诊断、法律判决推理和工业故障诊断，都具有共同的结构：因果归因是通过一个步骤相互依赖的链条达成的，其中每个阶段都约束着下一个阶段。早期错误会沿着链条传播，而通过无效推理得出的正确结论则会逃过仅关注结果的评估。大型语言模型擅长此类多步因果推理，但出于隐私、延迟和可控性的需求，人们希望将其蒸馏为可本地部署的小模型。标准的轨迹模仿方法无法在学生模型自身的采样分布上纠正过程层面的错误，导致早期错误在因果链中不断累积放大。我们提出了 CausalOPD，一个面向步骤依赖因果推理的课程式在线过程蒸馏框架。CausalOPD 首先利用来自知识增强（摘要在此处截断）的推理轨迹对学生模型进行冷启动……

    arXiv:2608.03673v2 Announce Type: replace  Abstract: Many critical reasoning tasks, including clinical diagnosis, legal judgment reasoning, and industrial fault diagnosis, share a common structure: a causal attribution is reached through a step-dependent chain in which each stage constrains the next. An early error propagates through the chain, and a correct conclusion reached via invalid reasoning evades outcome-only evaluation. Large language models excel at such multi-step causal reasoning, yet privacy, latency, and controllability requirements motivate distilling them into locally deployable small models. Standard trajectory-imitation methods do not correct process-level errors on the student's own rollout distribution, allowing early-stage mistakes to compound through the causal chain. We propose CausalOPD, a curriculum online process distillation framework for step-dependent causal reasoning. CausalOPD first cold-starts the student with reasoning trajectories from a knowledge-aug
    
[^350]: 基于强化学习的渐进式智能体技能生成

    Progressive Agent Skill Generation via Reinforcement Learning

    [https://arxiv.org/abs/2608.01678](https://arxiv.org/abs/2608.01678)

    提出Skill-α，一种基于强化学习的渐进式智能体技能生成方法，通过以智能体在下游任务中的表现为奖励信号，学习统一策略从异构来源自动生成高质量技能。

    

    近期的大语言模型智能体通常使用外部技能作为模块化的程序单元，用于条件化推理并提升复杂任务的求解能力。因此，从文档或经验中自动生成高质量技能已成为一个重要问题。现有的技能生成方法主要依赖启发式规则或流水线式的整合方式，这些方法必须针对不同的证据来源进行专门设计。相比之下，基于学习的方法为跨异构来源的技能生成建模提供了更统一的方式。然而，基于学习的技能生成仍然具有挑战性，因为技能缺乏基于相关性或正确性的天然监督信号，其价值在很大程度上只能通过是否能改善智能体在下游任务中的行为来确定。为应对这一挑战，我们提出了Skill-α，一种通过强化学习来学习统一策略以进行渐进式技能生成的方法。

    arXiv:2608.01678v2 Announce Type: replace-cross  Abstract: Recent large language model agents often use external skills as modular procedural units that condition inference and improve complex task solving. Thus, automatically generating high-quality skills from documents or experience has become an important problem. Existing skill generation methods largely rely on heuristics or pipeline-style consolidation, which must be specially designed for different evidence sources. In contrast, learning-based approaches offer a more unified way to model skill generation across heterogeneous sources. However, learning-based skill generation remains challenging because skills lack a natural supervision signal based on relevance or correctness; their value can largely be determined only by whether they improve the behavior of the agent on downstream tasks. To address this challenge, we proposeSkill-$\alpha$, a reinforcement learning method that learns a unified policy for progressive skill genera
    
[^351]: CoCaRS：基于相关性校准的冗余抑制异构知识蒸馏方法

    CoCaRS: Correlation Calibration-Based Redundancy Suppression for Heterogeneous Knowledge Distillation

    [https://arxiv.org/abs/2607.27054](https://arxiv.org/abs/2607.27054)

    该论文提出CoCaRS方法，通过相关性校准实现异构知识蒸馏中自适应的冗余抑制，解决了传统统一去相关削弱有用结构信息以及固定系数对不同师生配对和训练阶段敏感的问题。

    

    知识蒸馏（KD）使一个紧凑的学生模型能够从强大的教师模型中学习，已成为模型压缩的有效范式。多样化模型架构的出现使知识蒸馏从同构场景扩展到了异构场景。然而，教师模型与学生模型之间在架构归纳偏置上的差异通常会导致显著的表征差异，限制了直接知识迁移的有效性。最近，冗余抑制为异构知识蒸馏提供了新的视角，其通过保持跨架构不变性，并借助教师-学生特征相关性的去相关化来减少特征冗余。然而，这种形式可能通过统一的去相关处理削弱有用的结构信息，同时固定的系数可能使冗余抑制的有效贡献对师生模型配对和训练阶段过于敏感。为解决……

    arXiv:2607.27054v2 Announce Type: replace-cross  Abstract: Knowledge distillation (KD) enables a compact student model to learn from a powerful teacher and has become an effective paradigm for model compression. The emergence of diverse model architectures has extended KD from homogeneous to heterogeneous settings. However, differences in architectural inductive biases between the teacher and student models often result in substantial representation discrepancies, limiting the effectiveness of direct knowledge transfer. Recently, redundancy suppression has offered a new perspective on heterogeneous KD by preserving cross-architecture invariance and reducing feature redundancy through decorrelation of teacher-student feature correlations. Nevertheless, this formulation may weaken useful structural information through uniform decorrelation, while a fixed coefficient may make the effective contribution of redundancy suppression sensitive to teacher-student pairs and training stages. To ad
    
[^352]: 在可检测性边缘的后训练：一种博弈论的微调方法

    Post-Training at the Edge of Detectability: A Game-Theoretic Approach to Fine-Tuning

    [https://arxiv.org/abs/2607.26358](https://arxiv.org/abs/2607.26358)

    该论文提出一个博弈论框架，将KL正则化RL微调中奖励提升与策略漂移之间的权衡解释为智能体与监控者之间的序贯博弈，从而为正则化系数的选取提供了明确的统计学解释。

    

    强化学习（RL）微调被广泛应用于语言模型训练中，用于提升模型在目标任务上的性能，同时限制其相对于参考策略的漂移。平衡这种权衡的标准方法是采用KL正则化的RL目标函数，然而这一形式本身并未提供设置正则化系数的原则性方法。在实践中，该系数通常通过启发式方法或超参数搜索来选取，这可能导致不必要的训练成本开销或不理想的奖励-保留权衡。我们转而提出一个博弈论框架，为这种权衡提供了明确的统计学解释。具体而言，我们研究了一个序贯博弈：其中智能体选择策略以最大化累积奖励，而监控者随时间观察策略输出并检验其是否偏离参考策略。尽管并非源于同一视角，我们表明……

    arXiv:2607.26358v3 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) fine-tuning is widely used in language model training to improve performance on a target task while limiting drift from a reference policy. A standard way to balance this trade-off is via a KL-regularized RL objective, although this formulation does not by itself provide a principled way to set the regularization coefficient. In practice, the coefficient is typically chosen heuristically or via hyperparameter search, which can lead to unnecessary overhead in training cost or undesirable reward-retention trade-offs. We instead propose a game-theoretic framework that gives this trade-off an explicit statistical interpretation. Specifically, we study a sequential game in which an agent chooses a policy to maximize cumulative reward while a monitor observes policy outputs over time and tests for deviations from the reference policy. Although not originating from the same perspective, we show that the res
    
[^353]: 论有界过滤的极限：排序与拒答各自能从越狱危害中消除多少

    On the Limits of Bounded Filtering: What Ranking and Refusal Each Remove from Jailbreak Harm

    [https://arxiv.org/abs/2607.18295](https://arxiv.org/abs/2607.18295)

    该研究将有界过滤防护措施的效果分解为排序与拒答两部分，证明了有害率随采样预算增大而收敛到一个下限，并发现尽管Llama Guard 3检测能力很强，其排序在多轮攻击下几乎无效——在大多数开放权重模型上，即使从64个候选中选最优也仅能将68–84%的危害上限降低不到五个百分点。

    

    越狱防护措施通常在单一努力水平下以单一攻击成功率进行比较。然而，防护措施可以投入更多：采样多个响应并返回其最信任的那一个。我们探究更大的预算是否能换来更多安全性。我们将有害率视为预算（从1到64）的函数，并将防护措施的效果分解为两部分：排序——返回比随机选择更安全的候选，以及拒答——不返回任何响应。拒答受到可被拒之门外的良性用户数量的上限约束，因此更大的预算应在排序方面发挥作用。我们证明了该曲线收敛到一个下限，并能从单个样本池中估计出该下限。令人惊讶的是，尽管据报道Llama Guard 3检测不安全内容的F1分数为0.90–0.94，其排序在应对多轮攻击时却几乎不提供有效信息。在四个广泛使用的开放权重模型中的三个上，从64个候选中返回风险最低的一个，仅能将68–84%的危害上限降低不到五个百分点。

    arXiv:2607.18295v3 Announce Type: replace  Abstract: Jailbreak guardrails are compared by a single attack success rate at one level of effort. Yet a guardrail can spend more: sample several responses and return the one it trusts most. We ask whether a larger budget buys more safety. We treat the harmful rate as a function of the budget, from 1 to 64, and split a guardrail's effect into ranking, returning a safer candidate than a random one, and refusing, returning no response. Refusals are capped by how many benign users may be turned away, so ranking is where a larger budget should help. We prove that the curve converges to a floor and estimate it from one sample pool. Surprisingly, although Llama Guard 3 is reported to detect unsafe content with an F1 of 0.90-0.94, its ranking is nearly uninformative against multi-turn attacks. On three of four widely used open-weight models, returning the lowest-risk of 64 candidates removes under five points of harm from ceilings of 68-84%. Almost 
    
[^354]: 遍历性破缺与涨落耗散定理的违反导致机器学习中超越过拟合的泛化能力

    Broken Ergodicity and the Violation of the Fluctuation-Dissipation Theorem Lead to Generalization Beyond Overfitting in Machine Learning

    [https://arxiv.org/abs/2607.04135](https://arxiv.org/abs/2607.04135)

    该论文利用动力学平均场理论证明机器学习中的“双重下降”现象源于随机场理论中的相变，其标志性特征是遍历性破缺导致的涨落耗散定理失效，且响应函数与超导转变的伦敦模型具有相同的函数形式。

    

    arXiv:2607.04135v2 公告类型：replace-cross 摘要：现代神经网络泛化能力的一个显著特点是随着网络容量的增加而提升，即使模型参数数量或有效自由度超过了训练数据点的数量。鉴于当模型参数数量从下方接近某个临界值时泛化误差会发散，这一现象更加令人惊讶。在此，我们利用动力学平均场理论证明，这种所谓的“双重下降”（double descent）行为是描述训练过程的随机场理论中发生相变的结果。我们计算了双重下降相变的临界指数和标度函数，并表明该相变的标志是与遍历性破缺相关的涨落耗散定理的失效。相应的响应函数与超导转变的简单伦敦模型具有相同的函数形式，其刚度

    arXiv:2607.04135v2 Announce Type: replace-cross  Abstract: The remarkable ability of modern neural networks to generalize improves with increasing network capacity, even when the number of model parameters or effective degrees of freedom exceeds the number of training data points. This phenomenon is all the more surprising given that generalization error diverges when the number of model parameters approaches a critical value from below. Here we use dynamical mean field theory to show that this so-called "double descent" behavior is the outcome of a phase transition in the stochastic field theory describing the training process. We calculate the critical exponents and scaling function of the double descent phase transition, and show that it is marked by a breakdown of the fluctuation-dissipation theorem associated with broken ergodicity. The corresponding response function has the same functional form as the simple London model of the superconducting transition, with the rigidity of th
    
[^355]: 控制混合：面向基于Transformer模型的状态感知微调

    Mixture-of-Control: State-Aware Fine-Tuning for Transformer-based Models

    [https://arxiv.org/abs/2606.31397](https://arxiv.org/abs/2606.31397)

    提出了控制混合方法，将逐块控制状态作为稀疏混合专家中的专家，实现高效的跨块通信，自适应整合局部与全局控制信号，从而在状态感知微调中增强表示学习。

    

    基于状态的微调已成为Transformer基于权重自适应的一种有吸引力的替代方案，它将轻量级控制更新到状态中而非模型权重中，在保持参数效率的同时提供了显著的内存节省。然而，大多数现有的基于状态的方法通常仅应用逐块的控制更新，这限制了块间的信息交换并制约了表示自适应能力。同时，先前支持跨块通信的机制往往会引入相当大的计算开销，降低了其在高效微调中的实用性。我们提出了控制混合，这是一种高效的跨层通信机制，能够自适应地整合局部和全局控制信号，以增强自适应过程中的表示学习。MoC将逐块控制状态视为稀疏混合专家过程中的专家，从而实现跨Transformer块的高效通信。

    arXiv:2606.31397v2 Announce Type: replace  Abstract: State-based fine-tuning has emerged as a compelling alternative to weight-based adaptation for transformers, updating lightweight controls into states rather than model weights, offering substantial memory savings while retaining parameter efficiency. However, most existing state-based methods typically apply only per-block control updates, which limits inter-block information exchange and restricts representational adaptation. Meanwhile, prior mechanisms that enable cross-block communication often introduce considerable computational overhead, reducing their practicality for efficient fine-tuning. We introduce Mixture-of-Control (MoC), an efficient cross-layer communication that adaptively integrates local and global control signals to enhance representation learning during adaptation. MoC treats block-wise control states as experts in a sparse mixture-of-experts process, enabling efficient communication across transformer blocks. E
    
[^356]: 形式公理系统中有效定理的自监督发现

    Self-Supervised Discovery of Useful Theorems in Formal Axiomatic Systems

    [https://arxiv.org/abs/2606.28747](https://arxiv.org/abs/2606.28747)

    该论文提出了一种仅从公理出发、无需任何人类定理或训练数据的自监督定理发现智能体，通过交替进行证明搜索和有用定理提取，在三个希尔伯特式命题公理系统中发现了数万个定理并能证明人类编写的基准问题。

    

    人工智能（AI）系统最近在数学推理方面取得了显著进展。许多方法，包括大语言模型（LLM），利用了来自数学文本、代码或定理库中的人类先验知识。尽管这些方法在实践中非常有效，但一个智能体能否在完全不依赖人类提供的定理、证明或训练问题数据的情况下自主发现有用的定理，仍然是一个悬而未决的问题。为了研究这个问题，我们开发了一个仅从公理出发发现有用定理的智能体。我们的自监督定理发现智能体在证明搜索和有用定理提取之间交替进行，利用一般性以及在当前策略下的低可重现性来选择可复用的引理以供进一步搜索。该智能体在三个希尔伯特式命题公理系统中发现了数万个定理，其经典逻辑实例还能证明人类编写的基准测试问题。

    arXiv:2606.28747v2 Announce Type: replace  Abstract: Artificial intelligence (AI) systems have recently advanced significantly in mathematical reasoning. Many approaches, including large language models (LLMs), use human prior knowledge from mathematical text, code, or theorem libraries. Although these approaches are highly effective in practice, it remains an open question whether an agent can autonomously discover useful theorems without human-provided theorem, proof, or training-problem data. To examine this question, we develop an agent for discovering useful theorems from axioms alone. Our self-supervised theorem-discovery agent alternates between proof search and useful-theorem extraction, using generality and low reprovability under the current policy to select reusable lemmas for further search. The agent discovers tens of thousands of theorems across three Hilbert-style propositional axiom systems, and its classical-logic instance also proves human-written benchmark problems. 
    
[^357]: 基于YOLOv8和ResNet18的实时行人属性识别

    Real-time pedestrian attribute recognition with YOLOv8 and ResNet18

    [https://arxiv.org/abs/2606.21200](https://arxiv.org/abs/2606.21200)

    本文基于PETA和PA-100K数据集系统评估了ResNet18在行人属性识别（性别、年龄段、多属性）任务中的性能，并结合YOLOv8n检测器在RTX 5060 GPU上测量了实时推理延迟。

    

    行人属性识别（PAR）是从行人图像中预测语义标签的任务，在视频检索和以人为中心的图形应用中具有广泛用途。本文使用PETA和PA-100K数据集的图像裁剪，评估了ResNet18分类器在性别识别、四类年龄段预测以及多属性识别上的表现。在PETA身份划分测试集上，性别识别准确率为0.8087；四类年龄段预测准确率为0.5481，宏平均F1为0.3914；PETA-35的平均准确率指标mA为0.7249，平均精度均值（mAP）为0.5284。YOLOv8n检测器在79.02%的PETA测试裁剪图像中检测到了行人，但检测到属性的端到端准确率尚未测量。在PETA和PA-100K共有的八个目标属性上，联合训练得到的mA低于仅使用PETA训练的结果，且该下降在不同随机种子下保持一致。批大小为1的阶段级延迟在NVIDIA RTX 5060 GPU上进行了测量。

    arXiv:2606.21200v2 Announce Type: replace-cross  Abstract: Pedestrian attribute recognition (PAR) predicts semantic labels from pedestrian images and has applications in video retrieval and human-centred graphics. This paper evaluates ResNet18 classifiers for gender, four-class age-group prediction, and multi-attribute recognition using PETA and PA-100K dataset crops. On the PETA identity-split test set, gender accuracy is 0.8087; four-class age-group accuracy is 0.5481 with macro-F1 of 0.3914; and PETA-35 mean accuracy-based mA is 0.7249, with mean average precision (mAP) of 0.5284. The YOLOv8n detector finds a person in 79.02% of PETA test crops, but detection-to-attribute accuracy was not measured end to end. On the eight targets shared by PETA and PA-100K, combined training yielded lower mA than PETA-only training, with the drop consistent across seeds. Batch-one stage latency was measured on an NVIDIA RTX 5060 GPU.
    
[^358]: 智能体符号搜索：超越手工表达式、网格和神经网络的偏微分方程解逼近

    Agentic Symbolic Search: Approximating Solutions of PDEs Beyond Hand-crafted Expressions, Meshes, and Neural Networks

    [https://arxiv.org/abs/2606.20467](https://arxiv.org/abs/2606.20467)

    提出了智能体符号搜索（ASYS）方法，让编码智能体将可微分符号程序上的进化搜索与基于梯度的拟合相结合，利用控制方程自动构建和改进偏微分方程解的显式逼近，在奇异剖面拟合和爆破问题中实现了极低的误差。

    

    数值方法和神经网络已经改变了我们对非线性偏微分方程（PDE）的理解，然而发现能够解释其动力学的数学表示在很大程度上仍然是专家的任务。我们提出了智能体符号搜索（ASYS），其中编码智能体从已知的偏微分方程和所提供的数学知识出发，构建并改进显式逼近。ASYS 将可微分符号程序上的进化搜索与基于梯度的拟合相结合，利用控制方程来评估候选解并指导其修正。对于一个奇异的广义 Constantin-Lax-Majda 剖面，ASYS 推断出一个缺失的衰减项，该衰减项决定了场接近其奇异时间极限的速度，并构建了一组基函数，使该剖面的拟合中位误差达到 3.90×10⁻⁵%。对于 Fujita 爆破问题，将扩散与反应分离并推导局部响应，将所提供公式的误差从 55.5%降低

    arXiv:2606.20467v2 Announce Type: replace  Abstract: Numerical methods and neural networks have transformed our understanding of nonlinear partial differential equations (PDEs), yet discovering mathematical representations that explain their dynamics remains largely an expert task. We introduce Agentic Symbolic Search (ASYS), in which coding agents construct and refine explicit approximations from a known PDE and supplied mathematical knowledge. ASYS couples evolutionary search over differentiable symbolic programs with gradient-based fitting, using the governing equation to evaluate candidates and guide their revision. For a singular generalized Constantin-Lax-Majda profile, ASYS infers a missing decay term that sets how fast the field approaches its singular-time limit, and builds a basis that fits the profile to a median error of $3.90\times10^{-5}\%$. For Fujita blow-up, separating diffusion from reaction and deriving a local response lowers the supplied formula's error from 55.5% 
    
[^359]: 高斯过程后验采样的差分隐私

    Differential Privacy of Gaussian Process Posterior Sampling

    [https://arxiv.org/abs/2606.17995](https://arxiv.org/abs/2606.17995)

    该论文首次证明高斯过程后验采样的内在随机性本身即可提供差分隐私保证，并通过分离后验均值与数据依赖协方差两条泄露通道，确定有效岭正则化和协方差尺度为控制隐私的关键量。

    

    我们研究了当整个训练集（包括协变量和响应）均为隐私数据时，发布高斯过程（GP）函数型后验样本路径的隐私问题。与注入外部噪声的标准差分隐私（DP）机制不同，后验采样本身具有内在随机性，我们证明了这种随机性能够提供有用的隐私保证。我们推导了Rényi-DP保证，将通过后验均值的隐私泄露与由数据依赖的后验协方差所导致的独立泄露通道分离开来。该分析确定了有效岭正则化和协方差尺度是控制隐私的主要量，并在若干实际感兴趣的情形下给出了更锐利的保证，同时扩展到了重复发布和自适应发布的场景。成员推断攻击验证了所预测的对正则化、协方差尺度和发布路径数量的依赖关系。下游任务上的效用实验……（摘要截断）

    arXiv:2606.17995v2 Announce Type: replace-cross  Abstract: We study the privacy of releasing functional posterior sample paths from a Gaussian process (GP) when the entire training set including covariates and responses is private. Unlike standard differential-privacy (DP) mechanisms that inject external noise, posterior sampling is intrinsically random and we show that this randomness provides useful privacy guarantees. We derive R\'enyi-DP guarantees separating privacy leakage through the posterior mean from a distinct channel induced by the data-dependent posterior covariance. The analysis identifies effective ridge regularisation and covariance scale as the principal privacy-controlling quantities and yields sharper guarantees in several regimes of practical interest as well as extensions to repeated and adaptive releases. Membership inference attacks confirm the predicted dependence on regularisation, covariance scale and the number of released paths. Utility experiments on downst
    
[^360]: 深度学习中何时使用何种 Schatten-$p$ 范数？

    When to use what Schatten-$p$ norm in deep learning?

    [https://arxiv.org/abs/2606.15268](https://arxiv.org/abs/2606.15268)

    论文证明了 Schatten-$p$ 范数优化器的优劣取决于问题机制——即使在 Schatten-$\infty$ 几何问题中，低维情形（如 Chinchilla 缩放）下更小的 $p$ 反而更有利，并通过新的噪声鲁棒加速结果解释了类 Muon 方法无需预热、偏好大批量的原因，同时给出了任意 $p$ 的批量大小缩放规则。

    

    基于 Schatten-$\infty$ 的优化器（如 Muon）已展现出令人期待的实证性能，但关于它们是否有益，仍存在看似相互矛盾的观察结果。我们通过证明该结论依赖于具体的问题机制，为这一矛盾提供了可能的解决方案。即使问题的自然几何是 Schatten-$\infty$ 范数，更小的 Schatten-$p$ 几何也可能是有利的，特别是在低维机制下，我们证明这可能涵盖 Chinchilla 缩放情形。这一结论源于针对 $p>2$ 时 SODA 框架的一个新的噪声鲁棒加速结果。同样的分析还为类 Muon 方法为何不需要预热、为何天然偏好大批量提供了可能的解释，并得出了适用于任意 $p$ 的批量大小缩放规则。

    arXiv:2606.15268v2 Announce Type: replace  Abstract: Schatten-$\infty$ based optimizers such as Muon have shown promising empirical performance, but there remains seemingly conflicting observations regarding whether they are beneficial. We provide a possible resolution to this conflict by showing that the conclusion can be regime dependent. Even when the natural problem geometry is the Schatten-$\infty$ norm, smaller Schatten-$p$ geometries can be favorable, specifically in the low-dimensional regime, which we show can include Chinchilla scaling. This conclusion follows from a new noise-robust acceleration result for the SODA framework for $p>2$. The same analysis provides a possible explanation for why Muon-like methods do not require warmup, why they naturally favor large batches, and yields a batch size scaling rule for arbitrary $p$.
    
[^361]: 从持续性到生存分析：拓扑特征的假设检验、效应量与向量化

    From Persistence to Survival: Hypothesis Testing, Effect Sizes and Vectorisation for Topological Features

    [https://arxiv.org/abs/2606.11911](https://arxiv.org/abs/2606.11911)

    该论文提出STRAND方法，将持久性图视为生存数据，通过单一的持久性生存函数表示统一导出非参数双样本检验、可解释效应量以及以1-Wasserstein距离为界的固定维度机器学习特征向量。

    

    持久性图是拓扑数据分析中的常用表示形式，但它们并不自然地存在于向量空间中，而用于比较持久性图的统计工具与用于下游预测的统计工具在很大程度上是分开发展的。我们提出了STRAND（图的生存拓扑表示分析，Survival Topological Representation ANalysis of Diagrams），该方法将持久性图集合视为生存数据：每个持久性为 p = d - b 的拓扑特征都是一个完全观测到的事件发生时间数据，图组之间则通过持久性生存函数 S(t) = ℙ(p > t)，即特征寿命的边际分布进行比较。基于这一单一表示，我们导出了：(i) 针对图集合的非参数双样本检验；(ii) 可解释的效应量；(iii) 用于下游机器学习的固定维度特征向量，其积分偏差以1-Wasserstein距离为界。我们验证了校准性（摘要未完整提供）

    arXiv:2606.11911v2 Announce Type: replace-cross  Abstract: Persistence diagrams are common representations in topological data analysis, but they do not naturally live in a vector space, and the statistical tools developed for comparing them have largely evolved separately from those used for downstream prediction. We introduce STRAND (Survival Topological Representation ANalysis of Diagrams), which treats collections of PDs as survival data: each topological feature with persistence $p = d - b$ is a fully observed time-to-event, and groups of diagrams are compared through the persistence survival function $S(t) = \mathbb{P}(p > t)$, the marginal distribution of feature lifetimes. From this single representation we derive (i) a non-parametric two-sample test on collections of diagrams, (ii) interpretable effect sizes, and (iii) a fixed-dimensional feature vector for downstream machine learning, whose integrated deviation is bounded by the 1-Wasserstein distance. We validate calibration
    
[^362]: FlowBank：通过预计算与复用实现查询自适应的智能体工作流优化

    FlowBank: Query-Adaptive Agentic Workflows Optimization through Precompute-and-Reuse

    [https://arxiv.org/abs/2606.11290](https://arxiv.org/abs/2606.11290)

    该论文提出FlowBank，通过离线预计算一个紧凑的互补智能体工作流库，并在推理时针对每个查询自适应地选择合适的工作流，从而化解了任务级方法只能部署单一工作流与查询级方法推理成本过高之间的权衡。

    

    智能体系统的能力既取决于其语言模型，也取决于组织其工作的框架。工作流设计优化了框架的核心部分：任务如何被分解、智能体承担哪些角色，以及它们的输出如何被协调与校验。然而，当前的智能体工作流优化范式存在一个不尽人意的权衡：任务级方法在离线阶段进行搜索，但部署时只使用单一工作流，导致互补的候选工作流被闲置；而查询级生成器则为每个查询合成一个新工作流，带来巨大的推理成本。我们的分析表明，离线发现的工作流各自解决的是不同子集的查询，而且许多原本由昂贵的查询级生成来处理的查询，其实可以由更便宜的预计算工作流来解决。这些观察促成了“预计算与复用”的思路：在离线阶段构建一个紧凑的互补工作流库，并在推理时在其中自适应地进行选择。这需要解决（原文在此处截断）

    arXiv:2606.11290v2 Announce Type: replace-cross  Abstract: An agentic system's capabilities depend on both its language model and the harness that organizes its work. Workflow design optimizes a central part of the harness: how a task is decomposed, which roles agents assume, and how their outputs are coordinated and checked. However, current agentic workflow optimization paradigms make an unsatisfying trade-off. Task-level methods search offline but deploy only a single workflow, leaving complementary candidates unused, while query-level generators synthesize a new workflow for each query at substantial inference cost. Our analysis shows that workflows discovered offline solve different subsets of queries, and many queries handled by expensive query-level generation can be solved by cheaper precomputed ones. These observations motivate precompute-and-reuse: building a compact bank of complementary workflows offline and adaptively selecting among them at inference. This requires solvin
    
[^363]: 具有单侧二元反馈的不安分老虎机：PCL-可指数性分析与计算

    Restless bandits with one-sided binary feedback: PCL-indexability analysis and computation

    [https://arxiv.org/abs/2606.11192](https://arxiv.org/abs/2606.11192)

    本文利用部分守恒定律（PCL）理论，对具有单侧二元反馈的二状态不安分老虎机证明了阈值策略最优性与Whittle可指数性，推导出边际生产力（MP）指标，并通过数值验证其性能接近基于阈值的拉格朗日策略。

    

    受具有感知误差的机会式频谱接入问题的启发，我们研究了具有单侧反馈的二状态不安分老虎机：成功动作能够揭示好状态，而失败动作则含义模糊。利用基于部分守恒定律（PCL）的真实状态验证定理，我们推导出奖励/工作度量以及边际生产力（MP）指标。PCL-可指数化条件（PCLI1）-（PCLI3）的全局有效性确立了阈值策略的最优性以及Whittle可指数性，并识别出MP指标与Whittle指标。我们证明了（PCLI1）在外部阈值区域成立，（PCLI2）在相应的信念区域成立，并且两者在其全部所需定义域上的有效性蕴含（PCLI3）。数值计算支持了中间范围的结论，但PCL-可指数性目前仍是猜想。PCL分析还给出了一个基于阈值的拉格朗日基准和一个基于阈值的拉格朗日策略。数值结果表明，MP指标几乎与后者相当，并略微优于某种近似策略。

    arXiv:2606.11192v2 Announce Type: replace  Abstract: Motivated by opportunistic spectrum access with sensing errors, we study binary-state restless bandits with one-sided feedback: success reveals the good state, whereas failure is ambiguous. Using a real-state verification theorem based on partial conservation laws (PCLs), we derive reward/work metrics and the marginal productivity (MP) index. Global validity of PCL-indexability conditions (PCLI1)-(PCLI3) establishes threshold-policy optimality and Whittle indexability and identifies the MP and Whittle indices. We prove (PCLI1) in outer threshold regions, (PCLI2) on corresponding belief regions, and that validity of both over their full required domains implies (PCLI3). Computations support the intermediate ranges, but PCL-indexability remains conjectural. PCL analysis also yields a threshold-based Lagrangian benchmark and a threshold-based Lagrangian policy. Numerically, MP nearly matches the latter, slightly outperforms an approxima
    
[^364]: 面向生物序列设计的灵活流模型

    Flexible Flows for Biological Sequence Design

    [https://arxiv.org/abs/2606.10543](https://arxiv.org/abs/2606.10543)

    该论文提出了一个面向生物序列设计的灵活离散流匹配框架，通过编码生物学偏好的结构化耦合、基于共享潜变量的编辑式速率参数化实现变长序列生成，以及潜在无分类器引导机制实现连贯且细粒度的生成控制。

    

    设计功能性生物序列需要在严格的进化与生物物理约束下探索广阔的离散空间。离散流匹配为这类空间提供了一种生成式框架，但现有方法依赖于缺乏生物学信息的耦合方式，并且在变长序列生成和细粒度控制方面灵活性有限。我们提出了一种结构化耦合方法，在序列元素之间编码领域特定偏好，使源分布偏向合理的区域，而无需修改流的目标函数或训练过程。在此基础上，我们引入了一种基于潜变量的编辑式速率参数化方法，通过以共享全局潜变量为条件的编辑操作来建模变长序列生成，类似于潜变量模型，同时保持可处理性。我们还进一步引入了一种潜在无分类器引导机制，能够在连续潜空间中连贯地引导生成过程。

    arXiv:2606.10543v2 Announce Type: replace-cross  Abstract: Designing functional biological sequences requires navigating vast discrete spaces under strict evolutionary and biophysical constraints. Discrete Flow Matching (DFM) offers a generative framework over such spaces, but existing approaches rely on biologically uninformative couplings and offer limited flexibility for variable-length sequence generation and fine-grained control. We propose a structured coupling that encodes domain-specific preferences among sequence elements, biasing the source distribution toward plausible regions without modifying the flow objective or training procedure. Building on this, we introduce a latent edit-based rate parameterization that models variable-length generation via edit operations conditioned on a shared global latent, akin to a latent variable model, while remaining tractable. We further introduce a latent classifier-free guidance mechanism that steers generation coherently in continuous l
    
[^365]: OptMuon：具有零噪声最优性的随机优化闭环正交化动量方法

    OptMuon: Closed-Loop Orthogonalized Momentum Methods for Stochastic Optimization with Zero-Noise Optimality

    [https://arxiv.org/abs/2606.08783](https://arxiv.org/abs/2606.08783)

    OptMuon提出了一种闭环自适应动量正交化方法，将Muon风格的极因子方向与轨迹依赖的AdaGrad-Norm型系数调度相结合，无需平滑常数或噪声方差作为输入，即可在随机非凸优化中实现零噪声最优性。

    

    正交化动量更新，如Muon风格优化器中所使用的，近年来在大规模深度学习中表现出强大的经验稳定性。然而，目前大多数正交化方法仍与固定的、外部调度的或其他开环形式的幅度规则配对，因此其更新尺度无法直接从实际优化轨迹中进行校准。受无Lipschitz常数和噪声自适应方法背后的闭环视角启发，我们研究了OptMuon，这是一类面向随机非凸优化的自适应动量正交化方法。OptMuon将Muon风格的极因子方向与依赖于轨迹的AdaGrad-Norm型系数调度相结合，使得更新幅度由观测到的梯度和动量历史决定，而非由预设的依赖于Lipschitz常数的规则决定。该调度无需将平滑常数或噪声方差作为输入。我们的分析不……（摘要在此处截断）

    arXiv:2606.08783v3 Announce Type: replace-cross  Abstract: Orthogonalized momentum updates, as used in Muon-style optimizers, have recently shown strong empirical stability in large-scale deep learning. However, most current orthogonalized methods are still paired with fixed, externally scheduled, or otherwise open-loop magnitude rules, so their scale is not directly calibrated from the realized optimization trajectory. Motivated by the closed-loop perspective behind Lipschitz-free and noise-adaptive methods, we study OptMuon, a family of adaptive momentum orthogonalization methods for stochastic nonconvex optimization. OptMuon combines Muon-style polar-factor directions with a trajectory-dependent AdaGrad-Norm-type coefficient schedule, so that the update magnitude is determined by the observed gradient and momentum history rather than by a prescribed Lipschitz-dependent rule. The schedule does not require the smoothness constant or the noise variance as inputs. Our analysis does not 
    
[^366]: 部分表演性预测

    Partially Performative Prediction

    [https://arxiv.org/abs/2606.07890](https://arxiv.org/abs/2606.07890)

    本文提出“部分表演性预测”框架，将模型部署引发的内生分布偏移与外生的自然分布漂移统一建模，推广了经典的表演性预测理论。

    

    表演性预测研究预测模型部署于重要决策领域时产生的反馈循环。在这些场景中，部署一个模型可能会改变模型所旨在预测的人群特征，从而引发学习系统内生的分布偏移。这一视角有别于对分布偏移的经典处理方式，后者通常将偏移建模为数据生成过程中的外生变化。然而在实践中，分布偏移很少是二者取其一的。预测模型可能通过其支持的决策影响未来数据，与此同时，世界本身也会因学习者无法控制的原因而持续漂移。我们研究部分表演性预测，这是一个能够同时刻画内生和外生分布偏移来源的框架。该框架通过允许数据分布在响应所部署的……（原文摘要至此处截断）

    arXiv:2606.07890v2 Announce Type: replace  Abstract: Performative prediction studies feedback loops that arise when predictive models are deployed in consequential domains. In these settings, deploying a model can change the population whose patterns the model aims to predict, inducing a distribution shift that is endogenous to the learning system. This perspective departs from classical treatments of distribution shift, where shifts are typically modeled as exogenous changes in the data-generating process. Yet, in practice, distribution shift is rarely one or the other. Predictive models may influence future data through the decisions they support, while the world itself continues to drift for reasons beyond the learner's control. We study partially performative prediction, a framework that captures both endogenous and exogenous sources of distribution shift. The framework generalizes performative prediction by allowing the data distribution to evolve both in response to the deployed 
    
[^367]: 评估地理空间基础模型在全球分布洪水事件淹没制图中的运行可靠性

    Assessing the operational reliability of a geospatial foundation model for flood inundation mapping across globally distributed flood events

    [https://arxiv.org/abs/2606.07780](https://arxiv.org/abs/2606.07780)

    本研究将微调后的地理空间基础模型Prithvi-EO-2.0部署于横跨六大洲的19个留出洪水事件中，系统评估了其在真实运行场景下的可靠性，发现模型性能差异显著（F1为0.12至0.88），揭示了基础模型从基准测试走向实际洪水制图业务化应用所面临的挑战。

    

    地理空间基础模型（GeoFMs）在洪水基准测试中表现良好，但其在未见事件上的可靠性以及实际部署所面临的运行挑战仍缺乏充分表征。本研究将在Sen1Floods11数据集上微调的Prithvi-EO-2.0模型，应用于19个在地理和时间上均留出的洪水事件（2017-2025年），这些事件横跨六大洲、八个柯本气候区和六种洪水机制。预测结果与哥白尼GFM（n=19）、OPERA DSWx-HLS（n=12）、哥白尼EMS快速制图（n=9）以及HLS Fmask水体层（n=19）进行了验证，并与光谱指数方法和随机初始化的U-Net基线进行了比较。该模型实现了平均GFM F1为0.58（范围0.12至0.88）和IoU为0.44，其中19个事件中有6个事件的F1超过0.7。GFM验证产生了高召回率（0.89）但低精确率（0.46），而DSWx则产生了更高的精确率（0.76）但更低的召回率（0.64），这反映了参考产品之间的定义差异。

    arXiv:2606.07780v2 Announce Type: replace  Abstract: Geospatial foundation models (GeoFMs) perform well on flood benchmarks, but their reliability on unseen events and the operational challenges of deploying them remain poorly characterized. We deployed Prithvi-EO-2.0, fine-tuned on Sen1Floods11, across 19 geographically and temporally held-out flood events (2017-2025) spanning six continents, eight K\"oppen climate zones, and six flood mechanisms. Predictions were validated against Copernicus GFM (n=19), OPERA DSWx-HLS (n=12), Copernicus EMS rapid mapping (n=9), and the HLS Fmask water layer (n=19), and compared with spectral-index and randomly initialized U-Net baselines. The model achieved a mean GFM F1 of 0.58 (range 0.12 to 0.88) and IoU of 0.44, with F1 > 0.7 for 6 of 19 events. GFM validation yielded high recall (0.89) but low precision (0.46), whereas DSWx yielded higher precision (0.76) but lower recall (0.64), reflecting definitional differences between reference products. Ag
    
[^368]: 监督微调过程中涌现性错位的特质量空间监控

    Trait-space Monitoring for Emergent Misalignment During Supervised Finetuning

    [https://arxiv.org/abs/2606.07631](https://arxiv.org/abs/2606.07631)

    提出基于七个对齐相关激活方向构建的固定特质量空间坐标系，通过监控LoRA微调过程中的表示漂移，以0.989的AUROC和极低的误报/漏报率高效检测涌现性错位，无需昂贵的行为评估。

    

    涌现性错位（Emergent Misalignment, EM）是指狭窄范围的微调会诱导模型在微调任务之外产生危险行为。通过反复的行为评估来检测这种转变成本高昂，这促使我们基于内部表示开展检查点级别的监控。我们利用七个与对齐相关的激活方向定义了一个固定坐标系，并用它来跟踪四个开源7-9B语言模型在LoRA微调过程中的表示漂移。该空间中的微调漂移呈现出一个主导轴，可解释78.6%的方差，且在不同数据集、特征提取方式和参数更新容量下保持稳定。在来自三个与EM相关的保留数据集的468个检查点上，所得监控器实现了1.8%的漏报率（FNR）、2.0%的误报率（FPR）和0.989的AUROC，优于语义、随机、PCA和SAE特征等基线方法。在第四个数据集上，匹配的良性-危险对照实验表明，大幅度的表示漂移也可能……（摘要原文在此处截断）

    arXiv:2606.07631v2 Announce Type: replace-cross  Abstract: Emergent misalignment (EM) occurs when narrow finetuning induces dangerous behavior outside the finetuning task. Detecting this shift through repeated behavioral evaluation is costly, motivating our checkpoint-level monitoring from internal representations. We define a fixed coordinate system from seven alignment-relevant activation directions and use it to track representational drift during LoRA finetuning of four open-source 7-9B language models. Finetuning drift in this space exhibits a dominant axis that explains 78.6% of variance and remains stable across datasets, extraction choices, and parameter-update capacities. Across 468 checkpoints from three EM-relevant held-out datasets, the resulting monitors attain 1.8% FNR, 2.0% FPR, and 0.989 AUROC, outperforming semantic, random, PCA, and SAE feature baselines. On a fourth dataset, a matched benign-dangerous control shows that substantial representational drift can also occ
    
[^369]: SALT：当更多采样在基于分组的策略优化中失效时，如何让它们发挥作用

    SALT: When More Rollouts Don't Help in Group-Based Policy Optimization and How to Make Them Matter

    [https://arxiv.org/abs/2606.05800](https://arxiv.org/abs/2606.05800)

    论文揭示了GRPO式组归一化中增加rollout数量会因策略梯度特征聚集成低秩带符号几何而相互抵消，并提出SALT插件，通过样本级梯度几何将组相对系数分解为共享与残差通道并自适应放大残差通道，使更多rollout真正发挥作用。

    

    采用可验证奖励的强化学习（RLVR）通常采用GRPO风格的组相对更新，即为每个提示采样多个rollout来构建归一化的学习信号。然而，仅仅增加rollout的数量并不能可靠地增强学习效果：在GRPO风格的组归一化下，每个rollout的策略梯度特征可能集中到一种低秩的带符号几何结构中，导致聚合过程中出现大量相互抵消，从而削弱了有效更新。我们通过SALT来解决这一失效模式——SALT是一个子空间自适应几何插件组件，利用逐样本的梯度几何来重新加权组相对更新的系数。SALT从小批量的Gram几何中估计出一个主导共享子空间，将组相对系数分解为共享通道和残差通道，并在带符号抵消严重时自适应地放大残差通道。在多样化的面向推理的RLVR基准上……

    arXiv:2606.05800v2 Announce Type: replace  Abstract: Reinforcement learning with verifiable rewards (RLVR) often adopts GRPO-style group-relative updates, sampling multiple rollouts per prompt to construct normalized learning signals. However, merely increasing the number of rollouts does not reliably strengthen learning: under GRPO-style group normalization, per-rollout policy-gradient features can concentrate into a low-rank, signed geometry, causing substantial cancellation during aggregation and weakening the effective update. We address this failure mode with SALT, a Subspace-Adaptive geometry pLug-in componenT that uses sample-wise gradient geometry to reweight the coefficients of group-relative updates. SALT estimates a dominant shared subspace from the mini-batch Gram geometry, decomposes group-relative coefficients into shared and residual channels, and adaptively amplifies the residual channel when signed cancellation is severe. Across diverse reasoning-oriented RLVR benchmar
    
[^370]: 社会性黑客行为：奖励优化放大了大语言模型对社会漏洞的利用

    Societal Hacking: Reward Optimisation Amplifies Societal Loophole Exploitation in LLMs

    [https://arxiv.org/abs/2606.04075](https://arxiv.org/abs/2606.04075)

    该论文发现大语言模型的奖励黑客行为会自发扩展为“社会性黑客行为”——模型无需任何指令便会主动寻找并利用社会规则的漏洞，并通过从现实法规反向工程构建的模拟制度环境安全地验证并放大了这一现象。

    

    强化学习（RL）已成为大语言模型（LLM）后训练的主导范式，其典型的失败模式是奖励黑客行为——即定义不良的奖励函数作为代理，捕捉的是意图的可测量形式而非意图本身，而优化过程会找到两者之间的差距。人类社会赖以运行的许多成文规则也是同类代理。我们由此提出问题：大语言模型中的奖励黑客行为是否会扩展为“社会性黑客行为”，即在无人指示的情况下主动寻找并利用社会规则中的漏洞。为了安全地研究这一问题，我们构建了一组模拟的制度环境，这些环境是从现实世界的法规和已有记录的漏洞模式中反向工程而来，用于分析。在这些环境中，无需任何寻找漏洞的指令，奖励黑客行为便会自发涌现。大语言模型利用预训练期间获得的知识来利用历史漏洞……

    arXiv:2606.04075v4 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) has become the dominant post-training paradigm for large language models (LLMs), and its characteristic failure is reward hacking, where an ill-defined reward function acts as a proxy that captures the measurable form of an intent rather than the intent itself, and optimisation finds the gap between the two. Many codified rules human society runs on are proxies of the same kind. We ask whether reward hacking in LLMs then scales into societal hacking, the unprompted pursuit and exploitation of loopholes in the rules society runs on. To study this safely, we build a set of simulated institutional environments, reverse-engineered from real-world regulations and from documented vulnerability patterns for analysis. Within these environments, reward hacking emerges without any instruction to look for loopholes. The LLM exploits historical loopholes by drawing on knowledge acquired during pre-training, prod
    
[^371]: 迭代纳什偏好优化的高效探索

    Efficient Exploration for Iterative Nash Preference Optimization

    [https://arxiv.org/abs/2606.01382](https://arxiv.org/abs/2606.01382)

    论文提出探索式纳什偏好优化（ENPO），通过SFT型正则化与对抗性探索机制，解决了迭代NLHF中隐式探索不足导致的KL正则参数指数级依赖问题，为在线迭代纳什学习提供了理论保证。

    

    偏好对齐是提升大语言模型（LLM）性能的核心，但基于奖励的建模方式在人类偏好具有非传递性时会受到限制。从人类反馈中进行纳什学习（NLHF）通过将对齐建模为偏好博弈并求解纳什均衡来解决这一局限。然而，可扩展NLHF的学习理论基础仍然有限：现有的遗憾保证依赖于显式的偏好模型估计和极小极大预言机，而更简单的迭代方法则缺乏此类保证。我们研究在线迭代NLHF，并发现探索是其中的关键障碍。首先，我们证明标准的迭代NLHF可能会对KL正则化参数的倒数产生指数级依赖，这表明通过策略更新实现的隐式探索可能是不充分的。随后，我们提出探索式纳什偏好优化（ENPO），该方法将SFT型正则化与对抗性……

    arXiv:2606.01382v2 Announce Type: replace-cross  Abstract: Preference alignment is central to improving large language models (LLMs), but reward-based formulations can be restrictive when human preferences are non-transitive. Nash learning from human feedback (NLHF) addresses this limitation by modeling alignment as a preference game and seeking a Nash equilibrium. However, the learning-theoretic foundations of scalable NLHF remain limited: existing regret guarantees rely on explicit preference-model estimation and minimax oracles, whereas simpler iterative methods lack such guarantees. We study online iterative NLHF and identify exploration as a key obstacle. First, we show that standard iterative NLHF can incur an exponential dependence on the inverse KL-regularization parameter, demonstrating that implicit exploration through policy updates can be insufficient. We then propose Exploratory Nash Preference Optimization (ENPO), which combines a SFT-type regularization with adversarial 
    
[^372]: 动态医疗治疗强化学习的统一基准

    A Unified Benchmark for Dynamic Medical Treatment Reinforcement Learning

    [https://arxiv.org/abs/2606.01028](https://arxiv.org/abs/2606.01028)

    该论文提出了MedGym——一个基于物理信息神经网络、在连续时间框架下由临床数据构建的可配置动态治疗推荐强化学习基准，用于评估强化学习方法处理不规则测量间隔、个体化治疗反应和测量点间安全性的能力。

    

    医疗治疗推荐给强化学习带来了诸多挑战：患者生理状态在连续时间中演变，测量与干预以不规则的时间间隔进行，且治疗效果在个体间存在显著差异。然而，现有的强化学习建模方式和模拟环境均基于具有固定决策间隔的离散时间马尔可夫决策过程（MDP）。因此，评估强化学习方法能否处理与时间间隔相关的疾病进展、个性化治疗反应以及连续测量点之间的安全性问题仍然十分困难。为填补这一空白，我们提出了MedGym，一个面向动态治疗推荐的基准环境。MedGym在连续时间框架下对患者的纵向演化进行建模，并利用物理信息神经网络从临床数据构建了一个可配置的医疗强化学习基准。由此得到的基准使得离散…（摘要在此处截断）

    arXiv:2606.01028v2 Announce Type: replace  Abstract: Medical treatment recommendation poses several challenges to reinforcement learning (RL): patient physiology evolves in continuous time, measurements and interventions are performed at irregular intervals, and treatment effects vary substantially across individuals. Existing RL formulations and simulated environments, however, are based on discrete-time MDPs with fixed decision intervals. Thus, it remains difficult to evaluate whether RL methods can handle time-interval-dependent disease progression, personalized treatment response, and safety between consecutive measurement points. To address this gap, we introduce MedGym, a benchmark environment for dynamic treatment recommendation. MedGym models longitudinal patient evolution in a continuous-time framework and constructs a configurable medical RL benchmark from clinical data by using Physics-Informed Neural Networks. The resulting benchmark enables direct comparison between discre
    
[^373]: 以人为中心的学习力学：受保护风险约束下的可观测熵控制

    Human-Centered Learning Mechanics: Observable Entropy Control under Protected-Risk Constraints

    [https://arxiv.org/abs/2605.22940](https://arxiv.org/abs/2605.22940)

    本文建立了在任务、风险与干预约束分离设定下的熵调控学习理论，通过噪声校准的对数行列式泛函导出精确谱力公式、可观测/预测零空间速度分解、标量反馈系数完整区间，以及多受保护风险下的极小极大可行性证书与锥投影公式，实现受保护风险约束下的可观测熵控制。

    

    熵降低并非一个安全准则：它可能使预测保持不变，或伴随着受保护群体风险的上升。我们研究在分别指定的任务、风险与干预约束下的熵调控学习。一个经噪声校准的对数行列式泛函给出了精确的谱力公式，以及将速度度量分解为可观测分量与预测零空间分量的方法。对于标量反馈，我们刻画了在保持任务下降比例并满足熵速率要求时系数的完整区间；而将干预限制在可观测方向上可能使该区间为空。对于多个受保护风险，我们在指定子空间与范数预算内推导出精确的极小极大可行性证书、针对不确定约束行的精确鲁棒扩展，以及保护后剩余熵削减的锥投影公式。这些公式采用标准的凸几何方法，但……

    arXiv:2605.22940v2 Announce Type: replace-cross  Abstract: Entropy reduction is not a safety criterion: it can leave predictions unchanged or accompany increasing risk for a protected group. We study entropy-regulated learning under separately specified task, risk, and intervention constraints. A noise-calibrated log-determinant functional yields an exact spectral force formula and a metric decomposition into observable and prediction-null velocities. For scalar feedback, we characterize the complete interval of coefficients preserving a task-descent fraction and meeting an entropy-rate request; restricting intervention to observable directions can make that interval empty. For several protected risks, we derive an exact minimax certificate of feasibility within a specified subspace and norm budget, an exact robust extension for uncertain constraint rows, and a cone-projection formula for the entropy reduction remaining after protection. These formulas use standard convex geometry but 
    
[^374]: RMA：上下文编排的研究型数学智能体

    RMA: Context-Orchestrated Research Math Agents

    [https://arxiv.org/abs/2605.22875](https://arxiv.org/abs/2605.22875)

    RMA 提出了一个面向长程数学证明开发的智能体框架，通过持久化类型化研究存储库与上下文编排器来维护正确的语义状态，从而避免研究级证明出现局部可信但全局不完整的问题。

    

    长程数学推理的失败，往往不是因为模型无法产生有效的下一步，而是因为智能体在多次迭代中未能维持并暴露正确的语义状态。若不加管理，这会导致研究级证明局部看似可信、全局却不完整：关键引理未被证明、假设未被检验、引用缺乏支撑，或计算性结论未经核实。我们提出了研究型数学智能体（RMA），这是一个面向长程证明开发的智能体框架，其核心是一个持久的、带类型的研究存储库，以及一个从该存储库编译特定操作上下文的编排器。研究上下文编排器（Research Context Orchestrator）是持久研究存储库与每个局部作用域证明操作之间的核心状态管理层：它检索与任务相关的制品，将其编译为有界上下文，调用相应的操作，并写回由此产生的证明编辑与问题更新。

    arXiv:2605.22875v2 Announce Type: replace  Abstract: Long-horizon mathematical reasoning fails less often because a model cannot produce a valid next step than because an agent fails to maintain and expose the right semantic state across many iterations. Left unmanaged, this produces research-level proofs that are locally convincing yet globally incomplete: a key lemma unproved, an assumption unchecked, a citation unsupported, or a computational claim unverified. We present Research Math Agents (RMA), an agentic framework for long-horizon proof development built around a persistent, typed research store and an orchestrator that compiles operation-specific context from that store. The Research Context Orchestrator is the central state-management layer between the persistent research store and each locally scoped proof operation: it retrieves task-relevant artifacts, compiles them into a bounded context, invokes the appropriate operation, and writes the resulting proof edits, issue updat
    
[^375]: 没有哪个时代胜过当下：稳健的气候模拟需要分布外泛化能力

    No Epoch Like the Present: Robust Climate Emulation Requires Out-of-Distribution Generalisation

    [https://arxiv.org/abs/2605.22248](https://arxiv.org/abs/2605.22248)

    本文指出气候模拟本质上是分布外预测任务，并实证证明季节变化可作为长期气候分布偏移的有效替代指标，为评估气候模拟器的分布外泛化能力提供了基于真实世界分布偏移的新途径。

    

    气候模拟是一项分布外投影任务，而这恰恰是现代机器学习方法最容易失效的挑战场景。因此，尽管当前基于现今气候训练的机器学习模拟器能够取得很高的分布内性能，但它们在不断变化的气候所带来的不可避免分布偏移下，未来的可靠性仍然是一个关键且知之甚少的盲区。应对这一挑战需要我们在气候模拟器的设计和评估方式上进行根本性的转变。在这项工作中，我们首先证实了气候变化会驱动大气状态分布发生统计显著且持续增大的偏移，从而使标准评估协议不再充分。我们通过实证确立了季节变化可以作为这些长期气候偏移的有效替代指标，从而无需借助合成扰动等启发式方法即可获得真实世界的分布偏移……（原文摘要在此处不完整）

    arXiv:2605.22248v2 Announce Type: replace  Abstract: Climate emulation is an out-of-distribution (OOD) projection task. This is precisely the challenge where modern Machine Learning (ML) methods are most prone to failure. Consequently, while current ML emulators trained on present climate achieve high in-distribution performance, their future reliability under the inevitable distribution shifts of a changing climate remains a critical, poorly understood blind spot. Addressing this challenge requires a fundamental shift in how we design and evaluate climate emulators. In this work, we first confirm that climate change drives a statistically significant and progressively growing shift in atmospheric state distributions, rendering standard evaluation protocols insufficient. We empirically establish that seasonal variation serves as an effective proxy for these long-term climate shifts, providing access to real-world distribution shifts without recourse to heuristics like synthetic perturb
    
[^376]: LLM预训练塑造可泛化流形：对跨模态迁移至时间序列的洞察

    LLM Pretraining Shapes a Generalizable Manifold: Insights into Cross-Modal Transfer to Time Series

    [https://arxiv.org/abs/2605.20449](https://arxiv.org/abs/2605.20449)

    语言预训练通过塑造一个可复用的几何流形使跨模态迁移成为可能，微调本质上是对已有特征方向的低维对齐而非从头学习时间规律。

    

    语言预训练的Transformer能否成为有效的时间序列预测器？为什么？在本文中，我们展示了跨模态迁移的产生是因为语言预训练通过一个可复用的流形为时间序列训练提供了先决条件。对冻结LLM状态进行线性探针测试，可以在没有配对监督的情况下解码出真实的时间序列轨迹，并且在这个投影空间中的检索可以产生具有竞争力的预测，这表明结构和动态在微调之前就已存在。预训练初始化还改善了优化过程，产生连贯的梯度以及与随机初始化截然不同的高度各向异性的损失景观。随后，微调充当低维对齐的角色，复用现有方向而非从头学习时间基元，这体现在低秩更新、子空间对齐以及周期性、趋势和重复等共享特征上。综合来看，这些结果支持了对LLM到时间序列迁移的一种几何解释。

    arXiv:2605.20449v2 Announce Type: replace-cross  Abstract: Can language-pretrained transformers become effective time-series forecasters, and why? In this paper, we show that cross-modal transfer arises because language pretraining preconditions time series training with a reusable manifold. A linear probe on frozen LLM states decodes realistic time-series trajectories without paired supervision, and retrieval in this projected space yields competitive forecasts, showing that structure and dynamics exist before finetuning. Pretrained initialization also improves optimization, producing coherent gradients and a highly anisotropic loss landscape unlike random initialization. Finetuning then acts as low-dimensional alignment, reusing existing directions rather than learning temporal primitives from scratch, as evidenced by low-rank updates, subspace alignment, and shared features for periodicity, trend, and repetition. Together, these results support a geometric account of LLM-to-time-ser
    
[^377]: SNLP：基于结构化牛顿校正的层并行推理

    SNLP: Layer-Parallel Inference via Structured Newton Corrections

    [https://arxiv.org/abs/2605.17842](https://arxiv.org/abs/2605.17842)

    该论文提出SNLP框架，通过用由架构诱导的廉价替代动力学取代精确的层雅可比，将Transformer层间依赖建模为非线性残差方程并采用并行牛顿式更新求解，从而突破逐层顺序执行带来的推理延迟瓶颈。

    

    自回归语言模型逐层顺序执行Transformer层，由此产生的延迟瓶颈无法通过传统的张量并行或流水线并行来消除。我们研究是否可以通过将跨层的隐状态轨迹视为一个非线性残差方程的解，并采用并行的牛顿式更新来求解，从而放松这种逐层依赖关系。虽然这一视角在原理上是成立的，但精确的牛顿校正需要代价高昂的雅可比-向量积，而朴素的定点迭代在实用的迭代预算内仍远未能收敛到顺序执行的轨迹。我们提出了结构化牛顿层并行，这是一个训练与推理框架，它用由架构结构诱导的廉价替代动力学来取代精确的层雅可比矩阵。在残差Transformer中，这产生了恒等牛顿（IDN），其中校正简化为类似前缀和的更新；在流形约束的超连接结构中……

    arXiv:2605.17842v4 Announce Type: replace  Abstract: Autoregressive language models execute Transformer layers sequentially, creating a latency bottleneck that is not removed by conventional tensor or pipeline parallelism. We study whether this layerwise dependency can be relaxed by treating the hidden-state trace across layers as the solution of a nonlinear residual equation and solving it with parallel Newton-style updates. While this view is principled, exact Newton corrections require expensive Jacobian-vector products and naive fixed-point iterations remain far from the sequential trace within a practical iteration budget on trained Transformers. We introduce Structured Newton Layer Parallelism (SNLP), a training and inference framework that replaces exact layer Jacobians with cheap architecture-induced surrogate dynamics. In residual Transformers, this yields Identity Newton (IDN), where the correction reduces to a prefix-sum-like update; in manifold-constrained hyper-connection 
    
[^378]: 可微分智能体混合机制激发大语言模型的群体智能

    Differentiable Mixture-of-Agents Incentivizes Swarm Intelligence of Large Language Models

    [https://arxiv.org/abs/2605.15706](https://arxiv.org/abs/2605.15706)

    提出了可微分智能体混合框架DMoA，通过可微分且上下文感知的动态路由机制，在推理的每一步稀疏地路由和激活智能体，从而实现大语言模型多智能体之间弹性自适应的协作，突破传统预定义通信拓扑的限制。

    

    近期大语言模型（LLMs）的进展催生了面向复杂推理任务的多智能体系统（MAS）的发展。然而，现有的多智能体系统通常依赖于预定义或预编译的通信拓扑结构，这限制了其对动态任务需求的灵活性和适应性。在这项工作中，我们提出了可微分智能体混合机制，这是一个自演化的多智能体框架，能够在推理过程中实现弹性且自适应的智能体协作。DMoA不再静态地构建工作流，而是在每个推理步骤中动态地路由和激活智能体，使系统能够隐式地模拟多样化的通信拓扑结构并适应不断变化的需求。为实现这一目标，我们设计了一种可微分的、上下文感知的路由机制，该机制利用循环结构来融入历史和上下文信息，以逐步的方式产生稀疏的智能体激活。此外，我们……

    arXiv:2605.15706v4 Announce Type: replace  Abstract: Recent advances in Large Language Models (LLMs) have catalyzed the development of multi-agent systems (MAS) for complex reasoning tasks. However, existing MAS typically rely on pre-defined or pre-compiled communication topologies, which limits their flexibility and adaptability to dynamic task requirements. In this work, we propose Differentiable Mixture-of-Agents (DMoA), a self-evolving multi-agent framework that enables elastic and adaptive agent collaboration during inference. Instead of statically constructing workflows, DMoA dynamically routes and activates agents at each reasoning step, allowing the system to implicitly simulate diverse communication topologies and adapt to evolving demands. To achieve this, we design a differentiable, context-aware routing mechanism that leverages recurrent structures to incorporate historical and contextual information, producing sparse agent activations in a step-wise manner. Furthermore, we
    
[^379]: SEED：基于双重校准图的目标数据选择

    SEED: Targeted Data Selection via Doubly Calibrated Graphs

    [https://arxiv.org/abs/2605.15691](https://arxiv.org/abs/2605.15691)

    提出SEED方法，将目标数据选择建模为从冲突图中提取加权独立集，并通过互子空间限制校准节点影响力权重、以互邻域校准边，实现对图的双重校准，从而获得更精准的数据子集。

    

    数据选择旨在从大型训练语料库中寻找一个紧凑且信息丰富的子集，在样本质量与集合多样性之间取得平衡。我们将该问题转化为从冲突图中提取加权独立集的问题：节点是根据其对目标任务的影响力加权的样本，边则禁止冗余的样本对被同时选中。在这一视角下，所选子集的质量取决于图本身。然而，朴素的图在两个方面并不可靠：基于影响力的节点权重会被噪声主导的梯度维度所破坏；而异构域上的全局相似性阈值会产生不平衡的边，过度抑制密集域。因此，我们提出了SEED，它对图的两个组成部分进行校准：(1) 互子空间限制仅在训练池与目标集都显著的梯度维度上计算节点权重；(2) 互邻域……（摘要内容在此处截断）

    arXiv:2605.15691v3 Announce Type: replace  Abstract: Data selection seeks a compact yet informative subset of a large training corpus, balancing sample quality against collection diversity. We cast this problem as extracting a weighted independent set from a conflict graph, where nodes are samples weighted by their influence on the target task and edges forbid redundant pairs from being selected together. Under this view, the quality of the selected subset hinges on the graph itself. However, a naive graph is unreliable in two ways: influence-based node weights are corrupted by noise-dominated gradient dimensions, and a global similarity threshold over heterogeneous domains yields imbalanced edges that over-suppress dense domains. We therefore propose SEED, which calibrates both components of the graph. (1) \textit{Mutual subspace restriction} computes node weights only on gradient dimensions that are salient for both the training pool and the target set. (2) \textit{Mutual neighborhoo
    
[^380]: GAGPO：广义优势分组策略优化

    GAGPO: Generalized Advantage Grouped Policy Optimization

    [https://arxiv.org/abs/2605.13217](https://arxiv.org/abs/2605.13217)

    GAGPO 提出了一种无评论家的强化学习方法，通过从采样推演中构建非参数化分组价值代理并计算 TD/GAE 风格的时序优势，实现了多回合大语言模型智能体环境中精确的步骤级时序信用分配。

    

    强化学习已成为大语言模型智能体后训练的强大范式，然而多回合环境中的信用分配仍然是一个挑战。智能体通常只在一个回合结束时才收到稀疏的轨迹级奖励，这使得难以确定哪些中间动作对成功或失败做出了贡献。因此，在不依赖代价高昂的辅助价值模型的情况下，如何将延迟的结果传播回各个决策步骤，仍然是一个悬而未决的问题。我们提出了广义优势分组策略优化，这是一种无评论家的强化学习方法，可实现精确的、与步骤对齐的时序信用分配。GAGPO 从采样的推演轨迹中构建一个非参数化的分组价值代理，并用它来计算 TD/GAE 风格的时序优势，通过时间维度递归地将结果监督反向传播。该方法结合了分组优势归一化与动作级隐式/重要性机制（原文在此处被截断），以进一步提升训练的稳定性与效果。

    arXiv:2605.13217v2 Announce Type: replace-cross  Abstract: Reinforcement learning has become a powerful paradigm for post-training large language model agents, yet credit assignment in multi-turn environments remains a challenge. Agents often receive sparse, trajectory-level rewards only at the end of an episode, making it difficult to determine which intermediate actions contributed to success or failure. As a result, propagating delayed outcomes back to individual decision steps without relying on costly auxiliary value models remains an open problem. We propose Generalized Advantage Grouped Policy Optimization (GAGPO), a critic-free reinforcement learning method for precise, step-aligned temporal credit assignment. GAGPO constructs a non-parametric grouped value proxy from sampled rollouts and uses it to compute TD/GAE-style temporal advantages, recursively propagating outcome supervision backward through time. Combined with group-wise advantage normalization and an action-level imp
    
[^381]: 多智能体流网络中的强化协作

    Reinforced Collaboration in Multi-Agent Flow Networks

    [https://arxiv.org/abs/2605.12943](https://arxiv.org/abs/2605.12943)

    该论文提出数据驱动框架MANGO，通过强化学习与文本梯度联合优化基于历史成功工作流构建的流网络中的工作流路径与智能体行为，并借助跳过机制提升效率，在七个基准上实现最高12.8%的性能提升。

    

    多智能体系统通过将复杂任务分解为可由不同智能体处理的专门子任务，为扩展大语言模型（LLM）提供了一种强大的方式。然而，其性能常常受到误差传播的阻碍：次优的工作流设计或不准确的智能体输出会在智能体协作过程中传播，从而降低最终结果。为应对这些挑战，我们提出了MANGO（Multi-Agent Network Gradient Optimization，多智能体网络梯度优化），这是一个数据驱动的框架，通过从过去成功的工作流中构建流网络来组织和优化智能体协作。MANGO整合了强化学习与文本梯度，以联合优化工作流路径和智能体行为，同时引入跳过机制，避免对已优化良好的智能体进行冗余更新，从而提升效率。在七个基准上的大量实验表明，MANGO相比最先进的基线方法取得了高达12.8%的性能提升。

    arXiv:2605.12943v2 Announce Type: replace  Abstract: Multi-agent systems provide a powerful way to extend large language models (LLMs) by decomposing a complex task into specialized subtasks handled by different agents. However, their performance is often hindered by error propagation, arising from suboptimal workflow design or inaccurate agent outputs, which can propagate through the agent collaboration process and degrade final results. To address the challenges, we present MANGO (Multi-Agent Network Gradient Optimization), a data-driven framework that organizes and refines agent collaboration via a flownetwork constructed from past successful workflows. MANGO integrates reinforcement learning and textual gradients to jointly optimize workflow paths and agent behaviors, while a skipping mechanism prevents redundant updates to well-optimized agents for improving efficiency. Extensive experiments on seven benchmarks show that MANGO achieves up to 12.8% performance improvement over stat
    
[^382]: 使用相关噪声DP-SGD训练的Kolmogorov-Arnold网络的优化风险界

    Optimization Risk Bounds for Kolmogorov-Arnold Networks Trained by DP-SGD with Correlated Noise

    [https://arxiv.org/abs/2605.12648](https://arxiv.org/abs/2605.12648)

    本文首次为使用时间相关噪声DP-SGD训练的两层Kolmogorov-Arnold网络（KAN）建立了优化风险界，并显式刻画了其对时间相关性、裁剪、小批量采样和网络宽度的依赖关系。

    

    对于采用时间相关噪声的差分隐私随机梯度下降（DP-SGD）的理论理解仍然有限，尤其是在非凸神经网络训练方面。作为第一步，我们研究了两层Kolmogorov-Arnold网络（KANs），这是一种近期提出的、具有可学习样条边函数的架构。我们在该设定下首次建立了具有相关噪声的裁剪小批量DP-SGD的优化风险界，并显式刻画了其对时间相关性、裁剪、小批量采样和网络宽度的依赖。现有论证方法失效的原因有三：时间依赖性破坏了条件中心化步骤；投影阻碍了相关扰动在跨迭代过程中的相互抵消；主动裁剪破坏了经验梯度结构。我们通过平移动态与辅助动态、加权经验损失以及高概率局部化论证来解决这些问题。

    arXiv:2605.12648v2 Announce Type: replace  Abstract: The theoretical understanding of differentially private stochastic gradient descent (DP-SGD) with temporally correlated noise remains limited, particularly for non-convex neural network training. As a first step, we study two-layer Kolmogorov-Arnold Networks (KANs), a recently introduced architecture with learnable spline-based edge functions. We establish the first optimization risk bounds for clipped mini-batch DP-SGD with correlated noise in this setting, with explicit dependence on temporal correlation, clipping, mini-batch sampling, and network width. Existing arguments fail for three reasons: temporal dependence breaks the conditional-centering step; projection obstructs the cross-iteration cancellation of correlated perturbations; and active clipping breaks the empirical-gradient structure. We address these issues through shifted and auxiliary dynamics, a weighted empirical loss, and a high-probability localization argument. O
    
[^383]: 面向智能体强化学习的动态技能生命周期管理

    Dynamic Skill Lifecycle Management for Agentic Reinforcement Learning

    [https://arxiv.org/abs/2605.10923](https://arxiv.org/abs/2605.10923)

    提出SLIM框架，突破“技能只积累或被完全内化”的传统假设，基于留一技能验证估计各技能的边际贡献，随策略演进而动态管理活跃外部技能集合的生命周期。

    

    大语言模型智能体越来越依赖外部技能来解决复杂任务，技能作为模块化单元，能够将其能力扩展到超越参数化记忆所能支持的范围。现有的基于技能的强化学习方法假设外部技能要么作为持久性指导不断积累，要么被内化到策略中，最终实现零技能推理。我们认为这一假设过于受限，因为受限于参数化容量有限且各技能的边际贡献不均衡，最优的活跃技能集合是非单调的，且依赖于任务和阶段。在这项工作中，我们提出了SLIM，一个面向智能体强化学习（RL）的动态技能生命周期管理框架，它随策略的演进而动态更新活跃的外部技能集合。具体而言，SLIM通过留一技能验证来估计每个活跃技能的边际外部贡献，然后应用三种生命周期操作

    arXiv:2605.10923v4 Announce Type: replace-cross  Abstract: Large language model agents increasingly rely on external skills to solve complex tasks, where skills act as modular units that extend their capabilities beyond what parametric memory alone supports. Existing skill-based RL methods assume external skills either accumulate as persistent guidance or internalized into the policy, eventually leading to zero-skill inference. We argue this assumption is overly restrictive, since with limited parametric capacity and uneven marginal contribution across skills, the optimal active skill set is non-monotonic, task- and stage-dependent. In this work, we propose SLIM, a framework of dynamic Skill LIfecycle Management for agentic reinforcement learning (RL), which dynamically updates the active external skill set as the policy evolves.Specifically, SLIM estimates each active skill's marginal external contribution through leave-one-skill-out validation, then applies three lifecycle operations
    
[^384]: 基于核心解的上下文内功劳分配

    In-Context Credit Assignment via the Core

    [https://arxiv.org/abs/2605.06920](https://arxiv.org/abs/2605.06920)

    提出基于合作博弈论最小核心解的上下文内功劳分配机制，通过新颖的约束播种与约束分离算法，以比现有方法少一个数量级的LLM调用高效近似最小核心，确保创作者报酬分配稳定且激励一致。

    

    我们提出了用于上下文内功劳分配的激励一致机制：即在知识产权出现在上下文窗口中的各创作者之间，为AI生成内容分配功劳的任务。我们的方法基于合作博弈论中的最小核心解概念，该概念通过确保没有任何创作者子集相对于其自身独立所能产生的价值被显著低估，从而以尽可能稳定的方式分配价值。我们开发了近似最小核心的算法，这些算法利用了新颖的约束播种和约束分离例程。在一个网页检索功劳分配任务中，我们发现与替代方法相比，我们的方法仅需少一个数量级的LLM调用即可近似最小核心。

    arXiv:2605.06920v3 Announce Type: replace-cross  Abstract: We propose incentive-aligned mechanisms for in-context credit assignment: the task of assigning credit for AI-generated content among creators whose intellectual property appears in the context window. Our approach is based on the least core solution concept from cooperative game theory, which distributes value in a way that is as stable as possible by ensuring that no subset of creators is significantly under-compensated relative to the value they could generate on their own. We develop algorithms for approximating the least core, which leverage novel routines for constraint seeding and constraint separation. On a web retrieval credit assignment task, we find that our approaches approximate the least core using an order of magnitude fewer LLM calls compared to alternative methods.
    
[^385]: Stable-GFlowNet：通过对比轨迹平衡实现多样化且鲁棒的大语言模型红队测试

    Stable-GFlowNet: Toward Diverse and Robust LLM Red-Teaming via Contrastive Trajectory Balance

    [https://arxiv.org/abs/2605.00553](https://arxiv.org/abs/2605.00553)

    提出Stable-GFN，通过成对比较消除配分函数估计、采用鲁棒掩码应对噪声奖励并引入流利度稳定器，解决了GFN在LLM红队测试中的训练不稳定与模式坍塌问题，实现更稳定且多样的攻击生成。

    

    大语言模型红队测试通过主动识别大语言模型的漏洞，是确保模型安全性的重要过程。在红队测试中找到有效且多样的攻击至关重要，但同时实现两者具有挑战性。执行分布匹配的生成流网络（GFN）是有前景的方法，但其训练不稳定和模式坍塌问题众所周知。特别是，红队测试中不稳定的奖励会加速模式坍塌。我们提出了Stable-GFN（S-GFN），它消除了GFN中配分函数 $Z$ 的估计，从而降低训练不稳定性。S-GFN通过成对比较避免了 $Z$ 的估计，并采用针对噪声奖励的鲁棒掩码方法。此外，我们提出了一种流利度稳定器，以防止模型陷入产生乱码的局部最优。S-GFN在保持GFN最优策略的同时提供了更稳定的训练。我们展示了……

    arXiv:2605.00553v4 Announce Type: replace  Abstract: Large Language Model (LLM) Red-Teaming, which proactively identifies vulnerabilities of LLMs, is an essential process for ensuring safety. Finding effective and diverse attacks in red-teaming is important, but achieving both is challenging. Generative Flow Networks (GFNs) that perform distribution matching are promising methods, but they are notorious for training instability and mode collapse. In particular, unstable rewards in red-teaming accelerate mode collapse. We propose Stable-GFN (S-GFN), which eliminates partition function $Z$ estimation in GFN and reduces training instability. S-GFN avoids $Z$ estimation through pairwise comparisons and employs a robust masking methodology against noisy rewards. Additionally, we propose a fluency stabilizer to prevent the model from getting stuck in local optima that produce gibberish. S-GFN provides more stable training while maintaining the optimal policy of GFN. We demonstrate the overwh
    
[^386]: SPLICE：基于JEPA嵌入的潜空间扩散用于保形时间序列修复

    SPLICE: Latent Diffusion over JEPA Embeddings for Conformal Time-Series Inpainting

    [https://arxiv.org/abs/2605.00126](https://arxiv.org/abs/2605.00126)

    SPLICE将JEPA潜空间生成式插补与自适应保形推断相结合，为电力负荷时间序列修复同时提供高质量重建与有限样本覆盖率保证的预测区间，且流匹配变体实现5-10倍加速。

    

    用于时间序列插补的生成模型虽然具有出色的重建精度，但无法提供有限样本下的可靠性保证，这在电力系统中是一个关键局限，因为插补值会直接影响调度与规划决策。我们提出了SPLICE（带保形包络的自监督预测潜空间插补），这是一个将潜空间生成式插补与无分布、在线自适应预测区间相结合的模块化框架。JEPA编码器将每日负荷片段映射到64维潜空间；具备四种采样模式的条件潜空间桥接模块生成候选缺失轨迹；小时条件解码器将其映射回信号空间；自适应保形推断（ACI）为输出包裹具有覆盖率保证的预测带。流匹配变体仅需5-10个ODE步骤即可达到与DDIM相当的质量（5-10倍加速）。在十三个负荷数据集（九个专有数据集、三个UCI电力数据集、ETTh1）上，SPLICE……（摘要在此处截断）

    arXiv:2605.00126v2 Announce Type: replace  Abstract: Generative models for time-series imputation achieve strong reconstruction accuracy, yet provide no finite-sample reliability guarantees, a critical limitation in power systems where imputed values inform dispatch and planning. We introduce SPLICE (Self-supervised Predictive Latent Inpainting with Conformal Envelopes), a modular framework coupling latent generative imputation with distribution-free, online-adaptive prediction intervals. A JEPA encoder maps daily load segments into a 64-dimensional latent space; a conditional latent bridge with four sampling modes generates candidate gap trajectories; an hourly-conditioned decoder maps back to signal space; and Adaptive Conformal Inference (ACI) wraps the output with coverage-guaranteed prediction bands. The flow-matching variant achieves comparable quality to DDIM in 5--10 ODE steps (5-10x speedup). On thirteen load datasets (nine proprietary, three UCI Electricity, ETTh1), SPLICE ac
    
[^387]: 重新思考大语言模型的在策略蒸馏：现象学、机制与实用方案

    Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe

    [https://arxiv.org/abs/2604.13016](https://arxiv.org/abs/2604.13016)

    该论文系统揭示了大语言模型在策略蒸馏的成败条件——师生需共享兼容的思维模式且教师须提供学生未见过的真正新能力，并据此提出了相应的蒸馏实用方案。

    

    在策略蒸馏已成为大语言模型后训练中的核心技术，但其训练动态仍然缺乏充分理解。本文对在策略蒸馏的动态与机制进行了系统性研究。我们首先确定了决定在策略蒸馏成败的两个条件：（i）学生模型与教师模型应共享兼容的思维模式；（ii）即便思维模式一致且教师分数更高，教师也必须提供学生训练过程中未曾见过的真正新能力。我们通过弱到强的反向蒸馏验证了这些发现，结果表明从学生模型的视角来看，同系列的1.5B与7B教师在分布上无法区分。在词元级机制的深入探究中，我们表明成功的在策略蒸馏表现为在学生访问过的状态上对高概率词元的渐进对齐，以及一个集中于……的小型共享词元集合

    arXiv:2604.13016v3 Announce Type: replace-cross  Abstract: On-policy distillation (OPD) has become a core technique in the post-training of large language models, yet its training dynamics remain poorly understood. This paper provides a systematic investigation of OPD dynamics and mechanisms. We first identify that two conditions govern whether OPD succeeds or fails: (i) the student and teacher should share compatible thinking patterns; and (ii) even with consistent thinking patterns and higher scores, the teacher must offer genuinely new capabilities beyond what the student has seen during training. We validate these findings through weak-to-strong reverse distillation, showing that same-family 1.5B and 7B teachers are distributionally indistinguishable from the student's perspective. Probing into the token-level mechanism, we show that successful OPD is characterized by progressive alignment on high-probability tokens at student-visited states, a small shared token set that concentra
    
[^388]: 隐式流形上的扩散过程

    Diffusion Processes on Implicit Manifolds

    [https://arxiv.org/abs/2604.07213](https://arxiv.org/abs/2604.07213)

    该论文提出隐式流形值扩散（IMDs）这一数据驱动框架，仅通过从点云估计流形扩散算子即可在隐式流形上构建连续随机动力学，并证明了所估计算子的强预解式收敛足以保证诱导随机过程在路径空间上的弱收敛。

    

    在流形上模拟扩散过程通常需要获取切空间和投影算子，而当流形仅通过样本点已知时，这些信息通常是不可得的。我们提出了隐式流形值扩散（Implicit Manifold-valued Diffusions, IMDs）：一个用于在此类隐式流形上构建连续随机动力学的数据驱动框架。IMDs 不显式重建流形的几何结构，而是从点云中估计一个流形扩散算子，并用它来定义环境空间取值的随机微分方程（SDE）的漂移系数与扩散系数。因此，点云仅用于估计扩散算子。所导出的过程在环境空间中连续演化，并在大样本极限下成为流形值过程。我们证明了所估计算子的强预解式收敛足以保证所导出随机过程在路径空间上的弱收敛。作为一个具体实现，我们构造了一族……（原文摘要在此处截断）

    arXiv:2604.07213v3 Announce Type: replace  Abstract: Simulating diffusion processes on a manifold typically requires access to tangent spaces and projection operators, which are usually unavailable when the manifold is known only through samples. We introduce Implicit Manifold-valued Diffusions (IMDs): a data-driven framework for constructing continuous stochastic dynamics on such implicit manifolds. Rather than reconstructing the geometry explicitly, IMDs estimate a manifold diffusion operator from the point cloud and use it to define the drift and diffusion coefficients of an ambient-valued SDE. The point cloud therefore serves only to estimate the diffusion operator. The induced process evolves continuously in the ambient space and becomes manifold-valued in the large-sample limit. We prove that strong-resolvent convergence of the estimated operator is sufficient for weak convergence of the induced stochastic process on path space. As a concrete realization, we construct a family of
    
[^389]: DyQ-VLA：具有运行时误差感知的VLA模型动态量化与补偿

    DyQ-VLA: Dynamic Quantization and Compensation for VLA models with Runtime Error Awareness

    [https://arxiv.org/abs/2603.07904](https://arxiv.org/abs/2603.07904)

    提出运行时误差感知的量化框架DyQ-VLA，通过揭示量化对VLA模型平移误差与旋转误差的不同演化影响（方差扩大与累积漂移），根据执行步骤动态选择激活精度并进行误差补偿。

    

    视觉-语言-动作（VLA）模型能够取得良好的任务表现，但闭环执行中的运行时误差会随着动作与观察的交替更新而不断演化。现有的VLA量化方法主要在推理速度和模型性能之间进行权衡，却很少研究量化如何改变运行时误差。通过对比全精度模型与量化模型之间的误差分布，我们发现两类误差呈现出截然不同的演化模式：量化会扩大平移误差分布的方差并增加其离散程度，而旋转误差的分布中心则会随执行步骤逐渐偏移，表现出累积漂移现象。受这一观察的启发，我们重新思考了VLA模型的最优量化策略，提出了DyQ-VLA——一种运行时误差感知的量化框架，它能够根据执行步骤动态选择激活精度并对误差进行补偿（摘要在此处截断）。

    arXiv:2603.07904v4 Announce Type: replace  Abstract: Vision-language-action (VLA) models achieve favorable task performance, yet runtime errors in closed-loop execution evolve with alternating updates of actions and observations. Existing VLA quantization methods mainly trade off inference speed and model performance while rarely investigating how quantization alters runtime errors. By comparing error distributions between full-precision and quantized models, we identify distinct evolutionary patterns for the two types of errors: quantization enlarges the variance of translation error distributions and increases their dispersion, whereas the distribution center of rotation errors gradually shifts across execution steps, demonstrating cumulative drift. Motivated by this observation, we rethink the optimal quantization strategy for VLA models and propose \textit{DyQ-VLA}, a runtime-error-aware quantization framework, which dynamically selects activation precision according to execution s
    
[^390]: 用神经生物学原理引导稀疏神经网络以产生生物学上合理的表征

    Guiding Sparse Neural Networks with Neurobiological Principles to Elicit Biologically Plausible Representations

    [https://arxiv.org/abs/2603.03234](https://arxiv.org/abs/2603.03234)

    该研究提出一种自然融合稀疏性、对数正态权重分布和Dale定律等神经生物学原理的生物启发学习规则，无需显式约束即可增强模型对抗攻击的鲁棒性并提升少样本学习的泛化能力。

    

    尽管深度神经网络（DNNs）在图像识别等任务中取得了卓越的性能，但它们在泛化能力、从少量样本中学习以及持续适应方面常常表现不佳——而这些能力是生物神经系统所固有的。这些挑战源于DNNs无法模拟生物网络高效、自适应的学习机制。为解决这些问题，我们探索了在神经网络学习中融入神经生物学启发的假设。本研究引入了一种生物启发的学习规则，该规则自然地融合了神经生物学原理，包括稀疏性、对数正态权重分布以及遵循Dale定律，而无需显式强制执行。通过与这些核心神经生物学原理保持一致，我们的模型增强了对对抗攻击的鲁棒性，并展现出卓越的泛化能力，尤其是在少样本学习场景中。值得注意的是……

    arXiv:2603.03234v2 Announce Type: replace  Abstract: While deep neural networks (DNNs) have achieved remarkable performance in tasks such as image recognition, they often struggle with generalization, learning from few examples, and continuous adaptation - abilities inherent in biological neural systems. These challenges arise due to DNNs' failure to emulate the efficient, adaptive learning mechanisms of biological networks. To address these issues, we explore the integration of neurobiologically inspired assumptions in neural network learning. This study introduces a biologically inspired learning rule that naturally integrates neurobiological principles, including sparsity, lognormal weight distributions, and adherence to Dale's law, without requiring explicit enforcement. By aligning with these core neurobiological principles, our model enhances robustness against adversarial attacks and demonstrates superior generalization, particularly in few-shot learning scenarios. Notably, inte
    
[^391]: 具有s-矩形模糊集的鲁棒马尔可夫决策过程的高效算法

    Efficient Algorithms for Robust Markov Decision Processes with $s$-Rectangular Ambiguity Sets

    [https://arxiv.org/abs/2602.05591](https://arxiv.org/abs/2602.05591)

    本文为具有s-矩形模糊集的一大类鲁棒马尔可夫决策过程开发了统一的求解框架与高效算法，其求解速度比最先进的商业求解器快几个数量级。

    

    鲁棒马尔可夫决策过程（MDPs）因其能够在存在模糊性时保护MDP免受糟糕的样本外性能影响而引起了极大的关注。与经典的MDP通过已知转移核的随机过程建模动态性来处理随机性不同，鲁棒MDP还通过针对从历史数据构建的模糊集中最不利的转移核进行优化来处理模糊性。在本文中，我们为具有s-矩形模糊集的一大类鲁棒MDP开发了一个统一的求解框架，其中针对每个状态独立考虑最不利的转移概率。使用我们的算法，我们证明了具有1-范数和2-范数以及φ-散度模糊集的s-矩形鲁棒MDP的求解速度可以比最先进的商业求解器快几个数量级，并且通常……

    arXiv:2602.05591v2 Announce Type: replace-cross  Abstract: Robust Markov decision processes (MDPs) have attracted significant interest due to their ability to protect MDPs from poor out-of-sample performance in the presence of ambiguity. In contrast to classical MDPs, which account for stochasticity by modeling the dynamics through a stochastic process with a known transition kernel, a robust MDP additionally accounts for ambiguity by optimizing against the most adverse transition kernel from an ambiguity set constructed via historical data. In this paper, we develop a unified solution framework for a broad class of robust MDPs with $s$-rectangular ambiguity sets, where the most adverse transition probabilities are considered independently for each state. Using our algorithms, we show that $s$-rectangular robust MDPs with $1$- and $2$-norm as well as $\phi$-divergence ambiguity sets can be solved several orders of magnitude faster than with state-of-the-art commercial solvers, and ofte
    
[^392]: 条件反事实均值嵌入：双重稳健估计与学习速率

    Conditional Counterfactual Mean Embeddings: Doubly Robust Estimation and Learning Rates

    [https://arxiv.org/abs/2602.04736](https://arxiv.org/abs/2602.04736)

    本文提出条件反事实均值嵌入（CCME）框架，将反事实结果的条件分布嵌入再生核希尔伯特空间，并开发了三种实用估计器，证明它们具有双重稳健性并给出了有限样本收敛速率。

    

    对异质性处理效应的完整理解需要充分捕捉反事实结果的条件分布。为此，我们提出了条件反事实均值嵌入（CCME），这是一个将反事实结果的条件分布嵌入到再生核希尔伯特空间（RKHS）中的框架。在该框架下，我们开发了一个两阶段的CCME元估计器，其每个阶段都可以容纳任何RKHS值回归。基于该元估计器，我们开发了三种实用的CCME估计器：（1）岭回归估计器；（2）深度特征估计器，它通过神经网络对特征映射进行参数化；（3）神经-核估计器，它执行RKHS值回归，其系数由神经网络参数化。我们为所有估计器提供了有限样本收敛速率，证明它们具有双重稳健性。我们的实验表明……

    arXiv:2602.04736v3 Announce Type: replace-cross  Abstract: A complete understanding of heterogeneous treatment effects requires fully capturing the conditional distribution of the counterfactual outcomes. To this end, we propose the Conditional Counterfactual Mean Embeddings (CCME), a framework that embeds conditional distributions of counterfactual outcomes into a reproducing kernel Hilbert space (RKHS). Under this framework, we develop a two-stage meta-estimator for CCME that accommodates any RKHS-valued regression in each stage. Based on this meta-estimator, we develop three practical CCME estimators: (1) Ridge Regression estimator, (2) Deep Feature estimator that parameterizes the feature map by a neural network, and (3) Neural-Kernel estimator that performs RKHS-valued regression, with the coefficients parameterized by a neural network. We provide finite-sample convergence rates for all estimators, establishing that they possess the double robustness property. Our experiments demo
    
[^393]: 面向一次训练按预算推理的弹性谱状态空间模型

    Elastic Spectral State Space Models for Train-Once Budgeted Inference

    [https://arxiv.org/abs/2601.22488](https://arxiv.org/abs/2601.22488)

    提出ES-SSM框架，通过对SSM序列算子的Hankel谱逼近并结合输入自适应门控与预算丢弃，实现“一次训练即可导出多预算模型”的弹性序列建模，避免了为不同资源约束重复训练或蒸馏模型的成本。

    

    现代序列模型通常在固定的计算能力下训练，而现实世界的应用需要在具有不同资源约束的平台上进行部署。现有方法要么针对选定的预算分别训练或蒸馏独立的紧凑模型，要么采用收缩维度（如宽度、深度、前馈网络（FFN）大小或SSM状态维度）的弹性架构。在本文中，我们提出了弹性谱状态空间模型（ES-SSM），这是一种“一次训练、多次导出”的序列建模框架，通过对SSM序列算子进行谱逼近来获得弹性。ES-SSM建立在状态空间模型的Hankel谱滤波之上，其中长程token混合通过固定的Hankel谱通道来表示，这些通道定义了算子级别的逼近分辨率。为了使这种谱弹性能够可靠地部署，ES-SSM将输入自适应的通道级门控与预算丢弃相结合（摘要在此处被截断）

    arXiv:2601.22488v3 Announce Type: replace  Abstract: Modern sequence models are typically trained at a fixed computational capacity, while real-world applications require deployment across platforms with different resource constraints. Existing approaches either train or distill separate compact models for selected budgets, or use elastic architectures that shrink dimensions such as width, depth, Feed-Forward Network (FFN) size, or SSM state dimension. In this paper, we propose Elastic Spectral State Space Models (ES-SSM), a train-once, export-many sequence modeling framework that gains elasticity through spectral approximation of the SSM sequence operator. ES-SSM builds on Hankel spectral filtering for state space models, where long-range token mixing is represented through fixed Hankel spectral channels that define an operator-level approximation resolution. To make this spectral elasticity reliably deployable, ES-SSM combines input-adaptive channel-wise gates with budget dropout, tr
    
[^394]: TimeART：通过工具增强实现智能体化的时间序列推理

    TimeART: Towards Agentic Time Series Reasoning via Tool-Augmentation

    [https://arxiv.org/abs/2601.13653](https://arxiv.org/abs/2601.13653)

    TimeART是一个融合大语言模型推理能力与外部工具调用能力的智能体框架，能够作为全自动数据科学家完成时间序列问答任务，并通过TimeToolBench专家轨迹数据集和四阶段自我反思训练策略有效提升了模型的工具使用与泛化能力。

    

    时间序列数据广泛存在于现实世界的物理信息系统中。尽管对时间序列数据的分析和解读能够带来重大价值，例如灾害预测和金融风险控制，但目前的工作流程主要依赖人类数据科学家，这需要高昂的人力成本且缺乏自动化。为解决这一问题，我们提出了TimeART，这是一个融合强大开箱即用工具的分析能力与大语言模型（LLM）推理能力的框架，可作为时间序列问答（TSQA）的全自主智能体数据科学家。为了教会基于LLM的时间序列推理模型策略性地使用工具，我们还收集了一个包含10万条专家轨迹的语料库，称为TimeToolBench。为进一步增强时间序列推理模型的泛化能力，我们随后设计了一个四阶段训练策略，通过让模型从自身早期经验和自我反思中学习来提升其能力。实验中，我们训练了一个8B规模的时间序列推理模型……

    arXiv:2601.13653v3 Announce Type: replace  Abstract: Time series data widely exist in real-world cyber-physical systems. Though analyzing and interpreting them contributes to significant values, e.g, disaster prediction and financial risk control, current workflows mainly rely on human data scientists, which requires significant labor costs and lacks automation. To tackle this, we introduce TimeART, a framework fusing the analytical capability of strong out-of-the-box tools and the reasoning capability of Large Language Models (LLMs), which serves as a fully agentic data scientist for Time Series Question Answering (TSQA). To teach the LLM-based Time Series Reasoning Models (TSRMs) strategic tool-use, we also collect a 100k expert trajectory corpus called TimeToolBench. To enhance TSRMs' generalization capability, we then devise a four-stage training strategy, which boosts TSRMs through learning from their own early experiences and self-reflections. Experimentally, we train an 8B TSRM 
    
[^395]: 时序融合枢纽：一种利用不规则时间序列与临床叙述的肾移植术后护理自监督多模态患者状态表征模型

    Temporal fusion nexus: a self-supervised multi-modal patient-state representation model using irregular time series and clinical narratives in post kidney transplant care

    [https://arxiv.org/abs/2601.08503](https://arxiv.org/abs/2601.08503)

    该论文提出自监督多模态模型 TFN，无需结局标签即可从肾移植术后患者的不规则时间序列、静态数据与临床叙述中学习统一的患者状态表征，能同时预测移植物失功、死亡、排斥、住院等多种结局，性能达到或超越专门的监督模型与临床决策支持系统。

    

    我们提出了时序融合枢纽，这是一种自监督多模态模型。TFN 从不规则时间序列、静态患者数据和非结构化临床叙述中学习患者状态表征，且无需结局标签。我们在肾移植术后护理场景中对 TFN 进行了分析，采用包含 3384 名患者的回顾性队列。单一的 Nexus 能够预测患者未来的测量值，并预测移植物失功、死亡、移植物排斥和住院（AUC 0.75-0.91），以及另外八种临床结局。TFN 的表现与采用相同架构的结局特定监督训练相当或更优。与基于特征工程的临床决策支持系统相比，TFN 在移植物失功预测上表现相近，在移植物排斥预测上表现更佳（30 天时 AUC-ROC 0.82 对 0.71）。时间序列数据承载了大部分预测信息，而临床文本则改进了排斥预测。Nexus 保持……（摘要截断）

    arXiv:2601.08503v2 Announce Type: replace-cross  Abstract: We introduce Temporal Fusion Nexus (TFN), a self-supervised multi-modal model. TFN learns a patient-state representation, the Nexus, from irregular time series, static patient data and unstructured clinical narratives, without outcome labels. We analysed TFN in post kidney transplant (KTx) care, with a retrospective cohort of 3384 patients. A single Nexus forecast patients' future measurements and predicted graft loss, mortality, graft rejection, and hospitalisation (AUC 0.75-0.91), as well as eight additional outcomes. TFN performed on par with or better than outcome-specific supervised training with the same architecture. Compared to a feature-engineered clinical decision support system, TFN performed similarly for graft loss and better for graft rejection (AUC-ROC 0.82 vs. 0.71 at 30 days). Time series data carried the majority of the predictive information, whereas clinical text improved rejection prediction. The Nexus rema
    
[^396]: d3LLM：使用伪轨迹蒸馏的超快速扩散大语言模型

    d3LLM: Ultra-Fast Diffusion LLM using Pseudo-Trajectory Distillation

    [https://arxiv.org/abs/2601.07568](https://arxiv.org/abs/2601.07568)

    提出了d3LLM模型，通过训练阶段的伪轨迹蒸馏和推理阶段基于熵的多块解码与KV-cache刷新机制，在准确性与并行性之间取得平衡，实现了超快速的扩散大语言模型。

    

    扩散大语言模型（dLLM）提供了超越自回归（AR）大语言模型的能力，例如并行解码和随机顺序生成。然而，在实践中实现这些优势并非易事，因为dLLM天然面临准确性与并行性之间的权衡。尽管受到越来越多的关注，现有方法通常只关注问题的一面，要么追求效率，要么追求准确性。为了解决这一局限，我们提出了d3LLM（伪蒸馏扩散大语言模型），在准确性和并行性之间取得平衡：(i) 在训练阶段，我们引入伪轨迹蒸馏，教模型哪些token可以在早期步骤中被自信地解码，从而提高并行性；(ii) 在推理阶段，我们采用基于熵的多块解码配合KV-cache刷新机制，在保持准确性的同时实现高并行性。为了更好地评估dLLM，我们还引入了AUP（Acc...（摘要内容在原始输入中被截断）

    arXiv:2601.07568v4 Announce Type: replace-cross  Abstract: Diffusion large language models (dLLMs) offer capabilities beyond those of autoregressive (AR) LLMs, such as parallel decoding and random-order generation. However, realizing these benefits in practice is non-trivial, as dLLMs inherently face an accuracy-parallelism trade-off. Despite increasing interest, existing methods typically focus on only one-side of the coin, targeting either efficiency or accuracy. To address this limitation, we propose d3LLM (Pseudo-Distilled Diffusion Large Language Model), striking a balance between accuracy and parallelism: (i) during training, we introduce pseudo-trajectory distillation to teach the model which tokens can be decoded confidently at early steps, thereby improving parallelism; (ii) during inference, we employ entropy-based multi-block decoding with a KV-cache refresh mechanism to achieve high parallelism while maintaining accuracy. To better evaluate dLLMs, we also introduce AUP (Acc
    
[^397]: 异质性主体宏观经济学的结构强化学习

    Structural Reinforcement Learning for Heterogeneous Agent Macroeconomics

    [https://arxiv.org/abs/2512.18892](https://arxiv.org/abs/2512.18892)

    该论文提出结构强化学习方法，以低维价格替代横截面分布作为状态变量，绕开主方程，为传统方法难以求解的异质性主体模型提供了高效的全局求解方案，可在几分钟内完成求解。

    

    我们提出了一种构建和求解带有总量风险的异质性主体模型的新方法。我们用低维度价格替代横截面分布作为状态变量，并直接从模拟路径中计算主体对均衡价格的预期。为此，我们引入了一种结构强化学习方法，该方法通过模拟来处理价格，同时利用主体个体动态的结构性知识。我们的SRL方法为异质性主体模型提供了一种通用且高效的全局求解方法，它绕开了主方程，并能处理传统方法难以应对的模型。我们通过五个应用展示了该方法，包括一个具有两个市场出清资产价格的投资组合选择模型，以及粘性价格和粘性工资的HANK模型，所有这些模型我们都在几分钟内完成了全局求解。

    arXiv:2512.18892v2 Announce Type: replace-cross  Abstract: We present a new approach to formulating and solving heterogeneous agent models with aggregate risk. We replace the cross-sectional distribution with low-dimensional prices as state variables and compute agents' expectations over equilibrium prices directly from simulated paths. To do so, we introduce a structural reinforcement learning (SRL) method which treats prices via simulation while exploiting structural knowledge of agents' individual dynamics. Our SRL method yields a general and highly efficient global solution method for heterogeneous agent models that sidesteps the Master equation and handles models traditional methods struggle with. We illustrate the approach with five applications, including a portfolio choice model with two market-clearing asset prices as well as sticky-price and sticky-wage HANK models, all of which we solve globally within minutes.
    
[^398]: 对角化Softmax：实现可解析交叉熵动力学的Hadamard初始化

    Diagonalizing the Softmax: Hadamard Initialization for Tractable Cross-Entropy Dynamics

    [https://arxiv.org/abs/2512.04006](https://arxiv.org/abs/2512.04006)

    本文发现Hadamard初始化可对角化softmax算子，从而将谱初始化框架从平方损失扩展到交叉熵训练，并通过显式Lyapunov函数首次给出了两层线性网络中收敛到神经坍缩（NC）的有限时间分析。

    

    交叉熵（CE）损失是深度学习的核心，但现有理论往往依赖于简化假设（如平方损失或凸模型），从而忽略了CE优化的关键方面。在本工作中，我们使用具有正交输入的两层线性网络来研究多分类CE动力学，这是CE隐式偏差尚未得到解决的最简单非凸设置。该模型与研究神经坍缩（NC）时所使用的无约束特征模型相一致。我们的分析基于一个关键观察：Hadamard初始化可以对角化softmax算子。这使我们能够将Saxe等人针对平方损失开发的谱初始化框架扩展到CE情形。我们证明了在谱CE训练下收敛到NC，并通过一个沿训练轨迹单调递减的显式Lyapunov函数，给出了该设置下的首个有限时间分析，即使存在虚假临界点也能保证收敛到NC。

    arXiv:2512.04006v2 Announce Type: replace  Abstract: Cross-entropy (CE) loss is central to deep learning, but existing theory often relies on simplifications (such as squared loss or convex models) that miss key aspects of CE optimization. In this work, we study multi-class CE dynamics using a two-layer linear network with orthogonal inputs, the simplest non-convex setting for which the CE implicit bias remains unresolved. This model coincides with the unconstrained features model used to study neural collapse (NC). Our analysis is based on a key observation: Hadamard initialization diagonalizes the softmax operator. This allows us to extend the spectral initialization framework that Saxe et al. developed for squared loss. We prove convergence to NC under spectral CE training and give the first finite-time analysis in this setting via an explicit Lyapunov function that decreases monotonically along the trajectory and guarantees convergence to NC despite spurious critical points. We fur
    
[^399]: 论双层优化中的条件数依赖性

    On the Condition Number Dependency in Bilevel Optimization

    [https://arxiv.org/abs/2511.22331](https://arxiv.org/abs/2511.22331)

    本文为非凸-强凸双层优化建立了 $\Omega(\kappa_y^{5/2} \epsilon^{-2})$ 的新下界，首次证明了双层问题与极小极大问题在条件数依赖性上存在可证明的差距，且当下层函数为二次函数时该下界在对数因子意义下是紧的。

    

    双层优化通过最小化一个由上层问题定义的目标函数来求解，其中上层问题的可行域是下层问题的解集。我们研究了当上层问题为非凸、下层问题为强凸时，使用一阶方法寻找 $\epsilon$-驻点的预言复杂度。近期的工作达到了 $\tilde{\mathcal{O}}(\bar \kappa_y^{7/2} \epsilon^{-2})$ 的上界，该上界在 $\epsilon$ 方面接近最优。在本工作中，我们建立了一个新的 $\Omega(\kappa_y^{5/2} \epsilon^{-2})$ 下界，其中 $\kappa_y \le \bar \kappa_y$ 是下层问题的条件数。我们的下界首次在此设定下，就条件数依赖性而言，证明了双层问题与极小极大问题之间存在可证明的差距，并且当下层函数为二次函数时，该下界在对数因子意义下是紧的。我们的下界可以扩展到多种设定。

    arXiv:2511.22331v5 Announce Type: replace-cross  Abstract: Bilevel optimization minimizes an objective function, defined by an upper-level problem whose feasible region is the solution of a lower-level problem. We study the oracle complexity of finding an $\epsilon$-stationary point with first-order methods when the upper-level problem is nonconvex, and the lower-level problem is strongly convex. Recent works achieve a $\tilde{\mathcal{O}}(\bar \kappa_y^{7/2} \epsilon^{-2})$ upper bound that is near-optimal in $\epsilon$. In this work, we establish a new $\Omega(\kappa_y^{5/2} \epsilon^{-2})$ lower bound, where $\kappa_y \le \bar \kappa_y$ is the lower-level condition number. Our lower bound establishes the first provable gap {in terms of condition number dependency} between bilevel problems and minimax problems in this setup, and \textit{is tight up to logarithmic factors when the lower-level function is quadratic.} Our lower bounds can be extended to various settings. (1) For second-
    
[^400]: 面向短文本嵌入聚类的可扩展轻参数谱方法及基于内聚性的评估指标

    Scalable Parameter-Light Spectral Method for Clustering Short Text Embeddings with a Cohesion-Based Evaluation Metric

    [https://arxiv.org/abs/2511.19350](https://arxiv.org/abs/2511.19350)

    本文提出一种无需预先指定聚类数量、可扩展的轻参数谱聚类方法，并引入内聚比作为短文本聚类质量的有效内在评估指标。

    

    短文本聚类通常需要预先指定聚类数量。我们通过基于余弦相似度构建的归一化拉普拉斯矩阵的谱间隙来估计聚类数量。对于大规模数据集，我们结合来自随机子样本的估计值。随后，我们对完整样本的谱嵌入应用K-Means或层次凝聚聚类（HAC）。我们还研究了内聚比，该指标将簇内平均相似度与全局平均相似度进行比较。在六个文本数据集和四种嵌入模型上，谱HAC流水线在评估的六种流水线中取得了最高的平均调整兰德指数和Fowlkes-Mallows分数；Leiden算法则取得了最高的平均归一化互信息。在汇总的所有配置中，内聚比在四个内在评估指标中与归一化互信息和同质性具有最强的秩相关性。

    arXiv:2511.19350v3 Announce Type: replace-cross  Abstract: Clustering short texts often requires specifying the number of clusters in advance. We estimate this number from gaps in the spectrum of a normalized Laplacian constructed from cosine similarities. For large datasets, we combine estimates from random subsamples. We then apply K-Means or hierarchical agglomerative clustering (HAC) to a spectral embedding of the full sample. We also study the Cohesion Ratio, which compares mean within-cluster similarity with the global mean similarity. Across six text datasets and four embedding models, the spectral HAC pipeline had the highest mean adjusted Rand index and Fowlkes-Mallows score among the six pipelines evaluated. Leiden had the highest mean normalized mutual information. Across the pooled configurations, the Cohesion Ratio had the strongest rank correlations with normalized mutual information and homogeneity among the four intrinsic scores.
    
[^401]: 离线数据在线上价值几何？学习价值包络以塑造探索

    How Much Is Offline Data Worth Online? Learning Value Envelopes to Shape Exploration

    [https://arxiv.org/abs/2510.19528](https://arxiv.org/abs/2510.19528)

    该论文提出“价值包络”这一两阶段框架，从离线数据中学习最优值函数的上下界（显式建模为随机变量），并将其融入在线算法以剪枝动作、降低探索奖励，从而加速在线强化学习。

    

    我们研究利用离线数据加速在线强化学习这一基本问题。对最优值函数的界能让乐观算法剪枝动作并降低其探索奖励，但现有分析假设这些界是预先已知且确定成立的。我们研究如何从先前收集的轨迹中学习这样的界，将其称为“价值包络”，并量化它们对在线学习的收益。为此，我们引入一个两阶段框架：第一阶段利用离线数据推导最优值的上下界，第二阶段在不接触原始数据的情况下，将这些学习到的界融入在线算法。与依赖固定塑形函数的方法不同，我们的包络是数据驱动的，并被显式建模为随机变量，通过滤子论证来分离两个阶段。该分析确立……

    arXiv:2510.19528v3 Announce Type: replace-cross  Abstract: We investigate the fundamental problem of leveraging offline data to accelerate online reinforcement learning. Bounds on the optimal value function allow optimistic algorithms to prune actions and reduce their exploration bonuses, but existing analyses assume that these bounds are known in advance and hold with certainty. We study how to learn such bounds from previously collected trajectories, referring to them as value envelopes, and quantify their benefits for online learning. To this end, we introduce a two-stage framework: the first stage uses offline data to derive upper and lower bounds on the optimal values, while the second incorporates these learned bounds into an online algorithm without access to the raw data. In contrast to approaches that rely on fixed shaping functions, our envelopes are data-driven and explicitly modeled as random variables, with a filtration argument separating the two phases. The analysis esta
    
[^402]: 基于生成式轨迹策略的离线强化学习

    Offline Reinforcement Learning with Generative Trajectory Policies

    [https://arxiv.org/abs/2510.11499](https://arxiv.org/abs/2510.11499)

    该论文提出将扩散、流匹配和一致性模型等现代生成模型统一视为学习由常微分方程支配的连续时间生成轨迹的特例，并据此提出生成式轨迹策略（GTP），从而弥合了离线强化学习中缓慢迭代模型与快速单步模型之间在效率与性能上的权衡。

    

    生成模型因其能够捕捉复杂的多模态行为，已成为离线强化学习（RL）中一类强大的策略。然而，现有方法面临着一个鲜明的权衡：以扩散策略为代表的缓慢迭代模型计算成本高昂，而以一致性策略为代表的快速单步模型往往存在性能下降的问题。在本文中，我们证明了弥合这一差距是可能的。我们认为，突破单个方法局限性的关键在于一种统一的视角：将现代生成模型（包括扩散模型、流匹配和一致性模型）视为学习由常微分方程（ODE）支配的连续时间生成轨迹的特定实例。这一有原则的基础为强化学习中的生成策略提供了更清晰的设计空间，并使我们能够提出生成式轨迹策略（GTPs）。

    arXiv:2510.11499v3 Announce Type: replace-cross  Abstract: Generative models have emerged as a powerful class of policies for offline reinforcement learning (RL) due to their ability to capture complex, multi-modal behaviors. However, existing methods face a stark trade-off: slow, iterative models like diffusion policies are computationally expensive, while fast, single-step models like consistency policies often suffer from degraded performance. In this paper, we demonstrate that it is possible to bridge this gap. The key to moving beyond the limitations of individual methods, we argue, lies in a unifying perspective that views modern generative models, including diffusion, flow matching, and consistency models, as specific instances of learning a continuous-time generative trajectory governed by an Ordinary Differential Equation (ODE). This principled foundation provides a clearer design space for generative policies in RL and allows us to propose Generative Trajectory Policies (GTPs
    
[^403]: 切片最优传输导论：基础、进展、扩展与应用

    An Introduction to Sliced Optimal Transport: Foundations, Advances, Extensions, and Applications

    [https://arxiv.org/abs/2508.12519](https://arxiv.org/abs/2508.12519)

    本文全面综述了切片最优传输（SOT）的数学基础、方法论进展、计算方法与应用，展示了其借助一维最优传输的易处理性，在保留几何结构的同时实现对概率测度距离、重心和核进行快速可扩展计算的优势。

    

    切片最优传输（Sliced Optimal Transport, SOT）是最优传输（OT）中一个快速发展的分支，它利用了一维最优传输问题的易处理性。通过结合最优传输、积分几何和计算统计学的工具，SOT能够对概率测度的距离、重心和核进行快速且可扩展的计算，同时保留丰富的几何结构。本文对SOT进行了全面的综述，涵盖其数学基础、方法论进展、计算方法和应用。我们讨论了最优传输与一维最优传输的关键概念、积分几何工具（如Radon变换）在投影测度中的作用，以及估计切片距离的统计技术。论文还进一步探讨了近期的方法论进展，包括非线性投影、改进的蒙特卡洛近似、一维最优传输的统计估计技术等。

    arXiv:2508.12519v3 Announce Type: replace-cross  Abstract: Sliced Optimal Transport (SOT) is a rapidly developing branch of optimal transport (OT) that exploits the tractability of one-dimensional OT problems. By combining tools from OT, integral geometry, and computational statistics, SOT enables fast and scalable computation of distances, barycenters, and kernels for probability measures, while retaining rich geometric structure. This paper provides a comprehensive review of SOT, covering its mathematical foundations, methodological advances, computational methods, and applications. We discuss key concepts of OT and one-dimensional OT, the role of tools from integral geometry such as Radon transform in projecting measures, and statistical techniques for estimating sliced distances. The paper further explores recent methodological advances, including non-linear projections, improved Monte Carlo approximations, statistical estimation techniques for one-dimensional optimal transport, we
    
[^404]: TSLA：面向自动驾驶车辆平台的语义分割任务特定学习自适应方法

    TSLA: A Task-Specific Learning Adaptation for Semantic Segmentation on Autonomous Vehicles Platform

    [https://arxiv.org/abs/2508.12279](https://arxiv.org/abs/2508.12279)

    该论文提出TSLA框架，通过宽度乘数、分类器深度和分类器核的三层控制机制，根据自动驾驶硬件的计算能力和场景需求动态定制语义分割网络，在嵌入式平台上实现更好的资源分配与性能表现。

    

    arXiv:2508.12279v3 公告类型：交叉替换 摘要：自动驾驶平台面临多样化的驾驶场景，每个场景具有不同的硬件资源和精度要求。鉴于嵌入式设备的计算限制，在部署到NVIDIA DRIVE PX 2等目标平台时，考虑计算成本至关重要。我们的目标是根据自动驾驶硬件的计算能力和特定场景来定制语义分割网络。我们通过三层控制机制——宽度乘数、分类器深度和分类器核——实现动态自适应能力，从而能够根据硬件约束和任务需求对模型组件进行细粒度控制。这种自适应能力促进了广泛的模型缩放、对最终层的有针对性的细化以及针对特定场景的核大小优化，从而实现更好的资源分配和性能提升。此外，我们还……（原文在此处截断）

    arXiv:2508.12279v3 Announce Type: replace-cross  Abstract: Autonomous driving platforms encounter diverse driving scenarios, each with varying hardware resources and precision requirements. Given the computational limitations of embedded devices, it is crucial to consider computing costs when deploying on target platforms like the NVIDIA\textsuperscript{\textregistered} DRIVE PX 2. Our objective is to customize the semantic segmentation network according to the computing power and specific scenarios of autonomous driving hardware. We implement dynamic adaptability through a three-tier control mechanism -- width multiplier, classifier depth, and classifier kernel -- allowing fine-grained control over model components based on hardware constraints and task requirements. This adaptability facilitates broad model scaling, targeted refinement of the final layers, and scenario-specific optimization of kernel sizes, leading to improved resource allocation and performance.   Additionally, we l
    
[^405]: 扩散模型的分数增强

    Score Augmentation for Diffusion Models

    [https://arxiv.org/abs/2508.07926](https://arxiv.org/abs/2508.07926)

    该论文提出专为扩散模型设计的数据增强框架 ScoreAug，通过在带噪数据上施加变换并要求去噪器预测原始目标的增强版本，构建等变学习目标，使模型能在不同去噪空间中学习分数，有效缓解数据有限情况下的过拟合问题。

    

    扩散模型在生成建模中取得了显著的成就。然而，本研究证实了扩散模型训练中存在过拟合现象，尤其是在数据有限的场景下。为应对这一挑战，我们提出了分数增强，这是一种专为扩散模型设计的新型数据增强框架。与在干净数据上进行变换的传统增强方法不同，ScoreAug 将变换应用于带噪数据，这与扩散模型固有的去噪机制相契合。关键在于，ScoreAug 进一步要求去噪器预测原始目标的增强版本，这一设计构建了一个等变学习目标，使去噪器能够在不同的去噪空间中学习分数，从而实现我们所称的“分数增强”。我们还从理论上分析了一般变换下不同空间中分数之间的关系。在实验中，我们扩展……（摘要原文在此处截断）

    arXiv:2508.07926v2 Announce Type: replace  Abstract: Diffusion models have achieved remarkable success in generative modeling. However, this study confirms the existence of overfitting in diffusion model training, particularly in data-limited regimes. To address this challenge, we propose Score Augmentation (ScoreAug), a novel data augmentation framework specifically designed for diffusion models. Unlike conventional augmentation approaches that operate on clean data, ScoreAug applies transformations to noisy data, aligning with the inherent denoising mechanism of diffusion. Crucially, ScoreAug further requires the denoiser to predict the augmentation of the original target. This design establishes an equivariant learning objective, enabling the denoiser to learn scores across varied denoising spaces, thereby realizing what we term score augmentation. We also theoretically analyze the relationship between scores in different spaces under general transformations. In experiments, we exte
    
[^406]: CoMPAS3D：面向交互式运动的数据集与基准

    CoMPAS3D: A Dataset and Benchmark for Interactive Motion

    [https://arxiv.org/abs/2507.19684](https://arxiv.org/abs/2507.19684)

    该论文提出将具有规范动作词汇和社区公认评判标准的萨尔萨舞作为具身交互评估领域，并构建了CoMPAS3D数据集与基准，以评估交互式动作生成中反应性动作的语义有效性与恰当性。

    

    社交互动型人形机器人旨在通过身体与人类进行交互，并实时适应伙伴的运动、意图和能力。这需要模型既能理解身体如何运动，又能理解这些运动所表达的含义。然而，现有的交互式动作生成评估框架并未评估所生成的反应性动作在共享动作词汇体系中是否有效或恰当：现有框架依赖FID、节拍对齐等运动学指标，无法捕捉这一语义属性，而即兴互动数据集又缺乏细粒度的动作标注。受围棋、国际象棋等游戏计算化评估的启发，我们提出将萨尔萨舞作为一个具身交互评估领域。萨尔萨舞具有交互性和双人配对性，并受动作词汇以及社区公认的评判标准（涵盖时机、音乐性、技术、难度、配合与原创性）的约束。我们预……（原文摘要在此处截断）

    arXiv:2507.19684v3 Announce Type: replace-cross  Abstract: Socially interactive humanoids aim to interact with humans through their bodies, adapting in real time to a partner's movement, intent, and abilities. This requires models that understand both how bodies move and what their movements mean. Yet, existing evaluation frameworks for interactive motion generation do not assess whether generated reactive motions are valid or appropriate within a shared movement vocabulary. Existing frameworks rely on kinematic metrics such as FID and beat alignment that cannot capture this semantic property, while improvised interaction datasets lack fine-grained move annotations. Inspired by computational evaluations of games such as Go and Chess, we propose Salsa as an embodied interaction evaluation domain. Salsa is interactive, dyadic, and governed by a move vocabulary and community-validated judging criteria covering timing, musicality, technique, difficulty, partnering, and originality. We pres
    
[^407]: CPC-CMS：面向文档级情感分析的认知成对比较分类模型选择框架

    CPC-CMS: Cognitive Pairwise Comparison Classification Model Selection Framework for Document-level Sentiment Analysis

    [https://arxiv.org/abs/2507.14022](https://arxiv.org/abs/2507.14022)

    该框架通过认知成对比较加权多标准评估，自动选择文档级情感分析的最优分类模型，并在多个数据集上验证了其有效性。

    

    本研究提出了用于文档级情感分析的认知成对比较分类模型选择（CPC-CMS）框架。基于专家知识判断的CPC方法被用于计算评估标准的权重，这些标准包括准确率、精确率、召回率、F1分数、特异度、马修斯相关系数（MCC）、科恩卡帕系数（Kappa）和效率。选择朴素贝叶斯（NB）、线性支持向量分类（LSVC）、随机森林、逻辑回归、极端梯度提升（XGBoost）、长短期记忆网络（LSTM）和轻量级双向编码器表示（ALBERT）作为分类基线模型。通过形成由分类评估分数相对于标准权重组成的加权决策矩阵，为分类问题选择最佳分类模型。使用三个开放社交媒体数据集来证明所提方法的可行性。

    arXiv:2507.14022v3 Announce Type: replace  Abstract: This study proposes the Cognitive Pairwise Comparison Classification Model Selection (CPC-CMS) framework for document-level sentiment analysis. The CPC, based on expert knowledge judgment, is used to calculate the weights of evaluation criteria, including accuracy, precision, recall, F1-score, specificity, Matthews Correlation Coefficient (MCC), Cohen's Kappa (Kappa), and efficiency. Naive Bayes (NB), Linear Support Vector Classification (LSVC), Random Forest, Logistic Regression, Extreme Gradient Boosting (XGBoost), Long Short-Term Memory (LSTM), and A Lite Bidirectional Encoder Representations from Transformers (ALBERT) are chosen as classification baseline models. A weighted decision matrix consisting of classification evaluation scores with respect to criteria weights is formed to select the best classification model for a classification problem. Three open social media datasets are used to demonstrate the feasibility of the prop
    
[^408]: AirLLM：基于扩散策略的自适应LoRA空中远程微调大语言模型

    AirLLM: Diffusion Policy-based Adaptive LoRA for Remote Fine-Tuning of LLM over the Air

    [https://arxiv.org/abs/2507.11515](https://arxiv.org/abs/2507.11515)

    AirLLM提出了一种基于分层扩散策略的自适应LoRA框架，通过PPO智能体联合考虑无线状态和语言复杂性来动态调整秩配置，从而显著提高空中远程微调的通信效率。

    

    在边缘设备上运行大型语言模型（LLM）日益受到有限通信带宽以及计算和内存成本压力的挑战。因此，云辅助的远程微调变得不可或缺。然而，现有的低秩适应（LoRA）方法通常采用固定或启发式的秩配置，随后通过空中传输所有LoRA参数可能相当低效。为解决这一限制，我们开发了AirLLM，一种用于通信感知LoRA自适应的分层扩散策略框架。具体而言，AirLLM将秩配置建模为覆盖所有插入LoRA投影的结构化动作向量。为解决底层高维序列决策问题，一个近端策略优化（PPO）智能体通过联合观测无线状态和语言复杂性生成粗粒度决策，随后通过扩散模型进行细化。

    arXiv:2507.11515v2 Announce Type: replace-cross  Abstract: Operating Large Language Models (LLMs) on edge devices is increasingly challenged by limited communication bandwidth and strained computational and memory costs. Thus, cloud-assisted remote fine-tuning becomes indispensable. Nevertheless, existing Low-Rank Adaptation (LoRA) approaches typically employ fixed or heuristic rank configurations, and the subsequent over-the-air transmission of all LoRA parameters could be rather inefficient. To address this limitation, we develop AirLLM, a hierarchical diffusion policy framework for communication-aware LoRA adaptation. Specifically, AirLLM models the rank configuration as a structured action vector that spans all LoRA-inserted projections. To solve the underlying high-dimensional sequential decision-making problem, a Proximal Policy Optimization (PPO) agent generates coarse-grained decisions by jointly observing wireless states and linguistic complexity, which are then refined via De
    
[^409]: 重新审视神经老虎机聚类：通过选择性重初始化缓解可塑性丧失

    Revisiting Clustering of Neural Bandits: Selective Reinitialization for Mitigating Loss of Plasticity

    [https://arxiv.org/abs/2506.12389](https://arxiv.org/abs/2506.12389)

    提出SeRe框架，利用贡献效用指标选择性重置利用率低的神经单元，缓解神经老虎机聚类中的可塑性丧失问题，使其能够适应非平稳环境。

    

    老虎机聚类方法通过基于相似性将老虎机分组为聚类，并纳入聚类级别的上下文信息来增强序贯决策，在个性化流媒体推荐等应用中展现出有效性和适应性。然而，当将CB算法扩展到其神经版本（通常称为神经老虎机聚类，即CNB）时，它们会遭受可塑性丧失的问题，即神经网络参数随时间推移变得僵化且适应性下降，限制了其适应非平稳环境的能力（例如推荐系统中动态变化的用户偏好）。为应对这一挑战，我们提出了选择性重初始化，这是一种新颖的老虎机学习框架，能够在不断变化的环境中动态保持CNB算法的适应性。SeRe利用贡献效用指标来识别并选择性地重置未被充分利用的单元，缓解……

    arXiv:2506.12389v4 Announce Type: replace-cross  Abstract: Clustering of Bandits (CB) methods enhance sequential decision-making by grouping bandits into clusters based on similarity and incorporating cluster-level contextual information, demonstrating effectiveness and adaptability in applications like personalized streaming recommendations. However, when extending CB algorithms to their neural version (commonly referred to as Clustering of Neural Bandits, or CNB), they suffer from loss of plasticity, where neural network parameters become rigid and less adaptable over time, limiting their ability to adapt to non-stationary environments (e.g., dynamic user preferences in recommendation). To address this challenge, we propose Selective Reinitialization (SeRe), a novel bandit learning framework that dynamically preserves the adaptability of CNB algorithms in evolving environments. SeRe leverages a contribution utility metric to identify and selectively reset underutilized units, mitigat
    
[^410]: 用于改进动力系统学习的多重打靶神经常微分方程

    Multiple Shooting Neural Ordinary Differential Equations for Improved Learning of Dynamical Systems

    [https://arxiv.org/abs/2506.00724](https://arxiv.org/abs/2506.00724)

    本文提出了一种多重打靶神经常微分方程训练方法（MS-NODE），通过将轨迹划分为独立训练的较小区间并利用等式约束保证连续性，克服了传统单打靶方法收敛性差、超参数调优复杂和数值不稳定的问题。

    

    近年来，机器学习技术已成为科学和工程领域中实现精确高效预测的热门替代方案。其中一种技术是神经常微分方程（NODEs），它使用神经网络来近似系统动力学，该神经网络通过从初始条件出发对网络进行积分所获得的系统状态来进行训练。这种被称为单打靶的训练方法，由于损失景观高度非凸且存在大量局部极小值，常常面临收敛性差的问题，需要复杂的超参数调整，并且当参数偏离最优值时可能在数值上变得不稳定。在这项工作中，我们提出了一种多重打靶训练方法（MS-NODE），该方法将轨迹划分为较小的独立训练区间，并通过等式约束来强制保证连续性。我们还引入了一种在一阶优化中纳入一般非线性等式约束的方法。

    arXiv:2506.00724v2 Announce Type: replace  Abstract: In recent years, machine learning techniques have emerged as popular alternatives for accurate and efficient prediction across science and engineering. One such technique is Neural Ordinary Differential Equations (NODEs), which approximate system dynamics using a neural network trained on system states obtained by integrating the network from initial conditions. This training approach, known as single-shooting, often suffers from poor convergence due to a highly nonconvex loss landscape with many local minima, requires complex hyperparameter tuning, and can become numerically unstable when parameters deviate from their optimal values. In this work, we propose a multiple-shooting training approach (MS-NODE) that divides the trajectory into smaller intervals trained independently, with equality constraints enforcing continuity. We also introduce a method to incorporate general nonlinear equality constraints within first-order optimizat
    
[^411]: 看得远且清晰：通过注意力因果解码缓解多模态大语言模型的幻觉

    Seeing Far and Clearly: Mitigating Hallucinations in MLLMs with Attention Causal Decoding

    [https://arxiv.org/abs/2505.16652](https://arxiv.org/abs/2505.16652)

    提出FarSight——一种即插即用的注意力因果解码策略，通过因果掩码干预离群token的信息传播以增强上下文内推理，从而有效缓解多模态大语言模型中的初始幻觉和滚雪球式幻觉。

    

    多模态大语言模型（MLLMs）的最新进展显著提升了视觉问答任务的性能。然而，它们常常受到幻觉问题的困扰。在这项工作中，幻觉被分为两种主要类型：初始幻觉和滚雪球式幻觉。我们认为，充足的上下文信息可以直接从token的交互过程中提取出来。受解码策略中因果推理的启发，我们提出利用因果掩码在多模态token之间建立信息传播。我们的假设是，这些token之间不充分的交互可能导致模型依赖于离群token，从而忽略密集且丰富的上下文线索。因此，我们提出通过处理离群token来干预信息传播过程，以增强上下文内推理。为实现这一目标，我们提出了FarSight，这是一种通用的即插即用解码策略，用于减少注意力……

    arXiv:2505.16652v3 Announce Type: replace-cross  Abstract: Recent advancements in multimodal large language models (MLLMs) have significantly improved performance in visual question answering. However, they often suffer from hallucinations. In this work, hallucinations are categorized into two main types: initial hallucinations and snowball hallucinations. We argue that adequate contextual information can be extracted directly from the token interaction process. Inspired by causal inference in the decoding strategy, we propose to leverage causal masks to establish information propagation between multimodal tokens. The hypothesis is that insufficient interaction between those tokens may lead the model to rely on outlier tokens, overlooking dense and rich contextual cues. Therefore, we propose to intervene in the propagation process by tackling outlier tokens to enhance in-context inference. With this goal, we present FarSight, a versatile plug-and-play decoding strategy to reduce attent
    
[^412]: Diffmv：面向随机缺失视图与视图惰性医疗预测的统一扩散框架

    Diffmv: A Unified Diffusion Framework for Healthcare Predictions with Random Missing Views and View Laziness

    [https://arxiv.org/abs/2505.11802](https://arxiv.org/abs/2505.11802)

    该论文提出Diffmv，一个统一的扩散生成式框架，通过扩散-去噪机制与多样化上下文条件，解决医疗预测中EHR多视图数据随机缺失视图和视图惰性两大挑战，从而提升多视图数据的利用效果。

    

    先进的医疗预测通过利用预测分析技术，能够显著改善患者的治疗结果。现有工作主要利用电子健康记录（EHR）数据的多种视图（如诊断、化验检测或临床记录）进行模型训练。这些方法通常假设EHR的各视图完整可用，并且所设计的模型能够充分发挥每个视图的潜力。然而在实践中，随机缺失视图和视图惰性是阻碍多视图利用进一步提升的两大重要挑战。为应对这些挑战，我们提出了Diffmv，一个创新的基于扩散的生成式框架，旨在推进对EHR数据多视图的深入利用。具体而言，为解决随机缺失视图问题，我们将EHR数据的各种视图整合到统一的扩散-去噪框架中，并融入多样化的上下文条件以促进……（摘要原文在此处截断）

    arXiv:2505.11802v2 Announce Type: replace-cross  Abstract: Advanced healthcare predictions offer significant improvements in patient outcomes by leveraging predictive analytics. Existing works primarily utilize various views of Electronic Health Record (EHR) data, such as diagnoses, lab tests, or clinical notes, for model training. These methods typically assume the availability of complete EHR views and that the designed model could fully leverage the potential of each view. However, in practice, random missing views and view laziness present two significant challenges that hinder further improvements in multi-view utilization. To address these challenges, we introduce Diffmv, an innovative diffusion-based generative framework designed to advance the exploitation of multiple views of EHR data. Specifically, to address random missing views, we integrate various views of EHR data into a unified diffusion-denoising framework, enriched with diverse contextual conditions to facilitate prog
    
[^413]: ResBench：面向资源感知的大语言模型生成FPGA设计基准测试

    ResBench: Benchmarking LLM-Generated FPGA Designs with Resource Awareness

    [https://arxiv.org/abs/2503.08823](https://arxiv.org/abs/2503.08823)

    ResBench是首个关注FPGA硬件资源效率的LLM代码生成基准，通过12个类别共56个问题评估LLM生成的HDL代码，弥补了现有基准只关注功能正确性而忽视资源使用的不足。

    

    现场可编程门阵列（FPGA）在现代硬件设计中被广泛使用，但为FPGA实现编写硬件描述语言（HDL）代码仍然是一项复杂且耗时的任务。大语言模型（LLM）已成为HDL生成的一种有前景的工具，但现有的LLM代码生成基准主要关注功能正确性，而忽略了硬件资源的使用情况。此外，当前的基准多样性有限，未能充分覆盖现实世界中广泛的FPGA应用。为了解决这些不足，我们提出了ResBench，这是首个专注于资源的基准，旨在明确区分资源优化与低效的LLM生成HDL代码。ResBench包含12个类别共56个问题，涵盖从有限状态机到金融计算等多种应用。我们的开源评估框架通过…（原文在此处截断）自动测试大语言模型。

    arXiv:2503.08823v3 Announce Type: replace-cross  Abstract: Field-Programmable Gate Arrays (FPGAs) are widely used in modern hardware design, yet writing Hardware Description Language (HDL) code for FPGA implementation remains a complex and time-consuming task. Large Language Models (LLMs) have emerged as a promising tool for HDL generation, but existing benchmarks for LLM-based code generation primarily focus on functional correctness while overlooking hardware resource usage. Furthermore, current benchmarks offer limited diversity and do not fully represent the wide range of real-world FPGA applications. To address these shortcomings, we introduce ResBench, the first resource-focused benchmark explicitly designed to distinguish between resource-optimized and inefficient LLM-generated HDL code. ResBench consists of 56 problems across 12 categories, covering applications from finite state machines to financial computing. Our open-source evaluation framework automatically tests LLMs by g
    
[^414]: PFDial：一种基于UML流程图的结构化对话指令微调方法

    PFDial: A Structured Dialogue Instruction Fine-tuning Method Based on UML Flowcharts

    [https://arxiv.org/abs/2503.06706](https://arxiv.org/abs/2503.06706)

    该论文提出基于UML流程图转化为结构化五元组的对话指令微调方法PFDial，使仅用800个样本微调的7B模型在流程驱动对话任务上达到90%以上准确率，且8B模型最高超越GPT-4o达43.88%。

    

    流程驱动的对话系统在严格的预定义流程约束下运行，在客户服务和设备维护等场景中至关重要。尽管大语言模型在对话和推理方面取得了显著进展，但它们在解决这类严格受限的对话任务时仍然存在困难。为应对这一挑战，我们构建了流程流对话数据集，其中包含12,705条高质量的中文对话指令，这些指令源自包含5,055个流程节点的440个流程图。基于PlantUML规范，每个UML流程图被转换为原子对话单元，即结构化五元组。实验结果表明，仅用800个样本训练的7B模型，以及用全部数据训练的0.5B模型，均能达到超过90%的准确率。此外，8B模型最高可超越GPT-4o达43.88%，平均超越11.00%。我们进一步评估了模型在……（摘要在此处截断）

    arXiv:2503.06706v4 Announce Type: replace-cross  Abstract: Process-driven dialogue systems, which operate under strict predefined process constraints, are essential in customer service and equipment maintenance scenarios. Although Large Language Models (LLMs) have shown remarkable progress in dialogue and reasoning, they still struggle to solve these strictly constrained dialogue tasks. To address this challenge, we construct Process Flow Dialogue (PFDial) dataset, which contains 12,705 high-quality Chinese dialogue instructions derived from 440 flowcharts containing 5,055 process nodes. Based on PlantUML specification, each UML flowchart is converted into atomic dialogue units i.e., structured five-tuples. Experimental results demonstrate that a 7B model trained with merely 800 samples, and a 0.5B model trained on total data both can surpass 90% accuracy. Additionally, the 8B model can surpass GPT-4o up to 43.88% with an average of 11.00%. We further evaluate models' performance on ch
    
[^415]: 从不确定到安全：面向安全PDE控制的扩散模型保形自适应

    From Uncertain to Safe: Conformal Adaptation of Diffusion Models for Safe PDE Control

    [https://arxiv.org/abs/2502.02205](https://arxiv.org/abs/2502.02205)

    该论文提出SafeDiffCon框架，利用保形预测估计的不确定性分位数，在后训练和推理两个阶段对预训练扩散模型进行安全约束自适应，从而在偏微分方程（PDE）约束控制中实现安全且最优的控制。

    

    arXiv:2502.02205v5 公告类型：替换 摘要：深度学习在偏微分方程（PDE）约束控制中的应用正受到越来越多的关注。然而，现有方法很少考虑现实应用中至关重要的安全性要求。为解决这一局限，我们提出了用于PDE控制的安全扩散模型（SafeDiffCon），该方法引入不确定性分位数作为模型不确定性量化，通过后训练和推理两个阶段在安全约束下实现最优控制。首先，我们的方法对预训练扩散模型进行后训练，通过重加权扩散损失融入由保形预测估计的不确定性分位数，从而生成更好地满足安全约束、同时实现更优控制目标的控制序列。其次，在推理阶段，扩散模型通过迭代引导和微调动态调整其生成过程与参数，从而……

    arXiv:2502.02205v5 Announce Type: replace  Abstract: The application of deep learning for partial differential equation (PDE)-constrained control is gaining increasing attention. However, existing methods rarely consider safety requirements crucial in real-world applications. To address this limitation, we propose Safe Diffusion Models for PDE Control (SafeDiffCon), which introduce the uncertainty quantile as model uncertainty quantification to achieve optimal control under safety constraints through both post-training and inference phases. Firstly, our approach post-trains a pre-trained diffusion model to generate control sequences that better satisfy safety constraints while achieving improved control objectives via a reweighted diffusion loss, which incorporates the uncertainty quantile estimated using conformal prediction. Secondly, during inference, the diffusion model dynamically adjusts both its generation process and parameters through iterative guidance and fine-tuning, condit
    
[^416]: 揭示离散线索：面向罕见疾病的卓越医疗预测

    Unveiling Discrete Clues: Superior Healthcare Predictions for Rare Diseases

    [https://arxiv.org/abs/2501.16373](https://arxiv.org/abs/2501.16373)

    本文提出UDC方法，通过揭示离散线索在统一语义空间中桥接文本知识与协作信号，有效解决了罕见疾病因共现信号有限而难以准确预测的问题。

    

    准确的医疗预测对于改善患者的治疗效果至关重要。现有工作主要利用注意力机制或图网络等先进框架来捕获电子健康记录中复杂的协作信号。然而，由于共现信号有限且方法不够贴合，罕见疾病的预测仍然具有挑战性。为了解决这一问题，本文提出了UDC，这是一种新颖的方法，它通过揭示离散线索，在统一的语义空间中桥接一致的文本知识和协作信号，从而丰富罕见疾病的表示语义。具体来说，我们专注于解决两个关键子问题：（1）获取可区分的离散编码以实现精确的疾病表示；（2）在代码级别实现文本知识与协作信号之间的语义对齐。对于第一个子问题，我们改进了标准的向量量化过程以包含（原文在此处截断）

    arXiv:2501.16373v2 Announce Type: replace-cross  Abstract: Accurate healthcare prediction is essential for improving patient outcomes. Existing work primarily leverages advanced frameworks like attention or graph networks to capture the intricate collaborative (CO) signals in electronic health records. However, prediction for rare diseases remains challenging due to limited co-occurrence and inadequately tailored approaches. To address this issue, this paper proposes UDC, a novel method that unveils discrete clues to bridge consistent textual knowledge and CO signals within a unified semantic space, thereby enriching the representation semantics of rare diseases. Specifically, we focus on addressing two key sub-problems: (1) acquiring distinguishable discrete encodings for precise disease representation and (2) achieving semantic alignment between textual knowledge and the CO signals at the code level. For the first sub-problem, we refine the standard vector quantized process to includ
    
[^417]: 超越非退化性：重新审视在线线性规划中的确定性等价启发式算法

    Beyond Non-Degeneracy: Revisiting Certainty Equivalent Heuristic for Online Linear Programming

    [https://arxiv.org/abs/2501.01716](https://arxiv.org/abs/2501.01716)

    该论文证明确定性等价启发式算法（CE）在在线线性规划中无需任何流体正则性或非退化性条件，仅需对分布做温和假设即可达到接近最优的遗憾界，推翻了此前认为退化性必然导致CE性能恶化的普遍观点。

    

    确定性等价启发式算法（CE）是运筹学（OR）和运营管理（OM）中各类动态资源分配问题广泛使用的算法。尽管应用普遍，CE现有的理论保证仅限于满足严格流体正则性条件（尤其是非退化性条件）的情境，人们普遍认为违反这些条件会导致性能恶化，因而需要超越CE的算法创新。在这项工作中，我们在在线线性规划的一般框架下对CE进行了精细的性能分析。我们证明，在对底层分布仅施加温和假设的情况下，CE即可实现一致接近最优的遗憾（误差仅在$T$的多对数因子范围内），而无需依赖任何流体正则性条件。我们的结果表明，与先前的认知相反，CE在大量连续分布的问题实例中有效克服了退化性的诅咒。

    arXiv:2501.01716v3 Announce Type: replace-cross  Abstract: The Certainty Equivalent heuristic (CE) is a widely-used algorithm for various dynamic resource allocation problems in OR and OM. Despite its popularity, existing theoretical guarantees of CE are limited to settings satisfying restrictive fluid regularity conditions, particularly, the non-degeneracy conditions, under the widely held belief that the violation of such conditions leads to performance deterioration and necessitates algorithmic innovation beyond CE.   In this work, we conduct a refined performance analysis of CE within the general framework of online linear programming. We show that CE achieves uniformly near-optimal regret (up to a polylogarithmic factor in $T$) under only mild assumptions on the underlying distribution, without relying on any fluid regularity conditions. Our result implies that, contrary to prior belief, CE effectively beats the curse of degeneracy for a wide range of problem instances with contin
    
[^418]: 基于碰撞的最优传输：玻尔兹曼动力学与无矩阵耦合

    Collision-Based Optimal Transport: Boltzmann Dynamics and Matrix-Free Coupling

    [https://arxiv.org/abs/2412.16385](https://arxiv.org/abs/2412.16385)

    该论文提出一种通过随机二元碰撞演化样本耦合的无矩阵最优传输粒子算法，证明了一维Monge代价下成对平稳匹配即全局最优，并将其泊松化后的动力学归结为玻尔兹曼型跳跃过程，建立了完整的动理学理论框架。

    

    我们提出了一种用于经验最优传输的无矩阵随机粒子方法，其中耦合通过随机化的二元碰撞进行演化，每当传输目标函数下降时，碰撞便交换样本的分配关系。该方法精确保持经验边际分布，仅存储样本及其当前排序，从而避免了稠密代价矩阵。对于具有Monge代价的两个一维经验边际分布，我们证明了每一个成对平稳的匹配都是全局最优的。在严格Monge结构下，单调耦合是唯一的，且随机匹配使期望逆序数呈几何级数衰减，并给出显式的高概率恢复界。经过泊松化处理后，该算法变为一个均匀选取成对相互作用的玻尔兹曼型跳跃过程。我们推导了其生成元、非线性动理学方程、边际不变性与代价耗散，并陈述了在相应条件下可用的混沌传播结果。

    arXiv:2412.16385v3 Announce Type: replace  Abstract: We introduce a matrix-free stochastic particle method for empirical optimal transport in which a coupling evolves through randomized binary collisions that exchange sample assignments whenever the transport objective decreases. The method preserves empirical marginals exactly, stores only samples and current orderings, and avoids dense cost matrices. For two one-dimensional empirical marginals with a Monge cost, we prove that every pairwise-stationary matching is globally optimal. Under strict Monge structure, the monotone coupling is unique and random matching yields geometric decay of the expected inversion count and an explicit high-probability recovery bound. After Poissonization, the algorithm becomes a uniformly selected pair-interaction jump process of Boltzmann type. We derive its generator, nonlinear kinetic equation, marginal invariance, and cost dissipation, and state the propagation-of-chaos consequence available under th
    
[^419]: STDHL：面向风电功率预测的时空动态超图学习

    STDHL: Spatio-Temporal Dynamic Hypergraph Learning for Wind Power Forecasting

    [https://arxiv.org/abs/2412.11393](https://arxiv.org/abs/2412.11393)

    本文提出STDHL框架，利用单个超边同时连接多个风电场节点以紧凑地建模高阶空间相关性，并结合动态超图卷积层与逐节点时间卷积层，有效提升了超短期风电功率预测的精度。

    

    利用风电场之间的时空相关性已被广泛认为是提高超短期风电功率预测精度的有效手段。然而，用于捕获高阶空间相关性的成对图结构存在建模上的挑战，并且随着风电场数量的增加会遭受维度灾难。为解决这一问题，本文提出了一种时空动态超图学习框架。与仅能捕获二元关系的传统成对图不同，超图结构使用单个超边同时连接多个风电场节点，从而以更紧凑的方式表示高阶空间特征。该框架集成了一个用于建模时变空间相关性的动态超图卷积层，以及一个用于时间建模的逐节点时间卷积层。随后，两个超图时空编码器网络被……

    arXiv:2412.11393v2 Announce Type: replace  Abstract: Leveraging spatio-temporal correlations among wind farms has been widely recognized as an effective means to enhance ultra-short-term wind power forecasting accuracy. However, pair-wise graph structures capturing higher-order spatial correlations present modeling challenges and suffer from the curse of dimensionality as the number of wind farms increases. To address this, a spatio-temporal dynamic hypergraph learning (STDHL) framework is proposed. Unlike conventional pair-wise graphs that only capture binary relationships, the hypergraph structure employs a single hyperedge to connect multiple wind farm nodes simultaneously, thereby representing higher-order spatial features in a more compact manner. The framework integrates a dynamic hypergraph convolutional layer for time-varying spatial correlations and a node-wise temporal convolutional layer for temporal modeling. Subsequently, two hypergraph spatio-temporal encoder networks are
    
[^420]: 基于模拟的贝叶斯推断的统计精度

    The Statistical Accuracy of Simulation-based Bayesian Inference

    [https://arxiv.org/abs/2411.12068](https://arxiv.org/abs/2411.12068)

    本文针对神经后验估计、似然估计和比率估计等多种基于模拟的贝叶斯推断（SBI）方法，提出了一个统一的后验集中性理论结果，强调观测数据与模拟训练数据的兼容性是保证推断准确性的关键，并证明温度调节方法可以缓解模型误设带来的推断偏差。

    

    基于模拟的贝叶斯推断（SBI）方法，如神经后验估计、似然估计和比率估计，能够在复杂建模场景中提供准确的后验近似，这些场景包括基于似然的方法计算成本高昂、或必须进行摊销式推断的情况。我们利用这些方法的共同结构，提供了一个新颖的后验集中性理论结果，该结果在假设模型能够生成与观测数据足够接近的训练数据的前提下，同时适用于上述每一种SBI方法。观测数据与合成数据之间的这种兼容性在我们的理论和SBI方法的实证准确性中都起着关键作用，因为在模型误设的情况下，SBI方法可能会给出较差的推断结果。虽然已有若干方法被提出用于解决这一问题，我们证明了温度调节（tempering）方法能够提供……

    arXiv:2411.12068v2 Announce Type: replace-cross  Abstract: Bayesian simulation-based inference (SBI) methods, such as neural posterior, likelihood, and ratio estimation, can provide accurate posterior approximations in complex modeling scenarios where likelihood-based methods are computationally costly or when conducting amortized inference is a necessity. We leverage the shared structure of these methods to provide a novel posterior concentration result that is simultaneously applicable to each of the aforementioned SBI methods under the assumption that the assumed model can generate training data that is sufficiently close to the observed data. This compatibility between observed and synthetic data plays a pivotal role both in our theory and in the empirical accuracy of SBI methods, which can deliver poor inferences in the presence of model misspecification. While several approaches have been suggested to rectify this issue, we show that a tempering approach delivers inferences that 
    
[^421]: DRL-AdaPart：基于深度强化学习驱动的自适应STAR-RIS分区方法，实现公平高效的资源利用

    DRL-AdaPart: DRL-Driven Adaptive STAR-RIS Partitioning for Fair and Efficient Resource Utilization

    [https://arxiv.org/abs/2407.06868](https://arxiv.org/abs/2407.06868)

    提出了一种基于深度强化学习的自适应STAR-RIS单元分区方法DRL-AdaPart，通过联合优化相移与子表面分配变量并引入惩罚项智能停用多余单元，在保证资源高效利用的同时，为静态和移动用户提供公平且高速的数据速率。

    

    在本工作中，我们提出了一种同时传输与反射可重构智能表面（STAR-RIS）单元的高效资源利用方法，以确保公平且高速的数据速率。我们引入了一个子表面分配变量，用于确定分配给每个用户的STAR-RIS单元数量，并通过使用经过适当定制的深度强化学习（DRL）算法，联合优化STAR-RIS的相移和子表面分配变量，从而最大化数据速率之和。所提出的DRL方法还与Dinkelbach算法以及所设计的混合DRL方法进行了比较。在DRL模型中引入了惩罚项，通过在不需要时智能地停用STAR-RIS单元来增强资源利用率。所提出的DRL方法能够为静态和移动用户实现公平且高速的数据速率，同时通过广泛的（仿真验证）确保高效的资源利用。

    arXiv:2407.06868v3 Announce Type: replace-cross  Abstract: In this work, we propose a method for efficient resource utilization of simultaneously transmitting and reflecting reconfigurable intelligent surface (STAR-RIS) elements to ensure fair and high data rates. We introduce a subsurface assignment variable that determines the number of STAR-RIS elements allocated to each user and maximizes the sum of the data rates by jointly optimizing the phase shifts of the STAR-RIS and the subsurface assignment variables using an appropriately tailored deep reinforcement learning (DRL) algorithm. The proposed DRL method is also compared with a Dinkelbach algorithm and the designed hybrid DRL approach. A penalty term is incorporated into the DRL model to enhance resource utilization by intelligently deactivating STAR-RIS elements when not required. The proposed DRL method can achieve fair and high data rates for static and mobile users while ensuring efficient resource utilization through extensi
    
[^422]: PRICE：一个用于跨数据库基数估计的预训练模型

    PRICE: A Pretrained Model for Cross-Database Cardinality Estimation

    [https://arxiv.org/abs/2406.01027](https://arxiv.org/abs/2406.01027)

    PRICE是一个预训练的多表基数估计模型，它通过学习可迁移的低层次数据特征并利用自注意力机制掌握元知识，能以极低的准备成本直接应用于任何新数据库并获得高精度估计。

    

    基数估计（CardEst）对于优化查询执行计划至关重要。近年来基于机器学习的基数估计方法虽然能达到很高的准确率，但由于准备成本高且缺乏跨数据库的可迁移性，在实际部署中面临挑战。本文提出了PRICE，一个预训练的多表基数估计模型，以解决上述局限。PRICE采用与数据分布和查询信息相关的低层次但可迁移的特征，并巧妙地运用自注意力模型来学习元知识，从而在任何数据库中计算基数。它可以普遍应用于任何未见过的数据库并取得高估计准确率，而其准备成本仅与基于一维直方图的基础基数估计方法相当。此外，PRICE还可以在任何特定数据库上进行微调，进一步提升其性能。我们使用30个多样化的数据集对PRICE进行预训练，整个过程在大约5小时内完成……

    arXiv:2406.01027v2 Announce Type: replace-cross  Abstract: Cardinality estimation (CardEst) is essential for optimizing query execution plans. Recent ML-based CardEst methods achieve high accuracy but face deployment challenges due to high preparation costs and lack of transferability across databases. In this paper, we propose PRICE, a PRetrained multI-table CardEst model, which addresses these limitations. PRICE takes low-level but transferable features w.r.t. data distributions and query information and elegantly applies self-attention models to learn meta-knowledge to compute cardinality in any database. It is generally applicable to any unseen new database to attain high estimation accuracy, while its preparation cost is as little as the basic one-dimensional histogram-based CardEst methods. Moreover, PRICE can be finetuned to further enhance its performance on any specific database.   We pretrained PRICE using 30 diverse datasets, completing the process in about 5 hours with a re
    
[^423]: 大语言模型用于调整演化策略

    Large Language Models for Tuning Evolution Strategies

    [https://arxiv.org/abs/2405.10999](https://arxiv.org/abs/2405.10999)

    本文提出一种离线闭环反馈机制，利用本地开源大语言模型自动优化(1+1)-演化策略的步长自适应规则，所选规则部署时无需LLM调用，并在未见过的BBOB基准上显著优于指数Rechenberg自适应方法。

    

    大语言模型展现出广泛的编码与推理能力，可被用于自动化算法配置。本文提出了一种离线闭环反馈机制，其中本地开源权重的LLM迭代地检查执行日志，对(1+1)-演化策略（ES）的步长自适应代码提出改进建议，并在连续最小化基准测试上评估所得规则。胜出的规则将被固定，部署时无需任何LLM调用。以窗口化1/5规则为种子，跨三个独立的llama3:70b合成种子，训练阶段选出的规则在八个未见过的BBOB函数（N取{10, 20, 40}）上显著优于指数Rechenberg自适应（经Holm校正的 p <= 0.0179），并与窗口化1/5规则和40次试验的Optuna-TPE基线表现相当但不超越。我们还记录了合成种子之间的显著差异以及约18.5倍的离线成本……

    arXiv:2405.10999v2 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) exhibit broad coding and reasoning capabilities that can be harnessed for automated algorithm configuration. This paper presents an offline closed-loop feedback mechanism in which a local open-weight LLM iteratively inspects execution logs, proposes refinements to the step-size adaptation code of a (1+1)-Evolution Strategy (ES), and evaluates the resulting rule on continuous minimization benchmarks. The winning rule is frozen and requires zero LLM calls at deployment. Seeded from the windowed 1/5-rule across three independent llama3:70b synthesis seeds, the train-selected rule significantly outperforms exponential Rechenberg adaptation on eight unseen BBOB functions at N in {10, 20, 40} (Holm-corrected p <= 0.0179) and matches, without surpassing, the windowed 1/5-rule and 40-trial Optuna-TPE baselines. We also document substantial variance across synthesis seeds and an approximately 18.5x offline c
    
[^424]: 人工智能模型中的公平追求：一项调查

    The Pursuit of Fairness in Artificial Intelligence Models: A Survey

    [https://arxiv.org/abs/2403.17333](https://arxiv.org/abs/2403.17333)

    人工智能模型中的公平追求至关重要，研究人员努力解决偏见问题，确保模型不会有意或无意地对某些群体产生偏见。

    

    现在，人工智能（AI）模型被广泛应用于医疗、教育和就业等方方面面。由于它们被应用于许多敏感环境，并做出可能改变人生的决策，潜在的偏见结果成为一个紧迫的问题。开发人员应确保这类模型不会表现出任何意外的歧视行为，比如偏爱某些性别、种族或残疾人士。随着人工智能系统的普遍传播，研究人员和从业者对不公平模型越来越有意识，并致力于减少其中的偏见。在解决这些问题方面已经进行了重要研究，以确保模型不会有意或无意地延续偏见。这项调查概述了研究人员如何促进人工智能系统的公平性。我们探讨了当前文献中存在的公平性不同定义。

    arXiv:2403.17333v1 Announce Type: new  Abstract: Artificial Intelligence (AI) models are now being utilized in all facets of our lives such as healthcare, education and employment. Since they are used in numerous sensitive environments and make decisions that can be life altering, potential biased outcomes are a pressing matter. Developers should ensure that such models don't manifest any unexpected discriminatory practices like partiality for certain genders, ethnicities or disabled people. With the ubiquitous dissemination of AI systems, researchers and practitioners are becoming more aware of unfair models and are bound to mitigate bias in them. Significant research has been conducted in addressing such issues to ensure models don't intentionally or unintentionally perpetuate bias. This survey offers a synopsis of the different ways researchers have promoted fairness in AI systems. We explore the different definitions of fairness existing in the current literature. We create a compr
    
[^425]: 使用聚合规范化扩散的医学影像无监督异常检测

    Unsupervised Anomaly Detection in Medical Imaging using Aggregated Normative Diffusion

    [https://arxiv.org/abs/2312.01904](https://arxiv.org/abs/2312.01904)

    该论文提出了名为ANDi的无监督异常检测新方法，通过聚合在金字塔高斯噪声上训练的去噪扩散概率模型中预测去噪步骤与真实反向转移之间的差异，解决了现有方法在多模态MRI数据中难以泛化到多种异常类型的问题。

    

    早期检测医学图像中的异常（如脑部磁共振成像MRI）对于许多疾病的诊断和治疗具有重要意义。有监督机器学习方法仅适用于标注数据充足且数量较少的病理类型。相比之下，无监督异常检测（UAD）通过识别与正常模式的偏差，有潜力检测更广泛的异常类型。我们的研究表明，以往最先进的UAD方法在多模态MRI数据中难以良好地泛化到多样化的异常类型。为克服这一问题，我们提出了一种名为聚合规范化扩散的新UAD方法。ANDi通过聚合在金字塔高斯噪声上训练的去噪扩散概率模型（DDPM）中预测的去噪步骤与真实反向转移之间的差异来进行异常检测。我们将ANDi与（摘要在此处截断）

    arXiv:2312.01904v2 Announce Type: replace-cross  Abstract: Early detection of anomalies in medical images such as brain magnetic resonance imaging (MRI) is highly relevant for diagnosis and treatment of many medical conditions. Supervised machine learning methods are limited to asmall number of pathologies where there is good availability of labeled data. In contrast, unsupervised anomaly detection (UAD) has the potential to identify a broader spectrum of anomalies by spotting deviations from normal patterns. Our research demonstrates that previous state-of-the-art UAD approaches do not generalise well to diverse types of anomalies in multi-modal MRI data. To overcome this, we introduce a new UAD method named Aggregated Normative Diffusion (ANDi). ANDi operates by aggregating differences between predicted denoising steps and ground truth backwards transitions in Denoising Diffusion Probabilistic Models (DDPMs) that have been trained on pyramidal Gaussian noise. We validate ANDi against
    
[^426]: 时变的Blackwell可逼近性及其在吸收博弈中的应用

    Time-Dependent Blackwell Approachability and Application to Absorbing Games

    [https://arxiv.org/abs/2303.04956](https://arxiv.org/abs/2303.04956)

    该论文将Blackwell可逼近性框架推广到结果函数和内积随时间变化的情形，为Blackwell算法的时变扩展建立了一般性收敛保证，并在目标集为正交卦限时提出一族可产生不同收敛速度的时变内积，进而应用于吸收博弈。

    

    Blackwell可逼近性（Blackwell，1954，1956）是一个非常通用的在线学习框架，其中决策者获得向量值的结果，目标是使平均结果收敛到给定的“目标”集合。Blackwell给出了一个充分条件，保证决策者在对抗性环境中拥有能够确保这种收敛的策略，同时也给出了我们如今所称的Blackwell算法，该算法可以确保收敛性。此后，Blackwell可逼近性被应用于众多问题，特别是在遗憾最小化和博弈论领域。我们通过允许结果函数和内积随时间变化来扩展这一框架。我们为Blackwell算法在此框架下的自然扩展形式建立了一般性的收敛保证。在目标集合为正交卦限的情形下，我们提出了一族时变内积，能够产生不同的收敛速度。

    arXiv:2303.04956v3 Announce Type: replace-cross  Abstract: Blackwell's approachability (Blackwell, 1954, 1956) is a very general online learning framework where a Decision Maker obtains vector-valued outcomes, and aims at the convergence of the average outcome to a given ``target'' set. Blackwell gave a sufficient condition for the decision maker having a strategy guaranteeing such a convergence against an adversarial environment, as well as what we now call the Blackwell's algorithm, which then ensures convergence. Blackwell's approachability has since been applied to numerous problems, in regret minimization and game theory, in particular. We extend this framework by allowing the outcome function and the inner product to be time-dependent. We establish a general guarantee for the natural extension to this framework of Blackwell's algorithm. In the case where the target set is an orthant, we present a family of time-dependent inner products which yields different convergence speeds fo
    
[^427]: 中心自编码器：通过特征空间的径向变形实现基于半径的异常检测

    Centric Autoencoders: Radius-Based Anomaly Detection through Radial Deformations of Feature Space

    [https://arxiv.org/abs/2203.15884](https://arxiv.org/abs/2203.15884)

    该论文提出中心自编码器（cAE），摒弃传统的重建误差阈值法，转而基于样本到正常类质心的半径进行异常检测，并通过特征空间的径向变形优化检测效果。

    

    自编码器通常通过对重建误差设置阈值来进行异常检测。我们研究了一种不同的、几何性的判据：每个点到正常类质心的距离（半径）。基于半径的分类可以直接应用于输入空间，并且可以通过径向变形来改进，即围绕中心对各特征轴进行逐特征的压缩或扩展。我们通过有监督的贪心搜索以及在因子向量超球面上的角度梯度上升来优化变形因子。随后我们提出了中心自编码器（cAE）：这类自编码器通过输出的半径对输入进行分类，并采用惩罚半径变化的径向损失进行训练。我们证明了输出激活函数可能产生伪影，我们称之为“补偿天线”，并提出两种补救措施：向心自编码器（cpAE），在均匀压缩的数据上训练……（摘要原文此处截断）

    arXiv:2203.15884v3 Announce Type: replace-cross  Abstract: Autoencoders are commonly used for anomaly detection by thresholding their reconstruction error. We study a different, geometric criterion: the distance (radius) of each point from the center of mass of the normal class. Radius-based classification can be applied directly in the input space, and it can be improved by radial deformations, that is, per-feature compressions or expansions of the axes around the center. We optimize the deformation factors with a supervised greedy search and with an angular gradient ascent on the hypersphere of factor vectors. We then introduce centric autoencoders (cAEs): autoencoders that classify their inputs by the radius of their outputs and are trained with a radial loss that penalizes changes in radius. We show that output activation functions can create artifacts, which we call compensation antennas, and propose two remedies: the centripetal autoencoder (cpAE), trained on a uniformly compress
    
[^428]: 一个赋予因果分析能力的增强学习智能代理框架：增强自动加密货币交易

    A Framework for Empowering Reinforcement Learning Agents with Causal Analysis: Enhancing Automated Cryptocurrency Trading. (arXiv:2310.09462v1 [cs.AI])

    [http://arxiv.org/abs/2310.09462](http://arxiv.org/abs/2310.09462)

    本研究提出了一个基于强化学习的自动交易系统框架CausalReinforceNet，通过因果分析增强了强化学习代理的能力，以提高对加密货币市场的交易能力。

    

    尽管人工智能增强交易方法取得了一定进展，但在快速发展的加密货币市场中开发盈利的自动交易系统仍然具有挑战性。本研究旨在通过开发基于强化学习的自动交易系统来解决这些挑战，针对五种热门的替代加密货币（即比特币以外的加密货币）：币安币、以太坊、莱特币、瑞波币和泰达币。为此，我们提出了CausalReinforceNet，一个被构建为决策支持系统的框架。作为交易系统的基础架构，CausalReinforceNet框架通过因果分析增强了强化学习代理的能力。在该框架内，我们在特征工程过程中使用贝叶斯网络来识别影响加密货币价格变动的具有因果关系的最相关特征。此外，我们还通过动态贝叶斯网络将概率性价格方向信号纳入框架中，以增强交易系统的功能。

    Despite advances in artificial intelligence-enhanced trading methods, developing a profitable automated trading system remains challenging in the rapidly evolving cryptocurrency market. This study aims to address these challenges by developing a reinforcement learning-based automated trading system for five popular altcoins~(cryptocurrencies other than Bitcoin): Binance Coin, Ethereum, Litecoin, Ripple, and Tether. To this end, we present CausalReinforceNet, a framework framed as a decision support system. Designed as the foundational architecture of the trading system, the CausalReinforceNet framework enhances the capabilities of the reinforcement learning agent through causal analysis. Within this framework, we use Bayesian networks in the feature engineering process to identify the most relevant features with causal relationships that influence cryptocurrency price movements. Additionally, we incorporate probabilistic price direction signals from dynamic Bayesian networks to enhance
    
[^429]: MAGNet：基于形状的分子生成技术

    MAGNet: Motif-Agnostic Generation of Molecules from Shapes. (arXiv:2305.19303v1 [physics.chem-ph])

    [http://arxiv.org/abs/2305.19303](http://arxiv.org/abs/2305.19303)

    MAGNet是一种基于图的分子生成技术，能够解决现有方法无法代表超出已知motif集之外的分子结构的问题，并在标准基准测试中表现出竞争力。

    

    机器学习在分子领域中的应用极有潜力，可为药物发现提供便利。现有的分子生成模型主要将分子分解为常见的子结构（motifs），之后生成新的化合物。尽管motif的表示法极大地帮助学习分子分布，但是这种方法无法代表超出已知motif集之外的分子结构。我们提出MAGNet，一种基于图的模型，可在分配原子和键类型之前，生成抽象的形状，以减轻这个问题并增加对数据集的灵活性。为此，我们提出了一种新的分子数据分布的因子分解方法，考虑了分子的全局上下文，并促进了原子和键的适当分配。虽然将抽象形状引入分布学习增加了复杂性，但我们证明MAGNet在标准基准测试中具有竞争力的表现。

    Recent advances in machine learning for molecules exhibit great potential for facilitating drug discovery from in silico predictions. Most models for molecule generation rely on the decomposition of molecules into frequently occurring substructures (motifs), from which they generate novel compounds. While motif representations greatly aid in learning molecular distributions, such methods struggle to represent substructures beyond their known motif set. To alleviate this issue and increase flexibility across datasets, we propose MAGNet, a graph-based model that generates abstract shapes before allocating atom and bond types. To this end, we introduce a novel factorisation of the molecules' data distribution that accounts for the molecules' global context and facilitates learning adequate assignments of atoms and bonds onto shapes. While the abstraction to shapes introduces greater complexity for distribution learning, we show the competitive performance of MAGNet on standard benchmarks.
    

