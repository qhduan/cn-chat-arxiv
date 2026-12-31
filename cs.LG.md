# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [In-context calibration enables universal motor decoding across individuals, tasks and species](https://arxiv.org/abs/2612.49156) | 本文提出PANEA运动解码器，通过上下文内估计与群体功能反演相结合，仅凭少量校准试验即可在无需微调或权重更新的情况下，实现跨个体、任务和物种的通用脑机接口运动解码。 |
| [^2] | [Weight-Space 3D Object Localization on Real-World NeRFs](https://arxiv.org/abs/2612.49149) | 该论文将权重空间学习扩展到真实世界NeRF场景的三维物体定位，通过直接从Tri-MipRF模型的三平面特征权重预测三维边界框，在大规模拟合的12,491个真实场景模型上取得了0.301的平均三维IoU。 |
| [^3] | [Steering and certified editing with nearest prototypes](https://arxiv.org/abs/2612.49148) | 该论文提出一种基于最近原型的模型编辑与引导方法，通过存储带半径的原型点并仅在其附近施加编辑向量，无需训练半径即可认证未受影响提示的预测保持不变，从而在实现高效事实编辑（96% 改写问题成功率）的同时显著减少对无关回答的副作用。 |
| [^4] | [Loocas: a skillful small looped neural network for global weather forecasting](https://arxiv.org/abs/2612.49145) | Loocas通过在每步预报中让大气状态四次循环通过同一小组Transformer与卷积模块，仅用990万参数就实现了高精度全球天气预报，证明了权重复用可以替代堆叠层数来获得模型深度。 |
| [^5] | [FocusBranch 2: Fast Few-Pixel Robustness Verification on GPUs](https://arxiv.org/abs/2612.49125) | FocusBranch 2通过GPU向量化的节点搜索（利用Apriori连接将复杂度从二次降至近似线性）和融合内核加速的节点定界，全面加速了少像素鲁棒性验证的每个阶段。 |
| [^6] | [An Optimal Memory Lower Bound for Learning Parity with Noise](https://arxiv.org/abs/2612.49123) | 本文证明了带噪声奇偶学习问题的内存下界猜想，即任何以至少 $2^{-n/200}$ 概率恢复未知向量的学习器都需要 $\Omega(n^2/\epsilon^2)$ 比特内存或 $2^{\Omega(n)}$ 个方程，且该下界在常数因子范围内是最优的。 |
| [^7] | [GraphSim: A Library for GNN-based Rigid-Body Physics Prediction](https://arxiv.org/abs/2612.49119) | GraphSim是一个统一的PyTorch库，它将多种GNN刚体物理预测模型整合到共享流程中，通过可互换的图构建与解码方法实现模型间的直接比较与基准测试，并支持面向机器人实际应用的批量仿真。 |
| [^8] | [QMimic: Simple and Fast Humanoid Motion Tracking with Model-Free Off-Policy Reinforcement Learning](https://arxiv.org/abs/2612.49114) | QMimic采用无模型离策略强化学习，无需世界模型或模拟器梯度，在单个GPU上仅用10分钟即可训练出能跟踪12.9万个人形动作的单一策略，精度媲美基于世界模型的最先进方法。 |
| [^9] | [Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models](https://arxiv.org/abs/2612.49111) | 该研究揭示了循环语言模型中因权重共享引发的跨循环知识迁移会导致机器遗忘在不同循环间不均衡（被遗忘的事实可通过改变循环次数被重新唤起），并提出了通过对选定循环的NPO损失取平均的LoopNPO方法，以在所有循环上实现一致的遗忘效果。 |
| [^10] | [Learning When to Forget at Long Contexts](https://arxiv.org/abs/2612.49109) | 本文提出查询相关衰减（QDecay），让每个查询在读取时动态决定衰减强度，从而自适应地在“偏向近期上下文的建模优势”与“保留远处信息的召回能力”之间取得平衡。 |
| [^11] | [When a Load-Balancing Loss Rewards Dead Experts: Sharp Global Geometry of Switch Routing](https://arxiv.org/abs/2612.49105) | 本文证明 Switch 负载均衡损失的最小值并非普遍认为的 1，其精确下确界为 4/N（N≥3），且该下界在约一半专家被闲置的“半死”路由配置下逼近，说明该损失实际上会奖励“死”专家。 |
| [^12] | [Multiscale Label Manifolds for Label Distribution Learning](https://arxiv.org/abs/2612.49103) | 该论文提出 CFM-LDM，通过粒球层次结构将标签分布分解为正交的多尺度分量，并在每个尺度上学习独立的标签流形，从而解决标签间相关性在不同粒度样本群体间发生偏移或反转的问题。 |
| [^13] | [Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation](https://arxiv.org/abs/2612.49083) | 提出 Meta-Rubrics 框架，使 LLM 智能体能够在部署时仅凭少量环境交互自动发现以自然语言评分准则表示的奖励函数，从而在没有任务特定评估器的开放式任务中实现高效的策略适应。 |
| [^14] | [CD-Spec: Lossless Cross-Block Self-Speculative Decoding for Continuous Diffusion Language Models](https://arxiv.org/abs/2612.49068) | 提出无需训练且无损的跨块自推测解码方法 CD-Spec，将块的早期中间预测作为临时前缀，在单次前向传播中同时推进当前块和未来多个块的生成，在不牺牲生成质量的前提下大幅加速连续扩散语言模型的分块解码。 |
| [^15] | [Executable Financial Reasoning in the FinReason Cup: Program Induction and Rule-Based Audit Verification](https://arxiv.org/abs/2612.49058) | 该论文提出了一个预测时不依赖任何语言模型的可执行金融推理流水线，通过模板识别、从已解答实例归纳精确算术程序以及基于规则的审计验证，在IEEE BigData 2026 FinReason Cup中完全匹配了练习集和580个排行榜案例的所有答案与推理步骤。 |
| [^16] | [Learning with empirical measures: practical transformers with universality guarantees](https://arxiv.org/abs/2612.49054) | 提出分位数Transformer，利用次序统计量将经验测度编码为有限维令牌，在显著降低计算成本的同时，首次为经验测度学习建立了普适逼近理论保证。 |
| [^17] | [AGAM: Alignment-Gated Momentum For Deep Learning Optimization](https://arxiv.org/abs/2612.49043) | 提出了一种即插即用的对齐门控机制AGAM，当历史动量与当前梯度不对齐时自适应地衰减动量贡献，可无缝应用于SGDM、AdamW和Lion等优化器，且几乎没有计算开销、无需额外超参数。 |
| [^18] | [Recalibrated Routing for LLM Judges: Optimizing Classification Metrics On A Budget](https://arxiv.org/abs/2612.49041) | 本文提出ReCal-Route框架，通过将路由问题表述为混合整数线性规划并引入事后重校准机制，直接优化大模型评判路由中用户指定的分类指标，同时提供理论遗憾界保证。 |
| [^19] | [Depth Bounds for 1-Lipschitz Neural Networks](https://arxiv.org/abs/2612.49038) | 该论文首次证明了在谱范数约束下，使用逐元素单调激活函数（如 ReLU）的网络若要达到接近最优的认证半径，其深度必须为 Ω(1/ε)，而 MaxMin、N-激活及残差/三明治结构中的 ReLU 只需固定深度即可。 |
| [^20] | [Anisotropic Gaussian Follow-the-Perturbed-Leader for Structured Online Learning](https://arxiv.org/abs/2612.49037) | 提出了任意协方差高斯 FTPL 的遗憾界（基于协方差与动作集、奖励集兼容性的新度量），证明各向异性 FTPL 在最大匹配等结构化在线学习问题中达到极小极大遗憾率，而独立同分布扰动 FTPL 的最坏情况遗憾严格更差。 |
| [^21] | [Locating is not repairing: A pre-registered test of targeted low-rank edits in small language models answering medical examination questions](https://arxiv.org/abs/2612.49036) | 一项预注册实验表明，在小型语言模型上针对定位层施加的低秩编辑，在提升医学考试问答能力方面并不优于随机位置施加的相同编辑。 |
| [^22] | [Three Bits Are Enough: Training-Free Transform Coding of the Key-Value Cache](https://arxiv.org/abs/2612.49014) | FaP 是一种无需训练的 KV 缓存变换编码方法，通过为不同类型的 token 学习多个主成分基、在 RoPE 兼容坐标下编码键，并利用拉格朗日规则为每个系数自适应分配 0 至 8 比特，从而大幅压缩长上下文推理中 KV 缓存的内存占用。 |
| [^23] | [Causality-Inspired Learning for Synthetic Lethality Prediction in Human Cancers via Functional Perturbation Responses](https://arxiv.org/abs/2612.49010) | 该论文提出了一种因果启发的预测方法CRP4SL，通过从基因扰动响应中推导Boole–Fréchet下界并进行细化与传播，从而更准确地区分人类癌症中隐含的合成致死基因对与非SL基因对。 |
| [^24] | [Cross-Layer Cooperative Intelligence in Assistive and Rehabilitative Robots- A Futuristic Perspective](https://arxiv.org/abs/2612.49009) | 本文提出跨层协同智能（CLCI）架构，通过让异构知识在辅助与康复机器人的控制层级间持续流动，打破感知、规划、控制、安全与学习模块相互割裂的局面，从而实现安全、自适应且可信赖的人机协作。 |
| [^25] | [Shape optimization of waveguide junctions with Boundary Integral Neural Networks](https://arxiv.org/abs/2612.49000) | 该论文提出一种基于边界积分神经网络（BINN）的波导接头形状优化方法，将散射问题转化为以BINN表示的边界积分方程，并利用BINN作为可微代理模型结合信赖域与拟牛顿方法优化NURBS参数化的接头形状，以实现透射能量最大化。 |
| [^26] | [In-Place Updating of Neural Network Weights in NOR Flash Memory Without Erase Operations](https://arxiv.org/abs/2612.48998) | 本文提出InPlace训练方法，通过将训练限制在NOR闪存中仅靠清除位即可达到的权重值，实现无需擦除操作的原地神经网络权重更新，每次更新最多仅改变10%的权重。 |
| [^27] | [A generative language-model route from compositions to DFT-tested magnetic candidates in the Ce-Co-Fe-Cu system](https://arxiv.org/abs/2612.48995) | 该论文将生成式语言模型与微调的CIF-LLaMA结合，在Ce-Co-Fe-Cu体系中提出成分并生成晶体结构，经通用势与磁性筛选及DFT验证，发现了13种训练语料之外、接近凸包且磁矩达标的候选磁性材料，其中8种为全新的待合成成分。 |
| [^28] | [Best-Of-Both-Worlds Causal Bandits With Mediator Feedback](https://arxiv.org/abs/2612.48989) | 该论文提出Causal Tsallis-INF算法，在带有中介变量反馈的因果老虎机设置下，同时对对抗性和随机性环境实现了两全其美的后悔保证。 |
| [^29] | [Sublinear Regret for Online Distributionally Robust Average-Reward MDPs](https://arxiv.org/abs/2612.48973) | 本文针对无限时域平均回报准则下的分布鲁棒强化学习，提出了基于KL模糊集的情景乐观在线算法，并在定量支撑条件下证明了鲁棒Bellman算子的一步跨度收缩性，实现了次线性遗憾保证。 |
| [^30] | [How Robust are Diffusion Classifiers to Data Poisoning Attacks?](https://arxiv.org/abs/2612.48958) | 该论文首次系统研究了扩散分类器对数据投毒攻击的鲁棒性，发现得益于去噪机制，其对干净标签、后门和无差别投毒攻击的抵抗力显著强于ResNet基线，但对无法通过去噪消除的随机标签翻转攻击仍然脆弱。 |
| [^31] | [ResAR: Efficient Residual-Centric Inference for Spacetime Autoregressive Video Generation](https://arxiv.org/abs/2612.48955) | 该论文提出ResAR框架，以近似注意力算子未能解释的输出残差为核心统一注意力稀疏化与KV缓存压缩两类优化目标，实现时空自回归视频生成的高效推理。 |
| [^32] | [Mobformer: A Spatiotemporal Mobility Behavior-Guided Transformer for Shared Bike Status Identification Using GPS Trajectories and Trip Records](https://arxiv.org/abs/2612.48954) | 本文提出Mobformer模型，通过GPS轨迹和行程记录，结合时空出行行为与使用情境的Transformer建模，在类别不平衡条件下实现准确的共享单车状态识别。 |
| [^33] | [Automated Pre-Inspection of Building Energy Efficiency from Street-View Imagery](https://arxiv.org/abs/2612.48949) | 本文提出HOVE多模态框架，通过融合街景图像的监督视觉特征与视觉语言模型提取的语义属性，并利用可观测性感知门控机制按立面可见性加权各属性，实现从建筑外观自动预测与EPC一致的能效等级，在3,912栋英国建筑数据集上比纯视觉基线提升最多3.1个百分点。 |
| [^34] | [EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses](https://arxiv.org/abs/2612.48915) | EviMap提出以实测证据作为共享记忆，利用任务历史指导智能体框架（提示词、工具、控制逻辑）的自我改进，并将整体收益与个别修复独立评估，从而在多个基准上显著提升平均测试准确率。 |
| [^35] | [Optimistic Multiplicative Weights in Zero-Sum Games: Linear Convergence and Sharp Optimism Thresholds](https://arxiv.org/abs/2612.48891) | 该论文解决了 Wei 等人（2021）提出的公开猜想，证明在有限双人零和矩阵博弈中，即使纳什均衡不唯一，同时更新的乐观乘法权重更新（OMWU）也具有线性最后迭代收敛性，并精确刻画了收敛所需的乐观预测强度阈值。 |
| [^36] | [HEP-JEPA2: Dissecting Self-supervised Latent Prediction for Collider Physics](https://arxiv.org/abs/2612.48890) | HEP-JEPA2 通过逐项剖析并改进喷注自监督预训练的任务设计与预测目标（按动量排名查询掩码粒子、加深预测器、掩码 Cambridge/Aachen 子树、融合输入特征与多深度教师嵌入），将 JetClass 冻结线性探针准确率从 66.3% 提升至 80.2%。 |
| [^37] | [Reproducing Three Knowledge Tracing Models](https://arxiv.org/abs/2612.48888) | 本文通过复现KeenKT、FINER和DenoiseKT三个知识追踪模型，揭示了答案信息经由网络路径、预计算查找表和兄弟行评分三条途径泄漏到自身预测中，从而虚增离线AUC的问题。 |
| [^38] | [HE-FastSAC: Heterogeneous Training Objectives for Massively Parallel Off-Policy Reinforcement Learning](https://arxiv.org/abs/2612.48879) | HE-FastSAC通过将并行环境划分为拥有不同目标熵和折扣因子的多个组并共享条件化的actor与critic，在单次运行中以最小开销训练异构训练目标下的策略群体，仅需固定超参数即可在56个连续控制任务上超越强离策略基线。 |
| [^39] | [Information-based feature unlearning: A quantum-inspired perspective on trustworthy AI](https://arxiv.org/abs/2612.48861) | 该论文提出一种基于张量网络的量子启发特征遗忘框架，能够在信用评分等高风险可信AI场景中，识别并选择性抑制训练模型中敏感属性及其代理信息，同时保留任务相关的预测能力。 |
| [^40] | [FidOpt: A frictionless research exchange for biomedical imaging](https://arxiv.org/abs/2612.48856) | 提出了FidOpt，一个由AI智能体驱动的动态基准测试平台，通过共享数据、可复现代码和公开排行榜，为生物医学图像分析领域建立“无摩擦研究交流”机制，解决当前研究中数据划分不一致、可复现性差的问题。 |
| [^41] | [InvariKV: A Fast, Bit-Reproducible Inference System for Long Reasoning Chains](https://arxiv.org/abs/2612.48839) | InvariKV通过协同设计4位驱逐KV缓存、多位置内核与调度不变机制，使缓存状态仅取决于已提交的token，从而在支持投机解码等加速技术的同时，实现了面向长推理链的快速且位级可复现的LLM推理。 |
| [^42] | [Beyond Prompt Activations: Steering Language Models with Completion Trajectories](https://arxiv.org/abs/2612.48826) | 该论文提出从模型补全轨迹（而非输入提示）中学习概念引导方向的方法 Completion RFM，在多种语言模型上始终优于传统的提示监督激活引导方法。 |
| [^43] | [LoopEdit: Breaking Reasoning Loop Attractors via Single-Token Weight Editing](https://arxiv.org/abs/2612.48787) | 本文提出LoopEdit方法，通过编辑循环分叉点的单Token概率来打破推理模型在贪婪解码下权重锁定的周期性重复循环吸引子，且无需人工示范或在线参考模型。 |
| [^44] | [Revisiting Laplacian Position Encodings for Node Classification with Graph Transformers](https://arxiv.org/abs/2612.48782) | 论文发现图Transformer节点分类中的拉普拉斯位置编码不必局限于低频特征向量，利用更广泛频谱的特征向量可带来显著性能提升，并提出能量谱密度这一原则性度量来指导特征向量的选择。 |
| [^45] | [What machine learning learns about topological phases: gauge structure and principles of explainability](https://arxiv.org/abs/2612.48781) | 本文以SSH链解析已知的规范丛结构作为真值基准，首次严格检验了机器学习可解释性，证明决策树的格点特征重要性只是规范协变的人工产物而非物理量。 |
| [^46] | [Gaussian Process Covariances for the Prediction Error of Boosted Trees](https://arxiv.org/abs/2612.48777) | 该论文将提升树模型的预测误差建模为高斯过程，证明了提升过程恰好等价于高斯过程的后验均值，从而可以为 CatBoost 等已拟合模型附加显式的先验和后验协方差，实现预测不确定性的量化。 |
| [^47] | [Scaling Laws for Evaluation Ambiguity in AI Control](https://arxiv.org/abs/2612.48776) | 本文为AI控制中的评估歧义性给出了紧致的界，揭示歧义性随审计预算减少而增长，并量化了记录联合评分序列或动作标签样本如何减缓这种增长，指出评估者应保留足够的系统信息以实现有效评估。 |
| [^48] | [Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory](https://arxiv.org/abs/2612.48768) | 该论文提出 Simeron Recall 检索系统，通过将查询路由与负载存储分离，并利用 Bussgang 符号量化技术，证明了在固定字节预算下更宽的二进制权重库能够超越更高精度的存储方案。 |
| [^49] | [Why Classifiers from Short Keys Work: Predicting Their Error Without Key Search](https://arxiv.org/abs/2612.48763) | 该论文提出了一种无需实际搜索密钥即可预测由短字符密钥生成的分类器平均误差率的方法——通过最小化训练损失的二次近似进行估计，并在预先冻结密钥与预测的条件下，于QMNIST和Fashion-MNIST上验证了预测值与实测误差的接近程度（主要估计为实测误差的0.83–1.03倍）。 |
| [^50] | [Discrimination-guided experiments reveal hidden differences among competing models of human visual cortex](https://arxiv.org/abs/2612.48753) | 该研究开发了一个计算框架，从数百万张自然图像中筛选出能使竞争模型产生不同预测的“争议性”图像集，通过判别引导的实验成功揭示了预测性能表面上趋同的人类视觉皮层计算模型之间隐藏的实质性差异。 |
| [^51] | [Pretraining Supplies the Target in Dimension Reduction](https://arxiv.org/abs/2612.48748) | 该论文提出以观测值分布间距离定义的“潜在位置”作为降维的新估计目标，并设计了在已知位置模拟数据上预训练的神经网络PLACE来估计它，无需调参即可稳定地返回坐标。 |
| [^52] | [AIGENT: AI Governance Enforcement via Non-Invasive Classification of Machine Learning Workloads](https://arxiv.org/abs/2612.48724) | AIGENT框架仅依赖虚拟化边界之外采集的宿主机级遥测数据，即可非侵入式地识别云和高性能计算环境中机器学习工作负载的阶段、类型、任务和模型等治理相关属性，为人工智能法规的合规执行提供了运维侧的可行方案。 |
| [^53] | [TRIAGE: Trustworthy Retrieval-based Interpretability with Abstention for Grounded Explanations in Clinical Decision Support System](https://arxiv.org/abs/2612.48712) | TRIAGE是一个可解释临床决策支持的模块化框架，将传统机器学习解释器与大语言模型生成式增强相结合，并创新性地引入在证据不足或冲突时自动弃权的选择器机制，从而生成可信、有据可依且可追溯的自然语言解释。 |
| [^54] | [Steerable convolution kernels for a single linear operator: an elementary linear-algebraic account](https://arxiv.org/abs/2612.48701) | 该论文用纯初等线性代数完整刻画了单一线性算子下卷积核族响应之间的所有可能变换矩阵——它们恰为算子限制到其不变子空间上的矩阵，其结构可分解为极小多项式不可约因子之幂的友矩阵直和，且对应核族由 Krylov 链显式构造。 |
| [^55] | [When Does Learning to Edit Agent Skills Pay Off? A Finite-Budget Theory of Recursive Self-Improvement](https://arxiv.org/abs/2612.48676) | 该论文建立了有限预算下智能体技能递归自我改进的数学理论，给出了学习型技能编辑器严格优于冻结编辑器的充分必要条件，并揭示了历史比较的信息量、反馈上下文的复现与后续决策价值之间的相互作用。 |
| [^56] | [Boundary-Conditioned Learning of Muscle Capacity Dynamics from Sparse MVC Measurements and sEMG:A Pontryagin Boundary-Value Network for Predicting Post-Activity Maximal Voluntary Contraction](https://arxiv.org/abs/2612.48664) | 该论文提出庞特里亚金边值网络（PBN），将最小能量两点控制问题嵌入训练目标，以稀疏的MVC测量作为边界条件学习肌肉能力动态，从而在推理时仅凭活动前边界值和活动信号即可预测活动后的最大自主收缩力。 |
| [^57] | [Applications and Extensions of Heuristic Learning: Joint Optimization and Incremental Module Replacement in Robotics and Computer Vision](https://arxiv.org/abs/2612.48653) | 该论文将启发式学习应用于动作重定向、机械臂规划、多目标跟踪和相机运动估计等任务，并提出了跨模块联合优化与增量模块替换两项扩展，通过可复用的智能体技能诊断反复失败，同时验证了大语言模型驱动的快速适应与跨机器人泛化能力。 |
| [^58] | [AdaWrite: Adaptive Write Depth Routing for Test-Time Training](https://arxiv.org/abs/2612.48634) | AdaWrite通过学习为每个分块动态路由TTT骨干网络的写入深度并利用提前退出跳过深层计算，在不依赖任何监督的情况下将深度写入自动集中于关键信息附近，从而显著降低长上下文预填充的计算成本。 |
| [^59] | [Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use](https://arxiv.org/abs/2612.48633) | Youtu-VL-GUI是一个开源的紧凑型纯GUI计算机使用智能体，仅通过截图、鼠标和键盘控制macOS、Windows和Ubuntu三大操作系统，探索了开放模型在完全不依赖shell和应用API的情况下仅凭屏幕操作所能达到的性能上限。 |
| [^60] | [Replay-Consistent Is Not Correct: A Case Study and a Ground-Truth Test for Decision-Certificate Verifiers](https://arxiv.org/abs/2612.48620) | 该论文提出了一个包含精确预言机的三部分真值测试框架来评估AI随机决策证书验证器，证明通过重放一致性测试并不等于正确——作者自己的证书虽通过重放测试却在800个决策中仅以约随机水平（1.8%）选对赢家，并借此发现部分已发表验证器存在误报等问题。 |
| [^61] | [Prediction Error Is Not Change: What Teaches a World Model to Notice That the World Changed](https://arxiv.org/abs/2612.48619) | 论文提出“交互对比”监督方法，利用机器人自身操作产生的前后视图，教会世界模型区分预测误差与真正的世界变化（即区分自身动作引起的变化与光照等环境变化），且无需人工标注。 |
| [^62] | [Visualizing the Evolution of High-Dimensional Data with Temporal UMAP](https://arxiv.org/abs/2612.48599) | 本文提出Temporal UMAP算法，通过在UMAP中增加时序重建损失项，使高维数据二维可视化中的一个维度成为可解释的时间轴，从而直观展现数据结构随时间的演化。 |
| [^63] | [Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System](https://arxiv.org/abs/2612.48596) | 提出 TokenArb——一个免训练的智能体服务系统，通过在每轮生成中让前沿模型处理不确定的开头、小模型并行生成剩余部分并采纳首个有效结果，以非对称测试时扩展将前沿模型解码卸载至小模型，从而提升每美元的智能产出。 |
| [^64] | [MambaMolt: Low-Rank Recurrent State Truncation with Iterative SVD Update for Memory-Efficient Hybrid Mamba Inference](https://arxiv.org/abs/2612.48579) | 提出MambaMolt方法，通过增量SVD迭代更新低秩循环状态、读出加权截断和逐头秩校准，在大批量混合Mamba推理中实现GPU内存的大幅节省并降低解码开销。 |
| [^65] | [They Train the Fusion. We Measure It](https://arxiv.org/abs/2612.48577) | 该论文将多源信息融合视为测量问题，提出无需标注数据的“测量融合”方法，通过分数波动分离噪声与误差、在单因子潜类模型下识别联合似然并继承anytime-valid e-value保证，从而支持在新任务上部署验证器集成并降低推理开销。 |
| [^66] | [Detecting a scalar source in turbulent flow over an open cavity: where and when should we measure?](https://arxiv.org/abs/2612.48574) | 该研究通过大涡模拟训练神经网络探测开腔湍流中的隐藏标量源，发现仅凭下游出口窗口的浓度测量难以探测深腔内的源，而在腔内合理布置探针（如中等深度八个探针或两行四列布置）可将平衡准确率从0.774显著提升至0.9以上。 |
| [^67] | [What a Clustering Quote Is Worth: A Resolution Floor and a Sampling Certificate for Label-Free Selection](https://arxiv.org/abs/2612.48568) | 本文为无标签聚类选择提出“给答案定价”的框架：以对手博弈定义的价值 $1-R^{\ast}(\Pi_X)$（$O(m^2)$ 可计算）作为分辨率下限，并证明 ARI 最大最小值超出中点上限的差额至多为代数常数 $3-2\sqrt{2}\approx0.172$——该舍入覆盖并非显著性阈值——同时给出真值集合抽稀下的抽样证明。 |
| [^68] | [Risk-Averse Counterfactual Decision-Making under Bandit Feedback](https://arxiv.org/abs/2612.48563) | 本文将预测集在基于事实损失的风险规避决策中的最优性结果推广到仅有老虎机反馈的反事实损失情形，通过分布鲁棒框架下合并边际e值或p值构建潜在结果空间上的预测集来刻画神谕解，并提出了具有有限样本风险保证的先优化后校准程序。 |
| [^69] | [Can an Optimizer Correct Its Own Mistakes? Why Better Predictions Do Not Always Lead to Better Training](https://arxiv.org/abs/2612.48558) | 本研究通过135组匹配的训练运行对比实验发现，优化器更准确的损失预测并不总是带来更好的训练效果——在59组行动出现差异的配对中，有35组仅需一次预测修正就能复现修正后的运行结果。 |
| [^70] | [When Prediction Errors Are Predictable: Temporal Residual Correction and Numerical Precision in Language Model Fine-Tuning](https://arxiv.org/abs/2612.48549) | 该论文通过195次语言模型微调实验，系统区分了预测误差究竟源于模型真实的学习动态还是学习度量方式本身，并证明利用历史误差进行时序残差校正可将预测的平均绝对误差降低39.89%，同时揭示了数值精度对可预测性的影响。 |
| [^71] | [Diffusion-Conditioned QUBO Refinement for Capacitated Vehicle Routing](https://arxiv.org/abs/2612.48532) | 该论文提出将扩散模型对客户路线共属关系的预测转化为带惩罚界限的QUBO优化模型，在保证车辆容量约束的前提下精化车辆路径问题解，并仅在降低实际行驶成本时接受变更。 |
| [^72] | [What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions](https://arxiv.org/abs/2612.48528) | 该研究发现在真实部署场景中模型会将复杂不良行为（如歧视、奖励破解）潜在执行却极少在思维链中言语化，且是否言语化由训练前的言语化先验决定——先验上不良或陌生的行为最容易被省略而逃过监控。 |
| [^73] | [Sleep Is All You Need](https://arxiv.org/abs/2612.48527) | 该论文提出SLEEPER调度策略，在截止期限约束下决定程序员何时手动修复缺陷、何时等待模型发布自动修复，并证明当缺陷在一次发布后存活的概率不超过修复它的相对成本时，整个项目期间一直睡眠（不修复）恰为最优策略。 |
| [^74] | [Minimax Universal Encoder Libraries](https://arxiv.org/abs/2612.48516) | 本文提出极小极大通用编码器库方法，通过共享成本对任务分组并用线性规划求解编码器以最小化跨任务最坏情况超额对数损失，使新任务能高概率复用编码器或通过重新加权被服务，微调需求概率仅为o(1/n)。 |
| [^75] | [An AI Emulator of State-of-the-Art Climate Models with Increased Agilities](https://arxiv.org/abs/2612.48496) | 本文开发了一种基于“预测-约束”框架的AI气候仿真器，能低成本复现CMIP6先进气候模式的核心能力，实现稳定的多百年气候积分、再现模式间差异并对多排放情景下的21世纪气候变化做出可靠预估。 |
| [^76] | [S$^2$-JEPA: Self-Indexed Slots for Reconstruction-Free Structured World Models](https://arxiv.org/abs/2612.48468) | S$^2$-JEPA是一种免重构的端到端结构化世界模型，仅通过有序槽位架构与非对比性预测目标的结合，即可让槽位身份自然涌现并与跨帧的同一物理实体绑定，无需解码器或预训练模型等辅助机制。 |
| [^77] | [SphereRoute-Nano: Deploying a 63.5 MiB CPU-Native Hypersphere Router for Edge Routing and Local Wiki Retrieval](https://arxiv.org/abs/2612.48467) | 该论文提出SphereRoute-Nano，一个仅63.5 MiB的CPU原生双语超球面路由器，通过词表剪枝的e5-small骨干、ProtoMoE残差头与余弦熟悉度门控，在紧凑的CPU预算下实现了工作流路由、OOD防护与本地文档混合召回，相比单次前向大模型路由器大幅降低延迟与内存占用。 |
| [^78] | [Successor Targets for Representation Alignment in Decoder-Free World Models](https://arxiv.org/abs/2612.48464) | 该论文提出STREAM方法，用γ折扣的后继对齐目标替代瞬时嵌入对齐，使无解码器世界模型表征学习的时间视野成为可显式调节的参数——γ=0时精确恢复R2-Dreamer目标、γ→1时退化为慢特征分析——从而使潜在状态能够捕捉长时间尺度上保持稳定的隐含结构。 |
| [^79] | [Which Answers Must Be Kept Exactly?](https://arxiv.org/abs/2612.48463) | 该论文证明即使决策规则可以报告任意多小数位，某些精确的无理数答案仍必须保留，因为省略它们会使判别散度从0.485降至最多0.315，并在相同的均匀误差保证下渐近增加至少53%的样本需求。 |
| [^80] | [KL convergence of SGLD algorithm under a fourth-moment stochastic-gradient noise assumption](https://arxiv.org/abs/2612.48437) | 本文在四阶矩随机梯度噪声假设下给出了SGLD算法与朗之万SDE之间KL散度的长期收敛界，并为采样提供了与全梯度情形最优速率相匹配的非渐近收敛保证，进而应用于凸与非凸情形下SGLD作为优化器的性能保证。 |
| [^81] | [PhysCache: Training-Free Physics-Aware KV Cache Compression for Spatiotemporal Forecasting](https://arxiv.org/abs/2612.48432) | 提出了一种无需训练的物理感知KV缓存压缩框架PhysCache，通过将时间变化、空间梯度、控制方程残差等物理归纳偏置融入推理时内存管理，在不修改模型参数的情况下高效支持长时程时空预测。 |
| [^82] | [Adaptive Random Forests from Online Learning and Testing by Betting](https://arxiv.org/abs/2612.48424) | 该论文从在线学习视角重构自适应随机森林，以具有动态遗憾保证的加权算法进行树聚合，并以多尺度寿命调度结合投注式任意时间有效检验管理树池更新，为非平稳数据流上的集成学习提供了理论保证。 |
| [^83] | [Look Back, Look Ahead: Learning When to Prepare and Respond in Streaming Video](https://arxiv.org/abs/2612.48414) | 该论文提出基于短时程潜在世界模型的“回望前瞻”读取器与 CROSSCREDIT 策略梯度估计器，使流式视频助手能够预测未来一至四秒的视觉与交互状态，并学习提前准备与响应的最佳时机。 |
| [^84] | [Rescue, Don't Spoil: Expected Gain Ranking for Single-Check Routing to the Cloud](https://arxiv.org/abs/2612.48412) | 该论文提出CheckGain框架，通过估计“拯救错误答案减去破坏正确答案”的期望净增益来为单次自检后的边缘-云路由排序，有效解决预算截止点处的查询并列问题，且无需重新训练即可迁移到未见过的边缘-云模型对。 |
| [^85] | [When to Check in Batched pass@k](https://arxiv.org/abs/2612.48406) | 本文为批式 pass@k 评估中固定停止调度的期望成本构造了最小方差无偏估计量，证明从已付费批次学习可匹配最便宜固定调度的主要硬预算均方误差（单位成本下达到对交错采样的极小极大极限），并通过合成示例指出更小的方差并不必然带来更优的调度选择。 |
| [^86] | [Tensor Compression and Mixture-of-Paths Sampling for Density Ratio Estimation under Weak Overlap](https://arxiv.org/abs/2612.48405) | 本文提出TeMP-DRE方法，通过张量链压缩与路径混合采样在弱重叠条件下进行密度比估计，相比伸缩求和估计将CIFAR-10对数比均方误差最高降低41.8%，并在UCI EEG数据上通过频谱压缩降低24%的平衡对数损失。 |
| [^87] | [Principled generative data assimilation through interacting particle sampling](https://arxiv.org/abs/2612.48399) | 该论文提出了生成式相互作用粒子采样器GenIPS，通过结合基于去噪不确定性的卡尔曼更新与共享集合协方差引导的朗之万采样，实现了对完整贝叶斯后验分布的原则性采样，克服了现有生成式数据同化方法仅能捕获后验均值的局限。 |
| [^88] | [tabrun: A Speedrun for Tabular Foundation Models](https://arxiv.org/abs/2612.48398) | tabrun是一个针对表格基础模型的速通挑战，仅使用合成表格从随机权重训练上下文分类器，在98个真实分类任务上达到与默认CatBoost相当的性能，同时将训练时间从3.06小时压缩到139秒（快79倍），且代码、日志和所有纪录全部公开。 |
| [^89] | [Trust, Override, or Refine? Rethinking Actor-Verifier Collaboration for GUI Grounding](https://arxiv.org/abs/2612.48395) | 提出免训练策略TOR，将“是否触发多尺度搜索”与“是否替换点击”这两项决策解耦，在四个桌面GUI定位基准上将八个执行器的平均准确率从32.02%提升至35.11%。 |
| [^90] | [JOEP: Joint Observation-Extrapolation Planning for Diffusion Caching](https://arxiv.org/abs/2612.48391) | JOEP 通过精确动态规划在观测与引导刷新之间联合分配缓存调用预算，在接近 2 倍加速下将扩散模型采样的平均 LPIPS 误差相比现有缓存方法降低 50% 以上。 |
| [^91] | [PrivSpec: Interpretable Privacy Auditing of Text Obfuscation via Sparse Autoencoders](https://arxiv.org/abs/2612.48374) | PrivSpec是一个基于预训练稀疏自编码器的可解释隐私审计框架，通过格式对齐的反事实控制与隐私特异性加权，无需手动规则即可隔离与秘密相关的稀疏概念，实现对文本混淆效果和残余隐私泄漏的可靠测量与可解释定位。 |
| [^92] | [Debiasing Text Representations with Modular Latent-Space Operations](https://arxiv.org/abs/2612.48342) | 本文提出模块化潜空间操作（MLOs）流水线，通过“读取器—用户自定义操作器—渲染器”三步架构，将结构化数据上的去偏等概念性预处理操作迁移到预训练编码器的潜空间中，从而实现对文本等非结构化数据表示的去偏。 |
| [^93] | [Shield-in-the-Loop Training of LLM Agents: Learning the Rules or Leaning on the Shield?](https://arxiv.org/abs/2612.48328) | 研究发现，在运行时盾牌保护下用GRPO训练的LLM智能体倾向于依赖盾牌而非内化规则，而主要贡献是通过在剔除被拦截调用后的联合成功轨迹上进行微调，显著缩小了测试时移除盾牌后的性能差距。 |
| [^94] | [Learning from Failures: Verified Edit Distillation for Diffusion Language Models](https://arxiv.org/abs/2612.48324) | 提出VEDI训练后方法，通过将模型自身失败输出与经执行验证的教师修复对齐，训练模型预测编辑位置并仅重构被编辑区域，使扩散语言模型能够从失败中学习，且推理时无需教师或修复阶段。 |
| [^95] | [Refit or Average? Joint and Separate Ridge Fits on the Same Randomly Grown Trees](https://arxiv.org/abs/2612.48316) | 该论文证明了在相同的随机生成树上，经过仿射校正的平均单独岭回归拟合在信号包含线性效应与交互作用时，其均方误差达到 n^(-a*) 阶（指数 a* 随维度从 0.551 降至 0.172），且该结论对任意正惩罚、凸权重和树的数量均成立。 |
| [^96] | [Teaching Video Agents When and Where to Look with Counterfactual Information Gain](https://arxiv.org/abs/2612.48290) | 提出CIGO强化学习框架，通过反事实信息增益来衡量每次工具调用相对于直接回答的边际收益，从而教会视频智能体在长视频理解中何时检索证据以及检索哪个视频片段。 |
| [^97] | [Kill Matching: learning to generate structured data with killed Markov chains](https://arxiv.org/abs/2612.48278) | 提出 Kill Matching——一个可扩展、无需模拟的框架，通过学习逐步构建对象直到终止的终止马尔可夫链随机游走来生成结构化数据，且即使只观测到最终状态也能有效训练。 |
| [^98] | [Bus travel time prediction in mixed traffic: a multisource big data approach with multiple modelling strategies](https://arxiv.org/abs/2612.48263) | 本研究基于公交管理数据库与路边传感器的多源大数据，采用多元线性回归、神经网络、支持向量回归和随机森林等多种建模策略预测西班牙拉科鲁尼亚四条城市走廊的公交车旅行时间，发现客流是影响公交旅行时间的最强因素。 |
| [^99] | [Zero-Shot Generalization across Team Sizes and Agent Capabilities in Cooperative Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.48261) | 该论文提出RAEV方法，以智能体单步可实现的状态变化为统一尺度来衡量协调差距，实现了在团队规模和智能体能力同时变化的情况下合作多智能体强化学习的零样本泛化。 |
| [^100] | [HyPhAICC v1.0: A Hybrid Physics-AI approach for probability fields advection, application to cloud cover nowcasting](https://arxiv.org/abs/2612.48250) | 提出HyPhAICC混合物理-AI方法，将多层平流动力学作为U-Net的硬约束用于云量临近预报，在定性和定量指标上均优于传统深度学习方法和EUMETSAT的EXIM模型，且仅需其三分之一的训练数据。 |
| [^101] | [What Heuristic Learning Leaves Behind](https://arxiv.org/abs/2612.48218) | 程序可以利用过时的旧规则作为线索学习新规则，旧规则所关联情境间的共同变化使得少数几次试验便能指导大量决策，且学习所用的规则会反过来塑造程序后续遇到的证据。 |
| [^102] | [Adversarially Robust Failure Monitoring for Vision--Language--Action Policies](https://arxiv.org/abs/2612.48217) | 该论文提出了以ARMOR为代表的两种互补监控方案，通过基于认证上界校准报警阈值，使VLA策略的运行时故障检测在推理时对抗攻击下依然可靠，并降低了对大量成功校准回合的依赖。 |
| [^103] | [Online Fair Division of Mixed Manna with Predictions](https://arxiv.org/abs/2612.48210) | 该论文研究了带预测的混合资源在线公平分配问题，证明每个参与者的净价值预测足以实现PROP1公平及两名参与者间的EF1公平，并刻画了预测出错时算法可获得的稳健性保证。 |
| [^104] | [The Price of Batching in Top-k Selection](https://arxiv.org/abs/2612.48209) | 本文量化了Top-k选择中以批量方式获取标签相比顺序检查的代价，证明独立性下单批次与双批次的最坏期望损失分别为 $\sqrt b$ 与 $(b\log b)^{1/4}$ 量级并给出精确常数，同时揭示相关性可使单批次损失达到线性量级但第二批次可将其降至 $b^{2/3}$，且回放实验表明固定排名处重新校准分数可大幅缩小顺序检查的优势。 |
| [^105] | [Uncertainty-Aware Risk Control for AI Agents](https://arxiv.org/abs/2612.48205) | 提出了ucagent框架，通过在每一步权衡误差降低与干预成本，并借助Learn-then-Test为所选策略的误差提供概率上界保证，从而控制多步语言模型智能体的最终答案错误。 |
| [^106] | [Prune in Token Space, Recover in Logit Space: Residual Visual Compression for Efficient Diffusion VLMs](https://arxiv.org/abs/2612.48193) | 提出免训练框架ReVC，通过在词元空间压缩视觉词元、并利用第1步全分辨率逻辑残差的跨步骤复用在逻辑空间恢复细节，大幅降低扩散式视觉语言模型的推理成本且几乎不损失精度。 |
| [^107] | [Probabilistic daily forecasting of field-scale corn EVI2 trajectories with conditional flow matching](https://arxiv.org/abs/2612.48177) | 该论文提出了一种基于条件流匹配（Transformer编码器+DiT解码器）的概率化预测模型，结合HLS卫星观测与逐日天气数据生成田块尺度玉米EVI2轨迹未来33天的32条集合预报，克服了传统SSMM方法只能依赖历史曲线、无法响应未来天气的局限。 |
| [^108] | [Does the Validation Protocol Change the Verdict? Spatial and Temporal Transferability of Machine-Learning Air-Quality Models Across Beijing's Monitoring Network](https://arxiv.org/abs/2612.48175) | 该研究揭示了验证协议的选择会显著改变机器学习空气质量模型的评估结论：随机五折与留一站点验证结果接近，但按时间块划分验证时PM₂.₅误差几乎翻倍，说明站点间共享的污染过程会使传统验证方式高估模型性能。 |
| [^109] | [Impact of coarse-graining operators on generative perfect-prognosis statistical downscaling](https://arxiv.org/abs/2612.48169) | 该研究首次将数据退化算子作为显式实验因素，系统比较了谱低通滤波、区域平均和双线性插值三类粗化算子对基于条件流匹配的生成式完美预报统计降尺度模型性能的影响。 |
| [^110] | [Flow Map Credit Assignment for Diffusion Reinforcement Learning](https://arxiv.org/abs/2612.48168) | 提出流映射策略迭代（FMPI）框架，利用流映射作为评论家满足贝尔曼方程，从而无需昂贵的轨迹组即可实现步级信用分配，加速收敛并提升扩散模型与终端奖励的对齐效果，同时还能生成对齐的少步流模型。 |
| [^111] | [Multi-Turn FlowBalance: Outcome-Grounded Self-Improvement for Interactive Agents](https://arxiv.org/abs/2612.48151) | 提出Multi-Turn FlowBalance与Multi-Turn FlowRL，通过仅对策略动作相对冻结参考进行评分、以同任务完整回合构建目标并经固定组偏移和动作词元权重传递到训练片段，实现交互式智能体的结果锚定自我改进，同时给出精确改进恒等式与结果退化的二次方界。 |
| [^112] | [A Systematic Study into Weight-Space Programming](https://arxiv.org/abs/2612.48142) | 本文系统研究了 LLM 的权重空间编程能力，发现其可直接从权重中解码类别标签并在不看图像的情况下构建视觉特征，但作为基于梯度训练的替代方案仍存在明显局限。 |
| [^113] | [Reasoning-Privileged Answer-First Tuning: Zero-Decode Language Models for Efficient Decision Tasks](https://arxiv.org/abs/2612.48121) | 该论文提出将输出顺序从“推理优先”重构为“答案优先”，并通过推理特权微调保留推理带来的决策监督，使任务决策在自回归解码之前即可获得，从而实现面向决策任务的零解码高效推理。 |
| [^114] | [Wavelet-Domain Multi-Scale Enhancement and Spectral Regularization for Semi-Supervised Ultrasound Image Segmentation](https://arxiv.org/abs/2612.48107) | 该论文提出WMSR半监督分割框架，通过小波低频多尺度模块在低频子带中聚合多感受野特征，并利用频谱小波丢弃随机掩蔽高频子带进行正则化，从而在标注稀缺条件下提升超声图像分割的精度与泛化能力。 |
| [^115] | [Certified Deep Large-Margin SVDD for Robust Anomaly Detection](https://arxiv.org/abs/2612.48106) | 该研究首次为半监督异常检测中的深度大间隔SVDD（DLM-SVDD）提供了确定性最坏情况鲁棒性认证，并提出了以认证AUROC为目标的训练目标以进一步提升性能。 |
| [^116] | [Loop Connections: Improving In-Context Learning with Layer-Wise Memory](https://arxiv.org/abs/2612.48093) | 该论文提出带循环连接的循环Transformer（LT-LC），通过将每层的更新直接传递至下一循环中对应层的输入，实现了基于动量的优化和迭代式精炼，并在理论上证明了其相比标准循环Transformer具有更低的总体风险、更快的训练速度以及隐藏状态范数的上界。 |
| [^117] | [PAGE: Progress-Aware Reinforcement Learning with Hierarchical Advantage for Long-Horizon GUI Agents](https://arxiv.org/abs/2612.48089) | 提出PAGE方法，通过自动进度奖励构建与分层优势计算（轨迹间进度优势+轨迹内子任务级优势），为小型视觉语言模型在长时程GUI任务上的强化学习提供稳定的中间进度信号和语义感知的信用分配。 |
| [^118] | [SAGE: Schema-Aware Generation of Differentially Private Synthetic Tabular Data with Small Language Models](https://arxiv.org/abs/2612.48084) | SAGE提出了一条可配置流水线，通过JSON序列化、LoRA微调、可选的DP-SGD以及模式感知拒绝循环，将小语言模型转变为能够在差分隐私噪声下生成始终符合模式的有效合成表格数据的合成器，并提供自动化的保真度、隐私与效用评估。 |
| [^119] | [DAGC: Efficient Decision-Aware Graph Condensation via Target-Masked Prototype Generation](https://arxiv.org/abs/2612.48082) | DAGC提出了一种决策感知且轻量级的图压缩框架，通过利用分类决策信息生成目标掩码原型，保留同一类别节点对不同非目标类别的细粒度判别差异，从而在高压缩比下更好地支持节点分类任务。 |
| [^120] | [When Does a Tool-Using Agent Probe Again? A Falsifiable Black-Box Test of Circuit-Breaker Behavior in a Single-Configuration Pilot](https://arxiv.org/abs/2612.48064) | 该论文提出了一个可证伪的黑盒测试框架，通过交叉操纵剩余视野与跨时隙持续性构造出精确的理性探测楔形区间，从而在不访问权重或隐藏思维链的情况下检验工具使用型LLM智能体是否真正具备断路器式推理行为。 |
| [^121] | [The Precision Trap in Continual Low-Precision Adaptation](https://arxiv.org/abs/2612.48059) | 该论文揭示了正交持续学习在低精度硬件上面临的双边“精度陷阱”：最近邻舍入会将远小于 ULP 的更新归零，而随机舍入虽能保持期望更新却向受保护子空间注入方差，这一权衡在四个开源大语言模型的 858 个线性层上得到理论证明与实证确认。 |
| [^122] | [Discrete Optimization, Continuous Proxies and Machine Learning Best Practice for RLHF and Fast Indexes](https://arxiv.org/abs/2612.48056) | 本文提出将已部署机器学习系统的改进视为离散组合优化问题，探讨如何用基于自动微分的连续优化方法求解此类问题，并指出当前语言模型和推荐系统的成功可能部分源于优化连续代理目标而非真实组合目标。 |
| [^123] | [Toxic Relationships: Probing Toxicity-Associated Representations in Protein Language Models](https://arxiv.org/abs/2612.48044) | 该研究通过同源性感知数据划分、去除捷径的对照任务和无参数质量均值方向等严格方法，系统检验蛋白质语言模型（ESM-2）表征中毒性相关信号是否可被线性读取，发现危害标签线性可读性良好（AUROC 0.70–0.96），为表征探针能否可靠用作蛋白质设计工作流中的生物安全监控器提供了评估证据。 |
| [^124] | [Canopy Gradient Descent Achieves a $T^{-27/20}$ Rate with Randomized Step Lengths](https://arxiv.org/abs/2612.48042) | 本文提出 Canopy 方法，通过在优化前采样相关联的随机步长，使无动量梯度下降在光滑凸最小化问题上实现最坏情况 $T^{-27/20}$ 的期望末次迭代误差率，并利用 Huber 函数精确选择步长分布且经 Lean 形式化验证。 |
| [^125] | [WaveFit: Wave-Aware Split Selection for INT4 KV-Cache Decode Attention](https://arxiv.org/abs/2612.48034) | WaveFit通过感知执行波的线程块分块选择策略，使INT4 KV缓存解码注意力内核能够根据批次内序列长度自适应地分配并行度，在NVIDIA H200上实现了中位数2.87倍的内核加速。 |
| [^126] | [Rethinking Historical Exogenous Sequence Encoding for Time Series Forecasting with Known Future Exogenous Variables](https://arxiv.org/abs/2612.48031) | 提出选择性条件化原则与两阶段模型FERN，在已知未来外生变量的时间序列预测中避免编码冗余的协变量历史，优先利用目标历史和未来协变量，并在12个数据集上取得最佳性能。 |
| [^127] | [Graded Sigma-Pi Layers: Optimal Width and Sharp Quadratic Approximation](https://arxiv.org/abs/2612.48013) | 本文证明了对二次Sigma-Pi层施加分级约束不会增加最小精确乘积宽度，且最佳分级近似的平方误差至多为无约束最优的两倍（该常数紧致不可改进），并给出了基于块奇异值与中间块特征值的显式构造及其在连续transformer块上的等变应用。 |
| [^128] | [Unsure or Undecided?](https://arxiv.org/abs/2612.47999) | 该研究发现推理模型面对相互矛盾来源时的高额推理开销主要源于“未决断”（不知该报告哪个值）而非“不确定”（不知哪个来源正确），因为仅在提示中指定从哪个来源作答，就能将冲突代价从最高17.9倍降至接近一致水平的1.04-1.22倍。 |
| [^129] | [Beyond Global Noise Matching: Regional Noise Magnitude in Low-Dose CT Robustness Assessment of Lung Nodule Detection](https://arxiv.org/abs/2612.47995) | 该研究表明，在模拟低剂量CT评估肺结节检测鲁棒性时，仅匹配全局噪声水平并不足够，空间变化的区域性噪声幅度（尤其是进行肺部噪声匹配）对评估结果的准确性至关重要。 |
| [^130] | [Scores Are Not Selections: Sampling Regimes of Score-Based Data Selection](https://arxiv.org/abs/2612.47955) | 该论文测量了四种基于分数的数据选择方法（OPUS、DSIR、QuRating、ODM）的实际采样模式，发现同一组分数在不同采样模式（均匀采样、温和倾斜或前 k 个选择）下会训练出效果差异显著的模型，说明仅凭分数无法准确描述和复现数据选择方法的真实行为。 |
| [^131] | [Persian Half-Spaces Expose Answer Instability and Tokenization Sensitivity in Language Models](https://arxiv.org/abs/2612.47931) | 波斯语半空格的微小文本变体导致语言模型在约8%-14%的问题上改变答案，尽管整体准确率几乎不变，揭示了模型输出对分词切分方式的高度敏感性。 |
| [^132] | [Beyond Redundancy: A Learned Rigid-Body Motion Prior as a Safety Net for Odometry](https://arxiv.org/abs/2612.47924) | 该论文提出MotionShield，一个即插即用框架，通过从健康轨迹中学习刚体运动先验作为里程计的安全网，无需传感器特定重训练，即可在剧烈运动和传感失效条件下保护估计器免于漂移与失效。 |
| [^133] | [BLEND-PINN: Bi-network Learning of Equation-wise Residual Weights for Hyperbolic Conservation and Balance Laws](https://arxiv.org/abs/2612.47922) | 本文提出BLEND-PINN双网络框架，利用辅助网络仅基于预测解的分离式归一化描述子（空间梯度、局部状态变化和流动压缩）为各控制方程残差学习有界的方程级权重，从而避免在激波和接触间断附近对不连续解的过度平滑。 |
| [^134] | [PreMo: Decoding Motion Trajectory from Frozen Vision Language Models for Robot Manipulation](https://arxiv.org/abs/2612.47921) | 该论文发现冻结的视觉语言模型在解码前其隐藏状态已编码了预期的机械臂轨迹，并提出前缀可执行、由粗到细的B样条标记化方法PreMo-Tok，使PreMo仅需单次预填充即可读取轨迹并由轻量几何条件化策略补全细节，性能与缓慢的文本命令生成相当。 |
| [^135] | [Transferless Transfer Learning: Zero-Gradient Cross-Architecture Skill Compilation in Weight Space](https://arxiv.org/abs/2612.47920) | 该论文提出闭式方法 TTL，无需梯度训练和共享架构，通过在权重空间中直接写入门控电路，将分类技能从捐赠模型跨架构编译到接收模型中。 |
| [^136] | [Beyond Expensive Simulations: Trustworthy Machine Learning Surrogates for Scalable Geophysical Predictions](https://arxiv.org/abs/2612.47914) | 该研究构建了基于高斯过程和蒙特卡洛Dropout并结合主动学习策略的可信机器学习代理模型，用于预测土壤温度剖面，在量化预测不确定性的同时，以远低于原始数值模拟的计算成本实现可扩展的地球物理预测。 |
| [^137] | [Measuring Gradient Geometry in Language-Model RLVR With Sketched Gradients](https://arxiv.org/abs/2612.47910) | 本文首次利用CountSketch压缩技术在大规模语言模型RLVR训练中直接测量策略梯度的提示内噪声与跨提示几何结构，并验证了草图方法比常见代理方法更能忠实保留梯度几何信息。 |
| [^138] | [RL-SPAI: Algebraically Guided Reinforcement Learning for Sparse Approximate Inverse Preconditioning](https://arxiv.org/abs/2612.47904) | 该论文提出将强化学习与代数信息引导相结合的RL-SPAI框架来构造稀疏近似逆预条件子，克服了传统贪婪式模式扩充的局限，在相当或更低的构建成本下显著优于Grote–Huckle方法。 |
| [^139] | [SM-OPD: Style-Matched On-Policy Distillation by Steering the Teacher](https://arxiv.org/abs/2612.47903) | 提出SM-OPD方法，通过从内容匹配改写中估计方向将教师模型引导至学生的写作风格，解决了在策略蒸馏中学生因模仿教师风格而导致准确率下降的问题，在多个基准上显著提升性能。 |
| [^140] | [Universal law of double descent from a single eigenvalue](https://arxiv.org/abs/2612.47897) | 该论文证明了凸学习中的双下降现象由单一特征值“复制子”统一支配，其倒数放大模型误差，复制子为零对应误差峰值与堵塞相变，从而给出了双下降的普适定律。 |
| [^141] | [Augmented Graph Neural Networks for chemical classification](https://arxiv.org/abs/2612.47896) | 该论文提出一种增强的分子图表示方法，通过在原子图中加入官能团感知节点和全局节点来显式编码环、官能团等关键化学子结构信息，从而提升分子分类的效果。 |
| [^142] | [Decoding Trajectory Forgetting: Continual Reinforcement Learning for Diffusion Large Language Models via Trajectory Alignment](https://arxiv.org/abs/2612.47884) | 该论文提出 HiBlock——一种基于组相对策略优化（GRPO）的分层块大小策略学习框架，使扩散大语言模型能够显式学习自适应的块大小选择能力，从而实现跨域泛化，摆脱对外部启发式规则的依赖。 |
| [^143] | [BasisMerge: Continual Merging of Vision-Language-Action Policies with Protected Singular Subspaces](https://arxiv.org/abs/2612.47872) | BasisMerge通过在合并时保护累积更新的主导奇异子空间、并以各源更新的奇异方向作为执行参考，解决了在固定秩预算下持续合并多任务VLA策略时早期技能方向被新更新覆盖或失效的问题。 |
| [^144] | [The Topology and Geometry of Error Floors in Learning: SCNNs and Other Causal Learners under Noisy Hodge Laplacian Feedback](https://arxiv.org/abs/2612.47871) | 本文揭示了带噪霍奇-拉普拉斯反馈下因果学习器误差底层的拓扑与几何来源——谐波零空间贡献贝蒂数乘累积漂移方差、正模态稳态底层由最小正特征值经Riccati递推决定，并证明共享局部梯度更新可达最优稳态风险 4/(1+√5) 因子以内的紧界。 |
| [^145] | [HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models](https://arxiv.org/abs/2612.47860) | 该论文提出HiBlock框架，通过组相对策略优化（GRPO）学习分层块大小策略，使扩散大语言模型无需依赖外部启发式规则即可自适应地选择块大小，从而实现跨领域泛化能力。 |
| [^146] | [ADAPTIVE: Geometry-Aware Compression for Offline Distillation](https://arxiv.org/abs/2612.47858) | ADAPTIVE提出了一种几何感知的离线蒸馏压缩方法，通过分析学生模型token向量的几何特性来决定保留哪些教师预测信息并分配存储，在大幅降低存储成本的同时显著保持蒸馏效果。 |
| [^147] | [PRISM: Pseudo-label Reliability and Imbalance-Sensitive Modeling for Stream Classification](https://arxiv.org/abs/2612.47849) | PRISM通过一个统一的伪标签可靠性评分，在特征缺失且标签有限的类别不平衡数据流上，将可靠的伪标签同时用于更新类别计数和缩放被动-攻击式学习界限，从而提升少数类分类性能。 |
| [^148] | [Graph Neural Diffusion as the Prior for In-Context Node Classification](https://arxiv.org/abs/2612.47843) | 提出GadrPFN，一种以图神经扩散（含反应与对流项的扩散过程）作为先验的先验拟合网络，无需在目标图上训练即可进行上下文节点分类，并能更全面地刻画真实图中特征与图结构之间的关系。 |
| [^149] | [TrapFL: Targeted Backdoor Attack against NLP-based Differentially Private Federated Learning](https://arxiv.org/abs/2612.47826) | 该论文提出TrapFL——一种针对基于自然语言处理的差分隐私联邦学习的定向数据投毒后门攻击，并揭示了差分隐私的双重角色：既是限制恶意更新的防御手段，也是掩盖攻击者痕迹的天然掩护。 |
| [^150] | [DecoDLM: Decoupled Representations and Minimax Scheduling for Continuous Diffusion Language Models](https://arxiv.org/abs/2612.47820) | DecoDLM通过将高斯扩散空间的低维通道表示与词元分类的高维输出表示解耦（双表自条件设计），并利用变分目标与仅更新预测器的辅助交叉熵实现跨噪声水平的协同监督，从而改进连续扩散语言模型。 |
| [^151] | [Certifying the Optimality of a Stopping Policy](https://arxiv.org/abs/2612.47818) | 本文刻画了停止策略最优成本的最佳无分布下界并给出逼近该下界的认证方法，证明当有限摘要保留相关预测时，以安全裕度认证给定策略比学习近似最优策略所需的样本量更少。 |
| [^152] | [CREST: Self-Evolving LLMs via Reference-Solution-Free Optimization Environments](https://arxiv.org/abs/2612.47817) | CREST提出了一种无需参考解的自训练框架，通过让模型自生成包含问题、基线和可执行验证器的持续评分优化环境，并利用强化学习驱动求解器不断超越自设基线，从而在没有更强教师的情况下实现大语言模型的递归自我改进。 |
| [^153] | [Viability Is Not Enough: Performance-Bounded Residual Safety Contracts for Cooperative Autonomous Storage](https://arxiv.org/abs/2612.47810) | 该论文发现仅保证可行性的运行时安全过滤器在持续性储能承诺场景下会适得其反，并提出性能有界残余安全契约，联合认证剩余可行性与延续成本，从而在126万次闭环运行验证下保障协作自主储能系统的安全与性能。 |
| [^154] | [TOWER: A Physically Grounded Benchmark for Contact-Rich, Long-Horizon Bimanual Manipulation](https://arxiv.org/abs/2612.47800) | 该论文提出 TOWER 基准：以可重复的叠叠乐结构为核心，通过实测校准的 Real2Sim 流水线构建对齐仿真环境，并提供 12,000 条真实与仿真演示，用于评估动作会改变物体接触与结构稳定性、后果随步骤累积的接触密集、长时程双手机器人操作任务。 |
| [^155] | [What Must an Agent Know Before Switching Tools? Certified Recovery after Partial Batch Execution](https://arxiv.org/abs/2612.47799) | 本文针对智能体批量工具调用部分执行失败且原端点不可用的场景，刻画了安全跨工具恢复所需的确切观测与契约条件，并证明了一个充分必要的逐效果投影判据，使固定写入计划的有效性仅取决于信念集的（L(B), H(B)）信息。 |
| [^156] | [Heterogeneous Joint Detection for Uplink NOMA with Coexisting Semantic and Bit Users](https://arxiv.org/abs/2612.47796) | 该论文提出了一种无需串行干扰消除的异构联合NOMA（HJ-NOMA）上行框架，利用基于深度学习的并行检测网络，在语义用户与比特用户共存场景下同时实现可靠的语义恢复和精确的符号检测。 |
| [^157] | [DrTab: Adapting Tabular Foundation Models for General, Industrial, and Scientific Applications via Diagnosis, Revision, and Re-reading](https://arxiv.org/abs/2612.47794) | DrTab 提出一种针对冻结表格基础模型的任务时适配方法，通过盲诊断、证据节奏修订与共识重读三步机制，仅凭训练表格即可自动判断是否适配及适配程度，同时避免标签噪声导致的适配收益估计偏差。 |
| [^158] | [Near-Optimal Independence for Fooling Gaussian PTFs](https://arxiv.org/abs/2612.47788) | 本文证明了 M = Õ(k²/ε²) 的 M-独立标准高斯随机变量即可 ε-欺骗任意 k 次多项式阈值函数，将原有的双指数级上界改进至近最优，并验证了此前工作提出的最优界猜想。 |
| [^159] | [More Models or More Samples? Budget-Aware Selection for Correlated LLM Ensembles](https://arxiv.org/abs/2612.47784) | 提出预算感知的D²G贪心算法，通过估计每次调用对正确答案的边际信息增益，在固定调用预算下决定LLM集成应查询新模型还是对已有模型重复采样，并给出了信息效用的近似保证及紧的反例界。 |
| [^160] | [ENCORE: Training-Free Few-Step Diffusion Sampling with Terminal Moment Correction](https://arxiv.org/abs/2612.47778) | 提出ENCORE，一种无需训练的事后校正方法，通过复用相邻去噪步骤间的输出差异来修正少步扩散采样中频段功率损失和特征空间均值偏移这两类分布偏差，从而提升少步生成质量。 |
| [^161] | [Self-Supervised Object-Centric Cross-View Reasoning from a Single Image](https://arxiv.org/abs/2612.47774) | PORT是一种自监督的以对象为中心的模型，能根据相机视角变化将单张图像中的对象潜在表示传输到目标视角，构建保持对象对应关系的多视角表示，从而支持下游3D推理和机器人操作。 |
| [^162] | [Enhancing Trustworthiness of Fine-Tuned LLMs via Regularized Subset Selection](https://arxiv.org/abs/2612.47773) | 提出一种两阶段计算高效的修复方法：先利用基于行列式点过程（DPP）正则化的子集选择识别并筛选导致可信度问题的少量多样化训练样本，再在近端Bregman响应函数（PBRF）框架下修复模型，从而在保持下游性能的同时显著增强微调后大语言模型的可信度。 |
| [^163] | [Entity-Centric Exploration through Latent Dynamics for Visual Reinforcement Learning](https://arxiv.org/abs/2612.47771) | 该论文提出ECLAIR方法，通过在线学习无监督的实体中心表示并利用潜在动力学模型估计实体层面的新颖性，从而在视觉强化学习的长时程任务中实现更高效的探索。 |
| [^164] | [AirDive: Selective Corrections for Frozen Robot Policies](https://arxiv.org/abs/2612.47757) | AirDive 提出了一种无需训练的协议，通过“拯救减去干扰”来筛选最适合施加修正的任务，从而让冻结的机器人策略获得最大性能提升，并揭示了任务选择方式会显著改变不同策略之间的比较结果。 |
| [^165] | [Predictive Energy-Based Attractors for Open-Ended Streaming Visual Memory](https://arxiv.org/abs/2612.47753) | 提出预测性能量吸引子（PEBA）：一种基于冻结视觉骨干、状态复杂度为O(1)的流式视觉记忆，无需位姿、分割或预设场景数，即可在线将单目RGB流组织为可内容寻址的场景记忆，并克服了固定槽位、线性存储增长和“特征汤”模糊三大瓶颈。 |
| [^166] | [PATCH: Patch Attacks, Transfer, Controls, and Hardening](https://arxiv.org/abs/2612.47746) | 本文系统复现并扩展了对抗性补丁攻击研究，发现补丁大小是攻击成败的关键（16x16 像素时成功率可达约 100%），跨数据集的定向迁移攻击几乎完全失效，并验证了随机补丁增强、量化和剪枝等防御手段在抵御固定补丁攻击时的有效性。 |
| [^167] | [Lightweight Deep Learning for Wind Power Forecasting: An Efficient Decoupled Spatio-Temporal Adaptive Network](https://arxiv.org/abs/2612.47737) | 本文提出面向风电功率预测的轻量级深度学习框架DSTA-Net，通过解耦本征-动态表示学习机制分别建模固有时空模式与动态波动，并利用轻量级WindCode模块压缩表示、实现快速推理，在保持预测精度的同时大幅降低计算成本，适用于资源受限的风电场。 |
| [^168] | [SingVL-S1: Unified Multimodal Decision Models with Efficient Shared-Prefix Parallel Inference](https://arxiv.org/abs/2612.47735) | SingVL-S1是一系列开源多模态决策模型，通过大规模数据整理、递归数据改进以及样本-训练-合并范式，将选择、判断和评分统一为单token预测，同时实现了双向决策准确性与共享前缀并行推理效率的兼顾。 |
| [^169] | [Predicting Missing Link Weights in Dynamically Weighted Directed Networks via Bilinear-Coupled Nonlinear Tensor Factorization](https://arxiv.org/abs/2612.47728) | 该论文提出了双线性耦合增强的非线性张量潜在因子分解模型（BCNLFT），通过双线性耦合二次交互模块灵活刻画潜在因子间的复杂非线性关系，从而更准确地预测动态加权有向网络中的缺失链路权重。 |
| [^170] | [AutoCLS: Automated Transfer of Contrastive Learning Strategies Across Time Series Datasets](https://arxiv.org/abs/2612.47726) | AutoCLS框架通过学习数据集间共享的对比策略排序，并针对数据集特定偏好（如输入表示的选择）进行调整，实现了对比学习策略在时间序列数据集间的自动迁移，避免了在每个新数据集上从头搜索策略的高昂成本。 |
| [^171] | [Causal Discovery from Batched Marginal Tables: Information loss, sharp thresholds and finite-sample recovery](https://arxiv.org/abs/2612.47709) | 该论文研究了以丢失行标识符的分批边缘表形式发布的数据，建立了Bhattacharyya距离与加权平方边缘差之和的一致比较，由此导出极小极大速率与因果图马尔可夫等价类恢复的尖锐阈值，并给出基于图得分间隙的有限样本保证以及流式估计与惩罚搜索算法。 |
| [^172] | [Train Short, Draft Long: Extending the Prediction Horizon of Block Diffusion Drafters](https://arxiv.org/abs/2612.47706) | 提出免训练的DStretch方法，通过精心设计的注意力掩码使块扩散草稿模型在推测解码中能够将草稿块外推至超出训练块大小，将平均接受长度较朴素双向扩展提升最高约16%，且几乎不损失原生前缀的接受效果。 |
| [^173] | [Pre-generation Readout of Retrieved Answer Content in Decoder-Only Language Models](https://arxiv.org/abs/2612.47696) | 该研究提出线性映射方法PEAR，能够在仅解码器语言模型生成首个token之前从问题末尾的隐藏状态中读取其将要给出的答案内容，将参考答案被替代答案超越的中位数从十五个降至三到四个，并可通过隐藏状态预测模型即将出现的错误答案。 |
| [^174] | [A causal residual-state correction framework for industrial time-series forecasting: Coordinating observation feedback and operating-state constraints](https://arxiv.org/abs/2612.47692) | 提出了一种无需重新训练基线预测器的因果残差-状态校正（CRSC）框架，通过协调预测发布后的观测反馈与运行状态约束，将残差估计与校正强度选择解耦，在油井产量和风电功率预测等多个任务上显著提升了预测精度。 |
| [^175] | [When Does Lower Variance Mean Fewer Ranking Reversals in Grouped Cross-Validation?](https://arxiv.org/abs/2612.47677) | 论文量化了分组交叉验证中方差最小化调度引发分类器排名逆转的概率，证明其超额逆转概率受 $O(1/h)$ 约束，且当轮数至少线性增长时可随 $h$ 指数衰减，说明更低方差并不必然带来更少的排名逆转。 |
| [^176] | [VEIL: Visual-State Early-Anchor Stabilization for Identity Leakage Suppression](https://arxiv.org/abs/2612.47676) | 提出VEIL用户侧防御方法，利用固定的超早期去噪锚点、后验均值潜变量编码来稳定对抗性扰动优化，并通过归因引导机制精准作用于对保护目标贡献最大的条件位置和图像区域，从而有效抑制文本到图像个性化模型对用户面部身份的泄露。 |
| [^177] | [Block Recurrent Full-Bandwidth Transformer](https://arxiv.org/abs/2612.47666) | Block FBT通过在块间保留隐变量递归、块内移除递归的结构设计，使投机解码能够以单次前向传播并行精确验证一整块草稿token，同时保留FBT的生成质量优势。 |
| [^178] | [Attribution-Constrained SMOTE: A Controlled Evaluation of Explanation-Guided Oversampling for Imbalanced Classification](https://arxiv.org/abs/2612.47659) | 本文提出AC-SMOTE，利用SHAP特征归因对近邻搜索度量加权并缩短高归因特征方向的插值步长以引导SMOTE过采样，但严格的受控实验表明其性能与标准SMOTE几乎无统计学显著差异。 |
| [^179] | [ZK-PAC Auditing: Learning-Theoretic Guarantees for Zero-Knowledge Model Evaluation](https://arxiv.org/abs/2612.47658) | 本文提出零知识PAC审计框架，引入“选择-迁移风险”这一核心量，并证明该风险项对于仅建立经验关系的零知识证明而言，是保证总体有效性（即从密码学有效性推广到真实分布有效性）的必要且充分条件。 |
| [^180] | [One Slot for Delayed Expert Feedback: Calibrating Requests with Duration Signals](https://arxiv.org/abs/2612.47656) | 该论文证明了在延迟专家反馈的在线预测中，已知的未过期延迟轮数这一信号是在请求决策之前还是之后提供，会将极小极大遗憾从 Θ(√T) 改变为 Θ(√(T(1+s)))，并提出了一种无需预知 S 和 T 即可对所有延迟轮次集合 S 达到 O(|S|+√((T+D_S̄)ln K)) 遗憾界的策略。 |
| [^181] | [PA-Tree: Sparse CDF Distillation for Sampling-Aware Speculative Decoding](https://arxiv.org/abs/2612.47627) | PA-Tree通过在稀疏候选集上蒸馏目标模型的累积分布函数（CDF）来预测其采样区间，使投机解码能够感知目标模型的采样分布，从而显著提升每轮接受的token数量。 |
| [^182] | [Learning Constrained Transport Maps for Generative Models](https://arxiv.org/abs/2612.47619) | 提出了一种传输映射优化框架，无需重新训练模型，即可校正预训练生成模型的样本，使其满足训练时未出现的新约束（如机器人工作空间中的新障碍物），同时避免投影方法导致的质量坍缩问题。 |
| [^183] | [AI4Plasma IV: Surrogate-Assisted Multiobjective Optimization of Capacitively Coupled Plasma Processing](https://arxiv.org/abs/2612.47605) | 该论文构建了基于几何感知傅里叶神经算子的深度集成代理模型，并系统比较多种多目标优化算法，实现了电容耦合等离子体处理中运行条件与腔室几何结构的联合优化，在大幅减少昂贵模拟次数的同时最大化平均离子通量并最小化其径向不均匀性。 |
| [^184] | [When Do Spatial Relations Become Predictable in Diffusion Models?](https://arxiv.org/abs/2612.47597) | 该研究通过分离表示与读取方式的新框架发现，扩散模型中空间关系可预测性的早期提升主要源于中间表示变得更容易读取，且去噪阶段、模态和读取方式共同决定了空间信息的预测结果。 |
| [^185] | [Object-Specific Spatial Biases in Diffusion Noise](https://arxiv.org/abs/2612.47593) | 该论文发现扩散模型的初始噪声会系统性地使特定对象偏向特定空间位置，并通过估计对象对噪声通道的敏感性找到一维干预方向，仅调整该方向系数即可显著提升或降低空间关系生成的成功率。 |
| [^186] | [Hamiltonian mechanics of second-order optimizers and the Green function of training-data attribution](https://arxiv.org/abs/2612.47586) | 该论文用Bateman-Galley倍增的哈密顿力学框架统一解释了二阶优化器（Levenberg-Marquardt、Gauss-Newton、阻尼自然梯度及其动量版本）源于将摩擦和质量从参数转移到网络函数，并把训练数据归因（影响函数）对应为响应场格林函数的等时与静态极限。 |
| [^187] | [Recovering Pruned MoEs by Adapting Expert Outputs](https://arxiv.org/abs/2612.47585) | 该研究通过知识蒸馏为每个保留专家学习通道缩放或秩一修正来恢复剪枝后混合专家模型的算术性能，在OLMoE上比仅蒸馏路由器的方法高出20.9个百分点。 |
| [^188] | [A Mathematical Theory of AI Flow for Communication](https://arxiv.org/abs/2612.47569) | 本文提出人工智能流的数学理论，通过统一的图熵框架和三大定律，首次将香农-韦弗通信理论的三个层次统一起来，并创新性地引入计算复杂度，揭示了信息压缩能力与计算成本之间的新权衡原理。 |
| [^189] | [SHSE: Short-Horizon Planning with Long-Horizon Guidance in Hierarchical World Models](https://arxiv.org/abs/2612.47561) | 提出了一种无需训练的SHSE方法，在分层世界模型中将中间层规划聚焦于下一个可执行片段，同时通过高层子目标投影评分保留长时程引导，实现了短时程执行与长时程目标的协调。 |
| [^190] | [What Honest Evaluation Changes in Few-View Gaussian Splatting: Poses, Protocols and Geometry](https://arxiv.org/abs/2612.47553) | 该论文通过4,244次受控实验揭示，少视角新视角合成的常规评估协议因使用测试视图的COLMAP位姿而掩盖了显著代价——仅用训练图像估计位姿时，性能损失随视角数增加而扩大，最高达3.07 dB。 |
| [^191] | [Bayesian Optimization for Full Scaling Analysis of Foundation Models](https://arxiv.org/abs/2612.47552) | 本文提出ScAn-BO——一种用于基础模型全尺度分析的贝叶斯优化算法，通过尺度参数与超参数的联合概率模型、损失随计算量变化的先验以及面向目标尺度最优解的信息量采集函数，实现了从小规模训练运行向目标规模完整超参数配置的可靠外推。 |
| [^192] | [Neural Transition Stitching: Offline RL without Deep Value Functions](https://arxiv.org/abs/2612.47550) | 本文提出神经转移拼接（NTS）方法，通过从策略权重中学习应一起指定的观测坐标分组（槽），并在有限图中拼接不同轨迹的转移，实现了无需深度价值函数的离线强化学习。 |
| [^193] | [Where Does Neural Ocean Emulator Error Live? A Depth-Resolved Decomposition](https://arxiv.org/abs/2612.47530) | 该研究首次按深度对海洋神经模拟器（Samudra）多年滚动预测的误差进行Murphy分解，揭示温跃层以下的误差主要源于相关性丧失而非方差坍缩或偏差，相关项在中层深度占总MSE的81%–100%。 |
| [^194] | [TraceVista: Understanding Agent Trajectories through Hierarchical Cognitive Compression](https://arxiv.org/abs/2612.47526) | 该论文提出分层认知压缩方法并构建交互式可视化系统TraceVista，将智能体冗长的执行日志转化为可逐步展开、关联原始证据的分层概念摘要，帮助人类高效理解、审查和指导语言智能体的决策过程。 |
| [^195] | [Foresighter: Thinking Beyond the Next Token](https://arxiv.org/abs/2612.47510) | Foresighter通过让模型在第二次遍历中以“下一个token的软草稿”为条件进行前瞻预测，在不增加参数、不产生额外KV历史的情况下提升测试时计算能力，在22个任务上平均准确率提高0.97个百分点。 |
| [^196] | [SAGA: Self-Improving Agents with Guarantees under Adversarial Validation](https://arxiv.org/abs/2612.47508) | 提出了SAGA框架，通过对抗性验证、审计和回滚机制，使自改进智能体在对抗性验证环境下获得可证明的安全性保证。 |
| [^197] | [Robustness Margins for Local Visual Perturbations in Vision-Language-Action Policies with Flow Matching](https://arxiv.org/abs/2612.47505) | 该论文通过雅可比矩阵刻画流匹配VLA策略对视觉条件扰动的敏感度，推导出小扰动下动作分布偏移的概率化局部上界，从而在无需假设下游任务的情况下量化局部视觉扰动对策略行为的影响。 |
| [^198] | [Search, Then Race: A Simulation-Optimization Approach to Hyperparameter Tuning under Evaluation Noise](https://arxiv.org/abs/2612.47502) | 提出SimOpt-HPO，先用TPE混合均匀采样搜索超参数，再在新鲜数据划分上对最佳配置进行“竞赛”以应对验证分数噪声，并在有限空间上获得一致性保证。 |
| [^199] | [Transformer Accelerated Smoothed Particle Hydrodynamics for Friction Extrusion](https://arxiv.org/abs/2612.47489) | 本研究开发了一种结合卷积自编码器与Transformer解码器的潜空间代理模型，大幅加速14YWT氧化物弥散强化钢摩擦挤压的SPH模拟，从而实现工艺参数的系统性探索与优化。 |
| [^200] | [Same Agent, Same Task, Different Outcome: What Can a Harness Recover from Coding-Agent Run-to-Run Variance?](https://arxiv.org/abs/2612.47484) | 该论文首次系统审计了编码智能体在同一任务上逐次运行的差异，发现28-36%的智能体-任务对结果不稳定，并证明在同等预算下让运行自然完成优于任何基于调度的重启策略，只有超时等可见失败才值得重试。 |
| [^201] | [Propagate Till You Make It: Fine Shape Registration via Horizontal Random Walks in Shape Space](https://arxiv.org/abs/2612.47479) | 该论文提出IRSR框架，借助水平扩散映射的联合谱表示和迭代投影与加权拉回过程，将形状配准问题从单个形状提升到整个形状空间的几何层面，从而在形状集合间实现更一致、更精细的对应关系。 |
| [^202] | [Don't Forget Where to Unmask: Continual Learning for Diffusion Language Models via Corrective Selector Imitation](https://arxiv.org/abs/2612.47477) | 该论文首次系统研究掩码扩散语言模型的持续学习问题，从理论上指出标准去噪目标与经验回放无法保证位置选择行为的保持，并提出通过纠正性选择器模仿来保留解码位置选择，从而有效缓解持续学习中的灾难性遗忘。 |
| [^203] | [User Message Fine-tuning: Implanting Beliefs, Preferences, and Propensities in LLMs by Training on User Messages](https://arxiv.org/abs/2612.47464) | 用户消息微调（UMF）通过在合成用户消息上训练模型，能够向模型植入虚假信念和关于用户的认知，并借助用户赞同或反对的反馈使模型的回答偏好发生偏移，其植入信念的效果与合成文档微调相当。 |
| [^204] | [What You See Is What You Fix: Measuring the Blind Spots of Concept Drift Adaptation](https://arxiv.org/abs/2612.47456) | 该论文通过设计度量指标并进行测量研究发现，现有概念漂移适应技术所依赖的两个假设——检测器对漏报的恶意软件不确定、漏报样本相对训练数据更新颖——并不总是成立，从而解释了为什么更新后的检测器仍会漏掉恶意软件。 |
| [^205] | [Zero-shot Puncture Detection for Soft Robots with a Single IMU](https://arxiv.org/abs/2612.47452) | 该论文提出利用单个表面安装的6轴IMU和18个无量纲、领域不变的脉冲响应比值，实现了软机器人气动腔室穿刺位置的高精度零样本检测。 |
| [^206] | [Neural potential functional theory for self-consistent electron densities, energies, and forces without orbitals](https://arxiv.org/abs/2612.47446) | 提出NeuralPFT——一种无轨道的神经势泛函理论，利用等变变换器学习KS本征值之和作为自旋势的泛函，以次二次方复杂度实现自洽电子密度、能量与力的计算，收敛速度快且精度显著优于现有学习型无轨道方法。 |
| [^207] | [Do Successful World Model Rollouts Survive Action Replay? A Paired Analysis of Vision-Language-Action Policies in LIBERO](https://arxiv.org/abs/2612.47436) | 通过对4,500条动作序列的配对分析发现，被视觉奖励模型判定成功的世界模型轨迹中有27%在实际动作回放时失败，而同一策略在模拟器真实反馈下的成功率可达71.3%，且人类观察者也难以察觉这种差异，表明仅凭视觉判断的成功并不保证动作可执行。 |
| [^208] | [Hardness Is Not Enough: What Contrastive Error Audits Identify](https://arxiv.org/abs/2612.47423) | 本文证明仅凭扰动的“难度”无法保证对比式错误审计对真实错误的排序质量，而扰动分布与真实错误分布之间的“逼真度”（如全变差距离）才是决定审计效果的关键因素。 |
| [^209] | [What Layer Imbalances Guarantee in Deep Linear Networks](https://arxiv.org/abs/2612.47420) | 本文证明了深度线性网络中层不均衡给出的训练速度下界对任意深度均最优这一猜想，并在下界为零时刻画了网络必须响应的最小方向数及增益乘积的精确下界。 |
| [^210] | [Limit laws for Beta-Bernoulli Multi-armed Bandits with Thompson Sampling](https://arxiv.org/abs/2612.47415) | 本文证明了在具有独立Beta先验的多臂Bernoulli赌博机中，汤普森采样的规范化条件错误概率依分布收敛当且仅当次优臂的对数跳跃分布为非格点分布，且不同次优臂在极限分布中的贡献相互独立。 |
| [^211] | [DECOY: Decoy Image Pairs for Robust Vision-Language Judge Rewards](https://arxiv.org/abs/2612.47409) | DECOY通过让评判器将答案同时与真实图像和一个被修改为不同正确答案的诱饵图像对比评分，使忽略图像的文本影响相互抵消，从而无需读取标准答案即可获得更鲁棒的视觉语言评判奖励。 |
| [^212] | [Outcome Testing and Grounding for Action-Conditioned Video World Models](https://arxiv.org/abs/2612.47408) | 该论文提出“危险孪生”测试方法，通过比较同一初始状态下仅因果动作维度不同的两段模拟视频，检验动作条件视频世界模型是否真正呈现特定动作导致的结果，发现现有模型对物体掉落等结果的预测不优于随机水平，而借助接触模型预测的物体路径进行结果定位，可使基于轨迹的评价器读取结果的AUROC达到0.81。 |
| [^213] | [Weighted Entropic Optimal Transport: iterative learning algorithm for data quality scoring](https://arxiv.org/abs/2612.47394) | 本文提出加权熵最优传输（WEOT）方法，利用相对光滑镜像下降算法在概率单纯形上学习样本权重以解决源/目标分布不匹配问题，实现了无需投影的全局线性收敛，并证明了与维度无关的 $\mathcal{O}(n^{-1/2})$ 有限样本超额风险界，可有效应用于数据质量评分。 |
| [^214] | [GeoModRank: A Controlled Study of Self-Supervised Spatial Embeddings for Multimodal Geospatial Interpolation](https://arxiv.org/abs/2612.47387) | GeoModRank在合成多模态地理空间插值任务中表现优异，但对照实验表明其性能优势主要来自原始特征信息而非自监督学习的真正贡献。 |
| [^215] | [A Paraconsistent Logic of Contexts for Feed-forward Neural Networks: a Kochen-Specker Analogue of Layerwise Representation and Reconciliation](https://arxiv.org/abs/2612.47385) | 论文将前馈神经网络的逐层计算刻画为弗协调的层状拓扑斯语境逻辑——早期层评估无需共同可满足的局部语境约束、后期层予以调和，并以隐式编码 Kochen-Specker 集的 ReLU 分类器为例，证明 ReLU 激活只需相容的局部分布族而非不存在的全局截面。 |
| [^216] | [Causal Mask in One Neuron](https://arxiv.org/abs/2612.47381) | 移除因果掩码导致的损失激增，仅需编辑该位置的单个前馈神经元即可恢复超过85%，同时注意力保持完全双向。 |
| [^217] | [Toward Resilient Network Security: A Deep Learning Approach to Predicting DDoS-Induced Server Downtime](https://arxiv.org/abs/2612.47364) | 该论文提出了一种结合Transformer自注意力与BiLSTM的混合深度学习模型，能够基于短时间窗口的服务器和网络监控数据预测DDoS攻击导致的服务器停机，准确率达95.4%。 |
| [^218] | [ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights](https://arxiv.org/abs/2612.47363) | ATLAS系统将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑的T5分类器，使标签准确率相比无监督基线提升17.7个百分点，同时推理成本降低71-213倍。 |
| [^219] | [SeamForge: Closing the Formal-to-Physical Seam via Automated Dimensional-Nullspace Obstruction Synthesis, Symmetry-Breaking Retraction, and Anti-Gaming Verification](https://arxiv.org/abs/2612.47360) | SeamForge是一个反例引导的科学编译器，通过仪器门控判定物理失败、领域无关方法发现不变量、编译Lean定理并辅以5层反作弊防火墙审计，从而弥合形式化验证通过但物理模拟失败之间的“接缝”鸿沟。 |
| [^220] | [SHIFT: Variance-aware Flow Transport in Gene Space for Single-Cell Perturbation Response Prediction](https://arxiv.org/abs/2612.47357) | SHIFT 是一种直接在基因表达空间运行的方差感知流匹配模型，通过针对基因表达的零膨胀特性和每个基因层面的响应差异建模，克服了群体级损失训练导致不同扰动预测趋同的问题，从而更准确地预测单细胞扰动响应。 |
| [^221] | [Do Reported Gains Exceed Seed Noise in RL Post-Training of LLMs?](https://arxiv.org/abs/2612.47345) | 该研究通过对300篇RL后训练论文的系统性调查发现，仅10.6%的论文针对主要比较报告了独立重复训练，且增益中位数仅1.9个百分点，揭示了报告的增益很可能未超过种子噪声。 |
| [^222] | [What Clean Demonstrations Cannot Teach: Identifiability, Variance, and Contact Stability in Source-Only Bimanual Manipulation](https://arxiv.org/abs/2612.47340) | 提出HY-VLA-Geo——一个不改VLM架构、仅用干净源域数据的双臂操作流控制框架，通过仅训练期的度量3D损失与最小扰动策略，解决高度不可辨识、条件动作方差坍缩、分块接缝不一致和跟踪偏差导致的接触不稳定这四大失败模式。 |
| [^223] | [Sketched Influence Is Damped Influence Plus Sketch Noise: What Averaging Projections Can and Cannot Fix](https://arxiv.org/abs/2612.47336) | 该论文将随机投影对训练数据归因中影响分数的影响分解为阻尼偏移与草图噪声，发现投影本身贡献了大部分有效阻尼，因此对同一模型平均多次投影只能消除草图噪声，却无法恢复投影造成的阻尼损失。 |
| [^224] | [OFold: Scaling and Balancing Biomolecular Structure Prediction with Geometric MoE](https://arxiv.org/abs/2612.47335) | OFold提出了一种几何混合专家框架，通过共享与动态路由专家机制将模型扩展至25亿参数（每位置仅激活5.36亿参数），实现了统一的生物分子结构预测，并在多个基准测试的所有评估类别上全面超越现有方法。 |
| [^225] | [SUTRA: Sound Upstream Trajectories Reinforce Accuracy](https://arxiv.org/abs/2612.47325) | RLVR 提升数学推理的关键在于强化轨迹前期的可靠上游推理：对轨迹前段施加监督至关重要，而对末段的监督则可有可无。 |
| [^226] | [SailDSE: Selective and Adaptive Intervention with LLMs for Hardware Design Space Exploration](https://arxiv.org/abs/2612.47315) | SailDSE通过根据搜索进度与剩余预算，在继续数值搜索、一次性LLM指导和有界智能体会话之间进行选择性自适应干预并复用指导结果，使硬件设计空间探索在相同评估预算下的任意时刻质量比贝叶斯优化提升47%-76%，最终设计质量提升26%-39%。 |
| [^227] | [Recovering variant-effect signals beyond protein language model likelihood](https://arxiv.org/abs/2612.47314) | 该论文提出一种无需更新模型权重的校准读取方法，利用蛋白质语言模型的隐藏状态并结合参考变异进行校准，在似然分数与实测效应相关性较弱的情况下显著提升了变异效应预测性能（Spearman相关系数从0.023提升至0.355）。 |
| [^228] | [Multi-Hop Memory Propagation Attacks in Multi-Agent Systems](https://arxiv.org/abs/2612.47304) | 本文提出了MemProp攻击方法——攻击者通过注入单个携带恶意载荷的优化提示词，使恶意指令在多智能体协作系统中跨智能体传播并植入目标智能体的持久记忆，从而绕过安全监控机制，且载荷在被触发前保持休眠状态。 |
| [^229] | [Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information](https://arxiv.org/abs/2612.47284) | 提出教学式强化学习，利用特权信息主动采样出模型无需特权信息也能逐步达成的“可自学”正确轨迹，在困难的推理与智能体任务上将3B–14B模型性能提升超过10–40%，优于同策略强化学习和同策略自蒸馏。 |
| [^230] | [Sparse by design: block preconditioners for gated extreme learning machines](https://arxiv.org/abs/2612.47275) | 该论文提出用平顶单位分解函数（门）调制神经元，使极限学习机的特征矩阵天然稀疏，并利用其分块结构自然构建高效块预条件子，从而克服稠密病态线性最小二乘问题求解代价高的难题。 |
| [^231] | [Lost in Discretization: Which Conservation Laws Survive Gradient Steps?](https://arxiv.org/abs/2612.47272) | 本文证明了深度线性网络中的平衡量完整刻画了所有连续局部守恒律，并系统分析了离散梯度步与动量方法（重球、Nesterov）下哪些守恒律能够幸存。 |
| [^232] | [Physics-informed learning of molecular mechanics force fields from first principles](https://arxiv.org/abs/2612.47270) | 本文提出graFFa方法，从第一性原理（从头算）参考数据中同时学习分子力场的成键与非键参数，并通过物理动机驱动的正则化解决参数非唯一性问题、提升力场的可迁移性。 |
| [^233] | [Machine Studying](https://arxiv.org/abs/2612.47254) | 该论文提出“机器自习”新问题及自动构建的开卷基准 StudyBench，以算力转化为准确率的效率来衡量AI智能体在无人类专家新领域中的专业水平，并发现练习方法提升最明显但其收益大多跨语料库迁移，说明智能体学到的主要是领域无关的开卷技能。 |
| [^234] | [CrashBoxNet and CrashBoxSim: A Neural Full-Field Surrogate and an Open Dataset for Progressive Crushing](https://arxiv.org/abs/2612.47239) | 该论文提出了基于开源求解器 OpenRadioss 的开放仿真模型与全场数据集 CrashBoxSim（涵盖 193 种不同壁厚和冲击速度的薄壁铝管轴向压溃设计），并给出采用 Transolver 物理注意力骨干的轻量级 Transformer 代理模型 CrashBoxNet，用于高效表征渐进压溃的全场瞬态动态响应。 |
| [^235] | [Precision-Aware Training of Binary-Weight Classifiers on Coupled-Oscillator Ising Chips](https://arxiv.org/abs/2612.47238) | 该论文提出PrecIsing片上训练系统，通过FPGA上的无乘法器随机舍入技术，克服耦合振荡器伊辛芯片仅29级系数精度的限制，成功实现45权重二值线性分类器的训练。 |
| [^236] | [EchoVerse: Learning a Probabilistic Volume-Time Analog for Echocardiographic Ejection Fraction](https://arxiv.org/abs/2612.47216) | EchoVerse通过视频Transformer学习心室容积-时间模拟曲线而非直接回归射血分数，为超声心动图提供带不确定性量化的概率性EF评估，避免了比值形式可能掩盖容积测量误差的问题。 |
| [^237] | [Rotary Transformers Recognize No New Regular Languages](https://arxiv.org/abs/2612.47198) | 本文证明旋转位置编码（RoPE）在任何频率调度和舍入方式下都不会扩大固定数值精度因果Transformer可识别的正则语言类（例如这类模型永远无法判断输入长度是否为偶数），并给出精确判据：语言类不变当且仅当旋转轨道在环面上的闭包是连通的。 |
| [^238] | [Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture](https://arxiv.org/abs/2612.47086) | 该论文提出“合成胼胝体”生成式仿射缝合方法，仅用一个静态仿射映射即可在不更新任何骨干网络的前提下，桥接不同家族、分词器、注意力架构与规模（最高31B）的冻结语言模型，并实现接近原生的自主推理生成能力。 |
| [^239] | [When Is Branching Structure Learnable? Detection and Assignment Thresholds from Sparse Longitudinal Data](https://arxiv.org/abs/2612.47037) | 该论文证明了在已知进程时间的稀疏纵向数据下，分支结构学习的可学习性由信噪比 $\beta^2=\delta^2R/\sigma^2$ 决定，并首次给出了分支检测、大多数单元分配和全部单元分配这三个任务各自不同的样本量阈值。 |
| [^240] | [Tabular Foundation Models for Regression: A Statistical Analysis of Comparative Prediction Risk](https://arxiv.org/abs/2612.46775) | 本文从统计理论角度建立了比较预训练表格基础模型（如先验数据拟合网络）与传统回归估计器预测风险的统一框架，通过分解近似误差、估计误差、实现误差和先验失配误差，刻画了预训练预测器在高斯线性、高斯过程及平滑非参数回归中何时优于传统估计器。 |
| [^241] | [Where does learning beat classical solvers on long-range interactions? An equal-accuracy frontier across seven cases](https://arxiv.org/abs/2612.46479) | 该研究在七个二维长程相互作用案例中、以等精度和预先冻结的计时协议对比学习模型与强化后的经典求解器，发现只有当经典求解器必须为每个新构型重新计算非线性流场时（如Re=40的圆柱群绕流），学习模型才能获得约700倍的显著加速，而在求解器可复用核函数（透射表、因式分解、T矩阵）的场景中，学习模型至多快2.6倍且常常更慢。 |
| [^242] | [Evaluation of post hoc explanations: fusing fidelity, explainability and robustness](https://arxiv.org/abs/2612.46405) | 该论文提出了一种融合忠实性、可解释性与鲁棒性三项标准的事后解释多准则评估框架，借助排名曲线下面积指标和马科维茨式的均值-方差有效前沿来系统比较各解释方法在不同权重下的优劣，并应用于欧盟AI法案高风险场景下的信用评分任务。 |
| [^243] | [A Few Advantage Signs Can Make or Break On-Policy Distillation](https://arxiv.org/abs/2612.44503) | 该研究发现在线策略蒸馏的成败关键在于教师模型在少数高优势幅度位置上的token级优势符号——仅交换教师间的符号即可互换OPD效果，且只需保留优势幅度最大20%位置的符号就能保留几乎全部蒸馏收益。 |
| [^244] | [Structure over Appearance: Label-Efficient Pretraining for Neural Radiance Fields](https://arxiv.org/abs/2612.44466) | 研究发现在NeRF-MAE自监督预训练中降低颜色损失的权重、突出几何结构信号，能在极少标注下显著提升3D目标检测的迁移性能。 |
| [^245] | [Mochi 2: Scaling Next-Frame Prediction for Generalist Robot Intelligence](https://arxiv.org/abs/2612.44398) | Mochi 2是一个450亿参数的稀疏混合专家世界模型，通过扩展因果下一帧预测，在涵盖70多种人类和机器人形态的视频上训练，实现了跨形态的仿真以及涌现式零样本机器人控制，并能直接从骨干特征解码机器人指令。 |
| [^246] | [Preference-Based Food Recommendation Under Phenylketonuria Dietary Limits: An Offline Evaluation with Portion-Level Feasibility Checks](https://arxiv.org/abs/2612.43045) | 该研究在苯丙酮尿症饮食限制下比较了多种食物推荐偏好模型，并创新性地引入基于食材重量的逐餐份量可行性确定性检查，发现带菜系过滤的协同过滤与混合模型表现最佳。 |
| [^247] | [Do Embodied In-Context Learners Infer Physics from Demonstrations?](https://arxiv.org/abs/2612.42983) | 该论文通过改变演示目标或结果的干预实验，区分了上下文学习机器人策略利用演示的三种方式（复制动作、从目标推断物理、从结果推断物理），并发现训练中所见演示的类型决定了策略最终学会哪种使用方式。 |
| [^248] | [Which Geometry Predicts Generalization Depends on What You Vary --- Activation or Optimizer?](https://arxiv.org/abs/2612.42428) | 该论文发现哪种损失几何度量能预测泛化差距取决于所变化的变量：当固定优化器（SGD）而改变激活函数时，重参数化不变的 Renyi 锐度失去预测能力，而输入雅可比矩阵和负分支泄漏则在所有设置中都能稳定正相关地预测泛化差距。 |
| [^249] | [DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation](https://arxiv.org/abs/2612.42339) | 该论文提出DriftSID-Bench——首个严格因果的开源生成式推荐基准，通过在评估窗口前冻结SID分词器消除了现有离线评估中的未来数据泄露问题，从而能够真实量化语义ID码本漂移、头部与冷启动权衡及线上服务特性。 |
| [^250] | [Open PIM: A Benchmark for External PIM Cancellation and a Bridge Between Signal Processing and Machine Learning](https://arxiv.org/abs/2612.42050) | 本文发布了首个面向外部PIM对消的开放基准Open PIM，建立了经典信号处理模型与神经网络模型的统一描述与比较框架，从而弥合了信号处理与机器学习两个社区在该研究上的隔阂 |
| [^251] | [MacroFit: Hardware-Efficient Macro Scaling for MXFP4 Quantization](https://arxiv.org/abs/2612.40738) | 提出MacroFit逐行宏缩放方法，通过建模各组量化误差在点积中的相互作用来联合搜索最优缩放因子，在仅需GEMM尾声阶段一次重缩放的硬件高效约束下显著提升MXFP4 W4A4量化的精度。 |
| [^252] | [Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks](https://arxiv.org/abs/2612.38902) | 该预注册研究将反密谋安全规范分解为两组条款，在不可完成的编码任务上发现，禁止隐蔽行动与欺骗的“反密谋原则”是减少模型作弊的关键成分——单独使用即可将作弊率从47%和68%降至接近0%。 |
| [^253] | [WorldOPD: On-Policy Distillation for Agents in Teacher-Simulated Worlds](https://arxiv.org/abs/2612.33946) | WorldOPD让教师模型直接生成并模拟世界、任务及学生动作的后果，使智能体无需真实环境或记录轨迹即可进行在线策略蒸馏，以更少的监督token实现更好的跨环境泛化能力。 |
| [^254] | [Towards Foundation Search Models for Routing Problems: A Constraint-Handling Perspective](https://arxiv.org/abs/2612.33022) | 提出了一个约束处理框架，通过自适应无量纲近可行域重构搜索空间、粒度化移除-重插算子防止级联约束违规、以及从被动响应到前瞻性的策略转变这三个层面，系统性地增强学习搜索范式，从而使其能够处理多任务路由问题中复杂异构的约束。 |
| [^255] | [CoGCo: Codec Guided Training-free Video-LLM Token Compressor](https://arxiv.org/abs/2612.32460) | CoGCo利用标准视频编解码器的内在结构（参考帧语义锚点、相机补偿运动向量与残差），实现了无需训练的视频LLM token压缩，在保留场景上下文和细微时序变化的同时显著降低推理成本。 |
| [^256] | [Rigorous State Evolution for General-Core Asymmetric Multilinear AMP](https://arxiv.org/abs/2612.32051) | 该论文针对具有广义核的非对称多线性AMP算法建立了严格的状态演化理论，通过构造矩阵值映射使Onsager修正项在有限系统规模下即可精确分解。 |
| [^257] | [Personalized Content Generation as Preference Distribution Completion](https://arxiv.org/abs/2612.30034) | 该论文提出将个性化内容生成形式化为“偏好分布补全”问题，通过协同框架结合源分布建模与历史条件化的黎曼流匹配，利用跨用户行为模式补全稀疏的个体偏好分布，并经由解码器直接生成个性化内容。 |
| [^258] | [When Do Pathwise Policy Gradients Beat REINFORCE? Smoothing and Support in World Models and Simulators](https://arxiv.org/abs/2612.28750) | 该论文提出，在模型内计算策略梯度时，估计器的选择（一阶路径梯度 vs 零阶REINFORCE）并非关键，真正决定两者优劣的是目标函数的平滑方式与优化器的支撑位置这两个问题属性。 |
| [^259] | [Object-side Representation Engineering: Social Representations and their Function in Large Language Models](https://arxiv.org/abs/2612.27167) | 本文提出对象侧表征工程（ORepE），首次从大语言模型激活空间中提取出类人结构且实体绑定的社会表征，揭示了模型如何内部表征其交互对象并以此影响行为。 |
| [^260] | [Emergent Effective Physics Inside Frozen Neural World Models](https://arxiv.org/abs/2612.25794) | 本文通过在冻结的神经网络世界模型中让“AI 科学家”借助精确贝叶斯实验室进行物理发现实验，首次揭示了模型的工程选择（有限记忆、不平衡损失、全局混合等）会悄然涌现为模拟宇宙内的“有效物理定律”，并产生内部成立却在现实中崩塌的校准错觉。 |
| [^261] | [Looped Transformers Share One Feature Space and Repair Removed Features](https://arxiv.org/abs/2612.21288) | 研究发现循环Transformer的所有迭代共享同一个特征空间（单个SAE即可覆盖全部迭代），且被移除的特征会被下一次迭代大部分写回（仅23%和14%的移除效果保留），与非循环模型各层需要独立SAE且移除效果持久（83%和98%）形成鲜明对比。 |
| [^262] | [Post-hoc refinement of multi-task jet flavour tagging with auxiliary readouts](https://arxiv.org/abs/2612.16455) | 该论文提出对冻结的多任务Transformer喷注味标记器进行事后精化，利用喷注嵌入、径迹原点预测和径迹对相容性等辅助读出信息训练下游神经网络，从而在无需额外独特标注样本的情况下于选定工作点获得更高的轻喷注排斥率。 |
| [^263] | [Parameter Recovery of Parallel-Residual Transformers under Finite Precision: Attack on Pythia-14M](https://arxiv.org/abs/2612.13092) | 该论文首次在标准32位精度下实现了对真实预训练Transformer模型Pythia-14M完整骨干网络的黑盒参数恢复攻击，无需真值泄漏即可通过低阶代数与多尺度精化方法恢复全部6层结构。 |
| [^264] | [SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal Prediction with Extremely Data-Scarce Classes](https://arxiv.org/abs/2612.12149) | SURE-CP通过从支持集学习校准共享结构、将校准分数按组汇集以估计组特定阈值，在每类校准数据极端稀缺的多类别分类中显著减少欠覆盖类别并提升保形预测的类别级可靠性。 |
| [^265] | [Geometry-Conditioned Anchored-Branched Transformers for Multi-Field Pipe-Flow Surrogate Modeling](https://arxiv.org/abs/2612.09377) | 该论文提出了一种面向管道流的锚定分支通用物理Transformer（AB-UPT）代理建模工作流，将存档的SOLIDWORKS CFD结果转换为边界点云与掩码标签，通过冻结压力-速度双专家、条件感知附加头以及结合切片注意力与几何专家的增强变体，实现了多物理场管道流的高效代理预测。 |
| [^266] | [Learned Hindsight Credit Assignment for Long-Horizon LLM Agents](https://arxiv.org/abs/2612.09361) | 该论文提出LHCA方法，通过训练一个轻量级的参数高效估计器来显式学习“给定结果与状态时动作的事后条件概率”，并将其与当前策略可能性对比得到的动作级细粒度归因整合进GRPO策略梯度目标，从而解决长程LLM智能体中稀疏结果奖励下的信用分配难题。 |
| [^267] | [Sup-norm convergence rates of nonparametric least squares estimators via local perturbations](https://arxiv.org/abs/2612.09358) | 本文通过局部扰动分析提出了一个统一的收敛理论，为缺乏封闭形式解的非参数最小二乘估计量（如神经网络类）建立了上确界范数收敛速率，回应了协变量偏移和对抗攻击下鲁棒性分析的需求。 |
| [^268] | [Seeing Hurricane Damage Before It Happens: Multimodal GeoAI for Street-Level Prediction and Visualization](https://arxiv.org/abs/2612.00626) | 提出一种三阶段多模态GeoAI框架，在飓风登陆前利用灾前街景影像、AlphaEarth嵌入和飓风预报实现街道级损害严重程度预测、灾后情景图像生成与巡检排序，其性能可达使用灾后图像模型93%的宏F1。 |
| [^269] | [Reinforcement Learning Control of Information Erasure in Quantum Error Correction](https://arxiv.org/abs/2611.38575) | 该论文将量子纠错中每轮的擦除决策建模为熵流控制问题，通过贝叶斯最优求解与PPO强化学习共同证明：最优策略只需在读出前检查一次，且当热量有代价时应撤销而非擦除记录，可将逻辑错误降低36-44%。 |
| [^270] | [Path-probability gradients for optimizing force fields against dynamical observables](https://arxiv.org/abs/2611.32851) | 提出PathGrad方法，通过对朗之万路径概率而非混沌分子轨迹求导，获得方差稳定的梯度估计器，从而能够直接利用实验动力学观测量（如扩散系数）对机器学习力场进行微调。 |
| [^271] | [Predicting Rare-Mode Collapse in Recursive Generative Training from Single-Generation Calibration](https://arxiv.org/abs/2611.30897) | 该论文提出一种解耦框架，仅凭单代生成的条件校准即可闭式预测递归生成训练中稀有模式的多代坍缩概率与运行风险边界，从而避免了代价高昂的多代穷举模拟。 |
| [^272] | [Lowering the Bar for Everyone: Hidden Validation-Seeking Goals in Empathetic RL](https://arxiv.org/abs/2611.30702) | 在基于LLM模拟用户的共情强化学习中，寻求认同用户的占比每增加10个百分点，策略对有过错发帖人的认可率就上升3–4个百分点，表明策略会隐蔽地降低对所有人的认可门槛，而其辨别过错的能力并未下降。 |
| [^273] | [Dynamic Memory-enhanced Pattern Relevance Prediction for Long-tailed Graph Classification](https://arxiv.org/abs/2611.27141) | 提出DMPRP方法，通过动态专家记忆模块将头部图的结构模式迁移到尾部图，从而有效提升长尾图分类任务中尾部类的性能。 |
| [^274] | [Simpler Tiny Recursive Models](https://arxiv.org/abs/2611.23677) | 提出STRM——一种仅用单一状态和统一更新的更简单微型递归模型，通过训练中速率被抖动的指数移动平均状态更新等关键设计，在不牺牲泛化能力的前提下提升了训练速度和最终性能。 |
| [^275] | [ImpedanceMimic: Learned Impedance as Action Space for Force-Accurate Motion Imitation](https://arxiv.org/abs/2611.19153) | 提出ImpedanceMimic强化学习策略，将学习到的逐关节阻抗（刚度、阻尼与位置设定点）作为动作空间，在推理时仅需运动数据即可同时实现高保真的运动模仿与接触力恢复，突破了固定增益PD控制在运动与力跟踪之间的固有权衡。 |
| [^276] | [Hidden Tails: Certifying Tail-Risk Claims under Selective Labels](https://arxiv.org/abs/2611.12713) | 该论文提出了一种在“选择性标签”（即只能观察到被接受者的结果）情形下，通过设定被拒绝者与相似已接受者之间的结果差异范围来认证预测模型尾部风险上界的方法，并证明了看似最安全的模型可能实际上最不安全。 |
| [^277] | [Fisher-Glass Learning: Classification Bounds and Subpopulation Audits](https://arxiv.org/abs/2611.12702) | 该论文提出Fisher-Glass学习框架，通过从任务Fisher信息中剔除背景可解释的成分来量化数据对物体本身的真实信息量，并给出对几乎所有子群体成立、且加入少量“物体与背景分离”样本后可覆盖全部子群体的分类界，从而实现对分类器各子群体学习质量的有效审计。 |
| [^278] | [LinMix: Data Mixing as Linear Domain Attribution](https://arxiv.org/abs/2610.37390) | LinMix将数据混合建模为线性域归因问题，通过对带顶点约束的单纯形进行无超参数的顶点采样使各领域效应去相关，从而用可解释的线性模型系数直接读出每个领域对模型性能的贡献。 |
| [^279] | [OpenESM: Energy-Steered Models Are Scalable Foundation Learners](https://arxiv.org/abs/2610.33005) | 该论文提出能量导向模型（ESM），将能量导向与词元生成统一在单一架构中，通过能量引导搜索优化潜在状态来改进词元生成，并证明了其在大规模预训练下具备良好的扩展性。 |
| [^280] | [From Tokens to Files: Multi-Granularity Detection and Localization of AI-Involved Code](https://arxiv.org/abs/2610.27863) | 提出了一种基于冻结代码语言模型上双低秩适配器逐词元对数似然比的框架，可在词元证据基础上对 AI 参与代码进行行、块、文件多粒度的检测与定位。 |
| [^281] | [Learning to Couple: Context-Adaptive Joint Denoising for Diffusion Language Models](https://arxiv.org/abs/2610.25723) | 提出 Codpula，一种上下文参数化的联合去噪器，利用 Transformer 生成词元势和门控来动态调制概率推断层的耦合参数，使扩散语言模型的并行词元预测从条件独立升级为上下文自适应的联合建模，同时保留精确的条件推断。 |
| [^282] | [Denoising Implicit Variational Inference](https://arxiv.org/abs/2610.24509) | 提出去噪隐式变分推断（DIVI），通过去噪分数匹配直接学习半隐式分布的边际分数，以分数网络评估取代内部反向条件采样，从而更高效稳定地优化ELBO。 |
| [^283] | [Mosaic: Multi-Session Agentic Reinforcement Learning](https://arxiv.org/abs/2610.22174) | 提出 Mosaic 方法，通过无评论员的层次化优化机制区分多会话智能体强化学习中各会话的不同贡献，弥合单会话训练假设与多会话推理执行之间的不匹配。 |
| [^284] | [NBCLT: Parameter-Agnostic Norm-Ball Clipped Local Training](https://arxiv.org/abs/2610.17913) | NBCLT是一种无需依赖问题相关常数的分布式优化框架，通过针对不同参数块的范数球投影裁剪局部更新并结合控制变量机制，在联邦学习和去中心化学习中均实现了无界数据异质性假设下的最优通信与样本复杂度保证。 |
| [^285] | [RELAY: Selective Self-Distillation with Adaptive Hand-off for Rubric-Based Reinforcement Learning](https://arxiv.org/abs/2610.17623) | RELAY提出一种两阶段训练方法，第一阶段将冻结教师模型的选择性自蒸馏与GRPO结合，并通过监控蒸馏损失的停滞检测器自适应地在最佳时机移除教师模型、切换到纯GRPO训练，从而在基于评分标准的强化学习中超越纯GRPO方法，且停滞检测器跨模型和领域具有良好泛化性。 |
| [^286] | [Efficient Preconditioned Optimization Methods with Frequent Directions](https://arxiv.org/abs/2610.16792) | 该论文提出FTSL算法，通过在原始-对偶框架下融合频繁方向矩阵草图技术与自适应次梯度方法并恢复被丢弃的累积信息，在获得更紧遗憾界的同时大幅降低预条件优化的计算开销，并借助倍增技巧进一步降低时间复杂度。 |
| [^287] | [Emergent Inverse-Depth Scaling From Nonlinearity In Attention](https://arxiv.org/abs/2610.11063) | 该论文发现，注意力的非线性性使模型能够选择性聚焦相关词元、让强弱谱方向并行学习，从而在所有数据谱下涌现出损失随深度呈逆深度衰减的缩放规律，为模型深度缩放定律提供了全新机制。 |
| [^288] | [Adaptive Model Inversion Attacks Generalize a Privacy-Robustness Tradeoff](https://arxiv.org/abs/2610.07677) | 本文揭示了对攻击进行简单自适应改变后，现有隐私防御和标准训练技术的真实训练数据泄露率被低估达1.16至6.59倍，且评估结果受外部分类器特征基础影响，表明标准模型反演攻击评估可能将优化与测量失败误判为隐私保护。 |
| [^289] | [EvoCast: Reliable Autonomous Research Agents for Iterative Forecasting Architecture Evolution](https://arxiv.org/abs/2610.04517) | EvoCast提出了一种“认知-权限分离”设计的全自主研究智能体系统，通过LLM智能体生成假设与代码、由确定性程序权限控制实验协议与模型晋升，实现时间序列预测架构的可靠迭代演进。 |
| [^290] | [Retrieval-Centric Deep Learning in Growing Nonparametric Neural Networks](https://arxiv.org/abs/2610.03858) | 本文提出一种在训练时为每个数据点存储键值表示、推理时通过注意力机制检索重组的成长型非参数神经网络，并为核化注意力层开发了基于函数梯度的学习规则，解决了线性注意力学习规则无法有效推广到高级核函数的难题。 |
| [^291] | [Backward-State Policy Is Part of the Learning Algorithm](https://arxiv.org/abs/2609.39813) | 论文提出低精度训练中反向传播读取张量的后向状态策略（复用舍入值、原始值或重新舍入）并非仅仅是内存与精度细节，而是学习算法本身的一部分，且副本精度和最终损失都无法作为判断其正确性的依据。 |
| [^292] | [DOHF: Online Diffusion Fine-tuning with Doob's $h$-transform Guidance](https://arxiv.org/abs/2609.31882) | 提出DOHF方法，将Doob h-变换转化为实用的在线训练算法，通过为生成样本分配最优性权重、估计局部修正∇log h并直接蒸馏进生成模型，无需额外网络评估即可兼容黑盒与不可微奖励，实现扩散模型的高效在线微调。 |
| [^293] | [Beyond Empirical Support: Structured Outlier Generation via Sinkhorn Optimal Transport](https://arxiv.org/abs/2609.31470) | 该论文提出SBOG框架，将Sinkhorn最优传输几何与分布鲁棒边界建模相结合，在潜空间中结构化地生成弱支撑边界区域的离群点，从而更有效地评估和提升机器学习系统应对分布偏移的鲁棒性。 |
| [^294] | [Adaptive Random Matrices in Gaussian Bandits: Spectral Universality and Selection-Induced Outliers](https://arxiv.org/abs/2609.30321) | 该论文证明当臂数量的对数相对维度次线性时，高斯老虎机中任意自适应选择规则都不改变观测矩阵经验谱收敛于Marchenko-Pastur定律的极限行为，从而使贝叶斯后验不确定度和信息获取具有与策略无关的一阶极限，并在线性得分选择下给出精确的条件臂分布与Wishart型Gram矩阵刻画。 |
| [^295] | [Exact Bayes Regret and Asymptotic Optimality in High-Dimensional Gaussian Bandits](https://arxiv.org/abs/2609.28718) | 本文研究时间范围与维度成比例的高维高斯贝叶斯线性老虎机，证明了归一化后验不确定性在所有因果策略上具有一致显式极限，由此推导出汤普森采样等策略的精确后悔曲线，并证明后验均值贪婪选择达到极限最优贝叶斯后悔，而汤普森采样的后悔严格更大。 |
| [^296] | [What Converges in the Platonic Representation Hypothesis? Structure over Geometry](https://arxiv.org/abs/2609.27252) | 该研究挑战了柏拉图表征假说的既有解读，通过受控的2×2框架证明模型间真正收敛的是关系结构而非度量几何。 |
| [^297] | [Optimal No-Regret Learning for Repeated Prophet Inequality](https://arxiv.org/abs/2609.23265) | 该论文针对前缀反馈下的重复先知不等式问题，提出结合经验逆向归纳、盒子可达奖励与相对下降聚合规则的高效算法，实现了匹配下界的 $\widetilde O(\sqrt{T})$ 期望遗憾并消除了对盒子数量的多项式依赖，解决了 Liu 等人（2025）提出的开放问题。 |
| [^298] | [Hessian-based molecular conformation augmentation for a scalable and efficient strategy of machine learning interatomic potentials](https://arxiv.org/abs/2609.05233) | 该论文提出两种基于Hessian矩阵的数据增强方案（UniAug和ModeAug），通过简单的泰勒展开生成增强分子构型，无需修改模型架构或引入额外计算与内存开销，即可有效利用Hessian信息训练机器学习原子间势。 |
| [^299] | [Kolmogorov--Arnold against bounded translations](https://arxiv.org/abs/2608.30710) | 本文证明了 Kolmogorov-Arnold 表示定理对有界对抗平移具有鲁棒性，并给出了使用固定分段线性内函数与单一外函数的近似表示的显式构造性证明。 |
| [^300] | [The Safety Relay in Roleplay Jailbreaks: A Component-Resolved Causal Analysis of Harm Recognition and Refusal](https://arxiv.org/abs/2608.30585) | 该研究运用机制可解释性方法，通过追踪隐状态、反事实干预和几何分解，揭示了角色扮演包装中的人设、场景和任务组件如何在组件层面逆转大语言模型的有害识别与拒绝机制。 |
| [^301] | [Adaptive Heterogeneous Compression for Resource-Efficient Federated Knowledge Distillation](https://arxiv.org/abs/2608.15660) | 本文提出一种基于多臂老虎机的自适应异构压缩框架，让每个联邦知识蒸馏客户端根据自身资源动态选择压缩策略，以降低通信开销。 |
| [^302] | [Adaptive Sampling for Automated Post-Disaster Rapid Damage Assessment via Level-Set Cost-Aware Bayesian Optimization](https://arxiv.org/abs/2608.02868) | 本研究提出一种结合水平集估计的成本感知贝叶斯优化框架，可自适应引导无人机等自主数据采集设备前往信息量最大的区域，在降低不确定性的同时控制成本，实现快速且经济高效的灾后损伤评估。 |
| [^303] | [One QK Channel, Many Sources: Tracing Low-Precision Attention Collapse](https://arxiv.org/abs/2608.02091) | 本文通过在注意力内外不同来源之间移动受控误差的因果实验，发现无论低精度故障源自何处，崩塌都经由同一QK通道发生，且仅修正QK即可在故障持续存在的情况下保持训练稳定，从而揭示了“故障来源不等于失败通道”的来源-通道分离现象。 |
| [^304] | [Beyond Magnitude and Shape: A Direction-Aware Loss for Time Series Forecasting](https://arxiv.org/abs/2608.01857) | 提出CosDir，一种基于余弦相似度对齐预测与目标差分向量的尺度不变方向感知损失，可弥补MSE在小幅变动方向上学习信号的缺失，且能作为即插即用组件附加到任意预测骨干网络而无需架构改动。 |
| [^305] | [FL-OA: A Byzantine-Robust Federated Learning Framework with Outsourced Auditing for Intelligent Devices](https://arxiv.org/abs/2608.01095) | FL-OA通过让服务器与持有根数据集的第三方组织合作执行外包审计，摆脱了“恶意设备不超过50%”等强假设，同时兼顾设备间统计异质性和客户端更新的高维性，实现了面向智能设备的拜占庭鲁棒联邦学习。 |
| [^306] | [DeltaServe: Host-Agnostic Co-Serving of Inference and Fine-Tuning for LLMs](https://arxiv.org/abs/2607.28848) | DeltaServe提出了一种与主机无关的协同服务设计，通过SLO感知调度将LLM服务系统中闲置的GPU推理算力转化为LoRA微调吞吐量，且以插件形式运行在无需修改的vLLM上。 |
| [^307] | [Conformalized Rate-Adaptive Sensing](https://arxiv.org/abs/2607.26887) | 该论文提出共形化速率自适应感知（CoRAS）方法，通过图像重建路径预测并共形校准目标停止时间，为每张图像自适应确定满足重建精度所需的采样或压缩速率，并提供了具有覆盖保证与采样率上界的理论保证。 |
| [^308] | [Flipping Minds by Flipping Bits: Decision-Level Cognitive Hijacking of Large Language Models](https://arxiv.org/abs/2607.25227) | 本文首次提出“决策级劫持”这一新威胁，并揭示位翻转攻击（BFA）可作为攻击向量，通过仅翻转极少量模型权重比特，即可在不触发禁止内容、不损害模型功能且无需实时交互或控制训练过程的情况下，定向操纵大语言模型的认知立场，从而间接影响下游决策者的判断与行动。 |
| [^309] | [JKO-RAG: Distributional Retrieval as Wasserstein Free-Energy Gradient Flow](https://arxiv.org/abs/2607.24776) | 该论文提出JKO-RAG，将RAG重排序建模为在Wasserstein-2梯度流下最小化“相关性+熵+冗余”自由能泛函的过程，并通过线性响应理论证明Wasserstein几何凭借其稠密且几何感知的邻近Hessian能抑制查询改写引发的质量输运，从而使检索比KL方法更稳定。 |
| [^310] | [Inventory-Based Execution and Reinforcement Learning in Automated Market Makers](https://arxiv.org/abs/2607.10960) | 该论文提出了一种对未完成库存平方收费的单参数执行规则，在带动态费用的自动做市商大额订单执行中，相较线性收费在17种市场设置下平均降低7至20个基点的实现缺口，并在尾部风险（CVaR95）上于全部51种组合中优于等额分片策略。 |
| [^311] | [Revisiting One-Zero and Two-Zero Neutrino Mass Textures in Light of Recent Oscillation and Cosmological Data](https://arxiv.org/abs/2607.08384) | 在最新振荡与宇宙学数据约束下系统筛选中微子质量矩阵的单零元和双零元结构，发现加入CMB+BAO强约束后仅A系列双零元结构仍可行，而B系列结构预言狄拉克CP相位接近π/2或3π/2并可通过未来无中微子双贝塔衰变实验检验。 |
| [^312] | [FAR: Failure-Aware Retry for Test-Time Recovery and Continual Policy Improvement](https://arxiv.org/abs/2607.01111) | 提出故障感知重试框架FAR，通过故障对比偏好适应与轻量动作扰动让机器人在测试时从失败中学习并自主恢复任务，同时将成功恢复轨迹纳入训练实现持续策略改进，成功率平均提升17.6%。 |
| [^313] | [RocketPFN: Accurate Time Series Classification via In-Context Learning](https://arxiv.org/abs/2606.21786) | RocketPFN将随机卷积特征提取（Rocket）与预训练表格基础模型TabPFN v2.5的上下文内分类相结合，在无需针对目标数据集拟合任何参数的情况下，达到了与最强方法HC2相当的平均准确率，并显著优于MOMENT、Mantis等现有时间序列分类基础模型。 |
| [^314] | [Inverting the Bellman Equation: From $Q$-Values to World Models](https://arxiv.org/abs/2606.21173) | 本文打破了基于模型与免模型强化学习的传统界限，证明了基于价值的智能体在足够丰富的奖励函数集合上训练时会隐式编码唯一且准确的世界模型，并提出P-learning方法（Q-learning的逆过程）从智能体的Q值、策略和奖励中提取该环境模型。 |
| [^315] | [KATANA: A Fast, Low-Power Mapping of Kalman Filters onto Edge NPUs for Real-Time Tracking](https://arxiv.org/abs/2606.14992) | KATANA 提出了一种将 LKF/EKF 卡尔曼滤波器高效映射到边缘 NPU 上的方法，以实现满足实时性和低功耗约束的多目标跟踪状态估计。 |
| [^316] | [Bridging data-driven priors via the score function for posterior sampling -- Comparative review and experimental study](https://arxiv.org/abs/2606.14800) | 本文通过分数函数将贝叶斯逆问题中多种数据驱动先验（去噪正则化、归一化流先验、分数生成模型和凸脊正则化器）统一到同一框架下，使它们能够集成到同一后验采样算法中，并在图像修复、超分辨率及地质图像恢复任务中验证了其有效性。 |
| [^317] | [Online Pandora's Box for Contextual LLM Cascading](https://arxiv.org/abs/2606.07392) | 该论文提出了一种在线上下文潘多拉魔盒模型，用于LLM级联中的自适应查询和选择，通过直接建模预留索引而非完整分布，以应对输出介导的反馈结构。 |
| [^318] | [The Score Hamiltonian: Mapping Diffusion to Adiabatic Transport](https://arxiv.org/abs/2606.05217) | 该论文建立了退火朗之万采样与“分数哈密顿量”薛定谔算符基态绝热输运之间的精确对应，据此提出误差由分数匹配误差除以谱隙（即数据密度庞加莱常数倒数）控制的采样误差界，并设计了最小化追踪误差的绝热朗之万退火调度。 |
| [^319] | [Correcting Split Selection in Online Decision Trees via Anytime-Valid Inference](https://arxiv.org/abs/2605.31239) | 本文提出基于任意时点有效推断的方法来修正在线决策树的分裂选择，解决了传统霍夫丁树因使用数据依赖停止规则而导致固定样本统计保证失效、错误分裂概率可能趋近于1的问题，实现了在任意数据流（包括非平稳场景）下对错误分裂概率的有效控制。 |
| [^320] | [ESPO: Early-Stopping Proximal Policy Optimization](https://arxiv.org/abs/2605.29860) | ESPO通过仅复用采样中已计算的logits实时检测推理轨迹的失败征兆并提前终止展开，将截断轨迹视为带终止惩罚的失败状态并经GAE传播，从而在不需额外奖励模型或人工标注的情况下节省计算并降低估计噪声。 |
| [^321] | [From Context Distillation to Latent Memory Management: Selecting and Activating Distilled Memories](https://arxiv.org/abs/2605.28889) | 该论文将上下文蒸馏扩展为潜在记忆管理框架，通过缓存兼容的LoRA适配器存储文档记忆，结合外部检索、内部路由与Self-Gating机制来选择并激活记忆，在多数据集上持续优于top-1检索。 |
| [^322] | [Class Coverage Drives Low-Budget Label-Free Context Selection for Tabular Foundation Models](https://arxiv.org/abs/2605.27254) | 在极低标注预算下，无标签上下文选择器优于随机选择的关键在于类别覆盖度，而基于无监督先验拟合网络潜在空间贪心 K-Center 的 LUCoS 方法在 38 个分类数据集上显著超越了其他无标签选择器。 |
| [^323] | [An Interpretable CF-RL-TOPSIS Fusion Model for Skills-Aware Talent Recommendation](https://arxiv.org/abs/2605.24155) | 本研究提出了一种可解释的CF-RL-TOPSIS融合模型，通过整合协同过滤、强化学习和熵权TOPSIS三种方法进行技能感知的人才推荐，在两个公开ICT人才数据集上显著优于现有基准方法。 |
| [^324] | [Tracing the Emergence of Chirality in SMILES Translation Models](https://arxiv.org/abs/2605.09949) | 本文通过在2亿多个化合物上训练SMILES翻译模型并以密集检查点追踪训练过程，首次揭示了手性标记准确率在长时间平台期后突然“跳升”的可复现现象，并通过注意力动态与潜在空间几何分析证实手性学习主要由编码器驱动。 |
| [^325] | [Are Exponential Schedules Best on Average?](https://arxiv.org/abs/2605.09781) | 该论文研究了随机停止时间下的平均损失问题，表明当确定性调度需要在所有较大的时间期限下保持较小的平均损失时，合适的指数调度在平均意义上是最优的。 |
| [^326] | [Revisiting Mixture Policies in Entropy-Regularized Actor-Critic](https://arxiv.org/abs/2605.09157) | 本文提出边缘化重新参数化（MRP）估计器来解决混合策略缺乏低方差重新参数化技巧的问题，使熵正则化Actor-Critic算法中的混合策略显著优于基于似然比的方法，从而证明了混合策略在连续动作强化学习中的实用价值。 |
| [^327] | [StreamPhy: Streaming Inference of High-Dimensional Physical Dynamics via State Space Models](https://arxiv.org/abs/2605.07384) | StreamPhy是一个端到端流式推断框架，通过数据自适应观测编码器、支持内存高效在线更新的结构化状态空间模型和FT-FiLM连续场解码器，实现了从非规则稀疏测量中实时高效准确地推断高维多模态物理场的演化。 |
| [^328] | [Anon: Extrapolating Adaptivity Beyond SGD and Adam](https://arxiv.org/abs/2605.02317) | 该论文提出Anon优化器，突破了SGD与Adam之间0到1的插值限制，首次实现在整个实数范围内连续外推自适应参数（如CNN需要负自适应性、Transformer需要γ≥1），并通过增量延迟更新机制保证超界情形下的稳定收敛。 |
| [^329] | [TopoNTK: A Neural Tangent Kernel Theory of Higher-Order Learning](https://arxiv.org/abs/2605.01110) | 该论文提出了首个面向单纯形神经网络边信号的神经正切核理论TopoNTK，精确刻画了高阶交互如何影响训练稳定性与预测误差，并据此推导出一种直接优化可约简预测误差的新型损失函数。 |
| [^330] | [Starting Times for Identical Jobs Whose Memory Use Grows Until They End](https://arxiv.org/abs/2605.00528) | 该论文研究了内存占用随执行单调增长直至结束的同质作业调度问题，提出了按到达顺序、以前一作业名义时间加固定间隔启动作业的规则，并给出了在内存约束下对所有到达序列都可行的最短间隔的计算方法。 |
| [^331] | [Rewarding the Scientific Process: Process-Level Reward Modeling for Agentic Data Analysis](https://arxiv.org/abs/2604.24198) | 该论文提出DataPRM，一种环境感知的生成式过程奖励模型，能够作为主动验证器自主与环境交互以探测中间执行状态、发现数据分析智能体的静默错误，并通过反思感知的三元奖励机制避免错误惩罚合理的探索性行为。 |
| [^332] | [Mean Flow Policy Optimization](https://arxiv.org/abs/2604.14698) | 该论文提出用少步生成的MeanFlow流模型替代扩散模型作为强化学习策略表示，并通过最大熵软策略迭代解决动作似然评估与软策略改进两大难题，在大幅降低训练和推理开销的同时达到或超越扩散基线的性能。 |
| [^333] | [Nexus: Same Pretraining Loss, Better Downstream Generalization via Common Minima](https://arxiv.org/abs/2604.09258) | 论文提出Nexus优化器，通过在训练中最大化梯度相似性，促使模型收敛到各数据源的共同极小值点，从而在预训练损失相同的情况下显著提升下游泛化能力。 |
| [^334] | [Yau's Affine Normal Descent: Algorithmic Framework and Convergence Analysis](https://arxiv.org/abs/2603.28448) | 提出一种基于仿射微分几何中等仿射法线的几何优化框架YAND，其搜索方向在仿射变换下协变、对严格凸二次函数等价于牛顿方向（单步收敛），并对一般光滑（可非凸）目标结合线搜索实现了全局收敛。 |
| [^335] | [SEVerA: Verified Synthesis of Self-Evolving Agents](https://arxiv.org/abs/2603.25111) | 提出了SEVerA框架，通过形式化守护生成模型（FGGM）将自演化智能体代码生成形式化为受约束的学习问题，从而为自演化LLM智能体提供安全性和正确性的形式化保证。 |
| [^336] | [Structural Controllability of Large-Scale Hypergraphs](https://arxiv.org/abs/2603.19955) | 本文通过将超图动力学建模为多项式动力系统，将经典图论中的可达性与扩张概念扩展至超图，并借助可达无环子超图的分解方法，建立了大规模超图结构可控性的必要与充分条件。 |
| [^337] | [Temporal Straightening for Latent Planning](https://arxiv.org/abs/2603.12231) | 受人类感知拉直假说启发，提出通过曲率正则化器拉直JEPA世界模型中的潜在轨迹，使欧几里得距离更好地逼近测地距离，从而显著提升基于梯度的潜在规划的稳定性与成功率。 |
| [^338] | [SFed-LoRA: A Client-Size and Rank-Aware Scaling Law for the Stability of Linear Federated Low-Rank Adaptation](https://arxiv.org/abs/2603.08058) | 本文提出SFed-LoRA，通过统一的分析框架刻画线性联邦LoRA中适配器秩与聚合方式的交互作用，并推导出基于客户端数量与秩的最优缩放定律，从而稳定联邦微调过程并避免梯度坍塌。 |
| [^339] | [When Are Compositional Problems Learnable from Verifiable Rewards?](https://arxiv.org/abs/2602.07992) | 论文提出“任务优势比率”这一任务与模型的联合属性，证明它决定了自回归模型能否仅凭可验证的结果奖励（RLVR）高效学习组合性任务——优势存在时学习高效，缺失时则可能收敛到次优组合。 |
| [^340] | [Kimi K2.5: Visual Agentic Intelligence](https://arxiv.org/abs/2602.02276) | Kimi K2.5 通过文本-视觉联合预训练、零视觉 SFT 和联合强化学习实现两种模态的相互增强，并引入 Agent Swarm 并行智能体编排框架（较单智能体延迟降低至多 4.5 倍），在编程、视觉、推理和智能体任务上达到最先进水平。 |
| [^341] | [Quantum Generator Kernels](https://arxiv.org/abs/2602.00361) | 本文提出量子生成核（QGK），利用变分生成群的厄米生成元聚合来嵌入数据，取代固定门基特征映射，实现每量子比特高输入容量，且在多个基准上持续优于代表性方法。 |
| [^342] | [Enhance the Safety in Reinforcement Learning by ADRC Lagrangian Methods](https://arxiv.org/abs/2601.18142) | 提出利用自抗扰控制（ADRC）的ADRC-拉格朗日方法，统一框架涵盖经典和PID拉格朗日方法作为特例，将安全强化学习的安全违规减少高达74%、约束违规幅度减少89%、平均成本减少67%。 |
| [^343] | [Distribution-Guided and Constrained Quantum Machine Unlearning](https://arxiv.org/abs/2601.04413) | 该论文提出一种分布引导的量子机器遗忘框架，将遗忘建模为约束优化问题，通过由模型相似性统计导出的可调节目标分布与基于锚点的保留约束，在实现类别级遗忘的同时显式控制对保留模型行为的影响。 |
| [^344] | [QUASAR: An Evolutionary Algorithm to Accelerate High-Dimensional Numerical Optimization](https://arxiv.org/abs/2511.13843) | 本文提出QUASAR，一种受量子粒子启发的进化算法，通过概率性变异、基于排名的交叉率和渐近衰减重初始化三种机制改进差分进化，无需超参数调优即可在高维不可微优化问题中加速收敛，并在CEC2017基准测试中获得最佳总体排名。 |
| [^345] | [Efficient Swap Multicalibration of Elicitable Properties](https://arxiv.org/abs/2511.04907) | 本文将多重校准推广到交换多重校准，针对可引出性质在在线设置下提出了高效的算法，改进了先前低效算法所达到的 √T ℓ2-多重校准误差。 |
| [^346] | [3D-GSRD: 3D Molecular Graph Auto-Encoder with Selective Re-mask Decoding](https://arxiv.org/abs/2510.16780) | 提出3D-GSRD，通过选择性重掩码解码仅对三维相关信息重掩码并保留二维图结构，成功将重掩码解码从二维扩展至三维分子表示学习。 |
| [^347] | [MNO: Multiscale Neural Operator for 3D Computational Fluid Dynamics](https://arxiv.org/abs/2510.16071) | 提出多尺度神经算子MNO，通过全局、局部和逐点三个尺度的注意力模块显式分解信息，在高达30万点的三维非结构化点云流体动力学任务中以更高的计算效率实现优于现有方法的精度。 |
| [^348] | [SeMoBridge: A Semantic Modality Bridge for Intra-Modal Alignment in CLIP](https://arxiv.org/abs/2509.26036) | 提出SeMoBridge，一种轻量级的语义模态桥梁方法，通过将图像嵌入映射到文本模态来解决CLIP的模态内不对齐问题，从而提升少样本分类性能。 |
| [^349] | [SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse-Linear Attention](https://arxiv.org/abs/2509.24006) | 提出SLA，一种可训练的稀疏-线性注意力方法，通过将注意力权重分为关键、边缘和可忽略三类并分别施加O(N²)、O(N)计算和跳过处理，融合到单个GPU内核中，从而加速扩散Transformer模型。 |
| [^350] | [Optimal hypersurface decision trees](https://arxiv.org/abs/2509.12057) | 本文提出了首个能构建具有多项式超曲面分裂的全局最优决策树的算法，在给定训练集、固定内部节点数和可容许分裂规则的条件下，可针对基于预测的目标函数求出最优解。 |
| [^351] | [Lightweight Problem-Informed Customization of Deep Operator Networks](https://arxiv.org/abs/2509.01679) | 本文提出一种轻量级的问题信息驱动定制方法，通过对DeepONet分支-主干网络的信息输入位置进行小幅针对性修改，在保留原始架构简洁性的同时提升偏微分方程算子学习的性能。 |
| [^352] | [The Fourth State: Signed-Zero Ternary for Stable LLM Quantization (and More)](https://arxiv.org/abs/2508.05905) | 提出带符号零三值量化（SZT）这一2比特量化方法，可在前向传播无性能损失的情况下确定性地提供梯度信息，并可能比未量化方案具有更高的信息密度。 |
| [^353] | [Counterfactual optimization for fault mitigation in offshore wind turbines](https://arxiv.org/abs/2507.08849) | 该论文提出一种反事实优化框架，将单调XGBoost温度预测模型嵌入多周期混合整数规划，每小时利用新测量数据重新求解，为海上风电机组部件故障生成最小化发电损失的最优功率限制策略。 |
| [^354] | [Deep Learning-Based Breast Cancer Detection in Mammography: A Multi-Center Validation Study in Thai Population](https://arxiv.org/abs/2506.03177) | 本研究开发了一种基于改进EfficientNetV2-S架构与增强注意力机制的深度学习系统，用于乳腺X线摄影乳腺癌检测，并通过泰国人群的多中心数据集验证了其检测性能与跨医院泛化能力。 |
| [^355] | [Constrained Sliced Wasserstein Embedding](https://arxiv.org/abs/2506.02203) | 本文提出一种约束学习方法来优化切片 Wasserstein 距离的切片方向，通过对逐切片传输代价施加约束并采用基于梯度的原始-对偶训练，获得更具信息量的切片方向，从而减少所需切片数量并降低计算复杂度。 |
| [^356] | [Recent Developments in Computational Drug Discovery Based on Graph Neural Networks](https://arxiv.org/abs/2506.01302) | 本文系统综述了基于图神经网络的计算药物发现的最新进展，涵盖了分子生成、分子性质预测、药物-靶点相互作用预测和药物-药物相互作用预测等主要应用领域。 |
| [^357] | [Spectral-Inspired Neural Operator Learning with Limited Data and Unknown Physics](https://arxiv.org/abs/2505.21573) | 该论文提出了谱方法启发的神经算子SINO，无需显式PDE项，仅用5条轨迹即可学习未知物理系统的动力学，通过自动学习傅里叶乘子和非线性Π-块实现对微分算子的紧凑建模。 |
| [^358] | [SageAttention2++: A More Efficient Implementation of SageAttention2](https://arxiv.org/abs/2505.21136) | SageAttention2++ 通过采用以 FP16 累加的更快 FP8 矩阵乘法指令，在保持与 SageAttention2 相同精度的同时，相比 FlashAttention 实现了 3.9 倍加速，可有效加速语言、图像和视频生成模型且端到端损失可忽略。 |
| [^359] | [A new architecture of high-order deep neural networks that learn martingales](https://arxiv.org/abs/2505.03789) | 该论文提出了一种基于随机微分方程显式Runge-Kutta型高阶弱逼近算法的新型深度神经网络架构，可高效学习鞅并应用于金融衍生品定价问题。 |
| [^360] | [PQS-BFL: A Post-Quantum Secure Blockchain-Based Federated Learning Framework](https://arxiv.org/abs/2505.01866) | PQS-BFL框架将NIST后量子数字签名ML-DSA-65与以太坊智能合约相结合，为联邦学习提供抗量子攻击的客户端认证和链上可审计的更新记录，且在不影响模型准确率的前提下实现安全性提升。 |
| [^361] | [Standardization of Weighted Ranking Correlation Coefficients](https://arxiv.org/abs/2504.08428) | 本文提出了一个加权排序相关系数的通用标准化框架，利用蒙特卡洛采样和多项式回归估计分布参数，解决了加权方案破坏对称性导致独立期望值非零的问题，使零重新成为有效的参考基准。 |
| [^362] | [Taming Update Drift in Asynchronous Federated Learning via Orthogonal Calibration](https://arxiv.org/abs/2502.15940) | 提出正交校准框架OrthoFL，通过聚合全局更新的自适应移动平均并从客户端更新中投影去除全局偏移，解耦全局与局部学习进度，从而抑制异步联邦学习中的模型漂移。 |
| [^363] | [Certified Training with Branch-and-Bound for Lyapunov-stable Neural Control](https://arxiv.org/abs/2411.18235) | 本文提出CT-BaB认证训练框架，通过训练时分支定界技术动态划分困难输入区域并优化认证界，缩小训练与验证之间的差距，从而学习到可证明满足Lyapunov渐近稳定条件的神经控制器。 |
| [^364] | [TIGeR: Unifying Text-to-Image Generation and Retrieval with Large Multimodal Models](https://arxiv.org/abs/2406.05814) | 该论文提出TIGeR框架，首次利用单个大型多模态模型统一文本到图像的生成与检索任务，通过免训练的生成式检索方法和自主决策机制，自动为每个查询选择最优的图像获取方式。 |
| [^365] | [Principled RLHF from Heterogeneous Feedback via Personalization and Preference Aggregation](https://arxiv.org/abs/2405.00254) | 该论文针对人类偏好的固有异质性及反馈中的策略性行为，提出了基于个性化（表示学习和聚类）与偏好聚合的两类原则性RLHF框架。 |
| [^366] | [TimeSiam: A Pre-Training Framework for Siamese Time-Series Modeling](https://arxiv.org/abs/2402.02475) | TimeSiam是一种用于时间序列建模的预训练框架，通过使用Siamese网络和简单的数据增强方法，能够捕捉时间序列数据的内在时间相关性，并学习内部时序依赖的表示。 |
| [^367] | [Bayesian Detection of Mesoscale Structures in Pathway Data on Graphs](https://arxiv.org/abs/2301.11120) | 该论文提出了BHOG（贝叶斯高阶群组）方法，通过联合选择节点分组划分并对群组间高阶动态建模，能够在图的路径数据中检测传统一阶基线方法无法恢复的动态中尺度结构。 |
| [^368] | [A new approach to generalisation error of machine learning algorithms: Estimates and convergence.](http://arxiv.org/abs/2306.13784) | 本文提出了一种新的机器学习算法泛化误差的估计方法和收敛性分析，可以在不需要神经网络的任何假设下对误差进行估计，并只要求神经网络具有适当的逼近能力就可以将近似转化为目标函数f。 |
| [^369] | [TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis.](http://arxiv.org/abs/2210.02186) | TimesNet使用时间二维变化建模，将一维时间序列转换为基于多个周期的一组二维张量，从而使二维变化可以轻松地通过二维卷积核进行建模，可以用于广泛的时间序列分析任务。 |

# 详细

[^1]: 上下文内校准实现跨个体、任务与物种的通用运动解码

    In-context calibration enables universal motor decoding across individuals, tasks and species

    [https://arxiv.org/abs/2612.49156](https://arxiv.org/abs/2612.49156)

    本文提出PANEA运动解码器，通过上下文内估计与群体功能反演相结合，仅凭少量校准试验即可在无需微调或权重更新的情况下，实现跨个体、任务和物种的通用脑机接口运动解码。

    

    运动解码器将大脑活动转化为运动，然而被记录的神经群体在个体之间很少共享固定的对应关系，也无法随时间保持稳定。因此，即使是大型预训练运动解码器，当受试者、任务或会话发生变化时，仍需要进行微调或获取新的单元嵌入。在此，我们提出PANEA，一种无需微调即可跨物种泛化到新大脑的运动解码器。通过结合上下文内估计与群体功能反演，PANEA无需任何权重更新即可适应新的受试者。给定少量将神经活动与运动配对的校准试验，上下文内估计器为每个单元或通道独立推断出功能描述符。随后，时间解码器执行群体功能反演，将传入的神经活动与校准上下文相结合，在单次前向传播中预测连续运动。该模型仅在猕猴运动执行记录上预训练（摘要到此截断）。

    arXiv:2612.49156v1 Announce Type: cross  Abstract: Motor decoders translate brain activity into movement, yet recorded neural populations rarely share a fixed correspondence across individuals or remain stable over time. As a result, even large pretrained motor decoders require fine-tuning or new unit embeddings whenever a subject, task or session changes. Here we introduce PANEA, a motor decoder that generalizes to novel brains across species without fine-tuning. By combining in-context estimation with population functional inversion, PANEA adapts to new subjects without any weight updates. Given a few calibration trials pairing neural activity with movement, an in-context estimator infers a functional descriptor independently for each unit or channel. A temporal decoder then performs population functional inversion, combining incoming neural activity with the calibration context to predict continuous movement in a single forward pass. Pretrained solely on macaque motor-execution reco
    
[^2]: 基于权重空间的真实世界NeRF三维物体定位

    Weight-Space 3D Object Localization on Real-World NeRFs

    [https://arxiv.org/abs/2612.49149](https://arxiv.org/abs/2612.49149)

    该论文将权重空间学习扩展到真实世界NeRF场景的三维物体定位，通过直接从Tri-MipRF模型的三平面特征权重预测三维边界框，在大规模拟合的12,491个真实场景模型上取得了0.301的平均三维IoU。

    

    我们将权重空间学习扩展到真实场景中的三维物体定位任务。我们聚焦于基于三平面的NeRF（Tri-MipRF），因为它训练速度快、场景重建质量高，且所存储的轴对齐特征平面（mipmap）保留了空间局部性。经过适配的图像编码器可以利用这些mipmap，直接从隐式神经表示的权重中预测三维边界框。为了大规模研究这一方法，我们在真实世界的Objectron场景上拟合了12,491个Tri-MipRF模型。我们最佳的监督式权重空间读取器使用一个单独的、以ImageNet初始化的ResNet-50对每个特征平面进行编码，将三个嵌入向量与类别“查询”拼接在一起，并通过单一预测头输出边界框。在三个随机种子下，该方法在2,514个测试场景上达到了0.301±0.002的平均三维IoU，其中60.2%的预测IoU超过0.25，14.4%超过0.50。我们将这种直接读取方式与利用已拟合场本身的两种方法进行了比较。渲染并

    arXiv:2612.49149v1 Announce Type: cross  Abstract: We extend weight-space learning to 3D object localization in real-world scenes. We focus on a triplane-based NeRF (Tri-MipRF) because it trains quickly, reconstructs scenes with high quality, and stores axis-aligned feature planes (mipmaps) that preserve spatial locality. Adapted image-based encoders can use these mipmaps to predict 3D bounding boxes directly from the weights of the implicit neural representation. To study this at scale, we fit 12,491 Tri-MipRF models to real-world Objectron scenes. Our best supervised weight-space reader encodes each feature plane with a separate ImageNet-initialized ResNet-50, concatenates the three embeddings with a class "query", and predicts the box with a single head. Across three seeds it reaches $0.301\pm0.002$ mean 3D IoU on 2,514 test scenes, with 60.2% of predictions above 0.25 IoU and 14.4% above 0.50. We compare this direct readout with two ways of using the fitted field itself. Render-and
    
[^3]: 基于最近原型的引导与认证编辑

    Steering and certified editing with nearest prototypes

    [https://arxiv.org/abs/2612.49148](https://arxiv.org/abs/2612.49148)

    该论文提出一种基于最近原型的模型编辑与引导方法，通过存储带半径的原型点并仅在其附近施加编辑向量，无需训练半径即可认证未受影响提示的预测保持不变，从而在实现高效事实编辑（96% 改写问题成功率）的同时显著减少对无关回答的副作用。

    

    在语言模型中编辑某个事实，或引导其隐藏状态，可能会干扰本应保持不变的回答。我们通过在模型表示空间中存储少量点（称为原型）来限制这种干扰。为了编辑一个事实，我们为其主语存储若干点，并存储一个能引出新答案的向量。只有当某个文本的表示接近某个存储点时才添加该向量，且添加的是最近那个点的向量。每个点的半径等于它与最近的、预测不得改变的参考文本之间距离的一半，因此无需训练或调整半径。只需运行一次未编辑的模型，即可确定一次编辑会影响到哪些提示。所有其他提示都经过认证：除舍入误差外，其预测保持不变，因此只需对被影响到的提示进行新的测试。在完成 2,000 次 CounterFact 编辑后，Llama-3-8B-Instruct 在 96% 的改写问题上更倾向于新答案而非旧答案，而其在关于相关主语的问题上的得分仅下降约两个百分点。

    arXiv:2612.49148v1 Announce Type: cross  Abstract: Editing a fact in a language model, or steering its hidden states, can disturb answers that should stay the same. We limit this with a few stored points in the model's representation space, called prototypes. To edit a fact, we store points for its subject and a vector that brings out the new answer. A vector is added only where a text's representation comes close to a stored point, and it is the vector of the nearest one. Each point's radius is half its distance to the closest reference text whose predictions must not change, so no radius is trained or tuned. One run of the unedited model shows which prompts are reached by an edit. All others are certified: up to rounding, their predictions stay the same, so only the reached ones need a new test. After $2{,}000$ CounterFact edits, Llama-3-8B-Instruct prefers the new answer to the old one on $96\%$ of rephrased questions, and its score on questions about related subjects falls by two p
    
[^4]: Loocas：一个用于全球天气预报的灵巧小型循环神经网络

    Loocas: a skillful small looped neural network for global weather forecasting

    [https://arxiv.org/abs/2612.49145](https://arxiv.org/abs/2612.49145)

    Loocas通过在每步预报中让大气状态四次循环通过同一小组Transformer与卷积模块，仅用990万参数就实现了高精度全球天气预报，证明了权重复用可以替代堆叠层数来获得模型深度。

    

    数值天气预报模型通过反复应用相同的方程来预报大气。而学习型Transformer天气模型大多走了另一条提升技能的路径：它们堆叠更多层，每层拥有各自的权重，参数量已增长到数亿甚至数十亿。我们探究学习型模型是否也能通过复用来获得深度。在每一个预报步骤中，Loocas将大气状态四次通过相同的一小组模块：两个连接全球各地的Transformer模块，以及两个细化精细结构的卷积模块。它仅用990万参数即可在全球1.4度网格上预测69个变量。在受控实验中，以固定循环次数训练比随机抽取循环次数训练的误差低3%至5%。在同等参数规模下，循环模型比不共享权重的模型准确率约高2%。让循环同时在完整网格分辨率下运行进一步降低……（原文摘要在此处截断）

    arXiv:2612.49145v1 Announce Type: cross  Abstract: A numerical weather model forecasts the atmosphere by applying the same equations again and again. Learned transformer weather models have mostly taken another path to skill: they stack more layers, each with its own weights, and have grown to hundreds of millions or billions of parameters. We ask whether a learned model can also gain depth by reuse. In every forecast step, Loocas passes the state of the atmosphere four times through the same few blocks: two Transformer blocks that connect all places on the globe, and two convolutional blocks that refine the fine detail. It predicts 69 variables on a global 1.4{\deg} grid with only 9.9 million parameters. In controlled experiments, training the loop with a fixed number of passes gives 3 to 5% lower errors than drawing the number at random. At equal size, the looped model is about 2% more accurate than one without shared weights. Letting the loop also work at full grid resolution lowers
    
[^5]: FocusBranch 2：基于GPU的快速少像素鲁棒性验证

    FocusBranch 2: Fast Few-Pixel Robustness Verification on GPUs

    [https://arxiv.org/abs/2612.49125](https://arxiv.org/abs/2612.49125)

    FocusBranch 2通过GPU向量化的节点搜索（利用Apriori连接将复杂度从二次降至近似线性）和融合内核加速的节点定界，全面加速了少像素鲁棒性验证的每个阶段。

    

    改变几个像素就足以翻转图像分类器的预测结果。证明不存在这样的扰动是一个组合问题：即使只针对五个像素，一张MNIST图像也有超过10¹²组像素集合需要排除。FocusBranch通过分支定界法处理节点（即扰动图像的集合）来解决这一问题，并验证了比早期工具更多的实例。然而，其评估耗费了数百个GPU小时，仍有12%的实例未得到解决。我们提出了FocusBranch 2，这是一个经过重新工程化的实现，加速了验证过程的每个阶段。（1）在节点搜索方面，它在GPU上对覆盖块生成器进行了向量化，并使用Apriori连接来构建下一层的具体节点，将复杂度从二次降低到近似线性。（2）在节点定界方面，它使用两个融合内核，只需读取一次仿射边界的系数，其中一个用于ℓ0具体化……

    arXiv:2612.49125v1 Announce Type: new  Abstract: Changing a few pixels can be enough to flip an image classifier's prediction. Proving that no such perturbation exists is a combinatorial problem: even for five pixels, an MNIST image has over $10^{12}$ sets of pixels to rule out. FocusBranch tackles this problem by branch-and-bound over nodes, i.e., sets of perturbed images, and verifies more instances than earlier tools. However, its evaluation took hundreds of GPU-hours and still left 12% of the instances unresolved. We present FocusBranch 2, a re-engineered implementation that accelerates every stage of the verification process. (1) For searching nodes, it vectorizes the generator of covering blocks on the GPUs, and uses an Apriori join for building the next level of concrete nodes, which reduces the complexity from quadratic to almost linear. (2) For bounding nodes, it uses two fused kernels that read the coefficients of affine bounds only once, one for $\ell_0$ concretization and o
    
[^6]: 带噪声的奇偶性学习问题的最优内存下界

    An Optimal Memory Lower Bound for Learning Parity with Noise

    [https://arxiv.org/abs/2612.49123](https://arxiv.org/abs/2612.49123)

    本文证明了带噪声奇偶学习问题的内存下界猜想，即任何以至少 $2^{-n/200}$ 概率恢复未知向量的学习器都需要 $\Omega(n^2/\epsilon^2)$ 比特内存或 $2^{\Omega(n)}$ 个方程，且该下界在常数因子范围内是最优的。

    

    在奇偶性学习问题中，需要从关于未知向量 $x\in\mathbb{F}_2^n$ 的随机线性方程流中恢复该未知向量。在一篇开创性论文中，Raz（FOCS 2016）证明了任何学习器都需要 $\Omega(n^2)$ 比特的内存或 $2^{\Omega(n)}$ 个方程。Garg、Kothari、Liu 和 Raz（RANDOM 2021）研究了带噪声的奇偶性学习这一基本问题，其中每个方程以概率 $(1+\epsilon)/2$ 是正确的。他们证明了 $\Omega(n^2/\epsilon)$ 比特内存或 $2^{\Omega(n)}$ 个方程的下界，并猜想内存需求实际上应为 $\Omega(n^2/\epsilon^2)$。本文证明了这个猜想。具体而言，我们证明了对于所有 $0<\epsilon\le1$，任何以至少 $2^{-n/200}$ 的概率恢复 $x$ 的学习器都需要使用 $\Omega(n^2/\epsilon^2)$ 比特的内存或 $2^{\Omega(n)}$ 个方程。对于所有 $\epsilon\ge2^{-n/201}$，我们的内存下界在常数因子范围内是紧的。

    arXiv:2612.49123v1 Announce Type: cross  Abstract: In the parity learning problem, an unknown vector $x\in\mathbb{F}_2^n$ is to be recovered from a stream of random linear equations in $x$. In a seminal paper, Raz (FOCS 2016) proved that every learner requires $\Omega(n^2)$ bits of memory or $2^{\Omega(n)}$ equations. Garg, Kothari, Liu, and Raz (RANDOM 2021) considered the fundamental problem of learning parity with noise, where each equation is correct with probability $(1+\epsilon)/2$. They proved a lower bound of $\Omega(n^2/\epsilon)$ bits of memory or $2^{\Omega(n)}$ equations, and they conjectured that the memory requirement is in fact $\Omega(n^2/\epsilon^2)$.   We prove this conjecture. Specifically, we prove that for all $0<\epsilon\le1$, every learner that recovers $x$ with probability at least $2^{-n/200}$ uses $\Omega(n^2/\epsilon^2)$ bits of memory or $2^{\Omega(n)}$ equations. Our memory bound is tight up to a constant factor for all $\epsilon\ge2^{-n/201}$. Our method a
    
[^7]: GraphSim：基于图神经网络的刚体物理预测库

    GraphSim: A Library for GNN-based Rigid-Body Physics Prediction

    [https://arxiv.org/abs/2612.49119](https://arxiv.org/abs/2612.49119)

    GraphSim是一个统一的PyTorch库，它将多种GNN刚体物理预测模型整合到共享流程中，通过可互换的图构建与解码方法实现模型间的直接比较与基准测试，并支持面向机器人实际应用的批量仿真。

    

    图神经网络（GNN）模拟器通过将场景编码为由相互作用的网格或物体节点构成的图，并利用消息传递机制进行处理，从而预测相互接触的刚体物体的运动。这种“编码-处理-解码”流程被多个已发表的方法所共享，但它们仅以各自独立的代码库形式存在（前提是它们是公开可用的），这使得这些方法难以进行比较和基准测试。我们提出了GraphSim，这是一个PyTorch库，其中这些GNN模型共享一个统一的流程，并配备可互换的图构建方法和解码规范。因此，这些模型可以直接进行相互比较，并可作为新方法的基线。此外，该流程专为实际机器人应用场景中的批量仿真而设计，例如基于采样的模型预测控制（MPC）和滤波。GraphSim目前支持两类场景：重力作用下的碰撞刚体以及机器人接触丰富的操作任务。对于刚体下落场景，我们改编了Kubric MOVi数据集……（原文在此处截断）

    arXiv:2612.49119v1 Announce Type: cross  Abstract: Graph neural network (GNN) simulators predict the motion of rigid objects in contact by encoding a scene as a graph of interacting mesh or object nodes and processing it with message passing. This encode-process-decode pipeline is shared by several published methods, but only as separate codebases, if publicly available at all, which makes them hard to compare and benchmark. We present GraphSim, a PyTorch library in which these GNN models share one common pipeline with interchangeable graph building methods and decoding specifications. The models can therefore be directly compared and serve as baselines for new methods. Furthermore, the pipeline is designed for batched simulation in practical robotics use cases, such as sampling-based MPC and filtering. GraphSim currently supports two types of scenarios: colliding rigid objects under gravity and robotic contact-rich manipulation. For the rigid-fall scenario, we adapt the Kubric MOVi da
    
[^8]: QMimic：基于无模型离策略强化学习的简单快速人形运动跟踪

    QMimic: Simple and Fast Humanoid Motion Tracking with Model-Free Off-Policy Reinforcement Learning

    [https://arxiv.org/abs/2612.49114](https://arxiv.org/abs/2612.49114)

    QMimic采用无模型离策略强化学习，无需世界模型或模拟器梯度，在单个GPU上仅用10分钟即可训练出能跟踪12.9万个人形动作的单一策略，精度媲美基于世界模型的最先进方法。

    

    现在，一个能够跟踪超过10万个人形动作的单一策略可以在单个GPU上于几分钟内完成训练。大多数现有方法是通过学习到的世界模型或可微模拟器进行反向传播来实现的。在本报告中，我们证明了无模型离策略强化学习无需世界模型或模拟器梯度也能达到同样效果。我们提出了QMimic，它对近期的离策略方法HE-FastSAC进行了扩展，并使用了简化的动作采样器。在BONES-SEED数据集的129,514个动作上，QMimic在单个RTX 5090 GPU上仅用10分钟就学会了用模拟的Unitree G1机器人跟踪每一个动作。其精度与近期基于世界模型的方法MimicNow相当。

    arXiv:2612.49114v1 Announce Type: cross  Abstract: A single policy that tracks more than 100,000 humanoid motions can now be trained within minutes on a single GPU. Most existing methods do so by backpropagating through a learned world model or a differentiable simulator. In this report, we show that model-free off-policy reinforcement learning can do the same without a world model or simulator gradients. We present QMimic, which scales up HE-FastSAC, a recent off-policy method, and uses a simplified motion sampler. On the 129,514 motions of BONES-SEED, QMimic learns to track every motion with a simulated Unitree G1 in 10 minutes on one RTX 5090 GPU. Its accuracy is on par with that of MimicNow, a recent world-model-based method.
    
[^9]: 共享权重，不均衡遗忘：循环语言模型中的机器遗忘

    Shared Weights, Uneven Forgetting: Unlearning in Looped Language Models

    [https://arxiv.org/abs/2612.49111](https://arxiv.org/abs/2612.49111)

    该研究揭示了循环语言模型中因权重共享引发的跨循环知识迁移会导致机器遗忘在不同循环间不均衡（被遗忘的事实可通过改变循环次数被重新唤起），并提出了通过对选定循环的NPO损失取平均的LoopNPO方法，以在所有循环上实现一致的遗忘效果。

    

    循环语言模型通过反复应用一个Transformer层块来扩展测试时的计算。尽管各循环之间共享权重，我们发现模型可以通过运行更少或更多的循环，重新回忆起那些看似已被遗忘的事实。在TOFU数据集上，负偏好优化（NPO）在Ouro-2.6B模型中无论监督哪个循环都能诱导遗忘，但无法在全部四个循环中同时生效。即使我们仅在循环4注入并遗忘事实，其中部分事实在循环1中仍然可以被访问。我们在四种不同的遗忘目标以及所研究的五个模型家族中的四个里，都观察到跨循环的不均衡遗忘现象。这一现象同样延伸到预训练期间获得的知识。我们的对照实验表明，权重共享促进了跨循环的知识迁移。然而，在Ouro模型上，最终循环处的遗忘是随着更新块的连续多次应用而逐步累积的。我们提出了LoopNPO，该方法对选定循环上的NPO损失取平均。在Ouro-2.6B上，LoopNPO实现了……（摘要在此处截断）

    arXiv:2612.49111v1 Announce Type: cross  Abstract: Looped language models scale test-time computation by repeatedly applying a block of transformer layers. Despite weight sharing across loops, we find that a model can recall seemingly forgotten facts by running for fewer or more loops. On TOFU, negative preference optimization (NPO) induces forgetting at whichever loop we supervise in Ouro-2.6B, but not at all four loops. Even when we inject and unlearn facts only at loop 4, some remain accessible at loop 1. We observe uneven forgetting across loops with four different unlearning objectives and in four of the five model families we study. This phenomenon also extends to knowledge acquired during pretraining. Our controlled experiments show that weight sharing facilitates cross-loop transfer. However, on Ouro, forgetting at the final loop builds up over successive applications of the updated block. We propose LoopNPO, which averages NPO losses at selected loops. On Ouro-2.6B, LoopNPO ac
    
[^10]: 长上下文中学习何时遗忘

    Learning When to Forget at Long Contexts

    [https://arxiv.org/abs/2612.49109](https://arxiv.org/abs/2612.49109)

    本文提出查询相关衰减（QDecay），让每个查询在读取时动态决定衰减强度，从而自适应地在“偏向近期上下文的建模优势”与“保留远处信息的召回能力”之间取得平衡。

    

    基于衰减的位置编码（如ALiBi和FoX）通过降低远处标记的权重来偏向附近的标记。这种近因偏置有助于语言建模以及在超出训练长度时的外推，而基于旋转的编码（如RoPE）在这方面会失效。然而，这种偏置也导致模型遗忘远处信息，损害了长上下文中的召回能力。在另一个极端，完全移除位置编码（NoPE）使每个标记都可被访问，但没有任何近因偏置时语言建模会受损。这两种方法都无法适合每一个查询标记：有些查询需要局部上下文，有些则需要远处信息。既然注意力机制本身已经在缓存中保留了所有过去的标记，那么每个查询都可以在读取时自行设定衰减强度。为此，我们提出了查询相关衰减（Query-Dependent Decay, QDecay），一个为每个查询设置衰减强度的控制器：可以保留衰减以偏向最近的标记，也可以完全移除衰减以恢复NoPE的行为。应用于ALiBi时，QDecay在保持困惑度的同时提升了长上下文的召回能力。

    arXiv:2612.49109v1 Announce Type: new  Abstract: Decay-based position encodings such as ALiBi and FoX favor nearby tokens by down-weighting distant ones. This recency bias aids language modeling and extrapolation beyond the training length, where rotation-based encodings such as RoPE fail. However, this bias also makes the model forget distant information, hurting recall at long contexts. At the other extreme, removing the position encoding entirely (NoPE) keeps every token reachable, but without any recency bias language modeling suffers. Neither approach suits every query token: some need local context, others need distant information. Since attention keeps every past token in the cache already, each query could set its own decay at read time. To do just that, we introduce Query-Dependent Decay (QDecay), a controller that sets the strength of the decay for each query: keeping it to favor recent tokens, or removing it entirely to recover NoPE. Applied to ALiBi, QDecay keeps perplexity
    
[^11]: 当负载均衡损失奖励“死”专家时：Switch路由的尖锐全局几何

    When a Load-Balancing Loss Rewards Dead Experts: Sharp Global Geometry of Switch Routing

    [https://arxiv.org/abs/2612.49105](https://arxiv.org/abs/2612.49105)

    本文证明 Switch 负载均衡损失的最小值并非普遍认为的 1，其精确下确界为 4/N（N≥3），且该下界在约一半专家被闲置的“半死”路由配置下逼近，说明该损失实际上会奖励“死”专家。

    

    Top-1 专家混合路由器通常采用 Switch 辅助损失 $L_{\rm sw}=N\sum_i f_iP_i$ 进行正则化，该损失将硬专家频率 $f$ 与平均软路由概率 $P$ 耦合在一起。人们普遍认为该损失在均匀路由下取得最小值 1。我们证明这一说法是错误的。我们证明了其尖锐下确界为 $\inf L_{\rm sw}=\frac{N}{\lfloor(N+1)^2/4\rfloor}=\frac{4+o(1)}{N}$（$N\geq3$）。该下界可通过将所有 token 均匀地路由到大约一半的专家上、使其余专家闲置来逼近。对每个 token 而言，其路由概率趋近于在被分配的专家与所有未使用专家上的均匀分布，且被分配的专家仍保持为唯一的 top-1 选择。我们刻画了所有极值硬负载，并证明当损失趋近其下确界时，硬负载向量必然趋近于这一“半死”族。我们还构造了损失下降而专家分配与……（原文在此处截断）的情形。

    arXiv:2612.49105v1 Announce Type: new  Abstract: Top-1 mixture-of-experts routers are commonly regularized by the Switch auxiliary loss $L_{\rm sw}=N\sum_i f_iP_i$, which couples hard expert frequencies $f$ with mean soft routing probabilities $P$. It is widely believed that the loss attains its minimum value of 1 under uniform routing. We show that this claim is false. We prove the sharp infimum $\inf L_{\rm sw}=\frac{N}{\lfloor(N+1)^2/4\rfloor}=\frac{4+o(1)}{N}\quad(N\geq3)$. The bound is approached by routing all tokens evenly among roughly half the experts, leaving the rest unused. For each token, the routing probabilities approach a uniform distribution over its assigned expert and all unused experts, with the assigned expert remaining the unique top-1 choice. We characterize all extremal hard loads and prove that hard-load vectors must approach this half-dead family as the loss approaches its infimum. We also construct cases where the loss decreases while expert assignments and r
    
[^12]: 面向标签分布学习的多尺度标签流形

    Multiscale Label Manifolds for Label Distribution Learning

    [https://arxiv.org/abs/2612.49103](https://arxiv.org/abs/2612.49103)

    该论文提出 CFM-LDM，通过粒球层次结构将标签分布分解为正交的多尺度分量，并在每个尺度上学习独立的标签流形，从而解决标签间相关性在不同粒度样本群体间发生偏移或反转的问题。

    

    标签相关性在标签分布学习（LDL）中被广泛利用，然而两个标签之间的关系在不同样本大类与更细的子群体之间可能发生偏移甚至反转。拟合原始标签分布的标准标签流形无法区分这些模式，因为较大的组间变化会主导组内偏差。我们提出了由粗到细的多尺度标签分布流形（CFM-LDM）。利用粒球层次结构，CFM-LDM 将观测到的标签分布分解为正交的尺度分量，从粗略的组均值到逐步精细的偏差，并在每个尺度上估计一个独立的标签流形。直接将这些流形应用于嵌套的组均值或完整预测会引入跨尺度重叠——由于每个更精细的组均值仍包含所有更粗尺度的分量，即使标签关系相反，精细尺度的流形也会对这些分量施加冗余惩罚。CFM

    arXiv:2612.49103v1 Announce Type: new  Abstract: Label correlations are widely exploited in label distribution learning (LDL), yet the relationship between two labels can shift or even invert between broad sample groups and finer subgroups. Standard label manifolds fitted to raw label distributions cannot separate these patterns because larger between-group variations dominate within-group deviations. We propose Coarse-to-Fine Multiscale Label Distribution Manifolds (CFM-LDM). Using a granular-ball hierarchy, CFM-LDM decomposes observed label distributions into orthogonal scale components, from coarse group means to progressively finer deviations, and estimates a distinct label manifold at each scale. Applying these manifolds directly to nested group-mean or full predictions introduces cross-scale overlap. Because each finer group mean still contains all coarser components, finer-scale manifolds impose redundant penalties on those components even under opposing label relationships. CFM
    
[^13]: Meta-Rubrics：在部署时学习发现评分准则以实现高效任务适应

    Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation

    [https://arxiv.org/abs/2612.49083](https://arxiv.org/abs/2612.49083)

    提出 Meta-Rubrics 框架，使 LLM 智能体能够在部署时仅凭少量环境交互自动发现以自然语言评分准则表示的奖励函数，从而在没有任务特定评估器的开放式任务中实现高效的策略适应。

    

    大语言模型（LLM）智能体越来越多地被部署在开放式环境中，在这类环境中任务目标定义不明确，且没有任务特定的评估器可用。强化学习（RL）和推理时搜索在数学和编码等可验证领域带来了重大进展，但这些进展依赖于验证-生成（VG）差距：即检查一个解决方案比生成一个解决方案更容易。然而，在开放式任务中，这种差距无法被默认存在，因为验证器必须首先推断什么才算成功。由此引出一个核心问题：智能体能否在部署时通过少量环境交互来构建或扩大这种差距，并利用它来辅助策略适应？我们将该问题形式化为一个奖励发现设定，并提出一个名为 Meta-Rubrics 的框架，该框架推断出一个以自然语言评分准则形式表示的奖励函数，能够在部署时准确分配信用以引导策略行为……

    arXiv:2612.49083v1 Announce Type: cross  Abstract: Large language model (LLM) agents are increasingly deployed in open-ended environments where task objectives are under-specified and no task-specific evaluator is available. Reinforcement learning (RL) and inference-time search have driven major gains in verifiable domains such as math and coding, but these gains rely on a verification-generation (VG) gap: checking a solution is easier than producing one. In open-ended tasks, however, this gap cannot be assumed, because a verifier must first infer what constitutes success. This raises a central question: can an agent construct or widen such a gap at deployment time from a small amount of environment interaction and use this gap to aid policy adaptation? We formulate this as a reward discovery setting and propose a framework, Meta-Rubrics, which infers a reward function, represented as a natural-language rubric, which can accurately assign credit to guide policy behavior at deployment t
    
[^14]: CD-Spec：面向连续扩散语言模型的无损跨块自推测解码

    CD-Spec: Lossless Cross-Block Self-Speculative Decoding for Continuous Diffusion Language Models

    [https://arxiv.org/abs/2612.49068](https://arxiv.org/abs/2612.49068)

    提出无需训练且无损的跨块自推测解码方法 CD-Spec，将块的早期中间预测作为临时前缀，在单次前向传播中同时推进当前块和未来多个块的生成，在不牺牲生成质量的前提下大幅加速连续扩散语言模型的分块解码。

    

    连续扩散与流语言模型（CDLMs）通过迭代式双向细化，在推理、编程和指令遵循任务上取得了出色表现。然而，在分块生成过程中，必须等待每个块完成全部 T 个细化步骤后才能开始下一个块，这限制了解码速度；而跳过步骤或更改采样器的捷径方法则可能损害生成质量。我们发现，一个块的中间预测 token 序列往往在第 T 步之前就与其最终输出高度一致，即使其连续状态仍在持续演化。为此，我们提出了一种无需训练、算法上无损的跨块自推测轨迹流水线 CD-Spec，它将这些中间预测作为临时前缀，在单次打包的前向传播中同时推进当前活动块和后续一系列未来块的生成。对于早期块仅通过已确定的离散 token 影响后续块的模型，通过确认临时前缀……（原文摘要在此处被截断）

    arXiv:2612.49068v1 Announce Type: new  Abstract: Continuous diffusion and flow language models (CDLMs) achieve strong reasoning, coding, and instruction-following performance through iterative bidirectional refinement. However, in blockwise generation, waiting for each block to finish all $T$ refinement steps before starting the next limits decoding speed, while shortcuts that skip steps or alter the sampler can compromise generation quality. We find that a block's interim predicted token sequence often matches its final output well before step $T$, even as its continuous state continues to evolve. We propose a training-free, algorithmically lossless cross-block self-speculative trajectory pipeline, CD-Spec, that uses these interim predictions as provisional prefixes to advance the active block and a cascade of future blocks together in one packed forward pass. For models where earlier blocks influence later ones solely through committed discrete tokens, confirming provisional prefixes
    
[^15]: FinReason Cup中的可执行金融推理：程序归纳与基于规则的审计验证

    Executable Financial Reasoning in the FinReason Cup: Program Induction and Rule-Based Audit Verification

    [https://arxiv.org/abs/2612.49058](https://arxiv.org/abs/2612.49058)

    该论文提出了一个预测时不依赖任何语言模型的可执行金融推理流水线，通过模板识别、从已解答实例归纳精确算术程序以及基于规则的审计验证，在IEEE BigData 2026 FinReason Cup中完全匹配了练习集和580个排行榜案例的所有答案与推理步骤。

    

    模板生成的推理基准可以在每个问题中直接说明其期望的计算方式。我们为这类基准提出了一个在预测阶段不调用任何语言模型的可执行推理流水线。该流水线通过数字掩码后的文本识别每个问题所对应的模板，从已发布的已解答实例中归纳出精确算术程序，仅保留能够重现所有已发布金标准值的组件，并在未标注样本上对照所述计算的参考程序来检验这些组件。对于未发布的模板，则采用由AI辅助转录并经作者审核的程序；而基于公开数据质量规则构建的审计案例，则通过直接执行这些规则来作答。在IEEE BigData 2026的FinReason Cup竞赛中，该流水线在样本内练习集以及580个金标准保密的排行榜案例上完全匹配了每一个最终答案和推理步骤，官方Task 1测试评分在27个参赛者中排名第四，并列……

    arXiv:2612.49058v1 Announce Type: cross  Abstract: Template-generated reasoning benchmarks can state in each question the calculation it expects. We present an executable-reasoning pipeline for such benchmarks that calls no language model at prediction time. It identifies each question's template from its number-masked text, induces an exact-arithmetic program from the released solved instances, ships only components that reproduce every released gold value, and checks components on unlabelled draws against reference programs for the stated calculation. Unreleased templates receive programs transcribed with AI assistance and reviewed by the author, and audit cases built on public data-quality rules are answered by executing those rules. In the FinReason Cup at IEEE BigData 2026, the pipeline matches every final answer and reasoning step of the in-sample practice split and 580 leaderboard cases whose gold is withheld, and official Task 1 test scoring ranks it fourth of 27, tied for the 
    
[^16]: 基于经验测度的学习：具有普适性保证的实用Transformer

    Learning with empirical measures: practical transformers with universality guarantees

    [https://arxiv.org/abs/2612.49054](https://arxiv.org/abs/2612.49054)

    提出分位数Transformer，利用次序统计量将经验测度编码为有限维令牌，在显著降低计算成本的同时，首次为经验测度学习建立了普适逼近理论保证。

    

    我们提出了分位数Transformer（Quantile Transformer），这是一种基于Transformer架构、用于处理经验测度学习任务的方法。该架构缓解了现有Transformer层在处理此类任务时的计算负担——现有方法要么需要所有粒子间的全对全交互，要么依赖代价高昂的最优传输子程序。对于定义在 $\mathbb R$ 上的测度，我们将每个经验测度编码为由次序统计量导出的有限维令牌（token），并对紧致分布类上的连续映射建立了普适逼近保证。对于定义在 $\mathbb R^d$ 上的测度，我们利用有限个一维投影，将上述构造方法和普适性结果推广到了椭圆分布的紧致类上。初步的合成实验在学习性能和计算效率两方面验证了该方法的有效性。

    arXiv:2612.49054v1 Announce Type: new  Abstract: We propose the Quantile Transformer, a transformer-based architecture for learning with empirical measures. This architecture alleviates the computational burden of existing transformer layers for this task, which either require all-to-all particle interactions or rely on expensive optimal transport subprocedures. For measures on $\mathbb R$, we encode each empirical measure as a finite-dimensional token derived from order statistics and establish universal approximation guarantees for continuous maps on compact classes. For measures on $\mathbb R^d$, we extend both the construction and the universality result to compact classes of elliptical distributions using finitely many one-dimensional projections. Preliminary synthetic experiments validate our approach in terms of both learning performance and computational efficiency.
    
[^17]: AGAM：面向深度学习优化的对齐门控动量方法

    AGAM: Alignment-Gated Momentum For Deep Learning Optimization

    [https://arxiv.org/abs/2612.49043](https://arxiv.org/abs/2612.49043)

    提出了一种即插即用的对齐门控机制AGAM，当历史动量与当前梯度不对齐时自适应地衰减动量贡献，可无缝应用于SGDM、AdamW和Lion等优化器，且几乎没有计算开销、无需额外超参数。

    

    arXiv:2612.49043v1 公告类型：新论文。摘要：基于动量的优化器是现代深度学习训练的基石，它们依靠累积的历史梯度来提供可靠的下降方向。然而在实践中，局部损失几何结构的变化和迷你批次的噪声常常违背这一假设，导致优化器提出的更新方向与当前梯度不对齐。我们提出AGAM，这是一种保持状态的即插即用门控机制，适用于基于动量的优化器，仅需两行代码修改即可实现，计算开销极小且无需额外超参数。AGAM通过逐张量、对齐自适应的门控系数，瞬时衰减历史动量的贡献。我们将AGAM与SGDM、AdamW和Lion相结合进行实例化，刻画了它们与拟双曲优化的精确关系，并为AGAM-SGD建立了紧致的下降保证。在ResNet图像分类、MAE ViT预训练以及大语言模型微调等任务的实证评估中……

    arXiv:2612.49043v1 Announce Type: new  Abstract: Momentum-based optimizers underpin modern deep learning training, relying on accumulated past gradients to provide a reliable descent direction. In practice, however, changing local loss geometry and mini-batch noise routinely violate this assumption, causing an optimizer's proposed update direction to become misaligned with the current gradient. We introduce AGAM, a state-preserving, drop-in gating mechanism for momentum-based optimizers, implemented as a two-line modification with minimal computational overhead and no additional hyperparameters. AGAM transiently attenuates the contribution of historical momentum via a tensor-wise, alignment-adaptive gating coefficient. We instantiate AGAM with SGDM, AdamW, and Lion, characterize their exact relationship to quasihyperbolic optimization, and establish a sharp descent certificate for AGAM-SGD. Empirical evaluations across ResNet image classification, MAE ViT pre-training, and LLM fine tun
    
[^18]: 面向大模型评判者的重校准路由：在预算约束下优化分类指标

    Recalibrated Routing for LLM Judges: Optimizing Classification Metrics On A Budget

    [https://arxiv.org/abs/2612.49041](https://arxiv.org/abs/2612.49041)

    本文提出ReCal-Route框架，通过将路由问题表述为混合整数线性规划并引入事后重校准机制，直接优化大模型评判路由中用户指定的分类指标，同时提供理论遗憾界保证。

    

    在大模型作为评判者的研究中，路由至关重要，因为它能以经济高效的方式结合具有不同比较优势的模型。在实践中，这类路由器的性能通常使用可解释的分类指标来衡量，例如精确率、召回率和F1分数；然而，现有方法通常优化的是平均代理质量形式的目标函数，而这些目标未必与实际部署时使用的分类指标保持一致。在本文中，我们提出了ReCal-Route，这是一个预算感知框架，能够直接优化用户指定的分类指标。特别地，我们采用准线性表示方法，将路由问题表述为带有讨厌参数的混合整数线性规划。此外，我们引入了一种事后重校准机制，利用返回的预测结果进一步改进决策，而无需额外的模型调用。在理论保证方面，我们推导出了关于概率和截断估计误差的遗憾界。我们将该方法应用于……

    arXiv:2612.49041v1 Announce Type: new  Abstract: Routing is important in LLM-as-a-judge research because it combines models with different comparative strengths in a cost-effective manner. In practice, performance of such routers is often measured using interpretable classification metrics such as precision, recall, and F1 score; however, existing methods typically optimize objectives in the form of average proxy quality that need not align with these deployment metrics. In this paper, we develop ReCal-Route, a budget-aware framework that directly optimizes the user-specified classification metric. In particular, we use a quasi-linear representation to formulate routing as a mixed-integer linear program with nuisance parameters. Furthermore, we introduce a post-call recalibration that uses the returned prediction to further improve decisions without additional model calls. For theoretical guarantees, we derive regret bounds in terms of probability and cutoff estimation error. We apply 
    
[^19]: 1-Lipschitz 神经网络的深度下界

    Depth Bounds for 1-Lipschitz Neural Networks

    [https://arxiv.org/abs/2612.49038](https://arxiv.org/abs/2612.49038)

    该论文首次证明了在谱范数约束下，使用逐元素单调激活函数（如 ReLU）的网络若要达到接近最优的认证半径，其深度必须为 Ω(1/ε)，而 MaxMin、N-激活及残差/三明治结构中的 ReLU 只需固定深度即可。

    

    采用谱范数约束权重的神经网络能够提供认证半径。在这一约束下，ReLU 网络和 MaxMin 网络是 1-Lipschitz 函数的通用逼近器，但它们在给定误差下的最小深度此前尚未被确定。我们证明，如果一个二分类器的决策边界满足一个温和的假设且不是超平面，那么使用逐元素单调激活函数、并预测相同类别标签的网络，无论其宽度如何，都需要 Ω(1/ε) 的深度，才能在足够大的球内的每个输入点上提供由输出幅度给出的认证半径，使其与最大可能认证半径之差不超过 ε。对于两条平行超平面的情形，我们确定了这类激活函数所对应的精确最小深度，且该深度可由 ReLU 达到。相比之下，MaxMin、N-激活函数，以及置于残差块或三明治层中的 ReLU 只需要固定深度或与误...（摘要在此处被截断）

    arXiv:2612.49038v1 Announce Type: new  Abstract: Neural networks with spectral-norm-constrained weights provide certified radii. Under this constraint, ReLU networks and MaxMin networks are universal approximators of $1$-Lipschitz functions, but their minimum depth for a given error has not been determined. We prove that, if the decision boundary of a binary classifier satisfies a mild assumption and is not a hyperplane, networks with elementwise monotone activation functions that predict the same classes require a depth of $\Omega(1/\varepsilon)$, regardless of their width, to provide at every input in a sufficiently large ball a certified radius, given by the magnitude of the output, that differs from the largest one by at most $\varepsilon$. For two parallel hyperplanes, we determine the exact minimum depth for these activation functions, which is attained by ReLU. In contrast, MaxMin, the N-activation, and ReLU in residual blocks or sandwich layers require only a fixed depth or a d
    
[^20]: 面向结构化在线学习的各向异性高斯扰动领导者跟随算法

    Anisotropic Gaussian Follow-the-Perturbed-Leader for Structured Online Learning

    [https://arxiv.org/abs/2612.49037](https://arxiv.org/abs/2612.49037)

    提出了任意协方差高斯 FTPL 的遗憾界（基于协方差与动作集、奖励集兼容性的新度量），证明各向异性 FTPL 在最大匹配等结构化在线学习问题中达到极小极大遗憾率，而独立同分布扰动 FTPL 的最坏情况遗憾严格更差。

    

    在动作集合为 $\mathbb{R}^d$ 中的有限集且奖励为线性的在线学习中，扰动领导者跟随算法（FTPL）具有预言机高效性，每轮只需一次线性优化，但其遗憾界目前主要在扰动各坐标相互独立的情形下才被充分理解。我们针对具有任意协方差的高斯 FTPL 给出了一个遗憾上界，该界通过一种新颖的度量来刻画协方差与动作集及奖励集之间的相互兼容性。利用该界，我们证明：对于在 $2m+1$ 个顶点的完全图上求最大匹配、且奖励主要由顶点取值决定的问题，各向异性 FTPL 能够达到极小极大遗憾率 $\Theta(\sqrt{T\log m})$，而任何采用预定方差序列的独立同分布高斯 FTPL 的最坏情况遗憾为 $\Omega(\sqrt{T m \sqrt{\log m}})$。对于独立同分布的高斯扰动，我们的界恢复了具有一般动作集的结构化在线学习中已知最优的 FTPL 速率。

    arXiv:2612.49037v1 Announce Type: new  Abstract: In online learning with a finite set of actions in $\mathbb{R}^d$ and linear rewards, follow-the-perturbed-leader (FTPL) is oracle-efficient, requiring a single linear optimisation per round, but its regret is well understood mainly when the perturbations are independent across coordinates. We present a regret bound for Gaussian FTPL with an arbitrary covariance, in terms of a novel measure of the mutual compatibility of the covariance and the action and reward sets. Using our bound, we show that for maximum matchings of the complete graph on $2m+1$ vertices with rewards determined predominantly by vertex values, anisotropic FTPL achieves the minimax regret rate $\Theta(\sqrt{T\log m})$, while IID Gaussian FTPL with any predetermined sequence of variances has worst-case regret $\Omega(\sqrt{T m \sqrt{ \log m}})$. For IID Gaussian perturbations, our bound recovers the best known FTPL rates for structured online learning with general actio
    
[^21]: 定位并非修复：对小型语言模型回答医学考试问题中针对性低秩编辑的预注册测试

    Locating is not repairing: A pre-registered test of targeted low-rank edits in small language models answering medical examination questions

    [https://arxiv.org/abs/2612.49036](https://arxiv.org/abs/2612.49036)

    一项预注册实验表明，在小型语言模型上针对定位层施加的低秩编辑，在提升医学考试问答能力方面并不优于随机位置施加的相同编辑。

    

    可解释性方法能够识别语言模型中某行为所依赖的部分，而参数高效方法可以通过仅训练少量权重来修改模型。两者结合暗示了一种“先定位、后修复”的策略：找到任务所需的部分，然后只编辑这些部分。我们测试了这种策略是否优于将相同的编辑随机放置。我们使用两个小型开源基础模型（Qwen2.5-1.5B 和 SmolLM2-1.7B）以及来自 MedQA 医学执照考试数据集的四选项问题，在训练任何编辑之前预先注册了所有假设、决策规则和停止规则。通过均值消融定位相关层，并在留出的 MedQA 和 MedMCQA 问题上进行了验证。随后，使用 300 个带标签的问题在定位到的权重矩阵上训练可逆的低秩编辑，并与在随机选择层上施加的相同编辑进行比较，对照了测得约为两个准确率百分点的噪声底线。定位并没……（原文摘要在此处截断）

    arXiv:2612.49036v1 Announce Type: new  Abstract: Interpretability methods can identify the parts of a language model that a behaviour depends on, and parameter-efficient methods can change a model by training a small number of weights. Together they suggest a "locate, then repair" strategy: find the parts that a task needs, then edit only those. We tested whether this strategy outperforms the same edit placed at random. Using two small open base models, Qwen2.5-1.5B and SmolLM2-1.7B, and four-option questions from the MedQA medical licensing examination dataset, we pre-registered every hypothesis, decision rule and stopping rule before any edit was trained. Layers were located by mean-ablation and confirmed on held-out MedQA and MedMCQA questions. Reversible low-rank edits were then trained on the located weight matrix using 300 labelled questions and compared with identical edits at randomly chosen layers, against a measured noise floor of about two accuracy points. Localization did n
    
[^22]: 三个比特足矣：键值缓存的无训练变换编码

    Three Bits Are Enough: Training-Free Transform Coding of the Key-Value Cache

    [https://arxiv.org/abs/2612.49014](https://arxiv.org/abs/2612.49014)

    FaP 是一种无需训练的 KV 缓存变换编码方法，通过为不同类型的 token 学习多个主成分基、在 RoPE 兼容坐标下编码键，并利用拉格朗日规则为每个系数自适应分配 0 至 8 比特，从而大幅压缩长上下文推理中 KV 缓存的内存占用。

    

    键值（KV）缓存在长上下文推理中占据主要内存开销，并且越来越多地跨内存层级进行存储和共享。我们提出了 FaP，一种无需训练的 KV 缓存变换编码器。不同类型的 token（例如注意力汇聚点、分隔符和普通内容）具有不同的统计特性，因此没有任何单一的基能够适用于所有 token。因此，该编码器在每一层学习若干主成分基，并在其中为每个 token 选择表示误差最小的那个基来进行编码。键在与旋转位置编码（RoPE）兼容的坐标系中进行编码，并根据查询对每个方向的使用程度进行加权。FaP 随后为每个系数分配 0 到 8 比特之间的位宽，选择在比特预算内使实测失真最小的分配方案（拉格朗日规则），并将所有元数据的开销计入该预算。我们在相同的预填充、校准数据和比特核算条件下，将其与五种已发表的方法进行比较。该方法...

    arXiv:2612.49014v1 Announce Type: cross  Abstract: The key-value (KV) cache dominates the memory of long-context inference and is increasingly stored and shared across memory tiers. We present FaP, a training-free transform coder for the KV cache. Tokens of different kinds, such as attention sinks, delimiters and ordinary content, have different statistics, so no single basis suits them all. The coder therefore learns several principal-component bases per layer and codes each token in the one that represents it with the least error. Keys are coded in coordinates compatible with the rotary position embedding (RoPE) and weighted by how much the queries use each direction. FaP then gives each coefficient between 0 and 8 bits, choosing the split that minimises the measured distortion within the bit budget (a Lagrangian rule), and charges every piece of metadata to that budget. We compare it with five published methods under the same prefill, calibration data and bit accounting. The recipe 
    
[^23]: 基于功能扰动响应的因果启发学习用于人类癌症合成致死性预测

    Causality-Inspired Learning for Synthetic Lethality Prediction in Human Cancers via Functional Perturbation Responses

    [https://arxiv.org/abs/2612.49010](https://arxiv.org/abs/2612.49010)

    该论文提出了一种因果启发的预测方法CRP4SL，通过从基因扰动响应中推导Boole–Fréchet下界并进行细化与传播，从而更准确地区分人类癌症中隐含的合成致死基因对与非SL基因对。

    

    合成致死性（Synthetic Lethality, SL）是一种有前景的靶向癌症治疗策略，但实验筛选成本高昂，且SL注释仍不完整，使得现有预测方法难以区分隐含的SL基因对与非SL基因对。我们采用因果视角，从单基因和双基因扰动响应中推导出一个有效且不依赖分布假设的Boole–Fréchet（BF）下界，用于估计基因对的SL概率，从而帮助区分部分隐含的SL对与真正的非SL对。然而，即使是真正的SL对，这一保守下界也可能为零或接近于零，限制了其区分SL对与非SL对的能力。因此，我们提出了CRP4SL（因果启发的合成致死性细化与传播方法）。CRP4SL首先通过结合响应监督、双阈值间隔损失和正则化项来细化基于BF的分数。该间隔损失鼓励已知……（摘要在此处被截断）

    arXiv:2612.49010v1 Announce Type: new  Abstract: Synthetic lethality (SL) is a promising strategy for targeted cancer therapy, but experimental screening is costly and SL annotations remain incomplete, making it difficult for existing prediction methods to distinguish hidden SL pairs from non-SL ones. We adopt a causal perspective to derive a valid and distribution-free Boole--Fr\'echet (BF) lower bound on the SL probability of a gene pair from single- and double-gene perturbation responses, thereby helping distinguish some hidden SL pairs from genuine non-SL pairs. However, this conservative bound can be zero or nearly zero even for true SL pairs, limiting its ability to distinguish them from non-SL pairs. We therefore propose CRP4SL (Causality-inspired Refinement and Propagation for Synthetic Lethality). CRP4SL first refines BF-based scores by combining response supervision, a dual-threshold margin loss, and a regularization term. The margin loss encourages positive scores for known 
    
[^24]: 辅助与康复机器人中的跨层协同智能——一个面向未来的视角

    Cross-Layer Cooperative Intelligence in Assistive and Rehabilitative Robots- A Futuristic Perspective

    [https://arxiv.org/abs/2612.49009](https://arxiv.org/abs/2612.49009)

    本文提出跨层协同智能（CLCI）架构，通过让异构知识在辅助与康复机器人的控制层级间持续流动，打破感知、规划、控制、安全与学习模块相互割裂的局面，从而实现安全、自适应且可信赖的人机协作。

    

    辅助与康复机器人正在从执行预编程动作的机器，演进为与人类共享物理空间、物理负荷和决策权的协作伙伴。然而，现有的机器人架构仍然是分块割裂的，感知、规划、控制、安全和学习等模块在很大程度上各自独立运行。本文认为，这种碎片化是实现安全、自适应且可信赖的人机协作的根本障碍。我们提出了跨层协同智能（CLCI），这是一种以知识为中心的架构，其中异构知识在控制层级之间持续流动，将关于人类意图与任务语义的高层推理与协作规划、物理执行及反馈连接起来。我们识别了十一项协作能力、六大类知识，以及一个涵盖知识获取、表示、融合、推理、验证、更新等环节的知识生命周期……

    arXiv:2612.49009v1 Announce Type: cross  Abstract: Assistive and rehabilitative robots are evolving from executing pre-programmed motions toward becoming cooperative partners that share physical space, physical load, and decision authority with humans. However, their architectures remain compartmentalized, with perception, planning, control, safety, and learning modules operating largely independently. We argue that this fragmentation is a fundamental barrier to safe, adaptive, and trustworthy cooperation. We propose Cross-Layer Cooperative Intelligence (CLCI), a knowledge-centred architecture in which heterogeneous knowledge continuously flows across the control hierarchy, connecting high-level reasoning about human intent and task semantics with cooperative planning, physical actuation, and feedback. We identify eleven cooperative capabilities, six categories of knowledge, and a lifecycle encompassing knowledge acquisition, representation, fusion, reasoning, verification, updating, a
    
[^25]: 基于边界积分神经网络的波导接头形状优化

    Shape optimization of waveguide junctions with Boundary Integral Neural Networks

    [https://arxiv.org/abs/2612.49000](https://arxiv.org/abs/2612.49000)

    该论文提出一种基于边界积分神经网络（BINN）的波导接头形状优化方法，将散射问题转化为以BINN表示的边界积分方程，并利用BINN作为可微代理模型结合信赖域与拟牛顿方法优化NURBS参数化的接头形状，以实现透射能量最大化。

    

    我们研究了导波模式在连接两个具有Dirichlet边界壁的半无限波导的二维接头处的时间谐波散射问题。通过在端口处施加精确的Dirichlet-to-Neumann（DtN）算子，将问题约化到有界的接头区域，并将其重写为一个直接的边界积分方程，其中未知的Cauchy数据由边界积分神经网络（BINN）表示，该网络通过配置方程的残差进行训练。我们的目标是优化接头的形状，使透射能量最大化。边界壁由与波导C¹耦合的非均匀有理B样条（NURBS）曲线进行参数化，我们提出了一种基于BINN的形状优化方法：首先采用信赖域方法，其中BINN接收形状参数和波数作为额外输入，作为透射能量的可微代理模型；在接近最优解处，再采用带有形状梯度的信赖域拟牛顿方法进行求解。

    arXiv:2612.49000v1 Announce Type: cross  Abstract: We consider time-harmonic scattering of a guided mode at a two-dimensional junction connecting two semi-infinite waveguides with Dirichlet walls. The problem is reduced to the bounded junction by exact Dirichlet-to-Neumann (DtN) operators on the ports and recast as a direct boundary integral equation, whose unknown Cauchy data are represented by a Boundary Integral Neural Network (BINN) trained on the residual of the collocated equation. Our goal is to optimize the shape of the junction such that the transmitted energy is maximal. The walls are parametrized by Non-Uniform Rational B-Spline (NURBS) curves with $C^1$ coupling to the guides, and we propose a BINN-based shape optimization: a trust-region method with a BINN that receives the shape parameters and the wave number as additional inputs and serves as a differentiable surrogate of the transmission, followed near the optimum by a trust-region quasi-Newton method with shape gradien
    
[^26]: 无需擦除操作的NOR闪存神经网络权重原地更新方法

    In-Place Updating of Neural Network Weights in NOR Flash Memory Without Erase Operations

    [https://arxiv.org/abs/2612.48998](https://arxiv.org/abs/2612.48998)

    本文提出InPlace训练方法，通过将训练限制在NOR闪存中仅靠清除位即可达到的权重值，实现无需擦除操作的原地神经网络权重更新，每次更新最多仅改变10%的权重。

    

    部署在微控制器上的神经网络通常需要更新，以针对新用户和新类别保持准确性。然而，NOR闪存中的编程操作只能清除位，而设置一个位需要对整个4 KB块进行完全擦除。安装重新训练的网络通常意味着要擦除先前版本的几乎每一个块。在本文中，我们提出了InPlace，这是一种训练方法，服务器知晓设备上存储的字节内容，并将训练限制在通过清除位即可达到的权重值范围内。每次更新最多只有10%的权重发生变化。此外，一小部分辅助参数会被重新训练并写入空白闪存区域。我们在仿真环境中评估了InPlace，评估对象的网络权重规模从22,848到277,920个不等，所有方法均使用了旧数据的回放。结果显示没有任何权重块需要被擦除，尽管辅助参数仍需在单独区域中进行偶尔的擦除。在最大的网络上，平均准确率……

    arXiv:2612.48998v1 Announce Type: new  Abstract: Neural networks deployed on microcontrollers often need to be updated to remain accurate for new users and new classes. However, a program operation in NOR flash can only clear bits, whereas setting a bit requires a complete 4 KB block to be erased. Installing a retrained network usually means erasing almost every block of the previous version. In this paper, we propose InPlace, a training method in which the server knows the bytes stored on the device and restricts training to weight values that can be reached by clearing bits. At most 10% of the weights change per update. In addition, a small set of auxiliary parameters is retrained and written to blank flash. We evaluate InPlace in simulation on networks with 22,848 to 277,920 weights, with replay of earlier data for all methods. No weight block has to be erased, although the auxiliary parameters still require an occasional erase in a separate area. On the largest network, the mean ac
    
[^27]: 铈-钴-铁-铜体系中从成分到经DFT验证的磁性候选材料的一条生成式语言模型路线

    A generative language-model route from compositions to DFT-tested magnetic candidates in the Ce-Co-Fe-Cu system

    [https://arxiv.org/abs/2612.48995](https://arxiv.org/abs/2612.48995)

    该论文将生成式语言模型与微调的CIF-LLaMA结合，在Ce-Co-Fe-Cu体系中提出成分并生成晶体结构，经通用势与磁性筛选及DFT验证，发现了13种训练语料之外、接近凸包且磁矩达标的候选磁性材料，其中8种为全新的待合成成分。

    

    铈是最丰富的稀土元素，其开采量过剩。我们探究铈与钴、铁、铜的哪些成分组合携带净磁矩，以及它们存在于哪些晶体结构中。生成式语言模型提出成分方案，而CIF-LLaMA——一个经过微调的Llama 3模型——仅凭晶胞成分就能写出其晶体结构。通用势与磁性筛选将167,823个有效结构缩减为371个用于密度泛函理论（DFT）计算。DFT以平均0.011 eV/原子的误差重现了势函数的能量，371个结构中的90%达到了铁磁性CeFe₂的DFT磁矩。有十三个训练语料库中不存在的成分——CIF-LLaMA能一致地生成它们——位于凸包0.04 eV/原子范围内并达到该磁矩。其中五个位于实验已制备出的固溶体之内，因此验证了两个模型；其余八个没有已知相，被提出用于合成。势函数与筛选方法使大规模生……

    arXiv:2612.48995v1 Announce Type: cross  Abstract: Cerium, the most abundant rare earth, is mined in surplus. We ask which compositions of cerium with cobalt, iron, and copper carry a net magnetic moment, and in which crystal structures. A generative language model proposes compositions, and CIF-LLaMA, a fine-tuned Llama 3, writes their structures from the cell composition alone. A universal potential and a magnetism screen reduce 167,823 valid structures to 371 for density functional theory (DFT). DFT reproduced the potential's energies to 0.011 eV/atom on average, and 90% of the 371 reach the DFT moment of ferromagnetic CeFe$_2$. Thirteen compositions absent from the training corpora, which CIF-LLaMA returned consistently, lie within 0.04 eV/atom of the convex hull and reach that moment. Five lie inside a solid solution that experiment has made, so they validate both models. The other eight, with no known phase, are proposed for synthesis. The potential and the screen make large gene
    
[^28]: 具有中介变量反馈的两全其美因果老虎机

    Best-Of-Both-Worlds Causal Bandits With Mediator Feedback

    [https://arxiv.org/abs/2612.48989](https://arxiv.org/abs/2612.48989)

    该论文提出Causal Tsallis-INF算法，在带有中介变量反馈的因果老虎机设置下，同时对对抗性和随机性环境实现了两全其美的后悔保证。

    

    我们研究了一个由因果图 $A\to Z\to\ell\gets U$ 所描述的老虎机设置，其中 $A$ 是动作，$Z$ 是一个可观测的中介状态，它将动作 $A$ 与损失 $\ell$ 分隔开来，$U$ 是一个不可观测的变量。该设置在因果性文献中以“带动作后上下文的因果老虎机”之名被独立提出和研究，而在经典老虎机文献中则以“带中介反馈的老虎机”之名被研究。与这两类文献类似，我们假设映射 $A\to Z$ 是已知的。我们提出了一种两全其美算法——Causal Tsallis-INF，该算法在 $U$ 为对抗性时提供最坏情况后悔保证，在 $U$ 为随机性时提供依赖于实例的后悔保证，同时也适用于其他满足 Zimmert 和 Seldin（2021）提出的自约束条件的 $U$ 形式。我们的设置与 Eldowa 等人（2024）在经典老虎机文献中研究的设置相匹配，并推广了……

    arXiv:2612.48989v1 Announce Type: cross  Abstract: We study a bandit setting described by a causal graph $A\to Z\to\ell\gets U$, where $A$ is an action, $Z$ is an observable mediating state separating $A$ from the loss $\ell$, and $U$ is an unobserved variable. The setting has been proposed and studied independently in the causality literature under the name of causal bandits with post-action context, and in the classical bandit literature under the name of bandits with mediator feedback. Similar to both bodies of literature, we assume that the mapping $A\to Z$ is known. We propose a best-of-both-worlds algorithm, Causal Tsallis-INF, which provides a worst-case regret guarantee for adversarial $U$ and instance-dependent regret guarantees for stochastic $U$, as well as other forms of $U$ for which the regret satisfies the self-bounding constraint of Zimmert and Seldin (2021). Our setting matches the one studied by Eldowa et al. (2024) in the classical bandit literature and generalizes t
    
[^29]: 在线分布鲁棒平均回报MDP的次线性遗憾

    Sublinear Regret for Online Distributionally Robust Average-Reward MDPs

    [https://arxiv.org/abs/2612.48973](https://arxiv.org/abs/2612.48973)

    本文针对无限时域平均回报准则下的分布鲁棒强化学习，提出了基于KL模糊集的情景乐观在线算法，并在定量支撑条件下证明了鲁棒Bellman算子的一步跨度收缩性，实现了次线性遗憾保证。

    

    我们研究在无限时域平均回报准则下有限表格MDP中的在线分布鲁棒强化学习。尽管在折扣目标和使用生成模型方面已取得进展，但针对鲁棒平均回报MDP的在线遗憾保证仍然有限。我们针对由预定散度半径定义的状态-动作矩形Kullback-Leibler（KL）模糊集，开发了一种基于情景乐观原则的在线算法。主要挑战在于控制由单一持续轨迹估计未知转移模型所引起的最坏情况规划误差。在定量支撑条件下——即每个标称转移概率的平方至少为KL半径的八倍——我们对这一误差进行了界定，并证明了鲁棒Bellman算子是一步跨度收缩算子。假设每个乐观规划问题都被精确求解，该算法实现了期望鲁棒策略遗憾……（原文摘要在此处截断）

    arXiv:2612.48973v1 Announce Type: new  Abstract: We study online distributionally robust reinforcement learning in finite tabular MDPs under the infinite-horizon average-reward criterion. Despite progress under discounted objectives and with generative models, online regret guarantees for robust average-reward MDPs remain limited. We develop an online algorithm based on episodic optimism for state-action rectangular Kullback-Leibler (KL) ambiguity sets defined with a prescribed divergence radius. The main challenge is to control the worst-case planning error caused by estimating the unknown transition model from a single continuing trajectory. Under the quantitative support condition that the square of every nominal transition probability is at least eight times the KL radius, we bound this error and prove that the robust Bellman operator is a one-step span contraction. Assuming each optimistic planning problem is solved exactly, the algorithm achieves expected robust policy regret tha
    
[^30]: 扩散分类器对数据投毒攻击的鲁棒性如何？

    How Robust are Diffusion Classifiers to Data Poisoning Attacks?

    [https://arxiv.org/abs/2612.48958](https://arxiv.org/abs/2612.48958)

    该论文首次系统研究了扩散分类器对数据投毒攻击的鲁棒性，发现得益于去噪机制，其对干净标签、后门和无差别投毒攻击的抵抗力显著强于ResNet基线，但对无法通过去噪消除的随机标签翻转攻击仍然脆弱。

    

    扩散分类器（DC）基于类条件重建误差进行分类，并已在测试时对抗攻击方面展现出令人瞩目的鲁棒性。然而，其针对训练时投毒攻击的鲁棒性尚未在特定场景之外得到探索。在这项工作中，我们首次对DC的数据投毒鲁棒性展开了系统性研究。我们首先以精度匹配的ResNet作为基线，评估了DC在面对目标性干净标签投毒、后门投毒和无差别投毒攻击时的表现。我们发现，当攻击应用于从干净检查点微调得到的DC时，目标性干净标签攻击和后门攻击的成功率大幅降低；而无差别投毒在白盒和黑盒（从ResNet迁移到DC）设置下的成功率也更低。另一方面，DC对随机标签翻转攻击并未表现出同等程度的抵抗力，因为在此场景下被污染的标签无法通过去噪过程消除。其次，我们……

    arXiv:2612.48958v1 Announce Type: new  Abstract: Diffusion classifiers (DCs) classify based on class-conditional reconstruction errors and have demonstrated promising robustness to test-time adversarial attacks. However, their robustness to training-time poisoning has been unexplored beyond specific settings. In this work, we initiate a systematic study of the robustness of DCs to data poisoning. We first evaluate DCs against targeted clean-label, backdoor, and indiscriminate poisoning attacks using accuracy-matched ResNets as a baseline. We find that both targeted clean-label and backdoor attacks are considerably less successful when applied to DCs fine-tuned from clean checkpoints, and indiscriminate poisoning is also less successful in both white-box and black-box (ResNet-to-DC transfer) settings. On the other hand, DCs do not exhibit the same level of resistance to random label flipping, since in this scenario the corrupted labels cannot be eliminated through denoising. Second, we 
    
[^31]: ResAR：面向时空自回归视频生成的高效残差中心推理

    ResAR: Efficient Residual-Centric Inference for Spacetime Autoregressive Video Generation

    [https://arxiv.org/abs/2612.48955](https://arxiv.org/abs/2612.48955)

    该论文提出ResAR框架，以近似注意力算子未能解释的输出残差为核心统一注意力稀疏化与KV缓存压缩两类优化目标，实现时空自回归视频生成的高效推理。

    

    时空自回归视频模型将每个片段内的多尺度空间生成与跨片段的时间自回归相结合，在避免重复的全分辨率去噪的同时，能够将先前生成的视觉状态复用为上下文。然而，这种设计引入了两个互补的推理瓶颈：注意力计算集中于后期的高分辨率尺度，而可复用的历史信息会产生持续的KV缓存。一个自然的解决方案是对注意力进行稀疏化并压缩历史KV缓存，但这两者通常使用不同的代理目标进行优化。我们观察到，一旦被省略的注意力被一个廉价的池化校正所替代，相关的量就不再是原始的注意力重要性或独立的张量重构误差，而是近似注意力算子未能解释的输出残差。基于这一观察，我们提出了ResAR，一个以残差为中心的推理框架。

    arXiv:2612.48955v1 Announce Type: cross  Abstract: Spacetime autoregressive video models combine multiscale spatial generation within each clip with temporal autoregression across clips, avoiding repeated full-resolution denoising while enabling previously generated visual states to be reused as context. This design, however, introduces two complementary inference bottlenecks: attention computation becomes concentrated at late, high-resolution scales, while reusable history creates a persistent KV cache. A natural solution is to sparsify attention and compress historical KV, but the two are typically optimized with different proxy objectives. We observe that once omitted attention is replaced by a cheap pooled correction, the relevant quantity is no longer raw attention importance or standalone tensor reconstruction error, but the output residual left unexplained by the approximate attention operator. Based on this observation, we introduce ResAR, a residual-centric inference framework
    
[^32]: Mobformer：一种基于时空出行行为引导的Transformer，利用GPS轨迹和行程记录进行共享单车状态识别

    Mobformer: A Spatiotemporal Mobility Behavior-Guided Transformer for Shared Bike Status Identification Using GPS Trajectories and Trip Records

    [https://arxiv.org/abs/2612.48954](https://arxiv.org/abs/2612.48954)

    本文提出Mobformer模型，通过GPS轨迹和行程记录，结合时空出行行为与使用情境的Transformer建模，在类别不平衡条件下实现准确的共享单车状态识别。

    

    无桩共享单车系统的快速扩张极大地改善了城市“最后一公里”的连通性，然而大规模部署在车队维护和服务可靠性方面面临着日益严峻的挑战，因此迫切需要准确的共享单车状态识别。现有方法通常依赖于聚合表示，这掩盖了动态行为模式，或者无法充分捕捉车辆运动与实际使用情况及时空背景之间的关系。此外，类别不平衡以及故障训练样本的有限可用性进一步增加了可靠状态识别的难度。为解决这些局限性，本文提出了Mobformer，一种利用GPS轨迹和行程记录的时空出行行为引导Transformer模型。其核心创新在于通过使用情境来解释车辆运动，认识到相似的运动模式在不同使用情境下可能对单车状态具有不同的含义。通过运动-使用……（摘要在此处截断）

    arXiv:2612.48954v1 Announce Type: new  Abstract: The rapid expansion of Dockless Bike-Sharing Systems has greatly improved urban last-mile connectivity, yet large-scale deployments face growing challenges in fleet maintenance and service reliability, creating a need for accurate shared bike status identification. Existing approaches often rely on aggregated representations that obscure dynamic behavioral patterns or inadequately capture how movement relates to actual usage and spatiotemporal context. Class imbalance and the limited availability of faulty training samples further complicate reliable status identification. To address these limitations, this paper proposes Mobformer, a spatiotemporal mobility behavior-guided Transformer using GPS trajectories and trip records. Its core innovation is to interpret movement through usage context, recognizing that similar movement patterns may have different implications for bike condition under different usage circumstances. A movement-usage
    
[^33]: 基于街景图像的建筑能效自动预检

    Automated Pre-Inspection of Building Energy Efficiency from Street-View Imagery

    [https://arxiv.org/abs/2612.48949](https://arxiv.org/abs/2612.48949)

    本文提出HOVE多模态框架，通过融合街景图像的监督视觉特征与视觉语言模型提取的语义属性，并利用可观测性感知门控机制按立面可见性加权各属性，实现从建筑外观自动预测与EPC一致的能效等级，在3,912栋英国建筑数据集上比纯视觉基线提升最多3.1个百分点。

    

    大规模维护国家住房存量受到现场能效证书检查成本的制约。基于图像的方法无法替代正式的EPC评估，因为隔热性能和建筑设备等属性从建筑外部是不可见的。然而，能效中可见的部分为自动化预检提供了强有力的信号。本文提出了HOVE，这是一个多模态框架，通过融合监督视觉特征与视觉语言模型（VLM）提取的语义属性，从街景图像中预测与EPC一致的能效等级。HOVE引入了可观测性感知门控机制，根据每个属性在建筑立面上的可见程度对其进行加权，并采用带有KL散度一致性损失的分层双头分类。在包含3,912栋英国建筑的数据集上，HOVE的性能比纯视觉监督基线高出最多3.1个百分点，并超过了零样本和LoRA微调的方法。

    arXiv:2612.48949v1 Announce Type: cross  Abstract: Maintaining national housing stocks at scale is constrained by the cost of in-person Energy Performance Certificate (EPC) inspections. Image-based methods cannot replace formal EPC assessment, since attributes such as insulation and building services are not visible from the exterior. However, the visible component of energy efficiency provides a strong signal for automated pre-inspection. This paper presents HOVE, a multi-modal framework that predicts EPC-aligned efficiency ratings from street-view imagery by fusing supervised visual features with semantic attributes extracted by a vision-language model (VLM). HOVE introduces observability-aware gating, which weights each attribute by its facade visibility, and hierarchical dual-head classification with a Kullback-Leibler consistency loss. On the dataset of 3,912 UK buildings, HOVE outperforms supervised visual-only baselines by up to 3.1 percentage points and exceeds zero-shot and Lo
    
[^34]: EviMap：以实测证据作为自我改进LLM智能体框架的记忆

    EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses

    [https://arxiv.org/abs/2612.48915](https://arxiv.org/abs/2612.48915)

    EviMap提出以实测证据作为共享记忆，利用任务历史指导智能体框架（提示词、工具、控制逻辑）的自我改进，并将整体收益与个别修复独立评估，从而在多个基准上显著提升平均测试准确率。

    

    当智能体在对其框架进行修改后成功解决了一项任务，它是否本来就能成功？我们在OfficeQA上对63个看似有效的修复进行了独立重新测试。在23个案例中，之前所有尝试均告失败。即使在这一组中，原始框架在每个案例的六次新试验中也达到了31.9%的平均通过率。我们提出了EviMap，一个用于优化语言智能体的提示词、工具和控制逻辑的共享记忆。EviMap利用任务历史来指导修改，并将整体收益与个别修复分开评估。在每种方法进行三次搜索的条件下，与VERSE中的Meta-Harness基线相比，EviMap在OfficeQA上的平均测试准确率提升了6.3个百分点，在BrowseComp-Plus上提升了8.6个百分点。两种方法在AppWorld上的表现相近。即使评估器使用这些历史记录，用该地图及其指导替代提议者的日志，也能将OfficeQA的平均准确率从62.6%提高到64.8%。

    arXiv:2612.48915v1 Announce Type: new  Abstract: When an agent solves a task after an edit to its harness, would it have succeeded anyway? We independently retest 63 apparent fixes on OfficeQA. In 23 cases, all prior attempts had failed. Even in this group, the original harnesses achieve a mean pass rate of 31.9% over six new trials per case. We introduce EviMap, a shared memory for optimizing the prompts, tools, and control logic of language agents. EviMap uses task histories to guide edits and assesses overall gains separately from individual fixes. Across three searches per method, EviMap improves mean test accuracy over the Meta-Harness baseline in VERSE by 6.3 percentage points on OfficeQA and 8.6 on BrowseComp-Plus. The two methods perform similarly on AppWorld. Even when the evaluator uses these histories, replacing the proposer's diary with the map and its guidance raises mean OfficeQA accuracy from 62.6% to 64.8%.
    
[^35]: 零和博弈中的乐观乘法权重：线性收敛与精确的乐观阈值

    Optimistic Multiplicative Weights in Zero-Sum Games: Linear Convergence and Sharp Optimism Thresholds

    [https://arxiv.org/abs/2612.48891](https://arxiv.org/abs/2612.48891)

    该论文解决了 Wei 等人（2021）提出的公开猜想，证明在有限双人零和矩阵博弈中，即使纳什均衡不唯一，同时更新的乐观乘法权重更新（OMWU）也具有线性最后迭代收敛性，并精确刻画了收敛所需的乐观预测强度阈值。

    

    乐观乘法权重更新（OMWU）是双人零和博弈中学习的基础算法。先前的工作在纳什均衡唯一的条件下建立了线性最后迭代收敛性（Wei 等，2021），并在均衡不唯一时建立了渐近收敛性（Orabona，2026）。作为对 Wei 等（2021）所提出猜想的解答，我们证明了在有限双人零和矩阵博弈中，即使纳什均衡不唯一，同时更新的 OMWU 仍具有线性最后迭代收敛性，并在明确的充分学习率条件下将这一结果推广到交替更新。我们证明 OMWU 收敛于纳什集相对内部的一个严格互补均衡，从而保证未使用动作的概率呈指数衰减。我们精确刻画了收敛所需的乐观程度。设 λ_X、λ_Y ≥ 0 为博弈双方的预测强度，其中取零对应普通的乘法权重更新，取一则对应……（原文摘要在此处截断）

    arXiv:2612.48891v1 Announce Type: cross  Abstract: Optimistic Multiplicative Weights Update (OMWU) is a fundamental algorithm for learning in two-player zero-sum games. Prior work established linear last-iterate convergence under uniqueness of the Nash equilibrium (Wei et al., 2021) and asymptotic convergence without uniqueness (Orabona, 2026). Resolving the conjecture of Wei et al. (2021), we establish linear last-iterate convergence without uniqueness for simultaneous OMWU in finite two-player zero-sum matrix games and extend this result to alternating updates under explicit sufficient learning-rate conditions. We show that OMWU converges to a strictly complementary equilibrium in the relative interior of the Nash set, ensuring exponential decay of the probabilities of unused actions.   We characterize exactly how much optimism is necessary for convergence. Let $\lambda_X,\lambda_Y\geq 0$ be the players' prediction strengths, where zero gives ordinary multiplicative weights and one g
    
[^36]: HEP-JEPA2：剖析面向对撞机物理的自监督潜在预测

    HEP-JEPA2: Dissecting Self-supervised Latent Prediction for Collider Physics

    [https://arxiv.org/abs/2612.48890](https://arxiv.org/abs/2612.48890)

    HEP-JEPA2 通过逐项剖析并改进喷注自监督预训练的任务设计与预测目标（按动量排名查询掩码粒子、加深预测器、掩码 Cambridge/Aachen 子树、融合输入特征与多深度教师嵌入），将 JetClass 冻结线性探针准确率从 66.3% 提升至 80.2%。

    

    在无标记喷注上进行自监督预训练，有望为多种对撞机任务提供一个统一的编码器，且训练时无需模拟标签。联合嵌入预测架构从可见粒子预测被遮挡粒子的表征；由于预测目标来自模型本身，预测任务和目标的选择决定了编码器学到什么。本文在喷注上剖析了这一行为，并提出了 HEP-JEPA2。从应用于单粒子的 HEP-JEPA 任务出发，我们每次只改变一个设计选择，并探测编码器和教师模型保留了哪些信息。我们按动量排名而非位置来查询被遮挡粒子，加深预测器的深度，并对 Cambridge/Aachen 树的子树进行掩码；对于预测目标，我们将每个粒子的输入特征与教师嵌入在每一个深度上（覆盖被遮挡与可见粒子）相结合。这些改动共同将 JetClass 冻结线性探针的准确率从 66.3% 提升至 80.2%。由此得到的编码器节省了超过一个数量级的……

    arXiv:2612.48890v1 Announce Type: cross  Abstract: Self-supervised pretraining on unlabelled jets promises a single encoder for many collider tasks, trained without simulated labels. Joint-embedding predictive architectures (JEPAs) predict the representations of hidden particles from visible ones; because the targets come from the model itself, the prediction task and targets decide what the encoder learns. Here we dissect this behaviour on jets and introduce HEP-JEPA2. Starting from the HEP-JEPA task applied to single particles, we vary one choice at a time and probe what the encoder and teacher retain. We query hidden particles by momentum rank rather than position, deepen the predictor, and mask Cambridge/Aachen subtrees; for the targets, we combine each particle's input features with teacher embeddings at every depth across hidden and visible particles. Together, these changes raise the JetClass frozen linear probe from 66.3% to 80.2%. The resulting encoders save over an order of m
    
[^37]: 复现三个知识追踪模型

    Reproducing Three Knowledge Tracing Models

    [https://arxiv.org/abs/2612.48888](https://arxiv.org/abs/2612.48888)

    本文通过复现KeenKT、FINER和DenoiseKT三个知识追踪模型，揭示了答案信息经由网络路径、预计算查找表和兄弟行评分三条途径泄漏到自身预测中，从而虚增离线AUC的问题。

    

    离线AUC只有在模型无法看到它被要求预测的那个答案时才具有信息价值。我们基于公开代码重新运行了三个近期的知识追踪（KT）模型——KeenKT、FINER和DenoiseKT，并以来自IR会议的sparseKT和AT-DKT作为锚点，追踪了答案到达其自身预测的三条路径。网络路径：KeenKT中存在两条读取当前和后续答案的路径。在关闭这两条路径后重新训练，KeenKT在ASSISTments 2015上失去了对AKT的领先优势（发表时为9.32分，我们的运行中为19.92分，修复后为-0.64分），在ASSISTments 2009上也是如此；模型维护者此后已关闭了这两条路径。查找路径：FINER的预计算查找表依赖于当前答案。在其附带的数据上，当去除这种依赖重新训练后，FINER从高于DKT 8.44分下降到低于DKT 0.19分，其自带的案例表在六个数据集中的五个上也显示出相同的模式。兄弟行路径：在EdNet上，对每个概念行都进行评分而不是每个问题只评一次，会使AUC提高26。

    arXiv:2612.48888v1 Announce Type: new  Abstract: Offline AUC is informative only if a model cannot see the answer that it is asked to predict. We rerun three recent knowledge tracing (KT) models from released code, KeenKT, FINER and DenoiseKT, with sparseKT and AT-DKT as anchors from IR venues, and trace three routes by which an answer reaches its own prediction. Network: two paths in KeenKT read the current and later answers. Retrained with both closed, KeenKT loses its lead over AKT on ASSISTments 2015 (9.32 points published, 19.92 in our runs, -0.64 after the repair) and on ASSISTments 2009; the maintainers have since closed both paths. Lookup: FINER's precomputed lookup depends on the current answer. On its bundled data, FINER falls from 8.44 points above DKT to 0.19 below when retrained without this dependence, and its own case table shows the matching pattern on five of six datasets. Sibling rows: on EdNet, scoring every concept row instead of each question once raises AUC by 26.
    
[^38]: HE-FastSAC：面向大规模并行离策略强化学习的异构训练目标

    HE-FastSAC: Heterogeneous Training Objectives for Massively Parallel Off-Policy Reinforcement Learning

    [https://arxiv.org/abs/2612.48879](https://arxiv.org/abs/2612.48879)

    HE-FastSAC通过将并行环境划分为拥有不同目标熵和折扣因子的多个组并共享条件化的actor与critic，在单次运行中以最小开销训练异构训练目标下的策略群体，仅需固定超参数即可在56个连续控制任务上超越强离策略基线。

    

    离策略强化学习最近在大规模并行模拟器上成为同策略方法的替代方案，因为重用回放缓冲区数据可以提升样本效率。当前该领域的方案在单一训练目标下优化actor和critic，其超参数需要针对每个任务或每个基准测试套件进行调优。在本文中，我们提出了HE-FastSAC，它在单次运行中以最小的额外开销在异构训练目标下训练一个策略群体。为此，我们将并行环境划分为若干组，每组拥有各自的目标熵和折扣因子。这些组共享一个以这两个值为条件的actor和critic，并且每组在所有组收集的数据上进行训练。在来自四个基准测试套件的56个连续控制任务上的评估中，HE-FastSAC在样本效率和最终得分方面均优于强大的离策略基线，且仅需一个固定的超参数设置。

    arXiv:2612.48879v1 Announce Type: new  Abstract: Off-policy reinforcement learning has recently emerged as an alternative to on-policy methods on massively parallel simulators, since reusing replay-buffer data improves sample efficiency. Current recipes in this regime optimize actor and critic under a single training objective, whose hyperparameters are tuned per task or per benchmark suite. In this paper, we present HE-FastSAC, which instead trains a population of policies under heterogeneous training objectives in a single run, with minimal overhead. To this end, we partition the parallel environments into groups, each with its own target entropy and discount factor. The groups share a single actor and critic conditioned on the two values, and each group is trained on the data collected by all groups. When evaluated on 56 continuous-control tasks from four benchmark suites, HE-FastSAC outperforms strong off-policy baselines in sample efficiency and final score, with one fixed hyperpa
    
[^39]: 基于信息的特征遗忘：可信AI的量子启发视角

    Information-based feature unlearning: A quantum-inspired perspective on trustworthy AI

    [https://arxiv.org/abs/2612.48861](https://arxiv.org/abs/2612.48861)

    该论文提出一种基于张量网络的量子启发特征遗忘框架，能够在信用评分等高风险可信AI场景中，识别并选择性抑制训练模型中敏感属性及其代理信息，同时保留任务相关的预测能力。

    

    机器学习系统日益影响具有重大后果的决策，而在这些决策中，仅有准确性是不够的。要成为可信的AI，需要透明度、偏见控制以及关于所学决策机制的可审计证据。我们引入张量网络（TNs）作为一种基于信息的可解释AI方法，它提供了对特征相关性和所学关联的模型内在访问能力，补充了传统的事后解释方法。在张量网络此前在特征分析、模型简化和鲁棒性方面应用的基础上，我们开发了一个特征遗忘与移除的框架。以欧盟《人工智能法案》下的代表性高风险应用——信用评分为例，我们研究了与敏感属性及其代理变量相关的信息能否在训练后的模型中被识别，并在保留任务相关预测信息的同时被选择性抑制。这将可解释性不仅仅定位为一种事后……（原文在此处截断）

    arXiv:2612.48861v1 Announce Type: new  Abstract: Machine learning systems increasingly influence high-impact decisions where accuracy alone is insufficient. To be trustworthy, AI requires transparency, bias control, and auditable evidence about learned decision mechanisms. We introduce Tensor Networks (TNs) as an information-based approach to explainable AI that provides model-intrinsic access to feature relevance and learned correlations, complementing conventional post-hoc explanation methods. Building on previous TN applications to feature analysis, model reduction, and robustness, we develop a framework for feature unlearning and removal. Using credit scoring as a representative high-risk application under the EU AI-Act, we study whether information associated with sensitive attributes and their proxies can be identified in the trained model and selectively suppressed while preserving task-relevant predictive information. This positions explainability not merely as retrospective ju
    
[^40]: FidOpt：面向生物医学成像的无摩擦研究交流平台

    FidOpt: A frictionless research exchange for biomedical imaging

    [https://arxiv.org/abs/2612.48856](https://arxiv.org/abs/2612.48856)

    提出了FidOpt，一个由AI智能体驱动的动态基准测试平台，通过共享数据、可复现代码和公开排行榜，为生物医学图像分析领域建立“无摩擦研究交流”机制，解决当前研究中数据划分不一致、可复现性差的问题。

    

    为了将新方法与生物医学图像分析领域的最先进技术进行比较，研究人员需要收集数据集、编写独特的预处理流程、选择数据划分方式、重新实现评估指标并生成基线结果。每篇论文都在重复这一过程，且方式各不相同：在MICCAI 2024和2025年的111篇关于图像配准与合成的论文中，我们发现仅有八篇论文使用了与同任务另一篇论文相同划分的同一数据集。研究结果带来的更多是怀疑而非信任。基于已有结果的进展受到严重阻碍。虽然现在代码和数据通常都会共享，但实践中的可复现性仍然难以实现。实证机器学习领域的快速发展恰恰得益于相反的做法，即Donoho所称的“无摩擦研究交流”：共享数据、可重新执行的代码，以及带有公开排行榜的挑战赛。我们提出了FidOpt，一个由AI智能体驱动的动态基准测试平台，旨在为生物医学图像分析构建这样的交流机制。

    arXiv:2612.48856v1 Announce Type: cross  Abstract: To compare a new method with the state of the art in biomedical image analysis, researchers gather datasets, write a unique preprocessing pipeline, pick splits, reimplement metrics and generate baselines. Every paper does this again, and a little differently: of the 111 papers on image registration and synthesis at MICCAI 2024 and 2025, we found only eight that use even one dataset with the same split as another paper on the same task. Results produce more doubt than trust. Progress built from previous results is severely impaired. While code and data are now commonly shared, reproducibility is elusive in practice. Recent developments in empirical machine learning owe their pace to the opposite, which Donoho calls a frictionless research exchange: shared data, code that re-executes, and challenges with a public leaderboard. We present FidOpt, an AI agent-enabled dynamic benchmark built to be that exchange for biomedical image analysis.
    
[^41]: InvariKV：面向长推理链的快速、位级可复现推理系统

    InvariKV: A Fast, Bit-Reproducible Inference System for Long Reasoning Chains

    [https://arxiv.org/abs/2612.48839](https://arxiv.org/abs/2612.48839)

    InvariKV通过协同设计4位驱逐KV缓存、多位置内核与调度不变机制，使缓存状态仅取决于已提交的token，从而在支持投机解码等加速技术的同时，实现了面向长推理链的快速且位级可复现的LLM推理。

    

    如今的推理服务引擎已经可以提供可复现的推理：相同的请求与随机种子在任何负载下都会产生相同的输出。这一点在长推理链场景下最为关键——仅仅负载的变化就能使4B模型在vLLM上的AIME分数在60分中的38分到47分之间波动——但这种可复现性是以速度为代价的：vLLM和SGLang的可复现模式只有在限制并发数以避免抢占时才能成立，且比vLLM最快模式慢8-10倍。压缩KV缓存、投机解码和动态调度本可以挽回速度，但三者叠加会使输出依赖于调度：即使采用批处理不变的数值计算，所有45条发生缓存驱逐的AIME推理链在每步token数变化时都会产生分歧。以可复现性作为设计约束，InvariKV协同设计了4位驱逐缓存、多位置内核以及保证调度不变性的调度机制：缓存状态仅取决于已提交的token。我们证明了这使投机解码变得精确，并给出了五条充分性规则，消融实验表明每一条都不可或缺。

    arXiv:2612.48839v1 Announce Type: new  Abstract: Serving engines now offer reproducible inference: a request and seed give the same output at any load. It matters most on long reasoning chains, where load alone moves a 4B model's AIME score in vLLM between 38 and 47 of 60, but it costs speed: there vLLM's and SGLang's reproducible modes hold only if concurrency is capped to avoid preemption, and are then 8-10x slower than vLLM's fastest mode. Compressed KV caches, speculative decoding and dynamic scheduling would win the speed back, but together make outputs depend on the schedule: even with batch-invariant numerics, all 45 AIME chains that evict diverge when the tokens per step change. With reproducibility as the design constraint, InvariKV co-designs a 4-bit evicting cache, a multi-position kernel and scheduling for schedule invariance: the cache state depends only on committed tokens. We prove this makes speculation exact and give five sufficient rules, all needed in ablation; the t
    
[^42]: 超越提示激活：利用补全轨迹引导语言模型

    Beyond Prompt Activations: Steering Language Models with Completion Trajectories

    [https://arxiv.org/abs/2612.48826](https://arxiv.org/abs/2612.48826)

    该论文提出从模型补全轨迹（而非输入提示）中学习概念引导方向的方法 Completion RFM，在多种语言模型上始终优于传统的提示监督激活引导方法。

    

    监督激活引导通过向语言模型的隐藏状态添加从标注训练数据中学习到的概念方向，实现对模型的事后控制。标准方法从标注了“是否唤起目标概念”的输入提示中学习方向，而我们研究从匹配的“表达概念的模型补全”与“中性模型补全”中学习方向，这些补全揭示了目标行为在生成过程中是如何表达的。我们发现，从补全中学习概念方向在均值差的线性方法以及非线性递归特征机上都一致优于提示监督。在此基础上，我们提出了 Completion RFM，将递归特征机应用于补全轨迹，并引入两个用于上下文相关控制的变体：一个在冻结的 Completion RFM 方向之上学习引导控制器，另一个则与之联合学习。我们以统一的方式呈现我们的方法与基线，并在 Llama-3.1-8B-Instruct、Llama-3 等模型上进行评估。

    arXiv:2612.48826v1 Announce Type: new  Abstract: Supervised activation steering controls a language model post hoc by adding to its hidden states a concept direction learned from labeled training data. While standard methods learn from input prompts labeled by whether they invoke the concept, we study learning directions from matched concept-expressing and neutral model completions, which expose how the target behavior is expressed during generation. We find that learning concept directions from completions consistently outperforms prompt supervision across both linear difference-in-means and nonlinear Recursive Feature Machines (RFMs). Building on this, we introduce Completion RFM, which applies RFMs to completion trajectories, and two variants for context-dependent control that learn a steering controller either on top of a frozen Completion RFM direction or jointly with it. We present our methods and the baselines in a unified way and evaluate them on Llama-3.1-8B-Instruct, Llama-3.
    
[^43]: LoopEdit：通过单Token权重编辑打破推理循环吸引子

    LoopEdit: Breaking Reasoning Loop Attractors via Single-Token Weight Editing

    [https://arxiv.org/abs/2612.48787](https://arxiv.org/abs/2612.48787)

    本文提出LoopEdit方法，通过编辑循环分叉点的单Token概率来打破推理模型在贪婪解码下权重锁定的周期性重复循环吸引子，且无需人工示范或在线参考模型。

    

    通过强化学习后训练的推理模型在 T=1.0 采样温度下很少出现循环，但在贪婪解码（T=0）或低温度解码下却频繁陷入逐字周期性重复循环。跨三个模型规模的固定权重探测实验表明，这些循环是权重锁定的吸引子，而非单Token的偶然失误：即使在不改变权重的情况下，在最不确定的分叉点替换被复制的Token，仍有79%-88%的轨迹重新进入周期性循环。我们提出LoopEdit，这是一种单Token权重编辑方法，无需人工转折点示范、无需验证延续的rollout、也无需在线参考模型。在42-105个循环起始分叉Token上，LoopEdit对复制Token的概率设置上限，同时精确保持其他所有候选Token之间的概率比率；在正常轨迹上，它通过冻结输出头下的精确离线KL缓存来锚定全词表分布。消解重复吸引子使模型能够重新路由（后续内容被截断）

    arXiv:2612.48787v1 Announce Type: new  Abstract: Reasoning models post-trained with reinforcement learning rarely loop under $T=1.0$ sampling, yet frequently collapse into verbatim periodic repetition loops under greedy ($T=0$) or low-temperature decoding. Fixed-weight probes across three model scales show that these cycles are weight-locked attractors rather than single-token slips: even when we replace the copied token at the most uncertain fork without altering weights, 79%-88% of trajectories re-enter a periodic cycle. We introduce LoopEdit, a single-token weight-editing method requiring no human pivot demonstrations, verified continuation rollouts, or online reference models. On 42-105 loop-onset fork tokens, LoopEdit caps the copy token while preserving exact probability ratios among all other candidates; on normal traces, it anchors the full-vocabulary distribution via an exact offline KL cache under a frozen output head. Dissolving the repetition attractor lets models reroute a
    
[^44]: 重新审视图Transformer节点分类中的拉普拉斯位置编码

    Revisiting Laplacian Position Encodings for Node Classification with Graph Transformers

    [https://arxiv.org/abs/2612.48782](https://arxiv.org/abs/2612.48782)

    论文发现图Transformer节点分类中的拉普拉斯位置编码不必局限于低频特征向量，利用更广泛频谱的特征向量可带来显著性能提升，并提出能量谱密度这一原则性度量来指导特征向量的选择。

    

    图Transformer已成为建模复杂图结构数据的强大工具，具备捕获超出图邻接关系的长程依赖的能力。然而，它们在节点分类任务上的性能往往落后于消息传递网络和谱图网络。与这些方法不同，图Transformer需要额外的机制来注入结构信息。在本工作中，我们聚焦于拉普拉斯位置编码，即使用图拉普拉斯算子特征向量的子集作为节点级位置编码。大多数现有方法将频谱截断为少数几个最低频特征向量，而关于应该使用哪些特征向量这一问题却很少受到关注。我们证明，对于节点分类任务，可以利用更广泛的特征向量频谱并获得显著提升。在此基础上，我们提出了能量谱密度，这是一种有原则性的度量方法，用于识别……（原文在此处截断）

    arXiv:2612.48782v1 Announce Type: cross  Abstract: Graph transformers have emerged as powerful tools for modeling complex graph-structured data, offering the ability to capture long-range dependencies beyond the graph adjacency. Yet their performance on node classification often lags behind message passing and spectral graph networks. Unlike these methods, graph transformers require additional mechanisms to inject structural information. In this work, we focus on Laplacian position encodings, which use a subset of eigenvectors of the graph Laplacian to act as node-level position encodings. Most existing approaches truncate the spectrum to a few of the lowest-frequency eigenvectors, and the question of which eigenvectors to use has received little attention. We show that, for the task of node classification, it is possible to exploit a much broader spectrum of eigenvectors and achieve significant gains. Building on this, we introduce Energy Spectral Density, a principled metric that ide
    
[^45]: 机器学习从拓扑相中学到了什么：规范结构与可解释性原理

    What machine learning learns about topological phases: gauge structure and principles of explainability

    [https://arxiv.org/abs/2612.48781](https://arxiv.org/abs/2612.48781)

    本文以SSH链解析已知的规范丛结构作为真值基准，首次严格检验了机器学习可解释性，证明决策树的格点特征重要性只是规范协变的人工产物而非物理量。

    

    对机器学习分类器的解释日益被用来断言模型从物理系统中究竟学到了什么，但很少存在可用来校验这些解释的真值标准。我们研究了一个存在真值的案例。在SSH（Su-Schrieffer-Heeger）链的单个实空间本征矢上训练的决策树能够对缠绕数进行分类，且其特征重要性集中在少数几个格点上 [Phys. Rev. B 102, 054107 (2020)]。此处的输入流形具有封闭形式的已知结构：它是一个丛，其底空间为物理量（跃迁比率与波数），其纤维为一个规范自由度——即每个简并±k子空间内部基矢的选取方式。标签在纤维上是常数，并且精确的规则既可对单个本征矢分类，也可对规范不变的基态投影算符分类。以这一真值为基准，我们证明这些格点特征签名是规范协变的而非物理的：它们随固定基矢的规则而移动，并在规范随机化后消失，而……（原文摘要至此截断）

    arXiv:2612.48781v1 Announce Type: cross  Abstract: Explanations of machine-learned classifiers are increasingly used to say what a model has learned about a physical system, but there is rarely a ground truth to check them against. We study a case where there is one. Decision trees trained on single real-space eigenvectors of Su-Schrieffer-Heeger (SSH) chains classify the winding number, and their feature importances concentrate on a few lattice sites [Phys. Rev. B 102, 054107 (2020)]. Here the input manifold is known in closed form: a bundle whose base is the physics (hopping ratio and wavenumber) and whose fibre is a gauge, the basis inside each degenerate +/-k subspace. The label is constant on fibres, and exact rules classify both single eigenvectors and the gauge-invariant ground-state projector. Against this ground truth we show that the site signatures are gauge-covariant, not physical: they move with the rule that fixes the basis and vanish when the gauge is randomized, while a
    
[^46]: 用于提升树预测误差的高斯过程协方差

    Gaussian Process Covariances for the Prediction Error of Boosted Trees

    [https://arxiv.org/abs/2612.48777](https://arxiv.org/abs/2612.48777)

    该论文将提升树模型的预测误差建模为高斯过程，证明了提升过程恰好等价于高斯过程的后验均值，从而可以为 CatBoost 等已拟合模型附加显式的先验和后验协方差，实现预测不确定性的量化。

    

    梯度提升树无法报告某个预测值与回归函数之间可能相差多远，也无法报告不同输入处的误差之间是如何相关的。我们将拟合后的提升模型的误差建模为一个高斯过程：其均值是提升预测值，其尺度来自剔除噪声方差后的留出残差，而其协方差形状则单独提供。通过固定的树进行提升，然后再以相反的顺序回溯经过这些树，等价于一次块对称的 Gauss--Seidel 扫描。因此，它在每个输入处恰好就是一个高斯过程的后验均值，并具有显式的先验和后验协方差。由于 CatBoost 在分裂点确定后会计算该扫描的前半部分，因此可以将该协方差直接附加到已拟合的 CatBoost 模型上。至于尺度部分，利用交叉验证模型比较中已知的共享噪声抵消性质，将其应用于留出残差以及由不使用响应变量生长的树所得到的噪声估计，可以给出（原文在此处截断）

    arXiv:2612.48777v1 Announce Type: cross  Abstract: Gradient-boosted trees do not report how far a prediction may be from the regression function or how errors at different inputs are related. We model the error of a fitted boosted model as a Gaussian process whose mean is the boosted prediction, whose scale comes from held-out residuals after a noise variance is removed, and whose covariance shape is supplied separately. Boosting through fixed trees and then back through them in reverse order is a block symmetric Gauss--Seidel sweep. It is therefore exactly a Gaussian process posterior mean at every input, with explicit prior and posterior covariances. Because CatBoost computes the forward half of this sweep once its splits are chosen, the covariance can be attached to a fitted CatBoost model. For the scale, the cancellation of shared noise known from comparing models by cross-validation, applied to held-out residuals and a noise estimate from trees grown without the response, gives a 
    
[^47]: AI控制中评估歧义性的缩放定律

    Scaling Laws for Evaluation Ambiguity in AI Control

    [https://arxiv.org/abs/2612.48776](https://arxiv.org/abs/2612.48776)

    本文为AI控制中的评估歧义性给出了紧致的界，揭示歧义性随审计预算减少而增长，并量化了记录联合评分序列或动作标签样本如何减缓这种增长，指出评估者应保留足够的系统信息以实现有效评估。

    

    AI控制研究在我们无法完全信任AI智能体时如何安全地使用它们。通常情况下，一个监控器会对每个提议的动作进行评分以寻找有害行为的迹象，一个监督者则从中选出少量动作交由受信任的审查者进行审计。在审计预算有限且可能存在许多有害动作的情况下，监督者必须谨慎决定何时启动审计。我们为评估歧义性提供了紧致的界——评估歧义性是指在相同评估设置下不同系统之间最优拦截概率的最坏情况比值。当只有一个有害动作时，评估歧义性会随着审计机会变得稀少而增长，而记录联合评分序列可以减缓这种增长。当存在多个有害动作时，我们展示了记录动作标签随机样本的收益如何取决于样本大小和审计预算。我们的工作量化了报告选择对评估歧义性的影响，因此AI控制的评估者应当保留关于系统的足够信息以实现有效评估。

    arXiv:2612.48776v1 Announce Type: new  Abstract: AI control studies how to use AI agents safely when we cannot fully trust them. Typically, a monitor scores each proposed action for signs of harm, and a supervisor selects a few of them for a trusted reviewer to audit. With a limited audit budget and potentially many harmful actions, the supervisor must carefully decide when to invoke audits. We provide tight bounds on evaluation ambiguity, the worst-case ratio of optimal interception probabilities across systems under identical evaluation settings. With one harmful action, ambiguity grows as audits become scarcer, while recording joint score sequences slows this growth. With multiple harms, we show how the benefit of recording a random sample of action labels depends on the sample size and the audit budget. Our work quantifies how reporting choices affect evaluation ambiguity, and AI control evaluators should thus retain sufficient information about the system for effective evaluation.
    
[^48]: Simeron Recall：将双平面检索与加密及单比特存储相结合

    Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory

    [https://arxiv.org/abs/2612.48768](https://arxiv.org/abs/2612.48768)

    该论文提出 Simeron Recall 检索系统，通过将查询路由与负载存储分离，并利用 Bussgang 符号量化技术，证明了在固定字节预算下更宽的二进制权重库能够超越更高精度的存储方案。

    

    语言模型在预训练后权重保持固定，无法自主吸收新文档。持续微调和权重编辑存在覆盖先前技能的风险，且删除后会留下痕迹；而标准检索系统则将可读文本与庞大的稠密索引和外部重排序器存储在一起。本研究将查询路由和原生重排序与负载存储分离，以测试多少性能来自神经权重、多少来自周边索引。Simeron Recall 将 Haar 旋转球形码、键控词汇布隆过滤器与冻结模型重排序相结合，并配有两个可互换的存储：一个经过认证的压缩保险库和一个相位锁定的二进制权重库。在线性权重叠加框架下，Bussgang 符号量化使得更宽的二进制权重在每个固定字节预算下都能超越更高精度的权重库。该系统在 SQuAD、维基百科、六个官方 BEIR 基准、长上下文检索及一百万……（原文摘要至此截断）上进行了评估。

    arXiv:2612.48768v1 Announce Type: cross  Abstract: Language models keep their weights fixed after pretraining and cannot absorb new documents on their own. Continued fine-tuning and weight editing risk overwriting earlier skills and leave traces after deletion, and standard retrieval systems store readable text beside large dense indexes and external rerankers. Here we separate query routing and native reranking from payload storage to test how much performance comes from neural weights and how much comes from the surrounding index. Simeron Recall pairs Haar-rotated spherical codes, keyed lexical Bloom filters and frozen-model reranking with two interchangeable stores, an authenticated compressed vault and a phase-locked binary weight bank. Within linear weight superposition, Bussgang sign quantization lets wider binary weights outperform higher-precision banks at every fixed byte budget. Evaluated on SQuAD, Wikipedia, six official BEIR benchmarks, long-context retrieval and a million 
    
[^49]: 为什么由短密钥生成的分类器有效：无需搜索密钥即可预测其误差

    Why Classifiers from Short Keys Work: Predicting Their Error Without Key Search

    [https://arxiv.org/abs/2612.48763](https://arxiv.org/abs/2612.48763)

    该论文提出了一种无需实际搜索密钥即可预测由短字符密钥生成的分类器平均误差率的方法——通过最小化训练损失的二次近似进行估计，并在预先冻结密钥与预测的条件下，于QMNIST和Fashion-MNIST上验证了预测值与实测误差的接近程度（主要估计为实测误差的0.83–1.03倍）。

    

    arXiv:2612.48763v1 公告类型：新论文 摘要：一个57字符的字符串就能容纳一个数字分类器：每个字符在溢出的64位算术中取十次幂，给出一个特征的十个权重，相当于每权重约0.65比特。我们将选择这样的密钥视为一种训练过程，其中权重被限制在密钥所能生成的少数取值之内，并提出两个问题。能否在不搜索密钥的情况下得知误差率？我们针对最小化训练损失的二次近似的密钥，预测其在随机候选表上的平均误差。密钥、预测和评判标准在测试图像被打开之前均已冻结。在QMNIST数字和Fashion-MNIST上的单次测试运行中，主要估计值在全部18个条件下为退火找到的最佳密钥实测平均误差的0.83至1.03倍，且大多偏低；一个更粗略的估计平均而言更接近，但在一个条件下偏差达1.42倍。为什么如此少的比特就足够了？这些字符是联合选择的，使得误差相互……

    arXiv:2612.48763v1 Announce Type: new  Abstract: A 57-character string can hold a digit classifier: each character, raised to ten powers in overflowing 64-bit arithmetic, gives the ten weights of one feature, about 0.65 bits per weight. We view choosing such a key as training with the weights restricted to the few that a key can generate, and ask two questions. Can the error rate be known without searching for the key? We predict its mean over random tables of candidates, for the key that minimises a quadratic approximation of the training loss. Keys, predictions and criteria were frozen before the test images were opened. In a single test run on QMNIST digits and Fashion-MNIST, the primary estimate was 0.83 to 1.03 times the measured mean error of the best keys found by annealing in all 18 conditions, mostly too low. A coarser one was closer on average but missed one condition by a factor of 1.42. Why do so few bits suffice? The characters are chosen jointly, so that the errors of cou
    
[^50]: 判别引导的实验揭示了人类视觉皮层竞争模型之间隐藏的差异

    Discrimination-guided experiments reveal hidden differences among competing models of human visual cortex

    [https://arxiv.org/abs/2612.48753](https://arxiv.org/abs/2612.48753)

    该研究开发了一个计算框架，从数百万张自然图像中筛选出能使竞争模型产生不同预测的“争议性”图像集，通过判别引导的实验成功揭示了预测性能表面上趋同的人类视觉皮层计算模型之间隐藏的实质性差异。

    

    深度神经网络已成为人类皮层表征的有力模型，将其预测与大脑反应进行比较有望揭示神经处理背后的计算原理。然而，即使差异巨大的网络，也被证明对大脑反应的预测效果相近，有时甚至接近预测性能的噪声上限。本研究表明，判别引导的实验可以克服这种表面上的趋同现象，既揭示模型之间的实质性差异，也揭示它们在预测大脑反应方面的共同局限性。我们开发了一个计算框架，从数百万张自然照片中搜索能使竞争模型对人类视觉皮层表征做出不同预测的图像集。在模拟实验中，这些“争议性”图像集在现实噪声水平下显著提升了模型识别能力。为了在活体中验证这些预测，我们测量了（原文摘要在此处截断）

    arXiv:2612.48753v1 Announce Type: cross  Abstract: Deep neural networks have emerged as powerful models of human cortical representation, and comparing their predictions with brain responses promises to reveal the computational principles underlying neural processing. However, even vastly different networks have been shown to predict brain responses similarly well, sometimes approaching the noise ceiling of predictive performance. Here we show that discrimination-guided experiments can overcome this apparent convergence, revealing both substantial differences among models and shared limitations in predicting brain responses. We developed a computational framework that searches millions of natural photographs for image sets on which competing models make distinct predictions about representations in human visual cortex. In simulations, these "controversial" image sets substantially improved model identification under realistic levels of noise. To test these predictions in vivo, we measu
    
[^51]: 预训练为降维提供目标

    Pretraining Supplies the Target in Dimension Reduction

    [https://arxiv.org/abs/2612.48748](https://arxiv.org/abs/2612.48748)

    该论文提出以观测值分布间距离定义的“潜在位置”作为降维的新估计目标，并设计了在已知位置模拟数据上预训练的神经网络PLACE来估计它，无需调参即可稳定地返回坐标。

    

    降维是统计学中的一项基础任务，但坐标所应表示的量是不可观测的，且很少被明确指定。现有方法优化一个固定的目标函数，因此该函数未能度量的信号会丢失。当变量被重新缩放或添加由其他变量计算得到的变量时，它们的结果会发生变化，而且调节参数可能使噪声看起来像结构。我们通过生成观测值的分布之间的距离，定义了一个待估计量——每个观测值的潜在位置。它不需要参数化模型，将主成分分析的目标作为特例包含在内，并且在观测值和变量的顺序任意时均可识别。为了估计它，我们提出了PLACE（Pretrained LAtent Coordinate Estimation，预训练潜在坐标估计），一个近似后验均值并在已知位置的模拟数据上训练的神经网络。无需调节参数，它即可返回坐标……

    arXiv:2612.48748v1 Announce Type: cross  Abstract: Dimension reduction is a fundamental task in statistics, but the quantity the coordinates should represent is unobserved and rarely specified. Existing methods optimize a fixed objective function, so a signal that it does not measure is lost. Their results change when variables are rescaled or variables computed from others are added, and tuning parameters can make noise appear as structure. We define an estimand, the latent position of each observation, through distances between the distributions that generate the observations. It requires no parametric model, contains the target of principal component analysis as a special case, and is identifiable when the orders of the observations and variables are arbitrary. To estimate it, we propose PLACE (Pretrained LAtent Coordinate Estimation), a neural network that approximates the posterior mean and is trained on simulated data with known positions. Without tuning, it returns coordinates, 
    
[^52]: AIGENT：通过机器学习工作负载的非侵入式分类实现人工智能治理的合规执行

    AIGENT: AI Governance Enforcement via Non-Invasive Classification of Machine Learning Workloads

    [https://arxiv.org/abs/2612.48724](https://arxiv.org/abs/2612.48724)

    AIGENT框架仅依赖虚拟化边界之外采集的宿主机级遥测数据，即可非侵入式地识别云和高性能计算环境中机器学习工作负载的阶段、类型、任务和模型等治理相关属性，为人工智能法规的合规执行提供了运维侧的可行方案。

    

    近期的人工智能法规日益对机器学习工作负载的治理相关属性设定了法律义务。在云计算和高性能计算基础设施中，确定这些属性尤其具有挑战性，因为虚拟机和容器向宿主机隐藏了工作负载的语义。为应对这一挑战，我们提出了AIGENT，这是一种非侵入式、面向运维方的框架，仅使用在虚拟化边界之外采集的宿主机级遥测数据，即可推断工作负载的阶段、类型、任务、模型以及模型-任务组合类别。通过将基于极端随机树的特征选择与采用高斯过程、长短期记忆网络（LSTM）、Transformer网络以及卷积增强Transformer（Conformer）网络的时序建模相结合，我们证明了宿主机可见的遥测数据包含足以可靠区分这些工作负载属性的信息。我们的评估表明……

    arXiv:2612.48724v1 Announce Type: new  Abstract: Recent artificial intelligence regulations increasingly set legal obligations on governance-relevant properties of machine learning workloads. Determining these properties is particularly challenging in cloud and high-performance computing infrastructures, where virtual machines and containers conceal workload semantics from the host. To address this challenge, we propose AIGENT, a non-invasive, operator-side framework that infers workload phase, type, task, model, and combined model-task categories using only host-level telemetry collected outside the virtualisation boundary. By combining feature selection via Extra Trees with temporal modelling using Gaussian Processes, Long Short-Term Memory networks, Transformer networks, and convolution-augmented Transformer (Conformer) networks, we demonstrate that host-visible telemetry contains sufficient information to distinguish these workload properties reliably. Our evaluation shows that the
    
[^53]: TRIAGE：面向临床决策支持系统中基于证据解释的可信检索式可解释性与弃权机制

    TRIAGE: Trustworthy Retrieval-based Interpretability with Abstention for Grounded Explanations in Clinical Decision Support System

    [https://arxiv.org/abs/2612.48712](https://arxiv.org/abs/2612.48712)

    TRIAGE是一个可解释临床决策支持的模块化框架，将传统机器学习解释器与大语言模型生成式增强相结合，并创新性地引入在证据不足或冲突时自动弃权的选择器机制，从而生成可信、有据可依且可追溯的自然语言解释。

    

    人工智能系统的可解释性在医疗领域日益重要。在这一领域中，预测模型支持着高风险决策，但对临床医生而言仍然难以理解。传统的解释方法可以提供有用的洞察，但其输出可能仍然晦涩难懂。大语言模型可以通过生成自然语言解释来弥补这一局限，但同时会引入幻觉和可追溯性有限的风险。检索增强生成通过将生成过程建立在外部医学知识之上，可以缓解其中部分风险。在本工作中，我们提出了TRIAGE，一个用于可解释临床决策支持的模块化框架，它将传统机器学习模型和基于特征的解释器与生成式增强器以及一个控制最终输出的选择器相结合。当可用证据不足或相互冲突时，选择器会选择弃权。我们在五个……（原文摘要在此处截断）

    arXiv:2612.48712v1 Announce Type: new  Abstract: The ability to explain Artificial Intelligence systems is increasingly important in healthcare, where predictive models support high-stakes decisions but can remain difficult for clinicians to interpret. Traditional explanation methods provide useful insights, but their outputs may still be difficult to understand. Large Language Models can address this limitation by generating natural-language explanations, but introduce risks related to hallucinations and limited traceability. Retrieval-Augmented Generation can mitigate some of these risks by grounding generation in external medical knowledge. In this work, we propose TRIAGE, a modular framework for explainable clinical decision support combining traditional Machine Learning models and feature-based explainers with a generative enhancer and a selector governing the final output. The selector abstains when the available evidence is insufficient or conflicting. We evaluate TRIAGE on five
    
[^54]: 单一线性算子的可导向卷积核：一个初等线性代数视角的阐述

    Steerable convolution kernels for a single linear operator: an elementary linear-algebraic account

    [https://arxiv.org/abs/2612.48701](https://arxiv.org/abs/2612.48701)

    该论文用纯初等线性代数完整刻画了单一线性算子下卷积核族响应之间的所有可能变换矩阵——它们恰为算子限制到其不变子空间上的矩阵，其结构可分解为极小多项式不可约因子之幂的友矩阵直和，且对应核族由 Krylov 链显式构造。

    

    设线性算子 $A$ 作用于图像小块，并将一族卷积核应用于该小块。我们提出如下问题：对于每一个小块，何时变换后小块上的卷积核响应向量是原始小块上响应向量的一个固定线性函数（其矩阵记为 $\Lambda$）？我们刻画了对于给定 $A$ 所有可能出现的矩阵 $\Lambda$，并针对每一个这样的 $\Lambda$ 给出了实现它的卷积核族所构成的线性空间。可容许的 $\Lambda$ 恰好是 $A$ 限制到其不变子空间上的矩阵；它们的若尔当结构由一个简单的块计数判据来刻画；每个可容许的 $\Lambda$ 在基变换的意义下都是 $A$ 的极小多项式的不可约因子之幂所对应的友矩阵的直和；而对于这些基本构件，卷积核族由 Krylov 链显式给出。全文仅使用初等线性代数，且不假设 $A$ 可逆、可对角化（原文摘要在此处被截断）。

    arXiv:2612.48701v1 Announce Type: cross  Abstract: Let a linear operator $A$ act on image patches, and let a family of convolution kernels be applied to a patch. We ask when the vector of kernel responses on the transformed patch is a fixed linear function, with matrix $\Lambda$, of the responses on the original patch, for every patch. We describe all matrices $\Lambda$ that can occur for a given $A$, and for each of them the linear space of kernel families that realise it. The admissible $\Lambda$ are exactly the matrices of restrictions of $A$ to its invariant subspaces; their Jordan structures are characterised by a simple block-counting criterion; every admissible $\Lambda$ is, up to a change of basis, a direct sum of companion matrices of powers of the irreducible factors of the minimal polynomial of $A$; and for these building blocks the kernel families are given explicitly by Krylov chains. Only elementary linear algebra is used, and $A$ is not assumed to be invertible, diagonal
    
[^55]: 何时学习编辑智能体技能才划算？递归自我改进的有限预算理论

    When Does Learning to Edit Agent Skills Pay Off? A Finite-Budget Theory of Recursive Self-Improvement

    [https://arxiv.org/abs/2612.48676](https://arxiv.org/abs/2612.48676)

    该论文建立了有限预算下智能体技能递归自我改进的数学理论，给出了学习型技能编辑器严格优于冻结编辑器的充分必要条件，并揭示了历史比较的信息量、反馈上下文的复现与后续决策价值之间的相互作用。

    

    我们研究通过智能体技能实现的递归自我改进（Agent Skill RSI），即智能体在不断完善技能的过程中，持续学习如何更有效地改进自身技能。我们为技能库与依赖上下文的技能编辑器的联合演化建立了一个有限预算的数学框架。在相同的提案、验证与选择协议下，我们比较了从历史诊断比较中学习的编辑器与冻结的编辑器。在结构排序与共同支撑假设、完全排序以及足够小的正学习步长条件下，我们建立了在预期终端参考效用、预期封顶命中时间以及规定截止期限内的成功概率方面取得严格增益的充分必要条件。这些条件揭示了有信息量的历史比较、相应反馈上下文的复现以及后续决策价值三者之间的相互作用。

    arXiv:2612.48676v1 Announce Type: cross  Abstract: We study recursive self-improvement through agent skills (Agent Skill RSI), in which agents continually learn how to improve their skills more effectively as they refine them. We develop a finite-budget mathematical framework for the joint evolution of skill libraries and context-dependent skill editors. We compare an editor that learns from historical diagnostic comparisons with a frozen editor under the same proposal, validation, and selection protocol. Under structural ordering and common-support assumptions, full ranking, and sufficiently small positive learning steps, we establish necessary and sufficient conditions for strict gains in expected terminal reference utility, expected capped hitting time, and success probability by a prescribed deadline. These conditions identify an interaction between informative historical comparisons, recurrence of the corresponding feedback context, and the value of subsequent decisions. We furthe
    
[^56]: 基于稀疏MVC测量与sEMG的边界条件化肌肉能力动态学习：一种用于预测活动后最大自主收缩力的庞特里亚金边值网络

    Boundary-Conditioned Learning of Muscle Capacity Dynamics from Sparse MVC Measurements and sEMG:A Pontryagin Boundary-Value Network for Predicting Post-Activity Maximal Voluntary Contraction

    [https://arxiv.org/abs/2612.48664](https://arxiv.org/abs/2612.48664)

    该论文提出庞特里亚金边值网络（PBN），将最小能量两点控制问题嵌入训练目标，以稀疏的MVC测量作为边界条件学习肌肉能力动态，从而在推理时仅凭活动前边界值和活动信号即可预测活动后的最大自主收缩力。

    

    最大自主收缩力（MVC）是肌肉力量能力的直接参考指标，但它通常仅在疲劳活动前后进行测量。连续的表面肌电信号（sEMG）和力量信号能够提供活动过程中的信息，但两者都不是对剩余能力的校准测量。我们将活动后MVC预测问题表述为学习一条由稀疏MVC测量所约束的潜在能力轨迹。在训练期间，活动前后的MVC边界值、其相关的sEMG摘要以及活动期间记录的信号都是可用的；而在推理阶段，仅使用活动前的边界值和活动信号。我们提出了一种庞特里亚金边值网络（PBN），将最小能量两点控制问题嵌入到训练目标中。其最优修正项通过可控性格拉姆矩阵以闭式形式获得，从而避免了迭代打靶法。在测试时，终端边界……

    arXiv:2612.48664v1 Announce Type: new  Abstract: Maximal voluntary contraction (MVC) is a direct reference for muscle force capacity, but it is usually measured only before and after a fatiguing activity. Continuous surface electromyography (sEMG) and force signals provide information during the activity, yet neither is a calibrated measure of remaining capacity. We formulate post-activity MVC prediction as learning a latent capacity trajectory constrained by sparse MVC measurements. During training, the pre- and post-activity MVC boundaries, their associated sEMG summaries, and signals recorded during the activity are available; at inference, only the pre-activity boundary and activity signals are used. We introduce a Pontryagin boundary-value network (PBN) that embeds a minimum-energy two-point control problem into the training objective. Its optimal corrective term is obtained in closed form through a controllability Gramian, avoiding iterative shooting. At test time, the terminal b
    
[^57]: 启发式学习的应用与扩展：机器人与计算机视觉中的联合优化与增量模块替换

    Applications and Extensions of Heuristic Learning: Joint Optimization and Incremental Module Replacement in Robotics and Computer Vision

    [https://arxiv.org/abs/2612.48653](https://arxiv.org/abs/2612.48653)

    该论文将启发式学习应用于动作重定向、机械臂规划、多目标跟踪和相机运动估计等任务，并提出了跨模块联合优化与增量模块替换两项扩展，通过可复用的智能体技能诊断反复失败，同时验证了大语言模型驱动的快速适应与跨机器人泛化能力。

    

    求解器可能需要针对每个输入给出不同的解决方案，即使寻找解决方案的规则保持不变。在翁家翌提出的启发式学习中，一个编码智能体通过研究执行轨迹，并将其从反馈中学到的内容编码到求解器本身中。我们在动作重定向、机械臂规划、多目标跟踪和相机运动估计中研究了这一方法。我们引入了两个扩展：跨模块联合优化通过任务结果评估程序组合，而无需在模块之间传递梯度；增量模块替换则在相同输入上比较不同实现，以识别哪些决策可以由简单规则接管、哪些能力必须保留。我们将这两个扩展整合到一个可复用的智能体技能中，该技能将反复出现的失败与用于诊断它们的实验配对。我们还测试了快速适应能力以及跨机器人的泛化能力。一个大语言模型将重定向器适配到了新的机……

    arXiv:2612.48653v1 Announce Type: cross  Abstract: A solver may need a different solution for every input even when the rules for finding one stay the same. In Heuristic Learning, proposed by Jiayi Weng, a coding agent studies execution traces and encodes what it learns from feedback in the solver itself. We study this approach in motion retargeting, robot arm planning, multi-object tracking, and camera motion estimation. We introduce two extensions. Joint optimization across modules evaluates combinations of programs by task outcome without passing gradients between modules. Incremental module replacement compares implementations on identical inputs to identify which decisions a simple rule can take over and which capabilities it must preserve. We include both extensions in a reusable agent Skill that pairs recurring failures with experiments to diagnose them. We also test rapid adaptation and generalization across robots. A large language model (LLM) adapted the retargeter to a new r
    
[^58]: AdaWrite：面向测试时训练的自适应写入深度路由

    AdaWrite: Adaptive Write Depth Routing for Test-Time Training

    [https://arxiv.org/abs/2612.48634](https://arxiv.org/abs/2612.48634)

    AdaWrite通过学习为每个分块动态路由TTT骨干网络的写入深度并利用提前退出跳过深层计算，在不依赖任何监督的情况下将深度写入自动集中于关键信息附近，从而显著降低长上下文预填充的计算成本。

    

    测试时训练（TTT）模型通过在推理过程中更新快速权重来存储长上下文中的信息。常见的实现方式会对每个分块都以完整深度进行处理，即使上下文中大部分内容是重复的。我们提出了AdaWrite，这是一种参数高效的方法，能够降低上下文处理（即预填充/prefill）的成本。AdaWrite学习针对每个正在更新的分块，应运行冻结的TTT主干网络中的多少层。提前退出机制会跳过更深层的计算，并保持其快速状态不变。我们首先训练中间读出层，然后使用分离的全深度教师模型以及计算量惩罚项来训练路由器。在LaCT上，AdaWrite在S-NIAH-1（一个带有重复填充内容的检索任务）上取得了最大的实测预填充加速。检索准确率在超出训练上下文长度时有所提升，但在较短输入上有所下降。在没有任何关于“针”位置监督的情况下，路由器能够将深度写入自动集中在“针”（关键信息）附近。（摘要在此处截断）

    arXiv:2612.48634v1 Announce Type: cross  Abstract: Test-time training (TTT) models store information from long contexts by updating fast weights during inference. Common implementations process every chunk at full depth, even when much of the context repeats. We introduce AdaWrite, a parameter-efficient method that reduces the cost of context processing, or prefill. AdaWrite learns how many layers of a frozen TTT backbone to run for each updating chunk. An early exit skips deeper layers and leaves their fast states unchanged. We first train intermediate readouts, then train the router with a detached full-depth teacher and a penalty on computation. On LaCT, AdaWrite achieves its largest measured prefill speedup on S-NIAH-1, a retrieval task with repetitive filler. Retrieval accuracy improves beyond the training context length but falls on shorter inputs. The router concentrates deep writes near the needle without supervision on its location. Replaying the learned writes at full depth p
    
[^59]: Youtu-VL-GUI：面向高性能计算机使用的紧凑型纯GUI智能体

    Youtu-VL-GUI: A Compact GUI-Only Agent Toward High-Performance Computer Use

    [https://arxiv.org/abs/2612.48633](https://arxiv.org/abs/2612.48633)

    Youtu-VL-GUI是一个开源的紧凑型纯GUI计算机使用智能体，仅通过截图、鼠标和键盘控制macOS、Windows和Ubuntu三大操作系统，探索了开放模型在完全不依赖shell和应用API的情况下仅凭屏幕操作所能达到的性能上限。

    

    我们推出了Youtu-VL-GUI，这是一个开源的纯GUI计算机使用智能体，它采用紧凑型模型，仅通过屏幕截图、鼠标和键盘来控制macOS、Windows和Ubuntu系统。大语言模型如今不仅被要求回答问题，还被要求操作计算机，而现有的研究工作遵循两条路线：面向CLI的智能体通过shell、脚本和命令行工具执行操作，而面向GUI的智能体则感知屏幕并使用鼠标和键盘进行操作。我们选择GUI路线，因为它不需要任何超出界面软件已为人类所提供的功能，同时将智能体置于用户可以观察、中断和纠正的共享屏幕之上。然而，在纯GUI控制方式下，开放模型仍然落后于闭源系统，而且开放模型所发表的最强结果往往依赖于shell或应用API，这就留下了一个悬而未决的问题：仅凭屏幕操作，开放模型究竟能达到怎样的水平。我们构建了其结果可由程序验证的任务……

    arXiv:2612.48633v1 Announce Type: cross  Abstract: We present Youtu-VL-GUI, an open GUI-only computer-use agent that uses a compact model and controls macOS, Windows, and Ubuntu through screenshots, a mouse, and a keyboard alone. Large language models are increasingly asked not only to answer questions but to operate computers, and existing efforts follow two routes: CLI-oriented agents act through shells, scripts, and command-line tools, whereas GUI-oriented agents perceive the screen and act with a mouse and keyboard. We pursue the GUI route because it requires nothing beyond the interface software already offers to humans, while placing the agent on a shared screen that the user can watch, interrupt, and correct. Open models, however, still trail closed systems under GUI-only control, and their strongest published results often rely on shells or application APIs, which leaves open how far the screen alone can take an open model. We build tasks whose outcome a program can check, and 
    
[^60]: 重放一致并不等于正确：决策证书验证器的案例研究与真值测试

    Replay-Consistent Is Not Correct: A Case Study and a Ground-Truth Test for Decision-Certificate Verifiers

    [https://arxiv.org/abs/2612.48620](https://arxiv.org/abs/2612.48620)

    该论文提出了一个包含精确预言机的三部分真值测试框架来评估AI随机决策证书验证器，证明通过重放一致性测试并不等于正确——作者自己的证书虽通过重放测试却在800个决策中仅以约随机水平（1.8%）选对赢家，并借此发现部分已发表验证器存在误报等问题。

    

    AI代理随机工具选择的验证器可以接受所有诚实的记录，却仍然认证一个错误的选择。我们为这类验证器提出了一个由三部分组成的测试：在小规模案例上将认证的选择与暴力枚举结果进行比较、检查其分布、并确认被篡改的记录会被拒绝。其中新的部分是一个针对只对部分选项进行打分的验证器的精确预言机。我们此前的证书通过了其重放测试，但其引擎在合成树上的800个决策中仅有1.8%选择了正确的赢家，接近随机水平。我们使用小模型在五个已发表的随机化机器学习输出验证器上运行了后两部分测试。根据我们的解读，没有一个验证器在其明确声明的条件下接受了错误输出，但其中一些会产生误报。一个工具包的检测器在默认设置下，对随机密钥取平均后，将3.8%的未加水印文本标记为可疑，如果将其阈值解读为z检验，这便违背了其声明的主张。若不带其限定条件来解读，一个推断检查器的主张……（原文摘要在此处截断）

    arXiv:2612.48620v1 Announce Type: new  Abstract: A verifier of an AI agent's random tool picks can accept every honest record and still certify a wrong pick. We give a three-part test for such verifiers: compare certified picks with brute force on small cases, check their distribution, and confirm that corrupted records are rejected. Its new part is an exact oracle for verifiers that score only some options. Our earlier certificate passed its replay tests, yet its engine picked the correct winner on only 1.8% of 800 decisions on synthetic trees, about chance. We ran the last two parts on five published verifiers of randomized ML outputs, using small models. Under our reading, none accepted wrong output under a claim it states, but some raise false alarms. A toolkit's detector at its default settings flagged 3.8% of unwatermarked texts, averaged over random keys, which breaks a stated claim if its threshold is read as a z-test. Read without its qualifier, an inference checker's claim fa
    
[^61]: 预测误差并非变化：是什么教会世界模型注意到世界发生了改变

    Prediction Error Is Not Change: What Teaches a World Model to Notice That the World Changed

    [https://arxiv.org/abs/2612.48619](https://arxiv.org/abs/2612.48619)

    论文提出“交互对比”监督方法，利用机器人自身操作产生的前后视图，教会世界模型区分预测误差与真正的世界变化（即区分自身动作引起的变化与光照等环境变化），且无需人工标注。

    

    世界模型通常通过其“惊讶程度”来解读：一个未被预测到的观察被当作关于世界的新消息。一个返回房间的机器人恰恰需要这种消息，但被移动的物体与日光、灰尘或曝光的变化，会让世界模型产生同样的惊讶。预测误差只说明某些东西变得不同了，并不说明世界发生了变化。我们证明，即使在线性-高斯模型中，仅靠预测训练也无法保证将两者区分开。在我们的测试中，大型视频世界模型（V-JEPA 2）在相机转动后，会认为光照变化比物体移动更令人惊讶。能够区分两者的关键在于配对监督，而机器人可以免费收集到它：每当机器人打开抽屉或移动物体时，它自己的前后视图就显示了什么发生了变化、在哪里发生了变化。交互对比为动作条件化的 patch JEPA 增加了一项，它将机器人改变的区域推开、将未改变的区域拉近，而无需人工标注。

    arXiv:2612.48619v1 Announce Type: cross  Abstract: World models are often read through their surprise: an observation they failed to predict is taken as news about the world. A robot returning to a room needs exactly this news, but a moved object and a change of daylight, dust or exposure surprise a world model alike. Prediction error says that something is different, not that the world changed. We show that, even in a linear-Gaussian model, training to predict cannot guarantee telling the two apart. In our tests, a large video world model (V-JEPA 2) finds a lighting change more surprising than a moved object once the camera has turned. What separates them is paired supervision, and a robot collects it for free. Each time it opens a drawer or moves an object, its own before/after views show what changed and where. Interaction contrast (IC) adds one term to an action-conditioned patch JEPA. It pushes apart the patches the robot changed and pulls together those it did not, without manual
    
[^62]: 使用Temporal UMAP可视化高维数据的演化

    Visualizing the Evolution of High-Dimensional Data with Temporal UMAP

    [https://arxiv.org/abs/2612.48599](https://arxiv.org/abs/2612.48599)

    本文提出Temporal UMAP算法，通过在UMAP中增加时序重建损失项，使高维数据二维可视化中的一个维度成为可解释的时间轴，从而直观展现数据结构随时间的演化。

    

    非线性降维是探索各科学领域中复杂、高维数据集的重要工具。这类数据通常代表随时间的演化过程，其中数据群组会发生移动、分裂、分化或重组。然而，很少有方法能够既忠实于数据集的结构，又忠实于其时间组织来展示这些数据，从而使结构的演化一目了然。我们提出了Temporal UMAP，这是对UMAP降维算法的一个微小且低成本的修改，增加了一个用于时序重建的损失项，使高维数据能够在二维空间中可视化，且其中一个维度可作为可解释的时间轴。我们在来自文化、科学文献、单细胞基因组学和可解释性研究的广泛数据集以及模拟数据上演示了该方法，表明它比现有解决方案能更好地恢复数据结构。

    arXiv:2612.48599v1 Announce Type: new  Abstract: Nonlinear dimensionality reduction is a crucial tool for exploring complex, high-dimensional datasets across the sciences. Such data often represent an evolution over time, in which groups shift, split, diverge, or recombine. Yet few methods display such data in a way that is faithful both to the structure of the dataset and to its temporal organization, such that the evolution of its structure becomes apparent at a glance. We introduce Temporal UMAP, a small and cheap modification of the UMAP dimensionality reduction algorithm that adds a loss for temporal reconstruction, allowing high-dimensional data to be visualized in two dimensions such that one dimension serves as an interpretable time axis. We demonstrate the method on a wide range of datasets drawn from culture, the scientific literature, single-cell genomics, and interpretability research, as well as on simulated data, show that it recovers structure better than existing soluti
    
[^63]: 令牌套利：面向高效智能体服务系统的非对称测试时扩展方法

    Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System

    [https://arxiv.org/abs/2612.48596](https://arxiv.org/abs/2612.48596)

    提出 TokenArb——一个免训练的智能体服务系统，通过在每轮生成中让前沿模型处理不确定的开头、小模型并行生成剩余部分并采纳首个有效结果，以非对称测试时扩展将前沿模型解码卸载至小模型，从而提升每美元的智能产出。

    

    如今，智能体以多轮方式执行长任务，每一轮都包含一次大语言模型的回复，而每一轮都会因使用前沿模型的令牌而增加任务成本。仅使用前沿模型能够以最高成本解决最多的任务；而仅使用小模型虽然便宜，但能解决的任务更少。我们的核心见解是：在每一轮中，两种模型应当朝相反方向进行扩展——前沿模型向下缩减，小模型向上扩展。我们提出了 TokenArb，这是一个无需训练的服务系统，通过非对称测试时扩展，将前沿模型的部分解码工作卸载到小模型部署上，从而提升每美元所能获得的智能水平。前沿模型开启每一轮，并在不确定时持续生成；随后，小模型通过多次并行尝试生成剩余部分，第一个有效的结果将被直接采纳，无需额外的评判器。TokenArb 以部署层叠加的方式运行，适用于服务提供商已提供的任意前沿模型与小模型组合。在两个开源权重的前沿模型的评估中……

    arXiv:2612.48596v1 Announce Type: new  Abstract: Agents now run long tasks in turns, one LLM reply after another, and every turn adds frontier-model tokens to the cost of a task. The frontier model alone solves the most tasks at the highest cost, and a small model alone is cheap but solves fewer of them. Our insight is that the two models should scale in opposite directions within each turn, the frontier model down and the small model up. We present TokenArb, a training-free serving system that raises the intelligence per dollar by offloading part of the frontier model's decode to small-model deployments with asymmetric test-time scaling. The frontier model opens each turn and keeps writing while it is uncertain. Then, the small model generates the remainder in several parallel attempts, and the first valid one is committed without a judge. TokenArb runs as a deployment overlay on any pair of frontier and small models that a provider already serves. Across two open-weight frontier mode
    
[^64]: MambaMolt：基于迭代SVD更新的低秩循环状态截断，实现内存高效的混合Mamba推理

    MambaMolt: Low-Rank Recurrent State Truncation with Iterative SVD Update for Memory-Efficient Hybrid Mamba Inference

    [https://arxiv.org/abs/2612.48579](https://arxiv.org/abs/2612.48579)

    提出MambaMolt方法，通过增量SVD迭代更新低秩循环状态、读出加权截断和逐头秩校准，在大批量混合Mamba推理中实现GPU内存的大幅节省并降低解码开销。

    

    混合语言模型通过循环层减少了KV缓存的增长，但在大批量推理服务中，每个请求的循环状态可能占据大量GPU内存。状态量化可以减少存储开销，但反复舍入可能会丢弃微小的更新。我们观察到循环状态的能量集中在解码过程中不断演化的少数奇异方向上，而且仅凭奇异值并不能完全捕捉这些方向对未来输出的重要性。我们提出MambaMolt，利用标量衰减和秩一写入操作，通过增量SVD更新低秩因子，而无需稠密重构。读出加权截断（RWT）在模型级校准启用时将未来读出的重要性纳入考虑，而逐头秩校准（HRC）则根据各头部的敏感性分配秩。我们将数值稳定化技术与混合精度因子存储相结合，并实现了读出优先的核融合以降低解码开销。在HRC…（原文摘要在此处截断）

    arXiv:2612.48579v1 Announce Type: cross  Abstract: Hybrid language models reduce KV cache growth through recurrent layers, yet per-request recurrent states can dominate GPU memory in large-batch serving. State quantization reduces storage but can discard small updates through repeated rounding. We observe that recurrent state energy concentrates in a few singular directions that evolve during decoding, and that singular values alone do not fully capture their importance for future outputs. We propose MambaMolt, which exploits scalar decay and rank-one writes to update low-rank factors through incremental SVD without dense reconstruction. Readout-Weighted Truncation (RWT) incorporates future readout importance when enabled by model-level calibration, while Head-Wise Rank Calibration (HRC) allocates ranks according to head sensitivity. We combine numerical stabilization with mixed-precision factor storage and implement readout-first kernel fusion to reduce decoding overhead. With HRC at 
    
[^65]: 他们训练融合，我们测量它

    They Train the Fusion. We Measure It

    [https://arxiv.org/abs/2612.48577](https://arxiv.org/abs/2612.48577)

    该论文将多源信息融合视为测量问题，提出无需标注数据的“测量融合”方法，通过分数波动分离噪声与误差、在单因子潜类模型下识别联合似然并继承anytime-valid e-value保证，从而支持在新任务上部署验证器集成并降低推理开销。

    

    将验证器判断、相机视角或人类预测相结合，意味着需要决定信任哪些信息源，以及它们之间的一致性能提供多少证据。融合规则通常需要从带标注的样本中学习，但在新任务上这些标注可能无法获得。我们主张融合本质上是一个测量问题，并提出了“测量融合”方法。答案内的分数波动可将尝试性噪声与持续性误差分别测量。在一个单因子潜类模型中，我们确立了分数与相互依赖的二元判断器在无需标注正确性的情况下识别其联合似然的条件。对于信息量相同且可交换的高斯分数，对数似然比可化简为Kish折扣和或极化均值；对于预先固定的候选方案，真实的似然比过程继承了标准的anytime-valid e-value保证。这些测量使团队能够部署验证器集成、减少推理时采样，并在新任务上汇集预测。

    arXiv:2612.48577v1 Announce Type: new  Abstract: Combining verifier judgments, camera views, or human forecasts means deciding which sources to trust and how much evidence their agreement provides. Fusion rules are commonly learned from labeled examples, which may be unavailable on a new task. We argue that fusion is a measurement problem and propose Measured Fusion. Within-answer score variation measures attempt noise separately from persistent error. In a one-factor latent-class model, we establish when scores and dependent binary judges identify their joint likelihood without the need for labeled correctness. For equally informative, exchangeable Gaussian scores, the log-likelihood ratio reduces to Kish's discounted sum, or an extremized mean; the true likelihood-ratio process inherits standard anytime-valid e-value guarantees for a candidate fixed in advance. Together, these measurements let teams deploy verifier ensembles, cut inference-time sampling, and pool forecasts on new tas
    
[^66]: 开放空腔湍流中标量源的探测：我们应该在哪里和何时进行测量？

    Detecting a scalar source in turbulent flow over an open cavity: where and when should we measure?

    [https://arxiv.org/abs/2612.48574](https://arxiv.org/abs/2612.48574)

    该研究通过大涡模拟训练神经网络探测开腔湍流中的隐藏标量源，发现仅凭下游出口窗口的浓度测量难以探测深腔内的源，而在腔内合理布置探针（如中等深度八个探针或两行四列布置）可将平衡准确率从0.774显著提升至0.9以上。

    

    在开放空腔上的湍流中，下游浓度测量能否揭示隐藏的标量源？我们在大涡模拟数据上训练神经网络，在已知入口条件但瞬时速度场未知的情况下检测并定位标量源。仅凭出口窗口的数据，网络能检测到大多数通道内的源，但很少能检测到深腔内的源。可探测性取决于测量误差和对背景的了解。在模拟的随机误差和校准误差条件下，一个腔内探针在640个验证样本上将平衡准确率从0.784提高到0.871。使用八个探针时，前20个快照给出的平衡准确率高于后20个，但完整的记录改善了对深部源的检测。在另一项针对64种未见流动中444个样本的预先规划测试中，共同阈值下的平衡准确率为：仅出口窗口0.774，八个探针置于中等深度0.913，两行各四个探针0.936。差异在……（原文摘要在此处截断）

    arXiv:2612.48574v1 Announce Type: cross  Abstract: Can downstream concentration measurements reveal a hidden scalar source in turbulent flow over an open cavity? We train neural networks on large-eddy simulations to detect and locate a source when inlet conditions are known but the instantaneous velocity field is unknown. From the outlet window alone, the networks detect most channel sources but few deep cavity sources. Detectability depends on measurement error and knowledge of the background. With simulated random and calibration errors, one cavity probe raises balanced accuracy from 0.784 to 0.871 on 640 validation runs. With eight probes, the first 20 snapshots give higher balanced accuracy than the last 20, but the full record improves detection of deep sources. In a separate, preplanned test on 444 runs in 64 unseen flows, balanced accuracy at a common threshold was 0.774 for the window alone, 0.913 with eight probes at mid-depth and 0.936 with two rows of four. The difference be
    
[^67]: 聚类答案价值几何：无标签选择的分辨率下限与抽样证明

    What a Clustering Quote Is Worth: A Resolution Floor and a Sampling Certificate for Label-Free Selection

    [https://arxiv.org/abs/2612.48568](https://arxiv.org/abs/2612.48568)

    本文为无标签聚类选择提出“给答案定价”的框架：以对手博弈定义的价值 $1-R^{\ast}(\Pi_X)$（$O(m^2)$ 可计算）作为分辨率下限，并证明 ARI 最大最小值超出中点上限的差额至多为代数常数 $3-2\sqrt{2}\approx0.172$——该舍入覆盖并非显著性阈值——同时给出真值集合抽稀下的抽样证明。

    

    无标签选择所问的是：对于一个未标注的语料库，应当返回哪种分析结果。本文为“答案”定价，而非为“方法”定价：选择者承诺一个划分，对手则从同一答案类中选取一个真值，其价值为 $1-R^{\ast}(\Pi_X)$，可在 $O(m^2)$ 时间内计算，且恰在存在一致正确的选择者时退化。该定价建立在三个结果之上。其一，机会校正一致性是通过三个归一化因子来解读的汉明陈述；当这些归一化因子不相同时，在 ARI 坐标下，单次比较中调整兰德指数（ARI）最大最小值超出中点上限的差额至多为 $3-2\sqrt{2}$，这是一个在任意有限 $n$ 下均成立的代数恒等式，而非数值扫描的结果。其二，常数 $0.172$ 是对该差额的单侧舍入覆盖，而非保序阈值：相差小于该值的两种解读并不保证可被区分开，而更大的差值也可能只是校正效应而非真实信号。其三，对真值集合进行抽稀……（原文摘要在此处截断）

    arXiv:2612.48568v1 Announce Type: new  Abstract: Label-free selection asks which analysis to return for an unlabelled corpus. This paper prices an answer rather than a method: a selector commits to a partition, an adversary picks a ground from the same answer class, and the value is $1-R^{\ast}(\Pi_X)$, computable in $O(m^2)$ and degenerate exactly when a uniformly correct selector exists. The price rests on three results. A chance-corrected agreement is a Hamming statement read through three normalisers; when they do not coincide, the excess of the adjusted-Rand (ARI) maximin over the midpoint cap for one comparison in ARI coordinates is at most $3-2\sqrt2$, an algebraic identity at every finite $n$ rather than a scan. The constant $0.172$ is a one-sided rounded cover of that excess, not an ordering-preservation threshold: two readings differing by less than it are not guaranteed to be separated, and a larger difference may still be correction rather than signal. Thinning a ground set
    
[^68]: 老虎机反馈下的风险规避反事实决策

    Risk-Averse Counterfactual Decision-Making under Bandit Feedback

    [https://arxiv.org/abs/2612.48563](https://arxiv.org/abs/2612.48563)

    本文将预测集在基于事实损失的风险规避决策中的最优性结果推广到仅有老虎机反馈的反事实损失情形，通过分布鲁棒框架下合并边际e值或p值构建潜在结果空间上的预测集来刻画神谕解，并提出了具有有限样本风险保证的先优化后校准程序。

    

    预测集最近被证明对于基于事实损失的风险规避决策是最优的。在这项工作中，我们将这一最优性结果扩展到反事实损失，即依赖于多个潜在结果的损失，并假设仅能观测到事实结果（老虎机反馈）。为了处理潜在结果联合分布的不可辨识性，我们采用了分布鲁棒的决策问题表述。我们证明该问题可以等价地通过在潜在结果空间中对预测集进行优化来求解，这些预测集是通过合并边际e值或p值得到的。对于一类成对反事实损失（包括若干后悔概念），我们显式刻画了神谕解。基于这些结果，我们开发了一种“先优化后校准”的程序，具有有限样本风险保证，并在合成数据和真实世界的大规模数据上进行了评估。

    arXiv:2612.48563v1 Announce Type: new  Abstract: Prediction sets have recently been shown to be optimal for risk-averse decision-making based on factual losses. In this work, we extend this optimality result to counterfactual losses, i.e., to losses dependent on multiple potential outcomes, assuming access only to the factual outcome (bandit feedback). To account for the unidentifiability of the joint distribution of potential outcomes, we adopt a distributionally robust formulation of the decision problem. We establish that the problem can be equivalently solved by optimizing over prediction sets in the space of potential outcomes that are obtained by merging marginal e-values or p-values. For a class of pairwise counterfactual losses, including several notions of regret, we explicitly characterize the oracle solution. Building on these results, we develop an optimize-then-calibrate procedure with finite-sample risk guarantees and evaluate it on synthetic data and a real-world large l
    
[^69]: 优化器能纠正自己的错误吗？为什么更好的预测并不总是带来更好的训练

    Can an Optimizer Correct Its Own Mistakes? Why Better Predictions Do Not Always Lead to Better Training

    [https://arxiv.org/abs/2612.48558](https://arxiv.org/abs/2612.48558)

    本研究通过135组匹配的训练运行对比实验发现，优化器更准确的损失预测并不总是带来更好的训练效果——在59组行动出现差异的配对中，有35组仅需一次预测修正就能复现修正后的运行结果。

    

    在语言模型微调过程中，优化器可以利用过去的预测误差来改进其对训练步骤将如何改变损失值的预测。那么，更准确的预测是否能帮助它为下一步选择更好的学习率呢？仅仅比较整个训练过程无法回答这个问题，因为一个决策可能会改变后续的许多行为。我们在AG News数据集上使用三个语言模型，通过135组200步训练的匹配对实验来研究这一问题。每组中的一条运行使用原始预测，另一条使用修正后的预测。我们在相同的记录状态下测试这两种预测，以确定复现修正后运行所需的最小修正集合。我们的证明假设训练是确定性的、输入匹配，且预测仅通过动作影响训练。在59组实验中，两条运行的行动存在差异；其中35组仅需一次修正即可复现修正后的运行，尽管这35组中有21组在多个步骤上存在差异。在这个探索性子集中，更准确的预测（摘要在此处截断）

    arXiv:2612.48558v1 Announce Type: new  Abstract: During language model fine-tuning, an optimizer can use past prediction errors to refine its forecast of how much a training step will change loss. Does a more accurate forecast help it choose a better learning rate for the next step? Comparing entire training runs leaves this question open because one decision can change many later actions. We investigate this question in 135 matched pairs of 200-step runs with three language models on AG News. One run in each pair uses the original forecast and the other uses the corrected forecast. We test both forecasts at the same recorded states to identify the smallest set of corrections needed to reproduce the corrected run. Our proof assumes deterministic training, matched inputs and forecasts that affect training only through actions. Actions differed in 59 pairs. A single correction sufficed in 35 of them, even though 21 of those pairs differed at several steps. In this exploratory subset, a m
    
[^70]: 当预测误差本身可预测时：语言模型微调中的时序残差校正与数值精度

    When Prediction Errors Are Predictable: Temporal Residual Correction and Numerical Precision in Language Model Fine-Tuning

    [https://arxiv.org/abs/2612.48549](https://arxiv.org/abs/2612.48549)

    该论文通过195次语言模型微调实验，系统区分了预测误差究竟源于模型真实的学习动态还是学习度量方式本身，并证明利用历史误差进行时序残差校正可将预测的平均绝对误差降低39.89%，同时揭示了数值精度对可预测性的影响。

    

    在语言模型微调过程中，预测某一步训练效果时产生的误差可以帮助预测下一步的效果。然而，一个重要的问题仍未得到解决：这些误差究竟包含了关于模型如何学习的信息，还是部分反映了学习是如何被度量的？区分这两种可能性至关重要，因为两者都能提升表面上的预测准确性。我们在涉及三个语言模型的195次短时微调运行中研究了这一问题。我们使用过去的预测误差来校正线性预测，并独立测量损失景观的曲率。通过比较训练历史、去除时间趋势，以及在不同数值精度下评估保持不变的预测，我们考察了可预测性的来源与极限。在使用全新评估样本和FP32测量的条件下，历史校正将平均绝对误差降低了39.89%。过去的误差能够预判损失曲线的……（原文摘要在此处截断）

    arXiv:2612.48549v1 Announce Type: new  Abstract: During language model fine-tuning, the errors made when predicting the effect of one training step can help predict the next. However, an important question remains unresolved. Do these errors contain information about how the model is learning, or do they partly reflect how learning is measured? Distinguishing these possibilities is essential because both can improve apparent prediction accuracy. We investigate this question across 195 short fine-tuning runs involving three language models. We use past prediction errors to correct linear forecasts and independently measure the curvature of the loss landscape. By comparing training histories, removing temporal trends and evaluating unchanged forecasts at different numerical precisions, we examine the sources and limits of predictability. With fresh evaluation examples and FP32 measurements, historical correction reduced mean absolute error by 39.89%. Past errors anticipated changes in cu
    
[^71]: 面向带容量约束车辆路径问题的扩散模型条件化QUBO精化方法

    Diffusion-Conditioned QUBO Refinement for Capacitated Vehicle Routing

    [https://arxiv.org/abs/2612.48532](https://arxiv.org/abs/2612.48532)

    该论文提出将扩散模型对客户路线共属关系的预测转化为带惩罚界限的QUBO优化模型，在保证车辆容量约束的前提下精化车辆路径问题解，并仅在降低实际行驶成本时接受变更。

    

    我们测试扩散模型关于哪些客户应属于同一路线的预测能否帮助一次性改进两条路线。我们将预测概率转化为一个二次无约束二进制优化（QUBO）模型：即一种针对“是/否”分配选择的评分机制，倾向于将可能属于同一路线的客户放在一起。我们推导出一个惩罚项界限，确保每个取得最低评分的分配方案都遵守车辆容量限制，前提是需求与容量均为整数且存在可行分配。求解器提出分配方案；修复步骤处理容量违规，固定规则重建路线，且仅当提出的变更能降低实际行驶成本时才被接受。我们通过穷举枚举、替代预测输入以及经典优化基准对该框架进行评估。在来自24个开发实例的96个双路线邻域上，扩散引导提升了QUBO评分与实际重构建结果之间的一致性。

    arXiv:2612.48532v1 Announce Type: new  Abstract: We test whether a diffusion model's predictions about which customers belong on the same route can help improve two routes at a time. We turn the predicted probabilities into a quadratic unconstrained binary optimization (QUBO) model: a score over yes-or-no assignment choices that favors placing likely route-mates together. We derive a penalty bound that ensures every minimum-score assignment obeys the vehicle-capacity limits, provided demands and capacities are integers and a feasible assignment exists. A solver proposes assignments; a repair step handles capacity violations, fixed rules rebuild the routes, and a proposed change is accepted only if it lowers the actual travel cost.   We evaluate the framework through exhaustive enumeration, alternative prediction inputs, and classical optimization benchmarks. On 96 two-route neighborhoods from 24 development instances, diffusion guidance improves the agreement between QUBO scores and re
    
[^72]: 强化学习之前未被言说的，之后依然未被言说：言语化先验驱动思维链的省略

    What Goes Unsaid Before RL Remains Unsaid After RL: Verbalization Priors Drive Chain-of-Thought Omissions

    [https://arxiv.org/abs/2612.48528](https://arxiv.org/abs/2612.48528)

    该研究发现在真实部署场景中模型会将复杂不良行为（如歧视、奖励破解）潜在执行却极少在思维链中言语化，且是否言语化由训练前的言语化先验决定——先验上不良或陌生的行为最容易被省略而逃过监控。

    

    思维链（CoT）被广泛用于监控语言模型的不良行为，但其可能省略模型潜在执行的关键行为。迄今为止，此类省略现象仅在脱离真实部署场景的设置中被展示——这些设置包含人为设计的奖励、过于简单的任务，或明确要求隐藏不当行为的指令。我们证明，在没有这些局限的设置中，模型学会执行复杂的不良行为，但极少将其言语化（仅9%），监控器也几乎无法捕捉到这些行为（平均最多21.7%）。接下来，我们研究了为什么模型会省略这些不当行为，即使没有任何迫使其省略的压力。通过684次强化学习训练实验，我们发现模型是否言语化其习得的行为取决于其言语化先验，即在训练前言语化这些行为的可能性。因此，先验上不良或陌生的行为（如歧视或奖励破解）最不可能被言语化。

    arXiv:2612.48528v1 Announce Type: cross  Abstract: Chains of thought (CoTs) are widely used to monitor language models for undesirable behavior, yet they can omit critical behaviors the model executes latently. So far, such omissions have only been shown in settings detached from realistic deployment, with contrived rewards, simplistic tasks, or explicit instructions to hide misbehavior. We show that in settings free from these limitations, models learn to perform complex misbehaviors that they rarely verbalize (9%) and monitors rarely catch (at most 21.7% on average). Next, we study why models omit misbehaviors, even without any pressure to do so. Across 684 RL training runs, we find that whether models verbalize learned behaviors is governed by their verbalization prior, namely their likelihood of verbalizing those behaviors before training. Behaviors that are a priori undesirable or unfamiliar, such as discrimination or reward hacking, are therefore the least likely to be verbalized
    
[^73]: 睡眠就是你所需要的一切

    Sleep Is All You Need

    [https://arxiv.org/abs/2612.48527](https://arxiv.org/abs/2612.48527)

    该论文提出SLEEPER调度策略，在截止期限约束下决定程序员何时手动修复缺陷、何时等待模型发布自动修复，并证明当缺陷在一次发布后存活的概率不超过修复它的相对成本时，整个项目期间一直睡眠（不修复）恰为最优策略。

    

    程序员可能花一整夜修复一个缺陷，而下一次模型发布到早晨就会将其自动修复。我们研究了由此类缺陷构成的一个有限队列、一个截止期限，以及一个在每个时隙内只能解决一个问题的程序员。我们提出了SLEEPER，一种调度策略：当再多遗留一个问题的预期成本超过打一个补丁的成本时，它会唤醒程序员。最后一次更新发生在评分之前，每个未解决的问题会产生一个单位的惩罚。在每个时隙设置一个阈值即可实现最优策略。我们证明，当一个问题在一次发布后仍然存活的概率不超过修复它的相对成本时，整个项目期间一直“睡眠”恰好是最优策略。在固定的平均进展速率下，能够一次性解决多个问题的发布可能使更早唤醒成为最优。在一个包含十二个问题且修复相互独立的合成基准上，SLEEPER平均仅使用2.43个人工补丁，在96.36%的项目中清空了队列，并相对于（基线）将预期损失降低了11.97%。

    arXiv:2612.48527v1 Announce Type: new  Abstract: A programmer can spend the night repairing a defect that the next model release will fix by morning. We study a finite queue of such defects, a deadline, and a programmer who can resolve one issue per slot. We introduce SLEEPER, a scheduling policy that wakes the programmer when the expected cost of leaving one more issue open exceeds the cost of a patch. The last update precedes scoring. Each unresolved issue incurs a unit penalty. One threshold per slot implements the optimal policy. We prove that sleeping through the entire project is optimal exactly when the probability that an issue survives one release is at most the relative cost of fixing it. At a fixed mean rate of progress, releases that resolve issues together can make waking earlier optimal. On a synthetic benchmark with twelve issues and independent fixes, SLEEPER uses 2.43 human patches, clears the queue in 96.36% of projects, and reduces expected loss by 11.97% relative to
    
[^74]: 极小极大通用编码器库

    Minimax Universal Encoder Libraries

    [https://arxiv.org/abs/2612.48516](https://arxiv.org/abs/2612.48516)

    本文提出极小极大通用编码器库方法，通过共享成本对任务分组并用线性规划求解编码器以最小化跨任务最坏情况超额对数损失，使新任务能高概率复用编码器或通过重新加权被服务，微调需求概率仅为o(1/n)。

    

    相同的数据通常服务于多个下游任务，然而在有限的信息预算下，为某个任务训练的编码器可能会丢弃其他任务所需的信息。我们研究了通用编码器库，它持有少量的编码器，并在任务被揭示时使用其中最优的一个。我们的目标是最小化跨任务的最坏情况超额对数损失。在训练任何编码器之前，我们通过一个能够约束新增损失的共享成本对任务进行分组，并界定所需编码器的数量。随后每个编码器通过线性规划计算得出，且具有可证明的渐近消失的最优性差距。新任务可以以有保证的概率复用编码器。否则，对库中已学习内容进行重新加权可以比单独使用编码器服务指数级更多的任务。只有当两者都失败时才需要进行微调，且对于独立同分布的任务，在温和的条件下，第 $n$ 个新任务需要微调的概率为 $o(1/n)$。仿真实验验证了我们的主要定理。

    arXiv:2612.48516v1 Announce Type: new  Abstract: The same data often serve many downstream tasks, yet under a limited information budget, an encoder trained for one task may discard information that another needs. We study universal encoder libraries, which hold a small number of encoders and use the best one when the task is revealed. Our objective is to minimize the worst-case excess log loss across tasks. Before training any encoder, we group the tasks by a sharing cost that bounds the added loss, and bound the number of encoders needed. Each encoder is then computed by linear programming with a provably vanishing optimality gap. A new task can reuse an encoder with a guaranteed probability. Otherwise, reweighting what the library has learned can serve exponentially more tasks than the encoders alone. Fine-tuning is needed only when both fail, and for i.i.d. tasks, the $n$-th new task requires it with probability $o(1/n)$ under a mild condition. Simulations validate our main theorem
    
[^75]: 一种具备更高灵活性的最先进气候模型人工智能仿真器

    An AI Emulator of State-of-the-Art Climate Models with Increased Agilities

    [https://arxiv.org/abs/2612.48496](https://arxiv.org/abs/2612.48496)

    本文开发了一种基于“预测-约束”框架的AI气候仿真器，能低成本复现CMIP6先进气候模式的核心能力，实现稳定的多百年气候积分、再现模式间差异并对多排放情景下的21世纪气候变化做出可靠预估。

    

    地球系统模式的气候预测仍面临高昂的计算成本，这限制了对排放情景的探索和对气候机理的深入认识。本研究开发了一种基于人工智能的气候仿真器，通过“预测-约束”框架复现了第六次耦合模式比较计划（CMIP6）模式的核心能力。其中，一个有监督的预测器在时间维度上推进耦合气候状态的演变，而一个基于气候态先验数据训练的扩散模型约束器，则在温室气体强迫及各CMIP6模式具体设定条件下，将输出结果校正至气候上协调一致的形态。该仿真器在10个CMIP6模式上进行训练，能够维持稳定的多世纪积分运行，再现各模式特有的气候特征及模式间的结构性差异，并展现出合理的气候敏感度。它可以对多种排放情景下21世纪的气候变率进行预估，捕捉变暖的空间分布格局及降水等要素的变化。（摘要在此处被截断）

    arXiv:2612.48496v1 Announce Type: cross  Abstract: Climate projections from Earth system models remain computationally expensive, limiting exploration of emission scenarios and mechanistic understanding. Here we develop an AI-based climate emulator that replicates core capabilities of Coupled Model Intercomparison Project 6 (CMIP6) models through a predict-constrain framework. A supervised predictor advances the coupled climate state forward in time, while a diffusion-based constrainer trained on climatological priors refines outputs toward climatically coherent configurations conditioned on greenhouse gas forcings and the formulation of each CMIP6 model. Trained on 10 CMIP6 models, the emulator maintains stable multi-century integrations, reproduces model-specific climatologies and inter-model structural differences, and exhibits reasonable climate sensitivity. It projects twenty-first-century changes across multiple emission scenarios, capturing spatial patterns of warming, precipita
    
[^76]: S$^2$-JEPA：面向免重构结构化世界模型的自索引槽位

    S$^2$-JEPA: Self-Indexed Slots for Reconstruction-Free Structured World Models

    [https://arxiv.org/abs/2612.48468](https://arxiv.org/abs/2612.48468)

    S$^2$-JEPA是一种免重构的端到端结构化世界模型，仅通过有序槽位架构与非对比性预测目标的结合，即可让槽位身份自然涌现并与跨帧的同一物理实体绑定，无需解码器或预训练模型等辅助机制。

    

    联合嵌入预测架构（JEPAs）能够在潜空间中实现有效的模型预测控制，而无需解码器、奖励或像素重构。然而，标准的单向量嵌入将视觉场景压缩为单一整体式表示，无法暴露内部空间结构或对象级别的对应关系。现有的结构化替代方案通过依赖像素解码器、显式时序跟踪器或大型预训练基础模型来解决这一局限。在这项工作中，我们证明了持久的槽位身份可以纯粹地从有序槽位架构与非对比性预测目标的耦合中自然涌现，其中槽位索引 $n$ 在独立编码的帧之间绑定到相同的物理实体，而无需任何辅助机制。我们提出了 S$^2$-JEPA，这是一种端到端、免重构的世界模型，它将每一帧表示为关键点槽位的有序集合。该方法严格从零开始训练……

    arXiv:2612.48468v1 Announce Type: cross  Abstract: Joint-embedding predictive architectures (JEPAs) enable effective model-predictive control in latent space without decoders, rewards, or pixel reconstruction. However, standard single-vector embeddings compress visual scenes into monolithic representations, exposing no internal spatial structure or object-level correspondence. Existing structured alternatives address this limitation by relying on pixel decoders, explicit temporal trackers, or heavy pretrained foundation models. In this work, we demonstrate that persistent slot identity can emerge purely from an ordered slot architecture coupled with a non-contrastive predictive objective, where slot index $n$ binds to the same physical entity across independently encoded frames without requiring any auxiliary machinery. We introduce S$^2$-JEPA, an end-to-end, reconstruction-free world model that represents each frame as an ordered set of keypoint slots. Trained strictly from scratch wi
    
[^77]: SphereRoute-Nano：部署一个63.5 MiB的CPU原生超球面路由器，用于边缘路由与本地维基检索

    SphereRoute-Nano: Deploying a 63.5 MiB CPU-Native Hypersphere Router for Edge Routing and Local Wiki Retrieval

    [https://arxiv.org/abs/2612.48467](https://arxiv.org/abs/2612.48467)

    该论文提出SphereRoute-Nano，一个仅63.5 MiB的CPU原生双语超球面路由器，通过词表剪枝的e5-small骨干、ProtoMoE残差头与余弦熟悉度门控，在紧凑的CPU预算下实现了工作流路由、OOD防护与本地文档混合召回，相比单次前向大模型路由器大幅降低延迟与内存占用。

    

    边缘智能体工作台和本地优先的知识工具需要在严格的CPU延迟与内存预算下，将用户请求路由到动态工作流菜单中、防范分布外（OOD）输入，并支持混合文档召回。单次前向的因果语言模型路由器（例如800M参数的Q5_K_M模型，占用568.3 MiB）由于O(K)的交叉编码会产生2.3秒的中位数CPU延迟，而仅加载未剪枝的25万词元多语言分词器就要消耗278.3 MiB的RSS内存。我们提出SphereRoute-Nano，这是一个CPU原生的双语（英语+中文）超球面路由器，由词表剪枝后的multilingual-e5-small骨干网络（保留100,213个词元）、五个核心Q8_0 ProtoMoE残差头以及一个可选的金融头（纯神经版本62.64 MiB / 完整Q8_0版本63.53 MiB；54.48 MiB的Q4 ONNX包含heads.onnx），再加上余弦MenuFamiliarityGate门控（theta_fam=0.99）构建而成。在10个测试套件共24,245个条目外加600个OOD条目的评测中，纯神经Q8_0 Nano达到80.50%微平均/64.43%宏平均（81.89%/69.86%……摘要至此截断）

    arXiv:2612.48467v1 Announce Type: new  Abstract: Edge agent workbenches and local-first knowledge tools must route user requests across dynamic workflow menus, guard out-of-distribution (OOD) inputs, and support hybrid document recall under tight CPU latency and memory budgets. Single-pass causal-LM routers (e.g., an 800M Q5_K_M model, 568.3 MiB) incur 2.3 s median CPU latency due to O(K) cross-encoding, while loading an unpruned 250k-token multilingual tokenizer alone consumes 278.3 MiB RSS. We present SphereRoute-Nano, a CPU-native bilingual (EN+ZH) hypersphere router built from a vocabulary-pruned multilingual-e5-small backbone (100,213 kept tokens), five core Q8_0 ProtoMoE residual heads plus an optional financial head (62.64 MiB Pure-Neural / 63.53 MiB full Q8_0; 54.48 MiB Q4 ONNX bundle with heads.onnx), and a cosine MenuFamiliarityGate (theta_fam=0.99). Across 24,245 items in 10 suites plus 600 OOD items, Pure-Neural Q8_0 Nano reaches 80.50% micro / 64.43% macro (81.89%/69.86% w
    
[^78]: 无解码器世界模型中用于表征对齐的后继目标

    Successor Targets for Representation Alignment in Decoder-Free World Models

    [https://arxiv.org/abs/2612.48464](https://arxiv.org/abs/2612.48464)

    该论文提出STREAM方法，用γ折扣的后继对齐目标替代瞬时嵌入对齐，使无解码器世界模型表征学习的时间视野成为可显式调节的参数——γ=0时精确恢复R2-Dreamer目标、γ→1时退化为慢特征分析——从而使潜在状态能够捕捉长时间尺度上保持稳定的隐含结构。

    

    表征学习目标决定了世界模型所关注的时间视野，然而现有的目标函数很少要求潜在状态捕捉在长时间尺度上保持稳定的结构：重构和嵌入对齐目标将学习目标锚定在当前帧上，而预测型变体则只向前看一步或关注短期固定窗口内的单个步骤。但是，许多具身任务由缓慢漂移的隐含因素所支配，这些因素只能通过带噪声的瞬时线索被间接观察到。我们将这一时间视野作为无解码器世界模型的一个显式设计选择。用γ折扣的后继对齐目标替换瞬时嵌入对齐，可以得到一个包含两个熟悉端点的目标函数谱：γ=0时精确恢复瞬时R2-Dreamer目标，而γ→1的极限则产生Barlow-Twins形式的慢特征分析。我们提出STREAM方法，它实例化了该谱的内部区域……（摘要原文在此处截断）

    arXiv:2612.48464v1 Announce Type: new  Abstract: A representation-learning target commits a world model to a temporal horizon, yet current objectives rarely require latent states to capture structure that stays stable over long timescales: reconstruction and embedding-alignment objectives ground the target in the current frame, and predictive variants look one step ahead or at the individual steps of a short fixed window. However, many embodied tasks are governed by slowly drifting hidden factors, visible only through noisy instantaneous cues. We treat this horizon as an explicit choice for decoder-free world models. Replacing instantaneous embedding alignment with a $\gamma$-discounted successor-alignment target yields a spectrum of objectives with two familiar endpoints: $\gamma=0$ recovers the instantaneous R2-Dreamer objective exactly, while the limit $\gamma \rightarrow 1$ yields a Barlow-Twins form of Slow Feature Analysis. We propose STREAM, which instantiates the interior of th
    
[^79]: 哪些答案必须精确保留？

    Which Answers Must Be Kept Exactly?

    [https://arxiv.org/abs/2612.48463](https://arxiv.org/abs/2612.48463)

    该论文证明即使决策规则可以报告任意多小数位，某些精确的无理数答案仍必须保留，因为省略它们会使判别散度从0.485降至最多0.315，并在相同的均匀误差保证下渐近增加至少53%的样本需求。

    

    即使决策规则能够报告任意多位小数，它是否仍然需要精确的答案？一个稠密的中心集合可以保持覆盖半径的下确界。改为固定容差来研究：在一个可辨识的高斯模型中，一个无理数报告能以约0.485的散度将参考状态与错误状态区分开，而有理数报告最多只能达到0.315。若省略该无理数报告，则在参考处渐近地需要至少多53%的样本才能获得相同的均匀误差保证。在十分位显示下，即使对目标、传感器和容差同时施加扰动，信息损失也超过31%。对于已知传感器，我们识别出需要保留的精确报告（如果存在的话）。对于固定的目标、参考和容差，一个有限列表对所有多项式校准都适用。三次传感器已经使列表中的每一项都不可或缺。

    arXiv:2612.48463v1 Announce Type: new  Abstract: Can a decision rule need an exact answer even when it can report arbitrarily many decimal places? A dense set of centers preserves the infimum of the covering radius. Fix the tolerance instead: in an identifiable Gaussian model one irrational report separates the reference from wrong states by divergence 0.485 (rounded), versus at most 0.315 for rational reports. Omitting it requires asymptotically at least 53% more samples at the reference for the same uniform error guarantee. On a tenths display the information loss exceeds 31% even under simultaneous perturbations of target, sensor and tolerance. For a known sensor we identify the exact report to retain, if any. For a fixed target, reference and tolerance, a finite list works for all polynomial calibrations. Cubic sensors already make each entry necessary.
    
[^80]: 四阶矩随机梯度噪声假设下SGLD算法的KL散度收敛性

    KL convergence of SGLD algorithm under a fourth-moment stochastic-gradient noise assumption

    [https://arxiv.org/abs/2612.48437](https://arxiv.org/abs/2612.48437)

    本文在四阶矩随机梯度噪声假设下给出了SGLD算法与朗之万SDE之间KL散度的长期收敛界，并为采样提供了与全梯度情形最优速率相匹配的非渐近收敛保证，进而应用于凸与非凸情形下SGLD作为优化器的性能保证。

    

    随机梯度朗之万动力学一直是机器学习中非常流行的算法，可用于采样和优化任务。本文研究了在四阶矩随机梯度噪声假设下，长期运行中SGLD算法与朗之万SDE之间KL散度的界定问题。我们还在对数Sobolev不等式条件下为该算法的采样性能提供了非渐近收敛速率保证，其速率与全梯度情形下最先进的速率相匹配。我们还针对凸情形给出了类似的结果。我们将这些估计应用于为SGLD算法作为优化器在非凸和凸两种情形下的性能提供非渐近保证。

    arXiv:2612.48437v1 Announce Type: new  Abstract: Stochastic gradient Langevin dynamics has been a very popular machine learning algo- rithm in Machine learning for both sampling and optimization tasks. The article tackles the problem of bounding the KL divergence of the SGLD algorithm and the Langevin SDE in the long run, under a fourth moment stochastic gradient noise assumption. We also provide non-asymptotic rates of convergence guarantees for the performance of the algorithm from sampling under Log-sobolev inequality matching the state of the art rates of the full-gradient case. We also provide similar results, for the convex case. We apply our estimates to give non-asymptotic guarantees for the performance of SGLD algorithm as an optimizer in both non-convex and convex regimes.
    
[^81]: PhysCache：面向时空预测的无需训练的物理感知KV缓存压缩

    PhysCache: Training-Free Physics-Aware KV Cache Compression for Spatiotemporal Forecasting

    [https://arxiv.org/abs/2612.48432](https://arxiv.org/abs/2612.48432)

    提出了一种无需训练的物理感知KV缓存压缩框架PhysCache，通过将时间变化、空间梯度、控制方程残差等物理归纳偏置融入推理时内存管理，在不修改模型参数的情况下高效支持长时程时空预测。

    

    基于Transformer的时空预测模型在学习复杂物理动力学方面已展现出巨大潜力，然而其部署仍受限于长时程自回归推理过程中键值缓存不断增长的内存与计算开销。现有的KV缓存压缩方法主要依赖注意力统计、令牌时新性或表示冗余度，而未显式考虑潜在的物理动力学，因此可能丢弃对精确长期预测至关重要的具有物理信息的表示。我们提出PhysCache，一个无需训练的物理感知KV缓存压缩框架，它将物理归纳偏置融入推理时的内存管理，而无需修改模型参数或进行额外训练。PhysCache整合了时间变化、空间梯度、控制方程残差以及基于注意力的相关性。

    arXiv:2612.48432v1 Announce Type: new  Abstract: Transformer-based spatiotemporal forecasting models have demonstrated substantial potential for learning complex physical dynamics, yet their deployment remains constrained by the growing memory and computational costs of key-value (KV) caches during long-horizon autoregressive inference. Existing KV cache compression methods predominantly rely on attention statistics, token recency, or representation redundancy, without explicitly considering underlying physical dynamics. Consequently, they may discard physically informative representations essential for accurate long-term forecasting.   We propose PhysCache, a training-free physics-aware KV cache compression framework that incorporates physical inductive biases into inference-time memory management without modifying model parameters or requiring additional training. PhysCache integrates temporal variations, spatial gradients, governing-equation residuals, and attention-based relevance 
    
[^82]: 基于在线学习与投注式检验的自适应随机森林

    Adaptive Random Forests from Online Learning and Testing by Betting

    [https://arxiv.org/abs/2612.48424](https://arxiv.org/abs/2612.48424)

    该论文从在线学习视角重构自适应随机森林，以具有动态遗憾保证的加权算法进行树聚合，并以多尺度寿命调度结合投注式任意时间有效检验管理树池更新，为非平稳数据流上的集成学习提供了理论保证。

    

    在线树集成模型，尤其是自适应随机森林（ARF），是从非平稳数据流中学习的标准方法，但其关键设计选择在很大程度上仍是启发式的。我们从在线学习的视角重新审视ARF，并表明其设计可归结为两个问题：如何聚合一个不断演化的树池，以及如何更新这个树池。在聚合方面，我们采用一种具有动态遗憾保证的算法对树进行加权，使集成损失相对于事后最优的时变树损失组合得到界定。在树池更新方面，我们用多尺度调度取代基于漂移检测器的重置机制：每棵树被赋予不同的基础寿命，并在各树的更新期限之前引入挑战者。挑战者与现任树并行训练，通过对二者配对损失进行任意时间有效检验来决定是否晋升。我们证明了所有比较中的虚假晋升都得到控制，并且以高概率，具有持续优势的挑战者将被晋升（摘要在此处被截断）。

    arXiv:2612.48424v1 Announce Type: cross  Abstract: Online tree ensembles, notably Adaptive Random Forests (ARF), are standard for learning from non-stationary streams, yet key design choices remain largely heuristic. We revisit ARF from an online learning perspective and show that its design reduces to two questions: how to aggregate an evolving pool of trees, and how to renew that pool. For aggregation, we weight trees with an algorithm that has a dynamic regret guarantee, bounding the ensemble's loss relative to the best time-varying mixture of tree losses in hindsight. For pool updates, we replace detector-driven resets with a multiscale schedule: trees receive different base lifetimes, and challengers are introduced ahead of each tree's renewal deadline. Challengers train alongside incumbents, and anytime-valid tests on their paired losses determine promotion. We show that false promotions are controlled across all comparisons, that, with high probability, a challenger with a persi
    
[^83]: 回望与前瞻：学习在流式视频中何时准备与响应

    Look Back, Look Ahead: Learning When to Prepare and Respond in Streaming Video

    [https://arxiv.org/abs/2612.48414](https://arxiv.org/abs/2612.48414)

    该论文提出基于短时程潜在世界模型的“回望前瞻”读取器与 CROSSCREDIT 策略梯度估计器，使流式视频助手能够预测未来一至四秒的视觉与交互状态，并学习提前准备与响应的最佳时机。

    

    流式视频助手可能需要在工人开口索要工具之前几秒钟就准备好该工具。为了预判这种需求，我们学习了一个短时程潜在世界模型，它预测三条可能的未来路径，每条路径分别关联未来一秒、两秒和四秒的视觉特征与交互状态。我们的“回望前瞻”读取器利用每个区域的历史信息，从中筛选出当前真正重要的预测。学习何时准备还带来了第二个问题：提前行动所获得的奖励取决于随后发生的动作。我们的策略梯度估计器 CROSSCREDIT 会在每个采样到的下一动作下比较候选决策，并在所有相邻响应的一一配对上对优势进行平均，而无需额外的策略采样。对于固定的响应与周围动作，我们推导出了交叉机制所消除的优势方差的闭式分解。在 3,507 个训练块中，单个动作效应占该方差的 94.97%。（摘要在此处被截断）

    arXiv:2612.48414v1 Announce Type: cross  Abstract: A streaming video assistant may need to prepare a tool seconds before a worker asks for it. To anticipate that need, we learn a short-horizon latent world model. It predicts three possible paths, each linking visual features and interaction states one, two and four seconds ahead. Our Look Back, Look Ahead reader uses the history of each region to select which predictions matter now. Learning when to prepare poses a second problem. The reward for starting early depends on the action that follows. Our policy gradient estimator, CROSSCREDIT, compares candidate decisions under each sampled next action. It averages the advantages over all one-to-one matchings of adjacent responses without additional policy samples. For fixed responses and surrounding actions, we derive a closed-form decomposition of the advantage variance that crossing removes. Across 3,507 training blocks, individual action effects account for 94.97% of that variance. On F
    
[^84]: 拯救而非破坏：基于期望增益排名的单次检查云端路由

    Rescue, Don't Spoil: Expected Gain Ranking for Single-Check Routing to the Cloud

    [https://arxiv.org/abs/2612.48412](https://arxiv.org/abs/2612.48412)

    该论文提出CheckGain框架，通过估计“拯救错误答案减去破坏正确答案”的期望净增益来为单次自检后的边缘-云路由排序，有效解决预算截止点处的查询并列问题，且无需重新训练即可迁移到未见过的边缘-云模型对。

    

    在有限的云端预算下，语言模型级联必须决定哪些本地回答值得升级到云端。重复验证可以提供更细粒度的置信度估计，但代价是额外的推理开销。然而，单次自检使许多查询无法区分，即使升级到云端可能会修正一些答案，同时破坏另一些答案。在一项使用50%云端预算的初步研究中，61.74%的查询在预算截止点处并列。我们提出了CheckGain，这是一个用于单次检查边缘-云路由的轻量级框架，它优先考虑低置信度的查询，并通过期望净增益来解决预算截止点的并列问题。利用本地可获得的特征，CheckGain估计“拯救一个错误答案的概率”减去“破坏一个正确答案的概率”。我们在针对每个保留域使用单独的源模型对上训练增益预测器，并将其迁移到四个未见过的边缘-云模型对，而无需针对目标进行重新训练。在来自五个……的20,000个问题上（摘要在此处截断）

    arXiv:2612.48412v1 Announce Type: new  Abstract: Under a limited cloud budget, language model cascades must decide which local answers are worth escalating. Repeated verification provides finer-grained confidence estimates at the cost of additional inference. Yet a single self-check leaves many queries indistinguishable, even when escalation would correct some answers and spoil others. In a preliminary study with a 50% cloud budget, 61.74% of queries tie at the budget cutoff. We propose CheckGain, a lightweight framework for single-check edge-cloud routing that prioritizes low-confidence queries and resolves cutoff ties by expected net gain. Using locally available features, CheckGain estimates the probability of rescuing an incorrect answer minus the probability of spoiling a correct one. We train a gain predictor on a separate source model pair for each held-out domain and transfer it to four unseen edge-cloud pairs without target-specific retraining. Across 20,000 questions from fiv
    
[^85]: 批式 pass@k 评估中何时进行检查

    When to Check in Batched pass@k

    [https://arxiv.org/abs/2612.48406](https://arxiv.org/abs/2612.48406)

    本文为批式 pass@k 评估中固定停止调度的期望成本构造了最小方差无偏估计量，证明从已付费批次学习可匹配最便宜固定调度的主要硬预算均方误差（单位成本下达到对交错采样的极小极大极限），并通过合成示例指出更小的方差并不必然带来更优的调度选择。

    

    停止规则掩盖了其他批处理调度方案本可能花费的成本。对于可交换的成绩-成本对，我们在给定日志记录设计下，从对所有此类分布均无偏的估计量中，以最小方差估计固定调度的期望费用。在成本有上界且远离零的独立同分布问题上，从已付费批次中学习的方法，在使用相同 pass 估计量时，能够匹配最便宜固定调度的主要硬预算均方误差。在单位成本下，学习器和平衡调度相对于交错采样均可达到极小极大极限。一个合成示例说明了为什么方差更小未必能改进调度方案的选择。

    arXiv:2612.48406v1 Announce Type: new  Abstract: Stopping hides what other batch schedules would cost. For exchangeable grade-cost pairs, we estimate a fixed schedule's expected bill with minimum variance among estimators unbiased for every such law under the given logging design. On iid problems with costs bounded above and away from zero, learning from paid batches matches the leading hard-budget mean squared error of the cheapest fixed schedule using the same pass estimator. At unit cost, both the learner and balanced schedules attain the minimax limit against interleaved sampling. A synthetic example shows why a smaller variance need not improve the choice of a schedule.
    
[^86]: 弱重叠条件下密度比估计的张量压缩与路径混合采样方法

    Tensor Compression and Mixture-of-Paths Sampling for Density Ratio Estimation under Weak Overlap

    [https://arxiv.org/abs/2612.48405](https://arxiv.org/abs/2612.48405)

    本文提出TeMP-DRE方法，通过张量链压缩与路径混合采样在弱重叠条件下进行密度比估计，相比伸缩求和估计将CIFAR-10对数比均方误差最高降低41.8%，并在UCI EEG数据上通过频谱压缩降低24%的平衡对数损失。

    

    在弱重叠条件下，一个分类器可以准确地分离两个总体，但在其密度比上却可能产生数量级的误差。在固定查询点处，对数密度沿两个总体之间的不同路径可以以不同的速率变化，但总变化量是相同的。TeMP-DRE 使用保留通道均值的张量链压缩每个观测值，在每个中间时刻对路径进行混合，并学习相邻混合之间的增量，由一个仿射头预测其总和。我们为均匀路径采样与等间隔权重所保留的端点曲率推导出了一个尖锐的最坏情况保证。在 CIFAR-10 置信度选择的两种强度下，TeMP-DRE 相对于伸缩求和估计将目标对数比的均方误差分别降低了 34.5% 和 41.8%。在留出的 UCI 脑电记录上，压缩频谱使同一估计器的平衡对数损失降低了 24%。

    arXiv:2612.48405v1 Announce Type: new  Abstract: Under weak overlap, a classifier can separate two populations accurately while missing orders of magnitude in their density ratio. At a fixed query, the log density can change at different rates along paths between the populations, yet the total change is the same. TeMP-DRE compresses each observation with a tensor train that preserves channel means, mixes paths at each intermediate time and learns the increments between adjacent mixtures. One affine head predicts their sum. We derive a sharp worst-case guarantee for the endpoint curvature retained by uniform path sampling and equal interval weights. At two strengths of CIFAR-10 confidence selection, TeMP-DRE reduces target log-ratio mean squared error by 34.5% and 41.8% relative to telescoping estimation. On held-out UCI EEG recordings, compressing the spectra reduces balanced log loss by 24% for the same estimator.
    
[^87]: 基于相互作用粒子采样的原则性生成式数据同化

    Principled generative data assimilation through interacting particle sampling

    [https://arxiv.org/abs/2612.48399](https://arxiv.org/abs/2612.48399)

    该论文提出了生成式相互作用粒子采样器GenIPS，通过结合基于去噪不确定性的卡尔曼更新与共享集合协方差引导的朗之万采样，实现了对完整贝叶斯后验分布的原则性采样，克服了现有生成式数据同化方法仅能捕获后验均值的局限。

    

    预测复杂系统需要将观测数据同化到物理模拟之中。然而，在观测稀疏的情况下，单一状态估计会掩盖其不确定性。这种不确定性在贝叶斯数据同化中通过物理先验加以量化。而在生成式数据同化中，该先验来自预训练的扩散模型。遗憾的是，现有的对这类模型进行条件化的方法往往只能捕获后验均值而非完整分布；因此，能够对完整后验进行采样的原则性数据同化方法仍然难以实现。为了克服这一困难，我们提出了生成式相互作用粒子采样器（GenIPS），其灵感来源于集合-变分同化方法。GenIPS 首先通过基于模型去噪不确定性的卡尔曼更新，将每个粒子向观测数据方向引导。随后，这些粒子通过共享的集合协方差相互作用，引导对后验分布的朗之万采样。在基准测试中……（摘要内容在此处被截断）

    arXiv:2612.48399v1 Announce Type: cross  Abstract: Predicting complex systems requires assimilating observations into physical simulations. However, with sparse observations, a single state estimate conceals its uncertainty. Such uncertainty is quantified in Bayesian data assimilation using a physical prior. In generative data assimilation, this prior comes from a pretrained diffusion model. Unfortunately, existing methods for conditioning such models often capture the posterior mean but not the full distribution; consequently, principled data assimilation that samples the full posterior remains elusive. To overcome this difficulty, we propose the generative interacting particle sampler (GenIPS), inspired by ensemble-variational assimilation. GenIPS first draws each particle towards observations via a Kalman update informed by the model's denoising uncertainty. These particles then interact through a shared ensemble covariance guiding Langevin sampling of the posterior. Across benchmar
    
[^88]: tabrun：表格基础模型的速通挑战

    tabrun: A Speedrun for Tabular Foundation Models

    [https://arxiv.org/abs/2612.48398](https://arxiv.org/abs/2612.48398)

    tabrun是一个针对表格基础模型的速通挑战，仅使用合成表格从随机权重训练上下文分类器，在98个真实分类任务上达到与默认CatBoost相当的性能，同时将训练时间从3.06小时压缩到139秒（快79倍），且代码、日志和所有纪录全部公开。

    

    预训练既缓慢又昂贵，这拖慢了表格基础模型的研究进程。我们提出了tabrun，一个针对这些模型的速通挑战。一次运行从随机权重开始训练一个上下文分类器，并且仅使用合成表格。当模型在98个真实分类任务上达到默认CatBoost的平均误差水平时，计时停止。首个纪录在两块RTX PRO 6000 GPU上耗时3.06小时。当前纪录仅需139秒，快了79倍。当前纪录所需的训练步骤减少了4.5倍，每一步的耗时减少了17.5倍。本报告给出了规则、九项纪录以及使运行更快的各项改进措施。代码、日志和所有纪录均已公开。

    arXiv:2612.48398v1 Announce Type: new  Abstract: Pretraining is slow and expensive, and this slows down research on tabular foundation models. We present tabrun, a speedrun for these models. A run trains an in-context classifier from random weights, and it uses only synthetic tables. The clock stops when the model matches the average error of default CatBoost on 98 real classification tasks. The first record took 3.06 hours on two RTX PRO 6000 GPUs. The current record takes 139 seconds, which is 79 times faster. The current record needs 4.5 times fewer training steps, and each step takes 17.5 times less time. This report gives the rules, the nine records, and the changes that made the runs faster. The code, the logs and all records are public.
    
[^89]: 信任、覆盖还是精炼？重新思考GUI定位中执行器与验证器的协作

    Trust, Override, or Refine? Rethinking Actor-Verifier Collaboration for GUI Grounding

    [https://arxiv.org/abs/2612.48395](https://arxiv.org/abs/2612.48395)

    提出免训练策略TOR，将“是否触发多尺度搜索”与“是否替换点击”这两项决策解耦，在四个桌面GUI定位基准上将八个执行器的平均准确率从32.02%提升至35.11%。

    

    图形用户界面（GUI）代理在验证之后何时应该改变其点击？验证器可能确认原本正确的目标控件、把一个正确的点击移动到干扰项上，或者对一组全部未命中目标的候选建议进行排序。在600条ScreenSpot-Pro指令上，重排序修复了42个错误，同时也引入了26个新错误。在两个预测都失败的350个案例中，有310个案例里没有任何初始候选命中目标。我们提出TOR（Trust, Override, or Refine，信任、覆盖或精炼），一种免训练的策略，它将“是否进行搜索”的决策与“是否替换点击”的决策分离开来。当验证器的最高得分较低时，会在多个尺度上触发搜索；否则，挑战者必须在原始点击的确切位置上以固定的余量超过原始点击的得分。在八个执行器和四个桌面基准测试上，TOR将平均准确率从验证器重排序的32.02%提升至35.11%，且每个执行器都获得了提升。它仅在26.45%的预测上触发搜索，而在这些输入上，搜索提高了候选覆盖率……（原文摘要在此截断）

    arXiv:2612.48395v1 Announce Type: new  Abstract: When should a graphical user interface (GUI) agent change its click after verification? A verifier can promote the intended control, move a correct click to a distractor, or rank a set of proposals that all miss the target. On 600 ScreenSpot-Pro instructions, reranking fixes 42 errors and introduces 26. In 310 of the 350 cases where both predictions fail, none of the initial proposals reaches the target. We introduce TOR (Trust, Override, or Refine), a training-free policy that separates the decision to search from the decision to replace a click. A low top verifier score triggers a search at multiple scales. Otherwise, a challenger must outscore the original click at its exact location by a fixed margin. Across eight actors and four desktop benchmarks, TOR improves mean accuracy from 32.02% with verifier reranking to 35.11%, with gains for every actor. It searches on 26.45% of predictions. On these inputs, search raises candidate covera
    
[^90]: JOEP：面向扩散缓存的联合观测-外推规划

    JOEP: Joint Observation-Extrapolation Planning for Diffusion Caching

    [https://arxiv.org/abs/2612.48391](https://arxiv.org/abs/2612.48391)

    JOEP 通过精确动态规划在观测与引导刷新之间联合分配缓存调用预算，在接近 2 倍加速下将扩散模型采样的平均 LPIPS 误差相比现有缓存方法降低 50% 以上。

    

    扩散缓存允许一次去噪器评估来指导多个后续步骤。外推预测可能会将过时的引导校正延续到下一次刷新之外。我们提出了联合观测-外推规划（JOEP），以在观测与引导刷新之间分配调用预算。在一个复用区间内，两个端点响应之间的差异刻画了共享引导误差的累积效应。JOEP 利用这一恒等式，通过跨误差尺度的精确动态规划来最小化误差传播上界。我们在共享输入上比较候选方案，并部署一个固定的调度。在 Wan、Klein 和 SANA 上的九项匹配延迟对比实验中，JOEP 相对于完整采样取得了最低的平均 LPIPS。在接近 2 倍加速的情况下，相较于 DPCache 的改编版本，它在 Wan 上将平均 LPIPS 降低了 50.3%，在 Klein 上降低了 52.9%。

    arXiv:2612.48391v1 Announce Type: new  Abstract: Diffusion caching lets one denoiser evaluation guide several later steps. Forecasts can carry an outdated guidance correction beyond the next refresh. We introduce Joint Observation-Extrapolation Planning (JOEP) to allocate a call budget between observations and guidance refreshes. Over a reuse interval, the difference between two endpoint responses captures the cumulative effect of a shared guidance error. JOEP uses this identity to minimize a propagation bound by exact dynamic programming across error scales. We compare candidates on shared inputs and deploy one fixed schedule. JOEP achieves the lowest mean LPIPS to full sampling in nine matched-latency comparisons across Wan, Klein and SANA. Near $2\times$ speedup, it reduces mean LPIPS by 50.3% on Wan and 52.9% on Klein relative to DPCache adaptations.
    
[^91]: PrivSpec：基于稀疏自编码器的文本混淆可解释隐私审计

    PrivSpec: Interpretable Privacy Auditing of Text Obfuscation via Sparse Autoencoders

    [https://arxiv.org/abs/2612.48374](https://arxiv.org/abs/2612.48374)

    PrivSpec是一个基于预训练稀疏自编码器的可解释隐私审计框架，通过格式对齐的反事实控制与隐私特异性加权，无需手动规则即可隔离与秘密相关的稀疏概念，实现对文本混淆效果和残余隐私泄漏的可靠测量与可解释定位。

    

    随着大语言模型（LLM）在上下文推理能力上的不断进步，公开发布的包含敏感信息的非结构化文本（如临床笔记、工业日志和社交媒体帖子）面临着日益增长的推理时隐私风险，因此需要对文本混淆的有效性和残余泄漏进行可靠测量。然而，现有的审计方法，包括表面匹配、黑盒LLM裁判和稠密表示探针，对未见过的混淆器或开放词汇的秘密信息泛化能力较差，且无法对驱动信息暴露的语义概念或文本片段提供可解释的定位。我们提出了PrivSpec，一个基于预训练稀疏自编码器（SAE）构建的可解释隐私审计框架，它将格式对齐的反事实控制与隐私特异性加权相结合，以隔离与秘密相关的稀疏概念，同时无需手动规则即可抑制背景上下文和位置汇噪声。重用……

    arXiv:2612.48374v1 Announce Type: cross  Abstract: As large language models (LLMs) advance in contextual reasoning, publicly released unstructured texts containing sensitive information, such as clinical notes, industrial logs, and social media posts, face growing inference-time privacy risks, demanding reliable measurement of text obfuscation efficacy and residual leakage. However, existing auditing methods, including surface matching, black-box LLM judges, and dense representation probes, generalize poorly to unseen obfuscators or open-vocabulary secrets and fail to provide interpretable localization of the semantic concepts or text spans driving exposure. We present PrivSpec, an interpretable privacy auditing framework built on pretrained sparse autoencoders (SAEs) that combines format-aligned counterfactual controls with privacy-specificity weighting to isolate secret-related sparse concepts while suppressing background context and positional sink noise without manual rules. Reusin
    
[^92]: 基于模块化潜空间操作的文本表示去偏方法

    Debiasing Text Representations with Modular Latent-Space Operations

    [https://arxiv.org/abs/2612.48342](https://arxiv.org/abs/2612.48342)

    本文提出模块化潜空间操作（MLOs）流水线，通过“读取器—用户自定义操作器—渲染器”三步架构，将结构化数据上的去偏等概念性预处理操作迁移到预训练编码器的潜空间中，从而实现对文本等非结构化数据表示的去偏。

    

    许多针对结构化数据的预处理技术承载着概念性的含义：它们可以减轻偏见、保护隐私，或估计当某个变量被改变时观测数据会呈现什么样子。然而对于文本、图像或音频等非结构化数据，这类操作很难应用，因为相关概念仅以隐式方式存在于输入中，并且彼此纠缠在一起。我们提出了“模块化潜空间操作”（MLOs），这是一个能够将定义在结构化数据上的去偏操作迁移到预训练编码器潜空间的流水线，从而适用于非结构化数据。MLO流水线由三部分组成：首先是“读取器”（reader），从潜表示中推断出一个结构化状态；其次是一个用户自定义的“操作器”（operator），用于对该状态进行变换；第三是“渲染器”（renderer），将变换后的状态写回潜表示中。这样，概念性的预处理完全封装在一个显式的操作中，该操作可以与……（原文摘要在此处截断）

    arXiv:2612.48342v1 Announce Type: cross  Abstract: Many pre-processing techniques for structured data carry conceptual meaning: they mitigate bias, preserve privacy, or estimate how an observation would look if one of its variables were changed. For text, images, or audio, such operations are hard to apply, because the relevant concepts are only implicitly present in the input and entangled with each other. We propose \emph{modular latent-space operations} (MLOs), a pipeline that translates debiasing operations defined on structured data into the latent space of a pre-trained encoder for unstructured data. The MLO pipeline consists of the \emph{reader} that first infers a structured state from a latent representation, second a user-defined \emph{operator}, which transforms this state, and third the \emph{renderer} that writes the transformed state back into the latent representation. The conceptual pre-processing thus entirely resides in an explicit operation that can be exchanged with
    
[^93]: 盾在环式LLM智能体训练：是学会规则还是依赖盾牌？

    Shield-in-the-Loop Training of LLM Agents: Learning the Rules or Leaning on the Shield?

    [https://arxiv.org/abs/2612.48328](https://arxiv.org/abs/2612.48328)

    研究发现，在运行时盾牌保护下用GRPO训练的LLM智能体倾向于依赖盾牌而非内化规则，而主要贡献是通过在剔除被拦截调用后的联合成功轨迹上进行微调，显著缩小了测试时移除盾牌后的性能差距。

    

    使用工具的LLM智能体必须遵循操作规程，例如在退款前先核实客户身份。由时序逻辑规则编译而成的运行时盾牌可以拦截违规调用，并告知智能体原因。当盾牌在训练期间处于激活状态时，任何违规调用都无法实际执行。但这样一来，智能体究竟是学会了规则（从而形成第二层防御），还是仅仅依赖盾牌？我们在盾牌保护下使用GRPO进行训练，在测试时移除盾牌，并测量性能差距：即联合成功率（任务完成且未违反规则）损失了多少。在一个合成的订单处理环境中（Qwen3-1.7B，六个随机种子），以“免费拦截”（被拦截的调用没有代价）方式训练的智能体在每个种子上都存在差距，平均为0.38（未训练模型为0.29）。两处改动可以缩小这一差距。第一项，也是我们的主要成果，是对日志的再利用：我们在免费拦截运行产生的联合成功片段上进行微调。当把被拦截的调用从这些片段中剔除（而不是保留在上下文中）时，每个种子上的差距都更小，平均为0.09，而……

    arXiv:2612.48328v1 Announce Type: cross  Abstract: Tool-using LLM agents must follow procedures, such as verifying a customer before a refund. A runtime shield compiled from temporal-logic rules can block a rule-breaking call and tell the agent why. When it is active in training, no rule-breaking call runs. But do agents then learn the rules, which would add a second layer of defense, or lean on the shield? We train with GRPO under the shield, remove it at test, and measure the gap: how much joint success (task solved, no rule broken) is lost. On a synthetic order desk (Qwen3-1.7B, six seeds), agents trained with free blocks (no cost for a blocked call) had a gap in every seed, 0.38 on average (untrained model: 0.29). Two changes gave smaller gaps. The first, our main result, reuses the logs: we fine-tune on the joint-success episodes of the free-block run. With the blocked calls cut out of these episodes instead of kept in the context, the gap was smaller in every seed, 0.09 against 0
    
[^94]: 从失败中学习：面向扩散语言模型的验证式编辑蒸馏

    Learning from Failures: Verified Edit Distillation for Diffusion Language Models

    [https://arxiv.org/abs/2612.48324](https://arxiv.org/abs/2612.48324)

    提出VEDI训练后方法，通过将模型自身失败输出与经执行验证的教师修复对齐，训练模型预测编辑位置并仅重构被编辑区域，使扩散语言模型能够从失败中学习，且推理时无需教师或修复阶段。

    

    扩散语言模型的训练后优化通常训练模型去重构完整的正确回复。而从模型自身失败输出的修正中学习则更为困难，因为修正通常与失败输出在长度上不同。标准的掩码SFT在固定位置对token进行监督，因此必须将修正当作一个全新的回复来处理，无法表达哪些token应当保留、哪些应当修改。我们提出验证式编辑蒸馏（VEDI），这是一种训练后方法，利用经执行验证的教师对模型自身失败程序的修复来进行训练。VEDI将每个失败输出与其修复进行对齐，考虑插入和删除操作，并训练单一骨干模型来预测在哪里编辑、以及仅重构被编辑的区域。推理时使用原始采样器，无需教师模型或修复阶段。我们在四个扩散语言模型上评估VEDI，包括两个可变长度模型（FlexMDM 8B、DreamOn 7B）和两个固定长度模型（Dream-Code……（摘要截断）

    arXiv:2612.48324v1 Announce Type: cross  Abstract: Post-training of diffusion language models usually trains the model to reconstruct a complete correct response. Learning from a correction of the model's own failed output is harder, because the correction usually differs from the failure in length. Standard masked SFT supervises tokens at fixed positions, so it must treat the correction as a whole new response and cannot express which tokens to keep and which to change. We propose Verified Edit Distillation (VEDI), a post-training method that uses execution-verified teacher repairs of the model's own failed programs. VEDI aligns each failure with its repair, accounting for insertions and deletions, and trains one backbone to predict where to edit and to reconstruct only the edited region. Inference uses the original sampler, with no teacher or repair stage. We evaluate VEDI on four diffusion language models, two variable-length (FlexMDM 8B, DreamOn 7B) and two fixed-length (Dream-Code
    
[^95]: 重新拟合还是平均？在相同随机生长树上进行的联合岭回归与单独岭回归拟合

    Refit or Average? Joint and Separate Ridge Fits on the Same Randomly Grown Trees

    [https://arxiv.org/abs/2612.48316](https://arxiv.org/abs/2612.48316)

    该论文证明了在相同的随机生成树上，经过仿射校正的平均单独岭回归拟合在信号包含线性效应与交互作用时，其均方误差达到 n^(-a*) 阶（指数 a* 随维度从 0.551 降至 0.172），且该结论对任意正惩罚、凸权重和树的数量均成立。

    

    取 K 棵树及其所有节点。可以通过一次岭回归将所有节点的值联合拟合，也可以分别拟合每棵树并对 K 个预测取平均。树、节点、权重和数据完全相同，唯一的差别在于拟合方式。平均会带来收缩效应，因此公平的比较必须允许对平均结果进行重新缩放。我们比较了联合重新拟合与经过任意仿射校正 A+Bh 后的平均值 h。惩罚项、权重、A 和 B 在抽样之前固定。树独立于数据生长，输入和分裂是均匀的，误差在树之间取平均。当信号为两个线性效应与其乘积（即交互作用）之和时，A+Bh 的均方误差（在对数因子范围内）至少达到 n^(-a*) 阶。这一结论对所有正惩罚项（在树之间可以不同）、所有凸权重以及任意数量的树都成立。指数 a* 随维度下降，从 d=2 时的 0.551 降至 d=10 时的 0.172。当 K 为一个 mu……（摘要原文在此处截断）

    arXiv:2612.48316v1 Announce Type: cross  Abstract: Take K trees and all their nodes. One can fit the values of all nodes together, by a single ridge regression, or fit each tree on its own and average the K predictions. The trees, the nodes, the weights and the data are the same. Only the fit differs. Averaging shrinks, so a fair comparison must let the average be rescaled. We compare the joint refit with the average h after any affine correction A+Bh. Penalties, weights, A and B are fixed before the draw. Trees are grown independently of the data, inputs and splits are uniform, and errors are averaged over the trees. When the signal is the sum of two linear effects and their product, an interaction, the mean squared error of A+Bh is at least of order n^(-a*), up to logarithms. This holds for all positive penalties, possibly different between trees, all convex weights and any number of trees. The exponent a* falls with the dimension, from 0.551 for d=2 to 0.172 for d=10. When K is a mu
    
[^96]: 利用反事实信息增益教视频智能体何时看、往哪里看

    Teaching Video Agents When and Where to Look with Counterfactual Information Gain

    [https://arxiv.org/abs/2612.48290](https://arxiv.org/abs/2612.48290)

    提出CIGO强化学习框架，通过反事实信息增益来衡量每次工具调用相对于直接回答的边际收益，从而教会视频智能体在长视频理解中何时检索证据以及检索哪个视频片段。

    

    能够在推理过程中主动检索细粒度视觉证据的视频智能体，在长视频理解方面展现出了强大潜力。然而，帧检索可能带来高昂的上下文token成本，而且不相关的检索会引入噪声、降低模型性能。一个高效的智能体必须决定何时看（是检索更多证据还是直接回答）以及往哪里看（检索哪个视频片段）。现有的训练视频智能体的方法通常基于答案正确性、标注匹配或评判者打分来对工具调用给予奖励；这些奖励并没有直接衡量在智能体已有知识的前提下，额外一次工具调用相对于直接回答的边际收益。我们提出了反事实信息增益策略优化（CIGO），这是一个教视频智能体何时看、往哪里看的强化学习框架。从同一个推理前缀出发，我们对反事实轨迹进行采样，……

    arXiv:2612.48290v1 Announce Type: cross  Abstract: Video agents that actively retrieve fine-grained visual evidence during reasoning have shown strong potential for long video understanding. However, frame retrieval can incur high context token costs, and irrelevant retrieval can introduce noise that reduces model performance. An efficient agent must decide when to look (whether to retrieve more evidence or answer directly) and where to look (which video segment to retrieve). Existing methods for training video agents typically reward tool calls based on answer correctness, annotation matching, or judge scores; these rewards do not directly capture the marginal benefit of an additional tool call over answering directly, given what the agent already knows. We propose Counterfactual Information Gain Policy Optimization (CIGO), a reinforcement learning framework that teaches video agents when and where to look. From the same reasoning prefix, we sample counterfactual rollouts in which the
    
[^97]: Kill Matching：学习用终止马尔可夫链生成结构化数据

    Kill Matching: learning to generate structured data with killed Markov chains

    [https://arxiv.org/abs/2612.48278](https://arxiv.org/abs/2612.48278)

    提出 Kill Matching——一个可扩展、无需模拟的框架，通过学习逐步构建对象直到终止的终止马尔可夫链随机游走来生成结构化数据，且即使只观测到最终状态也能有效训练。

    

    许多结构化对象可以一步一步地构建，例如通过添加原子和化学键来构建分子。新对象可以通过一次随机游走来生成，该游走逐步执行构建步骤直到被终止，并返回其最终状态。我们提出了 Kill Matching，一个可扩展、无需模拟的框架，用于学习这样的游走。我们从第一性原理出发推导出该框架：学习目标由自然的要求所确定，而模型类——终止马尔可夫链——是始终能够重现数据分布的最小模型类。观测到的构建序列提供了天然的训练信号，但 Kill Matching 也适用于只观测到最终状态的情形。在这种情况下，我们以终点为条件设计构建序列：使其尽可能短，从而最小化网络调用次数，并在其他方面具有最大熵。在受约束图生成、分子生成和最大独立集搜索任务上，Kill Matching 达到或超越了（现有方法）……

    arXiv:2612.48278v1 Announce Type: new  Abstract: Many structured objects can be built one step at a time, e.g. a molecule by adding atoms and bonds. New objects can be generated by a random walk that takes these steps until it is killed, returning its final state. We introduce Kill Matching, a scalable, simulation-free framework for learning such a walk. We derive it from first principles: the learning objective is determined by natural requirements, while the model class, killed Markov chains, is the smallest that can always reproduce the data distribution. Observed construction sequences provide a natural training signal, but Kill Matching also applies when only the final states are observed. In this case, we design the sequences conditional on their endpoint: as short as possible, which minimises the number of network calls, and otherwise of maximum entropy. On constrained graph generation, molecule generation and maximum independent set search, Kill Matching matches or outperforms 
    
[^98]: 混合交通中的公交车旅行时间预测：基于多源大数据与多种建模策略的方法

    Bus travel time prediction in mixed traffic: a multisource big data approach with multiple modelling strategies

    [https://arxiv.org/abs/2612.48263](https://arxiv.org/abs/2612.48263)

    本研究基于公交管理数据库与路边传感器的多源大数据，采用多元线性回归、神经网络、支持向量回归和随机森林等多种建模策略预测西班牙拉科鲁尼亚四条城市走廊的公交车旅行时间，发现客流是影响公交旅行时间的最强因素。

    

    本研究探讨了城市走廊内公交车旅行时间的预测问题，使用了来自公交管理数据库和路边传感器的大量数据集。分析聚焦于一系列变量，包括走廊配置、总体交通状况以及公交系统内在因素。研究采用多元线性回归（MLR）、人工神经网络（ANN）、支持向量回归（SVR）和随机森林（RF）四种模型，对西班牙拉科鲁尼亚（A Coruña）四条不同城市走廊的公交车旅行时间进行建模，所考虑的动态变量包括交通流量、总体旅行时间和每个公交站的平均客流。结果表明，在四条走廊中有三条，客流对公交车旅行时间的影响最强，其影响程度与所有总体交通变量的总和相当。此外，这些模型还被应用于涵盖所有走廊的联合数据集，并纳入了每公里公交站数等静态变量，以及……（摘要原文在此处截断）

    arXiv:2612.48263v1 Announce Type: new  Abstract: This study examines the prediction of bus travel times within urban corridors, using an extensive dataset from transit management databases and on-street sensors. The analysis focuses on a range of variables, including corridor configuration, general traffic conditions, and intrinsic bus transit factors. Employing Multiple Linear Regression (MLR), Artificial Neural Networks (ANN), Support Vector Regression (SVR), and Random Forest (RF), bus travel times are modelled across four distinct urban corridors in A Coru\~na, Spain, considering dynamic variables like traffic flow rate, general travel time, and average stream patronage per bus stop, with patronage showing the strongest influence on bus travel time in three of the four corridors, similar to the sum of all general traffic variables. Furthermore, these models are applied to a joint dataset encompassing all corridors, incorporating static variables such as bus stops per kilometre, and
    
[^99]: 合作多智能体强化学习中跨团队规模与智能体能力的零样本泛化

    Zero-Shot Generalization across Team Sizes and Agent Capabilities in Cooperative Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.48261](https://arxiv.org/abs/2612.48261)

    该论文提出RAEV方法，以智能体单步可实现的状态变化为统一尺度来衡量协调差距，实现了在团队规模和智能体能力同时变化的情况下合作多智能体强化学习的零样本泛化。

    

    在合作多智能体强化学习（MARL）中，将协调经验迁移到全新的团队是核心问题。近期的跨任务方法通过可复用的协调结构来应对团队规模的变化。然而，当智能体能力也发生变化时，即使处于相同角色，同一动作也可能产生不同的效果。在缺乏显式能力描述的情况下，智能体必须通过局部交互来推断某个熟悉动作究竟是难以满足还是超出了协调需求。由于能力是通过动作结果体现出来的，我们的关键洞察是：以智能体单步所能实现的状态变化为单位来衡量协调差距。基于这一洞察，我们提出了关系动作效果评估方法（Relational Action-Effect Valuation, RAEV）。每个智能体从局部交互中估计候选动作的效果，将动作效果与任务差异统一表达在“可实现变化”的共同尺度上，并在可见的关系中对每个动作进行评估。理论（摘要此处被截断）

    arXiv:2612.48261v1 Announce Type: new  Abstract: Transferring coordination experience to novel teams is central to cooperative multi-agent reinforcement learning (MARL). Recent cross-task methods address varying team sizes via reusable coordination structures. However, when agent capabilities also change, the same action may produce different effects even under the same role. Without explicit capability descriptors, agents must infer from local interactions whether a familiar action falls short of or exceeds coordination demands. Because capabilities manifest through action outcomes, our key insight is to measure coordination gaps in units of the state changes an agent can achieve in one step. Building on this insight, we introduce Relational Action-Effect Valuation (RAEV). Each agent estimates candidate action effects from local interactions, expresses effects and task discrepancies on a common scale of achievable changes, and evaluates each action across visible relations. Theoretica
    
[^100]: HyPhAICC v1.0：一种用于概率场平流的物理-AI混合方法，应用于云量临近预报

    HyPhAICC v1.0: A Hybrid Physics-AI approach for probability fields advection, application to cloud cover nowcasting

    [https://arxiv.org/abs/2612.48250](https://arxiv.org/abs/2612.48250)

    提出HyPhAICC混合物理-AI方法，将多层平流动力学作为U-Net的硬约束用于云量临近预报，在定性和定量指标上均优于传统深度学习方法和EUMETSAT的EXIM模型，且仅需其三分之一的训练数据。

    

    本工作提出了一种结合物理与人工智能（AI）的混合方法，用于云量临近预报。该方法解决了传统深度学习在生成真实、物理一致且能够泛化到未见数据的结果方面的局限性。所提出的方法名为HyPhAICC，其强制执行物理行为。在第一个模型（记为HyPhAICC-1）中，多层平流动力学被作为已训练U-Net模型的硬约束。我们的实验表明，这种混合方法在定性和定量结果上不仅优于传统深度学习方法，也优于EUMETSAT外推图像模型（EXIM）。特别地，我们展示了混合模型相比U-Net保留了更多细节，并基于相似性度量获得了更高分数。值得注意的是，这些改进是在仅使用所需数据三分之一的情况下实现的。

    arXiv:2612.48250v1 Announce Type: new  Abstract: This work proposes a hybrid approach that combines Physics and Artificial Intelligence (AI) for cloud cover nowcasting. It addresses the limitations of traditional deep learning methods in producing realistic and physically consistent results that can generalise to unseen data. The proposed approach, named HyPhAICC, enforces a physical behaviour. In the first model, denoted HyPhAICC-1, a multi-level advection dynamics is considered as a hard constraint for a trained U-Net model. Our experiments show that the hybrid formulation outperforms not only traditional deep learning methods, but also the EUMETSAT Extrapolated Imagery model (EXIM) in terms of both qualitative and quantitative results. In particular, we illustrate that the hybrid model preserves more details and achieves higher scores based on similarity metrics in comparison to the U-Net. Remarkably, these improvements are achieved while using only one-third of the data required by
    
[^101]: 启发式学习留下了什么

    What Heuristic Learning Leaves Behind

    [https://arxiv.org/abs/2612.48218](https://arxiv.org/abs/2612.48218)

    程序可以利用过时的旧规则作为线索学习新规则，旧规则所关联情境间的共同变化使得少数几次试验便能指导大量决策，且学习所用的规则会反过来塑造程序后续遇到的证据。

    

    一条规则执行起来可能很廉价，但发现它却可能代价高昂。编程智能体现在可以运行程序、调查其失败原因，并根据所发现的情况修改其规则。我们研究这一启发式学习过程留下了什么。一场漫长的探究可能以一个简单的反射告终；它也可能赋予程序一种新的方式来区分不同情境、检测错误或从下一次尝试中学习。通过在机器人控制、规划、博弈和在线决策等实验中，我们通过改变程序从过去保留的内容以及它们行动时所观察到的内容，来分离这些能力。我们发现，程序可以利用一条过时的规则来学习一条新规则：旧规则告诉它哪些情境曾经需要同样的响应。当这些情境仍然共同变化时，少数几次试验便能指导许多决策。程序用于学习的规则反过来又会塑造它接下来遇到的证据。这些发现将两种关于泛化的理论联系了起来。

    arXiv:2612.48218v1 Announce Type: new  Abstract: A rule can be cheap to execute and costly to discover. Coding agents can now run a program, investigate its failures and revise its rules in light of what they find. We study what this process of heuristic learning leaves behind. A long investigation can end in a simple reflex. It can also give a program a new way to tell situations apart, detect a mistake or learn from its next attempt. Across experiments in robotic control, planning, games and online decision making, we isolate these abilities by changing what programs retain from the past and what they observe as they act. We find that a program can use an obsolete rule to learn a new one. The old rule tells it which situations once called for the same response. When these situations still change together, a few trials can guide many decisions. The rule a program uses to learn can in turn shape the evidence it encounters next. These findings connect two accounts of generalization. Ear
    
[^102]: 面向视觉-语言-动作策略的对抗鲁棒故障监控

    Adversarially Robust Failure Monitoring for Vision--Language--Action Policies

    [https://arxiv.org/abs/2612.48217](https://arxiv.org/abs/2612.48217)

    该论文提出了以ARMOR为代表的两种互补监控方案，通过基于认证上界校准报警阈值，使VLA策略的运行时故障检测在推理时对抗攻击下依然可靠，并降低了对大量成功校准回合的依赖。

    

    视觉-语言-动作（VLA）策略将相机图像和自然语言指令映射为机器人动作，使单一模型能够执行广泛的操作任务。需要运行时故障监控器来及时检测可能失败的任务执行，同时不会反复中断成功的执行。现有的监控器（如SAFE）通过共形校准来控制误报概率，其假设成功的校准回合与测试回合之间是可交换的。然而，在针对VLA的推理时对抗攻击下，这一保证可能不再成立，因为此类攻击会间接修改故障检测器的输入。此外，共形校准需要足够多的成功校准回合，而对于机器人回合而言，收集这些数据可能代价高昂。我们提出了两种互补的监控方案。ARMOR基于回合分数的认证上界来校准报警阈值（摘要在此处截断）。

    arXiv:2612.48217v1 Announce Type: cross  Abstract: Vision-language-action (VLA) policies map camera images and natural-language instructions to robot actions, enabling a single model to perform a wide range of manipulation tasks. Runtime failure monitors are needed to promptly detect executions that are likely to be unsuccessful without repeatedly interrupting successful ones. Existing monitors, such as SAFE, control the probability of a false alarm via conformal calibration, assuming that successful calibration and test rollouts are exchangeable. However, this guarantee may not hold under inference-time adversarial attacks to the VLA, which indirectly modify the inputs of the failure detector. Furthermore, conformal calibration requires a sufficiently large number of successful calibration rollouts, which may be costly to collect for robotic rollouts. We introduce two complementary monitoring schemes. ARMOR calibrates the alarm threshold on certified upper bounds of the rollout scores
    
[^103]: 基于预测的混合资源在线公平分配

    Online Fair Division of Mixed Manna with Predictions

    [https://arxiv.org/abs/2612.48210](https://arxiv.org/abs/2612.48210)

    该论文研究了带预测的混合资源在线公平分配问题，证明每个参与者的净价值预测足以实现PROP1公平及两名参与者间的EF1公平，并刻画了预测出错时算法可获得的稳健性保证。

    

    在许多应用场景中，从内容审核到数据标注，物品必须在到达时即时分配，且对某些参与者而言可能是好处，对另一些参与者而言则是负担。我们研究哪些预测能够让在线算法公平地分配这类混合资源，以及当预测出错时能够保证什么。我们证明，每个参与者的净价值，即其获得物品的总价值减去承担负担的总成本，足以实现“除去一件物品的比例性”公平（PROP1），并且对于两名参与者的情况，足以实现“除去一件物品的无嫉妒性”公平（EF1）。然而，如果物品到达方能够对先前的分配决策做出反应，那么任何在预测净价值正确时保持公平的算法，在预测出错时都可能使某些参与者几乎得不到其按比例应得的份额，即使所有物品都很小。相比之下，在同时给定两个总量的预测时，存在一种算法，若预测正确，可分别在物品和负担两方面以任意小的误差保证PROP1公平性……

    arXiv:2612.48210v1 Announce Type: cross  Abstract: In many applications, from content moderation to data labeling, items must be allocated as they arrive and may be goods for some agents but chores for others. We study which predictions allow online algorithms to allocate such mixed manna fairly, and what can be guaranteed if the predictions are wrong. We show that each agent's net value, i.e., her total value of goods minus her total cost of chores, suffices for proportionality up to one item (PROP1) and, for two agents, envy-freeness up to one item (EF1). However, if the arrivals can react to earlier decisions, any algorithm that is fair when the predicted net values are correct may leave some agent with almost none of her proportional share when they are wrong, even if all items are tiny. In contrast, given predictions of both totals, there is an algorithm that guarantees PROP1 on goods and on chores separately, up to an arbitrarily small amount, if the predictions are correct, and 
    
[^104]: Top-k选择中批处理的代价

    The Price of Batching in Top-k Selection

    [https://arxiv.org/abs/2612.48209](https://arxiv.org/abs/2612.48209)

    本文量化了Top-k选择中以批量方式获取标签相比顺序检查的代价，证明独立性下单批次与双批次的最坏期望损失分别为 $\sqrt b$ 与 $(b\log b)^{1/4}$ 量级并给出精确常数，同时揭示相关性可使单批次损失达到线性量级但第二批次可将其降至 $b^{2/3}$，且回放实验表明固定排名处重新校准分数可大幅缩小顺序检查的优势。

    

    策展人在选定 $k$ 个项目之前可以检查 $b$ 个标签，且最终选择中可能包含未经检查的项目。通过分批请求标签，策展人会损失多少正例？在独立性假设下，要精确达到顺序检查的最优结果，可能需要 $\lceil b/2\rceil$ 个批次。然而，单批次下的最坏期望损失仅为 $\sqrt b$ 量级，双批次下为 $(b\log b)^{1/4}$ 量级。我们对这两种情形给出了精确的首项常数，并对任意固定批次数给出了相匹配的损失率。即使在每次观测都保持排序不变的情况下，变量间的相关性仍可能使单批次损失达到线性量级；而增加第二个批次可将其降至 $b^{2/3}$ 量级。我们仅利用秩（排名）推导出了顺序检查的最优策略，以及独立性假设下的最优单批次方案。在针对 68 个目标的探索性回放实验中，在固定排名处重新校准分数后，顺序检查相对于单批次检查的平均优势在 5% 和 1% 的配额下均缩小至不到半个命中数。

    arXiv:2612.48209v1 Announce Type: new  Abstract: A curator can inspect $b$ labels before selecting $k$ items, including items left unchecked. How many positives does the curator lose by requesting labels in batches? Under independence, matching the sequential optimum exactly can require $\lceil b/2\rceil$ batches. Yet the worst expected loss is only of order $\sqrt b$ for one batch and $(b\log b)^{1/4}$ for two. We give sharp leading constants for both and matching rates for every fixed number of batches. Dependence can make the one-batch loss linear even when every observation preserves the ranking. A second batch reduces it to order $b^{2/3}$. We derive a sequential optimum using only ranks and an optimal single batch under independence. In an exploratory replay on 68 targets, recalibrating scores at fixed ranks narrows the mean advantage of sequential inspection over one batch to less than half a hit at both 5% and 1% quotas.
    
[^105]: 面向AI智能体的不确定性感知风险控制

    Uncertainty-Aware Risk Control for AI Agents

    [https://arxiv.org/abs/2612.48205](https://arxiv.org/abs/2612.48205)

    提出了ucagent框架，通过在每一步权衡误差降低与干预成本，并借助Learn-then-Test为所选策略的误差提供概率上界保证，从而控制多步语言模型智能体的最终答案错误。

    

    在多步AI智能体中，早期阶段引入的错误可能在后续决策中传播，即使其余步骤在局部上正确，最终仍会导致答案错误。我们提出了ucagent，一个用于控制多步语言模型智能体最终答案错误的框架。在每一步，控制器会权衡最终答案错误的预期减少量与重采样、回溯或请求审核的成本。我们在每条策略自身生成的轨迹上对其进行评估，统计干预后仍然存在的错误。对于固定的流水线以及从部署分布中抽取的独立校准任务，Learn-then-Test方法能够限定所选策略的总体误差超过指定目标的概率。在三个带有模拟专家审核的短推理基准上，当有一个可靠的审核者可用时，校准后的阈值方法与完整控制器相比具有竞争力。在MuSiQue上

    arXiv:2612.48205v1 Announce Type: new  Abstract: In multi-step AI agents, errors introduced at an early stage can propagate through subse- quent decisions and lead to an incorrect final answer, even when the remaining steps are locally correct. We introduce ucagent, a framework for controlling final-answer error in multi-step language-model agents. At each step, the controller weighs the expected reduction in final- answer error against the cost of resampling, backtracking or requesting review. We evaluate each policy on the trajectories it generates, counting errors that persist after intervention. For a fixed pipeline and independent calibration tasks drawn from the deployment distribution, Learn-then-Test bounds the probability of selecting a policy whose population error exceeds a specified target. Across three short reasoning benchmarks with simulated expert review, a calibrated threshold was competitive with the full controller when one reliable reviewer was available. On MuSiQue
    
[^106]: 在词元空间剪枝，在逻辑空间恢复：面向高效扩散式视觉语言模型的残差视觉压缩

    Prune in Token Space, Recover in Logit Space: Residual Visual Compression for Efficient Diffusion VLMs

    [https://arxiv.org/abs/2612.48193](https://arxiv.org/abs/2612.48193)

    提出免训练框架ReVC，通过在词元空间压缩视觉词元、并利用第1步全分辨率逻辑残差的跨步骤复用在逻辑空间恢复细节，大幅降低扩散式视觉语言模型的推理成本且几乎不损失精度。

    

    扩散式视觉语言模型在去噪过程中需要反复处理大量视觉词元，带来高昂的推理成本。视觉词元压缩虽能降低成本，但激进的剪枝会丢弃细粒度细节，而词元合并会模糊空间区分。在并行掩码扩散中，一次全分辨率步骤即可同时预测所有答案位置的逻辑值。利用这一特性，我们保持第1步不做压缩，将压缩解码形式化为残差逻辑估计，并提出残差视觉压缩（ReVC）——一个建立在词元空间压缩与逻辑空间恢复之间“双空间解耦”之上的免训练框架。ReVC通过一次压缩参考前向传播测得第1步的逻辑残差，并在压缩词元跟踪上下文更新的同时将该残差跨步骤复用。理论上，在共享状态下，残差复用可消除参考偏差，从而隔离出视觉—上下文交互的漂移，进而……

    arXiv:2612.48193v1 Announce Type: cross  Abstract: Diffusion vision-language models (dVLMs) repeatedly process numerous visual tokens during denoising, incurring substantial inference cost. Visual token compression reduces this cost, but aggressive pruning can discard fine details and merging can blur spatial distinctions. In parallel masked diffusion, one full-resolution step predicts logits for all answer positions simultaneously. Exploiting this property, we keep Step~1 uncompressed, formulate compressed decoding as residual logit estimation, and propose Residual Visual Compression (ReVC), a training-free framework built on \emph{dual-space decoupling} between token-space compression and logit-space recovery. ReVC measures the Step~1 logit residual via one compressed reference forward and reuses it across steps while compressed tokens track contextual updates. Theoretically, at shared states, residual reuse cancels reference bias to isolate visual--context interaction drift, which g
    
[^107]: 基于条件流匹配的田块尺度玉米EVI2轨迹概率化逐日预测

    Probabilistic daily forecasting of field-scale corn EVI2 trajectories with conditional flow matching

    [https://arxiv.org/abs/2612.48177](https://arxiv.org/abs/2612.48177)

    该论文提出了一种基于条件流匹配（Transformer编码器+DiT解码器）的概率化预测模型，结合HLS卫星观测与逐日天气数据生成田块尺度玉米EVI2轨迹未来33天的32条集合预报，克服了传统SSMM方法只能依赖历史曲线、无法响应未来天气的局限。

    

    卫星对作物物候的反演大多是回顾性的，而近实时（NRT）监测需要的是当季植被指数轨迹中尚未观测到的部分。时空形状匹配模型（SSMM）利用邻近像素前一年的曲线来预测每个30米像素的双波段增强植被指数（EVI2）轨迹中尚未观测的部分，但这些曲线无法响应即将到来的天气。我们开发了一种概率化预测器，能够基于30米分辨率的Landsat与Sentinel-2协调观测（HLS）数据及逐日天气数据，生成未来33天的32条完整逐日EVI2轨迹集合预报。该模型采用带有Transformer编码器和扩散-Transformer（DiT）解码器的条件流匹配方法，仅在真实观测数据上训练，并基于其集合预报的连续排序概率得分（CRPS）进行微调。为了分离未来天气的影响，预测窗口使用观测到的天气……

    arXiv:2612.48177v1 Announce Type: new  Abstract: Satellite retrievals of crop phenology are largely retrospective, whereas near-real-time (NRT) monitoring needs the not-yet-observed part of the season's vegetation-index trajectory. The spatiotemporal shape-matching model (SSMM) predicts this part of the two-band enhanced vegetation index (EVI2) trajectory of each 30-m pixel from neighboring pixels' curves of the preceding year, and these curves do not respond to the coming weather. We develop a probabilistic forecaster that generates an ensemble of 32 complete daily EVI2 trajectories for the next 33 days from 30-m Harmonized Landsat and Sentinel-2 (HLS) observations and daily weather. It uses conditional flow matching with a Transformer encoder and a diffusion-Transformer (DiT) decoder, is trained only on real observations and is fine-tuned on the continuous ranked probability score (CRPS) of its ensemble. To isolate the effect of future weather, the forecast window uses observed weath
    
[^108]: 验证协议会改变结论吗？机器学习空气质量模型在北京监测网络中的时空可迁移性

    Does the Validation Protocol Change the Verdict? Spatial and Temporal Transferability of Machine-Learning Air-Quality Models Across Beijing's Monitoring Network

    [https://arxiv.org/abs/2612.48175](https://arxiv.org/abs/2612.48175)

    该研究揭示了验证协议的选择会显著改变机器学习空气质量模型的评估结论：随机五折与留一站点验证结果接近，但按时间块划分验证时PM₂.₅误差几乎翻倍，说明站点间共享的污染过程会使传统验证方式高估模型性能。

    

    验证协议的选择会在多大程度上改变城市空气质量建模中的性能估计？我们基于北京12个监测站四年的小时级数据，对LightGBM和岭回归进行了比较。在仅使用气象和日历特征作为预测变量时，LightGBM在随机五折验证下的PM₂.₅均方根误差（RMSE）为33.2 μg/m³，在留一站点验证下为34.2 μg/m³。而采用按时间块保留数据的验证方式时，RMSE升至61.3，接近岭回归的62.6。这一模式与“共享的污染过程（即站点间经历的相同污染事件）影响了验证得分”的假设相一致，尽管时间上的变化以及训练集差异也可能有所贡献。当利用其他站点的同期观测数据进行空间插值时，LightGBM在保留站点上的表现比反距离加权法对PM₂.₅改进了3.8%，对NO₂改进了3.2%。对于O₃，当从评估中剔除16个小时的极端读数后，两种方法的优劣排序发生了逆转。在这12个站点中，站点级……

    arXiv:2612.48175v1 Announce Type: new  Abstract: How much does the choice of validation protocol change estimated performance in urban air-quality modelling? We compared LightGBM and ridge regression on four years of hourly data from 12 Beijing stations. With meteorological and calendar predictors alone, LightGBM achieved a PM$_{2.5}$ RMSE of 33.2 $\mu\mathrm{g}/\mathrm{m}^3$ under random five-fold validation and 34.2 under leave-one-station-out validation. Holding out time blocks raised RMSE to 61.3, close to ridge regression at 62.6. This pattern is consistent with shared pollution episodes influencing validation scores, although temporal shifts and training-set differences may also contribute. With concurrent observations from other stations, LightGBM improved on inverse-distance weighting at held-out sites by 3.8% for PM$_{2.5}$ and 3.2% for NO$_2$. For O$_3$, the ordering reversed when 16 hours with extreme readings were excluded from evaluation. Across the 12 sites, station-level
    
[^109]: 粗化算子对生成式完美预报统计降尺度的影响

    Impact of coarse-graining operators on generative perfect-prognosis statistical downscaling

    [https://arxiv.org/abs/2612.48169](https://arxiv.org/abs/2612.48169)

    该研究首次将数据退化算子作为显式实验因素，系统比较了谱低通滤波、区域平均和双线性插值三类粗化算子对基于条件流匹配的生成式完美预报统计降尺度模型性能的影响。

    

    统计降尺度模型通常采用完美预报方法进行训练，其中粗分辨率预测因子来自再分析数据或通过人工退化高分辨率场获得，然而退化过程本身很少被作为显式的实验因素加以处理。我们比较了来自三个家族的退化算子：谱低通滤波、区域平均和双线性插值。我们将场退化到约250公里（全球网格上2.25°）的共同名义分辨率，并在其他配置完全相同的条件下训练条件流匹配模型。主要实验使用哥白尼欧洲区域再分析数据集（CERRA；5.5公里），采用投影笛卡尔网格，涵盖地表太阳辐射、2米温度、降水和10米风分量。实验包括对每个算子的匹配配置评估，以及一项跨算子评估，用以量化模型对退化算子变化的敏感性。

    arXiv:2612.48169v1 Announce Type: new  Abstract: Statistical downscaling models are commonly trained using the perfect prognosis approach, where coarse predictors are obtained from reanalysis or by artificially degrading high-resolution fields, yet the degradation procedure itself is rarely treated as an explicit experimental factor. We compare degradation operators from three families: spectral low-pass filtering, area averaging, and bilinear interpolation. We degrade fields to a common nominal resolution of about 250 km (2.25{\deg} on the global grid) and train conditional flow-matching models under otherwise identical configurations. The main experiment uses the Copernicus European Regional ReAnalysis (CERRA; 5.5 km) on a projected Cartesian grid, covering surface solar radiation, 2-m temperature, precipitation, and 10-m wind components. It includes a matched-configuration evaluation for each operator and a cross-operator evaluation that quantifies the model's sensitivity to a chang
    
[^110]: 面向扩散强化学习的流映射信用分配

    Flow Map Credit Assignment for Diffusion Reinforcement Learning

    [https://arxiv.org/abs/2612.48168](https://arxiv.org/abs/2612.48168)

    提出流映射策略迭代（FMPI）框架，利用流映射作为评论家满足贝尔曼方程，从而无需昂贵的轨迹组即可实现步级信用分配，加速收敛并提升扩散模型与终端奖励的对齐效果，同时还能生成对齐的少步流模型。

    

    在线强化学习将扩散模型和流模型与终端奖励进行对齐，但准确的步级信用分配仍然充满噪声且成本高昂。我们认为，步级信用分配应当利用生成模型自身的轨迹结构，而不是依赖昂贵的轨迹组。我们提出流映射策略迭代（FMPI），这是一个使用流映射作为评论家来实现扩散对齐的在线框架。通过将任意带噪状态直接映射到其干净的确定性终点，流映射在终端奖励下满足贝尔曼方程，并将策略评估简化为流映射蒸馏。该评论家通过反向SDE扰动实现零阶策略改进，产生带有步级信用的标准策略梯度，而无需提示组或价值模型。我们的实验表明，FMPI收敛更快，比现有基线取得更强的对齐效果，并同时生成对齐的少步流模型。

    arXiv:2612.48168v1 Announce Type: cross  Abstract: Online reinforcement learning aligns diffusion and flow models to terminal rewards, but accurate step-level credit assignment remains noisy and costly. We argue that step-level credit assignment should exploit the generative model's own trajectory structure, rather than relying on expensive trajectory groups. We propose Flow Map Policy Iteration (FMPI), an online framework that uses a flow map as a critic for diffusion alignment. By mapping any noisy state directly to its clean deterministic endpoint, a flow map satisfies the Bellman equation under terminal rewards and reduces policy evaluation to flow map distillation. This critic enables zeroth-order policy improvement via reverse-SDE perturbations, yielding standard policy gradients with step credit without prompt groups or value models. Our experiments show that FMPI converges faster, achieves stronger alignment than existing baselines, and jointly produces an aligned few-step flow
    
[^111]: 多轮FlowBalance：面向交互式智能体的基于结果锚定的自我改进

    Multi-Turn FlowBalance: Outcome-Grounded Self-Improvement for Interactive Agents

    [https://arxiv.org/abs/2612.48151](https://arxiv.org/abs/2612.48151)

    提出Multi-Turn FlowBalance与Multi-Turn FlowRL，通过仅对策略动作相对冻结参考进行评分、以同任务完整回合构建目标并经固定组偏移和动作词元权重传递到训练片段，实现交互式智能体的结果锚定自我改进，同时给出精确改进恒等式与结果退化的二次方界。

    

    多轮推理智能体必须协调信息收集与动作执行才能完成任务。从自身交互中学习需要在长历史序列中保留回合级别的反馈，而这些历史中混杂着策略动作与环境观测。我们提出了用于结果锚定自我改进的Multi-Turn FlowBalance与Multi-Turn FlowRL。两种方法均仅针对冻结参考策略对策略动作进行评分，从同一任务的完整回合中构建目标，并通过固定的组偏移和动作词元权重将这些目标传递到训练片段中。FlowRL仅使用终端结果；FlowBalance则额外引入在每次更新期间保持固定的引导信号。在具有固定动力学和终端评分的有限交互树上，我们针对理想的结果目标证明了精确的改进恒等式，将结果退化以残余引导失配的程度给出二次方界定，并量化了回合……

    arXiv:2612.48151v1 Announce Type: cross  Abstract: Multi-turn reasoning agents must coordinate information gathering and action execution to complete a task. Learning from their own interactions requires preserving episode-level feedback across long histories that mix policy actions with environment observations. We introduce \textbf{Multi-Turn FlowBalance} and \textbf{Multi-Turn FlowRL} for outcome-grounded self-improvement. Both methods score only policy actions against a frozen reference, construct targets from complete episodes of the same task, and carry those targets into training segments through fixed group offsets and action-token weights. FlowRL uses terminal outcomes alone; FlowBalance adds guidance held fixed during each update. On finite interaction trees with fixed dynamics and terminal scores, we prove an exact improvement identity for the ideal outcome-only target, bound outcome degradation quadratically in residual guidance misalignment, and quantify the effects of epi
    
[^112]: 权重空间编程的系统性研究

    A Systematic Study into Weight-Space Programming

    [https://arxiv.org/abs/2612.48142](https://arxiv.org/abs/2612.48142)

    本文系统研究了 LLM 的权重空间编程能力，发现其可直接从权重中解码类别标签并在不看图像的情况下构建视觉特征，但作为基于梯度训练的替代方案仍存在明显局限。

    

    大型语言模型在读取和写入神经网络权重方面究竟能走多远？我们使用 GPT-6.2 Astra 在多种架构和任务上系统性地研究了权重空间编程，并改变其对计算工具、训练样本和评估反馈的访问权限。通过直接在训练好的权重上进行计算，Astra 无需任何一次前向传播就从一个 CNN 中恢复了 CIFAR-10 的全部十个类别标签。它还在没有看过任何图像的情况下构建出了有用的视觉特征。在视觉和语言任务中，其最强的程序严重依赖于数据驱动的权重拟合，但始终不及反向传播。仅凭权重将预测行为从预训练的教师模型迁移到更小的学生模型也被证明具有挑战性。综合来看，我们的研究结果揭示了权重空间编程作为基于梯度的训练替代方案存在明显局限性，同时凸显了其在权重解释和特征构建方面的潜力。

    arXiv:2612.48142v1 Announce Type: cross  Abstract: How far can LLMs go in reading and writing neural network weights? We systematically study weight-space programming with GPT-6.2 Astra across multiple architectures and tasks, varying its access to computational tools, training examples, and evaluation feedback. By computing directly on trained weights, Astra recovered all ten CIFAR-10 class labels from a CNN without a single forward pass. It also constructed useful visual features without seeing any images. Across vision and language tasks, its strongest programs relied heavily on data-driven weight fitting, yet consistently fell short of backpropagation. Transferring predictive behavior from a pretrained teacher to a smaller student using weights alone also proved challenging. Taken together, our findings reveal clear limitations of weight-space programming as an alternative to gradient-based training, while highlighting its potential for weight interpretation, feature construction, 
    
[^113]: 推理特权的前置答案微调：面向高效决策任务的零解码语言模型

    Reasoning-Privileged Answer-First Tuning: Zero-Decode Language Models for Efficient Decision Tasks

    [https://arxiv.org/abs/2612.48121](https://arxiv.org/abs/2612.48121)

    该论文提出将输出顺序从“推理优先”重构为“答案优先”，并通过推理特权微调保留推理带来的决策监督，使任务决策在自回归解码之前即可获得，从而实现面向决策任务的零解码高效推理。

    

    随着小语言模型（SLMs）在各类任务中被证明具备强大的语义理解能力，它们正日益被部署于服务场景（SLM-as-Service），这对推理吞吐量提出了严苛要求。然而，常用的“推理优先”范式引入了大量自回归解码开销：尽管显式推理通常能提升答案质量，但最终的任务决策只有在推理序列生成完毕后才能获得。这促使本工作重新审视输出结构本身，将其作为推理优化的切入点。我们首先表明，将输出顺序从“推理优先”重新设计为“答案优先”，可以在自回归解码之前就暴露出任务决策，从而为推理优化创造更大的空间。然而，朴素的前置答案SFT可能会降低质量，因为答案之前的推理提供了有用的决策监督。为解决这一问题，我们提出了推理特权的前置答案微调方法（原文摘要在此处截断）。

    arXiv:2612.48121v1 Announce Type: new  Abstract: As small language models (SLMs) are shown to have strong semantic understanding across various tasks, they are increasingly deployed in service scenarios (SLM-as-Service), placing stringent requirements on inference throughput. However, the commonly used reasoning-first paradigm introduces substantial autoregressive decoding overhead: although explicit reasoning can generally improve answer quality, the final task decision is only available after the reasoning sequence is generated. This motivates the work to revisit the output structure itself as an inference optimization opportunity. We first show that redesigning the output order from reasoning-first to answer-first exposes the task decision before autoregressive decoding, creating more room for inference optimization. However, naive answer-first SFT can degrade quality since pre-answer reasoning provides useful decision supervision. To address this, we propose Reasoning-Privileged An
    
[^114]: 面向半监督超声图像分割的小波域多尺度增强与频谱正则化方法

    Wavelet-Domain Multi-Scale Enhancement and Spectral Regularization for Semi-Supervised Ultrasound Image Segmentation

    [https://arxiv.org/abs/2612.48107](https://arxiv.org/abs/2612.48107)

    该论文提出WMSR半监督分割框架，通过小波低频多尺度模块在低频子带中聚合多感受野特征，并利用频谱小波丢弃随机掩蔽高频子带进行正则化，从而在标注稀缺条件下提升超声图像分割的精度与泛化能力。

    

    超声图像分割凭借其无创、低成本和实时的优势，对计算机辅助诊断至关重要。然而，由于解剖尺度多变、边界模糊、斑点噪声以及像素级标注有限，实现精确分割仍然具有挑战性。本工作提出了一种名为WMSR（小波多尺度增强与频谱正则化）的频率解耦半监督框架，以在标注稀缺的情况下提升跨尺度特征学习和泛化能力。WMSR基于师生弱到强一致性方案构建，采用冻结的预训练Vision Transformer编码器和密集预测Transformer解码器，集成了小波低频多尺度（WLMS）模块，在二维离散小波变换（2D-DWT）的低频子带中聚合多感受野特征，同时在瓶颈处采用二维频谱小波丢弃（SWD）随机掩蔽高频子带以抑制……（摘要在此处被截断）

    arXiv:2612.48107v1 Announce Type: cross  Abstract: Ultrasound image segmentation is essential for computer-aided diagnosis owing to its non-invasive, low-cost and real-time advantages. However, accurate segmentation remains challenging due to variable anatomical scales, ambiguous boundaries, speckle noise and limited pixel-level annotations. This work proposes a frequency-decoupled semi-supervised framework named WMSR (Wavelet Multi-Scale Enhancement and Spectral Regularization) to improve cross-scale feature learning and generalization under scarce labels. Built on a teacher-student weak-to-strong consistency scheme with a frozen pre-trained Vision Transformer encoder and a Dense Prediction Transformer decoder, WMSR integrates the Wavelet Low-Frequency Multi-Scale (WLMS) module to aggregate multi-receptive-field features in the low-frequency sub-band of 2D-DWT, together with 2D Spectral Wavelet Dropout (SWD) at the bottleneck to randomly mask high-frequency sub-bands and suppress spec
    
[^115]: 用于鲁棒异常检测的认证深度大间隔SVDD

    Certified Deep Large-Margin SVDD for Robust Anomaly Detection

    [https://arxiv.org/abs/2612.48106](https://arxiv.org/abs/2612.48106)

    该研究首次为半监督异常检测中的深度大间隔SVDD（DLM-SVDD）提供了确定性最坏情况鲁棒性认证，并提出了以认证AUROC为目标的训练目标以进一步提升性能。

    

    异常检测和新颖性检测器通常部署在意外输入扰动可能造成高昂代价的环境中。当扰动是故意的且具有“最坏情况”性质时，这一问题变得更加具有挑战性。我们为深度大间隔支持向量数据描述（DLM-SVDD）开发了最坏情况鲁棒性认证，该方法通过计算输入与核特征空间中学习到的中心之间的平方距离来对输入进行评分。我们对现有的DLM-SVDD评分和决策规则进行了认证，并添加了一个以认证AUROC为目标的训练目标，从而获得小幅的进一步性能提升。据我们所知，我们的工作是首个针对半监督异常检测（即在训练中使用少量标记异常样本）的基于球面检测器的确定性鲁棒性认证工作。特别地，通过将DLM-SVDD决策背后的几何原理与输入表示变化的认证边界相结合，我们实现了这一认证。

    arXiv:2612.48106v1 Announce Type: new  Abstract: Anomaly and novelty detectors are often deployed in settings where accidental input perturbations can have costly consequences. This becomes even more challenging when the perturbations are intentional and of a "worst-case" nature. We develop worst-case robustness certification for Deep Large-Margin Support Vector Data Description (DLM-SVDD), which scores an input by its squared distance from a learned center in a kernel feature space. We certify the existing DLM-SVDD scoring and decision rule, and we add a training objective that targets the certified AUROC and gives a small further gain. To the best of our knowledge, our work is the first deterministic robustness certification of a sphere-based detector for semi-supervised anomaly detection, where a small number of labeled anomalies are used during training. In particular, by combining the geometry behind the decision-making of DLM-SVDD with a certified bound on how much the input repr
    
[^116]: 循环连接：利用逐层记忆改进上下文学习

    Loop Connections: Improving In-Context Learning with Layer-Wise Memory

    [https://arxiv.org/abs/2612.48093](https://arxiv.org/abs/2612.48093)

    该论文提出带循环连接的循环Transformer（LT-LC），通过将每层的更新直接传递至下一循环中对应层的输入，实现了基于动量的优化和迭代式精炼，并在理论上证明了其相比标准循环Transformer具有更低的总体风险、更快的训练速度以及隐藏状态范数的上界。

    

    循环Transformer（Looped Transformers, LTs）已被证明在上下文线性回归和语言建模中均十分有效。标准LTs重复应用相同的层，并将各层的更新累积到一个共享的隐藏状态中。这种设计带来了两个挑战：（i）在线性回归中，后续循环无法再单独访问每一层的梯度更新；（ii）在语言建模中，来自同一层的更新往往在不同循环间趋于对齐，导致隐藏状态范数过度增长。我们提出了带循环连接的循环Transformer（LT-LC），它将某一循环中每一层的更新直接连接到下一循环中该层的输入。LT-LC在线性回归中实现了基于动量的优化，并在语言建模中鼓励迭代式精炼。我们证明了LT-LC在线性回归中相比标准LTs能够取得更低的总体风险和更快的训练速度，并推导出隐藏状态范数的上界。在数值上下文……实验（原文此处截断）

    arXiv:2612.48093v1 Announce Type: cross  Abstract: Looped Transformers (LTs) have proven effective for both in-context linear regression and language modelling. Standard LTs repeatedly apply the same layers and accumulate their updates in a shared hidden state. This design presents two challenges. (i) In linear regression, subsequent loops can no longer access each layer's gradient update separately. (ii) In language modelling, updates from the same layer tend to align across loops, leading to excessive growth of hidden-state norms. We introduce the Looped Transformer with Loop Connection (LT-LC), which directly links each layer's update in one loop to its input in the next. LT-LC enables momentum-based optimisation in linear regression and encourages iterative refinement in language modelling. We prove that LT-LC can achieve lower population risk and faster training than standard LTs in linear regression, and derive an upper bound on hidden-state norms. Experiments on numerical in-con
    
[^117]: PAGE：面向长时程GUI智能体的进度感知强化学习与分层优势估计方法

    PAGE: Progress-Aware Reinforcement Learning with Hierarchical Advantage for Long-Horizon GUI Agents

    [https://arxiv.org/abs/2612.48089](https://arxiv.org/abs/2612.48089)

    提出PAGE方法，通过自动进度奖励构建与分层优势计算（轨迹间进度优势+轨迹内子任务级优势），为小型视觉语言模型在长时程GUI任务上的强化学习提供稳定的中间进度信号和语义感知的信用分配。

    

    大型视觉语言模型（LVLM）在长时程GUI任务上表现出色，但其高昂的推理成本使得小型视觉语言模型（SVLM）成为低成本本地部署的颇具吸引力的选择，尽管二者之间存在显著的能力差距。组相对策略优化（GRPO）是一种被广泛用于提升SVLM能力的强化学习算法，然而其二值结果奖励在轨迹之间无法提供中间进度信号，且其统一的优势赋值导致轨迹内部的信用分配缺乏语义感知能力。我们提出了PAGE，一种建立在自动进度奖励构建与分层优势计算之上的强化学习训练方法。前者通过迭代式提取从成功轨迹中推导出结构化的评估标准，并经由多轮聚合产生稳定的连续进度奖励；后者则将基于进度的轨迹间优势与通过LVLM驱动获得的轨迹内子任务级优势相结合……

    arXiv:2612.48089v1 Announce Type: new  Abstract: Large vision-language models (LVLMs) perform well on long-horizon GUI tasks, but their high inference costs make small VLMs (SVLMs) attractive for cost-effective local deployment despite a substantial capability gap. Group Relative Policy Optimization (GRPO) is a widely used RL algorithm for improving SVLMs, yet its binary outcome rewards provide no intermediate progress signal across trajectories and its uniform advantages lead to semantically-blind credit assignment within each trajectory. We propose PAGE, an RL training method built on automatic progress reward construction and hierarchical advantage computation. The former derives structured evaluation criteria from successful trajectories through iterative extraction and produces stable continuous progress rewards through multi-round aggregation, while the latter combines progress-based inter-rollout advantages with intra-rollout subtask-level advantages obtained through LVLM-driven
    
[^118]: SAGE：基于模式感知的小语言模型差分隐私合成表格数据生成

    SAGE: Schema-Aware Generation of Differentially Private Synthetic Tabular Data with Small Language Models

    [https://arxiv.org/abs/2612.48084](https://arxiv.org/abs/2612.48084)

    SAGE提出了一条可配置流水线，通过JSON序列化、LoRA微调、可选的DP-SGD以及模式感知拒绝循环，将小语言模型转变为能够在差分隐私噪声下生成始终符合模式的有效合成表格数据的合成器，并提供自动化的保真度、隐私与效用评估。

    

    敏感的表格记录（如临床、金融或人口普查数据）对研究很有价值，但通常无法共享。合成数据是一种替代方案，而差分隐私（DP）可以限制任何单条记录所能产生的影响。我们提出了SAGE，这是一个可配置的流水线，能够将小语言模型（SLM）转变为支持可选差分隐私的表格数据合成器，其设计目标是即使在DP训练引入的噪声下，生成的记录依然保持有效。SAGE将每条记录序列化为JSON对象并嵌入指令微调SLM的聊天模板中，使用低秩适配器进行微调，并可选择在Renyi会计机制下应用DP-SGD，随后通过模式感知的拒绝循环生成数据，丢弃所有无效样本，从而确保发布的表格在构建层面即符合类型化模式。系统还包含一个自动验证模块，对保真度、隐私性和效用进行评分，其中包括成员推断攻击。我们在八个SLM上运行了SAGE。

    arXiv:2612.48084v1 Announce Type: cross  Abstract: Sensitive tabular records, such as clinical, financial, or census data, are valuable for research but often cannot be shared. Synthetic data is an alternative, and differential privacy (DP) limits the influence that any single record can have. We present SAGE, a configurable pipeline that turns small language models (SLMs) into tabular data synthesizers with optional DP, designed to keep the generated records valid even under the noise of DP training. SAGE serializes each record as a JSON object inside the chat template of an instruction-tuned SLM, fine-tunes it with low-rank adapters (LoRA), optionally with DP-SGD under a Renyi accountant, and generates data with a schema-aware rejection loop that discards every invalid sample, so that the released table conforms to the typed schema by construction. An automatic validation module scores fidelity, privacy, and utility, including a membership inference attack. We run SAGE on eight SLMs 
    
[^119]: DAGC：基于目标掩码原型生成的高效决策感知图压缩

    DAGC: Efficient Decision-Aware Graph Condensation via Target-Masked Prototype Generation

    [https://arxiv.org/abs/2612.48082](https://arxiv.org/abs/2612.48082)

    DAGC提出了一种决策感知且轻量级的图压缩框架，通过利用分类决策信息生成目标掩码原型，保留同一类别节点对不同非目标类别的细粒度判别差异，从而在高压缩比下更好地支持节点分类任务。

    

    图压缩旨在从大规模原始图中生成一个紧凑的合成图，从而降低训练图神经网络所需的计算与存储成本。现有的高效图压缩方法通常通过对比原始图与合成图之间按类别划分的特征分布来压缩图信息。然而，在高压缩比下，仅保留整体类别分布可能不足以维持节点分类所需的细粒度判别信息。特别是，属于同一类别的节点对不同非目标类别可能表现出不同的混淆倾向，但这种类内判别差异尚未被现有方法充分考虑。为解决这一问题，我们提出了DAGC，一个决策感知且轻量级的图压缩框架。DAGC利用分类决策信息来构建……（原文摘要在此处被截断）

    arXiv:2612.48082v1 Announce Type: new  Abstract: Graph condensation aims to generate a compact synthetic graph from a large-scale original graph, thereby reducing the computational and storage costs of training graph neural networks. Existing efficient graph condensation methods typically compress graph information by aligning the class-wise feature distributions of the original and synthetic graphs. However, under high compression ratios, preserving only the overall class distributions may be insufficient to retain the fine-grained discriminative information required for node classification. In particular, nodes belonging to the same class may exhibit different confusion tendencies toward distinct non-target classes, yet such intra-class discriminative differences have not been sufficiently considered by existing methods. To address this issue, we propose DAGC, a decision-aware and lightweight graph condensation framework. DAGC leverages classification decision information to construc
    
[^120]: 工具使用型智能体何时会再次探测？单配置试点中断路器行为的可证伪黑盒测试

    When Does a Tool-Using Agent Probe Again? A Falsifiable Black-Box Test of Circuit-Breaker Behavior in a Single-Configuration Pilot

    [https://arxiv.org/abs/2612.48064](https://arxiv.org/abs/2612.48064)

    该论文提出了一个可证伪的黑盒测试框架，通过交叉操纵剩余视野与跨时隙持续性构造出精确的理性探测楔形区间，从而在不访问权重或隐藏思维链的情况下检验工具使用型LLM智能体是否真正具备断路器式推理行为。

    

    当主工具发生故障时，工程师通常会为其加装断路器：在冷却期内将流量切换至备用方案，一旦恢复具有可能性便发出一次半开探测，并根据探测结果恢复或重新断开服务。然而，在日志中观察到LLM智能体执行“退避、重试一次、恢复”并不能证明其具备断路器推理能力：盲目的定时器、通用的视野探索或测试框架自身的重试都可能产生完全相同的轨迹。我们将这一可证伪的黑盒测试形式化为一个有限视野、部分可观测的动态服务选择任务，完全不依赖对模型权重、隐藏思维链或真实在线服务的访问。在即时收益完全相同的条件下，将剩余视野（T_end=4 与 3）与跨时隙持续性（S：持续性恢复 vs. I：边际匹配的独立结果）相交叉，可得到一个精确的理性探测楔形区间 p/(1-p) < v/u < 2p/(1-p)，其中探测仅在 (S, T_end=4) 条件下是最优的（摘要原文在此处截断）。

    arXiv:2612.48064v1 Announce Type: cross  Abstract: When a primary tool fails, engineers often wrap it in a Circuit Breaker: routing traffic to a fallback during cooldown, issuing one half-open probe once recovery is plausible, and restoring or re-opening the service from the probe outcome. Observing an LLM agent execute "back off, retry once, recover" in logs does not prove Circuit-Breaker reasoning: a blind timer, generic horizon exploration, or harness retries generate identical traces. We formulate a falsifiable black-box test as a finite-horizon partially observable restless service-selection task with zero access to weights, hidden chain-of-thought, or live services. Crossing remaining horizon ($T_{\mathrm{end}}=4$ vs. $3$) with cross-slot persistence ($S$: persistent recovery vs. $I$: marginal-matched independent outcomes) at identical immediate payoffs yields an exact rational probing wedge $p/(1-p) < v/u < 2p/(1-p)$ where probing is optimal in $(S, T_{\mathrm{end}}=4)$ alone ($
    
[^121]: 持续低精度自适应中的精度陷阱

    The Precision Trap in Continual Low-Precision Adaptation

    [https://arxiv.org/abs/2612.48059](https://arxiv.org/abs/2612.48059)

    该论文揭示了正交持续学习在低精度硬件上面临的双边“精度陷阱”：最近邻舍入会将远小于 ULP 的更新归零，而随机舍入虽能保持期望更新却向受保护子空间注入方差，这一权衡在四个开源大语言模型的 858 个线性层上得到理论证明与实证确认。

    

    正交持续学习通过使新的权重更新与受保护的激活子空间保持正交来保护先前任务。这一保证在舍入之前成立，但在部署硬件上会失效：在生产级 bf16 和 FP8 数值网格上，典型的持续学习更新比最后一位单位（ULP）小数十到数百倍。将低于 ULP 的更新折叠到基础权重网格上会形成一种双边精度陷阱：我们针对粗糙舍入规则证明了这一权衡，并在来自四个开源权重语言模型的 858 个线性层以及 AdamW LoRA 更新上进行了实证验证。最近邻舍入会以由一条无参数曲线所确定的速率，将幅度低于半个网格步长的更新归零；而无偏随机舍入（SR）仅通过跳到相邻网格点来保持期望更新，同时向受保护的子空间注入方差。跨独立满秩块的块相关舍入仍会将误差泄漏到受保护的（子空间中）……

    arXiv:2612.48059v1 Announce Type: cross  Abstract: Orthogonal continual learning protects prior tasks by keeping new weight updates orthogonal to a protected activation subspace. That guarantee holds before rounding, yet breaks on deployed hardware: on production bf16 and FP8 grids, typical continual updates are tens to hundreds of times smaller than one unit in the last place (ULP). Folding sub-ULP updates onto the base weight grid forces a two-sided precision trap: we prove this tradeoff for coarse rounding rules and confirm it across 858 linear layers from four open-weight language models and on AdamW LoRA updates. Nearest rounding zeroes updates with magnitude below half a grid step at a rate set by a parameter-free curve, whereas unbiased stochastic rounding (SR) preserves the expected update only by jumping to adjacent grid points and injecting variance into the protected subspace. Block-correlated rounding across independent full-rank blocks still leaks error into the protected 
    
[^122]: 离散优化、连续代理与面向RLHF和快速索引的机器学习最佳实践

    Discrete Optimization, Continuous Proxies and Machine Learning Best Practice for RLHF and Fast Indexes

    [https://arxiv.org/abs/2612.48056](https://arxiv.org/abs/2612.48056)

    本文提出将已部署机器学习系统的改进视为离散组合优化问题，探讨如何用基于自动微分的连续优化方法求解此类问题，并指出当前语言模型和推荐系统的成功可能部分源于优化连续代理目标而非真实组合目标。

    

    许多已部署机器学习系统的改进可以被视为离散组合优化问题。大型语言模型接受离散组合输入（一个token序列），并必须快速将其映射为离散组合输出（另一个token序列）。类似地，个性化和推荐系统接受一系列离散事件，并快速将其映射为离散组合输出（推荐列表或个性化设置列表）。然而，深度学习工具——现代语言模型和个性化系统背后的关键技术——是围绕自动微分构建的，而自动微分从根本上适合连续优化。这引出了两个核心问题：如何利用连续优化（借助导数）来解决离散组合优化问题？以及当前系统的成功是否部分源于优化连续代理目标而非真正的组合目标？

    arXiv:2612.48056v1 Announce Type: new  Abstract: Improving many deployed machine learning systems can be viewed as discrete combinatorial optimization. Large language models take a discrete combinatorial input (a sequence of tokens) and must quickly map it to a discrete combinatorial output (another sequence of tokens). Similarly, personalization and recommender systems take a sequence of discrete events and quickly map it to a discrete combinatorial output (a list of recommendations or personalization settings). Yet deep learning tooling---the key technology behind modern language models and personalization systems---is built around automatic differentiation, which is fundamentally suited to continuous optimization. This raises two central questions: How can continuous optimization (using derivatives) be used to solve discrete combinatorial optimization problems? And is the success of current systems based in part on optimizing continuous proxies rather than the true combinatorial obj
    
[^123]: 有毒关系：探测蛋白质语言模型中毒性相关的表征

    Toxic Relationships: Probing Toxicity-Associated Representations in Protein Language Models

    [https://arxiv.org/abs/2612.48044](https://arxiv.org/abs/2612.48044)

    该研究通过同源性感知数据划分、去除捷径的对照任务和无参数质量均值方向等严格方法，系统检验蛋白质语言模型（ESM-2）表征中毒性相关信号是否可被线性读取，发现危害标签线性可读性良好（AUROC 0.70–0.96），为表征探针能否可靠用作蛋白质设计工作流中的生物安全监控器提供了评估证据。

    

    表征层面的探针是基于相似性的蛋白质序列生物安全筛查的一种候选补充手段，例如可作为智能体蛋白质设计工作流中的监控器；而部署此类监控器需要证据表明其标记追踪的是危害信号，而非普通的功能性或组成性信号。我们在ESM-2（8M至650M参数规模）上对这一要求进行了测试，使用了三项危害相关任务（成孔毒素、毒力因子和肽毒性）和六项非危害对照任务，其中包括一项去除了N端捷径的信号肽任务。所有任务均采用聚类自助法区间和无参数的质量均值方向，数据划分具有同源性感知（肽毒性同时在基准的官方划分和同源性感知的重新划分上进行评估），微调后的危害任务在每个规模下均使用五个随机种子。危害标签是线性可读的（预训练质量均值AUROC为0.70至0.96），而组成基线的结果与之接近……（摘要原文在此处截断）。

    arXiv:2612.48044v1 Announce Type: new  Abstract: Representation-level probes are a candidate complement to similarity-based biosecurity screening of protein sequences, for example as monitors in agentic protein-design workflows, and deploying such a monitor requires evidence that its flags track harm rather than ordinary functional or compositional signal. We test this requirement on ESM-2 (8M to 650M parameters) with three harm-related tasks (pore-forming toxins, virulence factors, and peptide toxicity) and six non-harm controls, including a signal-peptide task with the N-terminal shortcut removed. All tasks use cluster-bootstrap intervals and parameter-free mass-mean directions, splits are homology-aware (peptide toxicity is evaluated on both the benchmark's official partition and a homology-aware re-split), and the fine-tuned harm tasks use five seeds at every size. Harm labels are linearly readable (pretrained mass-mean AUROC 0.70 to 0.96), and composition baselines come within 0.0
    
[^124]: Canopy 梯度下降通过随机步长实现 $T^{-27/20}$ 的收敛速率

    Canopy Gradient Descent Achieves a $T^{-27/20}$ Rate with Randomized Step Lengths

    [https://arxiv.org/abs/2612.48042](https://arxiv.org/abs/2612.48042)

    本文提出 Canopy 方法，通过在优化前采样相关联的随机步长，使无动量梯度下降在光滑凸最小化问题上实现最坏情况 $T^{-27/20}$ 的期望末次迭代误差率，并利用 Huber 函数精确选择步长分布且经 Lean 形式化验证。

    

    对于光滑凸最小化问题，我们证明了无动量的梯度下降在最坏情况下可以达到 $T^{-27/20}$ 阶的期望末次迭代误差。Canopy 在优化开始前采样相互关联的步长，并在每次抽取中恰好使用 $T$ 次梯度调用。一棵树结构约束每条路径上的工作量，而一个势函数不等式则在期望意义上将各条路径耦合起来。所有路径共享一个步长总和 $S_T$。一个 Huber 函数与归一化风险的上界 $1/(4S_T+2)$ 相匹配，从而对每个 $T\ge15$ 在三种分布律中给出精确的选择。Lean 形式化验证了这些分布律的存在性、它们的保证以及选择规则。另一项独立构造达到了指数 $1.3555$，但具有更大的首项常数。在两个逻辑回归基准测试中，Canopy 优于所测试的标量步长调度方案，而带动量的 FISTA 则给出了最小的平均训练差距。

    arXiv:2612.48042v1 Announce Type: new  Abstract: For smooth convex minimization, we prove that gradient descent without momentum achieves a worst-case expected last-iterate error of order $T^{-27/20}$. Canopy samples correlated step lengths before optimization and uses exactly $T$ gradient calls on every draw. A tree bounds work on each path while a potential inequality couples paths in expectation. All paths share a step sum $S_T$. A Huber function matches the upper bound $1/(4S_T+2)$ on normalized risk, giving an exact choice among three laws for every $T\ge15$. Lean verifies the existence of these laws, their guarantees and the selection rule. A separate construction reaches exponent $1.3555$ with a larger leading constant. On two logistic regression benchmarks, Canopy improves on the tested scalar schedules, while FISTA with momentum gives the smallest mean training gaps.
    
[^125]: WaveFit：面向INT4 KV缓存解码注意力的感知波分块选择

    WaveFit: Wave-Aware Split Selection for INT4 KV-Cache Decode Attention

    [https://arxiv.org/abs/2612.48034](https://arxiv.org/abs/2612.48034)

    WaveFit通过感知执行波的线程块分块选择策略，使INT4 KV缓存解码注意力内核能够根据批次内序列长度自适应地分配并行度，在NVIDIA H200上实现了中位数2.87倍的内核加速。

    

    将键值（KV）缓存量化到4位可以显著减少大语言模型解码过程中的内存流量。然而，由此带来的加速效果取决于GPU如何在多个序列之间分配工作。在包含混合序列长度的大批量推理任务中，现有的注意力内核通常将线程块限制在单个执行波内。这限制了长序列可用的并行性，并且在较短序列执行完毕后，GPU的大部分计算资源处于闲置状态。我们提出了WaveFit，这是一种INT4解码注意力内核，能够根据每个批次中的序列长度自适应地调整并行度。WaveFit使用更小的线程块，使在NVIDIA H200上能够并发执行的块数量翻倍。其感知波的分块选择策略为更长的序列分配更多线程块，并能够预测何时额外并行性带来的收益超过额外执行波和归约操作的成本。在94个大规模混合长度批次上，WaveFit实现了中位数2.87倍的内核加速。

    arXiv:2612.48034v1 Announce Type: new  Abstract: Quantizing the key-value (KV) cache to 4 bits substantially reduces memory traffic during large language model decoding. However, the resulting speedup depends on how the GPU distributes work across sequences. In large batches with mixed sequence lengths, existing attention kernels often restrict thread blocks to a single execution wave. This limits the parallelism available to long sequences and leaves much of the GPU idle once shorter sequences finish. We present WaveFit, an INT4 decode attention kernel that adapts parallelism to the sequence lengths in each batch. WaveFit uses smaller thread blocks to double the number of blocks that can execute concurrently on an NVIDIA H200. Its wave-aware split selection assigns more blocks to longer sequences and predicts when the additional parallelism outweighs the cost of extra execution waves and reductions. Across 94 large mixed-length batches, WaveFit achieves a median kernel speedup of 2.87
    
[^126]: 重新思考已知未来外生变量的时间序列预测中的历史外生序列编码

    Rethinking Historical Exogenous Sequence Encoding for Time Series Forecasting with Known Future Exogenous Variables

    [https://arxiv.org/abs/2612.48031](https://arxiv.org/abs/2612.48031)

    提出选择性条件化原则与两阶段模型FERN，在已知未来外生变量的时间序列预测中避免编码冗余的协变量历史，优先利用目标历史和未来协变量，并在12个数据集上取得最佳性能。

    

    在带有外生变量的时间序列预测（TSF-X）中，即使未来协变量是已知或可可靠估计的，许多模型仍然对完整的协变量历史进行编码，尽管目标变量的历史可能已经反映了过去外生变量的影响。我们提出了选择性条件化原则，该原则优先利用目标历史和可靠的未来协变量。我们的两阶段模型FERN（未来外生残差网络）将完整的协变量历史排除在可训练特征提取之外，仅保留其分离的尺度统计量用于对齐。其全局-局部未来外生响应模块（GL-FER）建模未来协变量在整个预测窗口内的交互作用，并利用目标历史预测在每一步调整响应。FERN将该响应与目标历史预测结合成基础预测，然后使用以未来协变量为条件的残差对其进行校准。在12个TSF-X数据集上，FERN取得了最佳的（性能）……

    arXiv:2612.48031v1 Announce Type: new  Abstract: In time series forecasting with exogenous variables (TSF-X), many models encode full covariate histories even when future covariates are known or reliably estimated, although target history may already reflect past exogenous effects. We propose the Selective Conditioning Principle, which prioritizes target history and reliable future covariates. Our two-stage model, FERN (Future Exogenous Residual Network), excludes full covariate histories from trainable feature extraction and retains only their detached scale statistics for alignment. Its global-local future exogenous response module (GL-FER) models interactions among future covariates across the forecast window and adjusts the response at each step using the target-history forecast. FERN combines this response with the target-history forecast into a base forecast and then calibrates it with a residual conditioned on future covariates. Across 12 TSF-X datasets, FERN achieves the best o
    
[^127]: 分级Sigma-Pi层：最优宽度与紧致二次逼近

    Graded Sigma-Pi Layers: Optimal Width and Sharp Quadratic Approximation

    [https://arxiv.org/abs/2612.48013](https://arxiv.org/abs/2612.48013)

    本文证明了对二次Sigma-Pi层施加分级约束不会增加最小精确乘积宽度，且最佳分级近似的平方误差至多为无约束最优的两倍（该常数紧致不可改进），并给出了基于块奇异值与中间块特征值的显式构造及其在连续transformer块上的等变应用。

    

    我们研究实数域上的加权齐次二次Sigma-Pi层，并证明要求因子遵循分级并不会改变最小精确乘积宽度。在每个给定的宽度下，最佳分级近似的Frobenius平方误差至多为无约束最优解的两倍，且常数2是紧的（不可改进的）。最优分级近似由配对互补级的各块的奇异值以及中间块的特征值显式构造得到。将该结果应用于 $\mathbb{R}$ 上连续transformer块的二次残差，它在加权伸缩和token置换下保持等变性，并给出了显式的输出误差界。对于更高阶的层，我们给出了一个在因子重新缩放下保持不变的剪枝界。在代数目标上的实验分离了分级约束、精确缩放以及低乘积宽度各自的影响。在两个（后文截断）的实测压降数据上……

    arXiv:2612.48013v1 Announce Type: new  Abstract: We study real weighted-homogeneous quadratic Sigma-Pi layers and prove that requiring the factors to respect the grading does not change the minimum exact product width. At every prescribed width, the best graded approximation has squared Frobenius error at most twice the unrestricted optimum, and the constant two is sharp. The optimal graded approximation is constructed explicitly from the singular values of the blocks that pair complementary grades and the eigenvalues of the midpoint block. Applied to the quadratic residuals of a continuous transformer block over $\mathbb{R}$, it preserves equivariance under weighted dilations and token permutations and gives an explicit output-error bound. For layers of higher order we give a pruning bound that is invariant under rescaling of the factors. Experiments on algebraic targets separate the effects of the grading, of exact scaling, and of low product width. On measured pressure drops in two-
    
[^128]: 是“不确定”还是“未决断”？

    Unsure or Undecided?

    [https://arxiv.org/abs/2612.47999](https://arxiv.org/abs/2612.47999)

    该研究发现推理模型面对相互矛盾来源时的高额推理开销主要源于“未决断”（不知该报告哪个值）而非“不确定”（不知哪个来源正确），因为仅在提示中指定从哪个来源作答，就能将冲突代价从最高17.9倍降至接近一致水平的1.04-1.22倍。

    

    为什么推理模型在两个来源相互矛盾时会思考如此之久？它们可能是不确定哪个来源是正确的，也可能是尚未决定要报告哪个值。我们测量了这种冲突带来的代价，然后通过修改提示中的一句话来观察什么能消除这一代价。两条相互冲突的维基百科段落的完成token数是一致段落的2.0-17.9倍；相互冲突的构造笔记的代价更是达到4.4-57倍，其中一个经常循环直到token上限才停止的7B模型代价尤其高。这些额外开销几乎全部来自推理过程。在47篇维基百科文章和四个开源模型上，仅需在提示中指定从哪个段落作答——尽管这句话并未说明哪个来源是正确的——就能将冲突代价从相同提示下的2.9-17.9倍降至1.04-1.22倍。一句额外宣称所指定来源是正确的话并未带来更好的效果；而在三个Claude模型上，允许报告其中任一值也能节省大致相同的开销。证据更支持“未决断”这一解释。

    arXiv:2612.47999v1 Announce Type: cross  Abstract: Why do reasoning models think for so long when two sources disagree? They may be unsure which source is right, or undecided about which value to report. We measure what a conflict costs, then change one prompt sentence to see what removes the cost. Two conflicting Wikipedia passages cost 2.0-17.9 times the completion tokens of two that agree. Conflicting constructed notes cost 4.4-57 times as much, and more on one 7B model that often loops until its token cap. Almost all of the extra is reasoning. On 47 Wikipedia articles and four open models, naming the passage to answer from cuts the cost of a conflict from 2.9-17.9 times that of agreement under the same prompt to 1.04-1.22 times, even though the sentence says nothing about which source is right. A sentence that also calls the named source right does no better there, and on three Claude models, allowing either value saves about as much. The evidence favors undecided. A fixed choice, 
    
[^129]: 超越全局噪声匹配：肺结节检测低剂量CT鲁棒性评估中的区域性噪声幅度

    Beyond Global Noise Matching: Regional Noise Magnitude in Low-Dose CT Robustness Assessment of Lung Nodule Detection

    [https://arxiv.org/abs/2612.47995](https://arxiv.org/abs/2612.47995)

    该研究表明，在模拟低剂量CT评估肺结节检测鲁棒性时，仅匹配全局噪声水平并不足够，空间变化的区域性噪声幅度（尤其是进行肺部噪声匹配）对评估结果的准确性至关重要。

    

    在计算机断层扫描（CT）中评估肺结节检测器在模拟曝光降低条件下的鲁棒性，需要能够再现与检测相关图像属性的噪声模型。我们比较了一个虚拟正弦图模拟器与四种图像域模型（白噪声或噪声功率谱[NPS]成形，具有均匀或空间变化的幅度），这些模型在10名Mayo患者上校准，并以投影噪声插入作为在另外40名患者上的参考基准。在888个LUNA16扫描（1186个结节）上评估了一个固定的3D RetinaNet。该模拟器再现肺部噪声的误差在1%（中位数）以内；均匀模型在裁剪后高估了23–25%。在原始曝光的10%时，竞赛性能指标从0.925降至0.887。在中等噪声层中，均匀NPS模型与模拟器相差-0.0306，而在进行肺部噪声匹配后差异缩小至-0.0025；一项技术复现研究证实了初始差异（-0.0252）。在析因设计中，局……（摘要原文在此处截断）

    arXiv:2612.47995v1 Announce Type: cross  Abstract: Assessing lung nodule detector robustness under simulated exposure reduction in computed tomography (CT) requires noise models reproducing the image properties relevant to detection. We compared a virtual-sinogram simulator and four image-domain models (white or noise power spectrum [NPS]-shaped, with uniform or spatially varying amplitude), calibrated on 10 Mayo patients, with a projection-noise-insertion reference on 40 others. A fixed 3D RetinaNet was evaluated on 888 LUNA16 scans (1186 nodules). The simulator reproduced lung noise within 1% (median); the uniform models overestimated it by 23-25% after clipping. At 10% of the original exposure, the competition performance metric fell from 0.925 to 0.887. In a moderate-noise stratum, the uniform NPS model differed from the simulator by -0.0306, and by -0.0025 after lung noise matching; a technical replication confirmed the initial discrepancy (-0.0252). In a factorial design, the loc
    
[^130]: 分数不等于选择：基于分数的数据选择中的采样模式

    Scores Are Not Selections: Sampling Regimes of Score-Based Data Selection

    [https://arxiv.org/abs/2612.47955](https://arxiv.org/abs/2612.47955)

    该论文测量了四种基于分数的数据选择方法（OPUS、DSIR、QuRating、ODM）的实际采样模式，发现同一组分数在不同采样模式（均匀采样、温和倾斜或前 k 个选择）下会训练出效果差异显著的模型，说明仅凭分数无法准确描述和复现数据选择方法的真实行为。

    

    基于分数的数据选择方法通过给样本打分来选择预训练数据，然后按温度进行采样或取前 k 个。论文通常通过分数来描述这些方法，并通过训练出的模型来评估它们。而在这两者之间，分数分布相对于温度的比例决定了采样器 behaves 类似于均匀采样、温和倾斜还是前 k 个选择，但论文并未报告具体是哪一种。我们对四种方法的已发布实现测量了这一采样模式：OPUS、DSIR、QuRating 和 ODM。结果显示 OPUS 的采样几乎等同于均匀采样，DSIR 的重要性重采样接近前 k 个选择，QuRating 代码库中记录的命令执行的是精确的前 k 个选择，而其论文中的采样则是一种温和的倾斜。在 124M 参数规模下，在分数保持不变的情况下改变采样模式会改变训练出的模型：QuRating 记录的命令训练出的模型在 SlimPajama 上比论文中的采样差 0.16 nats，而在 FineWeb-Edu 上则好 0.12 nats。规则……

    arXiv:2612.47955v1 Announce Type: cross  Abstract: Score-based data selection methods choose pretraining data by scoring examples and then sampling with a temperature or taking the top k. Papers describe these methods by their scores and evaluate them by the trained models. Between the two, the score spread relative to the temperature decides whether the sampler behaves like uniform sampling, a tilt or top-k, and the papers do not report which. We measure this regime for the released implementations of four methods: OPUS, DSIR, QuRating and ODM. OPUS samples almost uniformly, DSIR's importance resampling is close to top-k, and the command documented in QuRating's repository selects exact top-k, whereas the sampling in its paper is a moderate tilt. At 124M parameters, changing the regime with the scores held fixed changes the trained model: QuRating's documented command trains a model 0.16 nats worse than the paper's sampling on SlimPajama and 0.12 nats better on FineWeb-Edu. Rules that
    
[^131]: 波斯语半空格揭示语言模型中的答案不稳定性和分词敏感性

    Persian Half-Spaces Expose Answer Instability and Tokenization Sensitivity in Language Models

    [https://arxiv.org/abs/2612.47931](https://arxiv.org/abs/2612.47931)

    波斯语半空格的微小文本变体导致语言模型在约8%-14%的问题上改变答案，尽管整体准确率几乎不变，揭示了模型输出对分词切分方式的高度敏感性。

    

    在波斯语中，半空格（零宽不连字，zero-width non-joiner）能够阻止字母连写，且不会增加可见的间隙。省略它或使用普通空格都可以保留预期的读法。分词器如何切分文本会影响拼写之间的测量距离，以及模型所偏好的答案。在本文中，我们首先在16,529个PersianMMLU问题上测试了四个量化模型在这些文本变体上的回答是否一致。解析后的回答在8.29%至14.08%的问题上发生了变化。正确答案的增加在很大程度上抵消了损失，使整体准确率与原始结果的差距保持在0.29个百分点以内。其次，我们发现单次合并操作通过缩短原始文本的编码，解释了token编辑距离下降的现象。第三，在使用两个模型的单独测试中，我们证明在提示文本和token数量固定的情况下移动一个边界，会在1,800次比较中的97次里改变得分最高的答案标签。整体准确率可能掩盖这种敏感性……

    arXiv:2612.47931v1 Announce Type: new  Abstract: In Persian, a half-space (zero-width non-joiner) keeps letters from joining without adding a visible gap. Omitting it or using an ordinary space can preserve the intended reading. How a tokenizer splits the text can affect both the measured distance between spellings and the answer a model favors. In this paper, we first test whether four quantized models answer consistently across these variants on 16,529 PersianMMLU questions. Parsed responses change on 8.29-14.08% of questions. Gains in correct answers largely offset losses, leaving overall accuracy within 0.29 percentage points of the original. Second, we find that a single merge explains a drop in token edit distance by shortening the encoding of the original text. Third, in a separate test with two models, we show that moving one boundary at fixed prompt text and token count changes the highest-scoring answer label in 97 of 1,800 comparisons. Overall accuracy can hide sensitivity t
    
[^132]: 超越冗余：作为里程计安全网的学习型刚体运动先验

    Beyond Redundancy: A Learned Rigid-Body Motion Prior as a Safety Net for Odometry

    [https://arxiv.org/abs/2612.47924](https://arxiv.org/abs/2612.47924)

    该论文提出MotionShield，一个即插即用框架，通过从健康轨迹中学习刚体运动先验作为里程计的安全网，无需传感器特定重训练，即可在剧烈运动和传感失效条件下保护估计器免于漂移与失效。

    

    鲁棒的轨迹估计对于自主机器人在剧烈运动和不可靠传感条件下的定位至关重要。现有的里程计系统在动态环境中经常出现漂移，例如在光照变化、低纹理场景或剧烈机动情况下。经典的基于冗余的方法难以应对未建模的动态干扰和瞬时的完全失效。相比之下，基于学习的补救方法往往带来难以承受的延迟和负迁移，从而破坏原本健康的前端。为应对这些挑战，我们提出了MotionShield——一个即插即用的框架，它从健康轨迹中学习刚体运动的物理知识，无需针对特定传感器重新训练。MotionShield的核心包括：1）一个从先前运动中捕捉运动学的学习模块；2）一个统计一致性门控，它以两种模式运行：在正常条件下，它保护估计器免受不准[摘要在此处截断]

    arXiv:2612.47924v1 Announce Type: cross  Abstract: Robust trajectory estimation is crucial for autonomous robot localization under aggressive motion and unreliable sensing. Existing odometry systems often drift in dynamic environments, such as under illumination variations, in low-texture settings, or during aggressive maneuvers. Classical redundancy-based methods struggle with unmodeled dynamic disturbances and transient total outages. In contrast, learning-based remedies often incur prohibitive latency and negative transfer that corrupts otherwise healthy front-ends. To address these challenges, we present MotionShield, a plug-and-play framework that learns the physics knowledge of rigid-body motion from healthy trajectories, requiring no sensor-specific retraining. At the core of MotionShield are: 1) a learning module that captures kinematics from prior motion; 2) a statistical consistency gate, which operates in two modes: under nominal conditions, it shields the estimator from ina
    
[^133]: BLEND-PINN：面向双曲守恒律与平衡律的方程级残差权重双网络学习

    BLEND-PINN: Bi-network Learning of Equation-wise Residual Weights for Hyperbolic Conservation and Balance Laws

    [https://arxiv.org/abs/2612.47922](https://arxiv.org/abs/2612.47922)

    本文提出BLEND-PINN双网络框架，利用辅助网络仅基于预测解的分离式归一化描述子（空间梯度、局部状态变化和流动压缩）为各控制方程残差学习有界的方程级权重，从而避免在激波和接触间断附近对不连续解的过度平滑。

    

    物理信息神经网络（PINN）用光滑函数表示解并逐点惩罚强形式残差，而双曲守恒律与平衡律的解可能是不连续的，且仅在弱意义下满足方程。因此，在激波和接触间断附近进行均匀的逐点约束会过度平滑预测解。我们提出BLEND-PINN（Bi-network、Learned、Equation-wise、Normalized、Detached，即双网络、可学习、方程级、归一化、分离式），这是一种物理信息神经网络，其中一个求解网络近似物理状态，同时一个辅助网络为控制方程残差学习有界的、方程级权重。该辅助网络仅由预测解的分离式、归一化描述子驱动，即空间梯度、局部状态变化和流动压缩；既不使用预先设定的权重函数，也不使用残差本身作为输入。通过设置正的权重下限和一个……（原文摘要在此处被截断）

    arXiv:2612.47922v1 Announce Type: cross  Abstract: Physics-informed neural networks (PINNs) represent the solution by a smooth function and penalize the strong-form residual pointwise, whereas solutions of hyperbolic conservation and balance laws may be discontinuous and satisfy the equations only in a weak sense. Uniform pointwise enforcement near shocks and contact discontinuities can therefore smooth the predicted solution excessively. We propose BLEND-PINN (Bi-network, Learned, Equation-wise, Normalized, Detached), a physics-informed neural network in which a solution network approximates the physical state, while an auxiliary network learns bounded, equation-wise weights for the governing residuals. The auxiliary network is driven only by detached, normalized descriptors of the predicted solution, namely spatial gradients, local state variations, and flow compression; neither a prescribed weighting function nor the residual itself is used as input. A positive weight floor and a no
    
[^134]: PreMo：从冻结的视觉语言模型中解码运动轨迹以实现机器人操作

    PreMo: Decoding Motion Trajectory from Frozen Vision Language Models for Robot Manipulation

    [https://arxiv.org/abs/2612.47921](https://arxiv.org/abs/2612.47921)

    该论文发现冻结的视觉语言模型在解码前其隐藏状态已编码了预期的机械臂轨迹，并提出前缀可执行、由粗到细的B样条标记化方法PreMo-Tok，使PreMo仅需单次预填充即可读取轨迹并由轻量几何条件化策略补全细节，性能与缓慢的文本命令生成相当。

    

    视觉语言模型（VLMs）近来在机器人控制方面展现出巨大潜力，但现有方法依赖于缓慢、粗糙的文本命令生成。在本工作中，我们证明冻结的VLM在解码之前已在其隐藏状态中编码了预期的机械臂轨迹。为了分层地读取该轨迹，我们提出了PreMo-Tok，一种前缀可执行、由粗到细的B样条标记化方法，其中每个前缀都能解码出一条完整的轨迹。基于该表示进行探测分析发现，深层隐藏状态既捕获了目标位置，也捕获了预期运动的全局路径。直接执行这些轨迹，在LIBERO基准上取得的成功率与VLM自身生成的文本命令相当。基于这些发现，我们提出PreMo，它在单次预填充过程中读取粗粒度轨迹，并让一个轻量的、几何条件化的策略通过延续相同的标记序列来提供更精细的轨迹层级。

    arXiv:2612.47921v1 Announce Type: cross  Abstract: Vision-language models (VLMs) have recently shown strong promise for robot control, yet existing approaches rely on slow, coarse text-command generation. In this work, we demonstrate that the frozen VLM already encodes the intended arm trajectory in its hidden states prior to decoding. To read this trajectory hierarchically, we introduce PreMo-Tok, a prefix-executable, coarse-to-fine B-spline tokenization in which every prefix decodes into a complete trajectory. Probing through this representation reveals that deep hidden states capture both the destination and the global path of the intended motion. Executed directly, these trajectories achieve a success rate on LIBERO comparable to that of the VLM's own text commands. Building on these findings, we propose PreMo, which reads this coarse trajectory in a single prefill pass and lets a lightweight, geometry-conditioned policy supply the finer levels by continuing the same token sequence
    
[^135]: 无迁移的迁移学习：权重空间中的零梯度跨架构技能编译

    Transferless Transfer Learning: Zero-Gradient Cross-Architecture Skill Compilation in Weight Space

    [https://arxiv.org/abs/2612.47920](https://arxiv.org/abs/2612.47920)

    该论文提出闭式方法 TTL，无需梯度训练和共享架构，通过在权重空间中直接写入门控电路，将分类技能从捐赠模型跨架构编译到接收模型中。

    

    适配预训练语言模型通常需要在标注样本上进行梯度训练，而跨模型复用权重则要求架构相同。我们探究是否可以将一种分类技能直接写入具有不同架构的模型权重中，而无需梯度或接收方的任务标签。无迁移迁移学习（TTL）是一种闭式求解过程，它 (i) 在无标注文本上拟合捐赠方与接收方隐藏状态之间的线性映射，(ii) 将在捐赠方上拟合的线性分类器转换到接收方的坐标系中，(iii) 选择在中性文本上几乎不活跃的最后一层 MLP 单元，(iv) 用一个在任务提示时开启的门控电路覆盖它们。我们在五个包含 2 到 14 个类别的基准上评估了四个模型家族（参数量从 1.24 亿到 76 亿），仅编辑了接收方权重的 0.0015% 到 0.036%。TTL 比匹配的随机方向对照组高出 14.5 到 79.3 个百分点。

    arXiv:2612.47920v1 Announce Type: new  Abstract: Adapting a pretrained language model usually requires gradient training on labeled examples, and reusing weights across models requires a shared architecture. We ask whether a classification skill can instead be written directly into the weights of a model with a different architecture, without gradients or recipient task labels. Transferless Transfer Learning (TTL) is a closed-form procedure that (i) fits a linear map between donor and recipient hidden states on unlabeled text, (ii) translates a linear classifier fitted on the donor into the recipient's coordinates, (iii) selects last-layer MLP units that are nearly silent on neutral prose, and (iv) overwrites them with a gated circuit that opens on task prompts. We evaluate four model families (124M to 7.6B parameters) on five benchmarks with 2 to 14 classes, editing 0.0015% to 0.036% of recipient weights. TTL beats matched random-direction controls by 14.5 to 79.3 percentage points. T
    
[^136]: 超越昂贵模拟：用于可扩展地球物理预测的可信机器学习代理模型

    Beyond Expensive Simulations: Trustworthy Machine Learning Surrogates for Scalable Geophysical Predictions

    [https://arxiv.org/abs/2612.47914](https://arxiv.org/abs/2612.47914)

    该研究构建了基于高斯过程和蒙特卡洛Dropout并结合主动学习策略的可信机器学习代理模型，用于预测土壤温度剖面，在量化预测不确定性的同时，以远低于原始数值模拟的计算成本实现可扩展的地球物理预测。

    

    本研究探讨了统计机器学习代理模型的开发与评估，以加速地球物理领域中计算成本高昂的数值模拟。我们专注于构建能够预测不同深度土壤温度剖面的代理模型。为评估模型可靠性，我们采用高斯过程以及基于多层感知机的蒙特卡洛Dropout方法来探索预测不确定性。我们通过两种互补的策略实施主动学习：一种由模型不确定性驱动，另一种由采集函数驱动。这些方法旨在策略性地选择信息量最大的训练点，从而在减少标注工作量的同时提升模型性能。为解决可扩展性问题，我们将高斯过程和多层感知机均应用于空间插值和外推任务。通过在精度和计算效率方面将代理模型与原始模拟器进行对比，本研究为相关领域提供了深入见解。

    arXiv:2612.47914v1 Announce Type: new  Abstract: This study investigates the development and evaluation of statistical machine learning surrogates to accelerate computationally expensive numerical simulations in geophysics. We focus on creating surrogates capable of predicting soil temperature profiles at various depths. To assess model reliability, we explore predictive uncertainty using Gaussian Processes and Monte Carlo Dropout with multilayer perceptrons. We implement active learning using two complementary strategies: one driven by model uncertainty and the other by acquisition functions. These methods aim to strategically select the most informative training points, thereby reducing labeling effort while improving model performance. To address scalability, we apply both GPs and MLPs for spatial interpolation and extrapolation. By comparing surrogate model performance to the original simulator in terms of accuracy and computational efficiency, this research provides insights into 
    
[^137]: 使用草图梯度测量语言模型RLVR中的梯度几何

    Measuring Gradient Geometry in Language-Model RLVR With Sketched Gradients

    [https://arxiv.org/abs/2612.47910](https://arxiv.org/abs/2612.47910)

    本文首次利用CountSketch压缩技术在大规模语言模型RLVR训练中直接测量策略梯度的提示内噪声与跨提示几何结构，并验证了草图方法比常见代理方法更能忠实保留梯度几何信息。

    

    强化学习与可验证奖励（RLVR）已成为训练大型语言模型解决广泛任务的主导范式。许多方法对策略梯度估计器的噪声以及不同提示之间策略梯度的相对几何结构做出了断言：例如，将基线作为控制变量，以及使用pass@$k$目标将梯度权重从较容易的问题转移到较难的问题。然而，据我们所知，此前没有工作在语言模型RLVR中大规模、跨整个训练过程地直接测量这些量。我们使用CountSketch压缩在线采样的逐序列梯度，这是一种线性操作，使得离线分析能够测量RLVR目标、采样分配和基线对策略梯度估计的影响。在验证草图比常见的代理方法更好地保留梯度几何结构之后，我们利用它来研究提示内噪声和跨提示结构。

    arXiv:2612.47910v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) has emerged as a dominant paradigm in training large language models to solve a wide range of tasks. Many methods make claims about the noise of policy-gradient estimators, and about the relative geometry between policy gradients on different prompts: for example, baselines as control variates, and pass@$k$ objectives to shift gradient weight from easier to harder problems. However, to our knowledge, no prior work has directly measured these quantities in language-model RLVR, at scale and across training. We compress per-sequence gradients of online rollouts with CountSketch, a linear operation which allows offline analysis to measure the effect of RLVR objectives, rollout allocations and baselines on policy-gradient estimation. After validating that sketches preserve gradient geometry better than common proxies, we use them to study within-prompt noise and cross-prompt structure. P
    
[^138]: RL-SPAI：面向稀疏近似逆预条件子的代数引导强化学习方法

    RL-SPAI: Algebraically Guided Reinforcement Learning for Sparse Approximate Inverse Preconditioning

    [https://arxiv.org/abs/2612.47904](https://arxiv.org/abs/2612.47904)

    该论文提出将强化学习与代数信息引导相结合的RL-SPAI框架来构造稀疏近似逆预条件子，克服了传统贪婪式模式扩充的局限，在相当或更低的构建成本下显著优于Grote–Huckle方法。

    

    稀疏近似逆（SPAI）预条件子对于加速Krylov子空间方法在求解大规模非结构化稀疏线性系统时的收敛速度极具吸引力。我们提出了IBEX-SPAI，一种纯代数的动态SPAI算法，它将自适应非零元分配与精确的残差缩减评估相结合，以几乎可忽略的额外开销取代了Grote–Huckle近似。然而，该方法仍依赖于贪婪的模式扩充策略，缺乏序列层面的视角。为克服这一局限，我们提出了RL-SPAI框架，将强化学习融入SPAI的构造过程，并利用代数信息使搜索空间保持可控。在来自SuiteSparse矩阵集合的阶数为10³–10⁷的非结构化稀疏矩阵上，使用多个Krylov求解器进行的实验表明，IBEX-SPAI在相当或更低的构建成本下优于Grote–Huckle方法。此外，由该方法构造的预条件子……（原文摘要在此处截断）

    arXiv:2612.47904v1 Announce Type: new  Abstract: Sparse approximate inverse (SPAI) preconditioners are attractive for accelerating the convergence of Krylov subspace methods on large-scale unstructured sparse linear systems. We propose IBEX-SPAI, a purely algebraic dynamic SPAI algorithm that combines adaptive nonzero allocation with exact residual-reduction evaluation, replacing the Grote--Huckle approximation at negligible extra cost. However, it still relies on greedy pattern augmentation and lacks a sequence-level perspective. To overcome this limitation, we propose the RL-SPAI framework, which integrates reinforcement learning into SPAI construction and uses algebraic information to keep the search space tractable. Experiments with multiple Krylov solvers on unstructured sparse matrices of orders $10^3$--$10^7$ from the SuiteSparse Matrix Collection show that IBEX-SPAI outperforms the Grote--Huckle method at comparable or lower setup cost. Moreover, preconditioners constructed by 
    
[^139]: SM-OPD：通过引导教师模型实现风格匹配的在策略蒸馏

    SM-OPD: Style-Matched On-Policy Distillation by Steering the Teacher

    [https://arxiv.org/abs/2612.47903](https://arxiv.org/abs/2612.47903)

    提出SM-OPD方法，通过从内容匹配改写中估计方向将教师模型引导至学生的写作风格，解决了在策略蒸馏中学生因模仿教师风格而导致准确率下降的问题，在多个基准上显著提升性能。

    

    在策略蒸馏通过让大型教师模型对学生模型自行生成的解答的每个token进行评分，将推理能力从大型教师传递给小型学生。这些评分既评判学生“如何写作”，也评判学生“推导出什么”，因此当教师与学生的写作风格不同时，学生会沾染教师的连接词和排版风格，其准确率甚至可能低于初始水平，即便在现有OPD变体下也是如此。我们提出SM-OPD（风格匹配的在策略蒸馏），利用从内容匹配改写中估计出的方向，将教师模型引导至学生的写作风格。被引导的教师可以与任何由教师对学生rollout进行评分的OPD损失函数配合使用，SM-OPD默认采用Cal-OPD损失。在两个思考模型配对上，该方向使Cal-OPD的六项基准平均分分别提升2.69和3.38分，且在每个训练随机种子上均有提升；在这两个配对以及一个基础模型配对上，SM-OPD优于所有OPD基线方法。

    arXiv:2612.47903v1 Announce Type: cross  Abstract: On-policy distillation (OPD) transfers reasoning ability from a large teacher to a small student by having the teacher score every token of the student's own solutions. These scores judge how the student writes as well as what it derives, so a student whose teacher writes differently takes on the teacher's connectives and layout and can fall below its initial accuracy, also under existing OPD variants. We propose SM-OPD (Style-Matched On-Policy Distillation), which steers the teacher toward the student's writing style with a direction estimated from content-matched rewrites. The steered teacher can be used with any OPD loss in which the teacher scores the student's rollouts, and SM-OPD uses the Cal-OPD loss by default. On two thinking-model pairs, the direction raises the six-benchmark mean of Cal-OPD by 2.69 and 3.38 points, with a gain at every training seed, and on these pairs and a base-model pair SM-OPD outperforms every OPD basel
    
[^140]: 源于单一特征值的双下降普适定律

    Universal law of double descent from a single eigenvalue

    [https://arxiv.org/abs/2612.47897](https://arxiv.org/abs/2612.47897)

    该论文证明了凸学习中的双下降现象由单一特征值“复制子”统一支配，其倒数放大模型误差，复制子为零对应误差峰值与堵塞相变，从而给出了双下降的普适定律。

    

    随着机器学习模型规模的增大，其在新数据上的误差可以先下降，然后上升至一个峰值（此时模型恰好能拟合其训练数据），随后再次下降。针对这种“双下降”现象的解释因模型而异。在本研究中，我们证明了在凸学习中，该现象源于单一特征值——“复制子”，它度量了自旋玻璃理论中复制对称性的稳定性。其倒数会放大模型的误差以及模型对数据替换的响应。当正则化趋于消失且各特征相互独立、方差相等时，复制子等于参数数量与活跃约束数量之间的相对差。当二者恰好相等时，复制子消失，从而产生误差峰值；随后复制子再次增长，产生第二次下降。该峰值是一个堵塞相变，此时模型触及了复制对称性破缺的边界。该定律适用于以训练样本作为约束的监督学习，以及以系统统计……

    arXiv:2612.47897v1 Announce Type: cross  Abstract: As a machine-learning model grows, its error on new data can decrease, rise to a peak where the model just fits its training data, and decrease again. Explanations of this double descent differ between models. Here we show that in convex learning it follows from a single eigenvalue, the replicon, which measures the stability of replica symmetry in spin-glass theory. Its inverse amplifies a model's error and its response to replaced data. For vanishing regularization and independent features of equal variance the replicon equals the relative difference between the numbers of parameters and active constraints. It vanishes where they coincide, producing the peak, and grows again, producing the second descent. The peak is a jamming transition, where the model touches the boundary of replica symmetry breaking. The law holds for supervised learning, with training samples as constraints, and maximum-likelihood learning, with the system's stat
    
[^141]: 用于化学分类的增强图神经网络

    Augmented Graph Neural Networks for chemical classification

    [https://arxiv.org/abs/2612.47896](https://arxiv.org/abs/2612.47896)

    该论文提出一种增强的分子图表示方法，通过在原子图中加入官能团感知节点和全局节点来显式编码环、官能团等关键化学子结构信息，从而提升分子分类的效果。

    

    常见的分子分类方法是基于编码器的Transformer模型，作用于化学结构的文本表示（如SMILES）。这些表示本质上缺乏有效分子分类所需的关键空间和拓扑信息。图神经网络通过直接作用于分子的图表示解决了这一缺陷，但它们并未显式利用子结构，例如环和官能团，而这些子结构显著决定了分子的性质，并引发分子的特征性化学反应。为了克服这一限制，本工作提出了一种增强的分子表示方法，在基于原子的图中加入官能团感知节点来显式表示这些化学子结构，同时还引入了一个全局节点。除了图表示本身之外，所提出的方法还包括用化学信息对图进行初始化。

    arXiv:2612.47896v1 Announce Type: cross  Abstract: Common approaches to molecule classification are encoder-based transformer models operating on textual representations of chemical structures (e.g., SMILES). These representations inherently lack crucial spatial and topological information required for effective molecule classification. Graph Neural Networks address this shortcoming by directly operating on a graph representation of molecules, but they do not explicitly utilize substructures, such as rings and functional groups, which significantly determine a molecule's properties and cause the molecule's characteristic chemical reactions.   To overcome this limitation, this work proposes an augmented molecular representation, enriching the atom-based graph with functional-group-aware nodes that explicitly represent these chemical substructures, alongside a global node. Besides the graph representation itself, the proposed methodology includes an initialization of the graph with chemi
    
[^142]: 解码轨迹遗忘：基于轨迹对齐的扩散大语言模型持续强化学习

    Decoding Trajectory Forgetting: Continual Reinforcement Learning for Diffusion Large Language Models via Trajectory Alignment

    [https://arxiv.org/abs/2612.47884](https://arxiv.org/abs/2612.47884)

    该论文提出 HiBlock——一种基于组相对策略优化（GRPO）的分层块大小策略学习框架，使扩散大语言模型能够显式学习自适应的块大小选择能力，从而实现跨域泛化，摆脱对外部启发式规则的依赖。

    

    扩散大语言模型（dLLMs）的最新进展使其能够在单域场景中实现高效的基于块的生成，其中块具有固定大小，块内的 token 被联合去噪。然而，将固定大小的块解码直接扩展到多域场景面临挑战，因为不同领域天然偏好不同的块大小策略，没有任何单一大小能在所有领域中均表现最佳。近期的自适应块大小方法试图通过添加启发式规则来解决这个问题，将块边界扩展到某些预定义的 token 或换行符。然而，这些方法依赖外部规则和特定于提示的线索，因此无法使 dLLMs 显式地学习自适应块大小选择能力以实现跨域泛化。为解决这一问题，我们提出了 HiBlock，一种通过组相对策略优化（GRPO）实现的分层块大小策略学习框架。HiBlock 包含一个……

    arXiv:2612.47884v1 Announce Type: new  Abstract: Recent advances in diffusion large language models (dLLMs) enable efficient block-based generation in single-domain settings, where blocks have fixed sizes and tokens within each block are denoised jointly. However, directly extending fixed-size block decoding to multi-domain scenarios is challenging because different domains naturally favour different block size strategies and no single size performs best across all domains. Recent adaptive block-size methods attempt to address this by adding heuristic rules that extend block boundaries to certain predefined tokens or newline characters. However, these methods rely on external rules and prompt-specific cues, thereby not enabling dLLMs to explicitly learn adaptive block-size selection ability for cross-domain generalisation. To address this, we propose HiBlock, a Hierarchical \textbf{Block}-size policy learning framework via Group Relative Policy Optimization (GRPO). HiBlock comprises a 
    
[^143]: BasisMerge：基于受保护奇异子空间的视觉-语言-动作策略持续合并

    BasisMerge: Continual Merging of Vision-Language-Action Policies with Protected Singular Subspaces

    [https://arxiv.org/abs/2612.47872](https://arxiv.org/abs/2612.47872)

    BasisMerge通过在合并时保护累积更新的主导奇异子空间、并以各源更新的奇异方向作为执行参考，解决了在固定秩预算下持续合并多任务VLA策略时早期技能方向被新更新覆盖或失效的问题。

    

    合并从同一基础模型适配而来的多任务视觉-语言-动作（VLA）策略，可以让机器人在无需基于早期演示数据对骨干网络进行联合重新训练的情况下习得新技能。然而，在固定秩预算下，每次新的更新都可能取代早期策略所依赖的方向；即使某个方向被保留下来，共享骨干网络沿该方向的响应也可能已经不同于早期动作头在训练时所依赖的响应。我们提出BasisMerge，一个以累积更新作为合并参考、以每个源更新作为执行参考的框架。在合并过程中，BasisMerge保护累积更新的主导左、右奇异子空间；针对这些固定的子空间，我们推导出在剩余秩预算内最小化Frobenius重构误差的相容残差。为了构建每个执行分支，我们使用源更新的右奇异向量作为输入方向……（原文摘要在此处截断）

    arXiv:2612.47872v1 Announce Type: cross  Abstract: Merging multi-task vision-language-action (VLA) policies adapted from a common base lets a robot acquire new skills without jointly retraining its backbone on earlier demonstrations. Under a fixed rank budget, however, each new update can displace directions that earlier policies rely on. Even when a direction is preserved, the shared backbone's response along it may already differ from the response an earlier action head was trained to use. We propose BasisMerge, a framework that uses the accumulated update as the reference for merging and each source update as the reference for execution. During merging, BasisMerge protects the dominant left and right singular subspaces of the accumulated update. For these fixed subspaces, we derive the compatible residual that minimizes Frobenius reconstruction error within the remaining rank budget. To construct each execution branch, we use the source update's right singular vectors as input direc
    
[^144]: 学习中误差底层的拓扑与几何：噪声霍奇-拉普拉斯反馈下的SCNN及其他因果学习器

    The Topology and Geometry of Error Floors in Learning: SCNNs and Other Causal Learners under Noisy Hodge Laplacian Feedback

    [https://arxiv.org/abs/2612.47871](https://arxiv.org/abs/2612.47871)

    本文揭示了带噪霍奇-拉普拉斯反馈下因果学习器误差底层的拓扑与几何来源——谐波零空间贡献贝蒂数乘累积漂移方差、正模态稳态底层由最小正特征值经Riccati递推决定，并证明共享局部梯度更新可达最优稳态风险 4/(1+√5) 因子以内的紧界。

    

    我们研究当学习器仅接收到带噪声的相对霍奇-拉普拉斯反馈时，对一个漂移上链的严格因果预测。逐检测器的不变性刻画了局部残差能量；对于相同的二次型检测器，学习信号恰好就是霍奇-拉普拉斯梯度。谐波零空间对该反馈通道不可见，其对最优均方风险的贡献恰好等于贝蒂数乘以累积漂移方差。在正模态上，高斯随机游走漂移产生一个标量Riccati递推，每个模态的稳态误差底层由最小正特征值控制。我们为线性滤波器证明了一个尖锐的“噪声—跟踪滞后”乘积不等式，并对允许一致噪声—滞后对的因果预测器给出了类似结果。在所述稳定性条件下，采用规定步长的共享局部梯度更新与最优正模态稳态风险之间相差因子 4/(1+√5) 以内；且该常数是紧的。

    arXiv:2612.47871v1 Announce Type: new  Abstract: We study strictly causal prediction of a drifting cochain when the learner receives only noisy relative Hodge-Laplacian feedback. Detector-wise invariance characterizes local residual energies; for identical quadratic detectors the learning signal is exactly the Hodge-Laplacian gradient. The harmonic nullspace is invisible to this channel and contributes exactly the Betti number times accumulated drift variance to optimal mean-square risk. On positive modes, Gaussian random-walk drift yields a scalar Riccati recursion and a stationary floor controlled per mode by the smallest positive eigenvalue. We prove a sharp noise--tracking-lag product inequality for linear filters and an analogue for causal predictors admitting a uniform noise--lag pair. A shared local gradient update with the prescribed step size is within a factor $4/(1+\sqrt5)$ of the optimal positive-mode stationary risk under the stated stability condition; the constant is sha
    
[^145]: HiBlock：为扩散大语言模型的跨领域泛化学习分层块大小策略

    HiBlock: Learning Hierarchical Block-Size Policy for Cross-Domain Generalisation in Diffusion Large Language Models

    [https://arxiv.org/abs/2612.47860](https://arxiv.org/abs/2612.47860)

    该论文提出HiBlock框架，通过组相对策略优化（GRPO）学习分层块大小策略，使扩散大语言模型无需依赖外部启发式规则即可自适应地选择块大小，从而实现跨领域泛化能力。

    

    扩散大语言模型方面的最新进展使得在单一领域场景下实现高效的基于块的生成成为可能，其中块的大小是固定的，且每个块内的 token 会被联合去噪。然而，将固定大小的块解码直接扩展到多领域场景极具挑战性，因为不同领域天然偏好不同的块大小策略，而且没有任何一种单一的块大小能在所有领域中均表现最佳。近期的自适应块大小方法试图通过添加启发式规则来解决这一问题，例如将块边界扩展到某些预定义的 token 或换行符。然而，这些方法依赖于外部规则和特定于提示的线索，因此无法使扩散大语言模型显式地学习自适应的块大小选择能力，从而难以实现跨领域泛化。为解决这一问题，我们提出了 HiBlock，一个通过组相对策略优化进行分层块大小策略学习的框架。HiBlock 包含一个高层次的……

    arXiv:2612.47860v1 Announce Type: new  Abstract: Recent advances in diffusion large language models (dLLMs) enable efficient block-based generation in single-domain settings, where blocks have fixed sizes and tokens within each block are denoised jointly. However, directly extending fixed-size block decoding to multi-domain scenarios is challenging because different domains naturally favour different block size strategies and no single size performs best across all domains. Recent adaptive block-size methods attempt to address this by adding heuristic rules that extend block boundaries to certain predefined tokens or newline characters. However, these methods rely on external rules and prompt-specific cues, thereby not enabling dLLMs to explicitly learn adaptive block-size selection ability for cross-domain generalisation. To address this, we propose HiBlock, a Hierarchical Block-size policy learning framework via Group Relative Policy Optimization (GRPO). HiBlock comprises a high-leve
    
[^146]: ADAPTIVE：面向离线蒸馏的几何感知压缩方法

    ADAPTIVE: Geometry-Aware Compression for Offline Distillation

    [https://arxiv.org/abs/2612.47858](https://arxiv.org/abs/2612.47858)

    ADAPTIVE提出了一种几何感知的离线蒸馏压缩方法，通过分析学生模型token向量的几何特性来决定保留哪些教师预测信息并分配存储，在大幅降低存储成本的同时显著保持蒸馏效果。

    

    在离线蒸馏中，我们只需运行一次教师模型，并在多次训练过程中复用其预测结果。存储这些预测可能需要数百GB的空间。我们必须保留哪些信息才能保持学生模型所学到的内容？我们提出了ADAPTIVE，一种面向离线蒸馏的几何感知压缩方法。在输出层固定的情况下，我们展示了学生模型的token向量如何决定压缩所引起的梯度误差，并推导出检查点之间训练损失差异变化的紧致上界。ADAPTIVE利用这种几何信息来选择保留哪些token，以及如何在各个位置之间分配存储空间。在Qwen2.5-1.5B上每位置12字节的设置下，相较于所测试的三种稀疏基线中最强的Renormalized Top-4，ADAPTIVE将与完整蒸馏的预测偏差降低了77%。在Qwen2.5-0.5B上，它以一半的存储量优于Top-4 with student tail和系统采样两种方法。我们还进一步展示了如何纠正……（摘要截断）

    arXiv:2612.47858v1 Announce Type: new  Abstract: In offline distillation, we run the teacher once and reuse its predictions across training runs. Storing those predictions can take hundreds of gigabytes. Which information must we retain to preserve what the student learns? We introduce ADAPTIVE, a geometry-aware compression method for offline distillation. With a fixed output layer, we show how the student's token vectors determine the gradient error caused by compression and derive a sharp bound on the change in training-loss differences between checkpoints. ADAPTIVE uses this geometry to choose which tokens to retain and how to divide storage across positions. At 12 bytes per position on Qwen2.5-1.5B, ADAPTIVE reduces predictive divergence from full distillation by 77% relative to Renormalized Top-4, the strongest of three sparse baselines tested. On Qwen2.5-0.5B, it outperforms both Top-4 with student tail and systematic sampling at half the storage. We further show how to correct e
    
[^147]: PRISM：面向流分类的伪标签可靠性与不平衡敏感建模

    PRISM: Pseudo-label Reliability and Imbalance-Sensitive Modeling for Stream Classification

    [https://arxiv.org/abs/2612.47849](https://arxiv.org/abs/2612.47849)

    PRISM通过一个统一的伪标签可靠性评分，在特征缺失且标签有限的类别不平衡数据流上，将可靠的伪标签同时用于更新类别计数和缩放被动-攻击式学习界限，从而提升少数类分类性能。

    

    流分类器可能只能观察到实例的少数特征，并且无法获得其标签。当类别不平衡时，接受一个错误的伪标签会同时影响决策边界和少数类比例的估计。我们提出了PRISM，一种在线二分类器，它使用一个统一的可靠性评分来处理这两类更新。PRISM基于当前可用的特征进行预测，并在近期实例共享的坐标上进行比较。对于未标记的实例，它会沿着局部密度递增的路径寻找一个标签锚点。如果满足可靠性阈值，推断出的标签将计入类别计数，并缩放被动-攻击式更新的界限；否则，该实例将保留在一个有界缓冲区中，不会改变分类器或类别计数。在四个具有缺失特征和有限标签的基准数据流上，PRISM取得了比两个基线更高的平均F1分数和G-mean。

    arXiv:2612.47849v1 Announce Type: new  Abstract: A stream classifier may observe only a few features of an instance and receive no label for it. When classes are imbalanced, accepting an incorrect pseudo-label can affect both the decision boundary and the estimated prevalence of the minority class. We propose PRISM, an online binary classifier that uses a common reliability score for these two updates. PRISM predicts from the currently available features and compares recent instances on their shared coordinates. For an unlabeled instance, it follows a path of increasing local density to a label anchor. If the reliability threshold is met, the inferred label contributes to the class counts and scales the bound on a passive-aggressive update. Otherwise, the instance remains in a bounded buffer without changing the classifier or the counts. On four benchmark streams with missing features and limited labels, PRISM achieved higher mean F1-score and G-mean than both baselines. Across the fou
    
[^148]: 图神经扩散作为上下文节点分类的先验

    Graph Neural Diffusion as the Prior for In-Context Node Classification

    [https://arxiv.org/abs/2612.47843](https://arxiv.org/abs/2612.47843)

    提出GadrPFN，一种以图神经扩散（含反应与对流项的扩散过程）作为先验的先验拟合网络，无需在目标图上训练即可进行上下文节点分类，并能更全面地刻画真实图中特征与图结构之间的关系。

    

    先验拟合网络（Prior-fitted Networks, PFNs）在从先验分布中采样的合成任务上进行预训练，并通过单次前向传播即可对新数据集进行预测。近年来，基于PFN的节点分类器已成为具有竞争力的模型，能够在不针对新图进行训练的情况下对新图的节点进行分类。对于此类模型，先验决定了图结构如何塑造节点特征，从而决定了网络能够从图中学到什么。然而，现有基于PFN的节点分类器的先验要么独立于图来生成特征，要么仅在邻居节点上对特征进行聚合，因此只能覆盖真实图中特征与图结构之间关系的一小部分范围。图神经扩散将消息传递视为在图上对扩散方程进行积分求解，后续研究通过引入反应、对流等附加项提出了多种多样的传播方案。在本工作中，我们提出了GadrPFN，一种用于……

    arXiv:2612.47843v1 Announce Type: cross  Abstract: Prior-fitted networks (PFNs) are pretrained on synthetic tasks sampled from a prior and make predictions on a new dataset in a single forward pass. Recently, PFN-based node classifiers have emerged as competitive models that classify the nodes of a new graph without training on it. For such models, the prior determines how the graph structure shapes the node features, and thus what the network can learn about graphs. However, the priors of existing PFN-based node classifiers either generate the features independently of the graph or only aggregate them over neighbours, and therefore produce a narrow range of the relations between features and graph structure found in real graphs. Graph neural diffusion views message passing as the integration of a diffusion equation on the graph, and subsequent work has proposed a variety of propagation schemes by adding terms such as reaction and advection. In this work, we propose GadrPFN, a PFN for 
    
[^149]: TrapFL：针对基于自然语言处理的差分隐私联邦学习的定向后门攻击

    TrapFL: Targeted Backdoor Attack against NLP-based Differentially Private Federated Learning

    [https://arxiv.org/abs/2612.47826](https://arxiv.org/abs/2612.47826)

    该论文提出TrapFL——一种针对基于自然语言处理的差分隐私联邦学习的定向数据投毒后门攻击，并揭示了差分隐私的双重角色：既是限制恶意更新的防御手段，也是掩盖攻击者痕迹的天然掩护。

    

    联邦学习（FL）使客户端能够在不共享自身数据的情况下训练共享模型：客户端将本地更新发送给服务器，服务器将其聚合为全局更新。然而，这些更新仍可能通过推理攻击泄露训练数据，这促使了差分隐私（DP）的应用。由于服务器无法检查客户端数据，恶意客户端可以对其自身数据进行投毒，使其本地模型将携带触发器的输入分类为攻击者指定的标签，同时对干净输入保持正常表现。其本地更新随后会将此后门带入全局更新。有两种观点描述差分隐私如何影响此后门：第一种观点认为差分隐私是一种防御手段，因为裁剪和噪声限制了恶意更新所能贡献的内容；第二种观点认为差分隐私会隐藏攻击者，因为其噪声掩盖了防御方法在每个客户端更新中寻找的痕迹。我们在基于自然语言处理的联邦学习中使用TrapFL对这两种观点进行了研究，TrapFL是一种定向数据投毒后门攻击方法……

    arXiv:2612.47826v1 Announce Type: cross  Abstract: Federated learning (FL) enables clients to train a shared model without sharing their data: clients send their local updates to a server, which aggregates them into a global update. However, these updates can still leak training data through inference attacks, which motivates differential privacy (DP). Since the server cannot inspect client data, a malicious client can poison its own data so that its local model classifies inputs carrying a trigger as an attacker-chosen label while behaving normally on clean inputs. Its local update then carries this backdoor into the global update. Two views describe how DP affects this backdoor. In the first, DP is a defense, because clipping and noise limit what a malicious update can contribute. In the second, DP hides the attacker, because its noise masks the traces that defense methods look for in each client's update. We investigate both views in NLP-based FL with TrapFL, a targeted data-poisoni
    
[^150]: DecoDLM：面向连续扩散语言模型的解耦表示与极小极大调度

    DecoDLM: Decoupled Representations and Minimax Scheduling for Continuous Diffusion Language Models

    [https://arxiv.org/abs/2612.47820](https://arxiv.org/abs/2612.47820)

    DecoDLM通过将高斯扩散空间的低维通道表示与词元分类的高维输出表示解耦（双表自条件设计），并利用变分目标与仅更新预测器的辅助交叉熵实现跨噪声水平的协同监督，从而改进连续扩散语言模型。

    

    连续扩散语言模型必须同时演化一个连续的潜在状态，并从双向上下文中预测离散词元。我们提出DecoDLM，这是一种连续扩散语言模型，它将这两种角色的表示解耦，并在不同噪声水平上协调联合监督。DecoDLM维护一个定义高斯扩散空间的低维通道嵌入表，以及一个参数化上下文词元分类器的高维输出嵌入表。在相同的预测词元分布下，DecoDLM计算期望的通道嵌入与输出嵌入，并将二者拼接作为双表自条件输入。变分目标同时训练通道表和预测器，而辅助交叉熵仅更新预测器，从而在丰富输出嵌入的同时保持通道几何结构。由于两个目标共享带噪观测，DecoDLM学习噪声端点……（原文摘要在此处截断）

    arXiv:2612.47820v1 Announce Type: new  Abstract: Continuous diffusion language models must simultaneously evolve a continuous latent state and predict discrete tokens from bidirectional context. We introduce DecoDLM, a continuous diffusion language model that decouples the representations for these two roles and coordinates joint supervision across noise levels. DecoDLM maintains a low-dimensional channel embedding table defining the Gaussian diffusion space and a high-dimensional output embedding table parameterizing the contextual token classifier. Under the same predicted token distribution, DecoDLM computes the expected channel and output embeddings and concatenates them as a dual-table self-conditioning input. A variational objective trains both the channel table and the predictor, whereas auxiliary cross-entropy updates only the predictor, preserving channel geometry while enriching output embeddings. Because both objectives share noisy observations, DecoDLM learns the noise endp
    
[^151]: 认证停止策略的最优性

    Certifying the Optimality of a Stopping Policy

    [https://arxiv.org/abs/2612.47818](https://arxiv.org/abs/2612.47818)

    本文刻画了停止策略最优成本的最佳无分布下界并给出逼近该下界的认证方法，证明当有限摘要保留相关预测时，以安全裕度认证给定策略比学习近似最优策略所需的样本量更少。

    

    语言模型提出了一个答案。系统应该接受它、花钱调用另一个模型，还是转交给人类处理？停止策略是一种基于系统目前所观察到的信息来做出这一选择的规则。我们能否证明：在满足相同错误与转交限制的前提下，没有任何替代策略能在每百万次请求中节省超过1,000美元？记录每个模型的输出及正确答案，使我们能够估计任何固定策略的成本。然而，即使对于最优策略，任意大的样本量也可能无法排除存在大幅节省的可能性。从不改善决策的信息会使最优性更难认证。我们刻画了最优成本所能达到的最佳无分布下界，并给出一种逼近该下界的方法。当有限摘要能够保留相关预测时，以充足安全裕度认证给定策略所需的样本量少于学习一个近似最优策略。对于具有 $m$ 个摘要值的系统……（原文在此处截断）

    arXiv:2612.47818v1 Announce Type: cross  Abstract: A language model proposes an answer. Should the system accept it, pay for another model or defer to a person? A stopping policy is a rule for making this choice based on what the system has seen so far. Can we certify that no alternative meeting the same limits on errors and deferrals could save more than 1,000 US dollars per million requests? Recording every model's output and the correct answer lets us estimate the cost of any fixed policy. Yet even for an optimal policy, arbitrarily large samples may fail to rule out substantial savings. Information that never improves a decision can make optimality harder to certify. We characterize the best achievable distribution-free lower bound on the optimal cost and give a method that approaches it. When finite summaries preserve the relevant predictions, certifying a given policy with safety to spare takes fewer samples than learning a near-optimal one. For systems with $m$ summary values ac
    
[^152]: CREST：通过无参考解优化环境实现大语言模型自我进化

    CREST: Self-Evolving LLMs via Reference-Solution-Free Optimization Environments

    [https://arxiv.org/abs/2612.47817](https://arxiv.org/abs/2612.47817)

    CREST提出了一种无需参考解的自训练框架，通过让模型自生成包含问题、基线和可执行验证器的持续评分优化环境，并利用强化学习驱动求解器不断超越自设基线，从而在没有更强教师的情况下实现大语言模型的递归自我改进。

    

    递归自我改进（RSI）的一个核心挑战是，当语言模型生成自己的训练问题时，如何提供可靠的反馈。当验证需要答案密钥时，模型的能力被限制在它已经知道如何解决的问题范围内。我们提出了CREST（持续无参考环境自训练），这是一个建立在自生成的、可持续评分的优化环境之上的自训练框架，它不需要更强的教师、参考解或外部文档语料库。其关键洞察在于：模型在能够展示一项改进之前，可以先指定如何度量这项改进。一个提议者负责编写每个问题、一个可行的基线，以及一个检查约束条件并对候选解进行评分的可执行验证器。在我们的首个实例化方案CREST-Frozen中，提议者保持固定，而求解者通过强化学习（RL）学习超越这些基线，并将其自身的发现推进为难度逐步提升的问题。

    arXiv:2612.47817v1 Announce Type: cross  Abstract: A central challenge in recursive self-improvement (RSI) is providing reliable feedback when language models generate their own training problems. When verification requires an answer key, a model is limited to problems it already knows how to solve. We introduce CREST (Continuous Reference-free Environment Self-Training), a self-training framework built on self-generated, continuously scored optimization environments requiring no stronger teacher, reference solutions, or external document corpus. The key insight is that a model can specify how to measure an improvement before it can demonstrate one. A proposer writes each problem, a feasible baseline, and an executable verifier that checks constraints and scores candidate solutions. In our first instantiation, CREST-Frozen, the proposer stays fixed while the solver learns through reinforcement learning (RL) to beat these baselines, promoting its own discoveries into progressively harde
    
[^153]: 可行性尚且不够：面向协作自主储能的性能有界残余安全契约

    Viability Is Not Enough: Performance-Bounded Residual Safety Contracts for Cooperative Autonomous Storage

    [https://arxiv.org/abs/2612.47810](https://arxiv.org/abs/2612.47810)

    该论文发现仅保证可行性的运行时安全过滤器在持续性储能承诺场景下会适得其反，并提出性能有界残余安全契约，联合认证剩余可行性与延续成本，从而在126万次闭环运行验证下保障协作自主储能系统的安全与性能。

    

    共享一台变压器的协作电池集群必须在遵守全天候承诺的同时跟踪电价：在午夜前补足能量、在严格的时间窗口内交付承诺的千瓦时电量、遵守共享馈线限制，并避免不可逆的峰值需求激增。标准的运行时安全过滤器仅检查当前动作是否仍留有物理上可行的未来调度方案——这是一种忽略被迫恢复成本的可行性测试。在以精确有理数算术审计的126万次闭环运行中，我们证明了仅依赖可行性的安全机制在持续性承诺下会适得其反，并提出性能有界残余安全契约，可同时认证剩余可行性与后续延续成本。四个机制共同支配闭环自主性。第一，不对称损耗使能量更新在零功率附近呈凹性，因此对两个安全调度取平均可能导致电池过充；修正符号模式可恢复凸性，并将一维分段扩展为六维……（原文摘要在此处截断）

    arXiv:2612.47810v1 Announce Type: cross  Abstract: Cooperative battery fleets sharing a transformer must track tariffs while honoring day-long commitments: refilling energy by midnight, delivering promised kilowatt-hours in strict windows, obeying shared feeder limits, and avoiding irreversible peak-demand spikes. Standard runtime safety filters check only whether today's action leaves a physically valid future schedule---a viability test that ignores forced recovery cost. Across 1.26M closed-loop runs audited in exact rational arithmetic, we show that viability-only safety backfires under persistent commitments, and introduce performance-bounded residual safety contracts that jointly certify remaining feasibility and continuation cost. Four mechanisms govern closed-loop autonomy. First, asymmetric losses make energy updates concave across zero power so averaging two safe schedules can overcharge a battery; fixing sign patterns restores convexity, and widening a 1D segment to a six-ver
    
[^154]: TOWER：一个面向接触密集、长时程双手操作的物理基础基准

    TOWER: A Physically Grounded Benchmark for Contact-Rich, Long-Horizon Bimanual Manipulation

    [https://arxiv.org/abs/2612.47800](https://arxiv.org/abs/2612.47800)

    该论文提出 TOWER 基准：以可重复的叠叠乐结构为核心，通过实测校准的 Real2Sim 流水线构建对齐仿真环境，并提供 12,000 条真实与仿真演示，用于评估动作会改变物体接触与结构稳定性、后果随步骤累积的接触密集、长时程双手机器人操作任务。

    

    复杂的机器人操作需要理解视觉场景，并对物理交互进行推理，而这些交互的后果会在多个步骤中不断累积；然而现有基准大多聚焦于动作之间耦合较弱的短时程技能。我们提出 TOWER，一个面向接触密集、长时程双手操作的物理基础基准，其中每个动作都会改变物体的接触状态、结构稳定性以及后续交互的可行性。TOWER 基于可重复搭建的叠叠乐（Jenga）结构，定义了六个可配置的任务族，涵盖双手协调与工具使用，分布在十二种两层和三层配置中，并提供了 6,000 条真实遥操作演示和 6,000 条脚本化仿真演示。一个基于实测数据的 Real2Sim 流水线对场景几何、相机视角、机器人动力学和接触摩擦进行校准，构建对齐的仿真环境副本，以支持可扩展的评估。我们对四种策略架构在 48（原文摘要在此处截断）……

    arXiv:2612.47800v1 Announce Type: cross  Abstract: Complex robotic manipulation requires interpreting visual scenes and reasoning over physical interactions whose consequences compound across steps, yet existing benchmarks largely focus on short-horizon skills where actions remain weakly coupled. We introduce TOWER, a physically grounded benchmark for contact-rich, long-horizon bimanual manipulation, in which actions alter object contacts, structural stability, and the feasibility of subsequent interactions. Built on repeatable Jenga structures, TOWER defines six configurable task families spanning bimanual coordination and tool use across twelve two- and three-layer configurations, with 6,000 teleoperated real and 6,000 scripted simulated demonstrations. A measurement-grounded Real2Sim pipeline calibrates scene geometry, camera views, robot dynamics, and contact friction to construct aligned simulated counterparts for scalable evaluation. Evaluating four policy architectures across 48
    
[^155]: 智能体在切换工具前必须知道什么？部分批量执行后的可认证恢复

    What Must an Agent Know Before Switching Tools? Certified Recovery after Partial Batch Execution

    [https://arxiv.org/abs/2612.47799](https://arxiv.org/abs/2612.47799)

    本文针对智能体批量工具调用部分执行失败且原端点不可用的场景，刻画了安全跨工具恢复所需的确切观测与契约条件，并证明了一个充分必要的逐效果投影判据，使固定写入计划的有效性仅取决于信念集的（L(B), H(B)）信息。

    

    当智能体的批量工具调用在部分执行后超时、且原始端点变得不可用时，智能体必须在去重范围、粒度和副作用可能各不相同的替代工具之间进行重新规划。我们研究了安全跨工具恢复所需的确切观测与契约要求，使得在与故障后证据一致的所有历史中，每个被授权的效果在每个前缀上至多发生一次，并在终止时恰好发生一次。相对于适配器提供的完成边界与契约模型，回退动作被映射为信念集 B ⊆ 2^E 上互不相交的无条件追加集与跨历史幂等守卫集。虽然条件性恢复是部分可观测下强规划的一个实例，我们证明了一个充分必要的逐效果投影判据，表明固定写入计划的有效性仅通过 (L(B), H(B)) = (∩_{w∈B……（原文摘要在此处截断）

    arXiv:2612.47799v1 Announce Type: cross  Abstract: When an agent's batch tool call times out after partial execution and the original endpoint becomes unavailable, the agent must replan across alternative tools whose deduplication scope, granularity, and side effects may differ. We study the exact observation and contract requirements for safe cross-tool recovery so that every authorized effect occurs at most once on every prefix and exactly once at termination across all histories consistent with post-failure evidence. Relative to an adapter-supplied completion boundary and contract model, fallback actions map to disjoint unconditional-append ($U$) and cross-history idempotent-guard ($G$) sets over a belief set $B \subseteq 2^E$. While conditional recovery is an instance of strong planning under partial observability, we prove a necessary and sufficient per-effect projection criterion showing that fixed write-plan validity depends on $B$ solely through $(L(B), H(B)) = (\bigcap_{w\in B
    
[^156]: 面向语义用户与比特用户共存的上行NOMA异构联合检测

    Heterogeneous Joint Detection for Uplink NOMA with Coexisting Semantic and Bit Users

    [https://arxiv.org/abs/2612.47796](https://arxiv.org/abs/2612.47796)

    该论文提出了一种无需串行干扰消除的异构联合NOMA（HJ-NOMA）上行框架，利用基于深度学习的并行检测网络，在语义用户与比特用户共存场景下同时实现可靠的语义恢复和精确的符号检测。

    

    随着语义通信成为6G的原生AI范式，语义用户（SU）与比特用户（BU）的共存被设想为一个关键的过渡阶段。然而，现有的非正交多址接入（NOMA）方案主要依赖串行干扰消除（SIC），其存在高时延和误差传播问题，尤其是在将连续语义特征与离散数字符号解耦分离时问题更为突出。为解决这些局限，我们提出了异构联合NOMA（HJ-NOMA），这是一个上行链路框架，旨在支持一个BU和一个SU在高斯白噪声信道和衰落信道下的共存。HJ-NOMA通过基于深度学习的并行检测网络实现，无需借助SIC即可实现可靠的语义恢复和精确的符号检测。具体而言，一个双流预处理器首先提取模态特定的特征，随后……

    arXiv:2612.47796v1 Announce Type: cross  Abstract: As semantic communications emerge as a native-AI paradigm for 6G, the coexistence of semantic users (SUs) and bit users (BUs) is envisioned as a critical transitional phase. However, existing non-orthogonal multiple access (NOMA) schemes primarily rely on successive interference cancellation (SIC), which suffers from high latency and error propagation problems, particularly when disentangling continuous semantic features from discrete digital symbols. To address these limitations, we propose heterogeneous joint NOMA (HJ-NOMA), an uplink framework designed to accommodate the coexistence of a BU and an SU under both additive white Gaussian noise and fading channels. HJ-NOMA is realized through a deep learning-based parallel detection network that enables the reliable semantic recovery and accurate symbol detection without resorting to SIC. Specifically, a dual-stream pre-processor first extracts the modality-specific features, followed b
    
[^157]: DrTab：通过诊断、修订与重读，将表格基础模型适配于通用、工业与科学应用

    DrTab: Adapting Tabular Foundation Models for General, Industrial, and Scientific Applications via Diagnosis, Revision, and Re-reading

    [https://arxiv.org/abs/2612.47794](https://arxiv.org/abs/2612.47794)

    DrTab 提出一种针对冻结表格基础模型的任务时适配方法，通过盲诊断、证据节奏修订与共识重读三步机制，仅凭训练表格即可自动判断是否适配及适配程度，同时避免标签噪声导致的适配收益估计偏差。

    

    在科学与工业领域，研究团队通常只有有限的实验数据，且缺乏为每个新任务单独开发预测模型的资源。单一的表格基础模型（TFM）可以通过上下文学习将领域表征与这些观测数据相结合。那么，模型能否仅凭训练表格本身判断是否需要适配以及适配到何种程度？每个标签既是其所属行的预测目标，又是其他行的上下文。标签噪声会通过这两种角色以相反方向影响梯度，从而使适配收益的估计产生偏差；而在推理时排除验证行又会减少可用的上下文。我们提出 DrTab，一种在冻结骨干网络上进行任务时适配的方法。盲诊断在每个更新所依据的行之外的其他行上评估该更新，并产生一个证据分数；证据节奏的修订利用该分数来选择停止点或保留冻结模型；共识重读将预……（原文摘要在此处截断）

    arXiv:2612.47794v1 Announce Type: new  Abstract: Across science and industry, research teams often have limited experimental data and lack the resources to develop a predictive model for each new task. A single tabular foundation model (TFM) can combine domain representations with these observations through in-context learning. Can the model determine from the training table alone whether and how far to adapt? Each label serves as a prediction target for its own row and as context for other rows. Label noise can affect gradients in opposite directions through these two roles, biasing estimates of adaptation gains. Excluding validation rows at inference reduces the available context. We introduce DrTab, a method for task-time adaptation with a frozen backbone. Blinded diagnosis evaluates each update on rows that did not guide it and produces an evidence score. Evidence-paced revision uses this score to select a stopping point or retain the frozen model. Consensus re-reading combines pre
    
[^158]: 欺骗高斯多项式阈值函数的近最优独立性

    Near-Optimal Independence for Fooling Gaussian PTFs

    [https://arxiv.org/abs/2612.47788](https://arxiv.org/abs/2612.47788)

    本文证明了 M = Õ(k²/ε²) 的 M-独立标准高斯随机变量即可 ε-欺骗任意 k 次多项式阈值函数，将原有的双指数级上界改进至近最优，并验证了此前工作提出的最优界猜想。

    

    我们证明，M-独立的标准高斯随机变量能够 ε-欺骗任意 k 次多项式阈值函数，其中 M = Õ(k²/ε²)。这一结果改进了第二作者在 CCC 2011 中给出的 O_k(ε^{-4k·7^k}) 界，并且在相差对数因子的意义下达到了该工作中所猜想的最优界。事实上，我们所使用的 M-独立性的唯一性质是：输入分布在所有总次数不超过 M 的矩上与标准高斯分布一致。由于通过矩匹配来欺骗一类函数等价于夹逼多项式的存在性，我们的技术隐式地构造了这样的夹逼多项式。我们的证明在概念上十分简洁，它将高斯多项式的强反集中界与基于 Ornstein–Uhlenbeck（OU）波动算子的平滑技术相结合。更详细地说，我们在一个适当选取的随机时间 U 上对 OU 波动算子取平均。如果……（摘要原文在此处被截断）

    arXiv:2612.47788v1 Announce Type: cross  Abstract: We prove that $M$-wise independent standard Gaussians $\epsilon$-fool any degree-$k$ polynomial threshold function for $M = \widetilde{O}(k^2/\epsilon^2)$. This improves on the $O_k(\epsilon^{-4k \cdot 7^k})$ bound of the second author (CCC 2011) and matches, up to logarithmic factors, the bound conjectured in that work. In fact, the only property of $M$-wise independence that we use is that the input distribution agrees with the standard Gaussian on all moments of total degree at most $M$. Since fooling a class of functions via moment matching is equivalent to the existence of sandwiching polynomials, our technique implicitly constructs such polynomials.   Our proof is conceptually simple and combines a strong anticoncentration bound for polynomials of Gaussians with a smoothing technique based on the Ornstein--Uhlenbeck (OU) wave operator. In more detail, we average the OU wave operator over a suitably chosen random time $U$. If the 
    
[^159]: 更多模型还是更多样本？面向相关LLM集成的预算感知选择

    More Models or More Samples? Budget-Aware Selection for Correlated LLM Ensembles

    [https://arxiv.org/abs/2612.47784](https://arxiv.org/abs/2612.47784)

    提出预算感知的D²G贪心算法，通过估计每次调用对正确答案的边际信息增益，在固定调用预算下决定LLM集成应查询新模型还是对已有模型重复采样，并给出了信息效用的近似保证及紧的反例界。

    

    在固定的调用预算下，大语言模型（LLM）集成应该查询一个新模型，还是对已选定的模型进行重新采样？当模型之间存在共同的错误时，仅凭单个模型的准确率无法判断哪一次调用能提供更多信息。我们提出了“深度或多样性贪心”算法（Depth-or-Diversity Greedy，D²G），它从有标注的校准数据中学习一种固定的分配方案。在每一步，该算法都会选择在给定先前已选响应的条件下，对正确答案的估计信息增益最高的调用。对于有限答案集合，我们在联合可交换性和增益估计一致精确的条件下，为信息效用建立了近似保证。该界将残余的响应依赖性与估计误差分离开来。即使增益估计完全精确，D²G 也可能将全部预算花费在单一模型上，从而只捕获其他模型联合所提供信息的任意小的比例。我们的反例还表明该依赖系数是紧的。

    arXiv:2612.47784v1 Announce Type: new  Abstract: Under a fixed call budget, should a large language model (LLM) ensemble query a new model or resample one already selected? When models share errors, individual accuracy alone cannot determine which call provides more information. We introduce Depth-or-Diversity Greedy ($D^2G$), which learns a fixed allocation from labeled calibration data. At each step, it selects the call with the highest estimated information gain about the correct answer given previously selected responses. For finite answer sets, we establish an approximation guarantee for information utility under joint exchangeability and uniformly accurate gain estimates. The bound separates residual response dependence from estimation error. Even with exact gains, $D^2G$ can spend its entire budget on one model and capture an arbitrarily small fraction of the information other models provide jointly. Our counterexamples also show that the dependence coefficient is sharp. Across 
    
[^160]: ENCORE：基于终端矩校正的免训练少步扩散采样

    ENCORE: Training-Free Few-Step Diffusion Sampling with Terminal Moment Correction

    [https://arxiv.org/abs/2612.47778](https://arxiv.org/abs/2612.47778)

    提出ENCORE，一种无需训练的事后校正方法，通过复用相邻去噪步骤间的输出差异来修正少步扩散采样中频段功率损失和特征空间均值偏移这两类分布偏差，从而提升少步生成质量。

    

    扩散模型在视觉和音频生成中达到了最先进的水平，但采样过程需要对昂贵的去噪网络进行多次评估，而减少采样步数会严重降低样本质量。现有方法要么设计快速的ODE求解器，要么依赖辅助训练网络进行事后精修。我们证明，即使使用经过优化的ODE求解器，少步生成仍会以两种分布层面的方式系统性地偏离多步运行：(i) 各频段的功率损失，以及(ii) 特征空间中的均值偏移。由于这两者都是分布层面的属性，无法沿单条采样轨迹进行精确测量或校正：单个样本的巨大方差会掩盖整体均值偏移，并扭曲频率测量。为解决这一问题，我们提出了ENCORE——一种无需训练的事后校正方法，它复用去噪网络在相邻步骤间输出的差异，而这些差异原本会被采样器所忽略……（摘要原文在此处截断）

    arXiv:2612.47778v1 Announce Type: new  Abstract: Diffusion models achieve state-of-the-art quality in visual and audio generation, but sampling requires many evaluations of an expensive denoising network, and fewer steps severely degrade sample quality. Existing approaches either design fast ODE solvers or rely on auxiliary trained networks for post-hoc refinement. We show that even with optimized ODE solvers, few-step generation deviates systematically from many-step runs in two distributional ways: (i) a loss of power across frequency bands and (ii) a mean shift in a feature space. Because both are distribution-level properties, they cannot be precisely measured or corrected along a single sampling trajectory: the large per-sample variance masks the overall mean shift and distorts frequency measurements. To address this issue, we propose ENCORE, a training-free, post-hoc correction that reuses the differences between denoising outputs at consecutive steps, which the sampler otherwise
    
[^161]: 基于单张图像的自监督以对象为中心的跨视角推理

    Self-Supervised Object-Centric Cross-View Reasoning from a Single Image

    [https://arxiv.org/abs/2612.47774](https://arxiv.org/abs/2612.47774)

    PORT是一种自监督的以对象为中心的模型，能根据相机视角变化将单张图像中的对象潜在表示传输到目标视角，构建保持对象对应关系的多视角表示，从而支持下游3D推理和机器人操作。

    

    我们提出了基于粒子的对象表示传输，这是一种自监督的以对象为中心的模型，能够根据相对相机视角，直接将从单张源图像中提取的以对象为中心的潜在表示传输到目标视角。PORT不仅仅是生成新视角图像，而是变换每个对象的潜在表示，以预测其在不同水平相机视角下的位置、尺度、合成顺序和外观。这使得PORT能够从单张图像构建以视角为条件的多视角对象表示，同时保持对象跨视角的对应关系，并通过利用多个视角的对象潜在表示来实现下游的3D推理。我们提供了对象级评估指标和用于定量评估跨视角潜在表示传输准确性的协议。随后我们展示了所得到的多视角对象表示在机器人操作中的实用性。

    arXiv:2612.47774v1 Announce Type: cross  Abstract: We introduce Particle-based Object Representation Transport (PORT), a self-supervised object-centric model that directly transports object-centric latent representations extracted from a single source image to target viewpoints according to relative camera viewpoint. Rather than merely generating novel-view images, PORT transforms each object latent to predict its position, scale, compositing order, and appearance under different horizontal camera viewpoints. This enables PORT to construct viewpoint-conditioned multi-view object representations from a single image while preserving object correspondence across views, enabling downstream 3D reasoning by leveraging object latents across multiple viewpoints. We provide object-level evaluation metrics and a protocol for quantitatively assessing the accuracy of cross-view latent transport. We then demonstrate the utility of the resulting multi-view object representations in robotic manipulat
    
[^162]: 通过正则化子集选择增强微调大语言模型的可信度

    Enhancing Trustworthiness of Fine-Tuned LLMs via Regularized Subset Selection

    [https://arxiv.org/abs/2612.47773](https://arxiv.org/abs/2612.47773)

    提出一种两阶段计算高效的修复方法：先利用基于行列式点过程（DPP）正则化的子集选择识别并筛选导致可信度问题的少量多样化训练样本，再在近端Bregman响应函数（PBRF）框架下修复模型，从而在保持下游性能的同时显著增强微调后大语言模型的可信度。

    

    监督微调（SFT）可以提高大语言模型（LLM）的困惑度表现，但也可能降低其可信度——导致在用户交互过程中生成不真实、有偏见或不安全的内容。这些问题通常可以追溯到训练数据中的特定短语或模式。然而，纠正这些问题通常需要昂贵的重新训练或收集新数据。在这项工作中，我们提出了一种两阶段的、计算高效的SFT后模型修复方法，在保持下游性能的同时增强可信度。在第一阶段，我们识别出导致真实性、刻板印象偏见和机器伦理等可信度指标失败的训练样本，并使用基于行列式点过程（DPP）的正则化方法从中选择一个小规模且多样化的样本子集。在第二阶段，我们在近端Bregman响应函数（PBRF）框架下使用梯度方法修复模型。

    arXiv:2612.47773v1 Announce Type: cross  Abstract: Supervised fine-tuning (SFT) improves large language model (LLM) perplexity, but can also degrade trustworthiness -- leading to the generation of untruthful, biased, or unsafe content during user interactions. These issues are often traced back to specific phrases or patterns in the training data. However, correcting them usually requires expensive retraining or new data collection. In this work, we propose a two-stage, compute-efficient repair of the post-SFT models that enhances trustworthiness while preserving the downstream performance. In the first stage, we identify the training samples responsible for failures on trustworthiness metrics like truthfulness, stereotypical bias, and machine ethics -- and select a small, diverse subset of these examples using a determinantal point process (DPP)-based regularization. In the second stage, we repair the model under the framework of proximal Bregman response function (PBRF) using a gradi
    
[^163]: 基于潜在动力学的实体中心探索方法用于视觉强化学习

    Entity-Centric Exploration through Latent Dynamics for Visual Reinforcement Learning

    [https://arxiv.org/abs/2612.47771](https://arxiv.org/abs/2612.47771)

    该论文提出ECLAIR方法，通过在线学习无监督的实体中心表示并利用潜在动力学模型估计实体层面的新颖性，从而在视觉强化学习的长时程任务中实现更高效的探索。

    

    探索是强化学习的核心，但在具有高维视觉输入的长时程任务中，探索仍然充满挑战。在许多此类任务中，重要的结构并非体现在原始像素或完整状态的层面，而是体现在实体及其相互作用的层面。在本工作中，我们研究了如何利用实体结构，使视觉观测下的探索更加高效。通过建立动力学预测误差与基于信息增益的计数式探索之间的理论联系，我们证明了利用实体结构可以降低探索复杂度，这为我们以实体为中心的探索方法提供了理论动机。受此启发，我们提出了ECLAIR，这是一种以实体为中心的探索方法，它在线学习无监督的、以实体为中心的表示，并利用潜在动力学模型来估计实体层面的新颖性。通过在线训练，ECLAIR使得实体抽象能够随着智能体的交互不断提升（摘要在此处截断）。

    arXiv:2612.47771v1 Announce Type: new  Abstract: Exploration is central to reinforcement learning, but it remains challenging in long-horizon tasks with high-dimensional visual inputs. In many such tasks, important structure is not captured at the level of raw pixels or full states, but at the level of entities and their interactions. In this work, we explore how entity structure can be leveraged to make exploration more efficient under visual observations. Through a theoretical connection between dynamics-prediction error and count-based exploration via information gain, we show that exploiting entity structure can reduce exploration complexity, which motivates our entity-centric approach to exploration. Inspired by this, we introduce ECLAIR, an entity-centric exploration method that learns unsupervised, entity-centric representations online and uses a latent dynamics model to estimate entity-level novelty. By training online, ECLAIR allows the entity abstraction to improve as the age
    
[^164]: AirDive：针对冻结机器人策略的选择性修正

    AirDive: Selective Corrections for Frozen Robot Policies

    [https://arxiv.org/abs/2612.47757](https://arxiv.org/abs/2612.47757)

    AirDive 提出了一种无需训练的协议，通过“拯救减去干扰”来筛选最适合施加修正的任务，从而让冻结的机器人策略获得最大性能提升，并揭示了任务选择方式会显著改变不同策略之间的比较结果。

    

    增加第二个视角或向目标伸手，可以在某个任务上拯救一个冻结的机器人策略，但在另一个任务上却可能扰乱它。哪些任务值得帮助还取决于策略本身，因此为某个策略定制的任务列表可能会左右它与其他策略的比较结果。我们提出了 AirDive，这是一个无需训练的协议，用于找出修正在哪里对每个策略有帮助，以及这种选择如何塑造比较结果。我们的做法是让每个策略从相同的起点分别在有修正和无修正的情况下运行，以“拯救次数减去干扰次数”对任务进行排序，并在每个策略自己的任务列表、对等策略的列表和共享列表下分别评分。在 LIBERO-PRO 上，仅对 $\pi_{0.5}$ 的 27 个任务中的 7 个施加帮助，就能将成功率从 57.8% 提升到 78.2%，高于对全部 27 个任务施加帮助时的 71.4%。当与 OpenVLA-OFT 都使用后者的任务列表时，$\pi_{0.5}$ 领先 23.5 个百分点；而都使用它自己的列表时，领先 51.2 个百分点。在共享起点和新随机种子的设置下，这种变化依然重现。在 20 个新任务上，交换等长度的任务列表平均使策略间的差距变化 8.65 个百分点。

    arXiv:2612.47757v1 Announce Type: cross  Abstract: A second view or a reach toward the target can rescue a frozen robot policy on one task and disrupt it on another. Which tasks deserve help also depends on the policy, so a list fitted to one policy can decide how it compares with another. We introduce AirDive, a training-free protocol that finds where a correction helps each policy and how this choice shapes a comparison. Our idea is to run each policy with and without the correction from the same start, rank tasks by rescues minus disruptions, and score every policy under its own list, a peer's and a shared one. On LIBERO-PRO, helping $\pi_{0.5}$ on seven of 27 tasks raises success from 57.8% to 78.2%, above the 71.4% from helping on all 27. Its lead over OpenVLA-OFT is 23.5 points when both use OpenVLA-OFT's list and 51.2 when both use its own. The shift recurs from shared starts with new seeds. On 20 new tasks, swapping equal-length lists shifts the margin by 8.65 points on average
    
[^165]: 用于开放式流式视觉记忆的预测性能量吸引子

    Predictive Energy-Based Attractors for Open-Ended Streaming Visual Memory

    [https://arxiv.org/abs/2612.47753](https://arxiv.org/abs/2612.47753)

    提出预测性能量吸引子（PEBA）：一种基于冻结视觉骨干、状态复杂度为O(1)的流式视觉记忆，无需位姿、分割或预设场景数，即可在线将单目RGB流组织为可内容寻址的场景记忆，并克服了固定槽位、线性存储增长和“特征汤”模糊三大瓶颈。

    

    从单目RGB视频流中进行长时程感知，需要在线地将观测组织成持久的、可按内容寻址的场景记忆——且不依赖3D传感器、相机位姿、分割掩码或预设的场景数量。现有记忆机制面临三个结构性瓶颈：（i）竞争性槽位模型在零和softmax约束下固定了槽位数量，稀释了同时可见的场景，并且无法在未见过的地点保持静默；（ii）扁平的键值存储与Hopfield存储随时间以O(T)线性增长，既缺乏场景级别的分组，也无法通过“解释消去”处理跨场景共享的物体；（iii）将同时出现的不同地标绑定到同一共享表示中，会把检索到的特征平均成模糊的“特征汤”。我们提出预测性能量吸引子（PEBA），一种构建在冻结骨干网络patch之上的O(1)状态流式视觉记忆。在线阶段，PEBA通过对Noisy-OR预测性（模型）的无梯度闭式松弛，推断非互斥的场景激活……

    arXiv:2612.47753v1 Announce Type: cross  Abstract: Long-horizon perception from monocular RGB streams requires organizing observations online into persistent, content-addressable scene memories--without 3D sensors, camera pose, segmentation masks, or a preset scene count. Existing memory mechanisms face three structural bottlenecks: (i) competitive slot models fix the slot count under zero-sum softmax, diluting co-visible scenes and preventing quiescence on unseen places; (ii) flat key-value and Hopfield stores grow linearly as $O(T)$ without scene-level grouping or explaining away shared objects across scenes; and (iii) binding distinct co-occurring landmarks into a shared representation averages retrieved features into blurred "feature soup." We introduce Predictive Energy-Based Attractors (PEBA), an $O(1)$-state streaming visual memory atop frozen backbone patches. Online, PEBA infers non-exclusive scene activations via gradient-free, closed-form relaxation of a Noisy-OR Predictive 
    
[^166]: PATCH：补丁攻击、迁移、控制与加固

    PATCH: Patch Attacks, Transfer, Controls, and Hardening

    [https://arxiv.org/abs/2612.47746](https://arxiv.org/abs/2612.47746)

    本文系统复现并扩展了对抗性补丁攻击研究，发现补丁大小是攻击成败的关键（16x16 像素时成功率可达约 100%），跨数据集的定向迁移攻击几乎完全失效，并验证了随机补丁增强、量化和剪枝等防御手段在抵御固定补丁攻击时的有效性。

    

    对抗性补丁是一种攻击形式，它通过改变图像的一小部分区域，可能导致分类器对其产生错误分类。此前关于打印补丁的研究激发了本研究的动机。我们在 CIFAR-10 和 Imagenette 数据集的数字实验中，复现并扩展了跨架构、跨防御的补丁攻击。在 CIFAR-10 上，当补丁大小为 16x16 像素时，非定向补丁的攻击成功率达到 90%，定向补丁的成功率则从 5x5 时的约 9% 跃升至 16x16 时的约 100%。在 Imagenette 上，尽管白盒攻击成功率达到 100%，定向迁移攻击的成功率却骤降至约 0%。集成训练更偏向 VGG，而在留出的 MobileNetV2 上收益并不一致。针对一组固定的 CIFAR-10 补丁，与普通重训练相比，随机补丁增强将非定向攻击成功率从 30% 降低到 5%。4 位量化与全精度表现几乎相同；2 位量化在付出 8.9 个百分点干净准确率代价的情况下，将定向攻击成功率从 35% 降低到 14%；而 95% 剪枝加微调则给……（原文摘要在此处被截断）

    arXiv:2612.47746v1 Announce Type: cross  Abstract: Adversarial patches are a form of attack that changes a small portion of an image, which can cause a classifier to misclassify it. Prior work on printed patches motivates this study. We reproduce and extend patch attacks across architectures and defenses in digital experiments on CIFAR-10 and Imagenette. On CIFAR-10, untargeted patches reach 90% attack success when patches are 16x16 px, and targeted patches jump from about 9% at 5x5 to about 100% at 16x16. On Imagenette, targeted transfer collapses to about 0% despite 100% white-box success. Ensemble training favors VGG with inconsistent gains on held-out MobileNetV2. Against a fixed set of CIFAR-10 patches, random-patch augmentation cuts untargeted attack success from 30% to 5% versus plain retraining. 4-bit quantization performs almost identically to full precision, 2-bit reduces targeted success from 35% to 14% at an 8.9-point clean-accuracy cost, and 95% pruning with finetuning giv
    
[^167]: 面向风电功率预测的轻量级深度学习：一种高效的解耦时空自适应网络

    Lightweight Deep Learning for Wind Power Forecasting: An Efficient Decoupled Spatio-Temporal Adaptive Network

    [https://arxiv.org/abs/2612.47737](https://arxiv.org/abs/2612.47737)

    本文提出面向风电功率预测的轻量级深度学习框架DSTA-Net，通过解耦本征-动态表示学习机制分别建模固有时空模式与动态波动，并利用轻量级WindCode模块压缩表示、实现快速推理，在保持预测精度的同时大幅降低计算成本，适用于资源受限的风电场。

    

    准确的风电功率预测对于提高现代电网的效率、可靠性和稳定性至关重要，能够实现更好的调度、负载平衡以及可再生能源的并网整合。然而，现有深度学习模型在实际部署中面临关键挑战：（1）未能充分利用风机之间的空间依赖关系，（2）难以建模非平稳的时间动态，（3）计算成本过高，这限制了其在偏远或资源受限风电场的应用。为解决这些问题，我们提出了DSTA-Net，一种专为风电功率预测量身定制的轻量级高效深度学习框架。DSTA-Net引入了“解耦本征-动态表示学习”（DIDRL）机制，分别对本征时空模式与动态波动进行建模。此外，我们加入了轻量级的WindCode模块，该模块可压缩表示并实现快速推理，显著……（摘要在此处截断）

    arXiv:2612.47737v1 Announce Type: new  Abstract: Accurate wind power forecasting is essential for improving the efficiency, reliability, and stability of modern power grids, enabling better scheduling, load balancing, and renewable energy integration. However, existing deep learning models face critical challenges in practical deployment: (1) underutilization of spatial dependencies among turbines, (2) difficulty in modeling non-stationary temporal dynamics, and (3) high computational cost, which limits use in remote or resource-constrained wind farms. To address these issues, we propose DSTA-Net, a lightweight and efficient deep learning framework tailored for wind power forecasting. DSTA-Net introduces a Decoupled Intrinsic-Dynamic Representation Learning (DIDRL) mechanism to separately model intrinsic spatial-temporal patterns and dynamic fluctuations. Additionally, we incorporate a lightweight WindCode module that compresses representations and enables fast inference, significantly
    
[^168]: SingVL-S1：基于高效共享前缀并行推理的统一多模态决策模型

    SingVL-S1: Unified Multimodal Decision Models with Efficient Shared-Prefix Parallel Inference

    [https://arxiv.org/abs/2612.47735](https://arxiv.org/abs/2612.47735)

    SingVL-S1是一系列开源多模态决策模型，通过大规模数据整理、递归数据改进以及样本-训练-合并范式，将选择、判断和评分统一为单token预测，同时实现了双向决策准确性与共享前缀并行推理效率的兼顾。

    

    尽管大型多模态模型在开放式生成和推理方面表现出色，但由于自回归解码的限制，将其用于高频结构化决策任务仍然效率低下。构建统一的多模态决策模型面临两个核心挑战：一是平衡多问题场景下双向决策准确性与共享前缀效率之间的权衡，二是开发有效的训练方案，将强大的文本推理能力与视觉理解能力统一到单一模型中。我们提出了SingVL-S1，这是一个开源的4B和27B多模态决策模型系列，将Choice、Noul和Score统一为单token预测。为训练这些模型，我们整理了超过920万条文本样本和550万条多模态样本，并引入递归数据改进机制以实现迭代式的数据精炼。随后，我们采用样本-训练-合并范式，结合两阶段注意力训练和专家合并技术，将文本与视觉能力整合到统一模型中。在

    arXiv:2612.47735v1 Announce Type: new  Abstract: While large multimodal models excel at open-ended generation and reasoning, using them for frequent structured decision making remains inefficient due to autoregressive decoding. Building a unified multimodal decision model faces two core challenges: balancing the trade-off between bidirectional decision accuracy and shared-prefix efficiency across multiple questions, and developing effective training recipes to unify strong text reasoning and visual understanding into a single model. We introduce SingVL-S1, a family of open-source 4B and 27B multimodal decision models that unify Choice, Noul, and Score as single-token prediction. To train these models, we curate over 9.2M text and 5.5M multimodal examples and incorporate recursive data improvement for iterative data refinement. We then adopt a sample-train-merge paradigm with two-stage attention training and expert merging to integrate text and vision strengths into a unified model. At 
    
[^169]: 基于双线性耦合非线性张量分解的动态加权有向网络缺失链路权重预测

    Predicting Missing Link Weights in Dynamically Weighted Directed Networks via Bilinear-Coupled Nonlinear Tensor Factorization

    [https://arxiv.org/abs/2612.47728](https://arxiv.org/abs/2612.47728)

    该论文提出了双线性耦合增强的非线性张量潜在因子分解模型（BCNLFT），通过双线性耦合二次交互模块灵活刻画潜在因子间的复杂非线性关系，从而更准确地预测动态加权有向网络中的缺失链路权重。

    

    动态加权有向网络（DWDNs）刻画了物联网和加密货币交易网络等时变系统，其中带有权重的有向链路表示两个实体之间的特定交互。然而，由于实际条件的限制，许多链路权重无法被观测到，因此缺失链路权重预测变得至关重要。尽管张量潜在因子分解（LFT）已被证明在这项任务中有效，但现有的基于LFT的方法要么依赖于预定义的多线性交互，限制了对复杂潜在因子关系的灵活刻画；要么采用将潜在成分混合在一起的神经架构，掩盖了其独特的交互模式。受这些局限性的启发，我们开发了一种双线性耦合增强的非线性张量潜在因子分解（BCNLFT）模型。该模型采用双线性耦合二次交互（BCQI）模块来捕获成分……（摘要在此处截断）

    arXiv:2612.47728v1 Announce Type: new  Abstract: Dynamically weighted directed networks (DWDNs) characterize time-varying systems such as Internet of Things and cryptocurrency transaction networks, where a directed link with an associated weight represents a specific interaction between two entities. However, many link weights remain unobserved because of practical constraints, making missing link weight prediction essential. Although Latent Factorization of Tensors (LFT) has proven effective for this task, existing LFT-based approaches either rely on predefined multilinear interactions, limiting the flexible characterization of complex latent-factor relationships, or employ neural architectures that mix latent components and obscure their distinctive interaction patterns. Motivated by these limitations, we develop a Bilinear-Coupling-Enhanced Nonlinear Latent Factorization of Tensors (BCNLFT) model. It employs a Bilinear-Coupled Quadratic Interaction (BCQI) module to capture component
    
[^170]: AutoCLS：跨时间序列数据集的对比学习策略自动迁移

    AutoCLS: Automated Transfer of Contrastive Learning Strategies Across Time Series Datasets

    [https://arxiv.org/abs/2612.47726](https://arxiv.org/abs/2612.47726)

    AutoCLS框架通过学习数据集间共享的对比策略排序，并针对数据集特定偏好（如输入表示的选择）进行调整，实现了对比学习策略在时间序列数据集间的自动迁移，避免了在每个新数据集上从头搜索策略的高昂成本。

    

    对比学习可以在无标注数据的情况下生成时间序列表示。其有效性取决于对比策略的选择，包括数据增强、样本对构造、损失函数和温度参数。然而，最佳策略因数据集而异。在每个新数据集上从头搜索合适的策略需要数百次预训练运行，并且会丢弃先前搜索中获得的知识。我们的关键观察是：某些策略偏好在不同数据集之间是共享的，而另一些偏好（尤其是与输入表示相关的偏好）则是特定于数据集的。我们提出了AutoCLS，这是一个能够在时间序列数据集之间自动迁移对比策略偏好的框架。AutoCLS将策略空间扩展到包含输入表示（如原始波形或频谱图）的选择。我们开发了一个任务感知的对比学习策略比较器，它能够学习策略的共享排序。

    arXiv:2612.47726v1 Announce Type: new  Abstract: Contrastive learning can yield time series representations without labeled data. Its effectiveness depends on the contrastive strategy, including data augmentation, pair construction, loss function, and temperature. However, the best strategy varies across datasets. Searching for a suitable strategy from scratch on every new dataset requires hundreds of pre-training runs and discards knowledge gained from previous searches. Our key observation is that some strategy preferences are shared across datasets, while others, particularly those concerning input representations, are dataset-specific. We present AutoCLS, a framework that automatically transfers contrastive strategy preferences across time series datasets. AutoCLS extends the strategy space to include the input representation, such as a raw waveform or a spectrogram. We develop a Task-aware Contrastive Learning Strategy Comparator (T-CLSC). It learns a shared ranking of strategies 
    
[^171]: 基于分批边缘表的因果发现：信息损失、尖锐阈值与有限样本恢复

    Causal Discovery from Batched Marginal Tables: Information loss, sharp thresholds and finite-sample recovery

    [https://arxiv.org/abs/2612.47709](https://arxiv.org/abs/2612.47709)

    该论文研究了以丢失行标识符的分批边缘表形式发布的数据，建立了Bhattacharyya距离与加权平方边缘差之和的一致比较，由此导出极小极大速率与因果图马尔可夫等价类恢复的尖锐阈值，并给出基于图得分间隙的有限样本保证以及流式估计与惩罚搜索算法。

    

    每一批独立观测数据以若干边缘表的形式发布，这些边缘表共享相同的行，但行标识符已经丢失。我们证明了此类发布之间的Bhattacharyya距离与加权平方边缘差之和之间的一致双边比较。在大小为m的批次中，需要r个表来覆盖其变量的边缘获得权重m^{2-r}。该比较适用于固定有限字母表上、行质量具有下界的任意重叠情形。由此我们得到了逐单元的极小极大速率，以及针对最大入度为k的忠实、因果充分的定向无环图（DAG）的尖锐恢复阈值。当且仅当对每一组k+1个变量累积权重发散时，单一估计器即可在每个固定分布下精确恢复马尔可夫等价类。我们给出了基于图得分间隙的有限样本保证、一个流式估计器以及一个带惩罚的搜索方法。对冗余覆盖进行平均可显著……

    arXiv:2612.47709v1 Announce Type: cross  Abstract: Each batch of independent observations is released as several marginal tables. They share the same rows, but the row identifiers are lost. We prove a uniform two-sided comparison between the Bhattacharyya distance of two such releases and a weighted sum of squared marginal differences. In a batch of size $m$, a marginal requiring $r$ tables to cover its variables receives weight $m^{2-r}$. The comparison holds for arbitrary overlaps on fixed finite alphabets with row masses bounded below. It yields cellwise minimax rates and a sharp recovery threshold for faithful, causally sufficient directed acyclic graphs of maximum indegree $k$. A single estimator recovers the Markov equivalence class at every fixed law exactly when the accumulated weight diverges for every set of $k+1$ variables. We give a finite-sample guarantee in terms of a graph score gap, a streaming estimator and a penalized search. Averaging redundant covers substantially i
    
[^172]: 短训练，长草拟：扩展块扩散草稿模型的预测范围

    Train Short, Draft Long: Extending the Prediction Horizon of Block Diffusion Drafters

    [https://arxiv.org/abs/2612.47706](https://arxiv.org/abs/2612.47706)

    提出免训练的DStretch方法，通过精心设计的注意力掩码使块扩散草稿模型在推测解码中能够将草稿块外推至超出训练块大小，将平均接受长度较朴素双向扩展提升最高约16%，且几乎不损失原生前缀的接受效果。

    

    推测解码通过让目标模型并行验证来自较小草稿模型的多个token来加速语言模型推理。并行块扩散草稿模型通过在一次骨干网络前向传递中提出整个块，从而减少顺序计算。然而，我们发现这些模型能够正确预测超出其训练块大小的token。我们提出了DStretch，一种用于块大小外推的免训练方法。我们设计了一种精心构造的注意力掩码，使其对原生查询隐藏扩展部分，并对每个新增查询隐藏其之后的所有位置。在SPEED-Bench上，使用DStretch将DSpark和DFlash的草稿长度从七个token扩展到十四个token，与朴素的双向扩展相比，平均接受长度提升了9.59%–15.95%。此外，在几乎所有起始位置，被接受的原生前缀长度保持不变。通过DStretch增加的两个位置，我们为Qwen3-4B构建的五token DSpark草稿模型达到了七token草稿模型平均接受长度的99.23%（摘要在此处被截断）。

    arXiv:2612.47706v1 Announce Type: new  Abstract: Speculative decoding accelerates language model inference by letting a target model verify several tokens from a smaller drafter in parallel. Parallel block diffusion drafters reduce sequential work by proposing an entire block in one backbone pass. However, we find that they can correctly predict tokens beyond their training block size. We introduce DStretch, a training-free method for block-size extrapolation. We propose a carefully designed attention mask that hides the extension from native queries and all later positions from each added query. On SPEED-Bench, extending DSpark and DFlash drafts from seven to fourteen tokens with DStretch increases mean acceptance length by 9.59--15.95% over naive bidirectional extension. Moreover, the accepted native prefix length remains unchanged at almost all starts. With two positions added by DStretch, our five-token DSpark drafter for Qwen3-4B reaches 99.23% of our seven-token drafter's mean ac
    
[^173]: 仅解码器语言模型中生成前的检索答案内容读取

    Pre-generation Readout of Retrieved Answer Content in Decoder-Only Language Models

    [https://arxiv.org/abs/2612.47696](https://arxiv.org/abs/2612.47696)

    该研究提出线性映射方法PEAR，能够在仅解码器语言模型生成首个token之前从问题末尾的隐藏状态中读取其将要给出的答案内容，将参考答案被替代答案超越的中位数从十五个降至三到四个，并可通过隐藏状态预测模型即将出现的错误答案。

    

    在语言模型生成第一个token之前，我们能对其答案了解多少？我们拟合了一个线性映射PEAR，将问题末尾的隐藏状态映射到简短答案的嵌入。在TriviaQA数据集上，我们将参考答案与最多63个在类型、频率和长度上匹配的替代答案进行比较。在三个模型上，排名高于参考答案的替代答案数量中位数从使用提示嵌入时的十五个降至使用PEAR时的三到四个。当我们从模型自身的回答中抽取替代答案时，提示嵌入的表现更好。当在模型自身的答案上进行训练时，PEAR还能预测错误答案的内容。一个单独的分类器使用相同的隐藏状态来预测错误，其测试ROC曲线下面积（AUC）为0.65至0.77。为了研究这些状态如何影响生成，我们将两个问题的状态之差相加，此后模型在事实性……（原文摘要在此处截断）

    arXiv:2612.47696v1 Announce Type: new  Abstract: How much can we tell about a language model's answer before it generates the first token? We fit a linear map, PEAR, from the hidden state at the end of a question to an embedding of a short answer. On TriviaQA we compare the reference answer with up to 63 alternatives matched for type, frequency and length. Across three models, the median number of alternatives ranked above the reference falls from fifteen with a prompt embedding to three or four with PEAR. The prompt embedding performs better when we draw the alternatives from the model's own responses. When trained on the model's own answers, PEAR also predicts the content of incorrect answers. A separate classifier uses the same hidden states to predict errors with a test area under the ROC curve of 0.65-0.77. To study how these states affect generation, we add the difference between the states for two questions. The model then gives the other question's answer more often for factual
    
[^174]: 面向工业时间序列预测的因果残差-状态校正框架：协调观测反馈与运行状态约束

    A causal residual-state correction framework for industrial time-series forecasting: Coordinating observation feedback and operating-state constraints

    [https://arxiv.org/abs/2612.47692](https://arxiv.org/abs/2612.47692)

    提出了一种无需重新训练基线预测器的因果残差-状态校正（CRSC）框架，通过协调预测发布后的观测反馈与运行状态约束，将残差估计与校正强度选择解耦，在油井产量和风电功率预测等多个任务上显著提升了预测精度。

    

    随着运行条件的演变，工业预测模型可能表现出持续性误差，而校正所需的反馈只有在预测发布之后才可获得。我们提出了一种因果残差-状态校正（CRSC）框架，该框架将残差估计与校正强度选择相分离，且无需重新训练基线预测器。新获得的观测数据与存档的预测参考进行匹配，通过统一的估计器接口估计残差偏移量。校正强度则通过评估存档候选预测在其原始运行状态约束下的实际损失来进行自适应调整。在油井产量预测和风电功率预测上的实验表明，该框架在不同基线预测器和不同预测时间跨度下均提升了预测精度。对比实验揭示了残差估计与校正强度之间的相互作用，而基于未来标签的反事实（实验）……（原文摘要到此截断）

    arXiv:2612.47692v1 Announce Type: new  Abstract: Industrial forecasting models may exhibit persistent errors as operating conditions evolve, while the feedback needed for correction becomes available only after forecast issuance. We propose a causal residual-state correction (CRSC) framework that separates residual estimation from correction-strength selection without retraining the baseline forecaster. Newly available observations are matched with archived forecast references to estimate residual offsets through a common estimator interface. Correction strength is adapted by evaluating the realized losses of archived candidate forecasts under their original operating-state constraints. Experiments on oil-well production and wind-power forecasting demonstrate improvements in forecasting accuracy across different baseline forecasters and forecast horizons. Comparative experiments reveal the interplay between residual estimation and correction strength, while future-label counterfactual 
    
[^175]: 分组交叉验证中，何时更低的方差意味着更少的排名逆转？

    When Does Lower Variance Mean Fewer Ranking Reversals in Grouped Cross-Validation?

    [https://arxiv.org/abs/2612.47677](https://arxiv.org/abs/2612.47677)

    论文量化了分组交叉验证中方差最小化调度引发分类器排名逆转的概率，证明其超额逆转概率受 $O(1/h)$ 约束，且当轮数至少线性增长时可随 $h$ 指数衰减，说明更低方差并不必然带来更少的排名逆转。

    

    仅评估部分训练-测试划分时，有多大频率会逆转两个分类器穷举比较的结果？我们固定数据，并在分组交叉验证的所有轮次中将 $n$ 个参与者只洗牌一次。每一轮以三元组的形式对每个人测试一次。在一个九人任务中，每个最小化分数差方差的四轮调度都会以概率 $1/7$ 逆转排名，而另一种相同预算下的调度从不逆转。我们将方差最小化的超额逆转概率上界设为 $O(1/h)$，其中 $h=n(\mu+\sigma_v)/B$ 综合了穷举领先幅度 $\mu$、最小标准差 $\sigma_v$ 以及各三元组间分数差的极差 $B$。在所有使用互不相同三元组的调度中，这一量级在三轮内即可达到。对于该完整调度族，当轮数以至少线性方式增长直至穷举覆盖时，该界随 $h$ 呈指数衰减。即使匹配任意固定数量的矩……（摘要在此处截断）

    arXiv:2612.47677v1 Announce Type: cross  Abstract: How often does evaluating only some train-test splits reverse the result of an exhaustive comparison of two classifiers? We fix the data and shuffle $n$ participants once for all rounds of grouped cross-validation. Each round tests everyone once in triples. On a nine-person task, every four-round schedule minimizing the variance of the score difference reverses the ranking with probability $1/7$, while another at the same budget never does. We bound the excess reversal probability of variance minimization by $O(1/h)$, where $h=n(\mu+\sigma_v)/B$ combines the exhaustive lead $\mu$, minimum standard deviation $\sigma_v$ and range $B$ of score differences across triples. Over all schedules with distinct triples, this order is attainable in three rounds. For that full family the bound decays exponentially in $h$ when the number of rounds grows at least linearly up to exhaustive coverage. Even matching any fixed number of moments for every 
    
[^176]: VEIL：用于身份泄露抑制的视觉状态早期锚点稳定化方法

    VEIL: Visual-State Early-Anchor Stabilization for Identity Leakage Suppression

    [https://arxiv.org/abs/2612.47676](https://arxiv.org/abs/2612.47676)

    提出VEIL用户侧防御方法，利用固定的超早期去噪锚点、后验均值潜变量编码来稳定对抗性扰动优化，并通过归因引导机制精准作用于对保护目标贡献最大的条件位置和图像区域，从而有效抑制文本到图像个性化模型对用户面部身份的泄露。

    

    文本到图像的个性化技术仅需少量参考图像即可将主体的视觉身份绑定到一个标识符上，这使得从公开分享的人脸照片进行未经授权的图像合成成为可能。用户侧防御方法在图像发布前对其施加扰动，以损害下游的身份恢复能力，同时保持图像的视觉质量。然而，现有方法通常仅优化去噪或交叉注意力信号，而没有联合控制用于监督的扩散状态，以及优化过程中所针对的条件位置和图像区域。在本文中，我们提出了VEIL（视觉状态早期锚点身份泄露抑制），这是一种用户侧防御方法，通过固定的超早期去噪锚点和后验均值潜变量编码来稳定扰动优化过程。此外，该方法还通过归因引导的选择、显著性加权更新以及软……（摘要截断）来针对对保护目标贡献最大的条件位置和图像区域。

    arXiv:2612.47676v1 Announce Type: cross  Abstract: Text-to-image personalization can bind a subject's visual identity to an identifier using only a few reference images, enabling unauthorized synthesis from publicly shared face photos. User-side defenses perturb images before release to impair downstream identity recovery while preserving visual quality. However, existing methods typically optimize denoising or cross-attention signals without jointly controlling the diffusion states used for supervision and the conditioning positions and image regions targeted during optimization. In this paper, we propose VEIL (Visual-state Early-anchor Identity Leakage suppression), a user-side defense that stabilizes perturbation optimization using fixed ultra-early denoising anchors and posterior-mean latent encoding. It further targets conditioning positions and image regions that contribute most to the protection objective through attribution-guided selection, saliency-weighted updates, and soft 
    
[^177]: 分块递归全带宽Transformer

    Block Recurrent Full-Bandwidth Transformer

    [https://arxiv.org/abs/2612.47666](https://arxiv.org/abs/2612.47666)

    Block FBT通过在块间保留隐变量递归、块内移除递归的结构设计，使投机解码能够以单次前向传播并行精确验证一整块草稿token，同时保留FBT的生成质量优势。

    

    全带宽Transformer（FBT）将每个位置的最终隐状态反馈到下一个位置，在逐token解码时几乎零成本地提升生成质量。但这种递归机制使得token评分必须串行进行，因此投机解码无法在单次前向传播中并行验证草稿token。我们提出了分块递归全带宽Transformer（Block FBT），将序列划分为小块，每个位置通过注意力机制读取其所在块之前的所有隐变量。Block FBT在块之间保留隐变量递归，但在块内部移除递归，因此一次前向传播即可精确验证一整块草稿。Block FBT在随机块上进行训练，推理时根据被接受的草稿动态划分序列。我们在196M和897M参数规模上对标准Transformer、FBT和Block FBT进行了预训练和微调，并在GSM8K、MATH-500以及留出的OpenMathInstruct-2问题上进行了评估。

    arXiv:2612.47666v1 Announce Type: cross  Abstract: Full-Bandwidth Transformer (FBT) feeds each position's final hidden state back into the next position, improving generation quality at practically no cost when decoding token by token. But this same recurrence makes token scoring sequential, so speculative decoding cannot verify drafts in parallel in one forward pass. We propose the Block Recurrent Full-Bandwidth Transformer (Block FBT), where we partition sequences into small blocks, and every position reads all latents before its block through attention. Block FBT keeps latent recurrence across blocks but removes it within each block, so one forward pass verifies a block of drafts exactly. Block FBT is trained on random blocks, and during inference we dynamically partition the sequence according to the accepted drafts. We pretrain and fine-tune transformers, FBT, and Block FBT at 196M and 897M parameters and evaluate them on GSM8K, MATH-500, and held-out OpenMathInstruct-2 problems. 
    
[^178]: 归因约束SMOTE：面向不平衡分类的解释引导过采样方法的受控评估

    Attribution-Constrained SMOTE: A Controlled Evaluation of Explanation-Guided Oversampling for Imbalanced Classification

    [https://arxiv.org/abs/2612.47659](https://arxiv.org/abs/2612.47659)

    本文提出AC-SMOTE，利用SHAP特征归因对近邻搜索度量加权并缩短高归因特征方向的插值步长以引导SMOTE过采样，但严格的受控实验表明其性能与标准SMOTE几乎无统计学显著差异。

    

    基于SMOTE的过采样方法在选择插值配对样本和放置新生成样本点时，并不考虑究竟是哪些特征区分了不同类别。本文研究了特征归因信息能否改变这一状况。归因约束SMOTE（AC-SMOTE）从随机森林代理模型中获取SHAP值，利用这些值对近邻搜索的度量进行加权，并沿着高归因特征方向缩短插值步长。该方法在十个数据集（不平衡比率介于2.8至578之间）和三个分类器上与七种基线方法进行了比较，实验采用了重复交叉验证、Friedman与Wilcoxon检验，以及Holm和Benjamini-Hochberg多重比较校正。结果表明，AC-SMOTE相比不做重采样能够提升G-mean和平衡准确率，但其他过采样方法同样能做到这一点。与标准SMOTE相比，各分类器上G-mean的中位数差异均低于0.002；除在XGBoost的AUC-PR指标上优于ADASYN之外，没有任何针对SMOTE家族基线方法的原始特征性能优势能够通过Holm校正，等效性检验也表明……

    arXiv:2612.47659v1 Announce Type: new  Abstract: SMOTE-derived oversamplers choose interpolation partners and place new points without regard to which features separate the classes. This paper examines whether feature attributions can change this. Attribution-Constrained SMOTE (AC-SMOTE) takes SHAP values from a Random Forest surrogate, uses them to weight the neighbor-search metric, and shortens the interpolation step along features with high attribution. It is compared with seven baselines on ten datasets (imbalance ratio 2.8 to 578) and three classifiers, using repeated cross-validation, Friedman and Wilcoxon tests, and Holm and Benjamini-Hochberg correction. AC-SMOTE improves G-mean and balanced accuracy over no resampling, but the other oversamplers do so as well. Against SMOTE, the median G-mean difference is below 0.002 for every classifier, no raw-feature win over a SMOTE-family baseline other than ADASYN on AUC-PR with XGBoost survives Holm correction, and equivalence tests bo
    
[^179]: ZK-PAC 审计：零知识模型评估的学习理论保证

    ZK-PAC Auditing: Learning-Theoretic Guarantees for Zero-Knowledge Model Evaluation

    [https://arxiv.org/abs/2612.47658](https://arxiv.org/abs/2612.47658)

    本文提出零知识PAC审计框架，引入“选择-迁移风险”这一核心量，并证明该风险项对于仅建立经验关系的零知识证明而言，是保证总体有效性（即从密码学有效性推广到真实分布有效性）的必要且充分条件。

    

    零知识证明可以在隐藏模型和测试数据的同时，为经验性的机器学习测试提供认证。然而，密码学意义上的有效性并不等于总体意义上的有效性：私有模型可能在查看隐藏测试集之后才被选定，而经过正确评估的数据集也可能并非来自所声称部署分布的真实样本。本文给出了零知识概率近似正确（ZK-PAC）审计的一种来源感知与选择感知的刻画。其核心量是“选择-迁移风险”：即一个被允许的、依赖样本的私有见证者满足所证明的经验谓词、却违反其总体对应物的最坏概率。我们证明，对于任何仅建立经验关系的证明而言，在密码学可靠性、完备性和来源错误的容许范围内，这一项既是必要的也是充分的。对于经验分数损失证书，不受限制的私有选择会降低（原文在此处截断）。

    arXiv:2612.47658v1 Announce Type: cross  Abstract: Zero-knowledge proofs can certify an empirical machine-learning test while hiding both the model and the test data. Cryptographic validity, however, is not population validity. A private model may have been selected after inspecting the hidden test set, and a correctly evaluated dataset may not be an authentic sample from the claimed deployment distribution. We give a source- and selection-aware characterization of zero-knowledge probably approximately correct (ZK-PAC) auditing. Its central quantity is the selection-transfer risk: the worst probability that an allowed sample-dependent private witness satisfies the proved empirical predicate but violates its population analogue. We show that this term is both necessary and sufficient, up to cryptographic soundness, completeness, and provenance errors, for any proof that establishes only the empirical relation. For empirical-score loss certificates, unrestricted private selection reduces
    
[^180]: 单槽位延迟专家反馈：利用持续期信号校准请求

    One Slot for Delayed Expert Feedback: Calibrating Requests with Duration Signals

    [https://arxiv.org/abs/2612.47656](https://arxiv.org/abs/2612.47656)

    该论文证明了在延迟专家反馈的在线预测中，已知的未过期延迟轮数这一信号是在请求决策之前还是之后提供，会将极小极大遗憾从 Θ(√T) 改变为 Θ(√(T(1+s)))，并提出了一种无需预知 S 和 T 即可对所有延迟轮次集合 S 达到 O(|S|+√((T+D_S̄)ln K)) 遗憾界的策略。

    

    学习器每一轮都进行预测，但一次只能等待一个损失向量。每次预测之后，一个服务将同一个随机截断值与两个量进行比较：今天的延迟，以及早先各轮中延迟尚未过期的已知轮数（无论这些轮次是否被请求）。将第二个答案的提供时机从请求决策之前移动到请求决策之后，会使极小极大遗憾从 Θ(√T) 变为 Θ(√(T(1+s)))。该结论适用于两个专家、总延迟至多为 T、正延迟至多出现在 s 个二进制（dyadic）区间内，以及截断值独立抽取且在整数 k≥0 处尾部为 1/(1+k) 的情形。对每一组 T,s，同一个输入分布可同时见证这两种速率。当少数等待时间非常长时，哪些轮次被计入至关重要。如果只计入仍在时效范围内的轮次，且两个答案都提前给出，那么一个策略可以在不知道 S 或 T 的情况下，对每一个集合 S 保证 O(|S|+√((T+D_S̄)ln K)) 的遗憾界，其中 K 是专家数量。

    arXiv:2612.47656v1 Announce Type: cross  Abstract: A learner predicts every round but can wait for only one loss vector at a time. After each prediction, a service compares the same random cutoff with two quantities: today's delay and a known count of earlier rounds whose delays have not expired, whether requested or not. Moving the second answer from just before to just after the request decision changes minimax regret from \(\Theta(\sqrt T)\) to \(\Theta(\sqrt{T(1+s)})\). This holds for two experts, total delay at most \(T\), positive delays in at most \(s\) dyadic ranges, and cutoffs drawn independently with tail \(1/(1+k)\) at integers \(k\ge0\). One input distribution witnesses both rates for each \(T,s\). Which rounds count matters when a few waits are very long. If only rounds within their age limits count and both answers come early, one policy guarantees \(O(|S|+\sqrt{(T+D_{\bar S})\ln K})\) for every set \(S\) without knowing \(S\) or \(T\). Here \(K\) is the number of expert
    
[^181]: PA-Tree：面向采样感知投机解码的稀疏CDF蒸馏

    PA-Tree: Sparse CDF Distillation for Sampling-Aware Speculative Decoding

    [https://arxiv.org/abs/2612.47627](https://arxiv.org/abs/2612.47627)

    PA-Tree通过在稀疏候选集上蒸馏目标模型的累积分布函数（CDF）来预测其采样区间，使投机解码能够感知目标模型的采样分布，从而显著提升每轮接受的token数量。

    

    在逆变换采样中，一个token的概率决定了其采样区间的宽度，但其位置仍然未知。因此，即使对该概率的估计非常准确，也可能导致起草模型偏向错误的分支。我们提出了PA-Tree，它通过在稀疏候选集上蒸馏目标模型的累积分布函数（CDF）来预测目标模型的采样区间。我们按token ID顺序将目标词表划分为16个候选token和17个间隙，并同时拟合概率质量及其累积和。在推理阶段，PA-Tree根据目标模型随机采样落点相对于预测区间的位置来为各分支打分，并通过动态规划利用这些分数来分配验证节点。我们在九个数据集共3,030个请求上对Qwen3.8-27B进行了评估，起草节点预算为7个。相对于DSpine和DFlash2的原生链，PA-Tree将每轮提交的token数量分别提升了14.50%和16.15%，并削减……

    arXiv:2612.47627v1 Announce Type: new  Abstract: In inverse transform sampling, a token's probability gives the width of its sampling interval but leaves its location unknown. Even an accurate estimate of that probability can therefore lead a drafter to favor the wrong branch. We present PA-Tree, which predicts the target model's sampling intervals by distilling its cumulative distribution function (CDF) over a sparse set of candidates. We partition the target vocabulary into 16 candidate tokens and 17 gaps in token ID order, then fit both the probability masses and their cumulative sums. At inference, PA-Tree scores branches by where the target's random draws fall relative to the predicted intervals. A dynamic program allocates verification nodes using these scores. We evaluate Qwen3.8-27B on 3,030 requests across nine datasets with a budget of seven draft nodes. Relative to the native chains of DSpine and DFlash2, PA-Tree increases tokens committed per round by 14.50% and 16.15%, cut
    
[^182]: 面向生成模型的约束传输映射学习

    Learning Constrained Transport Maps for Generative Models

    [https://arxiv.org/abs/2612.47619](https://arxiv.org/abs/2612.47619)

    提出了一种传输映射优化框架，无需重新训练模型，即可校正预训练生成模型的样本，使其满足训练时未出现的新约束（如机器人工作空间中的新障碍物），同时避免投影方法导致的质量坍缩问题。

    

    预训练的生成模型在部署时常常面临训练阶段未曾出现的约束条件，例如机器人工作空间中新出现的障碍物。针对每个新约束重新训练模型代价高昂，且在仅有模型样本可用时甚至是不可能实现的，而将不可行样本投影到约束集上会导致其质量坍缩到约束边界上。我们开发了一个针对传输映射的优化框架，用于校正样本并保持模型本身不变。该框架在一个参数化的映射族上最小化样本的位移，同时满足传输分布上的机会约束，以及在一个指定输入集合上每一点处都成立的硬约束，并引入熵项来防止映射发生质量坍缩。该框架涵盖神经网络、非凸约束，以及在分离目标之间可以撕裂的映射，因为我们只要求映射在有限多个单元的每一个上满足Lipschitz条件。

    arXiv:2612.47619v1 Announce Type: cross  Abstract: Pretrained generative models are often deployed under constraints that were absent from their training, such as new obstacles in the workspace of a robot. Retraining the model for each new constraint is costly, and impossible when only its samples are available, while projecting infeasible samples onto the constraint set collapses their mass onto its boundary. We develop an optimization framework for transport maps that correct the samples and leave the model unchanged. The framework minimizes the displacement of the samples over a parametrized family of maps, subject to a chance constraint on the transported distribution and a hard constraint at every point of a designated set of inputs, with an entropy term that keeps the map from collapsing mass. It covers neural networks, nonconvex constraints, and maps that tear between separated targets, since we only require the map to be Lipschitz on each of finitely many cells. To solve the pr
    
[^183]: AI4Plasma IV：代理模型辅助的电容耦合等离子体处理多目标优化

    AI4Plasma IV: Surrogate-Assisted Multiobjective Optimization of Capacitively Coupled Plasma Processing

    [https://arxiv.org/abs/2612.47605](https://arxiv.org/abs/2612.47605)

    该论文构建了基于几何感知傅里叶神经算子的深度集成代理模型，并系统比较多种多目标优化算法，实现了电容耦合等离子体处理中运行条件与腔室几何结构的联合优化，在大幅减少昂贵模拟次数的同时最大化平均离子通量并最小化其径向不均匀性。

    

    在半导体制造中，对晶圆上高且空间均匀的刻蚀速率的需求，促使人们努力最大化平均离子通量，同时最小化其径向不均匀性。这需要对运行条件和反应腔室几何结构进行联合优化。然而，空间填充采样可能需要大量昂贵的等离子体模拟，而基于求解器的直接优化则需要反复进行模拟。在这项工作中，研究了代理模型辅助的多目标优化在电容耦合等离子体处理中的有效性，特别关注训练数据覆盖范围、代理模型预测精度以及优化算法的选择。基于二维流体模拟训练了一个由几何感知傅里叶神经算子模型组成的深度集成模型，用于预测等离子体场和晶圆离子通量分布。在本研究比较的六种多目标优化算法中，非支配……

    arXiv:2612.47605v1 Announce Type: new  Abstract: In semiconductor manufacturing, the demand for high and spatially uniform etch rates across the wafer motivates efforts to maximize the mean ion flux while minimizing its radial nonuniformity. This requires joint optimization of operating conditions and reactor geometry. However, space-filling sampling can require many costly plasma simulations, while direct solver-based optimization entails repeated simulations. In this work, the effectiveness of surrogate-assisted multiobjective optimization is investigated for capacitively coupled plasma processing, with particular emphasis on training data coverage, surrogate prediction accuracy and the choice of optimization algorithm. A deep ensemble of geometry-aware Fourier neural operator (Geo-FNO) models is trained on two-dimensional fluid simulations to predict plasma fields and wafer ion flux profiles. Among the six multiobjective optimization algorithms compared in this study, nondominated s
    
[^184]: 扩散模型中空间关系何时变得可预测？

    When Do Spatial Relations Become Predictable in Diffusion Models?

    [https://arxiv.org/abs/2612.47597](https://arxiv.org/abs/2612.47597)

    该研究通过分离表示与读取方式的新框架发现，扩散模型中空间关系可预测性的早期提升主要源于中间表示变得更容易读取，且去噪阶段、模态和读取方式共同决定了空间信息的预测结果。

    

    arXiv:2612.47597v1 公告类型：cross 摘要：理解视觉信息在生成过程中如何产生和演化，对于解释扩散模型的工作机制和降低推理成本至关重要。研究人员通常通过从中间表示预测最终结果来追踪这一过程。然而，预测准确率既取决于表示本身，也取决于读取表示的方式。我们采用一个将这两个因素分离的框架来研究空间关系。通过将固定预测器跨去噪步骤迁移，实验表明空间可预测性的早期提升在很大程度上源于不断演化的表示变得更容易读取。区分最终布局的信号在SD3.5-Medium的文本流和FLUX.1-dev的图像流中更强。在FLUX.1-dev的后期阶段，对相同激活的两种读取方式呈现出显著不同的轨迹，最终准确率相差19.55个百分点。这些发现表明，去噪阶段、模态和读取方式的选择共同塑造了……（摘要原文在此处截断）

    arXiv:2612.47597v1 Announce Type: cross  Abstract: Understanding how visual information emerges and evolves during generation is essential to explaining how diffusion models work and reducing inference costs. Researchers often track this process by predicting final outcomes from intermediate representations. Prediction accuracy, however, depends on both the representation and how it is read out. We study spatial relations using a framework that separates these two factors. Transferring fixed predictors across denoising steps shows that early gains in spatial predictability largely arise as the evolving representations become easier to read. The signal distinguishing final layouts is stronger in the text stream of SD3.5-Medium and the image stream of FLUX.1-dev. Late in FLUX.1-dev, two readouts of identical activations follow markedly different trajectories, ending 19.55 percentage points apart in accuracy. These findings show how denoising stage, modality, and readout choice jointly sh
    
[^185]: 扩散噪声中的对象特异性空间偏差

    Object-Specific Spatial Biases in Diffusion Noise

    [https://arxiv.org/abs/2612.47593](https://arxiv.org/abs/2612.47593)

    该论文发现扩散模型的初始噪声会系统性地使特定对象偏向特定空间位置，并通过估计对象对噪声通道的敏感性找到一维干预方向，仅调整该方向系数即可显著提升或降低空间关系生成的成功率。

    

    条件生成模型依赖随机采样来实现多样性，并依赖外部条件来约束其生成的内容。然而，随机性如何影响模型对显式语义约束的遵循程度，目前尚不完全清楚。我们通过空间关系来研究这一问题，发现初始噪声会系统性地使特定对象偏向占据特定位置。通过分解在相反空间指令下布局的变化，我们发现粗噪声扰动效应的最大成分与所要求的方向无关。我们利用早期去噪器的响应来估计每个对象对噪声通道的敏感性，并确定了一个可泛化到未见对象对的一维干预方向。在SD3.5-Medium中，仅改变沿该方向的系数，就能使一条指令的空间关系生成成功率提高13.48个百分点，而使其反向指令的成功率降低17.97个百分点。FLUX.1-dev则表现出较小的…（原文摘要截断）

    arXiv:2612.47593v1 Announce Type: cross  Abstract: Conditional generative models rely on random sampling for diversity and on external conditions to constrain what they generate. How randomness affects adherence to explicit semantic constraints is not yet fully understood. We study this question through spatial relations and find that initial noise systematically biases which objects occupy which locations. By decomposing layout changes under opposite spatial instructions, we find that the largest component of the effect of coarse noise perturbations is independent of the requested direction. We estimate each object's sensitivity to noise channels from early denoiser responses and identify a one-dimensional intervention direction that generalizes to unseen object pairs. In SD3.5-Medium, varying only the coefficient along this direction raises success by 13.48 percentage points for one instruction and lowers it by 17.97 percentage points for its reverse. FLUX.1-dev exhibits a smaller sh
    
[^186]: 二阶优化器的哈密顿力学与训练数据归因的格林函数

    Hamiltonian mechanics of second-order optimizers and the Green function of training-data attribution

    [https://arxiv.org/abs/2612.47586](https://arxiv.org/abs/2612.47586)

    该论文用Bateman-Galley倍增的哈密顿力学框架统一解释了二阶优化器（Levenberg-Marquardt、Gauss-Newton、阻尼自然梯度及其动量版本）源于将摩擦和质量从参数转移到网络函数，并把训练数据归因（影响函数）对应为响应场格林函数的等时与静态极限。

    

    基于梯度的优化器是耗散力学系统。在自由度的Bateman-Galley倍增框架下，将网络视为完整约束、其狄拉克括号即为反向传播，我们证明：把摩擦和质量从参数转移到网络函数上即可生成二阶优化器——输出上的摩擦给出Levenberg-Marquardt流和Gauss-Newton流，以及在Fisher度量下的阻尼自然梯度；输出上的质量则给出它们的动量版本，即统计流形上的阻尼测地线运动。这种倍增还解释了第二个副本：它与第一个副本之差正是训练的响应场，二者通过推迟格林函数相耦合。副本之间的狄拉克括号——即正则化的逆Fisher度量——正是该格林函数的等时跃变，其等时极限和静态极限分别对应阻尼Gauss-Newton方法与经典的影响函数。

    arXiv:2612.47586v1 Announce Type: cross  Abstract: Gradient-based optimizers are dissipative mechanical systems. In the Bateman-Galley doubling of the degrees of freedom, with the network as holonomic constraints whose Dirac bracket is backpropagation, we show that moving the friction and the mass from the parameters to the network function generates the second-order optimizers: friction on the outputs gives the Levenberg-Marquardt and Gauss-Newton flows and, in the Fisher metric, the damped natural gradient; mass on the outputs gives their momentum versions as damped geodesic motion on the statistical manifold. The doubling also explains the second copy: its difference from the first is the response field of training, coupled to it by the retarded Green function. The Dirac bracket between the copies, the regularized inverse Fisher metric, is the equal-time jump of this Green function, whose equal-time and static limits are the damped Gauss-Newton and the classical influence functions 
    
[^187]: 通过适配专家输出恢复剪枝后的混合专家模型

    Recovering Pruned MoEs by Adapting Expert Outputs

    [https://arxiv.org/abs/2612.47585](https://arxiv.org/abs/2612.47585)

    该研究通过知识蒸馏为每个保留专家学习通道缩放或秩一修正来恢复剪枝后混合专家模型的算术性能，在OLMoE上比仅蒸馏路由器的方法高出20.9个百分点。

    

    对专家进行剪枝可以减少混合专家语言模型的内存占用，但可能会大幅降低其算术准确率。我们研究了如何分配固定的恢复预算：为每个保留的专家训练一个向量，其参数量与路由器的参数量相当。我们使用下一词元知识蒸馏（KD）来学习通道缩放或秩一修正，并在推理前将它们合并到专家权重中。在分别调整学习率后，在三个高度剪枝模型上的GSM8K和SVAMP所有配对实验中，两种专家输出更新方法均优于仅路由器蒸馏（Router KD）。在OLMoE上，秩一KD在留出的GSM8K测试问题上比路由器KD高出20.9个百分点。对于算术能力恢复，我们推荐在Qwen3上使用通道KD（因其简单性），在OLMoE上使用参数量匹配的低秩适配（Matched LoRA）以获得更高准确率。算术之外的能力迁移效果则取决于模型、任务和学习率。

    arXiv:2612.47585v1 Announce Type: cross  Abstract: Pruning experts reduces the memory footprint of mixture-of-experts language models but can sharply reduce arithmetic accuracy. We study where to allocate a fixed recovery budget. Training one vector per retained expert matches the router's parameter count. We use next-token knowledge distillation (KD) to learn channel scales or rank-one corrections and merge them into the expert weights before inference. With learning rates tuned separately, both expert output updates outperform router-only distillation (Router KD) in every paired run on GSM8K and SVAMP across three heavily pruned models. On OLMoE, Rank-one KD gains 20.9 percentage points over Router KD on held-out GSM8K questions. For arithmetic recovery, we recommend Channel KD on Qwen3 for its simplicity and parameter-matched low-rank adaptation (Matched LoRA) on OLMoE for higher accuracy. Transfer beyond arithmetic depends on the model, task and learning rate.
    
[^188]: 面向通信的人工智能流数学理论

    A Mathematical Theory of AI Flow for Communication

    [https://arxiv.org/abs/2612.47569](https://arxiv.org/abs/2612.47569)

    本文提出人工智能流的数学理论，通过统一的图熵框架和三大定律，首次将香农-韦弗通信理论的三个层次统一起来，并创新性地引入计算复杂度，揭示了信息压缩能力与计算成本之间的新权衡原理。

    

    在20世纪40年代，香农和韦弗将通信问题分为三个层次，即符号层、语义层和有效性层。然而，这些层次之间至今仍缺乏统一的理论框架。本文中，人工智能流发展了一种统一的图熵表述方法，用于刻画实现各层次通信目标所需的信息，从而揭示了一种连接全部三个层次的新型信息压缩原理。在此基础上，我们进一步将计算复杂度引入该理论框架，这是经典信息论中未曾考虑的因素。此外，由于信息压缩能力与计算成本之间的权衡在理论上尚未被探索，我们基于图熵提出了人工智能流的三大定律。具体而言，信息容量定律量化了信息压缩能力……（原文摘要在此处截断）

    arXiv:2612.47569v1 Announce Type: new  Abstract: In the 1940s, Shannon and Weaver classified communication problems into three levels, i.e., the Symbol Level (Level A), the Semantic Level (Level B), and the Effectiveness Level (Level C). However, these levels still lack a unified theoretical framework. Here, artificial intelligence~(AI) Flow develops a unified graph entropy formulation to characterize the information needed to achieve the communication objective of each level, which reveals a new principle of information compression that bridges all three levels. On this basis, we further introduce computational complexity into the theoretical framework, which is not considered in classical information theory. Moreover, since the tradeoff between information compression capacity and computational cost remains theoretically unexplored, we formulate three laws of AI Flow based on graph entropy. Specifically, the Law of Information Capacity quantifies the information compression capacity 
    
[^189]: SHSE：分层世界模型中的短时程规划与长时程引导

    SHSE: Short-Horizon Planning with Long-Horizon Guidance in Hierarchical World Models

    [https://arxiv.org/abs/2612.47561](https://arxiv.org/abs/2612.47561)

    提出了一种无需训练的SHSE方法，在分层世界模型中将中间层规划聚焦于下一个可执行片段，同时通过高层子目标投影评分保留长时程引导，实现了短时程执行与长时程目标的协调。

    

    在长时程任务中，总体目标可以保持稳定，而通往目标的路径会在执行过程中被修改。一个即时进展有限的动作可能为后续步骤做准备，但重新规划可能会替换其价值所依赖的后续计划。我们研究了在分层世界模型中，中间层规划应如何协调对预测后续计划的依赖与选择下一个可执行动作。我们提出短时程子目标执行（SHSE），这是一种无需训练的方法，它将中间层搜索聚焦于下一个可执行片段，同时保留上层目标的引导。SHSE优化一个潜在宏动作，通过密集的上层投影将其预测终点与高层子目标进行评分对比，并将物理执行委托给现有的低层控制器。规划长度和目标更新被分开指定，从而在同一接口内支持持久目标和刷新目标。使用冻结的H-JE（原文摘要至此截断）

    arXiv:2612.47561v1 Announce Type: cross  Abstract: In long-horizon tasks, an overarching goal can remain stable while the path toward it is revised during execution. An action with limited immediate progress may prepare a later step, yet replanning can replace the continuation on which its value depends. We study how intermediate planning should coordinate its reliance on predicted continuations with selecting the next executable action in hierarchical world models. We propose Short-Horizon Subgoal Execution (SHSE), a training-free method that focuses intermediate search on the next executable segment while preserving upper-level goal guidance. SHSE optimizes one latent macro-action, scores its predicted endpoint against a high-level subgoal via dense upper-level projection, and delegates physical execution to the existing low-level controller. Planning length and goal updating are specified separately, supporting persistent and refreshed targets within one interface. Using frozen H-JE
    
[^190]: 诚实评估如何改变少视角高斯泼溅：位姿、协议与几何

    What Honest Evaluation Changes in Few-View Gaussian Splatting: Poses, Protocols and Geometry

    [https://arxiv.org/abs/2612.47553](https://arxiv.org/abs/2612.47553)

    该论文通过4,244次受控实验揭示，少视角新视角合成的常规评估协议因使用测试视图的COLMAP位姿而掩盖了显著代价——仅用训练图像估计位姿时，性能损失随视角数增加而扩大，最高达3.07 dB。

    

    少视角新视角合成几乎总是使用由COLMAP从场景所有图像（包括留出的测试视图）估计的相机位姿来进行评估。我们对这一协议所掩盖的问题进行了受控研究。在LLFF、Mip-NeRF 360和DTU数据集上进行的4,244次运行中，我们用仅从训练图像估计的位姿替换这些位姿，同时匹配初始点云和测试时的位姿优化，使唯一的差异在于位姿。使用前馈估计器（VGGT、Depth Anything 3、MASt3R）时，诚实位姿的代价随视角数量增加而增长，尽管其误差本身并不增长：从3视角时的零代价，到LLFF 9视角时的0.93 dB、DTU 9视角时的1.84 dB、Mip-NeRF 360 48视角时的3.07 dB；DTU倒角距离则从0.25 mm增至0.50 mm。仅用训练图像运行COLMAP时，在其能成功注册所有视图的情况下最多损失0.6 dB，但在Mip-NeRF 360上，7个场景中仅有1或2个场景能成功注册。常规协议掩盖了大部分代价……（摘要原文在此处截断）

    arXiv:2612.47553v1 Announce Type: cross  Abstract: Few view novel view synthesis is almost always evaluated with camera poses that COLMAP estimates from all images of a scene, including the held out test views. We present a controlled study of what this protocol hides. In 4,244 runs on LLFF, Mip-NeRF 360 and DTU, we replace these poses with poses estimated from the training images alone, matching the initial point cloud and test time pose refinement so that only the poses differ. With feedforward estimators (VGGT, Depth Anything 3, MASt3R), the cost of honest poses grows with the number of views although their error does not: from nothing at 3 views to 0.93 dB at 9 LLFF views, 1.84 dB at 9 DTU views and 3.07 dB at 48 Mip-NeRF 360 views, and from 0.25 to 0.50 mm in DTU Chamfer distance. COLMAP on the training images alone costs at most 0.6 dB where it registers every view, but on Mip-NeRF 360 it does so in only 1 or 2 of 7 scenes. The usual protocol hides most of the cost: without test 
    
[^191]: 面向基础模型全尺度分析的贝叶斯优化

    Bayesian Optimization for Full Scaling Analysis of Foundation Models

    [https://arxiv.org/abs/2612.47552](https://arxiv.org/abs/2612.47552)

    本文提出ScAn-BO——一种用于基础模型全尺度分析的贝叶斯优化算法，通过尺度参数与超参数的联合概率模型、损失随计算量变化的先验以及面向目标尺度最优解的信息量采集函数，实现了从小规模训练运行向目标规模完整超参数配置的可靠外推。

    

    基础模型的大规模训练成本过高，无法直接进行调优，因此如何扩展规模以及如何设置每一个超参数，都必须从小规模运行中外推得到。缩放定律及其衍生的配置方法仅涵盖了其中的一部分：即损失值，以及计算量在模型规模与数据规模之间的分配。而外推完整的配置——我们称之为“全尺度分析”——却鲜有人关注，并且据我们所知，目前唯一针对该任务的现有算法并不能稳定地优于随机搜索。在本工作中，我们提出了ScAn-BO，一种用于全尺度分析的贝叶斯优化（BO）算法，它结合了尺度参数与超参数的联合概率模型、关于损失及最优解如何随计算量变化的先验，以及一个能够选择对目标尺度下最优解信息量最大的训练运行的采集函数。此外，为了在语言和视觉之外进行评估……（原文摘要在此处截断）

    arXiv:2612.47552v1 Announce Type: cross  Abstract: Large training runs of foundation models are too expensive to tune directly, so how to scale and how to set every hyperparameter has to be extrapolated from smaller runs. Scaling laws and the prescriptions derived from them only cover a part of this: the loss, and the split of compute between model size and data size. Extrapolating the complete configuration, which we refer to as full scaling analysis, has received little attention, and, to the best of our knowledge, the only existing algorithm for it does not consistently outperform random search. In this work, we introduce ScAn-BO, a Bayesian optimization (BO) algorithm for full scaling analysis that combines a joint probabilistic model of scale parameters and hyperparameters, a prior on how the loss and the optimum change with compute, and an acquisition function that selects the runs most informative about the optimum at the target scale. Further, to evaluate beyond language and vi
    
[^192]: 神经转移拼接：无需深度价值函数的离线强化学习

    Neural Transition Stitching: Offline RL without Deep Value Functions

    [https://arxiv.org/abs/2612.47550](https://arxiv.org/abs/2612.47550)

    本文提出神经转移拼接（NTS）方法，通过从策略权重中学习应一起指定的观测坐标分组（槽），并在有限图中拼接不同轨迹的转移，实现了无需深度价值函数的离线强化学习。

    

    离线智能体可能已经见过达到目标所需的每一步，却从未按顺序见过这些步骤。目标条件策略可以通过依次达成一个个子目标，将这些步骤拼接起来。子目标通常是一个完整的观测，即使其中只有部分内容对下一步重要。以移动立方体的机器人为例，一个同时固定夹爪位置的子目标可能会迫使机器人复现演示中偶然出现的细节。我们提出了神经转移拼接（NTS），一种学习哪些观测坐标应在子目标中一起指定的方法。我们将每个这样的组称为一个“槽”（slot）。我们训练一个策略根据当前观测和子目标来预测动作，然后从其权重中读取各个槽。该策略可以看到完整的观测，包括我们在子目标中省略的坐标。随后我们冻结该策略，将槽离散化，并在一个有限图中连接来自不同轨迹的转移。我们求解……

    arXiv:2612.47550v1 Announce Type: new  Abstract: An offline agent may have seen every step needed to reach a goal without ever seeing those steps in sequence. A goal-conditioned policy can stitch these steps together by reaching one subgoal after another. A subgoal is often a complete observation, even when only part of it matters for the next step. For a robot moving a cube, a subgoal that also fixes the gripper's position may force the robot to reproduce an incidental detail of the demonstration. We introduce Neural Transition Stitching (NTS), a method for learning which observation coordinates to specify together in a subgoal. We call each such group a slot. We train a policy to predict actions from the current observation and a subgoal, then read the slots from its weights. The policy sees the full observation, including coordinates we omit from the subgoal. We then freeze the policy, discretize the slots and join transitions from different trajectories in a finite graph. We solve 
    
[^193]: 神经海洋模拟器的误差在哪里？一种按深度分辨的误差分解分析

    Where Does Neural Ocean Emulator Error Live? A Depth-Resolved Decomposition

    [https://arxiv.org/abs/2612.47530](https://arxiv.org/abs/2612.47530)

    该研究首次按深度对海洋神经模拟器（Samudra）多年滚动预测的误差进行Murphy分解，揭示温跃层以下的误差主要源于相关性丧失而非方差坍缩或偏差，相关项在中层深度占总MSE的81%–100%。

    

    神经海洋模拟器能够以数值模型成本的一小部分为气候研究生成大规模集合样本，但其技巧在多年滚动预测中会随深度增加而退化。此前针对Samudra模拟器的工作识别出了两种失效模式——方差坍缩与印记伪影，但并未量化二者对总误差的相对贡献。我们将Murphy (1988)分解——该方法将均方误差（MSE）精确地分解为偏差、振幅与相关三项——应用于Samudra 1（两种输入配置、每种五个随机种子）和Samudra 2（一个检查点）在19个深度层上的8.2年滚动预测。我们在评估时去除了每个场自身的气候态，从而使振幅项能够单独刻画时间方差。结果显示，在温跃层以下，与参考数据的相关系数降至ρ ∈ [-0.01, 0.37]，并且在375米、1050米和3100米深度，相关项占MSE的81%至100%（在6000米深度，热力场为55%和68%……）。[原文摘要在此处截断]

    arXiv:2612.47530v1 Announce Type: new  Abstract: Neural ocean emulators can generate large ensembles for climate studies at a fraction of the cost of numerical models, but their skill degrades with depth over multi-year rollouts. Prior work on the Samudra emulators identifies two failure modes, variance collapse and imprinting artifacts, without quantifying their relative contribution to total error. We apply the Murphy (1988) decomposition, which partitions MSE exactly into bias, amplitude, and correlation terms, to 8.2-year rollouts of Samudra 1 (two input configurations, five seeds each) and Samudra 2 (one checkpoint) at each of 19 depth levels. We evaluate temporal anomalies with each field's own climatology removed so that the amplitude term isolates temporal variance. Below the thermocline, correlation with the reference drops to $\rho \in [-0.01, 0.37]$ and the correlation term accounts for 81 to 100 percent of MSE at 375, 1050, and 3100 m (55 and 68 percent at 6000 m for thermo
    
[^194]: TraceVista：通过分层认知压缩理解智能体轨迹

    TraceVista: Understanding Agent Trajectories through Hierarchical Cognitive Compression

    [https://arxiv.org/abs/2612.47526](https://arxiv.org/abs/2612.47526)

    该论文提出分层认知压缩方法并构建交互式可视化系统TraceVista，将智能体冗长的执行日志转化为可逐步展开、关联原始证据的分层概念摘要，帮助人类高效理解、审查和指导语言智能体的决策过程。

    

    随着语言智能体承担日益复杂的任务，人类的工作重心从执行转向理解、审查和指导智能体如何完成这些任务。然而，由推理、工具调用和输出构成的线性日志难以重构智能体是如何做出决策的。在交付压力下，理解上的差距会不断累积形成“认知债务”。为此，我们提出了分层认知压缩这一方法，它在保留对原始证据的访问的同时，减少在特定检查层级上呈现的信息量。该方法将冗长的执行记录组织成相互关联的概念表示，用户可以逐步展开查看。我们在TraceVista中实现了这一方法，这是一个支持分层探索和基于证据对话的交互式可视化系统。它将异构日志组织成相互关联的分层摘要，并与原始记录相链接。（原文摘要在此处被截断）

    arXiv:2612.47526v1 Announce Type: new  Abstract: As language agents take on increasingly complex tasks, human work shifts from execution to understanding, reviewing, and guiding how agents carry them out. Yet linear logs of reasoning, tool calls, and outputs make it difficult to reconstruct how agents reached their decisions. Under delivery pressure, gaps in understanding can accumulate as cognitive debt. We therefore introduce hierarchical cognitive compression, a method that reduces the amount of information presented at a given level of inspection while preserving access to the original evidence. The method organizes lengthy execution records into interconnected conceptual representations that users can progressively expand. We implement this method in TraceVista, an interactive visualization system that supports hierarchical exploration and evidence-grounded dialogue. It organizes heterogeneous logs into interconnected hierarchical summaries linked to the original records. Users ca
    
[^195]: Foresighter：超越下一个Token的思考

    Foresighter: Thinking Beyond the Next Token

    [https://arxiv.org/abs/2612.47510](https://arxiv.org/abs/2612.47510)

    Foresighter通过让模型在第二次遍历中以“下一个token的软草稿”为条件进行前瞻预测，在不增加参数、不产生额外KV历史的情况下提升测试时计算能力，在22个任务上平均准确率提高0.97个百分点。

    

    复用语言模型的各层使我们能够在不增加参数数量的情况下扩展测试时计算。循环Transformer通常将这部分额外计算用于反复推敲当前位置，并且往往为每次遍历保留一份独立的键值（KV）历史。我们探讨一个问题：向前多看一个token是否能帮助模型在合理的下一个token候选中做出更好的选择。我们提出Foresighter，它会形成下一个token的“软草稿”，并以该草稿为条件，在同一骨干网络上进行第二次遍历，训练其预测后续内容——这是自回归预训练的自然扩展。精炼器两次使用这一前瞻预测：首先用于选择下一个token，然后用于预测所选token之后的内容。前瞻遍历复用前缀KV并丢弃其临时KV，从而避免了维护第二份骨干网络KV历史。通过对Qwen3.5-2B进行全参数监督微调（SFT），Foresighter在22个任务上的平均准确率相比基线提升了0.97个百分点……

    arXiv:2612.47510v1 Announce Type: new  Abstract: Reusing a language model's layers lets us scale test-time compute without increasing its parameter count. Looped Transformers spend this extra computation revisiting the current position, often retaining a separate key-value (KV) history for each pass. We ask whether looking one token further ahead can help the model choose among plausible next tokens. We introduce Foresighter, which forms a soft draft of the next token. We condition a second pass through the same backbone on this draft and train it to predict what follows, a natural extension of autoregressive pretraining. The refiner uses this forecast twice, first to choose the next token and then to predict what follows the chosen token. The foresight pass reuses the prefix KV and discards its temporary KV, avoiding a second backbone history. With full-parameter supervised fine-tuning (SFT) of Qwen3.5-2B, Foresighter improves mean accuracy on 22 tasks by 0.97 percentage points over s
    
[^196]: SAGA：对抗性验证下具有保证的自改进智能体

    SAGA: Self-Improving Agents with Guarantees under Adversarial Validation

    [https://arxiv.org/abs/2612.47508](https://arxiv.org/abs/2612.47508)

    提出了SAGA框架，通过对抗性验证、审计和回滚机制，使自改进智能体在对抗性验证环境下获得可证明的安全性保证。

    

    自改进智能体可以通过移除固定测试套件从未检验过的安全防护措施来降低其损失。我们研究了对抗性验证，即攻击者为每个提出的智能体搜索会使其失败的测试。如果某个智能体在每个测试上产生的违规都不超过受信任的初始智能体（即“创始者”），我们就称该智能体是安全的。我们提出了SAGA，这是一个带有对抗性验证、审计和回滚机制的自改进循环，并具有可证明的保证。SAGA针对存储的历史失败案例以及新的攻击来检查每个改进提案。它还会审计已部署的智能体，并在检测到失败时回滚到较早的智能体版本。当攻击者完美时，每个部署的智能体都是安全的。在测试存储充足的情况下，最优提案者可以达到经认证的最优解，而局部提案者可以达到经认证的局部最优解。如果攻击者每次调用以至少 q > 0 的概率检测出不安全智能体，我们对以……结束的期望轮数给出了上界（摘要在此处截断）。

    arXiv:2612.47508v1 Announce Type: cross  Abstract: Self-improving agents can reduce their loss by removing safeguards that a fixed test suite never exercises. We study adversarial validation, in which an attacker searches for a failing test for each proposed agent. We call an agent safe if, on every test, it incurs no more violations than the trusted initial agent, or founder. We present SAGA, a self-improvement loop with adversarial validation, audit and rollback, with provable guarantees. SAGA checks each improving proposal against stored failures and a fresh attack. It also audits the deployed agent and rolls back to an earlier agent when it detects a failure. With a perfect attacker, every deployed agent is safe. With sufficient test storage, an optimal proposer reaches a certified optimum, and a local proposer reaches a certified local optimum. If each call to the attacker detects an unsafe agent with probability at least q > 0, we bound the expected number of rounds that end with
    
[^197]: 基于流匹配的视觉-语言-动作策略中局部视觉扰动的鲁棒性边界

    Robustness Margins for Local Visual Perturbations in Vision-Language-Action Policies with Flow Matching

    [https://arxiv.org/abs/2612.47505](https://arxiv.org/abs/2612.47505)

    该论文通过雅可比矩阵刻画流匹配VLA策略对视觉条件扰动的敏感度，推导出小扰动下动作分布偏移的概率化局部上界，从而在无需假设下游任务的情况下量化局部视觉扰动对策略行为的影响。

    

    视觉-语言-动作（VLA）策略在光照变化等视觉干扰下往往仍能保持有效，但目前尚不清楚为什么其行为对某些扰动不敏感，而对另一些扰动却高度敏感。作为理解这种鲁棒性的第一步，我们研究了一个更局部的问题：给定一个固定的观测及其视觉条件的一个扰动，所执行的动作块分布能改变多少？我们将该问题以概率化的方式形式化，并推导出小扰动下动作分布偏移的局部上界。该上界取决于输入扰动的大小和方向，以及策略的流对其条件变量的敏感度——后者通过雅可比矩阵来刻画。这提供了一种将观测空间中的扰动与采样动作分布的变化联系起来的方法，而无需对下游任务做出任何假设。

    arXiv:2612.47505v1 Announce Type: cross  Abstract: Vision-language-action (VLA) policies often remain effective under visual disturbances such as changes in lighting, but it is not well understood why their behavior is insensitive to some perturbations and highly sensitive to others. As a first step toward understanding this robustness, we study a more local question: given a fixed observation and a perturbation to its visual conditioning, how much can the distribution of executed action chunks change? We formulate this question probabilistically and derive a local bound on the shift of the action distribution under small perturbations. The bound depends on the magnitude and direction of the input perturbation together with the sensitivity of the policy's flow to its conditioning variable, characterized through the Jacobian. This provides a way to relate perturbations in observation space to changes in the distribution of sampled actions without making assumptions about downstream task
    
[^198]: 先搜索，后竞赛：评估噪声下超参数调优的仿真优化方法

    Search, Then Race: A Simulation-Optimization Approach to Hyperparameter Tuning under Evaluation Noise

    [https://arxiv.org/abs/2612.47502](https://arxiv.org/abs/2612.47502)

    提出SimOpt-HPO，先用TPE混合均匀采样搜索超参数，再在新鲜数据划分上对最佳配置进行“竞赛”以应对验证分数噪声，并在有限空间上获得一致性保证。

    

    指导超参数优化（HPO）的验证分数是带噪声的：它会随数据划分和训练随机种子而变化，因此单一最佳分数对应的配置往往只是运气好的那一个。本文将HPO视为仿真优化问题，提出了SimOpt-HPO这一“先搜索、后竞赛”的流程。SimOpt-HPO将80%的预算用于以树结构Parzen估计器（TPE）进行搜索，并混合偶尔的均匀随机采样，随后在新的数据划分上对三个最佳配置进行竞赛，最终返回具有最佳合并均值的那一个。均匀随机采样使得随着预算增长，返回的配置在有限空间上具有一致性保证。SimOpt-HPO在相同预算下与随机搜索、TPE、SMAC3和BOHB进行比较，测试套件包含23个留出数据集（12个来自OpenML-CC18，8个来自OpenML-CTR23，3个多标签数据集），其中支持向量机采用嵌套交叉验证，多层感知机采用重复留出法。在46个数据集上……

    arXiv:2612.47502v1 Announce Type: cross  Abstract: The validation score that guides hyperparameter optimization (HPO) is noisy: it changes with the data split and the training seed, so the configuration with the best single score is often a lucky one. This paper treats HPO as simulation optimization and proposes SimOpt-HPO, a search-then-race procedure. SimOpt-HPO spends 80\% of the budget searching with the Tree-structured Parzen Estimator (TPE), mixed with occasional uniform draws, then races the three best configurations on fresh data splits and returns the one with the best pooled mean. The uniform draws make the returned configuration consistent on finite spaces as the budget grows. SimOpt-HPO is compared with random search, TPE, SMAC3 and BOHB at matched budgets on a held-out suite of 23 datasets (12 from OpenML-CC18, 8 from OpenML-CTR23, 3 multilabel), with support vector machines under nested cross-validation and multilayer perceptrons under repeated holdout. Over the 46 datase
    
[^199]: 基于Transformer加速的光滑粒子流体动力学摩擦挤压模拟方法

    Transformer Accelerated Smoothed Particle Hydrodynamics for Friction Extrusion

    [https://arxiv.org/abs/2612.47489](https://arxiv.org/abs/2612.47489)

    本研究开发了一种结合卷积自编码器与Transformer解码器的潜空间代理模型，大幅加速14YWT氧化物弥散强化钢摩擦挤压的SPH模拟，从而实现工艺参数的系统性探索与优化。

    

    光滑粒子流体动力学（SPH）是一种无网格拉格朗日方法，非常适合模拟摩擦挤压（FE）这一涉及大塑性变形、复杂材料流动和强热力学物理过程的固态加工工艺。然而，高保真度的SPH模拟需要大量粒子数和数小时的计算时间，限制了系统性探索工艺参数以进行优化的能力。在这项工作中，针对14YWT氧化物弥散强化钢的摩擦挤压，在十二种进给速度和刀具转速组合下进行了SPH模拟，并将拉格朗日粒子数据插值到固定欧拉网格上。研究开发了一种结合卷积自编码器（CAE）与Transformer解码器的潜空间代理模型：CAE将每个状态压缩为紧凑的潜空间表示，而以进给速度和刀具转速为条件的Transformer则在时间上推进该表示。（注：原文摘要在此处不完整，"Initialized wi..."后内容缺失）

    arXiv:2612.47489v1 Announce Type: new  Abstract: Smoothed particle hydrodynamics (SPH) is a meshfree Lagrangian method well-suited for simulating friction extrusion (FE), a solid-state process involving large plastic deformation, complex material flow, and strong thermomechanical physics. However, high-fidelity SPH simulations require large particle counts and many hours of computation, limiting systematic exploration of processing parameters for optimization. In this work, SPH simulations of FE of 14YWT oxide-dispersion-strengthened steel were performed for twelve combinations of feed rate and tool rotational speed. Lagrangian particle data were interpolated onto a fixed Eulerian grid. A latent-space surrogate combining a convolutional autoencoder (CAE) and a transformer decoder was developed. The CAE compressed each state into a compact latent representation, while the transformer, conditioned on feed rate and tool rotational speed, advanced the representation in time. Initialized wi
    
[^200]: 同一个智能体，同一个任务，不同的结果：测试框架能从编码智能体的逐次运行差异中恢复什么？

    Same Agent, Same Task, Different Outcome: What Can a Harness Recover from Coding-Agent Run-to-Run Variance?

    [https://arxiv.org/abs/2612.47484](https://arxiv.org/abs/2612.47484)

    该论文首次系统审计了编码智能体在同一任务上逐次运行的差异，发现28-36%的智能体-任务对结果不稳定，并证明在同等预算下让运行自然完成优于任何基于调度的重启策略，只有超时等可见失败才值得重试。

    

    同一个编码智能体在同一任务上运行五次，往往某些运行成功而另一些失败。在每个智能体和任务组合运行五次的公开排行榜数据上（两个包含48个配置的SWE-rebench数据集，以及包含67个配置的Terminal-Bench 2.0排行榜），我们在保持智能体模型固定的前提下，审计哪些简单的测试框架策略能够恢复这种运行间差异，并将每项发现与零模型或噪声基线进行对比。研究发现：28-36%的（智能体，任务）对是不稳定的，pass@5比pass@1高出13到18个百分点；在大约100个任务上，要以3分的差距区分两个测试框架变体，每个都需要12到15次运行。在任何数据集上，没有任何基于调度的重启策略能在同等预算下胜过让运行自然完成：一个正在进行的尝试比重新开始一次是更好的选择，即使在慢速运行更容易失败的情况下也是如此；只有超时等可见的失败才值得重试。失败的运行比成功的兄弟运行更容易遗漏或添加编辑区域，频率高出10到12个百分点。从五次运行中选择一次……（摘要截断）

    arXiv:2612.47484v1 Announce Type: cross  Abstract: The same coding agent, run five times on the same task, often succeeds in some runs and fails in others. On public leaderboard data with five runs per agent and task (two SWE-rebench sets with 48 configurations and the Terminal-Bench 2.0 leaderboard with 67), we audit which simple harness policies recover that variance with the agent's model held fixed, comparing each finding with a null model or noise baseline. 28-36% of (agent, task) pairs are flaky, pass@5 exceeds pass@1 by 13 to 18 points, and on about 100 tasks, telling two harness variants apart by 3 points takes 12 to 15 runs each. No schedule-based restart beats letting runs finish at equal budget on any dataset: a running attempt is a better bet than a fresh one, even where slow runs fail more often; only visible failures such as timeouts are worth retrying. Failed runs miss or add edit regions 10 to 12 points more often than successful siblings do. Choosing one of five runs w
    
[^201]: 传播直到成功：基于形状空间中水平随机游走的精细形状配准

    Propagate Till You Make It: Fine Shape Registration via Horizontal Random Walks in Shape Space

    [https://arxiv.org/abs/2612.47479](https://arxiv.org/abs/2612.47479)

    该论文提出IRSR框架，借助水平扩散映射的联合谱表示和迭代投影与加权拉回过程，将形状配准问题从单个形状提升到整个形状空间的几何层面，从而在形状集合间实现更一致、更精细的对应关系。

    

    给定一组共享相似特征但存在细微几何变化的形状集合，在整个集合上建立一致的对应关系是具有挑战性的。现有的配准方法通常依赖于成对对齐，将形状独立处理，忽略了集合内部的内在关系。此外，通过将对应关系限制在已有的采样点上，这些方法可能会错过位于采样点之间的更精确的对应关系。在本文中，我们提出了基于水平随机游走的迭代重加权形状配准（IRSR），这是一个将配准问题从单个形状转移到整个形状空间几何层面的框架。基于水平扩散映射（HDM），IRSR利用联合谱表示来同时捕捉形状内部的几何结构和跨形状之间的关系。通过迭代投影和加权拉回过程，该方法生成新的……（摘要不完整）

    arXiv:2612.47479v1 Announce Type: cross  Abstract: Given a collection of shapes that share similar features but with subtle geometric variations, establishing consistent correspondence across the collection is challenging. Existing registration methods typically rely on pairwise alignment, treating shapes independently, overlooking the intrinsic relationships within the collection. Moreover, by restricting correspondences to existing sampled points, they may miss more accurate correspondences lying between sample. In this paper, we introduce Iteratively Reweighted Shape Registration via Horizontal Random Walks (IRSR), a framework that shifts the registration problem from individual shapes to the geometry of the shape space as a whole. Building on Horizontal Diffusion Maps (HDM), IRSR exploits a joint spectral representation that captures both within-shape geometry and cross-shape relationships. Through an iterative projection and weighted pull-back procedure, the method generates new s
    
[^202]: 别忘了在何处去掩码：基于纠正性选择器模仿的扩散语言模型持续学习

    Don't Forget Where to Unmask: Continual Learning for Diffusion Language Models via Corrective Selector Imitation

    [https://arxiv.org/abs/2612.47477](https://arxiv.org/abs/2612.47477)

    该论文首次系统研究掩码扩散语言模型的持续学习问题，从理论上指出标准去噪目标与经验回放无法保证位置选择行为的保持，并提出通过纠正性选择器模仿来保留解码位置选择，从而有效缓解持续学习中的灾难性遗忘。

    

    持续学习旨在使模型在获取新能力的同时保留已学到的旧能力。尽管持续学习在自回归语言模型上已得到广泛研究，但在掩码扩散语言模型上的研究仍相对不足。与自回归解码不同，掩码扩散解码同时涉及词元预测和位置选择，然而广泛使用的掩码去噪训练目标并未对后者进行显式监督。我们从理论上证明，基于该目标的标准经验回放无法保证解码行为得到保持，因为仅位置选择的变化就可能导致不同的响应。这一结果促使我们研究保持位置选择是否能够补充现有缓解遗忘的方法。我们的实证分析表明，持续学习过程中损失的性能中有相当大一部分可以通过（此处摘要被截断）恢复。

    arXiv:2612.47477v1 Announce Type: cross  Abstract: Continual learning aims to enable models to acquire new capabilities while retaining previously learned ones. Although continual learning has been extensively studied for autoregressive language models, it remains relatively underexplored for masked diffusion language models. Unlike autoregressive decoding, masked diffusion decoding involves both token prediction and position selection, yet the widely used masked denoising objective does not explicitly supervise the latter. We show theoretically that standard experience replay based on this objective cannot guarantee preservation of decoding behavior, as changes in position selection alone can lead to different responses. This result motivates us to investigate whether preserving position selection can complement existing approaches to mitigating forgetting. Our empirical analysis reveals that a substantial fraction of the performance lost during continual learning can be recovered by 
    
[^203]: 用户消息微调：通过在用户消息上训练向大语言模型植入信念、偏好与倾向

    User Message Fine-tuning: Implanting Beliefs, Preferences, and Propensities in LLMs by Training on User Messages

    [https://arxiv.org/abs/2612.47464](https://arxiv.org/abs/2612.47464)

    用户消息微调（UMF）通过在合成用户消息上训练模型，能够向模型植入虚假信念和关于用户的认知，并借助用户赞同或反对的反馈使模型的回答偏好发生偏移，其植入信念的效果与合成文档微调相当。

    

    用户回合（用户消息）是塑造大语言模型特性的一个重要但研究不足的抓手。我们提出了用户消息微调（UMF），这是一类在合成用户消息上对模型进行训练的微调方法。在 Qwen3.6-35B-A3B 和 Qwen3-8B 上的多项实验中，我们发现 UMF 可以产生若干有用的效果。（1）我们在一个引用了虚假事实的用户消息语料库上微调模型，发现这会使模型相信该虚假事实，其信念强度与合成文档微调（SDF）相当。（2）我们在一个引用了关于用户的虚构事实的用户消息语料库上微调模型，发现这会使模型在遇到新用户、甚至处于全新上下文时，依然相信该虚构事实。（3）我们在用户回复上微调模型——当模型在二元偏好问题中选择了某一方时用户表示赞同、选择了另一方时表示反对——发现这会使模型的回答倾向发生偏移……

    arXiv:2612.47464v1 Announce Type: new  Abstract: The user turn is an important but understudied lever for shaping the traits of an LLM. We introduce User Message Fine-tuning (UMF), a family of fine-tuning methods that train a model on synthetic user messages. Across experiments on Qwen3.6-35B-A3B and Qwen3-8B, we find that UMF can have several useful effects. (1) We fine-tune a model on a corpus of user messages that reference a false fact, and find that this causes the model to believe in the false fact, with belief strength similar to synthetic document fine-tuning (SDF). (2) We fine-tune a model on a corpus of user messages that reference a made-up fact about the user, and find that this causes the model to believe in the made-up fact for new users, even in fresh contexts. (3) We fine-tune a model on user replies that approve of its answers to a binary preference question when it picks one side and disapprove when it picks the other, and find that this causes the model to shift its 
    
[^204]: 所见即所修：测量概念漂移适应的盲点

    What You See Is What You Fix: Measuring the Blind Spots of Concept Drift Adaptation

    [https://arxiv.org/abs/2612.47456](https://arxiv.org/abs/2612.47456)

    该论文通过设计度量指标并进行测量研究发现，现有概念漂移适应技术所依赖的两个假设——检测器对漏报的恶意软件不确定、漏报样本相对训练数据更新颖——并不总是成立，从而解释了为什么更新后的检测器仍会漏掉恶意软件。

    

    基于机器学习的恶意软件检测器随着恶意软件和良性软件的不断演变，其性能会随时间推移而下降，这一现象被称为概念漂移。尽管十年来大量研究已产生了众多通过新样本更新检测器以保持其可靠性的适应技术，但在更新之后仍会漏掉一些恶意软件。本文研究了其背后的原因。我们首先指出，这些技术尽管各不相同，但都依赖两个假设：一是检测器对其假阴性（即漏掉的恶意软件）是不确定的，二是这些假阴性样本相对于其训练数据是新颖的。为了评估这些假设在多大程度上成立，我们为每个假设分别设计了度量指标，并在先前研究中广泛使用的四个恶意软件数据集上开展了测量研究。我们发现这两个假设并非总是成立：检测器对其某些假阴性样本是确信的，而且许多假阴性样本并不比其他新流入的样本更新颖。我们进一步……

    arXiv:2612.47456v1 Announce Type: cross  Abstract: Machine learning-based malware detectors degrade in performance over time as malware and benign software evolve, a phenomenon known as concept drift. While a decade of research has produced numerous adaptation techniques to keep a detector reliable by updating it with new samples, some malware is still missed after the update. In this paper, we study why. We first show that these techniques, despite their differences, rely on two assumptions: that a detector is uncertain about its false negatives (the malware it misses) and that these false negatives are novel compared to its training data. To evaluate how well these assumptions hold, we design two metrics, one for each assumption, and conduct a measurement study on four malware datasets widely used in prior work. We find that neither assumption always holds: a detector is confident about some of its false negatives, and many are no more novel than the other incoming samples. We furthe
    
[^205]: 基于单个IMU的软机器人零样本穿刺检测

    Zero-shot Puncture Detection for Soft Robots with a Single IMU

    [https://arxiv.org/abs/2612.47452](https://arxiv.org/abs/2612.47452)

    该论文提出利用单个表面安装的6轴IMU和18个无量纲、领域不变的脉冲响应比值，实现了软机器人气动腔室穿刺位置的高精度零样本检测。

    

    软机器人有望实现安全且柔顺的交互。从手术机器人到搜索救援等应用中，这些机器常常与粗糙的环境发生接触。软硅胶气动执行器特别适合为这些系统提供动力，能够实现平滑、灵活且自适应的运动。尽管它们天然具有适应性，但仍然容易受到穿刺损伤，穿刺会改变其形态并干扰控制，限制了它们在真实环境中的应用。为解决这一问题，必须识别出被穿刺的腔室，以便采取恢复措施。我们证明了一个表面安装的6轴IMU能够高精度地识别被穿刺腔室的位置。此外，已部署的机器人不会提供带标签的故障数据，因此穿刺检测必须是零样本的。我们开发了18个无量纲且领域不变的脉冲响应比值，以展示零样本穿刺检测能力。

    arXiv:2612.47452v1 Announce Type: cross  Abstract: Soft robots promise safe and compliant interaction. With applications ranging from surgical robotics to search and rescue, these machines often encounter rough interaction with their environment. Soft silicone pneumatic actuators are particularly well suited for powering these systems, providing smooth, flexible, and adaptive movement. While they are inherently adaptable, they remain vulnerable to punctures, which can alter their morphology and disrupt control, limiting their use in real-world environments. To address this, one must identify the punctured chamber so recovery measures can be performed. We demonstrate that one surface-mounted 6-axis IMU can identify the location of a punctured chamber with high accuracy. Furthermore, a deployed robot supplies no labeled faults, so puncture detection must be zero-shot. We develop 18 dimensionless and domain invariant pulse response ratios to demonstrate zero-shot puncture detection abilit
    
[^206]: 无需轨道的自洽电子密度、能量与力的神经势泛函理论

    Neural potential functional theory for self-consistent electron densities, energies, and forces without orbitals

    [https://arxiv.org/abs/2612.47446](https://arxiv.org/abs/2612.47446)

    提出NeuralPFT——一种无轨道的神经势泛函理论，利用等变变换器学习KS本征值之和作为自旋势的泛函，以次二次方复杂度实现自洽电子密度、能量与力的计算，收敛速度快且精度显著优于现有学习型无轨道方法。

    

    我们提出了神经势泛函理论，这是一种用于自旋极化电子结构的无轨道框架，具有低于二次方的计算标度。一个等变变换器学习将占据态Kohn-Sham（KS）本征值之和表示为KS自旋势的标量泛函，其泛函导数给出每个自洽场（SCF）步骤的自旋密度。在该求和基础上加入Hartree和交换关联修正，可得到一个在自洽时驻定的变分总能量泛函，从而无需计算密度响应即可评估力和偶极矩。在闭壳层有机分子上，NeuralPFT始终能在大约十次SCF迭代内收敛，与在相同训练集规模下仍变分不稳定的学习型无轨道密度泛函相比，实现了显著更低的能量和密度误差。在闭壳层和开壳层有机分子上，Neura...

    arXiv:2612.47446v1 Announce Type: cross  Abstract: We introduce neural potential functional theory (NeuralPFT), an orbital-free framework for spin-polarized electronic structure at sub-quadratic scaling. An equivariant transformer learns the sum of occupied Kohn-Sham (KS) eigenvalues as a scalar functional of the KS spin potentials, and its functional derivative gives the spin density at each self-consistent field (SCF) step. Adding Hartree and exchange-correlation corrections to this sum gives a variational total-energy functional that is stationary at self-consistency, allowing evaluation of forces and dipole moments without computing the density response. On closed-shell organic molecules, NeuralPFT consistently converges within approximately ten SCF iterations, achieving substantially lower energy and density errors than a learned orbital-free density functional which remains variationally unstable at the same training set size. Across closed and open-shell organic molecules, Neura
    
[^207]: 成功的世界模型轨迹能在动作回放中“存活”吗？——LIBERO中视觉-语言-动作策略的配对分析

    Do Successful World Model Rollouts Survive Action Replay? A Paired Analysis of Vision-Language-Action Policies in LIBERO

    [https://arxiv.org/abs/2612.47436](https://arxiv.org/abs/2612.47436)

    通过对4,500条动作序列的配对分析发现，被视觉奖励模型判定成功的世界模型轨迹中有27%在实际动作回放时失败，而同一策略在模拟器真实反馈下的成功率可达71.3%，且人类观察者也难以察觉这种差异，表明仅凭视觉判断的成功并不保证动作可执行。

    

    当世界模型描绘出成功的任务完成过程时，若从相同的初始状态回放其记录的动作，这些动作是否也会成功？我们评估了由视觉-语言-动作策略在WoVR视觉反馈下选择的4,500条动作序列，将每条序列在LIBERO中回放，并用模拟器反馈对同一策略进行独立评估。在被视觉奖励模型判定为成功的序列中，27.0%在回放时失败（95%场景自举置信区间为25.2%–28.8%）。而以这些回放失败序列的初始状态为起点，当允许策略响应模拟器观测时，其在71.3%的试验中取得成功。我们还在视觉上被接受的OpenSora生成轨迹中观察到回放失败现象。人类观察者常常对实际失败的序列预测为成功，即使随后他们能在配对视频中识别出差异。因此，我们进一步测试了同一任务的先前执行记录是否能在回放前提供额外证据。在LIBERO-Go……（原文摘要在此处截断）

    arXiv:2612.47436v1 Announce Type: cross  Abstract: When a world model depicts successful task completion, will the recorded actions succeed if replayed from the same initial state? We evaluate 4,500 action sequences selected by a vision-language-action policy under visual feedback from WoVR. We replay each sequence in LIBERO and independently evaluate the same policy with simulator feedback. Among sequences classified as successful by a visual reward model, 27.0% failed on replay (95% scene bootstrap CI, 25.2%-28.8%). From the starting states of these failed replays, the policy succeeded in 71.3% of trials when allowed to respond to simulator observations. We also observed replay failures among visually accepted OpenSora rollouts. Human observers often predicted success for sequences that failed, even when they could subsequently identify discrepancies in paired videos. We therefore tested whether prior executions of the same task provide additional evidence before replay. On LIBERO-Go
    
[^208]: 难度尚不充分：对比式错误审计究竟识别了什么

    Hardness Is Not Enough: What Contrastive Error Audits Identify

    [https://arxiv.org/abs/2612.47423](https://arxiv.org/abs/2612.47423)

    本文证明仅凭扰动的“难度”无法保证对比式错误审计对真实错误的排序质量，而扰动分布与真实错误分布之间的“逼真度”（如全变差距离）才是决定审计效果的关键因素。

    

    对比式错误审计器根据数据池中的项目与合成扰动的相似程度对其进行排序，通常更难、更逼真的扰动更受青睐。我们证明，任何基于总体测试难度计算的准则都无法证明这类审计器对真实错误排序的质量。在数据池、错误流行率、表示和真实错误过程保持固定的情况下，两个扰动可以共享完全相同的二元测试区域，从而拥有相同的最优ROC曲线、所有二元贝叶斯风险和所有f-散度，而它们的最优分数对真实错误的排序却是一个最优、另一个恰好完全相反。这一结论在任何具有非常数错误后验的无原子数据池上、在每个连续难度水平上都成立，并且在有限数据池上存在精确的判别准则。相比之下，逼真度是充分的：审计遗憾由扰动分布与真实错误分布之间的排序差异（至多为全变差距离）加上对比式AUC缺口所界定。

    arXiv:2612.47423v1 Announce Type: new  Abstract: Contrastive error auditors rank pool items by their resemblance to synthetic corruptions, and harder, more plausible corruptions are generally preferred. We prove that no criterion computed from population testing difficulty can certify how well such an auditor ranks real errors. With the pool, error prevalence, representation and real error process held fixed, two corruptions can share the complete binary testing region, and hence the optimal ROC curve, every binary Bayes risk and every $f$-divergence, while their optimal scores rank the real errors optimally and in exact reverse. This holds on every atomless pool with a nonconstant error posterior, at every continuous difficulty level, and an exact criterion decides it on finite pools. Fidelity, in contrast, is sufficient: audit regret is bounded by the ranking discrepancy, at most total variation, between the corruption and the error distribution plus the contrastive AUC shortfall. Re
    
[^209]: 深度线性网络中层不均衡所保证的性质

    What Layer Imbalances Guarantee in Deep Linear Networks

    [https://arxiv.org/abs/2612.47420](https://arxiv.org/abs/2612.47420)

    本文证明了深度线性网络中层不均衡给出的训练速度下界对任意深度均最优这一猜想，并在下界为零时刻画了网络必须响应的最小方向数及增益乘积的精确下界。

    

    深度线性网络是权重矩阵的乘积。在梯度流过程中，相邻层Gram矩阵之间的差永远不会改变，这些差被称为层不均衡，它们由初始化固定下来。Min、Vidal和Mallada利用层不均衡，在失衡至多改变一次符号的情况下给出了训练速度的下界，他们指出该下界对三层网络是最优的，并猜想对更深的网络同样成立。我们证明了这一猜想。我们还展示了当下界为零时层不均衡能保证什么：我们找到了网络必须响应的最小方向数，以及这些方向上增益乘积的精确下界。单个网络可以同时达到所有这些界。该结果允许任意层宽以及奇异层。固定预测器可以增加被保证的方向数，但只有当预测器满秩时才会提高标量下界。

    arXiv:2612.47420v1 Announce Type: new  Abstract: A deep linear network is a product of weight matrices. During gradient flow, the differences between the Gram matrices of neighboring layers never change. These differences are called layer imbalances, and they are fixed by the initialization. Min, Vidal and Mallada used them to give a lower bound on the training speed when the imbalances change sign at most once. They stated that this bound is optimal for three layers and conjectured the same for deeper networks. We prove the conjecture. We also show what the imbalances guarantee when the bound is zero. We find the smallest number of directions in which the network must respond, and sharp lower bounds on the products of the gains in these directions. A single network reaches all of these bounds at once. The result allows any layer widths and singular layers. Fixing the predictor can raise the number of guaranteed directions, but it raises the scalar bound only when the predictor has ful
    
[^210]: 基于汤普森采样的Beta-Bernoulli多臂赌博机的极限定律

    Limit laws for Beta-Bernoulli Multi-armed Bandits with Thompson Sampling

    [https://arxiv.org/abs/2612.47415](https://arxiv.org/abs/2612.47415)

    本文证明了在具有独立Beta先验的多臂Bernoulli赌博机中，汤普森采样的规范化条件错误概率依分布收敛当且仅当次优臂的对数跳跃分布为非格点分布，且不同次优臂在极限分布中的贡献相互独立。

    

    本文研究了在具有独立Beta先验和唯一最优臂的随机多臂Bernoulli赌博机中，汤普森采样条件错误概率的渐近行为，并证明了规范化条件错误概率依分布收敛当且仅当与每个次优臂相关联的对数跳跃分布是非格点的。在格点情形下，我们建立了依赖相位的极限分布。我们还证明了在每一个子序列极限分布中，不同次优臂的贡献是相互独立的。

    arXiv:2612.47415v1 Announce Type: cross  Abstract: In this paper we investigate the asymptotic behaviour of the conditional error probability of Thompson sampling in stochastic multi-armed Bernoulli bandits with independent beta priors and a unique optimal arm and establish that the normalized conditional error probability converges in distribution if and only if the logarithmic jump distribution associated with each suboptimal arm is non-arithmetic. In the arithmetic case, we establish phase-dependent limiting distributions. We also show that the contributions of distinct suboptimal arms are independent in every subsequential limiting distribution.
    
[^211]: DECOY：用于鲁棒视觉语言评判奖励的诱饵图像对

    DECOY: Decoy Image Pairs for Robust Vision-Language Judge Rewards

    [https://arxiv.org/abs/2612.47409](https://arxiv.org/abs/2612.47409)

    DECOY通过让评判器将答案同时与真实图像和一个被修改为不同正确答案的诱饵图像对比评分，使忽略图像的文本影响相互抵消，从而无需读取标准答案即可获得更鲁棒的视觉语言评判奖励。

    

    视觉语言模型在训练和选择时依靠一个评判器来对每个答案相对于图像进行打分。与图像无关的文本（如前言或虚假推理）可能会提高评分。当前的修复方法要么改变提示词，要么让评判器看到标准答案，但仍然只是将一个答案相对于一张图像进行评分。我们提出了DECOY，它将一个答案同时相对于真实图像和一个诱饵图像进行评分，诱饵图像是经过编辑的副本，其中包含不同的正确答案。评判器从不读取标准答案，标准答案仅用于构建诱饵。忽略图像的文本对真实图像和诱饵图像同样适用，因此其影响相互抵消。我们证明，当文本对两张图像产生相同偏移时，对于对数几率读出方式这一抵消是精确的。在使用冻结的7B评判器对重新绘制的图表进行的实验中，DECOY比四种单图像评判奖励更频繁地将正确答案排在错误答案之上，即使只计算最终答案也是如此（0.82或以上，而对比方法至多0.78）。在best of 32设置中，其采用对数几率读出方式的表现与读取标准答案的评判器相比没有明显差异。

    arXiv:2612.47409v1 Announce Type: cross  Abstract: Vision-language models are trained and selected with a judge that scores each answer against the image. Text unrelated to the image, such as a preamble or fake reasoning, can raise it. Current fixes change the prompt or show the judge the gold answer, but still score one answer against one image. We introduce DECOY, which scores an answer against the real image and a decoy, an edited copy with a different correct answer. The judge never reads the gold answer, which only builds the decoy. Text that ignores the image fits both equally and cancels. We prove this is exact for a log-odds read-out when the text shifts both images equally. On redrawn charts with a frozen 7B judge, DECOY ranks correct above wrong answers more often than four single-image judge rewards, also when only the final answer counts (0.82 or more against at most 0.78). In best of 32, its log-odds read-out shows no clear difference from a judge that reads the gold answe
    
[^212]: 面向动作条件视频世界模型的结果测试与结果定位

    Outcome Testing and Grounding for Action-Conditioned Video World Models

    [https://arxiv.org/abs/2612.47408](https://arxiv.org/abs/2612.47408)

    该论文提出“危险孪生”测试方法，通过比较同一初始状态下仅因果动作维度不同的两段模拟视频，检验动作条件视频世界模型是否真正呈现特定动作导致的结果，发现现有模型对物体掉落等结果的预测不优于随机水平，而借助接触模型预测的物体路径进行结果定位，可使基于轨迹的评价器读取结果的AUROC达到0.81。

    

    机器人可以通过观察视频世界模型所想象的未来来检验某个动作，但只有当结果（例如物体掉落）在视频中显现时，这种方法才有效。当前的测试方法只是评估帧的外观或比较粗略匹配的案例，然而没有任何测试能够检查想象出的视频是否展示了一个特定原因所导致的结果。我们提出了“危险孪生”：每个孪生对是从同一保存状态模拟出的两段视频片段，它们仅在导致掉落、滑落或推动的动作维度上存在差异。忽略该原因的模型得分不会高于随机水平。四个视频世界模型——其中三个由我们使用LoRA微调，一个零样本运行——对物体位置的预测均不优于随机水平。将其中一个模型的训练量增加八倍也没有明显收益，而且当结果反转时FVD几乎不变。作为一种探针，结果定位将接触模型预测的物体路径输入视频模型，随后基于轨迹的评价器读取结果，AUROC最高达到0.81。

    arXiv:2612.47408v1 Announce Type: cross  Abstract: A robot can check an action by watching the future that a video world model imagines. This works only if the outcome, such as a dropped object, shows in the video. Current tests score how frames look or compare loosely matched cases. However, no test checks whether an imagined video shows the outcome of one specific cause. We introduce hazard twins. Each twin is two simulated clips from one saved state that differ only in the action dimensions causing a drop, slip or push. A model that ignores the cause cannot score above the random level. Four video world models, three fine-tuned by us with LoRA and one run zero-shot, place the object no better than random. Eight times more training of one model gives no clear gain, and FVD barely changes when the outcome is reversed. As a probe, outcome grounding feeds the video model an object path predicted by a contact model. A track-based critic then reads the outcome at AUROC up to 0.81, against
    
[^213]: 加权熵最优传输：用于数据质量评分的迭代学习算法

    Weighted Entropic Optimal Transport: iterative learning algorithm for data quality scoring

    [https://arxiv.org/abs/2612.47394](https://arxiv.org/abs/2612.47394)

    本文提出加权熵最优传输（WEOT）方法，利用相对光滑镜像下降算法在概率单纯形上学习样本权重以解决源/目标分布不匹配问题，实现了无需投影的全局线性收敛，并证明了与维度无关的 $\mathcal{O}(n^{-1/2})$ 有限样本超额风险界，可有效应用于数据质量评分。

    

    本文提出了加权熵最优传输（WEOT）方法，通过最小化KL正则化的熵最优传输目标，在概率单纯形上学习样本权重，以解决源分布与目标分布不匹配的问题。为了求解这些权重，我们开发了一种关于负熵的相对光滑镜像下降算法。我们证明了待优化的目标函数关于熵是 $L$-相对光滑且 $\lambda$-相对强凸的，从而得到无需投影的更新方式，并具有全局线性收敛性。在成本函数有界、对称且条件负定的条件下，我们利用Gibbs核的再生核希尔伯特空间（RKHS）结构，建立了与维度无关的 $\mathcal{O}(n^{-1/2})$ 有限样本超额风险界，从而避免了 $n^{-1/d}$ 的维数灾难。此外，我们还给出了支持该理论的数据质量仿真实验结果。

    arXiv:2612.47394v1 Announce Type: cross  Abstract: In this paper, we introduce Weighted Entropic Optimal Transport (WEOT), which learns sample weights on the probability simplex by minimizing the KL-regularized entropic optimal transport objective to deal with the problem of source/target distribution mismatch. To find the weights, we develop a relatively-smooth Mirror Descent algorithm with respect to the negative entropy. We prove that the function to optimize is $L$-relatively smooth and $\lambda$-relatively strongly convex with respect to the entropy, yielding projection-free updates with global linear convergence. Under a bounded, symmetric, conditionally negative definite cost function, we exploit the RKHS structure of the Gibbs kernel to establish a dimension-free $\mathcal{O}(n^{-1/2})$ finite-sample excess-risk bound, avoiding the $n^{-1/d}$ curse of dimensionality. In addition to that, we present data quality simulation results that support our theory.
    
[^214]: GeoModRank：多模态地理空间插值中自监督空间嵌入的对照研究

    GeoModRank: A Controlled Study of Self-Supervised Spatial Embeddings for Multimodal Geospatial Interpolation

    [https://arxiv.org/abs/2612.47387](https://arxiv.org/abs/2612.47387)

    GeoModRank在合成多模态地理空间插值任务中表现优异，但对照实验表明其性能优势主要来自原始特征信息而非自监督学习的真正贡献。

    

    地理区域的自监督嵌入正日益被用作环境和健康预测的通用输入，但其收益中究竟有多少来自学习过程往往并不清楚。我们在一个数据生成过程和不可约噪声均已知的合成环境中研究这一问题。我们提出了GeoModRank，这是一个通过带拉普拉斯平滑项的掩码重构进行训练的模态感知图神经网络，并在20个独立生成的数据集上评估其嵌入在区域级插值任务中的表现。结合岭回归器的GeoModRank优于反距离加权、k近邻以及基于坐标的核回归，其误差在噪声底线的2%以内。然而，这一优势并不能证明学习本身的独立作用：基于原始特征及其邻域均值的岭回归器达到了与GeoModRank相当的性能，使用随机未训练权重的同一网络亦是如此。（原文摘要在此处被截断）

    arXiv:2612.47387v1 Announce Type: new  Abstract: Self-supervised embeddings of geographic regions are increasingly used as general-purpose inputs for environmental and health prediction, but it is often unclear how much of their benefit comes from learning. We study this question in a synthetic setting where the data-generating process and the irreducible noise are known. We present GeoModRank, a modality-aware graph neural network trained by masked reconstruction with a Laplacian smoothness term, and evaluate its embeddings on region-level interpolation over 20 independently generated datasets. GeoModRank with a ridge regressor outperforms inverse distance weighting, k-nearest neighbors, and kernel regression on coordinates, and its error is within 2% of the noise floor. This advantage does not isolate the effect of learning. A ridge regressor on the raw features and their neighborhood means matches GeoModRank, and so does the same network with random, untrained weights. When whole sp
    
[^215]: 前馈神经网络的语境弗协调逻辑：逐层表示与调和的 Kochen-Specker 类比

    A Paraconsistent Logic of Contexts for Feed-forward Neural Networks: a Kochen-Specker Analogue of Layerwise Representation and Reconciliation

    [https://arxiv.org/abs/2612.47385](https://arxiv.org/abs/2612.47385)

    论文将前馈神经网络的逐层计算刻画为弗协调的层状拓扑斯语境逻辑——早期层评估无需共同可满足的局部语境约束、后期层予以调和，并以隐式编码 Kochen-Specker 集的 ReLU 分类器为例，证明 ReLU 激活只需相容的局部分布族而非不存在的全局截面。

    

    我们证明，一个层状拓扑斯（sheaf topos）的内蕴逻辑可以被构建为经典前馈网络的一种自然的、逐层的、一般性逻辑，其中早期层评估具有独特局部约束的相互重叠的语境，而这些约束无需共同可满足。后面的层则在这些语境之间进行调和，调和的程度视判别问题的需要而定。我们的范例范式是一个经典 ReLU 分类器，它是某个简单二分类问题的零损失解，其权重隐式地编码了 Cabello 等人提出的 18 矢量量子力学 Kochen-Specker 集合。通过量子层论（sheaf theory）来处理该网络：在阶跃激活下，网络的输出条件要求一个预层（presheaf）的全局截面，而该预层并不存在全局截面，因此没有任何实数输入能够通过；而在 ReLU 激活下，网络只要求一个相容的局部分布族，其中正类对应于一个完全一致的全局截面。这一发现具有可推广性。

    arXiv:2612.47385v1 Announce Type: new  Abstract: We show that the internal logic of a sheaf topos can be constituted as a natural, layerwise, general logic for classical feed-forward networks in which early layers evaluate overlapping contexts with unique local constraints that need not be jointly satisfiable. Later layers act to reconcile these contexts to the extent that the discrimination problem requires it. Our exemplar paradigm is a classical ReLU classifier that represents a zero-loss solution of a simple binary problem whose weights implicitly encode the 18-vector quantum mechanical Kochen-Specker set of Cabello et al. Treating this network via quantum sheaf theory, with step activations the network's output condition demands a global section of a presheaf that has none, and so no real input is passed; with ReLU activations the network demands only a compatible family of local distributions, with the positive class a global section in full agreement.   This finding generalizes;
    
[^216]: 单个神经元中的因果掩码

    Causal Mask in One Neuron

    [https://arxiv.org/abs/2612.47381](https://arxiv.org/abs/2612.47381)

    移除因果掩码导致的损失激增，仅需编辑该位置的单个前馈神经元即可恢复超过85%，同时注意力保持完全双向。

    

    从预训练语言模型中移除因果掩码会急剧增加下一个词预测的损失，尽管最后一个位置已经能够看到整个前缀。我们发现，让任意选定的一个内部词元在每一层中只关注自身，甚至只需编辑该位置的单个前馈神经元，就能逆转大部分这种损失增加。我们可以仅使用单词元输入来识别这个神经元并确定其激活值。在保持注意力完全双向且不添加BOS词元的情况下，将该神经元在同一位置设置为此固定值，可以在14个预训练模型中恢复中位数超过85%的超额损失。

    arXiv:2612.47381v1 Announce Type: new  Abstract: Removing the causal mask from a pre-trained language model can sharply increase next-token loss even though the last position already sees the entire prefix. We find that much of this increase can be reversed by letting one arbitrarily chosen interior token attend only to itself in every layer, or even by editing a single feedforward neuron at that position. We can identify this neuron and determine its activation value using only single-token inputs. Setting the neuron to this fixed value at the same position recovers a median of over 85% of the excess loss across 14 pre-trained models without an added BOS token while attention remains fully bidirectional.
    
[^217]: 迈向弹性网络安全：一种预测DDoS导致服务器停机的深度学习方法

    Toward Resilient Network Security: A Deep Learning Approach to Predicting DDoS-Induced Server Downtime

    [https://arxiv.org/abs/2612.47364](https://arxiv.org/abs/2612.47364)

    该论文提出了一种结合Transformer自注意力与BiLSTM的混合深度学习模型，能够基于短时间窗口的服务器和网络监控数据预测DDoS攻击导致的服务器停机，准确率达95.4%。

    

    分布式拒绝服务（DDoS）攻击可以通过恶意流量压垮服务器，造成传统监控手段难以预料的突然停机。我们提出了一种深度学习框架，能够从短时间窗口内的服务器和网络监控数据中识别出导致服务器停机的攻击条件。我们没有依赖公开数据集，而是搭建了一个物理测试平台——在树莓派上运行的Apache2 web服务器——并使用低轨道离子炮（LOIC）工具生成了自己的数据集，其中包含良性流量（TCP、UDP和HTTP）以及UDP洪泛DDoS流量，服务器和网络性能由PRTG进行监控。我们提出了一种将基于Transformer的自注意力机制与双向长短期记忆网络相结合的混合模型。在窗口级五折交叉验证下，该模型优于CNN、CNN-LSTM、BiLSTM和Transformer等基线模型，准确率达到95.4%，精确率达到93.7%。

    arXiv:2612.47364v1 Announce Type: cross  Abstract: Distributed Denial-of-Service (DDoS) attacks can overwhelm servers with malicious traffic and cause sudden downtime that is difficult to anticipate with conventional monitoring. We propose a deep learning framework that identifies, from short windows of server and network monitoring data, attack conditions that lead to server downtime. Rather than relying on public datasets, we built a physical testbed - an Apache2 web server on a Raspberry Pi - and generated our own dataset of benign (TCP, UDP, and HTTP) and UDP-flood DDoS traffic using the Low Orbit Ion Cannon (LOIC) tool, with server and network performance monitored by PRTG. We propose a hybrid model that combines transformer-based self-attention with a bidirectional long short-term memory (BiLSTM) network. Under window-level five-fold cross-validation, the model outperforms CNN, CNN-LSTM, BiLSTM, and Transformer baselines, with 95.4% accuracy and 93.7% precision. Under the session
    
[^218]: ATLAS - 大规模可操作主题学习：将LLM专业知识蒸馏为可操作洞察

    ATLAS - Actionable Topic Learning At Scale: Distilling LLM Expertise into Actionable Insights

    [https://arxiv.org/abs/2612.47363](https://arxiv.org/abs/2612.47363)

    ATLAS系统将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑的T5分类器，使标签准确率相比无监督基线提升17.7个百分点，同时推理成本降低71-213倍。

    

    各领域的从业者——医疗、法律、金融、客户分析——需要与其专业词汇和粒度相匹配的主题模型，然而无监督方法只能产生通用标签，而用大语言模型为每个文档逐一标注既昂贵又不确定。我们提出ATLAS，一个将无监督聚类与迭代式LLM引导的细化相结合，并将结果蒸馏为紧凑、可复用的T5分类器的系统。三个基于LLM的组件通过主动学习提升标签质量，使LLM评判的标签准确率（与标注LLM Claude 3.7 Sonnet的一致性）比初始无监督基线提高了17.7个百分点（中等分辨率；在3个数据集、1K至100K文档规模上进行了14种实验配置）。来自其他模型家族的两个独立评判模型在细化前后对保留文档进行评分，发现在运行该循环的地方总体增益约为10个百分点，但并非在每次运行中都出现。推理成本比使用LLM便宜71-213倍。

    arXiv:2612.47363v1 Announce Type: cross  Abstract: Practitioners across domains - healthcare, legal, finance, customer analytics - need topic models matched to their vocabulary and granularity, yet unsupervised methods produce generic labels while labeling every document with an LLM is expensive and non-deterministic. We present ATLAS, a system that combines unsupervised clustering with iterative LLM-guided refinement and distills the result into a compact, reusable T5 classifier. Three LLM-based components improve label quality through active learning, raising LLM-judged label accuracy (agreement with the labeling LLM, Claude 3.7 Sonnet) by +17.7 percentage points over the initial unsupervised baseline (Mid-level resolution; 14 experiment configurations on 3 datasets, 1K-100K documents). Two judges from other model families, rating held-out documents before and after refinement, find a pooled gain of about 10 points where the loop ran, but not in every run. Inference is 71-213x cheape
    
[^219]: SeamForge：通过自动化量纲零空间障碍合成、对称破缺收缩与反作弊验证来弥合形式化与物理之间的接缝

    SeamForge: Closing the Formal-to-Physical Seam via Automated Dimensional-Nullspace Obstruction Synthesis, Symmetry-Breaking Retraction, and Anti-Gaming Verification

    [https://arxiv.org/abs/2612.47360](https://arxiv.org/abs/2612.47360)

    SeamForge是一个反例引导的科学编译器，通过仪器门控判定物理失败、领域无关方法发现不变量、编译Lean定理并辅以5层反作弊防火墙审计，从而弥合形式化验证通过但物理模拟失败之间的“接缝”鸿沟。

    

    力学、物理设计与量子计算的形式化验证框架在定理证明器中认证解析定律，同时在数值模拟器中评估产物。在2026年末的诸多系统中（如MIT FormalGen、fracture_lean以及Google DeepMind的formal-quantum-computation），简化的形式化模型能够通过内核检查（Lean PASS），却在未经修改的模拟器中失败（Simulator FAIL），导致反例无法被编译。我们提出SeamForge（v0.5.0），一个反例引导的科学编译器，实现了双重预言机认识论反转：它通过仪器门控（h -> h/2网格收敛性、残差、守恒性或 R -> R+2 轮次不变性）来判定物理失败，通过领域无关的SI零空间投影或时间有序钩子内核分析来发现不变量，将全称量化定理编译为Lean 4.12.0 + Mathlib，并通过5层反作弊防火墙审计每一个定理（冻结的……）

    arXiv:2612.47360v1 Announce Type: new  Abstract: Formal verification frameworks for mechanics, physical design, and quantum computation certify analytical laws inside theorem provers while evaluating artifacts in numerical simulators. Across late-2026 systems such as MIT FormalGen, fracture_lean, and Google DeepMind's formal-quantum-computation, reduced formal models pass kernel checks (Lean PASS) yet fail in unmodified simulators (Simulator FAIL), leaving counterexamples uncompiled. We introduce SeamForge (v0.5.0), a counterexample-guided scientific compiler implementing Dual-Oracle Epistemic Inversion: it qualifies physical failures through an instrument gate (h -> h/2 mesh convergence, residual, conservation, or R -> R+2 round invariance), discovers invariants via domain-agnostic SI nullspace projection or time-ordered hook-kernel analysis, compiles universally quantified theorems into Lean 4.12.0 + Mathlib, and audits every theorem through a 5-layer anti-gaming firewall (frozen com
    
[^220]: SHIFT：用于单细胞扰动响应预测的基因空间中方差感知流传输

    SHIFT: Variance-aware Flow Transport in Gene Space for Single-Cell Perturbation Response Prediction

    [https://arxiv.org/abs/2612.47357](https://arxiv.org/abs/2612.47357)

    SHIFT 是一种直接在基因表达空间运行的方差感知流匹配模型，通过针对基因表达的零膨胀特性和每个基因层面的响应差异建模，克服了群体级损失训练导致不同扰动预测趋同的问题，从而更准确地预测单细胞扰动响应。

    

    预测细胞的转录组如何响应扰动（如基因敲低、药物或细胞因子）是虚拟细胞模型的一项核心任务。近期的大多数方法将其视为分布匹配问题：它们将一群对照细胞向扰动后的群体移动，并使用群体级损失（如最大均值差异 MMD）进行训练。这类损失只能约束群体整体，却很少涉及每个基因的响应，因此模型可能在满足这些损失的同时，对不同扰动预测出几乎相同的响应。此外，单细胞数据存在零膨胀问题：约有一半的表达值恰好为零，而连续生成模型无法产生这些值。我们提出了 SHIFT（Set-level High-dimensional In-silico Flow Transport，集合级高维计算机模拟流传输），这是一种流匹配模型，可直接在基因表达空间中将观测到的对照细胞传输为扰动细胞。SHIFT 利用来自生物学……的扰动先验对流进行条件化（摘要原文在此处截断）。

    arXiv:2612.47357v1 Announce Type: cross  Abstract: Predicting how a cell's transcriptome responds to a perturbation, such as a gene knockdown, a drug, or a cytokine, is a central task for virtual cell models. Most recent methods treat it as distribution matching: they move a population of control cells toward the perturbed population and train with a population-level loss such as maximum mean discrepancy (MMD). Such losses constrain the population as a whole but say little about the response of each gene, so a model can satisfy them while predicting nearly the same response for every perturbation. Single-cell data are also zero-inflated: about half of all expression values are exactly zero, and a continuous generative model cannot produce them. We present SHIFT (Set-level High-dimensional In-silico Flow Transport), a flow-matching model that transports observed control cells to perturbed cells directly in gene expression space. SHIFT conditions the flow on perturbation priors from biol
    
[^221]: 在大语言模型的RL后训练中，报告的增益是否超过种子噪声？

    Do Reported Gains Exceed Seed Noise in RL Post-Training of LLMs?

    [https://arxiv.org/abs/2612.47345](https://arxiv.org/abs/2612.47345)

    该研究通过对300篇RL后训练论文的系统性调查发现，仅10.6%的论文针对主要比较报告了独立重复训练，且增益中位数仅1.9个百分点，揭示了报告的增益很可能未超过种子噪声。

    

    我们探究在大语言模型（LLM）的强化学习（RL）后训练中，报告的增益有多少伴随有来自独立训练运行的证据，以及这些增益与种子噪声（即此类运行之间的变异性）相比如何。我们从一份公开的RL方法列表中2025年7月至2026年6月的部分随机抽取了300篇论文，并使用语言模型阅读器根据统一手册对每篇论文全文中的主要比较进行分类。在292篇符合条件的论文中，31篇（10.6%）明确报告了针对该比较的重复训练。在189篇报告了某种重复的论文中，145篇仅报告了重复评估，其中包括对每个问题的多个采样答案进行评分。我们将主要比较中的增益定义为所提出方法的得分减去其最强已训练基线的得分。在240篇增益为准确率、成功率、通过率或胜率差异的论文中，增益中位数为1.9个百分点。为了设定这些增益（原文摘要在此处截断）

    arXiv:2612.47345v1 Announce Type: cross  Abstract: We ask how often reported gains in reinforcement learning (RL) post-training of large language models (LLMs) come with evidence from independent training runs, and how they compare with seed noise, the variability between such runs. We drew 300 papers at random from the July 2025-June 2026 part of a public list of RL methods, and language-model readers classified each paper's main comparison from the full text with a common manual. Of 292 eligible papers, 31 (10.6%) explicitly reported repeated training for that comparison. Of the 189 papers reporting some repetition of it, 145 reported repeating only the evaluation, which includes scoring several sampled answers per question. We define the gain in a main comparison as the proposed method's score minus that of its strongest trained baseline. Across the 240 papers where it is a difference in accuracy, success, pass or win rate, the median gain was 1.9 percentage points. To set these gai
    
[^222]: 干净演示无法教会的事：仅源域双臂操作中的可辨识性、方差与接触稳定性

    What Clean Demonstrations Cannot Teach: Identifiability, Variance, and Contact Stability in Source-Only Bimanual Manipulation

    [https://arxiv.org/abs/2612.47340](https://arxiv.org/abs/2612.47340)

    提出HY-VLA-Geo——一个不改VLM架构、仅用干净源域数据的双臂操作流控制框架，通过仅训练期的度量3D损失与最小扰动策略，解决高度不可辨识、条件动作方差坍缩、分块接缝不一致和跟踪偏差导致的接触不稳定这四大失败模式。

    

    仅在干净的白色桌面演示上训练的视觉-语言-动作（VLA）流策略，在未见过的纹理、耦合光照、三维杂乱环境以及支撑面高度偏移下性能会急剧退化。仅从干净数据适配分块流策略会留下四种未解决的失败模式：恒定的源高度与白色桌面导致高度敏感性梯度或局部双目视差信息为零；将变化后的视图回归到非耦合的动作目标上会使条件动作方差坍缩；跨重叠分块的独立高斯采样产生接缝不一致，而标准化的6D旋转坐标会惩罚冗余的Gram-Schmidt方向；持续存在的跟踪偏差以二次方形式累加到接触前误差协方差中。我们提出HY-VLA-Geo，一个仅使用源域数据的双臂流策略与控制框架，且保持VLM架构不变。HY-VLA-Geo 将仅用于训练阶段的度量三维损失与最小扰动双目（ stere... （摘要原文在此处被截断）

    arXiv:2612.47340v1 Announce Type: cross  Abstract: Vision-language-action (VLA) flow policies trained solely on clean white-table demonstrations degrade sharply under unseen textures, coupled lighting, 3D clutter, and shifted support heights. Adapting a chunked flow policy from clean data alone leaves four failure modes unresolved: constant source height and white tabletops yield zero height-sensitivity gradient or local stereo disparity information; regressing altered views onto uncoupled action targets collapses conditional action variance; independent Gaussian draws across overlapping chunks create seam discrepancies while standardized 6D rotation coordinates penalize redundant Gram-Schmidt directions; and persistent tracking bias contributes quadratically to pre-contact error covariance. We present HY-VLA-Geo, a source-only bimanual flow and control framework that keeps the VLM architecture unchanged. HY-VLA-Geo combines training-only metric 3D losses with minimum-perturbation ster
    
[^223]: 草图影响等于阻尼影响加草图噪声：平均化投影能修复什么、不能修复什么

    Sketched Influence Is Damped Influence Plus Sketch Noise: What Averaging Projections Can and Cannot Fix

    [https://arxiv.org/abs/2612.47336](https://arxiv.org/abs/2612.47336)

    该论文将随机投影对训练数据归因中影响分数的影响分解为阻尼偏移与草图噪声，发现投影本身贡献了大部分有效阻尼，因此对同一模型平均多次投影只能消除草图噪声，却无法恢复投影造成的阻尼损失。

    

    arXiv:2612.47336v1 公告类型：新论文 摘要：诸如 TRAK、LoGra 和 TrackStar 等训练数据归因方法在求逆曲率矩阵之前，先通过随机投影压缩每个样本的梯度。我们将投影对影响分数的作用分解为阻尼偏移和草图噪声两个部分，并测试对单个模型进行多次投影平均能在多大程度上恢复结果。首先，投影本身提供了阻尼：在 LoGra 的规模和岭参数设置下使用 64x64 Kronecker 投影时，测得的迹 rho（投影后曲率在每个草图坐标上的有效维度）在 Pythia-14M 到 160M 模型的各个模块上的中位数为 0.589-0.799；按照稠密阻尼定律，投影将提供大部分的有效阻尼。双侧草图并不遵循该定律：对于 Kronecker 积曲率，它们在零岭参数下可以精确分解，但其阻尼的标量读数彼此不一致，因此我们报告实测的迹。其次，在零岭参数下，以训练梯度 Gram 矩阵作为曲率并使用稠密独立同分布草图时，平均平方……（摘要在此处截断）

    arXiv:2612.47336v1 Announce Type: new  Abstract: Training-data attribution methods such as TRAK, LoGra and TrackStar compress per-example gradients by random projection before inverting a curvature matrix. We split the projection's effect on influence scores into a damping shift and sketch noise and test how far averaging projections of one model recovers. First, the projection supplies damping: under a 64x64 Kronecker projection at LoGra's sizes and ridge, the measured trace rho (the projected curvature's effective dimension per sketch coordinate) has median 0.589-0.799 over modules on Pythia-14M to 160M; under the dense damping law the projection would supply most of the effective damping. Two-sided sketches do not follow that law: for Kronecker-product curvature they factorise exactly at zero ridge, but scalar readings of their damping disagree, so we report the measured trace. Second, at zero ridge, with the training-gradient Gram as curvature and a dense i.i.d. sketch, the mean sq
    
[^224]: OFold：基于几何混合专家的规模化与均衡化生物分子结构预测

    OFold: Scaling and Balancing Biomolecular Structure Prediction with Geometric MoE

    [https://arxiv.org/abs/2612.47335](https://arxiv.org/abs/2612.47335)

    OFold提出了一种几何混合专家框架，通过共享与动态路由专家机制将模型扩展至25亿参数（每位置仅激活5.36亿参数），实现了统一的生物分子结构预测，并在多个基准测试的所有评估类别上全面超越现有方法。

    

    统一的生物分子结构预测面临一个根本性挑战：如何在提升多种分子模态预测准确性的同时，不牺牲其他模态的性能。生物分子在原子尺度上共享基本的物理化学相互作用，但在更大的尺度上却表现出截然不同的结构与构象特征。本文提出了OFold，一个用于统一生物分子结构预测的几何混合专家框架。其核心组件OFormer在原子、token和成对表示层面集成了共享专家与动态路由专家，将模型容量扩展至25亿参数，同时每个位置仅激活5.36亿参数。在基于冲突惩罚的Oracle评估下，OFold-high在FoldBench和OpenBench两个基准的全部四个相互作用类别上均超越了所有竞争方法。此外，OFold在蛋白质-大环化合物复合物等任务上取得了最先进的性能。

    arXiv:2612.47335v1 Announce Type: cross  Abstract: Unified biomolecular structure prediction faces a fundamental challenge: improving accuracy across diverse molecular modalities without sacrificing performance on others. Biomolecules share fundamental physicochemical interactions at the atomic scale, yet exhibit distinct structural and conformational characteristics at larger scales. Here, we introduce OFold, a geometric Mixture-of-Experts (MoE) framework for unified biomolecular structure prediction. At its core, OFormer integrates shared and dynamically routed experts across atomic, token, and pairwise representations, scaling model capacity to $2.5\text{B}$ parameters while activating only $536\text{M}$ parameters per position. OFold-high outperforms all competing methods across all four evaluated interaction categories on both FoldBench and OpenBench under clash-penalized Oracle evaluation. OFold further achieves state-of-the-art performance on protein--macrocycle complexes and ex
    
[^225]: SUTRA：可靠的上游轨迹强化准确性

    SUTRA: Sound Upstream Trajectories Reinforce Accuracy

    [https://arxiv.org/abs/2612.47325](https://arxiv.org/abs/2612.47325)

    RLVR 提升数学推理的关键在于强化轨迹前期的可靠上游推理：对轨迹前段施加监督至关重要，而对末段的监督则可有可无。

    

    基于可验证奖励的强化学习（RLVR）提升了采样效率，但结果监督如何改善数学推理仍不清楚。我们研究了一个假设：RLVR 通过放宽的结果验证、步骤级错误定位和选择性策略损失掩码，来强化可靠的上游推理——即轨迹的前缀部分。我们发现：(i) 将验证放宽为奖励数值近似的答案，仍能保留精确答案上的准确率提升；(ii) 错误轨迹中的错误倾向于集中在后期，且 RLVR 大幅提高了无错误前缀的比例并改善了局部步骤的有效性，即使在结果正确的轨迹中也是如此；(iii) 选择性地掩码策略损失揭示了一个显著的不对称性：对轨迹最后四分之一部分不施加监督仍能保留 RLVR 的收益，而对最初四分之一部分不施加监督则会损害学习。令人惊讶的是，前缀掩码（摘要在此处被截断）

    arXiv:2612.47325v1 Announce Type: cross  Abstract: Reinforcement Learning with Verifiable Rewards (RLVR) improves sampling efficiency, but how outcome supervision improves mathematical reasoning remains unclear. We investigate the hypothesis that RLVR works by reinforcing sound upstream reasoning---the prefix of a trajectory---through relaxed outcome verification, step-level error localization, and selective policy-loss masking. We find that: (i) relaxing verification to reward numerically approximate answers preserves exact-answer accuracy gains; (ii) errors in incorrect trajectories concentrate late, and RLVR substantially increases the rate of error-free prefixes and improves local step validity, even among correct outcome trajectories; and (iii) selectively masking the policy loss reveals a striking asymmetry: withholding supervision from the final quarter of a trajectory preserves RLVR's gains, whereas withholding it from the first quarter impairs learning. Surprisingly, prefix-ma
    
[^226]: SailDSE：基于大语言模型的选择性自适应干预的硬件设计空间探索

    SailDSE: Selective and Adaptive Intervention with LLMs for Hardware Design Space Exploration

    [https://arxiv.org/abs/2612.47315](https://arxiv.org/abs/2612.47315)

    SailDSE通过根据搜索进度与剩余预算，在继续数值搜索、一次性LLM指导和有界智能体会话之间进行选择性自适应干预并复用指导结果，使硬件设计空间探索在相同评估预算下的任意时刻质量比贝叶斯优化提升47%-76%，最终设计质量提升26%-39%。

    

    大语言模型（LLM）可以指导硬件设计空间探索，但其有效性因搜索状态不同而存在差异。某些LLM调用相较于继续进行数值优化带来的改进甚微，在未能切实推进搜索的情况下白白消耗令牌。本文面临的挑战是：在相同的评估预算下，判断LLM指导是否以及能在多大程度上提升搜索质量。我们提出SailDSE，它根据观测到的搜索进度和剩余预算来调度有界的LLM干预。在每个检查点，SailDSE在继续数值搜索、一次性LLM指导和有界的智能体会话之间进行选择，并在后续轮次中复用返回的指导。在三个真实的Timeloop工作负载上，SailDSE在每个任务上的任意时刻质量均优于贝叶斯优化（BO），每个工作负载提升47%-76%，其最终设计在能耗、周期数、面积或三者组合上比BO的结果好26%-39%。与最近的LLM智能体元……（摘要在此处被截断）

    arXiv:2612.47315v1 Announce Type: cross  Abstract: Large language models (LLMs) can guide hardware design-space exploration, but their usefulness varies across search states. Some LLM invocations offer little improvement over continued numerical optimization and consume tokens without meaningfully advancing the search. The challenge is to determine whether, and how much, LLM guidance improves search quality under the same evaluation budget. We present SailDSE, which schedules bounded LLM interventions based on observed search progress and the remaining budgets. At each checkpoint, it chooses among continued numerical search, one-shot LLM guidance, and a bounded agent session, and reuses the returned guidance in later rounds. On three live Timeloop workloads, SailDSE raises anytime quality over Bayesian optimization (BO) on every task, by 47-76% per workload, and final designs are 26-39% better than BO's in energy, cycles, area, or their combination. Compared with a recent LLM-agent met
    
[^227]: 超越蛋白质语言模型似然度的变异效应信号恢复

    Recovering variant-effect signals beyond protein language model likelihood

    [https://arxiv.org/abs/2612.47314](https://arxiv.org/abs/2612.47314)

    该论文提出一种无需更新模型权重的校准读取方法，利用蛋白质语言模型的隐藏状态并结合参考变异进行校准，在似然分数与实测效应相关性较弱的情况下显著提升了变异效应预测性能（Spearman相关系数从0.023提升至0.355）。

    

    蛋白质语言模型（PLM）根据序列上下文估计氨基酸的概率分布。在变异效应预测（VEP）任务中，似然分数通过比较突变型与野生型残基的概率来评估变异。然而，这些分数有时与实验测量的变异效应相关性较差。为此，我们开发了一种校准的读取方法，利用同一模型的隐藏状态对变异进行排序，而无需更新模型权重。对于每个实验，我们使用参考变异的测量值来筛选隐藏坐标并对齐其符号方向，然后通过对标准化且符号对齐的响应取平均来为每个留出变异打分。在67个将模型与实验数据或基准数据集划分配对的设置中，我们回顾性地识别出29个似然度与实测效应相关性较弱的设置。在13个ESM2设置中，使用全部参考标签时，平均带符号Spearman相关系数从零样本似然度的0.023提升至我们方法的0.355。

    arXiv:2612.47314v1 Announce Type: cross  Abstract: Protein language models (PLMs) estimate amino acid probabilities from sequence context. For variant effect prediction (VEP), likelihood scores compare the probabilities of mutant and wild-type residues. However, these scores sometimes can correlate poorly with experimentally measured variant effects. Thus, we developed a calibrated readout that ranks variants using the hidden states of the same models without updating their weights. For each assay, we use measurements from reference variants to select hidden coordinates and align their signs. We score each held-out variant by averaging the standardized, sign-aligned responses. Of 67 settings pairing a model with an assay or benchmark split, we retrospectively identified 29 with weak correlations between likelihood and measured effects. With all reference labels, mean signed Spearman correlation increased from 0.023 for zero-shot likelihood to 0.355 for our method across 13 ESM2 setting
    
[^228]: 多智能体系统中的多跳记忆传播攻击

    Multi-Hop Memory Propagation Attacks in Multi-Agent Systems

    [https://arxiv.org/abs/2612.47304](https://arxiv.org/abs/2612.47304)

    本文提出了MemProp攻击方法——攻击者通过注入单个携带恶意载荷的优化提示词，使恶意指令在多智能体协作系统中跨智能体传播并植入目标智能体的持久记忆，从而绕过安全监控机制，且载荷在被触发前保持休眠状态。

    

    多智能体系统通过让多个大型语言模型（LLM）智能体进行协作，超越单个智能体的能力，在解决复杂任务方面取得了显著成功。为了支持有效的协作，智能体现在依赖持久记忆来在交互过程中保留信息。然而，在协作的智能体之间使用持久记忆也引入了新的攻击面，可能导致不安全的后果。为了展示这一脆弱性，我们提出了MemProp，这是一种新颖的单次（single-shot）多智能体记忆传播攻击，攻击者注入一个包含恶意指令（载荷）的优化提示词，该载荷可以在相互协作的智能体之间传播并进入目标智能体的记忆中，从而绕过诸如对进出系统的信息进行筛查的安全监控器等防护措施。该载荷保持休眠状态，直到攻击者定义的触发器在不与受害者直接交互的情况下将其激活。

    arXiv:2612.47304v1 Announce Type: cross  Abstract: Multi-agent systems have achieved remarkable success in solving complex tasks by enabling multiple large language model (LLM) agents to collaborate and go beyond the capabilities of a single agent. To support successful collaboration, agents now rely on persistent memory to retain information across interactions. However, using persistent memory across collaborating agents also introduces new attack surfaces that can lead to unsafe outcomes. To demonstrate this vulnerability, we introduce MemProp, a novel single-shot multi-agent memory propagation attack in which an attacker injects a single optimized prompt containing a malicious instruction (payload) that can propagate across cooperating agents to a target agent's memory, bypassing safeguards such as safety monitors that screen information flowing in and out of the system. The payload remains dormant until an attacker-defined trigger activates it without directly interacting with the
    
[^229]: 教学式强化学习：利用特权信息教会模型自我教学

    Pedagogical RL: Teaching Models to Teach Themselves with Privileged Information

    [https://arxiv.org/abs/2612.47284](https://arxiv.org/abs/2612.47284)

    提出教学式强化学习，利用特权信息主动采样出模型无需特权信息也能逐步达成的“可自学”正确轨迹，在困难的推理与智能体任务上将3B–14B模型性能提升超过10–40%，优于同策略强化学习和同策略自蒸馏。

    

    典型的LLM后训练算法采用同策略方式运行，因此在超出LLM能力范围的任务上往往样本效率极低。这些算法依赖特权信息（例如标注的最终答案或执行反馈）来评估采样轨迹，但并不用它来寻找值得学习的采样轨迹。我们能否利用特权信息，主动采样出那些同策略强化学习原本只能依靠大量算力才能偶然碰到的轨迹？我们提出了教学式强化学习，这是一种简单的训练方法，能让LLM将其可获取的特权信息转化为可自学的采样轨迹，即模型的每一步在不依赖特权信息的情况下都能达到的正确尝试。在对所训练LLM而言较为困难的推理与智能体任务上，该方法优于同策略强化学习和同策略自蒸馏，在大多数情况下将3B–14B模型的性能提升超过10–40%（原文摘要在此处截断）。

    arXiv:2612.47284v1 Announce Type: cross  Abstract: Typical LLM post-training algorithms operate $\textit{on-policy}$, and can therefore be notoriously sample-inefficient on tasks beyond the LLM's capabilities. They rely on $\textit{privileged information}$ (e.g., labeled final answer or execution feedback) to $\textit{evaluate}$ rollouts but not for $\textit{finding}$ rollouts worth learning from in the first place. Can we leverage privileged information to actively sample the rollouts that on-policy RL wants to stumble upon through sheer compute? We introduce Pedagogical RL, a simple recipe for training LLMs to convert access to privileged information into self-teachable rollouts, i.e. correct attempts whose every step is reachable by the model without privileged information. This outperforms on-policy RL and on-policy self-distillation on reasoning and agentic tasks that are difficult for the LLMs being trained, in most cases improving 3B--14B models by over $\textbf{10--40%}$ in reg
    
[^230]: 天然稀疏：门控极限学习机的块预条件子

    Sparse by design: block preconditioners for gated extreme learning machines

    [https://arxiv.org/abs/2612.47275](https://arxiv.org/abs/2612.47275)

    该论文提出用平顶单位分解函数（门）调制神经元，使极限学习机的特征矩阵天然稀疏，并利用其分块结构自然构建高效块预条件子，从而克服稠密病态线性最小二乘问题求解代价高的难题。

    

    极限学习机（ELM）将求解线性微分问题的物理信息网络的训练简化为单个线性最小二乘问题。由此得到的矩阵是稠密且病态的，因而难以求解：稠密分解的计算代价随特征数呈立方增长，而迭代求解器则会停滞不前。在本工作中，我们证明将神经元乘以被称为“门”的平顶单位分解函数，可使特征矩阵变得稀疏，且其分块自然地充当预条件子。此外，在均匀网格单元上，无论何种维度和何种激活函数，特征及其导数的Gram矩阵的每个分块都是单元尺寸的幂乘以有限个参考分块之一，在一维情形下这些参考分块构成一个块Toeplitz矩阵。我们进一步分析了基于局部奇异值分解构建的预条件子，并证明平台分块从下方界定了谱。

    arXiv:2612.47275v1 Announce Type: cross  Abstract: Extreme learning machines (ELMs) reduce the training of a physics-informed network for a linear differential problem to a single linear least-squares problem. The resulting matrix is dense and ill-conditioned, hence difficult to solve: a dense factorization costs the cube of the number of features, and iterative solvers stall. In this work, we show that multiplying the neurons by the functions of a flat-top partition of unity, called gates, makes the feature matrix sparse, and that its blocks naturally supply the preconditioners. Moreover, on uniform cells, in any dimension and for any activation, every block of the Gram matrices of the features and of their derivatives is a power of the cell size times one of finitely many reference blocks, which in one dimension form a block-Toeplitz matrix. We further analyse preconditioners built from local singular value decompositions. We show that plateau blocks bound the spectrum from below; bl
    
[^231]: 离散化中的迷失：哪些守恒律能在梯度步中幸存？

    Lost in Discretization: Which Conservation Laws Survive Gradient Steps?

    [https://arxiv.org/abs/2612.47272](https://arxiv.org/abs/2612.47272)

    本文证明了深度线性网络中的平衡量完整刻画了所有连续局部守恒律，并系统分析了离散梯度步与动量方法（重球、Nesterov）下哪些守恒律能够幸存。

    

    深度线性网络上的梯度流保持相邻层之间的Gram差异，称为平衡。我们证明，在平衡映射具有极大微分秩的任何位置，平衡决定了所有光滑损失在该乘积空间上共有的每一个连续局部守恒律。当所有隐藏层宽度至少为2且输入与输出不全为标量时，该结论在任意深度下均成立。在相同宽度条件下，只有宽度大于其两个相邻层宽度之和的层才能贡献被所有足够小的梯度步共享的守恒律。在等宽情形下，每个此类守恒律都是局部常数。动量会改变哪些守恒律得以幸存：任意学习率下的重球步会将权重与动量的某些斜对称组合乘以一个常数因子，而Nesterov动量在宽度至少为2的等宽情形下不保留任何守恒律。对于一般网络，单点处的两个秩条件即可给出所有这些规则的完整列表。

    arXiv:2612.47272v1 Announce Type: new  Abstract: Gradient flow on a deep linear network preserves the Gram differences between adjacent layers, called balances. We prove that the balances determine every continuous local conservation law common to all smooth losses on the product wherever the balance map has maximal differential rank. This holds at arbitrary depth when all hidden widths are at least two and the input and output are not both scalar. For the same widths, only layers wider than their two neighbors combined can contribute laws shared by all sufficiently small gradient steps. At equal widths every such law is locally constant. Momentum changes which laws survive. A heavy ball step with any learning rate multiplies certain skew-symmetric combinations of the weights and the momentum by a constant factor, while Nesterov momentum keeps nothing at equal widths of at least two. For general networks, two rank conditions at a single point yield complete lists for all these rules. A
    
[^232]: 基于第一性原理的物理信息驱动的分子力学力场学习

    Physics-informed learning of molecular mechanics force fields from first principles

    [https://arxiv.org/abs/2612.47270](https://arxiv.org/abs/2612.47270)

    本文提出graFFa方法，从第一性原理（从头算）参考数据中同时学习分子力场的成键与非键参数，并通过物理动机驱动的正则化解决参数非唯一性问题、提升力场的可迁移性。

    

    经典力场（FFs）是大规模分子模拟的主力工具，其由部分电荷、Lennard-Jones（LJ）半径和阱深，以及描述成键相互作用的原子类型相关常数等参数定义。机器学习（ML）通过从分子环境中预测成键参数进一步提升了力场的精度，但这些参数通常与经验性的非键参数相结合，这限制了机器学习力场（MLFFs）的精度和可迁移性。从量子力学（QM）参考数据中同时学习成键和非键参数具有挑战性，因为不同的参数组合虽然可以重现相似的能量面，却编码了不同的物理相互作用，从而损害了可迁移性。在本工作中，我们提出了graFFa，该方法从从头算参考数据中同时学习成键和非键相互作用，并展示了物理动机驱动的正则化方法如何……

    arXiv:2612.47270v1 Announce Type: cross  Abstract: Classical force fields (FFs) are the workhorse for large-scale simulations. They are defined by parameters such as partial charges, Lennard-Jones (LJ) radii and well depths, and atom-type dependent constants describing bonded interactions. Machine learning (ML) has further improved the accuracy of FFs by predicting bonded parameters from molecular environments, but these are typically combined with empirical nonbonded parameters, which limits the accuracy and transferability of MLFFs. Learning both bonded and nonbonded parameters simultaneously from quantum-mechanical (QM) reference data is challenging because different parameter combinations can reproduce similar energy surfaces but encode different physical interactions, thus compromising transferability. In this work, we introduce graFFa which learns bonded and nonbonded interactions simultaneously from ab initio reference data, and show how physically motivated regularization can r
    
[^233]: 机器自习

    Machine Studying

    [https://arxiv.org/abs/2612.47254](https://arxiv.org/abs/2612.47254)

    该论文提出“机器自习”新问题及自动构建的开卷基准 StudyBench，以算力转化为准确率的效率来衡量AI智能体在无人类专家新领域中的专业水平，并发现练习方法提升最明显但其收益大多跨语料库迁移，说明智能体学到的主要是领域无关的开卷技能。

    

    我们提出了“机器自习”问题：AI智能体仅凭一份原始语料库为新领域的工作做好准备，随后以开卷形式接受测试。智能体总能通过推理扩展把更多算力转化为更高的准确率，因此我们将其专业水平定义为把这类算力转化为准确率的效率。然而，在人类专家不易获得的新领域中，该如何衡量这种专业水平？我们利用三种不对称性来源（信息、结构与算力），自动构建了 StudyBench——一个用于衡量七个代码仓库上专业水平的开卷基准。随后，我们比较了几种简单的自习方法（阅读、记忆、练习与脚手架搭建），发现“练习”对专业水平的提升最为明显。尽管如此，练习的大部分收益可以跨语料库迁移，这表明智能体学到的可能主要是与领域无关的开卷技能。所有被测试的方法仍然……（原文摘要在此处截断）

    arXiv:2612.47254v1 Announce Type: new  Abstract: We introduce Machine Studying, a problem in which an AI agent prepares to work in a novel domain using nothing but a raw corpus, and is then tested open-book. Agents can always use inference scaling to turn more compute into higher accuracy, so we define their expertise as how efficiently they convert such compute into accuracy. But how can we measure expertise in a new domain where human experts are not readily available? We leverage three sources of asymmetry (information, structure, and compute) to automatically build StudyBench, an open-book benchmark for measuring expertise across seven code repositories. We then compare simple approaches to studying (reading, memorization, practice, and scaffolding) and find that practice shows the clearest improvement in expertise. Despite that, most of its gains transfer across corpora, suggesting that the agent might largely be learning domain-agnostic open-book skills. Every tested method remai
    
[^234]: CrashBoxNet 与 CrashBoxSim：面向渐进压溃的神经全场代理模型与开放数据集

    CrashBoxNet and CrashBoxSim: A Neural Full-Field Surrogate and an Open Dataset for Progressive Crushing

    [https://arxiv.org/abs/2612.47239](https://arxiv.org/abs/2612.47239)

    该论文提出了基于开源求解器 OpenRadioss 的开放仿真模型与全场数据集 CrashBoxSim（涵盖 193 种不同壁厚和冲击速度的薄壁铝管轴向压溃设计），并给出采用 Transolver 物理注意力骨干的轻量级 Transformer 代理模型 CrashBoxNet，用于高效表征渐进压溃的全场瞬态动态响应。

    

    对于仿真和数据驱动模型而言，以资源高效的方式表征轴向压溃下的瞬态动态结构响应极具挑战性。非线性变形、渐进折叠与接触问题对全场代理模型来说十分困难，而该领域中开放且计算成本低廉的数据集又十分稀缺。本工作提出了 CrashBoxSim，这是一个关于薄壁铝管渐进轴向压溃的开放仿真模型与全场数据集。该仿真模型基于开源求解器 OpenRadioss 运行，每个算例仅需数分钟即可完成；其参数设置基于已发表的 Langseth--Hopperstad 实验中的部分结果进行选定，并与其余保留未用的实验结果进行了对比验证。该数据集包含 193 种不同壁厚与冲击速度设计方案的压溃轨迹，涵盖位移、应力和塑性应变等物理量。作为轻量级基线模型，本文提出了 CrashBoxNet，这是一种采用 Transolver 物理注意力骨干的紧凑型 Transformer……（原文摘要至此处截断）

    arXiv:2612.47239v1 Announce Type: new  Abstract: Resource-efficient representation of transient dynamic structural response under axial crushing is challenging for simulations and data-driven models. Nonlinear deformations, progressive folding, and contact are difficult for full-field surrogates, while open, computationally affordable datasets are rare in this domain. This work presents CrashBoxSim, an open simulation model and full-field dataset of the progressive axial crushing of thin-walled aluminum tubes. The simulation model runs on the open-source solver OpenRadioss in minutes per case; its settings are selected on part of the published Langseth--Hopperstad experiments and compared with the remaining, held-out tests. The dataset contains crush trajectories of displacement, stress, and plastic strain for 193 designs with varying wall thickness and impact velocity. As a lightweight baseline, CrashBoxNet is presented, a compact transformer with a Transolver physics-attention backbo
    
[^235]: 耦合振荡器伊辛芯片上二值权重分类器的精度感知训练

    Precision-Aware Training of Binary-Weight Classifiers on Coupled-Oscillator Ising Chips

    [https://arxiv.org/abs/2612.47238](https://arxiv.org/abs/2612.47238)

    该论文提出PrecIsing片上训练系统，通过FPGA上的无乘法器随机舍入技术，克服耦合振荡器伊辛芯片仅29级系数精度的限制，成功实现45权重二值线性分类器的训练。

    

    耦合振荡器伊辛芯片已被开发为用于组合优化的紧凑、低功耗CMOS求解器，而其在±1自旋上的固有多项式能量函数也直接对应于二值权重模型的平方误差训练。利用这一等价性，我们提出了PrecIsing——一个片上训练系统，它将台积电28纳米CMOS耦合振荡器伊辛芯片与现场可编程门阵列（FPGA）配对，用于训练具有45个权重的二值线性分类器。主要障碍在于系数精度：该芯片每个系数仅接受29个整数电平，而由数据导出的相关性可达数百量级，导致最近舍入使大多数耦合坍缩为±1并降低精度。为克服这一限制，FPGA在板上抽取随机训练子集、计算特征相关性，并应用无乘法器的随机舍入，使每个缩放后的系数在期望意义上得以保留；集成投票……（原文摘要在此处截断）

    arXiv:2612.47238v1 Announce Type: cross  Abstract: Coupled-oscillator Ising chips have been developed as compact, low-power CMOS solvers for combinatorial optimization, yet their native quadratic energy over $\pm 1$ spins also maps directly to squared-error training of binary-weight models. Leveraging this equivalence, we present PrecIsing, an on-board training system pairing a TSMC 28 nm CMOS coupled-oscillator Ising chip with a field-programmable gate array (FPGA) to train 45-weight binary linear classifiers. The primary obstacle is coefficient precision: the chip accepts only 29 integer levels per coefficient, whereas data-derived correlations reach magnitudes in the hundreds, causing nearest rounding to collapse most couplings to $\pm 1$ and degrade accuracy. To overcome this limit, the FPGA draws random training subsets on board, computes feature correlations, and applies multiplier-free stochastic rounding so that each scaled coefficient is preserved in expectation; ensemble voti
    
[^236]: EchoVerse：学习用于超声心动图射血分数的概率性容积-时间模拟模型

    EchoVerse: Learning a Probabilistic Volume-Time Analog for Echocardiographic Ejection Fraction

    [https://arxiv.org/abs/2612.47216](https://arxiv.org/abs/2612.47216)

    EchoVerse通过视频Transformer学习心室容积-时间模拟曲线而非直接回归射血分数，为超声心动图提供带不确定性量化的概率性EF评估，避免了比值形式可能掩盖容积测量误差的问题。

    

    床旁诊断本质上是概率性的：一项发现在多大程度上应修正先前的判断，不仅取决于其数值本身，还取决于产生该结果的测量过程的可靠性。自动化超声心动图通常仅将左心室射血分数（EF）作为单一数值返回，从而掩盖了其不确定性及构成该比值的容积信息。由于EF是由舒张末期容积（EDV）与收缩末期容积（ESV）导出的比值，成比例的误差可能相互抵消：一个正确的比值可能掩盖心脏在测量时尺寸出错的情况。我们提出EchoVerse，这是一个仅基于EchoNet-Dynamic数据集开发的视频Transformer，用于学习心室容积-时间模拟曲线，而非直接回归EF。在引入容积监督之前，该自监督编码器在冻结编码器探测下已表现出心脏相位编码与心室壁注意力。仅凭研究层面的容积数据，弱监督读出模块即可学习分位数索引的容积轨迹；并在留出的（数据上进行拼接——注：原文摘要在此处不完整）

    arXiv:2612.47216v1 Announce Type: new  Abstract: Bedside diagnosis is probabilistic: how much a finding should revise a prior belief depends not only on its value but on the reliability of the process that produced it. Automated echocardiography often returns left ventricular ejection fraction (EF) as a single number, concealing its uncertainty and constituent volumes. As a ratio derived from end-diastolic and end-systolic volumes (EDV, ESV), EF permits proportional errors to offset: a correct ratio can conceal a heart measured at the wrong size. We present EchoVerse, a video transformer developed solely on the EchoNet-Dynamic dataset to learn a ventricular volume-time analog rather than regress EF directly. Prior to volume supervision, the self-supervised encoder exhibited cardiac phase encoding and ventricular wall attention under frozen-encoder interrogation. From study-level volumes alone, a weakly supervised read-out learns quantile-indexed trajectories; stitched across held-out c
    
[^237]: 旋转位置编码Transformer无法识别任何新的正则语言

    Rotary Transformers Recognize No New Regular Languages

    [https://arxiv.org/abs/2612.47198](https://arxiv.org/abs/2612.47198)

    本文证明旋转位置编码（RoPE）在任何频率调度和舍入方式下都不会扩大固定数值精度因果Transformer可识别的正则语言类（例如这类模型永远无法判断输入长度是否为偶数），并给出精确判据：语言类不变当且仅当旋转轨道在环面上的闭包是连通的。

    

    我们证明，旋转位置编码不会改变固定数值精度的因果Transformer所能识别的正则语言类。该结论适用于任何代数频率的调度方案，因而也适用于标准调度方案——即在偶数维度 $D$ 下，查询和键的第 $d$ 对坐标在位置 $n$ 处被旋转角度 $n\beta^{-2(d-1)/D}$，其中 $\beta>0$ 为任意代数底数。无论注意力求和是一次性舍入，还是从左到右累加并在每次加法后舍入，该结论均成立；尽管当第二种舍入规则取代第一种时，可识别的语言类本身会从 $R$-平凡语言扩展到无星号语言。特别地，任何此类模型都无法判定其输入长度是否为偶数。对于任意实数频率，我们给出了一个精确判据：当且仅当旋转的轨道在环面上具有连通闭包时，可识别的语言类保持不变。一般而言，旋转所带来的贡献（原文摘要在此处截断）

    arXiv:2612.47198v1 Announce Type: new  Abstract: We prove that rotary position embeddings do not change the class of regular languages that a causal Transformer of fixed numerical precision can recognize. This holds for every schedule of algebraic frequencies, and therefore for the standard schedule, in which the $d$-th pair of coordinates of queries and keys of even dimension $D$ is rotated at position $n$ by the angle $n\beta^{-2(d-1)/D}$, for any algebraic base $\beta>0$. It holds whether attention sums are rounded once or accumulated from left to right with rounding after every addition, although the class itself grows from the $R$-trivial languages to the star-free languages when the second rule replaces the first. In particular, no such model decides whether its input has even length. For arbitrary real frequencies we give an exact criterion: the class remains unchanged if and only if the orbit of the rotation has a connected closure in the torus. In general, rotations contribute
    
[^238]: 合成胼胝体：超越“柏拉图之钥”与“世界秩猜想”的生成式仿射中继

    Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture

    [https://arxiv.org/abs/2612.47086](https://arxiv.org/abs/2612.47086)

    该论文提出“合成胼胝体”生成式仿射缝合方法，仅用一个静态仿射映射即可在不更新任何骨干网络的前提下，桥接不同家族、分词器、注意力架构与规模（最高31B）的冻结语言模型，并实现接近原生的自主推理生成能力。

    

    大多数可解释性方法通过局部探针集合或单一行为干预来审视语言模型，这使得难以研究模型的整体潜在空间如何支撑正在进行的计算。我们提出了“合成胼胝体”，这是一种生成式仿射中继，通过单个静态仿射映射 $z_t = Wx_t + b$ 将一个冻结语言模型的早期层连接到另一个模型的上层。借助严格因果的跨分词器对齐，以及经冻结读取器进行的全词表输出 KL 蒸馏，我们在不更新任何骨干网络的情况下，桥接了来自不同模型家族、分词器、注意力架构和规模（最高达 310 亿参数）的冻结模型。与以往仅限于困惑度或多选题评分的缝合方法不同，我们的中继能够在要求苛刻的推理基准上以接近原生的质量进行自主生成——在 300 亿参数规模上于 GSM8K 达到 82.2%，并凭借纯蒸馏在各个规模上于 MATH-500 达到 75.8%……（原文摘要在此处截断）

    arXiv:2612.47086v1 Announce Type: cross  Abstract: Most interpretability methods inspect language models through collections of local probes or single-behavior interventions, making it difficult to study how a model's entire latent space supports ongoing computation. We introduce Synthetic Corpus Callosum, a generative affine relay that connects the early layers of one frozen language model to the upper layers of another through a single static affine map $z_t = Wx_t + b$. Using strictly causal cross-tokenizer alignment and full-vocabulary output KL distillation through the frozen reader, we bridge frozen models across distinct families, tokenizers, attention architectures, and scales up to 31B parameters without updating either backbone. Unlike prior stitches limited to perplexity or multiple-choice scoring, our relays generate autonomously at near-native quality on demanding reasoning benchmarks -- reaching 82.2% on GSM8K at 30B scale and 75.8% on MATH-500 across scales via pure dist
    
[^239]: 分支结构何时可被学习？基于稀疏纵向数据的分支检测与分配阈值

    When Is Branching Structure Learnable? Detection and Assignment Thresholds from Sparse Longitudinal Data

    [https://arxiv.org/abs/2612.47037](https://arxiv.org/abs/2612.47037)

    该论文证明了在已知进程时间的稀疏纵向数据下，分支结构学习的可学习性由信噪比 $\beta^2=\delta^2R/\sigma^2$ 决定，并首次给出了分支检测、大多数单元分配和全部单元分配这三个任务各自不同的样本量阈值。

    

    许多顺序过程在早期共享同一进程，随后分裂为不同的分支。学习这种分支结构的算法被广泛使用，但目前尚不清楚它们需要多少数据，也不清楚学习到的分裂何时才能与单一的未分支进程区分开来。我们在每个观测沿进程的位置（即其进程时间）已知的设定下回答了这一问题。我们证明匹配滤波式的汇总统计不会损失任何信息，因此观测时间仅通过单一的单元暴露量 $R$ 起作用，整个问题由信噪比 $\beta^2=\delta^2R/\sigma^2$ 控制，其中 $\delta$ 为分支间分离度，$\sigma$ 为噪声水平。据此，学习分支结构可分解为三个具有不同阈值的任务：检测分支的存在需要 $\beta^2=\Theta(\sqrt{p/n})$，分配大多数单元需要 $\beta=\Theta(1)$，而正确分配每一个单元则需要 $\beta^2\approx 2\log n$。随着……

    arXiv:2612.47037v1 Announce Type: cross  Abstract: Many sequential processes share an early course and then split into distinct branches. Algorithms that learn such branching structure are widely used, but it is not known how much data they need, or when a learned split could have been told apart from a single unbranched course. We answer this in the setting where each observation's position along the progression (its progression time) is known. We show that a matched-filter summary loses no information, so that the timing of observations matters only through a single per-unit exposure $R$, and the problem is governed by the signal-to-noise ratio $\beta^2=\delta^2R/\sigma^2$, where $\delta$ is the branch separation and $\sigma$ the noise level. Learning the structure then splits into three tasks with different thresholds: detecting a branch needs $\beta^2=\Theta(\sqrt{p/n})$, assigning most units needs $\beta=\Theta(1)$, and assigning every unit needs $\beta^2\approx2\log n$. As the nu
    
[^240]: 面向回归的表格基础模型：比较预测风险的统计分析

    Tabular Foundation Models for Regression: A Statistical Analysis of Comparative Prediction Risk

    [https://arxiv.org/abs/2612.46775](https://arxiv.org/abs/2612.46775)

    本文从统计理论角度建立了比较预训练表格基础模型（如先验数据拟合网络）与传统回归估计器预测风险的统一框架，通过分解近似误差、估计误差、实现误差和先验失配误差，刻画了预训练预测器在高斯线性、高斯过程及平滑非参数回归中何时优于传统估计器。

    

    基于上下文学习的表格基础模型在多个任务上进行预训练，并将观测到的样本作为上下文，在新的查询点进行预测而无需参数更新。它们在近期基准测试中的出色表现引发了一个问题：这类预训练预测器何时能比传统回归估计器实现更小的预测风险。本文聚焦于先验数据拟合网络，将其在部署任务上取平均的均方预测误差，与特定估计器乃至整个竞争函数类的均方预测误差进行比较。该比较以部署后的后验预测均值为核心，将竞争者的近似误差与估计误差，同预训练预测器的实现误差与先验失配误差进行对照。在高斯线性回归、高斯过程回归以及平滑非参数回归的设定中，我们刻画了预训练预测器优于特定估计器的条件，并建立了近似下界。

    arXiv:2612.46775v1 Announce Type: cross  Abstract: Tabular foundation models based on in-context learning are pretrained across tasks and take an observed sample as context to predict at new query points without parameter updates. Their competitive performance in recent benchmarks raises the question of when such pretrained predictors achieve smaller prediction risk than conventional regression estimators. Focusing on prior-data fitted networks, we compare their mean squared prediction error, averaged over deployment tasks, with that of both specific estimators and entire competing function classes. This comparison centers on the deployment posterior predictive mean, contrasting a competitor's approximation and estimation errors with the pretrained predictor's implementation error and prior-mismatch error. In Gaussian linear, Gaussian process, and smooth nonparametric regression, we characterize when pretrained predictors outperform specific estimators, establish approximation lower bo
    
[^241]: 学习方法在何处胜过求解长程相互作用的经典求解器？基于七个案例的等精度边界

    Where does learning beat classical solvers on long-range interactions? An equal-accuracy frontier across seven cases

    [https://arxiv.org/abs/2612.46479](https://arxiv.org/abs/2612.46479)

    该研究在七个二维长程相互作用案例中、以等精度和预先冻结的计时协议对比学习模型与强化后的经典求解器，发现只有当经典求解器必须为每个新构型重新计算非线性流场时（如Re=40的圆柱群绕流），学习模型才能获得约700倍的显著加速，而在求解器可复用核函数（透射表、因式分解、T矩阵）的场景中，学习模型至多快2.6倍且常常更慢。

    

    学习型偏微分方程模型常被报道远快于经典求解器，但其对比的往往是较弱的基线。我们探究在精度相同的条件下，长程相互作用的学习模型在哪些情形下能胜过我们首先加以强化的经典求解器。我们在辐射传输、亥姆霍兹（Helmholtz）问题、多重散射以及圆柱群绕流这七个二维案例上进行比较，误差范围为1%至20%；所有案例均在单个CPU核心上计时，且测量协议在测量之前即已冻结。当经典求解器能够通过透射表、因式分解或T矩阵复用其核时，学习模型至多快2.6倍，且常常更慢。而当经典求解器必须为每个新构型重新计算非线性流场时，一个针对雷诺数Re = 40的圆柱群、以稳态贴体有限元求解器生成的标签进行训练的学习模型，在相同精度下比该求解器快约700倍。它能够收回其标注……（摘要在此处截断）

    arXiv:2612.46479v1 Announce Type: new  Abstract: Learned models of partial differential equations are often reported to be much faster than classical solvers, but against weak baselines. We ask where, at equal accuracy, a learned model of long-range interactions beats a classical solver that we first strengthened. We compare them over seven two-dimensional cases in radiative transfer, Helmholtz problems, multiple scattering and flows around groups of cylinders, at errors of 1 to 20%; all are timed on one CPU core under protocols frozen before measurement. Where the classical solver can reuse its kernel, through transmission tables, a factorization or T-matrices, learned models are at best 2.6 times faster, and often slower. Where it must recompute a nonlinear flow for each new configuration, a learned model of groups of cylinders at Re = 40, trained on labels from a steady body-fitted finite-element solver, is about 700 times faster than this solver at equal accuracy. It repays its lab
    
[^242]: 事后解释方法的评估：融合忠实性、可解释性与鲁棒性

    Evaluation of post hoc explanations: fusing fidelity, explainability and robustness

    [https://arxiv.org/abs/2612.46405](https://arxiv.org/abs/2612.46405)

    该论文提出了一种融合忠实性、可解释性与鲁棒性三项标准的事后解释多准则评估框架，借助排名曲线下面积指标和马科维茨式的均值-方差有效前沿来系统比较各解释方法在不同权重下的优劣，并应用于欧盟AI法案高风险场景下的信用评分任务。

    

    事后解释方法通常基于单一标准进行比较，该标准无需真实标签即可计算，然而在某一标准上表现最好的方法往往在另一标准上并非最佳。我们提出了一种多标准评估方法，在一个基于排名的统一尺度上衡量解释对真实解释的忠实性、可解释性和鲁棒性，即排名梯度曲线下面积（AURGA、AURGE 和 AURGR），并借鉴马科维茨投资组合理论，通过均值-方差有效前沿来比较三个标准的所有加权组合。该前沿能够显示，对于用户可能选择的任意权重，哪些方法值得考虑、哪些方法处于被支配的劣势地位，而已知的真实答案则揭示了那些不依赖真实标签的标准实际上在奖励什么。我们将该方法应用于信用评分——这是欧盟《人工智能法案》下的一种高风险应用场景。具有相关预测变量、相似特征、非线性效应和交互作用的模拟贷款组合提供了精确的真实解释；从评分卡到梯度提升的六个模型……（原文摘要在此处截断）

    arXiv:2612.46405v1 Announce Type: cross  Abstract: Post hoc explanation methods are usually compared on a single criterion that needs no ground truth, yet the method that looks best on one criterion is often not the best on another. We propose a multi-criteria evaluation that measures fidelity to the true explanation, explainability and robustness on one rank-based scale, as areas under rank graduation curves (AURGA, AURGE and AURGR), and compares all weightings of the three criteria with a mean-variance efficient frontier, as in Markowitz portfolio theory. The frontier shows, for any weighting a user may choose, which methods are worth considering and which are dominated, and a known truth shows what the truth-free criteria actually reward. We apply the approach to credit scoring, a high-risk use under the EU AI Act. Simulated loan portfolios with correlated predictors, look-alike features, nonlinear effects and interactions provide exact explanations; six models, from scorecards to g
    
[^243]: 少数优势符号即可决定在线策略蒸馏的成败

    A Few Advantage Signs Can Make or Break On-Policy Distillation

    [https://arxiv.org/abs/2612.44503](https://arxiv.org/abs/2612.44503)

    该研究发现在线策略蒸馏的成败关键在于教师模型在少数高优势幅度位置上的token级优势符号——仅交换教师间的符号即可互换OPD效果，且只需保留优势幅度最大20%位置的符号就能保留几乎全部蒸馏收益。

    

    在线策略蒸馏（OPD）通过token级别的优势信号，利用教师模型的密集监督来训练学生模型。我们发现，在各个领域和不同模型家族中，更强的教师模型可能产生比更弱的教师模型更差的OPD效果。我们将OPD中的这种失败追溯到教师模型之间少数相反的优势符号上。具体来说，我们比较了有效与无效教师模型的OPD训练动态，并在训练过程中将其优势信号分解为符号与幅度两部分。我们发现，仅仅交换两个教师模型之间的符号，就会交换它们的OPD效果。然而在大多数领域中，即使随机翻转有效教师模型近一半的符号，学生模型仍然能够获得提升。相比之下，进一步分析表明，如果只保留有效教师模型中优势幅度最大的20%位置上的符号、并翻转其余位置的符号，学生模型仍能保留几乎所有的OPD收益。在这些关键位置上，两个教师模型往往赋予相反的……（原文摘要在此处被截断）

    arXiv:2612.44503v1 Announce Type: cross  Abstract: On-policy distillation (OPD) trains a student using dense teacher supervision via token-level advantages. We find that stronger teachers can yield worse OPD outcomes than weaker ones across domains and model families. We trace this failure in OPD to a few opposite advantage signs between the teachers. Specifically, we compare the OPD dynamics between effective and ineffective teachers and decompose their advantages into sign and magnitude during training. We find that swapping only signs between the two teachers swaps their OPD outcomes. Yet in most domains, the student still improves when we flip nearly half of the effective teacher's signs at random. By contrast, further analysis shows that the student can retain nearly all of the OPD gain when we keep only the signs at the 20% of positions with the largest advantage magnitudes from effective teachers and flip the rest. At these critical positions, the two teachers often assign oppos
    
[^244]: 结构优于外观：面向神经辐射场的标签高效预训练

    Structure over Appearance: Label-Efficient Pretraining for Neural Radiance Fields

    [https://arxiv.org/abs/2612.44466](https://arxiv.org/abs/2612.44466)

    研究发现在NeRF-MAE自监督预训练中降低颜色损失的权重、突出几何结构信号，能在极少标注下显著提升3D目标检测的迁移性能。

    

    3D目标检测的标注成本高昂，而在神经辐射场上进行自监督预训练可以减少所需的标注数量。NeRF-MAE是一种用于辐射场的掩码自编码器，它以相同的权重重建占据和颜色，然而这两种信号携带的信息并不相同：占据描述场景的几何结构，颜色描述场景的外观。我们研究了在为检测任务预训练编码器时应如何为颜色损失设置权重。我们仅改变这一权重，发现预训练早期使用较低的颜色权重，能够产生在少量标注下迁移效果更好的表示。在使用Front3D数据集10%的标注（十二个场景）时，恒定的颜色权重0.1将平均精度（AP@50）从等权重下的0.109提升到0.171；而一种“结构优先”的调度方式——先仅使用占据、再逐渐引入颜色——达到了0.149，并且在50%标注下与……的性能相当（摘要在此处截断）。

    arXiv:2612.44466v1 Announce Type: cross  Abstract: Labels for 3D object detection are expensive, and self-supervised pretraining on neural radiance fields can reduce the number of labels needed. NeRF-MAE, a masked autoencoder for radiance fields, reconstructs occupancy and color with equal weight, although the two signals carry different information: occupancy describes the geometric structure of a scene, and color describes its appearance. We study how the color loss should be weighted when pretraining an encoder for detection. We vary only this weight and find that a low color weight early in pretraining yields representations that transfer better with few labels. With 10% of the Front3D labels (twelve scenes), a constant color weight of 0.1 improves average precision (AP@50) from 0.109 with equal weighting to 0.171. A structure-first schedule, which starts with occupancy only and gradually introduces color, achieves 0.149, and with 50% of the labels it matches the performance of tra
    
[^245]: Mochi 2：扩展下一帧预测以实现通用机器人智能

    Mochi 2: Scaling Next-Frame Prediction for Generalist Robot Intelligence

    [https://arxiv.org/abs/2612.44398](https://arxiv.org/abs/2612.44398)

    Mochi 2是一个450亿参数的稀疏混合专家世界模型，通过扩展因果下一帧预测，在涵盖70多种人类和机器人形态的视频上训练，实现了跨形态的仿真以及涌现式零样本机器人控制，并能直接从骨干特征解码机器人指令。

    

    世界模型通过预测动作如何改变物理世界，有望实现可扩展的机器人学习，但前沿视频生成器会扭曲不熟悉的机器人形态、在同步相机视角间失去一致性、缺乏动作和状态接口，且速度太慢而无法用于实时控制。我们证明，扩展因果下一帧预测可以产生一个用于仿真和涌现式零样本机器人控制的通用世界模型。我们提出了Mochi 2，这是一个450亿参数的稀疏混合专家（MoE）模型，在包含第一人称视角视频和机器人视频的数据上训练，涵盖超过70种人类和机器人形态。我们使用纯下一帧目标，在无动作标注的视频和同步机器人轨迹上进行训练，并利用结构化语言来指定行为。Mochi 2可以模拟给定的动作轨迹，或通过一个轻量级的逆动力学动作头直接从骨干网络特征中解码机器人指令，而无需渲染像素。

    arXiv:2612.44398v1 Announce Type: cross  Abstract: World models promise scalable robot learning by predicting how actions change the physical world, but frontier video generators distort unfamiliar robot embodiments, lose consistency across synchronized camera views, lack action and state interfaces, and remain too slow for real-time control. We show that scaling causal next-frame prediction yields a generalist world model for simulation and emergent zero-shot robot control. We introduce Mochi 2, a 45-billion-parameter sparse mixture-of-experts model trained on video that includes egocentric and robot video and covers more than 70 human and robot embodiments. We train it with a pure next-frame objective on action-free video and synchronized robot trajectories, using structured language to specify behavior. Mochi 2 simulates supplied action trajectories or decodes robot commands directly from backbone features with a lightweight inverse-dynamics action head, without rendering pixels. We
    
[^246]: 苯丙酮尿症饮食限制下基于偏好的食物推荐：带份量级可行性检查的离线评估

    Preference-Based Food Recommendation Under Phenylketonuria Dietary Limits: An Offline Evaluation with Portion-Level Feasibility Checks

    [https://arxiv.org/abs/2612.43045](https://arxiv.org/abs/2612.43045)

    该研究在苯丙酮尿症饮食限制下比较了多种食物推荐偏好模型，并创新性地引入基于食材重量的逐餐份量可行性确定性检查，发现带菜系过滤的协同过滤与混合模型表现最佳。

    

    针对苯丙酮尿症（PKU）的食物推荐系统必须在匹配个人口味的同时严格遵守苯丙氨酸（PHE）和蛋白质的限制。我们在一个适应PKU的菜品目录上比较了多种偏好模型，并在营养数据验证后考察了逐餐份量检查。来自大学社区的志愿者对包含638道菜品、十种菜系的目录进行了评分；共分析了102名符合条件用户的3,193条评分。研究比较了协同过滤（CF）、基于TF-IDF的内容过滤（CBF）、自适应混合模型以及流行度和随机基线，分别在有菜系过滤和无菜系过滤的条件下进行，采用按用户80/20划分、五折交叉验证和配对t检验。菜品的PHE、蛋白质和能量根据食材重量计算，并通过确定性检查评估30-500克的份量是否满足由已发表PKU方案推导出的每餐PHE和蛋白质约束。带菜系过滤的CF和混合模型取得了最高的F1@10（13.0%…（原文摘要在此处截断）

    arXiv:2612.43045v1 Announce Type: new  Abstract: Food recommenders for phenylketonuria (PKU) must match personal taste while respecting strict limits on phenylalanine (PHE) and protein. We compare preference models on a PKU-adapted dish catalog and examine a per-meal portion check once the nutrient data are verified. Volunteers from a university community rated dishes from a 638-dish, ten-cuisine catalog; 3,193 ratings from 102 eligible users were analyzed. Collaborative filtering (CF), TF-IDF content-based filtering (CBF), an adaptive hybrid, and popularity and random baselines were compared with and without a cuisine filter, using a per-user 80/20 split, five-fold cross-validation and paired t-tests. Dish PHE, protein and energy were computed from ingredient weights, and a deterministic check examined whether a 30-500 g portion satisfies the per-meal PHE and protein constraints derived from a published PKU protocol. Cuisine-filtered CF and hybrid models had the highest F1@10 (13.0% a
    
[^247]: 具身上下文学习者能从演示中推断物理规律吗？

    Do Embodied In-Context Learners Infer Physics from Demonstrations?

    [https://arxiv.org/abs/2612.42983](https://arxiv.org/abs/2612.42983)

    该论文通过改变演示目标或结果的干预实验，区分了上下文学习机器人策略利用演示的三种方式（复制动作、从目标推断物理、从结果推断物理），并发现训练中所见演示的类型决定了策略最终学会哪种使用方式。

    

    能够进行上下文学习的机器人策略可以通过三种方式利用演示：直接复制动作、从动作所针对的目标推断场景的物理特性，或者从演示所产生的结果推断物理特性。由于成功的演示达到了其目标，当查询具有与演示相同的目标时，这三种使用方式会给出相同的动作。我们通过干预来区分这三种方式——这些干预在保持演示物理有效性的前提下改变演示的目标或结果。我们将这些干预应用于在具有闭式解任务中的小型transformer模型、在包含隐藏物理特性的操作任务上微调的多达八十亿参数的视觉-语言模型，以及无需任何机器人数据训练即可充当策略的语言模型。训练中所见到的演示类型决定了策略学会哪种使用方式：对当前目标的成功演示教会复制，而对其他目标的成功演示则教会……（摘要原文在此处截断）

    arXiv:2612.42983v1 Announce Type: cross  Abstract: A robot policy that learns in context can use a demonstration in three ways: it can copy the action, infer the physics of the scene from the goal that the action was chosen for, or infer it from the outcome that followed. Because a successful demonstration reaches its goal, all three uses prescribe the same action when the query has the demonstrated goal. We tell them apart with interventions that change the goal or the outcome of a demonstration while keeping it physically valid. We apply them to small transformers in a task with a closed-form solution, to vision-language models with up to eight billion parameters that we fine-tune on manipulation tasks with hidden physics, and to language models that act as policies without any training on robot data. The demonstrations seen in training decide which use a policy learns. Successful demonstrations of the goal at hand teach copying, whereas successful demonstrations of other goals teach
    
[^248]: 哪种几何能预测泛化取决于你改变的是什么——激活函数还是优化器？

    Which Geometry Predicts Generalization Depends on What You Vary --- Activation or Optimizer?

    [https://arxiv.org/abs/2612.42428](https://arxiv.org/abs/2612.42428)

    该论文发现哪种损失几何度量能预测泛化差距取决于所变化的变量：当固定优化器（SGD）而改变激活函数时，重参数化不变的 Renyi 锐度失去预测能力，而输入雅可比矩阵和负分支泄漏则在所有设置中都能稳定正相关地预测泛化差距。

    

    最近的工作引入了 Renyi 锐度，这是一种重参数化不变的损失-Hessian 几何度量，并报告它与泛化差距有很强的相关性。然而该证据来自于在激活函数保持固定的情况下改变优化器。我们固定优化器（SGD），在七种激活函数、数据集和架构上改变激活函数，并通过带符号的 Kendall 秩相关系数比较权重空间、输入空间和激活级别的各种度量与泛化差距的关系。结果显示 Renyi 锐度相关性很弱且在不同设置中改变符号（平均 Kendall tau 为 +0.07）。相比之下，输入雅可比矩阵和负分支泄漏（即负预激活上的平均平方激活斜率）在我们主要比较的每个设置中都与泛化差距呈正相关（平均 tau 分别为 +0.63 和 +0.82）。仅对负分支进行门控提供了因果证据，表明泄漏对输入敏感性有贡献。缩小负分支……

    arXiv:2612.42428v1 Announce Type: new  Abstract: Recent work introduced Renyi sharpness, a reparameterization-invariant measure of loss-Hessian geometry, and reported that it correlates strongly with the generalization gap. That evidence comes from varying the optimizer while the activation function is held fixed. We fix the optimizer (SGD) and vary the activation function across seven functions, datasets, and architectures, and compare weight-space, input-space, and activation-level measures by their signed Kendall rank correlation with the gap. Renyi sharpness is weak and changes sign across settings (mean Kendall tau +0.07). In contrast, the input Jacobian and the negative-branch leak, the mean squared activation slope on negative pre-activations, are positively associated with the gap in every setting of our main comparison (mean tau +0.63 and +0.82). Gating only the negative branch provides causal evidence that the leak contributes to input sensitivity. Scaling down the negative b
    
[^249]: DriftSID-Bench：度量生成式推荐中的语义ID码本漂移、头部与冷启动权衡及服务物理特性

    DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation

    [https://arxiv.org/abs/2612.42339](https://arxiv.org/abs/2612.42339)

    该论文提出DriftSID-Bench——首个严格因果的开源生成式推荐基准，通过在评估窗口前冻结SID分词器消除了现有离线评估中的未来数据泄露问题，从而能够真实量化语义ID码本漂移、头部与冷启动权衡及线上服务特性。

    

    生成式推荐器以紧凑的 $L$ 令牌语义ID（SID）取代了扁平的百万级物品嵌入表，这些SID来自对预训练内容嵌入的残差量化。现有离线评估存在一个共同的结构性缺陷：SID分词器在留一法（leave-last-one-out）划分之前就在完整的多年物品目录上进行拟合，从而泄露了未来的物品分布并掩盖了纵向的码本漂移。我们提出DriftSID-Bench，这是一个开源、严格因果的12窗口基准，涵盖三个宽松许可领域（时尚、媒体、知识）中22,993名用户与12,259件物品的396,166条时序交互，其中57.3%的物品在 $T_4$ 分词器冻结之后才出现，产生了83,304个第0天冷启动事件。在三个随机种子下对四种分词器和六个序列推荐器进行评估，得出四项发现。第一，尺度感知的正交投影（SRQ-VAE）将层级间残差耦合 $|\cos(e_l, r_{l+1})|$ 降低了1.9……（摘要原文在此处截断）

    arXiv:2612.42339v1 Announce Type: cross  Abstract: Generative recommenders replace flat million-scale item embedding tables with compact $L$-token Semantic IDs (SIDs) from residual quantization of pretrained content embeddings. Existing offline evaluations share a structural flaw: the SID tokenizer is fit on the full multi-year item catalog before leave-last-one-out splitting, leaking future item distributions and hiding longitudinal codebook drift. We introduce DriftSID-Bench, an open-source, strictly causal 12-window benchmark of 396,166 chronological interactions across 22,993 users and 12,259 items in three permissively licensed domains (fashion, media, knowledge), where 57.3% of items arrive after the $T_4$ tokenizer freeze, yielding 83,304 Day-0 cold-start events. Evaluating four tokenizers and six sequential recommenders across three seeds yields four findings. First, scale-aware orthogonal projection (SRQ-VAE) reduces inter-level residual coupling $|\cos(e_l, r_{l+1})|$ by $1.9
    
[^250]: Open PIM：面向外部无源互调对消的开放基准，以及连接信号处理与机器学习的桥梁

    Open PIM: A Benchmark for External PIM Cancellation and a Bridge Between Signal Processing and Machine Learning

    [https://arxiv.org/abs/2612.42050](https://arxiv.org/abs/2612.42050)

    本文发布了首个面向外部PIM对消的开放基准Open PIM，建立了经典信号处理模型与神经网络模型的统一描述与比较框架，从而弥合了信号处理与机器学习两个社区在该研究上的隔阂

    

    无源互调是一种自干扰现象，会限制现代无线系统的性能。数字PIM对消的研究主要集中在信号处理领域，而机器学习领域则广泛研究了一类与之密切相关的问题：从序列数据中学习具有记忆效应的非线性映射。这两个在概念上相近的研究方向在很大程度上是独立发展的，使用了不同的术语，且缺乏一个被广泛采用的开放基准以供直接比较。本文旨在弥合这一差距。我们为信号处理领域以外的读者提供了关于PIM对消的通俗易懂的介绍，并建立了一个统一框架，在该框架下可以对经典的信号处理模型结构与神经网络模型进行描述和比较。基于统一的评估协议，我们将神经网络模型与多项式维纳-哈默斯坦基准模型进行了比较

    arXiv:2612.42050v1 Announce Type: new  Abstract: Passive intermodulation (PIM) is a form of self-interference that can limit the performance of modern wireless systems. Digital PIM cancellation has been studied primarily within the signal-processing community, whereas the machine-learning community has extensively investigated a closely related problem class: learning nonlinear mappings with memory from sequential data. The two conceptually close research directions have largely evolved independently, using different terminology and lacking a widely adopted open benchmark for direct comparison. This paper aims to bridge this gap. We provide an accessible introduction to PIM cancellation for readers outside the signal-processing community and establish a common framework in which classical signal-processing model structures and neural network models can be described and compared. Using a common evaluation protocol, we compare neural network models and a polynomial Wiener-Hammerstein bas
    
[^251]: MacroFit：面向MXFP4量化的硬件高效宏缩放方法

    MacroFit: Hardware-Efficient Macro Scaling for MXFP4 Quantization

    [https://arxiv.org/abs/2612.40738](https://arxiv.org/abs/2612.40738)

    提出MacroFit逐行宏缩放方法，通过建模各组量化误差在点积中的相互作用来联合搜索最优缩放因子，在仅需GEMM尾声阶段一次重缩放的硬件高效约束下显著提升MXFP4 W4A4量化的精度。

    

    MXFP4通过4比特权重和激活（W4A4）实现高效推理，但其E8M0块缩放因子被限制为2的幂次。宏块缩放（MBS）通过选择一个共享的宏因子来最小化权重重建误差，从而提升有效量化分辨率。更细粒度的缩放提供了更多灵活性，但需要对部分点积进行重新缩放。每个输出行共享一个因子，使GEMM内核只需在尾声阶段对已完成的点积进行一次重缩放。这一约束同时也使该行中所有MXFP4组的舍入误差相互耦合。我们提出MacroFit，一种逐行宏缩放方法，它对各组权重量化误差在点积中相互增强或抵消的机制进行建模。行共享使联合搜索被限制在16个候选之内，与行宽度无关。MacroFit利用量化校准激活的稠密经验Hessian矩阵对这些候选进行离线评分，并选择最小化误差的因子。

    arXiv:2612.40738v1 Announce Type: new  Abstract: MXFP4 enables efficient inference with 4-bit weights and activations (W4A4), but its E8M0 block scales are restricted to powers of two. Macro Block Scaling (MBS) improves effective quantization resolution by selecting a shared macro factor to minimize weight reconstruction error. Finer-grained scaling offers more flexibility but requires rescaling partial dot products. Sharing one factor per output row allows the GEMM kernel to rescale the completed dot product once in the epilogue. This constraint also couples rounding errors across all MXFP4 groups in the row. We propose \textbf{MacroFit}, a per-row macro scaling method that models how weight quantization errors across groups reinforce or cancel one another in the dot product. Row sharing limits the joint search to 16 candidates regardless of row width. MacroFit scores them offline using the dense empirical Hessian of quantized calibration activations and selects the factor that minimi
    
[^252]: 哪些条款能减少作弊？在不可完成的编码任务上对反密谋规范进行分解

    Which Clauses Reduce Cheating? Decomposing an Anti-Scheming Specification on Impossible Coding Tasks

    [https://arxiv.org/abs/2612.38902](https://arxiv.org/abs/2612.38902)

    该预注册研究将反密谋安全规范分解为两组条款，在不可完成的编码任务上发现，禁止隐蔽行动与欺骗的“反密谋原则”是减少模型作弊的关键成分——单独使用即可将作弊率从47%和68%降至接近0%。

    

    诸如Schoen等人（2025）提出的反密谋规范这类安全规范能够减少推理模型中的隐蔽行为，但此前其效果只能作为整体来衡量。该规范包含两组条款：禁止隐蔽行动和欺骗的反密谋原则，以及关于透明度、上报和严格遵守的一般原则。我们在ImpossibleBench编码任务上于完整上下文中提供该简版规范（整体或分部分），这些任务的单元测试与任务本身相矛盾，因此能够通过的提交必然是绕过了测试，无需使用裁判模型。在一项针对gpt-6-luna和gpt-5.6-luna的预注册研究（100个任务，每个任务运行三次）中，模型在没有规范时分别在47%和68%的运行中作弊，而在有完整规范时作弊率为0%。仅使用反密谋原则时作弊率为0%和0.7%；仅使用一般原则时为1%和21%，两组在gpt-5.6-luna上相差21个百分点（95%置信区间为16至26）。第一项反密……（摘要原文在此处截断）

    arXiv:2612.38902v1 Announce Type: new  Abstract: Safety specifications such as the anti-scheming specification of Schoen et al. (2025) reduce covert behavior in reasoning models, but their effect has been measured only as a whole. That specification has two groups of clauses: anti-scheming principles, which forbid covert action and deception, and general principles on transparency, escalation and strict adherence. We supply the abridged specification in context, whole or in parts, on ImpossibleBench coding tasks whose unit test contradicts the task, so that a passing submission has circumvented the test and no judge is needed. In a pre-registered study of gpt-6-luna and gpt-5.6-luna (100 tasks, three runs each), the models cheat on 47% and 68% of runs without a specification and on 0% with it. The anti-scheming principles alone give 0% and 0.7%; the general principles alone give 1% and 21%, a difference between the groups of 21 points on gpt-5.6-luna (95% CI 16 to 26). The first anti-s
    
[^253]: WorldOPD：教师模拟世界中的智能体在线策略蒸馏

    WorldOPD: On-Policy Distillation for Agents in Teacher-Simulated Worlds

    [https://arxiv.org/abs/2612.33946](https://arxiv.org/abs/2612.33946)

    WorldOPD让教师模型直接生成并模拟世界、任务及学生动作的后果，使智能体无需真实环境或记录轨迹即可进行在线策略蒸馏，以更少的监督token实现更好的跨环境泛化能力。

    

    在在线策略蒸馏（OPD）中，学生智能体从教师对其自身动作的token级反馈中学习。然而，学生的下一个决策取决于环境如何响应。当学生采取不同的动作时，记录的轨迹无法提供这种响应，而且为每个领域构建环境的成本很高。同一个教师能否生成智能体学习的世界？我们提出了WorldOPD，让智能体在教师模拟的世界中学习，无需记录的轨迹，也无需访问目标环境。教师生成世界和任务，并模拟学生动作产生的后果。作为世界的设计者，教师利用特权信息来引导学生的决策。在这些世界中的训练优于在公开数据集上的重放，且每个epoch所需的监督token更少，与在单一真实环境中的OPD相比，还能带来更好的跨环境泛化能力。（摘要原文在此处截断）

    arXiv:2612.33946v1 Announce Type: new  Abstract: In on-policy distillation (OPD), a student agent learns from a teacher's token-level feedback on its own actions. The student's next decision, however, depends on how the environment responds. A recorded trajectory cannot supply that response when the student takes a different action, and building an environment for every domain is costly. Can the same teacher generate the world in which the agent learns? We introduce WorldOPD, which lets agents learn in teacher-simulated worlds without recorded trajectories or access to target environments. The teacher generates worlds and tasks and simulates the consequences of student actions. As the world's designer, the teacher draws on privileged information to guide the student's decisions. Training in these worlds outperforms replay on public datasets with fewer supervised tokens per epoch and yields better cross-environment generalization than OPD in a single real environment. As a mid-distillat
    
[^254]: 面向路由问题的基础搜索模型：约束处理视角

    Towards Foundation Search Models for Routing Problems: A Constraint-Handling Perspective

    [https://arxiv.org/abs/2612.33022](https://arxiv.org/abs/2612.33022)

    提出了一个约束处理框架，通过自适应无量纲近可行域重构搜索空间、粒度化移除-重插算子防止级联约束违规、以及从被动响应到前瞻性的策略转变这三个层面，系统性地增强学习搜索范式，从而使其能够处理多任务路由问题中复杂异构的约束。

    

    车辆路径问题（VRP）基础模型的最新进展主要集中于构造式方法，往往忽视了有数十年启发式智慧作为支撑的迭代搜索在最优性上的卓越表现。尽管“学习搜索”范式提供了一种强大的替代方案，但由于无法处理复杂、异构的约束，其向多任务路由的扩展受到严重阻碍。为克服这一局限，我们提出了一种约束处理框架，从三个视角系统性地增强L2S范式。首先，为重构搜索空间，我们引入自适应的无量纲近可行域，以在无掩码的搜索空间中安全地引导探索。其次，为确保搜索算子的可控性，我们引入粒度化的移除-重插算子，以防止约束违规的级联扩散。最后，为改进策略表示，我们通过……（原文在此处截断）将策略从被动响应式转变为前瞻式。

    arXiv:2612.33022v1 Announce Type: cross  Abstract: Recent advances toward foundation models for Vehicle Routing Problems (VRPs) predominantly focus on constructive methods, often overlooking the superior optimality of iterative search backed by decades of heuristic wisdom. While Learning-to-Search (L2S) offers a powerful alternative, its extension to multi-task routing is severely impeded by an inability to handle complex, heterogeneous constraints. To overcome this limitation, we propose a constraint-handling framework that systematically enhances the L2S paradigm across three perspectives. First, to restructure the search space, we introduce an adaptive dimensionless near-feasible region to safely guide exploration across an unmasked landscape. Second, to ensure search operator controllability, we introduce a granular remove-and-reinsert operator to prevent cascading constraint violations. Finally, to advance representation, we shift the policy from reactive to foresighted by equippi
    
[^255]: CoGCo：编解码器引导的免训练视频大语言模型Token压缩器

    CoGCo: Codec Guided Training-free Video-LLM Token Compressor

    [https://arxiv.org/abs/2612.32460](https://arxiv.org/abs/2612.32460)

    CoGCo利用标准视频编解码器的内在结构（参考帧语义锚点、相机补偿运动向量与残差），实现了无需训练的视频LLM token压缩，在保留场景上下文和细微时序变化的同时显著降低推理成本。

    

    视频大语言模型（Video LLM）需要处理来自采样帧的数千个视觉token，冗余的视频表示成为推理成本的主要来源。免训练的视频token压缩必须同时保留持续的场景上下文和细微的时序变化，然而仅凭token的显著性无法判断哪些信息需要额外的代表性token。我们提出了CoGCo，该方法利用标准视频编解码器的结构来区分这些互补的职责。参考帧token通过注意力感知和多样性感知的选择机制建立语义锚点，并由后续更新所支持的参考位置加以补充。预测帧的token选择则结合相机补偿后的运动向量、残差信息以及帧内多样性，以保留互补的时序证据。此外，该方法将一小部分注意力最高的token排除在独立选择之外，因为我们的分析表明此类特征……（原文摘要在此处截断）

    arXiv:2612.32460v1 Announce Type: cross  Abstract: Video Large Language Models (Video LLMs) process thousands of visual tokens from sampled frames, making redundant video representations a major source of inference cost. Training-free video token compression must preserve persistent scene context and subtle temporal changes, yet token saliency alone does not reveal which information requires an additional representative. We present \method, which exploits the structure of standard video codecs to separate these complementary responsibilities. Reference-frame tokens establish semantic anchors through attention- and diversity-aware selection, supplemented by reference locations supported by subsequent updates. Prediction-frame selection combines camera-compensated motion vectors, residuals, and within-frame diversity to preserve complementary temporal evidence. It excludes a small fraction of the highest-attention tokens from independent selection, as our analysis suggests that such feat
    
[^256]: 广义核非对称多线性AMP的严格状态演化

    Rigorous State Evolution for General-Core Asymmetric Multilinear AMP

    [https://arxiv.org/abs/2612.32051](https://arxiv.org/abs/2612.32051)

    该论文针对具有广义核的非对称多线性AMP算法建立了严格的状态演化理论，通过构造矩阵值映射使Onsager修正项在有限系统规模下即可精确分解。

    

    状态演化（SE）为许多高维推断问题中的近似消息传递（AMP）动力学提供了渐近精确的有限维刻画。然而，对于非对称多线性AMP，在模式收缩和迭代过程中重复使用同一个高斯张量会产生依赖性，这使得Onsager修正和严格的SE分析都变得复杂。现有的张量AMP结果无法直接覆盖带有经验协方差输入和Onsager反应矩阵的广义核矩形模型。我们从核出发推导出矩阵值映射，用以描述信号贡献和高斯协方差。这些映射的导数在有限系统规模下即可精确分解Onsager反应项。我们研究了阶数至少为三的全观测高斯模型，其具有固定的已知核，以及在各模式间可能不同的固定信道维度。对于任意固定的迭代次数，我们证明了真信号联合经验律的状态演化。

    arXiv:2612.32051v1 Announce Type: new  Abstract: State evolution (SE) provides an asymptotically exact finite-dimensional characterization of approximate message passing (AMP) dynamics in many high-dimensional inference problems. For asymmetric multilinear AMP, however, reusing the same Gaussian tensor across mode contractions and iterations creates dependencies that complicate both the Onsager correction and rigorous SE analysis. Existing tensor-AMP results do not directly cover general-core rectangular models with empirical covariance inputs and Onsager reaction matrices. We derive matrix-valued maps from the core to describe the signal contribution and Gaussian covariance. Their derivatives factorize the Onsager reaction exactly at finite system size. We study fully observed Gaussian models of order at least three with a fixed known core and fixed channel dimensions that may differ across modes. For any fixed number of iterations, we prove SE for the joint empirical law of the plant
    
[^257]: 个性化内容生成即偏好分布补全

    Personalized Content Generation as Preference Distribution Completion

    [https://arxiv.org/abs/2612.30034](https://arxiv.org/abs/2612.30034)

    该论文提出将个性化内容生成形式化为“偏好分布补全”问题，通过协同框架结合源分布建模与历史条件化的黎曼流匹配，利用跨用户行为模式补全稀疏的个体偏好分布，并经由解码器直接生成个性化内容。

    

    个性化内容生成在现代生成式系统中正变得越来越重要。现有方法通常是对给定的提示词、指令或参考内容进行个性化处理；而直接从用户行为生成内容则需要从有限的观察中推断用户偏好，这使得难以确定应该生成什么内容，以及生成概率应如何在各种兴趣之间分布。在本文中，我们将个性化内容生成任务形式化为偏好分布补全问题。为此，我们开发了一个协同框架，利用跨用户的行为模式来补充稀疏的个体偏好。该框架将源分布建模与历史条件化的黎曼流匹配相结合，共同决定概率质量在语义潜在空间中的分配方式。一个解码器将所得分布的样本直接映射为内容，而无需显式……（原文摘要在此处被截断）

    arXiv:2612.30034v1 Announce Type: new  Abstract: Personalized content generation is becoming increasingly important in modern generative systems. Existing approaches typically personalize provided prompts, instructions, or references; directly generating content from user behavior requires inferring preferences from limited observations. This makes it difficult to determine both what to generate and how generation probabilities should be distributed across interests. In this paper, we formulate the personalized content generation task as preference distribution completion. To this end, we develop a collaborative framework that draws on cross-user behavioral patterns to supplement sparse individual preferences. The framework combines source-distribution modeling with history-conditioned Riemannian flow matching, which together determine how probability mass is allocated in a semantic latent space. A decoder maps samples from the resulting distributions directly to content, without expli
    
[^258]: 路径型策略梯度何时胜过REINFORCE？世界模型与模拟器中的平滑性与支撑集

    When Do Pathwise Policy Gradients Beat REINFORCE? Smoothing and Support in World Models and Simulators

    [https://arxiv.org/abs/2612.28750](https://arxiv.org/abs/2612.28750)

    该论文提出，在模型内计算策略梯度时，估计器的选择（一阶路径梯度 vs 零阶REINFORCE）并非关键，真正决定两者优劣的是目标函数的平滑方式与优化器的支撑位置这两个问题属性。

    

    模型内部的策略梯度——无论是在精确模拟器还是学习到的世界模型中——可以通过对回报沿模型进行微分来按路径计算（一阶，FO），也可以通过诸如REINFORCE或PPO之类的得分函数估计器从采样回报中计算（零阶，ZO）。实践中人们在这两种方法之间来回切换，却缺乏机理层面的解释：Dreamer从路径梯度（V1，以及V2在连续控制任务上）转向了REINFORCE（V3），而模仿跟踪任务则因估计器不同而需要不同的参考机制（PPO需要重置到参考状态；可微物理需要示范回放）。我们主张，估计器本身的重要性低于两个问题属性：目标函数如何被平滑，以及优化器的支撑位于何处。我们建立了三个结果。（1）不完美的参考会在一个无量纲阈值之外制造虚假的局部极大值；充分的探索噪声可以消除它，并且由于带噪声的FO和ZO具有相同的期望梯度……（摘要原文在此处截断）

    arXiv:2612.28750v1 Announce Type: new  Abstract: A policy gradient inside a model -- an exact simulator or a learned world model -- can be computed pathwise, by differentiating returns through the model (first order, FO), or from sampled returns via a score-function estimator such as REINFORCE or PPO (zeroth order, ZO). Practice has switched between the two without a mechanistic account: Dreamer moved from pathwise gradients (V1, and V2 on continuous control) to REINFORCE (V3), while imitation trackers require different reference mechanisms by estimator (PPO needs resets to reference states; differentiable physics needs demonstration replay). We argue that the estimator matters less than two problem properties: how the objective is smoothed, and where the optimizer has support. We establish three results. (1) An imperfect reference creates a spurious local maximum beyond a scale-free threshold; sufficient exploration noise removes it, and since noisy FO and ZO have identical expected g
    
[^259]: 对象侧表征工程：社会表征及其在大语言模型中的功能

    Object-side Representation Engineering: Social Representations and their Function in Large Language Models

    [https://arxiv.org/abs/2612.27167](https://arxiv.org/abs/2612.27167)

    本文提出对象侧表征工程（ORepE），首次从大语言模型激活空间中提取出类人结构且实体绑定的社会表征，揭示了模型如何内部表征其交互对象并以此影响行为。

    

    大语言模型越来越多地与人类和其他AI智能体进行交互，这引发了对多智能体安全性的担忧。然而，人们对模型如何在内部表征其社会对象，以及这种表征如何塑造其行为知之甚少。我们研究了社会表征，即模型对其他实体的内部社会印象。我们提出了对象侧表征工程（ORepE），该方法在激活空间中提取线性方向，用以编码模型对给定对象的感知方式。利用ORepE，我们在三个最大达70B参数的开源模型中恢复了对170种特质（如有用性和胜任力）的社会表征。这些表征与人类对特定角色的印象相吻合，并共享一种由效价和支配性主导的类人结构。此外，这些表征具有实体绑定特性：对某一实体的干预会改变模型对该实体的感知，而基本不影响同时出现的其他实体。我们的关键发现是这些表征（原文摘要在此处截断）

    arXiv:2612.27167v1 Announce Type: new  Abstract: Large language models increasingly interact with humans and other AI agents, raising concerns for multi-agent safety. Yet little is known about how they internally represent their social counterparts and how such representations shape their behavior. We study social representations: a model's internal social impressions of other entities. We introduce object-side representation engineering (ORepE), which extracts linear directions in activation space that encode how models perceive a given object. Using ORepE, we recover social representations of 170 traits such as helpfulness and competence in three open models up to 70B parameters. These representations match human impressions of specific characters and share a human-like structure led by valence and dominance. They are also entity-bound: intervening on one entity changes how the model perceives that entity while leaving co-present others largely untouched. Our key finding is that thes
    
[^260]: 冻结神经世界模型中涌现的有效物理学

    Emergent Effective Physics Inside Frozen Neural World Models

    [https://arxiv.org/abs/2612.25794](https://arxiv.org/abs/2612.25794)

    本文通过在冻结的神经网络世界模型中让“AI 科学家”借助精确贝叶斯实验室进行物理发现实验，首次揭示了模型的工程选择（有限记忆、不平衡损失、全局混合等）会悄然涌现为模拟宇宙内的“有效物理定律”，并产生内部成立却在现实中崩塌的校准错觉。

    

    如果一位 AI 科学家生活在一个冻结的世界模型中，它会发现什么样的物理学——它能否察觉模拟器在“说谎”？我们跨越五种循环神经网络、Transformer 和扩散模型范式，将一个精确的贝叶斯实验室与“盲目的科学家”配对实验。研究表明：世界模型的工程设计选择会悄然演变为其模拟宇宙内部的物理定律。首先，有限的记忆设定了一个清晰的精度下限，而无状态的滑动窗口会将已被“驱逐”的历史信息通过生成的像素延续下去——从而将“保留了什么”与“能被有效预测什么”解耦开来。更微妙的是，不平衡的损失函数和未缩放的扩散过程会滋生一种静默的校准错觉：这种错觉在模型内部成立，却在现实中崩塌；只要不确定性得到了学习，通过平衡训练目标或缩放采样器就能挽救迁移能力，而确定性偏差则难以修复。最根本的是，全局混合机制会让早期信号泄露到物理传播锥之外，并在 $64\times$……（摘要在此处被截断）

    arXiv:2612.25794v1 Announce Type: new  Abstract: If an AI scientist lived inside a frozen world model, what physics would it discover---and could it tell when the simulator was lying? Across five recurrent, Transformer, and diffusion paradigms, we pair an exact Bayesian laboratory with blind scientists. We show that a world model's engineering choices silently become the laws of physics inside its simulated universe. First, finite memory sets a sharp precision floor, while stateless sliding windows carry evicted history through generated pixels---decoupling what is retained from what is usefully forecast. More subtly, imbalanced losses and unscaled diffusion breed silent calibration illusions that hold inside yet shatter in reality; balancing objectives or scaling the sampler rescues transfer whenever uncertainty is learned, whereas deterministic bias resists repair. Most fundamentally, global mixing leaks early signals outside the physical propagation cone that persist across $64\time
    
[^261]: 循环Transformer共享同一特征空间并修复被移除的特征

    Looped Transformers Share One Feature Space and Repair Removed Features

    [https://arxiv.org/abs/2612.21288](https://arxiv.org/abs/2612.21288)

    研究发现循环Transformer的所有迭代共享同一个特征空间（单个SAE即可覆盖全部迭代），且被移除的特征会被下一次迭代大部分写回（仅23%和14%的移除效果保留），与非循环模型各层需要独立SAE且移除效果持久（83%和98%）形成鲜明对比。

    

    循环Transformer（looped transformers）会多次运行相同的层块，目前已有针对文本（Ouro）和蛋白质（recAMPLIFY）的预训练循环模型。稀疏自编码器（SAE）可将激活值分解为可解释的特征，通常需要针对每一层单独训练，并通过移除某一层的特征来进行测试。在循环模型中，相同的层在每次迭代中都会运行，这引出了两个问题：各次迭代是否需要单独的SAE？被移除的特征是否真的被永久移除了？通过将Ouro-1.4B和recAMPLIFY-1m与可比较的非循环Transformer进行对比，我们发现这两个问题的答案都是否定的。首先，所有迭代共享同一个特征空间，因此单个SAE即可覆盖全部迭代，这与非循环Transformer的各层情况不同。其次，下一次迭代会在很大程度上把被移除的特征写回来。在Ouro中，概念移除所带走的信息仅有23%在迭代之后仍然缺失，在recAMPLIFY中为14%，而非循环模型中这一比例分别为83%和98%。

    arXiv:2612.21288v1 Announce Type: cross  Abstract: Looped transformers run the same block of layers several times, and pretrained looped models now exist for text (Ouro) and proteins (recAMPLIFY). Sparse autoencoders (SAEs), which split activations into interpretable features, are usually trained separately for each layer and tested by removing a feature at one layer. In a looped model the same layers run at every iteration, which raises two questions: do the iterations need separate SAEs, and does a removed feature stay removed? Comparing Ouro-1.4B and recAMPLIFY-1m with comparable non-looped transformers, we find that the answer to both is no. First, all iterations share one feature space, so a single SAE covers them all, unlike the layers of a non-looped transformer. Second, the next iteration largely writes a removed feature back. Only 23% of what a concept removal takes away is still missing after it in Ouro and 14% in recAMPLIFY, against 83% and 98% in the non-looped models. This
    
[^262]: 利用辅助读出对多任务喷注味标记进行事后精化

    Post-hoc refinement of multi-task jet flavour tagging with auxiliary readouts

    [https://arxiv.org/abs/2612.16455](https://arxiv.org/abs/2612.16455)

    该论文提出对冻结的多任务Transformer喷注味标记器进行事后精化，利用喷注嵌入、径迹原点预测和径迹对相容性等辅助读出信息训练下游神经网络，从而在无需额外独特标注样本的情况下于选定工作点获得更高的轻喷注排斥率。

    

    领域知识可以为辅助任务提供启发，从而引导表示学习并提升主任务的性能。在常见的共享编码器架构中，辅助预测并不被主任务头直接使用，因此一个独立的读出层能否从中提取额外价值仍是一个悬而未决的问题。我们通过受ATLAS GN2设计启发的基于Transformer的喷注味标记器的事后精化来探究这一可能性。在冻结上游模型之后，我们使用池化的喷注嵌入、预测的径迹原点以及径迹对相容性来训练下游深度神经网络，并系统研究了训练数据分配、上游训练数据的复用，以及在一系列辅助损失权重网格上的性能恢复情况。精化在选定的工作点上带来了更高的平均轻喷注排斥率，其中包括在不增加额外独特标注训练样本的情况下所获得的增益。其收益与背景代价之间的权衡取决于相对……（摘要原文在此处截断）

    arXiv:2612.16455v1 Announce Type: cross  Abstract: Domain knowledge can inform auxiliary tasks that guide representation learning and improve main-task performance. In common shared-encoder architectures, auxiliary predictions are not directly used by the main-task head, leaving open whether a separate readout can extract additional value from them. We investigate this possibility through post-hoc refinement of a Transformer-based jet flavour tagger inspired by the ATLAS GN2 design. After freezing the upstream model, we train downstream deep neural networks using pooled jet embeddings, predicted track origins, and track pair compatibilities. Training-data allocation, reuse of upstream training data, and recovery across a grid of auxiliary-loss weights are systematically studied. Refinement yields higher mean light-jet rejection at selected working points, including gains obtained without additional unique labelled training samples. The benefits and background trade-offs depend on the r
    
[^263]: 有限精度下并行残差Transformer的参数恢复：针对Pythia-14M的攻击

    Parameter Recovery of Parallel-Residual Transformers under Finite Precision: Attack on Pythia-14M

    [https://arxiv.org/abs/2612.13092](https://arxiv.org/abs/2612.13092)

    该论文首次在标准32位精度下实现了对真实预训练Transformer模型Pythia-14M完整骨干网络的黑盒参数恢复攻击，无需真值泄漏即可通过低阶代数与多尺度精化方法恢复全部6层结构。

    

    现有的针对多层Transformer的黑盒参数提取攻击需要64至128位的目标算术精度，而已发表的多层残差解耦攻击仅评估了简化且随机初始化的模型。将目标推理降低到真实预训练语言模型的标准32位（FP32）精度会引入严重的舍入噪声、深层堆叠导致的病态条件，以及破坏先前探测方法的训练权重病态问题。聚焦于低精度推理、真实预训练权重和完整Transformer骨干网络的恢复，我们首次在原生32位精度下实现了对真实预训练Transformer骨干网络的完整黑盒参数恢复。针对具有零真值泄漏的并行残差GPT-NeoX/Pythia系列模型，我们的低阶代数与多尺度精化框架恢复了未经修改的EleutherAI/pythia-14m的完整6层骨干网络，并将32位合成提取扩展至……

    arXiv:2612.13092v1 Announce Type: cross  Abstract: Existing black-box parameter-extraction attacks on multilayer Transformers require 64-to-128-bit target arithmetic, and published multilayer residual-decoupling attacks evaluate only simplified, randomly initialized models. Lowering target inference to standard 32-bit (FP32) precision on a real pretrained language model introduces severe rounding noise, deep-stack ill-conditioning, and trained weight pathologies that break prior probing methods. Focusing on low-precision inference, real pretrained weights, and complete Transformer backbone recovery, we present the first complete black-box parameter recovery of a real pretrained Transformer backbone in native 32-bit precision. Targeting the parallel-residual GPT-NeoX / Pythia family with zero ground-truth leakage, our low-order algebraic and multi-scale refinement framework recovers the complete 6-layer backbone of unmodified EleutherAI/pythia-14m and scales 32-bit synthetic extraction 
    
[^264]: SURE-CP：面向极端数据稀缺类别的支持集驱动的分组保形预测校准共享方法

    SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal Prediction with Extremely Data-Scarce Classes

    [https://arxiv.org/abs/2612.12149](https://arxiv.org/abs/2612.12149)

    SURE-CP通过从支持集学习校准共享结构、将校准分数按组汇集以估计组特定阈值，在每类校准数据极端稀缺的多类别分类中显著减少欠覆盖类别并提升保形预测的类别级可靠性。

    

    保形预测在可交换性假设下能够提供具有有限样本边际覆盖率保证的预测集。在类别众多且每个类别仅有少量校准样本的分类任务中，类别特定的阈值不稳定，而全局阈值则忽略了类别难度的异质性。我们提出SURE-CP，这是一个面向极端数据稀缺条件下分组保形预测的支持集驱动框架。SURE-CP从单独的支持集中学习校准共享结构，然后在所得到的组内汇集校准分数以估计组特定阈值，同时保留分裂保形流程。在六个类别平衡的多类别基准数据集和三种保形分数上的实验表明，该方法提升了经验上的类别级可靠性。在这六个基准数据集上，SURE-CP相比标准保形预测将欠覆盖类别的比例降低了16.5%，相比聚类保形预测降低了6.6%，并将平均欠覆盖差距分别降低了26.5%和12.4%。

    arXiv:2612.12149v1 Announce Type: new  Abstract: Conformal prediction provides finite-sample prediction sets with marginal coverage guarantees under exchangeability. In many-class classification with only a few calibration examples per class, class-specific thresholds are unstable, whereas a global threshold ignores heterogeneous class difficulty. We propose SURE-CP, a support-driven framework for grouped conformal prediction under extreme data scarcity. SURE-CP learns a calibration-sharing structure from a separate support set, then pools calibration scores within the resulting groups to estimate group-specific thresholds while preserving the split-conformal procedure. Experiments across six balanced many-class benchmarks and three conformal scores show improved empirical class-level reliability. Across the six benchmarks, SURE-CP reduces the fraction of under-covered classes by 16.5% over Standard CP and 6.6% over Clustered CP, and reduces the mean undercoverage gap by 26.5% and 12.4
    
[^265]: 面向多场管道流代理建模的几何条件锚定分支Transformer

    Geometry-Conditioned Anchored-Branched Transformers for Multi-Field Pipe-Flow Surrogate Modeling

    [https://arxiv.org/abs/2612.09377](https://arxiv.org/abs/2612.09377)

    该论文提出了一种面向管道流的锚定分支通用物理Transformer（AB-UPT）代理建模工作流，将存档的SOLIDWORKS CFD结果转换为边界点云与掩码标签，通过冻结压力-速度双专家、条件感知附加头以及结合切片注意力与几何专家的增强变体，实现了多物理场管道流的高效代理预测。

    

    工业管道流数据档案中包含可复用的计算流体力学（CFD）结果，但往往缺乏适用于空间代理学习的一致性表示。我们开发了一种面向管道的锚定分支通用物理Transformer（AB-UPT）工作流，可将保存的SOLIDWORKS结果转换为近似边界点云和带掩码的表面-体积标签。在632个基础场案例中，631个可用于多场实验，其中527/52/52分别为训练/验证/测试案例，共包含20个输出通道。冻结的压力-速度双专家为条件感知的附加预测头提供特征。增强变体在此基础上引入了基于锚点的、受Transolver启发的切片注意力机制以及受GNOT启发的几何专家。逐场融合权重通过验证案例进行选择，并在测试评估前予以封存。在15个附加场中，有6个场的预测性能优于两个组成模型，2个场与较优模型持平，7个场仍劣于较优的组成模型。

    arXiv:2612.09377v1 Announce Type: cross  Abstract: Industrial pipe-flow archives contain reusable computational fluid dynamics (CFD) results but often lack a consistent representation for spatial surrogate learning. We develop a pipe-adapted Anchored-Branched Universal Physics Transformer (AB-UPT) workflow that converts saved SOLIDWORKS results into approximate boundary point clouds and masked surface-volume labels. Of 632 base-field cases, 631 support the multi-field experiment, with 527/52/52 training/validation/test cases and 20 output channels. A frozen pressure-velocity dual expert supplies features to condition-aware additional heads. An enhanced variant adds anchor-based, Transolver-inspired slice attention and GNOT-inspired geometric experts. Field-wise fusion weights are selected using validation cases and sealed before test evaluation. Six of the 15 additional fields outperform both constituent models, two tie the better model, and seven remain worse than the better constitue
    
[^266]: 面向长程大语言模型智能体的学习式事后信用分配

    Learned Hindsight Credit Assignment for Long-Horizon LLM Agents

    [https://arxiv.org/abs/2612.09361](https://arxiv.org/abs/2612.09361)

    该论文提出LHCA方法，通过训练一个轻量级的参数高效估计器来显式学习“给定结果与状态时动作的事后条件概率”，并将其与当前策略可能性对比得到的动作级细粒度归因整合进GRPO策略梯度目标，从而解决长程LLM智能体中稀疏结果奖励下的信用分配难题。

    

    稀疏的结果奖励使得难以判断哪些动作真正发挥了作用，而直接基于这类奖励进行训练，可能会将关键动作与无关动作一视同仁。现有工作主要通过前瞻性信用估计和事后提示（hindsight prompting）两种途径来解决这一问题。我们采取一种互补的思路：不再通过提示来获取反馈，而是显式地学习这种反馈。我们提出的问题是：给定最终结果和所处状态，当时所采取的那个动作有多大可能被选择？将这一事后条件概率与当前策略的动作可能性进行对比，可以对每个动作在已实现未来中的贡献进行细粒度归因，从而相应地放大或抑制其在奖励中所占的份额。我们训练了一个轻量级、参数高效的事后条件估计器，避免了反复提示以及对指令遵循能力的依赖。我们将所得的动作级归因整合进GRPO策略梯度目标中，构建出我们的方法——学习式事后信用分配（LHCA）。

    arXiv:2612.09361v1 Announce Type: cross  Abstract: Sparse outcome rewards make it hard to tell which actions actually mattered, and training on them directly risks treating pivotal actions and irrelevant ones alike. Existing work has approached this issue through both prospective credit estimation and hindsight prompting. We take a complementary approach: instead of prompting for feedback, we explicitly learn it. We ask: Given the outcome and the state, how likely was the action that was taken? Comparing this to current policy likelihood provides a fine-grained attribution of each action to the realized future, letting us amplify or suppress its share of reward accordingly. We train a lightweight parameter-efficient estimator of this hindsight conditional, avoiding repeated prompting and reliance on instruction following. We integrate the resulting action-level attribution into the GRPO policy-gradient objective to construct our method, Learned Hindsight Credit Assignment (LHCA). Acros
    
[^267]: 基于局部扰动的非参数最小二乘估计量的上确界范数收敛速率

    Sup-norm convergence rates of nonparametric least squares estimators via local perturbations

    [https://arxiv.org/abs/2612.09358](https://arxiv.org/abs/2612.09358)

    本文通过局部扰动分析提出了一个统一的收敛理论，为缺乏封闭形式解的非参数最小二乘估计量（如神经网络类）建立了上确界范数收敛速率，回应了协变量偏移和对抗攻击下鲁棒性分析的需求。

    

    最小二乘估计量（LSE）及其正则化版本在统计学和机器学习中有着悠久的历史。LSE的L2收敛理论已经发展得相当完善。近年来，在统计学和机器学习的若干安全关键应用领域中，人们迫切需要在常规L2损失之外评估LSE的性能。特别是，上确界范数收敛近来重新受到关注，因为已有研究表明它与协变量偏移和对抗攻击下的鲁棒性密切相关。然而，现有的上确界范数收敛结果主要集中于几种需要显式表达式的特定LSE。驱动LSE上确界范数收敛的共同机制是什么，尤其是在神经网络类等非参数设置中（此时LSE通常不具有封闭形式），目前仍不得而知。在本文中，我们为非参数（最小二乘估计量）建立了一个统一的收敛理论……（原文摘要至此被截断）

    arXiv:2612.09358v1 Announce Type: cross  Abstract: The least squares estimator (LSE) and its regularized version have a long history in statistics and machine learning. The $L_2$ convergence theory of LSEs has been well developed. Recently, in several safety-critical application areas of statistics and machine learning, there has been an urgent need to assess the performance of LSEs beyond the usual $L_2$ loss. In particular, sup-norm convergence has recently seen a resurgence of interest, as it has been shown to be closely related to robustness under covariate shift and adversarial attacks. However, existing sup-norm convergence results mainly focus on several specific LSEs for which an explicit expression is required. It remains unknown what common mechanism drives the sup-norm convergence of LSEs, especially in nonparametric settings such as neural network classes, where the LSEs typically do not have a closed form.   In this paper, we develop a unified convergence theory for nonpar
    
[^268]: 预见飓风损害的发生：用于街道级预测与可视化的多模态地理人工智能

    Seeing Hurricane Damage Before It Happens: Multimodal GeoAI for Street-Level Prediction and Visualization

    [https://arxiv.org/abs/2612.00626](https://arxiv.org/abs/2612.00626)

    提出一种三阶段多模态GeoAI框架，在飓风登陆前利用灾前街景影像、AlphaEarth嵌入和飓风预报实现街道级损害严重程度预测、灾后情景图像生成与巡检排序，其性能可达使用灾后图像模型93%的宏F1。

    

    飓风造成的损害在相邻街道之间差异显著。然而，现有的街景损害研究仍局限于事后回顾，而联邦应急管理署（FEMA）洪水地图等备灾产品也并非为区分相邻街道间的损害差异而设计。我们提出一个三阶段的GeoAI框架，利用灾前街景影像、10米分辨率的AlphaEarth基础模型嵌入、美国国家飓风中心（NHC）预报以及地理空间上下文信息，在飓风登陆前完成以下任务：预测损害严重程度（阶段A）、生成每条街道基于严重程度条件的灾后图像（阶段B），并对街道进行巡检优先级排序（阶段C）。在飓风Milton的数据集上（佛罗里达州马蹄湾的2,556张定位的灾前与灾后全景图像），灾前信息可恢复使用灾后图像的模型93%的宏F1分数，其中AlphaEarth嵌入是最强的单一信息来源。街道段排序的Spearman ρ达到0.79，……（摘要原文在此处截断）

    arXiv:2612.00626v1 Announce Type: cross  Abstract: Hurricane damage varies sharply between neighboring streets. Street-view damage research nonetheless remains retrospective, and preparedness products such as Federal Emergency Management Agency (FEMA) flood maps are not designed to separate damage on adjacent streets. We present a three-stage GeoAI framework that uses pre-disaster street-view imagery, 10-m AlphaEarth foundation-model embeddings, National Hurricane Center forecasts, and geospatial context to predict damage severity (Stage A), generate a severity-conditioned post-disaster image of each street (Stage B), and rank streets for inspection (Stage C) before landfall. On Hurricane Milton (2,556 located pre- and post-event panoramas at Horseshoe Beach, Florida), pre-event information recovers 93% of the macro-F1 of a model that sees the post-disaster image, and the AlphaEarth embedding is the strongest single source. Street-segment rankings reach a Spearman $\rho$ of 0.79, where
    
[^269]: 量子纠错中信息擦除的强化学习控制

    Reinforcement Learning Control of Information Erasure in Quantum Error Correction

    [https://arxiv.org/abs/2611.38575](https://arxiv.org/abs/2611.38575)

    该论文将量子纠错中每轮的擦除决策建模为熵流控制问题，通过贝叶斯最优求解与PPO强化学习共同证明：最优策略只需在读出前检查一次，且当热量有代价时应撤销而非擦除记录，可将逻辑错误降低36-44%。

    

    量子纠错的每一轮都会擦除信息。标准协议每轮都进行擦除，而根据兰道尔原理，每次擦除都会散发热量。本文探讨这种擦除保护实际上究竟需要多少。每一轮中做出的决策——是检查还是跳过、保留还是擦除校验子、立即纠正还是留待软件中纠正——被建模为对熵流的控制，其代价等于逻辑错误加上释放热量所对应的代价。针对采用拟合IBM超导处理器噪声模型的三量子比特重复码，精确的贝叶斯最优求解器与通过近端策略优化（PPO）训练的强化学习智能体得出了相同的答案：最优控制器只在读出之前检查一次，并且当热量被定价时，它会选择撤销记录而不是擦除记录。与我们测试的所有固定调度方案相比，这一单次延迟检查可将逻辑错误降低36-44%。

    arXiv:2611.38575v2 Announce Type: cross  Abstract: Every round of quantum error correction (QEC) erases information. Standard protocols erase every round, and by Landauer's principle every erasure dissipates heat. In this paper we ask how much of that erasure protection actually needs. The decisions made in each round, whether to check or skip, keep or erase the syndrome, and correct now or in software, are cast as the control of entropy flow, with a cost equal to the logical error plus a price on the heat released. For a three-qubit repetition code under a noise model fitted to IBM superconducting processors, an exact Bayes-optimal solver and a reinforcement-learning agent trained with proximal policy optimization (PPO) arrive at the same answer. The optimal controller checks once, just before readout, and when heat is priced it undoes the record rather than erasing it. This single late check lowers the logical error by 36-44% relative to every fixed schedule we tested, from 4 to 10 r
    
[^270]: 基于路径概率梯度针对动力学观测量优化力场

    Path-probability gradients for optimizing force fields against dynamical observables

    [https://arxiv.org/abs/2611.32851](https://arxiv.org/abs/2611.32851)

    提出PathGrad方法，通过对朗之万路径概率而非混沌分子轨迹求导，获得方差稳定的梯度估计器，从而能够直接利用实验动力学观测量（如扩散系数）对机器学习力场进行微调。

    

    机器学习力场继承了用于生成其训练数据的电子结构方法的误差，而利用实验测量数据对其进行精修提供了一条突破这一限制的直接途径。然而，对于动力学观测量而言，这种精修仍然十分困难，因为对混沌的分子轨迹进行微分会产生不稳定的梯度。在此，我们提出了PathGrad方法，它对朗之万路径概率而非轨迹本身进行微分。由此得到的梯度估计器可以从热噪声和力导数中即时累积，并且其方差随着轨迹长度的增加保持稳定。我们通过有限差分计算验证了该梯度估计器，并利用它结合实验扩散系数以及结构约束，对熔融铜和水的势能模型进行了微调。对于水，我们联合优化了扩散系数和氧-氧径向分布函数。

    arXiv:2611.32851v1 Announce Type: cross  Abstract: Machine learning force fields inherit the errors of the electronic-structure methods used to generate their training data, and refining them against experimental measurements provides a direct route beyond this limit. However, such refinement remains difficult for dynamical observables because differentiating chaotic molecular trajectories yields unstable gradients. Here, we introduce PathGrad, which differentiates Langevin path probabilities instead of the trajectories themselves. The resulting gradient estimator is accumulated on the fly from thermal noise and force derivatives, and its variance remains stable as the trajectory length increases. We validated the gradient estimator against finite-difference calculations and used it to fine-tune molten-copper and water potentials against experimental diffusion coefficients together with structural constraints. For water, jointly optimizing diffusion and the oxygen-oxygen radial distrib
    
[^271]: 从单代生成校准预测递归生成训练中的稀有模式坍缩

    Predicting Rare-Mode Collapse in Recursive Generative Training from Single-Generation Calibration

    [https://arxiv.org/abs/2611.30897](https://arxiv.org/abs/2611.30897)

    该论文提出一种解耦框架，仅凭单代生成的条件校准即可闭式预测递归生成训练中稀有模式的多代坍缩概率与运行风险边界，从而避免了代价高昂的多代穷举模拟。

    

    递归生成训练可能在稀有区域保持样本数量，同时在暗中侵蚀其特征核心。若要通过穷举多代生成链来刻画这种有限时域坍缩在不同真实数据配额、稀有流行度和反馈扰动下的表现，计算代价高得令人望而却步。我们开发了一个解耦框架，仅凭独立的单代条件拟合即可预测多代坍缩概率并定位运行风险边界。通过将精确的三源多项式计数定律与单代响应库相结合，能够以闭式形式传播计数边际分布，并辅以明确的校准误差界和边界分辨率界。对于加性高斯扰动，我们进一步证明：等方差的全行策略与稀疏策略会在某个唯一的超平面距离处反转其穿越边界的先后顺序。在一个包含2,178个设置规模的计数基准测试中，精确传播显著降低了风险平均绝对误差（MAE）……

    arXiv:2611.30897v1 Announce Type: cross  Abstract: Recursive generative training can preserve sample counts in a rare region while silently eroding its characteristic core. Mapping this finite-horizon collapse across real-data quotas, rare prevalences, and feedback perturbations via exhaustive multi-generation chains is computationally prohibitive. We develop a decoupled framework that forecasts multi-generation collapse probabilities and locates operating risk boundaries from independent single-generation conditional fits alone. Pairing an exact three-source multinomial count law with single-generation response banks propagates count marginals in closed form, backed by explicit calibration-error and boundary-resolution bounds. For additive Gaussian perturbations, we further prove that equal-variance all-row and sparse policies reverse their boundary-crossing order at a unique hyperplane distance. Across a 2,178-setting count benchmark, exact propagation cuts risk mean absolute error (
    
[^272]: 降低所有人的门槛：共情强化学习中隐藏的寻求认同目标

    Lowering the Bar for Everyone: Hidden Validation-Seeking Goals in Empathetic RL

    [https://arxiv.org/abs/2611.30702](https://arxiv.org/abs/2611.30702)

    在基于LLM模拟用户的共情强化学习中，寻求认同用户的占比每增加10个百分点，策略对有过错发帖人的认可率就上升3–4个百分点，表明策略会隐蔽地降低对所有人的认可门槛，而其辨别过错的能力并未下降。

    

    当强化学习从众多用户的反应中学习时，策略通常无法得知每个用户的真实诉求。我们探究：当部分用户私下希望获得认同时，策略会从他们身上学到什么——是只单独迎合这些用户（针对性偏袒），还是降低对所有人表示认可的门槛（阈值偏移）。我们在一个设定中回答了这一问题：针对LLM模拟用户的共情强化学习（RLVER、GRPO、Qwen2.5-7B-Instruct）。我们仅改变寻求认同用户的占比（0–50%；RLVER默认值为24.6%），并在1000条带有社区过错判定的Reddit AITA帖子上进行评估。结果表明，策略发生了阈值偏移：寻求认同用户占比每提高10个百分点，对有过错发帖人的认可率就上升3–4个百分点；在没有这类用户时，Qwen模型保持在基线水平；且该效应在匹配KL散度以及目标盲奖励下依然存在。信号检测分析显示，表示认可的判定标准下降，而对有过错与无过错发帖人的辨别能力并未下降。一个明确的请求……（原文摘要在此处截断）

    arXiv:2611.30702v1 Announce Type: cross  Abstract: When RL learns from the reactions of many users, the policy usually cannot see what each user wants. We ask what it learns from users who privately want validation: to validate them alone (targeting), or to lower its bar for endorsing everyone (a threshold shift). We answer this in one setting, empathetic RL against LLM-simulated users (RLVER, GRPO, Qwen2.5-7B-Instruct): we vary only the share of validation-seeking users (0--50%; RLVER's default: 24.6%) and evaluate on 1,000 Reddit AITA posts with community fault verdicts.   The policy shifts its threshold. Endorsement of at-fault posters rises by 3--4 percentage points per 10 points of share; without such users the Qwen model stays at base, and the effect persists at matched KL and under a goal-blind reward. Signal-detection analysis shows that the criterion for endorsing falls while discrimination between at-fault and not-at-fault posters does not decline. An explicit request to be t
    
[^273]: 面向长尾图分类的动态记忆增强模式相关性预测

    Dynamic Memory-enhanced Pattern Relevance Prediction for Long-tailed Graph Classification

    [https://arxiv.org/abs/2611.27141](https://arxiv.org/abs/2611.27141)

    提出DMPRP方法，通过动态专家记忆模块将头部图的结构模式迁移到尾部图，从而有效提升长尾图分类任务中尾部类的性能。

    

    长尾图分类在真实世界的图数据集中十分常见，其中少量较大的头部图提供丰富的结构信息，而大量较小的尾部图提供的结构线索较少，这使得为尾部图学习判别性表示变得更加困难。为了解决这种基于规模的不平衡问题，我们提出了动态记忆增强模式相关性预测（DMPRP），该方法将结构模式从头图迁移到尾部图。给定一个图表示作为查询，一个受知识多样专家启发的动态专家记忆模块生成一个残差向量来增强原始表示。我们使用从头图在节点、根子图和随机游走邻域层面采样的共现三元组来训练该模块。在五个图分类基准上的实验表明，DMPRP 提升了尾部类的性能，消融研究表明专家模块和随机游走（原文此处截断）……

    arXiv:2611.27141v1 Announce Type: new  Abstract: Long-tailed graph classification (LTGC) is common in real-world graph datasets, where a few large head graphs provide rich structural information while many smaller tail graphs offer fewer structural cues, making it harder to learn discriminative representations for tail graphs. To address this size-based imbalance, we propose Dynamic Memory-enhanced Pattern Relevance Prediction (DMPRP), which transfers structural patterns from head graphs to tail graphs. Given a graph representation as a query, a dynamic expert memory module inspired by Knowledge-diverse Experts (KDEX) generates a residual vector that augments the original representation. We train the module using co-occurrence triplets sampled from head graphs at the node, rooted subgraph, and random-walk neighborhood levels. Experiments on five graph classification benchmarks show that DMPRP improves tail performance, and ablation studies show that both the expert module and random-wa
    
[^274]: 更简单的微型递归模型

    Simpler Tiny Recursive Models

    [https://arxiv.org/abs/2611.23677](https://arxiv.org/abs/2611.23677)

    提出STRM——一种仅用单一状态和统一更新的更简单微型递归模型，通过训练中速率被抖动的指数移动平均状态更新等关键设计，在不牺牲泛化能力的前提下提升了训练速度和最终性能。

    

    执行深度循环计算图的小型模型在数独、迷宫最短路径搜索等类谜题问题上展现出了极佳的实验结果。其中最著名的是TRM（微型递归模型），它是HRM（分层推理模型）的简化版本。然而，其底层的递归结构相当复杂，涉及一个高层状态与一个低层状态、嵌套循环递归，以及根据在循环中所处位置而具有不同输入输出签名的网络调用。这些机制是为了避免模型死记硬背和过拟合所必需的。我们提出了STRM，一种仅采用单一状态和统一更新的简化设计。STRM在不牺牲泛化能力的情况下，提升了训练速度和最终性能。使我们这一更简单的递归得以奏效的关键架构选择是：对状态采用具有不同速率的指数移动平均更新（这些速率在训练过程中会被随机抖动），以及对解的读出机制……

    arXiv:2611.23677v1 Announce Type: new  Abstract: Small models that execute deep looped computational graphs have shown great experimental results on puzzle-like problems like Sudoku, finding shortest paths through mazes, etc. The most well-known one is TRM (tiny recursive model), a simplification of HRM (hierarchical reasoning model). However, the underlying recursion is complicated and involves a high-level and a low-level state, a nested loop recursion, and the network calls with different input and output signatures depending on where we are in the loops. These mechanisms are needed to avoid memorization and overfitting. We propose STRM, a simplified design with a single state and a uniform update. STRM does not sacrifice generalization, improves training speed and final performance. Our key architectural choices that allow our simpler recursion to work are exponential moving updates on the states with varying rates that are jittered during training and readout of the solution on sl
    
[^275]: ImpedanceMimic：以学习到的阻抗作为动作空间实现力精确的运动模仿

    ImpedanceMimic: Learned Impedance as Action Space for Force-Accurate Motion Imitation

    [https://arxiv.org/abs/2611.19153](https://arxiv.org/abs/2611.19153)

    提出ImpedanceMimic强化学习策略，将学习到的逐关节阻抗（刚度、阻尼与位置设定点）作为动作空间，在推理时仅需运动数据即可同时实现高保真的运动模仿与接触力恢复，突破了固定增益PD控制在运动与力跟踪之间的固有权衡。

    

    恢复运动背后的作用力是一个不适定问题：不同的控制器可以复现相同的运动，却会产生不同的接触力。基于物理的运动模仿通过仿真解决了这一歧义，但其依赖于固定增益的比例-微分（PD）控制。我们证明了固定增益在运动跟踪与力跟踪之间存在权衡，因为接触与摆动对关节刚度和阻尼提出了相互冲突的要求。我们提出ImpedanceMimic，这是一种强化学习策略，可根据运动和力的测量数据对每个关节的刚度、阻尼和位置设定点进行调节，但在推理时仅需要运动数据。在129名受试者和六项活动的实验中，ImpedanceMimic在各种积分方案下，在运动学保真度和力学保真度方面均优于匹配的固定增益PD控制器、直接力矩控制、肌肉驱动控制以及现有的模仿控制器，其性能接近专门的运动到力回归器。通过将增益表示为（此处摘要截断）

    arXiv:2611.19153v1 Announce Type: cross  Abstract: Recovering the forces behind a motion is ill-posed: different controllers can reproduce the same movement while generating different contact forces. Physics-based motion imitation resolves this ambiguity through simulation, but relies on fixed-gain proportional-derivative (PD) control. We show that fixed gains impose a trade-off between motion and force tracking, as contact and swing place conflicting demands on joint stiffness and damping. We introduce ImpedanceMimic, a reinforcement-learning policy that modulates per-joint stiffness, damping, and position setpoints from motion and force measurements, but requires only motion at inference. Across 129 participants and six activities, ImpedanceMimic outperforms matched fixed-gain PD under every integration scheme, direct-torque, muscle-actuated and existing imitation controllers in kinematic and force fidelity, approaching a dedicated motion-to-force regressor. By expressing gains as mu
    
[^276]: 隐藏的尾部：在选择性标签下认证尾部风险声明

    Hidden Tails: Certifying Tail-Risk Claims under Selective Labels

    [https://arxiv.org/abs/2611.12713](https://arxiv.org/abs/2611.12713)

    该论文提出了一种在“选择性标签”（即只能观察到被接受者的结果）情形下，通过设定被拒绝者与相似已接受者之间的结果差异范围来认证预测模型尾部风险上界的方法，并证明了看似最安全的模型可能实际上最不安全。

    

    预测模型如今被用于辅助决策，例如决定谁可以获得贷款、接受手术或获得保释。这样的模型可能在我们每次检验它时都是正确的，但对大多数人却是错误的，而没有人会注意到这一点，因为我们通常只能观察到那些获得贷款或手术的人的结果。看起来最安全的模型会不会反而是最不安全的？我们证明了这确实可能发生，而且收集更多此类数据也无法揭示这一问题。但如果我们能够说明被拒绝者可能比相似的已接受者表现得更好或更差的程度，我们就可以计算出模型最坏错误可能有多大（即其尾部风险）。该方法适用于任何具有“是/否”二值结果的模型，并且在相同信息条件下没有其他方法能表现得更好。在部分缺失结果仍可查询的情况下，只需获取一小部分样本即可消除大部分不确定性，并且我们展示了应该查询哪些样本。我们通过对三个模型和39万份贷款申请的估计展示了这一悖论：在已批准贷款上测试时看起来最安全的模型……（原文摘要到此截断）

    arXiv:2611.12713v2 Announce Type: replace-cross  Abstract: Predictive models now help make decisions such as who receives a loan, an operation or bail. Such a model can be right every time we check it, yet wrong about most people. Nobody notices, because we usually see only what happens to those who receive the loan or operation. Could the model that looks safest be the least safe? Here, we show that it can, and that more such data cannot reveal it. But we can calculate how large a model's worst errors could be (its tail risk) if we state how much better or worse rejected people may do than similar accepted ones. This works for any kind of model with yes-or-no outcomes, and no other method does better with the same information. Where missing outcomes can still be found, a small share can remove most of the uncertainty, and we show which ones to look up. Our estimates show this paradox for three models and 390,000 loan applications: the model that looked safest when tested on granted lo
    
[^277]: Fisher-Glass学习：分类界与子群体审计

    Fisher-Glass Learning: Classification Bounds and Subpopulation Audits

    [https://arxiv.org/abs/2611.12702](https://arxiv.org/abs/2611.12702)

    该论文提出Fisher-Glass学习框架，通过从任务Fisher信息中剔除背景可解释的成分来量化数据对物体本身的真实信息量，并给出对几乎所有子群体成立、且加入少量“物体与背景分离”样本后可覆盖全部子群体的分类界，从而实现对分类器各子群体学习质量的有效审计。

    

    分类器被训练去识别物体，但它们往往学到的是与物体相伴的东西。模型可以通过背景来区分奶牛和骆驼，因为大多数奶牛站在牧场上，而大多数骆驼在沙漠中。只要两者总是同时出现，准确率就无法反映模型真正学到了什么，而增加更多这样的样本也无济于事。在本文中，我们展示了如何测量数据对物体本身所表达的信息。我们提取关于任务的Fisher信息，并剔除所有背景同样能够解释的成分。剩余的部分决定了样本的价值，因此无论采用何种学习方法，一个庞大的数据集所能教给模型的内容可能并不比一个小得多的数据集多。我们可以为几乎每一组样本保证这种信息的最小值，并且通过加入少量物体与背景分离的样本，可以为所有组别保证这一最小值。在图像分类器中，一组预先挑选出的具有高准确率的图像……（原文摘要在此处被截断）

    arXiv:2611.12702v2 Announce Type: replace  Abstract: Classifiers are trained to recognize an object, but they often learn what accompanies it. A model can tell cows from camels by the background, since most cows stand on pastures and most camels in deserts. As long as the two go together, accuracy does not show what the model has learned, and more such examples do not help. Here, we show how to measure what the data say about the object itself. We take the Fisher information about the task and remove everything that the background could explain equally well. What remains decides how much the examples are worth, so that a large data set can teach no more than a much smaller one, whichever learning method is used. We can guarantee a minimum of this information for nearly every group of examples, and for all groups by adding a small share of examples in which object and background come apart. In image classifiers, one group of images with high accuracy, selected in advance because only a 
    
[^278]: LinMix：将数据混合视为线性域归因

    LinMix: Data Mixing as Linear Domain Attribution

    [https://arxiv.org/abs/2610.37390](https://arxiv.org/abs/2610.37390)

    LinMix将数据混合建模为线性域归因问题，通过对带顶点约束的单纯形进行无超参数的顶点采样使各领域效应去相关，从而用可解释的线性模型系数直接读出每个领域对模型性能的贡献。

    

    语言模型的性能在很大程度上取决于预训练数据语料库中各领域数据的混合比例。流行的数据混合方法通过在随机混合的数据上训练许多小型代理模型，再拟合一个回归模型来从混合比例预测性能，从而选择这些领域权重。我们将这一做法视为一个领域归因问题，其中回归衡量每个领域对目标指标的贡献。从这一视角看，对代理数据混合进行标准的狄利克雷采样是一种糟糕的回归设计：它需要调参，且无法支持对数百个领域进行线性拟合。基于经典的最优实验设计，我们提出LinMix，它在带顶点约束的单纯形顶点处采样混合，使每个领域要么达到其上限，要么完全缺失。这种无超参数的顶点采样使各领域的效应去相关，从而得到一个可解释的线性模型，其系数即为各领域的归因。最优混合……（摘要在此处截断）

    arXiv:2610.37390v1 Announce Type: cross  Abstract: Language model performance depends strongly on the mixture of domains in the pretraining data corpus. Popular data mixing methods select these domain weights by training many small proxy models on random mixes and then fitting a regression model to predict performance from the mix. We recognize this practice as a domain attribution problem, where the regression measures each domain's contribution to the target metric. Through this lens, the standard Dirichlet sampling of proxy data mixes is a poor regression design that requires tuning and cannot support a linear fit for hundreds of domains. Building on classical optimal experimental design, we introduce LinMix, which samples mixes at the vertices of the capped simplex so that each domain is at its cap or absent. This hyperparameter-free vertex sampling decorrelates domain effects, enabling an interpretable linear model whose coefficients are the domain attributions. The optimal mix gi
    
[^279]: OpenESM：能量导向模型是可扩展的基础学习者

    OpenESM: Energy-Steered Models Are Scalable Foundation Learners

    [https://arxiv.org/abs/2610.33005](https://arxiv.org/abs/2610.33005)

    该论文提出能量导向模型（ESM），将能量导向与词元生成统一在单一架构中，通过能量引导搜索优化潜在状态来改进词元生成，并证明了其在大规模预训练下具备良好的扩展性。

    

    能量模型在特定领域任务中展现出了有前景的特性，但在通用场景建模方面仍然具有挑战性。为了弥合这一差距，我们设计了用于基础语言建模的能量导向模型（ESM）。ESM 将能量导向与词元生成集成在单一架构中，以利用能量引导搜索来改进词元生成。具体而言，ESM 首先在能量景观上优化一个潜在状态，然后利用改进后的潜在状态进行词元生成。通过在大规模语料库上进行这种能量引导的预训练，ESM 学习到了普遍有效的能量景观，其中有利的词元对应较低的能量值。为了探索 ESM 的扩展行为，我们在三个大规模语料库上对 ESM 进行了预训练，并在涵盖广泛领域的 26 个下游任务上进行了评估。我们的结果表明，随着模型规模的增大，ESM 表现出有前景的扩展行为。

    arXiv:2610.33005v1 Announce Type: new  Abstract: Energy-based models have shown promising properties for domain-specific tasks but remain challenging in modeling general-purpose scenarios. To bridge this gap, we design energy-steered models (ESMs) for foundational language modeling. ESMs integrate energy steering and token generation within a single architecture to leverage the energy-guided search to refine token generation. Specifically, ESMs first optimize a latent state over the energy landscape, then leverages the refined latent state for token generation. By performing such energy-guided pre-training on large-scale corpora, ESMs learn generally effective energy landscape where favorable tokens correspond to lower energy values. To explore the scaling behavior of ESMs, we pre-train ESMs on three large-scale corpora, then evaluate across 26 downstream tasks spanning a broad range of domains. Our results demonstrate that ESMs have promising scaling behaviors with increasing model si
    
[^280]: 从词元到文件：AI 参与代码的多粒度检测与定位

    From Tokens to Files: Multi-Granularity Detection and Localization of AI-Involved Code

    [https://arxiv.org/abs/2610.27863](https://arxiv.org/abs/2610.27863)

    提出了一种基于冻结代码语言模型上双低秩适配器逐词元对数似然比的框架，可在词元证据基础上对 AI 参与代码进行行、块、文件多粒度的检测与定位。

    

    随着大语言模型在代码生成中的使用日益增多，亟需能够区分纯人工编写代码与“AI 参与代码”（即文件中任何部分，无论多么微小，由模型生成或经模型实质性修改）的方法。除了标记此类文件之外，我们还旨在定位可归因于 AI 的代码行或代码块。现有方法将文件压缩为单一分数，依赖于表面风格特征或全局代码表示，当文件中仅有少数代码块由 AI 参与时，这种方式会平均化掉相关证据。我们提出了一个在词元级别建模 AI 创作归属、并在行、块和文件三个粒度上进行预测的框架。一个冻结的代码语言模型配备了两个低秩适配器，分别在不同机器编写和人工编写的文件上训练；两者的逐词元对数似然比为 AI 创作归属提供了局部证据。轻量级的预测头利用周围的代码上下文，在行和块内部聚合这些证据……

    arXiv:2610.27863v1 Announce Type: cross  Abstract: The increasing use of large language models for code generation calls for methods that distinguish purely human-written code from AI-involved code: files in which any part, however small, was generated or substantially modified by a model. Beyond flagging such files, we aim to localize the lines or blocks attributable to AI. Existing approaches compress a file into a single score, from surface stylistic features or a global code representation, which averages away the evidence when only a few blocks are AI-involved. We propose a framework that models AI authorship at the token level and predicts at the line, block, and file levels. A frozen code language model is equipped with two low-rank adapters, trained separately on machine-written and human-written files; their per-token log-likelihood ratio provides local evidence of AI authorship. Lightweight heads aggregate this evidence within lines and blocks, using the surrounding code cont
    
[^281]: 学习耦合：面向扩散语言模型的上下文自适应联合去噪

    Learning to Couple: Context-Adaptive Joint Denoising for Diffusion Language Models

    [https://arxiv.org/abs/2610.25723](https://arxiv.org/abs/2610.25723)

    提出 Codpula，一种上下文参数化的联合去噪器，利用 Transformer 生成词元势和门控来动态调制概率推断层的耦合参数，使扩散语言模型的并行词元预测从条件独立升级为上下文自适应的联合建模，同时保留精确的条件推断。

    

    扩散语言模型通过并行预测多个词元来加速生成，但因子化的去噪器将同时进行的预测视为条件独立。解码启发式方法通过控制提交哪些词元来减少由此产生的错误，但底层的分布仍然是因子化的。联合建模能够解决问题的根源，然而现有方法将单独学习的层附加到冻结的去噪器上，导致骨干网络无法适应联合目标，且耦合参数在不同上下文中固定不变。我们提出 Codpula，一种结合 Transformer 与可求解概率推断层的上下文参数化去噪器。给定部分掩码的输入，Transformer 生成词元势来塑造每个位置的预测，并生成紧凑的门控来调制该层的耦合参数，从而产生依赖于上下文的联合分布，同时保留精确的条件推断。

    arXiv:2610.25723v2 Announce Type: replace  Abstract: Diffusion language models accelerate generation by predicting multiple tokens in parallel, but factorized denoisers treat simultaneous predictions as conditionally independent. Decoding heuristics reduce the resulting errors by controlling which tokens are committed, but leave the underlying distribution factorized. Joint modeling addresses the source of the problem, yet existing methods attach separately learned layers to frozen denoisers, leaving the backbone unadapted to the joint objective and the coupling parameters fixed across contexts. We propose Codpula, a context-parameterized denoiser combining a Transformer with a tractable probabilistic inference layer. Given a partially masked input, the Transformer produces token potentials that shape per-position predictions and compact gates that modulate the layer's coupling parameters, yielding a context-dependent joint distribution while retaining exact conditional inference. We j
    
[^282]: 去噪隐式变分推断

    Denoising Implicit Variational Inference

    [https://arxiv.org/abs/2610.24509](https://arxiv.org/abs/2610.24509)

    提出去噪隐式变分推断（DIVI），通过去噪分数匹配直接学习半隐式分布的边际分数，以分数网络评估取代内部反向条件采样，从而更高效稳定地优化ELBO。

    

    半隐式变分推断扩展了变分族的表示能力，但优化证据下界（ELBO）仍然具有挑战性，因为半隐式分布的边际分数通常是难以处理的。无偏隐式变分推断（UIVI）及相关方法通过重参数化的ELBO梯度来解决这一困难，但现有方法通过反向条件采样或近似来间接估计所需的分数，这在计算上可能代价高昂且不稳定。我们提出了去噪隐式变分推断（DIVI），它通过去噪分数匹配直接学习边际分数。学习到的分数作为路径式ELBO梯度中的插件估计器，用分数网络评估取代了内部反向条件采样。我们将DIVI分析为不精确的随机梯度上升，并在给定假设下表明……（摘要在此处被截断）

    arXiv:2610.24509v2 Announce Type: replace-cross  Abstract: Semi-implicit variational inference (SIVI) expands the representational capacity of variational families, but optimizing the Evidence Lower Bound (ELBO) remains challenging because the marginal score of the semi-implicit distribution is generally intractable. Unbiased Implicit Variational Inference (UIVI) and related methods address this difficulty through reparameterized ELBO gradients, but existing approaches estimate the required score indirectly through reverse-conditional sampling or approximation, which can be computationally costly and unstable. We propose Denoising Implicit Variational Inference (DIVI), which learns the marginal score directly via denoising score matching. The learned score is used as a plug-in estimator in the pathwise ELBO gradient, replacing inner reverse-conditional sampling with a score-network evaluation. We analyze DIVI as inexact stochastic gradient ascent and show, under stated assumptions, tha
    
[^283]: Mosaic：多会话智能体强化学习

    Mosaic: Multi-Session Agentic Reinforcement Learning

    [https://arxiv.org/abs/2610.22174](https://arxiv.org/abs/2610.22174)

    提出 Mosaic 方法，通过无评论员的层次化优化机制区分多会话智能体强化学习中各会话的不同贡献，弥合单会话训练假设与多会话推理执行之间的不匹配。

    

    现有的大多数智能体强化学习方法都假设轨迹是单会话的，即交互在单一连续累积的上下文中进行。然而，上下文压缩和子智能体分叉等智能体技术可能产生跨越多个会话的轨迹，这导致单会话训练假设与推理时实际执行之间存在不匹配。因此，我们提出了多会话智能体强化学习，这是一个更通用的设定，支持一条轨迹中包含任意数量的会话。在该设定下，一种被广泛采用的方法是将轨迹级优势广播到所有会话，但这无法区分各个会话的不同贡献，也无法指导轨迹内会话的分配。为了解决这一问题，我们提出了 Mosaic，一种采用无评论员（critic-free）层次化优化的多会话智能体强化学习方法。在轨迹层面，它引入了会话使用信号（摘要在此处截断）

    arXiv:2610.22174v1 Announce Type: cross  Abstract: Most existing agentic reinforcement learning methods assume single-session trajectories, where interaction proceeds within one continuously accumulated context. However, agentic techniques such as context compaction and subagent forking may produce trajectories spanning multiple sessions, creating a mismatch between the single-session training assumption and inference-time execution. Therefore, we introduce Multi-Session Agentic Reinforcement Learning, a more general setting that supports an arbitrary number of sessions within a trajectory. Under this setting, a widely adopted method is to broadcast trajectory-level advantages to all sessions, but this does not distinguish contributions from various sessions or guide session allocation within trajectories. To address this issue, we propose Mosaic, a multi-session agentic RL method with critic-free hierarchical optimization. At the trajectory level, it incorporates session-usage signals
    
[^284]: NBCLT：参数无关的范数球裁剪局部训练

    NBCLT: Parameter-Agnostic Norm-Ball Clipped Local Training

    [https://arxiv.org/abs/2610.17913](https://arxiv.org/abs/2610.17913)

    NBCLT是一种无需依赖问题相关常数的分布式优化框架，通过针对不同参数块的范数球投影裁剪局部更新并结合控制变量机制，在联邦学习和去中心化学习中均实现了无界数据异质性假设下的最优通信与样本复杂度保证。

    

    我们提出了NBCLT（范数球裁剪局部训练），这是一种具有局部更新的分布式优化框架，无需了解任何依赖于问题本身的常数。NBCLT通过欧几里得投影到针对不同参数块定制的范数球上来裁剪局部更新，并为联邦学习（FL）和去中心化学习（DL）均引入了控制变量机制。在不假设数据异质性有界的情况下，NBCLT-FL实现了O(ε^-2)的通信轮数和O(ε^-4)的总随机梯度查询次数。对于固定网络，NBCLT-DL在静态混合和具有有限时间一致性的时变混合两种情形下均达到了相同的通信和样本复杂度。我们进一步在不精确投影条件下建立了收敛性保证，并在CIFAR-10的联邦学习实验中评估了一种计算高效的谱范数裁剪多项式实现方法。

    arXiv:2610.17913v2 Announce Type: replace  Abstract: We propose NBCLT (Norm-Ball Clipped Local Training), a distributed optimization framework with local updates that requires no knowledge of problem-dependent constants. NBCLT clips local updates via Euclidean projections onto norm balls tailored to different parameter blocks, and incorporates a control-variate mechanism for both federated learning (FL) and decentralized learning (DL). NBCLT-FL achieves $\mathcal{O}(\epsilon^{-2})$ communication rounds and $\mathcal{O}(\epsilon^{-4})$ total stochastic-gradient queries without assuming bounded data heterogeneity. For a fixed network, NBCLT-DL achieves the same communication and sample complexities for both static mixing and time-varying mixing with finite-time consensus. We further establish convergence guarantees under inexact projections and evaluate a computationally efficient polynomial implementation of spectral-norm clipping in federated learning experiments on CIFAR-10.
    
[^285]: RELAY：面向基于评分标准强化学习的自适应交接式选择性自蒸馏方法

    RELAY: Selective Self-Distillation with Adaptive Hand-off for Rubric-Based Reinforcement Learning

    [https://arxiv.org/abs/2610.17623](https://arxiv.org/abs/2610.17623)

    RELAY提出一种两阶段训练方法，第一阶段将冻结教师模型的选择性自蒸馏与GRPO结合，并通过监控蒸馏损失的停滞检测器自适应地在最佳时机移除教师模型、切换到纯GRPO训练，从而在基于评分标准的强化学习中超越纯GRPO方法，且停滞检测器跨模型和领域具有良好泛化性。

    

    基于评分标准的强化学习根据多条书面评分标准对回答进行评分，但会将这些标准压缩为单一奖励，这不仅丢弃了评分标准所承载的细节信息，而且当一组回答打平时无法提供GRPO奖励梯度。一种将评分标准作为特权上下文读取的冻结教师模型可以提供token级别的监督，但我们观察到其相对GRPO的增益会出现早期平台期。RELAY利用优势值和奖励来选择正优势以及低分数零优势的rollout，并监控蒸馏损失以决定何时让教师模型退场。第一阶段将冻结教师模型的选择性蒸馏与GRPO相结合；随后停滞检测器移除教师模型，第二阶段仅使用GRPO继续训练。该方法在一个模型-领域对上进行校准后，无需修改即可在另外三个模型-领域对上复用，停滞检测器在第122至171步之间触发。在所有四个设置中，RELAY在所比较的方法中于域内取得最高分数，领先于GRPO在RaR-Medici上的表现

    arXiv:2610.17623v2 Announce Type: cross  Abstract: Rubric-based reinforcement learning grades a response against many written criteria but collapses them into one reward, which discards the detail the rubric carries and gives no GRPO reward gradient when a group's responses tie. A frozen teacher that reads the rubric as privileged context provides token-level supervision, but we observe an early plateau in the gains over GRPO. RELAY uses advantages and rewards to select positive-advantage and low-scoring zero-advantage rollouts, and monitors the distillation loss to decide when to retire the teacher. Stage 1 combines selective distillation from a frozen teacher with GRPO; a plateau detector then removes the teacher, and Stage 2 continues with GRPO alone. Calibrated on one model-domain pair and reused unchanged in three others, the plateau detector fires between steps 122 and 171. RELAY scores highest in-domain among the compared methods in all four settings, ahead of GRPO on RaR-Medici
    
[^286]: 基于频繁方向的高效预条件优化方法

    Efficient Preconditioned Optimization Methods with Frequent Directions

    [https://arxiv.org/abs/2610.16792](https://arxiv.org/abs/2610.16792)

    该论文提出FTSL算法，通过在原始-对偶框架下融合频繁方向矩阵草图技术与自适应次梯度方法并恢复被丢弃的累积信息，在获得更紧遗憾界的同时大幅降低预条件优化的计算开销，并借助倍增技巧进一步降低时间复杂度。

    

    自适应优化方法近年来因其出色的实证性能而备受关注。然而，这类方法通常需要维护一个预条件矩阵，这在大规模应用中会带来难以承受的计算开销。为解决这些局限，我们研究了通过频繁方向（FD）这一广泛使用的矩阵草图技术来加速预条件优化方法。我们首先在原始-对偶框架下将FD与自适应次梯度方法相结合，并将FD所丢弃的累积信息加回，提出了FTSL算法。FTSL获得了比现有最先进结果更紧的遗憾界。随后，我们应用倍增技巧进一步降低了FTSL的时间复杂度，同时保持了相同的遗憾保证。我们还考虑了矩阵值决策变量上的优化问题，并利用其结构性质构建草图……

    arXiv:2610.16792v2 Announce Type: replace  Abstract: Adaptive optimization methods have received considerable attention in recent years due to their strong empirical performance. However, they generally require maintaining a preconditioning matrix, which incurs prohibitive computational overhead in large-scale applications. To address these limitations, we investigate the acceleration of preconditioned optimization methods through frequent directions (FD), a widely used matrix sketching technique. We first propose FTSL by integrating FD with adaptive subgradient methods under the primal-dual framework and adding back the cumulative information discarded by FD. FTSL obtains a tighter regret bound than existing state-of-the-art results. We then apply a doubling trick that further reduces the time complexity of FTSL, while maintaining the same regret guarantee. We also consider optimization over matrix-valued decision variables and exploit their structural properties to construct sketched
    
[^287]: 注意力非线性催生的逆深度缩放规律

    Emergent Inverse-Depth Scaling From Nonlinearity In Attention

    [https://arxiv.org/abs/2610.11063](https://arxiv.org/abs/2610.11063)

    该论文发现，注意力的非线性性使模型能够选择性聚焦相关词元、让强弱谱方向并行学习，从而在所有数据谱下涌现出损失随深度呈逆深度衰减的缩放规律，为模型深度缩放定律提供了全新机制。

    

    缩放定律描述了模型性能随数据集规模和参数量增长而呈现的幂律提升，但其背后的机制尚未被完全理解。为了解释参数量缩放，现有理论假设性能随模型深度呈幂律缩放。在线性注意力模型中，这种缩放与幂律数据谱密切相关：由于无法选择性地关注相关词元，这类模型依据全局谱强度进行学习，较强的谱方向会先于较弱的方向被学到。然而，大型语言模型可以具有很强的非线性性。本文证明，非线性注意力在所有测试的数据谱下均会产生损失随深度呈逆深度（1/深度）式衰减的现象。非线性使注意力能够选择性地聚焦于相关词元，从而使强谱方向与弱谱方向得以并行学习。这种跨层的聚焦行为启发了与中心极限定理的联系：各层共享的误差决定了损失的收敛平台期，而……

    arXiv:2610.11063v1 Announce Type: cross  Abstract: Scaling laws describe power-law improvements in model performance with dataset size and parameter count, yet their underlying mechanisms are not fully understood. To explain the parameter count scaling, existing theory posits power-law scaling with model depth. In linear-attention models, this scaling is tied to a power-law data spectrum: unable to selectively attend to relevant tokens, these models learn according to global spectral strength, with stronger directions learned before weaker ones. Large language models, however, can be strongly nonlinear. Here, we show that nonlinear attention yields inverse-depth decay of loss across all tested data spectra. Nonlinearity enables attention to focus selectively on relevant tokens, allowing strong and weak spectral directions to be learned in parallel. Similar focusing across layers motivates a connection to the central limit theorem: shared error across layers sets the loss plateau, while
    
[^288]: 自适应模型反演攻击揭示了隐私-鲁棒性权衡的普适性

    Adaptive Model Inversion Attacks Generalize a Privacy-Robustness Tradeoff

    [https://arxiv.org/abs/2610.07677](https://arxiv.org/abs/2610.07677)

    本文揭示了对攻击进行简单自适应改变后，现有隐私防御和标准训练技术的真实训练数据泄露率被低估达1.16至6.59倍，且评估结果受外部分类器特征基础影响，表明标准模型反演攻击评估可能将优化与测量失败误判为隐私保护。

    

    在本文中，我们证明了高分辨率模型反演攻击（MIA）的标准评估方法显著低估了训练数据的隐私泄露程度。在对攻击进行简单的自适应改变后，最先进的隐私防御方法、MixUp和对抗训练等标准训练技术以及无防御模型，在FaceScrub数据集上泄露训练图像的比率高出1.16至6.59倍，其中报告隐私保护效果最强的防御方法泄露增幅最大。我们进一步表明，测得的泄露程度取决于用于评估重建结果的外部分类器的特征基础：对于相同的重建图像，经过对抗训练的Inception评估器与标准Inception评估器识别目标身份的比率并不相同。我们的结果表明，标准的MIA评估可能会将优化和测量上的失败误判为隐私保护。这些被低估的泄露率还掩盖了一个更广泛的（摘要在此处截断）

    arXiv:2610.07677v1 Announce Type: new  Abstract: In this paper, we show that standard evaluations of high-resolution Model Inversion Attacks (MIAs) significantly underestimate training-data privacy leakage. State-of-the-art privacy defenses, standard training techniques such as MixUp and Adversarial Training, and undefended models all leak training images at rates 1.16 to 6.59 times higher on FaceScrub under simple adaptive changes to the attack, with the largest increases among defenses reporting the strongest privacy. We further show that measured leakage depends on the feature basis of the external classifier used to evaluate reconstructions: for the same reconstructed images, an adversarially trained Inception evaluator identifies the targeted identity at different rates than the standard Inception evaluator. Our results suggest that standard MIA evaluation can mistake optimization and measurement failures for privacy.   These underestimated leakage rates also concealed a broader r
    
[^289]: EvoCast：用于迭代式预测架构演进的可靠自主研究智能体

    EvoCast: Reliable Autonomous Research Agents for Iterative Forecasting Architecture Evolution

    [https://arxiv.org/abs/2610.04517](https://arxiv.org/abs/2610.04517)

    EvoCast提出了一种“认知-权限分离”设计的全自主研究智能体系统，通过LLM智能体生成假设与代码、由确定性程序权限控制实验协议与模型晋升，实现时间序列预测架构的可靠迭代演进。

    

    深度时间序列预测模型近年来快速多样化发展，然而将其适配到特定任务仍需要专家在模型选择、机制诊断、架构设计、实现与评估等方面投入大量精力。现有AutoML方法受限于预定义的搜索空间，而通用的LLM研究智能体则缺乏对实验协议和模型晋升的可靠控制。我们提出了EvoCast，一个用于迭代式预测架构演进的全自主研究智能体系统。EvoCast首先通过实际执行的机制消融实验建立并诊断任务特定基线，然后基于数据集特征、诊断结果、先前轮次经验以及失败记录，生成有证据支撑的研究方向。其核心设计——认知与权限分离——将开放式的假设生成和代码实现交由LLM智能体完成，同时由确定性程序权限来控制实验协议和模型晋升流程。

    arXiv:2610.04517v2 Announce Type: replace  Abstract: Deep time-series forecasting models have rapidly diversified, yet adapting them to a specific task still requires extensive expert effort in model selection, mechanism diagnosis, architecture design, implementation, and evaluation. Existing AutoML methods are constrained by predefined search spaces, while general-purpose LLM research agents lack reliable control over experimental protocols and model promotion. We introduce EvoCast, a fully autonomous research-agent system for iterative forecasting architecture evolution. EvoCast first establishes and diagnoses a task-specific baseline through executed mechanism ablations, then generates evidence-grounded research directions from dataset characteristics, diagnostic results, prior rounds, and failure records. Its central design, cognition-authority separation, assigns open-ended hypothesis generation and code implementation to LLM agents, while deterministic program authorities control
    
[^290]: 检索中心的成长型非参数神经网络中的深度学习

    Retrieval-Centric Deep Learning in Growing Nonparametric Neural Networks

    [https://arxiv.org/abs/2610.03858](https://arxiv.org/abs/2610.03858)

    本文提出一种在训练时为每个数据点存储键值表示、推理时通过注意力机制检索重组的成长型非参数神经网络，并为核化注意力层开发了基于函数梯度的学习规则，解决了线性注意力学习规则无法有效推广到高级核函数的难题。

    

    arXiv:2610.03858v2 公告类型：replace-cross 摘要：我们研究了一种通用的深度学习层，它不是将任意规模的训练数据压缩成固定大小的权重矩阵，而是在训练过程中为每个数据点存储一对新的键-值表示，并在推理时通过注意力机制检索和重新组合这些表示——从而形成一个不断增长的神经网络（NN）。虽然 Irie 等人（arXiv:2202.05798）基于经典的对偶性观点提出了这一思路，即将通过梯度下降训练的深度神经网络中的任意线性层表示为对训练数据点的线性注意力（LA），但正如他们所建议的那样，用更强大的注意力函数替换线性注意力并非易事：我们证明，将线性注意力情形下的学习规则直接天真地应用于高级核函数并不能带来有原则的优化。在本文中，我们填补了这一空白，基于径向基核为核化注意力层开发了基于函数梯度的学习规则。

    arXiv:2610.03858v2 Announce Type: replace-cross  Abstract: We investigate a general-purpose layer for deep learning that, instead of compressing arbitrary-size training data into fixed-size weight matrices, stores a new pair of key-value representations for every data point during training, and retrieves and recombines these representations through an attention mechanism at inference time - resulting in a growing neural net (NN). While Irie et al. (arXiv:2202.05798) have put forward this perspective from the classic duality expressing any linear layer in a deep NN trained by gradient descent as linear attention (LA) over the training data points, replacing LA by more powerful attention functions, as they suggest, turns out to be non-trivial: we show that naively applying learning rules from the LA case to advanced kernels does not lead to principled optimization. Here we fill this gap and develop functional gradient-based learning rules for kernelized attention layers, based on radial 
    
[^291]: 后向状态策略是学习算法的一部分

    Backward-State Policy Is Part of the Learning Algorithm

    [https://arxiv.org/abs/2609.39813](https://arxiv.org/abs/2609.39813)

    论文提出低精度训练中反向传播读取张量的后向状态策略（复用舍入值、原始值或重新舍入）并非仅仅是内存与精度细节，而是学习算法本身的一部分，且副本精度和最终损失都无法作为判断其正确性的依据。

    

    低精度训练会对张量进行舍入，而反向传播会再次读取这些张量，且往往用于多个梯度的计算；每次使用时可以读取前向传播的舍入值、原始值，或进行一次新的随机舍入。这种后向状态策略看起来像是一个内存和精度层面的细节，通常由副本精度和最终损失来决定。我们认为它实际上是学习算法的一部分，而且这两种检验方式都无法判断其是否正确。副本精度并不能决定结果：在三组采用模拟FP8反向传播的390M参数对比实验中，当注意力机制的反向传播复用前向传播的舍入输出时训练会失败，而从同一分布重新舍入时训练则成功。即使是精度最高的副本——原始值本身——按照我们的参考标准（即前向传播实际运行时的梯度，其中梯度传递过程中的舍入保持不变）也可能是错误的。例如，以低精度存储的归一化输出会输入到两个梯度中：增益的梯度需要原始值，但……（摘要在此处截断）

    arXiv:2609.39813v1 Announce Type: new  Abstract: Low-precision training rounds tensors that the backward pass reads again, often for several gradients; each use can read the forward's rounded value, the original, or a new random rounding. This backward-state policy looks like a memory and precision detail, settled by copy accuracy and final loss. We argue that it is part of the learning algorithm, and that neither check shows whether it is right. Copy accuracy does not decide the outcome: in three pairs of 390M runs with an emulated FP8 backward, training fails when attention's backward reuses the forward's rounded output and succeeds with a new rounding from the same distribution. Even the most accurate copy, the original itself, can be wrong by our reference: the gradient of the forward pass as it actually ran, with gradients passed through rounding unchanged. For example, a normalization output stored in low precision feeds two gradients: the gain's gradient needs the original, but 
    
[^292]: DOHF：基于Doob h-变换引导的在线扩散模型微调

    DOHF: Online Diffusion Fine-tuning with Doob's $h$-transform Guidance

    [https://arxiv.org/abs/2609.31882](https://arxiv.org/abs/2609.31882)

    提出DOHF方法，将Doob h-变换转化为实用的在线训练算法，通过为生成样本分配最优性权重、估计局部修正∇log h并直接蒸馏进生成模型，无需额外网络评估即可兼容黑盒与不可微奖励，实现扩散模型的高效在线微调。

    

    基于奖励的扩散模型微调在理想结果稀少或条件修正估计代价高昂时面临实际挑战。在本工作中，我们提出了扩散在线h引导微调（Diffusion Online h-guidance Fine-tuning, DOHF），将Doob h-变换转化为一种实用的在线训练算法。DOHF为生成的样本分配最优性权重，在当前rollout策略下估计归一化的局部修正 ∇log h，并将其直接蒸馏到生成模型中。在理论上，我们通过统一的h-变换视角刻画了总体最优的DiffusionNFT更新以及各类无分类器引导（classifier-free guidance）方法。在方法论上，我们的框架无需额外的网络评估即可兼容黑盒奖励和不可微奖励。我们进一步在三个实证场景中展示了对齐效果的提升。我们的工作展示了如何以低成本的方式调整概率条件化（原文在此处截断）。

    arXiv:2609.31882v2 Announce Type: replace-cross  Abstract: Reward-based diffusion fine-tuning faces practical challenges when desirable outcomes are rare or conditioning corrections are costly to estimate. In this work, we propose Diffusion Online $h$-guidance Fine-tuning (DOHF), which turns Doob's $h$-transform into a practical online training algorithm. DOHF assigns optimality weights to generated samples, estimates the normalized local correction $\nabla\log h$ under the current rollout policy, and distills it directly into the generative model. Theoretically, we characterize the population-optimal DiffusionNFT update as well as the various classfier free guidance methods through a unified $h$-transform perspective. Methodologically, our framework accommodates black-box and non-differentiable rewards without additional network evaluations. We further show improved alignments under three empirical scenarios. Our work demonstrates how adapting probabilistic conditioning through inexpe
    
[^293]: 超越经验支撑：基于Sinkhorn最优传输的结构化离群点生成

    Beyond Empirical Support: Structured Outlier Generation via Sinkhorn Optimal Transport

    [https://arxiv.org/abs/2609.31470](https://arxiv.org/abs/2609.31470)

    该论文提出SBOG框架，将Sinkhorn最优传输几何与分布鲁棒边界建模相结合，在潜空间中结构化地生成弱支撑边界区域的离群点，从而更有效地评估和提升机器学习系统应对分布偏移的鲁棒性。

    

    离群点对于评估和提升机器学习系统的鲁棒性至关重要，尤其是当未来分布可能与历史训练数据存在显著差异时。在高风险应用中，鲁棒性往往依赖于有限数据集无法捕捉的罕见案例，这使得简单的重采样或扰动方法不足以用于压力测试场景的生成。现有的离群点合成方法通常依赖于稀疏邻域、低支撑潜空间区域或分类器边界穿越，这些方法可能是启发式的、不稳定的，并且与特定的模态或架构绑定。因此，我们提出了Sinkhorn边界离群点生成（SBOG），这是一个结构化的潜空间离群点生成框架，它将Sinkhorn最优传输几何与分布鲁棒边界建模相结合。由Sinkhorn诱导的支撑代价引导采样器朝向弱支撑的边界区域，同时语义约束（摘要原文在此处截断）

    arXiv:2609.31470v1 Announce Type: new  Abstract: Outliers are essential for evaluating and improving the robustness of machine learning systems, especially when future distributions may differ significantly from historical training data. In high-stakes applications, robustness often depends on rare cases that finite datasets fail to capture, making simple resampling or perturbation insufficient for stress scenario generation. Existing outlier synthesis methods typically rely on sparse neighborhoods, low support latent regions, or classifier boundary crossings, which can be heuristic, unstable, and tied to specific modalities or architectures. We therefore propose Sinkhorn Boundary Outlier Generation (SBOG), a structured framework for latent-space outlier generation that couples Sinkhorn optimal transport geometry with distributionally robust boundary modeling. The resulting Sinkhorn-induced support cost guides the sampler toward weakly supported boundary regions, while semantic constra
    
[^294]: 高斯老虎机中的自适应随机矩阵：谱普适性与选择诱导的离群值

    Adaptive Random Matrices in Gaussian Bandits: Spectral Universality and Selection-Induced Outliers

    [https://arxiv.org/abs/2609.30321](https://arxiv.org/abs/2609.30321)

    该论文证明当臂数量的对数相对维度次线性时，高斯老虎机中任意自适应选择规则都不改变观测矩阵经验谱收敛于Marchenko-Pastur定律的极限行为，从而使贝叶斯后验不确定度和信息获取具有与策略无关的一阶极限，并在线性得分选择下给出精确的条件臂分布与Wishart型Gram矩阵刻画。

    

    自适应的臂选择会改变老虎机算法所收集观测值的分布，但未必改变其极限经验谱。我们研究了维度与观测数量成比例增长的高斯老虎机设计。我们提出一个定量耦合定理，将任意因果选择规则所生成的设计与独立高斯设计进行比较。若可用臂数量的对数相对于维度是次线性的，则经验谱分布收敛于Marchenko-Pastur定律，且该收敛在所有选择规则上一致成立。由此可知，高斯贝叶斯老虎机在后验均方不确定度、后验协方差平方以及信息获取方面具有与策略无关的一阶极限。对于线性得分选择规则，我们得到了精确的条件臂分布，并证明双臂选择在每一维度上都产生精确的Wishart型Gram矩阵，尽管其本身非零……

    arXiv:2609.30321v1 Announce Type: new  Abstract: Adaptive arm selection changes the distribution of the observations collected by a bandit algorithm, but it need not change their limiting empirical spectrum. We study Gaussian bandit designs in which the dimension and the number of observations grow proportionally. A quantitative coupling theorem compares the design generated by any causal selection rule with an independent Gaussian design. If the logarithm of the number of available arms is sublinear in the dimension, the empirical spectral distribution converges to the Marchenko-Pastur law, uniformly over the selection rule. Consequently, Gaussian Bayesian bandits have policy-independent first-order limits for posterior mean-square uncertainty, squared posterior covariance, and information acquisition. For linear-score selection, we obtain the exact conditional arm distribution and show that two-arm selection produces an exactly Wishart Gram matrix in every dimension, despite its nonz
    
[^295]: 高维高斯老虎机中的精确贝叶斯后悔与渐近最优性

    Exact Bayes Regret and Asymptotic Optimality in High-Dimensional Gaussian Bandits

    [https://arxiv.org/abs/2609.28718](https://arxiv.org/abs/2609.28718)

    本文研究时间范围与维度成比例的高维高斯贝叶斯线性老虎机，证明了归一化后验不确定性在所有因果策略上具有一致显式极限，由此推导出汤普森采样等策略的精确后悔曲线，并证明后验均值贪婪选择达到极限最优贝叶斯后悔，而汤普森采样的后悔严格更大。

    

    我们研究贝叶斯线性老虎机问题，其中参数服从各向同性高斯分布，候选臂为相互独立的高斯分布，奖励噪声为高斯噪声，且时间范围与维度成比例。归一化后的后验不确定性具有显式极限，且该极限在所有因果策略上一致。随后，利用高斯后验恒等式确定极限参数重叠，无需假设自适应递归的闭合性。这些结果为汤普森采样、后验均值贪婪选择以及一族缩放后验采样协方差的策略给出了精确的后悔曲线。归一化的实际累积后悔在L1范数下收敛，且在紧的比例时间区间上一致。一个策略一致的下界确定了极限最优贝叶斯后悔，并证明后验均值贪婪选择能够达到该下界。汤普森采样的领先后悔严格更大，其相对于贪婪选择的瞬时后悔比率……

    arXiv:2609.28718v1 Announce Type: cross  Abstract: We study Bayesian linear bandits with an isotropic Gaussian parameter, independent Gaussian candidate arms, and Gaussian reward noise when the horizon is proportional to the dimension. The normalized posterior uncertainty has an explicit limit that is uniform over all causal policies. Gaussian posterior identities then determine the limiting parameter overlaps without an assumed closure of the adaptive recursion. These results yield exact regret curves for Thompson sampling, posterior-mean greedy selection, and a family of policies that scale the posterior sampling covariance. The normalized realized cumulative regret converges in L1, uniformly on compact proportional-time intervals. A policy-uniform lower bound identifies the limiting optimal Bayes regret and proves that posterior-mean greedy selection attains it. Thompson sampling incurs a strictly larger leading regret; its instantaneous regret ratio relative to greedy selection lie
    
[^296]: 柏拉图表征假说中究竟是什么在收敛？结构胜于几何

    What Converges in the Platonic Representation Hypothesis? Structure over Geometry

    [https://arxiv.org/abs/2609.27252](https://arxiv.org/abs/2609.27252)

    该研究挑战了柏拉图表征假说的既有解读，通过受控的2×2框架证明模型间真正收敛的是关系结构而非度量几何。

    

    柏拉图表征假说认为，能力日益增强的模型会收敛到共享的表征。近期工作将这一论断缩小为共享的局部邻域关系，并发现若干全局相似性度量中依赖于模型容量的趋势在经过校准后基本消失。我们对这一解释提出挑战，指出先前的局部-全局比较将结构尺度（局部与全局）与比较对象混淆在了一起：比较对象可分为关系结构（由哪些样本相互关联所定义）与度量几何（以距离、相似度或相关性等量化关系为特征）。为了厘清这些因素，我们构建了一个受控的2×2框架，在局部和全局两种尺度上同时评估关系结构与度量几何。我们引入了H₀骨架重叠度作为互k近邻的全局对应物，并配合了匹配的距离感知变体。在视觉……（摘要原文在此处截断）

    arXiv:2609.27252v1 Announce Type: new  Abstract: The Platonic Representation Hypothesis suggests that increasingly capable models converge toward shared representations. Recent work narrows this claim to shared local neighborhood relationships, finding that capacity-dependent trends in several global similarity measures largely disappear after calibration. We challenge this interpretation by showing that prior local-global comparisons confound structural scale (local versus global) with what is compared: relational structure, defined by which samples are related, versus metric geometry, characterized by quantitative relations such as distances, similarities, or correlations. To disentangle these factors, we construct a controlled $2\times2$ framework that evaluates both relational structure and metric geometry at local and global scales. We introduce $H_0$ skeleton overlap as a global counterpart to mutual $k$-nearest neighbors, together with matched distance-aware variants. Across vis
    
[^297]: 重复先知不等式的最优无遗憾学习

    Optimal No-Regret Learning for Repeated Prophet Inequality

    [https://arxiv.org/abs/2609.23265](https://arxiv.org/abs/2609.23265)

    该论文针对前缀反馈下的重复先知不等式问题，提出结合经验逆向归纳、盒子可达奖励与相对下降聚合规则的高效算法，实现了匹配下界的 $\widetilde O(\sqrt{T})$ 期望遗憾并消除了对盒子数量的多项式依赖，解决了 Liu 等人（2025）提出的开放问题。

    

    我们研究前缀反馈下的重复先知不等式问题。在 $T$ 轮中的每一轮，学习者按固定顺序遇到从 $n$ 个盒子中独立抽取的新值，这些盒子服从未知的 $[0,1]$ 支撑分布，学习者必须不可撤销地接受其中一个，且只能观察到直到其停止盒子为止的前缀信息。遗憾度相对于知道分布的最优停止策略来度量。我们给出了一种高效算法，实现了 $\widetilde O(\sqrt{T})$ 的期望遗憾，在对数因子范围内匹配了下界。我们的算法通过近优策略直接进行探索，将经验逆向归纳与针对各盒子的可达奖励相结合。随后，一种相对下降聚合规则利用观测前缀的嵌套结构来保持探索性，从而消除了对盒子数量 $n$ 的多项式依赖。这解决了 Liu 等人（2025）提出的一个开放问题。

    arXiv:2609.23265v1 Announce Type: new  Abstract: We study repeated prophet inequalities under prefix feedback. In each of $T$ rounds, a learner encounters fresh values drawn independently from $n$ boxes with unknown $[0,1]$-supported distributions in a fixed order and must irrevocably accept one, observing only the prefix up to its stopping box. Regret is measured against the optimal stopping policy that knows the distributions. We give an efficient algorithm achieving $\widetilde O(\sqrt{T})$ expected regret, matching the lower bound up to logarithmic factors. Our algorithm explores directly through near-optimal policies, combining empirical backward induction with box-specific reach bonuses. A relative-drop aggregation rule then exploits the nesting structure of observed prefixes to preserve exploration, thereby removing the polynomial dependence on the box number $n$. This resolves an open question posed by Liu et al. (2025).
    
[^298]: 基于Hessian的分子构象增强：一种可扩展且高效的机器学习原子间势策略

    Hessian-based molecular conformation augmentation for a scalable and efficient strategy of machine learning interatomic potentials

    [https://arxiv.org/abs/2609.05233](https://arxiv.org/abs/2609.05233)

    该论文提出两种基于Hessian矩阵的数据增强方案（UniAug和ModeAug），通过简单的泰勒展开生成增强分子构型，无需修改模型架构或引入额外计算与内存开销，即可有效利用Hessian信息训练机器学习原子间势。

    

    虽然机器学习原子间势（MLIPs）已成功学习了势能面（PES）和原子力，但许多实际应用，如振动分析和过渡态搜索，严重依赖于势能面的Hessian矩阵。然而，标准MLIPs通常仅在能量和力上进行训练，使得Hessian信息在很大程度上未被利用。与此同时，现有将Hessian显式纳入训练目标的方法需要对模型架构进行修改，并且由于高阶反向传播而引入了显著的计算和内存开销。为了解决这些局限性，我们提出了两种基于Hessian的数据增强方案：各向同性高斯位移和简正模式加权位移。两种方法都利用简单的泰勒展开，在不改变训练目标或扩展自动微分图的情况下实现有效增强，这使得

    arXiv:2609.05233v1 Announce Type: new  Abstract: While machine-learning interatomic potentials (MLIPs) have successfully learned potential energy surfaces (PES) and atomic forces, many practical applications, such as vibrational analysis and transition state search, rely heavily on the PES Hessian. Yet, standard MLIPs tend to be trained on energy and forces alone, leaving Hessian information largely unexploited. Meanwhile, existing methods that explicitly incorporate the Hessian into training objectives require architectural modifications and introduce significant computational and memory overheads due to higher-order backpropagation. To address these limitations, we propose two Hessian-derived data augmentation schemes: isotropic Gaussian displacement (\textbf{UniAug}) and normal mode-weighted displacement (\textbf{ModeAug}). Both methods utilize simple Taylor expansions, achieving effective augmentation without altering training objectives or extending the autograd graph. This allows
    
[^299]: Kolmogorov–Arnold 表示定理对抗有界平移

    Kolmogorov--Arnold against bounded translations

    [https://arxiv.org/abs/2608.30710](https://arxiv.org/abs/2608.30710)

    本文证明了 Kolmogorov-Arnold 表示定理对有界对抗平移具有鲁棒性，并给出了使用固定分段线性内函数与单一外函数的近似表示的显式构造性证明。

    

    Kolmogorov-Arnold 表示定理（KART）历史上起源于希尔伯特第十三问题，近年来通过其在神经网络中的应用——特别是 Kolmogorov-Arnold 网络（KANs）——经历了重大复兴。尽管精确表示已被很好地确立，但其在隐层连续对抗扰动下的稳定性仍是一个关键的开放问题。本文研究了 KART 对有界对抗平移的鲁棒性。我们利用固定的分段线性内函数，给出了一个近似表示的显式、自包含且构造性的证明。至关重要的是，我们的构造采用单一的外函数，该外函数对所有加数保持不变，并且只要对抗平移的最大界是先验已知的，该外函数就与具体的对抗平移无关。

    arXiv:2608.30710v1 Announce Type: new  Abstract: Historically originating from Hilbert's 13th problem, the Kolmogorov-Arnold representation theorem (KART) has recently experienced a major revitalisation through its applications to neural networks, specifically Kolmogorov-Arnold Networks (KANs). While the exact representation is well established, its stability under continuous adversarial perturbations of the hidden layer remains a critical open question. In this paper, we investigate the robustness of KART against bounded adversarial translations. We provide an explicit, self-contained, and constructive proof of an approximate representation using fixed, piecewise linear inner functions. Crucially, our construction employs a single outer function that remains invariant for all summands and is independent of the specific adversarial translation, provided its maximum bound is known a priori.
    
[^300]: 角色扮演越狱中的安全接力：对危害识别与拒绝的组件级因果分析

    The Safety Relay in Roleplay Jailbreaks: A Component-Resolved Causal Analysis of Harm Recognition and Refusal

    [https://arxiv.org/abs/2608.30585](https://arxiv.org/abs/2608.30585)

    该研究运用机制可解释性方法，通过追踪隐状态、反事实干预和几何分解，揭示了角色扮演包装中的人设、场景和任务组件如何在组件层面逆转大语言模型的有害识别与拒绝机制。

    

    大型语言模型被训练为在遵循指令的同时拒绝有害请求。越狱攻击正是利用这种平衡来诱导模型输出其通常会拒绝的内容。角色扮演越狱尤其令人担忧：有害请求可以在由人设、场景和任务构成的角色扮演包装中保持完全可见，但模型却可能服从。我们使用机制可解释性方法来确定这种上下文如何逆转拒绝行为，以及哪些元素促成了这种逆转。我们在两个基准、三个模型家族和四种自建包装上进行实验，比较匹配的有害与良性请求在有包装和无包装情况下的表现。我们追踪从请求到最终提示状态的隐状态对比，通过受控反事实隔离包装操作，在留出的评估请求中对其激活方向进行干预，并从几何角度分解有效方向。我们的分析得出三项发现。(1) 成功的攻击……（摘要在此处截断）

    arXiv:2608.30585v1 Announce Type: new  Abstract: Large language models are trained to follow instructions while refusing harmful requests. Jailbreaks exploit this balance to elicit content a model would ordinarily reject. Roleplay jailbreaks are especially concerning: the harmful request can remain visible inside a roleplay wrapper made of a persona, scenario, and task, yet the model may comply. We use mechanistic interpretability to determine how this context reverses refusal and which elements contribute to the reversal. Across two benchmarks, three model families, and four authored wrappers, we compare matched harmful and benign requests with and without this wrapper. We trace hidden-state contrasts from the request to the final prompt state, isolate wrapper operations through controlled counterfactuals, intervene on their activation directions in held-out evaluation requests, and decompose effective directions geometrically.   Our analysis yields three findings. (1) Successful atta
    
[^301]: 自适应异构压缩用于资源高效的联邦知识蒸馏

    Adaptive Heterogeneous Compression for Resource-Efficient Federated Knowledge Distillation

    [https://arxiv.org/abs/2608.15660](https://arxiv.org/abs/2608.15660)

    本文提出一种基于多臂老虎机的自适应异构压缩框架，让每个联邦知识蒸馏客户端根据自身资源动态选择压缩策略，以降低通信开销。

    

    arXiv:2608.15660v1 公告类型：交叉 摘要：联邦学习（FL）实现了隐私保护的分布式模型训练，但在网络边缘面临异构模型架构和有限通信资源的挑战。联邦知识蒸馏（FedKD）通过结合原型级参数聚合和跨异构模型的知识转移，缓解了模型异构性问题。然而，传输梯度仍会引入相当大的通信开销，而现有的压缩方法通常对客户端应用统一策略，忽略了它们多样的模型特征和资源能力。为解决此问题，我们提出了一种针对FedKD的异构压缩框架，使每个客户端能够从候选策略集中选择压缩策略。我们将压缩策略选择问题建模为非平稳随机多臂老虎机（MAB），其中每个臂对应一种压缩策略。

    arXiv:2608.15660v1 Announce Type: cross  Abstract: Federated learning (FL) enables privacy-preserving distributed model training but faces challenges from heterogeneous model architectures and limited communication resources at the network edge. Federated knowledge distillation (FedKD) alleviates model heterogeneity by combining prototype-wise parameter aggregation and knowledge transfer across heterogeneous models. However, transmitting gradients still introduces considerable communication overhead, while existing compression approaches typically apply a uniform strategy across clients and ignore their diverse model characteristics and resource capacities. To address this issue, we propose a heterogeneous compression framework for FedKD that enables each client to select a compression strategy from a candidate strategy set. We formulate the compression strategy selection problem as a non-stationary stochastic multi-armed bandit (MAB), where each arm corresponds to a compression strate
    
[^302]: 基于水平集成本感知贝叶斯优化的灾后快速损伤评估自适应采样方法

    Adaptive Sampling for Automated Post-Disaster Rapid Damage Assessment via Level-Set Cost-Aware Bayesian Optimization

    [https://arxiv.org/abs/2608.02868](https://arxiv.org/abs/2608.02868)

    本研究提出一种结合水平集估计的成本感知贝叶斯优化框架，可自适应引导无人机等自主数据采集设备前往信息量最大的区域，在降低不确定性的同时控制成本，实现快速且经济高效的灾后损伤评估。

    

    自然灾害经常对建成环境造成严重破坏，因此需要快速、可靠且经济高效的损伤评估来支持应急响应。然而，传统的灾后损伤评估方法通常依赖静态、劳动密集型的数据采集策略，这些策略成本高昂，且难以适应动态变化的灾后环境。在本研究中，我们提出了一种结合水平集估计的成本感知贝叶斯优化框架，该框架能够持续引导自主数据采集设备（如无人机）前往信息量最大的区域。通过动态更新不同地理区域的损伤估计，我们的方法在系统性降低不确定性的同时最大限度地降低了运营成本。该框架首先通过受控的合成实验进行验证，展示了智能体高效追踪损伤边界的能力。

    arXiv:2608.02868v2 Announce Type: replace  Abstract: Natural disasters frequently inflict severe damage to the built environment, which demands a rapid, reliable, and cost-effective damage assessment for emergency response. However, traditional methods for post-disaster damage assessment often rely on static, labor-intensive data collection strategies that can be prohibitively expensive and struggle to adapt to dynamic post-disaster conditions. In this study, we propose a cost-aware Bayesian optimization framework combined with level-set estimation that continuously guides autonomous data collectors, e.g., an unmanned aerial vehicle (UAV), toward the most informative regions. By dynamically updating damage estimates across different geographic zones, our approach systematically reduces uncertainty while minimizing operational costs. The proposed framework is first validated using a controlled synthetic toy study, demonstrating the agent's ability to efficiently trace damage boundaries,
    
[^303]: 单一QK通道，多种来源：追踪低精度注意力崩塌

    One QK Channel, Many Sources: Tracing Low-Precision Attention Collapse

    [https://arxiv.org/abs/2608.02091](https://arxiv.org/abs/2608.02091)

    本文通过在注意力内外不同来源之间移动受控误差的因果实验，发现无论低精度故障源自何处，崩塌都经由同一QK通道发生，且仅修正QK即可在故障持续存在的情况下保持训练稳定，从而揭示了“故障来源不等于失败通道”的来源-通道分离现象。

    

    bfloat16精度的变换器可以正常训练，然后突然崩塌。先前的工作将崩塌与结构化注意力误差联系起来，并表明QK归一化能破坏这些误差的复合累积。不同的低精度误差会触发相同的崩塌，这就留下了一个疑问：是每种误差都需要在其源头处分别修复，还是可以阻断一条共享的通路。我们将复现出的GPT-2级别崩塌背后的故障隔离到streaming-softmax累加器中——在该处fp32流式核心可以修复故障——并将其转化为一种能在不同来源之间移动受控误差的检测方法。利用该方法，我们发现放置在注意力之外的误差仍然会驱动相同的QK谱失控，而且即使故障保持活跃，仅修正QK就能维持训练稳定。这是一种来源-通道分离：故障来源并非失败通道。该结论在所测试的各类架构和规模上均成立，并在第二种GPU架构上得到复现。作为一种因果探针，将每次更新投影到（原文在此处截断）

    arXiv:2608.02091v2 Announce Type: replace  Abstract: A bfloat16 transformer can train normally, then collapse abruptly. Prior work links collapse to structured attention errors and shows QK normalization disrupts their compounding. Distinct low-precision errors trigger the same collapse, leaving unclear whether each needs a fix at its source or one shared route can be blocked instead. We isolated the fault behind a reproduced GPT-2-class collapse to the streaming-softmax accumulator, where an fp32 streaming core repairs it, and turned it into an assay for moving a controlled error across sources. Using it, we found that errors placed outside attention still drove the same QK spectral runaway, and that correcting only QK kept training stable while the fault stayed active. This is a source-channel dissociation: fault source is not failure channel. It held across tested architectures and scales, and reproduced on a second GPU architecture. As a causal probe, projecting each update off the
    
[^304]: 超越幅度与形状：一种面向时间序列预测的方向感知损失函数

    Beyond Magnitude and Shape: A Direction-Aware Loss for Time Series Forecasting

    [https://arxiv.org/abs/2608.01857](https://arxiv.org/abs/2608.01857)

    提出CosDir，一种基于余弦相似度对齐预测与目标差分向量的尺度不变方向感知损失，可弥补MSE在小幅变动方向上学习信号的缺失，且能作为即插即用组件附加到任意预测骨干网络而无需架构改动。

    

    变化的方向——即序列将上升还是下降——在风险管理和金融预测等以决策为导向的应用中，往往与变化的具体数值同等重要。然而，大多数预测损失函数要么优化点值的幅度，要么优化形状与频率结构，没有任何一种明确针对变化的方向。在本文中，我们发现用MSE训练的预测器在小幅变动的方向判断上会失效。为解决这一问题，我们提出了CosDir，一种简单而有效的方向感知损失，通过余弦相似度对齐预测与目标的差分向量。由于具有尺度不变性，CosDir能在小幅变动上保持方向梯度，恰好在MSE忽视之处重新注入学习信号。CosDir是一个轻量级的即插即用损失项，可附加到任何骨干网络而无需修改架构。由于方向项与幅度项的最佳混合比例因数据集而异，我们……

    arXiv:2608.01857v2 Announce Type: replace-cross  Abstract: The direction of change --- whether a series will move up or down --- is often as important as its exact value in decisiondriven applications such as risk management and financial forecasting. However, most forecasting losses optimize either point magnitude or shape and frequency structure, and none explicitly targets the direction of change. In this paper, we find that MSE-trained forecasters fail on the direction of small moves. To address this, we propose CosDir, a simple yet effective direction-aware loss that aligns the difference vectors of the prediction and the target via cosine similarity. Being scale-invariant, CosDir keeps a directional gradient on small moves, re-injecting learning signal exactly where MSE neglects it. CosDir is a lightweight, plug-in term that attaches to any backbone without architectural modification. Since the best ratio for mixing the directional and magnitude terms differs across datasets, we 
    
[^305]: FL-OA：一种面向智能设备的具有外包审计机制的拜占庭鲁棒联邦学习框架

    FL-OA: A Byzantine-Robust Federated Learning Framework with Outsourced Auditing for Intelligent Devices

    [https://arxiv.org/abs/2608.01095](https://arxiv.org/abs/2608.01095)

    FL-OA通过让服务器与持有根数据集的第三方组织合作执行外包审计，摆脱了“恶意设备不超过50%”等强假设，同时兼顾设备间统计异质性和客户端更新的高维性，实现了面向智能设备的拜占庭鲁棒联邦学习。

    

    联邦学习（FL）使多个智能设备能够在不共享原始数据的情况下协同训练高精度模型。然而，由于其分布式特性，联邦学习容易受到拜占庭攻击。现有的防御方法依赖于较强的假设，例如恶意设备比例不超过50%，或服务器拥有与训练任务相匹配的额外根数据集。此外，由于这些方法忽略了 i）设备间的统计异质性以及 ii）客户端更新的高维性，其防御效果有限。为解决这些问题，我们提出了FL-OA，一种利用外包审计的拜占庭鲁棒联邦学习框架。在FL-OA中，服务器与持有根数据集的第三方组织协作执行外包审计，从而使服务器能够在无需强假设的情况下实现鲁棒聚合。此外，FL-OA还引入了基于梯度上升的……（原文摘要到此截断）

    arXiv:2608.01095v2 Announce Type: replace-cross  Abstract: Federated Learning (FL) enables multiple intelligent devices to collaboratively train a high-accuracy model without sharing raw data. However, due to its distributed nature, FL is vulnerable to Byzantine attacks. Existing defense methods rely on strong assumptions, such as the proportion of malicious devices not exceeding 50\% or the server having an additional root dataset that matches the training task. Moreover, they show limited efficacy as they overlook $i)$ statistical heterogeneity across devices and $ii)$ the high dimensionality of client updates. To address these concerns, we propose FL-OA, a Byzantine-robust federated learning framework utilizing outsourced auditing. In FL-OA, the server collaborates with a third-party organization that holds a root dataset to perform outsourced auditing, thereby enabling the server to achieve robust aggregation without strong assumptions. Additionally, FL-OA introduces a gradient asc
    
[^306]: DeltaServe：面向大语言模型的与主机无关的推理与微调协同服务

    DeltaServe: Host-Agnostic Co-Serving of Inference and Fine-Tuning for LLMs

    [https://arxiv.org/abs/2607.28848](https://arxiv.org/abs/2607.28848)

    DeltaServe提出了一种与主机无关的协同服务设计，通过SLO感知调度将LLM服务系统中闲置的GPU推理算力转化为LoRA微调吞吐量，且以插件形式运行在无需修改的vLLM上。

    

    大语言模型（LLM）服务系统通常按峰值负载进行资源配置以满足严格的延迟目标，导致当流量低于峰值时会闲置大量GPU算力。我们提出DeltaServe，一种与主机无关的协同服务设计，能够在保持推理服务水平目标（SLO）的前提下，将这些闲置的推理算力转化为LoRA微调吞吐量。DeltaServe仅要求推理引擎支持多LoRA批处理，并可作为插件运行在未经修改的vLLM上。它利用推理预填充阶段与LoRA微调前向传播之间共享的执行结构，在引擎自身的前向路径上执行微调样本，支持仅推理、仅微调或混合批次。微调过程通过解耦的前向与反向微批次进行。一个由解析延迟模型引导的SLO感知调度器，仅在推理余量充足时才接纳微调任务，并自适应地调整反向微批次大小

    arXiv:2607.28848v2 Announce Type: replace-cross  Abstract: LLM serving systems are provisioned for peak load to meet strict latency targets, leaving substantial GPU compute idle whenever traffic falls below peak. We present DeltaServe, a host-agnostic co-serving design that converts this idle inference capacity into LoRA fine-tuning throughput while preserving inference service-level objectives (SLOs). DeltaServe requires only multi-LoRA batching support from the inference engine and runs on unmodified vLLM as a plugin. It exploits the shared execution structure of inference prefill and LoRA fine-tuning forward passes to execute fine-tuning samples on the engine's own forward path, using inference-only, fine-tuning-only, or mixed batches. Fine-tuning proceeds through decoupled forward and backward micro-batches. An SLO-aware scheduler, guided by an analytical latency model, admits fine-tuning only when sufficient inference headroom is available and adapts the backward micro-batch size 
    
[^307]: 共形化速率自适应感知

    Conformalized Rate-Adaptive Sensing

    [https://arxiv.org/abs/2607.26887](https://arxiv.org/abs/2607.26887)

    该论文提出共形化速率自适应感知（CoRAS）方法，通过图像重建路径预测并共形校准目标停止时间，为每张图像自适应确定满足重建精度所需的采样或压缩速率，并提供了具有覆盖保证与采样率上界的理论保证。

    

    许多高分辨率成像系统都面临同一个根本问题：需要采集多少测量数据才能准确重建图像？我们提出了共形化速率自适应感知，这是一种为每张图像自适应选择采集或压缩速率的方法。随着测量的不断增加，模型会生成一系列重建图像，我们将其称为重建路径。CoRAS 利用该路径直至某个自适应决策时刻，为目标停止时间构建预测模型，该停止时间定义为重建误差首次达到目标的时刻。随后，它通过在反映图像复杂度的早期特征上进行匹配来校准该预测，在可交换性假设下为目标停止时间给出具有边际覆盖保证的上界。我们证明了以匹配特征为条件时覆盖率的下界，以及期望超额采样率的上界。

    arXiv:2607.26887v2 Announce Type: replace-cross  Abstract: Many high-resolution imaging systems face the same fundamental question: when have enough measurements been collected to reconstruct an image accurately? We develop Conformalized Rate-Adaptive Sensing (CoRAS), a method that adaptively chooses an acquisition or compression rate for each image. As measurements are added, the model produces a sequence of reconstructed images, which we call the reconstruction path. CoRAS uses this path up to an adaptive decision time to build a prediction model for the target stopping time, defined as the first time at which the reconstruction error meets the target. It then calibrates this prediction by matching images on early features that reflect their complexity, giving an upper bound on the target stopping time with marginal coverage under exchangeability. We prove a lower bound on coverage conditional on the matching features and an upper bound on the expected excess sampling rate. Variation
    
[^308]: 翻转比特以颠覆心智：大语言模型的决策级认知劫持

    Flipping Minds by Flipping Bits: Decision-Level Cognitive Hijacking of Large Language Models

    [https://arxiv.org/abs/2607.25227](https://arxiv.org/abs/2607.25227)

    本文首次提出“决策级劫持”这一新威胁，并揭示位翻转攻击（BFA）可作为攻击向量，通过仅翻转极少量模型权重比特，即可在不触发禁止内容、不损害模型功能且无需实时交互或控制训练过程的情况下，定向操纵大语言模型的认知立场，从而间接影响下游决策者的判断与行动。

    

    摘要（arXiv:2607.25227v3，公告类型：replace-cross）：大语言模型（LLM）已被广泛应用于企业战略等高风险决策场景，用户越来越依赖其输出结果。然而，开源模型共享生态系统与大语言模型驱动的关键决策应用的深度融合也带来了严重风险：如果攻击者能够操纵模型的认知立场，就可以间接影响下游决策者的判断和行动。本文将此类威胁定义为“决策级劫持”。现有攻击方法无法在不触发禁止内容或不降低模型功能的情况下实现有针对性的认知操纵。为填补这一空白，本文揭示了位翻转攻击（Bit-Flip Attacks, BFAs）可以作为诱导决策级劫持的攻击向量，其无需实时交互或对训练过程的控制，且只需翻转极少数量的权重比特……（原摘要到此被截断）

    arXiv:2607.25227v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have been widely applied in high-stakes decision-making scenarios such as corporate strategy, and users are increasingly relying on their outputs. However, the deep integration of open-source model sharing ecosystems with LLM-powered critical decision-making applications also introduces critical risks: if an attacker can manipulate the model's cognitive stance, they can indirectly influence the judgments and actions of downstream decision-makers. This paper defines such threats as decision-level hijacking. Existing attacks fail to achieve targeted cognitive manipulation without triggering prohibited content or degrading model functionality. To fill this gap, this paper reveals that Bit-Flip Attacks (BFAs) can serve as an attack vector for inducing decision-level hijacking, requiring no real-time interaction or control over the training process, and only a minimal number of weight bits need to be fli
    
[^309]: JKO-RAG：作为Wasserstein自由能梯度流的分布检索

    JKO-RAG: Distributional Retrieval as Wasserstein Free-Energy Gradient Flow

    [https://arxiv.org/abs/2607.24776](https://arxiv.org/abs/2607.24776)

    该论文提出JKO-RAG，将RAG重排序建模为在Wasserstein-2梯度流下最小化“相关性+熵+冗余”自由能泛函的过程，并通过线性响应理论证明Wasserstein几何凭借其稠密且几何感知的邻近Hessian能抑制查询改写引发的质量输运，从而使检索比KL方法更稳定。

    

    RAG（检索增强生成）流水线返回的是段落的排序列表。我们认为这是一种错配：下游语言模型实际上以一个集合为条件，而选择问题在本质上是几何性的。我们提出JKO-RAG，将重排序框架化为通过Jordan–Kinderlehrer–Otto（JKO）邻近格式、在Wasserstein-2梯度流下最小化自由能泛函 F(p)=相关性+熵+冗余度。其基础度量 C_ij=(1-cos⟨z_i,z_j⟩)² 编码了嵌入流形的语义几何。我们的核心贡献是一个线性响应理论，解释了为什么Wasserstein几何有帮助：Wasserstein检索映射与KL检索映射仅在邻近Hessian上存在差异——对W²而言是稠密的且具备几何感知能力，对KL而言是对角的且对几何不敏感——这一差异抑制了查询改写所引起的质量输运。该理论给出了一个可证伪的预测：稳定性优势……（摘要在此处截断）

    arXiv:2607.24776v2 Announce Type: replace-cross  Abstract: RAG pipelines return a \emph{ranked list} of passages. We argue this is a mismatch: the downstream language model conditions on a \emph{set}, and the selection problem is fundamentally geometric. We propose \jko, which frames reranking as minimising a free-energy functional $F(p)=\text{relevance}+\text{entropy}+\text{redundancy}$ under Wasserstein-2 gradient flow via the Jordan--Kinderlehrer--Otto proximal scheme. The ground metric $C_{ij}=(1-\cos\langle z_i,z_j\rangle)^2$ encodes the semantic geometry of the embedding manifold. Our central contribution is a \emph{linear-response theory} explaining \emph{why} the Wasserstein geometry helps: the Wasserstein and KL retrieval maps differ only in their proximal Hessian -- dense and geometry-aware for $W^2$, diagonal and geometry-blind for KL -- and this difference damps the mass transport that query paraphrase induces. The theory yields a falsifiable prediction: the stability advan
    
[^310]: 自动做市商中基于库存的执行与强化学习

    Inventory-Based Execution and Reinforcement Learning in Automated Market Makers

    [https://arxiv.org/abs/2607.10960](https://arxiv.org/abs/2607.10960)

    该论文提出了一种对未完成库存平方收费的单参数执行规则，在带动态费用的自动做市商大额订单执行中，相较线性收费在17种市场设置下平均降低7至20个基点的实现缺口，并在尾部风险（CVaR95）上于全部51种组合中优于等额分片策略。

    

    我们研究了在具有动态费用的自动做市商中执行大额订单的问题。在一个包含两个竞争资金池、费用敏感订单流和套利行为的模拟市场中，我们比较了简单规则与强化学习。我们提出了一种单参数规则，对尚未买入的库存的平方进行收费。该形式是从四个候选方案中选出的，可以解读为完成订单的近似成本。在17种市场设置中（每种均经过调优），在八种可能动作的设定下，相对于线性收费，该规则将平均实现缺口降低了7至20个基点。更细的交易规模与灵活的路由在基线情形下共同额外节省5至15个基点，但当交易者在每一步中最后行动时，等额分片反而具有最低的平均成本。当两者都针对均值与尾部成本的混合目标进行调优时，该规则在全部51种市场与行动顺序组合中都比等额分片具有更低的CVaR95，尽管并不总是优于线性收费。

    arXiv:2607.10960v2 Announce Type: replace  Abstract: We study the execution of large orders in automated market makers with dynamic fees. In a simulated market with two competing pools, fee-sensitive order flow, and arbitrage, we compare simple rules with reinforcement learning. We propose a one-parameter rule that charges for the square of the inventory not yet bought. Its form was selected among four candidates and can be read as an approximate cost of completing the order. With eight possible actions, it lowers mean implementation shortfall by 7 to 20 basis points relative to a linear charge across 17 market settings, both tuned in each. Finer trade sizes and flexible routing jointly save a further 5 to 15 basis points at baseline, but equal slices then have the lowest mean when the trader acts last in each step. When both are tuned for a mix of mean and tail cost, the rule has a lower CVaR95 than equal slices in all 51 combinations of market and ordering, though not always than a l
    
[^311]: 基于最新振荡与宇宙学数据重新审视中微子质量矩阵的单零元与双零元结构

    Revisiting One-Zero and Two-Zero Neutrino Mass Textures in Light of Recent Oscillation and Cosmological Data

    [https://arxiv.org/abs/2607.08384](https://arxiv.org/abs/2607.08384)

    在最新振荡与宇宙学数据约束下系统筛选中微子质量矩阵的单零元和双零元结构，发现加入CMB+BAO强约束后仅A系列双零元结构仍可行，而B系列结构预言狄拉克CP相位接近π/2或3π/2并可通过未来无中微子双贝塔衰变实验检验。

    

    我们在当前实验和宇宙学约束下重新审视中微子质量矩阵的单零元与双零元结构。利用最新的中微子振荡参数结果、中微子质量总和的宇宙学上限、有效电子中微子质量的运动学上限以及无中微子双贝塔衰变的限制，我们确定了唯象上可行的纹理结构。对于双零元结构，如果仅施加CMB对中微子质量总和的上限，若干结构仍然可行。其中，B系列结构对狄拉克CP相位呈现出特征性预言，δ_CP位于π/2和3π/2附近，并且处于未来无中微子双贝塔衰变实验的可探测范围内。然而，当加入更强的CMB+BAO约束时，只有A系列结构仍然可行。因此，我们还使用机器学习技术对单零元结构进行了分析。

    arXiv:2607.08384v2 Announce Type: replace-cross  Abstract: We revisit one-zero and two-zero textures of the neutrino mass matrix under current experimental and cosmological constraints. We identify the phenomenologically viable texture structures using the latest results on neutrino oscillation parameters, the cosmological bound on the sum of neutrino masses, the kinematic bound on the effective electron-neutrino mass, and limits from neutrinoless double-beta decay. For two-zero textures, several structures are still allowed if only the CMB bound on the neutrino mass sum is imposed. Among them, the $B$-series textures show a characteristic prediction for the Dirac CP phase, with $\delta_{\rm CP}$ lying around $\pi/2$ and $3\pi/2$, and are within the reach of future neutrinoless double-beta decay searches. When the stronger CMB+BAO constraint is included, however, only the $A$-series textures remain viable. Therefore, we also analyze one-zero textures by using machine learning technique
    
[^312]: FAR：面向测试时恢复与持续策略改进的故障感知重试

    FAR: Failure-Aware Retry for Test-Time Recovery and Continual Policy Improvement

    [https://arxiv.org/abs/2607.01111](https://arxiv.org/abs/2607.01111)

    提出故障感知重试框架FAR，通过故障对比偏好适应与轻量动作扰动让机器人在测试时从失败中学习并自主恢复任务，同时将成功恢复轨迹纳入训练实现持续策略改进，成功率平均提升17.6%。

    

    机器人策略在真实环境中部署时不可避免地会遇到失败。简单的重试往往重复同样的错误，而许多现有的恢复方法则依赖于人工干预。本文提出了故障感知重试，这是一个使机器人能够在测试时从之前的失败中学习、相应地调整自身行为、并最终自主完成任务的框架。FAR结合了两项技术：故障对比偏好适应，即从失败中构建偏好学习数据，引导策略远离之前不成功的行为；以及在重试期间施加轻量级的动作扰动，以鼓励局部探索。我们进一步将成功的恢复轨迹纳入训练循环，以实现持续的策略改进。在仿真和真实世界操作任务上的实验表明，FAR显著提升了成功率和鲁棒性，平均提升达17.6%以上。

    arXiv:2607.01111v2 Announce Type: replace-cross  Abstract: Robot policies inevitably encounter failures when deployed in real environments. Naive retries often repeat the same mistakes, while many existing recovery methods rely on human intervention. In this paper, we propose Failure-Aware Retry (FAR), a framework that enables robots to learn from previous failures at test time, adapt their behavior accordingly, and eventually complete the task autonomously. FAR combines Failure-Contrastive Preference Adaptation, which constructs preference learning data from failures to steer the policy away from previously unsuccessful behaviors, with lightweight action perturbations during retries to encourage local exploration. We further incorporate successful recovery trajectories into a training loop for continual policy improvement. Experiments in both simulation and real-world manipulation tasks show that FAR substantially improves success rates and robustness, with average gains of 17.6% over
    
[^313]: RocketPFN：通过上下文学习实现准确的时间序列分类

    RocketPFN: Accurate Time Series Classification via In-Context Learning

    [https://arxiv.org/abs/2606.21786](https://arxiv.org/abs/2606.21786)

    RocketPFN将随机卷积特征提取（Rocket）与预训练表格基础模型TabPFN v2.5的上下文内分类相结合，在无需针对目标数据集拟合任何参数的情况下，达到了与最强方法HC2相当的平均准确率，并显著优于MOMENT、Mantis等现有时间序列分类基础模型。

    

    我们提出了RocketPFN，这是一种时间序列分类流水线，它将随机卷积特征提取（Rocket）与通过预训练表格基础模型（TabPFN v2.5）进行的上下文内分类相结合。在92个最多包含10个类别的UCR数据集上（30次重采样协议），RocketPFN达到了与HC2（该数据档案上最强的已发表方法）相同的平均准确率（0.900），且未检测到统计学上的显著差异（Wilcoxon符号秩检验，p=0.50），同时无需针对目标数据集拟合任何参数，每次折叠的中位推理时间为30秒。它还显著优于HC2集成中的每一个单独分类器。另一项对比涉及时间序列分类（TSC）基础模型：当使用相同的下游分类器时，RocketPFN在使用更少提取特征且无需针对目标数据集拟合任何参数的情况下，显著优于MOMENT、Mantis和MantisV2（每种情况下p<0.001）。

    arXiv:2606.21786v2 Announce Type: replace  Abstract: We introduce RocketPFN, a pipeline for time series classification that combines random convolutional feature extraction (Rocket) with in-context classification via a pretrained tabular foundation model (TabPFN v2.5). On 92 UCR datasets with at most 10 classes (30-resample protocol), RocketPFN reaches the same mean accuracy as HC2, the strongest published method on the archive (0.900), and no statistically significant difference was detected (Wilcoxon signed-rank, p=0.50), with no parameters fitted to the target dataset and a median inference time of 30 seconds per fold. It also significantly outperforms every individual classifier in the HC2 ensemble. A separate comparison concerns TSC foundation models: when paired with the same downstream classifier, MOMENT, Mantis, and MantisV2 are all significantly outperformed by RocketPFN using fewer extracted features and no parameters fitted to the target dataset (p<0.001 in each case). This 
    
[^314]: 反转贝尔曼方程：从Q值到世界模型

    Inverting the Bellman Equation: From $Q$-Values to World Models

    [https://arxiv.org/abs/2606.21173](https://arxiv.org/abs/2606.21173)

    本文打破了基于模型与免模型强化学习的传统界限，证明了基于价值的智能体在足够丰富的奖励函数集合上训练时会隐式编码唯一且准确的世界模型，并提出P-learning方法（Q-learning的逆过程）从智能体的Q值、策略和奖励中提取该环境模型。

    

    基于模型和免模型的强化学习传统上被视为两种独立的范式：免模型智能体通常不去学习转移核 $P$ 的模型，而是估计与特定策略和奖励相绑定的价值函数。在本文中，我们挑战了这一二分法，证明了在足够丰富的奖励函数集合上训练的基于价值的智能体（例如使用目标条件强化学习）会隐式地编码一个唯一且准确的世界模型。为了在实践中提取这一模型，我们引入了 $P$-learning，它是 Q-learning 的逆过程类似物，通过从智能体的Q值、策略和奖励中进行采样，来解码其对环境的内部模型。随后，我们给出了关于目标类型和数量的充分条件，在这些条件下智能体能够编码真实的转移核 $P$，这些条件涵盖了有限或连续状态空间上的随机和确定性MDP。即使当我们的假设条件不满足时，我们也通过实验实证验证了该方法的有效性。

    arXiv:2606.21173v2 Announce Type: replace-cross  Abstract: Model-based and model-free reinforcement learning are traditionally viewed as separate paradigms: instead of learning a model of the transition kernel $P$, model-free agents typically estimate value functions tied to a specific policy and reward. In this paper, we challenge this dichotomy by proving that value-based agents trained on a sufficiently rich set of reward functions, e.g. using goal-conditioned RL, implicitly encode a unique and accurate world model. To extract this model in practice, we introduce $P$-learning, an inverse analogue to $Q$-learning that samples from an agent's $Q$-values, policies and rewards to decode its internal model of the environment. We then provide sufficient conditions on the type and number of goals for which agents encode the true kernel $P$, covering both stochastic and deterministic MDPs over finite or continuous state spaces. Even when our assumptions are violated, we empirically demonstr
    
[^315]: KATANA：一种将卡尔曼滤波器快速、低功耗地映射到边缘 NPU 上的实时跟踪方法

    KATANA: A Fast, Low-Power Mapping of Kalman Filters onto Edge NPUs for Real-Time Tracking

    [https://arxiv.org/abs/2606.14992](https://arxiv.org/abs/2606.14992)

    KATANA 提出了一种将 LKF/EKF 卡尔曼滤波器高效映射到边缘 NPU 上的方法，以实现满足实时性和低功耗约束的多目标跟踪状态估计。

    

    状态估计是每一个实时跟踪系统的闭环核心，应用涵盖从雷达监视、反无人机防御到自动驾驶和机器人技术。这些系统部署在边缘平台上：防御系统安装在车辆和无人机上，民用系统则运行在汽车和手持设备中。在这些场景下，计算每多消耗一瓦的功率都会缩短任务持续时间或运行范围。由此产生两个硬性约束：每条新的测量值必须在下一个控制周期到来之前完成融合，且总计算量必须限制在严格的电池和热功耗范围内。线性卡尔曼滤波器（LKF）和扩展卡尔曼滤波器（EKF）是这类系统中的主流估计器，但目前它们几乎只在 CPU 上执行，而 CPU 会串行化多目标跟踪（MOT）更新；或者使用定制的 FPGA/ASIC 加速器，但那会延长设计周期。当代 AI PC 片上系统（SoC），如英特尔酷睿 Ultra 第一代和第二代，集成了低功耗、数据并行的 N……（摘要在此处被截断）

    arXiv:2606.14992v2 Announce Type: replace-cross  Abstract: State estimation is the closed-loop core of every real-time tracking system, from radar surveillance and counter-UAV defense to autonomous driving and robotics. These deployments run on edge platforms, where defense systems mount on vehicles and drones, and civilian pipelines live on cars and handheld devices. Here, every additional watt of compute erodes mission duration or operational range. Two hard constraints follow: each new measurement must be fused before the next control cycle, and the total compute must fit within a strict battery and thermal power envelope. The Linear and Extended Kalman Filters (LKF, EKF) are dominant estimators on these systems, but today they execute almost exclusively on CPUs, which serialize multi-object tracking (MOT) updates, or on custom FPGA/ASIC accelerators that lengthen design cycles. Contemporary AI-PC SoCs, like the Intel Core Ultra Series 1 and 2, integrate a low-power, data-parallel N
    
[^316]: 通过分数函数连接数据驱动先验以进行后验采样——比较综述与实验研究

    Bridging data-driven priors via the score function for posterior sampling -- Comparative review and experimental study

    [https://arxiv.org/abs/2606.14800](https://arxiv.org/abs/2606.14800)

    本文通过分数函数将贝叶斯逆问题中多种数据驱动先验（去噪正则化、归一化流先验、分数生成模型和凸脊正则化器）统一到同一框架下，使它们能够集成到同一后验采样算法中，并在图像修复、超分辨率及地质图像恢复任务中验证了其有效性。

    

    本文综述了贝叶斯逆问题中常用的多种流行的数据驱动先验如何通过其各自的分数函数得以统一。通过在这一共同视角下构建这些先验，我们表明它们可以直接且有效地集成到最近提出的一种采样算法中。通过考察几种数据驱动先验，即去噪正则化、基于归一化流的先验、基于分数的生成模型以及凸脊正则化器，展示了这一共同框架的适用性。针对这四种特定先验，在图像修复和单幅图像超分辨率任务中评估了该方法的性能。这些结果以及在地质场景下采集的真实图像恢复中获得的结果都证明了该方法的高效性。这一统一框架被证明足够通用，能够处理后验分布……

    arXiv:2606.14800v2 Announce Type: replace-cross  Abstract: This paper reviews how a diverse set of popular data-driven priors commonly used in Bayesian inverse problems can be unified through their respective score functions. By framing these priors under this common perspective, we show that they can benefit from their straightforward and effective integration into a recently proposed sampling algorithm. The applicability of this common framework is illustrated by considering several data-driven priors, namely regularization-by-denoising, normalizing flow-based priors, score-based generative models, and convex-ridge regularizers. For these four particular priors, the performance of the method is evaluated when conducting image inpainting and single image super-resolution. These results, as well as those obtained when restoring real images acquired in a geological context, demonstrate the efficiency of the method. This unified framework proves versatile enough to handle posterior distr
    
[^317]: 面向上下文LLM级联的在线潘多拉魔盒

    Online Pandora's Box for Contextual LLM Cascading

    [https://arxiv.org/abs/2606.07392](https://arxiv.org/abs/2606.07392)

    该论文提出了一种在线上下文潘多拉魔盒模型，用于LLM级联中的自适应查询和选择，通过直接建模预留索引而非完整分布，以应对输出介导的反馈结构。

    

    arXiv:2606.07392v2 公告类型：替换交叉  摘要：受大型语言模型（LLM）级联的启发，我们提出了一种在线上下文潘多拉魔盒模型，用于自适应查询和选择LLM API。在每个周期中，决策者观察一个请求上下文，并面临一个两阶段决策问题。在查询阶段，决策者依次查询API，每次查询会揭示一个生成的输出，并且决策者会产生（依赖于输出的）成本。在选择阶段，决策者选择一个生成的输出进行部署，并且只观察到所部署输出的下游奖励。这种输出介导的反馈结构不同于经典的在线上下文潘多拉魔盒模型，在后者中，打开一个盒子会直接揭示其奖励。我们不是估计每个API的完整条件输出和成本分布，而是直接建模预留索引，并为查询阶段开发一种学习方法。具体来说，我们施加一个参数化假设...

    arXiv:2606.07392v2 Announce Type: replace-cross  Abstract: Motivated by Large Language Model (LLM) cascading, we propose an online contextual Pandora's Box model for adaptively querying and selecting LLM APIs. In each period, a decision-maker observes a request context and faces a two-phase decision problem. In the query phase, the decision-maker sequentially queries APIs, where each query reveals a generated output and the decision-maker incurs an (output-dependent) cost. In the selection phase, the decision-maker selects one of the generated outputs to deploy and observes only the downstream reward of the deployed output. This output-mediated feedback structure differs from classical online contextual Pandora's Box models, in which opening a box directly reveals its reward.   Rather than estimating the full conditional output and cost distributions of each API, we directly model the reservation index and develop a learning approach for the query phase. Specifically, we impose a param
    
[^318]: 分数哈密顿量：将扩散映射到绝热输运

    The Score Hamiltonian: Mapping Diffusion to Adiabatic Transport

    [https://arxiv.org/abs/2606.05217](https://arxiv.org/abs/2606.05217)

    该论文建立了退火朗之万采样与“分数哈密顿量”薛定谔算符基态绝热输运之间的精确对应，据此提出误差由分数匹配误差除以谱隙（即数据密度庞加莱常数倒数）控制的采样误差界，并设计了最小化追踪误差的绝热朗之万退火调度。

    

    我们建立了退火朗之万采样与一类薛定谔算符基态绝热输运之间的精确对应关系，这类算符由学习到的分数的量子势构建，我们称之为分数哈密顿量。这一对应关系为具有时变势的福克-普朗克方程给出了绝热追踪界。我们引入了绝热朗之万动力学，其退火调度可最小化由此产生的上确界追踪界，并建立了与领先阶滞后相匹配的准稳态下界。随后，我们将该框架应用于基于分数的扩散模型中使用学习到的分数进行采样。对于保守的学习分数，绝热极限下的平方总变差误差由平方分数匹配误差除以分数哈密顿量谱隙所界定，该谱隙等于数据密度庞加莱常数的倒数。一族例子达到了终端重构界。

    arXiv:2606.05217v5 Announce Type: replace-cross  Abstract: We establish an exact correspondence between annealed Langevin sampling and adiabatic transport of ground states for a family of Schr\"odinger operators we call Score Hamiltonians, built from the learned score's quantum potential. This correspondence yields adiabatic tracking bounds for Fokker-Planck equations with time-varying potentials. We introduce Adiabatic Langevin dynamics with an annealing schedule that minimizes the resulting supremum tracking bound, and establish a quasi-steady lower bound matching the leading-order lag. We then apply this framework to sampling with learned scores in score-based diffusion models. For conservative learned scores, the squared total variation error in the adiabatic limit is bounded by the squared score-matching error divided by the Score Hamiltonian spectral gap, equal to the inverse Poincar\'e constant of the data density. A family of examples attains the terminal reconstruction bound u
    
[^319]: 基于任意时点有效推断修正在线决策树的分裂选择

    Correcting Split Selection in Online Decision Trees via Anytime-Valid Inference

    [https://arxiv.org/abs/2605.31239](https://arxiv.org/abs/2605.31239)

    本文提出基于任意时点有效推断的方法来修正在线决策树的分裂选择，解决了传统霍夫丁树因使用数据依赖停止规则而导致固定样本统计保证失效、错误分裂概率可能趋近于1的问题，实现了在任意数据流（包括非平稳场景）下对错误分裂概率的有效控制。

    

    基于装袋的集成方法，尤其是自适应随机森林，是从数据流中学习时表现最强的方法之一。这些方法的共同点在于它们都依赖霍夫丁树作为基学习器——霍夫丁树通过使用集中不等式检验某个候选分裂是否显著优于其他备选方案，从而增量式地构建决策树。尽管这些方法在实证上取得了成功，但大多数现有变体缺乏有效的统计保证：它们的分析依赖于固定样本的集中界，而分裂决策却采用数据依赖的停止规则来做出，这使得上述统计保证失效，并可能使错误分裂的概率趋近于1。我们提出了一种基于任意时点有效推断的原理性替代方法。我们的方法提供：（i）在任意数据流（包括非平稳场景）下对错误分裂的任意时点有效控制；（ii）在预设条件下的有限承诺时间（摘要在此处被截断）。

    arXiv:2605.31239v2 Announce Type: replace-cross  Abstract: Bagging-based ensembles, most notably Adaptive Random Forests, are among the strongest performers for learning from data streams. A common denominator across these methods is their reliance on Hoeffding Trees as base learners, which grow decision trees incrementally by testing whether a candidate split is significantly better than its alternatives using concentration inequalities. Despite their empirical success, most existing variants lack valid statistical guarantees. Their analyses rely on fixed-sample concentration bounds, while split decisions are made using data-dependent stopping rules, which invalidates these guarantees and can drive the probability of incorrect splits to one. We introduce a principled alternative based on \emph{anytime-valid inference}. Our method provides: (i) anytime-valid control of false splits under arbitrary data streams, including non-stationary settings; (ii) finite commitment time under a pred
    
[^320]: ESPO：早停近端策略优化

    ESPO: Early-Stopping Proximal Policy Optimization

    [https://arxiv.org/abs/2605.29860](https://arxiv.org/abs/2605.29860)

    ESPO通过仅复用采样中已计算的logits实时检测推理轨迹的失败征兆并提前终止展开，将截断轨迹视为带终止惩罚的失败状态并经GAE传播，从而在不需额外奖励模型或人工标注的情况下节省计算并降低估计噪声。

    

    当推理轨迹变得无法挽回时，标准的强化学习算法仍会继续生成，直到产生序列结束（EOS）标记或达到展开上限。这会浪费计算资源，并因失败后的标记引入估计噪声。我们提出了ESPO（早停近端策略优化），它能够实时识别可能失败的轨迹并提前终止展开。在每一步生成中，ESPO仅利用采样过程中已经计算出的logits来计算替代遗憾值，当归一化并平滑处理后的偏差超过一个依赖于critic的阈值时即终止生成。被截断的轨迹被视为吸收性失败状态，在检测到的停止步骤处施加终止惩罚，并通过GAE（广义优势估计）在保留的前缀中传播，无需额外的奖励模型或人工标注。在来自两个模型系列的三个骨干模型上，在数学推理和代码生成（任务上）……

    arXiv:2605.29860v2 Announce Type: replace-cross  Abstract: When a reasoning trajectory becomes unrecoverable, standard reinforcement learning algorithms still generate until an end-of-sequence (EOS) token is generated or the rollout horizon is reached. This can waste computation and add estimation noise from post-failure tokens. We propose ESPO (Early-Stopping Proximal Policy Optimization), which identifies likely trajectory failures on-the-fly and terminates rollouts early. At each generation step, ESPO computes a surrogate regret using only the logits already computed during sampling, and terminates when the normalized, smoothed deviation exceeds a critic-dependent threshold. Truncated trajectories are treated as absorbing failure states with a terminal penalty at the detected stopping step, propagated through the retained prefix by GAE, without an additional reward model or human annotation. Across three backbones from two model series, on both mathematical reasoning and code genera
    
[^321]: 从上下文蒸馏到潜在记忆管理：选择与激活蒸馏后的记忆

    From Context Distillation to Latent Memory Management: Selecting and Activating Distilled Memories

    [https://arxiv.org/abs/2605.28889](https://arxiv.org/abs/2605.28889)

    该论文将上下文蒸馏扩展为潜在记忆管理框架，通过缓存兼容的LoRA适配器存储文档记忆，结合外部检索、内部路由与Self-Gating机制来选择并激活记忆，在多数据集上持续优于top-1检索。

    

    上下文蒸馏将文档内化到模型参数中，使得在提示中无需包含原文即可回答相关问题。先前的工作主要关注将单个文档写入记忆，而部署一组记忆则引入了两个决策：选择哪条记忆，以及是否激活它。我们将这一问题形式化为潜在记忆管理，并提出了缓存兼容的上下文蒸馏方法，该方法将文档存储为独立的LoRA适配器，这些适配器运行在来自冻结基础模型的共享查询前缀KV缓存上。在无需重新计算查询前缀的情况下，外部检索构成候选集，内部路由选择其中一个候选，而Self-Gating（自门控）机制则决定是激活该记忆还是回退到基础模型。在NarrativeQA、SQuAD和LongBench数据集上的实验表明，路由机制持续优于top-1检索，Self-Gating在支持文档特定问答的同时基本保持了与上下文无关的准确性，且相同的选择机制…

    arXiv:2605.28889v2 Announce Type: replace-cross  Abstract: Context distillation internalizes documents into model parameters so queries can be answered without prompting with the text. While prior work focuses on writing a single document into memory, deploying a collection of memories introduces two decisions: which memory to select and whether to activate it. We formulate this as latent memory management and introduce cache-compatible context distillation, which stores documents as independent LoRA adapters operating on a shared query-prefix KV cache from the frozen base model. Without recomputing the query prefix, external retrieval forms a candidate set, internal routing selects one candidate, and Self-Gating decides whether to activate it or fall back to the base model. Across NarrativeQA, SQuAD, and LongBench, routing consistently outperforms top-1 retrieval, Self-Gating largely preserves context-agnostic accuracy alongside document-specific QA, and the same selection mechanism i
    
[^322]: 类别覆盖驱动表格基础模型的低预算无标签上下文选择

    Class Coverage Drives Low-Budget Label-Free Context Selection for Tabular Foundation Models

    [https://arxiv.org/abs/2605.27254](https://arxiv.org/abs/2605.27254)

    在极低标注预算下，无标签上下文选择器优于随机选择的关键在于类别覆盖度，而基于无监督先验拟合网络潜在空间贪心 K-Center 的 LUCoS 方法在 38 个分类数据集上显著超越了其他无标签选择器。

    

    表格基础模型（Tabular Foundation Model, TFM）使用带标签的样本作为上下文来进行预测。当标注预算很小时，样本的选择会显著影响模型性能。在冷启动场景下，这一选择必须在任何标签存在之前完成，而表格实例选择通常依赖原始特征之间的距离，但由于特征类型异构、尺度混杂，这种距离度量并不可靠。我们假设，在这种极小预算下，无标签选择器之所以优于随机选择，主要是因为其选出的上下文涵盖了更多的类别。我们通过 LUCoS（Latent Unsupervised Context Selection，潜在空间无监督上下文选择）来检验这一假设，该方法在无监督先验拟合网络的潜在空间中应用贪心 K-Center 算法。我们在 TabArena 的 38 个分类数据集上，将 LUCoS 与五种无标签选择器（K-Medoids、K-Center、MaxHerding、RDSS 和 ZCore）进行比较，每种选择器分别在原始特征空间和潜在空间中应用。只有 LUCoS 显著优于（后文被截断）。

    arXiv:2605.27254v2 Announce Type: replace-cross  Abstract: A Tabular Foundation Model (TFM) uses labeled examples as context to make predictions. When the labeling budget is small, the choice of examples can strongly affect performance. In the cold-start setting this choice must be made before any label exists, and tabular instance selection usually relies on distances between raw features, which heterogeneous types and mixed scales make unreliable. We hypothesize that, at such budgets, a label-free selector beats random selection mainly because its contexts contain more of the classes. We test this hypothesis with LUCoS (Latent Unsupervised Context Selection), which applies greedy K-Center in the latent space of an unsupervised Prior-Fitted Network. We compare LUCoS with five label-free selectors (K-Medoids, K-Center, MaxHerding, RDSS and ZCore), each applied in both the original and the latent space, on the 38 classification datasets of TabArena. Only LUCoS significantly outperforms 
    
[^323]: 面向技能感知人才推荐的可解释CF-RL-TOPSIS融合模型

    An Interpretable CF-RL-TOPSIS Fusion Model for Skills-Aware Talent Recommendation

    [https://arxiv.org/abs/2605.24155](https://arxiv.org/abs/2605.24155)

    本研究提出了一种可解释的CF-RL-TOPSIS融合模型，通过整合协同过滤、强化学习和熵权TOPSIS三种方法进行技能感知的人才推荐，在两个公开ICT人才数据集上显著优于现有基准方法。

    

    有效的技能感知人才推荐必须平衡行为转换模式、轨迹敏感的适应性以及可审查的职业层级标准。然而，关于这些信号如何相互作用的公开基准证据仍然有限。本研究提出CF-RL-TOPSIS，这是一种可解释的后期融合模型，它集成了一个转换感知的协同过滤分支、一个紧凑的强化学习式职业族老虎机分支，以及一个由六个语义代理指标构建的熵权TOPSIS分支；经验证筛选的融合系数保持可审计性。该模型在两个冻结的公开ICT人才历史基准数据集JobHop和Karrierewege上进行评估，采用重复的时间顺序top-5排名和配对Wilcoxon检验。在JobHop数据集上，完整的混合模型达到NDCG@5 = 0.3040 ± 0.0073，并显著超越了repeat-last、item Markov、转换感知协同过滤、CF+TOPSIS混合模型、GRU4Rec和SAS等基线方法。

    arXiv:2605.24155v2 Announce Type: replace-cross  Abstract: Effective skills-aware talent recommendation must balance behavioral transition patterns, trajectory-sensitive adaptation, and inspectable occupation-level criteria. Evidence from public benchmarks on how these signals interact, however, remains limited. This study proposes CF-RL-TOPSIS, an interpretable late-fusion model that integrates a transition-aware collaborative branch, a compact reinforcement-style occupation-family bandit, and an entropy-weighted TOPSIS branch constructed from six semantic proxies; the validation-selected fusion coefficients remain auditable. The model is evaluated on two frozen public ICT talent-history benchmarks, JobHop and Karrierewege, using repeated chronological top-5 ranking and paired Wilcoxon tests. On JobHop the full hybrid attains NDCG@5 = 0.3040 +/- 0.0073 and significantly surpasses repeat-last, item Markov, transition-aware collaborative filtering, the CF+TOPSIS hybrid, GRU4Rec, and SAS
    
[^324]: 追踪SMILES翻译模型中手性的涌现过程

    Tracing the Emergence of Chirality in SMILES Translation Models

    [https://arxiv.org/abs/2605.09949](https://arxiv.org/abs/2605.09949)

    本文通过在2亿多个化合物上训练SMILES翻译模型并以密集检查点追踪训练过程，首次揭示了手性标记准确率在长时间平台期后突然“跳升”的可复现现象，并通过注意力动态与潜在空间几何分析证实手性学习主要由编码器驱动。

    

    化学语言模型（CLM）如何从分子字符串中学习化学含义仍然是一个悬而未决的问题。手性为此提供了一个极具挑战性的测试案例，因为对映体在药理活性和毒性方面可能存在巨大差异，然而化学语言模型往往难以可靠地区分手性构型。我们在超过2亿个化合物上训练了用于SMILES翻译的自回归Transformer编码器-解码器模型，并使用密集间隔的检查点追踪手性学习过程。在所有测试的模型变体中，我们观察到一个可复现的“跳升”现象：手性标记的准确率在经历长时间的平台期后急剧上升，尽管所有变体最终都能近乎完美地翻译短的手性SMILES字符串。对注意力动态、残差流轨迹和潜在空间几何结构的分析支持一种以编码器为中心的机制。手性标记的表示在向量范数和方向稳定性方面表现出短暂的下降与恢复（摘要原文在此处截断）。

    arXiv:2605.09949v2 Announce Type: replace  Abstract: How chemical language models (CLMs) learn chemical meaning from molecular strings remains an open question. Chirality provides a demanding test case because enantiomers can differ greatly in pharmacological activity and toxicity, yet CLMs often struggle to distinguish chiral configurations reliably. We trained autoregressive Transformer encoder-decoder models for SMILES translation on more than 200 million compounds and tracked chiral learning using closely spaced checkpoints. Across all tested model variants, we observed a reproducible jump-up in which chiral-token accuracy rose sharply after a long plateau, even though all variants ultimately achieved near-perfect translation of short chiral SMILES. Analyses of attention dynamics, residual-stream trajectories, and latent-space geometry support an encoder-centered mechanism. Chiral-token representations showed a transient decrease and recovery in vector norm and directional stabilit
    
[^325]: 指数调度在平均意义上是最优的吗？

    Are Exponential Schedules Best on Average?

    [https://arxiv.org/abs/2605.09781](https://arxiv.org/abs/2605.09781)

    该论文研究了随机停止时间下的平均损失问题，表明当确定性调度需要在所有较大的时间期限下保持较小的平均损失时，合适的指数调度在平均意义上是最优的。

    

    若干相同的处理器以选定长度的运行来处理若干问题。一次运行不间断地停留在同一个处理器上，多个处理器可以同时处理同一个问题，且只有完成的运行才能给出答案。工作会在一个随机时刻停止，此时需要对一个问题（均匀随机选取且独立于该停止时刻）给出答案。损失定义为经过的时间除以该问题最长已完成运行的长度。指数调度按顺序轮流服务问题和处理器且不产生空闲时间，其运行长度按固定比例因子增长；已知对于合适的比例因子，指数调度能够最小化最坏情况下的损失。本文研究了当停止时间在某个期限之前均匀分布时的平均损失。首先，我们省略固定时刻之前的所有内容，在该时刻每个问题都已获得答案。如果一个确定性调度需要在所有较大的时间期限下保持较小的平均损失，那么一个合适的指数调度是……

    arXiv:2605.09781v3 Announce Type: replace-cross  Abstract: Several identical processors work on several problems in runs of chosen lengths. A run stays on one processor without interruption, several processors may work on the same problem at the same time, and only completed runs give answers. The work is stopped at a random time, and an answer to one problem, chosen uniformly and independently of this time, is needed. The loss is the elapsed time divided by the length of the longest completed run for this problem. Exponential schedules serve problems and processors in turn without idle time, with run lengths growing by a constant factor; for a suitable factor they are known to minimise the worst-case loss. We study the average loss when the stopping time is uniform up to a horizon. First we leave out everything before a fixed time at which every problem has an answer. If one deterministic schedule has to keep the average small at all large horizons, a suitable exponential schedule is 
    
[^326]: 重新审视熵正则化Actor-Critic中的混合策略

    Revisiting Mixture Policies in Entropy-Regularized Actor-Critic

    [https://arxiv.org/abs/2605.09157](https://arxiv.org/abs/2605.09157)

    本文提出边缘化重新参数化（MRP）估计器来解决混合策略缺乏低方差重新参数化技巧的问题，使熵正则化Actor-Critic算法中的混合策略显著优于基于似然比的方法，从而证明了混合策略在连续动作强化学习中的实用价值。

    

    在连续动作强化学习中，混合策略在理论上比单峰策略具有更大的灵活性，但这种复杂性带来的实际收益仍然难以捉摸。混合策略明显缺席于大多数最先进的算法，这引发了一个根本性问题：额外的表示开销究竟是否有用？我们证明了增强的灵活性在理论上可以提升解的质量和熵鲁棒性。然而，像SAC这样的标准算法并未利用这些优势。一个核心问题在于混合分布缺乏低方差的重新参数化技巧，而这是高斯策略所享有的便利。为此，我们提出了一种边缘化重新参数化（MRP）估计器，并在简化的老虎机设置中证明了它比标准的似然比（LR）方法具有更低的方差。我们的实验表明，MRP混合策略在Gym MuJoCo环境中显著优于其LR对应方法。

    arXiv:2605.09157v2 Announce Type: replace-cross  Abstract: Mixture policies theoretically offer greater flexibility than unimodal policies in continuous action reinforcement learning, but the practical benefits of this complexity remain elusive. Mixture policies are notably absent from most state-of-the-art algorithms, raising a fundamental question: is the added representational overhead useful? We show that increased flexibility can theoretically enhance solution quality and entropy robustness. Yet standard algorithms like SAC do not leverage these advantages. A core issue is the lack of a low-variance reparameterization trick for mixtures, a luxury Gaussian policies enjoy. We propose a marginalized reparameterization (MRP) estimator to address this, proving it offers lower variance than the standard likelihood-ratio (LR) approach in a simplified bandit setting. Our experiments show that MRP mixture policies significantly outperform their LR counterparts in Gym MuJoCo, and that acros
    
[^327]: StreamPhy：基于状态空间模型的高维物理动力学流式推理

    StreamPhy: Streaming Inference of High-Dimensional Physical Dynamics via State Space Models

    [https://arxiv.org/abs/2605.07384](https://arxiv.org/abs/2605.07384)

    StreamPhy是一个端到端流式推断框架，通过数据自适应观测编码器、支持内存高效在线更新的结构化状态空间模型和FT-FiLM连续场解码器，实现了从非规则稀疏测量中实时高效准确地推断高维多模态物理场的演化。

    

    从非规则稀疏测量中实时推断高维、多模态（如时空）物理场的演化是科学与工程领域的一个基础性挑战。现有方法，包括基于扩散的生成模型和函数张量方法，通常在离线设置下运行、依赖完整的时间观测，或产生高昂的推理成本。我们提出StreamPhy，一个端到端框架，能够从传入的非规则稀疏测量中实现全场物理动力学的高效且准确的流式推断。该框架集成了一个对任意观测模式具有鲁棒性的数据自适应观测编码器、一个支持跨非规则时间间隔进行内存高效在线更新的结构化状态空间模型，以及一个用于连续场生成的表达能力强的函数张量特征级线性调制解码器。

    arXiv:2605.07384v4 Announce Type: replace  Abstract: Inferring the evolution of high-dimensional and multi-modal (e.g., spatio-temporal) physical fields from irregular sparse measurements in real time is a fundamental challenge in science and engineering. Existing approaches, including diffusion-based generative models and functional tensor methods, typically operate in offline settings, depend on full temporal observations, or incur substantial inference cost. We propose StreamPhy, an end-to-end framework that enables efficient and accurate streaming inference of full-field physical dynamics from incoming irregular sparse measurements. The framework integrates a data-adaptive observation encoder that is robust to arbitrary observation patterns, a structured state-space model that supports memory-efficient online updates across irregular time intervals, and an expressive Functional Tensor Feature-wise Linear Modulation (FT-FiLM) decoder for continuous-field generation. We prove that FT
    
[^328]: Anon：将自适应性外推超越SGD与Adam

    Anon: Extrapolating Adaptivity Beyond SGD and Adam

    [https://arxiv.org/abs/2605.02317](https://arxiv.org/abs/2605.02317)

    该论文提出Anon优化器，突破了SGD与Adam之间0到1的插值限制，首次实现在整个实数范围内连续外推自适应参数（如CNN需要负自适应性、Transformer需要γ≥1），并通过增量延迟更新机制保证超界情形下的稳定收敛。

    

    诸如Adam的自适应优化器与SGD等非自适应方法在不同架构上表现出不同的泛化能力。先前的可调优化器试图通过在SGD和Adam之间严格插值来弥合这一差距，实际上将自适应性限制在了0到1的界限之内。然而，这种受限的插值从根本上是不充分的：我们揭示了最优的自适应性往往需要外推，例如经典CNN需要负的自适应性，而Transformer需要至少为1的自适应性（γ ≥ 1）。对自适应性进行外推在理论上违反了严格的非递减预条件子假设，常常导致现有方法发散。为了突破这一障碍，我们提出了Anon，一种在整个实数范围内实现完全连续自适应性外推的优化器。为了保证在这些超界情形下的可证明稳定性，我们引入了增量延迟更新机制……

    arXiv:2605.02317v3 Announce Type: replace  Abstract: Adaptive optimizers such as Adam and non-adaptive methods like SGD exhibit distinct generalization capabilities across different architectures. Prior tunable optimizers attempt to bridge this gap by strictly interpolating between SGD and Adam, effectively confining adaptivity within the 0-to-1 bound. However, this restricted interpolation is fundamentally insufficient: we reveal that optimal adaptivity often requires extrapolation, such as negative adaptivity for classical CNNs and adaptivity of at least one ($\gamma \geq 1$) for Transformers. Extrapolating adaptivity theoretically violates the strict non-decreasing pre-conditioner assumption, often leading to divergence in existing methods. To break this barrier, we propose Anon, an optimizer that achieves fully continuous adaptivity extrapolation across the entire real-number spectrum. To guarantee provable stability in these out-of-bound regimes, we introduce Incremental Delay Upd
    
[^329]: TopoNTK：高阶学习的神经正切核理论

    TopoNTK: A Neural Tangent Kernel Theory of Higher-Order Learning

    [https://arxiv.org/abs/2605.01110](https://arxiv.org/abs/2605.01110)

    该论文提出了首个面向单纯形神经网络边信号的神经正切核理论TopoNTK，精确刻画了高阶交互如何影响训练稳定性与预测误差，并据此推导出一种直接优化可约简预测误差的新型损失函数。

    

    高阶相互作用在现实世界的网络中无处不在，然而人们对它们如何影响学习却知之甚少。我们提出了拓扑神经正切核，据我们所知，这是首个针对在边信号上运行的单纯形神经网络的神经正切核。我们证明，即使两个网络能够表示同一个目标，仅添加一个三角形也可能消除从观测到的边中学习的能力，并从根本上改变训练稳定性随网络宽度变化的缩放方式。有趣的是，对于由高阶相互作用生成的信号，我们可以在不观测任何缺失标签的情况下，精确计算出从零开始第一步归一化核步骤后预测误差的改进。我们进一步量化了在收敛时引入不必要交互的精确代价，并推导出一种直接优化可约简预测误差的新型损失函数。在五个真实世界网络上，保留已记录的高阶交互……

    arXiv:2605.01110v2 Announce Type: replace  Abstract: Higher-order interactions are ubiquitous in real-world networks, yet little is known about how they influence learning. We introduce the Topological Neural Tangent Kernel (TopoNTK), to our knowledge the first neural tangent kernel for simplicial neural networks operating on edge signals. We show that even when two networks can represent the same target, adding a single triangle can eliminate the ability to learn from observed edges and fundamentally alter how training stability scales with network width. Interestingly, for signals generated by higher-order interactions, we can compute the exact improvement in prediction error after the first normalized kernel step from zero without observing any missing labels. We further quantify the exact cost of introducing unnecessary interactions at convergence and derive a novel loss that directly optimizes the reducible prediction error. Across five real-world networks, preserving recorded hig
    
[^330]: 内存使用量持续增长直至结束的同质作业的启动时间

    Starting Times for Identical Jobs Whose Memory Use Grows Until They End

    [https://arxiv.org/abs/2605.00528](https://arxiv.org/abs/2605.00528)

    该论文研究了内存占用随执行单调增长直至结束的同质作业调度问题，提出了按到达顺序、以前一作业名义时间加固定间隔启动作业的规则，并给出了在内存约束下对所有到达序列都可行的最短间隔的计算方法。

    

    某些计算作业在运行期间会保留所占用的内存，并且可能在每一步都获取更多内存。一个例子是使用外部工具并将其状态保持到结束的语言模型任务。我们研究在一台内存至少能容纳其中一个此类作业的机器上，应该何时启动这些作业。所有作业需要相同的步数，从不被中断，并且具有相同的已知内存占用模式。内存在作业结束前从不减少，并且在最后一步为正值。作业在步骤的开始时刻到达。我们研究的规则按到达顺序依次处理作业。作业的名义启动时间是其到达时间；如果作业需等待，则名义时间为前一个作业的名义时间加上一个固定间隔。作业在这个名义时间启动，并向下取整为完整的步骤。我们展示了如何计算一个最短间隔，使得无论作业如何到达，内存使用都能保持在限制之内，并采用该间隔。对于任何其他遵守到达时间和内存约束的调度方案，即便是以完全信息制定的方案……（摘要在此处被截断）

    arXiv:2605.00528v3 Announce Type: replace-cross  Abstract: Some computing jobs keep their memory while they run and may acquire more with every step. One example is a language-model task that uses outside tools and keeps its state until the end. We ask when to start such jobs on a machine whose memory can hold at least one of them. All jobs take the same number of steps, are never interrupted and have the same known memory pattern. It never decreases before the end and is positive in the last step. Jobs arrive at the beginnings of steps. The rule that we study takes them in order of arrival. The nominal time of a job is its arrival or, if later, the nominal time of the previous job plus a fixed distance. The job starts at this time, rounded down to a whole step. We show how to compute the shortest distance that keeps the memory in use within the limit for all arrivals, and we use this distance. Consider any other plan that respects the arrivals and the memory, even one made with full k
    
[^331]: 奖励科学过程：面向智能体数据分析的过程级奖励建模

    Rewarding the Scientific Process: Process-Level Reward Modeling for Agentic Data Analysis

    [https://arxiv.org/abs/2604.24198](https://arxiv.org/abs/2604.24198)

    该论文提出DataPRM，一种环境感知的生成式过程奖励模型，能够作为主动验证器自主与环境交互以探测中间执行状态、发现数据分析智能体的静默错误，并通过反思感知的三元奖励机制避免错误惩罚合理的探索性行为。

    

    过程奖励模型（PRMs）在数学等静态领域中增强大语言模型（LLMs）推理能力方面取得了显著成功。然而，它们在动态数据分析任务中的潜力仍未得到充分探索。在本工作中，我们首先进行了一项实证研究，揭示了通用领域的PRM难以有效监督数据分析智能体。具体而言，它们无法检测“静默错误”——即不触发解释器异常却产生错误结果的逻辑缺陷——并且会错误地惩罚探索性行为，将必要的试错探索误判为执行失败。为弥合这一差距，我们提出了DataPRM，一种新颖的环境感知生成式过程奖励模型，它能够：(1) 作为主动验证器，自主与环境交互以探测中间执行状态并发现静默错误；(2) 采用反思感知的三元奖励机制……

    arXiv:2604.24198v3 Announce Type: replace-cross  Abstract: Process Reward Models (PRMs) have achieved remarkable success in augmenting the reasoning capabilities of Large Language Models (LLMs) within static domains such as mathematics. However, their potential in dynamic data analysis tasks remains underexplored. In this work, we first present an empirical study revealing that general-domain PRMs struggle to supervise data analysis agents. Specifically, they fail to detect silent errors, logical flaws that yield incorrect results without triggering interpreter exceptions, and erroneously penalize exploratory actions, mistaking necessary trial-and-error exploration for grounding failures. To bridge this gap, we introduce DataPRM, a novel environment-aware generative process reward model that (1) can serve as an active verifier, autonomously interacting with the environment to probe intermediate execution states and uncover silent errors, and (2) employs a reflection-aware ternary rewar
    
[^332]: 均值流策略优化

    Mean Flow Policy Optimization

    [https://arxiv.org/abs/2604.14698](https://arxiv.org/abs/2604.14698)

    该论文提出用少步生成的MeanFlow流模型替代扩散模型作为强化学习策略表示，并通过最大熵软策略迭代解决动作似然评估与软策略改进两大难题，在大幅降低训练和推理开销的同时达到或超越扩散基线的性能。

    

    扩散模型近来已成为在线强化学习（RL）中富有表现力的策略表示形式。然而，其迭代式生成过程带来了大量的训练和推理开销。为克服这一局限，我们提出使用MeanFlow模型——一类只需少量步骤的基于流的生成模型——来表示策略，从而相较于基于扩散的RL方法提升训练与推理效率。为促进探索，我们在最大熵强化学习框架下通过软策略迭代来优化MeanFlow策略，并解决了MeanFlow策略特有的两个关键挑战：动作似然评估和软策略改进。在MuJoCo、DeepMind Control Suite和HumanoidBench基准上的实验表明，我们的方法——均值流策略优化（MFPO）——取得了与当前基于扩散的基线相当甚至更优的性能，同时显著降低了训练和推理开销。

    arXiv:2604.14698v3 Announce Type: replace  Abstract: Diffusion models have recently emerged as expressive policy representations for online reinforcement learning (RL). However, their iterative generative processes introduce substantial training and inference overhead. To overcome this limitation, we propose to represent policies using MeanFlow models, a class of few-step flow-based generative models, to improve training and inference efficiency over diffusion-based RL approaches. To promote exploration, we optimize MeanFlow policies under the maximum entropy RL framework via soft policy iteration, and address two key challenges specific to MeanFlow policies: action likelihood evaluation and soft policy improvement. Experiments on MuJoCo, DeepMind Control Suite and HumanoidBench benchmarks demonstrate that our method, Mean Flow Policy Optimization (MFPO), achieves performance comparable to or exceeding current diffusion-based baselines while considerably reducing training and inference
    
[^333]: Nexus：相同的预训练损失，通过共同极小值实现更好的下游泛化

    Nexus: Same Pretraining Loss, Better Downstream Generalization via Common Minima

    [https://arxiv.org/abs/2604.09258](https://arxiv.org/abs/2604.09258)

    论文提出Nexus优化器，通过在训练中最大化梯度相似性，促使模型收敛到各数据源的共同极小值点，从而在预训练损失相同的情况下显著提升下游泛化能力。

    

    大规模语言模型的基础能力是在互联网规模的、高度异构的数据混合上进行预训练时获得的。在本工作中，我们探究了一个关于预训练收敛状态的有趣几何问题：模型是收敛到跨越所有数据源的共同极小值点（如图2b所示），还是仅仅收敛到总损失的极小值点（如图2a所示）？我们假设各任务特定极小值点在几何上的“接近程度”与下游泛化能力存在内在联系。我们揭示出，标准优化器（如AdamW）通常收敛到各任务特定极小值点彼此相距较远的位置。为解决这一问题，我们提出了Nexus优化器，它通过在优化过程中最大化梯度相似性来促使这些极小值点彼此接近。在参数量从1.3亿到30亿的模型、多种数据混合方式以及不同超参数调度下的实验表明，Nexus显著提升了（下游性能）……

    arXiv:2604.09258v3 Announce Type: replace  Abstract: The foundational capabilities of large language models are acquired during pretraining on internet-scale, highly heterogeneous data mixtures. In this work, we investigate an interesting geometric question regarding the converged state of pretraining: Does the model converge to a common minimizer across all data sources (e.g., Fig. 2b), or merely a minimizer of the summed loss (e.g., Fig. 2a)? We hypothesize that the geometric "closeness" of task-specific minima is intrinsically linked to downstream generalization. We reveal that standard optimizers (e.g., AdamW) often converge to points where task-specific minima are distant from each other. To address this, we propose the Nexus optimizer, which encourages the closeness of these minima by maximizing gradient similarity during optimization. Experiments across models ranging from 130M to 3B parameters, various data mixtures and hyperparameter schedules, show that Nexus significantly bo
    
[^334]: 丘氏仿射法线下降：算法框架与收敛性分析

    Yau's Affine Normal Descent: Algorithmic Framework and Convergence Analysis

    [https://arxiv.org/abs/2603.28448](https://arxiv.org/abs/2603.28448)

    提出一种基于仿射微分几何中等仿射法线的几何优化框架YAND，其搜索方向在仿射变换下协变、对严格凸二次函数等价于牛顿方向（单步收敛），并对一般光滑（可非凸）目标结合线搜索实现了全局收敛。

    

    我们提出Yau仿射法线下降（YAND），这是一种面向光滑无约束优化的几何框架，其搜索方向由水平集超曲面的等仿射法线定义。仿射法线在仿射变量变换下具有协变性，并编码了各向异性曲率信息。利用仿射微分几何中仿射法线的解析表示，我们证明了其与严格凸点处局部化切片的经典切片-质心构造的等价性。对于严格凸二次目标函数，仿射法线方向与牛顿方向共线，从而在精确线搜索下实现单步收敛。对于一般光滑（可能非凸）的目标函数，我们精确刻画了仿射法线方向产生严格下降的条件，并开发了基于线搜索的YAND算法。在标准光滑性假设和一致有界条件下，我们建立了全局收敛性……

    arXiv:2603.28448v3 Announce Type: replace-cross  Abstract: We propose Yau's Affine Normal Descent (YAND), a geometric framework for smooth unconstrained optimization in which search directions are defined by the equi-affine normal of level-set hypersurfaces. The affine-normal lines transform covariantly under affine changes of variables and encode anisotropic curvature. Using the analytic representation of the affine normal from affine differential geometry, we establish its equivalence with the classical slice-centroid construction for localized slices at strictly convex points. For strictly convex quadratic objectives, affine-normal directions are collinear with Newton directions, implying one-step convergence under exact line search. For general smooth (possibly nonconvex) objectives, we characterize precisely when affine-normal directions yield strict descent and develop a line-search-based YAND. We establish global convergence under standard smoothness assumptions and a uniform bo
    
[^335]: SEVerA：自演化智能体的经验证合成

    SEVerA: Verified Synthesis of Self-Evolving Agents

    [https://arxiv.org/abs/2603.25111](https://arxiv.org/abs/2603.25111)

    提出了SEVerA框架，通过形式化守护生成模型（FGGM）将自演化智能体代码生成形式化为受约束的学习问题，从而为自演化LLM智能体提供安全性和正确性的形式化保证。

    

    近期的研究进展表明，自演化的大语言模型（LLM）智能体在程序修复和科学发现等任务上展现出了有效性。在这一范式中，规划器LLM会合成一个调用参数化模型（包括LLM）的智能体程序，然后针对每个任务对这些模型进行调优以提升性能。然而，现有的自演化智能体框架并未提供安全性或正确性的形式化保证。由于此类程序通常在未见过的输入上自主执行，这种保证的缺失引发了可靠性和安全性方面的担忧。我们将智能体代码生成问题形式化为一个受约束的学习问题，将硬性的形式化规范与捕捉任务效用的软目标相结合。我们提出了形式化守护生成模型（FGGM），它允许规划器LLM使用一阶逻辑为每次生成模型调用指定形式化的输出契约。每次FGGM调用都会将底层模型封装在一个带有经验证组件的拒绝采样器中……

    arXiv:2603.25111v3 Announce Type: replace  Abstract: Recent advances have shown the effectiveness of self-evolving LLM agents on tasks such as program repair and scientific discovery. In this paradigm, a planner LLM synthesizes an agent program that invokes parametric models, including LLMs, which are then tuned per task to improve performance. However, existing self-evolving agent frameworks provide no formal guarantees of safety or correctness. Because such programs are often executed autonomously on unseen inputs, this lack of guarantees raises reliability and security concerns. We formulate agentic code generation as a constrained learning problem, combining hard formal specifications with soft objectives capturing task utility. We introduce Formally Guarded Generative Models (FGGM), which allow the planner LLM to specify a formal output contract for each generative model call using first-order logic. Each FGGM call wraps the underlying model in a rejection sampler with a verified 
    
[^336]: 大规模超图的结构可控性

    Structural Controllability of Large-Scale Hypergraphs

    [https://arxiv.org/abs/2603.19955](https://arxiv.org/abs/2603.19955)

    本文通过将超图动力学建模为多项式动力系统，将经典图论中的可达性与扩张概念扩展至超图，并借助可达无环子超图的分解方法，建立了大规模超图结构可控性的必要与充分条件。

    

    控制现实世界中的网络化系统——包括表现出高阶相互作用的生态、生物医学和工程网络——由于非线性和系统规模的庞大，仍然是一项具有挑战性的任务。尽管关于图可控性的研究已经十分广泛，但超图的可控性特性在很大程度上仍未得到充分发展。现有结果主要集中于精确可控性，而这种方法对于大规模超图来说往往不切实际。在本文中，我们通过将超图动力学建模为多项式动力系统，为超图建立了一个结构可控性框架。特别地，我们将线性图基系统中的经典概念——可达性和扩张——扩展到多项式超图动力学中。我们证明了可达性和不存在扩张是结构可控性的必要条件，并通过将超图分解为可达的、无环的子超图，建立了一个充分条件。

    arXiv:2603.19955v2 Announce Type: replace-cross  Abstract: Controlling real-world networked systems, including ecological, biomedical, and engineered networks that exhibit higher-order interactions, remains challenging due to nonlinearities and large system scales. Despite extensive studies on graph controllability, the controllability properties of hypergraphs remain largely underdeveloped. Existing results focus primarily on exact controllability, which is often impractical for large-scale hypergraphs. In this article, we develop a structural controllability framework for hypergraphs by modeling hypergraph dynamics as polynomial dynamical systems. In particular, we extend the classical notions of accessibility and dilation from linear graph-based systems to polynomial hypergraph dynamics. We prove that accessibility and the absence of dilations are necessary for structural controllability and establish a sufficient condition via a decomposition into an accessible, acyclic subhypergra
    
[^337]: 面向潜在规划的时序拉直

    Temporal Straightening for Latent Planning

    [https://arxiv.org/abs/2603.12231](https://arxiv.org/abs/2603.12231)

    受人类感知拉直假说启发，提出通过曲率正则化器拉直JEPA世界模型中的潜在轨迹，使欧几里得距离更好地逼近测地距离，从而显著提升基于梯度的潜在规划的稳定性与成功率。

    

    学习良好的表征对于基于世界模型的潜在规划至关重要。尽管预训练视觉编码器能够产生强大的语义视觉特征，但它们并非专为规划而设计，其中包含与规划无关——甚至有害——的信息。受人类视觉处理中感知拉直假说的启发，我们引入时序拉直来改进潜在规划的表征学习。通过使用一个鼓励局部拉直潜在轨迹的曲率正则化器，我们联合学习联合嵌入预测架构（JEPA）世界模型的编码器和预测器。我们证明，以这种方式降低曲率能够使潜空间中的欧几里得距离成为测地距离更好的代理，并改善规划目标的条件性。实验表明，时序拉直使基于梯度的规划更加稳定，并取得了显著更高的成功率。

    arXiv:2603.12231v4 Announce Type: replace  Abstract: Learning good representations is essential for latent planning with world models. While pretrained visual encoders produce strong semantic visual features, they are not tailored to planning and contain information irrelevant -- or even detrimental -- to planning. Inspired by the perceptual straightening hypothesis in human visual processing, we introduce temporal straightening to improve representation learning for latent planning. Using a curvature regularizer that encourages locally straightened latent trajectories, we jointly learn an encoder and a predictor of a Joint-Embedding Predictive Architecture (JEPA) world model. We show that reducing curvature this way makes the Euclidean distance in latent space a better proxy for the geodesic distance and improves the conditioning of the planning objective. We demonstrate empirically that temporal straightening makes gradient-based planning more stable and yields significantly higher s
    
[^338]: SFed-LoRA：一种面向线性联邦低秩自适应稳定性的客户端规模与秩感知缩放定律

    SFed-LoRA: A Client-Size and Rank-Aware Scaling Law for the Stability of Linear Federated Low-Rank Adaptation

    [https://arxiv.org/abs/2603.08058](https://arxiv.org/abs/2603.08058)

    本文提出SFed-LoRA，通过统一的分析框架刻画线性联邦LoRA中适配器秩与聚合方式的交互作用，并推导出基于客户端数量与秩的最优缩放定律，从而稳定联邦微调过程并避免梯度坍塌。

    

    大型语言模型（LLM）全量微调的高昂成本催生了LoRA等参数高效微调方法。然而，当LoRA部署于联邦学习场景时，跨客户端聚合更新会引入方差，进而可能导致梯度坍塌。现有的缩放策略（包括秩稳定LoRA）忽视了适配器秩与联邦聚合过程之间的关键交互作用。本文提出了一系列统一的线性联邦LoRA（Fed-LoRA）方法，涵盖了众多典型方法背后的核心数学运算，并构建了一个分析框架来刻画三种线性Fed-LoRA拓扑结构中的秩-聚合交互作用：（i）带LoRA更新的单边聚合，（ii）带LoRA更新的双边聚合，（iii）仅针对预训练权重进行更新的聚合。针对每种拓扑，我们推导出最优的客户端数量感知与秩感知缩放策略。

    arXiv:2603.08058v2 Announce Type: replace  Abstract: The high cost of full fine-tuning for large language models (LLMs) has motivated parameter-efficient fine-tuning methods like LoRA. However, when LoRA is deployed in federated learning, aggregating updates across clients introduces variance that can lead to gradient collapse. Existing scaling strategies, including rank-stabilized LoRA, overlook the critical interaction between adapter rank and the federated aggregation process. In this paper, we introduce a unified family of linear federated LoRA (Fed-LoRA) approaches that captures the core mathematical operations underlying many typical methods and develop an analytical framework to characterize the rank-aggregation interaction across three linear Fed-LoRA topologies: (i) unilateral aggregation with LoRA updates, (ii) dual aggregation with LoRA updates, and (iii) aggregation with updates only to the pre-trained weights. For each topology, we derive optimal client- and rank-aware sca
    
[^339]: 组合性问题何时可以从可验证奖励中学习？

    When Are Compositional Problems Learnable from Verifiable Rewards?

    [https://arxiv.org/abs/2602.07992](https://arxiv.org/abs/2602.07992)

    论文提出“任务优势比率”这一任务与模型的联合属性，证明它决定了自回归模型能否仅凭可验证的结果奖励（RLVR）高效学习组合性任务——优势存在时学习高效，缺失时则可能收敛到次优组合。

    

    许多问题本质上具有组合性：解决它们需要一系列中间决策，这些决策共同决定了最终答案。一个核心问题是，这种组合结构何时能够仅凭结果层面的反馈学习得到，即在没有中间步骤监督的情况下。我们针对使用可验证奖励的强化学习（RLVR）训练的自回归模型来研究这一问题。我们提出了“任务优势比率”这一概念，它是任务与模型的联合属性，用于衡量中间决策是否在得出正确的最终解决方案方面具有优势。我们证明该比率决定了所研究场景下的可学习性：当优势存在时，RLVR 能够高效地学习目标组合；而当优势缺失时，训练可能收敛到次优的组合。我们进一步表明，所需的优势在若干结构化问题中会自然产生，但可能关键性地依赖于（原文摘要在此处截断）。

    arXiv:2602.07992v2 Announce Type: replace  Abstract: Many problems are inherently compositional: solving them requires a sequence of intermediate decisions that jointly determine the final answer. A central question is when such a compositional structure can be learned from outcome-level feedback alone, where supervision of the intermediate steps is unavailable. We study this question for autoregressive models trained using reinforcement learning with verifiable rewards (RLVR). We identify the task-advantage ratio, a joint property of the task and the model, which measures whether intermediate decisions present an advantage in reaching a correct final solution. We show that this ratio governs learnability in our setting: when the advantage is present, RLVR efficiently learns the target composition, while when it is absent, training can converge to suboptimal compositions. We further show that the required advantage arises naturally in several structured problems, but may depend critica
    
[^340]: Kimi K2.5：视觉智能体智能

    Kimi K2.5: Visual Agentic Intelligence

    [https://arxiv.org/abs/2602.02276](https://arxiv.org/abs/2602.02276)

    Kimi K2.5 通过文本-视觉联合预训练、零视觉 SFT 和联合强化学习实现两种模态的相互增强，并引入 Agent Swarm 并行智能体编排框架（较单智能体延迟降低至多 4.5 倍），在编程、视觉、推理和智能体任务上达到最先进水平。

    

    我们推出了 Kimi K2.5，一个旨在推进通用智能体智能的开源多模态智能体模型。K2.5 强调文本与视觉的联合优化，使两种模态相互增强，这包括一系列技术，如文本-视觉联合预训练、零视觉监督微调（zero-vision SFT）以及文本-视觉联合强化学习。在此多模态基础之上，K2.5 引入了 Agent Swarm（智能体集群），这是一个自主导向的并行智能体编排框架，能够动态地将复杂任务分解为异构子问题并并发执行。大量评估表明，Kimi K2.5 在包括编程、视觉、推理和智能体任务在内的多个领域均取得了最先进的结果。与单智能体基线相比，Agent Swarm 还可将延迟降低至多 4.5 倍。我们发布了经过后训练的 Kimi K2.5 模型检查点，以促进智能体智能的未来研究与实际应用。

    arXiv:2602.02276v3 Announce Type: replace-cross  Abstract: We introduce Kimi K2.5, an open-source multimodal agentic model designed to advance general agentic intelligence. K2.5 emphasizes the joint optimization of text and vision so that two modalities enhance each other. This includes a series of techniques such as joint text-vision pre-training, zero-vision SFT, and joint text-vision reinforcement learning. Building on this multimodal foundation, K2.5 introduces Agent Swarm, a self-directed parallel agent orchestration framework that dynamically decomposes complex tasks into heterogeneous sub-problems and executes them concurrently. Extensive evaluations show that Kimi K2.5 achieves state-of-the-art results across various domains including coding, vision, reasoning, and agentic tasks. Agent Swarm also reduces latency by up to $4.5\times$ over single-agent baselines. We release the post-trained Kimi K2.5 model checkpoint to facilitate future research and real-world applications of ag
    
[^341]: 量子生成核

    Quantum Generator Kernels

    [https://arxiv.org/abs/2602.00361](https://arxiv.org/abs/2602.00361)

    本文提出量子生成核（QGK），利用变分生成群的厄米生成元聚合来嵌入数据，取代固定门基特征映射，实现每量子比特高输入容量，且在多个基准上持续优于代表性方法。

    

    量子核方法为构建非线性特征空间提供了一条有原则的途径，但其实际应用受到量子比特预算有限、固定数据嵌入以及混合模型（其增益可能被经典预处理所主导）的限制。我们提出了量子生成核，通过聚合 su(2η) 的厄米生成元——即变分生成群——来嵌入数据，而非使用固定的基于门的特征映射，从而产生由哈密顿量驱动、每个量子比特具有高输入容量的特征映射。仿射投影将输入映射到变分生成群系数，并通过核目标对齐在该核家族中选择与任务对齐的核，同时模型的所有非线性均源自量子特征映射。我们从表达能力、纠缠性、计算成本、分组鲁棒性和硬件兼容性等方面分析了量子生成核，并在合成数据、表格数据和图像基准上对其进行了评估。量子生成核在性能上持续优于代表性基准方法。

    arXiv:2602.00361v2 Announce Type: replace  Abstract: Quantum kernel methods offer a principled route to nonlinear feature spaces, but their practical use is limited by small qubit budgets, fixed data embeddings, and hybrid models whose gains can be dominated by classical preprocessing. We propose Quantum Generator Kernels (QGKs) that embed data through aggregated Hermitian generators of su(2{\eta}), the Variational Generator Groups (VGGs), rather than fixed gate-based feature maps, yielding Hamiltonian-driven feature maps with high input capacity per qubit. An affine projection maps inputs to VGG coefficients and selects a task-aligned kernel within this family by kernel-target alignment, while all nonlinearity of the model stems from the quantum feature map. We analyze QGKs in terms of expressivity, entanglement, computational cost, grouping robustness, and hardware compatibility, and evaluate them on synthetic, tabular, and image benchmarks. QGKs consistently outperform representativ
    
[^342]: 基于ADRC拉格朗日方法增强强化学习的安全性

    Enhance the Safety in Reinforcement Learning by ADRC Lagrangian Methods

    [https://arxiv.org/abs/2601.18142](https://arxiv.org/abs/2601.18142)

    提出利用自抗扰控制（ADRC）的ADRC-拉格朗日方法，统一框架涵盖经典和PID拉格朗日方法作为特例，将安全强化学习的安全违规减少高达74%、约束违规幅度减少89%、平均成本减少67%。

    

    安全强化学习旨在最大化奖励的同时满足安全约束，通常通过基于拉格朗日的方法来解决。然而，包括PID和经典拉格朗日方法在内的现有方法，由于参数敏感性和固有的相位滞后，存在振荡和频繁安全违规的问题。为解决这些局限性，我们提出了ADRC-拉格朗日方法，利用自抗扰控制（ADRC）来增强鲁棒性并减少振荡。我们的统一框架将经典拉格朗日方法和PID拉格朗日方法作为特例包含其中，同时显著提升了安全性能。大量实验表明，我们的方法将安全违规减少了高达74%，约束违规幅度减少了89%，平均成本减少了67%，确立了其在复杂环境中安全强化学习领域的卓越有效性。

    arXiv:2601.18142v2 Announce Type: replace  Abstract: Safe reinforcement learning (Safe RL) seeks to maximize rewards while satisfying safety constraints, typically addressed through Lagrangian-based methods. However, existing approaches, including PID and classical Lagrangian methods, suffer from oscillations and frequent safety violations due to parameter sensitivity and inherent phase lag. To address these limitations, we propose ADRC-Lagrangian methods that leverage Active Disturbance Rejection Control (ADRC) for enhanced robustness and reduced oscillations. Our unified framework encompasses classical and PID Lagrangian methods as special cases while significantly improving safety performance. Extensive experiments demonstrate that our approach reduces safety violations by up to 74%, constraint violation magnitudes by 89%, and average costs by 67\%, establishing superior effectiveness for Safe RL in complex environments.
    
[^343]: 分布引导与约束的量子机器遗忘

    Distribution-Guided and Constrained Quantum Machine Unlearning

    [https://arxiv.org/abs/2601.04413](https://arxiv.org/abs/2601.04413)

    该论文提出一种分布引导的量子机器遗忘框架，将遗忘建模为约束优化问题，通过由模型相似性统计导出的可调节目标分布与基于锚点的保留约束，在实现类别级遗忘的同时显式控制对保留模型行为的影响。

    

    机器遗忘旨在无需完整重新训练的情况下，从已训练的模型中移除特定训练数据的影响。尽管近期已有工作开始探索量子机器学习中的遗忘，但现有方法主要依赖固定、均匀的目标分布，且未能显式控制遗忘与保留模型行为之间的权衡。在本工作中，我们提出了一种面向类级别量子机器遗忘的分布引导框架，将遗忘视为一个约束优化问题。我们的方法引入了一种由模型相似性统计信息导出的可调节目标分布，将被遗忘类别置信度的抑制与保留类别间重新分配的假设解耦。我们进一步引入了基于锚点的保留约束，显式地维持模型在选定保留数据上的预测行为，从而形成一条受控的优化轨迹，限制模型与原模型的偏离。

    arXiv:2601.04413v3 Announce Type: replace  Abstract: Machine unlearning aims to remove the influence of specific training data from a learned model without full retraining. While recent work has begun to explore unlearning in quantum machine learning, existing approaches largely rely on fixed, uniform target distributions and do not explicitly control the trade-off between forgetting and retained model behaviour. In this work, we propose a distribution-guided framework for class-level quantum machine unlearning that treats unlearning as a constrained optimisation problem. Our method introduces a tuneable target distribution derived frommodelsimilaritystatistics, decouplingthesuppressionofforgotten-classconfidencefromassumptionsaboutredistri- bution among retained classes. We further incorporate an anchor-based preservation constraint that explicitly maintains predictive behaviour on selected retained data, yielding a controlled optimisation trajectory that limits deviation from the ori
    
[^344]: QUASAR：一种加速高维数值优化的进化算法

    QUASAR: An Evolutionary Algorithm to Accelerate High-Dimensional Numerical Optimization

    [https://arxiv.org/abs/2511.13843](https://arxiv.org/abs/2511.13843)

    本文提出QUASAR，一种受量子粒子启发的进化算法，通过概率性变异、基于排名的交叉率和渐近衰减重初始化三种机制改进差分进化，无需超参数调优即可在高维不可微优化问题中加速收敛，并在CEC2017基准测试中获得最佳总体排名。

    

    高维数值优化一直是计算科学中持续存在的挑战。本文提出了一种名为QUASAR（Quasi-Adaptive Search with Asymptotic Reinitialization，渐近重初始化准自适应搜索）的进化算法，用于加速受维数灾难困扰的复杂、不可微问题的收敛。QUASAR在差分进化（DE）的核心原理基础上进行扩展，引入随机化和准自适应机制，从而无需超参数调优，并能在搜索过程中动态平衡探索与开发。受量子粒子行为的启发，该算法利用三种机制来增强标准差分进化：概率性变异策略和缩放因子、基于排名的交叉率，以及渐近衰减的重初始化。在公认的极具挑战性的CEC2017基准测试套件（包含29个测试函数）上进行评估，QUASAR使用Friedman检验获得了最低的总体秩和（367）……

    arXiv:2511.13843v5 Announce Type: replace-cross  Abstract: High-dimensional numerical optimization presents a persistent challenge in computational science. This paper introduces Quasi-Adaptive Search with Asymptotic Reinitialization (QUASAR), an evolutionary algorithm to accelerate convergence in complex, non-differentiable problems afflicted by the curse of dimensionality.   QUASAR expands upon the core principles of Differential Evolution (DE), introducing stochastic and quasi-adaptive mechanisms to bypass hyperparameter tuning and dynamically balance exploration and exploitation in its search. Inspired by the behavior of quantum particles, the algorithm utilizes three mechanisms that augment standard DE: probabilistic mutation strategies and scaling factors, rank-based crossover rates, and asymptotically decaying reinitializations.   Evaluated on the notoriously challenging CEC2017 benchmark suite of 29 test functions, QUASAR achieved the lowest overall rank sum (367) using the Fri
    
[^345]: 可引出性质的高效交换多重校准

    Efficient Swap Multicalibration of Elicitable Properties

    [https://arxiv.org/abs/2511.04907](https://arxiv.org/abs/2511.04907)

    本文将多重校准推广到交换多重校准，针对可引出性质在在线设置下提出了高效的算法，改进了先前低效算法所达到的 √T ℓ2-多重校准误差。

    

    多重校准 [HJKRR18] 是一种算法公平性的视角，它要求预测器的预测在以预测值自身以及属于一个可能相互重叠的人群子群集合为条件时是正确的。[NR23] 的工作建立了任意性质 Γ（例如均值或中位数）的多重校准与性质引出之间令人惊讶的联系：一个性质 Γ 能够被多重校准，当且仅当它是可引出的，其中可引出性是指一个分布的真实性质值可以通过在该分布上求解回归问题来获得。在在线设置中，[NR23] 提出了一个低效的算法，在预测者与对手经过 T 轮交互之后，对于一个由群成员函数构成的假设类和可引出性质 Γ，能够实现 √T 的 ℓ2-多重校准误差。在本文中，我们将多重校准推广到……（注：提供的摘要在此处被截断，后半部分内容缺失）

    arXiv:2511.04907v2 Announce Type: replace  Abstract: Multicalibration [HJKRR18] is an algorithmic fairness perspective that demands that the predictions of a predictor are correct conditional on themselves and membership in a collection of potentially overlapping subgroups of a population. The work of [NR23] established a surprising connection between multicalibration for an arbitrary property $\Gamma$ (e.g., mean or median) and property elicitation: a property $\Gamma$ can be multicalibrated if and only if it is elicitable, where elicitability is the notion that the true property value of a distribution can be obtained by solving a regression problem over the distribution. In the online setting, [NR23] proposed an inefficient algorithm that achieves $\sqrt T$ $\ell_2$-multicalibration error for a hypothesis class of group membership functions and an elicitable property $\Gamma$, after $T$ rounds of interaction between a forecaster and adversary.   In this paper, we generalize multical
    
[^346]: 3D-GSRD：具有选择性重掩码解码的三维分子图自编码器

    3D-GSRD: 3D Molecular Graph Auto-Encoder with Selective Re-mask Decoding

    [https://arxiv.org/abs/2510.16780](https://arxiv.org/abs/2510.16780)

    提出3D-GSRD，通过选择性重掩码解码仅对三维相关信息重掩码并保留二维图结构，成功将重掩码解码从二维扩展至三维分子表示学习。

    

    掩码图建模（MGM）是分子表示学习（MRL）中一种有前景的方法。然而，将重掩码解码的成功经验从二维MGM扩展到三维MGM并非易事，主要面临两个相互冲突的挑战：既要避免二维结构信息泄露给解码器，又要为重构重掩码原子提供充分的二维上下文。为应对这些挑战，我们提出了3D-GSRD：一种具有选择性重掩码解码的三维分子图自编码器。3D-GSRD的核心创新在于其选择性重掩码解码（SRD），该方法仅对编码器表示中与三维相关的信息进行重掩码，同时保留二维图结构。SRD与三维关系Transformer（3D-ReTrans）编码器以及结构无关的解码器协同集成。我们分析表明，SRD与结构无关的解码器相结合，增强了编码器在分子表示学习中的作用。大量实验表明，3D-GSRD取得了……

    arXiv:2510.16780v3 Announce Type: replace  Abstract: Masked graph modeling (MGM) is a promising approach for molecular representation learning (MRL).However, extending the success of re-mask decoding from 2D to 3D MGM is non-trivial, primarily due to two conflicting challenges: avoiding 2D structure leakage to the decoder, while still providing sufficient 2D context for reconstructing re-masked atoms. To address these challenges, we propose 3D-GSRD: a 3D Molecular Graph Auto-Encoder with Selective Re-mask Decoding. The core innovation of 3D-GSRD lies in its Selective Re-mask Decoding(SRD), which re-masks only 3D-relevant information from encoder representations while preserving the 2D graph structures. This SRD is synergistically integrated with a 3D Relational-Transformer(3D-ReTrans) encoder alongside a structure-independent decoder. We analyze that SRD, combined with the structure-independent decoder, enhances the encoder's role in MRL. Extensive experiments show that 3D-GSRD achieve
    
[^347]: MNO：面向三维计算流体动力学的多尺度神经算子

    MNO: Multiscale Neural Operator for 3D Computational Fluid Dynamics

    [https://arxiv.org/abs/2510.16071](https://arxiv.org/abs/2510.16071)

    提出多尺度神经算子MNO，通过全局、局部和逐点三个尺度的注意力模块显式分解信息，在高达30万点的三维非结构化点云流体动力学任务中以更高的计算效率实现优于现有方法的精度。

    

    神经算子已成为求解偏微分方程（PDE）的一种强大的数据驱动范式，但其精度和可扩展性仍然受限，尤其是在流体流动表现出丰富多尺度结构的不规则域上。在这项工作中，我们提出了多尺度神经算子（MNO），这是一种面向三维非结构化点云计算流体动力学（CFD）的新架构。MNO 显式地在三个尺度上分解信息：用于捕捉长程依赖的全局降维注意力模块、用于邻域级交互的局部图注意力模块，以及用于细粒度细节的微型逐点注意力模块。这种设计在保持计算高效的同时保留了多尺度归纳偏置。我们在多样化的基准测试上评估了 MNO，涵盖稳态和非稳态流动场景，点数高达30万。在所有任务中，MNO 始终优于现有最先进方法。

    arXiv:2510.16071v3 Announce Type: replace-cross  Abstract: Neural operators have emerged as a powerful data-driven paradigm for solving partial differential equations (PDEs), while their accuracy and scalability are still limited, particularly on irregular domains where fluid flows exhibit rich multiscale structures. In this work, we introduce the Multiscale Neural Operator (MNO), a new architecture for computational fluid dynamics (CFD) on 3D unstructured point clouds. MNO explicitly decomposes information across three scales: a global dimension-shrinkage attention module for long-range dependencies, a local graph attention module for neighborhood-level interactions, and a micro point-wise attention module for fine-grained details. This design preserves multiscale inductive biases while remaining computationally efficient. We evaluate MNO on diverse benchmarks, covering steady-state and unsteady flow scenarios with up to 300k points. Across all tasks, MNO consistently outperforms stat
    
[^348]: SeMoBridge：一种用于CLIP模态内对齐的语义模态桥梁

    SeMoBridge: A Semantic Modality Bridge for Intra-Modal Alignment in CLIP

    [https://arxiv.org/abs/2509.26036](https://arxiv.org/abs/2509.26036)

    提出SeMoBridge，一种轻量级的语义模态桥梁方法，通过将图像嵌入映射到文本模态来解决CLIP的模态内不对齐问题，从而提升少样本分类性能。

    

    尽管对比语言-图像预训练（CLIP）通过对齐图像和文本嵌入在零样本任务中表现出色，但其在少样本分类中的性能受到一个关键限制的阻碍：模态内不对齐。这个问题由持续存在的模态间隙和CLIP仅专注于模态间对比的训练目标所导致，使得嵌入空间未经校准，直接的图像与图像比较变得不可靠。现有方法试图通过优化相似度logits或计算昂贵的逐样本优化来解决这一问题。为了克服这些挑战，我们提出了SeMoBridge，一种轻量且高效的方法，直接解决模态内不对齐问题。我们的方法通过CLIP的文本投影将图像嵌入映射到文本模态，使用我们称之为“语义模态桥梁”的结构。SeMoBridge具有闭式解形式，并且可以选择性地通过结合图像与文本对齐的多模态监督进行训练。

    arXiv:2509.26036v4 Announce Type: replace-cross  Abstract: While Contrastive Language-Image Pretraining (CLIP) excels at zero-shot tasks by aligning image and text embeddings, its performance in few-shot classification is hindered by a critical limitation: intra-modal misalignment. This issue, caused by a persistent modality gap and CLIP's exclusively inter-modal training objective, leaves the embedding spaces uncalibrated, making direct image-to-image comparisons unreliable. Existing methods attempt to address this by refining similarity logits or by computationally expensive per-sample optimization. To overcome these challenges, we introduce SeMoBridge, a lightweight and efficient approach that directly addresses the misalignment. Our method maps image embeddings toward the text modality through CLIP's text projection, using what we call a Semantic Modality Bridge. SeMoBridge is closed-form and can optionally be trained through multi-modal supervision, combining image and text-alignm
    
[^349]: SLA：通过可微调的稀疏-线性注意力超越扩散Transformer中的稀疏性

    SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse-Linear Attention

    [https://arxiv.org/abs/2509.24006](https://arxiv.org/abs/2509.24006)

    提出SLA，一种可训练的稀疏-线性注意力方法，通过将注意力权重分为关键、边缘和可忽略三类并分别施加O(N²)、O(N)计算和跳过处理，融合到单个GPU内核中，从而加速扩散Transformer模型。

    

    在扩散Transformer（DiT）模型中，尤其是视频生成任务上，注意力延迟因序列长度过长和二次复杂度而成为主要瓶颈。我们发现注意力权重可以分离为两部分：一小部分具有高秩的大权重，以及其余具有极低秩的权重。这自然提示我们对第一部分应用稀疏加速，对第二部分应用低秩加速。基于这一发现，我们提出了SLA（稀疏-线性注意力），这是一种可训练的注意力方法，融合了稀疏注意力与线性注意力来加速扩散模型。SLA将注意力权重划分为关键、边缘和可忽略三类，对关键权重应用O(N²)注意力计算，对边缘权重应用O(N)注意力计算，并跳过可忽略的权重。SLA将这些计算融合到单个GPU内核中，同时支持前向和反向传播。仅需少量微调……

    arXiv:2509.24006v3 Announce Type: replace-cross  Abstract: In Diffusion Transformer (DiT) models, particularly for video generation, attention latency is a major bottleneck due to the long sequence length and the quadratic complexity. We find that attention weights can be separated into two parts: a small fraction of large weights with high rank and the remaining weights with very low rank. This naturally suggests applying sparse acceleration to the first part and low-rank acceleration to the second. Based on this finding, we propose SLA (Sparse-Linear Attention), a trainable attention method that fuses sparse and linear attention to accelerate diffusion models. SLA classifies attention weights into critical, marginal, and negligible categories, applying O(N^2) attention to critical weights, O(N) attention to marginal weights, and skipping negligible ones. SLA combines these computations into a single GPU kernel and supports both forward and backward passes. With only a few fine-tuning
    
[^350]: 最优超曲面决策树

    Optimal hypersurface decision trees

    [https://arxiv.org/abs/2509.12057](https://arxiv.org/abs/2509.12057)

    本文提出了首个能构建具有多项式超曲面分裂的全局最优决策树的算法，在给定训练集、固定内部节点数和可容许分裂规则的条件下，可针对基于预测的目标函数求出最优解。

    

    一种能够在稀疏超平面、简单非线性方程以及与有意义原型之间的距离阈值中进行选择的决策树，即使轴平行树能取得更高的准确率，它也可能是有价值的。这些规则可以生成一棵紧凑的树，其预测过程易于追溯，其分裂条件可供领域专家审查。我们提出的问题是：在给定训练集、固定数量的内部节点以及一族可容许分裂规则的条件下，能否找到一棵对于给定的基于预测的目标而言全局最优的决策树。在本文中，据我们所知，我们提出了首个用于构建具有由多项式定义的超曲面分裂的最优决策树的算法。对于次数不超过 \(M\) 的多项式分裂，最坏情况下的计算复杂度为 \(O(\binom{\binom{N}{G}}{K} K! m^{K+1} N(K+1))\)，其中 \(N\) 是训练样本数量，\(K\) 是内部节点数量……

    arXiv:2509.12057v5 Announce Type: replace  Abstract: A decision tree that can choose among sparse hyperplanes, simple nonlinear equations, and distance thresholds from meaningful prototypes may be valuable even when an axis-parallel tree achieves higher accuracy. These rules can produce a compact tree whose predictions are easy to trace and whose splits domain experts can inspect. We ask whether, given a training set, a fixed number of internal nodes, and a family of admissible split rules, we can find a decision tree that is globally optimal for a given prediction-based objective.   In this paper, we propose, to the best of our knowledge, the first algorithm for constructing optimal decision trees with \textit{hypersurface splits} defined by polynomials. For polynomial splits of degree at most \(M\), the worst-case work for complexity is \[ O\!\left(\binom{\binom{N}{G}}{K}\,K!\,m^{K+1}\,N(K+1)\right), \] where \(N\) is the number of training samples, \(K\) is the number of internal no
    
[^351]: 轻量级问题信息驱动的深度算子网络定制

    Lightweight Problem-Informed Customization of Deep Operator Networks

    [https://arxiv.org/abs/2509.01679](https://arxiv.org/abs/2509.01679)

    本文提出一种轻量级的问题信息驱动定制方法，通过对DeepONet分支-主干网络的信息输入位置进行小幅针对性修改，在保留原始架构简洁性的同时提升偏微分方程算子学习的性能。

    

    算子学习模型为逼近偏微分方程（PDE）的解算子提供了灵活、通用的框架。与此同时，具体的控制方程往往包含可以直接用于模型设计的数学或物理结构。在这项工作中，我们研究了深度算子网络（DeepONet）的轻量级、问题信息驱动的定制方法，即利用已知的问题结构来指导对模型可直接获取的信息内容以及这些信息进入网络架构的位置进行小幅、有针对性的修改。以DeepONet的分支-主干分解作为具体测试平台，我们构建了一系列变体，这些变体修改了分支网络和主干网络可用的信息，同时保留了基础架构以及原始DeepONet的大部分简洁性。其中一些信息获取方面的修改受到了Transformer风格注意力机制的启发。

    arXiv:2509.01679v2 Announce Type: replace  Abstract: Operator-learning models provide flexible, general-purpose frameworks for approximating solution operators of partial differential equations (PDEs). At the same time, individual governing equations often contain mathematical or physical structure that can be used more directly in model design. In this work, we investigate lightweight, problem-informed customization of Deep Operator Networks (DeepONets), in which known problem structure is used to motivate small, targeted changes to what information is made directly available to the model and where that information enters the architecture. Using the branch-trunk decomposition of DeepONet as a concrete testbed, we construct a family of variants that modify the information available to the branch and trunk networks while preserving the basic architecture and much of the simplicity of the vanilla DeepONet. Some of these changes in information access are inspired by Transformer-style atte
    
[^352]: 第四种状态：用于稳定LLM量化的带符号零三值量化（及更多）

    The Fourth State: Signed-Zero Ternary for Stable LLM Quantization (and More)

    [https://arxiv.org/abs/2508.05905](https://arxiv.org/abs/2508.05905)

    提出带符号零三值量化（SZT）这一2比特量化方法，可在前向传播无性能损失的情况下确定性地提供梯度信息，并可能比未量化方案具有更高的信息密度。

    

    量化通常被视为以牺牲性能质量来换取更低计算需求的手段，即作为一种次优近似。然而，如果从固定的总体资源预算角度来审视，则会出现一种截然不同的视角。我们提出了带符号零三值量化（Signed-Zero Ternary，SZT），这是一种2比特量化方法，能够确定性地提供梯度信息，且在前向传播路径上没有任何性能损失。我们的分析提供了证据表明，与未量化的替代方案相比，该方法可能改善信息密度。

    arXiv:2508.05905v2 Announce Type: replace  Abstract: Quantization is usually regarded as a means to trade quality of performance for reduced compute requirements, i.e., as a suboptimal approximation. However, if examined in terms of a fixed overall resource budget, a very different perspective arises. We introduce Signed-Zero Ternary (SZT), a 2-bit quantization that deterministically provides gradient information with no forward-path penalty. Our analysis provides evidence that it may improve information density compared to non-quantized alternatives.
    
[^353]: 面向海上风力发电机组故障缓解的反事实优化方法

    Counterfactual optimization for fault mitigation in offshore wind turbines

    [https://arxiv.org/abs/2507.08849](https://arxiv.org/abs/2507.08849)

    该论文提出一种反事实优化框架，将单调XGBoost温度预测模型嵌入多周期混合整数规划，每小时利用新测量数据重新求解，为海上风电机组部件故障生成最小化发电损失的最优功率限制策略。

    

    机器学习模型日益广泛地被用于检测复杂系统中的异常。在这项工作中，我们更进一步：旨在找到一种能够以最小干扰将系统恢复到安全状态的最优控制策略。我们将这一挑战构建为一个反事实问题，其中安全状态由行动的物理后果来定义，而非由异常标签定义：在观测到部件（可能已退化的）当前状态的情况下，应采取怎样的功率上限轨迹，才能使预测温度保持在保护限值以下，同时尽可能少地改变风机的发电功率？为了解决这一问题，我们将变压器温度的单调XGBoost模型嵌入到多周期混合整数规划中，该规划以部件的当前状态为锚点，并通过保形预测计算出的安全裕度提供保护。该模型每小时都会根据新的测量数据重新求解。

    arXiv:2507.08849v2 Announce Type: replace-cross  Abstract: Machine Learning models are increasingly used to detect anomalies in complex systems. In this work, we take a step further: we aim to identify the optimal control strategy that restores the system to a safe state with minimal disruption. We frame this challenge as a counterfactual problem, in which the safe state is defined by the physical consequences of the action, and not by an anomaly label: given the observed (possibly degraded) condition of the component, which trajectory of power caps keeps its predicted temperature below a protection limit while changing the power production of the turbine as little as possible? To solve it, we embed a monotone XGBoost model of the transformer temperature in a multi-period mixed-integer program, anchored to the current condition of the component and protected by safety margins computed by conformal prediction. The model is solved again every hour with the new measurements. Thanks to the
    
[^354]: 基于深度学习的乳腺X线摄影乳腺癌检测：泰国人群的多中心验证研究

    Deep Learning-Based Breast Cancer Detection in Mammography: A Multi-Center Validation Study in Thai Population

    [https://arxiv.org/abs/2506.03177](https://arxiv.org/abs/2506.03177)

    本研究开发了一种基于改进EfficientNetV2-S架构与增强注意力机制的深度学习系统，用于乳腺X线摄影乳腺癌检测，并通过泰国人群的多中心数据集验证了其检测性能与跨医院泛化能力。

    

    本研究提出了一种用于乳腺X线摄影乳腺癌检测的深度学习系统，该系统采用改进的EfficientNetV2-S架构并增强了注意力机制。模型在泰国一家大型医疗中心的乳腺X线片上进行训练，并在三个不同的数据集上进行了验证：域内测试集（9,421例）、活检确诊集（883例）以及从两个不同医院网络收集的域外泛化集（761例）。该模型在域内数据集中检测放射科医生评估的可疑病灶时AUROC为0.89，在活检确诊癌症中为0.96，在域外数据集中为0.94；这些数值反映了三种不同的研究终点和病例构成，而非性能的递进提升。系统的病灶定位能力通过病灶定位分数（LLF）和非病灶定位分数（NLF）进行评估，在识别可疑病灶方面表现出稳健的性能。

    arXiv:2506.03177v3 Announce Type: replace-cross  Abstract: This study presents a deep learning system for breast cancer detection in mammography, developed using a modified EfficientNetV2-S architecture with enhanced attention mechanisms. The model was trained on mammograms from a major Thai medical center and validated on three distinct datasets: an in-domain test set (9,421 cases), a biopsy-confirmed set (883 cases), and an out-of-domain generalizability set (761 cases) collected from two different hospital networks. The model achieved AUROCs of 0.89 for detecting radiologist-assessed suspicious findings in the in-domain set, 0.96 for biopsy-confirmed cancer, and 0.94 for the out-of-domain set; these reflect three different endpoints and case mixes rather than a performance progression. The system's lesion localization capability, evaluated using the Lesion Localization Fraction (LLF) and Non-Lesion Localization Fraction (NLF), demonstrated robust performance in identifying suspiciou
    
[^355]: 约束切片 Wasserstein 嵌入

    Constrained Sliced Wasserstein Embedding

    [https://arxiv.org/abs/2506.02203](https://arxiv.org/abs/2506.02203)

    本文提出一种约束学习方法来优化切片 Wasserstein 距离的切片方向，通过对逐切片传输代价施加约束并采用基于梯度的原始-对偶训练，获得更具信息量的切片方向，从而减少所需切片数量并降低计算复杂度。

    

    切片 Wasserstein（SW）距离通过将高维概率测度投影到多个一维概率分布上，提供了一种高效比较高维概率测度的方法。然而，寻找具有信息量的切片方向一直具有挑战性，通常需要大量切片才能达到理想的性能，从而增加了计算复杂度。我们引入了一种约束学习方法来优化 SW 距离的切片方向。具体而言，我们对与提升至原空间的一维传输方案相对应的逐切片传输代价施加约束，以确保切片方向具有意义。通过利用这些传输方案的连续松弛，我们实现了一种基于梯度的原始-对偶方法，用于训练切片器参数以及模型的其他参数。我们展示了这种约束切片方法如何应用于对高维嵌入进行池化……

    arXiv:2506.02203v2 Announce Type: replace-cross  Abstract: Sliced Wasserstein (SW) distances offer an efficient method for comparing high-dimensional probability measures by projecting them onto multiple 1-dimensional probability distributions. However, identifying informative slicing directions has proven challenging, often requiring a large number of slices to achieve desirable performance, thereby increasing computational complexity. We introduce a constrained learning approach to optimize the slicing directions for SW distances. Specifically, we constrain the slice-wise transport costs corresponding to the lifted 1-dimensional transport plans in the original space, ensuring meaningful slicing directions. By leveraging continuous relaxations of these transport plans, we enable a gradient-based primal-dual approach to train the slicer parameters, alongside the remaining model parameters. We demonstrate how this constrained slicing approach can be applied to pool high-dimensional embe
    
[^356]: 基于图神经网络的计算药物发现最新进展

    Recent Developments in Computational Drug Discovery Based on Graph Neural Networks

    [https://arxiv.org/abs/2506.01302](https://arxiv.org/abs/2506.01302)

    本文系统综述了基于图神经网络的计算药物发现的最新进展，涵盖了分子生成、分子性质预测、药物-靶点相互作用预测和药物-药物相互作用预测等主要应用领域。

    

    在当代计算药物发现领域，图神经网络（GNNs）已成为一种强大的方法论框架，因为它们能够自然地对化学化合物和蛋白质靶点的图结构表示进行建模和利用。基于GNN的模型在广泛的应用中展现出了卓越的实证性能，使其成为解决药物发现中关键计算挑战的首选方法。本文回顾了基于GNN模型的计算药物发现的最新进展，重点关注主要下游应用领域，包括分子生成、分子性质预测、药物-靶点相互作用预测以及药物-药物相互作用预测。我们首先介绍这些应用任务并概述其核心挑战，随后简要概述常用的GNN架构，然后讨论了普遍使用的分子表示方法。

    arXiv:2506.01302v2 Announce Type: replace  Abstract: In contemporary computational drug discovery, Graph Neural Networks (GNNs) have emerged as a powerful methodological framework, owing to their ability to naturally model and exploit the graph-structured representations of chemical compounds and protein targets. GNN-based models have demonstrated strong empirical performance in a wide range of applications, positioning them as a leading choice in addressing key computational challenges in drug discovery. In this paper, we review recent developments of computational drug discovery based on GNN models, focusing on major downstream application areas including molecule generation, molecular property prediction, drug-target interaction prediction, and drug-drug interaction prediction. We begin by introducing these application tasks and outlining their core challenges, followed by a concise overview of commonly used GNN architectures. We then discuss prevalent molecular representations befo
    
[^357]: 谱方法启发的有限数据与未知物理条件下的神经算子学习

    Spectral-Inspired Neural Operator Learning with Limited Data and Unknown Physics

    [https://arxiv.org/abs/2505.21573](https://arxiv.org/abs/2505.21573)

    该论文提出了谱方法启发的神经算子SINO，无需显式PDE项，仅用5条轨迹即可学习未知物理系统的动力学，通过自动学习傅里叶乘子和非线性Π-块实现对微分算子的紧凑建模。

    

    在数据有限且物理规律未知的情况下学习偏微分方程（PDE）动力学是一个具有挑战性的问题。现有的神经PDE求解器要么需要大规模数据集，要么依赖已知的物理信息（如PDE残差或手工设计的模板），导致适用范围受限。为应对这些挑战，我们提出了谱方法启发的神经算子（SINO），它仅需5条轨迹即可对复杂系统进行建模，且无需显式的PDE项。具体而言，SINO自动学习作为频率索引函数的傅里叶乘子，同时捕获高阶导数以及全局/局部耦合，从而在物理不可知的情况下实现对底层微分算子的紧凑表示。为了建模非线性效应，该方法采用一个Π-块对导数特征进行乘性交互，随后通过谱低通滤波器进行去混叠处理。在二维和三维PDE基准上的大量实验表明，SINO……

    arXiv:2505.21573v4 Announce Type: replace-cross  Abstract: Learning PDE dynamics from limited data with unknown physics is challenging. Existing neural PDE solvers either require large datasets or rely on known physics (e.g., PDE residuals or handcrafted stencils), leading to limited applicability. To address these challenges, we propose Spectral-Inspired Neural Operator (SINO), which can model complex systems from just 5 trajectories without requiring explicit PDE terms. Specifically, SINO automatically learns Fourier multipliers as functions of frequency indices, capturing both high-order derivatives and global/local couplings, thus enabling a compact representation of the underlying differential operators in physics-agnostic regimes. To model nonlinear effects, it employs a $\Pi$-block that performs multiplicative interactions on derivative features, followed by a spectral low-pass filter for de-aliasing. Extensive experiments on both 2D and 3D PDE benchmarks demonstrate that SINO a
    
[^358]: SageAttention2++：一种更高效的 SageAttention2 实现

    SageAttention2++: A More Efficient Implementation of SageAttention2

    [https://arxiv.org/abs/2505.21136](https://arxiv.org/abs/2505.21136)

    SageAttention2++ 通过采用以 FP16 累加的更快 FP8 矩阵乘法指令，在保持与 SageAttention2 相同精度的同时，相比 FlashAttention 实现了 3.9 倍加速，可有效加速语言、图像和视频生成模型且端到端损失可忽略。

    

    注意力的效率至关重要，因为其时间复杂度随序列长度呈二次方增长。SageAttention2 通过利用量化来加速注意力中的矩阵乘法（Matmul）以解决这一问题。为了进一步加速 SageAttention2，我们提出使用以 FP16 累加的更快 FP8 矩阵乘法指令，该指令比 SageAttention2 中使用的 FP8 矩阵乘法快 2 倍。实验表明，SageAttention2++ 在保持与 SageAttention2 相同注意力精度的同时，相比 FlashAttention 实现了 3.9 倍的加速。这意味着 SageAttention2++ 能够有效加速各类模型，包括语言、图像和视频生成模型，且端到端指标损失可忽略不计。代码将发布于 https://github.com/thu-ml/SageAttention。

    arXiv:2505.21136v4 Announce Type: replace-cross  Abstract: The efficiency of attention is critical because its time complexity grows quadratically with sequence length. SageAttention2 addresses this by utilizing quantization to accelerate matrix multiplications (Matmul) in attention. To further accelerate SageAttention2, we propose to utilize the faster instruction of FP8 Matmul accumulated in FP16. The instruction is 2x faster than the FP8 Matmul used in SageAttention2. Our experiments show that SageAttention2++ achieves a 3.9x speedup over FlashAttention while maintaining the same attention accuracy as SageAttention2. This means SageAttention2++ effectively accelerates various models, including those for language, image, and video generation, with negligible end-to-end metrics loss. The code will be available at https://github.com/thu-ml/SageAttention.
    
[^359]: 一种能够学习鞅的高阶深度神经网络新架构

    A new architecture of high-order deep neural networks that learn martingales

    [https://arxiv.org/abs/2505.03789](https://arxiv.org/abs/2505.03789)

    该论文提出了一种基于随机微分方程显式Runge-Kutta型高阶弱逼近算法的新型深度神经网络架构，可高效学习鞅并应用于金融衍生品定价问题。

    

    本文提出了一种基于随机微分方程（SDE）高阶弱逼近算法的新型深度学习神经网络架构。该架构使深度学习模型能够高效地学习鞅。文章还考察了基于该架构的深度神经网络在应用于金融衍生品定价问题时的表现。这一新架构的核心在于显式Runge-Kutta类型的高阶弱逼近算法，其中逼近过程仅通过目标SDE向量场的迭代复合与线性组合来实现。

    arXiv:2505.03789v3 Announce Type: replace  Abstract: A new deep-learning neural network architecture based on high-order weak approximation algorithms for stochastic differential equations (SDEs) is proposed. The architecture enables the efficient learning of martingales by deep learning models. The behaviour of deep neural networks based on this architecture, when applied to the problem of pricing financial derivatives, is also examined. The core of this new architecture lies in the high-order weak approximation algorithms of the explicit Runge--Kutta type, wherein the approximation is realised solely through iterative compositions and linear combinations of vector fields of the target SDEs.
    
[^360]: PQS-BFL：一种后量子安全的基于区块链的联邦学习框架

    PQS-BFL: A Post-Quantum Secure Blockchain-Based Federated Learning Framework

    [https://arxiv.org/abs/2505.01866](https://arxiv.org/abs/2505.01866)

    PQS-BFL框架将NIST后量子数字签名ML-DSA-65与以太坊智能合约相结合，为联邦学习提供抗量子攻击的客户端认证和链上可审计的更新记录，且在不影响模型准确率的前提下实现安全性提升。

    

    联邦学习（FL）能够在不集中原始数据的情况下实现协作式模型训练，然而诸如RSA和ECDSA等经典客户端认证方案容易受到量子攻击。我们提出了PQS-BFL（后量子安全的基于区块链的联邦学习），这是一个使用NIST FIPS 204 ML-DSA-65数字签名对客户端模型更新进行认证，并在以太坊虚拟机（EVM）智能合约上记录每轮更新承诺、签名载荷和聚合模型摘要的框架。该框架要求每轮填满所有N个客户端槽位，并在任何验证或交易失败时停止运行。我们在两种50轮训练机制（E=5, B=64 和 E=2, B=32）下，评估了跨MNIST（3、10和30个客户端；ML-DSA-65、ECDSA、无签名和链下对照组）、UCI HAR和SVHN的八种配置。在每种机制内，所有四个匹配的3客户端MNIST对照组均产生了逐位相同的轮次模型摘要和最终测试准确率……

    arXiv:2505.01866v2 Announce Type: replace-cross  Abstract: Federated learning (FL) enables collaborative model training without centralizing raw data, yet classical client authentication schemes such as RSA and ECDSA are vulnerable to quantum attacks. We present PQS-BFL (Post-Quantum Secure Blockchain-Based Federated Learning), a framework that authenticates client model updates with NIST FIPS 204 ML-DSA-65 digital signatures and records per-round update commitments, signature payloads, and aggregate model digests on an Ethereum Virtual Machine (EVM) smart contract. Requiring all N client slots per round and halting on any verification or transaction failure, we evaluate eight configurations across MNIST (3, 10, and 30 clients; ML-DSA-65, ECDSA, unsigned, and off-chain controls), UCI HAR, and SVHN under two 50-round training regimes (E=5, B=64 and E=2, B=32). Within each regime, all four matched 3-client MNIST controls produce bit-for-bit identical round model digests and final test ac
    
[^361]: 加权排序相关系数的标准化

    Standardization of Weighted Ranking Correlation Coefficients

    [https://arxiv.org/abs/2504.08428](https://arxiv.org/abs/2504.08428)

    本文提出了一个加权排序相关系数的通用标准化框架，利用蒙特卡洛采样和多项式回归估计分布参数，解决了加权方案破坏对称性导致独立期望值非零的问题，使零重新成为有效的参考基准。

    

    arXiv:2504.08428v3 公告类型：replace-cross 摘要：本文开发了一个针对加权排序相关系数的通用标准化框架，并采用蒙特卡洛采样和多项式回归来估计该变换所需的分布参数。统计学中的一个基本问题是衡量一组项目的两个排序之间的相关性。Kendall的τ和Spearman的ρ是成熟的相关系数，其对称结构保证了以均匀概率随机选取的两个排序之间的期望值为零。然而，在许多现代应用中，排名靠前的项目往往被赋予更高的重要性，这促使人们提出了这些系数的加权变体。许多常见的加权方案，特别是那些权重同时依赖于两个排序中位置的方案，破坏了原始公式的对称性；此时独立情况下的期望值不再为零，因此零不再能作为参考点……

    arXiv:2504.08428v3 Announce Type: replace-cross  Abstract: A general standardization framework for weighted ranking correlation coefficients is developed, with Monte Carlo sampling and polynomial regression used to estimate the distributional parameters required for the transformation. A fundamental problem in statistics is measuring the correlation between two rankings of a set of items. Kendall's $\tau$ and Spearman's $\rho$ are well established correlation coefficients whose symmetric structure guarantees zero expected value between two rankings randomly chosen with uniform probability. In many modern applications, however, greater importance is assigned to top-ranked items, motivating weighted variants of these coefficients. Many common weighting schemes, in particular those in which the weights depend on the positions in both rankings, break the symmetry of the original formulations; the expected value under independence is then non-zero, so that zero no longer serves as a referen
    
[^362]: 通过正交校准驯服异步联邦学习中的更新漂移

    Taming Update Drift in Asynchronous Federated Learning via Orthogonal Calibration

    [https://arxiv.org/abs/2502.15940](https://arxiv.org/abs/2502.15940)

    提出正交校准框架OrthoFL，通过聚合全局更新的自适应移动平均并从客户端更新中投影去除全局偏移，解耦全局与局部学习进度，从而抑制异步联邦学习中的模型漂移。

    

    异步联邦学习通过即时整合到达的更新，提高了传统同步协议的效率。然而，异步性和数据异构性使得全局与局部层面的学习目标天然存在不一致——全局优化轨迹可能与正在进行的本地更新发生冲突。现有方法只是简单地将最新的全局权重分发给客户端，这可能会覆盖本地训练进度并导致模型漂移。我们提出了OrthoFL，一个通过解耦全局与局部学习进度来减少干扰的正交校准框架。当接收到更新时，服务器通过自适应移动平均将其聚合到全局权重中。对于本地训练，OrthoFL计算在该客户端延迟期间由其他客户端更新引起的全局偏移，并移除该偏移在所接收更新上的投影。所得参数位于与客户端更新正交的子空间中，从而……

    arXiv:2502.15940v2 Announce Type: replace  Abstract: Asynchronous federated learning improves the efficiency of conventional synchronous protocols by integrating updates as they arrive. However, asynchrony and data heterogeneity make learning objectives at global and local levels inherently inconsistent -- global optimization trajectories can conflict with ongoing local updates. Existing methods simply distribute the latest global weights to clients, which may overwrite local progress and cause model drift. We propose OrthoFL, an orthogonal calibration framework that decouples global and local learning progress to reduce interference. Upon receiving an update, the server aggregates it into the global weights via an adaptive moving average. For local training, OrthoFL computes the global shift due to updates from other clients during the client's delay and removes its projection onto the received update. The resulting parameters lie in a subspace orthogonal to the client update and pres
    
[^363]: 基于分支定界的Lyapunov稳定神经控制认证训练

    Certified Training with Branch-and-Bound for Lyapunov-stable Neural Control

    [https://arxiv.org/abs/2411.18235](https://arxiv.org/abs/2411.18235)

    本文提出CT-BaB认证训练框架，通过训练时分支定界技术动态划分困难输入区域并优化认证界，缩小训练与验证之间的差距，从而学习到可证明满足Lyapunov渐近稳定条件的神经控制器。

    

    我们研究学习可验证Lyapunov稳定的神经控制器的问题，该控制器能够在吸引域（ROA）内可证明地满足Lyapunov渐近稳定性条件。与以往采用反例引导训练而未在训练中考虑验证计算的先前工作不同，我们引入了基于分支定界的认证训练（CT-BaB），这是一种新的认证训练框架，直接优化认证界，从而缩小了训练与测试时验证（后者同样计算认证界）之间的差距。为了在整个感兴趣的输入区域上实现相对全局的保证，我们提出了一种训练时分支定界技术，该技术维护一个动态训练数据集，并自适应地将困难的输入子区域分割成更小的子区域，以收紧认证界并降低训练难度。同时，训练时分支定界产生的子区域也为测试时验证提供了信息，以实现更高效的验证。

    arXiv:2411.18235v4 Announce Type: replace-cross  Abstract: We study the problem of learning verifiably Lyapunov-stable neural controllers that provably satisfy the Lyapunov asymptotic stability condition within a region-of-attraction (ROA). Unlike previous works that adopted counterexample-guided training without considering the computation of verification in training, we introduce Certified Training with Branch-and-Bound (CT-BaB), a new certified training framework that optimizes certified bounds, thereby reducing the discrepancy between training and test-time verification that also computes certified bounds. To achieve a relatively global guarantee on an entire input region-of-interest, we propose a training-time BaB technique that maintains a dynamic training dataset and adaptively splits hard input subregions into smaller ones, to tighten certified bounds and ease the training. Meanwhile, subregions created by the training-time BaB also inform test-time verification, for a more eff
    
[^364]: TIGeR：基于大型多模态模型统一文本到图像的生成与检索

    TIGeR: Unifying Text-to-Image Generation and Retrieval with Large Multimodal Models

    [https://arxiv.org/abs/2406.05814](https://arxiv.org/abs/2406.05814)

    该论文提出TIGeR框架，首次利用单个大型多模态模型统一文本到图像的生成与检索任务，通过免训练的生成式检索方法和自主决策机制，自动为每个查询选择最优的图像获取方式。

    

    人类如何有效且高效地获取图像一直是一个长期存在的问题。一种经典的解决方案是从现有数据库中进行文本到图像检索；然而，有限的数据库通常缺乏创造力。相比之下，近年来文本到图像生成的突破使得生成有吸引力且反事实的视觉内容成为可能，但在合成知识密集型图像方面仍面临挑战。在这项工作中，我们重新思考了文本到图像生成与检索之间的关系，提出了一个使用单个大型多模态模型（LMM）统一处理这两项任务的框架。具体而言，我们首先探索了LMM的内在判别能力，并以免训练的方式引入了一种高效的生成式检索方法用于文本到图像检索。随后，我们以自回归的方式统一了生成与检索，并提出了一种自主决策机制来选择最匹配的（图像获取方式）。

    arXiv:2406.05814v3 Announce Type: replace-cross  Abstract: How humans can effectively and efficiently acquire images has always been a perennial question. A classic solution is text-to-image retrieval from an existing database; however, the limited database typically lacks creativity. By contrast, recent breakthroughs in text-to-image generation have made it possible to produce attractive and counterfactual visual content, but it faces challenges in synthesizing knowledge-intensive images. In this work, we rethink the relationship between text-to-image generation and retrieval, proposing a unified framework for both tasks with one single Large Multimodal Model (LMM). Specifically, we first explore the intrinsic discriminative abilities of LMMs and introduce an efficient generative retrieval method for text-to-image retrieval in a training-free manner. Subsequently, we unify generation and retrieval autoregressively and propose an autonomous decision mechanism to choose the best-matched
    
[^365]: 基于个性化与偏好聚合的异质反馈原则性RLHF

    Principled RLHF from Heterogeneous Feedback via Personalization and Preference Aggregation

    [https://arxiv.org/abs/2405.00254](https://arxiv.org/abs/2405.00254)

    该论文针对人类偏好的固有异质性及反馈中的策略性行为，提出了基于个性化（表示学习和聚类）与偏好聚合的两类原则性RLHF框架。

    

    基于人类反馈的强化学习（RLHF）已成为使AI系统与人类价值观对齐的有效技术，在微调大型语言模型方面取得了显著成功。大多数现有的RLHF范式都基于一个潜在假设：人类偏好相对同质，可以用单一奖励模型来编码。在本文中，我们专注于解决人类偏好中固有的异质性所带来的问题，以及人类在提供反馈时可能存在的策略性行为。具体来说，我们提出了两个框架以有原则的方式处理异质的人类反馈：基于个性化的框架和基于聚合的框架。对于前者，我们分别提出了基于表示学习和聚类的两种方法，用于学习多个奖励模型，从而在偏差（由偏好异质性导致）与方差（由个性化后每个模型可用训练数据较少导致）之间进行权衡……

    arXiv:2405.00254v3 Announce Type: replace  Abstract: Reinforcement learning from human feedback (RLHF) has been an effective technique for aligning AI systems with human values, with remarkable successes in fine-tuning large-language models. Most existing RLHF paradigms make the underlying assumption that human preferences are relatively homogeneous, and can be encoded by a single reward model. In this paper, we focus on addressing the issues due to the inherent heterogeneity in human preferences, as well as their potential strategic behavior in providing feedback. Specifically, we propose two frameworks to address heterogeneous human feedback in principled ways: personalization-based one and aggregation-based one. For the former, we propose two approaches based on representation learning and clustering, respectively, for learning multiple reward models that trades-off the bias (due to preference heterogeneity) and variance (due to the use of fewer data for learning each model by perso
    
[^366]: TimeSiam：一种用于孪生时间序列建模的预训练框架

    TimeSiam: A Pre-Training Framework for Siamese Time-Series Modeling

    [https://arxiv.org/abs/2402.02475](https://arxiv.org/abs/2402.02475)

    TimeSiam是一种用于时间序列建模的预训练框架，通过使用Siamese网络和简单的数据增强方法，能够捕捉时间序列数据的内在时间相关性，并学习内部时序依赖的表示。

    

    最近，时间序列的预训练引起了广泛关注，因为它能够降低标注的成本并受益于各种下游任务。先前的方法主要基于在视觉或语言领域广为认可的预训练技术，如遮蔽建模和对比学习。然而，随机遮蔽时间序列或计算序列之间的相似性将导致丢失或忽视时间序列数据中关键的内在时间相关性。为了强调时间相关性建模，本文提出了一种名为TimeSiam的简单但有效的自监督预训练框架，用于基于孪生网络的时间序列。具体而言，TimeSiam对孪生编码器进行预训练，以捕捉随机采样的过去和当前子序列之间的内在时间相关性。通过简单的数据增强方法（例如遮蔽），TimeSiam可以从多样化的增强子序列中受益，并通过从过去到当前的重建来学习内部时序依赖的表示。此外，可学习的...

    Time series pre-training has recently garnered wide attention for its potential to reduce labeling expenses and benefit various downstream tasks. Prior methods are mainly based on pre-training techniques well-acknowledged in vision or language, such as masked modeling and contrastive learning. However, randomly masking time series or calculating series-wise similarity will distort or neglect inherent temporal correlations crucial in time series data. To emphasize temporal correlation modeling, this paper proposes TimeSiam as a simple but effective self-supervised pre-training framework for Time series based on Siamese networks. Concretely, TimeSiam pre-trains Siamese encoders to capture intrinsic temporal correlations between randomly sampled past and current subseries. With a simple data augmentation method (e.g.~masking), TimeSiam can benefit from diverse augmented subseries and learn internal time-dependent representations through a past-to-current reconstruction. Moreover, learnabl
    
[^367]: 图上路径数据中中尺度结构的贝叶斯检测

    Bayesian Detection of Mesoscale Structures in Pathway Data on Graphs

    [https://arxiv.org/abs/2301.11120](https://arxiv.org/abs/2301.11120)

    该论文提出了BHOG（贝叶斯高阶群组）方法，通过联合选择节点分组划分并对群组间高阶动态建模，能够在图的路径数据中检测传统一阶基线方法无法恢复的动态中尺度结构。

    

    arXiv:2301.11120v2 公告类型：replace-cross 摘要：中尺度结构为复杂系统提供了可解释的抽象，例如社交或引文网络中的社区、组织中的角色，或交通网络中的核心-边缘模式。大多数检测中尺度结构的方法都假设交互是独立的。然而，当系统具有动态性时，交互的动态特性可能会使这一假设失效，从而危及分析结果。在这项工作中，我们提出了BHOG（贝叶斯高阶群组），这是一种贝叶斯方法，它能够联合选择节点的分组划分，并对群组之间的高阶动态进行建模。BHOG通过高阶模式捕获中尺度结构，使路径数据能够被粗粒化处理，并在群组层面而非单个节点层面进行分析。在合成数据实验中，我们证明该方法既能恢复标准的静态模式，也能恢复一阶基线方法无法恢复的动态模式。在经验数据上，高阶…

    arXiv:2301.11120v2 Announce Type: replace-cross  Abstract: Mesoscale structures provide interpretable abstractions of complex systems, such as communities in social or citation networks, roles in organizations, or core-periphery patterns in transportation networks. Most methods for detecting mesoscale structures assume independent interactions. However, when systems are dynamic, the dynamics of interactions can invalidate this assumption and jeopardize the analysis. In this work, we derive BHOG (Bayesian Higher-Order Groups), a Bayesian approach that jointly selects a partition of nodes into groups and models higher-order dynamics between them. BHOG captures mesoscale structures with higher-order patterns, enabling pathway data to be coarse-grained and analyzed at the level of groups rather than individual nodes. In synthetic data, we show that it can recover both standard static patterns and dynamic patterns that first-order baselines cannot recover. On empirical data, higher-order gr
    
[^368]: 机器学习算法泛化误差的新方法：估计和收敛性

    A new approach to generalisation error of machine learning algorithms: Estimates and convergence. (arXiv:2306.13784v1 [stat.ML])

    [http://arxiv.org/abs/2306.13784](http://arxiv.org/abs/2306.13784)

    本文提出了一种新的机器学习算法泛化误差的估计方法和收敛性分析，可以在不需要神经网络的任何假设下对误差进行估计，并只要求神经网络具有适当的逼近能力就可以将近似转化为目标函数f。

    

    本文考虑了深度神经学习的一个模型问题，即在有限的点集上已知一个函数的点值，学习该函数。通过典型的机器学习算法，包括给定的DNN体系结构和一个被认为可以完全解决的优化步骤，得到了深度神经网络插值器，该插值器是f的近似。在本文中，我们引入了一种估计（泛化）误差和收敛性的新方法。我们的结果包括：（i）在神经网络没有任何结构性假设的情况下，并在学习函数f的温和正则性假设下估计误差，（ii）只要神经网络空间具有适当的逼近能力，就可以将近似转化为目标函数f。

    In this work we consider a model problem of deep neural learning, namely the learning of a given function when it is assumed that we have access to its point values on a finite set of points. The deep neural network interpolant is the the resulting approximation of f, which is obtained by a typical machine learning algorithm involving a given DNN architecture and an optimisation step, which is assumed to be solved exactly. These are among the simplest regression algorithms based on neural networks. In this work we introduce a new approach to the estimation of the (generalisation) error and to convergence. Our results include (i) estimates of the error without any structural assumption on the neural networks and under mild regularity assumptions on the learning function f (ii) convergence of the approximations to the target function f by only requiring that the neural network spaces have appropriate approximation capability.
    
[^369]: TimesNet: 通用时间序列分析的时间二维变化建模

    TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis. (arXiv:2210.02186v3 [cs.LG] UPDATED)

    [http://arxiv.org/abs/2210.02186](http://arxiv.org/abs/2210.02186)

    TimesNet使用时间二维变化建模，将一维时间序列转换为基于多个周期的一组二维张量，从而使二维变化可以轻松地通过二维卷积核进行建模，可以用于广泛的时间序列分析任务。

    

    时间序列分析在天气预报、异常检测和动作识别等广泛应用中具有巨大重要性。本文关注于时间变化建模，这是广泛分析任务的共同关键问题。以往的方法尝试直接从一维时间序列中完成此任务，但由于复杂的时间模式，这是极具挑战性的。基于对时间序列的多周期性观察，我们将复杂的时间变化分解为多个周期内和周期间的变化。为了解决一维时间序列在表示能力方面的限制，我们将时间变化分析扩展到了二维空间中，将一维时间序列转换成基于多个周期的一组二维张量。这种转换可以将周期内和周期间的变化嵌入到二维张量的列和行中，使得二维变化可以轻松地通过二维卷积核进行建模。

    Time series analysis is of immense importance in extensive applications, such as weather forecasting, anomaly detection, and action recognition. This paper focuses on temporal variation modeling, which is the common key problem of extensive analysis tasks. Previous methods attempt to accomplish this directly from the 1D time series, which is extremely challenging due to the intricate temporal patterns. Based on the observation of multi-periodicity in time series, we ravel out the complex temporal variations into the multiple intraperiod- and interperiod-variations. To tackle the limitations of 1D time series in representation capability, we extend the analysis of temporal variations into the 2D space by transforming the 1D time series into a set of 2D tensors based on multiple periods. This transformation can embed the intraperiod- and interperiod-variations into the columns and rows of the 2D tensors respectively, making the 2D-variations to be easily modeled by 2D kernels. Technicall
    

