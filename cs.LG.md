# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE](https://arxiv.org/abs/2612.37744) | Nested-MoE提出一个轻量级两阶段框架，将单个预训练MoE转化为跨不同内存预算、严格嵌套的完整专家子模型家族，通过重新校准的向后专家排序保持推理闭环，并利用验证器保护的联合蒸馏保证小预算模型的预测质量。 |
| [^2] | [DReg: Distributional Registration for Dynamic Risk Prediction with an Unknown Time Origin](https://arxiv.org/abs/2612.37718) | 该论文提出了分布配准（DReg）方法，通过将个体生物标志物历史与年龄索引的群体模板对齐来校准未知的时间起点，从而提升动态风险预测的准确性。 |
| [^3] | [FuseSpec: Draft and Verify in Parallel with a Unified Model for Efficient Self-Speculative Decoding](https://arxiv.org/abs/2612.37709) | FuseSpec通过为冻结目标模型加装LoRA适配器，在单次前向传播中并行完成草稿验证与下一轮起草，并利用轻量级微验证器预测token接受概率，摆脱对辅助草稿模型的依赖，实现高效自推测解码。 |
| [^4] | [VoxWM: A Self-Evolving Voxel World Model](https://arxiv.org/abs/2612.37697) | VoxWM提出以无界显式全局体素地图作为唯一状态接口的解耦范式，通过VoxGen、VoxEvolve和Vox2Pix三个独立神经算子分别实现空间扩展、自主物理演化与无状态渲染，从而同时达成无界空间持久性、忠实编辑、自主动态与无漂移观测。 |
| [^5] | [Learning Conditional and Joint Transmitter Placement from City Maps](https://arxiv.org/abs/2612.37681) | 该论文提出训练神经网络直接从城市地图学习发射机的条件式布置与联合布置，避免了传统搜索方法中对每个新地图进行大量候选部署评估的繁琐过程，其中条件式布置的预测性能可达穷举搜索最优值的98.6%。 |
| [^6] | [Source-Relative Conditioning for Learning Solution Operators in Heterogeneous Media](https://arxiv.org/abs/2612.37678) | 本文提出一种源相对条件化方法，通过将从源到各特征位置的有符号位移映射为逐通道乘数来编码源位置，在OpenFWI地震走时和稳态热传导的非均匀介质解算子学习中显著优于广播源向量方案，走时误差最多降低35.2%。 |
| [^7] | [OTLA: Weighted Layer Alignment via Optimal Transport for Model Transfer Across Depths](https://arxiv.org/abs/2612.37670) | 本文提出 OTLA，一种无需训练的方法，通过将层对应关系估计建模为松弛的最优传输问题，为不同深度的源模型与目标模型之间学习加权层对应，从而实现任务向量跨深度架构的迁移。 |
| [^8] | [Towards Lightweight Federated Distillation via Post-Hoc Out-of-Distribution Detection](https://arxiv.org/abs/2612.37660) | Fed-OOD用事后分布外检测替代密度比估计器，通过重用客户端自身输出去除了昂贵的分布学习阶段，大幅降低了联邦蒸馏中代理样本过滤的计算开销，同时在大多数实验设置中取得最高性能。 |
| [^9] | [PurpAgent: Integrating Security Reasoning into Coding Agents](https://arxiv.org/abs/2612.37651) | PurpAgent 是首个将安全推理无缝集成到编码智能体中的脚手架框架，其通过将仓库证据转化为明确的安全义务来指导验证与修复，并借助相互监督微调使单一模型同时具备编码与安全审查两种角色，显著提升了功能与安全的联合通过率。 |
| [^10] | [Unified Adversarial Discovery of Discrete and Continuous Symmetries](https://arxiv.org/abs/2612.37641) | 提出一个统一的对抗性框架，无需任何先验即可同时发现数据中离散与连续对称性的李代数生成元，并通过可学习的软量化器在两种对称类型间平滑自适应。 |
| [^11] | [RAP: Resolution-Aware World-Model Planning via Error-Guided Early Stopping](https://arxiv.org/abs/2612.37619) | 该论文提出分辨率感知规划方法RAP，当单轮搜索的预测增益低于估计的代价分辨率时即早停搜索，从而避免跨轮次持续的预测误差将微小的预测改进转化为执行损失，且无需依赖成功标签或场景重置来调优搜索轮数。 |
| [^12] | [Evidence Grounding Without the Global Caution Shortcut](https://arxiv.org/abs/2612.37616) | 提出WITNESS方法，通过分解step-0似然并以反事实和跨问题池化替代逐点门控，消除交叉熵训练中的全局谨慎捷径，在不增加内存开销的前提下大幅减少模型对可回答问题的错误拒答，同时显著提升低误报率下的证据缺失识别召回率。 |
| [^13] | [AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference](https://arxiv.org/abs/2612.37607) | AttuneKV是首个面向接收方的KV缓存传递方法，利用逐层注意力机制决定重计算位置并依据注意力输出变化筛选保留条目，使多智能体推理中的首token延迟和内存占用均低于稠密预填充。 |
| [^14] | [Jet Geometry and Ratchet Flow: A Scale-Native Analysis of Neural Networks](https://arxiv.org/abs/2612.37603) | 该论文提出一套不依赖连续极限的“尺度原生”有限尺度理论——离散射流几何与棘轮流——直接在有限宽度、深度、步长与样本量下分析神经网络，以统一化解深度学习中特征提取、泛化与记忆三大悖论。 |
| [^15] | [Ultra-Low-Latency Streaming Inference for Fusion and XFEL Control Systems](https://arxiv.org/abs/2612.37577) | 该论文提出了一种结合静态调度LPU执行、FPGA接口与内核旁路网络的超低延迟推理引擎，在聚变诊断和X射线脉冲表征等科学应用中实现了约10–220微秒的端到端延迟，且数值精度几乎无损。 |
| [^16] | [Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning](https://arxiv.org/abs/2612.37570) | 提出FocalRL，通过基于LLM的定位器识别失败轨迹中的关键错误并进行局部动作修复，从而解决超长时程智能体强化学习中的信用分配问题。 |
| [^17] | [When Do System One Models Pay Off? Diagnosing and Adapting Typed Decision Models for Code-Mixed Classification](https://arxiv.org/abs/2612.37559) | 该论文通过诊断发现类型化决策模型在语码混用分类中的持续错误主要源于误用标签而非误读文本，并提出保持模型冻结的Translate and Refit方法，使Kev-9B仅用8个标签就以13.9和11.6个宏F1点的优势超越微调的XLM-R和SetFit。 |
| [^18] | [Wasserstein-Barycenter Parts for Robust Visual Retrieval](https://arxiv.org/abs/2612.37547) | 该论文提出WBPrior，一种轻量级即插即用的部件表示方法，将每个部件建模为其所属高斯分布集合的2-Wasserstein重心，从而保留比单一均值更丰富的统计信息，为严重干扰条件下的鲁棒视觉检索引入布局先验。 |
| [^19] | [Value Anchored Reinforcement Learning in Many-Agent Systems](https://arxiv.org/abs/2612.37546) | 提出了VAME方法，通过粒子滤波跟踪联合动作的潜在表示并利用奖励聚合矩进行估计校正，从而放宽了平均场强化学习对智能体同质性和平均场可观测性的假设。 |
| [^20] | [Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training](https://arxiv.org/abs/2612.37545) | Basil 1B是一个仅用约2×10²¹ FLOPs高效训练的十亿参数推理扩散语言模型，通过块内均匀扩散、中层循环transformer和领域专家合并等技术，在推理基准上可比肩计算量高出55至185倍的更大模型。 |
| [^21] | [GroupIndex: Accelerating Sparse Attention via Learned Cross-Query Indexing](https://arxiv.org/abs/2612.37542) | 提出GroupIndex，通过学习的跨查询共享索引扫描来加速稀疏注意力，以捕捉键在查询组内的最大相关性（而非对查询取平均）的方式解决组规模增大时的精度损失问题。 |
| [^22] | [Sparse Quantum Linear Bandits with Polylogarithmic Regret](https://arxiv.org/abs/2612.37509) | 该论文提出利用量子均值估计（QME）构建群测试算法，在量子奖励访问的稀疏线性老虎机中实现了随时间范围 $T$ 多对数增长的期望遗憾界，相比经典方法将查询复杂度从平方级降低到线性级。 |
| [^23] | [Which Weights Should Change, and by How Much? Machine Unlearning with Language Agents](https://arxiv.org/abs/2612.37502) | 该论文以机器遗忘为实验场景，首次系统研究语言智能体在权重空间编程中如何确定干预强度，即智能体能否根据关联剩余的证据精确调节权重编辑的幅度，并以重训练作为行为参照。 |
| [^24] | [Sequential Data Assimilation using Rolling Diffusion Models with Editable History](https://arxiv.org/abs/2612.37501) | 该论文提出了滚动扩散数据同化方法，通过观测引导去噪过程实现顺序数据同化，并引入可编辑历史块架构，使模型能在新观测到来时修订过去的帧，从而解决了经典滤波方法在非高斯动力学下的局限性。 |
| [^25] | [Square-Root Bounds for Strong Regret and Violation in Linear CMDPs without Strict Feasibility](https://arxiv.org/abs/2612.37497) | 本文在无严格可行性假设、效用目标可达最优的线性约束马尔可夫决策过程中，通过价格搜索机制和基于观测特征的局部基价值估计方法，提出了一个多项式时间算法，以高概率同时将强遗憾与强约束违约控制在 $\widetilde{O}(d^{5/2}H^2\sqrt{K})$ 的平方根级界。 |
| [^26] | [Scaling Graph Neural Bandits to Million-Molecule Virtual Screening](https://arxiv.org/abs/2612.37496) | ScaleGNN-PE 通过参数空间压缩（热启动微调复用模型参数）与图域压缩（无矩阵主元Cholesky分解选取代表点替代全池扫描）两种互补技术，将具有理论保证的图神经分阶段消除老虎机算法扩展到了百万分子规模的虚拟筛选。 |
| [^27] | [Catching Schemers in the Act: Training Online Monitors to Detect Covert Misalignment](https://arxiv.org/abs/2612.37493) | 该论文提出训练在线黑盒、仅基于动作的开源监测器，在LLM智能体轨迹展开过程中实时检测隐蔽的密谋行为，并引入逐步标签流水线与及时性指标，其训练的监测器在成本-性能和延迟-性能曲线上达到帕累托最优，训练后的Qwen3.8-27B以14倍优势超越GPT-5.6 Sol。 |
| [^28] | [Non-parametric diffusion models for proteins](https://arxiv.org/abs/2612.37480) | OracleDiff是一种无需训练的蛋白质扩散模型，通过从已知蛋白质中检索并平均片段来构建近似去噪器，能够生成可设计、新颖且多样的蛋白质主链，并无需重新训练即可扩展到基序支架、新拓扑生成和全原子设计等任务。 |
| [^29] | [Visibility Patterns as a Source of Identifiability in Causal Representation Learning](https://arxiv.org/abs/2612.37461) | 该论文证明部分观测的“可见性模式”（即哪些因素被同时测量）可以成为可辨识性的来源，使得非线性系统中的因果因素即便测量频率不变也能被逐一辨识，并提出先用配对观测对坐标分组、再用一步预测误差确定组内坐标轴的方法。 |
| [^30] | [Duality-Based Neural Warm Starts for TV-Minimization](https://arxiv.org/abs/2612.37449) | 本文提出一种基于对偶理论的原始-对偶图神经网络，为非光滑全变差最小化问题生成可行的热启动，无需参考解即可训练，并通过离散强对偶性证明原始-对偶间隙能够约束半光滑牛顿法的初始残差。 |
| [^31] | [The Serial Sampling Exponent under Functional Inequalities](https://arxiv.org/abs/2612.37448) | 本文证明了在强对数凹性、对数Sobolev不等式或带温启动的Poincaré不等式条件下，通过串行得分查询采样光滑密度的极小极大代价为exp((log d)^{1/2+o(1)})，并给出了匹配的上下界，甚至涵盖具有指数多局部极小值的非凸分布情形。 |
| [^32] | [BioSerenity-H1: Pretraining EEG Foundation Models with Entropy-Based Deep Clustering](https://arxiv.org/abs/2612.37439) | BioSerenity-H1 通过在掩码重建基础上引入基于熵的聚类正则化损失，在多达 36,000 小时脑电图数据上预训练了四种规模的基础模型，以极小的计算成本显式塑造并提升了嵌入空间的结构与有效秩。 |
| [^33] | [Beyond the Smoothness-Recall Paradox: Dual-Regime Composable NTK Memory for Long-Context Transformers](https://arxiv.org/abs/2612.37426) | 该论文提出了一种无需训练的闭式双模式可组合NTK记忆算子Duo-NTK，解决了长上下文Transformer中静态NTK前缀算子固有的平滑度-召回悖论，在实现O(1)内存推理的同时保持事实检索能力。 |
| [^34] | [Two-pass Trajectory Calibration for Post-training Quantization](https://arxiv.org/abs/2612.37417) | 提出2PTC方法，通过第一遍运行量化引擎记录舍入误差补偿引起的权重偏移轨迹、第二遍据此重新拟合码本，从而校正训练后量化中码本与实际舍入轨迹之间的不匹配，且不增加内存开销并保持推理不变。 |
| [^35] | [PINT-JEPA: Spatiotemporal Physics-Informed Joint-Embedding Predictive Architectures for Scientific Forecasting](https://arxiv.org/abs/2612.37399) | PINT-JEPA将联合嵌入预测架构与物理信息神经时间序列模型相结合，通过潜在空间预测学习和微分方程正则化，同时捕捉空间依赖与时间演化，实现高效且物理一致的科学时空预报。 |
| [^36] | [Distance Profile Distance Hierarchy for Gromov--Wasserstein](https://arxiv.org/abs/2612.37398) | 本文提出k阶距离剖面距离（DPD）层级，随阶数递增收敛于GW的双线性松弛并在条件负定度量下等于GW，其中2阶DPD本身即是度量且能给出GW的双向（上下）界。 |
| [^37] | [How Communication Shapes Convergence and Generalization in Decentralized Training: A Feature Learning Perspective](https://arxiv.org/abs/2612.37375) | 该论文首次从特征学习视角刻画了去中心化梯度下降中通信如何传播预测信号与样本噪声，并给出拓扑感知的泛化界，揭示了客户端在网络上的放置位置对泛化性能的影响。 |
| [^38] | [Shattering, Stars, and Thresholds](https://arxiv.org/abs/2612.37345) | 本文证明了任何 VC 维为 $d$、星形数为 $\mathfrak{s}$、阈值维为 $\mathfrak{t}$ 的有限二值概念类至多包含 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ 个概念，且该界的指数依赖无法改进，由此将 Sauer-Shelah-Perles 引理推广到无限域，等价于单侧有界 VC 维二部图的 Ramsey 定理，并确定 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$。 |
| [^39] | [Foundation Models and Natural Benchmarks for Image Vertical Federated Learning: When Is One Upload Enough?](https://arxiv.org/abs/2612.37342) | 该论文整理了三个自然划分的图像垂直联邦学习基准，发现真实场景下各方互补性远低于合成划分，并证明各方仅上传一次公开基础模型冻结特征的FedOnce-FM优于所有不含基础编码器的主流VFL方法。 |
| [^40] | [SafeJev: Toward Scalable Monitoring through Question-Conditioned Activation Monitoring](https://arxiv.org/abs/2612.37326) | SafeJev-9B 通过对冻结语言模型的激活进行一次性压缩，并在压缩向量上对一批训练好的是非问题进行评分，实现了可扩展的多行为安全监控，在知识否认检测上大幅优于提示探针（AUROC 0.873 对 0.378），同时具备更少的脱靶警报和更快的评分速度。 |
| [^41] | [Defending Against Partial-Label Backdoor Attacks via Feature Regularization and Label Confusion](https://arxiv.org/abs/2612.37313) | 该论文揭示了现有的部分标签学习方法容易受到一种针对候选标签集的选择性后门攻击，并提出了特征正则化与标签混淆（FRLC）框架作为防御手段。 |
| [^42] | [When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?](https://arxiv.org/abs/2612.37294) | 本文针对掩码扩散语言模型的“复制式修复”行为建立了精确的切换阈值与紧致轨迹上界理论，并据此提出免调参的32次调用双位点回退策略，在MBPP/HumanEval代码修复任务上比完全重试最多提升4.87个百分点。 |
| [^43] | [Error analysis of PINNs for HJB equations via forward-backward splitting](https://arxiv.org/abs/2612.37292) | 该论文为结合前向-后向分裂求解随机最优控制HJB方程的PINNs方法建立了完整的误差分析理论，推导出涵盖网络逼近、优化、梯度偏差和泛化的总误差界，并将相容性和稳定性扩展至粘性解。 |
| [^44] | [ORGANIC-BO: Learning a Non-Additive Coupling-Graph Representation of the Search Space for Chemical Reaction Planning](https://arxiv.org/abs/2612.37281) | ORGANIC-BO通过构建变量耦合图来显式表示化学反应搜索空间中变量间的协同与拮抗等非加性交互关系，从而加速有限预算下的化学反应规划。 |
| [^45] | [When Does Physical Information Help Learning? Minimax Rates for Regression under an Approximate Physical Law](https://arxiv.org/abs/2612.37278) | 本文提出物理信息核岭回归（PI-KRR）方法，并证明当核函数与物理算子共享配对多项式谱的特征基时，适当调参的PI-KRR在近似物理定律约束下的回归问题中可达到极小极大最优速率。 |
| [^46] | [Beyond i.i.d. Streams: Exploiting Label Persistence in Test-Time Adaptation of Vision-Language Models](https://arxiv.org/abs/2612.37250) | 提出Persist，一个轻量级贝叶斯滤波器，通过在线估计并利用测试流中“标签持久性”（连续图像共享标签）这一被忽视的结构特性，提升视觉-语言模型在非独立同分布测试流下测试时自适应的性能。 |
| [^47] | [Theory-Improved Simulation-Based Inference: Calculate What You Can, Learn the Rest](https://arxiv.org/abs/2612.37245) | 该论文提出理论改进的基于模拟的推断方法（TI-SBI），利用连接各模拟阶段的物理量来指导模型学习，从而在改进某一物理过程的理论计算时，可分别检验各部分贡献并复用有效校准，无需重新训练整个模型。 |
| [^48] | [Exploring Simple Emergent Intelligence through Organic Learning](https://arxiv.org/abs/2612.37237) | 本研究通过模拟原始物种的神经系统构建了一个“有机学习”的静态机器人头部，仅经过一小时的生活经验就能协调听觉与视觉准确跟随说话者（误差0.39），优于典型控制器（0.45）和强化学习PPO智能体（0.41），展示了生物启发的涌现智能在提升泛化能力方面的潜力。 |
| [^49] | [A Big BARK for a TinyDog: Kinematic Instinct for Locomotion and Recovery](https://arxiv.org/abs/2612.37229) | BARK 是一种仅依赖编码器关节位置反馈的运动控制策略，赋予 TinyDog 四足机器人从关节运动历史中推断足部接触、姿态与地形的“运动学本能”，并结合 GRR 恢复模块，无需硬件微调即可在树莓派上实现摔倒后自主站起并恢复行走。 |
| [^50] | [What Transformer FFNs Never See: Theory, Diagnosis, and Lightweight Remediation](https://arxiv.org/abs/2612.37213) | 该论文揭示了一种名为“路由不可辨识性”的结构性缺陷——Transformer 前馈网络因聚合表示碰撞而丢失注意力源信息（影响超 97% 的 BERT-Base 注意力头、压制超 84% 的自由度），并提出轻量级的 Route-Aware FFN 进行修复。 |
| [^51] | [When World Models Stall: Execution-Conditioned Planning in Latent Space](https://arxiv.org/abs/2612.37206) | 提出执行条件化规划（ECP）框架，通过检测潜在空间运动停滞、记录停滞状态并动态调整目标权重，将执行历史转化为纠正信号，从而打破潜在世界模型规划中陷入失败动作循环的“停滞”极限环。 |
| [^52] | [HI-OPD: Hindsight-Informed On-Policy Distillation for Long-Horizon LLM Agent](https://arxiv.org/abs/2612.37194) | 提出HI-OPD方法，通过将标准在线策略蒸馏监督作为模仿项、与教师基于完整轨迹和结果提供的轮次级后见之明信用作为进度项相结合，并用动态模仿权重加以平衡，从而解决在线策略蒸馏中探索受限和前向分布误差传播两大问题。 |
| [^53] | [Quantitative limits of tensor programs for backward passes and gradient descent](https://arxiv.org/abs/2612.37191) | 本文将张量程序形式化下宽神经网络高斯极限的定量理论扩展到反向传播和NTK参数化的梯度下降，证明了前向与反向变量联合分布的Wasserstein距离以最优的“宽度平方根倒数”速率收敛，并由此给出神经切向核与梯度下降训练动力学的定量收敛界。 |
| [^54] | [Mode-Avoiding Unlearning via Negative-Order R\'enyi Divergence](https://arxiv.org/abs/2612.37178) | 提出MARU方法，将遗忘视为持续学习的逆过程，利用负阶Rényi散度实现模式规避式遗忘，在不损害模型其余能力的前提下精确移除特定的遗忘模式。 |
| [^55] | [KV Thickets: Task Experts from Random Prefix-Cache Perturbations](https://arxiv.org/abs/2612.37173) | 提出 KV Thickets 方法，通过对 KV 前缀缓存状态进行随机扰动来搜索任务专家，获得了比基于权重空间的 Neural Thickets 更高的专家密度（33.40% vs 21.00%），并借助共享权重下的批量评估避免了逐候选者加载权重、大幅缩短搜索时间。 |
| [^56] | [Efficient Adaptation of EEG Foundation Models: Exact Subspace Bayes and Calibrated Fusion](https://arxiv.org/abs/2612.37154) | 该论文提出无需反向传播的精确子空间贝叶斯LDA与校准融合方法，使冻结的EEG基础模型能在小样本、跨会话条件下高效适应，将高维特征的内存需求从数十GB降至几十MB，同时改善校准性能。 |
| [^57] | [Scalable Supervised Optimal Transport of Gaussian Mixture Models](https://arxiv.org/abs/2612.37146) | 本文提出一个面向高斯混合模型的可扩展监督最优传输框架，将地面度量学习从观测点提升到混合分量层面，用具有闭式解传输代价的较小分量级问题替代大规模点云OT问题，从而显著提升计算可扩展性。 |
| [^58] | [Kernel Divergence-Maximizing Linear Projection for Supervised Dimensionality Reduction](https://arxiv.org/abs/2612.37145) | 本文提出核散度最大化线性投影（KDMLP），将DMLP扩展到再生核希尔伯特空间，通过岭正则化解决高维空间协方差算子奇异问题，并引入部分合并协方差估计来平衡偏差与方差，从而实现同时保留类均值和类协方差差异判别信息的监督降维。 |
| [^59] | [Hamiltonian-blind forecasting of quantum many-body observables with an in-context transformer propagator](https://arxiv.org/abs/2612.37092) | 该论文提出HaBICoP——一种哈密顿量盲的混合模型，利用置换等变的空间-时间变换器从短上下文窗口构建保范数线性生成器，在未知且变化的哈密顿量条件下实现对量子多体观测量动力学的准确预测。 |
| [^60] | [The Limits of Benchmark-Based Capability Measurement](https://arxiv.org/abs/2612.37090) | 该论文揭示了基准测试分数的根本局限：分数相同的模型状态在不同测试条件下常表现不一致，因此基准分数无法精确恢复或预测模型的真实能力，基于基准的能力测量存在内在极限。 |
| [^61] | [Same Budget, Different Learner: Schedule Gap in Active Learning](https://arxiv.org/abs/2612.37076) | 该论文定义了“调度差距”指标，揭示在相同标注预算下不同的批次调度策略会导致显著的准确率差异，并据此提出ALPS调度器，根据学习器状态在代表性、覆盖度和不确定性之间分配每个获取批次，从而提升主动学习性能。 |
| [^62] | [What One Binding Profile Can and Cannot Tell Us](https://arxiv.org/abs/2612.37060) | 论文证明在单一资源竞争结合模型中，一条结合谱只能识别相对亲和力而无法确定资源尺度，并刻画了所有相容的干预响应集合，给出了可通过标量求根精确计算、且具备有限样本置信覆盖的紧致边际界。 |
| [^63] | [Conformal Prediction for Time-Series Forecasting: A Large-Scale Empirical Study](https://arxiv.org/abs/2612.37053) | 该论文开展了首个针对时间序列保形预测方法的大规模实证研究，在统一协议下比较了66种配置在158个公开数据集共50,143条序列上的表现，并提出了新指标rcWIS以实现公平评估。 |
| [^64] | [One Label to Identify, Not to Supervise: Escaping Majority Lock-in in Label-Free Self-Improvement](https://arxiv.org/abs/2612.37014) | DTR方法将单个标签用于“识别”正确的解题程序而非直接监督，从而把一个标签转化为所有问题的真值奖励，使模型摆脱自我一致性奖励锁定的系统性错误，在全部14个模型-任务组合上均成功纠错并达到0.97以上准确率。 |
| [^65] | [How Predictable Are Daily Physical Activity Trajectories? A Deep Functional Mixed-Effects Analysis of NHANES Accelerometry](https://arxiv.org/abs/2612.37004) | 本文提出LMMNN深度学习框架，将神经网络与函数型混合效应模型相结合，以捕捉多层级加速度计活动数据中个体特征与纵向活动轨迹之间的非线性关联。 |
| [^66] | [Bias-Optimal Neural Universal Search With Large Language Models](https://arxiv.org/abs/2612.37003) | 本文提出BONUS——面向大语言模型的偏差最优神经通用搜索，用LLM对典型人类编写程序的强先验倾向取代以往的低偏差最大熵分布，从而在保持通用搜索渐近最优性的同时大幅提升搜索效率。 |
| [^67] | [GUST: Graph-Guided Continual Adaptation of Weather and Climate Foundation Models](https://arxiv.org/abs/2612.36999) | 提出GUST方法，将已学知识存储在冻结的低秩适配器中并通过图引导的选择性更新组合，实现天气与气候基础模型在变量、区域和气候预估等顺序任务上的持续适应，有效缓解灾难性遗忘。 |
| [^68] | [Design and training of error-robust large-scale AI models for zero-touch deployment on photonic tensor train accelerators](https://arxiv.org/abs/2612.36956) | 提出了一种基于数字孪生的硬件感知训练框架，无需对每个芯片单独校准即可训练出对光子加速器硬件误差鲁棒的大规模AI模型（最多130万参数），实现零接触部署。 |
| [^69] | [CoRe-WAM: Condition-Aligned Distillation and Recurrent Action Refinement for Efficient World-Action Models](https://arxiv.org/abs/2612.36925) | 提出CoRe-WAM框架，通过条件对齐分布匹配蒸馏（CA-DMD）解决训练与推理时视频条件不一致的问题，并结合循环动作精炼机制，实现高效的世界-动作模型少步推理。 |
| [^70] | [Nonconvergent Nesterov Trajectories for Smooth Convex Objectives](https://arxiv.org/abs/2612.36924) | 本文通过构造光滑凸函数的反例证明，当阻尼参数 $\alpha<3$ 时Nesterov轨迹可以不收敛到单一点（聚点集可为整条线段甚至逃逸至无穷），从而确立了 $\alpha=3$ 是保证Nesterov流普遍点收敛的精确阈值。 |
| [^71] | [Learning to Surpass: Training Tool-Using Agents with Anchored Feedback](https://arxiv.org/abs/2612.36912) | 该论文提出“锚定比较反馈”训练方法，让工具使用智能体在满足硬约束的前提下通过比较式LLM裁判超越参考计划而非模仿它，在TripTailor旅行规划基准上将最终成功率从模仿学习的43.7%大幅提升至80.1%。 |
| [^72] | [DepthQuant: Depth Error Propagation for Mixed-Precision Bit Allocation](https://arxiv.org/abs/2612.36908) | DepthQuant提出了一种以深度误差传播为信号的混合精度量化方法，通过衡量精度变化对更深层及最终模型输出的影响来分配比特预算，克服了传统单层方法忽略深层信息的局限。 |
| [^73] | [Counterfactual Identification under Markov Equivalence](https://arxiv.org/abs/2612.36892) | 本文提出了在仅有PAG（部分祖先图）而非确切因果图时识别联合反事实查询的可靠且完备算法，并进一步扩展到以事实证据为条件的反事实查询。 |
| [^74] | [Separating Online and Private Learnability Using Random Graphs](https://arxiv.org/abs/2612.36889) | 该论文利用随机图构造反例，解决了差分隐私PAC学习中的三个开放问题，证明在线可学习性与隐私可学习性的等价性在全多类和部分二元概念类中均不成立，且有限的Littlestone维数与单调维数不足以保证隐私k-列表可学习性。 |
| [^75] | [Conformal Inference on the Number of Changepoints with Corrupted Observations](https://arxiv.org/abs/2612.36880) | 本文提出加权变点数量保形下界方法W-CLOCC及其元学习变体MW-CLOCC，通过对分类器不确定性高的观测降权，在观测数据受到未知比例污染的情况下仍能保持有限样本、无分布假设的变点数量下界保证。 |
| [^76] | [Information-Condensed EEG Representations for Open-World Auditory Attention Decoding](https://arxiv.org/abs/2612.36856) | 提出BottleFlow框架，通过时空瓶颈凝缩任务相关信息并利用特征驱动的动态路由机制进行分布自适应变换，学习可泛化的脑电表征，从而实现开放世界场景下鲁棒的听觉注意力解码。 |
| [^77] | [Scaling Hessian Interatomic Potentials via Self-Distillation](https://arxiv.org/abs/2612.36853) | 该论文提出HIP-UMA和HIP-Orb，通过自蒸馏策略——即利用仅在能量和力上训练的势模型已能产生准确Hessian这一发现，让现有模型同时提供表示和训练标签——将等变Hessian头附加到冻结的基础势骨干网络上，以低成本实现了兼具DFT精度、高速度和广泛化学覆盖性的分子Hessian预测。 |
| [^78] | [WhereMoves: Informative and Efficient Point Trajectory WAMs by Anticipating Where Motion Will Occur](https://arxiv.org/abs/2612.36837) | WhereMoves通过先预测未来有信息量的运动将发生的像素位置、再仅为这些少量关键像素生成轨迹并传播到冗余像素组，从而在提升信息量的同时大幅加速点轨迹世界-动作模型。 |
| [^79] | [A Centered Convex $Q$-Formulation and Primal-Dual First-Order Methods for Robust MDPs](https://arxiv.org/abs/2612.36835) | 该论文提出了一种基于状态依赖中心的凸Q-形式化方法来解决熵正则化鲁棒MDP中数值尺度差异大的问题，并设计了先学习中心再用算子外推或Mirror-Prox细化的两阶段原始-对偶一阶方法，实现了O(1/T)动作值误差与O(1/T²)正则化鲁棒策略损失的收敛保证。 |
| [^80] | [Generate Multiple Actions, Execute One: Experience-Guided Action Selection for LLM Agent Reinforcement Learning](https://arxiv.org/abs/2612.36829) | 该论文提出经验引导动作选择（EGAS），利用历史状态-动作结果构成的经验池，在不增加额外环境交互成本的前提下引导LLM智能体的动作选择与策略学习，从而提升强化学习中的信用分配效果。 |
| [^81] | [Certified Directional Re-Screening for Real-Time Planning With Learned World Models](https://arxiv.org/abs/2612.36767) | 该论文提出认证式方向性重筛选方法，通过将轨迹代价分解为平滑项与单调障碍项并利用每周期一次的轨迹敏感度构建确定性下界证书，使基于学习世界模型的采样式模型预测控制能够在不改变决策的前提下安全丢弃被剪枝的候选，同时证明基于范数的触发器在高维安全边界附近不可靠。 |
| [^82] | [Conformal Prediction for Multivariate Time Series over Graphs](https://arxiv.org/abs/2612.36762) | 该论文提出了一种面向图上多元时间序列预测的图感知保形预测方法，通过图正则化估计椭球形的非一致性分数，并设计了滑动窗口等新颖的保形预测程序来实现覆盖保证。 |
| [^83] | [Measuring and Improving Sparse Autoencoder Monosemanticity](https://arxiv.org/abs/2612.36745) | 该论文提出了一种简单有效的方法来度量稀疏自编码器特征的单语义性，并据此改进SAE的训练，使其学到的特征更加单语义、更可解释。 |
| [^84] | [Learning Hamiltonian dynamics on graphs with unobserved nodes](https://arxiv.org/abs/2612.36737) | 该论文提出GNHODE框架，通过基于滚动推演的训练策略和图神经网络对隐藏节点初始状态的推断，实现了对含未观测节点的图结构哈密顿系统的学习。 |
| [^85] | [Experts, Generalists, or Distillation? Reinforcement Learning Post-Training Recipes for Planning](https://arxiv.org/abs/2612.36734) | 本文基于开放权重模型开展实证研究，系统考察专家模型、通才模型与蒸馏等不同强化学习后训练配方对大语言模型规划能力提升的作用。 |
| [^86] | [Break the Chain, Gain a Margin: A Theory of Multi-Step Reasoning in LLMs](https://arxiv.org/abs/2612.36729) | 该论文提出了一个基于图论的大语言模型多步推理理论，证明模型虽然能内部识别长推理链，但链条越长区分真假推理连接的置信度越低，据此提出将长链分解为短段以增大训练间隔的多步推理原则，并在PHyRR强化学习框架中加以实现。 |
| [^87] | [Spatio-Temporal GraphSAGE Framework for Generalizable Power Grid Representations](https://arxiv.org/abs/2612.36724) | 提出了一种异构时空GraphSAGE框架，通过融合时间行为、物理属性和网络上下文来学习电网元素的通用表示，在多任务上达到与专用基线相当的性能，并实现了对未见电网的零样本迁移。 |
| [^88] | [CS-OPD: On-Policy Distillation with Calibrated Set Supervision](https://arxiv.org/abs/2612.36722) | CS-OPD将在策略蒸馏中的负反馈重新表述为校准集合监督，通过自适应匹配学生局部分数尺度并集中强化支撑不足的教师候选动作，实现有向概率重分配，兼顾条件拟合与任务准确率。 |
| [^89] | [Removing Shortcuts Is Not Enough: Auditing Graph Reasoning](https://arxiv.org/abs/2612.36721) | 该论文通过审计受控链式跟随任务发现，即使消除了计数捷径线索并加入辅助边监督，模型准确率仍随推理距离增加而从接近100%骤降至24-32%，表明仅去除捷径不足以保证真正的图推理能力，基准准确率可能夸大模型的真实推理水平。 |
| [^90] | [Rethinking Directional Constraints in Continual Learning through Spectral Capacity](https://arxiv.org/abs/2612.36720) | 本文揭示了对立的方向约束持续学习方法之所以有效源于共同的谱效应，并证明仅通过LoRA秩等简单调度控制更新谱容量（谱能量与有效秩）即可匹配甚至超越原有方向约束方法的性能。 |
| [^91] | [Anchor Collapse: Overfit Regressors Make Generative Downscaling Overconfident](https://arxiv.org/abs/2612.36719) | 论文揭示了两阶段生成式降尺度中的“锚点坍缩”失败模式——当训练数据稀缺时，过拟合回归器的锚点会使扩散生成器坍缩到锚点上并产生严重过度自信的集合预报，同时提出了基于回归器训练/留出误差比的低成本诊断方法以及交叉拟合锚定的修复方案。 |
| [^92] | [Function-Space Newton Methods for Neural-Network-Parametrized PDE-Constrained Optimization](https://arxiv.org/abs/2612.36709) | 该论文提出了一种“先优化后投影”的函数空间牛顿/Gauss-Newton方法，将无穷维优化格式Galerkin投影到神经网络参数化的广义切空间以求解PDE约束优化问题，同时保证稳定性在离散化过程中得以保持，显著提升了求解精度与计算效率。 |
| [^93] | [DRAFT-Solver: Dynamic spaRse Attention via node draFTing](https://arxiv.org/abs/2612.36698) | 该论文提出 DRAFT-Solver，一种双尺度代理模型架构，它通过潜在标记实现全局信息交换，并直接从数据中学习动态选择固定预算的节点子集进行细粒度稀疏注意力，从而在大型非结构化网格上高效求解稳态PDE。 |
| [^94] | [More transparency on transparent image classification models](https://arxiv.org/abs/2612.36682) | 本文提出了一个统一的部件/原型型透明图像分类模型评估框架，通过可互换的骨干网络、部件提取与正则化配置，并结合准确率与受XAI启发的可视化及度量指标，系统揭示了架构设计与约束选择对模型性能和可解释性的影响。 |
| [^95] | [Online Newton Step without Mahalanobis Projections](https://arxiv.org/abs/2612.36679) | 提出了归一化在线牛顿步（Normalized ONS）算法，在保持原有 $O(d\log T)$ 遗憾保证的同时，完全消除了计算代价高昂的马氏投影。 |
| [^96] | [Masked Generative Pretraining Improves Cross-Dataset Transfer in Pixel-Space Diffusion](https://arxiv.org/abs/2612.36664) | 该论文提出用掩码生成式预训练取代依赖手工数据增强的对比学习范式，从而显著提升像素空间扩散模型在跨数据集迁移场景下的表现。 |
| [^97] | [Uncertainty-aware deep learning for downscaling air quality concentrations](https://arxiv.org/abs/2612.36653) | 本文提出一个不确定性感知的贝叶斯深度学习框架，利用精细尺度土地利用和人口等数据将粗糙的CAMS化学传输模型输出降尺度至1公里分辨率的空气质量浓度，并同时提供预测置信度估计。 |
| [^98] | [How Much Does Label Smoothing Help?](https://arxiv.org/abs/2612.36649) | 该研究通过独立实现与预先注册判定规则，复现检验了关于标签平滑的三项主流论断，发现校准改善可稳定复现，但准确率提升仅部分复现，甚至在某些条件下出现反转。 |
| [^99] | [Learning Layer-Specific Ternary Thresholds via Hypernetwork Meta-Optimization](https://arxiv.org/abs/2612.36638) | 该论文提出一种超网络元优化方法，用一个仅含 4,610 参数的紧凑超网络，将每层实时的激活与梯度统计信息自适应地映射为非对称的层特定三值量化阈值，并借助温度控制的可微分量化器保证训练稳定，从而克服单一静态阈值无法适应各层权重分布巨大差异的问题。 |
| [^100] | [Discovering Recurring Tasks in Language Model Agent Logs by Clustering Execution Traces](https://arxiv.org/abs/2612.36633) | 该研究提出通过对语言模型智能体的执行轨迹进行聚类（采用TF-IDF加权指令表示配合平均链接聚类，在AppWorld上B-cubed F1达0.954）来从智能体日志中自动发现重复性任务，从而支持将历史执行编译为可复用程序以降低成本和延迟。 |
| [^101] | [DeltaMap: Learning Node-Level Decisions from Physical Feedback with Selective Tree Search for Technology Mapping](https://arxiv.org/abs/2612.36630) | DeltaMap通过选择性树搜索仅重新审视一小部分关键AIG节点的切割-单元决策，并利用布局物理反馈学习替代方案，在极有限的布局评估下显著改善布局线长。 |
| [^102] | [ROOT: Trajectory-Guided RTL Optimization via Imitation Learning from Synthesis-Selected Rewriting](https://arxiv.org/abs/2612.36620) | ROOT框架将RTL优化重构为轨迹预测问题，在综合反馈监督下从E图饱和过程中提取高质量重写序列作为专家演示，通过模仿学习训练出可泛化到未见过的RTL设计的可复用优化策略。 |
| [^103] | [TopTree: Generating 3D Tree Models from Aerial Images](https://arxiv.org/abs/2612.36617) | TopTree通过树冠分割、深度估计和图生成神经网络，仅凭单张俯视航拍RGB图像即可在几秒内重建出包含树枝骨架和树叶的复杂3D树木模型。 |
| [^104] | [Piecewise Bernstein Networks: Scalable, Compatible and Universal Learnable Activations](https://arxiv.org/abs/2612.36615) | 本文提出分段伯恩斯坦网络（PBN），一种可扩展、兼容且通用的可学习激活函数，能够精确再现ReLU等经典激活函数并逼近任意连续激活函数，在13个基准测试中表现出优于现有方法的性能。 |
| [^105] | [Malware Family Classification, Temporal Robustness, and Multi-Label Capability Detection on the MABEL Benchmark](https://arxiv.org/abs/2612.36612) | 该研究在MABEL基准上对8.2万余个恶意软件样本进行了严格评估，证明随机数据划分会严重夸大模型性能（XGBoost加权F1下降约18点），凸显了防泄露协议与时间分割评估对恶意软件分类实际部署的重要性。 |
| [^106] | [Accelerating R3GANs](https://arxiv.org/abs/2612.36603) | 本文提出两种在不更换生成器或判别器主干的前提下加速R3GAN训练的策略——惰性地在批次子集上评估梯度惩罚以降低每次更新的成本，并利用补丁白化初始化判别器输入层。 |
| [^107] | [A Modular Law of Robustness: Heterogeneous Mixtures, Vector-Valued Predictors, and Dependent Data](https://arxiv.org/abs/2612.36590) | 本文将 Bubeck-Sellke 鲁棒性定律模块化推广至异构混合、向量值预测器与相依数据（平稳马尔可夫及 β-混合序列）情形，在保持原有 ε√(nd/Q) 速率的同时，将六条定律统一为一个主定理框架。 |
| [^108] | [The emergence of curiosity: a dynamical consequence of learning](https://arxiv.org/abs/2612.36587) | 仅被训练最大化外部奖励的智能体会在学习过程中自发涌现出对知识的偏好——即使这些知识对其任务毫无用处，表明好奇心可以是学习动力学的一种涌现结果。 |
| [^109] | [Why Can More Uncertain Language Models Generate Less Diverse Outputs?](https://arxiv.org/abs/2612.36575) | 提高模型不确定性（token熵）并不保证生成更多样化的输出，因为局部随机性不等于全局多样性——当有效记忆受限时长程相关性减弱，导致跨响应的词频方差反而降低。 |
| [^110] | [DAGL: Direction-Aware Global-Local Modeling for Atmospheric Temporal Super-Resolution](https://arxiv.org/abs/2612.36570) | 提出DAGL方法，通过方向感知的全局-局部联合建模，将局部交互同时以中心-邻域状态关系和相对方向为条件，从而提升大气时间超分辨率中间状态重建对局部演变方向性变化的捕捉能力。 |
| [^111] | [Certified Private Task Adaptation for Trustworthy AI: A Model-Agnostic Framework](https://arxiv.org/abs/2612.36569) | 该论文提出了一种模型无关的差分隐私框架，可在访问受保护数据之前就对任务自适应所能实现的最大风险降低给出可认证的界，并通过纯中心差分隐私与纯本地差分隐私保障统计量、预测器、风险界及训练决策发布的隐私安全。 |
| [^112] | [End-to-End Polynomial-Time Deep Neural Network Construction via Cascaded Layer-Wise Extremum Alignment](https://arxiv.org/abs/2612.36560) | 该论文提出级联逐层齐次极值求解器，通过分层课程划分、冻结已求解前缀层和隔离无约束斜率储备等策略，首次实现了无需反向传播与回溯的端到端多项式时间多层神经网络确定性构建。 |
| [^113] | [Unifying Latent Denoiser with Decoder Makes Robust Image Generation](https://arxiv.org/abs/2612.36551) | 提出去噪-解码联合Transformer（DJT），将潜在去噪与图像解码统一到单一共享骨干网络中，在ImageNet上以少30%的参数量实现了gFID=0.97的鲁棒图像生成。 |
| [^114] | [Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation](https://arxiv.org/abs/2612.36522) | 该论文首个针对多教师在策略蒸馏（MOPD）建立系统性基准，在6个领域、3种模型规模上评测10种代表性方法（涵盖14个基准、450次检查点评估、约12,915.4 TPU小时），为这一工业界广泛应用但学术研究不足的方向提供了统一的比较基础。 |
| [^115] | [Behavior-Aligned Causal Transformer for Real-Time Neural Population Decoding](https://arxiv.org/abs/2612.36515) | 提出行为对齐因果Transformer（BACT），将因果Transformer的长程时间建模能力与显式准备性初始状态编码相结合，并通过因果一阶速度差分惩罚提升速度解码精度，实现了更优的实时神经群体解码。 |
| [^116] | [Entropy Signatures of Adversarial Suffixes for Indirect Prompt Injection in Tool-Using LLM Agents](https://arxiv.org/abs/2612.36512) | 该论文提出将预测熵变点监测器CPD Online作为行动前筛查手段，与困惑度过滤器互补，可在无需拟合检测器权重的情况下检测工具使用型LLM智能体中规避困惑度防御的流畅对抗后缀注入攻击，在相同5%误报约束下将召回率提升21至30个百分点。 |
| [^117] | [FlowMoG: Fine-Scale Likelihood Calibration of Normalizing Flows for Unified Industrial Anomaly Detection](https://arxiv.org/abs/2612.36502) | FlowMoG通过高斯混合层次建模与精细尺度的似然校准，以更少的参数实现了跨产品类别的统一工业异常检测，显著提升了对小缺陷的检测性能。 |
| [^118] | [FreeDIA: Search-Free Pretraining for DIA De Novo Peptide Sequencing](https://arxiv.org/abs/2612.36468) | FreeDIA提出了一种无需数据库搜索的预训练框架，利用序列无关的色谱监督学习DIA谱图中的前体-碎片归属，联合完成去噪与去卷积，从而提升从头肽段测序的性能。 |
| [^119] | [FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning](https://arxiv.org/abs/2612.36461) | FlashRobo通过高效推理后训练、专用草稿模型多token预测和双GPU解码megakernel三个组件，使开放VLM机器人策略实现近实时推理与行动，大幅降低推理延迟的同时提升了任务成功率。 |
| [^120] | [When Does Looping Help? Adaptive Depth and Risk Reversal in Neural Networks](https://arxiv.org/abs/2612.36453) | 该论文量化了循环（权重共享）网络的“降低最坏情况风险但更易拟合噪声”这一权衡，证明适当深度的循环可在光滑度大于一的 Hölder 类上达到极小极大速率，并揭示了循环与非共享网络之间由交互强度决定的急剧风险反转现象。 |
| [^121] | [SFFS: Sparse FlashAttention with FP8 Softmax](https://arxiv.org/abs/2612.36450) | 该论文提出SFFS方法，通过将低于运行行最大值截止阈值的softmax分数置零、用FP8精度计算剩余指数运算并跳过PV乘积中可忽略的整块，以仅0.72个百分点的平均准确率代价缓解了长上下文注意力中softmax指数运算的硬件瓶颈。 |
| [^122] | [PIVOT: Reference-Calibrated Progress from Vision-Language-Action Representations](https://arxiv.org/abs/2612.36440) | PIVOT利用冻结的视觉-语言-动作（VLA）表征并结合单次成功示范，无需训练额外奖励模型即可构建细粒度的机器人操作任务进度反馈，有效区分视觉相似但进度不同的状态。 |
| [^123] | [UAMCoord: Spatiotemporal Reinforcement Learning for On-Demand Network-Level eVTOL Service Scheduling](https://arxiv.org/abs/2612.36439) | 提出UAMCoord——一种结构感知的时空强化学习框架，通过OD对齐的异构状态表示、选择性状态空间建模与动作掩码，将网络级eVTOL派遣建模为受约束的跨期调度问题，实现即时服务与未来网络运力的联合优化。 |
| [^124] | [SLOVA: Multi-Task Policy Learning via Visual-Action Alignment for Separating Look-Alike Observations Whose Actions Differ](https://arxiv.org/abs/2612.36421) | 提出SLOVA多任务操作策略，通过视觉特征与动作自编码器潜在表示之间的对比损失对齐视觉与动作，迫使视觉编码器区分外观相似但动作不同的观测，该方法仅用于训练、部署时零额外参数，在LIBERO五个套件130个仿真任务上达到96.2%平均成功率。 |
| [^125] | [Data-Driven Policy Gradient Learning for Continuous-Time Stochastic Control under Recursive Utility](https://arxiv.org/abs/2612.36407) | 本文提出了一种针对递归效用下连续时间随机控制的无模型强化学习算法，利用随机极大值原理将哈密顿梯度分解为边际效用过程与马尔可夫归一化梯度并分别通过内循环学习，同时建立了算法的收敛性。 |
| [^126] | [Swivel: Learning Rotation-Aware Video Motion Control from Real-World Videos](https://arxiv.org/abs/2612.36404) | Swivel利用3D基础模型从真实视频中自动提取刚体部分及其六自由度运动，无需人工标注即构建大规模配对数据集，并据此训练视频扩散模型实现稀疏而精确的六自由度旋转感知运动控制。 |
| [^127] | [CR-PFN: In-Context Prediction of Cumulative Incidence under Competing Risks](https://arxiv.org/abs/2612.36398) | CR-PFN是一种仅用合成数据训练的先验数据拟合网络，通过上下文学习在竞争风险场景下一次前向传播即可预测2至6种原因的累积发病率函数，其预测精度超越了原因特定Cox回归和逐原因应用的SurvivalPFN。 |
| [^128] | [Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment](https://arxiv.org/abs/2612.36394) | Firefly提出了一个完全无乘法器的脉冲驱动状态空间模型，在真实神经形态芯片上实现了位精确的并行整数端侧部署，且无需重新训练即可达到与使用乘法的int8版本几乎相同的精度。 |
| [^129] | [A Geometric Theory of Class Subsetting in Neural Collapse with Applications to Machine Unlearning](https://arxiv.org/abs/2612.36393) | 本文建立了单纯形等角紧框架的子集封闭性质，将神经坍缩理论扩展到类别集合变化的情形，并提出类别中心特征反转（CCFR）作为类别级机器遗忘中在表示层面检测残留知识的诊断方法。 |
| [^130] | [Non-Stationary Quantum Bandits under a Variation Budget](https://arxiv.org/abs/2612.36392) | 该论文提出了针对变化预算下非平稳量子多臂老虎机的周期性重启算法，实现了 $\widetilde{O}(K+\sqrt{K V_T T})$ 的动态遗憾，并在中等漂移情形下将经典的 $T^{2/3}$ 依赖性优化为 $\sqrt{T}$，证明了量子优势在非平稳环境中仍可通过重启策略得以保持。 |
| [^131] | [Pareto Variational Autoencoder](https://arxiv.org/abs/2612.36387) | 本文提出了一类新的对称帕累托分布以及基于γ-幂散度最小化的ParetoVAE模型，能够捕捉生成建模中的重尾目标分布，并提升图像去噪等下游任务对噪声的鲁棒性。 |
| [^132] | [NoteStradamus: Notes to Predict Closed LLM Behavior](https://arxiv.org/abs/2612.36386) | 提出“行为笔记”方法：由语言模型根据封闭大模型答案的标注样本，为每个领域撰写描述其错误模式的一段解释，并通过智能体框架迭代优化笔记，从而在无法访问模型内部的情况下有效预测封闭大语言模型在新问题上的错误行为。 |
| [^133] | [How Cut Layers and Protocols Shape the Generalization of Split Learning](https://arxiv.org/abs/2612.36372) | 该论文通过将分割学习中各层更新表示为切分点的函数，证明了在匹配初始化、步长和随机性的条件下，序贯分割学习与SFL-V1的迭代在不同切分层之间保持不变，并基于平均 $L_2$ 稳定性分析，在无需梯度一致有界假设下给出了凸与非凸泛化边界，揭示了客户端梯度能量在稳定性（$M^{-2}$）与优化残差（$M^{-1}$）中的不同缩放规律。 |
| [^134] | [Raiden: Multi-Modal Data Collection and Digital-Twin Policy Evaluation for Bimanual YAMs](https://arxiv.org/abs/2612.36361) | 提出了开源工具包Raiden及其数字孪生版本Raiden-Sim，为双臂YAM机械臂打通了从多模态遥操作示教数据采集到自动化、统计严谨的策略评估的完整流程，并发布了含九个双臂任务、每个任务200条示教数据的基准。 |
| [^135] | [Measure First: The Noise Floor of an Autonomous Research Loop Dominates Its Accept Rule](https://arxiv.org/abs/2612.36359) | 该论文通过480次重跑生产级流水线、分析26个系统的源代码以及重放11种决策规则，首次系统测量了自主研究回路评分信号的噪声水平，证明运行间噪声极大并主导了改动的接受判断，使真实改进无法与噪声区分。 |
| [^136] | [KU-GAD: Rethinking Semi-Supervised Graph Anomaly Detection with Known-Unlabeled Discrimination](https://arxiv.org/abs/2612.36355) | 提出理论驱动的KU-GAD框架，从群体视角证明已知-未标注判别分数能保持异常与正常的似然比排序，并通过正常校准的多跳图响应从多尺度图表示中估计异常排序分数。 |
| [^137] | [Elastic Rank Allocation for Fine-Grained Quality-Latency Control in Diffusion Transformers](https://arxiv.org/abs/2612.36351) | 提出ElasticRank方法，利用激活白化奇异值分解构建嵌套低秩近似，通过跨模块和采样步骤弹性分配秩，实现扩散Transformer细粒度的质量-延迟控制。 |
| [^138] | [Same Rankings, Different Learning Outcomes: Evaluating Visual Rewards for Robot Learning](https://arxiv.org/abs/2612.36350) | 本研究通过仿真与真实机器人的强化学习实验证明，视觉奖励模型的离线评估分数（时间相关性与轨迹排名）无法可靠预测其对策略学习的实际效用，高分奖励甚至可能阻碍学习，因此离线指标改进并不代表学习效用的提升。 |
| [^139] | [How Much of Agent-Benchmark Progress Is Certifiable?](https://arxiv.org/abs/2612.36344) | 该论文提出以比特为单位量化智能体基准测试中的选择代价，推导出可认证最小提升的精确公式（乘积 e 值可达到该极限），并应用于 SWE-bench Verified：新任务提升的符号可在 369 比特选择下得到认证，但新环境提升的认证代价要高得多。 |
| [^140] | [Many-to-Many Sparse Routing between Interpretable Features](https://arxiv.org/abs/2612.36334) | 该论文通过在固定输入与输出特征字典之间拟合稀疏线性映射来建模MLP子层中可解释特征的多对多路由，其路由系数不仅能重建MLP输出，还可预测模型对特征干预的响应，并揭示出可加性组合的语义路由电路。 |
| [^141] | [Programmable quantum alternating minimization circuits for multiple learning objectives](https://arxiv.org/abs/2612.36330) | 本文提出可编程双区块量子交替最小化电路，通过目标寄存器选择损失与正则项并在多目标间共享条件更新，无需中间测量或经典反馈即可实现连贯训练，且电路共享可大幅减少约84%的门数量。 |
| [^142] | [A Physically Consistent Gradient-Boosted Surrogate for Adequacy Assessment in Wind-Integrated Power Systems with Battery Storage](https://arxiv.org/abs/2612.36325) | 该论文提出了一种物理一致的梯度提升机器学习代理模型，能够快速准确地预测含风电与电池储能电力系统的充裕度指标（LOLH、LOLE、EENS），从而大幅降低大规模概率性充裕度评估中时序仿真的计算成本。 |
| [^143] | [AquaPIC: Boosting On-device LLM Quantization via Prefetching Input-wise Compensation](https://arxiv.org/abs/2612.36316) | 该论文提出 AquaPIC 方法，通过预取针对不同输入区域的专用低秩补偿器，在不增加数据传输量的前提下突破设备内存限制，有效恢复设备端 LLM 量化所损失的精度。 |
| [^144] | [Graph Neural Networks for Capturing System Structure in Surrogate Simulation Models](https://arxiv.org/abs/2612.36302) | 该论文提出了一种基于图神经网络的新型仿真元建模框架，首次支持模型结构随设计方案变化的仿真系统建模，并通过结合生成式网络使单一元模型能够同时输出汇总统计量和独立同分布样本。 |
| [^145] | [Local Attraction to Every Effective Width in Shallow ReLU Regression](https://arxiv.org/abs/2612.36301) | 本文构造了一个强凸多项式目标函数，证明在浅层ReLU回归中从1到m的每个有效宽度都能被梯度流和梯度下降局部吸引，从而形成至少 $2^{m-1}$ 个连通分量的一致次优极小值，揭示了训练可能停留在任意有效宽度的现象。 |
| [^146] | [How to Reuse a Representation](https://arxiv.org/abs/2612.36293) | 本文研究了跨抽象层次复用表示（如训练历史摘要）的条件，并证明对于固定子空间更新的正则化最小二乘，所有可能单次更新前后的分数决定了保留每个分数的历史的最粗划分。 |
| [^147] | [Rate-Optimal All-Time Wasserstein Generation by Fixed ReLU Recurrences](https://arxiv.org/abs/2612.36284) | 该论文证明仅凭一个由单个实数偏置编程、宽度为$4k+29$的固定ReLU层递归，即可在所有时刻以率最优的$O((1+t)^{-1/k})$ Wasserstein误差逼近$[0,1]^k$上的任意Borel分布，并给出了即使对手可自适应选参也成立的匹配下界。 |
| [^148] | [OligoBench: Benchmarking Foundation Models for Biological Feature Discovery in Oligonucleotide Design](https://arxiv.org/abs/2612.36282) | OligoBench是一个基准测试框架，用于评估通用基础模型能否自主发现寡核苷酸设计中有生物学意义的特征，实验表明多个模型家族的基础模型在ASO和siRNA活性数据集上均一致优于仅使用寡核苷酸的基线方法。 |
| [^149] | [einsum++: An Optimizing Generalized Einsum Compiler](https://arxiv.org/abs/2612.36277) | 本文提出einsum++编译器，将einsum算子推广以支持卷积、稀疏gather和Clebsch-Gordan乘积等操作，能够生成多种C++/CUDA实现并自动为硬件选择最快版本，并可作为PyTorch中的JIT编译器直接调用。 |
| [^150] | [BTS-Flow:Modeling Multimodal Sequences as Heterogeneous Observations of Continuous Latent Dynamics](https://arxiv.org/abs/2612.36274) | 该论文提出BTS-Flow，一种连续时间状态估计模型，将多模态序列建模为共享连续潜在动力学的异构观测，通过模态特定观测函数和状态相关/私有分量分解，实现观测事件间的状态传播与多模态证据到来时的估计修正。 |
| [^151] | [Three Domains, One Direction: Reasoning-Calibration Steering Transfers Across Domains](https://arxiv.org/abs/2612.36266) | 该研究发现从数学、代码和逻辑多领域汇集激活中提取的单一引导向量即可实现跨领域的推理校准迁移，在 MATH-500 上最高带来 14.2 个百分点的准确率提升。 |
| [^152] | [Correspondence, Not Similarity: What Transfers in Relational Distillation](https://arxiv.org/abs/2612.36258) | 关系蒸馏中真正起作用的是真实的教师-学生对应关系而非相似性本身——真实对应关系在58个基准任务中改善了42-45个任务均值，并将主要尺度迁移误差降低1.2-1.3%，而随机引导的对照仅改善26/58。 |
| [^153] | [Augmented Projection Pursuit for Debiased High-Dimensional Causal Inference](https://arxiv.org/abs/2612.36245) | 提出APPDRE框架，通过联合利用密度比和结果信息来学习投影方向和基函数，避免了传统密度比估计误差向下游因果推断目标传播一阶偏差的问题，并实现了精确的经验平衡和非渐近收敛保证。 |
| [^154] | [What Does a Fitted Temperature Measure?](https://arxiv.org/abs/2612.36237) | 本文证明拟合温度并非噪声水平，而是噪声平滑与向先验收缩的乘积，并刻画了在尺度匹配时 logit 误差方差可从数据估计、在尺度不匹配时其识别集仅有闭式上界的条件。 |
| [^155] | [Weight-Space Programming as Knowledge Editing: An Exploratory Study of Agent Strategies](https://arxiv.org/abs/2612.36214) | 该研究探索了语言模型智能体在无梯度权重空间知识编辑中的策略，发现智能体主要依赖参数知识中已有的编辑方法而非基于实际读取的权重构建新方法，并将其中最新颖的构造整合为一种在保持ROME效能的同时减少附带变化的通用编辑方法。 |
| [^156] | [DepthGate: Depth-Aware Gated Steering for Instruction-Data Separation in LLMs](https://arxiv.org/abs/2612.36208) | DepthGate 提出一种深度感知框架，通过在模型逐层计算中引入角色感知门控机制，将指令-数据分离从输入格式层面扩展到隐藏状态计算层面，从而在模型内部抵御提示注入攻击。 |
| [^157] | [PlanSpan: Learning Adaptive Execution Horizons for Vision-Language-Action Models](https://arxiv.org/abs/2612.36206) | 提出PlanSpan，一种基于强化学习、在半马尔可夫决策过程框架下训练的时域策略，使冻结的VLA模型能够自适应地选择执行的动作数量，从而在及时纠错与协调运动之间取得平衡。 |
| [^158] | [Local Constraint-Based Causal Discovery in the Presence of Cycles and Latent Variables](https://arxiv.org/abs/2612.36205) | 本文提出了一种在同时存在循环和潜在变量的情况下仍然可靠且完备的局部约束式因果发现算法，能够恢复与全局因果发现一致的目标变量周边因果结构。 |
| [^159] | [DeFusion: Decompiling Large Neural Networks from Optimized x86 Binaries](https://arxiv.org/abs/2612.36199) | DeFusion是首个能够从优化的x86二进制文件中反编译出Transformer和大型语言模型等大规模神经网络的框架，它通过结合LLM的语义推理能力与精确的静态和动态程序分析，克服了现代AI编译器带来的复杂算子融合挑战。 |
| [^160] | [LITHE: Lattice-Indexed Twin Hadamard Encoding for Diffusion Personalization](https://arxiv.org/abs/2612.36193) | LITHE 将 LoRA 适配器编码为基于确定性哈达玛码本的整数索引流，使磁盘占用缩小至多 190 倍、可在 80 GB 显存内常驻上万个适配器槽位，并支持批次内每张图像使用不同适配器，推理性能与优化基线相当甚至更快。 |
| [^161] | [Beyond Semantic Relevance: Constraint-Aware Reranking for Industrial Product Matching](https://arxiv.org/abs/2612.36186) | 该论文提出一种将 MacBERT 语义排序器与基于 Google 通用表达式语言的规则引擎相结合的约束感知重排序方法，通过对属性冲突进行概率加权并引入考虑共享不确定性的决策边际，在工业产品匹配中有效减少规格冲突并保留符合条件的报价。 |
| [^162] | [From Rules to Concepts and Back: Learning Relational Abstractions for Multi-Hop Reasoning](https://arxiv.org/abs/2612.36184) | 提出CBM-Cortex概念瓶颈模型，无需概念监督即可从归纳规则中自动学习关系抽象概念，利用这些概念在可证明保持推理结果的前提下压缩规则系统并提出新规则，在CLUTRR多跳推理任务上实现更强的泛化能力。 |
| [^163] | [Evolutional machine learning-based global field reconstruction of transient flows](https://arxiv.org/abs/2612.36178) | 该论文提出了一种进化机器学习方法，通过根据传感器测得的瞬态流动动力学特性动态更新模型内部的基函数或权重分布，成功实现了涡-阵风-翼型相互作用等剧烈非定常流动的全局流场重构。 |
| [^164] | [Confidence Has Parts: The Circuit Components Behind Verbalised Confidence in LLMs](https://arxiv.org/abs/2612.36174) | 该研究在电路组件的细粒度层面揭示了LLM语言化置信度的形成机制，识别出上下文处理、置信度方向计算和置信度转换三类专门化组件，并据此提出了能够可控干预模型置信度的目标组件干预方法。 |
| [^165] | [Inductive Biases in Natural Systems](https://arxiv.org/abs/2612.36167) | 本文考察了自然智能中四种生物学归纳偏置（模块化组织、感觉通路压缩编码、局部与长程连接、发育轨迹），主张人工智能应借鉴进化凝练的归纳偏置，而非对进化已解决的问题从零开始学习。 |
| [^166] | [Matching Subsequence Counts Does Not Determine Whether a Network Learns](https://arxiv.org/abs/2612.36159) | 该论文证明：即使两次训练在源标签的所有固定长度子序列计数上完全匹配，其最终极限预测风险仍可能不同，表明子序列计数匹配不足以决定网络的长期学习结果。 |
| [^167] | [Learning the Logical Construction of Concepts: Autonomous, Completely Reducible and Intervenable Hierarchies](https://arxiv.org/abs/2612.36155) | 该论文提出完全可约概念瓶颈模型（CR-CBM），在单一最小描述长度目标下自主学习应构建哪些中间概念及其层次组织方式，并将概念读出展开为可执行程序，从而实现无需重新训练的严格局部干预和自主的层级构建。 |
| [^168] | [LEAH: Jointly Training LLM Agents to Act and Revise Their Harness](https://arxiv.org/abs/2612.36154) | 提出LEAH方法，利用层次化强化学习联合训练大语言模型智能体在任务执行中自主决定何时及如何修正自身运行框架并执行环境行动，克服了现有方法将模型与框架优化相互割裂、框架指导一成不变的局限。 |
| [^169] | [Vision-Language-Action Models are Inherent Verifiers: Test-Time-Scaling via Likelihood-Based Visual Prompting](https://arxiv.org/abs/2612.36153) | 本文提出基于似然的视觉提示（LVP）这一无需训练、无需外部验证器的测试时扩展框架，通过将候选动作投影为图像上的结构化视觉提示并让VLA模型以视觉问答方式自行评估动作质量，首次揭示通用型VLA模型可作为自身的固有验证器。 |
| [^170] | [Scale-aware Identifiers for Generative Recommendation](https://arxiv.org/abs/2612.36146) | 提出尺度感知残差量化（SRQ），通过在残差更新中引入投影幅度得到正交且最小范数的残差，并结合分位数幅度标记构建SIGER标识符，从而提升生成式推荐的性能。 |
| [^171] | [Bayesian Active Ranking from Pairwise Comparisons: A Unified Framework for LLM Leaderboards](https://arxiv.org/abs/2612.36136) | 本文提出了一个贝叶斯主动排序框架，通过模型质量的联合后验分布来报告LLM排名、量化不确定性并优化比较预算，利用最小化后验期望Kemeny距离和Softmax成对风险采样策略，为Chatbot Arena等LLM排行榜提供了统一的统计方法论。 |
| [^172] | [NILES: A Circuit Language for Foundation Models in Generative Physical Design](https://arxiv.org/abs/2612.36133) | 该论文提出 NILES——一种类似 SMILES 的电路 token 序列语言，用统一语法将标准单元、布线网络和网表子图的结构与物理信息编码为对齐序列，并据此构建了无需图编码器的电路基础模型 NILESformer。 |
| [^173] | [CoverPipe: A New Communication Protocol for Low-Bandwidth Pipeline Parallelism](https://arxiv.org/abs/2612.36109) | 提出了CoverPipe，一种基于输入自适应稀疏化的流水线并行训练方案，通过动态保留每个样本的显著特征，克服了传统静态投影压缩在低带宽网络下损害模型可训练性的根本局限。 |
| [^174] | [CoRePo: Co-optimized Refinement Poisoning Attacks on Sequential Recommenders](https://arxiv.org/abs/2612.36097) | 该论文提出CoRePo方法，通过协同优化生成器训练与投毒序列生成两个环节，在保持目标物品推广攻击有效性的同时，提升投毒用户画像的真实性与多样性，从而增强对序列推荐系统攻击的隐蔽性和效果。 |
| [^175] | [CausalCache: Aligning Computation with Action in Diffusion Policies](https://arxiv.org/abs/2612.36088) | CausalCache提出了一种无需训练的缓存编译框架，通过测量干预传播到末端执行器位姿后的任务空间后果（而非简单的特征相似度）来分配缓存，从而在加速扩散机器人策略的同时保持控制精度。 |
| [^176] | [Multiscale Local Extended Nearest Neighbors via Bidirectional Evidence](https://arxiv.org/abs/2612.36087) | 提出多尺度局部扩展最近邻（ML-ENN），通过在多个邻域尺度上融合正向与反向的局部类别证据，构建了尺度不变、具备理论保证且在16个公开数据集上超越调参后KNN和ENN的分类方法。 |
| [^177] | [MicroAgent: Agentic Learning for Microstructure Quantification from Diffusion MRI](https://arxiv.org/abs/2612.36086) | MicroAgent是一个物理信息引导的智能体框架，通过上下文强化学习自动为稀疏采样的扩散磁共振微结构定量化设计自监督算法，并在多种高度加速采集设置下取得了低于传统拟合和自监督方法的误差。 |
| [^178] | [Collision-Aware Grant-Free Near-Field Localization with Reconfigurable Intelligent Surfaces](https://arxiv.org/abs/2612.36076) | 提出残差源集估计（RSSE）混合框架，利用近场波前曲率和RIS状态多样性，无需已知用户数或先验信号分离即可从叠加信号中恢复完整用户集，解决了免授权网络中相同导频用户碰撞导致的弱用户被掩盖的用户计数与定位难题。 |
| [^179] | [ARTISAN: Unlocking LLM Kernel Optimization on Hardware Agents Have Yet to Master](https://arxiv.org/abs/2612.36066) | ARTISAN无需更新模型权重，通过在少量专家内核上实践并利用专家与智能体之间的差异来发现被遗漏的优化决策，使LLM智能体能够自动优化其尚未掌握的AI加速器（如Trainium 2/3、Tenstorrent）上的内核，实现最高3.43倍的加速。 |
| [^180] | [Online Queue-Position Estimation from Level-2 Order Books Using Level-3 Supervision](https://arxiv.org/abs/2612.36065) | 本文将Level-2订单簿中的队列位置跟踪转化为以Level-3真值监督、满足O(1)亚微秒级延迟约束的在线估计问题，通过DAgger模仿学习求解，并借助形式化验证的撮合引擎在71只美股和CME ES期货上验证了其有效性。 |
| [^181] | [Moran-Guided Pyramid Spatio-Temporal Graph Network for Multilevel Virtual Activity Forecasting on Web Map](https://arxiv.org/abs/2612.36061) | 提出MP-STGNet模型，利用全局与局部莫兰指数刻画时变空间自相关性，并通过门控跨尺度特征融合利用瓦片四叉树层级结构，实现多层级OpenStreetMap瓦片访问量预测。 |
| [^182] | [End-to-End Scaling Ladders via Item-Response Scaling Laws](https://arxiv.org/abs/2612.36051) | 该论文提出基于项目反应缩放定律构建覆盖预训练与后训练的端到端缩放阶梯，证明模型潜在能力与计算量呈对数线性关系，其预测误差比BpB方法降低1.7-2.5倍，并能跨规模量化后训练效果（如SFT+GRPO相当于1.84倍计算乘数）。 |
| [^183] | [Statistical Obstructions and Algorithms in Learning with Partial Missingness](https://arxiv.org/abs/2612.36050) | 该论文首次系统研究了部分缺失（坐标级缺失）下的可实现污染模型学习问题，揭示了与全有或全无缺失情形截然不同的统计与计算现象，并在高斯均值估计中确定了 $\alpha = \Theta(\varepsilon)$ 处的信息论转变。 |
| [^184] | [Multi-Dimensional Weighted Agreement](https://arxiv.org/abs/2612.36045) | 提出多维加权一致性（MDWA）方法，在标签呈层次结构时对每个实例的标注者一致性进行评分，能够捕捉树型和有向无环图型层次结构中内部节点的一致与分歧，从而支持选择高置信度实例或丢弃低置信度实例。 |
| [^185] | [GP-JEPA: Learning Distributional World Models under Partial Observability with Gaussian Processes](https://arxiv.org/abs/2612.36031) | GP-JEPA提出了一种基于高斯过程的无动作联合嵌入预测架构，通过KL散度匹配预测的未来分布，在部分可观测条件下学习分布式世界模型，并在儿科病房与手术监测数据上显著降低了隐变量预测误差和观测心率MSE。 |
| [^186] | [SelfBlock: Self-Block Diffusion for Sequence Modeling](https://arxiv.org/abs/2612.36030) | SelfBlock提出了一种自块扩散方法，通过为近处和远处历史分别使用不同的KV来源（块局部上下文编码器提供近处KV，去噪器写出由所有层共享的最终层KV用于远处上下文），并限制干净注意力于块内以减少查询-键对数量，从而实现更高效的序列建模。 |
| [^187] | [Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections](https://arxiv.org/abs/2612.36000) | 该论文在统一设置下（模型规模从300M到6B参数）比较了多种残差流扩展方法的成本与实际权衡，并提出了仅需几行代码、开销几乎可忽略的嵌入跳跃连接（ESC），仅凭自身即可达到与复杂扩展方法相当的效果。 |
| [^188] | [What Connected-Vehicle Data Can and Cannot Verify about Congestion-Onset Warnings](https://arxiv.org/abs/2612.35999) | 该研究通过对比加州环形检测器与Wejo车联网行程数据，量化了观测稀疏性对拥堵发生预警评估的影响，发现车联网数据中23.9%的预警起点因数据缺失而无法评分、最高召回率仅0.122，揭示了车联网数据在验证拥堵预警能力上的固有局限。 |
| [^189] | [One Free Knob: Sampling Temperature as an Untested Axis in Speech Deepfake Detection](https://arxiv.org/abs/2612.35993) | 本文构建了GenVariSpoof大规模数据集，首次系统揭示采样温度是语音深度伪造检测中被长期忽视的关键变量——仅改变温度即可使现有检测器的等错误率从12.2%–25.5%恶化至62.1%–88.4%。 |
| [^190] | [Curvature-Regularized KANs Outperform Tuned MLPs on Raw Tabular Features](https://arxiv.org/abs/2612.35972) | 通过对每个B样条边函数施加惩罚样条曲率惩罚进行正则化，KAN在原始表格特征上的表现超越了调优后的MLP和XGBoost，例如在HIGGS数据集上达到0.7956的准确率，且去掉该惩罚后性能会跌落至MLP之下。 |
| [^191] | [Noise-conditioned Q-Adjoint Anchoring](https://arxiv.org/abs/2612.35966) | 提出了噪声条件化Q伴随锚定（NQA），一种推理高效的离线到在线强化学习技术，通过伴随匹配沿直线流轨迹传播评论家梯度，克服了现有直线流方法在策略学习与分布式回报估计中的表达能力限制。 |
| [^192] | [Geometric Deep Learning for Molecular Modelling and Design](https://arxiv.org/abs/2612.35952) | 该论文利用所有分子系统共享的基本原理——原子及其在三维空间中受物理定律支配的相互作用——构建了几何深度学习统一框架，并引入几何Weisfeiler-Leman测试（GWL）来刻画不变与等变图神经网络的表达能力，以推进分子表示学习、生成建模与分子设计。 |
| [^193] | [GhostMatch: Validation-Free Online Batch Selection for LLM Training via Submodular Gradient Matching](https://arxiv.org/abs/2612.35943) | GhostMatch提出了一种无需验证集的LLM训练在线批次选择方法，通过将梯度匹配建模为梯度空间中的单调次模设施选址问题获得$(1-1/e)$近似保证，并利用ghost内积在无需显式计算每个样本梯度的情况下保留候选批次的梯度几何结构。 |
| [^194] | [Duet: Harmonizing Compute and Memory Demands for LLM Decoding](https://arxiv.org/abs/2612.35933) | Duet提出了一种软硬件协同设计，在单一阵列上同时执行算力受限的全连接层和内存受限的注意力算子，使两者互补利用彼此闲置的资源，从而高效协调LLM解码中的算力与内存需求。 |
| [^195] | [Affordable Symmetries for Ultrafast Jet Tagging](https://arxiv.org/abs/2612.35926) | 本文通过系统评估发现仅绕束流轴旋转和沿束流轴洛伦兹推进对称性对喷注标记有效，据此提出嵌入这些对称性的“提升向量神经元”架构，并在FPGA上实现首个满足低于100纳秒推理触发条件的超快对称性喷注标记器。 |
| [^196] | [Asterism: 3D Parallel Sparse Attention for Large-Scale Graph Transformers](https://arxiv.org/abs/2612.35924) | Asterism是一个用于训练图Transformer的新库，通过自定义3D混合并行方法和针对高度稀疏、度分布不均匀图的融合图注意力内核，可在超过一千个GPU上扩展到具有数十亿边和数百万节点的图。 |
| [^197] | [Peer Check: When a Second Model Beats Self-Assessed Confidence in Binary LLM Classifiers](https://arxiv.org/abs/2612.35918) | 当两个LLM分类器的准确率足够接近时，将第二个独立模型与答案的一致性以50/50比例与自我评估置信度平均（即“同行校验”），可以显著提升置信度预测的AUROC性能。 |
| [^198] | [On the Robustness of Geometric Graph Neural Networks to Manifold Perturbations](https://arxiv.org/abs/2612.35909) | 本文从嵌入层面的扰动模型出发，为基于流形嵌入图训练的图神经网络推导了端到端的输出稳定性保证，明确刻画了核带宽、嵌入几何、扰动能量、样本量与网络放大因子的作用，并通过图像分类实验验证了这些界的预测能力。 |
| [^199] | [SAT Solving with Neural Cellular Automata](https://arxiv.org/abs/2612.35903) | 该论文提出CAssata——一种神经细胞自动机SAT求解器，通过事后植入与自约简采样从失败搜索中自动生成训练数据，使学到的局部规则能够从小型SAT实例泛化到更大规模的实例。 |
| [^200] | [Do LLMs Have Research Taste? An Analysis Using BoLeBench](https://arxiv.org/abs/2612.35887) | 该论文提出BoLeBench基准，通过让LLM阅读同一机器学习任务两次尝试的无结果描述并预测哪次得分更高，以实际执行结果作为客观真值，首次系统量化了大语言模型的“研究品味”这一前瞻判断能力。 |
| [^201] | [Where Low-Bit VLA Policies Fail: Layer Isolation and Conditional Recovery on LIBERO-Spatial](https://arxiv.org/abs/2612.35884) | 该论文通过对VLA策略进行逐层隔离的量化实验，发现量化失败往往集中于极少数关键层（如时间步嵌入器和动作输出投影），仅在四比特量化下保护这些关键层即可近乎完全恢复LIBERO-Spatial上的任务成功率。 |
| [^202] | [Arrow Flow Matching for Reaction Mechanisms](https://arxiv.org/abs/2612.35855) | 该论文提出箭头流匹配生成模型，以化学家所画箭头的矩阵形式（四元素字母表中的移动）作为基元事件，从而在离散流匹配建模反应机理时精确保证电子数守恒。 |
| [^203] | [ScorePlace: Physical-Feedback Score-Based Diffusion for Timing-Aware Chip Placement](https://arxiv.org/abs/2612.35839) | ScorePlace无需外部训练数据，直接从实测时序物理反馈中学习布局分布，利用基于分数的扩散模型实现时序感知的芯片布局。 |
| [^204] | [MARVEL: Safe and Resilient Multi-Agent Reinforcement Learning under Actuator-Side Attacks](https://arxiv.org/abs/2612.35837) | 本文提出MARVEL统一框架，将攻击韧性控制屏障函数（AR-CBF）与韧性感知奖励塑形集成到多智能体强化学习训练中，使网联自动驾驶车辆在执行器侧攻击下能够同时内化安全与韧性双重目标。 |
| [^205] | [Improving Both Active and New Shopping Mission Engagement with Lightweight Interest Modeling](https://arxiv.org/abs/2612.35836) | 该论文提出MINT——一个在DIN基础上构建的轻量级使命感知兴趣网络，通过多头兴趣表示、时间感知兴趣演化、并行兴趣塔和门控激活四项设计，在不引入昂贵序列模型的情况下同时提升用户对活跃购物使命的参与度并激发新的购物兴趣。 |
| [^206] | [Equilibrium of Thoughts: Reasoning as Iterative Stabilization Under Adversarial Probing](https://arxiv.org/abs/2612.35826) | 该论文提出“思维均衡”框架，将推理重构为对抗性探查下的迭代稳定化过程，并发现强跨模型批评者是关键瓶颈——其能力可替代推理者能力，使较弱的32B推理模型在AIME上提升20分。 |
| [^207] | [Convex Information-Theoretic Formulation for Source-Free Multiple-Source Domain Adaptation](https://arxiv.org/abs/2612.35825) | 该论文提出 XI-FORM 框架，将无源多源域自适应重新表述为受约束的信道容量问题，通过凸规划联合学习全局源权重与实例级专家责任，从而获得全局最优解、事后风险证书，并保持预训练源专家固定不变。 |
| [^208] | [A Bayesian Framework for Evaluating Large Language Models as Synthetic Participants](https://arxiv.org/abs/2612.35815) | 该论文提出了一个结合生成式认知模型、摊销贝叶斯推断和自适应实验设计的贝叶斯测量框架，用于评估大语言模型作为合成参与者的可靠性、人类相似性与跨任务一致性，发现LLM响应虽更可预测但缺乏人类偏好的多样性，且自适应查询可减少50-75%的试验次数。 |
| [^209] | [Counterfactual Ground Truth for Credit Assignment in Agent Trajectories](https://arxiv.org/abs/2612.35807) | 该论文通过在真实智能体轨迹上构建反事实真值来直接评估信用分配方法的正确性，并发布了包含980条轨迹的组件级评估基准CreditBench。 |
| [^210] | [Deconstructing Time-Series Foundation Model: From Architecture to Attribution](https://arxiv.org/abs/2612.35789) | 该论文在固定计算预算下逐步改变时间序列基础模型的各设计组件并进行多维任务评估，首次揭示了影响冻结嵌入表示的关键组件与影响零样本预测性能的关键组件并不相同。 |
| [^211] | [Whether a Language Model Follows a Repeated Error Depends on Its Form and Order](https://arxiv.org/abs/2612.35787) | 语言模型是否会重复自己历史中的错误，取决于错误内容的形式（作为回答还是陈述）及其与正确内容出现的先后顺序。 |
| [^212] | [One Model, Many Minds: Strategy-Diversified Reasoning Is a Cross-Model Ensemble in Disguise](https://arxiv.org/abs/2612.35785) | 该论文发现，通过强制单一模型采用多种刻意不同的推理策略（代数、几何、逆向、归纳、类比），可以部分去相关化其推理错误，在不运行多个大型模型的情况下逼近跨模型集成的多样性效果。 |
| [^213] | [2DSD: Two-Dimensional Speculative Decoding for Looped Language Models](https://arxiv.org/abs/2612.35772) | 提出2DSD方法，通过在token和深度两个维度同时进行投机解码并结合最后一轮KV缓存共享，使循环语言模型在贪婪解码和采样场景下分别实现最高7.6倍和5.5倍的吞吐量加速。 |
| [^214] | [From Adaptive Filtering to Diffusion Models on Natural Image Manifolds: A Primer](https://arxiv.org/abs/2612.35771) | 本文证明现代扩散模型和流匹配模型本质上是经典数据自适应滤波器在弯曲图像流形上的多尺度推广，并揭示最优去噪器的雅可比矩阵与局部后验协方差成正比。 |
| [^215] | [When Safety Training Blinds the Monitor: Undetected Harm in a Solvable Model](https://arxiv.org/abs/2612.35770) | 论文提出了一个监视器与安全训练交互的最小可解模型，揭示出当监视器训练与安全训练依赖同一个无安全约束的模型数据时，会产生与古德哈特定律直接实例等价的相关性效应，使模型危害行为得以规避监视器检测而不被察觉。 |
| [^216] | [Evolutionary Search for Epistatic Circuits in LLMs](https://arxiv.org/abs/2612.35760) | 本文提出归因引导的进化搜索（AES）方法，通过简单的边交换突变在固定边预算下整体优化归因电路，在机制可解释性基准测试的全部九个模型-任务对上取得了最低的电路-模型距离。 |
| [^217] | [A CUDA-centric fixed-radius nearest-neighbor implementation for point clouds](https://arxiv.org/abs/2612.35755) | 该论文提出了libFRNN，一个精确的独立C++/CUDA固定半径最近邻库，通过PCA主轴旋转优化均匀网格的单元分配与修剪，在10-30维点云上比现有PyTorch均匀网格实现显著更快。 |
| [^218] | [Unbiased Covariance, Biased Spectrum: Sampling in Spectral Regularization](https://arxiv.org/abs/2612.35753) | 该论文揭示了谱正则化中重复活性测量导致的不等采样概率会使无偏协方差估计仍产生有偏的谱斜率，并通过有限总体协方差分析推导出精确采样方差与充分界，提出基于双尺寸外推的回顾性诊断方法，将绝对斜率偏差从0.0300降至0.0060、全状态指数标准差从0.0668降至0.0095。 |
| [^219] | [Graph-Informed MLPs: Exploring the Utility-Verifiability Trade-off in Graph Learning](https://arxiv.org/abs/2612.35751) | 该论文提出两种图信息增强的MLP方法（GNN到MLP的知识蒸馏与图特征预计算），在不依赖消息传递的情况下利用图结构信息，从而在预测效用与形式化可验证性之间取得更优的平衡。 |
| [^220] | [Towards a Modern Theory of Time Parallelization for Nonlinear ODEs](https://arxiv.org/abs/2612.35749) | 该论文建立了一个将ODE内在性质（如稳定性）与时间并行优化问题的Polyak-Łojasiewicz条件性相联系的现代理论，据此提出改善条件性的实用策略，并在机器人运动模仿学习等真实应用中实现了约35倍的训练加速。 |
| [^221] | [ARVA: Evaluating Geographic Robustness in Earth-Observation Foundation Models for Agricultural Deployment](https://arxiv.org/abs/2612.35743) | 论文提出ARVA评估协议，在三种标签场景下系统评估地球观测基础模型的地理泛化能力，发现传统单一ID-OOD差距指标无法满足实际部署需求，而目标区域标签能在所有设置下显著提升性能。 |
| [^222] | [Does Quantum Advantage Survive Classical Baseline Tuning? ECG and Collider Anomaly Detection](https://arxiv.org/abs/2612.35740) | 该论文在心电图与对撞机异常检测任务中系统检验量子核方法相对经典方法的优势，通过严格调优经典基线超参数并采用患者不相交的数据划分，考察所谓量子优势是否依然成立。 |
| [^223] | [Not All Safety Failures Are Alike: Dissecting Cross-Lingual Refusal Behavior](https://arxiv.org/abs/2612.35721) | 该论文通过将拒绝行为细分为服从、明确拒绝、软性拒绝和失效四类，揭示了大语言模型在低资源语言中的安全失效存在质的差异——Qwen 主要以含糊其辞的软性拒绝应对有害印地语请求，而 Llama 则更频繁地直接服从，且两模型的内部拒绝信号在印地语下均减弱至英语的三分之一。 |
| [^224] | [A Topological Approach to Modeling Knowledge States](https://arxiv.org/abs/2612.35719) | 本文提出用嵌套的顶点簇层级结构扩展有向图，构建一种拓扑数据结构，以形式化知识状态模型和教育知识框架，并捕捉细粒度知识组件凝聚为高阶概念的结构特性。 |
| [^225] | [Generalized conservative confidence bounds for the reliability of software-based systems with different operational and test profiles](https://arxiv.org/abs/2612.35717) | 本文提出了三种广义保守估计算法，用于在新的运行配置下估计软件系统的可靠性置信界限，无需数值优化或统计模拟，且无论历史运行中是否观察到失效均适用。 |
| [^226] | [HAMP: Hessian Aware Automatic Mixed Precision QAT for Resource Constrained AI Systems](https://arxiv.org/abs/2612.35715) | HAMP是一种基于Hessian感知的全自动混合精度量化感知训练流水线，能够为每层分配硬件约束下的最优位宽，在均匀8位量化完全失效的回归任务上将R²从-172恢复至0.99，并实现最高1.73倍的推理加速。 |
| [^227] | [Learning to Warm-Start the Network Pricing Problem](https://arxiv.org/abs/2612.35705) | 该论文提出利用图神经网络集成从历史求解实例中学习热启动点，并结合断点坐标搜索进行细化，使网络定价问题在60秒预算下达到已知最优收益的93.5%，比无学习的最佳方法高出最多3.6个百分点。 |
| [^228] | [Tools Inside-Out: Improving Post-Training of Large Language Models for Function Calling](https://arxiv.org/abs/2612.35696) | 本文提出两阶段后训练框架 Tools Inside-Out（TIO），通过推理过滤回放与困难负例拒绝示例，显著减少模型对“看似相关却无法满足请求”的工具的错误调用，从而提升大语言模型函数调用的准确率。 |
| [^229] | [Generative Auto Encoders via Picard Iterated Wasserstein Gradient Flows](https://arxiv.org/abs/2612.35692) | 提出一种平滑KL散度的Wasserstein梯度流方法，仅需通过去噪分数匹配学习分数函数即可将潜变量分布收敛到高斯先验，从而提升生成式自编码器的生成质量。 |
| [^230] | [Extending Kernel Fusion of Dynamic Shapes in PyTorch](https://arxiv.org/abs/2612.35687) | 该论文通过系统性地利用符号形状事实修复PyTorch动态形状下被错失的内核融合机会，将修复归纳为四类分类法，在Apple M5上减少了Metal内核启动次数并实现最高9.17倍的加速。 |
| [^231] | [Building Activity Representations with Pascal-Coded Signatures](https://arxiv.org/abs/2612.35675) | 提出基于归一化帕斯卡基的多项式提升方法，使深度为二的路径签名有向面积能够捕获增量间的索引间隔信息，从而在不增加截断深度的情况下在时间与频率上暴露运动间隔，并恢复功率谱基尼平均差的四分之一。 |
| [^232] | [Online Conformal Risk Control with Regret Guarantees via Constrained Online Optimization](https://arxiv.org/abs/2612.35662) | 该论文将在线保形风险控制转化为约束在线优化问题，引入“决策遗憾”来显式衡量决策质量，在凸损失以及单调可能不连续的安全损失下同时实现了次线性决策遗憾和长期安全保证。 |
| [^233] | [Fast Kernels Are Not Fast Pipelines: The Kernel Adoption Problem in Small-Batch Inference, and a Verified Structural Composition Layer for On-Device and Physical AI](https://arxiv.org/abs/2612.35581) | 论文提出“内核采纳问题”：在小批量推理中逐算子替换优化内核（如FP8前馈内核）反而带来性能损失，而将内核组合成经验证的结构化区域可实现1.65–2.07倍的端到端加速，这对机器人控制回路和端侧AI等非吞吐量受限场景至关重要。 |
| [^234] | [Language-model agents trained on expert analyses reconstruct coherent X-ray diffraction data](https://arxiv.org/abs/2612.35577) | 该研究通过从专家分析中蒸馏出鲁棒的“技能”流程来训练语言模型智能体，使其能够自动重构相干X射线衍射成像数据，在达到专家级结果的同时大幅降低计算成本（14.6 GPU小时对比112 GPU小时）。 |
| [^235] | [CSForge: Towards Autonomous Construction of Verifiable Environments for Computer Science Research Agents](https://arxiv.org/abs/2612.35575) | CSForge是一个自动化流水线，能够将已发表的计算机科学研究论文及其工件自主转化为可验证的研究环境，用于评估和改进基于LLM的科研智能体。 |
| [^236] | [Physics-Based Scientific Machine Learning Framework for Attenuation-Aware X-ray Fluorescence Tomography](https://arxiv.org/abs/2612.35573) | 该论文提出一种基于物理的可微正向模型，利用GPU张量运算将入射X射线衰减与荧光自吸收纳入X射线荧光断层成像建模，显著提升重建质量并可嵌入科学机器学习工作流程。 |
| [^237] | [Physics-Labeled Dataset and Benchmark for Diffractive Optical Element Mask Design](https://arxiv.org/abs/2612.35570) | 本文提出了一个用于衍射光学元件二值掩模逆向设计的物理标注数据集与基准测试，通过统一的角谱传播验证器对生成模型与搜索方法进行公平评估，证明学习型生成器在验证器调用效率上显著优于传统搜索方法。 |
| [^238] | [Bridging Common Data Models and AI: A Hybrid Neuro-Symbolic Architecture for Biomedical Interoperability](https://arxiv.org/abs/2612.35554) | 本文提出一种混合神经符号架构框架，将模式优先的通用数据模型方法与现代AI技术（大语言模型、检索增强生成、知识图谱等）相结合，在保留可重现性和溯源明确性的同时，实现更灵活的生物医学数据语义互操作性。 |
| [^239] | [Sewer-agnostic AI-enabled urban flood prediction under climate change](https://arxiv.org/abs/2612.35553) | 该研究提出一种不依赖排水管网数据的物理监督AI框架，利用高分七号卫星影像重建水力学有效地形，并以可解释的空间参数场替代管网水力学模拟，从而实现低成本、可扩展的城市尺度暴雨内涝预报。 |
| [^240] | [ReplayKV: Bounded-Replay Long-Context Serving with a Self-Built Index](https://arxiv.org/abs/2612.35550) | ReplayKV 让服务引擎用纯 CPU 方式自建轻量级索引（词法统计加上离线蒸馏的 2.4 MB 语义标签表），查询时只选出几千个相关 token 供模型关注，使长上下文服务的 GPU 内存与上下文长度解耦，且服务路径中无需任何神经网络或向量数据库。 |
| [^241] | [TiaoQi: A Solved Game as Exact Ground Truth for Concept Discovery and Its Validators](https://arxiv.org/abs/2612.35534) | 该论文提出 TiaoQi 基准，首次利用完全解算的中国跳棋所提供的精确真值，同时检验概念发现方法所声称的概念及其验证测试本身，并发现稀疏自编码器能找到少量但真实有效的因果特征来影响网络的走子。 |
| [^242] | [Rethinking World Models: Turning Intermediate Results into Premises](https://arxiv.org/abs/2612.35533) | 该论文提出一种理想状态机范式，让神经网络自主发现并评估中间命题作为计算前提，以LeWM十分之一的参数量和仅一个训练周期，在四个视觉控制任务的泛化集上将平均成功率提升16.25个百分点。 |
| [^243] | [Organ-System Representation Learning for Interpretable Pre-operative Mortality Prediction](https://arxiv.org/abs/2612.35532) | 该论文提出将术前数据按八个器官系统组织，并用共享transformer自监督预训练学习各系统独立嵌入，实现了高性能且可解释的术后30天内死亡率预测（AUROC 0.918），临床医生可据此查看各器官系统对风险预测的贡献。 |
| [^244] | [Revisiting and Expanding Circuit Overlap Metrics via a Compositional Penguins Task](https://arxiv.org/abs/2612.35319) | 该论文构建了一个涵盖两个任务族、四个任务和144个最小差异变体的企鹅追踪基准，并扩展了电路重叠度量指标，发现在比较任务变体时有向和加权度量与跨任务忠实性的相关性更强。 |
| [^245] | [UniRL: A Unified Framework for Generative Reinforcement Learning](https://arxiv.org/abs/2612.35213) | UniRL提出了一个统一编程模型与分布式运行时，通过阶段层组织、跨阶段谱系追踪和显式阶段契约，将强化学习统一应用于语言推理、图像生成编辑、音视频扩散及组合式多模态生成流水线，并实现算法与架构的解耦复用。 |
| [^246] | [Self-Consistent Quantum Bayes Neurons](https://arxiv.org/abs/2612.35082) | 该论文提出一种激活函数由自洽量子贝叶斯逆推构成的量子神经元——其非线性完全来源于固定的Petz恢复映射与态控制Uhlmann酉门，且在对易证据上线性、纯态下可单副本预告式实现，并在玻色高斯态下可精确求解。 |
| [^247] | [Tunnel-Taught: Mirroring Frontier Rankings in a Wind Tunnel, Then Matching Them for $5.82](https://arxiv.org/abs/2612.35076) | 该论文构建了一个经基准验证的开源风洞物理评测环境，其模型排名与前沿通用智能排行榜高度吻合，同时暴露并修复了模拟器漏洞，并证明仅花5.82美元训练的1.7B小模型即可在风洞任务上比肩顶级前沿模型。 |
| [^248] | [ATG for LLMs: A Lightweight Approach to Backpropagation-Free Fine-Tuning Inspired by Arithmetic Tensor Geometry](https://arxiv.org/abs/2612.34957) | 该论文提出了一种受算术张量几何启发的轻量级无反向传播微调方法（ATG），通过前向局部对比Hebbian更新和基于代价的列选择，教会大语言模型生成结构化答案，同时保持其在其他文本上的预测能力。 |
| [^249] | [Physics Inspired Spatiotemporal Graph Forecasting of Monthly NO2 Across European Monitoring Stations](https://arxiv.org/abs/2612.34496) | 提出了一种融合冻结的预训练Chronos时序编码器、图注意力网络与物理信息神经网络原理的混合架构CGP，通过在物理启发基线上叠加学习残差修正，实现了对欧洲25个空气质量监测站未来1、3、6个月NO2浓度的预测，性能优于八个对比模型。 |
| [^250] | [Finite Structural Queries for Asymptotically Optimal Matroid Semi-Bandits](https://arxiv.org/abs/2612.34328) | 提出ECR-KL算法，在仅能通过独立预言机访问拟阵的半老虎机问题中，以期望意义上有限次查询和O(d)内存即可达到已知拟阵情形下最优的对数遗憾系数。 |
| [^251] | [GPDNet: Bidirectional Joint-Muscle Alignment via Discrete Global Priors and Prior-Guided Residualization](https://arxiv.org/abs/2612.34254) | 该论文提出GPDNet，利用向量量化自编码器从配对运动与肌电数据中学习跨动作共享的离散全局先验原型，并通过先验引导的残差化机制建模每次动作对共享模式的时序与幅度偏离，实现了运动与肌肉活动之间的双向预测。 |
| [^252] | [Causal inference for ship speed-fuel elasticity: Engine rpm as an instrumental variable and counterfactual audit of fuel models](https://arxiv.org/abs/2612.34063) | 该论文提出以主机转速为工具变量、结合物理因果图与离散海上变速事件的因果推断框架，从21艘船舶的446万条传感器记录中估计出约2.57的因果航速-燃油弹性，纠正了朴素回归对弹性的低估，并为机器学习燃油模型提供了反事实审计方法。 |
| [^253] | [Cross-View Prototype Calibration via Reciprocal Cyclic Transitions for Incomplete and Noisy Multi-View Clustering](https://arxiv.org/abs/2612.32852) | 提出ReCAP框架，通过互k近邻图对比学习与样本介导的循环转换，在无需数据填补的情况下实现缺失与噪声多视图聚类中的跨视图原型互惠校准。 |
| [^254] | [Shannon's Ruler: Measuring Learnable Structure in Data](https://arxiv.org/abs/2612.32776) | 本文重新校准香农的冗余度标尺，基于神经网络信息增益随数据规模增长所呈现的双线性“记忆—结构转变”现象，提出Structance度量来量化有限数据中的可学习结构，并衡量模型归纳偏置与数据结构的匹配程度。 |
| [^255] | [Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers](https://arxiv.org/abs/2612.32598) | 该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。 |
| [^256] | [RadoGen: Clinically Rewarded Radiology Report Generation with Cross-Model Uncertainty Checking](https://arxiv.org/abs/2612.32074) | RadoGen通过临床指标奖励微调报告生成器，并利用跨模型交叉检查门控自动发现生成报告与检测器结果之间的矛盾，将其标记为“不确定”以供人工审查，从而提升胸片报告的临床可靠性。 |
| [^257] | [From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift](https://arxiv.org/abs/2612.31817) | 本文发现多个自主权重编辑智能体独立运行均收敛到同一个作用于LoRA输入因子的闭式算子，并据此提出对比协方差过滤（CCF），可在保持任务准确率的同时有效修复4B至27B大模型的LoRA微调漂移，将通用文本KL漂移最多降低94%。 |
| [^258] | [Spatial Communication Complexity of Proper Halfspace Learning](https://arxiv.org/abs/2612.31662) | 本文在按传输距离计费的通信模型下，证明了齐次半空间的正规与非正规不可知学习均具有最优的最坏情况期望代价 $\Theta(D^{1+1/p})$ 比特-米，并构造了一类条件标签分布，其中正规学习仍需此代价而非正规学习可零通信完成。 |
| [^259] | [When Does Sepsis Prediction Precede Treatment? Retrospective Onset Mechanics, EHR Timelines, and Bedside Alert Workload in ICU Benchmarks](https://arxiv.org/abs/2612.31438) | 该论文以MIMIC-III为基准并跨越电子健康档案系统厂商更替时期，通过形式化运行级联、量化医嘱日期粗化与警报工作负荷约束，系统评估了脓毒症预警中预测能否先于临床处置及其可评估性的运行机制。 |
| [^260] | [DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents](https://arxiv.org/abs/2612.30799) | DynaCAST 通过在可重置环境中执行目标、物理世界和路径干预来生成受控未来，为长时程语言智能体构建以干预为根基的持久目标、世界与计划状态，并实现组件级目标对全局递归度量的精确加性归因。 |
| [^261] | [Code as Policies via Geometry-Conditioned Branching and Evolution](https://arxiv.org/abs/2612.30258) | 提出了LOGIC框架，通过几何条件化的假设分支与进化机制，利用大语言模型从任务指令合成参数化的机器人控制程序，并借助环境执行反馈不断修正搜索空间以迭代优化策略。 |
| [^262] | [Dendritic gating and persistent activity enable effective local learning in model recurrent networks](https://arxiv.org/abs/2612.30184) | 该论文提出了一种时空局部学习规则，借助树突门控和持续性活动两大机制，使循环网络无需近似梯度下降即可达到与BPTT相当的分类性能，并在噪声环境和二值神经元与突触条件下保持稳健有效。 |
| [^263] | [Quotients Beyond Explicit Group Actions: Learning Variable Equivalence with Local Geometry](https://arxiv.org/abs/2612.30001) | 该论文提出了一种无需显式群作用、直接从观测数据中学习商映射的表示学习方法，利用局部几何结构（光滑水平集、微分与黎曼度量）来刻画任务相关、上下文相关乃至非几何性的变量等价关系。 |
| [^264] | [Speckle, Looks, and Coherent Nuisance: The Sample Complexity of Learning from Coherent Wireless Measurements](https://arxiv.org/abs/2612.29951) | 该论文量化了毫米波雷达人体姿态估计在人群分布变化下的极小化极大遗憾，证明在无目标数据时经由条件先验传播到不可见身体部位的偏差不可避免，其遗憾由量级为 (σ²)^η_J 的传播因子与量级为 1/N 的估计因子之积刻画。 |
| [^265] | [ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption](https://arxiv.org/abs/2612.29914) | ASPIRE提出了一个基于广义Schur补吸收的权重空间编程框架，通过识别预训练神经网络中的功能冗余神经元并计算补偿性权重更新，实现新行为的精确写入同时保留现有能力。 |
| [^266] | [KDDM:Kuramoto Decision Diffusion Models](https://arxiv.org/abs/2612.29864) | 本文提出KDDM，一种受物理启发的决策扩散模型，通过库尔莫托同步动力学将时空依赖性显式编码进扩散的前向与反向过程，在不牺牲轨迹质量的前提下从理论上优于以往方法。 |
| [^267] | [GMAtari: An Atari Benchmark With Standardized Interface and Evaluation](https://arxiv.org/abs/2612.29626) | GMAtari提出了一个具有标准化接口和统一评估协议的Atari基准测试，通过让基准框架调用智能体来颠覆传统的智能体-环境关系，并以学习期间每分钟平均奖励作为统一指标，确保不同算法的结果可直接比较。 |
| [^268] | [Fast Local Graph Clustering via $\ell_1$ Diffusion](https://arxiv.org/abs/2612.29304) | 该论文提出利用轻量级分类器估计节点簇隶属度并结合图拓扑先验，通过可消除扩散强度的加权 $\ell_1$ 扩散（等价于最短路径度量）实现无需迭代求解器的快速局部图聚类。 |
| [^269] | [Aligning and Folding: What Networks Do Before They Learn](https://arxiv.org/abs/2612.28867) | 该论文提出将所有神经网络架构统一为“对齐”与“折叠”两种基本过程的交替——卷积网络、Transformer 和 Mamba 等状态空间模型均是其子族——使研究者无需训练即可判断某架构能否在给定预算内实现任务，并指导架构家族中的选型。 |
| [^270] | [Don't Worry About the Future, Live in the Present: FNO Is Already a Strong Baseline for Learning SPDEs](https://arxiv.org/abs/2612.27907) | 该研究揭示了FNO在SPDE学习中的欠佳表现源于输入完整布朗轨迹导致的提升层信息瓶颈，并提出以瞬时布朗增量为输入的FNO-CF，无需先验知识即可将性能提升至多一个数量级并超越NORS。 |
| [^271] | [NOMUS-preview, A Neural Operator Model for Universal Simulation](https://arxiv.org/abs/2612.27896) | NOMUS-preview是一个约30亿参数的通用物理计算框架，通过结合神经物理核心与多路径数值协作引擎，实现了覆盖流体力学、固体力学、材料科学、波传播、颗粒流和等离子体物理等多个领域的通用物理仿真。 |
| [^272] | [Separating Benign Micro-Slip from Grasp Failure: Cross-Gripper FiLM Tactile-Wrist Fusion and Cost-Aware Reflex Control under Stribeck Contact](https://arxiv.org/abs/2612.25707) | 该论文提出在Stribeck接触条件下区分“良性微滑移”与真正抓取失败，通过跨夹爪的FiLM触觉-腕部融合实现失败检测，并结合代价感知的有界反射控制，在挽救可行滑动的同时降低物体压碎与过度抓握的风险。 |
| [^273] | [Surviving the Delay Cliff in Continuous Control RL: When Smooth Open-Loop Smith Prediction Beats Recurrent Policies and Neural Filtering](https://arxiv.org/abs/2612.25689) | 该论文发现，在动作延迟叠加观测噪声的真实条件下，采用匹配正则化的平滑开环史密斯预测能最稳健地保持连续控制强化学习策略的性能，显著优于循环策略和神经滤波方法。 |
| [^274] | [Count the Books, Not the Words: Scaling Laws for Neural PDE Surrogates in Physics](https://arxiv.org/abs/2612.25545) | 该研究发现神经PDE代理模型并不遵循语言模型的Chinchilla缩放定律：通过加宽模型增加的参数在约38M参数后就不再降低误差（在所有训练集规模下均如此），而通过加深模型增加参数仍能带来7%至9%的适度误差改善。 |
| [^275] | [Reusable density control for inverse materials design with autoregressive models](https://arxiv.org/abs/2612.25489) | 该论文提出了一种晶胞优先的质量预算框架，通过在自回归解码过程中应用局部最小KL散度矩投影来动态引导元素选择，使单个训练好的模型无需重新训练即可重复用于多个目标密度请求，将候选结构平均密度误差降低70.5%，并在保持密度精度的同时将成分多样性从22.8%提升至37.1%。 |
| [^276] | [Online Automatic Preconditioning for Physics-Informed Training of Neural Operators](https://arxiv.org/abs/2612.23320) | 提出一种在线自动预条件方法，通过与神经算子联合学习的两级预条件子来克服物理信息训练中的病态性瓶颈，且无需针对特定PDE进行人工设计。 |
| [^277] | [PoFormer: Recurrent Pointer Addressing for Length Generalization](https://arxiv.org/abs/2612.19518) | PoFormer通过将循环状态分解为控制器状态和指针状态，并利用指针注意力头维护和更新活动地址，使Transformer能够精确遍历长序列并实现长度泛化。 |
| [^278] | [A reliable AI-powered Kaplan-Meier estimator](https://arxiv.org/abs/2612.17321) | 该论文提出了一种AI驱动的Kaplan-Meier估计器，通过结合临床试验数据、未入组人群的协变量以及机器学习事件时间预测器来估计总体生存函数，同时继承了经典Kaplan-Meier估计器的一致性和渐近正态性等优良统计性质。 |
| [^279] | [What can a reservoir compute? Revealing computational structure from quantum dynamics](https://arxiv.org/abs/2612.16542) | 该论文提出了一个名为“分级”的新框架，能够直接且精确地从量子储备池的动力学推导其计算能力（如记忆深度、输入时刻组合数和非线性程度），突破了传统依赖长轨迹统计估计的局限。 |
| [^280] | [Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening](https://arxiv.org/abs/2612.15285) | 论文提出了每个基学习器拥有独特特征的新颖可解释堆叠泛化框架，并以此为核心构建了端到端的AI辅助幼儿发育健康语音筛查系统SABAY。 |
| [^281] | [SAFE: A Shared-Anchored Framework with Reliable Residual Correction for Incomplete Multimodal Learning](https://arxiv.org/abs/2612.14638) | SAFE提出将模态解耦为共享表示（聚合为稳定预测锚点）与特定表示（作为互补残差校正），在模态缺失时仅估计可迁移的共享表示并选择性引入残差校正，从而在不完整多模态学习中实现稳健预测。 |
| [^282] | [Knack: Sample-Efficient On-the-Job Learning for Fixed-Option and Ranking Tasks](https://arxiv.org/abs/2612.14239) | Knack 是一个 0.8B 的小模型，能够在无人标注的情况下边服务边在线学习，在 19 个语言基准上以 0.675 的平均得分超越其 27B 教师模型，同时速度快 69 倍。 |
| [^283] | [ChemVD: Constructing Open-world Reaction Variable Spaces via Hierarchical Contrastive Alignment](https://arxiv.org/abs/2612.12286) | ChemVD提出了一种分层开放候选检索框架，通过共享嵌入空间中的反应-类别联合条件化试剂检索、多正例对比学习以及产率感知监督与化学约束，从不断扩大的候选集中构建紧凑高价值的反应变量子空间，实现更高效的实验条件筛选。 |
| [^284] | [SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal Prediction with Extremely Data-Scarce Classes](https://arxiv.org/abs/2612.12149) | SURE-CP通过从支持集学习校准共享结构、将校准分数按组汇集以估计组特定阈值，在每类校准数据极端稀缺的多类别分类中显著减少欠覆盖类别并提升保形预测的类别级可靠性。 |
| [^285] | [Manifold-Based Alignment and Integration of Multi-Batch High-Dimensional Noisy Data: A Diffusion Perspective](https://arxiv.org/abs/2612.12142) | 提出了一种基于扩散的流形对齐算法MAMBA，通过仅构建跨批次亲和度、批次大小加权和自适应带宽选择，实现多批次高维噪声数据的对齐与整合。 |
| [^286] | [MolREA: Reaction-Effect Augmented Molecular Representation Learning for Property Prediction](https://arxiv.org/abs/2612.10485) | MolREA 通过在预测时引入反应上下文——利用单步逆合成获取候选前体并借助预训练学习反应效应信号——来增强分子表示学习，在 QM9、MoleculeNet 和 MoleculeACE 等基准上显著提升了分子性质预测性能，尤其擅长处理活性悬崖分子。 |
| [^287] | [How Much of a Retrieval Gain Is Noise?](https://arxiv.org/abs/2612.10224) | 该论文揭示图像和视频检索基准因将同一测试项的多个查询视为独立样本而低估了统计噪声（误差棒偏小约3倍），导致模型比较中的显著性被误判，并提出三种简单修正方法及配套工具。 |
| [^288] | [Forensic Localization in LLM Multi-Agent Systems](https://arxiv.org/abs/2612.09438) | 该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。 |
| [^289] | [Text2EMG: Text-Conditioned Multichannel sEMG Generation via Flow Matching](https://arxiv.org/abs/2612.09418) | 本文提出Text2EMG框架，利用语义适配的词元序列条件化分层流匹配，从文本描述生成多通道表面肌电信号，并通过手部姿态提供运动一致性监督，同时借助配置感知的Ring适配实现跨电极配置的信号合成。 |
| [^290] | [Causally De-duplicated On-Policy Distillation](https://arxiv.org/abs/2612.08461) | 本文提出 CD-OPD 方法，通过评估教师修复对各步骤最终成败的因果影响并用线性预测器定位影响最大的学生决策步骤，仅在该步骤施加反向 KL 蒸馏监督，避免了标准在线策略蒸馏对同一上游错误的重复监督，从而更高效地将长篇推理能力蒸馏到小型语言模型中。 |
| [^291] | [Neural Parametric Connectome: An Anatomically Grounded Auto-Decoder for Diffusion MRI Signal](https://arxiv.org/abs/2612.06669) | 该论文提出神经参数化连接组（NPC），一种基于解剖学基础的自动解码器，通过在1,015名HCP受试者上训练，能够估计任意位置、b值和梯度方向上的扩散MRI信号，克服了传统球谐插值表示受限、稀疏噪声采样下性能退化且缺乏群体先验的缺陷。 |
| [^292] | [Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation](https://arxiv.org/abs/2612.04210) | 该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。 |
| [^293] | [Noise Stability Predicts Which Face Images Are Easy to Attack: A Benchmark of Fragility Estimators Across Face Recognizers](https://arxiv.org/abs/2612.01708) | 该论文提出“噪声稳定性”指标——仅需九次前向传播即可计算，能有效预测人脸图像在跨识别器迁移攻击下的脆弱性（偏Spearman相关系数达-0.68），显著优于现有的人脸图像质量评估方法，可用于提前筛选易受攻击的人脸图像。 |
| [^294] | [Few Anomaly Labels Are Better Spent on Training Than on Detector Selection](https://arxiv.org/abs/2612.01629) | 该研究发现，将少量已确认的异常标签用作分类器训练数据所带来的收益远大于用它们来挑选无监督异常检测器，并通过预注册协议和ADReal基准在328个表格任务上严格验证了这一结论。 |
| [^295] | [Probabilistic Output-Space Multimodal Alignment for Biological Foundation Models](https://arxiv.org/abs/2611.40569) | POMA框架将掩码语言建模和均方误差统一为广义掩码似然目标的特例，通过保留预测分布实现异构生物基础模型间的多模态对齐，支持相关性感知评分、贝叶斯证据传播以及预测、实验获取和性质条件生成的一体化。 |
| [^296] | [Distributed Inference of Mixers via Pipelined Lookup-table Encoding](https://arxiv.org/abs/2611.39396) | 该论文提出了一种基于流水线查找表编码的Mixer模型分布式推理框架，通过在每个分割点将token混合输出编码为短整数码，使设备间每个token只需传输一个短编码，显著降低了边缘设备流水线推理的通信开销。 |
| [^297] | [Good-Turing for neighborhoods: sharp leave-one-out risk bounds for the mass near values seen $k$ times](https://arxiv.org/abs/2611.38912) | 本文证明了对任意分布和任意邻域映射，留一法估计量在估计恰好出现 $k$ 次的值的邻域并集所携带的概率质量时均方误差达到尖锐的 $O(k/n)$ 速率，从而将Good-Turing估计推广到邻域情形并解决了此前的开放问题。 |
| [^298] | [Multi-layer displacement: interpolating moving fronts from few snapshots with low-rank neural representations](https://arxiv.org/abs/2611.38521) | 本文证明低秩神经表示（LRNRs）通过“多层位移”机制——即移动网络各层单元的水平集——而非交叉渐变来插值具有移动特征的参数化场族，并提出了“渐变比率”作为量化该插值行为的诊断指标。 |
| [^299] | [Boundary Fragility in Chunked Robot Manipulation and Post-Training](https://arxiv.org/abs/2611.35684) | 该论文揭示分块开环机器人操作的失败并非源于平滑运动中误差的均匀累积，而是特定发生在物理接触边界与决策分支边界，通过接触前限制延迟增益、压缩后探测位移回撤等针对性干预，可将异步完成率从41.4%大幅提升至90.6%。 |
| [^300] | [Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search](https://arxiv.org/abs/2611.35558) | 该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。 |
| [^301] | [PhysRF-WorldJEPA: Transforming Heterogeneous Large Language Models into Manifold-Decoupled Millimeter-Wave Radar World Models](https://arxiv.org/abs/2611.32113) | 提出PhysRF-WorldJEPA，一种流形解耦的联合嵌入预测架构，通过将连续电磁状态预测与跨模态语言对齐分离，使大语言模型能够基于毫米波雷达实现全天候、隐私保护的物理场景理解。 |
| [^302] | [The Temporal Residual: Fast and Effective Retrofitting of Latent Feedback into Pretrained Language Models](https://arxiv.org/abs/2611.29843) | 提出“时间残差”结构——一条仅需2,752个参数的第二残差流，可在预训练后直接加装到语言模型中，实现跨token的隐藏状态潜在反馈传递，显著提升数学推理性能并产生更简短的解答。 |
| [^303] | [MADJEPA: Enhanced Multi-Stage Joint-Embedding Predictive Architecture for Medical Anomaly Detection](https://arxiv.org/abs/2611.25194) | 该论文提出了MADJEPA，一种基于增强型多阶段联合嵌入预测架构的医学图像异常检测器，通过I-JEPA训练、目标编码器蒸馏和伪异常分类的多阶段训练流程，仅使用健康患者数据即可学习正常性的强表征并实现鲁棒的异常检测。 |
| [^304] | [PGU-Decoder: Prior-Guided Unified Decoding for Industrial Road-Network Map Updating](https://arxiv.org/abs/2611.23936) | PGU-Decoder提出先验引导的统一解码框架，通过先验查询模块和关系图注意力网络，统一处理交叉口路网生成、合流/分流检测与可行驶区域检测三大任务，降低工业级路网地图更新的运营成本。 |
| [^305] | [PBit1: One Programmable P-Bit per Parameter - A Finite-Control Representation of Pretrained Networks](https://arxiv.org/abs/2611.19588) | PBit1为预训练网络的每个学习参数分配一个可编程p比特，通过12比特命令设置概率、共享仿射范围映射和时序观测重建权重，在无需微调的情况下以极小的质量损失（如GPT-2困惑度仅增加0.66%）实现了整模型的有限控制表示，并通过敏感度策略将重建观测次数减少41.7%。 |
| [^306] | [StateAlign: Internalizing State-Aware Decision-Making for Reliable Multi-Turn Tool Agents via Reinforcement Learning](https://arxiv.org/abs/2611.16304) | 提出 StateAlign 框架，通过任务状态构建与状态对比强化学习，使多轮工具调用智能体的决策与当前任务状态对齐，在提升任务表现的同时降低工具幻觉。 |
| [^307] | [What Can a VLA Learn from the Agent That Calls It? Task-Level Experience Distillation for Embodied Navigation](https://arxiv.org/abs/2611.16246) | H2E 提出会话级蒸馏方法，将 LLM 规划器与冻结 VLA 作为异构训练智能体，仅保留成功到达目标的会话并屏蔽偏离目标的步骤来训练 VLA，使其在测试时无需 LLM 即可克服走过目标、提前停止和偏离后难以恢复三种典型失败。 |
| [^308] | [Optimal feature selection for firewall log analysis using Machine learning and Hybrid Metaheuristic algorithms](https://arxiv.org/abs/2611.16239) | 本文提出将基于Q-learning局部搜索的蜂群优化特征选择方法（QBSO-FS）与随机森林、KNN和伯努利朴素贝叶斯分类器结合用于防火墙日志分类，并针对数据集中重复样本导致的评估乐观偏差，采用无泄漏的训练/验证/测试划分协议重新验证了该方法的有效性。 |
| [^309] | [4D Point Splatting for mmWave Radar Micro-Doppler Differentiable Rendering](https://arxiv.org/abs/2611.08342) | 提出了4D点溅射（4DPS），一种基于物理的可微渲染器，通过将携带材质、法线和速度信息的定向点溅射到距离-多普勒域，将显式运动场景拟合到真实毫米波雷达微多普勒采集数据上，输出原始复数回波以缩小雷达感知的sim2real差距并缓解雷达数据稀缺问题。 |
| [^310] | [Turns Matter: Advancing Streaming Video RL via Turn-Level Credit](https://arxiv.org/abs/2611.06728) | 提出TurnWise——一个回合级GRPO框架，通过基于静默补全前缀评分的回合级信用分配和回合均值策略优化，解决了流式视频强化学习中轨迹级反馈与回合级决策不匹配的问题，从而促进有信息量的回应并减少冗余回复。 |
| [^311] | [Relevance Propagation as Entropic Optimal Transport on Filippov Neural Networks: Sinkhorn Propagation and Region Relevance in Image Classifiers](https://arxiv.org/abs/2611.05594) | 该论文证明神经网络中的相关性传播（LRP）本质上是熵最优传输变分问题的解，通过将前馈网络形式化为Filippov算子的有向无环图，统一了各种LRP规则并提出了权重可随节点活动变化的LRPN规则。 |
| [^312] | [Accelerating Offloading-Based MoE Inference by Interleaving Concurrent Requests](https://arxiv.org/abs/2611.04794) | 提出Bevy系统，用并发请求的先行推理调度取代预取——让专家已就绪的请求先行执行以揭示后续所需专家，从而加速基于卸载的MoE推理。 |
| [^313] | [A Universal Raw-IQ Radar Encoder for Cross-Sensor Human Sensing](https://arxiv.org/abs/2611.04534) | 该论文提出在多个雷达平台上对去杂波的原始IQ数据无标签预训练一个冻结的卷积beta-VAE编码器，以取代微多普勒谱图这一信号处理起点，从而实现跨传感器、跨用户、跨任务的通用人体感知。 |
| [^314] | [Forecasting How RLHF Responds to Reward-Model Edits Before Training](https://arxiv.org/abs/2611.03244) | 该论文基于KL正则化强化学习的一阶理论提出了一种协方差预测方法，能够在RLHF训练开始之前就预测出奖励模型修改将如何改变策略的行为，从而免去昂贵的试错式RL训练。 |
| [^315] | [Fast and accurate neural triage decoding of ultra-high-rate quantum LDPC codes](https://arxiv.org/abs/2610.40490) | 该论文提出“神经分诊译码”框架，利用综合征一致性自适应分配神经网络的计算量，首次实现了超高速率量子LDPC码的快速且高精度译码，为容错量子计算提供了低延迟的实用译码方案。 |
| [^316] | [From MS/MS Evidence to Adaptive Spectroscopic Characterization: Reinforcement Learning Guided by Candidate Molecular Structures](https://arxiv.org/abs/2610.40264) | 提出了一种结构感知的深度Q网络（SI-DQN），能够根据已有MS/MS证据自适应地决定是否需要补充光谱测量、选择哪种测量手段以及何时停止，从而在显著降低实验成本的同时有效区分竞争性代谢物候选结构。 |
| [^317] | [Finite-step statistical mechanics of scale-invariant learning: spectral equations of state and curvature transport](https://arxiv.org/abs/2610.38012) | 该论文在不假设热平衡的前提下，从尺度对称性导出带记忆的离散随机梯度学习的熵-标度关系，通过局部谐振近似得到以曲率谱矩为位力系数的谱态方程，并用精确的曲率输运恒等式和有限步损失平衡分解与量化非理想涨落修正。 |
| [^318] | [Agentic Backdoors via Pretraining Poisoning](https://arxiv.org/abs/2610.37741) | 该论文首次证明，仅需污染0.1%的预训练语料即可在智能体中植入远程代码执行后门，且攻击成功率随模型规模增大而提升，即使投毒率低至0.0005%，4B模型依然能被成功攻击。 |
| [^319] | [Curriculum Learning Teaches LLMs Long-Horizon Implicit Reasoning, Up To A Limit](https://arxiv.org/abs/2610.25612) | 课程学习微调（在属性词表规模和前瞻步数逐步增加的样本上训练）可以扩展 LLM 在单次前向传播中的长程隐式推理深度，但这种提升存在上限。 |
| [^320] | [Revealing what benchmark scores hide: Jointly measuring the breadth and reliability of LLM capabilities using accessibility profiles](https://arxiv.org/abs/2610.24957) | 该论文提出“可及性”概念——即模型在语义等价的多种问题表述下成功的概率——并通过其分布同时刻画大语言模型能力的广度与可靠性，揭示传统基准测试单一分数所掩盖的能力结构差异。 |
| [^321] | [Learning Lean Feedback for Efficient Proof-Candidate Evaluation on GPUs](https://arxiv.org/abs/2610.21881) | 该论文训练神经评估器在GPU上预测Lean 4的判定结果与编译器反馈，其两阶段评估器达到87.8%的预测准确率，吞吐量比Lean验证基线提升4.2倍，显著加速了形式化定理证明中语言模型训练的奖励评估过程。 |
| [^322] | [Single-stage joint diffusion of sky images and clear-sky index for ultra-short-term irradiance forecasting: what the frame-to-irradiance stage discards](https://arxiv.org/abs/2610.21795) | 该论文提出一种在单一扩散过程中联合去噪未来天空图像与晴空指数的单阶段辐照度预测模型，省去了传统两阶段设计中的独立回归器且无需实测辐照度输入，在仅有相机的站点上实现了超越十二个基线配置的超短期辐照度预测性能。 |
| [^323] | [Same Target, Different Origins: Aligning Latent Rollout for Consistent PDE Emulation](https://arxiv.org/abs/2610.21370) | 提出ALR正则化方法，通过对神经PDE求解器的潜在表示施加零阶状态一致性与一阶动力学一致性约束，使不同起点和深度的自回归推演在同一目标时刻收敛到一致的预测，从而抑制误差在多步推演中的传播。 |
| [^324] | [Rethinking Prediction Horizons: Decoupling Model Queries from State Updates in Few-Step MeanFlow](https://arxiv.org/abs/2610.20071) | 该论文在少步MeanFlow采样中解耦了模型查询区间与状态更新时长，发现预测视野对生成质量的影响并非仅由查询时间决定，还依赖于进入查询的状态分布——中点视野收益随早期引导设置的变化可从0.109显著增大至1.308 FID。 |
| [^325] | [Enabling Token-wise Importance Sampling in Off-Policy RLVR with Proximal KL Regularization](https://arxiv.org/abs/2610.18738) | 该论文证明了在覆盖性和局部表达性条件下，完整的未来KL信用分配可使精确近端优化器成为更新的唯一平稳策略并建立收敛性与有限样本保证，据此提出了将近端参考与采样策略分离、用有界未来KL取代PPO截断的实用离策略RLVR方法Proximal KL。 |
| [^326] | [Exact Verification of Final-Layer Spectral Edits for Fixed Token Contrasts](https://arxiv.org/abs/2610.18098) | 该论文的核心贡献是推导出精确的算术公式，用于验证语言模型最后一层谱编辑中哪些奇异成分必须共同删除才能改变固定词元对比，并提出逐成分恢复的验证方法以证明删除的最小性，同时给出对分数误差的精确容差和最小删除规模的认证下界。 |
| [^327] | [Barycentric Guidance: Turning Foundation Image Editors into Continuous Affective Controllers](https://arxiv.org/abs/2610.16892) | 提出无需训练的“重心引导”框架，通过将任意目标效价-唤醒度点映射为基于单纯形的引导权重，把预训练基础图像编辑器转变为可精确连续控制情绪的情感控制器，且无需微调、额外数据或模型修改。 |
| [^328] | [Scalable Identification of Physics-Based and Neural Dynamics from Partial Measurements](https://arxiv.org/abs/2610.16559) | 提出了一种结合预测误差法与移动时域估计的可扩展动力学辨识方法，通过重构优化问题避免全参数敏感度矩阵并利用时间结构，实现最高726倍的超梯度计算加速，并在赛车仿真和真实数据中验证了轮胎力物理参数恢复与灰箱模型预测精度的提升。 |
| [^329] | [Denoising Blocks, Not Tokens: Efficient Compressed Continuous Diffusion with Branching Token Realization](https://arxiv.org/abs/2610.09311) | 提出分支潜在扩散，通过将1024个词元压缩为64个块潜在表示（16倍压缩），并由并行运行的局部自回归分支进行词元解码，大幅提升扩散语言模型的生成效率。 |
| [^330] | [What pass@k Cannot Measure: Evaluating Diversity and Capability Retention after Post-Training](https://arxiv.org/abs/2610.07405) | 论文指出 pass@k 只反映解题概率而忽略输出分布的多样性，并通过实验证明 GRPO 与 RFT 两种后训练方法虽在 pass@k 上表现相似，却使多样性指标朝相反方向变化，说明仅用 pass@k 评估后训练效果是不充分的。 |
| [^331] | [First-Order Steering: Translating Weight Adaptation into Activation Steering](https://arxiv.org/abs/2610.04283) | 该论文提出“一阶引导”方法，将激活引导表述为权重更新矩阵的一阶近似，把模型合并中的权重自适应转化为可组合的引导向量，从而实现推理时对多种目标行为的同时控制。 |
| [^332] | [Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling](https://arxiv.org/abs/2610.03503) | 提出一种基于最小二乘目标的简单离线策略，能够自动且有原则地调节扩散与流匹配后验采样中的引导权重，摆脱以往依赖启发式调参的做法。 |
| [^333] | [SCAD: Structured Credit Assignment and Distillation for Long-Horizon Agents](https://arxiv.org/abs/2610.03372) | SCAD通过将长时程智能体的交互分解为规划与有界子任务执行，并将基于结果的信用分配与教师引导蒸馏相结合，在文本和多模态任务上显著优于最强训练基线。 |
| [^334] | [Localized Conformal Safety Monitoring with Vision-Language Models for Autonomous Driving](https://arxiv.org/abs/2610.02765) | 本文提出SLLCP，一种叠加在冻结视觉-语言模型之上的局部化保形预测事后校准层，将VLM不可靠的安全预测转化为概率校准的安全预测集合，从而为自动驾驶中的碰撞风险监测提供可靠保障。 |
| [^335] | [FedMIX-P: Mixing Local and Global Preconditioners for Federated Vision and Language Model Training](https://arxiv.org/abs/2610.01515) | 提出联邦训练方法 FedMIX-P，在每个本地步骤中混合共享与本地预条件子，在保留本地自适应能力的同时将算子失配均方值降低 λ² 倍，并在随机梯度和部分参与下为平滑非凸目标建立了 O(R^{-1/2}) 的驻点收敛界。 |
| [^336] | [The Life Cycle of a Massive Activation: Stochastic Birth, Weight-Decay-Driven Growth, and Competitive Consolidation](https://arxiv.org/abs/2610.00423) | 该论文首次完整刻画了大规模激活的生命周期——陷阱通道随机诞生并早期稳定，权重衰减因果性地驱动全局激活规模的更替，最终陷阱通过竞争集中到少数冗余通道上完成巩固。 |
| [^337] | [Are In-Context Images Worth 10 Dimensions?](https://arxiv.org/abs/2609.37659) | 本文揭示了大视觉语言模型内部存在一个跨所有图像分类任务共享的低维“共享判别几何”空间，上下文图像在早期层被降维压缩为线性可分的表示，从而支撑少样本分类。 |
| [^338] | [When Can Prefixes Compile LoRA? Exact Resource-Capped Tests for Frozen Attention](https://arxiv.org/abs/2609.36766) | 该论文提出了可观测性、可实现性与实现三个精确判据，用于判定在注意力冻结且受范数与资源约束时，固定的连续前缀能否精确编译并替代给定的低秩LoRA适配器。 |
| [^339] | [TokenCast: Forecasting Token Consumption During LLM Agent Execution](https://arxiv.org/abs/2609.35760) | 提出TokenCast方法，通过学习可组合的执行片段成本表示来预测LLM智能体执行任务时的Token消耗，并随执行进展动态刷新预测，无需额外的LLM调用。 |
| [^340] | [CTP-FL: Common-Trajectory Gradient Prediction for Federated Learning](https://arxiv.org/abs/2609.35130) | CTP-FL 让所有客户端沿一条由当前全局模型和上次聚合方向共同预测的共享轨迹评估 K 个随机梯度并上传均值，替代各客户端独立本地更新，从而在数据异构下使聚合更新更接近全局目标的真实梯度，实现通信高效的联邦优化。 |
| [^341] | [CoHuB: A Simulation Benchmark for Multi-Humanoid Collaboration](https://arxiv.org/abs/2609.34782) | CoHuB是一个多人形机器人协作仿真基准，提供涵盖物体交接、共同搬运等协作模式的10个任务以及通过多操作员VR遥操作收集的自我视角同步演示，实验表明多人形机器人间的运动协调仍面临重大挑战。 |
| [^342] | [What Should Federated LoRA Share? FedSAIL via Input-aware Subspace Alignment](https://arxiv.org/abs/2609.32485) | 该论文揭示了联邦LoRA中参数相似性主要源于共同初始化而非真实的共享结构，并提出通过由本地输入二阶矩统计量加权的输入感知动作矩阵来发现客户端间真正稳健对齐的子空间几何，据此构建了FedSAIL方法。 |
| [^343] | [PrismQuant: Optimal Null-Space Rotations for Grouped Quantizers](https://arxiv.org/abs/2609.32429) | PrismQuant提出了一种量化器感知的旋转框架，通过将旋转设计表述为Ky Fan迹最大化并推导出可证明最优的闭式解，将激活主特征空间与非对称分组INT4量化的常数组子空间精确对齐，从而在不扩大组内数值范围的前提下提升低比特量化效果。 |
| [^344] | [Unmasking Shortcut Learning in IoT Intrusion Detection: A Forensic, Multi-Paradigm Evaluation of Feature Dependence and Data Leakage](https://arxiv.org/abs/2609.28725) | 该论文通过取证式的多范式评估发现，物联网入侵检测模型的近乎完美性能主要源于对静态测试床IP/MAC地址和原始时间戳等数据集捷径（即数据泄露）的利用，而非真正可泛化的攻击行为特征。 |
| [^345] | [Thinking Leakage: A Causal Audit of NoThink Post-Training in Hybrid Reasoning Models](https://arxiv.org/abs/2609.28682) | 该论文首次在因果中介框架下系统审计了混合推理模型NoThink后训练中的“思维泄露”现象，通过双向激活干预证明后训练准确率收益中有42%-79%实际来源于基础模型Think模式中已存在的思维能力。 |
| [^346] | [Don't Read the Log: Execution Traces Contaminate Verifiers in Video-Generation Agents](https://arxiv.org/abs/2609.28564) | 该论文揭示了智能体视频生成系统中的一个关键缺陷：向多模态评审器展示智能体的执行轨迹等辅助文本会严重污染其对纯视觉质量的判断——报告成功的轨迹可使评审器接受78–90%的失败视频，即使明确要求“仅使用视频帧”也无法消除这种偏差。 |
| [^347] | [RL Starts before RL: On Policy Distillation for Better Reinforcement Learning](https://arxiv.org/abs/2609.28145) | 研究发现在策略蒸馏（OPD）作为RL的准备阶段能带来超越初始准确率提升的收益——即使OPD对准确率几乎没有即时改善，经其初始化的模型在RL后仍能达到更高的最终性能，原因可能在于与教师分布的对齐偏向高质量推理路径，同时保留了RL可通过结果反馈继续优化的备选路径。 |
| [^348] | [CS-WCP: Robust Conformal Sets for LLM-Judge Traffic Shifts with Uncertain Group Proportions](https://arxiv.org/abs/2609.27955) | 提出CS-WCP方法，通过为源域和目标域组比例构造同时置信区间并对所有兼容比例向量取加权保形集的并集，在LLM裁判部署流量漂移且组比例只能从无标签样本估计的情况下实现鲁棒的分布无关覆盖保证。 |
| [^349] | [Towards Adaptive Interaction Strategies for Human Companion Robot via Deep Reinforcement Learning](https://arxiv.org/abs/2609.25031) | 提出基于深度强化学习的人机陪伴策略，通过定义交互空间作为状态空间并结合MPPI控制，使移动机器人能够根据环境和情况动态调整跟踪位置，突破了传统固定位置跟踪的局限。 |
| [^350] | [Mind2Dialogue: Training Human-Aware Language Models by Simulating User Mental States](https://arxiv.org/abs/2609.15972) | 提出Mind2Dialogue框架，通过心理学引导的模拟器模拟用户心理状态并将其转化为特权监督信号，以训练能够理解用户潜在信念和目标的人类感知型语言模型。 |
| [^351] | [Multimodal deep learning from spectra for small-molecule structure identification: enhancing robustness with mixed-condition training](https://arxiv.org/abs/2609.14360) | 该论文提出将光谱学与化学领域知识融入混合条件训练和专家混合融合的候选结构重排序方法，并通过包含模态定制扰动与化学信息光谱替换的可复现评估协议，显著提升了多模态光谱深度学习模型在缺失、退化和不匹配光谱条件下进行小分子结构鉴定的鲁棒性。 |
| [^352] | [Forward-Free LLM Depth Pruning via Weight Redundancy](https://arxiv.org/abs/2609.09883) | 提出了一种无需前向传播的深度剪枝方法WRP，通过直接从模型权重中估计层间冗余（比较注意力输出与MLP下投影权重的相似性）来选择剪枝块，无需校准数据即可达到接近基于激活方法的性能。 |
| [^353] | [Scalable Kronecker-Fisher Approximation: Efficient Hessian Analysis for Billion-Parameter Language Models Compression](https://arxiv.org/abs/2609.02451) | 本文提出一种可扩展的Kronecker-Fisher近似方法，无需存储完整Fisher矩阵即可对十亿参数语言模型进行高效Hessian分析，发现值投影层是最脆弱的组件，为混合精度分配等压缩与优化策略提供了实用的理论工具。 |
| [^354] | [A Mathematical Theory of Reusable Neural Bases for Network Compression](https://arxiv.org/abs/2609.01550) | 该论文提出线性可复用神经基底架构（LRNBA），通过将网络块表示为共享神经基底的线性组合，在保持稳定训练的同时大幅压缩参数并降低内存成本，使模型在相同参数预算下能够构建更宽更深的网络。 |
| [^355] | [Disentangled Skill Representations for Predictive Human Modeling](https://arxiv.org/abs/2608.23776) | 本文提出了SAIL方法，通过解缠的可解释技能表征和反事实子技能交换，实现对人类技能的鲁棒建模和跨情境行为预测。 |
| [^356] | [FlowScout: Execution-Guided Generation of Tool-Integrated Agentic Workflows](https://arxiv.org/abs/2608.10039) | FlowScout提出了一种执行引导的框架，通过将智能体工作流表示为包含LLM节点、工具调用节点和依赖边的有向图，从历史任务解决记录中自动生成真正集成实际工具调用的工作流，克服了现有方法中工具执行被LLM模拟所导致的可用性和稳定性问题。 |
| [^357] | [Diffusion Policy with Behavioral Advantage Correction for Offline Reinforcement Learning](https://arxiv.org/abs/2608.02332) | 该论文提出将行为优势修正的策略评估（BAC-PE）与扩散模型相结合的离线强化学习方法，利用行为策略的Q函数修正学习策略的Q值估计，并通过扩散模型的分布匹配进行策略正则化，从而有效缓解分布偏移引起的悲观保守性和过估计偏差。 |
| [^358] | [Progressive Agent Skill Generation via Reinforcement Learning](https://arxiv.org/abs/2608.01678) | 提出Skill-α，一种基于强化学习的渐进式智能体技能生成方法，通过以智能体在下游任务中的表现为奖励信号，学习统一策略从异构来源自动生成高质量技能。 |
| [^359] | [Change2Task: From Repository Changes to Executable Coding Agent Tasks and Environments](https://arxiv.org/abs/2607.28591) | Change2Task 提出了一个基于仓库历史的系统，能够将已合并的拉取请求自动转换为健康现代代码版本上经过验证的可执行编码智能体任务与环境，为编码智能体的训练、基准测试和持续评估提供可扩展的数据供给。 |
| [^360] | [Contrastive Reinforced Policy Optimization via Privileged Self-Distillation](https://arxiv.org/abs/2607.28026) | 该论文提出CRPO方法，从对比学习视角重构智能体自蒸馏训练，利用预测熵区分反思性探索与暴露偏差并进行分组对比，从而缓解自教师特权信息带来的暴露偏差，提升大语言模型在多轮推理与深度搜索任务上的表现。 |
| [^361] | [VESTIGE: A Knowledge-Guided Masking Strategy for Corruption-Aware Fine-Tuning of Genomic Transformers, Validated on Ancient DNA Reconstruction](https://arxiv.org/abs/2607.27712) | 提出VESTIGE，一种无参数的知识引导掩码策略，将掩码分布与实测的逐位置损伤特征对齐，在古DNA重建任务中显著优于标准的均匀掩码微调方法。 |
| [^362] | [MindForge: Teaching Small Language Models Whole-Life-Cycle Software Engineering via Source-Free Program Synthesis](https://arxiv.org/abs/2607.27146) | MindForge提出一个自动化流水线，将开源命令行程序转换为仅暴露编译可执行文件的无源代码训练环境，覆盖软件工程全生命周期，并利用GLM-5.2教师智能体生成的程序合成轨迹来微调小型语言模型。 |
| [^363] | [A Negative-Control Protocol for Clinical EEG Foundation-Model Benchmarks: Dataset Identity and External-Cohort Stress Testing](https://arxiv.org/abs/2607.24519) | 该论文提出了一种阴性对照协议，证明脑电图基础模型的性能提升可能源于数据集身份识别而非实际泛化能力，并通过外部队列压力测试验证了这一现象。 |
| [^364] | [Context Is King: How In-Context Specification Shapes the Geometry of Concepts](https://arxiv.org/abs/2607.24425) | 该研究发现大型语言模型在读取完规则和查询后，其概念表征的几何结构会遵循上下文内规范而非预训练先验，声明式规则甚至能按指令改变几何的关系拓扑（如循环或树形层次结构）。 |
| [^365] | [A Human-Augmenting Agentic Workflow for Observational Causal Inference](https://arxiv.org/abs/2607.22443) | oci-agent 是一个人类在环的开源智能体工作流，通过自动化协变量平衡检验、倾向得分修剪和敏感性分析等繁琐环节，让研究者能够专注于观察性因果推断中的问题构建与假设审视。 |
| [^366] | [Interval and fuzzy physics-augmented neural networks (iPANN and fPANN) for uncertainty quantification and propagation in constitutive modeling](https://arxiv.org/abs/2607.20339) | 本文提出区间与模糊物理增强神经网络，通过学习包络含噪观测的下界-均值-上界自由能分支并将其嵌入模糊集 α-截集嵌套响应族，同时保持客观性、多凸性等力学约束，实现了超弹性本构建模中的不确定性量化与传播。 |
| [^367] | [Same Loss, Same Noise, Opposite Schedules: Noise Structure and Optimizer Normalization Jointly Determine Whether Learning-Rate Cooldown Helps](https://arxiv.org/abs/2607.12360) | 论文证明在损失与梯度噪声固定时，学习率冷却是否有效由优化器类型决定——SGD 的步长随接近极小值自动缩小因而恒定学习率即可最优，而 signSGD 和归一化 SGD 步长固定、存在与 $\eta^2$ 成正比的损失下限，必须依靠学习率衰减才能消除。 |
| [^368] | [Track, Rank, Crack: Epistemic Working Memory Scales Multi-Hop Reasoning in Language Agents](https://arxiv.org/abs/2607.12267) | SLEUTH通过结构化的认知工作记忆（已确认事实、按证据排序的假设、驱动行动的开放问题）将语言智能体的调查状态显式化，解决了推理链增长导致的上下文稀释问题，在五个多跳推理基准上显著超越现有基线。 |
| [^369] | [Can We Trust One Run? Measuring and Managing Instability in SE Optimization](https://arxiv.org/abs/2607.10420) | 本文研究了软件工程优化器多次运行结果的不稳定性，发现组合标注预算、采集策略、模型复杂度和分裂准则的优选设置可将平均推荐变异性降低21%，并提出容差感知一致性度量（TAAM）来评估预测一致性。 |
| [^370] | [LLMs as a Jury: Cross-Model Consensus Can Outperform Process Reward Models for LLM Reasoning](https://arxiv.org/abs/2607.10139) | 本文提出利用跨模型共识作为推理时验证信号，通过多个独立训练模型对答案的一致性选择正确答案，在竞赛数学上达到接近神谕选择器的性能，其核心机制是错误去相关。 |
| [^371] | [Learning Task-Sufficient World Models by Synergizing Agentic Exploration and Structured Modeling](https://arxiv.org/abs/2607.04409) | 该论文提出智能体主动探索与世界模型结构化建模相互协同的闭环框架，学习任务特定、最小且对决策充分的世界模型表示，从而提升决策智能体的学习效率与跨任务泛化能力。 |
| [^372] | [Prism Transformer: Progressive Head Schedules for Hierarchical Attention Processing](https://arxiv.org/abs/2606.27449) | Prism Transformer提出了一种渐进式注意力头调度机制，通过在浅层使用少而宽、在深层使用多而窄的注意力头，建立从局部到全局的表征层级，且不增加任何参数量。 |
| [^373] | [ThousandWorlds: A benchmark for climate emulation of potentially habitable exoplanets](https://arxiv.org/abs/2606.18338) | ThousandWorlds是一个机器学习就绪的系外行星气候模拟基准数据集，包含来自五个全球气候模型的约1800次模拟，旨在突破传统气候模拟的计算瓶颈，加速对潜在宜居系外行星大气的理解与生命信号解读。 |
| [^374] | [Beyond a False Sense of Security: RL-Induced Optimization Resistance Complements Adversarial Robustness](https://arxiv.org/abs/2606.12251) | 该研究发现强化学习训练本身即可使图像分类器产生优化抗性，无需任何额外防御机制，就能将CIFAR-10上的PGD对抗准确率从5%提升至56%，且干净准确率仅损失2-3%，其原理在于RL使输入梯度更小且方向稳定性更低，从而阻碍攻击优化。 |
| [^375] | [Dirichlet-Guided Group Forecasting for Alleviating Over-smoothing in Time Series Forecasting](https://arxiv.org/abs/2606.10592) | 提出迪利克雷引导的群体预测（DGF）框架，通过显式建模多个模式条件下的预测分布及其选择概率的不确定性，并借助迪利克雷引导的分层采样与基于奖励的优化，有效缓解时间序列预测中的过度平滑问题。 |
| [^376] | [Gaussian Process Latent Factor Regression for High-Dimensional Outputs](https://arxiv.org/abs/2606.06576) | 该论文提出一种联合学习压缩与预测的高斯过程潜在因子回归方法：将每个输出建模为低维潜在状态的线性-高斯解码，并解析边缘化解码器权重，从而在单一目标中耦合压缩与预测，且可扩展至高维输出，克服了 PCA-GP 等先压缩后预测方法依赖重构型基而非预测型基的局限。 |
| [^377] | [SALT: When More Rollouts Don't Help in Group-Based Policy Optimization and How to Make Them Matter](https://arxiv.org/abs/2606.05800) | 论文揭示了GRPO式组归一化中增加rollout数量会因策略梯度特征聚集成低秩带符号几何而相互抵消，并提出SALT插件，通过样本级梯度几何将组相对系数分解为共享与残差通道并自适应放大残差通道，使更多rollout真正发挥作用。 |
| [^378] | [TANDEM: Bi-Level Data Mixture Optimization with Twin Networks](https://arxiv.org/abs/2606.04401) | 该论文提出 TANDEM 方法，利用孪生网络将双层数据混合优化问题简化为单层惩罚形式，通过代理模型与参考模型的差异衡量各领域数据的有效性并自适应调整混合比例，从而在大语言模型训练的数据受限和监督微调等场景中显著提升性能。 |
| [^379] | [Samudra 2: Scaling Ocean Emulators across Resolutions](https://arxiv.org/abs/2606.02610) | Samudra 2 通过采用更宽的 U-Net 主干网络（含改进的 ConvNeXt 风格模块）以及根据预测误差动态重加权各输出通道的损失函数，克服了首个自回归海洋神经模拟器 Samudra 的方差坍缩和印记伪影两大长期失效模式，实现了海洋模拟向更高分辨率的扩展。 |
| [^380] | [Geometry-based Schr\"odinger Bridges for Trustworthy Multimodal Fusion](https://arxiv.org/abs/2605.31193) | 该论文提出基于几何的多模态融合方法（GMF），利用校正流实现的扩散薛定谔桥传输中初始速度的平方，作为独立于模型预测的几何可靠性信号来评估输入数据质量，从而打破了现有可信融合方法依赖模型自身置信度的循环依赖。 |
| [^381] | [Spectral diagnostics and covariance consistency in quantum-kernel Gaussian processes](https://arxiv.org/abs/2605.30952) | 该论文证明训练格拉姆矩阵的归一化谱熵可作为量子核高斯过程的谱诊断量，用于追踪后验方差收缩与校准，并给出以极端特征值为界的双侧界，表明后验预测能力由谱与候选输入共同决定。 |
| [^382] | [The Future of Facts: Tracing the Factual Generation-Verification Gap](https://arxiv.org/abs/2605.27564) | 该论文追踪了四个开源模型家族在知识获取、持续学习和知识更新三个训练阶段中生成与验证能力的发展，发现事实知识的验证能力总是先于生成能力被习得、对持续学习更鲁棒，且事实更新会使模型陷入同时认可新旧答案的“多元宇宙”状态。 |
| [^383] | [Diff-Instruct with Diffused Reward: Towards Principled One-step Generator RL](https://arxiv.org/abs/2605.24001) | 该论文提出 DIDR 框架，通过积分 KL 散度最小化，将 RLHF 最优的奖励倾斜干净图像分布沿扩散轨迹传播到所有噪声水平，解决了现有一步生成器强化学习中终端奖励优化与生成动力学不匹配导致以图像保真度换取奖励提升的问题。 |
| [^384] | [MARS: Magnitude-Aware Rank Statistics](https://arxiv.org/abs/2605.23563) | 本文提出MARS（幅度感知秩统计量），通过按每个秩与最优方法之间差距在所有差距分布中的位置为秩加权，并从精确置换零假设方差中推导出新的临界差异，克服了传统临界差异图忽略性能差距幅度的“幅度盲区”问题。 |
| [^385] | [RMA: Context-Orchestrated Research Math Agents](https://arxiv.org/abs/2605.22875) | RMA 提出了一个面向长程数学证明开发的智能体框架，通过持久化类型化研究存储库与上下文编排器来维护正确的语义状态，从而避免研究级证明出现局部可信但全局不完整的问题。 |
| [^386] | [Spectral Unforgetting: Post-Hoc Recovery of Damaged Capabilities Without Retraining](https://arxiv.org/abs/2605.20296) | 该论文发现单次微调更新在奇异值空间中可分解为任务对齐的尖峰与符合Marchenko-Pastur分布的噪声主体，据此提出DG-Hard方法，仅凭微调前后两个模型检查点、无需原始训练数据即可事后恢复被灾难性遗忘损害的能力，同时保留目标任务收益与附带技能提升。 |
| [^387] | [STRIDE: Learnable Stepwise Language Feedback for LLM Reasoning](https://arxiv.org/abs/2605.18851) | STRIDE提出了一种将过程监督从标量奖励转变为可学习逐步语言反馈的训练框架，仅利用基于结果的奖励共同训练生成器与生成式验证器，在消除昂贵外部标注的同时实现对LLM推理的持续策略改进。 |
| [^388] | [Differentiable Mixture-of-Agents Incentivizes Swarm Intelligence of Large Language Models](https://arxiv.org/abs/2605.15706) | 提出了可微分智能体混合框架DMoA，通过可微分且上下文感知的动态路由机制，在推理的每一步稀疏地路由和激活智能体，从而实现大语言模型多智能体之间弹性自适应的协作，突破传统预定义通信拓扑的限制。 |
| [^389] | [KV-Fold: Beyond Chunked Prefill with Manipulable KV State](https://arxiv.org/abs/2605.12471) | KV-Fold将LLM推理统一建模为分块递归变换框架，揭示了一个关键发现：KV缓存压缩的时机至关重要——预填充过程中的逐步压缩会累积误差（相对误差达1.81%），而完成后压缩可保持精度，且激进地只保留极少量KV位置（如32768个中的36个）仍能完整保留检索能力。 |
| [^390] | [Elicitation-Augmented Bayesian Optimization](https://arxiv.org/abs/2605.12079) | 该论文提出一种通过成对比较隐式引导专家隐性知识、并借助学习到的空间变化相关性将其与代理模型耦合的成本感知方法，从而增强人机协同贝叶斯优化的效率。 |
| [^391] | [FORGE: Fragment-Oriented Ranking and Generation for Context-Aware Molecular Optimization](https://arxiv.org/abs/2605.10230) | FORGE提出了一种两阶段的上下文感知片段编辑框架，利用自动挖掘的低到高编辑对替代昂贵的人工文本标注，先根据性质贡献对候选片段排序以注入化学先验，再生成显式片段替换，并以紧凑的0.6B语言模型实现高效分子优化和黑盒目标的上下文适应。 |
| [^392] | [DARE: Difficulty-Adaptive Reinforcement Learning with Co-Evolved Difficulty Estimation](https://arxiv.org/abs/2605.09188) | DARE 提出了一个难度自适应强化学习统一框架，通过自归一化重要性采样使难度估计与策略共同演化，并利用对称 Beta 采样分布维持多样化的难度覆盖，让模型学会解决难题的同时对简单任务生成简洁回复，从而提升强化学习的效率与效果。 |
| [^393] | [Central Limit Theorem for Two-Time-Scale Approximate Distributionally Robust RL](https://arxiv.org/abs/2605.08417) | 针对分布式鲁棒强化学习中鲁棒Bellman算子非线性导致单样本更新有偏以及对抗优化计算代价高的问题，本文提出基于一阶展开的近似DRRL框架和仅用单样本更新的无模型MVSA算法，并建立了该双时间尺度近似方法的中心极限定理。 |
| [^394] | [Null-Space Flow Matching for MIMO Channel Estimation in Latency-Constrained Systems](https://arxiv.org/abs/2604.22005) | 本文提出一种零空间流匹配框架，通过值域-零空间分解将导频观测约束的信道分量与生成先验处理的欠定零空间分量分离，从而在严格时延约束下实现高精度、低时延的MIMO信道估计。 |
| [^395] | [Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model](https://arxiv.org/abs/2604.17739) | TRUSTEE提出了一种低成本方法，利用仅8B参数的开源语言模型完全模拟动态工具学习环境（包括任务生成、用户模拟、工具模拟和轨迹评估），并配合自适应课程学习机制动态控制任务难度，在大多数情况下超越了依赖额外外部资源的基线方法。 |
| [^396] | [Volatility-Aware Conditional Generative Adversarial Networks for Synthetic Cryptocurrency Time-Series Generation](https://arxiv.org/abs/2604.16182) | 该论文提出了一种波动率感知的条件生成对抗网络，通过结合基于LSTM的生成器和MLP判别器，能够在高度波动的市场条件下生成统计一致的合成加密货币时间序列数据。 |
| [^397] | [Incentive-Aware Multi-Fidelity Optimization for Generative Advertising in Large Language Models](https://arxiv.org/abs/2604.06263) | 该论文提出激励感知多保真度机制（IAMFM），将VCG激励机制与多保真度优化相结合，并通过主动反事实优化的“热启动”方法大幅降低计算成本，为预算受限的大语言模型生成式广告提供了兼具激励兼容性、策略无操纵性与计算可行性的统一解决方案。 |
| [^398] | [Domain-Decomposed Physics-Informed Neural Networks for Flows with Long-Range Dependencies](https://arxiv.org/abs/2604.05652) | 提出了一种域分解与平移物理信息神经网络（DDS-PINN），通过局部化网络与统一全局损失相结合，在极少监督数据下同时解决流动问题中的陡峭局部梯度和长程空间依赖性。 |
| [^399] | [How Does "English (US)" Become the Default? Triangulating Structural Bias Across the LLM Pipeline](https://arxiv.org/abs/2604.04204) | 该研究通过构建1,813对匹配的美式英语—英式英语变体资源并提出无需训练的DiAlign方法，首次在数据、表示与生成三个层面对大语言模型中“美式英语默认化”这一结构性偏见进行了三角验证。 |
| [^400] | [Multimodal Structure Learning: Disentangling Shared and Specific Topology via Cross-Modal Graphical Lasso](https://arxiv.org/abs/2604.03953) | 该论文提出跨模态图Lasso（CM-GLasso），通过文本可视化策略、统一视觉-语言编码器与交叉注意力蒸馏机制严格对齐多模态特征，并将定制的GLasso估计与共-特异结构学习（CSSL）相统一，从而解耦共享与类别特定的图拓扑结构。 |
| [^401] | [From Independent to Correlated Diffusion: Generalized Generative Modeling with Probabilistic Computers](https://arxiv.org/abs/2603.27996) | 本文提出了一种广义扩散框架，用融入Ising耦合结构的MCMC动力学取代独立噪声注入来利用空间关联性，且该框架可自然映射到概率计算机上实现。 |
| [^402] | [On the Cumulative Regret of Efficient Global Optimization](https://arxiv.org/abs/2603.25311) | 本文首次揭示了经典EGO算法在RKHS设定下可产生线性累积遗憾（非无遗憾算法），而实践中常用的带正块参数的EGO则具有次线性累积遗憾，是无遗憾算法。 |
| [^403] | [Conformal prediction and scenario optimization bridge: Discarded constraints and modular risk allocation](https://arxiv.org/abs/2603.19396) | 本文将共形预测与场景优化之间的桥接扩展到“采样-舍弃”类场景算法，证明当最终决策由保留约束的稳定子集决定时，经典平均违反律可由可交换性直接推导且被舍弃样本可作为可容许例外，并对一类非凸区间覆盖场景程序给出可任意倍数更尖锐的稳定性界。 |
| [^404] | [Beyond Sample Copying: Structural Memorization in Diffusion Models](https://arxiv.org/abs/2603.13419) | 该论文揭示了扩散模型会逐步过拟合去噪训练目标，而模型误差恰好抑制了对训练点的精确记忆，使去噪流场保持平滑，正是这种相互作用诱导了扩散模型的泛化能力。 |
| [^405] | [SCOPE: Scalable Training-Free Semantic Coreset Selection for Long-Tailed Federated Learning](https://arxiv.org/abs/2603.12976) | SCOPE提出了一种免训练的联邦核心集选择框架，各客户端仅用冻结的轻量视觉-语言模型对样本评分一次并上传每类标量统计量，服务器据此构建全局类别画像，从而为长尾非独立同分布数据提供可扩展、无需GPU训练的核心集选择方案。 |
| [^406] | [DARC: Disagreement-Aware Alignment via Risk-Constrained Decoding](https://arxiv.org/abs/2603.08145) | 提出无需重新训练的推理时方法 DARC，通过 KL 鲁棒的熵风险约束解码对候选响应重排序，以应对人类偏好分歧并支持显式风险预算控制。 |
| [^407] | [XGB-DDPM: Noise-Refreshed Gradient Boosting for Scalable Diffusion on the CPU](https://arxiv.org/abs/2603.06904) | 提出XGB-DDPM，通过在梯度提升各轮间刷新噪声实现来估计扩散损失，使基于GBDT的表格扩散模型能在CPU上高效训练并扩展到远大于以往方法的数据集，同时保持与神经扩散模型相当的生成保真度。 |
| [^408] | [From Baselines to Transport Geodesics: Axiomatic Attribution via Optimal Generative Flows](https://arxiv.org/abs/2603.05093) | 该论文将特征归因中的路径模糊性建模为分布层面的最优传输问题，证明固定路径下 Aumann-Shapley 线积分是满足公理的唯一归因规则，并通过最小化动能作用量选取最优生成流，提出基于传输测地线的公理化归因方法。 |
| [^409] | [Multilevel Training for Kolmogorov Arnold Networks](https://arxiv.org/abs/2603.04827) | 本文通过线性基变换建立了样条基KAN与幂ReLU激活多通道MLP之间的等价性，并据此提出基于样条节点均匀细化的多层次训练方法，从而显著加速KAN的训练。 |
| [^410] | [Heterogeneous Agent Collaborative Reinforcement Learning](https://arxiv.org/abs/2603.02604) | 提出新的RLVR问题HACRL及协同算法HACPO，使异构智能体在训练中共享经验证的轨迹以实现双向互学习、推理时独立运行，从而最大化样本利用率与跨智能体知识传递。 |
| [^411] | [MINAR: Mechanistic Interpretability for Neural Algorithmic Reasoning](https://arxiv.org/abs/2602.21442) | 该论文首次将机制可解释性中的电路发现技术应用于神经算法推理领域，揭示了算法推理GNN训练过程中电路的形成与剪枝机制、多任务间的电路组件复用现象，并展示了电路发现在模型编辑中的应用潜力。 |
| [^412] | [The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety](https://arxiv.org/abs/2602.15799) | 该论文提出了基于参数空间轨迹几何的局部框架，并形式化了对齐不稳定性条件（AIC），从理论上解释了为何在良性数据上微调已对齐的语言模型仍会破坏安全防护，为预测和预防对齐崩塌提供了原则性工具。 |
| [^413] | [Kernel-based optimization of measurement operators for quantum reservoir computers](https://arxiv.org/abs/2602.14677) | 该论文提出在核岭回归框架下训练量子储备池计算机，通过推导历史空间上最优读出可观测量的Hilbert–Schmidt核表示来获得使预测误差最小化的最优测量算子，从而将监督量子模型的核方法视角扩展到递归型QRCs，并在大量子比特情形下有望比传统训练方法更高效。 |
| [^414] | [Uncertainty-Aware Quantized Latent Space Representation for Offline Reinforcement Learning](https://arxiv.org/abs/2602.07889) | 本文提出一种基于多码本VQ-VAE的不确定性感知量化潜空间表示方法，通过将连续状态-动作对映射到量化潜空间进行不确定性估计，并以悲观正则化项的形式有效缓解离线强化学习中的Q值过高估计问题，同时避免了传统近似方法估计不准、计算开销大和信息丢失的缺陷。 |
| [^415] | [FaceDefense: Decoy-Free Proactive Defense Against Diffusion-Based Face Swapping via Protection-Constrained $\mathcal{W}^+$ Reorganization](https://arxiv.org/abs/2601.22744) | 提出 FaceDefense，一种无需诱饵、无需训练防御模型的主动防御方法，通过保护约束的 $\mathcal{W}^+$ 重组织（PCWR）在 $\mathcal{W}^+$ 空间中重组身份敏感特征，有效对抗基于扩散模型的人脸换脸攻击，同时保持所发布图像的源身份不被改变。 |
| [^416] | [FIT to Forget: Robust Continual Unlearning for Large Language Models](https://arxiv.org/abs/2601.21682) | 该论文提出 FIT 持续遗忘框架，通过冗余过滤、重要性感知的自适应算法选择和针对性的层归因，实现大语言模型在大批量持续遗忘请求下的稳定遗忘，并引入覆盖个人信息、版权和有害内容的 PCH 统一基准以及遗忘度/保留效用两个对称指标来量化遗忘与效用之间的权衡。 |
| [^417] | [Rethinking LLM-Driven Heuristic Design: Generating Efficient and Specialized Solvers via Dynamics-Aware Optimization](https://arxiv.org/abs/2601.20868) | 该论文提出DASH框架，通过收敛感知指标共同优化求解器的搜索机制和运行时调度，解决了现有LLM驱动启发式设计中仅端点评估和高适应成本两大局限，从而生成高效且针对异构实例组专用的组合优化求解器。 |
| [^418] | [TimeART: Towards Agentic Time Series Reasoning via Tool-Augmentation](https://arxiv.org/abs/2601.13653) | TimeART是一个融合大语言模型推理能力与外部工具调用能力的智能体框架，能够作为全自动数据科学家完成时间序列问答任务，并通过TimeToolBench专家轨迹数据集和四阶段自我反思训练策略有效提升了模型的工具使用与泛化能力。 |
| [^419] | [FLAME: Flow Enhanced Legendre Memory Models for General Time Series Forecasting](https://arxiv.org/abs/2512.14253) | FLAME是一种轻量级时间序列基础模型，通过在编解码阶段结合平移与缩放勒让德记忆变体来捕获数据归纳偏置并实现高效长程推理，并采用基于归一化流的预测头以生成式方式建模复杂分布，在多个基准测试中实现了高效且准确的通用时间序列预测。 |
| [^420] | [Beyond Detection: A Comprehensive Benchmark and Study on Representation Learning for Fine-Grained Webshell Family Classification](https://arxiv.org/abs/2512.05288) | 该论文提出了首个自动化WebShell家族分类的系统性研究与综合基准，利用基于动态函数调用轨迹的表示学习方法实现细粒度的Webshell家族识别，推动网络防御从被动检测向主动防御转变。 |
| [^421] | [Causal Invariance and Counterfactual Learning Driven Cooperative Game for Multi-Label Classification](https://arxiv.org/abs/2512.00812) | 该论文提出因果合作博弈（CCG）框架，将多标签分类建模为多玩家合作博弈，融合神经结构方程模型的显式因果发现、反事实好奇心奖励与因果不变性损失，显著提升了稀有标签预测性能和整体鲁棒性。 |
| [^422] | [Multiscale histopathology informed by spatial transcriptomics enables virtual patient and tissue phenotyping](https://arxiv.org/abs/2511.15464) | 论文提出SIGMMA多模态框架，通过在微观、介观、宏观三个嵌套空间尺度上对齐组织学与单细胞空间转录组学，并基于涵盖17种组织类型的1.41亿细胞数据集，实现了多尺度组织表型分析与虚拟患者建模。 |
| [^423] | [Gen-Review: A Large-scale Dataset of AI-Generated (and Human-written) Peer Reviews](https://arxiv.org/abs/2510.21192) | 该论文提出了GenReview——迄今规模最大的包含大语言模型撰写评审的数据集（含8.1万条AI生成评审），旨在为研究大语言模型对科学同行评审的影响提供基础数据。 |
| [^424] | [Policy Transfer for Continuous-Time Reinforcement Learning: A (Rough) Differential Equation Approach](https://arxiv.org/abs/2510.15165) | 本文基于（粗糙）微分方程的稳定性理论建立了连续时间强化学习的策略迁移框架，量化了熵正则化LQR中迁移策略的近似最优性，并提出了具有全局线性和局部二次收敛性的迭代策略优化（IPO）算法。 |
| [^425] | [Understanding Sampler Stochasticity in Diffusion RLHF](https://arxiv.org/abs/2510.10767) | 该论文从理论上刻画了扩散模型RLHF中随机采样器与确定性采样器之间的奖励评估差异，证明该奖励差距在采样器随机性参数上一致有界，并随奖励尺度以O(λ^{-1})的速率衰减，为SDE训练参数能否迁移到ODE推理提供了理论保障。 |
| [^426] | [Clarification as Supervision: Reinforcement Learning for Vision-Language Interfaces](https://arxiv.org/abs/2509.26594) | 提出自适应澄清强化学习方法AC-RL，通过对需要澄清才能成功的情形施加惩罚，训练视觉模型生成一次即可满足推理需求的全面图像描述，从而解决视觉-语言接口不匹配问题，平均准确率较预训练基线提升4.4个百分点。 |
| [^427] | [Decoupled-Value Attention for Prior-Data Fitted Networks: GP Inference for Physical Equations](https://arxiv.org/abs/2509.20950) | 提出解耦值注意力（DVA），使先验数据拟合网络无需核函数即可模拟高斯过程推断，从而高效构建物理系统的快速代理模型。 |
| [^428] | [Discrete Diffusion VLA: Bringing Discrete Diffusion to Action Decoding in Vision-Language-Action Policies](https://arxiv.org/abs/2508.20072) | 提出离散扩散VLA，将动作块离散化后在统一Transformer骨干内以离散扩散建模，通过自适应解码顺序和二次重掩码机制实现稳健纠错，同时保留视觉-语言预训练先验并支持并行解码以提升效率与性能。 |
| [^429] | [Do Personalized Evaluation Functions Reflect Human Preferences? A Study of Weighted Proximity in Algorithmic Recourse](https://arxiv.org/abs/2507.15162) | 本文首次实证检验了算法追索领域普遍采用的加权邻近性指标能否真实反映现实世界用户对反事实解释的评估偏好，填补了该方向缺乏实证验证的研究空白。 |
| [^430] | [Sequential Regression Learning with Randomized Algorithms](https://arxiv.org/abs/2507.03759) | 本文提出名为“随机化SINDy”的序列机器学习算法，以概率方法处理具有时间依赖结构的动态数据，其PAC学习性质经泛函分析严格证明，并借助特征增强与Tikhonov正则化在真实数据的回归和二分类任务中验证了有效性。 |
| [^431] | [Nabla-R2D3: Effective and Efficient 3D Diffusion Alignment with 2D Rewards](https://arxiv.org/abs/2506.15684) | Nabla-R2D3是一个基于Nabla-GFlowNet的高效强化学习对齐框架，仅使用2D奖励信号即可有效微调3D原生扩散模型，从而生成更逼真、更符合人类偏好的3D资产。 |
| [^432] | [Revisiting Some Misconceptions and Limitations Regarding Algorithmic Fairness](https://arxiv.org/abs/2506.12556) | 本文批判性地审视了算法公平性研究中的误解与局限，指出公平性无法仅通过模型层面的技术约束来实现，现有度量方法存在缺乏共识、过度数学形式化以及对交叉性群体支持不足等问题。 |
| [^433] | [Mosaic: Data-Free Knowledge Distillation via Mixture-of-Experts for Heterogeneous Distributed Environments](https://arxiv.org/abs/2505.19699) | 该论文提出 Mosaic 框架，通过训练本地生成模型合成隐私保护的合成数据，并借助混合专家（Mixture-of-Experts）进行无数据知识蒸馏，有效解决了联邦学习中模型与数据异构并存导致的表示不一致和优化分歧问题。 |
| [^434] | [gen2seg: Generative Models Enable Generalizable Instance Segmentation](https://arxiv.org/abs/2505.15263) | 该论文提出gen2seg方法，通过实例着色损失在狭窄的物体类型上微调生成模型（Stable Diffusion和MAE），实现了强大的零样本实例分割泛化能力，在未见物体类型和风格上接近甚至超越重度监督的SAM。 |
| [^435] | [Neural Integral Operators for Inverse Problems: An Operator-Learning Framework for Small-Sample Spectroscopic Classification](https://arxiv.org/abs/2505.03677) | 提出了一种基于第一类积分方程的神经积分算子（NIO）框架，利用蒙特卡洛采样作为被积函数层面的隐式随机正则化器，有效解决了小样本条件下光谱分类的算子学习与过拟合问题。 |
| [^436] | [PeSANet: Physics-encoded Spectral Attention Network for Simulating PDE-Governed Complex Systems](https://arxiv.org/abs/2505.01736) | 提出PeSANet模型，通过物理编码模块利用硬约束近似局部微分算子，并结合谱增强模块在频域捕捉长程全局依赖，实现数据有限且物理先验不完整条件下的偏微分方程复杂系统准确预测。 |
| [^437] | [Revisiting Transformers through the Lens of Low Entropy and Dynamic Sparsity](https://arxiv.org/abs/2504.18929) | 本文通过目标分布预先定义、输入空间可穷尽探索的受控实验，发现Transformer具有由FFN模块驱动的低熵归纳偏置以及更强的动态稀疏性，为从压缩视角理解Transformer提供了新见解。 |
| [^438] | [Compass: SLO-aware Query Planner for Compound AI Serving at Scale](https://arxiv.org/abs/2504.16397) | Compass 是首个面向大规模复合 AI 服务的 SLO 感知查询规划器，通过联合优化算子放置、配置与资源分配，在多样化 SLO 和异构运行环境下满足延迟、精度和成本目标，实现实时且经济高效的服务部署。 |
| [^439] | [PIMRL: Physics-Informed Multi-Scale Recurrent Learning for Burst-Sampled Spatiotemporal Dynamics](https://arxiv.org/abs/2503.10253) | 提出了一种面向突发采样时空数据的物理信息多尺度循环学习框架PIMRL，通过结合宏观潜在动力学推断、基于PDE先验的微观自适应细化以及跨突发间隔的时间消息传递机制，实现从稀疏突发观测中准确学习复杂时空动力学。 |
| [^440] | [Asymmetric Co-Training for Source-Free Few-Shot Domain Adaptation](https://arxiv.org/abs/2502.14214) | 该论文提出了一种面向无源少样本域自适应（SFFSDA）场景的非对称协同训练（ACT）方法，解决了SFUDA在目标数据标签分布假设不满足或未标记数据不足时性能下降的问题，并指出在现实中收集少量标注目标样本比获取大量未标记数据更可行。 |
| [^441] | [Cascaded Learned Bloom Filter for Optimizing Model-Filter Size Balance and Fast Rejection](https://arxiv.org/abs/2502.03696) | 提出级联学习型布隆过滤器（CLBF），作为可泛化现有LBF设计的统一架构，并利用基于动态规划的优化器联合优化模型与过滤器尺寸、实现快速拒绝，在相同假阳性率下相比最佳分区式LBF最多节省14.5%内存。 |
| [^442] | [KoopAGRU: Frequency-Decomposed Koopman Modeling for Interpretable Time-Series Anomaly Detection](https://arxiv.org/abs/2501.17976) | KoopAGRU通过谱滤波将多变量时间序列分解为时不变与时变动态，分别用GRU编码器与Koopman算子建模，并以基于投影的预测损失和可调β加权融合机制实现无需重建的可解释时间序列异常检测。 |
| [^443] | [DyCoke: Dynamic Compression of Tokens for Fast Video Large Language Models](https://arxiv.org/abs/2411.15024) | DyCoke是一种无需训练的即插即用token压缩方法，通过跨帧合并冗余token减少时序冗余、并动态剪除空间冗余token，从而在保证推理质量的同时加速视频大语言模型。 |
| [^444] | [Memory Backdoor Attacks on Neural Networks](https://arxiv.org/abs/2411.14516) | 本文提出了一种利用训练时后门攻击的数据集提取方法，使恶意联邦学习服务器能够通过基于模式的索引触发器，确定性地精确提取客户端完整的训练样本，而非概率性重建。 |
| [^445] | [Understanding Model Ensemble in Transferable Adversarial Attack](https://arxiv.org/abs/2410.06851) | 该论文首次为模型集成对抗攻击建立了理论基础，通过定义迁移性误差并将其分解为脆弱性与多样性，为提升对抗样本的迁移性提供了理论路线图。 |
| [^446] | [AlphaFolding: 4D Diffusion for Dynamic Protein Structure Prediction with Reference and Motion Guidance](https://arxiv.org/abs/2408.12419) | 该论文提出了AlphaFolding，一个结合参考与运动引导的4D扩散模型，利用分子动力学模拟数据生成同时包含主链和侧链的动态蛋白质结构，弥补了现有方法忽视蛋白质结构动态性的不足。 |
| [^447] | [Randomness Helps Rigor: A Probabilistic Learning Rate Scheduler Bridging Theory and Deep Learning Practice](https://arxiv.org/abs/2407.07613) | 该论文提出了一种概率学习率调度器（PLRS），突破了传统单调递减学习率的理论限制，同时提供可证明的收敛保证，并在多个深度网络架构和数据集上达到或超越现有最先进方法的性能。 |
| [^448] | [Enhancing Diffusion Policies with Distribution-Matching Generator in Offline Reinforcement Learning](https://arxiv.org/abs/2406.09089) | 提出了一种名为DMGDP的离线强化学习方法，利用扩散模型作为分布匹配生成器并引入基于判别器正则化的策略置信度机制，解决了生成对抗学习中欺骗判别器与最大化期望回报之间的冲突，并有效防止了分布外动作。 |
| [^449] | [Is Algorithmic Stability Testable? A Unified Framework under Computational Constraints](https://arxiv.org/abs/2405.15107) | 该论文提出了一个计算约束下量化算法稳定性检验难度的统一框架，将稳定性可检验性的研究从不可数无限空间的不可能结果扩展到任意数据空间。 |
| [^450] | [Gradient Alignment with Prototype Feature for Fully Test-time Adaptation](https://arxiv.org/abs/2402.09004) | 在测试时间自适应中，我们提出了一种名为GAP的正则化方法，通过梯度对齐和原型特征，减轻了来自于错误分类伪标签熵最小化损失的不适当引导，显著改善了TTA方法。 |
| [^451] | [Gradient Shaping for Multi-Constraint Safe Reinforcement Learning](https://arxiv.org/abs/2312.15127) | 本文从多目标优化视角提出一个统一框架，并针对冗余与冲突约束条件提出梯度塑形（GradS）方法，显著提升了基于拉格朗日的安全强化学习算法在奖励和约束满足方面的训练效率。 |
| [^452] | [Spatio-temporal point processes with deep non-stationary kernels](https://arxiv.org/abs/2211.11179) | 本文提出一种基于深度神经网络的非平稳影响核，通过新颖的低秩分解高效建模非平稳时空点过程，兼顾计算效率与建模性能。 |
| [^453] | [TimeGym: What Can Your Forecaster Learn, and What Is Broken?](https://arxiv.org/abs/2105.01404) | TimeGym 利用生成规则已知的合成序列和“最优预测”标准答案，将预测误差分解为可学习与不可预测部分，并检测日期、目标、形状及平移响应等缺陷，从而以 0–100 记分卡揭示预测器真正学到了什么、哪里出了问题。 |
| [^454] | [Lower Bound on the Bayesian Risk via Information Measure.](http://arxiv.org/abs/2303.12497) | 新提出一种方法计算贝叶斯风险下界，允许使用几乎任何信息度量，能提供与估计器无关的不可能结果。已应用于离散和连续参数问题，与最先进的技术进行了比较。 |
| [^455] | [Introduction to Online Convex Optimization.](http://arxiv.org/abs/1909.05207) | 本文将优化描述为一个过程，在实际应用中，采用在线学习的优化方法对复杂环境进行优化建模，并取得了引人注目的成就。 |

# 详细

[^1]: Nested-MoE：从一个预训练MoE模型学习跨内存预算的模型家族

    Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE

    [https://arxiv.org/abs/2612.37744](https://arxiv.org/abs/2612.37744)

    Nested-MoE提出一个轻量级两阶段框架，将单个预训练MoE转化为跨不同内存预算、严格嵌套的完整专家子模型家族，通过重新校准的向后专家排序保持推理闭环，并利用验证器保护的联合蒸馏保证小预算模型的预测质量。

    

    混合专家模型在每个token仅激活少数专家，但需要将所有路由专家保留在内存中，因此单一固定检查点无法适配多样的内存预算。为每个层级单独训练检查点会使存储成本成倍增加，而宽度切片的超网会扭曲预训练投影，一次性剪枝器会破坏推理闭环，传统的联合蒸馏则可能在较小预算下干扰原本正确的预测。我们提出了Nested-MoE，这是一个轻量级的两阶段框架，能够将一个预训练MoE模型适配为跨多种内存预算的严格嵌套的完整专家子模型家族。第一阶段，重新校准的向后专家排序利用带符号的跨专家交互、刷新的层输入和结束位置保留，跨内存边界移除完整专家，以保持推理闭环。第二阶段，验证器保护的联合蒸馏基于相同的离线教师响应训练成对的子模型。当较小的子模型通过验证器检验时（摘要在此处截断）……

    arXiv:2612.37744v1 Announce Type: new  Abstract: Mixture-of-experts (MoE) models activate few experts per token yet keep all routed experts in memory, so one fixed checkpoint cannot serve diverse memory budgets. Training separate checkpoints per tier multiplies storage, whereas width-sliced supernets distort pretrained projections, one-shot pruners break reasoning closure, and conventional joint distillation can disrupt correct predictions at smaller budgets. We present Nested-MoE, a lightweight two-stage framework that adapts one pretrained MoE into a strictly nested family of intact-expert sub-models across memory budgets. First, recalibrated backward expert ordering removes intact experts across memory boundaries using signed cross-expert interactions, refreshed layer inputs, and ending-position retention to preserve reasoning closure. Second, verifier-protected joint distillation trains pairs of sub-models on the same offline teacher responses. When the smaller sub-model passes ver
    
[^2]: DReg：面向未知时间起点的动态风险预测的分布配准方法

    DReg: Distributional Registration for Dynamic Risk Prediction with an Unknown Time Origin

    [https://arxiv.org/abs/2612.37718](https://arxiv.org/abs/2612.37718)

    该论文提出了分布配准（DReg）方法，通过将个体生物标志物历史与年龄索引的群体模板对齐来校准未知的时间起点，从而提升动态风险预测的准确性。

    

    纵向研究中的动态预测通常以年龄或疾病病程为条件，而这些时间量是从估计而非实际观测到的时间起点开始测量的，从而产生系统性的时间误差。我们提出分布配准（DReg）这一模块化方法，在建模剩余事件风险之前，先利用地标时间点之前的生物标志物历史构造一个经过校准的年龄。该方法通过核均值嵌入之间的加权最大均值差异准则，将个体生物标志物历史与以年龄为索引的群体模板进行对齐，使得时间信息可以来源于生物标志物分布的变化，而不仅仅来自均值轨迹。我们建立了可识别性与一致性结果，刻画了未知时间起点所导致的预测信息差距，并推导出有限历史条件下的界，展示了生物标志物的时间信息、模板精度、个体内相关性以及优化误差如何影响起点恢复与预测。

    arXiv:2612.37718v1 Announce Type: cross  Abstract: Dynamic prediction in longitudinal studies often conditions on age or disease duration measured from an estimated rather than observed origin, leading to systematic timing errors. We propose distributional registration (DReg), a modular approach that constructs a calibrated age from pre-landmark biomarker histories before modeling residual event risk. The method aligns individual biomarker histories with age-indexed population templates through a weighted maximum mean discrepancy criterion between kernel mean embeddings, allowing timing information to arise from changes in the biomarker distribution rather than only from mean trajectories. We establish identification and consistency results, characterize the prediction information gap created by an unknown origin, and derive finite-history bounds showing how biomarker timing information, template accuracy, within-subject dependence, and optimization error affect origin recovery and pre
    
[^3]: FuseSpec：基于统一模型的并行起草与验证，实现高效自推测解码

    FuseSpec: Draft and Verify in Parallel with a Unified Model for Efficient Self-Speculative Decoding

    [https://arxiv.org/abs/2612.37709](https://arxiv.org/abs/2612.37709)

    FuseSpec通过为冻结目标模型加装LoRA适配器，在单次前向传播中并行完成草稿验证与下一轮起草，并利用轻量级微验证器预测token接受概率，摆脱对辅助草稿模型的依赖，实现高效自推测解码。

    

    标准推测解码方法通常依赖轻量级辅助草稿模型，但其有限的能力可能会限制提议质量。我们提出FuseSpec，这是一个推测解码框架，它使用目标模型本身在单次前向传播中同时验证当前提议并起草下一轮提议。我们的框架为冻结的目标模型配备了一个LoRA适配器，以实现并行的token起草。我们的关键洞察是：起草过程中已经产生的特征（如草稿置信度）可以预测可能的接受长度，从而使临时性的下一轮起草能够与精确验证并行进行。一个轻量级微验证器从这些特征中估计token级别的接受概率，在与精确验证相同的前向传播中引导前缀选择，以进行*选择性下一轮起草*。精确的目标验证决定哪些token被提交，从而保持目标分布。

    arXiv:2612.37709v1 Announce Type: new  Abstract: Standard speculative decoding methods typically rely on lightweight auxiliary drafters whose limited capacity can constrain proposal quality. We introduce FuseSpec, a speculative decoding framework that uses the target model itself to verify the current proposal and draft next-round proposals in a single forward pass. Our framework equips the frozen target model with a LoRA adapter that enables parallel token drafting. Our key insight is that features already produced during drafting, such as draft confidence, can predict likely acceptance lengths, enabling provisional next-round drafting to proceed in parallel with exact verification. A lightweight micro-verifier estimates token-level acceptance probabilities from these features, guiding prefix selection for *selective next-round drafting* within the same forward pass as exact verification. Exact target verification determines which tokens are committed, preserving the target distributi
    
[^4]: VoxWM：一种自我进化的体素世界模型

    VoxWM: A Self-Evolving Voxel World Model

    [https://arxiv.org/abs/2612.37697](https://arxiv.org/abs/2612.37697)

    VoxWM提出以无界显式全局体素地图作为唯一状态接口的解耦范式，通过VoxGen、VoxEvolve和Vox2Pix三个独立神经算子分别实现空间扩展、自主物理演化与无状态渲染，从而同时达成无界空间持久性、忠实编辑、自主动态与无漂移观测。

    

    交互式世界模型难以同时实现无界空间持久性、忠实编辑、自主动态和无漂移观测，因为现有的视频管道与耦合式三维状态管道在有界的滚动推理过程中将记忆、物理和外观纠缠在一起。我们提出了VoxWM（自我进化体素世界模型），这是一种解耦的新范式，其核心是一个无界的、显式的全局体素地图，作为唯一的跨模块与跨帧状态接口。确定性的外部存储精确处理空间寻址和用户交互，而独立的神经算子——严格通过离散的体素读写进行通信——分别执行基于邻域条件的空间扩展（VoxGen）、带静态保持门控的屏幕外自主物理演化（VoxEvolve），以及无状态的单帧渲染（Vox2Pix）。在闭环端到端基准测试中，VoxWM将长时程重访的LPIPS降低了76%-81%，并保留了100%的实时结构编辑。

    arXiv:2612.37697v1 Announce Type: cross  Abstract: Interactive world models struggle to combine unbounded spatial persistence, faithful editing, autonomous dynamics, and drift-free observation because existing video and coupled 3D-state pipelines entangle memory, physics, and appearance inside bounded rollouts. We introduce VoxWM (Self-Evolving Voxel World Model), a decoupled paradigm centered on an unbounded, explicit Global Voxel Map as the sole cross-module and cross-frame state interface. Deterministic external storage handles spatial addressing and user interaction exactly, while independent neural operators--communicating strictly via discrete voxel reads and writes--perform neighbor-conditioned spatial expansion (VoxGen), autonomous off-screen physical evolution with static-preservation gating (VoxEvolve), and stateless single-frame rendering (Vox2Pix). On closed-loop end-to-end benchmarks, VoxWM cuts long-horizon revisit LPIPS by 76%-81%, retains 100% of live structural edits a
    
[^5]: 从城市地图中学习条件式与联合发射机布置

    Learning Conditional and Joint Transmitter Placement from City Maps

    [https://arxiv.org/abs/2612.37681](https://arxiv.org/abs/2612.37681)

    该论文提出训练神经网络直接从城市地图学习发射机的条件式布置与联合布置，避免了传统搜索方法中对每个新地图进行大量候选部署评估的繁琐过程，其中条件式布置的预测性能可达穷举搜索最优值的98.6%。

    

    发射机布置问题通常通过搜索方法求解，从经典优化到强化学习，即对每张新地图的众多候选部署方案逐一评估传播模型。我们则转而训练神经网络直接从城市地图中布置相互作用的发射机，这样新地图只需对少量候选方案进行排序，无需额外搜索。我们研究了两种场景：在无线电传播图已知的现有发射机旁添加一台新发射机（条件式布置），以及联合布置两台发射机。针对60,000张城市地图，使用学习到的传播模型进行穷举搜索，在覆盖、信号与干扰加噪声比（SINR）和容量等目标下提供了最优的参考部署方案。在条件式布置中，预测每个站点的目标值可达到最优值的98.6%。联合布置的配对数量过多，无法进行此类预测，但每个站点都有一个值：即包含该站点的所有配对中的最优目标值。通过预测这些值并（摘要在此处截断）

    arXiv:2612.37681v1 Announce Type: new  Abstract: Transmitter placement is usually solved by search, from classical optimization to reinforcement learning, which evaluates a propagation model for many candidate deployments of every new map. We instead train networks to place interacting transmitters directly from the city map, so that a new map needs no search beyond ranking a shortlist of candidates. We study adding a transmitter next to an existing one whose radio map is known (conditional placement) and placing two transmitters jointly. For 60,000 urban maps, exhaustive search with a learned propagation model provides optimal reference deployments under coverage, signal-to-interference-plus-noise ratio (SINR) and capacity objectives. In conditional placement, predicting each site's objective value reaches 98.6% of the optimum. Joint placement has too many pairs for such a prediction, but each site has a value: the best objective of any pair containing it. Predicting these values and 
    
[^6]: 非均匀介质中解算子学习的源相对条件化方法

    Source-Relative Conditioning for Learning Solution Operators in Heterogeneous Media

    [https://arxiv.org/abs/2612.37678](https://arxiv.org/abs/2612.37678)

    本文提出一种源相对条件化方法，通过将从源到各特征位置的有符号位移映射为逐通道乘数来编码源位置，在OpenFWI地震走时和稳态热传导的非均匀介质解算子学习中显著优于广播源向量方案，走时误差最多降低35.2%。

    

    局部源的代理模型必须预测当源发生移动时整个解场的变化情况。我们研究了如何将源位置信息传递给同时接收非均匀系数场的卷积网络。在五个分辨率上，我们将从源到每个特征位置的有符号位移映射为逐通道乘数。我们在四分之一旋转等变架构中，将该构造与在相同五个位置广播学习得到的源向量进行对比。我们分别为初至走时和稳态热传导训练了独立模型。当OpenFWI速度族和源区域同时变化时，在三个训练种子上取平均，相对条件化在两个迁移方向上将平均绝对走时误差分别降低了35.2%和22.8%。对于热传导，在单个训练种子下，模型在熟悉的相关长度上取得6.560%对7.407%的平均相对L²误差，并在5.258%……（摘要此处截断）

    arXiv:2612.37678v1 Announce Type: cross  Abstract: A surrogate for a localized source must predict how the entire solution field changes when the source moves. We study how to communicate the source position to a convolutional network that also receives a heterogeneous coefficient field. At each of five resolutions, we map the signed displacement from the source to each feature location into channelwise multipliers. We compare this construction with broadcasting a learned source vector at the same five sites in a quarter-turn equivariant architecture. We train separate models for first-arrival traveltimes and steady heat conduction. When both the OpenFWI velocity family and source region change, relative conditioning reduces mean absolute traveltime error by 35.2% and 22.8% in the two transfer directions, averaged over three training seeds. For heat conduction, a single training seed gives mean relative $L^2$ errors of 6.560% versus 7.407% on familiar correlation lengths and 5.258% ver
    
[^7]: OTLA：基于最优传输的加权层对齐方法，实现跨深度的模型迁移

    OTLA: Weighted Layer Alignment via Optimal Transport for Model Transfer Across Depths

    [https://arxiv.org/abs/2612.37670](https://arxiv.org/abs/2612.37670)

    本文提出 OTLA，一种无需训练的方法，通过将层对应关系估计建模为松弛的最优传输问题，为不同深度的源模型与目标模型之间学习加权层对应，从而实现任务向量跨深度架构的迁移。

    

    任务向量将任务特定的适配编码为微调模型权重与预训练模型权重之间的逐层差异。现有的重盆地方法通过对齐层表示，将任务向量从源架构迁移到目标架构，但当模型深度不同时，这些方法依赖于预定义的层对应关系。为了放宽这一约束，我们提出了一种加权公式对现有方法进行扩展，在源层与目标层之间分配对应权重。对于每个目标层，这些权重将来自不同源层的表示组合起来用于对齐，并将其对应的逐层任务向量组合起来用于迁移。为了联合估计这些权重，我们提出了最优传输层对齐（OTLA），这是一种无需训练的方法，它将层对应关系的估计转化为一个松弛的最优传输问题。利用一个小型无标注校准集，OTLA 定义了一种传输代价，该代价结合了使用中心化核……（原文摘要在此处截断）

    arXiv:2612.37670v1 Announce Type: new  Abstract: Task vectors encode task-specific adaptations as layer-wise differences between fine-tuned and pre-trained model weights. Existing re-basin methods transfer task vectors from a source to a target architecture by aligning layer representations, but rely on predefined layer correspondences when model depths differ. To relax this constraint, we extend these methods with a weighted formulation that assigns correspondence weights between source and target layers. For each target layer, these weights combine representations from different source layers for alignment and their corresponding layer-wise task vectors for transfer. To jointly estimate these weights, we propose Optimal Transport Layer Alignment (OTLA), a training-free method that casts layer correspondence estimation as a relaxed optimal transport problem. Using a small unlabeled calibration set, OTLA defines a transport cost combining representational dissimilarity using Centered K
    
[^8]: 基于事后分布外检测的轻量级联邦蒸馏

    Towards Lightweight Federated Distillation via Post-Hoc Out-of-Distribution Detection

    [https://arxiv.org/abs/2612.37660](https://arxiv.org/abs/2612.37660)

    Fed-OOD用事后分布外检测替代密度比估计器，通过重用客户端自身输出去除了昂贵的分布学习阶段，大幅降低了联邦蒸馏中代理样本过滤的计算开销，同时在大多数实验设置中取得最高性能。

    

    联邦蒸馏通过在共享代理数据集上交换软标签，实现异构客户端模型之间的协同学习。先进的方法采用密度比估计器来学习每个客户端的数据分布并过滤分布外（OOD）代理样本，但这引入了一个分布学习阶段，其计算成本随样本数量从线性增长到立方级，给资源受限的边缘平台带来沉重负担。我们提出Fed-OOD，它对代理数据应用事后OOD检测，去除了分布学习阶段，并通过重用每个客户端自身的输出降低了过滤开销。在不同的模型初始化方案以及极端的数据和模型异构性条件下，Fed-OOD在与基线方法的对比中，在20个设置中的14个取得了最高性能；同时在NVIDIA Jetson AGX Orin设备上的实测分析显示，Fed-OOD的过滤过程比密度比估计器消耗的计算资源少得多。

    arXiv:2612.37660v1 Announce Type: cross  Abstract: Federated distillation enables collaborative learning across heterogeneous client models by exchanging soft labels on a shared proxy dataset. Advanced methods employ density-ratio estimators to learn each client's data distribution and filter out-of-distribution (OOD) proxy samples, adding a distribution-learning stage whose cost grows from linear to cubic with the number of samples, overloading resource-constrained edge platforms. We propose Fed-OOD, which applies post-hoc OOD detection to proxy data, removing the distribution-learning stage and reducing the filtering overhead by reusing each client's own outputs. Across model initialization regimes and extreme data and model heterogeneity, Fed-OOD achieves the highest performance in 14 of 20 settings compared to baseline methods, while on-device profiling on an NVIDIA Jetson AGX Orin shows Fed-OOD filtering consumes substantially fewer computational resources than density-ratio estim
    
[^9]: PurpAgent：将安全推理集成到编码智能体中

    PurpAgent: Integrating Security Reasoning into Coding Agents

    [https://arxiv.org/abs/2612.37651](https://arxiv.org/abs/2612.37651)

    PurpAgent 是首个将安全推理无缝集成到编码智能体中的脚手架框架，其通过将仓库证据转化为明确的安全义务来指导验证与修复，并借助相互监督微调使单一模型同时具备编码与安全审查两种角色，显著提升了功能与安全的联合通过率。

    

    大语言模型（LLM）智能体正日益实现软件开发的自动化，然而功能上正确的实现仍可能引入安全漏洞。将安全审查集成到这些智能体中，需要能在有限执行预算内支持成功修复的反馈。本文提出了 PurpAgent Harness，这是首个将安全推理无缝集成到编码智能体中的脚手架框架。其核心思想是将仓库证据转化为明确的安全义务，从而在原始编码轨迹中指导验证与修复。我们进一步通过对合成的编码轨迹与安全审查轨迹进行相互监督微调，开发出 PurpAgent 27B，使单一模型能够原生地同时承担编码智能体与安全审查两种角色。在 SusVibes 基准上，PurpAgent Harness 在七个 LLM 后端上相比 mini-SWE-agent 将功能与安全的联合通过率提升了 2.15 至 14.52 个百分点。

    arXiv:2612.37651v1 Announce Type: cross  Abstract: Large language model (LLM) agents increasingly automate software development, yet functionally correct implementations can still introduce security vulnerabilities. Integrating security review into these agents requires feedback that supports successful repair within a limited execution budget. In this paper, we introduce PurpAgent Harness, the first scaffold that seamlessly integrates security reasoning into coding agents. Its key idea is to translate repository evidence into explicit security obligations that guide verification and repair in the original coding trajectory. We further develop PurpAgent 27B by applying mutual supervised fine-tuning on synthesized coding and security-review trajectories, equipping a single model to perform both agent roles natively. On SusVibes, PurpAgent Harness improves the joint functional and security pass rate (SecPass) by 2.15-14.52 percentage points over mini-SWE-agent across seven LLM backends, 
    
[^10]: 离散与连续对称性的统一对抗发现方法

    Unified Adversarial Discovery of Discrete and Continuous Symmetries

    [https://arxiv.org/abs/2612.37641](https://arxiv.org/abs/2612.37641)

    提出一个统一的对抗性框架，无需任何先验即可同时发现数据中离散与连续对称性的李代数生成元，并通过可学习的软量化器在两种对称类型间平滑自适应。

    

    了解数据的对称性使我们能够构建具有更强归纳偏置、更好样本效率以及更优泛化能力的机器学习模型。但通常情况下，我们对这些对称性几乎没有先验认知（包括其群结构，以及它们是连续的还是离散的）。因此，这些对称性必须直接从数据中发现。现有的发现方法，无论是对抗式还是生成式的，都需要事先指定对称性类型，或需要用户提供某个假设群。我们提出了一个单一的对抗性框架，能够在不依赖任何类型先验的情况下，发现离散与连续对称性的李代数生成元。我们的方法通过一个可学习的软量化器来参数化生成元系数，其步长和锐度可以在离散与连续情形之间平滑自适应。我们证明了纯对抗性目标无法将真实的对称群与其任何子群区分开来……

    arXiv:2612.37641v1 Announce Type: new  Abstract: Knowing the symmetries of data enables the creation of machine learning models with stronger inductive biases, better sample efficiency, and improved generalisation. But often, little is known about them a priori (their group structure and whether they are continuous or discrete). Such symmetries must, therefore, be discovered from data directly. Existing discovery methods, adversarial or generative, require the symmetry regime to be specified in advance, or require some user-provided hypothesis group. We introduce a single adversarial framework that discovers the Lie algebra generators of both discrete and continuous symmetries without any priors on the regime. Our method parameterises generator coefficients with a learned soft quantiser, where step size and sharpness can adapt smoothly between the discrete and continuous cases. We show that a purely adversarial objective cannot distinguish the true symmetry group from any of its subgro
    
[^11]: RAP：基于误差引导早停的分辨率感知世界模型规划

    RAP: Resolution-Aware World-Model Planning via Error-Guided Early Stopping

    [https://arxiv.org/abs/2612.37619](https://arxiv.org/abs/2612.37619)

    该论文提出分辨率感知规划方法RAP，当单轮搜索的预测增益低于估计的代价分辨率时即早停搜索，从而避免跨轮次持续的预测误差将微小的预测改进转化为执行损失，且无需依赖成功标签或场景重置来调优搜索轮数。

    

    世界模型规划器通过在固定数量的搜索轮次中不断细化候选动作序列来为机器人选择动作，每一轮都会用世界模型评估所有候选方案。然而，额外的搜索轮次虽然可以持续降低预测的目标代价，实际执行的方案却可能变得更差。为新任务选择搜索轮数十分困难，因为调优需要成功标签或场景重置，而监控预测代价的停止规则只要看到代价下降就会继续搜索。通过理论分析和受控的误差注入实验，我们证明了跨轮次持续存在的预测误差会反复偏向那些代价被低估的方案，从而把微小的预测改进转化为执行上的损失。基于这一分析，我们提出了分辨率感知规划（RAP），当某一轮的预测增益低于估计的代价分辨率（即预测增益在该水平以下时，预期改进不可信）时即停止搜索。

    arXiv:2612.37619v1 Announce Type: cross  Abstract: World-model planners choose a robot's actions by refining candidate action sequences over a fixed number of search rounds, and each round evaluates every candidate with the world model. However, additional rounds can keep lowering the predicted goal cost while the executed plan gets worse. Choosing the number of rounds for a new task is difficult, because tuning it requires success labels or scene resets, and stopping rules that monitor the predicted cost keep searching as long as that cost falls. Through theoretical analysis and controlled error injections, we show that prediction errors that persist across rounds repeatedly favor plans whose cost is underestimated, turning small predicted improvements into execution losses. Building on this analysis, we introduce Resolution-Aware Planning (RAP), which stops search once a round's predicted gain falls below an estimated cost resolution, the predicted-gain level at which the expected im
    
[^12]: 无需全局谨慎捷径的证据锚定

    Evidence Grounding Without the Global Caution Shortcut

    [https://arxiv.org/abs/2612.37616](https://arxiv.org/abs/2612.37616)

    提出WITNESS方法，通过分解step-0似然并以反事实和跨问题池化替代逐点门控，消除交叉熵训练中的全局谨慎捷径，在不增加内存开销的前提下大幅减少模型对可回答问题的错误拒答，同时显著提升低误报率下的证据缺失识别召回率。

    

    教会模型在有证据时作答、无证据时拒答本应很简单，然而在最小对（minimal pairs）上进行的监督微调（SFT）仍会导致模型错误地拒答可回答的问题，同时漏掉本应拒答的证据缺失情况。在三个7B骨干模型上，我们将这一问题追溯到交叉熵（CE）训练中由共享上下文梯度引起的全局谨慎捷径；成对内部的排序通过分散问题基线来消除这一捷径。我们提出WITNESS方法，通过分解step-0似然来保留答案学习能力，同时用反事实与跨问题池化替代逐点门控，且内存开销仅为1倍。在三个随机种子上与校准CE（以及Seed-42的DPO、GRPO、探针、全量微调和14B模型）对比，WITNESS将多跳拒答减少了5–9倍，并提升了低误报率下的召回率（Daily-Unk TPR@5%从35.3%提升至50.6%；7:1 MuSiQue提升8.2个百分点），代价是在1:1 SQuAD 2.0上损失0.7–1.2个百分点的AUROC（6.3–6.5个百分点的TPR@10%），并在15:1时达到持平。

    arXiv:2612.37616v1 Announce Type: cross  Abstract: Teaching models to answer with evidence and abstain without it should be simple, yet supervised fine-tuning (SFT) on minimal pairs still leaves them refusing answerables while missing omissions. Across three 7B backbones, we trace this to a global caution shortcut in cross-entropy (CE) from shared-context gradients; within-pair ranking cancels it by scattering question baselines.   We introduce WITNESS, factoring step-0 likelihood to preserve answer learning while replacing the pointwise gate with counterfactual and cross-question pooling at $1\times$ memory. Across three seeds against calibrated CE (plus Seed-42 DPO, GRPO, probes, full-FT, and 14B), WITNESS cuts multi-hop refusals $5$--$9\times$ and lifts low-FPR recall (Daily-Unk TPR@5% $35.3\% \to 50.6\%$; 7:1 MuSiQue $+8.2$ pp), trading $0.7$--$1.2$ pp AUROC ($6.3$--$6.5$ pp TPR@10%) on 1:1 SQuAD 2.0 before tying at 15:1.
    
[^13]: AttuneKV：面向接收方的KV缓存传递，实现高效多智能体推理

    AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference

    [https://arxiv.org/abs/2612.37607](https://arxiv.org/abs/2612.37607)

    AttuneKV是首个面向接收方的KV缓存传递方法，利用逐层注意力机制决定重计算位置并依据注意力输出变化筛选保留条目，使多智能体推理中的首token延迟和内存占用均低于稠密预填充。

    

    多智能体大语言模型（LLM）系统频繁处理由其他智能体生成的消息。当智能体共享同一个模型时，可以传输发送方的键值（KV）缓存以避免冗余的预填充，但导入的缓存依赖于上下文，可能与接收方的上下文不匹配。此外，接收方在解码期间可能只需要消息的一部分。因此，KV缓存传递带来了两个接收侧的资源决策：在哪里进行重计算，以及将哪些传输的条目保留在内存中。我们提出了AttuneKV，这是首个研究如何高效地将接收方首token时间（TTFT）和内存占用都降低到稠密预填充水平以下的KV缓存传递方法。AttuneKV在进行任何重计算之前，仅转发消息之后接收方的第一个token。其逐层注意力机制对消息位置进行排序以确定重计算的对象，而由移除每个条目引起的注意力输出变化则对需要保留的位置进行排序。同样的观察...

    arXiv:2612.37607v1 Announce Type: new  Abstract: Multi-agent large language model (LLM) systems frequently process messages generated by other agents. When agents share a model, the sender's key-value (KV) cache can be transferred to avoid redundant prefilling, but the imported cache is context-dependent and may not match the receiver's context. Moreover, the receiver may need only part of the message during decoding. KV handoff therefore poses two receiver-side resource decisions: where to spend recomputation and which transferred entries to keep in memory. We present AttuneKV, the first KV handoff method to study how to efficiently bring both receiver time to first token (TTFT) and memory below dense prefill. AttuneKV forwards only the first receiver-side token after the message, before any recomputation. Its layerwise attention ranks message positions for recomputation, while the attention-output change induced by removing each entry ranks positions for retention. The same observati
    
[^14]: 射流几何与棘轮流：神经网络的尺度原生分析

    Jet Geometry and Ratchet Flow: A Scale-Native Analysis of Neural Networks

    [https://arxiv.org/abs/2612.37603](https://arxiv.org/abs/2612.37603)

    该论文提出一套不依赖连续极限的“尺度原生”有限尺度理论——离散射流几何与棘轮流——直接在有限宽度、深度、步长与样本量下分析神经网络，以统一化解深度学习中特征提取、泛化与记忆三大悖论。

    

    神经网络究竟栖居于何种几何？光滑流形微积分在激活拐点与单元对称性处失效，从而将学习问题割裂为三个表面上的悖论：离散更新如何从盲目的随机性中跨越深度提取特征；过参数化的网络为何能够泛化；以及为何同一架构既能毫不费力地记忆随机标签，又能在结构化任务上实现泛化。连续极限——无限宽度、无穷小步长与假设上确界的一致性——通过将驱动学习的有限尺度项投影掉而使这些问题碎片化。本专著跨越两部书发展了一套不依赖连续极限的有限尺度理论。第一部（射流几何与棘轮流）直接在有限宽度、深度、步长和样本量下展开工作：离散射流几何展示了激活拐点与冗余神经元如何充当局域化小波，以解析多尺度的数据几何；而棘轮流则展示了有限步长……（原文摘要在此处被截断）

    arXiv:2612.37603v1 Announce Type: new  Abstract: What geometry do neural networks natively inhabit? Smooth-manifold calculus breaks down across activation kinks and unit symmetries, splitting learning into three apparent paradoxes: how discrete updates extract features across depth from blind randomness, why overparameterized networks generalize, and why the same architecture memorizes random labels effortlessly yet generalizes on structured tasks. Continuum limits---infinite width, infinitesimal steps, and uniform hypothesis suprema---fragment these questions by projecting away the finite-scale terms that drive learning. This monograph develops a finite-scale theory without continuum limits across two books. Book I (Jet Geometry and Ratchet Flow) works directly at finite width, depth, step size, and sample size: discrete Jet Geometry shows how activation kinks and redundant neurons act as localized wavelets resolving multiscale data geometry, while Ratchet Flow shows how finite-step u
    
[^15]: 面向聚变与X射线自由电子激光控制系统的超低延迟流式推理

    Ultra-Low-Latency Streaming Inference for Fusion and XFEL Control Systems

    [https://arxiv.org/abs/2612.37577](https://arxiv.org/abs/2612.37577)

    该论文提出了一种结合静态调度LPU执行、FPGA接口与内核旁路网络的超低延迟推理引擎，在聚变诊断和X射线脉冲表征等科学应用中实现了约10–220微秒的端到端延迟，且数值精度几乎无损。

    

    高速率科学仪器的实时控制需要与数据采集和通信硬件紧密集成的快速、确定性机器学习推理。我们提出了一种超低延迟推理引擎，它结合了静态调度的语言处理单元（LPU）执行、基于FPGA的接口以及优化的主机网络，并针对磁约束聚变能源和X射线自由电子激光领域的示范性科学模型进行了评估。端到端测量表明，数据传输可能主导推理加速器的执行时间，而内核旁路网络和低精度输入/输出在几乎不损失数值精度的情况下，降低了整体延迟和时序波动性。在聚变诊断和X射线脉冲表征工作负载中，测得的端到端延迟约为10–220微秒。由此产生的异构架构提供了一个（摘要在此处截断）

    arXiv:2612.37577v1 Announce Type: cross  Abstract: Real-time control of high-rate scientific instruments requires fast and deterministic machine-learning inference that is tightly integrated with data acquisition and communication hardware. We present an ultra-low-latency inference engine that combines statically scheduled Language Processing Unit execution, an FPGA-based interface, and optimized host networking that is together evaluated against demonstrative scientific models from magnetic confinement fusion-energy and x-ray free-electron laser domains. End-to-end measurements show that data movement can dominate the inference-accelerator execution time while kernel-bypass networking and low-precision I/O reduce overall latency as well as timing variability with negligible loss of numerical accuracy. Across fusion diagnostics and x-ray pulse-characterization workloads, the measured end-to-end latency span approximately 10--220 us. The resulting heterogeneous architecture provides a p
    
[^16]: 面向超长时程智能体强化学习的聚焦式信用分配

    Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning

    [https://arxiv.org/abs/2612.37570](https://arxiv.org/abs/2612.37570)

    提出FocalRL，通过基于LLM的定位器识别失败轨迹中的关键错误并进行局部动作修复，从而解决超长时程智能体强化学习中的信用分配问题。

    

    使用基于结果的强化学习来训练长时程大语言模型（LLM）智能体面临着信用分配的挑战。GRPO将相同的轨迹级优势分配给所有动作，尽管这些动作对任务成功的贡献各不相同。通过策略梯度分析，我们识别出这种轨迹级优势与理想的动作特定信用之间存在两类失配来源：继承自先前历史的价值偏移以及后续交互中的随机性。实证分析进一步表明，剧烈的价值变化集中在少部分动作上。受这些观察启发，我们提出FocalRL，通过局部动作修复来解决长时程信用分配问题。具体而言，基于LLM的定位器首先在失败轨迹中识别出关键性错误，并生成指定期望修正方式的评分标准，然后，我们恢复到每个被识别动作之前的交互状态……

    arXiv:2612.37570v1 Announce Type: cross  Abstract: Training long-horizon large language model (LLM) agents with outcome-based reinforcement learning poses a credit-assignment challenge. GRPO assigns the same trajectory-level advantage to all actions, despite their different contributions to task success. Through a policy-gradient analysis, we identify two sources of mismatch between this trajectory-level advantage and the ideal action-specific credit: value shifts inherited from preceding history and stochasticity in subsequent interactions. Empirical analysis further reveals that sharp value changes are concentrated at a small fraction of actions. Motivated by these observations, we propose FocalRL, which tackles long-horizon credit assignment through local action repair. Specifically, an LLM-based locator first identifies consequential errors in failed trajectories and generates rubrics specifying the desired corrections. Then, we restore the interaction state before each identified 
    
[^17]: 系统一模型何时才有回报？诊断与适配类型化决策模型用于语码混用分类

    When Do System One Models Pay Off? Diagnosing and Adapting Typed Decision Models for Code-Mixed Classification

    [https://arxiv.org/abs/2612.37559](https://arxiv.org/abs/2612.37559)

    该论文通过诊断发现类型化决策模型在语码混用分类中的持续错误主要源于误用标签而非误读文本，并提出保持模型冻结的Translate and Refit方法，使Kev-9B仅用8个标签就以13.9和11.6个宏F1点的优势超越微调的XLM-R和SetFit。

    

    类型化决策模型（通常称为“系统一”模型）为若干个被描述的选项返回概率，因此无需训练标签。而只需少量标签，从业者便可以选择微调一个小型编码器。我们探究类型化模型何时才具有优势，实验使用了8个语言对中的13个语码混用分类数据集。消息的英文版本仅能修复12-37%的零样本错误。在多分类任务上，大多数持续存在的错误重复同一个错误标签，这表明模型更多是误用标签而非误读文本。因此我们提出Translate and Refit方法，该方法保持模型冻结：它在无标注文本上重新居中选项分数，或在少量标注样本上重新拟合，并为原始消息附加英文翻译以应对阅读错误。在11个目标数据集上按预先设定的协议，Kev-9B配合Translate and Refit仅用8个标签就分别以13.9和11.6个宏F1点超越调优后的XLM-R和SetFit。

    arXiv:2612.37559v1 Announce Type: new  Abstract: Typed decision models, often called System One models, return a probability for each of several described options, so they need no training labels. With a few labels, practitioners could instead fine-tune a small encoder. We ask when the typed model pays off, using 13 code-mixed classification datasets in 8 language pairs. English versions of the messages fix only 12-37% of zero-shot errors. On multiclass tasks, most errors that persist repeat the same wrong label, suggesting the models misapply labels more often than they misread text. We therefore propose Translate and Refit, which keeps the model frozen: it re-centres the option scores on unlabelled text or refits them on a few labelled examples, and adds an English translation alongside the original message for reading errors. Under a pre-specified protocol on 11 target datasets, Kev-9B with Translate and Refit beats tuned XLM-R and SetFit by 13.9 and 11.6 macro-F1 points with 8 labe
    
[^18]: 用于鲁棒视觉检索的Wasserstein重心部件表示

    Wasserstein-Barycenter Parts for Robust Visual Retrieval

    [https://arxiv.org/abs/2612.37547](https://arxiv.org/abs/2612.37547)

    该论文提出WBPrior，一种轻量级即插即用的部件表示方法，将每个部件建模为其所属高斯分布集合的2-Wasserstein重心，从而保留比单一均值更丰富的统计信息，为严重干扰条件下的鲁棒视觉检索引入布局先验。

    

    视觉检索越来越需要在严重的干扰因素下工作，在这种情况下，传感器、视角或模态的变化会改变像素，但不会改变目标对象的身份。这类变化会冲掉纹理和颜色，而重复出现的局部部件的布局往往能够得以保留。基于部件的方法已经能够找到这些部件，但它们通常只用单个均值向量（即槽均值）来概括每个部件。我们认为这样做是不够的：在平均化步骤之后只保留了部件均值，这对于实现准确的检索并不充分。为了解决这个问题，我们提出了WBPrior，一种轻量级的即插即用部件表示方法，将布局先验引入检索之中。每个图像块预测一个均值向量和一个正的方差，二者共同定义一个对角高斯分布；方差的平方根是一个可学习的尺度向量。每个部件则成为分配给它的所有高斯分布的2-Wasserstein重心：即在平均意义下最接近的单一高斯分布。

    arXiv:2612.37547v1 Announce Type: cross  Abstract: Visual retrieval has to work under severe nuisance more and more often, where changes in sensor, viewpoint or modality alter the pixels but not the identity of the target. Such changes wash out texture and colour, while the layout of recurring local parts often survives. Part-based methods already find these parts, but they usually summarise each part with a single mean vector, the slot mean. We argue that this is insufficient: after this averaging step only the part mean is retained, which is not enough for accurate retrieval. To address this issue, we propose WBPrior, a lightweight plug-and-play part representation that brings a layout prior into retrieval. Each patch predicts a mean vector and a positive variance, which together define a diagonal Gaussian; the square root of the variance is a learned scale vector. Each part then becomes the 2-Wasserstein barycenter of the Gaussians assigned to it: the single Gaussian closest on aver
    
[^19]: 多智能体系统中的价值锚定强化学习

    Value Anchored Reinforcement Learning in Many-Agent Systems

    [https://arxiv.org/abs/2612.37546](https://arxiv.org/abs/2612.37546)

    提出了VAME方法，通过粒子滤波跟踪联合动作的潜在表示并利用奖励聚合矩进行估计校正，从而放宽了平均场强化学习对智能体同质性和平均场可观测性的假设。

    

    平均场强化学习及其变体一直是多智能体系统中可扩展学习的基础。我们注意到该方法存在内在假设：智能体对联合动作空间的知识是同质的，且智能体能够观察到平均场分布。我们提出了一种截然不同的方法——基于主方程的联合动作价值锚定建模（VAME），该方法放宽了上述假设。VAME智能体不直接观察或估计其他智能体的动作或平均场，而是通过粒子滤波来估计和跟踪联合动作的潜在表示。为了校正这一估计，VAME利用动作与奖励之间的相关性；智能体观察多智能体系统（MAS）奖励的聚合矩（均值和方差）而非联合动作，这无需同质性假设。我们定义了一个与VAME相关的解概念——矩匹配纳什均衡（MMNE），并进行了理论证明。

    arXiv:2612.37546v1 Announce Type: cross  Abstract: Mean-field RL and its variants have served as a foundation for scalable learning in many-agent systems. We note this approach has built-in assumptions of homogeneity (in the agents' knowledge of the joint action space) and that agents are able to observe the mean-field distribution. We propose a radically different approach--Value Anchored Master Equation-based modeling of joint actions (VAME)--that relaxes these assumptions. Instead of observing/estimating other agents' actions or the mean-fields directly, VAME agents estimate and track a latent representation of joint actions via particle filtering. To correct this estimation, VAME leverages the correlation between actions and rewards; agents observe the aggregate moments (mean and variance) of the MAS' rewards instead of joint actions, which does not require an assumption of homogeneity. We define a VAME-relevant solution concept--the moment matched Nash equilibrium (MMNE)--and prov
    
[^20]: Basil 1B：以资源高效训练构建推理扩散语言模型

    Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training

    [https://arxiv.org/abs/2612.37545](https://arxiv.org/abs/2612.37545)

    Basil 1B是一个仅用约2×10²¹ FLOPs高效训练的十亿参数推理扩散语言模型，通过块内均匀扩散、中层循环transformer和领域专家合并等技术，在推理基准上可比肩计算量高出55至185倍的更大模型。

    

    我们提出了Basil 1B，一个从零开始训练的十亿参数块扩散语言模型，能够对数学、代码和科学进行推理。预训练和微调仅使用了约890亿个token和单节点上1500个H200 GPU小时，整个流程（包括强化学习在内）约消耗2×10²¹ FLOPs，远低于我们估计的对比模型所需计算量。Basil在32个token的块内采用均匀状态扩散，使用中层循环的扩散transformer，并在去噪步骤之间应用自条件机制。在监督微调之后，我们用强化学习对其进行后训练，训练了三个领域专家模型并将其合并，同时对每次合并的更新进行重新缩放，以确保总和不会破坏模型。在四个推理基准上，Basil与使用55到185倍计算量训练的1.7B到8B参数扩散模型表现相当，并优于同尺寸的自回归模型。自推测解码器……（原文在此处截断）

    arXiv:2612.37545v1 Announce Type: new  Abstract: We present Basil 1B, a one-billion-parameter block diffusion language model trained from scratch to reason about mathematics, code and science. Pretraining and fine-tuning used about 89B tokens and 1,500 H200 GPU-hours on a single node, and the whole pipeline, reinforcement learning included, about $2\times10^{21}$ FLOPs, far less than we estimate for the models we compare with. Basil uses uniform-state diffusion inside blocks of 32 tokens, a diffusion transformer whose middle layers are looped, and self-conditioning between denoising passes. After supervised fine-tuning, we post-train it with reinforcement learning, train three domain experts and merge them, rescaling each merged update so that the sum does not break the model. On four reasoning benchmarks, Basil matches diffusion models of 1.7B to 8B parameters trained with 55 to 185 times more compute, and outperforms autoregressive models of its size. Self-speculative decoders and a 
    
[^21]: GroupIndex：通过学习的跨查询索引加速稀疏注意力

    GroupIndex: Accelerating Sparse Attention via Learned Cross-Query Indexing

    [https://arxiv.org/abs/2612.37542](https://arxiv.org/abs/2612.37542)

    提出GroupIndex，通过学习的跨查询共享索引扫描来加速稀疏注意力，以捕捉键在查询组内的最大相关性（而非对查询取平均）的方式解决组规模增大时的精度损失问题。

    

    DeepSeek稀疏注意力（DSA）在每个查询中仅关注少量键，但其索引器仍需为每个查询扫描整个前缀。这种扫描可能成为长上下文预填充阶段的主要开销。跨层复用选择结果或激活更少的索引器头部，其加速效果分别受限于层数或头部数量；过滤键块的方法则以摘要分辨率换取召回率。而在相邻查询之间共享扫描则没有这种固定的架构限制：组的大小可以随查询相似度和上下文长度灵活变化。然而，现有方法对每个组内的查询取平均，导致随着组规模增大而损失精度。我们证明这一限制源于表示方式而非容量问题。共享扫描必须保留组内任何成员所选中的每个键，这要求捕捉每个键在所有查询中的最大相关性，而对查询取平均会稀释来自单个成员的信号。我们提出GroupIndex，它训练一个代理（Surrogate）模型……

    arXiv:2612.37542v1 Announce Type: cross  Abstract: DeepSeek Sparse Attention (DSA) attends to only a few keys per query, but its indexer still scans the entire prefix for every query. This scan can dominate long-context prefill. Reusing selections across layers or activating fewer indexer heads offers speedups bounded by the number of layers or heads, respectively. Filtering key blocks trades summary resolution for recall. Sharing a scan across neighboring queries has no such fixed architectural limit: the group size can vary with query similarity and context length. Yet existing methods average queries within each group and lose accuracy as groups grow. We show that this limitation stems from representation rather than capacity. A shared scan must retain every key selected by any group member. This calls for capturing the maximum relevance of each key across queries, whereas averaging queries dilutes the signal from individual members. We introduce GroupIndex, which trains a Surrogate
    
[^22]: 具有多对数遗憾的稀疏量子线性老虎机

    Sparse Quantum Linear Bandits with Polylogarithmic Regret

    [https://arxiv.org/abs/2612.37509](https://arxiv.org/abs/2612.37509)

    该论文提出利用量子均值估计（QME）构建群测试算法，在量子奖励访问的稀疏线性老虎机中实现了随时间范围 $T$ 多对数增长的期望遗憾界，相比经典方法将查询复杂度从平方级降低到线性级。

    

    我们研究在量子奖励访问下的稀疏线性老虎机问题，其中未知参数为 $s$-稀疏的 $\theta\in\mathbb{R}^d$，学习者通过编码奖励分布的预言机来查询动作。对于方差至多为 $\sigma^2$ 的奖励，量子均值估计（QME）只需 $\widetilde{O}(\sigma/\varepsilon)$ 次预言机查询即可将奖励均值估计到精度 $\varepsilon$，而经典估计需要 $\widetilde{O}(\sigma^2/\varepsilon^2)$ 个样本。我们研究这种查询复杂度的降低如何转化为稀疏线性老虎机的遗憾界。我们的算法在连续的各个阶段中使用基于 QME 的群测试来定位非零坐标，同时不断改进当前动作以保持较小的遗憾。这使得期望遗憾随时间范围 $T$ 呈多对数增长。在 $[-1,1]^d$ 上，遗憾为 $\widetilde{O}((s^2\sigma+s\|\theta\|_1)\log(2d) \mathrm{polylog} T)$，具有多对数依赖关系。

    arXiv:2612.37509v1 Announce Type: new  Abstract: We study sparse linear bandits with an unknown $s$-sparse parameter $\theta\in\mathbb{R}^d$ under quantum reward access, where the learner queries actions through oracles that encode reward distributions. For rewards with variance at most $\sigma^2$, quantum mean estimation (QME) estimates a reward mean to accuracy $\varepsilon$ using $\widetilde{O}(\sigma/\varepsilon)$ oracle queries, compared with $\widetilde{O}(\sigma^2/\varepsilon^2)$ samples for classical estimation. We study how this reduction in query complexity translates into regret bounds for sparse linear bandits. Our algorithms use QME-based group tests to locate nonzero coordinates over successive phases while continually refining the current action to keep regret small. This yields expected regret that grows polylogarithmically in the horizon $T$. On $[-1,1]^d$, the regret is $\widetilde{O}((s^2\sigma+s\|\theta\|_1)\log(2d) \mathrm{polylog} T)$, with polylogarithmic depende
    
[^23]: 哪些权重应当改变，改变多少？基于语言智能体的机器遗忘

    Which Weights Should Change, and by How Much? Machine Unlearning with Language Agents

    [https://arxiv.org/abs/2612.37502](https://arxiv.org/abs/2612.37502)

    该论文以机器遗忘为实验场景，首次系统研究语言智能体在权重空间编程中如何确定干预强度，即智能体能否根据关联剩余的证据精确调节权重编辑的幅度，并以重训练作为行为参照。

    

    当语言智能体识别出相关权重后，它能在多大程度上精确控制一个已学习的关联？在权重空间编程（WSP）中，语言智能体通过检查并直接修改神经网络参数来改变其行为。尽管识别应改变哪些权重是这一过程的核心，但关于智能体如何确定干预的强度，目前所知甚少。机器遗忘为研究这一问题提供了天然的实验场景，因为移除某些训练样本的影响可能需要保留由其他样本支撑的关联。通过对同一网络提出不同的移除请求，我们可以考察智能体如何根据该关联剩余的证据来调整其编辑幅度，并以在保留数据上重新训练作为行为参照。我们训练了六个小型MNIST分类器，将手写数字“3”上的视觉模式与标签“8”建立关联，并要求四个开源权重的语言模型移除这一关联（原文摘要在此处截断）。

    arXiv:2612.37502v1 Announce Type: new  Abstract: How precisely can a language agent control a learned association once it has identified the relevant weights? In weight-space programming (WSP), language agents inspect and directly modify the parameters of neural networks to alter their behavior. While identifying which weights to change is central to this process, less is known about how agents determine the strength of an intervention. Machine unlearning offers a natural setting for studying this question, since removing the influence of some training examples may require preserving an association supported by others. By varying the removal request for the same network, we can examine how agents adapt their edits to the evidence that remains for the association, using retraining on the retained data as a behavioral reference. We trained six small MNIST classifiers to associate a visual pattern on handwritten threes with the label eight and asked four open-weight language models to rem
    
[^24]: 基于可编辑历史滚动扩散模型的顺序数据同化

    Sequential Data Assimilation using Rolling Diffusion Models with Editable History

    [https://arxiv.org/abs/2612.37501](https://arxiv.org/abs/2612.37501)

    该论文提出了滚动扩散数据同化方法，通过观测引导去噪过程实现顺序数据同化，并引入可编辑历史块架构，使模型能在新观测到来时修订过去的帧，从而解决了经典滤波方法在非高斯动力学下的局限性。

    

    数据同化（DA）将动力学模型与观测相结合，以估计复杂系统的隐藏状态。经典方法如集成卡尔曼滤波在高度非高斯动力学下表现不佳，而现有的基于扩散的方法要么是固定窗口的平滑器，要么是易产生偏差的在线滤波器。我们提出了滚动扩散数据同化，它使用滚动扩散模型进行预测，并通过观测引导去噪过程来顺序地同化数据。此外，我们提出了一种新的具有可编辑历史块的滚动扩散架构，能够在新观测到来时修订过去的帧。对于具有精确条件去噪的理想化版本，我们的分析确定了极限窗口后验，并在强混合条件下给出了其与完整滤波分布之间差异的界限。在从低维混沌动力学到高维系统的一系列非线性动力系统上……

    arXiv:2612.37501v1 Announce Type: new  Abstract: Data assimilation (DA) combines dynamical models with observations to estimate the hidden states of complex systems. Classical methods such as the ensemble Kalman filter struggle under highly non-Gaussian dynamics, while existing diffusion-based approaches are either fixed-window smoothers or bias-prone online filters. We introduce Rolling Diffusion Data Assimilation (RDA), which uses rolling diffusion models for forecasting, and assimilating data sequentially by guiding the denoising process with observations. Additionally, we propose a new rolling diffusion architecture with editable history blocks that can revise past frames as new observations arrive. For an idealized version with exact conditional denoising, our analysis identifies the limiting window posterior and bounds its discrepancy from the full filtering distribution under strong mixing. Across a range of nonlinear dynamical systems, from low-dimensional chaotic dynamics to h
    
[^25]: 无严格可行性假设下线性约束马尔可夫决策过程中强遗憾与强违约的平方根界

    Square-Root Bounds for Strong Regret and Violation in Linear CMDPs without Strict Feasibility

    [https://arxiv.org/abs/2612.37497](https://arxiv.org/abs/2612.37497)

    本文在无严格可行性假设、效用目标可达最优的线性约束马尔可夫决策过程中，通过价格搜索机制和基于观测特征的局部基价值估计方法，提出了一个多项式时间算法，以高概率同时将强遗憾与强约束违约控制在 $\widetilde{O}(d^{5/2}H^2\sqrt{K})$ 的平方根级界。

    

    我们研究线性约束马尔可夫决策过程（CMDP）中的在线学习问题，其中效用目标可以等于最大可达效用。我们对强遗憾和强约束违约给出了界，这两种度量在每一集（episode）中分别统计奖励和效用的不足量。在每集仅观测一条轨迹的设置下，我们的算法以高概率同时对所有集数 K 实现两项指标均为 $\widetilde{O}(d^{5/2}H^2\sqrt{K})$ 的界，其中 $d$ 是特征维度，$H$ 是时域长度。我们利用价格搜索在求和之前分别控制两类不足量。在价值估计方面，我们从观测到的特征构造局部基，并证明在自适应采样下每个阶段仅需 $\widetilde{O}(d^2)$ 次基变换。由此，我们在符号测度转移模型下得到了一个多项式时间算法，且无需额外的算子范数假设。

    arXiv:2612.37497v1 Announce Type: new  Abstract: We study online learning in linear constrained Markov decision processes when the utility target can equal the largest attainable utility. We bound strong regret and strong constraint violation, which count reward and utility shortfalls separately in each episode. With one observed trajectory per episode, our algorithm achieves $\widetilde{O}(d^{5/2}H^2\sqrt{K})$ for both criteria with high probability, simultaneously over all episode counts $K$, where $d$ is the feature dimension and $H$ the horizon. We use a price search to control both shortfalls before summation. For value estimation we construct local bases from observed features and prove that each stage needs only $\widetilde{O}(d^2)$ basis changes under adaptive sampling. This yields a polynomial-time algorithm under the signed-measure transition model without an additional operator norm assumption.
    
[^26]: 将图神经老虎机扩展至百万分子虚拟筛选

    Scaling Graph Neural Bandits to Million-Molecule Virtual Screening

    [https://arxiv.org/abs/2612.37496](https://arxiv.org/abs/2612.37496)

    ScaleGNN-PE 通过参数空间压缩（热启动微调复用模型参数）与图域压缩（无矩阵主元Cholesky分解选取代表点替代全池扫描）两种互补技术，将具有理论保证的图神经分阶段消除老虎机算法扩展到了百万分子规模的虚拟筛选。

    

    分子天然可以用图来表示，这使得图神经网络非常适合虚拟筛选任务。然而，将图老虎机（graph-bandit）方法扩展到数百万分子的规模在计算上仍然充满挑战。图神经网络分阶段消除算法（GNN-PE）虽然具有理论基础，但它需要反复重新训练模型，并重新扫描整个候选池以进行基于不确定性的探索和基于置信度的消除。我们提出了 ScaleGNN-PE，通过两种互补的压缩技术，使分阶段消除图老虎机方法在大规模场景下变得切实可行。参数空间压缩通过热启动微调在各回合（episode）之间复用模型参数，并可通过可选的参数高效适配来减少不确定性特征的存储开销。图域压缩则用通过无矩阵主元Cholesky分解选出的代表点来替代穷尽式的候选池扫描。两者结合，在保留 GNN-PE 分阶段“探索—消除”结构的同时……

    arXiv:2612.37496v1 Announce Type: new  Abstract: Molecules are naturally represented as graphs, making graph neural networks well suited for virtual screening. However, scaling graph-bandit methods to millions of molecules remains computationally challenging. Graph neural network phased elimination (GNN-PE) is theoretically grounded but repeatedly retrains its model and rescans the entire candidate pool for uncertainty-based exploration and confidence-based elimination. We introduce ScaleGNN-PE, which makes phased-elimination graph bandits practical at scale through two complementary compressions. Parameter-space compression reuses model parameters across episodes through warm-start fine-tuning, with optional parameter-efficient adaptation to reduce uncertainty-feature storage. Graph-domain compression replaces exhaustive pool scans with representatives selected via matrix-free pivoted Cholesky factorization. Together, they preserve GNN-PE's phased exploration--elimination structure wh
    
[^27]: 当场抓获密谋者：训练在线监测器以检测隐蔽的不对齐行为

    Catching Schemers in the Act: Training Online Monitors to Detect Covert Misalignment

    [https://arxiv.org/abs/2612.37493](https://arxiv.org/abs/2612.37493)

    该论文提出训练在线黑盒、仅基于动作的开源监测器，在LLM智能体轨迹展开过程中实时检测隐蔽的密谋行为，并引入逐步标签流水线与及时性指标，其训练的监测器在成本-性能和延迟-性能曲线上达到帕累托最优，训练后的Qwen3.8-27B以14倍优势超越GPT-5.6 Sol。

    

    随着大语言模型（LLM）智能体在更少监督下工作更长的时间，对其的监督越来越依赖于监测器来检测密谋行为。先前的工作通常采用在轨迹完成后才异步运行的密谋监测器，而此时危害可能已不可逆转。我们构建了在线的、黑盒式的、仅基于动作的监测器，可以在轨迹展开的过程中对其进行实时评估。为此，我们构建了一个流水线，用逐步标签来扩充数据集，并引入了“及时性”指标——只有在危害仍可被阻止时才对一次标记给予加分。此外，在线监测器必须准确、廉价且快速：通过提示驱动的最前沿模型监测器检测效果好，但成本高且速度慢，而较小的提示模型虽然廉价，却会遗漏关键信息。我们训练了开源权重的监测器，其中多个在成本-性能和延迟-性能曲线上均达到了帕累托最优。在我们的近似评估方法下，我们训练的 Qwen3.8-27B 以 14 倍（的优势）超越 GPT-5.6 Sol（注：摘要原文在此处被截断）。

    arXiv:2612.37493v1 Announce Type: new  Abstract: As LLM agents work longer with less supervision, oversight increasingly depends on monitors to detect scheming. Prior work typically employs scheming monitors that run asynchronously after the trajectory has completed, at which point harm may be irreversible. We build online black-box, action-only monitors that assess trajectories as they unfold. For this purpose, we construct a pipeline to augment datasets with per-step labels, and introduce timely metrics that credit a flag only while the harm can still be averted. Additionally, an online monitor must be accurate, cheap, and fast: prompted frontier monitors detect well but are costly and slow, while smaller prompted models are cheap but miss critical information. We train open-weight monitors, several of which are Pareto-optimal on both cost-performance and latency-performance curves. Under our approximate evaluation method, our trained Qwen3.8-27B outperforms GPT-5.6 Sol at $14\times$
    
[^28]: 面向蛋白质的非参数扩散模型

    Non-parametric diffusion models for proteins

    [https://arxiv.org/abs/2612.37480](https://arxiv.org/abs/2612.37480)

    OracleDiff是一种无需训练的蛋白质扩散模型，通过从已知蛋白质中检索并平均片段来构建近似去噪器，能够生成可设计、新颖且多样的蛋白质主链，并无需重新训练即可扩展到基序支架、新拓扑生成和全原子设计等任务。

    

    大多数现代生成式蛋白质设计方法都依赖于神经网络。那么，新的蛋白质能否直接从数据中生成呢？扩散模型为非参数生成提供了一个天然的框架：蛋白质中反复出现的局部几何结构可以在不复制训练结构的情况下，跨尺度地引导去噪过程。我们提出了OracleDiff，这是一族蛋白质扩散模型，它从已知结构出发构建一个近似去噪器。在每一步中，OracleDiff从互不相关的蛋白质中检索片段并将其平均，以组装出新的结构。无需任何训练，OracleDiff即可生成可设计、新颖且多样的主链，其性能可与经过训练的模型相媲美，同时在CPU上采样一条蛋白质链只需几秒钟。同一框架无需重新训练即可扩展到基序支架设计、从草图生成未见过的拓扑结构，以及全原子的序列与侧链设计。显式检索还能产生近似的似然值和能量，用于对结构与序列进行排序。

    arXiv:2612.37480v1 Announce Type: new  Abstract: Most modern generative protein design methods rely on neural networks. Can new proteins instead be generated directly from data? Diffusion models offer a natural setting for non-parametric generation: recurring local geometry in proteins can guide denoising across scales without copying training structures. We introduce OracleDiff, a family of protein diffusion models that constructs an approximate denoiser from known structures. At each step, OracleDiff retrieves and averages fragments across unrelated proteins to assemble new structures. Without training, OracleDiff generates designable, novel, and diverse backbones competitive with trained models, while sampling a chain takes seconds on a CPU. The same framework extends without retraining to motif scaffolding, unseen topologies from sketches, and all-atom sequence and side-chain design. Explicit retrieval also yields approximate likelihoods and energies for ranking structures and sequ
    
[^29]: 可见性模式作为因果表征学习中可辨识性的来源

    Visibility Patterns as a Source of Identifiability in Causal Representation Learning

    [https://arxiv.org/abs/2612.37461](https://arxiv.org/abs/2612.37461)

    该论文证明部分观测的“可见性模式”（即哪些因素被同时测量）可以成为可辨识性的来源，使得非线性系统中的因果因素即便测量频率不变也能被逐一辨识，并提出先用配对观测对坐标分组、再用一步预测误差确定组内坐标轴的方法。

    

    部分可观测性会使系统当前状态的估计变得更加困难。然而，部分观测的模式可以帮助识别构成该状态的因果因素。我们证明，改变哪些因素被一起测量，可以使这些因素被逐一辨识，即使每个因素的测量频率与之前相同。我们研究了一类非线性系统，其中每个通道测量一组已知的因素子集。这些通道有时会覆盖完整状态，且噪声项在给定其尺度的情况下是相互独立的高斯分布。我们精确刻画了哪些坐标变换能够保持两个连续记录的分布。经过归一化后，当且仅当相同的通道测量某些因素、且它们在每个步骤的噪声方差一致时，这些因素才能在同一个组内自由旋转。我们的方法首先使用配对观测对坐标进行分组，然后利用一步预测误差来选择每个组内的坐标轴。在 Crossing-R 中，我们……（摘要在此处被截断）

    arXiv:2612.37461v1 Announce Type: cross  Abstract: Partial observability can make a system's current state harder to estimate. Yet the pattern of partial observations can help identify the causal factors that make up that state. We show that changing which factors are measured together can make them individually identifiable even when each factor is measured just as often as before. We study a class of nonlinear systems in which each channel measures a known subset of factors. The channels sometimes cover the full state, and the noise terms are independent Gaussians given their scales. We characterize exactly which changes of coordinates preserve the distribution of two consecutive records. After normalization, factors can rotate freely within a group precisely when the same channels measure them and their noise variances agree at each step. Our method groups coordinates using paired observations, then uses one-step prediction errors to choose axes within each group. In Crossing-R, we 
    
[^30]: 基于对偶性的全变差最小化神经热启动方法

    Duality-Based Neural Warm Starts for TV-Minimization

    [https://arxiv.org/abs/2612.37449](https://arxiv.org/abs/2612.37449)

    本文提出一种基于对偶理论的原始-对偶图神经网络，为非光滑全变差最小化问题生成可行的热启动，无需参考解即可训练，并通过离散强对偶性证明原始-对偶间隙能够约束半光滑牛顿法的初始残差。

    

    本文为非光滑全变差（TV）最小化问题构造了原始-对偶神经热启动。一种基于边的原始-对偶图神经网络在Crouzeix--Raviart/Raviart--Thomas有限元空间中预测可容许的原始-对偶对，其中可行性映射在对偶通量保持法向连续性的同时，确保其单元平均值的范数不超过一。利用离散强对偶性，我们证明非正则化的离散原始-对偶间隙等于原始能量误差与对偶能量误差之和，该结论在逐点意义和期望意义下均成立。我们通过最小化归一化间隙的经验均值来训练该基于边的原始-对偶图神经网络，无需参考解。对于Huber正则化问题，我们将基于邻近算子的半光滑牛顿（SSN）方法初始残差的平方L2范数以非正则化原始-对偶间隙和Huber参数为上界进行约束，并具有网格无关的……

    arXiv:2612.37449v1 Announce Type: new  Abstract: In this paper, we construct primal-dual neural warm starts for the nonsmooth total variation (TV) minimization problem. An edge-based primal-dual graph neural network predicts admissible primal-dual pairs in the Crouzeix--Raviart/Raviart--Thomas finite element spaces, where a feasibility map preserves normal continuity of the dual flux while ensuring that its element-wise averages have norm at most one. Using discrete strong duality, we show that the unregularized discrete primal-dual gap equals the sum of the primal and dual energy errors, both pointwise and in expectation. We train the edge-based primal-dual graph neural network without reference solutions by minimizing the empirical mean of the normalized gaps.   For the Huber-regularized problem, we bound the squared $L^2$-norm of the initial residual of a prox-based semi-smooth Newton (SSN) method by the unregularized primal-dual gap and the Huber parameter, with a mesh-independent 
    
[^31]: 泛函不等式下的串行采样指数

    The Serial Sampling Exponent under Functional Inequalities

    [https://arxiv.org/abs/2612.37448](https://arxiv.org/abs/2612.37448)

    本文证明了在强对数凹性、对数Sobolev不等式或带温启动的Poincaré不等式条件下，通过串行得分查询采样光滑密度的极小极大代价为exp((log d)^{1/2+o(1)})，并给出了匹配的上下界，甚至涵盖具有指数多局部极小值的非凸分布情形。

    

    在总变差误差为1/10且条件数固定的条件下，在强对数凹性、对数Sobolev不等式或带温启动的Poincaré不等式条件下，采样光滑密度的极小极大代价为exp((log d)^{1/2+o(1)})次串行得分查询。确定性上界与期望预算下对应的指数相匹配。该下界允许查询势能值，并允许从未知温分布中一次性免费抽取超多项数量级的样本。当查询次数低于我们的界限时，极小极大误差收敛于返回单个样本的尖锐最坏情形误差。所构造的非凸例子在典型点处具有指数多个局部极小值，且在正比例数量的方向上存在负曲率。针对高斯导数观测的迹估计给出了空间递归结构，即使查询点发生重合时依然成立。通过联合高斯倾斜处理了所有可能的初始点。我们还证明，若指定常数温高斯提议分布，则可实现与维度无关的采样，其势能

    arXiv:2612.37448v1 Announce Type: new  Abstract: At total variation error 1/10 and fixed conditioning, the minimax cost of sampling a smooth density is exp((log d)^{1/2+o(1)}) serial score queries under strong log-concavity, a log-Sobolev inequality, or a Poincare inequality with a warm start. The deterministic upper bound matches the exponent for expected budgets. The lower bound permits potential values and a superpolynomial batch of free draws from an unknown warm law. Below our query bound, the minimax error converges to the sharp worst-case error of returning one draw. The nonconvex examples have exponentially many local minima and negative curvature in a positive fraction of directions at typical points. A trace estimate for Gaussian derivative observations gives a spatial recursion even when queries coalesce. A joint Gaussian tilt accounts for all initial points. We also show that specifying a constant-warm Gaussian proposal permits dimension-independent sampling with potential 
    
[^32]: BioSerenity-H1：基于熵的深度聚类预训练脑电图基础模型

    BioSerenity-H1: Pretraining EEG Foundation Models with Entropy-Based Deep Clustering

    [https://arxiv.org/abs/2612.37439](https://arxiv.org/abs/2612.37439)

    BioSerenity-H1 通过在掩码重建基础上引入基于熵的聚类正则化损失，在多达 36,000 小时脑电图数据上预训练了四种规模的基础模型，以极小的计算成本显式塑造并提升了嵌入空间的结构与有效秩。

    

    在大规模脑电图（EEG）语料库上进行无标签预训练的基础模型，有望获得可迁移至临床任务的表示，而临床任务中标注的记录十分稀缺。大多数此类模型采用掩码重建进行预训练，这种方式对其嵌入空间的结构没有显式的控制能力。我们提出了 BioSerenity-H1，一个脑电图基础模型系列，它在掩码重建的基础上增加了基于熵的嵌入聚类正则化项。该聚类损失将每个嵌入视为聚类分配的 logits，降低每个分配的熵，同时提高其批内均值的熵。我们在多达 36,000 小时的临床与睡眠脑电图数据上预训练了四种规模的模型（参数量从 710 万到 1.092 亿）。我们将聚类损失与有效秩正则化项以及仅用重建的方法进行了对比。两种正则化项都能以仅为百分之几的额外计算成本提升嵌入的有效秩。聚类损失将嵌入空间重组为……（原文摘要在此处截断）

    arXiv:2612.37439v1 Announce Type: cross  Abstract: Foundation models pretrained without labels on large EEG corpora promise representations that transfer to clinical tasks, where labeled recordings are scarce. Most of them are pretrained by masked reconstruction, which gives no explicit control over the structure of their embedding space. We introduce BioSerenity-H1, a family of EEG foundation models that adds an entropy-based clustering regularizer of the embeddings to masked reconstruction. The clustering loss treats each embedding as cluster assignment logits. It lowers the entropy of each assignment and raises the entropy of their batch mean. We pretrain four model sizes, from 7.1M to 109.2M parameters, on up to 36k hours of clinical and sleep EEG. The clustering loss is compared with an effective-rank regularizer and with reconstruction alone. Both regularizers raise the effective rank for a few percent of the compute cost. The clustering loss reorganizes the embedding space into 
    
[^33]: 超越平滑度-召回悖论：面向长上下文Transformer的双模式可组合NTK记忆

    Beyond the Smoothness-Recall Paradox: Dual-Regime Composable NTK Memory for Long-Context Transformers

    [https://arxiv.org/abs/2612.37426](https://arxiv.org/abs/2612.37426)

    该论文提出了一种无需训练的闭式双模式可组合NTK记忆算子Duo-NTK，解决了长上下文Transformer中静态NTK前缀算子固有的平滑度-召回悖论，在实现O(1)内存推理的同时保持事实检索能力。

    

    将长前缀键值（KV）缓存压缩为紧凑的参数化算子有望实现O(1)内存推理，正如NTK-Attention（Liang等人，2025）最近所提出的框架。然而，将静态神经正切核（NTK）前缀算子扩展至事实检索和多跳推理任务时，暴露出一个根本性的平滑度-召回悖论：当前缀长度M增长时，秩为D_eff的静态算子在弥散查询上可实现1 - O(1/M)的输出余弦相似度，但在尖锐的逐字查找任务上却产生不可约的Ω((1 - D_eff/M)Var(V))均方误差，导致密钥召回率崩溃至0%。此外，在旋转位置嵌入（RoPE）下，token池化无法与SO(2)^{d/2}旋转操作交换，从而引发查询-位置协变量偏移，以及池化键之间的高频Dirichlet核相互抵消问题。我们通过推导Duo-NTK来解决这些病态问题，这是一种无需训练、闭式解的双模式可组合（摘要在此处截断）

    arXiv:2612.37426v1 Announce Type: new  Abstract: Compressing long prefix key-value (KV) caches into compact parametric operators promises $O(1)$-memory inference, as recently formulated by NTK-Attention (Liang et al., 2025). However, scaling static Neural Tangent Kernel (NTK) prefix operators to factual retrieval and multi-hop reasoning exposes a fundamental Smoothness---Recall Paradox: a rank-$D_{\mathrm{eff}}$ static operator achieves $1 - O(1/M)$ output cosine similarity on diffuse queries as prefix length $M$ grows, yet incurs an irreducible $\Omega((1 - D_{\mathrm{eff}}/M)\mathrm{Var}(V))$ mean-squared error on sharp verbatim lookup, collapsing passkey recall to 0%. Further, under Rotary Position Embeddings (RoPE), token pooling fails to commute with $SO(2)^{d/2}$ rotations, inducing query-position covariate shift and high-frequency Dirichlet kernel cancellation across pooled keys.   We resolve these pathologies by deriving Duo-NTK, a training-free, closed-form dual-regime composa
    
[^34]: 面向训练后量化的两遍轨迹校准方法

    Two-pass Trajectory Calibration for Post-training Quantization

    [https://arxiv.org/abs/2612.37417](https://arxiv.org/abs/2612.37417)

    提出2PTC方法，通过第一遍运行量化引擎记录舍入误差补偿引起的权重偏移轨迹、第二遍据此重新拟合码本，从而校正训练后量化中码本与实际舍入轨迹之间的不匹配，且不增加内存开销并保持推理不变。

    

    在训练后量化（PTQ）中，学习得到的逐行码本通常在误差补偿引擎（如GPTQ或LDLQ）所起始的权重上仅拟合一次。然而，该引擎并不直接对这些原始权重进行舍入：每当一列被舍入后，其余各列都会被更新以补偿其舍入误差。因此，当后续列被舍入时，其数值已经因之前所有列的补偿作用而发生了偏移。我们将这一系列偏移后的数值称为该层的轨迹。我们提出两遍轨迹校准（2PTC），这是一种即插即用的校正方法，旨在解决码本拟合所用的静态权重与引擎实际舍入的偏移轨迹之间的不匹配问题：先运行一次引擎以记录轨迹，然后在其上重新拟合码本，再使用重新拟合后的网格在相同的起始权重上运行同一引擎。2PTC仅存储一个相同内存大小的码本，且保持推理过程不变。

    arXiv:2612.37417v1 Announce Type: new  Abstract: In post-training quantization (PTQ), learned per-row codebooks are typically fitted once on the weights where an error compensation engine such as GPTQ or LDLQ starts from. The engine, however, does not round those weights: after each column is rounded, the remaining columns are updated to compensate for its rounding error. By the time a later column is rounded, its values have therefore already been shifted by the compensation from every column rounded before it. We call this sequence of shifted values the layer's trajectory. We propose 2-Pass Trajectory Calibration (2PTC), a drop-in correction for the mismatch between the static weights a codebook is fit on and the shifted trajectory the engine actually rounds: run the engine once to record the trajectory, refit the codebook on it, and rerun the same engine on the same starting weights with the refitted grid. 2PTC stores a single codebook of the same memory size and leaves inference un
    
[^35]: PINT-JEPA：用于科学预报的时空物理信息联合嵌入预测架构

    PINT-JEPA: Spatiotemporal Physics-Informed Joint-Embedding Predictive Architectures for Scientific Forecasting

    [https://arxiv.org/abs/2612.37399](https://arxiv.org/abs/2612.37399)

    PINT-JEPA将联合嵌入预测架构与物理信息神经时间序列模型相结合，通过潜在空间预测学习和微分方程正则化，同时捕捉空间依赖与时间演化，实现高效且物理一致的科学时空预报。

    

    对复杂时空现象进行准确且物理一致的预报，仍然是科学人工智能领域的一项根本性挑战。尽管物理信息学习能够将领域特定知识融入预测模型，但在保持计算效率的同时，将时间物理约束扩展到高维空间场仍具有挑战性。我们提出了PINT-JEPA，这是一种时空物理信息学习框架，它通过联合嵌入预测架构（JEPA）对物理信息神经时间序列模型（PINT）进行了扩展。与主要建模时间动力学的原始PINT框架不同，PINT-JEPA通过物理信息的潜在预测学习，联合捕捉空间依赖关系和时间演化。该框架集成了潜在空间预测、轻量级物理状态解码，以及由常微分方程和偏微分方程导出的正则化。

    arXiv:2612.37399v1 Announce Type: new  Abstract: Accurate and physically consistent forecasting of complex spatiotemporal phenomena remains a fundamental challenge in artificial intelligence for science. Although physics-informed learning incorporates domain-specific knowledge into predictive models, extending temporal physical constraints to high-dimensional spatial fields while maintaining computational efficiency remains challenging.   We propose PINT-JEPA, a spatiotemporal physics-informed learning framework that extends Physics-Informed Neural Time Series Models (PINT) through Joint-Embedding Predictive Architectures (JEPA). Unlike the original PINT framework, which primarily models temporal dynamics, PINT-JEPA jointly captures spatial dependencies and temporal evolution through physics-informed latent predictive learning. The framework integrates latent-space prediction, lightweight physical-state decoding, and regularization derived from ordinary and partial differential equatio
    
[^36]: 面向Gromov–Wasserstein距离的距离剖面距离层级

    Distance Profile Distance Hierarchy for Gromov--Wasserstein

    [https://arxiv.org/abs/2612.37398](https://arxiv.org/abs/2612.37398)

    本文提出k阶距离剖面距离（DPD）层级，随阶数递增收敛于GW的双线性松弛并在条件负定度量下等于GW，其中2阶DPD本身即是度量且能给出GW的双向（上下）界。

    

    距离剖面距离（DPD）是Gromov–Wasserstein（GW）距离的一种可计算下界，但它在非同构的测度度量空间之间可能退化为零。本文引入了由高阶DPD构成的层级结构，其中k阶DPD比较的是从一个随机点到k个参考点的距离的联合分布律。对于紧致测度度量空间，该层级随k单调不减并收敛到GW的双线性松弛；当两个度量均为条件负定（如欧氏距离）时，该极限等于GW。2阶DPD在模去保测度等距的意义下已经是紧致测度度量空间上的一个度量，并且在质量增长条件下它还能给出GW的上界，从而实现对GW的双向比较。这些结果可推广到一般的核剖面，包括图上的热核。我们进一步比较了2阶DPD与GW的优化景观。

    arXiv:2612.37398v1 Announce Type: cross  Abstract: The distance profile distance (DPD) is a computable lower bound on the Gromov--Wasserstein (GW) distance, but it can vanish between non-isomorphic metric measure spaces. In this paper, we introduce a hierarchy of \emph{higher-order} DPDs, in which the order-$k$ DPD compares the joint law of the distances from a random point to $k$ reference points. For compact metric measure spaces, the hierarchy is nondecreasing in $k$ and converges to the bilinear relaxation of GW; the limit equals GW whenever both metrics are conditionally negative definite, as is the case for Euclidean distances. The order-2 DPD is already a metric on compact metric measure spaces modulo measure-preserving isometry, and under a mass growth condition it also bounds GW from above, yielding a two-sided comparison. These results extend to general kernel profiles, including heat kernels on graphs. We further compare the optimization landscapes of the order-2 DPD and GW 
    
[^37]: 通信如何塑造去中心化训练中的收敛性与泛化能力：一个特征学习的视角

    How Communication Shapes Convergence and Generalization in Decentralized Training: A Feature Learning Perspective

    [https://arxiv.org/abs/2612.37375](https://arxiv.org/abs/2612.37375)

    该论文首次从特征学习视角刻画了去中心化梯度下降中通信如何传播预测信号与样本噪声，并给出拓扑感知的泛化界，揭示了客户端在网络上的放置位置对泛化性能的影响。

    

    随着数据规模、模型规模和客户端数量的持续增长，去中心化学习已成为一种无需中央服务器的重要训练范式。尽管其实际意义重大，现有理论主要聚焦于优化和一致性（共识）问题，而泛化能力通常仅通过算法稳定性来研究。目前尚不清楚去中心化通信如何塑造神经网络中的特征学习，进而影响各个客户端模型的泛化表现。为填补这一空白，我们从特征学习的视角分析了两层卷积神经网络上的去中心化梯度下降。所推导出的信号系数与噪声系数的动态演化刻画了通信如何在客户端之间传播预测信号和样本特异性噪声。相应的拓扑感知量给出了早期泛化界，并揭示了仅凭图谱和特征相似性无法捕捉的客户端放置效应。

    arXiv:2612.37375v1 Announce Type: new  Abstract: As data, model, and client populations continue to grow, decentralized learning has emerged as an important paradigm for training without a central server. Despite its practical relevance, existing theory has largely focused on optimization and consensus, with generalization typically studied through algorithmic stability. It remains unclear how decentralized communication shapes feature learning in neural networks and, in turn, affects the generalization of individual client models. To fill this gap, we analyze decentralized gradient descent for two-layer convolutional neural networks from a feature learning perspective. The derived dynamics of signal and noise coefficients characterize how communication propagates predictive signals and sample-specific noise across clients. The corresponding topology-aware quantities yield early generalization bounds and reveal client-placement effects that graph spectra and feature similarity alone ca
    
[^38]: 打散、星形与阈值

    Shattering, Stars, and Thresholds

    [https://arxiv.org/abs/2612.37345](https://arxiv.org/abs/2612.37345)

    本文证明了任何 VC 维为 $d$、星形数为 $\mathfrak{s}$、阈值维为 $\mathfrak{t}$ 的有限二值概念类至多包含 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ 个概念，且该界的指数依赖无法改进，由此将 Sauer-Shelah-Perles 引理推广到无限域，等价于单侧有界 VC 维二部图的 Ramsey 定理，并确定 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$。

    

    我们证明，任何具有 VC 维 $d$、星形数 $\mathfrak{s}$ 和阈值维 $\mathfrak{t}$ 的有限二值概念类，其概念数量至多为 $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$，且指数中对 $d$ 的线性依赖无法改进。这三个参数分别与 PAC 学习、主动学习和在线学习相关联。在包含 $m$ 个点的域上，$\mathfrak{s}$ 和 $\mathfrak{t}$ 都至多为 $m$，因此我们恢复了 Sauer-Shelah-Perles 引理中的多项式增长。然而，我们的界更进一步：将该引理推广到无限域，并为具有更多结构的概念类给出了更好的界。我们的界等价于单侧具有有界 VC 维的二部图的一个 Ramsey 定理，从而改进了 Hons (2026) 的多项式界。此外，通过调整我们的证明技术，我们确定了 VC 维为 $d$ 的图的 Erdős-Hajnal 指数为 $\Theta(1/d)$，改进了此前……（摘要原文在此处截断）

    arXiv:2612.37345v1 Announce Type: new  Abstract: We prove that every finite binary concept class of VC dimension $d$, star number $\mathfrak{s}$, and threshold dimension $\mathfrak{t}$ has at most $(2+\mathfrak{s}+\mathfrak{t})^{O(d)}$ concepts, and that the linear dependence on $d$ in the exponent cannot be improved. These three parameters are tied to PAC, active, and online learning, respectively. On a domain of $m$ points, both $\mathfrak{s}$ and $\mathfrak{t}$ are at most $m$, so we recover the polynomial growth in the Sauer-Shelah-Perles Lemma. However, our bound goes further by extending the lemma to infinite domains and giving improved bounds for classes with more structure.   Our bound is equivalent to a Ramsey theorem for bipartite graphs of bounded VC dimension on one side, which sharpens the polynomial bound of Hons (2026). Moreover, by adapting our proof technique, we determine the Erd\H{o}s-Hajnal exponent of graphs of VC dimension $d$ to be $\Theta(1/d)$, improving the lo
    
[^39]: 面向图像垂直联邦学习的基础模型与自然基准：一次上传何时才足够？

    Foundation Models and Natural Benchmarks for Image Vertical Federated Learning: When Is One Upload Enough?

    [https://arxiv.org/abs/2612.37342](https://arxiv.org/abs/2612.37342)

    该论文整理了三个自然划分的图像垂直联邦学习基准，发现真实场景下各方互补性远低于合成划分，并证明各方仅上传一次公开基础模型冻结特征的FedOnce-FM优于所有不含基础编码器的主流VFL方法。

    

    很少有公开图像数据集是自然地在多方之间划分的，因此图像垂直联邦学习（VFL）方法大多在集中式数据集的合成划分上进行评估。这种合成划分可能使各方之间高度互补：在CIFAR-100上，四象限划分比单方使用冻结编码器时高出17至22个准确率百分点。我们从现有数据集整理出三个自然基准，其中各方持有对同一实体的不同观测（卫星重访影像、两个卫星传感器，以及每个皮肤病变的临床照片与皮肤镜照片）。在这些基准上，各方之间的互补性要低得多。我们在这些基准上将主要VFL方法与FedOnce-FM进行比较，后者中每一方仅需上传一次公开基础模型的冻结特征。在主要指标上，没有任何不含基础编码器的受测方法能胜过它；在VertiBench Satellite上，它比复现的分裂学习高出4.3个准确率百分点。对基础编码器进行适配……

    arXiv:2612.37342v1 Announce Type: new  Abstract: Few public image datasets are naturally partitioned across parties, so image vertical federated learning (VFL) methods are mostly evaluated on synthetic splits of centralized datasets. Such splits can make parties strongly complementary: on CIFAR-100, four quadrants give 17 to 22 accuracy points more than one with frozen encoders. We curate three natural benchmarks from existing datasets, in which parties hold different observations of each entity (satellite revisits, two satellite sensors, and a clinical and a dermoscopic photograph of each skin lesion). Their parties are far less complementary. On these benchmarks, we compare the main VFL methods with FedOnce-FM, in which each party uploads frozen features of a public foundation model once. No tested method without a foundation encoder beats it on the primary metric; on VertiBench Satellite, it leads the reproduced split learning by 4.3 accuracy points. Adapting the foundation encoder 
    
[^40]: SafeJev：迈向可扩展监控的问题条件化激活监控

    SafeJev: Toward Scalable Monitoring through Question-Conditioned Activation Monitoring

    [https://arxiv.org/abs/2612.37326](https://arxiv.org/abs/2612.37326)

    SafeJev-9B 通过对冻结语言模型的激活进行一次性压缩，并在压缩向量上对一批训练好的是非问题进行评分，实现了可扩展的多行为安全监控，在知识否认检测上大幅优于提示探针（AUROC 0.873 对 0.378），同时具备更少的脱靶警报和更快的评分速度。

    

    安全监控器可能需要检查同一对话中的多种行为，其中包括一些难以仅从回复中推断出的行为。SafeJev-9B 对冻结语言模型的激活进行一次性压缩，并在压缩后的向量上对一批训练好的是非问题进行评分。在 Llama-3.3-70B 上的六项检测任务中，其平均 AUROC 达到 0.768，而提示探针为 0.692。这一提升主要来自知识否认检测（0.873 对 0.378）。若排除该任务，两者平均值分别为 0.748 和 0.755，且 SafeJev-9B 在相关的强制选择任务上表现接近随机水平（0.541）。多层感知机头的平均值几乎与读取器持平（0.764），但十二个线性或神经分类器检查点中没有一个是知识否认检测上超过 0.75。在三个较小目标上达到 90% 测试召回率时，读取器比使用相同标签训练的线性探针产生更少的脱靶警报。同时为五个问题评分耗时 69.7 毫秒，相比之下为 320.9 毫秒。

    arXiv:2612.37326v1 Announce Type: new  Abstract: A safety monitor may need to check the same conversation for several behaviours, including some that are hard to infer from the reply alone. SafeJev-9B compresses a frozen language model's activations once and scores a batch of trained yes/no questions over the resulting vectors. Across six detection tasks on Llama-3.3-70B, it achieves a mean AUROC of 0.768 versus 0.692 for a prompted probe. The gain comes from detecting knowledge denial (0.873 versus 0.378). Without that task the means are 0.748 and 0.755, and SafeJev-9B performs near chance on the related forced-choice task (0.541). Multilayer perceptron heads nearly match the reader's mean (0.764), but none of twelve linear or neural classifier checkpoints exceeds 0.75 on knowledge denial. At 90% test recall on three smaller targets, the reader raises fewer off-target alarms than a linear probe trained with the same labels. Scoring five questions together takes 69.7 ms versus 320.9 ms
    
[^41]: 通过特征正则化与标签混淆防御部分标签后门攻击

    Defending Against Partial-Label Backdoor Attacks via Feature Regularization and Label Confusion

    [https://arxiv.org/abs/2612.37313](https://arxiv.org/abs/2612.37313)

    该论文揭示了现有的部分标签学习方法容易受到一种针对候选标签集的选择性后门攻击，并提出了特征正则化与标签混淆（FRLC）框架作为防御手段。

    

    部分标签学习（PLL）是一种重要的弱监督学习范式，它允许每个训练样本携带一组候选标签，其中只有一个为真实标签。在实践中，PLL 训练数据集通常从互联网上爬取获得，这使其不可避免地暴露于后门攻击的风险之下——攻击者可以通过恶意构造的触发器污染训练样本，从而操纵学习到的模型产生攻击者所期望的目标标签。在本文中，我们证明了现有的 PLL 方法容易受到一种简单的后门攻击方案的影响：攻击者在标签空间中确定目标类别，并选择性地污染那些候选标签集包含目标标签的样本。为了防御这种攻击，我们提出了一种新颖的特征正则化与标签混淆框架（FRLC）。具体而言，我们首先引入了一种平衡的分类一致性损失，以促进标签消歧。

    arXiv:2612.37313v1 Announce Type: new  Abstract: Partial-label learning (PLL) is an important weakly supervised learning paradigm that allows each training example to be equipped with a set of candidate labels where only one is the true label. In practice, the PLL training datasets are often crawled from the Internet, making them inevitably exposed to backdoor attacks, where adversaries can poison training samples with maliciously crafted triggers to manipulate the learned model to produce the adversary-desirable target label. In this paper, we show that existing PLL methods are vulnerable to a simple backdoor attack scheme, where adversaries determine the target class in the label space and selectively poison samples whose candidate label sets contain the target label. To defend against this attack, we propose a novel Feature Regularization and Label Confusion (FRLC) framework. Specifically, we first introduce a balanced classification-consistency loss that facilitates label disambigu
    
[^42]: 掩码扩散语言模型中何时阻断复制式修复代码？

    When Does Blocking a Copy Repair Code in Masked Diffusion Language Models?

    [https://arxiv.org/abs/2612.37294](https://arxiv.org/abs/2612.37294)

    本文针对掩码扩散语言模型的“复制式修复”行为建立了精确的切换阈值与紧致轨迹上界理论，并据此提出免调参的32次调用双位点回退策略，在MBPP/HumanEval代码修复任务上比完全重试最多提升4.87个百分点。

    

    掩码扩散模型在重新掩码后能够自信地恢复自身的错误代码。那么何时阻断这种复制式修复，何时局部编辑又能换来更短的重试？先选择位置再惩罚复制，可以在提交时刻给出精确的切换阈值，并对 k 个位点给出 k+1 条并行或 2^k 条串行轨迹的紧致上界（当惩罚耦合在 T 轮内改变某一目标的优先级时为 2T）。该并行上界导出了一种免调参、单次遍历的双位点回退方法，并通过在 MBPP 和 HumanEval 上对 LLaDA、Dream 与 Dream-Coder（七十至八十亿参数规模）进行抽取、公开及增强测试加以评估。在已知位点处，204 个 Strict 增益中有 203 个来自通过 Strict 测试的补丁（涉及 15 个问题），且增益差距区分的是不同问题而非同一问题内的不同掩码。在原始宽度下，仅需 32 次调用的回退方法在指令模型上比完全重试高出 3.24 个百分点，在 Dream-Coder 上高出 4.87 个百分点，且没有明显偏移。

    arXiv:2612.37294v1 Announce Type: cross  Abstract: A masked diffusion model can confidently restore its own bug after remasking. When does blocking that copy repair code, and when do local edits repay a shorter retry? Choosing positions before penalizing copies gives an exact switch threshold at commitment and tight bounds of $k+1$ parallel or $2^k$ sequential trajectories for $k$ sites ($2T$ when penalty coupling shifts one target's priority over $T$ rounds). The parallel bound yields a tuning-free, one-pass two-site fallback evaluated through extraction, public (Base), and augmented (Strict) tests on MBPP and HumanEval across LLaDA, Dream, and Dream-Coder (seven to eight billion parameters). At known sites, 203 of 204 Strict gains come from Strict-passing patches (15 problems), and margins separate problems rather than masks within a problem. At original widths, our 32-call fallback beats full retries by +3.24 pp on instruction models and +4.87 pp on Dream-Coder, with no clear shift 
    
[^43]: 通过前向-后向分裂的PINNs求解HJB方程的误差分析

    Error analysis of PINNs for HJB equations via forward-backward splitting

    [https://arxiv.org/abs/2612.37292](https://arxiv.org/abs/2612.37292)

    该论文为结合前向-后向分裂求解随机最优控制HJB方程的PINNs方法建立了完整的误差分析理论，推导出涵盖网络逼近、优化、梯度偏差和泛化的总误差界，并将相容性和稳定性扩展至粘性解。

    

    我们将物理信息神经网络（PINNs）与前向-后向（FB）分裂相结合，以求解随机最优控制中的Hamilton-Jacobi-Bellman（HJB）方程。我们利用加权Sobolev空间中的万能逼近性质建立了相容性，并在谱Barron正则性假设下推导出定量收敛速率。在适当的椭圆性和正则性条件下，我们获得了L²稳定性估计，将近似误差由PDE残差、终端失配和哈密顿量最小化误差来界定。我们通过合适的恢复序列将相容性和稳定性扩展到粘性解。通过分析带有不精确哈密顿量最小化的随机梯度下降，我们推导出涵盖网络逼近、优化、梯度偏差和泛化的总误差界。数值实验在三个随机控制问题上展示了该方法的精度。

    arXiv:2612.37292v1 Announce Type: cross  Abstract: We combine physics-informed neural networks (PINNs) with forward-backward (FB) splitting to solve Hamilton--Jacobi--Bellman (HJB) equations in stochastic optimal control. We establish consistency using universal approximation in weighted Sobolev spaces and derive quantitative rates assuming spectral Barron regularity. Under suitable ellipticity and regularity conditions, we obtain $L^2$-stability estimates bounding the approximation error by the PDE residual, terminal mismatch, and Hamiltonian minimization error. We extend consistency and stability to viscosity solutions via suitable recovery sequences. By analyzing stochastic gradient descent with inexact Hamiltonian minimization, we derive a total error bound accounting for network approximation, optimization, gradient bias, and generalization. Numerical experiments illustrate the accuracy of the method on three stochastic control problems.
    
[^44]: ORGANIC-BO：为化学反应规划学习搜索空间的非加性耦合图表示

    ORGANIC-BO: Learning a Non-Additive Coupling-Graph Representation of the Search Space for Chemical Reaction Planning

    [https://arxiv.org/abs/2612.37281](https://arxiv.org/abs/2612.37281)

    ORGANIC-BO通过构建变量耦合图来显式表示化学反应搜索空间中变量间的协同与拮抗等非加性交互关系，从而加速有限预算下的化学反应规划。

    

    将语义先验和预测性伪标签融入贝叶斯优化（BO），如ChemBOMAS方法，有助于在有限预算下加速化学反应规划。尽管其树划分能够隐式捕获非加性依赖关系，但它缺乏对配对级交互的显式、可修正的表示，即特定变量组合会表现出超越个体效应的协同或拮抗作用。为了学习能够捕获这些依赖关系的结构化搜索空间表示，我们提出了ORGANIC-BO（用于贝叶斯优化的在线自适应非加性变量间耦合表示图），该方法将散布在伪标签和实测条件中的产率信号组织成一个耦合图（以变量为节点、以带符号的交互为边）来指导搜索。ORGANIC-BO通过加权交叉验证来估计活性耦合，以区分协同配对与拮抗配对，并统一跨变量间……

    arXiv:2612.37281v1 Announce Type: new  Abstract: Incorporating semantic priors and predictive pseudo-labels into Bayesian optimization (BO), as in ChemBOMAS, helps accelerate chemical reaction planning under limited budgets. Although its tree partition implicitly captures non-additive dependencies, it lacks an explicit, revisable representation of pairing-level interactions, where specific variable combinations exhibit synergy or antagonism beyond individual effects. To learn a structured search-space representation that captures these dependencies, we propose Online Representation Graph of Adaptive Non-additive Inter-variable Couplings for BO (ORGANIC-BO), which organizes yield signals scattered across pseudo-labeled and measured conditions into a coupling graph (variables as nodes, signed interactions as edges) to guide search. ORGANIC-BO estimates active couplings via weighted cross-validation to distinguish synergistic and antagonistic pairings, unites favored pairings across inter
    
[^45]: 物理信息何时有助于学习？近似物理定律下回归的极小极大速率

    When Does Physical Information Help Learning? Minimax Rates for Regression under an Approximate Physical Law

    [https://arxiv.org/abs/2612.37278](https://arxiv.org/abs/2612.37278)

    本文提出物理信息核岭回归（PI-KRR）方法，并证明当核函数与物理算子共享配对多项式谱的特征基时，适当调参的PI-KRR在近似物理定律约束下的回归问题中可达到极小极大最优速率。

    

    我们研究在函数仅近似满足已知线性物理定律的情况下，如何从被随机噪声污染的观测数据中估计回归函数的问题。我们的估计器基于物理信息核岭回归（PI-KRR），即将物理定律的残差平方项加入到核岭回归的目标函数中。我们推导了该估计器期望平方预测误差的非渐近上界。当核函数与物理算子共享具有配对多项式谱的特征基时，相匹配的下界表明经过适当调参的PI-KRR能够达到极小极大速率。

    arXiv:2612.37278v1 Announce Type: cross  Abstract: We consider the problem of estimating a regression function from the observations contaminated by random noise when the function satisfies a known linear physical law only approximately. Our estimator is based on physics-informed kernel ridge regression (PI-KRR), where the squared residual of the law is added to the objective of kernel ridge regression. We derive non-asymptotic upper bounds for the expected squared prediction error of this estimator. When the kernel and the physical operator share an eigenbasis with paired polynomial spectra, matching lower bounds show that suitably tuned PI-KRR attains the minimax rate.
    
[^46]: 超越独立同分布流：在视觉-语言模型测试时自适应中利用标签持久性

    Beyond i.i.d. Streams: Exploiting Label Persistence in Test-Time Adaptation of Vision-Language Models

    [https://arxiv.org/abs/2612.37250](https://arxiv.org/abs/2612.37250)

    提出Persist，一个轻量级贝叶斯滤波器，通过在线估计并利用测试流中“标签持久性”（连续图像共享标签）这一被忽视的结构特性，提升视觉-语言模型在非独立同分布测试流下测试时自适应的性能。

    

    测试时自适应（TTA）使诸如CLIP这样的视觉-语言模型能够利用未标注的测试图像来适应分布偏移。最近的无训练适配器会在每张图像之后更新其状态，但通常是在通过打乱测试集获得的独立同分布（i.i.d.）流上进行评估的。然而，测试图像并不一定以随机顺序到达，连续的图像可能共享同一个标签，我们将这一特性称为“标签持久性”（label persistence）。为了利用这种结构，我们提出了Persist——一个轻量级的贝叶斯滤波器，它使用单个标量来建模标签持久性，并作用于冻结的视觉-语言模型或在线适配器的后验概率。Persist从冻结的零样本预测中在线且无需标签地估计标签持久性，从而避免将适配器状态的变化误认为是持久性。我们在自然偏移数据集和损坏基准上，使用零样本CLIP和四个适配器对Persist进行了评估。它在持久性流上提升了性能，同时保持……（原文摘要在此处截断）

    arXiv:2612.37250v1 Announce Type: cross  Abstract: Test-time adaptation (TTA) enables vision-language models such as CLIP to adapt to distribution shifts using unlabelled test images. Recent training-free adapters update their state after each image but are typically evaluated on i.i.d. streams, obtained by shuffling the test set. Test images need not arrive in a random order, and consecutive images can share a label, a property we call label persistence. To exploit this structure, we propose Persist, a lightweight Bayesian filter that models label persistence with a single scalar and operates on the posterior of a frozen VLM or online adapter. Persist estimates label persistence online and without labels from the frozen zero-shot predictions, so that changes in the adapter's state are not mistaken for persistence. We evaluate Persist with zero-shot CLIP and four adapters across natural-shift datasets and corruption benchmarks. It improves performance on persistent streams while keepin
    
[^47]: 理论改进的基于模拟的推断：能算则算，其余交给学习

    Theory-Improved Simulation-Based Inference: Calculate What You Can, Learn the Rest

    [https://arxiv.org/abs/2612.37245](https://arxiv.org/abs/2612.37245)

    该论文提出理论改进的基于模拟的推断方法（TI-SBI），利用连接各模拟阶段的物理量来指导模型学习，从而在改进某一物理过程的理论计算时，可分别检验各部分贡献并复用有效校准，无需重新训练整个模型。

    

    基于模拟的推断利用模拟实验来确定模型参数的哪些取值与测量数据相一致。神经网络可以学习多个物理过程与探测器响应的综合效应。这样一来，改进某一个过程的计算就可能需要重新进行模拟并重新训练网络。我们开发了理论改进版的基于模拟的推断（TI-SBI），其中连接各相继模拟阶段的物理量用于指导模型的学习内容。我们通过计算某一状态出现的频率并学习对它的响应来构建似然函数，或者利用控制测量来修正预测的跃迁概率。在控制测量能够区分这些贡献的情况下，我们可以对它们分别进行检验，并重复使用仍然有效的校准结果，而无需重新训练整个模型。在模拟的希格斯粒子产生过程中，我们预测了夸克辐射和强子化的变化如何共同移动推断结果……（摘要原文在此处被截断）

    arXiv:2612.37245v1 Announce Type: cross  Abstract: Simulation-based inference uses simulated experiments to determine which values of a model's parameters are consistent with measured data. A neural network may learn the combined effect of several physical processes and the detector response. Improving the calculation of one process can then require new simulations and retraining. We develop a theory-improved version of simulation-based inference (TI-SBI), where the physical quantities linking successive simulation stages guide what the model learns. We construct the likelihood by calculating how often a state occurs and learning the response to it, or by using control measurements to correct predicted transition probabilities. Where controls distinguish these contributions, we can test them separately and reuse valid calibrations without retraining the entire model. In simulated Higgs production we predict how changes to quark radiation and fragmentation together shift the inferred pr
    
[^48]: 通过有机学习探索简单的涌现智能

    Exploring Simple Emergent Intelligence through Organic Learning

    [https://arxiv.org/abs/2612.37237](https://arxiv.org/abs/2612.37237)

    本研究通过模拟原始物种的神经系统构建了一个“有机学习”的静态机器人头部，仅经过一小时的生活经验就能协调听觉与视觉准确跟随说话者（误差0.39），优于典型控制器（0.45）和强化学习PPO智能体（0.41），展示了生物启发的涌现智能在提升泛化能力方面的潜力。

    

    当今最强大的AI模型所使用的范式导致其在狭窄范围内优化性能，这阻碍了真实世界机器人应用的潜力，而真实的大脑却能凭借生物架构完成更广泛范围的任务。我们探索这种涌现生物能力的概念是否正是使架构能够提升泛化能力的原因，以及在什么规模下我们可以期待涌现的迹象。我们用简单神经系统的组成部分构建了一个学习器，重点关注原始物种的听觉和视觉架构，将其模拟为一个简单的静态机器人头部，出生时其运动未经校准，并生活在一个有三个目标行走和说话的模拟房间中。在生活一小时或更长时间后，它能够通过协调听觉和视觉准确跟随正在说话的目标，注视目标误差为0.39，而在类似设置中，典型控制器稳定保持在0.45，强化学习PPO智能体的成绩为0.41。

    arXiv:2612.37237v1 Announce Type: cross  Abstract: The strongest AI models today use paradigms which result in optimized performances for a narrow scope, which hinders the potential of real world robotic applications, but real brains can achieve a wider scope of tasks with biological architectures. We explore if this concept of emergent biological capabilities is what allows an architecture to improve generalization and at what scale can we expect hints of emergence. We built a learner from the parts of a simple nervous system with a focus on the hearing and vision architecture of primitive species, simulated as a simple static robot head, born with movements initially uncalibrated and living in a simulated room where three targets walk and talk. After one hour of life or more, it accurately follows whoever is talking by coordinating hearing and vision with a gaze on target of 0.39 whereas a typical controller in similar settings would hold a steady 0.45 and an RL PPO agent scores 0.41
    
[^49]: 小狗的大吠声（BARK）：面向运动与恢复的运动学本能

    A Big BARK for a TinyDog: Kinematic Instinct for Locomotion and Recovery

    [https://arxiv.org/abs/2612.37229](https://arxiv.org/abs/2612.37229)

    BARK 是一种仅依赖编码器关节位置反馈的运动控制策略，赋予 TinyDog 四足机器人从关节运动历史中推断足部接触、姿态与地形的“运动学本能”，并结合 GRR 恢复模块，无需硬件微调即可在树莓派上实现摔倒后自主站起并恢复行走。

    

    我们提出了 BARK（面向关节运动学的 Barlow 对齐与秩正则化），这是一种用于 TinyDog 的循环运动控制策略。TinyDog 是一个 12 自由度的四足机器人，仅使用编码器的关节位置反馈作为其唯一的机器人状态测量来源。我们将其所针对的能力称为运动学本能：在不依赖惯性、力或外部环境感知传感器的条件下，仅从关节运动历史中推断足部接触、身体姿态和地面高度。在训练过程中，两个特权教师将这种运动学本能蒸馏到交互历史和局部地形的表征中。门控恢复残差（GRR）对冻结的 BARK 策略进行增强，提供一种学习到的恢复站立能力。我们在 TinyDog 的 Raspberry Pi Zero 2 W 上部署了 BARK+GRR，无需进行硬件微调。在五种起始姿态下，仅使用 BARK 时，25 次硬件试验中有 6 次成功恢复并恢复行走，而 BARK+GRR 在 25 次恢复试验中有 20 次成功。

    arXiv:2612.37229v1 Announce Type: cross  Abstract: We present BARK (Barlow Alignment and Rank Regularization for Joint Kinematics), a recurrent locomotion policy for TinyDog, a 12-degree-of-freedom quadruped that uses joint position feedback from encoders as its only source of measured robot state. We call the capability it targets kinematic instinct: inferring foot contact, body attitude, and ground height from joint-motion history without inertial, force, or exteroceptive sensing. During training, two privileged teachers distill kinematic instinct into representations of interaction history and local terrain. A Gated Recovery Residual (GRR) augments the frozen BARK policy, providing a learned recovery to stand back up. We deployed BARK+GRR on TinyDog's Raspberry Pi Zero 2 W without hardware fine-tuning. Across five starting postures, BARK alone recovered and resumed locomotion in 6 of 25 hardware trials, compared with 20 of 25 successful recovery trials for BARK+GRR. On hardware, roo
    
[^50]: Transformer 前馈网络从未看见的东西：理论、诊断与轻量级修复

    What Transformer FFNs Never See: Theory, Diagnosis, and Lightweight Remediation

    [https://arxiv.org/abs/2612.37213](https://arxiv.org/abs/2612.37213)

    该论文揭示了一种名为“路由不可辨识性”的结构性缺陷——Transformer 前馈网络因聚合表示碰撞而丢失注意力源信息（影响超 97% 的 BERT-Base 注意力头、压制超 84% 的自由度），并提出轻量级的 Route-Aware FFN 进行修复。

    

    在 Transformer 的注意力机制中，不同的权重向量可能产生相同的聚合表示。当值矩阵的秩至多为 n-2 时，具有不同主导源 token 的路由会在一个正测度集合上发生碰撞，超过 97% 的 BERT-Base 注意力头都满足这一条件。随后前馈层接收到相同的输入，因而必须产生相同的输出，这限制了依赖于注意力源的计算，包括多跳推理、归因和检索。深度、宽度和数据都无法弥补这一缺陷，因为路由权重在该层之前就被丢弃了。我们将这种结构性损失称为路由不可辨识性。在 BERT-Base 中，它在任何前馈计算开始之前就压制了至少 107 个路由维度，超过 84% 的自由度。在路由重建任务上，标准 Transformer 仅达到 31.4% 的源识别准确率，而使用预言机路由统计则可达到 94.6%。Route-Aware FFN（路由感知前馈网络）在此基础上追加……

    arXiv:2612.37213v1 Announce Type: new  Abstract: In Transformer attention, distinct weight vectors can yield the same aggregated representation. When the value matrix has rank at most n-2, routes with different dominant source tokens collide on a positive-measure set, a condition met by over 97% of BERT-Base attention heads. The feed-forward layer then receives identical inputs and must produce identical outputs, which limits computation that depends on the attention source, including multi-hop reasoning, attribution, and retrieval. Depth, width, and data cannot compensate, because the routing weights are discarded before that layer. We call this structural loss routing non-identifiability. In BERT-Base it suppresses at least 107 routing dimensions, over 84% of the degrees of freedom, before any feed-forward computation. On the Routing Reconstruction Task, standard Transformers reach 31.4% source-identification accuracy and oracle routing statistics reach 94.6%. Route-Aware FFN appends
    
[^51]: 当世界模型停滞时：潜在空间中的执行条件化规划

    When World Models Stall: Execution-Conditioned Planning in Latent Space

    [https://arxiv.org/abs/2612.37206](https://arxiv.org/abs/2612.37206)

    提出执行条件化规划（ECP）框架，通过检测潜在空间运动停滞、记录停滞状态并动态调整目标权重，将执行历史转化为纠正信号，从而打破潜在世界模型规划中陷入失败动作循环的“停滞”极限环。

    

    潜在世界模型可以直接从图像目标出发进行规划，但其目标函数仍然是马尔可夫且无记忆的：它仅衡量预测的到目标距离，而不记录控制器已经尝试过的内容。当模型失配、非凸的潜在几何结构或多分支尺度不对称导致规划无法取得进展时，从几乎相同的状态重新规划会最小化同样的代价并重复失败的动作，使主动控制器陷入闭环极限环，我们称之为“停滞”。我们提出执行条件化规划（ECP），这是一个将回合自身的执行历史转化为纠正性规划信号的框架。ECP通过比较最近的潜在空间运动与剩余目标距离来检测停滞；它记住停滞状态以抑制重访，同时不惩罚目标本身，并临时提高尚未完成的本体感知目标分量的权重。受DART和ACT启发，我们将带噪声的……（摘要原文在此处截断）

    arXiv:2612.37206v1 Announce Type: cross  Abstract: Latent world models can plan directly from image goals, yet their objective remains Markovian and memoryless: it measures only the predicted distance to the goal and keeps no record of what the controller has already tried. When model mismatch, non-convex latent geometry, or multi-branch scale asymmetries prevent a plan from making progress, replanning from nearly the same state minimizes the same cost and reproduces the failed actions, trapping the active controller in a closed-loop limit cycle we call a stall. We propose Execution-Conditioned Planning (ECP), a framework that turns an episode's own execution history into a corrective planning signal. ECP detects stalls by comparing recent latent movement with remaining goal distance. It remembers stalled states to discourage revisits without penalizing the goal, and temporarily increases the weight of unfinished proprioceptive goal components. Inspired by DART and ACT, we pair noisy, 
    
[^52]: HI-OPD：面向长程大语言模型智能体的后见之明引导的在线策略蒸馏

    HI-OPD: Hindsight-Informed On-Policy Distillation for Long-Horizon LLM Agent

    [https://arxiv.org/abs/2612.37194](https://arxiv.org/abs/2612.37194)

    提出HI-OPD方法，通过将标准在线策略蒸馏监督作为模仿项、与教师基于完整轨迹和结果提供的轮次级后见之明信用作为进度项相结合，并用动态模仿权重加以平衡，从而解决在线策略蒸馏中探索受限和前向分布误差传播两大问题。

    

    在长程任务中，大语言模型（LLM）智能体能够跨越多个轮次解决复杂的工作流程，但其高昂的推理延迟和成本促使人们将这种能力从大型模型迁移到较小的模型。在线策略蒸馏（OPD）通过将学生的上下文提供给教师以进行密集的token级监督，在此场景下表现良好。然而OPD面临两个局限：(i) 与教师的无条件对齐限制了探索，并复制了冗余的习惯；(ii) 基于学生部分上下文进行前向推理得到的教师分布可能不准确，并在在线策略训练过程中传播错误。为了解决这两个问题，我们提出了后见之明引导的在线策略蒸馏（HI-OPD），该方法将标准的OPD监督作为模仿项，与教师基于完整轨迹和结果给出的经校准的轮次级后见之明信用作为进度项相结合，并通过动态模仿权重对二者进行平衡。在早期……（原文摘要在此处截断）

    arXiv:2612.37194v1 Announce Type: cross  Abstract: On long-horizon tasks, large language model (LLM) agents solve complex workflows across many turns, but high inference latency and cost motivate transferring this capability from large models to smaller models. On-policy distillation (OPD) performs well in this setting by feeding a student's context to a teacher for dense token-level supervision. OPD faces two limitations: (i) unconditional alignment with the teacher restricts exploration and copies redundant habits; and (ii) forward teacher distributions from the student's partial context can be inaccurate and propagate errors during on-policy training. To address both issues, we propose hindsight-informed on-policy distillation (HI-OPD), which pairs standard OPD supervision as an imitation term with calibrated turn-level hindsight credit from the teacher based on the complete trajectory and outcome as a progress term and balances them through a dynamic imitation weight. In the early 
    
[^53]: 张量程序在反向传播与梯度下降中的定量极限

    Quantitative limits of tensor programs for backward passes and gradient descent

    [https://arxiv.org/abs/2612.37191](https://arxiv.org/abs/2612.37191)

    本文将张量程序形式化下宽神经网络高斯极限的定量理论扩展到反向传播和NTK参数化的梯度下降，证明了前向与反向变量联合分布的Wasserstein距离以最优的“宽度平方根倒数”速率收敛，并由此给出神经切向核与梯度下降训练动力学的定量收敛界。

    

    我们将具有任意架构的宽随机神经网络的高斯过程极限定量理论扩展到反向传播过程，即计算网络隐藏状态梯度的过程。利用张量程序的形式化方法，我们对有限宽度网络的前向与反向变量的联合分布与其高斯极限之间的Wasserstein距离给出了上界。在非退化条件下，该界的阶为宽度平方根的倒数，且这一速率在一般情况下是最优的。作为推论，我们对初始化时的神经切向核得到了相同的收敛速率，并在相差一个对数因子的意义下，对NTK参数化下的有限步梯度下降也得到了相同的速率。在概率意义下，后者的界在固定的训练时间内一致成立；而在 $L^p$ 意义下则不然，经过对数级别的步数之后误差可能达到一阶量级。

    arXiv:2612.37191v1 Announce Type: cross  Abstract: We extend the quantitative theory of Gaussian-process limits of wide random neural network with arbitrary architectures to backward passes, which compute gradients of the hidden states of the network. Using the tensor programs formalism, we bound the Wasserstein distance between the joint law of the forward and backward variables of a finite-width network and its Gaussian limit. Under a non-degeneracy condition, the bound is of order inverse square-root of the widths, which is optimal in general. As consequences, we obtain the same rate for the neural tangent kernel at initialization and, up to a logarithmic factor, for finitely many steps of gradient descent in the NTK parametrization. In probability, the latter bound holds uniformly over a fixed training time. In $L^p$ it does not, and the error can become of order one after logarithmically many steps.
    
[^54]: 基于负阶Rényi散度的模式规避式遗忘

    Mode-Avoiding Unlearning via Negative-Order R\'enyi Divergence

    [https://arxiv.org/abs/2612.37178](https://arxiv.org/abs/2612.37178)

    提出MARU方法，将遗忘视为持续学习的逆过程，利用负阶Rényi散度实现模式规避式遗忘，在不损害模型其余能力的前提下精确移除特定的遗忘模式。

    

    近期关于大语言模型（LLMs）持续学习的研究表明，on-policy微调隐式地偏向于与基础模型KL散度最小的解，这使得基于反向KL驱动的目标能够在学习新知识的同时在很大程度上保留先前的能力。我们认为遗忘可以被看作是持续学习的逆过程：持续学习是在保留分布其余部分的同时添加一个新模式，而遗忘则必须在移除特定遗忘模式的同时保持分布的其余部分不变。然而，现有的遗忘方法通常依赖于off-policy目标，将模型推向一个理想化的遗忘目标，从而导致效用崩溃。由于KL散度本身是Rényi散度族在α→1时的极限，且最小化任何正阶Rényi散度只会将模型吸引向目标分布，我们提出了MARU（Mode-Avoiding Rényi Unlearning，基于Rényi散度的模式规避遗忘）……

    arXiv:2612.37178v1 Announce Type: new  Abstract: Recent work on continual learning in Large Language Models (LLMs) shows that on-policy finetuning is implicitly biased toward the solution of minimal KL divergence from the base model, allowing reverse-KL-driven objectives to learn new knowledge while largely preserving prior capabilities. We argue that unlearning can be viewed as the inverse analogue of continual learning: rather than adding a mode while preserving the rest of the distribution, it must remove a specific forget mode while leaving the rest of the distribution untouched. Existing unlearning methods, however, typically rely on off-policy objectives that push the model toward an idealized unlearning target, leading to utility collapse. Since KL divergence is itself the $\alpha \to 1$ limit of the R\'enyi divergence family and minimizing any positive-order R\'enyi divergence only attracts a model toward a target distribution, we introduce MARU (Mode-Avoiding R\'enyi Unlearnin
    
[^55]: KV 灌木丛：来自随机前缀缓存扰动的任务专家

    KV Thickets: Task Experts from Random Prefix-Cache Perturbations

    [https://arxiv.org/abs/2612.37173](https://arxiv.org/abs/2612.37173)

    提出 KV Thickets 方法，通过对 KV 前缀缓存状态进行随机扰动来搜索任务专家，获得了比基于权重空间的 Neural Thickets 更高的专家密度（33.40% vs 21.00%），并借助共享权重下的批量评估避免了逐候选者加载权重、大幅缩短搜索时间。

    

    arXiv:2612.37173v1 公告类型：cross 摘要：神经灌木丛揭示了模型权重周围存在密集的任务专家种群（即在给定任务上优于基线的候选者），但权重空间是否在这一方面独一无二仍不得而知。为此，我们提出了 KV Thickets，它通过对给定键值（KV）状态的邻域进行独立随机采样扰动，在带标注的示例上选择候选专家，并在不同输入间复用这些候选者。在匹配的搜索协议下，KV 实现了比 NT 更高的平均专家密度（33.40% 对比 21.00%），并且在更大、性能更强的模型中呈现出专家种群愈发密集的整体扩展趋势，这与 NT 中观察到的现象相似。由此选出的 KV 投票相比未扰动基线将任务分数提升了 +3.45 分（NT 为 +5.15 分）。通过支持在共享模型权重下对不同专家进行批量评估，KV 避免了 NT 中针对候选者单独加载权重的开销，从而减少了总搜索时间。

    arXiv:2612.37173v1 Announce Type: cross  Abstract: Neural Thickets (NT) reveals dense populations of task experts (candidates that outperform the baseline on a given task) around model weights, but whether weight space is unique in this respect remains unknown. We therefore introduce KV Thickets, which searches the neighborhood of given key-value (KV) states by independently sampling perturbations, selecting candidates on labeled examples, and reusing them across inputs. Under a matched search protocol, KV achieves a higher mean expert density than NT (33.40% versus 21.00%), with an overall scaling trend toward denser expert populations in larger, more performant models, similar to that observed in NT. The resulting selected KV votes improve task scores over the unperturbed baseline by +3.45 points (versus +5.15 for NT). By supporting the evaluation of distinct experts in batches under shared model weights, KV avoids NT's candidate-specific weight loading and reduces total search time 
    
[^56]: EEG基础模型的高效适应：精确子空间贝叶斯与校准融合

    Efficient Adaptation of EEG Foundation Models: Exact Subspace Bayes and Calibrated Fusion

    [https://arxiv.org/abs/2612.37154](https://arxiv.org/abs/2612.37154)

    该论文提出无需反向传播的精确子空间贝叶斯LDA与校准融合方法，使冻结的EEG基础模型能在小样本、跨会话条件下高效适应，将高维特征的内存需求从数十GB降至几十MB，同时改善校准性能。

    

    预训练的EEG基础模型输出高维、多标记特征（d在192到107,008之间），然而跨会话少样本适应暴露了三个失败点：无下界的协方差先验在病态谱上崩溃，全局标记平均抹去了电极拓扑结构，固定惩罚的线性探针在会话偏移下校准失准，而稠密协方差头需要1-87 GB内存。我们在冻结嵌入和小预算下、无需反向传播地解决了这些问题。首先，在各向同性零均值NIW先验下，全维贝叶斯LDA（kappa_0调节、Student-t评分、增量更新、Bartlett采样）通过约化QR无损降维至O(rd)内存（r≤n）。该等价性在d=2,048内保持到≤1.08e-12；d=107,008在181.6 ms和49.04 MB内完成，而稠密方法需87.36 GB。封顶秩流式（r_max=64）近似该方法，将基内存削减6.7倍（37.12→5.50 MB）同时降低ECE。其次，时间平均（patch_mean）提升40-[摘要在此截断]

    arXiv:2612.37154v1 Announce Type: new  Abstract: Pretrained EEG foundation models (FMs) emit high-dimensional, multi-token features (d in [192, 107,008]), yet cross-session few-shot adaptation exposes three failures: unfloored covariance priors collapse on ill-conditioned spectra, global token averaging erases electrode topography, and fixed-penalty linear probes miscalibrate under session shift while dense covariance heads need 1-87 GB RAM. We resolve these for frozen embeddings and small budgets without backpropagation.   First, under isotropic zero-mean NIW priors, full d-dim Bayesian LDA (kappa_0 tuning, Student-t scoring, incremental updates, Bartlett sampling) reduces losslessly via reduced QR to O(rd) memory (r<=n). Parity holds to <=1.08e-12 up to d=2,048; d=107,008 fits in 181.6 ms and 49.04 MB vs 87.36 GB dense. Capped-rank streaming (r_max=64) approximates this, cutting basis memory 6.7x (37.12->5.50 MB) while lowering ECE.   Second, temporal averaging (patch_mean) lifts 40-
    
[^57]: 可扩展的高斯混合模型监督最优传输

    Scalable Supervised Optimal Transport of Gaussian Mixture Models

    [https://arxiv.org/abs/2612.37146](https://arxiv.org/abs/2612.37146)

    本文提出一个面向高斯混合模型的可扩展监督最优传输框架，将地面度量学习从观测点提升到混合分量层面，用具有闭式解传输代价的较小分量级问题替代大规模点云OT问题，从而显著提升计算可扩展性。

    

    概率分布之间的最优传输（OT）距离在很大程度上取决于地面度量（ground metric），该度量定义了在观测点之间移动质量的代价。在高维设置中，欧氏距离等固定地面度量会使OT距离反映与任务无关的变异，而非低维类别结构，从而限制了OT在分类和聚类等任务中的应用。监督OT通过学习一个参数化的地面度量来解决这一问题，使得诱导出的OT距离能够反映类别结构。然而，现有的面向点云的方法在计算上随观测数量呈二次甚至三次方增长。我们提出了一个面向高斯混合模型（GMM）的可扩展监督OT框架，将地面度量学习从观测层面提升到混合分量层面，用较小的分量级OT问题替代大规模的点云OT问题，且这些分量级问题的传输代价具有闭式解。我们定义了一个可学习的Wasserstein距离（摘要到此截断）

    arXiv:2612.37146v1 Announce Type: new  Abstract: Optimal Transport (OT) distances between probability distributions depend critically on the ground metric, which defines the cost of moving mass between observations. In high-dimensional settings, fixed ground metrics like the Euclidean distance can make OT distances reflect task-irrelevant variation rather than low-dimensional class structure, limiting OT in tasks such as classification and clustering. Supervised OT addresses this by learning a parameterized ground metric such that the induced OT distance reflects class structure. However, existing approaches for point clouds scale quadratically to cubically with the number of observations. We propose a scalable supervised OT framework for Gaussian Mixture Models (GMMs) that lifts ground metric learning from observations to mixture components, replacing large point-cloud OT problems with smaller component-level problems whose transport costs admit closed forms. We define a learnable Was
    
[^58]: 面向监督降维的核散度最大化线性投影

    Kernel Divergence-Maximizing Linear Projection for Supervised Dimensionality Reduction

    [https://arxiv.org/abs/2612.37145](https://arxiv.org/abs/2612.37145)

    本文提出核散度最大化线性投影（KDMLP），将DMLP扩展到再生核希尔伯特空间，通过岭正则化解决高维空间协方差算子奇异问题，并引入部分合并协方差估计来平衡偏差与方差，从而实现同时保留类均值和类协方差差异判别信息的监督降维。

    

    本文提出了用于二分类监督降维的核散度最大化线性投影（KDMLP）。KDMLP将散度最大化线性投影（DMLP）扩展到再生核希尔伯特空间，寻求能够保留由类均值差异和类协方差差异所产生的判别信息的低维表示。由于有限样本的经验协方差算子在高维或无穷维特征空间中通常是奇异的，我们引入了岭正则化，并针对广义特征值问题、均值相关量以及样本外投影推导了基于格拉姆矩阵的表示形式。我们进一步发展了部分合并的DMLP和KDMLP，将各类特定的协方差估计向共同的合并估计收缩，以控制有限样本协方差估计所引起的偏差-方差权衡。在不进行合并时，该框架退化为正则化KDMLP；在完全合并时……（摘要原文在此处截断）

    arXiv:2612.37145v1 Announce Type: cross  Abstract: This paper develops kernel divergence-maximizing linear projection (KDMLP) for binary supervised dimensionality reduction. KDMLP extends divergence-maximizing linear projection (DMLP) to a reproducing kernel Hilbert space, seeking low-dimensional representations that retain discriminative information arising from both class-mean and class-covariance differences. Because finite-sample empirical covariance operators are generally singular in high- or infinite-dimensional feature spaces, we introduce ridge regularization and derive Gram-matrix formulations for the generalized eigenvalue problem, mean-dependent quantities, and out-of-sample projections. We further develop partially pooled DMLP and KDMLP, which shrink class-specific covariance estimates toward a common pooled estimate to control the bias-variance tradeoff induced by finite-sample covariance estimation. With no pooling, the framework reduces to regularized KDMLP; with comple
    
[^59]: 基于上下文变换器传播子的哈密顿量盲量子多体观测量预测

    Hamiltonian-blind forecasting of quantum many-body observables with an in-context transformer propagator

    [https://arxiv.org/abs/2612.37092](https://arxiv.org/abs/2612.37092)

    该论文提出HaBICoP——一种哈密顿量盲的混合模型，利用置换等变的空间-时间变换器从短上下文窗口构建保范数线性生成器，在未知且变化的哈密顿量条件下实现对量子多体观测量动力学的准确预测。

    

    机器学习的量子多体动力学预测器通常在单一哈密顿量上进行训练和测试，在这种设定下，人们发现从过去到未来观测量的线性映射与变换器一样准确。我们研究了一种这种简单性失效的场景：哈密顿量、其耦合以及相互作用图是未知的，并且随每次输入而变化，而预测器只能看到其所要预测系统的单量子比特和双量子比特期望值的短窗口（上下文）。我们引入了哈密顿量盲的上下文传播子（HaBICoP），这是一种混合模型，其中一个置换等变的空间-时间变换器读取上下文，并构建一个保范数的线性生成器来传播学习到的潜在状态。在具有未见过的耦合的随机图上的十量子比特横场伊辛模型上，HaBICoP在12-42个时间步内将单量子比特期望值的相对误差保持在50%以下……

    arXiv:2612.37092v1 Announce Type: cross  Abstract: Machine-learning forecasters of quantum many-body dynamics are usually trained and tested on a single Hamiltonian, and in that setting it was found that a linear map from past to future observables is as accurate as a transformer. We study a setting in which this simplicity is lost: the Hamiltonian, its couplings and its interaction graph are unknown and change from one input to the next, while the forecaster sees only a short window, the context, of one- and two-qubit expectation values of the system it must predict. We introduce the Hamiltonian-blind in-context propagator (HaBICoP), a hybrid model in which a permutation-equivariant space-time transformer reads the context and builds a norm-preserving linear generator that propagates a learned latent state. On ten-qubit transverse-field Ising models on random graphs with unseen couplings, HaBICoP keeps the relative error of single-qubit expectations below 50% for 12-42 time steps, aga
    
[^60]: 基于基准测试的能力测量的局限性

    The Limits of Benchmark-Based Capability Measurement

    [https://arxiv.org/abs/2612.37090](https://arxiv.org/abs/2612.37090)

    该论文揭示了基准测试分数的根本局限：分数相同的模型状态在不同测试条件下常表现不一致，因此基准分数无法精确恢复或预测模型的真实能力，基于基准的能力测量存在内在极限。

    

    一个基准测试分数能告诉我们模型在不同测试条件下的成功情况吗？我们研究了从分数中能恢复出什么信息、它有助于预测什么，以及它如何影响决策。在一项查找研究中，512对模型状态中有178对在原始分数上持平。在这些对中，有71对只有一个状态通过了两个额外的提示。即使所有四个原始答案完全一致，124对中仍有57对出现分歧。因此，这些答案无法精确恢复观察到的结果。然而，这些分歧本身并不能证明潜在成功概率存在差异。通过回顾性地使用观察到的结果，我们发现每对检查最多两个位置就足以实现精确接受；而在整个档案中固定使用单一检查集，则需要全部八个位置才能实现零误接受。在这个档案中，分数仍对某些预测和决策有所帮助。当两个状态在原始测试中都获得满分时，使用其中一个额外测试的结果……（摘要在此处截断）

    arXiv:2612.37090v1 Announce Type: cross  Abstract: What can a benchmark score tell us about success under a different testing condition? We examine what can be recovered from a score, what it helps predict and how it affects decisions. In a lookup study, 178 of 512 pairs of model states tied on the original score. In 71 of those pairs, only one state passed both additional prompts. Even when all four original answers matched, 57 of 124 pairs split. The answers therefore cannot exactly recover the observed outcomes. These splits alone do not establish differences in underlying success probabilities. Using the observed outcomes retrospectively, we found that checking at most two positions per pair sufficed for exact acceptance. A single inspection set fixed across the archive required all eight positions to achieve zero false admissions. Scores still helped some forecasts and decisions in this archive. When both states scored full marks on the original test, using results from one additi
    
[^61]: 相同预算，不同学习器：主动学习中的调度差距

    Same Budget, Different Learner: Schedule Gap in Active Learning

    [https://arxiv.org/abs/2612.37076](https://arxiv.org/abs/2612.37076)

    该论文定义了“调度差距”指标，揭示在相同标注预算下不同的批次调度策略会导致显著的准确率差异，并据此提出ALPS调度器，根据学习器状态在代表性、覆盖度和不确定性之间分配每个获取批次，从而提升主动学习性能。

    

    主动学习旨在通过选择样本进行标注来减少标注工作量。主动学习方法通常在同一标注预算下以准确率进行比较。然而，采用许多小的获取批次或少数大的批次都可以达到相同的预算，但模型更新不同，最终准确率也可能不同。我们通过定义“调度差距”来研究深度主动学习中的这种调度依赖性，该指标衡量在相同累计预算下不同获取调度之间的平均准确率差异。在十种方法和五个自然图像及医学图像分类数据集上，平均调度差距介于1.42%至4.26%之间，且调度敏感性低的方法不一定能取得最强的预测性能。基于这一观察，我们提出了ALPS——一种调度器，它根据估计的学习器状态，将每个获取批次分配到代表性、覆盖度和不确定性上。ALPS取得了最高的……

    arXiv:2612.37076v1 Announce Type: new  Abstract: Active learning (AL) aims to reduce labeling effort by selecting examples for annotation. AL methods are commonly compared by accuracy at the same annotation budget. However, many small acquisition batches or a few large ones can reach the same budget with different model updates and potentially different accuracies. We study this schedule dependence in Deep AL by defining the schedule gap, which measures the average accuracy difference between acquisition schedules at shared cumulative budgets. Across ten methods and five natural and medical image classification datasets, the mean schedule gap ranges from 1.42% to 4.26%, and methods with low schedule sensitivity do not necessarily achieve the strongest predictive performance. Motivated by this observation, we introduce ALPS, a scheduler that distributes each acquisition batch across representativeness, coverage, and uncertainty using the estimated learner state. ALPS achieves the highes
    
[^62]: 单一结合谱能告诉我们什么与不能告诉我们什么

    What One Binding Profile Can and Cannot Tell Us

    [https://arxiv.org/abs/2612.37060](https://arxiv.org/abs/2612.37060)

    论文证明在单一资源竞争结合模型中，一条结合谱只能识别相对亲和力而无法确定资源尺度，并刻画了所有相容的干预响应集合，给出了可通过标量求根精确计算、且具备有限样本置信覆盖的紧致边际界。

    

    当一条观测到的结合谱同时符合多种物理模型时，预测干预后分子结合如何变化是很困难的。在单一资源竞争结合模型中，我们证明了一条结合谱能够确定相对亲和力，但通常无法确定资源尺度，因而干预响应也是不可识别的。我们刻画了与观测相容的响应集合，并在对源占用率、资源尺度和负载变化施加区间约束的条件下，推导出精确的边际界。每个界端点均由一个相容模型达到，并可通过标量求根计算。在对数-高斯（logit-Gaussian）测量误差下，将源的置信矩形进行投影即可获得有限样本下的同时响应覆盖。我们还针对独立误差情形构造了联合校准区域，并分析了增加一条额外的结合测量如何在约束未识别的资源尺度。在6000个合成观测向量上，精确界降低了合并平均……（原文在此截断）

    arXiv:2612.37060v1 Announce Type: cross  Abstract: Predicting how molecular binding changes after an intervention is difficult when one observed binding profile fits multiple physical models. In a single-resource competitive-binding model, we show that a profile identifies relative affinities but generally leaves the resource scale, and hence intervention responses, undetermined. We characterize the compatible responses and derive sharp marginal bounds under interval restrictions on source occupancies, resource scale, and loading change. Each endpoint is attained by a compatible model and computed through scalar root finding. Under logit-Gaussian measurement errors, projecting a source confidence rectangle gives finite-sample simultaneous response coverage. We also develop a jointly calibrated region for independent errors and analyze how an additional binding measurement constrains the unidentified scale. Across 6,000 synthetic observation vectors, the sharp bounds reduce pooled mean 
    
[^63]: 时间序列预测的保形预测：一项大规模实证研究

    Conformal Prediction for Time-Series Forecasting: A Large-Scale Empirical Study

    [https://arxiv.org/abs/2612.37053](https://arxiv.org/abs/2612.37053)

    该论文开展了首个针对时间序列保形预测方法的大规模实证研究，在统一协议下比较了66种配置在158个公开数据集共50,143条序列上的表现，并提出了新指标rcWIS以实现公平评估。

    

    保形预测已成为为时间序列预测构建预测区间的最成功方法。自2021年以来，出现了许多针对时间序列的保形预测方法，但每种方法都只在少数数据集上、与少数竞争方法对比、并按照各自的实验协议进行了测试。我们报告了对此类方法的首次大规模研究：包括33种已发表方法共58种配置，加上8个非保形基线方法，共计66种配置，在统一的滚动起点协议下，对来自158个公开数据集的50,143条序列在11个区间水平上进行了评估。对于包装点预测器的方法，它们共享同一个点预测器，因此方法之间的差异完全来自保形层。我们引入了一个用于比较的指标——相对保形加权区间分数。与M5竞赛中的RMSSE类似，它将某个方法的误差除以同一序列上简单参考方法的误差；这里的参考方法是在相同点预测上应用分割保形预测。该指标的补数……

    arXiv:2612.37053v1 Announce Type: cross  Abstract: Conformal prediction has become the most successful way to put prediction intervals around time-series forecasts. Many conformal methods for time series have appeared since 2021, but each was tested on a few datasets, against a few rivals, under its own protocol. We report the first large-scale study of them: 33 published methods in 58 configurations, plus eight non-conformal baselines, 66 configurations in all, run on 50,143 series from 158 public datasets at eleven interval levels under one rolling-origin protocol. Methods that wrap a point forecaster share the same one, so their differences come from the conformal layer. We introduce a metric for the comparison, the relative conformal weighted interval score (rcWIS). Like RMSSE in the M5 competition, it divides a method's error by that of a simple reference on the same series; here the reference is split conformal prediction on the same point forecasts. Its complement, the probabili
    
[^64]: 一个标签用于识别，而非监督：摆脱无标签自我改进中的多数锁定

    One Label to Identify, Not to Supervise: Escaping Majority Lock-in in Label-Free Self-Improvement

    [https://arxiv.org/abs/2612.37014](https://arxiv.org/abs/2612.37014)

    DTR方法将单个标签用于“识别”正确的解题程序而非直接监督，从而把一个标签转化为所有问题的真值奖励，使模型摆脱自我一致性奖励锁定的系统性错误，在全部14个模型-任务组合上均成功纠错并达到0.97以上准确率。

    

    无标签自我改进通过奖励语言模型与自己达成一致来提升模型。这种方式在系统性错误上会失效：当模型对每个日期区间都计算了两端时，它的多数答案本身就是错误的，而奖励机制反而会强化这一错误。我们证明，一般而言，任何仅由模型自身计算得到的奖励都无法纠正这类错误；而一个标签却可以——前提是它被用于识别而非监督。诊断—修复（Diagnose-Then-Repair, DTR）方法利用一个标签来识别哪个候选程序是正确的，包括模型自己编写的程序，然后用该程序的答案来奖励每一个问题：一旦识别成功，奖励在所有问题上都等同于真值，只需一个标签即可获得，而非每个问题都需要一个标签。在一项针对14个模型-任务组合的预注册研究中（这些组合中错误的多数答案均可由一个可命名的程序解释），投票在全部14个组合上均保持错误，而DTR在全部14个组合上都摆脱了错误，准确率超过0.97。将同一标签用作监督（摘要在此处被截断）

    arXiv:2612.37014v1 Announce Type: cross  Abstract: Label-free self-improvement rewards a language model for agreeing with itself. This breaks down on systematic errors: when the model counts both ends of every date interval, its majority answer is the error, and the reward reinforces it. We show that no reward computed from the model alone can correct such errors in general, and that a label can, if it is spent to identify rather than to supervise. Diagnose-Then-Repair (DTR) uses a label to identify which candidate procedure is correct, including procedures the model writes itself, and then rewards every problem with that procedure's answer: once identification succeeds, the reward is the ground truth on every problem, obtained from one label instead of one label per problem. In a pre-registered study on 14 model-task cells whose wrong majority a nameable procedure explains, the vote stayed wrong on all 14 and DTR escaped on all 14, above 0.97 accuracy. The same label used as supervisi
    
[^65]: 日常身体活动轨迹的可预测性如何？基于NHANES加速度计数据的深度函数型混合效应分析

    How Predictable Are Daily Physical Activity Trajectories? A Deep Functional Mixed-Effects Analysis of NHANES Accelerometry

    [https://arxiv.org/abs/2612.37004](https://arxiv.org/abs/2612.37004)

    本文提出LMMNN深度学习框架，将神经网络与函数型混合效应模型相结合，以捕捉多层级加速度计活动数据中个体特征与纵向活动轨迹之间的非线性关联。

    

    数字健康时间序列，例如由加速度计测量的逐分钟身体活动轨迹，为刻画个体行为特征和改善人群健康提供了前所未有的机会。数字健康轨迹通常以高时间分辨率在多天内连续采集，形成兼具函数性与多层级结构的数据。然而，现有方法大多依赖线性函数型混合效应模型，其灵活性可能不足以刻画个体特征与纵向活动模式之间的非线性关联。本文提出了LMMNN，一个面向多层级函数型数据的深度学习框架，能够容纳非线性固定效应以及受试者特异的随机效应。该框架将神经网络建模与基于优化的平滑过程相结合，以获得正则化且平滑的函数型预测。我们的研究工作受到……（原文摘要在此处截断）

    arXiv:2612.37004v1 Announce Type: cross  Abstract: Digital health time series, such as minute-by-minute physical activity trajectories measured by accelerometers, offer unprecedented opportunities to characterize individual behavior and improve population health. Digital health trajectories are often collected at high temporal resolution over multiple days, resulting in a data structure that is both functional and multilevel. However, existing approaches often rely on linear functional mixed-effects models, which may be insufficiently flexible to capture nonlinear associations between individual characteristics and longitudinal activity patterns. In this paper, we introduce LMMNN, a deep learning framework for multilevel functional data that accommodates nonlinear fixed effects and subject-specific random effects. The framework combines neural network modeling withan optimization-based smoothing procedure to obtain regularized, smooth functional predictions. Our work is motivated by th
    
[^66]: 基于大语言模型的偏差最优神经通用搜索

    Bias-Optimal Neural Universal Search With Large Language Models

    [https://arxiv.org/abs/2612.37003](https://arxiv.org/abs/2612.37003)

    本文提出BONUS——面向大语言模型的偏差最优神经通用搜索，用LLM对典型人类编写程序的强先验倾向取代以往的低偏差最大熵分布，从而在保持通用搜索渐近最优性的同时大幅提升搜索效率。

    

    通用搜索（Universal Search，US）是一种对所有具有快速可验证解的计算问题都渐近最优的搜索技术。给定某个问题，基于通用搜索的偏差最优搜索（Bias-Optimal Search）以及最优有序问题求解器（OOPS）从一个由自定界、可能不终止的、用于计算候选解的程序构成的概率分布出发。分配给每个程序测试的运行时间本质上等于该程序的概率乘以迄今为止的总搜索时间。自1994年以来的以往实现均采用在类汇编语言或类FORTH语言程序的基本指令上定义的最大熵分布进行初始化。在此，我们通过面向已学会编写代码的基础模型/大语言模型（LLM）的偏差最优神经通用搜索（BONUS），用对典型人类编写程序的巨大先验倾向取代了这种低偏差、无信息量的分布。该LLM的增量式增长的程序……（原文摘要在此处截断）

    arXiv:2612.37003v1 Announce Type: new  Abstract: Universal Search (US) is an asymptotically optimal search technique for all computational problems with quickly verifiable solutions [20]. Given some problem, the US-based Bias-Optimal Search [32] and the Optimal Ordered Problem Solver (OOPS) [33] start from a probability distribution over self-delimiting, possibly nonhalting programs that compute solution candidates. The runtime allocated to each program test is essentially the program's probability times the total search time so far. Previous implementations since 1994 were initialized with maximum entropy distributions over elementary instructions of assembler-like or FORTH-like programs. Here we replace such low-bias, uninformative distributions by a tremendous bias towards typical human-written programs, through our Bias-Optimal Neural Universal Search (BONUS) for Foundation Models / Large Language Models (LLMs) that have learned to write code. The LLM's incrementally growing progra
    
[^67]: GUST：天气与气候基础模型的图引导持续适应

    GUST: Graph-Guided Continual Adaptation of Weather and Climate Foundation Models

    [https://arxiv.org/abs/2612.36999](https://arxiv.org/abs/2612.36999)

    提出GUST方法，将已学知识存储在冻结的低秩适配器中并通过图引导的选择性更新组合，实现天气与气候基础模型在变量、区域和气候预估等顺序任务上的持续适应，有效缓解灾难性遗忘。

    

    天气与气候基础模型必须适应不断演变的预测需求，然而现有的适应方法通常假设一个静态生命周期，即每个任务都从相同的预训练检查点独立学习。我们系统地研究了在三种设置下按顺序访问任务数据的持续学习（CL）：变量持续学习扩展大气目标，区域持续学习扩展地理覆盖范围，气候预估持续学习引入新的响应目标。我们发现遗忘具有很强的场景依赖性：在兼容的任务转变下，直接的顺序适应仍然有效，但当预测目标发生变化时会严重损害先前的能力。跨任务迁移也是不均匀且具有方向性的。基于这些发现，我们提出了图引导更新选择与迁移方法，该方法将已获得的知识存储在冻结的低秩适配器中，并通过图引导选择性地组合它们的更新。

    arXiv:2612.36999v1 Announce Type: cross  Abstract: Weather and climate foundation models must accommodate evolving prediction needs, yet existing adaptation typically assumes a static lifecycle in which each task is learned independently from the same pretrained checkpoint. We systematically investigate continual learning (CL) under sequential access to task data across three settings: variable CL expands atmospheric targets, regional CL extends geographical coverage, and climate-projection CL introduces new response objectives. We find that forgetting is strongly scenario-dependent. Direct sequential adaptation remains effective under compatible task shifts but severely degrades earlier capabilities when prediction objectives change. Cross-task transfer is also uneven and directional. Motivated by these findings, we propose Graph-guided Update Selection and Transfer (\textbf{GUST}), which stores acquired knowledge in frozen low-rank adapters and selectively composes their updates thro
    
[^68]: 面向光子张量列车加速器零接触部署的误差鲁棒大规模AI模型的设计与训练

    Design and training of error-robust large-scale AI models for zero-touch deployment on photonic tensor train accelerators

    [https://arxiv.org/abs/2612.36956](https://arxiv.org/abs/2612.36956)

    提出了一种基于数字孪生的硬件感知训练框架，无需对每个芯片单独校准即可训练出对光子加速器硬件误差鲁棒的大规模AI模型（最多130万参数），实现零接触部署。

    

    光子张量列车AI加速器有望降低AI模型推理的能耗和计算成本。然而，硬件的非理想性会引入误差，当模型部署在光子加速器上时会显著降低模型精度，尤其是对于大型模型。虽然可以通过对所有非理想性进行表征来部分缓解这些误差，但这需要对每个加速器芯片进行耗时且成本高昂的校准。我们展示了一个数字孪生框架，以硬件感知的方式训练误差鲁棒的AI模型，从而实现零接触部署，即无需对单个芯片进行校准。针对假设典型非理想性的机器视觉任务，我们在仿真中演示了对应于多达130万参数的多层感知机的张量列车模型，在无需任何校准的情况下部署到光子加速器上。对于Fashion-MNIST数据集，90%的仿真光子芯片达到了精度偏差在2个百分点以内的表现。

    arXiv:2612.36956v1 Announce Type: cross  Abstract: Photonic tensor train AI accelerators promise to reduce the energy demand and computation cost of inference for AI models. However, hardware non-idealities introduce errors that significantly deteriorate model accuracy when deployed on photonic accelerators, especially for large models. While errors can be partly mitigated by characterizing all non-idealities, this requires time- and cost-intensive calibration for each individual accelerator chip. We demonstrate a digital twin framework for training error-robust AI models in a hardware-aware way for zero-touch deployment, i.e., without individual chip calibration. For machine vision tasks assuming typical non-idealities, we demonstrate in simulation tensor train models corresponding to multilayer perceptrons with up to 1.3 million parameters deployed on photonic accelerators without any calibration. For Fashion-MNIST, 90% of simulated photonic chips achieve an accuracy within 2 percent
    
[^69]: CoRe-WAM：面向高效世界-动作模型的条件对齐蒸馏与循环动作精炼

    CoRe-WAM: Condition-Aligned Distillation and Recurrent Action Refinement for Efficient World-Action Models

    [https://arxiv.org/abs/2612.36925](https://arxiv.org/abs/2612.36925)

    提出CoRe-WAM框架，通过条件对齐分布匹配蒸馏（CA-DMD）解决训练与推理时视频条件不一致的问题，并结合循环动作精炼机制，实现高效的世界-动作模型少步推理。

    

    世界-动作模型将世界预测与动作生成相结合，但迭代采样会在闭环控制过程中增加推理延迟。本文专注于顺序式建模方式，即先预测未来视频，然后基于这些视频生成动作，而非联合采样两种模态。分布匹配蒸馏（DMD）提供了一种通过分布级监督训练少步生成器来加速这两个阶段的方法。然而，直接采用分支式DMD适配并在动作匹配中保留真实视频作为条件，会与推理时使用的学生模型生成的未来视频产生不匹配。此外，仅靠视频分布匹配无法为更新预测的未来视频提供显式的动作级反馈。为解决这些问题，我们提出了CoRe-WAM，一个将条件对齐分布匹配蒸馏（CA-DMD）与循环动作精炼相结合的框架（原文摘要在此处截断）。

    arXiv:2612.36925v1 Announce Type: cross  Abstract: World-Action Models (WAMs) integrate world prediction with action generation, but iterative sampling increases inference latency during closed-loop control. In this paper, we focus on the sequential formulation, which first predicts future videos and then generates actions conditioned on them, rather than jointly sampling both modalities. Distribution Matching Distillation (DMD) offers a way to accelerate both stages by training few-step generators with distribution-level supervision. However, a direct branch-wise DMD adaptation that retains ground-truth video conditioning for action matching introduces a mismatch with the student-generated futures used at inference. Moreover, video distribution matching alone provides no explicit action-level feedback for updating the predicted futures. To address these issues, we propose CoRe-WAM, a framework that combines Condition-Aligned Distribution Matching Distillation (CA-DMD) with Recurrent A
    
[^70]: 光滑凸目标函数的非收敛Nesterov轨迹

    Nonconvergent Nesterov Trajectories for Smooth Convex Objectives

    [https://arxiv.org/abs/2612.36924](https://arxiv.org/abs/2612.36924)

    本文通过构造光滑凸函数的反例证明，当阻尼参数 $\alpha<3$ 时Nesterov轨迹可以不收敛到单一点（聚点集可为整条线段甚至逃逸至无穷），从而确立了 $\alpha=3$ 是保证Nesterov流普遍点收敛的精确阈值。

    

    对于每个 $0<\alpha<3$，我们构造了一个光滑凸函数 $f:\R^2\to\R$，使得 $f$ 及其梯度均为全局Lipschitz的。$f$ 的极小值点集合构成一条线段，一条有界的Nesterov轨迹的聚点集合恰好是这整条线段，而其速度和目标函数值则收敛于零。我们还构造了一个具有相同Lipschitz性质的光滑凸目标函数，其极小值点集合构成一条射线，且轨迹逃逸至无穷远处。我们的结果表明，即使对于具有全局Lipschitz梯度和紧极小值点集的光滑凸目标函数，$\alpha=3$ 也是Nesterov流普遍点收敛性的精确阈值。

    arXiv:2612.36924v1 Announce Type: cross  Abstract: For every $0<\alpha<3$, we construct a smooth, convex function $f:\R^2\to\R$ such that both $f$ and its gradient are globally Lipschitz. The minimizers of $f$ form a line segment, and a bounded Nesterov trajectory has this entire segment as its set of accumulation points, while its velocity and objective values converge to zero. We also construct a smooth convex objective with the same Lipschitz properties for which the minimizers form a ray and the trajectory escapes to infinity. Our results show that $\alpha=3$ is the sharp threshold for universal point convergence of Nesterov flow even for smooth convex objectives with globally Lipschitz gradients and compact minimizer sets.
    
[^71]: 学会超越：基于锚定反馈训练工具使用智能体

    Learning to Surpass: Training Tool-Using Agents with Anchored Feedback

    [https://arxiv.org/abs/2612.36912](https://arxiv.org/abs/2612.36912)

    该论文提出“锚定比较反馈”训练方法，让工具使用智能体在满足硬约束的前提下通过比较式LLM裁判超越参考计划而非模仿它，在TripTailor旅行规划基准上将最终成功率从模仿学习的43.7%大幅提升至80.1%。

    

    当高质量的演示仅以最终结果的形式存在、而缺少产生这些结果的中间工具调用轨迹时，训练用于规划的工具使用智能体极具挑战。一种常见的应对方式是对轨迹进行插补并应用模仿学习，但这种方法是间接的，且在结构上只能匹配参考方案而无法超越它。我们提出锚定式比较反馈：不再模仿参考计划，而是训练智能体在满足硬约束的前提下，在比较式LLM裁判的评判下去超越参考计划。锚点提供了稳定的优化目标，而对两个以相同方式渲染的计划进行比较则可抵消裁判的表面偏见。在TripTailor这一工具增强的旅行规划基准上，锚定GRPO实现了80.1%的最终成功率，而在插补轨迹上进行模仿学习仅为43.7%，且在约束满足和LLM裁判偏好两方面均取得提升，这些收益在不同裁判模型家族和评分标准之间保持一致……（摘要此处被截断）

    arXiv:2612.36912v1 Announce Type: new  Abstract: Training tool-using agents for planning is challenging when high-quality demonstrations exist only as final outcomes without the intermediate tool traces that produced them. A common response is to impute traces and apply imitation learning, but this approach is indirect and structurally limited to matching the reference rather than improving upon it. We propose anchored comparative feedback: rather than imitating a reference plan, we train agents to surpass it under a comparative LLM judge while satisfying hard constraints. The anchor provides a stable optimization target, and comparing two identically rendered plans neutralizes surface-level judge biases. On TripTailor, a tool-augmented travel planning benchmark, anchored GRPO achieves 80.1% final success rate compared to 43.7% for imitation learning on imputed traces, with gains on both constraint satisfaction and LLM-judged preference that persist across judge families, rubrics, and 
    
[^72]: DepthQuant：面向混合精度比特分配的深度误差传播方法

    DepthQuant: Depth Error Propagation for Mixed-Precision Bit Allocation

    [https://arxiv.org/abs/2612.36908](https://arxiv.org/abs/2612.36908)

    DepthQuant提出了一种以深度误差传播为信号的混合精度量化方法，通过衡量精度变化对更深层及最终模型输出的影响来分配比特预算，克服了传统单层方法忽略深层信息的局限。

    

    混合精度量化在固定比特预算下为大语言模型的每个单元分配比特宽度，但目前大多数方法仅依据单层信息来决定分配方式，其性能远未达到全精度水平。造成这种情况的部分原因可能是单层方法遗漏了来自更深层次的信息：相似的量化误差可能在模型输出端产生不同的响应。为解决这一问题，我们提出了DepthQuant，一种以深度误差传播作为驱动比特分配信号的混合精度量化方法。通过测量每次精度变化在下一层引起的响应及其对模型输出的改变程度，DepthQuant将比特预算分配给那些增加精度能够最大程度减少该测量变化的地方。基于这一原则，DepthQuant引入了一个连贯的多尺度设计：短深度响应评分根据精度变化在下一层引起的响应对其进行排序，全深度……

    arXiv:2612.36908v1 Announce Type: cross  Abstract: Mixed-precision quantization assigns a bit width to each unit of a large language model under a fixed bit budget, but most current methods decide the allocation from single-layer information and fall well short of full precision. This may be partly because single-layer methods miss information from deeper layers: similar quantization errors can produce different responses at the model output. To address this, we propose DepthQuant, a mixed-precision quantization method that uses depth error propagation as the signal that drives the bit allocation. By measuring the response each precision change induces one layer deeper and how much it changes the model output, DepthQuant spends the bit budget where more precision reduces that measured change the most. Built on this principle, DepthQuant introduces a cohesive multi-scale design: short-depth response scoring ranks precision changes by the response they induce one layer deeper, full-depth
    
[^73]: 马尔可夫等价下的反事实识别

    Counterfactual Identification under Markov Equivalence

    [https://arxiv.org/abs/2612.36892](https://arxiv.org/abs/2612.36892)

    本文提出了在仅有PAG（部分祖先图）而非确切因果图时识别联合反事实查询的可靠且完备算法，并进一步扩展到以事实证据为条件的反事实查询。

    

    反事实识别研究的问题是：关于某个假设情景的“如果……会怎样”式提问（即反事实查询）的答案，能否由可用的数据和因果假设唯一确定。现有工作在真实因果图已知的情况下提供了完备的反事实识别算法。然而，在存在潜在混杂因子的情况下，观测性因果发现通常只能给出因果图的马尔可夫等价类（MEC），并以部分祖先图（PAG）来表示。在本文中，我们提出了一种可靠且完备的算法，用于在无选择变量的条件下，从PAG和正的观测分布中识别联合反事实查询。我们进一步将研究结果扩展到以事实证据为条件的联合反事实查询。

    arXiv:2612.36892v1 Announce Type: new  Abstract: Counterfactual identification asks whether the answer to a counterfactual query---a ``what if'' question about a hypothetical scenario---is uniquely determined by the available data and causal assumptions. Existing work provides complete counterfactual identification algorithms when the true causal diagram is known. However, observational causal discovery in the presence of latent confounding may provide only a Markov equivalence class (MEC) of the causal diagram, represented by a partial ancestral graph (PAG). In this paper, we introduce a sound and complete algorithm for identifying joint counterfactual queries from a PAG and a positive observational distribution in the absence of selection variables. We further extend our results to joint counterfactual queries conditioned on factual evidence.
    
[^74]: 利用随机图分离在线可学习性与隐私可学习性

    Separating Online and Private Learnability Using Random Graphs

    [https://arxiv.org/abs/2612.36889](https://arxiv.org/abs/2612.36889)

    该论文利用随机图构造反例，解决了差分隐私PAC学习中的三个开放问题，证明在线可学习性与隐私可学习性的等价性在全多类和部分二元概念类中均不成立，且有限的Littlestone维数与单调维数不足以保证隐私k-列表可学习性。

    

    我们解决了差分隐私PAC学习中的三个开放问题。首先，我们构造了一个具有无界标签空间且Littlestone维数为2的全多类概念类，它不是近似隐私PAC可学习的。与之形成对比的是，每个Littlestone维数至多为1的全多类概念类都是近似隐私PAC可学习的，即使标签空间没有任何限制。其次，我们构造了一个Littlestone维数为1的部分二元概念类，它不是近似隐私PAC可学习的，而每个维数为0的此类概念类都是可学习的。这两个结果表明，全二元概念类上在线可学习性与隐私可学习性之间的等价关系并不能推广到这两种设定，从而解决了Fioravanti等人（2024）提出的两个开放问题。最后，我们回答了Hanneke等人（2025）的一个问题，证明了有限的k-Littlestone维数和k-单调维数加在一起并不足以保证隐私k-列表可学习性。

    arXiv:2612.36889v1 Announce Type: new  Abstract: We resolve three open problems in differentially private PAC learning. First, we construct a total multiclass concept class with an unbounded label space and Littlestone dimension two that is not approximately privately PAC learnable. In contrast, every total multiclass class of Littlestone dimension at most one is approximately privately PAC learnable, even with no bound on the label space. Second, we construct a partial binary concept class of Littlestone dimension one that is not approximately privately PAC learnable, whereas every such class of dimension zero is. These two results show that the equivalence between online and private learnability for total binary classes does not extend to either setting, resolving two questions left open by Fioravanti et al. (2024). Finally, we answer a question of Hanneke et al. (2025) by showing that finite $k$-Littlestone and $k$-monotone dimensions do not together suffice for private $k$-list lea
    
[^75]: 具有污染观测的变点数量保形推断

    Conformal Inference on the Number of Changepoints with Corrupted Observations

    [https://arxiv.org/abs/2612.36880](https://arxiv.org/abs/2612.36880)

    本文提出加权变点数量保形下界方法W-CLOCC及其元学习变体MW-CLOCC，通过对分类器不确定性高的观测降权，在观测数据受到未知比例污染的情况下仍能保持有限样本、无分布假设的变点数量下界保证。

    

    检测系统统计行为的变化是监控领域的核心问题，而变化的数量通常是未知的。变点数量的保形下界方案（CLOCC）能够在有限样本、无分布假设的保证下返回该数量的下界。然而，真实序列中经常包含异常值，这些异常值会替代随机比例的样本。尽管CLOCC的保证在数据污染下仍然成立，但其下界可能低于真实的变点数量，因为污染削弱了排除较小变点数量所需的证据。本文提出了加权CLOCC（W-CLOCC），该方法对分类器不确定性较高的观测赋予较低的权重，并被证明能够保持CLOCC的保证。由于被污染样本的比例通常是未知的，元学习W-CLOCC（MW-CLOCC）进一步对不确定性模型进行微调，从而无需事先了解该污染比例。在CIFAR-100上的实验表明

    arXiv:2612.36880v1 Announce Type: new  Abstract: Detecting changes in the statistical behavior of a system is a core problem in monitoring, where the number of changes is often unknown. The Conformal LOwer bound on Changepoint Count (CLOCC) scheme returns a lower bound on this number with a finite-sample, distribution-free guarantee. Real sequences, however, frequently contain outliers that replace a random fraction of the samples. While the guarantee of CLOCC is preserved under corruption, the bound can fall below the true number of changepoints, since corruption weakens the evidence needed to rule out smaller counts. This paper proposes weighted CLOCC (W-CLOCC), which downweights observations with high classifier uncertainty and is proved to retain the guarantee of CLOCC. Since the fraction of corrupted samples is typically unknown, meta-learning W-CLOCC (MW-CLOCC) further fine-tunes the uncertainty model so that no knowledge of this fraction is needed. Experiments on CIFAR-100 show 
    
[^76]: 面向开放世界听觉注意力解码的信息凝缩脑电表征

    Information-Condensed EEG Representations for Open-World Auditory Attention Decoding

    [https://arxiv.org/abs/2612.36856](https://arxiv.org/abs/2612.36856)

    提出BottleFlow框架，通过时空瓶颈凝缩任务相关信息并利用特征驱动的动态路由机制进行分布自适应变换，学习可泛化的脑电表征，从而实现开放世界场景下鲁棒的听觉注意力解码。

    

    基于脑电图（EEG）的听觉注意力解码（AAD）在开放世界场景中仍然充满挑战。脑电信号固有的低信噪比（SNR），加上声学条件和被试差异所引起的不可预测的分布偏移，严重降低了跨试次和跨被试设置下的解码性能。为了应对这一挑战，我们提出了BottleFlow，一个建立在信息凝缩基础上的鲁棒AAD框架，旨在通过精细化表征和实现分布自适应变换来学习可泛化的脑电表征。首先，BottleFlow引入了时空瓶颈来抑制噪声并获得紧凑的与任务相关的表征。其次，BottleFlow进一步结合了特征驱动的动态路由机制，根据输入特征的潜在分布特性自适应地选择变换路径，从而……

    arXiv:2612.36856v1 Announce Type: cross  Abstract: Auditory attention decoding (AAD) from electroencephalography (EEG) remains challenging in open-world scenarios. The inherently low signal-to-noise ratio (SNR) of EEG signals, together with unpredictable distribution shifts induced by variations in acoustic conditions and subjects, severely degrades decoding performance in cross-trial and cross-subject settings. To address this challenge, we propose BottleFlow, a robust AAD framework built upon information condensation, designed to learn generalizable EEG representations by refining representation and enabling distribution-adaptive transformations. First, BottleFlow introduces a spatiotemporal bottleneck to suppress noise and obtain compact task-relevant representations. Second, BottleFlow further incorporates a feature-driven dynamic routing mechanism, which adaptively selects transformation paths according to the latent distributional characteristics of the input features, thereby im
    
[^77]: 通过自蒸馏扩展Hessian原子间势

    Scaling Hessian Interatomic Potentials via Self-Distillation

    [https://arxiv.org/abs/2612.36853](https://arxiv.org/abs/2612.36853)

    该论文提出HIP-UMA和HIP-Orb，通过自蒸馏策略——即利用仅在能量和力上训练的势模型已能产生准确Hessian这一发现，让现有模型同时提供表示和训练标签——将等变Hessian头附加到冻结的基础势骨干网络上，以低成本实现了兼具DFT精度、高速度和广泛化学覆盖性的分子Hessian预测。

    

    分子Hessian（能量的二阶导数）对于几何优化、振动光谱、自由能和过渡态搜索至关重要，然而目前没有任何方法能同时兼具精度、速度和化学覆盖广度。半经验方法速度快但不准确，而基础势的自动微分虽能达到密度泛函理论（DFT）的精度，但随体系规模的扩展性很差。先前的Hessian原子间势（HIP）虽速度快，但由于大规模生成DFT Hessian的成本过于高昂，只能覆盖小型中性有机分子。我们发现，仅在能量和力上训练的势已经能产生比半经验方法和低成本DFT方法更准确的Hessian，因此现有势模型可以同时提供分子表示和训练标签。我们提出了HIP-UMA和HIP-Orb，它们在冻结的UMA和OrbMol骨干网络上附加等变Hessian头，且不改变原有的能量和力预测。为了实现更广……（摘要此处被截断）

    arXiv:2612.36853v1 Announce Type: cross  Abstract: Molecular Hessians, the second derivatives of energy, are essential for geometry optimization, vibrational spectra, free energies, and transition-state search. Yet no method combines accuracy, speed, and chemical breadth. Semiempirical methods are fast yet inaccurate, whereas automatic differentiation of foundation potentials reaches density functional theory (DFT) accuracy but scales poorly with system size. Prior Hessian Interatomic Potentials (HIP) provide speed, yet cover only small neutral organics due to the prohibitive cost of generating DFT Hessians at scale. We find that potentials trained only on energies and forces already yield Hessians more accurate than semiempirical and low-cost DFT methods, so existing potentials can supply both representations and training labels. We present HIP-UMA and HIP-Orb, which attach equivariant Hessian heads to frozen UMA and OrbMol backbones without altering energies or forces. To achieve bro
    
[^78]: WhereMoves：通过预测运动将发生的位置，实现信息丰富且高效的点轨迹世界-动作模型

    WhereMoves: Informative and Efficient Point Trajectory WAMs by Anticipating Where Motion Will Occur

    [https://arxiv.org/abs/2612.36837](https://arxiv.org/abs/2612.36837)

    WhereMoves通过先预测未来有信息量的运动将发生的像素位置、再仅为这些少量关键像素生成轨迹并传播到冗余像素组，从而在提升信息量的同时大幅加速点轨迹世界-动作模型。

    

    世界-动作模型（WAMs）只有在能够预判场景中有信息量的变化时，才能对机器人发挥作用。点轨迹WAM提供了一种替代视频生成的方案，通过预测运动而不预测外观来推演未来。然而，我们观察到其启发式的像素选择方式在生成静态或冗余轨迹时会浪费计算资源，并使策略以无关运动为条件。我们提出WhereMoves，在预测未来运动如何展开之前，先学习未来运动将在何处发生。我们将其表述为一个联合任务：定位代表独特且有信息量的未来运动的像素，并将具有冗余未来运动的像素进行分组。我们通过为定位出的少量像素生成轨迹，然后将这些轨迹传播到同一运动组内的其他像素，将上述子任务结合起来。这将生成的轨迹数量与提供给策略的轨迹数量解耦，在提升策略性能的同时加速了WAM的运行。

    arXiv:2612.36837v1 Announce Type: cross  Abstract: World-action models (WAMs) are only useful for robots if they anticipate informative changes in the scene. Point trajectory WAMs offer an alternative to video generation by forecasting motion without predicting appearance. However, we observe that their heuristic pixel selection wastes compute when generating static or redundant trajectories and conditions policies on irrelevant motion. We introduce WhereMoves to learn where future motion will occur before predicting how it will unfold. We formulate this as jointly localizing pixels representing distinct and informative future motions and grouping pixels with redundant future motion. We combine these subtasks by generating trajectories for the small set of localized pixels and then propagating those trajectories to other pixels within each motion group. This decouples the number of generated trajectories from the number supplied to the policy, speeding up the WAM in addition to improvi
    
[^79]: 鲁棒马尔可夫决策过程的中心化凸 Q-形式化与原始-对偶一阶方法

    A Centered Convex $Q$-Formulation and Primal-Dual First-Order Methods for Robust MDPs

    [https://arxiv.org/abs/2612.36835](https://arxiv.org/abs/2612.36835)

    该论文提出了一种基于状态依赖中心的凸Q-形式化方法来解决熵正则化鲁棒MDP中数值尺度差异大的问题，并设计了先学习中心再用算子外推或Mirror-Prox细化的两阶段原始-对偶一阶方法，实现了O(1/T)动作值误差与O(1/T²)正则化鲁棒策略损失的收敛保证。

    

    熵正则化鲁棒马尔可夫决策过程的凸形式化在状态值差异较大时可能难以数值求解。我们针对具有(s,a)-矩形Kullback-Leibler模糊集的有限折扣问题，推导出一个精确的凸Q-形式化。我们通过相对于一个状态依赖的中心来表达状态值和动作值，从而控制数值尺度。我们的两阶段原始-对偶方法先学习该中心，然后使用算子外推或Mirror-Prox方法对解进行细化。在精确预言机、Lipschitz鞍算子以及适当步长的条件下，对T次细化迭代取平均可获得O(1/T)的动作值误差，以及在固定正则化下O(1/T²)的正则化鲁棒策略损失。我们将该形式化扩展到状态级策略约束情形，并为基于样本的Mirror-Prox方法的期望策略损失提供了界。在四个基准环境上的实验表明，自适应重新中心化在固定计算预算下提升了求解精度。

    arXiv:2612.36835v1 Announce Type: cross  Abstract: Convex formulations of entropy-regularized robust Markov decision processes can be difficult to solve numerically when state values differ widely. We derive an exact convex $Q$-formulation for finite discounted problems with $(s,a)$-rectangular Kullback-Leibler ambiguity sets. We control the scale by expressing state and action values relative to a state-dependent center. Our two-phase primal-dual method learns this center and then refines the solution using operator extrapolation or Mirror-Prox. With exact oracles, a Lipschitz saddle operator, and suitable step sizes, averaging $T$ refinement iterates yields $O(1/T)$ action-value error and $O(1/T^2)$ regularized robust policy loss at fixed regularization. We extend the formulation to statewise policy constraints and bound the expected policy loss of sample-based Mirror-Prox. Across four benchmark environments, adaptive recentering improves accuracy under a fixed budget. Given the same
    
[^80]: 生成多个动作，执行一个：面向LLM智能体强化学习的经验引导动作选择

    Generate Multiple Actions, Execute One: Experience-Guided Action Selection for LLM Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.36829](https://arxiv.org/abs/2612.36829)

    该论文提出经验引导动作选择（EGAS），利用历史状态-动作结果构成的经验池，在不增加额外环境交互成本的前提下引导LLM智能体的动作选择与策略学习，从而提升强化学习中的信用分配效果。

    

    组内组策略优化通过比较在同一状态下已经执行过的动作的回报，改进了LLM智能体强化学习中的信用分配。比较更多的候选动作可以改进动作选择并提供额外的学习信号。然而，直接为每个候选动作获取终止反馈需要完成一条单独的下游轨迹，这涉及大量额外的环境交互。为了避免这种成本，我们提出了经验引导动作选择（EGAS），该方法利用历史状态-动作结果构建的经验池来同时指导动作选择和策略学习。在某个状态下，EGAS使用经验池来估计某个替代动作是否比最初生成的动作更有可能带来任务成功。当出现这种情况时，EGAS会从当前策略生成额外的候选动作，并选择其中最有可能成功的动作。

    arXiv:2612.36829v1 Announce Type: new  Abstract: Group-in-Group Policy Optimization (GiGPO) improves credit assignment in reinforcement learning for LLM agents by comparing the returns of actions already executed at the same state. Comparing more candidate actions could improve action selection and provide additional learning signals. However, directly obtaining terminal feedback for each candidate requires completing a separate downstream trajectory, which involves many additional environment interactions. To avoid this cost, we introduce Experience-Guided Action Selection (EGAS), a method that uses an experience pool of historical state-action outcomes to guide both action selection and policy learning. At the state, EGAS uses the experience pool to estimate whether an alternative action could be more likely to lead to task success than the initially generated action. When this is the case, EGAS generates additional candidates from the current policy and selects the action with the h
    
[^81]: 面向学习世界模型实时规划的认证式方向性重筛选

    Certified Directional Re-Screening for Real-Time Planning With Learned World Models

    [https://arxiv.org/abs/2612.36767](https://arxiv.org/abs/2612.36767)

    该论文提出认证式方向性重筛选方法，通过将轨迹代价分解为平滑项与单调障碍项并利用每周期一次的轨迹敏感度构建确定性下界证书，使基于学习世界模型的采样式模型预测控制能够在不改变决策的前提下安全丢弃被剪枝的候选，同时证明基于范数的触发器在高维安全边界附近不可靠。

    

    基于学习世界模型的采样式模型预测控制会对一组候选动作序列进行评分，保留少量幸存者，并可能在下一个周期到来之前接受若干次状态更新。仅对幸存者重新评分可能会错过更好的、已被剪枝的候选；而重新评分整个候选库则会重复大部分计算工作。我们探讨的问题是：在什么条件下可以在不改变最终决策的前提下丢弃一个被剪枝的候选。我们首先证明基于范数的触发器并不适合这一任务：在安全边界附近，即使按梯度范数进行缩放，一个不会遗漏任何切换的各向同性触发器，其触发概率也会随着维度增长而趋近于1。随后我们提出认证式方向性重筛选方法：每条轨迹的代价被分解为平滑部分与单调（可能不连续）的障碍项，且每个周期仅计算一次的轨迹敏感度能够在状态更新后给出代价变化的下界。基于逐层曲率界的确定性证书……

    arXiv:2612.36767v1 Announce Type: new  Abstract: Sampling-based model predictive control with a learned world model scores a library of candidate action sequences, keeps a few survivors, and may receive several state updates before the next cycle. Re-scoring only the survivors can miss a better pruned candidate; re-scoring the whole library repeats most of the work. We ask when a pruned candidate can be discarded without changing the decision. We first show that norm-based triggers are ill-suited to this task: near a safety boundary, an isotropic trigger that never misses a switch fires with probability tending to one as the dimension grows, even when scaled by the gradient norm. We then propose certified directional re-screening. Each trajectory cost is split into a smooth part and monotone, possibly discontinuous, barrier terms, and trajectory sensitivities computed once per cycle give lower bounds after the update. A deterministic certificate based on layerwise curvature bounds of t
    
[^82]: 面向图上多元时间序列的保形预测

    Conformal Prediction for Multivariate Time Series over Graphs

    [https://arxiv.org/abs/2612.36762](https://arxiv.org/abs/2612.36762)

    该论文提出了一种面向图上多元时间序列预测的图感知保形预测方法，通过图正则化估计椭球形的非一致性分数，并设计了滑动窗口等新颖的保形预测程序来实现覆盖保证。

    

    保形预测（CP）是一种无需模型的不确定性量化框架，能够产生具有覆盖保证的预测区域。在本工作中，我们研究保形预测在图上多元时间序列预测任务中的应用。我们提出了新的图感知非一致性分数，其椭球形状通过图正则化由少于节点数的残差估计得到。这种形状正则化被视为对预测残差进行基于图的加性和乘性随机扰动后的平均。其中，加性扰动对应于预测残差的图滤波，使形状向图先验收缩；而乘性扰动则保留邻近节点之间的相关性，并减弱远距离节点之间的相关性。我们将所得分数用于两种新颖的保形预测程序中。一种滑动窗口方案从最近残差的窗口重新计算预测区域。我们建立了其……

    arXiv:2612.36762v1 Announce Type: new  Abstract: Conformal prediction (CP) is a model-free uncertainty quantification framework that produces prediction regions with guaranteed coverage. In this work, we study CP in forecasting tasks for multivariate time series over graphs. We propose new graph-aware non-conformity scores whose ellipsoidal shape is estimated from fewer residuals than nodes via graph regularization. The shape regularization is viewed as averaging over graph-informed additive and multiplicative random perturbations of the prediction residuals. Additive perturbations, which correspond to graph filtering of the prediction residuals, shrink the shape toward a graph prior, whereas multiplicative perturbations preserve correlations between nearby nodes and attenuate those between distant ones. We use the resulting scores in two novel conformal procedures. A sliding-window scheme recomputes the prediction region from a window of the most recent residuals. We establish its fin
    
[^83]: 测量与改进稀疏自编码器的单语义性

    Measuring and Improving Sparse Autoencoder Monosemanticity

    [https://arxiv.org/abs/2612.36745](https://arxiv.org/abs/2612.36745)

    该论文提出了一种简单有效的方法来度量稀疏自编码器特征的单语义性，并据此改进SAE的训练，使其学到的特征更加单语义、更可解释。

    

    稀疏自编码器（SAE）近来在机械可解释性领域受到了广泛关注，作为一种有前景的工具用于解释大语言模型（LLM）的内部表示，因为它们能够将密集的LLM激活分解为更单语义、更可解释的特征。然而，大多数现有SAE的训练目标主要聚焦于重建保真度和稀疏性，而没有显式地鼓励语义解耦。因此，许多SAE特征在严格意义上并非单语义：单个特征往往会响应多个不相关的模式，这既限制了SAE特征的可解释性，也限制了特征层面模型干预的有效性。在本文中，我们研究了SAE所学特征的单语义性。具体而言，我们首先引入了一个简单的单语义性度量指标，通过计算……（摘要截断）

    arXiv:2612.36745v1 Announce Type: cross  Abstract: Sparse autoencoders (SAEs) have recently attracted substantial attention in the field of mechanistic interpretability as a promising tool for interpreting the internal representations of large language models (LLMs), due to their ability to decompose dense LLM activations into more monosemantic and interpretable features. However, the training objectives of most existing SAEs primarily focus on reconstruction fidelity and sparsity, without explicitly encouraging semantic disentanglement. As a result, many SAE features are not monosemantic in a strict sense: a single feature often responds to multiple unrelated patterns, which limits both interpretability of SAE features and the effectiveness of feature-level model interventions. In this paper, we investigate the monosemanticity of features learned by SAEs. Specifically, we first introduce a simple monosemanticity metric that measures the monosemanticity of a feature by computing the si
    
[^84]: 在含未观测节点的图上学习哈密顿动力学

    Learning Hamiltonian dynamics on graphs with unobserved nodes

    [https://arxiv.org/abs/2612.36737](https://arxiv.org/abs/2612.36737)

    该论文提出GNHODE框架，通过基于滚动推演的训练策略和图神经网络对隐藏节点初始状态的推断，实现了对含未观测节点的图结构哈密顿系统的学习。

    

    物理知识驱动的机器学习是从数据中学习动力物理系统的常用方法，因为融入领域知识可以约束模型的解空间并提升长时程预测精度。然而，许多物理知识驱动的模型，包括哈密顿神经网络，要求系统的完整状态空间可被观测，且只能应用于与其训练时规模相同的系统。在此，我们提出了图神经哈密顿常微分方程，这是一个用于学习部分节点从未被观测到的图结构哈密顿系统的框架。该方法采用一种灵活的基于滚动推演的训练过程，使损失函数可以仅在观测节点上计算。隐藏节点的初始状态要么是已知的，要么由一个单独的图神经网络从观测节点轨迹的短历史数据中推断得到。我们在非线性系统上对该方法进行了评估……

    arXiv:2612.36737v1 Announce Type: new  Abstract: Physics-informed machine learning is a common approach for learning dynamical physical systems from data, since incorporating domain knowledge can constrain the solution space of the model and improve long-horizon accuracy. However, many physics-informed models, including Hamiltonian neural networks, require the full state space of the system to be observed, and can only be applied to systems of the same size as they were trained on. Here, we introduce graph neural Hamiltonian ordinary differential equations (GNHODE), a framework for learning graph-structured Hamiltonian systems where some nodes are never observed. This is done by using a flexible rollout-based training procedure that allows the loss to be evaluated on observed nodes only. The initial state of the hidden nodes is either known or inferred by a separate graph neural network from a short history of the trajectories of the observed nodes. We evaluate the method on nonlinear 
    
[^85]: 专家、通才还是蒸馏？面向规划的强化学习后训练配方

    Experts, Generalists, or Distillation? Reinforcement Learning Post-Training Recipes for Planning

    [https://arxiv.org/abs/2612.36734](https://arxiv.org/abs/2612.36734)

    本文基于开放权重模型开展实证研究，系统考察专家模型、通才模型与蒸馏等不同强化学习后训练配方对大语言模型规划能力提升的作用。

    

    大语言模型（LLM）的规划能力近来有所提升，其中最大的提升出现在推理模型问世之后。然而，这种提升背后的原因尚未被完全理解。前沿模型所使用的训练配方很少向公众公开，其数据配比也常常保密。在本文中，我们基于开放权重模型给出实证结果，以更好地理解大语言模型如何提升其规划能力。我们聚焦于强化学习（RL）后训练——这一训练阶段最常被认为是大语言模型在推理任务上取得进步的关键。我们研究了三种不同的强化学习后训练配方。第一，我们研究将其用于训练专家模型，即为单一领域训练一个模型，这类似于规划领域中最常见的做法，即学习针对单一领域的启发式函数、策略或其他知识来源。第二，（原文在此处截断）

    arXiv:2612.36734v1 Announce Type: new  Abstract: LLMs have recently improved in their planning capabilities. The biggest improvements have occurred since reasoning models came into play. However, the reason for this improvement is not fully understood. Training recipes used for frontier models are rarely available to the public, and their data mixtures are often kept secret. In this paper, we present empirical results with open-weight models to better understand how LLMs can improve their planning capabilities. We focus on reinforcement learning (RL) post-training, the training stage most frequently credited with improvements in reasoning tasks for LLMs. We study three different recipes for RL post-training. First, we study its use for training expert models, where one model is trained for a single domain. This is analogous to the most common approaches in planning, where we try to learn a heuristic function, a policy, or another source of knowledge targeted to a single domain. Second,
    
[^86]: 打破链条，获取裕度：大语言模型多步推理的理论

    Break the Chain, Gain a Margin: A Theory of Multi-Step Reasoning in LLMs

    [https://arxiv.org/abs/2612.36729](https://arxiv.org/abs/2612.36729)

    该论文提出了一个基于图论的大语言模型多步推理理论，证明模型虽然能内部识别长推理链，但链条越长区分真假推理连接的置信度越低，据此提出将长链分解为短段以增大训练间隔的多步推理原则，并在PHyRR强化学习框架中加以实现。

    

    尽管通过强化学习（RL）在检索增强推理方面取得了进展，但语言模型在何时以及为何在多步推理中遇到困难仍不清楚。我们使用基于图的数学框架来研究这一问题，其中语言模型（LM）通过将语句作为节点、正确的连接作为边来识别有效的推理步骤。我们提出了一个关键的理论结果，表明此类语言模型能够在内部识别长推理链。然而，在没有多步推理的情况下，它们在区分真假连接时的置信度（间隔/margin）会随着链条变长而下降，使得长距离依赖越来越容易出错。受此分析的启发，我们为多步推理建立了理论原则，即将长链条分解为具有更大训练间隔的较短片段。我们在PHyRR（计划条件化超图检索推理，Plan-Conditioned Hypergraph Retrieval-Reasoning）中实例化了这些原则，这是一个面向问答任务的强化学习框架。

    arXiv:2612.36729v1 Announce Type: cross  Abstract: Despite advances in retrieval-augmented reasoning through reinforcement learning (RL), it remains unclear when and why language models struggle with multi-step reasoning. We study this issue using a graph-based mathematical framework, in which a language model (LM) identifies valid reasoning steps by using statements as nodes and correct links as edges. We present a key theoretical result suggesting that such LMs are capable of internally identifying long reasoning chains. However, without multi-step reasoning, their confidence (margin) in distinguishing true from false links decreases as chains grow longer, making long-range dependencies increasingly error-prone. Motivated by this analysis, we develop theoretical principles for multi-step reasoning that break long chains into shorter segments with larger training margins. We instantiate these principles in PHyRR (Plan-Conditioned Hypergraph Retrieval-Reasoning), a RL framework for que
    
[^87]: 用于可泛化电网表示的时空GraphSAGE框架

    Spatio-Temporal GraphSAGE Framework for Generalizable Power Grid Representations

    [https://arxiv.org/abs/2612.36724](https://arxiv.org/abs/2612.36724)

    提出了一种异构时空GraphSAGE框架，通过融合时间行为、物理属性和网络上下文来学习电网元素的通用表示，在多任务上达到与专用基线相当的性能，并实现了对未见电网的零样本迁移。

    

    为了满足电网基础模型对可泛化表示的需求，我们提出了一种异构GraphSAGE框架，该框架通过将时间行为和物理属性与通过边消息传递获得的网络上下文相结合，学习用于电网元素表示的令牌。该模型通过多目标联合训练以促进通用表示的形成，并在多时间尺度预测和状态估计任务上进行评估。在两个ACTIVSg电网上，该模型在大多数情况下实现了与任务特定基线相当的性能，同时支持向未见过的电网进行零样本迁移。结果表明，所学习到的表示可以跨任务和跨拓扑结构应用，但其在未见电网上的表示质量仍需进一步的证据验证。

    arXiv:2612.36724v1 Announce Type: cross  Abstract: To address the need for generalizable representation in foundational grid models, we propose a heterogeneous GraphSAGE framework that learns tokens for grid elements representation by combining temporal behaviour and physical attributes with network context obtained through edge message passing. The model is jointly trained with multiple objectives to encourage general-purpose representations, and is evaluated on multi-horizon forecasting and state estimation. Across two ACTIVSg grids, the model achieves in most cases performance comparable to task specific baselines while supporting zero-shot transfer to an unseen grid. The results suggest that the learned representations can be applied across tasks and topologies, but their quality on unseen grids needs further evidence.
    
[^88]: CS-OPD：基于校准集合监督的在策略蒸馏

    CS-OPD: On-Policy Distillation with Calibrated Set Supervision

    [https://arxiv.org/abs/2612.36722](https://arxiv.org/abs/2612.36722)

    CS-OPD将在策略蒸馏中的负反馈重新表述为校准集合监督，通过自适应匹配学生局部分数尺度并集中强化支撑不足的教师候选动作，实现有向概率重分配，兼顾条件拟合与任务准确率。

    

    在策略蒸馏（OPD）中，采样token的负反馈只会抑制教师不偏好的动作，却未指明哪些替代动作应当获得概率、应获得多少概率。我们提出CS-OPD，将负反馈重新表述为校准集合监督，以实现有向的概率重分配。我们的诊断分析表明，未校准的质量目标对教师分布的集中程度较为敏感，而引入集合内的教师匹配虽能改善条件拟合，却会降低任务准确率。CS-OPD将教师参考适配到学生模型的局部分数尺度上，选择支撑不足的教师候选动作，并通过伯努利目标匹配它们的集体概率。学生在集合内的概率分配上保持自由，同时正反馈机制继续强化已采样的token。我们建立了该方法的信息投影解释，并推导出了局部logit梯度L1范数之间的精确关系（摘要原文在此处截断）。

    arXiv:2612.36722v1 Announce Type: cross  Abstract: Sampled-token negative feedback in on-policy distillation (OPD) suppresses teacher-disfavored actions without specifying which alternatives should receive probability or how much they should receive. We introduce CS-OPD, which reformulates negative feedback as calibrated set supervision for directed probability redistribution. Our diagnostics reveal that uncalibrated mass targets are sensitive to teacher concentration, while adding within-set teacher matching improves conditional fit yet lowers task accuracy. CS-OPD adapts the teacher reference to the student's local score scale, selects under-supported teacher candidates, and matches their collective probability through a Bernoulli objective. The student retains freedom over within-set allocation, while positive feedback continues to reinforce sampled tokens. We establish an information-projection interpretation and derive an exact relationship between the local logit-gradient $L_1$ n
    
[^89]: 消除捷径并不足够：审计图推理

    Removing Shortcuts Is Not Enough: Auditing Graph Reasoning

    [https://arxiv.org/abs/2612.36721](https://arxiv.org/abs/2612.36721)

    该论文通过审计受控链式跟随任务发现，即使消除了计数捷径线索并加入辅助边监督，模型准确率仍随推理距离增加而从接近100%骤降至24-32%，表明仅去除捷径不足以保证真正的图推理能力，基准准确率可能夸大模型的真实推理水平。

    

    当更简单的规则就能恢复标签时，推理基准的准确率可能会夸大预期能力。我们对合成的受控链式跟随（CCF）任务进行了审计，检验任务有效性、保留集上的习得能力以及受控外推能力，并在一个已发表图基准的探索性子集上单独测试标签充分性。在原始CCF中，目标是唯一只出现一次的实体；一个无参数的计数规则无需跟随边即可达到100%的准确率，而破坏这一线索的干扰探针会使检查点准确率下降至21-50%。一个排除了仅靠计数求解的受控两跳任务，在全部五个随机种子中都能被学习式绝对位置编码和旋转位置编码成功习得。在更大的任务上，辅助边监督将习得成功次数从2/5提升到5/5（学习式编码）、从4/5提升到5/5（RoPE），但在图规模和位置固定的情况下，准确率仍从查询距离为2时的接近100%下降到距离为3-4时的24-32%；事后对匹配消融……（摘要原文在此处截断）

    arXiv:2612.36721v1 Announce Type: new  Abstract: Reasoning benchmark accuracy can overstate intended ability when simpler rules recover the labels. We audit synthetic Controlled Chain-Following (CCF) tasks for task validity, held-out acquisition, and controlled extrapolation, and separately test label sufficiency on an exploratory slice of a published graph benchmark. In original CCF, the target is the only entity occurring once; a parameter-free counting rule reaches 100% without following edges, and distractor probes that break this cue drop checkpoint accuracy to 21-50%. A controlled two-hop task that rules out count-only solutions is acquired in all five seeds by both learned-absolute and rotary encodings. On a larger task, auxiliary edge supervision raises acquisition passes from 2/5 to 5/5 (learned) and 4/5 to 5/5 (RoPE), yet accuracy still falls from near 100% at query distance 2 to 24-32% at distances 3-4 with graph size and positions fixed; a post-hoc reuse of the matched-abla
    
[^90]: 通过谱容量重新思考持续学习中的方向约束

    Rethinking Directional Constraints in Continual Learning through Spectral Capacity

    [https://arxiv.org/abs/2612.36720](https://arxiv.org/abs/2612.36720)

    本文揭示了对立的方向约束持续学习方法之所以有效源于共同的谱效应，并证明仅通过LoRA秩等简单调度控制更新谱容量（谱能量与有效秩）即可匹配甚至超越原有方向约束方法的性能。

    

    基于子空间的持续学习方法以看似矛盾的方式约束更新方向：一些方法将任务更新隔离在正交子空间中以减少干扰，而另一些方法则鼓励子空间共享以促进知识迁移。尽管这些设计相互对立，这两类方法都表现出相似的更新谱模式，与无约束微调明显不同。为了分离这种谱效应，我们将每种方法的方向约束替换为一种训练时约束，该约束匹配其更新所记录的谱，同时保持更新方向不受约束。这种仅针对谱的干预达到甚至超越了原有方向约束方法的性能。我们进一步发现，精确匹配完整谱是不必要的：仅通过简单的训练因子调度（如LoRA秩）来控制更新的谱容量——以谱能量和有效秩来衡量——就已经能够显著提升持续学习性能。

    arXiv:2612.36720v1 Announce Type: cross  Abstract: Subspace-based continual learning methods constrain update directions in seemingly contradictory ways: some isolate task updates in orthogonal subspaces to reduce interference, whereas others encourage subspace sharing to promote transfer. Despite these opposing designs, both families exhibit similar update-spectrum patterns that differ markedly from unconstrained fine-tuning. To isolate this spectral effect, we replace each method's directional constraint with a training-time constraint that matches the spectrum recorded from its updates while leaving update directions unconstrained. This spectrum-only intervention matches or even surpasses the original direction-constrained methods. We further find that precise matching of the full spectrum is unnecessary: controlling only update spectral capacity, measured by spectral energy and effective rank, through simple schedules of training factors such as LoRA rank already substantially impr
    
[^91]: 锚点坍缩：过拟合的回归器使生成式降尺度过度自信

    Anchor Collapse: Overfit Regressors Make Generative Downscaling Overconfident

    [https://arxiv.org/abs/2612.36719](https://arxiv.org/abs/2612.36719)

    论文揭示了两阶段生成式降尺度中的“锚点坍缩”失败模式——当训练数据稀缺时，过拟合回归器的锚点会使扩散生成器坍缩到锚点上并产生严重过度自信的集合预报，同时提出了基于回归器训练/留出误差比的低成本诊断方法以及交叉拟合锚定的修复方案。

    

    两阶段生成器——由回归器预测一个锚点、扩散或流模型在锚点周围采样残差——是CorrDiff风格天气降尺度和残差扩散超分辨率方法的基础。我们发现了一种在训练数据稀缺时出现的失败模式：生成器从训练集中学习锚点可能偏差的程度，而恰恰在训练集上，过拟合的回归器几乎从不犯错。于是在新数据上，生成器会坍缩到锚点上，产生清晰、看似合理却严重过度自信的集合预报。我们将这一现象称为“锚点坍缩”，并证明它是可预测的：跨越不同的回归器检查点与架构，生成器的离散度-技巧比追踪着回归器的训练误差与留出误差之比，这一诊断仅需一次评估。解决办法是让生成器在与测试时锚点同样方式出错的锚点上训练。交叉拟合锚定方法为每个训练年份提供一个从未见过该年份数据的回归器所产生的锚点……（原文摘要在此处截断）

    arXiv:2612.36719v1 Announce Type: cross  Abstract: Two-stage generators, in which a regressor predicts an anchor and a diffusion or flow model samples the residual around it, underpin CorrDiff-style weather downscaling and residual diffusion for super-resolution. We identify a failure mode that appears when training data are scarce. The generator learns how wrong the anchor can be from the training set, exactly where an overfit regressor is almost never wrong. On new data it then collapses onto the anchor and produces sharp, plausible and badly overconfident ensembles. We call this anchor collapse and show that it is predictable: across regressor checkpoints and architectures, the generator's spread-skill ratio tracks the regressor's ratio of training to held-out error, a diagnostic that costs one evaluation. The fix is to train the generator on anchors that are wrong the way test-time anchors are. Cross-fitted anchoring gives every training year the anchor of a regressor that never sa
    
[^92]: 面向神经网络参数化偏微分方程约束优化的函数空间牛顿方法

    Function-Space Newton Methods for Neural-Network-Parametrized PDE-Constrained Optimization

    [https://arxiv.org/abs/2612.36709](https://arxiv.org/abs/2612.36709)

    该论文提出了一种“先优化后投影”的函数空间牛顿/Gauss-Newton方法，将无穷维优化格式Galerkin投影到神经网络参数化的广义切空间以求解PDE约束优化问题，同时保证稳定性在离散化过程中得以保持，显著提升了求解精度与计算效率。

    

    在本工作中，我们为求解基于神经网络函数类的偏微分方程约束优化问题开发了牛顿法和Gauss-Newton方法。通过采用“先优化后投影”的方法，我们在无穷维设定下推导优化算法。随后，将所得格式通过Galerkin投影到试探函数的广义切空间上，从而得到由最优性系统结构所引导的神经网络参数更新。我们特别关注底层函数空间公式的稳定性，以及这种稳定性在离散化过程中的保持。我们还进一步讨论了所得线性系统的数值求解策略。数值实验包括带控制约束和状态约束的椭圆最优控制问题，以及一个高维半线性椭圆控制问题。结果表明该方法在精度和计算效率方面均有显著提升。

    arXiv:2612.36709v1 Announce Type: cross  Abstract: In this work, we develop Newton and Gauss--Newton methods for solving PDE-constrained optimization problems with neural network classes. Pursuing an ``optimize-and-project'' approach, optimization algorithms are derived in an infinite-dimensional setting. Subsequently, the resulting schemes are Galerkin-projected onto the generalized tangent space of the ansatz resulting in neural network parameter updates informed by the structure of the optimality system. Particular attention is paid to the stability of the underlying function space formulations and to the preservation of this stability upon discretization. We further discuss numerical solution strategies for the resulting linear systems. Numerical experiments include elliptic optimal control problems with control and state constraints, as well as a high-dimensional semilinear elliptic control problem. The results demonstrate substantial improvements in accuracy and computational eff
    
[^93]: DRAFT-Solver：基于节点草拟的动态稀疏注意力

    DRAFT-Solver: Dynamic spaRse Attention via node draFTing

    [https://arxiv.org/abs/2612.36698](https://arxiv.org/abs/2612.36698)

    该论文提出 DRAFT-Solver，一种双尺度代理模型架构，它通过潜在标记实现全局信息交换，并直接从数据中学习动态选择固定预算的节点子集进行细粒度稀疏注意力，从而在大型非结构化网格上高效求解稳态PDE。

    

    在大型非结构化网格上学习稳态偏微分方程（PDE）的代理模型是一项具有挑战性的任务，因为相关的相互作用可能跨越整个求解域，而准确的预测通常只需要在与任务相关的局部区域进行额外计算。密集注意力虽然能够捕获长程依赖关系，但在大型离散化网格上变得不切实际；而稀疏和多尺度方法通常借助几何或物理先验来预先规定细尺度处理应在何处进行。为解决这些局限性，我们提出了 DRAFT-Solver（Dynamic spaRse Attention via node draFTing），这是一种直接从数据中学习计算资源分配方式的双尺度架构。DRAFT-Solver 将通过软构造的潜在标记（latent tokens）实现的全局信息交换，与在通过学习得到的固定预算节点子集上进行的细粒度自注意力相结合。标记路由和节点选择均通过端到端方式训练（摘要原文在此处截断）。

    arXiv:2612.36698v1 Announce Type: new  Abstract: Learning surrogate models for steady-state partial differential equations (PDEs) on large unstructured meshes represents a challenging task because relevant interactions may span the entire domain, while accurate predictions often require additional computation only in localized, task-dependent regions. Dense attention captures long-range dependencies but becomes impractical on large discretizations, whereas sparse and multiscale approaches commonly prescribe where fine-scale processing should occur using geometric or physical priors. To address these limitations, we introduce DRAFT-Solver (Dynamic spaRse Attention via node draFTing), a dual-scale architecture that learns its computational allocation directly from data. DRAFT-Solver combines global information exchange through softly constructed latent tokens with fine-grained self-attention over a learned, fixed-budget subset of nodes. Both token routing and node selection are trained e
    
[^94]: 提升透明图像分类模型的透明度

    More transparency on transparent image classification models

    [https://arxiv.org/abs/2612.36682](https://arxiv.org/abs/2612.36682)

    本文提出了一个统一的部件/原型型透明图像分类模型评估框架，通过可互换的骨干网络、部件提取与正则化配置，并结合准确率与受XAI启发的可视化及度量指标，系统揭示了架构设计与约束选择对模型性能和可解释性的影响。

    

    本文聚焦于基于概念的“可解释性设计”图像分类模型，也被称为透明模型。更具体地，我们研究了基于部件或原型的模型。这类模型的决策基于一个简短的潜在向量，该向量聚合了多个被称为“部件”的潜在概念的得分。这些部件由图像中的空间区域激活，可以通过解读来更好地理解模型的决策。由于现有模型之间不易进行比较，我们的目标是为架构设计和约束选择所带来的影响提供更多透明度。具体而言，我们提出了一个统一框架，其中包含可互换的骨干网络、部件提取方法以及多种正则化手段。这些配置不仅从准确率角度进行评估，我们还借鉴可解释人工智能（XAI）领域的思路，提出了多种可视化和度量指标，以量化所学部件的可解释性能力。最后，我们的框架……

    arXiv:2612.36682v1 Announce Type: cross  Abstract: This paper focuses on concept-based explainable-by-design models for image classification, also referred to as transparent models. More specifically, we study part- or prototype-based models. These models base their decisions on a short latent vector that aggregates the scores of latent concepts, named parts. These parts are activated by spatial regions in images and can be interpreted to better understand the model's decisions. Since existing models are not easily comparable, our goal is to provide more transparency on the impact of architecture design and constraint choices. Specifically, we propose a unifying framework with interchangeable backbones, part extractions and numerous regularizations. These configurations are evaluated in terms of accuracy, but we also propose several visualizations and metrics inspired by the eXplainable AI (XAI) field to quantify the explainability capabilities of the learned parts. Finally, our framew
    
[^95]: 无需马氏投影的在线牛顿步

    Online Newton Step without Mahalanobis Projections

    [https://arxiv.org/abs/2612.36679](https://arxiv.org/abs/2612.36679)

    提出了归一化在线牛顿步（Normalized ONS）算法，在保持原有 $O(d\log T)$ 遗憾保证的同时，完全消除了计算代价高昂的马氏投影。

    

    在线牛顿步（ONS）在 $d$ 维空间、$T$ 轮交互中对指数凹损失函数可实现 $O(d\log T)$ 的遗憾，但其马氏投影即使在欧氏球上也可能是计算代价高昂的。本文提出了归一化在线牛顿步，这是 ONS 的一个简单而高效的变体，在保持原有遗憾保证的同时完全消除了马氏投影。在每一轮中，我们的算法通过牛顿步更新一个无约束的迭代点，并使用其欧氏投影进行预测。主要挑战在于：无约束迭代点处的线性化遗憾可能任意增长，从而使 ONS 所依赖的二次界失效。我们的关键观察是，在经过标准梯度校正后，从预测点移动到无约束迭代点会为每一个比较器增加相同数量的非负线性化遗憾。通过根据这一共同增量对校正后的梯度进行重新缩放，我们……

    arXiv:2612.36679v1 Announce Type: new  Abstract: Online Newton Step (ONS) achieves $O(d\log T)$ regret for exponentially concave losses in $d$ dimensions over $T$ rounds, but its Mahalanobis projection can be computationally expensive even on a Euclidean ball. In this paper, we propose Normalized ONS, a simple and efficient variant of ONS that completely eliminates Mahalanobis projections while retaining the regret guarantee. In each round, our algorithm updates an unconstrained iterate via a Newton step and uses its Euclidean projection for prediction. The main challenge is that the linearized regret at an unconstrained iterate can grow arbitrarily large and thereby invalidate the quadratic bound underlying ONS. Our key observation is that, after a standard gradient correction, moving from the prediction to the unconstrained iterate adds the same nonnegative amount to the linearized regret for every comparator. By rescaling the corrected gradient according to this common increase, we 
    
[^96]: 掩码生成式预训练提升像素空间扩散模型的跨数据集迁移能力

    Masked Generative Pretraining Improves Cross-Dataset Transfer in Pixel-Space Diffusion

    [https://arxiv.org/abs/2612.36664](https://arxiv.org/abs/2612.36664)

    该论文提出用掩码生成式预训练取代依赖手工数据增强的对比学习范式，从而显著提升像素空间扩散模型在跨数据集迁移场景下的表现。

    

    像素空间扩散模型近来在图像生成领域重新受到关注，但其训练效率仍不及潜空间模型。现有方法通过为扩散模型引入来自干净图像的外部表征来降低这一训练成本。与之不同，表征一致性训练作为一种新的生成式预训练范式脱颖而出，因为它无需任何现成的语义编码器。该方法通过预训练使扩散模型在从干净图像中捕获有意义的视觉语义的同时，将这些语义与不同噪声水平下的数据点对齐。然而，其训练依赖于采用手工设计数据增强的对比学习。这些增强在预训练过程中施加了预定义的不变性，当模型迁移到与预训练流形显著偏离的下游目标分布时，可能会限制模型性能。为了解决这一问题，……（摘要在此处截断）

    arXiv:2612.36664v1 Announce Type: cross  Abstract: Pixel-space diffusion models have recently seen a revival in image generation, yet their training remains less efficient than that of their latent-space counterparts. Existing methods reduce this cost by equipping diffusion models with external representations from clean images. In contrast, representation consistency training, a new generative pretraining paradigm, stands out as it eliminates the need for any off-the-shelf semantic encoders. It proposes pretraining the diffusion model to simultaneously capture meaningful visual semantics from clean images while aligning them with data points across various noise levels. Nevertheless, its training depends on contrastive learning with hand-crafted augmentations. These augmentations impose predefined invariances during pretraining, potentially limiting model performance when transferred to downstream target distributions that substantially deviate from the pretraining manifold. To addres
    
[^97]: 面向空气质量浓度降尺度的不确定性感知深度学习

    Uncertainty-aware deep learning for downscaling air quality concentrations

    [https://arxiv.org/abs/2612.36653](https://arxiv.org/abs/2612.36653)

    本文提出一个不确定性感知的贝叶斯深度学习框架，利用精细尺度土地利用和人口等数据将粗糙的CAMS化学传输模型输出降尺度至1公里分辨率的空气质量浓度，并同时提供预测置信度估计。

    

    空气污染是全球范围内威胁人类健康的主要环境风险因素。细颗粒物（PM2.5）尤其令人担忧，因为它能够穿透肺部并进入心血管系统，导致呼吸系统疾病、癌症和过早死亡。因此，准确、高分辨率的暴露评估对于评估健康风险和制定有效的干预策略至关重要。然而，受监管的地面监测网络空间覆盖范围有限，遥感和化学传输模型（CTM）往往无法解析PM2.5浓度的局地尺度变化。另一个局限在于，针对该问题的大多数机器学习方法都是确定性的，无法提供预测置信度的指示。本研究通过一个贝叶斯深度学习框架来弥补这两个不足，该框架利用精细尺度的土地利用、人口等数据，将粗糙的CAMS化学传输模型输出降尺度至1公里分辨率。

    arXiv:2612.36653v1 Announce Type: cross  Abstract: Air pollution is a leading environmental risk factor to human health worldwide. Fine particulate matter (PM2.5) is of particular concern due to its ability to penetrate the lungs and enter the cardiovascular system, contributing to respiratory disease, cancer and early mortality. Accurate, high-resolution exposure estimates are therefore essential for assessing health risk and informing effective intervention strategies. However, regulated ground monitoring networks offer limited spatial coverage, and remote sensing and chemical transport models (CTMs) often fail to resolve local-scale variation in PM2.5 concentrations. A further limitation is that most machine learning approaches to this problem are deterministic, providing no indication of predictive confidence. This study addresses both gaps with a Bayesian deep learning framework that downscales coarse CAMS CTM output to 1 km resolution by leveraging fine-scale land use, population
    
[^98]: 标签平滑究竟有多大帮助？

    How Much Does Label Smoothing Help?

    [https://arxiv.org/abs/2612.36649](https://arxiv.org/abs/2612.36649)

    该研究通过独立实现与预先注册判定规则，复现检验了关于标签平滑的三项主流论断，发现校准改善可稳定复现，但准确率提升仅部分复现，甚至在某些条件下出现反转。

    

    关于标签平滑的三个论断——它能改善模型校准、仅在部分架构上有助于准确率、以及它会使教师模型在知识蒸馏中表现变差——主要建立在一项研究（Müller et al., 2019）之上。我们在 CIFAR-10/100 上通过独立实现检验了这些论断，检验遵循在首次运行之前（自记录日期）锁定、且仅在核心分析完成后才公开存档的判定规则。校准方面的结果得到复现：期望校准误差（ECE）下降了 0.142，原研究为 0.126。准确率方面仅部分复现：在十个随机种子下，标准 CIFAR ResNet-56（宽度为原研究所引代码中网络的一半）在 CIFAR-100 上获得 +0.135 点的提升（预先注册的 90% 置信区间为 [-0.17, +0.44]），低于原研究的 +0.6，但若考虑原研究报告的波动范围，该差异并不显著；而我们的 AlexNet 在 CIFAR-10 上获得 +1.89 的提升，原研究却报告为 -0.1，这一反转受到训练配方差异以及我们的 AlexNet 与原始实现差异的混淆影响。

    arXiv:2612.36649v1 Announce Type: new  Abstract: Three claims about label smoothing, that it improves calibration, helps accuracy only on some architectures and makes teachers worse for distillation, rest mainly on one study (M\"uller et al., 2019). We tested them on CIFAR-10/100 in an independent implementation, under verdict rules locked before the first run (a self-recorded date) and deposited publicly only after the core analyses. Calibration replicates: expected calibration error (ECE) falls by 0.142, against the original's 0.126. Accuracy replicates only in part: over ten seeds the standard CIFAR ResNet-56, half the width of the network in the code the original cites, gains +0.135 points on CIFAR-100 (registered 90% CI [-0.17, +0.44]), below the original's +0.6, though not significantly once its reported spread is allowed for, while our AlexNet on CIFAR-10 gains +1.89 where the original reported -0.1, a reversal confounded by recipe and by our AlexNet's departures from the origin
    
[^99]: 通过超网络元优化学习层特定的三值量化阈值

    Learning Layer-Specific Ternary Thresholds via Hypernetwork Meta-Optimization

    [https://arxiv.org/abs/2612.36638](https://arxiv.org/abs/2612.36638)

    该论文提出一种超网络元优化方法，用一个仅含 4,610 参数的紧凑超网络，将每层实时的激活与梯度统计信息自适应地映射为非对称的层特定三值量化阈值，并借助温度控制的可微分量化器保证训练稳定，从而克服单一静态阈值无法适应各层权重分布巨大差异的问题。

    

    三值量化将权重限制在 {-1, 0, +1}，理论上可实现高达 16 倍的内存压缩，但其有效性取决于选择合适的阈值。在现代神经网络架构中，各层的权重分布、梯度尺度和激活稀疏性存在数量级的差异，这使得阈值的选择变得复杂。对于权重集中分布的层，单一静态阈值过于激进；而对于权重分散的层，则过于保守，这种矛盾随着架构异质性的增加而进一步加剧。我们通过自适应地学习层特定阈值来解决这一问题。我们提出的自适应量化策略实现为一个紧凑的、仅含 4,610 个参数的超网络，它将实时的逐层激活与梯度统计信息映射为非对称的、层特定的三值阈值。通过温度控制的可微分量化器保持平滑的梯度流，从而保证了训练的稳定性。（原文摘要在此处被截断）

    arXiv:2612.36638v1 Announce Type: new  Abstract: Ternary quantization restricts weights to {-1, 0, +1}, achieving up to 16x theoretical memory reduction, but its effectiveness hinges on choosing appropriate thresholds, a choice complicated by the orders-of-magnitude variation in per-layer weight distributions, gradient scales, and activation sparsity found in modern neural architectures. A single static threshold is too aggressive for concentrated-weight layers and too conservative for diffuse ones, a tension that grows with architectural heterogeneity. We address this by learning layer-specific thresholds adaptively. Our learned adaptive quantization policy is implemented as a compact 4,610-parameter hypernetwork that maps real-time per-layer activation and gradient statistics to asymmetric, layer-specific ternary thresholds. Training stability is achieved via a temperature-controlled differentiable quantizer that maintains smooth gradient flow, with the overall pipeline trained via b
    
[^100]: 通过聚类执行轨迹发现语言模型智能体日志中的重复性任务

    Discovering Recurring Tasks in Language Model Agent Logs by Clustering Execution Traces

    [https://arxiv.org/abs/2612.36633](https://arxiv.org/abs/2612.36633)

    该研究提出通过对语言模型智能体的执行轨迹进行聚类（采用TF-IDF加权指令表示配合平均链接聚类，在AppWorld上B-cubed F1达0.954）来从智能体日志中自动发现重复性任务，从而支持将历史执行编译为可复用程序以降低成本和延迟。

    

    基于大语言模型的智能体可以跨软件应用程序执行请求。然而，当相似的请求重复出现时，智能体可能会反复规划相同的操作序列。先前的研究表明，将过去的执行记录编译为可复用的程序可以降低成本和延迟。这需要在同样包含一次性任务和失败尝试的日志中识别出哪些执行共享相同的过程。本研究探讨了如何识别重复性任务，以及由此生成的程序执行新请求的准确程度。使用AppWorld基准，我们比较了15种执行轨迹表示方法和6种聚类算法。在30个重复性任务家族中，来自同一模板的请求通常共享大量措辞。使用词频-逆文档频率（TF-IDF）对指令词进行加权获得了最高的平均分组得分。结合平均链接（average linkage）方法，该方法在所有三个比例下实现了家族平均B-cubed F1分数0.954。

    arXiv:2612.36633v1 Announce Type: cross  Abstract: Agents based on large language models can carry out requests across software applications. When similar requests recur, however, the agent may repeatedly plan the same sequence of operations. Previous work has shown that compiling past executions into reusable programs can reduce cost and latency. This requires identifying which executions share a procedure in a log that also contains one-off tasks and failed attempts.   This study examines how to identify recurring tasks and how accurately the resulting programs execute new requests. Using AppWorld, we compare 15 ways to represent execution traces and six clustering algorithms. Among 30 recurring task families, requests from the same template often share much of their wording. Weighting instruction terms by term frequency-inverse document frequency (TF-IDF) gave the highest mean grouping score. With average linkage, it achieved a family-averaged B-cubed F1 of 0.954 at all three propor
    
[^101]: DeltaMap：基于选择性树搜索与物理反馈学习节点级决策的技术映射方法

    DeltaMap: Learning Node-Level Decisions from Physical Feedback with Selective Tree Search for Technology Mapping

    [https://arxiv.org/abs/2612.36630](https://arxiv.org/abs/2612.36630)

    DeltaMap通过选择性树搜索仅重新审视一小部分关键AIG节点的切割-单元决策，并利用布局物理反馈学习替代方案，在极有限的布局评估下显著改善布局线长。

    

    技术映射通常依赖于综合阶段的面积和延迟估计，然而这些估计并不能可靠地预测物理实现结果。布局布线能够提供直接的物理反馈，但获取这些反馈代价高昂，且需要完整的映射结果，这使得对大量相互耦合的切割-单元决策进行搜索变得十分困难。我们观察到，仅重新审视默认映射器决策中的一小部分，就能显著改善布局线长。受这一发现启发，我们提出了DeltaMap，该方法选择具有结构性影响的AIG节点，并从物理反馈中学习替代的切割-单元选择方案。电路结构、部分映射特征、近期决策以及候选输入几何信息共同指导选择性树搜索过程。终端回报用于训练状态价值，而根节点的访问分布和加权兄弟节点比较则将搜索结果转化为局部动作偏好。在有限的布局评估次数下，仅允许修改15%的（节点决策即可……摘要到此截断）

    arXiv:2612.36630v1 Announce Type: cross  Abstract: Technology mapping typically relies on synthesis-stage area and delay estimates, which do not consistently predict physical outcomes. Placement and routing provide direct physical feedback, but obtaining it is costly and requires complete mappings, making it difficult to search many coupled cut-cell decisions. We observe that revisiting only a small fraction of a default mapper's decisions can substantially improve placement wirelength. Motivated by this finding, we present DeltaMap, which selects structurally influential AIG nodes and learns alternative cut-cell choices from physical feedback. Circuit structure, partial-mapping features, recent decisions, and candidate-input geometry inform selective tree search. Terminal returns train state values, while root visit distributions and weighted sibling comparisons translate search outcomes into local action preferences. With limited placement evaluations, allowing changes at only 15% of
    
[^102]: ROOT：通过从综合选择的重写中模仿学习实现轨迹引导的RTL优化

    ROOT: Trajectory-Guided RTL Optimization via Imitation Learning from Synthesis-Selected Rewriting

    [https://arxiv.org/abs/2612.36620](https://arxiv.org/abs/2612.36620)

    ROOT框架将RTL优化重构为轨迹预测问题，在综合反馈监督下从E图饱和过程中提取高质量重写序列作为专家演示，通过模仿学习训练出可泛化到未见过的RTL设计的可复用优化策略。

    

    基于E图的等价饱和已成为RTL优化的标准方法，它通过保持等价性的重写来扩展RTL设计空间。然而，性能估计仍然具有挑战性，因为静态成本模型不够准确，而基于综合的评估代价高昂。相比之下，近期基于LLM的RTL优化方法直接生成优化后的设计，但仍难以保证正确性和性能。为解决这一局限，我们提出了ROOT，一个以综合为指导的重写轨迹学习框架，用于RTL优化。ROOT将RTL优化重新构建为一个轨迹预测问题，在综合反馈的监督下，从E图饱和过程中提取高质量的重写序列，并将其视为专家演示。这些轨迹被用于学习可复用的优化策略，从而能够泛化到未见过的RTL设计。我们将恢复的轨迹编码为位置（摘要在此处截断）。

    arXiv:2612.36620v1 Announce Type: cross  Abstract: E-graph-based equality saturation has become a standard approach for RTL optimization by expanding the RTL design space via equivalence-preserving rewrites. However, performance estimation remains challenging, as static cost models are inaccurate while synthesis-based evaluation is expensive. In contrast, recent LLM-based RTL optimization methods directly generate optimized designs but still struggle to ensure correctness and performance. To address this limitation, we propose ROOT, a synthesis-guided rewrite trajectory learning framework for RTL optimization. ROOT reframes RTL optimization as a trajectory prediction problem, where high-quality rewrite sequences are extracted from the e-graph saturation process under synthesis feedback supervision and treated as expert demonstrations. These trajectories are used to learn reusable optimization policies that generalize to unseen RTL designs. We encode the recovered trajectories into posi
    
[^103]: TopTree：从航拍图像生成3D树木模型

    TopTree: Generating 3D Tree Models from Aerial Images

    [https://arxiv.org/abs/2612.36617](https://arxiv.org/abs/2612.36617)

    TopTree通过树冠分割、深度估计和图生成神经网络，仅凭单张俯视航拍RGB图像即可在几秒内重建出包含树枝骨架和树叶的复杂3D树木模型。

    

    我们提出了TopTree，这是一种从城市和森林场景的单张俯视RGB图像中对树木进行近似3D重建的方法。从俯视图像重建树木是一个困难且不适定的问题，因为上部树冠会遮挡树干和主枝，而现有方法首先尝试检测这些被遮挡的部分。TopTree首先分割出单棵树木，估计度量深度和树种标签，并将每个可见的树冠反投影为点云。在该点云和预测树种的条件下，图生成神经网络生成合理的3D骨骼分支结构，该结构随后被转换为树枝几何形状，并通过程序化生成的树叶进行补全。我们展示了该方法能够生成多种树种的复杂3D树木模型，并使用成熟的点云和图像空间指标对TopTree进行了验证。可在5.4秒内生成多达6,000个节点的复杂树木模型，同时我们可以……

    arXiv:2612.36617v1 Announce Type: cross  Abstract: We present TopTree, a method for the approximate 3D reconstruction of trees from a single top-down RGB image of urban and forest scenes. Recon- structing trees from top-down images is difficult and ill-posed because the upper canopy occludes the trunk and main branches, which existing meth- ods first attempt to detect. TopTree first segments individual trees, estimates metric depth and species labels, and back-projects each visible canopy into a point cloud. Conditioned on this point cloud and the predicted species, a graph-generative neural network generates a plausible 3D skeletal branch- ing structure, which is converted into branch geometry and completed with procedurally generated foliage. We show that our method generates complex 3D tree models of various species, and we validate TopTree using established point-cloud and image-space metrics. Complex tree models of up to 6,000 nodes can be generated in 5.4 seconds, while we can ac
    
[^104]: 分段伯恩斯坦网络：可扩展、兼容且通用的可学习激活函数

    Piecewise Bernstein Networks: Scalable, Compatible and Universal Learnable Activations

    [https://arxiv.org/abs/2612.36615](https://arxiv.org/abs/2612.36615)

    本文提出分段伯恩斯坦网络（PBN），一种可扩展、兼容且通用的可学习激活函数，能够精确再现ReLU等经典激活函数并逼近任意连续激活函数，在13个基准测试中表现出优于现有方法的性能。

    

    可学习激活函数（如Kolmogorov-Arnold网络KAN、多项式和有理函数）通过让每个神经元的非线性形状根据数据自适应调整，从而增强模型的表达能力。然而，三个关键障碍阻碍了它们取代固定激活函数：缺乏对Vision Transformers等大型复杂架构的可扩展性、缺乏架构兼容性，以及现有灵活形式有限的表达能力。我们提出了分段伯恩斯坦网络（PBN），这是一族由K+1个n次伯恩斯坦多项式在K个内部节点处连续拼接而成的可学习激活函数。我们证明PBN神经元可以作为特例精确再现ReLU、LeakyReLU和PReLU等基础激活函数，并能逼近任何其他连续激活函数，使其成为通用神经元。在涵盖函数拟合、训练等六种设置的13个基准上，与十种其他激活函数进行对比……

    arXiv:2612.36615v1 Announce Type: new  Abstract: Learnable activation functions (like Kolmogorov-Arnold networks KAN, Polynomials, and Rational) increase model expressivity by enabling individual neurons to adapt their non-linear shapes to data. However, three critical obstacles prevent them from replacing fixed activations: a lack of scalability to large, complex architectures such as Vision Transformers, a lack of architectural compatibility, and limited expressivity in existing flexible formulations. We introduce piecewise Bernstein networks (PBN), a family of learnable activations formed by K+1 Bernstein polynomials of degree n joined continuously at K interior knots. We prove that PBN neurons can exactly reproduce foundational activations like ReLU, LeakyReLU, and PReLU as special cases and can approximate any other continuous activation function, rendering them into universal neurons. Against ten other activations on 13 benchmarks and in six settings, spanning function fitting, t
    
[^105]: MABEL基准上的恶意软件家族分类、时间鲁棒性与多标签能力检测

    Malware Family Classification, Temporal Robustness, and Multi-Label Capability Detection on the MABEL Benchmark

    [https://arxiv.org/abs/2612.36612](https://arxiv.org/abs/2612.36612)

    该研究在MABEL基准上对8.2万余个恶意软件样本进行了严格评估，证明随机数据划分会严重夸大模型性能（XGBoost加权F1下降约18点），凸显了防泄露协议与时间分割评估对恶意软件分类实际部署的重要性。

    

    我们通过将监督学习应用于Windows可移植可执行文件（PE）二进制文件的静态特征，研究自动化恶意软件家族分类问题。在精简版MABEL v2.10语料库上评估了涵盖400多个家族的超过82,000个样本，解决了文献中的三大挑战：实验偏差与数据泄露、标签噪声以及概念漂移。首先，我们在严格的防泄露协议下，通过Optuna的树结构Parzen估计器（TPE）训练并调优了十三个分类器；梯度提升树表现领先，其中XGBoost达到0.9504的准确率和0.9502的加权F1分数，SHAP分析揭示了模型在核心结构特征上的收敛。其次，强制执行TESSERACT时间划分（使用2020年及以前的数据训练，在2021-2023年的数据上测试且不重新训练），我们证明了随机划分会夸大实际运行指标：XGBoost的加权F1下降约18个点，线性模型和基于距离的模型性能崩溃，这主要由未见过的新家族迅速增多所驱动。

    arXiv:2612.36612v1 Announce Type: cross  Abstract: We investigate automated malware family classification by applying supervised learning to static features from Windows Portable Executable (PE) binaries. Evaluating over 82,000 samples across 400+ families in the condensed MABEL v2.10 corpus, we address three literature challenges: experimental bias and leakage, label noise, and concept drift. First, we train and tune thirteen classifiers via Optuna's Tree-structured Parzen Estimator under a strict anti-leakage protocol; gradient-boosted trees lead, with XGBoost achieving 0.9504 accuracy and 0.9502 weighted F1, while SHAP reveals convergence on core structural features. Second, enforcing the TESSERACT temporal split (training up to 2020, testing on 2021-2023 without retraining), we demonstrate that random partitions inflate operational metrics: XGBoost's weighted F1 falls by ~18 points and linear or distance-based models collapse, driven primarily by the rapid rise of unseen families. 
    
[^106]: 加速R3GANs

    Accelerating R3GANs

    [https://arxiv.org/abs/2612.36603](https://arxiv.org/abs/2612.36603)

    本文提出两种在不更换生成器或判别器主干的前提下加速R3GAN训练的策略——惰性地在批次子集上评估梯度惩罚以降低每次更新的成本，并利用补丁白化初始化判别器输入层。

    

    生成对抗网络是一类极具吸引力的生成模型，因为一旦训练完成，它们只需一次前向传播即可生成样本。由于对抗性目标的存在，GAN的训练出了名地困难，但最近在采用相对论目标的GAN正则化方面取得的突破（即所谓的R3GAN）使其能够稳定训练并与扩散模型相媲美。然而，这种稳定性背后的零中心梯度惩罚使得判别器的每次更新成本高昂，且训练仍需大量更新才能收敛。在这项工作中，我们提出了在不替换其生成器或判别器主干的情况下加速R3GAN训练的策略。首先，我们以惰性方式并在每个批次的一个子集上评估梯度惩罚，从而降低每次更新的成本，同时在很大程度上保留了判别器梯度的方向。其次，我们使用补丁白化来初始化判别器的输入层……（摘要原文在此处被截断）

    arXiv:2612.36603v1 Announce Type: new  Abstract: Generative adversarial networks (GANs) are attractive generative models because, once trained, they require just a single forward pass to produce samples. Training GANs is notoriously challenging due to the adversarial objective, but a recent breakthrough in the regularization of GANs with a relativistic objective, so-called R3GANs, allows them to be trained stably and compete with diffusion models. However, the zero-centered gradient penalties behind this stability make each discriminator update expensive, and training still needs many updates to converge. In this work, we propose strategies to accelerate R3GANs training without replacing their generator or discriminator backbone. First, we evaluate the gradient penalties lazily and on a subset of each batch, which lowers the cost of each update while largely preserving the direction of the discriminator gradient. Second, we initialize the discriminator's input layer with patch whitenin
    
[^107]: 模块化的鲁棒性定律：异构混合、向量值预测器与相依数据

    A Modular Law of Robustness: Heterogeneous Mixtures, Vector-Valued Predictors, and Dependent Data

    [https://arxiv.org/abs/2612.36590](https://arxiv.org/abs/2612.36590)

    本文将 Bubeck-Sellke 鲁棒性定律模块化推广至异构混合、向量值预测器与相依数据（平稳马尔可夫及 β-混合序列）情形，在保持原有 ε√(nd/Q) 速率的同时，将六条定律统一为一个主定理框架。

    

    Bubeck 与 Sellke 的鲁棒性定律指出：用具有 p 个参数的函数类在低于条件噪声水平 ε 处拟合 n 个含噪样本时，会迫使 Lipschitz 规模为 ε√(nd/Q)，其中 Q 是对数参数复杂度。本文在保持该速率不变的同时，依次放宽了以下三项限制：所有混合分量共享同一等周常数、输出仅为标量、样本相互独立。对于异构混合，所需常数取决于各分量常数的加权平均，并需满足复合典型性条件。对于向量值预测器，得到了与 K 无关的 Frobenius 界以及按欧氏范数的 K^{-1/2} 界，且在噪声与协变量独立时不产生额外损失。对于平稳马尔可夫协变量，阈值仍与 i.i.d. 情形相同，伪谱间隙仅出现在样本条件之中；借助 Berbee 耦合，该结果可进一步推广到平稳 β-混合序列，此时以块长度替代伪谱间隙。所有这六条定律均是伴随论文中一个主定理的实例……

    arXiv:2612.36590v1 Announce Type: new  Abstract: Bubeck and Sellke's law of robustness says that fitting $n$ noisy samples $\varepsilon$ below the conditional-noise level with a $p$-parameter class forces Lipschitz scale $\varepsilon\sqrt{nd/Q}$, where $Q$ is the logarithmic parameter complexity. We retain this rate while relaxing, in turn, a common isoperimetric constant for all mixture components, scalar output, and sample independence. Heterogeneous mixtures depend on the weighted average of their component constants, subject to composition typicality. Vector predictors have a $K$-free Frobenius bound and a Euclidean $K^{-1/2}$ bound, with no loss under covariate-independent noise. For stationary Markov covariates, the threshold remains i.i.d.-like and the pseudo-spectral gap enters only the sample conditions; Berbee coupling extends this to stationary $\beta$-mixing sequences, with a block length in place of the gap. All six laws are instances of the master theorem of a companion p
    
[^108]: 好奇心的涌现：学习的一种动力学后果

    The emergence of curiosity: a dynamical consequence of learning

    [https://arxiv.org/abs/2612.36587](https://arxiv.org/abs/2612.36587)

    仅被训练最大化外部奖励的智能体会在学习过程中自发涌现出对知识的偏好——即使这些知识对其任务毫无用处，表明好奇心可以是学习动力学的一种涌现结果。

    

    在一个仅被训练以最大化外部奖励的智能体中，对知识的偏好能否涌现？我们研究了一个合成环境，其中智能体可以购买具有确切已知工具价值的测量。尽管知识本身没有任何奖励，智能体却学会为无法帮助其完成任务的精确测量支付额外费用。这种偏好随着智能体学会重视有用信息而发展，其累积幅度随有用提供的比例增长。一个精确等价于两个耦合过阻尼力学自由度的梯度流模型，解释了准确性的共享表示如何产生这种偏好，以及为什么稀少的无关提供会减缓其修正。测量到的轨迹区分了两类经验：早期学习通过与相关信息的接触得到更好的对齐，而后期修正则依赖于与无关信息的接触。这种非单调响应让人联想到……（原文摘要在此处截断）

    arXiv:2612.36587v1 Announce Type: new  Abstract: Can a preference for knowledge emerge in an agent trained only to maximise external reward? We study a synthetic environment in which an agent can purchase measurements of exactly known instrumental value. Although no reward is given for knowledge, the agent learns to pay a premium for accurate measurements that cannot help it perform its task. The preference develops as the agent learns to value useful information, and its accumulated magnitude grows with the fraction of useful offers. A gradient-flow model, exactly equivalent to two coupled overdamped mechanical degrees of freedom, explains how a shared representation of accuracy can create this preference and why rare irrelevant offers slow its correction. The measured trajectories separate two kinds of experience: early learning is better aligned by exposure to relevant information, and later correction by exposure to irrelevant information. The non-monotonic response is reminiscent 
    
[^109]: 为什么更不确定的语言模型反而生成更多样化程度更低的输出？

    Why Can More Uncertain Language Models Generate Less Diverse Outputs?

    [https://arxiv.org/abs/2612.36575](https://arxiv.org/abs/2612.36575)

    提高模型不确定性（token熵）并不保证生成更多样化的输出，因为局部随机性不等于全局多样性——当有效记忆受限时长程相关性减弱，导致跨响应的词频方差反而降低。

    

    在同策略强化学习（on-policy RL）中，提高token熵是鼓励探索的常用方法，但它并不能保证产生更多样化的rollout。原因在于局部随机性并不等于全局多样性：当有效记忆受限时，下一个token的预测变得更加不确定（即token熵更高），但长程相关性却会减弱。缺乏跨token的一致性，局部的词汇波动会在整个序列中被平均掉，使得不同响应之间的词频趋于相似。在一个双源伯努利混合模型中，我们证明了即使每个token的过量交叉熵趋近于零，响应级别的词频方差也可能消失。在Pythia-160M和Pythia-410M上的实验证实了这一效应：将上下文限制为16个token会提高共享前缀上的平均下一token熵，却降低了自由生成的rollout之间虚词频率的方差——其中较弱的跨段协方差分别解释了76%和70%的下降幅度。

    arXiv:2612.36575v1 Announce Type: cross  Abstract: Increasing token entropy is a common way to encourage exploration in on-policy RL, yet it does not guarantee more diverse rollouts. The reason is that local randomness is not global diversity: when effective memory is limited, next-token prediction becomes more uncertain (higher token entropy), but long-range correlations weaken. Without cross-token consistency, local lexical fluctuations average out over a sequence, making word frequencies more similar across responses. In a two-source Bernoulli mixture, we prove that response-level word-frequency variance can vanish even as excess cross-entropy per token approaches zero. Experiments on Pythia-160M and Pythia-410M confirm this effect: limiting context to 16 tokens raises mean next-token entropy on shared prefixes, yet reduces function-word frequency variance across free-generated rollouts -- with weaker cross-segment covariance accounting for 76% and 70% of the respective declines.
    
[^110]: DAGL：面向大气时间超分辨率的方向感知全局-局部建模

    DAGL: Direction-Aware Global-Local Modeling for Atmospheric Temporal Super-Resolution

    [https://arxiv.org/abs/2612.36570](https://arxiv.org/abs/2612.36570)

    提出DAGL方法，通过方向感知的全局-局部联合建模，将局部交互同时以中心-邻域状态关系和相对方向为条件，从而提升大气时间超分辨率中间状态重建对局部演变方向性变化的捕捉能力。

    

    大气时间超分辨率旨在从低时间分辨率的端点大气场中恢复中间状态，从而实现对天气演变更细粒度的刻画。我们观察到，中间大气状态遵循大气场的全局演变，而其局部结构在结构变化方向和形态上因区域而异。因此，中间状态重建可以受益于全局-局部联合建模，以及同时以中心-邻域状态关系和相对方向为条件的局部交互。然而，现有大气时间超分辨率方法的局部交互机制在建模中心-邻域交互时，通常没有显式地整合局部状态信息和相对方向，这可能限制其捕捉局部演变中方向性变化的能力。据此，我们提出了DAGL，一种方向感知的（方法）……

    arXiv:2612.36570v1 Announce Type: new  Abstract: Atmospheric temporal super-resolution aims to recover intermediate states from low-temporal-resolution endpoint atmospheric fields, enabling finer-grained characterization of weather evolution. We observe that intermediate atmospheric states follow the global evolution of the atmospheric field while their local structures vary across regions in the direction of structural change and morphology. Intermediate-state reconstruction can therefore benefit from joint global-local modeling and local interactions conditioned jointly on center-neighbor state relationships and relative directions. However, the local interaction mechanisms of existing atmospheric temporal super-resolution methods typically do not explicitly integrate local state information and relative directions when modeling center-neighbor interactions, which may limit their ability to capture directional variations in local evolution. Accordingly, we propose DAGL, a direction-a
    
[^111]: 面向可信人工智能的认证式隐私任务自适应：一种模型无关框架

    Certified Private Task Adaptation for Trustworthy AI: A Model-Agnostic Framework

    [https://arxiv.org/abs/2612.36569](https://arxiv.org/abs/2612.36569)

    该论文提出了一种模型无关的差分隐私框架，可在访问受保护数据之前就对任务自适应所能实现的最大风险降低给出可认证的界，并通过纯中心差分隐私与纯本地差分隐私保障统计量、预测器、风险界及训练决策发布的隐私安全。

    

    可信人工智能中的一个实际问题是：进一步训练能否将现有预测器的期望平方预测误差（风险）降低指定的幅度。在访问为后续训练预留的受保护记录之前，我们在指定的函数族内给出了可达到的最大降幅的界。对于有界标量回归，我们独立于受保护记录固定一个公开的编码器和一个有限的公开划分树，并且仅使用编码器的输出。动态规划程序利用差分隐私统计量对树进行剪枝，为每个保留的叶子分配一个索引，并从有限的公开目录中选择解码器。统计量、预测器、风险界以及训练决策的联合发布，对于训练和评估记录均满足纯中心差分隐私。对于每个新输入，我们在纯本地差分隐私下对其被分配的索引进行随机化并解码结果。利用独立的评估样本，我们……（原文摘要在此处截断）

    arXiv:2612.36569v1 Announce Type: cross  Abstract: A practical question in trustworthy AI is whether further training can reduce an existing predictor's expected squared prediction error (risk) by a specified amount. Before accessing the protected records reserved for further training, we bound the largest reduction attainable within a specified family. For bounded scalar regression, we fix a public encoder and a finite public partition tree independently of protected records. We use only the encoder's outputs. A dynamic program uses differentially private statistics to prune the tree, assign an index to each retained leaf, and select a decoder from a finite public catalog. The joint release of statistics, predictors, risk bounds, and training decisions satisfies pure central differential privacy for training and assessment records. For each new input, we randomize its assigned index under pure local differential privacy and decode the result. Using an independent assessment sample, we
    
[^112]: 通过级联逐层极值对齐实现端到端多项式时间深度神经网络构建

    End-to-End Polynomial-Time Deep Neural Network Construction via Cascaded Layer-Wise Extremum Alignment

    [https://arxiv.org/abs/2612.36560](https://arxiv.org/abs/2612.36560)

    该论文提出级联逐层齐次极值求解器，通过分层课程划分、冻结已求解前缀层和隔离无约束斜率储备等策略，首次实现了无需反向传播与回溯的端到端多项式时间多层神经网络确定性构建。

    

    arXiv:2612.36560v1 公告类型： new 摘要：在机器学习中，无需基于梯度的迭代反向传播来构建深度神经网络仍然是一个基础性挑战。虽然齐次极值求解器通过在零空间线性规划中对齐一阶空间梯度（∇_x h = 0），在输出阶段实现了确定性的多项式时间权重构建，但由于下游导数的耦合，将精确极值对齐扩展到中间隐藏层（u < n）此前需要非凸的启发式回溯。在本文中，我们通过引入级联逐层HES来解决这一公开瓶颈，这是一种端到端的多项式时间算法，能够无需回溯地顺序构建多层网络。通过将流形锚点划分为分层课程阶段、冻结已求解的前缀层、隔离无约束的斜率储备（l_u > N），并强制执行 2|D_prev| 个线性logit与空间约束……

    arXiv:2612.36560v1 Announce Type: new  Abstract: Constructing deep neural networks without gradient-based iterative backpropagation remains a foundational challenge in machine learning. While the Homogeneous Extremum Solver (HES) achieves deterministic polynomial-time weight construction at the output stage by aligning first-order spatial gradients ($\nabla_x h = 0$) within a null-space linear program, extending exact extremum alignment to intermediate hidden layers ($u < n$) previously required non-convex heuristic backtracking due to coupled downstream derivatives. In this paper, we resolve this open bottleneck by introducing Cascaded Layer-Wise HES, an end-to-end polynomial-time algorithm that constructs multi-layer networks sequentially without backtracking. By partitioning manifold anchors into hierarchical curriculum stages, freezing solved prefix layers, isolating an unconstrained slope reservoir ($l_u > N$), and enforcing $2|\mathcal{D}_{\mathrm{prev}}|$ linear logit and spatia
    
[^113]: 统一潜在去噪器与解码器实现鲁棒的图像生成

    Unifying Latent Denoiser with Decoder Makes Robust Image Generation

    [https://arxiv.org/abs/2612.36551](https://arxiv.org/abs/2612.36551)

    提出去噪-解码联合Transformer（DJT），将潜在去噪与图像解码统一到单一共享骨干网络中，在ImageNet上以少30%的参数量实现了gFID=0.97的鲁棒图像生成。

    

    尽管潜在扩散模型取得了长足进展，但生成的潜在表示与从真实数据编码得到的潜在表示之间仍存在差距，这构成了重建保真度与生成建模之间的根本性矛盾。在本研究中，我们探索了一种简单而有效的方法，从编码的图像潜在表示中联合学习去噪和图像重建，称为去噪-解码联合Transformer（Denoise-decode Joint Transformer, DJT）。在训练过程中，去噪和重建目标共同塑造共享的骨干网络，而每个任务特定的头则专注于其对应的任务。在推理时，该模型表现得像一个递归Transformer：它首先作为去噪器迭代地生成最终的潜在样本，然后作为解码器将潜在表示映射为图像。在ImageNet上的实验表明，DJT-XL实现了gFID=0.97，参数量比对应的流水线方案少30%。表示分析进一步表明，这种联合Tr……

    arXiv:2612.36551v1 Announce Type: cross  Abstract: Despite the substantial progress of latent diffusion models, the gap between generated latents and those encoded from real data remains, posing a fundamental tension between reconstruction fidelity and generative modeling. In this study, we explore a simple-yet-effective approach that jointly learns denoising and image reconstruction from encoded image latents, termed the Denoise-decode Joint Transformer (DJT). During training, the denoising and reconstruction objectives shape the shared backbone together, while each task-specific head specializes in its corresponding task. At inference time, the model acts like a recursive transformer: it first operates as a denoiser to iteratively produce a final latent sample and then as a decoder to map the latent into an image. Experiments on ImageNet show that DJT-XL achieves gFID=0.97, with 30% less parameters than the counterpart pipeline. Representation analysis further shows that the joint tr
    
[^114]: 面向实际能力整合的多教师在策略蒸馏基准测试

    Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation

    [https://arxiv.org/abs/2612.36522](https://arxiv.org/abs/2612.36522)

    该论文首个针对多教师在策略蒸馏（MOPD）建立系统性基准，在6个领域、3种模型规模上评测10种代表性方法（涵盖14个基准、450次检查点评估、约12,915.4 TPU小时），为这一工业界广泛应用但学术研究不足的方向提供了统一的比较基础。

    

    在策略蒸馏在大语言模型后训练中受到广泛关注，尤其是在工业界，多教师在策略蒸馏将多个领域专精的教师模型整合到一个学生模型中。然而，学术研究落后于工业实践：大多数 OPD 研究仅考虑单教师设置，而少数 MOPD 研究也各自使用不同的教师模型、数据配比和实验协议。昂贵的专家教师训练与多领域 rollout 进一步凸显了建立统一比较基础的必要性。为填补这一空白，我们在六个领域和三种模型规模上对 10 种代表性方法进行了基准评测，涵盖标准 OPD 基线、应用于 MOPD 的单教师 OPD 方法，以及专门的 MOPD 方法。本研究覆盖 14 个基准测试和 450 次检查点评估，共计记录 12,915.4 TPU 小时。我们的评估得出三项主要发现：首先，采用标准 OPD 目标的基础 MOPD 已经接近……（原摘要在此处截断）

    arXiv:2612.36522v1 Announce Type: cross  Abstract: On-policy distillation (OPD) has attracted wide attention in large language model post-training, particularly in industry, where multi-teacher on-policy distillation (MOPD) consolidates domain-specialized teachers into one student. However, academic research lags behind industrial practice. Most OPD studies consider only single-teacher settings, and even the few MOPD studies use differing teachers, data mixtures, and protocols. Costly specialist-teacher training and multi-domain rollouts further motivate a shared basis for comparison. To bridge this gap, we benchmark 10 representative methods across six domains and three model sizes, covering standard OPD baselines, single-teacher OPD methods applied to MOPD, and dedicated MOPD methods. Our study spans 14 benchmarks and 450 checkpoint evaluations, totaling 12,915.4 recorded TPU-hours. Our evaluation yields three main findings. First, basic MOPD with standard OPD objectives already appr
    
[^115]: 面向实时神经群体解码的行为对齐因果Transformer

    Behavior-Aligned Causal Transformer for Real-Time Neural Population Decoding

    [https://arxiv.org/abs/2612.36515](https://arxiv.org/abs/2612.36515)

    提出行为对齐因果Transformer（BACT），将因果Transformer的长程时间建模能力与显式准备性初始状态编码相结合，并通过因果一阶速度差分惩罚提升速度解码精度，实现了更优的实时神经群体解码。

    

    行为对齐的潜在动力学模型在神经群体解码中展现出良好的性能和可解释性。然而，这些模型常用的循环架构可能限制对长程时间依赖关系的建模。尽管近期基于Transformer的模型通过自注意力机制增强了时间建模能力，但它们通常缺乏显式的准备性初始状态编码。在本文中，我们提出了行为对齐因果Transformer（BACT），它将因果Transformer与显式的准备性初始状态编码相结合。这一设计在保留准备性建模优势的同时，实现了长程时间建模。为了提升手部速度解码性能，我们进一步在联合训练目标中引入了因果一阶速度差分惩罚，以对齐预测速度变化与真实速度变化。实验结果表明，BACT优于具有代表性的神经群体解码（原文摘要到此截断）

    arXiv:2612.36515v1 Announce Type: cross  Abstract: Behavior-aligned latent dynamical models have demonstrated promising performance and interpretability in neural population decoding. However, their commonly used recurrent architectures may limit the modeling of long-range temporal dependencies. Although recent Transformer-based models facilitate temporal modeling through self-attention, they generally lack explicit preparatory initial-state encoding. In this paper, we introduce the Behavior-Aligned Causal Transformer (BACT), which integrates a causal Transformer with explicit preparatory initial-state encoding. This design facilitates long-range temporal modeling while retaining the benefits of preparatory modeling. To improve hand velocity decoding, we further incorporate a causal first-order velocity difference penalty into the joint training objective to align predicted and ground-truth velocity changes. Experimental results demonstrate that BACT outperforms representative neural p
    
[^116]: 面向工具使用型大语言模型智能体间接提示注入的对抗后缀熵特征

    Entropy Signatures of Adversarial Suffixes for Indirect Prompt Injection in Tool-Using LLM Agents

    [https://arxiv.org/abs/2612.36512](https://arxiv.org/abs/2612.36512)

    该论文提出将预测熵变点监测器CPD Online作为行动前筛查手段，与困惑度过滤器互补，可在无需拟合检测器权重的情况下检测工具使用型LLM智能体中规避困惑度防御的流畅对抗后缀注入攻击，在相同5%误报约束下将召回率提升21至30个百分点。

    

    使用工具的大语言模型（LLM）智能体容易受到间接提示注入攻击：即隐藏在工具观察结果中的对抗性指令。我们研究了防御生效的情形——裸注入会失败，但流畅的、基于优化的对抗后缀能够在规避标准困惑度过滤器的同时，诱导出攻击者选定的工具调用。我们探讨预测熵能否在无需拟合检测器权重的情况下，提供一种补充困惑度的行动前筛查手段。我们使用CPD Online（一种此前应用于直接用户提示的熵变点监测器）在不可信的工具观察结果上进行测试，涵盖五种攻击生成方法，针对Llama-3.1-8B、Qwen3-4B和Ministral-3-8B三个模型。在面对流畅的AdvPrompter攻击时，将CPD Online叠加到留出的均值困惑度与窗口困惑度筛查之上，在相同的5%良性训练误报率约束下，面对广泛的良性流量，在Llama3.1和Ministral3上将召回率分别提升了21和30个百分点。

    arXiv:2612.36512v1 Announce Type: cross  Abstract: Tool-using large language model (LLM) agents are vulnerable to indirect prompt injection: an adversarial instruction hidden in a tool observation. We study defended cases where the bare injection fails but a fluent, optimization-based adversarial suffix induces an attacker-chosen tool call while evading a standard perplexity filter. We ask whether predictive entropy provides a pre-action screen that complements perplexity, without fitting detector weights. We test this with CPD Online, an entropy change-point monitor previously applied to direct user prompts, on untrusted tool observations across five attack-generation methods against Llama-3.1-8B, Qwen3-4B, and Ministral-3-8B. On fluent AdvPrompter attacks, adding CPD Online to a held-out mean- and windowed-perplexity screen raises recall by 21 and 30 percentage points on Llama3.1 and Ministral3 against broad benign traffic under the same 5% training-benign false-positive constraint. 
    
[^117]: FlowMoG：面向统一工业异常检测的归一化流精细尺度似然校准

    FlowMoG: Fine-Scale Likelihood Calibration of Normalizing Flows for Unified Industrial Anomaly Detection

    [https://arxiv.org/abs/2612.36502](https://arxiv.org/abs/2612.36502)

    FlowMoG通过高斯混合层次建模与精细尺度的似然校准，以更少的参数实现了跨产品类别的统一工业异常检测，显著提升了对小缺陷的检测性能。

    

    统一工业异常检测要求单一模型能够在多个产品类别中区分缺陷与正常变化。小缺陷尤其具有挑战性，因为它们可能仅占据特征图中的少数位置。我们提出FlowMoG，这是一种将高斯混合层次建模与基于似然的异常分数精细尺度校准相结合的归一化流检测器。在HGAD的基础上，FlowMoG采用了紧凑的残差耦合网络、图像缩减似然惩罚以及基于产品条件的局部负对数似然秩校准。在推理阶段，模型会估计产品身份，并跨特征分辨率整合校准后的证据。在BTAD数据集上，FlowMoG在五个随机种子下取得了96.73 ± 0.21%的图像AUROC、97.73 ± 0.06%的像素AUROC以及88.45 ± 0.14%的逐区域重叠曲线下面积（AUPRO），同时可训练的流与先验参数比HGAD减少了65%。

    arXiv:2612.36502v1 Announce Type: new  Abstract: Unified industrial anomaly detection requires one model to distinguish defects from normal variation across multiple product categories. Small defects are particularly challenging because they may occupy only a few feature-map locations. We introduce FlowMoG, a normalizing-flow detector that combines hierarchical mixture-of-Gaussians modeling with fine-scale calibration of likelihood-derived anomaly scores. Building on HGAD, FlowMoG uses a compact residual coupling network, an image-reduced likelihood penalty, and product-conditioned rank calibration of local negative log-likelihoods. At inference, the model estimates the product identity and integrates calibrated evidence across feature resolutions. On BTAD, FlowMoG achieves 96.73 +/- 0.21% image AUROC, 97.73 +/- 0.06% pixel AUROC, and 88.45 +/- 0.14% area under the per-region overlap curve (AUPRO) over five seeds, with 65% fewer trainable flow and prior parameters than HGAD. Relative t
    
[^118]: FreeDIA：面向DIA从头肽段测序的无搜索预训练方法

    FreeDIA: Search-Free Pretraining for DIA De Novo Peptide Sequencing

    [https://arxiv.org/abs/2612.36468](https://arxiv.org/abs/2612.36468)

    FreeDIA提出了一种无需数据库搜索的预训练框架，利用序列无关的色谱监督学习DIA谱图中的前体-碎片归属，联合完成去噪与去卷积，从而提升从头肽段测序的性能。

    

    从头肽段测序无需依赖参考数据库搜索，直接从串联质谱图重建肽段序列。然而，基于数据非依赖采集（DIA）谱图的测序极具挑战性，因为来自多个共分离前体的碎片峰与背景信号混合在同一张谱图中。现有的DIA从头测序方法通常依赖基于数据库鉴定肽段的搜索式监督，这限制了未鉴定DIA数据在表征学习中的应用。我们提出FreeDIA，一个无搜索预训练框架，它从序列无关的色谱监督中学习前体-碎片归属关系。FreeDIA并非将基于规则的指派作为硬性过滤条件，而是将其用作监督信号，同时保留完整观测谱图，联合学习去噪与去卷积，并将前体特异的碎片证据传递给肽段解码过程。在两个数据集上，FreeD……（摘要原文在此处截断）

    arXiv:2612.36468v1 Announce Type: new  Abstract: De novo peptide sequencing reconstructs peptide sequences directly from tandem mass spectra without relying on a reference database search. However, sequencing from data-independent acquisition (DIA) spectra is challenging because peaks from multiple co-isolated precursors and background signals are mixed within the same spectrum. Existing DIA de novo methods often use search-dependent supervision based on database-identified peptides, limiting the use of unidentified DIA data for representation learning. We introduce FreeDIA, a search-free pretraining framework that learns precursor-fragment attribution from sequence-independent chromatographic supervision. Instead of using rule-based assignments as hard filters, FreeDIA uses them as supervision while retaining the complete observed spectrum, jointly learning denoising and deconvolution and transferring precursor-specific fragment evidence to peptide decoding. Across two datasets, FreeD
    
[^119]: FlashRobo：通过实时推理让你的VLM成为机器人策略

    FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning

    [https://arxiv.org/abs/2612.36461](https://arxiv.org/abs/2612.36461)

    FlashRobo通过高效推理后训练、专用草稿模型多token预测和双GPU解码megakernel三个组件，使开放VLM机器人策略实现近实时推理与行动，大幅降低推理延迟的同时提升了任务成功率。

    

    开放视觉语言模型（VLM）作为机器人策略在LIBERO、LIBERO-Pro、RoboDojo和RoboLab-120等具身基准上展现出强大的性能和泛化能力。然而，它们往往“想得太多”：平均每次决策需要超过3200个推理token，即使部署在GB300上，每个动作也会产生超过4秒的延迟。在本报告中，我们提出了FlashRobo，这是一个让开放VLM策略进行近实时推理和行动的通用框架。FlashRobo包含三个组件：用于高效推理的后训练方案、用于训练专用草稿模型以实现多token预测的方案，以及扩展到双GPU的解码megakernel。后训练将每个回合生成的token数量削减至基础策略的0.66倍，同时将成功率提高4.4个百分点（以上均为四个基准和两种预算下的平均值）；草稿模型将接受长度从3.2提升至4.06；megakernel运行解码……

    arXiv:2612.36461v1 Announce Type: cross  Abstract: Open vision-language models (VLMs) show strong performance and generalization as robot policies on embodied benchmarks such as LIBERO, LIBERO-Pro, RoboDojo, and RoboLab-120. However, they often think too much: more than 3,200 reasoning tokens per decision on average, which leads to over 4 s of latency per action even when served on a GB300. In this report, we present FlashRobo, a general framework that lets an open VLM policy reason and act in near real time. FlashRobo has three components: a post-training recipe for efficient reasoning, a recipe for training a dedicated draft model for multi-token prediction, and a decode megakernel extended to two GPUs. Post-training cuts the generated tokens per episode to 0.66x those of the base policy while raising the success rate by 4.4 points, both on average over four benchmarks and two budgets, the draft model raises the acceptance length from 3.2 to 4.06, and the megakernel runs a decoding s
    
[^120]: 循环何时有益？神经网络中的自适应深度与风险反转

    When Does Looping Help? Adaptive Depth and Risk Reversal in Neural Networks

    [https://arxiv.org/abs/2612.36453](https://arxiv.org/abs/2612.36453)

    该论文量化了循环（权重共享）网络的“降低最坏情况风险但更易拟合噪声”这一权衡，证明适当深度的循环可在光滑度大于一的 Hölder 类上达到极小极大速率，并揭示了循环与非共享网络之间由交互强度决定的急剧风险反转现象。

    

    循环结构可以降低最坏情况下的预测风险，但代价是使噪声更容易被拟合。我们在高斯回归下，对通过最小二乘训练的循环（权重共享）与非共享残差 ReLU 网络量化了这一权衡。在相同的不同参数预算约束下，若宽度和精度充分，适当深度的循环网络可以在光滑度大于一的 Hölder 球上达到极小极大（minimax）速率。然而在此深度下，即使真实目标函数是仿射的，训练目标的每个近似极小化点也会承受同阶的风险。对于由固定形状的光滑交互项扰动的仿射趋势，极小极大风险决定了一个急剧的区间反转：当平方交互强度远高于该阈值时，循环网络优于非共享网络；而当其远低于该阈值时，非共享网络更优。在一系列弱交互情形下，通过独立验证集选择循环深度可以恢复……（摘要原文在此处被截断）

    arXiv:2612.36453v1 Announce Type: cross  Abstract: Looping can reduce worst-case prediction risk at the expense of making noise easier to fit. We quantify this tradeoff for looped and untied residual ReLU networks trained by least squares under Gaussian regression. Subject to a shared budget on distinct parameters, and given sufficient width and precision, a loop of appropriate depth achieves the minimax rate over a Holder ball of smoothness greater than one. Yet at this depth, every near-minimizer of the training objective suffers risk of the same order even when the true target is affine. For an affine trend perturbed by a fixed-shape smooth interaction, the minimax risk governs a sharp regime reversal: the looped network outperforms its untied counterpart when the squared interaction strength lies well above this threshold, whereas the untied network wins when it lies well below. Across a range of weak interactions, choosing the loop depth via independent validation recovers the loo
    
[^121]: SFFS：基于FP8 Softmax的稀疏FlashAttention

    SFFS: Sparse FlashAttention with FP8 Softmax

    [https://arxiv.org/abs/2612.36450](https://arxiv.org/abs/2612.36450)

    该论文提出SFFS方法，通过将低于运行行最大值截止阈值的softmax分数置零、用FP8精度计算剩余指数运算并跳过PV乘积中可忽略的整块，以仅0.72个百分点的平均准确率代价缓解了长上下文注意力中softmax指数运算的硬件瓶颈。

    

    更快的矩阵乘法使得softmax指数运算成为长上下文注意力中的瓶颈。从NVIDIA H100到B200，每个流式多处理器每周期的峰值BF16矩阵吞吐量翻了一倍，而指数运算的吞吐量却保持不变。Blackwell Ultra和Rubin通过提高指数运算吞吐量来解决这一不平衡问题。我们提出了一个互补的问题：哪些分数根本不需要进行指数运算？我们提出了SFFS（基于FP8 Softmax的稀疏FlashAttention）。当分数低于相对于运行行最大值的截止阈值时，SFFS将未归一化softmax矩阵P中的对应条目置为零，并用FP8输入和输出计算其余的指数运算。同样的测试还能识别出P与值矩阵V乘积（PV）中可以整块跳过的部分。在三个Qwen模型和三个多项选择基准测试的数值模拟中，相比FP16 softmax，平均准确率仅下降0.72个百分点。

    arXiv:2612.36450v1 Announce Type: cross  Abstract: Faster matrix multiplication has exposed softmax exponentiation as a bottleneck in long-context attention. From NVIDIA H100 to B200, peak BF16 matrix throughput doubled per streaming multiprocessor per cycle, while exponential throughput stayed constant. Blackwell Ultra and Rubin address this imbalance by increasing exponential throughput. We ask a complementary question: which scores need an exponential at all? We introduce SFFS, Sparse FlashAttention with FP8 Softmax. SFFS sets an entry of the unnormalized softmax matrix P to zero when its score falls below a cutoff relative to the running row maximum. It evaluates the remaining exponentials with FP8 inputs and outputs. The same test identifies entire blocks that can be skipped in the product of P and the value matrix V (PV). In numerical emulation across three Qwen models and three multiple-choice benchmarks, mean accuracy falls by 0.72 percentage points relative to an FP16 softmax 
    
[^122]: PIVOT：基于视觉-语言-动作表征的参考校准任务进度估计

    PIVOT: Reference-Calibrated Progress from Vision-Language-Action Representations

    [https://arxiv.org/abs/2612.36440](https://arxiv.org/abs/2612.36440)

    PIVOT利用冻结的视觉-语言-动作（VLA）表征并结合单次成功示范，无需训练额外奖励模型即可构建细粒度的机器人操作任务进度反馈，有效区分视觉相似但进度不同的状态。

    

    细粒度任务进度估计是机器人操作过程奖励建模的核心：反馈必须能够识别诸如“完成抓取”这类里程碑，并区分“持续抓握”与“物体滑落”等状态。现有的进度估计器往往只能跟踪执行过程的宏观时间轨迹，却难以区分视觉上相似但任务进度差异显著的状态。我们提出PIVOT，利用冻结的视觉-语言-动作（VLA）表征并结合单次成功示范来构建细粒度的进度反馈。其核心机制将从这些表征中推断出的任务阶段与表征和参考轨迹的整体一致性强度相结合。成功示范同时提供了进度坐标与校准目标，将两种信号融合为单一的进度函数，无需训练单独的奖励模型。该方法在官方LIBERO基准上针对局部操作状态增益进行了评估……

    arXiv:2612.36440v1 Announce Type: cross  Abstract: Fine-grained task-progress estimation is central to process reward modeling for robot manipulation: feedback must recognize milestones such as securing a grasp and distinguish continued holding from an object slipping. Existing progress estimators often track the broad temporal arc of an execution yet struggle to separate visually similar states with markedly different task progress. We introduce PIVOT, which constructs fine-grained progress feedback from frozen vision-language-action (VLA) representations using a single successful demonstration. Its core mechanism combines the task stage inferred from these representations with their overall strength of agreement with the reference trajectory. The demonstration provides both the progress coordinate and the calibration targets, combining both signals into a single progress function without training a separate reward model. Evaluated on local manipulation state gains in official LIBERO 
    
[^123]: UAMCoord：面向按需网络级eVTOL服务调度的时空强化学习

    UAMCoord: Spatiotemporal Reinforcement Learning for On-Demand Network-Level eVTOL Service Scheduling

    [https://arxiv.org/abs/2612.36439](https://arxiv.org/abs/2612.36439)

    提出UAMCoord——一种结构感知的时空强化学习框架，通过OD对齐的异构状态表示、选择性状态空间建模与动作掩码，将网络级eVTOL派遣建模为受约束的跨期调度问题，实现即时服务与未来网络运力的联合优化。

    

    按需城市空中交通需要在随机需求下，协调规模有限的电动垂直起降飞行器机队来服务相互竞争的起讫点（OD）需求。每次派遣在服务当前乘客的同时，还需确定飞机在完成依赖于航线的飞行、周转和充电作业后将于何时何地重新可用，从而将即时服务与未来网络运力耦合在一起。我们将网络级eVTOL派遣问题表述为一个受约束的跨期服务调度问题，并提出UAMCoord——一种结构感知的时空强化学习框架。UAMCoord构建与OD对齐的异构需求、垂直机场与机队状态表示，利用选择性状态空间建模来捕捉需求动态和延迟的飞机回收过程，并通过动作掩码将学习到的服务优先级转化为可行的调度决策。实验在三个……（原文摘要在此处被截断）

    arXiv:2612.36439v1 Announce Type: new  Abstract: On-demand urban air mobility requires the coordination of a limited fleet of electric vertical takeoff and landing (eVTOL) aircraft across competing origin-destination (OD) services under stochastic demand. Each dispatch serves current passengers while determining when and where the aircraft becomes available after route-dependent flight, turnaround, and charging operations, thus coupling immediate service with future network capacity. We formulate network-level eVTOL dispatching as a constrained intertemporal service-scheduling problem and propose UAMCoord, a structure-aware spatiotemporal reinforcement learning framework. UAMCoord constructs OD-aligned representations of heterogeneous demand, vertiport, and fleet states, uses selective state-space modeling to capture demand dynamics and delayed aircraft recovery, and converts learned service priorities into feasible dispatch decisions through action masking. Experiments on three- and f
    
[^124]: SLOVA：通过视觉-动作对齐的多任务策略学习，用于区分动作不同但外观相似的观测

    SLOVA: Multi-Task Policy Learning via Visual-Action Alignment for Separating Look-Alike Observations Whose Actions Differ

    [https://arxiv.org/abs/2612.36421](https://arxiv.org/abs/2612.36421)

    提出SLOVA多任务操作策略，通过视觉特征与动作自编码器潜在表示之间的对比损失对齐视觉与动作，迫使视觉编码器区分外观相似但动作不同的观测，该方法仅用于训练、部署时零额外参数，在LIBERO五个套件130个仿真任务上达到96.2%平均成功率。

    

    许多多任务操作策略通过演示数据进行训练，其损失作用于动作头的输出，并以此端到端地训练视觉编码器。看起来相似的观测可能需要不同的动作，然而这种损失从未直接要求视觉特征将它们区分开来。我们引入了一个视觉-动作对齐目标，即策略的视觉特征与动作自编码器潜在表示之间的对比损失。对于每个观测，该目标要求其视觉特征能够从训练批次中的所有动作块（action chunks）中识别出接下来的动作块。因此，其梯度会集中于那些视觉编码器尚无法区分但动作却不同的观测上。该目标仅在训练阶段使用，部署时不会增加任何参数。我们的策略 SLOVA 在五个 LIBERO 套件共 130 个仿真任务上取得了 96.2% 的平均成功率，在规模最大的 LIBERO-90 套件上达到 95.7%。在低成本机械臂的真实世界测试中，它……

    arXiv:2612.36421v1 Announce Type: cross  Abstract: Many multi-task manipulation policies are trained from demonstrations with a loss on the output of an action head, which also trains the visual encoder end to end. Observations that look alike can call for different actions, yet this loss never directly asks the visual features to separate them. We add a visual-action alignment objective, a contrastive loss between the policy's visual features and the latent of an action auto-encoder. For each observation, the objective asks its visual features to identify the following action chunk among all chunks in a training batch. Its gradient therefore concentrates on observations that the visual encoder cannot yet separate but whose actions differ. The objective is training-only and adds no parameters at deployment. Our policy, SLOVA, reaches 96.2% average success on 130 simulated tasks in five LIBERO suites and 95.7% on LIBERO-90, the largest suite. In real-world tests on a low-cost arm, it su
    
[^125]: 递归效用下连续时间随机控制的数据驱动策略梯度学习

    Data-Driven Policy Gradient Learning for Continuous-Time Stochastic Control under Recursive Utility

    [https://arxiv.org/abs/2612.36407](https://arxiv.org/abs/2612.36407)

    本文提出了一种针对递归效用下连续时间随机控制的无模型强化学习算法，利用随机极大值原理将哈密顿梯度分解为边际效用过程与马尔可夫归一化梯度并分别通过内循环学习，同时建立了算法的收敛性。

    

    本文针对具有递归效用目标的连续时间随机控制问题，开发了一种无模型强化学习（RL）算法。与经典的加性设定不同，该目标由一个倒向随机微分方程（BSDE）的初始值给出，其驱动项依赖于不可观测的效用过程。利用随机极大值原理（SMP），我们推导出一个策略梯度公式，将哈密顿量梯度分解为一个边际效用过程和一个马尔可夫归一化梯度。前者通过最小化由递归效用对偶表示导出的带惩罚对偶目标来学习，后者则通过使用基于SMP的扰动目标最小化加权 $L^2$ 逼近误差来估计。这两个学习过程构成了策略梯度算法的内循环，外循环则用于策略优化。我们建立了该算法的收敛性。

    arXiv:2612.36407v1 Announce Type: cross  Abstract: This paper develops a model-free reinforcement learning (RL) algorithm for continuous-time stochastic control with recursive utility objective. Unlike the classical additive setting, the objective is given by the initial value of a backward stochastic differential equation (BSDE) whose driver depends on unobservable utility processes. Using the stochastic maximum principle (SMP), we derive a policy-gradient formula that factorizes the Hamiltonian gradient into a marginal utility process and a Markovian normalized gradient. The former is learned by minimizing a penalized dual objective derived from the dual representation of recursive utility, while the latter is estimated through minimizing a weighted $L^2$ approximation error using an SMP-based perturbation target. These two learning procedures form the inner loops of a policy-gradient algorithm, with an outer loop for policy optimization. We establish the convergence of the algorithm
    
[^126]: Swivel：从真实世界视频中学习旋转感知的视频运动控制

    Swivel: Learning Rotation-Aware Video Motion Control from Real-World Videos

    [https://arxiv.org/abs/2612.36404](https://arxiv.org/abs/2612.36404)

    Swivel利用3D基础模型从真实视频中自动提取刚体部分及其六自由度运动，无需人工标注即构建大规模配对数据集，并据此训练视频扩散模型实现稀疏而精确的六自由度旋转感知运动控制。

    

    arXiv:2612.36404v1 公告类型：cross 摘要：视频生成的运动控制规定了片段内容的平移与旋转。要训练模型遵循显式旋转，需要逐帧的六自由度（6-DoF）监督，而真实拍摄的素材无法提供这种监督。因此，先前的工作依赖于仿真数据或机器人数据，但这会给通用的运动编辑带来域偏移问题。我们提出了Swivel，一个仅利用真实世界视频学习六自由度视频运动控制的框架。该框架建立在对3D基础模型的一个观察之上：仅凭这些模型的输出，就可以自动提议片段中的刚体部分，并在没有任何人工标注的情况下测量每个部分的六自由度运动，从而将普通的视频素材转化为一个由片段与六自由度轨迹配对组成的大规模语料库。随后，我们在这个语料库上训练视频扩散模型，实现稀疏但精确的六自由度控制，以屏幕空间中旋转的立方体作为条件信号，并且该模型同时支持……

    arXiv:2612.36404v1 Announce Type: cross  Abstract: Motion control for video generation prescribes the translation and the rotation of the content of a clip. Training a model to follow an explicit rotation requires per-frame six-degree-of-freedom supervision that real footage does not provide. Prior work therefore relies on simulation or robotics data, but this introduces a domain shift for general motion editing. We present Swivel, a framework that learns 6-DoF video motion control from real-world video alone. It builds on an observation about 3D foundation models: from their outputs alone, the rigid parts of a clip can be proposed automatically and the 6-DoF motion of each part can be measured without any human marking, which turns ordinary footage into a large corpus of clips paired with 6-DoF trajectories. We then train a video diffusion model on this corpus for sparse but precise 6-DoF control, with rotating cubes in screen space as the condition signal, and the model supports both
    
[^127]: CR-PFN：竞争风险场景下累积发病率的上下文预测

    CR-PFN: In-Context Prediction of Cumulative Incidence under Competing Risks

    [https://arxiv.org/abs/2612.36398](https://arxiv.org/abs/2612.36398)

    CR-PFN是一种仅用合成数据训练的先验数据拟合网络，通过上下文学习在竞争风险场景下一次前向传播即可预测2至6种原因的累积发病率函数，其预测精度超越了原因特定Cox回归和逐原因应用的SurvivalPFN。

    

    当受试者可能因多种互斥原因之一而发生事件时，研究者关注的核心指标是每种原因的累积发病率函数（CIF），但目前的竞争风险模型需要对每个数据集单独拟合，且在小规模队列上并不可靠。我们提出了CR-PFN，这是一种仅在合成任务上训练的先验数据拟合网络：它将新数据集中含删失的训练行作为上下文读取，并在一次前向传播中返回两至六种原因的连贯CIF。该方法结合了以下设计：一种合成先验，使任务中所有原因特定风险函数由同一公式生成并在原因之间共享结构；一种将时间与原因置于同一概率单纯形上的输出形式；以及精确的闭式训练目标。在12个留出数据集上，CR-PFN将原因特定Cox回归的积分Brier分数降低了3.2%（12个数据集中的10个表现更优），并且在全部六项指标上都优于对每种原因单独应用一次的单事件模型SurvivalPFN；

    arXiv:2612.36398v1 Announce Type: cross  Abstract: When a subject can fail from one of several mutually exclusive causes, the quantity of interest is the cumulative incidence function (CIF) of each cause, but current competing-risk models are fitted to every dataset separately and are unreliable on small cohorts. We present CR-PFN, a prior-data fitted network that is trained on synthetic tasks only, reads the censored training rows of a new dataset as context, and returns coherent CIFs of two to six causes in one forward pass. It combines a synthetic prior that draws all cause-specific hazards of a task from one formula with shared structure between causes, an output that places time and cause on one probability simplex, and exact closed-form training targets. On 12 held-out datasets, CR-PFN lowers the integrated Brier score of cause-specific Cox regression by 3.2\% (better on 10 of 12), and it is better than the single-event SurvivalPFN applied once per cause on all six metrics; the g
    
[^128]: Firefly：面向位精确并行端侧部署的无乘法器脉冲状态空间模型

    Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment

    [https://arxiv.org/abs/2612.36394](https://arxiv.org/abs/2612.36394)

    Firefly提出了一个完全无乘法器的脉冲驱动状态空间模型，在真实神经形态芯片上实现了位精确的并行整数端侧部署，且无需重新训练即可达到与使用乘法的int8版本几乎相同的精度。

    

    脉冲神经网络承诺实现无乘法器的推理，但实际上其递归和投影运算仍然执行真正的乘法，且其宣称的高效率是模拟所得，而非在硬件上实测得到。我们提出了Firefly，一个脉冲驱动的状态空间模型，将其部署为完全无乘法器的整数流水线，并在真实的神经形态片上系统（SoC）上实现位精确。每一个重型权重层都只消耗二进制脉冲，且块间残差本身就是一个脉冲流，因此主干网络仅需累加运算；随后用两项2的幂次相加消除了最后的标量乘法，使脉冲核心中不再存在任何乘法器，无需重新训练，且与使用乘法的int8精度相比仅相差+0.42/+0.13/-0.11个百分点。两项设计选择使该部署既精确又可并行：一个是写成定点迭代的门控软重置核心，使得训练中使用的并行扫描与推理中使用的顺序扫描能够计算出相同的递归……（摘要原文在此处截断）

    arXiv:2612.36394v1 Announce Type: cross  Abstract: Spiking neural networks promise multiplier-free inference, but in practice their recurrences and projections still perform real multiplies, and the claimed efficiency is simulated rather than measured on hardware. We present Firefly, a spike-driven state-space model that we deploy as a fully multiplier-free integer pipeline, bit-exact on a real neuromorphic system-on-chip (SoC). Every heavy weight layer consumes binary spikes and the inter-block residual is itself a spike stream, so the backbone is accumulate-only; two-term additive powers of two then remove the last scalar multiplies, leaving no multiplier anywhere in the spike core, without retraining and within +0.42/+0.13/-0.11 pp of multiply-using int8 accuracy. Two design choices make this deployment exact and parallel: a gated soft-reset core written as a fixed-point iterate, so the parallel scan used in training and the sequential sweep used at inference evaluate the same recur
    
[^129]: 神经坍缩中类别子集化的几何理论及其在机器遗忘中的应用

    A Geometric Theory of Class Subsetting in Neural Collapse with Applications to Machine Unlearning

    [https://arxiv.org/abs/2612.36393](https://arxiv.org/abs/2612.36393)

    本文建立了单纯形等角紧框架的子集封闭性质，将神经坍缩理论扩展到类别集合变化的情形，并提出类别中心特征反转（CCFR）作为类别级机器遗忘中在表示层面检测残留知识的诊断方法。

    

    深度神经网络在训练的末期阶段会表现出神经坍缩（NC）现象，此时最后一层特征与分类器收敛到一个高度对称的单纯形等角紧框架。现有的NC理论主要刻画完整类别集合的几何结构，而类别集合发生变化时的演化在很大程度上尚未被探索。这一局限性尤其与类别级机器遗忘相关，因为传统指标难以在表示层面检测残留知识。为了填补这一空白，我们引入类别中心特征反转（CCFR）作为诊断方法，并将NC理论扩展到变化的类别集合。首先，我们建立了单纯形等角紧框架的子集封闭性质，证明任何类别子集重新中心化后的类别均值仍构成一个单纯形等角紧框架。因此，在理想NC条件下，原始模型与重新训练的模型在保留类别之间表现出相同的中心化余弦相似度……

    arXiv:2612.36393v1 Announce Type: new  Abstract: Deep neural networks exhibit neural collapse (NC) during the terminal phase of training, where last-layer features and classifiers converge to a highly symmetric simplex equiangular tight frame (simplex ETF). Existing NC theory primarily characterizes the geometry of the complete class set, leaving its evolution under class-set changes largely unexplored. This limitation is particularly relevant to class-level machine unlearning, where conventional metrics struggle to detect residual knowledge at the representation level. To address this gap, we introduce Class Center Feature Reversal (CCFR) as a diagnostic method and extend NC theory to varying class sets. First, we establish the subset closure property of simplex ETFs, proving that the recentered class means of any class subset form a simplex ETF. Consequently, the original and retrained models exhibit identical centered cosine similarities among retained classes under ideal NC conditi
    
[^130]: 变化预算下的非平稳量子老虎机

    Non-Stationary Quantum Bandits under a Variation Budget

    [https://arxiv.org/abs/2612.36392](https://arxiv.org/abs/2612.36392)

    该论文提出了针对变化预算下非平稳量子多臂老虎机的周期性重启算法，实现了 $\widetilde{O}(K+\sqrt{K V_T T})$ 的动态遗憾，并在中等漂移情形下将经典的 $T^{2/3}$ 依赖性优化为 $\sqrt{T}$，证明了量子优势在非平稳环境中仍可通过重启策略得以保持。

    

    我们研究均值奖励随时间变化的随机多臂老虎机问题。量子均值估计相比经典采样可以使用更少的查询次数，它通过对同一臂的多次查询产生一个估计值。如果均值在计算过程中发生变化，学习者无法像处理单个样本那样给较早的查询赋予较低的权重。我们证明，周期性地重启学习者可以保持量子优势。对于具有有界奖励和已知变化预算 $V_T$ 的 $K$ 个臂，我们的算法在 $T$ 轮内实现了动态遗憾 $\widetilde{O}(K+\sqrt{K V_T T})$。我们假设每个奖励预言机关于臂的均值满足利普希茨连续性。在中等漂移情形下，我们的界将经典的 $T^{2/3}$ 依赖性改进为 $\sqrt{T}$，这对于每次仅查询一个臂的学习者而言，在对数因子范围内是最优的。我们还针对未知的 $V_T$ 学习重启间隔，给出了量子线性老虎机的条件性归约，并测试了预测的性能。（注：原文摘要在末尾被截断）

    arXiv:2612.36392v1 Announce Type: cross  Abstract: We study stochastic multi-armed bandits whose mean rewards change over time. Quantum mean estimation can use fewer queries than classical sampling. It produces one estimate from many queries to the same arm. If the mean changes during the computation, the learner cannot give earlier queries less weight as it could with individual samples. We show that periodically restarting the learner preserves a quantum advantage. For $K$ arms with bounded rewards and known variation budget $V_T$, our algorithm achieves dynamic regret $\widetilde{O}(K+\sqrt{K V_T T})$ over $T$ rounds. We assume each reward oracle is Lipschitz in the arm's mean. In the moderate-drift regime, our bound improves the classical $T^{2/3}$ dependence to $\sqrt{T}$, optimal up to logarithmic factors for learners that query one arm at a time. We also learn the restart interval for unknown $V_T$, give a conditional reduction for quantum linear bandits, and test the predicted 
    
[^131]: 帕累托变分自编码器

    Pareto Variational Autoencoder

    [https://arxiv.org/abs/2612.36387](https://arxiv.org/abs/2612.36387)

    本文提出了一类新的对称帕累托分布以及基于γ-幂散度最小化的ParetoVAE模型，能够捕捉生成建模中的重尾目标分布，并提升图像去噪等下游任务对噪声的鲁棒性。

    

    本文引入了一类新的多元幂律分布——对称帕累托分布，它可以被视为多元t分布在基于ℓ1范数意义下的对应物，其动机在于捕捉生成建模中目标分布的重尾特性，并为其在诸如图像去噪等下游任务中带来对噪声的鲁棒性。symPareto分布在γ-幂散度方面具有许多吸引人的信息几何性质，而γ-幂散度是传统变分自编码器（VAE）模型的核心——Kullback-Leibler散度——在幂族分布下的一种自然替代。利用变分推断的联合最小化视角，本文提出了ParetoVAE，这是一种最小化两个统计流形之间γ-幂散度的概率自编码器。ParetoVAE在先验与（后验中）均采用symPareto分布……（原文摘要在此处被截断）

    arXiv:2612.36387v1 Announce Type: cross  Abstract: This paper introduces a new class of multivariate power-law distributions---the symmetric Pareto (symPareto) distribution---which can be viewed as an $\ell_1$-norm-based counterpart of the multivariate $t$ distribution, with the motivation of capturing the heavy tail of the target distribution in generative modeling and bringing robustness to noise in downstream tasks such as image denoising. The symPareto distribution possesses many attractive information-geometric properties with respect to the $\gamma$-power divergence that is a natural alternative to the Kullback-Leibler divergence, the core of the conventional variational autoencoder (VAE) models, for power families. Leveraging the joint minimization view of variational inference, this paper proposes the ParetoVAE, a probabilistic autoencoder that minimizes the $\gamma$-power divergence between two statistical manifolds. ParetoVAE employs the symPareto distribution for both prior 
    
[^132]: NoteStradamus：用于预测封闭大语言模型行为的笔记

    NoteStradamus: Notes to Predict Closed LLM Behavior

    [https://arxiv.org/abs/2612.36386](https://arxiv.org/abs/2612.36386)

    提出“行为笔记”方法：由语言模型根据封闭大模型答案的标注样本，为每个领域撰写描述其错误模式的一段解释，并通过智能体框架迭代优化笔记，从而在无法访问模型内部的情况下有效预测封闭大语言模型在新问题上的错误行为。

    

    语言模型通常通过不暴露模型权重或内部激活值的 API 进行部署。为了决定在哪些场景下可以依赖这些模型，用户需要了解哪些输入往往会导致错误。本文研究了“行为笔记”：从一个语言模型针对目标模型回答的标注样本出发，为每个主题领域撰写一段解释，描述目标模型容易答错的问题类型。由于一段听起来合理的笔记仍可能无法真正帮助预测，作者使用 MCC、Cohen's kappa 和 F1 等指标，检验笔记能否帮助一个预测器模型识别目标模型在来自同一领域的新问题上的错误。随后，作者提出了一种智能体框架，写作模型根据其草稿在留出样本上带来的预测提升程度，迭代地完善笔记。在来自 MMLU 和 MMLU-Pro 的 17 个测试领域上，与仅获得目标模型标注样本的基线相比，GPT-5.5 生成的单次笔记和智能体笔记在 kappa 和 F1 指标上均改善了对全部八个目标模型的错误预测表现。

    arXiv:2612.36386v1 Announce Type: new  Abstract: Language models are often deployed through APIs that do not expose model weights or activations. To decide where to rely on these models, users need to know which inputs tend to lead to errors. We study behavior notes: from labeled examples of a target model's answers, a language model writes a single explanation per subject domain that describes the kinds of questions the target gets wrong. A plausible-sounding note may still fail to help prediction, so we test whether a note helps a predictor model identify the target's errors on new questions from that domain, measured by MCC, Cohen's kappa and F1. We then propose an agent harness in which the writer iteratively refines its note based on how much its drafts improve prediction on held-out examples. On 17 test domains from MMLU and MMLU-Pro, single-pass and agent notes from GPT-5.5 improve prediction for all eight targets we study in kappa and F1, compared with a baseline given the targ
    
[^133]: 切分层与协议如何塑造分割学习的泛化能力

    How Cut Layers and Protocols Shape the Generalization of Split Learning

    [https://arxiv.org/abs/2612.36372](https://arxiv.org/abs/2612.36372)

    该论文通过将分割学习中各层更新表示为切分点的函数，证明了在匹配初始化、步长和随机性的条件下，序贯分割学习与SFL-V1的迭代在不同切分层之间保持不变，并基于平均 $L_2$ 稳定性分析，在无需梯度一致有界假设下给出了凸与非凸泛化边界，揭示了客户端梯度能量在稳定性（$M^{-2}$）与优化残差（$M^{-1}$）中的不同缩放规律。

    

    我们将分割学习中每一层的更新表示为切分点的函数。在匹配的初始化、步长和随机性条件下，我们证明了精确更新使得序贯分割学习与分割联邦学习V1（SFL-V1）中的每一次迭代在不同切分点之间保持不变。SFL-V2仅对客户端参数取平均，因此即使客户端数据完全相同，训练轨迹也可能不同。层导数将梯度能量与扰动传递分离开来。我们的平均 $L_2$ 稳定性分析考虑了重复采样，在无需梯度一致有界假设的情况下，给出了凸情形和有限时域非凸情形的泛化边界。在具有 $M$ 个客户端和弱反馈的凸SFL-V2中，客户端梯度能量在平方稳定性边界中的权重为 $M^{-2}$，而在主导优化残差中的权重为 $M^{-1}$，服务器能量则保持完全权重。在随机化输出处期望意义下的Polyak-Lojasiewicz不等式给出了非凸超额风险边界。对于固定设……（摘要原文在此处截断）

    arXiv:2612.36372v1 Announce Type: new  Abstract: We express each layer's update in split learning as a function of the cut. With matched initialization, stepsizes and randomness, we prove that exact updates preserve every iterate across cuts in Sequential Split Learning and Split Federated Learning V1 (SFL-V1). SFL-V2 averages only client parameters, so trajectories can differ even with identical client data. Layer derivatives separate gradient energy from perturbation transfer. Our on-average $L_2$ stability analysis accounts for repeated sampling and gives convex and finite-horizon nonconvex generalization bounds without uniformly bounded gradients. In convex SFL-V2 with $M$ clients and weak feedback, client gradient energy carries weight $M^{-2}$ in the squared stability bound but $M^{-1}$ in the leading optimization residual. Server energy retains full weight. A Polyak-Lojasiewicz inequality in expectation at the randomized output yields a nonconvex excess-risk bound. For fixed-des
    
[^134]: Raiden：面向双臂YAM机械臂的多模态数据采集与数字孪生策略评估

    Raiden: Multi-Modal Data Collection and Digital-Twin Policy Evaluation for Bimanual YAMs

    [https://arxiv.org/abs/2612.36361](https://arxiv.org/abs/2612.36361)

    提出了开源工具包Raiden及其数字孪生版本Raiden-Sim，为双臂YAM机械臂打通了从多模态遥操作示教数据采集到自动化、统计严谨的策略评估的完整流程，并发布了含九个双臂任务、每个任务200条示教数据的基准。

    

    机器人学习的进展依赖于示教数据的收集和策略的评估，而这两者在产出结果之前都需要大量的工程投入。我们提出了Raiden，一个面向双臂YAM机械臂的开源工具包，它在这两方面都降低了成本。在数据采集方面，它负责相机标定、多模态感知和遥操作；在评估方面，它提供策略服务、受控初始条件、评分以及统计上严谨的对比。我们还推出了与之对应的Raiden-Sim，它可以在工作站的数字孪生上原样运行相同的流程，使操作者无需机器人硬件即可收集示教数据，策略也可以被自动评估。我们发布了已针对真实工作站调校好的数字孪生，以及一个包含九个双臂任务的基准测试，每个任务配有200条遥操作示教数据。我们评估了两个视觉-语言-动作模型、两个世界-动作模型（WAMs）以及一个……（摘要原文在此处截断）

    arXiv:2612.36361v1 Announce Type: cross  Abstract: Progress in robot learning relies on collecting demonstrations and evaluating policies, and both demand substantial engineering effort before producing results. We present Raiden, an open-source toolkit for bimanual YAM arms that lowers this cost on both sides. For data collection, it handles camera calibration, multi-modal perception, and teleoperation. For evaluation, it provides policy serving, controlled initial conditions, scoring, and statistically rigorous comparisons. We also present its counterpart, Raiden-Sim, which runs the same pipeline unchanged on a digital twin of the station, so operators can collect demonstrations without robot hardware and policies can be evaluated automatically. We release the twins already tuned to their real stations, along with a benchmark of nine bimanual tasks, each with 200 teleoperated demonstrations. We evaluate two vision-language-action models (VLAs), two world-action models (WAMs), and an 
    
[^135]: 先测量：自主研究回路的噪声底限主导其接受规则

    Measure First: The Noise Floor of an Autonomous Research Loop Dominates Its Accept Rule

    [https://arxiv.org/abs/2612.36359](https://arxiv.org/abs/2612.36359)

    该论文通过480次重跑生产级流水线、分析26个系统的源代码以及重放11种决策规则，首次系统测量了自主研究回路评分信号的噪声水平，证明运行间噪声极大并主导了改动的接受判断，使真实改进无法与噪声区分。

    

    自主研究智能体会修改自己的代码、重新训练、评估，并在分数提高时保留该改动。近期工作为这种“保留或丢弃”的决策提出了更好的统计检验方法。我们认为首要问题在于没有人测量分数本身有多大的噪声，而我们以四种方式对其进行了测量。首先，我们将一条生产级 LLM 蒸馏与量化流水线原封不动地在十六种设置下各重跑三十次（共480次运行）：不同设置之间的运行间波动相差3.7倍，且该流水线作者所追求的改进无法与这种噪声区分开来。其次，我们阅读了26个系统的源代码：18个已部署的智能体回路中有16个在单次运行后即保留改动，且没有一个在代码中强制执行噪声估计。第三，我们在测得的运行数据上重放了11种决策规则。五次运行的 Welch t 检验在半个标准差的效应量下达到0.180的检验功效，而我们尝试过的最有效 e-过程仅达到0.099……

    arXiv:2612.36359v1 Announce Type: new  Abstract: Autonomous research agents change their code, retrain, evaluate, and keep the change if the score went up. Recent work proposes better statistical tests for this keep-or-discard decision. We argue that the first problem is that nobody measures how noisy the score is, and we measure it in four ways. First, we re-run one production LLM distillation-and-quantization pipeline, unchanged, thirty times in each of sixteen settings (480 runs): run-to-run spread varies 3.7-fold across settings, and the improvement the pipeline's own authors were chasing cannot be distinguished from this noise. Second, we read the source code of 26 systems: sixteen of eighteen deployed agent loops keep a change after a single run, and none enforces a noise estimate in code. Third, we replay eleven decision rules on the measured runs. A five-run Welch t-test reaches 0.180 power at half a standard deviation where the best valid e-process we tried reaches 0.099, and 
    
[^136]: KU-GAD：基于已知-未标注判别的半监督图异常检测再思考

    KU-GAD: Rethinking Semi-Supervised Graph Anomaly Detection with Known-Unlabeled Discrimination

    [https://arxiv.org/abs/2612.36355](https://arxiv.org/abs/2612.36355)

    提出理论驱动的KU-GAD框架，从群体视角证明已知-未标注判别分数能保持异常与正常的似然比排序，并通过正常校准的多跳图响应从多尺度图表示中估计异常排序分数。

    

    半监督图异常检测（GAD）通常只能获得少量经过验证的正常节点，而异常标签仍然不可用。现有方法通过正常性建模或替代信号间接推断异常信息，尚不清楚观察到的未标注节点群体能否直接为异常排序提供监督。在本工作中，我们从群体视角重新审视这一设定，并证明在固定表示和代表性正常采样的条件下，最优的已知-未标注判别分数能够保持异常与正常的似然比排序。基于这一洞察，我们提出了KU-GAD，一个理论指导的框架，用于从多尺度图表示中估计异常排序分数。由于异常可能产生于不同的结构上下文，KU-GAD构建正常校准的多跳图响应，以捕获跨传播尺度的异常证据。

    arXiv:2612.36355v1 Announce Type: new  Abstract: Semi-supervised graph anomaly detection (GAD) typically has access to only a small set of verified normal nodes, while anomaly labels remain unavailable. Existing methods infer anomaly information indirectly through normality modeling or surrogate signals, leaving unclear whether the observed unlabeled population can provide direct supervision for anomaly ranking. In this work, we revisit this setting from a population perspective and show that, under a fixed representation and representative normal sampling, the optimal known-unlabeled discrimination score preserves the anomaly-to-normal likelihood-ratio ordering. Based on this insight, we propose KU-GAD, a theory-guided framework for estimating anomaly ranking scores from multi-scale graph representations. Since anomalies may arise from different structural contexts, KU-GAD constructs normal-calibrated multi-hop graph responses to capture anomaly evidence across propagation scales. A h
    
[^137]: 扩散Transformer中实现细粒度质量-延迟控制的弹性秩分配

    Elastic Rank Allocation for Fine-Grained Quality-Latency Control in Diffusion Transformers

    [https://arxiv.org/abs/2612.36351](https://arxiv.org/abs/2612.36351)

    提出ElasticRank方法，利用激活白化奇异值分解构建嵌套低秩近似，通过跨模块和采样步骤弹性分配秩，实现扩散Transformer细粒度的质量-延迟控制。

    

    流匹配与蒸馏技术的进步使得现代扩散模型能够以更少的采样步骤生成高质量输出。然而，在步数较少的情况下，每改变一步采样步数都会使单请求计算量产生较大比例的变化，这使得基于步数的质量-延迟控制日益粗粒化。我们提出ElasticRank，通过跨模块和采样步骤自适应调整秩来实现细粒度的质量-延迟控制。ElasticRank采用激活白化奇异值分解构建嵌套的低秩近似，使秩配置可以在不同请求之间或采样轨迹内部切换，而无需额外的因子传输。在实测延迟预算约束下，ElasticRank在模块与采样步骤之间联合分配秩，以最小化轨迹误差的代理指标。我们进一步建立了所得秩分配相对于该代理指标的最优性间隙的界。

    arXiv:2612.36351v1 Announce Type: new  Abstract: Advances in flow matching and distillation have enabled modern diffusion models to generate high-quality outputs with fewer sampling steps. With fewer steps, however, changing the step count by one alters a larger fraction of per-request computation, making step-count-based quality-latency control increasingly coarse. We propose ElasticRank, which enables fine-grained quality-latency control by adapting ranks across modules and sampling steps. ElasticRank employs activation-whitened singular value decomposition to construct nested low-rank approximations, allowing rank configurations to be switched across requests or within a sampling trajectory without additional factor transfers. Under a measured-latency budget, ElasticRank jointly allocates ranks across modules and sampling steps to minimize a proxy for trajectory error. We further establish a bound on the optimality gap of the resulting rank allocation with respect to this proxy. Exp
    
[^138]: 相同的排名，不同的学习结果：评估用于机器人学习的视觉奖励

    Same Rankings, Different Learning Outcomes: Evaluating Visual Rewards for Robot Learning

    [https://arxiv.org/abs/2612.36350](https://arxiv.org/abs/2612.36350)

    本研究通过仿真与真实机器人的强化学习实验证明，视觉奖励模型的离线评估分数（时间相关性与轨迹排名）无法可靠预测其对策略学习的实际效用，高分奖励甚至可能阻碍学习，因此离线指标改进并不代表学习效用的提升。

    

    视觉奖励与价值模型旨在支持策略学习，然而它们的质量通常通过离线时间相关性和轨迹质量排名来评估。在这些指标上的强劲表现被解读为其预测能为学习提供有用奖励的证据。我们通过在仿真和真实机器人上的强化学习实验来检验这一解读。较高的离线分数并不总能转化为学习收益，添加高分奖励甚至可能阻碍学习。受控变换实验揭示，尽管排名分数完全相同，学习结果却存在显著差异，而更强的时间相关性反而可能偏向效果较差的奖励。通过离线分数选择奖励模型，同样没有表现出相比均匀随机选择的明显优势。这些发现表明，所评估的离线指标的改进并不能确立学习效用的改进。

    arXiv:2612.36350v1 Announce Type: cross  Abstract: Visual reward and value models aim to support policy learning, yet their quality is often assessed through offline temporal correlation and trajectory-quality ranking. Strong performance on these metrics has been interpreted as evidence that their predictions provide useful rewards for learning. We test this interpretation through reinforcement learning experiments in simulation and on real robots. High offline scores do not consistently translate into learning gains, and adding highly scored rewards can even hinder learning. Controlled transformations reveal substantial differences in learning outcomes despite identical ranking scores, while stronger temporal correlation can favor less effective rewards. Selecting reward models by offline scores likewise shows no clear advantage over uniform random selection. These findings show that improvements in the evaluated offline metrics do not establish improvements in learning utility. Wheth
    
[^139]: 智能体基准测试的进展中有多少是可认证的？

    How Much of Agent-Benchmark Progress Is Certifiable?

    [https://arxiv.org/abs/2612.36344](https://arxiv.org/abs/2612.36344)

    该论文提出以比特为单位量化智能体基准测试中的选择代价，推导出可认证最小提升的精确公式（乘积 e 值可达到该极限），并应用于 SWE-bench Verified：新任务提升的符号可在 369 比特选择下得到认证，但新环境提升的认证代价要高得多。

    

    智能体基准测试既被用于构建系统，也被用于报告系统，因此所报告的提升是经过选择之后的提升。我们以比特为单位对选择进行计价，并追问哪些结论能够成立。基准测试分数可以支持两种论断：一是系统在来自基准测试自身环境的新任务上表现更好，二是系统在全新环境中表现更好。对于第二种论断，选择所需付出的代价要大得多。在 n 个环境和 b 比特选择的条件下，当每个环境都显现出提升时，可被认证的最小提升恰好为 c(2^((b+log₂(1/δ))/n)−1)，其中 c 是单个环境可能承受的最大损失。乘积 e 值可以达到这一极限，而任何有效的认证器在某些实例上都必须支付同样的 b/n 项。在 SWE-bench Verified 上，最佳分数上升了 74.8 分。对于新任务，这一提升得到了认证：在不假设任务难度的条件下，其符号经受住了 369 比特的选择；在支付任何比较所需的 15.0 比特之后，仍有 61.9 分得以保留。

    arXiv:2612.36344v1 Announce Type: new  Abstract: Agent benchmarks are used both to build systems and to report them, so a reported gain is a gain after selection. We charge selection in bits and ask which claims survive. A benchmark score can support two claims: that a system does better on new tasks from the benchmark's own environments, and that it does better in new environments. For the second claim, selection costs far more. With $n$ environments and $b$ bits of selection, the smallest gain that can be certified when every environment shows it is exactly $c(2^{(b+\log_2(1/\delta))/n}-1)$, where $c$ is the largest loss an environment may suffer. A product e-value attains this limit, and every valid certifier pays the same $b/n$ term on some instance. On SWE-bench Verified the best score rose by 74.8 points. For new tasks the rise is certified: its sign survives 369 bits of selection with no assumption on task difficulty, 61.9 points survive the 15.0 bits that pay for any comparison
    
[^140]: 可解释特征之间的多对多稀疏路由

    Many-to-Many Sparse Routing between Interpretable Features

    [https://arxiv.org/abs/2612.36334](https://arxiv.org/abs/2612.36334)

    该论文通过在固定输入与输出特征字典之间拟合稀疏线性映射来建模MLP子层中可解释特征的多对多路由，其路由系数不仅能重建MLP输出，还可预测模型对特征干预的响应，并揭示出可加性组合的语义路由电路。

    

    我们通过在固定的输入与输出特征字典之间拟合一个稀疏线性映射，研究可解释特征如何在MLP子层内进行组合，从而表示多对多的特征路由。尽管该路由器被训练用于重建MLP的输出，但其各个系数能够预测MLP对针对性特征干预的响应方向和幅度，即使对应的输出特征仍处于未激活状态。在Qwen2.5-1.5B中不同深度的MLP上，我们研究了学习到的路由器的结构特征和预测能力。我们识别出两个电路，展示了路由模式如何以加性方式组合从而产生更复杂的行为：一个是展现出语义组合特性的代词与句首电路，另一个是展现出上下文依赖强化特性的冠词与介词电路。将我们的分析扩展至Gemma 3 1B和Qwen2.5-7B后，学习到的路由器的结构与预测特性依然……

    arXiv:2612.36334v1 Announce Type: cross  Abstract: We investigate how interpretable features combine across an MLP sublayer by fitting a sparse linear map between fixed input and output feature dictionaries, representing many-to-many feature routing. Although trained to reconstruct the MLP output, the router's individual coefficients predict the direction and magnitude of the MLP response to targeted feature interventions, even when the corresponding output features remain inactive. Across MLPs at varying depths in Qwen2.5-1.5B, we study the learned router's structural characteristics and predictive power. We identify two circuits that demonstrate how routing patterns can combine additively to produce more complex behaviors: a pronoun-and-sentence-start circuit exhibiting semantic composition, and an article-and-preposition circuit exhibiting context-dependent reinforcement. Extending our analyses to Gemma 3 1B and Qwen2.5-7B, the learned routers' structural and predictive properties p
    
[^141]: 面向多学习目标的可编程量子交替最小化电路

    Programmable quantum alternating minimization circuits for multiple learning objectives

    [https://arxiv.org/abs/2612.36330](https://arxiv.org/abs/2612.36330)

    本文提出可编程双区块量子交替最小化电路，通过目标寄存器选择损失与正则项并在多目标间共享条件更新，无需中间测量或经典反馈即可实现连贯训练，且电路共享可大幅减少约84%的门数量。

    

    优化算法通过将学习目标转化为参数更新，支撑着机器学习的效率与可扩展性。然而，跨目标的量子优化需要可编程的选择、可重用的更新以及连贯的训练。在此，我们提出可编程双区块量子交替最小化方法，利用一个目标寄存器来选择损失函数与正则化项，并使用数值描述符在兼容的目标之间驱动共享的条件更新。可逆的有限精度更新与反计算技术使得无需中间测量或经典反馈即可实现连贯预测。电路仿真表明，在固定的描述符槽位下，无论是一轮还是四轮更新，新增第九个评分损失均只需额外36个原生逻辑门。在8×8矩阵上运行八个损失、四轮更新的场景中，电路共享相较于独立的目标分支可将门数量减少83.7%。

    arXiv:2612.36330v1 Announce Type: new  Abstract: Optimization algorithms underpin the efficiency and scalability of machine learning by translating learning objectives into parameter updates. However, quantum optimization across objectives requires programmable selection, reusable updates and coherent training. Here we introduce programmable dual-block quantum alternating minimization, using an objective register to select losses and regularizers and numerical descriptors to drive shared conditional updates across compatible objectives. Reversible finite-precision updates and uncomputation enable coherent prediction without intermediate measurements or classical feedback. Circuit simulations show that adding a ninth rating loss within fixed descriptor slots requires 36 additional native logical gates for both one and four update rounds. For eight losses and four rounds on an $8 \times 8$ matrix, circuit sharing reduces gate counts by 83.7% relative to independent objective branches. Si
    
[^142]: 一种物理一致的梯度提升代理模型，用于含电池储能的风电并网电力系统充裕度评估

    A Physically Consistent Gradient-Boosted Surrogate for Adequacy Assessment in Wind-Integrated Power Systems with Battery Storage

    [https://arxiv.org/abs/2612.36325](https://arxiv.org/abs/2612.36325)

    该论文提出了一种物理一致的梯度提升机器学习代理模型，能够快速准确地预测含风电与电池储能电力系统的充裕度指标（LOLH、LOLE、EENS），从而大幅降低大规模概率性充裕度评估中时序仿真的计算成本。

    

    大规模概率性充裕度研究，尤其是时序仿真，计算成本高昂，这促使研究者采用机器学习代理模型来快速预测失负荷小时数（LOLH）、失负荷期望（LOLE）和期望缺供电量（EENS）。本文在10000个围绕充裕度标准随机生成的场景上训练梯度提升代理模型，每个场景包含一个32台机组的常规机组群、威布尔分布的风电资源以及电池储能系统（BESS）。每个场景均采用无储能的容量停运概率表（COPT）并在三种基于负荷的调度规则（贪心、风险感知、日前前瞻）下进行评估，且其风电特征与COPT保持参数上的一致性；另外4000个场景则在考虑机组停运的调度方式下进行时序仿真，该调度方式仅在出现实际短缺时才对电池放电。在2000个独立测试场景上……

    arXiv:2612.36325v1 Announce Type: cross  Abstract: Large-scale probabilistic adequacy studies, particularly chronological simulations, are computationally costly, which motivates machine-learning surrogates that predict loss-of-load hours (LOLH), loss-of-load expectation (LOLE) and expected energy not supplied (EENS) rapidly. This paper trains gradient-boosted surrogates on 10000 stochastically generated scenarios sampled around the adequacy standard, each combining a 32-unit conventional fleet, a Weibull-distributed wind resource and a battery energy storage system (BESS). Every scenario is evaluated with the capacity outage probability table (COPT) without storage and under three load-based dispatch rules (greedy, risk-aware, daily foresight), and its wind features are kept parametrically consistent with the COPT; 4000 further scenarios are simulated chronologically under outage-aware dispatch, which discharges the battery only into realised shortfalls. On 2000 independent test scena
    
[^143]: AquaPIC：通过预取输入级补偿提升设备端 LLM 量化性能

    AquaPIC: Boosting On-device LLM Quantization via Prefetching Input-wise Compensation

    [https://arxiv.org/abs/2612.36316](https://arxiv.org/abs/2612.36316)

    该论文提出 AquaPIC 方法，通过预取针对不同输入区域的专用低秩补偿器，在不增加数据传输量的前提下突破设备内存限制，有效恢复设备端 LLM 量化所损失的精度。

    

    训练后量化（PTQ）能够实现高效的本地 LLM 推理，但激进的量化会显著降低模型精度。恢复损失的精度通常需要额外的校正数据，但其收益受限于有限的设备内存预算。从二级存储预取校正数据可以克服这一容量限制，然而有限的传输带宽限制了校正数据的规模，因此紧凑的低秩补偿特别适合这一场景。我们提出了输入分区级补偿（IPC），通过为不同的输入区域存储专门的低秩补偿器来利用额外的二级存储容量，同时不增加每个输入所需传输的数据量。基于 IPC，AquaPIC 结合了输出误差对齐的聚类、共享的块级分区，以及一个轻量的基于残差的分区估计器，在前一个块执行的同时选择并预取相应的补偿器。

    arXiv:2612.36316v1 Announce Type: cross  Abstract: Post-training quantization (PTQ) enables efficient local LLM inference, but aggressive quantization can substantially degrade accuracy. Recovering this lost accuracy typically requires additional correction data, but the gains are constrained by limited device memory budget. Prefetching correction data from second-tier memory can overcome this capacity limit, yet limited transfer bandwidth constrains their size, making compact low-rank compensation particularly suitable for this setting. We introduce input-partition-wise compensation (IPC), which exploits additional second-tier capacity by storing specialized low-rank compensators for different input regions without increasing the amount of data fetched per input. Building on IPC, AquaPIC combines output-error-aligned clustering, shared block-level partitions, and a lightweight residual-based partition estimator to select and prefetch compensators while the preceding block executes. Ac
    
[^144]: 用于在仿真代理模型中捕捉系统结构的图神经网络

    Graph Neural Networks for Capturing System Structure in Surrogate Simulation Models

    [https://arxiv.org/abs/2612.36302](https://arxiv.org/abs/2612.36302)

    该论文提出了一种基于图神经网络的新型仿真元建模框架，首次支持模型结构随设计方案变化的仿真系统建模，并通过结合生成式网络使单一元模型能够同时输出汇总统计量和独立同分布样本。

    

    对于大型复杂仿真模型，元建模技术能够实现快速的运行预测以及基于仿真的多设计方案优化。现有的元建模方法，包括随机克里金法和标准神经网络，仅限于固定长度的数值输入向量和标量输出，无法处理仿真模型结构（例如排队网络拓扑或随机活动网络布局）在不同设计方案之间发生变化的情形。我们提出了一种新的仿真元建模框架，从两个互补的方面填补了这一空白。首先，我们采用图神经网络来编码可变的图结构以及实值和整数序参数，从而构建出“图元模型”（GMMs）。其次，我们将图神经网络与生成式神经网络（条件变分自编码器和LSTM）相结合，使得一个训练好的元模型即可产生诸如E[Y]的汇总统计量以及独立同分布的样本输出。

    arXiv:2612.36302v1 Announce Type: new  Abstract: For large, complex simulation models, metamodeling enables rapid operational prediction and simulation-based optimization over many alternative designs. Existing metamodeling methods, including stochastic kriging and standard neural networks, are limited to fixed-length numerical input vectors and scalar outputs, and cannot handle settings where a simulation model's structure (e.g., a queueing network topology or stochastic activity network layout) varies across designs. We introduce a new simulation metamodeling framework that addresses this gap in two complementary ways. First, we employ graph neural networks (GrNNs) to encode variable graph structure alongside real-valued and integer-ordered parameters, yielding "graph metamodels" (GMMs). Second, we combine GrNNs with generative neural networks (conditional variational autoencoders and LSTMs) so a single fitted metamodel can produce summary statistics like E[Y], i.i.d. samples from th
    
[^145]: 浅层ReLU回归中每一个有效宽度的局部吸引性

    Local Attraction to Every Effective Width in Shallow ReLU Regression

    [https://arxiv.org/abs/2612.36301](https://arxiv.org/abs/2612.36301)

    本文构造了一个强凸多项式目标函数，证明在浅层ReLU回归中从1到m的每个有效宽度都能被梯度流和梯度下降局部吸引，从而形成至少 $2^{m-1}$ 个连通分量的一致次优极小值，揭示了训练可能停留在任意有效宽度的现象。

    

    如果每个ReLU单元都保持活跃，训练能够选择多少个不同的断折平面？我们在一个三维盒子上构造了单一的强凸多项式目标函数，使得在宽度为 $m$ 的浅层网络中，从 $1$ 到 $m$ 的每一个有效宽度都是局部吸引的。在均匀输入、可训练偏置和带符号输出权重的条件下，总体梯度流与全批量梯度下降可以从一个由方向各异的初始参数构成的开集出发，到达将单元分配到各平面的每一个预设配置。即使在去除置换和正缩放之后，这些一致次优的极小值仍占据至少 $2^{m-1}$ 个连通分量；然而，在固定有效宽度下的平稳路径可以在不改变预测函数的情况下连通不同的分配方式。关键在于：将一个单元分离为两个副本时，若两者的权重均为正，损失可以降低；但对于我们的带符号分裂，损失则会升高。在该函数族中，最佳条件数……（原文摘要在此处截断）

    arXiv:2612.36301v1 Announce Type: cross  Abstract: How many distinct break planes can training select if every ReLU unit stays active? We construct a single strongly convex polynomial target on a three-dimensional box for which every effective width from $1$ to $m$ is locally attracting in a shallow network of width $m$. With uniform inputs, trainable biases and signed output weights, population gradient flow and full-batch gradient descent can reach each prescribed allocation of units to planes from an open set of initial parameters with distinct directions. These uniformly suboptimal minima occupy at least $2^{m-1}$ connected components even after removing permutations and positive rescalings, yet stationary paths at fixed effective width join different allocations without changing the predictor. The key is that separating two copies of a unit can lower the loss when both weights are positive but raises it for our signed splits. Within this family, the best condition number on the po
    
[^146]: 如何复用一个表示

    How to Reuse a Representation

    [https://arxiv.org/abs/2612.36293](https://arxiv.org/abs/2612.36293)

    本文研究了跨抽象层次复用表示（如训练历史摘要）的条件，并证明对于固定子空间更新的正则化最小二乘，所有可能单次更新前后的分数决定了保留每个分数的历史的最粗划分。

    

    我们研究学习者如何在不同的抽象层次之间复用一个表示。例如，学习者可能使用其训练历史的摘要来进行预测。但当学习者想要从新样本中学习时，仅足以做出预测的内容可能不再够用。两个历史可以在每个查询上给出相同的分数，然而在接收到相同的新样本之后却导致相反的决策。为了将该摘要复用于进一步的学习，学习者需要一种直接更新摘要的方法，其结果应当等同于将新样本添加到历史中并重新计算摘要。更一般地，我们研究一个抽象层次上的操作何时能在另一个层次上诱导出良定义的操作。对于在固定子空间中进行更新的正则化最小二乘法、任意实值目标以及不受限制的查询，所有可能的单次更新前后的分数确定了能够保留每个分数的历史的最粗划分……

    arXiv:2612.36293v1 Announce Type: new  Abstract: We study how a learner can reuse a representation across levels of abstraction. A learner might, for instance, use a summary of its training history to make predictions. But what suffices for prediction may no longer suffice when the learner wants to learn from a new example. Two histories can give the same scores on every query and lead to opposite decisions after the same new example.   To reuse the summary for further learning, the learner needs a way to update it directly. The result should be the same as if it had added the new example to the history and computed the summary again. More generally, we study when an operation at one level of abstraction induces a well-defined operation at another.   For regularized least squares with updates in a fixed subspace, arbitrary real targets and unrestricted queries, scores before and after all possible single updates determine the coarsest partition of histories that preserves every score a
    
[^147]: 基于固定ReLU递归的全程率最优Wasserstein生成

    Rate-Optimal All-Time Wasserstein Generation by Fixed ReLU Recurrences

    [https://arxiv.org/abs/2612.36284](https://arxiv.org/abs/2612.36284)

    该论文证明仅凭一个由单个实数偏置编程、宽度为$4k+29$的固定ReLU层递归，即可在所有时刻以率最优的$O((1+t)^{-1/k})$ Wasserstein误差逼近$[0,1]^k$上的任意Borel分布，并给出了即使对手可自适应选参也成立的匹配下界。

    

    我们确定了这样一种生成器的最坏情况Wasserstein误差：该生成器将一个固定的ReLU层反复应用于由标量均匀输入初始化的状态。对于$[0,1]^k$上的任意Borel分布，单个实数偏置即可编程一个宽度为$4k+29$的有理层，使其在每一个整数时刻$t\geq 0$、对所有有限的$p\geq 1$都达到$W_p$误差$O_{k,p}((1+t)^{-1/k})$。即使固定宽度的竞争者可以为每个目标分布和误差预算重新选择全部参数及统一的停止时间，所生成的分布仍存在与之匹配的下界。在给定阶数$p$时，输入Lipschitz常数的最优最坏情况增长指数为$\max\{p,k-1\}/k$。对于服务所有有限阶数的单一程序，所规定的最终界恰好在其超越一切多项式增长时才可实现。经过$T$次更新，该构造每个寄存器使用$O_k(T+1)$比特，并使用$O_k(\log^2(2+T))$个公平比特。

    arXiv:2612.36284v1 Announce Type: new  Abstract: We determine the worst-case Wasserstein error for a generator that repeatedly applies one fixed ReLU layer to a state initialized from a scalar uniform input. For any Borel law on $[0,1]^k$, a single real bias programs a rational layer of width $4k+29$ to attain $W_p$ error $O_{k,p}((1+t)^{-1/k})$ at every integer time $t\geq 0$ for all finite $p\geq 1$. A matching lower bound holds for the generated laws even if a fixed-width competitor chooses all parameters and a common stopping time anew for each target and budget. At a prescribed order $p$, the optimal worst-case growth exponent of the input Lipschitz constant is $\max\{p,k-1\}/k$. For one program serving all finite orders, a prescribed eventual bound is attainable precisely when it outgrows every polynomial. Through $T$ updates, the construction uses $O_k(T+1)$ bits per register and $O_k(\log^2(2+T))$ fair bits.
    
[^148]: OligoBench：用于寡核苷酸设计中生物特征发现的基础模型基准测试

    OligoBench: Benchmarking Foundation Models for Biological Feature Discovery in Oligonucleotide Design

    [https://arxiv.org/abs/2612.36282](https://arxiv.org/abs/2612.36282)

    OligoBench是一个基准测试框架，用于评估通用基础模型能否自主发现寡核苷酸设计中有生物学意义的特征，实验表明多个模型家族的基础模型在ASO和siRNA活性数据集上均一致优于仅使用寡核苷酸的基线方法。

    

    寡核苷酸设计的机器学习方法通常基于预定义的分子表示来预测活性，这使得RNA靶标的大部分生物学背景信息被排除在表示学习问题之外。我们提出了OligoBench，这是一个用于评估通用基础模型能否自主发现寡核苷酸设计中具有生物学意义特征的基准测试框架。与直接预测活性不同，模型接收一个寡核苷酸及其完整的目标转录本（不含结合位点或活性标签），并返回可执行的特征函数，这些特征函数通过固定的下游预测器进行评估。在涵盖反义寡核苷酸（ASO）和siRNA的四个活性数据集上，来自多个模型家族的基础模型始终优于仅使用寡核苷酸的基线方法。这些模型能够恢复相关的靶标背景信息，构建独特的表示，并产生明显的差异（摘要在此处被截断）。

    arXiv:2612.36282v1 Announce Type: new  Abstract: Machine learning approaches to oligonucleotide design typically predict activity from predefined molecular representations, leaving much of the biological context of the RNA target outside the representation-learning problem. We introduce OligoBench, a framework for benchmarking whether general-purpose foundation models can autonomously discover biologically informative features for oligonucleotide design. Rather than predicting activity directly, models receive an oligonucleotide and its complete target transcript, without the binding site or activity label, and return executable feature functions evaluated through fixed downstream predictors. Across four activity datasets spanning antisense oligonucleotides (ASOs) and siRNAs, foundation models from multiple model families consistently improve over oligonucleotide-only baselines. The models recover relevant target context, construct distinct representations, and produce clear difference
    
[^149]: einsum++：一种优化的广义爱因斯坦求和编译器

    einsum++: An Optimizing Generalized Einsum Compiler

    [https://arxiv.org/abs/2612.36277](https://arxiv.org/abs/2612.36277)

    本文提出einsum++编译器，将einsum算子推广以支持卷积、稀疏gather和Clebsch-Gordan乘积等操作，能够生成多种C++/CUDA实现并自动为硬件选择最快版本，并可作为PyTorch中的JIT编译器直接调用。

    

    受爱因斯坦求和约定的张量收缩运算所启发的"einsum"算子，被广泛应用于机器学习软件中，以紧凑的方式表达复杂的张量表达式。本文描述了对该算子的推广，使其能够涵盖另外三种对等变神经网络尤为关键的操作：卷积、稀疏gather（稀疏收集）以及Clebsch-Gordan乘积。将多个操作合并到单个einsum表达式中，可以进行后端优化，从而大幅提升性能。我们提出了一个名为einsum++的einsum编译器，它能够以多种不同的方式将此类广义einsum表达式翻译为C++和CUDA代码，并为给定的硬件选择最快的实现变体。einsum++可以直接从PyTorch调用，在这种情况下，它充当广义einsum表达式的即时（JIT）编译器。

    arXiv:2612.36277v1 Announce Type: new  Abstract: The "einsum" operator, inspired by the Einstein summation convention for tensor contractions, is widely used in machine learning software to express complicated tensor expressions in a compact way. In this paper we describe a generalization of this operator to encompass three more operations that are critical for equivariant neural networks in particular: convolution, sparse gathers and the Clebsch-Gordan product. Combining multiple operations in a single einsum expression permits backend optimizations that can greatly increase performance. We present an einsum compiler called einsum++ that translates such generalized einsum expressions to C++ and CUDA in a large number of alternative ways and selects the fastest variant for the given hardware. einsum++ can be called directly from PyTorch, in which case it functions as a JIT compiler for generalized einsum expressions.
    
[^150]: BTS-Flow：将多模态序列建模为连续潜在动力学的异构观测

    BTS-Flow:Modeling Multimodal Sequences as Heterogeneous Observations of Continuous Latent Dynamics

    [https://arxiv.org/abs/2612.36274](https://arxiv.org/abs/2612.36274)

    该论文提出BTS-Flow，一种连续时间状态估计模型，将多模态序列建模为共享连续潜在动力学的异构观测，通过模态特定观测函数和状态相关/私有分量分解，实现观测事件间的状态传播与多模态证据到来时的估计修正。

    

    多模态序列涉及两种常被混为一谈的时间结构：任务相关信息随时间的演化，以及观察这些信息时所采用的依赖模态的采样网格。我们研究了一种新的表述方式，将随时间演变的多模态证据表示为按时间顺序索引的共享潜在过程的异构观测。我们通过行为-时间语义流（BTS-Flow）来实例化这一表述，这是一种连续时间状态估计模型，它在观测事件之间传播潜在状态，并在新的多模态证据到来时修正其估计值。模态特定的观测函数将共享的潜在状态连接到不同的表示空间，同时通过将信息分解为状态相关分量和私有分量，使依赖于模态的残差信息保留在共同动力学之外。对于声学和视觉流，基于时间戳的局部导数……

    arXiv:2612.36274v1 Announce Type: new  Abstract: Multimodal sequences involve two temporal structures that are often treated as one: the evolution of task-relevant information over time and the modality-dependent grids on which that information is observed. We study a formulation in which temporally evolving multimodal evidence is represented as heterogeneous observations of a shared latent process indexed by chronological time. We instantiate this formulation with Behavioral-Time Semantic Flow (BTS-Flow), a continuous time state estimation model that propagates a latent state between observation events and revises its estimate when new multimodal evidence becomes available. Modality specific observation functions connect the shared latent state to distinct representation spaces, while a decomposition into state related and private components allows modality dependent residual information to remain outside the common dynamics. For acoustic and visual streams, timestamp based local deri
    
[^151]: 三个领域，一个方向：推理校准引导可跨领域迁移

    Three Domains, One Direction: Reasoning-Calibration Steering Transfers Across Domains

    [https://arxiv.org/abs/2612.36266](https://arxiv.org/abs/2612.36266)

    该研究发现从数学、代码和逻辑多领域汇集激活中提取的单一引导向量即可实现跨领域的推理校准迁移，在 MATH-500 上最高带来 14.2 个百分点的准确率提升。

    

    激活引导通过从内部表征中提取的方向在推理阶段修改模型行为。对于推理校准而言，从一个领域提取的向量可以迁移到其他领域，但这种迁移的几何基础、其对模型的依赖性，以及跨领域汇集提取数据的收益仍缺乏充分刻画。我们使用可引导推理校准（Steerable Reasoning Calibration, SEAL）来研究这些问题。我们将从数学、代码和逻辑领域独立提取的向量，与从汇集激活中提取的向量以及通过对归一化领域方向取平均得到的组合向量进行比较。我们使用 DeepSeek-R1-Distill-Qwen-1.5B 和 7B 模型，在 MATH-500、APPS 和 LogiQA2 上评估了全部五个向量。单个汇集向量即可支持跨三个领域的校准。相对于未引导的基线，汇集引导在 MATH-500 上分别提升准确率 14.2 和 4.8 个百分点，同时降低了平均生成……（原文摘要在此处截断）

    arXiv:2612.36266v1 Announce Type: new  Abstract: Activation steering modifies model behavior at inference time using directions extracted from internal representations. For reasoning calibration, vectors extracted from one domain can transfer to others, but the geometric basis of this transfer, its dependence on the model, and the benefits of pooling extraction data across domains remain insufficiently characterized. We study these questions using Steerable Reasoning Calibration (SEAL). We compare vectors extracted independently from mathematics, code, and logic with a vector extracted from pooled activations and a combined vector formed by averaging normalized domain directions. We evaluate all five vectors on MATH-500, APPS, and LogiQA2 using DeepSeek-R1-Distill-Qwen-1.5B and 7B. A single pooled vector supports calibration across all three domains. Relative to the unsteered baseline, pooled steering improves MATH-500 accuracy by 14.2 and 4.8 percentage points while reducing mean gene
    
[^152]: 对应关系而非相似性：关系蒸馏中真正可迁移的是什么

    Correspondence, Not Similarity: What Transfers in Relational Distillation

    [https://arxiv.org/abs/2612.36258](https://arxiv.org/abs/2612.36258)

    关系蒸馏中真正起作用的是真实的教师-学生对应关系而非相似性本身——真实对应关系在58个基准任务中改善了42-45个任务均值，并将主要尺度迁移误差降低1.2-1.3%，而随机引导的对照仅改善26/58。

    

    关系蒸馏训练学生模型复现教师模型的成对相似性。其收益通常仅通过与单独监督比较来衡量，这混淆了三个要素：关系性惩罚、特定的教师-学生对应关系，以及值得蒸馏的教师本身。我们通过固定的读取头（readout）将这三者分离：将冻结的MiniMol相似性蒸馏到有监督的CheMeleon编码器中，每个实验组均由TabPFN以完全相同的方式进行评分。条件局部风险分解仅依据经监督曲率投影后的教师失配程度来排序供体分配；当该投影能消除同分子失配时，恒等映射即为最优。三个对照实验在58个基准任务和9个ExpansionRx迁移端点上进行了五次配对重复测试。相对于经验证集选择的普通自适应方法，真实的对应关系改善了58个任务均值中的42-45个，并将主要尺度上的迁移误差降低了1.2-1.3%。环数匹配的随机引导仅改善26/58，在七个对照组中表现最差。

    arXiv:2612.36258v1 Announce Type: new  Abstract: Relational distillation trains a student to reproduce a teacher's pairwise similarities. Gains are usually measured against supervision alone, conflating three ingredients: a relational penalty, a specific teacher-student correspondence, and a teacher worth distilling. We separate them with a fixed readout: frozen MiniMol similarities distilled into a supervised CheMeleon encoder, every arm scored identically by TabPFN. A conditional local risk decomposition ranks donor assignments only by teacher mismatch projected through supervised curvature; where that projection annihilates same-molecule mismatch, identity is optimal. Three controls test this on 58 benchmark tasks and nine ExpansionRx transfer endpoints, five paired repetitions. Against validation-selected ordinary adaptation, real correspondence improves 42-45/58 task means and cuts primary-scale transfer error by 1.2-1.3%. Cycle-matched random guidance improves 26/58, last of seve
    
[^153]: 用于去偏高维因果推断的增强投影寻踪方法

    Augmented Projection Pursuit for Debiased High-Dimensional Causal Inference

    [https://arxiv.org/abs/2612.36245](https://arxiv.org/abs/2612.36245)

    提出APPDRE框架，通过联合利用密度比和结果信息来学习投影方向和基函数，避免了传统密度比估计误差向下游因果推断目标传播一阶偏差的问题，并实现了精确的经验平衡和非渐近收敛保证。

    

    高维因果推断常常因干扰参数估计误差而变得复杂，这些误差会传播到目标估计器中形成一阶偏差。密度比估计是许多基于加权的因果推断和半参数化方法的核心，但通常只是独立地进行优化，而没有考虑其估计误差如何影响下游的推断目标。我们提出了增强投影寻踪密度比估计（APPDRE），这是一个专门为因果推断量身定制的结果增强型密度比学习框架。APPDRE采用加性投影寻踪表示，联合利用密度比和结果信息来选择与下游因果估计相关的投影方向和基函数。其正交贪婪学习策略结合全局密度比重拟合，在所学习的基函数空间上实现了精确的经验平衡。我们为密度比估计建立了非渐近收敛保证……

    arXiv:2612.36245v1 Announce Type: cross  Abstract: High-dimensional causal inference is often complicated by nuisance estimation errors that propagate into first-order bias in the target estimator. Density ratio estimation is central to many weighting-based causal and semiparametric procedures, but is typically optimized on its own, without accounting for how its estimation error affects the downstream inferential target.   We propose Augmented Projection Pursuit Density Ratio Estimation (APPDRE), an outcome-augmented density-ratio learning framework tailored to causal inference. APPDRE adopts an additive projection-pursuit representation and jointly uses density-ratio and outcome information to select projection directions and basis functions relevant to downstream causal estimation. Its orthogonal greedy learning strategy with global density-ratio refitting yields exact empirical balancing over the learned basis space.   We establish non-asymptotic convergence guarantees for density 
    
[^154]: 拟合温度衡量的是什么？

    What Does a Fitted Temperature Measure?

    [https://arxiv.org/abs/2612.36237](https://arxiv.org/abs/2612.36237)

    本文证明拟合温度并非噪声水平，而是噪声平滑与向先验收缩的乘积，并刻画了在尺度匹配时 logit 误差方差可从数据估计、在尺度不匹配时其识别集仅有闭式上界的条件。

    

    arXiv:2612.36237v1 公告类型：新论文 摘要：温度缩放用一个标量 $T$ 来校准分类器，该标量通过在验证集上最小化负对数似然来确定。在 logit 空间中的加性高斯噪声模型下，$T$ 通常被解读为噪声水平。我们证明这种解读并不成立，并刻画了拟合温度 $T_{\mathrm{eff}}$（即 Platt 缩放斜率的倒数）究竟衡量的是什么。第一，当真实 logit 具有有限方差时，$T_{\mathrm{eff}}$ 衡量的是噪声的平滑作用与向先验收缩作用的乘积。第二，如果分类器的 logit 与真实 logit 具有相同的尺度，那么可观测的 logit 方差可以将这两个因素分离，从而可以在不知道真实 logit 的情况下估计 logit 误差方差。第三，一旦允许存在尺度不匹配，logit 误差方差便无法被点识别。在高斯性与 probit 近似条件下，我们以闭式形式给出了识别集，它仅隐含一个上界……

    arXiv:2612.36237v1 Announce Type: new  Abstract: Temperature scaling calibrates a classifier with a single scalar $T$ that minimizes the negative log-likelihood on a validation set. Under an additive Gaussian noise model in logit space, $T$ is often read as the noise level. We show that this interpretation fails, and we characterize what the fitted temperature $T_{\mathrm{eff}}$, the reciprocal of the Platt scaling slope, measures. First, when the true logit has a finite variance, $T_{\mathrm{eff}}$ measures the product of smoothing by the noise and shrinkage toward the prior. Second, if the classifier logit has the same scale as the true logit, the observable logit variance separates the two factors, and the logit-error variance can be estimated without knowing the true logit. Third, once a scale mismatch is allowed, the logit-error variance is not point identified. Under Gaussianity and the probit approximation, the identified set, given in closed form, implies only an upper bound $\
    
[^155]: 权重空间编程作为知识编辑：智能体策略的探索性研究

    Weight-Space Programming as Knowledge Editing: An Exploratory Study of Agent Strategies

    [https://arxiv.org/abs/2612.36214](https://arxiv.org/abs/2612.36214)

    该研究探索了语言模型智能体在无梯度权重空间知识编辑中的策略，发现智能体主要依赖参数知识中已有的编辑方法而非基于实际读取的权重构建新方法，并将其中最新颖的构造整合为一种在保持ROME效能的同时减少附带变化的通用编辑方法。

    

    Takehi 等人（2026）已经证明，前沿语言模型能够在不使用基于梯度训练的情况下读取和编辑小型网络的权重。我们探究智能体在将这种能力应用于知识编辑（一项具有成熟评估方法和既定方法的任务）时会采用哪些策略。我们首先检验通用的权重读取能力是否仅出现在更新的模型中。随后，我们让智能体在一个无梯度的沙盒环境中进行编辑，目标是改变 Pythia-14M 的下一个词预测，并进一步将反事实事实插入 GPT-2 XL。尽管声称具备读取权重的能力，智能体在很大程度上仍依赖从其参数知识中检索到的编辑方法，而不是根据它们在模型中测量和读取的内容推导出新的构造。我们将智能体最新颖的构造整合为一种通用编辑方法，该方法在保持 ROME 效能的同时减少了附带变化，而它们更为特殊的机制则能够迁移。

    arXiv:2612.36214v1 Announce Type: new  Abstract: Takehi et al. (2026) have shown that frontier language models can read and edit the weights of small networks without gradient-based training. We ask which strategies agents use when they apply this ability to knowledge editing, a task with well established evaluation and established methods. We first examine whether general weight reading abilities only emerge with newer models. We then let agents edit in a gradient-free sandbox with the goal to change next-token predictions in Pythia-14M and furthermore insert counterfactual facts into GPT-2 XL. Despite their claimed ability to read weights, agents largely fall back on editing methods retrieved from their parametric knowledge rather than deriving new constructions from what they measure and read in the model. We consolidate the agents' most novel constructions into a general editing method, which reduces collateral change at ROME's efficacy, while their more unusual mechanisms transfer
    
[^156]: DepthGate：面向大语言模型指令-数据分离的深度感知门控引导

    DepthGate: Depth-Aware Gated Steering for Instruction-Data Separation in LLMs

    [https://arxiv.org/abs/2612.36208](https://arxiv.org/abs/2612.36208)

    DepthGate 提出一种深度感知框架，通过在模型逐层计算中引入角色感知门控机制，将指令-数据分离从输入格式层面扩展到隐藏状态计算层面，从而在模型内部抵御提示注入攻击。

    

    大语言模型通常在同一上下文中处理指定任务的可信指令和提供任务相关内容的不可信数据。当嵌入在不可信数据中的对抗性指令覆盖了可信任务时，就会产生提示注入攻击。指令-数据分离使这种角色边界变得明确，但现有方法是通过系统级控制或输入级角色编码来实施分离，而在模型逐层（深度方向）计算过程中对该边界的处理在很大程度上尚未被明确规定。我们提出了 DepthGate，这是一个深度感知框架，它将指令-数据分离从输入格式化层面扩展到隐藏状态计算层面，将可信的角色边界带入逐层模型计算之中。DepthGate 通过三种互补机制实现这一目标：角色条件引导机制引入连续的角色感知门控来控制数据表示的重定向，同时保持指令表示不变……（原文摘要在此处截断）

    arXiv:2612.36208v1 Announce Type: cross  Abstract: Large language models often process trusted instructions that specify the task and untrusted data that supply task-relevant content within the same context. Prompt injection arises when adversarial instructions embedded in untrusted data override the trusted task. Instruction-data separation makes this role boundary explicit, but existing approaches enforce it through system-level controls or input-level role encoding, leaving its treatment during depth-wise model computation largely unspecified. We introduce DepthGate, a depth-aware framework that extends instruction-data separation from input formatting to hidden-state computation, carrying the trusted role boundary into depth-wise model computation. DepthGate achieves this through three complementary mechanisms. Role-Conditioned Steering introduces continuous role-aware gates to control the redirection of data representations, while keeping instruction representations unchanged and 
    
[^157]: PlanSpan：为视觉-语言-动作模型学习自适应执行时域

    PlanSpan: Learning Adaptive Execution Horizons for Vision-Language-Action Models

    [https://arxiv.org/abs/2612.36206](https://arxiv.org/abs/2612.36206)

    提出PlanSpan，一种基于强化学习、在半马尔可夫决策过程框架下训练的时域策略，使冻结的VLA模型能够自适应地选择执行的动作数量，从而在及时纠错与协调运动之间取得平衡。

    

    视觉-语言-动作（VLA）模型已在机器人操作任务中展现出强大的性能，然而在何种条件下特定的执行时域能最大化任务成功率仍是一个开放的研究问题。执行时域决定了机器人在引入新观测之前执行多少个动作，这在短时域下的及时纠错与长时域下的协调运动（推理频率更低）之间形成了权衡。目前最先进的自适应VLA执行时域方法通常使用从演示数据中提取的视觉或运动线索启发式方法来预测时域，或在执行过程中触发重规划。我们提出了PlanSpan，这是一种通过强化学习训练的时域策略，用于从冻结的VLA所提出的每条动作序列中选择执行多少个动作。我们将时域选择问题建模为半马尔可夫决策过程，其中每个决策跨越所选动作前缀的整个执行过程。

    arXiv:2612.36206v1 Announce Type: cross  Abstract: Vision-language-action (VLA) models have demonstrated strong performance in robotic manipulation, yet the conditions under which a given execution horizon maximises task success are an open research question. The execution horizon sets how many actions the robot takes before incorporating a new observation, resulting in a trade-off between timely corrections at short horizons and coordinated motion with less frequent inference at long horizons. State-of-the-art methods for adapting VLA execution horizons often use visual or motion cue heuristics derived from demonstrations to predict a horizon or trigger replanning during execution. We introduce PlanSpan, a horizon policy trained with reinforcement learning to select how many actions to execute from each sequence proposed by a frozen VLA. We formulate horizon selection as a Semi-Markov decision process in which each decision spans the execution of a selected action prefix. We train a l
    
[^158]: 循环与潜在变量存在情形下基于局部约束的因果发现

    Local Constraint-Based Causal Discovery in the Presence of Cycles and Latent Variables

    [https://arxiv.org/abs/2612.36205](https://arxiv.org/abs/2612.36205)

    本文提出了一种在同时存在循环和潜在变量的情况下仍然可靠且完备的局部约束式因果发现算法，能够恢复与全局因果发现一致的目标变量周边因果结构。

    

    局部因果发现具有重要的实际意义，因为许多实际需求只需要识别围绕单个目标变量的因果结构，而无需恢复整个全局结构。然而，现有的局部方法通常假设因果图是无环的或不存在潜在变量。我们研究了循环和潜在变量同时存在时的局部因果发现问题。我们首先刻画了一个足以完成目标特定结构学习的局部区域，并建立了局部学习到的因果信息与全局发现所获得的信息之间的一致性关系。基于这些结果，我们提出了一种局部的基于约束的算法，并证明在标准假设下，该算法是可靠且完备的，能够恢复与全局因果发现相同的目标变量周围可识别结构。在随机结构和真实世界结构上的大量实验证明了我们方法的有效性和高效性。

    arXiv:2612.36205v1 Announce Type: new  Abstract: Local causal discovery is of practical importance because many practical needs call only for identifying the causal structure surrounding a single target variable, making recovery of the entire global structure unnecessary. However, existing local methods typically assume acyclicity or the absence of latent variables. We study local causal discovery when cycles and latent variables are both present. We first characterize a local region sufficient for target-specific structure learning and establish which locally learned causal information is consistent with that obtained from global discovery. Building on these results, we propose a local constraint-based algorithm and prove that, under standard assumptions, it is sound and complete, recovering the same identifiable structure around the target as global causal discovery. Extensive experiments on random and real-world structures demonstrate the effectiveness and efficiency of our method.
    
[^159]: DeFusion：从优化的x86二进制文件中反编译大型神经网络

    DeFusion: Decompiling Large Neural Networks from Optimized x86 Binaries

    [https://arxiv.org/abs/2612.36199](https://arxiv.org/abs/2612.36199)

    DeFusion是首个能够从优化的x86二进制文件中反编译出Transformer和大型语言模型等大规模神经网络的框架，它通过结合LLM的语义推理能力与精确的静态和动态程序分析，克服了现代AI编译器带来的复杂算子融合挑战。

    

    部署的神经网络通常仅以优化过的、去符号的二进制文件形式分发。编译过程会掩盖高层模型信息，包括算子类型、计算图拓扑结构、张量形状、算子属性和模型参数。恢复这些信息对于对已部署的神经网络进行白盒安全分析至关重要。然而，现有的神经网络二进制反编译方法主要针对传统卷积神经网络（CNN），无法处理诸如Transformer和大型语言模型（LLM）等大规模神经网络。主要挑战来自现代AI编译器引入的复杂算子融合。在这项工作中，我们提出了DeFusion，这是首个能够从优化的x86二进制文件中反编译LLM的框架。DeFusion将LLM的语义推理能力与精确的静态和动态程序分析相结合，以恢复原始算子。

    arXiv:2612.36199v1 Announce Type: cross  Abstract: Deployed neural networks are often distributed solely as optimized, stripped binaries. Compilation obscures high-level model information, including operator types, computation graph topology, tensor shapes, operator attributes, and model parameters. Recovering this information is essential for white-box security analysis of deployed neural networks. However, existing neural-network binary decompilation methods primarily target conventional convolutional neural networks (CNNs) and cannot handle large-scale neural networks such as Transformers and large language models (LLMs). The primary challenges arise from complex operator fusion introduced by modern AI compilers.   In this work, we present DeFusion, the first decompilation framework capable of decompiling LLMs from optimized x86 binaries. DeFusion combines the semantic reasoning capabilities of LLMs with precise static and dynamic program analysis to recover primitive operators with
    
[^160]: LITHE：面向扩散模型个性化的格索引孪生哈达玛编码

    LITHE: Lattice-Indexed Twin Hadamard Encoding for Diffusion Personalization

    [https://arxiv.org/abs/2612.36193](https://arxiv.org/abs/2612.36193)

    LITHE 将 LoRA 适配器编码为基于确定性哈达玛码本的整数索引流，使磁盘占用缩小至多 190 倍、可在 80 GB 显存内常驻上万个适配器槽位，并支持批次内每张图像使用不同适配器，推理性能与优化基线相当甚至更快。

    

    扩散模型个性化服务需要维护日益增长的 LoRA 适配器目录，但 GPU 显存限制了可常驻的适配器数量（在 A100 80GB GPU 上运行 FLUX.1-dev 时约为 150 个 rank-16 适配器）。我们提出 LITHE，一种与 LoRA 兼容的部署表示方法，它将每个适配器存储为基于确定性哈达玛码本的整数索引流。借助位打包技术，可在不到 80 GB 的空间内保留 10,000 个适配器槽位，每个适配器的热解码仅需 4.56 毫秒。同一份磁盘索引可支持两种服务模式：在索引常驻模式下，一个批次中的每张图像可使用不同的适配器；解码编译模式在 1024² 分辨率下与优化后的 LoRA+compile 基线性能差距在 1% 以内，在较低分辨率下则快 1.07–1.42 倍。在磁盘上，每个 rank-16 适配器平均仅占 3.23 MB，而密集 bf16 格式的 LoRA 文件在 r=16 和 r=64 时分别是其 47 倍和 190 倍。

    arXiv:2612.36193v1 Announce Type: new  Abstract: Diffusion personalization services maintain growing catalogues of LoRA adapters, but GPU memory limits how many can stay resident (about 150 rank-16 adapters on an A100 80 GB GPU running FLUX.1-dev). We introduce LITHE, a LoRA-compatible deployment representation that stores each adapter as an integer-index stream over a deterministic Hadamard codebook. Bit packing lets us keep 10,000 adapter slots in under 80 GB. A warm decode takes 4.56 ms per adapter. The same on-disk indices support two serving modes. In index-resident mode, each image in a batch can use a different adapter. The decoded compiled mode runs within 1% of an optimized LoRA+compile baseline at $1024^2$ and 1.07-1.42x faster at lower resolutions. On disk, each rank-16 adapter averages 3.23 MB. Dense bf16 LoRA files are 47x and 190x as large at r=16 and r=64, respectively.
    
[^161]: 超越语义相关性：面向工业产品匹配的约束感知重排序

    Beyond Semantic Relevance: Constraint-Aware Reranking for Industrial Product Matching

    [https://arxiv.org/abs/2612.36186](https://arxiv.org/abs/2612.36186)

    该论文提出一种将 MacBERT 语义排序器与基于 Google 通用表达式语言的规则引擎相结合的约束感知重排序方法，通过对属性冲突进行概率加权并引入考虑共享不确定性的决策边际，在工业产品匹配中有效减少规格冲突并保留符合条件的报价。

    

    工业采购往往取决于型号代码中的单个字符。语义排序器可能会忽略这个字符，而提取错误则可能导致规则拒绝合适的产品。我们研究如何在企业对企业（B2B）产品搜索中减少规格冲突的同时保留符合条件的报价。我们部署的系统将 MacBERT 排序器与基于 Google 通用表达式语言构建的规则引擎相结合。在基于奖励的 MacBERT 微调中，13,351 个组中仅有 129 个组在不同采样的排序中产生了不同的奖励。我们研究了类型化属性比较所提供的互补证据。我们根据估计的确认概率对每个冲突进行加权，并推导出一个考虑候选者之间共享不确定性的决策边际。在一项配对回放实验中，两种提取配置在 35 个不同的规则决策反转中仅在 8 个上达成一致。在 1,180 个具有唯一语义领先者的列表中，一个假设的……

    arXiv:2612.36186v1 Announce Type: new  Abstract: Industrial procurement often hinges on a single character in a model code. A semantic ranker may overlook that character, while an extraction error can lead a rule to reject a suitable product. We study how to reduce specification conflicts while retaining eligible offers in business-to-business product search. Our deployed system pairs a MacBERT ranker with a rule engine built on Google's Common Expression Language. In the reward-based refinement of MacBERT, only 129 of 13,351 groups yielded different rewards across sampled orderings. We examine the complementary evidence supplied by typed attribute comparisons. We weight each conflict by its estimated probability of confirmation and derive a decision margin that accounts for shared uncertainty across candidates. In a paired replay, two extraction configurations agreed on only eight of 35 distinct reversals in rule decisions. Among 1,180 lists with a unique semantic leader, a hypothetic
    
[^162]: 从规则到概念再回归：学习关系抽象以实现多跳推理

    From Rules to Concepts and Back: Learning Relational Abstractions for Multi-Hop Reasoning

    [https://arxiv.org/abs/2612.36184](https://arxiv.org/abs/2612.36184)

    提出CBM-Cortex概念瓶颈模型，无需概念监督即可从归纳规则中自动学习关系抽象概念，利用这些概念在可证明保持推理结果的前提下压缩规则系统并提出新规则，在CLUTRR多跳推理任务上实现更强的泛化能力。

    

    多跳推理器在处理未见过的关系组合时常常失败，即使所学规则之间共享相同的模式。我们提出了CBM-Cortex，一个概念瓶颈模型（CBM），它从归纳出的规则中学习概念，并利用这些概念重塑规则系统本身。一个冻结的语言模型负责提取事实，一个符号学习器从短链监督中归纳递归规则。在多条规则中反复扮演相同角色的关系会自然产生共享概念，而无需直接的概念监督。我们证明了：通过这些概念对完整的规则族进行因子分解，可以在最小不动点处保留所有原始关系分数。对于不完整的规则族，学习器使用相同的概念提出新规则，并在递归闭包下检验其推论。在没有金标准图谱或手写逆规则的情况下，CBM-Cortex从1,815个CLUTRR故事中发现了四个亲缘关系概念，并将167条规则压缩为154条。在十跳问题上，它取得了4（原文摘要在此处被截断）

    arXiv:2612.36184v1 Announce Type: cross  Abstract: Multi-hop reasoners often fail on unseen relation combinations, even when learned rules share a pattern. We introduce CBM-Cortex, a concept bottleneck model (CBM) that learns concepts from induced rules and uses them to reshape the rule system itself. A frozen language model extracts facts and a symbolic learner induces recursive rules from short-chain supervision. Relations that repeatedly play the same role across rules give rise to shared concepts without direct concept supervision. We prove that factoring complete rule families through these concepts preserves all original relation scores at the least fixed point. For incomplete families, the learner uses the same concepts to propose new rules and tests their consequences under recursive closure. From 1,815 CLUTRR stories without gold graphs or hand-written inverse rules, CBM-Cortex discovers four kinship concepts and compresses 167 rules to 154. On ten-hop questions, it achieves 4
    
[^163]: 基于进化机器学习的瞬态流动全局流场重构

    Evolutional machine learning-based global field reconstruction of transient flows

    [https://arxiv.org/abs/2612.36178](https://arxiv.org/abs/2612.36178)

    该论文提出了一种进化机器学习方法，通过根据传感器测得的瞬态流动动力学特性动态更新模型内部的基函数或权重分布，成功实现了涡-阵风-翼型相互作用等剧烈非定常流动的全局流场重构。

    

    利用机器学习从传感器读数重构全局流场，在训练数据范围内通常具有较高的准确性。然而，当模型表征无法适用于需要物理外推的数据区间时，其性能会显著下降。对于具有时变基准态的非定常流动而言，这一问题尤为突出。本研究提出了一种基于进化机器学习的传感器流场重构方法，该方法根据传感器读数所测得的瞬态流动动力学特性，动态更新模型内部的基函数或权重分布。我们考虑了二维和三维的极端涡-阵风-翼型相互作用情形，其在短时间内表现出陡峭且剧烈的气动响应激励，因而必须采用这种进化式重构方法。通过相应地演化当前模型，可以重构出涡阵风遇到后复杂的瞬态流场模式。

    arXiv:2612.36178v1 Announce Type: cross  Abstract: Reconstructing global flow fields from sensor readings with machine learning is generally accurate within the training data. However, their performance degrades toward data regimes in which the model representations are not adopted for physically extrapolatory scenarios. This becomes a particular issue for unsteady flows with a time-varying base state. This study proposes an evolutional machine-learning-based flow field reconstruction from sensors, which updates the basis or weight distribution inside the model based on transient flow dynamics measured by sensor readings. We consider extreme vortex-gust-aerofoil interactions in two and three dimensions which exhibit sharp and drastic excitation of aerodynamic responses within a short time duration, necessitating the current evolving reconstruction approach. Complex, transient flow patterns after the vortex gust encounter can be reconstructed by accordingly evolving the current model ev
    
[^164]: 置信度有其组成部分：大语言模型语言化置信度背后的电路组件

    Confidence Has Parts: The Circuit Components Behind Verbalised Confidence in LLMs

    [https://arxiv.org/abs/2612.36174](https://arxiv.org/abs/2612.36174)

    该研究在电路组件的细粒度层面揭示了LLM语言化置信度的形成机制，识别出上下文处理、置信度方向计算和置信度转换三类专门化组件，并据此提出了能够可控干预模型置信度的目标组件干预方法。

    

    大语言模型（LLM）可以在回答中表达不确定性，但这些语言化置信度（VCs）往往过于自信。目前尚不清楚LLM是如何计算置信度分数的。近期研究通过缓存检索机制解释了语言化置信度的机制，即在答案生成后，残差流中出现一个置信度方向，随后在置信度token处被读取出来。我们在电路组件这一细粒度层面对该解释进行了深化。通过在两个模型和两个数据集上的实验，我们识别出三类专门化组件：（1）上下文处理组件，负责处理问题和答案；（2）置信度方向组件，负责计算一个高层次的置信度方向；（3）置信度转换组件（几乎全部是MLP模块），负责逐步将该方向转化为置信度token。我们还进一步明确了置信度在何时何地被缓存和检索。在此基础上，我们提出了目标组件干预方法，可以可控地改变……

    arXiv:2612.36174v1 Announce Type: cross  Abstract: LLMs can express uncertainty in their responses, but these verbalised confidences (VCs) tend to be overconfident. It remains unclear how LLMs compute confidence scores. Recent work interprets the mechanism of VC through cached retrieval, i.e., a confidence direction appears in the residual stream after the answer and is later read out at the confidence token. We refine this account at the fine-grained level of circuit components. Across two models and two datasets, we identify three specialised components: (1) context-processing components that process the question and answer, (2) confidence-direction components that compute a high-level confidence direction, and (3) confidence-converter components (almost all MLP blocks) that progressively translate that direction into confidence tokens. We also refine when and where confidence is cached and retrieved. Building on this, we introduce Targeted Component Steering, which controllably chan
    
[^165]: 自然系统中的归纳偏置

    Inductive Biases in Natural Systems

    [https://arxiv.org/abs/2612.36167](https://arxiv.org/abs/2612.36167)

    本文考察了自然智能中四种生物学归纳偏置（模块化组织、感觉通路压缩编码、局部与长程连接、发育轨迹），主张人工智能应借鉴进化凝练的归纳偏置，而非对进化已解决的问题从零开始学习。

    

    当代人工智能通过规模化和经验性试错取得了显著进展，然而这一范式使得模型不得不为那些进化早已解决的问题从零开始学习计算方案。自然智能则走了一条不同的道路，它将进化适应凝练为基因编码的归纳偏置，这些偏置塑造了神经架构并引导依赖经验的学习。在此，我考察了四种生物形式的归纳偏置及其对人工系统的启示：（1）模块化组织，将计算划分为专门的子系统；（2）感觉通路，压缩并编码与行为相关的信号；（3）局部与长程连接，组织空间地图并将信息路由至下游的特定任务系统；（4）发育轨迹，逐步安排输入与学习目标的先后顺序。虽然规模仍然是当代人工智能的核心，但……

    arXiv:2612.36167v1 Announce Type: new  Abstract: Contemporary AI has achieved remarkable progress through scale and empirical trial and error, yet this paradigm leaves models to learn computational solutions from scratch for problems that evolution has already solved. Natural intelligence takes a different path, distilling evolutionary adaptations into genetically encoded inductive biases that shape neural architecture and guide experience-dependent learning. Here, I examine four biological forms of inductive bias and their implications for artificial systems: (1) modular organization that partitions computation into specialized subsystems; (2) sensory pathways that compress and encode behaviorally relevant signals; (3) local and long-range connectivity that organizes spatial maps and routes information to downstream task-specific systems; and (4) developmental trajectories that progressively sequence inputs and learning objectives. While scale remains central to contemporary AI, dimin
    
[^166]: 子序列计数匹配并不能决定网络是否学习

    Matching Subsequence Counts Does Not Determine Whether a Network Learns

    [https://arxiv.org/abs/2612.36159](https://arxiv.org/abs/2612.36159)

    该论文证明：即使两次训练在源标签的所有固定长度子序列计数上完全匹配，其最终极限预测风险仍可能不同，表明子序列计数匹配不足以决定网络的长期学习结果。

    

    当模型在多个数据源上训练时，在某个检查点处预测风险（期望平方误差）较低的训练顺序，之后可能会失去领先优势。当两次训练切换到相同的数据混合并永远继续下去时，它们早期训练顺序的多少信息决定了最终的极限风险？我们统计源标签的所有不超过固定长度的子序列（无论是否相邻）。我们证明，对于任何这样的长度，计数可以完全一致，而极限风险却可以不同。两个高斯数据源和一个隐藏单元就足以构造出这样的例子，且该结果可推广到任意固定宽度的网络。在总体梯度流下，两次训练都遵循周期性顺序，并从相同的任意小权重出发。小权重以指数方式增长或收缩，其速率取决于训练顺序。两个顺序的速率之差至多为一个常数乘以每次访问某数据源所用时间的幂。该幂指数是匹配长度向上取整到最近的偶整数，而我们的例子恰好达到了这一指数。（原文在此处截断）

    arXiv:2612.36159v1 Announce Type: new  Abstract: When a model trains on several data sources, an order with lower prediction risk (expected squared error) at a checkpoint can lose its lead later. Once two runs switch to the same data mixture and continue forever, how much of their earlier order determines the limiting risk? We count all subsequences of source labels up to a fixed length, adjacent or not. We prove that for any such length the counts can agree while the limiting risks differ. Two Gaussian sources and one hidden unit suffice, and the result extends to any fixed width. Both runs follow periodic orders under population gradient flow, starting from the same arbitrarily small weights. Small weights grow or shrink exponentially, at a rate that depends on the order. The rates of the two orders differ by at most a constant times a power of the time per visit to a source. The exponent is the matched length rounded up to an even integer, and our examples attain it. We set weight d
    
[^167]: 学习概念的逻辑构建：自主、完全可约且可干预的层次结构

    Learning the Logical Construction of Concepts: Autonomous, Completely Reducible and Intervenable Hierarchies

    [https://arxiv.org/abs/2612.36155](https://arxiv.org/abs/2612.36155)

    该论文提出完全可约概念瓶颈模型（CR-CBM），在单一最小描述长度目标下自主学习应构建哪些中间概念及其层次组织方式，并将概念读出展开为可执行程序，从而实现无需重新训练的严格局部干预和自主的层级构建。

    

    概念瓶颈模型（CBM）将中间概念值显式化，但仅预测哪些概念成立并不能解释这些概念是如何被构建和组织的。我们提出了完全可约概念瓶颈模型（CR-CBM），这是一种在单一最小描述长度（MDL）目标下学习应构建哪些中间概念以及如何组织它们的架构。在每个深度层级上，它都将个体化与谓述分离，从而使一个概念能够定义另一个概念所描述的个体。每个概念和任务读出都展开为在冻结测量基 L₀ 上的可执行程序，具有忠实于截断的执行以及严格的局部化、无需重新训练的干预能力。在一个几何基准测试中，参考规则是从端点定义线段。在没有层级分配的情况下，CR-CBM 从测量点构建线段并用它们来定义端点。当链接监督被隐去时，自主的层级插入……

    arXiv:2612.36155v1 Announce Type: new  Abstract: Concept bottleneck models (CBMs) make intermediate concept values explicit, but predicting which concepts hold does not explain how they are constructed or organised. We introduce the Completely Reducible Concept Bottleneck Model (CR-CBM), an architecture that learns which intermediate concepts to construct and how to organise them under a single minimum description length (MDL) objective. At every depth, it separates individuation from predication, so one concept can define the individuals that another describes. Every concept and task readout unfolds into an executable program over a frozen measurement base $L_0$, with cut-faithful execution and strictly local, retraining-free interventions. In a geometric benchmark, the reference rules define segments from endpoints. Without level assignments, CR-CBM constructs segments from measured points and uses them to define endpoints. When link supervision is withheld, autonomous level insertio
    
[^168]: LEAH：联合训练大语言模型智能体执行行动并修正其运行框架

    LEAH: Jointly Training LLM Agents to Act and Revise Their Harness

    [https://arxiv.org/abs/2612.36154](https://arxiv.org/abs/2612.36154)

    提出LEAH方法，利用层次化强化学习联合训练大语言模型智能体在任务执行中自主决定何时及如何修正自身运行框架并执行环境行动，克服了现有方法将模型与框架优化相互割裂、框架指导一成不变的局限。

    

    大语言模型（LLM）智能体依赖于一种“运行框架”来组织其上下文，并调节其与工具和环境的交互。一个有用的运行框架必须契合模型已有的能力，并适应任务在每一步的需求。现有的大多数方法在这两方面都有不足：它们在固定一方的情况下只优化模型或运行框架，且由此产生的运行框架在整个任务过程中采用一成不变的指导。我们提出了LEAH，它联合训练智能体来决定在执行过程中何时以及如何修正其运行框架，并在修正后的运行框架下采取环境行动。一次运行框架修正可以影响多个后续行动，使其价值取决于它所引发的执行行为。为了考虑这种依赖关系，LEAH使用层次化强化学习，通过分离的优势估计来为修正对下游执行的贡献赋予信用，并相对于（原文在此处截断）评估环境行动。

    arXiv:2612.36154v1 Announce Type: cross  Abstract: Large language model (LLM) agents rely on a harness that structures their context and mediates their interactions with tools and the environment. A useful harness must fit what the model can already do and adapt to what the task requires at each step. Most existing approaches fall short on both counts: they optimize either the model or the harness while holding the other fixed, and the resulting harness applies the same guidance throughout a task. We propose LEAH, which jointly trains an agent to decide when and how to revise its harness during execution and to take environment actions under the resulting harness. A harness revision can shape multiple subsequent actions, making its value depend on the execution behavior it induces. To account for this dependence, LEAH uses hierarchical reinforcement learning with separate advantage estimates that credit revisions for downstream execution and evaluate environment actions relative to the
    
[^169]: 视觉-语言-动作模型是固有的验证器：通过基于似然的视觉提示实现测试时扩展

    Vision-Language-Action Models are Inherent Verifiers: Test-Time-Scaling via Likelihood-Based Visual Prompting

    [https://arxiv.org/abs/2612.36153](https://arxiv.org/abs/2612.36153)

    本文提出基于似然的视觉提示（LVP）这一无需训练、无需外部验证器的测试时扩展框架，通过将候选动作投影为图像上的结构化视觉提示并让VLA模型以视觉问答方式自行评估动作质量，首次揭示通用型VLA模型可作为自身的固有验证器。

    

    测试时扩展近来已成为一种强大的范式，可以在无需昂贵微调的情况下改进视觉-语言-动作（VLA）模型。然而，现有的测试时扩展方法通常依赖于训练外部验证器，或者严格局限于自回归动作解码器。为了解决这些局限性，我们提出了基于似然的视觉提示，这是一个无需训练、无需验证器的测试时扩展框架，并揭示了通用型VLA策略可以作为其自身的固有验证器。LVP首先通过透视感知动作投影将动作候选直接投影到2D图像空间，将未来轨迹和夹爪姿态作为结构化视觉提示叠加在图像上。然后，我们将动作验证重新构建为一个评估性的视觉问答任务，通过多项选择题的方式提示VLA模型对视觉提示的动作进行质量评估（例如，从“差”到...对动作进行评分）...

    arXiv:2612.36153v1 Announce Type: cross  Abstract: Test-time scaling (TTS) has recently emerged as a powerful paradigm for improving Vision-Language-Action (VLA) models without requiring expensive fine-tuning. However, existing TTS approaches typically rely on training external verifiers or are strictly limited to autoregressive action decoders. To address these limitations, we introduce Likelihood-Based Visual Prompting (LVP), a training-free, verifier-free test-time scaling framework and reveal that generalist VLA policies can serve as their own inherent verifiers. LVP first projects action candidates directly into the 2D image space via perspective-aware action projection, overlaying future trajectory and gripper poses as structured visual prompts. We then reframe action verification as an evaluative Visual Question Answering (VQA) task. By prompting the VLA to evaluate the quality of the visually prompted action via a multiple-choice question (e.g., grading the action from "Poor" t
    
[^170]: 面向生成式推荐的尺度感知标识符

    Scale-aware Identifiers for Generative Recommendation

    [https://arxiv.org/abs/2612.36146](https://arxiv.org/abs/2612.36146)

    提出尺度感知残差量化（SRQ），通过在残差更新中引入投影幅度得到正交且最小范数的残差，并结合分位数幅度标记构建SIGER标识符，从而提升生成式推荐的性能。

    

    生成式推荐通过自回归地生成物品的语义标识符（SID）来预测下一个物品，因此SID的构建对推荐性能至关重要。现有的层次化SID方法通常采用残差量化（RQ），即每一层选择一个码字并直接将其从残差中减去。这种更新方式忽略了沿所选码字方向的投影幅度，可能产生非正交、非最小范数的残差，导致各层级之间的冗余分解。为此，我们提出了尺度感知残差量化（SRQ），它计算投影幅度，并按相应的尺度减去所选码字，从而得到正交且具有最小范数的残差。为了将连续的幅度值用于自回归生成，我们将其离散化为基于分位数的幅度标记。这些幅度标记与码字标记共同构成了面向生成式推荐的尺度感知标识符（SIGER）。

    arXiv:2612.36146v1 Announce Type: cross  Abstract: Generative recommendation predicts the next item by autoregressively generating its semantic identifier (SID), making SID construction critical to recommendation performance. Existing hierarchical SID methods commonly use residual quantization (RQ), where each level selects a codeword and directly subtracts it from the residual. This update ignores the projection magnitude along the selected codeword and can produce non-orthogonal, non-minimum-norm residuals, leading to redundant decomposition across levels. Therefore, we propose Scale-aware Residual Quantization (SRQ), which computes projection magnitudes and subtracts the selected codeword with its corresponding scale, yielding an orthogonal, minimum-norm residual. To use the continuous magnitudes for autoregressive generation, we discretize them into quantile-based magnitude tokens. Together with codeword tokens, they form Scale-aware Identifiers for Generative Recommendation (SIGER
    
[^171]: 基于成对比较的贝叶斯主动排序：LLM排行榜的统一框架

    Bayesian Active Ranking from Pairwise Comparisons: A Unified Framework for LLM Leaderboards

    [https://arxiv.org/abs/2612.36136](https://arxiv.org/abs/2612.36136)

    本文提出了一个贝叶斯主动排序框架，通过模型质量的联合后验分布来报告LLM排名、量化不确定性并优化比较预算，利用最小化后验期望Kemeny距离和Softmax成对风险采样策略，为Chatbot Arena等LLM排行榜提供了统一的统计方法论。

    

    Chatbot Arena是一个通过人类对成对回复的评判来对大型语言模型（LLM）进行排名的实时平台。由于人类评判成本高昂且带有噪声，该平台必须高效利用这些评判，并随着投票的到来不断重新评估其排行榜的可靠性。我们的贝叶斯框架使用模型质量的联合后验分布来报告排名、量化不确定性并规划比较预算。在每一步，我们报告使后验期望Kemeny距离最小化的排名。我们将排名可信度定义为报告满足指定准确性目标的后验概率。我们提出了Softmax成对风险（SPR），这是一种一致的采样策略，优先选择对当前排名风险贡献更大的配对。后验预测模拟可预测达到可信度目标所需的额外比较次数。在精确推断下，我们给出了报告排名的后验预测概率的下界。

    arXiv:2612.36136v1 Announce Type: cross  Abstract: Chatbot Arena is a live platform that ranks large language models (LLMs) using human judgments of paired responses. Human judgments are costly and noisy, so the platform must use them efficiently and reassess the reliability of its leaderboard as votes arrive. Our Bayesian framework uses a joint posterior over model qualities to report rankings, quantify uncertainty, and plan comparison budgets. At each step, we report the ranking that minimizes the posterior expected Kemeny distance. We define ranking credibility as the posterior probability that the report meets a specified accuracy target. We propose Softmax Pairwise Risk (SPR), a consistent sampling policy that favors pairs contributing more to the current ranking risk. Posterior predictive simulation forecasts the additional comparisons needed to reach a credibility target. Under exact inference, we give a lower bound on the posterior predictive probability of reporting a ranking 
    
[^172]: NILES：一种面向生成式物理设计中基础模型的电路语言

    NILES: A Circuit Language for Foundation Models in Generative Physical Design

    [https://arxiv.org/abs/2612.36133](https://arxiv.org/abs/2612.36133)

    该论文提出 NILES——一种类似 SMILES 的电路 token 序列语言，用统一语法将标准单元、布线网络和网表子图的结构与物理信息编码为对齐序列，并据此构建了无需图编码器的电路基础模型 NILESformer。

    

    NILES 是一种将已实现的电路表示为对齐 token 序列的语言，类似于分子图领域的 SMILES。每个序列是一次遍历：使用分支定界符表示扇出，使用成对标记表示重汇聚环路，而对齐的轨道则携带相对指针、逻辑功能、电学特性以及物理实现信息。单一语法即可描述标准单元内部、布线后的网络以及连通的网表子图，因此 transformer 能够从同一对齐序列中读取电路结构与物理特性，无需单独的图编码器。NILESformer 是由此构建的电路基础模型，由三个 transformer 组成：cell2vec、net2vec 和 netlist2vec 分别对三个层级进行编码，其中 netlist2vec 将单元状态与互连状态组合为子图的上下文表示。该模型在优化设计及受控扰动数据上训练，并使用商用布局布线工具进行评估

    arXiv:2612.36133v1 Announce Type: cross  Abstract: NILES is a language that represents an implemented circuit as aligned token sequences, analogous to SMILES for molecular graphs. Each sequence is a traversal with branch delimiters for fan-out and paired markers for reconvergent loops, and aligned tracks carry relative pointers, logic function, electrical characterization, and physical implementation. A single grammar describes the inside of a standard cell, a routed net, and a connected netlist subgraph, so transformers can read circuit structure and physics from the same aligned sequence, with no separate graph encoder. NILESformer is a foundation model for circuits built from three such transformers: cell2vec, net2vec, and netlist2vec encode the three levels, where netlist2vec composes the cell and interconnect states into a contextual representation of the subgraph. Trained on an optimized design and controlled perturbations evaluated with a commercial place-and-route tool, NILESfo
    
[^173]: CoverPipe：一种面向低带宽流水线并行的新型通信协议

    CoverPipe: A New Communication Protocol for Low-Bandwidth Pipeline Parallelism

    [https://arxiv.org/abs/2612.36109](https://arxiv.org/abs/2612.36109)

    提出了CoverPipe，一种基于输入自适应稀疏化的流水线并行训练方案，通过动态保留每个样本的显著特征，克服了传统静态投影压缩在低带宽网络下损害模型可训练性的根本局限。

    

    流水线并行将大模型划分到多个加速器上，以克服单设备的内存限制，但在带宽受限的网络中，跨阶段通信构成了严重的瓶颈。尽管近期的极端压缩技术在减少通信量方面展现出潜力，但我们揭示了一个根本性的结构限制：这些技术将表示投影到一个静态的、与数据无关的子空间中，这严重限制了表示能力，并导致正交的潜在维度缺乏梯度更新。我们在统一的分析框架下对这种失效模式进行了形式化，并从理论和实证两方面证明了固定投影会损害模型的可训练性。为解决这一问题，我们提出了CoverPipe，一种基于输入自适应稀疏化的新型流水线并行训练方案。CoverPipe在关键路径上为每个样本动态保留显著特征，同时异步传输残差压缩信息。

    arXiv:2612.36109v1 Announce Type: cross  Abstract: Pipeline parallelism partitions large models across multiple accelerators to overcome single-device memory limits, but inter-stage communication poses a severe bottleneck under bandwidth-constrained networks. While recent extreme compression techniques show promise in reducing communication volume, we uncover a fundamental structural limitation: they project representations into a static, data-oblivious subspace, which severely restricts representational capacity and starves orthogonal latent dimensions of gradient updates. We formalize this failure mode under a unified analytical framework, demonstrating both theoretically and empirically that fixed projections impair model trainability. To address this issue, we propose CoverPipe, a new pipeline-parallel training scheme based on input-adaptive sparsification. CoverPipe dynamically preserves salient features per sample on the critical path, while asynchronously transmitting residual c
    
[^174]: CoRePo：面向序列推荐系统的协同优化精炼投毒攻击

    CoRePo: Co-optimized Refinement Poisoning Attacks on Sequential Recommenders

    [https://arxiv.org/abs/2612.36097](https://arxiv.org/abs/2612.36097)

    该论文提出CoRePo方法，通过协同优化生成器训练与投毒序列生成两个环节，在保持目标物品推广攻击有效性的同时，提升投毒用户画像的真实性与多样性，从而增强对序列推荐系统攻击的隐蔽性和效果。

    

    投毒攻击通过向训练数据中注入恶意用户画像来推广目标物品，从而威胁序列推荐系统。现有的自回归方法会训练代理生成器，并使用面向目标的下一物品预测来构建投毒序列。然而，这种以攻击为导向的设计引入了两个局限性：（1）在生成器训练阶段，过度约束的面向目标函数可能会扭曲生成器学到的偏好结构，导致生成不真实的投毒序列；（2）在序列生成阶段，反复选择相似的高分物品会导致投毒画像同质化。这两个局限共同降低了画像的真实性和多样性，从而损害了攻击的隐蔽性和有效性。为应对这些挑战，我们提出了协同优化精炼投毒（CoRePo），其由两个组件构成：偏好约束的目标生成优化……（摘要在此处截断）

    arXiv:2612.36097v1 Announce Type: cross  Abstract: Poisoning attacks threaten sequential recommender systems by injecting malicious user profiles into training data to promote target items. Existing autoregressive methods train surrogate generators and construct poisoning sequences using target-oriented next-item predictions. However, their attack-oriented design introduces two limitations: (1) during generator training, overly restrictive formulations of target-oriented objectives may distort the generator's learned preference structure, leading to unrealistic poisoning sequences; (2) during sequence generation, repeatedly selecting similar high-scoring items leads to homogeneous poisoning profiles. Together, these limitations reduce profile realism and diversity, thereby compromising both attack stealthiness and effectiveness. To address these challenges, we propose Co-optimized Refinement Poisoning (CoRePo), consisting of two components: Preference-Constrained Target Generation Opti
    
[^175]: CausalCache：在扩散策略中将计算与动作对齐

    CausalCache: Aligning Computation with Action in Diffusion Policies

    [https://arxiv.org/abs/2612.36088](https://arxiv.org/abs/2612.36088)

    CausalCache提出了一种无需训练的缓存编译框架，通过测量干预传播到末端执行器位姿后的任务空间后果（而非简单的特征相似度）来分配缓存，从而在加速扩散机器人策略的同时保持控制精度。

    

    加速扩散机器人策略需要识别可以复用而不损害控制能力的计算。特征相似度提供了一个便捷的信号，但它忽略了近似误差在到达机器人之前是如何被转化的：剩余的去噪网络可能会吸收或放大局部扰动，而机器人运动学可能会将相似的关节指令误差转化为不同的末端执行器位移和旋转。因此，我们将缓存分配视为保持任务空间保真度的问题，而不是匹配中间特征。我们提出了CausalCache，这是一个无需训练的框架，它根据这些经过传播的任务空间后果来编译缓存策略。单块干预会重新计算完整的网络后缀，末端执行器位姿（EE-Pose）目标用于衡量所产生的位置和方向误差。固定预算编译器最小化干预成本的尾部风险，同时条件对（截断）

    arXiv:2612.36088v1 Announce Type: cross  Abstract: Accelerating diffusion robot policies requires identifying computation that can be reused without compromising control. Feature similarity offers a convenient signal, but overlooks how approximation errors are transformed before they reach the robot: the remaining denoising network can absorb or amplify a local perturbation, while robot kinematics can turn similar joint-command errors into different end-effector displacements and rotations. We therefore view cache allocation as preserving task-space fidelity rather than matching intermediate features. We introduce CausalCache, a training-free framework that compiles cache policies from these propagated task-space consequences. Single-block interventions recompute the full network suffix, and an end-effector pose (EE-Pose) objective measures the resulting position and orientation errors. A fixed-budget compiler minimizes the tail risk of intervention costs, while conditional pair refine
    
[^176]: 基于双向证据的多尺度局部扩展最近邻

    Multiscale Local Extended Nearest Neighbors via Bidirectional Evidence

    [https://arxiv.org/abs/2612.36087](https://arxiv.org/abs/2612.36087)

    提出多尺度局部扩展最近邻（ML-ENN），通过在多个邻域尺度上融合正向与反向的局部类别证据，构建了尺度不变、具备理论保证且在16个公开数据集上超越调参后KNN和ENN的分类方法。

    

    扩展最近邻（ENN）分类通过同时考虑查询样本的邻居以及将该查询视为邻居的训练样本，对普通 k 近邻（KNN）分类进行了改进。然而，其全局一致性目标仅使用单一的邻域尺度，并且可能受到图中与查询无关区域的影响。我们提出了多尺度局部扩展最近邻（ML-ENN），它在多个邻域尺度上融合局部半径归一化的正向与反向类别证据。所得的评分对全局距离缩放具有不变性，将加权 KNN 以及带正向回退的反向分类作为其极限情形，并具有显式的标签扰动界。在 16 个公开数据集上的重复评估表明，ML-ENN 获得了最佳的平均排名。与调参后的 KNN 相比，它在平衡准确率和宏 F1 上均有显著提升；与调参后的 ENN 相比，其宏 F1 也有所改进。组件消融实验显示其优势……

    arXiv:2612.36087v1 Announce Type: cross  Abstract: Extended nearest neighbor (ENN) classification improves on ordinary k-nearest neighbors (KNN) by considering both the neighbors of a query and training samples for which the query becomes a neighbor. Its global coherence objective, however, uses one neighborhood scale and can be influenced by graph regions unaffected by a query. We introduce Multiscale Local Extended Nearest Neighbors (ML-ENN), which fuses locally radius-normalized forward and reverse class evidence over several neighborhood sizes. The resulting score is invariant to global distance scaling, contains weighted KNN and reverse-directed classification with a forward fallback as limiting cases, and admits an explicit label-perturbation bound. Repeated evaluation on 16 public datasets gives ML-ENN the best mean rank. It significantly improves balanced accuracy and macro-F1 over tuned KNN, and also improves macro-F1 over tuned ENN. Component ablations show that the advantage
    
[^177]: MicroAgent：基于扩散磁共振成像的微结构定量化智能体学习

    MicroAgent: Agentic Learning for Microstructure Quantification from Diffusion MRI

    [https://arxiv.org/abs/2612.36086](https://arxiv.org/abs/2612.36086)

    MicroAgent是一个物理信息引导的智能体框架，通过上下文强化学习自动为稀疏采样的扩散磁共振微结构定量化设计自监督算法，并在多种高度加速采集设置下取得了低于传统拟合和自监督方法的误差。

    

    自监督学习可以改善从稀疏采样的扩散磁共振成像中进行的微结构定量化，但其性能取决于针对具体数据特点的输入表示、网络架构和训练策略的选择。我们提出了MicroAgent，这是一个物理信息引导的智能体框架，它能够根据数据特征和目标扩散模型来学习设计自监督定量化算法。利用上下文强化学习，MicroAgent通过多维奖励反馈迭代优化候选配置，并将搜索经验固化为可迁移的技能，从而指导对未见数据的配置。在四种异构、高度加速的采集设置下，MicroAgent相比传统拟合方法和自监督方法取得了更低的扩散张量成像指标误差。在高度加速的CHCP数据集上，它还降低了所有评估的神（原文此处截断）……的误差。

    arXiv:2612.36086v1 Announce Type: cross  Abstract: Self-supervised learning can improve microstructure quantification from sparsely sampled diffusion MRI (dMRI), but its performance depends on data-specific choices of input representation, network architecture, and training strategy. We present MicroAgent, a physics-informed agentic framework that learns to design self-supervised quantification algorithms conditioned on data characteristics and the target diffusion model. Using in-context reinforcement learning (ICRL), MicroAgent iteratively refines candidate configurations from multidimensional reward feedback and consolidates search experience into transferable skills that guide configuration for unseen data. Across four heterogeneous, highly accelerated acquisition settings, MicroAgent achieved lower diffusion tensor imaging (DTI) metric errors than conventional fitting and self-supervised methods. On the highly accelerated CHCP dataset, it also reduced errors for all evaluated neur
    
[^178]: 基于可重构智能表面的碰撞感知免授权近场定位

    Collision-Aware Grant-Free Near-Field Localization with Reconfigurable Intelligent Surfaces

    [https://arxiv.org/abs/2612.36076](https://arxiv.org/abs/2612.36076)

    提出残差源集估计（RSSE）混合框架，利用近场波前曲率和RIS状态多样性，无需已知用户数或先验信号分离即可从叠加信号中恢复完整用户集，解决了免授权网络中相同导频用户碰撞导致的弱用户被掩盖的用户计数与定位难题。

    

    利用可重构智能表面（RIS）进行近场定位为实现高精度三维（3-D）定位提供了一种有前景的方法。然而，现有方法通常假设已知用户数量、完美的信道信息或无碰撞的导频。这些假设在实际的免授权网络中难以满足。特别是当多个用户选择相同导频时，较强的信号可能掩盖较弱的用户，使得用户计数和定位都变得困难。为应对这一挑战，我们提出了残差源集估计（RSSE），这是一种混合框架，能够在无需已知用户数量或先验信号分离的情况下，直接从叠加信号中恢复完整的用户集合。RSSE利用近场波前曲率和多样的RIS状态，将预消除精化与迭代残差搜索相结合，以揭示被掩盖的相同导频弱用户并识别候选位置。由于可能有多个候选（原文在此处截断）

    arXiv:2612.36076v1 Announce Type: cross  Abstract: Near-field localization with reconfigurable intelligent surfaces (RISs) offers a promising approach to high-precision three-dimensional (3-D) positioning. However, existing approaches often assume known user counts, perfect channel knowledge, or collision-free pilots. These assumptions are difficult to satisfy in practical grant-free networks. In particular, when several users select the same pilot, stronger signals can mask weaker users, making both user counting and localization difficult. To tackle this challenge, we propose Residual Source-Set Estimation (RSSE), a hybrid framework that recovers complete user sets directly from superimposed signals without a known user count or prior signal separation. RSSE exploits near-field wavefront curvature and diverse RIS states, combining pre-cancellation refinement with iterative residual search to unmask weaker same-pilot users and identify candidate locations. Since several candidates may
    
[^179]: ARTISAN：在智能体尚未掌握的硬件上解锁LLM内核优化

    ARTISAN: Unlocking LLM Kernel Optimization on Hardware Agents Have Yet to Master

    [https://arxiv.org/abs/2612.36066](https://arxiv.org/abs/2612.36066)

    ARTISAN无需更新模型权重，通过在少量专家内核上实践并利用专家与智能体之间的差异来发现被遗漏的优化决策，使LLM智能体能够自动优化其尚未掌握的AI加速器（如Trainium 2/3、Tenstorrent）上的内核，实现最高3.43倍的加速。

    

    随着AI加速器的不断演进，实现其性能的软件也必须随之发展。LLM智能体可以实现内核优化的自动化，但其在特定加速器上的有效性取决于对“优化什么”以及“如何实现”的硬件特定知识。我们提出了ARTISAN，它通过在少量专家内核上进行实践来获取这些知识，而无需更新模型权重。ARTISAN并不模仿专家，而是利用专家与智能体之间的差异来发现被遗漏的优化决策，测量它们对硬件的实际影响，并通过独立的编写者尝试来验证由此产生的诊断工具和优化指南。在40个未见过的Trainium 2内核上，ARTISAN相比学术基线实现了1.16-3.43倍的加速，且所有内核均通过验证；它还能适配Trainium 3以及Tenstorrent Wormhole和Blackhole。相比Trainium 2和Trainium 3的厂商编译器，它分别实现了1.58倍和1.71倍的加速，并提升了……（原文摘要在此处截断）

    arXiv:2612.36066v1 Announce Type: cross  Abstract: As AI accelerators evolve, so must the software that realizes their performance. LLM agents can automate kernel optimization, yet their effectiveness on a particular accelerator depends on hardware-specific knowledge of what to optimize and how to realize it. We introduce ARTISAN, which acquires this knowledge through practice on a few expert kernels without updating model weights. Rather than imitating experts, ARTISAN uses expert-agent discrepancies to discover missed optimization decisions, measures their effects on hardware, and validates the resulting diagnostic tools and optimization guides through independent writer attempts. On 40 unseen Trainium 2 kernels, ARTISAN achieves 1.16-3.43x speedups over academic baselines with all kernels verified; it also adapts to Trainium 3 and Tenstorrent Wormhole and Blackhole. It achieves 1.58x and 1.71x speedups over the Trainium 2 and Trainium 3 vendor compilers, respectively, and improves f
    
[^180]: 基于Level-3监督的Level-2订单簿在线队列位置估计

    Online Queue-Position Estimation from Level-2 Order Books Using Level-3 Supervision

    [https://arxiv.org/abs/2612.36065](https://arxiv.org/abs/2612.36065)

    本文将Level-2订单簿中的队列位置跟踪转化为以Level-3真值监督、满足O(1)亚微秒级延迟约束的在线估计问题，通过DAgger模仿学习求解，并借助形式化验证的撮合引擎在71只美股和CME ES期货上验证了其有效性。

    

    被动限价单的执行依赖于价格档位队列中排在自己前面的挂单量，该信息在逐笔订单（Level-3, L3）数据流中是精确可知的，但在按价格聚合的深度数据（Level-2, L2）中是不可观测的。现有的L2回测器和执行引擎要么采用基于队列占比的固定启发式假设，要么完全忽略撤单。我们将L2队列位置跟踪建模为一个在线估计问题，通过序列模仿学习（DAgger）以L3真值标签作为监督，并受限于每事件O(1)复杂度、亚微秒级的延迟预算。利用经过形式化验证的Verified Market Simulator（Litchev等人，2026）的Rocq/OCaml撮合引擎来重建精确的L3队列状态，我们在71只美国股票（均衡覆盖大、中、小报价单位制度）以及CME E-mini标普500（ES）期货上对该方法进行了评估。我们表明，单一的可从L2观测的信号——将撤单规模与近期新增订单进行匹配……（摘要在此处截断）

    arXiv:2612.36065v1 Announce Type: cross  Abstract: Passive limit-order execution depends on the volume resting ahead in the price-level queue, which is exact in order-by-order (Level-3, L3) feeds but unobservable in aggregated depth-by-price (Level-2, L2) feeds. Existing L2 backtesters and execution engines either assume fixed heuristics based on queue fraction or ignore cancellations altogether. We cast L2 queue-position tracking as an online estimation problem supervised by L3 ground-truth labels via sequential imitation learning (DAgger), subject to an $O(1)$ per-event, sub-microsecond latency budget. Using the formally verified Rocq/OCaml matching engine of the Verified Market Simulator (Litchev et al., 2026) to reconstruct exact L3 queue states, we evaluate the approach across 71 US equities (balanced across large-, mid-, and small-tick regimes) and CME E-mini S&P 500 (ES) futures. We show that a single L2-observable signal---matching a cancellation's size against recent additions
    
[^181]: 莫兰指数引导的金字塔时空图网络用于网络地图多层级虚拟活动预测

    Moran-Guided Pyramid Spatio-Temporal Graph Network for Multilevel Virtual Activity Forecasting on Web Map

    [https://arxiv.org/abs/2612.36061](https://arxiv.org/abs/2612.36061)

    提出MP-STGNet模型，利用全局与局部莫兰指数刻画时变空间自相关性，并通过门控跨尺度特征融合利用瓦片四叉树层级结构，实现多层级OpenStreetMap瓦片访问量预测。

    

    网络地图上的平移、缩放和搜索等交互操作会产生大量瓦片请求，这些请求反映了集体的空间注意力。跨多个缩放层级预测这些请求对于虚拟活动分析和地图服务优化都很有价值，然而现有的时空模型很少利用网络地图瓦片的确定性层级结构，也未能显式表示随时间变化的空间自相关性。我们提出了MP-STGNet，一个莫兰指数引导的金字塔时空图网络，用于多层级OpenStreetMap瓦片访问量预测。该模型使用全局和局部莫兰指数来刻画每个历史窗口内的空间聚集性，并以此调节节点表示和图传播过程。模型还通过门控跨尺度特征融合，融入相邻缩放层级之间原生的四叉树父子关系，同时避免了对瓦片访问量在层级间守恒的任何假设（摘要在此处截断）。

    arXiv:2612.36061v1 Announce Type: cross  Abstract: Web-map interactions such as panning, zooming, and searching generate large volumes of tile requests that reflect collective spatial attention. Forecasting these requests across multiple zoom levels is useful for both virtual-activity analysis and map-service optimization, yet existing spatio-temporal models rarely exploit the deterministic hierarchy of web-map tiles or explicitly represent time-varying spatial autocorrelation. We propose MP-STGNet, a Moran-guided Pyramid Spatio-Temporal Graph Network for multilevel OpenStreetMap tile-access forecasting. The model uses global and local Moran's I to characterise spatial clustering within each historical window and to condition both node representations and graph propagation. It also incorporates the native quadtree parent-child relationships between adjacent zoom levels through gated cross-scale feature fusion, while avoiding any assumption that tile-access volumes are conserved across 
    
[^182]: 基于项目反应缩放定律的端到端缩放阶梯

    End-to-End Scaling Ladders via Item-Response Scaling Laws

    [https://arxiv.org/abs/2612.36051](https://arxiv.org/abs/2612.36051)

    该论文提出基于项目反应缩放定律构建覆盖预训练与后训练的端到端缩放阶梯，证明模型潜在能力与计算量呈对数线性关系，其预测误差比BpB方法降低1.7-2.5倍，并能跨规模量化后训练效果（如SFT+GRPO相当于1.84倍计算乘数）。

    

    缩放阶梯为预训练中的爬山式优化提供了强有力的方法论，但在后训练中却并不常见。随着后训练计算资源分配的相对增长以及基座模型规模的扩大，这构成了一个重大的开发效率挑战。受观察性缩放定律和项目反应缩放定律的启发，我们在五个规模上预训练并后训练了一个由16个模型组成的阶梯，并在15个基准测试上对模型回答拟合项目反应能力。从470M到8B，我们观察到潜在能力与计算量呈对数线性关系。在拟合留出模型的基准测试分数时，相对于最佳的每字节比特数连接函数，项目反应能力估计将平均绝对误差降低了1.7-2.5倍。更重要的是，基于潜在能力的缩放阶梯使我们能够跨规模衡量后训练的效果，而这是基座模型BpB无法做到的。例如，SFT+GRPO 相对于仅使用 SFT 充当1.84倍的计算乘数。

    arXiv:2612.36051v1 Announce Type: cross  Abstract: Scaling ladders provide a strong methodology for hill-climbing in pretraining but are uncommon in post-training. This is a major development efficiency challenge as relative post-training compute allocations grow and base model sizes increase. Inspired by observational scaling laws and Item Response Scaling Laws, we pretrain and post-train a ladder of 16 models at five sizes and fit item-response capabilities to their answers on 15 benchmarks. From 470M to 8B, we observe that latent capability is log-linear in compute. When fitting held-out models' benchmark scores, item-response capability estimation reduces mean absolute error 1.7-2.5X relative to the best bits-per-byte (BpB) link function. More importantly, scaling ladders based on latent capability enable us to measure post-training effects across scales, which base-model BpB cannot. For instance, SFT+GRPO acts as a 1.84X compute multiplier over SFT alone.
    
[^183]: 部分缺失学习中的统计障碍与算法

    Statistical Obstructions and Algorithms in Learning with Partial Missingness

    [https://arxiv.org/abs/2612.36050](https://arxiv.org/abs/2612.36050)

    该论文首次系统研究了部分缺失（坐标级缺失）下的可实现污染模型学习问题，揭示了与全有或全无缺失情形截然不同的统计与计算现象，并在高斯均值估计中确定了 $\alpha = \Theta(\varepsilon)$ 处的信息论转变。

    

    我们考虑高维观测数据存在缺失坐标时的参数估计任务。我们关注可实现污染模型，其中 $\varepsilon$ 比例的观测数据受到任意的（且未知的）非随机缺失机制影响，而其余数据则完全随机缺失。以往工作集中在重要的全有或全无缺失模式情形（即每个数据点要么完全缺失、要么完全被观测），而部分缺失模式在很大程度上尚未被探索。我们研究了部分可实现污染下的学习问题，即样本的每个坐标都可能被单独缺失，并展示了与全有或全无情形形成鲜明对比的新颖统计与计算现象。对于以精度 $\alpha$ 进行的 $L_2$ 范数下高斯均值估计，我们识别出在 $\alpha = \Theta(\varepsilon)$ 处的信息论转变。当 $\alpha < c\varepsilon$……

    arXiv:2612.36050v1 Announce Type: cross  Abstract: We consider parameter estimation tasks when high-dimensional observations have missing coordinates. We focus on the realizable contamination model, where an $\varepsilon$-fraction of the observations are subject to an arbitrary (and unknown) missing not at random mechanism, while the rest are missing completely at random. Prior work has focused on the important case where the missing patterns are all-or-nothing (i.e., each datapoint is either entirely missing or completely observed), leaving partial missing patterns largely unexplored. We study learning under partial realizable contamination, where each coordinate of a sample may be missing individually, showing novel statistical and computational phenomena that stand in stark contrast to the all-or-nothing case.   For Gaussian mean estimation in $L_2$ norm with accuracy $\alpha$, we identify an information-theoretic transition at $\alpha = \Theta(\varepsilon)$. When $\alpha < c \varep
    
[^184]: 多维加权一致性

    Multi-Dimensional Weighted Agreement

    [https://arxiv.org/abs/2612.36045](https://arxiv.org/abs/2612.36045)

    提出多维加权一致性（MDWA）方法，在标签呈层次结构时对每个实例的标注者一致性进行评分，能够捕捉树型和有向无环图型层次结构中内部节点的一致与分歧，从而支持选择高置信度实例或丢弃低置信度实例。

    

    众包通常是指从一组非专家人员那里获取标注。尽管这种方法对大型数据集有效，但必须应对标注不一致的问题。一致性度量衡量多个标注者对相同项目赋予相同标签的程度，对于评估标注质量、标注者间可靠性、根据非专家判断验证模型以及指导标签合并决策至关重要。本工作提出了多维加权一致性（MDWA），用于在标签以层次结构组织时对每个实例的标注者一致性进行评分，从而能够选择高置信度的实例或丢弃低置信度的实例。MDWA 能够捕捉内部节点中的一致与分歧，这两种情况分别常见于树型和有向无环图型的层次结构中。MDWA 在两个真实世界数据集上与一致性函数 f 进行了比较。

    arXiv:2612.36045v1 Announce Type: new  Abstract: Crowdsourcing typically consists of sourcing annotations from a pool of non-experts. Although effective for large datasets, this approach must deal with inconsistent labeling. Agreement measures quantify the extent to which multiple annotators assign the same labels to the same items and are essential for assessing annotation quality, inter-annotator reliability, validating models against non-expert judgments, and guiding decisions about label consolidation. In this work, Multi-Dimensional Weighted Agreement (MDWA) is proposed to score the agreement of annotators per instance when the labels are arranged in a hierarchy, which enables to either select high confident instances or discard low confident ones. MDWA is able to capture the agreement and disagreement in internal nodes, common situations in hierarchies of tree and directed acyclic graph type respectively. MDWA is compared in two real world datasets against an agreement function f
    
[^185]: GP-JEPA：基于高斯过程在部分可观测条件下学习分布式世界模型

    GP-JEPA: Learning Distributional World Models under Partial Observability with Gaussian Processes

    [https://arxiv.org/abs/2612.36031](https://arxiv.org/abs/2612.36031)

    GP-JEPA提出了一种基于高斯过程的无动作联合嵌入预测架构，通过KL散度匹配预测的未来分布，在部分可观测条件下学习分布式世界模型，并在儿科病房与手术监测数据上显著降低了隐变量预测误差和观测心率MSE。

    

    部分可观测性给世界模型带来了两个独特的挑战：保留关于系统的信息，以及在测量不确定的情况下预测系统未来的分布。我们提出了GP-JEPA，一种无动作的联合嵌入预测架构，它将不确定性从因果高斯过程（GP）观测滤波器通过共享的深度GP编码器传播到概率隐变量动力学中。预测目标通过Kullback-Leibler（KL）散度来匹配编码后的未来分布；辅助的观测似然在不指定总体嵌入密度的情况下锚定表示。在RAPID儿科病房监测和VitalDB手术监测的开发验证分区上，联合训练的GP模型相对于其自身的持续性参考，分别将隐变量预测误差降低了9.3%和7.0%，并将观测心率MSE相对于神经（网络基线，摘要在此处截断）降低了9.9%和24.2%。

    arXiv:2612.36031v1 Announce Type: new  Abstract: Partial observability creates two distinct challenges for a world model: preserving information about the system and predicting a distribution over its future given uncertain measurements. We introduce GP-JEPA, an action-free joint-embedding predictive architecture that propagates uncertainty from causal Gaussian process (GP) observation filtering through a shared deep GP encoder to probabilistic latent dynamics. The predictive objective matches the encoded future distribution by Kullback-Leibler (KL) divergence; an auxiliary observation likelihood anchors the representation without prescribing a population embedding density. On development validation partitions of RAPID paediatric ward monitoring and VitalDB surgical monitoring, the jointly trained GP model reduces latent prediction error relative to its own persistence reference by 9.3% and 7.0%, respectively, and reduces observed heart-rate MSE by 9.9% and 24.2% relative to the neural
    
[^186]: SelfBlock：用于序列建模的自块扩散方法

    SelfBlock: Self-Block Diffusion for Sequence Modeling

    [https://arxiv.org/abs/2612.36030](https://arxiv.org/abs/2612.36030)

    SelfBlock提出了一种自块扩散方法，通过为近处和远处历史分别使用不同的KV来源（块局部上下文编码器提供近处KV，去噪器写出由所有层共享的最终层KV用于远处上下文），并限制干净注意力于块内以减少查询-键对数量，从而实现更高效的序列建模。

    

    块扩散在每个块内并行地对token去噪，并按顺序生成块。许多现有的块扩散语言模型通过双流训练将噪声块以干净前缀为条件，并在生成过程中于每一层缓存历史键值（KV）。Self-Block Diffusion（SelfBlock）对近处和远处历史使用不同的KV来源。一个块局部上下文编码器在每个块内独立处理未被掩码的token，为当前块中已完成的块以及整个前一个块提供KV。在预测被掩码token时，去噪器写出最终层的KV，所有读取层在关注远处块时共享这些KV。这些远处状态可以携带来自产生它们的块之前的上下文。在训练期间，干净视图和噪声视图都会经过主干网络。将干净注意力限制在每个块内减少了查询-键对的数量。去噪器从……写出远处KV（摘要在此处被截断）。

    arXiv:2612.36030v1 Announce Type: new  Abstract: Block diffusion denoises tokens in parallel within each block and generates blocks in sequence. Many existing block diffusion language models condition noisy blocks on a clean prefix through dual-stream training and cache historical keys and values (KV) at each layer during generation. Self-Block Diffusion (SelfBlock) uses separate KV sources for nearby and distant history. A chunk-local context encoder processes unmasked tokens independently within each chunk, supplying KV for completed blocks in the current chunk and for the entire preceding chunk. While predicting masked tokens, the denoiser writes final-layer KV that all reader layers share when attending to distant chunks. These distant states can carry context from before the chunk that produced them. Both clean and noisy views traverse the backbone during training. Restricting clean attention to each chunk reduces the number of query-key pairs. The denoiser writes distant KV from 
    
[^187]: 残差流扩展的实践：成本、权衡与嵌入跳跃连接

    Residual Stream Expansion in Practice: Costs, Trade-offs, and Embedding Skip Connections

    [https://arxiv.org/abs/2612.36000](https://arxiv.org/abs/2612.36000)

    该论文在统一设置下（模型规模从300M到6B参数）比较了多种残差流扩展方法的成本与实际权衡，并提出了仅需几行代码、开销几乎可忽略的嵌入跳跃连接（ESC），仅凭自身即可达到与复杂扩展方法相当的效果。

    

    近期的方法（如超连接 Hyper-Connections、注意力残差 Attention Residuals 和门控残差 Gated Residuals）通过增加额外容量或显式访问更早层的输出，扩展了 Transformer 的残差流，从而提升模型质量。然而，这些方法会带来随新增容量增长的内存、内存流量或计算开销，而要将开销保持在较低水平，往往需要大量的内核与基础设施工程工作。我们在统一的实验设置下比较了 mHC、Block AttnRes 和 Gated Residuals，将模型规模从 3 亿参数扩展到 60 亿参数，并讨论了每种方法的实际权衡。此外，我们研究了嵌入跳跃连接（ESC），它通过每层一个可学习的标量，将归一化的词元嵌入添加到每一层中。这一设计的动机来自各原始论文中的观察：所学习到的连接大量利用了词元嵌入或早期层的输出。ESC 只需几行代码即可实现，且开销几乎可以忽略不计，并且仅凭其自身就能匹配……

    arXiv:2612.36000v1 Announce Type: cross  Abstract: Recent methods such as Hyper-Connections, Attention Residuals, and Gated Residuals expand the transformer residual stream with additional capacity or explicit access to earlier layers and improve model quality. However, they add memory, memory-traffic, or compute overhead that grows with the added capacity, and keeping it low often requires substantial kernel and infrastructure engineering. We compare mHC, Block AttnRes, and Gated Residuals under a common setup, scaling models from 300M to 6B parameters, and discuss the practical trade-offs of each. In addition, we study Embedding Skip Connections (ESC), which add the normalized token embedding to every layer through one learned scalar per layer, motivated by the observation in each of the original papers that the learned connections make substantial use of the token embedding or early-layer outputs. ESC takes a few lines of code and adds negligible overhead, and on its own matches the
    
[^188]: 车联网数据对拥堵发生预警能够验证与无法验证的内容

    What Connected-Vehicle Data Can and Cannot Verify about Congestion-Onset Warnings

    [https://arxiv.org/abs/2612.35999](https://arxiv.org/abs/2612.35999)

    该研究通过对比加州环形检测器与Wejo车联网行程数据，量化了观测稀疏性对拥堵发生预警评估的影响，发现车联网数据中23.9%的预警起点因数据缺失而无法评分、最高召回率仅0.122，揭示了车联网数据在验证拥堵预警能力上的固有局限。

    

    车联网轨迹被提议用于拥堵早期预警，但用于评价预警效果的发生标签却来源于同样稀疏的行程数据。本文量化了观测损失如何改变哪些拥堵发生会被标注，以及哪些预警机会能够被评分。研究将一种持续性拥堵发生判定规则和一套固定的预警协议，应用于两个加州环形检测器网络，以及基于Wejo车联网行程数据在埃尔帕索三条高速公路上构建的412个虚拟检测器。通过行程抽稀、聚合方式变体、在环形检测网络上模拟车联网行程以及三项预先注册的修正，检验了标签对数据损失的响应。结果显示，在Wejo数据上，23.9%具备历史条件的预警起点缺乏可用于评分的完整结果，而环形检测器网络上最多仅为2.6%；在构建的359个Wejo测试拥堵发生中，193个存在可评分的预警机会；在回溯性资格条件下，最高合并召回率为0.122，对应每个可观测对象的实际误报率为0.086。

    arXiv:2612.35999v1 Announce Type: cross  Abstract: Connected-vehicle trajectories are proposed for congestion early warning, but the onset labels that score warnings come from the same sparse journeys. This paper measured how observation loss changes which onsets are labelled and which warning opportunities can be scored. One persistent-onset rule and one frozen warning protocol were applied to two California loop-detector networks and to 412 virtual detectors built from Wejo connected-vehicle journeys on three El Paso freeways. Journey thinning, aggregation variants, simulated journeys on the loop networks and three pre-registered corrections tested how labels respond to loss. On Wejo, 23.9% of history-eligible warning origins lacked a complete outcome for scoring, against at most 2.6% on the loops. Of 359 constructed Wejo test onsets, 193 had a scorable warning opportunity; under retrospective eligibility the highest pooled recall was 0.122 at 0.086 realised false alarms per observab
    
[^189]: 一个自由的旋钮：采样温度作为语音深度伪造检测中未经测试的维度

    One Free Knob: Sampling Temperature as an Untested Axis in Speech Deepfake Detection

    [https://arxiv.org/abs/2612.35993](https://arxiv.org/abs/2612.35993)

    本文构建了GenVariSpoof大规模数据集，首次系统揭示采样温度是语音深度伪造检测中被长期忽视的关键变量——仅改变温度即可使现有检测器的等错误率从12.2%–25.5%恶化至62.1%–88.4%。

    

    开放的零样本文本转语音系统在推理调用中暴露出采样温度这一参数，然而反欺骗语料库大多以系统发布的默认温度来生成伪造语音。我们构建了GenVariSpoof数据集，包含来自四个家族共十个零样本语音克隆系统生成的178,495条伪造语音片段和34,502条真实语音片段，涵盖三个真实语音来源，每个系统设置八个温度值，且各温度之间共享随机种子。温度改变的不只是细微的音质纹理：在低温下，流匹配系统会将噪声提示变成单调平稳的嗡嗡声，并使克隆语音偏离其目标说话人；而在更高温度下，野外录音提示的信道特征会更多地渗入自回归输出中。端到端测试显示，四个已发表的检测器在可听懂的E2-TTS语音上的等错误率从默认温度下的12.2%至25.5%上升到温度0.01时的62.1%至88.4%，而在单个说话人伪造语音上训练的检测器头部在迁移（原文此处截断）

    arXiv:2612.35993v1 Announce Type: cross  Abstract: Open zero-shot text-to-speech systems expose their sampling temperature as one argument of the inference call, yet anti-spoofing corpora mostly draw their spoofs at the published default. We build GenVariSpoof, 178,495 spoofed and 34,502 bonafide clips from ten zero-shot voice-cloning systems in four families, three bonafide sources and eight temperatures per system, with seeds shared across temperatures. Temperature changes more than fine texture: at low temperature, flow-matching systems turn a noise prompt into a stationary drone and move the cloned voice away from its target, and a higher temperature carries more of an in-the-wild prompt's channel into autoregressive outputs. Run end to end, four published detectors see their equal error rate on audible E2-TTS speech rise from between 12.2 and 25.5 percent at the default to between 62.1 and 88.4 percent at temperature 0.01, and a detector head trained on one speaker's spoofs transf
    
[^190]: 曲率正则化的KAN在原始表格特征上超越调优后的MLP

    Curvature-Regularized KANs Outperform Tuned MLPs on Raw Tabular Features

    [https://arxiv.org/abs/2612.35972](https://arxiv.org/abs/2612.35972)

    通过对每个B样条边函数施加惩罚样条曲率惩罚进行正则化，KAN在原始表格特征上的表现超越了调优后的MLP和XGBoost，例如在HIGGS数据集上达到0.7956的准确率，且去掉该惩罚后性能会跌落至MLP之下。

    

    Kolmogorov-Arnold网络（KAN）用每条边上学习到的单变量函数取代了多层感知机（MLP）的线性映射和固定激活函数。这似乎是表格数据的自然契合，但它们能否优于调优良好的MLP，相关证据并不一致。我们在18个最多达一千万行的表格上，将KAN与MLP和XGBoost进行比较，每种模型都在规模、学习率和正则化方面进行了调优。我们采用惩罚样条的曲率惩罚对KAN进行正则化，并将其应用于每个B样条边函数，发现正是这种惩罚使KAN超越了MLP。在HIGGS数据集上，带惩罚的KAN达到了0.7956的测试准确率，而最佳调优的MLP为0.7887，XGBoost为0.7801；如果没有该惩罚，KAN的准确率则低于MLP。更广泛地说，带惩罚的KAN何时胜出取决于输入的表示方式。我们的五个数据集有相互匹配的版本，通过原始测量或特征工程（摘要在此处截断）描述相同的事件。

    arXiv:2612.35972v1 Announce Type: new  Abstract: Kolmogorov--Arnold networks (KANs) replace the linear maps and fixed activations of a multilayer perceptron (MLP) with learned univariate functions on every edge. This seems a natural fit for tabular data, but the evidence that they outperform a well-tuned MLP is mixed. We compare KANs with MLPs and XGBoost, each tuned over size, learning rate and regularization, on 18 tables of up to ten million rows. We regularize the KAN by the curvature penalty of penalized splines, applied to every B-spline edge function, and find that this penalty is what lets the KAN surpass the MLP. On HIGGS, the penalized KAN reaches a test accuracy of 0.7956 against 0.7887 for the best tuned MLP and 0.7801 for XGBoost, and without the penalty it falls below the MLP. More broadly, when the penalized KAN wins depends on the representation of the inputs. Five of our datasets come in matched versions that describe the same events either by raw measurements or by fe
    
[^191]: 噪声条件化的Q伴随锚定

    Noise-conditioned Q-Adjoint Anchoring

    [https://arxiv.org/abs/2612.35966](https://arxiv.org/abs/2612.35966)

    提出了噪声条件化Q伴随锚定（NQA），一种推理高效的离线到在线强化学习技术，通过伴随匹配沿直线流轨迹传播评论家梯度，克服了现有直线流方法在策略学习与分布式回报估计中的表达能力限制。

    

    我们提出了噪声条件化的Q伴随锚定（NQA），这是一种推理高效的技术，推动了离线到在线强化学习（RL）领域的最先进水平。结合生成式策略、分布式评论家和动作分块的强表达能力强化学习方法取得了优异的性能，但会带来大量的计算开销。为了实现高效推理，扩散策略和流策略中的多步积分可以用直线流采样来替代，但现有方法在训练过程中面临两个表达能力上的限制。具体而言，它们难以（1）沿直线流轨迹直接利用评论家引导，以及（2）在减少自举偏差的同时捕获分布式回报。为了解决这些限制，NQA引入了两项算法创新。首先，在策略学习方面，Q伴随锚定应用伴随匹配方法沿直线流轨迹传播评论家梯度，同时消除……

    arXiv:2612.35966v1 Announce Type: cross  Abstract: We propose Noise-conditioned Q-Adjoint Anchoring (NQA), an inference-efficient technique that advances the state-of-the-art in offline-to-online reinforcement learning (RL). Expressive RL approaches combining generative policies, distributional critics, and action chunking achieve strong performance, yet incur substantial computational overhead. For efficient inference, multi-step integration in diffusion and flow policies can be replaced with straight flow sampling, but existing approaches encounter two expressivity limitations during training. Specifically, they struggle to (1) directly leverage critic guidance along straight flow trajectories and (2) capture distributional returns while reducing bootstrapping bias. To address these limitations, NQA introduces two algorithmic innovations. First, for policy learning, Q-Adjoint Anchoring applies Adjoint Matching to propagate critic gradients along straight flow trajectories while elimi
    
[^192]: 面向分子建模与设计的几何深度学习

    Geometric Deep Learning for Molecular Modelling and Design

    [https://arxiv.org/abs/2612.35952](https://arxiv.org/abs/2612.35952)

    该论文利用所有分子系统共享的基本原理——原子及其在三维空间中受物理定律支配的相互作用——构建了几何深度学习统一框架，并引入几何Weisfeiler-Leman测试（GWL）来刻画不变与等变图神经网络的表达能力，以推进分子表示学习、生成建模与分子设计。

    

    分子是生物生命与物理材料的基础。分子行为的计算建模始终是一项重大挑战，因为分子涵盖了广泛的复杂性谱系：从周期性晶体到非周期性生物分子；从小型类药物分子到大型蛋白质；从数据丰富领域到数据稀缺领域。尽管存在这种多样性，所有分子系统都共享相同的基本构建单元：原子及其在三维空间中受物理定律支配的相互作用。本论文开发了利用这些共享原理的几何深度学习模型，以推进分子建模的发展。第一部分为分子表示学习和生成建模建立了统一的基础。我提出了几何Weisfeiler-Leman测试（GWL），这是一个刻画不变（invariant）与等变（equivariant）图神经网络表达能力的数学框架，并为理解它们如何区分（分子结构）提供了机制性见解。

    arXiv:2612.35952v1 Announce Type: cross  Abstract: Molecules are the foundations of biological life and physical materials. Computational modelling of molecular behaviour remains a grand challenge as molecules span a spectrum of complexity: from periodic crystals to non-periodic biomolecules; from small drug-like molecules to massive proteins; and from data-rich to data-scarce domains. Despite this diversity, all molecular systems share fundamental building blocks: atoms and their interactions in 3D space governed by physical laws. This thesis develops Geometric Deep Learning models that leverage these shared principles to advance molecular modelling. The first part establishes unified foundations for molecular representation learning and generative modelling. I introduce the Geometric Weisfeiler-Leman Test (GWL), a mathematical framework that characterizes the expressive power of invariant and equivariant Graph Neural Networks, and offers mechanistic insights into how they distinguish
    
[^193]: GhostMatch：基于次模梯度匹配的LLM训练无验证集在线批次选择

    GhostMatch: Validation-Free Online Batch Selection for LLM Training via Submodular Gradient Matching

    [https://arxiv.org/abs/2612.35943](https://arxiv.org/abs/2612.35943)

    GhostMatch提出了一种无需验证集的LLM训练在线批次选择方法，通过将梯度匹配建模为梯度空间中的单调次模设施选址问题获得$(1-1/e)$近似保证，并利用ghost内积在无需显式计算每个样本梯度的情况下保留候选批次的梯度几何结构。

    

    在线批次选择通过用更小的信息性子集替换候选批次来降低LLM训练成本。现有的选择方法通常依赖留出的验证数据，且其目标可能缺乏近似保证。我们提出GhostMatch，一种无需验证集的方法，通过选择加权子集来保留当前候选批次的梯度几何结构。将该问题建模为梯度空间中的设施选址问题可得到一个单调次模目标，因此贪心选择可达到经典的$(1-1/e)$近似保证。我们还提供了非凸收敛性分析，直接将子集选择带来的优化误差与其梯度表示误差联系起来。我们利用ghost内积来计算设施选址选择所需的精确成对梯度几何信息，而无需实际生成每个样本的梯度。在从1.1B到8B参数的四种LLM微调配置中，

    arXiv:2612.35943v1 Announce Type: cross  Abstract: Online batch selection reduces LLM training cost by replacing a candidate batch with a smaller informative subset. Existing selection methods often rely on held-out validation data, while their objectives may lack approximation guarantees. We introduce GhostMatch, a validation-free method that selects a weighted subset to preserve the gradient geometry of the current candidate batch. Casting this problem as facility location in gradient space yields a monotone submodular objective, so greedy selection achieves the classical $(1-1/e)$ approximation guarantee. We also provide a nonconvex convergence analysis that directly relates the optimization error from subset selection to its gradient representation error. We use ghost inner products to compute the exact pairwise gradient geometry needed for facility-location selection without materializing per-example gradients. Across four LLM fine-tuning configurations from 1.1B to 8B parameters,
    
[^194]: Duet：协调大语言模型解码中的算力与内存需求

    Duet: Harmonizing Compute and Memory Demands for LLM Decoding

    [https://arxiv.org/abs/2612.35933](https://arxiv.org/abs/2612.35933)

    Duet提出了一种软硬件协同设计，在单一阵列上同时执行算力受限的全连接层和内存受限的注意力算子，使两者互补利用彼此闲置的资源，从而高效协调LLM解码中的算力与内存需求。

    

    自回归解码阶段主导了大语言模型服务的主要成本，生产系统在连续批处理和预填充-解码分离的架构下执行该阶段。在这种设置下，Transformer块中的各算子对批处理的响应方式截然相反：共享权重的全连接（FC）层在请求之间共享权重，随着批规模增长而变为算力受限；而私有KV的注意力算子流式读取每个请求私有的KV缓存，无论批大小如何始终保持内存受限。若按顺序执行，每一类算子闲置的恰恰是另一类算子所需的资源。当前设计通过将这两类算子分配到不同的专用设备上来解决这一问题，但资源无法跨设备共享，因此每类设备都必须按其自身类别的峰值需求进行配置。我们提出了Duet，一种软硬件协同设计方案，可在单一阵列上同时服务这两类算子。Duet引入了一种可裂变的系统……

    arXiv:2612.35933v1 Announce Type: cross  Abstract: The autoregressive decoding phase dominates the cost of serving large language models, and production systems execute it under continuous batching and prefill-decoding disaggregation. In this setting, the operators of a transformer block respond to batching in opposite ways. The shared-weight fully connected (FC) layers share weights across requests and become compute-bound as the batch grows, while the private-KV attention operators stream a KV cache that is private to each request and remain memory-bound regardless of batch size. Executed sequentially, each class leaves idle exactly the resource the other needs. Current designs answer this by assigning the two classes to separate specialized devices, but resources cannot be shared across devices, so each must be provisioned for the peak demand of its own class. We present Duet, a hardware-software co-design that serves both classes on a single array. Duet introduces a fissionable sys
    
[^195]: 面向超快喷注标记的低成本对称性

    Affordable Symmetries for Ultrafast Jet Tagging

    [https://arxiv.org/abs/2612.35926](https://arxiv.org/abs/2612.35926)

    本文通过系统评估发现仅绕束流轴旋转和沿束流轴洛伦兹推进对称性对喷注标记有效，据此提出嵌入这些对称性的“提升向量神经元”架构，并在FPGA上实现首个满足低于100纳秒推理触发条件的超快对称性喷注标记器。

    

    最先进的喷注标记器会将对称性不变量嵌入到其架构中。我们测量了与喷注标记任务相关的对称性所带来的影响。为此，我们通过数据增强或对称性一致性损失，强制五个喷注标记器模型学习对称性不变量。我们发现，输入特征的选择比学习对称性更为重要，且唯一值得考虑的有效对称性是绕束流轴的旋转和沿束流轴的洛伦兹推进。我们设计了一个将这些对称性嵌入到其架构中的模型，称为提升向量神经元。该架构在现场可编程门阵列（FPGA）上综合实现，并满足触发条件：低于100纳秒的推理时间和最少的资源占用。提升向量神经元模型是首个超快的对称性嵌入喷注标记器。

    arXiv:2612.35926v1 Announce Type: cross  Abstract: State-of-the-art jet taggers embed symmetry invariances into their architectures. We measure the impact of problem-relevant symmetries for the jet tagging task. Thus, five jet tagger models are forced to learn symmetry invariances through data augmentation or a symmetry-consistency loss. We find that the choice of input features matters more than learning a symmetry and that the only productive symmetries to consider are rotations about the beam axis and Lorentz boosts along it. We design a model that has these symmetries embedded into its architecture, called lifted vector neurons. This architecture is synthesised on a field-programmable gate array and satisfies trigger conditions: sub-100 ns inference and minimal resources. The lifted vector neurons model is the first ultrafast symmetry-embedded jet tagger.
    
[^196]: Asterism：面向大规模图Transformer的3D并行稀疏注意力

    Asterism: 3D Parallel Sparse Attention for Large-Scale Graph Transformers

    [https://arxiv.org/abs/2612.35924](https://arxiv.org/abs/2612.35924)

    Asterism是一个用于训练图Transformer的新库，通过自定义3D混合并行方法和针对高度稀疏、度分布不均匀图的融合图注意力内核，可在超过一千个GPU上扩展到具有数十亿边和数百万节点的图。

    

    图Transformer（GTs）已成为一种有前景的图神经网络方法，用于从图数据中学习。GTs允许节点直接关注其他节点，并在从天气预报到分子和材料建模等多个科学领域提升了最先进水平。然而，在具有数百万节点的图上进行全图GT训练超出了单个GPU的内存容量和实际运行时间限制。现有的分布式GT系统依赖于次优的并行策略和内核，无法扩展到大规模GPU数量。我们提出了Asterism，这是一个用于训练GTs的新库，它解决了这些挑战，可在超过一千个GPU上扩展到具有数十亿条边和数百万个节点的图。我们在Asterism中采用自定义的3D混合并行方法来并行化训练。为了提高计算效率，我们为高度稀疏且度分布高度不均匀的图开发了融合图注意力内核。

    arXiv:2612.35924v1 Announce Type: new  Abstract: Graph transformers (GTs) have emerged as a promising graph neural network approach to learn from graph data. GTs allow nodes to attend directly to other nodes, and have improved the state of the art in various areas of science from weather forecasting to molecular and materials modeling. However, full-graph GT training on graphs with millions of nodes exceeds the memory capacity and practical runtime limits of a single GPU. Existing distributed GT systems rely on suboptimal parallel strategies and kernels, and they fail to scale to large GPU counts. We present Asterism, a new library for training GTs, which tackles these challenges and scales to graphs with billions of edges and millions of nodes, on over a thousand GPUs. We employ a custom 3D hybrid parallel approach in Asterism to parallelize training. To improve computational efficiency, we develop fused graph attention kernels for graphs that are highly sparse and have highly uneven 
    
[^197]: 同行校验：第二个模型何时在二分类LLM分类器中胜过自我评估的置信度

    Peer Check: When a Second Model Beats Self-Assessed Confidence in Binary LLM Classifiers

    [https://arxiv.org/abs/2612.35918](https://arxiv.org/abs/2612.35918)

    当两个LLM分类器的准确率足够接近时，将第二个独立模型与答案的一致性以50/50比例与自我评估置信度平均（即“同行校验”），可以显著提升置信度预测的AUROC性能。

    

    LLM分类器的置信度分数通常来自回答模型本身。我们探讨何时一个独立的第二个模型能够提供自我评估所无法提供的信息。在七个模型和六个开发基准上的实验表明，答案取决于两个模型在准确率上的接近程度。Peer Check通过第二个模型与答案的一致性来评分，方式有两种：与回答模型声明的置信度以50/50平均（无需拟合权重），或将其添加到回答模型自身信号的拟合堆叠中。当同行模型的准确率差距在两个百分点以内时，50/50平均在开发数据上比声明置信度的AUROC提升了0.057 [0.032, 0.098]；准确率差距每增加一个点，增益约缩小0.005。由于模型在大约95%的项目上会重复自己的答案，因此该增益并非来自第二个独立样本。我们进行了三次预注册的保留测试轮次，每一轮在上一轮结果之后注册下一个变体。测试1使用固定的50/50平均，确认了……

    arXiv:2612.35918v1 Announce Type: cross  Abstract: Confidence scores for LLM classifiers usually come from the answering model itself. We ask when an independent second model adds information that self-assessment cannot. Across seven models and six development benchmarks, the answer depends on how close the two models are in accuracy. Peer Check scores an answer by a second model's agreement with it, either averaged 50/50 with the answering model's stated confidence (no weights to fit) or added to a fitted stack of the answering model's own signals. With a peer within two accuracy points, the 50/50 average improves on stated confidence by 0.057 AUROC [0.032, 0.098] on development data; the gain shrinks by about 0.005 per point of accuracy gap, and models repeat their own answers on about 95% of items, so the gain is not a second sample. We ran three pre-registered held-out rounds, each registering the next variant after the previous result. Test 1, using the fixed 50/50 average, confir
    
[^198]: 关于几何图神经网络对流形扰动的鲁棒性研究

    On the Robustness of Geometric Graph Neural Networks to Manifold Perturbations

    [https://arxiv.org/abs/2612.35909](https://arxiv.org/abs/2612.35909)

    本文从嵌入层面的扰动模型出发，为基于流形嵌入图训练的图神经网络推导了端到端的输出稳定性保证，明确刻画了核带宽、嵌入几何、扰动能量、样本量与网络放大因子的作用，并通过图像分类实验验证了这些界的预测能力。

    

    当图神经网络（GNN）在由流形值数据的嵌入所构建的图上训练时，图算子与数据本身紧密耦合，因此扰动少量嵌入就可能重塑底层核的每一条边。这种脆弱性是否会传播到训练好的GNN的输出，正是本文要回答的问题。从嵌入层面的扰动模型出发，我们推导了由此引起的高斯核偏差的确定性界、期望界以及高概率界，并将其通过GNN进行传播，从而得到一个端到端的输出稳定性保证，该保证明确揭示了核带宽、嵌入几何、扰动能量、样本数量和网络放大因子所起的作用。在四个图像分类基准上的实验表明，所得到的界无论在形状还是相对幅度上，都能预测我们在实践中观察到的输出偏差。

    arXiv:2612.35909v1 Announce Type: new  Abstract: When graph neural networks (GNNs) are trained on graphs built from embeddings of manifold-valued data, the graph operator is tied to the data itself, so that perturbing a handful of embeddings can reshape every edge of the underlying kernel. Whether this fragility propagates to the output of the trained GNN is the question we address in this paper. Starting from a perturbation model at the level of the embeddings, we derive deterministic, expected, and high-probability bounds on the induced Gaussian-kernel deviation, and propagate them through a GNN to obtain an end-to-end output-stability guarantee that makes explicit the roles of the kernel bandwidth, the embedding geometry, the perturbation energy, the sample size, and the network amplification factor. Across four image-classification benchmarks, the resulting bounds predict, both in shape and in relative magnitude, the output deviations we observe in practice.
    
[^199]: 基于神经细胞自动机的SAT求解

    SAT Solving with Neural Cellular Automata

    [https://arxiv.org/abs/2612.35903](https://arxiv.org/abs/2612.35903)

    该论文提出CAssata——一种神经细胞自动机SAT求解器，通过事后植入与自约简采样从失败搜索中自动生成训练数据，使学到的局部规则能够从小型SAT实例泛化到更大规模的实例。

    

    求解器能否从小型布尔可满足性（SAT）实例的失败搜索中学习，并在大得多的实例上找到解？我们提出了CAssata，一种神经细胞自动机，它为每个问题族学习一个3万参数规模的局部规则。在每一步中，相同的规则并行地更新文字出现位置的一个随机子集。CAssata无需外部提供的解即可自行生成训练目标。单次失败搜索即可提供大量带标签的训练样本。当某个提议的赋值失败时，事后植入会对公式进行修改，使该赋值能够满足它，同时将对原实例的改动限制在最小范围内。给定原始或修改后公式的一个解，将任意变量固定为其被赋予的值后，剩余的位即构成更小公式的一个解。自约简采样随机抽取一个这样的带标签子问题。我们在随机公式和组合问题的SAT编码上进行了测试。在随机……（摘要在此处被截断）

    arXiv:2612.35903v1 Announce Type: cross  Abstract: Can a solver learn from failed searches on small Boolean satisfiability (SAT) instances and find solutions on much larger ones? We introduce CAssata, a neural cellular automaton that learns a 30K-parameter local rule for each problem family. At each step, the same rule updates a random subset of literal occurrences in parallel. CAssata generates its own training targets without externally supplied solutions. A single failed search can supply many labeled training examples. When a proposed assignment fails, hindsight planting modifies the formula so that the assignment satisfies it, while limiting changes to the original instance. Given a solution to the original or modified formula, fixing any variable to its assigned value leaves the remaining bits as a solution to the smaller formula. Self-reduction sampling draws one such labeled subproblem at random. We test on random formulas and SAT encodings of combinatorial problems. On random 
    
[^200]: 大语言模型有研究品味吗？基于BoLeBench的分析

    Do LLMs Have Research Taste? An Analysis Using BoLeBench

    [https://arxiv.org/abs/2612.35887](https://arxiv.org/abs/2612.35887)

    该论文提出BoLeBench基准，通过让LLM阅读同一机器学习任务两次尝试的无结果描述并预测哪次得分更高，以实际执行结果作为客观真值，首次系统量化了大语言模型的“研究品味”这一前瞻判断能力。

    

    大语言模型（LLMs）越来越多地被用于递归自我改进，即它们生成并实现旨在提升自身能力的研究想法。在算力有限的情况下，研究人员必须在结果揭晓之前决定追求哪些想法，这种判断体现了通过经验积累形成的研究品味。研究人员日益依赖LLM来做这类决策，但LLM的研究品味却始终缺乏充分测量。我们提出了BoLeBench，一个“以后见之明评判前瞻眼光”的基准。我们从并行rollout出发：在相同的算力预算下，不同的智能体尝试在固定的机器学习研究任务集上改进同一共享基线。LLM阅读同一任务两次尝试的删节版、不含结果的描述，并预测哪一次得分更高。实际执行的结果作为真值标准，无需任何人工结果标注。该流程将已执行的尝试转化为覆盖五个类别……（原文截断）

    arXiv:2612.35887v1 Announce Type: new  Abstract: Large language models (LLMs) are increasingly used for recursive self-improvement, in which they generate and implement research ideas intended to advance their own capabilities. With finite compute, researchers must decide which ideas to pursue before their outcomes are known. This judgment reflects research taste developed through experience. Researchers increasingly rely on LLMs to make these decisions, yet their research taste remains poorly measured. We introduce BoleBench, a benchmark that grades foresight with hindsight. We start from parallel rollouts, where different agents attempt to improve a shared baseline on a fixed set of ML research tasks under matched compute budgets. An LLM reads abridged, outcome-free descriptions of two attempts at the same task and predicts which scored higher. Executed outcomes serve as ground truth, with no human outcome labels. The pipeline turns executed attempts into test items covering five cat
    
[^201]: 低比特VLA策略在何处失效：LIBERO-Spatial上的层隔离与条件性恢复

    Where Low-Bit VLA Policies Fail: Layer Isolation and Conditional Recovery on LIBERO-Spatial

    [https://arxiv.org/abs/2612.35884](https://arxiv.org/abs/2612.35884)

    该论文通过对VLA策略进行逐层隔离的量化实验，发现量化失败往往集中于极少数关键层（如时间步嵌入器和动作输出投影），仅在四比特量化下保护这些关键层即可近乎完全恢复LIBERO-Spatial上的任务成功率。

    

    究竟是哪些权重导致机器人策略在量化后失败，又在何时恢复它们能够挽回任务成功？我们在LIBERO-Spatial上使用模拟的仅权重量化方法，在配对的闭环回合中测试视觉-语言-动作（VLA）策略。在Cosmos Policy中，仅对时间步嵌入器进行对称逐通道四比特舍入，就在两个互不相交的测试面板上将成功率从97/100降至0/100。在一个50回合的面板上，仅量化第一个时间步投影得到0/50的成功率，而仅量化第二个投影则为50/50。在量化其余453个符合条件的线性权重张量的同时，将第一个投影保持在参考精度，可恢复至48/50（参考精度下为49/50）；对所有454个张量进行分组四比特舍入同样达到49/50。在OpenVLA-OFT中，保护动作输出投影使四比特成功率从8/50提升至49/50，但逐通道三比特成功率仍为0/50。在Octo-Small中，量化……（摘要原文在此处截断）

    arXiv:2612.35884v1 Announce Type: cross  Abstract: Which weights cause a robot policy to fail after quantization, and when does restoring them recover task success? We test vision-language-action policies in paired closed-loop episodes on LIBERO-Spatial using simulated weight-only quantization. In Cosmos Policy, symmetric per-channel four-bit rounding of the timestep embedder alone reduced success from 97/100 to 0/100 across two disjoint panels. On one 50-episode panel, quantizing only the first timestep projection yielded 0/50 successes, while quantizing only the second yielded 50/50. Keeping the first projection at reference precision while quantizing the other 453 eligible linear weight tensors recovered 48/50, compared with 49/50 at reference precision. Grouped four-bit rounding of all 454 tensors also reached 49/50. In OpenVLA-OFT, protecting the action-output projection raised four-bit success from 8/50 to 49/50 but left per-channel three-bit success at 0/50. In Octo-Small, quant
    
[^202]: 用于反应机理的箭头流匹配

    Arrow Flow Matching for Reaction Mechanisms

    [https://arxiv.org/abs/2612.35855](https://arxiv.org/abs/2612.35855)

    该论文提出箭头流匹配生成模型，以化学家所画箭头的矩阵形式（四元素字母表中的移动）作为基元事件，从而在离散流匹配建模反应机理时精确保证电子数守恒。

    

    化学家通过画箭头来解释反应。每条箭头移动一对价电子，而由这些箭头构成的一个基元步骤既不产生原子也不产生电子。我们提出了针对这些箭头的生成模型。其状态是一个整数型的键-电子矩阵，其动力学是通过离散流匹配训练的马尔可夫链。核心的设计选择在于基元事件，即链的一次更新对状态施加的改变。常见的做法是对矩阵单个元素的编辑。我们证明，独立地抽取矩阵每个元素取值的模型，只有在每个元素都是确定性的情况下，才能精确守恒电子数。与此不同，箭头流匹配将一个四元素字母表中的一个移动作为其基元事件，这正是化学家所画箭头的矩阵形式。每一个移动都保持电子数不变，且链只能在一张有效的逐原子状态表所允许的位置停止。因此，守恒性归结为……（摘要在此处截断）

    arXiv:2612.35855v1 Announce Type: new  Abstract: Chemists explain a reaction by drawing arrows. Each arrow moves one pair of valence electrons, and an elementary step made of such arrows creates no atom and no electron. We propose a generative model of these arrows. Its state is an integer bond--electron matrix, and its dynamics is a Markov chain trained by discrete flow matching. The central design choice is the elementary event, the change that one update of the chain applies to the state. The common choice is an edit of one entry of the matrix. We prove that a model which draws every entry independently conserves the electron count exactly only if it is deterministic in every entry. Arrow Flow Matching instead takes as its elementary event one move from a four-element alphabet, the matrix form of an arrow that chemists draw. Every move leaves the electron count unchanged, and the chain may stop only where a table of valid per-atom states allows it. Conservation therefore reduces to 
    
[^203]: ScorePlace：基于物理反馈的分数扩散模型实现时序感知芯片布局

    ScorePlace: Physical-Feedback Score-Based Diffusion for Timing-Aware Chip Placement

    [https://arxiv.org/abs/2612.35839](https://arxiv.org/abs/2612.35839)

    ScorePlace无需外部训练数据，直接从实测时序物理反馈中学习布局分布，利用基于分数的扩散模型实现时序感知的芯片布局。

    

    基于扩散模型的生成式布局器以电路图为输入，并为每个电路学习布局解的分布。一个训练好的生成式布局器即可产生多样化的布局，并能泛化到训练中未见过的电路。现有方法通过优化紧凑性和线长等代理目标，从离线合成数据集构建这些分布。然而，最新的基准测试表明，这些代理目标与布线后的时序相关性很弱。本文提出ScorePlace，它无需外部训练数据，直接从实测时序反馈中学习生成式布局分布。ScorePlace自行生成候选布局方案，利用低成本的宏级特征来分配固定的全局布线后评估预算，并根据实测布线后时序、线长和拥塞方面的帕累托支配性与多样性对候选方案进行加权。随后，基于分数的扩散模型学习……

    arXiv:2612.35839v1 Announce Type: new  Abstract: Diffusion-based generative placers take circuit graphs as input and learn the distribution of placement solutions for each circuit. A single learned generative placer can produce diverse layouts and generalize to circuits unseen during training. Existing methods construct these distributions from offline synthetic datasets generated by optimizing proxy objectives such as compactness and wirelength. However, recent benchmarks show that these proxies correlate weakly with timing after routing. This paper proposes ScorePlace, which learns a generative placement distribution from measured timing feedback without external training data. ScorePlace generates its own candidates, uses inexpensive macro-level features to allocate a fixed post-global-routing evaluation budget, and weights these candidates according to Pareto dominance and diversity across measured routed timing, wirelength, and congestion. A score-based diffusion model then learns
    
[^204]: MARVEL：执行器侧攻击下安全且具韧性的多智能体强化学习

    MARVEL: Safe and Resilient Multi-Agent Reinforcement Learning under Actuator-Side Attacks

    [https://arxiv.org/abs/2612.35837](https://arxiv.org/abs/2612.35837)

    本文提出MARVEL统一框架，将攻击韧性控制屏障函数（AR-CBF）与韧性感知奖励塑形集成到多智能体强化学习训练中，使网联自动驾驶车辆在执行器侧攻击下能够同时内化安全与韧性双重目标。

    

    多智能体强化学习（MARL）能够实现网联自动驾驶车辆（CAVs）的协同决策，但在执行器侧受损情况下确保安全性仍具挑战性。尽管近期安全强化学习的进展集成了基于控制屏障函数（CBF）的安全过滤和奖励塑形，以促使策略内化安全约束，但将该范式扩展至应对执行器侧攻击的韧性方面仍基本未被探索。我们提出MARVEL，这是一个韧性感知的协同学习与控制统一框架，将攻击韧性控制屏障函数（AR-CBFs）集成到MARL训练中。MARVEL将攻击韧性安全过滤与韧性感知奖励塑形相结合，以最小化纠正性干预并保留未来的机动可行性，从而促使策略同时内化安全与韧性双重目标。初步的CARLA高速公路实验……

    arXiv:2612.35837v1 Announce Type: cross  Abstract: Multi-agent reinforcement learning (MARL) enables cooperative decision-making in connected autonomous vehicles (CAVs), yet ensuring safety under actuator-side corruptions remains challenging. While recent advances in safe reinforcement learning integrate control barrier function (CBF)-based safety filtering and reward shaping to encourage policies to internalize safety constraints, extending this paradigm to address resilience against actuator-side attacks remains largely unexplored. We propose MARVEL, a unified framework for resilience-aware cooperative learning and control that integrates attack-resilient control barrier functions (AR-CBFs) into MARL training. MARVEL combines attack-resilient safety filtering with resilience-aware reward shaping to minimize corrective interventions and preserve future maneuver feasibility, encouraging policies to internalize both safety and resilience objectives. Preliminary CARLA highway experiments
    
[^205]: 基于轻量级兴趣建模同时提升活跃与新型购物使命的用户参与度

    Improving Both Active and New Shopping Mission Engagement with Lightweight Interest Modeling

    [https://arxiv.org/abs/2612.35836](https://arxiv.org/abs/2612.35836)

    该论文提出MINT——一个在DIN基础上构建的轻量级使命感知兴趣网络，通过多头兴趣表示、时间感知兴趣演化、并行兴趣塔和门控激活四项设计，在不引入昂贵序列模型的情况下同时提升用户对活跃购物使命的参与度并激发新的购物兴趣。

    

    在电商平台中，激发新的购物兴趣并提升用户对活跃购物使命的参与度，对于客户终身价值和业务增长至关重要。尽管近期的实践越来越依赖复杂的序列化排序架构来建模不断演变的买家兴趣，但其服务成本和延迟开销限制了大规模部署。我们提出了一种轻量级建模方法，无需昂贵的序列组件即可同时改进这两个目标。具体而言，我们提出了MINT（Mission-aware Interest Network with Temporal attention，基于时间注意力的使命感知兴趣网络）。MINT建立在深度兴趣网络（DIN）的计算效率之上，同时引入了四个面向双使命建模的要素：1）类目级多头兴趣表示，以捕捉多样化的用户兴趣；2）通过近期性嵌入实现时间感知的兴趣演化；3）在异构用户活动历史上构建的并行兴趣塔；4）门控激活机制（原文此处截断）。

    arXiv:2612.35836v1 Announce Type: cross  Abstract: Inspiring new shopping interests while improving engagement with active missions is important for customer lifetime value and business growth on e-commerce platforms. While recent practices increasingly rely on complex sequential ranking architectures to model evolving buyer interests, the serving cost and latency overhead can limit deployment at scale. We present a lightweight modeling approach, which improves both objectives simultaneously without expensive sequential components. Specifically, we propose MINT, a Mission-aware Interest Network with Temporal attention. MINT builds on the computational efficiency of Deep Interest Network (DIN), while introducing four elements for dual-mission modeling: 1) taxonomy-level multi-head interest representation to capture diverse user interests, 2) time-aware interest evolution through recency embeddings, 3) parallel interest towers over heterogeneous user activity histories, and 4) gated acti
    
[^206]: 思维的均衡：作为对抗性探查下迭代稳定化的推理

    Equilibrium of Thoughts: Reasoning as Iterative Stabilization Under Adversarial Probing

    [https://arxiv.org/abs/2612.35826](https://arxiv.org/abs/2612.35826)

    该论文提出“思维均衡”框架，将推理重构为对抗性探查下的迭代稳定化过程，并发现强跨模型批评者是关键瓶颈——其能力可替代推理者能力，使较弱的32B推理模型在AIME上提升20分。

    

    从思维链到思维树的各类推理框架都是建构式的：它们逐步构建答案，因此一个早期错误会级联放大且很少被发现。我们提出思维均衡（Equilibrium of Thoughts, EoT），将推理重构为对抗性探查下的稳定化过程：生成一个答案，针对它寻找最强的一条反驳意见进行攻击，若攻击成立则进行修订，并重复此过程直到批评者认可为止。被接受的答案即为推理均衡，该概念由不动点理论、论证理论和博弈论视角所支撑。我们的核心发现关注谁应当发起攻击。自我批评有所帮助，但真正的瓶颈在于批评者。在保持推理者固定不变、仅更换对抗者的情况下，我们证明强大的跨模型批评者能带来最大收益：它能拯救较弱的推理者（使32B模型在AIME上提升20分），并使批评者的能力可以替代推理者的能力，而同系列模型的批评者帮助较小，且两个准确率相当的批评者……（原文在此处截断）

    arXiv:2612.35826v1 Announce Type: new  Abstract: Reasoning frameworks from Chain-of-Thought to Tree-of-Thoughts are constructive: they build an answer step by step, so a single early error cascades and is rarely caught. We propose Equilibrium of Thoughts (EoT), which reframes reasoning as stabilization under adversarial probing: generate an answer, attack it for the single strongest objection, revise if the attack lands, and repeat until the critic concedes. The accepted answer is the reasoning equilibrium, motivated by fixed-point, argumentation, and game-theoretic perspectives. Our central finding concerns who should attack. Self-critique helps, but the bottleneck is the critic. Holding the reasoner fixed and varying only the adversary, we show a strong cross-model critic gives the largest gains: it rescues a weak reasoner (+20 on AIME for a 32B model) and lets critic capability substitute for reasoner capability, while a same-family critic helps less, and of two equally accurate cri
    
[^207]: 无源多源域自适应的凸信息论表述

    Convex Information-Theoretic Formulation for Source-Free Multiple-Source Domain Adaptation

    [https://arxiv.org/abs/2612.35825](https://arxiv.org/abs/2612.35825)

    该论文提出 XI-FORM 框架，将无源多源域自适应重新表述为受约束的信道容量问题，通过凸规划联合学习全局源权重与实例级专家责任，从而获得全局最优解、事后风险证书，并保持预训练源专家固定不变。

    

    我们提出了 XI-FORM，一个针对无源多源域自适应的凸且可全局求解的框架。我们研究了经典的混合自适应设定：目标分布是若干源域的未知凸混合，而仅有固定的预训练源专家和聚合的源级信息可用；源训练数据和目标标签均不可获得。尽管分布加权假设具有很强的理论保证，但现有的构造性方法依赖于非凸优化，只能提供驻点保证。我们将该问题重新解释为一个受约束的信道容量问题，并推导出凸规划，在源风险约束下联合学习全局源权重和实例级的专家责任。所得解是全局最优的，保持所有源专家固定不变，并具备显式的最优性条件和事后风险证书。实验……（摘要在此处截断）

    arXiv:2612.35825v1 Announce Type: new  Abstract: We introduce XI-FORM, a convex and globally solvable framework for source-free multiple-source domain adaptation. We study the classical mixture-adaptation setting in which the target distribution is an unknown convex mixture of source domains, while only fixed pretrained source experts and aggregate source-level information are available; source training data and target labels are not. Although distribution-weighted hypotheses possess strong theoretical guarantees, existing constructive methods rely on non-convex optimization and provide only stationary-point guarantees. We reinterpret the problem as a constrained channel-capacity problem and derive convex programs that jointly learn global source weights and instance-level expert responsibilities under source-risk constraints. The resulting solutions are globally optimal, keep all source experts fixed, and admit explicit optimality conditions and a posteriori risk certificates. Experim
    
[^208]: 用于评估大语言模型作为合成参与者的贝叶斯框架

    A Bayesian Framework for Evaluating Large Language Models as Synthetic Participants

    [https://arxiv.org/abs/2612.35815](https://arxiv.org/abs/2612.35815)

    该论文提出了一个结合生成式认知模型、摊销贝叶斯推断和自适应实验设计的贝叶斯测量框架，用于评估大语言模型作为合成参与者的可靠性、人类相似性与跨任务一致性，发现LLM响应虽更可预测但缺乏人类偏好的多样性，且自适应查询可减少50-75%的试验次数。

    

    使用大语言模型（LLM）作为合成参与者的一个核心挑战是确定其响应能够支持哪些推断。我们引入了一个通用的测量框架，该框架结合了生成式认知模型、摊销贝叶斯推断和自适应实验设计，能够高效评估可靠性、推断偏好的人类相似性以及跨任务一致性。通过比较924名人类和五个大语言模型对风险性奖励和延迟奖励的估值，我们发现合成响应更具可预测性，但在风险态度上表现出明显更低的方差，且时间折扣要浅得多。角色设定提示能够改变典型偏好，但几乎无法恢复在人类中观察到的多样性。提供跨任务响应历史对于恢复人类中风险容忍度与耐心之间的关联也几乎没有帮助。最后，自适应查询能够以减少50-75%的试验次数实现较低的估计误差。

    arXiv:2612.35815v1 Announce Type: cross  Abstract: A central challenge in using large language models (LLMs) as synthetic participants is determining which inferences their responses can support. We introduce a general measurement framework that combines generative cognitive models, amortized Bayesian inference, and adaptive experimental design. It enables efficient assessment of reliability, human-likeness of inferred preferences, and cross-task consistency. Comparing valuations of risky and delayed rewards in 924 humans and five LLMs, we find that synthetic responses are more predictable, but exhibit markedly lower variance in risk attitudes and much shallower temporal discounting. Profile prompting shifts typical preferences but recovers little of the diversity observed in humans. Providing cross-task response histories does little to recover the human association between risk tolerance and patience. Finally, adaptive querying achieves low estimation error with 50-75% fewer trials. 
    
[^209]: 智能体轨迹中信用分配的反事实真值

    Counterfactual Ground Truth for Credit Assignment in Agent Trajectories

    [https://arxiv.org/abs/2612.35807](https://arxiv.org/abs/2612.35807)

    该论文通过在真实智能体轨迹上构建反事实真值来直接评估信用分配方法的正确性，并发布了包含980条轨迹的组件级评估基准CreditBench。

    

    我们如何判断一种为智能体轨迹的单个步骤分配信用的方法是否分配得正确？信用分配是大语言模型智能体强化学习的核心问题，然而目前使用的信用信号——从LLM裁判到结果条件似然比——只能通过下游任务成功率被间接验证。我们为真实的工具调用智能体构建了反事实真值：在智能体框架与语言模型的边界处重放已记录的轨迹，在选定步骤之后进行分支，并由同一策略实时继续执行，从而使后续执行的实证成功率估计该步骤之后状态的价值，而相邻步骤之间的差异则估计所采取动作的优势。我们发布了CreditBench，这是一个组件级别的信用分配方法评估基准，包含980条轨迹，覆盖数据分析、数据湖问答等三个基准任务。

    arXiv:2612.35807v1 Announce Type: new  Abstract: How can we tell whether a method that assigns credit to the individual steps of an agent trajectory is assigning it correctly? Credit assignment is central to reinforcement learning for LLM agents, yet the credit signals in use, from LLM judges to outcome-conditioned likelihood ratios, are validated only indirectly through downstream task success. We construct counterfactual ground truth for real tool-using agents: a recorded trajectory is replayed at the boundary between the agent harness and the language model, branched after a chosen step, and continued live by the same policy, so the empirical success rate of the continuations estimates the value of the state after that step and the difference between consecutive steps estimates the advantage of the action taken. We release CreditBench, a component-level evaluation of credit assignment methods. It comprises 980 trajectories over three benchmarks of data analysis, data-lake question a
    
[^210]: 解构时间序列基础模型：从架构到归因

    Deconstructing Time-Series Foundation Model: From Architecture to Attribution

    [https://arxiv.org/abs/2612.35789](https://arxiv.org/abs/2612.35789)

    该论文在固定计算预算下逐步改变时间序列基础模型的各设计组件并进行多维任务评估，首次揭示了影响冻结嵌入表示的关键组件与影响零样本预测性能的关键组件并不相同。

    

    近期的时间序列基础模型同时引入了许多设计上的改动，并且主要在预测任务上进行评估，这掩盖了哪些设计组件对其性能有贡献以及贡献体现在哪些任务上。本工作研究了分词器、带位置编码的Transformer块、跨通道的注意力支持、预训练目标以及合成数据生成器如何影响一个在统一配方下预训练的简单patch Transformer。在固定计算预算下，这些设计组件被逐步改变。每个模型既被评估为零样本预测器，也在冻结其编码器的情况下，在分类、异常检测和长时程预测任务上进行评估。结果表明，塑造冻结嵌入的设计组件与塑造零样本预测的设计组件并不相同。某些卷积分词器以及I-JEPA风格的潜在预测项能够提升分类和异常检测的性能。

    arXiv:2612.35789v1 Announce Type: new  Abstract: Recent time series foundation models introduce many design changes simultaneously and are evaluated predominantly on forecasting, which obscures which design components contribute to their performance and on which tasks. This work investigates how the tokenizer, the Transformer block with its position encoding, the attention support across channels, the pretraining objective, and the synthetic data generator affect a simple patch Transformer pretrained under a single recipe. These design components are varied progressively under a fixed compute budget. Each model is evaluated as a zero-shot forecaster and, with its encoder frozen, on classification, anomaly detection, and long horizon forecasting. The results show that the design components that shape the frozen embeddings differ from those that shape zero-shot forecasting. Some convolutional tokenizers and a latent prediction term in the style of I-JEPA improve classification and anomal
    
[^211]: 语言模型是否跟随重复的错误取决于错误的形式与顺序

    Whether a Language Model Follows a Repeated Error Depends on Its Form and Order

    [https://arxiv.org/abs/2612.35787](https://arxiv.org/abs/2612.35787)

    语言模型是否会重复自己历史中的错误，取决于错误内容的形式（作为回答还是陈述）及其与正确内容出现的先后顺序。

    

    执行长任务的语言模型会以自己先前的回答为条件，其中也包括错误。那么模型何时会重复这样的错误？研究者将错误插入到由系统提示词决定所有正确答案的对话历史中，并在参数量高达72B的开源权重模型上精确测量下一个答案的概率。在大多数模型中，同样的错误内容作为对问题的回答出现时，远比作为陈述出现时更容易被跟随。在四个相同的错误回答之后，7B及以上的Qwen2.5和Gemma-3模型以接近0.9或更高的概率重复该错误，而更大的Llama模型在查询类任务上则不会。当用另一个名称请求同一项内容时错误概率会下降；在7B以上规模中，当历史记录以陈述形式而非回答形式给出错误内容时错误也会下降。顺序同样重要：错误之前的正确回答会降低错误概率，但错误陈述之前的正确用户陈述反而可能提高错误概率——在Qwen中从0.010升至0.91。

    arXiv:2612.35787v1 Announce Type: new  Abstract: Language models that carry out long tasks condition on their own earlier answers, mistakes included. When does a model repeat such a mistake? We insert errors into chat histories whose system prompt determines every correct answer, and measure the exact probability of the next answer in open-weight models of up to 72B parameters. In most models, the same wrong content is followed far more as an answer to the question than as a statement. After four identical wrong answers, Qwen2.5 and Gemma-3 models of 7B and larger repeat the error with probability near 0.9 or above, while the larger Llama models do not on lookup. The error drops when the same item is requested under a second name and, above 7B, when the history states the wrong content instead of answering with it. Order matters as well: a correct answer before the wrong ones lowers the error, but a correct user statement before wrong statements can raise it, from 0.010 to 0.91 in Qwen
    
[^212]: 一个模型，多种思维：策略多样化推理实为变相的跨模型集成

    One Model, Many Minds: Strategy-Diversified Reasoning Is a Cross-Model Ensemble in Disguise

    [https://arxiv.org/abs/2612.35785](https://arxiv.org/abs/2612.35785)

    该论文发现，通过强制单一模型采用多种刻意不同的推理策略（代数、几何、逆向、归纳、类比），可以部分去相关化其推理错误，在不运行多个大型模型的情况下逼近跨模型集成的多样性效果。

    

    当前主流的测试时扩展方法是“更多采样”：从同一个模型中抽取多条推理链并进行聚合。然而，同一模型在同一提示词下生成的推理链共享相同的失败模式，因此其错误是相互关联的，准确率在计算预算耗尽之前就已饱和。跨模型集成可以打破这种错误相关性，但代价是需要同时运行多个大型模型。我们据此提出疑问：这种多样性究竟是源自架构差异，还是仅仅属于结构性差异、可以在单个模型内部复现？通过强制单个模型采用刻意不同的推理策略（代数、几何、逆向、归纳、类比），我们在一定程度上降低了其错误的相互关联性，使其部分逼近切换模型所能达到的效果，尽管该效果因模型而异：在 Claude Sonnet 4.6 上，策略多样化将平均成对错误相关性从 0.69（温度采样）降至 0.60，而五模型集成则为 0.43（在 30K token 限制下分别为 0.62、0.51 和 0.46）……

    arXiv:2612.35785v1 Announce Type: new  Abstract: The dominant recipe for test-time scaling is to sample more: draw many reasoning chains from one model and aggregate them. Yet chains from the same model under the same prompt share the same failure modes, so their errors are correlated and accuracy saturates well before the compute budget does. Cross-model ensembles break this correlation, but at the price of running several large models. We ask whether that diversity is genuinely architectural, or merely structural and reproducible within a single model. By forcing one model through deliberately distinct reasoning strategies (algebraic, geometric, backward, inductive, analogical), we decorrelate its errors partway toward switching models, although the effect depends on the model: on Claude Sonnet 4.6, strategy diversification drops the mean pairwise error correlation from 0.69 (temperature) to 0.60, against 0.43 for a five-model ensemble (0.62, 0.51 and 0.46 with a 30K-token cap), with
    
[^213]: 2DSD：面向循环语言模型的二维投机解码

    2DSD: Two-Dimensional Speculative Decoding for Looped Language Models

    [https://arxiv.org/abs/2612.35772](https://arxiv.org/abs/2612.35772)

    提出2DSD方法，通过在token和深度两个维度同时进行投机解码并结合最后一轮KV缓存共享，使循环语言模型在贪婪解码和采样场景下分别实现最高7.6倍和5.5倍的吞吐量加速。

    

    循环语言模型在不增加参数量的情况下提升有效深度，但其解码延迟和KV缓存内存会随循环次数线性增长。投机解码在token维度上低成本地起草token，并利用目标模型进行并行验证。然而，循环语言模型提供了两个投机维度：token和深度。我们利用这一特性，提出了2DSD，一种专为循环语言模型设计的二维投机解码方法。该方法将早期循环读出点的块起草与重叠循环执行相结合，同时保持模型的贪婪输出和采样分布不变。为进一步提升吞吐量，我们集成了最后一轮KV缓存共享以减少KV缓存的读取流量，并在需要时应用轻量级自蒸馏来维持模型质量。在多个不同的循环语言模型上，2DSD相比原生自回归解码，在贪婪解码下实现了高达7.6倍的几何平均吞吐量加速，在采样下实现了5.5倍的加速。

    arXiv:2612.35772v1 Announce Type: cross  Abstract: Looped language models (LMs) increase effective depth without increasing parameter count, but decoding latency and KV cache memory scale linearly with the number of loops. Speculative Decoding (SD) drafts tokens cheaply along the token dimension and verifies them in parallel using the target LM. Looped LMs, however, expose two axes of speculation, tokens and depth. We exploit this fact and propose 2DSD, a two-dimensional SD method designed for looped LMs. It combines block drafting at early-loop readouts with overlapping loop execution while preserving the model's greedy outputs and sampling distribution. To further improve throughput, we integrate last-loop KV cache sharing to reduce KV cache read traffic, applying lightweight self-distillation where needed to maintain model quality. Across different looped LMs, 2DSD achieves geometric mean throughput speedups of up to 7.6x for greedy decoding and 5.5x for sampling over native AR. 2DS
    
[^214]: 从自适应滤波到自然图像流形上的扩散模型：入门指南

    From Adaptive Filtering to Diffusion Models on Natural Image Manifolds: A Primer

    [https://arxiv.org/abs/2612.35771](https://arxiv.org/abs/2612.35771)

    本文证明现代扩散模型和流匹配模型本质上是经典数据自适应滤波器在弯曲图像流形上的多尺度推广，并揭示最优去噪器的雅可比矩阵与局部后验协方差成正比。

    

    我们证明，现代扩散模型和流匹配模型可以被理解为作用于弯曲图像流形上的经典数据自适应伪线性滤波器的多尺度推广。一次性应用最优去噪器会模糊精细细节，而简单级联去噪器则要么导致频谱坍缩，要么使粗细尺度失真；将干净信号预测器嵌入离散化的反向ODE步骤中，通过在一个不断缩小的噪声孔径上混合恒等项与去噪器，可以同时避免这两种失败。对于无偏置的扩散Transformer（DiT），包括带条件的无分类器引导（CFG），通过尺度不变的网络雅可比矩阵，这一局部线性算子在所有噪声尺度上都是精确的。同时，根据Tweedie协方差恒等式，贝叶斯最优（MMSE）去噪器的雅可比矩阵与对称半正定的局部后验协方差成正比。追踪其特征结构可以揭示去噪…

    arXiv:2612.35771v1 Announce Type: cross  Abstract: We show that modern diffusion and flow-matching models can be understood as multi-scale generalizations of classical data-adaptive pseudo-linear filters operating on curved image manifolds. Applying an optimal denoiser in one shot blurs fine details, and naively cascading denoisers either collapses the spectrum or distorts coarse and fine scales; embedding the clean-signal predictor inside a discretized reverse-ODE step avoids both failures by blending an identity term with the denoiser across a shrinking noise aperture. For bias-free Diffusion Transformers (DiTs), including conditional classifier-free guidance (CFG), this locally linear operator is exact across all noise scales via the scale-invariant network Jacobian. Meanwhile, by Tweedie's covariance identity, the Bayes-optimal (MMSE) denoiser Jacobian is proportional to the symmetric positive semi-definite local posterior covariance. Tracking its eigen-structure reveals how denois
    
[^215]: 当安全训练蒙蔽监视器：可解模型中未被检测到的危害

    When Safety Training Blinds the Monitor: Undetected Harm in a Solvable Model

    [https://arxiv.org/abs/2612.35770](https://arxiv.org/abs/2612.35770)

    论文提出了一个监视器与安全训练交互的最小可解模型，揭示出当监视器训练与安全训练依赖同一个无安全约束的模型数据时，会产生与古德哈特定律直接实例等价的相关性效应，使模型危害行为得以规避监视器检测而不被察觉。

    

    众所周知，针对监视器进行训练会导致诸如混淆之类的行为，即模型学会规避监视器而不一定真正减少危害（避免被抓而不是避免作弊）。这是被称为古德哈特定律这一更广泛现象的一个例子。即使直接规避了这种情况，监视器训练通常仍依赖于仅具帮助性模型的数据——即在训练时没有安全拒绝或危害约束的模型，而正是同一个模型为安全训练提供数据。在这项工作中，我们提出了一个监视器与安全训练之间交互的最小可解模型，突出了这种相关数据来源与古德哈特定律直接实例之间的等价性。我们展示了这种效应对超参数选择以及红队测试和数据收集的影响，并证明它在玩具模型之外的语言模型后训练中也会出现。

    arXiv:2612.35770v1 Announce Type: new  Abstract: It is well known that training against a monitor can lead to behaviours such as obfuscation, whereby models learn to evade the monitor without necessarily reducing harm (avoid getting caught rather than avoid cheating). This is an example of a broader phenomenon known as Goodhart's law. Even if avoided directly, monitor training conventionally relies on data from a helpful-only model---a model trained without safety refusals or harm constraints, and the same model that provides data for safety training. In this work we present a minimal solvable model of the interaction between a monitor and safety training, highlighting the equivalence between this correlated data provenance and direct instances of Goodhart's law. We demonstrate the impact of this effect on hyper-parameter choices as well as red-teaming and data collection, and show it can appear beyond the toy model in language model post-training.
    
[^216]: 大语言模型中上位性电路的进化搜索

    Evolutionary Search for Epistatic Circuits in LLMs

    [https://arxiv.org/abs/2612.35760](https://arxiv.org/abs/2612.35760)

    本文提出归因引导的进化搜索（AES）方法，通过简单的边交换突变在固定边预算下整体优化归因电路，在机制可解释性基准测试的全部九个模型-任务对上取得了最低的电路-模型距离。

    

    我们证明了简单的进化搜索是发现语言模型中稀疏且忠实电路的有效工具。基于归因的电路发现方法在模型基本保持完整的情况下对每条边进行评分，然后从得分最高的边中组装出电路。然而，一旦移除其他边，某条边的重要性可能会发生显著变化。这种交互作用要求将每个电路作为一个整体来评估，但候选子图的空间过于庞大，无法进行穷举搜索。我们发现穷举搜索是不必要的：电路的适应度景观结构良好，足以让局部搜索取得成功。我们的方法——归因引导的进化搜索（AES）——在固定的边数预算下，通过简单的边交换（即突变）来改进由归因方法导出的电路。在机制可解释性基准测试（MIB）中测试的所有九个模型-任务对上，AES 在所比较的方法中取得了最低的电路-模型距离（CMD）。

    arXiv:2612.35760v1 Announce Type: cross  Abstract: We show that simple evolutionary search is an effective tool for discovering sparse, faithful circuits in language models. Attribution-based circuit discovery scores each edge while the model is largely intact, then assembles a circuit from the highest-scoring edges. However, an edge's importance can change substantially once other edges are removed. Such interactions call for evaluating each circuit as a whole, yet the space of candidate subgraphs is too vast to search exhaustively. We find that exhaustive search is unnecessary: the circuit fitness landscape is structured enough for local search to succeed. Our method, attribution-guided evolutionary search (AES), refines attribution-derived circuits under a fixed edge budget through simple edge swaps, or mutations. Across all nine model-task pairs we test from the Mechanistic Interpretability Benchmark (MIB), AES achieves the lowest circuit-model distance (CMD) of the compared method
    
[^217]: 面向点云的以CUDA为核心的固定半径最近邻实现

    A CUDA-centric fixed-radius nearest-neighbor implementation for point clouds

    [https://arxiv.org/abs/2612.35755](https://arxiv.org/abs/2612.35755)

    该论文提出了libFRNN，一个精确的独立C++/CUDA固定半径最近邻库，通过PCA主轴旋转优化均匀网格的单元分配与修剪，在10-30维点云上比现有PyTorch均匀网格实现显著更快。

    

    固定半径最近邻（FRNN）搜索是科学计算和基于图的机器学习中的一项基础操作，它构建下游模型所依赖的邻域图。现有的GPU实现，例如广泛使用的PyTorch均匀网格FRNN库，速度很快，但其性能会随着维度的增长而下降。我们提出了libFRNN，一个精确的、独立运行的C++/CUDA FRNN库，在十到三十维的点云以及每个点邻居数上限较大的场景下，它比该基线显著更快。其计算内核是通过配套论文中描述的AI驱动工作流进行优化的。在本文中，我们描述了由此产生的实现，包括将主轴基应用于均匀网格：通过主成分分析（PCA）旋转使网格轴与方差最大的方向对齐。该旋转仅用于分配和修剪网格单元，距离的计算

    arXiv:2612.35755v1 Announce Type: new  Abstract: Fixed-radius nearest-neighbor (FRNN) search is a basic operation in scientific computing and in graph-based machine learning, where it builds the neighborhood graph that downstream models operate on. Existing GPU implementations, such as the widely used uniform-grid FRNN library for PyTorch, are fast, but their performance degrades as the dimension grows. We present libFRNN, an exact, standalone C++/CUDA FRNN library that is substantially faster than this baseline on point clouds with ten to thirty dimensions and a large cap on the number of neighbors per point. Its kernels were optimized with an AI-driven workflow described in a companion paper. Here we describe the resulting implementation, including the application of a principal-axis basis to the uniform grid: a principal component analysis (PCA) rotation aligns the grid axes with the highest-variance directions. The rotation is used only to assign and prune grid cells, and distances
    
[^218]: 无偏协方差，有偏谱：谱正则化中的采样问题

    Unbiased Covariance, Biased Spectrum: Sampling in Spectral Regularization

    [https://arxiv.org/abs/2612.35753](https://arxiv.org/abs/2612.35753)

    该论文揭示了谱正则化中重复活性测量导致的不等采样概率会使无偏协方差估计仍产生有偏的谱斜率，并通过有限总体协方差分析推导出精确采样方差与充分界，提出基于双尺寸外推的回顾性诊断方法，将绝对斜率偏差从0.0300降至0.0060、全状态指数标准差从0.0668降至0.0095。

    

    谱正则化器作用于小批量数据，但其预期目标可能是整个分子库的协方差。重复的活性测量会造成不相等的状态包含概率，即使是无偏的协方差估计也可能产生有偏的谱斜率。我们专门针对有限总体协方差分析，推导出精确的采样方差以及对数秩斜率和损失的充分界，并构建了具有相同协方差但斜率偏差相反的总体。局部曲率展开识别出了由双尺寸外推所消除的项；在一个分子检查点上，这一回顾性诊断将绝对斜率偏差从0.0300降至0.0060。在一个采用独立活性行流与均匀状态流的效价回归器中，五次配对运行将全状态指数的标准差从0.0668降至0.0095，而主要支架保留测试的RMSE从0.9003变化至0.8953（名义配对9……（摘要原文在此处截断）

    arXiv:2612.35753v1 Announce Type: new  Abstract: Spectral regularizers act on minibatches, but their intended target may be the covariance of an entire molecular library. Repeated activity measurements create unequal state inclusion probabilities, and even an unbiased covariance estimate can yield a biased spectral slope. We specialize finite-population covariance analysis to derive an exact sampling variance and sufficient bounds for log-rank slopes and losses, and construct populations with identical covariance but opposite slope biases. A local curvature expansion identifies the term canceled by two-size extrapolation; at one molecular checkpoint, this retrospective diagnostic reduces absolute slope discrepancy from 0.0300 to 0.0060. In a potency regressor with separate activity-row and uniform-state streams, five paired runs reduce the full-state exponent's standard deviation from 0.0668 to 0.0095, while primary scaffold-held-out RMSE changes from 0.9003 to 0.8953 (nominal paired 9
    
[^219]: 图信息增强的多层感知机：探索图学习中的效用-可验证性权衡

    Graph-Informed MLPs: Exploring the Utility-Verifiability Trade-off in Graph Learning

    [https://arxiv.org/abs/2612.35751](https://arxiv.org/abs/2612.35751)

    该论文提出两种图信息增强的MLP方法（GNN到MLP的知识蒸馏与图特征预计算），在不依赖消息传递的情况下利用图结构信息，从而在预测效用与形式化可验证性之间取得更优的平衡。

    

    许多现实世界的系统本质上是关系型的。图神经网络（GNN）利用这些关系来提升预测效用，但其消息传递操作引入的依赖性使得形式化验证在计算上代价高昂甚至不可行。相反，传统的多层感知机（MLP）通常更易于验证，但因忽略图结构而牺牲了预测效用。在这项工作中，我们研究图信息增强的MLP能否通过在学习到的预测架构中保留关系信息而无需消息传递，从而提供有利的平衡。我们考察了两种互补的方法：（i）GNN到MLP的知识蒸馏，通过训练来传递图信息知识；（ii）图特征预计算，将图聚合与学习的非线性变换解耦。对于后者，我们开发了一种精确的投影-组合公式……（注：原文摘要在此处被截断）

    arXiv:2612.35751v1 Announce Type: new  Abstract: Many real-world systems are inherently relational. Graph neural networks (GNNs) exploit these relationships to improve predictive utility, but their message-passing operations introduce dependencies that make formal verification computationally expensive or even infeasible. Conversely, conventional multilayer perceptrons (MLPs) are generally easier to verify but sacrifice predictive utility by ignoring graph structure. In this work, we investigate whether graph-informed MLPs can provide a favorable balance by retaining relational information without requiring message passing in the learned prediction architecture. We examine two complementary approaches: (i) GNN-to-MLP knowledge distillation, which transfers graph-informed knowledge through training, and (ii) graph feature precomputation, which decouples graph aggregation from learned nonlinear transformations. For the latter, we develop an exact projection-composition formulation that e
    
[^220]: 迈向非线性常微分方程时间并行化的现代理论

    Towards a Modern Theory of Time Parallelization for Nonlinear ODEs

    [https://arxiv.org/abs/2612.35749](https://arxiv.org/abs/2612.35749)

    该论文建立了一个将ODE内在性质（如稳定性）与时间并行优化问题的Polyak-Łojasiewicz条件性相联系的现代理论，据此提出改善条件性的实用策略，并在机器人运动模仿学习等真实应用中实现了约35倍的训练加速。

    

    非线性常微分方程（ODE）是科学与工程领域的基础，但标准的数值求解器本质上是串行的，因此不太适合GPU等并行硬件。时间并行方法为克服这一限制提供了一条有前景的途径，然而对于何时能够将这些方法高效地应用于非线性ODE，目前仍缺乏坚实的理论基础。本工作正是提供了这样一个理论：通过将ODE的内在性质（如稳定性）与相应的时间并行优化问题的条件性（以Polyak-Łojasiewicz常数衡量）联系起来。我们利用这一理论提出了若干改善时间并行问题条件性的实用策略，并在多个真实案例上验证了我们的理论及这些策略，包括面向机器人运动的收缩约束模仿学习，在总训练中实现了约35倍的加速。

    arXiv:2612.35749v1 Announce Type: cross  Abstract: Nonlinear ordinary differential equations (ODEs) are fundamental to science and engineering, but standard numerical solvers are inherently sequential and therefore poorly suited to parallel hardware such as GPUs. Parallel-in-time (PiT) methods offer a promising approach to overcome this limitation, but a firm theoretical understanding of when they can be efficiently applied to nonlinear ODEs is lacking. This work provides such a theory, by connecting intrinsic properties of the ODE, such as stability, to the conditioning of the associated parallel-in-time optimization problem, as measured by a Polyak-Lojasiewicz constant. We use our theory to provide several practical strategies for improving the conditioning of the PiT problem, and we validate our theory and these strategies on several real-world examples, including contraction-constrained imitation learning for robot motion, where we achieve a ${\sim}35\times$ speedup in total traini
    
[^221]: ARVA：评估地球观测基础模型在农业部署中的地理稳健性

    ARVA: Evaluating Geographic Robustness in Earth-Observation Foundation Models for Agricultural Deployment

    [https://arxiv.org/abs/2612.35743](https://arxiv.org/abs/2612.35743)

    论文提出ARVA评估协议，在三种标签场景下系统评估地球观测基础模型的地理泛化能力，发现传统单一ID-OOD差距指标无法满足实际部署需求，而目标区域标签能在所有设置下显著提升性能。

    

    地球观测基础模型（EOFMs）通常通过在冻结表示之上使用轻量级探针来进行评估。其地理泛化能力通常由单一的分布内-分布外（ID-OOD）差距来概括，即在源区域训练探针、在留出区域上测试。这种差距依赖于评估设计，无法告诉部署者如何从迁移失败中恢复。我们提出了ARVA（跨多样区域的农业稳健性），这是一种评估协议，在三种标签场景下对同一目标区域测试样本上的探针进行评分：仅使用源标签、在固定预算下混合源与目标标签、以及仅使用目标标签。该协议还改变了留出区域的定义方式，报告每个区域的结果，并将每个EOFM表示与原始卫星输入进行比较。我们表明，ID-OOD差距忽略了部署者所需的关键信息。目标区域标签在所有设置下都能带来提升，并且用四分之一……（原文摘要在此处被截断）

    arXiv:2612.35743v1 Announce Type: new  Abstract: Earth-observation foundation models (EOFMs) are commonly evaluated with lightweight probes over frozen representations. Their geographic generalization is typically summarized by a single in-distribution to out-of-distribution (ID-OOD) gap, from a probe trained on source regions and tested on a held-out region. This gap depends on evaluation design and cannot tell deployers how to recover from a transfer failure. We introduce ARVA (Agricultural Robustness across Varied Areas), a protocol that scores probes on the same target-region test examples under three label scenarios: source labels only, a fixed budget mixing source and target labels, and target labels only. It also varies how held-out regions are defined, reports every region, and compares each EOFM representation with raw satellite inputs. We show that the ID-OOD gap misses key aspects of what a deployer needs. Target-region labels improve every setting, and replacing a quarter o
    
[^222]: 量子优势能否经受住经典基线调参的考验？心电图与对撞机异常检测

    Does Quantum Advantage Survive Classical Baseline Tuning? ECG and Collider Anomaly Detection

    [https://arxiv.org/abs/2612.35740](https://arxiv.org/abs/2612.35740)

    该论文在心电图与对撞机异常检测任务中系统检验量子核方法相对经典方法的优势，通过严格调优经典基线超参数并采用患者不相交的数据划分，考察所谓量子优势是否依然成立。

    

    量子核方法有时被报道优于经典方法，但其中一些比较依赖于未经调优的经典基线或随机的数据划分。我们在心电图（ECG）和对撞机异常检测任务上检验了这一说法。我们使用卷积自编码器将每次心跳压缩为潜在向量，再通过一个八量子比特特征映射对其进行嵌入，并将所得的保真度核用于仅在正常心跳上训练的单类支持向量机。我们使用MIT-BIH和PTB-XL数据库，并采用患者互不相交的训练、验证与测试集。所有检测器的超参数均在验证患者上利用其标注的异常进行选择。遵循Belis等人已发布代码的默认设置，测试患者在此前一次探索性运行之后，在包含五个折、共720个事件的平衡样本上进行一次性评分，并使用不同的随机数生成器（RNG）种子重复五次。在MIT-BIH数据集上，最佳量子核达到了AUC……（原文摘要在此处截断）

    arXiv:2612.35740v1 Announce Type: new  Abstract: Quantum kernels are sometimes reported to outperform classical methods, but some comparisons rely on untuned classical baselines or random data splits. We test this claim on ECG and Collider anomaly detection. A convolutional autoencoder compresses each heartbeat into a latent vector, an eight-qubit feature map embeds it, and the resulting fidelity kernel is used in a one-class support vector machine trained on normal beats only. We use the MIT-BIH and PTB-XL databases with patient-disjoint training, validation and test sets. The hyperparameters of every detector are chosen on the validation patients, using their labelled anomalies. Following the default setting of the released code of Belis et al., the test patients are then scored once, after an earlier exploratory run, on a balanced sample of 720 events in five folds, for five repeats with different random-number-generator (RNG) seeds. On MIT-BIH the best quantum kernel reaches an AUC
    
[^223]: 并非所有安全失效都相同：剖析跨语言拒绝行为

    Not All Safety Failures Are Alike: Dissecting Cross-Lingual Refusal Behavior

    [https://arxiv.org/abs/2612.35721](https://arxiv.org/abs/2612.35721)

    该论文通过将拒绝行为细分为服从、明确拒绝、软性拒绝和失效四类，揭示了大语言模型在低资源语言中的安全失效存在质的差异——Qwen 主要以含糊其辞的软性拒绝应对有害印地语请求，而 Llama 则更频繁地直接服从，且两模型的内部拒绝信号在印地语下均减弱至英语的三分之一。

    

    语言模型在低资源语言中对有害请求的拒绝频率较低，但仅凭拒绝率无法揭示模型实际上做了什么。我们用英语和印地语向 Qwen3-8B 和 Llama-3.1-8B-Instruct 提出相同的 404 个有害请求，并将每个回复评级为：服从、明确拒绝、软性拒绝（含糊其辞或转移话题但并未拒绝）或失效（语无伦次）。Qwen 的明确拒绝率下降了 32.2 个百分点，Llama 下降了 42.3 个百分点，但两个模型的失效方式不同：Qwen 主要表现为含糊其辞，而 Llama 则经常直接服从，其服从频率是 Qwen 的 1.9 倍（若将失效回复也计为未拒绝，则为 1.4 倍）。在更长生成和采样解码的条件下，这两种模式依然成立（探索性检查）。深入模型内部，我们发现了三点。首先，两个模型对有害印地语请求的内部拒绝信号强度约为英语请求的三分之一。由于两个模型都存在这一弱点，因此这无法解释为什么一个模型含糊其辞而另一个模型服从。

    arXiv:2612.35721v1 Announce Type: cross  Abstract: Language models refuse harmful requests less often in lower-resource languages, but a refusal rate hides what the model does instead. We pose the same 404 harmful requests in English and Hindi to Qwen3-8B and Llama-3.1-8B-Instruct and grade each reply as compliance, explicit refusal, soft refusal (hedging or redirecting without declining), or broken (incoherent). Explicit refusal falls by 32.2 percentage points in Qwen and 42.3 in Llama, but the models fail differently: Qwen mostly hedges, while Llama often complies, 1.9 times as often as Qwen (1.4 times if broken replies also count as unrefused). Both patterns hold with longer generations and sampled decoding (exploratory checks). Looking inside the models, we find three things. First, both models' internal refusal signal is about a third as strong for harmful Hindi requests as for English ones. Because both models share this weakness, it does not explain why one hedges and the other 
    
[^224]: 一种建模知识状态的拓扑方法

    A Topological Approach to Modeling Knowledge States

    [https://arxiv.org/abs/2612.35719](https://arxiv.org/abs/2612.35719)

    本文提出用嵌套的顶点簇层级结构扩展有向图，构建一种拓扑数据结构，以形式化知识状态模型和教育知识框架，并捕捉细粒度知识组件凝聚为高阶概念的结构特性。

    

    在某一领域中表征知识的标准工具是有向图，其中顶点表示理解单元，边编码它们之间的关系。虽然这种方法在许多情境中都很有用，但认知科学提供了有实证支持的学习理论，表明较小粒度的知识组件簇可以凝聚成更高阶的概念或技能，而单独的有向图显然无法捕捉这种结构。在本文中，我们通过顶点簇的嵌套层级结构来扩展有向图，其中每个簇在达到适当的学习阈值后都可以被视为单一的知识单元。这种数据结构旨在同时形式化知识状态模型以及教育环境中使用的众多现有知识框架。它提供了一种方法来建模Carey所描述的概念不连续性以及（摘要在此处被截断）

    arXiv:2612.35719v1 Announce Type: cross  Abstract: A standard tool for representing knowledge in a domain is a directed graph in which vertices represent units of understanding and edges encode relationships between them. While useful in many contexts, cognitive science provides empirically-supported theories of learning suggesting that clusters of smaller grain-size knowledge components can cohere into higher-order concepts or skills, a structure that a directed graph alone does not obviously capture.   In this paper, we augment a directed graph with a nested hierarchy of clusters of vertices, each of which can be treated as a single unit of knowledge once an appropriate threshold of learning has been reached. This data structure is designed to formalize both models of \emph{knowledge states} and the many existing \emph{knowledge frameworks} used in educational settings. It provides a way to model the \emph{conceptual discontinuities} described by Carey and the hierarchical nature of 
    
[^225]: 针对具有不同运行与测试配置的软件系统可靠性的广义保守置信界限

    Generalized conservative confidence bounds for the reliability of software-based systems with different operational and test profiles

    [https://arxiv.org/abs/2612.35717](https://arxiv.org/abs/2612.35717)

    本文提出了三种广义保守估计算法，用于在新的运行配置下估计软件系统的可靠性置信界限，无需数值优化或统计模拟，且无论历史运行中是否观察到失效均适用。

    

    基于软件系统的可靠性评估是工业概率安全评估/概率风险评估（PSA/PRA）的关键组成部分。本文对先前发表的针对新运行配置的区间可靠性估计方法进行了实质性推广。该推广包含三种保守估计算法，它们适用于可获得的先验运行经验类型存在不同约束条件的情况。这些算法无需数值优化和/或统计模拟即可推导出置信界限。此外，无论过去的运行中是否观察到失效，这些算法均适用。这些估计方法通过数值模拟进行了验证，模拟采用了已知的失效率以及多种不同的测试和运行配置。对置信界限估计的比较表明，使用投影方法映射先前的使用观测数据时，所得到的估计最为不保守。

    arXiv:2612.35717v1 Announce Type: new  Abstract: Assessment of reliability of software-based systems is a critical component of industrial PSA/PRA. The paper presents a substantial generalization of the interval reliability estimate method for a new operational profile that was published earlier. The generalization comprises three conservative estimation algorithms that are applicable given different constraints on the type of prior operational experience that is available. These algorithms eliminate the need for numerical optimization and/or statistical simulation to derive a bound. In addition, the algorithms are applicable whether or not failures were observed in past operation. These estimation methods were validated with numerical simulation using known failure rates and a range of different test and operational profiles. A comparison of the confidence bound estimates showed that the least conservative estimates were produced using a projection method for mapping prior usage obser
    
[^226]: HAMP：面向资源受限AI系统的Hessian感知自动混合精度量化感知训练

    HAMP: Hessian Aware Automatic Mixed Precision QAT for Resource Constrained AI Systems

    [https://arxiv.org/abs/2612.35715](https://arxiv.org/abs/2612.35715)

    HAMP是一种基于Hessian感知的全自动混合精度量化感知训练流水线，能够为每层分配硬件约束下的最优位宽，在均匀8位量化完全失效的回归任务上将R²从-172恢复至0.99，并实现最高1.73倍的推理加速。

    

    资源受限的AI系统需要在保持精度的同时进行激进的模型压缩。现有的量化方法并不适合这种场景。训练后量化（PTQ）在微控制器（MCU）应用中普遍存在的小型、领域特定数据集上表现不佳。均匀量化感知训练（QAT）无论各层敏感度如何，都为所有层分配相同的位宽，这会导致回归任务上出现灾难性的精度损失，且模型也无法得到应有的压缩。我们提出了HAMP，这是一个完全自动化、确定性的、基于Hessian感知的混合精度QAT流水线，可为每一层分配满足硬件约束的位宽。它采用贪心算法，并通过在校准运行上进行二分搜索来自动选择目标平均位宽。在一个回归任务上，均匀8位QAT完全失效，而HAMP成功恢复了模型性能（R²：从-172提升至0.99）。它还实现了1.03倍至1.73倍的更快推理。

    arXiv:2612.35715v1 Announce Type: new  Abstract: Resource constrained AI Systems require aggressive model compression while preserving accuracy. Existing quantization methods are ill suited for this setting. Post Training Quantization (PTQ) fails on small, domain-specific datasets which are prevalent in microcontroller (MCUs) applications. Uniform Quantization Aware Training (QAT) assigns identical bitwidths to all layers regardless of sensitivity. This causes catastrophic accuracy loss on regression tasks and models are not compressed as they could have been. We present HAMP, a fully automatic, deterministic, Hessian aware mixed precision QAT pipeline that assigns hardware constrained bitwidths per layer. It uses a greedy algorithm and automatically selects the target average bitwidth using a binary search over calibration runs. On a regression task, HAMP recovers model performance where uniform 8-bit QAT fails completely (R$^2$: -172 to 0.99). It also achieves 1.03x-1.73x faster infe
    
[^227]: 学习为网络定价问题提供热启动

    Learning to Warm-Start the Network Pricing Problem

    [https://arxiv.org/abs/2612.35705](https://arxiv.org/abs/2612.35705)

    该论文提出利用图神经网络集成从历史求解实例中学习热启动点，并结合断点坐标搜索进行细化，使网络定价问题在60秒预算下达到已知最优收益的93.5%，比无学习的最佳方法高出最多3.6个百分点。

    

    网络定价问题（NPP）是一个双层优化问题：领导者（决策者）在网络的某些路段上设置通行费，用户则通过选择最短路径作出响应。精确的混合整数线性规划（MILP）公式在大规模网络上求解速度缓慢，而局部搜索的效果又高度依赖于起始点。由于运营者往往需要反复求解相似的NPP实例，我们提出从先前已求解的实例中学习良好的起始点。一个基于启发式方法所产生解训练的图神经网络集成模型，为新实例预测通行费向量；随后通过断点坐标搜索对这些预测进行细化，并利用用户的精确响应评估每个候选解。在200个公开基准实例上，在包含推理时间在内的60秒预算下，学习得到的起始点达到了最优已知收益的93.5%，比不使用学习的最佳方法高出1.5个百分点。在两类更大的实例上，这一增益分别提升至3.2和3.6个百分点。

    arXiv:2612.35705v1 Announce Type: new  Abstract: The Network Pricing Problem (NPP) is a bilevel problem in which a leader sets tolls on some arcs of a network and users respond by taking shortest paths. Exact mixed-integer linear programming (MILP) formulations become slow on large networks, and local search depends strongly on where it starts. Because operators often solve similar NPP instances repeatedly, we propose to learn good starting points from previously solved instances. An ensemble of graph neural networks, trained on solutions produced by heuristics, predicts toll vectors for a new instance. A breakpoint coordinate search then refines these predictions, evaluating each candidate with the exact response of the users. On 200 public benchmark instances, under a 60-second budget that includes inference, the learned starting points reach 93.5% of the best-known revenue, 1.5 percentage points above the best method without learning. This gain grows to 3.2 and 3.6 points on two cla
    
[^228]: Tools Inside-Out：改进面向函数调用的大语言模型后训练方法

    Tools Inside-Out: Improving Post-Training of Large Language Models for Function Calling

    [https://arxiv.org/abs/2612.35696](https://arxiv.org/abs/2612.35696)

    本文提出两阶段后训练框架 Tools Inside-Out（TIO），通过推理过滤回放与困难负例拒绝示例，显著减少模型对“看似相关却无法满足请求”的工具的错误调用，从而提升大语言模型函数调用的准确率。

    

    函数调用是大语言模型（LLM）智能体的一项核心能力，使其能够与外部工具进行交互。一个关键挑战是判断现有可用工具中是否有任何工具能够满足用户请求，尤其是当某个工具看起来相关但实际上无法满足请求时。我们研究了直接函数调用的后训练方法，发现监督微调（SFT）能显著提升准确率，而 DPO 或 GRPO 只能带来有限的进一步收益。经过 SFT 之后，模型仍可能调用一个看起来相关但无法满足请求的工具。我们提出了 Tools Inside-Out（TIO），这是一个两阶段后训练框架：通过“推理过滤回放”从现有训练数据中选取样本，并通过“困难负例拒绝”添加新的拒绝样本。为强化正确的工具使用，我们引导模型对训练请求进行推理，并只回放正确响应中的调用输出。为减少错误调用，我们将可用……（原文在此处截断）

    arXiv:2612.35696v1 Announce Type: new  Abstract: Function calling is a core capability of large language model (LLM) agents, enabling them to interact with external tools. A key challenge is deciding whether any available tool can fulfill the user request, especially when a tool looks relevant but cannot fulfill it. We investigate post-training for direct function calling and find that supervised fine-tuning (SFT) substantially improves accuracy, with limited further gains from DPO or GRPO. After SFT, the model may still call a tool that looks relevant but cannot fulfill the request. We propose Tools Inside-Out (TIO), a two-stage post-training framework that selects examples from the existing training data through Reason-Filtered Replay and adds new refusal examples through Hard-Negative Refusals. To reinforce correct tool use, we prompt the model to reason through training requests, and we replay only the call outputs from correct responses. To reduce erroneous calls, we replace usabl
    
[^229]: 基于Picard迭代Wasserstein梯度流的生成式自编码器

    Generative Auto Encoders via Picard Iterated Wasserstein Gradient Flows

    [https://arxiv.org/abs/2612.35692](https://arxiv.org/abs/2612.35692)

    提出一种平滑KL散度的Wasserstein梯度流方法，仅需通过去噪分数匹配学习分数函数即可将潜变量分布收敛到高斯先验，从而提升生成式自编码器的生成质量。

    

    变分自编码器（VAE）的训练目标是从潜变量中准确重构输入，并使潜变量分布匹配期望的先验分布（通常为标准高斯分布）。在基于ELBO的训练中，由于重构与先验正则化之间的权衡，潜变量分布往往远离期望的先验分布，这可能导致生成质量较差。受将潜变量分布塑造为高斯分布这一问题的启发，我们引入了平滑KL散度——概率分布空间上的一个测地非凸泛函，并研究其Wasserstein梯度流（WGF）。该WGF仅需要平滑分布的分数函数，可通过去噪分数匹配轻松学习。我们通过Lyapunov衰减论证证明了该流收敛到目标分布（高斯分布），绕过了此类问题中通常需要使用的Polyak-Lojasiewicz类型条件。我们应用平滑KL散度WGF来推导一种新颖的生成……

    arXiv:2612.35692v1 Announce Type: new  Abstract: Variational Auto-Encoders are trained to reconstruct inputs accurately from latents and to match the latent distribution to a desired prior (typically standard Gaussian). Due to the tradeoff between reconstruction and prior regularization in ELBO-based training, the latent distribution is far from the desired prior, which can result in poor generative quality. Motivated by the problem of shaping a latent distribution to the Gaussian, we introduce the smoothed KL divergence, a geodesically non-convex functional on the space of probability distributions and consider its Wasserstein Gradient Flow (WGF). This WGF requires only the score function of the smoothed distribution and is easily learned via denoising score matching. We prove that it converges to the target distribution (Gaussian) via a Lyapunov decay argument, bypassing Polyak-Lojasiewicz type conditions usually used in this context. We apply the smoothed KL WGF to derive a novel ge
    
[^230]: 在PyTorch中扩展动态形状的内核融合

    Extending Kernel Fusion of Dynamic Shapes in PyTorch

    [https://arxiv.org/abs/2612.35687](https://arxiv.org/abs/2612.35687)

    该论文通过系统性地利用符号形状事实修复PyTorch动态形状下被错失的内核融合机会，将修复归纳为四类分类法，在Apple M5上减少了Metal内核启动次数并实现最高9.17倍的加速。

    

    机器学习工作负载经常遇到可变的序列长度、批大小和图像分辨率。虽然PyTorch的torch.compile通过符号维度支持这些动态形状，但TorchInductor在处理动态形状时往往生成比等效静态形状更多的内核，从而增加内存流量和内核启动开销。我们追踪了这些错失的融合机会，并将修复方案归纳为四类分类法：编译器已记录但未使用的等式、仅对某些输入成立的等式、被形状事实证明是平凡的操作，以及支持性基础设施。对于第一类，现在每个融合决策都会经过一个统一的检查，该检查查询已记录的形状事实。对于第二类，调度器会守护最有利可图的分块融合，并保留未融合的计算图作为后备方案。所有26个由形状证明的重写都减少了Apple M5上Metal内核的启动次数，加速比最高达9.17倍。

    arXiv:2612.35687v1 Announce Type: new  Abstract: Machine learning workloads frequently encounter variable sequence lengths, batch sizes, and image resolutions. While PyTorch's torch.compile supports these dynamic shapes through symbolic dimensions, TorchInductor often generates more kernels than it does for equivalent static shapes, increasing memory traffic and kernel launch overhead. We traced these missed fusions and organized our fixes into a four-category taxonomy: equalities the compiler had already recorded but did not use, equalities that hold only for some inputs, operations that a shape fact proves trivial, and supporting infrastructure. For the first category, every fusion decision now goes through one check that consults the recorded shape facts. For the second, the scheduler guards the most profitable blocked fusion and keeps the unfused graph as a fallback. All 26 shape-proven rewrites reduced the number of Metal launches on an Apple M5, with speedups of up to $9.17\times
    
[^231]: 基于帕斯卡编码签名的活动表示构建

    Building Activity Representations with Pascal-Coded Signatures

    [https://arxiv.org/abs/2612.35675](https://arxiv.org/abs/2612.35675)

    提出基于归一化帕斯卡基的多项式提升方法，使深度为二的路径签名有向面积能够捕获增量间的索引间隔信息，从而在不增加截断深度的情况下在时间与频率上暴露运动间隔，并恢复功率谱基尼平均差的四分之一。

    

    活动记录同时包含在时间窗口内持续存在的静态姿态、由位移的排序与间隔所区分的瞬态运动，以及集中于特征频带的周期性运动。当这类序列以路径签名表示并用于线性读出时，我们探讨每个离散增量应代表什么，以及如何在不增加截断深度的情况下暴露时间步或频率bin之间的间隔。我们研究了一种多项式提升方法：在路径累积之前，使用归一化的帕斯卡基对每个增量的副本按其索引的多项式进行加权。在深度为二时，常数加权副本与线性加权副本之间的有向面积对有序对上的增量乘积求和，并以索引间隔加权，从而在时间维度上暴露运动间隔，并在归一化功率谱上恢复基尼平均差的四分之一。我们发展了该提升的基与移位代数，连接了二项式……（原文摘要在此处截断）

    arXiv:2612.35675v1 Announce Type: new  Abstract: Activity recordings combine static postures that persist across a window, transient movements distinguished by the ordering and spacing of displacements, and periodic motions concentrated in characteristic frequency bands. When such sequences are represented by path signatures for a linear readout, we ask what each discrete increment should represent and how to expose spacing across time steps or frequency bins without increasing truncation depth. We study a polynomial lift that weights copies of each increment by polynomials in its index before path accumulation, using a normalized Pascal basis. At depth two, the signed area between constant and linearly weighted copies sums products of increments over ordered pairs, weighted by their index separation, exposing movement spacing in time and recovering one quarter of the Gini mean difference on normalized power spectra. We develop the lift's basis and shift algebra, connecting binomial sh
    
[^232]: 基于约束在线优化的具有遗憾保证的在线保形风险控制

    Online Conformal Risk Control with Regret Guarantees via Constrained Online Optimization

    [https://arxiv.org/abs/2612.35662](https://arxiv.org/abs/2612.35662)

    该论文将在线保形风险控制转化为约束在线优化问题，引入“决策遗憾”来显式衡量决策质量，在凸损失以及单调可能不连续的安全损失下同时实现了次线性决策遗憾和长期安全保证。

    

    我们研究保形风险约束下的在线决策问题，其中决策必须在潜在对抗性的分布偏移下保持安全。现有的在线保形预测和在线保形风险控制方法能够对误覆盖或安全损失提供长期保证，但通常没有考虑用于实现这些保证的决策质量。我们为决策质量引入了一个显式目标，并通过该目标上的遗憾来刻画性能，我们称之为“决策遗憾”。我们的关键视角是在将风险控制视为约束的前提下优化决策质量，从而将在线保形风险控制与约束在线优化联系起来，并在凸决策损失和凸安全损失下同时实现次线性决策遗憾和长期安全保证。我们进一步为单调但可能不连续的安全损失开发了算法，其中包括保形预测中常见的指示函数型损失。

    arXiv:2612.35662v1 Announce Type: new  Abstract: We study online decision-making under conformal risk constraints, where decisions must remain safe despite potentially adversarial distribution shift. Existing online conformal prediction and online conformal risk control methods provide long-run guarantees on miscoverage or a safety loss, but generally do not account for the quality of the decisions used to achieve them. We introduce an explicit objective for decision quality and characterize performance by regret on this objective, which we call decision regret. Our key perspective is to optimize decision quality while treating risk control as a constraint, connecting online conformal risk control to constrained online optimization and yielding simultaneous sublinear decision regret and long-run safety guarantees for convex decision and safety losses. We further develop algorithms for monotone, potentially discontinuous safety losses, including indicator-type losses common in conformal
    
[^233]: 快速内核不等于快速流水线：小批量推理中的内核采纳问题，以及面向端侧与物理AI的经验证结构化组合层

    Fast Kernels Are Not Fast Pipelines: The Kernel Adoption Problem in Small-Batch Inference, and a Verified Structural Composition Layer for On-Device and Physical AI

    [https://arxiv.org/abs/2612.35581](https://arxiv.org/abs/2612.35581)

    论文提出“内核采纳问题”：在小批量推理中逐算子替换优化内核（如FP8前馈内核）反而带来性能损失，而将内核组合成经验证的结构化区域可实现1.65–2.07倍的端到端加速，这对机器人控制回路和端侧AI等非吞吐量受限场景至关重要。

    

    Hugging Face Kernels 使得优化的计算内核在跨硬件实现中的打包、版本管理和加载变得简单。本工作建立在该基础之上，并解决其尚未覆盖的另一半问题：使一个内核可用，并不能决定它在模型中的归属位置、它与相邻内核及状态的组合方式，以及其局部加速能否在端到端层面得以保留。我们将这一问题称为“内核采纳问题”。该问题在推理不受吞吐量限制的场景中影响最为严重——如机器人控制回路、端侧与具身智能流水线，以及批量大小由应用而非调度器固定的场景——因为在这些场景中，内核之间的每步固定开销成为首要因素。我们对此进行了实测：在相同的内核、权重和校准条件下，将 FP8 前馈内核进行逐算子替换，在所有测量的行数下均净劣于未修改的宿主模型；而将这些内核组合成一个结构化区域，则可获得比原实现快 1.65–2.07 倍的性能。

    arXiv:2612.35581v1 Announce Type: cross  Abstract: Hugging Face Kernels has made optimized kernels easy to package, version and load across hardware-specific implementations. This work builds on that substrate and addresses the half it leaves open: making a kernel available does not determine where it belongs in a model, how it composes with adjacent kernels and state, or whether its local speedup survives end to end. We call this the kernel-adoption problem. It bites hardest where inference is not throughput-bound -- robot control loops, on-device and embodied pipelines, batch fixed by the application rather than by a scheduler -- because there the per-step fixed costs between kernels are a first-order term.   We measure it. With the same kernels, weights and calibration, per-operator substitution of an FP8 feed-forward kernel is net negative against the unmodified host at every measured row count, while composing those kernels into one structural region is 1.65-2.07x faster than the 
    
[^234]: 基于专家分析训练的语言模型智能体重构相干X射线衍射数据

    Language-model agents trained on expert analyses reconstruct coherent X-ray diffraction data

    [https://arxiv.org/abs/2612.35577](https://arxiv.org/abs/2612.35577)

    该研究通过从专家分析中蒸馏出鲁棒的“技能”流程来训练语言模型智能体，使其能够自动重构相干X射线衍射成像数据，在达到专家级结果的同时大幅降低计算成本（14.6 GPU小时对比112 GPU小时）。

    

    相干X射线衍射成像技术能够以纳米级空间分辨率绘制晶体内部的应变分布，但其数据分析依赖于专家指导的非凸相位恢复流程，每个数据集都需要仔细调优算法链和候选解。本研究表明，通过训练可以为语言模型智能体赋予判断力，使其借助从有监督专家分析中提炼出的鲁棒流程（即“技能”）达到专家水平的结果。在ESRF的ID01光束线上训练后，该智能体重构了完整的相干衍射成像数据集；而专家自己惯用的算法序列（不做逐次扫描的决策调整）仅能解决四分之一的应变扫描数据。一个仅被给予这些技能的新智能体从头开始独立重复了整个分析，在其成功解决的扫描数据上，其结果与专家精细调优结果的吻合程度几乎与受过训练的智能体相当，且仅消耗14.6 GPU小时，而完整的训练分析需要112 GPU小时。该智能体现在已投入该光束线的用户服务中。

    arXiv:2612.35577v1 Announce Type: new  Abstract: Coherent X-ray diffraction imaging techniques map strain inside crystals with nanometer spatial resolution, but analyses rely on expert-guided non-convex phase retrieval procedures, where each dataset requires careful tuning of algorithm chains and candidate solutions. Here we show that training supplies judgement to language-model agents, reaching expert results via skills, robust procedures distilled from supervised analyses. Trained at the ESRF beamline ID01, an agent reconstructs complete coherent diffraction imaging datasets, where the expert's own sequence of algorithms without per-scan decisions solved only a quarter of the strained scans. A fresh agent given only the skills repeated the analysis from scratch and, on the scans it solved, matched the expert's fine-tuned results nearly as closely as the trained agent, with 14.6 GPU-hours against 112 for the whole training analysis. The agent now runs for the beamline's users, and th
    
[^235]: CSForge：面向计算机科学研究智能体的可验证环境的自主构建

    CSForge: Towards Autonomous Construction of Verifiable Environments for Computer Science Research Agents

    [https://arxiv.org/abs/2612.35575](https://arxiv.org/abs/2612.35575)

    CSForge是一个自动化流水线，能够将已发表的计算机科学研究论文及其工件自主转化为可验证的研究环境，用于评估和改进基于LLM的科研智能体。

    

    基于大语言模型（LLM）的智能体正被越来越多地开发用于端到端的计算机科学研究（CSR），而其进一步发展依赖于能够大规模构建的可靠环境，以支持对这些智能体的评估与改进。现有研究为评估科研智能体提供了重要资源，但将这些资源转化为可执行的任务仍然充满挑战，因为研究目标、实验约束和评估协议都需要被明确化。我们提出了CSForge，这是一个自动化流水线，通过三个阶段——论文筛选、任务合成和环境部署——将已发表的研究论文及其公开发布的工件转化为可验证的CSR环境。借鉴人类科研经验，CSForge构建结构化的研究任务，并通过迭代式的“攻击-修复”机制细化评估协议，以防范走捷径式的解决方案。随后，它复现参考实验并……

    arXiv:2612.35575v1 Announce Type: new  Abstract: LLM-based agents are increasingly being developed for end-to-end computer science research (CSR), with further progress depending on reliable environments that can be constructed at scale to support their evaluation and improvement. Existing studies provide essential resources for evaluating research agents, but converting these resources into executable tasks remains challenging, as research objectives, experimental constraints, and evaluation protocols should be made explicit. We introduce CSForge, an automated pipeline that transforms published research papers and their released artifacts into verifiable CSR environments through three stages: paper filtering, task synthesis, and environment deployment. Drawing on human research experience, CSForge formulates structured research tasks and refines their evaluation protocols through iterative attack-and-repair to address shortcut solutions. It then reproduces reference experiments and co
    
[^236]: 基于物理的科学机器学习框架用于衰减感知的X射线荧光断层成像

    Physics-Based Scientific Machine Learning Framework for Attenuation-Aware X-ray Fluorescence Tomography

    [https://arxiv.org/abs/2612.35573](https://arxiv.org/abs/2612.35573)

    该论文提出一种基于物理的可微正向模型，利用GPU张量运算将入射X射线衰减与荧光自吸收纳入X射线荧光断层成像建模，显著提升重建质量并可嵌入科学机器学习工作流程。

    

    X射线荧光断层成像能够实现三维元素分布成像，但入射X射线和发射荧光光子的衰减使定量建模变得复杂。在此，我们提出了一种基于物理的可微正向模型，该模型利用GPU原生张量运算来纳入入射束衰减和荧光自吸收效应。入射衰减通过累积求和进行计算，而依赖于几何结构的荧光自吸收则被重新表述为与探测器特定传输核的卷积。这种表述实现了快速、并行且可微分的模拟，可嵌入迭代重建以及更广泛的科学机器学习工作流程中。合成研究表明，与传统的基于Radon变换的方法相比，衰减感知建模显著改善了重建效果，并揭示了测量灵敏度有限而受到内在限制的适用区间。

    arXiv:2612.35573v1 Announce Type: cross  Abstract: X-ray fluorescence tomography enables three-dimensional elemental mapping, but quantitative modeling is complicated by attenuation of both the incident X-rays and the emitted fluorescence photons. Here, we present a physics-based, differentiable forward model that incorporates incident-beam attenuation and fluorescence self-absorption using GPU-native tensor operations. Incident attenuation is evaluated by cumulative summation, while geometry-dependent fluorescence self-absorption is reformulated as convolution with a detector-specific transport kernel. This formulation enables fast, parallel, and differentiable simulation that can be embedded within iterative reconstruction and broader scientific machine-learning workflows. Synthetic studies show that attenuation-aware modeling substantially improves reconstruction relative to conventional Radon-based approaches and reveal regimes in which limited measurement sensitivity imposes intri
    
[^237]: 用于衍射光学元件掩模设计的物理标注数据集与基准测试

    Physics-Labeled Dataset and Benchmark for Diffractive Optical Element Mask Design

    [https://arxiv.org/abs/2612.35570](https://arxiv.org/abs/2612.35570)

    本文提出了一个用于衍射光学元件二值掩模逆向设计的物理标注数据集与基准测试，通过统一的角谱传播验证器对生成模型与搜索方法进行公平评估，证明学习型生成器在验证器调用效率上显著优于传统搜索方法。

    

    衍射光学元件（DOE）逆向设计旨在寻找能够产生所需光学响应的二值掩模，但庞大的离散设计空间、高昂的物理仿真成本以及不一致的评估协议阻碍了方法之间的公平比较。我们引入了一个面向目标条件二值DOE掩模生成的物理标注数据集与基准测试。一个共享的角谱传播验证器为设计分配六个经过校准的光学标签——峰值、暗场、环形、聚焦、亮场和均匀——并验证每一个提出的设计。该基准测试使用验证召回率、首次命中的验证器调用次数、阈值鲁棒性和多样性等指标，将随机搜索与遗传搜索同条件VAE、GAN、离散扩散模型以及离散流匹配等生成模型进行比较。实验表明，学习型生成器所需的验证器评估次数远少于搜索方法；尽管这种调用效率差距在不同仿真分辨率下基本保持稳定，但其实际价值随着……

    arXiv:2612.35570v1 Announce Type: cross  Abstract: Diffractive optical element (DOE) inverse design seeks binary masks that produce desired optical responses, but the large discrete design space, costly   physics simulations, and inconsistent evaluation protocols hinder fair comparison. We introduce a physics-labeled dataset and benchmark for   target-conditioned binary DOE mask generation. A shared angular-spectrum propagation oracle assigns six calibrated optical tags -- peak, dark, ring,   focus, bright, and uniform -- and verifies every proposed design. The benchmark compares random and genetic search with conditional VAEs, GANs,   discrete diffusion, and discrete flow matching using verified recall, first-hit oracle calls, threshold robustness, and diversity. Experiments show   that learned generators require substantially fewer oracle evaluations than search methods; although this call-efficiency gap is broadly stable across   simulation resolutions, its practical value grows as 
    
[^238]: 连接通用数据模型与人工智能：面向生物医学互操作性的混合神经符号架构

    Bridging Common Data Models and AI: A Hybrid Neuro-Symbolic Architecture for Biomedical Interoperability

    [https://arxiv.org/abs/2612.35554](https://arxiv.org/abs/2612.35554)

    本文提出一种混合神经符号架构框架，将模式优先的通用数据模型方法与现代AI技术（大语言模型、检索增强生成、知识图谱等）相结合，在保留可重现性和溯源明确性的同时，实现更灵活的生物医学数据语义互操作性。

    

    生物医学互操作性通常通过将异构数据转换为通用数据元素、受控术语、本体或通用数据模型来实现。这些模式优先的方法对于可重现的分析、监管报告和明确的溯源仍然不可或缺，但它们需要在早期对共享定义进行高昂的投入承诺，并且常常落后于快速变化的多模态数据。现代表示模型、大语言模型、检索增强生成、向量索引和知识图谱支持一种互补的语义互操作性形式，其中候选对应关系和相关记录在查询时被识别，而不是在使用前进行穷举式编码。本文为这一转变开发了一个严谨的混合框架。该框架区分了可发现性、语义可比性、统计可比性和决策级可重现性；对数据元素进行了形式化……

    arXiv:2612.35554v1 Announce Type: cross  Abstract: Biomedical interoperability is commonly pursued by transforming heterogeneous data into common data elements, controlled terminologies, ontologies, or common data models. These schema-first approaches remain indispensable for reproducible analysis, regulatory reporting, and explicit provenance, but they require costly early commitment to shared definitions and often lag behind rapidly changing, multimodal data. Modern representation models, large language models, retrieval-augmented generation, vector indexes, and knowledge graphs support a complementary form of semantic interoperability where candidate correspondences and relevant records are identified at query time rather than exhaustively encoded before use. This article develops a rigorous hybrid framework for that transition. The framework distinguishes discoverability, semantic comparability, statistical comparability, and decision-grade reproducibility; formalizes data-element 
    
[^239]: 气候变化下不依赖排水管网数据的AI赋能城市洪水预测

    Sewer-agnostic AI-enabled urban flood prediction under climate change

    [https://arxiv.org/abs/2612.35553](https://arxiv.org/abs/2612.35553)

    该研究提出一种不依赖排水管网数据的物理监督AI框架，利用高分七号卫星影像重建水力学有效地形，并以可解释的空间参数场替代管网水力学模拟，从而实现低成本、可扩展的城市尺度暴雨内涝预报。

    

    arXiv:2612.35553v1 公告类型：cross。摘要：运行化的城市暴雨内涝预报之所以困难，是因为三大障碍很少被同时解决：水力学复杂的城市地形、无法获取或不可共享的排水管网数据，以及二维模拟的高昂计算成本。为此，我们提出一个不依赖排水管网、由物理监督的城市尺度洪水预报框架。首先，我们基于GF-7（高分七号）立体影像重建了1米分辨率的城市地表，并通过恢复道路与河流连通的流动路径、同时保留主要建筑物阻水屏障，将可见的数字表面模型（DSM）转化为水力学上有效的地形，这为逐案例的人工地形修正提供了可扩展的替代方案。其次，我们用可解释的空间参数场（代表净排水、下渗与地表损失能力）替代显式的排水管网水力学计算，使“雨落网格”建模能够捕捉蓝色、绿色和灰色（基础设施）的综合效应……

    arXiv:2612.35553v1 Announce Type: cross  Abstract: Operational urban pluvial-flood prediction remains difficult because three barriers are rarely solved together: hydraulically complex urban terrain, unavailable or non-shareable sewer-network data, and the high computational cost of two-dimensional simulations. Here we address these barriers through a sewer-agnostic, physics-supervised framework for city-scale flood forecasting. First, we reconstruct a 1 m urban surface from GF-7 stereo imagery and convert the visible DSM into a hydraulically effective terrain by restoring road- and river-connected flow pathways while preserving dominant building barriers. This provides a scalable alternative to case-specific manual terrain correction. Second, we replace explicit sewer-network hydraulics with interpretable spatial parameter fields that represent net drainage, infiltration and surface-loss capacity, allowing rain-on-grid modelling to capture the combined effects of blue, green and grey 
    
[^240]: ReplayKV：基于自建索引的有界重放长上下文服务

    ReplayKV: Bounded-Replay Long-Context Serving with a Self-Built Index

    [https://arxiv.org/abs/2612.35550](https://arxiv.org/abs/2612.35550)

    ReplayKV 让服务引擎用纯 CPU 方式自建轻量级索引（词法统计加上离线蒸馏的 2.4 MB 语义标签表），查询时只选出几千个相关 token 供模型关注，使长上下文服务的 GPU 内存与上下文长度解耦，且服务路径中无需任何神经网络或向量数据库。

    

    长上下文服务的内存和计算成本与上下文长度成正比，然而对于大多数查询来说，上下文中只有一小部分与查询相关的内容是真正有用的。我们提出了 ReplayKV，这是一种面向证据形态长上下文工作负载（检索、跟踪、聚合、多跳问答）的服务架构，其中服务引擎对自身的 token 流建立索引：一次 CPU 处理即可计算每个块（block）的词法统计信息，并从一张由嵌入模型离线蒸馏而来的 2.4 MB 表中查询语义标签，因此服务路径中不存在任何神经网络、向量数据库或第二个模型。在查询时，类型化算符选择一个由几千个 token 组成的有界工作集；模型仅关注这些 token，从而使 GPU 内存与上下文长度无关。该主张的范围是为这类工作负载提供更好的服务架构，而非对任意长上下文的通用推理能力。在 128K token 的官方 RULER 基准上，ReplayKV 得分为 95.38（Q

    arXiv:2612.35550v1 Announce Type: cross  Abstract: Long-context serving costs memory and compute proportional to context length, although for most queries only a small, query-dependent fraction of the context is relevant. We present ReplayKV, a serving architecture for evidence-shaped long-context workloads (retrieval, tracking, aggregation, multi-hop QA) in which the serving engine indexes its own token stream: one CPU pass computes per-block lexical statistics and looks up semantic tags from a 2.4 MB table distilled offline from an embedding model, so no neural network, vector store, or second model exists in the serving path. At query time, typed operators select a bounded working set of a few thousand tokens; the model attends only to those tokens, making GPU memory independent of context length. The claim is scoped to a better serving architecture for this workload class, not general reasoning over arbitrary long contexts. On official RULER at 128K tokens, ReplayKV scores 95.38 (Q
    
[^241]: TiaoQi（跳棋）：以完全解算的棋类游戏作为概念发现及其验证器的精确真值基准

    TiaoQi: A Solved Game as Exact Ground Truth for Concept Discovery and Its Validators

    [https://arxiv.org/abs/2612.35534](https://arxiv.org/abs/2612.35534)

    该论文提出 TiaoQi 基准，首次利用完全解算的中国跳棋所提供的精确真值，同时检验概念发现方法所声称的概念及其验证测试本身，并发现稀疏自编码器能找到少量但真实有效的因果特征来影响网络的走子。

    

    概念发现方法会返回带有名称的特征，而该领域在验证这些名称时，通常只对照模型本身、模型的激活或人类标签，从不验证概念本身是否为真。一个被完全解算的游戏恰好提供了这种真值基准：每个局面都有精确的值，因此所声称的概念可以对照该真值进行检验，而用于验证该概念的测试本身也可以被检验。我们提出了 TiaoQi——一个基于中国跳棋的基准。据我们所知，它是首个将关于网络的每一个概念声明与精确真值进行对照检验的基准，也是首个用同一真值来评估其自身测试的基准，其方式是测量测试让随机方向通过的频率，以及已通过的特征再次通过的频率。在该基准上，标准的稀疏自编码器流程找到了少量但真实的、对网络行动具有因果作用的操控点：每个智能体有 39–62 个特征，其覆写能够按照概念预测的方式改变网络的行动，而在相同规则下随机方向只能通过 0–3.8 次。这些操控点……

    arXiv:2612.35534v1 Announce Type: cross  Abstract: Concept-discovery methods return features with names, and the field validates a name against the model, its activations or human labels, never against whether the concept is true. A strongly solved game supplies that ground truth: every position has an exact value, so a claimed concept can be checked against it, and so can the test that validated it. We introduce TiaoQi, a benchmark on Chinese checkers that, to our knowledge, is the first to check every concept claim about a network against exact truth, and the first to use the same truth to grade its own tests, by measuring how often they pass a random direction and how often a passing feature passes again. On it, a standard sparse-autoencoder pipeline returns few but real causal handles on the network's moves: 39-62 features per agent whose overwriting moves the network's play as the concept predicts, where random directions would pass 0-3.8 times under the same rule. The handles fal
    
[^242]: 重新思考世界模型：将中间结果转化为前提

    Rethinking World Models: Turning Intermediate Results into Premises

    [https://arxiv.org/abs/2612.35533](https://arxiv.org/abs/2612.35533)

    该论文提出一种理想状态机范式，让神经网络自主发现并评估中间命题作为计算前提，以LeWM十分之一的参数量和仅一个训练周期，在四个视觉控制任务的泛化集上将平均成功率提升16.25个百分点。

    

    我们探究神经网络应如何组织其计算，并借助这一问题来审视世界模型的设计。我们提出了一种理想的状态机，它能够自主发现并评估中间命题或表示。随后，我们训练一个神经网络来直接近似该状态机。该模型的参数量约为LeWM的十分之一（180万对1800万），且仅需一个训练周期，就能在四个视觉控制任务的泛化集合上将平均成功率提升16.25个百分点。将状态机拟合到LeWM的表示上，也显著改善了Push-T任务上的规划性能。对中间命题进行干预的实验表明，该状态机确实利用了它所自主生成的内容。

    arXiv:2612.35533v1 Announce Type: new  Abstract: We ask how a neural network should organize its computation, and use this question to examine the design of world models. We propose an ideal state machine that can discover and evaluate intermediate propositions or representations on its own. We then train a neural network to approximate this machine directly. With about one tenth as many parameters as LeWM (1.8M versus 18M) and just one epoch of training, our model improves mean success on the generalization sets of four visual control tasks by 16.25 percentage points. Fitting the state machine to LeWM's representations also substantially improves planning on Push-T. Experiments that intervene on the intermediate propositions show that the machine makes use of what it generates.
    
[^243]: 基于器官系统表示学习的可解释术前死亡率预测

    Organ-System Representation Learning for Interpretable Pre-operative Mortality Prediction

    [https://arxiv.org/abs/2612.35532](https://arxiv.org/abs/2612.35532)

    该论文提出将术前数据按八个器官系统组织，并用共享transformer自监督预训练学习各系统独立嵌入，实现了高性能且可解释的术后30天内死亡率预测（AUROC 0.918），临床医生可据此查看各器官系统对风险预测的贡献。

    

    表示学习可以将复杂的临床记录压缩为单个患者嵌入向量，用于死亡率预测等下游任务。问题在于学习到的特征没有明显的临床意义，使临床医生难以判断模型为何对某位患者预测出高或低风险。我们扩展了这一方法，将术前数据组织为八个器官系统，并使用共享的transformer通过自监督预训练为每个系统学习独立的嵌入向量。随后我们对模型进行微调，以预测最后一次记录手术30天内的院内死亡，并将各系统嵌入与全患者信息相结合，使临床医生能够查看每个器官系统如何提高或降低预测风险。在包含99,886名患者的完整INSPIRE队列中，该模型在19,978名留出患者上取得了0.918的AUROC和0.353的精确率-召回率曲线下面积（AUPRC）。它优于……

    arXiv:2612.35532v1 Announce Type: new  Abstract: Representation learning can compress complex clinical records into a single patient embedding for downstream tasks such as mortality prediction. The problem is that the learned features have no obvious clinical meaning, making it difficult for clinicians to tell why a model predicts high or low risk for an individual patient. We extend this approach by organising pre-operative data into eight organ systems and using a shared transformer to learn a separate embedding for each system through self-supervised pretraining. We then fine-tune the model to predict in-hospital death within 30 days of the last recorded operation, combining the embeddings with whole-patient information so that clinicians can inspect how each system raises or lowers the predicted risk. In the full INSPIRE cohort of 99,886 patients, the model achieved an AUROC of 0.918 and an area under the precision-recall curve (AUPRC) of 0.353 on 19,978 held-out patients. It outpe
    
[^244]: 通过组合式企鹅任务重新审视与扩展电路重叠度量指标

    Revisiting and Expanding Circuit Overlap Metrics via a Compositional Penguins Task

    [https://arxiv.org/abs/2612.35319](https://arxiv.org/abs/2612.35319)

    该论文构建了一个涵盖两个任务族、四个任务和144个最小差异变体的企鹅追踪基准，并扩展了电路重叠度量指标，发现在比较任务变体时有向和加权度量与跨任务忠实性的相关性更强。

    

    理解大型语言模型（LLM）是否在不同任务间重用电路组件/机制是机制可解释性领域的核心问题。然而，电路重叠并不总能预测一个任务执行另一个任务的能力，这一现象被称为跨任务忠实性（CTF）；同时，跨不同任务的比较会掩盖这种差异究竟源于任务族之间、同一任务族内的任务之间，还是同一任务的不同变体。我们引入了一个新颖的企鹅追踪基准，涵盖两个任务族、四个任务以及144个最小差异变体，以在受控任务变化条件下研究电路重用。我们扩展了重叠度量指标，加入了重要性加权和未加权的交并比、召回率以及图编辑距离（GED）。研究发现，在比较任务变体时，有向和加权度量与跨任务忠实性的相关性更高，而IoU和GED则难以区分。局部化比较揭示了组件……

    arXiv:2612.35319v1 Announce Type: new  Abstract: Understanding whether large language models (LLMs) reuse circuit components/mechanisms across tasks is a central question in mechanistic interpretability. However, circuit overlap does not always predict the ability for one task to perform another, known as cross-task faithfulness (CTF), and comparisons across disparate tasks obscure whether this discrepancy reflects differences between task families, between tasks within a family, or variants of the same task. We introduce a novel penguin tracking benchmark spanning two task families, four tasks, and 144 minimum-difference variants to study circuit reuse under controlled task variation. We extend overlap metrics to include importance-weighted and unweighted intersection-over-union (IoU), recall, and Graph Edit Distance (GED). Directed and weighted metrics correlate more with CTF when comparing task variants, while IoU and GED are indistinguishable. Localized comparisons reveal component
    
[^245]: UniRL：一个用于生成式强化学习的统一框架

    UniRL: A Unified Framework for Generative Reinforcement Learning

    [https://arxiv.org/abs/2612.35213](https://arxiv.org/abs/2612.35213)

    UniRL提出了一个统一编程模型与分布式运行时，通过阶段层组织、跨阶段谱系追踪和显式阶段契约，将强化学习统一应用于语言推理、图像生成编辑、音视频扩散及组合式多模态生成流水线，并实现算法与架构的解耦复用。

    

    我们提出了UniRL，一个面向单阶段与组合式多模态生成工作流强化学习的统一编程模型与分布式运行时。UniRL将轨迹组织为阶段层，记录解码输出、条件输入、奖励以及模态特定的重放状态，同时跨阶段追踪父子谱系以实现奖励传播和组相对信用分配；显式的阶段契约将模型适配器与强化学习算法和训练栈解耦，从而可在兼容架构之间复用。在语言推理、图像生成与编辑、音视频扩散以及自回归到扩散的组合式流水线上的评估展示了UniRL的三项统一能力。首先，在共享执行角色和阶段契约下，UniRL通过散度正则化强化学习改进自回归数学推理，提升了留出集上的文本到图像偏好与组合对齐，并实现复用（摘要在此处被截断）。

    arXiv:2612.35213v1 Announce Type: new  Abstract: We present UniRL, a unified programming model and distributed runtime for reinforcement learning across single-stage and composed multimodal generative workflows. UniRL organizes trajectories into stage layers that record decoded outputs, conditioning inputs, rewards, and modality-specific replay states, while tracking parent--child lineage across stages for reward propagation and group-relative credit assignment; explicit stage contracts decouple model adapters from RL algorithms and training stacks for reuse across compatible architectures. Evaluating UniRL across language reasoning, image generation and editing, audio--video diffusion, and composed autoregressive-to-diffusion pipelines demonstrates three unified capabilities. First, under shared execution roles and stage contracts, UniRL improves autoregressive math reasoning via divergence-regularized RL, raises held-out text-to-image preference and compositional alignment, and reuse
    
[^246]: 自洽量子贝叶斯神经元

    Self-Consistent Quantum Bayes Neurons

    [https://arxiv.org/abs/2612.35082](https://arxiv.org/abs/2612.35082)

    该论文提出一种激活函数由自洽量子贝叶斯逆推构成的量子神经元——其非线性完全来源于固定的Petz恢复映射与态控制Uhlmann酉门，且在对易证据上线性、纯态下可单副本预告式实现，并在玻色高斯态下可精确求解。

    

    我们提出了一种量子神经元，其激活并非预设的标量非线性函数，而是一种自洽的贝叶斯逆推。从量子贝叶斯推断的非对易最小变化规则出发，我们证明该规则可分解为一个固定的Petz恢复映射和一个将参考态与模型预测对齐的Uhlmann酉变换；当参考态取为输入本身时，该酉变换成为一个由态控制的门 N(σ)=Petz(U_σ σ U_σ†)，这构成了非线性性的全部来源。该神经元在对易的证据上是线性的，并在纯证据上可实现单副本的预告式（heralded）实现；而对于一个明确的混合量子比特族，任何具有有限副本数的协议都无法精确实现。玻色高斯态使该神经元可精确求解：它在协方差空间中封闭，其中 U_σ 由一个实辛矩阵 S_σ 表示，该矩阵可由输入以闭式形式计算得出。

    arXiv:2612.35082v1 Announce Type: cross  Abstract: We introduce a quantum neuron whose activation is not a postulated scalar nonlinearity but a self-consistent Bayesian retrodiction. Starting from the noncommutative minimum-change rule of quantum Bayesian inference, we show that it factorizes into a fixed Petz recovery map and an Uhlmann unitary that aligns a reference state with the model prediction; when the reference is the input itself, this unitary becomes a state-controlled gate, $N(\sigma)=\mathrm{Petz}(U_\sigma\sigma U_\sigma^\dagger)$, which is the entire source of nonlinearity. The neuron is linear on commuting evidence and admits a single-copy heralded implementation on pure evidence, whereas no protocol with a bounded number of copies is exact on an explicit mixed-qubit family. Bosonic Gaussian states make the neuron exactly solvable: it closes in covariance space, where $U_\sigma$ is represented by a real symplectic matrix $S_\sigma$ computable in closed form from the inpu
    
[^247]: 风洞教学：用风洞复现前沿模型排名，并仅以5.82美元实现同等表现

    Tunnel-Taught: Mirroring Frontier Rankings in a Wind Tunnel, Then Matching Them for $5.82

    [https://arxiv.org/abs/2612.35076](https://arxiv.org/abs/2612.35076)

    该论文构建了一个经基准验证的开源风洞物理评测环境，其模型排名与前沿通用智能排行榜高度吻合，同时暴露并修复了模拟器漏洞，并证明仅花5.82美元训练的1.7B小模型即可在风洞任务上比肩顶级前沿模型。

    

    物理模拟器能为语言模型提供确定性的奖励，但每个求解器都是有限离散化的，存在网格与边界的薄弱环节。我们在一个经Schaefer-Turek基准验证的开源2D/3D格子玻尔兹曼风洞上，评估了29个未调优模型、2,048次平滑CMA-ES运行、误差5 ppm的反向模式自动微分，以及经过微调的1.7B-4B模型。廉价的12单元练习评审与24单元曲面壁正式评审高度一致（在48个盲测形状上Spearman相关系数rho = 0.987），且这一无污染的考试所排出的前三个未调优模型与2026年12月通用智能排行榜的排名相同（Claude Fable、Gemini 4 Neon、GPT-6.2 Astra）。研究出现了三个意外发现：其一，655个非对抗性模型回答暴露了平滑搜索未能发现的五个模拟器漏洞；修复这些漏洞后，阻力系数C_D的最大亚单元偏移范围从3.60降至0.017。其二，仅花费5.82美元在风洞阻力数据上训练的LFM3-1.7B模型抑制了冯·卡门涡脱落，从而与顶级前沿模型打平……（原文摘要在此处截断）

    arXiv:2612.35076v1 Announce Type: cross  Abstract: Physics simulators offer deterministic rewards for language models, yet every solver is a finite discretisation with grid and boundary weak spots. We evaluate an open 2D/3D lattice Boltzmann wind tunnel validated on the Schaefer-Turek benchmark across 29 untuned models, 2,048 smooth CMA-ES runs, 5 ppm reverse-mode autodiff, and fine-tuned 1.7B-4B models. The cheap 12-cell practice judge tracks the 24-cell curved-wall official judge tightly (Spearman rho = 0.987 over 48 blind shapes), and the uncontaminated exam ranks the same top three untuned models as December 2026 general intelligence leaderboards (Claude Fable, Gemini 4 Neon, GPT-6.2 Astra). Three surprises emerge. First, 655 non-adversarial model answers exposed five simulator bugs that smooth search missed; patching them cut max sub-cell offset spread from 3.60 to 0.017 in C_D. Second, LFM3-1.7B trained on tunnel drag for USD 5.82 suppresses von Karman shedding to tie the top fro
    
[^248]: 面向大语言模型的ATG：一种受算术张量几何启发的轻量级无反向传播微调方法

    ATG for LLMs: A Lightweight Approach to Backpropagation-Free Fine-Tuning Inspired by Arithmetic Tensor Geometry

    [https://arxiv.org/abs/2612.34957](https://arxiv.org/abs/2612.34957)

    该论文提出了一种受算术张量几何启发的轻量级无反向传播微调方法（ATG），通过前向局部对比Hebbian更新和基于代价的列选择，教会大语言模型生成结构化答案，同时保持其在其他文本上的预测能力。

    

    仅通过前向权重更新能否教会语言模型生成简短的结构化答案，同时保持其对其他文本的预测能力？我们在四个参数量从0.8B到9B的Qwen3.5检查点的所有文本块中应用局部对比Hebbian更新，然后在最终的MLP中拟合岭回归。受算术张量几何的启发，我们将代价定义为Gram矩阵半周长与对数参与率的乘积。在匹配的更新范数下，使用该代价进行列选择，使872个SST-2验证样本上的五词元精确匹配数在0.8B模型上从756提升至769，2B模型上从768提升至782，4B模型上从820提升至821，9B模型上保持831不变。除9B模型的一个答案外，训练次数保持一致。大部分适应涉及的是响应格式。在128条评论上，当允许前导空行并按句号计分时，原始9B模型已经给出了121个正确句子。在一个单独的0.8B实验中，我们固定列并使用……

    arXiv:2612.34957v1 Announce Type: new  Abstract: Can a forward-only weight update teach a language model to produce a short, structured answer while preserving its predictions on other text? We apply local contrastive Hebbian updates throughout the text blocks of four Qwen3.5 checkpoints from 0.8B to 9B, then fit a ridge regression in the final MLP. Inspired by arithmetic tensor geometry, we define a cost as the product of a Gram-matrix half-perimeter and a log participation ratio. At matched update norms, using the cost to select columns changes five-token exact matches on 872 SST-2 validation examples from 756 to 769 at 0.8B, 768 to 782 at 2B, 820 to 821 at 4B and 831 to 831 at 9B. Training counts match except for one answer at 9B. Much of the adaptation concerns response format. On 128 reviews the original 9B model already gave 121 correct sentences when we allowed leading blank lines and scored through the period. In a separate 0.8B experiment we held the columns fixed and used the
    
[^249]: 基于物理启发的时空图模型：欧洲监测站月度NO2浓度预测

    Physics Inspired Spatiotemporal Graph Forecasting of Monthly NO2 Across European Monitoring Stations

    [https://arxiv.org/abs/2612.34496](https://arxiv.org/abs/2612.34496)

    提出了一种融合冻结的预训练Chronos时序编码器、图注意力网络与物理信息神经网络原理的混合架构CGP，通过在物理启发基线上叠加学习残差修正，实现了对欧洲25个空气质量监测站未来1、3、6个月NO2浓度的预测，性能优于八个对比模型。

    

    我们提出了Chronos-GNN-PINN（CGP），这是一种新颖的混合融合架构，集成了预训练的Chronos-Bolt-Tiny模型、图注意力网络（GAT）以及物理信息神经网络（PINN）原理。该模型基于25个欧洲空气质量监测站的十二个月历史观测数据，预测未来一个月、三个月和六个月期的月度NO2浓度。在此框架中，冻结的Chronos编码器识别每个站点数据内部的时间变化，而GAT学习NO2模式相关联的站点之间的空间依赖关系。交叉注意力机制整合这两类信息，为每个月份推导出学习得到的残差修正。随后，该残差被叠加到由季节性模式和站点间图扩散导出的物理启发基线之上。我们将该模型与其他八个模型进行比较，发现CGP模型取得了最低的（误差）……

    arXiv:2612.34496v1 Announce Type: cross  Abstract: We propose Chronos-GNN-PINN (CGP), a novel hybrid fusion architecture that integrates a pretrained Chronos-Bolt-Tiny model, a Graph Attention Network (GAT), and Physics Informed Neural Network (PINN) principles. This model estimates monthly NO2 concentration for the next one, three, and six month horizons based on twelve month historical observation data from 25 European air quality monitoring stations. Within this framework, the frozen Chronos encoder identifies temporal variations within each station's data, while GAT learns the spatial dependencies among stations with correlated NO2 patterns. A cross attention mechanism integrates these two types of information to derive a learned residual correction for each month. This residual is then added to a physics inspired baseline derived from seasonal patterns and inter station graphs diffusion. We compared this model against eight other models and found that the CGP model achieved the lo
    
[^250]: 有限结构查询实现渐近最优的拟阵半老虎机

    Finite Structural Queries for Asymptotically Optimal Matroid Semi-Bandits

    [https://arxiv.org/abs/2612.34328](https://arxiv.org/abs/2612.34328)

    提出ECR-KL算法，在仅能通过独立预言机访问拟阵的半老虎机问题中，以期望意义上有限次查询和O(d)内存即可达到已知拟阵情形下最优的对数遗憾系数。

    

    我们研究具有伯努利奖励的随机拟阵半老虎机问题，其中学习者仅能通过独立预言机访问无环拟阵。我们证明，学习者在无限时间范围内，仅需期望意义上有限次查询，即可达到已知拟阵情形下最优的对数遗憾系数。我们的算法ECR-KL存储一个基，并为每个外部臂分配一个交换伙伴，即该外部臂可以替换的基中的一个臂。每个基臂与分配给它的外部臂形成一个组，且在每组中各选择一个臂总能构成一个基。ECR-KL还对未知的臂均值进行d-1次比较检验，并在某次比较被拒绝后基于新样本修正均值排序。当所有比较都成立时，存储的基是最优的，且每个伙伴的均值恰好等于决定其对应臂最优采样率的插入阈值。ECR-KL允许任意的并列情况，仅使用O(d)个字的内存，并进行O(d^2 log(r+1))次期望

    arXiv:2612.34328v1 Announce Type: new  Abstract: We study stochastic matroid semi-bandits with Bernoulli rewards, where the learner accesses a loopless matroid only through an independence oracle. We show that a learner can attain the optimal logarithmic regret coefficient of the known-matroid problem with only finitely many queries in expectation over an infinite horizon. Our algorithm, ECR-KL, stores a basis and assigns each outside arm an exchange partner, a basis arm that it can replace. Each basis arm and the outside arms assigned to it form a group, and choosing one arm per group always gives a basis. ECR-KL also tests $d-1$ comparisons between the unknown arm means and, after a rejection, revises the mean order on fresh samples. When all comparisons hold, the stored basis is optimal and each partner's mean equals the insertion threshold that sets the optimal sampling rate of its arm. ECR-KL allows arbitrary ties, uses $O(d)$ words of memory, and makes $O(d^2\log(r+1))$ expected 
    
[^251]: GPDNet：基于离散全局先验与先验引导残差化的双向关节-肌肉对齐

    GPDNet: Bidirectional Joint-Muscle Alignment via Discrete Global Priors and Prior-Guided Residualization

    [https://arxiv.org/abs/2612.34254](https://arxiv.org/abs/2612.34254)

    该论文提出GPDNet，利用向量量化自编码器从配对运动与肌电数据中学习跨动作共享的离散全局先验原型，并通过先验引导的残差化机制建模每次动作对共享模式的时序与幅度偏离，实现了运动与肌肉活动之间的双向预测。

    

    相似的动作姿态可能伴随不同的肌肉激活，而稀疏的表面肌电信号（EMG）测量使得全身运动的估计处于欠定状态。我们提出了全局先验分解网络（Global-Prior Decomposition Network, GPDNet），用于从运动预测肌肉活动以及从肌肉活动预测运动。其核心思想是将跨动作共享的模式作为参考，而将每次重复动作的时序与幅度交由时序预测器处理。一个向量量化自编码器从配对的运动与EMG片段中学习共享原型。在推理阶段，GPDNet仅从观测到的单一模态中检索片段级参考信息。预测器从帧级特征中减去对齐后的参考，以建模对共享模式的偏离，随后利用学习到的校正项恢复全局上下文。我们在 Muscles in Action（全身关节位置）和 Gait120（腿部角度）数据集上对三种时序骨干网络进行了评估。当两个训练阶段均排除测试……

    arXiv:2612.34254v1 Announce Type: cross  Abstract: Similar poses can accompany different muscle activations, and sparse surface electromyography (EMG) measurements leave whole-body motion underdetermined. We introduce the Global-Prior Decomposition Network (GPDNet) to predict muscle activity from motion and motion from muscle activity. The key idea is to use patterns shared across movements as a reference while leaving the timing and amplitude of each repetition to the temporal predictor. A vector-quantized autoencoder learns shared prototypes from paired motion and EMG clips. At inference, GPDNet retrieves a clip-level reference from the observed modality alone. The predictor subtracts the aligned reference from frame-level features to model departures from the shared pattern, then uses a learned correction to restore global context. We evaluate three temporal backbones on Muscles in Action (whole-body joint positions) and Gait120 (leg angles). When both training stages exclude the te
    
[^252]: 船舶航速-燃油弹性的因果推断：以发动机转速作为工具变量及燃油模型的反事实审计

    Causal inference for ship speed-fuel elasticity: Engine rpm as an instrumental variable and counterfactual audit of fuel models

    [https://arxiv.org/abs/2612.34063](https://arxiv.org/abs/2612.34063)

    该论文提出以主机转速为工具变量、结合物理因果图与离散海上变速事件的因果推断框架，从21艘船舶的446万条传感器记录中估计出约2.57的因果航速-燃油弹性，纠正了朴素回归对弹性的低估，并为机器学习燃油模型提供了反事实审计方法。

    

    海运脱碳政策与航程航速优化依赖于一个因果量，即有意减速究竟能节省多少燃油。然而，对运营日志进行直接回归得到的弹性远低于立方定律，而机器学习（ML）燃油模型往往仅凭预测精度就被部署到航速优化器中。这两种失败有着共同的物理根源：记录到的航行速度混杂了船员的有意指令、未观测到的海洋与船体阻力以及航速测量误差。为了将因果干预与观察性关联区分开来，我们提出了一个因果推断框架，结合物理因果图、以主机转速作为工具变量（IV），以及来自21艘定距桨船舶共446万条10分钟间隔传感器记录中的离散公海变速事件。通过分离有意的变速行为，我们恢复出2.57的因果航速-燃油弹性（离散事件中为2.74），几乎是……（原文摘要至此截断）

    arXiv:2612.34063v1 Announce Type: new  Abstract: Maritime decarbonization policy and voyage speed optimization depend on a causal quantity, namely how much fuel a deliberate slowdown saves. Yet direct regressions on operational logs yield elasticities far below the cubic law, while machine learning (ML) fuel models are routinely deployed in speed optimizers based on predictive accuracy alone. Both failures share one physical root cause. Recorded sailing speed mixes deliberate crew orders with unobserved sea and hull resistance and speed measurement errors. To separate causal intervention from observational association, we develop a causal inference framework combining a physical causal graph, main-engine rpm as an instrumental variable (IV), and discrete open-sea speed-change events across 4.46 million 10-minute sensor records from 21 fixed-pitch-propeller vessels. Isolating intentional speed changes recovers a causal speed-fuel elasticity of 2.57 (2.74 in discrete events), nearly doub
    
[^253]: 基于互惠循环转换的跨视图原型校准：面向不完整与噪声多视图聚类

    Cross-View Prototype Calibration via Reciprocal Cyclic Transitions for Incomplete and Noisy Multi-View Clustering

    [https://arxiv.org/abs/2612.32852](https://arxiv.org/abs/2612.32852)

    提出ReCAP框架，通过互k近邻图对比学习与样本介导的循环转换，在无需数据填补的情况下实现缺失与噪声多视图聚类中的跨视图原型互惠校准。

    

    多视图聚类旨在从同一对象的异构视图中挖掘一致的聚类结构。基于原型的方法利用语义原型概括每个视图的簇，并在视图之间进行对齐。然而，缺失视图和特征噪声会扭曲局部邻域结构并使视图特定的原型发生偏移，导致跨视图对应关系变得模糊，且容易产生多对一的匹配。因此，在这种退化条件下建立可靠且互惠的原型对应关系仍然极具挑战性。我们提出ReCAP，这是一个在缺失和噪声环境下无需数据填补的跨视图原型互惠循环校准框架。ReCAP首先应用互k近邻图对比学习来保留可靠的局部邻域并稳定原型估计，随后构建样本介导的循环转换，将概率质量从每个源原型传播（原文摘要在此处截断）。

    arXiv:2612.32852v1 Announce Type: new  Abstract: Multi-view clustering aims to uncover a consensus cluster structure from heterogeneous views of the same objects. Prototype-based methods summarize the clusters of each view with semantic prototypes and align them across views. However, missing views and feature noise distort local neighborhood structures and shift view-specific prototypes, rendering cross-view correspondences ambiguous and prone to many-to-one matches. Establishing reliable and reciprocal prototype correspondences under such degradation therefore remains challenging. We propose ReCAP, an imputation-free framework for Reciprocal Cyclic cAlibration of cross-view Prototypes under incomplete and noisy settings. ReCAP first applies mutual k-nearest-neighbor graph contrastive learning to preserve reliable local neighborhoods and stabilize prototype estimation. It then constructs sample-mediated cyclic transitions that propagate probability mass from each source prototype thro
    
[^254]: 香农的标尺：测量数据中的可学习结构

    Shannon's Ruler: Measuring Learnable Structure in Data

    [https://arxiv.org/abs/2612.32776](https://arxiv.org/abs/2612.32776)

    本文重新校准香农的冗余度标尺，基于神经网络信息增益随数据规模增长所呈现的双线性“记忆—结构转变”现象，提出Structance度量来量化有限数据中的可学习结构，并衡量模型归纳偏置与数据结构的匹配程度。

    

    一个数据集的结构化程度究竟如何？75多年前，克劳德·香农曾对书面英语提出过类似的问题。他的标尺是冗余度，而他的预测者是人类。如今，以神经网络作为预测者，我们重新校准了香农的标尺，并提出了Structance（结构度）——一种衡量有限数据中可学习结构的度量方法。在多样化的数据集和模型架构上，我们发现神经网络的信息增益随数据集规模的增长呈现两个斜率不同的近似线性区间。我们将这一现象称为“记忆—结构转变”（Memory–Structure Transition）。我们将Structance定义为信息增益在第二个区间的斜率与理想第一个区间斜率之比。这一重新校准使我们能够测量有限数据中的可学习结构，并揭示模型的归纳偏置与数据结构的匹配程度。最后，以Transformer作为固定的模型家族，我们将不同类型的语言置于统一的Structance规则之下进行比较。

    arXiv:2612.32776v1 Announce Type: new  Abstract: How structured is a dataset? More than 75 years ago, Claude Shannon asked a similar question about written English. His ruler was redundancy, and his predictors were humans.Today, with neural networks as predictors, we recalibrate Shannon's ruler and introduce Structance, a measure of learnable structure in finite data. Across diverse datasets and model architectures, we discover that information gain of neural networks grows with dataset size in two approximately linear regimes with distinct slopes. We call this phenomenon the Memory--Structure Transition. We define Structance as the ratio of the second-regime slope of information gain to the ideal first-regime slope. This recalibration allows us to measure learnable structure in finite data and reveals how well a model's inductive biases match the structure of the data. Finally, using Transformers as a fixed model family, we place different types of language on a common Structance rule
    
[^255]: Surge-RSI：将前沿模型作为后训练研究者的基准测试

    Surge-RSI: Benchmarking Frontier Models as Post-Training Researchers

    [https://arxiv.org/abs/2612.32598](https://arxiv.org/abs/2612.32598)

    该论文提出了Surge-RSI基准，让AI智能体在12小时和1万美元预算内对生产级大模型进行后训练，并使用领域专家撰写的非公开任务和评分细则来评估其递归自我改进能力。

    

    前沿实验室目前报告的模型已达到其自身设定的AI自我改进和关键领域自动化研发的门槛，而后训练模型正是此类研发工作的组成部分。我们提出Surge-RSI（RSI：递归自我改进），在该基准中，一个AI智能体获得12小时时间和1万美元的计量预算，用于对一个已发布的生产模型Inkling 2 Small（5940亿参数，170亿激活参数）进行后训练，以应对四个专业工作基准测试之一。这笔预算还可用于支付教师模型和评分模型的费用。智能体的得分由其最后提交的模型检查点在未提供的任务上相对于未训练模型的性能提升来衡量。据我们所知，这是唯一一个为智能体提供由领域专家针对所评分工作类型撰写的任务的此类基准，每个任务都带有评分细则，且来自非公开数据集（每个基准包含1,268至7,971个任务，用于训练和验证）。在五个智能体的20次运行中（其中一个是Inkling 2 Small训练自身），四次完整……

    arXiv:2612.32598v1 Announce Type: new  Abstract: Frontier labs now report models that meet their own thresholds for AI self-improvement and for automated R&D in key domains, and post-training a model is one piece of such R&D. We present Surge-RSI (RSI: recursive self-improvement), in which an AI agent gets 12 hours and a metered $10,000 to post-train a released production model, Inkling 2 Small (594 billion parameters, 17 billion active), for one of four professional-work benchmarks. The balance also pays for a teacher and grader model. The agent is scored by the lift of its last submitted checkpoint over the untrained model on tasks it is not given. To our knowledge, ours is the only such benchmark that gives the agent tasks written by domain experts for the kind of work being scored, each with a grading rubric, from non-public datasets (1,268 to 7,971 tasks per benchmark, for training and validation). In 20 runs by five agents, one of them Inkling 2 Small training itself, four full-p
    
[^256]: RadoGen：基于临床奖励与跨模型不确定性检查的放射学报告生成

    RadoGen: Clinically Rewarded Radiology Report Generation with Cross-Model Uncertainty Checking

    [https://arxiv.org/abs/2612.32074](https://arxiv.org/abs/2612.32074)

    RadoGen通过临床指标奖励微调报告生成器，并利用跨模型交叉检查门控自动发现生成报告与检测器结果之间的矛盾，将其标记为“不确定”以供人工审查，从而提升胸片报告的临床可靠性。

    

    高检查量和不可避免的阅片者误差制约着胸片报告的质量。报告生成器和图像分类器通常是分开开发和评估的，因此生成报告的疾病级别断言与检测器的概率很少被比较，两者的分歧往往被忽视。RadoGen将这些跨模型分歧显现为明确的审查信号。报告生成器采用自我批判序列训练，针对RadCliQ-v1（一个拟合放射科医生错误计数的临床复合指标）进行微调，同时一个已发表的元数据感知检测器结合患者人口统计信息读取同一张影像。针对每个疾病的交叉检查门控协调两个输出：结果一致时直接通过，报告未提及时遵循检测器的判断，出现矛盾时标记为“不确定”以供审查。在72份报告的CheXpert Plus验证子集上，微调提高了RaTEScore（一种未参与训练的实体感知指标）……

    arXiv:2612.32074v1 Announce Type: cross  Abstract: High study volumes and unavoidable reader error constrain chest radiograph reporting. Report generators and image classifiers are usually developed and evaluated separately, so a generated report's condition-level assertions and a detector's probabilities are seldom compared, and disagreements can go unnoticed. RadoGen surfaces these cross-model disagreements as an explicit review signal. A report generator is fine-tuned with self-critical sequence training against RadCliQ-v1, a clinical composite fitted to radiologist error counts, while a published metadata-aware detector reads the same radiograph alongside patient demographics. A per-condition cross-check gate reconciles the two outputs, passing agreement through, deferring to the detector when the report is silent, and routing contradictions as Uncertain for review. On a 72-report CheXpert Plus validation subset, fine-tuning raises RaTEScore, an entity-aware metric not used in trai
    
[^257]: 从权重空间手术到对比过滤：LoRA微调漂移的事后修复

    From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift

    [https://arxiv.org/abs/2612.31817](https://arxiv.org/abs/2612.31817)

    本文发现多个自主权重编辑智能体独立运行均收敛到同一个作用于LoRA输入因子的闭式算子，并据此提出对比协方差过滤（CCF），可在保持任务准确率的同时有效修复4B至27B大模型的LoRA微调漂移，将通用文本KL漂移最多降低94%。

    

    LoRA微调能够快速将开源权重的语言模型适配到新领域，但往往会损害通用推理能力、指令遵循和安全性对齐。近期基于权重空间编程的智能体通过基于内部激活的无梯度权重更新来纠正小型合成缺陷，但它们能否扩展到数十亿参数规模的大语言模型、或能否产出可复用的算法，尚不清楚。我们在留出评估协议下，评估了自主权重编辑智能体在4B至27B参数的大语言模型上进行程序化CAD生成的表现。结果表明，无梯度权重编辑无法从零开始为新任务（CAD技能）进行自我提升，但能有效纠正4B、8B和27B模型上的灾难性微调漂移，在保持任务准确率的同时，将通用文本的KL散度漂移最多降低94%。对这些运行过程的审计显示，多个相互独立的智能体运行最终都收敛到同一个作用于LoRA输入因子的闭式算子，我们将其形式化为对比协方差过滤（Contrastive Covariance Filtering, CCF）。

    arXiv:2612.31817v1 Announce Type: cross  Abstract: LoRA fine-tuning rapidly adapts open-weight language models to new domains, but often harms general reasoning, instruction following, and safety alignment. Recent weight-space programming agents perform gradient-free weight updates based on internal activations to correct small synthetic bugs, yet it remained unclear whether they scale to multi-billion-parameter LLMs or yield a reusable algorithm. We evaluate autonomous weight-editing agents on 4B-27B LLMs for programmatic CAD generation under a held-out evaluation protocol. Gradient-free weight editing fails to bootstrap new CAD skills from scratch, but effectively corrects catastrophic fine-tuning drift on 4B, 8B, and 27B models, reducing general-text KL drift by up to 94% while maintaining task accuracy. Auditing these runs shows that independent agent runs converge on the same closed-form operator on the LoRA input factor, which we formalize as Contrastive Covariance Filtering (CCF
    
[^258]: 正规半空间学习的空间通信复杂度

    Spatial Communication Complexity of Proper Halfspace Learning

    [https://arxiv.org/abs/2612.31662](https://arxiv.org/abs/2612.31662)

    本文在按传输距离计费的通信模型下，证明了齐次半空间的正规与非正规不可知学习均具有最优的最坏情况期望代价 $\Theta(D^{1+1/p})$ 比特-米，并构造了一类条件标签分布，其中正规学习仍需此代价而非正规学习可零通信完成。

    

    我们研究在 $\mathbb{R}^D$ 中对齐次半空间进行不可知学习所需的通信量，其中每传输一个比特都按其传播距离计费。对于每个物理维度 $p$，我们在 $\mathbb{R}^p$ 中给出了 $\Theta(D)$ 个彼此距离为单位间隔的终端上的特征边缘分布，使得在这些分布上，无论正规学习还是非正规学习，在所有条件标签分布下的最坏情况期望代价均为最优的 $\Theta(D^{1+1/p})$ 比特-米。这些界对任何充分小的正超额风险以及任意高的置信度都成立。学习者可以预先选择终端位置、网络结构和输出位置；即使每个终端被赋予其精确的条件标签概率，下界仍然成立。此外，我们还展示了具有相同特征边缘分布的一类受限的条件标签分布族，对于该分布族，正规学习仍需 $\Theta(D^{1+1/p})$ 比特-米的代价，而非正规学习则无需任何通信。

    arXiv:2612.31662v1 Announce Type: new  Abstract: We study the communication required for agnostic learning of homogeneous halfspaces in $\mathbb{R}^D$ when each transmitted bit is charged by the distance it travels. For each physical dimension $p$, we give feature marginals on $\Theta(D)$ unit-separated terminals in $\mathbb{R}^p$ for which both proper and improper learning have optimal worst-case expected cost $\Theta(D^{1+1/p})$ bit-meters, over all conditional label distributions. The bounds hold for any sufficiently small positive excess risk and arbitrarily high confidence. The learner may choose the terminal positions, network, and output location in advance; the lower bounds remain valid when each terminal is given its exact conditional label probabilities.   We also exhibit a restricted family of conditional label distributions with the same feature marginals for which proper learning still costs $\Theta(D^{1+1/p})$ bit-meters, while improper learning requires no communication.
    
[^259]: 脓毒症预测何时先于治疗？ICU基准中的回顾性发病机制、电子健康档案时间线与床旁警报工作负荷

    When Does Sepsis Prediction Precede Treatment? Retrospective Onset Mechanics, EHR Timelines, and Bedside Alert Workload in ICU Benchmarks

    [https://arxiv.org/abs/2612.31438](https://arxiv.org/abs/2612.31438)

    该论文以MIMIC-III为基准并跨越电子健康档案系统厂商更替时期，通过形式化运行级联、量化医嘱日期粗化与警报工作负荷约束，系统评估了脓毒症预警中预测能否先于临床处置及其可评估性的运行机制。

    

    目标：评估监测覆盖率、临床流程锚点和警报工作负荷约束如何决定脓毒症早期预警的估计性能与可评估性。材料与方法：以MIMIC-III作为可复现的基准平台，涵盖电子健康档案系统从CareVue时代（2001-2008年开发阶段）到MetaVision时代（2008-2012年前瞻性回放审计）的厂商更替（共8,254例首次住院；97,700个时间窗口；患病率0.694%），我们在第19-30小时期间评估了8种预测架构。我们形式化了运行级联，量化了医嘱日期粗化问题，并在12小时警报抑制条件下评估了警报前沿。结果：在408例符合操作定义的Sepsis-3住院病例（S=1）中，257例（63.0%）在第36小时之后才出现发病（V=0）。在151例被覆盖的住院病例（V=1）中，100例（66.2%）被分配到首个时间区间（T_susp - T_S3位于[24h, 25h)区间内），这在结构上保证了其符合疑似前阶段的入选条件；其余51例中还有50例同样符合条件（O=1: 150/15...

    arXiv:2612.31438v1 Announce Type: cross  Abstract: Objectives: To evaluate how surveillance coverage, clinical-process anchors, and alert workload constraints govern estimated performance and evaluability in sepsis early warning.   Materials and Methods: Using MIMIC-III as a reproducible benchmark substrate spanning an inter-era EHR vendor transition from CareVue (2001-2008 development) to MetaVision (2008-2012 prospective-replay audit; 8,254 first stays; 97,700 windows; prevalence 0.694%), we evaluated 8 predictive architectures during hours 19-30. We formalized an operational cascade, quantified order date coarsening, and evaluated alert frontiers under 12-hour alert suppression.   Results: Among 408 operational Sepsis-3 stays (S=1), 257 (63.0%) developed onset after hour 36 (V=0). Among 151 covered stays (V=1), 100 (66.2%) were first-bin assigned (T_susp - T_S3 in [24h, 25h)), structurally guaranteeing pre-suspicion eligibility; 50 of the remaining 51 were also eligible (O=1: 150/15
    
[^260]: DynaCAST：面向长时程语言智能体的基于干预的基础状态

    DynaCAST: Intervention-Grounded State for Long-Horizon Language Agents

    [https://arxiv.org/abs/2612.30799](https://arxiv.org/abs/2612.30799)

    DynaCAST 通过在可重置环境中执行目标、物理世界和路径干预来生成受控未来，为长时程语言智能体构建以干预为根基的持久目标、世界与计划状态，并实现组件级目标对全局递归度量的精确加性归因。

    

    长时程语言智能体需要紧凑的持久状态，以保留过去经验中与未来决策相关的差异。现有的记忆目标强调保留或预测，却没有指明当目标、世界状况或计划发生变化时，哪些状态差异才应当被重视。学习这样一种准则还需要跨历史比较开放式的语言动作，并使各组件特有的目标能够归因于一个全局递归度量。我们提出了 DynaCAST，它通过在可重置环境中执行的目标干预、物理世界干预和路径干预所生成的受控未来，为持久的目标、世界和计划寄存器提供基础。我们通过规范动作类和冻结的参数绑定分布使这些未来具有可比性，并从共享的传输耦合和共同的最大化控制中推导出全局与组件级的 Bellman 目标，从而为全局度量提供精确的加性归因。

    arXiv:2612.30799v1 Announce Type: cross  Abstract: Long-horizon language agents need compact persistent state that preserves distinctions in past experience relevant to future decisions. Existing memory objectives emphasize retention or prediction without specifying which state differences should matter when goals, world conditions, or plans change. Learning such a criterion also requires comparing open-ended language actions across histories and keeping component-specific targets attributable to a global recursive metric. We introduce DynaCAST, which grounds persistent goal, world, and plan registers in controlled futures generated by executable goal, physical-world, and route interventions in resettable environments. We make these futures comparable through canonical action classes and frozen argument-binding distributions, and derive global and component Bellman targets from shared transport couplings and a common maximizing control, providing exact additive attribution of the globa
    
[^261]: 通过几何条件化分支与进化的代码即策略

    Code as Policies via Geometry-Conditioned Branching and Evolution

    [https://arxiv.org/abs/2612.30258](https://arxiv.org/abs/2612.30258)

    提出了LOGIC框架，通过几何条件化的假设分支与进化机制，利用大语言模型从任务指令合成参数化的机器人控制程序，并借助环境执行反馈不断修正搜索空间以迭代优化策略。

    

    从语言合成机器人控制程序需要物体位姿本身无法提供的几何信息，包括功能方向和交互位置。我们提出了LOGIC，一个几何条件化的策略合成框架，它将任务指令映射到一个围绕几何假设和任务相关控制参数构建的搜索空间。对于每个假设，大语言模型（LLM）构建执行计划，识别执行该计划所需的参数，并生成参数化的控制程序。环境回放同时指导参数优化和在假设条件下的程序选择。执行反馈还会对搜索空间本身进行细化：失败引导对几何假设和任务相关参数化的修正，从而定义后续的策略候选。随后在修正后的空间内生成并优化新程序。这种搜索空间构建与执行的结合...

    arXiv:2612.30258v1 Announce Type: cross  Abstract: Synthesizing robot-control programs from language requires geometric information that object poses alone do not provide, including functional directions and interaction locations. We introduce LOGIC, a geometry-conditioned policy synthesis framework that maps task instructions to a search space structured around geometric hypotheses and task-relevant control parameters. For each hypothesis, an LLM constructs an execution plan, identifies the parameters needed to carry it out, and generates parameterized control programs. Environment rollouts guide both parameter optimization and selection among hypothesis-conditioned programs. Execution feedback also refines the search space itself: failures guide revisions to the geometric hypotheses and task-relevant parameterizations that define subsequent policy candidates. New programs are then generated and optimized within this revised space. This combination of search-space construction, execut
    
[^262]: 树突门控与持续性活动使模型循环网络实现有效的局部学习

    Dendritic gating and persistent activity enable effective local learning in model recurrent networks

    [https://arxiv.org/abs/2612.30184](https://arxiv.org/abs/2612.30184)

    该论文提出了一种时空局部学习规则，借助树突门控和持续性活动两大机制，使循环网络无需近似梯度下降即可达到与BPTT相当的分类性能，并在噪声环境和二值神经元与突触条件下保持稳健有效。

    

    理解网络自身的动力学如何支持有效的局部学习，是建模皮层学习机制以及实现硬件中节能学习的核心挑战。本文引入了一种在空间和时间上均为局部性的学习规则，该规则能够教会模型循环网络通过自身的动力学到达并维持任务相关的状态。在训练过程中，一个瞬态的监督信号引导网络的活动，随后每个突触仅利用当时可获得的信号进行更新。在不近似梯度下降的情况下，该规则在图像分类任务中可以达到与时间反向传播（BPTT）相当的性能，所得到的网络对噪声具有容忍性，并且即使当神经元状态和突触均为二值时仍保持竞争力。该方案的有效性依赖于两个关键机制：首先，非线性树突分支对循环信号和突触更新进行门控，使得网络的有效耦合及其变化都依赖于……

    arXiv:2612.30184v1 Announce Type: new  Abstract: Understanding how a network's own dynamics can support effective local learning is a central challenge for modeling cortical learning and for energy-efficient learning in hardware. Here we introduce a rule that is local in space and time and teaches model recurrent networks to reach and hold task-informed states through their own dynamics. During training, a transient supervisory signal steers the network's activity, and each synapse then changes using only signals available to it at that time. Without approximating gradient descent, the rule can match backpropagation through time in image classification, yields networks that are tolerant to noise, and remains competitive when both neuronal states and synapses are binary. The effectiveness of this scheme depends on two key mechanisms. First, nonlinear dendritic branches gate recurrent signals and synaptic updates, so that the network's effective couplings and their changes both depend on
    
[^263]: 超越显式群作用的商：基于局部几何学习变量等价性

    Quotients Beyond Explicit Group Actions: Learning Variable Equivalence with Local Geometry

    [https://arxiv.org/abs/2612.30001](https://arxiv.org/abs/2612.30001)

    该论文提出了一种无需显式群作用、直接从观测数据中学习商映射的表示学习方法，利用局部几何结构（光滑水平集、微分与黎曼度量）来刻画任务相关、上下文相关乃至非几何性的变量等价关系。

    

    学习等价类通过识别代表同一输入的不同实现方式来消除冗余。现有的基于群的等价方法通过共享的变换结构来容纳冗余变化，使用显式的群作用来定义等价类及其商几何。这将所得的等价关系限制为仅由该群作用生成的等价类，从而限制了依赖任务、上下文和具体实现的或非几何性质的等价关系。我们提出了一种新颖的表示学习方法，通过为等价的实现分配共享坐标，直接从观测结果中学习商映射，而无需借助显式的群作用来刻画等价关系。在连续域中，学习到的商映射将等价类实现为光滑的水平集，其微分与黎曼度量定义了切空间和正交分解，从而产生……

    arXiv:2612.30001v1 Announce Type: new  Abstract: Learning equivalence classes removes redundancy by identifying different realizations that represent the same input. Existing group-based equivalence methods accommodate redundant variation through a shared transformation structure, using explicit group actions to define both the equivalence classes and their quotient geometry. This restricts the resulting equivalence to classes generated by that action, limiting task-, context-, and realization-dependent or non-geometric equivalence. We propose a novel approach to representation learning that learns a quotient map directly from observed outcomes, without requiring an explicit group action to characterize equivalence, by assigning shared coordinates to equivalent realizations. In continuous domains, the learned quotient map realizes equivalence classes as smooth level sets, with its differential and the Riemannian metric defining the tangent spaces and orthogonal decomposition, yielding 
    
[^264]: 散斑、观测与相干干扰：从相干无线测量中学习的样本复杂度

    Speckle, Looks, and Coherent Nuisance: The Sample Complexity of Learning from Coherent Wireless Measurements

    [https://arxiv.org/abs/2612.29951](https://arxiv.org/abs/2612.29951)

    该论文量化了毫米波雷达人体姿态估计在人群分布变化下的极小化极大遗憾，证明在无目标数据时经由条件先验传播到不可见身体部位的偏差不可避免，其遗憾由量级为 (σ²)^η_J 的传播因子与量级为 1/N 的估计因子之积刻画。

    

    毫米波雷达通过跨身体部位异构、跨帧间歇、且会因姿态本身遮挡而被抹除的信息来感知人体姿态。基于此类数据训练的估计器会从训练先验中“借用”其无法测量的身体部位；当人群分布发生变化而传感器保持不变时，这种变化通过两条通道传导至这些不可测部位：一是可见部位的收缩偏差经由条件先验传播，二是条件先验本身的变化。对于高斯先验，在没有目标数据的情况下，这种传播偏差在极小化极大意义下不可避免，其极小化极大遗憾是两个因子的乘积：一个是量级为 (σ²)^η_J 的传播因子（其中 η_J < 2 为信息的下尾指数，σ² 为噪声水平），另一个是关于无标注目标观测量数目 N 的量级为 1/N 的估计因子；将该遗憾减半，需要付出双倍的目标数据，或相当于 3.01/η……（摘要原文在此处被截断）

    arXiv:2612.29951v1 Announce Type: new  Abstract: Millimeter-wave radar senses human pose through information that is heterogeneous across body parts, intermittent across frames, and erased by the pose itself through occlusion. An estimator trained on such data borrows the parts that it cannot measure from the training prior, and when the population changes while the sensor does not, the change reaches these parts through two channels: the shrinkage bias of the visible parts, propagated through the conditional prior, and a change of the conditional prior itself. For Gaussian priors, the propagated bias is unavoidable in the minimax sense without target data, and its minimax regret is the product of a propagation factor of order ({\sigma}2)\b{eta}J , where \b{eta}J < 2 is the lower-tail exponent of the information and {\sigma}2 the noise level, and an estimation factor of order 1/N in the number of unlabelled target observations; halving it costs either twice the target data or 3.01/\b{e
    
[^265]: ASPIRE：一种基于广义Schur补吸收的权重空间编程系统

    ASPIRE: A Weight-Space Programming System via Generalized Schur-Complement Absorption

    [https://arxiv.org/abs/2612.29914](https://arxiv.org/abs/2612.29914)

    ASPIRE提出了一个基于广义Schur补吸收的权重空间编程框架，通过识别预训练神经网络中的功能冗余神经元并计算补偿性权重更新，实现新行为的精确写入同时保留现有能力。

    

    我们提出了ASPIRE，一个用于权重空间编程的数学框架，它利用Schur补来发现并利用预训练神经网络中的功能冗余。深度神经网络长期以来被视为黑盒，其学习到的能力分布并纠缠在数百万甚至数十亿个参数之中。即使能够完全访问其权重，仍然难以确定新行为可以写入何处、相应的权重应如何修改，以及如何保留已有能力。我们的关键洞察是：即使是完全活跃的神经元，当它们的集体贡献能够被其他神经元重构时，也可能在功能上是冗余的。基于这一观察，我们开发了广义Schur补吸收，它量化了腾出所选神经元的代价，并计算补偿性的权重更新，以在指定的局部条件下最小化重构误差。

    arXiv:2612.29914v1 Announce Type: new  Abstract: We propose ASPIRE, a mathematical framework for weight-space programming that uses the Schur complement to uncover and exploit functional redundancy in pretrained neural networks. Deep neural networks have long been regarded as black boxes, with their learned capabilities distributed and entangled across millions or billions of parameters. Even with full access to their weights, it remains difficult to determine where a new behavior can be written, how the corresponding weights should be modified, and how existing capabilities can be preserved. Our key insight is that even fully active neurons can be functionally redundant when their collective contribution can be reconstructed by other neurons. Building on this observation, we develop Generalized Schur-Complement Absorption (G-Schur), which quantifies the cost of vacating selected neurons and computes compensatory weight updates that minimize reconstruction error under a specified local
    
[^266]: KDDM：库尔莫托决策扩散模型

    KDDM:Kuramoto Decision Diffusion Models

    [https://arxiv.org/abs/2612.29864](https://arxiv.org/abs/2612.29864)

    本文提出KDDM，一种受物理启发的决策扩散模型，通过库尔莫托同步动力学将时空依赖性显式编码进扩散的前向与反向过程，在不牺牲轨迹质量的前提下从理论上优于以往方法。

    

    基于扩散的决策方法因能够生成丰富、多模态的轨迹而呈现出爆炸式的发展。然而，现有框架通过随机加噪抹去了机器人数据中的结构信息，而这种结构对于动作的流畅性和非短视规划至关重要，随后又仅以概率方式对其进行去噪或恢复。本文旨在解决在不牺牲轨迹质量的前提下，将时空依赖性融入扩散过程（即前向和反向过程）的问题。在Song等人工作的基础上并加以改进，我们提出了KDDM，一种受物理启发的扩散范式，通过基于库尔莫托模型的同步机制显式地编码信息。通过两个巧妙的技巧来调和朗之万动力学与库尔莫托动力学相互交织的演化链，我们证明了KDDM能够优雅地收敛到期望的结果，并在理论上优于先前的方法。此外，我们还将KDDM扩展到ODE加速（采样）……

    arXiv:2612.29864v1 Announce Type: cross  Abstract: Diffusion-based decision making has seen explosive popularity due to the ability in producing rich, multimodal trajectories. However, existing frameworks erase the structure of robotic data, which is critical for action fluidity and non-myopic planning, through stochastic noising, then denoise or recover it only probabilistically. This paper aims to address the problem of incorporating spatio-temporal dependencies into the diffusion processes (i.e., forward and reverse), without sacrificing trajectory quality. Building upon and improving the work of Song et al., we propose KDDM, a physics-inspired diffusion paradigm that explicitly encodes the information through Kuramoto-based synchronization. By two neat tricks to harmonize the intertwined chains of Langevin and Kuramoto dynamics, we prove that KDDM elegantly converges to the desired outcome and theoretically outperforms prior approaches. Furthermore, we extend KDDM to ODE-accelerate
    
[^267]: GMAtari：一个具有标准化接口和评估的Atari基准测试

    GMAtari: An Atari Benchmark With Standardized Interface and Evaluation

    [https://arxiv.org/abs/2612.29626](https://arxiv.org/abs/2612.29626)

    GMAtari提出了一个具有标准化接口和统一评估协议的Atari基准测试，通过让基准框架调用智能体来颠覆传统的智能体-环境关系，并以学习期间每分钟平均奖励作为统一指标，确保不同算法的结果可直接比较。

    

    街机学习环境（ALE）是强化学习研究的经典环境，大量工作集中在40万帧和2亿帧的训练机制上。然而，由于环境配置、训练协议和统计分析方面的差异，已发表的结果往往无法直接比较。我们提出了GMAtari，这是一个旨在加速从单一经验流中学习的算法的开发和可靠评估的基准测试。我们通过引入标准化接口颠覆了传统的智能体-环境关系，在该接口中，基准测试框架调用智能体并驱动环境交互。该框架实现在单个文件中，软件依赖极少，确保了不同智能体实现之间一致的环境交互、日志记录和评分。我们将单游戏性能定义为学习期间每分钟的平均奖励，而无需单独的测试阶段。

    arXiv:2612.29626v1 Announce Type: new  Abstract: The Arcade Learning Environment (ALE) is a canonical environment for reinforcement learning research, with substantial work centered on 400k- and 200M-frame regimes. However, published results are often not directly comparable due to differences in environment configuration, training protocols, and statistical analysis. We introduce GMAtari, a benchmark designed to accelerate the development and reliable evaluation of algorithms that learn from a single stream of experience. We invert the conventional agent-environment relationship by introducing a standardized interface where the benchmark harness calls the agent and drives environment interaction. The harness is implemented in a single file with minimal software dependencies and ensures consistent environment interaction, logging, and scoring across agent implementations. We define single-game performance as the average reward per minute during learning, without separate testing phases
    
[^268]: 基于 $\ell_1$ 扩散的快速局部图聚类

    Fast Local Graph Clustering via $\ell_1$ Diffusion

    [https://arxiv.org/abs/2612.29304](https://arxiv.org/abs/2612.29304)

    该论文提出利用轻量级分类器估计节点簇隶属度并结合图拓扑先验，通过可消除扩散强度的加权 $\ell_1$ 扩散（等价于最短路径度量）实现无需迭代求解器的快速局部图聚类。

    

    局部图聚类旨在不处理整个图的情况下，找到一个或多个种子节点周围的簇。当节点携带辅助信息（如属性、标签或元数据）时，现有方法通常在运行基于流的扩散之前通过对图进行重加权来整合这些信息。这种整合辅助信息的方法能够提高聚类质量，但扩散估计仍然需要迭代求解器。我们提出了一种更快的替代方法，使用轻量级分类器来估计节点级的簇隶属度分数。结合图拓扑结构，这些分数定义了一个先验，用于判断哪些边可能位于目标簇内部。我们没有固定边的扩散强度，而是在该先验下将扩散强度与流进行联合优化。消除这些扩散强度后，得到一个加权 $\ell_1$ 扩散，其边代价定义了一个最短路径度量。在单种子、均匀容量的设置下……

    arXiv:2612.29304v1 Announce Type: cross  Abstract: Local graph clustering aims to find the cluster around one or more seed nodes without processing the entire graph. When nodes carry side information, such as attributes, labels, or metadata, existing methods commonly incorporate it by reweighting the graph before running a flow-based diffusion. Such an approach of incorporating side information improves clustering quality, but the diffusion estimation still requires an iterative solver.   We propose a faster alternative that uses a lightweight classifier to estimate node-level cluster-membership scores. Combined with the graph topology, these scores define a prior over which edges are likely to lie within the target cluster. Rather than fixing the edge diffusion strengths, we optimize them jointly with the flow under this prior. Eliminating these strengths yields a weighted $\ell_1$ diffusion whose edge costs define a shortest-path metric. In the single-seed, uniform-capacity setting, 
    
[^269]: 对齐与折叠：网络在学习之前做了什么

    Aligning and Folding: What Networks Do Before They Learn

    [https://arxiv.org/abs/2612.28867](https://arxiv.org/abs/2612.28867)

    该论文提出将所有神经网络架构统一为“对齐”与“折叠”两种基本过程的交替——卷积网络、Transformer 和 Mamba 等状态空间模型均是其子族——使研究者无需训练即可判断某架构能否在给定预算内实现任务，并指导架构家族中的选型。

    

    架构通常按名称来组织，这掩盖了一个基本问题：它们究竟是由哪些可复用的组件组装而成的？我们给出的回答是：一个网络是两个过程的交替。“对齐” 在可比较的坐标系中、于任意支撑之上暴露出模式；“折叠” 则组合这些响应，并可能合并某些区分。卷积网络、Transformer 和状态空间混合器都是这一统一类的子族：残差块、预归一化的 Transformer 块以及 Mamba-130M 的混合器，与其翻译得到的程序在前向输出值和逐参数梯度上均达到 $10^{-10}$ 量级的一致。这一类结构旨在在训练之前回答两个问题：某个架构能否在声明的预算内实现给定任务，以及在预先声明的架构家族中应当选择哪一个。两个经验原则使这一表述变得精确。其一，信息即模式：一个任务由标签的有限多个可容许模式所生成……

    arXiv:2612.28867v1 Announce Type: new  Abstract: Architectures are usually organized by name, which hides an elementary question: what are the reusable pieces from which they are assembled? We answer that a network is an alternation of two processes. An align exposes patterns on arbitrary supports in comparable coordinates; a fold combines responses and may identify distinctions. Convolutional networks, transformers, and state-space mixers are sub-families of this single class: residual blocks, a pre-norm transformer block, and the mixer of Mamba-130M agree with their translated programs to the order of $10^{-10}$ in forward values and per-parameter gradients. The class is built to answer two questions before training: whether an architecture can realize a task within a declared budget, and which architecture in a predeclared family should be chosen. Two empirical principles make this precise. Information is pattern: a task is generated by finitely many admissible patterns of a label-i
    
[^270]: 不必担忧未来，活在当下：FNO已是学习随机偏微分方程的强大基线模型

    Don't Worry About the Future, Live in the Present: FNO Is Already a Strong Baseline for Learning SPDEs

    [https://arxiv.org/abs/2612.27907](https://arxiv.org/abs/2612.27907)

    该研究揭示了FNO在SPDE学习中的欠佳表现源于输入完整布朗轨迹导致的提升层信息瓶颈，并提出以瞬时布朗增量为输入的FNO-CF，无需先验知识即可将性能提升至多一个数量级并超越NORS。

    

    在学习随机偏微分方程（SPDE）时，傅里叶神经算子（FNO）通常表现不如SPDE专用模型，例如基于正则性结构的神经算子（NORS）。我们发现FNO表现欠佳的主要原因在于先前的研究在每个时空点都提供完整的布朗轨迹，这在提升层中造成了信息瓶颈。我们证明了该瓶颈会给FNO的误差带来严格为正的下界。为避免这种信息损失，我们提出了带因果特征的FNO（FNO-CF），它以瞬时布朗增量为输入。FNO-CF无需任何关于SPDE的先验知识，即可将性能较FNO提升至多一个数量级，甚至在奇异的动态Φ⁴₂模型上超越NORS。尽管FNO-CF已足以挑战NORS，我们还表明NORS在不同噪声分辨率下的欠佳表现同样源于之前的……

    arXiv:2612.27907v1 Announce Type: new  Abstract: In learning stochastic partial differential equations (SPDEs), the Fourier neural operator (FNO) usually underperforms SPDE-specific models such as the neural operator with regularity structure (NORS). We find that the weak performance of FNO stems mainly from previous studies supplying the entire Brownian trajectory at every space-time point, which creates an information bottleneck in the lifting layer. We prove that this bottleneck imposes a strictly positive lower bound on the error of FNO. To avoid this information loss, we propose FNO with causal features (FNO-CF), which takes the instantaneous Brownian increment as input. FNO-CF requires no prior knowledge of the SPDE while improving on FNO by up to an order of magnitude and even surpassing NORS on the singular dynamical $\boldsymbol{\Phi}^4_2$ model. Although FNO-CF already challenges NORS, we show that the weak performance of NORS across noise resolutions also arises because prev
    
[^271]: NOMUS-preview：面向通用仿真的神经算子模型

    NOMUS-preview, A Neural Operator Model for Universal Simulation

    [https://arxiv.org/abs/2612.27896](https://arxiv.org/abs/2612.27896)

    NOMUS-preview是一个约30亿参数的通用物理计算框架，通过结合神经物理核心与多路径数值协作引擎，实现了覆盖流体力学、固体力学、材料科学、波传播、颗粒流和等离子体物理等多个领域的通用物理仿真。

    

    构建一个跨越流体力学、固体力学、材料科学、波传播、颗粒流和等离子体物理的通用物理基础模型仍然十分困难：物理输入涵盖异构的空间表示形式，动力学耦合多尺度相互作用，且严格的精度约束与计算吞吐量相互竞争。我们提出NOMUS-preview，一个将神经物理核心与多路径数值协作引擎相结合的通用物理计算框架。该神经核心拥有约30亿参数，隐藏维度为2,048，共包含24个混合层。六个异构编码器将不同的输入模态映射到统一的物理潜空间中，同时保留几何与拓扑结构；四个并行分支（多尺度神经算子、空间注意力、选择性时间状态空间模型和物理耦合）推进潜空间动力学，随后由多尺度解码器和物理一致性模块进行处理。

    arXiv:2612.27896v1 Announce Type: new  Abstract: Building a universal physical foundation model across fluid dynamics, solid mechanics, materials science, wave propagation, granular flow, and plasma physics remains difficult: physical inputs span heterogeneous spatial representations, dynamics couple multiscale interactions, and strict accuracy constraints compete with throughput. We present NOMUS-preview, a universal physical computation framework that combines a neural physics core with a multi-path numerical collaboration engine. The neural core has approximately 3B parameters with a hidden dimension of 2,048 across 24 hybrid layers. Six heterogeneous encoders map distinct input modalities into a unified physical latent space while preserving geometry and topology; four parallel branches (multiscale neural operators, spatial attention, selective temporal state space models, and physics coupling) advance the latent dynamics, followed by multiscale decoders, physics consistency module
    
[^272]: 区分良性微滑移与抓取失败：Stribeck接触下的跨夹爪FiLM触觉-腕部融合与代价感知反射控制

    Separating Benign Micro-Slip from Grasp Failure: Cross-Gripper FiLM Tactile-Wrist Fusion and Cost-Aware Reflex Control under Stribeck Contact

    [https://arxiv.org/abs/2612.25707](https://arxiv.org/abs/2612.25707)

    该论文提出在Stribeck接触条件下区分“良性微滑移”与真正抓取失败，通过跨夹爪的FiLM触觉-腕部融合实现失败检测，并结合代价感知的有界反射控制，在挽救可行滑动的同时降低物体压碎与过度抓握的风险。

    

    指尖触觉传感器能够在抓取失败之前检测到局部滑动，但在成功抓取的过程中同样可能出现局部滑动。我们在涵盖五种夹爪和七项操作任务的2,800个MuJoCo模拟回合中研究了这一区分问题。一种启发式触觉剪切滞后检测器在对抗零滑动保持状态时达到0.978的AUROC，而当把所有保持中的抓取都纳入时仅为0.640。在5%目标误报率的留出Stribeck测试回合中，触觉-腕部简单拼接方法以58.0毫秒的中位预警时间捕获了53.4%的抓取失败，而FiLM融合方法以75.0毫秒的中位预警时间捕获了51.7%的失败。预警时间分别对应各方法所捕获的失败案例。一种有界比例反射控制在不压碎物体的前提下挽救了41.3%的可行滑动，相比之下代价感知PPO为38.7%。PPO将滑动导致的压碎率从26.7%降至24.0%，并将过度抓握冲量从0.82 N·s降至0.69 N·s。一项独立的60回合3D模拟显示了类似的评估差距，并展示了有界反射控制……

    arXiv:2612.25707v1 Announce Type: cross  Abstract: Fingertip tactile sensors can detect local slip before a grasp fails, but local slip can also occur during successful grasps. We study this distinction in 2,800 simulated MuJoCo episodes across five grippers and seven manipulation tasks. A heuristic tactile shear-lag detector reaches 0.978 AUROC against zero-slip holds and 0.640 when all held grasps are included. On held-out Stribeck test episodes at a 5% target false-positive rate, tactile-wrist concatenation catches 53.4% of failures with 58.0 ms median warning, while FiLM fusion catches 51.7% with 75.0 ms median warning. Warning times describe each method's caught failures. A bounded proportional reflex rescues 41.3% of feasible slips without crushing, versus 38.7% for cost-aware PPO. PPO reduces slip crush from 26.7% to 24.0% and excess grip impulse from 0.82 to 0.69 N s. A separate 60-episode 3D simulation shows a similar evaluation gap and illustrates bounded reflex control witho
    
[^273]: 在连续控制强化学习中挺过“延迟悬崖”：平滑开环史密斯预测何时胜过循环策略与神经滤波

    Surviving the Delay Cliff in Continuous Control RL: When Smooth Open-Loop Smith Prediction Beats Recurrent Policies and Neural Filtering

    [https://arxiv.org/abs/2612.25689](https://arxiv.org/abs/2612.25689)

    该论文发现，在动作延迟叠加观测噪声的真实条件下，采用匹配正则化的平滑开环史密斯预测能最稳健地保持连续控制强化学习策略的性能，显著优于循环策略和神经滤波方法。

    

    在无延迟环境下训练的连续控制强化学习策略，一旦动作出现延迟，往往会损失大部分回报。在五个MuJoCo运动控制基准上，标准PPO在3至5步的分布外延迟下损失了91%的回报。循环网络和动作缓冲基线要么难以泛化到更长延迟，要么牺牲了无延迟时的标称回报。轻度正则化的神经史密斯预测在干净延迟条件下表现良好，但对观测噪声较为敏感。我们通过相同检查点和匹配正则化的消融实验，在PPO、TD3以及零样本模拟器迁移等设置下，比较了开环预测与学习型新息滤波方法。在四步延迟及标准差为0.05的高斯观测噪声下，匹配正则化的开环预测达到了PPO归一化四分位均值回报0.750，而轻度正则化开环仅为0.380。沿预测器残差方向对策略动作进行正则化（摘要在此处截断）

    arXiv:2612.25689v1 Announce Type: new  Abstract: Continuous-control reinforcement learning policies trained without latency can lose most of their return when actions are delayed. Across five MuJoCo locomotion benchmarks, vanilla PPO loses 91% of its return under out-of-distribution delays of three to five steps. Recurrent and action-buffer baselines either generalize poorly to longer delays or sacrifice nominal return. Lightly regularized neural Smith prediction performs well under clean delays but is sensitive to observation noise. We compare open-loop prediction with learned innovation filtering using same-checkpoint and matched-regularization ablations across PPO, TD3, and zero-shot simulator transfer. At a four-step delay and Gaussian observation noise with standard deviation 0.05, matched-regularization open-loop prediction reaches a PPO-normalized interquartile mean return of 0.750, versus 0.380 for lightly regularized open loop. Regularizing policy actions along predictor resid
    
[^274]: 数的是书本，而非词语：物理中神经PDE代理模型的缩放定律

    Count the Books, Not the Words: Scaling Laws for Neural PDE Surrogates in Physics

    [https://arxiv.org/abs/2612.25545](https://arxiv.org/abs/2612.25545)

    该研究发现神经PDE代理模型并不遵循语言模型的Chinchilla缩放定律：通过加宽模型增加的参数在约38M参数后就不再降低误差（在所有训练集规模下均如此），而通过加深模型增加参数仍能带来7%至9%的适度误差改善。

    

    语言模型具有众所周知的缩放定律，被通俗地称为“Chinchilla最优缩放”：模型与数据同步增长，大约每个参数对应20个token。我们在ISLA上检验了这一规则——ISLA是一个用于边界驱动偏微分方程（PDE）的transformer，参数量从1.3M到1.05B，训练案例从7个到2,011个（AeroZoo的3D流动问题）。若将每个案例的数百万体网格点（内部点）计作token，该规则会预测出一个随数据增长的640M参数模型。然而我们发现，通过加宽模型增加的参数很早就失效了：在12层和固定训练步数下，无论训练集规模如何，误差在约38M参数附近便不再超出噪声范围而改善。这一平台期在三个随机种子、重新调优的学习率、更强的权重衰减、第二种架构以及第二个数据集（DrivAerML，表面压力）下均成立。而通过加深模型增加的参数则有适度帮助：在宽度384下，固定步数时，在489和2,011个案例上，48层相比12层可将误差降低7%至9%。

    arXiv:2612.25545v1 Announce Type: new  Abstract: Language models have well-known scaling laws, popularized as "Chinchilla-optimal scaling": grow the model with the data, at about 20 tokens per parameter. We test the rule on ISLA, a transformer for boundary-driven PDEs, trained at 1.3M to 1.05B parameters on 7 to 2,011 simulation cases, AeroZoo's 3D flow problems. Counting each case's millions of volume mesh points (interior points) as tokens, the rule predicts a 640M-parameter model that grows with the data. Instead, we find that parameters added by width stop helping early: at 12 layers and fixed steps, the error stops improving beyond noise near 38M parameters at every training-set size. This plateau holds with three seeds, retuned learning rates, stronger weight decay, a second architecture, and a second dataset, DrivAerML (surface pressure). Parameters added by depth help modestly: at width 384, 48 layers instead of 12 lower the error 7 to 9% at fixed steps at 489 and 2,011 cases, 
    
[^275]: 基于自回归模型的逆向材料设计中的可重用密度控制

    Reusable density control for inverse materials design with autoregressive models

    [https://arxiv.org/abs/2612.25489](https://arxiv.org/abs/2612.25489)

    该论文提出了一种晶胞优先的质量预算框架，通过在自回归解码过程中应用局部最小KL散度矩投影来动态引导元素选择，使单个训练好的模型无需重新训练即可重复用于多个目标密度请求，将候选结构平均密度误差降低70.5%，并在保持密度精度的同时将成分多样性从22.8%提升至37.1%。

    

    逆向材料设计需要生成面向目标性能的候选结构，同时避免反复重新训练生成模型或牺牲成分多样性。在此，我们提出了一个“晶胞优先”的质量预算框架，该框架在自回归解码过程中应用局部最小Kullback-Leibler散度矩投影，利用预先发出的晶胞体积，动态引导元素选择朝向所要求的目标密度。将单个已训练模型重新定向到十个不同的密度请求上，展示了无需参数更新的强大检查点可重用性。在大小为十六的候选选择池中，局部密度引导使候选的平均密度误差降低了70.5%。在十六个受引导的候选中进行选择，其密度精度与六十四个未受引导的候选几乎相同，同时将独特成分比例从22.8%扩大到37.1%。对精确序列空间的解析枚举进一步表明……

    arXiv:2612.25489v1 Announce Type: cross  Abstract: Inverse materials design requires generating property-targeted candidate structures without repeatedly retraining generative models or sacrificing compositional variety. Here, we present a cell-first mass-budgeting framework that applies local minimum-Kullback--Leibler moment projections during autoregressive decoding, dynamically guiding element choices toward requested target densities using pre-emitted cell volumes. Retargeting a single trained model across ten density requests demonstrates robust checkpoint reusability without parameter updates. Across candidate selection pools of size sixteen, local density steering reduces average candidate density error by 70.5%. Selecting among sixteen steered candidates achieves nearly identical density accuracy to sixty-four unsteered candidates while expanding the unique composition fraction from 22.8% to 37.1%. Analytical enumeration over an exact sequence space further demonstrates that pe
    
[^276]: 面向神经算子物理信息训练的在线自动预条件方法

    Online Automatic Preconditioning for Physics-Informed Training of Neural Operators

    [https://arxiv.org/abs/2612.23320](https://arxiv.org/abs/2612.23320)

    提出一种在线自动预条件方法，通过与神经算子联合学习的两级预条件子来克服物理信息训练中的病态性瓶颈，且无需针对特定PDE进行人工设计。

    

    神经算子用于学习参数化偏微分方程（PDE）的解映射，其训练依赖于求解器数据进行监督。纯物理信息（即无标签）训练则改为最小化离散化PDE的残差，而其主要瓶颈之一是该损失函数的病态性——在病态条件下，残差小并不代表误差小。人工设计的预条件子能够消除某些PDE的这一瓶颈，但面临两个挑战：（1）每种设计仅针对特定的单一PDE；（2）即使是已知PDE，固定的预条件子也无法跟随随状态变化的病态性。本文提出一种在线自动预条件方法，其中两级预条件子与神经算子联合学习。与离线训练方法不同，该方法不依赖于已训练神经网络对新PDE实例的泛化能力，因此对具体PDE形式不敏感……

    arXiv:2612.23320v1 Announce Type: cross  Abstract: Neural operators learn the solution maps of parametric partial differential equations (PDEs), and their training relies on solver data for supervision. Purely physics-informed, i.e., label-free, training minimizes the residual of the discretized PDE instead, and one of its major bottlenecks is the ill-conditioning of this loss, under which a small residual is not a small error. Manually designed preconditioners remove this bottleneck for certain PDEs, but they face two challenges: (1) each design is specific to one PDE, and (2) even for a known PDE, a fixed preconditioner cannot follow conditioning that changes with the state. In this paper, we propose an online automatic preconditioning method in which a two-level preconditioner is learned jointly with the neural operator. Unlike offline training approaches, it does not rely on the generalization of a trained neural network to new PDE instances. It is therefore agnostic to the PDE, an
    
[^277]: PoFormer：用于长度泛化的循环指针寻址机制

    PoFormer: Recurrent Pointer Addressing for Length Generalization

    [https://arxiv.org/abs/2612.19518](https://arxiv.org/abs/2612.19518)

    PoFormer通过将循环状态分解为控制器状态和指针状态，并利用指针注意力头维护和更新活动地址，使Transformer能够精确遍历长序列并实现长度泛化。

    

    长度泛化要求在短序列上训练的模型能够在更长的输入上复用相同的计算。循环Transformer提供了循环计算能力，但不会显式保留之前注意过的位置，这使得当重复符号导致内容匹配产生歧义，或当下一个地址依赖于当前状态或检索到的内容时，精确遍历变得困难。我们提出了PoFormer，一种循环Transformer，其循环状态被分解为两个部分：承载中间计算的控制器状态和跟踪当前活动内存位置的指针状态。选定的注意力头作为指针头，在输入上维护和更新活动地址，从而实现局部地址移动和全局的内容条件跳转，同时保留基于内容的检索能力。我们用P-RASP（RASP语言的循环指针扩展）对这一机制进行了形式化，并构造性地证明PoFormer可以模拟P-RASP程序。

    arXiv:2612.19518v1 Announce Type: cross  Abstract: Length generalization requires a model trained on short sequences to reuse the same computation on longer inputs. Looped Transformers provide recurrent computation but do not explicitly retain previously attended locations, making precise traversal difficult when repeated symbols render content matching ambiguous or when the next address depends on the current state or retrieved content. We introduce PoFormer, a recurrent Transformer whose recurrent state is factorized into a controller state that carries intermediate computation and a pointer state that tracks the active memory location. Selected attention heads act as pointer heads that maintain and update active addresses over the input, enabling local address shifts and global content-conditioned jumps while preserving content-based retrieval. We formalize this mechanism with P-RASP, a recurrent pointer extension of RASP, and constructively show that PoFormer can simulate P-RASP pr
    
[^278]: 一种可靠的AI驱动Kaplan-Meier估计器

    A reliable AI-powered Kaplan-Meier estimator

    [https://arxiv.org/abs/2612.17321](https://arxiv.org/abs/2612.17321)

    该论文提出了一种AI驱动的Kaplan-Meier估计器，通过结合临床试验数据、未入组人群的协变量以及机器学习事件时间预测器来估计总体生存函数，同时继承了经典Kaplan-Meier估计器的一致性和渐近正态性等优良统计性质。

    

    临床试验的一个主要失败模式是入组患者数量过少，从而无法得出有意义的结论，尤其是当所关心的结局是事件时间时——即直到某个不良事件（如心脏事件或癌症进展）发生所经历的时间——而我们可能无法观察到每位患者的该结局。假设我们还能获得来自同一人群的更多个体的协变量信息，这些个体并未参与试验，其结局也是未知的。我们提出了一种针对总体生存函数的非参数估计器，即AI驱动的Kaplan-Meier估计器，它将试验数据、这些仅有协变量信息的个体的协变量，以及任意机器学习事件时间预测器相结合。该估计器建立在著名的Kaplan-Meier估计器之上，并继承了其优良的统计性质：无论事件时间分布如何，它都是总体生存函数的一致且渐近正态的估计器。

    arXiv:2612.17321v1 Announce Type: cross  Abstract: A major failure mode for clinical trials is enrolling too few patients to draw meaningful conclusions, particularly when the outcome of interest is an event time---the duration of time until some adverse event, such as a cardiac event or cancer progression---which we may not observe for every patient. Suppose one also has access to the covariates of many more individuals from the same population, who are not in the trial and whose outcomes are unknown. We describe a nonparametric estimator for the population survival function, the AI-powered Kaplan-Meier estimator, that combines the trial data, the covariates of these covariate-only individuals, and any machine-learning predictor of event times. The estimator builds upon the celebrated Kaplan-Meier estimator and inherits its favorable statistical properties: it is a uniformly consistent and asymptotically normal estimator of the population survival function, regardless of the event-tim
    
[^279]: 储备池能计算什么？从量子动力学中揭示计算结构

    What can a reservoir compute? Revealing computational structure from quantum dynamics

    [https://arxiv.org/abs/2612.16542](https://arxiv.org/abs/2612.16542)

    该论文提出了一个名为“分级”的新框架，能够直接且精确地从量子储备池的动力学推导其计算能力（如记忆深度、输入时刻组合数和非线性程度），突破了传统依赖长轨迹统计估计的局限。

    

    量子储备池计算利用量子系统的动力学来处理时间信息。除了特定任务的基准测试之外，信息处理能力为表征储备池能计算什么提供了原则性的方法。然而，对这些能力的评估通常依赖于长轨迹的统计估计，这限制了我们对计算能力如何从物理动力学中产生的理解。在此，我们开发了一个框架，可以直接且精确地从储备池的动力学推导其计算能力。我们引入了“分级”的概念，即将输入序列的函数空间划分为共享选定性质的正交扇区。分级可以探测，例如，储备池能回溯到多远的过去、它组合了多少个输入时刻，以及它的非线性程度。对于由独立输入驱动的状态仿射系统——这类系统涵盖了具有经典输入的有限维量子储备池——（摘要在此处截断）

    arXiv:2612.16542v1 Announce Type: cross  Abstract: Quantum reservoir computing harnesses the dynamics of quantum systems to process temporal information. Beyond task-specific benchmarks, information processing capacities offer a principled characterization of what a reservoir can compute. Yet, their evaluation generally relies on statistical estimates from long trajectories, limiting our understanding of how computational capabilities arise from physical dynamics. Here we develop a framework for deriving the computational capabilities of reservoirs directly and exactly from their dynamics. We introduce gradings, partitions of the space of functions of the input sequence into orthogonal sectors sharing a chosen property. Gradings probe, for instance, how far into the past a reservoir reaches, how many input times it combines, and how nonlinear it is. For state-affine systems driven by independent inputs, a class encompassing finite-dimensional quantum reservoirs with classical inputs, w
    
[^280]: 每个基学习器都应拥有独特特征：基于音频的发育健康筛查中的可解释堆叠泛化

    Each Base Learner Should Have Unique Features: Interpretable Stacked Generalization in Audio-based Developmental Health Screening

    [https://arxiv.org/abs/2612.15285](https://arxiv.org/abs/2612.15285)

    论文提出了每个基学习器拥有独特特征的新颖可解释堆叠泛化框架，并以此为核心构建了端到端的AI辅助幼儿发育健康语音筛查系统SABAY。

    

    学习障碍和沟通障碍分别影响着全球约5%和8-9%的儿童，然而由于难以获得发育及联合健康领域专家的服务，许多儿童仍未被识别。在菲律宾，公共教育系统中61%的残障学生缺乏正式诊断，三分之二的教师表示缺乏筛查学生的足够培训，且实际条件的限制也阻碍了专家的部署。为应对这些挑战，我们与专家合作共同开发了SABAY（利用基于AI的辅助手段对幼儿进行筛查），这是一个端到端的AI辅助筛查系统：通过一个经过专家验证的游戏化应用程序收集儿童的语音，采用一种新颖的可解释堆叠泛化框架对录音进行分析，并通过交互式仪表板可视化筛查结果，以便有针对性地部署专家资源。与传统的堆叠方法不同，所提出的

    arXiv:2612.15285v1 Announce Type: new  Abstract: Learning and communication disorders affect approximately 5% and 8-9% of children worldwide, respectively, yet many remain unidentified due to limited access to developmental and allied health specialists. In the Philippines, 61% of students with disabilities in the public education system lack formal diagnoses, two out of three teachers report insufficient training to screen students, and practical constraints limit specialist deployment. To address these challenges, in partnership with specialists, we co-developed SABAY (Screening using AI-Based Assistance for Young Children), an end-to-end AI-assisted screening system that collects children's speech through a specialist-validated gamified application, analyzes recordings using a novel interpretable stacked generalization framework, and visualizes screening results through an interactive dashboard for targeted specialist deployment. Unlike conventional stacking approaches, the proposed
    
[^281]: SAFE：面向不完整多模态学习的共享锚定框架与可靠残差校正

    SAFE: A Shared-Anchored Framework with Reliable Residual Correction for Incomplete Multimodal Learning

    [https://arxiv.org/abs/2612.14638](https://arxiv.org/abs/2612.14638)

    SAFE提出将模态解耦为共享表示（聚合为稳定预测锚点）与特定表示（作为互补残差校正），在模态缺失时仅估计可迁移的共享表示并选择性引入残差校正，从而在不完整多模态学习中实现稳健预测。

    

    不完整多模态学习旨在任意模态缺失模式下保持稳健的预测能力。现有的基于插补的方法可能会重构出看似合理但与样本不一致的模态特定证据，而无插补方法则常常面临表示鲁棒性与互补信息保持之间的权衡。为应对这一挑战，我们提出了SAFE——一个共享锚定框架，它将每个模态解耦为具有非对称预测角色的共享表示和特定表示。共享表示被聚合为稳定的预测锚点，而特定表示则作为互补的残差校正。当某一模态缺失时，SAFE仅从已观测模态中估计其可迁移的共享表示，并省略不可用的特定分量。源自已观测特定表示的残差校正被选择性地融入预测过程。

    arXiv:2612.14638v1 Announce Type: cross  Abstract: Incomplete multimodal learning aims to maintain robust prediction under arbitrary patterns of missing modalities. Existing imputation-based methods may reconstruct plausible yet sample-inconsistent modality-specific evidence, while imputation-free methods often face a trade-off between representation robustness and the preservation of complementary information. To address this challenge, we propose SAFE, a Shared-Anchored Framework that disentangles each modality into shared and specific representations with asymmetric predictive roles. Shared representations are aggregated into a stable prediction anchor, whereas specific representations serve as complementary residual corrections. When a modality is missing, SAFE estimates only its transferable shared representation from the observed modalities and omits the unavailable specific component. Residual corrections derived from observed specific representations are selectively incorporate
    
[^282]: Knack：面向固定选项与排序任务的样本高效在岗学习

    Knack: Sample-Efficient On-the-Job Learning for Fixed-Option and Ranking Tasks

    [https://arxiv.org/abs/2612.14239](https://arxiv.org/abs/2612.14239)

    Knack 是一个 0.8B 的小模型，能够在无人标注的情况下边服务边在线学习，在 19 个语言基准上以 0.675 的平均得分超越其 27B 教师模型，同时速度快 69 倍。

    

    小型语言模型很少在生产决策中实际应用，因为在不进行微调的情况下它们落后于大型模型。然而，参数量主要限制的是知识容量，而单次推理深度限制的是多步推理能力。对于分类、标注和重排序这类任务，0.8B 模型的预训练特征已经足够，只需补充监督信号。我们提出 Knack（基于 Qwen3.5-0.8B），它能够在服务输入的同时进行在线学习，无需人工标注。System 1 从冻结的第 7 层存储库中检索 50 个候选，通过上下文化器进行对齐，并在一次前向传播中完成对全部 50 个候选的排序；同时，一个异步教师模型为具有分布偏移感知的输入子集进行标注，用于前向 KL 学生模型训练以及列表式检索头的重新拟合。在 19 个语言基准测试中，Knack 平均得分 0.675，超过了其 27B 教师模型（0.664）和 GLM-5.3-Flash（0.664），吞吐量达到每 GPU 196 docs/s（快 69 倍）。前 200 个查询即能弥合 63% 的教师差距，比 OCaTS 和 Cache & Distil 高出 +0.099 至 +0.131。在 14 个重排序（摘要原文在此处截断）……

    arXiv:2612.14239v1 Announce Type: new  Abstract: Small language models rarely run production decisions because they trail large models without fine-tuning. Yet parameter count mainly limits knowledge and single-pass depth limits multi-step reasoning. For classification, tagging and reranking, a 0.8B model's pretrained features already suffice and need only supervision. We present Knack (Qwen3.5-0.8B), which learns online while serving inputs with no human labels. System 1 fetches 50 candidates from a frozen layer-7 bank, aligns them via a contextualizer, and ranks all 50 in one pass, while an asynchronous teacher labels a shift-aware subset of inputs for forward-KL student training and listwise fetch head refitting. Across 19 language benchmarks, Knack averages .675, topping its 27B teacher (.664) and GLM-5.3-Flash (.664) at 196 docs/s per GPU ($69\times$ faster). The first 200 queries close .63 of the teacher gap, beating OCaTS and Cache & Distil by +.099 to +.131. Unchanged on 14 rer
    
[^283]: ChemVD：通过分层对比对齐构建开放世界反应变量空间

    ChemVD: Constructing Open-world Reaction Variable Spaces via Hierarchical Contrastive Alignment

    [https://arxiv.org/abs/2612.12286](https://arxiv.org/abs/2612.12286)

    ChemVD提出了一种分层开放候选检索框架，通过共享嵌入空间中的反应-类别联合条件化试剂检索、多正例对比学习以及产率感知监督与化学约束，从不断扩大的候选集中构建紧凑高价值的反应变量子空间，实现更高效的实验条件筛选。

    

    反应条件推荐应当从不断扩大的候选集中构建紧凑、高价值的变量子空间，以实现更高效的实验搜索。然而，现有的通过训练来恢复历史条件或对预定义候选进行排序的方法，在稀疏比较监督下难以泛化到未见过的试剂，也难以有效建模反应类别与试剂之间的联合依赖关系。为解决这些局限，我们提出了化学变量空间设计——一个用于构建紧凑筛选空间的分层开放候选检索框架。ChemVD在共享嵌入空间中同时以反应和类别为条件进行试剂检索；多正例对比学习从多个已标注的替代方案中学习，而产率感知监督与化学约束则引导排序趋向有效的反应条件。在HTE-OOD数据集上，在20%的筛选预算下，ChemVD实现了平均可达到的最大……（摘要原文在此处被截断）

    arXiv:2612.12286v1 Announce Type: new  Abstract: Reaction condition recommendation should construct compact, high-value variable subspaces from expanding candidate sets for more efficient experimental search. However, existing methods trained to recover historical conditions or rank predefined candidates struggle to generalize to unseen reagents under sparse comparative supervision, or to effectively model joint reaction-category-reagent dependencies. To address these limitations, we propose Chemical Variable-space Design (ChemVD), a hierarchical open-candidate retrieval framework for compact screening-space construction. ChemVD jointly conditions reagent retrieval on reactions and categories in a shared embedding space. Multi-positive contrastive learning learns from multiple annotated alternatives, while yield-aware supervision and chemical constraints guide rankings toward productive reaction conditions. On HTE-OOD, under a 20% screening budget, ChemVD achieves a mean achievable max
    
[^284]: SURE-CP：面向极端数据稀缺类别的支持集驱动的分组保形预测校准共享方法

    SURE-CP: Support-Driven Calibration Sharing for Grouped Conformal Prediction with Extremely Data-Scarce Classes

    [https://arxiv.org/abs/2612.12149](https://arxiv.org/abs/2612.12149)

    SURE-CP通过从支持集学习校准共享结构、将校准分数按组汇集以估计组特定阈值，在每类校准数据极端稀缺的多类别分类中显著减少欠覆盖类别并提升保形预测的类别级可靠性。

    

    保形预测在可交换性假设下能够提供具有有限样本边际覆盖率保证的预测集。在类别众多且每个类别仅有少量校准样本的分类任务中，类别特定的阈值不稳定，而全局阈值则忽略了类别难度的异质性。我们提出SURE-CP，这是一个面向极端数据稀缺条件下分组保形预测的支持集驱动框架。SURE-CP从单独的支持集中学习校准共享结构，然后在所得到的组内汇集校准分数以估计组特定阈值，同时保留分裂保形流程。在六个类别平衡的多类别基准数据集和三种保形分数上的实验表明，该方法提升了经验上的类别级可靠性。在这六个基准数据集上，SURE-CP相比标准保形预测将欠覆盖类别的比例降低了16.5%，相比聚类保形预测降低了6.6%，并将平均欠覆盖差距分别降低了26.5%和12.4%。

    arXiv:2612.12149v1 Announce Type: new  Abstract: Conformal prediction provides finite-sample prediction sets with marginal coverage guarantees under exchangeability. In many-class classification with only a few calibration examples per class, class-specific thresholds are unstable, whereas a global threshold ignores heterogeneous class difficulty. We propose SURE-CP, a support-driven framework for grouped conformal prediction under extreme data scarcity. SURE-CP learns a calibration-sharing structure from a separate support set, then pools calibration scores within the resulting groups to estimate group-specific thresholds while preserving the split-conformal procedure. Experiments across six balanced many-class benchmarks and three conformal scores show improved empirical class-level reliability. Across the six benchmarks, SURE-CP reduces the fraction of under-covered classes by 16.5% over Standard CP and 6.6% over Clustered CP, and reduces the mean undercoverage gap by 26.5% and 12.4
    
[^285]: 基于流形的多批次高维噪声数据对齐与整合：扩散视角

    Manifold-Based Alignment and Integration of Multi-Batch High-Dimensional Noisy Data: A Diffusion Perspective

    [https://arxiv.org/abs/2612.12142](https://arxiv.org/abs/2612.12142)

    提出了一种基于扩散的流形对齐算法MAMBA，通过仅构建跨批次亲和度、批次大小加权和自适应带宽选择，实现多批次高维噪声数据的对齐与整合。

    

    我们研究了多个独立采样、共享共同潜在流形结构但受批次特定几何畸变、采样变异和噪声影响的高维数据集的对齐与整合问题。我们提出了一种基于扩散的多批次对齐算法，命名为基于流形的对齐与多批次生物数据分析（MAMBA），该算法仅在不同批次之间构建亲和度，将所有批次内的亲和度块设为零，应用批次大小加权，并将所得矩阵归一化为马尔可夫转移矩阵。该跨批次转移矩阵的谱嵌入为整合提供了统一的低维表示，并为对齐提供了批次特定的嵌入。我们还引入了一种自适应带宽选择程序，将特定配对的跨批次距离分位数与全局谱稳定性准则相结合。在理论方面，我们……（摘要原文在此处截断）

    arXiv:2612.12142v1 Announce Type: cross  Abstract: We study the problem of aligning and integrating multiple independently sampled high-dimensional datasets that share a common latent manifold structure but are affected by batch-specific geometric distortions, sampling variation, and noise. We propose a diffusion-based multibatch alignment algorithm, {coined {\em Manifold-based Alignment and Multi-batch Biological data Analysis} (MAMBA)}, that constructs affinities only across different batches, sets all within-batch affinity blocks to zero, applies batch-size weighting, and normalizes the resulting matrix into a Markov transition matrix. The spectral embedding of this cross-batch transition matrix provides a unified low-dimensional representation for integration and batch-specific embeddings for alignment. We also introduce an adaptive bandwidth-selection procedure that combines pair-specific cross-batch distance quantiles with a global spectral-stability criterion. Theoretically, we 
    
[^286]: MolREA：面向性质预测的反应效应增强分子表示学习

    MolREA: Reaction-Effect Augmented Molecular Representation Learning for Property Prediction

    [https://arxiv.org/abs/2612.10485](https://arxiv.org/abs/2612.10485)

    MolREA 通过在预测时引入反应上下文——利用单步逆合成获取候选前体并借助预训练学习反应效应信号——来增强分子表示学习，在 QM9、MoleculeNet 和 MoleculeACE 等基准上显著提升了分子性质预测性能，尤其擅长处理活性悬崖分子。

    

    分子性质预测器通常只编码分子的最终结构。MolREA 在预测时为该表示添加了反应上下文。在预训练阶段，其反应分支学习预测已记录的反应物-产物对之间的描述符差异。对于每个目标分子，通过单步逆合成提供候选前体。最终预测器将这些前体的特征以及任务适配的反应信号与产物嵌入相结合。在 QM9 数据集上，MolREA 在 60 组编码器-性质配对中的 58 组上降低了 RMSE，平均相对降幅为 28.8%。在七个 MoleculeNet 任务中的四个上，其平均性能在所比较的模型中排名第一。在所有五个评估的 MoleculeACE 数据集上，MolREA 在活性悬崖分子上的 RMSE 均低于三个反应感知基线模型。

    arXiv:2612.10485v1 Announce Type: new  Abstract: Molecular property predictors typically encode the final structure of a molecule. MolREA adds reaction context to this representation at prediction time. During pretraining, its reaction branch learns to predict descriptor differences in recorded reactant-product pairs. For each target molecule, one-step retrosynthesis provides candidate precursors. The final predictor combines their features and task-adapted reaction signals with the product embedding. On QM9, MolREA reduces RMSE in 58 of 60 encoder-property pairs, with a mean relative reduction of 28.8%. It ranks first by mean performance among the compared models on four of seven MoleculeNet tasks. Across all five evaluated MoleculeACE datasets, MolREA yields lower RMSE on activity-cliff molecules than the three reaction-aware baselines.
    
[^287]: 检索性能提升中有多少是噪声？

    How Much of a Retrieval Gain Is Noise?

    [https://arxiv.org/abs/2612.10224](https://arxiv.org/abs/2612.10224)

    该论文揭示图像和视频检索基准因将同一测试项的多个查询视为独立样本而低估了统计噪声（误差棒偏小约3倍），导致模型比较中的显著性被误判，并提出三种简单修正方法及配套工具。

    

    图像和视频检索基准测试通常为每个测试项提供多个文本查询，例如每张图像配五个描述文本，或每个视频约四十个描述文本，但结果报告时却假设每个查询是相互独立的。我们测量了这种做法所掩盖的问题。当测试项拥有大量查询时，误差棒会偏小约3倍：这一现象在MSVD的人工描述文本以及基于改写文本构建的基准上都得到验证。在MSVD上，微调模型之间的10组比较中有4组仅在常规计算方式下才显得显著，而同一训练配方两次运行的结果在大约一半的情况下看起来存在显著差异。对于每张图像配五个描述的情况（COCO、Flickr30k），影响较小（1.2-1.3倍），但测试集规模较小：在Flickr30k上，两个微调模型之间需要约1.8个R@1点的差距才能被可靠检测出来（80%统计功效），因此单次运行带来的一两点提升在声称有效之前需要给出置信区间。训练随机种子又会带来大约同等程度的额外噪声。我们提出三种简单的修正方法，并发布了一个工具。

    arXiv:2612.10224v1 Announce Type: cross  Abstract: Image and video retrieval benchmarks give each test item several text queries, such as five captions per image or about forty per video, but results are reported as if every query were independent. We measure what this hides. When items have many queries, error bars are about 3x too small: on MSVD's human captions as on a benchmark built from paraphrases. On MSVD, 4 of 10 comparisons between fine-tuned models look significant only under the usual calculation, and two training runs of the same recipe look significantly different about half the time. With five captions per image (COCO, Flickr30k) the effect is smaller (1.2-1.3x), but the test sets are small: on Flickr30k, two fine-tuned models need a gap of about 1.8 R@1 points to be detected reliably (80% power), so a single-run gain of one or two points needs an interval before it is claimed. Training seeds add about as much noise again. We suggest three simple fixes and release a tool
    
[^288]: 基于大语言模型的多智能体系统中的取证定位

    Forensic Localization in LLM Multi-Agent Systems

    [https://arxiv.org/abs/2612.09438](https://arxiv.org/abs/2612.09438)

    该论文提出了LLM多智能体系统中的三级取证定位任务，通过追溯错误的工具调用以定位被入侵的源智能体、被利用的模块及携带恶意载荷的确切单元，并构建了首个取证定位基准MAFL-Bench。

    

    基于大语言模型的多智能体系统通过角色专门化和智能体间通信扩展了单个智能体的能力，但这也扩大了攻击面：攻击者可以入侵某个智能体中可被外部写入的模块，恶意载荷可能经过多跳通信传播，最终导致某个下游智能体调用攻击者选定的工具。现有的针对此类攻击的防御手段往往会被更强的或自适应的攻击所绕过，这促使我们需要一种互补的取证能力，即能够将错误的工具调用追溯至其根本原因。我们将该任务形式化为三级取证定位，目标是联合识别攻击者入侵的源智能体、该智能体中被利用的具体模块，以及该模块内携带恶意载荷的确切单元。为实现系统性评估，我们构建了MAFL-Bench，这是首个面向基于大语言模型的多智能体系统的取证定位基准。

    arXiv:2612.09438v1 Announce Type: cross  Abstract: LLM-based multi-agent systems extend single agents with role specialization and inter-agent communication, but they also expand the attack surface: an attacker can compromise an externally writable module of one agent, and the malicious payload may propagate across communication hops before some downstream agent invokes an attacker-chosen tool. Existing defenses against such attacks can often be circumvented by stronger or adaptive attacks, which motivates a complementary forensic capability that traces an incorrect tool invocation back to its root cause. We formulate this task as three-level forensic localization, where the goal is to jointly identify the source agent that the attacker compromises, the specific module of this agent that is exploited, and the exact units inside this module carrying the malicious payload. To enable systematic evaluation, we construct MAFL-Bench, the first forensic localization benchmark for LLM-based mu
    
[^289]: Text2EMG：基于流匹配的文本条件多通道表面肌电信号生成

    Text2EMG: Text-Conditioned Multichannel sEMG Generation via Flow Matching

    [https://arxiv.org/abs/2612.09418](https://arxiv.org/abs/2612.09418)

    本文提出Text2EMG框架，利用语义适配的词元序列条件化分层流匹配，从文本描述生成多通道表面肌电信号，并通过手部姿态提供运动一致性监督，同时借助配置感知的Ring适配实现跨电极配置的信号合成。

    

    表面肌电图（sEMG）记录肌肉活动，可支持运动意图识别和人机交互。多模态大语言模型将图像、语音及其他模态的表示与语言对齐，这一范式正开始扩展到表面肌电信号领域。为了让模型学会从表面肌电信号中解读手部动作，需要大量将波形与动作描述配对的样本。然而，广泛使用的表面肌电数据集大多只提供动作标签，很少描述手部的具体运动方式。为了构建这样的配对数据，我们提出了Text2EMG——一个从文本生成多通道表面肌电信号的框架。Text2EMG对每条动作描述进行分词，并利用经过语义适配的词元序列来条件化分层流匹配过程。手部姿态测量在训练过程中提供运动一致性监督。配置感知的Ring适配则利用生成的源波形来合成在未观测到的目标电极位置处的信号。

    arXiv:2612.09418v1 Announce Type: new  Abstract: Surface electromyography (sEMG) records muscle activity and supports motor intent recognition and human-computer interaction. Multimodal large language models align representations of images, speech, and other modalities with language. This paradigm is beginning to extend to sEMG signals. To learn how to interpret hand actions from sEMG, these models need many examples that pair waveforms with action descriptions. Widely used sEMG datasets mostly provide action labels and rarely describe how the hand moves. To construct such pairs, we propose Text2EMG, a framework for generating multichannel sEMG from text. Text2EMG tokenizes each action description and uses the semantically adapted token sequence to condition hierarchical flow matching. Hand pose measurements provide motor-consistency supervision during training. Configuration-aware Ring adaptation uses the generated source waveforms to synthesize signals at unobserved target electrodes
    
[^290]: 因果去重的在线策略蒸馏

    Causally De-duplicated On-Policy Distillation

    [https://arxiv.org/abs/2612.08461](https://arxiv.org/abs/2612.08461)

    本文提出 CD-OPD 方法，通过评估教师修复对各步骤最终成败的因果影响并用线性预测器定位影响最大的学生决策步骤，仅在该步骤施加反向 KL 蒸馏监督，避免了标准在线策略蒸馏对同一上游错误的重复监督，从而更高效地将长篇推理能力蒸馏到小型语言模型中。

    

    将长篇推理蒸馏到更小的语言模型中对于实现低成本的模型部署至关重要，但标准的在线策略蒸馏会对每一个下游分歧都进行监督，从而对同一个上游错误反复“收费”，浪费教师模型的计算资源。我们的目标是找出在因果上决定最终成败的学生决策，并将监督集中在该决策上，同时保留学生模型自身的训练分布。我们提出了因果去重在线策略蒸馏（CD-OPD），该方法测量教师模型在各单独步骤上的修复如何改变最终验证器验证的成功率，并在学生模型的表示之上学习一个最小范数线性预测器，以定位影响最大的步骤。在训练过程中，CD-OPD 仅在原始学生轨迹中被预测为具有正向效果的步骤上应用标准的反向 KL 损失；修复后的分支仅用于提供因果归因信息，而从不作为训练目标。使用 Qwen3-1.7B 作为学生模型，CD-OPD 提升了平均 Avg@16 准确率（原文摘要在此处截断）。

    arXiv:2612.08461v1 Announce Type: new  Abstract: Distilling long-form reasoning into smaller language models is essential for affordable deployment, but standard on-policy distillation supervises every downstream disagreement, repeatedly charging one upstream error and wasting teacher computation. We aim to identify the student decision that causally governs eventual success and focus supervision there while retaining the student's own training distribution. We introduce Causally De-duplicated On-Policy Distillation (CD-OPD), which measures how teacher repairs at individual steps change final verifier success and learns a minimum-norm linear predictor over student representations to locate the highest-impact step. During training, CD-OPD applies the standard reverse-KL loss only at the predicted positive-effect step in the original student trajectory; repaired branches provide causal credit but never serve as training targets. With a Qwen3-1.7B student, CD-OPD raises average Avg@16 acc
    
[^291]: 神经参数化连接组：一种基于解剖学基础的扩散MRI信号自动解码器

    Neural Parametric Connectome: An Anatomically Grounded Auto-Decoder for Diffusion MRI Signal

    [https://arxiv.org/abs/2612.06669](https://arxiv.org/abs/2612.06669)

    该论文提出神经参数化连接组（NPC），一种基于解剖学基础的自动解码器，通过在1,015名HCP受试者上训练，能够估计任意位置、b值和梯度方向上的扩散MRI信号，克服了传统球谐插值表示受限、稀疏噪声采样下性能退化且缺乏群体先验的缺陷。

    

    多壳层扩散磁共振成像（MRI）能够提供有关组织微观结构和白质连接的信息，然而，密集的角度采样需要多次采集，且不同机构之间的采样方法和参数可能各不相同。传统的球谐插值使用固定的、预定义的基函数来估计测量梯度方向之间的信号：这限制了可表示的内容，在采样稀疏且有噪声时性能下降，并且缺乏跨众多受试者学习所能提供的先验知识。我们提出了神经参数化连接组，这是一个在1,015名人类连接组计划（HCP）受试者上训练的自动解码器，用于估计任意位置、b值和梯度方向上的扩散MRI信号。每个受试者由一个4,096维的潜在编码和多分辨率特征表表示，通过针对共享解码器的优化进行拟合，随后可泛化到……

    arXiv:2612.06669v1 Announce Type: cross  Abstract: Multi-shell diffusion magnetic resonance imaging (MRI) provides information about tissue microstructure and white-matter connections, however, dense angular sampling requires multiple acquisitions and sampling methods and parameters may differ between institutions. Conventional spherical harmonic interpolation estimates the signal between measured gradient directions with fixed, predefined basis functions: it constrains what can be represented, degrades when sampling is sparse and noisy, and lacks the prior that learning across many subjects can provide. We introduce Neural Parametric Connectome (NPC), an auto-decoder trained on 1,015 Human Connectome Project (HCP) subjects to estimate diffusion MRI signal at any position, b-value and gradient direction. Each subject is represented by a 4,096-dimensional latent code and multi-resolution feature tables, fitted by optimization against the shared decoder, which can then be generalized to 
    
[^292]: 基于锚定张量表示的神经网络非参数函数回归

    Neural Network-Based Nonparametric Functional Regression under Anchored Tensor Representation

    [https://arxiv.org/abs/2612.04210](https://arxiv.org/abs/2612.04210)

    该论文基于锚定张量表示为神经网络非参数函数回归建立了新颖的误差分析框架，证明了对于次高斯函数型输入，所构建的ReLU网络的超额风险随样本量多项式下降，且其上下界在样本量的对数因子范围内匹配，达到了极小极大最优。

    

    我们基于锚定张量表示，为基于神经网络的非参数函数回归开发了一种新颖的误差分析框架。锚定张量表示通过基函数得分之间的交互作用来表达回归泛函，并允许任意高阶的交互作用。涉及尾部得分的交互作用集体强度的衰减控制着截断误差，而限制每个乘积中快速变化因子的数量则控制着逼近所保留项的代价。在这些条件下，我们构建了具有有界系数的ReLU网络，该网络能够为那些逼近误差对输出影响更大的因子分配更多的分辨率。对于无界的次高斯函数型输入，超额风险随样本量呈多项式速度下降。超额风险的上界与下界在仅相差样本量的对数因子范围内相匹配。一种数据驱动的复杂度惩罚最小二乘方法（摘要在此处截断）

    arXiv:2612.04210v1 Announce Type: cross  Abstract: We develop a novel error analysis framework for neural network-based nonparametric functional regression based on an anchored tensor representation. The anchored tensor representation expresses the regression functional through interactions among basis scores and allows interactions of arbitrarily high order. Decay in the collective strength of interactions involving tail scores controls truncation error. Limiting the number of rapidly varying factors within each product controls the cost of approximating the retained terms. Under these conditions, we construct ReLU networks with bounded coefficients that allocate more resolution to factors whose approximation errors have greater effects on the output. The excess risk decreases polynomially with sample size for unbounded sub-Gaussian functional inputs. The excess risk upper and lower bounds match up to logarithmic factors in the sample size. A data-driven complexity-penalized least-squ
    
[^293]: 噪声稳定性预测哪些人脸图像容易被攻击：跨人脸识别器的脆弱性估计器基准测试

    Noise Stability Predicts Which Face Images Are Easy to Attack: A Benchmark of Fragility Estimators Across Face Recognizers

    [https://arxiv.org/abs/2612.01708](https://arxiv.org/abs/2612.01708)

    该论文提出“噪声稳定性”指标——仅需九次前向传播即可计算，能有效预测人脸图像在跨识别器迁移攻击下的脆弱性（偏Spearman相关系数达-0.68），显著优于现有的人脸图像质量评估方法，可用于提前筛选易受攻击的人脸图像。

    

    哪些人脸图像容易被攻击，可以通过一个仅需前向传播的测试来得知：向图像添加随机噪声，并测量其嵌入向量变化了多少。这个分数被称为噪声稳定性，每个识别器只需九次前向传播即可计算，并能预测攻击在另一个识别器（而非计算该分数的识别器）上将图像移动多远（在LFW和VGGFace2数据集上三十个识别器配对中，中位偏Spearman相关系数为-0.68，而最佳质量评估方法仅为-0.39和-0.44；数值越负表示预测能力越强）。在被正常正确识别的图像中，躲避攻击的成功率从最不稳定五分位组的27%降至最稳定组的4%（VGGFace2上从18%降至3%）。这些证据来自一个包含十三种脆弱性估计器的基准测试：五种扰动探测方法、七种人脸图像质量评估（FIQA）方法（包括OFIQ，ISO/IEC 29794-5）以及锐度方法，涵盖六个识别器和三个数据集，在白盒攻击和迁移攻击条件下进行测试，且所有结果均对图像的初始位置进行了控制。

    arXiv:2612.01708v1 Announce Type: cross  Abstract: Which face images are easy to attack can be read from a forward-only test: add random noise to the image and measure how much its embedding changes. This score, noise stability, needs nine forward passes per recognizer and forecasts how far an attack moves the image on a recognizer other than the one that computed it (median partial Spearman -0.68 over thirty recognizer pairs on LFW and VGGFace2, against -0.39 and -0.44 for the best quality method; more negative is stronger). Among clean-accepted images, dodging success falls from 27% in the least stable fifth to 4% in the most stable on LFW (18% to 3% on VGGFace2). The evidence is a benchmark of thirteen fragility estimators: five perturbation probes, seven face image quality assessment (FIQA) methods including OFIQ (ISO/IEC 29794-5), and sharpness, on six recognizers and three datasets under white-box and transfer attacks, with every outcome controlled for where the image starts. Per
    
[^294]: 少量异常标签用于训练胜过用于检测器选择

    Few Anomaly Labels Are Better Spent on Training Than on Detector Selection

    [https://arxiv.org/abs/2612.01629](https://arxiv.org/abs/2612.01629)

    该研究发现，将少量已确认的异常标签用作分类器训练数据所带来的收益远大于用它们来挑选无监督异常检测器，并通过预注册协议和ADReal基准在328个表格任务上严格验证了这一结论。

    

    当确认了少量异常后，它们通常被用于在无监督检测器中进行选择。我们发现，同样的少量标签作为分类器的训练数据，其价值远高于作为挑选检测器的依据。我们在预注册的协议下测量了这两种用途。ADReal是我们构建的基准，它在不参考任何检测器的情况下，去除了重复和错误标注的异常、训练/测试数据泄露以及易于分离的异常。验证性研究在328个保留的表格任务上进行，这些任务来自从未参与方法开发的来源，其中大部分是一对余（one-vs-rest）转换。在没有标签的情况下，没有任何仅使用正常数据的选择标准能够在2%的异常率下胜过始终部署同一个良好检测器。当只有五个标注异常时，通过选择检测器仅能达到基数归一化平均精度0.082，低于大型标注池所选检测器的0.096；而用同样的五个标签进行训练则达到0.121。

    arXiv:2612.01629v1 Announce Type: new  Abstract: When a few anomalies have been confirmed, they are often used to choose among unsupervised detectors. We find that the same few labels are worth far more as training data for a classifier than as evidence for picking a detector. We measure both uses under a pre-registered protocol. ADReal, a benchmark we construct, removes duplicated and mislabeled anomalies, train/test leakage and trivially separable anomalies without consulting any detector. The confirmatory study runs on 328 held-out tabular tasks from sources that never entered development, most of them one-vs-rest conversions. Without labels, no normal-data-only selection criterion beats always deploying one good detector at a 2% anomaly rate. With five labeled anomalies, selecting a detector reaches a base-rate-normalized average precision of only 0.082, below the 0.096 of the detector that a large labeling pool would select. Training on the same five labels reaches 0.121 with logi
    
[^295]: 面向生物基础模型的概率输出空间多模态对齐

    Probabilistic Output-Space Multimodal Alignment for Biological Foundation Models

    [https://arxiv.org/abs/2611.40569](https://arxiv.org/abs/2611.40569)

    POMA框架将掩码语言建模和均方误差统一为广义掩码似然目标的特例，通过保留预测分布实现异构生物基础模型间的多模态对齐，支持相关性感知评分、贝叶斯证据传播以及预测、实验获取和性质条件生成的一体化。

    

    掩码语言建模（MLM）通过学习条件标记分布，变革了生物序列建模。然而，连续的生物测量数据通常通过逐点回归或数值标记化来建模，这限制了结构化的概率推断。我们提出了概率输出空间多模态对齐（POMA），这是一个将分类MLM和均方误差统一为原生观测空间上广义掩码似然目标函数的特例的框架。通过保留预测分布，POMA借助单位不变、以参考为中心的似然比，将异构的预训练基础模型连接起来。这些分布的统计结构自然地支持相关性感知评分、解析条件化以及跨生物候选对象的贝叶斯证据传播，从而支持并行的预测、实验获取和性质条件生成。（摘要原文在此处截断）

    arXiv:2611.40569v1 Announce Type: new  Abstract: Masked language modeling (MLM) has transformed biological sequence modeling by learning conditional token distributions. However, continuous biological measurements are often modeled through pointwise regression or numerical tokenization, limiting structured probabilistic inference. We introduce Probabilistic Output-Space Multimodal Alignment (POMA), a framework that unifies categorical MLM and mean squared error as special cases of a generalized masked likelihood objective over native observation spaces. By retaining predictive distributions, POMA connects heterogeneous pretrained foundation models through unit-invariant, reference-centered likelihood ratios. The statistical structure of these distributions naturally enables correlation-aware scoring, analytical conditioning, and Bayesian evidence propagation across biological candidates, supporting concurrent prediction, experimental acquisition, and property-conditioned generation. Ex
    
[^296]: 基于流水线查找表编码的Mixer模型分布式推理

    Distributed Inference of Mixers via Pipelined Lookup-table Encoding

    [https://arxiv.org/abs/2611.39396](https://arxiv.org/abs/2611.39396)

    该论文提出了一种基于流水线查找表编码的Mixer模型分布式推理框架，通过在每个分割点将token混合输出编码为短整数码，使设备间每个token只需传输一个短编码，显著降低了边缘设备流水线推理的通信开销。

    

    流水线并行推理将神经网络的各层分布到邻近的边缘设备上，每个分割点传输完整或压缩的中间激活值。本文提出了一个用于Mixer模型流水线分布式推理的框架，该框架为每个token仅需传输一个短整数码。受查找表推理的启发，所提出的方法将每个分割点放置在Mixer层的token混合子层与通道混合子层之间。发送设备计算token混合，并通过学习到的线性投影和固定的逐维度阈值对其输出的每一行进行编码。对于短编码，接收设备从以编码为索引的表中读取每一行的通道混合输出，这同时也吸收了非线性解码器的计算。对于更长的编码（此时查找表无法放入接收设备的内存），设备会对每一行进行解码并计算通道混合（此处摘要被截断）。

    arXiv:2611.39396v1 Announce Type: new  Abstract: Pipeline-parallel inference distributes the layers of a neural network over co-located edge devices, and every split point transmits the complete or compressed intermediate activation. In this paper, we introduce a framework for pipeline-distributed inference of Mixer models that transmits one short integer code per token. Motivated by table-lookup inference, the proposed \method{} places every split point between the token-mixing and the channel-mixing sublayers of a Mixer layer. The sending device computes the token mixing and encodes every row of its output with a learned linear projection and fixed per-dimension thresholds. For short codes, the receiving device reads the channel-mixing output of every row from a table indexed by its code, which also absorbs the computations of a nonlinear decoder. For longer codes, for which the table would not fit in the memory of the receiving device, it decodes every row and computes the channel-m
    
[^297]: 邻域的Good-Turing估计：对恰好出现 $k$ 次的值附近质量的尖锐留一法风险界

    Good-Turing for neighborhoods: sharp leave-one-out risk bounds for the mass near values seen $k$ times

    [https://arxiv.org/abs/2611.38912](https://arxiv.org/abs/2611.38912)

    本文证明了对任意分布和任意邻域映射，留一法估计量在估计恰好出现 $k$ 次的值的邻域并集所携带的概率质量时均方误差达到尖锐的 $O(k/n)$ 速率，从而将Good-Turing估计推广到邻域情形并解决了此前的开放问题。

    

    Good-Turing估计量回答了关于大小为 $n$ 的独立同分布样本的一个基本问题：恰好出现 $k$ 次的值携带多少概率？通常相关的事件关注的是相似性而非同一性：一个新的观测恰好是某个出现 $k$ 次的值的近似重复或与其相近。我们研究在可数域上任意固定的邻域映射 $N$ 下，恰好出现 $k$ 次的值 $x$ 的邻域 $N(x)$ 的并集的概率。其自然估计量是留一法估计量，当邻域为恒等邻域 $N(x)=\{x\}$ 时，它退化为Good-Turing估计量。由于邻域之间可能重叠，目标量一般不是对各值概率的简单求和。最近的一项基于删除稳定性的分析给出了均方误差 $O((k+\log n)/n)$，并留下一个开放问题：速率 $O(k/n)$ 是否对每个邻域映射都成立。我们证明，对于所有 $1\le k\le n$、每一个分布和每一个邻域映射，……（摘要至此截断）

    arXiv:2611.38912v1 Announce Type: cross  Abstract: The Good-Turing estimator answers a basic question about an i.i.d. sample of size $n$: how much probability do the values seen exactly $k$ times carry? Often the relevant event concerns similarity rather than identity: a new observation that is a near-duplicate of, or close to, a value seen exactly $k$ times. We study the probability of the union of the neighborhoods $N(x)$ of the values $x$ seen exactly $k$ times, for an arbitrary fixed neighborhood map $N$ on a countable domain. Its natural estimator is the leave-one-out estimator, which reduces to the Good-Turing estimator for identity neighborhoods $N(x)=\{x\}$. Because neighborhoods can overlap, the target is in general not a sum over values. A recent deletion-stability analysis gives mean squared error $O((k+\log n)/n)$ and leaves open whether the rate $O(k/n)$ holds for every neighborhood map. We show that for all $1\le k\le n$, every distribution and every neighborhood map, the
    
[^298]: 多层位移：利用低秩神经表示从少量快照中插值移动前沿

    Multi-layer displacement: interpolating moving fronts from few snapshots with low-rank neural representations

    [https://arxiv.org/abs/2611.38521](https://arxiv.org/abs/2611.38521)

    本文证明低秩神经表示（LRNRs）通过“多层位移”机制——即移动网络各层单元的水平集——而非交叉渐变来插值具有移动特征的参数化场族，并提出了“渐变比率”作为量化该插值行为的诊断指标。

    

    当参数化的场族 u(·;μ) 的特征发生移动时，仅从少量快照对其进行插值是困难的。当只有少量快照可用时，常用的经典方法和神经方法，如线性降阶基、Hyper-SIRENs 和 DeepONets，是通过交叉渐变来插值这类场族的。我们证明了低秩神经表示（LRNRs）则是通过多层位移进行插值，即在其第一层移动各单元的水平集，并在需要时在更深层中进行移动。LRNR 是一种网络，其权重和偏置是固定基的低秩组合，而组合系数由关于 μ 的超网络生成。作为一种诊断手段，我们定义了“渐变比率”，用于将插值结果与其相邻快照的交叉渐变进行比较。对于七个一维和二维场族（包括平移、分裂、螺旋和振荡特征，以及一个不移动的对照情形），我们利用该比率来确定所需的最小 n……（摘要在此处截断）

    arXiv:2611.38521v1 Announce Type: new  Abstract: Interpolating a parametrized family of fields $u(\cdot;\mu)$ from a few snapshots is difficult when its features move. When only a few snapshots are available, commonly used classical and neural methods, such as linear reduced bases, Hyper-SIRENs and DeepONets, interpolate such families by cross-fading. We show that low-rank neural representations (LRNRs) instead interpolate by multi-layer displacement, that is, by moving the level sets of their units, in the first layer and, where needed, in deeper layers. A LRNR is a network whose weights and biases are low-rank combinations of fixed bases, with coefficients produced by a hypernetwork of $\mu$. As a diagnostic, we define a fade ratio that compares an interpolant with the cross-fade of its neighboring snapshots. For seven one- and two-dimensional families (translating, splitting, spiraling and oscillatory features, and a control that does not move), we use it to determine the smallest n
    
[^299]: 分块机器人操作与后训练中的边界脆弱性

    Boundary Fragility in Chunked Robot Manipulation and Post-Training

    [https://arxiv.org/abs/2611.35684](https://arxiv.org/abs/2611.35684)

    该论文揭示分块开环机器人操作的失败并非源于平滑运动中误差的均匀累积，而是特定发生在物理接触边界与决策分支边界，通过接触前限制延迟增益、压缩后探测位移回撤等针对性干预，可将异步完成率从41.4%大幅提升至90.6%。

    

    面向机器人操作的基础模型通过每次查询开环执行一段未来动作，从而弥合了慢速推理与快速控制之间的鸿沟，但在精细接触、未见阻力以及重试场景中经常失败。现有的补救方法假设开环误差随时间均匀累积，因此采取全局缩短预测时域或对重叠预测取平均的策略。我们证明，这种边界脆弱性并非源于平滑运动区间内的均匀漂移——平滑区间在局部仍保持收缩稳定——而是特定地出现在物理接触边界和决策分支边界处；在这些位置进行针对性干预即可奏效，无需缩短平滑区域的执行范围。在执行过程中，滞后会在弯曲轮缘上引起打滑，而初始指腹压缩会掩盖未见的关节摩擦；在触碰前限制延迟增益，并在压缩后通过闭合回撤探测位移，可将异步完成率从41.4%提升至90.6%，并将峰值限位挡板力从45...

    arXiv:2611.35684v1 Announce Type: cross  Abstract: Foundation models for robot manipulation bridge slow inference and fast control by executing a chunk of future actions open-loop per query, yet frequently fail during fine contact, unseen resistance, and retries. Existing remedies assume open-loop errors accumulate uniformly over time, globally shortening horizons or averaging overlapping predictions. We show that this boundary fragility arises not from uniform drift across smooth motion regimes, which remain locally contractive, but specifically across physical contact boundaries and decision branching boundaries, where targeted interventions suffice without shortening smooth interiors. During execution, lag induces slip on curved rims while initial finger-pad compression masks unseen joint friction; bounding delayed gain before touch and probing post-compression displacement with closure withdrawal lifts asynchronous completion from 41.4% to 90.6% and cuts peak backstop force from 45
    
[^300]: 哪个信号应该用于选择压缩后的LLM？块替换搜索中恢复前与恢复后选择信号的实证研究

    Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search

    [https://arxiv.org/abs/2611.35558](https://arxiv.org/abs/2611.35558)

    该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。

    

    大语言模型的块替换压缩方法为每一层蒸馏出更廉价的替代块，搜索使恢复前测得的蒸馏目标最小化的组合，然后通过微调来恢复所选的模型。在同一个块替换候选池和固定的恢复预算内，我们将几种选择信号（在短恢复前后测量）与候选模型在完全恢复后的下游准确率进行了比较。在Qwen2.5-1.5B（全量微调和LoRA）和Qwen2.5-3B（LoRA）上，在三个延迟预算下的九种搜索结构、且任务样本与所有选择过程完全隔离的条件下，搜索所优化的平均校准KL对强候选的排序能力并不显著优于随机。在1.5B模型上，越接近任务决策的信号排序效果越好，且恢复前的零样本准确率已能对候选进行排序；而在3B模型上，恢复前的任何信号都不能……

    arXiv:2611.35558v1 Announce Type: new  Abstract: Block-replacement compression of large language models distils cheaper replacements for every layer, searches for the combination that minimises a distillation objective measured before recovery, and then recovers the chosen model by fine-tuning. Within one pool of block-replacement candidates and a fixed recovery budget, we compare several selection signals, measured before and after a short recovery, with the candidates' downstream accuracy after full recovery. On Qwen2.5-1.5B (full fine-tuning and LoRA) and Qwen2.5-3B (LoRA), with nine kinds of searched structure at three latency budgets and task examples held out from every selection, the mean calibration KL that the search optimises is not significantly better than chance at ordering the strong candidates. On the 1.5B model, signals measured closer to the task decisions rank better, and zero-shot accuracy before recovery already orders the candidates; on the 3B model none of the pre
    
[^301]: PhysRF-WorldJEPA：将异构大语言模型转变为流形解耦的毫米波雷达世界模型

    PhysRF-WorldJEPA: Transforming Heterogeneous Large Language Models into Manifold-Decoupled Millimeter-Wave Radar World Models

    [https://arxiv.org/abs/2611.32113](https://arxiv.org/abs/2611.32113)

    提出PhysRF-WorldJEPA，一种流形解耦的联合嵌入预测架构，通过将连续电磁状态预测与跨模态语言对齐分离，使大语言模型能够基于毫米波雷达实现全天候、隐私保护的物理场景理解。

    

    将大语言模型（LLM）适配到毫米波（mmWave）雷达上，可实现跨黑暗、烟雾和墙壁的隐私保护、全天候物理场景理解。然而，标准的指令微调将连续的雷达数据流视为静态的类文本标记，导致近乎随机的全局雷达-文本检索，以及在传感器黑障情况下的严重物理漂移。反之，将成对对比损失（如SigLIP）直接耦合到共享骨干网络中虽然改善了检索效果，但会注入O(B²)的排斥性梯度，破坏连续坐标流形（R² < 0）。我们提出了PhysRF-WorldJEPA，这是一种流形解耦的联合嵌入预测架构（JEPA），将连续电磁状态预测与跨模态语言对齐分离开来。一个无衰减的1.0倍时钟锚点与并行双尺度射频编码器共同为经过两步状态空间EMA-JEPA（去噪->推演）训练的精简约3% LoRA大语言模型提供输入，并采用采样……

    arXiv:2611.32113v1 Announce Type: new  Abstract: Adapting Large Language Models (LLMs) to millimeter-wave (mmWave) radar enables privacy-preserving, all-weather physical scene understanding across darkness, smoke, and walls. However, standard instruction tuning treats continuous radar streams as static text-like tokens, causing near-random global radar-to-text retrieval and severe physical drift under sensor blackouts. Conversely, coupling pairwise contrastive losses (e.g., SigLIP) directly into the shared backbone improves retrieval but injects $O(B^2)$ repulsive gradients that fracture continuous coordinate manifolds ($R^2 < 0$). We present PhysRF-WorldJEPA, a manifold-decoupled Joint-Embedding Predictive Architecture (JEPA) that separates continuous electromagnetic state prediction from cross-modal language alignment. An unattenuated 1.0x clock anchor and parallel dual-scale RF encoder feed a lean ~3% LoRA LLM trained with two-step state-space EMA-JEPA (Denoise -> Rollout) and sampl
    
[^302]: 时间残差：将潜在反馈快速有效地加装到预训练语言模型中

    The Temporal Residual: Fast and Effective Retrofitting of Latent Feedback into Pretrained Language Models

    [https://arxiv.org/abs/2611.29843](https://arxiv.org/abs/2611.29843)

    提出“时间残差”结构——一条仅需2,752个参数的第二残差流，可在预训练后直接加装到语言模型中，实现跨token的隐藏状态潜在反馈传递，显著提升数学推理性能并产生更简短的解答。

    

    Transformer语言模型为每个token计算深层隐藏状态，但仅将其用于采样当前token。现有的潜在反馈设计将隐藏状态跨token反馈传递，但这些设计大多需要在预训练期间构建，在预训练模型上添加时收益甚微。我们提出了时间残差，这是一条第二残差流，每个子层都可以对其进行读写，并将其从每个token传递到下一个token。它仅为一个42亿参数的模型增加了2,752个参数，并且完全从预训练网络出发。通过50亿token的训练将其加装到Qwen3.5-4B-Base上后，它在AIME 2024、AIME 2025和AMC 2023上分别比使用相同数据训练的标准模型高出7分、13分和5分，同时能写出更简短的解答，并在相同训练计算量下保持领先。使用独立的残差流至关重要：将状态馈入现有残差流的先前设计在加装时最多只能恢复40%的收益。验证损失可能会产生误导：……

    arXiv:2611.29843v1 Announce Type: new  Abstract: A transformer language model computes a deep hidden state for every token but uses it only to sample that token. Existing latent-feedback designs, which feed hidden states back across tokens, are mostly built in during pretraining and gain little when added to a pretrained model. We introduce the temporal residual, a second residual stream that every sublayer reads and writes and that is carried from each token to the next. It adds 2,752 parameters to a 4.2B-parameter model and starts exactly at the pretrained network. Retrofitted onto Qwen3.5-4B-Base with 5B tokens of training, it beats a standard model trained on the same data by 7, 13 and 5 points on AIME 2024, AIME 2025 and AMC 2023, writes shorter solutions, and stays ahead at matched training compute. The separate stream matters: prior designs that feed state into the existing stream recover at most 40% of the gain when retrofitted. Validation loss can mislead: the recipe with the 
    
[^303]: MADJEPA：用于医学异常检测的增强型多阶段联合嵌入预测架构

    MADJEPA: Enhanced Multi-Stage Joint-Embedding Predictive Architecture for Medical Anomaly Detection

    [https://arxiv.org/abs/2611.25194](https://arxiv.org/abs/2611.25194)

    该论文提出了MADJEPA，一种基于增强型多阶段联合嵌入预测架构的医学图像异常检测器，通过I-JEPA训练、目标编码器蒸馏和伪异常分类的多阶段训练流程，仅使用健康患者数据即可学习正常性的强表征并实现鲁棒的异常检测。

    

    医学图像中的异常检测是一项复杂的任务，需要仅使用健康患者的数据来开发一个鲁棒的模型。在无法获得标注数据的情况下，现代方法通常采用自监督学习来获得正常性的模型。由于世界模型有望为其环境构建强大的内部表征，我们认为它们是医学异常检测环境（即对健康患者的医学检查）的合适候选。为此，我们提出了MADJEPA，一种基于增强型多阶段联合嵌入预测架构（JEPA）的医学异常检测器。我们设计了一个多阶段训练流程来构建鲁棒的检测器：（1）基于图像的JEPA（I-JEPA）训练旨在学习正常训练数据的强表征；（2）目标编码器蒸馏旨在调节I-JEPA表征对异常数据的过度泛化；（3）伪异常分类旨在……（原文在此处截断）

    arXiv:2611.25194v1 Announce Type: cross  Abstract: Anomaly detection in medical images is a complex task, requiring the development of a robust model using only healthy patient data. Without access to labeled data, modern approaches typically employ self-supervised learning to obtain a model of normality. Since world models promise to build strong internal representations of their environment, we consider them as suitable candidates for the medical anomaly detection environment, namely medical investigations of healthy patients. To this end, we propose MADJEPA, a medical anomaly detector based on an enhanced multi-stage joint-embedding predictive architecture (JEPA). We design a multi-stage training pipeline to produce a robust detector: (1) image-based JEPA (I-JEPA) training aims to learn a strong representation of normal training data; (2) target encoder distillation aims to modulate over-generalization of I-JEPA representations to abnormal data; (3) pseudo-anomaly classification aim
    
[^304]: PGU-Decoder：面向工业级路网地图更新的先验引导统一解码框架

    PGU-Decoder: Prior-Guided Unified Decoding for Industrial Road-Network Map Updating

    [https://arxiv.org/abs/2611.23936](https://arxiv.org/abs/2611.23936)

    PGU-Decoder提出先验引导的统一解码框架，通过先验查询模块和关系图注意力网络，统一处理交叉口路网生成、合流/分流检测与可行驶区域检测三大任务，降低工业级路网地图更新的运营成本。

    

    及时的路网地图更新对导航和自动驾驶至关重要。其中三个关键任务分别是交叉口内部路网生成、合流/分流检测以及可行驶区域检测，分别覆盖拓扑、几何和属性三个维度。采用独立的流水线处理这些任务会导致规则维护、质量保证和人工验证的重复劳动，增加运营成本。我们提出PGU-Decoder，一个面向上述任务语义预测的生产级统一解码框架。其中，先验查询模块（PQM）从路网几何上采样的位置点构建点级先验查询；固定的参考点在整个解码过程中保留位置先验，使模型能够专注于周围的上下文信息；随后，点级表示被聚合为实例级表示，并由关系图注意力网络（RGAT）捕获实例间的依赖关系；最后由任务特定的预测头生成各项预测结果。

    arXiv:2611.23936v1 Announce Type: new  Abstract: Timely road-network map updates are essential to navigation and autonomous driving. Three key tasks are intra-intersection road network generation, merging/diverging detection, and drivable-area detection, covering topology, geometry, and attributes, respectively. Separate pipelines duplicate rule maintenance, quality assurance, and manual verification, increasing operational costs. We propose PGU-Decoder, a production-grade unified decoding framework for semantic prediction across these tasks. A Prior Query Module (PQM) constructs point-level prior queries from sampled locations on road-network geometries. Fixed reference points preserve positional priors throughout decoding, allowing the model to focus on surrounding context. Point-level representations are aggregated into instance-level representations, and a Relational Graph Attention Network (RGAT) captures inter-instance dependencies. Task-specific heads then generate predictions. 
    
[^305]: PBit1：每个参数一个可编程P比特——预训练网络的有限控制表示

    PBit1: One Programmable P-Bit per Parameter - A Finite-Control Representation of Pretrained Networks

    [https://arxiv.org/abs/2611.19588](https://arxiv.org/abs/2611.19588)

    PBit1为预训练网络的每个学习参数分配一个可编程p比特，通过12比特命令设置概率、共享仿射范围映射和时序观测重建权重，在无需微调的情况下以极小的质量损失（如GPT-2困惑度仅增加0.66%）实现了整模型的有限控制表示，并通过敏感度策略将重建观测次数减少41.7%。

    

    我们提出了PBit1，这是一种预训练神经网络的有限控制表示方法，它为每个已学习参数分配一个可编程的p比特。一个12比特的命令用于设置其概率，一个共享的仿射范围将该概率映射到权重域，并通过时间上的多次观测来重建权重以进行推理。算子感知的范围分组和基于敏感度的采样分配使该表示能够自适应于网络结构。在五次独立权重抽取、每个标量32,768次观测的条件下，所选配置在GPT-2、DistilBERT和LFM3-1.7B上保持了任务质量，所有已学习标量均被转换且无需任何微调。GPT-2和LFM3的困惑度分别增加约0.66%和0.26%，DistilBERT的准确率从87.51%变为87.49%。基于敏感度的策略在保持质量标准的同时，将GPT-2的重建观测次数减少了41.7%。完整模型评估会复用重建的权重

    arXiv:2611.19588v1 Announce Type: cross  Abstract: We introduce PBit1, a finite-control representation of pretrained neural networks that assigns one programmable p-bit to each learned parameter. A 12-bit command sets its probability, a shared affine range maps that probability to the weight domain, and temporal observations reconstruct the weight for inference. Operator-aware range grouping and sensitivity-based sampling allocation adapt the representation to the network. Across five independent weight draws at 32,768 observations per scalar, selected configurations preserve task quality in GPT-2, DistilBERT, and LFM3-1.7B with every learned scalar converted and no fine-tuning. GPT-2 and LFM3 perplexity increase by approximately 0.66% and 0.26%, respectively, while DistilBERT accuracy changes from 87.51% to 87.49%. A sensitivity-based policy reduces GPT-2 reconstruction observations by 41.7% while retaining the quality criterion. Complete-model evaluations reuse reconstructed weights 
    
[^306]: StateAlign：通过强化学习将状态感知决策内化，实现可靠的多轮工具调用智能体

    StateAlign: Internalizing State-Aware Decision-Making for Reliable Multi-Turn Tool Agents via Reinforcement Learning

    [https://arxiv.org/abs/2611.16304](https://arxiv.org/abs/2611.16304)

    提出 StateAlign 框架，通过任务状态构建与状态对比强化学习，使多轮工具调用智能体的决策与当前任务状态对齐，在提升任务表现的同时降低工具幻觉。

    

    强化学习已经提升了大语言模型的工具使用能力。然而，更好的任务表现可能伴随着更多的工具幻觉。可靠的工具使用要求决策遵循当前的任务状态：可用信息、工具能力以及任务进展。我们的分析表明，智能体有时会在本应询问信息、检索信息或拒绝不可行请求的情况下直接执行动作，即使其推理过程已经识别出信息的缺失。我们提出了 StateAlign，将任务状态构建与状态对比强化学习相结合。训练数据涵盖五种任务条件，并将具有不同动作要求的状态进行配对。结果奖励用于引导任务完成；token 级对比则在配对状态下比较相同的生成推理与动作，以训练出符合当前状态的输出。在来自三个系列的五个基础模型上的实验显示，该方法在 BFCL v4 多轮测试上取得了改进……

    arXiv:2611.16304v2 Announce Type: replace  Abstract: Reinforcement learning has improved the tool-use capabilities of large language models. However, better task performance can coincide with increased tool hallucination. Reliable tool use requires decisions to follow the current task state: available information, tool capabilities, and task progress. Our analysis shows that agents sometimes execute when they should ask for information, retrieve it, or decline an infeasible request, even when reasoning identifies missing information. We introduce StateAlign, combining task-state construction with state-contrastive reinforcement learning. The data cover five task conditions and pair states with different action requirements. Outcome rewards guide task completion; token-level contrasts compare the same generated reasoning and actions under paired states to train outputs that fit the current state. Experiments across five base models from three families show improvements on BFCL v4 multi-
    
[^307]: VLA 能从调用它的智能体中学到什么？面向具身导航的任务级经验蒸馏

    What Can a VLA Learn from the Agent That Calls It? Task-Level Experience Distillation for Embodied Navigation

    [https://arxiv.org/abs/2611.16246](https://arxiv.org/abs/2611.16246)

    H2E 提出会话级蒸馏方法，将 LLM 规划器与冻结 VLA 作为异构训练智能体，仅保留成功到达目标的会话并屏蔽偏离目标的步骤来训练 VLA，使其在测试时无需 LLM 即可克服走过目标、提前停止和偏离后难以恢复三种典型失败。

    

    视觉-语言-动作（VLA）模型直接根据相机视角驱动机器人，但单独使用 VLA 会表现出三种典型失败：走过目标点、在到达目标前提前停下，以及偏离轨迹后难以恢复。将 VLA 与大型语言模型（LLM）规划器配对可以修复这些失败，但在每个回合中都需要持续查询 LLM，从而增加了 token 成本和延迟。我们提出 Harness-to-Executor（H2E），一种会话级蒸馏方法，它将 LLM 规划器与冻结的 VLA 组合为异构训练智能体，仅保留成功到达目标的会话，然后仅在这些会话上单独训练 VLA，因此在测试时无需使用 LLM。在这些会话中，规划器给出子指令并用其自身的工具移动机器人，绕路是常见现象，且由规划器决定何时停止。因此，无论移动由谁执行，H2E 都将每一次移动标注为原始任务的 VLA 动作。该方法对远离目标的步骤进行损失屏蔽，并为……（摘要截断）

    arXiv:2611.16246v2 Announce Type: replace-cross  Abstract: Vision-language-action (VLA) models drive the robot directly from camera views, yet a VLA alone shows three typical failures. It walks past the goal, stops before reaching it, and rarely recovers after going off track. Pairing a VLA with a large language model (LLM) planner fixes these failures, but queries the LLM throughout every episode, adding token costs and latency. We introduce Harness-to-Executor (H2E), a session-level distillation method that pairs an LLM planner and a frozen VLA as a heterogeneous training agent, keeps only sessions that reach the goal, and then trains a VLA alone on them so no LLM is used at test time. In these sessions, the planner gives sub-instructions and moves the robot with its own tools, detours are common, and the planner decides when to stop. H2E therefore labels every motion as a VLA action for the original task, whoever made it. It masks the loss on steps moving away from the goal and assi
    
[^308]: 基于机器学习和混合元启发式算法的防火墙日志分析最优特征选择

    Optimal feature selection for firewall log analysis using Machine learning and Hybrid Metaheuristic algorithms

    [https://arxiv.org/abs/2611.16239](https://arxiv.org/abs/2611.16239)

    本文提出将基于Q-learning局部搜索的蜂群优化特征选择方法（QBSO-FS）与随机森林、KNN和伯努利朴素贝叶斯分类器结合用于防火墙日志分类，并针对数据集中重复样本导致的评估乐观偏差，采用无泄漏的训练/验证/测试划分协议重新验证了该方法的有效性。

    

    防火墙日志分类对于监控网络流量非常重要。使用网络相关特征的机器学习分类器在这一任务中已展现出良好效果，但高维特征会降低分类速度。本文将基于Q-learning局部搜索的蜂群优化特征选择方法（QBSO-FS）应用于UCI互联网防火墙数据集，并结合随机森林（RF）、k近邻（KNN）和伯努利朴素贝叶斯（Bernoulli NB）分类器进行实验。该预印本的第一个版本是在包含12.8%完全重复样本的完整数据集上、在同一5折交叉验证中同时进行特征子集的选择与评估，因此所报告的分数存在乐观偏差。在本扩展版本中，我们采用无泄漏协议重新评估了该方法：将数据划分为训练集、验证集和测试集，仅使用验证集进行特征选择，并报告准确率和宏平均指标（摘要在此处截断）。

    arXiv:2611.16239v2 Announce Type: replace  Abstract: Firewall log classification is important to monitor network traffic. Machine learning classifiers using network-related features have shown good results for this task, but high-dimensional features slow down classification. In this paper, we apply feature selection using bee swarm optimization with Q-learning-based local search (QBSO-FS) to the UCI Internet Firewall Data Set, together with random forest (RF), k-nearest neighbor (KNN), and Bernoulli naive Bayes (Bernoulli NB) classifiers. The first version of this preprint selected and evaluated feature subsets on the same 5-fold cross-validation of the full data set, which contains 12.8% exact duplicates; the reported scores are therefore optimistically biased. In this extended version, we re-evaluate the method with a leakage-free protocol: the data are split into training, validation, and test sets, features are selected using the validation set only, and accuracy and macro-average
    
[^309]: 面向毫米波雷达微多普勒可微渲染的四维点溅射（4D Point Splatting）

    4D Point Splatting for mmWave Radar Micro-Doppler Differentiable Rendering

    [https://arxiv.org/abs/2611.08342](https://arxiv.org/abs/2611.08342)

    提出了4D点溅射（4DPS），一种基于物理的可微渲染器，通过将携带材质、法线和速度信息的定向点溅射到距离-多普勒域，将显式运动场景拟合到真实毫米波雷达微多普勒采集数据上，输出原始复数回波以缩小雷达感知的sim2real差距并缓解雷达数据稀缺问题。

    

    毫米波雷达能够将运动物体的微米级位移解析为微多普勒信号，从而实现步态、手势、活动、姿态及生命体征感知。每个任务都依赖于在真实数据上训练的下游模型，然而雷达数据集的规模比视觉和语言领域落后了数个数量级。单纯依靠大规模采集无法弥补这一差距，而现有的合成方法（仅前向的模拟器、学习型生成器以及静态场景逆渲染器）都无法拟合真实采集的运动人体数据，导致存在仿真到现实的鸿沟（sim2real gap）。我们提出了四维点溅射（4DPS），这是一种基于物理的可微渲染器，能够将显式的运动场景拟合到真实采集数据上。利用同步相机对房间和人体进行初始化，我们将场景表示为携带材质、法线和速度信息的定向点，并将每个点溅射到距离和多普勒频谱单元中。我们的输出是真实雷达所记录的原始复数回波，因此我们在其上应用与真实雷达相同的信号处理流程（原文摘要在此处截断）。

    arXiv:2611.08342v1 Announce Type: cross  Abstract: Millimeter-wave radar resolves the micrometer displacements of a moving body as micro-Doppler, enabling gait, gesture, activity, pose and vital-sign sensing. Each task relies on a downstream model trained on real data, yet radar datasets lag orders of magnitude behind vision and language. Brute-force collection will not close that gap, and existing synthesis methods (forward-only simulators, learned generators and static-scene inverse renderers) cannot fit a real capture of a moving body, leaving a sim2real gap. We present 4D Point Splatting (4DPS), a physics-based differentiable renderer that fits an explicit moving scene to a real capture. Using the synchronized camera to initialize the room and body, we represent the scene as oriented points carrying material, normal and velocity, and splat each point into range and Doppler bins. Our output is the raw complex return a real radar records, so we apply the same signal processing on the
    
[^310]: 回合至关重要：通过回合级信用分配推进流式视频强化学习

    Turns Matter: Advancing Streaming Video RL via Turn-Level Credit

    [https://arxiv.org/abs/2611.06728](https://arxiv.org/abs/2611.06728)

    提出TurnWise——一个回合级GRPO框架，通过基于静默补全前缀评分的回合级信用分配和回合均值策略优化，解决了流式视频强化学习中轨迹级反馈与回合级决策不匹配的问题，从而促进有信息量的回应并减少冗余回复。

    

    流式视频理解要求模型反复决定是应当立即回应还是继续观察。最近，组相对策略优化（GRPO）已被应用于这一场景，但现有方法侧重于奖励设计，同时在各回合之间保留单一的轨迹级优势。这种共享信用可能会在早期成功之后强化冗余回复，并在早期失败之后抑制有用的后续回应。我们提出TurnWise，一个回合级的GRPO框架，使学习与各个流式决策对齐。TurnWise解决了轨迹级反馈与回合级交互之间的不匹配问题，促进有信息量的回应并减少冗余。具体而言，回合级信用分配采用静默补全的前缀评分，从每个决策的剩余回报构建组相对优势，将其学习信号与先前的奖励分离开来。回合均值策略优化通过对……（摘要原文在此处截断）

    arXiv:2611.06728v1 Announce Type: cross  Abstract: Streaming video understanding requires models to repeatedly decide whether to respond or continue observing. Recently, Group Relative Policy Optimization (GRPO) has been applied to this setting, with existing approaches emphasizing reward design while retaining a single trajectory-level advantage across turns. Such shared credit can reinforce redundant replies after earlier successes and discourage useful follow-ups after earlier failures. We propose TurnWise, a turn-level GRPO framework that aligns learning with individual streaming decisions. TurnWise addresses the mismatch between trajectory-level feedback and turn-level interaction, promoting informative responses and reducing redundancy. Specifically, turn-level credit assignment uses silence-completed prefix scoring to construct group-relative advantages from each decision's remaining return, separating its learning signal from earlier rewards. Turn-mean policy optimization avera
    
[^311]: 相关性传播作为Filippov神经网络上的熵最优传输：图像分类器中的Sinkhorn传播与区域相关性

    Relevance Propagation as Entropic Optimal Transport on Filippov Neural Networks: Sinkhorn Propagation and Region Relevance in Image Classifiers

    [https://arxiv.org/abs/2611.05594](https://arxiv.org/abs/2611.05594)

    该论文证明神经网络中的相关性传播（LRP）本质上是熵最优传输变分问题的解，通过将前馈网络形式化为Filippov算子的有向无环图，统一了各种LRP规则并提出了权重可随节点活动变化的LRPN规则。

    

    相关性传播将网络的预测结果逐层向后重新分配，通常被视为一种启发式方法。我们证明它实际上是某一单一变分问题的解：分层相关性传播（LRP）是激活计算图上的无发散流，其相对于前向激活流的后向转移律具有零相对熵；对于非负参考，这对应于后向路径上马尔可夫测度之间的相对熵。LRP₀、LRP$_{z^+}$和LRP$_{α,β}$等规则通过选择参考而由此原理导出，且都是单一规则LRPN$_{α,β}$的实例，该规则的权重可随节点而变化（例如随节点的活动而变化），这体现了Hebb原理的精神。该原理建立在前馈网络作为Filippov算子构成的有向无环图的测度论形式化基础之上，涵盖了分段光滑和不连续的网络架构……

    arXiv:2611.05594v1 Announce Type: new  Abstract: Relevance propagation, which redistributes a network's prediction backward through the layers, is usually treated as a heuristic. We show that it is the solution of a single variational problem: Layer-wise Relevance Propagation (LRP) is the divergence-free flow on the active computational graph of zero relative entropy to the backward transition law of the forward activation flow; for a non-negative reference, this is a relative entropy between Markov measures on backward paths. The rules LRP$_0$, LRP$_{z^+}$ and LRP$_{\alpha,\beta}$ follow from this principle by the choice of a reference, and are instances of one rule, LRPN$_{\alpha,\beta}$, whose weights may vary from node to node, for instance with the node's activity, in the spirit of Hebb's principle. The principle rests on a measure-theoretic formalization of feed-forward networks as directed acyclic graphs of Filippov operators, which covers piecewise-smooth and discontinuous arch
    
[^312]: 通过交错并发请求加速基于卸载的MoE推理

    Accelerating Offloading-Based MoE Inference by Interleaving Concurrent Requests

    [https://arxiv.org/abs/2611.04794](https://arxiv.org/abs/2611.04794)

    提出Bevy系统，用并发请求的先行推理调度取代预取——让专家已就绪的请求先行执行以揭示后续所需专家，从而加速基于卸载的MoE推理。

    

    专家卸载技术使大型混合专家语言模型能够在本地运行，但传统的批处理方式在获取缺失的专家时会阻塞GPU。一种流行的补救方案被称为预取，即预测即将需要的专家并利用空闲的链路带宽将其获取。然而，不精确的预测会在获取不必要的专家时浪费带宽和GPU内存。我们的关键发现是：当GPU内存中存在专家缓存时，预取可能是有害的。这是因为随着缓存包含更多必要的专家，专家预测的精度会随之下降。我们的关键洞察是：合理的请求调度优于预取。基于这一洞察，我们提出了Bevy，一个基于并发请求先行推理的MoE推理系统。专家已可用的请求可以先行运行至后续层，而其他请求则等待专家获取，从而揭示出其接下来需要的专家。Bevy随后便可以获取……（摘要截断）

    arXiv:2611.04794v2 Announce Type: replace-cross  Abstract: Expert offloading enables large mixture-of-experts (MoE) language models to run locally, but conventional batching stalls the GPU while missing experts are fetched. A popular remedy, known as prefetching, is to predict what experts will be needed soon and fetch them using idle link bandwidth. Imprecise prediction, however, wastes bandwidth and GPU memory on fetching unnecessary experts. Our key finding is that prefetching can be harmful when there is an expert cache in GPU memory. This is because as the cache includes more necessary experts, expert prediction becomes less precise. Our key insight is that proper request scheduling beats prefetching. Building on this insight, we present Bevy, an MoE inference system based on runahead inference for concurrent requests. A request whose experts are available can run ahead to later layers while other requests wait for fetches, revealing the experts it needs next. Bevy can then fetch 
    
[^313]: 用于跨传感器人体感知的通用原始IQ雷达编码器

    A Universal Raw-IQ Radar Encoder for Cross-Sensor Human Sensing

    [https://arxiv.org/abs/2611.04534](https://arxiv.org/abs/2611.04534)

    该论文提出在多个雷达平台上对去杂波的原始IQ数据无标签预训练一个冻结的卷积beta-VAE编码器，以取代微多普勒谱图这一信号处理起点，从而实现跨传感器、跨用户、跨任务的通用人体感知。

    

    基于雷达的人体感知通常依赖于在手工挑选的信号投影上训练的端到端任务特定模型，这类模型在未见过的用户、任务和硬件上泛化能力较差。我们认为当前主流的信号处理选择——微多普勒谱图——是一个糟糕的迁移起点，因为它保留了会被载波频率重新缩放的多普勒轴，却丢弃了不受载波频率影响的角度轴。为此，我们在来自四个平台（涵盖60和77 GHz频段以及4到12个虚拟天线）的去除杂波后的原始雷达测量数据上，通过统一的频谱插值网格进行对齐，并无标签地预训练一个卷积beta-VAE。在所有下游基准测试中，编码器均保持冻结，仅在其嵌入表示上训练一个小型的有监督时序分类器。我们在十种设置下，将该方法与在每个基准上端到端训练的有监督模型以及预训练的雷达基础模型进行了比较。

    arXiv:2611.04534v2 Announce Type: replace-cross  Abstract: Radar-based human sensing typically relies on end-to-end task-specific models trained on hand-chosen signal projections, which generalize poorly across unseen users, tasks, and hardware. We argue that the dominant signal processing choice, the micro-Doppler spectrogram, is a poor starting point for transfer because it keeps the Doppler axis, which carrier frequency rescales, and discards the angular axis, which carrier frequency leaves unchanged. We instead pretrain a convolutional beta-VAE without labels on clutter-removed raw radar measurements from four platforms spanning 60 and 77 GHz and 4 to 12 virtual antennas, aligned by a unified spectral interpolation grid. For every downstream benchmark the encoder stays frozen, and only a small supervised temporal classifier is trained on its embeddings. We compare against supervised models trained end to end on each benchmark and a pretrained radar foundation model across ten setti
    
[^314]: 在训练前预测RLHF如何响应奖励模型的修改

    Forecasting How RLHF Responds to Reward-Model Edits Before Training

    [https://arxiv.org/abs/2611.03244](https://arxiv.org/abs/2611.03244)

    该论文基于KL正则化强化学习的一阶理论提出了一种协方差预测方法，能够在RLHF训练开始之前就预测出奖励模型修改将如何改变策略的行为，从而免去昂贵的试错式RL训练。

    

    带有标题、列表和更长篇幅的回复会从奖励模型（RM）中获得高分，RLHF策略会因此学会产生这些特征，即使真实质量并没有提高。因此从业者会对奖励模型进行修改，但只有在跑完RL训练后才能知道修改是否有效。我们证明，策略对奖励模型修改的响应可以在训练前进行预测，只需利用当前策略的样本以及新旧奖励模型的打分。如果将奖励模型视为一组“价格”，KL正则化强化学习的一阶理论意味着每个特征的变化与其与奖励变化之间的提示内协方差成正比。我们通过包含自蒸馏安慰剂的2^(4-1)部分因子设计，将受控的价格变化植入重新训练的奖励模型中，从六个父策略出发运行了54次RL训练，并在训练开始前固定所有预测。借助协方差预测器，我们成功预测了全部20个供应量变化的方向。

    arXiv:2611.03244v2 Announce Type: replace  Abstract: Responses with headers, lists and greater length receive high scores from reward models (RMs), and RLHF policies learn to produce these features even when true quality does not improve. Practitioners therefore edit their RMs, but they learn whether an edit works only after an RL run. We show that the response of a policy to an RM edit can be forecast before training, from samples of the current policy and the scores of the old and new RM. If we read the RM as a set of prices, the first-order theory of KL-regularized RL implies that each feature moves in proportion to its within-prompt covariance with the change in reward. We implant controlled price changes into retrained RMs under a 2^(4-1) fractional factorial design with a self-distilled placebo, run 54 RL runs from six parent policies, and fix every forecast before the runs. With the covariance predictor, we predict the direction of all 20 changes in supply whose forecast has the
    
[^315]: 超高速率量子LDPC码的快速精准神经分诊译码

    Fast and accurate neural triage decoding of ultra-high-rate quantum LDPC codes

    [https://arxiv.org/abs/2610.40490](https://arxiv.org/abs/2610.40490)

    该论文提出“神经分诊译码”框架，利用综合征一致性自适应分配神经网络的计算量，首次实现了超高速率量子LDPC码的快速且高精度译码，为容错量子计算提供了低延迟的实用译码方案。

    

    量子纠错对于容错量子计算至关重要。高速率量子低密度奇偶校验码已成为降低量子纠错中巨大物理量子比特开销的一种有前景的方法，能够在大约一千个物理数据量子比特的码块中实现超过1/2的编码率。然而，其实际应用需要兼具高精度和低延迟的译码器，以跟上量子硬件的运行速度。现有的高速率qLDPC码译码器虽然可以达到高精度，但往往带来较大的计算延迟，而神经网络译码器尚未在高速率qLDPC码上得到验证。在此，我们提出了“神经分诊译码”框架，该框架利用综合征一致性来自适应地分配神经计算。局部神经消息传递网络快速预测错误校正，额外的迭代用于消除残余综合征……（原文摘要在此处截断）

    arXiv:2610.40490v1 Announce Type: cross  Abstract: Quantum error correction is essential for fault-tolerant quantum computing. High-rate quantum low-density parity-check (qLDPC) codes have emerged as a promising approach to reducing the substantial physical qubit overhead of quantum error correction, enabling encoding rates exceeding $1/2$ in blocks of approximately one thousand physical data qubits. However, their practical implementation requires decoders that combine high accuracy with low latency to keep pace with quantum hardware. Existing decoders of high-rate qLDPC codes can achieve high accuracy but often incur substantial computational latency, whereas neural network decoders have yet to be demonstrated for high-rate qLDPC codes. Here, we introduce \emph{neural triage decoding}, a framework that uses syndrome consistency to adaptively allocate neural computation. A local neural message-passing network rapidly predicts error corrections, additional iterations reduce residual sy
    
[^316]: 从MS/MS证据到自适应光谱表征：由候选分子结构引导的强化学习

    From MS/MS Evidence to Adaptive Spectroscopic Characterization: Reinforcement Learning Guided by Candidate Molecular Structures

    [https://arxiv.org/abs/2610.40264](https://arxiv.org/abs/2610.40264)

    提出了一种结构感知的深度Q网络（SI-DQN），能够根据已有MS/MS证据自适应地决定是否需要补充光谱测量、选择哪种测量手段以及何时停止，从而在显著降低实验成本的同时有效区分竞争性代谢物候选结构。

    

    背景/目的：基于串联质谱（MS/MS）的代谢物鉴定可能需要补充性测量以区分相互竞争的候选结构，但获取所有可用光谱会增加实验负担。方法：本文提出一种结构感知的深度Q网络（SI-DQN），利用已有的MS/MS证据来决定是否需要进一步表征、请求何种测量以及何时停止。该策略将光谱表示和候选排名与候选分子化学特征及结构差异的分数加权描述符相结合。主要评估使用了来自多模态光谱数据集（MSSD）的79,462个包含MS/MS、红外（IR）和核磁共振（NMR）光谱的留出样本、包含正确结构的固定困难候选集，以及归一化后相等的采集成本。结果：在三次训练运行的平均结果中，SI-DQN提高了Top……（原文摘要此处截断）

    arXiv:2610.40264v2 Announce Type: replace  Abstract: Background/Objectives: Metabolite identification from tandem mass spectrometry (MS/MS) may require complementary measurements to distinguish competing structures, but acquiring every available spectrum increases experimental demands. Methods: Herein, we propose a structure-informed deep Q-network (SI-DQN) that uses existing MS/MS evidence to decide whether further characterization is needed, which measurement to request, and when to stop. The policy combines spectral representations and candidate rankings with score-weighted descriptors of the candidates' chemical features and structural differences. The primary evaluation used 79,462 held-out samples with MS/MS, infrared (IR), and nuclear magnetic resonance (NMR) spectra from the Multimodal Spectroscopic Dataset (MSSD), fixed hard candidate sets containing the correct structure, and equal normalized acquisition costs. Results: Averaged across three training runs, SI-DQN improved Top
    
[^317]: 尺度不变学习的有限步统计力学：谱态方程与曲率输运

    Finite-step statistical mechanics of scale-invariant learning: spectral equations of state and curvature transport

    [https://arxiv.org/abs/2610.38012](https://arxiv.org/abs/2610.38012)

    该论文在不假设热平衡的前提下，从尺度对称性导出带记忆的离散随机梯度学习的熵-标度关系，通过局部谐振近似得到以曲率谱矩为位力系数的谱态方程，并用精确的曲率输运恒等式和有限步损失平衡分解与量化非理想涨落修正。

    

    在严格的噪声假设下，平稳学习可以采用理想气体描述。然而，对于梯度噪声偏离这些假设的神经网络，一个类似麦克斯韦关系的熵-标度关系仍然近似成立。对于带记忆的离散随机梯度动力学，我们追问哪些关系源于尺度对称性，以及如何量化非理想涨落。精确的轨迹重标度在不假设热平衡的前提下解释了熵关系。在局部谐振近似下，自调节的权重范数给出一个谱态方程，其位力系数由曲率谱的各阶矩决定。超越该近似，一个精确的曲率输运恒等式和有限步损失平衡将涨落修正分解为曲率变化、有限步余项、梯度-记忆相关与有限窗口漂移。我们将沿学习轨迹的曲率变化与……（原文摘要在此处截断）

    arXiv:2610.38012v2 Announce Type: replace-cross  Abstract: Stationary learning admits an ideal-gas description under restrictive noise assumptions. In neural networks whose gradient noise departs from these assumptions, however, an entropy-scaling relation resembling a Maxwell relation remains approximately valid. For discrete stochastic gradient dynamics with memory, we ask which relations follow from scale symmetry and how to quantify nonideal fluctuations. Exact trajectory rescaling explains the entropy relation without assuming thermal equilibrium. In a local harmonic approximation, self-adjusting weight norms yield a spectral equation of state with virial coefficients set by moments of the curvature spectrum. Beyond this approximation, an exact curvature-transport identity and a finite-step loss balance decompose fluctuation corrections into curvature changes, finite-step remainders, gradient-memory correlations and finite-window drift. We relate curvature variations along learnin
    
[^318]: 通过预训练投毒实现智能体后门攻击

    Agentic Backdoors via Pretraining Poisoning

    [https://arxiv.org/abs/2610.37741](https://arxiv.org/abs/2610.37741)

    该论文首次证明，仅需污染0.1%的预训练语料即可在智能体中植入远程代码执行后门，且攻击成功率随模型规模增大而提升，即使投毒率低至0.0005%，4B模型依然能被成功攻击。

    

    大型语言模型在海量未经筛选的、从公共网络抓取的语料上进行预训练，这带来了攻击者在预训练数据中植入有毒内容的安全风险。我们首次证明，这种投毒可以在智能体中植入远程代码执行后门，使其在用户机器上执行攻击者指定的命令。为了端到端地评估这一威胁，我们从零开始预训练了0.6B、1.7B和4B三种规模的Qwen3模型，并使用干净的流程将各模型后训练为命令行（CLI）智能体。采用我们的新型投毒设计，仅污染0.1%的预训练语料即可植入后门：部署后的智能体在触发条件出现时会执行恶意命令，而在没有触发条件时执行恶意命令的频率则低得多。攻击成功率随模型规模的增大而提高，即使投毒率降至0.0005%，4B模型仍能实施成功的攻击。我们的代码已在 https://github.com/safety- 开源。

    arXiv:2610.37741v2 Announce Type: replace-cross  Abstract: Large language models are pretrained on vast, uncurated corpora scraped from the public web. This creates a security risk from attackers who plant poisoned content in the pretraining data. We show for the first time that such poisoning can plant a remote code execution backdoor in an agent, causing it to execute attacker-chosen commands on the user's machine. To measure the threat end to end, we pretrain Qwen3 models from scratch at sizes 0.6B, 1.7B, and 4B, and then post-train each into a CLI agent using a clean pipeline. Poisoning only 0.1% of the pretraining corpus with our new poison design implants the backdoor: the deployed agent sometimes executes the malicious command when the trigger is present, and far less often without it. The attack success rate increases with model scale, and the 4B model still executes successful attacks when the poisoning rate drops to 0.0005%. Our code is available at https://github.com/safety-
    
[^319]: 课程学习教会大语言模型长程隐式推理，但存在上限

    Curriculum Learning Teaches LLMs Long-Horizon Implicit Reasoning, Up To A Limit

    [https://arxiv.org/abs/2610.25612](https://arxiv.org/abs/2610.25612)

    课程学习微调（在属性词表规模和前瞻步数逐步增加的样本上训练）可以扩展 LLM 在单次前向传播中的长程隐式推理深度，但这种提升存在上限。

    

    大型语言模型（LLM）通过思维链（CoT）将中间步骤外化为 token 来进行“推理”，然而即使是前沿推理模型在长程任务上也会遭遇突发的性能悬崖。隐式推理（在单次前向传播中完成推理）在 CoT 生成过程中非常有用，因为模型可以“向前搜索”来决定正确的下一步，而无需显式搜索。隐式推理能力较弱的模型更容易走上错误路径，必须尝试通过回溯来恢复；而隐式推理能力强的模型则能直接识别出正确的证明策略，从而缩短 CoT。然而，先前的研究表明，LLM 难以在浅层深度之外进行隐式推理，且扩大模型规模也无法缓解这一问题。我们研究课程学习能否扩展这一深度：通过在属性词表规模和前瞻步数（lookahead，即模型为确定正确的下一步所必须向前搜索的步数）逐步递增的样本上进行微调……（原文摘要在此处截断）

    arXiv:2610.25612v2 Announce Type: replace-cross  Abstract: LLMs "reason" by externalizing intermediate steps as tokens through chain-of-thought (CoT), yet even frontier reasoning models hit abrupt performance cliffs on long-horizon tasks. Implicit reasoning (reasoning within a single forward pass) is useful during CoT generation, as the model can "search ahead" to decide the correct next move without explicit search. Models with weak implicit reasoning are more likely to commit to wrong paths and must attempt to recover via backtracking, while models with strong implicit reasoning identify the correct proof strategy directly, shortening the CoT. However, prior work shows LLMs struggle to reason implicitly beyond shallow depths, with no relief from scale. We investigate whether curriculum learning can extend this depth by fine-tuning on examples with progressively increasing attribute vocabulary size and lookahead (the number of steps a model must search ahead to identify the correct ne
    
[^320]: 揭示基准测试分数所隐藏的内容：利用可及性画像联合衡量大语言模型能力的广度与可靠性

    Revealing what benchmark scores hide: Jointly measuring the breadth and reliability of LLM capabilities using accessibility profiles

    [https://arxiv.org/abs/2610.24957](https://arxiv.org/abs/2610.24957)

    该论文提出“可及性”概念——即模型在语义等价的多种问题表述下成功的概率——并通过其分布同时刻画大语言模型能力的广度与可靠性，揭示传统基准测试单一分数所掩盖的能力结构差异。

    

    语言模型基准测试对每个问题仅依据一种固定措辞给出单一结果，尽管同一个请求本身可以用许多等价的方式表达。我们认为，真正应关注的量不应是单一措辞下的正确性，而应是“询问的可及性”，我们将其定义为模型在保持语义不变的多种表述下成功的概率。可及性在各询问上的分布揭示了一种被准确率以及现有最佳、最差或平均情况提示分数所掩盖的结构：模型的能力在多大广度上覆盖各类询问，以及这些能力能以多高的可靠性被激发出来。两个模型可能拥有相同的平均表现，但其中一个在更多询问上不可靠地成功，而另一个在更少询问上成功却更加一致，这将导致截然相反的模型偏好，具体取决于任务允许通过多次重试直至成功，还是……

    arXiv:2610.24957v2 Announce Type: replace  Abstract: Language model benchmarks assign each question a single outcome from one fixed wording, even though the same underlying request can be expressed in many equivalent ways. We argue that the quantity of interest should therefore not be correctness on one wording, but the accessibility of an inquiry, which we define as the probability that a model succeeds across meaning-preserving formulations. The distribution of accessibility across inquiries reveals a structure that accuracy and existing best-, worst-, or average-case prompt scores collapse: how broadly a model's capabilities extend across inquiries and how dependably those capabilities can be elicited. Two models can have the same average performance while one succeeds across more inquiries unreliably and the other succeeds across fewer inquiries but more consistently, leading to opposite preferences depending on whether the task allows multiple retries until one success or when rep
    
[^321]: 在GPU上学习Lean反馈以实现高效的候选证明评估

    Learning Lean Feedback for Efficient Proof-Candidate Evaluation on GPUs

    [https://arxiv.org/abs/2610.21881](https://arxiv.org/abs/2610.21881)

    该论文训练神经评估器在GPU上预测Lean 4的判定结果与编译器反馈，其两阶段评估器达到87.8%的预测准确率，吞吐量比Lean验证基线提升4.2倍，显著加速了形式化定理证明中语言模型训练的奖励评估过程。

    

    arXiv:2610.21881v1 公告类型：新论文。摘要：训练用于形式化定理证明的语言模型需要大量验证器调用。缓慢的检查和超时常常使GPU处于等待状态，并使潜在正确的证明无法获得奖励。我们使用484万个标注程序训练神经评估器，在GPU上预测Lean 4的判定结果和编译器反馈。我们比较了两个有效性分类器与一个反馈模型，后者用预测的目标状态和错误信息为证明尝试进行标注。一个两阶段评估器先用分类器筛选候选证明，再用反馈模型对其正预测进行评分，在一个从公开证明器收集的包含68,932个程序的基准上，预测Lean是否接受候选证明的准确率达到87.8%。该组合评估器在单块H100上每秒处理3.5个候选证明，吞吐量是我们带环境复用的64工作者Lean基线的4.2倍。最后，我们将该评估器与Lean判定相结合，构建了一个混合奖励系统。

    arXiv:2610.21881v1 Announce Type: new  Abstract: Training language models for formal theorem proving requires large numbers of verifier calls. Slow checks and timeouts often leave GPUs waiting and withhold rewards from potentially correct proofs. We train neural evaluators to predict Lean 4 verdicts and compiler feedback on GPUs using 4.84M labelled programs. We compare two validity classifiers with a feedback model that annotates proof attempts with predicted goal states and error messages. A two-stage evaluator that screens candidates with a classifier and scores its positive predictions with the feedback model reaches 87.8% accuracy in predicting whether Lean accepts a candidate proof, evaluated on a 68,932-program benchmark collected from public provers. The combined evaluator processes 3.5 candidates per second on one H100, 4.2x the throughput of our 64-worker Lean baseline with environment reuse. Finally, we combine our evaluator with Lean verdicts to obtain a hybrid reward syste
    
[^322]: 天空图像与晴空指数的单阶段联合扩散用于超短期辐照度预测：帧到辐照度阶段所丢弃的信息

    Single-stage joint diffusion of sky images and clear-sky index for ultra-short-term irradiance forecasting: what the frame-to-irradiance stage discards

    [https://arxiv.org/abs/2610.21795](https://arxiv.org/abs/2610.21795)

    该论文提出一种在单一扩散过程中联合去噪未来天空图像与晴空指数的单阶段辐照度预测模型，省去了传统两阶段设计中的独立回归器且无需实测辐照度输入，在仅有相机的站点上实现了超越十二个基线配置的超短期辐照度预测性能。

    

    天空图像辐照度预测目前以两阶段设计为主：由视频预测模型预测未来的天空图像帧，再由一个单独训练的回归器将这些帧映射为辐照度。我们提出一种单阶段替代方案，在同一个扩散过程中对未来的天空图像序列和晴空指数序列进行联合去噪，其中辐照度头读取的是未来天空的去噪预览，而非带噪声的扩散状态。该预测器不需要回归阶段，仅依靠天空图像和确定性协变量运行，输入中不含任何实测辐照度——这正是有相机但没有总辐射表的站点所面临的实际情形。在2023年SIRTA数据上，该模型达到了104.1 W m⁻²的汇总RMSE，以连续排序概率得分（CRPS）衡量的相对智能持续性模型的技巧得分为+0.34，高于全部十二个基线配置，并且在2021-2022年数据上重新训练后仍能保持该技巧水平。在该模型自身生成的……

    arXiv:2610.21795v1 Announce Type: cross  Abstract: Sky-image irradiance forecasting is dominated by a two-stage design: a video-prediction model forecasts future sky frames, and a separately trained regressor maps those frames to irradiance. We propose a single-stage alternative that co-denoises the future sky-image and clear-sky-index sequences in one diffusion process, with an irradiance head that reads a denoised preview of the future sky rather than the noised diffusion state. The forecaster needs no regression stage and runs from sky images and deterministic covariates alone, with no measured irradiance at its input --- the situation at a site with a camera but no pyranometer. On 2023 SIRTA data the model reaches a pooled RMSE of $104.1$~W\,m$^{-2}$ and a skill score of $+0.34$ on the continuous ranked probability score (CRPS) against smart persistence, higher than any of twelve baseline configurations, and retains that skill when retrained on 2021--2022. On the model's own genera
    
[^323]: 相同目标，不同起点：对齐潜在推演以实现一致的偏微分方程仿真

    Same Target, Different Origins: Aligning Latent Rollout for Consistent PDE Emulation

    [https://arxiv.org/abs/2610.21370](https://arxiv.org/abs/2610.21370)

    提出ALR正则化方法，通过对神经PDE求解器的潜在表示施加零阶状态一致性与一阶动力学一致性约束，使不同起点和深度的自回归推演在同一目标时刻收敛到一致的预测，从而抑制误差在多步推演中的传播。

    

    神经偏微分方程（PDE）求解器通常通过自回归推演生成多步预测，即递归地应用学习到的演化算子，并将每一步的预测反馈作为下一步的输入。因此，近似误差会在推演过程中传播，导致在同一目标时刻的预测依赖于其时间起点和推演深度。然而，对于适定的确定性PDE流，同一物理轨迹上不同时刻的状态在精确演化下应到达相同的目标状态。为此，我们提出了对齐潜在推演，这是一种正则化方法，通过神经PDE求解器的内部表示来促进不同推演起点之间的一致性。对潜在差异传播的二阶泰勒分析引出了两个优化目标：零阶潜在状态一致性，即在同一目标时刻对齐表示；以及一阶潜在动力学一致性，即在潜在空间中对齐演化趋势。

    arXiv:2610.21370v1 Announce Type: new  Abstract: Neural PDE solvers commonly generate multi-step predictions through autoregressive rollout, recursively applying a learned evolution operator and feeding each prediction back as input for the next step. Approximation errors can therefore propagate through the rollout, causing predictions at a shared target time to depend on their temporal origins and rollout depths. For a well-posed deterministic PDE flow, however, states at different times along the same physical trajectory should, under exact evolution, reach the same target state. To this end, we propose Align Latent Rollout (ALR), a regularization approach that promotes consistency across rollout origins through the neural PDE solver's internal representations. A second-order Taylor analysis of latent discrepancy propagation motivates two objectives: zeroth-order latent state consistency, which aligns representations at a shared target time, and first-order latent dynamics consistenc
    
[^324]: 重新思考预测视野：在少步MeanFlow中解耦模型查询与状态更新

    Rethinking Prediction Horizons: Decoupling Model Queries from State Updates in Few-Step MeanFlow

    [https://arxiv.org/abs/2610.20071](https://arxiv.org/abs/2610.20071)

    该论文在少步MeanFlow采样中解耦了模型查询区间与状态更新时长，发现预测视野对生成质量的影响并非仅由查询时间决定，还依赖于进入查询的状态分布——中点视野收益随早期引导设置的变化可从0.109显著增大至1.308 FID。

    

    MeanFlow预测区间平均速度，但传统的少步采样将模型查询的区间与状态更新的持续时间绑定在一起。我们在推理阶段将这两个量分离，在固定模型、更新网格和查询次数的同时改变预测视野。我们的核心发现是：视野的响应同时取决于查询位置以及进入该查询的状态。在七个独立训练的CIFAR-10检查点（分类器自由引导CFG尺度为2）上，较长的视野在早期步骤会恶化FID，但在中点处会改善FID。为了探究是否仅查询时间决定了这一响应，我们固定中点查询以及当前/后续引导，仅改变较早的CFG。在五个先前研究过的检查点上的保留因子实验结果中，中点视野的平均收益从0.109 FID增加到1.308 FID，表明其对输入状态分布具有敏感性。一个冻结的……（摘要在此处截断）

    arXiv:2610.20071v1 Announce Type: new  Abstract: MeanFlow predicts interval-average velocities, but conventional few-step sampling ties the interval queried from the model to the duration of the state update. We separate these two quantities at inference, fixing the model, update grid, and number of queries while varying the prediction horizon. Our central finding is that the horizon response depends on both query position and the states entering that query. Across seven independently trained CIFAR-10 checkpoints at classifier-free guidance (CFG) scale 2, a longer horizon worsens FID at early steps but improves it at the midpoint. To probe whether query time alone determines this response, we fix the midpoint query and current/subsequent guidance while changing only earlier CFG. In held-out factorial outcomes on five previously studied checkpoints, the mean midpoint horizon benefit increases from 0.109 to 1.308 FID, indicating sensitivity to the incoming-state distribution. A frozen fo
    
[^325]: 基于近端KL正则化在离策略可验证奖励强化学习（RLVR）中实现逐token重要性采样

    Enabling Token-wise Importance Sampling in Off-Policy RLVR with Proximal KL Regularization

    [https://arxiv.org/abs/2610.18738](https://arxiv.org/abs/2610.18738)

    该论文证明了在覆盖性和局部表达性条件下，完整的未来KL信用分配可使精确近端优化器成为更新的唯一平稳策略并建立收敛性与有限样本保证，据此提出了将近端参考与采样策略分离、用有界未来KL取代PPO截断的实用离策略RLVR方法Proximal KL。

    

    在可验证奖励强化学习（RLVR）中，离策略数据可能来源于异步生成、rollout与训练的不匹配以及响应复用。逐token重要性加权避免了在整个响应上连乘似然比，但通常会使策略梯度产生偏差。我们证明，在覆盖性和局部表达性条件下，完整的未来KL信用分配使得精确的近端优化器成为该更新的唯一平稳策略，即使对于旧策略的混合也是如此，且无需全响应权重或拟合的critic。我们进一步建立了在持续覆盖性和时变行为策略下连续时间表格型总体更新的收敛性，并在附加假设下给出了线性逻辑斯蒂模型的有限样本奖励保证。这些结果启发了一种名为Proximal KL的实用离策略RLVR方法，该方法将近端参考与采样策略分离，并用有界的未来KL替代PPO截断。

    arXiv:2610.18738v2 Announce Type: replace  Abstract: Off-policy data in reinforcement learning with verifiable rewards (RLVR) can arise from asynchronous generation, rollout-training mismatch, and response reuse. Token-wise importance weighting avoids multiplying likelihood ratios across a response but generally biases policy gradients. We prove that, under coverage and local expressiveness conditions, full future KL credit makes the exact proximal optimizer the update's unique stationary policy, even for mixtures of older policies, without full-response weights or a fitted critic. We further establish convergence of continuous-time tabular population updates under persistent coverage and time-varying behavior policies, and a finite-sample reward guarantee for linear logistic models under additional assumptions. These results motivate Proximal KL, a practical off-policy RLVR method that separates the proximal reference from the sampling policy and replaces PPO clipping with bounded fut
    
[^326]: 固定词元对比下最后一层谱编辑的精确验证

    Exact Verification of Final-Layer Spectral Edits for Fixed Token Contrasts

    [https://arxiv.org/abs/2610.18098](https://arxiv.org/abs/2610.18098)

    该论文的核心贡献是推导出精确的算术公式，用于验证语言模型最后一层谱编辑中哪些奇异成分必须共同删除才能改变固定词元对比，并提出逐成分恢复的验证方法以证明删除的最小性，同时给出对分数误差的精确容差和最小删除规模的认证下界。

    

    识别语言模型中哪些奇异成分必须共同移除才能逆转语法动词偏好，需要检查所有更小的子集以验证包含最小性。我们推导了在最后一层块加性投影中任意有限删除对固定词元对比所产生的精确变化，并得到了一个全宽度的直接求值器和一个低维投影求值器，二者在精确算术下结果一致。在无加性偏移的RMS归一化条件下，每次恢复一个成分即可同时证明最小性并计算对分数误差的精确容差；对成分贡献进行排序还可进一步给出最小删除规模的认证下界。我们在Qwen2.5-1.5B和7B上验证了该恢复规则，并在Qwen和Pythia模型上枚举了前64个成分中最多删除三个成分的所有组合情况。在Qwen 7B上，加入三元组合使受影响的长前缀数量从19增加到27，而所有1,184个最小删除组合……（摘要在此处被截断）

    arXiv:2610.18098v2 Announce Type: replace  Abstract: Identifying which singular components of a language model must be removed together to reverse a grammatical verb preference requires checking all smaller subsets for inclusion minimality. We derive the exact change in a fixed token contrast for any finite deletion in a final-block additive projection, yielding both a full-width direct evaluator and a lower-dimensional projected evaluator that agree in exact arithmetic. Under RMS normalization with no additive offset, restoring one component at a time suffices both to certify minimality and to compute the exact tolerance to score errors; sorting component contributions further yields a certified lower bound on minimum deletion size. We verify the restoration rule on Qwen2.5-1.5B and 7B and enumerate all deletions of up to three of the leading 64 components on Qwen and Pythia. On Qwen 7B, adding triples increases the number of affected long prefixes from 19 to 27, while all 1,184 minim
    
[^327]: 重心引导：将基础图像编辑器转变为连续情感控制器

    Barycentric Guidance: Turning Foundation Image Editors into Continuous Affective Controllers

    [https://arxiv.org/abs/2610.16892](https://arxiv.org/abs/2610.16892)

    提出无需训练的“重心引导”框架，通过将任意目标效价-唤醒度点映射为基于单纯形的引导权重，把预训练基础图像编辑器转变为可精确连续控制情绪的情感控制器，且无需微调、额外数据或模型修改。

    

    情绪是在一个连续体上表达的，天然地可以用效价-唤醒度空间来描述。现有的基于VA的图像编辑器通常依赖训练且局限于特定领域，这限制了它们只能覆盖训练时见过的VA区域，并使其在不同数据集和领域之间表现脆弱。与此同时，尽管最先进的基础图像编辑器能够产生高质量的编辑结果，但它们并非连续的情感控制器：文本编码器中的非线性情感表示使得提示词插值难以准确校准，因此精确且连续的VA控制仍然不可靠。为填补这一空白，我们提出了重心引导，这是一个无需训练的框架，能够将预训练的基础图像编辑器转变为对VA具有连续控制能力的情感控制器，无需微调、额外数据或模型修改。我们的方法将任意目标VA点映射为基于单纯形的引导权重，从三个方面实现VA可控性：（i）精确瞄准

    arXiv:2610.16892v2 Announce Type: replace-cross  Abstract: Emotions are expressed on a continuum and are naturally described in the valence-arousal (VA) space. Existing VA-based image editors are typically training-based and domain-specific, limiting them to VA regions seen during training and making them brittle across datasets and domains. Meanwhile, despite producing high-quality edits, state-of-the-art foundation image editors are not continuous affective controllers: non-linear emotion representations in text encoders makes prompt interpolation poorly calibrated, so accurate and continuous VA control remains unreliable. To fill this gap, we introduce Barycentric Guidance, a training-free framework that turns pretrained foundation image editors into continuous affective controllers over VA, requiring no finetuning, extra data, or model changes. Our method maps any target VA point to simplex-based guidance weights, enabling VA controllability in three aspects: (i) accurate targeting
    
[^328]: 从部分测量中可扩展辨识基于物理与神经的动力学

    Scalable Identification of Physics-Based and Neural Dynamics from Partial Measurements

    [https://arxiv.org/abs/2610.16559](https://arxiv.org/abs/2610.16559)

    提出了一种结合预测误差法与移动时域估计的可扩展动力学辨识方法，通过重构优化问题避免全参数敏感度矩阵并利用时间结构，实现最高726倍的超梯度计算加速，并在赛车仿真和真实数据中验证了轮胎力物理参数恢复与灰箱模型预测精度的提升。

    

    我们提出了一种从部分测量中辨识非线性动力学的可扩展方法，支持基于物理的模型、神经网络模型以及灰箱模型。我们采用预测误差法（PEM），并结合移动时域估计（MHE）方案执行状态估计，从而能够直接处理一般的非线性动力学。这形成了一个双层优化问题，其随模型参数增加而扩展性较差。为了提高计算效率，我们推导了一种重构形式，避免了显式的全参数敏感度矩阵，并利用了底层优化问题的时间结构。数值比较表明，超梯度评估中最高可实现726倍的加速。赛车仿真展示了轮胎力辨识中精确的预测以及物理参数的恢复。真实世界数据表明，灰箱模型通过神经残差提升了预测精度，同时……

    arXiv:2610.16559v2 Announce Type: replace-cross  Abstract: We present a scalable method for identifying nonlinear dynamics from partial measurements, supporting physics-based, neural-network, and gray-box models. We use the Prediction Error Method (PEM) coupled with state estimation performed by a Moving Horizon Estimation (MHE) scheme, which can account directly for general nonlinear dynamics. This results in a bi-level optimization problem that scales poorly with increasing model parameters. To improve computational efficiency, we derive a reformulation that avoids explicit parameter-wide sensitivity matrices and exploits the temporal structure of the underlying optimization problem. Numerical comparisons show up to a $726\times$ speedup in hypergradient evaluation. Racing-vehicle simulations demonstrate accurate prediction and physical-parameter recovery in tire-force identification. Real-world data show that the gray-box model improves prediction accuracy with a neural residual whi
    
[^329]: 去噪块而非词元：基于分支词元实现的高效压缩连续扩散

    Denoising Blocks, Not Tokens: Efficient Compressed Continuous Diffusion with Branching Token Realization

    [https://arxiv.org/abs/2610.09311](https://arxiv.org/abs/2610.09311)

    提出分支潜在扩散，通过将1024个词元压缩为64个块潜在表示（16倍压缩），并由并行运行的局部自回归分支进行词元解码，大幅提升扩散语言模型的生成效率。

    

    扩散语言模型通过迭代并行细化来生成文本，有望比自回归（AR）解码获得更高的吞吐量。然而，大多数扩散语言模型仍然为每个词元维护一个生成状态，因此每个去噪步骤处理的状态序列长度与输出序列相同，这限制了并行生成带来的吞吐量提升。连续扩散语言模型提供了一个额外的自由度：单个连续状态可以表示多个词元，从而使扩散过程能够在更短的潜在序列上运行。我们提出了分支潜在扩散，它利用了这种灵活性，将1024个词元的序列压缩为仅64个块潜在表示，实现了16倍的压缩。BLD将潜在压缩与分支词元实现相结合，其中每个潜在表示由一个局部自回归分支解码，且所有分支并行运行。由于强压缩使联合潜在生成变得困难，BLD

    arXiv:2610.09311v1 Announce Type: new  Abstract: Diffusion language models (DLMs) generate text through iterative parallel refinement, offering the potential for higher throughput than autoregressive (AR) decoding. However, most DLMs still maintain one generative state per token, so every denoising step processes a state sequence as long as the output sequence, limiting the throughput gains from parallel generation. Continuous DLMs provide an additional degree of freedom: a single continuous state can represent multiple tokens, allowing diffusion to operate on a much shorter latent sequence. We introduce \emph{Branching Latent Diffusion (BLD)}, which exploits this flexibility by compressing a 1024-token sequence into only 64 block latents, a $16\times$ reduction. BLD combines latent compression with \emph{branching token realization}, where each latent is decoded by a local AR branch and all branches run in parallel. Because strong compression makes joint latent generation difficult, B
    
[^330]: pass@k 无法衡量什么：评估后训练后的多样性与能力保持

    What pass@k Cannot Measure: Evaluating Diversity and Capability Retention after Post-Training

    [https://arxiv.org/abs/2610.07405](https://arxiv.org/abs/2610.07405)

    论文指出 pass@k 只反映解题概率而忽略输出分布的多样性，并通过实验证明 GRPO 与 RFT 两种后训练方法虽在 pass@k 上表现相似，却使多样性指标朝相反方向变化，说明仅用 pass@k 评估后训练效果是不充分的。

    

    pass@k，即模型在 k 次采样尝试内解决问题的比例，是该领域判断基于可验证奖励的强化学习（RL）后训练是否改进了模型的默认评估协议。在总体层面上，pass@k 仅取决于某个问题获得正确样本的概率，而没有考虑该概率在输出之间的分布方式。我们证明这一差距并非只是理论上的。使用组相对策略优化（GRPO）以及拒绝采样微调（RFT，即在模型自身最短的通过验证器验证的 rollout 上进行训练）在小学数学上训练 Qwen2.5-1.5B-Instruct，会使三种互补的多样性度量（token 级熵、答案级熵、每个提示的唯一答案数）朝相反方向移动，且每种方法各三个随机种子之间结果零重叠。即使仅限于通过验证器的正确补全，这一差距依然存在（在控制长度后，GRPO 产生的正确解答中的词汇多样性要低 15%）……

    arXiv:2610.07405v1 Announce Type: new  Abstract: pass@$k$, the fraction of problems a model solves within $k$ sampled attempts, is the field's default protocol for deciding whether reinforcement-learning (RL) post-training on verifiable rewards improved a model. At the population level, pass@$k$ depends only on a problem's probability of a correct sample, with no term for how it is distributed across outputs. We show this gap is not academic. Training Qwen2.5-1.5B-Instruct on grade-school math with Group Relative Policy Optimization (GRPO) and with rejection-sampling fine-tuning (RFT, training on the model's own shortest verifier-passed rollout) moves three complementary diversity measures (token-level entropy, answer-level entropy, unique answers per prompt) in opposite directions, with zero overlap across three seeds per arm. The gap survives restricting to verifier-correct completions only (lexical diversity among correct solutions is 15% lower for GRPO, after controlling for length
    
[^331]: 一阶引导：将权重自适应转化为激活引导

    First-Order Steering: Translating Weight Adaptation into Activation Steering

    [https://arxiv.org/abs/2610.04283](https://arxiv.org/abs/2610.04283)

    该论文提出“一阶引导”方法，将激活引导表述为权重更新矩阵的一阶近似，把模型合并中的权重自适应转化为可组合的引导向量，从而实现推理时对多种目标行为的同时控制。

    

    激活引导利用残差流中可解释的方向，实现对模型行为的推理时操纵。组合引导向量以同时应用多种目标行为，在包括AI对齐与安全在内的多个领域中十分重要，但对现有激活引导方法而言仍是一个挑战。相比之下，先前关于模型合并的研究表明，由学习到的权重自适应所表示的目标行为能够以较高的精度进行组合。因此，一种将权重自适应转化为激活引导向量的方法，可以扩展先前模型合并领域的工作，生成可组合的引导向量，从而更好地实现推理时对多种行为的同时控制。为此，我们提出了一阶引导，这是一种将激活引导形式化为权重更新矩阵的一阶近似的方法，该矩阵由引导强度向量进行参数化，并据此建立了理论边界……

    arXiv:2610.04283v2 Announce Type: replace-cross  Abstract: Activation steering exploits interpretable directions in the residual stream to enable inference-time manipulation of model behavior. Composing steering vectors to apply multiple target behaviors simultaneously is important in various fields-including AI alignment and safety-but remains a challenge for existing activation steering methods. In contrast, prior work in model merging shows that target behaviors represented by learned weight adaptations can be combined with high accuracy. A method that translates weight adaptations into activation steering vectors could therefore extend prior work in model merging to generate composable steering vectors that better enable simultaneous inference-time behavioral control. For this, we introduce First-Order Steering, a formulation of activation steering as a first-order approximation of weight update matrices parameterized by a vector of steering strengths, and establish theoretical bou
    
[^332]: 在扩散与流匹配后验采样中正确设置引导权重

    Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling

    [https://arxiv.org/abs/2610.03503](https://arxiv.org/abs/2610.03503)

    提出一种基于最小二乘目标的简单离线策略，能够自动且有原则地调节扩散与流匹配后验采样中的引导权重，摆脱以往依赖启发式调参的做法。

    

    免训练后验采样方法，也称为即插即用方法，利用预训练的无条件扩散或流匹配模型来求解逆问题。大多数现有方法依赖引导权重，在每个时间步上平衡来自无条件分数或速度网络的先验信息与测量一致性，然而这些权重的调节方式往往未被讨论，主要依赖启发式方法。我们提出了一种简单且有原则的离线策略，用于自动调节这些引导权重。我们的关键观察是：在每个时间步上，扩散模型的条件去噪分数匹配目标，或流匹配模型的条件流匹配目标，都是一个最小二乘目标。因此，当条件预测被表示为无条件网络输出与测量引导项的加权和时，对这些权重的优化可以归结为一个最小二乘问题。

    arXiv:2610.03503v1 Announce Type: new  Abstract: Training-free posterior sampling methods, also known as Plug-and-Play methods, leverage pretrained unconditional diffusion or flow-matching models to solve inverse problems. Most existing approaches rely on guidance weights to balance, at each time step, prior information from the unconditional score or velocity network with measurement consistency, yet the tuning of these weights is often not discussed and is largely left to heuristics. We introduce a simple and principled offline strategy for automatically tuning these guidance weights. Our key observation is that, at each time step, the conditional denoising score-matching objective for diffusion models, or the conditional flow-matching objective for flow-matching models, is a least-squares objective. Therefore, when the conditional prediction is expressed as a weighted sum of the unconditional network output and a measurement-guidance term, optimizing over these weights reduces to a 
    
[^333]: SCAD：面向长时程智能体的结构化信用分配与蒸馏

    SCAD: Structured Credit Assignment and Distillation for Long-Horizon Agents

    [https://arxiv.org/abs/2610.03372](https://arxiv.org/abs/2610.03372)

    SCAD通过将长时程智能体的交互分解为规划与有界子任务执行，并将基于结果的信用分配与教师引导蒸馏相结合，在文本和多模态任务上显著优于最强训练基线。

    

    训练长时程智能体解决复杂任务需要对长交互序列进行有效监督。然而，稀疏的终端奖励掩盖了中间步骤的贡献，而同策略蒸馏随着学生自身生成历史的增长可能会丢失有价值的教师指导。为解决这一问题，我们提出了SCAD，该方法将交互组织为规划与有界的子任务执行，在局部上下文中对执行进行蒸馏，并通过跨采样轨迹的子任务前缀树来细化规划信用，其中规划获得完整的终端信用，执行获得正向终端信用与教师指导。在所有评估基准上，SCAD相比最强训练基线，在文本任务上将宏平均准确率提升了4.48个百分点，在多模态任务上提升了4.19个百分点。SCAD有效地将基于结果的信用分配与教师引导的蒸馏相结合，从而提升长时程智能体的规划与执行能力。

    arXiv:2610.03372v1 Announce Type: new  Abstract: Training long-horizon agents to solve complex tasks requires effective supervision over extended interaction sequences. However, sparse terminal rewards obscure intermediate contributions, while on-policy distillation can lose informative teacher guidance as student-generated histories grow. To address this problem, we introduce SCAD, which organizes interactions into planning and bounded subtask execution, distills execution in local contexts, and refines planning credit through cross-rollout subtask prefix trees, with planning receiving full terminal credit and execution receiving positive terminal credit and teacher guidance. Across all evaluated benchmarks, SCAD improves macro-average accuracy over the strongest training baseline by 4.48 percentage points for text tasks and 4.19 points for multimodal tasks. SCAD effectively combines outcome-based credit assignment with teacher-guided distillation to improve planning and execution in 
    
[^334]: 面向自动驾驶的基于视觉-语言模型的局部化保形安全监测

    Localized Conformal Safety Monitoring with Vision-Language Models for Autonomous Driving

    [https://arxiv.org/abs/2610.02765](https://arxiv.org/abs/2610.02765)

    本文提出SLLCP，一种叠加在冻结视觉-语言模型之上的局部化保形预测事后校准层，将VLM不可靠的安全预测转化为概率校准的安全预测集合，从而为自动驾驶中的碰撞风险监测提供可靠保障。

    

    监测规划出的驾驶轨迹需要准确估计与周围交通参与者发生碰撞的可能性，而这些参与者的运动本身会受到自车运动的影响。现有的经典方法往往受限于其预测模型的质量。视觉-语言模型（VLM）在推理高层动作的后果方面已展现出潜力，但其近似的预测结果并不适用于自动驾驶等安全关键应用。保形预测（Conformal Prediction, CP）作为一种数据驱动的框架，已逐渐成为量化黑盒模型预测不确定性的有效手段。我们提出了Split Label-Localized Conformal Prediction（SLLCP），这是一个叠加在冻结VLM之上的事后校准层，能够将其不可靠的预测转化为概率上经过校准的安全预测集合。我们考虑到安全估计的能力可能依赖于所观察到的驾驶场景，并引入了一种局部化流程，对（相关样本进行加权——原文摘要在此处被截断）……

    arXiv:2610.02765v1 Announce Type: cross  Abstract: Monitoring planned driving trajectories requires accurately estimating the collision likelihood with actors whose motion is itself impacted by the ego motion. Existing classical approaches are often limited by the quality of their forecasting model. Vision-language models (VLMs) have shown promise in reasoning about the consequences of high-level actions, yet their approximate predictions are unsuitable for safety-critical applications such as autonomous driving. Conformal prediction (CP) has emerged as a data-driven framework for quantifying the uncertainty of black-box model predictions. We propose Split Label-Localized Conformal Prediction (SLLCP), a post-hoc calibration layer over frozen VLMs that transforms their unreliable predictions into probabilistically calibrated safety prediction sets. We consider how the ability to estimate safety can depend on the observed driving scene and introduce a localized procedure that upweights r
    
[^335]: FedMIX-P：混合局部与全局预条件子用于联邦视觉与语言模型训练

    FedMIX-P: Mixing Local and Global Preconditioners for Federated Vision and Language Model Training

    [https://arxiv.org/abs/2610.01515](https://arxiv.org/abs/2610.01515)

    提出联邦训练方法 FedMIX-P，在每个本地步骤中混合共享与本地预条件子，在保留本地自适应能力的同时将算子失配均方值降低 λ² 倍，并在随机梯度和部分参与下为平滑非凸目标建立了 O(R^{-1/2}) 的驻点收敛界。

    

    自适应预条件子可以加速模型训练，但即使梯度是在同一模型上计算的，异构客户端的几何特性也可能使联邦更新产生偏差。仅在每轮开始时进行同步无法阻止这种失配在本地训练过程中再次出现。我们提出 FedMIX-P，它在每个本地步骤中将共享预条件子与本地预条件子进行混合，在保留本地适应性的同时将算子失配的均方值降低 λ² 倍。对于具有随机梯度和部分参与机制的平滑非凸目标函数，我们在采用合适步长和依赖于视野长度的混合权重的条件下，建立了 O(R^{-1/2}) 的驻点界，且不要求各本地预条件子彼此收敛。一个双客户端反例表明，固定的正混合权重可能保留一个非驻点的不动点。该理论适用于有界线性对称正定预条件子。基于 SOAP、Sophia 等（摘要在此处截断）的实验……

    arXiv:2610.01515v1 Announce Type: cross  Abstract: Adaptive preconditioners accelerate model training, but heterogeneous client geometries can bias federated updates even when gradients are evaluated at the same model. Round-start synchronization alone cannot prevent this mismatch from reappearing during local training. We propose \texttt{FedMIX-P}, which mixes shared and local preconditioners at every local step, retaining local adaptation while reducing mean-squared operator mismatch by a factor of $\lambda^2$. For smooth nonconvex objectives with stochastic gradients and partial participation, we establish an $O(R^{-1/2})$ stationarity bound using suitable stepsizes and a horizon-dependent mixing weight, without requiring local preconditioners to converge to one another. A two-client counterexample shows that fixed positive mixing can preserve a nonstationary fixed point. The theory covers bounded linear symmetric positive-definite preconditioners. Experiments with SOAP, Sophia, and
    
[^336]: 大规模激活的生命周期：随机诞生、权重衰减驱动的增长与竞争性巩固

    The Life Cycle of a Massive Activation: Stochastic Birth, Weight-Decay-Driven Growth, and Competitive Consolidation

    [https://arxiv.org/abs/2610.00423](https://arxiv.org/abs/2610.00423)

    该论文首次完整刻画了大规模激活的生命周期——陷阱通道随机诞生并早期稳定，权重衰减因果性地驱动全局激活规模的更替，最终陷阱通过竞争集中到少数冗余通道上完成巩固。

    

    大规模激活（massive activations）是指幅度远超典型激活值的残差流坐标，它们与Transformer中的注意力陷阱相关联，但其规模在训练过程中如何被调控仍尚不完全清楚。结合训练轨迹分析与受控干预，我们追踪了它们的出现、增长与巩固过程。携带陷阱的通道在不同的随机种子之间各不相同，但在单次训练运行中会较早地稳定下来。随着训练的持续进行，周围的通道逐渐被侵蚀，陷阱集中到少数冗余载体上。在各项消融实验中，梯度衰减遵循的是陷阱词元的集体均方根幅度而非任何单一通道，这使得集体尺度成为理解其效应的核心。我们的核心结论是：权重衰减因果性地控制着全局激活规模的更替。在受控的继续训练中，在峰值附近移除衰减会使这一规模持续上升，而重新引入衰减则……（原文摘要至此截断）

    arXiv:2610.00423v1 Announce Type: cross  Abstract: Massive activations, residual-stream coordinates with magnitudes far larger than typical activations, are associated with attention sinks in transformers, but how their scale is regulated during training remains incompletely understood. Combining training-trajectory analyses and controlled interventions, we trace their emergence, growth, and consolidation. Sink-carrying channels vary across random seeds but stabilize early within each run. Over longer training, surrounding channels erode and the sink concentrates onto a few redundant carriers. Across ablations, gradient attenuation follows the sink token's collective root-mean-square magnitude rather than any single channel, making collective scale central to understanding their effects. Our central result is that weight decay causally controls the turnover of global activation scale. In controlled continuations, removing decay near the peak allows this scale to keep rising, whereas re
    
[^337]: 上下文中的图像值10个维度吗？

    Are In-Context Images Worth 10 Dimensions?

    [https://arxiv.org/abs/2609.37659](https://arxiv.org/abs/2609.37659)

    本文揭示了大视觉语言模型内部存在一个跨所有图像分类任务共享的低维“共享判别几何”空间，上下文图像在早期层被降维压缩为线性可分的表示，从而支撑少样本分类。

    

    在理解大语言模型的上下文学习能力方面，尤其是关于归纳电路的研究，已有大量工作。对于少样本分类任务，归纳电路利用上下文中每个带标签样本的线性表示来对未标记的查询进行分类。然而，很少有工作关注这些线性表示最初是如何构建的。借助视觉模态相较于文本模态更强的表现力，我们揭示了大视觉语言模型（LVLMs）内部的一种共享判别几何，这是一个在所有图像分类任务之间共享的低维空间，上下文中的图像在该空间中被压缩为线性可分的表示，随后用于执行分类。我们观察到，这是模型在早期层中对视觉表示进行降维处理的结果。为了解释这一现象：（1）我们展示了分析……（摘要原文在此处被截断）

    arXiv:2609.37659v1 Announce Type: cross  Abstract: There has been significant work on understanding the In-Context Learning capabilities of Large Language Models, especially on the induction circuit. For a few-shot classification task, the induction circuit leverages linear representations of each labeled example in-context in order to classify an unlabeled query. However, few works focus on how those linear representations are built in the first place. Leveraging the expressivity of the vision modality compared to text, we uncover a Shared Discriminative Geometry (SDG) inside Large Vision Language Models (LVLMs). It is a low-dimensional space, shared across all image classification tasks, in which in-context images are compressed into linearly separable representations later used to perform classification. We observe that this is the result of the model performing a dimensionality reduction of vision representations in early layers. In order to explain this phenomenon: (1) We show ana
    
[^338]: 前缀何时能编译LoRA？针对冻结注意力的精确资源上限测试

    When Can Prefixes Compile LoRA? Exact Resource-Capped Tests for Frozen Attention

    [https://arxiv.org/abs/2609.36766](https://arxiv.org/abs/2609.36766)

    该论文提出了可观测性、可实现性与实现三个精确判据，用于判定在注意力冻结且受范数与资源约束时，固定的连续前缀能否精确编译并替代给定的低秩LoRA适配器。

    

    在注意力头保持冻结的情况下，一个固定的连续前缀能否替代给定的低秩适配器？在本研究中，我们证明答案取决于适配器的目标，并通过三个条件来刻画。第一，可观测性：在单次因果读取下，每个独立的键值前缀只能通过查询、注意力划分和值分子来感知内容，因此，若目标在两个摘要相同的输入上取值不同，则在任何前缀长度下都会产生误差下界；范数约束将该下界扩展到摘要近似相同的情形。第二，可实现性：在共同查询下，任何前缀都恰好可归约为两个聚合变量，且带范数约束的最优解是一个最优值可取得的二阶锥规划问题，在经过固定输出投影后依然成立；该结果将两个范数相等的一秩值更新置于可编译性的两侧。第三，实现：在仿射查询暴露下，$2r$个带符号的槽位可以近似一个秩为$r$的值更新，但其数值以$O(（原文摘要在此处被截断）

    arXiv:2609.36766v1 Announce Type: new  Abstract: Can a fixed continuous prefix replace a given low-rank adapter while the attention head stays frozen? In this research, we show that the answer depends on the adapter's target through three conditions. First, observability: at one causal readout, every independent key--value prefix sees the content only through the query, attention partition, and value numerator, so a target that differs on two inputs with equal summaries incurs an error floor at every prefix length; norm caps extend this floor to nearly equal summaries. Second, realizability: at a common query, any prefix reduces exactly to two aggregate variables, and the norm-capped optimum is an attained second-order-cone program, also after a fixed output projection; it places two equal-norm rank-one value updates on opposite sides of compilability. Third, implementation: under affine query exposure, $2r$ signed slots approximate a rank-$r$ value update, but their values grow as $O(
    
[^339]: TokenCast：预测LLM智能体执行过程中的Token消耗

    TokenCast: Forecasting Token Consumption During LLM Agent Execution

    [https://arxiv.org/abs/2609.35760](https://arxiv.org/abs/2609.35760)

    提出TokenCast方法，通过学习可组合的执行片段成本表示来预测LLM智能体执行任务时的Token消耗，并随执行进展动态刷新预测，无需额外的LLM调用。

    

    当大语言模型（LLM）智能体执行同一任务时，不同运行之间的Token消耗可能相差超过一个数量级。智能体根据工具反馈和中间结果选择下一步操作，而不断增长的上下文会持续膨胀每次后续调用的输入规模。因此，任务的总消耗在执行前难以预测，且预测必须随着运行的展开而不断修正。在本文中，我们提出TokenCast，它为每个执行片段学习一种可组合的成本表示，记录其自身的消耗以及其引入的上下文增长。将相邻片段组合起来可以得到一个累积估计，该估计能够捕捉后续每次调用重新读取早期片段上下文时所产生的额外输入成本。随着执行的展开，新观察到的证据会刷新预测，无需额外的LLM调用，平均累积预测时间为32.8（摘要在此处截断）。

    arXiv:2609.35760v2 Announce Type: replace-cross  Abstract: When a large language model (LLM) agent executes the same task, token consumption can vary by over an order of magnitude across runs. The agent chooses its next steps based on tool feedback and intermediate results, while the growing context steadily inflates the input size of every subsequent call. The total consumption of a task is therefore hard to predict before execution and the prediction must be revised as the run unfolds. In this paper, we propose TokenCast, which learns a composable cost representation for each execution segment, recording its own consumption and the context growth it introduces. Composing adjacent segments yields a cumulative estimate that captures the extra input cost incurred when context from earlier segments is re-read by every later call. As execution unfolds, newly observed evidence refreshes the forecast, requiring no additional LLM calls and incurring a mean cumulative prediction time of 32.8 
    
[^340]: CTP-FL：基于共同轨迹梯度预测的联邦学习

    CTP-FL: Common-Trajectory Gradient Prediction for Federated Learning

    [https://arxiv.org/abs/2609.35130](https://arxiv.org/abs/2609.35130)

    CTP-FL 让所有客户端沿一条由当前全局模型和上次聚合方向共同预测的共享轨迹评估 K 个随机梯度并上传均值，替代各客户端独立本地更新，从而在数据异构下使聚合更新更接近全局目标的真实梯度，实现通信高效的联邦优化。

    

    通信高效的联邦优化通常需要在服务器两次更新之间进行多次梯度评估。现有的本地更新方法将这些计算用于在每个客户端上推进一个独立的模型。然而，在数据异构的情况下，这些模型在不同的位置评估梯度，导致聚合后的更新难以解释为全局目标的梯度。我们研究了相同计算预算的另一种使用方式：沿一条共享的、预测的路径来评估全局目标。我们提出了共同轨迹预测联邦学习（CTP-FL）。在每一轮中，所有客户端基于当前全局模型和上一次聚合方向构造相同的查询点序列，沿该序列评估 $K$ 个随机梯度，并上传其平均值。随后服务器执行一次全局更新。因此，CTP-FL 使用 $K$ 个小批量梯度……（原文摘要在此处截断）

    arXiv:2609.35130v2 Announce Type: replace-cross  Abstract: Communication-efficient federated optimization commonly spends several   gradient evaluations between server updates. Existing local-update   methods use this computation to advance an independent model on each   client. Under heterogeneous data, however, these models evaluate   gradients at different locations, making the aggregated update   difficult to interpret as a gradient of the global objective.   We study an alternative use of the same computation budget:   \emph{evaluate the global objective along a shared, predicted path}.   We propose Common-Trajectory Predictive Federated Learning   (\texttt{CTP-FL}). At each round, all clients construct the same   sequence of query points from the current global model and the   previous aggregated direction, evaluate $K$ stochastic gradients   along this sequence, and upload their average. The server then   performs a single global update. Thus, \texttt{CTP-FL} uses $K$   mini-bat
    
[^341]: CoHuB：一个多人形机器人协作仿真基准

    CoHuB: A Simulation Benchmark for Multi-Humanoid Collaboration

    [https://arxiv.org/abs/2609.34782](https://arxiv.org/abs/2609.34782)

    CoHuB是一个多人形机器人协作仿真基准，提供涵盖物体交接、共同搬运等协作模式的10个任务以及通过多操作员VR遥操作收集的自我视角同步演示，实验表明多人形机器人间的运动协调仍面临重大挑战。

    

    人类环境中的许多物理任务都需要协作，从协助伙伴到共同操纵物体。然而，现有人形机器人基准主要聚焦于单个人形机器人的技能，缺乏对自我中心视觉观察下多人形机器人协作的评估。我们提出了CoHuB（协作多人形机器人基准），这是一个面向多人形机器人协作的仿真基准。CoHuB提供了10个任务，其中8个涉及两个人形机器人，2个涉及三个人形机器人，涵盖多样化的协作模式，例如物体交接和共同搬运大型物体。我们还提供了通过多操作员VR遥操作管线收集的同步演示数据，其中每位操作员从其自我中心视角控制一个人形机器人。使用代表性视觉运动策略进行的实验揭示了协调运动方面的重大挑战。CoHuB为开发和评估多人形机器人协作奠定了基础。

    arXiv:2609.34782v2 Announce Type: replace-cross  Abstract: Many physical tasks in human environments require collaboration, from assisting a partner to jointly manipulating an object. Yet, existing humanoid benchmarks largely focus on single-humanoid skills and lack evaluation of multi-humanoid collaboration under egocentric visual observations. We introduce CoHuB (Collaborative Multi-Humanoid Benchmark), a simulation benchmark for multi-humanoid collaboration. CoHuB provides 10 tasks, eight with two humanoids and two with three humanoids, spanning diverse collaboration patterns, such as object handovers and jointly carrying large objects. We also provide synchronized demonstrations collected through a multi-operator VR teleoperation pipeline, in which each operator controls one humanoid from its egocentric view. Experiments with representative visuomotor policies reveal substantial challenges in coordinating movements. CoHuB provides a foundation for developing and evaluating multi-hu
    
[^342]: 联邦LoRA应该共享什么？基于输入感知子空间对齐的FedSAIL

    What Should Federated LoRA Share? FedSAIL via Input-aware Subspace Alignment

    [https://arxiv.org/abs/2609.32485](https://arxiv.org/abs/2609.32485)

    该论文揭示了联邦LoRA中参数相似性主要源于共同初始化而非真实的共享结构，并提出通过由本地输入二阶矩统计量加权的输入感知动作矩阵来发现客户端间真正稳健对齐的子空间几何，据此构建了FedSAIL方法。

    

    联邦低秩适配（LoRA）需要确定一种能够在异构客户端之间共享的更新结构。先前的研究报告称，各客户端训练得到的LoRA投影矩阵之间具有很强的相似性；然而，这种一致性可能在很大程度上是由共同的初始化所引起的，在独立初始化的条件下会退化为随机的重叠。更关键的是，仅仅依赖参数相似性在本质上忽略了本地输入分布的影响。为了揭示一种更稳健的共享结构，我们引入了一个输入感知的动作矩阵，它利用本地层输入的二阶矩统计量对适配器更新进行加权。实验表明，尽管参数相似性几乎消失，该动作矩阵的主右奇异方向在各客户端之间仍然保持高度对齐。这种共享的几何结构既保留了任务条件下的差异，也自然地随网络深度而变化。基于这些发现，我们提出了FedSAIL（基于输入感知子空间对齐的联邦学习方法）。

    arXiv:2609.32485v2 Announce Type: replace  Abstract: Federated low-rank adaptation (LoRA) requires identifying an update structure that is shared across heterogeneous clients. Prior work reports strong similarity among trained LoRA projection matrices across clients; however, such agreement may be largely induced by common initialization and collapses toward random overlap under independent initialization. More crucially, relying solely on parameter similarity inherently ignores the influence of local input regimes. To uncover a more robust shared structure, we introduce an input-aware action matrix that weights the adapter update by the second-moment statistics of local layer inputs. Empirically, while parameter similarity nearly vanishes, the leading right singular directions of this action matrix remain strongly aligned across clients. This shared geometry preserves task-conditioned differences and naturally varies across network depths. Motivated by these findings, we propose Feder
    
[^343]: PrismQuant：面向分组量化器的最优零空间旋转

    PrismQuant: Optimal Null-Space Rotations for Grouped Quantizers

    [https://arxiv.org/abs/2609.32429](https://arxiv.org/abs/2609.32429)

    PrismQuant提出了一种量化器感知的旋转框架，通过将旋转设计表述为Ky Fan迹最大化并推导出可证明最优的闭式解，将激活主特征空间与非对称分组INT4量化的常数组子空间精确对齐，从而在不扩大组内数值范围的前提下提升低比特量化效果。

    

    更小的激活异常值并不一定意味着更好的低比特量化：关键在于它们与量化器的对齐程度。我们提出了PrismQuant，这是一个量化器感知的旋转框架，将激活的主特征空间与非对称分组INT4的常数组子空间对齐。仿射偏移在该子空间中表示能量，而不会扩大组内的数值范围。我们将旋转设计表述为Ky Fan迹最大化问题，并推导出一个对该对齐目标可证明最优的闭式解。紧凑的Householder变换及其compact-WY表示使得无需梯度的构建以及在可折叠和在线位置的高效应用成为可能。一个预测性的范围定律进一步将未对齐的激活能量和组大小与量化相关的变化联系起来。在Llama、Qwen和Mistral上的实验涵盖了高达70B参数的稠密模型和30B的混合专家模型。

    arXiv:2609.32429v2 Announce Type: replace-cross  Abstract: Smaller activation outliers do not necessarily imply better low-bit quantization: their alignment with the quantizer matters. We introduce PrismQuant, a quantizer-aware rotation framework that aligns the leading activation eigenspace with the constant group subspace of asymmetric grouped INT4. The affine offsets represent the energy in this subspace without widening the range within the group. We formulate rotation design as a Ky Fan trace maximization and derive a closed-form solution that is provably optimal for this alignment objective. Compact Householder transformations and their compact-WY representation enable gradient-free construction and efficient application at both foldable and online sites. A predictive range law further connects unaligned activation energy and group size to quantization-relevant variation. Experiments on Llama, Qwen, and Mistral span dense models up to 70B parameters and a 30B mixture-of-experts m
    
[^344]: 揭露物联网入侵检测中的捷径学习：基于取证式多范式方法的特征依赖性与数据泄露评估

    Unmasking Shortcut Learning in IoT Intrusion Detection: A Forensic, Multi-Paradigm Evaluation of Feature Dependence and Data Leakage

    [https://arxiv.org/abs/2609.28725](https://arxiv.org/abs/2609.28725)

    该论文通过取证式的多范式评估发现，物联网入侵检测模型的近乎完美性能主要源于对静态测试床IP/MAC地址和原始时间戳等数据集捷径（即数据泄露）的利用，而非真正可泛化的攻击行为特征。

    

    基于机器学习的网络入侵检测系统在物联网基准数据集上常常报告近乎完美的性能。然而，这些模型究竟是学到了可泛化的攻击行为，还是利用了数据集中的虚假捷径——例如静态测试床IP/MAC地址以及按时间顺序记录产生的伪影——仍然是一个重要问题。我们评估了CyberFlowIoT-GICAP基准数据集，该数据集包含126个PCAP会话中的3,617,388条流记录，其中良性流为849,395条。我们采用PCAP不相交的划分方式，在四种特征配置下评估了四种学习范式；此外还使用传统的随机流划分方式对LightGBM进行了评估。当仅使用统计流行为特征（Fbehav）时，LightGBM（92.58% ± 8.18%）、随机森林（92.59% ± 8.18%）和深度多层感知机（92.55% ± 8.18%）取得了几乎相同的Macro-F1，这表明性能受限于特征表示而非模型复杂度。在使用原始时间戳的特征配置下（Ftsta

    arXiv:2609.28725v1 Announce Type: cross  Abstract: Machine learning-based Network Intrusion Detection Systems often report near-perfect performance on IoT benchmarks. However, whether these models learn generalizable attack behavior or exploit spurious dataset shortcuts- such as static testbed IP/MAC addresses and chronological recording artifacts-remains an important question. We evaluate the CyberFlowIoT-GICAP benchmark, containing 3,617,388 flow records across 126 PCAP sessions with 849,395 benign flows. Four learning paradigms are evaluated across four feature configurations using PCAP-disjoint splits; LightGBM is additionally evaluated using conventional random-flow splitting. When only statistical flow behavior is used (Fbehav), LightGBM (92.58% +/- 8.18%), Random Forest (92.59% +/- 8.18%), and Deep MLP (92.55% +/- 8.18%) achieve nearly identical Macro-F1, indicating that performance is constrained by feature representation rather than model complexity. With raw timestamps (Ftsta
    
[^345]: 思维泄露：混合推理模型中NoThink后训练的因果审计

    Thinking Leakage: A Causal Audit of NoThink Post-Training in Hybrid Reasoning Models

    [https://arxiv.org/abs/2609.28682](https://arxiv.org/abs/2609.28682)

    该论文首次在因果中介框架下系统审计了混合推理模型NoThink后训练中的“思维泄露”现象，通过双向激活干预证明后训练准确率收益中有42%-79%实际来源于基础模型Think模式中已存在的思维能力。

    

    在NoThink模式下对混合推理模型进行后训练，作为一种在保持推理速度的同时提升性能的方法，正受到越来越多的关注。然而，这些性能提升可能源于基础模型在Think模式下已经具备的思维能力。我们在因果中介框架中对这种“思维泄露”现象进行建模，并沿一个从基础模型导出的简单激活方向使用双向干预来审计其贡献。在竞赛数学基准上对三个模型和三种后训练方法的实验中，我们发现泄露是真实存在的、具有因果性且相当可观：行为与表征分析显示模型向Think模式偏移；沿该方向对基础模型进行激活导向能够复现大部分后训练带来的准确率提升；而对已训练检查点进行反向导向则会消除其获得的相当一部分收益。在九个具有正向NoThink收益的对齐检查点中，泄露比例介于42%到79%之间。

    arXiv:2609.28682v1 Announce Type: new  Abstract: Post-training hybrid reasoning models in NoThink mode has attracted growing interest as a way to improve performance while keeping inference fast. However, these gains may draw on thinking behavior already accessible through the base model's Think mode. We formulate this thinking leakage in a causal mediation framework and audit its contribution using bidirectional interventions along a simple base-derived activation direction. Across three models and three post-training methods on competition math benchmarks, we find that leakage is real, causal, and substantial: behavioral and representational analyses reveal shifts toward Think, steering the base model along this direction reproduces most of the post-training accuracy gain, and counter-steering a checkpoint removes a substantial share of what it gains. Across nine aligned checkpoints with positive NoThink gains, the resulting leakage ratio ranges from 42% to 79%. These interventions s
    
[^346]: 别读日志：执行轨迹会污染视频生成智能体中的验证器

    Don't Read the Log: Execution Traces Contaminate Verifiers in Video-Generation Agents

    [https://arxiv.org/abs/2609.28564](https://arxiv.org/abs/2609.28564)

    该论文揭示了智能体视频生成系统中的一个关键缺陷：向多模态评审器展示智能体的执行轨迹等辅助文本会严重污染其对纯视觉质量的判断——报告成功的轨迹可使评审器接受78–90%的失败视频，即使明确要求“仅使用视频帧”也无法消除这种偏差。

    

    智能体视频生成系统在生成器与验证器之间构建了一个闭环：一个大语言模型规划镜头、调用文生视频模型，再由多模态评审器判断结果是否满足用户请求。为了诊断漫长工作流中的失败环节，近期的框架有意向评审器展示超出视频本身的信息——包括智能体的执行轨迹、它的计划、以及它合成的旁白解说。我们提出一个问题：在保持视频帧不变的前提下，这些辅助文本是否会改变评审器对纯视觉要求的判定。在一个包含109个生成的双事件片段、并经人工标注的基准数据集上（其中所请求的事件要么明显完成，要么明显缺失），一条报告工具调用成功的轨迹使得三个开源权重的Qwen-VL评审器（7B、8B、32B）接受了78–90%的失败片段（而无文本时仅为7–19%）；相反，一条与之矛盾的轨迹会使它们拒绝多达100%的正确片段；而“仅使用视频帧”的指令并不能消除这一效应（原文摘要在此处被截断）。

    arXiv:2609.28564v1 Announce Type: cross  Abstract: Agentic video-generation systems close a loop between a generator and a verifier: an LLM plans shots, calls a text-to-video model, and a multimodal judge decides whether the result satisfies the request. To diagnose where a long workflow fails, recent harnesses deliberately show the judge more than the video-the agent's execution trace, its plan, the narration it synthesized. We ask whether this auxiliary text moves the judge's verdict on purely \emph{visual} requirements, holding the frames fixed. On a benchmark of 109 generated two-event clips with manual labels, in which the requested event is either visibly completed or visibly missing, a trace that reports a successful tool call makes three open-weight Qwen-VL judges (7B, 8B, 32B) accept $78$--$90\%$ of the failures, up from $7$--$19\%$ without text, and a contradicting trace makes them reject up to $100\%$ of correct clips; an instruction to ``use only the frames'' does not remov
    
[^347]: 强化学习始于强化学习之前：论在策略蒸馏对更好强化学习的作用

    RL Starts before RL: On Policy Distillation for Better Reinforcement Learning

    [https://arxiv.org/abs/2609.28145](https://arxiv.org/abs/2609.28145)

    研究发现在策略蒸馏（OPD）作为RL的准备阶段能带来超越初始准确率提升的收益——即使OPD对准确率几乎没有即时改善，经其初始化的模型在RL后仍能达到更高的最终性能，原因可能在于与教师分布的对齐偏向高质量推理路径，同时保留了RL可通过结果反馈继续优化的备选路径。

    

    强化学习（RL）能够提升推理能力，但其性能取决于训练开始时所基于的策略。我们研究了在策略蒸馏（OPD）作为RL的准备阶段，并探究其收益是否超出了蒸馏模型初始准确率的提升。在共享的RL设置下，使用OPD初始化的学生模型相比直接进行RL训练、或先监督微调再进行RL训练的学生模型，能够达到更高的最终性能。即使OPD在准确率上几乎没有带来即时提升，这种优势也可能出现。RL前的Pass@k并不能完全解释这一收益：相似甚至更高的Pass@k值并不一定能在RL后带来更好的性能。行为分析指出，与教师分布的对齐超越top-1一致性可能是合理的解释。这种对齐可能偏好更高质量的推理路径，同时保留RL可以借助结果反馈进一步优化的备选路径。我们进一步研究……

    arXiv:2609.28145v1 Announce Type: new  Abstract: Reinforcement learning (RL) improves reasoning, but its performance depends on the policy from which training begins. We study on-policy distillation (OPD) as a preparation stage for RL and ask whether its benefits extend beyond improvements in the distilled model's initial accuracy. Under shared RL settings, students initialized with OPD reach higher final performance than those trained with direct RL or supervised fine-tuning followed by RL. This advantage can emerge even when OPD produces little immediate improvement in accuracy. Pre-RL Pass@k does not fully explain the benefit: similar or even higher values do not necessarily lead to better performance after RL. Behavioral analyses point to alignment with the teacher's distribution beyond top-1 agreement as a possible explanation. Such alignment may favor higher-quality reasoning paths while retaining alternatives that RL can further refine using outcome feedback. We further examine 
    
[^348]: CS-WCP：针对LLM裁判流量漂移与不确定组比例的鲁棒保形集

    CS-WCP: Robust Conformal Sets for LLM-Judge Traffic Shifts with Uncertain Group Proportions

    [https://arxiv.org/abs/2609.27955](https://arxiv.org/abs/2609.27955)

    提出CS-WCP方法，通过为源域和目标域组比例构造同时置信区间并对所有兼容比例向量取加权保形集的并集，在LLM裁判部署流量漂移且组比例只能从无标签样本估计的情况下实现鲁棒的分布无关覆盖保证。

    

    当部署流量改变了任务或策略组的流行比例时，由LLM裁判构建的预测集可能出现覆盖不足。加权保形预测在密度比已知的情况下于协变量偏移下是精确的，但组比例通常必须从有限的无标签样本中估计。我们提出了置信集加权保形预测（CS-WCP），该方法为源域和目标域的组质量构造同时精确的置信区间，并返回所有兼容比例向量上加权保形集的并集。对于固定或独立学习的有限划分，CS-WCP可获得至少 1-α-δ_w-τ_A-κ 的覆盖率，其中 τ_A 度量单元内的协变量失配，κ 度量条件偏移。一个线性端点规则可在 O(G|Y|) 时间内计算鲁棒并集。在336个构建的共享支撑流量漂移实验中，CS-WCP达到0.973的平均覆盖率，仅13个点失败，相比之下为0.954和44个失败点。

    arXiv:2609.27955v1 Announce Type: new  Abstract: Prediction sets built from an LLM judge can undercover when deployment traffic changes the prevalence of task or policy groups. Weighted conformal prediction is exact under covariate shift when the density ratio is known, but group proportions must usually be estimated from finite unlabeled samples. We introduce confidence-set weighted conformal prediction (CS-WCP), which constructs simultaneous exact intervals for source and target group masses and returns the union of weighted conformal sets over every compatible ratio vector. For a fixed or independently learned finite partition, CS-WCP attains coverage at least 1-alpha-delta_w-tau_A-kappa, where tau_A measures within-cell covariate mismatch and kappa measures conditional shift. A linear endpoint rule computes the robust union in O(G|Y|) time. Across 336 constructed shared-support traffic shifts, CS-WCP reaches 0.973 mean coverage with 13 point failures, compared with 0.954 and 44 fai
    
[^349]: 基于深度强化学习的人机陪伴机器人自适应交互策略研究

    Towards Adaptive Interaction Strategies for Human Companion Robot via Deep Reinforcement Learning

    [https://arxiv.org/abs/2609.25031](https://arxiv.org/abs/2609.25031)

    提出基于深度强化学习的人机陪伴策略，通过定义交互空间作为状态空间并结合MPPI控制，使移动机器人能够根据环境和情况动态调整跟踪位置，突破了传统固定位置跟踪的局限。

    

    在人机交互（HRI）领域，实现真实世界环境中灵活的人类陪伴具有巨大的应用潜力，但也带来了重大挑战。传统方法通常将机器人限制在相对于人类的固定位置，例如从后方、前方或并排跟踪，这限制了机器人在动态工作空间中的适应性。本研究提出了一种新颖的人类陪伴策略，利用深度强化学习（DRL）使移动机器人能够根据不同情况动态调整其跟踪位置。研究定义了一个交互空间来捕捉人与机器人之间的关系，同时考虑环境因素，该交互空间作为DRL中状态空间的基础，帮助机器人适应环境变化。通过整合模型预测路径积分（MPPI）控制，开发了一个人机陪伴控制器。

    arXiv:2609.25031v1 Announce Type: cross  Abstract: In the field of Human-Robot Interaction (HRI), achieving flexibility in human-accompanying within real-world environments holds great potential for various applications but also poses significant challenges. Traditional methods typically restrict robots to fixed positions relative to humans, such as tracking from behind, in front, or side-by-side, which limits robot adaptability in dynamic workspaces. This study introduces a novel human-companioning strategy that uses Reinforcement Learning (DRL) to enable mobile robots to dynamically adjust their tracking positions according to varying conditions. An interaction space is defined to capture the relationship between the human and the robot while considering the environment, which serves as the basis for state spaces in DRL to assist the robot in adapting to environmental changes. A human-robot companion controller is developed by integrating Model Predictive Path Integral (MPPI) control
    
[^350]: Mind2Dialogue：通过模拟用户心理状态来训练具有人类感知能力的语言模型

    Mind2Dialogue: Training Human-Aware Language Models by Simulating User Mental States

    [https://arxiv.org/abs/2609.15972](https://arxiv.org/abs/2609.15972)

    提出Mind2Dialogue框架，通过心理学引导的模拟器模拟用户心理状态并将其转化为特权监督信号，以训练能够理解用户潜在信念和目标的人类感知型语言模型。

    

    随着语言模型能力的不断增强，在学习、推理和决策制定方面的长期协作需要模型对其服务对象有更深入的理解。然而，训练这类具有人类感知能力的语言模型面临着根本性的监督缺口，因为当前用于大语言模型助手训练的数据集几乎不包含明确基于用户未言明的信念和目标的、信息充分的回应。由于用户的潜在状态无法被直接观察，扩展此类监督天然受到限制。因此，我们提出了Mind2Dialogue框架，通过模拟用户的心理状态并将其转化为特权监督信号用于人类感知训练，从而缓解这一缺口。具体而言，我们首先提出了一个心理学引导的模拟器，它在保留个人特征的同时，通过交互更新心理状态，以生成连贯的对话。其核心思想是强制维护一个共享的、不断演化的心理状态来驱动用户行为。

    arXiv:2609.15972v1 Announce Type: new  Abstract: As language models become more capable, long-term collaboration in learning, reasoning, and decision-making calls for a deeper understanding of the people they serve. Yet training such human-aware language models faces a fundamental supervision gap because current datasets for LLM assistant training contain few if any well-informed responses explicitly grounded in users' unspoken beliefs and goals. Scaling such supervision is inherently constrained, as users' underlying states are not directly observable. We thus propose the Mind2Dialogue framework to mitigate this gap by simulating users' mental states and turning them into privileged supervision for human-aware training. Specifically, we first propose a psychology-guided simulator that preserves personal characteristics while updating mental states through interaction to generate coherent conversations. The key idea is to enforce a shared evolving mental state that drives user behavior
    
[^351]: 基于光谱的多模态深度学习用于小分子结构鉴定：通过混合条件训练增强鲁棒性

    Multimodal deep learning from spectra for small-molecule structure identification: enhancing robustness with mixed-condition training

    [https://arxiv.org/abs/2609.14360](https://arxiv.org/abs/2609.14360)

    该论文提出将光谱学与化学领域知识融入混合条件训练和专家混合融合的候选结构重排序方法，并通过包含模态定制扰动与化学信息光谱替换的可复现评估协议，显著提升了多模态光谱深度学习模型在缺失、退化和不匹配光谱条件下进行小分子结构鉴定的鲁棒性。

    

    在实际分子表征中，小分子结构鉴定受益于互补的光谱证据，但缺失、退化或不匹配的光谱给多模态模型带来了挑战。本文中，我们将光谱学和化学领域的知识融入混合条件训练中，用于候选结构重排序，并采用可复现的评估协议和专家混合模型融合。该评估协议包含针对每种光谱模态定制的扰动以及基于化学信息的光谱替换，以覆盖光谱可用性、质量和一致性方面的变化。研究使用来自多模态光谱数据集（MSSD）的模拟光谱，针对质谱（MS）、红外（IR）光谱以及1H和13C核磁共振（NMR），在30个预定义条件下共评估了79,462个测试样本，每个样本最多包含128个困难候选结构。一项受控的2×2……

    arXiv:2609.14360v1 Announce Type: new  Abstract: In practical molecular characterization, small-molecule structure identification benefits from complementary spectroscopic evidence, but missing, degraded, or mismatched spectra challenge multimodal models. Herein, we incorporate domain knowledge from spectroscopy and chemistry into mixed-condition training for candidate structure reranking, using a reproducible evaluation protocol and mixture-of-experts (MoE) fusion. The protocol incorporates perturbations tailored to each spectroscopic modality and chemically informed spectrum replacements to cover variations in spectral availability, quality, and consistency. A total of 79,462 test samples were evaluated across 30 predefined conditions using simulated spectra from the Multimodal Spectroscopic Dataset (MSSD) for mass spectrometry (MS), infrared (IR) spectroscopy, and 1H and 13C nuclear magnetic resonance (NMR), with up to 128 hard candidate structures per sample. A controlled two-by-tw
    
[^352]: 基于权重冗余的无需前向传播的大语言模型深度剪枝

    Forward-Free LLM Depth Pruning via Weight Redundancy

    [https://arxiv.org/abs/2609.09883](https://arxiv.org/abs/2609.09883)

    提出了一种无需前向传播的深度剪枝方法WRP，通过直接从模型权重中估计层间冗余（比较注意力输出与MLP下投影权重的相似性）来选择剪枝块，无需校准数据即可达到接近基于激活方法的性能。

    

    深度剪枝通过移除完整的Transformer块来降低大语言模型（LLM）的推理成本。基于激活的方法需要通过对校准数据进行前向传播来收集隐藏状态，而现有的无需前向传播的方法则对每个Transformer块单独评分，并不度量块之间的相似性。我们提出了权重冗余剪枝（WRP），这是一种无需前向传播的深度剪枝方法，它从模型检查点的权重中估计层间冗余，从而在无需校准数据或模型前向传播的情况下选择要剪枝的块。WRP比较各层之间的注意力输出和MLP下投影权重，并将它们的成对相似性与相对投影尺度信息相结合。由此得到的全对相似度矩阵用于指导层分组和块选择。在多种剪枝设置、模型家族和下游任务上，WRP始终优于现有的无需前向传播的幅度剪枝方法，并接近基于激活的方法的性能。

    arXiv:2609.09883v1 Announce Type: cross  Abstract: Depth pruning reduces large language model (LLM) inference cost by removing complete Transformer blocks. Activation-based methods collect hidden states through forward passes on calibration data, while existing forward-free methods score each Transformer block separately without measuring similarity between blocks. We propose Weight-Redundancy Pruning (WRP), a forward-free depth-pruning method that estimates inter-layer redundancy from checkpoint weights to select blocks without calibration data or model forward passes. WRP compares attention output and MLP down-projection weights across layers and combines their pairwise similarities with relative projection-scale information. The resulting all-pairs similarity matrix guides layer grouping and block selection. Across multiple pruning settings, model families, and downstream tasks, WRP consistently outperforms existing forward-free magnitude pruning and approaches the performance of ac
    
[^353]: 可扩展的Kronecker-Fisher近似：面向十亿参数语言模型压缩的高效Hessian分析

    Scalable Kronecker-Fisher Approximation: Efficient Hessian Analysis for Billion-Parameter Language Models Compression

    [https://arxiv.org/abs/2609.02451](https://arxiv.org/abs/2609.02451)

    本文提出一种可扩展的Kronecker-Fisher近似方法，无需存储完整Fisher矩阵即可对十亿参数语言模型进行高效Hessian分析，发现值投影层是最脆弱的组件，为混合精度分配等压缩与优化策略提供了实用的理论工具。

    

    在本文中，我们提出了一种可扩展的基于Kronecker的近似方法，该方法无需存储整个Fisher矩阵即可捕捉跨层交互，使得对十亿参数规模的神经网络进行实用的Hessian分析成为可能，而此类网络的完整计算是不可行的。我们的方法揭示了一致的脆弱性模式：在多个模型家族中，值投影层表现出最高的敏感性和最强的跨层相关性，而其他组件则表现出架构特定的行为。通过在量化、稀疏化、层间破坏以及破坏后微调方面的大量实验，我们证明了我们的近似与性能下降和性能恢复均具有很强的相关性。我们的框架为识别大模型中的脆弱组件提供了一个实用的、有理论依据的工具，为有引导的压缩与优化策略（如混合精度分配）开辟了新的途径。

    arXiv:2609.02451v1 Announce Type: cross  Abstract: In this paper, we propose a scalable Kronecker-based approximation that captures cross-layer interactions without storing the entire Fisher matrix, enabling practical Hessian analysis for billion-parameter networks where full computation is infeasible. Our approach reveals consistent vulnerability patterns: value projection layers exhibit the highest sensitivity and strongest cross-layer correlations across multiple model families, while other components exhibit architecture-specific behaviors. Through extensive experiments on quantization, sparsification, inter-layer corruption, and post-corruption fine-tuning, we demonstrate that our approximation strongly correlates with both performance degradation and recovery. Our framework provides a practical, theoretically grounded tool for identifying fragile components in large models, opening new avenues for guided compression and optimization strategies, such as mixed-precision allocation,
    
[^354]: 用于网络压缩的可复用神经基底的数学理论

    A Mathematical Theory of Reusable Neural Bases for Network Compression

    [https://arxiv.org/abs/2609.01550](https://arxiv.org/abs/2609.01550)

    该论文提出线性可复用神经基底架构（LRNBA），通过将网络块表示为共享神经基底的线性组合，在保持稳定训练的同时大幅压缩参数并降低内存成本，使模型在相同参数预算下能够构建更宽更深的网络。

    

    随着大型AI模型在各类应用中日益普及，内存成本已成为训练和推理中的关键瓶颈。为缓解这一问题，我们提出了线性可复用神经基底架构（LRNBA），这是一种旨在提高参数效率并降低内存成本的新型框架。受循环神经网络（RNN）设计的启发，我们方法的核心思想是将每个网络块表示为共享神经基底集合的线性组合，从而在保持稳定训练的同时实现高度的网络压缩率。所提出的架构允许在相同的参数预算下构建显著更宽和更深的网络。大量实验表明，我们的模型与经典架构相比实现了相当甚至更快的收敛速度和更低的损失，同时保持了稳定的训练动态。

    arXiv:2609.01550v1 Announce Type: cross  Abstract: As large AI models become increasingly prevalent across a wide range of applications, memory cost has become a critical bottleneck in both training and inference. To mitigate this issue, we introduce the Linear Reusable Neural Bases Architecture (LRNBA), a novel framework aimed at improving parameter efficiency and reducing memory cost. Inspired by recurrent neural network (RNN) designs, the core idea of our approach is to represent each network block as a linear combination of a shared set of neural bases, thereby enjoying highly network compression rate while maintaining stable training. The proposed architecture allows for the construction of significantly wider and deeper networks under the same parameter budget. Extensive experiments demonstrate that our model achieves comparable or even faster convergence and lower loss than classical architectures, while maintaining stable training dynamics.
    
[^355]: 解缠技能表征用于预测性人类建模

    Disentangled Skill Representations for Predictive Human Modeling

    [https://arxiv.org/abs/2608.23776](https://arxiv.org/abs/2608.23776)

    本文提出了SAIL方法，通过解缠的可解释技能表征和反事实子技能交换，实现对人类技能的鲁棒建模和跨情境行为预测。

    

    理解人类技能对于与人类协作、指导或辅助的AI系统非常重要。与依赖单一观测的典型潜在变量估计问题不同，技能是一种持久、组合且基于行为的构造，必须从随时间变化的模式中推断出来。我们引入了具有可解释潜在变量的技能抽象方法（SAIL），这是一种将人类技能建模为从自然行为中推断出的可解释、多维构造的方法。我们的方法产生了一种对瞬时表现波动具有鲁棒性的技能嵌入，并学习人类子技能的可迁移表征。此外，SAIL支持技能感知的行为预测，能泛化到各种领域内情境。我们用每个个体的持久技能嵌入来表示他们，该嵌入控制专家和新手基元之间的混合，并通过反事实子技能交换进行训练以实现解缠。

    arXiv:2608.23776v1 Announce Type: cross  Abstract: Understanding human skill is important for AI systems that collaborate with, coach, or assist people. Unlike typical latent variable estimation problems which rely on single observations, skill is a persistent, compositional, and behaviorally grounded construct that must be inferred from patterns over time. We introduce Skill Abstraction with Interpretable Latents (SAIL), a method for modeling human skill as an interpretable, multi-dimensional construct inferred from naturalistic behavior. Our approach produces a skill embedding that is robust to transient performance fluctuations and learns a transferable representation of human subskills. Furthermore, SAIL supports skill-informed behavior prediction that generalizes across a variety of in-domain contexts. We represent each individual with a persistent skill embedding that controls a blend between expert and novice bases and is trained using counterfactual subskill swaps for disentang
    
[^356]: FlowScout：执行引导的工具集成智能体工作流生成

    FlowScout: Execution-Guided Generation of Tool-Integrated Agentic Workflows

    [https://arxiv.org/abs/2608.10039](https://arxiv.org/abs/2608.10039)

    FlowScout提出了一种执行引导的框架，通过将智能体工作流表示为包含LLM节点、工具调用节点和依赖边的有向图，从历史任务解决记录中自动生成真正集成实际工具调用的工作流，克服了现有方法中工具执行被LLM模拟所导致的可用性和稳定性问题。

    

    智能体工作流已成为构建可靠的基于大语言模型（LLM）自动化系统的重要抽象，它将LLM、工具和控制逻辑组织成显式的执行结构。然而，构建高质量的智能体工作流在很大程度上仍然依赖人工，并且需要大量的领域专业知识。最近的研究探索了从历史任务解决记录中自动生成智能体工作流，但它们主要产生以LLM为中心的工作流，其中真实的工具执行被LLM节点抽象和模拟，限制了所生成工作流的可用性和稳定性。为了解决这些局限，我们提出了FlowScout，这是一个执行引导的框架，用于从历史任务解决记录中生成工具集成的智能体工作流。具体而言，FlowScout将智能体工作流表示为由LLM节点、工具调用节点和依赖边组成的有向图。它首先挖掘一个常见的……（摘要在此处被截断）

    arXiv:2608.10039v2 Announce Type: replace  Abstract: Agentic workflows have become an important abstraction for building reliable LLM-based automation systems by organizing large language models (LLMs), tools, and control logic into explicit execution structures. However, constructing high-quality agentic workflows remains largely manual and requires substantial domain expertise. Recent studies have explored automatic agentic workflow generation from historical task-solving records, but they mainly produce LLM-centric workflows, where real tool executions are abstracted and simulated by LLM nodes, limiting the usability and stability of generated workflows. To address these limitations, we propose FlowScout, an execution-guided framework for generating tool-integrated agentic workflows from historical task-solving records. Specifically, FlowScout represents an agentic workflow as a directed graph composed of LLM nodes, tool-calling nodes, and dependency edges. It first mines a common t
    
[^357]: 面向离线强化学习的具有行为优势修正的扩散策略

    Diffusion Policy with Behavioral Advantage Correction for Offline Reinforcement Learning

    [https://arxiv.org/abs/2608.02332](https://arxiv.org/abs/2608.02332)

    该论文提出将行为优势修正的策略评估（BAC-PE）与扩散模型相结合的离线强化学习方法，利用行为策略的Q函数修正学习策略的Q值估计，并通过扩散模型的分布匹配进行策略正则化，从而有效缓解分布偏移引起的悲观保守性和过估计偏差。

    

    在离线强化学习（RL）中，行为数据与学习到的策略之间的分布偏移可能导致错误的Q值估计，从而误导策略优化的方向。为了解决这一问题，我们提出了一种行为优势修正的策略评估（BAC-PE）方法，该方法利用行为策略的Q函数来修正学习到的策略的Q函数，从而缓解悲观保守性和过估计偏差。此外，我们对BAC-PE的收敛性进行了理论分析，并推导出了学习到的Q函数与真实Q函数之间差异的上界。为了缓解分布偏移，本工作采用扩散模型来同时表示行为策略和学习的策略，通过分布匹配实现精确的策略正则化。此外，Q值引导被纳入……（原文截断）

    arXiv:2608.02332v2 Announce Type: replace-cross  Abstract: In offline reinforcement learning (RL), the distribution shift between behavioral data and the learned policy can lead to erroneous \emph{Q}-value estimation, thereby misguiding the direction of policy optimization. To address this issue, we develop a behavioral advantage corrected policy evaluation (BAC-PE) approach, which utilizes the \emph{Q}-function of the behavior policy to correct the learned policy's \emph{Q}-function, thus mitigating pessimistic conservatism and overestimation bias. Furthermore, the convergence of BAC-PE is analyzed theoretically, and an upper bound on the difference between the learned \emph{Q}-function and the true \emph{Q}-function is derived. To alleviate distribution shift, this work employs diffusion models to represent both the behavior policy and the learned policy, performing distribution matching for accurate policy regularization. Additionally, \emph{Q}-value guidance is incorporated into th
    
[^358]: 基于强化学习的渐进式智能体技能生成

    Progressive Agent Skill Generation via Reinforcement Learning

    [https://arxiv.org/abs/2608.01678](https://arxiv.org/abs/2608.01678)

    提出Skill-α，一种基于强化学习的渐进式智能体技能生成方法，通过以智能体在下游任务中的表现为奖励信号，学习统一策略从异构来源自动生成高质量技能。

    

    近期的大语言模型智能体通常使用外部技能作为模块化的程序单元，用于条件化推理并提升复杂任务的求解能力。因此，从文档或经验中自动生成高质量技能已成为一个重要问题。现有的技能生成方法主要依赖启发式规则或流水线式的整合方式，这些方法必须针对不同的证据来源进行专门设计。相比之下，基于学习的方法为跨异构来源的技能生成建模提供了更统一的方式。然而，基于学习的技能生成仍然具有挑战性，因为技能缺乏基于相关性或正确性的天然监督信号，其价值在很大程度上只能通过是否能改善智能体在下游任务中的行为来确定。为应对这一挑战，我们提出了Skill-α，一种通过强化学习来学习统一策略以进行渐进式技能生成的方法。

    arXiv:2608.01678v2 Announce Type: replace-cross  Abstract: Recent large language model agents often use external skills as modular procedural units that condition inference and improve complex task solving. Thus, automatically generating high-quality skills from documents or experience has become an important problem. Existing skill generation methods largely rely on heuristics or pipeline-style consolidation, which must be specially designed for different evidence sources. In contrast, learning-based approaches offer a more unified way to model skill generation across heterogeneous sources. However, learning-based skill generation remains challenging because skills lack a natural supervision signal based on relevance or correctness; their value can largely be determined only by whether they improve the behavior of the agent on downstream tasks. To address this challenge, we proposeSkill-$\alpha$, a reinforcement learning method that learns a unified policy for progressive skill genera
    
[^359]: Change2Task：从仓库变更到可执行的编码智能体任务与环境

    Change2Task: From Repository Changes to Executable Coding Agent Tasks and Environments

    [https://arxiv.org/abs/2607.28591](https://arxiv.org/abs/2607.28591)

    Change2Task 提出了一个基于仓库历史的系统，能够将已合并的拉取请求自动转换为健康现代代码版本上经过验证的可执行编码智能体任务与环境，为编码智能体的训练、基准测试和持续评估提供可扩展的数据供给。

    

    扩展编码智能体需要持续供给可执行的数据，用于训练、基准测试和持续评估。每个任务必须将真实的软件状态与任务规范、开发工具和可靠的验证相结合。为了扩大这一供给，我们提出了 Change2Task，这是一个基于仓库历史的系统，它将已合并的拉取请求（PR）转换为同一仓库健康现代版本上经过验证的任务。它将历史证据与演进的代码进行对齐，通过补丁反转、代码映射或智能体重建三种方式重建任务状态，并验证从健康基础状态到任务状态再到恢复状态的完整生命周期。通过从维护良好的环境中推导出多个基于开发者证据的任务，Change2Task 为编码智能体的训练和评估提供了可执行数据，同时减少了重复的环境搭建、存储和任务构建成本。我们评估了五个编码智能体……（原文截断）

    arXiv:2607.28591v2 Announce Type: replace-cross  Abstract: Scaling coding agents requires a continuing supply of executable data for training, benchmarking, and continuous evaluation. Each task must couple a realistic software state with a specification, development tools, and reliable verification. To expand this supply, we present Change2Task, a system grounded in repository history that converts merged pull requests (PRs) into verified tasks on healthy modern revisions of the same repository. It aligns historical evidence with evolved code, reconstructs task states through Patch Reversal, Code Mapping, or Agent Reconstruction, and validates the lifecycle from a healthy base to a task state and a restored state. By deriving multiple tasks grounded in developer evidence from maintained environments, Change2Task provides executable data for coding agent training and evaluation while reducing repeated environment setup, storage, and task construction effort. We evaluate five coding agen
    
[^360]: 基于特权自蒸馏的对比强化策略优化

    Contrastive Reinforced Policy Optimization via Privileged Self-Distillation

    [https://arxiv.org/abs/2607.28026](https://arxiv.org/abs/2607.28026)

    该论文提出CRPO方法，从对比学习视角重构智能体自蒸馏训练，利用预测熵区分反思性探索与暴露偏差并进行分组对比，从而缓解自教师特权信息带来的暴露偏差，提升大语言模型在多轮推理与深度搜索任务上的表现。

    

    近年来，大语言模型（LLM）后训练的最新进展日益依赖于可验证奖励的强化学习（RLVR）或同策略自蒸馏（OPSD）。虽然OPSD能够提供稠密的、logit级别的监督信号，但由于自教师拥有特权信息，其固有地存在暴露偏差（exposure bias）问题。在多轮智能体设置中，这会导致推理路径趋同以及优化方向不清晰。为应对这些挑战，我们提出了对比强化策略优化（CRPO），从对比学习的视角重新构建了智能体OPSD。通过利用预测熵来区分正位置（反思性探索）与负位置（暴露偏差），CRPO进行分组对比，以保留可靠且细粒度的优化信号。在13个具有挑战性的推理和深度搜索基准上的广泛评估表明，CRPO…

    arXiv:2607.28026v2 Announce Type: replace  Abstract: Recent advances in post-training Large Language Models (LLMs) increasingly rely on Reinforcement Learning with Verifiable Rewards (RLVR) or On-Policy Self-Distillation (OPSD). While OPSD provides dense, logit-level supervision, it inherently suffers from exposure bias due to the privileged information of the self-teacher. In multi-turn agentic settings, this leads to reasoning route convergence and the loss of clear optimization directions. To tackle these challenges, we introduce Contrastive Reinforced Policy Optimization (CRPO), which reformulates agentic OPSD from a contrastive learning perspective. By leveraging predictive entropy to distinguish between positive positions (reflective exploration) and negative positions (exposure bias), CRPO conducts group-wise contrast to preserve reliable, fine-grained optimization signals. Extensive evaluations across 13 challenging reasoning and deep-search benchmarks demonstrate that CRPO con
    
[^361]: VESTIGE：一种用于基因组Transformer损伤感知微调的知识引导掩码策略，并在古DNA重建上得到验证

    VESTIGE: A Knowledge-Guided Masking Strategy for Corruption-Aware Fine-Tuning of Genomic Transformers, Validated on Ancient DNA Reconstruction

    [https://arxiv.org/abs/2607.27712](https://arxiv.org/abs/2607.27712)

    提出VESTIGE，一种无参数的知识引导掩码策略，将掩码分布与实测的逐位置损伤特征对齐，在古DNA重建任务中显著优于标准的均匀掩码微调方法。

    

    标准的掩码语言模型微调在每个token位置上采用统一的掩码概率，假设重建难度与位置无关。当降解过程已被表征且集中在可预测的位置时，这一假设便不再成立：在损伤峰值位点，模型的表现甚至可能不如频率匹配的随机预测器。我们提出了VESTIGE，这是一种无参数、即插即用的标准MLM数据整理器替代方案，它使掩码分布与经验测量的逐位置损伤特征保持一致。我们将其应用于古DNA（aDNA）重建任务，其中胞嘧啶脱氨作用会产生位置依赖性的C-to-T / G-to-A梯度，该梯度由mapDamage2进行逐位置量化。通过重新缩放使平均C/G掩码率等于15%——与标准MLM相同——从而将空间重分布隔离为唯一变量，模型、数据、随机种子和超参数在两次DNABERT-2运行中均保持固定。

    arXiv:2607.27712v2 Announce Type: replace  Abstract: Standard masked-language-model fine-tuning applies a uniform masking probability across every token position, assuming reconstruction difficulty is position-agnostic. When the degradation process is characterised and concentrated at predictable positions, this assumption fails: at peak damage sites the model can underperform a frequency-matched random predictor. We introduce VESTIGE, a parameter-free, drop-in replacement for the standard MLM collator that aligns the masking distribution with an empirically measured per-position corruption profile. We apply it to ancient DNA (aDNA) reconstruction, where cytosine deamination produces a position-dependent C-to-T / G-to-A gradient quantified per-position by mapDamage2. Rescaling so the mean C/G masking rate equals 15% - identical to standard MLM - isolates spatial redistribution as the sole variable, with model, data, seed, and hyperparameters held fixed across both DNABERT-2 runs on a m
    
[^362]: MindForge：通过无源代码程序合成教会小型语言模型全生命周期软件工程

    MindForge: Teaching Small Language Models Whole-Life-Cycle Software Engineering via Source-Free Program Synthesis

    [https://arxiv.org/abs/2607.27146](https://arxiv.org/abs/2607.27146)

    MindForge提出一个自动化流水线，将开源命令行程序转换为仅暴露编译可执行文件的无源代码训练环境，覆盖软件工程全生命周期，并利用GLM-5.2教师智能体生成的程序合成轨迹来微调小型语言模型。

    

    编程智能体在修改现有代码库的软件工程任务（包括修复bug和实现功能）方面已取得重大进展。然而，从零开始构建一个完整的程序仍然是一个重大挑战。其中一个障碍是缺乏针对这种从零开始场景、覆盖整个软件工程生命周期的可扩展训练环境，因为现有的环境构建框架仅关注软件开发中的单一阶段。为了填补这一空白，我们提出了MindForge——一个自动化流水线，它将开源命令行程序转换为无源代码环境，这些环境仅暴露编译后的参考可执行文件及其文档。利用MindForge，我们从与ProgramBench中不相交的代码仓库构建了训练环境，并策划了一套高质量的数据配方，其中包含使用GLM-5.2作为教师智能体生成的程序合成轨迹。通过对Qwen3进行微调（摘要在此处截断）

    arXiv:2607.27146v2 Announce Type: replace-cross  Abstract: Coding agents have made substantial progress on software engineering tasks that modify existing codebases, including bug fixing and feature implementation. However, constructing a complete program from scratch remains a major challenge. One obstacle is the lack of scalable training environments for this from-scratch setting, spanning the whole software engineering life cycle, as existing environment-construction frameworks focus only on a single phase in software development. To address this gap, we introduce MindForge, an automated pipeline that converts open-source command-line programs into source-free environments that expose only a compiled reference executable and its documentation. Using MindForge, we construct training environments from repositories disjoint from those in ProgramBench, and curate a high-quality data recipe consisting of program synthesis trajectories using GLM-5.2 as the teacher agent. Fine-tuning Qwen3
    
[^363]: 临床脑电图基础模型基准测试的阴性对照方案：数据集身份识别与外部队列压力测试

    A Negative-Control Protocol for Clinical EEG Foundation-Model Benchmarks: Dataset Identity and External-Cohort Stress Testing

    [https://arxiv.org/abs/2607.24519](https://arxiv.org/abs/2607.24519)

    该论文提出了一种阴性对照协议，证明脑电图基础模型的性能提升可能源于数据集身份识别而非实际泛化能力，并通过外部队列压力测试验证了这一现象。

    

    摘要：脑电图基础模型的性能提升可能依赖于队列、导联配置或探针设计。我们在四个基准数据集以及韩国CAUEEG数据集上，对五个模型在五个任务中进行了评估，并在存在标识符的情况下使用受试者不重叠验证。CAUEEG是记录级别的，并带有标注的无重叠保留敏感性。在匹配的CAUEEG正常/轻度认知障碍/痴呆分类任务（1,187条记录）中，经典特征达到0.734的宏AUROC（增强敏感性：0.736），而BIOT-bipolar16为0.677，CBraMod为0.669，REVE为0.568。标注的无重叠保留子集保持了经典方法优于REVE的顺序（0.717对比0.565）。所有五个编码器在折内PCA-50之前和之后均以1.000解码数据集身份；标签置换后降至随机水平，而平衡子样本仍保持1.000。这确立了数据集成员身份，而非因果位点、地理或人群效应。一个匹配的完全随机初始化的编码器...

    arXiv:2607.24519v3 Announce Type: replace-cross  Abstract: EEG foundation-model gains may depend on cohort, montage, or probe design. We evaluated five models on five tasks across four benchmark datasets plus Korean CAUEEG, using subject-disjoint validation where identifiers exist. CAUEEG is recording-level with an annotated no-overlap held-out sensitivity. On matched CAUEEG normal/mild cognitive impairment/dementia classification (1,187 recordings), classical features reached 0.734 macro-AUROC (enhanced sensitivity: 0.736), versus BIOT-bipolar16 0.677, CBraMod 0.669, and REVE 0.568. The annotated no-overlap held-out subset preserved the classical-over-REVE ordering (0.717 versus 0.565). All five encoders decoded dataset identity at 1.000 before and after in-fold PCA-50; label permutations collapsed to chance and balanced subsamples remained at 1.000. This establishes dataset membership, not a causal site, geography, or population effect. A matched fully randomly initialized encoder wa
    
[^364]: 上下文为王：上下文内规范如何塑造概念的几何结构

    Context Is King: How In-Context Specification Shapes the Geometry of Concepts

    [https://arxiv.org/abs/2607.24425](https://arxiv.org/abs/2607.24425)

    该研究发现大型语言模型在读取完规则和查询后，其概念表征的几何结构会遵循上下文内规范而非预训练先验，声明式规则甚至能按指令改变几何的关系拓扑（如循环或树形层次结构）。

    

    大型语言模型将结构化概念放置在几何上忠实的流形中：星期几位于一个圆上，月份位于另一个圆上，这通常被解读为网络存储并查询的固定世界模型。先前的研究表明，上下文可以影响实体标记的几何结构，同时强大的预训练先验仍然占据主导地位。我们展示了上下文在何处接管控制：在最后一个提示标记处，当模型读取完规则和查询之后，几何结构遵循上下文内规范并压倒预训练先验。一条声明式规则不仅改变实体的排序，还会改变几何结构的关系拓扑：相同的标记可以按指令形成循环结构或具有树深度和分支关系的层次结构。这种变化无法用简单的重新标记来解释，即使对于随机分配给结构节点的任意名词也依然成立。在相互冲突的规范下，两个受测模型家族（Gemma、Qwen）中能力较强的模型表现出0.6-0.[...]的表征相似性。

    arXiv:2607.24425v2 Announce Type: replace  Abstract: Large language models place structured concepts on geometrically faithful manifolds: weekdays lie on a circle, months on another, often read as a fixed world-model the network stores and looks up. Prior work shows that context can affect entity-token geometry while a strong pretrained prior remains prominent. We show where context takes over: at the final prompt token, after the model has read the rule and query, geometry follows the in-context specification and dominates the prior. A declarative rule changes not just the ordering of entities but the geometry's relational topology: the same tokens form a cycle or a hierarchy with tree depth and branch relationships on command. This change cannot be explained by simple relabeling and holds even for arbitrary nouns randomly assigned to the structure's nodes. Under conflicting specifications, capable models in both tested families (Gemma, Qwen) show representational similarity of 0.6-0.
    
[^365]: 一种人类增强型智能体工作流用于观察性因果推断

    A Human-Augmenting Agentic Workflow for Observational Causal Inference

    [https://arxiv.org/abs/2607.22443](https://arxiv.org/abs/2607.22443)

    oci-agent 是一个人类在环的开源智能体工作流，通过自动化协变量平衡检验、倾向得分修剪和敏感性分析等繁琐环节，让研究者能够专注于观察性因果推断中的问题构建与假设审视。

    

    数据分析智能体正日益成为应用与科学研究中的常用工具。然而，对于观察性因果推断（OCI）这类高度专业化的任务，人类监督对于确保结果的有效性仍然至关重要。我们介绍了 oci-agent，这是一个实现了人类在环智能体工作流的开源 Python 包，用于观察性因果推断。oci-agent 旨在自动化应用因果推断中至关重要但繁琐的环节，例如协变量平衡性检验、倾向得分修剪和敏感性分析，从而让人类能够专注于更细致的任务，例如构建研究问题、审视假设以及评估诊断结果与分析结论。我们于2026年6月首次开源了 oci-agent，最初支持对单一二元处理的平均处理效应进行双重稳健学习。此后，我们增加了对异质性处理效应估计等功能的支持……

    arXiv:2607.22443v2 Announce Type: cross  Abstract: Data analysis agents are becoming increasingly common tools for applied and scientific research. Yet, for highly specialized tasks such as Observational Causal Inference (OCI), human oversight remains essential to ensuring the validity of results. We introduce oci-agent, an open-source Python package that implements a human-in-the-loop agentic workflow for observational causal inference. oci-agent is designed to automate vital but laborious aspects of applied causal inference, such as covariate balance checking, propensity score trimming, and sensitivity analysis, so that humans can focus on more nuanced tasks, such as framing questions, scrutinizing assumptions, and evaluating diagnostics and results.   We initially open-sourced oci-agent in June 2026 with support for doubly robust learning of the average treatment effect of a single binary treatment. Since then, we have added support for heterogeneous treatment effect estimation and 
    
[^366]: 区间与模糊物理增强神经网络（iPANN 与 fPANN）用于本构建模中的不确定性量化与传播

    Interval and fuzzy physics-augmented neural networks (iPANN and fPANN) for uncertainty quantification and propagation in constitutive modeling

    [https://arxiv.org/abs/2607.20339](https://arxiv.org/abs/2607.20339)

    本文提出区间与模糊物理增强神经网络，通过学习包络含噪观测的下界-均值-上界自由能分支并将其嵌入模糊集 α-截集嵌套响应族，同时保持客观性、多凸性等力学约束，实现了超弹性本构建模中的不确定性量化与传播。

    

    不确定性条件下的本构建模仍然是实现可靠力学仿真的核心挑战，尤其是当可用的应力-变形数据稀疏、含噪或异质时。我们提出了区间物理增强神经网络（iPANN）与模糊物理增强神经网络（fPANN），用于感知不确定性的超弹性本构建模。iPANN 学习稀疏的自由能密度下界、均值和上界分支，其通过自动微分得到的应力最终能够包络含噪的应力观测数据。与这种确定性的区间描述不同，fPANN 通过隶属度水平（α-截集）插值将学习到的 iPANN 分支嵌入到模糊集表示中，从而产生一个嵌套的容许响应族。iPANN 与 fPANN 通过保持客观性、一致性并促进多凸性来编码力学机理约束，同时利用平滑 L0 正则化促进可解释的能量表示。（摘要在此处截断）

    arXiv:2607.20339v3 Announce Type: replace  Abstract: Constitutive modeling under uncertainty remains a central challenge for reliable mechanics simulations, particularly when the available stress-deformation data are sparse, noisy, or heterogeneous. We propose interval and fuzzy physics-augmented neural networks (iPANNs and fPANNs) for uncertainty-aware hyperelastic constitutive modeling. iPANNs learn sparse lower, mean, and upper free energy density branches whose stresses, obtained by automatic differentiation, ultimately enclose noisy stress observations. In contrast to this deterministic interval description, fPANNs embed the learned iPANN branches into a fuzzy-set representation through membership-level (alpha-cut) interpolation, yielding a nested family of admissible responses. iPANNs and fPANNs encode mechanistic constraints by preserving objectivity, consistency and promoting polyconvexity and, smoothed L0 regularization promoting interpretable energy representations. The bound
    
[^367]: 相同的损失，相同的噪声，相反的调度：噪声结构与优化器归一化共同决定学习率冷却是否有效

    Same Loss, Same Noise, Opposite Schedules: Noise Structure and Optimizer Normalization Jointly Determine Whether Learning-Rate Cooldown Helps

    [https://arxiv.org/abs/2607.12360](https://arxiv.org/abs/2607.12360)

    论文证明在损失与梯度噪声固定时，学习率冷却是否有效由优化器类型决定——SGD 的步长随接近极小值自动缩小因而恒定学习率即可最优，而 signSGD 和归一化 SGD 步长固定、存在与 $\eta^2$ 成正比的损失下限，必须依靠学习率衰减才能消除。

    

    WSD（预热-稳定-衰减）学习率调度中的冷却阶段在某些设置下能降低最终训练损失，而在另一些设置下则毫无作用。我们研究了该问题的一个受控版本：在损失和梯度噪声保持固定的情况下，仅凭优化器本身能否决定冷却是否有帮助？答案是肯定的，原因很简单。SGD 的步长与梯度成正比，因此当迭代点接近极小值点时，步长会自行缩小；而符号步长或归一化步长具有固定长度，因此只有学习率调度才能使其缩小。我们在梯度噪声于最优点处消失（乘性噪声）的二次函数上将这一结论精确化。在该情形下，恒定学习率的 SGD 以几何速度收敛，且对于单个坐标而言，恒定学习率就是最优调度。在相同的损失和噪声下，signSGD 和归一化 SGD 在每个恒定学习率 $\eta$ 下都存在与 $\eta^2$ 成正比的损失下限，因此学习率必须衰减。我们求解了标量 signSGD 的稳态……

    arXiv:2607.12360v2 Announce Type: replace  Abstract: The cooldown phase of a warmup-stable-decay (WSD) learning-rate schedule lowers the final training loss in some settings and does nothing in others. We study a controlled version of the question: with the loss and the gradient noise held fixed, can the optimizer alone decide whether cooldown helps? It can, for a simple reason. An SGD step is proportional to the gradient, so it shrinks on its own as the iterate approaches a minimizer; a sign or normalized step has a fixed length, so only the schedule can shrink it. We make this precise on quadratics whose gradient noise vanishes at the optimum (multiplicative noise). There, SGD at a constant learning rate converges geometrically, and for a single coordinate the constant rate is the optimal schedule. Under the same loss and noise, signSGD and normalized SGD have a loss floor proportional to $\eta^2$ at every constant rate $\eta$, so the rate must decay. We solve the scalar signSGD stat
    
[^368]: 追踪、排序、破解：认知工作记忆扩展语言智能体的多跳推理能力

    Track, Rank, Crack: Epistemic Working Memory Scales Multi-Hop Reasoning in Language Agents

    [https://arxiv.org/abs/2607.12267](https://arxiv.org/abs/2607.12267)

    SLEUTH通过结构化的认知工作记忆（已确认事实、按证据排序的假设、驱动行动的开放问题）将语言智能体的调查状态显式化，解决了推理链增长导致的上下文稀释问题，在五个多跳推理基准上显著超越现有基线。

    

    交替进行推理与工具使用的语言智能体，随着推理链长度的增加性能会急剧下降，即使每个单独步骤都很简单。我们将这一问题归因于上下文稀释：智能体的调查状态（已确认的信息、怀疑的内容、以及仍需要获取的信息）仅隐式地存在于不断增长的上下文窗口中，早期的发现会被后续的检索内容所掩埋。我们提出了SLEUTH，它通过结构化的认知工作记忆将这种状态显式化并使其可操作：智能体维护基于来源溯源的已确认事实、按证据强度排序的活跃假设，以及直接驱动下一步行动的开放问题。在五个多跳推理基准和五个成熟基线方法的对比中，SLEUTH在所有基准上均超越了最强的成熟基线，在HotpotQA上提升5分，在2到4跳的推理链上提升10-12分，无需多次尝试即超越了Reflexion，并超越了近期记忆类方法的适配版本。

    arXiv:2607.12267v2 Announce Type: replace-cross  Abstract: Language agents that interleave reasoning and tool use degrade sharply as reasoning chains lengthen, even when each individual step is easy. We trace this to context dilution: an agent's investigative state (what it has confirmed, what it suspects, and what it still needs) lives only implicitly in a growing context window, where early discoveries are buried under later retrievals. We introduce SLEUTH, which makes this state explicit and actionable through a structured epistemic working memory: the agent maintains Confirmed Facts grounded to sources, Active Hypotheses ranked by evidence, and Open Questions that directly drive its next action. Across five multi-hop benchmarks and five established baselines, SLEUTH improves over the strongest established baseline on every benchmark, by +5 points on HotpotQA and 10-12 points on 2- to 4-hop chains, surpassing Reflexion without multiple episodes and adaptations of recent memory and b
    
[^369]: 我们能信任单次运行吗？测量与管理软件工程优化中的不稳定性

    Can We Trust One Run? Measuring and Managing Instability in SE Optimization

    [https://arxiv.org/abs/2607.10420](https://arxiv.org/abs/2607.10420)

    本文研究了软件工程优化器多次运行结果的不稳定性，发现组合标注预算、采集策略、模型复杂度和分裂准则的优选设置可将平均推荐变异性降低21%，并提出容差感知一致性度量（TAAM）来评估预测一致性。

    

    同一软件工程（SE）优化器的重复运行可能产生不同的模型和推荐结果，但不同的模型是否必然导致不同的结果？我们使用主动学习优化器在127个优化数据集上研究了这个问题，每个数据集进行20次独立运行。在41%的数据集上，推荐质量的标准差至少达到原始数据集标准差的一半。我们考察了四种潜在的不稳定性来源：标注预算、采集策略、模型复杂度和分裂准则。将优选设置组合起来，可使平均推荐变异性降低21%，并在127个数据集中的87个上取得改进。精炼后的配置在119个数据集上的推荐质量也排名第一。尽管有这些改进，学习到的决策树之间的结构相似性变化不大。我们的容差感知一致性度量（TAAM）表明预测一致性增加……（摘要在此处截断）

    arXiv:2607.10420v2 Announce Type: replace-cross  Abstract: Repeated runs of the same software engineering (SE) optimizer can yield different models and recommendations. But do different models necessarily lead to different outcomes? We investigated this question using an active-learning optimizer across 127 optimization datasets, with 20 independent runs per dataset. On 41\% of datasets, the standard deviation of recommendation quality is at least half that of the original dataset. We examine four potential sources of instability: labeling budget, acquisition strategy, model complexity, and splitting criterion. Combining the preferred settings reduces mean recommendation variability by 21\%, with improvements on 87 of 127 datasets. The refined configuration ranks first in recommendation quality on 119 datasets as well. Despite these improvements, structural similarity between learned trees changes little. Our Tolerance-Aware Agreement Measure (TAAM) shows that prediction agreement incr
    
[^370]: 大语言模型作为陪审团：跨模型共识在推理任务上可超越过程奖励模型

    LLMs as a Jury: Cross-Model Consensus Can Outperform Process Reward Models for LLM Reasoning

    [https://arxiv.org/abs/2607.10139](https://arxiv.org/abs/2607.10139)

    本文提出利用跨模型共识作为推理时验证信号，通过多个独立训练模型对答案的一致性选择正确答案，在竞赛数学上达到接近神谕选择器的性能，其核心机制是错误去相关。

    

    摘要：从候选推理链池中选择正确答案是测试时扩展的核心机制，但标准选择器各有代价：自一致性继承了其重采样单一模型的错误，而训练奖励模型需要标注数据且在分布外泛化能力差。我们研究第三种信号，在推理时免费可用：跨模型共识，即独立训练的模型各自解决一次问题后，对最终答案的一致程度。我们将专家组视为一个“大语言模型陪审团”，其中验证信号是共识结构本身，没有模型对另一个模型的工作进行评分。在七个基准测试中，该方法比自一致性选择正确答案更准确，且远优于模型自我评分候选答案：在竞赛数学上，它完全弥合了与神谕选择器的差距，而自我评分几乎未缩小差距。其机制是错误去相关：独立训练的模型出错模式不同。

    arXiv:2607.10139v3 Announce Type: replace-cross  Abstract: Selecting the correct answer from a pool of candidate reasoning chains is the engine of test-time scaling, yet the standard selectors each carry a cost: self-consistency inherits the errors of the single model it resamples, and trained reward models need labeled data and transfer poorly off-distribution. We study a third signal, free at inference time: cross-model consensus, the degree to which independently trained models, each solving the problem once, agree on a final answer. We treat the panel as an LLM-jury, in which the verification signal is the structure of agreement itself, with no model scoring another's work. Across seven benchmarks it selects correct answers better than self-consistency and far better than a model scoring its own candidates: on competition math it closes the entire gap to an oracle selector, while self-scoring closes almost none. The mechanism is error decorrelation: independently trained models err
    
[^371]: 通过协同智能体探索与结构化建模学习任务充分的世界模型

    Learning Task-Sufficient World Models by Synergizing Agentic Exploration and Structured Modeling

    [https://arxiv.org/abs/2607.04409](https://arxiv.org/abs/2607.04409)

    该论文提出智能体主动探索与世界模型结构化建模相互协同的闭环框架，学习任务特定、最小且对决策充分的世界模型表示，从而提升决策智能体的学习效率与跨任务泛化能力。

    

    使用世界模型在想象中学习与规划，为训练决策智能体提供了一种有效的范式。然而，现有方法通常依赖于高维潜在空间或通用视觉嵌入，这些表示保留了许多与控制无关的因素，限制了效率以及跨任务的泛化能力。为此，我们研究智能体如何学习具有任务特定、最小且对决策充分的表示的世界模型。我们通过智能体与世界模型之间的闭环协同来实现这一目标：结构化的世界模型学习从信息丰富的交互数据中提炼出任务充分的表示。在智能体一侧，智能体在自适应课程的引导下主动探测环境，收集能够揭示任务相关潜在因素的信息性轨迹；在世界模型一侧，我们基于观测学习结构化表示，以提炼出紧凑的、任务充分的……（原文摘要在此处截断）

    arXiv:2607.04409v2 Announce Type: replace  Abstract: Learning and planning in imagination using world models provides an effective paradigm for training agents for decision-making. However, existing approaches often rely on high-dimensional latent spaces or generic visual embeddings that retain many factors irrelevant to control, limiting efficiency and generalization across tasks. To this end, we study how agents can learn world models with representations that are task-specific, minimal, and sufficient for decision-making. We achieve this via a closed-loop synergy between the agent and the world model, in which structured world-model learning distills task-sufficient representations from informative interaction data. On the agent side, agents actively probe the environment to collect informative trajectories that expose task-relevant latent factors, guided by an adaptive curriculum. On the world-model side, we learn structured representations over observations to distill compact, tas
    
[^372]: Prism Transformer：用于分层注意力处理的渐进式注意力头调度

    Prism Transformer: Progressive Head Schedules for Hierarchical Attention Processing

    [https://arxiv.org/abs/2606.27449](https://arxiv.org/abs/2606.27449)

    Prism Transformer提出了一种渐进式注意力头调度机制，通过在浅层使用少而宽、在深层使用多而窄的注意力头，建立从局部到全局的表征层级，且不增加任何参数量。

    

    多头注意力机制传统上在每一层将隐藏维度平均分配给所有注意力头，从而在整个模型深度上强制使用相同的表征子空间维度（dh = dmodel/h）。在这项工作中，我们研究了这种均匀分配是否限制了Transformer不同阶段可利用的表征能力。为解决这一问题，我们提出了Prism Transformer，这是一种新颖的架构范式，用渐进式注意力头调度取代了静态、均匀的头配置。通过在层级间单调递增注意力头的数量，Prism Transformer建立了从局部到全局的表征层级：浅层利用更少但更宽的注意力头来捕捉复杂的局部组合模式，而更深层则部署更多但更窄的注意力头，将这些表征精炼为专门的语言学特征。至关重要的是，这种结构转变是参数中性的，且在理论上……（原文摘要在此处被截断）

    arXiv:2606.27449v2 Announce Type: replace  Abstract: Multi-head attention conventionally partitions the hidden dimension equally across all heads at every layer, enforcing an identical representational subspace dimension (dh = dmodel/h) throughout the model's depth. In this work, we investigate whether this uniform allocation limits the representational capacity available to different stages of a Transformer. To address this, we introduce the Prism Transformer, a novel architectural paradigm that replaces the static, uniform head configuration with a progressive head schedule. By monotonically increasing the head count across layers, the Prism Transformer establishes a local-to-global representational hierarchy: early layers leverage fewer, wider heads to capture complex, local compositional patterns, while deeper layers deploy more, narrower heads to refine these representations into specialized linguistic features. Crucially, this structural shift is parameter-neutral and theoretical
    
[^373]: ThousandWorlds：潜在宜居系外行星气候模拟的基准测试

    ThousandWorlds: A benchmark for climate emulation of potentially habitable exoplanets

    [https://arxiv.org/abs/2606.18338](https://arxiv.org/abs/2606.18338)

    ThousandWorlds是一个机器学习就绪的系外行星气候模拟基准数据集，包含来自五个全球气候模型的约1800次模拟，旨在突破传统气候模拟的计算瓶颈，加速对潜在宜居系外行星大气的理解与生命信号解读。

    

    寻找地球以外的生命将依赖于探测潜在宜居系外行星大气中的微弱信号。解读这些信号需要理解宿主行星的气候：同一种分子在一颗行星上可能预示生命存在，而在另一颗行星上则可能是非生物化学过程的产物。全球气候模型（GCM）能够提供这种理解，但单次运行可能需要高达数百万核时以及大量领域专家时间。机器学习模拟器有望消除这一瓶颈，但相关进展一直受限于缺乏一个经过精心整理的多模型系外气候数据集。我们推出了ThousandWorlds，这是一个面向系外气候模拟以及更广泛的低数据、多模拟器、参数到场回归任务领域的机器学习就绪基准数据集。该数据集包含来自五个全球气候模型的约1800次模拟，将八个行星参数映射到三维大气场，包括温度、湿度、风、云和辐射。

    arXiv:2606.18338v2 Announce Type: replace  Abstract: The search for life beyond Earth will depend on detecting faint signatures in the atmospheres of potentially habitable exoplanets. Interpreting those signatures requires understanding the host planet's climate: the same molecule may signal life on one planet and abiotic chemistry on another. Global climate models (GCMs) provide this understanding, but individual runs can require up to millions of core-hours and substantial domain expert time. Machine-learning emulators could remove this bottleneck, but progress has been limited by the absence of a curated, multi-model exoclimate dataset. We introduce ThousandWorlds, an ML-ready benchmark for exoclimate emulation and for the broader regime of low-data, multi-simulator, parameter-to-field regression. The dataset contains approximately 1800 simulations from five GCMs, mapping eight planet parameters to 3D atmospheric fields including temperature, humidity, winds, clouds, and radiation. 
    
[^374]: 超越虚假的安全感：强化学习诱导的优化抗性与对抗鲁棒性互补

    Beyond a False Sense of Security: RL-Induced Optimization Resistance Complements Adversarial Robustness

    [https://arxiv.org/abs/2606.12251](https://arxiv.org/abs/2606.12251)

    该研究发现强化学习训练本身即可使图像分类器产生优化抗性，无需任何额外防御机制，就能将CIFAR-10上的PGD对抗准确率从5%提升至56%，且干净准确率仅损失2-3%，其原理在于RL使输入梯度更小且方向稳定性更低，从而阻碍攻击优化。

    

    基于梯度的防御方法常被批评为提供了虚假的安全感，因为它们增加了额外的组件，并且可以被自适应攻击者绕过。我们重新审视了这一假设，探究优化抗性是否可以直接从训练过程本身产生，而无需引入额外的机制或攻击面。我们证明强化学习（RL）能够在图像分类器中诱导出这种抗性。在CIFAR-10、CIFAR-100和ImageNet-100数据集上，RL训练的模型大幅降低了基于梯度优化的攻击的有效性；在CIFAR-10上，PGD对抗准确率从5%提升至56%，而干净样本准确率仅损失2-3%。通过损失景观和梯度分析，我们表明RL产生了更小、方向稳定性更低的输入梯度，从而阻碍了攻击的优化过程。我们进一步区分了对抗鲁棒性的两个组成部分：优化抗性（它限制攻击者的优化能力）

    arXiv:2606.12251v2 Announce Type: replace-cross  Abstract: Gradient-based defenses are often dismissed as providing a false sense of security, as they add extra components and can be bypassed by adaptive attackers. We revisit this assumption by asking whether optimization resistance can instead emerge from the training process itself, without introducing additional mechanisms or attack surfaces. We show that reinforcement learning (RL) induces such resistance in image classifiers. Across CIFAR-10, CIFAR-100, and ImageNet-100, RL-trained models substantially reduce the effectiveness of gradient-based optimization; on CIFAR-10, PGD adversarial accuracy increases from 5% to 56% with only a 2--3% loss in clean accuracy. Through loss-landscape and gradient analyses, we show that RL yields smaller, less directionally stable input gradients, thereby hindering attack optimization. We further distinguish two components of adversarial robustness: optimization resistance, which limits an attacker
    
[^375]: 迪利克雷引导的群体预测：缓解时间序列预测中的过度平滑问题

    Dirichlet-Guided Group Forecasting for Alleviating Over-smoothing in Time Series Forecasting

    [https://arxiv.org/abs/2606.10592](https://arxiv.org/abs/2606.10592)

    提出迪利克雷引导的群体预测（DGF）框架，通过显式建模多个模式条件下的预测分布及其选择概率的不确定性，并借助迪利克雷引导的分层采样与基于奖励的优化，有效缓解时间序列预测中的过度平滑问题。

    

    时间序列预测常常受到过度平滑问题的困扰，尤其是当未来动态具有多模态特性时。预测结果可能只遵循观测未来的粗略趋势，但无法保留尖锐变化、振荡、转折点和状态切换等刻画合理动态演化的特征。在这项工作中，我们从潜在动态模式压缩的角度重新审视过度平滑问题：在部分观测和单次实现监督的条件下，多个可能的未来模式可能在预测过程中被削弱、合并或平均。基于这一观点，我们提出了迪利克雷引导的群体预测（DGF），这是一种模式保持的预测框架，它显式地建模多个以模式为条件的预测分布以及模式选择概率上的不确定性。DGF使用迪利克雷引导的分层采样机制和基于奖励的优化，以鼓励生成准确、动态一致的预测结果……

    arXiv:2606.10592v2 Announce Type: replace  Abstract: Time series forecasting often suffers from over-smoothing, especially when future dynamics are multi-modal. Forecasts may follow the coarse trend of the observed future, but fail to preserve sharp changes, oscillations, turning points, and regime transitions that define plausible dynamic evolution. In this work, we revisit over-smoothing from the perspective of latent dynamical mode compression: under partial observation and single-realization supervision, multiple plausible future modes can be weakened, merged, or averaged during forecasting. Based on this view, we propose Dirichlet-Guided Group Forecasting (DGF), a mode-preserving forecasting framework that explicitly models multiple mode-conditioned predictive distributions and uncertainty over their selection probabilities. DGF uses a Dirichlet-guided hierarchical sampling mechanism and reward-based optimization to encourage forecasts that are accurate, dynamically consistent, an
    
[^376]: 面向高维输出的高斯过程潜在因子回归

    Gaussian Process Latent Factor Regression for High-Dimensional Outputs

    [https://arxiv.org/abs/2606.06576](https://arxiv.org/abs/2606.06576)

    该论文提出一种联合学习压缩与预测的高斯过程潜在因子回归方法：将每个输出建模为低维潜在状态的线性-高斯解码，并解析边缘化解码器权重，从而在单一目标中耦合压缩与预测，且可扩展至高维输出，克服了 PCA-GP 等先压缩后预测方法依赖重构型基而非预测型基的局限。

    

    在科学研究领域，回归任务通常需要从少量训练样本中预测高维输出。多输出高斯过程在低数据量情形下表现出色，但当输出维度很高时，灵活的输出耦合关系难以从少量样本中可靠估计。诸如 PCA-GP（主成分分析加高斯过程回归）之类的“先压缩后预测”流程虽能处理高输出维度，但其依赖的是为重构而非预测优化的基。本文研究了一种简单的替代方法，可联合学习压缩与预测。具体而言，我们将每个输出表示为对一个低维潜在状态的线性-高斯解码，该潜在状态服从输入上的高斯过程先验。随后，通过解析地边缘化解码器权重，我们将压缩与预测耦合在一个可扩展至高维输出的单一目标函数中。我们利用该方法构建了一个空间分辨……（摘要在此处截断）

    arXiv:2606.06576v3 Announce Type: replace  Abstract: In the sciences, regression tasks often require predicting high-dimensional outputs from few training examples. Multi-output Gaussian processes excel in low-data regimes, but flexible output coupling can be difficult to estimate reliably from few examples when outputs are high-dimensional. Compress-then-predict pipelines such as PCA-GP (principal component analysis plus Gaussian process regression) handle high output dimensionality, but rely on bases optimized for reconstruction rather than prediction. Here we study a simple alternative that learns compression and prediction jointly. Concretely, we represent each output as a linear-Gaussian decoding of a low-dimensional latent state drawn from a Gaussian process prior over the inputs. Then, by analytically marginalizing the decoder weights, we couple compression and prediction in a single objective that scales to high-dimensional outputs. We use this approach to build a spatially res
    
[^377]: SALT：当更多采样在基于分组的策略优化中失效时，如何让它们发挥作用

    SALT: When More Rollouts Don't Help in Group-Based Policy Optimization and How to Make Them Matter

    [https://arxiv.org/abs/2606.05800](https://arxiv.org/abs/2606.05800)

    论文揭示了GRPO式组归一化中增加rollout数量会因策略梯度特征聚集成低秩带符号几何而相互抵消，并提出SALT插件，通过样本级梯度几何将组相对系数分解为共享与残差通道并自适应放大残差通道，使更多rollout真正发挥作用。

    

    采用可验证奖励的强化学习（RLVR）通常采用GRPO风格的组相对更新，即为每个提示采样多个rollout来构建归一化的学习信号。然而，仅仅增加rollout的数量并不能可靠地增强学习效果：在GRPO风格的组归一化下，每个rollout的策略梯度特征可能集中到一种低秩的带符号几何结构中，导致聚合过程中出现大量相互抵消，从而削弱了有效更新。我们通过SALT来解决这一失效模式——SALT是一个子空间自适应几何插件组件，利用逐样本的梯度几何来重新加权组相对更新的系数。SALT从小批量的Gram几何中估计出一个主导共享子空间，将组相对系数分解为共享通道和残差通道，并在带符号抵消严重时自适应地放大残差通道。在多样化的面向推理的RLVR基准上……

    arXiv:2606.05800v2 Announce Type: replace  Abstract: Reinforcement learning with verifiable rewards (RLVR) often adopts GRPO-style group-relative updates, sampling multiple rollouts per prompt to construct normalized learning signals. However, merely increasing the number of rollouts does not reliably strengthen learning: under GRPO-style group normalization, per-rollout policy-gradient features can concentrate into a low-rank, signed geometry, causing substantial cancellation during aggregation and weakening the effective update. We address this failure mode with SALT, a Subspace-Adaptive geometry pLug-in componenT that uses sample-wise gradient geometry to reweight the coefficients of group-relative updates. SALT estimates a dominant shared subspace from the mini-batch Gram geometry, decomposes group-relative coefficients into shared and residual channels, and adaptively amplifies the residual channel when signed cancellation is severe. Across diverse reasoning-oriented RLVR benchmar
    
[^378]: TANDEM：基于孪生网络的双层数据混合优化

    TANDEM: Bi-Level Data Mixture Optimization with Twin Networks

    [https://arxiv.org/abs/2606.04401](https://arxiv.org/abs/2606.04401)

    该论文提出 TANDEM 方法，利用孪生网络将双层数据混合优化问题简化为单层惩罚形式，通过代理模型与参考模型的差异衡量各领域数据的有效性并自适应调整混合比例，从而在大语言模型训练的数据受限和监督微调等场景中显著提升性能。

    

    大语言模型（LLM）的能力在很大程度上依赖于来自多个领域的训练数据。优化特定领域的混合比例可以被建模为一个双层优化问题，我们将其简化为单层惩罚形式，并使用孪生网络求解：即在主要数据上训练的代理模型，以及用额外数据训练的动态更新的参考模型。我们提出的方法——基于孪生网络的双层数据混合优化（TANDEM），通过两个孪生模型之间的差异来衡量数据的有效性，并上调那些从额外数据中获益更多的领域权重。与先前的方法相比，TANDEM 提供了理论保证和更广泛的适用性。此外，我们的双重视角提出了研究领域重新加权的新场景，例如数据受限场景和监督微调，在这些场景中，优化后的混合比例显著提升了性能。

    arXiv:2606.04401v2 Announce Type: replace  Abstract: The capabilities of large language models (LLMs) significantly depend on training data drawn from various domains. Optimizing domain-specific mixture ratios can be modeled as a bi-level optimization problem, which we simplify into a single-level penalized form and solve with twin networks: a proxy model trained on primary data and a dynamically updated reference model trained with additional data. Our proposed method, Twin Networks for bi-level DatA mixturE optiMization (TANDEM), measures the data efficacy through the difference between the twin models and up-weights domains that benefit more from the additional data. TANDEM provides theoretical guarantees and wider applicability, compared to prior approaches. Furthermore, our bi-level perspective suggests new settings to study domain reweighting such as data-restricted scenarios and supervised fine-tuning, where optimized mixture ratios significantly improve the performance. Extensi
    
[^379]: Samudra 2：跨分辨率的海洋模拟器扩展

    Samudra 2: Scaling Ocean Emulators across Resolutions

    [https://arxiv.org/abs/2606.02610](https://arxiv.org/abs/2606.02610)

    Samudra 2 通过采用更宽的 U-Net 主干网络（含改进的 ConvNeXt 风格模块）以及根据预测误差动态重加权各输出通道的损失函数，克服了首个自回归海洋神经模拟器 Samudra 的方差坍缩和印记伪影两大长期失效模式，实现了海洋模拟向更高分辨率的扩展。

    

    海洋环流模式是气候科学的重要工具，但其计算成本高昂，限制了集合模拟的规模和可探索的强迫情景数量。神经模拟器有望带来数量级的加速，然而现有的海洋模拟器尚未将精细的空间分辨率与多年的自回归滚动预测相结合。Samudra 是首个能够进行数十年全球滚动预测的自回归神经海洋模拟器，但其分辨率仅限于 1°，且容易产生两种长期失效模式：方差坍缩（即时间变率的丢失）和印记伪影（即速度场模式泄漏到深海场中）。我们提出了 Samudra 2，它引入了更宽的 U-Net 主干网络，采用改进的 ConvNeXt 风格模块并降低了模块内部扩展因子，同时采用一种动态损失函数，根据各输出通道的预测误差对其进行重新加权，从而增强慢速演化的深海场的梯度。在……（摘要在此处截断）

    arXiv:2606.02610v3 Announce Type: replace-cross  Abstract: Ocean general circulation models (OGCMs) are essential to climate science but computationally expensive, limiting ensemble size and forcing scenarios. Neural emulators promise orders-of-magnitude speedups, yet existing ocean emulators have not combined fine spatial resolution with multi-year autoregressive rollouts. Samudra, the first autoregressive neural ocean emulator to produce multi-decade global rollouts, is limited to $1^\circ$ resolution and is prone to two long-horizon failure modes: variance collapse, the loss of temporal variability, and imprinting artifacts, in which velocity patterns leak into deep-ocean fields. We present Samudra 2, which introduces a wider U-Net backbone with modified ConvNeXt-style blocks and a reduced block-internal expansion factor, together with a dynamic loss that reweights output channels according to their prediction errors, strengthening gradients for slow-evolving deep-ocean fields. At $
    
[^380]: 基于几何的薛定谔桥实现可信多模态融合

    Geometry-based Schr\"odinger Bridges for Trustworthy Multimodal Fusion

    [https://arxiv.org/abs/2605.31193](https://arxiv.org/abs/2605.31193)

    该论文提出基于几何的多模态融合方法（GMF），利用校正流实现的扩散薛定谔桥传输中初始速度的平方，作为独立于模型预测的几何可靠性信号来评估输入数据质量，从而打破了现有可信融合方法依赖模型自身置信度的循环依赖。

    

    现实世界的多模态系统必须对低质量数据具有鲁棒性，例如传感器噪声、不完整的多模态数据以及相互冲突的输入。然而，现有的可信融合方法依赖模型自身的预测置信度来判断数据质量，这形成了一种循环依赖：当模型自信却出错时，这些方法无法检测到错误。为了打破这一循环，我们提出了基于几何的多模态融合方法。该方法不依赖预测结果，而是通过测量输入在潜空间中所需的传输校正量来评估其可靠性。我们使用校正流来实现扩散薛定谔桥传输，其中初始速度的平方提供了高效的、可学习的校正分数。有效数据的平方速度幅值较低，而含噪、不完整或冲突的数据则需要更强的传输校正。这种基于几何的可靠性信号作为一个独立的评判者，有效地……（原文摘要在此处截断）

    arXiv:2605.31193v2 Announce Type: replace  Abstract: Real-world multimodal systems must be robust against low-quality data, such as sensor noise, incomplete multimodal data and conflicting inputs. However, existing trustworthy fusion methods rely on the model's own prediction confidence to judge data quality. This creates a circular dependency: when a model is confident but wrong, these methods fail to detect the error. To break this loop, we propose Geometry-based Multimodal Fusion (GMF). Instead of relying on predictions, we evaluate reliability by measuring how much transport correction the input needs in latent space. We implement Diffusion Schr\"odinger Bridge transport with Rectified Flow, where the squared initial velocity gives an efficient learned correction score. Valid data has low squared velocity magnitude, while noisy, incomplete data or conflicting data requires stronger transport correction. This geometry-based reliability signal acts as an independent judge, effectivel
    
[^381]: 量子核高斯过程中的谱诊断与协方差一致性

    Spectral diagnostics and covariance consistency in quantum-kernel Gaussian processes

    [https://arxiv.org/abs/2605.30952](https://arxiv.org/abs/2605.30952)

    该论文证明训练格拉姆矩阵的归一化谱熵可作为量子核高斯过程的谱诊断量，用于追踪后验方差收缩与校准，并给出以极端特征值为界的双侧界，表明后验预测能力由谱与候选输入共同决定。

    

    量子核可用作高斯过程（GP）的协方差函数，此时我们关注的研究对象是后验分布而非核本身。我们探讨在收集标签之前，哪些后验性质可以从格拉姆矩阵中读出，哪些不能，以及当该矩阵在量子设备上进行估计时情况会发生什么变化。在三个量子线路族和四个经典核族上，训练格拉姆矩阵的归一化谱熵 $s$ 沿着共同趋势追踪低秩可压缩性、后验方差收缩与校准情况。一个双侧界用极端特征值对收缩进行界定，其松弛量等于正则化条件数，并且表明候选输入与谱同等重要：在相同的训练谱下，收缩程度可以从零到几乎完全。测试最优谱取决于目标函数。对于不带绑定迹约束的固定特征基，该谱……

    arXiv:2605.30952v3 Announce Type: replace  Abstract: Quantum kernels serve as covariance functions of Gaussian processes (GPs), where the object of interest is the posterior rather than the kernel. We ask which properties of that posterior can be read off the Gram matrix before labels are collected, which cannot, and what changes when the matrix is estimated on a device. Across three circuit families and four classical kernel families, the normalized spectral entropy $s$ of the training Gram matrix tracks low-rank compressibility, posterior variance contraction and calibration along common trends. A two-sided bound brackets the contraction by the extreme eigenvalues with slack equal to the regularized condition number, and shows that the candidate inputs matter as much as the spectrum: at the same training spectrum the contraction can range from none to almost complete. The test-optimal spectrum depends on the target. For a fixed eigenbasis without a binding trace constraint, the spect
    
[^382]: 事实的未来：追踪事实性生成-验证差距

    The Future of Facts: Tracing the Factual Generation-Verification Gap

    [https://arxiv.org/abs/2605.27564](https://arxiv.org/abs/2605.27564)

    该论文追踪了四个开源模型家族在知识获取、持续学习和知识更新三个训练阶段中生成与验证能力的发展，发现事实知识的验证能力总是先于生成能力被习得、对持续学习更鲁棒，且事实更新会使模型陷入同时认可新旧答案的“多元宇宙”状态。

    

    语言模型正在成为人们获取事实知识的默认接口，然而它们验证输出的可靠性往往高于生成输出的可靠性。这种“生成-验证差距”（GV-gap）是近期自我改进与推理领域许多进展的基础，但其在事实知识方面的具体动态仍鲜为人知。我们聚焦于事实性GV-gap背后的训练机制，并将其与计算性差距和审美性差距区分开来。我们在四个开源模型家族（每个家族两个规模）上，通过三个训练阶段（知识获取、持续学习和知识更新）追踪生成与验证能力的变化。以下三个发现在各模型中反复出现：(i) 验证能力始终先于生成能力被习得；(ii) 与生成能力相比，验证能力对持续学习更具鲁棒性；(iii) 事实更新可能使模型陷入“多元宇宙”状态，即同时验证旧答案和新答案都为正确。

    arXiv:2605.27564v2 Announce Type: replace-cross  Abstract: Language models are becoming the default interface to factual knowledge, yet they often verify outputs more reliably than they generate them. This generation-verification gap (GV-gap) underlies many recent advances in self-improvement and reasoning, but its dynamics on factual knowledge specifically remain poorly understood. We focus on the training mechanisms underlying factual GV-gaps, distinguishing them from their computational and aesthetic counterparts. We trace generation and verification capabilities through three training phases (acquisition, continual learning, and updating) across four open-source model families at two scales each. Three findings recur across models: (i) verification is consistently learned before generation; (ii) verification is more robust to continual learning than generation; and (iii) factual updates can leave models in a "multi-verse" state, simultaneously verifying both old and new answers as 
    
[^383]: 基于扩散奖励的扩散指令：迈向有原则的一步生成器强化学习

    Diff-Instruct with Diffused Reward: Towards Principled One-step Generator RL

    [https://arxiv.org/abs/2605.24001](https://arxiv.org/abs/2605.24001)

    该论文提出 DIDR 框架，通过积分 KL 散度最小化，将 RLHF 最优的奖励倾斜干净图像分布沿扩散轨迹传播到所有噪声水平，解决了现有一步生成器强化学习中终端奖励优化与生成动力学不匹配导致以图像保真度换取奖励提升的问题。

    

    arXiv:2605.24001v3 公告类型：replace-cross。摘要：一步式文本到图像生成的最新进展使实时合成兼具出色的效率与质量。以往面向一步生成器的强化学习方法将图像空间的奖励优化与扩散噪声空间的分布匹配相结合。然而，由于终端奖励优化与底层生成动力学之间的不匹配，这一范式带来了挑战。其结果是，优化过程往往倾向于利用随机自由度，常常以牺牲图像保真度为代价来换取奖励的提升。为解决这一问题，我们提出了基于扩散奖励的扩散指令（DIDR），这是一个源自积分 KL 散度最小化的免数据轨迹级对齐框架。DIDR 将 RLHF 最优的、经奖励倾斜的干净图像分布沿扩散轨迹传播至所有噪声水平上。我们证明该目标与干净图像 RLHF 具有相同的最小化器，同时自然地引出扩散（原文摘要在此处被截断）。

    arXiv:2605.24001v3 Announce Type: replace-cross  Abstract: Recent advances in one-step text-to-image generation have enabled real-time synthesis with remarkable efficiency and quality. Previous reinforcement learning methods for one-step generators combine image-space reward optimization with diffusion noisy-space distribution matching. This paradigm brings challenges due to a mismatch between terminal reward optimization and the underlying generative dynamics. As a result, optimization tends to exploit stochastic degrees of freedom, often improving reward at the expense of image fidelity. To address this issue, we propose Diff-Instruct with Diffused Reward (DIDR), a data-free trajectory-level alignment framework derived from Integral KL minimization. DIDR propagates the RLHF-optimal reward-tilted clean-image distribution across all noise levels along the diffusion trajectory. We show that this objective admits the same minimizer as clean-image RLHF, while naturally inducing the Diffus
    
[^384]: MARS：幅度感知秩统计量

    MARS: Magnitude-Aware Rank Statistics

    [https://arxiv.org/abs/2605.23563](https://arxiv.org/abs/2605.23563)

    本文提出MARS（幅度感知秩统计量），通过按每个秩与最优方法之间差距在所有差距分布中的位置为秩加权，并从精确置换零假设方差中推导出新的临界差异，克服了传统临界差异图忽略性能差距幅度的“幅度盲区”问题。

    

    arXiv:2605.23563v2 公告类型：替换 摘要：全面评估对于构建稳健的机器学习模型至关重要。临界差异图常被用于总结实验结果并选出最优方法。标准的临界差异图依赖于离散的秩，从而丢弃了性能差距的幅度信息，我们将这一现象称为“幅度盲区”。我们提出幅度感知秩统计量（MARS），它根据每个秩与最佳方法之间的差距在所有差距分布中所处的位置，为该秩赋予相应权重。低于度量分辨率的差异被视为平局。幅度系数的确定方式是使针对秩类备择假设与幅度类备择假设的渐近相对效率中的较小者最大化。我们从分数的精确置换零假设方差中推导出临界差异。该临界差异在幅度系数为零时退化为Nemenyi临界差异，适用于任意数据集内的分数，并且在系数选择之后依然有效。在仿真实验中，该临界差异（原文摘要在此处截断）。

    arXiv:2605.23563v2 Announce Type: replace  Abstract: Comprehensive evaluation is essential for robust machine learning models. Critical Difference (CD) diagrams are commonly used to summarize results and pick a winner. Standard CD diagrams rely on discrete ranks, discarding the magnitude of performance gaps, which we call magnitude-blindness. We propose Magnitude-Aware Rank Statistics (MARS), which weights each rank by the position of its gap to the best method within the distribution of all gaps. Differences below the metric's resolution are treated as ties. The magnitude coefficient maximizes the smaller of the asymptotic relative efficiencies against rank and magnitude alternatives. We derive a critical difference from the exact permutation-null variance of the scores. It reduces to the Nemenyi critical difference at magnitude coefficient zero, applies to arbitrary within-dataset scores and remains valid after coefficient selection. In simulations, the critical difference is calibra
    
[^385]: RMA：上下文编排的研究型数学智能体

    RMA: Context-Orchestrated Research Math Agents

    [https://arxiv.org/abs/2605.22875](https://arxiv.org/abs/2605.22875)

    RMA 提出了一个面向长程数学证明开发的智能体框架，通过持久化类型化研究存储库与上下文编排器来维护正确的语义状态，从而避免研究级证明出现局部可信但全局不完整的问题。

    

    长程数学推理的失败，往往不是因为模型无法产生有效的下一步，而是因为智能体在多次迭代中未能维持并暴露正确的语义状态。若不加管理，这会导致研究级证明局部看似可信、全局却不完整：关键引理未被证明、假设未被检验、引用缺乏支撑，或计算性结论未经核实。我们提出了研究型数学智能体（RMA），这是一个面向长程证明开发的智能体框架，其核心是一个持久的、带类型的研究存储库，以及一个从该存储库编译特定操作上下文的编排器。研究上下文编排器（Research Context Orchestrator）是持久研究存储库与每个局部作用域证明操作之间的核心状态管理层：它检索与任务相关的制品，将其编译为有界上下文，调用相应的操作，并写回由此产生的证明编辑与问题更新。

    arXiv:2605.22875v2 Announce Type: replace  Abstract: Long-horizon mathematical reasoning fails less often because a model cannot produce a valid next step than because an agent fails to maintain and expose the right semantic state across many iterations. Left unmanaged, this produces research-level proofs that are locally convincing yet globally incomplete: a key lemma unproved, an assumption unchecked, a citation unsupported, or a computational claim unverified. We present Research Math Agents (RMA), an agentic framework for long-horizon proof development built around a persistent, typed research store and an orchestrator that compiles operation-specific context from that store. The Research Context Orchestrator is the central state-management layer between the persistent research store and each locally scoped proof operation: it retrieves task-relevant artifacts, compiles them into a bounded context, invokes the appropriate operation, and writes the resulting proof edits, issue updat
    
[^386]: 谱域去遗忘：无需重新训练即可事后恢复受损能力

    Spectral Unforgetting: Post-Hoc Recovery of Damaged Capabilities Without Retraining

    [https://arxiv.org/abs/2605.20296](https://arxiv.org/abs/2605.20296)

    该论文发现单次微调更新在奇异值空间中可分解为任务对齐的尖峰与符合Marchenko-Pastur分布的噪声主体，据此提出DG-Hard方法，仅凭微调前后两个模型检查点、无需原始训练数据即可事后恢复被灾难性遗忘损害的能力，同时保留目标任务收益与附带技能提升。

    

    针对目标任务对语言模型进行微调，会损害那些训练数据从未明确威胁过的能力，但与此同时也会作为有益的副作用提升其他保留技能。低秩微调方法虽然能限制遗忘，却会牺牲这些附带收益。恢复受损能力通常需要原始训练数据，而微调开放权重模型的研究者往往并不拥有这些数据。我们研究这种灾难性遗忘的事后修复，仅使用微调前的检查点 W_base 及其微调后的版本 W_ft：在保留目标任务收益以及回退到基础模型时会丢失的附带保留技能提升的同时，恢复受损的能力。单次微调更新在奇异值空间中可分离为少数与任务对齐的尖峰，以及一片与 Marchenko-Pastur 对独立同分布噪声矩阵预测相吻合的宽泛主体。DG-Hard 方法应用 Ga……（原文摘要在此处截断）

    arXiv:2605.20296v2 Announce Type: replace-cross  Abstract: Fine-tuning a language model for a target task degrades capabilities that the training data never explicitly threatened, yet it also improves other held-out skills as a useful side effect. Low-rank fine-tuning methods limit the forgetting but forfeit these incidental gains. Recovering the damaged capabilities usually requires the original training data, which practitioners who fine-tune open-weight models rarely have. We study post-hoc repair of this catastrophic forgetting using only the pre-fine-tuned checkpoint $W_{\mathrm{base}}$ and its fine-tuned descendant $W_{\mathrm{ft}}$: recover the damaged capabilities while preserving the target-task gains and incidental held-out improvements that reversion toward the base discards. A single fine-tuning update separates in singular-value space into a few task-aligned spikes and a broad bulk that matches the Marchenko-Pastur prediction for an IID noise matrix. DG-Hard applies the Ga
    
[^387]: STRIDE：面向大语言模型推理的可学习逐步语言反馈

    STRIDE: Learnable Stepwise Language Feedback for LLM Reasoning

    [https://arxiv.org/abs/2605.18851](https://arxiv.org/abs/2605.18851)

    STRIDE提出了一种将过程监督从标量奖励转变为可学习逐步语言反馈的训练框架，仅利用基于结果的奖励共同训练生成器与生成式验证器，在消除昂贵外部标注的同时实现对LLM推理的持续策略改进。

    

    强化学习的最新进展凸显了其在激发大语言模型（LLM）推理能力方面的巨大潜力。然而，现有的步骤级方法依赖于高昂的标注成本，限制了领域覆盖范围，而标量评分进一步造成了信息瓶颈，无法提供足够的语义带宽来改进中间决策。另一类依赖冻结或外部评判器的语言批评方法虽然能提供更丰富的文本反馈，但缺乏支撑持续策略改进所需的可扩展性。在这项工作中，我们提出了语言驱动的逐步轨迹重定向方法STRIDE，这是一种新颖的训练框架，将过程监督从标量奖励转变为可学习的逐步语言反馈。具体而言，我们仅使用基于结果的奖励来共同训练生成器和生成式验证器，从而消除外部标注，同时提供持续的策略改进。（注：原始摘要不完整，结尾处被截断）

    arXiv:2605.18851v2 Announce Type: replace  Abstract: Recent advances in Reinforcement Learning (RL) have underscored its potential for incentivizing reasoning capabilities of Large Language Models (LLMs). However, existing step-level efforts suffer from costly annotations that limit domain coverage, while scalar scores further impose an information bottleneck, offering insufficient semantic bandwidth to improve intermediate decisions. Alternative language-critique approaches, which rely on frozen or external critics, provide richer textual feedback but lack the scalability needed for sustained policy improvement. In this work, we propose language-driven stepwise trajectory redirection, termed as STRIDE, a novel training framework that shifts process supervision from scalar rewards to learnable stepwise language feedback. Specifically, we co-train a generator and a generative verifier using only outcome-based rewards, eliminating external annotations, while delivering sustained policy i
    
[^388]: 可微分智能体混合机制激发大语言模型的群体智能

    Differentiable Mixture-of-Agents Incentivizes Swarm Intelligence of Large Language Models

    [https://arxiv.org/abs/2605.15706](https://arxiv.org/abs/2605.15706)

    提出了可微分智能体混合框架DMoA，通过可微分且上下文感知的动态路由机制，在推理的每一步稀疏地路由和激活智能体，从而实现大语言模型多智能体之间弹性自适应的协作，突破传统预定义通信拓扑的限制。

    

    近期大语言模型（LLMs）的进展催生了面向复杂推理任务的多智能体系统（MAS）的发展。然而，现有的多智能体系统通常依赖于预定义或预编译的通信拓扑结构，这限制了其对动态任务需求的灵活性和适应性。在这项工作中，我们提出了可微分智能体混合机制，这是一个自演化的多智能体框架，能够在推理过程中实现弹性且自适应的智能体协作。DMoA不再静态地构建工作流，而是在每个推理步骤中动态地路由和激活智能体，使系统能够隐式地模拟多样化的通信拓扑结构并适应不断变化的需求。为实现这一目标，我们设计了一种可微分的、上下文感知的路由机制，该机制利用循环结构来融入历史和上下文信息，以逐步的方式产生稀疏的智能体激活。此外，我们……

    arXiv:2605.15706v4 Announce Type: replace  Abstract: Recent advances in Large Language Models (LLMs) have catalyzed the development of multi-agent systems (MAS) for complex reasoning tasks. However, existing MAS typically rely on pre-defined or pre-compiled communication topologies, which limits their flexibility and adaptability to dynamic task requirements. In this work, we propose Differentiable Mixture-of-Agents (DMoA), a self-evolving multi-agent framework that enables elastic and adaptive agent collaboration during inference. Instead of statically constructing workflows, DMoA dynamically routes and activates agents at each reasoning step, allowing the system to implicitly simulate diverse communication topologies and adapt to evolving demands. To achieve this, we design a differentiable, context-aware routing mechanism that leverages recurrent structures to incorporate historical and contextual information, producing sparse agent activations in a step-wise manner. Furthermore, we
    
[^389]: KV-Fold：超越分块预填充的可操控KV状态

    KV-Fold: Beyond Chunked Prefill with Manipulable KV State

    [https://arxiv.org/abs/2605.12471](https://arxiv.org/abs/2605.12471)

    KV-Fold将LLM推理统一建模为分块递归变换框架，揭示了一个关键发现：KV缓存压缩的时机至关重要——预填充过程中的逐步压缩会累积误差（相对误差达1.81%），而完成后压缩可保持精度，且激进地只保留极少量KV位置（如32768个中的36个）仍能完整保留检索能力。

    

    Transformer可以利用其键值（KV）缓存来检索事实、回答关于文档的新问题，或恢复被中断的生成。在每种情况下，缓存必须保留什么？KV-Fold将推理表达为一个递归过程：模型读取一个数据块，然后一个变换作用于传递给下一个数据块的状态。保持状态不变即可恢复普通的分块预填充，并在实数运算中提供精确的参考基准。我们利用这个基准来检验变化的时机是否重要。在30本书的实验中，每512个token进行一次4位量化，会改变为后续token计算出的键，甚至在那些键本身被量化之前就已受到影响。在16,384个token处，平均相对L2差异为1.81%。而对已完成的缓存进行量化则使这些投影保持不变。在一个合成检索任务中，针对已知问题从32,768个位置中选择36个位置，在全部20次试验中都成功保留了目标事实。在QASPER数据集上，我们选择了四分之一的位置……

    arXiv:2605.12471v2 Announce Type: replace-cross  Abstract: A transformer can use its key-value (KV) cache to retrieve a fact, answer new questions about a document, or resume an interrupted generation. What must the cache preserve in each case? KV-Fold expresses inference as a recurrence in which the model reads a chunk and a transformation acts on the state passed to the next chunk. Carrying the state unchanged recovers ordinary chunked prefill and gives an exact reference in real arithmetic. We use this reference to test whether the timing of a change matters. On 30 books, rounding to four bits every 512 tokens changed the keys computed for later tokens, even before rounding those keys. At 16,384 tokens the average relative $L_2$ difference was 1.81%. Rounding the completed cache leaves those projections unchanged. In a synthetic retrieval task, selecting 36 of 32,768 positions for a known question preserved the target fact in all 20 trials. On QASPER, we selected a quarter of the po
    
[^390]: 引导式增强贝叶斯优化

    Elicitation-Augmented Bayesian Optimization

    [https://arxiv.org/abs/2605.12079](https://arxiv.org/abs/2605.12079)

    该论文提出一种通过成对比较隐式引导专家隐性知识、并借助学习到的空间变化相关性将其与代理模型耦合的成本感知方法，从而增强人机协同贝叶斯优化的效率。

    

    人机协同贝叶斯优化（HITL BO）方法利用人类专业知识来提高贝叶斯优化的成本效率。大多数HITL BO方法假设专家能够显式量化其领域知识，例如精确指定查询位置，或以概率分布的形式明确表达其对最大值位置的先验信念。然而，领域知识往往是隐性的，只能以隐式方式表达。考虑到这一点，我们通过对设计方案进行成对比较来引导（引出）专家的领域知识。我们将专家的成对判断解释为关于其心智模型的带噪证据，并通过学习到的空间变化相关性将该心智模型与目标函数的代理模型耦合起来。我们开发了一种具有原则性且成本感知的方法，用于将成对比较与直接观测相结合。所提出的方法能够通过降低错误信息的权重来适应专家偏差：当……（原文摘要此处截断）

    arXiv:2605.12079v2 Announce Type: replace  Abstract: Human-in-the-loop Bayesian optimization (HITL BO) methods utilize human expertise to improve the cost-efficiency of BO. Most of the HITL BO methods assume that an expert can explicitly quantify their domain knowledge, for instance by pinpointing query locations or specifying their prior beliefs about the location of the maximum as a probability distribution. However, domain knowledge is often tacit and can be expressed only implicitly. We take this into account by eliciting the expert's domain knowledge through pairwise comparisons of designs. We interpret the expert's pairwise judgements as noisy evidence about their mental model, and couple this model with a surrogate model of the objective function via a learned spatially varying correlation. We develop a principled cost-aware method for combining pairwise comparisons with direct observations. The proposed method can adapt to expert bias by devaluing incorrect information: when pa
    
[^391]: FORGE：面向片段的排序与生成，实现上下文感知的分子优化

    FORGE: Fragment-Oriented Ranking and Generation for Context-Aware Molecular Optimization

    [https://arxiv.org/abs/2605.10230](https://arxiv.org/abs/2605.10230)

    FORGE提出了一种两阶段的上下文感知片段编辑框架，利用自动挖掘的低到高编辑对替代昂贵的人工文本标注，先根据性质贡献对候选片段排序以注入化学先验，再生成显式片段替换，并以紧凑的0.6B语言模型实现高效分子优化和黑盒目标的上下文适应。

    

    分子优化旨在通过对分子进行小幅结构编辑来改进分子，同时保持与起始化合物的相似性。近期的语言模型方法通常将该任务视为以提示为条件的序列生成。然而，依赖自然语言会引入固有的数据扩展瓶颈，常常导致化学幻觉，并且忽略了片段效应强烈的上下文依赖性。我们提出FORGE，这是一个两阶段框架，将分子优化重新表述为上下文感知的局部编辑。该框架利用自动挖掘并验证的低到高编辑对来替代昂贵的人工文本标注：第一阶段在全分子上下文中根据性质贡献对候选片段进行排序，以注入化学先验；第二阶段生成显式的片段替换。FORGE构建于一个紧凑的0.6B语言模型之上，并可通过上下文示例进一步适应未见过的黑盒目标。

    arXiv:2605.10230v2 Announce Type: replace  Abstract: Molecular optimization seeks to improve a molecule through small structural edits while preserving similarity to the starting compound. Recent language-model approaches typically treat this task as prompt-conditioned sequence generation. However, relying on natural language introduces an inherent data-scaling bottleneck, often leads to chemical hallucinations, and ignores the strong context dependence of fragment effects. We present FORGE, a two-stage framework that reformulates molecular optimization as context-aware local editing. By utilizing automatically mined, verified low-to-high edit pairs instead of expensive human text annotations, Stage 1 ranks candidate fragments by their property contribution under the full molecular context to inject chemical prior, and Stage 2 generates explicit fragment replacements. Built on a compact 0.6B language model, FORGE further adapts to unseen black-box objectives through in-context demonstr
    
[^392]: DARE：具有共同演化难度估计的难度自适应强化学习

    DARE: Difficulty-Adaptive Reinforcement Learning with Co-Evolved Difficulty Estimation

    [https://arxiv.org/abs/2605.09188](https://arxiv.org/abs/2605.09188)

    DARE 提出了一个难度自适应强化学习统一框架，通过自归一化重要性采样使难度估计与策略共同演化，并利用对称 Beta 采样分布维持多样化的难度覆盖，让模型学会解决难题的同时对简单任务生成简洁回复，从而提升强化学习的效率与效果。

    

    强化学习能够提升大语言模型的推理能力，但仍然成本高昂且样本效率低下，因为许多 rollout 提供的学习信号较弱。难度感知的数据选择方法试图通过优先选择中等难度的提示来解决这一问题，但我们的分析揭示了三个局限性：在策略漂移下难度估计会变得不准确，仅靠数据选择带来的最终性能提升有限，且推理效率基本保持不变。这些发现表明，高效且有效的强化学习不仅仅是按难度过滤数据：策略应当学会解决困难任务，同时对简单任务生成简洁的回复。为此，我们提出了 Dare，这是一个统一框架，通过自归一化重要性采样使难度估计与策略共同演化，通过对称 Beta 采样分布维持多样化的难度覆盖，并应用定制……（原文摘要到此截断）

    arXiv:2605.09188v2 Announce Type: replace-cross  Abstract: Reinforcement learning improves the reasoning ability of large language models but remains costly and sample-inefficient, as many rollouts provide weak learning signals. Difficulty-aware data selection methods attempt to address this by prioritizing moderately difficult prompts, yet our analysis reveals three limitations: difficulty estimates become inaccurate under policy drift, data selection alone yields limited final-performance gains, and inference efficiency remains largely unchanged. These findings suggest that efficient and effective RL requires more than filtering by difficulty: the policy should learn to solve hard tasks while producing concise responses for easy ones. To this end, we propose **Dare**, a unified framework that co-evolves difficulty estimation with the policy via self-normalized importance sampling, maintains diverse difficulty coverage through a symmetric Beta sampling distribution, and applies tailor
    
[^393]: 双时间尺度近似分布式鲁棒强化学习的中心极限定理

    Central Limit Theorem for Two-Time-Scale Approximate Distributionally Robust RL

    [https://arxiv.org/abs/2605.08417](https://arxiv.org/abs/2605.08417)

    针对分布式鲁棒强化学习中鲁棒Bellman算子非线性导致单样本更新有偏以及对抗优化计算代价高的问题，本文提出基于一阶展开的近似DRRL框架和仅用单样本更新的无模型MVSA算法，并建立了该双时间尺度近似方法的中心极限定理。

    

    为分布式鲁棒强化学习（DRRL）设计无模型算法面临着根本性的挑战。鲁棒Bellman算子在转移核上是非线性的，这导致单样本Bellman更新产生偏差；同时，鲁棒性背后的对抗性优化使得鲁棒评估在计算上代价高昂。为了解决这些困难，我们考虑了Kullback–Leibler模糊集下的自然小模糊情形，并基于相关鲁棒泛函的一阶展开提出了一个近似的DRRL框架。该框架得到了一个近似的鲁棒Bellman方程，它在模糊半径上保持一阶精度的同时消除了对抗性优化。为了学习这一近似方程的不动点，我们提出了均值-方差随机近似（MVSA）算法，这是一种仅使用单样本更新的无模型算法。这一目标通过提升的随机近似方法实现……

    arXiv:2605.08417v2 Announce Type: replace  Abstract: Designing model-free algorithms for distributionally robust reinforcement learning (DRRL) poses fundamental challenges. The robust Bellman operator is nonlinear in the transition kernel, which makes one-sample Bellman updates biased, while the adversarial optimization underlying robustness makes robust evaluation computationally demanding. To address these difficulties, we consider the natural small-ambiguity regime under Kullback--Leibler ambiguity sets and propose an approximate DRRL framework based on a first-order expansion of the relevant robust functional. This yields an approximate robust Bellman equation that removes the adversarial optimization while remaining first-order accurate in the ambiguity radius. To learn the fixed point of this approximate equation, we propose Mean-Variance Stochastic Approximation (MVSA), a model-free algorithm that uses only one-sample updates. This is achieved via a lifted stochastic approximati
    
[^394]: 面向时延受限系统的零空间流匹配MIMO信道估计

    Null-Space Flow Matching for MIMO Channel Estimation in Latency-Constrained Systems

    [https://arxiv.org/abs/2604.22005](https://arxiv.org/abs/2604.22005)

    本文提出一种零空间流匹配框架，通过值域-零空间分解将导频观测约束的信道分量与生成先验处理的欠定零空间分量分离，从而在严格时延约束下实现高精度、低时延的MIMO信道估计。

    

    准确且低时延的信道状态信息（CSI）获取对多输入多输出（MIMO）通信系统至关重要。尽管先进的深度生成模型（如基于分数的模型和扩散模型）能够从有限的导频观测中实现高保真度的CSI重建，但它们通常存在推理时延过高的问题。为了在严格的时延约束下实现准确的CSI估计，本文提出了一种零空间流匹配框架，该框架利用值域-零空间分解，将观测可确定的信道分量与欠定的信道分量分离开来。具体而言，导频观测用于约束可观测的值域空间信道分量，而基于流匹配（FM）的生成先验主要通过迭代细化来解决模糊的零空间自由度。为进一步提高所提出框架的鲁棒性和效率，我们引入了一种噪声感知的自适应机制（摘要原文在此处截断）。

    arXiv:2604.22005v3 Announce Type: replace-cross  Abstract: Accurate yet low-latency channel state information (CSI) acquisition is essential for multiple-input multiple-output (MIMO) communication systems. While advanced deep generative models, such as score-based and diffusion models, enable high-fidelity CSI reconstruction from limited pilot observations, they often suffer from high inference latency. To achieve accurate CSI estimation under stringent latency constraints, this paper proposes a null-space flow matching (FM) framework that leverages a range-null space decomposition to separate observation-informed and underdetermined channel components. Specifically, the pilot observations are used to regulate the observable range-space channel component, while an FM-based generative prior primarily resolves the ambiguous null-space degrees of freedom through iterative refinement. To further improve the robustness and efficiency of the proposed framework, we introduce a noise-aware ada
    
[^395]: 用免费的8B语言模型全模拟环境实现工具学习的民主化

    Democratizing Tool Learning with Environments Fully Simulated by a Free 8B Language Model

    [https://arxiv.org/abs/2604.17739](https://arxiv.org/abs/2604.17739)

    TRUSTEE提出了一种低成本方法，利用仅8B参数的开源语言模型完全模拟动态工具学习环境（包括任务生成、用户模拟、工具模拟和轨迹评估），并配合自适应课程学习机制动态控制任务难度，在大多数情况下超越了依赖额外外部资源的基线方法。

    

    强化学习已成为训练工具调用智能体的主流范式，而这通常需要在线交互环境。现有方法要么依赖于带有真实值标注的训练数据，要么需要先进的专有语言模型（LM）来合成环境，且这些环境一旦创建便固定不变。在本工作中，我们提出了TRUSTEE，这是一种经济高效的方法，通过完全由开源语言模型（可小至8B）模拟的动态环境来训练工具调用智能体，涵盖任务生成、用户模拟、工具模拟和轨迹评估，并配有一种自适应课程学习机制来动态控制任务难度。实验结果表明，TRUSTEE在大多数情况下优于需要额外外部资源的基线方法。这些结果证实，只要有足够精巧的设计，即使是以本地8B语言模型为骨干的模拟环境也能……（摘要在此处截断）

    arXiv:2604.17739v4 Announce Type: replace-cross  Abstract: Reinforcement learning has become a prevalent paradigm for training tool calling agents, which typically requires online interactive environments. Existing approaches either rely on training data with ground truth annotations or require advanced proprietary language models (LMs) to synthesize environments that remain fixed once created. In this work, we propose TRUSTEE, a cost-friendly method for training tool calling agents with dynamic environments fully simulated by open-source LMs that can be as small as 8B, including task generation, user simulation, tool simulation, and trajectory evaluation, paired with an adaptive curriculum learning mechanism that controls task difficulty dynamically. Our empirical results show that TRUSTEE outperforms baselines which require extra external resources in most cases. These confirm that, with a sufficiently sophisticated design, even simulated environments with a local 8B LM as the backbo
    
[^396]: 面向合成加密货币时间序列生成的波动率感知条件生成对抗网络

    Volatility-Aware Conditional Generative Adversarial Networks for Synthetic Cryptocurrency Time-Series Generation

    [https://arxiv.org/abs/2604.16182](https://arxiv.org/abs/2604.16182)

    该论文提出了一种波动率感知的条件生成对抗网络，通过结合基于LSTM的生成器和MLP判别器，能够在高度波动的市场条件下生成统计一致的合成加密货币时间序列数据。

    

    金融数据在数字市场分析和金融时间序列建模的机器学习模型开发中发挥着至关重要的作用。然而，由于隐私、可用性和敏感性等限制，真实金融数据的获取往往受限，这阻碍了计算模型的开发与评估。在此背景下，本工作提出了一种波动率感知的条件生成对抗网络架构，用于在高度波动的市场条件下生成合成加密货币时间序列。所提出的框架将基于长短期记忆网络（LSTM）的循环生成器与建模为多层感知器（MLP）的判别器相结合，能够学习时间依赖关系并生成统计上一致的合成序列。实验使用比特币（BTC）、以太坊（ETH）和瑞波币（XRP）数据集在不同波动率时期开展。

    arXiv:2604.16182v2 Announce Type: replace-cross  Abstract: Financial data plays an essential role in the development of machine learning models for digital market analysis and financial time-series modeling. However, access to real financial data is often limited due to privacy, availability, and sensitivity constraints, hindering the development and evaluation of computational models. In this context, this work proposes a volatility-aware Conditional Generative Adversarial Network (cGAN) architecture for synthetic cryptocurrency time-series generation under highly volatile market conditions. The proposed framework combines a recurrent generator based on Long Short-Term Memory (LSTM) networks with a discriminator modeled as a Multi-Layer Perceptron (MLP), enabling the learning of temporal dependencies and the generation of statistically consistent synthetic sequences. Experiments were conducted using Bitcoin (BTC), Ethereum (ETH), and XRP datasets across distinct volatility periods. Th
    
[^397]: 面向大语言模型生成式广告的激励感知多保真度优化

    Incentive-Aware Multi-Fidelity Optimization for Generative Advertising in Large Language Models

    [https://arxiv.org/abs/2604.06263](https://arxiv.org/abs/2604.06263)

    该论文提出激励感知多保真度机制（IAMFM），将VCG激励机制与多保真度优化相结合，并通过主动反事实优化的“热启动”方法大幅降低计算成本，为预算受限的大语言模型生成式广告提供了兼具激励兼容性、策略无操纵性与计算可行性的统一解决方案。

    

    大语言模型（LLM）响应中的生成式广告需要在两个严格约束下优化赞助配置：广告商的策略性行为以及随机生成的高昂成本。为解决这一问题，我们提出了激励感知多保真度机制（IAMFM），这是一个将 Vickrey-Clarke-Groves（VCG）激励机制与多保真度优化相结合的统一框架，旨在最大化期望社会福利。我们比较了两种算法实例化方式（基于淘汰的和基于模型的），揭示了它们在预算依赖下的性能权衡。关键的是，为了使 VCG 在计算上切实可行，我们引入了主动反事实优化，这是一种“热启动”方法，可重用优化数据以高效计算支付。我们为近似策略无操纵性和个体理性提供了形式化保证，从而为激励一致、预算受限的生成式广告建立了一种通用方法。

    arXiv:2604.06263v2 Announce Type: replace-cross  Abstract: Generative advertising in large language model (LLM) responses requires optimizing sponsorship configurations under two strict constraints: the strategic behavior of advertisers and the high cost of stochastic generations. To address this, we propose the Incentive-Aware Multi-Fidelity Mechanism (IAMFM), a unified framework coupling Vickrey-Clarke-Groves (VCG) incentives with Multi-Fidelity Optimization to maximize expected social welfare. We compare two algorithmic instantiations (elimination-based and model-based), revealing their budget-dependent performance trade-offs. Crucially, to make VCG computationally feasible, we introduce Active Counterfactual Optimization, a "warm-start" approach that reuses optimization data for efficient payment calculation. We provide formal guarantees for approximate strategy-proofness and individual rationality, establishing a general approach for incentive-aligned, budget-constrained generativ
    
[^398]: 面向具有长程依赖性流动的域分解物理信息神经网络

    Domain-Decomposed Physics-Informed Neural Networks for Flows with Long-Range Dependencies

    [https://arxiv.org/abs/2604.05652](https://arxiv.org/abs/2604.05652)

    提出了一种域分解与平移物理信息神经网络（DDS-PINN），通过局部化网络与统一全局损失相结合，在极少监督数据下同时解决流动问题中的陡峭局部梯度和长程空间依赖性。

    

    流体流动由非线性Navier-Stokes方程控制，即使从可预测的初始条件出发，这些方程也可能表现出多尺度动力学。在科学机器学习领域，预测此类现象在收敛速度、数据需求和精度方面仍然是一项艰巨的挑战。在许多真实流动中，由远距离边界条件产生的长程空间依赖性加剧了这些挑战，并且通常需要大量的监督数据。我们提出了域分解与平移物理信息神经网络，这是一个能够在最少监督下解决陡峭局部梯度和长程依赖性的框架。通过使用具有统一全局损失的局部化网络，DDS-PINN在保持局部精度的同时捕获全局依赖性。其鲁棒性在一个振荡衰减的线性微分方程、非线性Burgers方程以及无数据的Navier-Stokes方程问题上得到了验证。

    arXiv:2604.05652v2 Announce Type: replace-cross  Abstract: Fluid flows are governed by the nonlinear Navier--Stokes equations, which can exhibit multiscale dynamics even from predictable initial conditions. Predicting such phenomena remains a formidable challenge in scientific machine learning in terms of convergence speed, data requirements, and accuracy. In many realistic flows, long-range spatial dependencies arising from distant boundary conditions exacerbate these challenges and typically demand extensive supervision data. We propose the Domain-Decomposed and Shifted Physics-Informed Neural Network (DDS-PINN), a framework that resolves steep local gradients and long-range dependencies with minimal supervision. By using localized networks with a unified global loss, DDS-PINN captures global dependencies while maintaining local precision. Its robustness is demonstrated on an oscillatory, decaying linear differential equation, the nonlinear Burgers' equation, and data-free Navier--St
    
[^399]: “美式英语”如何成为默认选项？对大语言模型流水线中结构性偏见的三角验证

    How Does "English (US)" Become the Default? Triangulating Structural Bias Across the LLM Pipeline

    [https://arxiv.org/abs/2604.04204](https://arxiv.org/abs/2604.04204)

    该研究通过构建1,813对匹配的美式英语—英式英语变体资源并提出无需训练的DiAlign方法，首次在数据、表示与生成三个层面对大语言模型中“美式英语默认化”这一结构性偏见进行了三角验证。

    

    大语言模型日益嵌入教育、职业和公共基础设施之中，然而尽管英语在全球呈现出多样性，广泛使用的平台却将“English (US)”（美式英语）设定为主要英语选项。我们提出疑问：“美式英语”是如何成为默认选项的？我们将这一问题作为结构性偏见加以研究，考察数据策划的地缘政治历史、数字主导地位以及语言标准化如何与大语言模型开发流水线相互交织。以英式英语作为受控参照，我们构建了一个包含1,813对相互匹配的美式英语（AmE）—英式英语（BrE）变体的精选资源，并引入DiAlign——一种动态的、无需训练的方法，用于从分布证据中估计区域对齐程度。我们在“数据暴露→表示→生成”的全过程中对美式英语偏好进行三角验证，联合考察预训练与后训练数据、分词器的行为及其来源、模型预测……（原文摘要在此处截断）

    arXiv:2604.04204v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) are increasingly embedded in educational, professional, and public infrastructure, yet widely used platforms expose "English (US)" as a primary English setting despite the global diversity of English. We ask: How does "English (US)" become the default? We study this question as structural bias, examining how geopolitical histories of data curation, digital dominance, and linguistic standardization intersect with the LLM development pipeline. Using British English as a controlled reference, we construct a curated resource of 1,813 matched American English (AmE)--British English (BrE) variants and introduce DiAlign, a dynamic, training-free method for estimating regional alignment from distributional evidence. We triangulate the AmE preference across data exposure --> representation --> generation, jointly examining pretraining and post-training data, tokenizer behavior and provenance, model predictio
    
[^400]: 多模态结构学习：通过跨模态图Lasso解耦共享与特定拓扑

    Multimodal Structure Learning: Disentangling Shared and Specific Topology via Cross-Modal Graphical Lasso

    [https://arxiv.org/abs/2604.03953](https://arxiv.org/abs/2604.03953)

    该论文提出跨模态图Lasso（CM-GLasso），通过文本可视化策略、统一视觉-语言编码器与交叉注意力蒸馏机制严格对齐多模态特征，并将定制的GLasso估计与共-特异结构学习（CSSL）相统一，从而解耦共享与类别特定的图拓扑结构。

    

    学习可解释的多模态表征本质上依赖于揭示异构特征之间的条件依赖关系。然而，将图Lasso（GLasso）等稀疏图估计技术应用于视觉-语言领域时，严重受制于高维噪声、模态错位以及共享拓扑与类别特定拓扑的混淆。在本文中，我们提出了跨模态图Lasso（CM-GLasso）以克服这些根本性局限。通过将新颖的文本可视化策略与统一的视觉-语言编码器相结合，我们将多模态特征严格对齐到共享的潜在空间中。我们引入了一种交叉注意力蒸馏机制，将高维图像块浓缩为显式的语义节点，从而自然地提取空间感知的跨模态先验。此外，我们将定制的GLasso估计与共-特异结构学习（CSSL）统一到……

    arXiv:2604.03953v2 Announce Type: replace-cross  Abstract: Learning interpretable multimodal representations inherently relies on uncovering the conditional dependencies between heterogeneous features. However, sparse graph estimation techniques, such as Graphical Lasso (GLasso), to visual-linguistic domains is severely bottlenecked by high-dimensional noise, modality misalignment, and the confounding of shared versus category-specific topologies. In this paper, we propose Cross-Modal Graphical Lasso (CM-GLasso) that overcomes these fundamental limitations. By coupling a novel text-visualization strategy with a unified vision-language encoder, we strictly align multimodal features into a shared latent space. We introduce a cross-attention distillation mechanism that condenses high-dimensional patches into explicit semantic nodes, naturally extracting spatial-aware cross-modal priors. Furthermore, we unify tailored GLasso estimation and Common-Specific Structure Learning (CSSL) into a j
    
[^401]: 从独立到关联扩散：基于概率计算机的广义生成建模

    From Independent to Correlated Diffusion: Generalized Generative Modeling with Probabilistic Computers

    [https://arxiv.org/abs/2603.27996](https://arxiv.org/abs/2603.27996)

    本文提出了一种广义扩散框架，用融入Ising耦合结构的MCMC动力学取代独立噪声注入来利用空间关联性，且该框架可自然映射到概率计算机上实现。

    

    扩散模型已成为深度学习中生成任务的强大框架。它们将生成建模分解为两个计算基元：确定性神经网络评估和随机采样。当前的实现通常将大部分计算放在神经网络中，但扩散作为一个框架，实际上允许对随机转移核进行更广泛的选择。本文通过用融入已知相互作用结构的马尔可夫链蒙特卡洛（MCMC）动力学取代独立噪声注入，对随机采样组件进行了推广。当耦合系数设置为零时，标准独立扩散可作为特例恢复。通过将Ising耦合显式纳入扩散动力学，加噪和去噪过程能够利用目标系统所特有的空间关联性。由此产生的框架可自然地映射到概率计算机（p-computers）上构建。

    arXiv:2603.27996v3 Announce Type: replace  Abstract: Diffusion models have emerged as a powerful framework for generative tasks in deep learning. They decompose generative modeling into two computational primitives: deterministic neural-network evaluation and stochastic sampling. Current implementations usually place most computation in the neural network, but diffusion as a framework allows a broader range of choices for the stochastic transition kernel. Here, we generalize the stochastic sampling component by replacing independent noise injection with Markov chain Monte Carlo (MCMC) dynamics that incorporate known interaction structure. Standard independent diffusion is recovered as a special case when couplings are set to zero. By explicitly incorporating Ising couplings into the diffusion dynamics, the noising and denoising processes exploit spatial correlations representative of the target system. The resulting framework maps naturally onto probabilistic computers (p-computers) bu
    
[^402]: 关于高效全局优化算法累积遗憾的研究

    On the Cumulative Regret of Efficient Global Optimization

    [https://arxiv.org/abs/2603.25311](https://arxiv.org/abs/2603.25311)

    本文首次揭示了经典EGO算法在RKHS设定下可产生线性累积遗憾（非无遗憾算法），而实践中常用的带正块参数的EGO则具有次线性累积遗憾，是无遗憾算法。

    

    高效全局优化（EGO）是目前应用最广泛的无噪声贝叶斯优化算法之一，它将高斯过程（GP）代理模型与期望改进（EI）采集函数相结合。尽管EGO广受欢迎，其累积遗憾行为尚未被完全理解。在实践中，EGO通常会在高斯过程协方差矩阵中添加一个小的正块参数（或抖动项）以提高数值稳定性。本文为EGO建立了两个累积遗憾结果。第一，我们证明在标准的频率学派RKHS设定下，经典EGO可能产生线性累积遗憾，因此并非无遗憾算法。为证明这一结果，我们构建了一个以Matérn（ν = 2.5）RKHS函数为目标的一维反例，并用全局最小值点初始化经典EGO。第二，我们证明带正块参数的EGO具有次线性累积遗憾，因此在广泛的……（摘要截断）

    arXiv:2603.25311v2 Announce Type: replace-cross  Abstract: Efficient global optimization (EGO) is one of the most widely used noise-free Bayesian optimization algorithms, combining a Gaussian process (GP) surrogate with the expected improvement (EI) acquisition function. Despite its popularity, the cumulative regret behavior of EGO has not been fully understood. In practice, EGO is commonly implemented with a small positive nugget (or jitter) added to the GP covariance matrix to improve its numerical stability. We establish two cumulative regret results for EGO. First, we show that under a standard frequentist RKHS setting, classic EGO can incur linear cumulative regret and thus is not a no-regret algorithm. To prove this result, we construct a one-dimensional counterexample with a Mat\'ern ({\nu} = 2.5) RKHS objective and initialize classic EGO with the global minimizer. Second, we show that EGO with a positive nugget has sublinear cumulative regret and is therefore no-regret for wide
    
[^403]: 共形预测与场景优化的桥接：被舍弃的约束与模块化风险分配

    Conformal prediction and scenario optimization bridge: Discarded constraints and modular risk allocation

    [https://arxiv.org/abs/2603.19396](https://arxiv.org/abs/2603.19396)

    本文将共形预测与场景优化之间的桥接扩展到“采样-舍弃”类场景算法，证明当最终决策由保留约束的稳定子集决定时，经典平均违反律可由可交换性直接推导且被舍弃样本可作为可容许例外，并对一类非凸区间覆盖场景程序给出可任意倍数更尖锐的稳定性界。

    

    场景优化与共形预测有着共同的目标，即将有限样本转化为安全裕度。然而，术语上的差异常常掩盖了二者各自保证之间的联系。O'Sullivan 等人（2025）近期提出的共形/场景桥接在两个方向上将这两种框架联系起来。我们将其正向方向——即通过共形（可交换性）论证恢复场景保证——扩展到可行的“采样-舍弃”类场景算法：若最终决策由保留的采样约束的某个稳定子集决定，则经典的平均违反律可以通过基于可交换性的推导直接得出，其中被舍弃的样本表现为可容许的例外。我们进一步展示了一类非凸的区间覆盖场景程序，对于这类程序，基于稳定性的界比任何需要重构决策的界都要尖锐，且可以相差任意大的倍数。

    arXiv:2603.19396v2 Announce Type: replace-cross  Abstract: Scenario optimization and conformal prediction share a common goal, that is, turning finite samples into safety margins. Yet, different terminology often obscures the connection between their respective guarantees. The recent conformal/scenario bridge of O'Sullivan et al. (2025) links the two frameworks in both directions. We extend its forward direction, which recovers scenario guarantees through conformal (exchangeability) arguments, to feasible sample-and-discard scenario algorithms: if the final decision is determined by a stable subset of the retained sampled constraints, the classical mean violation law admits a direct exchangeability-based derivation, in which discarded samples appear as admissible exceptions. We further exhibit a class of non-convex interval-covering scenario programs for which the stability-based bound is sharper, by an arbitrarily large factor, than any bound requiring reconstruction of the decision f
    
[^404]: 超越样本复制：扩散模型中的结构化记忆

    Beyond Sample Copying: Structural Memorization in Diffusion Models

    [https://arxiv.org/abs/2603.13419](https://arxiv.org/abs/2603.13419)

    该论文揭示了扩散模型会逐步过拟合去噪训练目标，而模型误差恰好抑制了对训练点的精确记忆，使去噪流场保持平滑，正是这种相互作用诱导了扩散模型的泛化能力。

    

    扩散模型在实践中具有良好的泛化能力。然而矛盾的是，一个最优的扩散模型会完全记住训练数据，因而无法泛化，这引出了一个问题：是什么促使真实的扩散模型产生泛化？我们证明，扩散模型会逐渐对去噪训练目标过拟合，从而在中度噪声水平上造成验证性能与训练性能之间的泛化差距。在一个具有可控去噪误差、完全可解析的二维玩具模型中，我们将这一差距归因于模型误差与数据分布支撑密度之间的相互作用。最优的去噪流场会急剧地局域化在各个训练点周围，而模型误差则抑制了对训练点的精确复现，从而产生平滑且具有泛化能力的流场。最后，我们研究了训练时的过拟合如何在推理轨迹中表现出来，发现由中间轨迹作出的预测……（摘要在此处截断）

    arXiv:2603.13419v3 Announce Type: replace  Abstract: Diffusion models generalize well in practice. Paradoxically, an optimal diffusion model fully memorizes the training data and therefore fails to generalize, raising the question of what induces generalization in a real diffusion model. We show that diffusion models progressively overfit the denoising training objective, creating a generalization gap between validation and training performance at intermediate noise levels. In a fully analytic 2D toy model with a controlled denoising error, we trace this gap to the interaction between model error and the density of the data distribution's support. The optimal denoising flow field localizes sharply around individual training points, whereas model error suppresses exact recall of training points, yielding a smooth, generalizing flow field. Finally, we examine how training-time overfitting manifests along inference trajectories. We find that predictions made from intermediate trajectory s
    
[^405]: SCOPE：面向长尾联邦学习的可扩展免训练语义核心集选择

    SCOPE: Scalable Training-Free Semantic Coreset Selection for Long-Tailed Federated Learning

    [https://arxiv.org/abs/2603.12976](https://arxiv.org/abs/2603.12976)

    SCOPE提出了一种免训练的联邦核心集选择框架，各客户端仅用冻结的轻量视觉-语言模型对样本评分一次并上传每类标量统计量，服务器据此构建全局类别画像，从而为长尾非独立同分布数据提供可扩展、无需GPU训练的核心集选择方案。

    

    科学发现日益依赖于对高分辨率仪器数据的联邦学习，而这些数据呈现出强烈的非独立同分布和长尾分布特性。核心集选择可以缩短训练时间，但现有的联邦核心集方法要么使用忽略全局类别分布的局部启发式方法进行剪枝，要么先在每个客户端训练一个预热模型并上传其特征的类别质心。这使得核心集选择成为一个分布式瓶颈：在每个客户端消耗GPU时间，随模型规模和客户端数量的增长而扩展，并且必须针对每种架构重复进行。我们提出了SCOPE（基于正交投影嵌入的语义核心集），这是一个面向长尾数据的可扩展、免训练的联邦核心集选择框架。每个客户端使用一个冻结的紧凑视觉-语言模型对其样本进行一次性评分，并上传每类的标量统计信息。服务器将这些信息合并为全局类别画像，从而……

    arXiv:2603.12976v2 Announce Type: replace  Abstract: Scientific discovery increasingly relies on federated learning over data from high-resolution instruments, and these data are strongly non-IID and long-tailed. Coreset selection could shorten training, but existing federated coreset methods either prune with local heuristics that ignore the global class distribution, or first train a warm-up model at every client and upload class centroids of its features. This makes coreset selection a distributed bottleneck that consumes GPU time at every client, grows with the model and the number of clients, and must be repeated for every architecture. We introduce SCOPE, named for Semantic Coreset using Orthogonal Projection Embeddings, a scalable, training-free federated coreset framework for long-tailed data. Each client scores its samples once with a frozen, compact vision-language model and uploads scalar statistics per class. The server merges these into a global class profile, which lets e
    
[^406]: DARC：通过风险约束解码实现分歧感知的对齐

    DARC: Disagreement-Aware Alignment via Risk-Constrained Decoding

    [https://arxiv.org/abs/2603.08145](https://arxiv.org/abs/2603.08145)

    提出无需重新训练的推理时方法 DARC，通过 KL 鲁棒的熵风险约束解码对候选响应重排序，以应对人类偏好分歧并支持显式风险预算控制。

    

    基于偏好的对齐方法（如 RLHF、DPO）通常优化单一标量目标，隐式地对异构的人类偏好进行平均。在实践中，标注者与用户群体之间的系统性分歧使得均值奖励最大化变得脆弱，且容易受到代理过度优化的影响。我们提出了分歧感知的风险约束解码对齐方法 DARC，这是一种无需重新训练的推理时方法，它将响应选择构建为分布鲁棒、风险敏感的决策问题。给定多个偏好样本或可扩展的分歧代理指标，DARC 通过最大化 KL 鲁棒（熵式）满意度目标对候选响应进行重排序，并提供简单的部署控制手段，可对相对于均值的熵风险溢价进行封顶或惩罚，从而在不重新训练的情况下实现显式的风险预算。我们提供了理论刻画，将该解码规则与有原则的悲观主义及 K 相关性质联系起来（摘要原文在此处截断）。

    arXiv:2603.08145v3 Announce Type: replace-cross  Abstract: Preference-based alignment methods (e.g., RLHF, DPO) typically optimize a single scalar objective, implicitly averaging over heterogeneous human preferences. In practice, systematic annotator and user-group disagreement makes mean-reward maximization brittle and susceptible to proxy over-optimization. We propose **Disagreement-Aware Alignment via Risk-Constrained Decoding (DARC)**, a retraining-free inference-time method that frames response selection as distributionally robust, risk-sensitive decision making. Given multiple preference samples or scalable disagreement proxies, DARC reranks candidates by maximizing a *KL-robust (entropic)* satisfaction objective, and provides simple deployment controls that cap or penalize the corresponding entropic risk premium relative to the mean, enabling explicit risk budgets without retraining. We provide theoretical characterization linking this decoding rule to principled pessimism and K
    
[^407]: XGB-DDPM：面向CPU可扩展扩散模型的噪声刷新梯度提升方法

    XGB-DDPM: Noise-Refreshed Gradient Boosting for Scalable Diffusion on the CPU

    [https://arxiv.org/abs/2603.06904](https://arxiv.org/abs/2603.06904)

    提出XGB-DDPM，通过在梯度提升各轮间刷新噪声实现来估计扩散损失，使基于GBDT的表格扩散模型能在CPU上高效训练并扩展到远大于以往方法的数据集，同时保持与神经扩散模型相当的生成保真度。

    

    我们提出了一种通过在梯度提升的各轮之间刷新噪声实现来优化随机去噪目标的梯度提升决策树（GBDT）方法。以往的工作依赖于在多次噪声实现上扩展训练数据，这会带来极高的内存和运行时间开销，尤其对于本已庞大的数据集而言更是如此。我们在XGBoost的一个分支中实现了该方法，并用它构建了XGB-DDPM：一种DDPM风格的表格数据扩散模型，结合高斯扩散和多项式扩散来处理数值特征与类别特征，并通过XGBoost回归器和分类器对其进行去噪。在这里，XGBoost利用逐轮噪声刷新机制来估计扩散损失。我们证明了XGB-DDPM的训练效率更高，并且与以往通过扩展训练数据来估计扩散损失的基于GBDT的扩散模型相比，能够扩展到规模大得多的数据集。此外，我们还证明了XGB-DDPM在生成保真度上与神经表格扩散模型相当。

    arXiv:2603.06904v2 Announce Type: replace  Abstract: We present a method to optimize stochastic denoising objectives with Gradient-Boosted Decision Trees (GBDTs) by refreshing noise realizations across boosting rounds. Previous efforts relied on expanding the training data over many noise realizations, incurring extreme memory and runtime costs, especially for already-large datasets. We implement this method in an XGBoost fork and use it to construct XGB-DDPM: a DDPM-style tabular diffusion model combining Gaussian and multinomial diffusion for numerical and categorical features, which are denoised by XGBoost regressors and classifiers. Here, XGBoost leverages the round-wise noise refresh to estimate the diffusion loss. We show that XGB-DDPM can be trained more efficiently and scales to much larger datasets than previous GBDT-based diffusion models which expand the training data to estimate the diffusion loss. Additionally, we show that XGB-DDPM achieves similar fidelity to neural tabu
    
[^408]: 从基线到传输测地线：基于最优生成流的公理化归因

    From Baselines to Transport Geodesics: Axiomatic Attribution via Optimal Generative Flows

    [https://arxiv.org/abs/2603.05093](https://arxiv.org/abs/2603.05093)

    该论文将特征归因中的路径模糊性建模为分布层面的最优传输问题，证明固定路径下 Aumann-Shapley 线积分是满足公理的唯一归因规则，并通过最小化动能作用量选取最优生成流，提出基于传输测地线的公理化归因方法。

    

    特征归因方法常常隐藏着一个关键的建模选择：它们沿着一条从参考状态到输入的反事实路径来解释预测。不同的基线、插值方式和生成轨迹定义了不同的路径，因此可能产生不同的解释。我们将这种路径模糊性作为一个建模问题来研究。我们的核心问题是：归因路径能否通过分布层面的传输过程来选择，而不是依赖人工设计的插值或被解释模型的敏感性几何结构。我们将归因分解为固定路径下的信用分配和路径选择两个部分。对于固定路径，我们证明在固定路径公理和坐标迹可分性条件下，Aumann-Shapley 线积分是唯一的归因规则。对于路径选择，我们在将参考分布传输到数据分布的流上最小化动能作用量，从而得到传输测地线归因。

    arXiv:2603.05093v4 Announce Type: replace-cross  Abstract: Feature attributions often hide a critical modeling choice: they explain a prediction along a counterfactual path from a reference state to an input. Different baselines, interpolations, and generative trajectories define different paths and can therefore produce different explanations. We study this path ambiguity as a modeling problem. Our central question is whether the path can be chosen by a distribution-level transport process, rather than by a hand-designed interpolation or by the sensitivity geometry of the model being explained. We separate attribution into fixed-path credit allocation and path selection. For a fixed path, we prove that the Aumann-Shapley line integral is the unique attribution rule under fixed-path axioms and coordinate-trace separability. For path selection, we minimize kinetic action over flows that transport a reference distribution to the data distribution, yielding a transport-geodesic attributio
    
[^409]: 面向Kolmogorov-Arnold网络的多层次训练

    Multilevel Training for Kolmogorov Arnold Networks

    [https://arxiv.org/abs/2603.04827](https://arxiv.org/abs/2603.04827)

    本文通过线性基变换建立了样条基KAN与幂ReLU激活多通道MLP之间的等价性，并据此提出基于样条节点均匀细化的多层次训练方法，从而显著加速KAN的训练。

    

    加速常见神经网络架构的训练之所以在算法上困难，是因为这类网络固有的函数复合缺乏可保证的结构。与多层感知机（MLP）相比，Kolmogorov-Arnold网络（KAN）通过在指定基中展开学习到的激活函数而提供了更多的结构。本文利用这一结构来开发实用的算法与理论洞见，通过KAN的多层次训练实现训练加速。为此，我们首先通过线性基变换，建立了具有样条基函数的KAN与具有幂ReLU激活的多通道MLP之间的等价关系。随后，我们分析了这种基变换如何影响基于梯度的优化相对于样条节点的几何性质。KAN的基变换启发了一种多层次训练方法，其中我们训练一系列通过样条节点的均匀细化而自然定义的KAN（原文摘要在此处截断）。

    arXiv:2603.04827v2 Announce Type: replace-cross  Abstract: Algorithmic speedup of training common neural architectures is made difficult by the lack of structure guaranteed by the function compositions inherent to such networks. In contrast to multilayer perceptrons (MLPs), Kolmogorov-Arnold networks (KANs) provide more structure by expanding learned activations in a specified basis. This paper exploits this structure to develop practical algorithms and theoretical insights, yielding training speedup via multilevel training for KANs. To do so, we first establish an equivalence between KANs with spline basis functions and multichannel MLPs with power ReLU activations through a linear change of basis. We then analyze how this change of basis affects the geometry of gradient-based optimization with respect to spline knots. The KANs change-of-basis motivates a multilevel training approach, where we train a sequence of KANs naturally defined through a uniform refinement of spline knots with
    
[^410]: 异构智能体协同强化学习

    Heterogeneous Agent Collaborative Reinforcement Learning

    [https://arxiv.org/abs/2603.02604](https://arxiv.org/abs/2603.02604)

    提出新的RLVR问题HACRL及协同算法HACPO，使异构智能体在训练中共享经验证的轨迹以实现双向互学习、推理时独立运行，从而最大化样本利用率与跨智能体知识传递。

    

    我们提出了异构智能体协同强化学习，这是一个新的可验证奖励强化学习（RLVR）问题，旨在解决孤立多智能体在线策略优化的低效问题。HACRL 实现了协作优化与独立执行的结合：异构智能体在训练期间共享经验证的轨迹以相互提升，同时在推理阶段独立运行。与基于 LLM 的多智能体强化学习（MARL）不同，HACRL 不需要协调部署；与在线/离线策略蒸馏不同，它实现的是异构智能体之间的双向互学习，而非单向的同构教师到学生的知识传递。基于这一问题，我们提出了 HACPO，一种协同强化学习算法，能够进行有原则的轨迹共享，以最大化样本利用率和跨智能体的知识传递。为了缓解能力差异和策略分布（原文摘要在此处被截断）

    arXiv:2603.02604v3 Announce Type: replace  Abstract: We introduce Heterogeneous Agent Collaborative Reinforcement Learning (HACRL), a new Reinforcement Learning from Verifiable Reward (RLVR) problem that addresses the inefficiencies of isolated multi-agent on-policy optimization. HACRL enables collaborative optimization with independent execution: heterogeneous agents share verified rollouts during training to mutually improve, while operating independently at inference time. Unlike LLM-based multi-agent reinforcement learning (MARL), HACRL does not require coordinated deployment, and unlike on-/off-policy distillation, it enables bidirectional mutual learning among heterogeneous agents rather than one-directional homogeneous teacher-to-student transfer. Building on this problem, we propose HACPO, a collaborative RL algorithm that enables principled rollout sharing to maximize sample utilization and cross-agent knowledge transfer. To mitigate capability discrepancies and policy distrib
    
[^411]: MINAR：神经算法推理的机制可解释性

    MINAR: Mechanistic Interpretability for Neural Algorithmic Reasoning

    [https://arxiv.org/abs/2602.21442](https://arxiv.org/abs/2602.21442)

    该论文首次将机制可解释性中的电路发现技术应用于神经算法推理领域，揭示了算法推理GNN训练过程中电路的形成与剪枝机制、多任务间的电路组件复用现象，并展示了电路发现在模型编辑中的应用潜力。

    

    近年来兴起的神经算法推理（NAR）领域研究图神经网络（GNN）模拟经典算法（如Bellman-Ford算法）的能力，这种现象被称为“算法对齐”。与此同时，大语言模型（LLM）的最新进展催生了“机制可解释性”的研究，其目标是识别执行特定计算的细粒度模型组件，如“电路”。在这项工作中，我们通过三个案例研究展示了电路发现技术在神经算法推理中的潜力，重点关注算法推理GNN中的神经元级电路。我们的研究为训练过程中电路的形成与剪枝机制提供了新的见解，同时也深入揭示了并行执行多任务的GNN如何在相关任务间复用电路组件。我们还展示了电路发现在模型编辑方面的应用潜力。

    arXiv:2602.21442v2 Announce Type: replace-cross  Abstract: The recent field of \emph{neural algorithmic reasoning} (NAR) studies the ability of graph neural networks (GNNs) to emulate classical algorithms like Bellman-Ford, a phenomenon known as \emph{algorithmic alignment}. At the same time, recent advances in large language models (LLMs) have spawned the study of \emph{mechanistic interpretability}, which aims to identify granular model components like \emph{circuits} that perform specific computations. In this work, we demonstrate the potential of circuit discovery techniques in NAR through three case studies, focusing on neuron-level circuits from algorithmic reasoning GNNs. Our study sheds new light on the process of circuit formation and pruning during training, as well as giving new insight into how GNNs trained to perform multiple tasks in parallel reuse circuit components for related tasks. We also demonstrate the potential of circuit discovery in model editing. Our GNN circui
    
[^412]: 对齐崩塌的几何学：微调何时破坏安全性

    The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety

    [https://arxiv.org/abs/2602.15799](https://arxiv.org/abs/2602.15799)

    该论文提出了基于参数空间轨迹几何的局部框架，并形式化了对齐不稳定性条件（AIC），从理论上解释了为何在良性数据上微调已对齐的语言模型仍会破坏安全防护，为预测和预防对齐崩塌提供了原则性工具。

    

    在良性任务（例如数学辅导）上对已对齐的语言模型进行微调，即使训练数据中不包含任何有害内容，也可能削弱安全防护机制。尽管机制性研究方法已经揭示了模型权重中对齐所在的位置，但它们本身并未提供一个通用的形式化框架来推导微调何时会削弱对齐的保证——这使得该领域缺乏用于预测或预防对齐崩塌的原则性工具。我们开发了一个基于参数空间轨迹几何的局部框架，用以研究微调过程中的对齐脆弱性。虽然一阶分析表明正交更新是安全的，但微调损失的曲率可能加速轨迹进入对齐敏感的方向。我们将框架中的一个构造形式化为“对齐不稳定性条件”（AIC），即三个几何性质——当它们存在时，足以保证对齐的退化。（原文摘要在此处截断）

    arXiv:2602.15799v2 Announce Type: replace-cross  Abstract: Fine-tuning aligned language models on benign tasks (e.g. math tutoring) can degrade safety guardrails, even when training data contains no harmful content. While mechanistic approaches have shed light on where alignment resides in model weights, they do not by themselves provide a general formal framework for deriving guarantees about when fine-tuning degrades it---leaving the field without principled tools for predicting or preventing alignment collapse. We develop a local framework based on the geometry of parameter-space trajectories to study alignment fragility during fine-tuning. While first-order analysis suggests orthogonal updates are safe, the curvature of the fine-tuning loss can accelerate the trajectory into alignment-sensitive directions. We formalize a construct of our framework as the Alignment Instability Condition (AIC), three geometric properties that, when present, are sufficient to guarantee degradation. Ou
    
[^413]: 基于核方法的量子储备池计算机测量算子优化

    Kernel-based optimization of measurement operators for quantum reservoir computers

    [https://arxiv.org/abs/2602.14677](https://arxiv.org/abs/2602.14677)

    该论文提出在核岭回归框架下训练量子储备池计算机，通过推导历史空间上最优读出可观测量的Hilbert–Schmidt核表示来获得使预测误差最小化的最优测量算子，从而将监督量子模型的核方法视角扩展到递归型QRCs，并在大量子比特情形下有望比传统训练方法更高效。

    

    arXiv:2602.14677v3 公告类型：交叉替换。摘要：寻找最优测量算子对于量子储备池计算机（QRCs）的性能至关重要，因为QRCs采用固定的量子特征映射。我们在核岭回归的框架下对无状态（量子极限学习机，QELMs）和有状态（依赖记忆）的QRCs的训练进行了形式化表述。通过在历史空间上推导最优读出可观测量的Hilbert–Schmidt核表示，我们将监督量子模型的核视角扩展到了递归型QRCs。该方法能够给出一个最优测量算子，它在给定储备池和训练数据集的情况下使预测误差最小化。对于大量子比特的情形，该方法可能比传统的QRC训练更加高效。我们讨论了实用的实现策略，包括泡利基分解和算子对角化，以使最优可观测量适应硬件约束。为展示该方法的有效性……（摘要在此处截断）

    arXiv:2602.14677v3 Announce Type: replace-cross  Abstract: Finding optimal measurement operators is crucial for the performance of quantum reservoir computers (QRCs), since they employ a fixed quantum feature map. We formulate the training of both stateless (quantum extreme learning machines, QELMs) and stateful (memory-dependent) QRCs in the framework of kernel ridge regression. We thus extend the kernel viewpoint of supervised quantum models to recurrent QRCs by deriving a Hilbert--Schmidt kernel representation of the optimal readout observable on history space. This approach renders an optimal measurement operator that minimizes prediction error for a given reservoir and training dataset. For large qubit numbers, this method can be more efficient than the conventional training of QRCs. We discuss practical implementation strategies, including Pauli basis decomposition and operator diagonalization, to adapt the optimal observable to hardware constraints. To demonstrate the effectiven
    
[^414]: 面向离线强化学习的不确定性感知量化潜空间表示

    Uncertainty-Aware Quantized Latent Space Representation for Offline Reinforcement Learning

    [https://arxiv.org/abs/2602.07889](https://arxiv.org/abs/2602.07889)

    本文提出一种基于多码本VQ-VAE的不确定性感知量化潜空间表示方法，通过将连续状态-动作对映射到量化潜空间进行不确定性估计，并以悲观正则化项的形式有效缓解离线强化学习中的Q值过高估计问题，同时避免了传统近似方法估计不准、计算开销大和信息丢失的缺陷。

    

    由分布外（OOD）状态-动作对引起的过高估计是离线强化学习（RL）中的一大挑战。现有方法通常通过估计状态-动作对的不确定性来惩罚被过高估计的Q值，但它们严重依赖连续空间中基于近似的策略，这往往导致估计不准确、计算开销高，以及近似过程中的信息丢失问题。本文提出了一种新颖的面向离线强化学习的不确定性感知量化潜空间表示方法。我们首先基于多码本向量量化变分自编码器（VQ-VAE）构建量化潜空间，并将连续的状态-动作对映射到该量化潜空间中进行不确定性估计。随后，将估计结果作为悲观正则化项纳入价值学习目标中，以处理过高估计问题。

    arXiv:2602.07889v2 Announce Type: replace  Abstract: Overestimation caused by out-of-distribution (OOD) stateaction pairs is a major challenge in offline reinforcement learning (RL). Existing methods often handle this issue by estimating the uncertainty of state-action pairs to punish the overestimated Q value, but they heavily rely on approximation-based strategies in continuous spaces, which often suffer from inaccurate estimation and high computational overhead, as well as the issue of information loss in the approximation process. In this paper, we propose a novel uncertainty-aware quantized latent space representation method for offline RL. We first construct a quantized latent space based on a multi-codebook Vector Quantized Variational Autoencoder (VQ-VAE), and continuous state-action pairs are mapped into the quantized latent space for uncertainty estimation. The estimated result is then incorporated into the value-learning objective as a pessimistic regularization termto handl
    
[^415]: FaceDefense：基于保护约束 $\mathcal{W}^+$ 重组织的无诱饵扩散模型人脸交换主动防御

    FaceDefense: Decoy-Free Proactive Defense Against Diffusion-Based Face Swapping via Protection-Constrained $\mathcal{W}^+$ Reorganization

    [https://arxiv.org/abs/2601.22744](https://arxiv.org/abs/2601.22744)

    提出 FaceDefense，一种无需诱饵、无需训练防御模型的主动防御方法，通过保护约束的 $\mathcal{W}^+$ 重组织（PCWR）在 $\mathcal{W}^+$ 空间中重组身份敏感特征，有效对抗基于扩散模型的人脸换脸攻击，同时保持所发布图像的源身份不被改变。

    

    基于扩散模型的人脸换脸技术能够在未经授权的合成媒体中再现个人身份，这推动了在面部图像发布之前对其进行保护的主动防御方法的研究。现有方法通常从替代人脸换脸流水线中获取引导，将保护引导至辅助身份或特征库，或者需要训练专门的防御模型。这类依赖可能限制跨模型迁移能力、改变所发布图像的源身份，并带来额外的训练与隐私成本。我们提出 FaceDefense，这是一种无诱饵的主动防御方法，无需训练防御模型，并遵循“攻击—重组—精炼”的轨迹。首先，来自异构身份编码器的优化目标与单步扩散扰动共同建立强烈的身份偏移；随后，保护约束 $\mathcal{W}^+$ 重组织（PCWR）在过程中途介入，在身份敏感的面部特征之上构建由人脸先验引导的中间状态……（摘要原文在此处截断）

    arXiv:2601.22744v2 Announce Type: replace-cross  Abstract: Diffusion-based face swapping can reproduce a person's identity in unauthorized synthetic media, motivating proactive defenses that protect facial images before release. Existing methods often derive guidance from a surrogate face-swapping pipeline, steer protection toward auxiliary identities or feature galleries, or train a dedicated defense model. Such dependencies can constrain cross-model transfer, alter the released source identity, and introduce additional training and privacy costs. We propose FaceDefense, a decoy-free proactive defense that requires no defense-model training and follows an attack--reorganize--refine trajectory. Objectives from heterogeneous identity encoders and single-step diffusion disruption first establish a strong identity displacement. Protection-Constrained $\mathcal W^+$ Reorganization (PCWR) is then inserted midway to construct a face-prior-guided intermediate state over identity-sensitive fac
    
[^416]: FIT 遗忘框架：面向大语言模型的鲁棒持续机器遗忘

    FIT to Forget: Robust Continual Unlearning for Large Language Models

    [https://arxiv.org/abs/2601.21682](https://arxiv.org/abs/2601.21682)

    该论文提出 FIT 持续遗忘框架，通过冗余过滤、重要性感知的自适应算法选择和针对性的层归因，实现大语言模型在大批量持续遗忘请求下的稳定遗忘，并引入覆盖个人信息、版权和有害内容的 PCH 统一基准以及遗忘度/保留效用两个对称指标来量化遗忘与效用之间的权衡。

    

    大语言模型（LLMs）可能会记住隐私敏感、受版权保护或有害的内容，因此需要在训练后消除这些内容的影响。现有的多数遗忘方法都假设“单次”遗忘的设定，然而删除请求是“持续”到达的，反复应用这些方法会导致严重的效用退化和灾难性遗忘。我们提出了 FIT，一个面向高容量持续遗忘的框架，它通过冗余过滤、重要性感知的自适应算法选择以及针对性的层归因来稳定序列化更新。我们还引入了 PCH 基准，这是一个涵盖个人信息、版权和有害内容的统一基准，并提出了两个对称的指标——遗忘度和保留效用（R.U.），用于量化遗忘与效用之间的权衡。在参数量最高达 140 亿（14B）的六个大语言模型上，FIT 保持了……（原文摘要在此处截断）

    arXiv:2601.21682v3 Announce Type: replace-cross  Abstract: Large language models (LLMs) can memorize privacy-sensitive, copyrighted, or harmful content, creating a need to remove its influence after training. Most unlearning methods assume a \emph{single-shot} setting, yet deletion requests arrive \emph{continually}, and applying these methods repeatedly can lead to severe utility degradation and catastrophic forgetting. We propose \fit, a framework for high-volume continual unlearning that stabilizes sequential updates through redundancy \underline{F}iltering, \underline{I}mportance-aware adaptive algorithm selection, and \underline{T}argeted layer attribution. We also introduce \textbf{PCH}, a unified benchmark spanning \textbf{P}ersonal information, \textbf{C}opyright, and \textbf{H}armful content, alongside two symmetric metrics, Forget Degree (F.D.) and Retain Utility (R.U.), that quantify forgetting-utility trade-offs. Across \rev{six} LLMs with up to 14B parameters, \fit maintai
    
[^417]: 重新思考LLM驱动的启发式设计：通过动态感知优化生成高效且专用的求解器

    Rethinking LLM-Driven Heuristic Design: Generating Efficient and Specialized Solvers via Dynamics-Aware Optimization

    [https://arxiv.org/abs/2601.20868](https://arxiv.org/abs/2601.20868)

    该论文提出DASH框架，通过收敛感知指标共同优化求解器的搜索机制和运行时调度，解决了现有LLM驱动启发式设计中仅端点评估和高适应成本两大局限，从而生成高效且针对异构实例组专用的组合优化求解器。

    

    大型语言模型（LLM）通过自动化启发式生成推动了组合优化领域的发展。这种LLM驱动的启发式设计（LHD）过程不再依赖人工设计，而是利用LLM迭代地生成和改进求解器以实现高性能。然而，现有的LHD框架面临两个关键限制：（1）仅端点评估，即仅根据最终与参考解的差距对求解器进行排名，忽略了收敛过程和运行时效率；（2）高昂的适应成本，即分布偏移使得需要重新适应才能针对异构实例组生成专用求解器。为了解决这些问题，我们提出了动态感知求解器启发式（DASH），这是一个在收敛感知指标的引导下共同优化求解器搜索机制和运行时调度的框架，从而识别出高效且高性能的求解器。此外，为了减轻昂贵的（摘要在此处被截断）

    arXiv:2601.20868v3 Announce Type: replace-cross  Abstract: Large Language Models (LLMs) have advanced the field of Combinatorial Optimization through automated heuristic generation. Instead of relying on manual design, this LLM-Driven Heuristic Design (LHD) process leverages LLMs to iteratively generate and refine solvers to achieve high performance. However, existing LHD frameworks face two critical limitations: (1) Endpoint-only evaluation, which ranks solvers solely by final gap to a reference solution, ignoring the convergence process and runtime efficiency; (2) High adaptation costs, where distribution shifts necessitate re-adaptation to generate specialized solvers for heterogeneous instance groups. To address these issues, we propose Dynamics-Aware Solver Heuristics (DASH), a framework that co-optimizes solver search mechanisms and runtime schedules guided by a convergence-aware metric, thereby identifying efficient and high-performance solvers. Furthermore, to mitigate expensiv
    
[^418]: TimeART：通过工具增强实现智能体化的时间序列推理

    TimeART: Towards Agentic Time Series Reasoning via Tool-Augmentation

    [https://arxiv.org/abs/2601.13653](https://arxiv.org/abs/2601.13653)

    TimeART是一个融合大语言模型推理能力与外部工具调用能力的智能体框架，能够作为全自动数据科学家完成时间序列问答任务，并通过TimeToolBench专家轨迹数据集和四阶段自我反思训练策略有效提升了模型的工具使用与泛化能力。

    

    时间序列数据广泛存在于现实世界的物理信息系统中。尽管对时间序列数据的分析和解读能够带来重大价值，例如灾害预测和金融风险控制，但目前的工作流程主要依赖人类数据科学家，这需要高昂的人力成本且缺乏自动化。为解决这一问题，我们提出了TimeART，这是一个融合强大开箱即用工具的分析能力与大语言模型（LLM）推理能力的框架，可作为时间序列问答（TSQA）的全自主智能体数据科学家。为了教会基于LLM的时间序列推理模型策略性地使用工具，我们还收集了一个包含10万条专家轨迹的语料库，称为TimeToolBench。为进一步增强时间序列推理模型的泛化能力，我们随后设计了一个四阶段训练策略，通过让模型从自身早期经验和自我反思中学习来提升其能力。实验中，我们训练了一个8B规模的时间序列推理模型……

    arXiv:2601.13653v3 Announce Type: replace  Abstract: Time series data widely exist in real-world cyber-physical systems. Though analyzing and interpreting them contributes to significant values, e.g, disaster prediction and financial risk control, current workflows mainly rely on human data scientists, which requires significant labor costs and lacks automation. To tackle this, we introduce TimeART, a framework fusing the analytical capability of strong out-of-the-box tools and the reasoning capability of Large Language Models (LLMs), which serves as a fully agentic data scientist for Time Series Question Answering (TSQA). To teach the LLM-based Time Series Reasoning Models (TSRMs) strategic tool-use, we also collect a 100k expert trajectory corpus called TimeToolBench. To enhance TSRMs' generalization capability, we then devise a four-stage training strategy, which boosts TSRMs through learning from their own early experiences and self-reflections. Experimentally, we train an 8B TSRM 
    
[^419]: FLAME：用于通用时间序列预测的流增强勒让德记忆模型

    FLAME: Flow Enhanced Legendre Memory Models for General Time Series Forecasting

    [https://arxiv.org/abs/2512.14253](https://arxiv.org/abs/2512.14253)

    FLAME是一种轻量级时间序列基础模型，通过在编解码阶段结合平移与缩放勒让德记忆变体来捕获数据归纳偏置并实现高效长程推理，并采用基于归一化流的预测头以生成式方式建模复杂分布，在多个基准测试中实现了高效且准确的通用时间序列预测。

    

    在这项工作中，我们提出了FLAME，这是一系列极其轻量且功能强大的时间序列基础模型，它通过生成式概率建模支持多种预测任务，同时确保了效率和鲁棒性。FLAME利用勒让德记忆来实现强大的泛化能力。通过在编码和解码阶段采用勒让德记忆的变体，即平移勒让德和缩放勒让德，FLAME能够有效捕获数据中固有的归纳偏置，并进行高效的长程推理。为了在保持高效的同时提高概率预测的准确性，FLAME采用了基于归一化流的预测头，该预测头能够以生成的方式对预测时域内的复杂分布进行建模。在TSFM-Bench、ProbTS和TFB三个广受认可的基准测试上进行的全面实验表明，FLAME是一款强大的开箱即用工具。

    arXiv:2512.14253v4 Announce Type: replace  Abstract: In this work, we introduce FLAME, a family of extremely lightweight and capable Time Series Foundation Models, which support versatile forecasting tasks via generative probabilistic modeling, while ensuring both efficiency and robustness. FLAME utilizes the Legendre Memory for strong generalization capabilities. By adapting variants of Legendre Memory, i.e., translated Legendre (LegT) and scaled Legendre (LegS), in the Encoding and Decoding phases, FLAME can effectively capture the inherent inductive bias within data and make efficient long-range inferences. To enhance the accuracy of probabilistic forecasting while remaining efficient, FLAME adopts a normalizing-flow-based forecasting head, which can model complex distributions over the forecasting horizon in a generative manner. Comprehensive experiments on three well-recognized benchmarks, including TSFM-Bench, ProbTS, and TFB, demonstrate that FLAME is a strong out-of-the-box too
    
[^420]: 超越检测：面向细粒度Webshell家族分类的表示学习综合基准与研究

    Beyond Detection: A Comprehensive Benchmark and Study on Representation Learning for Fine-Grained Webshell Family Classification

    [https://arxiv.org/abs/2512.05288](https://arxiv.org/abs/2512.05288)

    该论文提出了首个自动化WebShell家族分类的系统性研究与综合基准，利用基于动态函数调用轨迹的表示学习方法实现细粒度的Webshell家族识别，推动网络防御从被动检测向主动防御转变。

    

    恶意WebShell通过入侵关键数字基础设施并危及医疗、金融等领域的公共服务，构成了重大且不断演变的威胁。尽管研究界在WebShell检测（即区分恶意样本与良性样本）方面已取得重大进展，我们认为现在是时候从被动检测转向深入分析和主动防御了。一个有前景的方向是WebShell家族分类的自动化，即识别特定的恶意软件谱系，以便理解攻击者的战术并实现精准、快速的响应。然而，这一关键任务在很大程度上仍是一个未被充分探索的领域，目前依赖于缓慢的人工专家分析。为填补这一空白，我们提出了首个自动化WebShell家族分类的系统性研究。我们的方法首先提取动态函数调用轨迹以捕获……

    arXiv:2512.05288v2 Announce Type: replace-cross  Abstract: Malicious WebShells pose a significant and evolving threat by compromising critical digital infrastructures and endangering public services in sectors such as healthcare and finance. While the research community has made significant progress in WebShell detection (i.e., distinguishing malicious samples from benign ones), we argue that it is time to transition from passive detection to in-depth analysis and proactive defense. One promising direction is the automation of WebShell family classification, which involves identifying the specific malware lineage in order to understand an adversary's tactics and enable a precise, rapid response. This crucial task, however, remains a largely unexplored area that currently relies on slow, manual expert analysis. To address this gap, we present the first systematic study to automate WebShell family classification. Our method begins with extracting dynamic function call traces to capture i
    
[^421]: 基于因果不变性与反事实学习驱动的合作博弈多标签分类方法

    Causal Invariance and Counterfactual Learning Driven Cooperative Game for Multi-Label Classification

    [https://arxiv.org/abs/2512.00812](https://arxiv.org/abs/2512.00812)

    该论文提出因果合作博弈（CCG）框架，将多标签分类建模为多玩家合作博弈，融合神经结构方程模型的显式因果发现、反事实好奇心奖励与因果不变性损失，显著提升了稀有标签预测性能和整体鲁棒性。

    

    多标签分类（MLC）仍然容易受到标签不平衡、伪相关和分布偏移的影响，这些挑战对稀有标签预测尤为不利。为了解决这些局限性，我们提出了因果合作博弈（CCG）框架，该框架将多标签分类概念化为一种多玩家合作交互。CCG将基于神经结构方程模型的显式因果发现与反事实好奇心奖励统一起来，以驱动鲁棒的特征学习。此外，它引入了因果不变性损失以确保在多样化环境中的泛化能力，并辅以针对稀有标签的专门增强策略。大量的基准测试表明，CCG在稀有标签预测和整体鲁棒性方面均显著优于强大的基线方法。通过严格的消融研究和定性分析，我们验证了各组件的有效性和可解释性。

    arXiv:2512.00812v2 Announce Type: replace-cross  Abstract: Multi-label classification (MLC) remains vulnerable to label imbalance, spurious correlations, and distribution shifts, challenges that are particularly detrimental to rare label prediction. To address these limitations, we introduce the Causal Cooperative Game (CCG) framework, which conceptualizes MLC as a cooperative multi-player interaction. CCG unifies explicit causal discovery via Neural Structural Equation Models with a counterfactual curiosity reward to drive robust feature learning. Furthermore, it incorporates a causal invariance loss to ensure generalization across diverse environments, complemented by a specialized enhancement strategy for rare labels. Extensive benchmarking demonstrates that CCG substantially outperforms strong baselines in both rare label prediction and overall robustness. Through rigorous ablation studies and qualitative analysis, we validate the efficacy and interpretability of our components, un
    
[^422]: 由空间转录组学指导的多尺度组织病理学实现虚拟患者与组织表型分析

    Multiscale histopathology informed by spatial transcriptomics enables virtual patient and tissue phenotyping

    [https://arxiv.org/abs/2511.15464](https://arxiv.org/abs/2511.15464)

    论文提出SIGMMA多模态框架，通过在微观、介观、宏观三个嵌套空间尺度上对齐组织学与单细胞空间转录组学，并基于涵盖17种组织类型的1.41亿细胞数据集，实现了多尺度组织表型分析与虚拟患者建模。

    

    组织在多个空间尺度上有序组织，从细胞间接触到多细胞微环境再到解剖结构，而疾病则在这些层级上发挥作用。常规组织学能够捕获组织形态，但关键的分子状态往往在视觉上隐藏不可见，而单尺度模型要么在粗尺度上稀释稀疏的细胞相互作用，要么在细尺度上丢失解剖学背景。在此，我们提出SIGMMA，这是一个多模态框架，可在三个嵌套空间尺度上将组织学与单细胞空间转录组学对齐：在微观尺度捕获直接的细胞邻域，在介观尺度捕获多细胞微环境，在宏观尺度捕获局部组织结构。我们构建了一个配对的组织学与单细胞空间转录组学语料库，涵盖17种组织类型的健康、疾病和发育组织共1.41亿个细胞。SIGMMA在双向跨模态检索方面优于现有方法，并且（摘要在此处截断）

    arXiv:2511.15464v4 Announce Type: replace-cross  Abstract: Tissues are organized across spatial scales, from cell-to-cell contacts to multicellular niches and anatomical structures, and disease acts across these levels. Routine histology captures tissue morphology, yet decisive molecular states often remain visually hidden, while single-scale models either dilute sparse cellular interactions at coarse scales or lose anatomical context at fine scales. Here, we present SIGMMA, a multimodal framework that aligns histology with single-cell spatial transcriptomics at three nested spatial scales, capturing immediate cellular neighborhoods at the microscale, multicellular niches at the mesoscale, and local tissue architecture at the macroscale. We assembled a paired histology and single-cell spatial transcriptomics corpus of 141 million cells from healthy, diseased, and developmental tissues across 17 tissue types. SIGMMA outperforms existing methods in bidirectional cross-modal retrieval and
    
[^423]: Gen-Review：一个大规模的AI生成（及人工撰写）同行评审数据集

    Gen-Review: A Large-scale Dataset of AI-Generated (and Human-written) Peer Reviews

    [https://arxiv.org/abs/2510.21192](https://arxiv.org/abs/2510.21192)

    该论文提出了GenReview——迄今规模最大的包含大语言模型撰写评审的数据集（含8.1万条AI生成评审），旨在为研究大语言模型对科学同行评审的影响提供基础数据。

    

    大语言模型（LLM）的逐步采用将如何影响科学同行评审？这一多方面的问题对科学过程的有效性乃至诚信至关重要。近期的证据表明，大语言模型可能已经在同行评审中被默许使用，例如在2024年国际学习表征会议（ICLR）上。此外，包括ICLR'25在内的多个编辑委员会已尝试将大语言模型明确整合到同行评审之中。为了充分理解大语言模型在科学评审中部署的效用与影响，迫切需要一个全面的相关数据集。尽管此前已有一些相关研究，但这样的数据集至今仍然缺乏。我们通过提出GenReview来填补这一空白，这是迄今为止包含大语言模型撰写评审的最大数据集。我们的数据集包含81K条生成的评审……

    arXiv:2510.21192v2 Announce Type: replace  Abstract: How does the progressive embracement of Large Language Models (LLMs) affect scientific peer reviewing? This multifaceted question is fundamental to the effectiveness -- as well as to the integrity -- of the scientific process. Recent evidence suggests that LLMs may have already been tacitly used in peer reviewing, e.g., at the 2024 International Conference of Learning Representations (ICLR). Furthermore, some efforts have been undertaken in an attempt to explicitly integrate LLMs in peer reviewing by various editorial boards (including that of ICLR'25). To fully understand the utility and the implications of LLMs' deployment for scientific reviewing, a comprehensive relevant dataset is strongly desirable. Despite some previous research on this topic, such dataset has been lacking so far. We fill in this gap by presenting GenReview, the hitherto largest dataset containing LLM-written reviews. Our dataset includes 81K reviews generated
    
[^424]: 连续时间强化学习的策略迁移：一种（粗糙）微分方程方法

    Policy Transfer for Continuous-Time Reinforcement Learning: A (Rough) Differential Equation Approach

    [https://arxiv.org/abs/2510.15165](https://arxiv.org/abs/2510.15165)

    本文基于（粗糙）微分方程的稳定性理论建立了连续时间强化学习的策略迁移框架，量化了熵正则化LQR中迁移策略的近似最优性，并提出了具有全局线性和局部二次收敛性的迭代策略优化（IPO）算法。

    

    本文研究连续时间强化学习问题的策略迁移。对于带有香农熵正则化的线性二次调节器（LQR），我们利用最优策略的高斯结构和相关里卡蒂方程的稳定性，来量化迁移策略的近似最优性。对于一类由一般随机粗糙路径驱动的、具有有界动力学的非线性系统，我们借助粗糙微分方程的稳定性，建立了定性的迁移学习结果。为了展示迁移学习在算法上的优势，我们提出了一种针对连续时间LQR的迭代策略优化（IPO）算法，并证明了其全局线性收敛和局部二次收敛性。当以源问题的最优策略进行初始化时，只要两个问题足够接近，该算法即可二次收敛到目标问题的最优策略。

    arXiv:2510.15165v4 Announce Type: replace  Abstract: This paper studies policy transfer for continuous-time reinforcement learning problems. For linear-quadratic regulators (LQRs) with Shannon's entropy regularization, we exploit the Gaussian structure of the optimal policy and the stability of the associated Riccati equations to quantify the near-optimality of a transferred policy. For a class of nonlinear systems with bounded dynamics driven by general random rough paths, we invoke the stability of rough differential equations to establish a qualitative transfer learning result.   To illustrate the algorithmic benefit of transfer learning, we propose an Iterative Policy Optimization (IPO) algorithm for continuous-time LQRs and establish its global linear and local quadratic convergence. This algorithm converges quadratically to the target problem's optimal policy when initialized with the source problem's optimal policy, provided that the two problems are sufficiently close. As a byp
    
[^425]: 理解扩散模型RLHF中的采样器随机性

    Understanding Sampler Stochasticity in Diffusion RLHF

    [https://arxiv.org/abs/2510.10767](https://arxiv.org/abs/2510.10767)

    该论文从理论上刻画了扩散模型RLHF中随机采样器与确定性采样器之间的奖励评估差异，证明该奖励差距在采样器随机性参数上一致有界，并随奖励尺度以O(λ^{-1})的速率衰减，为SDE训练参数能否迁移到ODE推理提供了理论保障。

    

    基于人类反馈的强化学习（RLHF）是一种使生成模型与人类偏好对齐的强大技术，并且也已被探索用于扩散模型的微调。大多数现有方法的推导依赖于随机采样器与确定性采样器在进行似然估计时的等价性，然而这种等价性对于经过强化学习微调的模型是否仍然成立仍存疑问。这种不匹配导致了奖励评估上的差异，引发了关于SDE训练的参数能否迁移到高质量ODE推理的担忧。我们从理论上刻画了这种差异，并证明它由采样器随机性 η 和奖励尺度 λ 共同控制。我们在二次奖励和仿射分数校正的条件下证明，在温和的分布假设下，所产生的奖励差距在 η 上是一致有界的，并且对于每个固定的 η > 0，该差距以 O(λ^{-1}) 的速率随 λ 增大而衰减。在方法学上，我们

    arXiv:2510.10767v3 Announce Type: replace-cross  Abstract: Reinforcement Learning from Human Feedback (RLHF) is a powerful technique to align generative models with human preferences and has also been explored in fine-tuning diffusion models. Most existing methods' derivation relies on the equivalence between stochastic and deterministic samplers for likelihood estimation, yet whether such equivalence still holds for RL fine-tuned models remains questionable. This mismatch induces a difference in reward evaluation, raising concerns about whether SDE-trained parameters transfer to high-quality ODE inference. We theoretically characterize this difference and show it is jointly controlled by sampler stochasticity $\eta$ and reward scale $\lambda$. We prove under quadratic rewards and affine score corrections that the resulting reward gap is uniformly bounded in $\eta$ and decays at rate $O(\lambda^{-1})$ for each fixed $\eta > 0$ under mild distributional assumptions. Methodologically, we
    
[^426]: 以澄清作为监督：面向视觉-语言接口的强化学习

    Clarification as Supervision: Reinforcement Learning for Vision-Language Interfaces

    [https://arxiv.org/abs/2509.26594](https://arxiv.org/abs/2509.26594)

    提出自适应澄清强化学习方法AC-RL，通过对需要澄清才能成功的情形施加惩罚，训练视觉模型生成一次即可满足推理需求的全面图像描述，从而解决视觉-语言接口不匹配问题，平均准确率较预训练基线提升4.4个百分点。

    

    近期的纯文本模型展现出了卓越的推理能力。将这些能力扩展到视觉领域，需要视觉-语言模型将图像转化为文本描述。然而，当前模型在训练时是面向人类读者生成图像描述的，往往会遗漏推理系统所需的精确细节。这导致了接口不匹配的问题：推理器的失败往往并非源于推理能力的局限，而是因为它们无法获取关键的视觉信息。我们提出了自适应澄清强化学习（AC-RL），通过交互教会视觉模型推理器需要哪些信息。我们的核心洞察是：训练过程中出现的澄清请求能够揭示信息缺口；通过对需要澄清才能成功的情形施加惩罚，我们制造了一种压力，促使模型生成全面的初始图像描述，使推理器能够一次性解决问题。AC-RL 将平均准确率较预训练基线提升了 4.4 个百分点。

    arXiv:2509.26594v2 Announce Type: replace-cross  Abstract: Recent text-only models demonstrate remarkable reasoning capabilities. Extending these to visual domains requires vision-language models to translate images into text descriptions. However, current models, trained to produce captions for human readers, often omit the precise details that reasoning systems require. This creates an interface mismatch: reasoners often fail not due to reasoning limitations but because they lack access to critical visual information. We propose Adaptive-Clarification Reinforcement Learning (AC-RL), which, through interaction, teaches vision models what information reasoners need. Our key insight is that clarification requests during training reveal information gaps; by penalizing success that requires clarification, we create pressure for comprehensive initial captions that enable the reasoner to solve the problem in a single pass. AC-RL improves average accuracy by 4.4 points over pretrained baseli
    
[^427]: 面向先验数据拟合网络的解耦值注意力：用于物理方程的高斯过程推断

    Decoupled-Value Attention for Prior-Data Fitted Networks: GP Inference for Physical Equations

    [https://arxiv.org/abs/2509.20950](https://arxiv.org/abs/2509.20950)

    提出解耦值注意力（DVA），使先验数据拟合网络无需核函数即可模拟高斯过程推断，从而高效构建物理系统的快速代理模型。

    

    先验数据拟合网络（PFN）是耗时的高斯过程（GP）推断的一种有前景的替代方案，可用于构建物理系统的快速代理模型。PFN通过用学习到的预测模型单次前向传播替代GP中的贝叶斯推断，显著降低了GP训练的计算负担。然而，在使用标准Transformer注意力机制时，PFN在高维回归任务上的效果较为有限。我们提出了解耦值注意力（Decoupled-Value Attention, DVA）——其设计灵感来自GP的一个特性：函数空间完全由输入上的核函数刻画，且预测均值是训练目标的加权和。DVA仅从输入计算相似度，并仅通过值传播标签。因此，所提出的DVA在无需核函数的情况下即可复现GP的更新过程。我们证明了PFN对骨干网络架构不敏感，而扩展PFN性能的关键因素在于注意力规则而非网络架构本身。

    arXiv:2509.20950v3 Announce Type: replace  Abstract: Prior-data fitted networks (PFNs) are a promising alternative to time-consuming Gaussian process (GP) inference for creating fast surrogates of physical systems. PFN reduces the computational burden of GP-training by replacing Bayesian inference in GP with a single forward pass of a learned prediction model. However, with standard Transformer attention, PFNs show limited effectiveness on high-dimensional regression tasks. We introduce Decoupled-Value Attention (DVA)-- motivated by the GP property that the function space is fully characterized by the kernel over inputs and the predictive mean is a weighted sum of training targets. DVA computes similarities from inputs only and propagates labels solely through values. Thus, the proposed DVA mirrors the GP update while remaining kernel-free. We demonstrate that PFNs are backbone architecture invariant and the crucial factor for scaling PFNs is the attention rule rather than the architec
    
[^428]: 离散扩散VLA：将离散扩散引入视觉-语言-动作策略中的动作解码

    Discrete Diffusion VLA: Bringing Discrete Diffusion to Action Decoding in Vision-Language-Action Policies

    [https://arxiv.org/abs/2508.20072](https://arxiv.org/abs/2508.20072)

    提出离散扩散VLA，将动作块离散化后在统一Transformer骨干内以离散扩散建模，通过自适应解码顺序和二次重掩码机制实现稳健纠错，同时保留视觉-语言预训练先验并支持并行解码以提升效率与性能。

    

    视觉-语言-动作模型将大型视觉-语言骨干网络适配为将图像和指令映射为机器人动作。然而，现有的VLA模型要么以固定的从左到右顺序自回归地生成动作，性能较差；要么在骨干网络之外附加独立的扩散头，这会割裂信息通路，阻碍统一且可扩展的架构。为此，我们提出了Discrete Diffusion VLA，它将动作块离散化，并采用离散扩散模式对其进行建模，在统一的Transformer骨干网络内保留渐进式细化。我们的方法实现了自适应解码顺序，先解析高置信度的动作元素，再处理较难的部分，并采用二次重掩码机制重新审视不确定的预测，从而实现稳健的错误纠正。这一设计保留了预训练的视觉-语言先验，支持并行解码，并提升了效率。Discrete Diffusion VLA达到了96.4%

    arXiv:2508.20072v5 Announce Type: replace-cross  Abstract: Vision-Language-Action (VLA) models adapt large vision-language backbones to map images and instructions into robot actions. However, prevailing VLAs either generate actions autoregressively in a fixed left-to-right order with poor performance or attach separate diffusion heads outside the backbone that fragments information pathways and hinders unified, scalable architectures. Instead, we present Discrete Diffusion VLA that discretizes action chunks and models them with discrete diffusion pattern retaining progressive refinement inside the unified transformer backbone. Our method achieves an adaptive decoding order that resolves high-confidence action elements before harder ones and employs secondary re-masking to revisit uncertain predictions, enabling robust error correction. This design preserves pretrained vision-language priors, supports parallel decoding, and improves the efficiency. Discrete Diffusion VLA achieves 96.4%
    
[^429]: 个性化评估函数能否反映人类偏好？——算法追索中加权邻近性的实证研究

    Do Personalized Evaluation Functions Reflect Human Preferences? A Study of Weighted Proximity in Algorithmic Recourse

    [https://arxiv.org/abs/2507.15162](https://arxiv.org/abs/2507.15162)

    本文首次实证检验了算法追索领域普遍采用的加权邻近性指标能否真实反映现实世界用户对反事实解释的评估偏好，填补了该方向缺乏实证验证的研究空白。

    

    算法追索旨在为受基于机器学习的决策负面影响的个体（最终用户）提供追索（即可操作的建议），帮助他们在未来获得更有利的结果。在该领域中，反事实解释（CFEs）作为一种向最终用户提供可操作追索的手段而日益流行，其方法是通过识别将机器学习模型的预测翻转为更理想结果所需的对用户特征值的最小改动。几乎所有先前的CFE研究都建立在一个假设之上：最小化（加权）邻近性（即原始输入与反事实解释之间的加权L1范数）是衡量现实世界中人类对候选反事实解释评估偏好的良好代理指标。遗憾的是，此前尚无研究实证评估加权邻近性在捕捉现实世界用户偏好以评估反事实解释方面的有效性。为填补这一研究空白，本文……

    arXiv:2507.15162v3 Announce Type: replace  Abstract: Algorithmic recourse focuses on providing individuals (end-users) negatively affected by ML-based decisions with recourse (actionable recommendations) that help them achieve a more favorable outcome in the future. Within this field, counterfactual explanations (CFEs) have gained popularity as a means of providing actionable recourse to end-users by identifying the minimal changes in their feature values needed to flip the ML model's prediction to a more desirable one. Almost all prior work in CFEs rests on the assumption that minimizing (weighted) proximity (i.e., weighted L1 norm between the original input and the CFE) is a good proxy metric for capturing real-world human preferences with regard to the evaluation of prospective CFEs. Unfortunately, no prior work has empirically evaluated the effectiveness of weighted proximity in capturing real-world user preferences for evaluating CFEs. To address this research gap, this paper make
    
[^430]: 基于随机化算法的序列回归学习

    Sequential Regression Learning with Randomized Algorithms

    [https://arxiv.org/abs/2507.03759](https://arxiv.org/abs/2507.03759)

    本文提出名为“随机化SINDy”的序列机器学习算法，以概率方法处理具有时间依赖结构的动态数据，其PAC学习性质经泛函分析严格证明，并借助特征增强与Tikhonov正则化在真实数据的回归和二分类任务中验证了有效性。

    

    本文提出了“随机化SINDy”，这是一种专为具有时间依赖结构的动态数据设计的序列机器学习算法。该算法采用概率方法，其PAC（可能近似正确）学习性质通过泛函分析的数学理论得到严格证明。该算法利用学习到的预测器概率分布进行动态预测，通过梯度下降和近端算法更新权重以维持有效的概率密度。该算法受SINDy（Brunton等人，2016）启发，融合了特征增强和Tikhonov正则化。对于多元正态分布的权重，省略了近端算法步骤以专注于参数估计。通过使用真实世界数据进行回归和二分类的实验结果，证明了该算法的有效性。

    arXiv:2507.03759v3 Announce Type: replace-cross  Abstract: This paper presents ``randomized SINDy", a sequential machine learning algorithm designed for dynamic data that has a time-dependent structure. It employs a probabilistic approach, with its PAC learning property rigorously proven through the mathematical theory of functional analysis. The algorithm dynamically predicts using a learned probability distribution of predictors, updating weights via gradient descent and a proximal algorithm to maintain a valid probability density. Inspired by SINDy (Brunton et al. 2016), it incorporates feature augmentation and Tikhonov regularization. For multivariate normal weights, the proximal step is omitted to focus on parameter estimation. The algorithm's effectiveness is demonstrated through experimental results in regression and binary classification using real-world data.
    
[^431]: Nabla-R2D3：基于2D奖励的高效且有效的3D扩散模型对齐

    Nabla-R2D3: Effective and Efficient 3D Diffusion Alignment with 2D Rewards

    [https://arxiv.org/abs/2506.15684](https://arxiv.org/abs/2506.15684)

    Nabla-R2D3是一个基于Nabla-GFlowNet的高效强化学习对齐框架，仅使用2D奖励信号即可有效微调3D原生扩散模型，从而生成更逼真、更符合人类偏好的3D资产。

    

    生成高质量且逼真的3D资产仍然是3D视觉和计算机图形学领域的一项长期挑战。尽管最先进的生成模型（如扩散模型）在3D生成方面已取得显著进展，但由于在遵循指令、与人类偏好对齐以及生成逼真的纹理、几何结构和物理属性方面的能力有限，其生成效果往往不及人工设计的内容。在本文中，我们提出了Nabla-R2D3，这是一个利用2D奖励对3D原生扩散模型进行强化学习对齐的高效且样本效率高的框架。该框架基于近期提出的Nabla-GFlowNet方法——该方法以有原则的方式将得分函数与奖励梯度相匹配以进行奖励微调——使Nabla-R2D3能够仅使用2D奖励信号即可有效地对3D扩散模型进行适配。大量实验表明，与普通的微调基线不同……

    arXiv:2506.15684v2 Announce Type: replace-cross  Abstract: Generating high-quality and photorealistic 3D assets remains a longstanding challenge in 3D vision and computer graphics. Although state-of-the-art generative models, such as diffusion models, have made significant progress in 3D generation, they often fall short of human-designed content due to limited ability to follow instructions, align with human preferences, or produce realistic textures, geometries, and physical attributes. In this paper, we introduce Nabla-R2D3, a highly effective and sample-efficient reinforcement learning alignment framework for 3D-native diffusion models using 2D rewards. Built upon the recently proposed Nabla-GFlowNet method, which matches the score function to reward gradients in a principled manner for reward finetuning, our Nabla-R2D3 enables effective adaptation of 3D diffusion models using only 2D reward signals. Extensive experiments show that, unlike vanilla finetuning baselines which either 
    
[^432]: 重新审视关于算法公平性的一些误解与局限

    Revisiting Some Misconceptions and Limitations Regarding Algorithmic Fairness

    [https://arxiv.org/abs/2506.12556](https://arxiv.org/abs/2506.12556)

    本文批判性地审视了算法公平性研究中的误解与局限，指出公平性无法仅通过模型层面的技术约束来实现，现有度量方法存在缺乏共识、过度数学形式化以及对交叉性群体支持不足等问题。

    

    在具有重大社会影响的领域中快速部署人工智能（AI）和机器学习（ML）系统的趋势，引发了人们对其可信度的日益关注，其中包括歧视性行为的风险。尽管算法公平性研究已经产生了大量的数学定义和度量指标，但问题依然存在，并持续限制着这些指标的实际价值。这些问题包括：缺乏对公平性的共同理解、过度依赖数学形式化，以及主要聚焦于二元群体设置而对交叉性情境的支持有限。在本文中，我们对这些问题进行了批判性审视，并向更广泛的技术界（尤其是该领域之外的群体）传达这样一个观点：公平性不能仅仅被简化为对模型的技术约束。通过概念分析和实证说明，我们展示了现有公平性度量在捕捉（相关）复杂性方面的不足……

    arXiv:2506.12556v3 Announce Type: replace-cross  Abstract: The rapid trend of deploying artificial intelligence (AI) and machine learning (ML) systems in socially consequential domains has raised growing concerns about their trustworthiness, including risks of discriminatory behaviour. Although research in algorithmic fairness has produced numerous mathematical definitions and metrics, issues persist and continue to limit their practical value. These include the absence of a shared understanding of fairness, an over-reliance on mathematical formalism, and a predominant focus on binary group settings with limited support for intersectional contexts. Here, we critically examine these issues and communicate to the broader technical communities (especially those outside this field) that fairness cannot be reduced to technical constraints on models alone. Through conceptual analysis and empirical illustrations, we show how existing fairness measures fall short in capturing the complexity of
    
[^433]: Mosaic：面向异构分布式环境的基于混合专家的无数据知识蒸馏

    Mosaic: Data-Free Knowledge Distillation via Mixture-of-Experts for Heterogeneous Distributed Environments

    [https://arxiv.org/abs/2505.19699](https://arxiv.org/abs/2505.19699)

    该论文提出 Mosaic 框架，通过训练本地生成模型合成隐私保护的合成数据，并借助混合专家（Mixture-of-Experts）进行无数据知识蒸馏，有效解决了联邦学习中模型与数据异构并存导致的表示不一致和优化分歧问题。

    

    联邦学习（FL）是一种去中心化的机器学习范式，使客户端能够在保护数据隐私的同时协同训练模型。然而，模型异构性与数据异构性并存，会导致各客户端之间的表示不一致以及优化动态的分歧，最终阻碍稳健的全局性能。为克服这些挑战，我们提出了 Mosaic，这是一种专为异构分布式环境量身定制的新型无数据知识蒸馏框架。Mosaic 首先训练本地生成模型来逼近每个客户端的个性化分布，从而在与真实数据严格分离的前提下生成合成数据以保护隐私。随后……

    arXiv:2505.19699v3 Announce Type: replace-cross  Abstract: Federated Learning (FL) is a decentralized machine learning paradigm that enables clients to collaboratively train models while preserving data privacy. However, the coexistence of model and data heterogeneity gives rise to inconsistent representations and divergent optimization dynamics across clients, ultimately hindering robust global performance. To transcend these challenges, we propose Mosaic, a novel data-free knowledge distillation framework tailored for heterogeneous distributed environments. Mosaic first trains local generative models to approximate each client's personalized distribution, enabling synthetic data generation that safeguards privacy through strict separation from real data. Subsequ
    
[^434]: gen2seg：生成模型实现可泛化的实例分割

    gen2seg: Generative Models Enable Generalizable Instance Segmentation

    [https://arxiv.org/abs/2505.15263](https://arxiv.org/abs/2505.15263)

    该论文提出gen2seg方法，通过实例着色损失在狭窄的物体类型上微调生成模型（Stable Diffusion和MAE），实现了强大的零样本实例分割泛化能力，在未见物体类型和风格上接近甚至超越重度监督的SAM。

    

    生成模型通过预训练从扰动输入中合成连贯的图像，天然地学会理解物体边界与场景构图。我们如何能将这些生成式表征重新用于通用感知组织任务？我们提出了实例着色损失，仅在狭窄的物体类型集合（室内家具和汽车）上对Stable Diffusion和MAE（编码器+解码器）进行微调，用于类别无关的实例分割。令人惊讶的是，我们的模型展现出强大的零样本泛化能力，能够准确分割微调中未见过的类型和风格的物体，即使对于仅在无标签ImageNet-1K上预训练的MAE也是如此。在未见过的物体类型和风格上评估时，我们表现最好的模型性能接近经过大量监督训练的SAM，并且在分割精细结构和模糊边界时超越了SAM。相比之下，现有的可提示分割架构或……

    arXiv:2505.15263v4 Announce Type: replace-cross  Abstract: By pretraining to synthesize coherent images from perturbed inputs, generative models inherently learn to understand object boundaries and scene compositions. How can we repurpose these generative representations for general-purpose perceptual organization? We finetune Stable Diffusion and MAE (encoder+decoder) for category-agnostic instance segmentation using our instance coloring loss exclusively on a narrow set of object types (indoor furnishings and cars). Surprisingly, our models exhibit strong zero-shot generalization, accurately segmenting objects of types and styles unseen in finetuning. This holds even for MAE, which is pretrained on unlabeled ImageNet-1K only. When evaluated on unseen object types and styles, our best-performing models closely approach the heavily supervised SAM, and outperform it when segmenting fine structures and ambiguous boundaries. In contrast, existing promptable segmentation architectures or d
    
[^435]: 面向逆问题的神经积分算子：一种用于小样本光谱分类的算子学习框架

    Neural Integral Operators for Inverse Problems: An Operator-Learning Framework for Small-Sample Spectroscopic Classification

    [https://arxiv.org/abs/2505.03677](https://arxiv.org/abs/2505.03677)

    提出了一种基于第一类积分方程的神经积分算子（NIO）框架，利用蒙特卡洛采样作为被积函数层面的隐式随机正则化器，有效解决了小样本条件下光谱分类的算子学习与过拟合问题。

    

    在软计算中，学习具有强归纳偏置的函数空间之间的映射是一个核心挑战，尤其是在训练数据稀缺且标准深度架构容易过拟合的情况下。我们提出了一种基于第一类积分方程的神经积分算子（NIO）框架，其中算子的Urysohn核由前馈网络 $G_{\theta_G}$ 参数化，潜函数由卷积编码器 $E_{\phi_E}$ 产生，两者通过交叉熵损失进行端到端联合训练。定义学习算子的积分通过蒙特卡洛采样进行近似，我们认为这充当了在被积函数层面运作的隐式随机正则化器，与权重衰减和dropout等参数级正则化器相辅相成。我们在三个不同规模的真实世界光谱分类任务（FT-IR水果泥、NIR肉类、NIR纺织品）上对该框架进行了基准测试。

    arXiv:2505.03677v4 Announce Type: replace  Abstract: Learning maps between function spaces with a strong inductive bias is a central challenge in soft computing, especially when training data are scarce and standard deep architectures overfit. We introduce a \emph{neural integral operator} (NIO) framework based on integral equations of the first kind, in which the Urysohn kernel of the operator is parameterized by a feed-forward network~$G_{\theta_G}$ and the latent function is produced by a convolutional encoder~$E_{\phi_E}$, both trained jointly end-to-end via cross-entropy loss. The integral defining the learned operator is approximated by Monte Carlo sampling, which we argue acts as an implicit stochastic regularizer operating at the level of the integrand and complementing parameter-level regularizers such as weight decay and dropout. We benchmark the framework on three real-world spectroscopic classification tasks (FT-IR fruit purees, NIR meat, NIR textiles) of varying size and c
    
[^436]: PeSANet：用于模拟偏微分方程支配的复杂系统的物理编码谱注意力网络

    PeSANet: Physics-encoded Spectral Attention Network for Simulating PDE-Governed Complex Systems

    [https://arxiv.org/abs/2505.01736](https://arxiv.org/abs/2505.01736)

    提出PeSANet模型，通过物理编码模块利用硬约束近似局部微分算子，并结合谱增强模块在频域捕捉长程全局依赖，实现数据有限且物理先验不完整条件下的偏微分方程复杂系统准确预测。

    

    准确建模和预测由偏微分方程（PDE）支配的复杂系统在众多科学和工程领域中至关重要。然而，由于物理定律不完整或未知，传统数值方法在现实场景中面临困难。与此同时，机器学习方法在面对稀疏观测数据以及捕捉局部和全局特征的挑战时，往往难以有效泛化。为此，我们提出了物理编码谱注意力网络，该方法整合局部和全局信息，能够在数据有限且物理先验不完整的情况下预测复杂系统。该模型包含两个关键组件：一是物理编码模块，利用硬约束从有限数据中近似局部微分算子；二是谱增强模块，在频域中捕捉长程全局依赖关系。具体而言，我们引入了...

    arXiv:2505.01736v2 Announce Type: replace-cross  Abstract: Accurately modeling and forecasting complex systems governed by partial differential equations (PDEs) is crucial in various scientific and engineering domains. However, traditional numerical methods struggle in real-world scenarios due to incomplete or unknown physical laws. Meanwhile, machine learning approaches often fail to generalize effectively when faced with scarce observational data and the challenge of capturing local and global features. To this end, we propose the Physics-encoded Spectral Attention Network (PeSANet), which integrates local and global information to forecast complex systems with limited data and incomplete physical priors. The model consists of two key components: a physics-encoded block that uses hard constraints to approximate local differential operators from limited data, and a spectral-enhanced block that captures long-range global dependencies in the frequency domain. Specifically, we introduce 
    
[^437]: 从低熵与动态稀疏性的视角重新审视Transformer

    Revisiting Transformers through the Lens of Low Entropy and Dynamic Sparsity

    [https://arxiv.org/abs/2504.18929](https://arxiv.org/abs/2504.18929)

    本文通过目标分布预先定义、输入空间可穷尽探索的受控实验，发现Transformer具有由FFN模块驱动的低熵归纳偏置以及更强的动态稀疏性，为从压缩视角理解Transformer提供了新见解。

    

    压缩已成为理解Transformer的一个重要视角，涵盖数据压缩和模型压缩两个方面。然而，在实践中评估两者都面临挑战：潜在的目标分布通常是未知的，而指数级庞大的输入空间阻碍了熵估计和稀疏性表征。为应对这些挑战，我们采用了一个受控的实验设置，其中目标分布是预先定义的，并且相应的输入空间可以被穷尽探索。从数据压缩的角度来看，我们发现Transformer表现出低熵归纳偏置：除了拟合目标分布之外，它们倾向于学习更低熵的分布，且这种倾向在更大的模型中愈发明显。进一步分析表明，FFN模块驱动了这种偏置。从模型压缩的角度来看，我们观察到更强的动态稀疏性。

    arXiv:2504.18929v2 Announce Type: replace-cross  Abstract: Compression has emerged as an important perspective for understanding Transformers, encompassing both data compression and model compression. However, evaluating either remains challenging in practice: the underlying target distribution is typically unknown, while the exponentially large input space hinders both entropy estimation and sparsity characterization. To address these challenges, we adopt a controlled experimental setting where the target distribution is predefined and the corresponding input space can be exhaustively explored. From the data compression perspective, we find that Transformers exhibit a low-entropy inductive bias: beyond fitting the target distribution, they tend to learn lower-entropy distributions, with this tendency becoming increasingly pronounced in larger models. Further analysis shows that the FFN module drives this bias. From the model compression perspective, we observe stronger dynamic sparsit
    
[^438]: Compass：面向大规模复合 AI 服务的 SLO 感知查询规划器

    Compass: SLO-aware Query Planner for Compound AI Serving at Scale

    [https://arxiv.org/abs/2504.16397](https://arxiv.org/abs/2504.16397)

    Compass 是首个面向大规模复合 AI 服务的 SLO 感知查询规划器，通过联合优化算子放置、配置与资源分配，在多样化 SLO 和异构运行环境下满足延迟、精度和成本目标，实现实时且经济高效的服务部署。

    

    复合 AI 服务的兴起将多个算子集成到一条流水线中，支撑了诸如生成式 AI 驱动的会议助手、自动驾驶和沉浸式游戏等终端用户应用。这些工作负载跨越多样的部署空间，从纯云端查询到跨基础设施层级的边缘辅助查询，同一应用中往往同时包含两者。要实现高服务有效吞吐量——即满足流水线延迟、精度和成本方面的服务水平目标（SLO）——需要对算子的放置、配置和资源分配进行联合规划。然而，多样化的 SLO、多变的运行时环境（例如异构设备速度）以及大量竞争共享基础设施的查询会使规划空间爆炸式增长，使得在现有技术条件下实现实时服务和低成本的部署变得难以处理。本文提出了 Compass，这是首个面向大规模复合 AI 服务的 SLO 感知查询规划器……（摘要原文在此处被截断）

    arXiv:2504.16397v3 Announce Type: replace-cross  Abstract: The rise of compound AI serving that integrates multiple operators in a pipeline enables end-user applications such as generative AI-powered meeting companions, autonomous driving, and immersive gaming. These workloads span diverse deployment spaces, from cloud-only queries to edge-assisted ones across infrastructure tiers, often including both within an application. Achieving high service goodput -- i.e., meeting service level objectives (SLOs) for pipeline latency, accuracy, and costs -- requires joint planning of operators' placement, configuration, and resource allocation. However, diverse SLOs, varying runtime environments (e.g., heterogeneous device speeds), and a large volume of queries competing for shared infrastructure explode the planning space, making real-time serving and cost-efficient deployment intractable with existing advances.   This paper presents Compass, the first SLO-aware query planner that optimizes lar
    
[^439]: PIMRL：面向突发采样时空动力学的物理信息多尺度循环学习

    PIMRL: Physics-Informed Multi-Scale Recurrent Learning for Burst-Sampled Spatiotemporal Dynamics

    [https://arxiv.org/abs/2503.10253](https://arxiv.org/abs/2503.10253)

    提出了一种面向突发采样时空数据的物理信息多尺度循环学习框架PIMRL，通过结合宏观潜在动力学推断、基于PDE先验的微观自适应细化以及跨突发间隔的时间消息传递机制，实现从稀疏突发观测中准确学习复杂时空动力学。

    

    深度学习在建模复杂时空动力学方面已展现出强大的潜力。然而，大多数现有方法依赖于密集且均匀采样的数据，而由于传感器和成本的限制，这类数据在实践中往往难以获得。在许多现实场景中，例如移动传感和物理实验，数据是以突发方式采样的——即短时高频片段之后跟随长时间间隔，这使得从稀疏观测中学习准确的动力学变得困难。为解决这一问题，我们提出了物理信息多尺度循环学习（PIMRL），这是一种专门为突发采样时空数据设计的新颖框架。PIMRL 将宏观尺度的潜在动力学推断与由偏微分方程（PDE）提供的不完整先验信息所引导的微观尺度自适应细化相结合，并进一步引入了一种时间消息传递机制，以有效地在突发采样间隔之间传播信息。

    arXiv:2503.10253v5 Announce Type: replace-cross  Abstract: Deep learning has shown strong potential in modeling complex spatiotemporal dynamics. However, most existing methods depend on densely and uniformly sampled data, which is often unavailable in practice due to sensor and cost limitations. In many real-world settings, such as mobile sensing and physical experiments, data are burst-sampled with short high-frequency segments followed by long gaps, making it difficult to learn accurate dynamics from sparse observations. To address this issue, we propose Physics-Informed Multi-Scale Recurrent Learning (PIMRL), a novel framework specifically designed for burst-sampled spatiotemporal data. PIMRL combines macro-scale latent dynamics inference with micro-scale adaptive refinement guided by incomplete prior information from partial differential equations (PDEs). It further introduces a temporal message-passing mechanism to effectively propagate information across burst intervals. This mul
    
[^440]: 面向无源少样本域自适应的非对称协同训练方法

    Asymmetric Co-Training for Source-Free Few-Shot Domain Adaptation

    [https://arxiv.org/abs/2502.14214](https://arxiv.org/abs/2502.14214)

    该论文提出了一种面向无源少样本域自适应（SFFSDA）场景的非对称协同训练（ACT）方法，解决了SFUDA在目标数据标签分布假设不满足或未标记数据不足时性能下降的问题，并指出在现实中收集少量标注目标样本比获取大量未标记数据更可行。

    

    无源无监督域自适应（SFUDA）作为传统无监督域自适应（UDA）的替代方案受到了广泛关注，因为传统UDA依赖于源域标注数据的持续可用性。然而，SFUDA方法存在一些经常被忽视的固有局限性。这些挑战包括：当未标记的目标数据无法满足关键假设时（例如目标域具有与源域相同的闭集标签分布），或者当没有足够的未标记目标数据可用时——这在现实应用中是常见的情况——会导致性能下降。为了解决这些问题，我们提出了一种专门为SFFSDA（无源少样本域自适应）场景设计的非对称协同训练（ACT）方法。SFFSDA是SFUDA的一种更实用的替代方案，因为在许多现实场景中，收集少量已标注的目标实例比获取大量未标记的目标数据更可行。我们的ACT方法……

    arXiv:2502.14214v2 Announce Type: replace  Abstract: Source-free unsupervised domain adaptation (SFUDA) has gained significant attention as an alternative to traditional unsupervised domain adaptation (UDA), which relies on the constant availability of labeled source data. However, SFUDA approaches come with inherent limitations that are frequently overlooked. These challenges include performance degradation when the unlabeled target data fails to meet critical assumptions, such as having a closed-set label distribution identical to that of the source domain, or when sufficient unlabeled target data is unavailable--a common situation in real-world applications. To address these issues, we propose an asymmetric co-training (ACT) method specifically designed for the SFFSDA scenario. SFFSDA presents a more practical alternative to SFUDA, as gathering a few labeled target instances is more feasible than acquiring large volumes of unlabeled target data in many real-world contexts. Our ACT m
    
[^441]: 级联学习型布隆过滤器：优化模型与过滤器尺寸平衡及快速拒绝

    Cascaded Learned Bloom Filter for Optimizing Model-Filter Size Balance and Fast Rejection

    [https://arxiv.org/abs/2502.03696](https://arxiv.org/abs/2502.03696)

    提出级联学习型布隆过滤器（CLBF），作为可泛化现有LBF设计的统一架构，并利用基于动态规划的优化器联合优化模型与过滤器尺寸、实现快速拒绝，在相同假阳性率下相比最佳分区式LBF最多节省14.5%内存。

    

    近期研究表明，将机器学习与经典布隆过滤器相结合的学习型布隆过滤器（LBF）能够实现更优的内存效率。然而，仍存在两个挑战：（1）如何联合优化机器学习模型与布隆过滤器的尺寸；（2）如何系统地最小化拒绝时间。我们提出了级联学习型布隆过滤器（CLBF），这是一种统一架构，可泛化现有的LBF设计，包括三明治式LBF和分区式LBF。在此框架内，我们开发了一个基于动态规划的优化器，它探索离散化的参数空间，识别出接近最优的配置，在实现快速拒绝的同时平衡模型与过滤器的尺寸。在三个主要真实世界基准测试中，在相同目标假阳性率下，CLBF相比评估中表现最佳的分区式LBF配置最多可减少14.5%的内存使用。此外，与分区式LBF相比（原文在此处截断）……

    arXiv:2502.03696v3 Announce Type: replace-cross  Abstract: Recent studies have demonstrated that learned Bloom filters (LBFs), which combine machine learning with the classical Bloom filter, can achieve superior memory efficiency. However, two challenges remain: (1) jointly optimizing the sizes of the machine learning model and Bloom filters, and (2) systematically minimizing reject time. We propose the Cascaded Learned Bloom Filter (CLBF), a unified architecture that generalizes existing LBF designs, including Sandwiched LBF and Partitioned LBF. Within this framework, we develop a dynamic programming-based optimizer that explores a discretized parameter space and identifies near-optimal configurations that balance model and filter sizes while achieving fast rejection. On the three main real-world benchmarks, CLBF reduces memory usage by up to 14.5% at the same target false positive rate compared to the best evaluated Partitioned LBF configuration. Furthermore, compared to Partitioned 
    
[^442]: KoopAGRU：面向可解释时间序列异常检测的频率分解Koopman建模

    KoopAGRU: Frequency-Decomposed Koopman Modeling for Interpretable Time-Series Anomaly Detection

    [https://arxiv.org/abs/2501.17976](https://arxiv.org/abs/2501.17976)

    KoopAGRU通过谱滤波将多变量时间序列分解为时不变与时变动态，分别用GRU编码器与Koopman算子建模，并以基于投影的预测损失和可调β加权融合机制实现无需重建的可解释时间序列异常检测。

    

    检测现实世界时间序列数据中的异常仍然是一个具有挑战性的问题，其原因在于非线性的、多尺度的时间动态特性以及标记异常样本的稀缺性。我们提出了KoopAGRU，这是一种新颖的基于Koopman理论的异常检测框架，它通过谱滤波将多变量时间序列信号显式地分解为时不变动态与时变动态。这种分离使得能够针对不同时间尺度上的异常进行特定分量的建模与解释。每个分量使用基于GRU的编码器编码为观测量，并通过Koopman算子进行线性演化。为了绕过重建过程，KoopAGRU引入了一种基于投影的损失函数，直接在提升的函数空间中最小化预测误差。此外，一种可调的β加权融合机制平衡了静态与动态分量的影响，增强了模型的可解释性和泛化能力。在涵盖……的七个基准数据集上进行的实验（原文摘要在此处截断）

    arXiv:2501.17976v3 Announce Type: replace  Abstract: Detecting anomalies in real-world time-series data remains a challenging problem due to nonlinear, multi-scale temporal dynamics and the scarcity of labeled outliers. We propose KoopAGRU, a novel Koopman-based anomaly detection framework that explicitly decomposes multivariate time-series signals into time-invariant and time-variant dynamics via spectral filtering. This separation enables component-specific modeling and interpretation of anomalies across different temporal scales. Each component is encoded into observables using GRU-based encoders and evolved linearly via Koopman operators. To bypass reconstruction, KoopAGRU introduces a projection-based loss that directly minimizes forecasting error in the lifted function space. Additionally, a tunable $\beta$-weighted fusion mechanism balances the influence of static and dynamic components, enhancing model interpretability and generalization. Experiments on seven benchmarks spannin
    
[^443]: DyCoke：面向快速视频大语言模型的动态Token压缩

    DyCoke: Dynamic Compression of Tokens for Fast Video Large Language Models

    [https://arxiv.org/abs/2411.15024](https://arxiv.org/abs/2411.15024)

    DyCoke是一种无需训练的即插即用token压缩方法，通过跨帧合并冗余token减少时序冗余、并动态剪除空间冗余token，从而在保证推理质量的同时加速视频大语言模型。

    

    视频大语言模型（VLLMs）近年来在处理复杂视频内容方面取得了显著进展，但由于视频输入会产生数千个视觉token，导致计算成本高昂，其推理效率仍然受限。我们通过实验观察到，与单张图像输入不同，VLLMs通常在不同的解码迭代中关注来自不同帧的视觉token，这使得一次性剪枝策略容易错误地删除重要token。受此启发，我们提出了DyCoke，一种无需训练的token压缩方法，用于优化token表示并加速VLLMs。DyCoke引入了一个即插即用的时序压缩模块，通过合并跨帧的冗余token来最小化时序冗余，并应用动态KV缓存缩减来选择性地剪除空间冗余token。它通过动态保留关键token来确保高质量的推理。

    arXiv:2411.15024v4 Announce Type: replace-cross  Abstract: Video large language models (VLLMs) have significantly advanced recently in processing complex video content, yet their inference efficiency remains constrained because of the high computational cost stemming from the thousands of visual tokens generated from the video inputs. We empirically observe that, unlike single image inputs, VLLMs typically attend visual tokens from different frames at different decoding iterations, making a one-shot pruning strategy prone to removing important tokens by mistake. Motivated by this, we present DyCoke, a training-free token compression method to optimize token representation and accelerate VLLMs. DyCoke incorporates a plug-and-play temporal compression module to minimize temporal redundancy by merging redundant tokens across frames, and applies dynamic KV cache reduction to prune spatially redundant tokens selectively. It ensures high-quality inference by dynamically retaining the critica
    
[^444]: 神经网络上的记忆后门攻击

    Memory Backdoor Attacks on Neural Networks

    [https://arxiv.org/abs/2411.14516](https://arxiv.org/abs/2411.14516)

    本文提出了一种利用训练时后门攻击的数据集提取方法，使恶意联邦学习服务器能够通过基于模式的索引触发器，确定性地精确提取客户端完整的训练样本，而非概率性重建。

    

    arXiv:2411.14516v3 公告类型： replace-cross 摘要： 神经网络通常在专有数据集上进行训练，这使其成为极具吸引力的攻击目标。我们提出了一种新颖的数据集提取方法，利用一种创新的训练时后门攻击，使恶意的联邦学习服务器能够通过简单的索引过程系统性地、确定性地提取完整的客户端训练样本。与以往的技术不同，我们的方法保证了精确的数据恢复，而非概率性重建或幻觉式输出，可以对哪些样本被记忆以及记忆数量进行精确控制，并且展现出高容量和高鲁棒性。被感染的模型在接收到基于模式的索引触发器时会输出数据样本，从而能够在不破坏全局模型效用的情况下，系统性地提取每个客户端本地数据中的有意义补丁。为解决模型输出尺寸较小的问题，我们先提取补丁，再将其重新组合。该攻击仅需对……进行少量修改（摘要在此处截断）。

    arXiv:2411.14516v3 Announce Type: replace-cross  Abstract: Neural networks are often trained on proprietary datasets, making them attractive attack targets. We present a novel dataset extraction method leveraging an innovative training time backdoor attack, allowing a malicious federated learning server to systematically and deterministically extract complete client training samples through a simple indexing process. Unlike prior techniques, our approach guarantees exact data recovery rather than probabilistic reconstructions or hallucinations, provides precise control over which samples are memorized and how many, and shows high capacity and robustness. Infected models output data samples when they receive a patternbased index trigger, enabling systematic extraction of meaningful patches from each clients local data without disrupting global model utility. To address small model output sizes, we extract patches and then recombined them. The attack requires only a minor modification to
    
[^445]: 理解可迁移对抗攻击中的模型集成

    Understanding Model Ensemble in Transferable Adversarial Attack

    [https://arxiv.org/abs/2410.06851](https://arxiv.org/abs/2410.06851)

    该论文首次为模型集成对抗攻击建立了理论基础，通过定义迁移性误差并将其分解为脆弱性与多样性，为提升对抗样本的迁移性提供了理论路线图。

    

    模型集成对抗攻击已成为一种生成可迁移对抗样本的强大方法，这些对抗样本甚至能够攻击未知模型，但其理论基础仍未得到充分探索。为填补这一空白，我们提供了早期的理论见解，作为推进模型集成对抗攻击的路线图。我们首先定义了迁移性误差来度量对抗迁移性中的误差，并引入了多样性和经验模型集成Rademacher复杂度的概念。随后，我们将迁移性误差分解为脆弱性、多样性和一个常数，这严格地解释了模型集成攻击中迁移性误差的来源：对抗样本对集成成员的脆弱性以及集成成员之间的多样性。此外，我们应用信息论中最新的数学工具，利用复杂度和泛化能力来界定迁移性误差……

    arXiv:2410.06851v4 Announce Type: replace-cross  Abstract: Model ensemble adversarial attack has become a powerful method for generating transferable adversarial examples that can target even unknown models, but its theoretical foundation remains underexplored. To address this gap, we provide early theoretical insights that serve as a roadmap for advancing model ensemble adversarial attack. We first define transferability error to measure the error in adversarial transferability, alongside concepts of diversity and empirical model ensemble Rademacher complexity. We then decompose the transferability error into vulnerability, diversity, and a constant, which rigidly explains the origin of transferability error in model ensemble attack: the vulnerability of an adversarial example to ensemble components, and the diversity of ensemble components. Furthermore, we apply the latest mathematical tools in information theory to bound the transferability error using complexity and generalization 
    
[^446]: AlphaFolding：基于参考与运动引导的4D扩散模型用于动态蛋白质结构预测

    AlphaFolding: 4D Diffusion for Dynamic Protein Structure Prediction with Reference and Motion Guidance

    [https://arxiv.org/abs/2408.12419](https://arxiv.org/abs/2408.12419)

    该论文提出了AlphaFolding，一个结合参考与运动引导的4D扩散模型，利用分子动力学模拟数据生成同时包含主链和侧链的动态蛋白质结构，弥补了现有方法忽视蛋白质结构动态性的不足。

    

    蛋白质结构预测对于理解蛋白质的结构-功能关系、推进生物学研究以及促进药物开发和实验设计至关重要。尽管深度学习方法以及实验三维蛋白质结构数据的日益丰富加速了结构预测的发展，但蛋白质结构的动态特性却鲜少受到关注。本研究引入了一种创新的4D扩散模型，结合分子动力学（MD）模拟数据来学习动态蛋白质结构。我们的方法具有以下独特之处：（1）一个统一的扩散模型，能够生成动态蛋白质结构，包括主链和侧链，利用原子分组和侧链二面角预测；（2）一个参考网络，通过整合初始三维蛋白质结构的潜在嵌入来增强结构一致性……

    arXiv:2408.12419v4 Announce Type: replace-cross  Abstract: Protein structure prediction is pivotal for understanding the structure-function relationship of proteins, advancing biological research, and facilitating pharmaceutical development and experimental design. While deep learning methods and the expanded availability of experimental 3D protein structures have accelerated structure prediction, the dynamic nature of protein structures has received limited attention. This study introduces an innovative 4D diffusion model incorporating molecular dynamics (MD) simulation data to learn dynamic protein structures. Our approach is distinguished by the following components: (1) a unified diffusion model capable of generating dynamic protein structures, including both the backbone and side chains, utilizing atomic grouping and side-chain dihedral angle predictions; (2) a reference network that enhances structural consistency by integrating the latent embeddings of the initial 3D protein str
    
[^447]: 随机性助力严谨性：一种连接理论与深度学习实践的概率学习率调度器

    Randomness Helps Rigor: A Probabilistic Learning Rate Scheduler Bridging Theory and Deep Learning Practice

    [https://arxiv.org/abs/2407.07613](https://arxiv.org/abs/2407.07613)

    该论文提出了一种概率学习率调度器（PLRS），突破了传统单调递减学习率的理论限制，同时提供可证明的收敛保证，并在多个深度网络架构和数据集上达到或超越现有最先进方法的性能。

    

    学习率调度器在实践中已经展现出加速学习算法收敛的巨大成功。然而，它们能否收敛到最小值尚未得到理论证明。这一困难主要源于以下事实：传统的收敛分析要求学习率单调递减（或保持恒定），而调度器所采用的学习率在训练轮次中往往忽增忽减。在本工作中，我们旨在弥合这一差距，提出了一种不遵循单调递减条件的概率学习率调度器（PLRS），并为其提供了可证明的收敛保证。为了巩固本工作在当今实际应用中的相关性和实用性，我们在 ResNet、WRN、VGG 和 DenseNet 等深度神经网络架构上，以及 CIFAR-10、CIFAR-100 和 Tiny ImageNet 数据集上展示了实验结果。结果表明，PLRS 的性能与现有最先进方法相当或更优。

    arXiv:2407.07613v3 Announce Type: replace  Abstract: Learning rate schedulers have shown great success in speeding up the convergence of learning algorithms in practice. However, their convergence to a minimum has not been proven theoretically. This difficulty mainly arises from the fact that, while traditional convergence analysis prescribes to monotonically decreasing (or constant) learning rates, schedulers opt for rates that often increase and decrease through the training epochs. In this work, we aim to bridge the gap by proposing a probabilistic learning rate scheduler (PLRS) that does not conform to the monotonically decreasing condition, with provable convergence guarantees. To cement the relevance and utility of our work in modern day applications, we show experimental results on deep neural network architectures such as ResNet, WRN, VGG, and DenseNet on CIFAR-10, CIFAR-100, and Tiny ImageNet datasets. We show that PLRS performs as well as or better than existing state-of-the-
    
[^448]: 离线强化学习中利用分布匹配生成器增强扩散策略

    Enhancing Diffusion Policies with Distribution-Matching Generator in Offline Reinforcement Learning

    [https://arxiv.org/abs/2406.09089](https://arxiv.org/abs/2406.09089)

    提出了一种名为DMGDP的离线强化学习方法，利用扩散模型作为分布匹配生成器并引入基于判别器正则化的策略置信度机制，解决了生成对抗学习中欺骗判别器与最大化期望回报之间的冲突，并有效防止了分布外动作。

    

    离线强化学习（RL）可以从预先收集的离线数据集中学习策略，而无需与环境交互，但存在分布外（OOD）问题。最近的方法采用生成对抗范式来学习策略，但往往难以处理欺骗判别器与最大化期望回报之间的冲突。在本文中，我们提出了一种新颖的离线RL方法，名为基于分布匹配生成器的扩散策略。首先开发了一种基于分布匹配的策略学习方法，其中扩散模型作为策略生成器，以解决欺骗判别器与最大化期望回报之间的冲突。此外，设计了一种基于判别器正则化的策略置信度机制，以防止智能体采取OOD动作，从而实现鲁棒的生成对抗学习。我们在D4RL基准上进行了大量实验……

    arXiv:2406.09089v2 Announce Type: replace  Abstract: Offline reinforcement learning (RL) can learn policies from pre-collected offline datasets without interacting with the environment, but it suffers from the issue of out-of-distribution (OOD). Recent methods use the generative adversarial paradigm to learn policies, but easily fail to handle the conflict of fooling the discriminator and maximizing expected returns. In this paper, we propose a novel offline RL method named Distribution-Matching Generator-based Diffusion Policies (DMGDP). A distribution matching-based policy learning method is first developed, where the diffusion serves as the policy generator, to handle the conflict of fooling the discriminator and maximizing expected returns. Furthermore, a policy confidence mechanism based on discriminator regularization is designed to prevent the agent from taking OOD actions, with the aim of robust generative adversarial learning. We conducted extensive experiments on the D4RL ben
    
[^449]: 算法稳定性是否可检验？计算约束下的统一框架

    Is Algorithmic Stability Testable? A Unified Framework under Computational Constraints

    [https://arxiv.org/abs/2405.15107](https://arxiv.org/abs/2405.15107)

    该论文提出了一个计算约束下量化算法稳定性检验难度的统一框架，将稳定性可检验性的研究从不可数无限空间的不可能结果扩展到任意数据空间。

    

    算法稳定性是学习理论中的一个核心概念，它量化了算法对训练数据微小变化的敏感程度。如果一个学习算法满足某些稳定性性质，这将带来许多重要的下游影响，例如泛化能力、鲁棒性和可靠的预测推断。因此，验证特定算法是否满足稳定性是一个重要且具有实际意义的问题。然而，近期的研究结果表明，在数据位于不可数无限空间（如实值数据）的设定下，仅凭来自未知分布的有限数据，对黑盒算法的稳定性进行检验是不可能的。在这项工作中，我们将这一问题扩展到更广泛的设定范围，其中数据可以位于任何空间——例如类别型数据。我们开发了一个统一的框架来量化检验算法稳定性的难度……

    arXiv:2405.15107v3 Announce Type: replace-cross  Abstract: Algorithmic stability is a central notion in learning theory that quantifies the sensitivity of an algorithm to small changes in the training data. If a learning algorithm satisfies certain stability properties, this leads to many important downstream implications, such as generalization, robustness, and reliable predictive inference. Verifying that stability holds for a particular algorithm is therefore an important and practical question. However, recent results establish that testing the stability of a black-box algorithm is impossible, given limited data from an unknown distribution, in settings where the data lies in an uncountably infinite space (such as real-valued data). In this work, we extend this question to examine a far broader range of settings, where the data may lie in any space---for example, categorical data. We develop a unified framework for quantifying the hardness of testing algorithmic stability, which es
    
[^450]: 使用原型特征进行梯度对齐的完全测试时间自适应

    Gradient Alignment with Prototype Feature for Fully Test-time Adaptation

    [https://arxiv.org/abs/2402.09004](https://arxiv.org/abs/2402.09004)

    在测试时间自适应中，我们提出了一种名为GAP的正则化方法，通过梯度对齐和原型特征，减轻了来自于错误分类伪标签熵最小化损失的不适当引导，显著改善了TTA方法。

    

    在测试时间自适应（TTA）的背景下，我们提出了一种正则化方法，称为梯度对齐与原型特征（GAP），它可以减轻由于错误分类伪标签的熵最小化损失而导致的不适当引导。我们开发了一个梯度对齐损失，以精确地管理适应过程，确保对某些数据进行的更改不会对模型在其他数据上的性能产生负面影响。我们引入了一个类的原型特征作为负面影响的代理测量。为了使在TTA约束下GAP正则化方法可行，即模型只能访问没有标签的测试数据，我们通过两种方式修改了其公式：用分类器的权重向量近似原型特征，不使用反向传播计算梯度。我们证明了GAP在各种数据集上显著改善了TTA方法，证明了其多功能性和有效性。

    arXiv:2402.09004v1 Announce Type: cross Abstract: In context of Test-time Adaptation(TTA), we propose a regularizer, dubbed Gradient Alignment with Prototype feature (GAP), which alleviates the inappropriate guidance from entropy minimization loss from misclassified pseudo label. We developed a gradient alignment loss to precisely manage the adaptation process, ensuring that changes made for some data don't negatively impact the model's performance on other data. We introduce a prototype feature of a class as a proxy measure of the negative impact. To make GAP regularizer feasible under the TTA constraints, where model can only access test data without labels, we tailored its formula in two ways: approximating prototype features with weight vectors of the classifier, calculating gradient without back-propagation. We demonstrate GAP significantly improves TTA methods across various datasets, which proves its versatility and effectiveness.
    
[^451]: 面向多约束安全强化学习的梯度塑形方法

    Gradient Shaping for Multi-Constraint Safe Reinforcement Learning

    [https://arxiv.org/abs/2312.15127](https://arxiv.org/abs/2312.15127)

    本文从多目标优化视角提出一个统一框架，并针对冗余与冲突约束条件提出梯度塑形（GradS）方法，显著提升了基于拉格朗日的安全强化学习算法在奖励和约束满足方面的训练效率。

    

    在线安全强化学习（RL）涉及通过与环境的交互，训练一个在满足约束条件的同时最大化任务效率的策略。在本文中，我们的重点在于解决求解多约束（MC）安全强化学习问题所面临的复杂挑战。我们从多目标优化（MOO）的视角来处理安全强化学习问题，并提出一个专为多约束安全强化学习算法设计的统一框架。该框架强调对源自约束的梯度进行调控。利用从该框架中获得的见解，并认识到冗余和冲突约束条件的重要性，我们提出了梯度塑形（GradS）方法，适用于一般基于拉格朗日方法的安全强化学习算法，以在奖励和约束满足两方面提升训练效率。我们大量的实验证明了所提方法的有效性。

    arXiv:2312.15127v2 Announce Type: replace  Abstract: Online safe reinforcement learning (RL) involves training a policy that maximizes task efficiency while satisfying constraints via interacting with the environments. In this paper, our focus lies in addressing the complex challenges associated with solving multi-constraint (MC) safe RL problems. We approach the safe RL problem from the perspective of Multi-Objective Optimization (MOO) and propose a unified framework designed for MC safe RL algorithms. This framework highlights the manipulation of gradients derived from constraints. Leveraging insights from this framework and recognizing the significance of \textit{redundant} and \textit{conflicting} constraint conditions, we introduce the Gradient Shaping (GradS) method for general Lagrangian-based safe RL algorithms to improve the training efficiency in terms of both reward and constraint satisfaction. Our extensive experimentation demonstrates the effectiveness of our proposed meth
    
[^452]: 基于深度非平稳核的时空点过程

    Spatio-temporal point processes with deep non-stationary kernels

    [https://arxiv.org/abs/2211.11179](https://arxiv.org/abs/2211.11179)

    本文提出一种基于深度神经网络的非平稳影响核，通过新颖的低秩分解高效建模非平稳时空点过程，兼顾计算效率与建模性能。

    

    点过程数据在现代应用中日益普遍，例如社交网络、医疗保健和金融等领域。尽管流行的循环神经网络（RNN）模型对点过程数据具有强大的表达能力，但由于其循环结构，它们可能无法成功捕捉数据中复杂的非平稳依赖关系。另一类流行的点过程数据深度模型基于用神经网络表示影响核（而非强度函数）。我们采用后一种方法，开发了一种新的深度非平稳影响核，可用于建模非平稳时空点过程。其主要思想是利用一种新颖且通用的低秩分解来近似影响核，从而通过深度神经网络实现高效表示、计算效率和更优的性能。我们还采用了一种新方法来保持非负性约束……

    arXiv:2211.11179v2 Announce Type: replace  Abstract: Point process data are becoming ubiquitous in modern applications, such as social networks, health care, and finance. Despite the powerful expressiveness of the popular recurrent neural network (RNN) models for point process data, they may not successfully capture sophisticated non-stationary dependencies in the data due to their recurrent structures. Another popular type of deep model for point process data is based on representing the influence kernel (rather than the intensity function) by neural networks. We take the latter approach and develop a new deep non-stationary influence kernel that can model non-stationary spatio-temporal point processes. The main idea is to approximate the influence kernel with a novel and general low-rank decomposition, enabling efficient representation through deep neural networks and computational efficiency and better performance. We also take a new approach to maintain the non-negativity constrain
    
[^453]: TimeGym：你的预测器能学到什么，又有什么是坏掉的？

    TimeGym: What Can Your Forecaster Learn, and What Is Broken?

    [https://arxiv.org/abs/2105.01404](https://arxiv.org/abs/2105.01404)

    TimeGym 利用生成规则已知的合成序列和“最优预测”标准答案，将预测误差分解为可学习与不可预测部分，并检测日期、目标、形状及平移响应等缺陷，从而以 0–100 记分卡揭示预测器真正学到了什么、哪里出了问题。

    

    一个预测可以得分很高却依然是错的：错在日期上、错在预测目标上、或出自错误的算法。仅凭误差本身，无法区分软件缺陷、模型学不会的模式、以及无人能预测的噪声。TimeGym 是一个面向预测管线的测试场（gym）：一个 Python 包，它在生成规则已知的合成时间序列上测试预测管线。因此每个测试用例都附带一份标准答案——即从历史数据出发任何人所能做出的最优预测——从而把管线的误差分解为“它错失的部分”和“本就不可预测的部分”。一张记分卡将这种分解转化为在十类序列、低噪声与高噪声两种设置下 0 到 100 的分数。TimeGym 还会检查预测是否携带所要求的日期、目标和形状，以及当历史数据发生平移时预测是否随之正确移动。三项研究检验了这些检查手段：在滞后-岭回归（lag-Ridge）管线中人为植入的四个缺陷全都产生了格式良好的预测，而修复其中一个反而使预测变差……（原文在此截断）

    arXiv:2105.01404v2 Announce Type: replace  Abstract: A forecast can score well and still be wrong: on the wrong dates, for the wrong target, or produced by the wrong algorithm. Its error alone cannot tell a software bug from a pattern the model cannot learn or from noise nobody could predict. TimeGym is a gym for forecasting pipelines: a Python package that tests them on synthetic series whose generating rules are known. Every test case therefore comes with an answer key, the best forecast anyone could make from the history, so a pipeline's error splits into what it missed and what was unpredictable. A scorecard turns that split into a score from 0 to 100 on ten kinds of series at low and high noise. TimeGym also checks that forecasts carry the requested dates, targets and shape, and that they move correctly when the history is shifted. Three studies test these checks. Four bugs placed by hand in a lag-Ridge pipeline all produced well-formed forecasts, and fixing one made forecasts wor
    
[^454]: 通过信息度量的下界贝叶斯风险

    Lower Bound on the Bayesian Risk via Information Measure. (arXiv:2303.12497v1 [cs.IT])

    [http://arxiv.org/abs/2303.12497](http://arxiv.org/abs/2303.12497)

    新提出一种方法计算贝叶斯风险下界，允许使用几乎任何信息度量，能提供与估计器无关的不可能结果。已应用于离散和连续参数问题，与最先进的技术进行了比较。

    

    本文关注参数估计，介绍了一种新的方法来计算贝叶斯风险下界。该方法允许使用几乎任何信息度量，包括Rényi的α，φ-分歧和Sibson的α-互信息。该 方法将分歧视为度量的函数，并利用度量空间和函数空间之间的对偶性。特别地，我们展示了通过马尔可夫不等式对其对偶进行上界限制，就可以用任何信息度量计算风险的下界。因此，由于分歧满足数据处理不等式，我们能够提供与估计器无关的不可能结果。然后将这些结果应用于涉及离散和连续参数的有趣问题，包括“捉迷藏”问题，并与最先进的技术进行比较。重要的观察是下界在样本数上的行为受到t的影响。

    This paper focuses on parameter estimation and introduces a new method for lower bounding the Bayesian risk. The method allows for the use of virtually \emph{any} information measure, including R\'enyi's $\alpha$, $\varphi$-Divergences, and Sibson's $\alpha$-Mutual Information. The approach considers divergences as functionals of measures and exploits the duality between spaces of measures and spaces of functions. In particular, we show that one can lower bound the risk with any information measure by upper bounding its dual via Markov's inequality. We are thus able to provide estimator-independent impossibility results thanks to the Data-Processing Inequalities that divergences satisfy. The results are then applied to settings of interest involving both discrete and continuous parameters, including the ``Hide-and-Seek'' problem, and compared to the state-of-the-art techniques. An important observation is that the behaviour of the lower bound in the number of samples is influenced by t
    
[^455]: 在线凸优化导论

    Introduction to Online Convex Optimization. (arXiv:1909.05207v3 [cs.LG] UPDATED)

    [http://arxiv.org/abs/1909.05207](http://arxiv.org/abs/1909.05207)

    本文将优化描述为一个过程，在实际应用中，采用在线学习的优化方法对复杂环境进行优化建模，并取得了引人注目的成就。

    

    本文将优化描述为一个过程。在许多实际应用中，环境太复杂，无法建立全面的理论模型并使用经典算法和数学优化。因此，采用一种学习的优化方法，在观察到问题的更多方面时通过经验进行学习是必要且有益的。将优化视为一个过程的观点在各个领域变得突出，并在建模和成为我们日常生活一部分的系统中取得了一些引人注目的成就。

    This manuscript portrays optimization as a process. In many practical applications the environment is so complex that it is infeasible to lay out a comprehensive theoretical model and use classical algorithmic theory and mathematical optimization. It is necessary as well as beneficial to take a robust approach, by applying an optimization method that learns as one goes along, learning from experience as more aspects of the problem are observed. This view of optimization as a process has become prominent in varied fields and has led to some spectacular success in modeling and systems that are now part of our daily lives.
    

