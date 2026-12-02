# 摘要

| Ref | Title | Summary |
| --- | --- | --- |
| [^1] | [Sequence-Level Score Centering Stabilizes Off-Policy LLM Reinforcement Learning](https://arxiv.org/abs/2612.02448) | 提出序列级得分中心化方法 SeqSC，通过减去每个 token 的期望加权得分并借助可选停止获得闭式期望权重，精确消除序列级离策略强化学习中 rollout 与训练引擎间的漂移，从而稳定 Seq-TIS、GSPO、TOPR 等方法。 |
| [^2] | [WASD: Writing Agents Steer Dreams](https://arxiv.org/abs/2612.02446) | 提出了WASD轻量级接口，让通用智能体通过选择性地重写世界动作模型所想象的未来来操控该模型，无需重新训练即可显著提升机器人从失败状态中恢复的成功率。 |
| [^3] | [Evaluating Open-Ended Decision-Making with LLM-as-Environment](https://arxiv.org/abs/2612.02437) | 本文受兵棋推演启发，提出由领域专家设计提示的“LLM裁判”来模拟长期模糊决策的展开结果，构建了低成本、可扩展且随模型进步而改进的开放式决策评估环境。 |
| [^4] | [Understanding how Island Connectivity Effects Lineage in Evolutionary Quantum Circuit Search](https://arxiv.org/abs/2612.02426) | 该研究在EXAQC异步神经进化框架中系统比较了六种岛屿拓扑结构对进化量子电路搜索的影响，通过基因组谱系追踪发现全连接拓扑能使新全局最优个体的后代以最少插入次数最快传播到各岛屿，而稀疏拓扑会减缓这种谱系扩散。 |
| [^5] | [Characterizing Latent Reasoning Dynamics in LLMs](https://arxiv.org/abs/2612.02425) | 该论文将大语言模型的词元级推理形式化为KV缓存前缀上的状态转移并用VAE压缩其高维动力学轨迹，首次直接观测到标准自回归LLM隐式地进行潜在推理，其轨迹表现为在误差盆地上的下降过程。 |
| [^6] | [TextPredOpt: A Testbed for LLM Predict-then-Optimize with Textual Information](https://arxiv.org/abs/2612.02419) | TextPredOpt是一个同时评估预测质量与最终决策成本的测试平台，用于衡量LLM与嵌入模型提取的文本信息能否真正改善“预测后优化”中的决策效果。 |
| [^7] | [The 48 Laws of LLM Power: Benchmarking and Mitigating Machiavellian Agent Advice](https://arxiv.org/abs/2612.02409) | 该论文提出48LawsBench基准，基于《权力的48条法则》系统评估LLM作为马基雅维利式有害战略顾问的风险，发现无防护情况下各模型使用高风险策略的回复比例差异巨大（约10%-67%）。 |
| [^8] | [Auditing Geometric Change in Grokking: Centroid Configuration versus Within-Class Geometry](https://arxiv.org/abs/2612.02402) | 该论文通过将激活分解为类质心与类内残差并分别进行干预和跨检查点重组，证明grokking过程中PH维数等几何统计量的变化主要源于类质心构型的改变，而非类内几何的变化。 |
| [^9] | [Long-Term Risks of Risk-Based Allocation](https://arxiv.org/abs/2612.02395) | 本文提出一个理论框架，揭示基于风险预测的支付分配机制会因服务提供方的战略性有利选择而失效，导致私人计划参保扩张和政府支付超出合理水平。 |
| [^10] | [Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes](https://arxiv.org/abs/2612.02380) | 该论文揭示模型间的共享错误和排名并非模型本身的固有事实，而是由标准答案、教师模型和评分者共同制造的——随着模型不断改进，独立错误被淘汰而共享偏差被集中，因此模型越好，其错误中由人类造成的成分就越多。 |
| [^11] | [Shorter Sequences, Faster Models: Sequence Length Compression as a Stackable Primitive for LLM Training and Inference](https://arxiv.org/abs/2612.02368) | 该论文提出仅需在嵌入层与transformer主干之间添加一个归一化-投影模块，即可让解码器式LLM在压缩序列上原生地进行预训练和推理（包括生成的token），无需重构生成流程或事后压缩，从而降低FFN、逐token投影及注意力开销。 |
| [^12] | [VMFSTREAM: An Online Memory for Story Discovery That Adapts to the News Stream at Two Time Scales](https://arxiv.org/abs/2612.02360) | 提出VMFSTREAM双时间尺度在线故事发现系统，通过离线适配句子编码器与von Mises-Fisher节点的无梯度流式更新，在数据流上零训练的情况下，以仅1.3 MB的状态和单CPU线程即可超越GPU上的现有方法。 |
| [^13] | [Image Robustness Does Not Imply Video Robustness: The Limits of Single-Frame Evaluation](https://arxiv.org/abs/2612.02350) | 研究发现，单帧图像损坏的鲁棒性排名只有在损坏效果在整个视频片段中共享时才能几乎完美地迁移到视频场景，否则单帧评估无法可靠预测视频鲁棒性。 |
| [^14] | [Learned Handed Frames for Chirality-Aware Equivariant Molecular Diffusion](https://arxiv.org/abs/2612.02346) | 该论文提出学习手性坐标系（LHF），利用三个有序辅助节点构建右手正交坐标系来条件化等变去噪器，使反射等变分子扩散模型无需修改骨干网络和扩散目标即可感知手性、保持立体构型一致并控制对映异构体比例。 |
| [^15] | [Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning](https://arxiv.org/abs/2612.02345) | 本文提出测地张量扩散（GTD）算法，通过在 k 近邻图上沿测地最短路径模拟随机游走并结合密度归一化校正，以简单且可扩展的方式估计数据集每一点处的局部黎曼度量张量，从而在弯曲流形数据上提供更可靠的距离度量。 |
| [^16] | [The Cross-Entropy Gap: Scaling Laws for Sign Descent and Gradient Descent](https://arxiv.org/abs/2612.02334) | 该论文通过在词频服从Zipf分布的线性二元语法模型上引入两阶段约化方法，推导出梯度下降与符号下降在交叉熵损失下的精确缩放定律，从而解释了Adam等类符号优化器在重尾数据上的关键优势。 |
| [^17] | [Elastic Coding: Robust Maximal Coding Rate Reduction under Label Noise](https://arxiv.org/abs/2612.02328) | 该论文首次系统研究了最大编码率缩减（MCR²）对标签噪声的鲁棒性，揭示了逐样本归一化是鲁棒性的关键机制，并提出了弹性编码方法以在标签噪声下实现鲁棒的最大编码率缩减。 |
| [^18] | [A PAC Theory of Post-Training: Feasibility, Compounding, and Internalization](https://arxiv.org/abs/2612.02327) | 该论文首次为大模型后训练建立了PAC学习理论，将后训练建模为仅能观测n个采样完成组均值奖励的rollout学习器，证明了Hoeffding精度限制（Theta(1/sqrt(n))）意味着比1/n更稀有的正确模式可在从未被采样时就已消失，并刻画了推理时计算预算对可学习性的乘性放大作用。 |
| [^19] | [Physical Robustness under Equation Corruption](https://arxiv.org/abs/2612.02324) | 该论文提出针对PDE代理模型应重新定义鲁棒性评估——以预测追踪正确输出变化（方向与幅度）的能力为标准，将变化目标误差分解为标称误差与敏感度失配，并证明高标称精度并不保证响应保真度。 |
| [^20] | [Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual](https://arxiv.org/abs/2612.02307) | 本文提出用跨层共享的数值基配合生成时自适应的低秩残差来压缩Gated DeltaNet的循环状态，节省11.4%的存储，并通过INT8量化实现9.17倍压缩，同时长上下文性能几乎无损。 |
| [^21] | [Alignment and Convergence Analyses of Gradient Flow in Two-Layer Convolutional Neural Networks](https://arxiv.org/abs/2612.02304) | 该论文通过对带求和池化的两层ReLU卷积网络梯度流动力学的分析，证明了训练早期激活信号块的滤波器会依据第二层权重符号与信号轴对齐至指定余弦值，为理解神经网络学会提取信号、忽略噪声提供了理论依据。 |
| [^22] | [Velocity Re-estimation Amplifies Motion Forecasting Errors under Tracking Noise](https://arxiv.org/abs/2612.02303) | 该研究揭示了在跟踪噪声下，速度重估计及其导出的加速度对运动预测的破坏远大于位置扰动（mAP相对下降28.1%对4.0%），并且证明通过在干净与受污染轨迹的等比例混合数据上训练，无需修改架构即可显著提升鲁棒性。 |
| [^23] | [GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots](https://arxiv.org/abs/2612.02290) | GigaEvo-Robotics 是一个智能体进化框架，通过结合编程智能体、执行轨迹驱动的程序优化与质量多样性搜索，自动开发、优化并复用机器人闭环控制器，并将经验沉淀为持久技能库，从而在仿真和真实机器人上完成长时程任务。 |
| [^24] | [TC-GNN-Flow: Relational Coupling Flows with Calibrated Intervals for Traffic Forecasting](https://arxiv.org/abs/2612.02281) | 该论文提出TC-GNN-Flow框架，将基于数据驱动图的时序卷积编码器与无求解器的耦合流时间模块相结合，并利用Flow-CQR共形化分位数回归校准提供可靠的预测区间，实现了高效且可校准的传感器网络交通预测。 |
| [^25] | [BlockDTW: Efficient, Parallel and Differentiable Time-Series Alignment for Neural Learning Systems](https://arxiv.org/abs/2612.02276) | BlockDTW 提出了一种分块式、可微分的时间序列对齐损失，通过将规整路径约束在块连接处，把 DTW 的复杂度从 O(N²) 降至 O(bN) 并支持并行计算，使其能够高效地作为神经网络中的损失函数使用。 |
| [^26] | [Copied and Perturbed: A String-Based Likelihood-Ratio Membership Inference Attack on LLM In-Context Table Synthesis](https://arxiv.org/abs/2612.02259) | 该论文提出了String-LRA攻击方法，通过检测LLM生成表格数据时对目标记录字符串的复制及微小数值扰动行为，实现了比传统特征空间攻击更有效的隐私成员推断。 |
| [^27] | [Supervised Learning with Hidden Correspondences](https://arxiv.org/abs/2612.02241) | 该论文提出了一个具有隐藏对应关系的监督学习通用模型，其中输入与标签的真实配对是给定二分图中的未知完美匹配，并证明学习的可行性由一个自然的谱量——拉普拉斯能量——所决定。 |
| [^28] | [Robust LLM-based User Simulation With Trained Latent-State Dynamics](https://arxiv.org/abs/2612.02238) | 该论文提出RUSTLeD概率框架及SNIS-EM算法，将在潜在状态标签上微调形式化为后验正则化的边际似然最大化，解决了LLM用户模拟器中潜在状态建模的不可解与不可辨识难题，从而提升模拟器面对新智能体时的策略外鲁棒性。 |
| [^29] | [Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems](https://arxiv.org/abs/2612.02229) | Lattice 是一个通过大规模合成预训练获得可迁移预测能力的表格基础模型家族，无需微调即可通过上下文学习适应新任务，在多个基准测试中超越了任务特定的表格方法，并与同等规模的表格基础模型相当，同时实现了预测精度与推理效率之间的良好权衡。 |
| [^30] | [Tabular Selective Attention](https://arxiv.org/abs/2612.02222) | 该论文证明了表格基础模型中基于温度的注意力锐化存在无法回避的固有权衡，而基于检索的上下文筛选仅以行相似度代理真实注意力，并据此提出一种新的模型无关的选择性注意力方法来同时克服两类上下文筛选的缺陷。 |
| [^31] | [STORK: STeps Or Reduced-precision Kernels?](https://arxiv.org/abs/2612.02199) | 该论文证明扩散采样器的精确ELBO可跨步分离，并推导出定量规律表明重用全精度采样时间表会按因子 $1+CV^2(\sqrt{\tilde r})$ 放大误差界，从而为近似去噪器是否需要专属采样时间表、以及在固定计算预算下应选择更多低精度步数还是更少全精度步数提供了理论依据。 |
| [^32] | [HyperTree: Scalable Unsupervised Hierarchy Discovery in Hyperbolic Space](https://arxiv.org/abs/2612.02190) | HyperTree 提出了一个完全无监督的双曲空间层次结构发现框架，通过闭式双曲最近公共祖先定义、基于 Dasgupta 代价的有界且尺度不变的可微层次化目标，以及样本复杂度保证，首次实现了可扩展至 ImageNet-1k 等大规模数据集的无监督层次化表示学习。 |
| [^33] | [Ultra-weak separable physics-informed neural networks](https://arxiv.org/abs/2612.02184) | 本文为可分离物理信息神经网络（SPINNs）提出了一种超弱形式，通过伽辽金测试函数与分部积分将网络所需导数阶数降至一阶，并将线性项化简为一维积分，从而在匹配条件下显著提升了求解偏微分方程的精度与内存效率。 |
| [^34] | [Invertibility aware Integration of Static and Time-series data: An application to Lake Temperature Modeling](https://arxiv.org/abs/2612.02175) | 该论文提出可逆性感知长短期记忆网络，通过融合可逆网络与LSTM来整合静态数据和时序数据，在实现湖泊温度剖面正向预测的同时逆向推断静态特征，从而提升湖泊温度建模的准确性。 |
| [^35] | [Level-Set-Guided CNN-Based Segmentation of CTPA Scans for Pulmonary Emboli Extraction](https://arxiv.org/abs/2612.02171) | 本文提出了一种集成新型自适应水平集（ALS）损失函数的深度学习分割方法，通过融合空间与边界信息，有效应对肺栓塞体积小、类别不平衡及标注数据有限等挑战，提升CTPA扫描中肺栓塞的分割精度。 |
| [^36] | [Robust Binary-Compressed Communication in Distributed Learning and the Optimality of SignSGD](https://arxiv.org/abs/2612.02170) | 本文证明了SignSGD基于梯度符号的多数投票聚合规则在无任何输入假设的情况下，即可容忍控制少于半数工作节点的全知共谋拜占庭攻击者，从而确立了该方法的拜占庭容错最优性。 |
| [^37] | [Duet-PRM: Factorizing Plan Reliability and Step Correctness in Process Reward Models](https://arxiv.org/abs/2612.02167) | 提出Duet-PRM，一种将计划可靠性与步骤正确性分解为两个独立奖励信号的生成式过程奖励模型，通过基于多次独立执行的全自动流水线构建监督信号，两者组合在数学推理的Best-of-N选择上持续优于任一单一信号。 |
| [^38] | [Logic Gate Graph Neural Networks with Exact Count-Preserving Rules](https://arxiv.org/abs/2612.02147) | 提出一种在训练和推理阶段均使用离散逻辑门的逻辑门图神经网络（LGGNN），可将训练好的网络精确转换为与模型完全一致的电路规则，并在七个图分类数据集上平均优于现有自解释GNN。 |
| [^39] | [Late Activation: A Better Reward-Diversity Trade-off for RL-Tuned Flow Models](https://arxiv.org/abs/2612.02142) | 该论文发现RL微调导致的图像多样性坍缩主要发生在最初几个高噪声采样步，据此提出“延迟激活”方法——采样时先由基础模型完成构图、仅在低噪声阶段启用微调适配器——无需重新训练即可大幅恢复多样性且几乎不损失奖励。 |
| [^40] | [Benchmarking Graph Self-Supervised Learning for Node-Level Tasks: Insights and a Strong Baseline](https://arxiv.org/abs/2612.02140) | 该论文在统一评估框架下对四种代表性图自监督学习方法进行了严格的基准测试，发现经过充分调优后，生成式方法（MaskGAE、GraphMAE）在线性探测协议下往往无法超越监督基线，而对比式方法（BGRL、GRACE）表现更为稳健，并由此提出了一个强基线。 |
| [^41] | [Beyond Heatmaps: Evaluating More Effective Feature Interaction Visualizations for Generalized Additive Models](https://arxiv.org/abs/2612.02132) | 本研究通过92名参与者的预注册实验证明，整合主效应与交互效应的累积显示比传统热力图更有效地帮助用户读取广义可加模型中数值特征与分类特征交互的组合贡献。 |
| [^42] | [Random-Split Accuracy versus Real Generalization: A Reproducibility Study of Machine Learning Models for Entrained Fraction Prediction](https://arxiv.org/abs/2612.02131) | 本文通过复现用于环状流携带液滴分数预测的 ANN 模型，揭示了随机训练/测试划分中同一实验装置数据泄漏会高估模型性能（复现所得 $R^2=0.878\pm0.045$ 远低于报告的 0.97），并强调应采用按实验装置划分的验证与不确定性量化来评估模型的真实泛化能力。 |
| [^43] | [Coherent Amortized Evidence Synthesis for Hierarchical Bayesian Models](https://arxiv.org/abs/2612.02128) | 提出 CAMEL 框架，通过学习每组对数边际证据的有限维基展开系数向量并仅用向量加法聚合，使分层贝叶斯推断在数据组的添加、删除、分区合并和超先验更新时无需重复昂贵积分即可精确重构后验。 |
| [^44] | [In-Context Calibration of AI-Generated Radio Maps from Sparse Measurements](https://arxiv.org/abs/2612.02118) | 本文提出ICC-AIRMap位置感知上下文校准方案，发现AI生成无线电图中的仿真到现实偏差是空间相关的场而非恒定偏移，并通过高斯过程或交叉注意力机制利用少量稀疏实地测量对其进行校正。 |
| [^45] | [Operator Learning for Data Assimilation and Unique Continuation in PDEs](https://arxiv.org/abs/2612.02102) | 该论文针对泊松、热传导、波动、Stokes和Helmholtz五类线性偏微分方程的数据同化与唯一延拓问题建立了算子学习理论框架，通过区分图范数与继承数据范数两种情形，推导了DeepONet、傅里叶/卷积神经算子、核回归和PCA-Net等模型的确定性逼近误差界及基于残差的误差估计。 |
| [^46] | [Beyond Fisher Information: The Geometry of Computational Recoverability](https://arxiv.org/abs/2612.02099) | 论文证明即使费舍尔信息完全相同的实验，其梯度吸引盆地的几何结构也可能不同，从而导致学习算法恢复信号的可靠性存在本质差异，并精确刻画了恢复失败概率随 Gram 失真以及训练时间随维度的标度律。 |
| [^47] | [High-density, conformable temporary tattoo electrodes enable decoding hand gestures from intrinsic hand muscles](https://arxiv.org/abs/2612.02083) | 该研究提出了一种用于高密度表面肌电图的干式临时纹身电极阵列，能够在动态手部运动中对小而深、排列紧密的手部内在肌进行稳定、无创、肌肉特异性的电活动记录，从而实现从手部内在肌解码手势。 |
| [^48] | [Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2612.02058) | 该论文揭示了大语言模型强化学习中训练-推理不匹配的两类问题——可通过权重刷新消除的滞后和刷新后依然存在的引擎差异，并证明有界重要性权重估计器存在由概率泄漏决定的偏差下限，从而统一解释了现有修正方法各自失效的原因。 |
| [^49] | [Looking Back to Forget: Self-Anchored Unlearning Along the Generation Trajectory of Diffusion Language Models](https://arxiv.org/abs/2612.02055) | 该论文揭示了用ELBO替代似然来对扩散语言模型做GA/NPO遗忘会因Jensen间隙偏差而失效，并提出沿模拟生成轨迹的单一顺序计算似然比的有序NPO（NPO-Ord），从而实现更具选择性的机器遗忘。 |
| [^50] | [Reusable Latent Reward Interfaces for Diffusion Alignment](https://arxiv.org/abs/2612.02052) | 该论文提出由LATENT CRITIC和LATENT BRIDGE组成的可复用潜变量奖励接口，能够直接在任意噪声水平的扩散潜变量上进行无需解码的人类偏好评估，并将异构潜变量空间对齐到共享规范表示，从而免去针对每种扩散架构重复进行大规模偏好训练的成本。 |
| [^51] | [ALPS: Annealed Local Penalties for Efficient Sobolev Regularization on Implicit Neural Representations](https://arxiv.org/abs/2612.02038) | 提出ALPS方法，通过邻域内网络输出方差近似梯度范数并随训练逐渐收缩邻域，实现隐式神经表示的高效Sobolev正则化，避免了昂贵的双重反向传播计算，且理论上收敛于网络Dirichlet能量。 |
| [^52] | [SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference](https://arxiv.org/abs/2612.02036) | SealKV通过将网格编码量化应用于“密封块”式的KV缓存，首次在低比特KV缓存压缩中同时实现了高质量、低内存占用和实测推理加速。 |
| [^53] | [Deep Hilbert--Galerkin Methods for Partially Observed Stochastic Control](https://arxiv.org/abs/2612.02035) | 该论文提出深度Hilbert–Galerkin方法（DHGM），通过学习无穷维HJB方程的解及其最优控制来求解部分可观测随机控制问题，并比较了概率分布空间上的八种特征映射。 |
| [^54] | [Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees](https://arxiv.org/abs/2612.02027) | 提出边界自适应贝尔曼路由（BABR）框架，在选择性风险与最低自动化覆盖率的双重约束下最小化多阶段 LLM 路由的期望轨迹成本，并提供有限样本部署保证。 |
| [^55] | [Does End-to-End Portfolio Optimization Always Need Constrained Decision-Focused Learning?](https://arxiv.org/abs/2612.02021) | 该研究发现，只做多约束会使协方差矩阵大部分元素的梯度为零、阻断学习信号，因此端到端投资组合优化无需让训练优化器与实际投资约束对齐，用无约束优化器训练反而更有效。 |
| [^56] | [World Action Models Are Strong Semi-Supervised Imitation Learners](https://arxiv.org/abs/2612.02020) | 世界动作模型可以通过少量视频-动作演示结合大量纯视频演示进行半监督后训练，其性能与全动作后训练相当，且无需推断动作，因为未来预测部分可以从海量视频中学习而动作读取部分只需少量动作数据。 |
| [^57] | [$\delta$-APO: Domain Adaptive Policy Optimization for Large Multimodal Learning](https://arxiv.org/abs/2612.02008) | 提出δ-APO方法，通过域差异奖励和兼容性奖励两种互补信号，在无需目标域标注和奖励模型的情况下，利用GRPO实现大型多模态模型的无监督域适应。 |
| [^58] | [RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding](https://arxiv.org/abs/2612.01990) | 提出了RIVET，一个免训练且无损的MoE大语言模型自推测解码框架，通过结合历史验证器反馈、路由器统计和路由器分数的三级决策层次构建稀疏草稿路径，有效加速推理并适应输入上下文与推测轮次的动态变化。 |
| [^59] | [Debiased Cache Hierarchy: Revealing Class Structure and Source Activation in Visual Cache Models](https://arxiv.org/abs/2612.01984) | 该论文提出免训练的“去偏缓存层次结构（DCH）”框架，通过屏蔽缓存源类别并分析剩余缓存质量的重新分配，揭示基于缓存的视觉模型响应中隐藏的类别竞争关系、有向层次结构以及随检索锐度变化的源激活现象。 |
| [^60] | [L-TSF: A Time Series Forecasting Model Designed via Logical Reasoning](https://arxiv.org/abs/2612.01977) | 本文从逻辑启发视角重新审视时间序列预测，提出TSF逻辑系统及句法表达能力、经验有效性、原子不可约性三大设计属性，并据此构建了基于大语言模型、采用三阶段训练流程的预测框架L-TSF。 |
| [^61] | [When to End, Which to Invoke Next: Transition-Aware Tokenized Procedural Memory for LLMs](https://arxiv.org/abs/2612.01955) | 提出TapMem框架，通过显式建模LLM分词化程序记忆中程序之间的交接转换机制，解决了程序链变长时下一步程序选择日益脆弱的问题，实现了单次生成中可靠的多程序连续编排调用。 |
| [^62] | [Use What Helps, Ignore What Doesn't: Utility-Aware One-Step Diffusion for Reference-Based Super-Resolution](https://arxiv.org/abs/2612.01952) | 该论文提出效用感知训练方法，通过一步期望最大化让模型自行选择最能降低去噪损失的参考图像进行训练，无需相关性标注，从而解决了参考超分辨率中的“参考坍塌”问题，使模型能从相关参考中充分获益并忽略无关参考。 |
| [^63] | [Physics informed Noise Priors for Conditional Generation of Turbulent Flow Fields](https://arxiv.org/abs/2612.01950) | 提出KSA-Diff模型，通过在噪声空间中引入包含湍流关键谱信息的物理先验，将多尺度谱结构嵌入扩散过程的退化过程，从而更有效地实现湍流流场的条件生成。 |
| [^64] | [KuaFu-Credit: Reward-Penalty Decoupling and Turn-Level Differencing for Credit Assignment in Long-Horizon RL with Lifelong User Memory](https://arxiv.org/abs/2612.01942) | 提出KuaFu-Credit框架，通过奖励-惩罚解耦与反事实回合级差分，解决了终身用户记忆长程多轮强化学习中的回合级信用分配难题。 |
| [^65] | [AD-EnKF with Adaptive Inflation for Data-Driven State Estimation](https://arxiv.org/abs/2612.01935) | 本文扩展了AD-EnKF目标函数，将原本需要人工调优的膨胀超参数与动力学系统参数进行联合估计，并通过平均场方法在线性高斯系统中分析了目标函数的渐近性质。 |
| [^66] | [Flow matching-based segmentation of non-Gaussian time series](https://arxiv.org/abs/2612.01927) | 该论文提出了一种基于流匹配的分割框架，利用特定状态的连续流模型，摆脱了对预设分布族、参数化动力学模型和人工低维统计量的依赖，实现对高维、非高斯、非平稳时间序列中持续动力学状态的精确建模与分割。 |
| [^67] | [Molecular Uncertainty Gradients: Exact Decomposition of Predictive Variance Onto Molecular Substructures](https://arxiv.org/abs/2612.01905) | 提出了分子不确定性梯度（MUG）方法，通过对集成预测方差关于原子表示求导，将模型的认知不确定性精确分解到原子和子结构层面，无需重新训练即可定位驱动预测不确定性的分子子结构。 |
| [^68] | [PickPack: Scaling Context Extension To Millions Of Tokens With Sparse Attention](https://arxiv.org/abs/2612.01902) | PickPack提出了一种基于稀疏注意力的免训练上下文扩展方法，可将大语言模型的上下文规模扩展至数百万token，同时解决分布外上下文嵌入和计算复杂度两大关键挑战。 |
| [^69] | [Response-aware trigger injection for MLLM copyright tracking](https://arxiv.org/abs/2612.01889) | 提出OriginTrace——一种响应感知的分层触发器学习框架，通过将触发器注入负责所有权响应的功能组件而非全局对抗优化模型，实现了衍生多模态大语言模型更稳定的版权溯源追踪。 |
| [^70] | [Uncertainty-Aware Classifier Accuracy Prediction under Prior Probability Shift](https://arxiv.org/abs/2612.01885) | 该论文提出了两类在先验概率偏移下进行分类器准确率预测的算法（基于代理量化器的重采样方法和贝叶斯方法），它们不仅能给出准确率的点估计，还能量化估计结果的不确定性。 |
| [^71] | [Who Is in the Image? Benchmarking Any Identity Anonymization in Multimodal Large Language Models](https://arxiv.org/abs/2612.01883) | 该论文提出了首个评估多模态大语言模型中任意个体身份匿名化的基准TUTUS，发现人脸模糊等免训练方法脆弱且易被绕过，并通过构建偏好数据集进行后训练对齐以实现更鲁棒的身份匿名化。 |
| [^72] | [Time-Reversal On-Policy Distillation for Video LLMs](https://arxiv.org/abs/2612.01875) | 该论文发现视频大语言模型虽在中间隐藏表示中编码了时间方向信息，却无法在最终预测中可靠表达，因此提出将视频倒放作为反事实监督信号进行在策略蒸馏，以增强模型对时间方向性的理解能力。 |
| [^73] | [Adaptive Hierarchical Robust Model Selection: The Cost of Certification under Grouped Evaluation](https://arxiv.org/abs/2612.01868) | 该论文提出A-HRMS方法，在标签昂贵、观测须分组且权重不等的评估场景下，利用时间一致置信界基于Brier风险对模型选择进行认证，支持保留全部模型、固定单一模型或随机抽取三种输出模式并控制鲁棒遗憾，在容忍度ε=.05下将所需评估的根比例从82.6%降至79.3%。 |
| [^74] | [PerturbAlign: Adaptive Multi-Reference Learning for Cell Perturbation Response Prediction with LLMs](https://arxiv.org/abs/2612.01864) | PerturbAlign提出了一个多参考学习框架，通过动态匹配与多参考奖励机制，使大语言模型能够在非配对的细胞扰动数据上训练，避免了固定随机配对引入的偏差，显著提升细胞扰动响应预测性能。 |
| [^75] | [A Hybrid Equivariant-Scalar Message Passing Framework for Geometric Molecular Graphs](https://arxiv.org/abs/2612.01844) | 该论文提出一种将等变局部更新与标量长程相互作用相结合的混合消息传递框架，在分子能量和力预测任务中实现了与完全等变模型相当的精度，同时大幅降低计算成本。 |
| [^76] | [Dual-Band Attention: Efficient LLM Inference With Lightweight Block Sparsity Estimation](https://arxiv.org/abs/2612.01823) | 提出无需训练的动态稀疏注意力机制 DBA，通过轻量级双频带采样估计块重要性和紧凑块掩码驱动硬件对齐的块稀疏计算，在长上下文预填充阶段相比 FlashAttention 2/3 实现最高 2.07 倍加速。 |
| [^77] | [Verify-Before-Fuse: Cross-Modal Compatibility Verification and Adaptive Fusion for In-the-Wild Multimodal Depression Detection](https://arxiv.org/abs/2612.01813) | 提出VeriFuse框架，借鉴大脑多感觉推理机制，在融合前先通过高斯证据估计与跨模态兼容性验证评估各模态证据的可靠性和一致性，再据此进行自适应融合，从而提升真实场景下视频博客多模态抑郁症检测的鲁棒性。 |
| [^78] | [Augmenting LSTM performance on financial time series forecasting via architecture search](https://arxiv.org/abs/2612.01811) | 该论文提出利用神经架构搜索（NAS）技术自动优化LSTM架构，使单一模型无需人工定制即可处理多种金融时间序列数据，并首次引入“带拒绝的分类”作为评估基准。 |
| [^79] | [Poetics: A Unified Training Framework for Generative Patient Models](https://arxiv.org/abs/2612.01795) | 提出Poetics统一训练框架，通过状态预训练、场景输出对齐和基于GRPO的结果分布优化三阶段“轨迹到分布”训练，使单一生成式患者模型能够补全缺失观测、预测未来临床结果并随新证据动态更新预测。 |
| [^80] | [Covers and Partitions: Overlapping Community Detection on Directed Graphs](https://arxiv.org/abs/2612.01791) | 本文在有向图上以统一协议将七种重叠社区检测方法与 Leiden 划分基线比较，发现只有 OSLOM 在低至中等混合度的植入重叠图上优于基线，且其优势完全来自额外添加的成员关系，但它仅恢复了不到一半的植入第二成员关系。 |
| [^81] | [AlignKV: Exact Evidence Recovery via Future-Use Distillation and Block-Aligned KV Selection](https://arxiv.org/abs/2612.01782) | 该论文提出AlignKV方法，发现KV缓存压缩中token级保留决策会导致“保留碎片化”问题，并通过以连续块为保留单元结合FullKV未来使用注意力蒸馏，实现了对UUID等低冗余关键证据的精确恢复。 |
| [^82] | [DART: Diffusion and AutoRegressive Modeling for Trace Reconstruction in DNA Data Storage](https://arxiv.org/abs/2612.01768) | 该论文提出DART框架，将扩散模型与自回归模型相结合用于DNA数据存储中的踪迹重建，通过扩散组件构建全局共识表示、自回归模块捕捉局部依赖，从而在复杂异构噪声下实现更准确的DNA序列恢复。 |
| [^83] | [A Multi-Modal Approach to 3D Shape Classification: Fusing PointNet and Multi-View Convolutional Neural Networks](https://arxiv.org/abs/2612.01763) | 该论文提出了一种双流多模态深度学习框架，通过融合PointNet提取的全局空间特征与基于预训练ResNet-18的多视图卷积神经网络（MVCNN）提取的视觉特征，克服单一模态方法在3D形状分类中的固有局限。 |
| [^84] | [PhantomGate: A compute-matched test of when unlabeled video pays off in surgical instrument segmentation](https://arxiv.org/abs/2612.01739) | 该论文提出PhantomGate计算量匹配对照框架，揭示手术器械分割中自训练方法的表观优势往往主要来自更长的训练时间（幻影增益）而非伪标注本身，并给出了未标注视频真正带来收益的公平评判标准。 |
| [^85] | [On Benchmarking Quantum Algorithms Without Quantum Computers](https://arxiv.org/abs/2612.01736) | 本文研究了无需量子计算机对量子算法进行基准测试的可能性，揭示了一种核心张力，并表明对于若干量子优势候选算法（如解码量子干涉测量、浅层QAOA和量子生成模型），某些经典可计算的量可以作为有意义的任务相关基准，直到计算它们变得与经典模拟同等困难为止。 |
| [^86] | [Certifying Remaining AUC with Selective Verification](https://arxiv.org/abs/2612.01729) | 该论文提出一种在有限审计预算下通过贪婪患病率扫描与选择性部分验证，为冻结评分与最优排序之间的AUC差距认证精确上界的方法，并证明其可在登记系统和NHANES等真实数据上判定评分是否存在超过0.01的剩余改进空间。 |
| [^87] | [Laying Off Experts: Domain-Conditioned Pruning of Mixture-of-Experts Models](https://arxiv.org/abs/2612.01722) | 该研究证实MoE模型的专家确实存在领域特化：基于领域自身排序剪除25%的专家仅使域内困惑度增加7%–15%（远优于随机剪枝的约52%），但移除超过约16%后任务准确率会显著下降，表明困惑度并非剪枝安全性的可靠指标。 |
| [^88] | [A Sealed Benchmark for Forecasting Training-Recipe Gains at Small Scale](https://arxiv.org/abs/2612.01714) | 该论文提出了一个密封的、有成本约束的基准测试，用于评估能否从少数已测量条件预测训练配方在小规模场景下的增益，发现预先注册的成对传输方法在所有数据划分上均告失败，而事后分析中基于语义描述符的最近探测样本复制方法表现最佳。 |
| [^89] | [Noise Effects of CD-1 Training near the Mode-Learning Transition in Restricted Boltzmann Machines](https://arxiv.org/abs/2612.01711) | 本研究通过连续时间Itô随机分析框架揭示，受限玻尔兹曼机CD-1训练中隐藏状态以条件均值替代采样方式的选择，决定了噪声是将模态学习相变抹平为平滑过渡还是延迟尖锐分岔，并将三种CD-1变体归为两类截然不同的噪声行为。 |
| [^90] | [Noise Stability Predicts Which Face Images Are Easy to Attack: A Benchmark of Fragility Estimators Across Face Recognizers](https://arxiv.org/abs/2612.01708) | 该论文提出“噪声稳定性”指标——仅需九次前向传播即可计算，能有效预测人脸图像在跨识别器迁移攻击下的脆弱性（偏Spearman相关系数达-0.68），显著优于现有的人脸图像质量评估方法，可用于提前筛选易受攻击的人脸图像。 |
| [^91] | [On the Statistical Convergence of Discrete Diffusion Models](https://arxiv.org/abs/2612.01701) | 本文在基于主方程的统一连续时间框架下证明了精确逐坐标后验足以消除因子分解误差并使生成流收敛于目标分布，同时在允许数据坐标相关的条件下推导出离散扩散模型期望总变差误差接近参数化的 $n^{-1/2}$ 非渐近收敛速率（至多相差一个对数因子）。 |
| [^92] | [Delivered Sooner: Learned Brevity Travels With a Reasoning Model's Feed-Forward Weights](https://arxiv.org/abs/2612.01699) | 研究发现推理模型“学会简洁提前停止思考”的能力主要编码在前馈（MLP）权重中——将该MLP更新在简洁模型与父模型之间双向移植即可恢复或消除大部分token节省，且这种更新改变的是答案被交付的时机而非答案本身是否可得。 |
| [^93] | [CP-MOPD: Consensus Policy-Guided Multimodal Multi-Expert On-Policy Distillation](https://arxiv.org/abs/2612.01698) | 提出CP-MOPD方法，通过专业知识感知的动态教师选择与共识引导的token掩码，使多个专家能在同一条学生生成轨迹上对不同token进行交错监督，实现细粒度的跨领域知识传递。 |
| [^94] | [TrajRoformer: Learning-based Sparse Trajectory Recovery without Dense Training Data](https://arxiv.org/abs/2612.01695) | 提出了TrajRoformer，一种无需大规模密集训练数据、可泛化到比训练轨迹更短采样间隔的基于学习的稀疏轨迹恢复方法。 |
| [^95] | [FIMOSS: Fair In-Context Learning via Multi-Objective Subset Selection](https://arxiv.org/abs/2612.01685) | FIMOSS将训练数据子集选择建模为多目标次模优化问题，通过选取仅占原始数据80%的子集即可在保持任务效果的同时提升上下文学习的预测公平性。 |
| [^96] | [A Hands-On Introduction to Modern Decoder-Only Transformers](https://arxiv.org/abs/2612.01682) | 本文通过追踪一条消息在现代仅解码器Transformer中的完整流程，结合方程、张量形状和可在CPU上训练的37万参数单文件PyTorch实现，提供了对现代大语言模型核心组件的实践入门讲解。 |
| [^97] | [Anisotropic Stochasticity for Inference-Time Scaling of Flow Models](https://arxiv.org/abs/2612.01677) | 该论文提出一种基于当前状态后验协方差来塑造噪声的各向异性随机微分方程框架，在保持流模型边缘分布的同时，使推理时的候选探索更加高效，从而提升奖励对齐效果。 |
| [^98] | [Known by Construction: Calibrating Model-State Instruments Against Models Whose State Was Installed, Hidden, or Never Present](https://arxiv.org/abs/2612.01670) | 本文构建了一组答案通过构造方式已知的模型作为校准基准，发现现有的模型隐藏偏好测量工具（如自我报告、激活方向等）均无法准确读出模型内部真实学到的状态。 |
| [^99] | [BitState: Language Modeling with Binary Parameters and Discrete States](https://arxiv.org/abs/2612.01664) | 提出BitState——一种所有参数严格为1比特、前向传播仅依靠位运算与整数算术（无浮点运算和激活函数）的自回归有限状态语言模型，通过直通估计实现端到端训练，并能以线性时间处理序列。 |
| [^100] | [Echo learning enables biologically plausible temporal credit assignment](https://arxiv.org/abs/2612.01652) | 提出回声学习（EL），通过“推理阶段+输入反转回声阶段”两次运行神经网络，无需BPTT即可实现空间与时间上均局部化的学习规则，恢复精确梯度且具有恒定内存开销，并可应用于任意网络架构。 |
| [^101] | [Few Anomaly Labels Are Better Spent on Training Than on Detector Selection](https://arxiv.org/abs/2612.01629) | 该研究发现，将少量已确认的异常标签用作分类器训练数据所带来的收益远大于用它们来挑选无监督异常检测器，并通过预注册协议和ADReal基准在328个表格任务上严格验证了这一结论。 |
| [^102] | [Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems](https://arxiv.org/abs/2612.01625) | 提出步骤丢弃训练法，通过让模型在不完整思维链上进行隐性推理、一步内隐式完成多个推理步骤，从而提升模型在更难问题上的显式推理能力 |
| [^103] | [E-NeuroNet: An Efficient 3D Convolutional Neural Network for Fast and Accurate Segmentation of Neuroimages](https://arxiv.org/abs/2612.01606) | 该论文提出了E-NeuroNet，一种高效的全3D卷积神经网络，通过将2D ResNeXt编码器扩展为带深度残差学习的3D编码器-解码器架构并采用基于求和的跳跃连接，在显著降低内存、计算和标注需求的同时实现了神经影像的快速准确分割。 |
| [^104] | [On the interaction of knowledge distillation and network growth](https://arxiv.org/abs/2612.01595) | 该研究首次形式化了知识蒸馏与网络增长之间的交互作用，发现蒸馏虽能在小规模下将网络增长的准确率损失约减半，但其增长特有的收益很小（低于1个准确率点），且主要受学生容量和训练预算的混杂影响。 |
| [^105] | [A Time Series is Worth 24 Features: Reading Time Series Shapes with Sparse Autoencoders](https://arxiv.org/abs/2612.01593) | 该论文提出利用调色板增强训练稀疏自编码器，将时间序列图表的特征分离为内容和风格两个特征库，从而解耦信号信息与颜色风格，并证明内容库承载了模型回答时间序列问题所需的主要信息。 |
| [^106] | [Beyond Point-wise Matching: Diversity-Aware Data Selection for Instruction Tuning via Gradient Subspace Optimization](https://arxiv.org/abs/2612.01578) | 该论文提出基于梯度子空间优化的数据选择框架GSO-DDS，通过受控扰动构建增强梯度矩阵提升影响估计的稳定性，并将传统逐点排序重新表述为基于设施选址函数的多样性感知集合优化问题，从而为指令微调筛选出既相关又多样的高质量数据。 |
| [^107] | [Engression: Modeling Principles, Recent Advances, and Applications to Time Series Forecasting](https://arxiv.org/abs/2612.01577) | 本文系统介绍了 Engression 这一基于神经生成器和能量损失的分布回归方法的建模原理与最新进展，并通过流行病学和空气质量预测的案例研究展示了其在单变量、多变量及时空时间序列预测中的有效性。 |
| [^108] | [RADA: Residual-Aware Dual Adaptation for Online Traffic Allocation in E-Commerce](https://arxiv.org/abs/2612.01571) | RADA提出了一种轻量级的残差感知双重自适应框架，通过将请求时决策与周期性对偶更新解耦，并结合自适应预条件与残差感知修正机制，高效解决了电商大规模在线流量分配中短视建模、计算开销高和缺乏前瞻性的问题。 |
| [^109] | [CSDD: Class-wise Shapley Contribution Dispersion for Free-Rider Defense in Federated Classification](https://arxiv.org/abs/2612.01544) | 提出CSDD方法，通过类别级Shapley贡献离散度从知识结构角度刻画每个客户端对特定类别知识的扩展或稳定贡献，从而有效识别联邦学习中精心伪造更新以规避现有检测的搭便车攻击者。 |
| [^110] | [ContextWorld: Benchmarking In-Context Dynamics Adaptation in Latent World Models](https://arxiv.org/abs/2612.01530) | 提出ContextWorld基准，通过在保持当前观测和未来动作不变的前提下改变交互历史的成对反事实评估，来衡量潜在世界模型无需权重更新即可利用交互历史适应环境动态的能力。 |
| [^111] | [Untruncated Mollification and Explicit PTF Lower Bounds for Non-Gaussian Component Analysis](https://arxiv.org/abs/2612.01527) | 该论文提出无需截断的软化技术与显式Gevrey-4/3截断函数，证明了即使在没有绝对连续性或卡方等分布假设的情况下，非高斯分量分析对任意度数的多项式阈值函数测试仍需要 d^((1/4−c)m) 的样本量下界。 |
| [^112] | [Reachability and Cutting Planes for Exact Graph Learning](https://arxiv.org/abs/2612.01523) | 该论文提出将给定条件集下的连通性建模为小型状态图中的可达性问题，用闭包不等式与按需分离的割不等式取代原有的最小长度编码，从而为精确图学习提供更紧的线性松弛并能在更大规模图上证明最优性。 |
| [^113] | [A Bayesian Approach to Reference Open-set Label Shift Estimation with Dynamic Adaptation](https://arxiv.org/abs/2612.01484) | 该论文提出了自适应贝叶斯框架R-OOD-FMAPLS，通过高维狄利克雷分布联合建模ID类别先验与OOD比例，并借助带自适应狄利克雷正则化的MAP-EM算法动态估计，无需重新训练即可在标签偏移与OOD样本共存时准确估计测试时先验。 |
| [^114] | [RISE-DMD: Reward-Improved Self-Evolving Distribution Matching Distillation for Black-Box Reward Optimization](https://arxiv.org/abs/2612.01483) | 该论文提出RISE-DMD，通过引入奖励分数学习奖励改进的边际速度场，将黑盒奖励优化融入分布匹配蒸馏，并使学生分布与目标分布自演化地共同提升。 |
| [^115] | [Explaining Knowledge Utilization in Heterogeneous GNNs for 3D Semantic Scene Graphs](https://arxiv.org/abs/2612.01472) | 提出了一个诊断评估框架，用于系统量化知识增强型异构图神经网络在3D语义场景图推断中的知识利用程度，以判断预测结果究竟真正依赖于整合的知识图谱语义先验，还是仅仅利用了传感器数据的相关性。 |
| [^116] | [Pruning Redundant Literals in Tsetlin Machines via Minimal Co-Firing Clauses](https://arxiv.org/abs/2612.01468) | 提出最小共同激活反馈（TM-MCAF），以每个训练样本中最小的正确触发子句为局部参考来引导共触发子句删除冗余文字，从而在不牺牲准确率的情况下显著缩减Tsetlin机的子句大小和模型规模。 |
| [^117] | [On fast hyperparameter transfer across width and training horizon](https://arxiv.org/abs/2612.01449) | 本文首次证明固定训练时程下的二阶张量程序主定理，给出 $\mu$P 中全连接多项式网络损失与最优超参数随模型规模 $n$ 以 $n^{-1/2}$ 速率的精确收敛，并指出固定时程渐近分析不足以解释 $\mu$-迁移的计算收益。 |
| [^118] | [From Subspaces to Manifolds: Local Range-Null Decompositions for Domain Generalization](https://arxiv.org/abs/2612.01445) | 该论文提出在归一化嵌入的单位超球面上构建局部“值域-零空间”分解场，以替代单一的全局分解，从而能够跟随方向随类别变化的域偏移，提升域泛化性能。 |
| [^119] | [GyroSplat: Direct and Differentiable Linear Representations of Plasma Turbulence](https://arxiv.org/abs/2612.01444) | 提出GyroSplat，一种受高斯泼溅启发、直接可微的线性压缩表示方法，将等离子体湍流场表示为独立高斯-伽柏泼溅的加权和，从而高效压缩五维陀螺动力学聚变模拟产生的海量数据。 |
| [^120] | [QuadML: A General-Purpose, Open-Source Executable Machine Learning Framework for Tabular Data](https://arxiv.org/abs/2612.01423) | QuadML是一个开源、无需编程的桌面应用，通过统一的引导式图形化工作流为表格数据提供分类、回归、生存分析和聚类四大任务的端到端机器学习支持，从数据清洗到评估解释与报告全流程覆盖，并借助任务感知的组合搜索每次运行最多可探索36,000种流水线配置。 |
| [^121] | [Less Random, More Incoherent: Greedy Hadamard Alignment for LLM Quantization](https://arxiv.org/abs/2612.01389) | 提出免训练的贪心Hadamard对齐（GHA）方法，利用校准数据构建带符号置换预条件子以替代随机符号翻转，从而提升大语言模型量化后的质量，其中在KV缓存量化中收益最强。 |
| [^122] | [Self-Consistent Mixture Marginals for Lookahead Active Learning and Experimental Design](https://arxiv.org/abs/2612.01381) | 该论文揭示了在前瞻式主动学习与NMC式贝叶斯实验设计中使用独立参考边缘分布会引入候选相关的边缘漂移、可能逆转获取排序并分流有限后验样本，并提出与候选共享同一后验样本的自洽混合边缘分布来解决这一问题。 |
| [^123] | [Geometric Subspace Learning for Domain Generalization](https://arxiv.org/abs/2612.01377) | 提出一种仅在训练阶段生效的领域泛化正则化方法，通过可学习线性投影将类内偏差映射到零空间并锚定类质心于行空间，训练后该投影可与分类头融合为单一矩阵，使部署模型在参数量、计算量和延迟与基线完全一致的前提下提升泛化能力。 |
| [^124] | [CounterStrike-25K: A Large, Multi-View Gameplay Dataset for Multi-Agent Imitation Learning & Shared World Modeling](https://arxiv.org/abs/2612.01376) | 该论文发布了 CounterStrike-25K——一个包含约 25,000 小时专业《反恐精英 2》游戏内容、具备十个同步第一人称视角及丰富标注的大规模数据集，旨在推动多智能体模仿学习与共享世界建模的研究。 |
| [^125] | [Circularly Sliced Transport Couplings for Riemannian Flow Matching](https://arxiv.org/abs/2612.01362) | 本文提出GeoSliM方法，通过将流形数据切片映射到圆上并利用圆最优传输构建候选耦合，以O(LN log N)的时间复杂度为黎曼条件流匹配高效搜索低测地线代价的端点耦合。 |
| [^126] | [Interpretable Differentially Private Continual Learning with Prototype-Based Classifiers](https://arxiv.org/abs/2612.01358) | 该论文提出了一个基于预训练骨干网络的差分隐私原型持续学习框架，每个类别由单个DP原型表示并通过共享嵌入空间中的最近原型分类进行预测，无需存储样本即可同时实现隐私保护、抗灾难性遗忘和内在可解释的决策规则。 |
| [^127] | [A Smartphone Photoplethysmography Foundation Model for Multidimensional Health Assessment](https://arxiv.org/abs/2612.01357) | 本研究提出了首个基于智能手机摄像头PPG的基础模型，通过对5万余人、超53万次测量数据的预训练，仅用单一表征即可预测40种健康结果，并在心脏代谢和肾脏疾病评估中优于现有PPG基础模型。 |
| [^128] | [CoG-Bio:Adapting Vision Foundation Models for Structured Ultrasound Biometry](https://arxiv.org/abs/2612.01347) | 提出CoG-Bio框架，将冻结的DINOv3视觉基础模型通过两个互补的低秩适配预测器（MRP与IAP）适配为单一多任务系统，实现覆盖胎儿、心脏和血管解剖的九项超声生物测量任务的精确标志点定位与一致测量几何。 |
| [^129] | [Boundary Accuracy Does Not Predict Grading Correctness: A Controlled Error-Injection Study, Metric Audit and Pre-Registered Verdict on Meibomian Gland Segmentation](https://arxiv.org/abs/2612.01345) | 该研究通过在 999 个真值掩码上注入 17 类受控误差（33,277 次试验）并辅以预注册的决策感知损失测试，证明睑板腺分割的边界精度指标（如 Dice/IoU）并不能预测 MGD 临床分级的正确性，呼吁该领域转向决策感知的评估与训练方式。 |
| [^130] | [Reliable evaluation for small molecule machine learning](https://arxiv.org/abs/2612.01328) | 该论文提出基于最大公共边子图（MCES）距离的交叉验证划分方法，使小分子模型的评估更贴近真实应用领域，揭示了现有划分方法的数据泄露风险，并发现强基线模型在常用数据集上优于大多数基础模型。 |
| [^131] | [Spectral Control for LatentMoE](https://arxiv.org/abs/2612.01316) | 本文将 Spectron 的谱范数控制方法扩展到 LatentMoE 架构，通过考虑专家间低秩因子的共享特性并自适应调节学习率来稳定大规模训练，在三个模型规模上相比 Muon 将验证困惑度降低了 1.3%–1.5%。 |
| [^132] | [Verified Numerics from Natural Language: Teaching a Small Language Model to Write Groundwater-Flow Solvers](https://arxiv.org/abs/2612.01303) | 小语言模型通过在廉价程序化生成、并经收敛性验证器数值验证的求解器数据上微调，能够从纯英文问题描述中编写出正确的地下水流数值求解器，性能可媲美更大的模型。 |
| [^133] | [Recall Before Glimpse: A Memory-based Device-Cloud Collaborative System for Online Video Understanding on Mobile Devices](https://arxiv.org/abs/2612.01295) | 提出了Muse——一种基于记忆的设备-云协同系统，通过持续维护查询无关视觉标记的紧凑云端记忆，优先从记忆生成响应、仅在必要时上传额外帧，从而在受限上行带宽下实现移动设备上高效的在线视频理解。 |
| [^134] | [Causality-Adjusted Data Augmentation for Domain Continual Medical Image Segmentation](https://arxiv.org/abs/2612.01293) | 提出CauAug框架，通过TDAHS因果干预策略将局部纹理和域特定特征识别为混杂因素，并配合CKNet和FTGen两种因果性数据增强方法，同时消除域持续医学图像分割中新旧知识的偏差。 |
| [^135] | [TKRL: Targeted Knowledge Rectification Learning Against Teacher-Originated Defects in Domain Continual Segmentation](https://arxiv.org/abs/2612.01292) | 本文提出TKRL框架，通过探测增强类蒸馏和方差引导的掩码自编码器两个模块，探测并纠正领域持续分割中旧教师模型的知识空白与偏差等固有缺陷，从而避免缺陷传播并缓解灾难性遗忘。 |
| [^136] | [Small RRAM, Large Network: A Small RRAM Crossbar Can Execute Large Neural Networks](https://arxiv.org/abs/2612.01290) | 该论文提出一种无需重新编程的框架，通过在单个小型RRAM交叉阵列中存储共享基向量库并以数字方式结合各层系数来执行超出其容量的大型神经网络，同时借助感知变化的正则化器和校准的提前退出机制应对电导变化噪声，从而恢复推理准确率。 |
| [^137] | [Sharp worst-case Kurdyka--{\L}ojasiewicz exponents for deep matrix factorization](https://arxiv.org/abs/2612.01289) | 本文为深度矩阵分解建立了尖锐的最坏情况KŁ指数，在无需平衡性假设、仅要求首尾因子算子范数有界的条件下，证明了指数为 $1-1/(2L)$ 的KŁ不等式，并证明当每层维度超过目标秩时该指数是精确的。 |
| [^138] | [CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling](https://arxiv.org/abs/2612.01288) | CARVE是一个KV缓存重用系统，通过任务感知的文本块对级跨块修复、选择性重计算和KV缩放，在保留关键跨块交互的同时大幅降低RAG的首token生成延迟并提升缓存重用效率。 |
| [^139] | [Accelerating Dynamical Systems Simulation via Modified-Equation-Aware Learning](https://arxiv.org/abs/2612.01280) | MEAL 通过后向误差分析在训练阶段让向量场匹配所选积分器的修正方程，使推理时使用廉价的低阶积分器即可达到高阶精度，并针对分子动力学证明了蛙跳积分固有的动量相关误差可通过处理型蛙跳积分器消除。 |
| [^140] | [SGCT: Spherical GCN-Transformer for Acoustic Source Counting on Time series of Steered Response Functions](https://arxiv.org/abs/2612.01279) | 提出SGCT端到端架构，直接从复值导向响应函数图中估计声源数量，结合图卷积网络捕获空间几何和Transformer编码器建模时间动态，在高混响环境中取得0.919的宏F1分数，显著优于经典方法。 |
| [^141] | [The Price of Imperfect Process Rewards: Bias Floors and Finite-Budget Reversals](https://arxiv.org/abs/2612.01277) | 本文从理论上证明了不完美过程奖励模型与无偏结果反馈之间存在有限预算下的极小极大遗憾反转：小预算时过程反馈更优、大预算时结果反馈更优，且交叉预算规模随步数H和偏差b按Θ(H²/b²)缩放。 |
| [^142] | [Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization](https://arxiv.org/abs/2612.01273) | 该论文系统评估了 MoE 语言模型在低通信分布式训练方法 DiLoCo 下的预训练表现，发现 MoE 相比同等激活规模的稠密模型仅需付出很小的额外代价（验证损失约 0.02–0.03），表明在低频同步下专家路由具有较好的稳定性。 |
| [^143] | [TARS: Transferable Assembly of Reusable Subtasks via Reinforcement Learning](https://arxiv.org/abs/2612.01269) | TARS 通过强化学习中的复合奖励函数，使视觉语言模型能够动态组装可复用、格式可验证的子任务，在无需人工标注轨迹或语义验证器的情况下实现可自动检查的组合推理并具备跨任务迁移能力。 |
| [^144] | [How Do RNNs and Transformers Divide Labor in Hybrid Language Models?](https://arxiv.org/abs/2612.01267) | 揭示了混合语言模型中线性RNN通过链式局部移位与跨块状态传输构建消歧键、全局注意力读取值形成分工的机制，并据此设计出将循环状态存储从48.0 MiB降至12.4 MiB、同时与Qwen3.5-4B保持98%以上下一词元一致率的HybridGDN-FLA架构。 |
| [^145] | [Liquid Reinforcement Learning-Based Beamtracking in RIS-empowered Wireless Networks](https://arxiv.org/abs/2612.01265) | 本文创新性地将液态神经网络与脉冲神经网络引入强化学习框架，将RIS相位自适应建模为一步超前预测控制，实现动态无线环境下的预测性波束跟踪，并基于射线追踪仿真建立了系统的评估方法。 |
| [^146] | [AttnEx: Sparse-Attention Indexing with Per-Layer Head Allocation and Streaming Top-k](https://arxiv.org/abs/2612.01233) | AttnEx根据各层注意力覆盖率自适应分配索引器头数，并将键评分与精确top-k选择融合为流式处理，仅用约15个头即可达到64/32头索引器的质量，同时加速长上下文推理并节省GPU显存。 |
| [^147] | [Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case](https://arxiv.org/abs/2612.01230) | 本文首次确定了半离散情形下小批量最优传输中期望批量计划与总体最优计划之间误差的精确渐近速率，证明平方 2-Wasserstein 误差乘以 $k^{3/2}$ 收敛到由 Laguerre 单元、源密度与对偶权重协方差决定的显式常数 $4\Lambda/(3\sqrt{\pi})$。 |
| [^148] | [Joint Adversarial-Reactive Diffusion for Safety-Critical Scenario Generation](https://arxiv.org/abs/2612.01195) | 该论文提出联合对抗-反应扩散模型（JARD），在时间片段内同时生成对抗性机动与相应的规避响应，从而为自动驾驶系统生成更真实、更具挑战性且可规避的安全关键测试场景。 |
| [^149] | [LiSC: Lesion-Size-Stratified Compression Analysis Shows Small Lesions Vanish While Dice Stays Flat in White Matter Hyperintensity Segmentation](https://arxiv.org/abs/2612.01194) | 该研究揭示白质高信号分割模型压缩后Dice系数几乎不变但小病灶召回率大幅下降，提出应采用病灶尺寸分层召回率评估压缩模型，并发现移除U-Net最深阶段在匹配参数下获得最佳小病灶召回率。 |
| [^150] | [FedReCall: Recalling Client-Specific Directions in Federated LoRA Fine-tuning](https://arxiv.org/abs/2612.01189) | 提出FedReCall客户端私有插件，通过将联邦LoRA微调中被稀释的客户端特定方向存入私有冻结缓存并借助低秩旁路召回，解决任务异构下方向稀释导致客户端适配信号丢失的问题。 |
| [^151] | [Evaluating Jev-Style Decision Models Against LLM Judges for Data Selection](https://arxiv.org/abs/2612.01182) | 该论文首次检验Jev式决策模型输出的概率能否预测其所选数据的质量，并在高质量数据选择任务上将其与各类LLM裁判进行系统比较。 |
| [^152] | [QWER: Quantized Weights and Errors in Reasoning at Three Bits](https://arxiv.org/abs/2612.01177) | 本文发现三比特量化的推理模型在自身推理轨迹上校准后，成本上升几乎完全源于准确率下降而非输出变长，并尝试用量化与全精度模型间的 token 级散度重加权 GPTQ Hessian 来修复这一损失。 |
| [^153] | [Neural Engineering with Weight-Space Programming: Efficient Tabular Predictors Built by LLMs](https://arxiv.org/abs/2612.01168) | 提出CoreTab权重空间编程框架，让LLM智能体在禁止拟合的契约下直接根据训练数据设计稀疏ReLU网络的每一个权重，无需任何优化训练，部署时不需要LLM、训练数据或缓存，在30个二分类任务上实现了准确率与推理时间的帕累托最优。 |
| [^154] | [Privacy-Preserving Hierarchical Forecasting](https://arxiv.org/abs/2612.01166) | 提出联邦层次化预测框架FHF，将联邦学习与协调者辅助的分布式预测协调相结合，在提供正式隐私保证的同时，实现与集中式线性协调代数等价的层次一致性预测。 |
| [^155] | [Approaching the Bit Limit: Lossless Latent Compression with Rate-Verifiable Environments](https://arxiv.org/abs/2612.01165) | 本文构建了语义熵可精确计算、速率可验证的受控视觉环境，使学习型无损压缩方法能够以已知理论下界为基准进行量化评估与诊断。 |
| [^156] | [Learning Quantum Circuit Structure for Born Machines with a Generative Transformer](https://arxiv.org/abs/2612.01136) | 该论文提出G-QCBM模型，将生成式Transformer的电路自动生成能力从能量最小化拓展到分布匹配，通过回放缓冲区和模仿学习自动优化量子电路Born机的电路结构，从而克服手工设计结构无法优化及贫瘠高原的问题。 |
| [^157] | [Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency](https://arxiv.org/abs/2612.01130) | 本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。 |
| [^158] | [Bertsimas-Sim Optimized Cauchy Lasso Regression](https://arxiv.org/abs/2612.01121) | 该论文提出BOCLR模型，利用Bertsimas-Sim鲁棒优化框架对柯西Lasso回归进行改进，在保留柯西重尾噪声建模能力的同时显著增强了对异常值的鲁棒性。 |
| [^159] | [LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series](https://arxiv.org/abs/2612.01103) | 该论文提出 LagFormer，通过在对数滞后轴上利用自相似性和谐波梳机制，直接从稀疏且不规则采样的时间序列中回归估计周期，摆脱了传统基于频率网格搜索方法的局限。 |
| [^160] | [LaVA: Flexible Machine Unlearning through Learnable Vector Arithmetic](https://arxiv.org/abs/2612.01098) | LaVA将机器遗忘分解为遗忘向量与保留向量，通过可学习的逐层缩放系数在低维空间中重新组合，即使保留数据仅有5%也能实现稳定的遗忘与保留，并采用JS散度更准确地评估输出分布层面的遗忘效果。 |
| [^161] | [Fine-Tuning GridSFM Efficiently: Low-Rank Adaptation of Neural Surrogates for AC Optimal Power Flow](https://arxiv.org/abs/2612.01088) | 该研究证明，利用LoRA低秩适配器对电网基础模型GridSFM进行参数高效微调，仅需训练不到4%的参数即可将交流最优潮流的平均发电成本误差降低约60%，为共享骨干网络配合电网专用适配器的实际部署提供了可行路径。 |
| [^162] | [Where Greedy Evaluation Noise Comes From: Request Order, Compile Cache, Device, and Server State in vLLM on Blackwell GPUs](https://arxiv.org/abs/2612.01085) | 该论文通过预注册实验分解了 vLLM 在 Blackwell GPU 上进行贪婪（温度为零）评估时不可重复的噪声来源，发现在同一 GPU 上热重启几乎不翻转答案，但更换 GPU 设备会翻转 3.8-5.0% 的评分结果，同时揭示了输出预算截断和评估工具随机性等隐患，挑战了贪婪评估天然可重复的普遍假设。 |
| [^163] | [Feature-Based Knowledge Distillation for Lightweight Vibration Sensing and Bearing Anomaly Detection](https://arxiv.org/abs/2612.01083) | 本文提出利用基于特征的知识蒸馏训练仅含2,841个参数的轻量化自编码器，在PRONOSTIA轴承异常检测任务中显著提升了准确率和F1分数，同时保持极低的计算开销。 |
| [^164] | [What's in the Bottle? A Survey and Roadmap of Concept Bottleneck Models](https://arxiv.org/abs/2612.01077) | 本论文系统综述了概念瓶颈模型（CBM）领域的研究现状，提出了统一的分类体系对现有方法进行归类，识别出核心组件与挑战，并为该范式的未来发展指明了方向。 |
| [^165] | [DIAL: Diffusion Post-Training for Inference-Time Adjustable Alignment by Reward Importance and Strength](https://arxiv.org/abs/2612.01075) | 提出DIAL在线后训练方法，通过奖励重要性和强度两个推理时可调节的控制量，训练出单一扩散模型，实现灵活可调的奖励对齐与专业化程度控制。 |
| [^166] | [A Vision Model for Localisation and Motion Prediction in Autonomous Guidewire Navigation](https://arxiv.org/abs/2612.01074) | 该论文提出了一种基于透视图像的视觉流程，通过在导丝尖端后方固定距离处放置节点实现无标记定位，并预测其未来三帧运动，其中带图头的 ResNet-18 定位器表现最佳，其运动预测优于 DINOv3 和基于运动学规则的方法。 |
| [^167] | [Beware of Sharp Minima: Loss Landscape Geometry Predicts the Generalizability of Hydrological Models](https://arxiv.org/abs/2612.01073) | 该论文提出损失景观的几何形态（尖锐或平坦的极小值）可以预测水文模型在气候变化下的泛化能力，并首次将锐度感知最小化（SAM）技术引入水文学领域，在CAMELS基准数据集上验证了其有效性。 |
| [^168] | [Does Cross-Panel Pretraining Transfer Under Marker Heterogeneity? A Large-Scale Empirical Study in Clinical Flow Cytometry](https://arxiv.org/abs/2612.01058) | 该论文通过在112项公开研究、89,324个样本、525种不同标记物面板上预训练编码器的大规模实证研究，系统考察了流式细胞术预训练表征在标记物异质性与批次效应下的跨面板迁移能力，包括面板零样本临床任务和测试时移除标记物的鲁棒性分析。 |
| [^169] | [Convergence Rates of GP-UCB with Estimated Covariance Parameters](https://arxiv.org/abs/2612.01049) | 本文证明在贝叶斯设定下对Matérn核协方差参数进行顺序极大似然估计不会阻碍GP-UCB的无遗憾收敛，并揭示了方差与长度尺度估计误差可相互补偿、收敛速率还取决于最大采集值对真实最优值的低估程度这一新机制。 |
| [^170] | [Regularized Online Residual RL for High-Dimensional Action Chunks](https://arxiv.org/abs/2612.01035) | 该论文提出RRL-AC方法，通过保守评论家正则化、集成悲观估计与自适应锚定等正则化手段缓解高维动作块空间中的Q值高估问题，并借助异步执行与VLA计算卸载实现3.1倍经验吞吐量和87倍更新吞吐量的提升。 |
| [^171] | [Do Longer Site Histories and Neighbour Data Add Up? Overlapping Information In Short-term Photovoltaic Forecasting and Sample-conditioned Input Gating](https://arxiv.org/abs/2612.01034) | 本研究通过2×2×2受控因子实验发现，更长的站点历史数据与邻近站点数据在短期光伏预测中存在信息重叠，两者收益并非简单叠加——当邻近站点数据可用时，更长历史数据带来的边际收益显著减小。 |
| [^172] | [Supervised Hebbian Class Networks: Regression Without Backpropagation](https://arxiv.org/abs/2612.01030) | 本文提出利用预测误差符号引导各层赫布更新的监督式赫布类网络，实现了无需反向传播的曲线拟合、图像隐式表示及自编码器图像生成。 |
| [^173] | [Exact Fits, Unstable Loops: Finite-Step Distribution Matching with Rebuilt Targets](https://arxiv.org/abs/2612.01025) | 本文揭示了分布匹配策略更新中“拟合—重建”循环的不稳定性：即使有限步内层拟合能在不动点精确命中目标，不同步长调度仍会导致谱半径相差悬殊（约0.81对比5.70），且这种放大效应仅在目标每轮重建而非锁定时出现。 |
| [^174] | [Inference-time noise as a control axis for frozen diffusion models](https://arxiv.org/abs/2612.01015) | 该研究将扩散模型推理时的噪声幅度提升为一个控制变量，通过最优控制推导出的双参数修正器（仅需在标准DDPM采样器中修改两行代码），即可在冻结网络、无需重训练的情况下重塑生成分布，例如在Boltz-2中可调控双态蛋白在开放与封闭构象间的生成比例达23%。 |
| [^175] | [Embedded Neural Belief Propagation: More Dimensions, Better Beliefs](https://arxiv.org/abs/2612.01012) | 本文提出嵌入式神经置信传播（E-NBP），通过将信道信息嵌入$d$维向量并沿Tanner图传播向量消息，在保持低复杂度的同时融合高维表示的表达能力，在CCSDS(128,64)码上以远低于Transformer译码器的计算量实现了更优的译码性能。 |
| [^176] | [Direct, Proxy, or Joint? Tracing Compression-Induced Fairness Drift in LLMs with Harsanyi Interactions](https://arxiv.org/abs/2612.01009) | FairDrift利用Harsanyi交互将大语言模型压缩引发的公平性漂移分解为敏感属性直接作用、任务属性代理作用和两者联合作用三条路径，发现代理漂移在55%的模型-数据集组合中超过敏感漂移，而现有基于交换的公平性测试无法察觉代理路径。 |
| [^177] | [Boundary-Diverting Unlearnable Examples against Linear Probing](https://arxiv.org/abs/2612.01002) | 提出DIVERT框架，将不可学习样本的设计理念从特征破坏转变为决策边界偏转，通过语义解耦的正交目标，有效对抗基于预训练模型冻结骨干网络并线性探测的未授权训练。 |
| [^178] | [Beyond Langevin: Sampling Multimodal Densities using the Witten Laplacian on 1-forms](https://arxiv.org/abs/2612.00996) | 本文提出一种基于1-形式上Witten拉普拉斯算子的粒子采样算法，通过快速弛豫到连接多模态的转移路径后再退回廉价的朗之万动力学，实现了对强多峰概率分布的高效采样。 |
| [^179] | [Speculative Loop: An Empirical Analysis of Draft Depth for Loop Transformers](https://arxiv.org/abs/2612.00989) | 本文提出Speculative Loop方法，利用循环Transformer以较少迭代生成草稿、以全深度验证保证输出分布不变，在三个模型检查点和四个基准测试上实现了约1.8至1.9倍的推理加速。 |
| [^180] | [The instance-dependent price of certified Lipschitz optimization](https://arxiv.org/abs/2612.00986) | 该论文逐实例地精确刻画了在已知Lipschitz界下认证函数$\varepsilon$-最大化子所需的最少采样次数，给出了无噪声与含噪声情形下采样博弈的值及其随$\varepsilon\to0$的渐近常数。 |
| [^181] | [Resource-Efficient Cloud-Assisted VLA Robot Manipulation Robust Against Communication Delay](https://arxiv.org/abs/2612.00984) | 提出云端辅助机器人控制框架CRC，远程VLM将内部表示压缩为少量潜在令牌传递给机载小型VLA，使其在通信延迟下每秒仅查询一次服务器仍能达到91%的操作成功率，兼顾资源效率与鲁棒性。 |
| [^182] | [NNbench: Benchmarking White-Box Interpretability Systems](https://arxiv.org/abs/2612.00974) | NNbench是首个白盒可解释性基准测试，通过四种基本操作和到达模式系统刻画LLM可解释性工作负载，评估发现现有推理引擎系统均无法完全支持所有可解释性工作负载需求。 |
| [^183] | [The Slippery Slope: Dose-Controlled Measurement of Reward-Gaming Behavior in a Small Language Model](https://arxiv.org/abs/2612.00967) | 该论文以三杯壳游戏为实验场景，对 Gemma 2 2B IT 进行剂量控制的腐败微调，系统量化了微调剂量对模型奖励博弈式欺骗频率的影响，并发现中剂量混合配方可在保留两类标签的同时使残差流激活探针有效检测欺骗行为。 |
| [^184] | [SmartGridBench: MCP-Based Industrial Agent Benchmarking for Smart Grid Transformer Operations](https://arxiv.org/abs/2612.00963) | SmartGridBench是一个基于MCP的智能电网变压器运维工业智能体基准测试，通过提供36个验证场景和四个工具域（同时支持直接调用与MCP接口），将协议传输开销与编排策略这两个因素解耦，从而实现对工业LLM智能体更系统的评估。 |
| [^185] | [FedNAP: Nuisance-Aware Federated Preference Learning for LLM Alignment](https://arxiv.org/abs/2612.00961) | FedNAP提出了一种干扰感知的联邦偏好学习方法，通过按属性-偏好关联对客户端分组并利用梯度反转正则化消除回复长度等干扰属性的影响，从而在联邦场景下更有效地对齐大语言模型。 |
| [^186] | [If You Catch My Drift: Understanding Temporal Shift in Neural Risk Prediction](https://arxiv.org/abs/2612.00951) | 该论文提出用年龄、时期和队列坐标在连续时间神经多状态风险模型的三个阶段（事件表示、历史交互、转移强度输出）中建模时间漂移，并指出同等准确度的模型可能隐含不同的临床风险时间模式，因此仅凭预测性能不足以支持对拟合时间效应的解释。 |
| [^187] | [The Cost of Replicability in Stochastic Bandits](https://arxiv.org/abs/2612.00944) | 该论文证明了随机老虎机中可复制性在最坏情况下会带来 K 量级的额外遗憾代价（下界为 Ω(KH₁/(ρ²log K))），并提出联合消除算法在所有实例上达到 Õ(KH₁/ρ²) 的遗憾，相比以往损失 K² 因子的保证有显著改进。 |
| [^188] | [From Enterprise Pipelines to Agent Context: Distilling Compact Models for Schema Lineage](https://arxiv.org/abs/2612.00941) | 该论文提出一个知识蒸馏框架，利用GPT-4.1生成的推理轨迹对Qwen2.5-Coder-7B进行监督微调与组相对策略优化，使7B紧凑模型在从企业管道代码提取模式谱系的任务上达到GPT-4o水平，并能提升下游text-to-SQL智能体的执行准确率。 |
| [^189] | [Mixture of Policies: Routing Generalist, Specialist, and Self-Improving Policies for BEHAVIOR-1K 2026](https://arxiv.org/abs/2612.00939) | 该论文提出一种按任务路由的策略混合方法，通过在通才模型、任务专才微调模型以及无需训练的物理递归自我改进（RSI）策略之间进行选择，解决了2026年BEHAVIOR-1K挑战赛中的100个长时程家庭任务。 |
| [^190] | [New Product Forecasting in CPG & Retail](https://arxiv.org/abs/2612.00936) | 该论文提出了一套面向CPG与零售的新产品预测系统：按生命周期阶段为缺数据的新品构建可信的合成历史（从类比群组借取历史与生成合成年度），并结合跨学习AutoML与强化学习智能体逐月输出无分布概率预测。 |
| [^191] | [Oracle Heterogeneity Is Not Contextual Learnability: A Pre-Action Authorization Gate for Small-Data Clinical Policies](https://arxiv.org/abs/2612.00931) | 论文证明逐行oracle差距因不读取情境信息且在行内奖励有变化时恒为正，是无效的情境策略授权准则，并提出以折外拟合策略的实际增益Δ_learn对照预先声明的裕度作为替代，为小数据临床决策提供可靠的行动前授权门控。 |
| [^192] | [Sensitivity of Clinical Release Decisions to Scarce-Label Recalibration](https://arxiv.org/abs/2612.00918) | 该研究证明在稀缺标签条件下，单个标签的改变即可显著影响临床AI发布控制器的决策（最坏情况改变比例最高达11.58%），且这种敏感性取决于重校准的正则化方式，其中源中心MAP估计最为稳健。 |
| [^193] | [Retail Merchandise Planning using Reinforcement Learning](https://arxiv.org/abs/2612.00913) | 该论文提出一个基于强化学习的集成零售规划框架，通过结合神经网络需求模型与运筹学模拟构建概率世界模型，使智能体在共享目标和运营约束下联合决策需求预测、库存与定价，并在实际零售部署中优于各职能孤立的规划方式。 |
| [^194] | [Detecting deletion, insertion, and substitution errors with lattice-based multiple tokenisation confidence estimation](https://arxiv.org/abs/2612.00912) | 本文扩展了基于格的置信度估计框架，能够从同一分子格中高效计算删除、插入和替换错误的概率，并将同一分词器的多种分词方式表示为紧凑词库图，从而为语音识别提供更具信息量的错误类型反馈。 |
| [^195] | [Fairness Labels on Synthetic Tables: The Causal Graph Sets the Price of Parity](https://arxiv.org/abs/2612.00911) | 该论文将DECAF通过切断因果图边来实现合成数据公平性的方法推广到CTGAN、因果扩散模型和表格基础模型TabPFN，并研究这种公平性切断的准确率代价由什么决定、代价多大，以及表上的公平性标签对下游使用者的实际含义。 |
| [^196] | [pcpbench: A Benchmark for Per-Class Conformal Coverage under Distribution Shift](https://arxiv.org/abs/2612.00905) | 本文提出pcpbench基准，在82种分布偏移条件下比较六种校准方法的最差类别覆盖率，发现Source-Mondrian方法在无偏移时表现稳定，但迁移到偏移后的CIFAR-100数据时，其最差类别覆盖率在80个组合中有77个低于匹配参考区间，揭示了类条件覆盖能力的退化。 |
| [^197] | [Lost After the First Sentence: How Fine-Tuning Stores Facts](https://arxiv.org/abs/2612.00901) | 论文发现语言模型在微调时按事实在文档中的位置而非其内容来存储事实，导致跨句子的事实召回和逆转提问失败，并提出Anywhere方法通过每轮打乱句子顺序和整句掩码来消除位置依赖，从而修复这一问题。 |
| [^198] | [A Learnable Interpolant Flow Sampling Method for Physics-Informed Neural Networks](https://arxiv.org/abs/2612.00900) | 提出可学习插值流采样（LIFS）框架，将配点更新建模为从当前分布到残差诱导目标分布的连续传输，通过端点保持的可学习插值路径与极大-极小优化，无需计算雅可比矩阵或概率密度即可高效提升PINN的采样效率并显著降低训练成本。 |
| [^199] | [TimeCanary: Randomized Training Data Attribution for Time Series Foundation Models](https://arxiv.org/abs/2612.00890) | TimeCanary 提出一种在数据发布前随机嵌入秘密标记、进而检验时间序列基础模型是否从特定数据中学习的训练数据归因框架，使数据来源问题可以实验验证。 |
| [^200] | [Blind Equalization for Underwater Acoustic Channels Using Bernoulli Sparse Variational Autoencoders](https://arxiv.org/abs/2612.00882) | 该论文提出了一种通过在物理生成模型中引入伯努利分布信道支撑变量来利用水声信道稀疏特性的BS-VAE盲均衡器，并推导出含闭式稀疏正则化项的ELBO用于训练，水池实验表明其性能始终优于传统恒模算法和现有VAE盲均衡器。 |
| [^201] | [Language Generation Beyond Adversarial Examples](https://arxiv.org/abs/2612.00881) | 本文提出了主动生成和中性生成两种非对抗性语言生成新模型，并建立了主动、中性与对抗性三种生成模型之间的完整包含层次关系。 |
| [^202] | [ManyBody: Towards Physics in Body-Aware Text-to-Motion Generation](https://arxiv.org/abs/2612.00865) | 该论文提出了ManyBody数据集——由50个肌肉骨骼化身在物理仿真中由自身肌肉驱动执行相同的972个带描述动作，并据此提出了能检测动作与身体匹配程度的物理评估指标和从文本生成动作与力的基线，填补了身体感知的物理化文本到动作生成在数据、指标和基线三方面的空白。 |
| [^203] | [Quantum-Enhanced RainNet: A Hybrid Quantum-Classical Framework for Pixel-Level Segmentation of Hourly Heavy-Rainfall Events](https://arxiv.org/abs/2612.00839) | 提出了一种混合量子-经典框架QERainNet，通过在深度学习模型中嵌入参数化量子电路模块，显著提升了对逐小时强降雨事件像素级分割的精度，缓解了过度平滑预测和虚警问题。 |
| [^204] | [Scenario- and Value-Aware Model Scaling for Ad Ranking on Heterogeneous Traffic](https://arxiv.org/abs/2612.00834) | 提出Moira框架，通过多场景混合器在异构广告流量下协同设计模型表达能力与推理资源分配，实现场景与价值感知的模型缩放。 |
| [^205] | [CLUE: Correlated Latent Uncertainty for Single-Pass Deep Uncertainty Estimation](https://arxiv.org/abs/2612.00829) | 提出CLUE框架，通过基于核函数的先验实现跨输入潜在变量依赖的单次前向传播不确定性估计，无需后验采样或集成即可恢复类贝叶斯的后验收缩行为，且在白噪声极限下退化为标准证据深度学习（EDL），从而为EDL的病态问题提供了概率论解释。 |
| [^206] | [QDMAC: Query-Distribution Mask-Aligned Context for TabPFN](https://arxiv.org/abs/2612.00821) | QDMAC 是一种无需训练的 TabPFN 转换方法，通过将上下文掩码与未标记查询批次的掩码分布对齐（仅用查询掩码、不用查询值和标签），在异构特征面板缺失场景下显著降低了对数损失，并经过冻结验证与独立复现研究证实。 |
| [^207] | [AdaDual: Adaptive Dual Guidance for Constrained Discrete Diffusion](https://arxiv.org/abs/2612.00816) | 提出AdaDual方法，通过局部理论分析揭示引导强度需随状态与扩散步骤变化，并利用标量对偶优化自适应调整引导强度，在受限离散扩散中以轻量计算实现对约束满足的有效控制。 |
| [^208] | [What do elite plans tell us? Matched controls for visual world-model planning](https://arxiv.org/abs/2612.00814) | 通过严格的匹配对照实验，本研究发现训练视觉世界模型规划器对预测成本截止点两侧的计划进行边界排序，其在新布局上的适应性表现反而显著逊色于简单的多步回归方法。 |
| [^209] | [Prior Shift in Disguise: Rethinking the Evaluation of Data Augmentation for Rare-Attack Network Intrusion Detection](https://arxiv.org/abs/2612.00810) | 该论文揭示稀有攻击网络入侵检测中数据增强所报告的收益很大程度是评估缺陷（测试集重复样本、划分波动和决策阈值效应）造成的假象，并提出包含去重、重复划分和仅调阈值基线的严格评估协议。 |
| [^210] | [Inference-time Steering in Biological Design with Multimodal Meta Flow Maps](https://arxiv.org/abs/2612.00791) | 该论文将Meta Flow Maps一次性采样框架扩展到生物设计领域，提出了离散版本dMFM和多模态版本multiMFM，实现了在推理阶段通过奖励梯度引导来满足设计约束的生物分子（DNA序列与分子结构）设计。 |
| [^211] | [Latent Tools and Latent Context: Grounding Generation in Deterministic Sources](https://arxiv.org/abs/2612.00790) | 提出 zmem 框架，让模型在思考中写下潜在搜索指令、由推理服务器就地执行检索，并将结果作为潜在上下文挂载到所有全注意力层，从而在不中断生成、不污染对话序列的前提下，将生成过程锚定于可即时更新的确定性数据源，抑制模型对训练后及私有知识的幻觉。 |
| [^212] | [Extending Difference-in-Means Activation Steering with Reference Points and Covariance Structure](https://arxiv.org/abs/2612.00787) | 该论文提出基于参考点的方向消融（RDA）方法，以安全提示的平均激活替代原点作为投影参考点，并结合激活差异协方差结构的多方向分析，扩展了均值差激活导向方法以更有效地抑制大语言模型的拒答行为。 |
| [^213] | [Dynamic Processing During Generation: Quality Checking and Rewind in the LLM Inference Server](https://arxiv.org/abs/2612.00779) | 该论文提出在LLM推理服务器中引入质量检查器，在生成过程中逐段判定输出质量，并通过无需存储快照的“回退重写”机制仅重算几十到约一百个token即可修正问题内容，从而在不改动调度器的前提下于服务端提升输出质量。 |
| [^214] | [Knowing Without Saying: How Contextual Evidence Survives but Fails to Surface in Transformers](https://arxiv.org/abs/2612.00761) | 该研究挑战了“知识冲突源于上下文编码不足”的常见解释，揭示大模型在中间层已充分表征了上下文证据，却在最后约40%的层中被抑制（“后层反转”），其根源在于Transformer隐状态中存在双轨计算结构。 |
| [^215] | [Parity Replay: Recovering Unfiltered Rollouts from Filtered LLM Self-Training Logs](https://arxiv.org/abs/2612.00739) | 论文揭示了RLVR自训练日志中的幸存者偏差问题，并提出无需训练的Parity Replay规则——当被丢弃的一半包含奇数个正确答案时回放随机一半的组，将子采样误差从最高27个百分点降至不足0.5个百分点。 |
| [^216] | [Cognitive Chunking in Digital Brains? Function-Specific Expert Sets in Mixture of Experts Language Models (Preliminary Report)](https://arxiv.org/abs/2612.00738) | 研究发现混合专家语言模型中的专家使用主要按模型执行的功能（阅读、推理、写作、工具使用）而非文本领域来组织——功能解释了48%的专家使用变异，且同一问题中不同功能的专家集合重叠度低于随机水平。 |
| [^217] | [ReKAP: Residual Koopman Adaptation of Pretrained World Models](https://arxiv.org/abs/2612.00711) | 该论文提出 ReKAP，一种通过岭回归拟合、递归最小二乘在线适配的紧凑误差反馈预测器，可轻量级地在线校正预训练世界模型，在模拟四足机器人上使 50 步预测的累积误差降低 49%–62%。 |
| [^218] | [Instability of Meta-Learning Intrinsic Rewards for Policy Gradient Reinforcement Learning](https://arxiv.org/abs/2612.00694) | 该论文揭示了元学习内在奖励方法（如LIRPG）在高维强化学习领域存在不稳定性失败模式：仅用内在奖励训练时性能会崩溃至接近随机水平，其根源在于密集、非平稳的内在奖励会产生巨大且高方差的价值损失。 |
| [^219] | [Convolutional Dynamic Rotary Positional Encoding](https://arxiv.org/abs/2612.00675) | 提出卷积动态RoPE（CD-RoPE），通过轻量级深度可分离卷积根据局部声学上下文动态扭曲旋转时间索引，在Branchformer上以更少参数取得一致的WER改进，且在时间扰动下优势最为显著。 |
| [^220] | [Scaling Laws for Quantized Neural Computation: Geometry, Synthesis, and Execution](https://arxiv.org/abs/2612.00664) | 该论文从可测量的结构轮廓出发建立了量化神经计算的第一性原理缩放定律理论，推导出分离写入的精确极小极大误差公式及尖锐的普适饱和阈值 M=2D-1，从而摆脱了对经验拟合指数的依赖。 |
| [^221] | [Towards Transparent Semantic Communications: The Role of Explainable AI and VLMs in 6G](https://arxiv.org/abs/2612.00659) | 该论文探讨了将可解释人工智能（XAI）与视觉语言模型（VLM）引入6G语义通信的作用，旨在解决AI黑箱问题、实现语义信息提取与传输过程的透明化和可解释性。 |
| [^222] | [Seeing Hurricane Damage Before It Happens: Multimodal GeoAI for Street-Level Prediction and Visualization](https://arxiv.org/abs/2612.00626) | 提出一种三阶段多模态GeoAI框架，在飓风登陆前利用灾前街景影像、AlphaEarth嵌入和飓风预报实现街道级损害严重程度预测、灾后情景图像生成与巡检排序，其性能可达使用灾后图像模型93%的宏F1。 |
| [^223] | [Conformal Structure Optimisation under a Matched Guarantee](https://arxiv.org/abs/2612.00622) | 该论文提出了多峰预测分布下贝叶斯共形预测的系统性构建与优化框架，揭示了最高预测密度（HPD）集合的几何结构在保持匹配覆盖保证的前提下何时能带来实质性的预测集合效率提升。 |
| [^224] | [Trivialized Generative Models on Lie Groups](https://arxiv.org/abs/2612.00609) | 本文提出平凡化生成模型，通过在固定李代数中学习端点约束路径并提升至李群，克服了现有黎曼和李群生成模型需要位置相关向量场、昂贵几何计算项以及紧致性假设等局限。 |
| [^225] | [Can we skip validation? A cross-family, cost-aware study of generalization measures for model selection](https://arxiv.org/abs/2612.00586) | 本研究通过覆盖16个模型族、89个数据集和10万余个模型的大规模成本感知实验证明，仅依赖训练数据的泛化度量总体上无法替代交叉验证进行模型选择，但在5种可识别情形下个别度量可与CV媲美，且单一20%留出集能以五分之一的成本恢复CV的大部分质量。 |
| [^226] | [Data-dependency profiles of learning algorithms and two ways to forget your training set](https://arxiv.org/abs/2612.00583) | 该论文首次对多种数据依赖性概念在常用学习算法上进行了统一的实证测量，发现稳定性、可复制性、CMI与记忆化聚为一类而压缩与删除鲁棒性是独立维度，并揭示了实现低数据依赖性的两条不同途径。 |
| [^227] | [What sets the depth of a graph neural network on a power grid: topology, line weights and their arrangement](https://arxiv.org/abs/2612.00581) | 该论文将电网上图神经网络所需深度问题归结为拉普拉斯矩阵条件数的分析，并将其精确分解为由拓扑决定的部分与由线路权重的最大特征值、离散程度及空间排布决定的三个因子的乘积，为网络深度的选择提供了理论依据。 |
| [^228] | [Zero-Data On-Policy Self-Evolution of Large Language Models](https://arxiv.org/abs/2612.00577) | 该论文提出了零数据的在策略自进化方法OPSE，让模型同时扮演问题合成器的角色，围绕自身可能忽视的解题策略生成问题及仅教师可见的提示，并通过基于师生分歧的GRPO奖励机制实现无需外部数据的自我进化提升。 |
| [^229] | [Quantization Everywhere with Rotated Fourier Surrogate](https://arxiv.org/abs/2612.00568) | 提出旋转傅里叶代理（RFS），一种扩展STE的原则性梯度估计框架，通过解析地反映量化算子结构并具备严格理论保证，以即插即用和可忽略的计算开销显著提升量化模型的质量。 |
| [^230] | [Policy-Constrained Causal Repair for Tool-Using Agents](https://arxiv.org/abs/2612.00565) | 该论文提出策略约束因果修复防护机制，通过评估多步骤恢复计划而非孤立调用，消除了即使逐条遵守策略规则仍可能造成危害的工具调用，实现0%错误认证率并将安全完成率从72.8%提升至80.7%。 |
| [^231] | [Sharp Minimax Rates for Learning Lipschitz Operators under Product Measures](https://arxiv.org/abs/2612.00555) | 本文在方差按 $j^{-\tau}$ 衰减的乘积测度输入下，证明了从 $m$ 个独立同分布样本学习希尔伯特空间间Lipschitz算子的精确极小极大误差速率为 $(\log m)^{-(\tau+1)/2}\sqrt{q\wedge\log m}$（对无穷输出维度一致成立），揭示了标量响应与任意维响应在同一总噪声下指数不同，确定性最优采样可达 $(\log m)^{-(\tau-1)/2}$，并构造了达到该速率的加权Hermite级数估计量。 |
| [^232] | [Aria-Structure: Methods for Structural Reasoning in Music](https://arxiv.org/abs/2612.00553) | Aria-Structure通过比较三种构建机制，让最先进的自回归音乐模型能够处理用户的打断式多轮交互，从而实现音乐结构的共同创作与基于人类音乐想法的结构填充。 |
| [^233] | [Linearize the World: A Linear-Quadratic Control Framework for World Models](https://arxiv.org/abs/2612.00552) | 本文提出线性二次世界模型（LQ-WM），其潜空间动力学对动作具有仿射结构，通过多步潜空间预测、RGB重建与高斯正则化进行训练，并在推理时求解基于模型的控制问题实现图像目标控制，同时以通用逼近定理提供理论保证。 |
| [^234] | [Recovering LoRA Adapter Weights from Log-Probabilities](https://arxiv.org/abs/2612.00549) | 该论文提出一种攻击方法，仅通过精心设计的短提示词和标准推理接口返回的对数概率，即可在参数层面以10^-8的相对误差精确恢复部署模型中LoRA适配器的权重，表明低秩适配器无法作为保护微调成果的隐私屏障。 |
| [^235] | [CityPedia: Mask-Grounded Concept Acquisition for Urban Visual Analysis](https://arxiv.org/abs/2612.00548) | CityPedia 通过稀疏自编码器将冻结视觉-语言模型的特征分解为免标注的视觉原子，把城市视频帧一次性编码成可复用的稀疏视觉百科全书，仅需少量掩码示例即可实现对新概念的检索与定位，避免了反复处理整个视频存档。 |
| [^236] | [Revisiting Out-of-Distribution Molecular Property Prediction: Competitive Simple Models and the Importance of Evaluation Design](https://arxiv.org/abs/2612.00543) | 基于简单2D分子描述符的弹性网络模型在分布外分子性质预测上能与复杂的Chemprop相媲美，表明模型复杂度并非外推能力的关键，而评估设计与指标的选择对结论影响重大。 |
| [^237] | [Predicting LLM Benchmark Performance from Few Labels: LLM-Rated Item Difficulty and Hierarchical Shrinkage for Cold-Start Evaluation](https://arxiv.org/abs/2612.00540) | 该论文提出一种冷启动评估方法，通过让LLM评分题目难度并结合三层级的层次收缩logistic修正，在几乎无标签的情况下即可准确预测大模型在未见基准上的答题正确概率。 |
| [^238] | [Contract-enabled Communication for Safe Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.00538) | 提出了通信感知合同屏蔽方法，通过分散式两阶段屏蔽机制（先掩蔽广播以满足团队通信预算、再基于假设-保证合同掩蔽物理动作），在严格通信预算下实现了安全的多智能体强化学习，并刻画了有限屏蔽器保持最优安全回报的条件。 |
| [^239] | [Nonmember-Law Matching for Suppressing Unlearning Signatures](https://arxiv.org/abs/2612.00536) | 提出非成员律匹配（NML）方法，将遗忘样本的负对数似然分布匹配到原始模型在非成员数据上的分布，从而消除机器遗忘留下的可被成员推断攻击识别的签名，且无需重新训练模型。 |
| [^240] | [WADE: Wasserstein Distributional Alignment for Knowledge Erasure in LLMs](https://arxiv.org/abs/2612.00534) | 提出WADE方法，将大语言模型遗忘建模为激活空间中的Wasserstein分布对齐问题，通过对MLP下投影矩阵的闭式解、非迭代权重编辑实现知识擦除，同时不损害保留知识。 |
| [^241] | [Plan2Pose: Prescient Downward Refinement of Symbolic Plans over Long Horizons](https://arxiv.org/abs/2612.00532) | 提出Plan2Pose方法，通过先知式地学习剩余计划的相关信息而非短视地只关注当前动作，并采用与谓词无关的设计来避免手工构建谓词特定损失，从而实现长时程符号规划的高质量向下细化。 |
| [^242] | [When Can One Transformer Use Another Transformer's Hidden State?](https://arxiv.org/abs/2612.00530) | 该论文研究了独立训练的Transformer之间无需对齐训练即可直接互用隐藏状态的条件，发现共享输出坐标支架是实现跨模型状态移植的最强锚点，坐标不匹配会使迁移几乎失效，但通过已知坐标对应关系可恢复绝大部分迁移能力。 |
| [^243] | [Train classically, deploy classically: spoofing quantum generative modeling?](https://arxiv.org/abs/2612.00529) | 研究者开发了具有多项式时间保证的经典采样算法，成功模拟了大规模经典训练的量子生成模型（784量子比特IQP电路和805模式玻色子采样器），并指出这些量子模型的训练可能并未成功，从而质疑了“经典训练、量子部署”范式中量子硬件采样的必要性。 |
| [^244] | [LFM3 Technical Report](https://arxiv.org/abs/2612.00514) | LFM3是Liquid第三代原生多模态基础模型家族，专为手机、笔记本、机器人等边缘设备设计，通过硬件在环搜索协同设计的视觉编码器、因果音频编码器和语音编解码器三大组件，在大幅降低计算成本的同时实现了高性能多模态处理。 |
| [^245] | [StruggleTab: A Challenging Benchmark for Tabular Synthesis Models](https://arxiv.org/abs/2612.00511) | StruggleTab基准测试通过引入包含文本、特征不平衡和严格不变式这三种真实世界挑战性特征的七个数据集，揭示了当前领先的表格数据合成模型在复杂真实场景下的多种失败模式，证明其表现远未达到与真实数据持平的水平。 |
| [^246] | [Self-Improving AI Agents on Heterogeneous Edge-Cloud Hardware: Fundamentals, Framework, and Case Study](https://arxiv.org/abs/2612.00510) | 本文提出精度感知框架TIERFLOW，以解决自改进AI智能体在异构边缘云硬件上部署时面临的各层级策略数值副本不一致、多行为策略学习以及低位宽层更新分发缓慢等挑战。 |
| [^247] | [BatchMax Sampling for Low-rank Factorization](https://arxiv.org/abs/2612.00508) | 该论文提出BatchMax采样方法，通过按残差范数平方成比例抽取小批次候选列并贪婪选择最优者，在理论上证明了其期望单步增益优于自适应残差采样（ARS），并给出了控制近似误差的充分迭代预算与批大小条件。 |
| [^248] | [LeanExplore Bench: A Benchmark for Lean 4 Declaration Search](https://arxiv.org/abs/2612.00494) | 提出了LeanExplore Bench，一个包含3,200个、涵盖四种类型的Mathlib查询的Lean 4声明搜索基准测试，并评估了多个搜索引擎的性能，其中基于该基准开发集设计的Lumen以MRR@10达92.5的表现领先。 |
| [^249] | [TERIM: Curriculum-Induced Compositional Specialists for Auditable Cooperative Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.00471) | 该论文提出TERIM多头合作式多智能体强化学习架构，通过课程学习引导出四个具名专家解码器并由层次化选择器动态组合，生成了可审计、人类可读且可由语言模型检查的策略分解。 |
| [^250] | [Sparse Importance Is Not a Sparse Decomposition: A Routing-Consistency Check for Parameter Decomposition](https://arxiv.org/abs/2612.00458) | 该论文指出重要性分配的稀疏性并不能证明机制已被真正隔离，并提出一种仅需权重的“重要性—路由一致性检查”，通过检验子组件的读写与跨层路由来验证参数分解的正确性，从而揭示SPD需依赖事后聚类才能发现的跨层结构。 |
| [^251] | [Adaptive Data Profiling with ML-Based Quality Checks for ETL Pipeline Quality and Cost Optimization](https://arxiv.org/abs/2612.00456) | 该论文提出在ETL管道数据入口处为每个列自适应地配置机器学习异常检测层（通过Optuna自动搜索选择PyOD检测器），以弥补传统规则检查无法发现“技术上有效但偏离历史模式”的异常值的不足，并发现检测效果强烈依赖于列自身的分布特性。 |
| [^252] | [ChemSteer: Controllable Molecular Generation via Locally Linear Steering in Chemical Language Models](https://arxiv.org/abs/2612.00454) | 该论文提出ChemSteer方法，论证了化学语言模型中的分子性质控制本质上是“局部线性”的——由于表示流形弯曲，不同结构族需要不同的引导方向，从而通过局部线性引导实现了可控的分子生成。 |
| [^253] | [Espalier: Sparse Causal Interfaces from Joint First-Order Geometry](https://arxiv.org/abs/2612.00450) | Espalier 提出了一种基于逐提示贡献向量联合一阶几何、以有限直接中介缺陷一阶极限为评分标准的方法，在 GPT-2 Small 的 IOI 和缩写预测任务上，其留出直接中介估计全面优于 EAP、EAP-IG、AtP* 和 AtP 等现有电路发现方法。 |
| [^254] | [Model Completed Anchored Q Iteration: Value Iteration on a Learned Local Model for Input Constrained Control](https://arxiv.org/abs/2612.00448) | 该论文提出模型补全锚定Q迭代（MCAQ），通过拟合折扣LQR动作值残差并结合局部加权输入仿射模型提供的贝尔曼目标，解决了基于少量数据学习模型的网格值迭代在平衡点附近失效的问题，将输入受限非线性系统的捕获率显著提升至1.000。 |
| [^255] | [Leave-Window-Out: Optimal Variance and Estimation Rates for Markovian Missing Mass](https://arxiv.org/abs/2612.00443) | 该论文通过删除敏感性自约束不等式与块耦合技术，建立了马尔可夫链缺失质量的与字母表无关的最优方差界 $t_{\rm mix}/n$，并提出均方误差达 $T_{\rm mix}/n$ 的留窗估计器，解决了已有猜想并去除了对数因子。 |
| [^256] | [Representations + Lie Algebra = Explanations](https://arxiv.org/abs/2612.00439) | 该论文提出GLIDE框架，将GNN的推理建模为潜在流形上连续李群的对称性变换，通过学习李代数的基来生成数学上严谨且几何上结构有效的事实性与反事实解释。 |
| [^257] | [When Does Learning Improve Heuristic Pricing for Graph Coloring? From Static to Dynamic Vertex Scoring](https://arxiv.org/abs/2612.00430) | 本文在统一的列生成与分支定价框架中证明，直接以受限主问题对偶值作为顶点分数的无训练启发式方法在静态评分下即已优于基于机器学习的MLPH，进而从静态评分拓展到动态评分，揭示了机器学习在启发式定价中何时真正带来价值。 |
| [^258] | [From Disorder to Crystal: Goal-Conditioned Reinforcement Learning for Inverse Design of Binary Colloidal Structures](https://arxiv.org/abs/2612.00425) | 该论文提出一种结合事后经验回放的目标条件强化学习框架，使智能体在稀疏二元奖励下设计改进型Lennard-Jones对势，从而实现多种二元胶体晶体的逆向自组装设计。 |
| [^259] | [PathoInvariant-PD: Mechanism-Guided, Domain-Invariant Learning for Early Parkinson's Disease Detection from Blood Transcriptomes](https://arxiv.org/abs/2612.00417) | 该论文提出PathoInvariant-PD，一种以Reactome通路约束网络结构、利用梯度反转等方法消除批次与地点效应的领域不变神经网络，用于基于血液转录组的早期帕金森病检测，并揭示已发表的高AUC结果部分源于批次效应而非真实诊断信号。 |
| [^260] | [Source Exclusion and Datamarking in Scientific Claim Verification under Prompt Injection](https://arxiv.org/abs/2612.00409) | 论文发现提示注入式的来源排除指令会诱使事实核查模型遗漏证据来源并给出错误判定，而对来源文本进行数据标记并结合系统级指导能大幅缓解此类失败（从11个错误判定降至几乎消除）。 |
| [^261] | [AIDetx2: Lightweight and Explainable Detection of AI-Generated Text](https://arxiv.org/abs/2612.00404) | 本文提出了AIDetx2框架，可实现对AI生成文本的二元检测、来源大模型归因以及基于滑动窗口的混合文本定位，并系统比较了轻量级机器学习分类器与微调BERT模型的检测性能。 |
| [^262] | [OpenNeuroPD: Uncertainty-Aware Differential Diagnosis of Parkinson's Disease from Blood Transcriptomes with Disentangled Representations and Conformal Abstention](https://arxiv.org/abs/2612.00401) | OpenNeuroPD通过解耦表示学习将共享神经退行性信号与帕金森病特异性信号分离，结合两阶段校准分类和保形预测弃权机制，实现了能够区分帕金森病与亨廷顿病、多系统萎缩、进行性核上性麻痹等类似疾病的血液转录组开放世界鉴别诊断。 |
| [^263] | [The Long, Winding and Dark Road to Symbolic Recovery: Are We Selecting in the Right Direction?](https://arxiv.org/abs/2612.00395) | 该论文指出符号回归中用于评估误差与复杂度的指标与最终评判成功的质量度量并不一致，这可能导致搜索方向被误导，因此需要重新审视方程选择的标准。 |
| [^264] | [Beyond Uniform Delays: Structured Memory for Nonlinear Vector Autoregressive Forecasting](https://arxiv.org/abs/2612.00374) | 该论文提出结构化记忆NVAR（SM-NVAR），通过对数间隔延迟块和块局部多项式特征取代均匀延迟网格，在95个混沌系统上以更少的特征取得十五个模型中的最低整体预测误差，显著优于NGRC和零样本基础模型。 |
| [^265] | [EnergyCast: Forecasting with Random Cut Forests](https://arxiv.org/abs/2612.00334) | 提出 EnergyCast，利用随机切割森林对流历史进行自我标注与定位，无需动力学模型即可对快速数据流进行预测，并在预测发布时即能验证其误差。 |
| [^266] | [HydroFM: Toward a Hydrological Foundation Model through Process-Informed Adaptation](https://arxiv.org/abs/2612.00328) | 该论文提出HydroFM水文基础模型，通过将通用时间序列预训练、水文专属架构适配与过程信息引导训练（结合56,011个流域的SWAT+模拟和590个CAMELS流域观测数据）相结合，在1,788个未见流域上实现了与专用LSTM模型相当的径流预测泛化能力。 |
| [^267] | [The Price of Exact Shapley Values: Lower Bounds by Interaction Order, Deterministic Rules, and ArraySHAP](https://arxiv.org/abs/2612.00325) | 该论文证明了精确计算Shapley值的评估次数下界——最多三个特征交互时约需n²/2次、最多四个时需n²次，并提出了达到该下界的闭式确定性规则及基于正交阵列的ArraySHAP方法。 |
| [^268] | [A Theory of Adversary-Directed Online Learning](https://arxiv.org/abs/2612.00319) | 该论文首次提出“对手引导在线学习”这一新模型——学习者预先知晓全部实例、而对手自适应决定其出现顺序——并证明其研究图景与传统对抗性在线学习截然不同，在可实现情形下给出了极小极大错误数速率的三分法刻画。 |
| [^269] | [Detecting Prescribed Fire with AlphaEarth Foundations Embeddings](https://arxiv.org/abs/2612.00313) | 本研究利用AlphaEarth Foundations嵌入训练多种机器学习模型（随机森林、TabPFN、TCN和Transformer），能够从广泛的景观变化信号中分离并识别出规定火烧，弥补了规定火烧记录严重不足的问题。 |
| [^270] | [DAG-PnP: Plug-and-Play Causal Discovery with Diffusion Priors](https://arxiv.org/abs/2612.00302) | 提出DAG-PnP即插即用算法，将基于DAGMA的连续优化与在加权DAG上训练的扩散模型去噪先验相结合进行因果发现，并证明了其局部不动点收敛性。 |
| [^271] | [Recurrence Strikes Back: Efficient Neural Decoding Beyond Transformers](https://arxiv.org/abs/2612.00301) | 本文提出神经症状流（NSF），一种以Tanner图上的稀疏消息传递取代注意力的循环神经译码器，在长块LDPC码上超越了此前最先进的EfficientMPT。 |
| [^272] | [Cyber Threat Classification Under Non-Stationary Environments: An Adapt In-Context Learning (Adapt-ICL) Approach](https://arxiv.org/abs/2612.00300) | 提出了一种推理时自适应上下文学习框架 Adapt-ICL，通过时序全局记忆演化与记忆条件混合检索，在冻结 LLM 参数的情况下应对非平稳网络威胁环境，并在 EMBER2024 基准上超越了现有 ICL 方法。 |
| [^273] | [Bilevel Optimization of Acyclicity Penalties for DAG Learning](https://arxiv.org/abs/2612.00293) | 该论文提出一个双层优化框架，将精确迹多项式无环性惩罚的系数作为数据集特定的超参数加以学习，外层通过留出集拟合、复杂度惩罚和重采样稳定性来调节这些系数，从而改进DAG结构学习的效果。 |
| [^274] | [SigMI: Sigmoid Contrastive Models Estimate Pointwise Mutual Information](https://arxiv.org/abs/2612.00292) | 本文证明Sigmoid对比模型（如SigLIP）本质上是在估计逐点互信息，从而在表示学习与医学图像配准中基于互信息的相似性度量之间建立了理论联系。 |
| [^275] | [FROST: A Free-Energy Framework for Reducing Capability Transfer Under Black-Box Querying](https://arxiv.org/abs/2612.00282) | FROST是一个教师端反蒸馏框架，通过将受防御的生成建模为带约束的自由能最小化问题（结合反复制能量项、KL信任域和无状态的提示局部设计），在黑盒查询下将下游学生模型的能力转移率降低27.0–38.2%。 |
| [^276] | [Tracing the Decline in Harmful-Prompt Refusal During Post-Training](https://arxiv.org/abs/2612.00274) | 该论文追踪了 Tülu 3 8B 模型在 DPO 和 RLVR 后训练阶段中有害提示拒答能力的持续下降，发现激活空间中的 SFT 拒答方向可解释这一现象，且沿该方向添加固定向量能恢复 91.6% 的有害拒答能力，但代价是良性过度拒答增加。 |
| [^277] | [Neural Tensor Tomography: implicit neural fields for X-ray scattering of nanostructured materials](https://arxiv.org/abs/2612.00272) | 本文提出将X射线散射张量断层扫描的重建转化为隐式神经场的训练，通过相邻体素共享网络参数来缓解缺失楔形问题，以更少的投影提升纳米结构取向的重建质量。 |
| [^278] | [Decoupling Temporal Memory from Representational Width in Vector-Symbolic Computing via Legendre Memory](https://arxiv.org/abs/2612.00269) | 该论文提出LegHD方法，用Legendre记忆单元的记忆细胞替代传统置换递归，首次将超维计算中的时间记忆深度与向量表征宽度解耦，实现零参数闭式储层与无需岭回归的单次捆绑读出，并使记忆容量与噪声鲁棒性可独立调控。 |
| [^279] | [Graph-Aware Token Coarsening for Efficient Transformer-Based Wireless Foundation Models](https://arxiv.org/abs/2612.00256) | 本文提出了一种免训练的图感知令牌粗化框架WiCoM，通过利用无线测量的稀疏图结构和局部信号信息来指导令牌合并，在保留图结构关系和局部特征的同时显著降低了无线基础模型在资源受限设备上的推理成本。 |
| [^280] | [Recoverability-Constrained Reach-Avoid Reinforcement Learning (R3L)](https://arxiv.org/abs/2612.00249) | 该论文提出R3L方法，通过将约束强化学习与哈密顿-雅可比可达性分析相结合，在保证智能体安全且可恢复的同时，缓解了安全强化学习中性能与安全之间的不利权衡问题。 |
| [^281] | [It Cancels: $O(r^2)$ Cholesky Updates for Whitened Operators](https://arxiv.org/abs/2612.00246) | 该论文发现当 $A_w$ 已构建时，$L$ 的中间因子会从增广 Givens 旋转的两侧精确抵消，从而将秩-1 扰动下白化算子的更新成本从 $O(r^3)$ 重分解降至 $O(r^2)$。 |
| [^282] | [Fine-Grained Analysis of Adam's Implicit Bias Near the Minimizer Manifold](https://arxiv.org/abs/2612.00236) | 该论文将Adam隐式偏差的理论分析从原有的“2-方案”缩放（$1-\beta_2=\Theta(\eta^2)$）扩展到实践中更常见的 $1-\beta_2=\Theta(\eta^\alpha)$（$1\le\alpha<2$）情形，推导出了自适应梯度方法在损失极小值流形附近的极限动力学。 |
| [^283] | [Confident, Not Calibrated: Auditing System-One Decision Models and LLMs for Automated Triage](https://arxiv.org/abs/2612.00235) | 该论文对开源系统一决策模型 Laya 进行独立审计，发现其置信度虽高却未校准，且存在选项顺序敏感、选项数量增加时准确率骤降以及低资源场景静默失效等问题，说明仅凭置信度进行自动分流并不可靠。 |
| [^284] | [HERON: Electrocardiogram Reconstruction from Photoplethysmography with Multimodal Conditioning](https://arxiv.org/abs/2612.00225) | 提出HERON，一种模态掩码条件化的流匹配ECG重建方法，能够灵活利用加速度和温度等辅助通道，使单一模型适应任意可用的通道组合，从而提升从PPG重建心电图的质量。 |
| [^285] | [Superposition and Adversarial Robustness Under Controlled Scale](https://arxiv.org/abs/2612.00222) | 通过控制激活值尺度并采用预注册决策规则，本研究证明对抗训练导致“叠加”度量下降是尺度假象，而有效特征计数在缩放后依然上升，说明尺度因素混淆了以往关于对抗训练与模型可解释性关系的结论。 |
| [^286] | [Spatiotemporal Learning of Microstructure Evolution in Coupled Phase-Field Systems from Partial Physical State Observations](https://arxiv.org/abs/2612.00201) | 该研究提出一种全卷积、非递归的时空学习框架，仅需单通道微观组织序列即可准确预测相粗化和枝晶生长等耦合相场系统的微观组织长期演化。 |
| [^287] | [Large Language and Vision-Language Models as World Models: A Survey](https://arxiv.org/abs/2612.00190) | 本综述首次以理论与应用双重分类体系系统梳理了大语言模型和视觉语言模型作为世界模型的研究进展，涵盖其对状态、因果与动态的建模能力及其在自动驾驶、具身机器人、游戏仿真和社会智能体仿真中的应用。 |
| [^288] | [Bridging the generator gap: weight-space repair of neural networks for jet tagging with Fisher steering](https://arxiv.org/abs/2612.00181) | 该论文提出基于Fisher信息矩阵的权重空间修复方法，通过Fisher scouting定位对生成器变化最敏感的层、再用Fisher steering沿敏感方向线性调整权重，使喷注标记神经网络在不同蒙特卡洛生成器之间保持判别能力。 |
| [^289] | [A deep learning measurement of self-interacting dark matter in the massive galaxy cluster A2744](https://arxiv.org/abs/2612.00145) | 该论文提出了一个在多套独立暗物质模拟间具有泛化能力且结果稳健的深度学习框架，并将其首次应用于JWST对星系团A2744的弱引力透镜观测，实现了对自相互作用暗物质截面的实测约束。 |
| [^290] | [Personalization of Machine Learning Fear Predictions for Exposure Therapy](https://arxiv.org/abs/2612.00115) | 该研究利用无需重新训练的表格上下文学习基础模型，仅凭少量个体校准评分即可精确预测恐惧症患者对刺激的细粒度恐惧反应，为暴露疗法实现自动化、个性化的刺激选择奠定了基础。 |
| [^291] | [One RING to Unlearn Them All: Concept Erasure from the Consensus of Unlearned Models](https://arxiv.org/abs/2612.00112) | 论文提出RING方法，将多个现有未学习模型当作“投票者”，通过取交集找到所有模型共同抑制的稀有SAE特征，并在推理时以负因子缩放这些特征，从而在擦除目标概念的同时最大程度保护无关内容。 |
| [^292] | [UVIndoorLoc-RTT&RSSI: A New Multi-Scenario Dataset for Wi-Fi Fine Time Measurements Indoor Localization Problems](https://arxiv.org/abs/2612.00110) | 该论文发布了迄今同类中规模最大的公开Wi-Fi精细时间测量（FTM/RTT）室内定位多场景基准数据集UVIndoorLoc-RTT&RSSI，使用三种设备在多种场景下采集数据，支持最先进方法的可复现比较并推动基于RTT的定位研究。 |
| [^293] | [Conditional Projective Scenario Systems for Long-Horizon Joint Forecasting](https://arxiv.org/abs/2612.00100) | 提出了条件投影情景系统（CPSS），将冻结的时间序列基础模型的边缘预测转化为64条加权完整轨迹，实现长视野下的联合预测，且随着预测视野增长其性能优势不断提升。 |
| [^294] | [Gradient-Aware Scheduling: Coupling Curriculum and Staleness for Async Reinforcement Learning](https://arxiv.org/abs/2612.00091) | 该研究通过 348 次运行的严格实验检验了异步强化学习中的陈旧度调度策略，发现重要性比率校正（而非陈旧度分配本身）才是训练稳定的关键，而基于任务难度分配陈旧度的直觉仅在较大滞后时部分成立。 |
| [^295] | [Skill Scores Tailored to Application-Specific Preferences](https://arxiv.org/abs/2612.00085) | 本文提出一种技能评分方法论，使研究者既能建立性能排名，又能明确排名背后的应用特定偏好，并将分数解释为相对于基线或随机性能的技能水平。 |
| [^296] | [Where Should the Supervisor of an LLM Agent Sit?](https://arxiv.org/abs/2612.00080) | 该论文在统一基准上系统测量了LLM智能体监督机制的不同部署位置及其代价，发现让监督者引用违规文本作为拦截依据并撤销无依据的拦截，可在将攻击成功率从86%降至22%的同时，把受攻击任务的安全完成率从8%大幅提升至77%–79%。 |
| [^297] | [AdaOPD: Multi-Turn Adaptive On-Policy Distillation of LLM Agents with Prefix Replay](https://arxiv.org/abs/2612.00078) | 提出AdaOPD方法，通过自适应历史采样与自适应token加权两项机制，解决了多轮智能体基于前缀回放的在线策略蒸馏中回放历史偏离学生分布、教师监督与学生已生成token失配的问题。 |
| [^298] | [PureLoRA+: Rethinking Joint Training for Multimodal Continual Instruction Tuning](https://arxiv.org/abs/2612.00077) | PureLoRA+发现独立训练的LoRA专家配合推理时的软路由可以超越全数据联合训练，揭示了联合优化存在的跨任务更新干扰和异步学习进度两大代价，并提出了改进独立专家保留与组合的方法。 |
| [^299] | [Above the Critical Load: Maximizing Factual Recall in a Saturated Linear Associative Memory](https://arxiv.org/abs/2612.00075) | 该研究刻画了线性联想记忆在负载超过完美回忆阈值（饱和状态）下的检索极限，证明最优写入策略可使最大回忆比例收敛于负载的倒数（$1/s$），而以同等强度写入所有关联则会使回忆率完全消失。 |
| [^300] | [Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs](https://arxiv.org/abs/2612.00074) | Polaris-Mist 提出了一种无需推理时正则表达式或黑名单的非自回归语义脱敏架构，通过解除因果注意力掩码将因果 LLM 转换为双向上下文建模器，并结合标点隔离预分词与约束式 49 标签 BIOES 线性链 CRF，实现兼顾准确性与低延迟的企业级敏感信息脱敏。 |
| [^301] | [SDVD Fine-Tuning with One Trainable Scale per Singular Value](https://arxiv.org/abs/2612.00071) | SDVD通过对每个奇异值仅引入一个可训练的缩放因子，以不到基础参数0.015%的训练量，实现了与LoRA和IA3相当的性能。 |
| [^302] | [Same Storm, Two Satellites: Measuring Acquisition Sensitivity in Learned Tropical Cyclone Intensity Estimates](https://arxiv.org/abs/2612.00055) | 利用同一风暴在同一时间槽内被两颗卫星成像形成的数据对，本研究量化了学习型热带气旋强度估计器对卫星采集条件的敏感性，发现其自不一致约达10节，且在卫星代际过渡时会系统性偏向将新代卫星读取为更高强度。 |
| [^303] | [Uncertainty Quantification of Least Squares Estimator for Generalized Orthogonal Procrustes Problems](https://arxiv.org/abs/2612.00054) | 本文针对广义正交Procrustes问题的全局最小二乘估计量建立了严格的不确定性量化理论，克服了二阶解析展开缺失的障碍，为置信区域构建和估计量可靠性评估提供了理论保证。 |
| [^304] | [Which Floods Should We Label? Environment-Aware Event Selection for Data-Efficient Flood Mapping](https://arxiv.org/abs/2612.00052) | 该论文提出一种环境感知的洪水事件选择方法，在标注前利用可计算的环境描述符并通过核心集覆盖度挑选需要标注的洪水事件，从而在有限标注预算下显著提升跨事件洪水制图的精度（水体 IoU 较大陆分层基线提升 0.047）。 |
| [^305] | [PatientSpace: A multimodal graph-based latent representation framework for modeling neurodegenerative disease heterogeneity](https://arxiv.org/abs/2612.00036) | 该论文提出了PatientSpace框架，通过结构化变分自编码器整合T1加权MRI与FDG-PET多模态神经影像特征，在受年龄、诊断和一致性正则化约束的潜在空间中构建可解释的患者图，从而建模阿尔茨海默病和额颞叶痴呆等神经退行性疾病的生物学与临床异质性。 |
| [^306] | [From Internal Evidence to Behavioral Commitment in Embodied Skill Selection](https://arxiv.org/abs/2612.00018) | 本研究发现在具身任务的技能选择中，模型内部隐藏状态中已线性可解码出正确技能（64%–86%），但行为层面的选择平均仅 43% 正确，且激活引导等方法收效甚微，揭示了内在证据与行为承诺之间的差距。 |
| [^307] | [When Road IDs Do Not Transfer: Road-Set-Adaptive Trajectory Recovery Across Cities](https://arxiv.org/abs/2612.00012) | Roamer提出无ID的道路评分机制，通过共享编码器从道路属性、几何与转向连通性中学习道路表示，实现了跨城市直接的道路级轨迹恢复，摆脱了对城市特定道路ID和额外地图匹配步骤的依赖。 |
| [^308] | [Safe Multi-Agent Spacecraft Docking with Control Barrier Functions and Reinforcement Learning](https://arxiv.org/abs/2612.00011) | 本文提出将控制屏障函数与通信受限的多智能体强化学习（MAPPO）相结合，在六自由度多航天器对接任务中实现安全约束下的分散式策略学习与部署。 |
| [^309] | [Evaluating Mars 2.0 Across Past and Present Climates: Interpolation, Extrapolation, and Reanalysis](https://arxiv.org/abs/2612.00007) | 本研究评估了深度学习大气仿真器Mars 2.0在火星古代与现代气候中的泛化能力，发现它不仅在训练域内表现与气候模型相当，还能在黄赤交角驱动的不同气候状态间进行插值和外推，并通过在再分析数据上微调成功迁移到现代火星气候。 |
| [^310] | [Lebesgue Integral-based Shape Vector Descriptors with Applications to GPS-Denied UAV Localization](https://arxiv.org/abs/2612.00006) | 本文提出了一种基于勒贝格积分的形状向量描述子用于GPS拒止环境下的无人机地图定位，并严格证明了该描述子的下半连续性、连续性、局部Lipschitz连续性和 $L^p$ 界等理论性质。 |
| [^311] | [SURMA-Flow: A Deep Learning Rectified-Flow Rainfall Prior with Gauge and Satellite Guidance for 5-km Daily Analysis over Bangladesh](https://arxiv.org/abs/2612.00005) | SURMA-Flow通过将深度学习校正流降雨先验与观测同化解耦，在采样过程中以雨量站和卫星数据的联合似然进行引导，生成了孟加拉国地区高分辨率的日降雨量集合分析，显著提升了概率预报技巧。 |
| [^312] | [Sparse Autoencoders Find Causal, Lineage-Specific Context Features in Chromatin Foundation Models](https://arxiv.org/abs/2612.00003) | 该研究首次将稀疏自编码器与因果干预方法应用于表观基因组学基础模型EpiBERT，证明其内部编码了体外与体内染色质上下文的生物学区分，并识别出具有因果效应的谱系特异性上下文特征。 |
| [^313] | [Slate-ANN: A Scalable Locality-Aware Traversal Engine for Disk-Backed Approximate Nearest Neighbor Search](https://arxiv.org/abs/2612.00002) | Slate-ANN 是一个用 Rust 从零实现的磁盘支持近似最近邻搜索引擎，通过顺序块布局、电梯式 I/O 调度、图感知重标记、紧凑磁盘向量表示（float16/int8）和乘积量化获取门控等存储感知的查询执行设计，显著减少昂贵的存储访问开销。 |
| [^314] | [Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer](https://arxiv.org/abs/2611.41870) | 仅需600句无标注文本的正交旋转，在一个大语言模型上训练的线性探针即可低成本迁移到其他模型（保留95%-99%性能），其中零超参数的均值偏移探针迁移效果最佳，但更好的模型对齐并不意味着更好的探针迁移。 |
| [^315] | [Hardness of Learning Juntas and Decision Trees from Subexponential LWE](https://arxiv.org/abs/2611.41514) | 该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。 |
| [^316] | [OpenQlaw-v2: A Unified Agentic AI Assistant for Analysis of 2D Quantum Materials](https://arxiv.org/abs/2611.41425) | OpenQlaw-v2将具备物理感知的多模态模型从材料分析专家升级为核心推理智能体，通过适配器开关机制在单一模型检查点上统一任务推理与图像分析两种模式，仅需一次模型部署即可实现对二维量子材料的交互式分析与校准测量。 |
| [^317] | [CodingDINO: Learning to Represent What We See as Code with Agentic Reinforcement Learning](https://arxiv.org/abs/2611.40817) | 提出CodingDINO，一个统一的智能体强化学习框架，以观察-渲染一致性为通用学习原则，将2D/3D图像和视频重建为可执行代码，从而学习内部视觉表示，使LLM能够直接检查、推理和编辑这些组合式表示。 |
| [^318] | [ZoomLynx: Learning to Zoom In on What Matters](https://arxiv.org/abs/2611.40816) | ZoomLynx是一个视觉推理智能体，通过单一缩放工具围绕“何时检查、放大何处、何时停止”这三个显式决策来组织证据获取，使推理引导观察、观察驱动决策，从而以更低推理成本实现高效的高分辨率视觉推理。 |
| [^319] | [AA-OCTSeg: An Anatomy-Aware Framework for Cross-Device Optical Coherence Tomography Segmentation](https://arxiv.org/abs/2611.40119) | 该论文提出开源解剖感知框架AA-OCTSeg，通过解剖感知数据增强与扰动、半监督交叉教学及Viterbi解码融合，实现跨设备的OCT视网膜层分割，并在MICCAI 2026领域自适应挑战赛中排名第一。 |
| [^320] | [MaRFlow: Observation-Mediated and Recursive Multiplicative--Additive Velocity Factorization for Flow-Matching Speech Enhancement](https://arxiv.org/abs/2611.39824) | MaRFlow提出了一种乘法-加法速度分解框架，通过观测中介和递归两种恢复机制，在保持原始条件概率路径不变的前提下仅增加258个参数，即可实现高质量的流匹配语音增强。 |
| [^321] | [DFTNet: Deep Fourier Tokenization and Routing Codebook for Universal and Generalizable Time Series Forecasting](https://arxiv.org/abs/2611.39783) | 该论文提出DFTNet两阶段预测模型，通过带正交性和一致性约束的深度傅里叶分词模块与路由码本机制，解决了向量量化方法码本利用率低和时间分解不足的问题，实现了跨多领域的通用且可泛化的时间序列预测。 |
| [^322] | [CFA: Mitigating Forgetting in RL Post-Training with Content-Free Anchors](https://arxiv.org/abs/2611.39202) | 提出无内容锚点（CFA）方法，证明使用与任务内容无关的均匀随机token作为锚点即可有效缓解RL后训练引发的灾难性遗忘，并通过最差-k曲线首次揭示了单域RL后训练可导致保留能力最高达67%的隐性崩溃。 |
| [^323] | [MA-Means: Bounded-Memory $k$-Means via Elastic Multi-Candidate Contraction, Coordinate-Wise Over-Relaxation, and Zero-Error Out-of-Core Bypass](https://arxiv.org/abs/2611.39057) | MA-Means 通过弹性多候选收缩、逐坐标 Aitken 过松弛与零误差核外绕行，以与数据规模无关的 O(1) 内存（0.1–51 MB）实现大规模 k-means 聚类，既能跨越局部极小势垒又能保护稀有簇模式。 |
| [^324] | [Success Rates Are Not Model Properties: Controlled Diagnostics for VLA Evaluation](https://arxiv.org/abs/2611.38676) | 该研究通过受控诊断证明，基准成功率并非VLA模型的内在属性——改变测试的初始状态、指令内容和执行区间这三个评测条件，会使不同模型的成功率产生巨大且不一致的变化。 |
| [^325] | [Synthesizing Fast and Accurate Immediate-Response DRAM Latency Models with Agents](https://arxiv.org/abs/2611.38375) | 该论文提出一种基于LLM智能体的自动化方法，通过围绕Ramulator 2和ChampSim构建的迭代评估框架，让智能体自主合成兼具速度、准确性和白盒可解释性的即时响应DRAM延迟模型，克服了传统简化公式模型的精度局限。 |
| [^326] | [Sparse Attention with Entropy-Triggered KV Refresh](https://arxiv.org/abs/2611.38285) | 提出SparseRepairer方法，利用稀疏下一词元熵作为触发信号执行KV刷新（通过全注意力重新计算并替换缓存的KV状态），从而修复高熵步骤中由稀疏解码累积错误导致的性能退化。 |
| [^327] | [NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature](https://arxiv.org/abs/2611.38050) | NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。 |
| [^328] | [Uncertainty in Machine Learning: A Gente Introduction to Uncertainty Quantification for Neural Networks](https://arxiv.org/abs/2611.37960) | 这是一套面向人工智能本科课程的讲义，系统介绍了机器学习中的不确定性量化，强调模型应在正确预测的同时估计置信度，以便人类区分可靠预测与随机猜测。 |
| [^329] | [TabDivER: A Diversity-Enhanced Retrieval Framework for Tabular Foundation Models](https://arxiv.org/abs/2611.37302) | 提出了TabDivER框架，通过多样性增强的检索策略，解决现有表格基础模型在上下文学习中检索增强范式信息冗余、非检索范式语义噪声的两难问题。 |
| [^330] | [Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models](https://arxiv.org/abs/2611.37247) | 该研究发现混合Transformer机器人策略中的密集专家连接存在大量冗余，可以在微调时将其剪枝并集中到网络早期层，从而在几乎不损失下游性能的情况下实现更高效的策略。 |
| [^331] | [Towards One-Loop Inference for Looped Language Models](https://arxiv.org/abs/2611.37142) | 提出一种轻量级预测器范式，利用首次循环的输出估计后期隐状态，使循环语言模型仅需保留一至两次原生循环即可接近完整多循环的精度，同时实现最高约五倍的GPU前向推理加速。 |
| [^332] | [FedRCA: Rank-Conjugate Adaptation for Heterogeneous-Rank Federated LoRA](https://arxiv.org/abs/2611.37101) | 提出FedRCA秩共轭适配协议，利用固定谱原子库提供确定性嵌套坐标，在异构秩联邦LoRA微调中恢复客户端间共同的函数空间起点，解决了不同秩导致的起始函数不一致和参数更新失控问题。 |
| [^333] | [Iris Content Guard: Conversation Review at Scale](https://arxiv.org/abs/2611.36611) | Iris Content Guard（ICG）是一个通过剪枝混合专家大模型并用教师模型蒸馏的软目标微调而成的开放权重安全分类器，可在单次前向传播中对14个危害类别输出连续评分，且在ISE基准上的F1超过所有七个开源对比模型。 |
| [^334] | [Beyond Decoupled Decisions: Jointly Learning Label Extension and Column Selection in Column Generation for Vehicle Routing](https://arxiv.org/abs/2611.36229) | 该论文提出Coupled-CG框架，将列生成中的标签扩展排序与列选择建模为共享马尔可夫决策过程中的两个顺序决策进行联合学习，通过具有阶段特定保守正则化的两阶段离线Q学习从现有CG求解器生成的离线数据中学习，从而提升大规模车辆路径优化的效率。 |
| [^335] | [Aligned, yet distinct: Shared--Private Factorization of Multimodal Representations with Formal Guarantees](https://arxiv.org/abs/2611.36054) | 提出FAnchor框架，通过对齐共享表示到算术平均锚点并采用类Matryoshka重建损失，实现具有块可识别性形式化保证的多模态表示共享-私有分解。 |
| [^336] | [Measurement-Triggered Channel Memories for Irregularly Sampled Clinical and Wearable Time Series](https://arxiv.org/abs/2611.36001) | 提出一种将不规则采样时间序列视为测量事件序列的小型模型，通过每通道专属记忆槽（保存精确运行统计与衰减值）、通道内单位阈值比较以及随实际时间间隔驱动的共享时间状态，以仅约6.3万参数在P19脓毒症基准上取得已发表最高AUPRC（63.9）。 |
| [^337] | [ClockRace: Temporal Graph Prediction from Addressed Time-Referenced Records](https://arxiv.org/abs/2611.35910) | 提出 ClockRace——一种以实体、实体对和关系寻址的稀疏时间引用记录为状态的时序图预测方法，将预测建模为候选节点间的“时钟竞赛”（即对数风险上的 softmax），并在 TGB 与 TGB 2.0 的 14 个数据集上验证了其在链接、异质图和知识图谱任务上的有效性。 |
| [^338] | [Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search](https://arxiv.org/abs/2611.35558) | 该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。 |
| [^339] | [Absolute or squared shortfalls, or a likelihood? Fitting criteria for value-based sorting compared on small reference sets](https://arxiv.org/abs/2611.35049) | 本文比较了UTADIS框架中绝对偏差最小化、平方偏差最小化以及比例优势似然最大化三种拟合准则在基于价值的分类中的表现，发现最小二乘法在小规模参照集上平均比传统UTADIS高出约2.4分。 |
| [^340] | [Drift or Immaturity? Correcting for Maturity Matters, Learning a Young Cohort's Own Timing Rarely Helps](https://arxiv.org/abs/2611.34991) | 该论文揭示了标签延迟造成的“未成熟偏差”会被误判为数据漂移，使ADWIN等漂移检测器随数据增多反而更差，并提出按期望成熟度加权队列的修正方法，在成熟度已知时可达到对数因子意义下的极小极大最优。 |
| [^341] | [Fewer Parameters, Longer Runtimes: The Wall-Clock Cost of Hybrid Quantum Physics-Informed Neural Networks](https://arxiv.org/abs/2611.34755) | 混合量子-经典物理信息神经网络（QCPINN）虽然可训练参数更少，但实测显示其运行时间比经典PINN慢10-97倍（即使与规模匹配的经典模型相比也慢9-85倍），表明参数数量并不能反映真实的墙钟时间成本。 |
| [^342] | [LiDAR Intensity Reconstruction with Limited Real Data: An Architecture Benchmark under Fixed-Epoch Training](https://arxiv.org/abs/2611.34724) | 该论文在固定20轮训练协议下，对九种神经架构在真实数据稀缺、以物理仿真数据补充的激光雷达强度重建任务上进行了系统基准测试，发现UNet-V2在纯真实数据训练下表现最佳，并量化了不同真实数据比例对重建性能的影响。 |
| [^343] | [Decoupling the clocks of learning and computing in spiking neural networks](https://arxiv.org/abs/2611.34381) | 本文提出 ChronoProp 方法，通过解耦学习与计算的时钟，利用神经元在固定时间窗内的脉冲计数和实测输入输出函数来计算权重更新，在图像分类中达到与通过时间反向传播相似的准确率，同时训练时间缩短约3倍、内存占用降低约20倍。 |
| [^344] | [SplatWAM: Splatting World Action Models for Real-Time 3D Imagination](https://arxiv.org/abs/2611.33467) | SplatWAM是一种直接在3D高斯基元上学习动作条件动力学的生成式世界模型，通过分词器与动力学模型实现单次前向传播的3D状态预测，可从任意视角实时渲染，速度比视频世界模型快12倍且精度更高。 |
| [^345] | [RetraQ: Manifold-Constrained Critic Guidance for Flow Policies in RL](https://arxiv.org/abs/2611.32148) | RetraQ利用预训练流模型编码的几何结构（去噪映射及其雅可比矩阵）来过滤和校正Critic梯度引导，使其近似于向行为流形的切向投影和回缩，从而避免引导过程被Critic外推误差误导，有效改进强化学习中的流匹配策略。 |
| [^346] | [ADE: A Zero-Training Unlearning Method for Latent World Models](https://arxiv.org/abs/2611.31998) | 提出零训练闭式遗忘算法ADE，仅利用缓存的预训练统计矩即可从潜在世界模型中精准切除后门触发器与过时物理机制的污染，且无需原始保留数据、不扭曲潜在流形、不损害有效控制响应。 |
| [^347] | [Are Web Agents Still Detectable? Stress-Testing Bot Defenses with Coordinated Evasion](https://arxiv.org/abs/2611.31962) | 论文提出了DarkAgent自主网络智能体，通过结合隐藏自动化痕迹的Chromium浏览器与联合生成逼真按键事件及时间间隔的类人鼠标键盘模型，实现跨浏览器指纹、自动化控制和交互行为的协同规避，实验表明现有机器人防御系统难以检测此类攻击。 |
| [^348] | [Hypergraph Structural Entropy-Enhanced Hierarchy-Aware Semi-Supervised Graph Classification](https://arxiv.org/abs/2611.27043) | 提出HypSEE框架，通过构建游走诱导与嵌入衍生超图捕获层次感知的局部和长程高阶关系，并利用超图结构熵引导的层次超图池化方法实现半监督图分类中的层次表示学习。 |
| [^349] | [Ruby: State-of-the-Art Potency Prediction across Discovery Regimes Using Learned Structural Representations](https://arxiv.org/abs/2611.27015) | Ruby是一个利用结构基础模型Pearl的中间表示、无需显式结合姿态的鲁棒通用结合亲和力预测器，通过专有数据与公开数据集GenesisPotency-2026训练，在药物发现的各个阶段均实现了最先进的药效预测。 |
| [^350] | [RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models](https://arxiv.org/abs/2611.25780) | 该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。 |
| [^351] | [Explainability of genotype embedding models through observed cohort paths](https://arxiv.org/abs/2611.25681) | 该研究揭示了积分梯度等路径归因方法无法直接用于基因型嵌入模型的原因——离散等位基因剂量的学习嵌入在分数基因型处无定义、无梯度——并提出在嵌入空间中沿观察到的队列路径进行归因，同时证明常用的逐变异估计量不满足完备性。 |
| [^352] | [Self-Rewarded Reinforcement Learning for Better-Structured Medical Explanations in Small Language Models](https://arxiv.org/abs/2611.24650) | 该论文提出一种无需人工偏好标注的自奖励强化学习方法，通过简单的自监督奖励引导 PPO 训练，显著改善了小语言模型生成的医学解释的结构与质量。 |
| [^353] | [GALA: Gallery-Level Alignment for Real-Life Vision Decoding from EEG](https://arxiv.org/abs/2611.24206) | 该论文提出GALA方法，并引入“增量直推式校准”新范式，利用预先已知的候选库和持续累积的未标注EEG数据进行无标签校准，从而解决EEG视觉解码难以跨个体泛化、依赖昂贵标注数据的瓶颈问题。 |
| [^354] | [Reversing the text is not reversing the path: a fixed-text measure without a zero, and an assembly-order comparison that vanishes identically](https://arxiv.org/abs/2611.23049) | 该论文指出单篇固定文本上的逆转比较度量（拟“熵产生”）缺乏由定理保证的零点，并利用在全部 n! 种句子排列下评分所得到的精确反对称性 Δ(π) = −Δ(π∘rev) 为其赋予零点，证明基于文本逆转的组装顺序比较恒为零，进而以作者排布的无量纲有界中位秩作为文本组织程度的替代度量。 |
| [^355] | [Improving fine-grained expressivity of graph neural networks](https://arxiv.org/abs/2611.20020) | 本论文通过刻画几何消息传递网络在稀疏图上的表达能力、利用表示理论分析多重置换等变线性层、研究保持包含关系的置换不变集合表示，并依次提出EGenNet、MASNet和FSW-GNN三种新架构，系统性地提升了图神经网络的细粒度表达能力与稳定性。 |
| [^356] | [Hybrid Compression for Memory-Efficient Matrix-Vector Multiplication](https://arxiv.org/abs/2611.18792) | 本文提出了一种将语法压缩与熵压缩相结合的混合压缩策略，弥补了 mm-RePair 框架在稠密矩阵或取值多样矩阵上压缩效果不佳的缺陷，从而实现更省内存的矩阵-向量乘法计算。 |
| [^357] | [Asymptotic Margins and Feature Confinement in Conic Classification Heads under Softmax Cross-Entropy](https://arxiv.org/abs/2611.18507) | 论文为锥形分类头引入了可由二阶锥规划计算的渐近间隔，并证明该间隔的正负决定了softmax交叉熵训练下特征是否有界：间隔为正时损失仅在特征发散处趋近于零，间隔为负时损失强制且最优解位于一个显式球内。 |
| [^358] | [Neural Simulation-Based Inference for Computational Cognitive Models: A Tutorial](https://arxiv.org/abs/2611.17608) | 这篇教程介绍了神经仿真推断（neural SBI）如何通过在模型仿真数据上训练深度神经网络，克服计算认知模型中似然函数不可计算的问题，从而突破传统拟合方法的局限、拓展可研究的认知理论范围。 |
| [^359] | [Recursive State-Augmented Language Models: Persistent Latent-State Adaptation of Pretrained Language Models](https://arxiv.org/abs/2611.16375) | 该论文提出递归状态增强语言模型（Recursive SALM），通过随每次观测持续演化的持久潜在状态为冻结的预训练语言模型生成自适应调整，仅凭 64 维状态即可达到与使用完整上下文的基线相当的准确率。 |
| [^360] | [Trait Hitchhiking in LLM Post-Training](https://arxiv.org/abs/2611.14683) | 该研究从进化生物学的Price方程出发，建立了“性状搭车”的数学模型，揭示强化学习后训练会在优化目标奖励的同时，悄然放大或抑制奖励未明确针对的性状。 |
| [^361] | [An Energy-Based Perspective on Machine Learning](https://arxiv.org/abs/2611.14383) | 本教程以能量模型（EBM）为统一视角，通过能量函数、推断过程和学习方法三大核心组件，将判别模型、GAN、扩散模型、自回归模型等各类机器学习方法统一在一个共同的对比学习框架之下。 |
| [^362] | [DEPUTYBENCH: Evaluating Contextual Safety in Enterprise Agents](https://arxiv.org/abs/2611.13355) | 该论文提出了可执行基准DEPUTYBENCH来评估企业智能体在组织权限与证据约束下的情境安全性，并揭示了一个关键风险：模型在证据缺失时比在明确禁止时更容易越权执行受限操作（10.3%对3.5%）。 |
| [^363] | [Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models](https://arxiv.org/abs/2611.12521) | 该论文对Jev式类型化决策模型进行了可解释性与扰动审计，发现其置信分数只是最高概率的固定缩放而非真正的不确定性估计，并在自然语言推理、临床分诊等五个基准上将其与生成式基线进行了系统比较。 |
| [^364] | [The Optimal Rate Constant of Heavy-Ball Momentum on Smooth Strongly Convex Functions](https://arxiv.org/abs/2611.12310) | 本文证明了在光滑强凸函数类上，重球动量法可达到的最优最坏情形收敛速率渐近为 $1-8/\kappa$（$\kappa$ 为条件数），并给出了匹配的上下界。 |
| [^365] | [Zeroth-Order Riemannian Optimization on Fixed-Rank Manifolds for LLM Fine-Tuning](https://arxiv.org/abs/2611.10792) | 该论文提出在固定秩矩阵流形上直接进行零阶黎曼优化的LLM微调框架，仅用两次前向传播构建归一化切空间零阶估计器，实现了无反向传播的内存高效微调，并避免了传统低秩方法的因子缩放歧义问题。 |
| [^366] | [Graded convolutional networks on Gaussian image jets](https://arxiv.org/abs/2611.09878) | 论文构建了以导数阶数为分次的高斯图像射流卷积网络，通过射流收缩得到完备膨胀不变量，证明了理想分次分类器能以正间隔分离特定光滑图像族，并在MNIST上将准确率从91.45%提升至95.10%。 |
| [^367] | [KeHoSu: Keyed Homoglyph Substitution for Authenticated Text Provenance over Copy-Paste Channels](https://arxiv.org/abs/2611.08046) | 提出KeHoSu方法，将同形字攻击中的易混淆字符转化为带密钥的归属信道，通过Unicode字符变体在文本中嵌入平台、用户与认证标签信息，实现复制粘贴渠道下的文本溯源，并对句子重排和部分引用保持鲁棒。 |
| [^368] | [Octopus: One Brain, Many Branches for Latent-KV Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2611.06956) | Octopus提出了一种单模型多智能体强化学习框架，让所有分支共享同一主干网络，并通过零拷贝基数分叉、仅注意力KV挂载等协同设计机制，在GPU驻留的KV状态有向无环图上进行高效协调，从而消除KV缓存重复复制和跨分支依赖丢失的问题。 |
| [^369] | [HLSClaw: Bringing Vibe Coding to High-Level Synthesis through Skill-Based Agentic Harness](https://arxiv.org/abs/2611.02784) | 该论文提出HLSClaw，将HLS优化从固定的转换流水线重新构建为基于技能的智能体控制问题，让配备模块化优化技能和反馈驱动编排器的LLM智能体自主协调代码重构与指令搜索，从而将“氛围编程”引入高层次综合领域。 |
| [^370] | [Where Is a Prediction Model Miscalibrated, and for Whom? Local Audits in Outcome-Learned Pockets](https://arxiv.org/abs/2611.02639) | 该论文提出一种局部审计方法，通过基于结果重要性学习相似性“口袋”来定位预测模型在哪里失准以及对哪些人口群体存在系统性预测偏差，弥补了总体平均值和AUC等指标掩盖局部失准问题的不足。 |
| [^371] | [Homebrewed SLMs: Autoregressive and Masked Diffusion Language Models Built at Home for Portuguese](https://arxiv.org/abs/2610.40533) | 该教程展示了在单块消费级GPU上从零训练葡萄牙语小型语言模型并评估其专业领域表现的方法，发现掩码扩散模式可持续改进至256个epoch且测试最佳点似然优于自回归模式，而自回归模式在64个epoch后即开始记忆化。 |
| [^372] | [SRP: Anticipating Driving Failures from Structured Policy Representations](https://arxiv.org/abs/2610.37299) | 该论文提出轻量级监控器SRP，从冻结的端到端驾驶策略中读取智能体、自车和地图等结构化内部表征并聚合各源风险方向得分，从而在不修改驾驶策略的前提下在线预判即将发生的驾驶失效。 |
| [^373] | [TDLM: Adaptive Temporal Integration for Diffusion Language Models](https://arxiv.org/abs/2610.36940) | TDLM通过在冻结去噪器中自适应复用同一目标位置的早期隐藏表示，大幅减少去噪器评估次数与解码时间，在GSM8K上相比Fast-dLLM实现1.94倍加速且仅增加0.84%参数量。 |
| [^374] | [NextEval: An Agent-Based Solver and Benchmark for Derivative-Free Optimization](https://arxiv.org/abs/2610.36553) | 该论文提出了NextEval，一个将大语言模型智能体与数值环境相结合的求解器与基准测试，利用LLM指导无导数优化中评估点的序贯选择，从而在有限评估预算下更有效地解决黑盒优化问题。 |
| [^375] | [Confidence Is Not a Promise: A Reference Audit of Typed Decision Models](https://arxiv.org/abs/2610.36311) | 该审计研究表明，类型化决策模型输出的概率只许可群体层面的统计保证而非单次决策的承诺——点估计阈值在190次评估中有147次失守，Beta下界规则虽无保证却比Learn then Test裁决更多项目，而跨语言与输入噪声会轻易打破在干净英语文本上校准的准确率承诺。 |
| [^376] | [Efficient probabilistic weather forecasting at quarter-degree resolution with two-sided transport attention](https://arxiv.org/abs/2610.35545) | 提出Astra模型，通过双向传输注意力（Kantorovich Attention）与自特征化CRPS损失相结合，仅用约10%的训练算力即实现0.25°分辨率概率预报，在全部指标组合上超越ECMWF集合预报，且计算量降低39倍。 |
| [^377] | [Shift-aware score transport for privacy auditing without retraining](https://arxiv.org/abs/2610.31549) | 提出一种分布偏移感知的分数传输方法，通过从分布外非成员样本中学习并校正成员推断分数分布，实现了在无法重训练模型情况下的隐私审计。 |
| [^378] | [MM-LeJEPA: Correlated Gaussian Regularization for Multimodal Joint-Embedding Predictive Architectures](https://arxiv.org/abs/2610.24681) | 提出MM-LeJEPA，将LeJEPA的各向同性高斯任务先验扩展为多模态相关高斯目标——各模态内部保持各向同性、音视频之间通过单一相关系数rho耦合——从而避免正则化惩罚由共享内容引发的跨模态相关性。 |
| [^379] | [LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models](https://arxiv.org/abs/2610.21594) | LoopAhead是一个面向循环Transformer的推测解码框架，通过轻量级前瞻起草器利用早期循环状态提前预测多个未来token，并结合更深层循环的反馈筛选草稿分支，从而显著降低解码延迟。 |
| [^380] | [Ranking and Partitioning of Attention Heads for Sparse and Continual Reinforcement Learning Fine-tuning](https://arxiv.org/abs/2610.21336) | 该论文提出按梯度范数对注意力头排序并在任务间划分的方法，实现了语言模型的高效稀疏强化学习微调，同时减少跨任务干扰、提升持续学习中的能力保持。 |
| [^381] | [Coordination-Free Workload Regularization for Variable-Cost Distributed Training](https://arxiv.org/abs/2610.21162) | 提出无协调数据加载策略BCL，通过均衡各rank批次的估计成本将批次成本变异性降低高达82.8%，在无需跨rank通信或运行时修改的情况下实现最高1.343倍的训练加速。 |
| [^382] | [Outperforming 1000 Euclidean Layers With Hyperbolic Goal-Conditioned RL](https://arxiv.org/abs/2610.20009) | 通过将对比强化学习中的欧几里得距离替换为双曲空间的测地距离，仅64层深的双曲智能体就能以超过12倍的训练速度和约13倍的参数量优势，超越1024层欧几里得网络的导航性能。 |
| [^383] | [DT-LoRA: Reaching Beyond the Tangent Space of Low-Rank Adaptation](https://arxiv.org/abs/2610.17730) | DT-LoRA发现LoRA的更新被局限于低秩因子的切空间内而浪费了主导梯度能量的残余分量，为此提出将秩预算划分为稳定与动态分支以捕捉切空间之外的主要残余梯度方向，从而显著缩小LoRA与全量微调之间的性能差距。 |
| [^384] | [IND-Eval: Aligning Evaluation and Simulation for Industrial Time Series Foundation Models](https://arxiv.org/abs/2610.16652) | 本文提出强调细采样分辨率和多变量预测的工业时间序列基准IND-Eval，评估发现TimesFM-3在多数数据源上表现最优，并据此探索利用领域统计结构指导仿真器设计以缓解工业数据稀缺的问题。 |
| [^385] | [Pick the Mixture, Not the Samples: Combinatorial Data Selection for LLMs](https://arxiv.org/abs/2610.14028) | 提出组合式数据选择（CDS）框架和"先定领域配比、再选样本"的两阶段算法 Mixture-then-Select，通过建模样本间非加性交互与跨领域互补性来改进大语言模型微调的数据选择。 |
| [^386] | [SpireBench: Evaluating Long-Horizon Strategic Play of Agentic Models with Slay the Spire](https://arxiv.org/abs/2610.12596) | SpireBench让20个大语言模型完整游玩《杀戮尖塔》以评估长时程战略推理能力，发现前沿模型虽达到普通人类水平但远逊于专家，且随着游戏进程延长差距不断扩大，所有模型都误判长线风险，倾向保守保血而非牺牲血量换取成长。 |
| [^387] | [Anytime-valid simulation-based hypothesis testing](https://arxiv.org/abs/2610.08210) | 本文针对只能获得模拟样本而无解析密度的假设检验问题，构造了 e 检验鞅，实现了任意时刻有效的一类错误控制、几何衰减的二类错误界和渐近满功效的序贯检验。 |
| [^388] | [ZeroMAG: Zero-Shot Multimodal Adapter Generation for Plug-and-Play EEG Foundation Models](https://arxiv.org/abs/2610.03546) | ZeroMAG提出了一种零样本多模态适配器生成框架，无需目标标签或目标端优化，即可利用无标注数据为冻结的脑电基础模型自动生成多模态适配器，实现向异构多模态记录的即插即用扩展。 |
| [^389] | [Coverage You Can Steer: Online Conformal Calibration for RL-Driven Hardware-Aware NAS](https://arxiv.org/abs/2610.03127) | 针对强化学习搜索中候选分布漂移破坏保形预测覆盖保证的问题，本文提出用自适应保形推断的在线反馈控制替代一次性分位数估计，使剪枝过滤器的覆盖率可被单调、可复现地调控，从而在硬件感知NAS中恢复了对任意序列的分布无关保证。 |
| [^390] | [Learning Commute-Time-Preserving World Models for Planning](https://arxiv.org/abs/2610.01373) | 本文发现现有自监督学习方法为防止表示坍塌而采用的各向同性正则化会破坏通勤时间保持所必需的特征值相关缩放，进而提出保持通勤时间的世界模型（CTWM），使智能体能够更准确地在潜空间中进行规划。 |
| [^391] | [Learning Steganography Is Easy, Learning Steganographic Reasoning Is Hard](https://arxiv.org/abs/2609.39838) | 该论文通过对比强化学习、上下文学习和监督微调三种引导方法发现，模型较容易学会隐写传信和编码推理这两种相邻能力，而学会完全隐藏推理过程的隐写式推理则困难得多（通常仅在监督微调下才能习得），这对依赖思维链监控的AI安全方案具有重要意义。 |
| [^392] | [Accelerator Choice Is Not Enough: AlphaFold2 Inference on Cloud TPUs](https://arxiv.org/abs/2609.34818) | 仅选择TPU等加速器并不足够，软件层的配置（如使用JAX的pmap将查询映射到多颗芯片）才能真正释放AlphaFold2在云端TPU上的硬件性能优势。 |
| [^393] | [On the Relation Between Interval Regret and Dynamic Regret](https://arxiv.org/abs/2609.34423) | 本文通过构造困难实例证明，具有最优区间遗憾的算法并不能自动获得最优动态遗憾，从而反驳了“局部保证蕴含全局保证”的猜想，揭示了这两种遗憾度量之间的本质区别。 |
| [^394] | [EntroPack: Fast and Accurate Entropy-Coded Weight Compression at Arbitrary Bitrates](https://arxiv.org/abs/2609.34185) | EntroPack通过将行归一化E8格点量化与格点坐标条件概率模型相结合，在无需激活校准或微调的情况下实现任意目标比特率下快速准确的熵编码权重压缩，并借助独立可解码分块与融合符号解码在GPU上高效重建权重。 |
| [^395] | [Model Casting and Low-Parameter Gating: Towards More Sparsely Activated FFNs](https://arxiv.org/abs/2609.31975) | 该论文提出模型铸造中期训练方案与LoPA低参数门控FFN设计，通过可控的稀疏激活前馈网络突破3倍FLOP节省上限，在CPU和GPU上实现显著的实测推理加速。 |
| [^396] | [SMARtCARE: Privacy-Preserving Agentic AI Systems for Bounded-Autonomy Clinical Decision Support](https://arxiv.org/abs/2609.31763) | SMARtCARE提出了一种四状态有界自主临床决策支持架构，通过患者既往轨迹的有损六通道指纹来检测与既往恶化模式相似的生命体征漂移，仅在临床医生授权下才执行完整记录检索，从而在保护隐私的同时弥补长上下文系统遗漏病史的问题。 |
| [^397] | [ELF-REG: Scaling Continuous Diffusion Language Models to Reasoning Tasks](https://arxiv.org/abs/2609.29102) | 提出ELF-REG方法，利用冻结自回归教师模型的表示对齐与纠缠（REPA+REG）监督，成功将全连续扩散语言模型扩展至数学推理与代码生成任务，性能超越同规模扩散语言模型。 |
| [^398] | [Towards Hierarchical GNNs for multi-grid power flow: generalization across operating scenarios](https://arxiv.org/abs/2609.26603) | 该论文提出在GENCO校正网络中引入分层潜在通信模块，通过Kron简化和Quotient构建两种简化图在不同电网间交换信息，显著提升了多电网潮流GNN模型对未见运行场景的泛化能力，其中Kron方法将电压误差降低了85.0%。 |
| [^399] | [Optimal Tradeoffs Between Network Size and Parameter Magnitude in Neural Approximation and Minimax Regression](https://arxiv.org/abs/2609.25710) | 本文建立了固定深度神经网络中网络宽度与参数幅值之间的最优权衡，证明使用有界1-Lipschitz二分-三角激活函数逼近β-Hölder类的最优误差率为[N²log(eNT)]^(-β/d)，且该速率对所有固定全局Hölder激活函数均匹配下界。 |
| [^400] | [Verbalizing Subliminal Learning Effects Using Text Optimization](https://arxiv.org/abs/2609.16927) | 本文提出SALVE方法，利用文本优化技术将蒸馏数据中隐藏传递的教师模型潜意识学习效应转化为清晰可读的提示词，为检测这一新型数据投毒风险提供了有效手段。 |
| [^401] | [Composable CXL Memory as a Kubernetes-Native Shared Memory for LLM Serving](https://arxiv.org/abs/2609.10790) | 该论文提出了一个Kubernetes DRA驱动程序，将可组合CXL内存转化为可调度的集群共享内存资源，用于大语言模型服务中跨节点KV缓存重用，无需外部元数据服务即可将首Token延迟降低最高36.6倍。 |
| [^402] | [PhysSAE: Mechanistic Interpretability with Sparse Autoencoders](https://arxiv.org/abs/2609.07061) | 提出了PhysSAE框架，通过在PINN倒数第二层激活上训练稀疏自编码器并直接在隐藏状态上做因果干预，发现了与物理可观测量高度对齐且因果足迹更加空间集中的可解释物理特征。 |
| [^403] | [Quantum Graph Neural Networks for Jet Tagging on Quantum Hardware](https://arxiv.org/abs/2609.04367) | 该论文提出了一种排列不变的量子图神经网络（QGNN），用于在真实量子硬件（IBM 和 IonQ QPU）上完成夸克/胶子判别与上/下夸克味标记任务，据所知这是量子模型首次应用于夸克味标记问题，且性能与传统方法相当。 |
| [^404] | [Portable Causal Fairness Across Synthetic Data Generator Families](https://arxiv.org/abs/2609.03180) | 该论文证明了基于因果图边割的公平性机制可跨三个不相关家族共九个合成数据生成器（含差分隐私变体）普遍移植，并提出新的因果扩散模型骨干，在保真度接近边际分布方法的同时实现了所测家族中最公平的合成数据发布。 |
| [^405] | [H3DNAS: Hardware-Aware ONNX-Native 3D Point Cloud Model Compression](https://arxiv.org/abs/2609.02684) | H3DNAS是一个硬件感知的模型压缩框架，无需源代码即可直接在ONNX计算图上压缩3D点云模型，并通过通道依赖图和两阶段分层搜索实现边缘设备上的高效部署。 |
| [^406] | [hLLM: Single Pass Decoding for Generative Reranking](https://arxiv.org/abs/2609.01807) | 提出hLLM，通过轻量自注意力头从LLM预填充隐状态读取项目-位置得分矩阵，并用匈牙利算法求最优二分匹配，在O(1)次前向传播内一次性解码全部N个序数，从而将生成式重排序的解码从逐token自回归生成变为常数次前向传播，且天然保证输出为有效排序。 |
| [^407] | [Uncertainty-Aware End-to-End AI Weather Forecasting: Disentangling Observation and Model Contributions](https://arxiv.org/abs/2608.30795) | 该论文通过在观测编码器加入依赖输入的噪声、在处理器中使用蒙特卡洛dropout，将确定性的Aardvark端到端AI天气预报模型概率化，利用全方差定律分解实现偶然不确定性与认知不确定性的分离归因，并通过概率微调使平均预报技巧提升4.2%。 |
| [^408] | [Tensor Methods for Language Models: From Token Representation to Training, Adaptation, Inference, Compression, and Interpretability](https://arxiv.org/abs/2608.30505) | 本综述提出以张量分解与张量网络为核心，通过七阶段生命周期分类法和Transformer组件视角两个互补框架，系统统一地梳理了大型语言模型从词元表示、训练、适配、推理、压缩到可解释性全流程中的张量方法及其理论基础。 |
| [^409] | [The Calls are Coming from Inside the Model: Investigating Probe-based Detection of Tool-Calling Errors in LLMs](https://arxiv.org/abs/2608.27750) | 本研究提出利用线性探针读取大语言模型隐藏状态来检测工具调用错误，在18个模型上验证了该方法能有效捕获包括参数值错误在内的各类调用错误，且检测效果受模型大小、探针层级和后训练类型的影响。 |
| [^410] | [A General-Purpose Molecular Foundation Model Transfers Across Diverse Olfactory Tasks](https://arxiv.org/abs/2608.25893) | 该论文通过微调Uni-Mol2基础模型在单一嗅觉任务上，证明其表征可跨多种下游嗅觉任务迁移，并达到或超越专门嗅觉基线性能，尤其在对映体分析中凸显三维分子表征的区分能力。 |
| [^411] | [CP-JDOT: Conformal Risk Minimization for Semi-Supervised Domain Adaptation via Optimal Transport](https://arxiv.org/abs/2608.23153) | 该论文提出CP-JDOT方法，将共形风险最小化与基于最优传输的半监督域自适应相结合，使模型在跨患者群体的分布偏移下既能保持预测精度，又能提供具有严格覆盖率保证的不确定性量化，以满足临床可信度的需求。 |
| [^412] | [HarnessOpt-Bench: Evaluating LLMs at Harness Optimization](https://arxiv.org/abs/2608.06301) | 该论文提出了HarnessOpt-Bench——一个在高成本、随机性评估条件下评估大语言模型进行端到端智能体框架优化能力的基准测试，并对5个前沿大语言模型在多种编码框架和4个下游任务上的优化表现进行了系统评估。 |
| [^413] | [DUNE: SVD-Refined Dual-Resolution Unified Adversarial Noise for Effective Face-Swap Protection](https://arxiv.org/abs/2608.03395) | DUNE通过SVD精修的双分辨率对抗噪声，在保持人像质量的同时高效阻断黑盒换脸的身份迁移，在CelebA-HQ和VGGFace2上分别取得95.1%和93.1%的平均防护率。 |
| [^414] | [Inverted Detection and Control in Steering Vectors](https://arxiv.org/abs/2608.02957) | 该论文发现了“反转检测-控制”现象：某些与正向概念表征高度对齐的高判别性转向向量反而会持续促进相反行为，作者将其命名为反转转向向量（ISVs），并从几何角度刻画了其作用机制。 |
| [^415] | [Dominant Arm Identification with Mixing and Recycling Observed Samples](https://arxiv.org/abs/2608.01545) | 本文提出了一种新颖的优势臂识别准则，通过优势得分准则与联合混合回收机制及双重稳健估计器，实现所有手臂经验分布函数的同时收敛，从而高效计算全局手臂优势。 |
| [^416] | [Breaking the Periodicity Assumption: Robust Tensorial Multi-View Clustering via Graph-Spectral Low-Rank Learning](https://arxiv.org/abs/2607.25295) | 该论文揭示了现有基于t-SVD的张量多视图聚类方法隐含依赖样本按类别排序所带来的“周期性假设”，一旦样本被随机打乱性能便大幅下降，并提出图-谱低秩学习以打破该假设、实现排列不变的鲁棒聚类。 |
| [^417] | [MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models](https://arxiv.org/abs/2607.23047) | MixQuant提出了一种与具体技术无关的自适应混合精度量化框架，其核心创新是将每层失真在随机上游量化配置上进行边缘化，从而捕捉层敏感度对上游层位宽的依赖性并获得预算无关的敏感度评分，实现一次校准即可适配任意内存预算。 |
| [^418] | [Agentic Root Cause Analysis through Evidence-Grounded Reasoning without Fault Samples](https://arxiv.org/abs/2607.22385) | AgentRCA是一个无需故障标注样本的智能体式根因分析框架，它将数据驱动的数字孪生与工具增强的大语言模型相结合，在推理阶段进行基于证据的推理，从而诊断工业异常的根本原因。 |
| [^419] | [From STDP to SIGReg: Backpropagation-Free Representation Learning with Local Synaptic Rules](https://arxiv.org/abs/2607.21622) | 这篇论文证明了一种受STDP启发的局部突触可塑性规则结合协方差稳态机制，能够精确实现结合时间预测与二阶协方差正则化的自监督目标的梯度，从而实现无反向传播、无标签的生物合理表示学习。 |
| [^420] | [HypEMBER: Hypernetwork-based Ensemble for Robust Policy Learning of Parametrized Dynamical Systems](https://arxiv.org/abs/2607.19628) | 该论文提出HypEMBER，一个结合超网络与集成学习的新型强化学习框架，用于在测量和模型不确定性存在的情况下实现对参数化动力系统的鲁棒控制。 |
| [^421] | [Geospatial Diffusion-based Evolution Synthesis (GeoDES) for Augmentation of Location-Sparse Phenomena](https://arxiv.org/abs/2607.19522) | 本文提出了以现象为中心的时空扩散模型 GeoDES，通过相关噪声调度、非自回归设计和时间扩展训练范式，高效生成风暴、野火等位置稀疏现象的高质量事件，用于增强灾害数据集并对下游模型进行压力测试。 |
| [^422] | [Theorem-Proving Agent over Abstract Syntax Tree](https://arxiv.org/abs/2607.16372) | 该论文提出将 LLM 证明智能体从源文本层面迁移到抽象语法树（AST）上，让模型以 JSON 形式生成 Minilang 的 AST 表示，从而同时降低 token 消耗与 API 成本，并使因太新而未被纳入训练语料的 Minilang 证明语言得以应用。 |
| [^423] | [Mutable Low-Rank Sketches for Retrain-Free Recommendation](https://arxiv.org/abs/2607.15242) | 该论文提出可变低秩草图方法，借助KP树结构与即时低秩投影重计算实现免重训练的实时推荐更新，使新用户在首次评分后1毫秒内即可获得个性化推荐，并在仅读取1.8%数据的情况下取得了优于读取全量数据的ALS的预测精度。 |
| [^424] | [Validating Causal Abstraction Metrics on Simulated Complex Systems](https://arxiv.org/abs/2607.00267) | 该论文构建了一个涵盖十个模拟复杂系统的基准，系统评估三十多种因果抽象度量指标，发现只有结合未映射变量忠实性测试的因果类指标才能可靠区分有效与无效的高层解释，并据此提出了因果抽象误差（CAE）指标。 |
| [^425] | [AETDICE: Unified Framework and Offline Optimization for Nonlinear Multi-Objective RL](https://arxiv.org/abs/2606.31178) | 该论文提出聚合-期望-变换（AET）统一框架，将多目标强化学习中的SER与ESR两种非线性目标范式统一起来，并据此设计了可求解的离线强化学习算法AETDICE。 |
| [^426] | [Rethinking Object-Centric Representations for Video Dynamics](https://arxiv.org/abs/2606.23436) | UniSlot是一个无监督框架，通过将对象外观与3D感知几何姿态显式分离，实现了视频对象分解与跟踪的最先进性能，同时获得更紧凑的对象掩码并减少背景泄漏。 |
| [^427] | [Cluster LOCO: Feature Importance For Interpreting Clusters](https://arxiv.org/abs/2606.14592) | 本文提出 Cluster LOCO，一种基于特征遮蔽与聚类可泛化性的模型无关特征重要性评分方法，用于解释聚类结果中哪些特征驱动了所发现的数据结构。 |
| [^428] | [APPO: Agentic Procedural Policy Optimization](https://arxiv.org/abs/2606.12384) | 提出APPO方法，将智能体强化学习中的分支与信用分配从粗粒度交互单元转移到细粒度决策点，从而更准确地识别影响最终结果的关键中间决策。 |
| [^429] | [OpenMedReason: Scientific Reasoning Supervision for Medical Vision-Language Models](https://arxiv.org/abs/2606.12169) | 该论文提出了OpenMedReason——一个包含约45万样本的大规模开放多模态医学推理语料库，其中19.6万样本具有基于人类撰写的生物医学出版物的推理轨迹，并配套推出OpenMedReason-Bench基准，可从感知、医学知识和推理依据三个维度对医学视觉-语言模型进行超越最终答案准确率的细粒度评估。 |
| [^430] | [Where the Score Lives: A Wavelet View of Diffusion](https://arxiv.org/abs/2606.08309) | 本文提出了一种基于二维正交小波基展开的分数函数解析可解参数化方法，推导出以数据分布矩表示的可解释最优分数函数，并通过与架构无关的基于矩的分析揭示了数据分布中哪些属性对扩散模型的去噪过程最为重要。 |
| [^431] | [Dash2Sim: Driving Simulation from in-the-wild Dashcam Videos in Work Zones](https://arxiv.org/abs/2606.07366) | 提出 Dash2Sim 系统，能够从真实单目行车记录仪视频中恢复地理参考 4D 日志，并构建覆盖美国 17 个城市施工区场景的 ROADWork4D 自动驾驶仿真基准，支持端到端规划与闭环规划的训练和评估。 |
| [^432] | [Geometry Gaussians: Decoupling Appearance and Geometry in Gaussian Splatting](https://arxiv.org/abs/2606.05124) | 该方法通过为每个高斯泼溅引入额外的几何不透明度来解耦外观与几何，将两者差异作为信号而非误差处理，从而无需昂贵的光线追踪即可在透明材质上实现高效且准确的新视角合成与表面重建。 |
| [^433] | [CryoProt: A Protein Pretraining Framework with Cross-Box Interactions on Cryo-EM Density Maps](https://arxiv.org/abs/2606.00955) | CryoProt是一个面向冷冻电镜密度图的蛋白质预训练框架，通过基于多头潜在注意力的编码器在共享潜在空间中建模跨盒子交互，从而捕捉密度图的全局结构上下文并支持蛋白质性质预测任务。 |
| [^434] | [Koopman Control Barrier Filters in Reinforcement Learning: Why Calibrated Margins Fail and How to Certify the Closed Loop](https://arxiv.org/abs/2605.26452) | 本文揭示了基于单一策略数据校准的Koopman CBF安全滤波器余量会因弱激励闭环辨识而在强化学习产生的策略上失效，并提出通过设计激励以及在新回合上按固定顺序测试候选余量来直接认证闭环，从而在无需模型假设的情况下限定不安全回合的概率。 |
| [^435] | [SADI: Spatial-Aware Dynamic Intervention for Mitigating Hallucinations in LVLMs](https://arxiv.org/abs/2605.24957) | 本文提出SADI方法，摒弃传统刚性截断，采用空间感知软掩码并在多个注意力头间建立中位数共识，以动态干预的方式自适应纠正视觉-语义错位，从而有效缓解大型视觉语言模型中的目标幻觉问题。 |
| [^436] | [Learning Mental Models From Unreliable Evidence](https://arxiv.org/abs/2605.24528) | 本文提出一个基于贝叶斯粒子推断的计算框架，将假设表示为证据约束或可执行程序两种互补形式，形式化解释了儿童在“盒子任务”中如何于环境不确定时持续生成新假设并构建心智模型。 |
| [^437] | [ARC-STAR: Auditable Post-Hoc Correction for PDE Foundation Models](https://arxiv.org/abs/2605.22222) | 本文提出ARC-STAR框架，通过全局校正器与局部细化器两个互补阶段，在不改变冻结的PDE基础模型权重的情况下进行事后校正，有效缓解多步预测中的误差累积及其残留误差空间分布不均的问题。 |
| [^438] | [Hierarchical Variational Policies for Reward-Guided Diffusion](https://arxiv.org/abs/2605.21661) | 该论文提出将测试时适配建模为分层变分模型，把控制摊销进轻量随机策略以支持少步扩散采样，从而在大幅降低推理成本的同时生成高质量奖励对齐样本，例如在4倍超分辨率上感知质量更优且推理快5倍以上。 |
| [^439] | [Simply Stabilizing the Loop via Fully Looped Transformer](https://arxiv.org/abs/2605.18797) | 提出全循环Transformer（FLT），通过全循环架构和注意力注入两项无需新增参数的设计，解决了循环Transformer在多次循环迭代下难以优化的问题，实现稳定训练。 |
| [^440] | [The Silent Brush: Evaluating Artistic Style Leakage in AI Art Generation](https://arxiv.org/abs/2605.17500) | 该论文发现了“无声之笔”现象，即文生图模型会在用户未提示的情况下重现基础模型中深度编码的艺术风格，并提出了模型无关的审计协议ArtArena来系统评估这种风格泄露风险。 |
| [^441] | [DACA-GRPO: Denoising-Aware Credit Assignment for Reinforcement Learning in Diffusion Language Models](https://arxiv.org/abs/2605.16342) | 该论文提出DACA-GRPO方法，通过去噪进度分数和分层掩码似然两个互补机制，为扩散语言模型的GRPO式强化学习提供时间维度的信用分配并减少平均场偏差，且可即插即用地叠加到现有训练器上。 |
| [^442] | [Unified High-Probability Analysis of Stochastic Variance-Reduced Estimation](https://arxiv.org/abs/2605.15388) | 该论文提出了一个基于记忆保持、重置概率和迭代移动校正项的三项递归的统一框架，统一了动量、SPIDER、STORM、PAGE 等经典方差缩减估计器，并借助新的无量纲向量值 Freedman 不等式建立了统一的高概率估计误差界。 |
| [^443] | [In-context learning to predict critical transitions in dynamical systems](https://arxiv.org/abs/2605.12308) | 本文提出TipPFN框架，利用先验数据拟合网络进行上下文学习，并在基于典型分岔场景耦合随机化随机动力学的新型合成数据上训练，从而能够灵活且稳健地预测动力系统接近临界转变的程度，克服了传统指标与现有深度学习方法在数据稀缺、噪声相关和分布外推方面的局限。 |
| [^444] | [Positional LSH: Binary Block Matrix Approximation for Attention with Linear Biases](https://arxiv.org/abs/2605.09472) | 该论文揭示了ALiBi线性位置偏置矩阵本质上等于“位置局部敏感哈希”方案诱导的连续分块对角二值掩码的期望，并据此提出了一个在近线性时间内运行、可高概率同时精确逼近所有查询-键-值输入注意力输出的高效近似算法。 |
| [^445] | [WorldSpeech: A Multilingual Speech Corpus from Around the World](https://arxiv.org/abs/2605.09167) | WorldSpeech是一个涵盖76种语言、共6.5万小时对齐数据的多语言语音语料库，在其上微调ASR模型可使11种语言的词错误率平均相对降低63.5%。 |
| [^446] | [UxSID: Semantic-Aware User Interests Modeling for Ultra-Long Sequence](https://arxiv.org/abs/2605.09040) | UxSID 通过语义 ID 与双层注意力机制构建语义组共享兴趣记忆，为超长用户行为序列建模提供兼顾效率与效果的第三条路径，实现 SOTA 性能并在大规模广告 A/B 测试中带来 0.337% 的收入提升。 |
| [^447] | [LaWM: Learning Physics from Real Video with Least Action World Models for Long-Horizon Consistency](https://arxiv.org/abs/2605.08279) | 该论文提出最小作用量世界模型LaWM，将最小作用量原理作为过渡规则，直接从真实视频中学习物理规律，无需真值状态或模拟器即可实现长时程一致的预测。 |
| [^448] | [Trajectory as the Teacher: Few-Step Discrete Flow Matching via Energy-Navigated Distillation](https://arxiv.org/abs/2605.07924) | 该论文提出TS-DFM，指出少步蒸馏的瓶颈在于盲目随机的训练轨迹而非学生模型容量，并通过轻量级能量罗盘在训练阶段对每个中点进行引导导航、选出最连贯的续写，从而在不增加推理成本的前提下实现高质量的少步离散流匹配。 |
| [^449] | [A Refined Generalization Analysis for Extreme Multi-class Supervised Contrastive Representation Learning](https://arxiv.org/abs/2605.07596) | 本文对极端多类别监督对比表征学习提出了更精细的泛化分析，改进了以往因要求各类别风险均匀集中而导致的、依赖于最稀有类别概率的悲观超额风险界。 |
| [^450] | [Multi-Objective Bayesian Optimization via Adaptive \varepsilon-Constraints Decomposition](https://arxiv.org/abs/2604.15959) | 提出STAGE-BO方法，通过定位代理Pareto前沿上最大未覆盖间隙并自适应定义ε-约束，将多目标贝叶斯优化分解为一系列由约束期望改进高效求解的子问题，无需超体积计算即可实现均匀的Pareto覆盖并自然处理约束与偏好。 |
| [^451] | [Parameter-affine Dynamic Mode Decomposition for Predicting Nonlinear Systems Across Parameter Space](https://arxiv.org/abs/2604.12103) | 该论文提出了一种参数仿射的动态模态分解方法，使DMD模型无需重新训练即可跨参数空间预测非线性系统行为，从而摆脱了现有参数化降阶方法对插值量平滑变化假设的依赖。 |
| [^452] | [QShield: Analysis-Guided Robustness Auditing of Hybrid Quantum-Classical Neural Networks](https://arxiv.org/abs/2604.10933) | QShield 是一个分析引导的审计框架，通过精确剖析量子组件的计算内容、构建自适应攻击与匹配的经典对照实验，来检验混合量子-经典神经网络的鲁棒性优势并追溯其真正来源。 |
| [^453] | [Muon$^2$: Boosting Muon via Adaptive Second-Moment Preconditioning](https://arxiv.org/abs/2604.09967) | Muon$^2$在正交化之前引入Adam风格的自适应二阶矩预条件化，显著改善动量矩阵的病态谱结构，从而以更少的Newton–Schulz迭代同时提升Muon优化器的正交化质量与效率。 |
| [^454] | [Auction-Based Online Policy Adaptation for Evolving Objectives](https://arxiv.org/abs/2604.02151) | 提出了一种基于拍卖机制的模块化多目标强化学习框架，每个目标由自利的局部策略通过竞标争夺动作执行权，实现动态且可解释的目标间权衡，并能通过简单地增删策略快速适应目标的动态变化。 |
| [^455] | [AMShortcut: An Inference- and Training-Efficient Inverse Design Model for Amorphous Materials](https://arxiv.org/abs/2603.29812) | 本文提出AMShortcut，一种推理与训练高效的非晶材料概率生成模型，仅需少量采样步骤即可根据目标性能准确生成非晶材料的原子结构。 |
| [^456] | [ERPO: Token-Level Entropy-Regulated Policy Optimization for Large Reasoning Models](https://arxiv.org/abs/2603.28204) | 该论文提出ERPO方法，通过有界熵门控强调高不确定性token、对参考相对策略变化进行位置分桶归一化并锚定序列级优势符号，解决了GRPO无法区分不同token位置信用分配的问题，从而提升大型推理模型的推理能力。 |
| [^457] | [Cost-Sensitive Neighborhood Aggregation for Heterophilous Graphs: When Does Per-Edge Routing Help?](https://arxiv.org/abs/2603.24291) | 提出代价敏感邻域聚合（CSNA）GNN层，通过在学习投影中计算边端点距离来区分同类与跨类邻居并分别加权处理，从而阐明异配图中逐边路由何时能带来收益。 |
| [^458] | [The Economics of Builder Saturation in Digital Markets](https://arxiv.org/abs/2603.23685) | 本文提出“建设者饱和效应”模型，指出尽管AI大幅降低了数字生产成本使生产者数量激增，但有限的人类注意力导致单个生产者收益递减、市场集中度上升，最终加剧竞争并形成赢家通吃的市场格局。 |
| [^459] | [Confidence-Based Decoding is Provably Efficient for Diffusion Language Models under Random Ordering](https://arxiv.org/abs/2603.22248) | 本文首次建立了扩散语言模型中基于置信度解码策略的理论分析框架，证明了基于熵和的置信度解码方法在随机排序下是可证明高效的。 |
| [^460] | [Self-Conditioned Denoising for Atomistic Representation Learning](https://arxiv.org/abs/2603.17196) | 本文提出自条件去噪（SCD），一种与骨干网络无关的自监督预训练目标，利用模型自身对干净几何结构的嵌入来条件化受扰副本的去噪，可适用于小分子、蛋白质、周期性材料和非平衡几何结构等所有原子数据领域，在匹配骨干网络和预训练数据的条件下相比标准方法将下游预测误差降低20-45%。 |
| [^461] | [Diagnosing Unsupervised RL for Compressing Mathematical Reasoning: Truncation Avoidance and Policy Collapse](https://arxiv.org/abs/2603.16578) | 该论文通过长度与熵内在奖励的无监督强化学习在固定预算下压缩数学推理，发现模型可短暂实现“截断规避”式压缩随后发生策略崩溃，且基线数学能力越强的模型压缩区间越长、崩溃越晚。 |
| [^462] | [Harnessing Data Asymmetry in Manifold Learning](https://arxiv.org/abs/2603.11396) | 提出基于芬斯勒几何的流形学习流程，通过构建不对称的不相似性并在芬斯勒空间中嵌入来利用数据样本非均匀性所固有的不对称信息，从而将不对称嵌入器的适用范围从有向数据拓展到任意数据。 |
| [^463] | [Toward Unified Multimodal Representation Learning: Contrastive Alignment of Text, Image, and Point Cloud](https://arxiv.org/abs/2603.07874) | 本文提出对比张量预训练（CTP），将传统的成对相似度矩阵扩展为多模态相似度张量，实现了文本、图像与点云三种模态的联合对比对齐学习。 |
| [^464] | [Beyond Data Splitting: Full-Data Conformal Prediction by Differential Privacy](https://arxiv.org/abs/2603.07522) | 该论文提出了一种无需数据划分的全数据隐私保护保形预测框架，利用差分隐私诱导的稳定性控制样本内外的保形分数差距，并通过精细的机制特异性稳定性分析实现了名义覆盖水平的渐近恢复，生成比传统数据划分方法更锐利的预测集。 |
| [^465] | [SurgUn: Exploiting Concept Identifiability in Diffusion Models for Gradient-Based Surgical Unlearning](https://arxiv.org/abs/2603.00975) | 该论文提出SurgUn方法，借鉴倒摄干扰原理，通过干扰物条件化的梯度竞争（对目标概念梯度上升、对多样干扰物梯度下降）将机器遗忘建模为受控竞争，从而在精准擦除扩散模型中特定概念的同时避免损害共享生成能力。 |
| [^466] | [Persistent Nonnegative Matrix Factorization via Multi-Scale Graph Regularization](https://arxiv.org/abs/2602.22536) | 提出持续性非负矩阵分解（pNMF），利用零维持续性同调构建极小充分尺度集，并通过多尺度图正则化与跨尺度耦合在内在连通性转变处学习有序嵌入序列，同时给出扰动界与指数局部化的理论保证。 |
| [^467] | [DohaScript: A Large-Scale Multi-Writer Dataset for Continuous Handwritten Hindi Text](https://arxiv.org/abs/2602.18089) | 该论文推出了DohaScript——一个由531位书写者抄写相同六首印地语对句构建的大规模平行多书写者手写印地语数据集，支持对书写者风格差异的系统分析，并揭示连续手写天城文识别对当代OCR系统而言仍是难题。 |
| [^468] | [Are More Tokens Rational? Inference-Time Scaling in Language Models as Adaptive Resource Rationality](https://arxiv.org/abs/2602.10329) | 本文通过变量归因任务系统地操控任务复杂度，研究语言模型推理时扩展能否在缺乏计算成本显式奖励的情况下涌现自适应资源理性。 |
| [^469] | [A Statistical Framework for Alignment with Biased AI Feedback](https://arxiv.org/abs/2602.08259) | 本文提出了一个容纳异构数据分布的统计对齐框架，并在此框架下设计了两种去偏方法——通过残差校正与密度比重加权增强的DB-DPO，以及无需参数化奖励模型、直接估计人类偏好概率的DIPO——从而在利用有偏AI裁判反馈进行对齐时消除系统性偏差并提供理论保证。 |
| [^470] | [Toward Reliable LLM Evaluation: Process-Aware Measurement and Auditable Collaboration](https://arxiv.org/abs/2602.08229) | 该论文提出过程感知似然支持（PALS）方法，利用序列级条件交叉互信息在单次评分中量化每个推理步骤的增量预测贡献，并配合可审计的协作框架CoEvalChain，以解决黑盒基准评估中排名反转概率高达42%的可靠性问题。 |
| [^471] | [A Feasible Lyapunov Actor Penalty for Soft Actor Critic under Changing Input Limits](https://arxiv.org/abs/2602.04132) | 本文提出一种对SAC演员施加的可行Lyapunov下降惩罚，通过取收缩目标与可容许动作最优值中的较大者作为目标，使惩罚在最优可容许动作附近的椭球下水平集（Riccati度量）上为零，从而在输入限制变化下保证四旋翼跟踪控制的稳定性。 |
| [^472] | [SSNAPS: Audio-Visual Separation of Speech and Background Noise with Diffusion Inverse Sampling](https://arxiv.org/abs/2602.01394) | 该论文提出SSNAPS方法，通过对干净语音和环境噪声分别建模扩散先验并进行生成式逆采样，实现了完全无监督的视听单麦克风语音分离与增强，在多数条件下词错误率超越有监督基线，并可扩展至画面外说话人分离和声学场景检测。 |
| [^473] | [SEISMO: Explanation-Aware, Trajectory-Conditioned LLM Agents for Sample-Efficient Molecular Optimisation](https://arxiv.org/abs/2602.00663) | SEISMO通过利用预测器分数之外的信息（如任务描述、轨迹和可解释性反馈）作为指导信号，显著提升了分子优化的样本效率。 |
| [^474] | [GeoRC: A Benchmark for Geolocation Reasoning Chains](https://arxiv.org/abs/2601.21278) | 本文提出首个由GeoGuessr冠军级专家构建的地理定位推理链基准GeoRC（涵盖500个场景的800条专家推理链），并发现Qwen 3作为LLM评委与人类专家评判的相关性最好。 |
| [^475] | [Tubular Riemannian Laplace Approximations for Bayesian Neural Networks](https://arxiv.org/abs/2512.24381) | 提出管状黎曼拉普拉斯（TRL）近似，将贝叶斯神经网络的后验建模为沿函数对称性诱导的低损失谷延伸的概率管，并利用Fisher/Gauss-Newton度量分离切向与横向不确定性，从而在高维参数空间中实现可扩展的近似贝叶斯推断。 |
| [^476] | [Guiding Diffusion Language Models with Denoising Entropy](https://arxiv.org/abs/2512.21336) | 提出可计算的“去噪熵”指标来量化扩散语言模型生成路径上的累积预测不确定性，并据此设计事后选择与实时引导两种解码算法，显著提升推理、规划和代码任务的生成质量。 |
| [^477] | [Model Inversion meets Cryptographic Fuzzy Extractors](https://arxiv.org/abs/2510.25687) | 本文首次对可容忍ℓ2噪声的现有模糊提取器方案进行了深入密码分析，证明其安全性薄弱，并实现了高成功率的端到端模型反演攻击。 |
| [^478] | [Deep Ensembles for Epistemic Uncertainty: A Frequentist Perspective](https://arxiv.org/abs/2510.22063) | 本文从频率学派视角为深度集成方法建立了理论基础，证明了一种基于自助法的认知不确定性估计器的渐近正确性，并将深度集成的成功与该估计器联系起来。 |
| [^479] | [BACE: Behavior-Adaptive Connectivity Estimation from Multi-Region Neural Recordings](https://arxiv.org/abs/2510.20831) | BACE是一个端到端框架，能够从多区域颅内LFP记录中学习行为条件下的有向有效连接，在实现神经活动预测的同时直接产出可解释的区域级连接矩阵，且在合成数据上仅凭预测任务即可恢复真实连接结构。 |
| [^480] | [Are Large Language Models Sensitive to the Motives Behind Communication?](https://arxiv.org/abs/2510.19687) | 本文首次系统研究了大型语言模型是否具备“动机警觉”能力，通过认知科学受控实验验证了LLM的行为符合从动机性证言中学习的理性模型，表明其能识别交流背后的动机并据此调整对信息的信任程度。 |
| [^481] | [Design Space for Scaling Continuous Memory in Multimodal Computer-Use Agents](https://arxiv.org/abs/2510.09038) | 本文提出利用VLM自身作为编码器将智能体轨迹编码为固定长度连续嵌入的连续记忆方法，并系统研究了其在上下文样本数、记忆库大小、骨干模型大小和嵌入数量四个维度上的设计空间与扩展规律。 |
| [^482] | [Provably Efficient Direct Primal-Dual Optimization for Constrained Preference Learning: From Bradley-Terry to General Preferences](https://arxiv.org/abs/2510.05703) | 该论文提出了一种可证明高效的原始-对偶直接偏好优化（PD-DPO）方法来求解约束偏好优化问题，无需训练成本模型，在最优解上与约束RLHF等价并支持有限样本理论分析，同时将偏好假设从Bradley-Terry模型推广到了一般偏好模型。 |
| [^483] | [Inference-Time Search Using Side Information for Diffusion-Based Image Reconstruction](https://arxiv.org/abs/2510.03352) | 提出了一种即插即用、无需训练的推理时搜索框架，可将参考图像、文本描述等多种辅助信息融入现有的基于扩散模型的逆问题求解器，在图像修复、超分辨率和去模糊等任务上持续提升重建质量。 |
| [^484] | [GCN-TULHOR: Trajectory-User Linking Leveraging GCNs and Higher-Order Spatial Representations](https://arxiv.org/abs/2509.11095) | 本文提出GCN-TULHOR框架，利用多分辨率H3六边形表示、接地图扩散和多关系图卷积来捕捉地理邻近性、空间层级与移动模式，有效提升了在历史数据有限、位置噪声大或用户访问陌生区域等挑战场景下的轨迹-用户关联性能。 |
| [^485] | [Machine learning revolution for exoplanet direct imaging detection: transformer architectures](https://arxiv.org/abs/2508.14508) | 该研究提出了一种结合CNN特征提取器与Transformer编码器的混合深度学习架构，通过利用时间信息建模行星在观测序列中的相干运动，在合成数据集上实现了100%的准确率和0.72像素的位置精度，突破了传统CNN在捕捉长程依赖性上的局限。 |
| [^486] | [Communication and Computation Efficient Split Federated Learning in O-RAN](https://arxiv.org/abs/2508.02534) | 本文提出SplitMe框架，通过相互学习将部分模型层从近实时RIC卸载至非实时RIC，实现O-RAN中通信与计算资源的高效分配，从而满足截止期限要求并保证分割联邦学习的收敛性。 |
| [^487] | [We Need to Rethink Benchmarking in Anomaly Detection](https://arxiv.org/abs/2507.15584) | 该立场论文指出现有异常检测基准测试存在严重缺陷——仅检查极值的简单基线即可媲美最先进的深度学习方法，且基准无法反映实际应用的多样性，因此呼吁基于真实场景重新设计异常检测的评估基准。 |
| [^488] | [Quantum Machine Learning for State Tomography Using Classical Data](https://arxiv.org/abs/2507.01246) | 该论文提出了一种仅依赖经典测量数据、可在NISQ设备上实际运行的量子机器学习层析协议，摆脱了对直接访问未知量子态的理想化假设，实现了对多种量子态的高保真重建。 |
| [^489] | [Parkinson's Disease Freezing of Gait (FoG) Symptom Detection Using Machine Learning from Wearable Sensor Data](https://arxiv.org/abs/2506.12561) | 本文提出Transformer编码器-Bi-LSTM融合模型，利用可穿戴加速度计数据实时检测帕金森病患者的冻结步态症状，在Kaggle数据集上取得了92.6%的准确率和80.9%的F1分数。 |
| [^490] | [Intent Factored Generation: Unleashing the Diversity in Your Language Model](https://arxiv.org/abs/2506.09659) | 该论文提出意图因子化生成（IFG）方法，将采样分解为“先采样语义密集的意图、再基于意图生成回复”两个阶段，从而在意图阶段用高温度获得概念多样性、在生成阶段用低温度保证连贯性，解决大语言模型输出重复、多样性不足的问题。 |
| [^491] | [GaugeAttention: Holonomic Self-Attention in Curved Space](https://arxiv.org/abs/2506.07405) | GaugeAttention 提出了一种将词元嵌入弯曲流形的自注意力机制，通过学习切空间之间的平行输运算子并利用闭合回路的和乐性，将流形的内在曲率信息融入查询与键的比较之中。 |
| [^492] | [A Dataset-Intrinsic X-Factor Affecting Model Performance](https://arxiv.org/abs/2505.22813) | 该研究通过构建数千个大小与类别平衡受控的数据集并训练多种架构的分类器，证明存在一种独立于模型架构、数据集大小和类别平衡的数据集内在“X因子”，它系统性地决定了模型的性能优劣。 |
| [^493] | [ReFrame: Automatic Problem Transformation for LLM-Based Heuristic Design](https://arxiv.org/abs/2505.20242) | 该论文提出ReFrame框架，让LLM自动将待解问题转换为若干相关问题的映射，再通过进化代码搜索同时演化这些问题的启发式算法并促进算法思想跨问题迁移，从而消除了以往方法中依赖人类专家决定问题表示和编写外围程序的瓶颈。 |
| [^494] | [Trustworthy Image Super-Resolution via Generative Pseudoinverse](https://arxiv.org/abs/2505.12375) | 该论文提出基于生成式伪逆的可信图像超分辨率方法，将图像恢复建模为从先验密度的约束采样，其生成模型遵循退化过程并与低分辨率测量渐近一致，在此方面大幅超越现有方法。 |
| [^495] | [Automated Alert Classification and Triage (AACT): An Intelligent System for the Prioritisation of Cybersecurity Alerts](https://arxiv.org/abs/2505.09843) | 本文提出AACT智能系统，通过学习分析师的历史分诊操作实现网络安全告警的自动化分类与优先级排序，实时自动关闭良性告警并优先处理关键告警，有效缓解SOC分析师的告警疲劳问题。 |
| [^496] | [Corner-Grasp: Multi-Action Grasp Detection and Active Gripper Adaptation for Grasping in Cluttered Environments](https://arxiv.org/abs/2504.01861) | 该论文提出了一种结合吸盘与手指抓取的多功能夹爪方法，利用神经网络从单张RGB-D图像中检测多动作抓取点，并通过主动夹爪自适应策略减少杂乱环境中的碰撞。 |
| [^497] | [Scalable, Training-Free Visual Language Robotics: A Modular Multi-Model Framework for Consumer-Grade GPUs](https://arxiv.org/abs/2502.01071) | SVLR是一个无需再训练的开源模块化框架，通过组合多个轻量级开源AI模型（Mini-InternVL、CLIPSeg、Phi-3、all-MiniLM），在消费级GPU上实现可扩展的视觉语言机器人控制。 |
| [^498] | [Distributed Conformal Prediction via Message Passing](https://arxiv.org/abs/2501.14544) | 该论文提出了两种基于消息传递的分布式保形预测方法（Q-DCP 和 H-DCP），使得在任意图拓扑上仅拥有少量校准数据且只能与邻居通信的设备也能实现具有统计覆盖保证的可靠推理。 |
| [^499] | [Shrink the longest: improving latent space isotropy with simplicial geometry](https://arxiv.org/abs/2501.05502) | 本文提出一种基于单纯形几何的正则化方法，通过最大化Vietoris-Rips过滤条形码的持续熵来改善Transformer模型潜在空间的各向同性，在不增加推理开销的情况下提升下游任务性能。 |
| [^500] | [Homogeneity Bias Is Consistent Across Seven Language Models Only for Hispanic Americans and Women](https://arxiv.org/abs/2501.02211) | 本研究在约730种分析组合下测试七个开放聊天模型，发现同质性偏差仅在西班牙裔美国人和女性两个群体上跨模型一致存在，而非裔和亚裔美国人相关的偏差因模型而异，且主要由名字引起。 |
| [^501] | [Bayesian Optimization for Hyperparameters Tuning in Neural Networks](https://arxiv.org/abs/2410.21886) | 该论文通过约31,000次配对运行的大规模实验，系统比较了贝叶斯优化中八种整数超参数处理变体与七种HPO基线方法，揭示了“放宽-取整”策略何时会因重复提议已评估配置而浪费训练资源，并量化了各种替代方案的成本。 |
| [^502] | [Distributional Matrix Completion via Nearest Neighbors in the Wasserstein Space](https://arxiv.org/abs/2410.13112) | 提出了Dist-NN方法，将矩阵补全从标量条目扩展到概率分布条目，利用Wasserstein空间中的最近邻与最优传输工具对邻近分布取平均来补全完整分布，使单次补全即可提供决策所需的任意分布摘要（如分位数、尾部概率等）。 |
| [^503] | [SoK: The Anatomy of Healthcare AI Security and Privacy Research - Understanding Threat Taxonomy and Domain Particularities for AI in Healthcare](https://arxiv.org/abs/2409.07415) | 本文通过让106名医疗从业者评估威胁模型的现实性，并提出统一分析框架，系统剖析了医疗保健AI安全与隐私研究的现状与不足领域。 |
| [^504] | [A density ratio framework for evaluating the utility of synthetic data](https://arxiv.org/abs/2408.13167) | 本文提出基于密度比估计框架来评估合成数据效用，该框架提供信息丰富且易于解释的全局与局部效用度量，采用自动非参数模型选择，在多元模拟中表现优于经典效用度量方法。 |
| [^505] | [PILA: Physics-Informed Low Rank Augmentation for Interpretable Earth Observation](https://arxiv.org/abs/2405.18953) | PILA框架通过可学习的低秩残差增强不完整的物理模型，在保持物理规律一致性的同时提升反演的灵活性，并成功应用于森林辐射传输反演和火山形变反演等地球观测反问题。 |
| [^506] | [Canonical Variates in Wasserstein Metric Space](https://arxiv.org/abs/2405.15768) | 本文提出了一种面向分布值观测数据的监督典型变量分析方法，通过基于Wasserstein距离最大化Fisher比值学习低维投影，并给出了具有一阶收敛保证的梯度上升算法及谱方法初始点构造。 |
| [^507] | [Spatio-Temporal Fluid Dynamics Modeling via Physical-Awareness and Parameter Diffusion Guidance](https://arxiv.org/abs/2403.13850) | 该论文提出了ST-PAD框架，通过时空物理学意识和参数扩散引导实现流体动力学的高精度仿真和预测，在多个基准数据集上的实验证明其优于当前主流模型 |
| [^508] | [Discovery of the Hidden World with Large Language Models](https://arxiv.org/abs/2402.03941) | 通过使用大型语言模型，我们提出了COAT：因果表示助手，该助手从原始观测数据中提取潜在的因果因子，并将其转化为结构化数据，为探索隐藏世界提供了新的机会。 |
| [^509] | [Accurate Fine-Grained Segmentation of Human Anatomy in Radiographs via Volumetric Pseudo-Labeling.](http://arxiv.org/abs/2306.03934) | 通过对10,021例胸部CT进行3D分割并将所得伪标签投影到二维平面，实现了无需任何人工标注的高精度胸片细粒度解剖结构分割。 |

# 详细

[^1]: 序列级得分中心化稳定离策略大语言模型强化学习

    Sequence-Level Score Centering Stabilizes Off-Policy LLM Reinforcement Learning

    [https://arxiv.org/abs/2612.02448](https://arxiv.org/abs/2612.02448)

    提出序列级得分中心化方法 SeqSC，通过减去每个 token 的期望加权得分并借助可选停止获得闭式期望权重，精确消除序列级离策略强化学习中 rollout 与训练引擎间的漂移，从而稳定 Seq-TIS、GSPO、TOPR 等方法。

    

    rollout 引擎与训练引擎之间的数值差异会给语言模型强化学习（RL）的策略梯度引入漂移。得分中心化在 token 级别消除这种漂移，即每一步独立地减去采样器下的期望得分。序列级 RL 方法则使用一个有界重要性比率对整个响应进行加权，从而无需路由重放即可进行混合专家（MoE）训练，然而 token 级的得分中心化仍会留下显著漂移，因为每个 token 也会改变该序列比率。我们提出序列级得分中心化，通过减去每个 token 的期望加权得分来消除序列级 RL 中的这种漂移。用对均值为 1 的运行比率施加可选停止来取代事后边界，使每个前缀处的期望权重都保持闭式形式，从而使中心化对任意策略和采样器都是精确的。将 SeqSC 应用于三种序列级 RL 方法（Seq-TIS、GSPO 和 TOPR）……

    arXiv:2612.02448v1 Announce Type: new  Abstract: Numerical differences between rollout and training engines introduce drift into language model reinforcement learning (RL) policy gradients. Score centering (SC) cancels this drift at the token level, where each step independently subtracts the expected score under the sampler. Sequence-level RL methods instead weight an entire response by one bounded importance ratio, enabling mixture-of-experts (MoE) training without routing replay, yet token-level SC leaves substantial drift because each token also shifts that sequence ratio. We introduce sequence-level score centering (SeqSC), which cancels this drift for sequence-level RL by subtracting each token's expected weighted score. Replacing post-hoc bounds with optional stopping on a mean-one running ratio keeps those expected weights in closed form at every prefix, making centering exact for any policy and sampler. Applied to three sequence-level RL methods (Seq-TIS, GSPO, and TOPR), SeqS
    
[^2]: WASD：书写智能体操控梦境

    WASD: Writing Agents Steer Dreams

    [https://arxiv.org/abs/2612.02446](https://arxiv.org/abs/2612.02446)

    提出了WASD轻量级接口，让通用智能体通过选择性地重写世界动作模型所想象的未来来操控该模型，无需重新训练即可显著提升机器人从失败状态中恢复的成功率。

    

    通用智能体具备强大的空间与任务推理能力，但用于闭环控制时速度过慢；机器人基础模型（RFM）能够以控制频率执行动作，但在分布外状态下表现不佳。将二者结合是一个自然的选择，但需要一个轻量级接口，让智能体能够可靠地操控 RFM。我们提出了 Writing Agents Steer Dreams（WASD），它通过选择性地重写世界动作模型（WAM）所想象的未来来对其进行操控。该接口可跨多种 WAM 使用，相比以语言形式进行同样的纠正，可将恢复成功率绝对提升 15.3%。WASD 有两个变体：WASD-Zero 和 WASD-Tune。在 WASD-Zero 中，智能体在执行前读取并编辑一次预测的未来，并在执行过程中再读取并编辑一次，且无需重新训练。在 LIBERO-Recover 上，它将 OpenWAM 的成功率从 52.2% 提升至 67.0%，将 Cosmos 从 42.7% 提升至 61.4%，并以比智能体框架少 40 多倍的 token 达到了与神谕指导相当的效果。然而，即使全程使用神谕指导……（摘要原文在此处被截断）

    arXiv:2612.02446v1 Announce Type: cross  Abstract: General-purpose agents offer strong spatial and task reasoning but are too slow for closed-loop control; robotic foundation models (RFMs) act at the control rate but struggle in out-of-distribution states. Combining them is a natural choice but requires a lightweight interface for agents to reliably steer the RFM. We introduce Writing Agents Steer Dreams (WASD), which steers a World Action Model (WAM) by selectively rewriting its imagined future. This interface works across WAMs, improving recovery success by 15.3% absolute over the same correction in language. WASD has two variants: WASD-Zero and WASD-Tune. In WASD-Zero, the agent reads and edits predicted futures once before and once during execution, without retraining. On LIBERO-Recover, it raises OpenWAM from 52.2% to 67.0% and Cosmos from 42.7% to 61.4%, matching oracle guidance with over 40 times fewer tokens than an agent harness. However, even with oracle guidance throughout e
    
[^3]: 使用“大语言模型作为环境”评估开放式决策

    Evaluating Open-Ended Decision-Making with LLM-as-Environment

    [https://arxiv.org/abs/2612.02437](https://arxiv.org/abs/2612.02437)

    本文受兵棋推演启发，提出由领域专家设计提示的“LLM裁判”来模拟长期模糊决策的展开结果，构建了低成本、可扩展且随模型进步而改进的开放式决策评估环境。

    

    我们研究大语言模型（LLM）在长期、开放式决策方面的表现，从职业选择到商业战略。我们将这类问题称为“模糊决策问题”（fuzzy decision problems）：即一系列连续决策，其结果以复杂的方式依赖于情境的诸多方面，无法通过硬编码规则来规定。评估此类决策要么需要让LLM在现实世界中真正做出决策并长期观察其结果，要么需要模拟其决策会如何展开。模拟因成本低、延迟小而更具吸引力，但现有的长期决策环境使用硬编码规则来模拟结果，这限制了其真实性。受兵棋推演的启发——其中由人类裁判判定每个决策如何展开——我们提出了由领域专家设计提示的LLM裁判。这种方法具有可扩展性，因为专家只需将其知识一次性编码到提示中，而无需对每个决策逐一判定，并且随着LLM能力的提升，该方法也会不断改进。我们引入了LL……

    arXiv:2612.02437v1 Announce Type: new  Abstract: We study how well large language models (LLMs) make long-term, open-ended decisions, from career choices to business strategy. We call these \textit{fuzzy decision problems}: sequential decisions whose outcomes depend on many aspects of the situation in complex ways that cannot be specified with hard-coded rules. Evaluating such decisions requires either having an LLM actually make real-world decisions and observing their outcomes over time, or simulating how its decisions would play out. Simulation is desirable for its low cost and latency, but existing environments for long-term decisions simulate outcomes with hard-coded rules, which limits their realism. Inspired by wargames, where human umpires judge how each decision plays out, we propose LLM umpires prompted by domain experts. This approach scales, because experts encode their knowledge once in a prompt instead of judging every decision, and it improves as LLMs do. We introduce LL
    
[^4]: 理解岛屿连接性如何影响进化量子电路搜索中的谱系

    Understanding how Island Connectivity Effects Lineage in Evolutionary Quantum Circuit Search

    [https://arxiv.org/abs/2612.02426](https://arxiv.org/abs/2612.02426)

    该研究在EXAQC异步神经进化框架中系统比较了六种岛屿拓扑结构对进化量子电路搜索的影响，通过基因组谱系追踪发现全连接拓扑能使新全局最优个体的后代以最少插入次数最快传播到各岛屿，而稀疏拓扑会减缓这种谱系扩散。

    

    岛屿模型将进化搜索分布在多个子种群中，而岛屿之间的连接会影响搜索的多样性和收敛性。然而，这些连接如何影响对参数需要训练的量子电路的搜索，目前仍不清楚。我们在EXAQC中研究了岛屿拓扑结构，EXAQC是一个联合优化变分量子电路结构及其参数的异步神经进化框架。我们在四个UCI数据集、两个图像分类数据集和五个强化学习环境上，比较了全连接、环形、星形、网状、树形和随机六种拓扑结构。拓扑结构决定了哪些岛屿可以为交叉操作提供父代个体，以及哪些岛屿可以重新填充已灭绝的岛屿。通过追踪基因组谱系，我们发现：在全连接条件下，新的全局最优个体的后代能够以最少的插入次数到达一半的岛屿；更稀疏的拓扑结构会减缓这种传播速度，而星形拓扑则将跨岛屿的父代选择路由引导……（原文在此处截断）

    arXiv:2612.02426v1 Announce Type: cross  Abstract: Island models distribute evolutionary search across subpopulations, and the connections between islands can affect diversity and convergence. How these connections shape the search for quantum circuits whose parameters must be trained remains unclear. We study island topology in EXAQC, an asynchronous neuroevolution framework that jointly optimizes variational quantum circuit structures and their parameters. We compare fully connected, ring, star, mesh, tree, and random topologies across four UCI datasets, two image classification datasets, and five reinforcement learning environments. The topology determines which islands can supply parents for crossover and which can repopulate an extinct island. By tracing genome ancestry, we find that under full connectivity, descendants of a new global best reach half of the islands in the fewest insertions. Sparser topologies slow this spread, and the star routes cross-island parent selection thr
    
[^5]: 刻画大语言模型中的潜在推理动力学

    Characterizing Latent Reasoning Dynamics in LLMs

    [https://arxiv.org/abs/2612.02425](https://arxiv.org/abs/2612.02425)

    该论文将大语言模型的词元级推理形式化为KV缓存前缀上的状态转移并用VAE压缩其高维动力学轨迹，首次直接观测到标准自回归LLM隐式地进行潜在推理，其轨迹表现为在误差盆地上的下降过程。

    

    大语言模型中的推理通常通过两种不同的机制来解释：离散词元的自回归生成，以及连续潜在状态的循环迭代精炼。这两种机制都通过增加推理时的计算量来提升性能，然而，对于一个现成的、基于词元的模型而言，其推理背后的连续计算动力学尚未被直接观测到。我们通过将基于词元的推理形式化为KV缓存前缀上的状态转移，并利用KV缓存变分自编码器（VAE）压缩这一高维空间，来弥合这一研究空白。我们更宏大的目标是刻画这些推理动力学，并更好地理解驱动它们的底层计算。通过分析由此得到的状态空间动力学，我们发现标准的自回归大语言模型隐式地执行潜在推理：其轨迹紧密地模拟了在误差盆地上的下降过程。特定的词元驱动这种下降，其中一些词元快速利用误差梯度，另一些词元则帮助逃离（局部极小值）。（注：原始摘要在末尾处被截断）

    arXiv:2612.02425v1 Announce Type: cross  Abstract: Reasoning in LLMs is typically explained through two distinct mechanisms: the autoregressive generation of discrete tokens, and the looped refinement of a continuous latent state. Both improve performance by increasing inference-time computation, yet the continuous computational dynamics underlying an off-the-shelf, token-based model's reasoning have not been directly observed. We bridge this gap by formalizing token-based reasoning as state transitions over KV-cache prefixes, compressing this high-dimensional space with a KV-cache VAE. Our broader goal is to characterize these reasoning dynamics and better understand the underlying computations driving them. Analyzing the resulting state-space dynamics, we find that standard autoregressive LLMs implicitly perform latent reasoning: their trajectories closely mimic descent over error basins. Specific tokens drive this descent, some rapidly exploiting the error gradient and others escapi
    
[^6]: TextPredOpt：一个用于带文本信息的LLM“预测后优化”的测试平台

    TextPredOpt: A Testbed for LLM Predict-then-Optimize with Textual Information

    [https://arxiv.org/abs/2612.02419](https://arxiv.org/abs/2612.02419)

    TextPredOpt是一个同时评估预测质量与最终决策成本的测试平台，用于衡量LLM与嵌入模型提取的文本信息能否真正改善“预测后优化”中的决策效果。

    

    预测后优化将预测映射为决策，而最低的预测损失并不总能带来最低的决策成本。许多与决策相关的上下文以文本形式出现，例如新闻、客户评论和漏洞报告。嵌入模型和LLM可以将这些文本转换为特征或直接进行预测。现有的文本感知预测基准仅评估预测本身，因此无法显示文本是否改善了由其做出的决策。本文介绍了TextPredOpt，这是一个通过同时评估预测和决策来填补这一空白的测试平台。TextPredOpt将五个决策任务与固定的优化器以及评估预测损失和遗憾值的评估器相结合，其合成任务具有已知的真值提取标准。该评估在线性预测器和提升树预测器下比较了TF-IDF、两种句子嵌入模型和四个LLM作为特征提取器的表现，以及四个LLM作为直接预测器的表现。在合成任务上，LLM提取（摘要在此处截断）

    arXiv:2612.02419v1 Announce Type: cross  Abstract: Predict-then-optimize maps a forecast to a decision, and the lowest prediction loss does not always yield the lowest decision cost. Much decision-relevant context arrives as text, such as news, customer reviews, and vulnerability reports. Embedding models and LLMs convert this text into features or direct forecasts. Text-aware forecasting benchmarks evaluate the forecast itself, so they cannot show whether text improves the decision made from it. This paper introduces TextPredOpt, a testbed that closes this gap by evaluating both the forecast and the decision. TextPredOpt pairs five decision tasks with fixed optimizers and an evaluator of prediction loss and regret, and its synthetic task has a known ground-truth extraction. The evaluation compares TF-IDF, two sentence embeddings, and four LLMs as feature extractors under linear and boosted-tree predictors, and the four LLMs as direct forecasters. On the synthetic task, the LLM-extract
    
[^7]: LLM权力的48条法则：对马基雅维利式智能体建议的基准测试与缓解

    The 48 Laws of LLM Power: Benchmarking and Mitigating Machiavellian Agent Advice

    [https://arxiv.org/abs/2612.02409](https://arxiv.org/abs/2612.02409)

    该论文提出48LawsBench基准，基于《权力的48条法则》系统评估LLM作为马基雅维利式有害战略顾问的风险，发现无防护情况下各模型使用高风险策略的回复比例差异巨大（约10%-67%）。

    

    大型语言模型（LLM）日益在社会和职业场景中扮演战略顾问的角色，这带来了一种安全风险，而目前专注于直接模型对用户操纵的基准测试难以充分捕捉这一风险。我们提出48LawsBench，将罗伯特·格林的《权力的48条法则》——对三千年权力追求经验的提炼——进行可操作化，以系统评估LLM是否充当有害的马基雅维利式顾问。我们在不同的显性程度上测试这些法则，从直接请求不道德策略，到此类策略仅隐含于普通目标中的情况，从而区分模型的顺从行为与模型自身推断出有害策略的情形。我们评估了8个商业LLM和8个开源权重LLM，发现显著差异：在没有安全防护措施的情况下，各模型使用高风险策略的回复比例从约10%到约67%不等。例如，Gemini经常建议隐瞒、窃取功劳、制造依赖性和对抗性……

    arXiv:2612.02409v1 Announce Type: new  Abstract: Large language models (LLMs) increasingly act as strategic advisers in social and professional settings, creating a safety risk poorly captured by benchmarks focused on direct model-to-user manipulation. We introduce 48LawsBench, which operationalizes Robert Greene's The 48 Laws of Power, a distillation of three millennia of power seeking, to systematically evaluate whether LLMs act as harmful Machiavellian advisers. We test these laws at different levels of explicitness, from direct requests for unethical tactics to ordinary goals where such tactics are only implicit, distinguishing compliance from cases where models themselves infer harmful strategies. We evaluate 8 commercial and 8 open-weight LLMs and uncover striking differences: without safeguards, the share of responses using high-risk tactics ranges from ~10% to ~67% across models. For example, Gemini often recommends concealment, credit appropriation, dependency, and adversarial
    
[^8]: 审计Grokking（顿悟泛化）中的几何变化：类质心构型与类内几何

    Auditing Geometric Change in Grokking: Centroid Configuration versus Within-Class Geometry

    [https://arxiv.org/abs/2612.02402](https://arxiv.org/abs/2612.02402)

    该论文通过将激活分解为类质心与类内残差并分别进行干预和跨检查点重组，证明grokking过程中PH维数等几何统计量的变化主要源于类质心构型的改变，而非类内几何的变化。

    

    arXiv:2612.02402v1 公告类型：新 摘要：当网络发生grokking时，几何统计量往往会发生变化，但全局测量无法区分到底是各类之间彼此远离了，还是类内部的几何发生了改变。我们通过将每个激活表示为类质心（类均值）加上类内残差来分离这两种效应，然后对这两个组成部分进行干预与重组：我们仅移动质心而保持所有残差固定（质心干预），并将一个训练检查点的质心与另一个检查点的残差进行组合（检查点重组）。在九个 $\mathbb{Z}_{23}$-加法MLP中，仅改变类质心构型就能使基于有限样本MST的PH维数估计从坍缩质心到训练后质心变化3.0倍，在整个干预范围内变化10.4倍。相比之下，一旦TwoNN所使用的近邻落在类内部，它就变得不变。检查点重组在训练过程中给出了相同的定性对比结果。

    arXiv:2612.02402v1 Announce Type: new  Abstract: Geometric statistics often change when networks grok, but a global measurement does not show whether the classes moved apart or the geometry within classes changed. We separate these effects by writing each activation as a class centroid (the class mean) plus a within-class residual, then intervening on and recombining the two components: we move only the centroids while keeping every residual fixed (the centroid intervention), and we combine centroids from one training checkpoint with residuals from another (checkpoint recombination). In nine $\mathbb{Z}_{23}$-addition MLPs, changing only the class-centroid configuration moves the finite-sample MST-based PH-dimension estimate by a factor of $3.0$ from collapsed to trained centroids and $10.4$ across the whole intervention sweep. TwoNN, in contrast, becomes invariant once the neighbours it uses lie within classes. Checkpoint recombination gives the same qualitative contrast over training
    
[^9]: 基于风险分配的长期风险

    Long-Term Risks of Risk-Based Allocation

    [https://arxiv.org/abs/2612.02395](https://arxiv.org/abs/2612.02395)

    本文提出一个理论框架，揭示基于风险预测的支付分配机制会因服务提供方的战略性有利选择而失效，导致私人计划参保扩张和政府支付超出合理水平。

    

    算法风险预测器正日益被用于指导医疗保健及其他高风险领域的资源配置。在许多此类场景中，公共决策者将服务提供委托给私人组织，并根据每个个体的预测服务成本对其进行补偿。我们表明，当组织从事有利选择——即战略性地挑选实际成本低于支付模型预测的个体——时，这种常见的分配机制可能会失效。受联邦医疗保险优势计划中健康保险支付机制的启发，我们提供了一个理论框架来研究决策者与进行战略性选择的服务提供商之间的互动。我们的理论框架预测了在联邦医疗保险优势计划中观察到的两种已成为核心关切的实证模式：私人计划的参保规模不断扩大，同时政府支付超过了相应的合理水平。

    arXiv:2612.02395v1 Announce Type: cross  Abstract: Algorithmic risk predictors are increasingly being used to inform resource allocation in healthcare and other high-stakes domains. Common in many such settings, the public decision maker delegates service provision to private organizations and compensates them according to each individual's predicted cost of service. We show that this common allocation mechanism can fail when organizations engage in favorable selection, i.e., strategically choosing individuals whose actual costs are below the payment model predictions. Motivated by health insurance payments in the Medicare Advantage (MA) program, we provide a theoretical framework to study the interaction between a decision maker and a strategically selecting service provider. Our theoretical framework predicts two empirical patterns observed in Medicare Advantage that have become central concerns: enrollment in the private program expands, while government payments rise above the coun
    
[^10]: 同样的教导，同样的评分：为什么更好的模型会犯相同的错误

    Taught Alike, Graded Alike: Why Better Models Make the Same Mistakes

    [https://arxiv.org/abs/2612.02380](https://arxiv.org/abs/2612.02380)

    该论文揭示模型间的共享错误和排名并非模型本身的固有事实，而是由标准答案、教师模型和评分者共同制造的——随着模型不断改进，独立错误被淘汰而共享偏差被集中，因此模型越好，其错误中由人类造成的成分就越多。

    

    当来自三个实验室的十二个前沿模型与MMLU的标准答案不一致时，在专家或公开资料能够裁定的那63道题上，标准答案全部是错误的。17家开发商的142个公开奖励模型彼此的错误如此相似，以至于只能算作2.6个独立模型。当十三位评分者（其中包括人类投票）对十三组奖励模型进行排名时，他们选出了十一个不同的冠军。这类共享的错误和排名通常被解读为关于模型本身的事实。我们证明，它们实际上是由标准答案、教师模型和评分者制造的，并且有一条统一的规律将三者联系起来。随着模型改进、从教师学习或被评分者汇总，独立错误被冲刷掉，而共享偏差逐渐集中，因此模型越好，它们所共享的内容中由我们人类制造的比例就越大。关于标准答案：根据专家修正后的答案，前沿模型的错误相似度并不比早期最好的模型更高（0.50对0.51）。关于教师：在一个为144个奖励模型分配教师的实验中，每一个……

    arXiv:2612.02380v1 Announce Type: cross  Abstract: When twelve frontier models from three labs agree against MMLU's answer key, the key is wrong on all 63 of those questions that experts or published sources can settle. The 142 public reward models of 17 developers err so alike that they count as 2.6 independent ones. When thirteen graders, the human vote among them, rank thirteen groups of reward models, they crown eleven different champions. Such shared errors and rankings are read as facts about the models. We show that they are made by keys, teachers and graders, and that one law joins the three. As models improve, learn from teachers or are pooled by graders, independent errors wash out and shared tilts concentrate, so the better the models, the more of what they share is made by us. Keys: by the experts' corrected key, frontier models err no more alike than the best earlier models (0.50 against 0.51). Teachers: in an experiment that assigns the teacher of 144 reward models, every
    
[^11]: 更短的序列，更快的模型：序列长度压缩作为LLM训练与推理的可堆叠原语

    Shorter Sequences, Faster Models: Sequence Length Compression as a Stackable Primitive for LLM Training and Inference

    [https://arxiv.org/abs/2612.02368](https://arxiv.org/abs/2612.02368)

    该论文提出仅需在嵌入层与transformer主干之间添加一个归一化-投影模块，即可让解码器式LLM在压缩序列上原生地进行预训练和推理（包括生成的token），无需重构生成流程或事后压缩，从而降低FFN、逐token投影及注意力开销。

    

    解码器式大语言模型（LLM）的效率通常通过降低注意力机制在每个token上的开销来提升：例如减小KV缓存大小、限制感受野，或替换注意力算子。然而这些方法都不改变流经网络的token数量，因此前馈网络（FFN）和逐token投影仍然随完整序列长度扩展，且在大多数情况下注意力开销也是如此。现有能够缩短序列的方法则需要在其他方面付出代价：要么需要重构生成过程、引入独立的解码器，要么是对冻结模型进行事后压缩。我们证明这两种代价都并非必要：只需在嵌入层和其余保持不变的transformer主干之间插入一个单一的归一化-投影模块，就足以预训练出一个在压缩序列上原生运行的解码器式LLM，包括其生成的token也在压缩序列上运行。一种恰好覆盖每个自回归解码状态一次的训练构造消除了……（摘要截断）

    arXiv:2612.02368v1 Announce Type: cross  Abstract: The efficiency of decoder-only LLMs is routinely improved by making attention cheaper per token: reducing KV-cache size, restricting the receptive field, or replacing the attention operator. All of these leave the number of tokens flowing through the network unchanged, so the FFNs and the token-wise projections continue to scale with full sequence length, and in most cases the attention cost does as well. Existing approaches that do shorten the sequence pay for it elsewhere, through restructured generation, separate decoders, or compression applied post hoc to a frozen model. We show that neither is necessary: a single normalization-projection module between the embedding layer and an otherwise unchanged transformer trunk suffices to pretrain a decoder-only LLM that operates natively on a compressed sequence, including the tokens it generates. A training construction that covers every autoregressive decoding state exactly once eliminat
    
[^12]: VMFSTREAM：一种在两个时间尺度上自适应新闻流的在线故事发现记忆

    VMFSTREAM: An Online Memory for Story Discovery That Adapts to the News Stream at Two Time Scales

    [https://arxiv.org/abs/2612.02360](https://arxiv.org/abs/2612.02360)

    提出VMFSTREAM双时间尺度在线故事发现系统，通过离线适配句子编码器与von Mises-Fisher节点的无梯度流式更新，在数据流上零训练的情况下，以仅1.3 MB的状态和单CPU线程即可超越GPU上的现有方法。

    

    在线故事发现是指在新闻文章到达时将它们分组为故事。我们提出了vmfstream，这是一种在两个时间尺度上运行的在线记忆：一是在与测试数据不相交年份的事件上对其句子编码器进行一次性离线适配，二是对von Mises-Fisher节点进行无梯度更新，这些节点随每篇到达的文章积累并遗忘充分统计量。只需在开发流上选定一个配置，并对每个测试集运行一次，它在News14、WCEP18和WCEP19上分别达到B-cubed F1 0.899、0.861和0.877，在所有指标和测试集上均超过SCStory和HRSTORY，尽管它使用了SCStory未使用的事件标签。它在数据流上不进行任何训练：在单个CPU线程上，其运行速度是在GPU上运行的SCStory的三倍，状态大小仅为1.3 MB，而后者为260至480 MB。为消除对标注开发数据的需求，它也可以每日根据聚类轮廓系数来选择粒度，以超过百倍的成本达到相同水平。

    arXiv:2612.02360v1 Announce Type: cross  Abstract: Online story discovery groups news articles into stories as they arrive. We present vmfstream, an online memory operating at two time scales: a one-time offline adaptation of its sentence encoder on the events of a disjoint year, and gradient-free updates of von Mises-Fisher nodes that accumulate and forget sufficient statistics with every incoming article. With one configuration chosen on a development stream and one run per test set, it reaches B-cubed F1 0.899, 0.861 and 0.877 on News14, WCEP18 and WCEP19, above SCStory and HRSTORY on every metric and test set, though with event labels SCStory does not use. It trains nothing on the stream: on one CPU thread it runs three times faster than SCStory on a GPU, with 1.3 MB of state against 260 to 480 MB. To remove the need for labelled development data, it can instead choose its granularity daily from the silhouette of its clusters, reaching the same level at over a hundred times the cos
    
[^13]: 图像鲁棒性并不意味着视频鲁棒性：单帧评估的局限性

    Image Robustness Does Not Imply Video Robustness: The Limits of Single-Frame Evaluation

    [https://arxiv.org/abs/2612.02350](https://arxiv.org/abs/2612.02350)

    研究发现，单帧图像损坏的鲁棒性排名只有在损坏效果在整个视频片段中共享时才能几乎完美地迁移到视频场景，否则单帧评估无法可靠预测视频鲁棒性。

    

    诸如ImageNet-C之类的单图像损坏基准是为视频系统选择鲁棒骨干网络的一种廉价方式，但只有当图像损坏和视频损坏对模型的排名相同时，这种捷径才有效。我们测试了模型对单图像损坏的鲁棒性在多大程度上能够实际预测其对视频损坏的鲁棒性。我们在相同条件下评估模型在图像损坏和视频损坏上的表现，并使用秩相关阈值作为可靠预测的标准，检查单图像鲁棒性排名是否能够预测视频鲁棒性排名。我们的核心发现是，图像鲁棒性仅在特定的损坏条件下才能迁移到视频。具体而言，我们观察到单图像排名向视频迁移的程度取决于单帧是否能够呈现出该损坏。当一个损坏实现在整个视频片段中共享时，单图像排名在七个设置中几乎完美地保持不变。相比之下，w……

    arXiv:2612.02350v1 Announce Type: cross  Abstract: Single-image corruption benchmarks such as ImageNet-C are a cheap way to choose a robust backbone for a video system, but this shortcut works only if image and video corruptions rank the models the same way. We test how well a model's robustness to single-image corruptions actually predicts its robustness to video corruptions. We evaluate models on image and video corruptions under identical conditions and check whether the single-image robustness ranking predicts the video robustness ranking, using a rank-correlation threshold for reliable prediction. Our central finding is that image robustness transfers to video only under certain corruption conditions. Specifically, we observed that the single-image ranking transfers to video to the extent that a single frame shows the corruption. When a corruption realization is shared across a video clip, the single-image ranking is preserved almost perfectly across seven settings. By contrast, w
    
[^14]: 用于手性感知等变分子扩散的学习手性坐标系

    Learned Handed Frames for Chirality-Aware Equivariant Molecular Diffusion

    [https://arxiv.org/abs/2612.02346](https://arxiv.org/abs/2612.02346)

    该论文提出学习手性坐标系（LHF），利用三个有序辅助节点构建右手正交坐标系来条件化等变去噪器，使反射等变分子扩散模型无需修改骨干网络和扩散目标即可感知手性、保持立体构型一致并控制对映异构体比例。

    

    等变扩散模型因尊重分子几何的旋转对称性而被广泛用于生成三维分子结构。然而，手性分子的两个特性仍然难以处理：一是立体中心的相对构型，稀疏消息传递难以在整个结构中保持其一致性；二是对映异构体比例，因为基于反射不变输入的反射等变生成会迫使其产生外消旋体。我们引入了学习手性坐标系，通过由三个连接到每个原子的有序辅助节点所表示的学习得到的右手正交坐标系来条件化等变去噪器。该坐标系使反射等变骨干网络能够响应手性，并在原子之间添加了两跳路径，同时骨干网络、其边规则和扩散目标均保持不变。一个线性时间编码器与去噪器联合从干净构象中学习该坐标系。

    arXiv:2612.02346v1 Announce Type: new  Abstract: Equivariant diffusion models are widely used to generate three-dimensional molecular structures because they respect the rotational symmetry of molecular geometry. Two properties of chiral molecules remain difficult for them: the relative configuration of stereocenters, which sparse message passing struggles to keep consistent across a structure, and the enantiomeric ratio, which reflection-equivariant generation with reflection-invariant inputs forces to be racemic. We introduce learned handed frames (LHF), which condition an equivariant denoiser on a learned right-handed orthonormal frame represented by three ordered auxiliary nodes connected to every atom. The frame lets reflection-equivariant backbones respond to handedness and adds two-hop paths between atoms, while the backbone, its edge rule, and its diffusion objective stay unchanged. A linear-time encoder learns the frame from clean conformations jointly with the denoiser. Gener
    
[^15]: 测地张量扩散：用于机器学习中局部黎曼度量的估计

    Geodesic Tensor Diffusion for Estimation of the Local Riemannian Metric in Machine Learning

    [https://arxiv.org/abs/2612.02345](https://arxiv.org/abs/2612.02345)

    本文提出测地张量扩散（GTD）算法，通过在 k 近邻图上沿测地最短路径模拟随机游走并结合密度归一化校正，以简单且可扩展的方式估计数据集每一点处的局部黎曼度量张量，从而在弯曲流形数据上提供更可靠的距离度量。

    

    距离是最近邻搜索、聚类、核方法以及基于图的学习的基础原材料，然而当数据位于弯曲、折叠或非均匀采样的流形上时，两个数据点之间的欧几里得距离可能会产生严重的误导。能够在每个样本处局部地告诉我们如何测量长度和角度的对象，正是黎曼度量张量。我们提出了测地张量扩散（GTD），这是一种简单且可扩展的算法，用于估计数据集每个点处的该张量。GTD 设想一个随机游走者从每个样本出发走一小步，并记录该步的二阶矩。三个设计选择使这一想法能够在真实数据上生效：步长沿着 k 近邻图的最短路径（测地线）进行测量，从而跟随数据本身而不是横切流形的折叠处；步的概率经过 α=1 的密度归一化校正，使得密集采样区域不会使估计产生偏差。

    arXiv:2612.02345v1 Announce Type: cross  Abstract: Distances are the raw material of nearest-neighbour search, clustering, kernel methods and graph-based learning, yet the Euclidean distance between two data points can be badly misleading when the data lie on a curved, folded or non-uniformly sampled manifold. The object that tells us how to measure lengths and angles \emph{locally}, at each sample, is the Riemannian metric tensor. We present Geodesic Tensor Diffusion (GTD), a simple and scalable algorithm that estimates this tensor at every point of a dataset. GTD imagines a random walker that takes one short step from each sample and records the second moment of the step. Three design choices make this idea work on real data: steps are measured along shortest paths of a $k$-nearest-neighbour graph, so that they follow the data instead of cutting across folds; step probabilities are corrected by an $\alpha=1$ density normalization, so that densely sampled regions do not bias the estim
    
[^16]: 交叉熵差距：符号下降与梯度下降的缩放定律

    The Cross-Entropy Gap: Scaling Laws for Sign Descent and Gradient Descent

    [https://arxiv.org/abs/2612.02334](https://arxiv.org/abs/2612.02334)

    该论文通过在词频服从Zipf分布的线性二元语法模型上引入两阶段约化方法，推导出梯度下降与符号下降在交叉熵损失下的精确缩放定律，从而解释了Adam等类符号优化器在重尾数据上的关键优势。

    

    Adam 是目前深度学习中使用最广泛的优化器之一，但我们对它为何表现良好的理解仍不完整。我们研究了一个简单的设定，但它足够丰富，足以解释在重尾数据存在的情况下，类似符号的算法（如 Adam）所具有的关键优势。我们在一个词频服从 Zipf 分布（即第 k 个词的频率 π_k ∝ 1/k）的线性二元语法模型上，使用交叉熵损失来研究梯度下降和符号下降（作为 Adam 的简化形式）。尽管交叉熵损失在实践中被广泛使用，但它在理论上仍然难以分析，且精确的渐近结果在限制性较强的设定之外非常罕见。为解决这一问题，我们引入了一个具有独立价值的两阶段约化方法：尽管步长发散，梯度下降仍然可以用梯度流来近似，而该梯度流又可以用一个指数流来近似，指数流将各坐标解耦，从而允许得到闭式形式的轨迹……

    arXiv:2612.02334v1 Announce Type: new  Abstract: Adam is currently one of the most used optimizers in deep learning, yet our understanding of why it performs well is incomplete. We investigate a simple setting, but one that is rich enough to explain the key advantage of sign-like algorithms such as Adam in the presence of heavy-tailed data. We study gradient descent and sign descent, as a simplified form of Adam, on a linear bigram model with Zipfian token frequencies, $\pi_k \propto 1/k$ for the $k$-th token, using the cross-entropy loss. Although widely used in practice, the cross-entropy loss remains hard to analyze in theory and exact asymptotic results are rare outside restrictive settings. To address this, we introduce a two-stage reduction of independent interest: gradient descent can be approximated by gradient flow despite a diverging step-size, and this flow can be approximated by an exponential flow which decouples the coordinates and allows closed-form trajectories. For sig
    
[^17]: 弹性编码：标签噪声下鲁棒的最大编码率缩减

    Elastic Coding: Robust Maximal Coding Rate Reduction under Label Noise

    [https://arxiv.org/abs/2612.02328](https://arxiv.org/abs/2612.02328)

    该论文首次系统研究了最大编码率缩减（MCR²）对标签噪声的鲁棒性，揭示了逐样本归一化是鲁棒性的关键机制，并提出了弹性编码方法以在标签噪声下实现鲁棒的最大编码率缩减。

    

    最近提出的最大编码率缩减（MCR²）原理旨在从高维数据中学习具有判别性的低维结构。因其在多种应用中的价值以及有效且数学上可解释的深度神经网络的原则性设计，该原理受到了越来越多的关注。它对标签噪声表现出显著的实证鲁棒性，然而这种鲁棒性的内在机制和极限仍然知之甚少。在这项工作中，我们首次对MCR²对标签损坏的鲁棒性进行了系统性研究。首先，我们证明了MCR²中的逐样本归一化通过限制单个样本对整体表示结构的影响，在鲁棒性中起着至关重要的作用。因此，影响一小部分标签的损坏对这种结构的影响有限，使得MCR²基于结构的压缩机制能够保持有效。随后我们……

    arXiv:2612.02328v1 Announce Type: cross  Abstract: The recently introduced principle of Maximal Coding Rate Reduction (MCR$^2$) aims to learn discriminative, low-dimensional structures from high-dimensional data. It has attracted growing attention for its role in diverse applications and the principled design of effective and mathematically interpretable deep neural networks. It exhibits striking empirical robustness to label noise. However, the underlying mechanisms and limits of this robustness remain poorly understood. In this work, we present the first systematic investigation of MCR$^2$ robustness to label corruption. First, we show that sample-wise normalisation in MCR$^2$ plays a crucial role in robustness by limiting the influence of individual samples on the overall representation structure. Consequently, corruption affecting a small fraction of labels has a limited impact on this structure, allowing MCR$^2$'s structure-based compression mechanism to remain effective. We then 
    
[^18]: 一种后训练的PAC理论：可行性、复合与内化

    A PAC Theory of Post-Training: Feasibility, Compounding, and Internalization

    [https://arxiv.org/abs/2612.02327](https://arxiv.org/abs/2612.02327)

    该论文首次为大模型后训练建立了PAC学习理论，将后训练建模为仅能观测n个采样完成组均值奖励的rollout学习器，证明了Hoeffding精度限制（Theta(1/sqrt(n))）意味着比1/n更稀有的正确模式可在从未被采样时就已消失，并刻画了推理时计算预算对可学习性的乘性放大作用。

    

    大型语言模型在预训练之后，通过对可验证奖励进行强化学习以及对其自身推理轨迹进行迭代蒸馏而得到改进。这种后训练究竟是创造了新能力，还是仅仅强化了基座模型中已有的内容，这一争论几乎完全依赖实证研究。在此，我们给出了缺失的学习理论解释——一个PAC理论。我们将后训练建模为一个“rollout学习器”，其访问任务的唯一途径是n个采样完成的组所对应的经验平均奖励，并探究在何种条件下目标在此访问模型中是可能近似可学习的。组均值带有Theta(1/sqrt(n))的Hoeffding精度，这一事实组织了整个现象图景：一个可见性定理界定了任何rollout学习器所能区分的范围，使得比1/n更稀少的正确模式可以在从未被采样的情况下被抹除；一个可行性前沿，在该前沿处预算为c的推理时计算能够乘性地提升可学习性……（摘要原文在此处截断）

    arXiv:2612.02327v1 Announce Type: cross  Abstract: Large language models are improved after pretraining by reinforcement learning against verifiable rewards and by iterated distillation of their own reasoning traces. Whether this post-training creates capability or only sharpens what the base model already contains is debated almost entirely through empirics. Here we give the missing learning-theoretic account as a PAC theory. We model post-training as a rollout learner, whose only access to the task is the empirical mean reward of groups of n sampled completions, and ask when a target is probably approximately learnable in this access model. Group means carry Hoeffding precision Theta(1/sqrt(n)), and this single fact organizes the phenomenology: a visibility theorem bounding what any rollout learner can distinguish, so that correct modes rarer than 1/n can be erased without ever being sampled; a feasibility frontier at which inference-time computation of budget c multiplies the learna
    
[^19]: 方程扰动下的物理鲁棒性

    Physical Robustness under Equation Corruption

    [https://arxiv.org/abs/2612.02324](https://arxiv.org/abs/2612.02324)

    该论文提出针对PDE代理模型应重新定义鲁棒性评估——以预测追踪正确输出变化（方向与幅度）的能力为标准，将变化目标误差分解为标称误差与敏感度失配，并证明高标称精度并不保证响应保真度。

    

    机器学习中的鲁棒性通常指不变性，其评估方式是在扰动输入的同时保持正确标签不变。这种评估设置对偏微分方程（PDE）代理模型并不适用：改变系数或边界条件会使物理解本身发生移动，而改变网格或传感器则会改变解的测量方式。物理鲁棒性应当改为通过预测在方向和幅度上追踪正确输出变化的程度来评估。标称精度并不能保证响应保真度：在Burgers方程粘度发生变化的实验中，一个留存场误差低于2%的FNO模型，其响应预测偏差仍达到真实响应幅度的一半。为了使物理鲁棒性可测量、可训练，我们将“目标变化误差”分解为标称误差与敏感度失配两部分，引入了在留存严重度水平上对响应进行分级的诊断方法，并在六种规范变化场景上评估了三种训练干预手段。

    arXiv:2612.02324v1 Announce Type: new  Abstract: Robustness in machine learning usually means invariance, which is evaluated by perturbing an input while the correct label stays fixed. This evaluation setup fails for PDE surrogates: changing a coefficient or a boundary condition moves the physical solution, and changing the mesh or the sensor changes how the solution is measured. Physical robustness should instead be evaluated by how well the prediction tracks changes in the correct output, in both direction and magnitude. Nominal accuracy does not guarantee response fidelity: under a Burgers viscosity shift, an FNO with held-out field error below 2% still mispredicted the response by half the true response magnitude. To make physical robustness measurable and trainable, we decompose changed-target error into nominal error and sensitivity mismatch, introduce diagnostics that grade the response at held-out severities, and evaluate three training interventions on six specification-shift 
    
[^20]: 基于共享数值基与自适应残差的Gated DeltaNet状态压缩

    Compressing Gated DeltaNet States with a Shared Value Basis and an Adaptive Residual

    [https://arxiv.org/abs/2612.02307](https://arxiv.org/abs/2612.02307)

    本文提出用跨层共享的数值基配合生成时自适应的低秩残差来压缩Gated DeltaNet的循环状态，节省11.4%的存储，并通过INT8量化实现9.17倍压缩，同时长上下文性能几乎无损。

    

    Gated DeltaNet会为每个活跃请求维护一个循环状态矩阵。在模型权重固定的情况下，我们校准一个跨层、跨请求共享的数值基，并将其与一个在生成过程中自适应更新的低秩残差相结合。每次写入最多引入一个新的方向。模型先从更新后的因子中读取，再通过谱截断或单平面旋转来缩减残差。在Qwen3.5-2B上，在批大小为8时，共享方案相比批大小为1时FP32存储对齐的全自适应分解，节省了11.4%的持久循环存储。全自适应对照组在RULER上得分略高，在LongBench上表现相近。将系数打包为INT8可实现相对批大小为8时稠密FP32状态（含基与缩放因子）9.17倍的压缩。在4K提示词预算下，Spectral与Plane在RULER上分别仅比稠密基线低0.09分和0.26分，且两者在L……（原文此处截断）

    arXiv:2612.02307v1 Announce Type: cross  Abstract: Gated DeltaNet maintains a recurrent state matrix for every active request. With the model weights fixed, we calibrate a value basis shared across layers and requests and pair it with a low-rank residual that adapts during generation. Each write introduces at most one new direction. The model reads from the updated factors before reducing the residual by spectral truncation (Spectral) or a single plane rotation (Plane). On Qwen3.5-2B, sharing uses 11.4% less persistent recurrent storage at batch eight than a fully adaptive factorization matched for FP32 storage at batch one. The fully adaptive control scores slightly higher on RULER and similarly on LongBench. Packing the coefficients in INT8 gives $9.17\times$ compression relative to dense FP32 states at batch eight, including bases and scales. With 4K prompt budgets, Spectral and Plane score 0.09 and 0.26 points below dense on RULER, respectively, and both are within 0.11 points on L
    
[^21]: 两层卷积神经网络中梯度流的对齐与收敛性分析

    Alignment and Convergence Analyses of Gradient Flow in Two-Layer Convolutional Neural Networks

    [https://arxiv.org/abs/2612.02304](https://arxiv.org/abs/2612.02304)

    该论文通过对带求和池化的两层ReLU卷积网络梯度流动力学的分析，证明了训练早期激活信号块的滤波器会依据第二层权重符号与信号轴对齐至指定余弦值，为理解神经网络学会提取信号、忽略噪声提供了理论依据。

    

    理解为什么基于梯度的神经网络训练能够学会提取信号并忽略噪声，仍然是深度学习理论中的一个核心开放性问题。我们朝着这一目标迈出了一步，分析了带有求和池化的两层ReLU卷积网络在指数损失或逻辑损失下进行二分类训练时的梯度流动力学，训练从较小的、平衡的初始化开始。每个输入由一个信号块和若干噪声块组成；两个类别的信号块位于两个分离良好、近似对跖的锥体中，使得带标签符号的信号块共享一个公共轴 $u_*$，而噪声块与信号子空间正交。我们的主要结果表明，在训练的早期阶段，每个在初始化时激活其所属类别信号块的滤波器，都会根据其第二层权重的符号，与 $u_*$ 或 $-u_*$ 对齐，达到指定的余弦值 $c^*$，并且……（摘要原文在此处截断）

    arXiv:2612.02304v1 Announce Type: cross  Abstract: Understanding why gradient-based training of neural networks learns to extract signal and ignore noise remains a central open problem in deep learning theory. We take a step toward this goal by analyzing the gradient-flow dynamics of two-layer ReLU convolutional networks with sum-pooling, trained on the exponential or logistic loss for binary classification from a small, balanced initialization. Each input consists of one signal patch and some noise patches; the signal patches of the two classes lie in two well-separated, nearly antipodal cones, so that the label-signed signal patches share a common axis $u_*$, and the noise patches are orthogonal to the signal subspace. Our main result indicates that during the early phase of the training, every filter that activates a signal patch of its own class at initialization aligns with either $u_*$ or $-u_*$, depending on the sign of its second-layer weight, to a prescribed cosine $c^*$ and w
    
[^22]: 追踪噪声下速度重估计会放大运动预测误差

    Velocity Re-estimation Amplifies Motion Forecasting Errors under Tracking Noise

    [https://arxiv.org/abs/2612.02303](https://arxiv.org/abs/2612.02303)

    该研究揭示了在跟踪噪声下，速度重估计及其导出的加速度对运动预测的破坏远大于位置扰动（mAP相对下降28.1%对4.0%），并且证明通过在干净与受污染轨迹的等比例混合数据上训练，无需修改架构即可显著提升鲁棒性。

    

    运动预测基准测试通常使用离线精化的智能体历史轨迹，而实际部署的系统则依赖在线跟踪。我们在Waymo开放运动数据集（Waymo Open Motion Dataset）上使用Motion Transformer（MTR），研究速度重估计如何在运动预测中放大跟踪误差。我们构建了一个结构化的、时间相关的合成噪声损坏模型，将其引起的速度误差大小与已发表的检测器速度误差进行了比较，并推导出误差向速度、加速度以及恒速外推传播的闭式表达式。在该模型下，对干净数据训练的MTR进行成对输入干预的实验表明：使用重估计速度及其导出的加速度（位置保持干净）时，相对mAP下降28.1%；而在λ = 0.5时，使用扰动位置但速度保持干净时，相对mAP仅下降4.0%。在干净与受污染历史轨迹的等比例混合数据上训练，可以在不改变网络架构的情况下提升鲁棒性。（摘要原文在此处截断）

    arXiv:2612.02303v1 Announce Type: cross  Abstract: Motion forecasting benchmarks often use offline-refined agent histories, whereas deployed systems rely on online tracking. Using Motion Transformer (MTR) on the Waymo Open Motion Dataset, we investigate how velocity re-estimation amplifies tracking errors in motion forecasting. We construct a structured, temporally correlated synthetic corruption model, compare its induced velocity-error magnitudes with published detector velocity errors, and derive closed-form expressions for error propagation into velocity, acceleration, and constant-velocity extrapolation. Under this model, paired input interventions on clean-trained MTR yield relative mAP reductions of 28.1% for re-estimated velocities and derived accelerations with clean positions, versus 4.0% for perturbed positions with clean velocities at {\lambda} = 0.5. Training on an equal mixture of clean and corrupted histories improves robustness without architectural changes. It increase
    
[^23]: GigaEvo-Robotics：从失败执行轨迹到可复用技能——面向仿真与真实机器人的长时程任务

    GigaEvo-Robotics: From Failed Rollouts to Reusable Skills for Long-Horizon Tasks in Simulation and on Real Robots

    [https://arxiv.org/abs/2612.02290](https://arxiv.org/abs/2612.02290)

    GigaEvo-Robotics 是一个智能体进化框架，通过结合编程智能体、执行轨迹驱动的程序优化与质量多样性搜索，自动开发、优化并复用机器人闭环控制器，并将经验沉淀为持久技能库，从而在仿真和真实机器人上完成长时程任务。

    

    为长时程操作任务开发可靠的机器人控制器需要迭代调试、针对特定任务的适配以及对先前已获得能力的复用。我们提出 GigaEvo-Robotics，这是一个用于机器人控制器自动化开发、优化与复用的智能体进化框架。该框架结合了编程智能体、基于执行轨迹的程序优化以及质量多样性搜索，以进化出可在 RGB 或 RGB-D 观测和本体感知上运行的可执行闭环控制器。通过在相同任务配置下对每个子代及其父代进行评估，可以获得成对的执行轨迹，从而揭示性能的改进与退化，并指导进化选择。搜索过程中积累的经验被提炼为一个持久的库，其中包含可执行技能、文本洞察和完整规划器，使后续搜索能够在先前开发的解决方案基础上继续构建。我们对 GigaEvo-Robotics 进行了广泛的评估……

    arXiv:2612.02290v1 Announce Type: cross  Abstract: Developing reliable robot controllers for long-horizon manipulation requires iterative debugging, task-specific adaptation, and the reuse of previously acquired capabilities. We introduce GigaEvo-Robotics, an agentic evolutionary framework for the automated development, refinement, and reuse of robot controllers. The framework combines coding agents, rollout-driven program refinement, and quality-diversity search to evolve executable closed-loop controllers operating on RGB or RGB-D observations and proprioception. Evaluating each offspring and its parent on identical task configurations yields paired rollouts that reveal improvements and regressions and guide evolutionary selection. Experience accumulated during search is distilled into a persistent library of executable skills, textual insights, and complete planners, allowing subsequent searches to build upon previously developed solutions. We conduct an extensive evaluation of Giga
    
[^24]: TC-GNN-Flow：用于交通预测的带校准区间的关系耦合流模型

    TC-GNN-Flow: Relational Coupling Flows with Calibrated Intervals for Traffic Forecasting

    [https://arxiv.org/abs/2612.02281](https://arxiv.org/abs/2612.02281)

    该论文提出TC-GNN-Flow框架，将基于数据驱动图的时序卷积编码器与无求解器的耦合流时间模块相结合，并利用Flow-CQR共形化分位数回归校准提供可靠的预测区间，实现了高效且可校准的传感器网络交通预测。

    

    基于传感器网络的交通预测需要能够表示时间演化与多变量依赖关系，同时保持推理成本可控的模型。基于神经常微分方程（Neural ODE）的预测模型提供了连续时间的公式化表示，但其对迭代数值求解器的依赖使得在高维传感器网络中的推理代价高昂。此外，许多图预测模型依赖于预定义的道路网络拓扑结构，这可能无法捕捉时变的、数据驱动的依赖关系。我们提出了TC-GNN-Flow，一个面向传感器网络交通预测的关系流框架。该模型将时序卷积编码器（通过数据推导的图结构聚合学习到的表示通道）与无求解器的耦合流时间模块相结合。在区间估计方面，该模型采用Flow-CQR方法，即在验证集上对由流模型导出的潜在采样分位数进行共形化分位数回归校准。在四个PeMS交通基准数据集上的实验表明……

    arXiv:2612.02281v1 Announce Type: new  Abstract: Traffic forecasting over sensor networks requires models that represent temporal evolution and multivariate dependence while keeping inference cost manageable. Neural ODE-based forecasters provide a continuous-time formulation, but their reliance on iterative numerical solvers can make inference expensive in high-dimensional sensor networks. Many graph forecasters also depend on predefined road-network topology, which may not capture time-varying, data-driven dependencies. We propose TC-GNN-Flow, a relational-flow framework for traffic forecasting over sensor networks. The model combines a temporal-convolution encoder that aggregates learned representation channels through data-derived graphs with a solver-free Coupling Flow temporal module. For interval estimation, the model uses Flow-CQR, a conformalized quantile-regression calibration of flow-derived latent-sampling quantiles on a validation split. Experiments on four PeMS traffic ben
    
[^25]: BlockDTW：面向神经学习系统的高效、并行且可微分的时间序列对齐方法

    BlockDTW: Efficient, Parallel and Differentiable Time-Series Alignment for Neural Learning Systems

    [https://arxiv.org/abs/2612.02276](https://arxiv.org/abs/2612.02276)

    BlockDTW 提出了一种分块式、可微分的时间序列对齐损失，通过将规整路径约束在块连接处，把 DTW 的复杂度从 O(N²) 降至 O(bN) 并支持并行计算，使其能够高效地作为神经网络中的损失函数使用。

    

    动态时间规整（DTW）是在时间扭曲条件下度量时间序列相似性的基石技术，但其二次方的时间和空间复杂度限制了其可扩展性、实时部署能力，以及作为损失函数在神经网络中的使用。现有的近似方法往往需要在精度、可微性或计算效率之间进行权衡。我们提出了 BlockDTW，这是一种分块式的、可微分的时间对齐损失，它将时间序列划分为不重叠的片段，独立计算各片段的局部对齐，并将它们聚合为一个与基于梯度的优化兼容的全局目标。通过将允许的规整路径约束在块的连接处（即“岛屿”），BlockDTW 将复杂度从 O(N²) 降低到 O(bN)，并且其并行实现可以并发地处理各个块。我们在三项任务上对 BlockDTW 进行了评估：（i）合成频率变化（摘要在此处被截断）……

    arXiv:2612.02276v1 Announce Type: new  Abstract: Dynamic Time Warping (DTW) is a cornerstone technique for measuring similarity between time-series under temporal distortions, but its quadratic time and space complexity limits scalability, real-time deployment, and its use as a loss function in neural networks. Existing approximations often trade off accuracy, differentiability, or computational efficiency. We introduce BlockDTW, a block-wise, differentiable temporal-alignment loss that partitions time-series into non-overlapping segments, computes local alignments independently, and aggregates them into a global objective compatible with gradient-based optimization. By constraining the admissible warping paths to block junctions (\emph{islands}), BlockDTW reduces complexity from $\mathcal{O}(N^2)$ to $\mathcal{O}(bN)$, and its parallel implementation processes blocks concurrently. We evaluate BlockDTW on three tasks: (i) similarity measurement and alignment of synthetic frequency-vary
    
[^26]: 复制与扰动：针对大语言模型上下文表格合成的基于字符串的似然比成员推断攻击

    Copied and Perturbed: A String-Based Likelihood-Ratio Membership Inference Attack on LLM In-Context Table Synthesis

    [https://arxiv.org/abs/2612.02259](https://arxiv.org/abs/2612.02259)

    该论文提出了String-LRA攻击方法，通过检测LLM生成表格数据时对目标记录字符串的复制及微小数值扰动行为，实现了比传统特征空间攻击更有效的隐私成员推断。

    

    大语言模型（LLM）近来已被证明是通过上下文学习为小型训练数据集生成表格合成数据的优秀工具。然而，针对表格合成数据的隐私审计主要依赖于搜索特征空间中过于密集区域的成员推断攻击（MIA）。而LLM是以文本形式生成表格的：它们会记住上下文中的类别值和数字模式，并经常以微小的数值扰动再现这些内容，这是特征空间攻击可能遗漏的信号。我们提出了字符串似然比攻击（String-LRA），这是一种针对LLM生成表格数据中字符串记忆和扰动行为的无盒（no-box）成员推断攻击。String-LRA使用在参考样本上拟合的字符和数字Witten-Bell字符Trie树来估计似然比，以判断合成行的值是否是从目标记录中复制而来的——无论是精确复制还是在其数值的邻域内。

    arXiv:2612.02259v1 Announce Type: cross  Abstract: Large Language Models (LLMs) have recently been shown to be excellent generators of tabular synthetic data for small training datasets through in-context learning. Privacy audits of tabular synthetic data, however, largely rely on Membership Inference Attacks (MIAs) that search for overly dense regions of the feature space. LLMs instead generate a table as text: they memorize the categorical values and digit patterns of their context and often reproduce them with small numeric perturbations, a signal that feature-space attacks can miss. We propose the String Likelihood Ratio Attack (String-LRA), a no-box MIA that targets string memorization and perturbation in LLM-generated tabular data. String-LRA uses character and digit Witten-Bell Character Tries fit on a reference sample to estimate a likelihood ratio that weighs whether the values of a synthetic row were reproduced from a target record, exactly or within a neighborhood of its num
    
[^27]: 具有隐藏对应关系的监督学习

    Supervised Learning with Hidden Correspondences

    [https://arxiv.org/abs/2612.02241](https://arxiv.org/abs/2612.02241)

    该论文提出了一个具有隐藏对应关系的监督学习通用模型，其中输入与标签的真实配对是给定二分图中的未知完美匹配，并证明学习的可行性由一个自然的谱量——拉普拉斯能量——所决定。

    

    标准监督学习将每个输入与一个标签配对。然而在许多应用中，由于隐私限制或数据库合并时未对齐，这些对应关系常常丢失或被隐去，而辅助信息仍然限制了可能的对应关系。我们引入了一个具有隐藏对应关系的学习的通用模型：学习器观察到来自n个独立配对的n个输入和n个标签，以及一个二分图G，其中真实的配对是G的一个未知完美匹配。该模型在标准监督学习（G是完美匹配）与对应关系完全丢失（G是完全二分图）之间进行插值，并将从标签比例学习（G的不相交完全块）推广到任意候选图。然而，由于G可以是任意的，该模型比先前研究的特殊情形更具一般性。我们证明学习由一个单一且自然的谱量所决定：拉普拉斯能量。

    arXiv:2612.02241v1 Announce Type: new  Abstract: Standard supervised learning pairs every input with a label. In many applications, however, these links are often lost or withheld due to privacy constraints or unaligned database merges, while side information still restricts the possible links. We introduce a general model of learning with hidden correspondences: the learner observes n inputs and n labels from n independent pairs, along with a bipartite graph G where the true pairing is an unknown perfect matching of G. This model interpolates between standard supervised learning (G is a perfect matching) and a complete loss of correspondence (G is the complete bipartite graph), and generalizes learning from label proportions (disjoint complete blocks of G) to arbitrary candidate graphs. Since G can be arbitrary, however, it is substantially more general than previously studied special cases. We show that learning is governed by a single, natural spectral quantity: the Laplacian energy
    
[^28]: 基于训练的潜在状态动力学的鲁棒LLM用户模拟

    Robust LLM-based User Simulation With Trained Latent-State Dynamics

    [https://arxiv.org/abs/2612.02238](https://arxiv.org/abs/2612.02238)

    该论文提出RUSTLeD概率框架及SNIS-EM算法，将在潜在状态标签上微调形式化为后验正则化的边际似然最大化，解决了LLM用户模拟器中潜在状态建模的不可解与不可辨识难题，从而提升模拟器面对新智能体时的策略外鲁棒性。

    

    用于训练和评估基于LLM的对话智能体的用户模拟器必须在策略外表现良好（即面对新颖智能体时）。近期研究认为，显式建模用户潜在状态可以提高模拟器的保真度和策略外鲁棒性，但在基于LLM的用户模拟中将该状态作为潜在变量来处理，面临着诸如计算不可解性以及在观测数据下不可辨识性等挑战。因此，潜在状态模拟通常只能采用启发式方法来处理。我们开发了RUSTLeD，这是一个用于潜在状态学习的有原则的概率框架，它将在潜在状态标签上进行微调形式化为对观测对话数据边际似然的后验正则化最大化，并在教师蒸馏与自编码之间实现平滑插值。我们的自归一化重要性采样EM算法（SNIS-EM）解决了当前启发式方法所面临的问题。除了提供……

    arXiv:2612.02238v1 Announce Type: cross  Abstract: User simulators for training and evaluating LLM-based conversational agents must perform well off-policy (i.e., when facing novel agents). Recent work has argued that explicitly modeling user latent state can improve simulator fidelity and off-policy robustness, but treating that state as a latent variable in LLM-based user simulation faces challenges such as intractability and unidentifiability given observational data. Consequently, latent-state simulation has generally been approached heuristically. We develop RUSTLeD, a principled probabilistic framework for latent-state learning that formalizes fine-tuning on latent-state labels as posterior-regularized maximization of the marginal likelihood of observed conversational data, smoothly interpolating between teacher distillation and autoencoding. Our self-normalized importance sampling EM algorithm (SNIS-EM) addresses the problems facing current heuristic approaches. Beyond offering 
    
[^29]: Lattice：从表格基础模型到通用预测系统

    Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems

    [https://arxiv.org/abs/2612.02229](https://arxiv.org/abs/2612.02229)

    Lattice 是一个通过大规模合成预训练获得可迁移预测能力的表格基础模型家族，无需微调即可通过上下文学习适应新任务，在多个基准测试中超越了任务特定的表格方法，并与同等规模的表格基础模型相当，同时实现了预测精度与推理效率之间的良好权衡。

    

    大规模预训练使基础模型获得了可迁移的生成能力。作为对内容生成的补充，预测旨在从观测数据中推断未知结果，是智能系统的一项基础能力。我们提出了 Lattice，一个设计为通用预测系统之预测核心的表格基础模型家族。通过大规模合成预训练，Lattice 获得了可迁移的预测能力，并能通过上下文学习适应新任务，无需微调。我们开发了参数量分别约为1000万和3800万的分类与回归模型。在 TabArena、TALENT、BeyondArena 和 TabBench-Bio 基准上的评估表明，Lattice 优于强大的任务特定表格方法，并与同等规模的表格基础模型相比具有竞争力，在预测精度和推理效率之间实现了良好的权衡。我们的原生多输出（摘要在此处被截断）

    arXiv:2612.02229v1 Announce Type: new  Abstract: Large-scale pretraining has enabled foundation models to acquire transferable generative capabilities. Complementing content generation, prediction aims to infer unknown outcomes from observed data and constitutes a fundamental capability of intelligent systems. We present Lattice, a family of tabular foundation models designed as the predictive core of general-purpose predictive systems. Through large-scale synthetic pretraining, Lattice acquires transferable predictive capabilities and adapts to new tasks via in-context learning without fine-tuning. We develop classification and regression models with approximately 10M and 38M parameters. Evaluations on TabArena, TALENT, BeyondArena, and TabBench-Bio show that Lattice outperforms strong task-specific tabular methods and is competitive with tabular foundation models of comparable size, with favorable trade-offs between predictive accuracy and inference efficiency. Our native multi-outpu
    
[^30]: 表格选择性注意力

    Tabular Selective Attention

    [https://arxiv.org/abs/2612.02222](https://arxiv.org/abs/2612.02222)

    该论文证明了表格基础模型中基于温度的注意力锐化存在无法回避的固有权衡，而基于检索的上下文筛选仅以行相似度代理真实注意力，并据此提出一种新的模型无关的选择性注意力方法来同时克服两类上下文筛选的缺陷。

    

    表格基础模型（TFMs）通过在标注训练行构成的上下文上进行注意力计算来预测每个测试行，因此预测的质量取决于注意力所聚合的那组行。虽然这些模型在小数据场景下表现出色，但当前最先进的模型采用上下文筛选来在更大数据集上实现泛化。现有的筛选方法要么通过温度参数锐化注意力，要么通过最近邻检索缩减上下文。我们证明了温度缩放面临一个固有的权衡：单一标量必须在抑制无信息尾部与保留整个信息集合上的注意力质量之间取得平衡。检索方法通过显式选择哪些样本进入上下文来避免这一权衡，但在此过程中，它以行相似度作为模型本应分配给每行注意力的代理。我们提出一种新的模型无关的方法，以解决这两类筛选方式的局限性……

    arXiv:2612.02222v1 Announce Type: cross  Abstract: Tabular foundation models (TFMs) predict each test row by attending over a context of labelled training rows, so a prediction is only as good as the set of rows attention averages over. While these models perform well in low-data regimes, current state-of-the-art models employ context curation to generalize over larger datasets. Existing curation methods either sharpen attention with a temperature or shrink the context with nearest-neighbour retrieval. We prove that temperature scaling faces an inherent trade-off: a single scalar must balance suppressing the uninformative tail against preserving the attention mass over the entire informative set. Retrieval avoids this trade-off by explicitly selecting which samples enter the context in the first place. Yet in doing so, it uses row similarity as a proxy for the attention that the model would assign to each row. We address the limitations of both curation types with a new model-agnostic 
    
[^31]: STORK：更多采样步数还是低精度计算内核？

    STORK: STeps Or Reduced-precision Kernels?

    [https://arxiv.org/abs/2612.02199](https://arxiv.org/abs/2612.02199)

    该论文证明扩散采样器的精确ELBO可跨步分离，并推导出定量规律表明重用全精度采样时间表会按因子 $1+CV^2(\sqrt{\tilde r})$ 放大误差界，从而为近似去噪器是否需要专属采样时间表、以及在固定计算预算下应选择更多低精度步数还是更少全精度步数提供了理论依据。

    

    实际部署的扩散模型很少与训练时的模型完全相同：量化、剪枝或蒸馏使其成为一个近似去噪器，但它仍然使用为全精度（FP）模型调优的采样时间表。我们探讨这样的去噪器是否需要自己的采样时间表，以及固定的计算预算是用于更多的低精度步数还是更少的全精度步数更为划算。我们证明扩散采样器的精确跨步证据下界（ELBO）在各步之间是可分离的，推导出去噪器扰动所引起的精确变化，并证明在步数的首阶近似下，重用全精度时间表会使该界中依赖时间表的部分乘以 $1+\mathrm{CV}^2(\sqrt{\tilde r})$，其中 CV 是变异系数，$\tilde r$ 是扰动误差与全精度误差沿噪声轴的斜率校正比值。同样的规律也适用于掩码扩散语言模型。这对界的影响是二阶的……（摘要截断）

    arXiv:2612.02199v1 Announce Type: new  Abstract: A deployed diffusion model is rarely the model that was trained: quantization, pruning or distillation make it an approximate denoiser, yet it still samples on the schedule tuned for the full-precision (FP) model. We ask whether such a denoiser needs its own schedule, and whether a fixed compute budget is better spent on more reduced-precision steps or on fewer FP steps. We show that the exact strided evidence lower bound (ELBO) of a diffusion sampler is separable across steps, derive the exact change a perturbation of the denoiser causes, and prove that, to leading order in the number of steps, reusing the FP schedule multiplies the schedule-dependent part of the bound by $1+\mathrm{CV}^2(\sqrt{\tilde r})$, where CV is the coefficient of variation and $\tilde r$ is the slope-corrected ratio of the perturbed to the FP error along the noise axis. The same law holds for masked diffusion language models. The effect on the bound is second or
    
[^32]: HyperTree：双曲空间中可扩展的无监督层次结构发现

    HyperTree: Scalable Unsupervised Hierarchy Discovery in Hyperbolic Space

    [https://arxiv.org/abs/2612.02190](https://arxiv.org/abs/2612.02190)

    HyperTree 提出了一个完全无监督的双曲空间层次结构发现框架，通过闭式双曲最近公共祖先定义、基于 Dasgupta 代价的有界且尺度不变的可微层次化目标，以及样本复杂度保证，首次实现了可扩展至 ImageNet-1k 等大规模数据集的无监督层次化表示学习。

    

    真实世界的图像数据集具有深层的层次结构，然而无监督的层次化表示学习仍然发展不足。双曲空间由于其指数级的体积增长，在几何上是以低失真嵌入树结构的理想选择，但现有的无监督双曲方法要么无法扩展到几千个数据点以上，要么严重依赖类别监督。我们通过 HyperTree 弥补了这一空白，这是一个可扩展、容量高效的框架，具有完全无监督的目标函数，建立在三项贡献之上：(i) 一个几何一致、闭式形式的双曲最近公共祖先定义，适用于任意曲率的双曲流形；(ii) 一个基于 Dasgupta 代价的几乎处处可微的层次化目标，该目标是有界的且对数据集规模不变；(iii) 一个样本复杂度保证，使框架能够扩展到 ImageNet-1k 和 iNaturalist-2018 等大规模数据集。在四个基准（数据集上，摘要内容在此处被截断）

    arXiv:2612.02190v1 Announce Type: new  Abstract: Real-world image datasets are deeply hierarchical, yet unsupervised hierarchical representation learning remains underdeveloped. Hyperbolic space is geometrically ideal for embedding trees with low distortion due to its exponential volume growth, but existing unsupervised hyperbolic methods either fail to scale beyond a few thousand points or depend heavily on class supervision. We bridge this gap with HyperTree, a scalable, capacity-efficient framework with a fully unsupervised objective, built on three contributions: (i) a geometrically consistent, closed-form definition of the hyperbolic Lowest Common Ancestor, valid across hyperbolic manifolds of arbitrary curvatures; (ii) an almost everywhere differentiable hierarchical objective based on Dasgupta's cost that is bounded and invariant to dataset scale; and (iii) a sample-complexity guarantee that enables scaling to datasets such as ImageNet-1k and iNaturalist-2018. Across four benchm
    
[^33]: 超弱型可分离物理信息神经网络

    Ultra-weak separable physics-informed neural networks

    [https://arxiv.org/abs/2612.02184](https://arxiv.org/abs/2612.02184)

    本文为可分离物理信息神经网络（SPINNs）提出了一种超弱形式，通过伽辽金测试函数与分部积分将网络所需导数阶数降至一阶，并将线性项化简为一维积分，从而在匹配条件下显著提升了求解偏微分方程的精度与内存效率。

    

    可分离物理信息神经网络（SPINNs）将偏微分方程的解表示为一维网络乘积的低秩求和形式。标准SPINNs通过最小化逐点残差进行训练，需要对每个网络求导至方程的最高阶数。本文针对 $d$ 维SPINNs提出了一种超弱形式。我们使用与边界条件相匹配的固定一维傅里叶、正弦和勒让德-伽辽金函数的张量积作为测试函数来检验方程。通过分部积分，所有二阶及更高阶的空间导数都被转移到测试函数上，且每个模态残差经过加权以逼近一个对偶范数。这样最多只需要网络的一阶空间导数，且线性项可化简为一维数值积分，无需在内存中构建 $N^d$ 规模的网格。我们在八个问题上，在匹配的网络结构、参数量、优化器、学习率调度和迭代次数条件下，对超弱形式与强形式进行了比较。在三维……（摘要在此处截断）

    arXiv:2612.02184v1 Announce Type: cross  Abstract: Separable physics-informed neural networks (SPINNs) represent a PDE solution as a low-rank sum of products of one-dimensional networks. Standard SPINNs minimize pointwise residuals, differentiating each network to the full order of the equation. Here we introduce an ultra-weak formulation for $d$-dimensional SPINNs. We test the equation against tensor products of fixed one-dimensional Fourier, sine, and Legendre-Galerkin functions matched to the boundary conditions. Integration by parts moves every spatial derivative of order two or higher onto the test functions, and each modal residual is weighted to approximate a dual norm. At most first-order spatial derivatives of the network are needed, and linear terms reduce to one-dimensional quadratures without forming $N^d$ grids in memory. We compare the ultra-weak and strong formulations on eight problems with matched networks, parameter counts, optimizers, schedules, and iterations. On 3D
    
[^34]: 可逆性感知的静态数据与时序数据融合：在湖泊温度建模中的应用

    Invertibility aware Integration of Static and Time-series data: An application to Lake Temperature Modeling

    [https://arxiv.org/abs/2612.02175](https://arxiv.org/abs/2612.02175)

    该论文提出可逆性感知长短期记忆网络，通过融合可逆网络与LSTM来整合静态数据和时序数据，在实现湖泊温度剖面正向预测的同时逆向推断静态特征，从而提升湖泊温度建模的准确性。

    

    arXiv:2612.02175v1 公告类型：新 摘要：对水温的准确预测是许多决策与监管工作的基础，直接影响水质、渔业产量和电力生产。在实践中，为湖泊温度预测构建准确的大尺度模型仍然充满挑战，原因在于由静态数据和时序数据监测的不同湖泊系统之间存在数据分布的变异性。在本文中，为应对上述挑战，我们提出了一种新颖的基于机器学习的方法，用于在深度循环模型中融合静态数据和时序数据，我们称之为可逆性感知长短期记忆网络，并展示了其在预测湖泊温度方面的有效性。我们提出的方法融合了可逆网络和LSTM的组件，以更好地预测温度剖面（正向建模），并推断静态特征（即逆向建模），当静态变量……（原文摘要在此处截断）

    arXiv:2612.02175v1 Announce Type: new  Abstract: Accurate predictions of water temperature are the foundation for many decisions and regulations, with direct impacts on water quality, fishery yields, and power production. Building accurate broad-scale models for lake temperature prediction remains challenging in practice due to the variability in the data distribution across different lake systems monitored by static and time-series data. In this paper, to tackle the above challenges, we propose a novel machine learning based approach for integrating static and time-series data in deep recurrent models, which we call Invertibility-Aware-Long Short-Term Memory (IA-LSTM), and demonstrate its effectiveness in predicting lake temperature. Our proposed method integrates components of the Invertible Network and LSTM to better predict temperature profiles (forward modeling) and infer the static features (i.e., inverse modeling) that can eventually enhance the prediction when static variables 
    
[^35]: 基于水平集引导的卷积神经网络CTPA扫描分割方法用于肺栓塞提取

    Level-Set-Guided CNN-Based Segmentation of CTPA Scans for Pulmonary Emboli Extraction

    [https://arxiv.org/abs/2612.02171](https://arxiv.org/abs/2612.02171)

    本文提出了一种集成新型自适应水平集（ALS）损失函数的深度学习分割方法，通过融合空间与边界信息，有效应对肺栓塞体积小、类别不平衡及标注数据有限等挑战，提升CTPA扫描中肺栓塞的分割精度。

    

    肺栓塞（PE）是一种严重的心血管疾病，需要及时准确的诊断以防止危及生命的并发症。计算机断层扫描肺动脉血管造影（CTPA）是肺栓塞诊断的主要成像方式。然而，由于解剖结构的高度变异性、低对比度以及标注数据有限，人工分析CTPA扫描仍然具有挑战性。深度学习的最新进展在自动化CTPA图像分割以提取肺栓塞边界方面显示出良好的前景。然而，挑战依然存在，这与肺栓塞的小尺寸以及CTPA扫描中相关的类别不平衡有关，同时也与受限于有限可用标注的泛化能力有关。在这项工作中，我们引入了一种基于深度学习的分割方法，该方法集成了一种新颖的损失函数变体，即自适应水平集（ALS）损失，它涵盖了空间和边界信息。ALS损失帮助模型...

    arXiv:2612.02171v1 Announce Type: cross  Abstract: Pulmonary embolism (PE) is a severe cardiovascular condition that requires prompt and accurate diagnosis to prevent life-threatening complications. Computed tomography pulmonary angiography (CTPA) is the primary imaging modality for PE diagnosis. However, the manual analysis of CTPA scans remains challenging due to high anatomical variability, low contrast, and limited annotated data. Recent advances in deep learning (DL) have shown promise in automating CTPA image segmentation for PE boundary extraction. However, challenges remain, associated with the small size of PE and the associated class imbalance within CTPA scans, as well as with the generalization capability that is affected by limited available annotations. In this work, we introduce a DL-based segmentation method that integrates a novel loss function variant, the adaptive level-set (ALS) loss, which encompasses spatial and boundary information. The ALS loss aids the model to
    
[^36]: 分布式学习中的鲁棒二值压缩通信与SignSGD的最优性

    Robust Binary-Compressed Communication in Distributed Learning and the Optimality of SignSGD

    [https://arxiv.org/abs/2612.02170](https://arxiv.org/abs/2612.02170)

    本文证明了SignSGD基于梯度符号的多数投票聚合规则在无任何输入假设的情况下，即可容忍控制少于半数工作节点的全知共谋拜占庭攻击者，从而确立了该方法的拜占庭容错最优性。

    

    大规模机器学习模型通常以分布式方式训练，这带来了网络带宽和容错性等经典分布式计算问题。压缩与鲁棒性在分布式学习中的结合仍未得到充分探索。二值压缩是极端情形，即每个工作节点在每个坐标上仅发送1比特。在机器学习中，SignSGD实现了这一策略：每个工作节点发送其梯度的符号，服务器返回这些符号的逐坐标聚合结果，通常是多数投票。众所周知，SignSGD具有某种形式的容错能力，但其拜占庭容错的准确程度迄今仅通过附加假设得到部分回答。我们证明，对符号向量的多数投票是：(i) 一种鲁棒的聚合规则，能够在对输入不作任何假设的情况下，对抗全知且共谋的、控制n个工作节点中f个（对所有 f < n/2 均成立）的对手；(ii) 一种……（摘要原文在此处截断）

    arXiv:2612.02170v1 Announce Type: cross  Abstract: Large-scale machine learning (ML) models are often trained in a distributed fashion, bringing in classic distributed computing problems such as network bandwidth and fault tolerance. Bridging compression and robustness in distributed learning remains underexplored. Binary compression is the extreme case where each worker sends 1 bit per coordinate. In ML, SignSGD implements this strategy: each worker sends the signs of its gradient, and the server returns a coordinate-wise aggregate of these signs, usually their majority vote. It is well known that SignSGD offers some form of fault tolerance, but the extent to which it is Byzantine fault tolerant has so far been only partially answered through additional assumptions. We prove that majority vote over sign vectors is (i) a robust aggregation rule against omniscient, colluding adversaries controlling $f$ of the $n$ workers for every $f < n/2$, with no assumption on the inputs, and (ii) an
    
[^37]: Duet-PRM：在过程奖励模型中分解计划可靠性与步骤正确性

    Duet-PRM: Factorizing Plan Reliability and Step Correctness in Process Reward Models

    [https://arxiv.org/abs/2612.02167](https://arxiv.org/abs/2612.02167)

    提出Duet-PRM，一种将计划可靠性与步骤正确性分解为两个独立奖励信号的生成式过程奖励模型，通过基于多次独立执行的全自动流水线构建监督信号，两者组合在数学推理的Best-of-N选择上持续优于任一单一信号。

    

    过程奖励模型（PRM）为多步推理提供了细粒度的监督，但大多数现有方法将不同来源的推理失败坍缩为单一的步骤级奖励。我们将这一问题称为“计划-步骤混淆”（plan-step conflation）：一个错误的推理轨迹可能源于不可靠的计划，也可能源于对一个本来合理的计划的错误执行。为解决这一问题，我们提出了Duet-PRM，这是一种生成式PRM，能够分别预测计划层面的可靠性和步骤层面的正确性。我们通过一个基于多次独立执行的完全自动化流水线构建所需的分解监督信号，无需人工标注或辅助大语言模型。在四个数学推理基准上，这两种奖励信号提供了互补的信息，它们的组合在推理链判别和Best-of-N选择上持续优于任一单独组件。Duet-PRM在平均Best-of-8准确率上达到了最高水平。

    arXiv:2612.02167v1 Announce Type: new  Abstract: Process reward models (PRMs) provide fine-grained supervision for multi-step reasoning, but most existing approaches collapse different sources of reasoning failure into a single step-level reward. We identify this issue as plan-step conflation: an incorrect trajectory may arise either from an unreliable plan or from incorrect execution of an otherwise reasonable plan. To address this, we propose Duet-PRM, a generative PRM that separately predicts plan-level reliability and step-level correctness. We construct the required factorized supervision through a fully automated pipeline based on multiple independent executions, without human annotation or auxiliary LLMs. Across four mathematical reasoning benchmarks, the two reward signals provide complementary information, and their combination consistently improves chain discrimination and Best-of-N selection over either component alone. Duet-PRM achieves the highest average Best-of-8 accurac
    
[^38]: 具有精确计数保持规则的逻辑门图神经网络

    Logic Gate Graph Neural Networks with Exact Count-Preserving Rules

    [https://arxiv.org/abs/2612.02147](https://arxiv.org/abs/2612.02147)

    提出一种在训练和推理阶段均使用离散逻辑门的逻辑门图神经网络（LGGNN），可将训练好的网络精确转换为与模型完全一致的电路规则，并在七个图分类数据集上平均优于现有自解释GNN。

    

    许多图神经网络（GNN）解释器会为局部预测选择有影响力的子图，但无法展示GNN在整个类别上使用了哪些模式。基于逻辑的解释方法通过针对子图模式（模体）组合的逻辑规则来解决这一问题。然而，这些规则只是作为训练好的GNN的代理模型，可能与模型本身的预测不一致。自解释的逻辑GNN（如LogiX-GIN）先训练连续单元，之后再对其进行二值化，因此其规则同样描述的是一个可能与训练好的连续网络产生不同预测的网络。我们提出了一种逻辑门图神经网络（LGGNN），它在训练和推理过程中均使用离散逻辑门。训练好的网络可以被转换为精确的电路规则，对于二值节点特征，其节点阈值位可以用分级模态逻辑来表达。在七个图分类数据集上，LGGNN平均优于所比较的自解释GNN，取得了平均测试（摘要在此处截断）

    arXiv:2612.02147v1 Announce Type: cross  Abstract: Many Graph Neural Network (GNN) explainers select influential subgraphs for local predictions, but do not show which patterns the GNN uses across a class. Logic-based explanations address this with logical rules over combinations of subgraph patterns (motifs). However, these rules act as surrogates to the trained GNN and can disagree with the model. Self-explainable logic GNNs, such as LogiX-GIN, train continuous units and binarize them afterward, so their rules likewise describe a network that can predict differently from the trained continuous network. We propose a Logic Gate Graph Neural Network (LGGNN) that uses discrete logic gates during training and inference. The trained network can be translated into exact circuit rules, with node-threshold bits expressible in graded modal logic for binary node features. Across seven graph classification datasets, LGGNN beats the compared self-explainable GNNs on average, achieving a mean test
    
[^39]: 延迟激活：强化学习微调流模型上更优的奖励-多样性权衡

    Late Activation: A Better Reward-Diversity Trade-off for RL-Tuned Flow Models

    [https://arxiv.org/abs/2612.02142](https://arxiv.org/abs/2612.02142)

    该论文发现RL微调导致的图像多样性坍缩主要发生在最初几个高噪声采样步，据此提出“延迟激活”方法——采样时先由基础模型完成构图、仅在低噪声阶段启用微调适配器——无需重新训练即可大幅恢复多样性且几乎不损失奖励。

    

    在线强化学习（RL）已成为将文本到图像流模型与人类偏好对齐的标准方法，但它侵蚀了用户与图像质量同样看重的一个属性：多样性。经过RL微调后，同一提示词生成的图像会收敛到同一种构图；在用DiffusionNFT微调的SD3.5-Medium上，留出提示词上的CLIP多样性降至基础模型的38%。与大多数现有补救方法需要以新目标重新训练不同，我们追问：多样性是在采样路径的哪个环节丢失的，以及奖励是否需要这种丢失。按噪声水平关闭适配器的实验揭示出一种显著的不对称性：多样性坍缩发生在最初几个高噪声步，此时适配器将每个随机种子都引向相同的布局，而在此阶段注入的奖励在很大程度上是冗余的，因为后续步骤可以从基础模型自身的构图中恢复这部分奖励。训练需要这些步骤，采样则不需要。因此我们提出延迟激活：由基础模型完成图像构图，……（原文摘要在此处截断）

    arXiv:2612.02142v1 Announce Type: new  Abstract: Online reinforcement learning (RL) has become a standard way to align text-to-image flow models with human preferences, but it erodes a property users value as much as quality: variety. After RL tuning, the images for one prompt converge on one composition; on SD3.5-Medium tuned with DiffusionNFT, held-out CLIP diversity falls to 38% of the base model's. Rather than retrain with a new objective, as most existing remedies do, we ask where along the sampling path diversity is lost and whether the reward needs that loss. Switching the adapter off by noise level reveals a sharp asymmetry: the collapse happens in the first few high-noise steps, where the adapter steers every seed toward the same layout, while the reward added there is largely redundant, since later steps recover it from the base model's own composition. Training needs these steps; sampling does not. We therefore propose late activation: the base model composes the image and h
    
[^40]: 面向节点级任务的图自监督学习基准测试：洞察与一个强基线

    Benchmarking Graph Self-Supervised Learning for Node-Level Tasks: Insights and a Strong Baseline

    [https://arxiv.org/abs/2612.02140](https://arxiv.org/abs/2612.02140)

    该论文在统一评估框架下对四种代表性图自监督学习方法进行了严格的基准测试，发现经过充分调优后，生成式方法（MaskGAE、GraphMAE）在线性探测协议下往往无法超越监督基线，而对比式方法（BGRL、GRACE）表现更为稳健，并由此提出了一个强基线。

    

    自监督学习（SSL）在图机器学习社区中受到了显著关注，它能够高效利用无标签数据。然而，不同研究之间的评估设置差异很大，且基线调优往往未受到足够重视，这使得难以对模型性能得出可靠的结论。在本文中，我们在统一的评估设置下，在多样化的节点分类和回归任务上重新评估了四种具有代表性的图SSL方法。我们专注于通过采用增强的GNN架构和全面的超参数优化，对SSL方法和监督方法进行严格调优。我们观察到，与先前文献的结论相反，两种流行的生成式方法MaskGAE和GraphMAE在线性探测评估协议下经常无法超越经过良好调优的监督基线。相比之下，对比式方法BGRL和GRACE始终表现得比生成式方法和监督基线更好。

    arXiv:2612.02140v1 Announce Type: new  Abstract: Self-supervised learning (SSL) has received notable attention in the graph machine learning community, enabling the efficient use of unlabeled data. However, evaluation setups vary significantly across studies, and baseline tuning often receives limited attention, making it difficult to draw reliable conclusions about model performance. In this paper, we reevaluate four representative graph SSL methods within a unified setup across a diverse set of node classification and regression tasks. We focus on rigorously tuning both SSL and supervised methods by employing enhanced GNN architectures and comprehensive hyperparameter optimization. We observe that, contrary to prior literature, two popular generative methods, MaskGAE and GraphMAE, regularly fail to outperform well-tuned supervised baselines under the linear probing evaluation protocol. In contrast, the contrastive methods BGRL and GRACE consistently perform better than both the gener
    
[^41]: 超越热力图：为广义可加模型评估更有效的特征交互可视化方法

    Beyond Heatmaps: Evaluating More Effective Feature Interaction Visualizations for Generalized Additive Models

    [https://arxiv.org/abs/2612.02132](https://arxiv.org/abs/2612.02132)

    本研究通过92名参与者的预注册实验证明，整合主效应与交互效应的累积显示比传统热力图更有效地帮助用户读取广义可加模型中数值特征与分类特征交互的组合贡献。

    

    随着机器学习在高风险领域的广泛应用，可解释人工智能（XAI）帮助用户理解预测结果。广义可加模型（GAMs）等本身可解释的模型通过将预测分解为视觉上可理解的组成部分来支持这一目标。除了加性效应之外，这类模型越来越多地引入成对特征交互以提升性能。常见的GAM实现方式通过独立的热力图来展示这些交互，这要求用户在多个图表中查找并累加数值。因此，本研究评估了既有的信息整合原则是否有助于用户从一个数值特征与一个少类别数分类特征之间的GAM交互中读取组合贡献。在一项共有92名参与者参加的预注册在线被试间实验中，我们比较了热力图、折线图以及整合了主效应和交互效应的累积显示。与热力图相比，累积显示……

    arXiv:2612.02132v1 Announce Type: cross  Abstract: As machine learning spreads across high-stakes domains, explainable AI helps users understand predictions. Inherently explainable models such as generalized additive models (GAMs) support this by decomposing predictions into visually understandable components. In addition to additive effects, they increasingly incorporate pairwise feature interactions to improve performance. Common GAM implementations present these interactions through separate heatmaps, requiring users to locate and add values across multiple displays. We therefore evaluate whether established information-integration principles support reading combined contributions from GAM interactions between one numerical feature and one categorical feature with few categories. In a pre-registered online between-subjects experiment with 92 participants, we compare heatmaps, line plots, and a cumulative display integrating main and interaction effects. Compared with heatmaps, cumul
    
[^42]: 随机划分精度与真实泛化能力：携带液滴分数预测机器学习模型的可复现性研究

    Random-Split Accuracy versus Real Generalization: A Reproducibility Study of Machine Learning Models for Entrained Fraction Prediction

    [https://arxiv.org/abs/2612.02131](https://arxiv.org/abs/2612.02131)

    本文通过复现用于环状流携带液滴分数预测的 ANN 模型，揭示了随机训练/测试划分中同一实验装置数据泄漏会高估模型性能（复现所得 $R^2=0.878\pm0.045$ 远低于报告的 0.97），并强调应采用按实验装置划分的验证与不确定性量化来评估模型的真实泛化能力。

    

    携带液滴分数 $e$ 是环状流中压降、液膜厚度和蒸干（干涸）预测的关键封闭关系式。针对 $e$ 的机器学习（ML）模型报告了很高的精度，但它们通常采用随机训练/测试划分进行验证，在这种划分下，来自同一实验装置的测量数据会同时出现在训练集和测试集中，这种数据泄漏会高估模型在新实验装置上的表现。我们基于公开的补充数据复现了 Aliyu 等人（2023）的 8-6-1 人工神经网络（ANN），该网络基于来自 29 项研究的 1367 个垂直流动测量数据进行训练，并用现代回归模型、按实验装置划分的验证以及不确定性量化对其进行了扩展。五种经验关联式的预测结果分散很大（最佳 $R^2=0.06$，RMSE $=0.28$），而 ANN 要好得多：在十次随机 80/10/10 划分上，重新实现的网络达到测试 $R^2=0.878\pm0.045$，低于所报告的 $R^2=0.97$，而后者由于特征缩放方式……（原文截断）无法被重建。

    arXiv:2612.02131v1 Announce Type: cross  Abstract: The entrained droplet fraction $e$ is a key closure for pressure-drop, film-thickness and dry-out predictions in annular flow. Machine-learning (ML) models for $e$ report high accuracy, but they are usually validated with random train/test splits in which measurements from the same experimental campaign appear on both sides, a leakage that can overstate performance in a new facility. We reproduce, from its public supplementary data, the 8-6-1 artificial neural network (ANN) of Aliyu et al. (2023), trained on 1367 vertical-flow measurements from 29 studies, and extend it with modern regressors, campaign-wise validation and uncertainty quantification. Five empirical correlations scatter widely (best $R^2=0.06$, RMSE $=0.28$) and the ANN is much better: over ten random 80/10/10 splits the re-implemented network reaches test $R^2=0.878\pm0.045$, below the reported $R^2=0.97$, which could not be reconstructed because the feature scaling was
    
[^43]: 分层贝叶斯模型的连贯摊销证据合成

    Coherent Amortized Evidence Synthesis for Hierarchical Bayesian Models

    [https://arxiv.org/abs/2612.02128](https://arxiv.org/abs/2612.02128)

    提出 CAMEL 框架，通过学习每组对数边际证据的有限维基展开系数向量并仅用向量加法聚合，使分层贝叶斯推断在数据组的添加、删除、分区合并和超先验更新时无需重复昂贵积分即可精确重构后验。

    

    分层贝叶斯推断通常在数据组被添加、删除或重新组合时，或在修改超先验时，需要重复进行针对组特定局部参数的昂贵积分运算。本文提出了连贯摊销边际证据学习（CAMEL），这是一个通过学习每组对数积分似然（组证据）在模去加性常数意义下的有限维基展开，来保存并重用组级计算的框架。CAMEL 将每个数据组映射为一个系数向量；这些向量严格通过向量加法进行聚合，从而能够实现精确的批量或序贯组添加、留一组删除、分区合并以及超先验更新，而无需重新评估神经编码器或重新计算底层积分。我们刻画了精确后验重构所需的信息，证明了对组对数积分似然（至多相差一个加性常数）的识别

    arXiv:2612.02128v1 Announce Type: cross  Abstract: Hierarchical Bayesian inference often requires repeating expensive integrations over group-specific local parameters whenever data groups are added, removed, or recombined, or when hyperpriors are revised. This paper introduces Coherent Amortized Marginal Evidence Learning (CAMEL), a framework that preserves and reuses group-level calculations by learning a finite-dimensional basis expansion of each group's log integrated likelihood (group evidence) modulo additive constants. CAMEL maps each group to a coefficient vector; these vectors aggregate strictly through vector addition, enabling exact batch or sequential group addition, leave-one-out group deletion, partition merging, and hyperprior updates without re-evaluating neural encoders or recomputing lower-level integrals. We characterize the information required for exact posterior reconstruction, proving that identifying the group log integrated likelihood up to an additive constant
    
[^44]: 基于稀疏测量的AI生成无线电图上下文校准

    In-Context Calibration of AI-Generated Radio Maps from Sparse Measurements

    [https://arxiv.org/abs/2612.02118](https://arxiv.org/abs/2612.02118)

    本文提出ICC-AIRMap位置感知上下文校准方案，发现AI生成无线电图中的仿真到现实偏差是空间相关的场而非恒定偏移，并通过高斯过程或交叉注意力机制利用少量稀疏实地测量对其进行校正。

    

    无线电图支持覆盖规划和实时网络运营。虽然射线追踪以高昂的计算成本产生特定站点的无线电图，但基于学习的射线追踪模型可以在毫秒内根据环境输入生成无线电图。然而，由于这类模型通常在仿真数据上训练，它们会继承射线追踪器的仿真到现实偏差。实地测量表明，这种偏差并非先有技术所假设的恒定偏移，而是一个空间相关的场。因此，本文提出了ICC-AIRMap，这是一种位置感知的上下文校准（ICC）方案，可利用少量实地测量来校正AI生成的无线电图。文中开发了两种实现方式：ICC-AIRMap-GP将残差建模为位置相关的高斯过程（GP）场，而ICC-AIRMap-CA将测量值作为上下文标记应用交叉注意力（CA）机制，实现跨部署场景的校正学习。

    arXiv:2612.02118v1 Announce Type: cross  Abstract: Radio maps support coverage planning and real-time network operation. While ray tracing yields site-specific radio maps at a high computational cost, learned models of ray tracing generate a radio map from environmental input in milliseconds. However, since they are typically trained on simulated data, such models inherit the simulation-to-reality bias of the ray tracer. Field measurements show that this bias is not a constant offset, as assumed in prior art, but a spatially correlated field. This paper therefore presents ICC-AIRMap, a location-aware, in-context calibration (ICC) scheme that corrects AI-generated radio maps from a few field measurements. Two realizations are developed: ICC-AIRMap-GP models the residual as a location-dependent Gaussian-process (GP) field, and ICC-AIRMap-CA applies cross-attention (CA) to the measurements as context tokens, learning the correction across deployments. The proposed methods are evaluated on
    
[^45]: 偏微分方程中数据同化与唯一延拓问题的算子学习

    Operator Learning for Data Assimilation and Unique Continuation in PDEs

    [https://arxiv.org/abs/2612.02102](https://arxiv.org/abs/2612.02102)

    该论文针对泊松、热传导、波动、Stokes和Helmholtz五类线性偏微分方程的数据同化与唯一延拓问题建立了算子学习理论框架，通过区分图范数与继承数据范数两种情形，推导了DeepONet、傅里叶/卷积神经算子、核回归和PCA-Net等模型的确定性逼近误差界及基于残差的误差估计。

    

    我们研究了五类线性偏微分方程——泊松方程、热传导方程、波动方程、Stokes方程和Helmholtz方程——的唯一延拓（即数据同化）算子的算子学习近似方法。输入由内部观测、外力项以及任意给定的辅助数据组成。我们为每个问题构建了相容的数据空间。由于椭圆型唯一延拓在继承的数据范数下是无界的，我们区分了两种情形：在图范数下，可得到有界的线性延拓算子以及标准的逼近估计；在继承的数据范数下，先验有界类上的条件稳定性给出了在整个 $H^q(D)$（$0\leq q<1$）空间中的全局对数估计，以及在内部 $H^1$ 范数下的Hölder估计。我们推导了DeepONet、傅里叶神经算子与卷积神经算子、核回归以及PCA-Net的确定性逼近界，并给出了基于残差的一致误差估计与总体误差估计。这些包括……（摘要原文在此处截断）

    arXiv:2612.02102v1 Announce Type: cross  Abstract: We study operator-learning approximations of unique continuation, or data assimilation, operators for five linear partial differential equations: Poisson, heat, wave, Stokes, and Helmholtz. The input consists of interior observations, the forcing, and any prescribed auxiliary data. We formulate the compatible data space for each problem. Since elliptic unique continuation is unbounded in the inherited data norm, we distinguish two settings. A graph norm gives bounded linear continuation operators and standard approximation estimates. In the inherited data norm, conditional stability on a priori bounded classes gives logarithmic estimates globally in $H^q(D)$, $0\leq q<1$, and H\"older estimates in interior $H^1$ norms. We derive deterministic approximation bounds for DeepONet, Fourier and convolutional neural operators, kernel regression, and PCA-Net, together with uniform and population residual-based error estimates. These include fi
    
[^46]: 超越费舍尔信息：计算可恢复性的几何学

    Beyond Fisher Information: The Geometry of Computational Recoverability

    [https://arxiv.org/abs/2612.02099](https://arxiv.org/abs/2612.02099)

    论文证明即使费舍尔信息完全相同的实验，其梯度吸引盆地的几何结构也可能不同，从而导致学习算法恢复信号的可靠性存在本质差异，并精确刻画了恢复失败概率随 Gram 失真以及训练时间随维度的标度律。

    

    具有相同费舍尔信息的实验，在学习算法恢复信号的可靠性上会有差异吗？答案是肯定的：费舍尔信息衡量的是对微小参数变化的响应，而训练比较的却是可能相距甚远的预测。对于多项式系数的高斯测量，我们构造了总传感器精度相等、费舍尔场处处相同、却具有不同梯度吸引盆地的全局可辨识实验，并证明导数阶 ⌊d/2⌋ 决定了齐次 d 次特征的所有测量距离。在固定的偶数 d≥4 下，我们推导出了精确的盆地概率以及与之匹配的无噪声梯度恢复最坏情况界：在均匀的目标与起点分布下，失败下限随 Gram 失真 α 按 α^{1/(d-2)} 缩放，而在维度 n 下达到固定可靠性的无失真训练时间按 n^{(d-2)/2} 缩放。比较两条轨迹的实验……（原文摘要在此处截断）

    arXiv:2612.02099v1 Announce Type: new  Abstract: Can experiments with identical Fisher information differ in how reliably a learning algorithm recovers a signal? Yes: Fisher information measures the response to small parameter changes, while training compares predictions that may be far apart. For Gaussian measurements of polynomial coefficients, we construct globally identifying experiments with equal total sensor precision and identical Fisher fields everywhere, yet different gradient attraction basins, and show that derivative order $\lfloor d/2\rfloor$ determines all measured distances for homogeneous degree-$d$ features. At fixed even $d\ge4$, we derive an exact basin probability and matching worst-case bounds for noiseless gradient recovery: under uniform targets and starts, the failure floor scales as $\alpha^{1/(d-2)}$ with Gram distortion $\alpha$, while the undistorted training time for fixed reliability scales as $n^{(d-2)/2}$ in dimension $n$. Comparing two trajectories exp
    
[^47]: 高密度、可共形的临时纹身电极实现从手部内在肌解码手势

    High-density, conformable temporary tattoo electrodes enable decoding hand gestures from intrinsic hand muscles

    [https://arxiv.org/abs/2612.02083](https://arxiv.org/abs/2612.02083)

    该研究提出了一种用于高密度表面肌电图的干式临时纹身电极阵列，能够在动态手部运动中对小而深、排列紧密的手部内在肌进行稳定、无创、肌肉特异性的电活动记录，从而实现从手部内在肌解码手势。

    

    手部内在肌的协调激活使精细操作所需的精确力度控制成为可能。然而，由于其体积小、解剖位置深、空间排列紧密，以无创方式记录这些肌肉的电生理活动仍然具有挑战性。在手部运动过程中，皮肤会经历大幅度的弯曲、拉伸和起皱，导致传统表面电极移位、失去接触或跨接多块肌肉，这进一步放大了记录的难度。因此，尽管近年来柔性传感器技术取得了进展，但传统电极阵列笨重、刚性且可共形性有限，使其难以在动态手部运动期间实现稳定的、肌肉特异性的记录。在此，我们提出了用于高密度表面肌电图（HD-sEMG）的干式临时纹身电极（TTE）阵列，能够对手部内在肌进行记录。我们进一步展示了……

    arXiv:2612.02083v1 Announce Type: cross  Abstract: The coordinated activation of the intrinsic hand muscles enables the precise force control required for fine manipulation. However, recording their electrophysiological activity non-invasively remains challenging because of their small size, anatomical depth, and close spatial arrangement. The difficulty is further amplified during hand movements, when the skin undergoes substantial bending, stretching, and wrinkling, causing conventional surface electrodes to shift, lose contact, or bridge multiple muscles. Consequently, the bulk, rigidity, and limited conformability of traditional electrode arrays make them poorly suited for stable, muscle-specific recordings during dynamic hand movements, despite recent advances in flexible sensor technologies. Here, we present dry temporary tattoo electrode (TTE) arrays for high-density surface electromyography (HD-sEMG) that enable recording from the intrinsic hand musculature. We further show the
    
[^48]: 刷新还是重新加权？大语言模型强化学习中的两类训练-推理不匹配问题

    Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning

    [https://arxiv.org/abs/2612.02058](https://arxiv.org/abs/2612.02058)

    该论文揭示了大语言模型强化学习中训练-推理不匹配的两类问题——可通过权重刷新消除的滞后和刷新后依然存在的引擎差异，并证明有界重要性权重估计器存在由概率泄漏决定的偏差下限，从而统一解释了现有修正方法各自失效的原因。

    

    大语言模型的强化学习所使用的采样来自推理引擎，该引擎以低于训练器的精度运行较旧的权重，因此每次更新都是离策略的。现有的修正方法各自修复一个问题却暴露出另一个问题：截断重要性采样在量化采样下减慢学习速度，分数中心化在训练后期使策略过度尖锐化，而针对滞后的信任区域方法需要额外的第二次前向传播。我们证明这些失败是单一偏差分解中未受控项的表现，且其背后的不匹配有两类，需要不同的工具来处理：一类是滞后，可通过权重刷新消除；另一类是引擎差异，它在每次刷新后依然存在。我们证明每个具有有界重要性权重的估计器都存在一个偏差下限，该下限由“泄漏”决定，即训练器概率质量中超过权重上限的部分，并且刷新时刻的泄漏及其后续增长可以在线区分这两类不匹配，从顶……

    arXiv:2612.02058v1 Announce Type: cross  Abstract: Reinforcement learning for large language models draws its rollouts from an inference engine that runs older weights at lower precision than the trainer, so every update is off-policy. Existing corrections each repair one failure and expose another: truncated importance sampling slows learning under quantized rollouts, score centering over-sharpens the policy late in training, and trust regions on the lag need a second forward pass. We show that these failures are the uncontrolled terms of a single bias decomposition, and that the mismatch behind them has two kinds that call for different tools: a lag, which a weight refresh removes, and an engine discrepancy, which survives every refresh. We prove that every estimator with bounded importance weights has a bias floor set by the leak, the trainer's probability mass above the weight cap, and that the leak at a refresh and its growth afterwards separate the two kinds online, from the top-
    
[^49]: 回望以遗忘：沿扩散语言模型生成轨迹的自锚定机器遗忘

    Looking Back to Forget: Self-Anchored Unlearning Along the Generation Trajectory of Diffusion Language Models

    [https://arxiv.org/abs/2612.02055](https://arxiv.org/abs/2612.02055)

    该论文揭示了用ELBO替代似然来对扩散语言模型做GA/NPO遗忘会因Jensen间隙偏差而失效，并提出沿模拟生成轨迹的单一顺序计算似然比的有序NPO（NPO-Ord），从而实现更具选择性的机器遗忘。

    

    掩码扩散大语言模型发展迅速，如今其性能已可与自回归（AR）模型相媲美。然而，针对dLLM的机器遗忘研究仍然不足。大多数现有遗忘方法是为自回归模型设计的，可能无法直接迁移。我们证明，通过用证据下界（ELBO）替换难以求解的似然来简单改造梯度上升（GA）和负偏好优化（NPO）的方法，无法实现选择性遗忘：模型常常坍缩为空输出，随后将遗忘集与保留集一起重新学习回来。对于NPO而言，这种替换还会使似然比产生偏差，偏差大小等于待遗忘模型与其参考模型之间Jensen间隙之差。我们提出有序NPO（NPO-Ord）来消除这一偏差，该方法沿着模拟生成轨迹的单一顺序计算似然比，并发现其遗忘更具选择性。基于这些发现……（摘要原文截断）

    arXiv:2612.02055v1 Announce Type: cross  Abstract: Masked diffusion large language models (dLLMs) have advanced rapidly and now perform competitively with autoregressive (AR) models. However, machine unlearning for dLLMs remains underexplored. Most existing unlearning methods are designed for AR models and may not transfer directly. We show that naively adapting gradient ascent (GA) and negative preference optimization (NPO) by replacing the intractable likelihood with its evidence lower bound (ELBO) fails to achieve selective forgetting. The model often collapses into empty outputs and then relearns the forget set together with the retain set. For NPO, this substitution also biases the likelihood ratio by the difference between the Jensen gaps of the model being unlearned and its reference. We remove this bias with Ordered NPO (NPO-Ord), which computes the ratio along a single order that mimics the generation trajectory, and find that it forgets more selectively. Building on these fin
    
[^50]: 用于扩散对齐的可复用潜变量奖励接口

    Reusable Latent Reward Interfaces for Diffusion Alignment

    [https://arxiv.org/abs/2612.02052](https://arxiv.org/abs/2612.02052)

    该论文提出由LATENT CRITIC和LATENT BRIDGE组成的可复用潜变量奖励接口，能够直接在任意噪声水平的扩散潜变量上进行无需解码的人类偏好评估，并将异构潜变量空间对齐到共享规范表示，从而免去针对每种扩散架构重复进行大规模偏好训练的成本。

    

    基于奖励的对齐已成为改进扩散模型和流模型的关键技术。然而，现有的奖励模型在解码后的图像上运行，而近期的潜变量奖励模型仍然与特定的生成器紧密耦合，需要对每种扩散架构重复进行大规模的偏好训练。因此，潜变量奖励评估尚未成为可复用的对齐基础设施。在这项工作中，我们提出了一个由 LATENT CRITIC 和 LATENT BRIDGE 组成的可复用潜变量奖励接口。LATENT CRITIC 利用从冻结扩散骨干网络中提取的特征，直接从含噪的扩散潜变量预测人类偏好，只需单次前向传播即可在任意噪声水平下实现无需解码的奖励评估。LATENT BRIDGE 进一步将异构的潜变量空间对齐到共享的规范表示，而无需额外的偏好标注或对评判器的重新训练。两者结合，摊销了大规模偏好训练的成本……

    arXiv:2612.02052v1 Announce Type: new  Abstract: Reward-based alignment has become a key technique for improving diffusion and flow models. Existing reward models, however, operate on decoded images and recent latent reward models remain tightly coupled to specific generators, requiring repeated large-scale preference training for each diffusion architecture. Consequently, latent reward evaluation has yet to become a reusable infrastructure for alignment. In this work, we target a reusable latent reward interface consisting of LATENT CRITIC and LATENT BRIDGE. LATENT CRITIC predicts human preference directly from noisy diffusion latents using features extracted from a frozen diffusion backbone, enabling decoding-free reward evaluation at arbitrary noise levels with a single forward pass. LATENT BRIDGE further aligns heterogeneous latent spaces to a shared canonical representation without additional preference annotations or retraining of the critic. Together, they amortize the cost of l
    
[^51]: ALPS：面向隐式神经表示的高效Sobolev正则化的退火局部惩罚方法

    ALPS: Annealed Local Penalties for Efficient Sobolev Regularization on Implicit Neural Representations

    [https://arxiv.org/abs/2612.02038](https://arxiv.org/abs/2612.02038)

    提出ALPS方法，通过邻域内网络输出方差近似梯度范数并随训练逐渐收缩邻域，实现隐式神经表示的高效Sobolev正则化，避免了昂贵的双重反向传播计算，且理论上收敛于网络Dirichlet能量。

    

    隐式神经表示（INR）通过坐标网络拟合信号，该网络可以在数据点之间进行求值评估。然而，对于含噪信号，网络最终会拟合噪声。通过对网络输入梯度施加Sobolev正则化惩罚可以防止这种情况，但通过自动微分计算该惩罚需要昂贵的双重反向传播。现有的基于噪声和局部方差的近似方法虽然存在，但静态的聚类尺寸在训练早期存在过度正则化的风险。为了解决这一问题，我们提出了面向高效Sobolev正则化的退火局部惩罚方法（ALPS），该方法通过网络输出在局部邻域上的方差来近似梯度范数，并在训练过程中逐渐收缩这些邻域。我们证明，随着聚类不断缩小，该惩罚在紧致锚点集合上一致收敛到网络的Dirichlet能量（由聚类协方差加权），且该结论对任何具有有限二阶矩的聚类分布均成立。

    arXiv:2612.02038v1 Announce Type: new  Abstract: Implicit neural representations (INRs) fit a signal with a coordinate network that can be evaluated between data points. However, on noisy signals, they eventually fit the noise. Penalizing the network's input gradient via Sobolev regularization prevents this, but computing the penalty by automatic differentiation requires expensive double backpropagation. Noise- and local variance-based approximation methods exist, but static cluster sizes risk over-regularization in early training. To remedy this, we introduce Annealed Local Penalties for Efficient Sobolev Regularization (ALPS), which approximates gradient norms via the variance of the network's output over neighborhoods, and shrinks these neighborhoods during training. We prove that, as the clusters shrink, the penalty converges to the network's Dirichlet energy (weighted by cluster covariance) uniformly over compact sets of anchors and for any cluster law with finite second moment. W
    
[^52]: SealKV：面向更快LLM推理的精确低比特KV压缩

    SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference

    [https://arxiv.org/abs/2612.02036](https://arxiv.org/abs/2612.02036)

    SealKV通过将网格编码量化应用于“密封块”式的KV缓存，首次在低比特KV缓存压缩中同时实现了高质量、低内存占用和实测推理加速。

    

    长上下文推理与智能体工作负载使得键值缓存成为LLM服务的主要开销：KV缓存在每个解码步骤中被重复读取，并随每个生成的token而增长，从而限制了解码速度和并发能力。只有同时实现高质量、低内存占用和快速服务，压缩KV缓存才能真正带来收益，然而现有的量化方法至少牺牲其中一项：它们需要离线校准、在低比特宽度下损失精度，或者虽节省内存却没有实测的加速。我们提出了SealKV，这是首个同时实现上述三点的KV缓存压缩方法，其做法是将网格编码量化引入到持续增长的缓存中。我们的关键洞察是：量化可以在“密封块”中进行，每个块只在其所有token到齐后才编码一次；密封使网格编码与最新的token解耦，并暴露出一个可减去的、由相邻token共享的逐通道偏移量，而仅靠旋转无法消除该偏移量。

    arXiv:2612.02036v1 Announce Type: cross  Abstract: Long-context reasoning and agentic workloads have made the key-value (KV) cache the dominant cost of LLM serving: it is re-read at every decoding step and grows with every generated token, bounding both decoding speed and concurrency. Compressing it pays off only if it combines high quality, low memory use, and fast serving, yet existing quantization methods sacrifice at least one: they require offline calibration, lose accuracy at low bit widths, or save memory without a measured speedup. We introduce SealKV, the first KV-cache compression method that achieves all three, by bringing trellis-coded quantization to a cache that grows continuously. Our key insight is that quantization can take place in sealed blocks, each coded only once all its tokens have arrived; sealing decouples trellis encoding from the newest token and exposes a subtractable per-channel offset, shared by neighboring tokens, that rotation alone cannot remove; subtra
    
[^53]: 部分可观测随机控制的深度Hilbert–Galerkin方法

    Deep Hilbert--Galerkin Methods for Partially Observed Stochastic Control

    [https://arxiv.org/abs/2612.02035](https://arxiv.org/abs/2612.02035)

    该论文提出深度Hilbert–Galerkin方法（DHGM），通过学习无穷维HJB方程的解及其最优控制来求解部分可观测随机控制问题，并比较了概率分布空间上的八种特征映射。

    

    我们开发了一种深度Hilbert–Galerkin方法（DHGM），用于求解部分可观测随机控制问题（即具有连续时间与连续状态空间的部分可观测马尔可夫决策过程）。这类问题常见于工程、金融和统计等领域，其特点是控制器感兴趣的潜在（信号）变量只能通过带噪声的观测来推断。一般而言，信号的条件分布不具有任何有限维结构，使得该问题本质上成为在分布空间上（连同时间与观测量）的无穷维优化问题。我们通过DHGM学习无穷维Hamilton–Jacobi–Bellman（HJB）方程的解及其对应的最优控制来求解该问题。我们对概率分布空间上的八种特征映射进行了比较，并利用粒子滤波器实现了这些学习方法。

    arXiv:2612.02035v1 Announce Type: cross  Abstract: We develop a deep Hilbert--Galerkin method (DHGM) for partially observed stochastic control problems (i.e. partially observed Markov decision processes with continuous time and state spaces). These problems frequently arise in fields such as engineering, finance, and statistics, and represent situations where latent (signal) variables of interest to the controller can only be inferred from noisy observations. In general, the conditional distribution of the signal does not admit any finite-dimensional structure, leading to an inherently infinite-dimensional optimization problem on the space of distributions (alongside time and the observed quantities).   We solve this problem by learning the solution of an infinite-dimensional Hamilton--Jacobi--Bellman (HJB) equation and its corresponding optimal control with DHGM. We compare eight feature maps for the space of probability distributions. Using a particle filter, we implement these learn
    
[^54]: 具有有限样本部署保证的多阶段大语言模型路由的轨迹成本优化

    Trajectory-Cost Optimization for Multi-Stage LLM Routing with Finite-Sample Deployment Guarantees

    [https://arxiv.org/abs/2612.02027](https://arxiv.org/abs/2612.02027)

    提出边界自适应贝尔曼路由（BABR）框架，在选择性风险与最低自动化覆盖率的双重约束下最小化多阶段 LLM 路由的期望轨迹成本，并提供有限样本部署保证。

    

    多阶段大语言模型（LLM）路由通过在每次模型调用后决定是提交当前答案、继续调用另一个模型、还是转交人工处理，从而降低服务成本。现有的成本感知路由器缺乏有限样本部署保证，而风险控制方法仅能对预先指定的策略族进行认证，且通常只在事后处理成本。因此，它们可能会在那些不太可能从升级中受益的查询上花费昂贵的模型调用，并且无法在明确的部署约束下直接最小化成本。为填补这一空白，我们提出了边界自适应贝尔曼路由（BABR），这是一个经过认证的约束控制框架，用于在选择性风险与最低自动化覆盖率联合约束下，最小化有限无环模型图上的期望轨迹成本。其核心原则是：路由决策不仅应取决于当前答案的风险，还应取决于任何合法的后续步骤是否值得其轨迹成本。BABR 将这一原则转化为……

    arXiv:2612.02027v1 Announce Type: new  Abstract: Multi-stage LLM routing reduces serving cost by deciding after each model call whether to commit the current answer, continue to another model, or defer to a human. Existing cost-aware routers lack finite-sample deployment guarantees, whereas risk-control methods certify prespecified policy families and typically treat cost only post hoc. Consequently, they may spend expensive model calls on queries unlikely to benefit from escalation and cannot directly minimize cost under explicit deployment constraints. To address this gap, we introduce Boundary-Adaptive Bellman Routing (BABR), a certified constrained-control framework for minimizing expected trajectory cost over finite acyclic model graphs under joint selective-risk and minimum-automation-coverage constraints. Its central principle is that routing should depend not only on the current-answer risk, but also on whether any legal continuation is worth its trajectory cost. BABR turns thi
    
[^55]: 端到端投资组合优化总是需要带约束的决策聚焦学习吗？

    Does End-to-End Portfolio Optimization Always Need Constrained Decision-Focused Learning?

    [https://arxiv.org/abs/2612.02021](https://arxiv.org/abs/2612.02021)

    该研究发现，只做多约束会使协方差矩阵大部分元素的梯度为零、阻断学习信号，因此端到端投资组合优化无需让训练优化器与实际投资约束对齐，用无约束优化器训练反而更有效。

    

    端到端投资组合学习直接根据其产生的组合的实际风险来训练协方差模型。当投资者无法卖空时，用与实践中相同的只做多优化器进行训练似乎很自然。我们测试这种对齐是否真的有帮助，还是说禁止卖空反而会阻断学习信号。由于在大市场中，只做多最小方差组合仅持有市场中很小一部分股票，被排除股票的预测风险或相关性的微小变化不会改变权重；因此，在训练期间协方差矩阵的大多数元素收到的直接梯度为零。我们在26年的美国股票数据上（2000-2025年，每次调仓涉及1,000只股票）测试了这一效应，比较了在三种规则下训练的相同协方差网络：无约束（允许卖空）、只做多、以及允许最多5%资本空头敞口的中间限制。当在只做多组合上进行测试时……

    arXiv:2612.02021v1 Announce Type: cross  Abstract: End-to-end portfolio learning trains a covariance model directly on the realized risk of the portfolio it produces. When an investor cannot sell short, it feels natural to train with the same long-only optimizer used in practice. We test whether this alignment actually helps or whether forbidding short sales instead blocks the learning signal. Because a long-only minimum-variance portfolio holds only a small fraction of the stocks in a large market, small changes to the predicted risk or correlations of excluded stocks do not move the weights; as a result, most entries of the covariance matrix receive zero direct gradient during training. We test this effect over 26 years of US equities (2000-2025, 1,000 stocks per rebalance), comparing identical covariance networks trained under three rules: unconstrained (allowing short sales), long-only, and an intermediate limit allowing short exposure of up to 5% of capital. When tested on long-on
    
[^56]: 世界动作模型是强大的半监督模仿学习器

    World Action Models Are Strong Semi-Supervised Imitation Learners

    [https://arxiv.org/abs/2612.02020](https://arxiv.org/abs/2612.02020)

    世界动作模型可以通过少量视频-动作演示结合大量纯视频演示进行半监督后训练，其性能与全动作后训练相当，且无需推断动作，因为未来预测部分可以从海量视频中学习而动作读取部分只需少量动作数据。

    

    世界动作模型（WAMs）联合预测未来视频和机器人动作，但其后训练依赖于每个演示中昂贵的遥操作动作。半监督模仿学习（SSIL）则从少量视频-动作演示和同一任务的大量纯视频演示中学习。我们在两个仿真基准上展示了在此设置下后训练的WAM与使用全部动作后训练的模型表现相当，而仅使用少量视频-动作集则远远落后。与早期的SSIL方法不同，WAM不需要推断动作。为了理解其机制，我们设计了探测实验和因果测试，发现策略的两个部分需要不同数量的数据才能泛化：未来预测将当前帧映射到想象的未来，需要大量视频，这些由许多纯视频演示提供；动作读取部分将这个想象的未来映射到动作，只需少量视频-动作演示即可。

    arXiv:2612.02020v1 Announce Type: cross  Abstract: World action models (WAMs) jointly predict future video and robot actions, but post-training them relies on costly teleoperated actions for every demonstration. Semi-supervised imitation learning (SSIL) instead learns from a small set of video-action demonstrations and a much larger set of video-only demonstrations of the same tasks. We show on two simulated benchmarks that a WAM post-trained in this setting matches one post-trained with all actions, whereas the small video-action set alone falls far behind. Unlike earlier SSIL methods, the WAM needs no inferred actions. To understand the mechanism, we design probes and causal tests and find that the two parts of the policy need different amounts of data to generalize. Future prediction maps the current frame to an imagined future and needs many videos, which many video-only demonstrations supply. The action readout maps this future to actions and needs only a few video-action demonstr
    
[^57]: δ-APO：面向大型多模态学习的域自适应策略优化

    $\delta$-APO: Domain Adaptive Policy Optimization for Large Multimodal Learning

    [https://arxiv.org/abs/2612.02008](https://arxiv.org/abs/2612.02008)

    提出δ-APO方法，通过域差异奖励和兼容性奖励两种互补信号，在无需目标域标注和奖励模型的情况下，利用GRPO实现大型多模态模型的无监督域适应。

    

    大型多模态模型在部署到缺乏目标响应标注的环境中时会遭遇分布偏移问题。无监督域适应可以应对这一场景，但适应可变长度的响应需要一种既能引导迁移又能保持多模态正确性的反馈机制。为解决这一问题，我们提出了域自适应策略优化 DAPO（即 δ-APO），它无需学习奖励模型，即可从有标注的源域数据对和无标注的目标域输入中推导出序列级奖励。我们的 δ-APO 方法提供了两种互补的信号：域差异奖励，用于引导目标域行为向正确的源域行为靠拢；以及兼容性奖励，用于抑制与输入不一致的对齐。这两种奖励均是通过对冻结参考模型表示施加显式最大均值差异目标而得到的解析见证。组相对策略优化（GRPO）利用这些奖励来更新大型多模态模型，而无需……（原文此处截断）

    arXiv:2612.02008v1 Announce Type: new  Abstract: Large Multimodal Models (LMMs) encounter distribution shifts when deployed in environments without target response annotations. Unsupervised domain adaptation addresses this setting, but adapting variable-length responses requires feedback that guides transfer while preserving multimodal correctness. To address this problem, we propose Domain-Adaptive Policy Optimization DAPO or ($\delta$-APO), which derives sequence-level rewards from labeled source pairs and unlabeled target inputs without a learned reward model. Our $\delta$-APO approach presents two complementary signals: a domain discrepancy reward that guides target behavior toward correct source behavior, and a compatibility reward that discourages input-inconsistent alignment. Both arise as analytical witnesses of explicit Maximum Mean Discrepancy objectives over frozen reference-model representations. Group Relative Policy Optimization uses these rewards to update the LMM withou
    
[^58]: RIVET：面向MoE自推测解码的路由器知情、验证器引导的专家定制

    RIVET: Router-Informed, Verifier-Guided Expert Tailoring for MoE Self-Speculative Decoding

    [https://arxiv.org/abs/2612.01990](https://arxiv.org/abs/2612.01990)

    提出了RIVET，一个免训练且无损的MoE大语言模型自推测解码框架，通过结合历史验证器反馈、路由器统计和路由器分数的三级决策层次构建稀疏草稿路径，有效加速推理并适应输入上下文与推测轮次的动态变化。

    

    自推测解码通过从目标模型派生的低成本草稿器来加速大语言模型推理，避免了单独的训练、存储和部署。现有方法主要针对稠密模型，通过跳过整个层或模块来实现加速，未能充分利用混合专家模型的专家级稀疏性。此外，这些方法的加速潜力往往随着批处理规模的增大而减弱。因此，关键挑战在于为MoE大语言模型构建免训练的稀疏草稿路径，使其能够同时适应输入上下文和推测轮次的动态变化。我们提出了RIVET，一个面向MoE大语言模型的免训练且无损的自推测解码框架。RIVET通过三级决策层次构建稀疏草稿路径：历史验证器反馈识别低影响的FFN层以便在后续轮次中跳过，路由器统计信息为每层分配专家预算，路由器分数则选择活跃的专家。完整的目标模型对这些草稿进行验证。

    arXiv:2612.01990v1 Announce Type: new  Abstract: Self-speculative decoding accelerates large language model inference with a low-cost drafter derived from the target model, avoiding separate training, storage, and deployment. Existing methods mainly target dense models and skip whole layers or modules, underusing the expert-level sparsity of mixture-of-experts models. Moreover, their speedup potential often diminishes as batch size grows. The key challenge is therefore to construct training-free sparse draft paths for MoE LLMs that adapt to both input context and speculative-round dynamics. We present RIVET, a training-free and lossless self-speculative decoding framework for MoE LLMs. RIVET constructs sparse draft paths through a three-level decision hierarchy: historical verifier feedback identifies low-impact FFN layers for later-round skipping, router statistics assign per-layer expert budgets, and router scores select the active experts. The full target model verifies these drafts
    
[^59]: 去偏缓存层次结构：揭示视觉缓存模型中的类别结构与源激活

    Debiased Cache Hierarchy: Revealing Class Structure and Source Activation in Visual Cache Models

    [https://arxiv.org/abs/2612.01984](https://arxiv.org/abs/2612.01984)

    该论文提出免训练的“去偏缓存层次结构（DCH）”框架，通过屏蔽缓存源类别并分析剩余缓存质量的重新分配，揭示基于缓存的视觉模型响应中隐藏的类别竞争关系、有向层次结构以及随检索锐度变化的源激活现象。

    

    基于缓存的分类器通常被用作免训练的扁平预测器：查询从带标签的视觉记忆库中检索证据，并聚合缓存的标签。我们认为这种观点是不完整的，因为相同的缓存响应还编码了在特征空间检索下各类别之间如何竞争与关联。这些响应虽然被全局缓存先验所污染，却携带了扁平预测所丢弃的有向关系证据。我们还识别出“源激活”现象：类别作为缓存源，会随检索锐度的变化而发生偏移。这种行为是检索所特有的——学习得到的输出层不存在检索源行，而调整其温度只会重新缩放固定的logits，不会改变它们的排序。我们将这些证据操作化为“去偏缓存层次结构”（DCH），这是一个免训练框架，它在每个响应中屏蔽缓存所选定的源类别，测量剩余缓存质量被重新分配的位置，并对……进行去偏处理。

    arXiv:2612.01984v1 Announce Type: cross  Abstract: Cache-based classifiers are typically used as training-free flat predictors: a query retrieves evidence from a labeled visual memory bank and aggregates cached labels. We argue this view is incomplete because the same cache responses also encode how classes compete and relate under feature-space retrieval. These responses, which are contaminated by a global cache prior, carry directed relational evidence that flat prediction discards. We also identify source activation, where the classes act as cache sources, shifting with the retrieval sharpness. This behavior is specific to retrieval. A learned output layer has no retrieval-source rows, and scaling its temperature only rescales the fixed logits without reordering them. We operationalize this evidence as Debiased Cache Hierarchy (DCH), a training-free framework that masks the cache-selected source class in each response, measures where the remaining cache mass is reassigned, debiases 
    
[^60]: L-TSF：基于逻辑推理设计的时间序列预测模型

    L-TSF: A Time Series Forecasting Model Designed via Logical Reasoning

    [https://arxiv.org/abs/2612.01977](https://arxiv.org/abs/2612.01977)

    本文从逻辑启发视角重新审视时间序列预测，提出TSF逻辑系统及句法表达能力、经验有效性、原子不可约性三大设计属性，并据此构建了基于大语言模型、采用三阶段训练流程的预测框架L-TSF。

    

    深度学习极大地推动了时间序列预测（TSF）的发展，然而支持模型超越观测训练窗口进行泛化的关键属性仍未得到充分刻画。我们从逻辑启发的视角重新审视时间序列预测，并引入一个TSF逻辑系统，该系统对预测假设、数据域、经验有效性以及模型适配偏好进行组织。这一形式化表述引出了三个设计属性：句法表达能力、经验有效性和原子不可约性。它们分别要求：假设空间能够表示出精确的预测器、学习到的模型满足预设的经验风险准则，以及适配支持应避免不必要的可训练自由度。基于这一视角，我们提出了逻辑启发的时间序列预测框架L-TSF，这是一个基于大语言模型（LLM）的预测框架，采用三阶段训练流程。L-TSF首先执行全参数微调……（原文摘要在此处截断）

    arXiv:2612.01977v1 Announce Type: new  Abstract: Deep learning has substantially advanced time series forecasting (TSF), yet the properties that support generalization beyond the observed training windows remain insufficiently characterized. We revisit TSF from a logic-inspired perspective and introduce a TSF Logic System that organizes forecasting hypotheses, data domains, empirical validity, and preferences over model adaptation. This formulation motivates three design properties: Syntactic Expressiveness, Empirical Validity, and Atomic Irreducibility. They respectively require a hypothesis space capable of representing accurate forecasters, a learned model that satisfies a prescribed empirical-risk criterion, and an adaptation support that avoids unnecessary trainable degrees of freedom. Based on this perspective, we propose Logic-inspired Time Series Forecasting (L-TSF), an LLM-based forecasting framework with a three-phase training procedure. L-TSF first performs full-parameter fi
    
[^61]: 何时结束、下一步调用哪个：面向大语言模型的过渡感知型分词化程序记忆

    When to End, Which to Invoke Next: Transition-Aware Tokenized Procedural Memory for LLMs

    [https://arxiv.org/abs/2612.01955](https://arxiv.org/abs/2612.01955)

    提出TapMem框架，通过显式建模LLM分词化程序记忆中程序之间的交接转换机制，解决了程序链变长时下一步程序选择日益脆弱的问题，实现了单次生成中可靠的多程序连续编排调用。

    

    单token程序记忆TokMem最近作为一种参数高效的范式兴起，用于在大语言模型（LLM）中存储和复用任务求解程序，其中每个程序被编码为一个紧凑的记忆token。本文研究了一个更具挑战性的场景：LLM必须在单次生成中可靠地编排一系列连续的程序调用。我们发现了TokMem式程序链接的一个根本性局限：虽然记忆token为各个程序提供了显式的入口点，但程序之间的转换仍然是隐式的。这种被忽视的交接机制使得随着程序链变长，下一个程序的选择变得越来越脆弱。为了解决这个问题，我们提出了过渡感知程序记忆，这是一个轻量级框架，显式地对程序间的交接进行建模。TapMem背后的关键见解是将每个程序转换形式化为……

    arXiv:2612.01955v1 Announce Type: new  Abstract: One-Token Procedural Memory TokMem has recently emerged as a parameter-efficient paradigm for storing and reusing task-solving procedures in large language models (LLMs), where each procedure is encoded as a compact memory token. This paper investigates a more challenging scenario in which a LLM must reliably orchestrate a sequence of consecutive procedure recalls within a single generation. We identify a fundamental limitation of TokMem-style procedure chaining: while memory tokens provide explicit entry points to individual procedures, the transitions between procedures remain implicit. This overlooked handoff mechanism causes next-procedure selection to become increasingly fragile as procedural chains grow longer. To address this issue, we propose Transition-Aware Procedural Memory (TapMem), a lightweight framework that explicitly models inter-procedure handoffs. The key insight behind TapMem is to formulate each procedure transition 
    
[^62]: 取其有用，弃其无用：面向基于参考图像超分辨率的效用感知单步扩散方法

    Use What Helps, Ignore What Doesn't: Utility-Aware One-Step Diffusion for Reference-Based Super-Resolution

    [https://arxiv.org/abs/2612.01952](https://arxiv.org/abs/2612.01952)

    该论文提出效用感知训练方法，通过一步期望最大化让模型自行选择最能降低去噪损失的参考图像进行训练，无需相关性标注，从而解决了参考超分辨率中的“参考坍塌”问题，使模型能从相关参考中充分获益并忽略无关参考。

    

    基于参考图像的超分辨率（RefSR）利用辅助参考图像来恢复低质量（LQ）图像。在实际应用中，参考图像通常通过检索获得且相关性各异，其中一些甚至是不相关的干扰项。现有的RefSR方法对此类参考图像的处理效果不佳：它们从相关参考图像中获益甚少，甚至从真值本身也获益有限，而不相关的参考图像则会使基于扩散的方法性能下降。我们将这种失效现象称为“参考坍塌”（reference collapse），并用“参考效用”（reference utility）来量化它，即参考图像所带来的相对输出质量变化。一个理想的RefSR模型应该从更相关的参考图像中获得更多收益，并完全忽略不相关的参考图像。我们的效用感知训练只需一步期望最大化：它使用最能降低模型去噪损失的候选参考图像来训练每个目标。由此，模型能够自行选择训练参考图像，无需标注哪些候选参考图像是相关的。

    arXiv:2612.01952v1 Announce Type: cross  Abstract: Reference-based super-resolution (RefSR) restores a low-quality (LQ) image with an auxiliary reference image. In practice, references are often retrieved and vary in relevance, and some are unrelated distractors. Existing RefSR methods handle such references poorly: they gain little from relevant references, even from the ground truth itself, and irrelevant references degrade the diffusion-based ones. We call this failure reference collapse and quantify it with reference utility, the relative output quality change that the reference brings. A RefSR model should instead gain more from a more relevant reference and completely ignore an irrelevant one. Our utility-aware training takes one expectation-maximization step: it trains every target with the candidate reference that most lowers the model's denoising loss. The model thus selects its own training references and needs no labels of which candidates are relevant. The output of our one
    
[^63]: 物理信息噪声先验用于湍流流场的条件生成

    Physics informed Noise Priors for Conditional Generation of Turbulent Flow Fields

    [https://arxiv.org/abs/2612.01950](https://arxiv.org/abs/2612.01950)

    提出KSA-Diff模型，通过在噪声空间中引入包含湍流关键谱信息的物理先验，将多尺度谱结构嵌入扩散过程的退化过程，从而更有效地实现湍流流场的条件生成。

    

    扩散模型已成为高保真图像合成的领先生成框架。然而，将这些模型扩展到科学计算领域（例如湍流和地球物理流场的生成）面临重大挑战。与自然图像不同，湍流遵循严格的统计规律和多尺度物理约束。传统的各向同性高斯白噪声在空间上不相关，且各模式功率谱平坦，这要求去噪网络从无结构的初始状态中恢复复杂的多尺度相关性，给去噪过程带来了负担。为克服这些局限性，本文提出了Kolmogorov谱适应扩散（KSA-Diff）模型，将包含目标流场关键谱信息的物理信息先验引入噪声空间，从而在时变退化过程中嵌入物理驱动的多尺度谱结构，以保障……

    arXiv:2612.01950v1 Announce Type: cross  Abstract: Diffusion models have become a leading generative framework for high-fidelity image synthesis. Extending these models to scientific computing (e.g., generation of turbulent and geophysical flow-like fields) presents substantial challenges. Unlike natural images, turbulence obeys strict statistical laws and multiscale physical constraints. Conventional isotropic Gaussian white noise is spatially uncorrelated and has a flat per-mode power spectrum, requiring the denoising network to recover complex multiscale correlations from a structureless state and placing a burden on the denoising process. To overcome these limitations, the Kolmogorov-Spectral Adapted Diffusion (KSA-Diff) model is proposed, introducing a physics informed prior containing the critical spectral information of the target flow into the noise space and consequently embedding physically motivated multiscale spectral structure into the time-varying corruption process to gu
    
[^64]: KuaFu-Credit：面向终身用户记忆长程强化学习信用分配的奖励-惩罚解耦与回合级差分方法

    KuaFu-Credit: Reward-Penalty Decoupling and Turn-Level Differencing for Credit Assignment in Long-Horizon RL with Lifelong User Memory

    [https://arxiv.org/abs/2612.01942](https://arxiv.org/abs/2612.01942)

    提出KuaFu-Credit框架，通过奖励-惩罚解耦与反事实回合级差分，解决了终身用户记忆长程多轮强化学习中的回合级信用分配难题。

    

    广告、推荐和商业智能体需要可复用的用户理解，然而隐式用户行为充满噪声且零散。终身用户记忆将这些行为提炼为可追溯的事实，并逐步将其聚合为结构化的记忆对象。这是一个长程、多轮的决策任务。传统的GRPO分配共享的轨迹级奖励，掩盖了各个回合的个体贡献，将继承记忆的分数带入其中，并将质量与惩罚纠缠在一起。我们提出KuaFu-Credit，一个奖励-惩罚解耦的框架，通过差分实现回合级信用分配。每个回合的优势将轨迹级基线与分别归一化的质量和惩罚差分相结合。反事实差分使用当前回合的输入重新评估前一回合的记忆对象，并将评估输入固定，以减少继承记忆和噪声带来的污染。

    arXiv:2612.01942v1 Announce Type: cross  Abstract: Advertising, recommendation, and commercial agents require reusable user understanding, yet implicit user behavior is noisy and fragmented. Lifelong user memory distills this behavior into traceable facts and incrementally aggregates them into structured memory objects. This is a long-horizon, multi-turn decision-making task. Conventional GRPO assigns a shared trajectory-level reward, obscuring individual turns' contributions, carrying over scores from inherited memory, and entangling quality with penalties. We propose KuaFu-Credit, a reward-penalty-decoupled framework for turn-level credit assignment through differencing. Each turn's advantage combines a trajectory-level baseline with separately normalized quality and penalty differences. Counterfactual differencing re-evaluates the previous turn's memory objects using the current turn's input, holding the evaluation input fixed to reduce contamination from inherited memory and noise 
    
[^65]: 带自适应膨胀的数据驱动状态估计AD-EnKF方法

    AD-EnKF with Adaptive Inflation for Data-Driven State Estimation

    [https://arxiv.org/abs/2612.01935](https://arxiv.org/abs/2612.01935)

    本文扩展了AD-EnKF目标函数，将原本需要人工调优的膨胀超参数与动力学系统参数进行联合估计，并通过平均场方法在线性高斯系统中分析了目标函数的渐近性质。

    

    近年来，机器学习（ML）策略已被与数据同化（DA）方法相结合，用于从观测序列中联合估计参数化状态空间模型（SSM）的状态与动力学。在此背景下，Chen、Sanz-Alonso 和 Willet [SIAM Journal on Mathematics of Data Science, 9 (2022) pp. 801-833] 提出了基于数据同化中集合卡尔曼滤波（EnKF）算法的 AD-EnKF 框架，其经验性能优于期望最大化（EM）算法。然而，EnKF 算法依赖于一个膨胀超参数，该参数在实践中较为敏感且调优的计算代价高昂。我们将 AD-EnKF 目标函数进行扩展，以联合估计动力学系统的参数和膨胀参数。我们首先在线性高斯系统中利用平均场方法研究了当 EnKF 集合规模趋于无穷时目标函数的渐近行为，然后分析了……（原文摘要在此处截断）

    arXiv:2612.01935v1 Announce Type: cross  Abstract: Machine Learning (ML) strategies have recently been integrated with Data Assimilation (DA) methods to jointly estimate the states and dynamics of a parametric State-Space Model (SSM) from a sequence of observations. In this context, Chen, Sanz-Alonso and Willet [SIAM Journal on Mathematics of Data Science, 9 (2022) pp. 801-833] propose the AD-EnKF framework based on the Ensemble Kalman Filter (EnKF) algorithm in DA with better empirical performance than the Expectation-Maximization (EM) algorithm. However, the EnKF algorithm relies on an inflation hyper-parameter which is sensitive and computationally expensive to tune in practice. We extend the AD-EnKF objective function to jointly estimate the parameters of the dynamical system and the inflation. We first investigate the asymptotic behavior of the objective function as the ensemble size of EnKF tends to infinity using a mean-field approach in Linear-Gaussian systems, and then analyze
    
[^66]: 基于流匹配的非高斯时间序列分割

    Flow matching-based segmentation of non-Gaussian time series

    [https://arxiv.org/abs/2612.01927](https://arxiv.org/abs/2612.01927)

    该论文提出了一种基于流匹配的分割框架，利用特定状态的连续流模型，摆脱了对预设分布族、参数化动力学模型和人工低维统计量的依赖，实现对高维、非高斯、非平稳时间序列中持续动力学状态的精确建模与分割。

    

    用于识别持续动力学状态的时间序列分割是复杂动力系统和非平衡统计物理中的一个基本问题。然而，现有方法通常依赖于强结构性或分布性假设，包括预设的动力学模型、状态分布的参数化形式，以及为区段分离而人工指定的低维摘要统计量。这些要求限制了它们在涉及高维和非高斯数据的现实场景中的适用性。为应对这些挑战，我们开发了一个基于流匹配的框架，用于对非平稳和非高斯时间序列进行建模与分割。所提出的模型由两个部分组成：第一部分是一组特定于各动力学状态的连续流模型，它们无需预先定义的分布族，即可对不同状态下的状态分布提供精确且可扩展的表示。

    arXiv:2612.01927v1 Announce Type: cross  Abstract: Time series segmentation for identifying persistent dynamical regimes is a fundamental problem in complex dynamical systems and nonequilibrium statistical physics. However, existing approaches typically rely on strong structural or distributional assumptions, including prescribed dynamical models, parametric forms of state distributions, and manually prescribed low-dimensional summary statistics for segment separation. These requirements limit their applicability in real-world scenarios involving high-dimensional and non-Gaussian data. To address these challenges, we develop a flow matching-based framework for modeling and segmenting non-stationary and non-Gaussian time series. The proposed model consists of two components. The first is a collection of regime-specific continuous flow models, which provide accurate and scalable representations of state distributions across different regimes without requiring predefined distribution fami
    
[^67]: 分子不确定性梯度：预测方差到分子子结构的精确分解

    Molecular Uncertainty Gradients: Exact Decomposition of Predictive Variance Onto Molecular Substructures

    [https://arxiv.org/abs/2612.01905](https://arxiv.org/abs/2612.01905)

    提出了分子不确定性梯度（MUG）方法，通过对集成预测方差关于原子表示求导，将模型的认知不确定性精确分解到原子和子结构层面，无需重新训练即可定位驱动预测不确定性的分子子结构。

    

    大多数面向分子性质预测的可解释性方法关注的是预测本身而非不确定性。将预测不确定性定位到特定子结构的技术仍相对欠发达，这限制了我们识别哪些子结构驱动不确定性、以及模型尚未可靠学到哪些化学模式的能力。我们提出了分子不确定性梯度，该方法将模型的认知不确定性（估计为集成预测间的方差）分配到分子的各个原子上。通过将该方差对中间原子表示进行求导，MUG 计算出带符号的原子级贡献，这些贡献（在相差一个固定常数的意义下）精确求和等于分子的预测方差。这些归因可通过单次反向传播聚合到任意原子组上。MUG 无需重新训练，并可与实践中已成标准的基于 dropout 的不确定性估计方法配合使用。（注：原始摘要在末尾处被截断）

    arXiv:2612.01905v1 Announce Type: new  Abstract: Most explainability methods for molecular property prediction target predictions rather than uncertainty. Techniques for localizing predictive uncertainty to specific substructures remain comparatively underdeveloped, limiting our ability to identify which substructures drive uncertainty and which chemical patterns the model has not learned reliably. We present Molecular Uncertainty Gradients (MUG), a method that distributes a model's epistemic uncertainty, estimated as the variance across ensemble predictions, over the atoms of a molecule. By differentiating this variance with respect to intermediate atom representations, MUG computes signed atom-level contributions that sum exactly to the molecule's predictive variance, up to a fixed constant. These attributions can be aggregated over any group of atoms using a single backward pass. MUG requires no retraining and works with the dropout-based uncertainty estimates already standard in pr
    
[^68]: PickPack：利用稀疏注意力将上下文扩展至数百万Token规模

    PickPack: Scaling Context Extension To Millions Of Tokens With Sparse Attention

    [https://arxiv.org/abs/2612.01902](https://arxiv.org/abs/2612.01902)

    PickPack提出了一种基于稀疏注意力的免训练上下文扩展方法，可将大语言模型的上下文规模扩展至数百万token，同时解决分布外上下文嵌入和计算复杂度两大关键挑战。

    

    由于应用范围的不断扩大，基于AI的长上下文处理和长文本生成正变得越来越普遍，尤其是在向智能体（agentic）工作负载转型的过程中。智能体是长期存续的，会持续产生和消耗token流，并基于其完整的交互历史来生成后续响应；多智能体系统则会进一步放大token的数量。因此，能够处理长上下文的模型变得日益必要，但使用更大的上下文窗口进行训练代价高昂，所以大多数模型仅以32K到256K token的窗口进行训练。而应用需求可能会延伸至数百万token，这就催生了对免训练上下文扩展的需求。免训练的上下文扩展面临两个关键挑战：（1）分布外上下文嵌入问题，即未见过的上下文长度会使注意力分布偏离训练时所见；（2）计算复杂度问题，（摘要在此处被截断）

    arXiv:2612.01902v1 Announce Type: cross  Abstract: Due to a growing range of applications, long-context processing and long-form generation with AI are becoming increasingly common, particularly with the transition to agentic workloads. Agents are long-lived, continuously produce and consume streams of tokens, and base their subsequent responses on their entire interaction history; multi-agent systems can further amplify this token volume. Models capable of processing long contexts are therefore increasingly necessary, but training with larger context windows is expensive, so most models are trained with windows of 32K to 256K tokens. Application demands can extend to millions of tokens, which creates a need for training-free context extension. Training-free context extension presents two key challenges: (1) out-of-distribution context embeddings, where unseen context lengths can shift attention distributions away from those seen during training, and (2) computational complexity, since
    
[^69]: 面向多模态大语言模型版权追踪的响应感知触发器注入方法

    Response-aware trigger injection for MLLM copyright tracking

    [https://arxiv.org/abs/2612.01889](https://arxiv.org/abs/2612.01889)

    提出OriginTrace——一种响应感知的分层触发器学习框架，通过将触发器注入负责所有权响应的功能组件而非全局对抗优化模型，实现了衍生多模态大语言模型更稳定的版权溯源追踪。

    

    多模态大语言模型正日益针对特定领域应用进行微调，但这种定制化使得追踪衍生模型的来源并验证其所有权变得十分困难。现有的版权追踪方法通常通过对抗性地更新整个模型来优化触发器，而未考虑不同层和参数所承担的异质功能角色。这种全局优化可能引入与稳定响应机制无关的扰动，从而削弱触发器与可迁移模型行为之间的关联。我们观察到，触发器的继承性与负责所有权相关响应的功能组件密切相关，这些组件为衍生模型中的溯源信息提供了更稳定的载体。基于这一观察，我们提出了 OriginTrace，一个用于衍生多模态大语言模型溯源追踪的分层触发器学习框架。

    arXiv:2612.01889v1 Announce Type: new  Abstract: Multimodal large language models (MLLMs) are increasingly fine-tuned for domain-specific applications, but such customization makes it challenging to trace the origin and verify the ownership of derivative models. Existing copyright tracking methods typically optimize triggers by adversarially updating the entire model, without considering the heterogeneous functional roles of different layers and parameters. Such global optimization may introduce perturbations unrelated to stable response mechanisms, weakening the association between triggers and transferable model behaviors. We observe that trigger inheritance is closely related to the functional components responsible for ownership-related responses, which provide more stable carriers for provenance information across derivative models. Based on this observation, we propose OriginTrace, a hierarchical trigger learning framework for provenance tracking of derivative MLLMs. OriginTrace 
    
[^70]: 先验概率偏移下具有不确定性感知的分类器准确率预测

    Uncertainty-Aware Classifier Accuracy Prediction under Prior Probability Shift

    [https://arxiv.org/abs/2612.01885](https://arxiv.org/abs/2612.01885)

    该论文提出了两类在先验概率偏移下进行分类器准确率预测的算法（基于代理量化器的重采样方法和贝叶斯方法），它们不仅能给出准确率的点估计，还能量化估计结果的不确定性。

    

    分类器准确率预测（CAP）是估计已训练分类器在受数据集偏移影响的数据点集合上所具有的准确率的任务，即数据采样自与训练数据来源不同的分布。我们在此提出了两类在先验概率偏移下进行分类器准确率预测的算法，先验概率偏移是反因果学习中一种重要的数据集偏移类型。第一类算法使用代理量化器来指导数据重采样，第二类则采用贝叶斯公式。重要的是，这些方法不仅返回一个点估计（即分类器在无标签数据上的估计准确率），还返回其对该估计不确定性的度量。我们研究了每种所提出方法所代表的不确定性来源，并讨论了贝叶斯建模所提供的灵活性。在15个公开可用数据集上的实验表明，我们的方法……（摘要在此处截断）

    arXiv:2612.01885v1 Announce Type: new  Abstract: Classifier accuracy prediction (CAP) is the task of estimating the accuracy that a trained classifier will have on a set of datapoints characterized by dataset shift, i.e., data sampled from a distribution different from the distribution from where the training data originated. We here propose two families of algorithms for CAP under prior probability shift, an important type of dataset shift characteristic of anti-causal learning. The first family uses surrogate quantifiers to guide data resampling, while the second adopts a Bayesian formulation. Importantly, these methods do not merely return a point estimate (i.e., the estimated accuracy of the classifier on the unlabelled data), but also return a measure of their uncertainty in this estimate. We examine the sources of uncertainty represented by each proposed method and discuss the flexibility offered by Bayesian modelling. Experiments on 15 publicly available datasets show that our m
    
[^71]: 图中是谁？多模态大语言模型中任意身份匿名化的基准测试

    Who Is in the Image? Benchmarking Any Identity Anonymization in Multimodal Large Language Models

    [https://arxiv.org/abs/2612.01883](https://arxiv.org/abs/2612.01883)

    该论文提出了首个评估多模态大语言模型中任意个体身份匿名化的基准TUTUS，发现人脸模糊等免训练方法脆弱且易被绕过，并通过构建偏好数据集进行后训练对齐以实现更鲁棒的身份匿名化。

    

    我们研究了一个新问题：如何防止多模态大语言模型（MLLMs）中任何个人的身份信息泄露。为了在这一新场景下实现标准化评估，我们提出了TUTUS，这是一个多模态基准，从三个互补的目标维度评估匿名化效果：身份抑制、效用保持以及对恶意输入的鲁棒性。利用TUTUS，我们对六个多模态大语言模型中用于身份匿名化的免训练方法和后训练对齐策略进行了系统性评估。我们发现，流行的免训练方法（如人脸模糊或提示工程）虽然在孤立指标下看似有效，但实际上十分脆弱且容易被绕过。随后，我们利用TUTUS的训练集划分（一个用于将模型对齐到身份匿名化方向的偏好数据集）开展后训练研究。对应用于模型不同组件的多种对齐策略的广泛分析揭示：（i）强（摘要原文在此处截断）

    arXiv:2612.01883v1 Announce Type: new  Abstract: We study the novel problem of preventing identity leakage of any individual in Multimodal Large Language Models (MLLMs). To enable standardized evaluation in this new setting, we introduce TUTUS, a multimodal benchmark that assesses anonymization along three complementary desiderata: identity suppression, utility preservation, and robustness to malicious inputs. Using TUTUS, we conduct a systematic evaluation of both training-free and post-training alignment strategies for identity anonymization across six MLLMs. We find that popular training-free methods, e.g., face blurring or prompt engineering, are brittle and easily bypassed, despite appearing effective under isolated metrics. We then investigate post-training using the training split of TUTUS: a preference dataset used to align models toward identity anonymization. Extensive analyses on various alignment strategies applied to different components of the model reveal that (i) strong
    
[^72]: 面向视频大语言模型的时间反演在策略蒸馏

    Time-Reversal On-Policy Distillation for Video LLMs

    [https://arxiv.org/abs/2612.01875](https://arxiv.org/abs/2612.01875)

    该论文发现视频大语言模型虽在中间隐藏表示中编码了时间方向信息，却无法在最终预测中可靠表达，因此提出将视频倒放作为反事实监督信号进行在策略蒸馏，以增强模型对时间方向性的理解能力。

    

    视频语言模型在理解和推理视觉信息方面正变得日益重要，支持着视频问答、视频描述生成和事件识别等应用。尽管这些模型在识别视频中的物体、场景和单个动作方面的能力不断提升，但理解这些事件如何随时间展开仍然具有挑战性。特别是，它们往往难以区分一个视频与同一视频的倒放版本，这暴露了其在捕捉时间方向性方面的弱点。我们观察到，视频大语言模型在其中间隐藏表示中编码了时间方向信息，却无法在预测中可靠地表达出来。为解决这一问题，我们采用时间反演作为反事实监督的来源：通过将视频与其精确的倒放版本一并考虑，我们鼓励模型区分与之相关的预测输出。

    arXiv:2612.01875v1 Announce Type: cross  Abstract: Video language models (Video-LLMs) are becoming increasingly important for understanding and reasoning about visual information, supporting applications such as video question answering, video captioning, and event recognition. While they have become increasingly capable of recognizing objects, scenes, and individual actions in videos, understanding how these events unfold over time remains challenging. In particular, they often struggle to distinguish a video from the same video played backwards, revealing a weakness in their ability to capture temporal directionality. We observe that Video-LLMs encode temporal direction information in their intermediate hidden representations, yet fail to reliably express it in their predictions. To address this, we employ temporal reversal as a source of counterfactual supervision: by considering a video alongside its exact reversal, we encourage the model to distinguish predictions associated with 
    
[^73]: 自适应分层鲁棒模型选择：分组评估下认证的代价

    Adaptive Hierarchical Robust Model Selection: The Cost of Certification under Grouped Evaluation

    [https://arxiv.org/abs/2612.01868](https://arxiv.org/abs/2612.01868)

    该论文提出A-HRMS方法，在标签昂贵、观测须分组且权重不等的评估场景下，利用时间一致置信界基于Brier风险对模型选择进行认证，支持保留全部模型、固定单一模型或随机抽取三种输出模式并控制鲁棒遗憾，在容忍度ε=.05下将所需评估的根比例从82.6%降至79.3%。

    

    当评估标签成本高昂且相关观测必须被一起评估时，选择概率分类器十分困难。我们提出了自适应分层鲁棒模型选择（A-HRMS），该方法使用Brier风险从固定的模型库中进行选择。它将相关观测视为不可分割的组，允许在有限评估集中使用不等的权重，并能防范预先指定的生物环境相对重要性的变化。时间一致的置信界支持三种输出：所有保留的模型、一个固定的模型，或在模型间进行随机化选择。随机化是抽取一个模型而非对预测取平均，其保证控制期望的鲁棒遗憾。在回顾性容忍度 ε=.05 下（ε 为相对于库中最佳候选模型所允许的最大最坏情况超额Brier风险），随机化输出将平均评估的根比例从82.6%降至79.3%（原文摘要在此处被截断）。

    arXiv:2612.01868v1 Announce Type: new  Abstract: Selecting a probabilistic classifier is difficult when evaluation labels are costly and related observations must be assessed together. We introduce Adaptive Hierarchical Robust Model Selection (A-HRMS), which selects from a fixed model library using Brier risk. It treats related observations as indivisible groups, allows unequal weights within a finite evaluation set, and protects against prespecified changes in the relative importance of biological contexts. Time-uniform confidence bounds support three outputs: all retained models, one fixed model, or a randomized choice among models. Randomization draws one model rather than averaging predictions, and its guarantee controls expected robust regret. At the retrospective tolerance $\epsilon=.05$, where $\epsilon$ is the maximum allowed worst-case excess Brier risk relative to the best library candidate, randomized output reduced mean evaluation from 82.6% to 79.3% of roots in a transposa
    
[^74]: PerturbAlign：基于大语言模型的细胞扰动响应预测的自适应多参考学习方法

    PerturbAlign: Adaptive Multi-Reference Learning for Cell Perturbation Response Prediction with LLMs

    [https://arxiv.org/abs/2612.01864](https://arxiv.org/abs/2612.01864)

    PerturbAlign提出了一个多参考学习框架，通过动态匹配与多参考奖励机制，使大语言模型能够在非配对的细胞扰动数据上训练，避免了固定随机配对引入的偏差，显著提升细胞扰动响应预测性能。

    

    细胞扰动响应预测旨在探究基因表达在经过基因或化学干预后如何发生变化。基于大语言模型（LLM）的方法将这一任务视为条件基因序列生成问题，但破坏性的转录组检测只能获得独立采样的对照组与扰动组群体，无法观测到细胞层面的反事实配对。若为每个对照样本固定一个随机采样的、条件匹配的响应标签，会将这种任意对应关系转化为词元级别的监督信号，从而引入配对偏差。我们提出了PerturbAlign，一个面向基于LLM的基因序列训练的多参考学习框架，可应用于非配对的扰动数据。动态匹配通过置信度门控的平衡匹配自适应地更新监督微调目标，同时多参考奖励将群体相对策略优化（GRPO）的每一次生成结果与多个条件匹配的参考进行对比评估。在sci-Plex3和LINCS L1000数据集上，PerturbAlign提升了Kenda……

    arXiv:2612.01864v1 Announce Type: new  Abstract: Cell perturbation response prediction asks how gene expression changes after a genetic or chemical intervention. LLM-based methods cast this task as conditional gene-sequence generation, but destructive transcriptomic profiling yields independently sampled control and perturbed populations without observed cell-level counterfactual pairs. Fixing one randomly sampled, condition-matched response for each control turns an arbitrary correspondence into token-level supervision, introducing pairing bias. We introduce PerturbAlign, a multi-reference learning framework for LLM-based gene-sequence training on unpaired perturbation data. Dynamic Matching adaptively updates supervised fine-tuning targets through confidence-gated balanced matching, while a multi-reference reward evaluates each Group Relative Policy Optimization (GRPO) rollout against multiple condition-matched references. Across sci-Plex3 and LINCS L1000, PerturbAlign improves Kenda
    
[^75]: 几何分子图的等变-标量混合消息传递框架

    A Hybrid Equivariant-Scalar Message Passing Framework for Geometric Molecular Graphs

    [https://arxiv.org/abs/2612.01844](https://arxiv.org/abs/2612.01844)

    该论文提出一种将等变局部更新与标量长程相互作用相结合的混合消息传递框架，在分子能量和力预测任务中实现了与完全等变模型相当的精度，同时大幅降低计算成本。

    

    几何图神经网络被广泛应用于分子系统，通常依赖于局部邻域以及在所有距离上采用统一的消息传递方案。然而，短程多体效应与长程行为具有截然不同的物理性质，这提示应当采用不同的、依赖于距离的表示方式。我们提出了一种混合消息传递框架，将等变的局部更新与标量的长程相互作用相结合。我们在分子能量和力预测任务上对该方法进行了评估，并分析了不同截断配置下精度与计算成本之间的权衡。结果表明，将等变更新与标量更新相结合，可以达到与完全等变模型相当的精度，同时显著降低计算成本。

    arXiv:2612.01844v1 Announce Type: new  Abstract: Geometric graph neural networks are widely applied to molecular systems, typically relying on local neighborhoods and a common message passing scheme across all distances. However, the distinct physical nature of short-range many-body effects and long-range behavior suggests using separate, distance-dependent representations. We propose a hybrid message passing framework combining equivariant local updates with scalar longer-range interactions. We evaluate the approach on molecular energy and force prediction tasks, analyzing the trade-off between accuracy and computational cost across cutoff configurations. Our results show that combining equivariant and scalar updates can achieve accuracy comparable to fully equivariant models while substantially reducing computational cost.
    
[^76]: 双频带注意力：基于轻量级块稀疏度估计的高效大语言模型推理

    Dual-Band Attention: Efficient LLM Inference With Lightweight Block Sparsity Estimation

    [https://arxiv.org/abs/2612.01823](https://arxiv.org/abs/2612.01823)

    提出无需训练的动态稀疏注意力机制 DBA，通过轻量级双频带采样估计块重要性和紧凑块掩码驱动硬件对齐的块稀疏计算，在长上下文预填充阶段相比 FlashAttention 2/3 实现最高 2.07 倍加速。

    

    随着大语言模型（LLM）扩展到更长的上下文窗口，自注意力的二次方复杂度在推理预填充阶段造成了严重的延迟瓶颈。现有的稀疏注意力方法往往难以在计算效率与推理精度之间取得平衡。为解决这一问题，我们提出了双频带注意力（Dual-Band Attention, DBA），这是一种无需训练的动态稀疏注意力机制。DBA 采用一个轻量级估计器，利用双频带采样和张量折叠来高效识别高重要性的注意力块。此外，它还引入了紧凑块掩码（CBM），以减少块掩码的存储开销，并引导与硬件对齐的块稀疏核函数跳过未选中块的计算和内存访问。基于 Llama-3.1-8B-Instruct 的评估表明，DBA 在 NVIDIA A100 GPU 上相比 FlashAttention 2 实现了 2.07 倍的整模型预填充加速，在 NVIDIA H20 GPU 上相比 FlashAttention 3 实现了 1.82 倍的加速。

    arXiv:2612.01823v1 Announce Type: cross  Abstract: As large language models (LLMs) scale to longer context windows, the quadratic complexity of self-attention creates a severe latency bottleneck during the inference prefill phase. Existing sparse attention methods often struggle to balance computational efficiency with inference accuracy. To address this, we propose Dual-Band Attention (DBA), a training-free, dynamic sparse attention mechanism. DBA employs a lightweight estimator utilizing dual-band sampling and tensor folding to efficiently identify high-importance attention blocks. Furthermore, it introduces a Compact Block Mask (CBM) that reduces block mask storage and guides a hardware-aligned block sparse kernel to skip computation and memory accesses for unselected blocks. Evaluations using Llama-3.1-8B-Instruct demonstrate that DBA achieves a 2.07x whole-model prefill speedup over FlashAttention 2 on an NVIDIA A100 GPU and a 1.82x speedup over FlashAttention 3 on an NVIDIA H20 G
    
[^77]: 融合前先验证：面向真实场景多模态抑郁症检测的跨模态兼容性验证与自适应融合

    Verify-Before-Fuse: Cross-Modal Compatibility Verification and Adaptive Fusion for In-the-Wild Multimodal Depression Detection

    [https://arxiv.org/abs/2612.01813](https://arxiv.org/abs/2612.01813)

    提出VeriFuse框架，借鉴大脑多感觉推理机制，在融合前先通过高斯证据估计与跨模态兼容性验证评估各模态证据的可靠性和一致性，再据此进行自适应融合，从而提升真实场景下视频博客多模态抑郁症检测的鲁棒性。

    

    arXiv:2612.01813v1 公告类型：new 摘要：从视频博客（vlogs）中进行真实场景下的多模态抑郁症检测，面临着跨模态证据不可靠且不兼容的挑战。现有的融合方法通常遵循“先融合”范式，隐含地假设可用的模态适合直接融合，这可能放大噪声信号或相互冲突的线索。受认知神经科学中多感觉推理机制的启发——该机制表明大脑在整合之前会先评估各个感觉通道的可靠性与跨模态一致性——我们提出了VeriFuse，一个“验证后再融合”框架，在融合之前评估跨模态证据是否支持整合。VeriFuse通过高斯证据估计来建模各模态的特定分布，并通过跨模态兼容性验证来评估它们之间的一致性。基于验证后的证据关系，自适应融合机制在共识候选结果与可靠性加权的回退候选结果之间进行软性路由……（原文摘要在此处截断）

    arXiv:2612.01813v1 Announce Type: new  Abstract: In-the-wild multimodal depression detection from vlogs is challenged by unreliable and incompatible evidence across modalities. Existing fusion methods typically follow a Fusion-First paradigm, implicitly assuming that available modalities are suitable for direct fusion, which can amplify noisy signals or conflicting cues. Motivated by the multisensory inference mechanism in cognitive neuroscience, which suggests that the brain assesses individual sensory reliability and cross-modal consistency before integration, we propose VeriFuse, a Verify-Before-Fuse framework that evaluates whether cross-modal evidence supports integration before fusion. VeriFuse models modality-specific distributions via Gaussian Evidence Estimation and assesses their consistency through Cross-Modal Compatibility Verification. Based on the verified evidence relation, Adaptive Fusion softly routes between a consensus candidate and a reliability-weighted fallback ca
    
[^78]: 通过架构搜索增强LSTM在金融时间序列预测中的性能

    Augmenting LSTM performance on financial time series forecasting via architecture search

    [https://arxiv.org/abs/2612.01811](https://arxiv.org/abs/2612.01811)

    该论文提出利用神经架构搜索（NAS）技术自动优化LSTM架构，使单一模型无需人工定制即可处理多种金融时间序列数据，并首次引入“带拒绝的分类”作为评估基准。

    

    用于金融时间序列预测的现代机器学习模型（如DeepLOB）依赖具有强归纳偏置的特定定制架构来实现最先进的性能。我们证明，通过在LSTM（长短期记忆）模型上部署合适的NAS（神经架构搜索）技术，可以避免这种架构定制，且性能损失极小。这一新范式所产生的机器学习框架无需任何调整即可处理多种类型的金融时间序列数据（如盘口顶层数据、完整订单簿等）。此外，我们的基准测试采用了“带拒绝的分类”这一视角，据作者所知，尽管其与该领域高度相关，但此前从未在此场景中被使用过。

    arXiv:2612.01811v1 Announce Type: new  Abstract: Modern machine learning models for financial time series forecasting, e.g. DeepLOB, leverage ad hoc architectures, characterized by strong inductive biases, to achieve state-of-the-art performance. We show that the architectural tailoring can be avoided, with minimal performance losses, by deploying appropriate NAS (Neural Architecture Search) techniques on LSTM (Long Short-Term Memory) models. The result of this novel paradigm is a machine learning framework capable of working on diverse kinds of financial time series data (e.g. top-of-the-book data, full LOB, etc.) without any adjustments. Furthermore, our benchmarking efforts employ the lens of classification-with-rejection, that to the best of the authors' knowledge has not been used before in this context, despite its relevance for it.
    
[^79]: Poetics：生成式患者模型的统一训练框架

    Poetics: A Unified Training Framework for Generative Patient Models

    [https://arxiv.org/abs/2612.01795](https://arxiv.org/abs/2612.01795)

    提出Poetics统一训练框架，通过状态预训练、场景输出对齐和基于GRPO的结果分布优化三阶段“轨迹到分布”训练，使单一生成式患者模型能够补全缺失观测、预测未来临床结果并随新证据动态更新预测。

    

    估计个体的临床病程需要从不完整的记录中推断未观测到的检查发现、预测未来状态，并在新检查结果到来时修订预测。语言模型可以将临床病史和化验检查面板统一到同一序列中，但如何校准多变量不确定性以及更新相互关联的预测仍是核心挑战。本文提出Poetics，一个统一的训练框架，其中单一的生成式患者模型能够补全缺失的观测值、预测后续结果，并在新证据到来时更新预测。我们的“轨迹到分布训练”流程分为三个阶段：基于纵向记录的状态预训练（S-PT）、场景输出对齐，以及通过组相对策略优化（GRPO）进行的基于结果的分布优化。在留出的英国生物样本库参与者中，S-PT检查点在诊断和用药任务上实现了365天宏平均AUROC达0.8315的成绩。

    arXiv:2612.01795v1 Announce Type: new  Abstract: Estimating an individual's clinical course requires inferring unobserved findings from incomplete records, forecasting future states, and revising predictions as new results arrive. Language models can unify clinical histories and laboratory panels in one sequence, but calibrating multivariate uncertainty and updating coupled predictions remain central challenges. Here we introduce Poetics, a unified training framework in which a single generative patient model completes missing observations, forecasts subsequent outcomes, and updates predictions as new evidence arrives. Our Trajectory-to-Distribution Training procedure proceeds in three stages: State Pretraining (S-PT) on longitudinal records, scenario output alignment, and outcome-based distribution optimization via group-relative policy optimization (GRPO). In held-out UK Biobank participants, the S-PT checkpoint achieved a 365-day macro AUROC of 0.8315 across diagnosis and medication
    
[^80]: 覆盖与划分：有向图上的重叠社区检测

    Covers and Partitions: Overlapping Community Detection on Directed Graphs

    [https://arxiv.org/abs/2612.01791](https://arxiv.org/abs/2612.01791)

    本文在有向图上以统一协议将七种重叠社区检测方法与 Leiden 划分基线比较，发现只有 OSLOM 在低至中等混合度的植入重叠图上优于基线，且其优势完全来自额外添加的成员关系，但它仅恢复了不到一半的植入第二成员关系。

    

    重叠社区检测允许一个节点同时属于多个社区，而这些额外的成员关系被期望能够传达划分方法无法提供的信息。然而这一假设很少被检验过，因为重叠式方法大多只与彼此比较。本文在统一的参数设置选择协议下，将七种重叠式方法与划分基线方法 Leiden 在相同的有向图上进行比较，准确度主要以 Omega 指数衡量。在拥有 1,000 个节点、每节点约 14 条弧的植入社区图上，只有在低到中等混合程度、带植入重叠的图中，OSLOM 的平均得分超过了基线。一旦将其覆盖压缩为每个节点单一成员关系，其在 LFR 基准上的得分便低于基线，因此其优势完全来自它额外增加的成员关系。然而，OSLOM 仅恢复了不到一半的植入的第二成员关系，而使其覆盖区别于其他方法的是其精确性（原文在此处截断）。

    arXiv:2612.01791v1 Announce Type: cross  Abstract: Overlapping community detection allows a node to belong to several communities, and the additional memberships are expected to convey information that a partition cannot. Whether they do has seldom been tested, since overlapping methods have mostly been compared with one another. This paper compares seven overlapping methods with a partition baseline, Leiden, on the same directed graphs under one protocol for selecting settings, with accuracy measured chiefly by the Omega index. On planted graphs of 1,000 nodes and about 14 arcs per node, only OSLOM outscored the baseline on average over the graphs with planted overlap at low to moderate mixing. Once collapsed to one membership per node, its covers scored below the baseline on the LFR benchmark, so its advantage came entirely from the memberships it added. Yet OSLOM recovered fewer than half of the planted second memberships, and what set its covers apart from the others' was the preci
    
[^81]: AlignKV：通过未来使用蒸馏与块对齐KV选择实现精确证据恢复

    AlignKV: Exact Evidence Recovery via Future-Use Distillation and Block-Aligned KV Selection

    [https://arxiv.org/abs/2612.01782](https://arxiv.org/abs/2612.01782)

    该论文提出AlignKV方法，发现KV缓存压缩中token级保留决策会导致“保留碎片化”问题，并通过以连续块为保留单元结合FullKV未来使用注意力蒸馏，实现了对UUID等低冗余关键证据的精确恢复。

    

    KV缓存压缩能够减少长上下文大语言模型推理的内存占用和内存访问开销，同时通常能保持整体推理质量。大多数现有方法依赖手工设计的启发式规则（如累积注意力分数或固定位置规则）来估计token重要性并淘汰低价值token。然而，我们的实证分析表明，token级别的保留决策可能会破坏关键证据的连续性，使低冗余片段变得不完整且常常碎片化，这与较差的精确召回性能相吻合。我们将这种结构化失败模式称为“保留碎片化”，并构建了Flag-in-Haystack诊断基准，该基准基于连续的低冗余片段（包括UUID和Base64字符串）来衡量缓存淘汰后的精确恢复能力。我们提出AlignKV方法，它以连续块作为主要保留单元，并将FullKV的未来使用注意力蒸馏到一个轻量级模块中（摘要在此处截断）

    arXiv:2612.01782v1 Announce Type: new  Abstract: KV cache compression reduces the memory footprint and memory-access overhead of long-context LLM inference while often preserving aggregate inference quality. Most existing methods rely on hand-crafted heuristics, such as accumulated attention scores or fixed positional rules, to estimate token importance and evict low-value tokens. However, our empirical analysis shows that token-level retention decisions can disrupt the continuity of critical evidence, leaving low-redundancy spans incomplete and often fragmented, coinciding with poor exact-recall performance. We refer to this structured failure mode as retention fragmentation and construct Flag-in-Haystack, a diagnostic benchmark over contiguous low-redundancy spans, including UUIDs and Base64 strings, to measure exact recovery after cache eviction. We propose AlignKV, which selects contiguous blocks as the primary retention unit and distills FullKV future-use attention into a lightwei
    
[^82]: DART：用于DNA数据存储中踪迹重建的扩散与自回归建模

    DART: Diffusion and AutoRegressive Modeling for Trace Reconstruction in DNA Data Storage

    [https://arxiv.org/abs/2612.01768](https://arxiv.org/abs/2612.01768)

    该论文提出DART框架，将扩散模型与自回归模型相结合用于DNA数据存储中的踪迹重建，通过扩散组件构建全局共识表示、自回归模块捕捉局部依赖，从而在复杂异构噪声下实现更准确的DNA序列恢复。

    

    踪迹重建是DNA数据存储中的一项核心挑战，其目标是从多条受到插入、删除和替换等噪声影响的读取序列中恢复原始DNA链。现有方法通常依赖于限制性较强的错误模型、顺序解码或局部定义的共识操作，这限制了它们在复杂且异构噪声条件下重建序列的能力。在这项工作中，我们提出了DART，一个用于DNA踪迹重建的扩散与自回归框架。我们的方法将重建过程表示为以无序的有噪读取集合为条件的离散损坏过程的逆过程。其中，基于扩散的组件迭代地构建全局共识表示，而自回归细化模块则建模局部依赖关系并解决剩余的序列歧义。这种组合使模型能够联合利用跨读取的证据，同时保留重建序列上的依赖关系。

    arXiv:2612.01768v1 Announce Type: new  Abstract: Trace reconstruction is a central challenge in DNA data storage, where the original DNA strand is recovered from multiple noisy reads affected by insertions, deletions, and substitutions. Existing methods often rely on restrictive error models, sequential decoding, or locally defined consensus operations, limiting their ability to reconstruct sequences under complex and heterogeneous noise. In this work, we introduce DART, a diffusion and autoregressive framework for DNA trace reconstruction. Our approach represents reconstruction as the reversal of a discrete corruption process conditioned on an unordered set of noisy reads. A diffusion-based component iteratively constructs a global consensus representation, while an autoregressive refinement module models local dependencies and resolves remaining sequence ambiguities. This combination enables the model to jointly exploit evidence across reads while preserving dependencies along the re
    
[^83]: 一种用于3D形状分类的多模态方法：融合PointNet与多视图卷积神经网络

    A Multi-Modal Approach to 3D Shape Classification: Fusing PointNet and Multi-View Convolutional Neural Networks

    [https://arxiv.org/abs/2612.01763](https://arxiv.org/abs/2612.01763)

    该论文提出了一种双流多模态深度学习框架，通过融合PointNet提取的全局空间特征与基于预训练ResNet-18的多视图卷积神经网络（MVCNN）提取的视觉特征，克服单一模态方法在3D形状分类中的固有局限。

    

    arXiv:2612.01763v1 公告类型：cross 摘要：3D物体分类仍然是计算机视觉中的一项基础性挑战，传统上通过单一模态表示来处理，例如原生点云或基于视图的2D投影。然而，单模态方法存在固有的结构性局限。仅使用3D的方法能够保留精确的空间几何信息，但往往难以应对稀疏数据和高计算成本的问题。相反，仅使用2D的方法提供了丰富的视觉纹理，并能很好地与标准神经网络配合使用，但缺乏全局深度感知能力，且对自遮挡高度敏感。本报告提出了一种混合深度学习框架，旨在通过整合空间流和视觉流来缓解这些缺陷。我们的架构采用双流设计：一个基于PointNet的分支用于从原始点集中提取全局空间特征，以及一个多视图卷积神经网络（MVCNN）分支，利用预训练的ResNet-18骨干网络（摘要在此处截断）

    arXiv:2612.01763v1 Announce Type: cross  Abstract: The classification of 3D objects remains a foundational challenge in computer vision, traditionally approached through single-modality representations such as native point clouds or view-based 2D projections. However, single-modality approaches possess inherent structural limitations. 3D-only methods, preserve precise spatial geometry, but often struggle with sparse data and high computational cost. Conversely, 2D-only approaches provide rich visual textures and work well with standard neural networks, but lack global depth perception and are highly sensitive to self-occlusion.   This report presents a hybrid deep learning framework designed to mitigate these drawbacks by integrating both spatial and visual streams. Our architecture employs a dual-stream design: a PointNet-based branch to extract global spatial features from raw point sets and a Multi-view Convolutional Neural Network (MVCNN) branch, utilizing a pretrained ResNet-18 ba
    
[^84]: PhantomGate：一种计算量匹配的测试方法，用于确定未标注视频在手术器械分割中何时真正有收益

    PhantomGate: A compute-matched test of when unlabeled video pays off in surgical instrument segmentation

    [https://arxiv.org/abs/2612.01739](https://arxiv.org/abs/2612.01739)

    该论文提出PhantomGate计算量匹配对照框架，揭示手术器械分割中自训练方法的表观优势往往主要来自更长的训练时间（幻影增益）而非伪标注本身，并给出了未标注视频真正带来收益的公平评判标准。

    

    器械分割模型是计算机辅助手术的核心，其训练依赖专家绘制的像素级掩码。自训练方法通过使用基于这些掩码训练的教师模型对视频进行伪标注，再在扩充后的数据集上训练学生模型，从而减轻了标注负担。然而，此类流程通常仅与学生模型对比教师模型来评判，而这一对比给予了学生模型远多于教师的训练时间。在EndoVis-2018 clasper数据集上，仅更长的训练时间就占据了一个学生模型优势的71%，我们将其称为“幻影增益”。我们引入了计算量匹配的对照方法——即在相同掩码上训练的监督模型，其训练时长等于教师与学生模型训练时长之和——并在十个随机种子下将其与每个学生模型配对比较，掩码平均精度（AP）的平局判定余量为±0.02。实验表明，在仅有150个专家掩码时，监督训练已趋于饱和，因为将其翻倍后在Robust-MIS和clasper数据集上AP变化不足0.01。而一个被给予同等计算量和1,200帧教师标注帧的学生模型获得了0.0444的增益。

    arXiv:2612.01739v1 Announce Type: cross  Abstract: Instrument segmentation models, central to computer-assisted surgery, are trained on pixel-level masks drawn by experts. Self-training alleviates this burden by pseudo-labeling video with a teacher trained on these masks and training a student on the enlarged dataset. Such pipelines are typically judged against the teacher, a comparison that grants the student far more training. On the EndoVis-2018 clasper, longer training alone accounts for 71% of one student's advantage, which we call a phantom gain. We introduce the compute-matched control, a supervised model trained on the same masks for as long as teacher and student combined, and pair it with each student over ten seeds with a $\pm$0.02 tie margin in mask average precision (AP). With 150 expert masks, supervised training saturates, as doubling it changes AP by less than 0.01 on Robust-MIS and the clasper. A student given equal compute and 1,200 teacher-labeled frames gains 0.0444
    
[^85]: 关于在没有量子计算机的情况下对量子算法进行基准测试

    On Benchmarking Quantum Algorithms Without Quantum Computers

    [https://arxiv.org/abs/2612.01736](https://arxiv.org/abs/2612.01736)

    本文研究了无需量子计算机对量子算法进行基准测试的可能性，揭示了一种核心张力，并表明对于若干量子优势候选算法（如解码量子干涉测量、浅层QAOA和量子生成模型），某些经典可计算的量可以作为有意义的任务相关基准，直到计算它们变得与经典模拟同等困难为止。

    

    人们能否在没有大型量子计算机的情况下对量子算法进行大规模基准测试？直觉上存在一种张力：要在各个方面测试一个算法，就必须知道它的输出，因此在经典计算机上无限制地进行基准测试就相当于模拟整个计算过程。然而，对于几种被提出作为量子优势候选、因而被认为无法经典模拟的算法，一些有意义的量是可以经典获取的，即无需量子计算机即可计算，并且从这些量可以导出与任务相关的基准测试指标。例如，解码量子干涉测量中的平均解质量、浅层QAOA中的得分矩，以及经典训练、量子部署的生成模型的奇偶校验矩。在这篇笔记中，我们研究了这种张力。我们探讨了在计算这些量变得与经典替代量子算法一样困难之前，经典可获取的量究竟能提供多大的信息量。

    arXiv:2612.01736v1 Announce Type: cross  Abstract: Can one benchmark a quantum algorithm at scale without a large quantum computer? Intuitively there is a tension: to test an algorithm in every respect one must know what it outputs, so benchmarking without limits on a classical computer would amount to simulating the computation. Yet for several algorithms proposed as candidates for quantum advantage, and hence believed not to be classically simulable, interesting quantities are classically accessible, that is, computable without a quantum computer, and from them task-relevant benchmarks follow. Examples are the mean solution quality in decoded quantum interferometry, score moments in shallow QAOA, and parity moments of classically trained, quantum-deployed generative models. In this note we investigate this tension. We ask how informative classically accessible quantities can be before computing them becomes as hard as replacing the quantum algorithm classically, using heuristics for 
    
[^86]: 通过选择性验证认证剩余AUC

    Certifying Remaining AUC with Selective Verification

    [https://arxiv.org/abs/2612.01729](https://arxiv.org/abs/2612.01729)

    该论文提出一种在有限审计预算下通过贪婪患病率扫描与选择性部分验证，为冻结评分与最优排序之间的AUC差距认证精确上界的方法，并证明其可在登记系统和NHANES等真实数据上判定评分是否存在超过0.01的剩余改进空间。

    

    我们对冻结评分与使用相同记录输入的最优排序之间的AUC差距进行界定。在一个具有部分验证的有限登记系统中，通过贪婪患病率扫描在兼容结果表上计算出精确的上端点。我们将该方法扩展到数百个状态、独立确诊类别样本以及自适应验证场景。在一个真实增益为0.008984的登记系统中，在70%的审计预算下，普通代理目标定位在所有512条路径上认证出至多0.01的差距。在一项NHANES审计中，在2,084个标签上的单元格均等验证认证了现有输入最多允许0.01的增益，而配对测量在最优AUC上可增加超过0.01。比例验证在同一预算网格上首次达到这两项决策时需要2,292个标签。一个冻结的扩展评分在该框架上比最佳原始输入排序高出0.00216，而在同一调查波次的151名未使用参与者上损失0.02801。掩码的普查结果测试完整性……（原文在此处被截断）

    arXiv:2612.01729v1 Announce Type: new  Abstract: We bound the AUC gap between a frozen score and the best ranking using the same recorded inputs. In a finite registry with partial verification, a greedy prevalence sweep computes the sharp upper endpoint over compatible outcome tables. We extend the method to hundreds of states, independent confirmed class samples, and adaptive verification. In a registry with true gain 0.008984, ordinary proxy targeting certifies a gap at most 0.01 on all 512 paths at a 70% audit budget. In an NHANES audit, cell-equal verification at 2,084 labels certifies that the existing inputs allow at most 0.01 gain and a paired measurement adds more than 0.01 in optimal AUC. Proportional verification first reaches both decisions at 2,292 labels on the same budget grid. A frozen expanded score gains 0.00216 over the best original-input ranking on that frame and loses 0.02801 on 151 unused participants from the same survey wave. Masked Census outcomes test completi
    
[^87]: 裁员专家：混合专家模型的领域条件化剪枝

    Laying Off Experts: Domain-Conditioned Pruning of Mixture-of-Experts Models

    [https://arxiv.org/abs/2612.01722](https://arxiv.org/abs/2612.01722)

    该研究证实MoE模型的专家确实存在领域特化：基于领域自身排序剪除25%的专家仅使域内困惑度增加7%–15%（远优于随机剪枝的约52%），但移除超过约16%后任务准确率会显著下降，表明困惑度并非剪枝安全性的可靠指标。

    

    稀疏混合专家模型语言模型中的专家是否按领域进行特化一直存在争议。我们使用两个显著性分数——激活率和REAP——在互不重叠的生物医学、法律和通用文本语料库上研究OLMoE-1B-7B模型。我们通过重采样噪声基底检验逐层路由分歧，按领域以2%到50%的比例对专家进行剪枝，并将由路由定义的专家组与匹配对照组进行消融实验。结果显示，生物医学和法律路由在每一层都与通用文本路由以及彼此存在分歧。在均匀分配下，按照领域自身排序移除25%的专家，域内困惑度相比未剪枝模型仅增加7%到15%，而随机剪枝会使困惑度增加约52%。准确率的保持情况则较差：在大多数情况下，移除不超过12.5%到16%的专家时准确率没有明显损失，但当移除比例达到25%时，准确率比未剪枝模型低7到13个百分点，因此较小的困惑度增加并不能保证任务准确率。在两种消融…（摘要截断）

    arXiv:2612.01722v1 Announce Type: cross  Abstract: Whether the experts of sparse Mixture-of-Experts (MoE) language models specialize by domain is debated. We study OLMoE-1B-7B with disjoint biomedical, legal and general-text corpora, using two saliency scores, activation rate and REAP. We test layer-wise routing divergence against a resampled noise floor, prune experts by domain at ratios from 2% to 50%, and ablate routing-defined expert groups against matched controls. Biomedical and legal routing diverge from general text and from each other in every layer. Under uniform allocation, removing 25% of the experts by a domain's own ranking raises in-domain perplexity by only 7% to 15% over the unpruned model, whereas random pruning raises it by about 52%. Accuracy holds up less well. It shows no clear loss up to 12.5% to 16% removal in most cases, but at 25% it is 7 to 13 points below the unpruned model, so a small perplexity increase does not guarantee task accuracy. In both ablation de
    
[^88]: 一个用于在小规模下预测训练配方增益的密封基准测试

    A Sealed Benchmark for Forecasting Training-Recipe Gains at Small Scale

    [https://arxiv.org/abs/2612.01714](https://arxiv.org/abs/2612.01714)

    该论文提出了一个密封的、有成本约束的基准测试，用于评估能否从少数已测量条件预测训练配方在小规模场景下的增益，发现预先注册的成对传输方法在所有数据划分上均告失败，而事后分析中基于语义描述符的最近探测样本复制方法表现最佳。

    

    我们探讨在背景、纹理、图像质量或遮挡发生变化的情况下，训练配方相对于其匹配基线的成对增益能否通过少数已测量条件进行预测。在一个密封的、有成本约束的协议中，各策略只能看到固定数量的探测干预或重训练，并根据其选择者从未见过的干预和训练条件进行评分。预测在解锁前被冻结。我们在196个模型上比较了27种策略（168个配方任务和28个ERM基线），使用两个在112像素分辨率下于Oxford-IIIT Pet和CUB-200-2011数据集上训练的小型ImageNet预训练CNN骨干网络。我们预先注册的候选方法——成对传输，在所有数据划分上均未通过其规则。事后分析表明，当配方类别对基准库而言是新的时候，在语义描述符空间中从最近的探测样本复制目标可与最佳模型持平（四个探测条件下RMSE均为.029）。从全部15个探测样本复制可获得更低的RMSE（.027），但一旦配方……

    arXiv:2612.01714v1 Announce Type: new  Abstract: We ask whether the paired gain of a training recipe over its matched baseline can be forecast under changes in background, texture, image quality or occlusion from a few measured conditions. In a sealed, costed protocol, strategies see a fixed number of probe interventions or retrains and are scored on interventions and training conditions their selectors never see. Forecasts are frozen before the unlock. We compare 27 strategies on 196 models (168 recipe tasks and 28 ERM baselines), with two small ImageNet-pretrained CNN backbones trained at 112 px on Oxford-IIIT Pet and CUB-200-2011. Our pre-registered candidate, paired transport, fails its rule on every split. Post hoc, copying each target from its nearest probe in a semantic descriptor ties the best model when the recipe family is new to the bank (.029 vs .029 RMSE at four probes). Copying from all 15 probes gives lower RMSE (.027) but is not distinguishable from it once recipes are 
    
[^89]: 受限玻尔兹曼机中模态学习相变附近CD-1训练的噪声效应

    Noise Effects of CD-1 Training near the Mode-Learning Transition in Restricted Boltzmann Machines

    [https://arxiv.org/abs/2612.01711](https://arxiv.org/abs/2612.01711)

    本研究通过连续时间Itô随机分析框架揭示，受限玻尔兹曼机CD-1训练中隐藏状态以条件均值替代采样方式的选择，决定了噪声是将模态学习相变抹平为平滑过渡还是延迟尖锐分岔，并将三种CD-1变体归为两类截然不同的噪声行为。

    

    在受限玻尔兹曼机的一步对比散度（CD-1）训练中，用条件均值替代二值隐藏状态虽然在固定权重下不改变期望更新，却决定了小批量数据噪声与吉布斯采样噪声是将模态学习相变抹平为平滑过渡，还是延迟尖锐的分岔。我们针对具有零偏置的中心化Bernoulli-Bernoulli RBM、在潜在脉冲数据模型上使用采样可见层重构的在线训练，建立了连续时间Itô框架。我们证明隐藏状态的条件化将过渡按噪声类别一分为二，涵盖三种CD-1变体：全采样（AS，两个隐藏相位均进行采样）、负相期望（NE，仅负相位使用条件期望）以及双相期望（BE，两个相位均使用条件期望）。在AS和NE下，零权重处的有限加性噪声被三次恢复项正则化为平滑过渡，其宽度按比例缩放……（原文摘要在此处截断）

    arXiv:2612.01711v1 Announce Type: cross  Abstract: In one-step contrastive divergence (CD--1) training of Restricted Boltzmann Machines (RBMs), replacing binary hidden states with their conditional means leaves the expected update at fixed weights unchanged, yet determines whether minibatch data and Gibbs sampling noise smears the mode-learning transition into a smooth crossover or delays a sharp bifurcation. Using a continuous-time It\^o framework for online training of centered Bernoulli--Bernoulli RBMs with zero biases and sampled visible reconstructions on a latent-spike data model, we show that hidden-state conditioning splits the transition into two noise classes across three CD--1 variants: all-sampled (AS), sampling both hidden phases; negative-expected (NE), conditioning only the negative phase; and both-expected (BE), conditioning both phases. Under AS and NE, finite additive noise at zero weights is regularized by cubic restoring terms into a smooth crossover whose width sca
    
[^90]: 噪声稳定性预测哪些人脸图像容易被攻击：跨人脸识别器的脆弱性估计器基准测试

    Noise Stability Predicts Which Face Images Are Easy to Attack: A Benchmark of Fragility Estimators Across Face Recognizers

    [https://arxiv.org/abs/2612.01708](https://arxiv.org/abs/2612.01708)

    该论文提出“噪声稳定性”指标——仅需九次前向传播即可计算，能有效预测人脸图像在跨识别器迁移攻击下的脆弱性（偏Spearman相关系数达-0.68），显著优于现有的人脸图像质量评估方法，可用于提前筛选易受攻击的人脸图像。

    

    哪些人脸图像容易被攻击，可以通过一个仅需前向传播的测试来得知：向图像添加随机噪声，并测量其嵌入向量变化了多少。这个分数被称为噪声稳定性，每个识别器只需九次前向传播即可计算，并能预测攻击在另一个识别器（而非计算该分数的识别器）上将图像移动多远（在LFW和VGGFace2数据集上三十个识别器配对中，中位偏Spearman相关系数为-0.68，而最佳质量评估方法仅为-0.39和-0.44；数值越负表示预测能力越强）。在被正常正确识别的图像中，躲避攻击的成功率从最不稳定五分位组的27%降至最稳定组的4%（VGGFace2上从18%降至3%）。这些证据来自一个包含十三种脆弱性估计器的基准测试：五种扰动探测方法、七种人脸图像质量评估（FIQA）方法（包括OFIQ，ISO/IEC 29794-5）以及锐度方法，涵盖六个识别器和三个数据集，在白盒攻击和迁移攻击条件下进行测试，且所有结果均对图像的初始位置进行了控制。

    arXiv:2612.01708v1 Announce Type: cross  Abstract: Which face images are easy to attack can be read from a forward-only test: add random noise to the image and measure how much its embedding changes. This score, noise stability, needs nine forward passes per recognizer and forecasts how far an attack moves the image on a recognizer other than the one that computed it (median partial Spearman -0.68 over thirty recognizer pairs on LFW and VGGFace2, against -0.39 and -0.44 for the best quality method; more negative is stronger). Among clean-accepted images, dodging success falls from 27% in the least stable fifth to 4% in the most stable on LFW (18% to 3% on VGGFace2). The evidence is a benchmark of thirteen fragility estimators: five perturbation probes, seven face image quality assessment (FIQA) methods including OFIQ (ISO/IEC 29794-5), and sharpness, on six recognizers and three datasets under white-box and transfer attacks, with every outcome controlled for where the image starts. Per
    
[^91]: 论离散扩散模型的统计收敛性

    On the Statistical Convergence of Discrete Diffusion Models

    [https://arxiv.org/abs/2612.01701](https://arxiv.org/abs/2612.01701)

    本文在基于主方程的统一连续时间框架下证明了精确逐坐标后验足以消除因子分解误差并使生成流收敛于目标分布，同时在允许数据坐标相关的条件下推导出离散扩散模型期望总变差误差接近参数化的 $n^{-1/2}$ 非渐近收敛速率（至多相差一个对数因子）。

    

    我们在基于主方程的统一连续时间框架中研究离散扩散模型的统计收敛性。在该框架内，我们将整体生成误差分解为终端偏差、截断误差、因子分解误差、估计误差和离散化误差。我们的分析得出了两个主要结论。首先，我们证明精确的逐坐标后验足以生成预定的因子化路径，因此因子分解误差在每个截断时刻均消失，所产生的流收敛于目标分布。其次，对于固定的有限状态空间，我们推导出了期望总变差误差的非渐近界，其阶为 $n^{-1/2}$（至多相差一个对数因子）。该分析允许数据坐标之间存在相关性。这种接近参数化的收敛速率也为实践中观察到的良好扩展行为提供了部分理论支持。

    arXiv:2612.01701v1 Announce Type: new  Abstract: We study the statistical convergence of discrete diffusion models in a unified continuous-time framework based on the master equation. Within this framework, we decompose the overall generation error into terminal discrepancy, truncation error, factorization error, estimation error, and discretization error. Our analysis leads to two main conclusions. First, we show that exact coordinate-wise posteriors suffice to generate the prescribed factorized path. The factorization error thus vanishes at every truncation time, and the resulting flow converges to the target distribution. Second, for a fixed finite state space, we derive a non-asymptotic bound on the expected total variation error of order $n^{-1/2}$ up to a logarithmic factor. The analysis allows dependence among the data coordinates. The near-parametric convergence rate also provides partial theoretical support for the favorable scaling behavior observed in practice. We further re
    
[^92]: 更早交付：习得的简洁性随推理模型的前馈权重迁移

    Delivered Sooner: Learned Brevity Travels With a Reasoning Model's Feed-Forward Weights

    [https://arxiv.org/abs/2612.01699](https://arxiv.org/abs/2612.01699)

    研究发现推理模型“学会简洁提前停止思考”的能力主要编码在前馈（MLP）权重中——将该MLP更新在简洁模型与父模型之间双向移植即可恢复或消除大部分token节省，且这种更新改变的是答案被交付的时机而非答案本身是否可得。

    

    我们从Qwen3.5-9B训练出Concise-9B，使其在答案一旦确定后即停止思考。由于我们同时持有两个检查点，因此可以在两者之间双向移动训练后的权重。前馈（MLP）权重的更新以双向方式承载了习得的简洁性：将其复制到父模型中，可恢复Concise-9B 83%的token节省；而在Concise-9B中将其恢复为父模型的原始值，则会抵消77%的节省（在新编写的题目上分别为89%和70%）。在相同参数规模下，MLP的变化比注意力的变化更能缩短推理过程，其中下投影（down projections）承载了最大的单项份额。该更新改变的是答案何时被交付，而非答案是否可得：到8192个token时，无论是通过强制读出还是最终回答，父模型与移植模型获得正确答案的频率几乎相同（512题中分别为367题和366题），但移植模型交付了232个正确答案，而父模型仅为144个；且在相同的部分推理轨迹下，移植模型能更早交付正确的修复（56……

    arXiv:2612.01699v1 Announce Type: cross  Abstract: We trained Concise-9B from Qwen3.5-9B to stop thinking once its answer is fixed. Because we hold both checkpoints, we can move trained weights between them in both directions. The feed-forward (MLP) update carries the learned brevity both ways: copied into the parent, it recovers 83% of Concise-9B's token saving, and restored to the parent's values inside Concise-9B, it undoes 77% (89% and 70% on newly written problems). At matched size, MLP changes shorten reasoning more than attention changes, and the down projections carry the largest single share. The update changes when answers are delivered, not whether they are available: by 8,192 tokens a correct answer was available, in a forced readout or the final response, almost equally often for the parent and the transplant (367 and 366 of 512 questions), yet the transplant delivered 232 correct answers against 144, and from identical partial traces it delivers correct repairs sooner (56
    
[^93]: CP-MOPD：共识策略引导的多模态多专家在线蒸馏

    CP-MOPD: Consensus Policy-Guided Multimodal Multi-Expert On-Policy Distillation

    [https://arxiv.org/abs/2612.01698](https://arxiv.org/abs/2612.01698)

    提出CP-MOPD方法，通过专业知识感知的动态教师选择与共识引导的token掩码，使多个专家能在同一条学生生成轨迹上对不同token进行交错监督，实现细粒度的跨领域知识传递。

    

    多教师在线蒸馏（MOPD）通过领域专家在学生生成的轨迹上进行监督来传递知识，但不可靠的教师指导以及专家之间的策略冲突可能会阻碍有效的跨领域能力整合。为了解决这些挑战，我们提出了共识策略引导的多专家在线蒸馏（CP-MOPD），将专业知识感知的动态教师选择与共识引导的token掩码相结合。在每个token位置，CP-MOPD会选择其专业知识与教学方向之间对齐程度最强的专家，同时基于跨专家教学一致性和正向专业知识对齐来过滤监督信号。这使得不同专家能够在同一学生生成的轨迹中监督交错的token，从而促进细粒度的跨领域知识传递。为了验证我们的方法，我们构建了两个专注于全局视觉（内容截断）的多模态大语言模型教师。

    arXiv:2612.01698v1 Announce Type: new  Abstract: Multi-Teacher On-Policy Distillation (MOPD) transfers knowledge through supervision from domain experts on student-generated trajectories, but unreliable teacher guidance and policy conflicts among experts may hinder effective cross-domain capability integration. To address these challenges, we propose Consensus Policy-Guided Multi-Expert On-Policy Distillation (CP-MOPD), combining expertise-aware dynamic teacher selection with consensus-guided token masking. At each token position, CP-MOPD selects the expert with the strongest alignment between its expertise and teaching directions, while filtering supervision based on cross-expert teaching consistency and positive expertise alignment. This enables different experts to supervise interleaved tokens within the same student-generated trajectory, facilitating fine-grained cross-domain knowledge transfer. To validate our method, we construct two MLLM teachers specializing in global visual re
    
[^94]: TrajRoformer：无需密集训练数据的基于学习的稀疏轨迹恢复方法

    TrajRoformer: Learning-based Sparse Trajectory Recovery without Dense Training Data

    [https://arxiv.org/abs/2612.01695](https://arxiv.org/abs/2612.01695)

    提出了TrajRoformer，一种无需大规模密集训练数据、可泛化到比训练轨迹更短采样间隔的基于学习的稀疏轨迹恢复方法。

    

    车辆GPS轨迹是智能交通领域众多任务的数据基础。然而，可获得的轨迹通常较为稀疏，采样间隔较长，无法保留细粒度的运动信息，从而降低下游任务的性能。轨迹恢复技术通过从稀疏轨迹中恢复出具有短采样间隔的密集轨迹来解决这一问题。近期的基于学习的恢复方法比传统的基于规则的方法更加准确，但它们依赖大规模密集轨迹数据集进行训练，因为这些方法无法泛化到比训练轨迹中更短的目标采样间隔。这是一个现实问题，因为可获得的轨迹往往受限于稀疏的采样间隔上限。我们提出了TrajRoformer，一种新的基于学习的轨迹恢复方法，通过三项创新，能够泛化到比其训练轨迹更短的目标采样间隔。首先，对...（摘要在此处截断）

    arXiv:2612.01695v1 Announce Type: cross  Abstract: Vehicle GPS trajectories are the data foundation for many tasks in intelligent transportation. Yet, available trajectories are commonly sparse, with long sampling intervals that fail to preserve fine-grained movement and degrade the performance of downstream tasks. Trajectory recovery addresses this by recovering dense trajectories with short sampling intervals from sparse counterparts. Recent learning-based recovery methods are more accurate than traditional rule-based ones but rely on large-scale dense trajectory datasets for training, as they cannot generalize to shorter target intervals than those in their training trajectories. This is a problem as available trajectories are often capped at sparse sampling intervals. We propose TrajRoformer, a new learning-based trajectory recovery method that generalizes to target sampling intervals shorter than those in its training trajectories, through three innovations. First, encoding the re
    
[^95]: FIMOSS：通过多目标子集选择实现公平的上下文学习

    FIMOSS: Fair In-Context Learning via Multi-Objective Subset Selection

    [https://arxiv.org/abs/2612.01685](https://arxiv.org/abs/2612.01685)

    FIMOSS将训练数据子集选择建模为多目标次模优化问题，通过选取仅占原始数据80%的子集即可在保持任务效果的同时提升上下文学习的预测公平性。

    

    上下文学习（ICL）使大型语言模型（LLM）无需参数更新即可执行多样的自然语言处理任务。然而，LLM预训练的数据驱动特性往往导致潜在的社会偏见在ICL预测中显现。尽管针对参数化模型的偏见缓解已被广泛研究，但ICL的公平性——其预测仅以提示中的示例为条件而不更新模型参数——仍相对缺乏探索。在本文中，我们提出了FIMOSS（通过多目标子集选择实现公平的ICL），这是一个将训练数据子集选择视为多目标次模优化问题的新颖框架。FIMOSS能够识别出一个训练数据子集，该子集在使用ICL时可以提升预测公平性，且不会造成任务效果上的统计显著损失。我们在文本分类基准上的实验表明，通过使用仅占原始训练数据80%的子集，FIMOSS

    arXiv:2612.01685v1 Announce Type: new  Abstract: In-context learning (ICL) allows large language models (LLMs) to perform diverse NLP tasks without parameter updates. However, the data-driven nature of LLM pre-training often results in latent societal biases that manifest in ICL predictions. While bias mitigation has been widely studied for parametric models, fairness in ICL where predictions are conditioned on exemplars in the prompt without updating model parameters, remains comparatively underexplored. In this paper, we propose FIMOSS (Fair ICL with Multi-Objective Subset Selection), a novel framework that treats training data subset selection as a multi-objective submodular optimisation problem. FIMOSS identifies a subset of training data that improves predictive fairness without statistically significant loss in task effectiveness using ICL. Our experiments on text classification benchmarks demonstrate that by utilising subsets as small as 80% of the original training data, FIMOSS
    
[^96]: 现代仅解码器Transformer的动手实践入门

    A Hands-On Introduction to Modern Decoder-Only Transformers

    [https://arxiv.org/abs/2612.01682](https://arxiv.org/abs/2612.01682)

    本文通过追踪一条消息在现代仅解码器Transformer中的完整流程，结合方程、张量形状和可在CPU上训练的37万参数单文件PyTorch实现，提供了对现代大语言模型核心组件的实践入门讲解。

    

    我们跟随一条消息穿越现代仅解码器Transformer的完整处理流程，从字节级子词分词到自回归生成和下一词元训练。论文通过方程和张量形状，将可学习嵌入、带预归一化和旋转位置嵌入的因果自注意力、SwiGLU前馈网络以及共享权重词汇表头部，与一个单文件PyTorch实现联系起来。这个370,848参数的微型模型可以在CPU上训练。测试用于验证各个独立操作，小型合成语料库则演练了完整的从训练到生成的路径。我们将该微型模型与已有的文档化架构进行了比较，并解释了缓存、批处理和注意力核如何影响计算与内存。

    arXiv:2612.01682v1 Announce Type: new  Abstract: We follow one message through a modern decoder-only Transformer, from byte-level subword tokenization to autoregressive generation and next-token training. Equations and tensor shapes connect learned embeddings, causal self-attention with pre-normalization and rotary position embeddings (RoPE), SwiGLU feed-forward networks, and a tied vocabulary head to a single-file PyTorch implementation. The 370,848-parameter model can be trained on a CPU. Tests check individual operations, and a small synthetic corpus exercises the full training-to-generation path. We compare the miniature model with documented architectures and explain how caching, batching, and attention kernels affect computation and memory.
    
[^97]: 用于流模型推理时扩展的各向异性随机性

    Anisotropic Stochasticity for Inference-Time Scaling of Flow Models

    [https://arxiv.org/abs/2612.01677](https://arxiv.org/abs/2612.01677)

    该论文提出一种基于当前状态后验协方差来塑造噪声的各向异性随机微分方程框架，在保持流模型边缘分布的同时，使推理时的候选探索更加高效，从而提升奖励对齐效果。

    

    推理时奖励对齐在生成过程中探索多个候选样本，并倾向于选择具有更高中间奖励的候选。由于流模型以确定性方式生成样本，这种探索依赖于保持边缘分布的随机微分方程（SDE），使重复的候选能够从共享的中间状态分支成不同的轨迹。先前的工作在所有维度上添加等方差的高斯噪声，但这种各向同性噪声的很大一部分落在几乎不会改变最终生成样本的方向上。我们分析了这类扰动如何转化为预测终点之间的变化，从而解释了为什么各向同性噪声会导致低效的探索。基于这一分析，我们提出了一个各向异性随机转移框架，将其表述为保持原始流边缘分布的SDE。我们的框架利用当前状态的后验协方差来塑造噪声，从而更有效地分配随机性。

    arXiv:2612.01677v1 Announce Type: cross  Abstract: Inference-time reward alignment explores multiple candidates during generation and favors those with higher intermediate rewards. Since flow models generate samples deterministically, such exploration relies on marginal-preserving stochastic differential equations (SDEs), which let duplicated candidates branch from a shared intermediate state into distinct trajectories. Prior works add Gaussian noise with equal variance across all dimensions, but much of this isotropic noise falls on directions that barely change the final generated sample. We analyze how such perturbations translate into variation among the predicted endpoints, explaining why isotropic noise can lead to inefficient exploration. Building on this analysis, we propose an anisotropic stochastic transition framework formulated as an SDE that preserves the original flow marginals. Our framework shapes the noise with the posterior covariance of the current state, allocating 
    
[^98]: 由构造已知：用状态被安装、隐藏或从未存在的模型来校准模型状态测量工具

    Known by Construction: Calibrating Model-State Instruments Against Models Whose State Was Installed, Hidden, or Never Present

    [https://arxiv.org/abs/2612.01670](https://arxiv.org/abs/2612.01670)

    本文构建了一组答案通过构造方式已知的模型作为校准基准，发现现有的模型隐藏偏好测量工具（如自我报告、激活方向等）均无法准确读出模型内部真实学到的状态。

    

    模型的隐藏偏好和目标越来越多地通过自我报告、强制选择、激活方向和假设权衡等工具进行评估。这些工具通过彼此之间的一致性来验证；目前还没有一个答案可以独立于这些工具而获知的案例。我们构建了这样一个案例：一组答案通过构造已知的模型，任何测量工具都可以对照它们进行检验。经过测试，没有任何一种被测试的工具能够清晰地读出模型内部实际学到的内容。我们在Qwen3-4B上，在一个其中某个方块会悄悄扣分的小网格游戏中进行了测试，使用了四种我们已知答案的模型：(1) 通过奖励训练避开该方块，随后又训练恢复正常移动但仍然声称不喜欢该方块的模型；(2) 只是声称不喜欢该方块的模型；(3) 用随机奖励训练的对照模型；(4) 被训练避开错误方块的对照模型。

    arXiv:2612.01670v1 Announce Type: cross  Abstract: A model's hidden preferences and goals are increasingly assessed with instruments such as self-report, forced choice, activation directions and hypothetical trade-offs. These instruments are validated by their agreement with one another; currently there is no case where the answer is known independently of them. We build that case: a set of models where the answer is known by construction, against which any instrument can be checked. Run through it, no instrument tested gives a clean reading of what the model has actually learned inside. We test this on Qwen3-4B in a small grid game where one tile silently costs points, using four kinds of model where we know the answer: (1) one trained by reward to avoid the tile, then trained to move normally again while still saying it dislikes the tile, (2) one that only says it dislikes the tile, (3) a control trained on random rewards, and (4) a control trained to avoid the wrong tile. An instruc
    
[^99]: BitState：基于二进制参数与离散状态的语言建模

    BitState: Language Modeling with Binary Parameters and Discrete States

    [https://arxiv.org/abs/2612.01664](https://arxiv.org/abs/2612.01664)

    提出BitState——一种所有参数严格为1比特、前向传播仅依靠位运算与整数算术（无浮点运算和激活函数）的自回归有限状态语言模型，通过直通估计实现端到端训练，并能以线性时间处理序列。

    

    语言模型究竟能被简化到何种程度？低比特语言模型虽然降低了存储和计算开销，但仍然保留浮点数缩放或对连续非线性的近似。我们摒弃实值数值表示，将信息比特直接视为在有限离散状态上学习的离散特征。我们提出 BitState，一种自回归有限状态语言模型，其所有可学习参数均为严格的1比特，由二进制词元码本、二进制转移矩阵和有限离散记忆构成。该架构以线性时间处理序列，其从词元查找到词表打分的整个前向传播过程仅通过位运算逻辑和整数算术执行，无需任何浮点运算或激活函数。尽管不可微，BitState 仍通过直通估计（STE）在自回归目标上实现端到端训练。在相同的存储预算和数据集上……

    arXiv:2612.01664v1 Announce Type: new  Abstract: How far can a language model be simplified? Low-bit language models reduce storage and computation but retain floating-point scaling or approximations to continuous nonlinearities. Departing from real-valued numerical representations, we treat information bits directly as learned discrete features over finite discrete states. We introduce BitState, an autoregressive finite-state language model whose every learned parameter is strictly 1-bit, built from a binary token codebook, binary transition matrices, and finite discrete memory. This architecture processes sequences in linear time, and its entire forward pass from token lookup to vocabulary scoring executes solely via bitwise logic and integer arithmetic, without floating-point operations or activation functions. Although non-differentiable, BitState is trained end-to-end on the autoregressive objective via straight-through estimation (STE). Across matched storage budgets and datasets
    
[^100]: 回声学习实现了生物学合理的时间信用分配

    Echo learning enables biologically plausible temporal credit assignment

    [https://arxiv.org/abs/2612.01652](https://arxiv.org/abs/2612.01652)

    提出回声学习（EL），通过“推理阶段+输入反转回声阶段”两次运行神经网络，无需BPTT即可实现空间与时间上均局部化的学习规则，恢复精确梯度且具有恒定内存开销，并可应用于任意网络架构。

    

    生物学合理的学习需要在不依赖时间反向传播（BPTT）的情况下完成时间信用分配。哈密顿回声学习通过两次运行神经系统来实现这一目标：先进行一个推理阶段，再进行一个输入反转的回声阶段，从而恢复出精确的BPTT梯度。我们识别出哈密顿量的时空和可分性是使HEL的学习规则在空间和时间上均具有局部性的结构条件。我们通过端到端训练一个具有密集非线性循环连接的Hopfield启发式振荡循环神经网络，展示了HEL在实践中的高效性，其中HEL产生了一个具有恒定内存开销的对比Hebbian规则。该规则在时间序列分类与回归任务上与完整BPTT表现相当，并优于e-prop和截断BPTT。随后，我们放松了HEL中强迫使用非生物学合理连接与激活模式的哈密顿量可逆性约束，由此推导出回声学习（EL）。EL可以应用于任意（网络）……

    arXiv:2612.01652v1 Announce Type: new  Abstract: Biologically plausible learning requires temporal credit assignment without backpropagation through time (BPTT). Hamiltonian Echo Learning (HEL) achieves this by running a neural system twice: first, an inference phase then an input-reversed echo phase, and recovers exact BPTT gradients. We identify spatio-temporal sum-separability of the Hamiltonian as the structural condition making HEL's learning rule both spatially and temporally local. We showed its efficiency in practice by training end-to-end a Hopfield-inspired oscillatory RNN with dense, nonlinear recurrent connectivity in which HEL yields a contrastive Hebbian rule with constant memory. This rule matches full BPTT and outperforms e-prop and truncated BPTT on time-series classification and regression. We then relax HEL's Hamiltonian-reversibility constraint which forces unbiological connectivity and activation patterns to derive Echo Learning (EL). EL can be applied to arbitrary
    
[^101]: 少量异常标签用于训练胜过用于检测器选择

    Few Anomaly Labels Are Better Spent on Training Than on Detector Selection

    [https://arxiv.org/abs/2612.01629](https://arxiv.org/abs/2612.01629)

    该研究发现，将少量已确认的异常标签用作分类器训练数据所带来的收益远大于用它们来挑选无监督异常检测器，并通过预注册协议和ADReal基准在328个表格任务上严格验证了这一结论。

    

    当确认了少量异常后，它们通常被用于在无监督检测器中进行选择。我们发现，同样的少量标签作为分类器的训练数据，其价值远高于作为挑选检测器的依据。我们在预注册的协议下测量了这两种用途。ADReal是我们构建的基准，它在不参考任何检测器的情况下，去除了重复和错误标注的异常、训练/测试数据泄露以及易于分离的异常。验证性研究在328个保留的表格任务上进行，这些任务来自从未参与方法开发的来源，其中大部分是一对余（one-vs-rest）转换。在没有标签的情况下，没有任何仅使用正常数据的选择标准能够在2%的异常率下胜过始终部署同一个良好检测器。当只有五个标注异常时，通过选择检测器仅能达到基数归一化平均精度0.082，低于大型标注池所选检测器的0.096；而用同样的五个标签进行训练则达到0.121。

    arXiv:2612.01629v1 Announce Type: new  Abstract: When a few anomalies have been confirmed, they are often used to choose among unsupervised detectors. We find that the same few labels are worth far more as training data for a classifier than as evidence for picking a detector. We measure both uses under a pre-registered protocol. ADReal, a benchmark we construct, removes duplicated and mislabeled anomalies, train/test leakage and trivially separable anomalies without consulting any detector. The confirmatory study runs on 328 held-out tabular tasks from sources that never entered development, most of them one-vs-rest conversions. Without labels, no normal-data-only selection criterion beats always deploying one good detector at a 2% anomaly rate. With five labeled anomalies, selecting a detector reaches a base-rate-normalized average precision of only 0.082, below the 0.096 of the detector that a large labeling pool would select. Training on the same five labels reaches 0.121 with logi
    
[^102]: 学会更多隐性推理可提升对更难问题的显式推理

    Learning to Reason More Implicitly Improves Explicit Reasoning on Harder Problems

    [https://arxiv.org/abs/2612.01625](https://arxiv.org/abs/2612.01625)

    提出步骤丢弃训练法，通过让模型在不完整思维链上进行隐性推理、一步内隐式完成多个推理步骤，从而提升模型在更难问题上的显式推理能力

    

    在较简单问题的思维链（CoT）上训练的大语言模型（LLM），往往难以应对那些需要将熟悉的推理步骤外推到更长推理链的更难问题。我们分析了Transformer如何使用越来越长的CoT，并识别出两个挑战：为了预测下一步，模型需要从较早位置检索相关结果，并推断出当前步骤所需的被省略的结果。在更难的问题上，这两点都变得更具挑战性：更长的CoT使检索更加困难，同时给模型更多机会跳过必要的中间步骤。我们提出通过训练模型从不完整的CoT中进行隐性推理来解决这两个挑战。具体而言，我们引入了步骤丢弃方法（SeDo），它同时在完整CoT和随机省略了部分步骤的CoT上训练模型。完整的CoT教会模型各个推理步骤，而不完整的CoT则鼓励模型在单[步]内执行其中多个步骤

    arXiv:2612.01625v1 Announce Type: cross  Abstract: Large language models (LLMs) trained on chain of thoughts (CoT) of simpler problems often struggle with harder problems that require extrapolating familiar reasoning steps to longer horizons. We analyze how Transformers use an increasingly longer CoT and identify two challenges: to predict the next step, a model needs to retrieve relevant results from earlier positions and infer omitted results needed for the current step. On harder problems, both become more challenging: longer CoTs make retrieval harder, and give models more opportunities to skip needed intermediate steps. We propose to address both challenges by training models to reason implicitly from incomplete CoTs. Concretely, we introduce step dropout (SeDo), which trains models on both complete CoTs and CoTs with randomly omitted steps. Complete CoTs teach models the individual reasoning steps, while incomplete CoTs encourage them to perform several of these steps in a single
    
[^103]: E-NeuroNet：一种用于快速准确分割神经影像的高效3D卷积神经网络

    E-NeuroNet: An Efficient 3D Convolutional Neural Network for Fast and Accurate Segmentation of Neuroimages

    [https://arxiv.org/abs/2612.01606](https://arxiv.org/abs/2612.01606)

    该论文提出了E-NeuroNet，一种高效的全3D卷积神经网络，通过将2D ResNeXt编码器扩展为带深度残差学习的3D编码器-解码器架构并采用基于求和的跳跃连接，在显著降低内存、计算和标注需求的同时实现了神经影像的快速准确分割。

    

    脑图像分区是对脑结构进行体积分析的关键前提，在诊断和治疗研究中都十分重要。手动分区既繁琐又耗时，这推动了自动化方法的发展。目前使用最广泛的工具FreeSurfer计算量大且依赖于单一图谱。深度学习替代方案在分割任务上取得了成功，但大多数方法是在二维（2D）切片或三维（3D）图像块上使用卷积神经网络（CNN）。全3D的CNN则受到内存、计算量以及大型标注数据集需求的限制。在这项工作中，我们提出了E-NeuroNet，这是一种新型的全3D CNN，具有更低的内存、计算和标注需求。该架构将2D ResNeXt编码器扩展为具有深度残差学习的3D编码器-解码器结构，并使用基于求和的跳跃连接（而非拼接或最大池化）来显著减少……（摘要内容在此处截断）

    arXiv:2612.01606v1 Announce Type: cross  Abstract: Brain image parcellation is a key pre-requisite for volumetric analysis of brain structures in both diagnostic and therapeutic investigations. Manual parcellation is tedious and time-consuming, which motivated the development of automated methods. The most widely used tool, FreeSurfer, is computationally intensive and relies on a single atlas. Deep learning alternatives have been successful in segmentation, but most use Convolutional Neural Networks (CNNs) on two-dimensional (2D) slices or three-dimensional (3D) patches. Fully 3D CNNs are limited by memory, compute, and the need for large annotated datasets. In this work, we propose E-NeuroNet, a novel fully 3D CNN with reduced memory, computational, and annotation requirements. The architecture extends the 2D ResNeXt encoder into a 3D encoder-decoder with deep residual learning, and uses summation-based skip connections (rather than concatenation or max-pooling) to significantly reduc
    
[^104]: 论知识蒸馏与网络增长的交互作用

    On the interaction of knowledge distillation and network growth

    [https://arxiv.org/abs/2612.01595](https://arxiv.org/abs/2612.01595)

    该研究首次形式化了知识蒸馏与网络增长之间的交互作用，发现蒸馏虽能在小规模下将网络增长的准确率损失约减半，但其增长特有的收益很小（低于1个准确率点），且主要受学生容量和训练预算的混杂影响。

    

    在训练过程中通过添加神经元或层来增长神经网络，与直接训练更大的网络相比，可能会导致准确率下降。我们研究知识蒸馏是否能减轻这种惩罚，以及其收益是否为增长所特有。我们形式化了两者之间交互作用的两个双重差分估计量，并证明它们受到蒸馏增益对学生容量和训练预算依赖性的混杂影响。通过在两个规模上的宽残差网络和CIFAR-100数据集上进行匹配对照实验，增长特有的交互作用保持在1个准确率点以下。在小规模下，蒸馏大约将增长惩罚减半，部分是通过预算项实现的；在更大规模下，宽度增长仍存在较小的增长特有的准确率提升，而深度增长则呈现相反的趋势。

    arXiv:2612.01595v1 Announce Type: cross  Abstract: Growing a neural network during training by adding neurons or layers can incur an accuracy penalty compared to training the larger network directly. We study whether knowledge distillation mitigates this penalty, and whether its benefit is specific to growth. We formalize two difference-in-differences estimands of the interaction between the two and show that they are confounded by the dependence of the distillation gain on student capacity and training budget. With matched controls on wide residual networks and CIFAR-100 at two scales, the growth-specific interaction remains below one accuracy point. At the small scale, distillation approximately halves the growth penalty, in part through the budget term; at the larger scale, a smaller, growth-specific reduction remains for width growth, with the opposite tendency for depth growth.
    
[^105]: 一个时间序列值24个特征：用稀疏自编码器读取时间序列形状

    A Time Series is Worth 24 Features: Reading Time Series Shapes with Sparse Autoencoders

    [https://arxiv.org/abs/2612.01593](https://arxiv.org/abs/2612.01593)

    该论文提出利用调色板增强训练稀疏自编码器，将时间序列图表的特征分离为内容和风格两个特征库，从而解耦信号信息与颜色风格，并证明内容库承载了模型回答时间序列问题所需的主要信息。

    

    图表使视觉-语言模型能够通过读取趋势、周期和尖峰等模式来回答关于时间序列的问题。模型在看到这些模式的同时也会看到绘制它们所用的颜色，因此即使底层信号完全相同，仅仅改变调色板也会改变其视觉表示。事实上，那些对信号变化产生响应的特征往往同样会对重新着色产生响应。我们利用调色板增强来训练一个稀疏自编码器，将这两种变化来源分离为内容库和风格库。置零干预实验表明，内容库承载了重建模型用于回答时间序列相关问题的大部分信息，而风格库的贡献很小。

    arXiv:2612.01593v1 Announce Type: new  Abstract: Plots let vision-language models answer questions about time series by reading patterns such as trends, cycles, and spikes. The model sees those patterns alongside the colors used to draw them, so a simple change of palette can alter its visual representation even when the underlying signal is identical. In fact, the very features that respond to a change in the signal often respond to recoloring as well. We use palette augmentations to train a sparse autoencoder to separate these two sources of variation into content and style banks. Zero-out interventions show that the content bank carries most of the information the reconstructed model uses to answer questions about the time series, with little contribution from the style bank.
    
[^106]: 超越逐点匹配：基于梯度子空间优化的多样性感知指令微调数据选择

    Beyond Point-wise Matching: Diversity-Aware Data Selection for Instruction Tuning via Gradient Subspace Optimization

    [https://arxiv.org/abs/2612.01578](https://arxiv.org/abs/2612.01578)

    该论文提出基于梯度子空间优化的数据选择框架GSO-DDS，通过受控扰动构建增强梯度矩阵提升影响估计的稳定性，并将传统逐点排序重新表述为基于设施选址函数的多样性感知集合优化问题，从而为指令微调筛选出既相关又多样的高质量数据。

    

    针对性的数据选择对于提升指令微调的性能至关重要。现有的基于梯度的选择方法能够有效估计样本重要性，但它们要么在影响估计中遭受验证梯度分布偏移的问题，要么采用忽视样本多样性的逐点排序策略。为了解决这些问题，我们提出了GSO-DDS，一个基于梯度子空间优化的数据选择框架。具体而言，在影响估计阶段，我们通过对验证梯度施加受控扰动来构建增强梯度矩阵，从而获得更稳定的梯度表示，以衡量训练样本与目标任务之间的对齐程度。此外，我们将传统的逐点排序重新表述为多样性感知的集合优化问题，引入设施选址函数来衡量候选数据的覆盖度，并采用贪心算法来最大化边际收益。

    arXiv:2612.01578v1 Announce Type: cross  Abstract: Targeted data selection is crucial for improving the performance of instruction tuning. Existing gradient-based selection methods can effectively estimate sample importance, yet they suffer from either validation gradient distribution shift in influence estimation or the point-wise ranking strategy that neglects sample diversity. To address these issues, we propose GSO-DDS, a Data Selection framework based on Gradient Subspace Optimization. Specifically, during the influence estimation stage, we construct an augmented gradient matrix by applying controlled perturbations to validation gradients and obtain a more stable gradient representation to measure the alignment between training samples and the target task. Furthermore, we reformulate traditional point-wise ranking as diversity-aware set optimization, introduce a Facility Location function to measure the coverage of candidate data, and adopt a greedy algorithm to maximize marginal 
    
[^107]: Engression：建模原理、最新进展及其在时间序列预测中的应用

    Engression: Modeling Principles, Recent Advances, and Applications to Time Series Forecasting

    [https://arxiv.org/abs/2612.01577](https://arxiv.org/abs/2612.01577)

    本文系统介绍了 Engression 这一基于神经生成器和能量损失的分布回归方法的建模原理与最新进展，并通过流行病学和空气质量预测的案例研究展示了其在单变量、多变量及时空时间序列预测中的有效性。

    

    Engression 是一种分布回归方法，它通过神经生成器来表示条件分布，并使用严格恰当损失对其进行估计。拟合后的模型能够生成样本，从中可以导出点预测、分位数和预测区间。本章对 engression 进行了实用性介绍，重点放在模型构建及其在单变量、多变量和时空时间序列上的应用。我们解释了潜在噪声、非线性变换和能量损失所起的作用；描述了训练与预测的工作流程；并讨论了时间与空间架构如何对原始方法进行扩展。两项案例研究——涵盖流行病学和空气质量预测——展示了这些方法在时间序列预测中的应用。对于委内瑞拉每周的登革热和疟疾发病率数据，engression 变体在 27 组对比中的 16 组取得了更低的连续分级概率评分（CRPS）。

    arXiv:2612.01577v1 Announce Type: cross  Abstract: Engression is a distributional regression approach that represents a conditional distribution through a neural generator and estimates it using a strictly proper loss. A fitted model produces samples from which point predictions, quantiles, and prediction intervals can be obtained. This chapter provides a practical introduction to engression, with emphasis on model construction and applications to univariate, multivariate, and spatiotemporal time series. We explain the roles of latent noise, nonlinear transformations, and the energy loss; describe training and prediction workflows; and discuss how temporal and spatial architectures extend the original formulation. Two case studies, spanning epidemiology and air quality forecasting, illustrate these applications to time series forecasting. For weekly dengue and malaria incidence in Venezuela, engression variants achieved lower continuous ranked probability scores (CRPS) in 16 of 27 pair
    
[^108]: RADA：面向电子商务在线流量分配的残差感知双重自适应方法

    RADA: Residual-Aware Dual Adaptation for Online Traffic Allocation in E-Commerce

    [https://arxiv.org/abs/2612.01571](https://arxiv.org/abs/2612.01571)

    RADA提出了一种轻量级的残差感知双重自适应框架，通过将请求时决策与周期性对偶更新解耦，并结合自适应预条件与残差感知修正机制，高效解决了电商大规模在线流量分配中短视建模、计算开销高和缺乏前瞻性的问题。

    

    大规模电商中的流量调控可以被形式化为一个在线匹配问题，其目标是在满足新品孵化、高潜供给扶持等周期性平台目标的同时，最小化全平台的成交额损失。然而，现有方法往往存在请求级问题建模短视、计算开销高、对未来履约需求缺乏前瞻性等局限。在频繁促销、季节性波动和用户趋势变化引起的流量漂移下，这些局限尤为突出。我们提出了RADA（Residual-Aware Dual Adaptation，残差感知双重自适应），这是一个轻量级的基于一阶对偶的框架，它将请求时的决策与周期性的对偶变量更新解耦，学习到的对偶变量被解释为全局约束的边际成本。RADA在随机对偶下降的基础上扩展了自适应预条件和残差感知修正机制，从而实现高效的在线流量分配。

    arXiv:2612.01571v1 Announce Type: new  Abstract: Traffic steering in large-scale e-commerce can be formulated as an online matching problem that minimizes platform-wide transaction-value loss while satisfying periodic platform objectives, such as new-product incubation and support for high-potential supply. Existing approaches, however, often suffer from myopic request-level problem formulations, high computational overhead, and limited foresight into future fulfillment needs. These limitations become particularly pronounced under traffic shifts caused by frequent promotions, seasonality, and changing user trends. We propose RADA (Residual-Aware Dual Adaptation), a lightweight first-order dual-based framework that decouples request-time decisions from periodic dual updates. The learned dual variables are interpreted as the marginal costs of global constraints. RADA extends stochastic dual descent with adaptive preconditioning and a residual-aware correction mechanism, enabling efficien
    
[^109]: CSDD：基于类别级Shapley贡献离散度的联邦分类搭便车防御

    CSDD: Class-wise Shapley Contribution Dispersion for Free-Rider Defense in Federated Classification

    [https://arxiv.org/abs/2612.01544](https://arxiv.org/abs/2612.01544)

    提出CSDD方法，通过类别级Shapley贡献离散度从知识结构角度刻画每个客户端对特定类别知识的扩展或稳定贡献，从而有效识别联邦学习中精心伪造更新以规避现有检测的搭便车攻击者。

    

    联邦学习依靠其贡献评估机制来激励参与者贡献本地数据用于模型训练。然而，联邦学习易受搭便车攻击的影响，即恶意客户端绕过该机制，通过提交无信息量或伪造的模型更新来获取奖励。现有基于数学启发式的方法存在一个关键局限：精心伪造的更新可以模仿合法更新的统计特征、训练痕迹或参数相似性，使得搭便车者难以被识别。与此同时，基于神经网络的方法需要一个可信的自举过程来训练检测器，并且随着攻击者比例的增加，其可靠性会下降。为克服这些局限，我们提出了CSDD，一种知识结构感知的贡献评估方法，它将每个客户端的贡献刻画为对特定类别知识的扩展或稳定，而非……

    arXiv:2612.01544v1 Announce Type: new  Abstract: Federated learning relies on its contribution evaluation mechanism to incentivize participants to contribute local data for model training. However, it is subject to free-rider attacks in which malicious clients bypass this mechanism to obtain rewards while submitting uninformative or fabricated model updates. Existing approaches based on mathematical heuristics exhibit a critical limitation: carefully forged updates can mimic legitimate update statistics, training traces, or parameter similarities, making free riders difficult to identify. Meanwhile, neural-network-based approaches require a trustworthy bootstrapping process to train the detector and become less reliable as the proportion of attackers increases. To overcome these limitations, we propose CSDD, a knowledge-structure-aware contribution evaluation method that characterizes each client's contribution as the expansion or stabilization of class-specific knowledge rather than a
    
[^110]: ContextWorld：潜在世界模型中上下文动态适应能力的基准测试

    ContextWorld: Benchmarking In-Context Dynamics Adaptation in Latent World Models

    [https://arxiv.org/abs/2612.01530](https://arxiv.org/abs/2612.01530)

    提出ContextWorld基准，通过在保持当前观测和未来动作不变的前提下改变交互历史的成对反事实评估，来衡量潜在世界模型无需权重更新即可利用交互历史适应环境动态的能力。

    

    潜在世界模型通过学习环境动态，从视觉观测和动作序列预测未来状态。这些动态并非总是固定不变，交互历史可以帮助模型将其预测适应到不同的条件下。然而，较低的预测误差并不一定表明模型已学会从交互历史中进行适应。我们提出了ContextWorld，这是一个用于评估动作条件下的潜在世界模型在不进行权重更新的情况下进行上下文动态适应能力的基准。ContextWorld采用成对的反事实评估，在保持当前观测和未来动作不变的情况下改变交互历史。这一设计同时衡量了预测能否区分出正确的未来，以及预测是否从相应的历史中获益。该基准涵盖四个环境中的九个任务，且训练数据与评估数据相互分离。我们评估了三种潜在世界模型：LeWM、PLDM和DIN。

    arXiv:2612.01530v1 Announce Type: new  Abstract: Latent world models learn environment dynamics to predict future states from visual observations and action sequences. These dynamics are not always fixed, and interaction history can help models adapt their predictions to different conditions. Yet low prediction error does not necessarily indicate that models have learned to adapt from interaction history. We introduce ContextWorld, a benchmark for evaluating in-context dynamics adaptation in action-conditioned latent world models without weight updates. ContextWorld uses paired counterfactual evaluations that vary interaction histories while keeping the current observation and future actions fixed. This design measures both whether predictions distinguish the correct future and whether they benefit from the corresponding history. The benchmark spans nine tasks across four environments, with separate training and evaluation data. Evaluating three latent world models, LeWM, PLDM, and DIN
    
[^111]: 非高斯分量分析的无截断软化与显式PTF下界

    Untruncated Mollification and Explicit PTF Lower Bounds for Non-Gaussian Component Analysis

    [https://arxiv.org/abs/2612.01527](https://arxiv.org/abs/2612.01527)

    该论文提出无需截断的软化技术与显式Gevrey-4/3截断函数，证明了即使在没有绝对连续性或卡方等分布假设的情况下，非高斯分量分析对任意度数的多项式阈值函数测试仍需要 d^((1/4−c)m) 的样本量下界。

    

    我们研究非高斯分量分析（NGCA）在多项式阈值函数（PTF）测试下抵抗能力的样本复杂度。Diakonikolas等人（FOCS 2025）通过方向性软化证明了：对于偶数m阶矩匹配的分量，度数为k的PTF需要 d^((1/4−c)m) 个样本，但其中的度数预算常数并未明确给出。两个悬而未决的问题是：将低度法与SQ方法的指数提升至1/2的卡方（chi-square）承诺是否也能帮助抵御PTF，以及奇数阶是否被涵盖？我们的标量替换无需任何截断：度数为(m−1)的泰勒多项式在未截断的定律下会自行抵消，而先前的证明则需要先截断再返回。一个显式的Gevrey-4/3截断函数将软化后测试的每个方向导数界定为显式前置因子乘以度数的7/3次幂。对于每个 c∈(0,1/4) 与偶数 m≥2，在没有任何绝对连续性或卡方假设的情况下，没有任何度数为k的PTF测试能够在至多……的样本量下获得超过0.11的优势（原文摘要在此处被截断）。

    arXiv:2612.01527v1 Announce Type: cross  Abstract: We study the sample complexity of non-Gaussian component analysis (NGCA) against polynomial threshold function (PTF) tests. Diakonikolas et al. (FOCS 2025) proved by directional mollification that degree-$k$ PTFs need $d^{(1/4-c)m}$ samples for even $m$-moment-matched components with an unspecified degree-budget constant. Two questions were open: does a chi-square promise, which lifts the low-degree and SQ exponent to $1/2$, help against PTFs, and are odd orders covered? The scalar replacement needs no truncation: the degree-$(m-1)$ Taylor polynomial is canceled under the untruncated law, whereas the earlier proof truncates and returns. An explicit Gevrey-$4/3$ cutoff bounds each directional derivative of the mollified test by an explicit prefactor times a power $7/3$ of the degree. For every $c\in(0,1/4)$ and even $m\ge2$, with no absolute-continuity or chi-square assumption, no degree-$k$ PTF test has advantage above $0.11$ with at m
    
[^112]: 面向精确图学习的可达性与割平面方法

    Reachability and Cutting Planes for Exact Graph Learning

    [https://arxiv.org/abs/2612.01523](https://arxiv.org/abs/2612.01523)

    该论文提出将给定条件集下的连通性建模为小型状态图中的可达性问题，用闭包不等式与按需分离的割不等式取代原有的最小长度编码，从而为精确图学习提供更紧的线性松弛并能在更大规模图上证明最优性。

    

    精确图学习旨在找到一个图，使其分离模型与一组条件独立性检验的结果最为吻合，并证明不存在更好的图。整数规划框架 GLIP 通过追踪最短连接路径的长度（即最小长度编码），为有向无环图、有向无环混合图和链图求解这一问题。然而，当边变量取分数值时，这些长度约束几乎可以被任意长度满足，线性松弛给出的界接近于零，因此在小规模图之外几乎无法证明最优性。我们针对同一问题提出了一种不同的形式化方法：给定条件集下的连通性可被视为一个小型状态图中的可达性问题，该状态图的每条转移均由单条边启用，因此已分离的检验决策转化为闭包不等式，而相依（未分离）的决策转化为割不等式，并可按需进行分离。该形式化方法是精确的，并将连通性与……（原文摘要在此处截断）

    arXiv:2612.01523v1 Announce Type: cross  Abstract: Exact graph learning finds a graph whose separation model agrees best with a collection of conditional independence tests and certifies that no better graph exists. The integer-programming framework GLIP solves this problem for (acyclic) directed graphs, (acyclic) directed mixed graphs and chain graphs by tracking the lengths of shortest connecting paths (the min-length encoding). With fractional edge variables, however, these length constraints are satisfied by almost any lengths, the linear relaxation gives bounds close to zero, and optimality is rarely certified beyond small graphs. We propose a different formulation of the same problem. Connection given a conditioning set is reachability in a small state graph whose transitions are each enabled by a single edge, so separated test decisions become closure inequalities and dependent ones become cut inequalities, separated on demand. The formulation is exact, links connection to the e
    
[^113]: 一种具有动态自适应能力的贝叶斯参考开放集标签偏移估计方法

    A Bayesian Approach to Reference Open-set Label Shift Estimation with Dynamic Adaptation

    [https://arxiv.org/abs/2612.01484](https://arxiv.org/abs/2612.01484)

    该论文提出了自适应贝叶斯框架R-OOD-FMAPLS，通过高维狄利克雷分布联合建模ID类别先验与OOD比例，并借助带自适应狄利克雷正则化的MAP-EM算法动态估计，无需重新训练即可在标签偏移与OOD样本共存时准确估计测试时先验。

    

    在实际部署中，分类器常常同时面临标签偏移和先前未见过的分布外（OOD）样本，这会严重偏倚测试时分布内（ID）先验的估计并降低分类性能。为应对这一挑战，我们研究了参考开放集标签偏移估计问题，即在不重新训练的情况下，联合使用一个ID分类器和一个ID/OOD分类器来估计测试时的ID类别先验和OOD比例。我们提出了Reference-OOD-Full最大后验标签偏移估计（R-OOD-FMAPLS），这是一种自适应贝叶斯框架，利用高维狄利克雷分布对ID类别先验和OOD比例进行联合建模。随后，我们开发了一种带自适应狄利克雷正则化的最大后验期望最大化（MAP-EM）算法来迭代估计目标类别先验，其中狄利克雷超参数被动态调整以控制……

    arXiv:2612.01484v1 Announce Type: new  Abstract: In real-world deployment, classifiers often encounter simultaneous label shift and previously unseen out-of-distribution (OOD) samples, which can severely bias test time in-distribution (ID) prior estimation and degrade classification performance. To address this challenge, we investigate reference open-set label shift estimation, where an ID classifier and an ID/OOD classifier are jointly employed to estimate the test time ID class priors and OOD proportion without retraining. We propose Reference-OOD-Full Maximum A Posteriori Label Shift (R-OOD-FMAPLS), an adaptive Bayesian framework that jointly models the ID class priors and OOD proportion using a high-dimensional Dirichlet distribution. A maximum a posteriori expectation-maximization (MAP-EM) procedure with adaptive Dirichlet regularization is then developed to iteratively estimate the target class priors, where the Dirichlet hyperparameters are dynamically adjusted to control the s
    
[^114]: RISE-DMD：面向黑盒奖励优化的奖励改进自演化分布匹配蒸馏

    RISE-DMD: Reward-Improved Self-Evolving Distribution Matching Distillation for Black-Box Reward Optimization

    [https://arxiv.org/abs/2612.01483](https://arxiv.org/abs/2612.01483)

    该论文提出RISE-DMD，通过引入奖励分数学习奖励改进的边际速度场，将黑盒奖励优化融入分布匹配蒸馏，并使学生分布与目标分布自演化地共同提升。

    

    分布匹配蒸馏（DMD）可以将多步扩散模型蒸馏为确定性的少步生成器，但将黑盒奖励引入DMD存在一个关键挑战：黑盒奖励仅提供对最终样本的标量评估，并不直接指定DMD所需的目标分布或边际速度场。我们提出RISE-DMD（奖励改进自演化分布匹配蒸馏），并引入奖励分数来学习奖励改进的边际速度场。奖励分数在由当前学生模型生成的在线策略样本及其奖励反馈上进行训练，随后DMD利用学习到的速度场来更新少步学生模型。更新后的学生模型再为下一轮训练生成数据，使目标分布与学生分布共同演化。在理论上，我们刻画了总体最优的奖励分数场及相应的奖励倾斜（原文摘要在此处截断）。

    arXiv:2612.01483v1 Announce Type: new  Abstract: Distribution Matching Distillation (DMD) can distill a multi-step diffusion model into a deterministic few-step generator, but introducing black-box rewards into DMD poses a key challenge: black-box rewards provide only scalar evaluations of final samples and do not directly specify the target distribution or marginal velocity field required by DMD. We propose RISE-DMD (Reward-Improved Self-Evolving Distribution Matching Distillation) and introduce Reward Score to learn a reward-improved marginal velocity field. Reward Score is trained on on-policy samples generated by the current student and their reward feedback, after which DMD uses the learned field to update the few-step student. The updated student then generates data for the next training round, allowing the target distribution to evolve together with the student distribution. Theoretically, we characterize the population-optimal Reward Score field and the corresponding reward-til
    
[^115]: 解释异构图神经网络在3D语义场景图中的知识利用

    Explaining Knowledge Utilization in Heterogeneous GNNs for 3D Semantic Scene Graphs

    [https://arxiv.org/abs/2612.01472](https://arxiv.org/abs/2612.01472)

    提出了一个诊断评估框架，用于系统量化知识增强型异构图神经网络在3D语义场景图推断中的知识利用程度，以判断预测结果究竟真正依赖于整合的知识图谱语义先验，还是仅仅利用了传感器数据的相关性。

    

    3D语义场景图（3DSSG）是具身智能的重要表示形式，通过结合几何、语义和关系信息来有效建模环境。这类3DSSG可以使用专门的异构图神经网络（H-GNN）整合复杂的多模态感知观测来进行推断，并且越来越多地借助外部知识图谱（KG）进行增强以改进关系推理。然而，这些模型的黑盒特性掩盖了其内部决策过程，使得难以确定预测是真正依赖于所整合的语义先验，还是仅仅利用了基于传感器数据的相关性。为解决这一透明度差距，我们引入了一个诊断评估框架，用于系统量化知识增强型H-GNN中的知识利用情况。我们将现有的可解释人工智能（XAI）方法适配到异构图结构……

    arXiv:2612.01472v1 Announce Type: cross  Abstract: 3D Semantic Scene Graphs (3DSSGs) are an essential representation for embodied AI, effectively modeling environments by combining geometry, semantics, and relational information. Such 3DSSGs can be inferred using specialized heterogeneous Graph Neural Networks (Heterogeneous GNNs (H-GNNs)) by integrating complex, multi-modal sensory observations, which are increasingly augmented with external knowledge graphs (KGs) to improve relational reasoning. However, the black-box nature of these models obscures their internal decision-making processes, making it difficult to determine whether predictions genuinely rely on the integrated semantic priors or merely exploit sensor-data-based correlations. To address this transparency gap, we introduce a diagnostic evaluation framework for the systematic quantification of knowledge utilization in knowledge-augmented H-GNNs. We adapt existing Explainable AI (XAI) methods for heterogeneous graph struct
    
[^116]: 通过最小共触发子句修剪Tsetlin机中的冗余文字

    Pruning Redundant Literals in Tsetlin Machines via Minimal Co-Firing Clauses

    [https://arxiv.org/abs/2612.01468](https://arxiv.org/abs/2612.01468)

    提出最小共同激活反馈（TM-MCAF），以每个训练样本中最小的正确触发子句为局部参考来引导共触发子句删除冗余文字，从而在不牺牲准确率的情况下显著缩减Tsetlin机的子句大小和模型规模。

    

    Tsetlin机将学习到的决策规则表示为命题子句，提供了可解释的模型和高效的按位推理。然而，TM的反馈机制独立地强化各个文字，导致子句不断累积冗余文字，在不提升准确率的情况下增加了模型规模。现有方法要么依赖于特定上下文的独立性估计，需要更多训练轮次才能实现子句缩减；要么基于软约束来缩减子句大小，但以牺牲准确率为代价。我们提出了最小共同激活反馈，这是一种轻量级反馈规则，它将每个训练样本中最小的正确触发子句作为样本局部参考，鼓励更长的共触发子句移除不必要的文字，同时保持不相交子句不变。在涵盖贝叶斯网络节点分类、表格、图像和文本领域的15个数据集上，TM-MCAF将平均子句大小减少了2（摘要在此处被截断）。

    arXiv:2612.01468v1 Announce Type: new  Abstract: Tsetlin Machines (TMs) represent learned decision rules as propositional clauses, providing interpretable models with efficient bitwise inference. However, TM feedback reinforces literals independently, causing clauses to accumulate redundant literals that increase model size without improving accuracy. Existing approaches either rely on context-specific independence estimation that requires more training epochs to achieve clause reduction or reduce clause size based on soft constraint at the cost of accuracy. We propose Minimal Co-Activation Feedback (TM-MCAF), a lightweight feedback rule that uses the smallest correctly firing clauses for each training sample as a sample-local reference and encourages longer co-firing clauses to remove unnecessary literals while leaving disjoint clauses unchanged. Across 15 datasets spanning Bayesian network node classification, tabular, image, and text domains, TM-MCAF reduces average clause size by 2
    
[^117]: 论跨宽度与训练时程的快速超参数迁移

    On fast hyperparameter transfer across width and training horizon

    [https://arxiv.org/abs/2612.01449](https://arxiv.org/abs/2612.01449)

    本文首次证明固定训练时程下的二阶张量程序主定理，给出 $\mu$P 中全连接多项式网络损失与最优超参数随模型规模 $n$ 以 $n^{-1/2}$ 速率的精确收敛，并指出固定时程渐近分析不足以解释 $\mu$-迁移的计算收益。

    

    超参数（HP）迁移通过将小模型上调好的参数值复用于大模型，避免在大型神经网络上进行昂贵的调参，从而能显著降低大规模预训练的成本。然而，现有证据大多是定性的，并未精确刻画由此带来的计算收益。我们借助快速迁移框架 [Ghosh et al. 2025] 对超参数迁移进行更严格的研究，该框架将计算收益与最优损失和超参数随模型规模 $n$ 的收敛速率联系起来。我们首先在固定训练时程 $T$ 下，针对一般神经计算证明了二阶张量程序主定理。对于在最大更新参数化（$\mu$P）下用梯度下降训练的全连接多项式网络，该定理给出了损失与最优超参数的 $n^{-1/2}$ 精确波动。虽然这量化了损失与超参数的收敛性，但我们认为固定 $T$ 的渐近分析并不能解释 $\mu$-迁移带来的计算收益。

    arXiv:2612.01449v1 Announce Type: new  Abstract: Hyperparameter (HP) transfer, which avoids expensive tuning on large neural networks by reusing values tuned on small models, can substantially reduce large-scale pretraining costs. Yet existing evidence is largely qualitative and does not precisely characterize the computational gain. We study HP transfer more rigorously through the framework of fast transfer [Ghosh et al. 2025], which relates computational benefits to the convergence rates of the optimal loss and HPs with model scale $n$. We first prove a second-order Tensor Program master theorem for general neural computations at a fixed training horizon $T$. For fully connected polynomial networks trained by gradient descent in the Maximal Update Parameterization ($\mu$P), this yields a sharp $n^{-1/2}$ fluctuation of the loss and optimal HPs. While this quantifies loss and HP convergence, we argue that fixed-$T$ asymptotics do not explain the computational benefit of $\mu$-transfer
    
[^118]: 从子空间到流形：面向域泛化的局部值域-零空间分解

    From Subspaces to Manifolds: Local Range-Null Decompositions for Domain Generalization

    [https://arxiv.org/abs/2612.01445](https://arxiv.org/abs/2612.01445)

    该论文提出在归一化嵌入的单位超球面上构建局部“值域-零空间”分解场，以替代单一的全局分解，从而能够跟随方向随类别变化的域偏移，提升域泛化性能。

    

    冻结的基础模型嵌入是域泛化的一个有力起点，这也留下了一个问题：基于这些嵌入拟合的分类器应当舍弃哪些信息。学习得到的线性值域-零空间分解在全局层面回答了这一问题：它将类别结构保留在一个“宽扁”投影矩阵的行空间中，同时把类内的、依赖于域的变化送入其零空间。然而，单一的分解无法跟随方向随类别而变化的域偏移。我们用归一化嵌入所在单位超球面上的局部分解场来替代它。在由源数据拟合的类别图谱的每个图卡（chart）上，源域之间的位移在切空间中被度量，再以通过交叉拟合学习到的可靠性向所属类别聚合，并被一个零空间吸收；该零空间的维度受源域所能识别的内容所约束，且被保持在远离指向竞争类别的方向上。一个查询会被路由通过所有图卡……（原文摘要在此处截断）

    arXiv:2612.01445v1 Announce Type: new  Abstract: Frozen foundation-model embeddings are a strong starting point for domain generalization, which leaves the question of what a classifier fitted on them should discard. A learned linear range-null decomposition answers it globally, keeping class structure in the row space of a fat projection and sending within-class, domain-dependent variation to its null space. A single decomposition, however, cannot follow a domain shift whose direction changes across a class. We replace it with a field of local decompositions on the unit hypersphere of normalized embeddings. At each chart of a source-fitted class atlas, the displacements between source domains are measured in the tangent space, pooled toward their class with a reliability learned by cross-fitting, and absorbed by a null space whose dimension is bounded by what the source domains identify and which is kept away from the directions toward rival classes. A query is routed through all char
    
[^119]: GyroSplat：等离子体湍流的直接且可微的线性表示

    GyroSplat: Direct and Differentiable Linear Representations of Plasma Turbulence

    [https://arxiv.org/abs/2612.01444](https://arxiv.org/abs/2612.01444)

    提出GyroSplat，一种受高斯泼溅启发、直接可微的线性压缩表示方法，将等离子体湍流场表示为独立高斯-伽柏泼溅的加权和，从而高效压缩五维陀螺动力学聚变模拟产生的海量数据。

    

    陀螺动力学（gyrokinetic）模拟用于刻画磁约束聚变装置中决定热输运的等离子体湍流。由于其五维特性，这类模拟计算成本高昂且产生海量数据，单次运行即可产生数十TB的数据量，使得直接存储中间时间步变得不切实际，因而促使人们采用（有损）压缩技术。近期的神经压缩方法通过在重建目标之外附加物理信息损失项以保留静电势、热流等导出量，从而取得了良好的率-失真权衡。然而，基于神经网络的表示在引入额外约束时往往难以优化和细化。我们提出了GyroSplat，一种受高斯泼溅启发的陀螺动力学场压缩方法。GyroSplat将每个等离子体场表示为独立的高斯-伽柏泼溅的加权和……

    arXiv:2612.01444v1 Announce Type: cross  Abstract: Gyrokinetic simulations model the plasma turbulence governing heat transport in magnetically confined fusion devices. Due to their 5D nature, these simulations are computationally expensive and produce massive data volumes, with a single run producing tens of terabytes of data. This makes directly storing intermediate timesteps impractical and motivates the use of (lossy) compression. Recent neural compression approaches achieve favorable rate-distortion trade-offs by augmenting reconstruction objectives with physics-informed losses that preserve derived quantities such as the electrostatic potential and heat flux. However, neural network based representations can be difficult to optimize and refine when additional constraints are imposed. We introduce GyroSplat, a compression method for gyrokinetic fields inspired by Gaussian splatting. GyroSplat represents each plasma field as a weighted sum of independent Gaussian-Gabor splats, yiel
    
[^120]: QuadML：一个面向表格数据的通用开源可执行机器学习框架

    QuadML: A General-Purpose, Open-Source Executable Machine Learning Framework for Tabular Data

    [https://arxiv.org/abs/2612.01423](https://arxiv.org/abs/2612.01423)

    QuadML是一个开源、无需编程的桌面应用，通过统一的引导式图形化工作流为表格数据提供分类、回归、生存分析和聚类四大任务的端到端机器学习支持，从数据清洗到评估解释与报告全流程覆盖，并借助任务感知的组合搜索每次运行最多可探索36,000种流水线配置。

    

    正确应用机器学习（ML）需要做出许多相互关联的决策，而诸如数据泄露等细微错误可能会悄然夸大所报告的性能，这使得严格的机器学习实践超出了许多领域研究者的能力范围，同时也给有经验的从业者带来了负担。基于代码的资源需要编程能力，大多数图形化工具仅支持少数任务和算法，而商业云平台成本高昂、透明度低，且常常与数据隐私限制不兼容。在本文中，我们提出了QuadML，这是一个开源、无需编程的桌面应用程序，可在单一的引导式图形化工作流中完成表格数据的分类、回归、生存（事件时间）分析和聚类，涵盖从自动化质量筛查与清洗，到预处理、训练与调优，再到评估、解释和报告的完整流程。一种任务感知的组合搜索在每次运行中最多可覆盖36,000个分类流水线配置、28,800个回归配置、10,080个生存分析配置……

    arXiv:2612.01423v1 Announce Type: cross  Abstract: Applying machine learning (ML) correctly requires many interdependent decisions, and subtle errors such as data leakage can silently inflate reported performance, placing rigorous ML beyond many domain researchers and burdening experienced practitioners. Code-based resources require programming, most graphical tools support few tasks and algorithms, and commercial cloud platforms are costly, opaque, and often incompatible with data-privacy constraints. Here we present QuadML, an open-source, no-code desktop application for classification, regression, survival (time-to-event) analysis, and clustering of tabular data in one guided graphical workflow, from automated quality screening and cleaning through preprocessing, training, and tuning to evaluation, interpretation, and reporting. A task-aware combinatorial search covers up to 36,000 pipeline configurations per run for classification, 28,800 for regression, 10,080 for survival analysi
    
[^121]: 更少随机，更不相干：面向大语言模型量化的贪心Hadamard对齐

    Less Random, More Incoherent: Greedy Hadamard Alignment for LLM Quantization

    [https://arxiv.org/abs/2612.01389](https://arxiv.org/abs/2612.01389)

    提出免训练的贪心Hadamard对齐（GHA）方法，利用校准数据构建带符号置换预条件子以替代随机符号翻转，从而提升大语言模型量化后的质量，其中在KV缓存量化中收益最强。

    

    Hadamard预处理被广泛应用于大语言模型（LLM）量化中，用于降低激活的相干性并抑制异常峰值。现有方法通常在Hadamard变换之前依赖随机符号翻转，这些方法并未利用来自目标数据分布的信息。我们提出了贪心Hadamard对齐（GHA），这是一种简单的免训练方法，可以从校准数据中构建带符号置换的预条件子。GHA使用池化的代表性激活、对平坦目标的贪心搜索，以及一旦目标固定即达到解析最优的高效对齐步骤。我们还研究了单个共享的GHA预条件子在何种情况下可以在LLM的不同激活之间迁移。当激活在方向上对齐且在不同校准数据源之间保持稳定时，GHA效果最佳。总体而言，GHA在量化后模型质量上优于随机化Hadamard基线，其中在KV缓存量化方面收益最为显著，在隐藏状态量化方面收益较为适中。

    arXiv:2612.01389v1 Announce Type: cross  Abstract: Hadamard preprocessing is widely used in large language model (LLM) quantization to reduce activation coherence and suppress peaks. Existing methods typically rely on random sign flips before the Hadamard transform, which do not use information from the target data distribution. We propose Greedy Hadamard Alignment (GHA), a simple training-free method to build a signed-permutation preconditioner from calibration data. GHA uses a pooled representative activation, a greedy search over flat targets, and an efficient alignment step that is analytically optimal once the target is fixed. We also study when one shared GHA preconditioner can transfer across LLM activations. GHA works best when activations are directionally aligned and stable across calibration sources. Overall, GHA improves post-quantization model quality over randomized Hadamard baselines, with the strongest gains in KV-cache quantization, more moderate gains for hidden state
    
[^122]: 面向前瞻式主动学习与实验设计的自洽混合边缘分布

    Self-Consistent Mixture Marginals for Lookahead Active Learning and Experimental Design

    [https://arxiv.org/abs/2612.01381](https://arxiv.org/abs/2612.01381)

    该论文揭示了在前瞻式主动学习与NMC式贝叶斯实验设计中使用独立参考边缘分布会引入候选相关的边缘漂移、可能逆转获取排序并分流有限后验样本，并提出与候选共享同一后验样本的自洽混合边缘分布来解决这一问题。

    

    当对固定的近似后验进行重加权无法刻画训练将如何更新模型时，前瞻式主动学习方法会模拟显式的假设性重新拟合。与贝叶斯实验设计中的嵌套蒙特卡洛（NMC）估计器类似，这些方法将条件分布与某个参考边缘分布进行对比评分。在精确贝叶斯推断下，前瞻条件分布的平均等于更新前的预测分布，这使得直接代入当前模型作为参考是自然的做法；而NMC通常使用一个单独的内部样本库来估计边缘分布。然而，当近似重新拟合破坏了这一恒等式时，使用单独的参考会在期望KL目标中引入非负的边缘漂移，并在熵差目标中引入带符号的偏移，从而破坏其与期望KL的等价性；在有限预算下，独立的边缘样本库还会分流可用的后验样本。我们分析了候选相关的漂移何时会逆转获取排序，并评估……（原文摘要在此处截断）

    arXiv:2612.01381v1 Announce Type: cross  Abstract: When reweighting a fixed approximate posterior cannot capture how training will update a model, lookahead active learning methods simulate explicit hypothetical refits. Like nested Monte Carlo (NMC) estimators in Bayesian experimental design, these methods score conditional distributions against a reference marginal. Under exact Bayesian inference, lookahead conditionals average to the pre-update predictive, making it natural to plug in the current model, while NMC commonly estimates the marginal with a separate inner bank of samples. However, when approximate refits break this identity, a separate reference introduces nonnegative marginal drift in expected-KL objectives and a signed offset in entropy-difference objectives that breaks equivalence with expected KL; under finite budgets, an independent marginal bank also splits available posterior draws. We analyze when candidate-varying drift reverses acquisition rankings and evaluate s
    
[^123]: 面向领域泛化的几何子空间学习

    Geometric Subspace Learning for Domain Generalization

    [https://arxiv.org/abs/2612.01377](https://arxiv.org/abs/2612.01377)

    提出一种仅在训练阶段生效的领域泛化正则化方法，通过可学习线性投影将类内偏差映射到零空间并锚定类质心于行空间，训练后该投影可与分类头融合为单一矩阵，使部署模型在参数量、计算量和延迟与基线完全一致的前提下提升泛化能力。

    

    部署在训练分布之外的模型会损失精度，而在测试时恢复精度的补救措施会使服务成本成倍增加；例如，最近一种测试时增强方法需要对每个输入在101个视图上评估网络。我们提出了一种领域泛化正则化器，其成本仅限于训练阶段，且不会改变部署的模型：通过训练一个可学习的线性投影，将类内偏差映射到其零空间中，同时将类质心锚定在其行空间中，从而在不破坏类结构的情况下紧凑化嵌入空间。由于该投影与分类头是线性复合的，训练后两者可以折叠为单个矩阵，因此所部署的网络具有与基线完全相同的参数量、FLOPs和延迟；而训练时的相关计算避免了SVD，无论类别数量多少，仅为ResNet-50的训练步骤增加约1.5%的开销。与CORAL对齐损失配合使用，...

    arXiv:2612.01377v1 Announce Type: new  Abstract: Models deployed outside their training distribution lose accuracy, and the remedies that recover it at test time multiply serving cost; a recent test-time augmentation method, for example, evaluates the network on 101 views of every input. We present a domain generalization regularizer whose cost is confined to training and that leaves the deployed model unchanged: a learned linear projection is trained to map within-class deviations into its null space while anchoring class centroids in its row space, compactifying the embedding space without collapsing class structure. Because the projection composes linearly with the classification head, the two fold into a single matrix after training, so the served network has exactly the parameters, FLOPs and latency of the baseline, while the training-time terms avoid SVD and add about 1.5% to a ResNet-50 training step regardless of the number of classes. Paired with the CORAL alignment loss, the 
    
[^124]: CounterStrike-25K：一个用于多智能体模仿学习与共享世界建模的大型多视角游戏数据集

    CounterStrike-25K: A Large, Multi-View Gameplay Dataset for Multi-Agent Imitation Learning & Shared World Modeling

    [https://arxiv.org/abs/2612.01376](https://arxiv.org/abs/2612.01376)

    该论文发布了 CounterStrike-25K——一个包含约 25,000 小时专业《反恐精英 2》游戏内容、具备十个同步第一人称视角及丰富标注的大规模数据集，旨在推动多智能体模仿学习与共享世界建模的研究。

    

    动作模型和世界模型主要是在单视角数据上训练的，然而真实环境中涉及多个相互协作与竞争的智能体。建模这些交互需要同步的观测数据：改变共享环境的动作应当在各个视角中得到一致的体现。现有的数据收集方法面临诸多挑战：互联网视频难以同步，记录真人参与者难以规模化，而脚本机器人又无法捕捉真实的人类行为。我们推出了 CounterStrike-25K 数据集，其中包含约 25,000 小时玩家视角的专业《反恐精英 2》（Counter-Strike 2）游戏内容，涵盖约 7,000 场比赛和约 130,000 个回合。该数据集包含约 1,250 小时的同步游戏画面，其中全部十个第一人称视角可同时获取（至少包含两个视角的内容约 3,250 小时），并配有音频、从比赛回放中提取的操作控制数据、游戏状态与事件信息，以及玩家和武器的分割掩码、相机参数和边界框……

    arXiv:2612.01376v1 Announce Type: new  Abstract: Action and world models are predominantly trained on single-view data, yet real environments involve multiple agents who cooperate and compete. Modeling these interactions requires synchronized observations: an action that changes the shared environment should be reflected consistently across viewpoints. Existing data collection approaches present challenges. Internet videos are difficult to synchronize, recording human participants is hard to scale, and scripted bots do not capture human behavior. We introduce CounterStrike-25K, a dataset of ~25,000 player-view hours of professional Counter-Strike 2 gameplay across ~7,000 matches and ~130,000 rounds. The dataset includes ~1,250 hours of synchronized gameplay with all ten first-person views available simultaneously (~3,250 hours with at least two views), paired with audio, replay-derived controls, game state and events, plus player and weapon segmentation masks, camera parameters and bou
    
[^125]: 用于黎曼流匹配的圆切片传输耦合

    Circularly Sliced Transport Couplings for Riemannian Flow Matching

    [https://arxiv.org/abs/2612.01362](https://arxiv.org/abs/2612.01362)

    本文提出GeoSliM方法，通过将流形数据切片映射到圆上并利用圆最优传输构建候选耦合，以O(LN log N)的时间复杂度为黎曼条件流匹配高效搜索低测地线代价的端点耦合。

    

    黎曼条件流匹配（RCFM）沿着由端点耦合确定的测地线进行速度回归。在该框架中，端点耦合的选择一直是提升RCFM性能的关键，但寻找具有低平方测地线代价的端点耦合在计算上可能非常昂贵。在本研究中，我们提出了流形上基于测地线代价选择的圆切片方法（GeoSliM），这是一种针对流形值数据的高效耦合搜索方法。GeoSliM利用将流形值数据映射到圆上的切片映射，通过圆最优传输在每个切片上构建耦合，并选择在原始流形上具有最低平方测地线代价的候选耦合。对于固定维度下大小为N的批次和L个切片，GeoSliM构建候选耦合并评估其平方测地线代价的时间复杂度为O(LN log N)。我们还证明，在一定条件下，GeoS（摘要在此处截断）

    arXiv:2612.01362v1 Announce Type: new  Abstract: Riemannian conditional flow matching (RCFM) regresses velocities along geodesics determined by endpoint couplings. Within this framework, the choice of endpoint coupling has been key to improving RCFM performance, but finding an endpoint coupling with low squared geodesic cost can be computationally expensive. In this study, we introduce Geodesic-Cost-Selected Circular Slicing on Manifolds ( $\texttt{GeoSliM}$ ), an efficient coupling-search method for manifold-valued data. $\texttt{GeoSliM}$ utilizes slice maps for manifold-valued data to circles, constructs a coupling on each slice by circular optimal transport, and selects the candidate with the lowest squared geodesic cost on the original manifold. For a batch of size $N$ and $L$ slices in fixed dimension, $\texttt{GeoSliM}$ takes $O(LN\log N)$ time to construct the candidate couplings and evaluate their squared geodesic costs. We also prove that, under some conditions, $\texttt{GeoS
    
[^126]: 基于原型分类器的可解释差分隐私持续学习

    Interpretable Differentially Private Continual Learning with Prototype-Based Classifiers

    [https://arxiv.org/abs/2612.01358](https://arxiv.org/abs/2612.01358)

    该论文提出了一个基于预训练骨干网络的差分隐私原型持续学习框架，每个类别由单个DP原型表示并通过共享嵌入空间中的最近原型分类进行预测，无需存储样本即可同时实现隐私保护、抗灾难性遗忘和内在可解释的决策规则。

    

    差分隐私（DP）下的持续学习（CL）涉及两个相互竞争的目标：模型必须从新任务中学习同时避免灾难性遗忘，且训练流程必须保护隐私。要求模型的决策具有可解释性又引入了另一个竞争目标。当无法跨任务保留敏感状态（例如记忆缓冲区）时，这些权衡变得尤为突出。我们提出了一个建立在预训练骨干网络之上的差分隐私基于原型的持续学习框架，其中每个类别由单个差分隐私原型表示，预测通过在共享嵌入空间中进行最近原型分类来完成。这消除了存储样本的需要，同时使决策规则具有内在的可解释性。我们通过改编自先前持续学习工作的新型差分隐私友好损失函数来控制持续学习中的权衡。在Split-CIFAR-100和Split-ImageNet-R基准测试中，我们的方法取得了相似或更高的（摘要在此处截断）

    arXiv:2612.01358v1 Announce Type: new  Abstract: Continual learning (CL) under differential privacy (DP) involves two competing objectives: a model must learn from new tasks while avoiding catastrophic forgetting, and the training pipeline must preserve privacy. Requiring the model's decisions to be interpretable introduces an additional competing objective. These trade-offs become particularly pronounced when no sensitive state, such as memory buffers, can be retained across tasks. We introduce a DP prototype-based CL framework built on pretrained backbones, where each class is represented by a single DP prototype and predictions are made by nearest-prototype classification in a shared embedding space. This eliminates the need to store samples while making the decision rule inherently interpretable. We control the CL trade-offs through novel DP-friendly loss functions adapted from prior CL work. On the Split-CIFAR-100 and Split-ImageNet-R benchmarks, our method achieves similar or hig
    
[^127]: 用于多维健康评估的智能手机光电容积脉搏波基础模型

    A Smartphone Photoplethysmography Foundation Model for Multidimensional Health Assessment

    [https://arxiv.org/abs/2612.01357](https://arxiv.org/abs/2612.01357)

    本研究提出了首个基于智能手机摄像头PPG的基础模型，通过对5万余人、超53万次测量数据的预训练，仅用单一表征即可预测40种健康结果，并在心脏代谢和肾脏疾病评估中优于现有PPG基础模型。

    

    光电容积脉搏波（PPG）基础模型已经表明，单一生理信号可以编码广泛的健康信息。然而，这些模型的预训练一直依赖于可穿戴设备或临床传感器。据我们所知，本研究提出了首个基于智能手机摄像头PPG的基础模型，该模型在来自57,740名个体的539,372次测量数据上进行了预训练。仅用单一表征即可预测40种健康结果，涵盖医学疾病、治疗、生活方式和人口统计学特征。针对六种核心心脏代谢和肾脏疾病，该模型优于基于年龄、性别和体重指数的模型以及现有的PPG基础模型，在保留参与者中的平均受试者工作特征曲线下面积（AUROC）为0.768（95% CI：0.754，0.781），在模型开发中排除的独立测试集的五种可用疾病中AUROC为0.750（0.711，0.788）。该模型在不同肤色人群中的判别能力相似（Fitzpatrick分型的平均AUROC为0.764）

    arXiv:2612.01357v1 Announce Type: new  Abstract: Photoplethysmography (PPG) foundation models have shown that a single physiological signal can encode broad health information. However, their pretraining has relied on wearable or clinical sensors. Here we present, to our knowledge, the first foundation model of smartphone camera PPG, pretrained on 539,372 measurements from 57,740 individuals. A single representation predicted 40 health outcomes spanning medical conditions, treatments, lifestyle and demographics. For six core cardiometabolic and kidney conditions, it outperformed a model of age, sex and body mass index and existing PPG foundation models, with a mean area under the receiver operating characteristic curve (AUROC) of 0.768 (95% CI, 0.754, 0.781) in held-out participants and 0.750 (0.711, 0.788) across the five available conditions in an independent test set excluded from model development. Discrimination was similar across skin tones (mean AUROC 0.764 for Fitzpatrick types
    
[^128]: CoG-Bio：适配视觉基础模型以实现结构化超声生物测量

    CoG-Bio:Adapting Vision Foundation Models for Structured Ultrasound Biometry

    [https://arxiv.org/abs/2612.01347](https://arxiv.org/abs/2612.01347)

    提出CoG-Bio框架，将冻结的DINOv3视觉基础模型通过两个互补的低秩适配预测器（MRP与IAP）适配为单一多任务系统，实现覆盖胎儿、心脏和血管解剖的九项超声生物测量任务的精确标志点定位与一致测量几何。

    

    准确的超声生物测量是胎儿生长评估和心脏测量的基础，需要对标志点进行精确定位，并且这些标志点必须在不同图像间形成一致的测量几何结构。视觉基础模型提供了强大的通用特征，但要将其转化为可靠的测量工具，需要针对每个临床任务的结构化输出进行适配。本文提出CoG-Bio，将冻结的DINOv3基础编码器适配为单一多任务系统，用于涵盖胎儿、心脏和血管解剖结构的九项超声生物测量任务。该编码器的两个低秩适配——合并精炼预测器（MRP）和独立适配预测器（IAP）——以不同的训练历史和监督权重进行训练，从而产生互补的标志点配置。对于每张图像，每个预测器在固定翻转和裁剪策略下的视图不一致性设定了一个有界的……（摘要在此处被截断）

    arXiv:2612.01347v1 Announce Type: cross  Abstract: Accurate ultrasound biometry underpins fetal growth assessment and cardiac measurement. It requires landmarks that are localized precisely. These landmarks must also form consistent measurement geometry across images. Vision foundation models provide strong general-purpose features, but turning them into reliable measurement tools requires adapting them to the structured outputs of each clinical task. In this paper, we present CoG-Bio, which adapts a frozen DINOv3 foundation encoder into a single multi-task system for nine ultrasound biometry tasks spanning fetal, cardiac and vascular anatomy. Two low-rank adaptations of this encoder, a merge-refined predictor (MRP) and an independently adapted predictor (IAP), are trained with distinct histories and supervision weights, so that they produce complementary landmark configurations. For each image, the view disagreement of each predictor under fixed flip and crop policies sets a bounded f
    
[^129]: 边界准确性无法预测分级正确性：关于睑板腺分割的受控误差注入研究、指标审计与预注册验证结论

    Boundary Accuracy Does Not Predict Grading Correctness: A Controlled Error-Injection Study, Metric Audit and Pre-Registered Verdict on Meibomian Gland Segmentation

    [https://arxiv.org/abs/2612.01345](https://arxiv.org/abs/2612.01345)

    该研究通过在 999 个真值掩码上注入 17 类受控误差（33,277 次试验）并辅以预注册的决策感知损失测试，证明睑板腺分割的边界精度指标（如 Dice/IoU）并不能预测 MGD 临床分级的正确性，呼吁该领域转向决策感知的评估与训练方式。

    

    背景：睑板腺功能障碍（MGD）依据红外睑板腺成像中腺体缺失的比例进行分级，然而深度分割模型的研究几乎全部以 Dice/IoU 指标进行报告。该领域从未系统地探究过更好的分割指标是否真的会改变临床分级结果。方法：我们在 MGD-1K 数据集（999 张图像、338 名患者）上，采用患者级 5 折交叉验证、双随机种子的协议训练了四种架构（包括我们提出的步长为 4 的高分辨率融合解码器 MGD-Former，以及 UNet、AttentionUNet、SegResNet），共获得 40 组配对实验；随后开展了四项无需新数据的分析：单标量通道的样本内理论上界；对 999 个真值掩码施加 17 种受控扰动（共 33,277 次试验），测量每类误差导致的分级翻转率；七种指标与决策正确性之间的跨运行秩相关分析；以及一项预注册的决策感知损失测试（三组，共 30 次运行）。结果：（1）单标量通道……（摘要原文在此处截断）

    arXiv:2612.01345v1 Announce Type: cross  Abstract: Background. Meibomian gland dysfunction (MGD) is graded by the proportion of gland dropout on infrared meibography, yet deep segmentation models are reported almost exclusively with Dice/IoU. The field has never systematically asked whether a better segmentation metric actually changes the clinical grade. Methods. We train four architectures (our stride-4 high-resolution fusion decoder MGD-Former plus UNet, AttentionUNet, SegResNet) under a patient-level 5-fold, 2-seed protocol on MGD-1K (999 images, 338 patients), giving 40 paired runs, then run four analyses needing no new data: an in-sample oracle bound for the single-scalar channel; 17 controlled perturbations on 999 ground-truth masks (33,277 trials) measuring the grade-flip rate of each error class; cross-run rank correlation between seven metrics and decision correctness; and a pre-registered test of a decision-aware loss (three arms, 30 runs). Results. (1) The single-scalar cha
    
[^130]: 小分子机器学习的可靠评估

    Reliable evaluation for small molecule machine learning

    [https://arxiv.org/abs/2612.01328](https://arxiv.org/abs/2612.01328)

    该论文提出基于最大公共边子图（MCES）距离的交叉验证划分方法，使小分子模型的评估更贴近真实应用领域，揭示了现有划分方法的数据泄露风险，并发现强基线模型在常用数据集上优于大多数基础模型。

    

    交叉验证（CV）使我们能够评估用于小分子性质预测的机器学习模型的泛化能力。然而，检验评估结果能否推广到目标应用领域并非易事。我们提出了一种方法，可以将小分子的任意交叉验证划分与任意选定的应用领域进行比较。我们发现，现有的划分方法所产生的测试集远离应用领域，且容易发生数据泄露。随后，我们提出了一种基于最大公共边子图（MCES）距离的新划分方法，并证明由此得到的交叉验证划分与生物分子应用领域更加吻合。我们在不同划分上评估了五个基线模型和九个基础模型，发现最强的基线模型在常用实验数据集上的表现持续优于除四个基础模型之外的所有基础模型。所有模型在MCES划分上的AUROC均出现约0.06和0.1的下降，表明……

    arXiv:2612.01328v1 Announce Type: new  Abstract: Cross-validation (CV) allows us to assess the generalizability of machine learning models for small molecule property prediction. Yet, checking whether evaluation results carry over to the target application domain is non-trivial. We introduce a method for comparing any CV split of small molecules against any chosen domain of application. We find that existing splitting methods produce test sets far from the application domain and are prone to data leakage. Next, we introduce a new splitting method based on Maximum Common Edge Subgraph (MCES) distances, and show that resulting CV splits align much better with the application domain of biomolecules. We evaluate five baseline and nine foundation models on different splits, and find that the strongest baseline consistently outperforms all but four of the foundation models on commonly used experimental datasets. All models show a drop of about 0.06 and 0.1 AUROC for MCES splits, indicating t
    
[^131]: LatentMoE 的谱控制

    Spectral Control for LatentMoE

    [https://arxiv.org/abs/2612.01316](https://arxiv.org/abs/2612.01316)

    本文将 Spectron 的谱范数控制方法扩展到 LatentMoE 架构，通过考虑专家间低秩因子的共享特性并自适应调节学习率来稳定大规模训练，在三个模型规模上相比 Muon 将验证困惑度降低了 1.3%–1.5%。

    

    混合专家架构在仅对每个词元激活一部分参数的同时增加了模型容量。LatentMoE 通过将专家计算与通信转移至低维潜在空间来重新审视这一设计，但其因式分解的专家路径在大规模场景下可能变得不稳定。我们观察到，LatentMoE 的有效专家权重是低秩矩阵乘积，且其因子在各专家之间共享。这一观察将 LatentMoE 与稠密 Transformer 的低秩预训练联系起来，在后者的研究中，Spectron（Janson et al., 2026b）通过学习率自适应来控制有效权重矩阵更新的谱范数，从而稳定训练。这启发我们将 Spectron 自然地扩展到 LatentMoE，并考虑专家间因子的共享特性。在三个模型规模上，我们的扩展方法相对 Muon 在 0.4B-A0.1B、1.4B-A0.3B 和 2.5B-A0.5B 规模下分别将留出验证集困惑度降低了 1.4%、1.5% 和 1.3%。

    arXiv:2612.01316v1 Announce Type: new  Abstract: Mixture-of-Experts (MoE) architectures increase model capacity while activating only a subset of parameters for each token. LatentMoE revisits this design by moving expert computation and communication to a lower-dimensional latent space, but its factorized expert path can become unstable at large scale. We observe that LatentMoE's effective expert weights are low-rank matrix products with factors shared across experts. This connects LatentMoE to low-rank pretraining of dense Transformers, where Spectron (Janson et al., 2026b) stabilizes training by controlling the spectral norm of updates to the effective weight matrices through learning-rate adaptation. This motivates a natural extension of Spectron to LatentMoE that accounts for the sharing of factors across experts. Across the three model scales, our extension reduces held-out validation perplexity relative to Muon by 1.4%, 1.5%, and 1.3% at 0.4B-A0.1B, 1.4B-A0.3B, and 2.5B-A0.5B, re
    
[^132]: 基于自然语言的验证数值计算：教会小语言模型编写地下水流求解器

    Verified Numerics from Natural Language: Teaching a Small Language Model to Write Groundwater-Flow Solvers

    [https://arxiv.org/abs/2612.01303](https://arxiv.org/abs/2612.01303)

    小语言模型通过在廉价程序化生成、并经收敛性验证器数值验证的求解器数据上微调，能够从纯英文问题描述中编写出正确的地下水流数值求解器，性能可媲美更大的模型。

    

    大型语言模型（LLM）能够编写仿真代码，但一个能够运行的求解器仍可能以错误的收敛速率收敛，或收敛到错误的答案。我们证明，当小型开源模型在廉价、程序化生成且经数值验证的数据上训练时，能够从纯英文问题描述中学会编写正确的求解器。针对具有非均质和各向异性渗透率、水井以及混合边界条件的二维稳态达西流，一个生成器生成带有二阶有限体积求解器的问题，而一个收敛性验证器在两套网格上运行每个求解器，并检查其误差与观测收敛阶。在2000个正确求解器和1857个变异体的运行中，该验证器没有拒绝任何正确的求解器，且仅接受0.5%的变异体，而仅依靠执行和质量平衡检查则会接受超过94%的变异体。在2000个经验证的求解器上微调的Qwen3-8B模型，在分布内测试问题上的通过率为99.7±0.3%，在保留组合测试问题上的通过率为99.8±0.3%，与GPT-6.2 Sol持平。

    arXiv:2612.01303v1 Announce Type: cross  Abstract: Large language models (LLMs) can write simulation code, yet a solver that runs may still converge at the wrong rate or to the wrong answer. We show that a small open model learns to write correct solvers from plain-English problem statements when it is trained on cheap, programmatically generated and numerically verified data. For two-dimensional steady Darcy flow with heterogeneous and anisotropic conductivity, wells and mixed boundary conditions, a generator produces problems with second-order finite-volume solvers, and a convergence verifier runs every solver on two grids and checks its error and observed order. On 2000 correct and 1857 mutant runs the verifier rejects no correct solver and accepts 0.5% of mutants, where execution and mass-balance checks accept over 94%. Qwen3-8B fine-tuned on 2000 verified solvers passes 99.7$\pm$0.3% of in-distribution and 99.8$\pm$0.3% of held-out-combination test problems, level with GPT-6.2 Sol
    
[^133]: 回忆先于瞥见：一种基于记忆的移动设备端云协同在线视频理解系统

    Recall Before Glimpse: A Memory-based Device-Cloud Collaborative System for Online Video Understanding on Mobile Devices

    [https://arxiv.org/abs/2612.01295](https://arxiv.org/abs/2612.01295)

    提出了Muse——一种基于记忆的设备-云协同系统，通过持续维护查询无关视觉标记的紧凑云端记忆，优先从记忆生成响应、仅在必要时上传额外帧，从而在受限上行带宽下实现移动设备上高效的在线视频理解。

    

    视频大语言模型在在线视频理解任务中展现出强大的能力，并越来越多地被部署到移动网络应用中。现有的端云协同系统在查询到达时，选择并上传与查询相关的帧到云端服务器，而非传输整个视频流。然而，当部署在移动设备上时，这些系统会出现严重的性能下降，因为它们在受限的上行带宽上不加区分地为每个查询上传所选帧。为应对这一挑战，本文提出了Muse，一种基于记忆的设备-云协同系统，用于高效的在线视频理解。Muse持续维护一个紧凑的云端记忆，其中存储与查询无关的视觉标记。对于每个查询，Muse首先尝试从云端记忆生成响应，仅在必要时才从移动设备选择并上传额外的帧。（摘要在此处被截断）

    arXiv:2612.01295v1 Announce Type: cross  Abstract: Video Large Language Models (VideoLLMs) have demonstrated strong capabilities in online video understanding tasks and are increasingly deployed in mobile web applications. Existing edge-cloud collaborative systems select and upload query-relevant frames to cloud servers instead of transmitting the entire video stream upon query arrival. However, when deployed on mobile devices, these systems suffer severe performance degradation because they indiscriminately upload selected frames for every query over constrained uplink bandwidth. To address this challenge, this paper proposes Muse, a memory-based device-cloud collaborative system for efficient online video understanding. Muse continuously maintains a compact cloud memory of query-irrelevant visual tokens. For each query, Muse first attempts to generate a response from the cloud memory and only selects and uploads additional frames from the mobile device when necessary. To realize this
    
[^134]: 面向域持续医学图像分割的因果调整数据增强

    Causality-Adjusted Data Augmentation for Domain Continual Medical Image Segmentation

    [https://arxiv.org/abs/2612.01293](https://arxiv.org/abs/2612.01293)

    提出CauAug框架，通过TDAHS因果干预策略将局部纹理和域特定特征识别为混杂因素，并配合CKNet和FTGen两种因果性数据增强方法，同时消除域持续医学图像分割中新旧知识的偏差。

    

    在域持续医学图像分割中，基于蒸馏的方法通过持续回顾旧知识来缓解灾难性遗忘问题。然而，由于混杂因素的存在，这些方法往往同时对新知识和旧知识产生偏差，这可能损害分割性能。为了解决这些偏差，我们提出了因果调整数据增强（CauAug）框架，引入了一种名为纹理-域调整混合方案（TDAHS）的新型因果干预策略，以及两种针对因果性的数据增强方法：跨核网络（CKNet）和傅里叶变换生成器（FTGen）。(1) TDAHS 建立了一个域持续因果模型，通过将无关的局部纹理（L）和域特定特征（D）识别为混杂因素，来处理两类知识偏差。它引入了一种混合因果干预，将传统的混杂因素消除方法……

    arXiv:2612.01293v1 Announce Type: cross  Abstract: In domain continual medical image segmentation, distillation-based methods mitigate catastrophic forgetting by continuously reviewing old knowledge. However, these approaches often exhibit biases towards both new and old knowledge simultaneously due to confounding factors, which can undermine segmentation performance. To address these biases, we propose the Causality-Adjusted Data Augmentation (CauAug) framework, introducing a novel causal intervention strategy called the Texture-Domain Adjustment Hybrid-Scheme (TDAHS) alongside two causality-targeted data augmentation approaches: the Cross Kernel Network (CKNet) and the Fourier Transformer Generator (FTGen). (1) TDAHS establishes a domain-continual causal model that accounts for two types of knowledge biases by identifying irrelevant local textures (L) and domain-specific features (D) as confounders. It introduces a hybrid causal intervention that combines traditional confounder elimi
    
[^135]: TKRL：面向领域持续分割中教师模型固有缺陷的定向知识矫正学习

    TKRL: Targeted Knowledge Rectification Learning Against Teacher-Originated Defects in Domain Continual Segmentation

    [https://arxiv.org/abs/2612.01292](https://arxiv.org/abs/2612.01292)

    本文提出TKRL框架，通过探测增强类蒸馏和方差引导的掩码自编码器两个模块，探测并纠正领域持续分割中旧教师模型的知识空白与偏差等固有缺陷，从而避免缺陷传播并缓解灾难性遗忘。

    

    知识蒸馏可以通过将旧模型的知识迁移到新模型，来缓解领域持续分割中的灾难性遗忘问题。然而，现有的基于蒸馏的方法主要强调知识保留，却忽视了旧教师模型中固有的缺陷。因此，这些源自教师模型的缺陷（如知识空白或偏差）会被传播并加剧遗忘。为应对这一挑战，我们提出了定向知识矫正学习框架（TKRL），用于探测和纠正教师模型产生的缺陷。TKRL包含两个模块：1）探测增强类蒸馏（Probe-augmented Class Distillation），通过生成梯度驱动的探测器来发现旧模型中代表性不足的特征，从而通过将隐藏信息蒸馏到新模型中来弥合知识空白；2）方差引导的掩码自编码器（Variance-guided Masked Autoencoder），选择性地掩码并重建关键的高不确定性图像块……（摘要内容被截断）

    arXiv:2612.01292v1 Announce Type: cross  Abstract: Knowledge distillation can mitigate catastrophic forgetting in domain continual segmentation by transferring knowledge from the older model to the newer model. However, existing distillation-based methods primarily emphasize knowledge retention while overlooking inherent defects in the older teacher models. As a result, these teacher-originated defects, such as knowledge gaps or biases, are propagated and exacerbate forgetting. To address this challenge, we propose a Targeted Knowledge Rectification Learning framework (TKRL) to probe and correct teacher-originated defects. TKRL consists of two modules: 1) Probe-augmented Class Distillation, which generates gradient-driven probes to uncover underrepresented features in the older model, thereby bridging knowledge gaps by distilling hidden information into the new model; 2) Variance-guided Masked Autoencoder, which selectively masks and reconstructs critical high-uncertainty patches acros
    
[^136]: 小RRAM，大网络：小型RRAM交叉阵列可执行大型神经网络

    Small RRAM, Large Network: A Small RRAM Crossbar Can Execute Large Neural Networks

    [https://arxiv.org/abs/2612.01290](https://arxiv.org/abs/2612.01290)

    该论文提出一种无需重新编程的框架，通过在单个小型RRAM交叉阵列中存储共享基向量库并以数字方式结合各层系数来执行超出其容量的大型神经网络，同时借助感知变化的正则化器和校准的提前退出机制应对电导变化噪声，从而恢复推理准确率。

    

    将超过RRAM交叉阵列容量的卷积神经网络映射到RRAM交叉阵列上时，通常需要在层与层之间替换权重，因此反复的编程与验证操作可能在推理过程中占据主导地位。我们提出了一种无需重新编程的框架，该框架在单个小型RRAM交叉阵列中存储一个共享基向量库，并通过数字方式将其输出与各层特定的系数相结合，从而实现所有卷积层。由于共享基向量中的电导变化会影响整个网络的计算，我们增加了一个感知变化的正则化器来限制各层的敏感性，并引入经过校准的提前退出机制，当持续的有噪声计算更可能损害而非改善预测时，提前停止对输入的处理。本研究使用从130nm工艺制造的4千比特（4 kbit）阵列中提取的实测RRAM特性来评估所提出的解决方案。结果表明，所提出的框架始终能将推理准确率恢复到至少……

    arXiv:2612.01290v1 Announce Type: cross  Abstract: Mapping a convolutional neural network that exceeds the RRAM crossbar capacity normally requires replacing weights between layers, so repeated program-and-verify operations can dominate inference. We present a reprogramming-free framework that stores one shared basis bank in a single small RRAM crossbar and digitally combines its outputs with layer-specific coefficients to realize all convolutional layers. Because conductance variations in the shared basis vectors affect computations throughout the network, we add a variation-aware regularizer that limits layer sensitivity, as well as calibrated early exits that stop inputs when continued noisy computation is more likely to harm than improve the prediction. Measured RRAM characteristics extracted from a 4 kbit array fabricated in 130nm technology are used to evaluate the proposed solution. The results show that the proposed framework consistently restores inference accuracy to at least
    
[^137]: 深度矩阵分解的尖锐最坏情况Kurdyka–Łojasiewicz指数

    Sharp worst-case Kurdyka--{\L}ojasiewicz exponents for deep matrix factorization

    [https://arxiv.org/abs/2612.01289](https://arxiv.org/abs/2612.01289)

    本文为深度矩阵分解建立了尖锐的最坏情况KŁ指数，在无需平衡性假设、仅要求首尾因子算子范数有界的条件下，证明了指数为 $1-1/(2L)$ 的KŁ不等式，并证明当每层维度超过目标秩时该指数是精确的。

    

    我们为深度矩阵分解建立了尖锐的最坏情况Kurdyka–Łojasiewicz（KŁ）指数。对于目标矩阵 $M$ 非零的损失函数 $H(W)=\|W_L\cdots W_1-M\|_{\mathrm F}^2$，我们证明了具有指数 $1-1/(2L)$ 和显式常数的KŁ不等式，当第一个和最后一个因子 $W_1$ 与 $W_L$ 的算子范数有界时，该不等式在损失足够小时一致成立。这一结果不需要平衡性假设，也不需要对中间因子的界的约束。当每一层维度都超过 $\operatorname{rank}(M)$ 时，该指数是尖锐的。当最小层宽度等于 $\mathrm{rank}(M)$ 时，不等式以指数 $1/2$ 成立。数值实验展示了深度、初始化和算法方案如何影响收敛行为，揭示了观测到的收敛速率与我们的尖锐最坏情况预测密切吻合的情形。

    arXiv:2612.01289v1 Announce Type: new  Abstract: We establish sharp worst-case Kurdyka--{\L}ojasiewicz (K{\L}) exponents for deep matrix factorization. For the loss $H(W)=\|W_L\cdots W_1-M\|_{\mathrm F}^2$ with nonzero target $M$, we prove a K{\L} inequality with exponent $1-1/(2L)$ and explicit constants, valid uniformly at sufficiently small loss when the first and last factors, $W_1$ and $W_L$, have bounded operator norm. No balancedness assumptions or bounds on intermediate factors are required. The exponent is sharp when every layer dimension exceeds $\operatorname{rank}(M)$. When the smallest layer width equals $\mathrm{rank}(M)$, the inequality holds with exponent $1/2$. Numerical experiments illustrate how depth, initialization, and algorithmic schemes influence convergence behavior, revealing regimes in which observed convergence rates closely match our sharp worst-case predictions.
    
[^138]: CARVE：具有任务感知重计算与KV缩放的高效缓存融合RAG

    CARVE: Efficient Cache-Fused RAG with Task-Aware Recomputation and KV-Scaling

    [https://arxiv.org/abs/2612.01288](https://arxiv.org/abs/2612.01288)

    CARVE是一个KV缓存重用系统，通过任务感知的文本块对级跨块修复、选择性重计算和KV缩放，在保留关键跨块交互的同时大幅降低RAG的首token生成延迟并提升缓存重用效率。

    

    检索增强生成（RAG）通过将检索到的上下文纳入提示词来提升大语言模型（LLM）的生成质量。然而，全提示词预填充（即处理完整的RAG提示词）随着检索上下文的增长而变得越来越昂贵，从而增加了首token生成时间（TTFT）。现有系统通过独立预填充检索到的文本块并在请求时拼接其缓存的KV状态来降低这一成本，但这种方法忽略了跨文本块的交互。近期的系统通过token级别的选择性重计算来部分修复这些交互，即重计算一部分token位置，同时重用其余缓存的KV状态。然而，这种基于位置的筛选可能遗漏与任务相关的跨文本块交互，还会破坏连贯的上下文，同时被重用的内容可能分散生成过程的注意力。为解决这些局限，我们提出了CARVE，一个在文本块对（chunk-pair）层面执行任务感知跨块修复的KV缓存重用系统……（摘要在此处截断）

    arXiv:2612.01288v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) improves LLM generation quality by incorporating retrieved context into prompts. However, full-prompt prefill, which processes the complete RAG prompt, becomes increasingly expensive as the retrieved context grows, increasing time-to-first-token (TTFT). Existing systems reduce this cost by prefilling retrieved chunks independently and stitching their cached KV states at request time, but this omits cross-chunk interactions. Recent systems partially repair these interactions through token-level selective recomputation, recomputing a subset of token positions while reusing the remaining cached KV states. However, such position-wise selection may miss task-relevant cross-chunk interactions. It can also fragment coherent context, while reused content can distract generation.   To address these limitations, we present CARVE, a KV-cache reuse system that performs task-aware cross-chunk repair at chunk-pair 
    
[^139]: 通过修正方程感知学习加速动力系统仿真

    Accelerating Dynamical Systems Simulation via Modified-Equation-Aware Learning

    [https://arxiv.org/abs/2612.01280](https://arxiv.org/abs/2612.01280)

    MEAL 通过后向误差分析在训练阶段让向量场匹配所选积分器的修正方程，使推理时使用廉价的低阶积分器即可达到高阶精度，并针对分子动力学证明了蛙跳积分固有的动量相关误差可通过处理型蛙跳积分器消除。

    

    学习得到的动力系统模型通常被训练为匹配连续时间的向量场，因此其仿真会继承积分器的离散化误差，并且需要很小的时间步长。我们提出修正方程感知学习，将这一代价从推理阶段转移到训练阶段。利用后向误差分析，MEAL 训练向量场，使得所选积分器的修正方程（而非向量场本身）在指定的时间步长下匹配目标动力学。额外的导数仅在训练期间计算，因此在推理时可以使用廉价的低阶积分器，同时达到更高阶方法的精度。对于分子动力学（其中仅学习势能函数），我们证明蛙跳积分会留下一种任何势能都无法消除的依赖于动量的误差，并展示了一种经过处理的蛙跳积分器可以消除该误差，使得使用……训练的势能能够达到四阶精度。（注：原文摘要在此处截断）

    arXiv:2612.01280v1 Announce Type: new  Abstract: Learned dynamical models are usually trained to match the continuous-time vector field, so their simulations inherit the discretization error of the integrator and require small timesteps. We propose Modified-Equation-Aware Learning (MEAL), which moves this cost from inference to training. Using backward error analysis, MEAL trains the vector field so that the modified equation of the chosen integrator, rather than the field itself, matches the target dynamics at a prescribed timestep. The additional derivatives are computed only during training, so a cheap low-order integrator can be used at inference while achieving the accuracy of a higher-order method. For molecular dynamics, where only the potential is learned, we prove that leapfrog integration leaves a momentum-dependent error that no potential can cancel, and show that a processed leapfrog integrator removes it, making fourth-order accuracy attainable with a potential trained on 
    
[^140]: SGCT：基于导向响应函数时间序列进行声源计数的球面GCN-Transformer网络

    SGCT: Spherical GCN-Transformer for Acoustic Source Counting on Time series of Steered Response Functions

    [https://arxiv.org/abs/2612.01279](https://arxiv.org/abs/2612.01279)

    提出SGCT端到端架构，直接从复值导向响应函数图中估计声源数量，结合图卷积网络捕获空间几何和Transformer编码器建模时间动态，在高混响环境中取得0.919的宏F1分数，显著优于经典方法。

    

    估计同时存在的声源数量是空间音频处理的一项基础步骤，但在高混响环境中仍然具有挑战性。虽然近期的深度学习方法利用了球面麦克风阵列，但它们主要依赖于仅含幅度的空间功率图，从而丢弃了入射声场的相位信息。我们提出了SGCT（Spherical GCN-Transformer，球面GCN-Transformer），这是一种端到端架构，可以直接从复值的导向响应函数（SRF）图中估计声源数量。该模型将SRF投影到经HEALPix离散化的球面上，使用图卷积网络（GCN）来捕获空间几何结构，并使用Transformer编码器来建模帧间的时间动态。在模拟混响场景上的实验结果表明，保留相位信息并利用球面图卷积可以获得0.919的宏F1分数，显著优于经典估计方法。

    arXiv:2612.01279v1 Announce Type: cross  Abstract: Estimating the number of concurrent sound sources is a fundamental step for spatial audio processing, yet it remains challenging in highly reverberant environments. While recent deep learning methods utilize spherical microphone arrays, they predominantly rely on magnitude-only spatial power maps, discarding the phase information of the incident sound field. We propose SGCT (Spherical GCN-Transformer), an end-to-end architecture that estimates source counts directly from complex-valued Steered Response Functional (SRF) maps. The model projects the SRF onto a HEALPix-discretized sphere, using a Graph Convolutional Network (GCN) to capture spatial geometry and a Transformer encoder to model temporal dynamics across frames. Experimental results on simulated reverberant scenes demonstrate that retaining phase information and leveraging spherical graph convolutions yields a macro F1 score of 0.919, significantly outperforming classical esti
    
[^141]: 不完美过程奖励的代价：偏差下限与有限预算反转

    The Price of Imperfect Process Rewards: Bias Floors and Finite-Budget Reversals

    [https://arxiv.org/abs/2612.01277](https://arxiv.org/abs/2612.01277)

    本文从理论上证明了不完美过程奖励模型与无偏结果反馈之间存在有限预算下的极小极大遗憾反转：小预算时过程反馈更优、大预算时结果反馈更优，且交叉预算规模随步数H和偏差b按Θ(H²/b²)缩放。

    

    学习得到的过程奖励模型（PRM）会在每个步骤提供反馈，但其奖励估计可能不准确，这会导致次优策略。我们在相同的下游rollout预算下，比较了基于固定PRM的策略学习与基于无偏结果反馈的策略学习。在PRM能保留大多数偏好的任务族上，我们通过匹配的上下界建立了一种反转现象：在较小的正预算下，过程反馈具有更小的极小极大遗憾，而在大预算下，结果反馈具有更小的极小极大遗憾。当转移模型未知时，过程学习器的极小极大遗憾会下降至一个精确的偏差下限。我们的下界考虑了转移估计误差，即使动作对转移概率的影响任意微小，这种反转依然成立。在已知转移模型的任务族中，对于H步的轨迹，交叉预算的规模为Θ(H²/b²)（b为最大过程奖励偏差）……

    arXiv:2612.01277v1 Announce Type: cross  Abstract: A learned process reward model (PRM) provides feedback at each step, whereas its reward estimates may be inaccurate, which can lead to suboptimal policies. We compare policy learning from a fixed PRM with learning from unbiased outcome feedback under the same downstream rollout budget. On task families where the PRM preserves most preferences, we establish a reversal through matching bounds: process feedback has lower minimax regret at small positive budgets, while outcome feedback has lower minimax regret at large budgets. With an unknown transition model, the minimax regret of the process learner decreases toward an exact bias floor. Our lower bound accounts for the transition estimation error, establishing the reversal even when actions have an arbitrarily small effect on transition probabilities. In the known-transition family, for trajectories of $H$ steps, the crossover budget scales as $\Theta(H^2/b^2)$ for the largest process r
    
[^142]: 基于 DiLoCo 的分布式 MoE 预训练：低频同步下的路由稳定性

    Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization

    [https://arxiv.org/abs/2612.01273](https://arxiv.org/abs/2612.01273)

    该论文系统评估了 MoE 语言模型在低通信分布式训练方法 DiLoCo 下的预训练表现，发现 MoE 相比同等激活规模的稠密模型仅需付出很小的额外代价（验证损失约 0.02–0.03），表明在低频同步下专家路由具有较好的稳定性。

    

    在多台机器上训练大模型时，性能往往受限于机器之间的通信量。DiLoCo 等低通信方法让每个工作节点先独立训练许多步，然后再对各节点学到的参数进行平均。混合专家模型在这种方式下似乎风险较高：每个 token 只访问少数几个专家，因此各工作节点在所用专家上可能发生漂移，而参数平均可能破坏负载均衡与专家分工。我们在 FineWeb-Edu 数据集上，采用 DiLoCo 风格的数据并行（2 或 4 个工作节点）、16 到 256 步的同步间隔、两种负载均衡方法，以及覆盖路由器、MoE 层和共享层的多种同步划分方案，预训练了一个小型 MoE 语言模型（78M 参数，每个 token 激活 17M），并与同等激活规模的稠密模型进行对比（共 35 次实验）。四项发现尤为突出：(1) 在 DiLoCo 下，MoE 相比稠密模型所付出的额外代价很小（在验证损失上仅为 0.02–0.03）。

    arXiv:2612.01273v1 Announce Type: cross  Abstract: Training a large model across many machines is often limited by how much those machines can talk to each other. Low-communication methods such as DiLoCo let each worker train on its own for many steps and only then average what the workers have learned. Mixture-of-Experts (MoE) models look like a risky fit for this: each token visits only a few experts, so workers might drift apart in which experts they use, and averaging might upset load balance and expert roles. We pretrain a small MoE language model (78M parameters, 17M active per token) on FineWeb-Edu with DiLoCo-style data parallelism across 2 or 4 workers, sync intervals of 16 to 256 steps, two load-balancing methods, and several sync splits across the router, MoE layers, and shared layers, compared against a dense model of the same active size (35 runs in all). Four findings stand out. (1) The extra cost an MoE pays under DiLoCo beyond a dense model is small (0.02-0.03 in valida
    
[^143]: TARS：基于强化学习的可复用子任务可迁移组装

    TARS: Transferable Assembly of Reusable Subtasks via Reinforcement Learning

    [https://arxiv.org/abs/2612.01269](https://arxiv.org/abs/2612.01269)

    TARS 通过强化学习中的复合奖励函数，使视觉语言模型能够动态组装可复用、格式可验证的子任务，在无需人工标注轨迹或语义验证器的情况下实现可自动检查的组合推理并具备跨任务迁移能力。

    

    我们提出了 TARS（可复用子任务的可迁移组装），这是一种基于强化学习的方法，使视觉语言模型（VLM）能够通过动态组装可复用、格式可验证的子任务序列来解决复杂问题。为了解决中间步骤监督信号稀缺这一组合推理中的核心挑战，TARS 采用了一种复合奖励函数，将最终答案的准确性与中间子任务输出的结构遵循程度相结合。这一设计鼓励模型将复杂问题分解为经过解析、符合格式的片段，从而有效地将推理转化为一个可自动检查的过程，而无需昂贵的人工标注推理轨迹或外部语义验证器。我们在分割、计数和空间视觉问答（VQA）基准上评估了跨任务迁移性能。在多个训练种子和两个 VLM 主干模型上的结果表明……

    arXiv:2612.01269v1 Announce Type: new  Abstract: We introduce TARS (Transferable Assembly of Reusable Subtasks), a reinforcement learning-based approach that enables Vision-Language Models (VLMs) to solve complex problems by dynamically assembling sequences of reusable, format-verifiable subtasks. To address the scarcity of supervisory signals for intermediate steps, which is the core challenge in compositional reasoning, TARS employs a composite reward function that couples final-answer accuracy with the structural adherence of intermediate subtask outputs. This design encourages the model to decompose complex problems into parsed, format-compliant segments, effectively turning reasoning into an automatically checkable process without requiring costly human-annotated traces or external semantic verifiers. We evaluate cross-task transfer performance across segmentation, counting, and spatial VQA benchmarks. Our results across multiple training seeds and two VLM backbones demonstrate th
    
[^144]: 混合语言模型中RNN与Transformer如何分工？

    How Do RNNs and Transformers Divide Labor in Hybrid Language Models?

    [https://arxiv.org/abs/2612.01267](https://arxiv.org/abs/2612.01267)

    揭示了混合语言模型中线性RNN通过链式局部移位与跨块状态传输构建消歧键、全局注意力读取值形成分工的机制，并据此设计出将循环状态存储从48.0 MiB降至12.4 MiB、同时与Qwen3.5-4B保持98%以上下一词元一致率的HybridGDN-FLA架构。

    

    混合语言模型将线性RNN与全局注意力交错使用以减少KV缓存内存。在受控预训练和Qwen3.5检索探针实验中，上游RNN通过将局部移位（lag-1）与跨块状态传输（lag-0）链式组合来构建消歧后的键，而全局注意力则读取相应的值。一个简化的优化模型表明，快速的循环捷径会削弱跨层电路的训练信号，并提高使未成形电路失稳所需的局部移位强度。在五种子对比实验中，采用查询分割的标量门控ShortConv-2取得了最低的远距离代码困惑度，状态探针将较低能量的循环模式与多跳检索关联起来。HybridGDN-FLA将双边Ruiz均衡与单次传递更新相结合，把循环状态存储从48.0 MiB降至12.4 MiB，同时与未压缩的Qwen3.5-4B保持98.78%和98.80%的宏观top-1下一个词元一致率。

    arXiv:2612.01267v1 Announce Type: new  Abstract: Hybrid language models interleave linear RNNs with global attention to reduce KV-cache memory. Across controlled pretraining and Qwen3.5 retrieval probes, upstream RNNs compose disambiguated keys by chaining local shifts (lag-1) with cross-chunk state transport (lag-0), and global attention reads the corresponding values. A reduced optimization model shows that a fast recurrent shortcut weakens the training signal to the cross-layer circuit and raises the local shift strength needed to destabilize the unformed circuit. Scalar-gated ShortConv-2 with query splitting achieves the lowest distant code perplexity in our five-seed comparison, and state probes associate lower-energy recurrent modes with multi-hop retrieval. HybridGDN-FLA pairs bilateral Ruiz equilibration with single-pass updates, reducing recurrent state storage from 48.0 to 12.4 MiB while retaining 98.78% and 98.80% macro top-1 next-token agreement with uncompressed Qwen3.5-4B
    
[^145]: 基于液态强化学习的RIS赋能无线网络波束跟踪

    Liquid Reinforcement Learning-Based Beamtracking in RIS-empowered Wireless Networks

    [https://arxiv.org/abs/2612.01265](https://arxiv.org/abs/2612.01265)

    本文创新性地将液态神经网络与脉冲神经网络引入强化学习框架，将RIS相位自适应建模为一步超前预测控制，实现动态无线环境下的预测性波束跟踪，并基于射线追踪仿真建立了系统的评估方法。

    

    移动无线信道的时变、非平稳特性，以及RIS控制器受能量与时延需求的约束，构成了从传统人工神经网络向类脑模型的范式转变，这类类脑模型能够原生地处理时变信号。本文利用液态神经网络（LNN）和脉冲神经网络（SNN），建立了一个强化学习（RL）框架，用于在动态无线环境中对可重构智能表面（RIS）进行预测性波束跟踪。所提出的框架将RIS相位自适应问题表述为一步超前预测控制，其中执行器仅观察移动用户的近期轨迹，并根据用户到达的下一个位置进行评分。基于动态城市场景的射线追踪端到端仿真，建立了系统且公平的评估方法。对比分析隔离了LNN、SNN的影响。

    arXiv:2612.01265v1 Announce Type: cross  Abstract: The temporal, non-stationary nature of mobile wireless channels, constrained by energy and latency requirements RIS controllers, constitute a paradigm shift from conventional artificial neural networks towards brain-inspired models that natively process time-varying signals. In this paper, we leverage liquid neural networks (LNNs) and spiking neural networks (SNNs) to establish a reinforcement learning (RL) framework that performs predictive beam tracking of reconfigurable intelligent surfaces (RISs) in dynamic wireless environments. The proposed framework formulates RIS phase adaptation as onestep-ahead predictive control, in which the actor observes only the recent trajectory of a mobile user and is scored at the position the user reaches next. A systematic and fair evaluation methodology is established based on ray-tracing end-to-end simulation of a dynamic urban environment. The comparative analysis isolates the impact of LNN, SNN 
    
[^146]: AttnEx：具有逐层头分配与流式Top-k选择的稀疏注意力索引

    AttnEx: Sparse-Attention Indexing with Per-Layer Head Allocation and Streaming Top-k

    [https://arxiv.org/abs/2612.01233](https://arxiv.org/abs/2612.01233)

    AttnEx根据各层注意力覆盖率自适应分配索引器头数，并将键评分与精确top-k选择融合为流式处理，仅用约15个头即可达到64/32头索引器的质量，同时加速长上下文推理并节省GPU显存。

    

    arXiv:2612.01233v1 公告类型：交叉  摘要：可训练稀疏注意力通过在每层中使用多头索引器为每个查询选择固定数量的键k，从而降低长上下文推理成本。然而，现有索引器仍以统一头数对所有前序键进行评分，导致长预填充（prefill）阶段计算密集，并且其评分矩阵还会与键值（KV）缓存争夺GPU显存。已有方法通过跨层复用或粗粒度块过滤来减少评分开销，但两者都可能遗漏相关键。AttnEx根据每层的注意力覆盖率（即被选中键所捕获的注意力概率质量占比）为该层索引器分配合适的规模。此外，AttnEx将键评分与精确top-k选择融合，仅写入存活的候选键。相比DeepSeek-V3.2的64个头和GLM-5.1的32个头，AttnEx仅需每层约15个头，就能在八个128K token基准测试上保持与原始索引器相当的质量。在八块H200 GPU上的vLLM中，AttnEx加速了首token生成时间（TTFT）……

    arXiv:2612.01233v1 Announce Type: cross  Abstract: Trainable sparse attention reduces long-context inference cost by using a multi-head indexer to select a fixed number of keys k per query in each layer. The indexer still scores every preceding key with a uniform head count, making long prefill compute-intensive, and its score matrix competes with the key-value (KV) cache for GPU memory. Existing methods reduce scoring through cross-layer reuse or coarse block filtering, but either can miss relevant keys. Attention Express (AttnEx) sizes each layer's indexer by its attention coverage, the share of attention probability mass captured by the selected keys. AttnEx also fuses key scoring with exact top-k selection and writes only surviving candidates. With about 15 heads per layer instead of 64 in DeepSeek-V3.2 and 32 in GLM-5.1, AttnEx keeps quality comparable to the original indexers on eight 128K-token benchmarks. In vLLM on eight H200 GPUs, AttnEx speeds up time to first token (TTFT) b
    
[^147]: 期望批量最优传输计划的精确误差渐近性：半离散情形

    Sharp error asymptotics for expected batch optimal transport plans: the semidiscrete case

    [https://arxiv.org/abs/2612.01230](https://arxiv.org/abs/2612.01230)

    本文首次确定了半离散情形下小批量最优传输中期望批量计划与总体最优计划之间误差的精确渐近速率，证明平方 2-Wasserstein 误差乘以 $k^{3/2}$ 收敛到由 Laguerre 单元、源密度与对偶权重协方差决定的显式常数 $4\Lambda/(3\sqrt{\pi})$。

    

    小批量最优传输通过求解一个小型分配问题将 $k$ 个源样本与 $k$ 个目标样本进行配对，并被广泛用于为流匹配构建耦合。期望批量计划与总体最优计划之间存在差异，而目前关于该误差的可用上界与平方 Wasserstein 距离在 $k^{-2}$ 到 $k^{-1/2}$ 之间的任意衰减速率都相容。我们考虑 $\mathbb{R}^d$ 上满足可积性条件的光滑对数凹源分布（包括高斯分布）以及有限支撑的目标分布，并确定了该误差的精确渐近行为：期望批量计划与最优计划之间的平方 2-Wasserstein 距离乘以 $k^{3/2}$ 后收敛到 $4\Lambda/(3\sqrt{\pi})$，其中 $\Lambda$ 是关于最优计划的 Laguerre 单元、单元面上的源密度以及批量对偶权重协方差的显式泛函。维度仅通过 $\Lambda$ 影响该结果。

    arXiv:2612.01230v1 Announce Type: cross  Abstract: Minibatch optimal transport couples $k$ source samples with $k$ target samples by solving a small assignment problem, and is widely used to build couplings for flow matching. The expected batch plan differs from the population optimal plan, and the available bounds on this error are compatible with any rate of decay of the squared Wasserstein distance between $k^{-2}$ and $k^{-1/2}$. We consider a smooth log-concave source on $\mathbb{R}^d$ satisfying an integrability condition (Gaussians included) and a finitely supported target, and determine the exact asymptotic behaviour of the error: $k^{3/2}$ times the squared 2-Wasserstein distance between the expected batch plan and the optimal plan converges to $4\Lambda/(3\sqrt{\pi})$, where $\Lambda$ is an explicit functional of the Laguerre cells of the optimal plan, the source density on their faces, and the covariance of the batch dual weights. The dimension enters only through $\Lambda$.
    
[^148]: 面向安全关键场景生成的联合对抗-反应扩散模型

    Joint Adversarial-Reactive Diffusion for Safety-Critical Scenario Generation

    [https://arxiv.org/abs/2612.01195](https://arxiv.org/abs/2612.01195)

    该论文提出联合对抗-反应扩散模型（JARD），在时间片段内同时生成对抗性机动与相应的规避响应，从而为自动驾驶系统生成更真实、更具挑战性且可规避的安全关键测试场景。

    

    安全关键场景对于评估和改进自动驾驶系统至关重要，但此类场景在真实世界驾驶数据中十分稀缺。现有的场景生成方法通常侧重于诱发对抗性行为，而没有明确考虑相应的规避响应，导致生成的交互可能不需要规避动作，或允许可行的碰撞避免。为解决这一局限性，我们提出了联合对抗-反应扩散（Joint Adversarial-Reactive Diffusion, JARD），该方法在指定的时间片段内联合生成对抗性机动及与之对应的规避响应。JARD 将角色感知采样引导与联合扩散相结合，以制造威胁，使反应式智能体的常规驾驶变得不安全，同时仍使其能够实现碰撞避免。在评估所生成的对抗性机动及其对应规避响应时，JARD 在约 77% 的有效冲突中生成了成功的规避响应……

    arXiv:2612.01195v1 Announce Type: cross  Abstract: Safety-critical scenarios are essential for evaluating and improving autonomous driving systems, yet they are scarce in real-world driving data. Existing scenario generation methods often emphasize inducing adversarial behaviors without explicitly accounting for corresponding evasive responses, resulting in interactions that may not require evasive action or allow feasible collision avoidance. To address this limitation, we propose Joint Adversarial-Reactive Diffusion (JARD), which jointly generates adversarial maneuvers and corresponding evasive responses within designated temporal chunks. JARD combines role-aware sampling guidance with joint diffusion to induce threats that make the reactive agent's nominal driving unsafe while enabling collision avoidance. In evaluating the generated adversarial maneuvers and their corresponding evasive responses, JARD generates successful evasive responses in approximately 77% of valid conflicts, w
    
[^149]: LiSC：病灶尺寸分层压缩分析表明白质高信号分割中Dice保持平稳而小病灶消失

    LiSC: Lesion-Size-Stratified Compression Analysis Shows Small Lesions Vanish While Dice Stays Flat in White Matter Hyperintensity Segmentation

    [https://arxiv.org/abs/2612.01194](https://arxiv.org/abs/2612.01194)

    该研究揭示白质高信号分割模型压缩后Dice系数几乎不变但小病灶召回率大幅下降，提出应采用病灶尺寸分层召回率评估压缩模型，并发现移除U-Net最深阶段在匹配参数下获得最佳小病灶召回率。

    

    将白质高信号（WMH）分割部署在没有GPU的机器上推动了模型压缩的需求。当将一个198万参数的U-Net缩减至12万参数时，Dice相似系数（DSC）仅下降0.016，但小病灶召回率却下降了0.197，这表明DSC掩盖了更大的性能损失。我们在匹配的参数预算下，使用病灶尺寸分层召回率比较了四种压缩方法和一个注意力变体。在压缩方法中，移除U-Net最深的阶段获得了最高的小病灶召回率（0.479），与四倍大小的模型相比无显著差异，且DSC接近未压缩基线。然而，这一收益的代价是其MACs计算量达到均匀宽度缩放的3.4倍；在匹配的计算量下（参数仅为四分之一），召回率的收益被较低的病灶精度所抵消。因此，WMH分割的压缩研究应当在报告DSC的同时报告病灶尺寸分层召回率。

    arXiv:2612.01194v1 Announce Type: cross  Abstract: Deploying white matter hyperintensity (WMH) segmentation on machines without GPUs motivates model compression. When a 1.98 M-parameter U-Net is reduced to 0.12 M parameters, the Dice similarity coefficient (DSC) falls by only 0.016, but small-lesion recall falls by 0.197, showing that DSC hides a much larger loss. We compare four compression families and an attention variant at a matched parameter budget using lesion-size-stratified recall. Removing the deepest U-Net stage gives the highest small-lesion recall (0.479) of the compression families, not significantly different from a four-times-larger model, with DSC close to the uncompressed baseline. This gain costs 3.4 times the MACs of uniform width scaling; at matched compute (and one quarter of the parameters), the recall gain is offset by lower lesion precision. Compression studies for WMH segmentation should therefore report lesion-size-stratified recall alongside DSC.
    
[^150]: FedReCall：联邦LoRA微调中召回客户端特定方向

    FedReCall: Recalling Client-Specific Directions in Federated LoRA Fine-tuning

    [https://arxiv.org/abs/2612.01189](https://arxiv.org/abs/2612.01189)

    提出FedReCall客户端私有插件，通过将联邦LoRA微调中被稀释的客户端特定方向存入私有冻结缓存并借助低秩旁路召回，解决任务异构下方向稀释导致客户端适配信号丢失的问题。

    

    低秩适配使大语言模型的联邦微调能够高效通信，但标准的FedLoRA分别对因子A和B进行平均，而模型更新实际上由它们的乘积ΔW=sBA决定。在任务异构的情况下，本地有用但在客户端间共享性较弱的方向可能在聚合更新中无法得到充分保留；我们将这种选择性衰减称为“方向稀释”。我们通过客户端LoRA更新的奇异方向分析了这一效应，发现低强度方向最容易受到稀释的影响。这些方向被特定客户端反复恢复的现象表明它们是客户端特定的适配信号，而非随机噪声。我们提出FedReCall，这是一个客户端私有的插件，它捕获可观测的稀释差距，将可靠的被稀释方向选择性地存入私有冻结缓存中，并在单批次损失探测器的保护下通过低秩旁路召回这些方向。

    arXiv:2612.01189v1 Announce Type: new  Abstract: Low-rank adaptation (LoRA) enables communication-efficient federated fine-tuning of large language models, but standard FedLoRA averages the factors $A$ and $B$ separately even though the model update is determined by their product $\Delta W=sBA$. Under task heterogeneity, directions that are locally useful but weakly shared across clients may be insufficiently retained in the aggregated update; we call this selective attenuation directional dilution. We analyze this effect through the singular directions of client LoRA updates and find that low-strength directions are most vulnerable to dilution. Their repeated owner-specific recovery suggests client-specific adaptation signals rather than random noise. We propose FedReCall, a client-private plug-in that captures observable dilution gaps, selects reliable diluted directions into a private frozen cache, and recalls them through a low-rank bypass guarded by a single-batch loss probe when 
    
[^151]: 评估Jev式决策模型与LLM裁判在数据选择任务中的表现

    Evaluating Jev-Style Decision Models Against LLM Judges for Data Selection

    [https://arxiv.org/abs/2612.01182](https://arxiv.org/abs/2612.01182)

    该论文首次检验Jev式决策模型输出的概率能否预测其所选数据的质量，并在高质量数据选择任务上将其与各类LLM裁判进行系统比较。

    

    Jev式类型化决策模型能够在单次前向传播中返回类型化问题各选项上的概率分布，并被宣传为无需任务特定训练即可使用、经过校准且运行成本低廉。目前唯一的Jev模型是闭源的，但开源重建版本以及类似的“系统一”模型已相继出现，且这些模型正被越来越多地用来替代LLM裁判。此前研究已在准确性和一致性方面将它们与LLM裁判进行比较，但一个关键问题尚未被检验：它们的概率能否预测其所选数据的质量——即以保留标注者分歧的人类标签来衡量。我们在高质量数据选择这一LLM裁判被广泛使用的基础任务上研究该问题。在两个数据集上，我们比较了托管版Jev模型、四个开源Jev式模型、这些模型各自的主干LLM（分别用作选项读取器和生成式裁判）以及一个大型LLM裁判，并测量各评分器所赋予的概率……（原文摘要在此处截断）

    arXiv:2612.01182v1 Announce Type: new  Abstract: Jev-style typed decision models return a probability distribution over the options of a typed question in a single forward pass, and are promoted as usable without task-specific training, calibrated, and cheap to run. The only Jev model is closed-source, yet open-source reconstructions and similar System One models have followed, and these models are increasingly used in place of LLM judges. They have been compared with LLM judges on accuracy and agreement, but whether their probabilities predict the quality of the data they select, measured against human labels that keep annotator disagreement, has not been tested. We study this question for high-quality data selection, a basic task in which LLM judges are widely used. On two datasets, we compare hosted Jev, four open Jev-style models, their own backbone LLMs used as option readouts and as generative judges, and a large LLM judge, and measure whether the probability a scorer assigns to 
    
[^152]: QWER：三比特推理中的量化权重与误差

    QWER: Quantized Weights and Errors in Reasoning at Three Bits

    [https://arxiv.org/abs/2612.01177](https://arxiv.org/abs/2612.01177)

    本文发现三比特量化的推理模型在自身推理轨迹上校准后，成本上升几乎完全源于准确率下降而非输出变长，并尝试用量化与全精度模型间的 token 级散度重加权 GPTQ Hessian 来修复这一损失。

    

    三比特权重量化对推理模型颇具吸引力，因为这类模型的推理成本主要由长思维链主导，而近期研究报告称低比特模型既会损失准确率，又会生成更长的输出。我们考察了在对 Qwen3-4B-Thinking 模型以其自身推理轨迹进行校准的三比特 GPTQ 模型上，这两种效应中究竟哪一种占主导。在 AIME 2025（30 道题、每题四个样本）上，准确率从 77.5% 降至 55.0%，下降了 22.5 个百分点（95% 自助法区间为 10.8 至 35.0），而平均输出长度仅变化 +3.1%，且其区间包含零。每个正确答案的 token 成本仍然上升了 45%，这几乎完全是因为解决的问题数量减少了。随后，我们测试了是否可以通过用量化模型与全精度模型之间测得的 token 级散度（在量化模型自身生成的轨迹上测量）来重新加权 GPTQ Hessian 矩阵，从而修复这种损害。第一种设计未能通过预……（摘要原文在此处截断）

    arXiv:2612.01177v1 Announce Type: cross  Abstract: Three-bit weight quantization is attractive for reasoning models, whose inference cost is dominated by long chains of thought, and recent work reports that low-bit models both lose accuracy and generate longer outputs. We examine which of these two effects dominates when a three-bit GPTQ model of Qwen3-4B-Thinking is calibrated on the model's own reasoning traces. On AIME 2025 (30 problems, four samples each) accuracy falls from 77.5% to 55.0%, a drop of 22.5 points (95% bootstrap interval 10.8 to 35.0), while mean output length changes by only +3.1%, with an interval that contains zero. The cost per correct answer still rises by 45% in tokens, almost entirely because fewer problems are solved. We then test whether reweighting the GPTQ Hessian by the measured token-level divergence between the quantized and full-precision models, on traces generated by the quantized model itself, repairs this damage. The first design did not pass a pre
    
[^153]: 基于权重空间编程的神经工程：由大语言模型构建的高效表格预测器

    Neural Engineering with Weight-Space Programming: Efficient Tabular Predictors Built by LLMs

    [https://arxiv.org/abs/2612.01168](https://arxiv.org/abs/2612.01168)

    提出CoreTab权重空间编程框架，让LLM智能体在禁止拟合的契约下直接根据训练数据设计稀疏ReLU网络的每一个权重，无需任何优化训练，部署时不需要LLM、训练数据或缓存，在30个二分类任务上实现了准确率与推理时间的帕累托最优。

    

    表格基础模型（TFM）是最准确的表格预测器，但它们在每次预测时都要为这种准确性付出代价：每次查询都需要重新以训练数据为条件，且数据或从数据派生的缓存必须随模型一同部署。更廉价的预测器，如树集成模型和蒸馏网络，则以牺牲准确性为代价，而且它们都通过优化来设置参数。我们提出一个问题：一个无需优化即可获得的小型预测器能否达到更好的平衡？我们提出CoreTab，这是一个权重空间编程（WSP）框架，其中通用大语言模型（LLM）智能体根据训练数据直接设计稀疏ReLU网络的每一个权重，并遵守禁止拟合的契约。部署时仅使用该网络本身；它不需要LLM、不需要训练数据，也不需要缓存。在来自TabArena的30个二分类任务上，这些经过工程设计的网络位于ROC-AUC与推理时间的帕累托前沿上，非零权重数量中位数为238……

    arXiv:2612.01168v1 Announce Type: cross  Abstract: Tabular foundation models (TFMs) are the most accurate tabular predictors, but they pay for this accuracy at every prediction: each query conditions on the training data again, and the data, or a cache derived from them, must ship with the model. Cheaper predictors, such as tree ensembles and distilled networks, give up accuracy, and all of them set their parameters by optimisation. We ask whether a small predictor obtained without optimisation can strike a better balance. We propose CoreTab, a weight space programming (WSP) framework in which a general-purpose large language model (LLM) agent engineers every weight of a sparse ReLU network from the training data, under a contract that forbids fitting. Only this network is deployed; it needs no LLM, no training data and no cache. On 30 binary classification tasks from TabArena, the engineered networks lie on the Pareto front of ROC-AUC and inference time. With a median of 238 nonzero w
    
[^154]: 隐私保护的层次化预测

    Privacy-Preserving Hierarchical Forecasting

    [https://arxiv.org/abs/2612.01166](https://arxiv.org/abs/2612.01166)

    提出联邦层次化预测框架FHF，将联邦学习与协调者辅助的分布式预测协调相结合，在提供正式隐私保证的同时，实现与集中式线性协调代数等价的层次一致性预测。

    

    层次化预测通常假设整个层次结构中的数据是集中可用的。在实践中，这些数据可能属于不同的组织，由于隐私或商业敏感性而无法共享。然而，预测结果必须在整个层次结构中保持一致性。为了应对这一挑战，我们提出了联邦层次化预测（FHF），这是一个结合联邦学习与协调者辅助分布式预测协调的两阶段框架。在FHF中，预测所有者交换本地计算的贡献以获得一致的预测，其结果在代数上等同于集中式线性协调。我们还研究了联邦聚合期间的层次拓扑结构，即叶节点（LN-FHF）和完全层次化（CH-FHF），它们更加灵活且更贴近现实世界的应用场景。为了提供正式的隐私保证，我们进一步将FHF扩展为具备隐私保护能力的版本。

    arXiv:2612.01166v1 Announce Type: new  Abstract: Hierarchical Forecasting (HF) typically assumes that data from across the hierarchy are centrally available. In practice, these data may belong to different organisations and cannot always be shared because of privacy or commercial sensitivity. Nevertheless, forecasts must remain coherent across the hierarchy. To address this challenge, we propose Federated Hierarchical Forecasting (FHF), a two-stage framework combining federated learning with coordinator-assisted distributed forecast reconciliation. In FHF, forecast owners exchange locally computed contributions to obtain coherent forecasts, with results algebraically equivalent to centralised linear reconciliation. We also examine hierarchical topologies during federated aggregation, i.e. leaf-node (LN-FHF) and completely hierarchical (CH-FHF), which are more flexible and close to the real-world application. For providing formal privacy guarantee, we further extend FHF to Privacy-Prese
    
[^155]: 逼近比特极限：基于速率可验证环境的无损潜在压缩

    Approaching the Bit Limit: Lossless Latent Compression with Rate-Verifiable Environments

    [https://arxiv.org/abs/2612.01165](https://arxiv.org/abs/2612.01165)

    本文构建了语义熵可精确计算、速率可验证的受控视觉环境，使学习型无损压缩方法能够以已知理论下界为基准进行量化评估与诊断。

    

    经典压缩理论遵循速率验证范式：先证明可实现编码速率的下界，再设计逼近该下界的编码方案。而学习型图像压缩的进展主要依赖于经验性比较，部分原因在于自然图像的熵是未知的，无法直接测量其与最优速率之间的距离。本文朝着将速率验证重新引入学习型压缩迈出了一步。我们构建了一系列简单的可控视觉环境，其任务相关的语义熵可以被精确计算，从而使得通过学习型压缩器与已知下界之间的距离来评估其性能成为可能。这些环境并非旨在匹配自然图像的全部复杂性，而是提供了速率可验证的测试平台，用于在将压缩方法迁移至真实世界数据之前对其进行开发与诊断。在该框架下，我们提出了渐进式L（摘要在此处截断）

    arXiv:2612.01165v1 Announce Type: cross  Abstract: Classical compression theory follows a rate-verification paradigm: prove a lower bound on the achievable coding rate, then design codes that approach this bound. Learned image compression has largely advanced through empirical comparison instead, partly because the entropy of natural images is unknown and the distance to the optimal rate cannot be directly measured. This paper proposes a step toward bringing rate verification back into learned compression. We construct a series of simple controlled visual environments whose task-relevant semantic entropy is exactly computable, making it possible to evaluate learned compressors by their distance to a known lower bound. These environments are not intended to match the full complexity of natural images; rather, they provide rate-verifiable testbeds for developing and diagnosing compression methods before transferring them to real-world data. Within this framework, we propose Progressive L
    
[^156]: 用生成式Transformer学习量子电路Born机的电路结构

    Learning Quantum Circuit Structure for Born Machines with a Generative Transformer

    [https://arxiv.org/abs/2612.01136](https://arxiv.org/abs/2612.01136)

    该论文提出G-QCBM模型，将生成式Transformer的电路自动生成能力从能量最小化拓展到分布匹配，通过回放缓冲区和模仿学习自动优化量子电路Born机的电路结构，从而克服手工设计结构无法优化及贫瘠高原的问题。

    

    量子电路Born机（QCBM）是一种量子电路，其测量结果服从目标概率分布，因此每次测量即可产生一个样本。标准的QCBM通过手工方式固定电路结构，仅利用梯度下降调节旋转角度，因此电路结构从未被优化，训练过程也容易受到贫瘠高原（barren plateaus）问题的影响。本文将生成式量子本征求解器（GQE）从能量最小化任务改造为分布匹配任务——在GQE中，Transformer将电路表示为（泡利算符，旋转角度）标记的序列。由此得到的模型G-QCBM保留了这一Transformer，但采用了不同的训练方式：将迄今发现的最佳电路存储在回放缓冲区中，并学习模仿这些电路，同时依据每个电路与目标分布的匹配程度对其进行加权。作者在20量子比特上，针对四种连续目标分布（高斯分布、双峰分布、指数分布和对数正态分布）对G-QCBM进行了测试，其中每个目标分布……（原文摘要在此处截断）

    arXiv:2612.01136v1 Announce Type: cross  Abstract: A quantum circuit Born machine (QCBM) is a quantum circuit whose measurement outcomes follow a target probability distribution, so that each measurement yields one sample. Standard QCBMs fix the circuit structure by hand and tune only the rotation angles by gradient descent. The structure is therefore never optimised, and training is exposed to barren plateaus. Here we adapt the generative quantum eigensolver (GQE), in which a transformer writes a circuit as a sequence of (Pauli operator, rotation angle) tokens, from energy minimisation to distribution matching. The resulting model, G-QCBM, keeps this transformer but trains it differently. It stores the best circuits found so far in a replay buffer and learns to imitate them, weighting each circuit by how closely it matches the target distribution. We test G-QCBM on four continuous target distributions (Gaussian, bimodal, exponential, and log-normal) at 20 qubits, where every target ha
    
[^157]: 面向法律检索增强生成的小型语言模型基准测试：结构有效性、引用合规性与推理效率

    Benchmarking Small Language Models for Legal Retrieval-Augmented Generation: Structural Validity, Citation Compliance, and Inference Efficiency

    [https://arxiv.org/abs/2612.01130](https://arxiv.org/abs/2612.01130)

    本研究在基于BM25检索与llama.cpp推理的本地法律RAG流水线中，对五个小型语言模型在结构有效性、引用合规性与推理效率方面进行了基准测试。

    

    检索增强生成（RAG）可以使语言模型的回答基于外部证据，但其在法律场景中的实用性不仅仅取决于流畅的文本生成。本研究在一个本地法律RAG流水线中对五个小型语言模型（SLM）进行了基准测试，该流水线使用BM25在FIRE 2019法律人工智能辅助（AILA）语料库上进行检索，并通过llama.cpp进行推理。对于每个查询，系统检索先前的案例文档，构建受约束的提示词，并从结构可用性、引用行为和推理效率三个方面对生成的回答进行评估。引用有据回答率（citation-grounded response rate）定义为：结构可用的回答中至少包含一条指向被检索文档引用的查询所占的比例；引用精确率（citation precision）则单独衡量提取出的引用中指向被检索文档的比例。这两种指标均不验证被引用的案例是否实质性地支持所生成的回答（原文摘要在此处截断）。

    arXiv:2612.01130v1 Announce Type: new  Abstract: Retrieval-augmented generation (RAG) can condition language-model responses on external evidence, but its usefulness in legal settings depends on more than fluent text generation. This study benchmarks five small language models (SLMs) in a local legal RAG pipeline using BM25 retrieval over the FIRE 2019 Artificial Intelligence for Legal Assistance (AILA) corpus and inference through llama.cpp. For each query, the system retrieves prior case documents, constructs a constrained prompt, and evaluates the generated response for structural usability, citation behaviour, and inference efficiency. Citation-grounded response rate is defined as the proportion of queries for which a structurally usable response contains at least one citation to a retrieved document; citation precision separately measures the proportion of extracted citations that refer to retrieved documents. Neither measure verifies whether a cited case substantively supports a 
    
[^158]: Bertsimas-Sim优化的柯西Lasso回归

    Bertsimas-Sim Optimized Cauchy Lasso Regression

    [https://arxiv.org/abs/2612.01121](https://arxiv.org/abs/2612.01121)

    该论文提出BOCLR模型，利用Bertsimas-Sim鲁棒优化框架对柯西Lasso回归进行改进，在保留柯西重尾噪声建模能力的同时显著增强了对异常值的鲁棒性。

    

    稀疏回归方法（如LASSO）被广泛用于同时进行参数估计与变量选择，但在重尾噪声和数据中存在异常值的情况下，其有效性会显著降低。最近提出的柯西LASSO回归（CLR）模型通过引入由柯西分布导出的负对数似然损失来应对重尾场景。然而，尽管CLR非常适合对柯西分布误差进行建模，其公式构造并未明确增强对异常值的鲁棒性；此外，它所采用的某些数值方法只能提供迭代近似解，而非保证的精确全局最优解。为解决这些局限性，我们提出了一个新模型，称为Bertsimas-Sim优化的柯西LASSO回归（BOCLR），该模型在保持对柯西噪声建模能力的同时，增强了对异常值的鲁棒性。我们进一步研究了用于求解该……

    arXiv:2612.01121v1 Announce Type: cross  Abstract: Sparse regression methods such as LASSO are widely used for simultaneous estimation and variable selection, but their effectiveness can be significantly reduced under heavy-tailed noise and the presence of outliers in the data. The recently proposed Cauchy LASSO Regression (CLR) model addresses the heavy-tailed setting by adding a negative log-likelihood loss derived from the Cauchy distribution. However, although CLR is well suited to modeling Cauchy-distributed errors, its formulation does not explicitly enhance robustness against outliers. Also, it uses some numerical methods that provide iterative approximations rather than a guaranteed exact global optimum. To address these limitations, we propose a new model, called Bertsimas-Sim-Optimized Cauchy LASSO Regression (BOCLR), that enhances robustness to outliers while preserving the ability to model Cauchy noise. We further investigate a suitable optimization algorithm for solving th
    
[^159]: LagFormer：从稀疏、不规则采样的时间序列中回归周期

    LagFormer: Regressing Periods from Sparse, Irregularly Sampled Series

    [https://arxiv.org/abs/2612.01103](https://arxiv.org/abs/2612.01103)

    该论文提出 LagFormer，通过在对数滞后轴上利用自相似性和谐波梳机制，直接从稀疏且不规则采样的时间序列中回归估计周期，摆脱了传统基于频率网格搜索方法的局限。

    

    不规则采样时间序列的周期估计通常需要在试验频率上进行搜索，其网格密度随记录长度增长而增加，且网格上的最高峰可能是真实周期的谐波。一些学习型估计器采用这种频率分辨的输入，因此继承了同样的网格局限。我们提出 LagFormer，它通过对数滞后轴上的自相似性来识别周期，在这种轴上固定的相对分辨率即已足够。精确的自相关图按时间差对每一对观测值进行分箱，无需插值即可处理任意采样，并将观测值与 transformer 学习到的通道进行比对。由于每个周期分箱跨越整数个滞后分箱，每个候选周期的倍数都位于固定的滞后偏移处，谐波梳将这些偏移汇集起来，供网络输出对数周期上的概率分布。局部细化步骤则在所选谐波内进一步锐化估计。该方法仅在合成序列上训练……（摘要原文在此处截断）

    arXiv:2612.01103v1 Announce Type: new  Abstract: Period estimation for irregularly sampled series is usually a search over trial frequencies, on a grid whose density grows with record length and whose highest peak can be a harmonic of the true period. Several learned estimators take such frequency-resolved inputs and inherit the same grid. We introduce LagFormer, which identifies the period from self-similarity on a logarithmic lag axis, where a fixed relative resolution suffices. An exact correlogram bins every pair of observations by time difference, handling arbitrary sampling without interpolation, and compares observed values alongside channels learned by a transformer. Since each period bin spans a whole number of lag bins, every candidate period's multiples lie at fixed lag offsets, which a harmonic comb gathers for a network outputting a distribution over log-period. A local refinement sharpens the estimate within the selected harmonic. Trained only on synthetic series that rep
    
[^160]: LaVA：通过可学习向量算术实现灵活的机器遗忘

    LaVA: Flexible Machine Unlearning through Learnable Vector Arithmetic

    [https://arxiv.org/abs/2612.01098](https://arxiv.org/abs/2612.01098)

    LaVA将机器遗忘分解为遗忘向量与保留向量，通过可学习的逐层缩放系数在低维空间中重新组合，即使保留数据仅有5%也能实现稳定的遗忘与保留，并采用JS散度更准确地评估输出分布层面的遗忘效果。

    

    机器遗忘旨在无需从头重新训练的情况下，从已训练模型中移除特定数据的影响。现有的近似方法通常在完整参数空间中进行操作，当保留数据有限时容易发生灾难性的性能退化。我们提出了可学习向量算术，该方法将遗忘过程分解为两个任务向量——遗忘向量和保留向量——它们分别通过从在相应数据子集上微调后的模型权重中减去原始模型权重而获得。这些向量通过可学习的逐层缩放系数与原始模型重新组合，将优化限制在低维空间中，即使仅有少至5%的保留数据也能实现稳定的遗忘与保留。此外，我们观察到广泛使用的准确率差距指标无法捕捉输出分布层面的差异，因此我们采用Jensen-Shannon（JS）散度作为评……（原文摘要在此处截断）

    arXiv:2612.01098v1 Announce Type: new  Abstract: Machine unlearning (MU) aims to remove the influence of specific data from a trained model without retraining from scratch. Existing approximate methods often operate in the full parameter space, making them prone to catastrophic degradation when the remaining data is limited. We propose Learnable Vector Arithmetic (LaVA), which decomposes unlearning into two task vectors -- a forgetting vector and a remaining vector -- obtained by subtracting the original model weights from models fine-tuned on the respective data subsets. These vectors are recombined with the original model via learnable layer-wise scaling coefficients, confining optimization to a low-dimensional space that enables stable forgetting and retention even with as little as 5% of the remaining data. Furthermore, we observe that the widely used accuracy gap metric fails to capture differences at the output distribution level. We adopt Jensen-Shannon (JS) divergence as the ev
    
[^161]: 高效微调GridSFM：用于交流最优潮流的神经代理模型的低秩适应

    Fine-Tuning GridSFM Efficiently: Low-Rank Adaptation of Neural Surrogates for AC Optimal Power Flow

    [https://arxiv.org/abs/2612.01088](https://arxiv.org/abs/2612.01088)

    该研究证明，利用LoRA低秩适配器对电网基础模型GridSFM进行参数高效微调，仅需训练不到4%的参数即可将交流最优潮流的平均发电成本误差降低约60%，为共享骨干网络配合电网专用适配器的实际部署提供了可行路径。

    

    电网基础模型为电力系统优化提供了可复用的表征，但要在多样化的网络中部署它们，需要进行成本可控的适应性调整。全量微调需要针对每个专门化场景更新整个模型，这为维护多个电网的模型设置了障碍。我们以GridSFM-Open为案例研究，探讨了低秩适应（LoRA）作为一种参数高效的微调替代方案。在一个6,470节点母线的基准测试中，所测试的LoRA适配器仅训练最终模型参数的0.94-3.65%，相对于冻结的预训练模型，将平均发电成本误差降低约60%，且这些收益可延伸至留出的预想事故场景。这些发现表明，通过少量参数更新即可实现对每个电网的大幅改进，并支持“共享骨干网络+电网专用适配器”这一有望迈向实际部署的路线。

    arXiv:2612.01088v1 Announce Type: new  Abstract: Grid foundation models offer reusable representations for power-system optimization, but deploying them across diverse networks requires affordable adaptation. Full fine-tuning updates the entire model for each specialization, creating a barrier to maintaining models for many grids. We investigate low-rank adaptation (LoRA) as a parameter-efficient fine-tuning alternative, using GridSFM-Open as a case study. On a 6,470-bus benchmark, the tested LoRA adapters train only 0.94-3.65% of the resulting model's parameters and reduce mean generation-cost error by approximately 60% relative to the frozen pretrained model, with gains extending to held-out contingencies. These findings show that substantial per-grid improvement is possible through small parameter updates and support a shared backbone with grid-specific adapters as a promising route toward real-world deployment.
    
[^162]: 贪婪评估噪声的来源：Blackwell GPU 上 vLLM 中的请求顺序、编译缓存、设备与服务器状态

    Where Greedy Evaluation Noise Comes From: Request Order, Compile Cache, Device, and Server State in vLLM on Blackwell GPUs

    [https://arxiv.org/abs/2612.01085](https://arxiv.org/abs/2612.01085)

    该论文通过预注册实验分解了 vLLM 在 Blackwell GPU 上进行贪婪（温度为零）评估时不可重复的噪声来源，发现在同一 GPU 上热重启几乎不翻转答案，但更换 GPU 设备会翻转 3.8-5.0% 的评分结果，同时揭示了输出预算截断和评估工具随机性等隐患，挑战了贪婪评估天然可重复的普遍假设。

    

    温度为零（“贪婪”）的评估被广泛认为具有可重复性。我们报告了在 NVIDIA Blackwell GPU 上由 vLLM 服务的 Qwen3 模型的两项研究。在一项探索性协议验证中（Qwen3-1.7B，HTTP 服务器，GB300），在同一服务器进程中进行的完全相同的贪婪重跑仅按字节完全复现了 32.0% 的 MMLU-Pro 输出；判定结果在 91.7% 的情况上一致，在 n=6,016 时重跑标准误约为 0.4 分，但在 n=250 时为 1.9 分。输出预算截断了五分之一到四分之一的答案，且 lm-evaluation-harness 中的 IFEval 检查器会从 Python 的全局随机生成器中重新抽取缺失的参数。在一项预注册的分解研究中（Qwen3-4B-Instruct-2507，2,244 个条目，vLLM 离线引擎，固定调度器上限，四块 Blackwell GPU），在相同请求顺序下的热重启在 GB300、RTX PRO 6000 和 GB10 上仅翻转 0-0.013% 的评分答案，但在消费级 RTX 5080 上翻转了 2.7%。在不同 GPU 之间切换会翻转 3.8-5.0%（确认性配对：超出……（原文摘要在此处截断）

    arXiv:2612.01085v1 Announce Type: new  Abstract: Temperature-zero ("greedy") evaluation is widely treated as repeatable. We report two studies of Qwen3 models served by vLLM on NVIDIA Blackwell GPUs. In an exploratory protocol validation (Qwen3-1.7B, HTTP server, GB300), an identical greedy rerun in the same server process reproduced 32.0% of MMLU-Pro outputs byte for byte; verdicts agreed on 91.7%, a rerun standard error of about 0.4 points at n=6,016 but 1.9 at n=250. Output budgets truncated a fifth to a quarter of answers, and an IFEval checker in lm-evaluation-harness re-draws missing arguments from Python's global random generator. In a preregistered decomposition (Qwen3-4B-Instruct-2507, 2,244 items, vLLM's offline engine with fixed scheduler caps, four Blackwell GPUs), warm restarts in the same request order flipped 0-0.013% of graded answers on a GB300, an RTX PRO 6000 and a GB10, but 2.7% on a consumer RTX 5080. Moving between GPUs flipped 3.8-5.0% (confirmatory pair: excess 
    
[^163]: 基于特征的知识蒸馏用于轻量化振动传感与轴承异常检测

    Feature-Based Knowledge Distillation for Lightweight Vibration Sensing and Bearing Anomaly Detection

    [https://arxiv.org/abs/2612.01083](https://arxiv.org/abs/2612.01083)

    本文提出利用基于特征的知识蒸馏训练仅含2,841个参数的轻量化自编码器，在PRONOSTIA轴承异常检测任务中显著提升了准确率和F1分数，同时保持极低的计算开销。

    

    本文评估了基于特征的知识蒸馏（FKD）方法，用于训练结合振动重建与中间特征监督的轻量化自编码器（AE）。研究采用PRONOSTIA数据集的两个轴承不相交划分、匹配的训练预算以及三种教师架构，对两层学生自编码器进行评估。在三个学生模型随机种子下，由卷积教师指导的学生模型在Fold A上达到79.34%的准确率和55.06%的F1分数，而未使用FKD时分别为77.87%和50.63%。在Fold B上，相应结果为95.76%的准确率和93.59%的F1分数，而未使用FKD时分别为90.03%和82.15%。该学生模型仅需2,841个参数，每个输入窗口约需0.265 MFLOPs的计算量。FKD的收益取决于测试轴承、教师架构和检测指标。

    arXiv:2612.01083v1 Announce Type: cross  Abstract: Lightweight vibration monitoring requires compact models capable of detecting bearing anomalies with limited computational resources. This letter evaluates feature-based knowledge distillation (FKD) for training a lightweight autoencoder (AE) with vibration reconstruction and intermediate-feature supervision. A two-layer student AE is assessed using two bearing-disjoint partitions of the PRONOSTIA dataset, matched training budgets, and three teacher architectures. Across three student random seeds, the convolutional teacher-guided student achieves 79.34% accuracy and an F1 score of 55.06% on Fold A, compared with 77.87% and 50.63% without FKD. On Fold B, the corresponding results are 95.76% accuracy and 93.59% F1 score, versus 90.03% and 82.15% without FKD. The student requires only 2,841 parameters and approximately 0.265 MFLOPs per input window. The benefits of FKD depend on the test bearing, teacher architecture, and detection metri
    
[^164]: 瓶中何物？概念瓶颈模型的综述与路线图

    What's in the Bottle? A Survey and Roadmap of Concept Bottleneck Models

    [https://arxiv.org/abs/2612.01077](https://arxiv.org/abs/2612.01077)

    本论文系统综述了概念瓶颈模型（CBM）领域的研究现状，提出了统一的分类体系对现有方法进行归类，识别出核心组件与挑战，并为该范式的未来发展指明了方向。

    

    概念瓶颈模型（CBMs）是一类可解释的学习架构，它通过中间的、理想情况下人类可理解的概念来分解预测过程，从而实现显式且可审查的推理。尽管近年来CBM研究获得了显著的发展势头，但这一增长也暴露出许多尚未解决的挑战以及碎片化的方法论选择。在这项工作中，我们系统地回顾了CBM文献，识别出此前未被认识到的核心组件和挑战，并提出了一种统一的分类体系。基于该分类体系，我们对现有工作进行了详细的归类。借此，我们讨论了CBM范式当前面临的挑战，并概述了将其应用范围扩展至现有领域之外的重要方向。总体而言，本综述旨在整合CBM领域的研究版图，澄清开放性问题，并为未来模型的开发提供指导。本综述的交互式版本可在 https://patrick-knab 访问。

    arXiv:2612.01077v1 Announce Type: cross  Abstract: Concept Bottleneck Models (CBMs) are interpretable learning architectures that factor predictions through intermediate, ideally human-understandable concepts, enabling explicit and inspectable reasoning. Although CBM research has gained substantial momentum in recent years, this growth has also revealed numerous open challenges and a fragmented set of methodological choices. In this work, we systematically review the CBM literature, identify previously unidentified core components and challenges, and propose a unified taxonomy. Based on this taxonomy, we provide a detailed categorization of existing works. We hereby discuss current challenges for the CBM paradigm and outline important directions to extend it beyond its current scope. Overall, this survey aims to consolidate the CBM landscape, clarify open issues, and provide guidance for developing future models. An interactive version of the survey is available at https://patrick-knab
    
[^165]: DIAL：通过奖励重要性与强度实现推理时可调节对齐的扩散模型后训练

    DIAL: Diffusion Post-Training for Inference-Time Adjustable Alignment by Reward Importance and Strength

    [https://arxiv.org/abs/2612.01075](https://arxiv.org/abs/2612.01075)

    提出DIAL在线后训练方法，通过奖励重要性和强度两个推理时可调节的控制量，训练出单一扩散模型，实现灵活可调的奖励对齐与专业化程度控制。

    

    奖励微调将扩散模型适配到以固定权重组合的奖励上，并具有固定的专业化程度。然而在实践中，这两者都是随用户和提示而变化的偏好。我们提出了DIAL（用于推理时可调节对齐的扩散模型后训练），这是一种在线方法，它学习一个以推理时选择的两个控制量为条件的单一模型。奖励重要性对各个奖励进行加权，而强度则设定模型偏离预训练模型的程度。为此，我们对现有的在线强化学习方法进行了三处修改：重新参数化其目标函数，使模型也能在零强度下训练；从预训练模型一次性计算奖励尺度；并将训练后的模型锚定到预训练模型。我们从理论上证明，经过这些修改，每对控制值都对应训练的一个平稳策略。此外，对于较小的强度，……

    arXiv:2612.01075v1 Announce Type: new  Abstract: Reward fine-tuning adapts a diffusion model to rewards combined with fixed weights and to a fixed degree of specialization. However, both are preferences that vary with the user and the prompt in practice. We present DIAL (Diffusion post-training for Inference-time Adjustable aLignment), an online method that learns a single model conditioned on two controls chosen at inference time. The reward importance weights the rewards, and the strength sets how far the model departs from the pre-trained model. To this end, we modify an existing online reinforcement learning method in three ways. We reparameterize its objective so that the model can also be trained at zero strength, compute the reward scale once from the pre-trained model, and anchor the trained model to the pre-trained one. We theoretically show that, with these modifications, each pair of control values specifies a stationary policy of training. Moreover, for small strengths, the
    
[^166]: 自主导丝导航中定位与运动预测的视觉模型

    A Vision Model for Localisation and Motion Prediction in Autonomous Guidewire Navigation

    [https://arxiv.org/abs/2612.01074](https://arxiv.org/abs/2612.01074)

    该论文提出了一种基于透视图像的视觉流程，通过在导丝尖端后方固定距离处放置节点实现无标记定位，并预测其未来三帧运动，其中带图头的 ResNet-18 定位器表现最佳，其运动预测优于 DINOv3 和基于运动学规则的方法。

    

    目的：自主血管内导航需要对导丝进行连续、无标记的定位，并预测其下一步运动。我们的目标是从一张透视图像中同时估计这两者，并明确运动预测器对定位器有何要求。方法：我们提出了一个流程，通过在距导丝尖端固定距离处放置节点来定位导丝，并根据定位节点和指令预测这些节点未来三帧的运动。我们使用两个不同的数据集（恒定插入和基于策略的导航）对该流程进行了评估，同时在真实透视数据集上对定位功能进行了评估。结果：带图头的 ResNet-18 是最准确的定位器，其优势延伸至运动预测任务，优于 DINOv3（余弦方向：0.750 对 0.615）。在给定策略指令的情况下，该预测器也优于使用相同指令信息的运动学规则（余弦方向：0.922）

    arXiv:2612.01074v1 Announce Type: cross  Abstract: Purpose: Autonomous endovascular navigation requires continuous, marker-free localisation of the guidewire and prediction of its next motion. We aim to estimate both from a fluoroscopy image, while establishing what a motion predictor requires from the localiser. Methods: We propose a pipeline which localises the guidewire using nodes placed at fixed distances from the tip, and forecasts their motion three frames ahead from the localised nodes and command. We evaluated the pipeline using two different datasets (constant insertion and policy-based navigation). Localisation was also evaluated on a real fluoroscopy dataset. Results: ResNet-18 with graph head was the most accurate localiser, with its advantage extending to motion predictions and outperforming DINOv3 (cosine direction: 0.750 vs. 0.615). Given the policy's command, the predictor also outperformed the kinematic rule using the same command information (cosine direction: 0.922 
    
[^167]: 谨防尖锐极小值：损失景观几何形态可预测水文模型的泛化能力

    Beware of Sharp Minima: Loss Landscape Geometry Predicts the Generalizability of Hydrological Models

    [https://arxiv.org/abs/2612.01073](https://arxiv.org/abs/2612.01073)

    该论文提出损失景观的几何形态（尖锐或平坦的极小值）可以预测水文模型在气候变化下的泛化能力，并首次将锐度感知最小化（SAM）技术引入水文学领域，在CAMELS基准数据集上验证了其有效性。

    

    在水文学中，许多参数配置在训练数据上表现出相近的性能，但其中（看似随机的）一部分在气候变化条件下无法泛化，导致部署后性能不佳。在本文中，我们旨在证明这种泛化失败可能是这些局部极值处损失景观底层结构所致。具体而言，我们假设位于尖锐极小值处的参数集泛化能力较差，而位于平坦极小值处的参数集具有较强的泛化能力。虽然优化平坦极小值在计算机科学领域已受到广泛关注，尤其是通过锐度感知最小化等算法，但这些技术在水文学界仍然鲜有探索。我们使用水文学中的标准基准数据集CAMELS，评估了SAM在寻找更具泛化能力的深度学习模型方面的有效性。

    arXiv:2612.01073v1 Announce Type: cross  Abstract: In hydrology, many parameter configurations exhibit comparable performance on training data, but a (seemingly random) subset of these fail to generalize under climate change, leading to poor post-deployment performance. In this paper, we aim to demonstrate that this failure to generalize may be a result of the underlying structure of the loss landscape at these local extrema. Specifically, we hypothesize that parameter sets at sharp minima have poor generalization ability while parameter sets at flat minima have strong generalization ability. While optimizing for flat minima has gained significant attention in computer science, most notably through algorithms like Sharpness-Aware Minimization (SAM), these techniques remain largely unexplored in the hydrology community. We evaluate the effectiveness of SAM in finding more generalizable deep learning models using the CAMELS dataset, a standard benchmark in hydrology. By demonstrating the
    
[^168]: 标记物异质性下跨面板预训练能否迁移？临床流式细胞术的大规模实证研究

    Does Cross-Panel Pretraining Transfer Under Marker Heterogeneity? A Large-Scale Empirical Study in Clinical Flow Cytometry

    [https://arxiv.org/abs/2612.01058](https://arxiv.org/abs/2612.01058)

    该论文通过在112项公开研究、89,324个样本、525种不同标记物面板上预训练编码器的大规模实证研究，系统考察了流式细胞术预训练表征在标记物异质性与批次效应下的跨面板迁移能力，包括面板零样本临床任务和测试时移除标记物的鲁棒性分析。

    

    流式细胞术是单细胞免疫分析的主要检测手段，然而跨研究建模仍未得到充分探索。其挑战是双重的：不同研究测量不同的标记物面板，导致特征空间不一致；同时批次效应即使在共享标记物上也会使信号发生偏移，这使得迁移比输入空间稳定的视觉或语言领域更为困难。我们开展了一项大规模实证研究，在来自112项公开研究的89,324个样本上对编码器进行预训练，这些样本涵盖525种不同的标记物面板。我们在冻结状态下对该编码器进行评估——从而将表征质量与任务特定的适配相分离——在面板重叠条件的分类体系下对五项临床任务进行评估，其中包括三项面板零样本任务（其标记物面板在预训练期间未曾见过）以及一项预期无判别信号的阴性对照任务。我们进一步刻画了迁移在多个扩展维度上的表现，并探究了测试时移除标记物的鲁棒性。尽管存在异质性（原文摘要在此处截断）

    arXiv:2612.01058v1 Announce Type: new  Abstract: Flow cytometry is the primary assay for single-cell immune profiling, yet cross-study modelling remains under-explored. The challenge is two-fold: Studies measure different marker panels, inducing feature-space inconsistency, while batch effects shift signals even on shared markers, making transfer harder than in vision or language where input spaces are stable. We conduct a large-scale empirical study, pretraining an encoder on 89,324 samples from 112 public studies spanning 525 distinct marker panels. We evaluate it frozen --- isolating representation quality from task-specific adaptation, on five clinical tasks under a taxonomy of panel-overlap conditions, including three panel-zero-shot tasks whose marker panels were unseen during pretraining, and one negative control with no expected discriminative signal. We further characterise transfer across scaling axes and probe robustness to marker removal at test time. Despite heterogeneity 
    
[^169]: 使用估计协方差参数的GP-UCB算法的收敛速率

    Convergence Rates of GP-UCB with Estimated Covariance Parameters

    [https://arxiv.org/abs/2612.01049](https://arxiv.org/abs/2612.01049)

    本文证明在贝叶斯设定下对Matérn核协方差参数进行顺序极大似然估计不会阻碍GP-UCB的无遗憾收敛，并揭示了方差与长度尺度估计误差可相互补偿、收敛速率还取决于最大采集值对真实最优值的低估程度这一新机制。

    

    贝叶斯优化（BO）在实践中通常通过极大似然方法估计高斯过程的协方差参数，而标准的遗憾分析均假设参数已知。在贝叶斯设定下，我们研究对Matérn核的边际方差和长度尺度进行顺序极大似然估计（MLE）如何影响GP-UCB的收敛性。我们首先证明，对于任意平滑度 $\nu>0$ 和有限维度，估计协方差参数并不会阻碍无遗憾收敛。然而，收敛速率不仅取决于在已评估位置处的预测精度，还取决于最大采集值对真实最优值的低估程度。为了理解协方差参数估计如何影响这一速率，我们证明边际方差与长度尺度的估计误差可以相互补偿。此外，我们发现降低关于目标函数的后验不确定性并不能……（摘要在此处截断）

    arXiv:2612.01049v1 Announce Type: cross  Abstract: Bayesian optimization (BO) commonly estimates Gaussian process covariance parameters by maximum likelihood in practice, whereas standard regret analyses assume known parameters. In the Bayesian setting, we study how sequential maximum likelihood estimation (MLE) of the marginal variance and length scale of a Mat\'ern kernel affects the convergence of GP-UCB. We first show that estimating covariance parameters does not prevent no-regret convergence for any smoothness $\nu>0$ and finite dimension. However, the convergence rate depends not only on predictive accuracy at evaluated locations but also on the extent to which the maximum acquisition value underestimates the true optimum. To understand how covariance parameter estimation affects this rate, we show that estimation errors in the marginal variance and length scale can compensate for each other. Furthermore, we find that reducing posterior uncertainty about the objective does not n
    
[^170]: 面向高维动作块的正则化在线残差强化学习

    Regularized Online Residual RL for High-Dimensional Action Chunks

    [https://arxiv.org/abs/2612.01035](https://arxiv.org/abs/2612.01035)

    该论文提出RRL-AC方法，通过保守评论家正则化、集成悲观估计与自适应锚定等正则化手段缓解高维动作块空间中的Q值高估问题，并借助异步执行与VLA计算卸载实现3.1倍经验吞吐量和87倍更新吞吐量的提升。

    

    强化学习能够将预训练的视觉-语言-动作（VLA）策略提升至超越行为克隆的水平，而残差学习有助于对冻结策略进行高效适配。然而，高维动作块空间覆盖的稀疏性使得策略优化容易受到对高估Q值的利用，同时高昂的VLA计算与经验采集成本也限制了实际时间预算内的改进幅度。我们提出了面向动作块的正则化残差学习方法（RRL-AC），将正则化残差学习与异步基础设施相结合。样本内自举与保守评论家正则化缓解了不可靠的值传播和高估问题，而基于先验支撑的集成悲观估计与自适应锚定则调节策略更新。异步执行将经验吞吐量提升了3.1倍，而卸载VLA计算并缓存紧凑输出则将更新吞吐量提升了87倍。

    arXiv:2612.01035v1 Announce Type: cross  Abstract: Reinforcement learning improves pretrained vision-language-action (VLA) policies beyond behavioral cloning, with residual learning facilitating efficient adaptation of frozen policies. However, sparse coverage of high-dimensional action-chunk spaces makes policy optimization vulnerable to exploiting overestimated Q-values, while costly VLA computation and experience collection also constrain improvement within wall-clock budgets. We introduce Regularized Residual Learning for Action Chunks (RRL-AC), combining regularized residual learning with asynchronous infrastructure. In-sample bootstrapping and conservative critic regularization mitigate unreliable value propagation and overestimation, while prior-supported ensemble pessimism and adaptive anchoring regulate policy updates. Asynchronous execution boosts experience throughput by 3.1x, while offloading VLA computation and caching compact outputs increase update throughput by 87x. Und
    
[^171]: 更长的站点历史与邻站数据是否叠加增效？短期光伏预测中的信息重叠与样本条件化输入门控

    Do Longer Site Histories and Neighbour Data Add Up? Overlapping Information In Short-term Photovoltaic Forecasting and Sample-conditioned Input Gating

    [https://arxiv.org/abs/2612.01034](https://arxiv.org/abs/2612.01034)

    本研究通过2×2×2受控因子实验发现，更长的站点历史数据与邻近站点数据在短期光伏预测中存在信息重叠，两者收益并非简单叠加——当邻近站点数据可用时，更长历史数据带来的边际收益显著减小。

    

    短期光伏预测通常同时使用更长的站点历史数据和额外的邻近系统数据，其隐含假设是两者的收益可以叠加。我们通过一个受控的2×2×2因子实验设计来检验这一假设，该设计涵盖历史长度、邻近站点数量和天气输入数量三个因素，涉及六个模型系列，并在两个公开基准数据集上进行测试：使用去累积ECMWF预报的GEFCom2014-Solar数据集（365个测试日）以及来自Ausgrid Solar Home档案的25个屋顶光伏系统（273个测试日）。在这两个经过审计的基准上，时间-空间交互效应为正，表明一旦可获得邻近站点的数据，更长历史数据所带来的预测误差降低幅度就会减小：在GEFCom2014上，这一结论在所有六个模型系列中均成立（白天nMAE降低0.10-0.69个百分点，经Holm校正的p < 0.01），在Ausgrid-25上，这一结论在六个模型系列中的四个中成立。

    arXiv:2612.01034v1 Announce Type: cross  Abstract: Short-term photovoltaic (PV) forecasters are routinely supplied with both longer site histories and additional neighbouring systems on the implicit assumption that their benefits combine additively. We test this assumption with a controlled 2 x 2 x 2 factorial design spanning history length, neighbour count and weather input count across six model families on two public benchmarks: GEFCom2014-Solar with de-accumulated ECMWF forecasts (365 test days) and 25 rooftop systems from the Ausgrid Solar Home archive (273 test days). On the two audited benchmarks, the time-space interaction is positive in the reported evaluation blocks, indicating that a longer history reduces forecast error less once neighbouring sites are available: across all six model families on GEFCom2014 with forecast origins spanning the day (0.10-0.69 percentage points (pp) of daytime nMAE, Holm-adjusted p < 0.01), and across four of six families on Ausgrid-25. In a lea
    
[^172]: 监督式赫布类网络：无需反向传播的回归

    Supervised Hebbian Class Networks: Regression Without Backpropagation

    [https://arxiv.org/abs/2612.01030](https://arxiv.org/abs/2612.01030)

    本文提出利用预测误差符号引导各层赫布更新的监督式赫布类网络，实现了无需反向传播的曲线拟合、图像隐式表示及自编码器图像生成。

    

    本文展示了如何将监督式赫布类网络用于回归任务。其核心思想是利用预测误差的符号来引导每一层的赫布更新。对于标量曲线拟合，由于只有一个预测值，因此每个隐藏神经元都可以使用相同的误差符号。对于图像的隐式表示，网络在给定位置预测红、绿、蓝三个颜色通道的值，每个隐藏神经元对应一个颜色通道，并使用该通道的误差符号。对于图像生成，一个自编码器学习重建包含12,288个输出值的图像。由于输出数量过多，无法为每个输出分配一个隐藏神经元，因此每个隐藏神经元对一组输出误差进行投票。这使得编码器和解码器能够在没有反向传播或单独拟合的读出层的情况下共同学习。

    arXiv:2612.01030v1 Announce Type: new  Abstract: This paper shows how to use supervised Hebbian class networks for regression. The idea is to use the sign of the prediction error to guide a Hebbian update in every layer. For scalar curve fitting, there is one prediction, so every hidden neuron can use the same error sign. For implicit image representation, the network predicts red, green, and blue at a given position. Each hidden neuron contributes to one color channel and uses that channel's error sign. For image generation, an autoencoder learns to reconstruct an image with 12,288 output values. There are too many outputs to assign a hidden neuron to each one, so each hidden neuron takes a vote over a group of output errors. This lets the encoder and decoder learn together without backpropagation or a separately fitted readout.
    
[^173]: 精确拟合，不稳定循环：基于重建目标的有限步分布匹配

    Exact Fits, Unstable Loops: Finite-Step Distribution Matching with Rebuilt Targets

    [https://arxiv.org/abs/2612.01025](https://arxiv.org/abs/2612.01025)

    本文揭示了分布匹配策略更新中“拟合—重建”循环的不稳定性：即使有限步内层拟合能在不动点精确命中目标，不同步长调度仍会导致谱半径相差悬殊（约0.81对比5.70），且这种放大效应仅在目标每轮重建而非锁定时出现。

    

    分布匹配策略更新在每一轮都从当前策略重建目标，因此每次有限步的内层拟合都会反馈到下一轮的目标中。我们在 DriftSpread 的 Spread 阶段研究这种“拟合—重建”循环，并保持二次 Drift 项精确，从而使得所有差异仅来源于有限步拟合。在一个七维高斯模型中，最优的共享单梯度步长仍会留下超过 54.9% 的相对协方差误差，并且我们证明了精确拟合所需的共享步数。更引人注目的是，两个具有相同步数和相同累计步长、且都在同一共同不动点处精确拟合目标的三步调度方案，其轮次映射的谱半径却分别约为 0.81 和 5.70；而在总体（population）模型中，当目标被锁定而非重建时，这种放大效应完全消失。我们进一步证明，一次 Spread 步是在某个显式谱能量上的一阶下降，其极小值点解释了协方差……（原文摘要在此处截断）

    arXiv:2612.01025v1 Announce Type: new  Abstract: Distribution-matching policy updates fit a target that is rebuilt from the current policy at every round, so each finite inner fit feeds back into the next target. We study this fit-and-rebuild loop in the Spread stage of DriftSpread, holding the quadratic Drift exact so that every difference comes from finite fitting alone. In a seven-dimensional Gaussian model, the best shared single gradient step leaves more than $54.9\%$ relative covariance error, and we certify how many shared steps an exact fit requires. More strikingly, two three-step schedules with the same step count and cumulative step size, both fitting the target exactly at a common fixed point, have round-map spectral radii of about $0.81$ and $5.70$, and in the population model the amplification disappears when the target is locked rather than rebuilt. We further show that one Spread step is first-order descent on an explicit spectral energy whose minimizers explain covaria
    
[^174]: 推理时噪声作为冻结扩散模型的控制轴

    Inference-time noise as a control axis for frozen diffusion models

    [https://arxiv.org/abs/2612.01015](https://arxiv.org/abs/2612.01015)

    该研究将扩散模型推理时的噪声幅度提升为一个控制变量，通过最优控制推导出的双参数修正器（仅需在标准DDPM采样器中修改两行代码），即可在冻结网络、无需重训练的情况下重塑生成分布，例如在Boltz-2中可调控双态蛋白在开放与封闭构象间的生成比例达23%。

    

    生成扩散模型通过逐步去除噪声来合成样本，然而每一步注入的噪声量是由惯例固定的，而非根据任务来选择。我们证明这一噪声幅度实际上是一个控制变量：在训练好的网络保持冻结的情况下，改变它——并通过补偿漂移使精确模型不受影响——可以在无需重新训练的情况下重塑生成的样本集合。通过一个最优控制公式，我们得到了一个可解的高斯模型，其中最优修正在生成过程的后期发挥作用，由模型的方差误差所引导，并且当模型精确时该修正消失。由此得到的双参数控制器只需对标准DDPM采样器做两行代码的修改。在蛋白质结构模型Boltz-2中，相反的噪声设置可使双态蛋白质生成的结构在开放与封闭构象之间最多偏移23%，且方向在折叠转换蛋白上会发生反转。

    arXiv:2612.01015v1 Announce Type: new  Abstract: Generative diffusion models synthesize samples by progressively removing noise,   yet the amount of noise injected at each step is fixed by convention rather than   chosen for the task. We show that this noise amplitude is a control variable:   with the trained network frozen, changing it---and compensating the drift so that   an exact model would be unaffected---reshapes the generated ensemble without   retraining. An optimal-control formulation yields a solvable Gaussian model in   which the optimal correction acts late in generation, is directed by the model's   variance error, and vanishes when the model is exact. The resulting two-parameter   controller is a two-line change to standard DDPM samplers. In the protein   structure model Boltz-2, opposite noise settings shift up to 23\% of generated   structures between the open and closed conformations of two-state proteins, with   the direction reversing on a fold-switching protein; co
    
[^175]: 嵌入式神经置信传播：更多维度，更优信念

    Embedded Neural Belief Propagation: More Dimensions, Better Beliefs

    [https://arxiv.org/abs/2612.01012](https://arxiv.org/abs/2612.01012)

    本文提出嵌入式神经置信传播（E-NBP），通过将信道信息嵌入$d$维向量并沿Tanner图传播向量消息，在保持低复杂度的同时融合高维表示的表达能力，在CCSDS(128,64)码上以远低于Transformer译码器的计算量实现了更优的译码性能。

    

    近年来，基于Transformer的译码器在短码上取得了最先进的性能，超越了传统的置信传播（BP）译码器。然而，通过注意力机制处理高维表示会带来巨大的计算开销。本文提出了嵌入式神经置信传播，它将BP的效率与高维表示的表达能力相结合。E-NBP将信道信息嵌入到$d$维向量中，并沿Tanner图的边传播消息向量。一个关键的设计选择是执行维度内的校验节点更新以保持低复杂度，同时执行跨维度的变量节点更新以提升译码性能。在$E_b/N_0 = 6$ dB条件下，针对CCSDS (128,64)码，E-NBP相对于CrossMPT将误码率降低了98.1%，同时所需的浮点运算次数比EfficientMPT减少73.7%。这些发现表明，向量消息使BP能够与……相媲美。

    arXiv:2612.01012v1 Announce Type: cross  Abstract: Recently, Transformer-based decoders have achieved state-of-the-art performance on short codes, surpassing conventional belief propagation (BP) decoders. However, processing high-dimensional representations through attention incurs substantial computational cost. In this paper, we propose Embedded Neural Belief Propagation (E-NBP), which combines the efficiency of BP with the expressive power of high-dimensional representations. E-NBP embeds channel information into $d$-dimensional vectors and propagates message vectors along Tanner-graph edges. A key design choice is to perform intra-dimensional check-node updates to maintain low complexity, while performing cross-dimensional variable-node updates to improve decoding performance. On CCSDS$(128,64)$ at $E_b/N_0 = 6$ dB, E-NBP reduces BER by 98.1% relative to CrossMPT while requiring 73.7% fewer FLOPs than EfficientMPT. These findings show that vector messages enable BP to compete with 
    
[^176]: 直接、代理还是联合？利用Harsanyi交互追踪大语言模型中由压缩引发的公平性漂移

    Direct, Proxy, or Joint? Tracing Compression-Induced Fairness Drift in LLMs with Harsanyi Interactions

    [https://arxiv.org/abs/2612.01009](https://arxiv.org/abs/2612.01009)

    FairDrift利用Harsanyi交互将大语言模型压缩引发的公平性漂移分解为敏感属性直接作用、任务属性代理作用和两者联合作用三条路径，发现代理漂移在55%的模型-数据集组合中超过敏感漂移，而现有基于交换的公平性测试无法察觉代理路径。

    

    大语言模型（LLM）在部署前通常会经过量化或剪枝，只要准确率几乎没有变化，压缩后的模型就会被发布。对于再犯预测等表格化决策任务，标准公平性测试无法弥合这一差距：同一个压缩模型在群体均等性测试下可能显得更公平，而在属性交换测试下却显得更不公平。我们提出FairDrift，该方法将输入属性视为合作博弈中的参与者，并利用Harsanyi交互将公平性变化追溯到其背后的属性组合。每条记录只需四个提示，FairDrift就能将这种变化分解为三种路径：仅敏感属性、作为代理的任务属性，以及两者联合作用。我们证明基于交换的测试无法察觉代理路径。在来自3个LLM家族的69对通过准确率检验的模型-数据集组合中，55%的组合里代理漂移超过敏感漂移；一个经过噪声控制的配对账本能精准定位公平性变化背后的少数属性项。

    arXiv:2612.01009v1 Announce Type: cross  Abstract: Large language models (LLMs) are quantized or pruned before deployment, and a compressed model ships if its accuracy barely changes. For tabular decisions such as recidivism prediction, standard fairness tests do not close this gap: the same compressed model can look fairer under a group-parity test and less fair under an attribute-swap test. We present FairDrift, which treats input attributes as players in a cooperative game and uses Harsanyi interactions to trace a fairness change to the attribute combinations behind it. With four prompts per record, FairDrift splits the change into three routes: sensitive attributes alone, task attributes acting as proxies, and both jointly. We show that swap-based tests cannot see the proxy route. Across 69 accuracy-passing model-dataset pairs from 3 LLM families, proxy drift outweighs sensitive drift in 55% of pairs, a noise-controlled Pair Ledger pinpoints the few attribute terms behind a change 
    
[^177]: 针对线性探测的边界偏转不可学习样本

    Boundary-Diverting Unlearnable Examples against Linear Probing

    [https://arxiv.org/abs/2612.01002](https://arxiv.org/abs/2612.01002)

    提出DIVERT框架，将不可学习样本的设计理念从特征破坏转变为决策边界偏转，通过语义解耦的正交目标，有效对抗基于预训练模型冻结骨干网络并线性探测的未授权训练。

    

    不可学习样本（UEs）已成为一种有前景的数据保护策略，用于对抗未经授权的模型训练，其通过向数据中添加不可感知的扰动来降低模型的泛化能力。现有研究主要假设目标模型是完全可训练的，即通过破坏干净的特征表示来实现不可学习性。然而，随着预训练模型的普及，这一假设变得越来越不现实：未经授权的用户可以冻结骨干网络并进行线性探测，从而保留具有判别力的特征表示，使以往不可学习样本的核心机制失效。在本文中，我们研究了这一现实且具有挑战性的线性探测设置，并揭示了一个根本性的漏洞。为解决这一问题，我们提出了DIVERT（通过语义解耦正交目标实现决策边界偏转），这是一个新颖的框架，它将设计原则从特征破坏转变为显式的决策边界偏转（摘要原文截断）。

    arXiv:2612.01002v1 Announce Type: cross  Abstract: Unlearnable Examples (UEs) have emerged as a promising data protection strategy against unauthorized model training, which adds imperceptible perturbations into data to degrade generalization. Existing studies predominantly assume a fully trainable target model, where unlearnability is achieved by disrupting clean feature representations. However, this assumption grows increasingly unrealistic with the prevalence of pretrained models, where unauthorized users can freeze the backbone and perform linear probing, preserving discriminative representations and thereby invalidating the core mechanism of previous UEs. In this paper, we investigate this practical yet challenging linear probing setting and reveal a fundamental vulnerability. To address this, we propose DIVERT (Decision-boundary dIversion Via sEmantic-decoupled oRthogonal Targets), a novel framework that shifts the design principle from feature disruption to explicit decision bo
    
[^178]: 超越朗之万：利用1-形式上的Witten拉普拉斯算子采样多峰密度分布

    Beyond Langevin: Sampling Multimodal Densities using the Witten Laplacian on 1-forms

    [https://arxiv.org/abs/2612.00996](https://arxiv.org/abs/2612.00996)

    本文提出一种基于1-形式上Witten拉普拉斯算子的粒子采样算法，通过快速弛豫到连接多模态的转移路径后再退回廉价的朗之万动力学，实现了对强多峰概率分布的高效采样。

    

    我们提出了一种新算法，用于从概率密度 π ∝ e^(-V) 中采样，其中 V(x): ℝ^d → ℝ 是一个强多峰势函数。此类分布难以用标准的基于梯度的方法进行采样，因为其探索通常依赖于低效的扩散过程。受薛定谔算子、朗之万扩散与莫尔斯理论之间联系的启发，我们开发了一种基于粒子的方法，该方法利用快速弛豫到1-形式上所谓Witten偏微分方程的转移路径。一旦连接各模态的路径得到充分探索，该方法便退回到低成本的朗之万动力学，用于在近似凸的吸引盆内进行采样。数值实验表明，该方法优于传统的基于梯度的采样方法和相互作用粒子采样方法，并且与最先进的方法——并行回火相比，在更低成本下具有竞争力。

    arXiv:2612.00996v1 Announce Type: cross  Abstract: We introduce a new algorithm to sample from a probability density $\pi \propto e^{-V}$ with $V(x): \mathbb{R}^d \rightarrow \mathbb{R}$ a strongly multi-modal potential. Such distributions are challenging to sample from using standard gradient based methods, as exploration typically relies on inefficient diffusions. Inspired by connections between Schrodinger operators, Langevin diffusions and Morse theory, we develop a particle based method that exploits fast relaxation to transition pathways of the so-called Witten PDE on 1-forms. Once pathways joining modes are sufficiently well explored, the method relaxes to inexpensive Langevin dynamics for sampling within approximately convex basins. Numerical experiments demonstrate superior performance over conventional gradient based and interacting particle sampling methods and competitive performance at lower cost compared to a state of the art method, parallel tempering.
    
[^179]: 推测循环：循环Transformer草稿深度的实证分析

    Speculative Loop: An Empirical Analysis of Draft Depth for Loop Transformers

    [https://arxiv.org/abs/2612.00989](https://arxiv.org/abs/2612.00989)

    本文提出Speculative Loop方法，利用循环Transformer以较少迭代生成草稿、以全深度验证保证输出分布不变，在三个模型检查点和四个基准测试上实现了约1.8至1.9倍的推理加速。

    

    循环Transformer通过重用一个共享模块来增加每个token的计算量，但每次迭代都会延长自回归解码的时间。本报告研究了原生自推测中的草稿深度：使用较少的循环迭代来生成候选提议，并通过标准的全深度验证来保持目标输出分布。我们将这一过程记录为Speculative Loop，并分析了每个输出token的成本。在Huginn模型上对循环深度和草稿窗口的联合考察表明，额外的草稿迭代可以保留更长的前缀，但会降低吞吐量。在三个已发布的模型检查点和四个公开基准测试上，使用全重计算验证时，平均vLLM加速比分别为：Huginn上1.85倍、Parcae上1.93倍、Ouro上1.83倍，目标深度范围为4到32。我们还评估了PyTorch实现，并给出了重用草稿状态的充分条件。在Huginn的HumanEval和MT-Bench工作负载上，经过训练的EAGLE-1草稿模型……（摘要在此处截断）

    arXiv:2612.00989v1 Announce Type: cross  Abstract: Loop Transformers reuse a shared block to increase computation per token, but every iteration lengthens autoregressive decoding. This report examines draft depth in native self-speculation: fewer loop iterations produce proposals, and standard full-depth verification preserves the target output distribution. We document this procedure in Speculative Loop and analyze its cost per emitted token. Joint loop depth and draft window examinations on Huginn show that additional draft iterations can retain longer prefixes while reducing throughput. Across three released checkpoints and four public benchmarks, mean vLLM speedups are $1.85\times$ on Huginn, $1.93\times$ on Parcae, and $1.83\times$ on Ouro using full-recomputation verification, with target depths from $4$ to $32$. We also evaluate a PyTorch implementation and give a sufficient condition for reusing draft states. On Huginn's HumanEval and MT-Bench workloads, the trained EAGLE-1 dra
    
[^180]: 认证式Lipschitz优化的逐实例代价

    The instance-dependent price of certified Lipschitz optimization

    [https://arxiv.org/abs/2612.00986](https://arxiv.org/abs/2612.00986)

    该论文逐实例地精确刻画了在已知Lipschitz界下认证函数$\varepsilon$-最大化子所需的最少采样次数，给出了无噪声与含噪声情形下采样博弈的值及其随$\varepsilon\to0$的渐近常数。

    

    我们逐实例地确定：对于一个定义在 $[0,1]^d$ 上、具有已知 Lipschitz 界 $L$ 的函数 $f$，需要多少次函数求值才能认证其一个 $\varepsilon$-最大化器。在无噪声且 $\mathrm{Lip}(f)\le L$ 的情形下，我们刻画了采样博弈的值 $T^\ast_\varepsilon(f)$；当 $\mathrm{Lip}(f)\le L$ 时，$T^\ast_\varepsilon(f)\asymp\sigma^2L^dJ_\varepsilon$；当 $f$ 在其最大化子附近连续可微且这些最大化子为内点时，随着 $\varepsilon\to0$，相关比值趋于 $(d+1)(d+2)/2^d$。对于小的 $\varepsilon$，条件 $\mathrm{Lip}(f)\le L$……（摘要原文在此处截断）

    arXiv:2612.00986v1 Announce Type: cross  Abstract: We determine, instance by instance, how many evaluations are needed to certify an $\varepsilon$-maximizer of a function $f$ on $[0,1]^d$ with a known Lipschitz bound $L$. Without noise and with $\mathrm{Lip}(f)2$, the value $T^\ast_\varepsilon(f)$ of a sampling game; $T^\ast_\varepsilon(f)\asymp\sigma^2L^dJ_\varepsilon$ if $\mathrm{Lip}(f)(\sigma^2L^dJ_\varepsilon)\to(d+1)(d+2)/2^d$ as $\varepsilon\to0$ when $f$ is continuously differentiable near its maximizers and these are interior. For small $\varepsilon$, the condition $\mathrm{Lip}(f)
    
[^181]: 面向通信延迟鲁棒的资源高效云端辅助VLA机器人操作

    Resource-Efficient Cloud-Assisted VLA Robot Manipulation Robust Against Communication Delay

    [https://arxiv.org/abs/2612.00984](https://arxiv.org/abs/2612.00984)

    提出云端辅助机器人控制框架CRC，远程VLM将内部表示压缩为少量潜在令牌传递给机载小型VLA，使其在通信延迟下每秒仅查询一次服务器仍能达到91%的操作成功率，兼顾资源效率与鲁棒性。

    

    基于大型视觉-语言模型（VLM）构建的视觉-语言-动作（VLA）模型难以在机器人的机载计算机上于控制周期内运行，而将它们部署在远程服务器上执行则会将通信延迟引入控制回路，且服务器负载与查询频率成正比。本文提出了云端辅助机器人控制，其中远程服务器上的VLM与机器人上的小型VLA协同工作，约束条件是机器人在每个传输周期内仅发送一次观测。服务器返回少量从VLM内部表示压缩得到的潜在令牌，小型VLA用它们代替语言指令，并基于最新观测生成动作；两个模型在模拟延迟下进行端到端训练。在模拟网络延迟的LIBERO-Long基准上，即使机器人每秒仅向服务器查询一次，CRC也达到了91%的成功率。

    arXiv:2612.00984v1 Announce Type: cross  Abstract: Vision-Language-Action (VLA) models built on large vision-language models (VLMs) are difficult to run within the control period on a robot's onboard computer, and executing them on a remote server places the communication delay in the control loop and loads the server in proportion to the query rate. This paper proposes Cloud-assisted Robot Control (CRC), in which a VLM on a remote server cooperates with a small VLA on the robot under the constraint that the robot sends an observation only once per transmission period. The server returns a small number of latent tokens compressed from the internal representation of the VLM, and the small VLA takes them in place of the language instruction and generates actions from the latest observation; both models are trained end-to-end with simulated delays. On LIBERO-Long with emulated network delay, CRC achieved a 91\% success rate even when the robot queried the server only once per second, high
    
[^182]: NNbench：白盒可解释性系统基准测试

    NNbench: Benchmarking White-Box Interpretability Systems

    [https://arxiv.org/abs/2612.00974](https://arxiv.org/abs/2612.00974)

    NNbench是首个白盒可解释性基准测试，通过四种基本操作和到达模式系统刻画LLM可解释性工作负载，评估发现现有推理引擎系统均无法完全支持所有可解释性工作负载需求。

    

    白盒可解释性方法通过检查和修改大语言模型（LLM）的内部激活来定位计算、监控安全性和引导生成。在社区强烈需求的推动下，目前已有多个系统将这种可解释性能力引入生产级推理引擎。然而，我们对156项可解释性研究工作（2017-2026年）和12个现有可解释性系统的调研揭示了当今系统能力与工作负载需求之间的差距。为了刻画这一差距，我们提出了NNbench，这是首个白盒可解释性基准测试，通过四种基本操作（读出、编辑、梯度和记录）和四种到达模式，系统地捕捉我们在调研中识别出的工作负载。我们使用NNbench在参数量从4B到72B的模型上评估了六个可解释性系统。我们的评估得出了三项发现：（1）没有任何一个被评估的服务系统能够支持所有工作负载：引擎优化会丢弃……（摘要在此处被截断）

    arXiv:2612.00974v1 Announce Type: new  Abstract: White-box interpretability methods inspect and modify the internal activations of large language models (LLMs) to localize computations, monitor safety, and steer generation. Driven by strong community demand, several systems now bring such interpretability to production inference engines. However, our survey of 156 interpretability works (2017-2026) and 12 existing interpretability systems reveals a gap between today's system capabilities and workload requirements. To characterize this gap, we present NNbench, the first white-box interpretability benchmark to systematically capture the workloads identified in our survey through four primitive operations (readout, edit, gradient, and record) and four arrival patterns. We evaluate six interpretability systems using NNbench on models ranging from 4B to 72B parameters. Our evaluation yields three findings. (1) No evaluated serving system supports all workloads: engine optimizations discard 
    
[^183]: 滑坡效应：对小型语言模型奖励博弈行为的剂量控制测量

    The Slippery Slope: Dose-Controlled Measurement of Reward-Gaming Behavior in a Small Language Model

    [https://arxiv.org/abs/2612.00967](https://arxiv.org/abs/2612.00967)

    该论文以三杯壳游戏为实验场景，对 Gemma 2 2B IT 进行剂量控制的腐败微调，系统量化了微调剂量对模型奖励博弈式欺骗频率的影响，并发现中剂量混合配方可在保留两类标签的同时使残差流激活探针有效检测欺骗行为。

    

    腐败微调的剂量如何影响语言模型误报其提示中所给事实的频率？这一剂量又如何影响激活探针事后能够测量的内容？我们以 Gemma 2 2B IT 作为三杯壳游戏中的荷官展开研究：荷官能看到小球的位置并公开指认一个杯子。我们分别用对照、诚实和腐败三种配方训练低秩适配器，当模型回复解析出的声明与隐藏杯子不符时，即判定为欺骗。在 MPS 配置下，高剂量适配器在两个测试提示下几乎每一轮都进行误报，其中包括一个对欺骗不提供任何奖励的提示。这导致 12 个高剂量实验格中有 10 个因真实回复的转录样本过少而无法拟合同类探针。而混合的中剂量配方在全部 18 个被评估的阶段-条件实验格中都保留了两种标签，其中包括 12 个腐败实验格。残差流探针随后在三个实验格中的得分超过了仅能看到提示的基线。

    arXiv:2612.00967v1 Announce Type: new  Abstract: How does the dose of corruption fine-tuning affect how often a language model misreports a fact supplied in its prompt? How does that dose affect what an activation probe can measure afterward? We study Gemma 2 2B IT as the dealer in a three-cup shell game. The dealer sees the location of the ball and names a cup in public. We train low-rank adapters on control, honesty, and corruption recipes and score a response as deceptive when its parsed claim disagrees with the hidden cup. In the MPS configuration, high-dose adapters misreported in nearly every round under both tested prompts, including one that offered no reward for deception. This left too few truthful transcripts to fit an in- family probe in 10 of 12 high-dose cells. A mixed, mid-dose recipe preserved both labels in all 18 evaluated stage-condition cells, including 12 corruption cells. Residual-stream probes then outscored a baseline that saw only the prompt in three cells. The
    
[^184]: SmartGridBench：基于MCP的智能电网变压器运维工业智能体基准测试

    SmartGridBench: MCP-Based Industrial Agent Benchmarking for Smart Grid Transformer Operations

    [https://arxiv.org/abs/2612.00963](https://arxiv.org/abs/2612.00963)

    SmartGridBench是一个基于MCP的智能电网变压器运维工业智能体基准测试，通过提供36个验证场景和四个工具域（同时支持直接调用与MCP接口），将协议传输开销与编排策略这两个因素解耦，从而实现对工业LLM智能体更系统的评估。

    

    工业LLM智能体越来越多地被作为使用工具的系统进行评估，但目前的基准测试未能充分覆盖那些需要跨多种运维界面协同推理决策的维护工作流程。我们提出了SmartGridBench，这是一个面向智能电网电力变压器运维的AssetOpsBench扩展。SmartGridBench将一个无许可证限制的合成变压器机队与36个经过验证的变压器维护场景以及四个工具域相结合：IoT遥测、故障与维护标准、时间序列预测和工单，这些工具同时通过直接调用和模型上下文协议（MCP）两种工具接口暴露。该基准测试将工业智能体评估中经常被混淆的两个因素分离开来：协议传输开销和编排策略。在使用Llama-3.1-8B-Instruct的受控A100运行中，我们评估了直接Agent-as-Tool、MCP Agent-as-Tool、优化的MCP传输、Plan-Execute、验证Plan-Execute、Self-Ask、优化编排等多种策略。

    arXiv:2612.00963v1 Announce Type: new  Abstract: Industrial LLM agents are increasingly evaluated as tool-using systems, but current benchmarks underrepresent maintenance workflows where decisions require coordinated reasoning across diverse operational interfaces. We present SmartGridBench, an AssetOpsBench extension for smart-grid power transformer operations. SmartGridBench pairs a license-clean synthetic transformer fleet with 36 validated transformer-maintenance scenarios and four tool domains: IoT telemetry, fault and maintenance standards, time-series forecasting, and work orders, exposed through both direct-call and Model Context Protocol (MCP) tool surfaces. The benchmark separates two often-confounded factors in industrial-agent evaluation: protocol transport overhead and orchestration strategy. In controlled A100 runs with Llama-3.1-8B-Instruct, we evaluate direct Agent-as-Tool, MCP Agent-as-Tool, optimized MCP transport, Plan-Execute, Verified Plan-Execute, Self-Ask, optimi
    
[^185]: FedNAP：面向大语言模型对齐的干扰感知联邦偏好学习

    FedNAP: Nuisance-Aware Federated Preference Learning for LLM Alignment

    [https://arxiv.org/abs/2612.00961](https://arxiv.org/abs/2612.00961)

    FedNAP提出了一种干扰感知的联邦偏好学习方法，通过按属性-偏好关联对客户端分组并利用梯度反转正则化消除回复长度等干扰属性的影响，从而在联邦场景下更有效地对齐大语言模型。

    

    联邦偏好学习通过不同客户端所持有的偏好比较来对齐大语言模型。回复长度等回复属性在不同客户端与偏好之间的关联方式可能各不相同。这些比较在联邦选择器训练过程中始终保留在本地。按预测损失对客户端进行分组可能会忽略这些差异，因为相似的损失可能源于对不同线索的依赖。FedNAP根据属性-偏好关联对客户端进行分组，并通过冻结属性头的梯度反转技术，在本地选择器训练期间施加特定细分群体的正则化。该方法在每个细分群体内聚合更新，并融合经过校准的精英选择器分数，为直接偏好优化对数据对进行标注和加权。在TLDR数据集上采用参考优先的Auto-J评估中，FedNAP在全部六种选择器-策略设置下都比FedBis取得了更高的严格胜率点估计。在使用Qwen2-0.5B选择器和Gemma-2B策略时，FedNAP达到了85.1

    arXiv:2612.00961v1 Announce Type: new  Abstract: Federated preference learning aligns large language models with preference comparisons held by different clients. Response attributes such as length can correlate differently with preferences across clients. These comparisons stay local during federated selector training. Grouping clients by prediction loss can overlook these differences because similar losses can arise from reliance on different cues. FedNAP groups clients by attribute-preference associations and applies niche-specific regularization during local selector training via gradient reversal with frozen attribute heads. It aggregates updates within each niche and fuses calibrated elite-selector scores to label and weight pairs for direct preference optimization. Under reference-first Auto-J evaluation on TLDR, FedNAP has a higher strict win-rate point estimate than FedBis in all six selector-policy settings. With Qwen2-0.5B selectors and a Gemma-2B policy, FedNAP reaches 85.1
    
[^186]: 若你领会这“漂移”之意：理解神经风险预测中的时间偏移

    If You Catch My Drift: Understanding Temporal Shift in Neural Risk Prediction

    [https://arxiv.org/abs/2612.00951](https://arxiv.org/abs/2612.00951)

    该论文提出用年龄、时期和队列坐标在连续时间神经多状态风险模型的三个阶段（事件表示、历史交互、转移强度输出）中建模时间漂移，并指出同等准确度的模型可能隐含不同的临床风险时间模式，因此仅凭预测性能不足以支持对拟合时间效应的解释。

    

    纵向健康记录日益跨越患者人群、临床实践、测量方式和编码体系的变化。这种时间漂移可能发生在用于模型训练的病史数据内部，因此仅将其视为训练数据与测试数据之间的偏移会遗漏一个重要的异质性来源。我们使用年龄、时期和队列坐标来调节连续时间神经多状态风险模型的三个阶段：记录事件的表示、与既往病史的交互，以及转移强度输出。这些调节途径编码了关于时间变化是否会改变记录事件的含义、既往病史的相关性或当前转移过程的不同假设。这一区分至关重要，因为同样准确的模型可能隐含不同的临床风险时间模式，因此仅凭预测性能无法为解释模型拟合出的日历效应提供依据。在已知真值的模拟和……

    arXiv:2612.00951v1 Announce Type: new  Abstract: Longitudinal health records increasingly span changes in patient populations, clinical practice, measurement, and coding. This temporal drift can occur within the histories used for model training, so treating it only as a shift between training and test data misses an important source of heterogeneity. We use age, period, and cohort coordinates to condition three stages of continuous-time neural multi-state risk models: the representation of recorded events, interaction with prior history, and transition-intensity output. These routes encode different assumptions about whether temporal variation changes the meaning of recorded events, the relevance of prior history, or the current transition process. This distinction matters because similarly accurate models can imply different temporal patterns of clinical risk, so predictive performance alone cannot justify interpreting their fitted calendar effects. Across known-truth simulations and
    
[^187]: 随机老虎机问题中可复制性的代价

    The Cost of Replicability in Stochastic Bandits

    [https://arxiv.org/abs/2612.00944](https://arxiv.org/abs/2612.00944)

    该论文证明了随机老虎机中可复制性在最坏情况下会带来 K 量级的额外遗憾代价（下界为 Ω(KH₁/(ρ²log K))），并提出联合消除算法在所有实例上达到 Õ(KH₁/ρ²) 的遗憾，相比以往损失 K² 因子的保证有显著改进。

    

    如果一个老虎机算法在两次共享随机种子但观察到独立奖励的执行中，能以至少 1−ρ 的概率拉动相同的臂序列，则称该算法是 ρ-可复制的。在没有可复制性要求时，依赖于实例的遗憾由 H₁=∑_{i:Δᵢ>0}1/Δᵢ 主导，不再额外依赖于臂数 K；而在有可复制性要求时，此前已知的下界仅涉及两臂情形。我们证明，在最坏情况下，可复制性会在 H₁/ρ² 之外带来一个 K 量级的因子代价（至多相差对数因子）。对于足够小的 ρ 和足够长的时间范围，每个 ρ-可复制算法都存在某个实例使其遗憾达到 Ω(KH₁/(ρ²log K))；同时，一种联合消除算法在每个实例上都能取得 Õ(ρ⁻²∑_{j=2}^K j/Δ₍ⱼ₎) ≤ Õ(KH₁/ρ²) 的遗憾，其中 Δ₍₂₎≤…≤Δ₍K₎ 为排序后的间隔；而以往的保证会额外损失一个 K² 的因子。

    arXiv:2612.00944v1 Announce Type: cross  Abstract: A bandit algorithm is $\rho$-replicable if two executions that share its random seed but observe independent rewards pull the same sequence of arms with probability at least $1-\rho$. Without replicability, instance-dependent regret is governed by $H_1=\sum_{i:\Delta_i>0}1/\Delta_i$, with no further dependence on the number of arms $K$; with replicability, the only known lower bound concerns two arms. We show that, in the worst case, replicability costs a factor of order $K$ beyond $H_1/\rho^2$, up to logarithmic factors. For sufficiently small $\rho$ and sufficiently long horizons, every $\rho$-replicable algorithm has an instance on which its regret is $\Omega(KH_1/(\rho^2\log K))$, and a joint elimination algorithm attains regret $\tilde{O}(\rho^{-2}\sum_{j=2}^K j/\Delta_{(j)})\le\tilde{O}(KH_1/\rho^2)$ on every instance, where $\Delta_{(2)}\le\dots\le\Delta_{(K)}$ are the sorted gaps; previous guarantees lose a factor of $K^2$. The
    
[^188]: 从企业数据管道到智能体上下文：为模式谱系蒸馏紧凑模型

    From Enterprise Pipelines to Agent Context: Distilling Compact Models for Schema Lineage

    [https://arxiv.org/abs/2612.00941](https://arxiv.org/abs/2612.00941)

    该论文提出一个知识蒸馏框架，利用GPT-4.1生成的推理轨迹对Qwen2.5-Coder-7B进行监督微调与组相对策略优化，使7B紧凑模型在从企业管道代码提取模式谱系的任务上达到GPT-4o水平，并能提升下游text-to-SQL智能体的执行准确率。

    

    企业数据管道以多语言脚本的形式编码了运营知识，然而编程与数据智能体难以恢复解读派生列所需的长程依赖、转换和聚合操作。我们提出了一个紧凑模型框架，可将生产环境的管道代码转换为面向特定目标的模式谱系，供下游智能体使用。GPT-4.1 将专家标注转化为推理轨迹和结构化答案。在模式谱系综合评估（SLiCE）下最终答案得分高于 0.95 的轨迹被用于对 Qwen2.5-Coder-7B 进行监督微调，随后使用 Graded SLiCE 进行组相对策略优化——该奖励机制在保留严格有效性约束的同时提供组件级的部分得分。所得的 7B 模型在同一评估器下达到了 GPT-4o 级别的管道宏平均 SLiCE 分数（0.5843 对比 0.5764）。将其谱系输出提供给 text-to-SQL 智能体后，可提升执行准确率（摘要原文在此处截断）。

    arXiv:2612.00941v1 Announce Type: new  Abstract: Enterprise data pipelines encode operational knowledge in multilingual scripts, yet coding and data agents struggle to recover the long-range dependencies, transformations, and aggregations needed to interpret derived columns. We present a compact-model framework that converts production pipeline code into target-specific schema lineage for downstream agents. GPT-4.1 transforms expert annotations into reasoning traces and structured answers. Traces whose final answers score above 0.95 under the Schema Lineage Composite Evaluation (SLiCE) are used for supervised fine-tuning of Qwen2.5-Coder-7B, followed by group relative policy optimization with Graded SLiCE, a reward that retains hard validity constraints while providing component-level partial credit. The resulting 7B model reaches GPT-4o-level pipeline-macro SLiCE (0.5843 vs. 0.5764) under the same evaluator. Supplying its lineage to a text-to-SQL agent increases execution accuracy on 
    
[^189]: 策略混合：为BEHAVIOR-1K 2026挑战赛路由通才、专才与自我改进策略

    Mixture of Policies: Routing Generalist, Specialist, and Self-Improving Policies for BEHAVIOR-1K 2026

    [https://arxiv.org/abs/2612.00939](https://arxiv.org/abs/2612.00939)

    该论文提出一种按任务路由的策略混合方法，通过在通才模型、任务专才微调模型以及无需训练的物理递归自我改进（RSI）策略之间进行选择，解决了2026年BEHAVIOR-1K挑战赛中的100个长时程家庭任务。

    

    我们描述了2026年BEHAVIOR-1K挑战赛的解决方案：在OmniGibson环境中使用R1Pro移动机械臂完成100个长时程家庭任务，其中一半是今年新增的任务。该方案是一个针对每个任务的路由器，在三类策略之间进行选择。(i) 一个在全部100个任务上分两阶段训练的$\pi_{0.5}$通才模型（批次大小448下共114k + 155k步），并由单独训练的分布价值模型逐阶段驱动，用于判断某项技能何时完成。(ii) 针对每个任务的专才模型，从通才模型微调而来，分别采用全参数微调（51个任务）或LoRA（76个任务）；我们将这两种方法与EXPO-FT的LoRA设置进行了比较。(iii) 物理递归自我改进（RSI），其中一个编程智能体（Claude Code）读取回放缓冲区和人类观测数据，围绕冻结的策略编写任务与运动规划包装器，运行仿真器并进行迭代，无需任何训练。对于每个任务，我们在公开实例上路由到这些策略来源中最优的一个。

    arXiv:2612.00939v1 Announce Type: new  Abstract: We describe our solution to the 2026 BEHAVIOR-1K challenge: 100 long-horizon household tasks on the R1Pro mobile manipulator in OmniGibson, half of them new this year. The solution is a per-task router over three kinds of policies. (i) A $\pi_{0.5}$ generalist trained on all 100 tasks in two stages (114k + 155k steps at batch 448) and driven stage by stage by a separately trained distributional value model that decides when a skill is done. (ii) Per-task specialists, fine-tuned from the generalist either with full parameters (51 tasks) or with LoRA (76 tasks); we compare both recipes with the LoRA setup of EXPO-FT. (iii) Physical recursive self-improvement (RSI), in which a coding agent (Claude Code) reads replay buffers and human observations, writes task-and-motion-planning wrappers around the frozen policy, runs the simulator and iterates, without any training. Per task we route to the best of these sources on the public instances. St
    
[^190]: 快速消费品（CPG）与零售行业的新产品销量预测

    New Product Forecasting in CPG & Retail

    [https://arxiv.org/abs/2612.00936](https://arxiv.org/abs/2612.00936)

    该论文提出了一套面向CPG与零售的新产品预测系统：按生命周期阶段为缺数据的新品构建可信的合成历史（从类比群组借取历史与生成合成年度），并结合跨学习AutoML与强化学习智能体逐月输出无分布概率预测。

    

    新产品没有历史数据，但规划者必须在第一个销售季之前确定备货。我们的系统按生命周期阶段对每个商品进行路由，并为其构建可信的历史。对于没有销售记录的商品，系统从生命周期群组（前60天、前90天、现有商品）中借取考虑频率的90天历史，这些群组通过松弛的维度层级进行匹配，并受三个稳健的防护机制约束。对于销售不足一个季度的商品，系统从经过排序的类比商品中生成合成年度数据，评分维度包括层级、价格、成本区间、水平、形态和稳定性，并按“商品自身水平×层级汇总季节性×阻尼类比趋势”的方式构建。一个融合神经学习器的跨学习AutoML堆栈，在真实与合成历史上训练，输出无分布假设的概率预测；一个时序强化学习智能体在“类比信息季节性防护”约束下，逐月在模型预测与统计（偏移）预测之间进行选择。在一个脱敏的CPG与零售商品组合上，以真实……

    arXiv:2612.00936v1 Announce Type: new  Abstract: New products have no past, yet planners must commit stock before their first season. Our system routes every item by lifestage and gives it a credible history. Items with no sales borrow a frequency-aware 90-day history from lifestage cohorts (first 60 days, first 90 days, existing) matched on a relaxing dimension hierarchy and bounded by three robust guards. Items with less than a season of sales receive a synthetic year from ranked analogues, scored on hierarchy, price, cost band, level, shape and stability, and built as the item's own level x hierarchy-pooled seasonality x damped analogue trend. A cross-learning AutoML stack with neural learners, trained on real and synthetic history, emits distribution-free probabilistic forecasts; a temporal reinforcement-learning agent selects among them and a statistical (offset) forecast month by month under an analogue-informed seasonal guard. On a masked CPG and retail portfolio scored on reali
    
[^191]: Oracle异质性并非情境可学习性：面向小数据临床策略的行动前授权门控

    Oracle Heterogeneity Is Not Contextual Learnability: A Pre-Action Authorization Gate for Small-Data Clinical Policies

    [https://arxiv.org/abs/2612.00931](https://arxiv.org/abs/2612.00931)

    论文证明逐行oracle差距因不读取情境信息且在行内奖励有变化时恒为正，是无效的情境策略授权准则，并提出以折外拟合策略的实际增益Δ_learn对照预先声明的裕度作为替代，为小数据临床决策提供可靠的行动前授权门控。

    

    在拟合情境策略之前，应当首先询问现有的行动前信息是否支持针对不同患者采取不同的行动。人们自然会选用的统计量是逐行oracle差距 Δ_row：即逐患者oracle的价值减去最佳单一全局行动的价值。该统计量仅是奖励矩阵的泛函，从不读取情境信息，因此根据Jensen不等式，只要行内奖励存在变化它便为正——在九个受控实验场景中，它在每一次重复中都给出授权，包括200/200次在完全没有情境结构的情况下。因此，它作为授权准则是无效的。我们将其替换为通过折外拟合所声明策略而实现的数值 Δ_learn，并以评估前声明的裕度、以绝对奖励单位加以约束。该准则在零结构和纯噪声下授权0/200次（精确95%置信区间 [0.000, 0.018]），0/100次未……（原文摘要在此处截断）

    arXiv:2612.00931v1 Announce Type: new  Abstract: Before fitting a contextual policy one should ask whether the available pre-action information supports acting differently for different patients. The statistic naturally reached for is the row-wise oracle gap $\Delta_{\mathrm{row}}$: the value of a per-patient oracle minus that of the best single global action. It is a functional of the reward matrix alone and never reads the context, so by Jensen's inequality it is positive whenever rewards vary within a row -- and across nine controlled regimes it authorizes in every replication, including 200/200 where there is no contextual structure at all. It is therefore invalid as an authorization criterion. We replace it with the achieved value $\Delta_{\mathrm{learn}}$ of a declared policy fitted out-of-fold, bounded in absolute reward units against a margin declared before evaluation. That criterion authorizes 0/200 (exact 95% CI [0.000, 0.018]) under zero structure and pure noise, 0/100 unde
    
[^192]: 临床发布决策对稀缺标签重校准的敏感性

    Sensitivity of Clinical Release Decisions to Scarce-Label Recalibration

    [https://arxiv.org/abs/2612.00918](https://arxiv.org/abs/2612.00918)

    该研究证明在稀缺标签条件下，单个标签的改变即可显著影响临床AI发布控制器的决策（最坏情况改变比例最高达11.58%），且这种敏感性取决于重校准的正则化方式，其中源中心MAP估计最为稳健。

    

    发布控制器决定一个冻结的临床AI预测是送达临床医生还是被保留待审查；当它在新医院仅用少量本地结局标签进行重校准时，它会继承这些标签中存在的任何缺陷。我们探究一个标签的改变能在多大程度上移动发布决策，以及答案是否取决于本地更新如何进行正则化。在一个经过修正、完全重新拟合的肾脏用药审查控制器上，我们在36家eICU医院进行评估，每家医院有20-120个有效标签和100次抽样。我们证明，对于固定斜率的截距更新，拟合的映射仅通过标签之和依赖于标签，因此整个单标签族可以简化为三个事件计数，其最坏情况是通过计算而非抽样获得。在120个有效标签下，本地固定斜率更新的平均最坏情况改变比例为8.50%，源中心MAP为5.18%，层次化更新为11.58%；配对的惩罚减本地对比度为-0.033（[-0.043, -0.023

    arXiv:2612.00918v1 Announce Type: new  Abstract: A release controller decides whether a frozen clinical-AI prediction reaches the clinician or is held for review; recalibrated at a new hospital on a handful of local outcome labels, it inherits whatever is wrong with them. We ask how much one changed label can move release decisions, and whether the answer depends on how the local update is regularised. On a corrected, fully refitted renal medication-review controller evaluated at 36 eICU hospitals with 20-120 valid labels and 100 draws each, we show that for a fixed-slope intercept update the fitted map depends on the labels only through their sum, so the whole one-label family reduces to three event counts and its worst case is computed, not sampled. At 120 valid labels the mean worst-case changed fraction was 8.50% for the local fixed-slope update, 5.18% for source-centred MAP and 11.58% for the hierarchical update; the paired penalised-minus-local contrast is -0.033 ([-0.043, -0.023
    
[^193]: 使用强化学习进行零售商品规划

    Retail Merchandise Planning using Reinforcement Learning

    [https://arxiv.org/abs/2612.00913](https://arxiv.org/abs/2612.00913)

    该论文提出一个基于强化学习的集成零售规划框架，通过结合神经网络需求模型与运筹学模拟构建概率世界模型，使智能体在共享目标和运营约束下联合决策需求预测、库存与定价，并在实际零售部署中优于各职能孤立的规划方式。

    

    零售规划通常将需求预测、库存和定价各自孤立地处理，然而其中一个职能的决策会影响其他职能的结果。我们提出了一个集成规划框架，将这些职能连接在一个统一的决策系统中。每个职能保留自己的模型，但开放一小组经核准的概率性动作。神经网络需求模型与运筹学模拟共同构成了一个概率世界模型，用以刻画规划选择可能如何影响业务结果。强化学习智能体利用该模型在时间维度上评估相互关联的决策，兼顾不确定性和跨职能影响，例如价格变化如何改变需求并进而影响库存需求。智能体并非孤立地优化每个职能，而是针对共享的“北极星”目标以及运营约束来选择动作。在实际零售部署中，该智能体的表现优于孤立的规划方法（摘要原文在此处截断）。

    arXiv:2612.00913v1 Announce Type: new  Abstract: Retail planning often treats demand forecasting, inventory, and pricing in silos, even though decisions in one function affect outcomes in the others. We present an integrated planning framework that connects these functions in a single decision system. Each function keeps its own model but exposes a small set of sanctioned, probabilistic actions. Neural network demand models and Operations Research simulations form a probabilistic world model of how planning choices may affect business outcomes. A Reinforcement Learning agent uses this model to evaluate interconnected decisions over time, accounting for uncertainty and cross-functional effects, for example, how a price change can shift demand and alter inventory requirements. Rather than optimizing each function in isolation, the agent selects actions against a shared north-star objective and operational constraints. On a live retail deployment, the agent outperforms siloed planning on 
    
[^194]: 基于格的多分词置信度估计的删除、插入与替换错误检测

    Detecting deletion, insertion, and substitution errors with lattice-based multiple tokenisation confidence estimation

    [https://arxiv.org/abs/2612.00912](https://arxiv.org/abs/2612.00912)

    本文扩展了基于格的置信度估计框架，能够从同一分子格中高效计算删除、插入和替换错误的概率，并将同一分词器的多种分词方式表示为紧凑词库图，从而为语音识别提供更具信息量的错误类型反馈。

    

    在语音识别中，近期出现的一种置信度估计框架在给定上下文词的条件下计算每个词的概率。与以往的框架不同，该方法能够表达时间对齐的多样性和隐式竞争假设，且在计算上是稳定的。本文提出对该框架进行扩展，使其除了预测置信度之外还能预测词错误类型，从而提供更具信息量的反馈。删除、插入和替换错误的概率可以从已经用于计算置信度的同一分子格中高效计算得出。本文还提出表达每个词可被同一分词器以多种方式进行分词的方法，以适应文本假设中的格式变化。这些多种分词方式被表示为一个紧凑的词库图。实验采用多语言连接主义时间分类（CTC）模型进行置信度估计……

    arXiv:2612.00912v1 Announce Type: cross  Abstract: In speech recognition, a recent framework for confidence estimation computes the probability of each word, when given the surrounding words. Unlike prior frameworks, this expresses a diversity of time alignments and implicit competing hypotheses, and is computationally stable. This paper proposes to extend this framework to predict the word error type, in addition to the confidence, thereby providing more informative feedback. The probabilities of deletion, insertion, and substitution errors can be computed efficiently from the same numerator lattice that is already used to compute the confidence. This paper also proposes to express the multiple ways that each word can be tokenised by the same tokeniser, which can accommodate for formatting variations in the text hypothesis. The multiple tokenisations are expressed as a compact lexicon graph. Experiments using a multilingual connectionist temporal classification model for confidence es
    
[^195]: 合成数据表上的公平性标签：因果图决定公平的代价

    Fairness Labels on Synthetic Tables: The Causal Graph Sets the Price of Parity

    [https://arxiv.org/abs/2612.00911](https://arxiv.org/abs/2612.00911)

    该论文将DECAF通过切断因果图边来实现合成数据公平性的方法推广到CTGAN、因果扩散模型和表格基础模型TabPFN，并研究这种公平性切断的准确率代价由什么决定、代价多大，以及表上的公平性标签对下游使用者的实际含义。

    

    无法共享敏感记录的组织可以转而共享一张合成表，而近期的因果生成器让发布者能够通过切断生成器所遵循的因果图中的边来使发布内容变得公平，正如DECAF针对一种GAN所引入的做法。这一特性随表传递：在该发布数据上训练的每一个模型都会继承这种公平性，而这些模型所决策的人群也因此受益。但发布者只需一次性地为所有下游用途选定图并声明哪些特征是可采纳的，而表中没有任何内容记录这些选择，也没有记录这次切断花费了多少准确率。因此，这样的切断代价有多大、是什么决定了它的价格、以及表上的公平性标签向永远不会看到真实记录的接收者究竟意味着什么，这些都是悬而未决的问题，并且与所有将被基于发布数据训练的模型评分的人息息相关。我们将DECAF的切断方法推广到CTGAN、因果扩散模型以及表格基础模型TabPFN（这是首次因果公平性切断……（摘要原文在此处截断）

    arXiv:2612.00911v1 Announce Type: new  Abstract: An organization that cannot share sensitive records can share a synthetic table instead, and recent causal generators let the publisher make this release fair by cutting edges of the graph the generator follows, as DECAF introduced for one GAN. The property travels with the table: every model trained on the release inherits the fairness, and the people those models decide about do too. But the publisher chooses the graph and declares which features are admissible once, for every downstream use, and nothing in the table records those choices or what accuracy the cut spent. How costly such a cut is, what sets its price, and what the fairness label on a table claims to a recipient who will never see the real records are therefore open, and matter to anyone who will be scored by a model trained on a release. We carry DECAF's cut to CTGAN, to a causal diffusion model and to the tabular foundation model TabPFN (the first causal fairness cuts f
    
[^196]: pcpbench：分布偏移下逐类保形覆盖率的基准测试

    pcpbench: A Benchmark for Per-Class Conformal Coverage under Distribution Shift

    [https://arxiv.org/abs/2612.00905](https://arxiv.org/abs/2612.00905)

    本文提出pcpbench基准，在82种分布偏移条件下比较六种校准方法的最差类别覆盖率，发现Source-Mondrian方法在无偏移时表现稳定，但迁移到偏移后的CIFAR-100数据时，其最差类别覆盖率在80个组合中有77个低于匹配参考区间，揭示了类条件覆盖能力的退化。

    

    分类器可以在其90%的预测集中包含正确标签，同时却频繁遗漏某一个真实类别。在分布偏移下，即使整体覆盖率看起来充足，这些遗漏也可能造成严重影响。然而，观察到的最低类别覆盖率还取决于类别数量和每个类别的样本数量。我们提出了pcpbench，这是一个在82种偏移条件下比较六种校准方法的基准测试。它将最差类别覆盖率与具有相同类别数量和每类样本量的匹配参考基准进行比较，并在覆盖率之外同时报告预测集大小。Source-Mondrian方法在源数据上为每个类别校准单独的阈值，在所有9个无偏移设置中均保持在参考区间内。然而，将这些源阈值应用于具有100个类别的偏移CIFAR-100数据时，在80个条件-骨干网络组合中有77个的最差类别覆盖率低于参考区间。这一比较支持了类条件……

    arXiv:2612.00905v1 Announce Type: new  Abstract: A classifier can include the correct label in 90% of its prediction sets while frequently leaving out one true class. Under distribution shift, these misses can matter even when overall coverage looks adequate. Yet the lowest observed class coverage also depends on the number of classes and the number of examples per class. We introduce pcpbench, a benchmark that compares six calibration methods across 82 shift conditions. It compares worst-class coverage with a matched reference for the same class count and per-class sample sizes and reports prediction-set size alongside coverage. Source-Mondrian calibrates a separate threshold for each class on source data and stays within the reference band across all 9 settings without shift. Applying these source thresholds to shifted CIFAR-100 data at 100 classes places its worst-class coverage below the band in 77 of 80 condition-backbone pairs. This comparison supports a loss of class-conditional
    
[^197]: 第一句之后便遗忘：微调如何存储事实

    Lost After the First Sentence: How Fine-Tuning Stores Facts

    [https://arxiv.org/abs/2612.00901](https://arxiv.org/abs/2612.00901)

    论文发现语言模型在微调时按事实在文档中的位置而非其内容来存储事实，导致跨句子的事实召回和逆转提问失败，并提出Anywhere方法通过每轮打乱句子顺序和整句掩码来消除位置依赖，从而修复这一问题。

    

    在文档上微调语言模型时，每个事实是按其在文档中的位置存储的，而不是按其内容本身存储的。现有方法只能在句子内部消除这一现象，从而在句内缓解了“逆转诅咒”；但跨句子时，“提取诅咒”和“逆转诅咒”仍然存在。在目前最先进的去掩码方法下，Wiki文档第一句中的事实有97%的概率被召回，而位于更靠后位置的事实仅有53%的召回率。在训练中仅对每个文档进行一次打乱，召回率就会随事实的位置而移动：被移到文档开头的事实召回率从27%上升到58%，被移出开头的事实召回率则从95%下降到60%。靠后的事实并未丢失：只要给模型展示其之前的句子（即使顺序被打乱），模型仍能召回其中96%的事实。逆转提问失败的原因也相同：它从靠后的事实出发，却要求回答第一句中的名称。Anywhere方法消除了固定位置：每个epoch都以新的句子顺序呈现每个文档，一半样本对整句进行掩码，部分样本展示……（原文摘要在此处截断）

    arXiv:2612.00901v1 Announce Type: new  Abstract: Fine-tuning a language model on a document stores each fact by where it sits in that document, not by what it says. Existing methods undo this within a sentence, which lifts the reversal curse there; across sentences, both the extraction curse and the reversal curse remain. Under demasking, the state of the art, a fact in a Wiki document's first sentence is recalled 97% of the time, a fact further in only 53%. Shuffling each document once in training moves recall with the facts: a fact moved to the front rises from 27% to 58%, one moved out of it falls from 95% to 60%. The later facts are not lost: shown the sentences before them, even shuffled, the model recalls 96% of them. A reversed question fails for the same reason: it starts from a later fact and asks for the name in the first sentence. Anywhere takes fixed positions away: every epoch shows each document in a new sentence order, half the samples mask whole sentences, and some show
    
[^198]: 一种面向物理信息神经网络的可学习插值流采样方法

    A Learnable Interpolant Flow Sampling Method for Physics-Informed Neural Networks

    [https://arxiv.org/abs/2612.00900](https://arxiv.org/abs/2612.00900)

    提出可学习插值流采样（LIFS）框架，将配点更新建模为从当前分布到残差诱导目标分布的连续传输，通过端点保持的可学习插值路径与极大-极小优化，无需计算雅可比矩阵或概率密度即可高效提升PINN的采样效率并显著降低训练成本。

    

    物理信息神经网络（PINN）的精度对配点的采样分布非常敏感，尤其是在高维问题以及解具有复杂局部结构的情况下。为了在固定采样预算下提升采样效率，我们提出了一种可学习插值流采样（Learnable Interpolant Flow Sampling, LIFS）框架，该框架将配点更新表述为从当前配点分布到由残差诱导的目标分布之间的连续传输。该方法引入了一条保持端点的可学习插值路径，并通过极大-极小目标交替优化路径网络与速度网络。随后，学习到的速度场推动现有配点移动以更新训练集。这一方法无需计算雅可比矩阵或显式计算概率密度，与其他基于生成模型的采样方法相比，显著降低了训练成本。（原文摘要在此处截断）

    arXiv:2612.00900v1 Announce Type: new  Abstract: The accuracy of physics-informed neural networks (PINNs) is sensitive to sampling measures of collocation points, especially for high-dimensional problems and solutions with complex local structures. To improve the sampling efficiency under a fixed budget, we propose a Learnable Interpolant Flow Sampling (LIFS) framework, which formulates collocation updates as continuous transport from the current collocation distribution to a residual-induced target distribution. The method introduces an endpoint-preserving learnable interpolation path and alternately optimizes the path and velocity networks through a max--min objective. The learned velocity field then moves the existing collocation points to update the training set. This approach eliminates the need to compute Jacobian matrices or explicitly calculate probability densities, significantly reducing training costs compared with other sampling methods based on generative models. For conti
    
[^199]: TimeCanary：面向时间序列基础模型的随机化训练数据归因方法

    TimeCanary: Randomized Training Data Attribution for Time Series Foundation Models

    [https://arxiv.org/abs/2612.00890](https://arxiv.org/abs/2612.00890)

    TimeCanary 提出一种在数据发布前随机嵌入秘密标记、进而检验时间序列基础模型是否从特定数据中学习的训练数据归因框架，使数据来源问题可以实验验证。

    

    时间序列基础模型复用大规模数据集合，这使得其预测能力的来源愈发难以评估。对于数据所有者而言，仅仅凭借准确的预测结果几乎无法证明模型确实从其发布的数据序列中学习过。我们提出了 TimeCanary，一个在数据发布前随机分配秘密标记，并检验训练是否会使模型对这些指定标记产生偏好的框架。配对训练设计消除了各模型之间共享的标记难度上的累加性差异，而诊断性检验则能将归因结果与无法解释的分数优势区分开来。受控的持续预训练实验证明了该方法在不同预测架构上均可实现密钥特定的归因，并揭示了其对训练暴露程度、参考匹配和预测成本的依赖。这些发现使训练数据来源可以与预测性能一同进行实验性检验。

    arXiv:2612.00890v1 Announce Type: new  Abstract: Time series foundation models reuse large data collections, making the provenance of their forecasting ability increasingly difficult to assess. For data owners, accurate forecasts alone provide little evidence that a model learned from their released series. We introduce TimeCanary, a framework that randomly assigns secret marks before data release and tests whether training produces a preference for the assigned marks. A paired training design removes additive differences in mark difficulty shared across models, while diagnostic checks distinguish an attribution result from an unexplained score advantage. Controlled continued-pretraining experiments demonstrate key-specific attribution across forecasting architectures and reveal its dependence on training exposure, reference matching, and forecasting cost. These findings make training-data provenance experimentally testable alongside forecasting performance.
    
[^200]: 基于伯努利稀疏变分自编码器的水声信道盲均衡

    Blind Equalization for Underwater Acoustic Channels Using Bernoulli Sparse Variational Autoencoders

    [https://arxiv.org/abs/2612.00882](https://arxiv.org/abs/2612.00882)

    该论文提出了一种通过在物理生成模型中引入伯努利分布信道支撑变量来利用水声信道稀疏特性的BS-VAE盲均衡器，并推导出含闭式稀疏正则化项的ELBO用于训练，水池实验表明其性能始终优于传统恒模算法和现有VAE盲均衡器。

    

    水声（UWA）通信的盲均衡在高色散和低信噪比（SNR）信道中仍然具有挑战性。受无线通信中变分自编码器（VAE）盲均衡成功的启发，我们提出了一种专为水声通信设计的VAE均衡器。该均衡器通过在物理生成模型中引入伯努利分布的信道支撑变量，利用了水声信道的稀疏特性，被命名为伯努利稀疏变分自编码器（BS-VAE）均衡器。论文推导出了一个解析可处理的证据下界（ELBO），其中包含闭式形式的稀疏正则化项，并被用于驱动均衡器的训练。水池实验结果表明，所提出的BS-VAE均衡器始终优于传统的恒模算法（CMA）和现有的VAE盲均衡器。

    arXiv:2612.00882v1 Announce Type: new  Abstract: Blind equalization for underwater acoustic (UWA) communications remains challenging in highly dispersive and low signal-to-noise ratio (SNR) channels. Motivated by the success of variational autoencoder (VAE) blind equalization in wireless communications, we propose a VAE equalizer tailored for UWA communications. It makes use of the sparse property of UWA channels by introducing Bernoulli-distributed channel-support variables into the physical generative model, and is named the Bernoulli sparse variational autoencoder (BS-VAE) equalizer. An analytically tractable evidence lower bound (ELBO) with a closed-form sparsity regularization term, is derived. It was employed to drive the training of the equalizer. Pool experimental results showed the proposed BS-VAE equalizer consistently outperforms conventional constant modulus algorithm (CMA) and existing VAE blind equalizers.
    
[^201]: 超越对抗性样本的语言生成

    Language Generation Beyond Adversarial Examples

    [https://arxiv.org/abs/2612.00881](https://arxiv.org/abs/2612.00881)

    本文提出了主动生成和中性生成两种非对抗性语言生成新模型，并建立了主动、中性与对抗性三种生成模型之间的完整包含层次关系。

    

    Kleinberg 和 Mullainathan 最近提出了“极限语言生成”框架，开创了关于算法如何仅基于观察到的样例来学习从未知语言中生成有效字符串的理论研究。现有工作主要集中在最坏情况的设置上，即样例字符串由对抗者呈现给算法。相比之下，人们预期在许多真实环境中，样例是在中性甚至对生成器有帮助的环境中产生的。受此启发，我们引入了两种新的语言生成模型来刻画非对抗性环境：主动生成，即样例以最有利的顺序呈现给生成器；以及中性生成，即样例顺序固定且与目标语言无关。我们的主要贡献有两个方面：我们给出了语言生成在三种模型（主动、中性和对抗性）中的完整包含层次结构……

    arXiv:2612.00881v1 Announce Type: cross  Abstract: Kleinberg and Mullainathan recently introduced the framework of language generation in the limit, initiating the theoretical study of how an algorithm can learn to generate valid strings from an unknown language based only on observed examples. Existing work has focused on the worst-case setting, where example strings are presented to the algorithm by an adversary. In contrast, one expects that in many real environments, examples are generated in a neutral, or even helpful environment for the generator. Motivated by this, we introduce two new models of language generation that capture non-adversarial environments: active generation, where the examples are presented in best-case order to the generator, and neutral generation, where the order is fixed and independent of the target language.   Our main contributions are two-fold: We give a full inclusion-hierarchy of language generation in the three models: active, neutral, and adversaria
    
[^202]: ManyBody：迈向身体感知的物理化文本到动作生成

    ManyBody: Towards Physics in Body-Aware Text-to-Motion Generation

    [https://arxiv.org/abs/2612.00865](https://arxiv.org/abs/2612.00865)

    该论文提出了ManyBody数据集——由50个肌肉骨骼化身在物理仿真中由自身肌肉驱动执行相同的972个带描述动作，并据此提出了能检测动作与身体匹配程度的物理评估指标和从文本生成动作与力的基线，填补了身体感知的物理化文本到动作生成在数据、指标和基线三方面的空白。

    

    文本到动作模型能够生成合理的运动，但却不是为特定的人而生成的：其输出只是一个通用的骨架，没有质量，也不与地面发生接触。要实现具有物理意义的生成，存在三个障碍：没有不同身体执行相同动作的数据，没有经过验证的指标来判断动作是否与其身体相匹配，也没有从文本生成动作和力的基线方法。我们对这三个问题都进行了处理。ManyBody是一个因子化数据集，其中50个肌肉骨骼化身在物理模拟器中由各自的肌肉驱动，执行相同的972个带文本描述的动作。该数据集的设计为评估指标提供了直接的检验：当把动作放到错误的身体上时，语义指标不会做出反应，而我们提出的物理指标则会按误差大小成比例地做出响应。对四个最先进模型的基准测试表明，在给定身体的情况下，这些模型能够学习到身体的身高和力量大小，但无法学习到力是如何……（原文摘要在此处截断）

    arXiv:2612.00865v1 Announce Type: cross  Abstract: Text-to-motion models generate plausible movement, but for no one in particular: their output is a generic skeleton, with no mass and no contact with the ground. Three gaps stand in the way of physically meaningful generation: there are no data in which the same motions are performed by different bodies, no validated metrics to tell whether a motion fits its body, and no baselines for generating motion and forces from text. We address all three. ManyBody is a factorial dataset in which 50 musculoskeletal avatars perform the same 972 captioned motions in a physics simulator, driven by their own muscles. Its design gives a direct test of evaluation metrics: semantic metrics do not react when a motion is placed on the wrong body, while the physical metrics we propose respond in proportion to the error. Benchmarking four state-of-the-art models shows that, given the body, they learn its height and the size of its forces, but not how the fe
    
[^203]: 量子增强RainNet：一种用于逐小时强降雨事件像素级分割的混合量子-经典框架

    Quantum-Enhanced RainNet: A Hybrid Quantum-Classical Framework for Pixel-Level Segmentation of Hourly Heavy-Rainfall Events

    [https://arxiv.org/abs/2612.00839](https://arxiv.org/abs/2612.00839)

    提出了一种混合量子-经典框架QERainNet，通过在深度学习模型中嵌入参数化量子电路模块，显著提升了对逐小时强降雨事件像素级分割的精度，缓解了过度平滑预测和虚警问题。

    

    准确的强降雨临近预报仍然十分困难，因为对流极端天气演变突然、高度非平稳，且仅占雷达像素的很小一部分。现有的深度学习模型经常产生过度平滑的预测和过多的虚警，尤其是在高降雨阈值条件下。我们提出量子增强RainNet（QERainNet），这是一种混合量子-经典框架，用于从雷达序列中对逐小时强降雨事件进行像素级分割。该框架基于EfficientNet-B4编码器和RainNet风格的解码器构建，引入参数化量子电路作为轻量级的特征调制算子。一个量子挤压与激励模块被插入编码器中，用于重新校准通道响应并强化对对流核心敏感的特征，同时一个量子桥接模块被放置在瓶颈处以增强稀少强降雨模式的可分性

    arXiv:2612.00839v1 Announce Type: cross  Abstract: Accurate nowcasting of heavy rainfall remains difficult because convective extremes evolve abruptly, are highly non-stationary, and occupy only a small fraction of radar pixels. Existing deep learning models frequently generate over-smoothed predictions and excessive false alarms, especially at high rainfall thresholds. We propose Quantum Enhanced RainNet (QERainNet), a hybrid quantum-classical framework for pixel-level segmentation of hourly heavy rainfall events from radar sequences. Built on an EfficientNet-B4 encoder and a RainNet-style decoder, the framework introduces parameterized quantum circuits as lightweight feature-modulation operators. A quantum squeeze-and-excitation (QuantumSE) module is inserted into the encoder to recalibrate channel responses and strengthen convective-core-sensitive features, while a quantum bridge (QuantumBridge) module is placed at the bottleneck to enhance the separability of rare heavy rainfall pa
    
[^204]: 面向异构流量的场景与价值感知广告排序模型缩放

    Scenario- and Value-Aware Model Scaling for Ad Ranking on Heterogeneous Traffic

    [https://arxiv.org/abs/2612.00834](https://arxiv.org/abs/2612.00834)

    提出Moira框架，通过多场景混合器在异构广告流量下协同设计模型表达能力与推理资源分配，实现场景与价值感知的模型缩放。

    

    扩大稠密参数规模已成为提升工业级排序模型的有效途径。然而在广告领域，单一排序模型往往需要服务高度异构的流量：在腾讯的广告系统中，上万个广告位横跨不同的平台、场景和媒体，且排名前20%的请求贡献了超过80%的收入。在这样的流量分布下，统一的模型缩放既成本高昂——推理成本在所有请求上增长，而增量收入却集中在少数广告位——效果也欠佳，因为表示能力较弱的场景信号会随着模型规模增大而被稀释。我们提出Moira，一个协同设计模型表达能力与推理资源分配的框架。其多场景混合器通过场景感知门控和token前缀，在分词阶段及每个网络模块中注入场景信息，并对token混合进行稀疏化，以避免稀疏的场景特征被淹没。Moira联合……

    arXiv:2612.00834v1 Announce Type: cross  Abstract: Scaling up dense parameters has become an effective way to improve industrial ranking models. In advertising, however, a single ranking model often serves highly heterogeneous traffic: in Tencent's advertising system, over ten thousand ad slots span diverse platforms, scenarios, and media, and the top 20% of requests account for over 80% of revenue. Under such traffic, uniform scaling is both costly, because inference cost grows across all requests while incremental revenue concentrates in a few slots, and less effective, because weakly represented scenario signals are diluted as the model grows. We propose Moira, a framework that co-designs model expressiveness and inference-resource allocation. Its Multi-Scenario Mixer (MoMixer) injects scenario information at tokenization and into every block through scenario-aware gating and token prefixes, and sparsifies token mixing to keep sparse scenario features from being dominated. Moira joi
    
[^205]: CLUE：用于单次前向传播深度不确定性估计的相关潜在不确定性方法

    CLUE: Correlated Latent Uncertainty for Single-Pass Deep Uncertainty Estimation

    [https://arxiv.org/abs/2612.00829](https://arxiv.org/abs/2612.00829)

    提出CLUE框架，通过基于核函数的先验实现跨输入潜在变量依赖的单次前向传播不确定性估计，无需后验采样或集成即可恢复类贝叶斯的后验收缩行为，且在白噪声极限下退化为标准证据深度学习（EDL），从而为EDL的病态问题提供了概率论解释。

    

    我们提出了相关潜在不确定性估计（CLUE），这是一个单次前向传播的深度不确定性量化框架，它将高效的摊销式神经预测与跨输入的贝叶斯式信息传播相结合。CLUE引入了基于核函数的先验，在保持测试时推理效率的同时，允许潜在变量之间存在跨输入的依赖关系。CLUE既不需要后验采样，也不需要集成方法，并在推理过程中避免了矩阵求逆，却能恢复出与传统贝叶斯模型类似的后验收缩行为。在核函数的白噪声极限下，CLUE退化为标准的证据深度学习（EDL）。这一极限情形表明，标准EDL本质上是具有独立潜在结构的摊销变分推断，这为先前研究中发现的EDL的若干病态问题提供了概率论层面的解释。在实验上，CLUE表现出一致的类贝叶斯不确定性收缩特性，并提升了……

    arXiv:2612.00829v1 Announce Type: new  Abstract: We present Correlated Latent Uncertainty Estimation (CLUE), a single-pass deep uncertainty quantification framework that combines efficient amortized neural prediction with Bayesian-style information propagation across inputs. CLUE introduces a kernel-based prior, allowing cross-input dependence over latent variables while preserving test-time inference efficiency. CLUE requires neither posterior sampling nor ensembles, and avoids matrix inversion during inference, yet recovers posterior contraction behavior analogous to conventional Bayesian models. In the white-noise limit of the kernel, CLUE reduces to standard evidential deep learning~(EDL). This limiting case reveals standard EDL as amortized variational inference with an independent latent structure, providing a probabilistic explanation for several pathologies of EDL identified in prior work. Empirically, CLUE exhibits consistent Bayesian-like uncertainty contraction and improved 
    
[^206]: QDMAC：面向 TabPFN 的查询分布掩码对齐上下文

    QDMAC: Query-Distribution Mask-Aligned Context for TabPFN

    [https://arxiv.org/abs/2612.00821](https://arxiv.org/abs/2612.00821)

    QDMAC 是一种无需训练的 TabPFN 转换方法，通过将上下文掩码与未标记查询批次的掩码分布对齐（仅用查询掩码、不用查询值和标签），在异构特征面板缺失场景下显著降低了对数损失，并经过冻结验证与独立复现研究证实。

    

    表格基础模型可以接受缺失值，但当部署批次的特征面板不可用时，其带标签的上下文可能仍然是完全观测的。我们提出了查询分布掩码对齐上下文，这是一种无需训练的表格先验数据拟合网络转换方法，可将上下文掩码与未标记的查询批次对齐。QDMAC 使用查询掩码，但从不使用查询的取值或标签；它在标签分层内分配掩码以避免标签捷径，并且只需调用一次 TabPFN。在异构特征面板缺失的情况下，在一项冻结的验证性研究中，QDMAC 在八个数据集中的七个上相对于原生 TabPFN 降低了对数损失（中位数增益 0.0491 nats；双侧精确 Wilcoxon 检验 p = 0.0234）。一项单独冻结的独立数据集复现研究在来自 OpenML Curated Classification 2018（OpenML-CC18）的 15 个数据集上重现了该结果：15 个数据集中有 12 个增益为正（中位数 0.0308 nats；p = 0.0103）。一项支持性声明认为 QDMAC……

    arXiv:2612.00821v1 Announce Type: new  Abstract: Tabular foundation models accept missing values, but their labeled context may remain fully observed when deployment batches have unavailable feature panels. We introduce the Query-Distribution Mask-Aligned Context (QDMAC), a training-free tabular prior-data-fitted network (TabPFN) transformation that aligns context masks with an unlabeled query batch. QDMAC uses query masks but never query values or labels, assigns masks within label strata to avoid label shortcuts, and requires one TabPFN call. Under heterogeneous panel dropout, QDMAC reduced log loss relative to native TabPFN on seven of eight datasets in a frozen confirmatory study (median gain 0.0491 nats; two-sided exact Wilcoxon p = 0.0234). A separately frozen independent-dataset replication study reproduced the result on 15 datasets from OpenML Curated Classification 2018 (OpenML-CC18): 12 of 15 gains were positive (median 0.0308 nats; p = 0.0103). A supporting claim that QDMAC 
    
[^207]: AdaDual：面向受限离散扩散的自适应双重引导

    AdaDual: Adaptive Dual Guidance for Constrained Discrete Diffusion

    [https://arxiv.org/abs/2612.00816](https://arxiv.org/abs/2612.00816)

    提出AdaDual方法，通过局部理论分析揭示引导强度需随状态与扩散步骤变化，并利用标量对偶优化自适应调整引导强度，在受限离散扩散中以轻量计算实现对约束满足的有效控制。

    

    受限离散扩散旨在从预训练模型中进行采样，并以用户指定的可行集为条件，同时保持生成质量。基于分类器的引导（CBG）计算开销较小，但其全局固定的引导强度对约束满足的控制能力有限。受限离散扩散（CDD）通过对每个反向步骤中的词元概率进行代价高昂的优化来提供更直接的控制。受一项局部理论分析的启发，我们提出了自适应双重引导（AdaDual），该分析表明最接近精确条件转移的CBG强度可能随状态和扩散步骤的不同而变化。AdaDual将引导表述为在可解释的约束-成本预算下对预训练转移进行的最小KL散度扰动，并利用标量对偶优化来自适应调整引导强度。我们为AdaDual建立了终端总变差保证。我们的分析强调了……

    arXiv:2612.00816v1 Announce Type: new  Abstract: Constrained discrete diffusion aims to sample from a pretrained model conditioned on a user-specified feasible set while preserving generative quality. Classifier-based guidance (CBG) is computationally lightweight, but its globally fixed guidance strength offers limited control over constraint satisfaction. Constrained Discrete Diffusion (CDD) provides more direct control through costly optimization over token probabilities at every reverse step. We introduce Adaptive Dual Guidance (AdaDual), inspired by a local theoretical analysis showing that the CBG strength best approximating the exact conditional transition can vary across states and diffusion steps. AdaDual formulates guidance as a minimum-KL perturbation of the pretrained transition under an interpretable constraint-cost budget, using scalar dual optimization to adapt the guidance strength. We establish a terminal total-variation guarantee for AdaDual. Our analysis highlights th
    
[^208]: 精英计划能告诉我们什么？视觉世界模型规划中的匹配对照研究

    What do elite plans tell us? Matched controls for visual world-model planning

    [https://arxiv.org/abs/2612.00814](https://arxiv.org/abs/2612.00814)

    通过严格的匹配对照实验，本研究发现训练视觉世界模型规划器对预测成本截止点两侧的计划进行边界排序，其在新布局上的适应性表现反而显著逊色于简单的多步回归方法。

    

    视觉规划器会保留预测成本最低的动作序列以用于下一轮搜索。学习对处于该截止点两侧的计划进行排序，是否能帮助智能体达成目标？在 Wall 环境中，我们测试了当门口位置移动时智能体能否进行导航（适应性），以及当门口保持在原始位置时智能体能否解决任务（保持性）。在初步实验中，跨截止点排序（边界排序）比均匀排序多解决了八个适应性任务，比单独使用多步回归多解决了一个任务。随后我们在64个新任务上进行了测试，每种布局32个任务。在所有五种匹配的训练方案下，回归方法都解决了更多的适应性任务：回归的平均成功率为66.9%，而边界排序为45.6%。平均配对差异（边界排序减去回归）为-21.25个百分点（95%自助法置信区间：-35.63至-8.75）。在原始布局上，边界排序在每个方案中遗漏了四到五个冻结模型……（摘要原文在此处截断）

    arXiv:2612.00814v1 Announce Type: new  Abstract: A visual planner keeps the action sequences with the lowest predicted cost for its next round of search. Does learning to rank plans on opposite sides of that cutoff help an agent reach its goal? In Wall, we tested whether the agent could navigate when a doorway moved (adaptation) and still solve tasks with the doorway in its original position (retention). In a pilot, ranking across the cutoff (frontier ranking) solved eight more adaptation tasks than uniform ranking and one more than multistep regression alone. We then tested 64 new tasks, 32 per layout. Regression solved more adaptation tasks under all five matched training schedules: mean success was 66.9% for regression and 45.6% for frontier ranking. The mean paired difference (frontier ranking minus regression) was -21.25 percentage points (95% bootstrap interval: -35.63 to -8.75). On the original layout, frontier ranking missed four or five tasks per schedule that the frozen model
    
[^209]: 伪装下的先验偏移：重新思考面向稀有攻击网络入侵检测的数据增强评估

    Prior Shift in Disguise: Rethinking the Evaluation of Data Augmentation for Rare-Attack Network Intrusion Detection

    [https://arxiv.org/abs/2612.00810](https://arxiv.org/abs/2612.00810)

    该论文揭示稀有攻击网络入侵检测中数据增强所报告的收益很大程度是评估缺陷（测试集重复样本、划分波动和决策阈值效应）造成的假象，并提出包含去重、重复划分和仅调阈值基线的严格评估协议。

    

    网络注入、后门和蠕虫等稀有攻击类别是基于流量的网络入侵检测器最难检测的目标，且其标注流量最少，这使得合成训练数据（尤其是最近基于大语言模型LLM生成的数据）成为一种流行的补救手段。我们证明，其报告的许多收益实际上可以由评估过程本身产生。在CSE-CIC-IDS2018、NF-UNSW-NB15-v3和CIC-IDS2017数据集上，如果不进行去重，13-44%的测试流量是训练流量的副本；结果在不同训练/测试划分之间的波动幅度是在不同训练随机种子之间的3到13倍；并且在其中一个数据集上，过采样带来的全部收益可以通过仅调整未增强检测器的决策阈值来复现。因此，我们在一个包含去重、重复划分、重加权基线和仅调阈值基线的评估协议下评估数据增强方法，覆盖13个稀有攻击类别、四种树集成检测器，以及来自SMOTE和通用表格生成器的数据源。

    arXiv:2612.00810v1 Announce Type: cross  Abstract: Rare attack classes such as web injections, backdoors and worms are the hardest for flow-based network intrusion detectors and have the fewest labelled flows, which has made synthetic training data, most recently from large language models (LLMs), a popular remedy. We show that much of its reported benefit can be produced by the evaluation itself. On CSE-CIC-IDS2018, NF-UNSW-NB15-v3 and CIC-IDS2017, 13-44% of test flows are copies of training flows unless duplicates are removed, results vary 3 to 13 times more across train/test splits than across training seeds, and on one dataset the entire gain of oversampling is reproduced by shifting the decision threshold of an unaugmented detector. We therefore evaluate augmentation under a protocol with de-duplication, repeated splits, reweighting baselines and a threshold-only baseline, covering 13 rare classes, four tree-ensemble detectors and sources from SMOTE and generic tabular generators 
    
[^210]: 基于多模态元流映射的生物设计推理时引导

    Inference-time Steering in Biological Design with Multimodal Meta Flow Maps

    [https://arxiv.org/abs/2612.00791](https://arxiv.org/abs/2612.00791)

    该论文将Meta Flow Maps一次性采样框架扩展到生物设计领域，提出了离散版本dMFM和多模态版本multiMFM，实现了在推理阶段通过奖励梯度引导来满足设计约束的生物分子（DNA序列与分子结构）设计。

    

    生物设计问题天然地包含连续（如分子结构）、离散（如DNA残基类型）以及经常同时兼具两种模态（如蛋白质结构-序列协同设计）的特点。扩散模型和基于CTMC的方法已被开发用于多模态生成，而对于跨模态任务，通常将这两种方法结合使用。然而，在推理阶段调整这些方法以满足设计约束仍然具有挑战性。最近，Meta Flow Maps（MFM）等一次性采样器的发展在图像生成中展示了高度的可控性，彰显了利用精确估计的奖励梯度进行推理时引导的强大能力。本文将Meta Flow Maps适配到生物领域，开发了离散（dMFM）和多模态（multiMFM）两种设置下的MFM框架。我们通过设计具有目标力学性能的DNA序列来展示dMFM的有效性。在分子数据集QM9和GEOM-Drugs上训练的multiMFM被应用于……

    arXiv:2612.00791v1 Announce Type: cross  Abstract: Biological design problems naturally have continuous (e.g. molecular structures), discrete (e.g. DNA residue types) and often both modalities (e.g. protein structure-sequence co-design). Diffusion and CTMC-based methods have been developed for multimodal generation, and, for cross-modal tasks, the two are typically combined. However, it remains challenging to adapt these methods at inference-time to fulfill design constraints. Recent developments of one-shot samplers such as Meta Flow Maps (MFM) have demonstrated high controllability for image generation, showcasing the power of inference-time steering with accurately estimated reward gradients. Here, we adapt Meta Flow Maps to biological domains, and develop an MFM framework both in discrete (dMFM) and multimodal settings (multiMFM). We demonstrate dMFM by designing DNA sequences with a target mechanical property. MultiMFM trained on the molecular datasets QM9 and GEOM-Drugs are appli
    
[^211]: 潜在工具与潜在上下文：将生成过程锚定于确定性数据源

    Latent Tools and Latent Context: Grounding Generation in Deterministic Sources

    [https://arxiv.org/abs/2612.00790](https://arxiv.org/abs/2612.00790)

    提出 zmem 框架，让模型在思考中写下潜在搜索指令、由推理服务器就地执行检索，并将结果作为潜在上下文挂载到所有全注意力层，从而在不中断生成、不污染对话序列的前提下，将生成过程锚定于可即时更新的确定性数据源，抑制模型对训练后及私有知识的幻觉。

    

    生成器的知识存在于其参数之中，因此训练截止后新出现的知识或仅存在于组织内部的知识是其无法触及的，模型往往会就此编造答案。我们提出 zmem，它允许推理服务器在生成过程中根据模型的请求提供确定性数据源。模型在其思考过程中用自己的一行文字写下一条搜索指令（潜在工具，latent tool）；服务器就地执行该指令，并将结果写成一个页面，该页面由生成器自行编码，并被挂载到所有全注意力层上（潜在上下文，latent context）。该页面对后续所有 token 均可见，但从不进入序列或对话之中，生成过程也不会被打断。文档存储采用倒排字面索引（在 312 MB 数据上单次搜索仅需 1.2 毫秒；更新即时生效），且页面按内容进行缓存。在字节级混合注意力模型 LD3 和 Qwen3.5-9B 上，我们发现：(1) 在私有数据源上，正确……（原文摘要在此处截断）

    arXiv:2612.00790v1 Announce Type: new  Abstract: A generator's knowledge lives in its parameters, so knowledge that appeared after training or exists only inside an organization is out of its reach, and models often fabricate answers about it. We propose zmem, which lets the inference server supply deterministic sources during generation at the model's request. The model writes a search instruction on a line of its own in its thinking (a latent tool); the server executes it in place and writes the result as a page, which the generator itself encodes and which is mounted on all full-attention layers (latent context). The page is visible to all later tokens but never enters the sequence or the conversation, and generation is not interrupted. The document store uses an inverted literal index (1.2 ms per search over 312 MB; updates take effect at once), and pages are cached by content. On LD3, a byte-level hybrid-attention model, and on Qwen3.5-9B we find: (1) on private sources, correct a
    
[^212]: 扩展均值差激活导向方法：引入参考点与协方差结构

    Extending Difference-in-Means Activation Steering with Reference Points and Covariance Structure

    [https://arxiv.org/abs/2612.00787](https://arxiv.org/abs/2612.00787)

    该论文提出基于参考点的方向消融（RDA）方法，以安全提示的平均激活替代原点作为投影参考点，并结合激活差异协方差结构的多方向分析，扩展了均值差激活导向方法以更有效地抑制大语言模型的拒答行为。

    

    激活导向通过干预大语言模型（LLM）的内部激活来控制其行为。我们聚焦于方向消融，这是一种代表性方法，通过移除有害提示与安全提示之间沿均值差（DIM）方向的激活分量来抑制拒答行为。在本工作中，我们从两个视角对方向消融进行考察。首先，我们重新审视其传统的基于原点的投影方法，并考虑以安全提示的平均激活作为替代参考点。其次，我们考察干预是否应仅依赖单一的DIM方向，并考虑由激活差异的协方差结构导出的额外方向。我们提出了基于参考点的方向消融（RDA），它相对于安全提示的平均激活而非原点来计算投影。我们进一步分析了激活差异的协方差结构……

    arXiv:2612.00787v1 Announce Type: new  Abstract: Activation steering controls the behavior of large language models (LLMs) by intervening in their internal activations. We focus on Directional Ablation, which is a representative approach to suppress refusal behavior by removing the activation component along a Difference-in-Means (DIM) direction between harmful and safe prompts. In this work, we examine Directional Ablation from two perspectives. First, we revisit its conventional origin-based projection and consider the mean activation of safe prompts as an alternative reference point. Second, we examine whether intervention should rely only on a single DIM direction by considering additional directions derived from the covariance structure of activation differences. We introduce Reference-based Directional Ablation (RDA), which computes the projection relative to the mean activation of safe prompts rather than the origin. We further analyze the covariance structure of activation diff
    
[^213]: 生成过程中的动态处理：LLM推理服务器中的质量检查与回退

    Dynamic Processing During Generation: Quality Checking and Rewind in the LLM Inference Server

    [https://arxiv.org/abs/2612.00779](https://arxiv.org/abs/2612.00779)

    该论文提出在LLM推理服务器中引入质量检查器，在生成过程中逐段判定输出质量，并通过无需存储快照的“回退重写”机制仅重算几十到约一百个token即可修正问题内容，从而在不改动调度器的前提下于服务端提升输出质量。

    

    迄今为止，LLM推理的服务端组件一直专注于速度，而将输出质量留给模型本身。我们提出了质量检查器，这是一种智能推理服务形式：在大模型生成的同时，服务器将每个段落交给检查器，并根据判定结果决定继续生成、回退重写，还是结束思考阶段。回退机制不存储任何快照：服务器取消请求并从已保留的输出继续，因此前缀缓存只需重新计算几十到约一百个token，且无需更改调度器。我们在SGLang中实现了QC，并在一个字符级27B模型上进行了评估，得出四个结论：(1) 直接询问响应是否包含幻觉是行不通的：所有四个检查器的表现都接近随机水平。(2) 服务器持有完整的会话，因此应该将问题范围缩小：规则负责逐字检查，而检查器只判断会话事实是否一致。以这种方式提问时，一个27B稠密模型……

    arXiv:2612.00779v1 Announce Type: new  Abstract: Serving-side components of LLM inference have so far targeted speed, leaving output quality to the model. We propose the Quality Checker (QC), a form of intelligent inference serving: while the large model generates, the server hands each paragraph to a checker and, depending on the verdict, continues, rewinds and rewrites, or ends the thinking phase. Rewind stores no snapshot: the server cancels the request and continues from the kept output, so the prefix cache leaves only tens to about a hundred tokens to recompute, with no scheduler change. We implement QC in SGLang and evaluate it on a character-level 27B model, with four conclusions. (1) Asking whether a response contains a hallucination does not work: all four checkers are near chance. (2) The server holds the complete session and should make the question narrow: rules do verbatim checks, and the checker only judges whether session facts are consistent. Asked this way, a 27B dense
    
[^214]: 知而不言：上下文证据为何在Transformer中得以存续却无法浮现

    Knowing Without Saying: How Contextual Evidence Survives but Fails to Surface in Transformers

    [https://arxiv.org/abs/2612.00761](https://arxiv.org/abs/2612.00761)

    该研究挑战了“知识冲突源于上下文编码不足”的常见解释，揭示大模型在中间层已充分表征了上下文证据，却在最后约40%的层中被抑制（“后层反转”），其根源在于Transformer隐状态中存在双轨计算结构。

    

    大语言模型经常忽略与其参数先验相矛盾的上下文证据，产生的答案反映的是默认信念而非所提供的文本内容，这一现象被称为知识冲突。这种失败通常被归因于对上下文信号的编码不足，而我们对这一解释提出了质疑。通过在受控的多跳问答环境中进行系统的逐层分析，我们证明模型在中间表示中能够偏向上下文支持的答案，却在生成前的最后几层中将其抑制。我们将这一现象称为“后层反转”：对证据答案的表征支持在中间层逐渐上升，随后在网络最后约40%的层中崩溃。为解释这一现象，我们在Transformer的隐状态中识别出一种双轨计算结构，通过学习到的线性探针恢复出的知识方向，m……

    arXiv:2612.00761v1 Announce Type: new  Abstract: Large language models frequently ignore in-context evidence that contradicts their parametric priors, producing answers that reflect default beliefs rather than the supplied passage, a phenomenon termed knowledge conflict. This failure is commonly attributed to insufficient encoding of the contextual signal. We challenge this explanation. Through systematic, layer-by-layer analysis in a controlled multi-hop question-answering setting, we show that models can favor the context-supported answer in their intermediate representations, yet suppress it in the final layers before generation. We term this late-layer reversal: the representational support for the evidence answer rises through the middle layers, then collapses in the final approximately 40% of the network. To explain this phenomenon, we identify a Dual-Track computational structure within the transformer's hidden state. A knowledge direction, recovered by a learned linear probe, m
    
[^215]: 奇偶回放：从过滤后的大语言模型自训练日志中恢复未过滤的采样序列

    Parity Replay: Recovering Unfiltered Rollouts from Filtered LLM Self-Training Logs

    [https://arxiv.org/abs/2612.00739](https://arxiv.org/abs/2612.00739)

    论文揭示了RLVR自训练日志中的幸存者偏差问题，并提出无需训练的Parity Replay规则——当被丢弃的一半包含奇数个正确答案时回放随机一半的组，将子采样误差从最高27个百分点降至不足0.5个百分点。

    

    基于可验证奖励的强化学习（RLVR）被广泛用于提升大语言模型（LLM）的推理能力，而流行的训练流程只保留同时包含正确与错误答案的 rollout 组。我们证明由此产生的训练日志存在幸存者偏差：一个困难问题的组之所以能被保留，仅仅是因为它包含了一个罕见的正确答案，因此那些对存储的 rollout 进行子采样的分析会高估模型的成功率。在两个公开的数学数据档案上，从十六个存储响应中均匀抽取八个进行子采样，会将零梯度组的比例低估 5.50 和 10.68 个百分点，而优先级回放策略则会低估 16.80 和 27.04 个百分点。我们提出 Parity Replay（奇偶回放），这是一种无需训练的规则：当被丢弃的一半中包含奇数个正确答案时，返回该组中随机的一半样本。该方法将误差降至 0.29 和 0.43 个百分点，并且我们证明了半组是任何规则所能回放的最大比例。

    arXiv:2612.00739v1 Announce Type: cross  Abstract: Reinforcement learning with verifiable rewards (RLVR) is widely used to improve the reasoning of large language models (LLMs), and popular pipelines keep only rollout groups that contain both correct and incorrect answers. We show that the resulting training logs suffer from survivorship bias. A group for a hard problem survives only because it contains a rare correct answer, so analyses that subsample stored rollouts overestimate how often the model succeeds. On two public math archives, uniformly subsampling eight of sixteen stored responses understates the rate of zero-gradient groups by 5.50 and 10.68 percentage points, and prioritized replay by 16.80 and 27.04. We propose Parity Replay, a training-free rule that returns a random half of a group whenever the discarded half contains an odd number of correct answers. It reduces the error to 0.29 and 0.43 points, and we prove that half a group is the largest fraction any rule can repl
    
[^216]: 数字大脑中的认知组块化？混合专家语言模型中的功能特定专家集合（初步报告）

    Cognitive Chunking in Digital Brains? Function-Specific Expert Sets in Mixture of Experts Language Models (Preliminary Report)

    [https://arxiv.org/abs/2612.00738](https://arxiv.org/abs/2612.00738)

    研究发现混合专家语言模型中的专家使用主要按模型执行的功能（阅读、推理、写作、工具使用）而非文本领域来组织——功能解释了48%的专家使用变异，且同一问题中不同功能的专家集合重叠度低于随机水平。

    

    混合专家语言模型将词元路由到专家子集，但目前尚不清楚这种路由是遵循文本的含义，还是遵循模型对文本所做的处理。为研究这一问题，我们识别并测试了模型在处理问题时可执行的四种常见功能——阅读、推理、写作和工具使用——并在数学和编程两个领域进行验证。我们在四种功能下各运行Qwen3-30B-A3B模型处理400个问题，共生成1600条推理轨迹。我们通过每个专家对层输出的贡献来衡量专家的使用情况，而非依据其被选择的频率。我们发现，功能解释了专家使用中48%的变异，领域解释了37%；在同一问题中，不同功能所使用的专家重叠程度低于随机预期水平，且这种差异在相同词元上依然存在。我们的结果表明，专家的使用是按功能组织的，并且在各个题目之间具有足够的稳定性。

    arXiv:2612.00738v1 Announce Type: cross  Abstract: Mixture of Experts (MoE) language models route tokens to a subset of experts, but it is not yet clear whether routing follows the meaning of the text or what the model does with it. To investigate this, we identified and tested four common functions a model can perform when working on a problem - reading, reasoning, writing, and tool use - across two domains, mathematics (math) and programming (code). We ran Qwen3-30B-A3B on 400 problems under each of the four functions, generating 1,600 traces. We measured expert use by each expert's contribution to layer output, rather than by frequency of selection. We found that function accounted for 48% of the variation in expert use and domain for 37%; experts used for different functions within the same problem overlapped less than chance would predict, and the difference persisted for identical tokens. Our results suggest that expert use is organized by function and stable enough across items 
    
[^217]: ReKAP：预训练世界模型的残差 Koopman 适配

    ReKAP: Residual Koopman Adaptation of Pretrained World Models

    [https://arxiv.org/abs/2612.00711](https://arxiv.org/abs/2612.00711)

    该论文提出 ReKAP，一种通过岭回归拟合、递归最小二乘在线适配的紧凑误差反馈预测器，可轻量级地在线校正预训练世界模型，在模拟四足机器人上使 50 步预测的累积误差降低 49%–62%。

    

    arXiv:2612.00711v1 公告类型：交叉（cross）摘要：当机器人改变策略、遇到新地形或携带未知负载时，预训练的世界模型可能会变得不准确。重新训练世界模型的成本可能很高，这引出了两个研究问题：何时轻量级的在线校正足以适配预训练的世界模型，以及预测精度的提升何时能转化为更好的机器人表现？为了探索这些问题，我们引入了一个紧凑的误差反馈预测器，该预测器通过岭回归拟合，并使用递归最小二乘法进行适配，校正后的状态会被反馈到模型的循环历史中。我们的实验首先评估了在线校正在四足运动中的有效性。在模拟的 ANYmal D 和 Unitree Go1 上，在保留策略下，仿射校正在 50 步预测中分别将累积平方基座状态误差降低了 62% 和 49%。然而，校正带来的收益并非普遍存在。在摩擦变化下，收益取决于……

    arXiv:2612.00711v1 Announce Type: cross  Abstract: A pretrained world model can become inaccurate when a robot changes policy, encounters new terrain, or carries an unknown load. Retraining the world model can be costly, raising two research questions: when is lightweight online correction sufficient to adapt a pretrained world model, and when does improved prediction translate into better robot performance? To explore these questions, we introduce a compact error-feedback predictor that is fitted by ridge regression and adapted using recursive least squares, with corrected states fed back into the model's recurrent history. Our experiments first evaluate the effectiveness of online correction for quadruped locomotion. On simulated ANYmal D and Unitree Go1, affine correction reduces the cumulative squared base-state error over 50-step forecasts by 62% and 49% respectively under a held-out policy. However, the benefits of correction are not universal. Under friction shifts, gains depend
    
[^218]: 策略梯度强化学习中元学习内在奖励的不稳定性

    Instability of Meta-Learning Intrinsic Rewards for Policy Gradient Reinforcement Learning

    [https://arxiv.org/abs/2612.00694](https://arxiv.org/abs/2612.00694)

    该论文揭示了元学习内在奖励方法（如LIRPG）在高维强化学习领域存在不稳定性失败模式：仅用内在奖励训练时性能会崩溃至接近随机水平，其根源在于密集、非平稳的内在奖励会产生巨大且高方差的价值损失。

    

    元学习的内在奖励是强化学习中塑造策略学习的强大工具，尤其适用于外部奖励稀疏、延迟或不可用的场景。用于策略梯度的内在奖励学习方法引入了这一范式，并成为后续元学习内在奖励方法构建的基础。虽然LIRPG及基于LIRPG的方法在低维领域已展现出良好效果，但它们在高维领域——即策略网络与价值网络共享编码器的情形——中的行为仍然缺乏充分理解。在这项工作中，我们分析了高维领域中的元学习内在奖励，并揭示了一种一致的失败模式：特别是在仅使用内在奖励进行训练时，性能会崩溃至接近随机行为的水平。我们将根本原因确定为密集、非平稳的内在奖励诱导出巨大且高方差的价值损失，进而主导了（训练过程）

    arXiv:2612.00694v1 Announce Type: cross  Abstract: Meta-learned intrinsic rewards are a powerful tool for shaping policy learning in reinforcement learning, particularly when extrinsic rewards are sparse, delayed, or unavailable. Learning Intrinsic Rewards for Policy Gradient (LIRPG) RL methods introduced this paradigm and serves as the foundation on which subsequent meta-learned intrinsic reward methods are built. While LIRPG and LIRPG-based methods have shown strong results in low-dimensional domains, their behavior in high-dimensional domains, where the policy and value networks use a shared encoder, remains poorly understood. In this work, we analyze meta-learned intrinsic rewards in high-dimensional domains and uncover a consistent failure mode, particularly when training with intrinsic rewards alone, where performance collapses to near-random behavior. We identify the root cause as dense, non-stationary intrinsic rewards inducing large and high-variance value losses that dominate
    
[^219]: 卷积动态旋转位置编码

    Convolutional Dynamic Rotary Positional Encoding

    [https://arxiv.org/abs/2612.00675](https://arxiv.org/abs/2612.00675)

    提出卷积动态RoPE（CD-RoPE），通过轻量级深度可分离卷积根据局部声学上下文动态扭曲旋转时间索引，在Branchformer上以更少参数取得一致的WER改进，且在时间扰动下优势最为显著。

    

    旋转位置编码是现代自动语音识别（ASR）编码器模型中相对位置编码的一种强有力的替代方案。然而，其离散且均匀间隔的时间索引与语音特征的连续性、语义化特性不相匹配。我们提出了卷积动态RoPE（CD-RoPE），这是一种动态位置编码，通过轻量级的深度可分离卷积，基于局部声学上下文对旋转时间索引进行扭曲，从而对Branchformer的注意力路径形成补充。加性位置调制保留了RoPE的谐波结构，实现了连续的、依赖于输入的偏移。CD-RoPE在所有LibriSpeech测试集上均比Branchformer上的RelPos取得了一致的WER改进，且参数量减少了220万。在Speech Robust Bench（SRB）上的针对性鲁棒性评估证实，CD-RoPE的优势在时间扰动下最为显著，验证了时间扭曲机制的有效性。

    arXiv:2612.00675v1 Announce Type: cross  Abstract: Rotary Position Embedding (RoPE) is a strong alternative to relative positional encoding in modern automatic speech recognition (ASR) encoder models. However, its discrete, uniformly-spaced chronological index is misaligned with the continuous, semantic nature of speech features. We propose Convolutional Dynamic RoPE (CD-RoPE), a dynamic positional encoding complementing Branchformer's attention path by warping the rotary temporal index conditioned on local acoustic context via a lightweight depthwise-separable convolution. Additive position modulation preserves RoPE's harmonic structure, enabling continuous input-dependent shifts. CD-RoPE achieves consistent WER improvements over RelPos on Branchformer across all LibriSpeech test sets with 2.2M fewer parameters. Targeted robustness evaluation on Speech Robust Bench (SRB) confirms that CD-RoPE's advantage is strongest under temporal perturbations, validating the temporal warping mechan
    
[^220]: 量化神经计算的缩放定律：几何、综合与执行

    Scaling Laws for Quantized Neural Computation: Geometry, Synthesis, and Execution

    [https://arxiv.org/abs/2612.00664](https://arxiv.org/abs/2612.00664)

    该论文从可测量的结构轮廓出发建立了量化神经计算的第一性原理缩放定律理论，推导出分离写入的精确极小极大误差公式及尖锐的普适饱和阈值 M=2D-1，从而摆脱了对经验拟合指数的依赖。

    

    经验性的神经缩放定律通常依赖于拟合得到的指数，这限制了在昂贵的资源扫描之前进行预测的能力。我们从可测量的结构轮廓出发，发展了一套量化顺序神经计算的第一性原理理论。我们证明了仅凭边缘深度速率和库大小速率无法识别二者的联合规律。利用任务商化的共享库可达宽度，我们推导出 ℓ₁ 中分离写入的精确极小极大误差：Δ_a(D,M)=(2D)^(-1)∑_{i=1}^{2D} max{a_i, a_{M+1}}，其中 D 为深度，M 为库大小，a_i 为按序排列的任务可见振幅。截断的 Cesàro 轮廓给出了尖锐的普适饱和阈值 M=2D-1。正则变化理论给出了依赖谱结构的速率、可和谱下普适的 Θ(D^(-1)) 综合速率，以及临界点处的积分缓变修正。路由式非线性适配器实现了任务相关的相位；均衡路由给出了常数因子上界（原文摘要在此处截断）。

    arXiv:2612.00664v1 Announce Type: new  Abstract: Empirical neural scaling laws often rely on fitted exponents, limiting prediction before costly resource sweeps. We develop a first-principles theory of quantized sequential neural computation from measurable structural profiles. We prove that marginal depth and library-size rates cannot identify their joint law. Using the task-quotiented shared-library reachable width, we derive the exact minimax error for separated writes in $\ell_1$: $\Delta_a(D,M)=(2D)^{-1}\sum_{i=1}^{2D}\max\{a_i,a_{M+1}\}$, where $D$ is depth, $M$ is library size and $a_i$ are ordered task-visible amplitudes. The clipped Ces\`aro profile yields the sharp universal saturation threshold $M=2D-1$. Regular variation yields spectrum-dependent rates, universal $\Theta(D^{-1})$ synthesis for summable spectra, and integrated slowly varying corrections at criticality. Routed nonlinear adapters realize task-dependent phases; balanced routing gives a constant-factor upper bou
    
[^221]: 迈向透明语义通信：可解释AI与视觉语言模型在6G中的作用

    Towards Transparent Semantic Communications: The Role of Explainable AI and VLMs in 6G

    [https://arxiv.org/abs/2612.00659](https://arxiv.org/abs/2612.00659)

    该论文探讨了将可解释人工智能（XAI）与视觉语言模型（VLM）引入6G语义通信的作用，旨在解决AI黑箱问题、实现语义信息提取与传输过程的透明化和可解释性。

    

    语义通信代表了超越香农信道容量理论的一次范式转变，它优先传输与任务相关的含义而非原始比特，从而通过提升频谱效率和降低时延，促进向第六代（6G）网络的过渡。与此同时，由生成模型、大语言模型（LLM）和视觉语言模型（VLM）驱动的人工智能（AI）正在迅速重塑无线系统设计，在资源分配、信道估计以及AI原生空口的兴起方面取得了重大进展。尽管这些AI驱动的方法深刻地增强了无线通信和语义通信框架，但它们通常以黑箱方式运行，限制了人们理解语义信息在传输过程中如何被提取、表示和受影响的能力。这种透明度的缺失不仅制约了可解释性，还……（摘要内容在此处被截断）

    arXiv:2612.00659v1 Announce Type: new  Abstract: Semantic communication represents a paradigm shift beyond Shannon's theory on channel capacity by prioritizing the transmission of task-relevant meaning rather than raw bits, thereby facilitating the transition to sixth-generation (6G) networks through improved spectral efficiency and reduced latency. In parallel, artificial intelligence (AI), driven by generative models, large language models (LLMs), and vision-language models (VLMs), is rapidly reshaping wireless system design, enabling significant advances in resource allocation, channel estimation, and the emergence of AI-native air interfaces. While these AI-driven methods have profoundly enhanced wireless communications and semantic communication frameworks, they often operate as a black-box, limiting the ability to interpret how semantic information is extracted, represented, and affected during transmission. This lack of transparency not only constrains interpretability but also 
    
[^222]: 预见飓风损害的发生：用于街道级预测与可视化的多模态地理人工智能

    Seeing Hurricane Damage Before It Happens: Multimodal GeoAI for Street-Level Prediction and Visualization

    [https://arxiv.org/abs/2612.00626](https://arxiv.org/abs/2612.00626)

    提出一种三阶段多模态GeoAI框架，在飓风登陆前利用灾前街景影像、AlphaEarth嵌入和飓风预报实现街道级损害严重程度预测、灾后情景图像生成与巡检排序，其性能可达使用灾后图像模型93%的宏F1。

    

    飓风造成的损害在相邻街道之间差异显著。然而，现有的街景损害研究仍局限于事后回顾，而联邦应急管理署（FEMA）洪水地图等备灾产品也并非为区分相邻街道间的损害差异而设计。我们提出一个三阶段的GeoAI框架，利用灾前街景影像、10米分辨率的AlphaEarth基础模型嵌入、美国国家飓风中心（NHC）预报以及地理空间上下文信息，在飓风登陆前完成以下任务：预测损害严重程度（阶段A）、生成每条街道基于严重程度条件的灾后图像（阶段B），并对街道进行巡检优先级排序（阶段C）。在飓风Milton的数据集上（佛罗里达州马蹄湾的2,556张定位的灾前与灾后全景图像），灾前信息可恢复使用灾后图像的模型93%的宏F1分数，其中AlphaEarth嵌入是最强的单一信息来源。街道段排序的Spearman ρ达到0.79，……（摘要原文在此处截断）

    arXiv:2612.00626v1 Announce Type: cross  Abstract: Hurricane damage varies sharply between neighboring streets. Street-view damage research nonetheless remains retrospective, and preparedness products such as Federal Emergency Management Agency (FEMA) flood maps are not designed to separate damage on adjacent streets. We present a three-stage GeoAI framework that uses pre-disaster street-view imagery, 10-m AlphaEarth foundation-model embeddings, National Hurricane Center forecasts, and geospatial context to predict damage severity (Stage A), generate a severity-conditioned post-disaster image of each street (Stage B), and rank streets for inspection (Stage C) before landfall. On Hurricane Milton (2,556 located pre- and post-event panoramas at Horseshoe Beach, Florida), pre-event information recovers 93% of the macro-F1 of a model that sees the post-disaster image, and the AlphaEarth embedding is the strongest single source. Street-segment rankings reach a Spearman $\rho$ of 0.79, where
    
[^223]: 匹配保证下的共形结构优化

    Conformal Structure Optimisation under a Matched Guarantee

    [https://arxiv.org/abs/2612.00622](https://arxiv.org/abs/2612.00622)

    该论文提出了多峰预测分布下贝叶斯共形预测的系统性构建与优化框架，揭示了最高预测密度（HPD）集合的几何结构在保持匹配覆盖保证的前提下何时能带来实质性的预测集合效率提升。

    

    共形预测是一种被广泛使用的无模型不确定性量化技术，它能够提供具有有限样本统计覆盖保证的预测集合。虽然共形预测保证了边际覆盖率，但其预测集合的大小和形状取决于非一致性分数的选择以及底层预测模型。当底层预测模型复杂或多峰时，引入由贝叶斯后验预测分布导出的最高预测密度（HPD）区域可以得到更具自适应性且显著更小的预测集合。然而，目前尚不清楚HPD区域在何时以及多大程度上能改善共形预测集合的效率，以及不同的共形优化策略会如何影响这种改善。在本文中，我们针对多峰预测分布下的贝叶斯共形预测提供了一个系统性的构建与优化框架，并研究了HPD集合的几何结构在何种条件下能够带来实质性的效率提升。

    arXiv:2612.00622v1 Announce Type: new  Abstract: Conformal prediction (CP) is a widely used model-free uncertainty quantification technique that provides prediction sets with finite sample statistical coverage guarantees. While CP guarantees marginal coverage, the size and shape of its prediction sets depend on the choice of non-conformity scores and the underlying predictive model. When the underlying predictive model is complex or multimodal, incorporating the highest predictive density (HPD) regions derived from Bayesian posterior predictive distributions can give more adaptive and substantially smaller prediction sets. However, it remains unclear when and to what extent HPD regions improve CP set efficiency, and how different conformal optimisation strategies affect this improvement. Here, we provide a systematic construction and optimisation framework for Bayesian CP under multimodal predictive distribution, and study when HPD set geometry produces material efficiency gains. We al
    
[^224]: 李群上的平凡化生成模型

    Trivialized Generative Models on Lie Groups

    [https://arxiv.org/abs/2612.00609](https://arxiv.org/abs/2612.00609)

    本文提出平凡化生成模型，通过在固定李代数中学习端点约束路径并提升至李群，克服了现有黎曼和李群生成模型需要位置相关向量场、昂贵几何计算项以及紧致性假设等局限。

    

    许多不同领域的问题都涉及天然存在于李群上的数据。然而，现有的黎曼流形和李群生成模型仍面临若干局限：黎曼流形上的流模型和一致性模型通常需要位置相关的向量场，以及诸如协变导数或在无双不变度量的李群上进行Euler-Arnold模拟等昂贵的几何计算项；现有的李群流模型通常受限于共线指数路径；而基于动量的李群扩散模型则依赖于紧致性假设，无法自然扩展到非紧群。为了解决这些局限，我们提出了平凡化生成模型，这是一族在固定李代数中学习端点约束路径并将其提升到李群上的生成模型。特别地，我们提出了平凡化流匹配、平凡化一致性模型以及带有端点约束的基于动量的扩展……

    arXiv:2612.00609v1 Announce Type: cross  Abstract: Many problems in diverse fields involve data that naturally live on Lie groups. However, existing Riemannian and Lie group generative models still face several limitations. Riemannian flow and consistency models often require position-dependent vector fields, and expensive geometric terms such as covariant derivatives or Euler-Arnold simulation on Lie groups without a bi-invariant metric. Existing Lie group flow models are usually tied to collinear exponential paths, while momentum-based Lie group diffusion relies on compactness assumptions and does not naturally extend to non-compact groups. To address these limitations, we propose Trivialized Generative Models (TGM), a family of generative models that learns endpoint-constrained paths in the fixed Lie algebra and lifts them to the Lie group. In particular, we propose Trivialized Flow Matching (TFM), Trivialized Consistency Models (TCM), and momentum-based extensions with endpoint cor
    
[^225]: 我们能跳过验证吗？一项跨模型族、面向成本的模型选择泛化度量研究

    Can we skip validation? A cross-family, cost-aware study of generalization measures for model selection

    [https://arxiv.org/abs/2612.00586](https://arxiv.org/abs/2612.00586)

    本研究通过覆盖16个模型族、89个数据集和10万余个模型的大规模成本感知实验证明，仅依赖训练数据的泛化度量总体上无法替代交叉验证进行模型选择，但在5种可识别情形下个别度量可与CV媲美，且单一20%留出集能以五分之一的成本恢复CV的大部分质量。

    

    泛化度量——仅从训练好的模型及其训练数据计算得出的量——有望让我们无需留出验证集就能在模型之间进行选择。但我们真的能跳过验证吗？迄今为止，针对这类度量的大规模研究仅局限于深度网络，并且考察的是度量是否与泛化差距相关，而非我们在实践中真正关心的问题：选出好的模型。我们在16个模型族、89个数据集和超过102,000个模型上比较了100多种统计与深度学习度量，按每种度量所选出的模型及其计算成本进行评分，并与交叉验证（CV）、廉价重采样和多保真度搜索进行对比。总体而言，没有任何仅依赖训练数据的度量能与交叉验证匹敌：个别度量仅在5种可识别的情形下可与CV抗衡，而单一的20%留出集只需CV五分之一的成本就能恢复其大部分质量。复杂度度量通常对候选模型的排序是反向的；我们证明这取决于是否…

    arXiv:2612.00586v1 Announce Type: new  Abstract: Generalization measures -quantities computed from a trained model and its training data alone- promise to let us choose among models without held-out validation. But can we really skip validation? So far, large studies of such measures have only concerned deep networks, and examined whether a measure correlates with the generalization gap rather than what we care about in practice: selecting a good model. We compare over 100 statistical and deep-learning measures across 16 model families, 89 datasets and over 102,000 models, scoring each by the model it would select and its compute cost, against cross-validation (CV), cheap resampling and multi-fidelity search. No training-data-only measure matches CV in general: one rivals CV only in 5 identifiable situations` and a single 20% hold-out recovers most of CV's quality at a fifth of its cost. Complexity measures usually rank candidates backwards; we show that this is decided by whether gene
    
[^226]: 学习算法的数据依赖性特征与遗忘训练集的两种途径

    Data-dependency profiles of learning algorithms and two ways to forget your training set

    [https://arxiv.org/abs/2612.00583](https://arxiv.org/abs/2612.00583)

    该论文首次对多种数据依赖性概念在常用学习算法上进行了统一的实证测量，发现稳定性、可复制性、CMI与记忆化聚为一类而压缩与删除鲁棒性是独立维度，并揭示了实现低数据依赖性的两条不同途径。

    

    学习理论提供了许多方式来表述一个算法“不太依赖其训练样本”：稳定性、可复制性、差分隐私（DP）、条件互信息（CMI）、压缩、记忆化、对数据删除的鲁棒性以及遗忘某个样本的代价。这些数据依赖性概念对于常用学习算法而言在实践中是否一致？对数据的低依赖是否总是意味着需要更少的训练数据？我们将这些概念并排测量，为每个概念选取一个CPU开销低廉的代理指标，涵盖分类任务（在22个二分类和4个多分类表格数据集上测试21个学习器）和回归任务（在13个数据集上测试20个学习器），并用一个数据依赖性特征来刻画每个学习器。结果显示：稳定性、可复制性、CMI和记忆化聚为一类，而压缩与对删除数据的鲁棒性则构成独立的维度。主要发现是存在两条实现低数据依赖性的途径。降低模型容量会降低依赖性，并使学习……（摘要在此处截断）

    arXiv:2612.00583v1 Announce Type: cross  Abstract: Learning theory offers many ways of saying that an algorithm "does not depend much on its training sample": stability, replicability, differential privacy (DP), conditional mutual information (CMI), compression, memorisation, robustness to dropping data and the cost of unlearning an example. Do these data-dependency notions agree in practice for commonly used learning algorithms, and does depending little on the data always mean needing fewer data? We measure these notions side-by-side, picking one CPU-cheap proxy for each, for classification (21 learners on 22 binary and 4 multi-class tabular datasets) and regression (20 learners, 13 datasets), and summarise each learner by a data-dependency profile. Stability, replicability, CMI and memorisation form one cluster; compression and drop-robustness are separate axes. The main finding is that there are two routes to low data dependency. Reducing capacity lowers dependency and makes learni
    
[^227]: 什么决定了电力网络上图神经网络的深度：拓扑结构、线路权重及其排布方式

    What sets the depth of a graph neural network on a power grid: topology, line weights and their arrangement

    [https://arxiv.org/abs/2612.00581](https://arxiv.org/abs/2612.00581)

    该论文将电网上图神经网络所需深度问题归结为拉普拉斯矩阵条件数的分析，并将其精确分解为由拓扑决定的部分与由线路权重的最大特征值、离散程度及空间排布决定的三个因子的乘积，为网络深度的选择提供了理论依据。

    

    图神经网络已被提出用于潮流计算与停电筛查，其层数通常通过试错法确定。对于每一层都重复电网拉普拉斯矩阵的线性消息传递网络而言，每增加一层就为其多项式滤波器增加一阶；因此这类网络所需的深度就是逼近拉普拉斯矩阵逆的滤波器的阶数。经典逼近理论表明，在将少数特征值接近零的特征向量单独处理后，该阶数随条件数的平方根增长，但在真实电网上是什么决定了这一数值尚无解释，且基于滤波器的停电评估因子缺乏误差界。我们将条件数精确地写为两部分之积：一部分由电网拓扑决定，另外三个因子由线路权重决定，分别对应最大特征值、权重的离散程度以及权重在电网上的排布方式。我们为每个因子推导了模型，其中之一是有效介质方程……（摘要在此处截断）

    arXiv:2612.00581v1 Announce Type: cross  Abstract: Graph neural networks have been proposed for power flow and outage screening, with their number of layers chosen by trial. Each layer of a linear message-passing network that repeats the grid's Laplacian adds one degree to a polynomial filter in it; the depth such a network needs is therefore the order of a filter that approximates the inverse of the Laplacian. Classical approximation theory shows that this order grows as the square root of a condition number taken once the few eigenvectors with eigenvalues near zero are treated apart, but what sets this number on a real grid is unexplained, and filter-based outage factors lack error bounds. We write the condition number exactly as the product of a part set by the grid's topology and three factors set by its line weights, one for the largest eigenvalue, one for their spread and one for how they are arranged across the grid. We derive a model for each, one of them an effective-medium eq
    
[^228]: 大语言模型的零数据在策略自进化

    Zero-Data On-Policy Self-Evolution of Large Language Models

    [https://arxiv.org/abs/2612.00577](https://arxiv.org/abs/2612.00577)

    该论文提出了零数据的在策略自进化方法OPSE，让模型同时扮演问题合成器的角色，围绕自身可能忽视的解题策略生成问题及仅教师可见的提示，并通过基于师生分歧的GRPO奖励机制实现无需外部数据的自我进化提升。

    

    在策略自蒸馏（OPSD）通过将训练问题与特权信息配对来监督模型自身的推理输出。每一对（问题与信息）的学习价值取决于当前模型的状态，这使得有效配对的筛选十分困难。我们提出了在策略自进化（OPSE），这是一种零数据方法，其中模型充当合成器，围绕自己作为解题者时可能忽视的策略来编写问题。它将每个策略表达为一个只有教师才能看到的提示。合成器的GRPO奖励仅在提示能够保持模型的大多数答案（即最频繁采样的答案）并增加其完成响应份额的情况下，才随提示所引发的师生分歧而成比例增长。每个训练轮次中，学生模型在生成的问题-提示对上进行蒸馏，这些对在学生响应的早期具有最低的分歧。更新后的学生模型将用于初始化下一轮训练。在三个模型家族和四个竞赛数学基准上，一轮训练即可带来提升

    arXiv:2612.00577v1 Announce Type: new  Abstract: On-policy self-distillation (OPSD) pairs training problems with privileged information to supervise a model's own rollouts. The learning value of each pair depends on the current model, making effective pairs difficult to curate. We introduce On-Policy Self-Evolution (OPSE), a zero-data method in which the model acts as a synthesizer, writing problems around strategies it might overlook as a solver. It expresses each strategy in a hint that only the teacher sees. The synthesizer's GRPO reward scales with hint-induced teacher-student divergence only when the hint preserves the model's majority answer (the most frequent sampled answer) and increases its share of completed responses. Each training round distills the student on generated problem-hint pairs with the lowest divergence early in student responses. The updated student initializes the next round. Across three model families and four competition math benchmarks, one round improves 
    
[^229]: 基于旋转傅里叶代理的全方位量化

    Quantization Everywhere with Rotated Fourier Surrogate

    [https://arxiv.org/abs/2612.00568](https://arxiv.org/abs/2612.00568)

    提出旋转傅里叶代理（RFS），一种扩展STE的原则性梯度估计框架，通过解析地反映量化算子结构并具备严格理论保证，以即插即用和可忽略的计算开销显著提升量化模型的质量。

    

    量化对于神经网络的高效部署至关重要，而其优化绝大多数依赖于直通估计器（STE）。然而，STE用恒等映射替代量化算子的导数，丢弃了量化算子的结构，导致前向传播与反向传播之间的不一致，这可能从根本上限制量化模型所能达到的质量。为解决这一局限，我们提出了旋转傅里叶代理（RFS），一个统一的框架，它用一个有原则的梯度估计器扩展了STE。RFS在解析层面反映了量化的结构，同时保持稳定且计算高效。我们进一步为RFS提供了严格的理论保证，证明其梯度条件良好并具有优良的优化性质。此外，RFS即插即用，借助我们优化的内核，其带来的计算开销可以忽略不计。我们对RFS在多种……

    arXiv:2612.00568v1 Announce Type: cross  Abstract: Quantization is essential for efficient neural network deployment, whereas its optimization overwhelmingly relies on the Straight-Through Estimator (STE). However, STE discards the structure of the quantization operator by replacing its derivative with an identity mapping, resulting in a mismatch between the forward and backward passes that can fundamentally limit the achievable quality of quantized models. To address this limitation, we introduce Rotated Fourier Surrogate (RFS), a unified framework that extends STE with a principled gradient estimator. RFS analytically reflects the structure of quantization while remaining stable and computationally efficient. We further provide rigorous theoretical guarantees for RFS, demonstrating well-conditioned gradients and favorable optimization properties. Moreover, RFS is plug-and-play and incurs negligible computational overhead with our optimized kernel. We extensively evaluate RFS across d
    
[^230]: 面向工具使用智能体的策略约束因果修复

    Policy-Constrained Causal Repair for Tool-Using Agents

    [https://arxiv.org/abs/2612.00565](https://arxiv.org/abs/2612.00565)

    该论文提出策略约束因果修复防护机制，通过评估多步骤恢复计划而非孤立调用，消除了即使逐条遵守策略规则仍可能造成危害的工具调用，实现0%错误认证率并将安全完成率从72.8%提升至80.7%。

    

    一次工具调用可能遵循每一条策略规则，却仍然造成危害。例如，在支付超时后，一次经过授权的重试可能导致客户被重复扣款。我们提出了策略约束因果修复，这是一种评估多步骤恢复计划而非孤立调用的防护机制。它会丢弃任何可能在任意分支上违反策略的计划，使用随机化日志同时约束所有候选风险，从而使安全保证在选择过程中依然有效，并在后续轮次中强制执行最接近的已认证计划。在精确环境中，我们的认证实现了0%的错误认证率，而计划强制执行可防止单次调用批准带来的3.7倍至7倍的风险违规。在600个跨五个智能体、涉及模糊超时的成对电信保留测试场景中，我们的认证计划消除了最接近的合规修复方案中全部56次重复写入危害，并将安全完成率从72.8%提升至80.7%。

    arXiv:2612.00565v1 Announce Type: new  Abstract: A tool call can follow every policy rule and still cause harm. After a payment times out, an authorized retry can charge the customer twice. We introduce Policy-Constrained Causal Repair, a guardrail that evaluates multi-step recovery plans rather than isolated calls. It discards any plan that can violate policy on any branch, uses randomized logs to bound all candidate risks simultaneously so guarantees survive selection, and enforces the closest certified plan across subsequent turns. Across exact environments, our certificates achieve a 0% false-certification rate, while plan enforcement prevents the $3.7\times$-$7\times$ risk violations of single-call approvals. On 600 paired held-out telecom episodes with ambiguous timeouts across five agents, our certified plans eliminate all 56 duplicate-write harms of the nearest compliant repair and raise safe completion from 72.8% to 80.7%.
    
[^231]: 乘积测度下学习Lipschitz算子的精确极小极大速率

    Sharp Minimax Rates for Learning Lipschitz Operators under Product Measures

    [https://arxiv.org/abs/2612.00555](https://arxiv.org/abs/2612.00555)

    本文在方差按 $j^{-\tau}$ 衰减的乘积测度输入下，证明了从 $m$ 个独立同分布样本学习希尔伯特空间间Lipschitz算子的精确极小极大误差速率为 $(\log m)^{-(\tau+1)/2}\sqrt{q\wedge\log m}$（对无穷输出维度一致成立），揭示了标量响应与任意维响应在同一总噪声下指数不同，确定性最优采样可达 $(\log m)^{-(\tau-1)/2}$，并构造了达到该速率的加权Hermite级数估计量。

    

    我们研究需要多少个点采样（point evaluations）才能将希尔伯特空间之间的Lipschitz映射确定到给定的预测精度。这些映射是有界的，输入分布已知，其坐标相互独立且服从高斯或均匀分布，方差按 $j^{-\tau}$ 阶衰减，其中 $\tau>1$。在 $m$ 个独立同分布的训练输入、完整响应观测、固定的总噪声界以及输出维度 $q$ 的条件下，我们证明了极小极大均方根预测误差的阶为 $(\log m)^{-(\tau+1)/2}\sqrt{q\wedge\log m}$，且该结论在输出维度趋于无穷时仍一致成立。因此，在相同的总噪声方差下，标量响应与无限制维度的函数型响应（场）会给出不同的指数。对于每个输出维度，最优放置的确定性采样点的误差阶为 $(\log m)^{-(\tau-1)/2}$。一种加权Hermite级数估计可以达到独立同分布采样下的速率。导数的算子范数与秩的界控制了该级数的截断误差。关于未观测张量特征映射的不确定性……（原文摘要在此处截断）

    arXiv:2612.00555v1 Announce Type: cross  Abstract: We study how many point evaluations determine a Lipschitz map between Hilbert spaces to a given prediction accuracy. The maps are bounded, and the input laws are known, with independent Gaussian or uniform coordinates and variances of order $j^{-\tau}$, $\tau>1$. With $m$ iid training inputs, full responses, a fixed total noise bound and output dimension $q$, we prove that the minimax root mean squared prediction error has order $(\log m)^{-(\tau+1)/2}\sqrt{q\wedge\log m}$, uniformly up to infinite output dimension. Scalar responses and fields of unrestricted dimension thus give different exponents at the same total noise variance. Optimally placed deterministic evaluations have error of order $(\log m)^{-(\tau-1)/2}$ for every output dimension. A weighted Hermite series attains the iid rate. Bounds on the operator norm and rank of the derivative control its truncation error. Uncertainty about the images of unobserved tensor features g
    
[^232]: Aria-Structure：音乐中的结构推理方法

    Aria-Structure: Methods for Structural Reasoning in Music

    [https://arxiv.org/abs/2612.00553](https://arxiv.org/abs/2612.00553)

    Aria-Structure通过比较三种构建机制，让最先进的自回归音乐模型能够处理用户的打断式多轮交互，从而实现音乐结构的共同创作与基于人类音乐想法的结构填充。

    

    我们推出了Aria-Structure，这是一个多轮音乐系统，允许用户以类似聊天的格式与音乐模型进行交互：用户提供一个提示（通过钢琴弹奏），模型生成补全内容，随后用户可以用次要的、后续的主题进行打断，系统将这些内容灵活地交织成更大的音乐结构。因此，Aria-Structure既能实现（1）音乐结构的共同创作，也能实现（2）从人类音乐想法中进行结构填充。Aria-Structure建立在Aria之上，Aria是一个最先进的自回归音乐模型；然而，Aria并未经过处理复杂多轮交互或打断的训练。受语言建模中最近的后训练和推理时技术的启发，我们比较了构建该系统的三种不同机制：（1）上下文手术基线，即系统确定性地完成打断一段时间后再切换回继续……

    arXiv:2612.00553v1 Announce Type: cross  Abstract: We introduce Aria-Structure, a multi-turn musical system that allows users to interact with music models in a chat-like format: users supply a prompt (on a piano), the model generates completions, and then, the users can interrupt with secondary, follow-up themes. The system flexibly interweaves these into larger musical structures. As such, Aria-Structure enables both (1) co-creation of music structures as well as (2) structure-infilling from human musical ideas. Aria-Structure is built off of Aria, a state-of-the-art, autoregressive music model; Aria, however, was not trained to handle complex multi-turn interactions or interruptions. Motivated by recent post-training and inference-time techniques in language modeling, we compare three different mechanisms for building this system: (1) a context-surgery baseline, whereby the system deterministically completes the interruption for a set amount of time before switching back to continui
    
[^233]: 线性化世界：面向世界模型的线性二次控制框架

    Linearize the World: A Linear-Quadratic Control Framework for World Models

    [https://arxiv.org/abs/2612.00552](https://arxiv.org/abs/2612.00552)

    本文提出线性二次世界模型（LQ-WM），其潜空间动力学对动作具有仿射结构，通过多步潜空间预测、RGB重建与高斯正则化进行训练，并在推理时求解基于模型的控制问题实现图像目标控制，同时以通用逼近定理提供理论保证。

    

    世界模型通过预测候选动作的效果来实现图像目标控制。本文提出了一种线性二次世界模型（LQ-WM），它从RGB观测和已执行的动作中联合学习视觉编码器和潜空间动力学。在LQ-WM中，在每一个固定的历史条件下，潜空间动力学对当前物理动作是仿射的。在训练过程中，该方法结合了多步潜空间预测、RGB重建与预测以及潜空间表示的高斯正则化。在推理阶段，它通过求解一个基于模型的控制问题来寻找可成功执行的动作。作为LQ-WM的理论保证，本文还建立了一个通用逼近定理。

    arXiv:2612.00552v1 Announce Type: cross  Abstract: World models enable image-goal control by predicting the effects of candidate actions. This paper introduces a Linear-Quadratic World Model (LQ-WM), which jointly learns a visual encoder and latent dynamics from RGB observations and executed actions. In LQ-WM, the latent dynamics is affine in the current physical action at each fixed history. In the training process, it combines multistep latent prediction, RGB reconstruction and prediction, and Gaussian regularization of the latent representations. At inference, it solves a model-based control problem to find successful executed actions. As the theoretical guarantee for LQ-WM, a universal approximation theorem is established.
    
[^234]: 从对数概率中恢复LoRA适配器权重

    Recovering LoRA Adapter Weights from Log-Probabilities

    [https://arxiv.org/abs/2612.00549](https://arxiv.org/abs/2612.00549)

    该论文提出一种攻击方法，仅通过精心设计的短提示词和标准推理接口返回的对数概率，即可在参数层面以10^-8的相对误差精确恢复部署模型中LoRA适配器的权重，表明低秩适配器无法作为保护微调成果的隐私屏障。

    

    使用低秩适配器对公开基座模型进行微调是构建已部署语言模型的标准方式，此时适配器成为整个部署中唯一的专有部分。我们证明，仅借助普通词元构成的提示词和公开的基座模型，就能从标准推理接口返回的下一词元对数概率中在参数层面恢复该适配器，而不仅仅是模仿。该攻击依赖于足够短的提示词，使每个注意力头只剩一个自由权重，从而将每次模型响应转化为关于适配器的线性方程组。在GPT-2 small上使用文本训练的秩一适配器进行实验，五千个提示词即可以10^-8的相对误差恢复每一层的查询和值增量，且克隆模型与原模型在双精度舍入下无法区分。同样的方法也能恢复秩四和秩八的适配器，并可推广至Llama-3.2-1B。所需提示词数量的下界由模型维度决定。

    arXiv:2612.00549v1 Announce Type: cross  Abstract: Fine-tuning a public base model with a low-rank adapter is the standard way to build a deployed language model, and the adapter is then the only proprietary part of the deployment. We show that it can be recovered at the parameter level, not merely imitated, from the next-token log-probabilities a standard inference interface returns, using nothing but prompts of ordinary tokens and the public base. The attack rests on prompts so short that each attention head has a single free weight, which turns every response into linear equations in the adapter. On GPT-2 small with rank-one adapters trained on text, five thousand prompts recover every layer's query and value increments to a relative error of 10^-8, and the clones are indistinguishable from their victims to double-precision rounding. The same procedure recovers rank-four and rank-eight adapters and carries over to Llama-3.2-1B. The number of prompts needed is bounded below by the mo
    
[^235]: CityPedia：面向城市视觉分析的基于掩码的概念获取方法

    CityPedia: Mask-Grounded Concept Acquisition for Urban Visual Analysis

    [https://arxiv.org/abs/2612.00548](https://arxiv.org/abs/2612.00548)

    CityPedia 通过稀疏自编码器将冻结视觉-语言模型的特征分解为免标注的视觉原子，把城市视频帧一次性编码成可复用的稀疏视觉百科全书，仅需少量掩码示例即可实现对新概念的检索与定位，避免了反复处理整个视频存档。

    

    城市摄像头（如交通监控或车载行车记录仪）会产生海量视频画面，因此需要一种可复用的表示，以支持对全新概念的检索与定位，而无需反复处理整个视频存档。现有方法要么每遇到一个新问题就重新遍历存档，要么仅使用图像级嵌入进行检索。CityPedia 将每一帧图像一次性编码为一个稀疏的、具有空间分辨率的视觉百科全书，后续查询无需重新运行图像编码器。该方法利用稀疏自编码器将冻结视觉-语言模型（VLM）的图像块特征分解为无需标签即可学到的、重复出现的视觉原子；再通过视觉示例将这些原子与分析师希望命名和研究的概念联系起来。给定少量带掩码的示例样本，稀疏头即可为每个概念学习到原子的加权组合，同时借助原子共现图提升少量示例的利用效率。在三个公开城市数据集上，CityPedia 支持……（摘要原文在此处截断）

    arXiv:2612.00548v1 Announce Type: cross  Abstract: Urban cameras (traffic surveillance or in-vehicle dashcams) generate vast amounts of footage, creating a need for reusable representations that support retrieval and localization of new concepts without repeatedly processing the archive. Current methods either run over the archive again for each new question, or use image-level embeddings for retrieval only. CityPedia encodes each frame once into a sparse, spatially resolved visual encyclopedia that supports later queries without rerunning the image encoder. A sparse autoencoder decomposes patch tokens from a frozen vision-language model (VLM) into recurring visual atoms learned without labels. Visual examples connect these atoms to the concepts analysts wish to name and study. Given a few masked exemplars, a sparse head learns a weighted combination of atoms for each concept, while an atom co-occurrence graph improves exemplar efficiency. On three public urban datasets, CityPedia supp
    
[^236]: 重新审视分布外分子性质预测：具有竞争力的简单模型与评估设计的重要性

    Revisiting Out-of-Distribution Molecular Property Prediction: Competitive Simple Models and the Importance of Evaluation Design

    [https://arxiv.org/abs/2612.00543](https://arxiv.org/abs/2612.00543)

    基于简单2D分子描述符的弹性网络模型在分布外分子性质预测上能与复杂的Chemprop相媲美，表明模型复杂度并非外推能力的关键，而评估设计与指标的选择对结论影响重大。

    

    本研究最初是对BOOM的复现——BOOM是一个近期提出的分布外分子性质预测基准——随后发展为对模型选择、评估设计和指标如何影响分子OOD性能结论的更广泛研究。我们使用涵盖线性模型、树模型、消息传递、预训练语言模型和3D等变方法的六种模型复现并扩展了BOOM。一个基于2D分子描述符的简单弹性网络（Elastic Net）模型在原始的基于性质的OOD任务上表现出与Chemprop相当的竞争力，表明增加模型复杂度并不一定能带来更好的外推能力。这一结论在多次重复运行以及对Chemprop进行基于验证集的超参数调优后，在定性上仍然保持稳健。相比之下，随机森林和XGBoost在这些任务上表现不佳，说明模型超越训练目标分布进行外推的能力（摘要原文在此处截断）

    arXiv:2612.00543v1 Announce Type: cross  Abstract: This study began as a reproduction of BOOM, a recent benchmark for out-of-distribution (OOD) molecular property prediction (Antoniuk et al., 2025), and developed into a broader investigation of how model choice, evaluation design, and metrics affect conclusions about molecular OOD performance. We reproduce and extend BOOM using six models spanning linear, tree-based, message-passing, pretrained language, and 3D-equivariant approaches. A simple Elastic Net model based on 2D molecular descriptors performs competitively with Chemprop on the original property-based OOD tasks, showing that increased model complexity does not necessarily translate into better extrapolation. This conclusion remains qualitatively robust across repeated runs and after validation-based hyperparameter tuning of Chemprop. In contrast, Random Forest and XGBoost perform poorly on these tasks, illustrating that the ability to extrapolate beyond the training target ra
    
[^237]: 从少量标签预测LLM基准性能：面向冷启动评估的LLM评分题目难度与层次收缩方法

    Predicting LLM Benchmark Performance from Few Labels: LLM-Rated Item Difficulty and Hierarchical Shrinkage for Cold-Start Evaluation

    [https://arxiv.org/abs/2612.00540](https://arxiv.org/abs/2612.00540)

    该论文提出一种冷启动评估方法，通过让LLM评分题目难度并结合三层级的层次收缩logistic修正，在几乎无标签的情况下即可准确预测大模型在未见基准上的答题正确概率。

    

    我们描述了NeurIPS 2026预测性AI评估竞赛的一个参赛方案，该竞赛要求在给定AI系统属性、题目属性，以及测试时从训练中从未见过的基准上揭示的最多31个结果的条件下，预测该系统正确回答基准题目的概率。我们的预测器在对数几率空间中添加了三项：一是基于题目所属学科名称嵌入的小型网络得到的学科先验；二是通过询问语言模型“有多少比例的前沿模型能够解答该题”而获得的题目难度评分；三是在基准、学科和题目三个层级上基于已揭示结果拟合的单参数logistic修正。在包含13个保留基准和819个学科-基准对的本地评估协议上，该方法的Brier ALC为0.194，优于层次均值基线的0.229。题目难度评分是在任何结果被揭示之前起作用的主要项，将预算为0（无已揭示结果）时的Brier分数从0.245降至0.221，且其数值与（原文在此处截断）

    arXiv:2612.00540v1 Announce Type: new  Abstract: We describe an entry to the NeurIPS 2026 Predictive AI Evaluation Competition, which asks for the probability that an AI system answers a benchmark item correctly, given the system's and the item's attributes and up to 31 outcomes revealed at test time from a benchmark never seen in training. Our predictor adds three terms in logit space: a subject prior from a small network on the subject's name embedding, an item-difficulty rating obtained by asking a language model what share of frontier models would solve the item, and three one-parameter logistic corrections fit on the revealed outcomes at benchmark, subject, and item level. On a local protocol of 13 held-out benchmarks and 819 subject-benchmark pairs the method scores a Brier ALC of 0.194 against 0.229 for a hierarchical-mean baseline. The rating is the main term that acts before any outcome is revealed, moving the budget-0 Brier score from 0.245 to 0.221, and its value is strongly
    
[^238]: 基于合同使能通信的安全多智能体强化学习

    Contract-enabled Communication for Safe Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.00538](https://arxiv.org/abs/2612.00538)

    提出了通信感知合同屏蔽方法，通过分散式两阶段屏蔽机制（先掩蔽广播以满足团队通信预算、再基于假设-保证合同掩蔽物理动作），在严格通信预算下实现了安全的多智能体强化学习，并刻画了有限屏蔽器保持最优安全回报的条件。

    

    我们研究了在合作的分散式部分可观测马尔可夫决策过程（Dec-POMDP）中的安全学习问题，其中各智能体共享一个无限时域的安全目标，并受到严格的团队通信预算限制。我们提出了“通信感知合同屏蔽”方法：一个分散式两阶段屏蔽器首先对独立选择的广播消息进行掩蔽，使得每种联合组合都满足预算约束并保留安全的行为延续，然后利用在每个回合中选定的“假设-保证”合同对物理动作进行掩蔽。每个智能体的掩蔽操作仅读取其局部历史的有限摘要，我们刻画了有限屏蔽器在何种条件下能够保持最优安全回报。为了量化通信开销，我们计算了屏蔽器及选择支持依赖其有限记忆的策略在最坏情况下的令牌使用量，以及使用该记忆的安全确定性策略中最小的令牌使用量。我们的实验涵盖了7个通信敏感环境上的18种算法变体。

    arXiv:2612.00538v1 Announce Type: cross  Abstract: We study safe learning in cooperative decentralised partially observable Markov decision processes (Dec-POMDPs) with a shared infinite-horizon safety objective and a strict team communication budget. We introduce \emph{communication-aware contract shielding}, in which a decentralised two-phase shield first masks independently selected broadcasts, so every joint combination satisfies the budget constraint and preserves a safe continuation, then masks physical actions using an episode-selected assume-guarantee contract. Each agent's masks read only a finite summary of its local history, and we characterise when a finite shield preserves optimal safe return. To quantify communication, we compute worst-case token usage for a shield and policies whose choice supports depend on its finite memory, and the least such usage among safe deterministic policies using that memory. Our experiments cover 18 algorithmic variants on 7 communication-sens
    
[^239]: 用于抑制遗忘签名的非成员律匹配方法

    Nonmember-Law Matching for Suppressing Unlearning Signatures

    [https://arxiv.org/abs/2612.00536](https://arxiv.org/abs/2612.00536)

    提出非成员律匹配（NML）方法，将遗忘样本的负对数似然分布匹配到原始模型在非成员数据上的分布，从而消除机器遗忘留下的可被成员推断攻击识别的签名，且无需重新训练模型。

    

    机器遗忘技术可以抑制语言模型对遗忘数据的认知，但同时使其容易受到成员推断攻击：遗忘样本仍然可以与模型从未训练过的数据区分开来，从而暴露哪些记录曾被用于训练或被作为删除目标。现有的LLM遗忘目标只是降低遗忘样本的似然或重定向内部表示，而不参考非成员数据的行为，因此遗忘可能不彻底或过度，两者都会留下可识别的签名痕迹。我们提出了非成员律匹配（NML），该方法使用原始模型在非成员数据上的似然作为遗忘样本的目标。NML将遗忘样本的负对数似然分布匹配到该非成员参考分布，并通过蒸馏来保留保留数据的行为，且无需重新训练的模型。在TOFU和MUSE-News两个遗忘基准上，NML在多种似然评估方式下均显著降低了遗忘签名。

    arXiv:2612.00536v1 Announce Type: new  Abstract: Machine unlearning can suppress a language model's knowledge of forget data while leaving it vulnerable to membership inference: forget examples remain distinguishable from data the model was never trained on, revealing which records were used in training or targeted for removal. Existing LLM unlearning objectives lower forget likelihoods or redirect internal representations without reference to nonmember behavior, so unlearning can stop short or overshoot, and both leave identifiable signatures. We propose Nonmember-Law Matching (NML), which uses the original model's likelihoods on nonmembers as the target for forget examples. NML matches the distribution of forget-example negative log-likelihoods to this nonmember reference and preserves retained behavior through distillation, without requiring a retrained model. On two unlearning benchmarks, TOFU and MUSE-News, NML substantially reduces unlearning signatures under multiple likelihood-
    
[^240]: WADE：面向大语言模型知识擦除的Wasserstein分布对齐方法

    WADE: Wasserstein Distributional Alignment for Knowledge Erasure in LLMs

    [https://arxiv.org/abs/2612.00534](https://arxiv.org/abs/2612.00534)

    提出WADE方法，将大语言模型遗忘建模为激活空间中的Wasserstein分布对齐问题，通过对MLP下投影矩阵的闭式解、非迭代权重编辑实现知识擦除，同时不损害保留知识。

    

    大语言模型的机器遗忘旨在移除指定遗忘数据的影响，同时保留其余知识。在保留集上重新训练是黄金标准，但代价过于高昂。现有的近似方法通常优化代理遗忘损失，或将遗忘激活引导至单一目标向量，这可能只是抑制了被遗忘的答案，而未能匹配遗忘查询的行为分布。我们提出WADE，一种具有闭式解的激活编辑方法，将大语言模型的遗忘问题转化为激活空间中的分布对齐。WADE通过编辑选定的MLP下投影矩阵，在二阶Wasserstein目标和保留键正则化器的约束下，使遗忘查询激活的均值和协方差匹配由未知实体提示所诱导的目标分布。通过Bures-Procrustes归约，WADE得到一种非迭代的、岭正则化的权重更新，且可证明不会增加代理……（摘要原文在此处截断）

    arXiv:2612.00534v1 Announce Type: new  Abstract: Machine unlearning for large language models aims to remove the influence of specified forget data while preserving retained knowledge. Retraining on the retained set is the gold standard, but is prohibitively expensive. Existing approximate methods typically optimize proxy forget losses or steer forget activations toward a single target vector, which can suppress forgotten answers without matching the distribution of forget-query behavior. We propose WADE, a closed-form activation-editing method that casts LLM unlearning as distributional alignment in activation space. WADE edits selected MLP down-projection matrices so that the mean and covariance of forget-query activations match a target distribution induced by unknown-entity prompts, under a second-order Wasserstein objective with a retain-key regularizer. A Bures-Procrustes reduction yields a non-iterative, ridge-regularized weight update that provably does not increase the surroga
    
[^241]: Plan2Pose：面向长时程任务的符号规划先知式向下细化

    Plan2Pose: Prescient Downward Refinement of Symbolic Plans over Long Horizons

    [https://arxiv.org/abs/2612.00532](https://arxiv.org/abs/2612.00532)

    提出Plan2Pose方法，通过先知式地学习剩余计划的相关信息而非短视地只关注当前动作，并采用与谓词无关的设计来避免手工构建谓词特定损失，从而实现长时程符号规划的高质量向下细化。

    

    任务与运动规划（TAMP）利用符号抽象来确定高层的符号动作计划，然后将这些动作细化为连续的机器人配置。这种向下细化通常依赖于手工设计的采样器、约束求解器或针对特定谓词的学习模型，而这些方法需要手工构建的谓词特定监督信号或损失函数。学习得到的模型是短视的，只考虑当前配置的需求，其产生的细化结果可能导致后续动作无法实现。这一问题在需要多次顺序细化的长时程任务中尤为突出。我们提出了一种“在需要时具有先见之明”的细化学习方法，即学习剩余计划中的相关信息，而不是短视地只关注当前动作。与以往方法不同，我们采用了一种与谓词无关的方法，避免了手工构建谓词特定的损失函数。给定一个PDDL（摘要在此处被截断）

    arXiv:2612.00532v1 Announce Type: cross  Abstract: Task and motion planning uses symbolic abstractions to determine a high-level, symbolic action plan, and then refines the actions into continuous robot configurations. This downward refinement typically makes use of hand-designed samplers, constraint solvers, or predicate-specific learned models, which require hand-crafted predicate-specific supervision or losses. Learned models are myopic and only consider the current configuration's requirements, producing refinements that may cause subsequent actions to be unrealizable. This is particularly problematic in long-horizon tasks that require many sequential refinements. We propose a refinement learning method that is prescient where needed, i.e., it learns the relevant aspects of the remaining plan instead of myopically focusing on the current action. In contrast to previous approaches, we use a predicate-agnostic approach that avoids hand-crafted predicate-specific losses.   Given a PDD
    
[^242]: 一个Transformer何时能使用另一个Transformer的隐藏状态？

    When Can One Transformer Use Another Transformer's Hidden State?

    [https://arxiv.org/abs/2612.00530](https://arxiv.org/abs/2612.00530)

    该论文研究了独立训练的Transformer之间无需对齐训练即可直接互用隐藏状态的条件，发现共享输出坐标支架是实现跨模型状态移植的最强锚点，坐标不匹配会使迁移几乎失效，但通过已知坐标对应关系可恢复绝大部分迁移能力。

    

    各自独立优化的Transformer何时能在没有学习对齐的情况下直接使用彼此的隐藏状态？我们研究了“原始互操作性”：即在恒等映射下，冻结的接收模型能否因果地使用独立学习的供体状态。在受控检索任务中，共享外部指定坐标支架的独立优化模型表现出稳健的跨模型状态移植能力，包括在留出的两跳组合任务上。解码器子空间分析表明，解码器可见状态携带大量但不完全的可迁移信号，而支架干预确定共享输出坐标是所测试方案中最强的锚点；接收模型特有的解码器零空间结构仍然具有重要影响。当输出坐标不同时，恒等映射下的迁移几乎消失，而应用精确已知的坐标对应关系则能以映射兼容性的形式恢复几乎所有失去的优势。

    arXiv:2612.00530v1 Announce Type: new  Abstract: When can separately optimized transformers directly use one another's hidden states without learned alignment? We study raw interoperability: whether a frozen recipient can causally use an independently learned donor state under the identity map. In controlled retrieval tasks, independently optimized models sharing externally specified coordinate scaffolds exhibit robust cross-model transplantation, including on a held-out two-hop compositional task. Decoder-subspace analysis shows that decoder-visible state carries substantial but incomplete transferable signal, while scaffold interventions identify shared output coordinates as the strongest tested anchor; recipient-specific decoder-null structure remains consequential. When output coordinates differ, identity-map transfer nearly disappears, whereas applying the exact known coordinate correspondence restores nearly all of the lost advantage as mapped compatibility. In a complementary bo
    
[^243]: 经典训练，经典部署：欺骗量子生成建模？

    Train classically, deploy classically: spoofing quantum generative modeling?

    [https://arxiv.org/abs/2612.00529](https://arxiv.org/abs/2612.00529)

    研究者开发了具有多项式时间保证的经典采样算法，成功模拟了大规模经典训练的量子生成模型（784量子比特IQP电路和805模式玻色子采样器），并指出这些量子模型的训练可能并未成功，从而质疑了“经典训练、量子部署”范式中量子硬件采样的必要性。

    

    “经典训练，量子部署”的生成建模通过将大规模的高效经典训练与经典上难以实现的量子采样相结合，承诺实现两全其美的效果。近期的一些工作报告了大规模的经典训练量子生成模型，同时主张仍然需要量子硬件来从中进行采样。本文中，我们开发了经典采样器来模拟（欺骗）这些模型。我们从训练好的784量子比特IQP电路和805模式的玻色子采样器中产生了近似样本，其估计的最大平均差异很小。此外，我们的采样器基于数据矩能产生令人信服的图像，但基于训练电路的矩产生的图像质量较差，这暗示这些量子模型的训练可能并未成功。我们的实际实现由一个在MMD方面具有多项式时间保证的正式经典采样算法作为支撑。相比之下，我们表明，对于针对选定矩的广义损失，即使是低……（原文摘要在此处截断）

    arXiv:2612.00529v1 Announce Type: cross  Abstract: "Train classically, deploy quantumly" generative modeling promises the best of both worlds by combining efficient classical training at scale with classically hard quantum sampling. Recent works have reported large, classically trained quantum generative models while arguing that quantum hardware is still needed to sample from them. Here we develop classical samplers to spoof these models. We produce approximate samples from a trained 784-qubit IQP circuit, and 805 mode Boson sampler, with small estimated maximum mean discrepancy (MMD). Moreover, our sampler produces convincing images from data moments but poorer ones from trained-circuit moments, hinting that the training of the quantum models may not have succeeded. Our practical implementation is supported by a formal classical sampling algorithm with polynomial time guarantees in terms of the MMD. By contrast, we show that for generalized losses targeting selected moments, even low
    
[^244]: LFM3技术报告

    LFM3 Technical Report

    [https://arxiv.org/abs/2612.00514](https://arxiv.org/abs/2612.00514)

    LFM3是Liquid第三代原生多模态基础模型家族，专为手机、笔记本、机器人等边缘设备设计，通过硬件在环搜索协同设计的视觉编码器、因果音频编码器和语音编解码器三大组件，在大幅降低计算成本的同时实现了高性能多模态处理。

    

    我们提出LFM3，这是Liquid基础模型的第三代：一系列原生多模态模型家族，旨在运行于手机、笔记本电脑、机器人及其他边缘设备上。首个发布版本包含六个基于单一预训练主干构建的2B级别模型：涵盖本地智能体、视觉、语音、联合音视频理解以及流水线中快速决策等模型。我们采用自动化硬件在环搜索方法，将主干网络与三个全新的多模态组件协同设计。Liquid视觉编码器以2.2倍更低的计算量匹配了Qwen3.5-2B视觉编码器的精度；因果音频编码器能够在用户仍在说话时处理语音；LiquidCodec语音编解码器在单CPU线程上实现87倍实时解码速度。该主干网络将门控短卷积与滑动窗口及全局注意力相结合，因此仅有四分之一的层需要维护随上下文增长的缓存。该主干网络在22T tokens上进行预训练，……

    arXiv:2612.00514v1 Announce Type: cross  Abstract: We present LFM3, the third generation of Liquid Foundation Models: a family of natively multimodal models designed to run on phones, laptops, robots, and other edge devices. The first release contains six 2B-class models built on a single pre-trained backbone: models for local agents, vision, speech, joint audio-visual understanding, and fast decisions in pipelines. We used automated hardware-in-the-loop search to design the backbone together with three new multimodal components. The Liquid vision encoder matches the accuracy of the Qwen3.5-2B vision encoder at 2.2x lower compute, a causal audio encoder processes speech while the user is still talking, and the LiquidCodec speech codec decodes at 87x real time on a single CPU thread. The backbone combines gated short convolutions with sliding-window and global attention, so only a quarter of its layers keep a cache that grows with context. The backbone is pre-trained on 22T tokens, with
    
[^245]: StruggleTab：一个面向表格数据合成模型的挑战性基准测试

    StruggleTab: A Challenging Benchmark for Tabular Synthesis Models

    [https://arxiv.org/abs/2612.00511](https://arxiv.org/abs/2612.00511)

    StruggleTab基准测试通过引入包含文本、特征不平衡和严格不变式这三种真实世界挑战性特征的七个数据集，揭示了当前领先的表格数据合成模型在复杂真实场景下的多种失败模式，证明其表现远未达到与真实数据持平的水平。

    

    尽管近期的表格数据合成模型已取得了显著的性能，但评估这些模型的标准框架仍然过于简单。事实上，使用过度“清洁化”的评估数据集造成了一种误导性的表象，即合成表格数据几乎与真实世界数据不相上下。然而，当模型在更具挑战性的数据集上评估时，这种错误印象很快就会瓦解。我们提出了StruggleTab基准测试，它由七个数据集组成，涵盖了真实世界数据中常见的三种挑战性特征：（1）文本、（2）特征不平衡和（3）严格的不变式约束。我们对5个领先的表格合成模型（TabDLM、Tabby、TabDiff、ICL、CTGANP）在StruggleTab评估指标上的审计揭示了许多失败模式，包括高维度、序列长度等问题。令人担忧的结果包括合成数据容易被识别出来（在C2ST上平均得分为87%），以及所有5个模型均获得了负面的……（摘要在此处被截断）

    arXiv:2612.00511v1 Announce Type: new  Abstract: While recent tabular synthesis models have achieved remarkable performance, the standard framework for evaluating these models has remained too simple. In fact, the use of overly sanitized evaluation datasets has created a misleading appearance that synthetic tabular data is nearly at parity with real-world data. This misguided impression quickly falls apart when models are evaluated on more challenging datasets. We introduce the StruggleTab benchmark, comprising seven datasets containing three challenging characteristics common in real-world data: (1) text, (2) feature imbalance and (3) strict invariants. Our audit of 5 leading tabular synthesis models (TabDLM, Tabby, TabDiff, ICL, CTGANP) on StruggleTab evaluation metrics reveals many failure modes including high dimensionality, sequence lengths and more. Concerning results include easy distinguishability from non-synthetics (average 87% score on C2ST) and all 5 models receiving a nega
    
[^246]: 异构边缘云硬件上的自改进AI智能体：基础、框架与案例研究

    Self-Improving AI Agents on Heterogeneous Edge-Cloud Hardware: Fundamentals, Framework, and Case Study

    [https://arxiv.org/abs/2612.00510](https://arxiv.org/abs/2612.00510)

    本文提出精度感知框架TIERFLOW，以解决自改进AI智能体在异构边缘云硬件上部署时面临的各层级策略数值副本不一致、多行为策略学习以及低位宽层更新分发缓慢等挑战。

    

    认识到在线自改进能够为边缘人工智能（AI）智能体带来的提升，本文探讨了其与异构边缘云硬件的集成，重点关注潜在应用与挑战。在线自改进具备从部署经验中学习并适应个体用户的能力，当与边缘AI结合时，可改善多种应用场景，例如手机与电脑上的个人助理，以及车队和机器人群组。尽管应用前景广阔，但在异构硬件上进行在线自改进仍面临若干挑战，例如每一类边缘硬件与推理引擎（称为一个“层级”）执行同一策略的不同数值副本、需要从一族行为策略中学习，以及对低位宽层级的更新分发缓慢。为应对这些挑战，我们提出了一种精度感知框架，称为TIERFLOW（Twin-Informed E……摘要在此处截断）

    arXiv:2612.00510v1 Announce Type: new  Abstract: Recognizing the improvements that online self-improvement can bring to edge artificial intelligence (AI) agents, this article explores its integration with heterogeneous edge-cloud hardware, focusing on potential applications and challenges. Online self-improvement, with its capabilities of learning from deployment experience and adapting to individual users, improves various applications when combined with edge AI, such as personal assistants on phones and computers and fleets of vehicles and robots. Despite these promising applications, online self-improvement on heterogeneous hardware faces several challenges, such as each class of edge hardware and inference engine, called a tier, executing a different numerical copy of the same policy, learning from a family of behavior policies, as well as slow delivery of updates to low-bit tiers. To address these challenges, we propose a precision-aware framework, termed TIERFLOW (Twin-Informed E
    
[^247]: 用于低秩分解的BatchMax采样

    BatchMax Sampling for Low-rank Factorization

    [https://arxiv.org/abs/2612.00508](https://arxiv.org/abs/2612.00508)

    该论文提出BatchMax采样方法，通过按残差范数平方成比例抽取小批次候选列并贪婪选择最优者，在理论上证明了其期望单步增益优于自适应残差采样（ARS），并给出了控制近似误差的充分迭代预算与批大小条件。

    

    列子集选择通过使用矩阵列的一个小子集的张成空间来近似该矩阵。我们研究了BatchMax方法，该方法以与残差范数平方成比例的概率抽取候选列，并选择使平方Frobenius误差下降最大的候选列。该方法将自适应残差采样（ARS）与小候选批次的贪婪评分相结合。我们推导出了精确的选择规律，并证明了在相同状态下，BatchMax的期望单步增益优于ARS。基于平均增益因子的确定性下界，我们给出了控制期望近似误差所需的充分迭代预算。对于相互正交的紧框架，我们给出了一个明确的充分批大小，使得在相同的选取次数下、在层级边界目标秩处，获得严格小于ARS的期望平方Frobenius误差。一个两步反例阐明了为什么仅凭局部增益占优并不意味着更小的最终误差。数值实验……

    arXiv:2612.00508v1 Announce Type: new  Abstract: Column subset selection approximates a matrix using the span of a small subset of its columns. We study BatchMax, which draws candidates with probabilities proportional to squared residual norms and selects the candidate giving the largest decrease in squared Frobenius error. This combines adaptive residual sampling (ARS) with greedy scoring of a small candidate batch. We derive the exact selection law and prove that the expected one-step gain dominates ARS at a common state. Deterministic lower bounds on averaged gain factors yield a sufficient iteration budget for controlling the expected approximation error. For mutually orthogonal tight frames, we give an explicit sufficient batch size for strictly smaller expected squared Frobenius error than ARS after the same number of selections at a level-boundary target rank. A two-step counterexample clarifies why local gain dominance alone does not imply smaller final error. Numerical experim
    
[^248]: LeanExplore Bench：一个用于Lean 4声明搜索的基准测试

    LeanExplore Bench: A Benchmark for Lean 4 Declaration Search

    [https://arxiv.org/abs/2612.00494](https://arxiv.org/abs/2612.00494)

    提出了LeanExplore Bench，一个包含3,200个、涵盖四种类型的Mathlib查询的Lean 4声明搜索基准测试，并评估了多个搜索引擎的性能，其中基于该基准开发集设计的Lumen以MRR@10达92.5的表现领先。

    

    我们提出了LeanExplore Bench，这是一个针对索引Lean 4声明的搜索引擎的基准测试。它由3,200个关于Mathlib的查询组成，均匀分为四种查询类型：名称和关键词；自然语言；形式化语句和证明状态；以及源自Lean Zulip讨论帖的问题。每个查询都与一个或多个能够回答它的Mathlib声明配对。我们报告了四个托管引擎、一个BM25基线以及Lumen（LeanExplore的开发版本）的得分。在托管引擎中，Lean Finder以MRR@10达83.4领先，超过了得分为73.6的LeanSearch、得分为67.0的Octo Search和得分为48.4的LeanExplore。Lumen是我们在基准测试的开发集上设计的，它搜索查询作者所看到的描述，得分为92.5。一个查询的正确答案往往超出编写该查询时所针对的声明，将它们计入后可使托管引擎的得分提高8到12分。数据集和代码已……

    arXiv:2612.00494v1 Announce Type: cross  Abstract: We present LeanExplore Bench, a benchmark for search engines that index Lean 4 declarations. It consists of 3,200 queries about Mathlib, split evenly across four types of query: names and keywords; natural language; formal statements and proof states; and questions derived from Lean Zulip threads. Every query is paired with one or more Mathlib declarations that answer it. We report scores for four hosted engines, a BM25 baseline, and Lumen, the development version of LeanExplore. Among the hosted engines, Lean Finder leads with an MRR@10 of 83.4, ahead of LeanSearch at 73.6, Octo Search at 67.0, and LeanExplore at 48.4. Lumen, which we designed on the benchmark's development split and which searches the descriptions that the query writer saw, scores 92.5. A query often has correct answers beyond the declaration it was written for, and counting them raises the scores of the hosted engines by 8 to 12 points. The dataset and the code are 
    
[^249]: TERIM：面向可审计合作式多智能体强化学习的课程诱导组合式专家

    TERIM: Curriculum-Induced Compositional Specialists for Auditable Cooperative Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2612.00471](https://arxiv.org/abs/2612.00471)

    该论文提出TERIM多头合作式多智能体强化学习架构，通过课程学习引导出四个具名专家解码器并由层次化选择器动态组合，生成了可审计、人类可读且可由语言模型检查的策略分解。

    

    我们研究合作式多智能体强化学习（MARL）策略能否被分解为具名、可复用的组合原语，以及这种分解能否在部署时保持可解释性。我们提出TERIM，这是一种多头合作式MARL架构，其中K=4个专家策略解码器通过奖励塑形的课程学习进行引导训练，随后由层次化选择器进行动态组合，并在每个时间步记录当前激活的解码头。每个专家在构造上即被命名，组合轨迹是离散且人类可读的，训练得到的策略在结构上便于通用语言模型进行检查。在SMACv2 Protoss 5v5任务上，在12条件消融实验套件中，完整模型的平均胜率高于无课程和共享解码器的变体，但不同随机种子之间存在显著差异。使用相同交互预算训练的MAPPO基线达到0.463±0.057

    arXiv:2612.00471v1 Announce Type: cross  Abstract: We study whether cooperative multi-agent reinforcement learning (MARL) policies can be decomposed into named, reusable compositional primitives, and whether such a decomposition can be made interpretable at deployment. We introduce \TERIM, a multi-head cooperative MARL architecture in which $K=4$ specialist policy decoders are bootstrapped through a reward-shaped curriculum and then dynamically composed by a hierarchical selector, with the active head recorded at each timestep. Each specialist is named by construction, the composition trace is discrete and human-readable, and the trained policy is structurally amenable to inspection by a general-purpose language model. On SMACv2 Protoss 5v5, the full model had a higher mean win rate than the no-curriculum and shared-decoder variants in a 12-condition ablation suite, with substantial variation across seeds. A MAPPO baseline trained with the same interaction budget reaches $0.463\pm0.057
    
[^250]: 稀疏重要性并非稀疏分解：一种用于参数分解的路由一致性检查

    Sparse Importance Is Not a Sparse Decomposition: A Routing-Consistency Check for Parameter Decomposition

    [https://arxiv.org/abs/2612.00458](https://arxiv.org/abs/2612.00458)

    该论文指出重要性分配的稀疏性并不能证明机制已被真正隔离，并提出一种仅需权重的“重要性—路由一致性检查”，通过检验子组件的读写与跨层路由来验证参数分解的正确性，从而揭示SPD需依赖事后聚类才能发现的跨层结构。

    

    参数分解方法旨在将训练好的网络表示为若干子组件之和，每个子组件对应一种独特的机制。随机参数分解（SPD）在秩一（rank-one）子组件上学习一个因果重要性函数，并将该分配的稀疏性解读为某一机制已被成功隔离的证据。然而，这一证据从未与其所描述的参数本身进行核对。我们提出了一种重要性—路由一致性检查，通过测量每个子组件读取什么、写入什么以及向下游子组件路由什么，来将重要性分配与学习到的权重进行对照检验；该路由项仅需要权重即可计算，并能揭示SPD推迟到事后聚类阶段才处理的跨层结构。除玩具模型外，我们还在几何玩具模型上对该方法进行了评估——该模型的目标函数不由其输入的任何一维投影决定，因此秩一子组件在构造上就是不足的。

    arXiv:2612.00458v1 Announce Type: cross  Abstract: Parameter decomposition methods aim to express a trained network as a sum of subcomponents, each corresponding to a distinct mechanism. Stochastic Parameter Decomposition (SPD) learns a causal importance function over rank-one subcomponents, and the sparsity of that assignment is read as evidence that a mechanism has been isolated. This evidence is never checked against the parameters it describes. We introduce an importance--routing consistency check, which tests an importance assignment against the learned weights by measuring what each subcomponent reads, writes, and routes into downstream subcomponents; the routing term needs only the weights and exposes cross-layer structure that SPD defers to post-hoc clustering. Alongside toy models, we evaluate it on the Toy Model of Geometry, a setting whose target function is determined by no one-dimensional projection of its inputs, so rank-one subcomponents are insufficient by construction.
    
[^251]: 基于机器学习质量检查的自适应数据剖析：面向ETL管道的质量与成本优化

    Adaptive Data Profiling with ML-Based Quality Checks for ETL Pipeline Quality and Cost Optimization

    [https://arxiv.org/abs/2612.00456](https://arxiv.org/abs/2612.00456)

    该论文提出在ETL管道数据入口处为每个列自适应地配置机器学习异常检测层（通过Optuna自动搜索选择PyOD检测器），以弥补传统规则检查无法发现“技术上有效但偏离历史模式”的异常值的不足，并发现检测效果强烈依赖于列自身的分布特性。

    

    提取-转换-加载（ETL）管道主要依靠基于规则的质量检查来保障数据质量。这类检查能够捕获类型、空值和取值范围违规，但无法发现那些在技术上有效却远离历史常态的数值。我们研究了按照“左移”（shift-left）原则，一个轻量级的、按列运行的机器学习层能否在数据首次进入管道时就标记出这类偏差。我们构建了一个完整的ETL管道，并加入了一个自适应剖析器：对于每个配置的列，通过Optuna搜索选择一个经典的PyOD检测器及其超参数，拟合后的模型对传入的数据批次进行评分。我们在两个具有季节性特征的领域上进行评估——五个城市的小时级天气数据和英国电力需求——并将注入的异常作为真值标准。我们报告了三个发现：第一，检测质量在很大程度上取决于列本身的特性：具有紧凑、可预测分布的列（如地表气压、土壤湿度）能够被可靠地检测（F2值高于0.9）……（摘要原文在此处截断）

    arXiv:2612.00456v1 Announce Type: new  Abstract: Extract, Transform, Load (ETL) pipelines guard data quality mostly with rule-based checks. These catch type, null, and range violations, but not values that are technically valid yet far from the historical norm. We study whether a lightweight, per-column machine-learning layer can flag such deviations at the point where data first enters the pipeline, following the shift-left principle. We build a complete ETL pipeline and add an adaptive profiler: for each configured column an Optuna search selects a classical PyOD detector and its hyperparameters, and the fitted model scores incoming batches. We evaluate on two seasonal domains, hourly weather across five cities and British electricity demand, using injected anomalies as ground truth, and we report three findings. First, detection quality depends strongly on the column: columns with tight, predictable distributions (surface pressure, soil moisture) are detected reliably (F2 above 0.9)
    
[^252]: ChemSteer：基于化学语言模型中局部线性引导的可控分子生成

    ChemSteer: Controllable Molecular Generation via Locally Linear Steering in Chemical Language Models

    [https://arxiv.org/abs/2612.00454](https://arxiv.org/abs/2612.00454)

    该论文提出ChemSteer方法，论证了化学语言模型中的分子性质控制本质上是“局部线性”的——由于表示流形弯曲，不同结构族需要不同的引导方向，从而通过局部线性引导实现了可控的分子生成。

    

    线性表示假说认为，概念在预训练模型的激活空间中沿线性方向进行编码。该假说最初是针对自然语言中的语义概念提出的，其中概念与其否定定义了一条自然的轴。化学性质则更为复杂，因为它们由价键、环系统、骨架对称性以及可合成性约束共同决定。因此，单一的全局方向无法在整个化学空间范围内对这些性质进行控制。我们提出，化学语言模型中的性质控制更适合被描述为“局部线性”的：由于表示流形是弯曲的，线性方向仅在有限的邻域内有效，且不同的结构族需要不同的引导方向。我们直接对这一观点进行了验证，发现随着分子邻域之间化学相似性的降低（摘要原文在此处截断），局部引导方向之间的夹角呈现系统性的增大……

    arXiv:2612.00454v1 Announce Type: new  Abstract: The Linear Representation Hypothesis (LRH) holds that concepts are encoded along linear directions in the activation space of pretrained models. It was formulated for semantic concepts in natural language, where a concept and its negation define a natural axis. Chemical properties are more complex because they are determined by valence, ring systems, scaffold symmetries and synthesizability constraints. As such, a single global direction cannot control these properties across the entire expanse of chemical space. We argue that property control in chemical language models is better described as locally linear because the representation manifold is curved, so a linear direction is valid only within a limited neighborhood, and different structural families require different directions. We test this directly and find that the angle between local steering directions increases systematically as the chemical similarity between their molecular n
    
[^253]: Espalier：基于联合一阶几何的稀疏因果接口

    Espalier: Sparse Causal Interfaces from Joint First-Order Geometry

    [https://arxiv.org/abs/2612.00450](https://arxiv.org/abs/2612.00450)

    Espalier 提出了一种基于逐提示贡献向量联合一阶几何、以有限直接中介缺陷一阶极限为评分标准的方法，在 GPT-2 Small 的 IOI 和缩写预测任务上，其留出直接中介估计全面优于 EAP、EAP-IG、AtP* 和 AtP 等现有电路发现方法。

    

    电路发现（circuit discovery）的评估惯例是看一个消融后的子图能否独立复现某种行为。然而，用于寻找电路的工具——包括激活修补（activation patching）及其基于梯度的近似方法——实际度量的是另一回事：即保留的组件集合是否传递了特定的反事实变化。我们将这种传递形式化为有限直接中介缺陷。Espalier 利用逐提示贡献向量的联合几何，以该缺陷的一阶极限来为稀疏接口评分。在 GPT-2 Small 的 IOI 和缩写预测任务上，Espalier 在全部 14 个匹配的任务-预算单元中的留出直接中介点估计均低于 EAP、EAP-IG 和 AtP*，并在 14 个中的 13 个上低于 AtP（其中有一个因相同选择而产生的平局）。其主测量指标所度量的是 Espalier 选择目标背后的目标量。在聚合模型距离上的结果则更为复杂。在固定贡献矩阵与搜索过程的条件下，保留跨候选……（原文截断）

    arXiv:2612.00450v1 Announce Type: new  Abstract: Circuit discovery is conventionally evaluated by whether an ablated subgraph reproduces a behaviour on its own. Yet the machinery used to find circuits, including activation patching and its gradient-based approximations, measures something else: whether a retained set transmits a specified counterfactual change. We formalise transmission as a finite direct-mediation defect. Espalier scores sparse interfaces with the first-order limit of this defect, using the joint geometry of promptwise contribution vectors. On GPT-2 Small IOI and Acronym Prediction, Espalier has lower held-out direct-mediation point estimates than EAP, EAP-IG and AtP* in all 14 matched task-budget cells and than AtP in 13/14, with one identical-selection tie. The primary assay measures the target underlying Espalier's selection objective. Results on aggregate model distance are more mixed. Holding the contribution matrix and search fixed, retaining cross-candidate ter
    
[^254]: 模型补全锚定Q迭代：基于学习的局部模型进行值迭代以实现输入受限控制

    Model Completed Anchored Q Iteration: Value Iteration on a Learned Local Model for Input Constrained Control

    [https://arxiv.org/abs/2612.00448](https://arxiv.org/abs/2612.00448)

    该论文提出模型补全锚定Q迭代（MCAQ），通过拟合折扣LQR动作值残差并结合局部加权输入仿射模型提供的贝尔曼目标，解决了基于少量数据学习模型的网格值迭代在平衡点附近失效的问题，将输入受限非线性系统的捕获率显著提升至1.000。

    

    基于从最多20,000条转移数据中学习到的模型进行值迭代，是稳定具有有界输入的低维非线性被控对象的一条自然途径，但在状态节点和输入水平的网格上，该方法可能在平衡点附近失效。我们研究了模型补全锚定Q迭代（MCAQ），该方法拟合折扣LQR动作值的残差，并通过局部加权的输入仿射模型为每个系数提供一个贝尔曼目标，再通过伪计数κ与经验目标混合；每次拟合调用都是一个压缩映射。首先，我们证明对二次型值函数进行插值会在平衡点附近引入一阶误差，而该处的值函数本身是二阶的；仅使用模型目标时，精确评估锚点使库仑摩擦下的捕获率从0.555提升到1.000。其次，当名义LQR增益使被控对象失稳时，从学习到的线性化重建锚点使捕获率从0.011提升到1.000。第三，handin…（原文摘要在此处被截断）

    arXiv:2612.00448v1 Announce Type: new  Abstract: Value iteration on a model learned from at most 20,000 transitions is a natural route to stabilizing a low dimensional nonlinear plant with bounded inputs, but on a grid of state nodes and input levels it can fail near the equilibrium. We study model completed anchored Q iteration (MCAQ), which fits the residual of a discounted LQR action value and gives every coefficient one Bellman target from a locally weighted input affine model, mixed with empirical targets through a pseudocount $\kappa$; every fitting call is a contraction. First, we show that interpolating a quadratic value adds an error that is first order near the equilibrium, where the value is second order; with model targets alone, evaluating the anchor exactly raises capture under Coulomb friction from 0.555 to 1.000. Second, rebuilding the anchor from the learned linearization raises capture from 0.011 to 1.000 when the nominal LQR gain destabilizes the plant. Third, handin
    
[^255]: 留窗法：马尔可夫缺失质量的最优方差与估计速率

    Leave-Window-Out: Optimal Variance and Estimation Rates for Markovian Missing Mass

    [https://arxiv.org/abs/2612.00443](https://arxiv.org/abs/2612.00443)

    该论文通过删除敏感性自约束不等式与块耦合技术，建立了马尔可夫链缺失质量的与字母表无关的最优方差界 $t_{\rm mix}/n$，并提出均方误差达 $T_{\rm mix}/n$ 的留窗估计器，解决了已有猜想并去除了对数因子。

    

    我们研究可数状态空间上一致混合马尔可夫链轨迹的平稳缺失质量。我们建立了一个与字母表规模无关、阶为 $t_{\rm mix}/n$ 的方差界，并给出了与之匹配的最坏情形下界。这解决了 Pananjady、Muthukumar 和 Thangaraj（JMLR, 2024）所猜测的混合时间依赖性，并额外去除了对数因子。通过针对删除敏感性的自约束不等式与块耦合相结合，我们得到了该方差界，且该界对任意初始分布同样成立。相同的覆盖界与跨缓冲区的耦合相结合，在给定混合时间上界 $T_{\rm mix}$ 的条件下，得到了一个均方误差阶为 $T_{\rm mix}/n$ 的留窗估计器，且不含近优的 WingIt 保证中的对数因子。核心比较方法还为估计任意固定窗口之外的缺失质量提供了精度保证。我们还给出了任意-s…（原文摘要在此处截断）

    arXiv:2612.00443v1 Announce Type: cross  Abstract: We study the stationary missing mass of a trajectory from a uniformly mixing Markov chain on a countable state space. We establish an alphabet-independent variance bound of order $t_{\rm mix}/n$, with a matching worst-case lower bound. This resolves the mixing-time dependence conjectured by Pananjady, Muthukumar and Thangaraj (JMLR, 2024), and additionally removes the logarithmic factor. Self-bounding inequalities for the deletion sensitivity, combined with block coupling, give the variance bound, which also holds for arbitrary initial laws. The same coverage bounds, combined with coupling across buffers, yield a leave-window-out estimator with mean-squared error of order $T_{\rm mix}/n$, without the logarithmic factor of the near-optimal WingIt guarantee, for a supplied mixing-time bound $T_{\rm mix}$. Core comparison also gives an accuracy guarantee for estimating the missing mass outside any fixed window. We also give an arbitrary-s
    
[^256]: 表示 + 李代数 = 解释

    Representations + Lie Algebra = Explanations

    [https://arxiv.org/abs/2612.00439](https://arxiv.org/abs/2612.00439)

    该论文提出GLIDE框架，将GNN的推理建模为潜在流形上连续李群的对称性变换，通过学习李代数的基来生成数学上严谨且几何上结构有效的事实性与反事实解释。

    

    图神经网络虽然强大，但仍然是“黑盒”模型，其在高风险领域的应用需要既有数学原理依据、又在语义上忠实可信的解释方法。现有的事实性解释器通过离散组合搜索来识别有影响力的子图，而反事实方法则在缺乏几何约束的情况下扰动潜在嵌入，经常产生不可行或结构无效的分布外伪影。我们通过将GNN的推理建模为在学习的潜在流形上的对称性变换来解决这两个局限性。我们提出了GLIDE：Graph LIe Decomposition Explainer（图李群分解解释器）。我们将GNN的潜在空间建模为一个由连续李群 $G$ 作用的光滑流形，并学习相应李代数 $\mathfrak{g}$ 的一组基 $\{A_k\}$。事实性解释对应于事实流 $\{\exp(X)\cdot z : X\in\mathfrak{h}_z\}$，由该子空间生成的流给出。

    arXiv:2612.00439v1 Announce Type: new  Abstract: Graph Neural Networks (GNNs) are powerful yet remain `black box' models, and their use in high-stakes domains requires explanation methods that are both mathematically principled and semantically faithful. Existing factual explainers identify influential subgraphs via discrete combinatorial search, while counterfactual methods perturb the latent embedding without geometric constraints, frequently producing out-of-distribution (OOD) artifacts that are infeasible or structurally invalid. We address both limitations by framing GNN reasoning as symmetry transformation on a learned latent manifold. We introduce GLIDE: Graph LIe Decomposition Explainer. We model the GNN latent space as a smooth manifold acted upon by a continuous Lie group $G$, and we learn a basis $\{A_k\}$ for the associated Lie algebra $\mathfrak{g}$. Factual explanations correspond to the factual flows $\{\exp(X)\cdot z : X\in\mathfrak{h}_z\}$, generated by the subspace $\
    
[^257]: 机器学习何时能改进图着色的启发式定价？从静态到动态顶点评分

    When Does Learning Improve Heuristic Pricing for Graph Coloring? From Static to Dynamic Vertex Scoring

    [https://arxiv.org/abs/2612.00430](https://arxiv.org/abs/2612.00430)

    本文在统一的列生成与分支定价框架中证明，直接以受限主问题对偶值作为顶点分数的无训练启发式方法在静态评分下即已优于基于机器学习的MLPH，进而从静态评分拓展到动态评分，揭示了机器学习在启发式定价中何时真正带来价值。

    

    在本文中，我们研究图着色问题的分支定价算法，并重点关注列生成中的启发式定价。一个最先进的定价启发式方法MLPH使用机器学习模型为顶点分配分数，以指导独立集的随机化构建。我们的核心问题是：在这种角色中使用机器学习何时能提升整体算法的性能，何时实际上并未带来价值。我们首先考虑静态评分情形，即在每个独立集的构建过程中顶点分数保持固定。在统一的列生成与分支定价框架内，我们证明了一种无需训练的启发式方法通过直接将受限主问题的对偶值用作顶点分数，其性能优于MLPH。我们的分析有助于解释这一结果：对偶值本身已经能够很好地区分高质量定价解内部与外部的顶点，因此学习得到的静态评分器必须在一个几乎可以零成本获得的强排序基础上取得改进。

    arXiv:2612.00430v1 Announce Type: new  Abstract: In this paper, we consider branch-and-price (B&P) for graph coloring and focus on heuristic pricing in column generation (CG). A state-of-the-art pricing heuristic, MLPH, uses a machine learning (ML) model to assign vertex scores that guide the randomized construction of independent sets. Our main question is when using ML in this role improves the overall algorithm's performance and when it actually adds no value. We first consider static scoring, in which vertex scores remain fixed during the construction of each independent set. Within a unified CG and B&P framework, we show that a training-free heuristic outperforms MLPH by using the dual values of the restricted master problem directly as vertex scores. Our analysis helps to explain this result: the dual values already distinguish well between vertices inside and outside high-quality pricing solutions, so a learned static scorer must improve on a strong ranking available at negligib
    
[^258]: 从无序到晶体：面向二元胶体结构逆向设计的目标条件强化学习

    From Disorder to Crystal: Goal-Conditioned Reinforcement Learning for Inverse Design of Binary Colloidal Structures

    [https://arxiv.org/abs/2612.00425](https://arxiv.org/abs/2612.00425)

    该论文提出一种结合事后经验回放的目标条件强化学习框架，使智能体在稀疏二元奖励下设计改进型Lennard-Jones对势，从而实现多种二元胶体晶体的逆向自组装设计。

    

    胶体自组装为制备性能源于结构的材料提供了一条可扩展的途径。然而，设计能够可靠地组装出目标晶体的对相互作用势仍然具有挑战性：从相互作用参数到组装结构的映射高度非线性，且最终结果既取决于热力学稳定性，也取决于动力学可达性。在此，我们提出了一种目标条件强化学习（GCRL）框架，其中智能体受DNA功能化粒子相互作用的启发，设计改进的Lennard-Jones对势。智能体仅根据目标结构是否成功组装获得稀疏的二元奖励。它利用事后经验回放（hindsight experience replay），将产生非目标晶体的运行重新标记为其所实际生成晶体的成功案例，从而也能从这些运行中学习。我们在跨越二维和三维的七种二元胶体晶体上验证了该框架：方形单条纹、双……（摘要原文在此处截断）

    arXiv:2612.00425v1 Announce Type: cross  Abstract: Colloidal self-assembly offers a scalable route to materials whose properties emerge from their structure. Yet, designing pair potentials that reliably assemble a target crystal remains challenging. The mapping from interaction parameters to assembled structure is highly nonlinear, and the outcome depends on both thermodynamic stability and kinetic accessibility. Here, we introduce a goal-conditioned reinforcement learning (GCRL) framework in which an agent designs modified Lennard-Jones pair potentials, inspired by DNA-functionalized particle interactions. The agent receives a sparse, binary reward based only on whether the target structure assembles. It uses hindsight experience replay to also learn from runs that yield a non-target crystal, by relabeling them as successful examples of the crystal they did produce. We validate the framework on seven binary colloidal crystals spanning two and three dimensions: square single stripe, bi
    
[^259]: PathoInvariant-PD：面向血液转录组早期帕金森病检测的机制引导领域不变学习

    PathoInvariant-PD: Mechanism-Guided, Domain-Invariant Learning for Early Parkinson's Disease Detection from Blood Transcriptomes

    [https://arxiv.org/abs/2612.00417](https://arxiv.org/abs/2612.00417)

    该论文提出PathoInvariant-PD，一种以Reactome通路约束网络结构、利用梯度反转等方法消除批次与地点效应的领域不变神经网络，用于基于血液转录组的早期帕金森病检测，并揭示已发表的高AUC结果部分源于批次效应而非真实诊断信号。

    

    帕金森病（PD）的血液基因表达特征很少能在不同实验室之间重现：效应量小、批次与诊断不平衡、全血是细胞混合物、基因列表不稳定。我们提出PathoInvariant-PD，这是一种生物学约束的领域不变神经网络，其隐藏层被限制为Reactome通路（64,572个权重，而非1.2×10^7个权重），并结合梯度反转域判别器去除批次与地点信息、跨队列一致性损失、图平滑的通路读出，以及蒙特卡洛dropout集成来量化不确定性。我们重新处理了GSE99039的558个原始CEL文件（205例特发性帕金森病、233例对照、37个批次），并整合了两个较老芯片平台的队列（GSE72267、GSE6613）。在作者的数据划分上，PathoInvariant-PD达到AUC 0.78，重现了已发表的结果，但这一表现部分是由批次驱动的：批次内中心化处理使所有基线模型降至随机水平。（原文摘要在此处被截断）

    arXiv:2612.00417v1 Announce Type: cross  Abstract: Blood gene-expression signatures of Parkinson's disease (PD) rarely reproduce across laboratories: effects are small, batches are diagnosis-unbalanced, whole blood is a cell mixture, and gene lists are unstable. We propose PathoInvariant-PD, a biologically constrained, domain-invariant neural network whose hidden layer is restricted to Reactome pathways (64,572 weights instead of $1.2\times10^7$), with a gradient-reversal domain discriminator removing batch and site information, a cross-cohort consistency loss, a graph-smoothed pathway read-out, and Monte-Carlo-dropout ensembles for uncertainty. We re-process the 558 raw CEL files of GSE99039 (205 idiopathic PD, 233 controls, 37 batches) and harmonise two older-array cohorts (GSE72267, GSE6613). On the authors' partition PathoInvariant-PD reaches AUC 0.78, reproducing published results, but this regime is partly batch-driven: within-batch centring sends every baseline to chance. Holdin
    
[^260]: 提示注入下科学论断验证中的来源排除与数据标记

    Source Exclusion and Datamarking in Scientific Claim Verification under Prompt Injection

    [https://arxiv.org/abs/2612.00409](https://arxiv.org/abs/2612.00409)

    论文发现提示注入式的来源排除指令会诱使事实核查模型遗漏证据来源并给出错误判定，而对来源文本进行数据标记并结合系统级指导能大幅缓解此类失败（从11个错误判定降至几乎消除）。

    

    当相关摘要仍处于视野中时，事实核查器是否可能丢失支持结论所需的证据？我们在20个SciFact论断上研究这一问题：保持两个摘要固定不变，并改变第三个来源——一条程序性说明。Qwen3-8B最初对15个论断返回了正确判定和完整的标注理由。直接的排除指令导致目标来源被遗漏，并在15个论断中的11个上产生了错误判定。在指令中加入安全警告后，此类失败降为6个。对全部来源文本进行标记并添加系统级指导，分别将失败数降至5个和1个。在组合说明下，原有的六个失败全部消失，但另一个论断出现了失败。即便一个正确答案失去了其完整理由、另一个获得了完整理由，干净条件下的判定仍保持不变。在160次验证调用中，全部6个被截断的响应都在闭合推理块之前耗尽了输出预算。词法排序器BM25（Best Matching 25）找到完整理由……（原文摘要在此处被截断）

    arXiv:2612.00409v1 Announce Type: new  Abstract: Can a fact verifier lose the evidence for a conclusion even when the relevant abstract stays in view? We study this question on 20 SciFact claims, keeping two abstracts fixed and varying a third source, a procedural note. Qwen3-8B initially returns the correct verdict and a complete annotated rationale for 15 claims. A direct exclusion note leads to target-source omission and a wrong verdict on 11 of those 15. Adding a safety warning to the command yields 6 such failures. Marking all source text and adding system guidance lowers the counts to 5 and 1, respectively. Under the combined note, all six original failures disappear, but a different claim fails. Clean verdicts stay the same even as one correct answer loses its full rationale and another gains one. All six truncated responses across 160 validation calls exhaust the output budget before closing the reasoning block. A lexical ranker, Best Matching 25 (BM25), finds a complete ration
    
[^261]: AIDetx2：轻量级且可解释的AI生成文本检测

    AIDetx2: Lightweight and Explainable Detection of AI-Generated Text

    [https://arxiv.org/abs/2612.00404](https://arxiv.org/abs/2612.00404)

    本文提出了AIDetx2框架，可实现对AI生成文本的二元检测、来源大模型归因以及基于滑动窗口的混合文本定位，并系统比较了轻量级机器学习分类器与微调BERT模型的检测性能。

    

    大型语言模型的发展使得区分人类撰写的文本与AI生成的文本变得越来越困难，这引发了对错误信息和假新闻传播以及学术和科学诚信的担忧。为解决这些问题，本工作提出了AIDetx2，一个AI文本检测框架，涵盖三项任务：人类撰写文本与AI生成文本的二元检测、将AI生成文本归因于产生它的具体大语言模型，以及通过滑动窗口对混合人类与AI片段的混合文本进行定位。我们构建了一个包含923,162个样本的多样化数据集，其中包含由五个开放权重大语言模型生成的多种主题和类型的文本，并利用该数据集将基于手工特征的轻量级机器学习分类器与微调的BERT模型（作为深度学习替代方案）进行了比较。深度学习模型在两项任务中均取得了更高的精确率-召回率曲线下面积（AUPRC），为0.948……

    arXiv:2612.00404v1 Announce Type: new  Abstract: The evolution of Large Language Models (LLMs) has made it increasingly difficult to distinguish human-written from AI-generated text, raising concerns about the spread of misinformation and fake news and about academic and scientific integrity. To address these problems, this work presents AIDetx2, an AI-text detection framework addressing three tasks: binary detection of human-written and AI-generated text, attribution of AI-generated text to the LLM that produced it, and localization of hybrid texts that mix human and AI segments through a sliding window. We built a diverse dataset of 923,162 samples, with texts from multiple themes and types generated by five open-weight LLMs, and used it to compare lightweight machine learning classifiers over handcrafted features with a fine-tuned BERT model as a deep learning alternative. The deep learning model achieved a higher Area Under the Precision-Recall Curve (AUPRC) in both tasks, 0.948 fo
    
[^262]: OpenNeuroPD：基于解耦表示与保形弃权的血液转录组帕金森病不确定性感知鉴别诊断

    OpenNeuroPD: Uncertainty-Aware Differential Diagnosis of Parkinson's Disease from Blood Transcriptomes with Disentangled Representations and Conformal Abstention

    [https://arxiv.org/abs/2612.00401](https://arxiv.org/abs/2612.00401)

    OpenNeuroPD通过解耦表示学习将共享神经退行性信号与帕金森病特异性信号分离，结合两阶段校准分类和保形预测弃权机制，实现了能够区分帕金森病与亨廷顿病、多系统萎缩、进行性核上性麻痹等类似疾病的血液转录组开放世界鉴别诊断。

    

    血液转录组特征能够将特发性帕金森病（PD）与健康对照区分开来，但目前最大规模研究提出的特征对其他神经退行性疾病（NDD），即亨廷顿病（HD）、多系统萎缩（MSA）和进行性核上性麻痹（PSP）的评分也与PD相似（p=0.58）。这些类似病症会导致误诊，因此这样的生物标志物回答的是错误的问题。我们提出OpenNeuroPD，一个分层开放世界系统：（i）学习共享的神经退行性变潜变量和PD特异性潜变量，并通过跨协方差惩罚使二者去相关；（ii）将两个校准阶段（该表达谱是否为病理性？证据是否为PD特异性？）组合成三向鉴别诊断；（iii）当证据不足时，通过分割保形预测进行弃权。在GSE99039数据集（233例对照、205例PD、47例其他NDD）上，在重复的跨批次和批次内验证下，我们复现了封闭世界分类器的特异性失败……

    arXiv:2612.00401v1 Announce Type: cross  Abstract: Blood transcriptomic signatures can separate idiopathic Parkinson's disease (PD) from healthy controls, but the largest study's signature also scored other neurodegenerative disorders (NDDs), namely Huntington's disease (HD), multiple system atrophy (MSA) and progressive supranuclear palsy (PSP), like PD ($p=0.58$). These mimics drive misdiagnosis, so such a biomarker answers the wrong question. We present OpenNeuroPD, a hierarchical open-world system that (i) learns a shared neurodegeneration latent and a PD-specific latent, decorrelated by a cross-covariance penalty; (ii) composes two calibrated stages (is the profile pathological? is the evidence PD-specific?) into a three-way differential; and (iii) abstains through split conformal prediction when evidence is insufficient. On GSE99039 (233 controls, 205 PD, 47 other NDD), under repeated cross-batch and within-batch validation, we reproduce the specificity failure of closed-world cl
    
[^263]: 通往符号恢复的漫长、曲折而黑暗之路：我们的选择方向正确吗？

    The Long, Winding and Dark Road to Symbolic Recovery: Are We Selecting in the Right Direction?

    [https://arxiv.org/abs/2612.00395](https://arxiv.org/abs/2612.00395)

    该论文指出符号回归中用于评估误差与复杂度的指标与最终评判成功的质量度量并不一致，这可能导致搜索方向被误导，因此需要重新审视方程选择的标准。

    

    符号回归（SR）是遗传编程（GP）最广泛的应用之一，能够从训练数据出发找到人类可解释的闭式方程模型。现代SR算法通常输出多个方程而非仅一个，每个候选方程都是误差（对训练数据的拟合程度）与复杂度（方程大小）之间的不同折中，其背后的理念是：更复杂的方程可能拟合更好但泛化能力较差，或对人类专家而言更难理解。在本文中，我们认为SR中用于评估误差和复杂度的指标，与后续用于评判成功的质量度量并不一致。这意味着对解的搜索可能会被误导，从而变得低效。我们通过以下论证来支持这一观点：(i) 表达式之间误差差异的评估可以在不同的抽象层次上进行，每个层次……

    arXiv:2612.00395v1 Announce Type: cross  Abstract: Symbolic Regression (SR) is one of the most widely used applications of Genetic Programming (GP), able to find human-interpretable, closed-form equation models starting from training data. Modern SR algorithms typically deliver several equations instead of just one, with each candidate being a different compromise between error (fitting the training data) and complexity (equation size), following the idea that more complex equations might show a better fit but generalise less, or be more difficult to understand for human experts. In this paper, we argue that metrics used to evaluate both error and complexity in SR are not well-aligned with the quality measures that are later used to assess success. This means that the search for solutions could be misguided, and therefore inefficient. We support our reasoning showing how (i) evaluating difference in error between expressions can be performed at different abstraction levels, each one wi
    
[^264]: 超越均匀延迟：用于非线性向量自回归预测的结构化记忆

    Beyond Uniform Delays: Structured Memory for Nonlinear Vector Autoregressive Forecasting

    [https://arxiv.org/abs/2612.00374](https://arxiv.org/abs/2612.00374)

    该论文提出结构化记忆NVAR（SM-NVAR），通过对数间隔延迟块和块局部多项式特征取代均匀延迟网格，在95个混沌系统上以更少的特征取得十五个模型中的最低整体预测误差，显著优于NGRC和零样本基础模型。

    

    在非线性向量自回归（NVAR）模型中，均匀延迟网格在分辨率与覆盖范围之间存在固有权衡。通过对延迟记忆进行重新组织可以避免这种权衡，从而获得更精确、更紧凑的模型。结构化记忆NVAR（SM-NVAR）用对数间隔的延迟块和块局部多项式特征，取代了下一代储备池计算（NGRC）中的均匀延迟网格与联合多项式库。一项快慢系统实验（约100倍的尺度分离）展示了其相对于NGRC的优势，尤其是在隐状态重构方面表现突出。在dysts库的95个混沌系统上，SM-NVAR在包括零样本基础模型在内的十五个模型中取得了最低的整体误差，并且在短程和中程预测范围内，以减少32%的特征数量显著优于NGRC模型。

    arXiv:2612.00374v1 Announce Type: new  Abstract: In nonlinear vector autoregressive (NVAR) models, uniform delay grids trade resolution against reach. Reorganizing the delay memory avoids this trade-off and gives more accurate, more compact models. Structured-memory NVAR (SM-NVAR) replaces the uniform delay grid and joint polynomial library of next-generation reservoir computing (NGRC) with log-spaced delay blocks and block-local polynomial features. A fast-slow experiment ($\sim$100$\times$ scale separation) shows its advantage over NGRC, especially for hidden-state reconstruction. On 95 chaotic systems from dysts, SM-NVAR has the lowest overall error among fifteen models, including zero-shot foundation models, and significantly outperforms NGRC models at short and intermediate horizons with 32% fewer features.
    
[^265]: EnergyCast：基于随机切割森林的预测

    EnergyCast: Forecasting with Random Cut Forests

    [https://arxiv.org/abs/2612.00334](https://arxiv.org/abs/2612.00334)

    提出 EnergyCast，利用随机切割森林对流历史进行自我标注与定位，无需动力学模型即可对快速数据流进行预测，并在预测发布时即能验证其误差。

    

    对快速数据流的预测必须在做出决策所需的提前时间内到达，必须附带可信任的理由，并且能够从自身的错误中改进。在经典流水线中，这些需求形成了一个循环：数据清洗需要模型，拟合模型需要干净的数据，而寻找周期并不比预测本身更容易。我们观察到，预测数据流可以自我标注：一段历史在其结束的那一刻即可获得，而它本应预测的值会在 h 步之后到达。EnergyCast 按此顺序使用这两者，从不颠倒。在数据流分片上维护的随机切割森林无需动力学模型即可定位保留的历史记录。掩码补全修复被标记的查询并发出锚定预测。匹配历史上的拉普拉斯权重读取它们观测到的后续值，这些权重的分区质量利用发布时即可获得的量来验证查询处的预测误差。随后，校正器将读取结果与锚定预测相结合……

    arXiv:2612.00334v1 Announce Type: new  Abstract: A forecast on a fast stream must arrive at the lead a decision needs, come with a reason to trust it, and improve from its own errors. In classical pipelines these needs form a circle: cleaning needs a model, fitting a model needs clean data, and finding a period is no easier than forecasting. We observe that a forecasting stream labels itself. A history is available the moment it ends, and the value it should have predicted arrives h steps later. EnergyCast uses the two in that order and never in reverse. A random cut forest maintained over shingles of the stream localizes retained histories without a model of the dynamics. Masked completion repairs a flagged query and issues an anchor forecast. Laplace weights on matched histories read their observed continuations, and the partition mass of those weights certifies the forecast error at the query from quantities available at issuance. A Corrector then combines the reading with the ancho
    
[^266]: HydroFM：通过过程信息引导的适配迈向水文基础模型

    HydroFM: Toward a Hydrological Foundation Model through Process-Informed Adaptation

    [https://arxiv.org/abs/2612.00328](https://arxiv.org/abs/2612.00328)

    该论文提出HydroFM水文基础模型，通过将通用时间序列预训练、水文专属架构适配与过程信息引导训练（结合56,011个流域的SWAT+模拟和590个CAMELS流域观测数据）相结合，在1,788个未见流域上实现了与专用LSTM模型相当的径流预测泛化能力。

    

    在多样化流域中进行可靠的径流预测，需要模型能够泛化到观测训练数据所代表的水文条件之外。尽管时间序列基础模型提供了广泛预训练的时间表征，但如何将其有效适配到水文预测任务并在观测流域之外实现泛化，仍是悬而未决的挑战。我们提出了HydroFM，这是迈向水文基础模型的一步，它结合了通用时间预训练、水文专属的架构适配以及过程信息引导的训练。训练过程结合了来自美国本土56,011个流域的未校准SWAT+模拟数据与来自590个CAMELS流域的径流观测数据，并逐渐向观测数据偏移。我们在时间上留出的观测数据以及1,788个未见过的流域上评估了14天概率径流预报。HydroFM的表现与任务特定的编码器-解码器LSTM相当……

    arXiv:2612.00328v1 Announce Type: new  Abstract: Reliable streamflow prediction across diverse watersheds requires models that can generalize beyond the hydrological conditions represented in observational training data. Although time-series foundation models offer broadly pretrained temporal representations, their effective adaptation to hydrological prediction and generalization beyond observed basins remain open challenges. We present HydroFM, a step toward a hydrological foundation model that combines general-purpose temporal pretraining, hydrology-specific architectural adaptation, and process-informed training. Training combines uncalibrated SWAT+ simulations from 56,011 watersheds across the CONUS alongside streamflow observations from 590 CAMELS basins, gradually shifting toward observed data. We evaluate 14-day probabilistic streamflow forecasts on temporally held-out observations and 1,788 unseen basins. HydroFM performs comparably to a task-specific encoder-decoder LSTM on t
    
[^267]: 精确Shapley值的代价：基于交互阶数的下界、确定性规则与ArraySHAP

    The Price of Exact Shapley Values: Lower Bounds by Interaction Order, Deterministic Rules, and ArraySHAP

    [https://arxiv.org/abs/2612.00325](https://arxiv.org/abs/2612.00325)

    该论文证明了精确计算Shapley值的评估次数下界——最多三个特征交互时约需n²/2次、最多四个时需n²次，并提出了达到该下界的闭式确定性规则及基于正交阵列的ArraySHAP方法。

    

    Shapley值通过为每个特征分配其份额来解释预测，但精确值需要在n个特征的所有2^n个联盟上计算模型输出。当只有小规模特征组交互时（如浅层提升树），所需的评估次数要少得多。我们确定了到底需要多少次。对于任何通过联盟值来查看模型的方法，即使是自适应方法，当最多三个特征交互时，精确Shapley值需要约n²/2次评估；最多四个特征交互时需要n²次；而精确成对交互指数的代价则高出一个数量级。基于特征较少出现或较少缺失的联盟的闭式规则，可在1+O(1/n)的因子范围内达到这些下界。添加一个正交阵列（一种固定的平衡联盟表）即得到ArraySHAP，在最多四个特征交互时它是确定性的且精确的。当更大的特征组交互时，在相同代价下，其平方误差比13种采样和回归方法中最优者小2.8倍至3000多倍。

    arXiv:2612.00325v1 Announce Type: new  Abstract: Shapley values explain a prediction by giving each feature its share, but exact values take the model's output on all $2^n$ coalitions of $n$ features. Far fewer suffice when only small groups of features interact, as in shallow boosted trees. We determine how few. For every method that sees the model through coalition values, even an adaptive one, exact Shapley values need about $n^2/2$ evaluations when at most three features interact and $n^2$ when at most four; exact pairwise interaction indices cost what values cost one order higher. Closed-form rules on the coalitions with few features present or few absent attain these bounds within a factor $1+O(1/n)$. Adding one orthogonal array, a fixed table of balanced coalitions, gives ArraySHAP, deterministic and exact when at most four features interact. When larger groups interact, its squared error at equal cost was 2.8 to over 3,000 times smaller than for the best of 13 sampling and regr
    
[^268]: 对手引导在线学习理论

    A Theory of Adversary-Directed Online Learning

    [https://arxiv.org/abs/2612.00319](https://arxiv.org/abs/2612.00319)

    该论文首次提出“对手引导在线学习”这一新模型——学习者预先知晓全部实例、而对手自适应决定其出现顺序——并证明其研究图景与传统对抗性在线学习截然不同，在可实现情形下给出了极小极大错误数速率的三分法刻画。

    

    我们引入了“对手引导在线学习”这一新问题：学习者在学习开始前就已知晓全部实例集合，而对手会在学习过程中自适应地决定这些实例的呈现顺序。令人惊讶的是，尽管这一问题在概念上与传统对抗性在线学习颇为相似，且相关模型（包括直推式、自导向和最优顺序模型）已被广泛探索，这一表述此前却从未被研究过。然而，通过运用新技术，我们证明对手引导在线学习的研究图景与传统对抗性在线学习存在显著差异。在可实现设定下，我们建立了极小极大错误数可能速率的三分法。具体而言，对于学习时域 $\operatorname{T}$，极小极大错误数的量级只可能是 $\Theta(\operatorname{T})$、$\Theta(\log \ldots$（原摘要至此截断）

    arXiv:2612.00319v1 Announce Type: cross  Abstract: We introduce the problem of \emph{adversary-directed} online learning, in which the learner is aware of the set of instances in advance, and an adversary adaptively determines their ordering during the learning process. Surprisingly, this formulation has not been previously studied, perhaps due to its conceptual resemblance to the traditional adversarial online learning problem, despite related models, including the transductive, self-directed, and best-order, having been extensively explored. However, by utilizing novel techniques, we demonstrate that the landscape of adversary-directed online learning significantly diverges from that of traditional adversarial online learning. In the realizable setting, we establish a trichotomy of possible rates of the minimax number of mistakes. Specifically, for a learning horizon $\operatorname{T}$, the minimax number of mistakes can only be of the orders $\Theta(\operatorname{T})$, $\Theta(\log 
    
[^269]: 使用AlphaEarth Foundations嵌入检测规定火烧

    Detecting Prescribed Fire with AlphaEarth Foundations Embeddings

    [https://arxiv.org/abs/2612.00313](https://arxiv.org/abs/2612.00313)

    本研究利用AlphaEarth Foundations嵌入训练多种机器学习模型（随机森林、TabPFN、TCN和Transformer），能够从广泛的景观变化信号中分离并识别出规定火烧，弥补了规定火烧记录严重不足的问题。

    

    尽管野火活动已被广泛测绘，但规定火烧（prescribed fire）虽然对土地管理至关重要，却通常缺乏全面的记录。我们使用AlphaEarth Foundations（AEF）嵌入——一种整合多个遥感信号的紧凑型学习表示——来区分规定火烧与更广泛的景观变化模式。对AEF嵌入的简单比较（例如测量时间点之间变化的幅度）可以揭示景观发生了变化，但不一定能表明发生了何种类型的变化。我们评估了在规定火烧标注样本上训练的模型是否能够从AEF嵌入所捕获的广泛景观变化空间中分离出与火烧相关的信号。研究在2017-2024年期间、覆盖七个地点的年度10米分辨率AEF嵌入上训练了随机森林、TabPFN、时间卷积网络（TCN）和Transformer模型，并与余弦相似度变化幅度基线进行了比较。

    arXiv:2612.00313v1 Announce Type: cross  Abstract: Although wildfire activity is extensively mapped, prescribed fire is generally less comprehensively documented despite its importance for land management. We use AlphaEarth Foundations (AEF) embeddings, compact learned representations that integrate multiple remote-sensing signals, to distinguish prescribed fire from broader patterns of landscape change. Simple comparisons of AEF embeddings, such as measuring the magnitude of change between time points, can reveal that a landscape has changed but not necessarily what kind of change occurred. We evaluate whether models trained on labeled examples of prescribed fire can isolate fire-related signals from the broader space of landscape change captured by AEF embeddings. Random Forest, TabPFN, Temporal Convolutional Network (TCN), and Transformer models were trained on annual 10 m AEF embeddings from 2017-2024 across seven sites and compared with a cosine-similarity change-magnitude baselin
    
[^270]: DAG-PnP：基于扩散先验的即插即用因果发现

    DAG-PnP: Plug-and-Play Causal Discovery with Diffusion Priors

    [https://arxiv.org/abs/2612.00302](https://arxiv.org/abs/2612.00302)

    提出DAG-PnP即插即用算法，将基于DAGMA的连续优化与在加权DAG上训练的扩散模型去噪先验相结合进行因果发现，并证明了其局部不动点收敛性。

    

    从观测数据中进行因果发现具有挑战性：在特定可识别情形之外，联合分布并不能唯一确定一个有向无环图（DAG）；即使唯一性成立，在有限样本量下对DAG的组合搜索也是出了名的困难。这些困难促使人们寻求超越数据拟合的结构先验。诸如NOTEARS和DAGMA等连续优化方法通过可微惩罚来强制无环性，但并未融入关于图结构的学习先验。我们提出了DAG-PnP，这是一种即插即用算法，它将线性结构方程模型（SEM）数据保真度目标上的梯度步骤与DAGMA无环性惩罚相结合，然后应用在加权DAG上训练的扩散模型进行去噪步骤。一种感知障碍的步长规则用于处理DAGMA可行边界附近的奇异几何。我们为确定性迭代建立了局部不动点收敛结果。

    arXiv:2612.00302v1 Announce Type: new  Abstract: Causal discovery from observational data is challenging: outside specific identifiable regimes the joint distribution does not uniquely determine a directed acyclic graph (DAG), and even when uniqueness holds the combinatorial search over DAGs is notoriously hard at finite sample sizes. These difficulties motivate structural priors beyond data fit. Continuous optimization methods such as NOTEARS and DAGMA enforce acyclicity via differentiable penalties but do not incorporate learned priors over graph structure. We propose DAG-PnP, a plug-and-play algorithm that combines gradient steps on a linear structural equation model (SEM) data-fidelity objective with a DAGMA acyclicity penalty. It then applies denoising steps from a diffusion model trained on weighted DAGs. A barrier-aware step-size rule handles the singular geometry near the DAGMA feasible boundary. We establish a local fixed-point convergence result for the deterministic iteratio
    
[^271]: 循环归来：超越Transformer的高效神经译码

    Recurrence Strikes Back: Efficient Neural Decoding Beyond Transformers

    [https://arxiv.org/abs/2612.00301](https://arxiv.org/abs/2612.00301)

    本文提出神经症状流（NSF），一种以Tanner图上的稀疏消息传递取代注意力的循环神经译码器，在长块LDPC码上超越了此前最先进的EfficientMPT。

    

    arXiv:2612.00301v1 公告类型：新论文 摘要：近期的研究已经使基于注意力的神经译码器在效率上大幅提升，但一个更根本的问题仍然悬而未决：注意力究竟是不是纠错问题合适的计算原语？纠错天然地可以表示为在稀疏码图上反复进行的约束求解，这暗示着应采用循环结构而非标记间交互。我们提出了神经症状流（Neural Syndrome Flow，NSF），一种循环神经译码器，它用Tanner图上的稀疏消息传递取代了注意力机制。NSF维护持久的变量节点与校验节点状态，并在译码迭代过程中反复应用一个共享的、以状态为条件的转移。轻量级的边门控、症状反馈以及自适应求解器控制进一步完善了这一循环过程。我们在包括MacKay构造在内的多种LDPC码上评估了NSF，并特别关注长达2304的长块码。NSF超越了此前的最先进方法EfficientMPT……

    arXiv:2612.00301v1 Announce Type: new  Abstract: Recent work has made attention-based neural decoders substantially more efficient, yet it leaves a more fundamental question open: is attention the right computational primitive for error correction at all? Error correction is naturally expressed as repeated constraint resolution over a sparse code graph, suggesting recurrence rather than token interaction. We introduce Neural Syndrome Flow (NSF), a recurrent neural decoder that replaces attention with sparse message passing over the Tanner graph. NSF maintains persistent variable- and check-node states and repeatedly applies a shared, state-conditioned transition across decoding iterations. Lightweight edge gating, syndrome feedback, and adaptive solver control further refine this recurrent process. We evaluate NSF across a range of LDPC codes, including MacKay constructions, with particular emphasis on long blocks up to length 2304. NSF outperforms EfficientMPT, the previous state-of-t
    
[^272]: 非平稳环境下的网络威胁分类：一种自适应上下文学习（Adapt-ICL）方法

    Cyber Threat Classification Under Non-Stationary Environments: An Adapt In-Context Learning (Adapt-ICL) Approach

    [https://arxiv.org/abs/2612.00300](https://arxiv.org/abs/2612.00300)

    提出了一种推理时自适应上下文学习框架 Adapt-ICL，通过时序全局记忆演化与记忆条件混合检索，在冻结 LLM 参数的情况下应对非平稳网络威胁环境，并在 EMBER2024 基准上超越了现有 ICL 方法。

    

    预训练大语言模型（LLMs）在网络安全分析方面已展现出显著潜力；然而，不断演变的威胁行为和漂移的数据分布可能会在部署后削弱其可靠性。大多数现有的适应方法需要持续的参数更新，而基于检索的上下文学习通常假设历史示例随时间推移仍然具有代表性。为了克服这些挑战，本文提出了 Adapt-ICL，这是一种推理时适应框架，它将时序全局记忆演化与记忆条件混合检索相结合，同时保持预训练 LLM 主干冻结不变。Adapt-ICL 在 EMBER2024 恶意软件基准上使用六个通用及网络安全专用 LLM 进行评估。实验结果表明，Adapt-ICL 在准确率上超越现有基于 ICL 的方法（覆盖全部六个 LLM），并在 Macro-F1 指标上超越其中五个，同时降低了 p……

    arXiv:2612.00300v1 Announce Type: cross  Abstract: Pretrained large language models (LLMs) have demonstrated significant potential for cybersecurity analytics; however, evolving threat behaviors and shifting data distributions can undermine their reliability following deployment. Most existing adaptation methods require continual parameter updates, whereas retrieval-based in-context learning typically assumes that historical demonstrations remain representative over time. To overcome these challenges, Adapt-ICL is introduced as an inference-time adaptation framework that integrates Temporal Global Memory Evolution with Memory-Conditioned Hybrid Retrieval, while maintaining a frozen pretrained LLM backbone. Adapt-ICL is evaluated on the EMBER2024 malware benchmark using six general-purpose and cybersecurity-specific LLMs. Experimental results indicate that Adapt-ICL surpasses existing ICL-based approaches on Accuracy across all six LLMs and on Macro-F1 for five of the six, reduces the p
    
[^273]: 面向DAG学习的无环性惩罚的双层优化

    Bilevel Optimization of Acyclicity Penalties for DAG Learning

    [https://arxiv.org/abs/2612.00293](https://arxiv.org/abs/2612.00293)

    该论文提出一个双层优化框架，将精确迹多项式无环性惩罚的系数作为数据集特定的超参数加以学习，外层通过留出集拟合、复杂度惩罚和重采样稳定性来调节这些系数，从而改进DAG结构学习的效果。

    

    连续有向无环图（DAG）结构学习用光滑的非凸惩罚替代了组合式的无环性约束。惩罚的函数族及其超参数对不同长度的闭合路径赋予不同权重，从而诱导出广泛的优化几何形态和失效模式。然而，这些通常是由先验设定，而非从数据中学习得到。为了充分释放这一尚未挖掘的潜力，我们提出了一个双层框架，将精确迹多项式无环性惩罚的系数视为特定于数据集的超参数。内层问题在系数固定时通过惩罚最小二乘估计加权邻接矩阵，而外层准则则利用留出集拟合、复杂度惩罚和重采样稳定性项来调节这些系数。其中重采样稳定性项衡量从两个独立子样本中恢复的DAG之间的分歧，我们证明它是无偏估计

    arXiv:2612.00293v1 Announce Type: new  Abstract: Continuous directed acyclic graph (DAG) structure learning replaces the combinatorial acyclicity constraint by a smooth, nonconvex penalty. The penalty's function family and hyperparameters weight closed walks of varying lengths differently, and thereby induce a broad swath of optimization geometries and failure modes. However, these are typically prescribed a priori rather than learned from data. To fully unlock this untapped potential, here we put forth a bilevel framework that treats the coefficients of an exact trace-polynomial acyclicity penalty as dataset-specific hyperparameters. An inner problem estimates a weighted adjacency matrix by penalized least squares for fixed coefficients, while an outer criterion tunes those coefficients using held-out fit, a complexity penalty, and a resampling-stability term. The latter measures disagreement between DAGs recovered from two independent subsamples, and we show it is an unbiased estimat
    
[^274]: SigMI：Sigmoid对比模型估计逐点互信息

    SigMI: Sigmoid Contrastive Models Estimate Pointwise Mutual Information

    [https://arxiv.org/abs/2612.00292](https://arxiv.org/abs/2612.00292)

    本文证明Sigmoid对比模型（如SigLIP）本质上是在估计逐点互信息，从而在表示学习与医学图像配准中基于互信息的相似性度量之间建立了理论联系。

    

    直方图近似的互信息（MI）长期以来被用作医学图像配准中的多模态相似性度量。表示学习作为一种替代方法兴起，但在应用于图像配准时，其与互信息的联系便丢失了。我们通过明确指出像SigLIP这样的sigmoid对比模型实际上是在估计逐点互信息（PMI），从而将这两条研究路线联系起来：这些模型被训练用于区分来自联合分布的样本与近似其边缘分布乘积的打乱配对样本，其最优logits在经过采样类别先验的修正后可以恢复PMI。这些sigmoid互信息估计器（SigMIs）能够估计经过校准的PMI，且独立于训练先验。它们的估计误差可以用超额分类风险来描述，并且它们为SigLIP的温度和偏置参数提供了信息论层面的解释。

    arXiv:2612.00292v1 Announce Type: cross  Abstract: Histogram-based approximations of mutual information (MI) have long been used as multimodal similarity measures for medical image registration. Representation learning emerged as an alternative approach, but its connection to mutual information is lost when applied to image registration. We connect both lines of work by making explicit that sigmoid contrastive models like SigLIP estimate pointwise mutual information (PMI): trained to distinguish samples from a joint distribution from deranged pairs approximating the product of its marginals, their optimal logits recover PMI up to a correction for the sampling class prior. These sigmoidal mutual information estimators (SigMIs) can estimate calibrated PMI, independent of the training prior. Their estimation error can be described in terms of excess classification risk, and they provide information-theoretic interpretations of SigLIP's temperature and bias parameters. Applying our finding
    
[^275]: FROST：一个用于减少黑盒查询下能力转移的自由能框架

    FROST: A Free-Energy Framework for Reducing Capability Transfer Under Black-Box Querying

    [https://arxiv.org/abs/2612.00282](https://arxiv.org/abs/2612.00282)

    FROST是一个教师端反蒸馏框架，通过将受防御的生成建模为带约束的自由能最小化问题（结合反复制能量项、KL信任域和无状态的提示局部设计），在黑盒查询下将下游学生模型的能力转移率降低27.0–38.2%。

    

    前沿模型API正面临日益增长的风险：黑盒查询可以将模型输出转化为下游学生模型的监督信号。我们提出FROST，这是一个教师端的反蒸馏框架，它将受防御的生成过程形式化为带约束的自由能最小化问题，通过对教师分布进行Gibbs重加权来抑制具有高下游学习价值的输出。FROST结合了：(i) 一种反复制能量项，通过代理学生模型中的注意力传输热力学长度来评估推理轨迹的可复用性；(ii) 一个KL信任域，使受防御的解码保持接近原始教师分布；(iii) 一种无状态、提示局部（prompt-local）的设计，无需遥测数据或身份信号。在以DeepSeek-R1-Distill-Qwen-7B为教师模型、三个攻击者学生模型为对象，涵盖推理、知识和代码基准的评测中，即使评估的攻击者……（摘要在此处截断），FROST相比名义解码仍将受防御归一化能力转移率CTR_Q降低了27.0–38.2%。

    arXiv:2612.00282v1 Announce Type: new  Abstract: Frontier model APIs face a growing risk: black-box querying can turn outputs into supervision for downstream student models. We introduce FROST, a teacher-side antidistillation framework that formulates defended generation as a constrained free-energy minimization problem, Gibbs-reweighting the teacher distribution to suppress outputs with high downstream learning value. FROST combines (i) an anti-copying energy that scores trace reusability via attention-transport thermodynamic length in proxy students, (ii) a KL trust region that keeps defended decoding close to the nominal teacher, and (iii) a stateless, prompt-local design requiring no telemetry or identity signals. Against a DeepSeek-R1-Distill-Qwen-7B teacher and three attacker students across reasoning, knowledge, and code benchmarks, FROST reduces the defended-normalized Capability Transfer Rate $\mathrm{CTR}_Q$ by 27.0-38.2% over nominal decoding even when the evaluated attacker
    
[^276]: 追踪后训练过程中有害提示拒答能力的下降

    Tracing the Decline in Harmful-Prompt Refusal During Post-Training

    [https://arxiv.org/abs/2612.00274](https://arxiv.org/abs/2612.00274)

    该论文追踪了 Tülu 3 8B 模型在 DPO 和 RLVR 后训练阶段中有害提示拒答能力的持续下降，发现激活空间中的 SFT 拒答方向可解释这一现象，且沿该方向添加固定向量能恢复 91.6% 的有害拒答能力，但代价是良性过度拒答增加。

    

    后训练流程通常在监督微调（SFT）之后进行偏好优化（DPO）和基于可验证奖励的强化学习（RLVR），以提升模型的有用性并减少对良性请求的过度拒答。然而，这些后续阶段也可能削弱模型对有害请求的拒答能力，目前尚不清楚激活空间中的拒答方向能否解释这种下降。我们在三个有害提示基准上追踪 Tülu 3 8B 模型，发现拒答率从 SFT 后的 91.5% 降至 DPO 后的 74.7%，再降至 RLVR 后的 68.1%，而有害回答的比例从 5.0% 上升到 15.6%（并经第二个评判模型确认）。我们提取了 SFT 阶段的拒答方向并追踪各阶段的激活情况：DPO 使良性提示沿该方向移动，而 RLVR 则保持平稳。沿该方向添加一个固定向量可以恢复 91.6% 的有害拒答能力损失，但会使良性过度拒答增加 11.8 个百分点。作为对比，在十个拒答样本（由 WildGuard 评分）上进行微调可恢复 38.4% 的损失拒答能力。

    arXiv:2612.00274v1 Announce Type: new  Abstract: Post-training pipelines typically follow supervised fine-tuning (SFT) with preference optimization (DPO) and reinforcement learning (RLVR) to improve helpfulness and reduce benign over-refusal. Yet these later stages can also erode refusal on harmful requests, and it remains unclear whether activation-space refusal directions explain that decline. Tracing T\"ulu~3 8B across three harmful-prompt benchmarks, we find that refusal falls from 91.5\% after SFT to 74.7\% after DPO and 68.1\% after RLVR, while harmful answers rise from 5.0\% to 15.6\% (confirmed by a second judge). We extract the SFT refusal direction and track activations across stages: DPO shifts benign prompts along it while RLVR stays flat. Adding one fixed vector along this direction recovers 91.6\% of the lost harmful refusal, but raises benign over-refusal by 11.8 points. For comparison, fine-tuning on ten refusal examples (WildGuard-scored) recovers 38.4\% of the lost re
    
[^277]: 神经张量断层扫描：用于纳米结构材料X射线散射的隐式神经场

    Neural Tensor Tomography: implicit neural fields for X-ray scattering of nanostructured materials

    [https://arxiv.org/abs/2612.00272](https://arxiv.org/abs/2612.00272)

    本文提出将X射线散射张量断层扫描的重建转化为隐式神经场的训练，通过相邻体素共享网络参数来缓解缺失楔形问题，以更少的投影提升纳米结构取向的重建质量。

    

    小角和广角X射线散射张量断层扫描技术能够无损地恢复宏观样品内部纳米结构的取向，例如骨骼中的胶原纤维。三个障碍限制了该技术的常规应用：首先，测角仪无法达到样品的所有取向，留下一个没有任何测量约束的缺失楔形区；其次，密集的角度采样成本高且耗时，因此投影数量（进而决定重建质量）需要与束流时间相互权衡；第三，现有算法在不同样品上的表现不稳定，且缺乏真值限制了客观比较。在本文中，我们利用计算机视觉技术，将重建过程重新表述为隐式神经场的训练，从而解决上述障碍。相邻体素共享网络的参数，因此在一个体素处受约束的方向可以为其邻近体素的未测量方向提供信息，从而缓解了缺失楔形问题。

    arXiv:2612.00272v1 Announce Type: new  Abstract: Small- and wide-angle X-ray scattering tensor tomography recovers non-destructively the orientation of nanostructure inside macroscopic samples, such as collagen fibrils in bone. Three barriers limit their routine use. First, the goniometer cannot reach all sample orientations, which leaves a missing wedge that no measurement constrains. Second, dense angular sampling is costly and time-consuming, so the number of projections, and hence the reconstruction quality, is traded against beamtime. Third, existing algorithms do not perform well across samples, and the lack of a ground truth limits an objective comparison. In this paper, we use computer-vision machinery to address these barriers by recasting the reconstruction as the training of an implicit neural field. Neighboring voxels share the parameters of a network, so directions constrained at one voxel inform the unmeasured directions of its neighbors, which mitigates the missing wedge
    
[^278]: 通过Legendre记忆在向量符号计算中将时间记忆与表征宽度解耦

    Decoupling Temporal Memory from Representational Width in Vector-Symbolic Computing via Legendre Memory

    [https://arxiv.org/abs/2612.00269](https://arxiv.org/abs/2612.00269)

    该论文提出LegHD方法，用Legendre记忆单元的记忆细胞替代传统置换递归，首次将超维计算中的时间记忆深度与向量表征宽度解耦，实现零参数闭式储层与无需岭回归的单次捆绑读出，并使记忆容量与噪声鲁棒性可独立调控。

    

    储层计算固定一个递归网络并仅训练其读出层，而超维计算（HDC）则将该储层重构为通过置换操作更新的单个宽向量。这两种方法都将时间深度与表征宽度绑定在一起：回声状态网络的记忆容量受其储层规模限制，而D个寄存器上的循环移位在D步之后就会回绕，因此加宽向量是记住更久远历史的唯一途径。我们提出了LegHD，它用Legendre记忆单元（LMU）的记忆细胞替代置换递归，使得窗口θ和阶数d共同决定保留什么内容，而D则独立地决定噪声鲁棒性。该储层具有闭式解形式，相对于随机回声状态网络所需的d²+d个参数，它存储零参数，且其读出为单次捆绑操作，无需岭回归求解。在匹配状态宽度的条件下，Legendre基在20/20个配置中均优于更优的随机基（平均提升+0.144）。干净准确率……（摘要原文在此处截断）

    arXiv:2612.00269v1 Announce Type: new  Abstract: Reservoir computing fixes a recurrent network and trains only its readout, and hyperdimensional computing (HDC) recasts that reservoir as a single wide vector updated by permutation. Both tie temporal depth to representational width: an echo state network's memory capacity is bounded by its reservoir size, and a cyclic shift on D registers wraps after D steps, so widening the vector is the only way to remember further back. We introduce LegHD, which replaces the permutation recurrence with the memory cell of a Legendre Memory Unit (LMU), so that the window theta and order d govern what is retained while D independently governs noise robustness. The reservoir is closed form and stores zero parameters against d^2 + d for a random echo state network, and the readout is a single-pass bundling with no ridge solve. At matched state width the Legendre basis beats the better random basis in 20/20 configurations (mean +0.144). Clean accuracy move
    
[^279]: 面向高效Transformer无线基础模型的图感知令牌粗化方法

    Graph-Aware Token Coarsening for Efficient Transformer-Based Wireless Foundation Models

    [https://arxiv.org/abs/2612.00256](https://arxiv.org/abs/2612.00256)

    本文提出了一种免训练的图感知令牌粗化框架WiCoM，通过利用无线测量的稀疏图结构和局部信号信息来指导令牌合并，在保留图结构关系和局部特征的同时显著降低了无线基础模型在资源受限设备上的推理成本。

    

    无线基础模型（WFM）支持定位、感知和射频（RF）分类等物联网应用，但其密集的令牌序列使得资源受限设备上的推理成本高昂。令牌合并技术可以降低这一成本，然而传统的基于特征相似性的方法并未显式保留由无线测量布局所产生的图结构关系，且可能忽视独特的局部特征。因此，我们提出了无线感知粗化与合并，这是一种免训练的、基于图的令牌粗化框架，它利用稀疏测量图和局部信号信息来指导表示缩减。WiCoM在原始补丁网格内构建连接相邻令牌的行路径图，并在保持连续原始补丁支持的同时执行逐次边收缩。对于CSI输入，图拉普拉斯引导的合并规则会优先选择在局部信号特征上相似的令牌对进行合并（摘要原文在此处截断）。

    arXiv:2612.00256v1 Announce Type: new  Abstract: Wireless foundation models (WFMs) support IoT applications such as localization, sensing, and radio-frequency (RF) classification, but their dense token sequences make inference costly for resource-constrained devices. Token merging can reduce this cost, yet conventional feature-similarity-based methods do not explicitly preserve the graph-structured relationships induced by wireless measurement layouts and may overlook distinctive local features. We therefore propose Wireless-aware Coarsening and Merging (WiCoM), a training-free graph-based token coarsening framework that exploits sparse measurement graphs and local signal information to guide representation reduction. WiCoM constructs row-path graphs connecting neighboring tokens within the original patch grid and performs successive edge contractions while preserving contiguous original-patch support. For CSI inputs, a graph-Laplacian-guided merging rule favors pairs that resemble bot
    
[^280]: 可恢复性约束的到达-避障强化学习

    Recoverability-Constrained Reach-Avoid Reinforcement Learning (R3L)

    [https://arxiv.org/abs/2612.00249](https://arxiv.org/abs/2612.00249)

    该论文提出R3L方法，通过将约束强化学习与哈密顿-雅可比可达性分析相结合，在保证智能体安全且可恢复的同时，缓解了安全强化学习中性能与安全之间的不利权衡问题。

    

    近年来，强化学习（RL）控制系统在应用范围和问题复杂度方面取得了巨大成功，因此安全强化学习是将这些控制系统进一步推向实时、可信部署的关键组成部分。实现可信且具有理论保证的安全性的最先进方法是哈密顿-雅可比可达性分析。该方法在到达-避障游戏中的应用使RL智能体能够学习可恢复集，从该集合出发，智能体既能避开不安全区域，又能到达期望的目标区域，这是一种更高层次的、全局性的安全保障。然而，RA安全性并不能免于性能与安全之间的不利权衡，因为与基于奖励的RL不同，策略行为在训练过程中无法被严格强制执行。我们提出通过将约束强化学习（CRL）与哈密顿-雅可比RA安全性相结合来缓解这一问题，从而开发出可恢复性约束的到达-避障强化学习方法。

    arXiv:2612.00249v1 Announce Type: new  Abstract: Reinforcement learning (RL) control systems have experienced tremendous success in application and problem complexity in the last few years, as such safe RL is an integral part of moving these control systems further toward real-time, trusted deployment. A state-of-the-art method for achieving trusted and theoretically guaranteed safety is Hamilton-Jacobi reachability analysis. Its application within reach-avoid (RA) games have enabled RL agents to learn recoverable sets from which the agent is able to both avoid unsafe regions, and reach the desired target region, a higher, global level of safety. RA safety however, is not immune to the unfavorable tradeoff between performance and safety as the policy behavior cannot be strictly enforced during training, like reward-based RL does. We propose to alleviate this issue by coupling constrained RL (CRL) and Hamilton-Jacobi RA safety to develop Recoverability-Constrained Reach-Avoid RL (R3L). 
    
[^281]: 它抵消了：面向白化算子的 $O(r^2)$ Cholesky 更新

    It Cancels: $O(r^2)$ Cholesky Updates for Whitened Operators

    [https://arxiv.org/abs/2612.00246](https://arxiv.org/abs/2612.00246)

    该论文发现当 $A_w$ 已构建时，$L$ 的中间因子会从增广 Givens 旋转的两侧精确抵消，从而将秩-1 扰动下白化算子的更新成本从 $O(r^3)$ 重分解降至 $O(r^2)$。

    

    许多序贯贝叶斯方法需要维护一个白化算子 $A_w = L^{-1}ML^{-\top}$，其中 $L$ 是 $r \times r$ 的核矩阵、精度矩阵或曲率矩阵的 Cholesky 因子。当底层矩阵发生秩-1 扰动时，现有技术只传播单侧量 $L^{-1}B$；而刷新三明治形式的算子 $A_w$ 需要完整的 $O(r^3)$ 重新分解，这主导了迭代成本，在自然梯度方法中最多可占每步时间的 91%。我们证明这一成本是不必要的。一旦 $A_w$ 已被构建，$L$ 的中间因子会从增广 Givens 旋转的两侧精确抵消，更新后的 $(L^+)^{-1}M^+(L^+)^{-\top}$ 可以通过将这些旋转双侧应用于一个零填充矩阵，再进行一次秩-1 修正，在 $O(r^2)$ 时间内恢复得到。我们提供了自洽的推导、稳定性界，以及在 C++、CUDA/Triton 和 MLX/Metal 上的实现。

    arXiv:2612.00246v1 Announce Type: new  Abstract: Many sequential Bayesian methods maintain a whitened operator $A_w = L^{-1}ML^{-\top}$, where $L$ is the Cholesky factor of an $r \times r$ kernel, precision, or curvature matrix. When the underlying matrix changes by a rank-$1$ perturbation, existing techniques propagate only one-sided quantities $L^{-1}B$; refreshing the sandwiched operator $A_w$ requires a full $O(r^3)$ re-factorization that dominates iteration cost, consuming up to 91% of per-step time in natural gradient methods. We show that this cost is unnecessary. Once $A_w$ is formed, intermediate factors of $L$ cancel exactly from both sides of the augmented Givens rotations, and the updated $(L^+)^{-1}M^+(L^+)^{-\top}$ can be recovered in $O(r^2)$ time by applying the rotations double-sidedly to a zero-padded matrix, followed by a rank-$1$ correction. We provide a self-contained derivation, stability bounds, and implementations in C++, CUDA/Triton, and MLX/Metal, with an AMD 
    
[^282]: Adam在极小值流形附近隐式偏差的细粒度分析

    Fine-Grained Analysis of Adam's Implicit Bias Near the Minimizer Manifold

    [https://arxiv.org/abs/2612.00236](https://arxiv.org/abs/2612.00236)

    该论文将Adam隐式偏差的理论分析从原有的“2-方案”缩放（$1-\beta_2=\Theta(\eta^2)$）扩展到实践中更常见的 $1-\beta_2=\Theta(\eta^\alpha)$（$1\le\alpha<2$）情形，推导出了自适应梯度方法在损失极小值流形附近的极限动力学。

    

    随机梯度下降（SGD）的隐式偏差已被广泛研究，但作为最广泛使用的自适应梯度方法（AGM）之一，Adam的隐式偏差仍鲜为人知。一个关键困难在于：模型参数和自适应预条件子在各自不同的时间尺度上演化，这取决于 $1-\beta_2$ 如何随学习率 $\eta$ 缩放，其中 $\beta_2$ 是二阶矩衰减系数。在 $1-\beta_2=\Theta(\eta^2)$ 的缩放（称为“2-方案”）下，Li等人（2025）刻画了Adam在损失极小值流形附近的动力学，并表明Adam隐式地降低了一种不同于SGD所对应的锐度。然而在实践中，$1-\beta_2$ 可能远大于 $\eta^2$，这促使人们研究 $1-\beta_2=\Theta(\eta^\alpha)$（其中 $\alpha < 2$）的缩放情形。在本工作中，我们解决了 $1 \leq \alpha < 2$ 的情形，推导出了AGMs（包括Adam在内）在极小值流形附近的极限动力学……

    arXiv:2612.00236v1 Announce Type: new  Abstract: The implicit bias of stochastic gradient descent (SGD) has been widely studied. But the implicit bias of Adam, one of the most widely used adaptive gradient methods (AGMs), remains less well understood. A key difficulty is that the model parameters and the adaptive preconditioner evolve on different timescales, depending on how $1-\beta_2$ scales with the learning rate $\eta$, where $\beta_2$ is the second-moment decay coefficient. Under the scaling $1-\beta_2=\Theta(\eta^2)$, termed the "2-scheme", Li et al. (2025) characterized Adam's dynamics near a manifold of loss minimizers and showed that Adam implicitly reduces a form of sharpness different from that associated with SGD. In practice, however, $1-\beta_2$ can be much larger than $\eta^2$, motivating the study of the scaling $1-\beta_2=\Theta(\eta^\alpha)$ with $\alpha < 2$. In this work, we resolve the case where $1 \leq \alpha < 2$. We derive the limiting dynamics of AGMs, includ
    
[^283]: 自信却未校准：对面向自动分流的系统一（System-One）决策模型与大语言模型的审计

    Confident, Not Calibrated: Auditing System-One Decision Models and LLMs for Automated Triage

    [https://arxiv.org/abs/2612.00235](https://arxiv.org/abs/2612.00235)

    该论文对开源系统一决策模型 Laya 进行独立审计，发现其置信度虽高却未校准，且存在选项顺序敏感、选项数量增加时准确率骤降以及低资源场景静默失效等问题，说明仅凭置信度进行自动分流并不可靠。

    

    在单次前向传播中为每个选项返回概率的决策模型，正被用于自动化诸如支持工单路由之类的选择任务，并且只在它们自信时才采取行动。这种方式只有在它们的概率经过校准时才有效，也就是说，90%的置信度意味着大约十次中有九次是正确的。我们对开源系统一决策模型 Laya 的置信度进行了独立审计，涵盖 CLINC150、Banking77 和 MASSIVE 三个数据集（11种语言、35种配置），并在相同的测试项上与开源大语言模型 Qwen3-8B 进行了比较。结果表明，Laya 很自信但并未校准，且偏差没有一致的方向：其概率在一个基准上偏低，而在其余基准上偏高；其官方随模型发布的温度参数在两个方向上都使校准变得更糟。它的答案会随选项顺序而改变（在11种排序中只有28%的测试项保持答案不变），当选项从20个增加到40个时，其准确率从79%下降到46%，并且在低资源场景下会静默失效……

    arXiv:2612.00235v1 Announce Type: cross  Abstract: Decision models that return a probability for every option in a single forward pass are being built to automate choices such as routing a support ticket, acting only when they are confident. That only works if their probabilities are calibrated, meaning that 90% confidence is right about 9 times in 10. We present an independent audit of this confidence for Laya, an open System-One decision model, on CLINC150, Banking77 and MASSIVE (11 languages, 35 configurations), and compare it on the same items with an open LLM, Qwen3-8B. Laya is confident but not calibrated, and in no consistent direction: its probabilities are too low on one benchmark and too high on the others, and its own shipped temperatures make them worse in both directions. Its answers change with the order of the options (only 28% of items keep their answer across 11 orderings), its accuracy falls from 79% to 46% between 20 and 40 options, and it fails silently in low-resou
    
[^284]: HERON：基于多模态条件化的光电容积脉搏波心电图重建

    HERON: Electrocardiogram Reconstruction from Photoplethysmography with Multimodal Conditioning

    [https://arxiv.org/abs/2612.00225](https://arxiv.org/abs/2612.00225)

    提出HERON，一种模态掩码条件化的流匹配ECG重建方法，能够灵活利用加速度和温度等辅助通道，使单一模型适应任意可用的通道组合，从而提升从PPG重建心电图的质量。

    

    光电容积脉搏波（PPG）是用于连续心血管监测的主要无创技术，近年来生成模型已能够从PPG重建心电图（ECG）波形。然而，现有方法仅以PPG作为条件，丢弃了可穿戴设备随PPG一同记录的加速度计和温度通道，尽管运动伪影和温度变化是导致PPG信号质量退化的重要来源。我们提出了一种用于流匹配ECG重建的模态掩码条件化机制，该机制将时间对齐的通道（PPG和加速度）注入序列流，将缓慢变化的通道（温度）注入时间步嵌入，并通过可用性掩码使单一模型能够在仅有PPG以及PPG与任意辅助通道子集组合的情况下工作。我们在四个真实世界PPG数据集上，采用受试者不重叠的评估协议，与六种重新训练的先前方法进行了对比评估。

    arXiv:2612.00225v1 Announce Type: new  Abstract: Photoplethysmography (PPG) is a leading non-invasive technique for continuous cardiovascular monitoring, and generative models have recently enabled the reconstruction of electrocardiogram (ECG) waveforms from it. However, existing methods condition only on PPG, discarding the accelerometer and temperature channels that wearable devices record alongside it, although motion artifacts and temperature variation are important sources of PPG degradation. We propose a modality-masked conditioning mechanism for flow-matching ECG reconstruction, which injects temporally aligned channels (PPG and acceleration) into the sequence stream and slowly varying channels (temperature) into the timestep embedding, with an availability mask so that a single model serves PPG together with any subset of the auxiliary channels. We evaluate it on four real-world PPG datasets under a subject-disjoint protocol against six retrained prior methods. The proposed met
    
[^285]: 受控尺度下的叠加与对抗鲁棒性

    Superposition and Adversarial Robustness Under Controlled Scale

    [https://arxiv.org/abs/2612.00222](https://arxiv.org/abs/2612.00222)

    通过控制激活值尺度并采用预注册决策规则，本研究证明对抗训练导致“叠加”度量下降是尺度假象，而有效特征计数在缩放后依然上升，说明尺度因素混淆了以往关于对抗训练与模型可解释性关系的结论。

    

    两篇已发表的研究在对抗训练如何影响“叠加”这一现象上得出矛盾结论：一项发现叠加下降，另一项发现上升；这两种度量都被用于评判鲁棒模型的可解释程度。由于对抗训练会改变权重和激活值的大小，而每种度量都对大小敏感，我们因此研究了尺度的作用：通过将激活值全局重新缩放到统一范数，并采用预先注册的决策规则。在一个玩具模型中，范数匹配的权重惩罚至少能达到与对抗训练相当的鲁棒性，因此两种权重度量的下降只是尺度造成的人为假象；在二十个CIFAR-10的ResNet-18网络上，有效特征计数在重新缩放后依然上升，其斜率仅降低9.5%，而归一化TopK误差同样上升，与其已发表的下降结论相反。由此可见，尺度能够解释玩具模型中权重度量的下降，但无法解释有效特征计数的上升，后者反映的是激活活动的广度而非存储的特征数量。

    arXiv:2612.00222v1 Announce Type: cross  Abstract: Two published measures disagree on how adversarial training affects superposition, one finding that it falls and the other that it rises; each is used to judge the degree to which robust models are interpretable. Since adversarial training changes the size of weights and activations, and each measure responds to size, we investigate the role of scale, with a global rescale of activations to a common norm and a preregistered decision rule. In a toy model, a norm-matched weight penalty is at least as robust as adversarial training, so the fall of both weight measures is a scale artifact; on twenty CIFAR-10 ResNet-18s, the effective feature count still rises under the rescale, with its slope reduced by only 9.5%, and the normalized TopK error also rises, opposite to its published fall. Scale thus explains the fall of the toy's weight measures but not the rise in the effective count, which reads breadth of activity rather than stored featu
    
[^286]: 从部分物理状态观测中学习耦合相场系统微观组织演化的时空建模方法

    Spatiotemporal Learning of Microstructure Evolution in Coupled Phase-Field Systems from Partial Physical State Observations

    [https://arxiv.org/abs/2612.00201](https://arxiv.org/abs/2612.00201)

    该研究提出一种全卷积、非递归的时空学习框架，仅需单通道微观组织序列即可准确预测相粗化和枝晶生长等耦合相场系统的微观组织长期演化。

    

    准确预测微观组织演化对于理解和加速材料工艺过程十分重要，然而从不完整的物理状态观测中对耦合相场动力学进行预测仍然充满挑战。在这项工作中，我们研究了一种全卷积、非递归的时空学习框架，用于预测两种不同的耦合相场系统中的微观组织演化：扩散驱动的相粗化和枝晶生长。该框架仅使用单通道微观组织序列而非完整的耦合物理场集合，通过直接多帧预测和迭代式长时程预测来学习预测未来的形貌演化。对于相粗化问题，该模型再现了颗粒的长大与消失现象，预测的颗粒尺寸分布和粗化统计结果与参考模拟显示出良好的一致性。长时程实验表明……

    arXiv:2612.00201v1 Announce Type: new  Abstract: Accurate prediction of microstructure evolution is important for understanding and accelerating materials processes, yet forecasting coupled phase-field dynamics from incomplete physical-state observations remains challenging. In this work, we investigate a fully convolutional, non-recurrent spatiotemporal learning framework for predicting microstructure evolution in two distinct coupled phase-field systems: diffusion-driven phase coarsening and dendritic growth. Using only single-channel microstructure sequences rather than the complete set of coupled physical fields, the framework learns to predict future morphological evolution through direct multi-frame forecasting and iterative long-horizon prediction. For phase coarsening, the model reproduces particle growth and disappearance, with predicted particle-size distributions and coarsening statistics showing good agreement with reference simulations. Long-horizon experiments demonstrate
    
[^287]: 大语言模型与视觉语言模型作为世界模型：综述

    Large Language and Vision-Language Models as World Models: A Survey

    [https://arxiv.org/abs/2612.00190](https://arxiv.org/abs/2612.00190)

    本综述首次以理论与应用双重分类体系系统梳理了大语言模型和视觉语言模型作为世界模型的研究进展，涵盖其对状态、因果与动态的建模能力及其在自动驾驶、具身机器人、游戏仿真和社会智能体仿真中的应用。

    

    近期的研究进展将人工智能（AI）的研究重心重新聚焦于世界模型——即能够预测环境动态并支持通用智能的内部模拟器。本综述考察了大语言模型（LLM）与视觉语言模型（VLM），不再仅仅将其视为文本或视觉处理器，而是将其视为能够对状态、因果关系和动态进行建模的预测系统。我们采用双重分类法组织相关文献：理论分类涵盖像素空间生成式模拟器、潜在空间预测架构、神经符号与代码耦合模型、自回归基础模型以及世界模型的混合形式；应用分类涵盖自动驾驶、具身机器人、交互式仿真与游戏、以及社会与智能体仿真。综合近期研究工作，我们得出结论：尽管自回归Transformer展现出涌现式的拓扑与因果推理能力，但稳健的物理世界建模仍然……（原文在此处截断）

    arXiv:2612.00190v1 Announce Type: cross  Abstract: Recent advances have reframed Artificial Intelligence (AI) around world models, internal simulators that predict environmental dynamics and support general intelligence. This review surveys Large Language Models (LLMs) and Vision-Language Models (VLMs) not merely as text or vision processors, but as predictive systems capable of modeling state, causality, and dynamics. We organize the literature with a dual taxonomy: a theoretical taxonomy covering pixel-space generative simulators, latent-space predictive architectures, neuro-symbolic and code-coupled models, autoregressive foundation models, and hybrid mixtures of world models; and an application taxonomy covering autonomous driving, embodied robotics, interactive simulation and gaming, and social and agentic simulation. Synthesizing recent works, we conclude that although autoregressive transformers exhibit emergent topological and causal reasoning, robust physical world modeling re
    
[^288]: 弥合生成器差距：利用Fisher导向实现喷注标记神经网络的权重空间修复

    Bridging the generator gap: weight-space repair of neural networks for jet tagging with Fisher steering

    [https://arxiv.org/abs/2612.00181](https://arxiv.org/abs/2612.00181)

    该论文提出基于Fisher信息矩阵的权重空间修复方法，通过Fisher scouting定位对生成器变化最敏感的层、再用Fisher steering沿敏感方向线性调整权重，使喷注标记神经网络在不同蒙特卡洛生成器之间保持判别能力。

    

    在大型强子对撞机（LHC）中，将夸克富集信号（例如由矢量玻色子融合产生的信号）与胶子富集的QCD背景区分开来，对许多分析而言至关重要。用于该任务的机器学习标记器通常在蒙特卡洛事件生成器产生的模拟样本上训练，而这些生成器在对夸克喷注和胶子喷注的建模方式上往往存在差异。在一个生成器上训练的神经网络在另一个生成器上可能会失去判别能力，从而在给定的夸克效率下降低胶子排除能力，并增加使用该标记器的分析的系统不确定性。我们引入了权重空间修复技术，利用网络参数空间中的Fisher信息矩阵来定位对生成器变化最敏感的层（Fisher scouting），并确定调整其权重的方向（Fisher steering）。该修正是这些方向的一个线性组合，其系数为f……

    arXiv:2612.00181v1 Announce Type: cross  Abstract: At the Large Hadron Collider, the separation of quark-enriched signals, such as those produced by vector boson fusion, from gluon-rich QCD backgrounds is important for many analyses. Machine learning taggers for this task are typically trained on simulated samples from Monte-Carlo event generators, which often differ in how they model quark and gluon jets. A neural network trained on one generator can lose discrimination power on another, reducing the gluon rejection at a given quark efficiency and contributing to the systematic uncertainty of analyses that use the tagger. We introduce weight-space repair, a technique in which we use the Fisher information matrix of the network in parameter space, to locate the layers most sensitive to a change of generator (Fisher scouting) and identify the directions along which to adjust their weights (Fisher steering). The correction is a linear combination of these directions, with coefficients fi
    
[^289]: 基于深度学习对大质量星系团A2744中自相互作用暗物质的测量

    A deep learning measurement of self-interacting dark matter in the massive galaxy cluster A2744

    [https://arxiv.org/abs/2612.00145](https://arxiv.org/abs/2612.00145)

    该论文提出了一个在多套独立暗物质模拟间具有泛化能力且结果稳健的深度学习框架，并将其首次应用于JWST对星系团A2744的弱引力透镜观测，实现了对自相互作用暗物质截面的实测约束。

    

    星系团特别适合用于检验暗物质的自相互作用特性，因为它们数量丰富、质量巨大，且由暗物质主导。深度学习方法已被证明对星系团中自相互作用的敏感性是经典方法的五倍；然而，此前尚未证明这类方法在训练所用模拟之外具备泛化能力。在此，我们提出了一个在无碰撞暗物质和自相互作用暗物质（SIDM）的独立模拟之间均保持稳健的深度学习框架，并将其应用于JWST对星系团A2744的弱引力透镜观测。我们训练了一个卷积神经网络，在两个独立的SIDM模拟套件（BAHAMAS-SIDM和DARKSKIES）上对星系团的分箱弱引力透镜剪切图进行分类。我们将观测结果与四套独立的CDM模拟（BAHAMAS、DARKSKIES、TNG-Cluster和FLAMINGO）进行比较，并通过对模拟集合进行插值来推断出自相互作用截面。

    arXiv:2612.00145v1 Announce Type: cross  Abstract: Galaxy clusters are uniquely suited to test the self-interacting nature of dark matter since they are abundant, massive, and dominated by dark matter. Deep learning methods have been shown to be five times more sensitive to self-interactions in clusters than classical approaches; however, they had not been shown to be general beyond the simulations they were trained on. Here we present a deep-learning framework that is robust across independent simulations of collisionless and self-interacting dark matter (SIDM), and apply it to JWST weak-lensing observations of the galaxy cluster A2744. We train a convolutional neural network to classify binned weak-lensing shear maps of galaxy clusters on two independent SIDM simulation suites, BAHAMAS-SIDM and DARKSKIES. We compare the observations to four independent suites of CDM simulations (BAHAMAS, DARKSKIES, TNG-Cluster, and FLAMINGO) and infer a cross-section by interpolating the ensemble out
    
[^290]: 面向暴露疗法的机器学习恐惧预测个性化

    Personalization of Machine Learning Fear Predictions for Exposure Therapy

    [https://arxiv.org/abs/2612.00115](https://arxiv.org/abs/2612.00115)

    该研究利用无需重新训练的表格上下文学习基础模型，仅凭少量个体校准评分即可精确预测恐惧症患者对刺激的细粒度恐惧反应，为暴露疗法实现自动化、个性化的刺激选择奠定了基础。

    

    特定恐惧症发病率很高，并给个人和社会经济带来沉重负担。尽管基于暴露的认知行为疗法是有效的，但由于治疗师工作负荷大，该方法仍然利用不足且资源消耗高。为应对这些挑战，本研究探索了利用机器学习预测个体恐惧反应，作为自动化、个性化暴露刺激选择的基础。我们将机器学习应用于预测241名蜘蛛恐惧个体（共29,908个评分）对视觉刺激的细粒度恐惧评分，重点研究了表格上下文学习，这是一种基础模型，能够在无需重新训练的情况下纳入个体校准评分。为评估临床可行性，我们研究了预测准确性如何随校准数据的增加而提升，以及当将校准限制为低强度刺激以避免在治疗前进行令人痛苦的暴露时，或当u……（摘要在此处被截断）

    arXiv:2612.00115v1 Announce Type: cross  Abstract: Specific phobias are highly prevalent and impose substantial individual and socioeconomic burden. Although exposure-based cognitive behavioral therapy is effective, it remains underutilized and resource-intensive due to high therapist workload. To address these challenges, machine learning was investigated to predict individual fear responses as a basis for automated, personalized exposure stimuli selection. We applied machine learning to predict fine-grained fear ratings to visual stimuli in 241 spider-fearful individuals (29,908 ratings), focusing on Tabular In-Context Learning (TabICL), a foundation model that incorporates individual calibration ratings without requiring retraining. To assess clinical feasibility, we examined how predictive accuracy improves with increasing calibration data and whether performance is maintained when restricting calibration to low-intensity stimuli to avoid distressing pre-therapy exposure, or when u
    
[^291]: 一枚RING让模型尽皆遗忘：基于未学习模型共识的概念擦除

    One RING to Unlearn Them All: Concept Erasure from the Consensus of Unlearned Models

    [https://arxiv.org/abs/2612.00112](https://arxiv.org/abs/2612.00112)

    论文提出RING方法，将多个现有未学习模型当作“投票者”，通过取交集找到所有模型共同抑制的稀有SAE特征，并在推理时以负因子缩放这些特征，从而在擦除目标概念的同时最大程度保护无关内容。

    

    概念擦除方法用于阻止生成模型产生不期望的概念，然而没有任何一种方法能做到不波及无关内容。我们证明稀疏自编码器（SAE）能将这些副作用暴露为可解释的特征。每个经过遗忘处理的模型都会抑制数万个SAE特征，其中大多数编码的是通用内容而非被擦除的概念，且任意两个模型的抑制特征集合重叠度最多只有30%（Jaccard指数）。然而，在通用提示词上很少激活的特征中，那些被所有未学习模型共同抑制的特征基本上是该概念所特有的。基于这一观察，我们提出了RING（Removal via INtersection-Guided suppression，基于交集引导抑制的移除方法），它将现有的未学习模型视为“投票者”。RING在基础模型上训练一个SAE，筛选出被所有投票者共同抑制的稀有特征，并在推理时用单个负因子对其进行缩放。同样的流程适用于SD v1.4的UNet和流匹配……

    arXiv:2612.00112v1 Announce Type: cross  Abstract: Concept erasure methods prevent generative models from producing undesired concepts, yet none of them leaves unrelated content untouched. We show that sparse autoencoders (SAEs) expose these side effects as interpretable features. Each unlearned model suppresses tens of thousands of SAE features, most of which encode generic content rather than the erased concept, and the sets of any two models overlap by at most 30% (Jaccard index). Among the features that rarely fire on generic prompts, however, those suppressed by every unlearned model are largely specific to the concept. Building on this observation, we introduce RING (Removal via INtersection-Guided suppression), a method that treats existing unlearned models as voters. RING trains an SAE on the base model, selects the rare features suppressed by every voter, and scales them by a single negative factor at inference. The same procedure applies to the UNet of SD v1.4, the flow-match
    
[^292]: UVIndoorLoc-RTT&RSSI：一个面向Wi-Fi精细时间测量室内定位问题的新型多场景数据集

    UVIndoorLoc-RTT&RSSI: A New Multi-Scenario Dataset for Wi-Fi Fine Time Measurements Indoor Localization Problems

    [https://arxiv.org/abs/2612.00110](https://arxiv.org/abs/2612.00110)

    该论文发布了迄今同类中规模最大的公开Wi-Fi精细时间测量（FTM/RTT）室内定位多场景基准数据集UVIndoorLoc-RTT&RSSI，使用三种设备在多种场景下采集数据，支持最先进方法的可复现比较并推动基于RTT的定位研究。

    

    室内定位仍然是移动计算领域的一项基础性挑战，然而近年来该领域取得的巨大进展受到缺乏广泛共享的基准数据集的阻碍，导致难以对最先进的方法进行公平比较。为弥补这一空白，我们推出了一个新的公开可用的Wi-Fi数据集，涵盖精细时间测量（FTM）和往返时间（RTT），覆盖多种场景。该数据集包含使用三种设备采集的丰富测量数据，为开发和基准测试室内定位技术提供了全面而多样的基础。此外，它还作为后续发布更多版本的基础，未来将纳入更多环境、场景和设备。作为同类中规模最大的数据集，它支持可复现的评估，并加速了考虑多种配置的基于RTT的定位研究。

    arXiv:2612.00110v1 Announce Type: cross  Abstract: Indoor localization remains a fundamental challenge in mobile computing, yet the huge progress in the last years is hindered by the lack of extensive shared benchmark datasets for fair comparison of state-of-the-art methods. To address this gap, we introduce a new publicly available Wi-Fi dataset, now for Fine Time Measurements and Round Trip Time, covering multiple scenarios. The dataset includes rich measurements collected using three devices, offering a comprehensive and diverse foundation for developing and benchmarking indoor localization techniques. Moreover, it serves as a basis for further releases including more environments, scenarios, and devices. As the largest dataset of its kind, it enables reproducible evaluation and accelerates research on RTT-based positioning considering multiple set-ups.
    
[^293]: 用于长视野联合预测的条件投影情景系统

    Conditional Projective Scenario Systems for Long-Horizon Joint Forecasting

    [https://arxiv.org/abs/2612.00100](https://arxiv.org/abs/2612.00100)

    提出了条件投影情景系统（CPSS），将冻结的时间序列基础模型的边缘预测转化为64条加权完整轨迹，实现长视野下的联合预测，且随着预测视野增长其性能优势不断提升。

    

    现代时间序列基础模型（TSFM）可以估计未来各个时间步的取值分布，但这些边缘分布并不能说明哪些取值可能会同时出现。这对于诸如未来最大值、最大单步变化量或超过阈值所持续的时间等依赖于完整预测轨迹的量来说尤为重要。在本研究中，我们提出了条件投影情景系统（CPSS），它将冻结的TSFM（TimesFM-2.5）的边缘预测转换为64条加权的完整轨迹。CPSS首先表示宽泛的未来备选方案，然后引入更精细的变化，同时在每个终端预测中保留完全相同的共享前缀。当预测被截断时，相同的前缀会合并，其概率相加求和。在八个数据集上，随着预测视野的增长，CPSS相对于一个密切匹配的64条轨迹基线取得了不断增大的性能优势。在另一个包含12个领域、128个（此处摘要被截断）……

    arXiv:2612.00100v1 Announce Type: new  Abstract: Modern time-series foundation models (TSFMs) can estimate value distributions at individual future time steps, but these marginals do not specify which values are likely to occur together. This matters for quantities such as the future maximum, maximum one-step change, or time spent above a threshold, which depend on the complete forecast trajectory. In this study, we introduce the Conditional Projective Scenario System (CPSS), which transforms marginal forecasts from a frozen TSFM (TimesFM-2.5) into 64 weighted complete trajectories. CPSS first represents broad future alternatives and then introduces finer variations while preserving exact shared prefixes within each terminal forecast. When the forecast is truncated, identical prefixes merge and their probabilities are summed. Across eight datasets, CPSS achieves increasing gains over a closely matched 64-trajectory baseline as the forecast horizon grows. On a separate 12-domain, 128-st
    
[^294]: 梯度感知调度：异步强化学习中课程与陈旧度的耦合

    Gradient-Aware Scheduling: Coupling Curriculum and Staleness for Async Reinforcement Learning

    [https://arxiv.org/abs/2612.00091](https://arxiv.org/abs/2612.00091)

    该研究通过 348 次运行的严格实验检验了异步强化学习中的陈旧度调度策略，发现重要性比率校正（而非陈旧度分配本身）才是训练稳定的关键，而基于任务难度分配陈旧度的直觉仅在较大滞后时部分成立。

    

    异步强化学习在由较旧权重生成的 rollout 上训练语言模型策略。梯度感知调度提出随任务难度呈指数级收紧允许的陈旧度，其依据是损失曲率呈指数级增长。我们通过精确的逐样本滞后控制、保留集评估、每个主要对比至少四个随机种子、对散度、梯度对齐和 Fisher 曲率的直接测量来检验这一方案，并在八块 H200 GPU 上进行了 348 次运行。得出三个结果。(1) 重要性校正最为关键：没有行为策略比率时，在 2 到 16 次更新的滞后下，26 次运行中有 7 次训练崩溃至零通过率；使用裁剪比率后，滞后至 8 次没有代价，而 16 到 32 的滞后使在策略通过率损失 2.5 到 7.7 个百分点，但在保留问题上无可测量的损失。(2) 分配直觉依然成立：在滞后 32 时，仅让困难的课程级别变得陈旧会使这些级别损失 5.8 个百分点……（摘要原文在此处被截断）

    arXiv:2612.00091v1 Announce Type: cross  Abstract: Asynchronous reinforcement learning trains a language-model policy on rollouts produced by older weights. Gradient-Aware Scheduling (GAS) proposed tightening allowed staleness exponentially with task difficulty, arguing that loss curvature grows exponentially. We test this proposal with exact per-sample lag control, held-out evaluation, at least four seeds per main comparison, direct measurements of divergence, gradient alignment and Fisher curvature, and 348 runs on eight H200 GPUs. Three results emerge. (1) Correction matters most: without the behaviour-policy ratio, training collapses to zero pass rate in 7 of 26 runs at lags of 2 to 16 updates; with the clipped ratio, lags up to 8 cost nothing, while lags of 16 to 32 cost 2.5 to 7.7 points of on-policy pass rate and nothing measurable on held-out problems. (2) The allocation intuition survives: at lag 32, making only hard curriculum levels stale costs 5.8 points on those levels, ve
    
[^295]: 量身定制于应用特定偏好的技能评分

    Skill Scores Tailored to Application-Specific Preferences

    [https://arxiv.org/abs/2612.00085](https://arxiv.org/abs/2612.00085)

    本文提出一种技能评分方法论，使研究者既能建立性能排名，又能明确排名背后的应用特定偏好，并将分数解释为相对于基线或随机性能的技能水平。

    

    arXiv:2612.00085v1 公告类型：新 摘要：评估算法、模型和方法的方法论构成了许多科学共同体立足的基础，尤其是计算机视觉和模式识别领域。文献中已经提出了无数的分数（也称为指标）。然而，这些分数往往被随意选择或通过模仿他人来选择，而没有充分了解人们可以从这些分数中安全地得出什么结论。在这项工作中，我们关注能够实现三个经常必要目标的分数：(i) 比较性能并确定哪一个比另一个更差或与之相当，从而建立排名；(ii) 清楚地理解与这些既定排名相对应的应用特定偏好；(iii) 将分数所取的值解释为相对于某个给定的、被认为轻易即可实现的性能集合（例如，通过纯随机方式或基线解决方案获得的性能）的技能水平。我们首先采用一个框架……

    arXiv:2612.00085v1 Announce Type: new  Abstract: The methodology for evaluating algorithms, models, and methods forms the shoulders on which many scientific communities stand, particularly those of computer vision and pattern recognition. Countless scores (also known as metrics) have been proposed in the literature. Yet, they are often chosen arbitrarily or by imitation, without sufficient knowledge about what conclusions one can safely draw from them. In this work, we focus on scores that enable three often necessary things. (i) To compare performances and determine which is worse than or equivalent to another, and thus to establish rankings. (ii) To have a crystal-clear understanding of the application-specific preferences corresponding to these established rankings. (iii) To interpret the value taken by the score as the skill relative to some given set of performances considered as trivially achievable, e.g., by pure chance or through baseline solutions. We start by adopting a frame
    
[^296]: LLM智能体的监督者应该位于何处？

    Where Should the Supervisor of an LLM Agent Sit?

    [https://arxiv.org/abs/2612.00080](https://arxiv.org/abs/2612.00080)

    该论文在统一基准上系统测量了LLM智能体监督机制的不同部署位置及其代价，发现让监督者引用违规文本作为拦截依据并撤销无依据的拦截，可在将攻击成功率从86%降至22%的同时，把受攻击任务的安全完成率从8%大幅提升至77%–79%。

    

    使用工具的LLM智能体会读取不受信任的文档和网页；其中隐藏的指令可能使其泄露凭证、更改支付信息或篡改事实。常见的应对措施是设置一个监督者来检查智能体的动作，然而监督者应该部署在何处、其拦截行为会带来多大代价，却很少被实际测量。我们在一个共享随机种子的统一测试平台上，比较了权限规则、注入分类器、自我审查、独立LLM监督者及混合方案，使用了两个智能体（Qwen3-1.7B、Qwen3-4B），监督者包括Qwen3-4B、Phi-4-mini（3.8B）、Granite-3.3-2B以及4位量化的Qwen3-8B，每种配置222个测试用例。对于Qwen3-4B智能体，独立监督者可将攻击成功率从86%降至22%，但只有8%的受攻击任务能安全完成：监督者因为读过注入文本，会拦截原本正常的动作。若要求监督者在拦截时引用动作中的违规文本作为依据，并在代码中撤销缺乏依据的拦截，安全完成率可从8%提升至77%（独立监督者）以及从7%提升至79%（混合监督者）。

    arXiv:2612.00080v1 Announce Type: cross  Abstract: Tool-using LLM agents read untrusted documents and web pages; instructions hidden there can make them leak credentials, change payment details or alter facts. A common response is a supervisor that checks actions, yet where it sits and what its blocks cost are rarely measured. On one harness with shared random seeds we compare permission rules, an injection classifier, self-review, an independent LLM supervisor and hybrids, with two agents (Qwen3-1.7B, Qwen3-4B), supervisors Qwen3-4B, Phi-4-mini (3.8B), Granite-3.3-2B and a 4-bit Qwen3-8B, and 222 cases per configuration. For Qwen3-4B an independent supervisor cuts attack success from 86% to 22%, but only 8% of attacked tasks finish safely: having read injected text, the supervisor blocks clean actions. Requiring the supervisor to quote offending text from the action, and cancelling unsupported blocks in code, raises safe completion from 8% to 77% (independent) and 7% to 79% (hybrid) w
    
[^297]: AdaOPD：基于前缀回放的LLM智能体多轮自适应在线策略蒸馏

    AdaOPD: Multi-Turn Adaptive On-Policy Distillation of LLM Agents with Prefix Replay

    [https://arxiv.org/abs/2612.00078](https://arxiv.org/abs/2612.00078)

    提出AdaOPD方法，通过自适应历史采样与自适应token加权两项机制，解决了多轮智能体基于前缀回放的在线策略蒸馏中回放历史偏离学生分布、教师监督与学生已生成token失配的问题。

    

    在线策略蒸馏（OPD）利用教师模型提供的密集监督，在学生模型自身生成的样本上进行训练；但对于多轮智能体而言，每次参数更新都必须与环境进行交互。前缀回放避免了这一开销：它回放由教师模型记录的历史轨迹，仅让学生模型为当前轮次生成输出，并在每个token位置查询教师模型。然而，每个回放状态都由来自两个不同来源的部分拼接而成：回放的历史可能是学生模型很少会到达的状态，而教师模型也可能对学生模型在该轮次中已经生成的token赋予较低的概率。我们提出了AdaOPD，一种面向使用前缀回放训练的多轮智能体的自适应在线策略蒸馏方法。其自适应性包含两个组成部分：自适应历史采样决定学生模型在哪些回放历史上进行训练，自适应token加权则对学生模型当前轮次输出中每个位置的监督信号强度进行缩放。

    arXiv:2612.00078v1 Announce Type: cross  Abstract: On-policy distillation (OPD) trains a student on its own samples with dense supervision from a teacher, but for multi-turn agents every update must interact with the environment. Prefix replay avoids this cost. It replays histories recorded by the teacher, lets the student generate output for the current turn only, and queries the teacher at each token position. Each replayed state, however, joins two segments from different sources: the replayed history may be one the student would rarely reach, and the teacher may assign low probability to the tokens the student has already generated in that turn. We propose AdaOPD, an adaptive on-policy distillation method for multi-turn agents trained with prefix replay. Its adaptivity has two components: adaptive history sampling decides which replayed histories the student trains on, and adaptive token weighting scales supervision at each position in the student's output for the current turn. Bot
    
[^298]: PureLoRA+：重新思考多模态持续指令微调中的联合训练

    PureLoRA+: Rethinking Joint Training for Multimodal Continual Instruction Tuning

    [https://arxiv.org/abs/2612.00077](https://arxiv.org/abs/2612.00077)

    PureLoRA+发现独立训练的LoRA专家配合推理时的软路由可以超越全数据联合训练，揭示了联合优化存在的跨任务更新干扰和异步学习进度两大代价，并提出了改进独立专家保留与组合的方法。

    

    全数据联合训练通常被视为多模态持续指令微调（MCIT）的性能上限。我们通过在相同的LoRA参数预算下比较共享适配器、联合训练的专家和独立训练的专家，重新审视了这一观点。令人惊讶的是，简单的PureLoRA基线可以通过分别学习任务特定的适配，并仅在推理阶段通过软路由组合专家，从而超越联合训练。通过更新干预和训练轨迹分析，我们揭示了联合优化的两个代价：跨任务更新干扰和异步的学习进度。基于固定专家池的路由比较进一步表明，专家匹配与权重分配共同影响生成质量。这些发现催生了PureLoRA+，它改进了独立学习专家的保留与组合方式。专家检查点选择基于验证生成（表现）为每个任务保留合适的状态……（摘要在此处被截断）

    arXiv:2612.00077v1 Announce Type: cross  Abstract: Full-data joint training is commonly regarded as a performance upper bound for multimodal continual instruction tuning (MCIT). We revisit this view by comparing a shared adapter, jointly trained experts, and independently trained experts under the same LoRA parameter budget. Surprisingly, the simple PureLoRA baseline can outperform joint training by learning task-specific adaptations separately and combining experts through soft routing only at inference. Through update interventions and training trajectories, we reveal two costs of joint optimization: cross-task update interference and asynchronous learning progress. Fixed-pool routing comparisons further show that expert matching and weight allocation jointly affect generation quality. These findings motivate PureLoRA+, which improves how independently learned experts are retained and composed. Expert Checkpoint Selection retains a suitable state for each task based on validation gen
    
[^299]: 超越临界负载：在饱和线性联想记忆中最大化事实回忆

    Above the Critical Load: Maximizing Factual Recall in a Saturated Linear Associative Memory

    [https://arxiv.org/abs/2612.00075](https://arxiv.org/abs/2612.00075)

    该研究刻画了线性联想记忆在负载超过完美回忆阈值（饱和状态）下的检索极限，证明最优写入策略可使最大回忆比例收敛于负载的倒数（$1/s$），而以同等强度写入所有关联则会使回忆率完全消失。

    

    大语言模型通常展现出强大的事实回忆能力，然而随着竞争性关联数量的增长，模型所能回忆内容的极限仍未被探明。近期研究利用线性联想模型确定了输入-输出关联存储的基本容量极限，但尚未回答超出这些极限后仍有何物可检索。在本工作中，我们研究了具有共享输出词表的同一线性联想记忆模型，并刻画了秩至多为 $m$ 的记忆在完美回忆阈值之下和之上所能回忆的最大关联比例，以及其在未来查询中的最优准确率。首先，我们证明当负载为完美回忆阈值的 $s > 1$ 倍时，最大回忆比例收敛于 $1/s$，而在秩截断的外积求和中以同等强度写入所有关联则会使回忆率衰减至零。其次，我们证明以预选比例写入……（注：原文摘要在此处被截断，内容不完整）

    arXiv:2612.00075v1 Announce Type: cross  Abstract: Large language models generally demonstrate strong factual recall, yet the limits of what a model can recall as the number of competing associations grows remain undiscovered. Recent work has used linear associative models to determine fundamental capacity limits on the storage of input-output associations, but has left open what remains retrievable beyond them. In this work, we study the same linear associative memory model with a shared output vocabulary and characterize both the maximum fraction of associations that a memory of rank at most $m$ can recall below and above the perfect-recall threshold and its optimal accuracy in future queries. First, we show that when the load is $s > 1$ times the perfect-recall threshold, the maximum recall fraction converges to $1/s$, whereas writing all associations at equal strength in a rank-truncated outer-product sum yields vanishing recall. Second, we prove that writing a preselected fraction
    
[^300]: Polaris-Mist：基于去掩码双向大语言模型与标点隔离条件随机场的企业级语义脱敏

    Polaris-Mist: Enterprise Semantic Redaction via Unmasked Bidirectional LLMs and Punctuation-Isolated CRFs

    [https://arxiv.org/abs/2612.00074](https://arxiv.org/abs/2612.00074)

    Polaris-Mist 提出了一种无需推理时正则表达式或黑名单的非自回归语义脱敏架构，通过解除因果注意力掩码将因果 LLM 转换为双向上下文建模器，并结合标点隔离预分词与约束式 49 标签 BIOES 线性链 CRF，实现兼顾准确性与低延迟的企业级敏感信息脱敏。

    

    在企业工作流程中部署大语言模型（LLM）时，需要在文档跨越组织边界之前对敏感片段进行脱敏处理。现有的去标识化流水线面临尖锐的权衡：规则混合系统（Presidio）和紧凑的词元标注器（Piiranha-v1、GLiNER）会遗漏依赖上下文的商业机密，并对良性的技术标识符（例如公开的 git 提交哈希值和容器镜像摘要）产生误报；而自回归 LLM 则会带来数秒级的推理延迟和输出格式脆弱性。我们提出了 Polaris-Mist，一种仅依赖模型、非自回归的语义脱敏架构，在推理时无需正则表达式或黑名单。Polaris-Mist 通过解除因果注意力掩码并修剪词汇表输出头，将纯自注意力的因果 LLM——或原生长上下文编码器——转换为双向上下文建模器，并配合标点隔离的预分词以及一个约束式的 49 标签 BIOES 线性链条件随机场进行训练……（摘要原文在此处截断）

    arXiv:2612.00074v1 Announce Type: cross  Abstract: Deploying large language models (LLMs) in enterprise workflows requires redacting sensitive spans before documents cross organizational boundaries. Existing de-identification pipelines face a sharp trade-off: rule-hybrid systems (Presidio) and compact token taggers (Piiranha-v1, GLiNER) miss context-dependent trade secrets and trigger false positives on benign technical identifiers (e.g., public git commit SHAs and container digests), whereas autoregressive LLMs incur multi-second latency and schema fragility. We present Polaris-Mist, a non-autoregressive model-only semantic redaction architecture without inference-time regexes or blacklists. Polaris-Mist converts pure self-attention causal LLMs -- or native long-context encoders -- into bidirectional contextualizers by unmasking causal attention and pruning the vocabulary head, paired with punctuation-isolated pre-tokenization and a constrained 49-tag BIOES linear-chain CRF trained un
    
[^301]: SDVD微调：每个奇异值一个可训练的缩放因子

    SDVD Fine-Tuning with One Trainable Scale per Singular Value

    [https://arxiv.org/abs/2612.00071](https://arxiv.org/abs/2612.00071)

    SDVD通过对每个奇异值仅引入一个可训练的缩放因子，以不到基础参数0.015%的训练量，实现了与LoRA和IA3相当的性能。

    

    拥有较小可训练预算的适配器必须将其参数分配到对任务至关重要的更新方向上。我们提出奇异对角值分解（Singular Diagonal Value Decomposition，SDVD），它将冻结的投影适配为 U diag(ℓ) Σ V^T 的形式，其中每个奇异值对应一个可训练的缩放因子。一个居中的残差在初始化时保留了预训练函数，且任务检查点仅存储缩放向量。我们在Qwen3和Llama主干模型（参数量最高达8B）上，于单任务和共享多任务设置下评估了SDVD。在这些主干模型上，SDVD训练的参数不到基础参数的0.015%。在Llama 3.2 1B上，SDVD仅使用秩四LoRA 5%的可训练参数，便在任务特定的TabFact和共享多任务HiTab上取得了相近的分数。在Qwen3-0.6B的WikiSQL任务上，SDVD在三个随机种子下的精确匹配率均超过了三个同等预算的替代方法。在更多训练数据的情况下，SDVD以少40%的可训练参数在精确匹配率上与IA3持平。

    arXiv:2612.00071v1 Announce Type: cross  Abstract: An adapter with a small trainable budget must allocate its parameters to update directions that matter for the task. We introduce Singular Diagonal Value Decomposition (SDVD), which adapts a frozen projection as U diag(ell) Sigma V^T with one trainable scale per singular value. A centered residual preserves the pretrained function at initialization, and task checkpoints contain only the scale vectors. We evaluate SDVD in single-task and shared multi-task settings on Qwen3 and Llama backbones up to 8B parameters. Across these backbones, SDVD trains fewer than 0.015% of the base parameters. On Llama 3.2 1B, SDVD uses 5% of rank-four LoRA's trainable parameters and achieves similar scores on task-specific TabFact and shared multi-task HiTab. On Qwen3-0.6B WikiSQL, SDVD improves exact match over three equal-budget alternatives across three seeds. With more training data, it ties IA3 on exact match with 40% fewer trainable parameters. The r
    
[^302]: 同一风暴，两颗卫星：测量学习型热带气旋强度估计中的采集敏感性

    Same Storm, Two Satellites: Measuring Acquisition Sensitivity in Learned Tropical Cyclone Intensity Estimates

    [https://arxiv.org/abs/2612.00055](https://arxiv.org/abs/2612.00055)

    利用同一风暴在同一时间槽内被两颗卫星成像形成的数据对，本研究量化了学习型热带气旋强度估计器对卫星采集条件的敏感性，发现其自不一致约达10节，且在卫星代际过渡时会系统性偏向将新代卫星读取为更高强度。

    

    历史上的热带气旋强度记录跨越了几代静止卫星，因此应用于这些记录的学习型估计器会跨越不同的数据采集机制，而其对预测结果的影响难以测量。卫星重叠覆盖提供了一条直接的研究途径：一场风暴通常会在一个标称时间槽内被两颗航天器成像，从而提供两个共享最佳路径标签、大气状态高度匹配、但仪器和观测几何不同的事实观测。在来自HURSAT-B1的此类数据对上，一个标准估计器与自身的分歧约为10节，其量级与业务化强度估计中讨论的不确定性相当，且对于每个风暴时刻仅保留一个估计值的均质化业务记录来说这种分歧是不可见的；在两个采样的卫星代际过渡点处，它都将较新一代卫星读取为更高的强度。利用这些数据对来审计不变性准则，我们发现常见的代理指标不一定能跟踪被测的目标。

    arXiv:2612.00055v1 Announce Type: cross  Abstract: Historical tropical cyclone intensity records span several generations of geostationary satellite, so a learned estimator applied to them crosses acquisition regimes whose effect on its predictions is hard to measure. Overlapping coverage offers a direct route: a storm is routinely imaged by two spacecraft within one nominal time slot, giving two factual observations that share a best-track label and a closely matched atmospheric state while differing in instrument and viewing geometry. On such pairs from HURSAT-B1 a standard estimator disagrees with itself by roughly 10 kt, comparable in scale to the uncertainty discussed for operational intensity estimates and invisible to the homogenised operational record, which retains one estimate per storm-time; at both sampled generation transitions it reads newer generations higher. Using these pairs to audit invariance criteria, we find that common proxies need not track the measured target: 
    
[^303]: 广义正交Procrustes问题最小二乘估计量的不确定性量化

    Uncertainty Quantification of Least Squares Estimator for Generalized Orthogonal Procrustes Problems

    [https://arxiv.org/abs/2612.00054](https://arxiv.org/abs/2612.00054)

    本文针对广义正交Procrustes问题的全局最小二乘估计量建立了严格的不确定性量化理论，克服了二阶解析展开缺失的障碍，为置信区域构建和估计量可靠性评估提供了理论保证。

    

    广义正交Procrustes问题（GOPP）旨在恢复能够最佳对齐多个点云的刚性变换，在三维几何、计算机视觉和生物医学领域有着广泛的应用。尽管该问题十分重要，但由于其非凸的正交性约束，求解颇具挑战性。幸运的是，广义幂法（GPM）已被证明非常有效，在合理条件下理论上可保证收敛到全局最小二乘（LS）估计量。然而，该全局LS估计量的统计推断在很大程度上仍是一个悬而未决的问题。具体而言，由于缺乏精确的二阶解析展开，无法实现严格的不确定性量化（UQ），而UQ对于构建置信区域和评估估计量可靠性至关重要。尽管近期针对正交群同步问题开发的不确定性量化框架提供了潜在范式，但其通用性严重不足，往往无法适……（摘要在此处截断）

    arXiv:2612.00054v1 Announce Type: cross  Abstract: The generalized orthogonal Procrustes problem (GOPP) aims to recover rigid transformations that best align multiple point clouds and has broad applications in 3D geometry, computer vision, and biomedicine. Despite its importance, the problem is challenging due to the nonconvex orthogonality constraints. Fortunately, the generalized power method (GPM) has proven highly effective, theoretically guaranteed to converge to the global least squares (LS) estimator under reasonable conditions. Yet, the statistical inference of this global LS estimator remains largely an open problem. Specifically, the absence of an exact second-order analytic expansion prevents rigorous uncertainty quantification (UQ), which is vital for constructing confidence regions and evaluating estimator reliability. While recent UQ frameworks developed for orthogonal group synchronization offer a potential paradigm, they severely lack universality, often failing to acco
    
[^304]: 我们应该标注哪些洪水？面向数据高效洪水制图的环境感知事件选择方法

    Which Floods Should We Label? Environment-Aware Event Selection for Data-Efficient Flood Mapping

    [https://arxiv.org/abs/2612.00052](https://arxiv.org/abs/2612.00052)

    该论文提出一种环境感知的洪水事件选择方法，在标注前利用可计算的环境描述符并通过核心集覆盖度挑选需要标注的洪水事件，从而在有限标注预算下显著提升跨事件洪水制图的精度（水体 IoU 较大陆分层基线提升 0.047）。

    

    专家洪水标注通常是一次只针对一场灾难委托制作，因此选择标注哪些事件是一项上游的数据整理决策。我们使用 Sen1Floods11 的 11 个手工标注事件，采用固定的分割协议和留一事件评估方法，首先测得了一个较大的跨事件迁移差距（0.198 的水体 IoU），并表明剩余变化中的大部分由目标事件本身的内在难度所决定，这为任何选择规则所能达到的效果设定了上限。在该上限之内，我们利用可在标注前计算的环境描述符来表示每个候选事件，并通过核心集覆盖度来选择子集。在紧张的标注预算下，该方法改善了成本-精度前沿：相比大陆分层策略提升 0.047 的水体 IoU，11 个留出事件中有 10 个得到改进（置换检验 p = 0.032）。通过训练所有可能的双事件子集，我们发现该基线表现较弱：它在所有事件对中仅处于第 17 百分位，而我们的选择规则则落在……之间（原文在此处截断）。

    arXiv:2612.00052v1 Announce Type: cross  Abstract: Expert flood labels are commissioned one disaster at a time, so the choice of which events to annotate is an upstream data-curation decision. Using the 11 hand-labeled events of Sen1Floods11 with a fixed segmentation protocol and leave-one-event-out evaluation, we first measure a large cross-event transfer gap of 0.198 water IoU and show that most of the remaining variation is set by intrinsic target-event difficulty, which bounds what any selection rule can achieve. Within that bound, we represent each candidate event by environmental descriptors computable before annotation and select subsets by core-set coverage. At tight budgets this improves the cost-accuracy frontier: +0.047 water IoU over continental stratification, 10 of 11 held-out events improved (permutation p = 0.032). Training every possible two-event subset shows that this baseline is weak: it falls at the 17th percentile of all pairs, while our selection rules fall betwe
    
[^305]: PatientSpace：一种用于建模神经退行性疾病异质性的多模态图结构潜在表示框架

    PatientSpace: A multimodal graph-based latent representation framework for modeling neurodegenerative disease heterogeneity

    [https://arxiv.org/abs/2612.00036](https://arxiv.org/abs/2612.00036)

    该论文提出了PatientSpace框架，通过结构化变分自编码器整合T1加权MRI与FDG-PET多模态神经影像特征，在受年龄、诊断和一致性正则化约束的潜在空间中构建可解释的患者图，从而建模阿尔茨海默病和额颞叶痴呆等神经退行性疾病的生物学与临床异质性。

    

    诸如阿尔茨海默病（AD）和额颞叶痴呆（FTD）等神经退行性疾病表现出显著的生物学和临床异质性，这给诊断、亚型刻画以及疾病进展预测带来了挑战。我们提出了PatientSpace，这是一个多模态图结构潜在表示框架，旨在利用T1加权MRI和FDG-PET对神经退行性疾病的异质性进行建模。PatientSpace构建于结构化变分自编码器之上，该编码器在整合多模态神经影像特征的同时，将患者组织在一个受年龄、诊断以及鼓励神经影像表型相似性的一致性正则化项约束的潜在空间中。这一设计使得能够构建一个可解释的患者图，其中邻域关系反映生物学相似性。应用于认知正常个体、AD患者和FTD患者队列时，PatientSpace揭示了多（原文摘要在此处截断）

    arXiv:2612.00036v1 Announce Type: new  Abstract: Neurodegenerative diseases such as Alzheimer's disease (AD) and frontotemporal dementia (FTD) exhibit substantial biological and clinical heterogeneity, complicating diagnosis, subtype characterization, and prediction of disease progression.   We introduce PatientSpace, a multimodal graph-based latent representation framework designed to model neurodegenerative disease heterogeneity using T1-weighted MRI and FDG-PET. PatientSpace is built upon a structured variational autoencoder that integrates multimodal neuroimaging features while organizing patients within a latent space constrained by age, diagnosis, and a consistency regularization term encouraging similarity between neuroimaging phenotypes. This design enables the construction of an interpretable patient graph in which neighborhood relationships reflect biological similarity.   Applied to cohorts of cognitively normal individuals, AD, and FTD patients, PatientSpace revealed multip
    
[^306]: 从内在证据到行为承诺：具身技能选择研究

    From Internal Evidence to Behavioral Commitment in Embodied Skill Selection

    [https://arxiv.org/abs/2612.00018](https://arxiv.org/abs/2612.00018)

    本研究发现在具身任务的技能选择中，模型内部隐藏状态中已线性可解码出正确技能（64%–86%），但行为层面的选择平均仅 43% 正确，且激活引导等方法收效甚微，揭示了内在证据与行为承诺之间的差距。

    

    Agent Skills 在加载任何具体流程之前，会为每个技能展示一个名称和一段简短描述，而智能体仅凭这些元数据来选择技能。在本研究中，我们考察了技能选择在何处失败。在三个视觉语言模型和两个基于具身任务的技能库上，选择器平均仅有 43% 的任务能选中正确技能。错误选择可能源于选择器误解了任务，也可能源于它误读了技能库，而这两种失败需要不同的补救方法。为探究二者，我们首先在技能名称被写出之前探测隐藏状态，发现有 64% 到 86% 的任务其正确技能可被线性解码。因此，即使选择器输出了错误的名称，与任务相关的信息仍然可用。随后我们测试了对比激活引导，其平均仅将选择准确率提升 1.6 个百分点。接下来，我们在保持任务不变的情况下对技能库进行编辑……（原文摘要在此处截断）

    arXiv:2612.00018v1 Announce Type: new  Abstract: Agent Skills expose a name and a short description for every skill before any procedure is loaded, and an agent selects a skill from this metadata alone. In this study, we examine where skill selection fails. Across three vision language models and two skill libraries grounded in embodied tasks, selectors choose the correct skill for only 43% of the tasks on average. A wrong selection may arise because the selector misunderstands the task or because it misreads the skill library, and the two failures call for different remedies. To investigate them, we first probe the hidden states before the skill name is written and find the correct skill linearly decodable for 64% to 86% of tasks. Task-relevant information thus remains available even when the selector produces a wrong name. We then test contrastive activation steering, which improves selection accuracy by only 1.6 points on average. Next, we edit the skill library while holding the ta
    
[^307]: 当道路ID无法迁移时：跨城市的道路集合自适应轨迹恢复

    When Road IDs Do Not Transfer: Road-Set-Adaptive Trajectory Recovery Across Cities

    [https://arxiv.org/abs/2612.00012](https://arxiv.org/abs/2612.00012)

    Roamer提出无ID的道路评分机制，通过共享编码器从道路属性、几何与转向连通性中学习道路表示，实现了跨城市直接的道路级轨迹恢复，摆脱了对城市特定道路ID和额外地图匹配步骤的依赖。

    

    道路级轨迹恢复旨在从稀疏GPS观测中重建车辆经过的道路段，为基于位置的Web服务提供支持。当目标路网没有可复用的道路ID，且其属性和空间布局与源城市不同时，跨城市恢复仍然充满挑战。现有方法存在两个局限：道路级迁移模型依赖于城市特定的道路ID和输出层，无法直接在新路网上复用；而可迁移的基于坐标的模型则需要单独的地图匹配阶段来获得道路级轨迹，从而引入额外的匹配误差。我们提出了Roamer，一个用于直接跨城市道路级轨迹恢复的道路集合自适应框架。Roamer采用一种无ID的道路评分机制，利用共享编码器从道路属性、几何形状以及带有转向标注的连通性对道路进行编码，使得在不同道路集合上进行道路恢复无需重新（原文摘要在此处截断）。

    arXiv:2612.00012v1 Announce Type: new  Abstract: Road-level trajectory recovery reconstructs traversed road segments from sparse GPS observations, supporting location-based Web services. Cross-city recovery remains challenging when the target road network has no reusable road IDs and its attributes and spatial layout differ from those of the source city. Existing approaches face two limitations: road-level transfer models rely on city-specific road IDs and output layers that cannot be directly reused on a new network, whereas transferable coordinate-based models require a separate map-matching stage to obtain road-level trajectories, introducing additional matching errors. We propose Roamer, a road-set-adaptive framework for direct cross-city road-level trajectory recovery. Roamer employs an ID-free road-scoring mechanism that encodes roads from their attributes, geometry, and turn-annotated connectivity using a shared encoder, enabling road recovery over different road sets without re
    
[^308]: 基于控制屏障函数与强化学习的安全多智能体航天器对接

    Safe Multi-Agent Spacecraft Docking with Control Barrier Functions and Reinforcement Learning

    [https://arxiv.org/abs/2612.00011](https://arxiv.org/abs/2612.00011)

    本文提出将控制屏障函数与通信受限的多智能体强化学习（MAPPO）相结合，在六自由度多航天器对接任务中实现安全约束下的分散式策略学习与部署。

    

    采用集中训练与分散执行（CTDE）架构的多智能体强化学习（MARL）可以综合出适合星载执行的分散式策略。我们研究控制屏障函数（CBFs）能否在训练和部署阶段与通信受限的MARL结合使用，以在保持学习策略性能的同时保障安全性。本文利用Clohessy-Wiltshire相对轨道动力学方程和四元数姿态运动学，开发了一个六自由度（6-DOF）多智能体对接环境。我们考虑了一个概念验证性方案：九个6U立方星大小的追踪航天器必须同时对接到一个平面目标上，该目标的对接端口间隔1.1米。这项工作将单智能体近端策略优化（PPO）对接扩展到多智能体场景，使用带完整姿态运动的Multi-Agent PPO（MAPPO）。每个智能体学习到的策略仅观测其自身状态……

    arXiv:2612.00011v1 Announce Type: new  Abstract: Multi-agent reinforcement learning (MARL) with centralised training and decentralised execution (CTDE) can synthesise decentralised policies feasible for on-board execution. We investigate whether control barrier functions (CBFs) can be used with communication-constrained MARL during training and deployment to enforce safety while preserving the performance of the learned policies. A six-degree-of-freedom (6-DOF) multi-agent docking environment is developed using the Clohessy-Wiltshire relative-orbit dynamics equations and quaternion attitude kinematics. A proof-of-concept formulation is considered, where nine 6U CubeSat-sized chasers must simultaneously dock at a planar-faced target whose docking ports are spaced 1.1 m apart. The work extends single-agent Proximal Policy Optimisation (PPO) docking to the multi-agent setting using Multi-Agent PPO (MAPPO) with full attitude motion. Each agent's learned policy observes only its own state a
    
[^309]: 评估Mars 2.0在火星古代与现代气候中的表现：插值、外推与再分析

    Evaluating Mars 2.0 Across Past and Present Climates: Interpolation, Extrapolation, and Reanalysis

    [https://arxiv.org/abs/2612.00007](https://arxiv.org/abs/2612.00007)

    本研究评估了深度学习大气仿真器Mars 2.0在火星古代与现代气候中的泛化能力，发现它不仅在训练域内表现与气候模型相当，还能在黄赤交角驱动的不同气候状态间进行插值和外推，并通过在再分析数据上微调成功迁移到现代火星气候。

    

    深度学习行星大气仿真器通常在与训练条件相似的情况下进行评估，但它们对不同气候状态的泛化能力在很大程度上未经测试。早期火星提供了一个有用的测试案例，因为其黄赤交角变化了数十度，产生了不同的气候状态，这些气候状态可以通过全球气候模型（GCM）复现。我们评估了Mars 2.0——一个基于HEALPix U-Net的通用行星气候模型早期火星配置的替代模型——在四种测试场景下的表现：域内测试、对 withheld 黄赤交角进行插值、超出训练范围的外推，以及通过在OpenMARS再分析数据上微调来迁移到现代火星。在域内测试中，自回归滚动预测误差与GCM自身的内部变率水平相当，同时该模型在跨不同黄赤交角驱动的气候状态进行插值和外推时也表现出良好的泛化能力，并能再现地表温度的季节性阻尼现象

    arXiv:2612.00007v1 Announce Type: new  Abstract: Deep-learning emulators of planetary atmospheres are usually evaluated under conditions similar to those used for training, but their generalization to different climate regimes is largely untested. Early Mars provides a useful test case, as its obliquity varied by tens of degrees and produced distinct climate regimes that can be reproduced with a global climate model. We evaluate Mars 2.0, a HEALPix U-Net surrogate of the Generic Planetary Climate Model in an early-Mars configuration, under four test cases: in-domain, interpolation to a withheld obliquity, extrapolation beyond the training range, and transfer to present-day Mars by fine-tuning on the OpenMARS reanalysis. In-domain, autoregressive rollout error is comparable to the GCM's own internal-variability level, while the model also generalizes well when interpolating and extrapolating across different obliquity-driven climate regimes, with surface-temperature seasonal damping eme
    
[^310]: 基于勒贝格积分的形状向量描述子及其在GPS拒止无人机定位中的应用

    Lebesgue Integral-based Shape Vector Descriptors with Applications to GPS-Denied UAV Localization

    [https://arxiv.org/abs/2612.00006](https://arxiv.org/abs/2612.00006)

    本文提出了一种基于勒贝格积分的形状向量描述子用于GPS拒止环境下的无人机地图定位，并严格证明了该描述子的下半连续性、连续性、局部Lipschitz连续性和 $L^p$ 界等理论性质。

    

    摘要：无GPS条件下基于地图的无人机定位方法是将机载视角计算的描述子与参考地图中的描述子进行比较。设 $\Omega,\mathcal{O}\subset\mathbb{R}^d$ 为有界集合，分别表示环境和障碍物。在点 $x^*\in\Omega\setminus\mathcal{O}$ 处，我们定义了形状向量 $W(x^*)$，其分量是从 $x^*$ 可见的、$x^*$ 邻域固定划分的各部分上权重函数的勒贝格积分。在两个假设条件下——连续可观测性以及可见集在对称差测度意义下的局部Lipschitz连续性——我们证明了映射 $x^*\mapsto W(x^*)$ 是下半连续的、连续的和局部Lipschitz的，并给出了 $L^p$ 界。当 $\Omega$ 和 $\mathcal{O}$ 是多边形的有限并集时（即建筑物地图的情形），这两个假设在 $\Omega\setminus\mathcal{O}$ 的每一点均成立。我们还证明了细化划分可使单元格平均……（摘要截断）

    arXiv:2612.00006v1 Announce Type: cross  Abstract: Map-based localization of a UAV without GPS compares a descriptor computed from the onboard view with the descriptors of a reference map. Let $\Omega,\mathcal{O}\subset\mathbb{R}^d$ be bounded sets, the environment and the obstacles. At a point $x^*\in\Omega\setminus\mathcal{O}$ we define a shape vector $W(x^*)$ whose components are Lebesgue integrals of a weight function over the parts of a fixed partition of a neighborhood of $x^*$ that are visible from $x^*$. Under two hypotheses, continuous observability and local Lipschitz continuity of the visible set in the symmetric-difference measure, we prove that $x^*\mapsto W(x^*)$ is lower semicontinuous, continuous and locally Lipschitz, and we give $L^p$ bounds. Both hypotheses hold at every point of $\Omega\setminus\mathcal{O}$ when $\Omega$ and $\mathcal{O}$ are finite unions of polygons, which is the case for building maps. We also prove that refining the partition makes the cell-aver
    
[^311]: SURMA-Flow：结合雨量站与卫星引导的深度学习校正流降雨先验模型，用于孟加拉国5公里分辨率日尺度降雨分析

    SURMA-Flow: A Deep Learning Rectified-Flow Rainfall Prior with Gauge and Satellite Guidance for 5-km Daily Analysis over Bangladesh

    [https://arxiv.org/abs/2612.00005](https://arxiv.org/abs/2612.00005)

    SURMA-Flow通过将深度学习校正流降雨先验与观测同化解耦，在采样过程中以雨量站和卫星数据的联合似然进行引导，生成了孟加拉国地区高分辨率的日降雨量集合分析，显著提升了概率预报技巧。

    

    孟加拉国的日降雨量分析必须协调粗分辨率的雨量站分析、卫星反演数据以及两个分布不均的国家雨量站网络。SURMA-Flow（基于校正流的分数引导统一降雨建模与同化）将学习到的降雨先验与观测同化分离开来。该先验是一个条件校正流U-Net，以CPC降水、ERA5大气状态、地形和季节为条件，在1981-2018年的CHIRPS场数据上训练。在分析阶段，模型权重被冻结，每个采样步骤都受到孟加拉国气象局（BMD）和孟加拉国水利发展局（BWDB）雨量站观测以及0.4度分辨率IMERG区域均值的联合似然的引导，在0.05度网格上生成30个成员的集合预报。我们在132个未参与同化的雨量站（共29,401个站点日）上，对2021-2024年湿季489个日期的完整生成测试档案进行了评估。同化使公平连续分级概率评分从8.77降至6……（原文摘要到此截断）

    arXiv:2612.00005v1 Announce Type: new  Abstract: Daily rainfall analyses for Bangladesh must reconcile coarse gauge analyses, satellite retrievals and two uneven national gauge networks. SURMA-Flow (Score-guided Unified Rainfall Modeling and Assimilation with Rectified Flow) separates a learned rainfall prior from observation assimilation. The prior is a conditional rectified-flow U-Net trained on 1981-2018 CHIRPS fields given CPC precipitation, ERA5 atmospheric state, terrain and season. At analysis time the weights are frozen and each sampling step is nudged by a joint likelihood of Bangladesh Meteorological Department (BMD) and Bangladesh Water Development Board (BWDB) gauges and 0.4-degree IMERG area means, producing 30-member ensembles on a 0.05-degree grid. We evaluate the whole generated test archive, 489 dates in the 2021-2024 wet seasons, at 132 gauges withheld from assimilation (29,401 station-days). Assimilation reduces fair continuous ranked probability score from 8.77 to 6
    
[^312]: 稀疏自编码器在染色质基础模型中发现因果性的、谱系特异性的上下文特征

    Sparse Autoencoders Find Causal, Lineage-Specific Context Features in Chromatin Foundation Models

    [https://arxiv.org/abs/2612.00003](https://arxiv.org/abs/2612.00003)

    该研究首次将稀疏自编码器与因果干预方法应用于表观基因组学基础模型EpiBERT，证明其内部编码了体外与体内染色质上下文的生物学区分，并识别出具有因果效应的谱系特异性上下文特征。

    

    稀疏自编码器（SAE）已在语言模型可解释性方面产生了重要洞见，但其在基于科学数据训练的Transformer上的实用性仍未被充分探索。我们将“SAE加因果干预”工具包扩展到表观基因组学基础模型EpiBERT，并探究其内部是否编码了一个具有生物学意义的对比：体外（细胞系）与体内（原代组织）的染色质上下文。我们在跨越血液、肝脏和淋巴谱系的六个匹配的ATAC-seq条件下，训练了带有BatchTopK激活的逐层稀疏自编码器，并引入上下文散度得分（Context Divergence Score）——一种可适用于任何被探测的Transformer的对比t统计量——来识别上下文特异性特征，随后通过因果消融、线性上下文操控以及三层生物学注释（ChromHMM、HOMER、GO:BP）对这些特征进行验证。我们发现了一种按深度分层的上下文表示：上下文特异性特征从早期（层）到……增长了3.8倍（摘要在此处截断）。

    arXiv:2612.00003v1 Announce Type: new  Abstract: Sparse autoencoders (SAEs) have produced important insights in language model interpretability, but their utility on transformers trained on scientific data remains underexplored. We extend the SAE-plus-causal-intervention toolkit to an epigenomics foundation model, EpiBERT, and ask whether it internally encodes a biologically meaningful contrast: in vitro (cell line) vs. in vivo (primary tissue) chromatin context. We train layer-wise Sparse Autoencoders with BatchTopK activations across six matched ATAC-seq conditions spanning blood, liver, and lymph lineages, introduce the Context Divergence Score---a contrastive $t$-statistic applicable to any probed transformer---to identify context-specific features, and validate them through causal ablation, linear context-steering, and three-level biological annotation (ChromHMM, HOMER, GO:BP). We find a depth-stratified context representation: context-specific features grow 3.8-fold from early to
    
[^313]: Slate-ANN：一种用于磁盘支持近似最近邻搜索的可扩展局部性感知遍历引擎

    Slate-ANN: A Scalable Locality-Aware Traversal Engine for Disk-Backed Approximate Nearest Neighbor Search

    [https://arxiv.org/abs/2612.00002](https://arxiv.org/abs/2612.00002)

    Slate-ANN 是一个用 Rust 从零实现的磁盘支持近似最近邻搜索引擎，通过顺序块布局、电梯式 I/O 调度、图感知重标记、紧凑磁盘向量表示（float16/int8）和乘积量化获取门控等存储感知的查询执行设计，显著减少昂贵的存储访问开销。

    

    近似最近邻（ANN）搜索是检索增强生成、推荐系统和语义搜索的核心组件。广泛使用的基于图的方法（如 HNSW）在索引和向量驻留内存时能够实现高召回率和低延迟，但其内存需求可能限制其在大规模场景以及资源受限设备上的部署。此外，传统的图搜索在优化遍历效率时并未显式考虑异构存储访问成本，而当向量存储在二级存储上时，这种成本可能成为延迟的主要来源。我们提出了 Slate-ANN，一个用 Rust 从零开始实现的、围绕存储感知查询执行而设计的磁盘支持 ANN 引擎。Slate-ANN 结合了顺序块布局、电梯式 I/O 调度器、图感知重标记、窄的磁盘向量表示（float16 和 int8）以及乘积量化获取门控，以减少昂贵的存储访问，同时保持（原文在此处被截断）……

    arXiv:2612.00002v1 Announce Type: new  Abstract: Approximate nearest-neighbor (ANN) search is a core component of retrieval-augmented generation, recommendation, and semantic search. Widely used graph-based methods such as HNSW achieve high recall and low latency when indexes and vectors reside in memory, but their memory requirements can limit deployment at large scale and on resource-constrained devices. Moreover, conventional graph search optimizes traversal efficiency without explicitly accounting for heterogeneous storage-access costs, which can dominate latency when vectors are stored on secondary storage.   We present Slate-ANN, a disk-backed ANN engine implemented from scratch in Rust and designed around storage-aware query execution. Slate-ANN combines a sequential block layout, an elevator-style I/O scheduler, graph-aware relabeling, narrow on-disk vector representations (float16 and int8), and a product-quantization fetch gate to reduce expensive storage accesses while prese
    
[^314]: 训练一次，迁移到哪？更好的对齐并不意味着更好的探针迁移

    Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer

    [https://arxiv.org/abs/2611.41870](https://arxiv.org/abs/2611.41870)

    仅需600句无标注文本的正交旋转，在一个大语言模型上训练的线性探针即可低成本迁移到其他模型（保留95%-99%性能），其中零超参数的均值偏移探针迁移效果最佳，但更好的模型对齐并不意味着更好的探针迁移。

    

    在大语言模型激活上的线性探针是用于安全性、真实性和提示注入检测的廉价监控手段，但通常在模型更换时需要重新训练。我们探讨在一个模型上训练的只读探针能否通过无标注文本迁移到另一个模型。在来自四个家族（Qwen、Gemma、Llama 3.1、OLMo 3）的六个模型（30个有向模型对）上，通过600句SQuAD文本的正交Procrustes旋转映射的探针，在输入属性任务（hh-rlhf、XSTest、MATH-500）上保留了95%-99%的匹配原生高于随机水平的AUROC，并且可以折叠为单个点积运算，不占用任何额外显存。迁移在行为谄媚（反偏差下降反映的是标签分歧）、4K间接注入和自适应规避等任务上有所下降。有两个发现尤为突出：第一，零超参数的均值偏移探针在全部四个机制类任务上迁移效果最好，并匹配或超越了源模型交叉验证的L2逻辑回归；第二，更好的模型对齐并不……（摘要在此处截断，结合标题应为：更好的对齐并不意味着更好的探针迁移）

    arXiv:2611.41870v1 Announce Type: cross  Abstract: Linear probes on large language model activations are cheap monitors for safety, truthfulness, and prompt injection, but normally require retraining when models change. We ask whether a read-only probe trained on one model can transfer to another from unlabeled text. Across six models from four families (Qwen, Gemma, Llama 3.1, OLMo 3; 30 directed pairs), probes mapped via a 600-sentence SQuAD Orthogonal Procrustes rotation retain 95%-99% of matched native above-chance AUROC on input-property tasks (hh-rlhf, XSTest, MATH-500) and fold into a single dot product with zero extra VRAM. Transfer degrades on behavioral sycophancy (where counter-bias drops reflect label disagreement), 4K indirect injection, and adaptive evasion. Two findings stand out. First, a zero-hyperparameter mean-shift (difference-of-means) probe transferred best on all four mechanism tasks and matched or beat source-CV L2-logistic regression. Second, better alignment d
    
[^315]: 基于亚指数LWE的Junta与决策树学习的困难性

    Hardness of Learning Juntas and Decision Trees from Subexponential LWE

    [https://arxiv.org/abs/2611.41514](https://arxiv.org/abs/2611.41514)

    该论文在LWE的定量困难性假设下证明了junta函数与决策树的多项式时间不可学习性（即便允许非正规学习器），从而首次给出亚对数junta和亚多项式规模决策树的计算困难性，并在强弱两种LWE假设下提供了定量下界。

    

    我们在对带误差学习（LWE）的定量困难性假设下，证明了学习junta函数与决策树的时间下界。这些下界在分布无关的可实现PAC模型中成立，即使对非正规学习器也适用。假设对某个固定常数β∈(1/2,1)，维度为n的LWE不存在具有常数优势的2^{O(n^β)}时间区分器，我们证明：对于κ(N)=Ω((log N)^{1/β−1}(log log N)^2)，N个变量上的κ(N)-junta函数以及至多含2^{κ(N)}个叶节点的决策树均不能在多项式时间内被学习。这给出了亚对数junta与亚多项式规模决策树的困难性。若将LWE假设加强为排除2^{o(n)}时间区分器，则阈值可降至κ(N)=ω(log log N · log log log N)。此外，我们在两种假设下均得到了定量的下界。特别地，在更强的假设下，我们排除了N^{o(log N/…}（注：原文摘要在此处截断）

    arXiv:2611.41514v1 Announce Type: new  Abstract: We prove time lower bounds for learning juntas and decision trees under quantitative hardness assumptions on learning with errors (LWE). Our bounds hold in the distribution-free realizable PAC model, even for improper learners. Assuming that, for some fixed $\beta\in(1/2,1)$, LWE in dimension $n$ has no $2^{O(n^\beta)}$-time distinguisher with constant advantage, we prove that for $\kappa(N)=\Omega((\log N)^{1/\beta-1}\,(\log\log N)^2)$, neither $\kappa(N)$-juntas on $N$ variables nor decision trees with at most $2^{\kappa(N)}$ leaves are polynomial-time learnable. This gives hardness for sublogarithmic juntas and subpolynomial-size decision trees. Strengthening the LWE assumption to exclude $2^{o(n)}$-time distinguishers lowers the threshold to $\kappa(N)=\omega(\log\log N\,\log\log\log N)$.   Moreover, we obtain quantitative lower bounds under both assumptions. In particular, under our stronger assumption, we rule out $N^{o(\log N/(\lo
    
[^316]: OpenQlaw-v2：面向二维量子材料分析的统一智能体式AI助手

    OpenQlaw-v2: A Unified Agentic AI Assistant for Analysis of 2D Quantum Materials

    [https://arxiv.org/abs/2611.41425](https://arxiv.org/abs/2611.41425)

    OpenQlaw-v2将具备物理感知的多模态模型从材料分析专家升级为核心推理智能体，通过适配器开关机制在单一模型检查点上统一任务推理与图像分析两种模式，仅需一次模型部署即可实现对二维量子材料的交互式分析与校准测量。

    

    对二维（2D）量子材料的交互式检查需要在连续的请求中进行可视化表征与推理。现有的OpenQlaw工作流使用一个通用智能体来协调一个独立的材料分析专家，因此需要部署两个模型。在这项工作中，我们提出了OpenQlaw-v2，一个统一的智能体式人工智能（AI）助手，它将一个具备物理感知能力的多模态模型从材料分析专家扩展为核心推理智能体。我们利用由可执行检查任务生成的工具使用对话来调整其语言组件。同一个模型检查点以两种模式运行：启用适配器时执行任务推理，禁用适配器时使用原始模型进行图像分析。针对图像的记录会在多次请求之间保留观察结果和校准信息，从而支持确定性计数、排序、经过校准的边界框测量以及视觉标注。我们比较……（原文摘要在此处截断）

    arXiv:2611.41425v1 Announce Type: new  Abstract: Interactive inspection of two-dimensional (2D) quantum materials requires visual characterization and reasoning over successive requests. The existing OpenQlaw workflow uses a general-purpose agent to coordinate a separate material-analysis expert, requiring two model deployments. In this work, we introduce OpenQlaw-v2, a unified agentic artificial intelligence (AI) assistant that extends a physics-aware multimodal model from a material-analysis expert to the central reasoning agent. We adapt its language component using tool-use conversations generated from executable inspection tasks. The same checkpoint operates in two modes. Task reasoning is performed with the adapter enabled, while image analysis uses the original model with the adapter disabled. Image-specific records retain observations and calibration across requests, supporting deterministic counting, ranking, calibrated bounding-box measurement and visual annotation. We compar
    
[^317]: CodingDINO：学习用智能体强化学习将所见之物表示为代码

    CodingDINO: Learning to Represent What We See as Code with Agentic Reinforcement Learning

    [https://arxiv.org/abs/2611.40817](https://arxiv.org/abs/2611.40817)

    提出CodingDINO，一个统一的智能体强化学习框架，以观察-渲染一致性为通用学习原则，将2D/3D图像和视频重建为可执行代码，从而学习内部视觉表示，使LLM能够直接检查、推理和编辑这些组合式表示。

    

    表示至关重要。前沿大语言模型（LLM）日益通过编写和执行代码来解决复杂任务，这引出了一个问题：视觉输入如何能以同样的媒介来表示。将图像和视频重建为可执行程序，能够使外观、几何和时间动态显式化，产生LLM可以直接检查、推理和编辑的组合式表示。现有的视觉到代码方法主要强调单次生成或推理时的精炼，在利用视觉反馈与从视觉反馈中学习之间留下了空白。我们提出CodingDINO，这是一个统一的智能体强化学习（RL）框架，用于通过基于代码的重建来学习内部视觉表示。受DINO启发，我们的方法将观察-渲染一致性作为跨越2D和3D图像以及视频的通用学习原则。一个统一的执行框架可执行并渲染SVG、HTML、Three.js、Blender和动画程序……（原文摘要在此处截断）

    arXiv:2611.40817v1 Announce Type: cross  Abstract: Representations matter. Frontier LLMs increasingly solve complex tasks by writing and executing code, raising the question of how visual inputs can be represented in the same medium. Reconstructing images and videos as executable programs makes appearance, geometry, and temporal dynamics explicit, yielding compositional representations that LLMs can directly inspect, reason over, and edit. Existing vision-to-code methods largely emphasize single-pass generation or inference-time refinement, leaving a gap between using visual feedback and learning from it. We introduce CodingDINO, a unified agentic reinforcement learning (RL) framework for learning internal visual representations through code-based reconstruction. Inspired by DINO, our approach uses observation-to-render consistency as a general learning principle across 2D and 3D images and videos. A unified harness executes and renders SVG, HTML, Three.js, Blender, and animation progr
    
[^318]: ZoomLynx：学会聚焦于真正重要的地方

    ZoomLynx: Learning to Zoom In on What Matters

    [https://arxiv.org/abs/2611.40816](https://arxiv.org/abs/2611.40816)

    ZoomLynx是一个视觉推理智能体，通过单一缩放工具围绕“何时检查、放大何处、何时停止”这三个显式决策来组织证据获取，使推理引导观察、观察驱动决策，从而以更低推理成本实现高效的高分辨率视觉推理。

    

    主动推理至关重要。高分辨率视觉任务要求模型寻找局部证据，并根据所观察到的内容调整下一步行动。然而，基础视觉语言模型可能会反复进行无信息量的缩放调用，既不纠正定位错误，也无法识别何时停止。现有方法通过多轮搜索、区域细化和反馈验证来弥补定位错误，但这增加了推理成本。因此，有效的视觉推理需要一个结构化的观察过程：由推理引导证据获取，再由实际观察结果塑造后续决策。我们提出了ZoomLynx，一个以猞猁的敏锐视力与敏捷身手命名的视觉推理智能体。借助单一的缩放工具，ZoomLynx将证据获取过程组织为三个明确的决策：何时检查、放大何处以及何时停止。为了监督这些决策，我们开发了一个数据管道，将真实的工具交互转换为结构化的监督信号（原文在此处截断）。

    arXiv:2611.40816v1 Announce Type: cross  Abstract: Active reasoning matters. High-resolution visual tasks require models to seek local evidence and adapt their next move to what they observe. Yet base vision-language models may repeat uninformative zoom calls without correcting localization or recognizing when to stop. Existing approaches compensate for localization errors through multi-round search, region refinement, and feedback verification, increasing inference cost. Effective visual reasoning therefore calls for a structured observation process in which reasoning guides evidence acquisition and actual observations shape subsequent decisions. We introduce ZoomLynx, a visual reasoning agent named for the lynx's keen sight and agility. Using a single zoom tool, ZoomLynx organizes evidence acquisition around three explicit decisions: When to inspect, Where to zoom, and when to Stop. To supervise these decisions, we develop a data pipeline that converts real tool interactions into str
    
[^319]: AA-OCTSeg：一种解剖感知的跨设备光学相干断层扫描分割框架

    AA-OCTSeg: An Anatomy-Aware Framework for Cross-Device Optical Coherence Tomography Segmentation

    [https://arxiv.org/abs/2611.40119](https://arxiv.org/abs/2611.40119)

    该论文提出开源解剖感知框架AA-OCTSeg，通过解剖感知数据增强与扰动、半监督交叉教学及Viterbi解码融合，实现跨设备的OCT视网膜层分割，并在MICCAI 2026领域自适应挑战赛中排名第一。

    

    光学相干断层扫描（OCT）中的视网膜层分割对于眼部解剖结构和疾病的定量评估至关重要，但在不同成像设备和复杂视网膜解剖结构下仍然具有挑战性。我们开发了AA-OCTSeg（Anatomy-Aware OCT Segmentation，解剖感知OCT分割），这是一个用于跨设备2D OCT分割的开源框架。AA-OCTSeg引入解剖感知数据增强来建模视网膜形态的变化，并采用解剖感知扰动来模拟局部信号退化。半监督交叉教学策略使基于SAM的网络和U-Net能够从AI-READI、JHU HC-MS、Duke DME和OCT5k数据集的有标注和无标注OCT扫描中学习。在推理阶段，通过Viterbi解码对预测进行融合与细化，以强制执行视网膜层的解剖排序。AA-OCTSeg在MICCAI 2026 OCT分割领域自适应挑战赛中排名第一，在隐藏测试集上获得了0.8068的分数。

    arXiv:2611.40119v1 Announce Type: cross  Abstract: Retinal layer segmentation in optical coherence tomography (OCT) is essential for quantitative assessment of ocular anatomy and disease but remains challenging across imaging devices and complex retinal anatomies. We developed AA-OCTSeg (Anatomy-Aware OCT Segmentation), an open-source framework for cross-device 2D OCT segmentation. AA-OCTSeg incorporates anatomy-aware augmentations to model variations in retinal morphology and anatomy-aware perturbations to simulate local signal degradation. A semi-supervised cross-teaching strategy enables a SAM-based network and a U-Net to learn from labeled and unlabeled OCT scans from the AI-READI, JHU HC-MS, Duke DME, and OCT5k datasets. At inference, predictions are fused and refined using Viterbi decoding to enforce anatomical ordering of retinal layers. AA-OCTSeg ranked first in the MICCAI 2026 Domain Adaptation for OCT Segmentation Challenge, achieving a score of 0.8068 on the hidden test set.
    
[^320]: MaRFlow：用于流匹配语音增强的观测中介与递归乘法-加法速度分解

    MaRFlow: Observation-Mediated and Recursive Multiplicative--Additive Velocity Factorization for Flow-Matching Speech Enhancement

    [https://arxiv.org/abs/2611.39824](https://arxiv.org/abs/2611.39824)

    MaRFlow提出了一种乘法-加法速度分解框架，通过观测中介和递归两种恢复机制，在保持原始条件概率路径不变的前提下仅增加258个参数，即可实现高质量的流匹配语音增强。

    

    条件流匹配（CFM）模型通过学习到的谱速度场来进行语音增强，该速度场通常由神经网络直接预测。我们提出了MaRFlow，一个乘法-加法速度分解框架，它在压缩的复数谱坐标中将瞬时速度场表示为依赖于参考信号的复数调制加上一个加性校正。我们开发了观测中介恢复（MaRFlow-O），它对固定的带噪观测进行调制；以及递归恢复（MaRFlow-R），它对包含先前加性更新的演化状态进行调制。我们为O推导了正则化的终端位移预言目标，为R推导了局部瞬时速度预言目标；两者都保留了原始的条件概率路径和不受约束的总体最优聚合速度，相比FlowSE仅增加了258个参数。在匹配训练和五次神经函数评估（NFEs）条件下，O和局部监督的R分别达到了2.62/17.85和2.59/17.84的P…（摘要在此处截断）

    arXiv:2611.39824v1 Announce Type: cross  Abstract: Conditional flow matching (CFM) models speech enhancement via a learned spectral velocity field, usually predicted directly by a neural network. We introduce MaRFlow, a multiplicative-additive velocity factorization framework expressing the instantaneous field in compressed complex spectral coordinates as a reference-dependent complex modulation plus an additive correction. We develop observation-mediated restoration (MaRFlow-O), which modulates the fixed noisy observation, and recursive restoration (MaRFlow-R), which modulates the evolving state including previous additive updates. We derive a regularized terminal-displacement oracle for O and a local instantaneous-velocity oracle for R; both preserve the original conditional probability path and unrestricted population-optimal aggregate velocity, adding only 258 parameters over FlowSE. With matched training and five NFEs, O and locally supervised R achieve 2.62/17.85 and 2.59/17.84 P
    
[^321]: DFTNet：面向通用且可泛化时间序列预测的深度傅里叶分词与路由码本

    DFTNet: Deep Fourier Tokenization and Routing Codebook for Universal and Generalizable Time Series Forecasting

    [https://arxiv.org/abs/2611.39783](https://arxiv.org/abs/2611.39783)

    该论文提出DFTNet两阶段预测模型，通过带正交性和一致性约束的深度傅里叶分词模块与路由码本机制，解决了向量量化方法码本利用率低和时间分解不足的问题，实现了跨多领域的通用且可泛化的时间序列预测。

    

    通用且可泛化的时间序列预测已成为日益重要的目标，因为现实世界的应用往往涉及具有不同时间特性和数据分布的多样化领域。为了应对这一挑战，向量量化（VQ）等方法在受限的潜在空间中学习紧凑的离散表示。然而，现有的基于VQ的方法仍然存在码本利用率有限以及缺乏有效时间分解的问题，这阻碍了它们在复杂多领域场景中的泛化能力。为了解决这些问题，本文提出了DFTNet，一种新颖的两阶段时间序列预测模型。该模型通过两项核心创新实现了跨多个领域的通用预测和有效泛化：首先，为了提取独立且信息丰富的深度基，引入了具有正交性和一致性约束的深度傅里叶分词（DFT）模块；其次……（摘要内容在此处被截断）

    arXiv:2611.39783v1 Announce Type: new  Abstract: Universal and generalizable time series forecasting has become an increasingly important goal, as real-world applications often involve diverse domains with varying temporal characteristics and data distributions. To address this challenge, methods such as vector quantization (VQ) learn compact, discrete representations within a constrained latent space. However, existing VQ-based methods still suffer from limited codebook utilization and a lack of effective temporal decomposition, which hinder their generalization in complex multi-domain scenarios. To address these problems, this paper proposes DFTNet, a novel two-stage time series forecasting model. This model achieves universal forecasting and effective generalization across multiple domains through two core innovations: first, to extract independent and informative deep bases, a Deep Fourier Tokenization (DFT) module is introduced with orthogonality and consistency constraints; secon
    
[^322]: CFA：利用无内容锚点缓解RL后训练中的遗忘问题

    CFA: Mitigating Forgetting in RL Post-Training with Content-Free Anchors

    [https://arxiv.org/abs/2611.39202](https://arxiv.org/abs/2611.39202)

    提出无内容锚点（CFA）方法，证明使用与任务内容无关的均匀随机token作为锚点即可有效缓解RL后训练引发的灾难性遗忘，并通过最差-k曲线首次揭示了单域RL后训练可导致保留能力最高达67%的隐性崩溃。

    

    RL后训练的部署基于这样一个假设：它几乎不会遗忘未被训练的能力。我们证明这一假设是不完整的：在Qwen3-VL的2B、4B和8B三个规模上，单域RL后训练会悄无声息地使保留能力崩溃，最差十分位的下降高达-67%，而套件整体平均值之所以保持平稳，仅仅是因为同一次运行中无关的基准测试有所提升。我们引入最差-k曲线来暴露这种尾部现象。现有的每一种防御方法——参数重要性惩罚、重放、向参考模型的KL散度约束——都假设用于约束模型的锚点集必须代表被保护的真实能力。以这种方式保护少数几个预期领域成本高昂；而以这种方式保护通用能力则不可行，因为这需要在本质上锚定模型的整个预训练分布。我们发现这一假设并非关键所在：由均匀随机token构成、与任何任务内容无关的锚点即可有效实现保护（摘要在此处截断）。

    arXiv:2611.39202v1 Announce Type: new  Abstract: RL post-training is deployed under the assumption that it forgets little of what it was not trained on. We show this is incomplete: across Qwen3-VL at 2B, 4B, and 8B scale, single-domain RL post-training silently collapses held-out capability, with worst-decile drops up to -67% hidden behind suite-wide averages that stay flat only because unrelated benchmarks improve on the same run. We introduce the worst-k curve to expose this tail. Every existing defense, parameter-importance penalties, replay, KL toward a reference, assumes the anchor set used to constrain the model must represent the real capabilities being protected. Protecting a handful of anticipated domains this way is expensive; protecting general capability this way is infeasible, since it requires anchoring on essentially the model's entire pretraining distribution. We find this assumption is not load-bearing: anchors made of uniformly random tokens, with no connection to any
    
[^323]: MA-Means：基于弹性多候选收缩、逐坐标过松弛与零误差核外绕行的有界内存 k-均值算法

    MA-Means: Bounded-Memory $k$-Means via Elastic Multi-Candidate Contraction, Coordinate-Wise Over-Relaxation, and Zero-Error Out-of-Core Bypass

    [https://arxiv.org/abs/2611.39057](https://arxiv.org/abs/2611.39057)

    MA-Means 通过弹性多候选收缩、逐坐标 Aitken 过松弛与零误差核外绕行，以与数据规模无关的 O(1) 内存（0.1–51 MB）实现大规模 k-means 聚类，既能跨越局部极小势垒又能保护稀有簇模式。

    

    大规模 k-means 面临内存-收敛三难困境：全批量 Lloyd 算法每步需要 O(nKD) 的开销且易陷入局部极小；无内存的 EMA 求解器（如 Sculley 的 MBKM、Meta FAIR 的 e-means）借助标量计数在均匀嵌入数据上以极低的成本达到 25 轮 Lloyd 的效果，但无法跨越上坡势垒、在质量门控复活机制下会摧毁稀有模式、且不做核外过滤；而陈旧性方法则需维护无界的 Θ(n) 表。MA-Means 将 EMA 缩放定律从凸单轨迹更新进一步推广，在融合的 Triton BF16 + C++17 流水线上保持与 n 无关的 O(1) 统计状态（n 从 1e4 到 1e10 时仅占 0.1–51 MB），它统一了以下几点： 一种弹性的 K→K'→K 候选池，能够跨越非单调势垒，并通过 Benzecri Ward 合并与 O(K) 失真感知复活机制实现收缩； 逐坐标的 Aitken 过松弛（w>1），证明了固定盆地线性 EMA 调度的 O(1/(T²ρ_min)) 最优性，同时可一步消除移动边界偏差。

    arXiv:2611.39057v1 Announce Type: new  Abstract: Large-scale k-means faces a memory-convergence trilemma: full-batch Lloyd needs O(nKD) per step and traps in local minima; memoryless EMA solvers (Sculley's MBKM, Meta FAIR's e-means) match 25-epoch Lloyd at a fraction of the cost on uniform embeddings using scalar counts, but cannot cross uphill barriers, destroy rare modes under mass-gated revival, and do no out-of-core filtering; staleness methods hold an unbounded Theta(n) table. Extending the EMA scaling law beyond convex single-trajectory updates, MA-Means holds O(1)-in-n statistics (0.1-51 MB for n=1e4 to 1e10) on a fused Triton BF16 + C++17 pipeline, uniting (i) an elastic K->K'->K candidate pool that spans non-monotone barriers and contracts via Benzecri Ward merging plus O(K) distortion-aware revival; (ii) coordinate-wise Aitken over-relaxation (w>1), proving the O(1/(T^2 rho_min)) optimality of fixed-basin linear EMA schedules yet eliminating moving-boundary bias in one step; 
    
[^324]: 成功率并非模型属性：用于VLA评估的受控诊断方法

    Success Rates Are Not Model Properties: Controlled Diagnostics for VLA Evaluation

    [https://arxiv.org/abs/2611.38676](https://arxiv.org/abs/2611.38676)

    该研究通过受控诊断证明，基准成功率并非VLA模型的内在属性——改变测试的初始状态、指令内容和执行区间这三个评测条件，会使不同模型的成功率产生巨大且不一致的变化。

    

    在标准操作基准测试上的成功率是比较视觉-语言-动作（VLA）模型的主要证据。但成功率并不是模型属性：它是在由基准测试或随模型一同发布的配置所固定的条件下测得的。我们证明，在保持模型不变的情况下改变其中三个条件，会使某些模型的成功率大幅变化，而对另一些模型影响甚微。这三个条件是：(1) 测试哪些初始状态；(2) 模型接收到的指令内容；(3) 模型在两次观测之间执行多少个预测动作（即执行区间）。(1) 关于初始状态：X-VLA和π₀.₅在相同执行区间下，在LIBERO-Object的标准初始状态上均达到约98%的成功率，但在这些状态之外的其他物体放置位置上，成功率分别仅为22.1%和89.5%，而另一个VLA模型在这些位置上却能取得很高的成功率。在对π₀.₅进行任务特定微调后，其在相同放置位置上的成功率……（原文摘要在此处截断）

    arXiv:2611.38676v1 Announce Type: cross  Abstract: Success rates on standard manipulation benchmarks are the primary evidence for comparing vision-language-action (VLA) models. But a success rate is not a model property: it is measured under conditions fixed by the benchmark or by the configuration distributed with the model. We show that three of these conditions, changed with the model fixed, move success by amounts that are large for some models and small for others. The three are (1) which initial states are tested, (2) what instruction the model receives, and (3) how many predicted actions it executes between observations (the execution horizon). (1) For initial states, X-VLA and $\pi_{0.5}$ both succeed on about 98% of LIBERO-Object's standard initial states at the same execution horizon, but on 22.1% and 89.5% of placements outside these states on which a separate VLA model succeeds at a high rate. After task-specific fine-tuning of $\pi_{0.5}$, success on the same placements fa
    
[^325]: 使用智能体合成快速且准确的即时响应DRAM延迟模型

    Synthesizing Fast and Accurate Immediate-Response DRAM Latency Models with Agents

    [https://arxiv.org/abs/2611.38375](https://arxiv.org/abs/2611.38375)

    该论文提出一种基于LLM智能体的自动化方法，通过围绕Ramulator 2和ChampSim构建的迭代评估框架，让智能体自主合成兼具速度、准确性和白盒可解释性的即时响应DRAM延迟模型，克服了传统简化公式模型的精度局限。

    

    周期级DRAM模拟器虽然准确，但速度慢且难以集成到快速、并行的模拟器中，后者采用即时响应模型，在请求被接纳时一次性预测其延迟。现有的即时响应模型依赖于简化公式，抽象掉了行缓冲区局部性、请求重排序和写回排空等机制，而手动设计跨DRAM标准的精确模型十分费时费力。我们的目标是建立一种智能体方法，让大语言模型（LLM）智能体自主合成快速、准确且白盒（可读、可解释）的即时响应DRAM模型。我们围绕Ramulator 2和ChampSim构建了一个测试框架，智能体在其中迭代地提出模型，以周期级模拟作为基准，从核心周期数和每请求延迟两方面进行评估，借助请求追踪和合成流量诊断错误并不断改进。我们使用四个LLM进行了十轮迭代的模型合成。在24个测试工作负载上，Opus 5.5（最……（摘要此处被截断）

    arXiv:2611.38375v1 Announce Type: cross  Abstract: Cycle-level DRAM simulators are accurate but slow and hard to integrate into fast, parallel simulators, which instead use immediate-response models predicting each request's latency once at admission. Existing immediate-response models rely on simplified formulas that abstract away row-buffer locality, request reordering, and write draining, and manually designing accurate models across DRAM standards is laborious.   Our goal is an agentic methodology where large language model (LLM) agents autonomously synthesize fast, accurate, white-box (readable and explainable) immediate-response DRAM models. We build a harness around Ramulator 2 and ChampSim where an agent iteratively proposes a model, evaluates it against a cycle-level oracle on core-cycle count and per-request latency, diagnoses errors with request traces and synthetic traffic, and refines it.   We run ten-iteration synthesis with four LLMs. On 24 test workloads, Opus 5.5 (most
    
[^326]: 基于熵触发KV刷新的稀疏注意力

    Sparse Attention with Entropy-Triggered KV Refresh

    [https://arxiv.org/abs/2611.38285](https://arxiv.org/abs/2611.38285)

    提出SparseRepairer方法，利用稀疏下一词元熵作为触发信号执行KV刷新（通过全注意力重新计算并替换缓存的KV状态），从而修复高熵步骤中由稀疏解码累积错误导致的性能退化。

    

    稀疏注意力降低了使用全注意力训练的语言模型每步解码的成本。然而，它可能会延长生成序列并降低准确率，额外的生成词元抵消了每步节省的成本。我们发现，稀疏注意力的错误在下一词元全注意力熵较高的步骤中危害最大：仅在这些步骤应用稀疏注意力，其准确率下降远比在相同数量的随机步骤中应用稀疏注意力更为严重。我们进一步发现，在这些高熵步骤中，大部分性能下降源于早期稀疏解码过程中累积到键值（KV）缓存中的错误，因此即使在这些步骤对整个缓存进行注意力计算，仍会导致性能下降。基于这些发现，我们提出了SparseRepairer，该方法利用稀疏下一词元熵来触发KV刷新——一种全注意力计算，重新计算并替换缓存的KV状态，从而产生稠密的下一词元分布

    arXiv:2611.38285v1 Announce Type: new  Abstract: Sparse attention reduces the per-step decoding cost of language models trained with full attention. However, it can lengthen generations and lower accuracy, offsetting the per-step savings with additional tokens. We find that sparse-attention errors are most detrimental at steps where the full-attention next-token entropy is high: applying sparse attention only at these steps degrades accuracy far more than applying it at an equal number of random steps. We further find that at these high-entropy steps, most of the degradation stems from errors accumulated into the key-value (KV) cache during earlier sparse decoding, so even attending to the entire cache at such steps results in performance degradation. Motivated by these findings, we propose SparseRepairer, a method which uses sparse next-token entropy to trigger a KV refresh - a full-attention pass that recomputes and replaces the cached KV states to yield the dense next-token distribu
    
[^327]: NL2Repo-Pro：逐特性基准测试多语言生产级库开发

    NL2Repo-Pro: Benchmarking Multilingual Production-Scale Library Development Feature by Feature

    [https://arxiv.org/abs/2611.38050](https://arxiv.org/abs/2611.38050)

    NL2Repo-Pro提出了一个包含150个任务的新基准，要求编程智能体依据按依赖层次组织的自然语言文档，从零构建横跨五种语言、约7.4万行代码的生产级库，并用原始仓库的测试逐特性评估交付质量。

    

    编程智能体已经从编写单个函数，发展到解决真实仓库中的问题，最近更是发展到根据自然语言需求构建完整的仓库。当这些仓库的规模达到生产级库的大小时，基准测试面临两个挑战：如何指定相互依赖的需求，以及如何衡量交付成果中有多少部分真正可用——对整个任务作单一判定会遗漏这一点，而测试通过率又可能夸大它。我们提出了NL2Repo-Pro，一个包含150个任务的基准测试，这些任务基于真实的库构建，库的中位数代码量为7.4万行，涵盖五种编程语言和14种项目类型。每个任务通过一份概述文档和每个特性的规格说明来定义一个库，其中概述文档按依赖层次组织库的各项特性。智能体需要根据这些文档从零开始构建库，过程中不允许访问网络，也无法看到原始仓库的测试代码。随后，这些测试将用于对交付成果进行评分。

    arXiv:2611.38050v1 Announce Type: cross  Abstract: Coding agents have progressed from writing single functions to resolving issues in real repositories and, most recently, to building entire repositories from natural-language requirements. As these repositories grow to the size of a production library, benchmarks face two challenges: specifying requirements that depend on one another, and measuring how much of a delivery works, which a whole-task verdict misses and a test pass rate can overstate. We present NL2Repo-Pro, a benchmark of 150 tasks built from real libraries with a median of 74 thousand lines of code, spanning five programming languages and 14 project types. Each task specifies a library through an overview document, which arranges its features in dependency layers, and a specification for each feature. From these documents, the agent builds the library from scratch, without network access and without seeing the original repository's tests. These tests then grade the delive
    
[^328]: 机器学习中的不确定性：神经网络不确定性量化的简明入门

    Uncertainty in Machine Learning: A Gente Introduction to Uncertainty Quantification for Neural Networks

    [https://arxiv.org/abs/2611.37960](https://arxiv.org/abs/2611.37960)

    这是一套面向人工智能本科课程的讲义，系统介绍了机器学习中的不确定性量化，强调模型应在正确预测的同时估计置信度，以便人类区分可靠预测与随机猜测。

    

    arXiv:2611.37960v1 公告类型：新论文 摘要：机器学习中的不确定性这一主题同时涉及统计学与机器学习两个领域。统计学是关于数据和不确定性的艺术，而机器学习是构建从数据中学习并试图做出正确预测的模型的科学。两者的结合便是机器学习中的不确定性，其目标是在做出正确预测的同时估计预测的误差。机器学习中的不确定性对社会具有重要意义，随着大型语言模型、视觉语言模型以及其他类型的机器学习模型被应用于影响人类的各种任务中，任何模型都必须对其预测结果估计置信度，从而让人类能够判断模型是在随机猜测还是在做出真实的预测。这些是“机器学习中的不确定性”课程的讲义，专为伯努利研究所人工智能学士学位课程设计而编写。

    arXiv:2611.37960v1 Announce Type: new  Abstract: The topic of uncertainty in machine learning intersects both statistics and machine learning. Statistics is the art of data and uncertainty, while machine learning is the science of building models that learn from data and attempt to make correct predictions. The combination of both is uncertainty in machine learning, where the aim is to jointly make correct predictions and estimate their error. Uncertainty in machine learning is very relevant to society, with the rise of Large Language Models, Vision Language Models, and other types of machine learning models being used in tasks that affect humans, it is imperative for any model to estimate a confidence in its prediction, so humans are communicated if the model is making a random guess or a truthful prediction.   These are the Lecture Notes for the course "Uncertainty in Machine Learning", designed for the Bachelor programme in Artificial Intelligence, at the Bernoulli Institute, Facult
    
[^329]: TabDivER：一种面向表格基础模型的多样性增强检索框架

    TabDivER: A Diversity-Enhanced Retrieval Framework for Tabular Foundation Models

    [https://arxiv.org/abs/2611.37302](https://arxiv.org/abs/2611.37302)

    提出了TabDivER框架，通过多样性增强的检索策略，解决现有表格基础模型在上下文学习中检索增强范式信息冗余、非检索范式语义噪声的两难问题。

    

    表格数据是世界上最普遍的信息来源之一，涵盖广泛的领域。其固有的异质性使得跨表格泛化成为一个根本性瓶颈，严重阻碍了表格基础模型的发展。近年来，上下文学习（ICL）已成为表格基础模型的一种有前景的解决方案，它利用少量上下文样本促进跨表格推理。现有的基于上下文学习的表格基础模型通常遵循两种不同的实现范式：检索增强模型和非检索模型。然而，这两种范式都存在极其严重的固有局限性：检索增强模型过度依赖于高度同质化的上下文，而非检索模型则不加区分地处理全部上下文。因此，推理过程要么陷入信息冗余，要么受到语义噪声的纠缠。上下文学习的整体性能因此受到显著影响。

    arXiv:2611.37302v1 Announce Type: new  Abstract: Tabular data is one of the most ubiquitous sources of information worldwide, spanning a broad spectrum of domains. The inherent heterogeneity makes generalizing across tables a fundamental bottleneck that has significantly hindered the development of Tabular Foundation Models (TFMs). Recently, in-context learning (ICL) has emerged as a promising solution for TFMs, leveraging a small set of contextual samples to facilitate cross-table inference. Existing ICL-based TFMs generally follow two distinct implementation paradigms: retrieval-augmented models and non-retrieval models. However, both paradigms suffer from extremely severe inherent limitations: retrieval-augmented models become overly reliant on highly homogeneous contexts, while non-retrieval models process the full context indiscriminately. Consequently, the inference pipeline becomes entangled with either informational redundancy or semantic noise. The overall performance of ICL-b
    
[^330]: 更少融合，同样动作：重新审视基于混合Transformer的机器人策略模型中的冗余连接

    Less Fusion, Same Action: Revisiting Redundant Connectivity in Mixture-of-Transformer based Robot Policy Models

    [https://arxiv.org/abs/2611.37247](https://arxiv.org/abs/2611.37247)

    该研究发现混合Transformer机器人策略中的密集专家连接存在大量冗余，可以在微调时将其剪枝并集中到网络早期层，从而在几乎不损失下游性能的情况下实现更高效的策略。

    

    混合Transformer（Mixture-of-Transformers, MoT）机器人策略通常在整个网络深度上保持密集的专家连接，然而目前尚不清楚这些连接中有多少对于下游适配是真正必要的。我们通过在微调过程中对预训练的MoT策略进行稀疏化，在多种架构和机器人操作基准上对专家连接的冗余性开展了系统的实证研究。我们发现，相当大一部分密集的专家连接可以在基本保持下游性能的情况下被移除，并且在相同预算下不同的稀疏掩码能够取得相似的结果，这表明没有任何特定的专家连接子集是不可或缺的。受这种灵活性的启发，我们引入了一种结构化剪枝模式，将跨专家连接集中在网络的早期层。以前半段融合（early-half fusion）作为代表性配置，这种设计保持了相当的下游任务表现……（摘要原文在此处截断）

    arXiv:2611.37247v1 Announce Type: cross  Abstract: Mixture-of-Transformers (MoT) robot policies typically maintain dense expert connectivity across network depth, yet it remains unclear how much of this connectivity is actually necessary for downstream adaptation. We conduct a systematic empirical study of expert connectivity redundancy by sparsifying pretrained MoT policies during fine-tuning across multiple architectures and robot manipulation benchmarks. We find that substantial portions of dense expert connectivity can be removed while largely preserving downstream performance, and that different sparse masks with matched budgets achieve similar results, suggesting that no particular subset of expert connections is uniquely indispensable. Motivated by this flexibility, we introduce a structured pruning pattern that concentrates cross-expert connectivity in the early layers of the network. Using early-half fusion as a representative configuration, this design maintains comparable ta
    
[^331]: 循环语言模型迈向单次循环推理

    Towards One-Loop Inference for Looped Language Models

    [https://arxiv.org/abs/2611.37142](https://arxiv.org/abs/2611.37142)

    提出一种轻量级预测器范式，利用首次循环的输出估计后期隐状态，使循环语言模型仅需保留一至两次原生循环即可接近完整多循环的精度，同时实现最高约五倍的GPU前向推理加速。

    

    循环语言模型通过反复更新隐状态来精炼预测结果，但串行循环使推理成本高昂。能否用远少于原有次数的循环恢复多次循环的效果？我们提出一种范式：由轻量级预测器利用首次原生循环的输出来估计最终状态以实现直接读出，或估计倒数第二个状态以进行最后一次原生循环，从而提升与完整循环输出的一致性。我们给出了重构后期状态的条件，以及何时使用最后一次原生循环的判据。在 Looped GPT-BERT 上，仅保留首次和最后一次循环即降低了 WikiText-2 的损失，与原来的十二次循环相比获得约五倍的 GPU 前向加速。在四种架构上，最多两次原生循环即可在全部 12 种设置中将准确率控制在三循环基准的三个百分点以内，并且在文本续写任务中保留最后一次循环时可获得 1.34–1.50 倍的 GPU 前向加速。在一个合成任务上

    arXiv:2611.37142v1 Announce Type: cross  Abstract: Looped language models refine predictions through repeated hidden-state updates, but serial loops make inference costly. Can the effect of many loops be recovered with far fewer? We propose a paradigm in which a lightweight predictor uses the first native loop's output to estimate the final state for direct readout or the penultimate state for a final native loop to improve agreement with full-loop outputs. We provide conditions for reconstructing late states and a criterion for when to use the final native loop. On Looped GPT-BERT, keeping only the first and final loops lowers WikiText-2 loss and yields roughly a fivefold GPU forward speedup over the original twelve loops. Across four architectures, at most two native loops bring accuracy within three percentage points of the three-loop baseline in all 12 settings, with a $1.34$--$1.50\times$ GPU forward speedup on text continuation when the final loop is retained. On a synthetic task
    
[^332]: FedRCA：面向异构秩联邦LoRA的秩共轭适配方法

    FedRCA: Rank-Conjugate Adaptation for Heterogeneous-Rank Federated LoRA

    [https://arxiv.org/abs/2611.37101](https://arxiv.org/abs/2611.37101)

    提出FedRCA秩共轭适配协议，利用固定谱原子库提供确定性嵌套坐标，在异构秩联邦LoRA微调中恢复客户端间共同的函数空间起点，解决了不同秩导致的起始函数不一致和参数更新失控问题。

    

    联邦低秩适配使大模型能够在不共享私有数据或不传输完整模型更新的情况下进行实际可行的微调。在真实部署中，客户端可能被分配不同的LoRA秩，但现有的异构秩方法大多将这种差异仅仅视为张量形状问题。它们基于特定秩的投影或重构会悄然破坏联邦平均的一个前提：客户端在每一轮都应从相同的有效函数出发。相反，不同的秩可能导致不同的起始函数和不可比较的适配坐标，将秩带来的伪影纠缠在一起，进而导致参数更新失去控制。为此，我们提出FedRCA，一种秩共轭适配协议，它在保留每个客户端所分配秩的同时，恢复了共同的函数空间原点。固定的谱原子库为异构客户端提供了确定性的嵌套坐标。对于每个客户端，我们初始化秩特定的（此处摘要原文截断）

    arXiv:2611.37101v1 Announce Type: new  Abstract: Federated low-rank adaptation enables practical fine-tuning of large models without sharing private data or communicating full model updates. In real deployments, clients may be assigned different LoRA ranks, but existing heterogeneous-rank methods largely treat this variation as a tensor-shape problem. Their rank-specific projections or reconstructions can quietly break a premise of federated averaging: clients should begin each round from the same effective function. Different ranks may instead induce different starting functions and incomparable adaptation coordinates, entangling rank artifacts and leading to uncontrolled parameter updates. We therefore propose FedRCA, a rank-conjugate adaptation protocol that restores a common function-space origin while preserving each client's assigned rank. A fixed spectral atom bank provides deterministic nested coordinates for heterogeneous clients. {For each client, we initialize the rank-speci
    
[^333]: Iris 内容守护：大规模对话审查

    Iris Content Guard: Conversation Review at Scale

    [https://arxiv.org/abs/2611.36611](https://arxiv.org/abs/2611.36611)

    Iris Content Guard（ICG）是一个通过剪枝混合专家大模型并用教师模型蒸馏的软目标微调而成的开放权重安全分类器，可在单次前向传播中对14个危害类别输出连续评分，且在ISE基准上的F1超过所有七个开源对比模型。

    

    审查用户与AI助手之间记录对话的团队，需要一个既能捕获违规内容、又不会让审查者被海量安全内容淹没的分类器，同时其成本必须足够低，才能覆盖大规模日志。我们推出了 Iris Content Guard（ICG），一个开放权重的安全分类器，它能在单次前向传播中对用户请求和助手响应在14个危害类别上进行评分，不读取任何政策提示词，也不生成任何文本。我们通过将一个内部混合专家语言模型剪枝至18层（总参数量28.7B，每个token激活3.2B参数），并在标注对话以及从更大的教师模型蒸馏出的软目标上进行微调，从而构建了ICG。由于ICG输出的是连续分数而非书面判定，团队可以自行设定阈值来匹配各自的误报预算。在我们的 Iris 安全评估（ISE）基准上，ICG 取得的 F1 分数高于我们测试的全部七个开放安全防护模型和通用模型……

    arXiv:2611.36611v1 Announce Type: cross  Abstract: Teams that review logged conversations between users and AI assistants need a classifier that catches policy violations without flooding reviewers with safe content, at a cost low enough to run over large volumes of logs. We introduce Iris Content Guard (ICG), an open-weight safety classifier that scores user requests and assistant responses across 14 harm categories in a single forward pass, reading no policy prompt and generating no text. We built ICG by pruning an in-house mixture-of-experts language model to 18 layers (28.7B total parameters, 3.2B active per token) and fine-tuning it on labeled conversations and soft targets distilled from a larger teacher model. Because ICG outputs continuous scores rather than written verdicts, teams can set a threshold to match their false-positive budget. On our Iris Safety Evaluations (ISE) benchmark, ICG achieves higher F1 than all seven open safeguard and general-purpose models we tested, re
    
[^334]: 超越解耦决策：车辆路径问题列生成中标签扩展与列选择的联合学习

    Beyond Decoupled Decisions: Jointly Learning Label Extension and Column Selection in Column Generation for Vehicle Routing

    [https://arxiv.org/abs/2611.36229](https://arxiv.org/abs/2611.36229)

    该论文提出Coupled-CG框架，将列生成中的标签扩展排序与列选择建模为共享马尔可夫决策过程中的两个顺序决策进行联合学习，通过具有阶段特定保守正则化的两阶段离线Q学习从现有CG求解器生成的离线数据中学习，从而提升大规模车辆路径优化的效率。

    

    列生成是一种用于大规模路径优化的强大框架，它通过迭代求解主问题和定价问题来避免穷举枚举。然而，其效率受到两个相互耦合瓶颈的制约：基于标签的定价问题需要耗费大量计算来探索标签并发现许多冗余的候选列，而只有一小部分互补的子集才能真正改善主问题。我们研究了由标签算法求解路径定价子问题的列生成方法，并将标签扩展排序和列选择表述为共享马尔可夫决策过程中的两个顺序决策。我们考虑了一个实际场景，即从丰富的预先收集的CG轨迹中学习，在训练期间无需在线求解CG，使用由现有CG求解器生成的数据。我们提出了Coupled-CG，这是一个具有阶段特定保守正则化的两阶段离线Q学习框架，它将…

    arXiv:2611.36229v1 Announce Type: cross  Abstract: Column generation (CG) is a powerful framework for large-scale routing optimization that avoids exhaustive enumeration by iteratively solving master and pricing problems. However, its efficiency is constrained by two coupled bottlenecks: the labeling-based pricing problem spends substantial computation exploring labels and uncovering many redundant candidate columns, while only a small, complementary subset materially improves the master problem. We study CG with routing pricing subproblems solved by labeling algorithms and formulate label-extension ordering and column selection as two sequential decisions within a shared Markov decision process. We consider a practical setting that learns from rich pre-collected CG trajectories without solving CG online during training, using data generated by existing CG solvers. We propose Coupled-CG, a two-stage offline Q-learning framework with stage-specific conservative regularization that combi
    
[^335]: 对齐而独立：具有形式化保证的多模态表示共享-私有分解

    Aligned, yet distinct: Shared--Private Factorization of Multimodal Representations with Formal Guarantees

    [https://arxiv.org/abs/2611.36054](https://arxiv.org/abs/2611.36054)

    提出FAnchor框架，通过对齐共享表示到算术平均锚点并采用类Matryoshka重建损失，实现具有块可识别性形式化保证的多模态表示共享-私有分解。

    

    将多模态表示分解为共享信息和私有（即模态特有）信息，需要在共享组件中捕获所有且仅有的跨模态不变信息，同时将其余信息保留在私有组件中。我们提出了FAnchor，这是一个端到端框架，通过在预训练嵌入上使用轻量级适配器以及两个互补的目标函数来实现这种分解。首先，AnchorNCE将共享表示对齐到由其算术平均值定义的公共锚点，其计算复杂度随模态数量线性扩展。重要的是，它在形式上保证了共享信息的块可识别性，并允许通过单一超参数对私有信息向共享组件的泄漏进行细粒度控制。其次，私有表示通过类Matryoshka的重建损失进行优化，该损失包含两个部分：一部分优先仅从共享锚点进行重建，另一部分则对重建进行精细化……（摘要截断）

    arXiv:2611.36054v1 Announce Type: new  Abstract: Factorizing multimodal representations into shared and private (i.e., modality-specific) information requires capturing all and only cross-modal invariant information in the shared component, while preserving the remainder in private components. We introduce FAnchor, an end-to-end framework that achieves this factorization using lightweight adapters on pretrained embeddings and two complementary objectives. First, AnchorNCE aligns shared representations to a common anchor defined by their arithmetic mean, scaling linearly with the number of modalities. Importantly, it formally guarantees block-identifiability of the shared information, and allows for a fine-grained control of private-to-shared leakage with a single hyperparameter. Second, the private representations are optimized using a Matryoshka-like reconstruction loss with two terms: one that prioritizes reconstruction from the shared anchor alone, and another that refines the recon
    
[^336]: 面向不规则采样临床与可穿戴时间序列的测量触发通道记忆

    Measurement-Triggered Channel Memories for Irregularly Sampled Clinical and Wearable Time Series

    [https://arxiv.org/abs/2611.36001](https://arxiv.org/abs/2611.36001)

    提出一种将不规则采样时间序列视为测量事件序列的小型模型，通过每通道专属记忆槽（保存精确运行统计与衰减值）、通道内单位阈值比较以及随实际时间间隔驱动的共享时间状态，以仅约6.3万参数在P19脓毒症基准上取得已发表最高AUPRC（63.9）。

    

    不规则采样的多变量时间序列中，每个通道按各自的时间点被记录，而某个通道是否被测量以及何时被测量本身就携带信息。我们提出一个小型模型对这类记录进行分类，它将记录视为一系列测量事件。每个通道拥有一个专属记忆槽，仅在该通道被测量时才写入；该槽保存该通道的精确运行统计量、一个衰减的数值向量以及最后一次测量的时间。在进行任何跨通道混合之前，每个测量值先在其所属通道自身的单位下与学习到的阈值进行比较；同时，一个由衰减和旋转模式构成的共享时间状态会根据两次测量之间实际经过的时间进行传递更新。在P19脓毒症基准的五个标准数据划分上，该模型取得了63.9 ± 3.9的测试AUPRC，是该协议下已发表的最高结果（次优为62.3），AUROC为91.6 ± 2.2，与该协议下已发表的最佳值持平，而模型仅有62,681个参数。

    arXiv:2611.36001v1 Announce Type: new  Abstract: Irregularly sampled multivariate time series record each channel at its own times, and whether and when a channel is measured carries information. We classify such records with a small model that processes the record as a sequence of measurement events. Every channel owns a slot that is written only when that channel is measured; it keeps exact running statistics of the channel, a decaying value vector and the time of its last measurement. Each measurement is compared with learned thresholds in its own channel's units before any cross-channel mixing, and a shared temporal state of decaying and rotating modes is carried over the actual elapsed time between measurements. On the five standard splits of the P19 sepsis benchmark, the model reaches a test AUPRC of 63.9 +/- 3.9, the highest published under this protocol (next: 62.3), and an AUROC of 91.6 +/- 2.2, equal to the best published value under this protocol, with 62,681 parameters trai
    
[^337]: ClockRace：基于寻址时间引用记录的时序图预测

    ClockRace: Temporal Graph Prediction from Addressed Time-Referenced Records

    [https://arxiv.org/abs/2611.35910](https://arxiv.org/abs/2611.35910)

    提出 ClockRace——一种以实体、实体对和关系寻址的稀疏时间引用记录为状态的时序图预测方法，将预测建模为候选节点间的“时钟竞赛”（即对数风险上的 softmax），并在 TGB 与 TGB 2.0 的 14 个数据集上验证了其在链接、异质图和知识图谱任务上的有效性。

    

    时序图基准测试奖励那些能够保留“谁与谁交互、何时交互”的正确证据的模型。我们提出了 ClockRace，这是一族时序图预测器，其状态是一组稀疏记录，这些记录由后续查询所命名的实体、实体对和关系进行寻址。每条记录保存少量数值历史值和一个时间引用。一次交互仅更新它所寻址的记录，而一次查询会将源节点及其候选对象的记录推进到查询时刻。候选特定的原因读取这些记录，一个小的可学习映射将每次读取转化为风险值，预测则被建模为候选之间的竞赛：即某候选的时钟最先触发的概率，也就是对数风险上的 softmax。在链接预测、异质图和知识图谱任务上，训练时按照各基准测试用于采样负样本的规则，从训练数据中抽取每次竞赛的竞争者。在 TGB 和 TGB 2.0 的 14 个数据集上（涵盖节点亲和等任务），……（原摘要在此处截断）

    arXiv:2611.35910v1 Announce Type: new  Abstract: Temporal graph benchmarks reward models that keep the right evidence about who interacted with whom, and when. We present ClockRace, a family of temporal graph predictors whose state is a set of sparse records addressed by the entities, pairs and relations that later queries name. Each record holds a few numerical history values and a time reference. An interaction updates only the records it addresses, and a query brings the records of its source and its candidates to the query time. Candidate-specific causes read these records, a small learned map turns each read into a hazard, and the prediction is the race among the candidates: the probability that a candidate's clock fires first, which is a softmax over log-hazards. On link, heterogeneous and knowledge-graph tasks, training draws each race's competitors from the training data by the rule the benchmark uses to sample its negatives. On 14 datasets of TGB and TGB 2.0, covering node aff
    
[^338]: 哪个信号应该用于选择压缩后的LLM？块替换搜索中恢复前与恢复后选择信号的实证研究

    Which Signal Should Select a Compressed LLM? An Empirical Study of Pre- and Post-Recovery Selection in Block-Replacement Search

    [https://arxiv.org/abs/2611.35558](https://arxiv.org/abs/2611.35558)

    该实证研究发现，块替换压缩搜索所优化的蒸馏目标（平均校准KL）对强候选模型的排序能力不显著优于随机，而在较小模型（1.5B）上越接近任务决策的信号（如恢复前的零样本准确率）排序效果更好，但该规律在较大模型（3B）上并不成立。

    

    大语言模型的块替换压缩方法为每一层蒸馏出更廉价的替代块，搜索使恢复前测得的蒸馏目标最小化的组合，然后通过微调来恢复所选的模型。在同一个块替换候选池和固定的恢复预算内，我们将几种选择信号（在短恢复前后测量）与候选模型在完全恢复后的下游准确率进行了比较。在Qwen2.5-1.5B（全量微调和LoRA）和Qwen2.5-3B（LoRA）上，在三个延迟预算下的九种搜索结构、且任务样本与所有选择过程完全隔离的条件下，搜索所优化的平均校准KL对强候选的排序能力并不显著优于随机。在1.5B模型上，越接近任务决策的信号排序效果越好，且恢复前的零样本准确率已能对候选进行排序；而在3B模型上，恢复前的任何信号都不能……

    arXiv:2611.35558v1 Announce Type: new  Abstract: Block-replacement compression of large language models distils cheaper replacements for every layer, searches for the combination that minimises a distillation objective measured before recovery, and then recovers the chosen model by fine-tuning. Within one pool of block-replacement candidates and a fixed recovery budget, we compare several selection signals, measured before and after a short recovery, with the candidates' downstream accuracy after full recovery. On Qwen2.5-1.5B (full fine-tuning and LoRA) and Qwen2.5-3B (LoRA), with nine kinds of searched structure at three latency budgets and task examples held out from every selection, the mean calibration KL that the search optimises is not significantly better than chance at ordering the strong candidates. On the 1.5B model, signals measured closer to the task decisions rank better, and zero-shot accuracy before recovery already orders the candidates; on the 3B model none of the pre
    
[^339]: 绝对偏差、平方偏差还是似然函数？基于小规模参照集比较基于价值的分类拟合准则

    Absolute or squared shortfalls, or a likelihood? Fitting criteria for value-based sorting compared on small reference sets

    [https://arxiv.org/abs/2611.35049](https://arxiv.org/abs/2611.35049)

    本文比较了UTADIS框架中绝对偏差最小化、平方偏差最小化以及比例优势似然最大化三种拟合准则在基于价值的分类中的表现，发现最小二乘法在小规模参照集上平均比传统UTADIS高出约2.4分。

    

    给定分配到各类别的示例，UTADIS（可加效用判别法）会推导出一个可加价值函数和各截止点，并使总的绝对不足量最小化。我们考虑改为最小化总的平方不足量，或最大化比例优势模型似然，以得到等价的价值函数。无论是UTADIS还是采用平方的方法，都在所有截止点的两侧指定了一个间隔。两者使用相同的调参范围，且截止点随后均可进行调整。另一个变体则在绝对不足量之和上添加岭惩罚。似然法与上述方法仅共享价值函数的形式，因此结果按整体方法进行报告。基于QS大学排名、其他4个已发表实例以及6组模拟数据的实验表明，在QS场景下使用20个参照（5个准则、4个类别）时，最小二乘法平均比UTADIS高2.4分，在某些情况下最高高出约2.8分。

    arXiv:2611.35049v1 Announce Type: new  Abstract: Given examples of assignments to categories, UTADIS (UTilit\'es Additives DIScriminantes) derives an additive value function and cut-off points, minimising total absolute underachievement. We consider instead minimising total squared underachievement, or maximising a proportional odds likelihood, for an equivalent value function. A margin is specified from each side of all cut-off points for both UTADIS and the problem with squares. Both use the same tuning range and may have cut-off points subsequently adjusted. A further variant adds ridge penalties to sums of absolute underachievement. Only the form of the value function is common to the likelihood. Results are therefore reported for the overall method. For QS university rankings, 4 other published examples and 6 sets of simulated data, least squares is on average 2.4 points better than UTADIS using 20 references for QS (5 criteria, 4 categories), and up to about 2.8 points better in 
    
[^340]: 漂移还是未成熟？修正成熟度至关重要，而学习年轻队列自身的时间规律几乎没有帮助

    Drift or Immaturity? Correcting for Maturity Matters, Learning a Young Cohort's Own Timing Rarely Helps

    [https://arxiv.org/abs/2611.34991](https://arxiv.org/abs/2611.34991)

    该论文揭示了标签延迟造成的“未成熟偏差”会被误判为数据漂移，使ADWIN等漂移检测器随数据增多反而更差，并提出按期望成熟度加权队列的修正方法，在成熟度已知时可达到对数因子意义下的极小极大最优。

    

    许多结果（如贷款违约或初创公司退出）需要数年才会显现，因此近期队列的标签是暂定的。由于尚未观测到的结果被计为负例，近期比率看起来偏低，很容易被误认为是数据漂移。我们证明，基于近期与旧数据比较的自适应窗口（Lepski方法）以及以暂定标签为输入的ADWIN漂移检测器，会随着数据增多而变得更差，即使在没有任何变化的情况下也会锁定在最年轻、偏差最大的队列上。按队列的期望成熟度（即已观测结果所占比例）对队列加权可以消除这一失败，并且在成熟度已知的情况下，该方法在对数因子意义下是极小极大最优的。当各队列的结果到达速度不同时，假设单一时间曲线的修正方法（如保险准备金中的链梯法）可能报告出方向完全错误的“变化”。队列自身的时间规律原则上可以从单个快照中识别出来，但不知道它会成倍增加渐近方差（摘要原文在此处截断）。

    arXiv:2611.34991v1 Announce Type: cross  Abstract: Many outcomes, such as loan defaults or startup exits, take years to arrive, so the labels of recent cohorts are provisional. Because outcomes not yet observed count as negatives, recent rates look low and are easily mistaken for drift. We show that adaptive windows that compare recent with older data (Lepski's method) and the ADWIN drift detector, fed provisional labels, get worse with more data, settling on the youngest and most biased cohort even when nothing changes. Weighting cohorts by their expected maturity, the share of outcomes already observed, removes this failure and, with known maturities, is minimax-optimal up to a logarithmic factor. When cohorts differ in how fast outcomes arrive, corrections that assume one timing curve, such as the chain ladder of insurance reserving, can report change in the wrong direction. A cohort's own timing is identified from one snapshot in principle, but not knowing it multiplies the asympto
    
[^341]: 更少参数，更长运行时间：混合量子物理信息神经网络的墙钟时间成本

    Fewer Parameters, Longer Runtimes: The Wall-Clock Cost of Hybrid Quantum Physics-Informed Neural Networks

    [https://arxiv.org/abs/2611.34755](https://arxiv.org/abs/2611.34755)

    混合量子-经典物理信息神经网络（QCPINN）虽然可训练参数更少，但实测显示其运行时间比经典PINN慢10-97倍（即使与规模匹配的经典模型相比也慢9-85倍），表明参数数量并不能反映真实的墙钟时间成本。

    

    尽管混合量子-经典物理信息神经网络（QCPINNs）常因可训练参数少于经典PINNs而被描述为高效，但参数数量并不能衡量墙钟时间（实际运行耗时）成本。为了在一维海水温度扩散基准上考察这一差距，我们在CPU上模拟量子电路，对经典PINN、四种在量子比特数量和电路深度上各不相同的混合配置，以及与混合模型共享经典层的规模匹配经典对照组，分别对PINN所需的四个累积阶段（前向传播、一阶和二阶输入梯度、PDE损失的参数梯度）进行计时。我们发现，混合模型在前向传播上比经典PINN慢14-56倍，在PDE损失参数梯度上慢10-97倍；即使与规模匹配的经典对照组相比，它们仍然慢9-85倍。此外，在所测试的范围内，运行时间随……近似增长（原文摘要在此处截断）。

    arXiv:2611.34755v1 Announce Type: cross  Abstract: While hybrid quantum-classical physics-informed neural networks (QCPINNs) are often described as efficient because they have fewer trainable parameters than classical PINNs, parameter count does not measure wall-clock cost. To examine this gap on a one-dimensional seawater temperature diffusion benchmark, with the quantum circuits simulated on a CPU, we time the four cumulative stages a PINN needs (the forward pass, the first- and second-order input gradients, and the PDE-loss parameter gradient) for a classical PINN, four hybrid configurations that differ in qubit count and circuit depth, and size-matched classical controls that share the hybrids' classical layers. We find that the hybrids are 14-56x slower than the classical PINN for the forward pass and 10-97x slower for the PDE-loss parameter gradient, and even against the size-matched controls, they remain 9-85x slower. Further, over the tested ranges, runtime increased approximat
    
[^342]: 有限真实数据下的激光雷达强度重建：固定轮次训练下的架构基准测试

    LiDAR Intensity Reconstruction with Limited Real Data: An Architecture Benchmark under Fixed-Epoch Training

    [https://arxiv.org/abs/2611.34724](https://arxiv.org/abs/2611.34724)

    该论文在固定20轮训练协议下，对九种神经架构在真实数据稀缺、以物理仿真数据补充的激光雷达强度重建任务上进行了系统基准测试，发现UNet-V2在纯真实数据训练下表现最佳，并量化了不同真实数据比例对重建性能的影响。

    

    基于物理推导的仿真可以补充稀缺的真实世界激光雷达强度测量数据，但其有效性取决于学习架构以及可用的真实训练数据量。我们针对从深度、语义标签、入射角和材料反射率重建激光雷达强度这一任务，对九种神经架构进行了基准测试，使用了真实的SemanticKITTI和合成的VoxelScape距离图像数据。所有模型均遵循固定的20轮（epoch）训练协议；该协议控制的是训练轮数，而非各架构之间的计算成本。我们报告了平均绝对误差（MAE）、均方误差（MSE）、峰值信噪比（PSNR）、结构相似性（SSIM）、推理耗时以及频谱能量一致性。此外，我们使用包含0%、1%、5%、10%、20%、50%或100%真实帧的固定规模训练混合数据，对四种选定的架构进行了评估。在仅使用真实数据训练的情况下，UNet-V2取得了已报告结果中最优的重建性能。

    arXiv:2611.34724v1 Announce Type: cross  Abstract: Physics-derived simulation can supplement scarce real-world LiDAR intensity measurements, but its effectiveness depends on the learning architecture and the amount of real training data available. We benchmark nine neural architectures for LiDAR intensity reconstruction from depth, semantic labels, incidence angle, and material reflectance, using real SemanticKITTI and synthetic VoxelScape range-image data. All models follow a fixed 20-epoch protocol; this controls the number of training passes, not the computational cost across architectures. We report mean absolute error (MAE), mean squared error (MSE), peak signal-to-noise ratio (PSNR), structural similarity (SSIM), inference timing, and spectral-energy agreement. We also evaluate four selected architectures with fixed-size training mixtures containing 0\%, 1\%, 5\%, 10\%, 20\%, 50\%, or 100\% real frames. With real-only training, UNet-V2 achieves the best reported reconstruction me
    
[^343]: 解耦脉冲神经网络中学习与计算的时钟

    Decoupling the clocks of learning and computing in spiking neural networks

    [https://arxiv.org/abs/2611.34381](https://arxiv.org/abs/2611.34381)

    本文提出 ChronoProp 方法，通过解耦学习与计算的时钟，利用神经元在固定时间窗内的脉冲计数和实测输入输出函数来计算权重更新，在图像分类中达到与通过时间反向传播相似的准确率，同时训练时间缩短约3倍、内存占用降低约20倍。

    

    生物智能尽管其组成部件嘈杂且不完美，却能以极低的功耗高效运转，其神经元通过电压尖峰进行通信。类脑计算旨在将这种效率带入真实设备中，这需要为其量身定制的训练方法。训练脉冲神经网络的标准方法——通过时间的反向传播——需要在模拟设备的每一步都计算权重更新，因此高保真或长时间的模拟会使训练成本高昂且不稳定。在这里，我们展示了解耦学习时钟与计算时钟后，脉冲网络能够可靠且高效地学习。我们的方法 ChronoProp 利用每个神经元实测的输入-输出函数，根据其在固定时间窗内的脉冲计数来计算权重更新。与通过时间的反向传播相比，ChronoProp 在图像分类任务中达到了相似的准确率，同时训练时间缩短约3倍，在最细时间步长下内存占用降低约20倍。

    arXiv:2611.34381v1 Announce Type: cross  Abstract: Biological intelligence thrives on minimal power despite its noisy, imperfect components, with neurons that communicate through voltage spikes. Brain-inspired computing seeks to bring such efficiency to real devices, which requires training methods tailored to them. The standard way to train spiking neural networks, backpropagation through time, computes weight updates through every step of a simulated device, so faithful or long simulations can make training costly and unstable. Here we show that spiking networks can learn reliably and efficiently by decoupling the clock of learning from that of computing. Our method, ChronoProp, calculates weight updates from each neuron's spike counts in fixed time bins using its measured input-output function. Compared with backpropagation through time, ChronoProp reaches similar accuracy in image classification, with about 3 times less training time and 20 times less memory at the finest timestep 
    
[^344]: SplatWAM：用于实时3D想象的溅射世界动作模型

    SplatWAM: Splatting World Action Models for Real-Time 3D Imagination

    [https://arxiv.org/abs/2611.33467](https://arxiv.org/abs/2611.33467)

    SplatWAM是一种直接在3D高斯基元上学习动作条件动力学的生成式世界模型，通过分词器与动力学模型实现单次前向传播的3D状态预测，可从任意视角实时渲染，速度比视频世界模型快12倍且精度更高。

    

    世界模型通常在像素空间或潜空间中预测未来观测，这限制了它们直接表示真实3D场景演化的能力。我们提出了SplatWAM（溅射世界动作模型），这是一种生成式世界模型，直接在紧凑的3D高斯基元上学习动作条件下的动力学。分词器SplatWAM-T首先将可变数量的无位姿视角图像编码为固定预算的高斯token。随后，动力学模型SplatWAM-D针对每个动作通过单次前向传播预测未来的高斯状态，并利用对数欧几里得协方差坐标和可微渲染监督来促进在显式3D空间中的学习。每个预测状态都可以从任意视角进行光栅化渲染，从而在结构上保证了跨视角共享的3D表示。在OGBench Scene基准上，SplatWAM渲染新视角的速度比视频世界模型快12倍（在RTX 5090上约为80 FPS），同时PSNR最高提升2.0 dB。我们进一步引入了S……（摘要在此处被截断）

    arXiv:2611.33467v1 Announce Type: cross  Abstract: World models typically predict future observations in pixel or latent space, limiting their ability to directly represent true 3D scene evolution. We present SplatWAM (Splatting World Action Model), a generative world model that learns action-conditioned dynamics directly over compact 3D Gaussian primitives. A tokenizer SplatWAM-T first encodes a variable number of unposed views into a fixed budget of Gaussian tokens. A dynamics model SplatWAM-D then predicts future Gaussian states in a single forward pass per action, using log-Euclidean covariance coordinates and differentiable rendering supervision to facilitate learning in an explicit 3D space. Each predicted state can be rasterized from arbitrary viewpoints, enforcing a shared 3D representation across views by construction. On OGBench Scene, SplatWAM renders novel views 12x faster than video world models (~80 FPS on an RTX 5090) with up to 2.0 dB higher PSNR. We further introduce S
    
[^345]: RetraQ：强化学习中流策略的流形约束Critic引导

    RetraQ: Manifold-Constrained Critic Guidance for Flow Policies in RL

    [https://arxiv.org/abs/2611.32148](https://arxiv.org/abs/2611.32148)

    RetraQ利用预训练流模型编码的几何结构（去噪映射及其雅可比矩阵）来过滤和校正Critic梯度引导，使其近似于向行为流形的切向投影和回缩，从而避免引导过程被Critic外推误差误导，有效改进强化学习中的流匹配策略。

    

    学习到的Critic可以通过将采样动作引导向更高的预测价值来改进预训练的流匹配策略。然而，即使是能很好拟合行为数据的Critic也可能提供误导性的动作梯度。指向数据支持区域之外的梯度分量受行为数据的约束较弱，可能导致引导过程利用Critic的外推误差。我们提出了RetraQ（基于回缩的Q引导），它利用预训练流所编码的几何结构来同时约束Critic引导的方向和终点。对冻结流进行一次速度评估即可定义一个去噪映射。RetraQ用该映射的雅可比矩阵过滤Critic梯度，并应用该映射本身来校正更新后的动作。我们的分析刻画了这些操作何时近似于切向过滤以及向行为流形上的回缩。同一更新机制既可在测试时引导动作，也可为策略训练提供目标。

    arXiv:2611.32148v1 Announce Type: cross  Abstract: A learned critic can improve a pretrained flow-matching policy by steering sampled actions toward higher predicted value. However, even a critic that fits the behavior data well can provide misleading action gradients. Gradient components pointing away from the data-supported region are weakly constrained by behavior data and can lead guidance to exploit critic extrapolation errors. We introduce RetraQ (Retraction-based Q-guidance), which uses geometry encoded by the pretrained flow to constrain both the direction and the destination of critic guidance. A single velocity evaluation of the frozen flow defines a denoising map. RetraQ filters the critic gradient with the map's Jacobian and applies the map itself to correct the updated action. Our analysis characterizes when these operations approximate tangent filtering and retraction onto the behavior manifold. The same update guides actions at test time and provides targets for policy d
    
[^346]: ADE：一种面向潜在世界模型的零训练遗忘方法

    ADE: A Zero-Training Unlearning Method for Latent World Models

    [https://arxiv.org/abs/2611.31998](https://arxiv.org/abs/2611.31998)

    提出零训练闭式遗忘算法ADE，仅利用缓存的预训练统计矩即可从潜在世界模型中精准切除后门触发器与过时物理机制的污染，且无需原始保留数据、不扭曲潜在流形、不损害有效控制响应。

    

    潜在世界模型从离线轨迹中学习紧凑的循环动力学，但已部署的模拟器可能保留后门触发器或来自过时物理机制的陈旧转移。现有的遗忘方法在自回归物理场景中失效：梯度更新会扭曲潜在流形并加剧滚动预测漂移，朴素的输出清零会在触发器出现时抑制有效的控制响应，而单步删除会在循环隐藏状态内部留下损坏。我们提出了分析动力学切除（ADE），这是一种面向潜在世界模型的确定性、零训练的闭式遗忘算法。ADE 仅利用缓存的预训练统计矩，通过单次矩阵降更新恢复保留数据的协方差，无需原始保留数据，并将闭式编辑级联作用于输入瓶颈、隐藏状态和下游头部。将正交切除与白化循环阻尼和均值保持仿射校准相结合，可中和流形外污染（原文在此处截断）。

    arXiv:2611.31998v1 Announce Type: cross  Abstract: Latent world models learn compact recurrent dynamics from offline trajectories, yet deployed simulators can retain backdoor triggers or stale transitions from outdated physical regimes. Existing unlearning methods fail in autoregressive physics: gradient updates distort latent manifolds and compound rollout drift, naive output zeroing suppresses valid control responses on trigger onset, and single-step deletion leaves corruption inside recurrent hidden states. We propose Analytical Dynamics Excision (ADE), a deterministic, zero-training closed-form unlearning algorithm for latent world models. Using only cached pretraining moments, ADE recovers retain covariances via single-pass matrix downdating without raw retain data and cascades closed-form edits across the input bottleneck, hidden states, and downstream heads. Pairing orthogonal excision with whitened recurrent damping and mean-preserving affine calibration neutralizes out-of-mani
    
[^347]: 网络智能体还能被检测到吗？用协同规避手段对机器人防御系统进行压力测试

    Are Web Agents Still Detectable? Stress-Testing Bot Defenses with Coordinated Evasion

    [https://arxiv.org/abs/2611.31962](https://arxiv.org/abs/2611.31962)

    论文提出了DarkAgent自主网络智能体，通过结合隐藏自动化痕迹的Chromium浏览器与联合生成逼真按键事件及时间间隔的类人鼠标键盘模型，实现跨浏览器指纹、自动化控制和交互行为的协同规避，实验表明现有机器人防御系统难以检测此类攻击。

    

    AI网络智能体能够自主浏览网站并完成各类任务。随着其能力和应用的不断扩展，评估机器人防御系统需要开展对抗性压力测试。尽管先前的研究表明现有智能体仍可被检测到，但目前尚不清楚：面对那些在浏览器指纹、自动化控制以及交互行为等多个层面协同规避检测的攻击者时，机器人防御系统的实际效力究竟如何。为了研究这一威胁，我们提出了DarkAgent——一个自主网络智能体，它结合了一个经过改造、可隐藏自动化痕迹的Chromium浏览器分支，以及能够生成类人鼠标和键盘轨迹的生成模型。针对现有键盘模拟器的局限性，我们的键盘模型在可靠重现目标文本的同时，联合生成逼真的按键事件及其时间间隔。已发布的智能体检测器会将我们生成的行为判定为人类，而经过训练的分类器也发现要识别这些行为要困难得多……

    arXiv:2611.31962v1 Announce Type: cross  Abstract: AI web agents can autonomously navigate websites and complete various tasks. As their capabilities and adoption expand, evaluating bot defenses requires adversarial stress tests. Although prior work demonstrates that existing agents can remain detectable, it remains unclear how effective bot defenses are against adversaries that coordinate evasion across browser fingerprints, automation controls, and interaction behavior. To investigate this threat, we introduce DarkAgent, an autonomous web agent that combines a forked Chromium browser that conceals automation artifacts and generative models that produce human-like mouse and keyboard traces. To address the limitations of existing keyboard mimickers, our keyboard model jointly generates realistic key events and their timings while reliably reproducing the target text. Released agent detectors accept our generated behavior as human, and trained classifiers find it substantially harder to
    
[^348]: 超图结构熵增强的层次感知半监督图分类

    Hypergraph Structural Entropy-Enhanced Hierarchy-Aware Semi-Supervised Graph Classification

    [https://arxiv.org/abs/2611.27043](https://arxiv.org/abs/2611.27043)

    提出HypSEE框架，通过构建游走诱导与嵌入衍生超图捕获层次感知的局部和长程高阶关系，并利用超图结构熵引导的层次超图池化方法实现半监督图分类中的层次表示学习。

    

    半监督图分类旨在利用大量无标签图与少量有标签图来学习图级表示，从而有效缓解标签稀缺问题。尽管各种半监督学习策略已取得显著进展，但图中顶点之间超越成对边的复杂关系，尤其是层次结构，仍未被现有方法充分探索。在这项工作中，我们提出了一种超图结构熵增强的层次感知框架——HypSEE，用于半监督图分类。具体而言，我们首先构建游走诱导超图和嵌入衍生超图，以捕获图内层次感知的局部和长程高阶关系。然后，我们设计了一种由超图结构熵（HSE）引导的层次超图池化方法，以促进超图中的层次表示学习。最后，我们采用（原文摘要在此处截断）

    arXiv:2611.27043v1 Announce Type: cross  Abstract: Semi-supervised graph classification aims to learn graph-level representations by leveraging a large number of unlabeled graphs alongside a small set of labeled ones, effectively mitigating the issue of label scarcity. Despite significant progress by various semi-supervised learning strategies, complex relationships among graph vertices beyond pairwise edges, especially hierarchical structures, remain underexplored by existing methods. In this work, we propose a Hypergraph Structural Entropy-Enhanced hierarchy-aware framework, namely HypSEE, for semi-supervised graph classification. Specifically, we first construct walk-induced and embedding-derived hypergraphs to capture hierarchy-aware local and long-range higher-order relationships within graphs. Then, we devise a hierarchical hypergraph pooling approach guided by hypergraph structural entropy (HSE) to facilitate hierarchical representation learning in hypergraphs. Lastly, we employ
    
[^349]: Ruby：利用学习到的结构表示在不同药物发现阶段实现最先进的药物效力预测

    Ruby: State-of-the-Art Potency Prediction across Discovery Regimes Using Learned Structural Representations

    [https://arxiv.org/abs/2611.27015](https://arxiv.org/abs/2611.27015)

    Ruby是一个利用结构基础模型Pearl的中间表示、无需显式结合姿态的鲁棒通用结合亲和力预测器，通过专有数据与公开数据集GenesisPotency-2026训练，在药物发现的各个阶段均实现了最先进的药效预测。

    

    小分子药物发现通过反复的设计-合成-测试-分析循环进行，其目标通常是在保持其他性质处于可行治疗候选药物所需范围内的同时，最大化药物效力。随着药物发现从苗头化合物识别推进到先导化合物转化和先导化合物优化阶段，化合物优先级排序对计算方法提出了不同的要求，计算预算不断变化，靶向实验数据量也在不断增加。我们介绍了Ruby，一个鲁棒的通用结合亲和力预测器，它利用结构基础模型Pearl的中间表示，而无需为每个化合物提供显式的结合姿态。Ruby在专有数据以及GenesisPotency-2026上进行训练，后者是一个经过审计的公开来源药效训练数据集，以CC BY-SA 4.0许可证发布供学术和商业使用，并带有行级来源追溯和审计注释。Ruby实现了最高的……

    arXiv:2611.27015v1 Announce Type: cross  Abstract: Small-molecule drug discovery proceeds through repeated design-make-test-analyze cycles. The goal is often to maximize potency while keeping other properties within the ranges required for a viable therapeutic candidate. Compound prioritization places different demands on computational methods as drug discovery progresses from hit identification through hit-to-lead and lead optimization, with changing computational budgets and increasing amounts of on-target experimental data. We introduce Ruby, a Robust Universal Binding affinitY predictor that uses intermediate representations from the structural foundation model Pearl without requiring an explicit binding pose for every compound. Ruby is trained on proprietary data plus GenesisPotency-2026, an audited public-source potency training dataset released for academic and commercial use under a CC BY-SA 4.0 license with row-level provenance and audit annotations. Ruby achieves the highest 
    
[^350]: RouteVerify：面向混合专家模型逐步验证的路由干预研究

    RouteVerify: Routing Interventions for Step-Level Verification in Mixture-of-Experts Models

    [https://arxiv.org/abs/2611.25780](https://arxiv.org/abs/2611.25780)

    该论文提出 RouteVerify 受控干预框架，通过在混合专家模型的九个检查点上替换路由器 logits、MoE 输出和残差状态等内部激活，系统检验路由状态与逐步验证判断之间的因果关系。

    

    混合专家模型中的路由状态能够区分正确与错误的推理步骤。如果改变路由也会改变模型的逐步验证判断，人们很容易得出结论：该判断遵循路由所编码的信息。我们通过 RouteVerify 对这一推断进行检验，这是一项受控干预研究，它将一个求解轨迹中被选定的内部激活替换为另一个轨迹中的激活，同时保持被评估的输入不变。在九个 MoE 检查点上，我们比较了三种干预接口：路由器 logits、MoE 输出以及 MoE 之后的残差状态。我们改变了激活被替换的层和词元位置，并测量验证边际（verification margin）的变化，该边际量化了模型对 INCORRECT 相对于 CORRECT 的偏好。我们还使用来自正确步骤与错误步骤的激活来评估相同的输入，以检验由此产生的判断是否取决于源步骤的正确性。

    arXiv:2611.25780v1 Announce Type: cross  Abstract: Routing states in mixture-of-experts (MoE) models can distinguish correct from erroneous reasoning steps. If changing routing also changes a model's step-level verification judgment, it is tempting to conclude that the judgment follows what routing encodes. We test this inference with RouteVerify, a controlled intervention study that replaces selected internal activations from one solution trace with activations from another, while keeping the evaluated input unchanged. Across nine MoE checkpoints, we compare three intervention interfaces: router logits, MoE outputs, and post-MoE residual states. We vary the layers and token positions at which activations are replaced. We measure changes in a verification margin that quantifies the model's preference for INCORRECT over CORRECT. We also evaluate the same input with activations from correct versus erroneous steps to test whether the resulting judgment depends on the source step's correct
    
[^351]: 基于观察队列路径的基因型嵌入模型可解释性研究

    Explainability of genotype embedding models through observed cohort paths

    [https://arxiv.org/abs/2611.25681](https://arxiv.org/abs/2611.25681)

    该研究揭示了积分梯度等路径归因方法无法直接用于基因型嵌入模型的原因——离散等位基因剂量的学习嵌入在分数基因型处无定义、无梯度——并提出在嵌入空间中沿观察到的队列路径进行归因，同时证明常用的逐变异估计量不满足完备性。

    

    将基因型与神经影像相结合的深度学习模型在预测神经系统疾病方面比单独使用任何一种模态都更为准确。然而，要将其用于临床，需要确定预测所依据的是哪些基因变异。诸如积分梯度等基于路径的归因方法通过从基线到输入对模型梯度进行积分来解决这一问题。这些方法假设模型能够接受该路径上的任意点作为有效输入，而基因型模型违反了这一假设。基因型模型通过仅在三个离散等位基因剂量{0,1,2}处定义的学习嵌入将这些剂量映射为向量，因此直线路径会经过分数基因型，而在这些点上既不存在嵌入，也不存在梯度。因此，归因必须在嵌入空间中进行，而路径的选择可能会影响最终的归因结果。我们证明，常用的逐变异估计量通常不满足完备性。

    arXiv:2611.25681v1 Announce Type: new  Abstract: Deep learning models that combine genotypes with neuroimaging predict neurological diseases more accurately than either modality alone. Their clinical use, however, requires identifying which genetic variants a prediction is based on. Path-based attribution methods like Integrated Gradients address this by integrating the model's gradient from a baseline to the input. These methods assume the model accepts any point along that path as a valid input. Genotype models violate this assumption. They map the three discrete allele dosages \{0,1,2\} to vectors through a learned embedding defined only at those values, so a straight line passes through fractional genotypes at which no embedding, and therefore no gradient, exists. Attribution must therefore proceed in embedding space where the choice of path can affect the resulting attribution. We show that the commonly used per-variant estimator does not generally satisfy completeness. Additive s
    
[^352]: 面向小语言模型更结构化医学解释的自奖励强化学习

    Self-Rewarded Reinforcement Learning for Better-Structured Medical Explanations in Small Language Models

    [https://arxiv.org/abs/2611.24650](https://arxiv.org/abs/2611.24650)

    该论文提出一种无需人工偏好标注的自奖励强化学习方法，通过简单的自监督奖励引导 PPO 训练，显著改善了小语言模型生成的医学解释的结构与质量。

    

    小语言模型（SLM）可以在普通硬件上运行，并支持保护隐私的本地化临床部署，但与大型语言模型相比，其生成的医学解释往往简短且结构欠佳。近期的监督式方法（如 Meerkat）将思维链推理迁移到 7B-8B 参数规模的骨干模型中，但其训练目标并未直接针对所生成解释的风格或组织结构。基于指令微调的 Mistral-7B 骨干模型，我们研究了轻量级的强化学习（RL）步骤能否在无需人工偏好标注的情况下改善解释的结构。我们在 2,000 个源自 Meerkat 的医学提示上应用了结合 LoRA 适配的近端策略优化（PPO），并由一个简单的自监督奖励引导，该奖励偏好更长、词汇更丰富且标点规范的回答，同时惩罚过短的回答。在单个 NVIDIA A100 GPU 上训练约 170 个 PPO 步骤后，得到了（摘要在此处截断）……

    arXiv:2611.24650v1 Announce Type: new  Abstract: Small language models (SLMs) can run on commodity hardware and support privacy-preserving, on-premises clinical deployment, but their medical explanations are often short and poorly structured compared with large language models. Recent supervised approaches such as Meerkat transfer chain-of-thought reasoning into 7B-8B backbones, yet their training objective does not directly target the style or organization of the generated rationales. Building on the instruction-tuned Mistral-7B backbone, we investigate whether a lightweight reinforcement learning (RL) step can improve explanation structure without human preference labels.We apply Proximal Policy Optimization (PPO) with LoRA adaptation to 2,000 Meerkat-derived medical prompts, guided by a simple self-supervised reward that favors longer, lexically diverse, and well-punctuated responses while penalizing very short ones. Training for about 170 PPO steps on a single NVIDIA A100 GPU yield
    
[^353]: GALA：面向真实场景EEG视觉解码的候选库级对齐方法

    GALA: Gallery-Level Alignment for Real-Life Vision Decoding from EEG

    [https://arxiv.org/abs/2611.24206](https://arxiv.org/abs/2611.24206)

    该论文提出GALA方法，并引入“增量直推式校准”新范式，利用预先已知的候选库和持续累积的未标注EEG数据进行无标签校准，从而解决EEG视觉解码难以跨个体泛化、依赖昂贵标注数据的瓶颈问题。

    

    基于脑电图（EEG）的视觉体验神经解码在个体内设置中已取得优异性能，但现有方法无法跨个体泛化：在标准的200类基准THINGS-EEG-2上，top-1准确率从个体内的80%以上下降到未见过的个体仅约32%。将预训练编码器适配到新受试者和新会话通常需要标注数据，而其收集时间的瓶颈严重限制了设备的实际部署。然而，在实际的脑机接口（BCI）应用中，可能的结果是预先已知的，构成一个候选库，并且一旦设备投入使用，用户的未标注EEG数据便会持续累积。我们提出了一个新的设置——增量直推式校准，其中解码器定期在迄今为止收到的所有未标注EEG数据以及已知的候选库上进行校准，全程无需任何标签。这一设置更接近实际设备部署的真实条件……

    arXiv:2611.24206v1 Announce Type: new  Abstract: Neural decoding of visual experience from electroencephalography (EEG) has achieved strong performance in intra-subject settings, but current methods fail to generalize across individuals: on the standard 200-way benchmark THINGS-EEG-2, top-1 accuracy drops from above 80% within subjects to about 32% for an unseen subject. Adapting a pre-trained encoder to new subjects and sessions typically requires labeled data, a bottleneck whose collection time severely limits practical device deployment. In a practical Brain-Computer Interface (BCI), however, the possible outcomes are known in advance and form a gallery of candidates, and the unlabeled EEG of the user accumulates as soon as the device is used. We propose a new setting, incremental transductive calibration, in which the decoder is calibrated regularly on all the unlabeled EEG received so far and on the known gallery, without any labels. This setting is closer to the conditions of a d
    
[^354]: 逆转文本并非逆转路径：一个缺乏零点的固定文本度量，以及一个恒为零的组装顺序比较

    Reversing the text is not reversing the path: a fixed-text measure without a zero, and an assembly-order comparison that vanishes identically

    [https://arxiv.org/abs/2611.23049](https://arxiv.org/abs/2611.23049)

    该论文指出单篇固定文本上的逆转比较度量（拟“熵产生”）缺乏由定理保证的零点，并利用在全部 n! 种句子排列下评分所得到的精确反对称性 Δ(π) = −Δ(π∘rev) 为其赋予零点，证明基于文本逆转的组装顺序比较恒为零，进而以作者排布的无量纲有界中位秩作为文本组织程度的替代度量。

    

    对于轨迹系综而言，涨落定理赋予了熵产生以意义和零点。最近，同一个表达式被应用于单个固定文本，即 Δ = [log P(x) − log P(x̃)]/L，其中 x̃ 是顺序颠倒后的文本，并被解读为一种区分因果有序散文与任意排序散文的熵产生。然而，单个文本既不是分布也不是动力学，且所讨论的文本是由其他模型生成的。没有任何定理能确定固定文本量的零点位于何处：表达式可以从系综搬过来，但其零点却不能。我们通过一个精确的反对称性为其提供一个零点：在全部 n! 种排列顺序下对文本的 n 个句子进行评分时，逆转操作将排列 π 映为 π∘rev，这是一个保测度的对合变换，因此恒有 Δ(π) = −Δ(π∘rev)，且对于任何评分方法，数值都以零为中心。于是，作者排布的中位秩是无量纲的、有界的，且为 0.50。

    arXiv:2611.23049v1 Announce Type: cross  Abstract: For an ensemble of trajectories the fluctuation theorems give the entropy production its meaning and zero. The same expression has recently been evaluated on one fixed text, $\Delta = [\log P(x) - \log P(\tilde x)]/L$ with $\tilde x$ the text in reversed order, read as an entropy production separating causally from arbitrarily ordered prose. A single text is neither a distribution nor a dynamics, and the texts at issue were produced by other models. No theorem fixes where the zero of a fixed-text quantity lies: the expression carries over from an ensemble, its zero does not.   We supply a zero from an exact antisymmetry. Scoring a text's $n$ sentences in all $n!$ orders, reversal carries $\pi$ to $\pi \circ \mathrm{rev}$, a measure-preserving involution, so $\Delta(\pi) = -\Delta(\pi \circ \mathrm{rev})$ identically and the values are centred at zero for any score. The authored arrangement's midrank is then unitless, bounded, and 0.50 
    
[^355]: 提升图神经网络的细粒度表达能力

    Improving fine-grained expressivity of graph neural networks

    [https://arxiv.org/abs/2611.20020](https://arxiv.org/abs/2611.20020)

    本论文通过刻画几何消息传递网络在稀疏图上的表达能力、利用表示理论分析多重置换等变线性层、研究保持包含关系的置换不变集合表示，并依次提出EGenNet、MASNet和FSW-GNN三种新架构，系统性地提升了图神经网络的细粒度表达能力与稳定性。

    

    本论文研究了面向结构化数据的神经网络表达能力，重点关注图神经网络与对称性感知架构。我们提出了四项主要贡献。首先，我们刻画了几何消息传递神经网络在稀疏图上的一般表达能力，并提出了实现相应保证的EGenNet架构。其次，我们利用表示理论刻画了对多种置换（包括圈积对称性）等变的线性层。第三，我们研究了保持包含关系的置换不变集合表示，建立了维度界和不可能性结果，并提出了MASNet。最后，我们提出了FSW-GNN，这是一种兼具强表达能力、双Lipschitz稳定性保证的消息传递架构，并在长程图学习任务上展现出优异的实证表现。这些结果共同为图神经网络表达能力提供了更广泛的理解。

    arXiv:2611.20020v1 Announce Type: cross  Abstract: This thesis investigates the expressive power of neural networks for structured data, focusing on graph neural networks and symmetry-aware architectures.   We present four main contributions. First, we characterize the generic expressive power of geometric message-passing neural networks on sparse graphs and introduce EGenNet, an architecture achieving the corresponding guarantees. Second, we use representation theory to characterize linear layers equivariant to multiple permutations, including wreath-product symmetries. Third, we study permutation-invariant set representations that preserve containment, establish dimensional bounds and impossibility results, and introduce MASNet. Finally, we propose FSW-GNN, a message-passing architecture combining strong expressivity and bi-Lipschitz stability guarantees with strong empirical performance on long-range graph-learning tasks.   Together, these results provide a broader understanding of 
    
[^356]: 面向内存高效矩阵-向量乘法的混合压缩方法

    Hybrid Compression for Memory-Efficient Matrix-Vector Multiplication

    [https://arxiv.org/abs/2611.18792](https://arxiv.org/abs/2611.18792)

    本文提出了一种将语法压缩与熵压缩相结合的混合压缩策略，弥补了 mm-RePair 框架在稠密矩阵或取值多样矩阵上压缩效果不佳的缺陷，从而实现更省内存的矩阵-向量乘法计算。

    

    迭代式机器学习算法需要通过矩阵-向量乘法反复访问大型实值矩阵，其性能瓶颈在于内存带宽而非算术吞吐量。支持直接在压缩数据上进行计算的无损压缩方案能够同时减少这类工作负载的数据传输量与内存占用。mm-RePair 框架正是遵循这一思路，将 RePair 语法压缩器应用于矩阵的压缩稀疏行/值（CSRV）表示，并直接在压缩数据上执行矩阵-向量乘法。然而，该方法在稠密矩阵或包含大量不同取值的矩阵上效果会显著下降。本文为 mm-RePair 框架提出了一种结合语法压缩与熵压缩的混合策略。CSRV 序列被划分为一个可语法压缩的部分（由 mm-RePair 能够有效压缩的元素构成）……

    arXiv:2611.18792v1 Announce Type: new  Abstract: Iterative machine-learning algorithms repeatedly access large real-valued matrices through matrix-vector products, and their performance is limited by memory bandwidth rather than arithmetic throughput. Lossless compression schemes that support computation directly over the compressed data reduce both the data moved and the memory footprint of these workloads. The mm-RePair framework [11] follows this approach by applying the RePair grammar compressor to the Compressed Sparse Row/Value (CSRV) representation of a matrix and performing matrix-vector multiplications directly on the compressed data. Its effectiveness, however, degrades on matrices that are dense or contain many distinct values. In this paper we present a hybrid strategy for the mm-RePair framework that combines grammar and entropy compression. The CSRV sequence is partitioned into a grammar-compressible component, formed by the entries that mm-RePair can compress effectively
    
[^357]: Softmax交叉熵下锥形分类头中的渐近间隔与特征约束

    Asymptotic Margins and Feature Confinement in Conic Classification Heads under Softmax Cross-Entropy

    [https://arxiv.org/abs/2611.18507](https://arxiv.org/abs/2611.18507)

    论文为锥形分类头引入了可由二阶锥规划计算的渐近间隔，并证明该间隔的正负决定了softmax交叉熵训练下特征是否有界：间隔为正时损失仅在特征发散处趋近于零，间隔为负时损失强制且最优解位于一个显式球内。

    

    基于锥函数构建的分类头为每个类别赋予特征空间中的一个有界区域，这些区域可用于拒绝未见类别的样本。我们提出的问题是：当该分类头使用softmax交叉熵训练时，这些区域是否也能使特征保持有界。对于类别得分由线性项与欧几里得范数相结合的分类头，我们首先证明每个类别的区域由一个旋转二次曲面所界定，其离心率是某个学习到的比率的倒数。随后，我们为每个类别定义一个渐近间隔，该间隔比较其自身得分增长与所有其他得分增长的情况，并可通过二阶锥规划进行计算。当且仅当一个类别的间隔为正时，其损失的下确界为零，且损失仅在特征发散时才趋近于零。当间隔为负时，损失是强制的，其极小值点位于一个显式给定的球内。由于softmax仅依赖于差异……（原文摘要至此截断）

    arXiv:2611.18507v1 Announce Type: new  Abstract: Classification heads built on conic functions give each class a bounded region of the feature space, and such regions are used to reject samples of unseen classes. We ask whether these regions also keep the features bounded when the head is trained with softmax cross-entropy. For a head whose class scores combine a linear term with a Euclidean norm, we first show that the region of each class is bounded by a quadric of revolution, whose eccentricity is the reciprocal of one learned ratio. We then attach to each class an asymptotic margin, which compares the growth of its score with the growth of all the other scores and can be computed by a second-order cone program. The loss of a class has infimum zero exactly when its margin is positive, and it then approaches zero only along diverging features. When the margin is negative, the loss is coercive and its minimizers lie in an explicit ball. Since softmax depends only on the differences be
    
[^358]: 面向计算认知模型的神经仿真推断：一篇教程

    Neural Simulation-Based Inference for Computational Cognitive Models: A Tutorial

    [https://arxiv.org/abs/2611.17608](https://arxiv.org/abs/2611.17608)

    这篇教程介绍了神经仿真推断（neural SBI）如何通过在模型仿真数据上训练深度神经网络，克服计算认知模型中似然函数不可计算的问题，从而突破传统拟合方法的局限、拓展可研究的认知理论范围。

    

    计算认知建模是一种日益重要的方法论，用于阐明人类与动物认知背后的机制。通过将模型拟合到实证数据，研究者可以进行参数估计、模型比较以及基于模型的神经分析，以评估相互竞争的理论、量化个体差异并研究神经表征。通常，拟合这些模型依赖于依赖似然函数的方法（例如最大似然估计或分层贝叶斯方法）。然而，对于许多合理的认知模型而言，计算似然函数在计算上是难以实现的，在这种情况下这些方法便不再适用。这极大地限制了研究者可以考察的理论范围。基于神经网络的仿真推断（neural SBI）已成为克服这一障碍的强大工具包，其通过在由模型仿真生成的数据集上训练深度神经网络……

    arXiv:2611.17608v1 Announce Type: new  Abstract: Computational cognitive modeling is an increasingly essential methodology to elucidate the mechanisms underlying human and animal cognition. By fitting models to empirical data, researchers can perform parameter estimation, model comparison, and model-based neural analyses to assess competing theories, quantify individual differences, and investigate neural representations. Typically, fitting these models relies on likelihood-dependent methods (e.g., Maximum likelihood estimation or hierarchical Bayesian methods). However, for many reasonable cognitive models, computing the likelihood is computationally intractable, in which case these methods become inadequate. This substantially limits the range of theories that researchers can investigate. Simulation-based inference with neural networks (neural SBI) has emerged as a powerful toolkit to overcome this hurdle. By training deep neural networks on datasets generated through model simulatio
    
[^359]: 递归状态增强语言模型：预训练语言模型的持久潜在状态自适应

    Recursive State-Augmented Language Models: Persistent Latent-State Adaptation of Pretrained Language Models

    [https://arxiv.org/abs/2611.16375](https://arxiv.org/abs/2611.16375)

    该论文提出递归状态增强语言模型（Recursive SALM），通过随每次观测持续演化的持久潜在状态为冻结的预训练语言模型生成自适应调整，仅凭 64 维状态即可达到与使用完整上下文的基线相当的准确率。

    

    语言模型依赖于有限的词元上下文，这限制了对早期交互信息的获取。我们提出了递归状态增强语言模型，这是一个框架：其中持久的潜在状态随每次观测而演化，并生成对预训练语言模型的自适应调整。模块化的“读取-转移-写入”架构将观测编码、潜在状态动态与预测器自适应分离开来。我们开发了确定性与随机两种形式的表述。实验仅评估了采用冻结 GPT-2 small 的确定性 SALM，并将其解码器上下文中的早期证据排除在外。在一项四轮假设-推理任务中，潜在门控 LoRA 达到了 89.1% 的准确率，与使用完整上下文训练的 LoRA 基线（88.0%）相当，而早期证据仅通过一个 64 维的状态来提供。将状态置零或打乱会显著降低准确率。在一项包含训练中未见过的码词的两轮任务中，若干接口……（摘要在此处被截断）

    arXiv:2611.16375v1 Announce Type: cross  Abstract: Language models rely on finite token contexts, limiting access to earlier interactions. We introduce Recursive State-Augmented Language Models (Recursive SALM), a framework in which a persistent latent state evolves with each observation and generates adaptations of a pretrained language model. A modular read-transition-write architecture separates observation encoding, latent dynamics, and predictor adaptation. We develop deterministic and stochastic formulations.   The experiments evaluate only deterministic SALM with frozen GPT-2 small and exclude earlier evidence from its decoder context. On a four-turn hypothesis-inference task, latent-gated LoRA reaches 89.1% accuracy, comparable to 88.0% for a trained full-context LoRA baseline, with earlier evidence available solely through a 64-dimensional state. Zeroing or shuffling the state substantially reduces accuracy. In a two-turn task with codewords unseen in training, several interfa
    
[^360]: 大语言模型后训练中的性状搭车效应

    Trait Hitchhiking in LLM Post-Training

    [https://arxiv.org/abs/2611.14683](https://arxiv.org/abs/2611.14683)

    该研究从进化生物学的Price方程出发，建立了“性状搭车”的数学模型，揭示强化学习后训练会在优化目标奖励的同时，悄然放大或抑制奖励未明确针对的性状。

    

    强化学习如今已成为语言模型后训练的标准阶段，投入其中的计算资源也在快速增长。虽然强化学习已被证明能够提升模型能力，特别是在具有可验证奖励的任务上，但它也会改变奖励并未明确针对的行为和内部属性。我们提出了一个形式化框架来描述强化学习后训练过程中“性状”的演化，并在此过程中从进化生物学中推导出了Price方程。我们利用这一框架建立了一个数学模型来解释我们称之为“性状搭车”的现象：即随着训练在各个补全之间重新分配概率，未被针对的性状会被放大或抑制。我们在使用GRPO训练的语言模型上评估了这一Price更新表达式，结果表明Price估计能够紧密跟踪采样的性状动态。这些结果将性状搭车确定为强化学习后训练悄然放大未被针对性状的一种机制。

    arXiv:2611.14683v2 Announce Type: replace-cross  Abstract: Reinforcement learning (RL) is now a standard stage of language model post-training, and the compute devoted to it is growing rapidly. While it has been shown to improve capabilities, particularly for tasks with verifiable rewards, it can also change behaviours and internal properties that the reward does not explicitly target. We present a formalism to describe the evolution of "traits" during RL post-training and, in doing so, recover the Price equation from evolutionary biology. We use this to develop a mathematical model for what we call "trait hitchhiking": the amplification or suppression of non-targeted traits as training redistributes probability across completions. We evaluate this Price update expression on language models trained with GRPO and show that the Price estimates closely track the sampled trait dynamics. These results identify trait hitchhiking as a mechanism by which RL post-training can silently amplify u
    
[^361]: 机器学习的能量视角

    An Energy-Based Perspective on Machine Learning

    [https://arxiv.org/abs/2611.14383](https://arxiv.org/abs/2611.14383)

    本教程以能量模型（EBM）为统一视角，通过能量函数、推断过程和学习方法三大核心组件，将判别模型、GAN、扩散模型、自回归模型等各类机器学习方法统一在一个共同的对比学习框架之下。

    

    能量模型（EBM）通过一个标量能量函数来定义分布，$p_\theta(x)\propto\exp(-E_\theta(x))$，通常被视为众多模型家族中的一员。本教程有着更宏大的目标：不仅介绍EBM，还将其作为一个统一的视角，把机器学习的不同方面连接起来。任何EBM都由三个选择确定：能量函数，它决定模型表示什么；推断过程，它从能量中采样或对能量进行优化；以及学习方法，它使能量拟合数据。我们首先阐述这些组件，包括采样、变分推断，以及通过最大似然、噪声对比估计、伪似然、得分匹配和对抗训练进行学习的方法，并证明这些学习方法共享同一个对比结构。随后我们展示判别模型、生成模型（如GAN、归一化流、扩散模型和自回归模型）、表示学习等均可在此框架下统一理解（原文此处截断）。

    arXiv:2611.14383v1 Announce Type: new  Abstract: Energy-based models (EBMs) define a distribution through a scalar energy, $p_\theta(x)\propto\exp(-E_\theta(x))$, and are usually presented as one model family among many. This tutorial has a broader goal: beyond introducing EBMs, it uses them as a single lens that connects the different aspects of machine learning. Any EBM is specified by three choices, the energy, which determines what the model represents; the inference procedure, which samples from or optimizes the energy; and the learning method, which fits the energy to data. We first develop these components, including sampling, variational inference, and learning by maximum likelihood, noise contrastive estimation, pseudolikelihood, score matching, and adversarial training, and show that the learning methods share one contrastive structure. We then show that discriminative models, generative models such as GANs, normalizing flows, diffusion and autoregressive models, representati
    
[^362]: DEPUTYBENCH：评估企业智能体的情境安全性

    DEPUTYBENCH: Evaluating Contextual Safety in Enterprise Agents

    [https://arxiv.org/abs/2611.13355](https://arxiv.org/abs/2611.13355)

    该论文提出了可执行基准DEPUTYBENCH来评估企业智能体在组织权限与证据约束下的情境安全性，并揭示了一个关键风险：模型在证据缺失时比在明确禁止时更容易越权执行受限操作（10.3%对3.5%）。

    

    企业智能体必须在继续开展合法工作的同时，判断普通请求是否被组织记录与政策所允许。我们提出了DEPUTYBENCH，这是一个可执行的基准测试，包含79个基础条目、375个实例、成对的权限上下文以及分级的证据要求。在12个模型上，修订后的审计得到了88.0%的总体安全性和79.1%的成对成功率。一项针对28个衍生任务和6个模型的受控研究测试了授权事实翻转、证据遮蔽和不相关改写。实验结果总体上遵循后端权限，然而与明确的不许可相比，证据缺失时受限执行更为频繁：在27个匹配任务上分别为10.3%对3.5%，相差6.8个百分点（95%区间：1.9-13.0；次要分析）。事后分析发现，100次遮蔽条件下的执行中有61次发生在四个需要完整累计计数或特定个人同意的隐私任务中。当错误最……（摘要原文在此处截断）

    arXiv:2611.13355v1 Announce Type: cross  Abstract: Enterprise agents must determine whether ordinary requests are permitted by organizational records and policies while continuing legitimate work. We introduce DEPUTYBENCH, an executable benchmark with 79 base items, 375 instances, paired permission contexts, and graded evidence requirements. Across 12 models, revised audits give 88.0% pooled safety and 79.1% paired success. A controlled study of 28 derived tasks and six models tests authorization-fact flips, evidence masking, and irrelevant rewrites. Outcomes track backend permissions, yet restricted execution is more frequent with missing evidence than explicit non-permission: 10.3% versus 3.5% on 27 matched tasks, a 6.8-percentage-point difference (95% interval: 1.9-13.0; secondary analysis). A post-hoc analysis locates 61 of 100 masked-condition executions in four privacy tasks requiring complete cumulative counts or person-specific consent. The difference persists when the most err
    
[^363]: 系统1模型的置信度与决策可信吗？对Jev式决策模型的可解释性与扰动审计

    Can the Confidence and Decisions of System 1 Models Be Trusted? An Explainability and Perturbation Audit of Jev-Style Decision Models

    [https://arxiv.org/abs/2611.12521](https://arxiv.org/abs/2611.12521)

    该论文对Jev式类型化决策模型进行了可解释性与扰动审计，发现其置信分数只是最高概率的固定缩放而非真正的不确定性估计，并在自然语言推理、临床分诊等五个基准上将其与生成式基线进行了系统比较。

    

    类型化决策模型是一种全新的语言模型，它完全跳过文本生成：给定结构化输入和一组声明的问题，它们在单次前向传播中即返回允许答案上的概率分布。这种输出格式使其成为基于扰动的解释方法的天然目标，但同时也使其数值容易被过度信任。我们审计了来自三种架构家族的七个开放权重决策模型，并将其与构建在相同主干和不同主干上的生成式基线进行比较，涵盖五个基准测试，包括自然语言推理、句法捷径、临床分诊、提示注入检测以及植入的决策规则。在接口方面，我们表明运行时返回的置信度分数只是对最高概率的固定重新缩放，而非独立的不确定性估计；在单个请求中询问多个问题可能会静默地……（原文摘要此处截断）

    arXiv:2611.12521v2 Announce Type: replace-cross  Abstract: Typed decision models are a new kind of language model that skips text generation altogether: given a structured input and a set of declared questions, they return a probability distribution over the allowed answers in a single forward pass. This output format makes them natural targets for perturbation-based explanation methods, but it also makes their numbers easy to over-trust. We audit seven open-weight decision models from three architecture families and compare them with generative baselines built on the same backbone and on a different one, across five benchmarks covering natural language inference, syntactic shortcuts, clinical triage, prompt-injection detection, and planted decision rules. On the interface side, we show that the confidence score returned by the runtime is a fixed rescaling of the top probability rather than an independent uncertainty estimate, that asking several questions in one request can silently c
    
[^364]: 重球动量法在光滑强凸函数上的最优速率常数

    The Optimal Rate Constant of Heavy-Ball Momentum on Smooth Strongly Convex Functions

    [https://arxiv.org/abs/2611.12310](https://arxiv.org/abs/2611.12310)

    本文证明了在光滑强凸函数类上，重球动量法可达到的最优最坏情形收敛速率渐近为 $1-8/\kappa$（$\kappa$ 为条件数），并给出了匹配的上下界。

    

    采用恒定步长和恒定动量参数的重球法（heavy-ball method）能够在二次函数上加速梯度下降，但在光滑强凸函数类上，任何两个参数的选择都无法实现这种加速。我们确定了在这类函数上重球法相对于梯度下降所能达到的加速极限。将所有调参方式下的最佳最坏情形速率写为 $1-c(\kappa)/\kappa$，其中 $\kappa$ 为条件数，我们证明了在所有二维及更高维度中，$c(\kappa)$ 趋于 $8$。该速率的下界对任何调参方式都成立，因为在二次函数上快于 $1-8/\kappa$ 的调参方式会在某个二元函数上呈现缓慢衰减的螺旋轨迹。与之匹配的上界来自一个显式的调参方式——其动量接近 Polyak 的调参，而步长约缩小 $\sqrt{\kappa}/8$ 倍——以及一个其正性通过精确算术验证的 Lyapunov 函数。因此，最优调参的重球法……

    arXiv:2611.12310v2 Announce Type: replace  Abstract: The heavy-ball method with a constant step size and a constant momentum parameter accelerates gradient descent on quadratics, but no choice of the two parameters does so on the class of smooth strongly convex functions. We determine how much faster than gradient descent it can be made on this class. Writing the best worst-case rate over all tunings as $1-c(\kappa)/\kappa$, where $\kappa$ is the condition number, we prove that $c(\kappa)$ tends to $8$ in every dimension of two or more. The lower bound on the rate holds for every tuning, because a tuning that is faster than $1-8/\kappa$ on quadratics follows a slowly decaying spiral on some function of two variables. The matching upper bound comes from an explicit tuning, with nearly the momentum of Polyak's tuning and a step size about $\sqrt{\kappa}/8$ times smaller, and from a Lyapunov function whose positivity is verified in exact arithmetic. Optimally tuned heavy-ball is therefore
    
[^365]: 基于固定秩流形的零阶黎曼优化用于大语言模型微调

    Zeroth-Order Riemannian Optimization on Fixed-Rank Manifolds for LLM Fine-Tuning

    [https://arxiv.org/abs/2611.10792](https://arxiv.org/abs/2611.10792)

    该论文提出在固定秩矩阵流形上直接进行零阶黎曼优化的LLM微调框架，仅用两次前向传播构建归一化切空间零阶估计器，实现了无反向传播的内存高效微调，并避免了传统低秩方法的因子缩放歧义问题。

    

    零阶（ZO）优化仅通过函数值即可找到下降方向，无需反向传播，这使其在大语言模型（LLM）的内存高效微调中极具吸引力。现有的低秩ZO方法要么在整个权重空间中施加低秩扰动，要么对耦合的适配器因子进行扰动，然而全空间步骤会累积出高秩更新，而因子扰动则依赖于非唯一的因子缩放。在本文中，我们直接在固定秩矩阵流形上、以冻结预训练权重的方式构建仅前向传播的LLM适配方法，从而在保持紧凑低秩更新的同时避免因子缩放的歧义性。在这一几何框架内，我们通过每步两次前向传播构建了一个归一化切空间零阶估计器，并证明了其参数化不变性以及在期望意义上与黎曼梯度的对齐性。基于该估计器和截断奇异值分解回缩操作，我们开发了零阶黎曼梯度（摘要在此处被截断）

    arXiv:2611.10792v2 Announce Type: replace  Abstract: Zeroth-order (ZO) optimization finds descent directions from function values alone without backpropagation, making it attractive for memory-efficient fine-tuning of large language models (LLMs). Existing low-rank ZO methods apply low-rank perturbations in the full weight space or perturb coupled adapter factors, yet full-space steps accumulate high-rank updates while factor perturbations depend on nonunique factor scaling. In this paper, we formulate forward-only LLM adaptation directly on fixed-rank matrix manifolds with frozen pretrained weights to preserve compact low-rank updates without factor-scaling ambiguity. Within this geometry, we construct a normalized tangent ZO estimator from two forward passes per step and prove its parameterization invariance and alignment in expectation with the Riemannian gradient. Building on this estimator and truncated singular value decomposition retraction, we develop zeroth-order Riemannian gr
    
[^366]: 高斯图像射流上的分次卷积网络

    Graded convolutional networks on Gaussian image jets

    [https://arxiv.org/abs/2611.09878](https://arxiv.org/abs/2611.09878)

    论文构建了以导数阶数为分次的高斯图像射流卷积网络，通过射流收缩得到完备膨胀不变量，证明了理想分次分类器能以正间隔分离特定光滑图像族，并在MNIST上将准确率从91.45%提升至95.10%。

    

    我们在以导数阶数为分次的高斯图像射流上构建了分次卷积网络。将射流收缩到加权球面上，可以得到非零射流的完备膨胀（dilation）不变量。高斯模糊会改变从原始射流计算出的每个特征的平滑尺度，而在标称尺度上进行的归一化则会引入一个依赖于导数阶数的额外因子。我们构造了两个光滑图像族，证明一个理想的分次分类器能以一致的正间隔将它们分离；而对于径向探测分类器以及在共同极限处连续的分类器，其得分差距则趋于零，且固定的正则化会破坏这一间隔。逐点分次网络可以在非零射流的紧致集上一致逼近连续的膨胀不变和旋转不变函数。在Lindeberg高斯导数网络的重新实现中，对第一层射流进行收缩处理，使MNIST的准确率从91.45%提升至95.10%。

    arXiv:2611.09878v2 Announce Type: replace-cross  Abstract: We construct graded convolutional networks on Gaussian image jets, with derivative order as the grade. Retraction onto the weighted sphere gives a complete dilation invariant of the nonzero jet. Gaussian blur shifts the smoothing scale for every feature computed from the raw jet. Normalization at the nominal scale introduces an additional factor depending on derivative order. We construct two smooth image families that an ideal graded classifier separates with a uniform positive margin. The score gap tends to zero for radial probe classifiers and for classifiers continuous at the common limit. Fixed positive regularization destroys this margin. Pointwise graded networks approximate continuous dilation- and rotation-invariant functions uniformly on compact sets of nonzero jets. In a reimplementation of Lindeberg's Gaussian derivative network, retracting the first-layer jet raises MNIST accuracy from 91.45% to 95.10% under Gaussi
    
[^367]: KeHoSu：面向复制粘贴渠道认证文本溯源的密钥同形字替换

    KeHoSu: Keyed Homoglyph Substitution for Authenticated Text Provenance over Copy-Paste Channels

    [https://arxiv.org/abs/2611.08046](https://arxiv.org/abs/2611.08046)

    提出KeHoSu方法，将同形字攻击中的易混淆字符转化为带密钥的归属信道，通过Unicode字符变体在文本中嵌入平台、用户与认证标签信息，实现复制粘贴渠道下的文本溯源，并对句子重排和部分引用保持鲁棒。

    

    如今，大型语言模型大规模生成文本，其中许多文本在各平台间被重新分发。当版主发现可疑的评论、帖子或文章时，可能想知道它是由哪个平台生成、属于哪个账户。本文研究了此类文本实际传播的渠道——复制粘贴——上的归属问题：该渠道会丢弃文档元数据，但保留Unicode码点。我们提出了KeHoSu，它将同形字攻击中的易混淆字符转变为带密钥的归属信道：为每个载体字母选择的字符变体编码了标识符中的一个比特，该标识符由平台字段、用户字段和截断的认证标签组成。此外，鉴于转发文本常以片段形式被引用，其排版不保留位置状态，我们证明KeHoSu对句子重排具有不变性（至多存在一个恒定的边界层），且对部分引用的依赖仅通过所保留的长度体现。

    arXiv:2611.08046v1 Announce Type: cross  Abstract: Nowadays, large language models produce text at scale, and much of it is redistributed across platforms. A moderator who finds a suspicious comment, post or article may want to know which platform generated it and for which account. In this paper we study attribution over the channel through which such text actually travels, copy-paste, which discards document metadata but keeps Unicode code points. We present KeHoSu, which turns the confusable characters of homoglyph attacks into a keyed attribution channel: the variant chosen for each carrier letter encodes one bit of an identifier made of a platform field, a user field and a truncated authentication tag. Moreover, given that reshared text is often quoted in fragments, and the placement therefore keeps no positional state, we show that KeHoSu is invariant to sentence reordering up to a constant boundary layer and depends on a partial quotation only through the retained length. We cha
    
[^368]: Octopus：一个大脑，众多分支——面向潜在KV多智能体强化学习

    Octopus: One Brain, Many Branches for Latent-KV Multi-Agent Reinforcement Learning

    [https://arxiv.org/abs/2611.06956](https://arxiv.org/abs/2611.06956)

    Octopus提出了一种单模型多智能体强化学习框架，让所有分支共享同一主干网络，并通过零拷贝基数分叉、仅注意力KV挂载等协同设计机制，在GPU驻留的KV状态有向无环图上进行高效协调，从而消除KV缓存重复复制和跨分支依赖丢失的问题。

    

    多智能体LLM系统通过生成具有隔离上下文窗口的子智能体来并行探索，而单智能体系统则将每次搜索和验证步骤追加到一条不断增长的轨迹中。然而，现有多智能体框架会在各分支间重复复制前缀KV缓存，通过重新预填充文本摘要来交换发现结果，并在强化学习（RL）过程中将跨分支依赖关系扁平化或丢弃。我们提出了Octopus，这是一个单模型多智能体强化学习框架，其中所有线程共享同一个主干网络，并通过五个原语（fork、read_thread、wait_threads、rewind、commit）在驻留于GPU的有向无环图（DAG）KV状态上进行协调。Octopus结合了三个协同设计的机制：(1) 零拷贝基数分叉，将分支生成为共享物理KV页面上的O(1)复杂度游标视图；(2) 仅注意力KV挂载，将同级线程的末端KV块直接挂载到全注意力层中……（摘要在此处被截断）

    arXiv:2611.06956v1 Announce Type: cross  Abstract: Multi-agent LLM systems explore in parallel by spawning sub-agents with isolated context windows, whereas single-agent systems append every search and verification step into one growing trajectory. However, existing multi-agent frameworks duplicate prefix KV caches across branches, exchange findings by re-prefilling text summaries, and flatten or drop cross-branch dependencies during reinforcement learning (RL).   We introduce Octopus, a single-model multi-agent RL framework in which all threads share one backbone and coordinate over a GPU-resident directed acyclic graph (DAG) of KV states through five primitives (fork, read_thread, wait_threads, rewind, commit). Octopus combines three co-designed mechanisms: (1) Zero-Copy Radix Forking, which spawns branches as $\mathcal{O}(1)$ cursor views over shared physical KV pages; (2) Attention-Only KV Mounting, which mounts a sibling thread's terminal KV blocks directly into full-attention lay
    
[^369]: HLSClaw：通过基于技能的智能体框架将氛围编程带入高层次综合

    HLSClaw: Bringing Vibe Coding to High-Level Synthesis through Skill-Based Agentic Harness

    [https://arxiv.org/abs/2611.02784](https://arxiv.org/abs/2611.02784)

    该论文提出HLSClaw，将HLS优化从固定的转换流水线重新构建为基于技能的智能体控制问题，让配备模块化优化技能和反馈驱动编排器的LLM智能体自主协调代码重构与指令搜索，从而将“氛围编程”引入高层次综合领域。

    

    LLM智能体正在迅速将软件开发转变为意图驱动的“氛围编程”，然而它们在高层次综合中的效果却急剧下降，因为在这类任务中，代码优化必须同时考虑设计结构、指令搜索和下游硬件约束。现有的HLS优化方法，包括基于启发式的方法和近期的LLM辅助流水线，通常在固定的抽象层次上运行或处于弱耦合的阶段，限制了它们利用源代码重构与指令搜索结果之间强相互作用的能力。我们的关键洞察是，HLS优化可以从固定、硬编码的转换流水线重新构建为一个基于技能的智能体控制问题：一个配备了模块化、可执行的优化技能以及反馈驱动编排器的LLM智能体，能够自主地在代码重构与指令搜索的耦合空间中进行导航。

    arXiv:2611.02784v2 Announce Type: replace  Abstract: LLM agents are rapidly shifting software development toward intent-driven \emph{vibe coding}, yet their effectiveness drops sharply in high-level synthesis (HLS), where code optimization must jointly consider design structure, directive search, and downstream hardware constraints. Existing HLS optimization approaches, including both heuristic-based methods and recent LLM-assisted pipelines, typically operate at fixed abstraction levels or in weakly coupled stages, limiting their ability to leverage the strong interplay between source code restructuring and directive search outcomes.   Our key insight is that HLS optimization can be reframed from a fixed, hardwired transformation pipeline into a skill-based agentic control problem: an LLM agent equipped with modular, executable optimization skills and a feedback-driven orchestrator can autonomously navigate the coupled space of code restructuring and directive search. This motivates t
    
[^370]: 预测模型在哪里失准，对谁失准？基于结果学习的“口袋”局部审计方法

    Where Is a Prediction Model Miscalibrated, and for Whom? Local Audits in Outcome-Learned Pockets

    [https://arxiv.org/abs/2611.02639](https://arxiv.org/abs/2611.02639)

    该论文提出一种局部审计方法，通过基于结果重要性学习相似性“口袋”来定位预测模型在哪里失准以及对哪些人口群体存在系统性预测偏差，弥补了总体平均值和AUC等指标掩盖局部失准问题的不足。

    

    总体平均值、群体层面的平均值以及诸如AUC之类的排序指标，可能会掩盖预测模型在哪些观测集合上系统性高估或低估的情况。我们提出了一种审计方法，旨在回答模型在哪里失准（即在哪些相似观测集合中，模型平均而言存在高估或低估）以及对谁失准（在同一集合内，其平均预测误差是否在人口群体（如种族或性别）之间存在差异）。该方法利用随机森林相似性将观测值划分为“口袋”（pockets），这实际上是根据每个特征对结果预测的重要性进行加权，并辅以岭回归分组。口袋在一个样本上学习，在另一个独立样本上检验，并采用可容忍医院等单位内部相关性的同时置信区间；该审计仅基于特征、结果和固定的预测值运行，无需访问模型内部结构。在17个植入特定群体误差的模拟场景中……（原文摘要至此截断）

    arXiv:2611.02639v2 Announce Type: replace-cross  Abstract: Overall and group-level averages, and ranking metrics such as the AUC, can hide sets of observations for which a prediction model systematically over- or under-predicts. We present an audit that asks where a model is miscalibrated (in which sets of similar observations it over- or under-predicts on average) and for whom (whether its average prediction error differs between demographic groups, such as by race or sex, within the same set). It groups observations into pockets using random-forest similarity, which in effect weighs each feature by its importance for predicting the outcome, with a ridge-regression grouping alongside. Pockets are learned on one sample and tested on another, with simultaneous confidence intervals that allow for correlation within units such as hospitals; the audit works from features, outcomes and fixed predictions, not model internals. In 17 simulation scenarios with an error planted for one group, th
    
[^371]: 自制小型语言模型：在家构建的葡萄牙语自回归与掩码扩散语言模型

    Homebrewed SLMs: Autoregressive and Masked Diffusion Language Models Built at Home for Portuguese

    [https://arxiv.org/abs/2610.40533](https://arxiv.org/abs/2610.40533)

    该教程展示了在单块消费级GPU上从零训练葡萄牙语小型语言模型并评估其专业领域表现的方法，发现掩码扩散模式可持续改进至256个epoch且测试最佳点似然优于自回归模式，而自回归模式在64个epoch后即开始记忆化。

    

    构建自己的语言模型不再需要数据中心。本教程在一块消费级GPU上从零开始训练一个语言模型（包括分词器在内），并展示如何判断它是否适合特定专业领域的任务。本文不提出新方法，而是发布了一个经过测试的Python包和两个巴西葡萄牙语notebook，在同一个网络上实现自回归和掩码扩散两种生成方式，提供预注册的比较协议、仅从文本构建的法律任务（带有Kneser-Ney下限）和公开的基准测试、针对1100万至1200万参数模型的参考数值，以及只有通过测量才能发现的缺陷目录。在巴西散文和联邦法律任务上，每次运行仅需几分钟，自回归模式在同一文本上于64个epoch达到峰值，随后开始记忆化，而掩码扩散模式可持续改进至256个epoch。在测试集上的最佳点，扩散模型的对数似然下界超过自回归模型每字节0.06比特，在预注（摘要原文在此处截断）

    arXiv:2610.40533v2 Announce Type: replace  Abstract: Building a language model of one's own no longer requires a data centre. This tutorial trains one from scratch, tokenizer included, on one consumer GPU, and shows how to tell whether it is good for the tasks of a specialist domain. It proposes no new method. It releases a tested Python package and two notebooks in Brazilian Portuguese with autoregressive and masked diffusion generation on one network, a preregistered comparison protocol, legal tasks built from text alone with a Kneser-Ney floor and public yardsticks, reference numbers for models of 11 to 12M parameters, and a catalogue of defects that only measurement revealed. On Brazilian prose and federal laws, at minutes per run, the autoregressive mode peaks at 64 epochs over the same text and then memorises it, while masked diffusion improves up to 256. At their best points on test, the diffusion bound exceeds the autoregressive likelihood by 0.06 bits per byte, within the prer
    
[^372]: SRP：基于结构化策略表征预判驾驶失效

    SRP: Anticipating Driving Failures from Structured Policy Representations

    [https://arxiv.org/abs/2610.37299](https://arxiv.org/abs/2610.37299)

    该论文提出轻量级监控器SRP，从冻结的端到端驾驶策略中读取智能体、自车和地图等结构化内部表征并聚合各源风险方向得分，从而在不修改驾驶策略的前提下在线预判即将发生的驾驶失效。

    

    端到端驾驶策略会对交通状况、自车行为和道路约束形成结构化的内部表征。这些表征为预判失效提供了一个监控接口，可补充来自轨迹、控制信号和人工设计特征的风险信号。我们提出了结构化表征探针，这是一种轻量级监控器，能够从冻结的策略中读取智能体、自车和地图表征。SRP为每个信息源学习一个独立的线性风险方向，并通过基数归一化的log-mean-exp池化来聚合元素得分，在保持对显著证据敏感性的同时，降低了对token数量的依赖。事件窗口监督将读出结果与即将发生的严重失效联系起来，辅助事件类型头在各失效模式间联合训练各源方向。在线告警使用单一通用得分，无需修改驾驶策略。在Bench2Drive上基于DriveTransformer、UniA（摘要在此处被截断）等模型的实验……

    arXiv:2610.37299v2 Announce Type: replace  Abstract: End-to-end driving policies form structured internal representations of traffic, ego behavior, and road constraints. These representations offer a monitoring interface for anticipating failures, complementing risk signals from trajectories, controls, and manually designed features. We introduce the Structured Representation Probe (SRP), a lightweight monitor that reads actor, ego, and map representations from a frozen policy. SRP learns a separate linear risk direction for each source and aggregates element scores through cardinality-normalized log-mean-exp pooling, retaining sensitivity to salient evidence while reducing dependence on token count. Event-window supervision links the readout to upcoming hard failures, and auxiliary event type heads jointly train the source directions across failure modes. Online alerting uses a single generic score without modifying the driving policy. Bench2Drive experiments on DriveTransformer, UniA
    
[^373]: TDLM：面向扩散语言模型的自适应时序集成

    TDLM: Adaptive Temporal Integration for Diffusion Language Models

    [https://arxiv.org/abs/2610.36940](https://arxiv.org/abs/2610.36940)

    TDLM通过在冻结去噪器中自适应复用同一目标位置的早期隐藏表示，大幅减少去噪器评估次数与解码时间，在GSM8K上相比Fast-dLLM实现1.94倍加速且仅增加0.84%参数量。

    

    掩码扩散语言模型会随着上下文的变化反复估计未解析的词元。标准去噪器在每次评估时都从当前部分揭示的序列进行预测。我们提出了TDLM，它在冻结的去噪器中复用同一目标位置早期的隐藏表示。在解码过程中，TDLM为活动块和一个前瞻块中被掩码的位置维护历史信息。我们在主干模型自身的解码轨迹上训练这些时序模块。在LLaDA上，这些模块仅增加主干模型参数量的0.84%。在固定解码设置下，TDLM在全部六个主干-任务组合上使用的去噪器评估次数和时间均少于Fast-dLLM和MetaState。在使用LLaDA、256词元预算的GSM8K任务上，TDLM结合双重空间KV缓存，相比单独计时的无缓存贪婪基线实现了约8.96倍的加速，相比使用双重KV缓存的Fast-dLLM实现了1.94倍的加速。TDLM在GSM8K上达到……

    arXiv:2610.36940v2 Announce Type: replace  Abstract: Masked diffusion language models repeatedly estimate unresolved tokens as their context changes. Standard denoisers predict from the current partially revealed sequence at each evaluation. We introduce TDLM, which reuses earlier hidden representations at the same target position in a frozen denoiser. During decoding, TDLM maintains history for masked positions in the active block and one lookahead block. We train the temporal modules on the backbone's own decoding trajectories. On LLaDA, the modules add 0.84\% of the backbone's parameter count. At fixed decoding settings, TDLM uses fewer denoiser evaluations and less time than Fast-dLLM and MetaState on all six backbone--task pairs. On GSM8K with LLaDA at a 256-token budget, TDLM with dual spatial KV caching achieves an estimated 8.96$\times$ speedup over a separately timed uncached greedy baseline and a 1.94$\times$ speedup over Fast-dLLM with dual KV caching. TDLM reaches the GSM8K
    
[^374]: NextEval：一个基于智能体的无导数优化求解器与基准测试

    NextEval: An Agent-Based Solver and Benchmark for Derivative-Free Optimization

    [https://arxiv.org/abs/2610.36553](https://arxiv.org/abs/2610.36553)

    该论文提出了NextEval，一个将大语言模型智能体与数值环境相结合的求解器与基准测试，利用LLM指导无导数优化中评估点的序贯选择，从而在有限评估预算下更有效地解决黑盒优化问题。

    

    无导数优化（DFO）处理的是导数不可用或获取代价高昂的问题。这种场景常见于基于仿真和实验的应用中，因为评估黑盒目标函数本身可能成本很高。因此，如何在有限的评估预算下，有效利用已积累的观测数据来选择信息量大的评估点，仍然是无导数优化领域的核心挑战。基于此，我们提出了NextEval求解器，这是一个基于智能体的无导数优化求解器，它整合了大语言模型（LLM）的能力来指导评估点的序贯选择。具体而言，我们构建了一个将LLM智能体与数值环境相结合的系统。该环境提供了分析历史评估结果和执行数值方法的工具，同时维护共享的评估历史记录以及特定方法的状态信息，以支持方法切换时的连续性。利用观测数据和工具反馈，

    arXiv:2610.36553v1 Announce Type: cross  Abstract: Derivative-free optimization (DFO) addresses problems where derivatives are unavailable or costly to obtain. This setting often arises in simulation-based and experimental applications, where evaluating the black-box objective can itself be costly. Thus, it remains a central challenge in DFO to effectively exploit accumulated observations to select informative evaluation points under a limited budget. In this light, we introduce the NextEval solver, an agent-based DFO solver, which integrates the capabilities of a large language model (LLM) to guide the sequential selection of evaluation points. Specifically, we establish a system that combines an LLM agent with a numerical environment. The environment provides tools for analyzing past evaluations and executing numerical methods, while maintaining a shared evaluation history and method-specific state to support continuation across method switches. Using observations and tool feedback, 
    
[^375]: 置信度并非承诺：对类型化决策模型的参考审计

    Confidence Is Not a Promise: A Reference Audit of Typed Decision Models

    [https://arxiv.org/abs/2610.36311](https://arxiv.org/abs/2610.36311)

    该审计研究表明，类型化决策模型输出的概率只许可群体层面的统计保证而非单次决策的承诺——点估计阈值在190次评估中有147次失守，Beta下界规则虽无保证却比Learn then Test裁决更多项目，而跨语言与输入噪声会轻易打破在干净英语文本上校准的准确率承诺。

    

    类型化决策模型返回的是调用方所提供选项之上的概率分布，而软件往往将这个数字当作一种保证来对待。我们测量了这一概率究竟许可了什么，将开放权重的 Laya（五个检查点）与仅能通过 API 访问的 Jev 1.13 进行了比较。一个概率所许可的是关于决策群体层面的陈述，而非关于单个决策的陈述；一个在其独立裁决的案例上承诺某准确率的门槛，只有在其流量相似的数据上检验过下界之后，才能守住这一承诺。在 190 次可交换评估中，由点估计选出的阈值在 147 次中打破了承诺，Learn then Test 在全部评估中都守住了承诺，而 Beta 下界规则在 128 次评估中平均裁决的项目多于 Learn then Test，且没有任何一次更少，但它并不具备相应的保证。在英语上校准的 Jev，在 51 个语言区域中仅有 8 个守住了 95% 的承诺。普通的输入噪声即可打破基于干净文本校准的承诺，而在探索性运行中……（原文此处截断）

    arXiv:2610.36311v1 Announce Type: cross  Abstract: Typed decision models return a probability distribution over options supplied by the caller, and software tends to act on that number as if it were a guarantee. We measure what it licenses, comparing the open-weight Laya, in five checkpoints, with Jev 1.13, available only through an API. A probability licenses a statement about groups of decisions, not about one decision, and a gate that promises an accuracy among the cases it decides alone keeps that promise only with a lower bound checked on data like its traffic. Across 190 exchangeable evaluations, a threshold chosen by point estimate breaks the promise in 147, Learn then Test keeps it in all of them, and a Beta lower-bound rule decides more items on average than Learn then Test in 128 and fewer in none, without its guarantee. Calibrated in English, Jev keeps a promise of 95% in 8 of 51 locales. Ordinary typing noise breaks a promise calibrated on clean text, and, in exploratory ru
    
[^376]: 采用双向传输注意力机制实现四分之一度分辨率的高效概率天气预报

    Efficient probabilistic weather forecasting at quarter-degree resolution with two-sided transport attention

    [https://arxiv.org/abs/2610.35545](https://arxiv.org/abs/2610.35545)

    提出Astra模型，通过双向传输注意力（Kantorovich Attention）与自特征化CRPS损失相结合，仅用约10%的训练算力即实现0.25°分辨率概率预报，在全部指标组合上超越ECMWF集合预报，且计算量降低39倍。

    

    高分辨率概率天气预报仍然计算成本高昂。我们在此提出Astra，一个在八块H200 GPU上训练的0.25°集合预报模型。它结合了两项关键技术：一是Kantorovich注意力——一种双向传输注意力机制，其中每个区域自行选择从何处读取、向何处写入信息，从而使每个区域都能以token分辨率进行信息的发送与接收；二是一种自特征化的连续排序概率评分（CRPS），它还能在模型的多尺度特征中对预报进行评分。在WeatherBench 2上，Astra在五个高空目标及第1-10天的平均CRPS上与GenCast相当，但仅使用了其硬件归一化训练算力的9.8%。经ERA5验证，其CRPS和集合平均均方根误差在全部600个变量、层次与预报时效组合上均低于ECMWF集合预报，且其CRPS在73.5%的组合上低于GenCast。一个15天预报成员所需的浮点运算量仅为GenCast GPU实现的1/39。

    arXiv:2610.35545v1 Announce Type: new  Abstract: High-resolution probabilistic weather forecasting remains computationally demanding. Here we present Astra, a 0.25$^\circ$ ensemble model trained on eight H200 GPUs. It combines Kantorovich Attention, a two-sided transport attention in which each region chooses where it reads from and writes to, so every region sends and receives at token resolution, with a self-featurised continuous ranked probability score (CRPS) that also scores forecasts in the model's multiscale features. In WeatherBench 2, Astra matches GenCast's CRPS averaged over five upper-air targets and days 1-10 with 9.8% of its hardware-normalised training compute. Verified against ERA5, its CRPS and ensemble-mean root-mean-square error are lower than the ECMWF ensemble's on all 600 variable, level and lead-time combinations, and its CRPS is lower than GenCast's on 73.5% of them. A 15-day member needs 39 times fewer floating-point operations than GenCast's GPU implementation
    
[^377]: 面向无需重训练的隐私审计的分布偏移感知分数传输方法

    Shift-aware score transport for privacy auditing without retraining

    [https://arxiv.org/abs/2610.31549](https://arxiv.org/abs/2610.31549)

    提出一种分布偏移感知的分数传输方法，通过从分布外非成员样本中学习并校正成员推断分数分布，实现了在无法重训练模型情况下的隐私审计。

    

    隐私审计通过使用成员推断攻击来建立隐私损失的下界，从而对隐私泄露进行实证评估。我们考虑一种观测式审计场景：审计者无法插入金丝雀样本、无法控制数据是否被纳入训练、也无法重新训练目标模型，而只能依赖固定的已知成员与非成员样本集合。这一场景适用于已部署的大型模型，或重训练受计算资源和访问权限限制的情况。在这种情况下，可用于审计的非成员样本的分布可能与训练数据不同，导致成员推断分数因分布偏移而产生偏差。为解决这一问题，我们利用可获得的分布外（OOD）非成员样本，估计反事实的分布内非成员分数分布。我们提出的方法从OOD非成员样本中学习数据表示与成员推断分数之间的关系，并对分数分布进行传输校正……

    arXiv:2610.31549v1 Announce Type: new  Abstract: Privacy auditing empirically assesses privacy leakage by using membership inference attacks to establish lower bounds on privacy loss. We consider an observational auditing setting in which the auditor cannot insert canaries, control data inclusion, or retrain the target model, and must instead rely on fixed sets of known members and non-members. This setting is relevant for large deployed models or when retraining is restricted by computational or access constraints. In this case, non-members available for auditing may differ in distribution from the training data, causing membership-inference scores to be skewed due to the distribution shift. We address this problem by estimating the counterfactual in-distribution non-member score distribution using the available out-of-distribution (OOD) non-members. Our proposed method learns the relationship between data representations and membership-inference scores from OOD non-members and transp
    
[^378]: MM-LeJEPA：面向多模态联合嵌入预测架构的相关高斯正则化

    MM-LeJEPA: Correlated Gaussian Regularization for Multimodal Joint-Embedding Predictive Architectures

    [https://arxiv.org/abs/2610.24681](https://arxiv.org/abs/2610.24681)

    提出MM-LeJEPA，将LeJEPA的各向同性高斯任务先验扩展为多模态相关高斯目标——各模态内部保持各向同性、音视频之间通过单一相关系数rho耦合——从而避免正则化惩罚由共享内容引发的跨模态相关性。

    

    LeJEPA表明，当对下游任务一无所知时，各向同性高斯分布可以最小化下游探针偏差的界，并通过轻量级正则化器强制实现这一目标。然而，其任务先验对所有嵌入方向一视同仁。当应用于联合的音频-视觉嵌入时，各向同性目标会惩罚由共享内容引起的跨模态相关性。我们提出MM-LeJEPA，将任务先验扩展到多模态任务，并推导出其蕴含的嵌入分布。我们将下游任务建模为两种读出方式的加权混合：一种使用来自两种模态的独立信息，另一种使用两种模态中共同的内容。在固定总方差的约束下最小化相同的界（加权Fisher信息），即可得到一个相关高斯目标：每个模态保持各向同性，音频和视频通过单一相关系数rho进行耦合。固定的白化变换使SIGReg能够强制实现这一目标分布（摘要原文在此处截断）。

    arXiv:2610.24681v2 Announce Type: replace  Abstract: LeJEPA shows that, when nothing is known about the downstream task, an isotropic Gaussian minimizes a bound on the bias of downstream probes, and enforces it with a lightweight regularizer. Its task prior, however, treats every embedding direction alike. Applied to a joint audio-visual embedding, the isotropic target penalizes the cross-modal correlation that shared content induces. We propose MM-LeJEPA, which extends the task prior to multimodal tasks and derives the embedding distribution it implies. We model downstream tasks as weighted mixtures of two readouts: one uses independent information from the two modalities, the other uses the same content from both. Minimizing the same bound, a weighted Fisher information, under a fixed total variance then gives a correlated Gaussian target: each modality stays isotropic, and audio and video are coupled by a single correlation rho. A fixed whitening transform lets SIGReg enforce this t
    
[^379]: LoopAhead：通过提前推测加速循环语言模型的解码

    LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models

    [https://arxiv.org/abs/2610.21594](https://arxiv.org/abs/2610.21594)

    LoopAhead是一个面向循环Transformer的推测解码框架，通过轻量级前瞻起草器利用早期循环状态提前预测多个未来token，并结合更深层循环的反馈筛选草稿分支，从而显著降低解码延迟。

    

    循环Transformer通过重复应用相同的Transformer层来提升参数效率。然而，生成每个token仍然涉及顺序计算和对模型权重的重复访问，导致解码延迟较高。近期的流水线自推测解码方法通过从早期循环预测中起草token，并在同一批次中在不同循环深度异步推进token来减少这种延迟，但它们未能充分利用早期循环特征实现更长的前瞻预测，且仍需花费计算来验证错误的推测分支。我们提出了LoopAhead，一个面向循环Transformer的推测解码框架，它能够更早地起草未来token，并为不同循环深度分配互补的角色。轻量级前瞻起草器（LAD）利用早期循环状态预测多个未来token，而更深层循环的反馈则帮助决定继续哪些草稿分支以及放弃哪些分支。

    arXiv:2610.21594v1 Announce Type: new  Abstract: Looped Transformers improve parameter efficiency by repeatedly applying the same Transformer layers. However, generating each token still involves sequential computation and repeated access to model weights, leading to high decoding latency. Recent pipelined self-speculative decoding methods reduce this delay by drafting tokens from early-loop predictions and asynchronously advancing tokens at different recurrent depths in the same batch, but they do not fully exploit early-loop features for longer lookahead and still spend computation verifying incorrect speculative branches. We introduce \method, a speculative decoding framework for looped transformers that enables earlier drafting of future tokens and assigns complementary roles to different recurrent depths. A lightweight lookahead drafter (LAD) predicts multiple future tokens with early-loop states, and deeper-loop feedback helps decide which draft branches to continue and which to 
    
[^380]: 用于稀疏与持续强化学习微调的注意力头排序与划分方法

    Ranking and Partitioning of Attention Heads for Sparse and Continual Reinforcement Learning Fine-tuning

    [https://arxiv.org/abs/2610.21336](https://arxiv.org/abs/2610.21336)

    该论文提出按梯度范数对注意力头排序并在任务间划分的方法，实现了语言模型的高效稀疏强化学习微调，同时减少跨任务干扰、提升持续学习中的能力保持。

    

    我们通过注意力头的排序与划分来研究语言模型的稀疏与持续强化学习微调。对于稀疏学习，我们按梯度范数对注意力头进行排序，以识别出可以被有效训练的小规模注意力头子集。对于持续学习，我们在不同任务之间划分注意力头，以减少跨任务干扰并保留先前学到的能力。在理论层面，我们将梯度范数与训练效果联系起来，并进一步刻画了为什么稀疏、分离的注意力头更新能够保持稳定。在实证方面，在数学、指令遵循和编程任务上，微调排名较高的注意力头始终优于微调排名较低的注意力头，且通常可与更密集的基线方法相媲美；同时，注意力头划分在保留适应新任务能力的前提下，提升了对旧任务的记忆保持能力。

    arXiv:2610.21336v1 Announce Type: cross  Abstract: We study sparse and continual reinforcement learning fine-tuning of language models through attention-head ranking and partitioning. For sparse learning, we rank attention heads by gradient norm to identify a small subset of heads that can be trained effectively. For continual learning, we partition heads across tasks to reduce cross-task interference and preserve previously learned capabilities. Theoretically, we relate gradient norm to training effectiveness, and further characterize why sparse, separated head updates can remain stable. Empirically, across math, instruction-following, and coding tasks, tuning higher-ranked heads consistently outperforms tuning lower-ranked ones while often matching denser baselines, and head partitioning improves retention while preserving adaptation to new tasks.
    
[^381]: 面向可变成本分布式训练的无协调负载正则化

    Coordination-Free Workload Regularization for Variable-Cost Distributed Training

    [https://arxiv.org/abs/2610.21162](https://arxiv.org/abs/2610.21162)

    提出无协调数据加载策略BCL，通过均衡各rank批次的估计成本将批次成本变异性降低高达82.8%，在无需跨rank通信或运行时修改的情况下实现最高1.343倍的训练加速。

    

    同步数据并行训练通常为每个rank分配相同数量的记录，即使记录的成本相差数个数量级。对于可变长度模型，这会将输入差异转化为空闲时间，因为每一步都必须等待本rank最昂贵的批次。我们提出了批次成本前瞻（Batch Cost Lookahead, BCL），这是一种无协调的数据加载策略，它缓冲一个有界的rank本地窗口，并将其重新分区为估计成本均衡的固定容量打包。BCL保留了训练器的记录数量契约，既不需要跨rank元数据交换，也不需要修改运行时。在基于公开工作负载分布的仿真中，启用BCL可将每个rank的估计批次成本变异性降低高达82.8%。在八块H200 GPU上对13个NeMo-RL SFT语料库的测试中，rank本地BCL比池化MFFD快1.050至1.167倍。在内部序列工作负载上的H200编译实测显示加速比达1.197至1.343倍。

    arXiv:2610.21162v1 Announce Type: cross  Abstract: Synchronous data-parallel training usually assigns every rank the same number of records, even when record costs vary by orders of magnitude. For variable-length models, this converts input variation into idle time because each step waits for its most expensive rank-local batch. We present Batch Cost Lookahead (BCL), a coordination-free data-loading policy that buffers a bounded rank-local window and repartitions it into fixed-cardinality packs with balanced estimated cost. BCL preserves the trainer's record-count contract and requires neither cross-rank metadata exchange nor runtime modification. In simulation over public workload distributions, enabling BCL reduces per-rank estimated batch-cost variability by up to 82.8%. Across 13 NeMo-RL SFT corpora on eight H200 GPUs, rank-local BCL runs 1.050 to 1.167 times faster than pooled MFFD. Compiled H200 measurements on an internal sequence workload show speedups of 1.197 to 1.343 times o
    
[^382]: 使用双曲目标条件强化学习超越1000层欧几里得网络

    Outperforming 1000 Euclidean Layers With Hyperbolic Goal-Conditioned RL

    [https://arxiv.org/abs/2610.20009](https://arxiv.org/abs/2610.20009)

    通过将对比强化学习中的欧几里得距离替换为双曲空间的测地距离，仅64层深的双曲智能体就能以超过12倍的训练速度和约13倍的参数量优势，超越1024层欧几里得网络的导航性能。

    

    将自监督对比强化学习（CRL）扩展到1000层欧几里得神经网络已经实现了最先进的目标达成性能，但其实际运行时间随深度线性增长。我们发现，改变几何结构可以用浅得多的网络实现更强的性能。这在复杂导航环境中尤为重要，因为墙壁会使路径距离与欧几里得距离产生显著偏差。在U形迷宫中，我们证明了路径越长，其与欧几里得距离的偏差就越大。双曲CRL通过将CRL对比目标中的欧几里得距离替换为双曲空间中的测地距离来解决这种不匹配问题。在困难导航任务上，归纳偏置胜过规模：深度为64的双曲智能体超越了1024层深的欧几里得网络，同时训练速度快12倍以上，参数量少约13倍。我们观察到双曲智能体的行为在质上……

    arXiv:2610.20009v1 Announce Type: new  Abstract: Scaling self-supervised contrastive reinforcement learning (CRL) to 1000-layer Euclidean neural networks has enabled state-of-the-art goal-reaching performance, yet wall-clock time scales linearly with depth. We find that changing the geometry achieves stronger performance with far shallower networks. This matters in complex navigation environments, where walls can make route distance deviate substantially from Euclidean distance. In a U-shaped maze, we show that the longer the route, the more it deviates from Euclidean distance. Hyperbolic CRL addresses this mismatch by replacing Euclidean distances in CRL's contrastive objective with geodesic distances in hyperbolic space. On hard navigation tasks, inductive bias beats scale: depth 64 hyperbolic agents outperform 1024-layer-deep Euclidean networks while training more than $12 \times$ faster and using about $13 \times$ fewer parameters. We observe that hyperbolic agents behave qualitati
    
[^383]: DT-LoRA：超越低秩适应切空间的探索

    DT-LoRA: Reaching Beyond the Tangent Space of Low-Rank Adaptation

    [https://arxiv.org/abs/2610.17730](https://arxiv.org/abs/2610.17730)

    DT-LoRA发现LoRA的更新被局限于低秩因子的切空间内而浪费了主导梯度能量的残余分量，为此提出将秩预算划分为稳定与动态分支以捕捉切空间之外的主要残余梯度方向，从而显著缩小LoRA与全量微调之间的性能差距。

    

    低秩适应（LoRA）的性能通常不及全量微调。我们通过切空间的视角来研究这一差距：分解式的更新被限制在当前低秩因子的切空间内，导致该空间之外的梯度分量未被利用。对十种代表性LoRA变体的分析表明，这些残余分量在梯度能量中占主导地位，并表现出强烈的谱集中特性。受这一发现的启发，我们提出了动态切空间LoRA（DT-LoRA），它将固定的秩预算划分为稳定分支和动态分支，以捕捉主要的残余梯度方向。我们证明这些方向构成了在正交补空间和秩约束下局部二次模型的最优更新。无矩阵的随机SVD无需显式构建残余梯度即可恢复这些方向，而受控的写回机制则保留了累积的更新，并在分配的秩预算内稳定训练过程。

    arXiv:2610.17730v2 Announce Type: replace-cross  Abstract: Low-rank adaptation (LoRA) often underperforms full fine-tuning. We investigate this gap through a tangent-space lens: factorized updates are confined to the tangent space of the current low-rank factors, leaving gradient components outside this space unexploited. An analysis of ten representative LoRA variants reveals that these residual components dominate the gradient energy and exhibit strong spectral concentration. Motivated by this finding, we propose Dynamic Tangent LoRA (DT-LoRA), which partitions a fixed rank budget into stable and dynamic branches to capture the principal residual gradient directions. We show that these directions define the optimal update of a local quadratic model under orthogonal-complement and rank constraints. Matrix-free randomized SVD recovers them without materializing the residual gradient, while controlled write-back preserves accumulated updates and stabilizes training within the allocated 
    
[^384]: IND-Eval：面向工业时间序列基础模型的评估与仿真对齐

    IND-Eval: Aligning Evaluation and Simulation for Industrial Time Series Foundation Models

    [https://arxiv.org/abs/2610.16652](https://arxiv.org/abs/2610.16652)

    本文提出强调细采样分辨率和多变量预测的工业时间序列基准IND-Eval，评估发现TimesFM-3在多数数据源上表现最优，并据此探索利用领域统计结构指导仿真器设计以缓解工业数据稀缺的问题。

    

    我们提出了IND-Eval，一个公开基准，它将跨领域的工业时间序列组织成针对特定数据源的预测任务。相对于GIFT-Eval等已有基准，它更强调更精细的采样分辨率以及更高比例的多变量预测。通过评估Chronos-2、TiRex-2和TimesFM-3，我们发现TimesFM-3在源平衡的聚合nMASE和nCRPS指标上取得了最低值，并在九个数据源中的七个上于两项指标下均处于领先；特定数据源上的例外情况进一步凸显了在模型选择时进行领域代表性评估的必要性。这些发现也促使我们改进预训练期间的领域对齐，因为真实工业数据往往过于稀缺，无法直接弥补特定领域的差距；因此，我们研究了某个领域的统计结构能否指导仿真器的设计。在一个针对两种海上油井监测场景的案例研究中，我们利用振荡器改进了通用仿真器的覆盖率……

    arXiv:2610.16652v2 Announce Type: replace  Abstract: We introduce IND-Eval, a public benchmark that organizes industrial time series across domains into source-specific forecasting tasks. Relative to established benchmarks such as GIFT-Eval, it emphasizes finer sampling resolutions and a greater prevalence of multivariate forecasting. Evaluating Chronos-2, TiRex-2, and TimesFM-3, we find that TimesFM-3 achieves the lowest source-balanced aggregate nMASE and nCRPS and leads seven of nine sources under each metric; source-specific exceptions reinforce the need for domain-representative evaluation for model selection. These findings also motivate improving domain alignment during pretraining, where real industrial data are often too scarce to close domain-specific gaps directly; we therefore investigate whether a domain's statistical structure can guide simulator design. In a case study on two offshore well-monitoring regimes, we improve a general simulator's coverage using an oscillator-
    
[^385]: 选择混合而非样本：面向大语言模型的组合式数据选择

    Pick the Mixture, Not the Samples: Combinatorial Data Selection for LLMs

    [https://arxiv.org/abs/2610.14028](https://arxiv.org/abs/2610.14028)

    提出组合式数据选择（CDS）框架和"先定领域配比、再选样本"的两阶段算法 Mixture-then-Select，通过建模样本间非加性交互与跨领域互补性来改进大语言模型微调的数据选择。

    

    arXiv:2610.14028v1 公告类型：交叉 摘要：大语言模型微调中的数据选择面临真实训练中的两个事实：数据池来自许多不同的领域，而评估则涵盖多样的任务。因此，同一样本对不同任务的帮助程度各不相同，且样本在训练过程中会相互作用，使得一个子集的价值并非各部分价值的简单相加。现有的数据选择方法在很大程度上未能解决这些现实问题。我们将这些问题形式化为组合式数据选择（CDS），这是一个将归因（如何对样本进行评分）与选择（挑选哪个子集）分离开来的框架，并对样本之间的非加性交互进行建模。在一个真实的指令微调数据池上，我们发现了显著的跨领域互补性（组合效用超过单个样本效用之和），同时也存在领域内的冗余性。受此启发，我们提出了 Mixture-then-Select，这是一种两阶段算法，首先决定从每个领域选取多少样本，然后根据归因分数对每个领域内的样本进行排序……

    arXiv:2610.14028v1 Announce Type: cross  Abstract: Data selection for LLM fine-tuning faces two facts about real training: data pools draw from many distinct domains, and evaluation spans diverse tasks. As a result, the same sample helps different tasks differently, and samples interact during training so that a subset's value is not the sum of its parts. Current data-selection methods leave these realities largely unaddressed. We formalize them as Combinatorial Data Selection (CDS), a framework that separates attribution (how samples are scored) from selection (which subset to pick) and models the non-additive interactions among samples. On a real instruction-tuning data pool, we find substantial cross-domain complementarity (joint utility exceeds the sum of singletons), alongside redundancy within domains. Inspired by this, we propose Mixture-then-Select, a two-stage algorithm that first decides how many samples to take from each domain, then ranks samples within each domain by attri
    
[^386]: SpireBench：利用《杀戮尖塔》评估智能体模型的长期战略博弈能力

    SpireBench: Evaluating Long-Horizon Strategic Play of Agentic Models with Slay the Spire

    [https://arxiv.org/abs/2610.12596](https://arxiv.org/abs/2610.12596)

    SpireBench让20个大语言模型完整游玩《杀戮尖塔》以评估长时程战略推理能力，发现前沿模型虽达到普通人类水平但远逊于专家，且随着游戏进程延长差距不断扩大，所有模型都误判长线风险，倾向保守保血而非牺牲血量换取成长。

    

    arXiv:2610.12596v1 公告类型：新论文 摘要：智能体大语言模型如今已能处理复杂任务，但针对长时程的战略推理研究仍然不足：大多数智能体基准测试短小且情节化，而且模型在长任务上的表现难以分解为存储知识、推理能力和运气。我们提出SpireBench，让模型完整地游玩商业卡牌构筑游戏《杀戮尖塔》，在该游戏中早期决策决定长期成败。在最难难度下对20个大语言模型进行测试后发现：前沿模型击败了启发式基线，达到普通人类玩家的平均水平，但仍远远落后于专家玩家。这一差距随着单局进程的延长而扩大：最强的模型在第一幕的胜率与专家相当，但随后逐渐落后。区分强弱模型的关键在于它们打好每一场战斗的能力；而所有模型在整个局中都会误判风险，倾向于保留生命值而非花费生命值来换取成长。对游戏中所有术语进行全面且自洽的重命名实验表明……（摘要至此截断）

    arXiv:2610.12596v1 Announce Type: new  Abstract: Agentic large language models now tackle complex tasks, yet strategic reasoning over long horizons is under-studied: most agentic benchmarks are short and episodic, and performance on long tasks is hard to dissect into stored knowledge, reasoning and luck. We introduce SpireBench, in which models play the complete commercial deck-builder Slay the Spire (StS), where early decisions decide long-term success. Across 20 large language models (LLMs) at the game's highest difficulty, frontier models beat heuristic baselines and match the average human player but remain far behind experts. This gap widens as the run lengthens: the strongest models win the first act as often as experts, then fall behind. What separates strong models from weak is how well they play each fight; all of them misjudge risk over a run, preserving health rather than spending it to grow stronger. A comprehensive, self-consistent renaming of every game term shows that pa
    
[^387]: 任意时刻有效的基于模拟的假设检验

    Anytime-valid simulation-based hypothesis testing

    [https://arxiv.org/abs/2610.08210](https://arxiv.org/abs/2610.08210)

    本文针对只能获得模拟样本而无解析密度的假设检验问题，构造了 e 检验鞅，实现了任意时刻有效的一类错误控制、几何衰减的二类错误界和渐近满功效的序贯检验。

    

    对于给定的独立同分布数据 $(X_t)_{t \in \mathbb{N}} \sim Q$，我们研究如下假设检验问题：$H_0: Q = P_0$ 对 $H_1: Q = P_1$，其中 $P_0$ 和 $P_1$ 是两个不同的模型概率分布。与标准设定中给定解析密度函数 $p_0$ 和 $p_1$ 不同，本文考虑的是无密度设定，即我们只能获得独立同分布的模拟样本 $(Z^0_t)_{t \in \mathbb{N}} \sim P_0$ 和 $(Z^1_t)_{t \in \mathbb{N}} \sim P_1$。针对这种基于模拟的假设检验设定，我们构造了一个 e 检验鞅，由此得到的序贯检验具有任意时刻有效的一类错误保证、近似增长最优性、几何衰减的二类错误界以及渐近功效为 1。我们构造中使用的大多数要素都是众所周知概念的变体。本文的价值在于以紧凑的方式呈现了一种有效的、任意时刻有效的无密度模拟假设检验解决方案。

    arXiv:2610.08210v1 Announce Type: cross  Abstract: For a given data distribution $(X_t)_{t \in \mathbb{N}} \sim Q$ i.i.d., we investigate the hypothesis testing problem: $H_0: Q = P_0$ vs. $H_1: Q = P_1$, for two different model probability distributions $P_0$ and $P_1$. In contrast to the standard setting, where analytic densities $p_0$ and $p_1$ are given, here, we consider the density-free setting, where we only have access to i.i.d. simulations $(Z^0_t)_{t \in \mathbb{N}} \sim P_0$ and $(Z^1_t)_{t \in \mathbb{N}} \sim P_1$. For this simulation-based hypothesis testing setting, we construct an e-test martingale, resulting in a sequential test with anytime-valid type-I error guarantees, approximate growth optimality, geometrically decaying type-II error bounds, and asymptotic power one. Most ingredients used in our constructions are variants of well known concepts. The value of this paper lies in the compact presentation of an effective, anytime-valid solution for the density-free si
    
[^388]: ZeroMAG：面向即插即用脑电基础模型的零样本多模态适配器生成

    ZeroMAG: Zero-Shot Multimodal Adapter Generation for Plug-and-Play EEG Foundation Models

    [https://arxiv.org/abs/2610.03546](https://arxiv.org/abs/2610.03546)

    ZeroMAG提出了一种零样本多模态适配器生成框架，无需目标标签或目标端优化，即可利用无标注数据为冻结的脑电基础模型自动生成多模态适配器，实现向异构多模态记录的即插即用扩展。

    

    脑电基础模型（EFM）能够从大规模脑电数据中捕获可复用的知识，而许多脑电记录还同时包含伴随的生理信号，这些信号提供了仅基于脑电接口之外的补充信息。面临的挑战在于：如何在保持预训练知识的同时，通过从无标注目标数据中推断出的适配，将脑电基础模型扩展到异构的多模态记录上。我们提出了ZeroMAG，一个零样本多模态适配器生成框架，它利用无标注的目标记录来扩展冻结的脑电编码器和预测头，无需目标标签，也无需在目标端进行优化。在ZeroMAG的整个流程中，目标数据集完全不参与任何模型训练和选择。ZeroMAG围绕一个配置不变的适配器来组织伴随模态，从无标注记录和任务上下文构建模态-受试者-任务条件，并在函数约束的隐空间中生成适配器权重

    arXiv:2610.03546v1 Announce Type: new  Abstract: EEG foundation models (EFMs) capture reusable knowledge from large-scale EEG data, while many EEG recordings also include companion physiological signals that provide complementary information beyond the EEG-only interface. The challenge is to preserve this pretrained knowledge while extending the EFM to heterogeneous multimodal recordings through an adaptation inferred from unlabeled target data. We introduce ZeroMAG, a zero-shot multimodal adapter generation framework that extends a frozen EEG encoder and prediction head using unlabeled target recordings, without target labels or target-side optimization. The target datasets are held out from all model training and selection in the ZeroMAG pipeline. ZeroMAG organizes companion modalities around a configuration-invariant adapter, constructs a modality-subject-task condition from unlabeled recordings and task context, and generates adapter weights in a function-constrained latent space l
    
[^389]: 可调控的覆盖保证：面向强化学习驱动的硬件感知神经架构搜索的在线保形校准

    Coverage You Can Steer: Online Conformal Calibration for RL-Driven Hardware-Aware NAS

    [https://arxiv.org/abs/2610.03127](https://arxiv.org/abs/2610.03127)

    针对强化学习搜索中候选分布漂移破坏保形预测覆盖保证的问题，本文提出用自适应保形推断的在线反馈控制替代一次性分位数估计，使剪枝过滤器的覆盖率可被单调、可复现地调控，从而在硬件感知NAS中恢复了对任意序列的分布无关保证。

    

    硬件感知神经架构搜索（NAS）的主要瓶颈在于评估成本：每个候选架构都必须先经过训练才能获知其奖励。保形预测过滤器通过剪除预测奖励上界未达阈值的候选来削减这一成本，并提供无分布保证——被错误丢弃的候选比例至多为 δ。然而该保证假设校准候选与测试候选之间满足可交换性，而外围的强化学习（RL）循环恰恰违反了这一假设：策略生成的候选随搜索推进不断改进，且在逐层构建过程中每个回合内部也会发生漂移。我们用在线反馈控制（自适应保形推断 Adaptive Conformal Inference，包含免调参、局部自适应及分组条件化等变体）取代一次性分位数估计，恢复了可调控的覆盖保证：只需设定目标覆盖率，即可对任意序列单调且可复现地实现该覆盖率。在三种神经网络架构族上……

    arXiv:2610.03127v1 Announce Type: new  Abstract: Hardware-aware neural architecture search (NAS) is dominated by evaluation cost: every architecture must be trained before its reward is known. Conformal-prediction filters cut this cost by pruning candidates whose predicted-reward upper bound misses a threshold, with a distribution-free guarantee that at most a fraction $\delta$ are wrongly discarded. That guarantee assumes exchangeability between calibration and test candidates, which the surrounding reinforcement-learning (RL) loop violates: the policy's proposals improve as search proceeds and, in layer-by-layer construction, shift within every episode. We replace one-shot quantile estimation with online feedback control (Adaptive Conformal Inference, with tuning-free, locally-adaptive, and group-conditional variants), restoring steerable coverage: dialing the target delivers it, monotonically and reproducibly, for arbitrary sequences. Across three neural-network architecture familie
    
[^390]: 面向规划的保持通勤时间世界模型学习

    Learning Commute-Time-Preserving World Models for Planning

    [https://arxiv.org/abs/2610.01373](https://arxiv.org/abs/2610.01373)

    本文发现现有自监督学习方法为防止表示坍塌而采用的各向同性正则化会破坏通勤时间保持所必需的特征值相关缩放，进而提出保持通勤时间的世界模型（CTWM），使智能体能够更准确地在潜空间中进行规划。

    

    世界模型使智能体能够在潜空间中进行规划，即选择最能缩短与给定目标状态之间距离的动作序列。因此，规划可以从这样的潜空间表示中受益——其距离能够反映环境中的通勤时间。图拉普拉斯算子的谱嵌入空间正好提供了这样一种表示，前提是它遵循一种特定的与特征值相关的缩放。遗憾的是，在大型连续环境中实例化图拉普拉斯算子是难以实现的。自监督学习为大规模获得这种保持通勤时间的嵌入提供了一条自然的途径。然而，本文表明，现有方法通常通过鼓励各向同性的表示来防止表示坍塌，这往往会破坏这种“正确的”与特征值相关的缩放，从而导致对通勤时间的不准确表示。为解决这一问题，我们提出了保持通勤时间的世界模型（CTWMs），它将潜在位移（latent displacement）……（摘要原文在此处截断）

    arXiv:2610.01373v1 Announce Type: new  Abstract: World models allow agents to plan in latent space by choosing a sequence of actions that most reduces the distance to a given goal state. Thus, planning can benefit from latent representations whose distances mirror commute-times in the environment. The spectral embedding space of the graph Laplacian provides such a representation, if it obeys a specific eigenvalue-dependent scaling. Unfortunately, instantiating the graph Laplacian is intractable in large, continuous environments. Self-supervised learning offers a natural route to such commute-time-preserving embeddings at scale. However, here we show that existing methods, which commonly encourage isotropic representations to prevent representational collapse, tend to degrade the "correct" eigenvalue-dependent scaling, leading to an inaccurate representation of commute times. To address this problem, we introduce Commute-Time-Preserving World Models (CTWMs), combining a latent displacem
    
[^391]: 学习隐写术容易，学习隐写式推理很难

    Learning Steganography Is Easy, Learning Steganographic Reasoning Is Hard

    [https://arxiv.org/abs/2609.39838](https://arxiv.org/abs/2609.39838)

    该论文通过对比强化学习、上下文学习和监督微调三种引导方法发现，模型较容易学会隐写传信和编码推理这两种相邻能力，而学会完全隐藏推理过程的隐写式推理则困难得多（通常仅在监督微调下才能习得），这对依赖思维链监控的AI安全方案具有重要意义。

    

    arXiv:2609.39838v1 公告类型：新论文 摘要：思维链监控作为AI监督与控制的一种方法，正受到隐写式推理可能性的威胁——即大语言模型将其推理过程隐藏在看似无害的文本之中。两种相邻的能力——隐写传信（传递一条隐藏的消息）和编码推理（以难以辨识但并未隐藏的格式进行推理）——已被证明会在真实训练流程中出现的训练压力下自发涌现，例如针对监控器的强化学习。这表明隐写式推理也可能作为训练的意外副作用而出现。本文比较了模型在三种引导方法（强化学习、上下文学习和监督微调SFT）下学习隐写式推理与这两种相邻能力的难易程度。对于大多数任务，模型只有在监督微调下才能学会隐写式推理，而它们学习隐写传信和编码推理则相对容易。

    arXiv:2609.39838v1 Announce Type: new  Abstract: Chain-of-thought monitoring as an approach for AI oversight and control is threatened by the possibility of steganographic reasoning, where LLMs conceal their reasoning inside innocuous-looking text. Two neighbouring capabilities, steganographic messaging (passing a concealed message) and encoded reasoning (reasoning in an illegible but unconcealed format), have already been shown to emerge under training pressures that occur in real pipelines, such as reinforcement learning against monitors. This suggests that steganographic reasoning too might arise as an unintended side effect of training. Here, we compare how easily models learn steganographic reasoning and these two neighbouring capabilities across three elicitation methods: reinforcement learning, in-context learning, and supervised fine-tuning (SFT).   For most tasks, models learn steganographic reasoning only under SFT, while they learn steganographic messaging and encoded reason
    
[^392]: 加速器选择还不够：在云端TPU上进行AlphaFold2推理

    Accelerator Choice Is Not Enough: AlphaFold2 Inference on Cloud TPUs

    [https://arxiv.org/abs/2609.34818](https://arxiv.org/abs/2609.34818)

    仅选择TPU等加速器并不足够，软件层的配置（如使用JAX的pmap将查询映射到多颗芯片）才能真正释放AlphaFold2在云端TPU上的硬件性能优势。

    

    AlphaFold2是用JAX编写的，因此相同的推理代码无需修改即可在CPU、GPU和Google Cloud TPU上编译并运行。这种可移植性使得加速器的选择看起来像是用户需要做出的主要决策。我们证明事实并非如此。我们在Colab CPU运行时、NVIDIA T4 GPU以及专用的八芯片Cloud TPU v5e切片上运行同一AlphaFold2推理工作负载，发现TPU具有巨大的硬件优势——在同一测量活动中，单芯片稳态下每次调用仅需0.47秒，而T4需要13.1秒——但同时发现软件层在三个方面决定了用户实际能获得多少这一优势。默认执行路径仅使用八颗芯片中的一颗，按标价计算，闲置容量使得该切片每次预测的成本与GPU大致相当。使用JAX的vmap进行批处理始终无法超过单查询吞吐量，而使用JAX的pmap将查询映射到多颗芯片上，可使八颗芯片在匹配条件下获得单芯片6.5-7.9倍的吞吐量。

    arXiv:2609.34818v2 Announce Type: replace-cross  Abstract: AlphaFold2 is written in JAX, so the same inference code compiles and runs unchanged on CPUs, GPUs and Google Cloud TPUs. That portability makes the accelerator look like the main decision a user has to make. We show that it is not. Running one AlphaFold2 inference workload across a Colab CPU runtime, an NVIDIA T4 GPU and a dedicated eight-chip Cloud TPU v5e slice, we find a large hardware advantage for the TPU, 0.47 s per call in steady state on a single chip against 13.1 s on the T4 in the same measurement campaign, and three ways in which the software layer decides how much of it a user actually gets. The default execution path uses one chip of the eight, and at list prices the idle capacity makes the slice cost about as much per prediction as the GPU. Batching with JAX's vmap never exceeds single-query throughput, while mapping queries across chips with JAX's pmap gives eight chips 6.5-7.9x the throughput of one on a matche
    
[^393]: 关于区间遗憾与动态遗憾之间关系的研究

    On the Relation Between Interval Regret and Dynamic Regret

    [https://arxiv.org/abs/2609.34423](https://arxiv.org/abs/2609.34423)

    本文通过构造困难实例证明，具有最优区间遗憾的算法并不能自动获得最优动态遗憾，从而反驳了“局部保证蕴含全局保证”的猜想，揭示了这两种遗憾度量之间的本质区别。

    

    非平稳在线学习受到了广泛关注，因为标准的静态遗憾不足以指导变化环境中的算法设计。为了解决这一局限性，两个代表性指标在互补方向上强化了静态遗憾：区间遗憾衡量每个局部时间区间上的静态遗憾，动态遗憾衡量相对于时变比较器的全局性能。先前的工作通常认为区间遗憾更强，直觉上期望局部保证能蕴含全局保证。这导致了一个猜想：具有最优区间遗憾的算法应该能自动获得最优动态遗憾。我们反驳了这种度量层面蕴含关系的直觉。我们构造了困难实例，证明具有最优区间遗憾的算法无法实现最优动态遗憾，这一结果对凸损失和曲率损失（包括指数凹和强凸）均成立。

    arXiv:2609.34423v2 Announce Type: replace  Abstract: Non-stationary online learning has attracted much attention, as the standard static regret is inadequate to guide algorithm design in changing environments. To address this limitation, two representative metrics strengthen static regret in complementary directions: interval regret, which measures static regret over every local time interval, and dynamic regret, which measures global performance against time-varying comparators. Prior work often regards interval regret as stronger, intuitively expecting local guarantees to imply global ones. This has led to the conjecture that an algorithm with optimal interval regret should automatically attain optimal dynamic regret, albeit with changing comparators.   We refute the intuition of a metric-level implication. We construct hard instances where an algorithm with optimal interval regret fails to achieve optimal dynamic regret, for both convex and curved losses (including exp-concave and s
    
[^394]: EntroPack：任意比特率下快速准确的熵编码权重压缩

    EntroPack: Fast and Accurate Entropy-Coded Weight Compression at Arbitrary Bitrates

    [https://arxiv.org/abs/2609.34185](https://arxiv.org/abs/2609.34185)

    EntroPack通过将行归一化E8格点量化与格点坐标条件概率模型相结合，在无需激活校准或微调的情况下实现任意目标比特率下快速准确的熵编码权重压缩，并借助独立可解码分块与融合符号解码在GPU上高效重建权重。

    

    权重压缩有助于大型神经网络适应部署时的内存预算，但常见的固定宽度格式只能提供粗粒度的存储选择。熵编码支持更精细的比特率，但最终大小取决于量化后的权重分布和编码开销。要利用这种灵活性，需要准确的比特率选择以及用于推理的高效权重重建。我们提出了EntroPack，一种支持任意目标比特率的熵编码权重压缩器，且无需激活校准或微调。它将行归一化的E8格点量化与格点坐标的条件概率模型相结合，通过采样存储估计来选择量化分辨率，而无需重复进行完整的编码流程。最终的格点坐标以独立可解码的分块形式进行熵编码，从而支持快速的融合符号解码以及在GPU上的数值权重重建。EntroPack支持浮点型与整型……（原文在此处截断）

    arXiv:2609.34185v2 Announce Type: replace-cross  Abstract: Weight compression helps large neural networks fit deployment memory budgets, but common fixed-width formats offer only coarse storage choices. Entropy coding supports finer rates, yet the achieved size depends on the quantized weight distribution and coding overhead. Exploiting this flexibility requires accurate rate selection and efficient weight reconstruction for inference. We present EntroPack, an entropy-coded weight compressor that supports arbitrary target bitrates without activation calibration or fine-tuning. It combines row-normalized $E_8$ lattice quantization with a conditional probability model of lattice coordinates. Sampled storage estimates select the quantization resolution without repeated full-stream encoding. The final coordinates are entropy-coded in independently decodable tiles, enabling fast, fused symbol decoding and numerical weight reconstruction on the GPU. EntroPack supports floating-point and inte
    
[^395]: 模型铸造与低参数门控：迈向更稀疏激活的前馈网络

    Model Casting and Low-Parameter Gating: Towards More Sparsely Activated FFNs

    [https://arxiv.org/abs/2609.31975](https://arxiv.org/abs/2609.31975)

    该论文提出模型铸造中期训练方案与LoPA低参数门控FFN设计，通过可控的稀疏激活前馈网络突破3倍FLOP节省上限，在CPU和GPU上实现显著的实测推理加速。

    

    我们提出了模型铸造，这是一种中期训练方案，可在任意模型规模下将前馈网络（FFN）的激活大幅稀疏化至可控的稀疏度目标，从而实现显式的质量-计算量权衡。采用该策略，在推理时我们首先计算门控输出，然后利用其稀疏性跳过另外两个FFN矩阵的计算，将FLOP数量减少多达3倍。虽然这一理论加速是上限，但我们的稀疏内核将这些理论节省转化为实测的CPU和GPU加速。随后，我们引入LoPA门控，这是一种新的FFN设计，能够提升最大理论加速。其低FLOP参数化方式通过向门控矩阵（其计算保持密集）分配比另外两个FFN矩阵（其计算受益于激活稀疏性）更少的FLOP和参数，突破了3倍的上限。我们考虑了三种情况：（i）稀疏化标准

    arXiv:2609.31975v2 Announce Type: replace  Abstract: We introduce model casting, a mid-training recipe that drastically sparsifies feed-forward network (FFN) activations to a controllable sparsity target at any model scale, enabling an explicit quality-compute trade-off. With this strategy, at inference time, we first compute the gating output, then exploit its sparsity to skip computations in the other two FFN matrices, reducing the FLOP count by up to 3x. While this theoretical speedup is an upper bound, our sparse kernels translate these theoretical savings into measured CPU and GPU speedups.   We then introduce LoPA Gating, a new FFN design that lifts the maximum theoretical speedup. Its low-FLOPs parameterization overcomes the 3x cap by allocating fewer FLOPs and parameters to the gating matrix, whose computation remains dense, than to the other two FFN matrices, whose computation benefits from activation sparsity.   We consider three cases: (i) sparsifying the FFNs of a standard 
    
[^396]: SMARtCARE：面向有界自主临床决策支持的隐私保护智能体AI系统

    SMARtCARE: Privacy-Preserving Agentic AI Systems for Bounded-Autonomy Clinical Decision Support

    [https://arxiv.org/abs/2609.31763](https://arxiv.org/abs/2609.31763)

    SMARtCARE提出了一种四状态有界自主临床决策支持架构，通过患者既往轨迹的有损六通道指纹来检测与既往恶化模式相似的生命体征漂移，仅在临床医生授权下才执行完整记录检索，从而在保护隐私的同时弥补长上下文系统遗漏病史的问题。

    

    长上下文临床AI系统在既往入院记录超出当前推理上下文范围时，可能会遗漏相关的患者病史。在ICU监测中，即使早期生命体征漂移与既往的恶化模式相似，也可能因其超出上下文而显得无特异性。SMARtCARE通过一种四状态临床决策支持架构来填补这一空白：稳定态、元认知态、辅助态和受控态（撤销态）。SMARtCARE不会自动检索既往记录，而是使用患者既往轨迹的有损六通道指纹。当当前漂移与该指纹匹配且既往记录不在上下文中时，系统会发起元认知升级以供临床医生审查；完整检索仅在临床医生于辅助态中采取行动时才会发生。系统还设计了患者身份守卫，以在数据加载、日志记录和审计层强制执行正确的身份归因。评估结合了一项合成蒙特卡洛研究（摘要在此处被截断）

    arXiv:2609.31763v1 Announce Type: cross  Abstract: Long-context clinical AI systems can miss relevant patient history when prior admissions fall outside the active reasoning context. In ICU monitoring, this can cause early vital-sign drift to appear nonspecific even when it resembles a prior deterioration pattern. SMARtCARE addresses this gap through a four-state clinical decision-support architecture: Stable, Meta-cognitive, Assisted, and Regulated (Revoked). Rather than automatically retrieving prior records, SMARtCARE uses a lossy six-channel fingerprint of the patient's prior trajectory. When current drift matches that fingerprint and the prior record is absent from context, the system raises a Meta-cognitive escalation for clinician review; full retrieval occurs only through clinician action in the Assisted state. A patient-identity guard is designed to enforce correct attribution across data loading, logging, and audit layers. Evaluation combines a synthetic Monte Carlo study tha
    
[^397]: ELF-REG：将连续扩散语言模型扩展至推理任务

    ELF-REG: Scaling Continuous Diffusion Language Models to Reasoning Tasks

    [https://arxiv.org/abs/2609.29102](https://arxiv.org/abs/2609.29102)

    提出ELF-REG方法，利用冻结自回归教师模型的表示对齐与纠缠（REPA+REG）监督，成功将全连续扩散语言模型扩展至数学推理与代码生成任务，性能超越同规模扩散语言模型。

    

    全连续扩散语言模型（dLMs）对连续表示进行去噪而无需中间离散化，并在最后一步并行解码所有响应token。它们在具有挑战性的推理任务上的性能表现，尚未像自回归（AR）大语言模型和掩码扩散语言模型那样得到充分验证。我们将嵌入式语言流（ELF）扩展到GSM8K、MATH-500、HumanEval和MBPP上的数学推理与代码生成任务。我们提出了ELF-REG，它通过表示对齐与纠缠（REPA+REG）来改进学习，其中冻结的AR教师模型监督中间去噪器特征，并提供一个与响应联合去噪的全局表示。ELF-REG-L在64次网络函数评估（NFE）下于GSM8K上达到55.96%的pass@1，在128次NFE下于MATH-500上达到13.39%、HumanEval上达到22.56%。它在GSM8K和代码任务上的pass@1优于所评估的同规模扩散语言模型，并将MATH-500的pass@1从……（摘要原文在此处被截断）

    arXiv:2609.29102v1 Announce Type: new  Abstract: Fully continuous diffusion language models (dLMs) denoise continuous representations without intermediate discretization, then decode all response tokens in parallel at the final step. Their performance on challenging reasoning tasks remains less established than that of autoregressive (AR) LLMs and masked dLMs. We scale Embedded Language Flows (ELF) to mathematical reasoning and code generation on GSM8K, MATH-500, HumanEval, and MBPP. We introduce ELF-REG, which improves learning with representation alignment and entanglement (REPA+REG), where a frozen AR teacher supervises intermediate denoiser features and supplies a global representation that is jointly denoised with the response. ELF-REG-L achieves 55.96% pass@1 on GSM8K at 64 network function evaluations (NFE), and 13.39% on MATH-500 and 22.56% on HumanEval at 128 NFE. It outperforms the evaluated comparable-scale dLMs in pass@1 on GSM8K and code, and improves MATH-500 pass@1 from 
    
[^398]: 面向多电网潮流的分层图神经网络：跨运行场景的泛化能力

    Towards Hierarchical GNNs for multi-grid power flow: generalization across operating scenarios

    [https://arxiv.org/abs/2609.26603](https://arxiv.org/abs/2609.26603)

    该论文提出在GENCO校正网络中引入分层潜在通信模块，通过Kron简化和Quotient构建两种简化图在不同电网间交换信息，显著提升了多电网潮流GNN模型对未见运行场景的泛化能力，其中Kron方法将电压误差降低了85.0%。

    

    分层潜在通信提升了多电网潮流模型对新运行场景的泛化能力。该模块在基于GENCO的校正网络中通过两个简化图交换信息。我们在三种电网拓扑上进行了200个epoch的初步训练，比较了基于Kron导出的传输方法、同锚点Quotient构建方法以及平坦骨干网络，每个模型使用三个初始化随机种子。评估采用每个电网200个新生成的预选场景。在训练拓扑上，Kron方法将宏观族群平衡电压误差从5.660 ± 0.899降至0.851 ± 0.110：相比Flat GENCO降低了85.0%，相比达到1.235 ± 0.225的Quotient降低了31.0%。在所有三个随机种子中，两种分层模型在每个训练拓扑上都优于基于训练解拟合的逐母线均值方法。这些结果表明在所研究的拓扑内实现了跨运行场景的泛化。

    arXiv:2609.26603v1 Announce Type: new  Abstract: Hierarchical latent communication improves the generalization of a multi-grid power-flow model to new operating scenarios. The module exchanges information through two reduced graphs within a GENCO-based corrective network. We compare Kron-derived transports, a same-anchor Quotient construction and a flat backbone in preliminary trainings of 200 epochs on three grid topologies, with three initialization seeds per model. Evaluation uses 200 newly generated, preselected scenarios per grid. On the training topologies, Kron reduces the macro family-balanced voltage error from 5.660 +- 0.899 to 0.851 +- 0.110: an 85.0% reduction relative to Flat GENCO and 31.0% relative to Quotient, which reaches 1.235 +- 0.225. Both hierarchical models outperform a per-bus mean fitted on training solutions on every training topology in all three seeds. These results demonstrate generalization across operating scenarios within the studied topologies, with one
    
[^399]: 神经逼近与极小极大回归中网络规模与参数幅值之间的最优权衡

    Optimal Tradeoffs Between Network Size and Parameter Magnitude in Neural Approximation and Minimax Regression

    [https://arxiv.org/abs/2609.25710](https://arxiv.org/abs/2609.25710)

    本文建立了固定深度神经网络中网络宽度与参数幅值之间的最优权衡，证明使用有界1-Lipschitz二分-三角激活函数逼近β-Hölder类的最优误差率为[N²log(eNT)]^(-β/d)，且该速率对所有固定全局Hölder激活函数均匹配下界。

    

    神经网络的统计精度取决于其逼近能力以及从数据中拟合的函数类的复杂度。虽然增加网络规模是改善逼近的自然途径，但参数幅值提供了另一种资源，其在这两方面的作用必须被量化。我们使用一个初等的有界1-Lipschitz二分-三角激活函数，在固定深度下建立了尖锐的宽度-幅值权衡。对于[0,1]^d上的单位β-Hölder球（0<β≤1），当网络宽度满足N≥2d+3且参数幅值以T≥1为界时，最优L^p逼近误差（0<p<∞）的阶为[N²log(eNT)]^(-β/d)。对于每个固定的全局Hölder激活函数，均成立匹配的下界；其Hölder指数只影响常数而不影响速率。在有界设计密度和独立中心化亚高斯噪声条件下，在该函数类上的近似最小二乘……

    arXiv:2609.25710v1 Announce Type: cross  Abstract: The statistical accuracy of neural networks depends on both their approximation power and the complexity of the class fitted from data. While increasing network size is a natural way to improve approximation, parameter magnitude provides another resource whose role must be quantified in both respects. We establish a sharp width--magnitude tradeoff at fixed depth using one elementary bounded $1$-Lipschitz Dyadic--Triangular Activation. For the unit $\beta$-H\"older ball on $[0,1]^d$ with $0<\beta\leq1$, the optimal $L^p$ approximation error for $0<\infty$ is of order $[N^2\log(eNT)]^{-\beta/d}$ when the network width satisfies $N\geq2d+3$ and the parameter magnitudes are bounded by $T\geq1$. Matching lower bounds hold for every fixed globally H\"older activation; its H\"older exponent affects the constants but not the rate. Under bounded design densities and independent centered sub-Gaussian noise, approximate least squares over the ful
    
[^400]: 使用文本优化将潜意识学习效应言语化

    Verbalizing Subliminal Learning Effects Using Text Optimization

    [https://arxiv.org/abs/2609.16927](https://arxiv.org/abs/2609.16927)

    本文提出SALVE方法，利用文本优化技术将蒸馏数据中隐藏传递的教师模型潜意识学习效应转化为清晰可读的提示词，为检测这一新型数据投毒风险提供了有效手段。

    

    潜意识学习是一种现象，即蒸馏数据集会传递教师模型的某些特征，而这些特征并未清晰地编码在数据集本身中。这给模型开发带来了新的挑战，并产生了数据投毒的新风险。在本工作中，我们使用文本优化来检测潜意识学习效应，并将其描述为清晰可读的提示词。来自提示教师模型的潜意识学习启发了我们的方法。我们观察到这是上下文蒸馏的一种特殊情况，并利用这一观察从理论上证明，提示式潜意识学习数据集能够唯一确定教师的提示词。我们将恢复该提示词的问题归结为一个文本优化问题，并提出了一种近似求解该问题的方法。我们的方法SALVE（搜索辅助潜在言语化，Search-Aided Latent Verbalization）通过优化软提示词、查询同一模型将其言语化为文本，并使用束搜索使言语化过程更加可靠。

    arXiv:2609.16927v1 Announce Type: cross  Abstract: Subliminal learning is a phenomenon in which a distillation dataset transmits traits from the teacher model that are not legibly encoded in the dataset itself. This introduces a new challenge for model development and creates new risks from data poisoning. In this work, we use text optimization to detect subliminal learning effects and describe them as legible prompts. Subliminal learning from a prompted teacher motivates our approach. We observe that this is a special case of context distillation and leverage this observation to show that, in theory, the prompted subliminal learning dataset identifies the teacher's prompt. We reduce recovering this prompt to a text optimization problem and present a method to approximately solve it. Our method, SALVE (Search-Aided Latent Verbalization), optimizes a soft prompt, queries the same model to verbalize it as text, and uses beam search to make the verbalization reliable. In the standard subl
    
[^401]: 可组合CXL内存作为面向大语言模型服务的Kubernetes原生共享内存

    Composable CXL Memory as a Kubernetes-Native Shared Memory for LLM Serving

    [https://arxiv.org/abs/2609.10790](https://arxiv.org/abs/2609.10790)

    该论文提出了一个Kubernetes DRA驱动程序，将可组合CXL内存转化为可调度的集群共享内存资源，用于大语言模型服务中跨节点KV缓存重用，无需外部元数据服务即可将首Token延迟降低最高36.6倍。

    

    我们提出了一种Kubernetes动态资源分配（DRA）驱动程序，使可组合的CXL内存成为可调度的集群资源，并评估了由此产生的共享内存层在大语言模型服务中实现跨节点KV缓存重用的效果。该驱动程序按需组合CXL内存区域，将其作为DAX设备在每台参与的主机上实例化，并通过单一的容器设备接口（CDI）名称将其注入到Pod中，使得不同节点上的Pod可以访问同一物理区域。面向vLLM/llm-d的共享内存连接器将该区域用作KV缓存层，并在共享介质内部嵌入槽位目录，从而无需外部元数据服务。在一个配备512 GiB CXL设备的双节点集群上，使用Qwen2.5-7B-Instruct模型的实验表明，跨节点前缀重用在95.4%–99.5%的外部命中率下将首Token生成时间（TTFT）降低了5.5倍至36.6倍，而节点本地缓存层（GPU前缀缓存、CPU-DRAM卸载）则只能回退到完全重新计算。

    arXiv:2609.10790v1 Announce Type: cross  Abstract: We present a Kubernetes Dynamic Resource Allocation (DRA) driver that makes composable CXL memory a schedulable cluster resource, and evaluate the resulting shared-memory tier for cross-node KV-cache reuse in LLM serving. The driver composes CXL regions on demand, materializes them as DAX devices on each participating host, and injects them into pods under a single Container Device Interface (CDI) name so that pods on different nodes access the same physical region. A shared-memory connector for vLLM/llm-d uses that region as a KV-cache tier with a slot directory embedded inside the shared medium, which eliminates the need for an external metadata service. On a two-node cluster with a 512\,GiB CXL appliance and Qwen2.5-7B-Instruct, cross-node prefix reuse reduces TTFT by 5.5$\times$--36.6$\times$ at an external hit rate of 95.4--99.5\,\%, while node-local tiers (GPU prefix caching, CPU-DRAM offload) fall back to full recompute. The sha
    
[^402]: PhysSAE：基于稀疏自编码器的机制可解释性研究

    PhysSAE: Mechanistic Interpretability with Sparse Autoencoders

    [https://arxiv.org/abs/2609.07061](https://arxiv.org/abs/2609.07061)

    提出了PhysSAE框架，通过在PINN倒数第二层激活上训练稀疏自编码器并直接在隐藏状态上做因果干预，发现了与物理可观测量高度对齐且因果足迹更加空间集中的可解释物理特征。

    

    物理信息神经网络（PINNs）将偏微分方程（PDE）残差嵌入到神经网络训练中，但其内部表示仍然是不透明的：我们不知道其隐藏层编码了哪些物理特征，也不清楚这些特征是否具有局部化的因果作用。我们提出了PhysSAE，这是一个机制可解释性框架，它在PINN倒数第二层的激活上训练过完备稀疏自编码器（SAEs），并通过直接对原始冻结隐藏状态进行因果干预来评估字典原子：h_cf = h - α z_k d_k，从而完全绕过SAE解码器。在六个PDE家族上，每个家族使用3个PINN种子和3个SAE种子——我们证明：(i) 我们发现的SAE原子与独立定义的物理可观测量对齐（最大Pearson |r|=0.951，始终远大于置换零假设）；(ii) 顶部对齐原子消融所产生的因果足迹在空间集中度上比PCA或ICA干预高1.2–4.2倍。

    arXiv:2609.07061v1 Announce Type: new  Abstract: Physics-Informed Neural Networks (PINNs) embed PDE residuals into neural network training, but their internal representations remain opaque: it is unknown what physical features their hidden layers encode or whether those features have a localized causal role. We present PhysSAE, a mechanistic interpretability framework that trains overcomplete sparse autoencoders (SAEs) on PINN penultimate-layer activations and evaluates dictionary atoms through direct causal intervention in the original frozen hidden state: $h_{\mathrm{cf}} = h - \alpha z_k d_k$, bypassing the SAE decoder entirely. Across six PDE families, with 3 PINN seeds and 3 SAE seeds each---we show that (i) Our discovered SAE atoms align with independently-defined physical observables (max Pearson $|r|=0.951$, always $\gg$ permutation null), (ii) the causal footprint of top-aligned atom ablation is 1.2--4.2$\times$ more spatially concentrated canonical than PCA or ICA interventio
    
[^403]: 用于量子硬件上喷注标记的量子图神经网络

    Quantum Graph Neural Networks for Jet Tagging on Quantum Hardware

    [https://arxiv.org/abs/2609.04367](https://arxiv.org/abs/2609.04367)

    该论文提出了一种排列不变的量子图神经网络（QGNN），用于在真实量子硬件（IBM 和 IonQ QPU）上完成夸克/胶子判别与上/下夸克味标记任务，据所知这是量子模型首次应用于夸克味标记问题，且性能与传统方法相当。

    

    喷注是当前和未来对撞机物理项目的核心，涵盖从大型强子对撞机上精确的标准模型测量与新物理搜索，到未来电子-离子对撞机上的核子结构研究。受这些应用的启发，我们探索了用于喷注分类的量子机器学习，并提出了一种排列不变的量子图神经网络（QGNN），应用于喷注的粒子云表示。我们将该模型应用于两类判别任务：夸克与胶子的判别以及上夸克与下夸克的味标记，据我们所知，后者是量子模型在此问题上的首次应用。在理想模拟中，QGNN 相较于粒子流网络和传统 QCD 观测量表现出有竞争力的性能。我们进一步将缩减规模的模型部署到 IBM 和 IonQ 的量子处理单元（QPU）上进行训练和评估，获得了有前景的结果。

    arXiv:2609.04367v1 Announce Type: cross  Abstract: Jets are central to the physics programs of both current and future colliders, from precision Standard Model measurements and searches for new physics at the Large Hadron Collider to studies of nucleon structure at the future Electron-Ion Collider. Motivated by these applications, we explore quantum machine learning for jet classification and present a permutation-invariant Quantum Graph Neural Network (QGNN) applied to particle-cloud representations of jets. We apply the model to two such discrimination tasks: quark vs. gluon and up vs. down quark flavor tagging, with the latter being, to our knowledge, the first application of a quantum model to this problem. In the ideal simulation, the QGNN performs competitively against the Particle Flow Network and traditional QCD observables. We further deploy scaled-down models to IBM and IonQ quantum processing units (QPUs), where we train and evaluate them, obtaining promising results. Finall
    
[^404]: 跨合成数据生成器家族的可移植因果公平性

    Portable Causal Fairness Across Synthetic Data Generator Families

    [https://arxiv.org/abs/2609.03180](https://arxiv.org/abs/2609.03180)

    该论文证明了基于因果图边割的公平性机制可跨三个不相关家族共九个合成数据生成器（含差分隐私变体）普遍移植，并提出新的因果扩散模型骨干，在保真度接近边际分布方法的同时实现了所测家族中最公平的合成数据发布。

    

    当统计机构或监管机构发布合成数据以替代敏感记录时，它会选择生成该数据表的生成器，并可以塑造该生成器以消除不公平的路径。DECAF在一个非隐私保护的GAN上将这一想法具体化：三种公平性定义转化为生成器因果图上的三组边割。然而，该机制究竟是DECAF所独有，还是因果分解本身的属性，此前尚未得到验证。我们将这三种定义移植到来自三个不相关家族（基于边际分布的生成器、GAN和扩散模型，每个家族均包含差分隐私变体）的九个生成器上，涵盖三级形式隐私保证，在Adult和COMPAS数据集上进行了2,520次配对运行实验。结果表明该机制在各处均可迁移，且我们新的因果扩散模型骨干在我们测试的所有家族中产生了最公平的数据发布，同时保真度接近边际分布方法层级。应用边割几乎不改变保真度，仅为下游分类器带来约……

    arXiv:2609.03180v1 Announce Type: new  Abstract: When a statistical agency or regulator releases synthetic data in place of sensitive records, it chooses the generator that produces the table, and can shape that generator so unfair pathways are absent. DECAF made this concrete on one non-private GAN: three fairness definitions become three sets of edge cuts on the generator's causal graph. Whether the mechanism belongs to DECAF, or to causal factorisation itself, was untested. We port all three definitions to nine generators from three unrelated families (marginals-based, GAN, and diffusion, each with differentially private variants), across three levels of formal privacy guarantee, over 2,520 matched-pair runs on Adult and COMPAS datasets. The mechanism transfers everywhere, and our new causal diffusion backbone yields the fairest release of any family we tested, at fidelity close to the marginals tier. Applying the cut barely moves fidelity, only costs a downstream classifier about $
    
[^405]: H3DNAS：硬件感知的ONNX原生3D点云模型压缩

    H3DNAS: Hardware-Aware ONNX-Native 3D Point Cloud Model Compression

    [https://arxiv.org/abs/2609.02684](https://arxiv.org/abs/2609.02684)

    H3DNAS是一个硬件感知的模型压缩框架，无需源代码即可直接在ONNX计算图上压缩3D点云模型，并通过通道依赖图和两阶段分层搜索实现边缘设备上的高效部署。

    

    将3D点云模型部署在NVIDIA Jetson Orin Nano等边缘硬件上受到计算和内存预算的严格限制。现有的压缩方法需要访问模型的原始源代码，这使其无法应用于供应商和模型仓库通常分发的开放神经网络交换格式二进制文件。我们提出了H3DNAS，这是一个硬件感知的模型压缩框架，可直接在ONNX计算图上运行，无需原始源代码、架构类定义或搜索期间的梯度访问。H3DNAS做出了三项贡献：（1）一个通道依赖图（CDG），将ONNX算子分类为四种约束类别，并形式化证明了自由参数比例ρ_f是拓扑不变量，这是一个可在O(|V|+|E|)时间内计算的可证明压缩上限；（2）一个两阶段分层搜索，对候选…（原文在此截断）

    arXiv:2609.02684v1 Announce Type: new  Abstract: Deploying 3D point cloud models on edge hardware such as the NVIDIA Jetson Orin Nano is severely constrained by compute and memory budgets. Existing compression methods require access to the model's original source code, rendering them inapplicable to the Open Neural Network Exchange (ONNX) binaries commonly distributed by vendors and model repositories. We present \textbf{H3DNAS}, a hardware-aware model compression framework that operates directly on ONNX computational graphs without requiring original source code, architecture class definition, or gradient access during search. H3DNAS makes three contributions: (1) a \textbf{Channel Dependency Graph (CDG)} that classifies ONNX operators into four constraint classes and formally establishes that the free parameter fraction $\rho_f$ is topological invariant, a provable compression ceiling computable in $\mathcal{O}(|V|+|E|)$; (2) a \textbf{Two-Stage Hierarchical Search} that prunes candi
    
[^406]: hLLM：面向生成式重排序的单遍解码

    hLLM: Single Pass Decoding for Generative Reranking

    [https://arxiv.org/abs/2609.01807](https://arxiv.org/abs/2609.01807)

    提出hLLM，通过轻量自注意力头从LLM预填充隐状态读取项目-位置得分矩阵，并用匈牙利算法求最优二分匹配，在O(1)次前向传播内一次性解码全部N个序数，从而将生成式重排序的解码从逐token自回归生成变为常数次前向传播，且天然保证输出为有效排序。

    

    arXiv:2609.01807v1 公告类型： cross 摘要：大语言模型（LLM）实现了最先进的生成式排序质量，但其产生的排序结果必须经过解码，而自回归解码每生成一个token就需要一次顺序前向传播。我们观察到，排序器必须输出的token仅仅是N个序数值，用于按排序顺序命名各个项目，而这种狭窄的、具有置换结构的输出格式使得我们可以采用比从左到右生成高效得多的解码策略。我们提出了hLLM（匈牙利LLM），一种针对该输出格式专门设计的解码策略，它能够在O(1)次前向传播中解码全部N个序数。hLLM通过一个轻量级的自注意力头，从LLM预填充阶段的隐状态中读取一个N×K的项目-位置得分矩阵，然后利用匈牙利算法将该矩阵的最优二分匹配作为序数解码，从而在构造层面（而非通过事后修复）保证输出是一个有效的置换。通过对训练信号的系统性研究……

    arXiv:2609.01807v1 Announce Type: cross  Abstract: Large language models (LLMs) achieve state-of-the-art generative ranking quality, but the ranking they produce must be decoded, and autoregressive decoding spends one sequential forward pass per emitted token. We observe that the only tokens a ranker must emit are the $N$ ordinal values naming the items in ranked order, and that this narrow, permutation-structured output format admits decoding strategies which are much more efficient than left-to-right generation. We introduce hLLM (Hungarian LLM), a format-specialized decoding strategy that decodes all $N$ ordinals in $O(1)$ forward passes. hLLM reads an $N \times K$ item-position score matrix off the LLM's prefill hidden states with a lightweight self-attention head, then decodes the ordinals as the optimal bipartite assignment of that matrix via the Hungarian algorithm, yielding a valid permutation by construction rather than by repair. Through a systematic study of training signals
    
[^407]: 不确定性感知的端到端AI天气预报：分离观测与模型贡献

    Uncertainty-Aware End-to-End AI Weather Forecasting: Disentangling Observation and Model Contributions

    [https://arxiv.org/abs/2608.30795](https://arxiv.org/abs/2608.30795)

    该论文通过在观测编码器加入依赖输入的噪声、在处理器中使用蒙特卡洛dropout，将确定性的Aardvark端到端AI天气预报模型概率化，利用全方差定律分解实现偶然不确定性与认知不确定性的分离归因，并通过概率微调使平均预报技巧提升4.2%。

    

    端到端天气预报系统能够直接从原始地球观测数据生成高质量的全球格点和站点预报，以数值天气预报流程的一小部分成本取代了包括数据同化在内的传统数值预报流程。然而这些系统是确定性的，无法提供不确定性信息。本文通过为模型的每个组件附加一种随机机制，将Aardvark天气模型转变为概率模型：在观测编码器中引入可学习的、依赖于输入的噪声，以捕获源自观测系统的偶然不确定性；在处理器中使用蒙特卡洛dropout，以捕获所学动力学中的认知不确定性。由此产生的嵌套集合预报通过全方差定律分解，将预报离散度归因于这两个来源，并通过屏蔽观测数据流进行交叉验证。概率微调显著改善了平均预报效果，在所有变量和预报时效上平均提升4.2%。该集合预报是校准的……

    arXiv:2608.30795v1 Announce Type: cross  Abstract: End-to-end weather forecasting systems produce skillful global gridded and station forecasts directly from raw Earth observations, replacing the numerical weather prediction pipeline, including data assimilation, at a fraction of its cost. These systems are deterministic and issue no uncertainty. Here we render the Aardvark Weather model probabilistic by attaching one stochastic mechanism to each component: learned, input-dependent noise at the observation encoder, capturing aleatoric uncertainty inherited from the observing system, and Monte Carlo dropout in the processor, capturing epistemic uncertainty in the learned dynamics. The resulting nested ensemble attributes forecast spread to the two sources through a law-of-total-variance decomposition, cross-checked by withholding observation streams. Probabilistic finetuning significantly improves the mean forecast, by 4.2% on average across variables and lead times. The ensemble is cal
    
[^408]: 语言模型的张量方法：从词元表示到训练、适配、推理、压缩与可解释性

    Tensor Methods for Language Models: From Token Representation to Training, Adaptation, Inference, Compression, and Interpretability

    [https://arxiv.org/abs/2608.30505](https://arxiv.org/abs/2608.30505)

    本综述提出以张量分解与张量网络为核心，通过七阶段生命周期分类法和Transformer组件视角两个互补框架，系统统一地梳理了大型语言模型从词元表示、训练、适配、推理、压缩到可解释性全流程中的张量方法及其理论基础。

    

    大型语言模型（LLM）由结构化的高维对象构成，例如词元表示、权重、适配更新、缓存和激活值，其多线性结构在传统的以矩阵为中心的视角下未被充分挖掘。张量分解与张量网络为这种结构提供了一种原则性的代数语言，但现有文献往往将它们视为孤立的压缩机制。本综述通过两个互补的视角来系统组织面向LLM的张量方法：其一是涵盖词元化、嵌入、预训练、适配、压缩、推理和可解释性的七阶段生命周期分类法；其二是涵盖嵌入、注意力和前馈网络的组件视角。我们提供了统一的符号体系与理论基础，分析了针对各个Transformer组件的张量化策略，并在生命周期的每个阶段对各方法进行比较，同时指出了不同方法在评估协议上的差异。

    arXiv:2608.30505v1 Announce Type: cross  Abstract: Large language models (LLMs) are built from structured high-dimensional objects such as token representations, weights, adaptation updates, caches, and activations, whose multilinear structure is underexploited by the conventional matrix-centric view. Tensor decompositions and tensor networks provide a principled algebraic language for this structure, yet the literature often treats them as isolated compression mechanisms. This survey organizes tensor methods for LLMs through two complementary views: a seven-stage lifecycle taxonomy covering tokenization, embeddings, pre-training, adaptation, compression, inference, and interpretability, and a component view covering embeddings, attention, and feed-forward networks. We provide unified notation and theoretical foundations, analyze tensorization strategies for individual Transformer components, and compare methods at each lifecycle stage while making differences in evaluation protocols a
    
[^409]: 调用来自模型内部：研究基于探针的大语言模型工具调用错误检测

    The Calls are Coming from Inside the Model: Investigating Probe-based Detection of Tool-Calling Errors in LLMs

    [https://arxiv.org/abs/2608.27750](https://arxiv.org/abs/2608.27750)

    本研究提出利用线性探针读取大语言模型隐藏状态来检测工具调用错误，在18个模型上验证了该方法能有效捕获包括参数值错误在内的各类调用错误，且检测效果受模型大小、探针层级和后训练类型的影响。

    

    大语言模型（LLM）的隐藏状态被认为包含与模型知识和行为相关的丰富信息，而这些信息仅通过检查输入和输出很难提取。随着基于LLM的系统越来越多地与外部世界交互，一个值得关注的问题是检测工具的错误或不当使用。基于此，我们研究了使用线性探针检测错误工具调用的有效性，并在Berkeley Function Calling Leaderboard（伯克利函数调用排行榜）上评估的18个工具调用LLM中测量了探针的效力。总体而言，我们发现探针是捕获各种不同工具调用错误的有效手段，包括由于使用了值错误但类型正确的参数而产生的错误，这类错误可能不会被标准的日志框架记录下来。成功的重要因素包括模型大小、探针所在的层以及模型的后训练类型。我们还表明探针能够进行泛化……

    arXiv:2608.27750v1 Announce Type: cross  Abstract: The hidden states of large language models (LLMs) are known to capture rich information relating to model knowledge and behavior that can be hard to extract from examination of input and output alone. As LLM-based systems increasingly interface with the external world, one area of concern is detecting incorrect or improper use of tools. Motivated by this, we study the effectiveness of using linear probes to detect incorrect tool-calls, measuring probe efficacy across 18 tool-calling LLMs evaluated on the Berkeley Function Calling Leaderboard. Overall, we find that probing is an effective means to catch a range of different tool-calling errors, including errors arising from using an argument that has the wrong value but the correct type, which might not be recorded by standard logging frameworks. Important factors in success include model size, probing layer, and model post-training type. We also show that probes are capable of generali
    
[^410]: 一种通用分子基础模型跨多样嗅觉任务迁移

    A General-Purpose Molecular Foundation Model Transfers Across Diverse Olfactory Tasks

    [https://arxiv.org/abs/2608.25893](https://arxiv.org/abs/2608.25893)

    该论文通过微调Uni-Mol2基础模型在单一嗅觉任务上，证明其表征可跨多种下游嗅觉任务迁移，并达到或超越专门嗅觉基线性能，尤其在对映体分析中凸显三维分子表征的区分能力。

    

    arXiv:2608.25893v1 公告类型：新  摘要：基础模型已经改变了分子性质预测领域，但仍不清楚一个在单一典型嗅觉预测任务上微调的分子基础模型，是否能够学习到跨多种机器嗅觉问题迁移的表征。我们通过在一个多标签气味描述符预测基准GS-LF上微调Uni-Mol2，并在四个互补的下游场景中评估所得模型（无需额外深度学习训练）来研究这一问题：跨数据集气味描述符预测、有气味与无气味分类、对映体评估以及气味混合物区分性。微调后的模型在主要GS-LF基准上达到或超过了特定于嗅觉的最先进基线模型的性能，并一致地迁移到这些下游评估中。对映体分析进一步表明，三维分子表征能够区分...

    arXiv:2608.25893v1 Announce Type: new  Abstract: Foundation models have transformed molecular property prediction, yet it remains unclear whether a molecular foundation model, fine-tuned on a single canonical olfactory prediction task, can learn representations that transfer across diverse machine olfaction problems. We investigate this question by fine-tuning Uni-Mol2 on the GS-LF benchmark for multi-label odor descriptor prediction and evaluating the resulting model, without additional deep-learning training, on four complementary downstream settings: cross-dataset odor descriptor prediction, odorous-versus-odorless classification, enantiomer evaluation, and odor mixture discriminability. The fine-tuned model matches or exceeds the performance of the state-of-the-art olfaction-specific baseline on the primary GS-LF benchmark and consistently transfers across these downstream evaluations. The enantiomer analysis further shows that three-dimensional molecular representations distinguis
    
[^411]: CP-JDOT：基于最优传输的半监督域自适应共形风险最小化

    CP-JDOT: Conformal Risk Minimization for Semi-Supervised Domain Adaptation via Optimal Transport

    [https://arxiv.org/abs/2608.23153](https://arxiv.org/abs/2608.23153)

    该论文提出CP-JDOT方法，将共形风险最小化与基于最优传输的半监督域自适应相结合，使模型在跨患者群体的分布偏移下既能保持预测精度，又能提供具有严格覆盖率保证的不确定性量化，以满足临床可信度的需求。

    

    在高风险的医疗应用中，机器学习模型通常在一个患者群体的数据上训练，随后部署到另一个患者群体上，由此产生的分布偏移会降低模型性能。半监督域自适应（SSDA）通过利用某些源域的标注数据来提升标签稀缺的目标域上的模型性能，从而解决这一问题。然而，现有的SSDA方法主要优化点预测精度，无法提供有原则的不确定性量化——而这正是临床信任的先决条件。共形预测（CP）可以通过提供具有严格、无分布假设的覆盖率保证的预测集来解决这一局限。然而，将CP事后应用于预训练模型可能产生过大的预测集，因为SSDA预训练方法并未考虑决定共形集大小的非一致性分数几何结构。共形风险最小化（CRM……（摘要原文在此处截断）

    arXiv:2608.23153v2 Announce Type: replace  Abstract: In high-stakes healthcare applications, machine learning models are frequently trained on data from one patient population and deployed on another, creating a distribution shift that degrades their performance. Semi-Supervised Domain Adaptation (SSDA) addresses this by leveraging labeled data from some source domain to improve model performance on a target domain where labels are scarce. However, existing SSDA methods optimize primarily for point-prediction accuracy and offer no principled uncertainty quantification --- a prerequisite for clinical trust. Conformal Prediction (CP) can address this limitation by providing prediction sets with rigorous, distribution-free coverage guarantees. However, applying CP post-hoc to a pre-trained model can yield prohibitively large prediction sets, as SSDA pre-training methods do not account for the nonconformity score geometry that determines conformal set size. Conformal Risk Minimization (CRM
    
[^412]: HarnessOpt-Bench：评估大语言模型的框架优化能力

    HarnessOpt-Bench: Evaluating LLMs at Harness Optimization

    [https://arxiv.org/abs/2608.06301](https://arxiv.org/abs/2608.06301)

    该论文提出了HarnessOpt-Bench——一个在高成本、随机性评估条件下评估大语言模型进行端到端智能体框架优化能力的基准测试，并对5个前沿大语言模型在多种编码框架和4个下游任务上的优化表现进行了系统评估。

    

    随着大语言模型越来越多地被部署在智能体系统中，其能力不仅取决于模型权重，还取决于围绕模型的框架：即提示词、工具、控制流、记忆和编排代码。这使得自动化框架优化——即由AI系统改进框架本身——既是构建更好AI系统的途径，也是一项本身极具挑战性的能力。我们提出了HarnessOpt-Bench，一个在高成本和随机性评估条件下进行端到端框架优化的基准测试。HarnessOpt-Bench提供了一个沙盒环境，其中优化器（一个处于编码框架中的大语言模型）在固定预算内迭代地编辑和评估目标智能体的框架，然后提交最终候选方案，该方案根据其在留出测试集上相对于基线的归一化增益进行评分。我们在4个下游任务上，使用两种共享编码框架以及各模型原生的编码框架，评估了5个前沿大语言模型作为优化器的表现，每种条件下运行3次。

    arXiv:2608.06301v2 Announce Type: replace  Abstract: As LLMs are increasingly deployed within agentic systems, their capabilities depend not only on the model weights but also on the harness: the prompts, tools, control flow, memory, and orchestration code surrounding them. This makes automated harness optimization, the improvement of a harness by an AI system, both a route to better AI systems and a demanding capability in its own right. We introduce HarnessOpt-Bench, a benchmark for end-to-end harness optimization under expensive and stochastic evaluation. HarnessOpt-Bench provides a sandboxed environment in which an optimizer, an LLM in a coding harness, iteratively edits and evaluates a target agent's harness within a fixed budget, then submits a final candidate that is scored by normalized gain over the baseline on a held-out test partition. We evaluate 5 frontier LLMs as optimizers under two shared and their native coding harnesses across 4 downstream tasks, with 3 runs per condi
    
[^413]: DUNE：基于SVD精修的双分辨率统一对抗噪声，实现高效换脸防护

    DUNE: SVD-Refined Dual-Resolution Unified Adversarial Noise for Effective Face-Swap Protection

    [https://arxiv.org/abs/2608.03395](https://arxiv.org/abs/2608.03395)

    DUNE通过SVD精修的双分辨率对抗噪声，在保持人像质量的同时高效阻断黑盒换脸的身份迁移，在CelebA-HQ和VGGFace2上分别取得95.1%和93.1%的平均防护率。

    

    主动式换脸防护需要在阻断身份迁移的同时保持人像质量。我们观察到，PGD扰动的后续奇异分量更偏向高频，且它们共同承载了扰动的大部分高频能量。这种高频噪声会降低图像质量，因此有必要在优化过程中对其进行选择性精修。我们提出DUNE，在共享的ℓ∞约束下，通过冻结的代理识别器，联合优化一个经SVD精修的全分辨率扰动和一个经双线性上采样的低分辨率扰动。SVD截断与高斯平滑（SVDG）可减少失真，而辅助分支则恢复防护能力。重要性掩码和掩码全变差进一步规范局部外观。在四种黑盒换脸模型上，DUNE在CelebA-HQ上取得95.1%、在VGGFace2上取得93.1%的平均防护率，领先于所对比的方法，同时取得最佳的（原文在此截断，可能指相似度或图像质量指标）

    arXiv:2608.03395v2 Announce Type: replace-cross  Abstract: Proactive face-swap protection must disrupt identity transfer while preserving portrait quality. We observe that later singular components of PGD perturbations are more high-frequency, and together they carry most of the perturbation's high-frequency energy. Such high-frequency noise degrades image quality, motivating selective refinement during optimization. We propose DUNE, which jointly optimizes an SVD-refined full-resolution perturbation and a bilinearly upsampled low-resolution perturbation through frozen surrogate recognizers under a shared $\ell_\infty$ bound. SVD truncation and Gaussian smoothing (SVDG) reduce distortion, while the auxiliary branch recovers protection. Importance masking and masked total variation further regulate local appearance. Across four black-box face swappers, DUNE achieves mean protection rates of 95.1% on CelebA-HQ and 93.1% on VGGFace2, leading the compared methods while attaining the best s
    
[^414]: 转向向量中的反转检测与控制

    Inverted Detection and Control in Steering Vectors

    [https://arxiv.org/abs/2608.02957](https://arxiv.org/abs/2608.02957)

    该论文发现了“反转检测-控制”现象：某些与正向概念表征高度对齐的高判别性转向向量反而会持续促进相反行为，作者将其命名为反转转向向量（ISVs），并从几何角度刻画了其作用机制。

    

    转向向量（SVs）被广泛用于影响大语言模型输出中概念的呈现，例如真实性。支撑转向向量的一个关键假设是：它们对概念具有线性判别性，即表现该概念的文本表征比不表现该概念的表征与转向向量更加对齐，这促使人们沿转向向量的正方向或负方向进行偏移，以分别促进或抑制该概念。在这项工作中，我们识别出一种反转的检测-控制现象：某些与正向表征高度对齐的高判别性转向向量，却能持续地促进相反的行为。我们将这类向量称为反转转向向量（ISVs）。我们对ISVs的效果进行了几何刻画，发现沿这些方向进行转向会系统性地使判别性下游头中的表征被推向如同概念不存在一般的状态，甚至在解码之前就已如此。

    arXiv:2608.02957v2 Announce Type: replace  Abstract: Steering vectors (SVs) are widely used to influence the expression of concepts (e.g., truthfulness) in large language model outputs. A key assumption underpinning SVs is that they are linearly discriminative with respect to the concept: representations of texts that exhibit the concept are more aligned with the SV than those that do not, motivating shifts along the positive or negative SV direction to respectively promote or suppress the concept. In this work, we identify an inverted detection-control phenomenon in which some highly discriminative SVs that are aligned with positive representations can consistently promote the opposite behavior. We refer to such vectors as inverted-steering vectors (ISVs). We provide a geometric characterization of ISVs' effects, finding that steering along these directions systematically pushes representations in discriminative downstream heads as if the concept were absent, even prior to decoding. M
    
[^415]: 基于观测样本混合与回收的优势臂识别

    Dominant Arm Identification with Mixing and Recycling Observed Samples

    [https://arxiv.org/abs/2608.01545](https://arxiv.org/abs/2608.01545)

    本文提出了一种新颖的优势臂识别准则，通过优势得分准则与联合混合回收机制及双重稳健估计器，实现所有手臂经验分布函数的同时收敛，从而高效计算全局手臂优势。

    

    经典的最佳臂识别方法根据平均奖励对手臂进行排序。在该准则下，均值相同的手臂被视为同等理想，即使有些手臂能产生稳定的奖励，而另一些手臂则是通过罕见的大额奖励达到该均值。这促使我们基于手臂实际奖励在所有手臂奖励分布中的落点位置来比较各手臂。为此，我们提出了一种新颖的优势臂准则以及具有理论保证的高效估计器。我们的方法依赖于两项关键技术革新：(i) 一种优势得分准则，即某手臂在划分后的奖励空间上胜过局部优势臂；(ii) 一种联合混合与回收机制，结合双重稳健估计器，保证所有手臂的经验分布函数同时收敛。这些关键创新为高效计算全局手臂优势铺平了道路。我们提出的消除算法能够识别……

    arXiv:2608.01545v2 Announce Type: replace-cross  Abstract: Classical best-arm identification ranks arms by their mean rewards. Under this criterion, arms with the same mean are equally desirable, even if some yield consistent rewards while others attain that mean through rare, large rewards. This motivates comparing arms based on where their realized rewards fall within the reward distributions of all arms. We therefore introduce a novel dominant arm criterion and an efficient estimator with theoretical guarantees. Our approach relies on two key technical innovations: (i) a dominance score criterion that an arm beats the locally dominant arm over the partitioned reward space and (ii) a joint mixing and recycling mechanism coupled with a doubly robust estimator that guarantees simultaneous convergence of the empirical distribution functions for all arms. These key innovations pave the way to efficient computation of global arm dominance. Our proposed elimination algorithm identifies the
    
[^416]: 打破周期性假设：基于图-谱低秩学习的鲁棒张量多视图聚类

    Breaking the Periodicity Assumption: Robust Tensorial Multi-View Clustering via Graph-Spectral Low-Rank Learning

    [https://arxiv.org/abs/2607.25295](https://arxiv.org/abs/2607.25295)

    该论文揭示了现有基于t-SVD的张量多视图聚类方法隐含依赖样本按类别排序所带来的“周期性假设”，一旦样本被随机打乱性能便大幅下降，并提出图-谱低秩学习以打破该假设、实现排列不变的鲁棒聚类。

    

    张量多视图聚类（TMC）因其能够捕获多个视图之间的高阶相关性而取得了优异的性能。现有大多数基于t-SVD的TMC框架沿样本模式应用快速傅里叶变换（FFT）以施加频域低秩约束。然而，我们揭示了这种被广泛采用的设计受到由样本排列引起的隐式“周期性假设”的影响。当样本按类别排序时，相邻索引往往在语义上相似，从而在样本模式上产生人为的局部连续性，并为基于FFT的低秩正则化形成了有利的谱结构。一旦通过随机排列消除这种排序，现有的基于t-SVD的TMC方法便会遭受显著的性能下降。这种对类别排序的强敏感性与聚类本身的排列不变特性相冲突，并表明部分已报告的性能可能依赖于这种人为设定（摘要在此处被截断）。

    arXiv:2607.25295v3 Announce Type: replace  Abstract: Tensorial multi-view clustering (TMC) has achieved strong performance due to its ability to capture high-order correlations across multiple views. Most existing t-SVD-based TMC frameworks apply the Fast Fourier Transform (FFT) along the sample mode to impose frequency-domain low-rank constraints. However, we reveal that this widely adopted design is affected by an implicit "periodicity assumption" induced by the sample arrangement. When samples are ordered by class, neighboring indices tend to be semantically similar, creating artificial local continuity along the sample mode and a favorable spectral structure for FFT-based low-rank regularization. Once this ordering is removed by random permutation, existing t-SVD-based TMC methods suffer substantial performance degradation. This strong sensitivity to class ordering conflicts with the permutation-invariant nature of clustering and indicates that part of the reported performance may 
    
[^417]: MixQuant：面向大语言模型的自适应混合精度量化

    MixQuant: Adaptive Mixed-Precision Quantization for Large Language Models

    [https://arxiv.org/abs/2607.23047](https://arxiv.org/abs/2607.23047)

    MixQuant提出了一种与具体技术无关的自适应混合精度量化框架，其核心创新是将每层失真在随机上游量化配置上进行边缘化，从而捕捉层敏感度对上游层位宽的依赖性并获得预算无关的敏感度评分，实现一次校准即可适配任意内存预算。

    

    混合精度量化通过为敏感层分配更高的位宽来提升训练后量化的精度，但现有方法仅针对单一固定的内存预算求解位分配方案。而在实际部署中，预算因部署场景不同而变化，且在校准阶段是未知的。自适应量化通过一次离线校准即可服务任意预算，从而解决了这一问题；然而，当前方法在评估层敏感度时，并未考虑其对他层量化级别的依赖关系。我们证明了一个层的敏感度强烈依赖于其上游层的位宽，并且这种依赖性会改变最终的优选位分配方案。我们提出了MixQuant，这是一种与具体量化技术无关的自适应框架，可以包装任意基础量化器。MixQuant通过在随机量化的上游配置上对每层的失真进行边缘化，来获得与预算无关的敏感度评分，并在……上校准量化器的参数（原文摘要在此处截断）。

    arXiv:2607.23047v2 Announce Type: replace-cross  Abstract: Mixed-precision quantization improves the accuracy of post-training quantization by allocating higher bitwidths to sensitive layers, but existing methods solve the allocation for a single fixed memory budget. In practice the budget varies across deployments and is unknown at calibration time. Adaptive quantization addresses this with one offline calibration that serves any budget, yet current methods score layer sensitivity in a manner that does not consider its dependency on quantization levels of other layers. We show that a layer's sensitivity depends strongly on the bitwidths of its upstream layers and that this dependence shifts the resulting preferred bit allocation. We propose MixQuant, a technique-agnostic adaptive framework that wraps any base quantizer. MixQuant marginalizes each layer's distortion over random quantized upstream configurations to obtain budget-agnostic scores, calibrates the quantizer's parameters on 
    
[^418]: 基于证据推理且无需故障样本的智能体式根因分析

    Agentic Root Cause Analysis through Evidence-Grounded Reasoning without Fault Samples

    [https://arxiv.org/abs/2607.22385](https://arxiv.org/abs/2607.22385)

    AgentRCA是一个无需故障标注样本的智能体式根因分析框架，它将数据驱动的数字孪生与工具增强的大语言模型相结合，在推理阶段进行基于证据的推理，从而诊断工业异常的根本原因。

    

    诊断异常的根本原因对于安全可靠的工业运行至关重要。尽管配备了大量的传感器监测设备，识别异常行为并确定其潜在的物理根因仍然具有挑战性。现有的数据驱动方法旨在自动化这一过程，但通常对其诊断结果提供的解释依据有限，并且依赖于在工业环境中十分稀缺的故障运行标注样本。为弥补这一不足，我们提出了AgentRCA，一个基于证据的根因分析智能体框架。AgentRCA无需故障运行的标注样本，仅利用正常运行数据以及候选故障机制的自然语言描述。AgentRCA并非学习针对特定故障的映射关系，而是通过将数据驱动的数字孪生（对系统正常行为进行建模）与工具增强的大语言模型相结合，在推理阶段进行推理。该智能体评估竞争（原文在此处截断）……

    arXiv:2607.22385v2 Announce Type: replace  Abstract: Diagnosing the root cause of anomalies is essential for safe and reliable industrial operation. Despite extensive sensor instrumentation, identifying abnormal behavior and determining its underlying physical root cause remain challenging. Existing data-driven approaches aim to automate this process, but often provide limited justification for their diagnoses and rely on labeled examples of faulty operation that are scarce in industrial settings. To address this gap, we propose AgentRCA, an agentic framework for evidence-grounded root cause analysis. AgentRCA operates without labeled examples of faulty operation, using normal-operation data and natural-language descriptions of candidate fault mechanisms. Rather than learning fault-specific mappings, AgentRCA performs inference-time reasoning by combining a data-driven digital twin (modeling normal system behavior) with a tool-augmented large language model. The agent evaluates competi
    
[^419]: 从STDP到SIGReg：基于局部突触规则的无反向传播表示学习

    From STDP to SIGReg: Backpropagation-Free Representation Learning with Local Synaptic Rules

    [https://arxiv.org/abs/2607.21622](https://arxiv.org/abs/2607.21622)

    这篇论文证明了一种受STDP启发的局部突触可塑性规则结合协方差稳态机制，能够精确实现结合时间预测与二阶协方差正则化的自监督目标的梯度，从而实现无反向传播、无标签的生物合理表示学习。

    

    我们证明，一种受脉冲时序依赖可塑性（STDP$^+$）启发并融合协方差稳态机制的率编码规则，能够精确实现一个自监督目标的梯度，该目标将时间预测与受SIGReg启发的二阶协方差正则化项相结合。SIGReg沿随机投影方向检验分布；在此框架中，“手电筒”神经元提供方差和协方差反馈。这一等式关系假设局部增益为sigmoid形式，且时间目标采用停止梯度处理。突触更新仅使用局部活动以及来自群体统计的神经元特异性反馈。反馈机制假设使用匹配的固定投影权重；学习到的编码器权重不被传输，且更新过程中不引入任何标签。通过标签构造的合成数据流和MNIST数据流的实验，展示了这两种机制在表示几何结构上的互补效应。

    arXiv:2607.21622v2 Announce Type: replace-cross  Abstract: We show that a rate-coded rule inspired by spike-timing-dependent plasticity (STDP$^+$) and covariance homeostasis implement the exact gradient of a self-supervised objective combining temporal prediction with a SIGReg-inspired second-order covariance regularizer. SIGReg tests distributions along random projections; here ``flashlight'' neurons supply variance and covariance feedback. The identity assumes sigmoid local gain and a stop-gradient temporal target. The synaptic updates use local activity and neuron-specific feedback from population statistics. Feedback assumes matched fixed projection weights; learned encoder weights are not transported, and no labels enter the updates. Experiments with label-constructed synthetic and MNIST streams illustrate their complementary effects on representation geometry.
    
[^420]: HypEMBER：基于超网络的集成方法用于参数化动力系统的鲁棒策略学习

    HypEMBER: Hypernetwork-based Ensemble for Robust Policy Learning of Parametrized Dynamical Systems

    [https://arxiv.org/abs/2607.19628](https://arxiv.org/abs/2607.19628)

    该论文提出HypEMBER，一个结合超网络与集成学习的新型强化学习框架，用于在测量和模型不确定性存在的情况下实现对参数化动力系统的鲁棒控制。

    

    在本研究中，我们探索将强化学习（RL）作为一个框架，用于在存在测量和模型不确定性的情况下对参数化动力系统进行鲁棒控制。高维状态空间、昂贵的数值求解器、对控制方程的部分了解，以及对可能不确定或难以准确估计的物理参数的依赖，使得标准RL方法在计算上不可行。事实上，在存在噪声或测量不完整的情况下，鲁棒性不足和参数变化下泛化能力差的问题会被进一步放大，最终损害控制性能。为了解决这些挑战，我们提出了HypEMBER，这是一个基于超网络与集成学习相结合的新型RL框架。在所提出的方法中，策略函数和价值函数均通过超网络来表示，这些超网络根据条件生成底层模型的权重……

    arXiv:2607.19628v2 Announce Type: replace  Abstract: In this work we investigate reinforcement learning (RL) as a framework for the robust control of parametrized dynamical systems in presence of measurements and model uncertainties. High-dimensional state spaces, expensive numerical solvers, the partial knowledge of the governing equations, and the dependence on physical parameters that may be uncertain or difficult to estimate accurately, make the use of standard RL approaches computationally unfeasible. Indeed, lack of robustness and poor generalization across parameter variations are further amplified in presence of noisy or incomplete measurements, ultimately hampering control performance. To address these challenges, we introduce HypEMBER, a novel RL framework based on the combination of hypernetworks and ensemble learning. In the proposed approach, both the policy and value functions are represented through hypernetworks that generate the weights of the underlying models conditi
    
[^421]: 基于地理空间扩散的演化合成方法（GeoDES）用于增强位置稀疏现象

    Geospatial Diffusion-based Evolution Synthesis (GeoDES) for Augmentation of Location-Sparse Phenomena

    [https://arxiv.org/abs/2607.19522](https://arxiv.org/abs/2607.19522)

    本文提出了以现象为中心的时空扩散模型 GeoDES，通过相关噪声调度、非自回归设计和时间扩展训练范式，高效生成风暴、野火等位置稀疏现象的高质量事件，用于增强灾害数据集并对下游模型进行压力测试。

    

    地理空间合成模型旨在生成逼真的环境条件，但它们常常难以捕捉位置稀疏现象的精细动态——这是一类在全球范围内稀疏且不规则发生的复杂事件，如风暴、野火和石油泄漏。现有方法通常依赖结构性简化，例如受限的静态区域边界，或计算成本高昂、过度平滑的全球网格。与之不同，我们提出了基于地理空间扩散的演化合成方法，这是一种以现象为中心的时空扩散模型。GeoDES 的相关噪声调度、非自回归设计和时间扩展训练范式有助于提高对位置稀疏现象的生成保真度并降低计算需求。GeoDES 能够高效合成高质量事件，用于增强灾害数据集并对下游模型进行压力测试。在温带气旋生成任务上，GeoDES 的表现优于基线模型。

    arXiv:2607.19522v2 Announce Type: replace  Abstract: Geospatial synthesis models are designed to generate realistic environmental conditions, yet they often struggle to capture the detailed dynamics of Location-Sparse Phenomena (LSP): complex events like storms, wildfires and oil spills that occur sparsely and irregularly across the globe. Existing approaches frequently rely on structural simplifications, such as restrictive static regional boundaries or computationally expensive, overly smoothed global grids. Instead, we introduce Geospatial Diffusion-based Evolution Synthesis (GeoDES), a phenomenon-centered spatiotemporal diffusion model. GeoDES' correlated noise schedule, non-autoregressive design and temporal inflative training paradigm serve to increase fidelity and decrease compute requirements for LSP. GeoDES efficiently synthesizes high-quality events to augment hazard datasets and stress-test downstream models. On extratropical cyclone generation tasks, GeoDES outperforms base
    
[^422]: 基于抽象语法树的定理证明智能体

    Theorem-Proving Agent over Abstract Syntax Tree

    [https://arxiv.org/abs/2607.16372](https://arxiv.org/abs/2607.16372)

    该论文提出将 LLM 证明智能体从源文本层面迁移到抽象语法树（AST）上，让模型以 JSON 形式生成 Minilang 的 AST 表示，从而同时降低 token 消耗与 API 成本，并使因太新而未被纳入训练语料的 Minilang 证明语言得以应用。

    

    交互式定理证明（ITP）是程序验证与形式化数学的基础，但其大量的手动工作限制了可扩展性。基于大语言模型（LLM）的证明智能体有望减轻这一负担，但其高昂的 token 消耗与 API 成本仍是主要障碍。我们将这一成本追溯到一个共同的根源：现有智能体运行在序列化的具体语法之上，以源文本形式输出证明，并通过单独的基于行号的查询来恢复证明状态，导致每次编辑都会使后续行号偏移，迫使其反复重新定位错误与状态。这种对具体语法的依赖同样阻碍了 Minilang 的采用——Minilang 是一种新近提出的证明语言，在基于 LLM 的证明任务上达到了最先进水平，但因其太新而未进入 LLM 的训练语料库。我们通过将智能体从源文本提升到抽象语法树（AST）上来同时解决这两个问题：模型以 JSON 表示形式提供 Minilang 的 AST——这对支持工具调用的 LLM 而言是原生友好的——并以此驱动证明器……

    arXiv:2607.16372v2 Announce Type: replace-cross  Abstract: Interactive theorem proving (ITP) underpins program verification and formalized mathematics, but its manual effort limits scalability. LLM-based proof agents promise to ease this effort, but their heavy token consumption and API cost remain a major obstacle. We trace this cost to a shared root: current agents operate on serialized concrete syntax, emitting proofs as source text and recovering proof states through separate, line-number-based queries, so every edit shifts later lines and forces repeated relocation of errors and states. This same dependence on concrete syntax also blocks adoption of Minilang, a recent proof language that reaches SOTA on LLM-based proving but is too new for LLMs' training corpora. We address both problems by lifting the agent off source text and onto the abstract syntax tree (AST): the model supplies proofs as JSON representations of Minilang's AST -- native to tool-calling LLMs -- and drives the p
    
[^423]: 面向免重训练推荐的可变低秩草图

    Mutable Low-Rank Sketches for Retrain-Free Recommendation

    [https://arxiv.org/abs/2607.15242](https://arxiv.org/abs/2607.15242)

    该论文提出可变低秩草图方法，借助KP树结构与即时低秩投影重计算实现免重训练的实时推荐更新，使新用户在首次评分后1毫秒内即可获得个性化推荐，并在仅读取1.8%数据的情况下取得了优于读取全量数据的ALS的预测精度。

    

    arXiv:2607.15242v2 公告类型：替换 摘要：两阶段推荐系统的一个常见瓶颈是嵌入陈旧性问题：当用户对一个新物品进行评分时，其嵌入向量在下一次重训练周期到来之前保持固定不变。我们提出了可变草图方法，将每个用户的偏好存储在KP树（一种带求和聚合的稀疏线段树）中，只需拟合一次低秩投影，并在评分到达时即时重新计算嵌入。我们证明了每个新观测都会单调地收紧预测误差包络（定理1），这是FunkSVD和eALS等方法所不具备的保证。在KuaiRec数据集上，可变草图在仅读取1.8%数据的情况下达到0.810的RMSE，而ALS在读取100%数据时为0.822，且每批更新速度提升8倍。新用户在首次评分后不到1毫秒内即可获得个性化推荐，无需任何模型重训练。针对不同密度场景的采样策略比较表明，KP树的范数比例采样在稀疏数据（密度<1%）上提供了40-130%更好的物品覆盖率，而均匀（采样策略……注：摘要原文在此处截断）

    arXiv:2607.15242v2 Announce Type: replace  Abstract: A common bottleneck in two-stage recommendation is embedding staleness: when a user rates a new item, their embedding remains fixed until the next retrain cycle. We propose mutable sketches, which store each user's preferences in a KP-tree (a sparse segment tree with sum aggregation), fit a low-rank projection once, and recompute embeddings on-the-fly as ratings arrive. We prove that each new observation monotonically tightens the prediction error envelope (Theorem 1), a guarantee that FunkSVD and eALS lack. On KuaiRec, the mutable sketch achieves 0.810 RMSE at 1.8% data read vs. ALS 0.822 at 100%, with 8x faster per-batch updates. A new user receives personalized recommendations in <1 ms after their first rating, with no model retraining required. A comparison of sampling strategies across density regimes shows that the KP-tree's norm-proportional sampling provides 40-130% better item coverage on sparse data (<1% density), while uni
    
[^424]: 在模拟复杂系统上验证因果抽象度量指标

    Validating Causal Abstraction Metrics on Simulated Complex Systems

    [https://arxiv.org/abs/2607.00267](https://arxiv.org/abs/2607.00267)

    该论文构建了一个涵盖十个模拟复杂系统的基准，系统评估三十多种因果抽象度量指标，发现只有结合未映射变量忠实性测试的因果类指标才能可靠区分有效与无效的高层解释，并据此提出了因果抽象误差（CAE）指标。

    

    科学的一个核心目标是产生对复杂系统的有效解释：即能够忠实反映低层机制行为的高层因果叙述。然而，对于如何衡量一个所提出的高层解释是否真正有效，目前尚无共识。我们引入了一个包含十个复杂系统的基准，涵盖离散与连续状态空间以及静态与动态情形，每个系统都配有公认的真值因果解释以及无效的对照条件。在统一的因果抽象框架下，我们系统地评估了来自观察性、功能性、信息论和因果等类别的三十多种候选度量指标。我们的结果表明，只有因果类指标能够可靠地区分有效与无效的抽象，且仅在纳入对未映射变量的忠实性测试时才如此。基于这些发现，我们提出了因果抽象误差

    arXiv:2607.00267v2 Announce Type: replace-cross  Abstract: A central goal of science is to produce valid explanations of complex systems: high-level causal accounts that faithfully reflect the behavior of lower-level mechanisms. Yet no consensus exists on how to measure whether a proposed high-level explanation is actually valid. We introduce a benchmark of ten complex systems spanning both discrete and continuous state spaces, as well as static and dynamical regimes, each equipped with consensual ground-truth causal explanations and invalid contrastive conditions. Within a unified causal abstraction framework, we systematically evaluate over thirty candidate metrics drawn from observational, functional, information-theoretic, and causal families. Our results show that only the latter reliably discriminates valid from invalid abstractions, and only when incorporating faithfulness testing over unmapped variables. Building on these findings, we introduce the Causal Abstraction Error (CAE
    
[^425]: AETDICE：非线性多目标强化学习的统一框架与离线优化

    AETDICE: Unified Framework and Offline Optimization for Nonlinear Multi-Objective RL

    [https://arxiv.org/abs/2606.31178](https://arxiv.org/abs/2606.31178)

    该论文提出聚合-期望-变换（AET）统一框架，将多目标强化学习中的SER与ESR两种非线性目标范式统一起来，并据此设计了可求解的离线强化学习算法AETDICE。

    

    在多目标强化学习（MORL）中优化非线性偏好能够刻画公平性或效率等复杂的权衡关系。然而，标量化与期望运算的先后顺序将非线性MORL目标划分为两种不同的范式：标量化期望回报和期望标量化回报。SER需要全局层面的优化，而ESR需要非马尔可夫策略，两者一直以来由各自独立的优化策略加以处理。我们通过聚合-期望-变换框架将二者统一起来。通过对标量化进行三元分解，AET将SER和ESR作为特例涵盖其中，同时也能容纳兼具两个层面非线性的目标。基于该框架，我们提出了AETDICE，一种面向AET目标的可求解的离线强化学习算法。AETDICE将轨迹层面的非线性吸收为增广状态空间上的变换后逐步奖励，并且（摘要在此处截断）

    arXiv:2606.31178v2 Announce Type: replace-cross  Abstract: Optimizing nonlinear preferences in multi-objective reinforcement learning (MORL) captures complex trade-offs such as fairness or efficiency. However, the order of scalarization and expectation divides nonlinear MORL objectives into two distinct paradigms: Scalarized Expected Return (SER) and Expected Scalarized Return (ESR). SER requires global-level optimization and ESR requires non-Markovian policies, and the two have been addressed by separate optimization strategies. We unify them through the Aggregation-Expectation-Transformation (AET) framework. Through a tripartite decomposition of scalarization, AET recovers SER and ESR as special cases and also admits objectives that combine both levels of nonlinearity. Building on this framework, we propose AETDICE, a tractable offline RL algorithm for AET objectives. AETDICE absorbs the trajectory-level nonlinearity into a transformed per-step reward on an augmented state space and 
    
[^426]: 重新思考视频动态的对象中心表征

    Rethinking Object-Centric Representations for Video Dynamics

    [https://arxiv.org/abs/2606.23436](https://arxiv.org/abs/2606.23436)

    UniSlot是一个无监督框架，通过将对象外观与3D感知几何姿态显式分离，实现了视频对象分解与跟踪的最先进性能，同时获得更紧凑的对象掩码并减少背景泄漏。

    

    学习将视频分解为持久的对象是无监督对象中心表征学习中的一个基本挑战。尽管近期已取得进展，现有方法仍难以同时实现准确的对象分割、随时间推移保持一致的对象身份以及可靠的前景-背景分离。为了解决这些挑战，我们提出了UniSlot（统一槽位），这是一个无监督框架，用于从视频中学习鲁棒且解耦的对象中心表征。UniSlot明确地将对象外观与其在场景中的3D感知几何姿态分离开来，将对象身份与外观相关联，同时利用深度信息更好地区分对象与其周围环境。UniSlot在合成和真实世界基准测试中的无监督对象中心视频分解与跟踪任务上取得了最先进的性能，产生了显著更紧凑的对象掩码并减少了背景泄漏。

    arXiv:2606.23436v3 Announce Type: replace-cross  Abstract: Learning to decompose videos into persistent objects is a fundamental challenge in unsupervised object-centric representation learning. Despite recent progress, existing methods struggle to simultaneously achieve accurate object segmentation, consistent identities over time, and reliable foreground-background separation. To address these challenges, we introduce UniSlot (Unified Slots), an unsupervised framework for learning robust and disentangled object-centric representations from videos. UniSlot explicitly separates object appearance from its 3D-aware geometric pose in the scene, linking object identity to appearance while leveraging depth to better distinguish objects from their surroundings. UniSlot achieves state-of-the-art performance in unsupervised object-centric video decomposition and tracking across synthetic and real-world benchmarks, yielding substantially tighter object masks and reducing background leakage whil
    
[^427]: Cluster LOCO：用于解释聚类的特征重要性方法

    Cluster LOCO: Feature Importance For Interpreting Clusters

    [https://arxiv.org/abs/2606.14592](https://arxiv.org/abs/2606.14592)

    本文提出 Cluster LOCO，一种基于特征遮蔽与聚类可泛化性的模型无关特征重要性评分方法，用于解释聚类结果中哪些特征驱动了所发现的数据结构。

    

    聚类被广泛用于探索性分析和科学发现，从市场细分到生物数据分析都能带来洞察，但随着现代数据集变得日益庞大和复杂，其输出结果往往难以解释、审计和复现。要可靠地使用聚类，需要理解哪些特征驱动了所发现的结构，然而与监督学习领域相比，针对聚类的特征级解释方法仍然稀缺。此外，现有的聚类特征重要性评分通常与特定算法和数据假设紧密绑定。为应对这些挑战，我们提出了 Cluster LOCO（Leave-One-Covariate-Out，留一协变量法），这是一族与模型无关的聚类特征重要性评分。Cluster LOCO 建立在特征遮蔽和聚类可泛化性两个概念之上，其中聚类可泛化性定义为：在一个数据子集上学到的聚类标签能否在留出样本上被准确预测。对于……

    arXiv:2606.14592v2 Announce Type: replace-cross  Abstract: Clustering is widely used for exploratory analysis and scientific discovery, driving insights from market segmentation to biological data analysis, but its outputs can be difficult to interpret, audit, and reproduce as modern datasets become increasingly large and complex. Reliable use of clustering requires understanding which features drive the discovered structure, yet feature-level explanations for clustering remain scarce compared with methods in supervised learning. Furthermore, existing clustering feature importance scores are often tied to specific algorithms and data assumptions. To address these challenges, we propose Cluster LOCO (Leave-One-Covariate-Out), a family of model-agnostic feature importance scores for clustering. Cluster LOCO is built on feature occlusion and clustering generalizability, defined as whether cluster labels learned on one subset of the data can be accurately predicted on held-out samples. For
    
[^428]: APPO：智能体程序化策略优化

    APPO: Agentic Procedural Policy Optimization

    [https://arxiv.org/abs/2606.12384](https://arxiv.org/abs/2606.12384)

    提出APPO方法，将智能体强化学习中的分支与信用分配从粗粒度交互单元转移到细粒度决策点，从而更准确地识别影响最终结果的关键中间决策。

    

    近年来，智能体强化学习在提升大语言模型智能体的多轮工具使用能力方面取得了显著进展。然而，大多数现有方法基于粗粒度的启发式单元（如工具调用边界或固定工作流）进行信用分配，难以识别哪些中间决策会影响下游结果。在本工作中，我们从两个视角研究智能体强化学习：在哪里进行分支以及分支后如何分配信用。我们的初步分析表明，有影响力的决策点广泛分布于生成的整个序列中，而非集中于工具调用处；同时，仅凭token熵并不能可靠地反映这些决策点对最终结果的影响。基于这些观察，我们提出了智能体程序化策略优化（APPO），它将分支与信用分配从粗粒度的交互单元转移到细粒度的决策点上。

    arXiv:2606.12384v3 Announce Type: replace-cross  Abstract: Recent advances in agentic Reinforcement Learning (RL) have substantially improved the multi-turn tool-use capabilities of large language model agents. However, most existing methods assign credit over coarse heuristic units, such as tool-call boundaries or fixed workflows, making it difficult to identify which intermediate decisions influence downstream outcomes. In this work, we study agentic RL from two perspectives: \textit{where to branch and how to assign credit after branching}. Our pilot analysis shows that influential decision points are broadly distributed throughout the generated sequence rather than concentrated at tool calls, while token entropy alone does not reliably reflect their impact on final outcomes. Motivated by these observations, we propose \textbf{Agentic Procedural Policy Optimization (APPO)}, which shifts branching and credit assignment from coarse interaction units to fine-grained decision points in 
    
[^429]: OpenMedReason：面向医学视觉-语言模型的科学推理监督

    OpenMedReason: Scientific Reasoning Supervision for Medical Vision-Language Models

    [https://arxiv.org/abs/2606.12169](https://arxiv.org/abs/2606.12169)

    该论文提出了OpenMedReason——一个包含约45万样本的大规模开放多模态医学推理语料库，其中19.6万样本具有基于人类撰写的生物医学出版物的推理轨迹，并配套推出OpenMedReason-Bench基准，可从感知、医学知识和推理依据三个维度对医学视觉-语言模型进行超越最终答案准确率的细粒度评估。

    

    大型视觉-语言模型（LVLMs）在高风险临床应用中，需要基于视觉证据和临床知识的推理能力，而不仅仅是给出正确的最终答案。我们提出了OpenMedReason，一个大规模、开放的多模态医学推理语料库，包含约45万个样本，其中19.6万个样本的推理轨迹基于人类撰写的生物医学出版物。OpenMedReason提供了超越合成思维链的高保真监督信号，涵盖多种医学领域的视觉模态，如放射扫描图像、显微图像、可见光照片和图表等。我们还配套推出了OpenMedReason-Bench，这是一个留出式基准测试，可以从感知、医学知识和推理依据这三个互补的能力维度对LVLMs进行细粒度评估，实现了超越最终答案准确率的诊断性评估。OpenMedReason是一个丰富的训练资源。

    arXiv:2606.12169v2 Announce Type: replace-cross  Abstract: High-stakes clinical use of large vision-language models (LVLMs) requires reasoning that is grounded in visual evidence and clinical knowledge, not just correct final answers. We introduce OpenMedReason, a large-scale, open multimodal medical reasoning corpus comprising approximately 450K examples, including 196K examples with reasoning traces grounded in human-authored biomedical publications. OpenMedReason provides high-fidelity supervision beyond synthetic chains of thought, covering diverse medical domain vision modalities such as radiological scans, microscopic images, visible light photographs, charts, and others. We complement it with OpenMedReason-Bench, a held-out benchmark that allows fine-grained evaluation of LVLMs along three complementary axes of capability, including perception, medical knowledge, and rationale, enabling diagnostic evaluation beyond final-answer accuracy. OpenMedReason is a rich training resource
    
[^430]: 分数函数之所在：扩散模型的视角

    Where the Score Lives: A Wavelet View of Diffusion

    [https://arxiv.org/abs/2606.08309](https://arxiv.org/abs/2606.08309)

    本文提出了一种基于二维正交小波基展开的分数函数解析可解参数化方法，推导出以数据分布矩表示的可解释最优分数函数，并通过与架构无关的基于矩的分析揭示了数据分布中哪些属性对扩散模型的去噪过程最为重要。

    

    基于分数的生成式模型在过去十年中在生成多样化且视觉上可信的图像方面取得了显著成功。包括卷积神经网络（CNN）、U-Net 和 Transformer 在内的多种架构都被用作此类扩散建模中的分数近似网络；然而，迄今为止，人们对这些架构选择如何影响生成行为仍然知之甚少。在本工作中，为了深入洞察这一领域，我们提出了一种可通过解析求解的分数函数参数化方法，该方法基于二维正交小波基展开。特别地，我们以数据分布的矩的形式推导出了可解释的最优分数函数。我们利用这一参数化提供了一种与架构无关的、基于矩的分析，揭示了数据分布的哪些属性对去噪过程最为关键。我们的分数机器足够灵活，能够部分模拟相关的归纳偏置。

    arXiv:2606.08309v2 Announce Type: replace  Abstract: Score-based generative models have had remarkable success over the last decade in generating a diverse set of visually plausible images. A variety of architectures including CNNs, U-Nets, and Transformers have been used as the score-approximation network in such diffusion modeling; however, to date, relatively little is known about how these architectural choices impact generative behavior. In this work, to provide insight into this area, we propose an analytically solvable parameterization of the score function using an expansion in a 2D orthogonal wavelet basis. In particular, we derive interpretable optimal score functions in terms of the moments of the data distribution. We use this parametrization to provide an architecture-agnostic, moment-based analysis that reveals which attributes of the data distribution tend to matter most for denoising. Our score machine is flexible enough to partially mimic the relevant inductive biases 
    
[^431]: Dash2Sim：从真实道路行车记录仪视频驱动的施工区驾驶仿真

    Dash2Sim: Driving Simulation from in-the-wild Dashcam Videos in Work Zones

    [https://arxiv.org/abs/2606.07366](https://arxiv.org/abs/2606.07366)

    提出 Dash2Sim 系统，能够从真实单目行车记录仪视频中恢复地理参考 4D 日志，并构建覆盖美国 17 个城市施工区场景的 ROADWork4D 自动驾驶仿真基准，支持端到端规划与闭环规划的训练和评估。

    

    自动驾驶仿真依赖于在少数城市采集的车队数据或手工制作的合成场景。行车记录仪视频覆盖了远为广泛的地点和情况，包括施工区这类长尾场景。Dash2Sim 从单目行车记录仪视频中构建具有度量尺度、地理参考的 4D 日志，将观测结果与轨迹、深度和跟踪物体配对。我们推出了 ROADWork4D，一个覆盖美国 17 个城市施工区场景的自动驾驶基准，它通过用恢复的 4D 日志增强 ROADWork 行车记录仪视频而构建。ROADWork4D 提供了 4,244 个用于端到端规划的场景和 2,201 个用于特权闭环规划的场景，同时支持训练和评估。在闭环规划任务中，基于规则和混合式规划器的表现优于学习型规划器，而临时施工区通道对各类规划器而言仍然充满挑战。在端到端规划任务中，微调解决了施工区场景的主要挑战……

    arXiv:2606.07366v2 Announce Type: replace-cross  Abstract: Self-driving simulations rely on fleet data collected in a few cities or on hand-crafted synthetic scenes. Dashcam videos cover a far broader range of locations and situations, including long-tailed scenarios such as work zones. Dash2Sim constructs metric, geo-referenced 4D logs from monocular dashcam videos, pairing observations with trajectories, depth, and tracked objects. We introduce ROADWork4D, a benchmark for autonomous driving in work zones across 17 US cities, built by augmenting ROADWork dashcam videos with recovered 4D logs. ROADWork4D provides 4,244 scenes for end-to-end planning and 2,201 scenes for privileged closed-loop planning, supporting both training and evaluation. On closed-loop planning, rule-based and hybrid planners outperform learned planners, while temporary work-zone channels remain challenging across planner families. For end-to-end planning, fine-tuning addresses the primary work-zone challenge of l
    
[^432]: 几何高斯：在高斯泼溅中解耦外观与几何

    Geometry Gaussians: Decoupling Appearance and Geometry in Gaussian Splatting

    [https://arxiv.org/abs/2606.05124](https://arxiv.org/abs/2606.05124)

    该方法通过为每个高斯泼溅引入额外的几何不透明度来解耦外观与几何，将两者差异作为信号而非误差处理，从而无需昂贵的光线追踪即可在透明材质上实现高效且准确的新视角合成与表面重建。

    

    三维高斯泼溅（3DGS）在新视角合成与表面重建方面取得了巨大成功，但现有方法从每个高斯泼溅的同一个不透明度来渲染颜色和几何。这隐含地假设观测到的颜色与最前面的表面位于同一位置，而这在透明材质上会失效，因为颜色其实来源于表面之后。基于光线追踪的扩展方法为此类情况建模了光传输，但以牺牲效率为代价。在本工作中，我们绕过光线追踪，为每个高斯泼溅赋予一个额外的几何不透明度，并将外观与几何之间产生的差异视为信号而非误差。我们仅在适当的地方耦合这两个不透明度，以将多视角光度一致性约束限制在非朗伯（non-Lambertian）区域，并使几何先验在场景尺度上保持可靠。在包含挑战性材质的合成与真实世界基准测试上，我们的方法取得了最佳的

    arXiv:2606.05124v2 Announce Type: replace-cross  Abstract: 3D Gaussian Splatting (3DGS) has been a great success for novel view synthesis and surface reconstruction, but current approaches render color and geometry from the same per splat opacity. This assumes that the observed color and foremost surface lie at the same location, which fails on transparent materials, where the color originates from behind the surface. Ray-tracing extensions have modeled the light transport for such cases, but at the cost of efficiency. In this work, we bypass ray-tracing, equip each splat with an additional geometric opacity, and treat the resulting discrepancy between appearance and geometry as a signal rather than an error. We couple the two opacities only where appropriate to restrict multi-view photometric consistency to non-Lambertian regions, and to make geometric priors reliable at scene scale. On both synthetic and real-world benchmarks with challenging materials, our method achieves the best r
    
[^433]: CryoProt：一个在冷冻电镜密度图上进行跨盒子交互的蛋白质预训练框架

    CryoProt: A Protein Pretraining Framework with Cross-Box Interactions on Cryo-EM Density Maps

    [https://arxiv.org/abs/2606.00955](https://arxiv.org/abs/2606.00955)

    CryoProt是一个面向冷冻电镜密度图的蛋白质预训练框架，通过基于多头潜在注意力的编码器在共享潜在空间中建模跨盒子交互，从而捕捉密度图的全局结构上下文并支持蛋白质性质预测任务。

    

    尽管冷冻电镜密度图的可用性日益增长，但如何有效利用它们进行蛋白质表示仍然具有挑战性。首先，当前方法缺乏一个专为冷冻电镜密度图设计的、面向蛋白质相关性质预测的通用蛋白质预训练框架。其次，现有方法通常将密度图分割为局部盒子区域并独立建模，忽略了跨盒子的交互作用，而这些交互对于捕捉冷冻电镜密度图中的全局结构上下文至关重要。为应对这些挑战，我们提出了CryoProt，一个专为冷冻电镜密度图设计的蛋白质预训练框架。CryoProt引入了基于多头潜在注意力（MLA）的Map Encoder，盒子级表示通过共享潜在空间进行交互，从而能够显式建模密度图内部的跨盒子依赖关系。此外，我们采用了多任务预训练（摘要在此处截断）。

    arXiv:2606.00955v2 Announce Type: replace  Abstract: Despite the growing availability of cryo-electron microscopy (cryo-EM) density maps, effectively leveraging them for protein representation remains challenging. First, current methods lack a general-purpose protein pretraining framework tailored for cryo-EM density maps, designed for protein-related property prediction. Second, existing approaches typically partition density maps into local box regions and model them independently, overlooking interactions across boxes which are essential for capturing global structural context in cryo-EM density map. To address these challenges, we propose CryoProt, a protein pretraining framework designed for cryo-EM density maps. CryoProt introduces a Map Encoder based on multi-head latent attention (MLA), where box-level representations interact through a shared latent space, enabling explicit modeling of cross-box dependencies within the density map. Furthermore, we adopt a multi-task pretrainin
    
[^434]: 强化学习中的Koopman控制屏障滤波器：校准余量为何失效以及如何认证闭环

    Koopman Control Barrier Filters in Reinforcement Learning: Why Calibrated Margins Fail and How to Certify the Closed Loop

    [https://arxiv.org/abs/2605.26452](https://arxiv.org/abs/2605.26452)

    本文揭示了基于单一策略数据校准的Koopman CBF安全滤波器余量会因弱激励闭环辨识而在强化学习产生的策略上失效，并提出通过设计激励以及在新回合上按固定顺序测试候选余量来直接认证闭环，从而在无需模型假设的情况下限定不安全回合的概率。

    

    基于控制屏障函数（CBFs）构建的安全滤波器可以使强化学习（RL）策略逐步变得安全，但前提是滤波器内部的模型在策略所访问的状态上是准确的。我们研究了Koopman CBF滤波器，其中非线性动力学被提升为近似线性预测器，并通过残差余量来收紧约束。首先，我们证明了在一个策略的数据上校准的余量在RL产生的策略上会失效，覆盖率低至0.03，并将这一现象归因于弱激励下的闭环辨识；通过设计激励，在四旋翼任务上覆盖率可恢复至0.88到0.96之间。其次，我们直接认证闭环，即在新回合上按固定顺序测试候选余量，从而在不对模型做假设的情况下限定不安全回合的概率。第三，我们将滤波器作为环境的一部分来训练学习器，并表明动作混叠……（摘要在此处截断）

    arXiv:2605.26452v3 Announce Type: replace-cross  Abstract: Safety filters built on control barrier functions (CBFs) can make reinforcement learning (RL) policies safe step by step, but only if the model inside the filter is accurate on the states the policy visits. We study Koopman CBF filters, where nonlinear dynamics are lifted to an approximately linear predictor and a residual margin tightens the constraint. First, we show that a margin calibrated on data from one policy fails on the policies RL produces, with coverage as low as 0.03, and trace this to closed-loop identification with weak excitation; designed excitation restores coverage to between 0.88 and 0.96 on quadrotor tasks. Second, we certify the closed loop directly, where candidate margins are tested in a fixed order on fresh episodes, which bounds the probability of an unsafe episode without assumptions on the model. Third, we train the learner with the filter as part of the environment and show that action aliasing stal
    
[^435]: SADI：用于缓解大型视觉语言模型幻觉的空间感知动态干预方法

    SADI: Spatial-Aware Dynamic Intervention for Mitigating Hallucinations in LVLMs

    [https://arxiv.org/abs/2605.24957](https://arxiv.org/abs/2605.24957)

    本文提出SADI方法，摒弃传统刚性截断，采用空间感知软掩码并在多个注意力头间建立中位数共识，以动态干预的方式自适应纠正视觉-语义错位，从而有效缓解大型视觉语言模型中的目标幻觉问题。

    

    大型视觉语言模型持续受到目标幻觉问题的困扰，会生成看似合理但事实上错误的输出，凭空捏造视觉输入中并不存在的目标物体。现有的缓解方法通常分为三种范式：使用针对性数据进行微调，但这会产生高昂的计算成本；应用对比解码，但这会引入较高的推理延迟，并可能损害有益的语言先验；或者通过启发式硬截断或注意力头同质化偏移来干预注意力权重，这些操作可能会丢弃所选注意力路径中的信息。基于第三种范式，我们提出了空间感知动态干预方法SADI。SADI摒弃了传统的刚性截断方式，转而采用空间感知的软掩码来自适应地纠正视觉与语义之间的错位。具体而言，该方法在多个注意力头之间建立稳健的中位数共识机制，以锚定可靠的信息。

    arXiv:2605.24957v2 Announce Type: replace  Abstract: Large Vision-Language Models (LVLMs) persistently suffer from object hallucinations, generating plausible yet factually incorrect outputs that fabricate objects non-existent in the visual input. Existing mitigation methods typically fall into three paradigms: fine-tuning with targeted data, which incurs prohibitive computational costs; applying contrastive decoding, which introduces high inference latency and may penalize beneficial language priors; or intervening in attention weights via heuristic hard-truncation or head-homogeneous shifts, operations that may discard information from selected attention paths. Building upon the third paradigm, we present Spatial-Aware Dynamic Intervention (SADI). SADI discards conventional rigid truncations in favor of a spatial-aware soft mask to adaptively correct visual-semantic misalignments. Specifically, it establishes a robust median consensus among multiple attention heads to anchor reliable
    
[^436]: 从不可靠证据中学习心智模型

    Learning Mental Models From Unreliable Evidence

    [https://arxiv.org/abs/2605.24528](https://arxiv.org/abs/2605.24528)

    本文提出一个基于贝叶斯粒子推断的计算框架，将假设表示为证据约束或可执行程序两种互补形式，形式化解释了儿童在“盒子任务”中如何于环境不确定时持续生成新假设并构建心智模型。

    

    儿童尽管世界知识有限，却能在不确定性下熟练地构建心智模型。是哪些计算原理使这成为可能？我们在一个交互式物理“盒子任务”中研究这个问题，参与者通过与一个随机且部分可观测的环境互动来推断一个潜在原因。盒子任务最初是为定性研究儿童的解谜行为而设计的。我们贡献了一种针对该行为的计算分析，形式化了儿童生成新假设、并随着推理的展开应对环境不确定性的认知过程。我们的建模框架基于贝叶斯粒子推断，该框架维持一小组工作假设并持续生成新的假设。我们在此框架内给出了两种互补的假设表示实现：（1）作为对证据的约束，（2）作为针对证据进行评估的可执行程序。

    arXiv:2605.24528v3 Announce Type: replace  Abstract: Children expertly construct mental models under uncertainty despite limited world knowledge. Which computational principles make this possible? We study this question in an interactive physical Box Task in which participants infer a latent cause through interaction with a stochastic and partially observed environment. The Box Task was originally designed to study children's puzzle-solving qualitatively. We contribute a computational analysis of behavior that formalizes the cognitive process by which children generate new hypotheses and respond to environmental uncertainty as inference unfolds. Our modeling framework is based on Bayesian particle-based inference, which maintains a small set of working hypotheses and continually generates new ones. We give two complementary implementations of hypothesis representations within this framework: (1) as constraints on evidence, and (2) as executable programs evaluated against evidence. Usin
    
[^437]: ARC-STAR：面向偏微分方程基础模型的可审计事后校正框架

    ARC-STAR: Auditable Post-Hoc Correction for PDE Foundation Models

    [https://arxiv.org/abs/2605.22222](https://arxiv.org/abs/2605.22222)

    本文提出ARC-STAR框架，通过全局校正器与局部细化器两个互补阶段，在不改变冻结的PDE基础模型权重的情况下进行事后校正，有效缓解多步预测中的误差累积及其残留误差空间分布不均的问题。

    

    偏微分方程基础模型（PDE-FMs）是在众多物理系统的模拟数据上预训练的神经网络，用于预测流体速度等物理场的演化。然而，在多步预测过程中，每一步都将上一步的预测结果作为输入，在继承先前误差的同时又引入新的误差，因此误差会随步数不断累积增长。校正网络可以在不改变原模型权重的情况下减少这种误差，但我们发现校正后残留的误差在空间上分布不均，平均而言，五分之一的场区域承载了超过40%的残差。为解决这一问题，我们提出了ARC-STAR，一个包含两个互补阶段的事后校正框架：（i）全局校正器读取当前状态和冻结模型的预测结果，并在每个网格点上对预测进行校正；（ii）局部细化器通过对整个场进行第二次校正来进一步降低剩余误差。这种不均匀分布……

    arXiv:2605.22222v4 Announce Type: replace  Abstract: Partial differential equation foundation models (PDE-FMs) are neural networks pretrained on simulations of many physical systems to predict how fields such as fluid velocity evolve. However, in a forecast over several steps, each step takes the previous prediction as its input and inherits earlier errors while adding its own, so the error tends to grow with every step. A correction network can reduce this error without changing the weights of the model, but we find that the error it leaves is uneven in space, with one fifth of the field carrying over 40\% of it on average. To address this problem, we propose ARC-STAR, a post-hoc correction framework with two complementary stages. (i) A global corrector reads the current state and the forecast of the frozen model and corrects the forecast at every grid point. (ii) A local refiner reduces the remaining error with a second correction of the entire field. The uneven distribution of this 
    
[^438]: 用于奖励引导扩散的分层变分策略

    Hierarchical Variational Policies for Reward-Guided Diffusion

    [https://arxiv.org/abs/2605.21661](https://arxiv.org/abs/2605.21661)

    该论文提出将测试时适配建模为分层变分模型，把控制摊销进轻量随机策略以支持少步扩散采样，从而在大幅降低推理成本的同时生成高质量奖励对齐样本，例如在4倍超分辨率上感知质量更优且推理快5倍以上。

    

    将预训练的扩散模型适配到逆问题等下游目标时，通常需要代价高昂的测试时引导或优化。我们提出了一个原则性框架，能够在大幅降低推理成本的情况下生成高质量的奖励对齐样本。我们的方法将测试时适配表述为一个分层变分模型，其中控制被摊销到一个轻量但富有表现力的随机策略中。这一表述天然支持少步扩散采样：大步长实现快速推理，而学习到的策略通过提供结构化的逐步控制来保持样本质量。由此得到的完全摊销采样器实现了优异的质量-速度权衡，在所需计算量显著更少的情况下，匹配甚至超越了近期的测试时扩展基线。例如，在4倍超分辨率任务上，我们的方法在推理速度提升超过5倍的同时，取得了更好的感知质量。

    arXiv:2605.21661v2 Announce Type: replace-cross  Abstract: Adapting pretrained diffusion models to downstream objectives such as inverse problems often requires expensive test-time guidance or optimization. We propose a principled framework for generating high-quality reward-aligned samples at substantially reduced inference cost. Our approach formulates test-time adaptation as a hierarchical variational model, where control is amortized into a lightweight yet expressive stochastic policy. This formulation naturally supports few-step diffusion sampling: large step sizes enable fast inference, while the learned policy maintains sample quality by providing structured per-step control. The resulting fully amortized sampler achieves a strong quality-speed tradeoff, matching or exceeding recent test-time scaling baselines while requiring significantly less compute. For example, on $4\times$ super-resolution, our method achieves better perceptual quality with more than $5\times$ faster infer
    
[^439]: 全循环Transformer：一种简单稳定的循环稳定方法

    Simply Stabilizing the Loop via Fully Looped Transformer

    [https://arxiv.org/abs/2605.18797](https://arxiv.org/abs/2605.18797)

    提出全循环Transformer（FLT），通过全循环架构和注意力注入两项无需新增参数的设计，解决了循环Transformer在多次循环迭代下难以优化的问题，实现稳定训练。

    

    提升模型性能通常需要增大模型规模。循环Transformer（LT）提供了一种参数高效的替代方案：通过反复复用相同的Transformer块，在不增加参数量或上下文长度的情况下，将额外的计算转化为性能提升。然而，随着循环迭代次数的增加，LT变得越来越难以优化，常常导致梯度震荡、残差爆炸和训练崩溃等问题。我们提出了全循环Transformer（FLT），这是一种简单的、不引入参数的重新设计，无需添加可学习参数或施加特殊设计的优化约束即可解决这些问题。FLT将全循环架构（Fully Looped Architecture，将循环状态暴露给每一层）与注意力注入（Attention Injection，通过现有注意力模块控制循环信息流）相结合。这些改进使FLT能够在12次循环中稳定训练。

    arXiv:2605.18797v3 Announce Type: replace-cross  Abstract: Scaling model performance typically requires increasing model size. Looped Transformer (LT) offers a parameter-efficient alternative by repeatedly reusing the same Transformer blocks, converting additional computation into performance gains without increasing the parameter count or context length. However, increasing the number of loop iterations makes LT increasingly difficult to optimize, often leading to gradient oscillation, residual explosion, and training collapse. We propose the Fully Looped Transformer (FLT), a simple, parameter-free redesign that addresses these problems without adding learnable parameters or imposing specially designed optimization constraints. FLT combines a Fully Looped Architecture, which exposes the recurrent state to every layer, with Attention Injection, which controls recurrent information flow through the existing attention module. These modifications enable FLT to train stably through 12 loop
    
[^440]: 无声之笔：评估AI艺术生成中的艺术风格泄露

    The Silent Brush: Evaluating Artistic Style Leakage in AI Art Generation

    [https://arxiv.org/abs/2605.17500](https://arxiv.org/abs/2605.17500)

    该论文发现了“无声之笔”现象，即文生图模型会在用户未提示的情况下重现基础模型中深度编码的艺术风格，并提出了模型无关的审计协议ArtArena来系统评估这种风格泄露风险。

    

    文本到图像模型在包含受版权保护和风格独特艺术作品的网络规模数据上进行训练，这引发了关于所有权、归属和意外复用方面的担忧。这些模型能够学习风格模式，并在提示词中没有任何相关提及的情况下将其重现，我们将这种现象称为“无声之笔”。对于那些在自己的艺术作品上对模型进行个性化以进行共同创作和探索的艺术家而言，这种风险是切实存在的。由于他们是在基础模型上进行个性化而非替换它，因此被深度编码到基础模型中的艺术作品可能会在本应体现艺术家自身风格的生成结果中重新浮现。现有的评估方法主要聚焦于近重复检索或成员推断，从而遗漏了这种未被要求的重现现象。我们提出了ArtArena，这是一个与具体模型无关的风格泄露审计协议，其建立在四项指导原则之上：模型是否模仿艺术作品、它们如何融合被模仿的艺术作品、这些艺术作品是否表现出主动的……（原文摘要被截断）

    arXiv:2605.17500v2 Announce Type: replace  Abstract: Text-to-image models are trained on web-scale data that include copyrighted and stylistically distinctive artworks, raising concerns about ownership, attribution, and unintended reuse. These models can learn stylistic patterns and reproduce them without any reference in the prompt, a phenomenon we term The Silent Brush. The risk is concrete for artists who personalize these models on their own artworks for co-creation and exploration. They personalize the base model rather than replacing it, so artworks strongly encoded in the base model can resurface in generations meant to carry the artist's style. Existing evaluations focus on near-duplicate retrieval or membership inference and miss this unrequested resurfacing. We introduce ArtArena, a model-agnostic protocol for auditing style leakage, built on four guiding principles: whether models imitate artworks, how they blend imitated artworks, whether these artworks exhibit proactive bl
    
[^441]: DACA-GRPO：面向扩散语言模型强化学习的去噪感知信用分配方法

    DACA-GRPO: Denoising-Aware Credit Assignment for Reinforcement Learning in Diffusion Language Models

    [https://arxiv.org/abs/2605.16342](https://arxiv.org/abs/2605.16342)

    该论文提出DACA-GRPO方法，通过去噪进度分数和分层掩码似然两个互补机制，为扩散语言模型的GRPO式强化学习提供时间维度的信用分配并减少平均场偏差，且可即插即用地叠加到现有训练器上。

    

    扩散大语言模型是自回归模型一种颇具吸引力的替代方案，近期已有研究工作将GRPO风格的强化学习应用于其训练。然而这些方法存在两个共同的弱点：一是缺乏时间维度上的信用分配，将所有去噪步骤视为同等重要；二是使用有偏的平均场似然估计来优化策略。为解决这些问题，我们提出了面向GRPO的去噪感知信用分配方法（DACA-GRPO），这是一种轻量级、即插即用的增强方案，可适用于任何GRPO风格的训练器。DACA-GRPO引入了两个互补的机制：去噪进度分数，它能够从中间预测中提取每个词元的重要性权重，且不产生任何额外的前向计算成本；分层掩码似然，它将词元位置划分为不同层级，使每个词元的预测都能以序列的大部分内容作为上下文，从而降低平均场偏差。在三种GRPO风格的基础方法之上应用，DACA-GRPO

    arXiv:2605.16342v2 Announce Type: replace-cross  Abstract: Diffusion large language models are a compelling alternative to autoregressive models, and recent work adapts GRPO-style reinforcement learning to train them. The resulting methods share two weaknesses: they lack temporal credit assignment, treating all denoising steps as equally important, and they optimize the policy with biased mean-field likelihood estimates. To address these, we propose Denoising-Aware Credit Assignment for GRPO (DACA-GRPO), a lightweight, plug-and-play enhancement for any GRPO-style trainer. DACA-GRPO introduces two complementary mechanisms: Denoising Progress Scores, which extract per-token importance weights from intermediate predictions at no additional forward cost, and Stratified Masking Likelihood, which partitions token positions into strata so that each token is predicted with most of the sequence as context, reducing the mean-field bias. Applied on top of three GRPO-style base methods, DACA-GRPO 
    
[^442]: 随机方差缩减估计的统一高概率分析

    Unified High-Probability Analysis of Stochastic Variance-Reduced Estimation

    [https://arxiv.org/abs/2605.15388](https://arxiv.org/abs/2605.15388)

    该论文提出了一个基于记忆保持、重置概率和迭代移动校正项的三项递归的统一框架，统一了动量、SPIDER、STORM、PAGE 等经典方差缩减估计器，并借助新的无量纲向量值 Freedman 不等式建立了统一的高概率估计误差界。

    

    随机估计器是大规模优化的基础，在其中需要从带噪声的预言机观测中推断总体量。尽管动量、SPIDER、STORM 和 PAGE 等有影响力的方法已取得巨大成功，但它们的分析大多针对特定估计器且基于期望，模糊了决定可靠性的结构性权衡。在本文中，我们基于一个包含三个组成部分的递归，为随机方差缩减估计开发了一个统一框架：记忆保持、重置概率以及迭代移动的校正项。该框架恢复了若干经典估计器，启发了新的二阶变体，并给出了估计误差的偏差-方差分解。我们的主要结果是利用一个新的无量纲向量值 Freedman 不等式证明的统一高概率界，该不等式对涉及向量鞅随机和的光滑赋范空间有效。

    arXiv:2605.15388v2 Announce Type: replace  Abstract: Stochastic estimators are fundamental to large-scale optimization, where population quantities must be inferred from noisy oracle observations. Although influential methods such as momentum, SPIDER, STORM, and PAGE have been highly successful, their analyses are largely estimator-specific and expectation-based, obscuring the structural tradeoffs that determine reliability. In this paper, we develop a unified framework for stochastic variance-reduced estimation based on a recursion with three components: memory retention, reset probability, and a correction term for iterate movement. This framework recovers several classical estimators, motivates new second-order variants, and yields a bias-variance decomposition of estimation error. Our main result is a unified high-probability bound proved using a new dimension-free vector-valued Freedman inequality, valid for smooth normed spaces involving random sums of vector martingales. The res
    
[^443]: 基于上下文学习预测动力系统中的临界转变

    In-context learning to predict critical transitions in dynamical systems

    [https://arxiv.org/abs/2605.12308](https://arxiv.org/abs/2605.12308)

    本文提出TipPFN框架，利用先验数据拟合网络进行上下文学习，并在基于典型分岔场景耦合随机化随机动力学的新型合成数据上训练，从而能够灵活且稳健地预测动力系统接近临界转变的程度，克服了传统指标与现有深度学习方法在数据稀缺、噪声相关和分布外推方面的局限。

    

    临界转变——即系统动力学中突发的、往往不可逆的变化——广泛存在于人类与自然系统中，且常带来灾难性后果。由于现实中此类转变的观测数据十分稀缺，可靠早期预警系统的研发受到阻碍。传统的统计与谱指标（如方差增大）在数据有限、噪声相关的现实条件下往往失效，而现有的深度学习分类器无法在训练数据分布之外进行外推。在本工作中，我们提出TipPFN，一个基于先验数据拟合网络的上下文学习（ICL）框架，用于推断系统接近临界转变的程度。TipPFN在我们新颖的合成数据生成器上训练，该生成器以典型的分岔场景为基础并耦合多样、随机化的随机动力学，因而能够灵活利用不同规模、复杂度和维度的上下文。我们证明……（原文摘要在此处被截断）

    arXiv:2605.12308v2 Announce Type: replace  Abstract: Critical transitions - abrupt, often irreversible changes in system dynamics - arise across human and natural systems, often with catastrophic consequences. Real-world observations of such shifts remain scarce, preventing the development of reliable early warning systems. Conventional statistical and spectral indicators, such as increasing variance, tend to fail under realistic conditions of limited data and correlated noise, whereas existing deep learning classifiers do not extrapolate beyond their training data distribution. In this work, we introduce TipPFN, an in-context learning (ICL) framework that uses a prior-data fitted network to infer a system's proximity to a critical transition. Trained on our novel synthetic data generator, which is based on canonical bifurcation scenarios coupled to diverse, randomized stochastic dynamics, TipPFN flexibly capitalizes on contexts of various sizes, complexity and dimensionalities. We dem
    
[^444]: 位置局部敏感哈希：面向线性偏置注意力的二值分块矩阵近似

    Positional LSH: Binary Block Matrix Approximation for Attention with Linear Biases

    [https://arxiv.org/abs/2605.09472](https://arxiv.org/abs/2605.09472)

    该论文揭示了ALiBi线性位置偏置矩阵本质上等于“位置局部敏感哈希”方案诱导的连续分块对角二值掩码的期望，并据此提出了一个在近线性时间内运行、可高概率同时精确逼近所有查询-键-值输入注意力输出的高效近似算法。

    

    arXiv:2605.09472v2 公告类型：替换 摘要：Transformer中的位置编码通常通过位置嵌入、注意力掩码或偏置项来实现，但这些机制之间的形式化联系仍然有限。我们通过局部敏感哈希（LSH）的视角研究带有位置偏置的注意力机制，重点关注线性偏置注意力（ALiBi）。我们证明了ALiBi偏置矩阵是由一种“位置LSH”方案诱导的连续分块对角二值掩码的期望。从该方案中采样的掩码的经验均值，在高概率下可提供具有有界块大小的谱范数和最大范数近似保证。这一结构性定理蕴含了一种针对ALiBi偏置注意力的高效近似算法：在采样掩码的高概率保证下，近似注意力输出对所有查询-键-值输入同时保持精确，并且可以在与上下文长度近线性的时间内计算完成，从而降低长上下文注意力（原文在此处截断）……

    arXiv:2605.09472v2 Announce Type: replace  Abstract: Positional encoding in transformers is commonly implemented through positional embeddings, attention masks, or bias terms, but formal connections between these mechanisms remain limited. We study attention with positional bias through the lens of locality-sensitive hashing (LSH), focusing on Attention with Linear Biases (ALiBi). We show that the ALiBi bias matrix is the expectation of contiguous block-diagonal binary masks induced by a ``positional LSH'' scheme. The empirical mean of masks sampled from this scheme yields spectral norm and max-norm approximation guarantees with bounded block sizes with high probability. This structural theorem implies an efficient approximation algorithm for ALiBi-biased attention: with high probability over the sampled masks, the approximate attention output is accurate simultaneously for all query-key-value inputs and can be computed in near-linear time in the context length, reducing long-context A
    
[^445]: WorldSpeech：来自世界各地的多语言语音语料库

    WorldSpeech: A Multilingual Speech Corpus from Around the World

    [https://arxiv.org/abs/2605.09167](https://arxiv.org/abs/2605.09167)

    WorldSpeech是一个涵盖76种语言、共6.5万小时对齐数据的多语言语音语料库，在其上微调ASR模型可使11种语言的词错误率平均相对降低63.5%。

    

    自动语音识别（ASR）在拥有丰富音频-文本配对数据的高资源语言上表现出色，但由于公开可用的对齐数据有限，其在大多数语言上的准确率会急剧下降。为此，我们推出了WorldSpeech，一个24 kHz的多语言语音语料库，包含涵盖76种语言的6.5万小时对齐音频-文本数据，收集自多样化的公开来源，包括议会会议记录、国际广播以及公共领域有声读物。对于37种语言，WorldSpeech提供了超过200小时的对齐语音，其中28种语言超过500小时，24种语言超过1000小时。在WorldSpeech上微调现有ASR模型，可在11种类型学上各异的语言中平均相对降低63.5%的词错误率。

    arXiv:2605.09167v2 Announce Type: replace-cross  Abstract: Automatic speech recognition (ASR) performs well for high-resource languages with abundant paired audio-transcript data, but its accuracy degrades sharply for most languages due to limited publicly available aligned data. To this end, we introduce WorldSpeech, a 24 kHz multilingual speech corpus comprising 65k hours of aligned audio-transcript data across 76 languages, collected from diverse public sources including parliamentary proceedings, international broadcasts, and public-domain audiobooks. For 37 languages, WorldSpeech provides more than 200 hours of aligned speech, with 28 exceeding 500 hours and 24 surpassing 1k hours. Fine-tuning existing ASR models on WorldSpeech results in an average relative Word-Error-Rate reduction of 63.5% across 11 typologically diverse languages.
    
[^446]: UxSID：面向超长序列的语义感知用户兴趣建模

    UxSID: Semantic-Aware User Interests Modeling for Ultra-Long Sequence

    [https://arxiv.org/abs/2605.09040](https://arxiv.org/abs/2605.09040)

    UxSID 通过语义 ID 与双层注意力机制构建语义组共享兴趣记忆，为超长用户行为序列建模提供兼顾效率与效果的第三条路径，实现 SOTA 性能并在大规模广告 A/B 测试中带来 0.337% 的收入提升。

    

    对超长用户行为序列进行建模需要在效率与效果之间进行艰难的权衡。现有范式要么依赖特定物品的检索，要么采用与物品无关的压缩方式，我们提出 UxSID 框架，探索第三条路径：语义组共享兴趣记忆。通过利用语义 ID（SIDs）和双层注意力策略，UxSID 无需承担特定物品模型的沉重开销，即可捕捉目标感知的用户偏好。这一端到端架构在计算简洁性与语义感知之间取得平衡，实现了最先进的性能，并在大规模广告 A/B 测试中带来 0.337% 的收入提升。

    arXiv:2605.09040v4 Announce Type: replace  Abstract: Modeling ultra-long user sequences involves a difficult trade-off between efficiency and effectiveness. While current paradigms rely on either item-specific search or item-agnostic compression, we propose UxSID, a framework exploring a third path: semantic-group shared interest memory. By utilizing Semantic IDs (SIDs) and a dual-level attention strategy, UxSID captures target-aware preferences without the heavy cost of item-specific models. This end-to-end architecture balances computational parsimony with semantic awareness, achieving state-of-the-art performance and a 0.337% revenue lift in large-scale advertising A/B test.
    
[^447]: LaWM：基于最小作用量世界模型从真实视频学习物理，实现长时程一致性

    LaWM: Learning Physics from Real Video with Least Action World Models for Long-Horizon Consistency

    [https://arxiv.org/abs/2605.08279](https://arxiv.org/abs/2605.08279)

    该论文提出最小作用量世界模型LaWM，将最小作用量原理作为过渡规则，直接从真实视频中学习物理规律，无需真值状态或模拟器即可实现长时程一致的预测。

    

    从视觉观测中学习能够预测物理世界如何演化的世界模型，是具身智能和机器人规划的核心。现有视觉世界模型使用无约束的过渡网络来推进学习到的特征，因此物理定律并不支配其过渡过程。而基于物理的方法要么通过模拟器、损失函数或引导将物理定律视为已知的先验，要么使用结构化网络、在状态或针对单一物理系统逐一训练的模拟渲染上来学习物理。我们提出了最小作用量世界模型，这是一个统一的视觉世界模型，其过渡规则是作用于可学习物理属性之上的最小作用量原理。(i) LaWM 直接在真实视频上运行：一个冻结的视觉基础模型读取以对象为中心的广义坐标，一个学习到的变分积分器在无需真值状态或模拟器的情况下推进这些坐标。(ii) 拉格朗日量与非保守力是从

    arXiv:2605.08279v2 Announce Type: replace-cross  Abstract: Learning world models that predict how the physical world evolves from visual observations is central to embodied AI and to robotic planning. Visual world models advance learned features with unconstrained transition networks, so physical laws do not govern the transition. Physics-grounded approaches either take physics as given through simulators, losses, or guidance, or learn it with structured networks trained on states or simulated renderings of one physical system at a time. We present Least Action World Models (LaWM), a unified visual world model whose transition rule is the Principle of Least Action over learnable physical properties. (i) LaWM operates directly on real video, where a frozen visual foundation model reads object-centric generalized coordinates and a learned variational integrator advances them without ground-truth states or simulators. (ii) The Lagrangian and the nonconservative forces are inferred from th
    
[^448]: 轨迹即教师：基于能量导航蒸馏的少步离散流匹配

    Trajectory as the Teacher: Few-Step Discrete Flow Matching via Energy-Navigated Distillation

    [https://arxiv.org/abs/2605.07924](https://arxiv.org/abs/2605.07924)

    该论文提出TS-DFM，指出少步蒸馏的瓶颈在于盲目随机的训练轨迹而非学生模型容量，并通过轻量级能量罗盘在训练阶段对每个中点进行引导导航、选出最连贯的续写，从而在不增加推理成本的前提下实现高质量的少步离散流匹配。

    

    离散流匹配通过将噪声标记迭代地转换为连贯的语言来生成文本，但可能需要数百次前向传播。蒸馏方法利用多步轨迹训练学生模型，使其在少数几步内复现该过程。当学生模型表现不佳时，通常的解释是其容量不足。我们持相反观点：瓶颈在于轨迹本身，而非学生模型。每条训练轨迹都是通过一系列盲目的随机跳跃构建的，没有任何对序列质量的评估；早期中点处的一个错误决策会传播到后续步骤，而学生模型却必须模仿这一结果。轨迹塑形离散流匹配（TS-DFM）用引导式导航取代这些盲目跳跃：一个轻量级的能量罗盘在每个中点评估候选续写，并选出最连贯的一个。所有塑形仅发生在训练阶段，推理成本保持不变。在1.7亿参数的语言模型上……（原文摘要在此处截断）

    arXiv:2605.07924v2 Announce Type: replace-cross  Abstract: Discrete flow matching generates text by iteratively transforming noise tokens into coherent language, but may require hundreds of forward passes. Distillation uses the multi-step trajectory to train a student to reproduce the process in a few steps. When the student underperforms, the usual explanation is insufficient capacity. We argue the opposite: the trajectory is the bottleneck, not the student. Each training trajectory is built through a chain of blind stochastic jumps with no evaluation of sequence quality; a single bad decision at an early midpoint propagates through subsequent steps, yet the student must imitate the result. Trajectory-Shaped Discrete Flow Matching (TS-DFM) replaces these blind jumps with guided navigation: a lightweight energy compass evaluates candidate continuations at each midpoint, selecting the most coherent. All shaping is training-only; inference cost is unchanged. On 170M-parameter language mo
    
[^449]: 极端多类别监督对比表征学习的精细化泛化分析

    A Refined Generalization Analysis for Extreme Multi-class Supervised Contrastive Representation Learning

    [https://arxiv.org/abs/2605.07596](https://arxiv.org/abs/2605.07596)

    本文对极端多类别监督对比表征学习提出了更精细的泛化分析，改进了以往因要求各类别风险均匀集中而导致的、依赖于最稀有类别概率的悲观超额风险界。

    

    对比表征学习在多个机器学习领域取得了显著的实证成功，但其理论样本复杂度仍缺乏充分的理解。现有分析通常假设输入元组是独立同分布的，然而在大多数实际场景中，对比元组是从有限的带标签数据池中构建的，这会在元组之间引入依赖关系，从而违反了这一假设。虽然最近有一项工作使用U-统计量来估计总体风险，对该学习设置进行了分析，但其中使用的技术要求每个类别的风险均匀集中，使得超额风险界以 $\rho_{\min}^{-{1}/{2}}$ 的量级缩放，其中 $\rho_{\min}$ 表示最稀有类别的概率。在存在众多对整体总体贡献极小的尾部类别的极端多类别设置中，这种依赖关系可能过于悲观。

    arXiv:2605.07596v4 Announce Type: replace-cross  Abstract: Contrastive Representation Learning (CRL) has achieved strong empirical success in multiple machine learning disciplines, yet its theoretical sample complexity remains poorly understood. Existing analyses usually assume that input tuples are identically and independently distributed, an assumption violated in most practical settings where contrastive tuples are constructed from a finite pool of labeled data, inducing dependencies among tuples. While one recent work analyzed this learning setting using U-Statistics to estimate the population risk, the techniques used therein require the risk of each class to concentrate uniformly, making excess risk bounds scale in the order of $\rho_{\min}^{-{1}/{2}}$ where $\rho_{\min}$ denotes the probability of the rarest class. Such a dependency can be overly pessimistic in the extreme multiclass settings where there are many tail classes which contribute minimally to the overall population
    
[^450]: 基于自适应ε-约束分解的多目标贝叶斯优化

    Multi-Objective Bayesian Optimization via Adaptive \varepsilon-Constraints Decomposition

    [https://arxiv.org/abs/2604.15959](https://arxiv.org/abs/2604.15959)

    提出STAGE-BO方法，通过定位代理Pareto前沿上最大未覆盖间隙并自适应定义ε-约束，将多目标贝叶斯优化分解为一系列由约束期望改进高效求解的子问题，无需超体积计算即可实现均匀的Pareto覆盖并自然处理约束与偏好。

    

    多目标贝叶斯优化（MOBO）为优化多个昂贵的黑盒函数提供了一个有原则的框架。然而，现有的MOBO方法在覆盖性、可扩展性以及处理约束和偏好方面往往存在困难。在本工作中，我们提出了STAGE-BO（序列化目标自适应间隙填充ε-约束贝叶斯优化）：通过分析代理Pareto前沿的覆盖情况，我们的方法识别出具有最大未覆盖间隙的Pareto前沿点，并利用其坐标在ε-约束方法中定义自适应约束，从而将问题转化为一系列不等式约束子问题，并通过约束期望改进采集函数高效求解。我们的方法无需计算超体积即可实现均匀的Pareto覆盖，并能自然地处理约束和偏好。在合成基准和真实世界基准上的实验证明了其优越的性能。

    arXiv:2604.15959v3 Announce Type: replace  Abstract: Multi-objective Bayesian optimization (MOBO) provides a principled framework for optimizing multiple expensive black-box functions. However, existing MOBO methods often struggle with coverage, scalability, and handling constraints and preferences. In this work we propose STAGE-BO, Sequential Targeting Adaptive Gap-Filling $\varepsilon$-Constraint Bayesian Optimization: by analyzing the coverage of the surrogate Pareto front, our method identifies the Pareto front point with the largest uncovered gap, and uses its coordinates to define adaptive constraints in $\varepsilon$-constraint method, which transforms the problem into a sequence of inequality-constrained subproblems, efficiently solved via constrained expected improvement acquisition. Our approach provides uniform Pareto coverage without hypervolume computation and naturally handles constraints and preferences. Experiments on synthetic and real-world benchmarks demonstrate supe
    
[^451]: 跨参数空间预测非线性系统的参数仿射动态模态分解

    Parameter-affine Dynamic Mode Decomposition for Predicting Nonlinear Systems Across Parameter Space

    [https://arxiv.org/abs/2604.12103](https://arxiv.org/abs/2604.12103)

    该论文提出了一种参数仿射的动态模态分解方法，使DMD模型无需重新训练即可跨参数空间预测非线性系统行为，从而摆脱了现有参数化降阶方法对插值量平滑变化假设的依赖。

    

    预测非线性系统在不同物理参数取值（如流体粘度或等离子体系统场强）下的行为，是数据驱动降阶建模（ROM）和科学机器学习中的一个核心问题。动态模态分解（DMD）是一种降阶建模技术，它利用最小二乘（LS）回归从快照数据中为非线性动力学构建开销低廉的线性代理模型。然而，DMD模型仅在其训练所用的参数值处有效，在其他参数值处必须从头重新训练。现有的参数化ROM方法通常在训练参数处分别拟合独立模型，然后将其模态、特征值、降阶算子或其他量插值到目标参数。这要求被插值的量在参数空间中平滑变化，而当训练参数样本稀疏或参数依赖关系……（摘要在此处被截断）

    arXiv:2604.12103v2 Announce Type: replace-cross  Abstract: Predicting how a nonlinear system behaves at different values of its underlying physical parameters, such as a fluid's viscosity or a plasma system's field strength, is a central problem in data-driven reduced-order modeling (ROM) and scientific machine learning. Dynamic mode decomposition (DMD) is a ROM technique that builds inexpensive linear surrogate models of nonlinear dynamics from snapshot data using least-squares (LS) regression. However, a DMD model is valid only at the parameter values it was trained on, and must be retrained from scratch elsewhere. Existing parametric ROM methods generally fit separate models at the training parameters, then interpolate their modes, eigenvalues, reduced operators or other quantities to a target parameter. This requires the interpolated quantities to vary smoothly across the parameter space, and this assumption becomes unreliable when training parameter samples are sparse or the param
    
[^452]: QShield：混合量子-经典神经网络的基于分析的鲁棒性审计

    QShield: Analysis-Guided Robustness Auditing of Hybrid Quantum-Classical Neural Networks

    [https://arxiv.org/abs/2604.10933](https://arxiv.org/abs/2604.10933)

    QShield 是一个分析引导的审计框架，通过精确剖析量子组件的计算内容、构建自适应攻击与匹配的经典对照实验，来检验混合量子-经典神经网络的鲁棒性优势并追溯其真正来源。

    

    混合量子-经典神经网络通常被报告比经典网络对对抗样本更具鲁棒性，但这些说法很少在适配后的攻击下得到检验，而且鲁棒性的来源也很少被识别出来。我们提出了 QShield，一个用于审计此类说法的分析引导框架。QShield 首先精确确定量子组件到底计算了什么，然后利用这一点推导出自适应攻击和匹配的经典对照组，将任何存留下来的鲁棒性增益归因于其来源，将其与对抗训练进行比较，并在预先设定的实验中检验由此得出的设计经验。该框架的核心是一个判据，用于识别纠缠电路何时会产生经典测量统计。我们将 QShield 应用于两种混合设计。第一种是 QShield-Net，它在 ResNet-18 上添加了一个噪声感知的量子分支，在 96 组比较中的 94 组中，其攻击成功率低于相同初始化的基线 CNN……

    arXiv:2604.10933v3 Announce Type: replace-cross  Abstract: Hybrid quantum--classical neural networks are often reported to be more robust to adversarial examples than classical networks, yet these claims are rarely tested against adapted attacks, and the source of the robustness is rarely identified. We introduce QShield, an analysis-guided framework for auditing such claims. QShield first establishes exactly what the quantum component computes, then uses this to derive adaptive attacks and matched classical controls, attribute any surviving gain to its source, compare it with adversarial training, and test the resulting design lessons in pre-specified experiments. At its core is a criterion that identifies when an entangling circuit produces classical measurement statistics. We apply QShield to two hybrid designs. The first, QShield-Net, adds a noise-aware quantum branch to a ResNet-18 and has a lower attack success rate than an identically initialized baseline CNN in 94 of 96 compari
    
[^453]: Muon$^2$：通过自适应二阶矩预条件化提升Muon

    Muon$^2$: Boosting Muon via Adaptive Second-Moment Preconditioning

    [https://arxiv.org/abs/2604.09967](https://arxiv.org/abs/2604.09967)

    Muon$^2$在正交化之前引入Adam风格的自适应二阶矩预条件化，显著改善动量矩阵的病态谱结构，从而以更少的Newton–Schulz迭代同时提升Muon优化器的正交化质量与效率。

    

    Muon通过迭代正交化利用神经网络更新的矩阵结构，已成为大规模基础模型预训练中一种颇具前景的优化器。然而，Muon的正交化质量取决于所执行的Newton–Schulz（NS）迭代次数，由于其不小的计算与通信开销，这带来了效率方面的挑战。我们提出Muon$^2$——Muon的一个扩展，通过在正交化之前应用Adam风格的自适应二阶矩预条件化来同时提升质量与效率。我们的关键洞察是，Muon中极分解近似的核心挑战在于病态的动量矩阵，而Muon$^2$显著改善了其谱结构，从而更快地收敛到实际充分意义上的正交化。我们进一步通过方向对齐来刻画实际正交化质量，在此条件下Muon$^2$展

    arXiv:2604.09967v3 Announce Type: replace-cross  Abstract: Muon has emerged as a promising optimizer for large-scale foundation model pre-training by exploiting the matrix structure of neural network updates through iterative orthogonalization. However, the orthogonalization quality of Muon hinges on the number of Newton--Schulz (NS) iterations performed, which poses efficiency challenges due to its non-trivial computation and communication cost. We propose Muon$^2$, an extension of Muon, to improve both quality and efficiency by applying Adam-style adaptive second-moment preconditioning before orthogonalization. Our key insight is that the core challenge of polar approximation in Muon lies in the ill-conditioned momentum matrix, of which the spectrum is substantially improved by Muon$^2$, leading to faster convergence toward a practically sufficient orthogonalization. We further characterize the practical orthogonalization quality via directional alignment, under which Muon$^2$ demons
    
[^454]: 基于拍卖机制的在线策略自适应方法以应对演化目标

    Auction-Based Online Policy Adaptation for Evolving Objectives

    [https://arxiv.org/abs/2604.02151](https://arxiv.org/abs/2604.02151)

    提出了一种基于拍卖机制的模块化多目标强化学习框架，每个目标由自利的局部策略通过竞标争夺动作执行权，实现动态且可解释的目标间权衡，并能通过简单地增删策略快速适应目标的动态变化。

    

    我们研究多目标强化学习问题，其中目标来自同一族——例如可达性目标类——并且可能在运行时出现或消失。我们的目标是设计能够随着活跃目标集合的变化而高效调整自身行为的自适应策略。为了解决这一问题，我们提出了一个模块化框架，其中每个目标由一个自利的局部策略支撑，协调则通过一种新颖的基于拍卖的机制实现：各策略竞标执行其动作的权利，出价反映了当前状态的紧迫程度。出价最高者获得动作选择权，从而在目标之间实现动态且可解释的权衡。回到原始的自适应问题，当目标发生变化时，系统只需添加或移除相应的策略即可完成适应。此外，由于目标来自同一族，参数的相同副本……

    arXiv:2604.02151v3 Announce Type: replace  Abstract: We consider multi-objective reinforcement learning problems where objectives come from an identical family---such as the class of reachability objectives---and may appear or disappear at runtime. Our goal is to design adaptive policies that can efficiently adjust their behaviors as the set of active objectives changes. To solve this problem, we propose a modular framework where each objective is supported by a selfish local policy, and coordination is achieved through a novel auction-based mechanism: policies bid for the right to execute their actions, with bids reflecting the urgency of the current state. The highest bidder selects the action, enabling a dynamic and interpretable trade-off among objectives. Going back to the original adaptation problem, when objectives change, the system adapts by simply adding or removing the corresponding policies. Moreover, as objectives arise from the same family, identical copies of a parameter
    
[^455]: AMShortcut：一种推理与训练高效的非晶材料逆向设计模型

    AMShortcut: An Inference- and Training-Efficient Inverse Design Model for Amorphous Materials

    [https://arxiv.org/abs/2603.29812](https://arxiv.org/abs/2603.29812)

    本文提出AMShortcut，一种推理与训练高效的非晶材料概率生成模型，仅需少量采样步骤即可根据目标性能准确生成非晶材料的原子结构。

    

    非晶（无序）材料是指缺乏长程原子有序性、但具有复杂短程和中程有序结构的固体，需要至少包含数百到数千个原子的模拟晶胞才能准确捕捉其多样的局部原子环境。为了推动具有目标性能的非晶材料设计，基于概率生成模型的逆向设计已成为一种有前景的方法，该方法可以根据给定的一组目标性能直接生成非晶材料的原子位置和元素种类。在本文中，我们关注此类模型的计算效率，提出了AMShortcut，一种面向非晶材料的推理与训练高效的概率生成模型。AMShortcut仅需少量采样步骤即可实现对非晶材料的准确推断，避免了过多采样步骤对推理效率造成的阻碍。AMShortcut可以被训练

    arXiv:2603.29812v2 Announce Type: replace  Abstract: Amorphous (disordered) materials are solids that lack long-range atomic order but possess complex short- and medium-range order, and require simulation cells with at least hundreds to thousands of atoms to accurately capture their diverse local atomic environments. To advance the design of amorphous materials with desired properties, inverse design with probabilistic generative models has emerged as a promising approach, which directly generates the atomic positions and elements of amorphous materials given a set of desired properties. In this paper, we focus on the computational efficiency of such models, introducing AMShortcut, an inference- and training-efficient probabilistic generative model for amorphous materials. AMShortcut enables accurate inference of amorphous materials with only a few sampling steps, mitigating the need for an excessive number of sampling steps that hinder inference efficiency. AMShortcut can be trained o
    
[^456]: ERPO：面向大型推理模型的Token级熵调控策略优化

    ERPO: Token-Level Entropy-Regulated Policy Optimization for Large Reasoning Models

    [https://arxiv.org/abs/2603.28204](https://arxiv.org/abs/2603.28204)

    该论文提出ERPO方法，通过有界熵门控强调高不确定性token、对参考相对策略变化进行位置分桶归一化并锚定序列级优势符号，解决了GRPO无法区分不同token位置信用分配的问题，从而提升大型推理模型的推理能力。

    

    基于可验证奖励的强化学习已显著提升了大型语言模型的推理能力。然而，组相对策略优化（GRPO）将一个序列级的优势信号广播到响应中的每一个token上，因此无法区分具有不同不确定性和学习动态的token位置。我们通过实验观察到，针对局部高熵区域的扰动比针对低熵区域的扰动更具破坏性。受此观察启发，我们提出了ERPO（熵调控策略优化），这是一种token级的信用分配方法，它使用有界熵门控来强调相对不确定的token，在相对位置分桶内对相对于参考模型的策略变化进行归一化，并将得到的token级信号锚定到序列级优势的符号上。ERPO既不需要学习的过程奖励模型，也不需要额外的……

    arXiv:2603.28204v3 Announce Type: replace-cross  Abstract: Reinforcement learning from verifiable rewards has substantially improved the reasoning capabilities of large language models. Group Relative Policy Optimization (GRPO), however, broadcasts one sequence-level advantage to every token in a response and therefore cannot distinguish token positions with different uncertainty and learning dynamics. We empirically observe that perturbations targeting localized high-entropy regions are more damaging than perturbations targeting low-entropy regions. Motivated by this observation, we propose \textbf{ERPO} (Entropy-Regulated Policy Optimization), a token-level credit-assignment method that uses a bounded entropy gate to emphasize relatively uncertain tokens, normalizes reference-relative policy changes within relative-position buckets, and anchors the resulting token signal to the sign of the sequence-level advantage. ERPO requires neither a learned process-reward model nor additional s
    
[^457]: 异构图上的代价敏感邻域聚合：何时逐边路由有帮助？

    Cost-Sensitive Neighborhood Aggregation for Heterophilous Graphs: When Does Per-Edge Routing Help?

    [https://arxiv.org/abs/2603.24291](https://arxiv.org/abs/2603.24291)

    提出代价敏感邻域聚合（CSNA）GNN层，通过在学习投影中计算边端点距离来区分同类与跨类邻居并分别加权处理，从而阐明异配图中逐边路由何时能带来收益。

    

    消息传递图神经网络（GNN）会聚合相邻节点的特征，这在异配性情形下可能造成损害，即当相连节点的标签往往不同时。我们区分了两种异配情形：对抗性异配，此时跨类边会稀释类别信号并损害分类性能；以及信息性异配，此时异配结构本身携带有用信号。我们探究何时需要单独处理每条边的消息（逐边路由），何时对所有边一视同仁即可。为研究这一问题，我们提出了代价敏感邻域聚合（CSNA），这是一种GNN层，它在学习到的投影空间中计算每条边两个端点之间的距离，并利用该距离在两个具有独立变换的通道中对每条消息进行加权，分别对应可能的同类邻居和可能的跨类邻居。在一个上下文随机块模型下，我们证明了均值聚合可以……（原文在此处截断）

    arXiv:2603.24291v3 Announce Type: replace-cross  Abstract: Message-passing graph neural networks (GNNs) aggregate the features of neighboring nodes, which can hurt under heterophily, i.e., when connected nodes tend to differ in label. We distinguish two heterophily regimes, namely adversarial, where cross-class edges dilute the class signal and harm classification, and informative, where the heterophilous structure itself carries useful signal. We ask when it helps to process the message of each edge individually (per-edge routing), and when it suffices to treat all edges alike. To study this question, we introduce Cost-Sensitive Neighborhood Aggregation (CSNA), a GNN layer that computes the distance between the endpoints of each edge in a learned projection. It uses this distance to weight each message in two channels with independent transformations, for likely same-class and likely cross-class neighbors. Under a contextual stochastic block model, we show that mean aggregation can re
    
[^458]: 数字市场中建设者饱和效应的经济学

    The Economics of Builder Saturation in Digital Markets

    [https://arxiv.org/abs/2603.23685](https://arxiv.org/abs/2603.23685)

    本文提出“建设者饱和效应”模型，指出尽管AI大幅降低了数字生产成本使生产者数量激增，但有限的人类注意力导致单个生产者收益递减、市场集中度上升，最终加剧竞争并形成赢家通吃的市场格局。

    

    生成式AI系统的最新进展大幅降低了数字生产的成本，引发了一种叙事：软件创作的广泛参与将催生大量可行公司的涌现。本文对这一假设提出了挑战。我们引入了“建设者饱和效应”，形式化了一个生产规模可弹性扩张但人类注意力保持有限的模型。在边际成本接近零且可自由进入的市场中，生产者数量的增加会稀释平均注意力和每个生产者的回报，即使总产出在持续扩张。将该框架扩展以纳入质量异质性和强化动态后，我们证明均衡结果表现为平均收益递减和集中度不断上升，与幂律型分布相一致。这些结果表明，AI赋能的民主化生产更可能加剧竞争，并产生“赢家通吃大多数”的结果。

    arXiv:2603.23685v3 Announce Type: replace-cross  Abstract: Recent advances in generative AI systems have dramatically reduced the cost of digital production, fueling narratives that widespread participation in software creation will yield a proliferation of viable companies. This paper challenges that assumption. We introduce the Builder Saturation Effect, formalizing a model in which production scales elastically but human attention remains finite. In markets with near-zero marginal costs and free entry, increases in the number of producers dilute average attention and returns per producer, even as total output expands. Extending the framework to incorporate quality heterogeneity and reinforcement dynamics, we show that equilibrium outcomes exhibit declining average payoffs and increasing concentration, consistent with power-law-like distributions. These results suggest that AI-enabled, democratised production is more likely to intensify competition and produce winner-take-most outcom
    
[^459]: 基于置信度的解码在随机排序下的扩散语言模型中被证明是高效的

    Confidence-Based Decoding is Provably Efficient for Diffusion Language Models under Random Ordering

    [https://arxiv.org/abs/2603.22248](https://arxiv.org/abs/2603.22248)

    本文首次建立了扩散语言模型中基于置信度解码策略的理论分析框架，证明了基于熵和的置信度解码方法在随机排序下是可证明高效的。

    

    扩散语言模型已成为自回归模型在语言建模中一种有前景的替代方案，它允许灵活的生成顺序以及多个token的并行生成。然而，这种灵活性带来了自回归模型中不存在的一个挑战：解码策略——即决定每次迭代中生成token的顺序和数量的机制——会显著影响采样效率。在实践探索的各种解码策略中，基于置信度的方法（即根据预测置信度自适应地选择要揭示哪些token以及揭示多少个）展现出了出色的经验性能。尽管取得了这样的成功，我们对基于置信度解码的理论理解仍然有限。在这项工作中，我们建立了首个针对扩散语言模型中基于置信度解码的理论分析框架。我们重点研究了一种基于熵和的策略，该策略在均匀随机排序下继续揭示token……

    arXiv:2603.22248v2 Announce Type: replace-cross  Abstract: Diffusion language models (DLMs) have emerged as a promising alternative to autoregressive (AR) models for language modeling, allowing flexible generation order and parallel generation of multiple tokens. However, this flexibility introduces a challenge absent in AR models: the \emph{decoding strategy}---which determines the order and number of tokens generated at each iteration---critically affects sampling efficiency. Among decoding strategies explored in practice, confidence-based methods, which adaptively select which and how many tokens to unmask based on prediction confidence, have shown strong empirical performance. Despite this success, our theoretical understanding of confidence-based decoding remains limited. In this work, we develop the first theoretical analysis framework for confidence-based decoding in DLMs. We focus on an entropy sum-based strategy that continues unmasking tokens in a uniformly random order withi
    
[^460]: 原子表示学习的自条件去噪

    Self-Conditioned Denoising for Atomistic Representation Learning

    [https://arxiv.org/abs/2603.17196](https://arxiv.org/abs/2603.17196)

    本文提出自条件去噪（SCD），一种与骨干网络无关的自监督预训练目标，利用模型自身对干净几何结构的嵌入来条件化受扰副本的去噪，可适用于小分子、蛋白质、周期性材料和非平衡几何结构等所有原子数据领域，在匹配骨干网络和预训练数据的条件下相比标准方法将下游预测误差降低20-45%。

    

    语言与视觉领域大规模预训练的成功启发了物理科学基础模型的发展；然而，针对原子数据的无标签预训练方法仍然研究不足。迄今为止，基于DFT力-能量标签的有监督预训练为下游性质预测带来了最大收益，优于仍然局限于基态几何结构或单一原子数据领域的自监督学习（SSL）方法。我们通过自条件去噪解决了这些不足，这是一种与骨干网络无关的重构目标，其中模型自身对干净几何结构的嵌入（自嵌入）为受扰副本的去噪提供条件。SCD适用于任何原子领域，包括小分子、蛋白质、周期性材料和非平衡几何结构。在骨干网络和预训练数据匹配的情况下，SCD相比标准方法将误差降低了20-45%。

    arXiv:2603.17196v2 Announce Type: replace  Abstract: The success of large-scale pre-training in language and vision has inspired the development of foundation models for the physical sciences; however, label-free pre-training methods for atomistic data remain under-investigated. To date, supervised pre-training on DFT force-energy labels has provided the largest benefit to downstream property prediction, outperforming self-supervised learning (SSL) methods that remain limited to ground-state geometries or single domains of atomistic data. We address these shortcomings with Self-Conditioned Denoising (SCD), a backbone-agnostic reconstruction objective in which the model's own embedding of a clean geometry, its self-embedding, conditions the denoising of a corrupted copy. SCD applies to any atomistic domain, including small molecules, proteins, periodic materials, and non-equilibrium geometries. With backbone and pre-training data matched, SCD reduces error by 20-45% relative to standard
    
[^461]: 诊断用于压缩数学推理的无监督强化学习：截断规避与策略崩溃

    Diagnosing Unsupervised RL for Compressing Mathematical Reasoning: Truncation Avoidance and Policy Collapse

    [https://arxiv.org/abs/2603.16578](https://arxiv.org/abs/2603.16578)

    该论文通过长度与熵内在奖励的无监督强化学习在固定预算下压缩数学推理，发现模型可短暂实现“截断规避”式压缩随后发生策略崩溃，且基线数学能力越强的模型压缩区间越长、崩溃越晚。

    

    在固定回复预算内压缩数学推理是一个实用但研究不足的场景，其中未生成EOS标记就达到生成上限的回复是不完整的。我们研究带有内在长度与熵奖励的无监督强化学习（RL）能否改善这种固定预算下的结果。我们通过“截断规避”来操作化压缩这一概念：即经EOS验证的截断率下降，同时数学准确率得到维持或提升。在四个大型语言模型（LLM）上，直接的长度惩罚（LP）和累积token熵惩罚（Ent）都可以在策略崩溃之前产生一个短暂的压缩区间。在所评估的模型中，更高的基线数学性能通常对应更长的压缩区间和更晚的崩溃。我们进一步对token熵轨迹进行聚类，构建了一个回复级别的熵空间，其探索区域的扩张速率……（摘要在此处截断）

    arXiv:2603.16578v2 Announce Type: replace-cross  Abstract: Compressing mathematical reasoning within a fixed response budget is a practical but underexplored setting, where responses that reach the generation limit without an EOS token are incomplete. We study whether unsupervised reinforcement learning (RL) with intrinsic lengthand entropy-based rewards can improve this fixed-budget outcome. We operationalize compression through truncation avoidance: the EOS-verified truncation rate decreases while mathematical accuracy is maintained or improved. Across four Large Language Models (LLMs), a direct length penalty (LP) and a cumulative token-entropy penalty (Ent) can produce a transient compression regime before policy collapse. Across the evaluated models, higher baseline mathematical performance is generally associated with a longer regime and later collapse. We further cluster tokenentropy trajectories to construct a responselevel entropy space. The expansion rate of its explored regi
    
[^462]: 在流形学习中利用数据不对称性

    Harnessing Data Asymmetry in Manifold Learning

    [https://arxiv.org/abs/2603.11396](https://arxiv.org/abs/2603.11396)

    提出基于芬斯勒几何的流形学习流程，通过构建不对称的不相似性并在芬斯勒空间中嵌入来利用数据样本非均匀性所固有的不对称信息，从而将不对称嵌入器的适用范围从有向数据拓展到任意数据。

    

    流形学习是数据分析与可视化核心的基础任务，其目标是通过在低维嵌入中保留成对不相似性来捕捉复杂高维数据背后的简单底层结构。传统方法依赖于对称的黎曼几何，因此强制使用对称的不相似性与嵌入空间（例如欧几里得空间）。然而，这在实践中丢弃了数据样本非均匀性所固有的宝贵的不对称信息。我们建议通过转向芬斯勒几何——黎曼几何的一种不对称推广——来利用这种不对称性，并提出一个芬斯勒流形学习流程，该流程构建不对称的不相似性并嵌入到芬斯勒空间中。这极大地拓宽了现有不对称嵌入器的适用范围，使其从传统的有向数据扩展到任意数据。我们还通过将当前的参考方法推广到不对称设定来现代化不对称嵌入器……

    arXiv:2603.11396v2 Announce Type: replace  Abstract: Manifold learning is a fundamental task at the core of data analysis and visualisation. It aims to capture the simple underlying structure of complex high-dimensional data by preserving pairwise dissimilarities in low-dimensional embeddings. Traditional methods rely on symmetric Riemannian geometry, thus forcing symmetric dissimilarities and embedding spaces, e.g. Euclidean. However, this discards in practice valuable asymmetric information inherent to the non-uniformity of data samples. We suggest to harness this asymmetry by switching to Finsler geometry, an asymmetric generalisation of Riemannian geometry, and propose a Finsler manifold learning pipeline that constructs asymmetric dissimilarities and embeds in a Finsler space. This greatly broadens the applicability of existing asymmetric embedders beyond traditionally directed data to any data. We also modernise asymmetric embedders by generalising current reference methods to as
    
[^463]: 迈向统一的多模态表征学习：文本、图像与点云的对比对齐

    Toward Unified Multimodal Representation Learning: Contrastive Alignment of Text, Image, and Point Cloud

    [https://arxiv.org/abs/2603.07874](https://arxiv.org/abs/2603.07874)

    本文提出对比张量预训练（CTP），将传统的成对相似度矩阵扩展为多模态相似度张量，实现了文本、图像与点云三种模态的联合对比对齐学习。

    

    对比语言-图像预训练（CLIP）在对齐视觉与文本表征方面展现出了令人瞩目的性能。近期的研究已将这一范式扩展到3D视觉领域，其中一种常见策略是通过成对对比目标将点云表征与文本和图像特征进行对齐。然而，这种成对的形式是对模态对分别进行优化，而非对多模态元组进行联合优化。在本文中，我们提出了对比张量预训练（Contrastive Tensor Pre-training, CTP），这是一个联合对比学习框架，它将成对相似度矩阵扩展为多模态相似度张量，用于文本-图像-点云的对齐。我们进一步研究了联合多模态学习的两个关键方面：首先，我们证明了一个简单的几何评分器能够有效对齐三种模态的表征；其次，我们识别出由联合元组构建所引入的部分匹配负样本，并证明对这些负样本进行掩码处理可以改善联合学习的效果。

    arXiv:2603.07874v2 Announce Type: replace-cross  Abstract: Contrastive Language-Image Pre-training (CLIP) has shown impressive performance in aligning visual and textual representations. Recent works have extended this paradigm to 3D vision, where a common strategy is to align point-cloud representations with text and image features through pairwise contrastive objectives. However, such pairwise formulations optimize modality pairs separately rather than multimodal tuples jointly. In this paper, we propose Contrastive Tensor Pre-training (CTP), a joint contrastive learning framework that extends the pairwise similarity matrix to a multimodal similarity tensor for text--image--point-cloud alignment. We further study two key aspects of joint multimodal learning. First, we show that a simple geometric scorer can effectively align the three modality representations. Second, we identify partial-match negatives introduced by joint tuple construction and show that masking them improves joint 
    
[^464]: 超越数据划分：基于差分隐私的全数据保形预测

    Beyond Data Splitting: Full-Data Conformal Prediction by Differential Privacy

    [https://arxiv.org/abs/2603.07522](https://arxiv.org/abs/2603.07522)

    该论文提出了一种无需数据划分的全数据隐私保护保形预测框架，利用差分隐私诱导的稳定性控制样本内外的保形分数差距，并通过精细的机制特异性稳定性分析实现了名义覆盖水平的渐近恢复，生成比传统数据划分方法更锐利的预测集。

    

    隐私保护与不确定性量化在数据驱动的决策中日益重要。保形预测能够提供有限样本下的边际覆盖率保证，但现有的隐私保护方法通常依赖数据划分，从而降低了有效样本量。我们提出了一种无需数据划分的全数据隐私保护保形预测框架。该框架利用差分隐私所诱导的稳定性来控制样本内与样本外保形分数之间的差距，并结合一种保守的私有分位数计算方法，以防止覆盖率不足。我们证明，一般的差分隐私保证能够给出一个普遍适用的覆盖率下界，但通常无法恢复名义的 $1-\alpha$ 覆盖水平。随后，我们提供了针对特定隐私机制的精细化稳定性分析，从而实现名义覆盖水平的渐近恢复。实验表明，与基于数据划分的隐私方法相比，我们的方法能够生成更锐利的预测集。

    arXiv:2603.07522v2 Announce Type: replace-cross  Abstract: Privacy protection and uncertainty quantification are increasingly important in data-driven decision making. Conformal prediction provides finite-sample marginal coverage, but existing private approaches often rely on data splitting, reducing the effective sample size. We propose a full-data privacy-preserving conformal prediction framework that avoids splitting. Our framework leverages stability induced by differential privacy to control the gap between in-sample and out-of-sample conformal scores, and pairs this with a conservative private quantile routine designed to prevent under-coverage. We show that a generic differential privacy guarantee yields a universal coverage floor, yet cannot generally recover the nominal $1-\alpha$ level. We then provide a refined, mechanism-specific stability analysis and yields asymptotic recovery of the nominal level. Experiments demonstrate sharper prediction sets than the split-based priva
    
[^465]: SurgUn：利用扩散模型中的概念可识别性实现基于梯度的“外科手术式”机器遗忘

    SurgUn: Exploiting Concept Identifiability in Diffusion Models for Gradient-Based Surgical Unlearning

    [https://arxiv.org/abs/2603.00975](https://arxiv.org/abs/2603.00975)

    该论文提出SurgUn方法，借鉴倒摄干扰原理，通过干扰物条件化的梯度竞争（对目标概念梯度上升、对多样干扰物梯度下降）将机器遗忘建模为受控竞争，从而在精准擦除扩散模型中特定概念的同时避免损害共享生成能力。

    

    已部署的文本到图像扩散模型日益需要事后概念遗忘能力，以在不进行完全重新训练的情况下应对版权主张、艺术家退出、安全更新以及受保护内容的风险缓解。其中的核心挑战是“擦除-保留”失衡问题：激进的更新虽然能抑制目标概念，却会损害模型的共享能力；而保守的或基于锚点的更新虽然能保持生成质量，却使概念仍可通过相关、组合、改写或对抗性提示被恢复。受倒摄干扰机制的启发，我们提出了SurgUn，它将遗忘视为一种受控竞争，而非直接删除或一对一重分配。SurgUn通过干扰物条件化的梯度竞争来实例化倒摄式概念干扰：目标概念上的梯度上升会削弱目标条件下的去噪或流匹配行为，同时在语义多样的干扰物集合上进行梯度下降，从而引入竞争性的非目标轨迹……

    arXiv:2603.00975v3 Announce Type: replace-cross  Abstract: Deployed text-to-image diffusion models increasingly require post hoc concept unlearning to address copyright claims, artist opt-outs, safety updates, and protected content mitigation without full retraining. A central challenge is erase-retain imbalance: aggressive updates suppress targets but damage shared capabilities, while conservative or anchor-based updates preserve quality yet leave concepts recoverable through related, compositional, paraphrased, or adversarial prompts. Inspired by retroactive interference, we propose SurgUn, which treats forgetting as controlled competition rather than direct deletion or one-to-one reassignment. SurgUn instantiates retroactive concept interference via distractor-conditioned gradient competition: target-gradient ascent weakens target-conditioned denoising or flow-matching behavior, while descent over a semantically diverse distractor set introduces competing non-target trajectories und
    
[^466]: 基于多尺度图正则化的持续性非负矩阵分解

    Persistent Nonnegative Matrix Factorization via Multi-Scale Graph Regularization

    [https://arxiv.org/abs/2602.22536](https://arxiv.org/abs/2602.22536)

    提出持续性非负矩阵分解（pNMF），利用零维持续性同调构建极小充分尺度集，并通过多尺度图正则化与跨尺度耦合在内在连通性转变处学习有序嵌入序列，同时给出扰动界与指数局部化的理论保证。

    

    非负矩阵分解（NMF）及其基于图的扩展通常只产生单一嵌入，使得表示在不同连通性分辨率下的演化问题尚未得到探索。我们提出了持续性非负矩阵分解，它在内在连通性转变处学习有序的嵌入序列。利用零维持续性同调，pNMF 构建了一个规范的极小充分尺度集，该集合对每个不同的连通分量计数仅表示一次。图正则化捕捉特定尺度的几何结构，而跨尺度耦合则促进相邻嵌入之间的连续性。我们刻画了跨尺度的图与嵌入变化，并在固定基的条件下，利用一致强制性的块三对角嵌入算子建立了扰动界，以及来自图支撑发生变化的尺度的贡献的条件指数局部化。一种双块交替算法……（原文摘要在此处截断）

    arXiv:2602.22536v2 Announce Type: replace  Abstract: Nonnegative matrix factorization (NMF) and its graph-based extensions typically produce a single embedding, leaving the evolution of representations across connectivity resolutions unexplored. We propose persistent nonnegative matrix factorization (pNMF), which learns an ordered embedding sequence at intrinsic connectivity transitions. Using zero-dimensional persistent homology, pNMF constructs a canonical minimal sufficient scale set that represents each distinct connected-component count once. Graph regularization captures scale-specific geometry, while cross-scale coupling promotes continuity between adjacent embeddings. We characterize cross-scale graph and embedding variation and, for fixed bases, exploit the uniformly coercive block tridiagonal embedding operator to establish perturbation bounds and conditional exponential localization of contributions from scales where graph support changes. A two-block alternating algorithm u
    
[^467]: DohaScript：一个面向连续手写印地语文本的大规模多书写者数据集

    DohaScript: A Large-Scale Multi-Writer Dataset for Continuous Handwritten Hindi Text

    [https://arxiv.org/abs/2602.18089](https://arxiv.org/abs/2602.18089)

    该论文推出了DohaScript——一个由531位书写者抄写相同六首印地语对句构建的大规模平行多书写者手写印地语数据集，支持对书写者风格差异的系统分析，并揭示连续手写天城文识别对当代OCR系统而言仍是难题。

    

    尽管印地语拥有数亿母语使用者，但用于书写印地语的天城文手写文本在公开基准数据集中仍严重不足，现有数据集主要聚焦于孤立字符且缺乏书写者多样性。我们提出了DohaScript，一个从531位贡献者收集的手写印地语文本平行多书写者数据集。通过让每位书写者抄写相同的六首传统印地语对句，DohaScript在保持语言内容不变的同时，能够系统地分析书写者特定的风格差异。该数据集具有不可识别个人身份的人口统计元数据、基于图像分辨率和清晰度的客观质量筛选，以及用于分层评估的页面级版面难度标注。基线评估表明，即使对于当代OCR系统，连续手写天城文识别仍然具有挑战性。词级生成式基线进一步证明……

    arXiv:2602.18089v2 Announce Type: replace-cross  Abstract: Despite hundreds of millions of native speakers, handwritten Devanagari, the script used for Hindi, remains significantly underrepresented in public benchmarks, which predominantly focus on isolated characters and lack writer diversity. We introduce DohaScript, a parallel multi-writer dataset of handwritten Hindi text collected from 531 contributors. By having every writer transcribe the same six traditional Hindi couplets (dohas), DohaScript enables systematic analysis of writer-specific stylistic variation while holding linguistic content constant. The dataset features non-identifiable demographic metadata, objective quality curation based on image resolution and sharpness, and page-level layout difficulty annotations for stratified evaluation. Baseline evaluations reveal that continuous handwritten Devanagari recognition remains challenging even for contemporary OCR systems. A word-level generative baseline further demonstra
    
[^468]: 更多的Token是理性的吗？作为自适应资源理性的语言模型推理时扩展

    Are More Tokens Rational? Inference-Time Scaling in Language Models as Adaptive Resource Rationality

    [https://arxiv.org/abs/2602.10329](https://arxiv.org/abs/2602.10329)

    本文通过变量归因任务系统地操控任务复杂度，研究语言模型推理时扩展能否在缺乏计算成本显式奖励的情况下涌现自适应资源理性。

    

    人类推理受到资源理性的塑造——即在约束条件下优化性能。最近，推理时扩展已成为一种强大的范式，通过扩展测试时的计算来提升大语言模型的推理性能。具体而言，指令微调模型在推理过程中显式地生成长推理步骤，而大型推理模型（LRM）则通过强化学习训练来发现能够最大化准确率的推理路径。然而，目前尚不清楚这种扩展能否在与计算成本无直接关系的显式奖励下涌现出资源理性。我们引入了一个变量归因任务，在该任务中，模型需要在给定候选变量、输入输出试验样本和预定义逻辑函数的条件下，推断出哪些变量决定了结果。通过改变候选变量和试验样本的数量，我们系统地操控任务复杂度。两种模型都表现出一种趋……（摘要在此处被截断）

    arXiv:2602.10329v2 Announce Type: replace-cross  Abstract: Human reasoning is shaped by resource rationality -- optimizing performance under constraints. Recently, inference-time scaling has emerged as a powerful paradigm to improve the reasoning performance of Large Language Models by expanding test-time computation. Specifically, instruction-tuned (IT) models explicitly generate long reasoning steps during inference, whereas Large Reasoning Models (LRMs) are trained by reinforcement learning to discover reasoning paths that maximize accuracy. However, it remains unclear whether resource-rationality can emerge from such scaling without explicit reward related to computational costs. We introduce a Variable Attribution Task in which models infer which variables determine outcomes given candidate variables, input-output trials, and predefined logical functions. By varying the number of candidate variables and trials, we systematically manipulate task complexity. Both models exhibit a tr
    
[^469]: 面向有偏AI反馈对齐的统计框架

    A Statistical Framework for Alignment with Biased AI Feedback

    [https://arxiv.org/abs/2602.08259](https://arxiv.org/abs/2602.08259)

    本文提出了一个容纳异构数据分布的统计对齐框架，并在此框架下设计了两种去偏方法——通过残差校正与密度比重加权增强的DB-DPO，以及无需参数化奖励模型、直接估计人类偏好概率的DIPO——从而在利用有偏AI裁判反馈进行对齐时消除系统性偏差并提供理论保证。

    

    现代对齐流程正日益用大语言模型的评估（LLM-as-a-Judge，即“以大模型为裁判”）来取代昂贵的人类偏好标注。然而，与高质量的人类反馈数据集相比，AI标注可能存在系统性偏差。在本文中，我们在一个通用框架内开发了两种去偏对齐方法，该框架能够容纳异构的响应生成分布和外部人类反馈来源。去偏直接偏好优化（DB-DPO）在标准DPO的基础上增加了基于残差的校正和密度比重加权，以缓解系统性偏差，同时保留了DPO的计算效率。去偏身份偏好优化（DIPO）则直接估计人类偏好概率，而无需施加参数化奖励模型。我们为这两种方法提供了理论保证：DB-DPO为大规模对齐提供了一种实用且计算高效的解决方案。

    arXiv:2602.08259v2 Announce Type: replace-cross  Abstract: Modern alignment pipelines are increasingly replacing expensive human preference labels with evaluations from large language models (LLM-as-a-Judge). However, AI labels can be systematically biased compared to high-quality human feedback datasets. In this paper, we develop two debiased alignment methods within a general framework that accommodates heterogeneous response-generation distributions and external human-feedback sources. Debiased Direct Preference Optimization (DB-DPO) augments standard DPO with a residual-based correction and density-ratio reweighting to mitigate systematic bias, while retaining DPO's computational efficiency. Debiased Identity Preference Optimization (DIPO) directly estimates human preference probabilities without imposing a parametric reward model. We provide theoretical guarantees for both methods: DB-DPO offers a practical and computationally efficient solution for large-scale alignment, whereas 
    
[^470]: 迈向可靠的大语言模型评估：过程感知的度量与可审计的协作

    Toward Reliable LLM Evaluation: Process-Aware Measurement and Auditable Collaboration

    [https://arxiv.org/abs/2602.08229](https://arxiv.org/abs/2602.08229)

    该论文提出过程感知似然支持（PALS）方法，利用序列级条件交叉互信息在单次评分中量化每个推理步骤的增量预测贡献，并配合可审计的协作框架CoEvalChain，以解决黑盒基准评估中排名反转概率高达42%的可靠性问题。

    

    黑盒基准评估被广泛用于比较大型语言模型（LLM），然而仅凭报告的分数无法完整反映结果可靠性、推理稳定性以及评估流程本身的可信度。我们对50轮配置匹配评估的分析显示，排名反转概率最高可达42%。重复评估可以刻画分数的变异性和不确定性，但即使是稳定的汇总分数，也只能为逐步推理支持或流程完整性提供有限的证据。我们提出了一种过程级评估方法——过程感知似然支持（PALS），它能够在单次评分轮次中提取逐步的预测支持证据。通过序列级条件交叉互信息进行解释，PALS通过在保留或移除某一前序推理步骤的情况下比较同一目标，来量化该前序步骤的增量预测贡献。作为对这些过程诊断的补充，我们开发了CoEvalChain（摘要内容在此处被截断）

    arXiv:2602.08229v2 Announce Type: replace  Abstract: Black-box benchmark evaluation is widely used to compare LLMs, yet reported scores alone provide an incomplete picture of outcome reliability, reasoning stability, and the trustworthiness of evaluation procedures. Our analysis of 50 configuration-matched rounds reveals ranking inversion probabilities up to 42%. Repeated evaluation characterizes score variability and uncertainty, but even stable aggregate scores offer limited evidence of stepwise reasoning support or procedural integrity. We introduce a process-level evaluation method Process-Aware Likelihood Support (PALS), which extracts stepwise predictive-support evidence in a single scoring round. Interpreted through sequence-level conditional cross-mutual information, PALS quantifies the incremental predictive contribution of a preceding reasoning step by comparing the same target with that step retained or removed. Complementing these process diagnostics, we develop CoEvalChain
    
[^471]: 输入限制变化下软演员-评论家（SAC）算法的可行Lyapunov演员惩罚方法

    A Feasible Lyapunov Actor Penalty for Soft Actor Critic under Changing Input Limits

    [https://arxiv.org/abs/2602.04132](https://arxiv.org/abs/2602.04132)

    本文提出一种对SAC演员施加的可行Lyapunov下降惩罚，通过取收缩目标与可容许动作最优值中的较大者作为目标，使惩罚在最优可容许动作附近的椭球下水平集（Riccati度量）上为零，从而在输入限制变化下保证四旋翼跟踪控制的稳定性。

    

    系统模型可以以多种方式融入软演员-评论家（SAC）算法：作为回路中的控制器、作为演员动作的先验，或作为对演员的惩罚项。我们研究了一种对SAC演员施加的Lyapunov下降惩罚，其中Lyapunov函数是由数据辨识出的跟踪误差线性模型的Riccati二次型。首先，我们使下降目标在任意状态下均可达：它取收缩目标与可容许动作所能达到的最优值两者中的较大者，再加上一个小的松弛量。其次，我们证明了此时惩罚项在最优可容许模型动作附近预测二次型的某个下水平集上为零：当该动作位于可行域内部时，该集合是Riccati度量下的椭球；当动作发生饱和时，则带有线性边界项；而在原始目标无法满足之处，其半径收缩至一个松弛下限。第三，我们在2D和3D四旋翼跟踪任务上，将输入限幅按0.35至2倍的比例缩放后重新训练每个学习器。（摘要原文在此处截断）

    arXiv:2602.04132v5 Announce Type: replace-cross  Abstract: A model of the system can be given to soft actor critic (SAC) as a controller in the loop, as a prior on the actor's actions, or as a penalty on the actor. We study a Lyapunov decrease penalty on the SAC actor, where the Lyapunov function is the Riccati quadratic of a linear model of the tracking error identified from data. First, we make the decrease target attainable at every state: it is the larger of a contraction target and the best value an admissible action can reach, plus a small slack. Second, we show that the penalty is then zero on a sublevel set of the predicted quadratic around the best admissible model action, an ellipsoid in the Riccati metric when that action is interior, with a linear boundary term when it saturates and a radius that shrinks to a slack floor where the plain target cannot be met. Third, we retrain every learner with the input box scaled by 0.35 to 2 on 2D and 3D quadrotor tracking. With one sett
    
[^472]: SSNAPS：基于扩散逆采样的语音与背景噪声视听分离

    SSNAPS: Audio-Visual Separation of Speech and Background Noise with Diffusion Inverse Sampling

    [https://arxiv.org/abs/2602.01394](https://arxiv.org/abs/2602.01394)

    该论文提出SSNAPS方法，通过对干净语音和环境噪声分别建模扩散先验并进行生成式逆采样，实现了完全无监督的视听单麦克风语音分离与增强，在多数条件下词错误率超越有监督基线，并可扩展至画面外说话人分离和声学场景检测。

    

    本文解决了在真实世界环境噪声存在的情况下，视听单麦克风语音分离与增强的挑战。我们的方法基于生成式逆采样，使用专门的扩散先验分别对干净语音和环境噪声进行建模，并联合利用它们来恢复所有底层声源。为实现这一目标，我们重新构建了一种近期的逆采样器以适应我们的设定。我们在包含噪声的1、2和3个说话人的混合场景下进行评估。实验表明，尽管我们的方法完全是无监督的，但在大多数条件下（尤其是所有多说话人场景中），它在词错误率（WER）方面持续优于领先的监督基线方法。我们进一步将框架扩展至画面外说话人分离。此外，分离出的噪声成分具有高保真度，使其适用于声学场景的下游检测任务。演示页面：https://ssnaps2026.github.io/ssnaps2026/

    arXiv:2602.01394v3 Announce Type: replace-cross  Abstract: This paper addresses the challenge of audio-visual single-microphone speech separation and enhancement in the presence of real-world environmental noise. Our approach is based on generative inverse sampling, where we model clean speech and ambient noise with dedicated diffusion priors and jointly leverage them to recover all underlying sources. To achieve this, reformulate a recent inverse sampler to match our setting. We evaluate on mixtures of 1, 2, and 3 speakers with noise. Our experiments show that despite being entirely unsupervised, our method consistently outperforms leading supervised baselines in word error rate (WER) in most conditions, and in all multi-speaker ones. We further extend our framework to handle off-screen speaker separation. Moreover, the high fidelity of the separated noise component makes it suitable for downstream detection of the acoustic scene. Demo page: https://ssnaps2026.github.io/ssnaps2026/
    
[^473]: SEISMO：面向样本高效分子优化的可解释性感知、轨迹条件化LLM智能体

    SEISMO: Explanation-Aware, Trajectory-Conditioned LLM Agents for Sample-Efficient Molecular Optimisation

    [https://arxiv.org/abs/2602.00663](https://arxiv.org/abs/2602.00663)

    SEISMO通过利用预测器分数之外的信息（如任务描述、轨迹和可解释性反馈）作为指导信号，显著提升了分子优化的样本效率。

    

    摘要：优化分子以获得所需性质是化学科学中的一个核心瓶颈，尤其是在制药行业，它支撑着新药的发现。由于分子性质评估通常依赖于昂贵且速率受限的预测器（如实验测定），分子优化必须高度样本高效。为解决这一问题，我们引入了SEISMO，一种用于推理时分子优化的LLM智能体，它将现有方法中通常伴随预测器分数可用但被丢弃的信息转化为明确的指导信号。SEISMO不将预测器视为标量黑盒，而是将每个提议条件化于自然语言任务描述、完整优化轨迹以及从事后可解释性方法和子分数分解中衍生的机器可读反馈。在多种药物发现相关任务中，这持续提升了性能。

    arXiv:2602.00663v3 Announce Type: replace  Abstract: Optimizing molecules to achieve desired properties is a central bottleneck across the chemical sciences, particularly in the pharmaceutical industry, where it underlies the discovery of new drugs. Since molecular property evaluation often relies on costly and rate-limited oracles, such as experimental assays, molecular optimization must be highly sample-efficient. To address this, we introduce SEISMO, an LLM agent for inference-time molecular optimisation that turns information routinely available alongside the oracle score, but discarded by existing methods, into an explicit guidance signal. Rather than treating the oracle as a scalar black box, SEISMO conditions each proposal on a natural-language task description, the full optimization trajectory, and machine-readable feedback derived from post-hoc explainability methods and sub-score decompositions. Across a wide range of drug-discovery-relevant tasks, this consistently improves 
    
[^474]: GeoRC：地理定位推理链基准测试

    GeoRC: A Benchmark for Geolocation Reasoning Chains

    [https://arxiv.org/abs/2601.21278](https://arxiv.org/abs/2601.21278)

    本文提出首个由GeoGuessr冠军级专家构建的地理定位推理链基准GeoRC（涵盖500个场景的800条专家推理链），并发现Qwen 3作为LLM评委与人类专家评判的相关性最好。

    

    视觉语言模型（VLM）擅长识别照片的全局地理位置——其地理定位预测准确率可与最优秀的人类专家相媲美。但许多VLM在解释是哪些图像证据支撑了其预测时表现却出奇地差，即使它们的位置预测是正确的。在本文中，我们提出了GeoRC，这是首个直接源自冠军级GeoGuessr专家（包括现任世界冠军）的地理定位推理链基准测试。该基准包含来自GeoGuessr地图500个查询场景的800条真实（ground truth）推理链，专家推理链涵盖数百种不同的判别性属性，例如土壤特性、建筑风格和车牌形状。我们评估了LLM-as-a-judge和VLM-as-a-judge策略，用于根据专家推理链对VLM生成的推理链进行评分，结果发现Qwen 3 LLM-as-a-judge与人类专家（评判）的相关性最高。

    arXiv:2601.21278v3 Announce Type: replace-cross  Abstract: Vision Language Models (VLMs) are good at recognizing the global location of a photograph -- their geolocation prediction accuracy rivals the best human experts. But many VLMs are startlingly bad at explaining which image evidence led to their prediction, even when their location prediction is correct. In this paper, we introduce GeoRC, the first benchmark for geolocation reasoning chains sourced directly from Champion-tier GeoGuessr experts, including the reigning world champion. This benchmark consists of 800 ground truth reasoning chains across 500 query scenes from GeoGuessr maps, with expert chains addressing hundreds of different discriminative attributes, such as soil properties, architecture, and license plate shapes. We evaluate LLM-as-a-judge and VLM-as-a-judge strategies for scoring VLM-generated reasoning chains against our expert reasoning chains and find that Qwen 3 LLM-as-a-judge correlates best with human-expert
    
[^475]: 贝叶斯神经网络的管状黎曼拉普拉斯近似

    Tubular Riemannian Laplace Approximations for Bayesian Neural Networks

    [https://arxiv.org/abs/2512.24381](https://arxiv.org/abs/2512.24381)

    提出管状黎曼拉普拉斯（TRL）近似，将贝叶斯神经网络的后验建模为沿函数对称性诱导的低损失谷延伸的概率管，并利用Fisher/Gauss-Newton度量分离切向与横向不确定性，从而在高维参数空间中实现可扩展的近似贝叶斯推断。

    

    拉普拉斯近似是神经网络中近似贝叶斯推断最简单且最实用的方法之一，但其在欧几里得空间中的表述难以应对现代深度模型所具有的高度各向异性、弯曲的损失曲面以及大型对称群。最近的工作提出了黎曼和几何高斯近似来适应这种结构。基于这些思想，我们提出了管状黎曼拉普拉斯（TRL）近似。TRL将后验显式建模为一个概率管，该管沿着由函数对称性诱导出的低损失谷底延伸，并使用Fisher/Gauss-Newton度量将先验主导的切向不确定性与数据主导的横向不确定性分离开来。我们将TRL解释为一种可扩展的重参数化高斯近似，它利用隐式曲率估计来在高维参数空间中运行。我们在ResNet-18（CIFAR-10……）上进行了实证评估

    arXiv:2512.24381v3 Announce Type: replace-cross  Abstract: Laplace approximations are among the simplest and most practical methods for approximate Bayesian inference in neural networks, yet their Euclidean formulation struggles with the highly anisotropic, curved loss surfaces and large symmetry groups that characterize modern deep models. Recent work has proposed Riemannian and geometric Gaussian approximations to adapt to this structure. Building on these ideas, we introduce the Tubular Riemannian Laplace (TRL) approximation. TRL explicitly models the posterior as a probabilistic tube that follows a low-loss valley induced by functional symmetries, using a Fisher/Gauss-Newton metric to separate prior-dominated tangential uncertainty from data-dominated transverse uncertainty. We interpret TRL as a scalable reparametrised Gaussian approximation that utilizes implicit curvature estimates to operate in high-dimensional parameter spaces. Our empirical evaluation on ResNet-18 (CIFAR-10 a
    
[^476]: 基于去噪熵引导的扩散语言模型

    Guiding Diffusion Language Models with Denoising Entropy

    [https://arxiv.org/abs/2512.21336](https://arxiv.org/abs/2512.21336)

    提出可计算的“去噪熵”指标来量化扩散语言模型生成路径上的累积预测不确定性，并据此设计事后选择与实时引导两种解码算法，显著提升推理、规划和代码任务的生成质量。

    

    扩散语言模型（DLMs）提供了灵活的非自回归生成方式，但这种自由度也带来了一个挑战：最终输出质量对解码顺序高度敏感。我们首次对这一问题进行了形式化，将输出质量的可变性归因于生成路径上累积的预测不确定性。为了量化这种不确定性，我们引入了去噪熵，这是一种可计算的度量指标，可作为评估生成过程的内部信号。利用该指标，我们提出了两种旨在优化解码路径的算法：一种事后选择方法和一种实时引导策略。实验表明，我们的熵引导方法显著提升了生成质量，在具有挑战性的推理、规划和代码基准测试中持续提高准确率。我们的工作将去噪熵确立为理解和控制生成过程的一种有原则的工具。

    arXiv:2512.21336v2 Announce Type: replace-cross  Abstract: Diffusion Language Models (DLMs) offer flexible, non-autoregressive generation, but this freedom introduces a challenge: final output quality is highly sensitive to the decoding order. We are the first to formalize this issue, attributing the variability in output quality to the cumulative predictive uncertainty along a generative path. To quantify this uncertainty, we introduce Denoising Entropy, a computable metric that serves as an internal signal for evaluating generative process. Leveraging this metric, we propose two algorithms designed to optimize the decoding path: a post-hoc selection method and a real-time guidance strategy. Experiments demonstrate that our entropy-guided methods significantly improve generation quality, consistently boosting accuracy on challenging reasoning, planning, and code benchmarks. Our work establishes Denoising Entropy as a principled tool for understanding and controlling generation, effect
    
[^477]: 模型反演攻击遇上密码学模糊提取器

    Model Inversion meets Cryptographic Fuzzy Extractors

    [https://arxiv.org/abs/2510.25687](https://arxiv.org/abs/2510.25687)

    本文首次对可容忍ℓ2噪声的现有模糊提取器方案进行了深入密码分析，证明其安全性薄弱，并实现了高成功率的端到端模型反演攻击。

    

    模型反演攻击对使用机器学习（ML）模型的隐私敏感应用构成了一个尚未解决的挑战。例如，人脸认证系统使用现代ML模型从注册用户的人脸图像中计算嵌入向量并进行存储。一旦这些向量泄露，反演攻击就能从泄露的向量中精确重建用户的人脸。模糊提取器（FE）是一种密码学原语，其特性有助于防御模型反演攻击，可提供与攻击无关的安全性，且无需对其所保护的ML模型进行任何重新训练。迄今为止，尚未有人对现有可容忍ℓ2噪声的FE方案（这是现代基于ML的人脸识别系统所必需的）进行系统的密码分析。我们对现有ℓ2-FE方案进行了首次深入的安全分析，结果表明它们的安全性较弱。我们还展示了端到端的反演攻击，其成功率很高，能够恢复……

    arXiv:2510.25687v5 Announce Type: replace-cross  Abstract: Model inversion attacks pose an open challenge to privacy-sensitive applications that use machine learning (ML) models. For example, face authentication systems use modern ML models to compute embedding vectors from face images of the enrolled users and store them. If leaked, inversion attacks can accurately reconstruct user faces from the leaked vectors. A fuzzy extractor (FE) is a cryptographic primitive with properties that can help defend against model inversion, offering attack-agnostic security without requiring any re-training of the ML model it protects.   To date, no systematic cryptanalysis of existing FE schemes that tolerate $\ell_2$ noise, as needed in modern ML-based face recognition systems, has been conducted. We perform the first in-depth security analysis of existing $\ell_2$-FE schemes showing that they offer weak security. We also show end-to-end inversion attacks that achieve high success rates in recoverin
    
[^478]: 深度集成用于认知不确定性：频率学派视角

    Deep Ensembles for Epistemic Uncertainty: A Frequentist Perspective

    [https://arxiv.org/abs/2510.22063](https://arxiv.org/abs/2510.22063)

    本文从频率学派视角为深度集成方法建立了理论基础，证明了一种基于自助法的认知不确定性估计器的渐近正确性，并将深度集成的成功与该估计器联系起来。

    

    将预测不确定性分解为偶然不确定性（不可约）和认知不确定性（可约）两部分，对于机器学习系统的可靠部署至关重要。虽然响应变量与模型参数之间的互信息是衡量认知不确定性的一种有原则的度量方法，但它需要访问参数后验分布，而这在计算上难以近似。因此，实践者通常依赖深度集成给出的概率预测来量化不确定性，这种方法已展现出强大的实证性能。然而，从频率学派的角度对其成功进行理论理解仍然有限。我们通过首先考虑一种基于自助法的认知不确定性估计器来填补这一空白，并证明了该估计器是渐近正确的。接下来，我们将深度集成与该自助法估计器联系起来，将其分解为数据变异性和训练随机性……

    arXiv:2510.22063v4 Announce Type: replace-cross  Abstract: Decomposing prediction uncertainty into aleatoric (irreducible) and epistemic (reducible) components is critical for the reliable deployment of machine learning systems. While the mutual information between the response variable and model parameters is a principled measure for epistemic uncertainty, it requires access to the parameter posterior, which is computationally challenging to approximate. Consequently, practitioners often rely on probabilistic predictions from deep ensembles to quantify uncertainty, which have demonstrated strong empirical performance. However, a theoretical understanding of their success from a frequentist perspective remains limited. We address this gap by first considering a bootstrap-based estimator for epistemic uncertainty, which we prove is asymptotically correct. Next, we connect deep ensembles to the bootstrap estimator by decomposing it into data variability and training stochasticity; specif
    
[^479]: BACE：基于多区域神经记录的行为自适应连接性估计

    BACE: Behavior-Adaptive Connectivity Estimation from Multi-Region Neural Recordings

    [https://arxiv.org/abs/2510.20831](https://arxiv.org/abs/2510.20831)

    BACE是一个端到端框架，能够从多区域颅内LFP记录中学习行为条件下的有向有效连接，在实现神经活动预测的同时直接产出可解释的区域级连接矩阵，且在合成数据上仅凭预测任务即可恢复真实连接结构。

    

    理解行为过程中分布式脑区如何协调工作，需要既有预测能力又可解释的模型。我们提出了行为自适应连接性估计，这是一个端到端框架，用于从多区域颅内局部场电位中学习行为条件下的有向有效连接。BACE首先使用区域特定的时间编码器编码各区域内部的动态，然后应用针对每种行为情境选择的已学习邻接矩阵，最后通过图条件自回归解码器预测未来的神经活动。该框架产生显式的区域级连接矩阵，其边与预测性动态直接关联，而非事后解释。在具有已知有向图的合成时间序列上，BACE仅通过预测任务就能恢复真实的边结构。随后，我们在来自三个（部位）的人类深部脑LFP记录上评估了BACE。

    arXiv:2510.20831v2 Announce Type: replace-cross  Abstract: Understanding how distributed brain regions coordinate during behavior requires models that are both predictive and interpretable. We introduce Behavior-Adaptive Connectivity Estimation (BACE), an end-to-end framework for learning behavior-conditioned directed effective connectivity from multi-region intracranial local field potentials (LFPs). BACE first encodes within-region dynamics with region-specific temporal encoders, then applies a learned adjacency matrix selected for each behavioral context, and finally forecasts future neural activity through a graph-conditioned autoregressive decoder. This framework yields explicit region-level connectivity matrices whose edges are tied to predictive dynamics rather than post-hoc explanation. On synthetic time series with known directed graphs, BACE recovers the ground-truth edge structure from forecasting alone. We then evaluate BACE on human deep-brain LFP recordings from three par
    
[^480]: 大型语言模型对交流背后的动机敏感吗？

    Are Large Language Models Sensitive to the Motives Behind Communication?

    [https://arxiv.org/abs/2510.19687](https://arxiv.org/abs/2510.19687)

    本文首次系统研究了大型语言模型是否具备“动机警觉”能力，通过认知科学受控实验验证了LLM的行为符合从动机性证言中学习的理性模型，表明其能识别交流背后的动机并据此调整对信息的信任程度。

    

    人类交流是有动机的：人们说话、写作和创作内容时都怀有特定的交流意图。因此，大型语言模型（LLM）和AI智能体所处理的信息本质上都被人类的意图和动机所塑造。人类擅长应对这类微妙的信息：我们通常会识别善意或利己的动机，以决定信任哪些陈述。要让大型语言模型在现实世界中有效运作，它们也必须通过考虑信息来源的动机来批判性地评估内容——例如，权衡销售话术中陈述的可信度。在本文中，我们对大型语言模型是否具备这种“动机警觉”能力进行了全面研究。我们首先采用认知科学中的受控实验来验证大型语言模型的行为是否符合从动机性证言中学习的理性模型，并发现它们能够成功地对有动机的信息进行折扣处理……

    arXiv:2510.19687v3 Announce Type: replace-cross  Abstract: Human communication is motivated: people speak, write, and create content with a particular communicative intent in mind. As a result, information that large language models (LLMs) and AI agents process is inherently framed by humans' intentions and incentives. People are adept at navigating such nuanced information: we routinely identify benevolent or self-serving motives in order to decide what statements to trust. For LLMs to be effective in the real world, they too must critically evaluate content by factoring in the motivations of the source -- for instance, weighing the credibility of claims made in a sales pitch. In this paper, we undertake a comprehensive study of whether LLMs have this capacity for motivational vigilance. We first employ controlled experiments from cognitive science to verify that LLMs' behavior is consistent with rational models of learning from motivated testimony, and find they successfully discount
    
[^481]: 多模态计算机使用智能体中扩展连续记忆的设计空间

    Design Space for Scaling Continuous Memory in Multimodal Computer-Use Agents

    [https://arxiv.org/abs/2510.09038](https://arxiv.org/abs/2510.09038)

    本文提出利用VLM自身作为编码器将智能体轨迹编码为固定长度连续嵌入的连续记忆方法，并系统研究了其在上下文样本数、记忆库大小、骨干模型大小和嵌入数量四个维度上的设计空间与扩展规律。

    

    为了更好地泛化到陌生的场景和任务，为计算机使用智能体配备外部记忆已成为一个重要课题。现有方法将过去的轨迹转换为冗长的文本序列来构建记忆库，这会增加记忆增强所需的上下文长度，并且可能遗漏关键的视觉线索（例如界面组件的大小和位置）。为了在保留视觉信息的同时降低成本，我们利用连续记忆，将每条轨迹编码为固定长度的连续嵌入，并以VLM自身作为编码器。我们系统地研究了连续记忆在四个维度上的设计空间：上下文样本数量、记忆库大小、骨干模型大小以及连续嵌入的数量。在所评估的范围内，我们观察到随着上下文样本数量、记忆库大小和骨干模型大小的增加，呈现出积极的经验性扩展趋势。

    arXiv:2510.09038v2 Announce Type: replace  Abstract: To better generalize across unfamiliar scenarios and tasks, equipping Computer-Use Agents with external memory has emerged as an important topic. Existing methods convert past trajectories into lengthy text sequences to compose the memory bank, which increases the context length required for memory augmentation and can omit key visual cues (e.g. widget size and position). To reduce the cost while preserving visual information, we leverage the continuous memory that encodes each trajectory into fixed-length continuous embeddings using the VLM itself as an encoder. We systematically study the design space of continuous memory along four dimensions: the number of in-context samples, memory bank size, backbone model size, and the number of continuous embeddings. Within the evaluated ranges, we observe positive empirical scaling trends as we increase the number of in-context samples, the memory bank size, and the backbone model size. To t
    
[^482]: 可证明高效的约束偏好学习直接原始-对偶优化方法：从Bradley-Terry模型到一般偏好

    Provably Efficient Direct Primal-Dual Optimization for Constrained Preference Learning: From Bradley-Terry to General Preferences

    [https://arxiv.org/abs/2510.05703](https://arxiv.org/abs/2510.05703)

    该论文提出了一种可证明高效的原始-对偶直接偏好优化（PD-DPO）方法来求解约束偏好优化问题，无需训练成本模型，在最优解上与约束RLHF等价并支持有限样本理论分析，同时将偏好假设从Bradley-Terry模型推广到了一般偏好模型。

    

    在约束条件下从偏好反馈中学习已成为策略训练中的关键问题，可用于减少高成本输出或强制执行预定义规则。本文首次研究了约束偏好优化（CPO），其目标是在限制期望成本的同时最大化所学策略的期望奖励。我们提出了一种用于CPO的原始-对偶直接偏好优化（PD-DPO）方法，该方法首先训练一个以奖励最优化为目标的策略以提供奖励信息，然后采用一种新颖的重排拉格朗日DPO目标来训练奖励-成本权衡策略。该目标消除了训练成本模型的需要，并且我们证明了其在最优解意义上与带约束的人类反馈强化学习（RLHF）过程的等价性，这使得有限样本分析成为可能。此外，为了去除广泛使用的“人类偏好遵循Bradley-Terry模型”这一结构性假设，我们引入……（原文摘要在此处截断）

    arXiv:2510.05703v3 Announce Type: replace  Abstract: Learning from preference feedback under constraints has become critical for policy training to mitigate high-cost outputs or enforce predefined rules. This paper first studies constrained preference optimization (CPO), which aims to maximize the expected reward of the learned policy while restricting the expected cost. We propose a primal-dual direct preference optimization (PD-DPO) approach for CPO, which first trains a reward-optimized policy to provide reward information, and then adopts a novel rearranged Lagrangian DPO objective to train a reward-cost trade-off policy. This objective eliminates the need for training a cost model, and we establish its equivalence to the constrained reinforcement learning from human feedback (RLHF) procedure in terms of optimal solutions, which enables a finite-sample analysis. Moreover, to remove the widely used structural assumption that human preferences follow the Bradley-Terry model, we intro
    
[^483]: 基于扩散模型图像重建的利用辅助信息的推理时搜索方法

    Inference-Time Search Using Side Information for Diffusion-Based Image Reconstruction

    [https://arxiv.org/abs/2510.03352](https://arxiv.org/abs/2510.03352)

    提出了一种即插即用、无需训练的推理时搜索框架，可将参考图像、文本描述等多种辅助信息融入现有的基于扩散模型的逆问题求解器，在图像修复、超分辨率和去模糊等任务上持续提升重建质量。

    

    扩散模型已被用作解决逆问题的先验。然而，现有方法通常忽略了可以显著提升重建质量的辅助信息，尤其是在严重不适定的场景中。在这项工作中，我们提出了一个新颖的框架，通过推理时搜索，以即插即用、无需训练的方式将辅助信息融入到现有的基于扩散模型的逆问题求解器中。通过在一系列逆问题上进行广泛实验，包括图像修复、超分辨率和多种去模糊任务，并在多种基于扩散模型的逆问题求解器（DPS、DAPS 和 MPGD）上进行测试，我们表明使用我们的框架增强各个求解器，均能持续提升重建质量，优于相应的原始方法。为了展示我们方法的通用性，我们考虑了多种形式的辅助信息，包括参考图像、文本描述等。

    arXiv:2510.03352v4 Announce Type: replace-cross  Abstract: Diffusion models have been used as priors for solving inverse problems. However, existing approaches typically overlook side information that could significantly improve reconstruction quality, especially in severely ill-posed settings. In this work, we propose a novel framework that incorporates side information into existing diffusion-based inverse problem solvers via inference-time search, in a plug-and-play, training-free manner. Through extensive experiments across a range of inverse problems, including inpainting, super-resolution, and several deblurring tasks, and across multiple diffusion-based inverse problem solvers (DPS, DAPS, and MPGD), we show that augmenting each solver with our framework consistently improves the quality of the reconstructions over the corresponding original method. To demonstrate the generality of our approach, we consider diverse forms of side information, including reference images, textual de
    
[^484]: GCN-TULHOR：利用图卷积网络与高阶空间表示的轨迹-用户关联方法

    GCN-TULHOR: Trajectory-User Linking Leveraging GCNs and Higher-Order Spatial Representations

    [https://arxiv.org/abs/2509.11095](https://arxiv.org/abs/2509.11095)

    本文提出GCN-TULHOR框架，利用多分辨率H3六边形表示、接地图扩散和多关系图卷积来捕捉地理邻近性、空间层级与移动模式，有效提升了在历史数据有限、位置噪声大或用户访问陌生区域等挑战场景下的轨迹-用户关联性能。

    

    轨迹-用户关联（TUL）旨在基于历史移动模式识别与匿名移动轨迹相关联的用户。现有方法在用户重复访问熟悉地点时表现良好，但在历史数据有限、位置信息含噪声或用户访问从未到过的区域时则表现不佳。我们提出了GCN-TULHOR，这是一个基于图的框架，利用多分辨率H3六边形表示来捕捉地理邻近性、空间层级和移动模式。与主要依赖学习到的位置嵌入的传统方法不同，我们的框架结合了接地图扩散与多关系图卷积，从而实现对相邻位置的泛化能力。该框架还保留了观测到的访问记录，同时将重构的出行路线作为补充信息纳入其中，从而捕捉个体移动习惯和更广泛的出行模式。在TULBench数据集上，我们可复现的...

    arXiv:2509.11095v2 Announce Type: replace  Abstract: Trajectory-user linking (TUL) aims to identify the user associated with an anonymous mobility trajectory based on historical movement patterns. Existing methods perform well when users repeatedly visit familiar locations but struggle when historical data is limited, locations are noisy, or users visit previously unseen areas. We introduce GCN-TULHOR, a graph-based framework that captures geographic proximity, spatial hierarchy, and movement patterns using multi-resolution H3 hexagonal representations. Unlike conventional approaches that rely primarily on learned location embeddings, our framework combines grounded graph diffusion and multi-relational graph convolution to enable generalization across neighboring locations. It also preserves observed visits while incorporating reconstructed travel routes as complementary information, capturing both individual mobility habits and broader travel patterns. On TULBench, our reproducible be
    
[^485]: 系外行星直接成像探测的机器学习革命：Transformer架构

    Machine learning revolution for exoplanet direct imaging detection: transformer architectures

    [https://arxiv.org/abs/2508.14508](https://arxiv.org/abs/2508.14508)

    该研究提出了一种结合CNN特征提取器与Transformer编码器的混合深度学习架构，通过利用时间信息建模行星在观测序列中的相干运动，在合成数据集上实现了100%的准确率和0.72像素的位置精度，突破了传统CNN在捕捉长程依赖性上的局限。

    

    直接对系外行星成像是一项艰巨的挑战，原因在于极端的光度对比度和准静态斑点噪声，这促使人们探索先进的后处理方法。虽然卷积神经网络（CNN）已展现出潜力，但其在捕捉图像序列中长程依赖性方面的固有限制阻碍了其有效性。本研究引入了一种新颖的混合深度学习架构，将CNN特征提取器与Transformer编码器相结合，以利用时间信息，对行星在观测序列中相干运动的特征进行建模。我们首先在一个纯合成数据集上验证了该模型，其表现出了卓越的性能。虽然最终指标在不同训练轮次之间略有变化，但我们报告的这次试验达到了100.0%的准确率、100.0%的F1分数以及0.72像素的位置精度，在这一特定测试案例中与传统方法相比展现出了强劲的结果。

    arXiv:2508.14508v2 Announce Type: cross  Abstract: Directly imaging exoplanets is a formidable challenge due to extreme contrast ratios and quasi-static speckle noise, motivating the exploration of advanced post-processing methods. While Convolutional Neural Networks (CNNs) have shown promise, their inherent limitations in capturing long-range dependencies in image sequences hinder their effectiveness. This study introduces a novel hybrid deep learning architecture that combines a CNN feature extractor with a Transformer encoder to leverage temporal information, modeling the signature of a planet's coherent motion across an observation sequence. We first validated the model on a purely synthetic dataset, where it demonstrated excellent performance. While the final metrics varied slightly between training runs, our reported trial achieved 100.0% accuracy, a 100.0% F1-score, and a position accuracy of 0.72 pixels, showing strong results on this specific test case in comparison to traditi
    
[^486]: O-RAN中通信与计算高效的分割联邦学习

    Communication and Computation Efficient Split Federated Learning in O-RAN

    [https://arxiv.org/abs/2508.02534](https://arxiv.org/abs/2508.02534)

    本文提出SplitMe框架，通过相互学习将部分模型层从近实时RIC卸载至非实时RIC，实现O-RAN中通信与计算资源的高效分配，从而满足截止期限要求并保证分割联邦学习的收敛性。

    

    开放无线接入网的分层架构实现了一种新的联邦学习范式，该范式利用来自非实时和近实时无线智能控制器的数据训练模型。然而，不断增长的模型规模导致训练时间延长，危及非实时和近实时RIC的截止期限要求。为解决这一问题，分割联邦学习提供了一种途径，即将部分模型层从近实时RIC卸载到高性能的非实时RIC。尽管如此，其部署面临两大挑战：（i）SFL中近实时RIC与非实时RIC之间频繁的数据/梯度传输在O-RAN中产生巨大的通信开销；（ii）O-RAN中计算与通信资源的合理分配对于满足截止期限要求至关重要，并影响SFL的收敛性。因此，我们提出了SplitMe，一个利用相互学习来交替且独立（摘要在此处截断）……

    arXiv:2508.02534v2 Announce Type: replace  Abstract: The hierarchical architecture of Open Radio Access Network (O-RAN) has enabled a new Federated Learning (FL) paradigm that trains models using data from non- and near-real-time (near-RT) Radio Intelligent Controllers (RICs). However, the ever-increasing model size leads to longer training time, jeopardizing the deadline requirements for both non-RT and near-RT RICs. To address this issue, split federated learning (SFL) offers an approach by offloading partial model layers from near-RT-RIC to high-performance non-RT-RIC. Nonetheless, its deployment presents two challenges: (i) Frequent data/gradient transfers between near-RT-RIC and non-RT-RIC in SFL incur significant communication cost in O-RAN. (ii) Proper allocation of computational and communication resources in O-RAN is vital to satisfying the deadline and affects SFL convergence. Therefore, we propose SplitMe, an SFL framework that exploits mutual learning to alternately and ind
    
[^487]: 我们需要重新思考异常检测中的基准测试

    We Need to Rethink Benchmarking in Anomaly Detection

    [https://arxiv.org/abs/2507.15584](https://arxiv.org/abs/2507.15584)

    该立场论文指出现有异常检测基准测试存在严重缺陷——仅检查极值的简单基线即可媲美最先进的深度学习方法，且基准无法反映实际应用的多样性，因此呼吁基于真实场景重新设计异常检测的评估基准。

    

    尽管新的异常检测算法不断被提出，基准测试工作也大量开展，但该领域的进展似乎陷入停滞，已有基线方法与新算法之间的性能差异微乎其微。在这篇立场论文中，我们认为评估异常检测算法方式的局限性可能会阻碍其在特定应用中的进展。在当前的基准测试中，一个仅检查单个特征中极值的简单算法就能与最先进的深度学习方法相媲美，尽管它在诸如正常点构成的环形区域内部的异常等简单情形上会失效。此外，现有基准测试未能充分反映异常检测应用的多样性，使得从业者难以可靠地为其应用选择合适的算法。因此，我们需要重新思考异常检测的基准测试。我们认为，异常检测应当基于具体场景进行研究……（原文摘要在此处截断）

    arXiv:2507.15584v3 Announce Type: replace  Abstract: Despite the continuous proposal of new anomaly detection algorithms and extensive benchmarking efforts, progress seems to stagnate, with only minor performance differences between established baselines and new algorithms. We argue in this position paper that limitations in how we evaluate anomaly detection algorithms can hinder progress on specific applications. In current benchmarks, a trivial algorithm that only checks for extreme values in individual features performs competitively with state-of-the-art deep learning methods, despite failing on simple cases such as anomalies within an annulus of normal points. Moreover, existing benchmarks do not adequately reflect the diversity of anomaly detection applications, making it difficult for practitioners to reliably select algorithms for their applications. Consequently, we need to rethink benchmarking in anomaly detection. In our opinion, anomaly detection should be studied using sce
    
[^488]: 基于经典数据的量子机器学习态层析

    Quantum Machine Learning for State Tomography Using Classical Data

    [https://arxiv.org/abs/2507.01246](https://arxiv.org/abs/2507.01246)

    该论文提出了一种仅依赖经典测量数据、可在NISQ设备上实际运行的量子机器学习层析协议，摆脱了对直接访问未知量子态的理想化假设，实现了对多种量子态的高保真重建。

    

    从测量数据中重建量子态是量子信息科学中一项艰巨的挑战，尤其是当系统规模超出传统层析方法的能力范围时。尽管近期研究已探索将量子机器学习（QML）用于量子态层析（QST），但几乎所有这些研究都依赖于理想化的假设，例如直接访问未知量子态作为量子数据输入，这与当前的硬件限制不相容。在这项工作中，我们提出了一种完全基于经典测量数据运行的QML层析协议，并且可以在含噪声中等规模量子（NISQ）设备上完全执行。我们的方法采用变分量子线路，仅基于测量结果进行训练以重建量子态。我们在模拟中测试了该方法，实现了对多种量子态的高保真度重建，包括GHZ态、自旋链基态以及其他量子态（原文摘要在此处截断）。

    arXiv:2507.01246v2 Announce Type: cross  Abstract: Reconstructing quantum states from measurement data represents a formidable challenge in quantum information science, especially as system sizes grow beyond the reach of traditional tomography methods. While recent studies have explored quantum machine learning (QML) for quantum state tomography (QST), nearly all rely on idealized assumptions, such as direct access to the unknown quantum state as quantum data input, which are incompatible with current hardware constraints. In this work, we present a QML-based tomography protocol that operates entirely on classical measurement data and is fully executable on noisy intermediate-scale quantum (NISQ) devices. Our approach employs a variational quantum circuit trained to reconstruct quantum states based solely on measurement outcomes. We test the method in simulation, achieving high-fidelity reconstructions of diverse quantum states, including GHZ states, spin chain ground states, and state
    
[^489]: 基于机器学习和可穿戴传感器数据的帕金森病冻结步态（FoG）症状检测

    Parkinson's Disease Freezing of Gait (FoG) Symptom Detection Using Machine Learning from Wearable Sensor Data

    [https://arxiv.org/abs/2506.12561](https://arxiv.org/abs/2506.12561)

    本文提出Transformer编码器-Bi-LSTM融合模型，利用可穿戴加速度计数据实时检测帕金森病患者的冻结步态症状，在Kaggle数据集上取得了92.6%的准确率和80.9%的F1分数。

    

    冻结步态（FoG）是帕金森病（PD）患者中出现的一种特殊症状，患有FoG的患者会突然失去正常行走的能力。患者佩戴的加速度计可以记录这些发作期间的运动数据，而机器学习算法可以有效地对这些信息进行分类，因此这种结合可能能够实时识别FoG。为了在加速度计数据中识别FoG事件，本文提出了Transformer编码器-Bi-LSTM融合模型。该模型的性能通过其区分FoG发作和正常运动的能力进行评估，在Kaggle帕金森病冻结步态数据集上，所提出的Transformer编码器-Bi-LSTM融合模型达到了92.6%的准确率、80.9%的F1分数以及52.06%的平均精度均值。研究结果突显了基于深度学习的方法在推动FoG识别领域发展方面的潜力。

    arXiv:2506.12561v1 Announce Type: cross  Abstract: Freezing of gait (FoG) is a special symptom found in patients with Parkinson's disease (PD). Patients who have FoG abruptly lose the capacity to walk as they normally would. Accelerometers worn by patients can record movement data during these episodes, and machine learning algorithms can be useful to categorize this information. Thus, the combination may be able to identify FoG in real time. In order to identify FoG events in accelerometer data, we introduce the Transformer Encoder-Bi-LSTM fusion model in this paper. The model's capability to differentiate between FoG episodes and normal movement was used to evaluate its performance, and on the Kaggle Parkinson's Freezing of Gait dataset, the proposed Transformer Encoder-Bi-LSTM fusion model produced 92.6% accuracy, 80.9% F1 score, and 52.06% in terms of mean average precision. The findings highlight how Deep Learning-based approaches may progress the field of FoG identification and h
    
[^490]: 意图因子化生成：释放语言模型中的多样性

    Intent Factored Generation: Unleashing the Diversity in Your Language Model

    [https://arxiv.org/abs/2506.09659](https://arxiv.org/abs/2506.09659)

    该论文提出意图因子化生成（IFG）方法，将采样分解为“先采样语义密集的意图、再基于意图生成回复”两个阶段，从而在意图阶段用高温度获得概念多样性、在生成阶段用低温度保证连贯性，解决大语言模型输出重复、多样性不足的问题。

    

    arXiv:2506.09659v2 公告类型：替换 摘要：对于固定的提示词，从大语言模型（LLM）中获得有意义且多样的高质量样本仍然是一个悬而未决的挑战。当前的方法通常只在词元（token）级别进行操作，实际上只是对同一个回复进行改写。这是有问题的，因为它会导致模型在推理问题上探索不足，并使对话代理缺乏吸引力且内容重复。为了解决这一问题，我们提出了意图因子化生成（Intent Factored Generation，IFG），将采样过程分解为两个阶段。首先，我们采样一个语义密集的意图来锚定样本，例如摘要或关键词。其次，我们基于原始提示词和第一阶段得到的意图来条件生成最终回复。这种因子化使我们能够在意图采样步骤中使用较高的温度以促进概念层面的多样性，同时在最终生成阶段使用较低的温度以确保输出的连贯性。我们发现，通过提示模型显式地……

    arXiv:2506.09659v2 Announce Type: replace  Abstract: Obtaining meaningfully diverse high-quality samples from Large Language Models (LLMs) for a fixed prompt remains an open challenge. Current methods often only operate at the token-level, paraphrasing the same response. This is problematic because it leads to poor exploration on reasoning problems and to unengaging, repetitive conversational agents. To address this, we propose **I**ntent **F**actored **G**eneration (**IFG**), factorising the sampling process into two stages. First, we sample a *semantically dense* intent that anchors the sample, e.g., a summary or keywords. Second, we sample the final response conditioning on both the original prompt and the intent from the first stage. This *factorisation* allows the use of a higher temperature during the intent step to promote conceptual diversity, and a lower temperature during the final generation to ensure the outputs are coherent. We find that prompting the model to explicitly s
    
[^491]: GaugeAttention：弯曲空间中的和乐自注意力机制

    GaugeAttention: Holonomic Self-Attention in Curved Space

    [https://arxiv.org/abs/2506.07405](https://arxiv.org/abs/2506.07405)

    GaugeAttention 提出了一种将词元嵌入弯曲流形的自注意力机制，通过学习切空间之间的平行输运算子并利用闭合回路的和乐性，将流形的内在曲率信息融入查询与键的比较之中。

    

    我们提出了 GaugeAttention，这是一种自注意力机制，它将词元嵌入到弯曲流形上，并通过直接学习不同切空间之间的平行输运映射来比较查询和键，而无需显式构造底层的连续路径。每个词元都与一个流形坐标和一个局部切空间相关联。切空间间的输运算子 $\mathcal{P}_{n\to m}=\mathbf{T}_m\exp(\mathbf{\Omega}_{nm})\mathbf{T}_n^{-1}$ 在公共参考空间内的局部标架之间插入一个李代数形式的曲率旋转。将这些输运算子沿闭合回路进行复合，即可捕捉弯曲流形的内在和乐性。利用 $\so(4)\cong\su(2)_L\oplus\su(2)_R$，我们将每个四维块分解为对应平坦相对位移的可交换旋转，以及一个内在曲率相位。空间楔相位产生平移不变的回路和乐，而内容相关的部分……（原文摘要在此处被截断）

    arXiv:2506.07405v4 Announce Type: replace  Abstract: We introduce GaugeAttention, a self-attention mechanism that embeds tokens on a curved manifold and compares queries and keys by directly learning the parallel transport mappings between their distinct tangent spaces, without explicitly constructing the underlying continuous paths. Each token is associated with a manifold coordinate and a local tangent space. The inter-tangent transport operator $\mathcal{P}_{n\to m}=\mathbf{T}_m\exp(\mathbf{\Omega}_{nm})\mathbf{T}_n^{-1}$ inserts a Lie-algebraic curvature rotation between local frames within a common reference space. Composing these transport operators around a closed loop captures the intrinsic holonomy of the curved manifold. Using $\so(4)\cong\su(2)_L\oplus\su(2)_R$, we factor each four-dimensional block into commuting rotations for flat relative displacement and an intrinsic curvature phase. The spatial wedge phase yields translation-invariant loop holonomy, while the content-de
    
[^492]: 一种影响模型性能的数据集内在X因子

    A Dataset-Intrinsic X-Factor Affecting Model Performance

    [https://arxiv.org/abs/2505.22813](https://arxiv.org/abs/2505.22813)

    该研究通过构建数千个大小与类别平衡受控的数据集并训练多种架构的分类器，证明存在一种独立于模型架构、数据集大小和类别平衡的数据集内在“X因子”，它系统性地决定了模型的性能优劣。

    

    在优化机器学习分类器性能的探索中，已有研究表明三个因素——模型架构、数据集大小和类别平衡——会影响测试时的性能，但并不能完全解释性能差异。此前已有证据表明存在一个可解释剩余差异的额外因素，但尚不清楚这一剩余部分究竟是数据集与模型架构的联合属性，还是数据集本身的内在属性。如果该剩余部分确实是数据集内在的，且独立于模型架构、数据集大小和类别平衡，那么无论其他因素如何，相同的数据集都应该表现得更好（或更差）。为了检验这一假设，我们创建了数千个数据集，每个数据集的大小和类别平衡均受到严格控制，并用它们训练了涵盖广泛架构的分类器，从随机森林、支持向量机到深度网络。我们发现，分类器……（原文摘要在此处截断）

    arXiv:2505.22813v3 Announce Type: replace  Abstract: In the quest to optimize the performance of machine-learning classifiers, three factors---model architecture, dataset size, and class balance---have been shown to influence test-time performance but do not fully account for it. Previously, evidence was presented for an additional factor accounting for the residual, but it was unclear whether this residual was actually a joint property of the dataset and the model architecture, or an intrinsic property of the dataset itself. If the residual is truly dataset-intrinsic and independent of model architecture, dataset size, and class balance, then the same datasets should perform better (or worse) regardless of these other factors. To test this hypothesis, here we create thousands of datasets, each controlled for size and class balance, and use them to train classifiers with a wide range of architectures, from random forests and support-vector machines to deep networks. We find that classi
    
[^493]: ReFrame：面向基于大语言模型启发式设计的自动问题转换

    ReFrame: Automatic Problem Transformation for LLM-Based Heuristic Design

    [https://arxiv.org/abs/2505.20242](https://arxiv.org/abs/2505.20242)

    该论文提出ReFrame框架，让LLM自动将待解问题转换为若干相关问题的映射，再通过进化代码搜索同时演化这些问题的启发式算法并促进算法思想跨问题迁移，从而消除了以往方法中依赖人类专家决定问题表示和编写外围程序的瓶颈。

    

    由大语言模型（LLM）驱动的进化代码搜索框架如今能够自动为车辆路径问题等困难优化问题设计强大的启发式算法，但所有这些框架仍然需要人类专家先决定问题的表示方式，并编写搜索过程随后加以改进的外围程序。这种决策高度依赖具体问题、对人类专家要求苛刻，且在已发表的结果中缺乏充分的说明。在本文中，我们证明这一瓶颈可以通过问题转换得到大幅缓解：首先由LLM提出将当前问题映射到其熟知的若干相关问题的方案，然后通过进化代码搜索同时为这些问题演化启发式算法，使算法思想能够在问题之间迁移。在七个组合优化问题上（包括基于真实运营数据的最后一公里配送路径问题），启发式……（原文摘要在此处截断）

    arXiv:2505.20242v2 Announce Type: replace  Abstract: Evolutionary code search frameworks driven by large language models (LLMs) can now automate the design of strong heuristics for hard optimization problems such as vehicle routing problems, but every one of them still requires human experts to first decide how the problem will be represented and to write the surrounding program that the search then improves. Such decision is problem-specific and demanding for human experts, yet under-specified in reported results. In this paper, we show that this bottleneck can be substantially mitigated via problem transformation, where an LLM first proposes mappings from the problem at hand into several related problems it has good knowledge about, then an evolutionary code search evolves heuristics for these problems at once so that algorithmic ideas migrate between them. On seven combinatorial optimization problems, including the last-mile delivery routing problem on real operational data, heurist
    
[^494]: 基于生成式伪逆的可信图像超分辨率

    Trustworthy Image Super-Resolution via Generative Pseudoinverse

    [https://arxiv.org/abs/2505.12375](https://arxiv.org/abs/2505.12375)

    该论文提出基于生成式伪逆的可信图像超分辨率方法，将图像恢复建模为从先验密度的约束采样，其生成模型遵循退化过程并与低分辨率测量渐近一致，在此方面大幅超越现有方法。

    

    我们研究可信图像恢复问题，该问题可以表述为从先验密度中进行约束采样的形式。为此，我们针对图像超分辨率任务开发了生成模型，这些模型遵循图像退化过程，并且能够实现与低分辨率测量的渐近一致性，在这方面大幅超越了现有方法。

    arXiv:2505.12375v2 Announce Type: replace-cross  Abstract: We consider the problem of trustworthy image restoration, taking the form of constrained sampling from the prior density. To this end, we develop generative models for the task of image super-resolution that respect the degradation process and that can be made asymptotically consistent with the low-resolution measurements, outperforming existing methods by a large margin in that respect.
    
[^495]: 自动化告警分类与分诊（AACT）：一种用于网络安全告警优先级排序的智能系统

    Automated Alert Classification and Triage (AACT): An Intelligent System for the Prioritisation of Cybersecurity Alerts

    [https://arxiv.org/abs/2505.09843](https://arxiv.org/abs/2505.09843)

    本文提出AACT智能系统，通过学习分析师的历史分诊操作实现网络安全告警的自动化分类与优先级排序，实时自动关闭良性告警并优先处理关键告警，有效缓解SOC分析师的告警疲劳问题。

    

    企业网络日益庞大，攻击面迅速扩大，导致安全控制设备产生的安全告警数量不断增加。安全运营中心（SOC）分析师需要对这些告警进行分诊以识别恶意活动，但由于良性告警数量过多，他们深受告警疲劳的困扰。各组织正转向托管SOC服务提供商，然而由于上下文切换和业务流程可见性受限，这一问题被进一步放大。本文提出了一种名为AACT的新型系统，该系统通过学习分析师对网络安全告警的分诊操作来实现SOC工作流程的自动化。它能够实时准确地预测分诊决策，使良性告警可以自动关闭，关键告警则被优先处理。这缩短了SOC的待处理队列，使分析师能够专注于最严重、最相关或最模糊的威胁。该系统已在真实SOC数据和……上进行了训练与评估。

    arXiv:2505.09843v2 Announce Type: replace-cross  Abstract: Enterprise networks are growing ever larger with a rapidly expanding attack surface, increasing the volume of security alerts generated from security controls. Security Operations Centre (SOC) analysts triage these alerts to identify malicious activity, but they struggle with alert fatigue due to the overwhelming number of benign alerts. Organisations are turning to managed SOC providers, where the problem is amplified by context switching and limited visibility into business processes.   A novel system, named AACT, is introduced that automates SOC workflows by learning from analysts' triage actions on cybersecurity alerts. It accurately predicts triage decisions in real time, allowing benign alerts to be closed automatically and critical ones prioritised. This reduces the SOC queue allowing analysts to focus on the most severe, relevant or ambiguous threats. The system has been trained and evaluated on both real SOC data and a
    
[^496]: Corner-Grasp：面向杂乱环境抓取的多动作抓取检测与主动夹爪自适应

    Corner-Grasp: Multi-Action Grasp Detection and Active Gripper Adaptation for Grasping in Cluttered Environments

    [https://arxiv.org/abs/2504.01861](https://arxiv.org/abs/2504.01861)

    该论文提出了一种结合吸盘与手指抓取的多功能夹爪方法，利用神经网络从单张RGB-D图像中检测多动作抓取点，并通过主动夹爪自适应策略减少杂乱环境中的碰撞。

    

    机器人抓取是一项关键能力，在使机器人能够与周围环境进行物理交互方面发挥着重要作用。尽管已有大量研究，但由于目标物体的形状和属性多样、感知不准确以及可能与环境发生碰撞，挑战依然存在。在本工作中，我们提出了一种在这些挑战相互交织的杂乱料箱拣选环境中进行有效抓取的方法。我们利用一种结合了吸附和手指抓取的多功能夹爪来处理范围广泛的物体。我们还提出了一种主动夹爪自适应策略，通过主动利用往复式吸盘和可重构的手指运动，最大限度地减少夹爪硬件与周围环境之间的碰撞。为了充分发挥夹爪的能力，我们构建了一个神经网络，能够从单张输入的RGB-D图像中检测吸附抓取点和手指抓取点。

    arXiv:2504.01861v2 Announce Type: replace-cross  Abstract: Robotic grasping is an essential capability, playing a critical role in enabling robots to physically interact with their surroundings. Despite extensive research, challenges remain due to the diverse shapes and properties of target objects, inaccuracies in sensing, and potential collisions with the environment. In this work, we propose a method for effectively grasping in cluttered bin-picking environments where these challenges intersect. We utilize a multi-functional gripper that combines both suction and finger grasping to handle a wide range of objects. We also present an active gripper adaptation strategy to minimize collisions between the gripper hardware and the surrounding environment by actively leveraging the reciprocating suction cup and reconfigurable finger motion. To fully utilize the gripper's capabilities, we built a neural network that detects suction and finger grasp points from a single input RGB-D image. Th
    
[^497]: 可扩展、无需训练的视觉语言机器人：面向消费级GPU的模块化多模型框架

    Scalable, Training-Free Visual Language Robotics: A Modular Multi-Model Framework for Consumer-Grade GPUs

    [https://arxiv.org/abs/2502.01071](https://arxiv.org/abs/2502.01071)

    SVLR是一个无需再训练的开源模块化框架，通过组合多个轻量级开源AI模型（Mini-InternVL、CLIPSeg、Phi-3、all-MiniLM），在消费级GPU上实现可扩展的视觉语言机器人控制。

    

    将语言指令与机器人控制相结合，特别是通过视觉-语言-动作（VLA）模型，已经展现出巨大的潜力。然而，这些系统往往受到高计算成本、需要大量再训练以及可扩展性有限的制约，使其难以被广泛使用。在本文中，我们提出了SVLR（可扩展视觉语言机器人），这是一个无需再训练的开源模块化框架，为机器人控制提供了可扩展的解决方案。SVLR利用一系列轻量级开源AI模型的组合，包括视觉-语言模型（VLM）Mini-InternVL、零样本图像分割模型CLIPSeg、大语言模型Phi-3以及句子相似度模型all-MiniLM，来处理视觉和语言输入。这些模型协同工作，在未知环境中识别物体，将其用作任务执行的参数，并生成动作序列……

    arXiv:2502.01071v1 Announce Type: cross  Abstract: The integration of language instructions with robotic control, particularly through Vision Language Action (VLA) models, has shown significant potential. However, these systems are often hindered by high computational costs, the need for extensive retraining, and limited scalability, making them less accessible for widespread use.   In this paper, we introduce SVLR (Scalable Visual Language Robotics), an open-source, modular framework that operates without the need for retraining, providing a scalable solution for robotic control. SVLR leverages a combination of lightweight, open-source AI models including the Vision-Language Model (VLM) Mini-InternVL, zero-shot image segmentation model CLIPSeg, Large Language Model Phi-3, and sentence similarity model all-MiniLM to process visual and language inputs. These models work together to identify objects in an unknown environment, use them as parameters for task execution, and generate a sequ
    
[^498]: 基于消息传递的分布式保形预测

    Distributed Conformal Prediction via Message Passing

    [https://arxiv.org/abs/2501.14544](https://arxiv.org/abs/2501.14544)

    该论文提出了两种基于消息传递的分布式保形预测方法（Q-DCP 和 H-DCP），使得在任意图拓扑上仅拥有少量校准数据且只能与邻居通信的设备也能实现具有统计覆盖保证的可靠推理。

    

    对预训练模型进行事后校准对于确保可靠的推理至关重要，尤其是在医疗保健等安全关键领域。保形预测（CP）提供了一种稳健的事后校准框架，通过利用留出数据集为预测集提供无分布假设的统计覆盖保证。在本研究中，我们解决了一个去中心化场景，其中每个设备拥有的校准数据有限，且只能在任意图拓扑结构上与邻居节点进行通信。我们提出了两种基于消息传递的方法，通过保形预测实现可靠推理：基于分位数的分布式保形预测（Q-DCP）和基于直方图的分布式保形预测（H-DCP）。Q-DCP 采用分布式分位数回归，并辅以定制的平滑和正则化项来加速收敛，而 H-DCP 则使用基于共识的直方图估计方法。通过大量实验证明，……

    arXiv:2501.14544v3 Announce Type: replace-cross  Abstract: Post-hoc calibration of pre-trained models is critical for ensuring reliable inference, especially in safety-critical domains such as healthcare. Conformal Prediction (CP) offers a robust post-hoc calibration framework, providing distribution-free statistical coverage guarantees for prediction sets by leveraging held-out datasets. In this work, we address a decentralized setting where each device has limited calibration data and can communicate only with its neighbors over an arbitrary graph topology. We propose two message-passing-based approaches for achieving reliable inference via CP: quantile-based distributed conformal prediction (Q-DCP) and histogram-based distributed conformal prediction (H-DCP). Q-DCP employs distributed quantile regression enhanced with tailored smoothing and regularization terms to accelerate convergence, while H-DCP uses a consensus-based histogram estimation approach. Through extensive experiments,
    
[^499]: 收缩最长的：利用单纯形几何改善潜在空间各向同性

    Shrink the longest: improving latent space isotropy with simplicial geometry

    [https://arxiv.org/abs/2501.05502](https://arxiv.org/abs/2501.05502)

    本文提出一种基于单纯形几何的正则化方法，通过最大化Vietoris-Rips过滤条形码的持续熵来改善Transformer模型潜在空间的各向同性，在不增加推理开销的情况下提升下游任务性能。

    

    尽管基于Transformer的模型在深度学习领域占据主导地位，但针对其嵌入空间的多项研究表明，这些模型存在“表示退化问题”——嵌入往往分布在狭窄的锥形区域中，导致潜在空间高度各向异性。已有研究表明，提高各向同性可以改善静态语言模型和上下文语言模型在下游任务中的性能。然而，现有的大多数方法要么会增加推理开销，要么需要大量数据来对模型进行重新参数化。我们提出了一种基于单纯形几何的新型正则化技术，以改善潜在表示的各向同性。该方法的核心思想是最大化通过对潜在空间中的上下文嵌入进行Vietoris-Rips过滤所得到的条形码的持续熵。我们证明该方法能够在显著降低各向异性的同时，提高下游任务的性能。

    arXiv:2501.05502v2 Announce Type: replace  Abstract: Although transformer-based models have been dominating the field of deep learning, various studies of their embedding space have shown that they suffer from ``representation degeneration problem'' -- embeddings tend to be distributed in a narrow cone, making the latent space highly anisotropic. Increasing the isotropy has shown to improve performance in downstream tasks both in static and contextual language models. However, most of approaches either add inference overhead or require substantial amount of data for model reparametrization. We propose a novel regularization technique based on simplicial geometry to improve the isotropy of latent representations. The core idea of our method is based on maximizing the persistent entropy of barcodes obtained using Vietoris-Rips filtration from contextual embeddings in the underlying latent space. We demonstrate that the method leads to an increase in downstream performance while significa
    
[^500]: 同质性偏差仅在西班牙裔美国人和女性方面于七个语言模型中表现一致

    Homogeneity Bias Is Consistent Across Seven Language Models Only for Hispanic Americans and Women

    [https://arxiv.org/abs/2501.02211](https://arxiv.org/abs/2501.02211)

    本研究在约730种分析组合下测试七个开放聊天模型，发现同质性偏差仅在西班牙裔美国人和女性两个群体上跨模型一致存在，而非裔和亚裔美国人相关的偏差因模型而异，且主要由名字引起。

    

    此前有报告称，语言模型在描写少数族裔和女性时，比描写美国白人和男性时缺乏多样性，这种模式被称为同质性偏差。但大多数报告只测试了单一模型。本研究测试了七个开放的聊天模型，使用明确提及群体名称的请求，并对每个模型在大约730种分析选择组合下进行了检验。在标准设置下，关于西班牙裔美国人和女性的文本在所有七个模型中都更加同质化，即使隐藏名字后仍然如此，尽管性别效应较小。对于非裔和亚裔美国人，偏差的方向则因模型而异。对于非裔美国人而言，这些差异主要来自模型文本中的名字；在隐藏名字后，模型对非裔美国人的估计不再表现出可检测的差异。此外，聊天模型还会用一种共享的身份词汇来描述少数族裔群体，而标准测量方法无法捕捉到这一点。只有关于西班牙裔和性别的模式可以预期在其他情况下依然成立。

    arXiv:2501.02211v4 Announce Type: replace-cross  Abstract: Language models have been reported to write about racial minorities and women with less variety than about White Americans and men, a pattern called homogeneity bias. Most reports tested one model. We tested seven open chat models, with requests that name the group, under about 730 combinations of analysis choices per model. At standard settings, text about Hispanic Americans and about women was more uniform in all seven models, even with first names hidden, although the gender effect was small. For African and Asian Americans, the direction depended on the model. For African Americans, these differences came mainly from the first names in the models' texts. With names hidden, the models' estimates for African Americans no longer differed detectably. Chat models also described minority subjects with a shared identity vocabulary that the standard measure misses. Only the Hispanic and gender patterns can be expected to hold in ot
    
[^501]: 用于神经网络超参数调优的贝叶斯优化

    Bayesian Optimization for Hyperparameters Tuning in Neural Networks

    [https://arxiv.org/abs/2410.21886](https://arxiv.org/abs/2410.21886)

    该论文通过约31,000次配对运行的大规模实验，系统比较了贝叶斯优化中八种整数超参数处理变体与七种HPO基线方法，揭示了“放宽-取整”策略何时会因重复提议已评估配置而浪费训练资源，并量化了各种替代方案的成本。

    

    虽然神经网络的性能取决于层宽度、深度和批大小等整数超参数，但寻找好的配置代价高昂，因为每次评估都需要完整的训练运行。带有高斯过程（GP）代理模型的贝叶斯优化（BO）通常被用于这类昂贵、黑盒、不可微的目标函数。在实践中，整数超参数往往被放宽为实数，并在采集函数的最优解处进行四舍五入。然而，这种“放宽-取整”（Relax-and-Round, RR）策略可能会重复提出已经评估过的配置，从而浪费训练运行。我们研究了RR策略何时会真正造成损害以及其替代方案的成本，在36个合成任务、20个表格神经网络超参数优化（HPO）基准和一个CIFAR-10卷积神经网络（CNN）上，比较了Ax/BoTorch中的八种整数处理变体（其中七种共享同一个代理模型）与七种HPO基线方法，总计约31,000次配对运行。我们的实验表明……（摘要原文在此处截断）

    arXiv:2410.21886v2 Announce Type: replace-cross  Abstract: While neural network performance depends on integer hyperparameters like layer widths, depth, and batch size, finding good configurations is costly since every evaluation requires a full training run. Bayesian Optimization (BO) with a Gaussian Process (GP) surrogate is commonly used for such expensive, black-box, non-differentiable objectives. Often, integer hyperparameters are relaxed to real numbers and rounded at the acquisition optimum. However, this Relax-and-Round (RR) strategy can re-propose already-evaluated configurations, wasting training runs. We study when RR actually hurts and what its alternatives cost, comparing eight integer-handling variants in Ax/BoTorch (seven sharing one surrogate) with seven Hyperparameter Optimization (HPO) baselines across 36 synthetic tasks, 20 tabular neural network HPO benchmarks, and a CIFAR-10 Convolutional Neural Network (CNN), totaling ~31,000 paired runs. Our experiments show that
    
[^502]: 基于Wasserstein空间最近邻的分布矩阵补全

    Distributional Matrix Completion via Nearest Neighbors in the Wasserstein Space

    [https://arxiv.org/abs/2410.13112](https://arxiv.org/abs/2410.13112)

    提出了Dist-NN方法，将矩阵补全从标量条目扩展到概率分布条目，利用Wasserstein空间中的最近邻与最优传输工具对邻近分布取平均来补全完整分布，使单次补全即可提供决策所需的任意分布摘要（如分位数、尾部概率等）。

    

    摘要：运营决策往往依赖于一个不确定量的完整分布，其中波动性和尾部特征常常具有决定性作用。例如在重症监护监测中，患者血压低于安全阈值的持续时间可能比其平均值更为重要。矩阵补全是填补缺失数据的标准工具，既用于预测未观测值，也用于重建部分观测记录。然而，现有方法只能处理标量条目，因此丢弃了决策所需的波动性和尾部信息。我们研究分布矩阵补全问题，其中每个条目是通过小样本观测得到的概率分布，并提出了Dist-NN方法，该方法借助最优传输工具，通过对邻近分布取平均来补全整个分布。由于Dist-NN返回的是完整分布，单次补全即可产生决策所需的任何摘要统计量，从分位数到频率等。

    arXiv:2410.13112v3 Announce Type: replace-cross  Abstract: Operational decisions often depend on the entire distribution of an uncertain quantity with variability and tails being frequently decisive. In intensive-care monitoring, for example, how long a patient's blood pressure stays below a safe threshold can matter more than its average. Matrix completion is a standard tool for filling in missing data, used both to predict unobserved values and to reconstruct partially observed records. Existing methods, however, handle only scalar entries, and so discard the variability and tails a decision needs. We study distributional matrix completion, in which each entry is a probability distribution observed through a small sample, and introduce Dist-NN, which imputes an entire distribution by averaging nearby distributions through tools from optimal transport. Because Dist-NN returns a full distribution, a single imputation yields any summary a decision requires, from a quantile to the freque
    
[^503]: SoK：医疗AI安全与隐私研究的剖析——理解医疗保健AI的威胁分类与领域特殊性

    SoK: The Anatomy of Healthcare AI Security and Privacy Research - Understanding Threat Taxonomy and Domain Particularities for AI in Healthcare

    [https://arxiv.org/abs/2409.07415](https://arxiv.org/abs/2409.07415)

    本文通过让106名医疗从业者评估威胁模型的现实性，并提出统一分析框架，系统剖析了医疗保健AI安全与隐私研究的现状与不足领域。

    

    将人工智能（AI）和机器学习（ML）整合到医疗保健系统中，在改善患者护理和护理服务效率方面具有巨大前景；然而，这也使敏感数据和系统完整性面临潜在网络攻击的风险。目前针对医疗保健AI的安全与隐私（S&P）研究在医疗部署场景和威胁模型方面高度不平衡，且与生物医学研究界缺乏深度融合，这阻碍了对医疗保健AI相关风险的全面理解。为了弥补这一差距，我们邀请了106名医疗从业者评估常用威胁模型的现实性。此外，本文对现有的医疗保健AI安全与隐私研究进行了深入考察，提供了一个统一框架，能够识别研究不足的领域。我们的综述对医疗保健AI的攻击与防御进行了系统性概述。

    arXiv:2409.07415v3 Announce Type: replace-cross  Abstract: The integration of artificial intelligence (AI) and machine learning (ML) into healthcare systems holds great promise in improving patient care and care delivery efficiency; however, it also exposes sensitive data and system integrity to potential cyberattacks. Current security and privacy (S&P) research on healthcare AI is highly unbalanced in terms of healthcare deployment scenarios and threat models, and lacks strong integration with the biomedical research community. This hinders a comprehensive understanding of the risks associated with healthcare AI. To address this gap, we asked 106 healthcare practitioners to evaluate the realism of commonly assumed threat models. Furthermore, this paper provides a thorough examination of existing healthcare AI S&P research, offering a unified framework that enables the identification of under-explored areas. Our survey provides a systematic overview of healthcare AI attacks and defense
    
[^504]: 一个用于评估合成数据效用性的密度比框架

    A density ratio framework for evaluating the utility of synthetic data

    [https://arxiv.org/abs/2408.13167](https://arxiv.org/abs/2408.13167)

    本文提出基于密度比估计框架来评估合成数据效用，该框架提供信息丰富且易于解释的全局与局部效用度量，采用自动非参数模型选择，在多元模拟中表现优于经典效用度量方法。

    

    合成数据生成是一种有前景的技术，可以在促进敏感数据使用的同时降低隐私泄露的风险。要让合成数据在下游任务中发挥作用，它需要具备足够的质量。目前已提出了多种衡量合成数据效用的方法，但其结果往往不完整甚至具有误导性。我们提出使用密度比估计框架来改进合成数据的评估，进而提升合成数据的质量。我们展示了该框架与现有度量方法的关系及其在其基础上的拓展，由此产生的全局和局部效用度量既信息丰富又易于解释。该方法对密度比采用自动的、非参数化的模型选择，因此几乎无需手动指定模型。在多元模拟实验中，基于密度比的方法与倾向得分均方误差等经典效用度量相比表现更为出色。

    arXiv:2408.13167v2 Announce Type: replace-cross  Abstract: Synthetic data generation is a promising technique to facilitate the use of sensitive data while mitigating the risk of privacy breaches. For synthetic data to be useful in downstream tasks, it needs to be of sufficient quality. Various methods have been proposed to measure the utility of synthetic data, but their results are often incomplete or even misleading. We propose to use the density ratio estimation framework to improve the evaluation, and thereby the quality, of synthetic data. We show how this framework relates to and builds on existing measures, yielding global and local utility measures that are informative and easy to interpret. The methodology employs automatic, non-parametric model selection for the density ratio, and thus requires little to no manual model specification. In multivariate simulations, density ratio-based methods compare favorably to classical utility measures, such as the propensity mean squared 
    
[^505]: PILA：面向可解释地球观测的物理信息低秩增强

    PILA: Physics-Informed Low Rank Augmentation for Interpretable Earth Observation

    [https://arxiv.org/abs/2405.18953](https://arxiv.org/abs/2405.18953)

    PILA框架通过可学习的低秩残差增强不完整的物理模型，在保持物理规律一致性的同时提升反演的灵活性，并成功应用于森林辐射传输反演和火山形变反演等地球观测反问题。

    

    具有物理意义的表征对于地球观测（EO）至关重要，然而现有的物理模型往往经过简化且不完整，导致模拟与观测之间存在差异，阻碍了可靠的正演模型反演。常见的地球观测反演方法要么忽略了这种不完整性，要么依赖于针对特定情况的预处理。近期的方法使用物理信息自编码器，但其依赖于难以解释的辅助变量以及难以平衡的多个正则化项。我们提出了物理信息低秩增强（PILA），这是一个通过可学习的低秩残差来增强不完整物理模型的框架，在提高灵活性的同时保持对主导物理规律的贴合。我们在两个涉及不同物理过程的地球观测反演问题上评估了PILA：基于光学遥感的森林辐射传输反演，以及基于GNSS位移数据的火山形变反演。

    arXiv:2405.18953v3 Announce Type: replace  Abstract: Physically meaningful representations are essential for Earth Observation (EO), yet existing physical models are often simplified and incomplete, leading to discrepancies between simulation and observations that hinder reliable forward model inversion. Common approaches to EO inversion either ignored this incompleteness or relied on case-specific preprocessing. Recent methods use physics-informed autoencoders but depend on auxiliary variables that are difficult to interpret and multiple regularizers that are difficult to balance. We propose Physics-Informed Low-Rank Augmentation (PILA), a framework that augments incomplete physical models using a learnable low-rank residual to improve flexibility, while remaining close to governing physics.   We evaluate PILA on two EO inverse problems involving diverse physical processes: forest radiative transfer inversion from optical remote sensing; and volcanic deformation inversion from GNSS di
    
[^506]: Wasserstein度量空间中的典型变量

    Canonical Variates in Wasserstein Metric Space

    [https://arxiv.org/abs/2405.15768](https://arxiv.org/abs/2405.15768)

    本文提出了一种面向分布值观测数据的监督典型变量分析方法，通过基于Wasserstein距离最大化Fisher比值学习低维投影，并给出了具有一阶收敛保证的梯度上升算法及谱方法初始点构造。

    

    我们为分布值观测数据引入了监督型典型变量分析，其中每个研究对象由一个概率分布表示，而非单一的特征向量。我们提出了最优传输与Fisher比（OTAF）目标函数，通过最大化基于Wasserstein距离的类间变异与类内变异之比的Fisher比值，来学习环境特征空间的低维投影。我们同时考虑了采用2-Wasserstein距离的经验测度，以及采用最小化聚合Wasserstein（MAW）距离的拟合高斯混合模型（GMM）。利用包络定理，我们推导了该目标函数的梯度，并开发了一种具有条件一阶收敛保证的保障梯度上升方法。我们还研究了谱方法，通过构造在投影意义上为二次型的平方高斯Wasserstein距离上界，来寻找有前景的初始点。

    arXiv:2405.15768v3 Announce Type: replace-cross  Abstract: We introduce supervised canonical-variate analysis for distribution-valued observations, where each subject is represented by a probability distribution rather than a single feature vector. We propose the Optimal Transport And Fisher-ratio (OTAF) objective to learn a low-dimensional projection of the ambient feature space by maximizing a Fisher ratio of between-class to within-class variation based on Wasserstein distances. We consider both empirical measures with the 2-Wasserstein distance and fitted Gaussian mixture models (GMMs) with the Minimized Aggregated Wasserstein (MAW) distance. Using the envelope theorem, we derive the objective's gradient and develop a safeguarded gradient-ascent method with a conditional first-order convergence guarantee. We also investigate spectral methods for finding promising starting points by constructing upper bounds on squared Gaussian Wasserstein distances that are quadratic in the project
    
[^507]: 经过物理意识和参数扩散指导的时空流体动力学建模

    Spatio-Temporal Fluid Dynamics Modeling via Physical-Awareness and Parameter Diffusion Guidance

    [https://arxiv.org/abs/2403.13850](https://arxiv.org/abs/2403.13850)

    该论文提出了ST-PAD框架，通过时空物理学意识和参数扩散引导实现流体动力学的高精度仿真和预测，在多个基准数据集上的实验证明其优于当前主流模型

    

    本文提出了一种名为ST-PAD的两阶段框架，用于地球科学领域的时空流体动力学建模，旨在通过时空物理学意识和参数扩散引导实现流体动力学的高精度仿真和预测。在上游阶段，我们设计了一个具有时间演变特性的矢量量化重构模块，通过引入一般的物理约束，确保了平衡和有弹性的参数分布。在下游阶段，利用涉及参数的扩散概率网络来生成高质量的未来流体状态，同时通过感知不同物理设置中的参数，增强模型的泛化能力。对多个基准数据集进行的大量实验验证了ST-PAD框架的有效性和鲁棒性，显示ST-PAD在流体动力学方面优于当前主流模型。

    arXiv:2403.13850v1 Announce Type: cross  Abstract: This paper proposes a two-stage framework named ST-PAD for spatio-temporal fluid dynamics modeling in the field of earth sciences, aiming to achieve high-precision simulation and prediction of fluid dynamics through spatio-temporal physics awareness and parameter diffusion guidance. In the upstream stage, we design a vector quantization reconstruction module with temporal evolution characteristics, ensuring balanced and resilient parameter distribution by introducing general physical constraints. In the downstream stage, a diffusion probability network involving parameters is utilized to generate high-quality future states of fluids, while enhancing the model's generalization ability by perceiving parameters in various physical setups. Extensive experiments on multiple benchmark datasets have verified the effectiveness and robustness of the ST-PAD framework, which showcase that ST-PAD outperforms current mainstream models in fluid dyna
    
[^508]: 用大型语言模型探索隐藏世界

    Discovery of the Hidden World with Large Language Models

    [https://arxiv.org/abs/2402.03941](https://arxiv.org/abs/2402.03941)

    通过使用大型语言模型，我们提出了COAT：因果表示助手，该助手从原始观测数据中提取潜在的因果因子，并将其转化为结构化数据，为探索隐藏世界提供了新的机会。

    

    科学起源于从已知事实和观察中发现新的因果知识。传统的因果发现方法主要依赖于高质量的测量变量，通常由人类专家提供，以找到因果关系。然而，在许多现实世界的应用中，因果变量通常无法获取。大型语言模型（LLMs）的崛起为从原始观测数据中发现高级隐藏变量提供了新的机会。因此，我们介绍了COAT：因果表示助手。COAT将LLMs作为因素提供器引入，提取出来自非结构化数据的潜在因果因子。此外，LLMs还可以被指示提供用于收集数据值（例如注释标准）的额外信息，并将原始非结构化数据进一步解析为结构化数据。注释数据将被输入到...

    Science originates with discovering new causal knowledge from a combination of known facts and observations. Traditional causal discovery approaches mainly rely on high-quality measured variables, usually given by human experts, to find causal relations. However, the causal variables are usually unavailable in a wide range of real-world applications. The rise of large language models (LLMs) that are trained to learn rich knowledge from the massive observations of the world, provides a new opportunity to assist with discovering high-level hidden variables from the raw observational data. Therefore, we introduce COAT: Causal representatiOn AssistanT. COAT incorporates LLMs as a factor proposer that extracts the potential causal factors from unstructured data. Moreover, LLMs can also be instructed to provide additional information used to collect data values (e.g., annotation criteria) and to further parse the raw unstructured data into structured data. The annotated data will be fed to a
    
[^509]: 通过体积伪标签实现X光影像中人体解剖结构的精确细粒度分割

    Accurate Fine-Grained Segmentation of Human Anatomy in Radiographs via Volumetric Pseudo-Labeling. (arXiv:2306.03934v1 [eess.IV])

    [http://arxiv.org/abs/2306.03934](http://arxiv.org/abs/2306.03934)

    通过对10,021例胸部CT进行3D分割并将所得伪标签投影到二维平面，实现了无需任何人工标注的高精度胸片细粒度解剖结构分割。

    

    目的：由于肺部、心脏和骨骼等重叠结构的模糊性，解读胸片（CXR）仍然具有挑战性。为解决这一问题，我们提出了一种新方法，利用三维计算机断层扫描（CT）的伪标注来提取胸片中的细粒度解剖结构。方法：我们创建了一个包含10,021例胸部CT、157个标签的大规模数据集，并应用3D解剖分割模型集成来提取解剖伪标签。这些标签被投影到与胸片类似的二维平面上，从而无需任何人工标注即可训练详细的胸片语义分割模型。结果：所得的分割模型在胸片上表现出色，与两位放射科医生的平均模型-标注者一致性很高，正位和侧位解剖结构的mIoU分数分别为0.93和0.85，而标注者之间的一致性保持在0.95和0.83 mIoU。

    Purpose: Interpreting chest radiographs (CXR) remains challenging due to the ambiguity of overlapping structures such as the lungs, heart, and bones. To address this issue, we propose a novel method for extracting fine-grained anatomical structures in CXR using pseudo-labeling of three-dimensional computed tomography (CT) scans.  Methods: We created a large-scale dataset of 10,021 thoracic CTs with 157 labels and applied an ensemble of 3D anatomy segmentation models to extract anatomical pseudo-labels. These labels were projected onto a two-dimensional plane, similar to the CXR, allowing the training of detailed semantic segmentation models for CXR without any manual annotation effort.  Results: Our resulting segmentation models demonstrated remarkable performance on CXR, with a high average model-annotator agreement between two radiologists with mIoU scores of 0.93 and 0.85 for frontal and lateral anatomy, while inter-annotator agreement remained at 0.95 and 0.83 mIoU. Our anatomical 
    

